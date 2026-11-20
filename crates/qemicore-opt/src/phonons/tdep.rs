//! Temperature-dependent effective force constants (TDEP), with the
//! stochastic self-consistent sampling loop.
//!
//! # The effective harmonic model
//!
//! At temperature `T` the atoms of an anharmonic crystal explore a region of
//! the potential that the curvature at the minimum does not describe; a
//! high-temperature phase can even sit on a saddle, its harmonic phonons
//! imaginary. TDEP (Hellman, Abrikosov and Simak 2011; Knoop et al. 2024)
//! replaces the curvature by the force constants that best reproduce, in
//! least squares, the forces of configurations the crystal actually visits
//! at `T`. With [`super::regression`] that fit is the same projector and the
//! same normal equations as any other: [`fit`] takes (displacement, force)
//! pairs from molecular dynamics or from [`sample`], second order or second
//! and third together.
//!
//! # Stochastic sampling and its fixed point
//!
//! Without molecular dynamics the configurations can be drawn from the
//! current effective harmonic model itself (the stochastic TDEP of Shulumba,
//! Hellman and Minnich 2017): with `ω_s`, `e_s` the modes of the supercell's
//! mass-weighted force-constant matrix,
//!
//! ```text
//! u_a = m_a^{−1/2} Σ_s e_s(a) ⟨Q_s²⟩^{1/2} ξ_s,     ξ_s ~ N(0, 1)
//! ⟨Q_s²⟩ = k_B T / ω_s²                     (classical)
//!        = coth(ħω_s / 2k_BT) ħ / (2ω_s)     (quantum)
//! ```
//!
//! with `±u` pairs when asked (antithetic sampling: the odd orders cancel
//! from a harmonic fit). Forces at those configurations are fitted, the new
//! force constants mixed into the old, and the loop repeated ([`run`], or
//! [`sample`] and [`update`] for a caller that computes forces itself) until
//! the frequencies at the commensurate wave vectors change by less than
//! [`Settings::tolerance`].
//!
//! For Gaussian configurations the least-squares fit is, in expectation,
//! `Φ = −⟨F uᵀ⟩⟨u uᵀ⟩⁻¹ = ⟨∂²V⟩`, Stein's lemma for a Gaussian: the fixed
//! point of the loop is the self-consistent harmonic approximation, classical
//! or quantum according to `⟨Q²⟩`. The integration test holds the loop to
//! that fixed point, solved independently, on a φ⁴ double-well crystal whose
//! harmonic phonons are imaginary.
//!
//! Modes whose `|ω|` is below `Settings::floor` — the imaginary modes of
//! the first iteration among them — are sampled as if at the floor; the
//! three uniform translations of a crystal with the sum rule (frequencies at
//! or below [`super::thermo::ZERO_WAVENUMBER`]) are not sampled at all.
//!
//! # What it is not
//!
//! Not the stochastic self-consistent harmonic approximation's free-energy
//! minimisation: there is no gradient step on the centroids and no
//! free-energy estimator; the effective force constants are the TDEP ones.
//! The statistical error of each fit is in its [`regression::Report`]; the
//! frequency change of the last iteration is the remaining
//! self-consistency error and is reported.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::{
    BOLTZMANN_HARTREE_PER_KELVIN, ELECTRON_MASSES_PER_U, WAVENUMBERS_PER_HARTREE,
};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;
use qemicore_tensor::workspace::Reservation;

use super::dynamical;
use super::force_constants::{ForceConstants, Sample};
use super::regression::{self, NormalStream, Observation, Regression, Request};
use super::supercell::Supercell;
use crate::cell::{Crystal, Operation};

/// Default lowest frequency a mode is sampled at, cm⁻¹.
pub const DEFAULT_FLOOR_WAVENUMBER: f64 = 20.0;
/// Default convergence tolerance on the frequencies, cm⁻¹.
pub const DEFAULT_TOLERANCE_WAVENUMBER: f64 = 1.0;
/// Default mixing of a new fit into the force constants sampled from.
pub const DEFAULT_MIXING: f64 = 0.5;
/// Default largest number of iterations.
pub const DEFAULT_MAX_ITERATIONS: usize = 20;

/// How configurations are drawn from a harmonic model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    /// Temperature, Kelvin.
    pub temperature: f64,
    /// Number of configurations, before pairing.
    pub count: usize,
    /// Whether each configuration is followed by its negative.
    pub pairs: bool,
    /// Bose–Einstein amplitudes when true, classical ones when false.
    pub quantum: bool,
    /// Lowest `|ω|` a mode is sampled at, Hartree.
    pub floor: f64,
    /// Seed of the generator.
    pub seed: u64,
}

impl Sampling {
    /// Quantum amplitudes with pairs and the default floor.
    #[must_use]
    pub fn new(temperature: f64, count: usize, seed: u64) -> Self {
        Self {
            temperature,
            count,
            pairs: true,
            quantum: true,
            floor: DEFAULT_FLOOR_WAVENUMBER / WAVENUMBERS_PER_HARTREE,
            seed,
        }
    }
}

/// What [`run`] and [`update`] are asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// The fit: supercell, orders (second, or second and third), sum rule.
    pub regression: regression::Settings,
    /// How each iteration's configurations are drawn; the seed of iteration
    /// `i` is `seed + i`.
    pub sampling: Sampling,
    /// Fraction of a new fit mixed into the force constants sampled from.
    pub mixing: f64,
    /// Largest number of iterations.
    pub max_iterations: usize,
    /// Largest change of a frequency at a commensurate wave vector between
    /// the force constants sampled from and those fitted, Hartree, at which
    /// the loop stops.
    pub tolerance: f64,
}

impl Settings {
    /// The defaults for a temperature: harmonic fit without cutoff, the
    /// sum rule imposed, quantum sampling with pairs.
    #[must_use]
    pub fn new(supercell: [[i32; 3]; 3], temperature: f64, configurations: usize) -> Self {
        Self {
            regression: regression::Settings::harmonic(supercell),
            sampling: Sampling::new(temperature, configurations, 1),
            mixing: DEFAULT_MIXING,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            tolerance: DEFAULT_TOLERANCE_WAVENUMBER / WAVENUMBERS_PER_HARTREE,
        }
    }
}

/// One iteration of the loop.
#[derive(Debug, Clone, PartialEq)]
pub struct Iteration {
    /// Largest frequency change at the commensurate wave vectors between
    /// the force constants sampled from and the fit, Hartree.
    pub change: f64,
    /// Lowest frequency of the fit at the commensurate wave vectors,
    /// Hartree; negative when imaginary.
    pub lowest: f64,
    /// Imaginary modes of the fit at the commensurate wave vectors.
    pub imaginary_modes: usize,
    /// The fit's report.
    pub report: regression::Report,
}

/// One step: the fit, the force constants to sample from next, and how
/// much changed.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// The fit of this step's observations.
    pub fitted: Regression,
    /// The mixed force constants to draw the next configurations from.
    pub next: ForceConstants,
    /// Its diagnostics.
    pub iteration: Iteration,
}

/// The converged effective force constants.
#[derive(Debug, Clone, PartialEq)]
pub struct Effective {
    /// The last fit: effective second order, and third when asked.
    pub fitted: Regression,
    /// Temperature, Kelvin.
    pub temperature: f64,
    /// Every iteration, in order.
    pub iterations: Vec<Iteration>,
    /// Whether the last change was within the tolerance.
    pub converged: bool,
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "phonons.tdep".into(),
        message,
    }
}

/// `⟨Q²⟩` of a mode of frequency `omega` (Hartree), mass-weighted atomic
/// units.
fn variance(omega: f64, temperature: f64, quantum: bool) -> f64 {
    let kt = BOLTZMANN_HARTREE_PER_KELVIN * temperature;
    if quantum {
        if kt <= 0.0 {
            return 0.5 / omega;
        }
        let x = omega / (2.0 * kt);
        // coth x = 1 + 2/(e^{2x} − 1), stable at both ends.
        (1.0 + 2.0 / (2.0 * x).exp_m1()) * 0.5 / omega
    } else {
        kt / (omega * omega)
    }
}

/// Bytes [`sample`] reserves: the supercell matrix and its eigenvectors.
#[must_use]
pub fn workspace_bytes(supercell_atoms: usize) -> u64 {
    let n = 3 * supercell_atoms as u64;
    3 * 8 * n * n
}

/// Configurations drawn from the harmonic model of `force_constants` at
/// the sampling temperature, Cartesian displacements in Bohr.
///
/// # Errors
/// [`QError::InvalidInput`] for a temperature that is negative or not
/// finite, zero with classical amplitudes, a count of zero, or a floor that
/// is not finite and positive; [`QError::MemoryExceeded`];
/// [`QError::Cancelled`]; and whatever the eigensolver returns.
pub fn sample(
    ctx: &Ctx,
    force_constants: &ForceConstants,
    sampling: &Sampling,
) -> Result<Vec<Vec<[f64; 3]>>> {
    ctx.check_cancelled()?;
    let t = sampling.temperature;
    if !(t.is_finite() && t >= 0.0) || (t == 0.0 && !sampling.quantum) {
        return Err(invalid(format!(
            "the sampling temperature must be finite and non-negative, and positive for \
             classical amplitudes; got {t} K"
        )));
    }
    let total = sampling.count * (1 + usize::from(sampling.pairs));
    if sampling.count == 0 || total > regression::MAX_CONFIGURATIONS {
        return Err(invalid(format!(
            "expected 1 to {} configurations, got {total}",
            regression::MAX_CONFIGURATIONS
        )));
    }
    if !(sampling.floor.is_finite() && sampling.floor > 0.0) {
        return Err(invalid(format!(
            "the sampling floor must be finite and positive, got {}",
            sampling.floor
        )));
    }
    let supercell = &force_constants.supercell;
    let atoms = supercell.atoms();
    let _workspace = Reservation::new(ctx, workspace_bytes(atoms))?;
    let (frequencies, vectors) = supercell_modes(ctx, force_constants)?;
    let masses: Vec<f64> = supercell
        .images
        .iter()
        .map(|image| force_constants.masses[image.primitive] * ELECTRON_MASSES_PER_U)
        .collect();
    let zero = super::thermo::ZERO_WAVENUMBER / WAVENUMBERS_PER_HARTREE;
    let amplitudes: Vec<f64> = frequencies
        .iter()
        .map(|w| {
            if force_constants.acoustic_sum_corrected && w.abs() <= zero {
                0.0
            } else {
                variance(w.abs().max(sampling.floor), t, sampling.quantum).sqrt()
            }
        })
        .collect();
    let mut random = NormalStream::new(sampling.seed);
    let n = 3 * atoms;
    let mut out = Vec::with_capacity(total);
    for _ in 0..sampling.count {
        ctx.check_cancelled()?;
        let mut u = vec![[0.0; 3]; atoms];
        for (s, amplitude) in amplitudes.iter().enumerate() {
            if *amplitude == 0.0 {
                continue;
            }
            let q = amplitude * random.normal();
            for i in 0..n {
                u[i / 3][i % 3] += vectors.get(i, s) * q / masses[i / 3].sqrt();
            }
        }
        if sampling.pairs {
            let negative = u.iter().map(|v| v.map(|x| -x)).collect();
            out.push(u);
            out.push(negative);
        } else {
            out.push(u);
        }
    }
    Ok(out)
}

/// The frequencies (negative when imaginary) and eigenvectors of the
/// supercell's mass-weighted force-constant matrix.
#[allow(
    clippy::needless_range_loop,
    reason = "Cartesian blocks are indexed by their components"
)]
fn supercell_modes(ctx: &Ctx, fc: &ForceConstants) -> Result<(Vec<f64>, Matrix<f64>)> {
    let supercell = &fc.supercell;
    let atoms = supercell.atoms();
    let primitive = supercell.primitive_atoms;
    let n = 3 * atoms;
    let masses: Vec<f64> = supercell
        .images
        .iter()
        .map(|image| fc.masses[image.primitive] * ELECTRON_MASSES_PER_U)
        .collect();
    let mut matrix = Matrix::<f64>::zeros(n, n);
    for (a, ia) in supercell.images.iter().enumerate() {
        for (b, ib) in supercell.images.iter().enumerate() {
            let shifted = [0, 1, 2].map(|i| ib.translation[i] - ia.translation[i]);
            let other = supercell.cell_of(shifted) * primitive + ib.primitive;
            let block = fc.block(ia.primitive, other);
            let scale = 1.0 / (masses[a] * masses[b]).sqrt();
            for alpha in 0..3 {
                for beta in 0..3 {
                    matrix.set(3 * a + alpha, 3 * b + beta, block[alpha][beta] * scale);
                }
            }
        }
    }
    // Index symmetry holds to round-off; average the triangles.
    for i in 0..n {
        for j in (i + 1)..n {
            let mean = 0.5 * (matrix.get(i, j) + matrix.get(j, i));
            matrix.set(i, j, mean);
            matrix.set(j, i, mean);
        }
    }
    let (eigenvalues, vectors) = eigh(ctx, &matrix)?;
    Ok((
        eigenvalues
            .iter()
            .map(|v| dynamical::frequency(*v))
            .collect(),
        vectors,
    ))
}

/// Frequencies at every commensurate wave vector, point by point.
fn commensurate_frequencies(ctx: &Ctx, fc: &ForceConstants) -> Result<Vec<Vec<f64>>> {
    fc.supercell
        .commensurate_points()
        .iter()
        .map(|q| dynamical::solve(ctx, fc, *q).map(|m| m.frequencies))
        .collect()
}

/// Fit effective force constants to observations: [`regression::fit`] with
/// the settings' fit.
///
/// # Errors
/// Those of [`regression::fit`], and [`QError::InvalidInput`] when the
/// orders do not include the second.
pub fn fit(
    ctx: &Ctx,
    crystal: &Crystal,
    masses: &[f64],
    settings: &regression::Settings,
    operations: &[Operation],
    observations: &[Observation],
) -> Result<Regression> {
    if !settings.orders.iter().any(|o| o.order == 2) {
        return Err(invalid(
            "effective force constants need the second order among the orders fitted".into(),
        ));
    }
    regression::fit(ctx, crystal, masses, settings, operations, observations)
}

/// One step of the loop: fit `observations` (drawn from `current`), mix,
/// and measure the change.
///
/// # Errors
/// Those of [`fit`]; [`QError::InvalidInput`] for a mixing outside `(0, 1]`
/// or force constants of another supercell than the settings'; and whatever
/// the diagonalisation returns.
pub fn update(
    ctx: &Ctx,
    crystal: &Crystal,
    masses: &[f64],
    settings: &Settings,
    operations: &[Operation],
    current: &ForceConstants,
    observations: &[Observation],
) -> Result<Step> {
    if !(settings.mixing > 0.0 && settings.mixing <= 1.0) {
        return Err(invalid(format!(
            "the mixing must lie in (0, 1], got {}",
            settings.mixing
        )));
    }
    if current.supercell.matrix != settings.regression.supercell {
        return Err(invalid(
            "the force constants sampled from are of another supercell than the fit's".into(),
        ));
    }
    let fitted = fit(
        ctx,
        crystal,
        masses,
        &settings.regression,
        operations,
        observations,
    )?;
    let second = fitted
        .second
        .as_ref()
        .ok_or_else(|| invalid("the fit returned no second order".into()))?;
    let before = commensurate_frequencies(ctx, current)?;
    let after = commensurate_frequencies(ctx, second)?;
    let mut change = 0.0_f64;
    let mut lowest = f64::INFINITY;
    let mut imaginary_modes = 0;
    let zero = super::thermo::ZERO_WAVENUMBER / WAVENUMBERS_PER_HARTREE;
    for (a, b) in before.iter().zip(&after) {
        for (x, y) in a.iter().zip(b) {
            change = change.max((x - y).abs());
            lowest = lowest.min(*y);
            imaginary_modes += usize::from(*y < -zero);
        }
    }
    let alpha = settings.mixing;
    let mixed: Vec<f64> = current
        .values()
        .iter()
        .zip(second.values())
        .map(|(old, new)| (1.0 - alpha) * old + alpha * new)
        .collect();
    let next = second.with_values(mixed);
    let iteration = Iteration {
        change,
        lowest,
        imaginary_modes,
        report: fitted.report.clone(),
    };
    Ok(Step {
        fitted,
        next,
        iteration,
    })
}

/// The last iteration's frequency change in cm⁻¹, the value a progress
/// event carries.
fn step_change(iterations: &[Iteration]) -> f64 {
    iterations
        .last()
        .map_or(0.0, |it| it.change * WAVENUMBERS_PER_HARTREE)
}

/// The self-consistent loop: sample from `initial`, compute forces, fit,
/// mix, until the frequencies settle.
///
/// `initial` is usually the harmonic force constants of the same supercell
/// (imaginary modes allowed). `forces` has the contract of
/// [`regression::run`]'s engine and is called for every configuration of
/// every iteration.
///
/// # Errors
/// Those of [`sample`], [`update`] and the engine; [`QError::InvalidInput`]
/// for zero iterations or a tolerance that is not finite and positive.
pub fn run<F>(
    ctx: &Ctx,
    crystal: &Crystal,
    masses: &[f64],
    settings: &Settings,
    operations: &[Operation],
    initial: &ForceConstants,
    forces: F,
) -> Result<Effective>
where
    F: Fn(&Ctx, &Request<'_>) -> Result<Sample>,
{
    ctx.check_cancelled()?;
    if settings.max_iterations == 0 {
        return Err(invalid("at least one iteration is needed".into()));
    }
    if !(settings.tolerance.is_finite() && settings.tolerance > 0.0) {
        return Err(invalid(format!(
            "the tolerance must be finite and positive, got {}",
            settings.tolerance
        )));
    }
    let stage = ctx.stage("tdep");
    let ctx = &*stage;
    let supercell = Supercell::new(crystal, settings.regression.supercell)?;
    let mut current = initial.clone();
    let mut iterations = Vec::new();
    let mut last = None;
    let mut converged = false;
    for index in 0..settings.max_iterations {
        let sampling = Sampling {
            seed: settings.sampling.seed.wrapping_add(index as u64),
            ..settings.sampling
        };
        let configurations = sample(ctx, &current, &sampling)?;
        let observations = regression::evaluate(ctx, &supercell, &configurations, &forces)?;
        let step = update(
            ctx,
            crystal,
            masses,
            settings,
            operations,
            &current,
            &observations,
        )?;
        converged = step.iteration.change <= settings.tolerance;
        iterations.push(step.iteration);
        current = step.next;
        last = Some(step.fitted);
        ctx.progress(
            Some(index as u64 + 1),
            Some(step_change(&iterations)),
            Some((index + 1) as f64 / settings.max_iterations as f64),
        );
        if converged {
            break;
        }
    }
    let fitted = last.ok_or_else(|| invalid("no iteration ran".into()))?;
    Ok(Effective {
        fitted,
        temperature: settings.sampling.temperature,
        iterations,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantum_variance_tends_to_the_classical_and_zero_point_limits() {
        let omega = 1e-3;
        let hot = 1e5;
        let classical = variance(omega, hot, false);
        assert!((variance(omega, hot, true) / classical - 1.0).abs() < 1e-3);
        assert!((variance(omega, 0.0, true) - 0.5 / omega).abs() < 1e-12);
    }
}
