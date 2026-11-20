//! Native finite-Fourier quantum model of one hindered internal rotation.
//!
//! The caller supplies a constant reduced inertia and a real periodic potential.
//! This does not identify torsions, scan/fit a surface or replace any RRHO mode.
//! Finite-basis statistics are not a convergence or physical-accuracy certificate.
//! No nuclear-spin/permutation sectors or coupled rotors are inferred.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    units::{BOLTZMANN_HARTREE_PER_KELVIN, Energy},
};
use qemicore_tensor::{complex::Complex, dense::Matrix, linalg::eigh, workspace::Reservation};

/// Maximum absolute Fourier wave number; the matrix has `2 * cutoff + 1` rows.
pub const MAX_CUTOFF: u32 = 128;
/// Maximum number of supplied cosine/sine harmonic pairs.
pub const MAX_HARMONICS: usize = 64;
const MAX_RESIDUAL: f64 = 1e-10;

pub mod axial_symmetry;
pub mod correspondence;
pub mod counting;
pub mod equivariance;
pub mod geometry;
pub mod path;
pub mod refinement;
pub mod replacement;
pub mod scan;
pub mod torsions;
pub mod variable;

/// `offset + sum_n (a_n cos(n theta) + b_n sin(n theta))`, in Hartree.
/// The first pair is harmonic one. No potential minimum is subtracted.
#[derive(Debug, Clone, Copy)]
pub struct Fourier<'a> {
    /// Caller-chosen energy origin, retained separately during diagonalization.
    pub offset: Energy,
    /// Cosine/sine coefficients, at most [`MAX_HARMONICS`] pairs.
    pub coefficients: &'a [[Energy; 2]],
}

/// Validated finite-basis levels. Returned storage is caller-owned after `run`.
#[derive(Debug)]
pub struct Spectrum {
    offset: f64,
    levels: Vec<f64>,
    cutoff: u32,
    symmetry: u32,
    residual: f64,
}

/// Statistics of the retained levels only, per rotor rather than per mole.
#[derive(Debug, Clone, Copy)]
pub struct Thermal {
    /// Natural log of the absolute-energy partition sum, divided by symmetry.
    pub log_partition: f64,
    /// Lowest retained energy including the supplied offset, in Hartree.
    /// It is a zero-point energy only if the potential minimum defines zero.
    pub ground_energy: f64,
    /// Mean energy including the offset, in Hartree; no translational PV term.
    pub energy: f64,
    /// Entropy in Hartree/K, including the conventional symmetry divisor.
    pub entropy: f64,
    /// Constant-volume heat capacity in Hartree/K.
    pub heat_capacity: f64,
    /// Helmholtz energy `U - T S`, in Hartree.
    pub helmholtz: f64,
}

impl Spectrum {
    /// Supplied Fourier constant, retained separately from relative eigenlevels.
    #[must_use]
    pub fn potential_offset(&self) -> Energy {
        Energy::hartree(self.offset)
    }

    /// Ascending energies relative to the supplied Fourier constant, in Hartree.
    #[must_use]
    pub fn levels_relative_to_offset(&self) -> &[f64] {
        &self.levels
    }

    /// Explicit maximum absolute Fourier wave number used for the projection.
    #[must_use]
    pub fn cutoff(&self) -> u32 {
        self.cutoff
    }

    /// Maximum absolute component of `H v - e v`, in Hartree.
    /// This algebraic residual does not bound omitted Fourier states.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.residual
    }

    /// Sum the retained states using ground-shifted Boltzmann weights.
    /// The symmetry division is a counting convention, not nuclear-spin or
    /// permutation-sector statistics; it may yield negative entropy at low T.
    ///
    /// # Errors
    /// Refuses nonpositive/nonfinite temperature, unrepresentable arithmetic
    /// and cancellation. No convergence verdict or tail bound is supplied.
    pub fn thermal(&self, ctx: &Ctx, temperature: f64) -> Result<Thermal> {
        ctx.check_cancelled()?;
        let kt = BOLTZMANN_HARTREE_PER_KELVIN * temperature;
        if !temperature.is_finite() || !kt.is_finite() || kt <= 0.0 {
            return Err(invalid("temperature and kT must be finite and positive"));
        }
        let e0 = self.levels[0];
        let mut sum = 0.;
        let mut weighted = 0.;
        for &e in &self.levels {
            ctx.check_cancelled()?;
            let x = finite(e - e0)? / kt;
            let w = (-x).exp();
            sum += w;
            if w > 0.0 {
                weighted += w * x;
            }
        }
        let mean = weighted / sum;
        let mut variance = 0.;
        for &e in &self.levels {
            ctx.check_cancelled()?;
            let x = finite(e - e0)? / kt;
            let w = (-x).exp();
            if w > 0.0 {
                variance += (w / sum) * (x - mean).powi(2);
            }
        }
        let log_shifted = sum.ln() - f64::from(self.symmetry).ln();
        let ground_energy = finite(self.offset + e0)?;
        let energy = finite(ground_energy + kt * mean)?;
        let entropy = finite(BOLTZMANN_HARTREE_PER_KELVIN * (log_shifted + mean))?;
        let answer = Thermal {
            log_partition: finite(log_shifted - ground_energy / kt)?,
            ground_energy,
            energy,
            entropy,
            heat_capacity: finite(BOLTZMANN_HARTREE_PER_KELVIN * variance)?,
            helmholtz: finite(energy - temperature * entropy)?,
        };
        ctx.check_cancelled()?;
        Ok(answer)
    }
}

/// Dense assembly, eigensolver and residual peak in fixed MiB classes.
/// Input storage and returned levels after the call are caller-owned.
///
/// # Errors
/// Refuses cutoffs outside `1..=MAX_CUTOFF`.
pub fn workspace_bytes(cutoff: u32) -> Result<u64> {
    if !(1..=MAX_CUTOFF).contains(&cutoff) {
        return Err(invalid("cutoff outside 1..=128"));
    }
    let n = u64::from(2 * cutoff + 1);
    Ok((80 * n * n + 4096 + (1 << 20) - 1) >> 20 << 20)
}

/// Solve a real Fourier projection of `-d²/(2I dtheta²) + V(theta)`.
/// Inertia is in electron-mass Bohr²; the angle has period `2 pi`.
/// The explicit positive symmetry divisor must divide every active harmonic.
/// Existing harmonic/quasi-RRHO calculations are not modified by this API.
///
/// # Errors
/// Refuses malformed/nonfinite input, incompatible symmetry, active harmonics
/// above the cutoff, insufficient memory, cancellation and numeric failure.
/// The finite-basis spectrum is not certified converged or physically accurate.
pub fn run(
    ctx: &Ctx,
    inertia: f64,
    potential: Fourier<'_>,
    cutoff: u32,
    symmetry: u32,
) -> Result<Spectrum> {
    ctx.check_cancelled()?;
    let bytes = workspace_bytes(cutoff)?;
    let kinetic = validate(inertia, potential, cutoff, symmetry)?;
    let _memory = Reservation::new(ctx, bytes)?;
    let mut h = assemble(ctx, kinetic, potential, cutoff)?;
    let scale = h.as_slice().iter().fold(0_f64, |s, v| s.max(v.abs()));
    if !scale.is_finite() || scale <= 0.0 {
        return Err(numeric());
    }
    for i in 0..h.rows() {
        ctx.check_cancelled()?;
        for j in 0..h.cols() {
            h.set(i, j, h.get(i, j) / scale);
        }
    }
    let (values, vectors) = eigh(ctx, &h)?;
    let residual = residual(ctx, &h, &values, &vectors)?;
    if residual > MAX_RESIDUAL {
        return Err(numeric());
    }
    let levels = values
        .into_iter()
        .map(|e| finite(e * scale))
        .collect::<Result<_>>()?;
    ctx.check_cancelled()?;
    Ok(Spectrum {
        offset: potential.offset.as_hartree(),
        levels,
        cutoff,
        symmetry,
        residual: finite(residual * scale)?,
    })
}

fn validate(inertia: f64, potential: Fourier<'_>, cutoff: u32, symmetry: u32) -> Result<f64> {
    let kinetic = 0.5 / inertia;
    if !inertia.is_finite()
        || inertia <= 0.0
        || !kinetic.is_finite()
        || kinetic <= 0.0
        || !potential.offset.as_hartree().is_finite()
        || potential.coefficients.len() > MAX_HARMONICS
        || symmetry == 0
        || symmetry > 64
    {
        return Err(invalid(
            "invalid inertia, potential extent/offset or symmetry (1..=64)",
        ));
    }
    for (i, pair) in potential.coefficients.iter().enumerate() {
        let [a, b] = pair.map(Energy::as_hartree);
        if !a.is_finite() || !b.is_finite() {
            return Err(invalid("nonfinite Fourier coefficient"));
        }
        if a != 0.0 || b != 0.0 {
            let harmonic = u32::try_from(i + 1).map_err(|_| invalid("harmonic overflow"))?;
            if harmonic > cutoff || !harmonic.is_multiple_of(symmetry) {
                return Err(invalid(
                    "active harmonic exceeds cutoff or violates symmetry",
                ));
            }
        }
    }
    Ok(kinetic)
}

/// Validate a supplied model without allocating or diagonalizing a matrix.
/// Workflow request validation shares the native domain instead of duplicating it.
///
/// # Errors
/// Refuses invalid cutoff, inertia, coefficients, offset or harmonic symmetry.
pub fn validate_model(
    inertia: f64,
    potential: Fourier<'_>,
    cutoff: u32,
    symmetry: u32,
) -> Result<()> {
    workspace_bytes(cutoff)?;
    validate(inertia, potential, cutoff, symmetry).map(|_| ())
}

fn components(index: usize) -> [(i32, Complex); 2] {
    if index == 0 {
        return [(0, Complex::ONE), (0, Complex::ZERO)];
    }
    let m = i32::try_from(index.div_ceil(2)).expect("bounded Fourier index");
    let a = std::f64::consts::FRAC_1_SQRT_2;
    if index % 2 == 1 {
        [(m, Complex::real(a)), (-m, Complex::real(a))]
    } else {
        [(m, Complex::new(0., -a)), (-m, Complex::new(0., a))]
    }
}

fn coefficient(potential: Fourier<'_>, difference: i32) -> Complex {
    if difference == 0 {
        return Complex::ZERO;
    }
    let index = usize::try_from(difference.unsigned_abs() - 1).expect("bounded mode difference");
    potential
        .coefficients
        .get(index)
        .map_or(Complex::ZERO, |pair| {
            Complex::new(
                0.5 * pair[0].as_hartree(),
                -0.5 * f64::from(difference.signum()) * pair[1].as_hartree(),
            )
        })
}

fn assemble(ctx: &Ctx, kinetic: f64, potential: Fourier<'_>, cutoff: u32) -> Result<Matrix<f64>> {
    let n = usize::try_from(2 * cutoff + 1).map_err(|_| invalid("matrix dimension"))?;
    let mut h = Matrix::square(n);
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..=i {
            let mut v = Complex::ZERO;
            for (k, a) in components(i) {
                for (l, b) in components(j) {
                    v += a.conj() * coefficient(potential, k - l) * b;
                }
            }
            let m = i.div_ceil(2) as f64;
            let value = finite(v.re + if i == j { m * m * kinetic } else { 0. })?;
            h.set(i, j, value);
            h.set(j, i, value);
        }
    }
    Ok(h)
}

fn residual(ctx: &Ctx, h: &Matrix<f64>, values: &[f64], vectors: &Matrix<f64>) -> Result<f64> {
    let mut largest = 0_f64;
    for (j, &e) in values.iter().enumerate() {
        ctx.check_cancelled()?;
        for i in 0..h.rows() {
            let hv: f64 = (0..h.cols()).map(|k| h.get(i, k) * vectors.get(k, j)).sum();
            largest = largest.max(finite(hv - e * vectors.get(i, j))?.abs());
        }
    }
    Ok(largest)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "thermo.rotor".into(),
        message: message.into(),
    }
}

fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(numeric())
    }
}

fn numeric() -> QError {
    QError::Numeric {
        operation: "hindered rotor".into(),
        message: "unrepresentable arithmetic or excessive normalized eigenpair residual".into(),
    }
}

#[cfg(test)]
mod tests;
