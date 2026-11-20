//! Per-mode error bars on harmonic frequencies from an error model of the
//! Hessian, propagated to ZPE, enthalpy, entropy and free energy.
//!
//! # What is new here, and what is not
//!
//! The algebra is textbook first-order perturbation theory. A symmetric error
//! `δH` in the Hessian moves the mass-weighted eigenvalue `λ_k = ω_k²` by
//! `u_kᵀ δH̃ u_k`, with `u_k` the unit mass-weighted eigenvector and
//! `δH̃ = M^{-1/2} δH M^{-1/2}`, so `δω_k ≈ u_kᵀ δH̃ u_k / (2ω_k)`. What none
//! of the literature surveyed for this round does is close the loop: every
//! analytic Hessian stops its coupled-perturbed solve at a fixed residual and
//! every finite-difference Hessian uses a fixed step, and both report the
//! frequencies as exact. This module turns the error information the engine
//! already has — finite-difference asymmetry, a Richardson pair on the soft
//! columns, the gradient's own noise, or bounds from CPKS residuals built in
//! `qemicore-scf` — into a `σ(ω_k)` per mode and then into the error budget
//! of the thermochemistry, and it names which finite-difference columns to
//! refine to shrink the bars that matter (imaginary and IR-active modes).
//! Treat the priority claim as unverified until the probabilistic-numerics
//! literature (Hennig and co-workers' Bayesian quasi-Newton estimates) has
//! been checked; the research notes flagged it and did not search it.
//!
//! # Three kinds of error model, three kinds of answer
//!
//! - **A signed shift** `S` (for example the Richardson correction
//!   `H_R − H`): the predicted change `u_kᵀ S̃ u_k`, which is a correction,
//!   not a spread.
//! - **Element bounds** `|δH_ij| ≤ B_ij` (from CPKS residual norms, or
//!   `(4/3)|H(h) − H(h/2)|` on refined rows): the rigorous first-order bound
//!   `Σ_ij |u_ki| B̃_ij |u_kj|`.
//! - **Independent element standard deviations** `s_ij` (from asymmetry and
//!   gradient noise): `Var(δλ_k) = Σ_i u_ki⁴ s̃_ii² + Σ_{i<j} 4 u_ki² u_kj² s̃_ij²`.
//!
//! # Soft, near-zero and imaginary modes are reported honestly
//!
//! Because `σ(ω) ∝ 1/ω`, the first-order formula diverges at zero frequency.
//! Every eigenvalue-level half-width `h_λ` is mapped through the exact signed
//! map `ν(λ) = sign(λ) √|λ| · E_h/(hc)` instead: the reported half-width is
//! `(ν(λ + h_λ) − ν(λ − h_λ))/2`, which equals the first-order value for a
//! stiff mode and stays finite at zero. When `h_λ ≥ |λ|` the interval
//! straddles zero and [`ModeUncertainty::sign_resolved`] is false: the error
//! model cannot say whether the mode is real or imaginary. Such a mode is
//! never silently treated as either; [`propagate`] evaluates its thermal
//! contribution at both interval ends instead of differentiating.
//!
//! Near-degenerate modes (overlapping eigenvalue intervals) are not
//! perturbed one by one, since first-order theory for a degenerate level
//! diagonalizes the perturbation inside the level. Shifts are the
//! eigenvalues of `U_Cᵀ S̃ U_C`; bounds are the Gershgorin row-sum bound of
//! `|U_C|ᵀ B̃ |U_C|`, which bounds every eigenvalue of that block.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::{
    BOLTZMANN_HARTREE_PER_KELVIN, KILOGRAMS_PER_ELECTRON_MASS, METRES_PER_BOHR,
    WAVENUMBERS_PER_HARTREE,
};
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

use super::Vibrations;
use crate::hessian::probe;
// Grimme's damping exponent and averaging moment are taken from
// `crate::thermo` itself, so the closed-form derivatives below cannot drift
// from the function they differentiate; the
// `derivatives_match_finite_differences_of_thermo` test still checks the
// arithmetic against finite differences of `thermo::run`.
use crate::thermo::{
    AVERAGING_MOMENT_SI, Conditions, DAMPING_EXPONENT, EnthalpyModel, EntropyModel,
    LOW_FREQUENCY_WARNING,
};

/// An error model of a Cartesian Hessian, Hartree/Bohr². Any subset of the
/// three kinds may be present; each produces its own per-mode answer.
#[derive(Debug, Clone, Default)]
pub struct HessianError {
    /// A signed symmetric perturbation estimate.
    pub shift: Option<Matrix<f64>>,
    /// Element-wise bounds `|δH_ij| ≤ B_ij`, symmetric and nonnegative.
    pub bound: Option<Matrix<f64>>,
    /// Element-wise standard deviations of independent errors, symmetric.
    pub sigma: Option<Matrix<f64>>,
}

/// Inputs of the finite-difference noise model.
#[derive(Debug, Clone, Copy)]
pub struct FiniteDifferenceNoise<'a> {
    /// Central-difference step, bohr.
    pub step: f64,
    /// Standard deviation of each gradient component, Hartree/Bohr (from the
    /// SCF/CPKS convergence), if known.
    pub gradient_noise: Option<f64>,
    /// Richardson pair on some rows: refined coordinates and
    /// `|H(h) − H(h/2)|` (row `r` for coordinate `columns[r]`), as returned by
    /// [`crate::hessian::richardson::refine`].
    pub pair: Option<(&'a [usize], &'a Matrix<f64>)>,
    /// Whether the Hessian being assessed is the Richardson-refined one. If
    /// so the pair says the refined rows' truncation was removed and their
    /// noise is amplified by `√65/3` (the half-step difference carries twice
    /// the coarse one's noise: `√(16·4 + 1)/3`); if not, the pair bounds the
    /// unrefined rows' truncation by `(4/3)|H(h) − H(h/2)|`.
    pub refined: bool,
}

impl HessianError {
    /// Bounds from per-column bounds `b_c` (every element of column `c` of the
    /// error is at most `b_c`), symmetrized: `B_ij = (b_i + b_j)/2`.
    ///
    /// The form a CPKS residual estimate takes: the solve for perturbation
    /// `c` leaves a residual that bounds the error of Hessian column `c`.
    ///
    /// # Errors
    /// Refuses negative or nonfinite bounds.
    pub fn from_column_bounds(bounds: &[f64]) -> Result<Self> {
        if bounds.iter().any(|b| !b.is_finite() || *b < 0.0) {
            return Err(invalid("column bounds must be finite and nonnegative"));
        }
        let n = bounds.len();
        let mut m = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                m.set(i, j, 0.5 * (bounds[i] + bounds[j]));
            }
        }
        Ok(Self {
            bound: Some(m),
            ..Self::default()
        })
    }

    /// The finite-difference error model of a central-difference Hessian
    /// from its unsymmetrized matrix.
    ///
    /// - `sigma_ij² = (|H_ij − H_ji| / 2)² + g_ij²`: the two routes to a
    ///   mixed partial are independent estimates, so their difference has
    ///   √2 times the spread of each and their mean (what is reported) half
    ///   the difference. One sample per element makes this term a heuristic
    ///   scale, not an estimate with known confidence.
    /// - `g_ij` is the propagated gradient noise `ε`: one central-difference
    ///   route carries `ε√2/2h`; an off-diagonal element averages two routes
    ///   (`ε/2h`), a diagonal element has one (`ε/(√2 h)`). On a refined
    ///   Hessian a refined route carries `√65/3` times more, and an element
    ///   with exactly one refined index keeps the refined route alone (see
    ///   [`crate::hessian::richardson::refine`]), so it is not averaged.
    /// - `bound` (truncation) on the Richardson rows, mirrored, when the
    ///   assessed Hessian is the unrefined one.
    ///
    /// # Errors
    /// Refuses a non-square or nonfinite matrix, a nonpositive step and
    /// out-of-range pair rows.
    pub fn finite_difference(raw: &Matrix<f64>, noise: FiniteDifferenceNoise<'_>) -> Result<Self> {
        let n = raw.rows();
        if raw.cols() != n || !raw.all_finite() {
            return Err(invalid("a finite square raw Hessian is required"));
        }
        if !(noise.step.is_finite() && noise.step > 0.0) {
            return Err(invalid("the finite-difference step must be positive"));
        }
        // Noise of one central-difference route, `ε√2 / 2h`.
        let route = noise
            .gradient_noise
            .map_or(0.0, |e| e * std::f64::consts::SQRT_2 / (2.0 * noise.step));
        let mut refined_row = vec![false; n];
        let mut bound = None;
        if let Some((columns, pair)) = noise.pair {
            if pair.rows() != columns.len() || pair.cols() != n || columns.iter().any(|c| *c >= n) {
                return Err(invalid("Richardson pair rows do not match the Hessian"));
            }
            if noise.refined {
                for &c in columns {
                    refined_row[c] = true;
                }
            } else {
                let mut b: Matrix<f64> = Matrix::zeros(n, n);
                for (r, &c) in columns.iter().enumerate() {
                    for i in 0..n {
                        let t = 4.0 / 3.0 * pair.get(r, i);
                        b.set(c, i, b.get(c, i).max(t));
                        b.set(i, c, b.get(i, c).max(t));
                    }
                }
                bound = Some(b);
            }
        }
        let amplification = 65.0_f64.sqrt() / 3.0;
        let mut sigma = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                let a = 0.5 * (raw.get(i, j) - raw.get(j, i)).abs();
                let g = if i == j {
                    route * if refined_row[i] { amplification } else { 1.0 }
                } else {
                    match (refined_row[i], refined_row[j]) {
                        (false, false) => route * std::f64::consts::FRAC_1_SQRT_2,
                        (true, true) => route * amplification * std::f64::consts::FRAC_1_SQRT_2,
                        _ => route * amplification,
                    }
                };
                sigma.set(i, j, a.hypot(g));
            }
        }
        Ok(Self {
            shift: None,
            bound,
            sigma: Some(sigma),
        })
    }

    /// Sum of two independent error models: shifts and bounds add, standard
    /// deviations add in quadrature.
    ///
    /// # Errors
    /// Refuses mismatched shapes.
    pub fn combine(&self, other: &Self) -> Result<Self> {
        fn merge(
            a: Option<&Matrix<f64>>,
            b: Option<&Matrix<f64>>,
            f: fn(f64, f64) -> f64,
        ) -> Result<Option<Matrix<f64>>> {
            match (a, b) {
                (None, None) => Ok(None),
                (Some(x), None) | (None, Some(x)) => Ok(Some(x.clone())),
                (Some(x), Some(y)) => {
                    if x.rows() != y.rows() || x.cols() != y.cols() {
                        return Err(invalid("error models of different shapes"));
                    }
                    let mut out = x.clone();
                    for i in 0..x.rows() {
                        for j in 0..x.cols() {
                            out.set(i, j, f(x.get(i, j), y.get(i, j)));
                        }
                    }
                    Ok(Some(out))
                }
            }
        }
        Ok(Self {
            shift: merge(self.shift.as_ref(), other.shift.as_ref(), |a, b| a + b)?,
            bound: merge(self.bound.as_ref(), other.bound.as_ref(), |a, b| a + b)?,
            sigma: merge(self.sigma.as_ref(), other.sigma.as_ref(), f64::hypot)?,
        })
    }

    fn validate(&self, n: usize) -> Result<()> {
        for (name, m, nonnegative) in [
            ("shift", self.shift.as_ref(), false),
            ("bound", self.bound.as_ref(), true),
            ("sigma", self.sigma.as_ref(), true),
        ] {
            if let Some(m) = m {
                if m.rows() != n
                    || m.cols() != n
                    || !m.all_finite()
                    || !m.is_symmetric(1e-12 * m.max_abs().max(1e-300))
                {
                    return Err(invalid(&format!(
                        "{name} must be a finite symmetric {n}x{n} matrix"
                    )));
                }
                if nonnegative && m.as_slice().iter().any(|v| *v < 0.0) {
                    return Err(invalid(&format!("{name} must be nonnegative")));
                }
            }
        }
        if self.shift.is_none() && self.bound.is_none() && self.sigma.is_none() {
            return Err(invalid("an error model needs a shift, a bound or a sigma"));
        }
        Ok(())
    }
}

/// The error bar of one harmonic mode, in the order of
/// [`Vibrations::wavenumbers`].
#[derive(Debug, Clone, PartialEq)]
pub struct ModeUncertainty {
    /// Harmonic wavenumber, cm⁻¹, negative when imaginary.
    pub wavenumber: f64,
    /// Mass-weighted eigenvalue, Hartree/(Bohr² mₑ).
    pub eigenvalue: f64,
    /// Predicted signed change of the wavenumber under the shift model, cm⁻¹.
    pub shift: Option<f64>,
    /// First-order half-width under the bound model, cm⁻¹.
    pub bound: Option<f64>,
    /// Standard deviation under the independent-noise model, cm⁻¹.
    pub sigma: Option<f64>,
    /// `[ν(λ − h), ν(λ + h)]`, cm⁻¹, with `h` the bound if present, else two
    /// standard deviations.
    pub interval: [f64; 2],
    /// Whether the interval excludes zero, i.e. the error model resolves
    /// whether the mode is real or imaginary.
    pub sign_resolved: bool,
    /// Size of the near-degenerate cluster the mode was treated in (1 when
    /// isolated).
    pub cluster: usize,
}

/// Frequencies with their error bars.
#[derive(Debug, Clone)]
pub struct FrequencyUncertainty {
    /// The ordinary vibrational analysis of the Hessian.
    pub vibrations: Vibrations,
    /// One entry per wavenumber, same order.
    pub modes: Vec<ModeUncertainty>,
}

/// Per-mode frequency uncertainty of `hessian` under `error`.
///
/// # Errors
/// Propagates every error of [`super::run`] / [`super::run_with_masses`] and
/// refuses an error model of the wrong shape, asymmetric, nonfinite, negative
/// where a magnitude is required, or empty.
#[allow(
    clippy::too_many_lines,
    reason = "per-mode quantities, degenerate clusters and the wavenumber map share the same mode-indexed arrays"
)]
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    hessian: &Matrix<f64>,
    masses_u: Option<&[f64]>,
    error: &HessianError,
) -> Result<FrequencyUncertainty> {
    let n = 3 * mol.atoms.len();
    error.validate(n)?;
    let vibrations = match masses_u {
        Some(m) => super::run_with_masses(ctx, mol, hessian, m)?,
        None => super::run(ctx, mol, hessian)?,
    };
    let masses = probe::masses_au(mol, masses_u)?;
    let vectors = mass_weighted_vectors(&vibrations, &masses);
    let shift = error.shift.as_ref().map(|m| probe::mass_weight(m, &masses));
    let bound = error.bound.as_ref().map(|m| probe::mass_weight(m, &masses));
    let sigma = error.sigma.as_ref().map(|m| probe::mass_weight(m, &masses));
    let eigenvalues: Vec<f64> = vibrations
        .wavenumbers
        .iter()
        .map(|w| w.signum() * (w / WAVENUMBERS_PER_HARTREE).powi(2))
        .collect();
    let count = eigenvalues.len();

    // Eigenvalue-level quantities, au.
    let mut s_l = vec![0.0; count];
    let mut b_l = vec![0.0; count];
    let mut v_l = vec![0.0; count];
    let abs: Vec<Vec<f64>> = vectors
        .iter()
        .map(|u| u.iter().map(|x| x.abs()).collect())
        .collect();
    for k in 0..count {
        ctx.check_cancelled()?;
        if let Some(s) = &shift {
            s_l[k] = probe::dot(&vectors[k], &probe::mat_vec(s, &vectors[k]));
        }
        if let Some(b) = &bound {
            b_l[k] = probe::dot(&abs[k], &probe::mat_vec(b, &abs[k]));
        }
        if let Some(s) = &sigma {
            v_l[k] = variance(&vectors[k], &vectors[k], s);
        }
    }
    let has_bound = bound.is_some();
    let half_width = |b: f64, v: f64| if has_bound { b } else { 2.0 * v.sqrt() };
    let halves: Vec<f64> = (0..count).map(|k| half_width(b_l[k], v_l[k])).collect();

    // Near-degenerate clusters: overlapping eigenvalue intervals, chained.
    let mut cluster_of = vec![0usize; count];
    let mut clusters: Vec<Vec<usize>> = Vec::new();
    for k in 0..count {
        let joins = k > 0 && {
            let prev = k - 1;
            (eigenvalues[k] - eigenvalues[prev]).abs() <= halves[k] + halves[prev]
                || (eigenvalues[k] - eigenvalues[prev]).abs()
                    <= 1e-10 * eigenvalues[k].abs().max(eigenvalues[prev].abs())
        };
        match clusters.last_mut() {
            Some(last) if joins => last.push(k),
            _ => clusters.push(vec![k]),
        }
        cluster_of[k] = clusters.len() - 1;
    }
    for members in clusters.iter().filter(|c| c.len() > 1) {
        let m = members.len();
        if let Some(s) = &shift {
            let mut block = Matrix::zeros(m, m);
            for (a, &k) in members.iter().enumerate() {
                let sk = probe::mat_vec(s, &vectors[k]);
                for (b, &l) in members.iter().enumerate() {
                    block.set(a, b, probe::dot(&vectors[l], &sk));
                }
            }
            let (values, _) = probe::eigh_scaled(ctx, &block)?;
            for (a, &k) in members.iter().enumerate() {
                s_l[k] = values[a];
            }
        }
        if let Some(b) = &bound {
            let rows: Vec<f64> = members
                .iter()
                .map(|&k| {
                    let bk = probe::mat_vec(b, &abs[k]);
                    members.iter().map(|&l| probe::dot(&abs[l], &bk)).sum()
                })
                .collect();
            let worst = rows.iter().fold(0.0_f64, |a, v| a.max(*v));
            for &k in members {
                b_l[k] = worst;
            }
        }
        if let Some(s) = &sigma {
            let worst = members
                .iter()
                .map(|&k| {
                    members
                        .iter()
                        .map(|&l| variance(&vectors[k], &vectors[l], s))
                        .sum::<f64>()
                })
                .fold(0.0_f64, f64::max);
            for &k in members {
                v_l[k] = worst;
            }
        }
    }

    let modes = (0..count)
        .map(|k| {
            let lambda = eigenvalues[k];
            let width =
                |h: f64| 0.5 * (signed_wavenumber(lambda + h) - signed_wavenumber(lambda - h));
            let h = half_width(b_l[k], v_l[k]);
            ModeUncertainty {
                wavenumber: vibrations.wavenumbers[k],
                eigenvalue: lambda,
                shift: shift
                    .as_ref()
                    .map(|_| signed_wavenumber(lambda + s_l[k]) - signed_wavenumber(lambda)),
                bound: bound.as_ref().map(|_| width(b_l[k])),
                sigma: sigma.as_ref().map(|_| width(v_l[k].sqrt())),
                interval: [signed_wavenumber(lambda - h), signed_wavenumber(lambda + h)],
                sign_resolved: h < lambda.abs(),
                cluster: clusters[cluster_of[k]].len(),
            }
        })
        .collect();
    Ok(FrequencyUncertainty { vibrations, modes })
}

/// `Σ_i a_i² b_i² s_ii² + Σ_{i≠j} a_i² b_j² s_ij²`-type variance of
/// `aᵀ δH b` for independent symmetric element errors; for `a = b` it is
/// `Σ_i u_i⁴ s_ii² + Σ_{i<j} 4 u_i² u_j² s_ij²` exactly.
fn variance(a: &[f64], b: &[f64], s: &Matrix<f64>) -> f64 {
    let n = a.len();
    let mut total = 0.0;
    for i in 0..n {
        total += (a[i] * b[i] * s.get(i, i)).powi(2);
        for j in (i + 1)..n {
            // δH_ij = δH_ji: one random variable with coefficient
            // a_i b_j + a_j b_i.
            total += ((a[i] * b[j] + a[j] * b[i]) * s.get(i, j)).powi(2);
        }
    }
    total
}

/// Unit mass-weighted eigenvectors rebuilt from the Cartesian normal modes:
/// `u_i ∝ √m_i d_i`.
fn mass_weighted_vectors(vibrations: &Vibrations, masses: &[f64]) -> Vec<Vec<f64>> {
    vibrations
        .normal_modes
        .iter()
        .map(|mode| {
            let mut u: Vec<f64> = mode
                .displacements
                .iter()
                .zip(masses)
                .flat_map(|(d, m)| d.map(|x| x * m.sqrt()))
                .collect();
            let norm = probe::norm(&u);
            if norm > 0.0 {
                for x in &mut u {
                    *x /= norm;
                }
            }
            u
        })
        .collect()
}

/// `sign(λ) √|λ|` in cm⁻¹.
fn signed_wavenumber(lambda: f64) -> f64 {
    lambda.signum() * lambda.abs().sqrt() * WAVENUMBERS_PER_HARTREE
}

/// Whether every listed mode's half-width (bound if present, else σ) is at
/// or below `tolerance` cm⁻¹ — the stopping rule for a CPKS solve or a
/// finite-difference refinement loop.
#[must_use]
pub fn meets_tolerance(modes: &[ModeUncertainty], which: &[usize], tolerance: f64) -> bool {
    which.iter().all(|&k| {
        modes
            .get(k)
            .and_then(|m| m.bound.or(m.sigma))
            .is_some_and(|w| w <= tolerance)
    })
}

/// Derivatives of one positive mode's thermochemical contributions with
/// respect to its raw wavenumber (per cm⁻¹).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ModeSensitivity {
    /// `∂ZPE/∂ν` of the reported (undamped) ZPE, Hartree per cm⁻¹.
    pub zero_point_energy: f64,
    /// `∂U_vib/∂ν` above the zero point, as it enters `U` (interpolated
    /// toward `kT/2` under the Li et al. enthalpy models), Hartree per cm⁻¹.
    pub thermal: f64,
    /// `∂H/∂ν` (equal to `∂U/∂ν`), Hartree per cm⁻¹: `∂ZPE/∂ν + ∂U_vib/∂ν`,
    /// except under [`EnthalpyModel::HeadGordon`], whose energy carries the
    /// damped zero-point level `w ZPE` instead of the reported ZPE.
    pub enthalpy: f64,
    /// `∂S_vib/∂ν`, Hartree/K per cm⁻¹.
    pub entropy: f64,
    /// `∂G/∂ν = ∂H/∂ν − T ∂S/∂ν`, Hartree per cm⁻¹.
    pub gibbs: f64,
}

/// One mode's contributions to the reported ZPE, the thermal vibrational
/// energy as it enters `U`, the zero-point level as it enters `U`, and
/// S_vib, with the same scale and enthalpy-model conventions as
/// [`crate::thermo`]; zero for a nonpositive mode, which thermo drops.
fn contributions(raw: f64, c: &Conditions) -> [f64; 4] {
    if raw <= 0.0 {
        return [0.0; 4];
    }
    let kt = BOLTZMANN_HARTREE_PER_KELVIN * c.temperature;
    let zpe = 0.5 * raw * c.zpe_scale.unwrap_or(c.frequency_scale) / WAVENUMBERS_PER_HARTREE;
    let nu_t = raw * c.thermal_scale.unwrap_or(c.frequency_scale);
    let eps_t = nu_t / WAVENUMBERS_PER_HARTREE;
    let harmonic_thermal = eps_t / (eps_t / kt).exp_m1();
    // Li et al.'s interpolation, weighted on the thermal wavenumber as thermo
    // weights it.
    let (thermal, zpe_in_energy) = match c.enthalpy_model {
        EnthalpyModel::Harmonic => (harmonic_thermal, zpe),
        EnthalpyModel::HeadGordon | EnthalpyModel::HeadGordonUndampedZpe => {
            let w = damping(nu_t);
            let thermal = w * harmonic_thermal + (1.0 - w) * 0.5 * kt;
            let zero = if c.enthalpy_model == EnthalpyModel::HeadGordon {
                w * zpe
            } else {
                zpe
            };
            (thermal, zero)
        }
    };
    let nu_s = raw * c.entropy_scale.unwrap_or(c.frequency_scale);
    let eps_s = nu_s / WAVENUMBERS_PER_HARTREE;
    let x = eps_s / kt;
    let harmonic = BOLTZMANN_HARTREE_PER_KELVIN * (x / x.exp_m1() - (-x).exp_m1().abs().ln());
    let entropy = match c.entropy_model {
        EntropyModel::Harmonic => harmonic,
        EntropyModel::QuasiRrho => {
            let w = damping(nu_s);
            w * harmonic + (1.0 - w) * free_rotor(eps_s, kt)
        }
    };
    [zpe, thermal, zpe_in_energy, entropy]
}

fn damping(nu: f64) -> f64 {
    1.0 / (1.0 + (LOW_FREQUENCY_WARNING / nu).powi(DAMPING_EXPONENT))
}

fn averaging_moment() -> f64 {
    AVERAGING_MOMENT_SI / (KILOGRAMS_PER_ELECTRON_MASS * METRES_PER_BOHR * METRES_PER_BOHR)
}

fn free_rotor(eps: f64, kt: f64) -> f64 {
    let b = averaging_moment();
    let mu = 1.0 / (2.0 * eps);
    let eff = mu * b / (mu + b);
    BOLTZMANN_HARTREE_PER_KELVIN * (0.5 + 0.5 * (std::f64::consts::TAU * eff * kt).ln())
}

/// Closed-form derivatives of a positive mode's harmonic (or quasi-RRHO)
/// contributions, matching [`crate::thermo`]'s scale conventions.
///
/// With `ε = hcν` (scaled per term) and `x = ε/kT`:
/// `∂ZPE/∂ε = ½`, `∂U/∂ε = 1/(eˣ−1) − x eˣ/(eˣ−1)²`,
/// `∂S/∂ε = −(1/T) x eˣ/(eˣ−1)²`, so for unscaled harmonic modes
/// `∂G/∂ε = ½ coth(x/2)`. Quasi-RRHO adds the damping derivative
/// `∂w/∂ν = 4ν₀⁴ w²/ν⁵` times `(S_h − S_r)` and the free-rotor term
/// `∂S_r/∂ε = −k μB/(μ+B)` with `μ = 1/(2ε)`.
///
/// A nonpositive wavenumber has zero sensitivity (thermo drops it).
#[must_use]
pub fn sensitivity(raw: f64, conditions: &Conditions) -> ModeSensitivity {
    if raw <= 0.0 || !raw.is_finite() {
        return ModeSensitivity::default();
    }
    let c = conditions;
    let t = c.temperature;
    let kt = BOLTZMANN_HARTREE_PER_KELVIN * t;
    let zs = c.zpe_scale.unwrap_or(c.frequency_scale);
    let ts = c.thermal_scale.unwrap_or(c.frequency_scale);
    let ss = c.entropy_scale.unwrap_or(c.frequency_scale);
    let zero_point_energy = 0.5 * zs / WAVENUMBERS_PER_HARTREE;

    let x = raw * ts / WAVENUMBERS_PER_HARTREE / kt;
    let em1 = x.exp_m1();
    let harmonic_thermal = ts / WAVENUMBERS_PER_HARTREE * (1.0 / em1 - x * x.exp() / (em1 * em1));
    // Li et al.: E = w(ν_t) E_h + (1 − w) kT/2 with ν_t the thermal
    // wavenumber, so ∂E = ∂w (E_h − kT/2) + w ∂E_h; eq 4 damps ½hν too.
    let (thermal, zero_point_in_energy) = match c.enthalpy_model {
        EnthalpyModel::Harmonic => (harmonic_thermal, zero_point_energy),
        EnthalpyModel::HeadGordon | EnthalpyModel::HeadGordonUndampedZpe => {
            let nu_t = raw * ts;
            let w = damping(nu_t);
            let dw = ts
                * f64::from(DAMPING_EXPONENT)
                * LOW_FREQUENCY_WARNING.powi(DAMPING_EXPONENT)
                * w
                * w
                / nu_t.powi(DAMPING_EXPONENT + 1);
            let e_h = kt * x / em1;
            let thermal = dw * (e_h - 0.5 * kt) + w * harmonic_thermal;
            let zero = if c.enthalpy_model == EnthalpyModel::HeadGordon {
                dw * 0.5 * raw * zs / WAVENUMBERS_PER_HARTREE + w * zero_point_energy
            } else {
                zero_point_energy
            };
            (thermal, zero)
        }
    };

    let nu_s = raw * ss;
    let eps_s = nu_s / WAVENUMBERS_PER_HARTREE;
    let xs = eps_s / kt;
    let em1s = xs.exp_m1();
    let ds_h = -(ss / WAVENUMBERS_PER_HARTREE) / t * xs * xs.exp() / (em1s * em1s);
    let entropy = match c.entropy_model {
        EntropyModel::Harmonic => ds_h,
        EntropyModel::QuasiRrho => {
            let w = damping(nu_s);
            let dw = ss
                * f64::from(DAMPING_EXPONENT)
                * LOW_FREQUENCY_WARNING.powi(DAMPING_EXPONENT)
                * w
                * w
                / nu_s.powi(DAMPING_EXPONENT + 1);
            let s_h = BOLTZMANN_HARTREE_PER_KELVIN * (xs / em1s - (-xs).exp_m1().abs().ln());
            let s_r = free_rotor(eps_s, kt);
            let b = averaging_moment();
            let mu = 1.0 / (2.0 * eps_s);
            let ds_r =
                -(ss / WAVENUMBERS_PER_HARTREE) * BOLTZMANN_HARTREE_PER_KELVIN * mu * b / (mu + b);
            dw * (s_h - s_r) + w * ds_h + (1.0 - w) * ds_r
        }
    };
    let enthalpy = zero_point_in_energy + thermal;
    ModeSensitivity {
        zero_point_energy,
        thermal,
        enthalpy,
        entropy,
        gibbs: enthalpy - t * entropy,
    }
}

/// One propagated thermochemical error.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Propagated {
    /// Quadrature sum of per-mode `|∂X/∂ν| σ_ν` (independent modes).
    pub sigma: Option<f64>,
    /// Linear sum of per-mode `|∂X/∂ν| b_ν` (fully correlated, worst case).
    pub bound: Option<f64>,
    /// `Σ ∂X/∂ν s_ν` under the shift model.
    pub shift: Option<f64>,
}

/// Error budget of the vibrational thermochemistry.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ThermoUncertainty {
    /// ZPE, Hartree.
    pub zero_point_energy: Propagated,
    /// Thermal vibrational energy above the zero point, Hartree.
    pub thermal: Propagated,
    /// Enthalpy, Hartree.
    pub enthalpy: Propagated,
    /// Vibrational entropy, Hartree/K.
    pub entropy: Propagated,
    /// Gibbs free energy, Hartree.
    pub gibbs: Propagated,
    /// Modes whose sign is unresolved; their contributions were evaluated at
    /// both interval ends rather than differentiated.
    pub unresolved_modes: Vec<usize>,
}

/// Propagate per-mode frequency errors to the thermochemistry under the
/// given conditions.
///
/// Errors of different modes that come from one Hessian are correlated, so
/// [`Propagated::bound`] (linear sum) is the conservative figure;
/// [`Propagated::sigma`] assumes independence. For a mode whose sign is
/// unresolved the contribution `max(|X(ν±h) − X(ν)|)` is used in place of
/// the derivative, with `X(ν ≤ 0) = 0` as in [`crate::thermo`].
///
/// # Errors
/// Refuses invalid conditions.
pub fn propagate(modes: &[ModeUncertainty], conditions: &Conditions) -> Result<ThermoUncertainty> {
    conditions.validate()?;
    let t = conditions.temperature;
    let mut out = ThermoUncertainty::default();
    let has = |f: fn(&ModeUncertainty) -> Option<f64>| modes.iter().any(|m| f(m).is_some());
    let (has_sigma, has_bound, has_shift) = (has(|m| m.sigma), has(|m| m.bound), has(|m| m.shift));
    let mut acc = [[0.0_f64; 3]; 5]; // [quantity][sigma², bound, shift]
    for (k, m) in modes.iter().enumerate() {
        let nu = m.wavenumber;
        let values = |raw: f64| {
            let [z, u, z_energy, s] = contributions(raw, conditions);
            [z, u, z_energy + u, s, z_energy + u - t * s]
        };
        if m.sign_resolved {
            let d = sensitivity(nu, conditions);
            let ds = [
                d.zero_point_energy,
                d.thermal,
                d.enthalpy,
                d.entropy,
                d.gibbs,
            ];
            for (q, dq) in ds.iter().enumerate() {
                if let Some(s) = m.sigma {
                    acc[q][0] += (dq * s).powi(2);
                }
                if let Some(b) = m.bound {
                    acc[q][1] += (dq * b).abs();
                }
                if let Some(s) = m.shift {
                    acc[q][2] += dq * s;
                }
            }
        } else {
            out.unresolved_modes.push(k);
            let centre = values(nu);
            let spread = |h: f64| {
                let (lo, hi) = (values(nu - h), values(nu + h));
                std::array::from_fn::<f64, 5, _>(|q| {
                    (lo[q] - centre[q]).abs().max((hi[q] - centre[q]).abs())
                })
            };
            if let Some(s) = m.sigma {
                let d = spread(s);
                for q in 0..5 {
                    acc[q][0] += d[q] * d[q];
                }
            }
            if let Some(b) = m.bound {
                let d = spread(b);
                for q in 0..5 {
                    acc[q][1] += d[q];
                }
            }
            if let Some(s) = m.shift {
                let moved = values(nu + s);
                for q in 0..5 {
                    acc[q][2] += moved[q] - centre[q];
                }
            }
        }
    }
    let make = |a: [f64; 3]| Propagated {
        sigma: has_sigma.then(|| a[0].sqrt()),
        bound: has_bound.then_some(a[1]),
        shift: has_shift.then_some(a[2]),
    };
    out.zero_point_energy = make(acc[0]);
    out.thermal = make(acc[1]);
    out.enthalpy = make(acc[2]);
    out.entropy = make(acc[3]);
    out.gibbs = make(acc[4]);
    Ok(out)
}

/// One finite-difference coordinate and how much refining it would shrink
/// the target modes' error bars.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColumnPriority {
    /// Cartesian coordinate (a raw-matrix row / Hessian column).
    pub column: usize,
    /// Predicted reduction of the summed half-widths of the target modes,
    /// cm⁻¹, if this column's error were removed entirely.
    pub reduction: f64,
    /// The target mode that gains most.
    pub dominant_mode: usize,
}

/// Modes worth certifying: every imaginary mode, plus every mode whose IR
/// intensity (km/mol, in wavenumber order) is at least `ir_threshold`.
#[must_use]
pub fn targets(
    vibrations: &Vibrations,
    intensities: Option<&[Option<f64>]>,
    ir_threshold: f64,
) -> Vec<usize> {
    (0..vibrations.wavenumbers.len())
        .filter(|&k| {
            vibrations.wavenumbers[k] < 0.0
                || intensities
                    .and_then(|i| i.get(k).copied().flatten())
                    .is_some_and(|i| i >= ir_threshold)
        })
        .collect()
}

/// Rank finite-difference columns by how much refining each would shrink the
/// error bars of the `target` modes (indices into the wavenumbers).
///
/// The magnitude model is the bound if present, else the standard deviation,
/// and the reduction is that of the matching per-mode figure
/// ([`ModeUncertainty::bound`], else [`ModeUncertainty::sigma`]). Removing
/// column `c`'s error lowers mode `k`'s eigenvalue bound by
/// `2|u_kc| Σ_j B̃_cj |u_kj| − u_kc² B̃_cc`, or its eigenvalue variance by
/// `u_kc⁴ s̃_cc² + Σ_{j≠c} 4 u_kc² u_kj² s̃_cj²`; the wavenumber reduction is
/// taken through the same exact signed map as the bars themselves, so soft
/// and imaginary modes are neither over- nor under-weighted by a
/// linearization.
///
/// # Errors
/// Those of [`run`], plus refusal of an error model with neither bound nor
/// sigma and of an out-of-range target.
pub fn refinement_priority(
    ctx: &Ctx,
    mol: &Molecule,
    hessian: &Matrix<f64>,
    masses_u: Option<&[f64]>,
    error: &HessianError,
    target: &[usize],
) -> Result<Vec<ColumnPriority>> {
    let n = 3 * mol.atoms.len();
    error.validate(n)?;
    let magnitude = error
        .bound
        .as_ref()
        .or(error.sigma.as_ref())
        .ok_or_else(|| invalid("refinement priority needs a bound or a sigma"))?;
    let is_bound = error.bound.is_some();
    let vibrations = match masses_u {
        Some(m) => super::run_with_masses(ctx, mol, hessian, m)?,
        None => super::run(ctx, mol, hessian)?,
    };
    if target.iter().any(|k| *k >= vibrations.wavenumbers.len()) {
        return Err(invalid("a target mode is out of range"));
    }
    let masses = probe::masses_au(mol, masses_u)?;
    let b = probe::mass_weight(magnitude, &masses);
    let vectors = mass_weighted_vectors(&vibrations, &masses);
    let mut out: Vec<ColumnPriority> = (0..n)
        .map(|column| ColumnPriority {
            column,
            reduction: 0.0,
            dominant_mode: target.first().copied().unwrap_or(0),
        })
        .collect();
    let mut best = vec![0.0_f64; n];
    for &k in target {
        let lambda = vibrations.wavenumbers[k].signum()
            * (vibrations.wavenumbers[k] / WAVENUMBERS_PER_HARTREE).powi(2);
        let u = &vectors[k];
        let abs: Vec<f64> = u.iter().map(|x| x.abs()).collect();
        let bu = probe::mat_vec(&b, &abs);
        let total = if is_bound {
            probe::dot(&abs, &bu)
        } else {
            variance(u, u, &b)
        };
        let width = |h: f64| 0.5 * (signed_wavenumber(lambda + h) - signed_wavenumber(lambda - h));
        // Eigenvalue half-width from the model's total: the bound itself, or
        // one standard deviation.
        let half = |t: f64| if is_bound { t } else { t.max(0.0).sqrt() };
        let full = width(half(total));
        for c in 0..n {
            let removed = if is_bound {
                2.0 * abs[c] * bu[c] - abs[c] * abs[c] * b.get(c, c)
            } else {
                (0..n)
                    .map(|j| {
                        let coefficient = if j == c {
                            u[c] * u[c]
                        } else {
                            2.0 * u[c] * u[j]
                        };
                        (coefficient * b.get(c, j)).powi(2)
                    })
                    .sum()
            }
            .max(0.0);
            let gain = full - width(half((total - removed).max(0.0)));
            out[c].reduction += gain;
            if gain > best[c] {
                best[c] = gain;
                out[c].dominant_mode = k;
            }
        }
    }
    out.sort_by(|a, b| {
        b.reduction
            .total_cmp(&a.reduction)
            .then(a.column.cmp(&b.column))
    });
    Ok(out)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "vibrations.uncertainty".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
