//! Direct-RPA correlation energies and σ-functionals of closed-shell
//! molecules, on the density-fitted polarisability of [`crate::gw`].
//!
//! # What is computed
//!
//! The correlation energy of the adiabatic-connection fluctuation–dissipation
//! theorem with the Hartree kernel only (direct RPA, dRPA), from the orbitals
//! and orbital energies of a converged mean-field reference the caller
//! supplies (Hartree–Fock or Kohn–Sham):
//!
//! ```text
//! E_c^RPA = (1/2π) ∫₀^∞ dν Tr[ln(1 − Π(iν)) + Π(iν)]
//! ```
//!
//! with `Π_PQ(iν) = −Σ_ia B^P_ia B^Q_ia · 4Δ_ia/(ν² + Δ_ia²)` the
//! independent-particle response in the fitted auxiliary basis
//! ([`crate::gw::screening`]; Ren et al. 2012). `Π` is negative semidefinite,
//! so with `σ ≥ 0` the eigenvalues of `−Π` the integrand is
//! `Σ_σ [ln(1 + σ) − σ] ≤ 0`. The trace is evaluated without the
//! eigenvalues, as `ln det(1 − Π) + Tr Π` from a Cholesky factor, which is
//! what PySCF's `gw/rpa.py` does.
//!
//! A **σ-functional** (Trushin, Thierbach and Görling 2021) keeps the same
//! eigenvalues and replaces the function of each by a fitted one,
//!
//! ```text
//! E_c^σ = −(1/2π) ∫₀^∞ dν Σ_σ [σ − ln(1 + σ) + H(σ)],   H(σ) = ∫₀^σ S(x) dx
//! ```
//!
//! with `S` a cubic spline whose knots and coefficients are published
//! ([`parameters`], [`spline`]). It is the dRPA energy plus the correction
//! `−(1/2π) ∫ Σ_σ H(σ)`; the dRPA part is computed exactly as without a
//! correction, so a spline that vanishes returns the dRPA energy bit for bit.
//!
//! The total energy is the Hartree–Fock energy functional evaluated on the
//! reference orbitals ("EXX") plus the correlation energy. The caller
//! supplies the first ([`Reference::exchange_energy`]): for a Hartree–Fock
//! reference it is the SCF energy, for a Kohn–Sham reference it has to be
//! evaluated; [`hartree_fock_energy`] does so over any three-index
//! factorisation.
//!
//! # The frequency quadrature and its check
//!
//! Gauss–Legendre nodes mapped to `[0, ∞)` by `ν = x₀(1 + t)/(1 − t)`
//! ([`crate::gw::ac::grid`], the rule of the G₀W₀ continuation). Every run
//! evaluates the whole integral a second time on a rule of two thirds as
//! many points; the difference of the two correlation energies is reported
//! ([`RpaResult::quadrature_spread`]), enters the budget as the numeric term,
//! and above the tolerance ([`RpaSettings::quadrature_tolerance`], per
//! correlated occupied orbital) the run is refused rather than returned.
//!
//! For the direct RPA the integrand is analytic in the mapped variable and
//! the rule converges geometrically: water in cc-pVDZ differs by 7·10⁻¹² Ha
//! between 50 and 34 points, and the spread prices the reported energy at
//! the error of a rule a third smaller ([`RPA_QUADRATURE_TOLERANCE`]).
//!
//! A σ-functional is different: its rule converges slowly. On the same
//! water σ(S1)@PBE0 differs by 2·10⁻⁵ Ha between 50 and 34 points and by
//! 2·10⁻⁶ Ha between 50 and 100 (`tests/rpa.rs` prints the ladder). The
//! likely cause, not isolated here, is that the correction is a spline
//! continuous with its first derivative only, so a higher derivative of the
//! integrand jumps wherever an eigenvalue crosses a knot. The
//! reference implementation runs the published parametrisations on one
//! rule, 50 points at a scale of 2.5 Ha, which is the default here, and
//! that rule is in effect part of the functional: another rule gives
//! another energy at this level. The check therefore runs with a looser
//! tolerance ([`SIGMA_QUADRATURE_TOLERANCE`]), which catches a rule that is
//! wrong for the system (a small gap) and not the slow convergence the
//! method lives with.
//!
//! The log-determinant and the trace cancel to second order in `Π`, which
//! leaves a rounding floor: on water the direct-RPA energies of rules from
//! 24 to 200 points scatter by 5·10⁻¹¹ Ha.
//!
//! # Error budget
//!
//! All heuristic, none calibrated:
//!
//! - **Method** — [`METHOD_FRACTION`] of the correlation energy, the
//!   convention of [`crate::mp2`]. It is a statement about the absolute
//!   energy; the merit of the direct RPA and of the σ-functionals, which
//!   were fitted to energy differences, is in energy differences, which this
//!   term does not describe. No calibration of either exists here.
//! - **Numeric** — the quadrature spread above.
//! - **Factorization** — [`RI_ERROR_PER_OCCUPIED`] per correlated occupied
//!   orbital for a fitted interaction, [`crate::gw::CHOLESKY_ERROR_FACTOR`]
//!   times the threshold for a Cholesky one.
//!
//! Orbital-basis incompleteness is not budgeted. RPA correlation energies
//! converge slowly with the basis, and the σ-functional parametrisations
//! were fitted in quadruple-zeta core-valence sets; a double-zeta number is
//! neither a basis-set limit nor what a parametrisation was made for.
//!
//! # What is not here
//!
//! - **Open shells**: refused by name ([`Reference::unpaired`]).
//! - Exchange beyond the Hartree kernel (SOSEX, RPAx, approximate exchange
//!   kernels), the scaled σ-functionals, self-consistency, and gradients.
//! - A check that the orbitals came from the functional a parametrisation
//!   was fitted for: this module sees orbitals, not functionals
//!   ([`Parametrisation::reference_functional`] tells a caller what to match).
//! - Job wiring: `qemicore-workflow`'s `rpa` module builds the reference, the
//!   exchange energy and the interaction; this module sees orbitals only.

use std::f64::consts::PI;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigvalsh;

use crate::gw::ac::grid;
use crate::gw::mo::admit;
use crate::gw::{CHOLESKY_ERROR_FACTOR, Interaction, MoTensor, Source, screening};

pub mod parameters;
pub mod spline;

pub use parameters::Parametrisation;
pub use spline::Spline;

/// Fraction of the correlation energy budgeted as the method error.
pub const METHOD_FRACTION: f64 = 0.5;

/// Auxiliary-basis error budgeted on a correlation energy from a fitted
/// interaction, Hartree per correlated occupied orbital. Heuristic: on water
/// in cc-pVDZ with cc-pVDZ-RIFIT the fitted dRPA correlation energy differs
/// from the one over a 10⁻¹⁰ Cholesky decomposition by 1.2·10⁻⁴ Ha for five
/// occupied orbitals (`tests/rpa.rs`); this is that with a factor of about
/// two.
pub const RI_ERROR_PER_OCCUPIED: f64 = 5e-5;

/// Largest difference between the direct-RPA correlation energies on the
/// full and on the two-thirds rule that is accepted by default, Hartree per
/// correlated occupied orbital. Water in cc-pVDZ: 1.3·10⁻¹² per orbital on
/// the default rule, 5·10⁻⁸ on PySCF's (40 points, x₀ = 0.5).
pub const RPA_QUADRATURE_TOLERANCE: f64 = 1e-7;

/// The same for a σ-functional, whose integrand is not smooth (module
/// documentation). On the default rule He, H₂, LiH and water in cc-pVDZ give
/// at most 6·10⁻⁶ Ha per occupied orbital over the nine parametrisations
/// (water, σ(S2)@PBE on Hartree–Fock orbitals: 2.8·10⁻⁵ Ha for five); this
/// is that with a factor of about nine.
pub const SIGMA_QUADRATURE_TOLERANCE: f64 = 5e-5;

/// An eigenvalue of `−Π` more negative than this fraction of the largest
/// (or of one, if that is larger) is refused; `−Π` is positive semidefinite
/// and anything below zero is rounding.
pub const NEGATIVE_EIGENVALUE: f64 = 1e-10;

/// The converged mean-field reference.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// MO coefficients, `nbf × nmo`, orbitals in columns.
    pub coefficients: &'a Matrix<f64>,
    /// Canonical orbital energies, occupied block first.
    pub orbital_energies: &'a [f64],
    /// Doubly occupied orbitals.
    pub occupied: usize,
    /// Unpaired electrons (multiplicity − 1); anything but zero is refused.
    pub unpaired: usize,
    /// The Hartree–Fock energy functional on these orbitals, nuclear
    /// repulsion included, Hartree: the SCF energy of a Hartree–Fock
    /// reference, the "EXX" energy of a Kohn–Sham one (e.g. from
    /// [`hartree_fock_energy`]).
    pub exchange_energy: f64,
}

/// The function of the eigenvalues `σ` that is integrated.
#[derive(Debug, Clone, PartialEq)]
pub enum Correction {
    /// Direct RPA: `ln(1 + σ) − σ` and nothing else.
    None,
    /// A published σ-functional parametrisation.
    Sigma(Parametrisation),
    /// A σ-functional with the caller's own correction spline.
    Spline(Spline),
}

/// Settings of a direct-RPA or σ-functional calculation.
#[derive(Debug, Clone, PartialEq)]
pub struct RpaSettings {
    /// Gauss–Legendre points on the imaginary axis.
    pub quadrature: usize,
    /// `x₀` of the map `ν = x₀(1 + t)/(1 − t)`, Hartree.
    pub scale: f64,
    /// Largest difference between the correlation energies on the full and
    /// on the two-thirds rule that is accepted, Hartree per correlated
    /// occupied orbital; `None` for [`RPA_QUADRATURE_TOLERANCE`] without a
    /// correction and [`SIGMA_QUADRATURE_TOLERANCE`] with one.
    pub quadrature_tolerance: Option<f64>,
    /// Lowest orbitals excluded from the response; `None` for all-electron.
    pub frozen_core: Option<usize>,
    /// Direct RPA or a σ-functional.
    pub correction: Correction,
}

// Written out so the card can bind each default to a literal (see
// `Mp2Settings`'s note in mp2.rs).
#[allow(clippy::derivable_impls)]
impl Default for RpaSettings {
    fn default() -> Self {
        Self {
            quadrature: 50,             // the sigma-functional reference implementation's nw
            scale: 2.5,                 // and its x0
            quadrature_tolerance: None, // 1e-7 (RPA) or 5e-5 (sigma) Ha per occupied orbital
            frozen_core: None,          // all-electron, as PySCF
            correction: Correction::None,
        }
    }
}

/// What a direct-RPA or σ-functional calculation produced. Energies in
/// Hartree.
#[derive(Debug, Clone)]
pub struct RpaResult {
    /// The reference's Hartree–Fock ("EXX") energy, as supplied.
    pub exchange_energy: f64,
    /// The direct-RPA correlation energy.
    pub rpa_correlation: f64,
    /// `−(1/2π) ∫ Σ_σ H(σ)`: what the σ-functional adds to the direct RPA.
    /// `None` without a correction.
    pub sigma_correction: Option<f64>,
    /// The correlation energy asked for: [`Self::rpa_correlation`], plus
    /// [`Self::sigma_correction`] when there is one.
    pub correlation: f64,
    /// `exchange_energy + correlation`.
    pub total: f64,
    /// The direct-RPA correlation energy summed over the eigenvalues,
    /// `(1/2π) ∫ Σ_σ [ln(1 + σ) − σ]`: equal to [`Self::rpa_correlation`] to
    /// rounding, and a check on the diagonalisation the correction is
    /// computed from. `None` without a correction (no eigenvalues are taken).
    pub rpa_from_eigenvalues: Option<f64>,
    /// The largest eigenvalue `σ` met at any frequency, when eigenvalues
    /// were taken: beyond a spline's last knot the correction is constant.
    pub largest_eigenvalue: Option<f64>,
    /// `|correlation − correlation on the two-thirds rule|`.
    pub quadrature_spread: f64,
    /// Points of the rule the energies were computed on.
    pub quadrature: usize,
    /// Points of the rule they were checked on.
    pub check_quadrature: usize,
    /// The parametrisation's label, `RPA` without a correction, or
    /// `σ(custom spline)`.
    pub functional: String,
    /// Orbitals excluded from the response.
    pub frozen_core: usize,
    /// Vectors of the interaction.
    pub rank: usize,
    /// The interaction's origin, owned.
    pub interaction: String,
    /// The error budget of [`Self::total`].
    pub budget: Budget,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// Points of the rule the integral is checked on: two thirds, rounded up.
#[must_use]
pub fn check_points(quadrature: usize) -> usize {
    (2 * quadrature).div_ceil(3)
}

/// Refuse an open shell by name.
fn check_scope(reference: &Reference<'_>) -> Result<()> {
    if reference.unpaired != 0 {
        return Err(QError::Unsupported {
            what: "open-shell RPA and sigma-functional correlation energies".into(),
            hint: Some("closed-shell references only".into()),
        });
    }
    Ok(())
}

/// The reference's arrays agree with each other and with the interaction.
fn check_reference(interaction: &Interaction<'_>, reference: &Reference<'_>) -> Result<()> {
    let nmo = reference.coefficients.cols();
    if reference.orbital_energies.len() != nmo {
        return Err(invalid(
            "rpa.reference",
            format!(
                "{nmo} orbitals and {} orbital energies",
                reference.orbital_energies.len()
            ),
        ));
    }
    if !(reference.orbital_energies.iter().all(|e| e.is_finite())
        && reference.exchange_energy.is_finite())
    {
        return Err(invalid(
            "rpa.reference",
            "a non-finite orbital energy or exchange energy".into(),
        ));
    }
    if reference.occupied == 0 || reference.occupied >= nmo {
        return Err(invalid(
            "rpa.reference.occupied",
            format!(
                "{} occupied of {nmo} orbitals: the response needs an occupied and a virtual \
                 orbital",
                reference.occupied
            ),
        ));
    }
    if interaction.nbf != reference.coefficients.rows() {
        return Err(invalid(
            "rpa.interaction",
            format!(
                "the interaction is over {} basis functions and the orbitals over {}",
                interaction.nbf,
                reference.coefficients.rows()
            ),
        ));
    }
    Ok(())
}

/// Validate the settings against the reference; return the frozen count.
fn check_settings(reference: &Reference<'_>, settings: &RpaSettings) -> Result<usize> {
    let frozen = settings.frozen_core.unwrap_or(0);
    if frozen >= reference.occupied {
        return Err(invalid(
            "rpa.frozen_core",
            format!(
                "{frozen} frozen of {} occupied orbitals leaves nothing to correlate",
                reference.occupied
            ),
        ));
    }
    if settings.quadrature < 3 {
        return Err(invalid(
            "rpa.quadrature",
            format!(
                "{} points: the rule and the two-thirds rule it is checked on must differ",
                settings.quadrature
            ),
        ));
    }
    if !(settings.scale.is_finite() && settings.scale > 0.0) {
        return Err(invalid(
            "rpa.scale",
            format!("{} must be positive and finite", settings.scale),
        ));
    }
    if let Some(tolerance) = settings.quadrature_tolerance
        && !(tolerance.is_finite() && tolerance > 0.0)
    {
        return Err(invalid(
            "rpa.quadrature_tolerance",
            format!("{tolerance} must be positive and finite"),
        ));
    }
    Ok(frozen)
}

/// The occupied–virtual gaps in the pair order of
/// [`MoTensor::occupied_virtual`], each positive.
fn gaps(energies: &[f64], first: usize, occupied: usize) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity((occupied - first) * (energies.len() - occupied));
    for i in first..occupied {
        for a in occupied..energies.len() {
            let gap = energies[a] - energies[i];
            if !(gap.is_finite() && gap > 0.0) {
                return Err(invalid(
                    "rpa.reference.orbital_energies",
                    format!(
                        "orbital {a} lies at or below occupied orbital {i} (gap {gap:.3e} Ha); \
                         the reference is not a gapped closed-shell ground state"
                    ),
                ));
            }
            out.push(gap);
        }
    }
    Ok(out)
}

/// One evaluation of the frequency integral.
#[derive(Debug, Clone, Copy)]
struct Integral {
    /// `(1/2π) ∫ [ln det(1 − Π) + Tr Π]`.
    rpa: f64,
    /// `(1/2π) ∫ Σ_σ [ln(1 + σ) − σ]`, when eigenvalues were taken.
    rpa_from_eigenvalues: f64,
    /// `−(1/2π) ∫ Σ_σ H(σ)`, when eigenvalues were taken.
    correction: f64,
    /// The largest eigenvalue met.
    largest: f64,
}

/// The integral on `points` nodes. Frequencies in ascending order, one after
/// the other; within one, the polarisability's rows are independent tasks
/// that own their output, so the result does not depend on the thread count.
fn integrate(
    ctx: &Ctx,
    ov: &[f64],
    naux: usize,
    gaps: &[f64],
    points: usize,
    scale: f64,
    spline: Option<&Spline>,
) -> Result<Integral> {
    let (nodes, weights) = grid(points, scale);
    let mut out = Integral {
        rpa: 0.0,
        rpa_from_eigenvalues: 0.0,
        correction: 0.0,
        largest: 0.0,
    };
    for (&nu, &weight) in nodes.iter().zip(&weights) {
        ctx.check_cancelled()?;
        let factor = weight / (2.0 * PI);
        let pi = screening::polarisability(ctx, ov, naux, gaps, nu)?;
        if let Some(spline) = spline {
            // −Π, symmetrised: its two triangles are the same sums with the
            // factors multiplied in a different order.
            admit(ctx, naux * naux)?;
            let mut negative = vec![0.0; naux * naux];
            for p in 0..naux {
                for q in 0..=p {
                    let mean = -0.5 * (pi[p * naux + q] + pi[q * naux + p]);
                    negative[p * naux + q] = mean;
                    negative[q * naux + p] = mean;
                }
            }
            let sigmas = eigvalsh(ctx, &Matrix::from_col_major(naux, naux, negative)?)?;
            let largest = sigmas.iter().copied().fold(0.0_f64, f64::max);
            let (mut from_eigenvalues, mut correction) = (0.0, 0.0);
            for &sigma in &sigmas {
                if sigma > 0.0 {
                    from_eigenvalues += sigma.ln_1p() - sigma;
                    correction -= spline.integral(sigma);
                } else if sigma < -NEGATIVE_EIGENVALUE * largest.max(1.0) {
                    return Err(QError::Numeric {
                        operation: "rpa eigenvalues of -Pi".into(),
                        message: format!(
                            "eigenvalue {sigma:.3e} at frequency {nu:.3e} Ha of a matrix that \
                             must be positive semidefinite"
                        ),
                    });
                }
            }
            out.rpa_from_eigenvalues += factor * from_eigenvalues;
            out.correction += factor * correction;
            out.largest = out.largest.max(largest);
        }
        let trace: f64 = (0..naux).map(|k| pi[k * naux + k]).sum();
        let mut dielectric = pi;
        for (k, value) in dielectric.iter_mut().enumerate() {
            let identity = if k / naux == k % naux { 1.0 } else { 0.0 };
            *value = identity - *value;
        }
        screening::cholesky(naux, &mut dielectric, "rpa log det (1 - Pi)")?;
        let log_det: f64 = (0..naux).map(|k| 2.0 * dielectric[k * naux + k].ln()).sum();
        out.rpa += factor * (log_det + trace);
    }
    Ok(out)
}

/// The fitting term of an interaction: its size, the budget's source line
/// and the result's description.
fn factorization(interaction: &Interaction<'_>, correlated: usize) -> (f64, String, String) {
    match interaction.source {
        Source::Fitted { auxiliary, offered } => (
            RI_ERROR_PER_OCCUPIED * correlated as f64,
            format!(
                "over the {auxiliary} fit ({} of {offered} auxiliary functions); \
                 {RI_ERROR_PER_OCCUPIED:.0e} Ha per correlated occupied orbital, measured on \
                 water with margin",
                interaction.rank
            ),
            format!("density fitting over {auxiliary}"),
        ),
        Source::Cholesky { threshold } => (
            CHOLESKY_ERROR_FACTOR * threshold,
            format!(
                "over a Cholesky decomposition at {threshold:.0e} ({} vectors); \
                 {CHOLESKY_ERROR_FACTOR} x threshold",
                interaction.rank
            ),
            format!("Cholesky decomposition at {threshold:.0e}"),
        ),
    }
}

/// The error budget of the total energy.
fn budget(functional: &str, correlation: f64, spread: f64, fit: &(f64, String, String)) -> Budget {
    let mut budget = Budget::new();
    budget.push(ErrorTerm {
        source: Some(format!(
            "{functional} correlation energy: {METHOD_FRACTION} x its magnitude, uncalibrated; \
             says nothing about energy differences"
        )),
        ..ErrorTerm::symmetric(
            TermKind::Method,
            METHOD_FRACTION * correlation,
            ConfidenceBasis::Heuristic,
        )
    });
    budget.push(ErrorTerm {
        source: Some(
            "frequency integration: the same integral on a Gauss-Legendre rule of two thirds \
             as many points"
                .into(),
        ),
        ..ErrorTerm::symmetric(TermKind::Numeric, spread, ConfidenceBasis::Heuristic)
    });
    budget.push(ErrorTerm {
        source: Some(format!("{functional} {}", fit.1)),
        ..ErrorTerm::symmetric(TermKind::Factorization, fit.0, ConfidenceBasis::Heuristic)
    });
    budget
}

/// The direct-RPA or σ-functional correlation and total energy over
/// `interaction` from `reference`.
///
/// # Errors
/// [`QError::Unsupported`] for an open shell; [`QError::InvalidInput`] for
/// an inconsistent reference or settings, a reference with a virtual level at
/// or below an occupied one, and a malformed correction spline;
/// [`QError::Numeric`] for a frequency integral whose two rules differ by
/// more than [`RpaSettings::quadrature_tolerance`], a negative eigenvalue of
/// `−Π` beyond rounding, or a failed factorisation or diagonalisation; memory
/// and cancellation errors propagate.
pub fn run(
    ctx: &Ctx,
    interaction: Interaction<'_>,
    reference: Reference<'_>,
    settings: &RpaSettings,
) -> Result<RpaResult> {
    let ctx = ctx.child("corr/rpa");
    check_scope(&reference)?;
    check_reference(&interaction, &reference)?;
    let frozen = check_settings(&reference, settings)?;
    let occupied = reference.occupied;
    let gaps = gaps(reference.orbital_energies, frozen, occupied)?;
    let (spline, functional) = match &settings.correction {
        Correction::None => (None, "RPA".to_string()),
        Correction::Sigma(p) => (Some(p.spline()?), p.label()),
        Correction::Spline(s) => (Some(s.clone()), "σ(custom spline)".to_string()),
    };
    let (ov, naux) = {
        let mo = MoTensor::transform(&ctx, &interaction, reference.coefficients)?;
        (mo.occupied_virtual(frozen, occupied), mo.naux)
    };
    let integrate = |points: usize| {
        integrate(
            &ctx,
            &ov,
            naux,
            &gaps,
            points,
            settings.scale,
            spline.as_ref(),
        )
    };
    let fine = integrate(settings.quadrature)?;
    let check_quadrature = check_points(settings.quadrature);
    let coarse = integrate(check_quadrature)?;
    let energy = |i: &Integral| {
        if spline.is_some() {
            i.rpa + i.correction
        } else {
            i.rpa
        }
    };
    let correlation = energy(&fine);
    let quadrature_spread = (correlation - energy(&coarse)).abs();
    let correlated = occupied - frozen;
    let tolerance = correlated as f64
        * settings
            .quadrature_tolerance
            .unwrap_or(if spline.is_some() {
                SIGMA_QUADRATURE_TOLERANCE
            } else {
                RPA_QUADRATURE_TOLERANCE
            });
    // Written so a NaN is refused too.
    if quadrature_spread.is_nan() || quadrature_spread > tolerance {
        return Err(QError::Numeric {
            operation: "rpa frequency quadrature".into(),
            message: format!(
                "the {functional} correlation energy is {correlation:.10} Ha on {} points and \
                 differs by {quadrature_spread:.3e} Ha on {check_quadrature}, above the \
                 tolerance {tolerance:.1e} Ha ({correlated} correlated occupied orbitals); \
                 raise rpa.quadrature",
                settings.quadrature
            ),
        });
    }
    let fit = factorization(&interaction, correlated);
    Ok(RpaResult {
        exchange_energy: reference.exchange_energy,
        rpa_correlation: fine.rpa,
        sigma_correction: spline.as_ref().map(|_| fine.correction),
        correlation,
        total: reference.exchange_energy + correlation,
        rpa_from_eigenvalues: spline.as_ref().map(|_| fine.rpa_from_eigenvalues),
        largest_eigenvalue: spline.as_ref().map(|_| fine.largest),
        quadrature_spread,
        quadrature: settings.quadrature,
        check_quadrature,
        budget: budget(&functional, correlation, quadrature_spread, &fit),
        functional,
        frozen_core: frozen,
        rank: interaction.rank,
        interaction: fit.2,
    })
}

/// The Hartree–Fock energy functional on closed-shell orbitals over a
/// three-index factorisation, nuclear repulsion included:
///
/// ```text
/// E = 2 Σ_i h_ii + Σ_P [2 (Σ_i B^P_ii)² − Σ_ij (B^P_ij)²] + E_nuc
/// ```
///
/// The "EXX" energy of a Kohn–Sham reference when `coefficients` are its
/// orbitals. Exact for a Cholesky interaction at a tight threshold; over a
/// fit it carries the fit's error in the Coulomb and exchange energies, which
/// for a correlation-fitting set is large: over cc-pVDZ-RIFIT the energy of
/// water lies 1.1·10⁻³ Ha, and of helium 1.2·10⁻³ Ha, below the exact one
/// (`tests/rpa.rs`). PySCF's `RPA.get_e_hf` makes the same choice (its
/// reference energy is fitted in the RPA's auxiliary basis) and this
/// function reproduces it; for a total energy, pass a Cholesky interaction
/// or a Coulomb–exchange fit here, or the SCF's own energy evaluation.
///
/// # Errors
/// [`QError::InvalidInput`] if the core Hamiltonian, the orbitals and the
/// interaction disagree on the basis size, or `occupied` is zero or exceeds
/// the orbital count; memory and cancellation errors propagate.
pub fn hartree_fock_energy(
    ctx: &Ctx,
    interaction: &Interaction<'_>,
    coefficients: &Matrix<f64>,
    occupied: usize,
    core_hamiltonian: &Matrix<f64>,
    nuclear_repulsion: f64,
) -> Result<f64> {
    let nbf = coefficients.rows();
    if core_hamiltonian.rows() != nbf || core_hamiltonian.cols() != nbf {
        return Err(invalid(
            "rpa.core_hamiltonian",
            format!(
                "a {}×{} core Hamiltonian over orbitals in {nbf} basis functions",
                core_hamiltonian.rows(),
                core_hamiltonian.cols()
            ),
        ));
    }
    if occupied == 0 || occupied > coefficients.cols() {
        return Err(invalid(
            "rpa.reference.occupied",
            format!("{occupied} occupied of {} orbitals", coefficients.cols()),
        ));
    }
    // Only the occupied columns are needed.
    let mut columns = Vec::with_capacity(nbf * occupied);
    for i in 0..occupied {
        columns.extend_from_slice(coefficients.column(i));
    }
    let occupied_orbitals = Matrix::from_col_major(nbf, occupied, columns)?;
    let one_electron: f64 = crate::gw::diagonal(core_hamiltonian, &occupied_orbitals)?
        .iter()
        .sum();
    let mo = MoTensor::transform(&ctx.child("corr/rpa/exx"), interaction, &occupied_orbitals)?;
    let (mut coulomb, mut exchange) = (0.0, 0.0);
    for aux in 0..mo.naux {
        let mut trace = 0.0;
        for i in 0..occupied {
            trace += mo.get(aux, i, i);
            for j in 0..occupied {
                let b = mo.get(aux, i, j);
                exchange += b * b;
            }
        }
        coulomb += trace * trace;
    }
    Ok(2.0 * one_electron + 2.0 * coulomb - exchange + nuclear_repulsion)
}
