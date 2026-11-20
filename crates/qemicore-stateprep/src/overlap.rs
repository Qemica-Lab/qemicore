//! Overlap analysis: how much of the ground state an initial state holds.
//!
//! Phase estimation started from `|ψ⟩` returns the ground energy with
//! probability `p₀ = |⟨ψ₀|ψ⟩|²`. That number decides whether the algorithm is
//! worth running, it decays on exactly the strongly correlated systems the
//! algorithm is wanted for, and it is not available from the trial state
//! alone. This module reports what *is* available, and labels every figure
//! with what kind of statement it is.
//!
//! # What is reported, and how sure it is
//!
//! - **Exact.** The norm, energy `E = ⟨ψ|H|ψ⟩` and variance
//!   `σ² = ⟨ψ|H²|ψ⟩ − E²` of the trial state, from the action of the
//!   Hamiltonian on its determinants. When the particle sector is small
//!   enough to diagonalise ([`crate::exact`]), also the ground energy, the
//!   gap to the next level of the sector and `p₀` itself. A ground level
//!   that is degenerate within [`DEGENERACY_TOLERANCE`] has no single ground
//!   vector, and the weight of the trial state in the two lowest states
//!   found is reported with that said.
//! - **Rigorous lower bounds**, when the caller supplies spectral
//!   information. With a lower bound `E₁` on the first excited level and
//!   `E < E₁`:
//!   - the *Eckart bound* `p₀ ≥ (E₁ − E)/(E₁ − E₀)`, which also needs a lower
//!     bound `E₀` on the ground energy (Eckart 1930). It follows from
//!     `E ≥ p₀E₀ + (1 − p₀)E₁` and stays valid when both levels are replaced
//!     by lower bounds, because the right-hand side increases with each.
//!   - the *variance bound* `p₀ ≥ 1 − σ²/(E₁ − E)²`, which needs only `E₁`:
//!     every excited level is at least `E₁ − E` away from `E`, so the excited
//!     weight is at most `σ²/(E₁ − E)²`.
//!
//!   These are theorems *given the inputs*. A variational energy is an upper
//!   bound and is not a valid `E₀` here; the report records which inputs
//!   were supplied and cannot check that they are bounds.
//! - **Estimates.** The same Eckart expression evaluated with an *estimated*
//!   ground energy and gap (a converged DMRG energy, say) is returned as an
//!   estimate and never as a bound. [`extrapolate`] fits the overlap of the
//!   trial state with matrix-product states of growing bond dimension
//!   against their discarded weight and reads off the intercept; that is an
//!   extrapolation with no error bar, and it says so.
//!
//! # Repetitions
//!
//! With success probability `p` per run, `1/p` runs are needed on average
//! for one success and `⌈ln(1 − c)/ln(1 − p)⌉` for at least one success with
//! confidence `c`. [`Qpe`] gives both for the best figure available and
//! carries that figure's kind: from an exact `p₀` the counts are exact for
//! ideal phase estimation, from a lower bound they are upper bounds, from an
//! estimate they are estimates. Ideal means the ground level is resolved
//! from the rest of the spectrum; leakage from a finite phase register is
//! not modelled here.

use std::collections::BTreeMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;

pub mod estimator;

use crate::exact::{self, apply_to_determinant, sector_dimension};
use crate::expansion::Expansion;
use crate::mps::Mps;
use crate::system::{System, invalid};

/// How far the squared norm of a trial state may sit from one.
pub const NORM_TOLERANCE: f64 = 1e-8;

/// Gap, relative to `max(1, |E₀|)`, below which the ground level of the
/// sector is treated as degenerate.
pub const DEGENERACY_TOLERANCE: f64 = 1e-8;

/// Confidence used for the repetition count when the caller names none.
pub const DEFAULT_CONFIDENCE: f64 = 0.95;

/// Most determinants a trial state may have for its energy and variance to
/// be evaluated.
pub const MAX_TRIAL_DETERMINANTS: usize = 1 << 16;

/// A trial state.
#[derive(Debug, Clone, Copy)]
pub enum Trial<'a> {
    /// A determinant expansion.
    Determinants(&'a Expansion),
    /// A matrix-product state, analysed through its determinant expansion.
    Mps(&'a Mps),
}

/// What kind of statement a figure is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Computed exactly, to rounding.
    Exact,
    /// A rigorous lower bound on the overlap, given that the spectral inputs
    /// the caller supplied are themselves lower bounds.
    LowerBound,
    /// An estimate with no guarantee in either direction.
    Estimate,
}

/// How an analysis is carried out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Confidence `c` of the repetition count, in `(0, 1)`.
    pub confidence: f64,
    /// Diagonalise the sector when it is within the ceiling of
    /// [`crate::exact`]. When `false`, or when the sector is too large, the
    /// report holds no exact overlap.
    pub exact: bool,
    /// A lower bound on the ground energy of the sector, core included.
    pub ground_lower_bound: Option<f64>,
    /// A lower bound on the first excited level of the sector, core included.
    pub excited_lower_bound: Option<f64>,
    /// An estimate of the ground energy, core included (a DMRG energy, say).
    pub ground_estimate: Option<f64>,
    /// An estimate of the gap to the first excited level.
    pub gap_estimate: Option<f64>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            confidence: DEFAULT_CONFIDENCE,
            exact: true,
            ground_lower_bound: None,
            excited_lower_bound: None,
            ground_estimate: None,
            gap_estimate: None,
        }
    }
}

/// The exact spectrum of the sector and the trial state's place in it.
#[derive(Debug, Clone, PartialEq)]
pub struct Exact {
    /// The ground energy, core included.
    pub ground_energy: f64,
    /// The next level of the sector, `None` when the sector has one state.
    pub excited_energy: Option<f64>,
    /// Whether the two lowest levels coincide within
    /// [`DEGENERACY_TOLERANCE`].
    pub degenerate: bool,
    /// `|⟨ψ₀|ψ⟩|²` for a non-degenerate ground state. For a degenerate one,
    /// the weight of the trial state in the two lowest states found, which
    /// is the weight in the ground level only if that level is twofold.
    pub overlap: f64,
}

/// The repetitions phase estimation needs, from one overlap figure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qpe {
    /// The overlap the counts were computed from.
    pub success_probability: f64,
    /// What kind of figure that overlap is; the counts inherit it, with a
    /// lower bound on the overlap giving upper bounds on the counts.
    pub kind: Kind,
    /// `1/p`: runs per success on average.
    pub expected_repetitions: f64,
    /// The confidence the next count is for.
    pub confidence: f64,
    /// `⌈ln(1 − c)/ln(1 − p)⌉`: runs for at least one success with
    /// confidence `c`.
    pub repetitions_for_confidence: f64,
}

/// What is known about a trial state's overlap with the ground state.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// Number of determinants the trial state was analysed as.
    pub determinants: usize,
    /// `⟨ψ|ψ⟩`. Exact.
    pub norm_squared: f64,
    /// `⟨ψ|H|ψ⟩/⟨ψ|ψ⟩`, core included. Exact.
    pub energy: f64,
    /// `⟨ψ|H²|ψ⟩/⟨ψ|ψ⟩ − E²`. Exact.
    pub variance: f64,
    /// The exact spectrum and overlap, when the sector was diagonalised.
    pub exact: Option<Exact>,
    /// The Eckart lower bound, when both spectral bounds were supplied and
    /// the trial energy lies below the excited one. May be negative, in
    /// which case it says nothing.
    pub eckart_bound: Option<f64>,
    /// The variance lower bound, when the excited bound was supplied and the
    /// trial energy lies below it. May be negative.
    pub variance_bound: Option<f64>,
    /// The Eckart expression with the estimated ground energy and gap.
    pub estimate: Option<f64>,
    /// An interval `[lower, upper]` the estimator states around
    /// [`Report::estimate`] — a calibrated (conformal) interval of a learned
    /// estimator, say. Still an estimate: a coverage statement over the
    /// estimator's calibration set, never a bound on this state. `None`
    /// from [`run`], which states none.
    pub estimate_interval: Option<[f64; 2]>,
    /// The repetition counts from the best figure available: the exact
    /// overlap, else the larger of the bounds, else the estimate. `None`
    /// when no figure is positive.
    pub qpe: Option<Qpe>,
}

/// `H|ψ⟩` without the core energy, as an ordered map over determinants.
fn apply(ctx: &Ctx, system: &System, trial: &Expansion) -> Result<BTreeMap<u64, f64>> {
    let mut out: BTreeMap<u64, f64> = BTreeMap::new();
    for (&bits, &c) in trial.determinants().iter().zip(trial.coefficients()) {
        ctx.check_cancelled()?;
        for (target, value) in apply_to_determinant(system, bits) {
            *out.entry(target).or_insert(0.0) += c * value;
        }
    }
    Ok(out)
}

/// The repetition counts implied by a success probability.
///
/// # Errors
/// [`QError::InvalidInput`] unless `0 < p ≤ 1` and `0 < confidence < 1`.
pub fn repetitions(probability: f64, kind: Kind, confidence: f64) -> Result<Qpe> {
    if !(probability > 0.0 && probability <= 1.0 + 1e-12) {
        return Err(invalid(
            "overlap.probability",
            format!("{probability} is not a success probability in (0, 1]"),
        ));
    }
    if !(confidence > 0.0 && confidence < 1.0) {
        return Err(invalid(
            "overlap.confidence",
            format!("{confidence} is not a confidence in (0, 1)"),
        ));
    }
    let p = probability.min(1.0);
    let count = if p >= 1.0 {
        1.0
    } else {
        ((1.0 - confidence).ln() / (-p).ln_1p()).ceil().max(1.0)
    };
    Ok(Qpe {
        success_probability: p,
        kind,
        expected_repetitions: 1.0 / p,
        confidence,
        repetitions_for_confidence: count,
    })
}

/// `|⟨a|b⟩|²` between two states, each a determinant expansion or a
/// matrix-product state. Exact; neither state is normalised here.
///
/// # Errors
/// As [`Expansion::inner`], [`Mps::inner`] and [`Mps::amplitude`].
pub fn between(a: &Trial<'_>, b: &Trial<'_>) -> Result<f64> {
    let inner = match (a, b) {
        (Trial::Determinants(x), Trial::Determinants(y)) => x.inner(y)?,
        (Trial::Mps(x), Trial::Mps(y)) => x.inner(y)?,
        (Trial::Determinants(x), Trial::Mps(y)) | (Trial::Mps(y), Trial::Determinants(x)) => {
            if x.orbitals() != y.orbitals() {
                return Err(invalid(
                    "overlap.orbitals",
                    format!(
                        "states of {} and {} orbitals have no inner product",
                        x.orbitals(),
                        y.orbitals()
                    ),
                ));
            }
            let mut sum = 0.0;
            for (&bits, &c) in x.determinants().iter().zip(x.coefficients()) {
                sum += c * y.amplitude(bits)?;
            }
            sum
        }
    };
    Ok(inner * inner)
}

/// A straight-line fit of an overlap against discarded weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Extrapolation {
    /// The fitted overlap at zero discarded weight. An estimate.
    pub intercept: f64,
    /// The fitted slope.
    pub slope: f64,
    /// The overlap at the smallest discarded weight supplied.
    pub best_computed: f64,
    /// `|intercept − best_computed|`: how far the fit moves the best computed
    /// point. A measure of how much is being extrapolated, not an error bar.
    pub shift: f64,
    /// Number of points fitted.
    pub points: usize,
}

/// Extrapolate an overlap to zero discarded weight.
///
/// `points` are `(discarded weight, overlap)` pairs, typically the largest
/// per-bond discarded weight of DMRG runs at increasing bond dimension and
/// the overlap of one trial state with each. The fit is ordinary least
/// squares of a straight line. It is an estimate: nothing bounds the overlap
/// by it.
///
/// # Errors
/// [`QError::InvalidInput`] for fewer than two points, a non-finite or
/// negative value, or discarded weights that are all equal.
pub fn extrapolate(points: &[(f64, f64)]) -> Result<Extrapolation> {
    if points.len() < 2
        || points
            .iter()
            .any(|&(w, p)| !w.is_finite() || !p.is_finite() || w < 0.0 || p < 0.0)
    {
        return Err(invalid(
            "overlap.extrapolate",
            "at least two finite, non-negative (discarded weight, overlap) points are needed",
        ));
    }
    let count = points.len() as f64;
    let mean_w = points.iter().fold(0.0, |acc, p| acc + p.0) / count;
    let mean_p = points.iter().fold(0.0, |acc, p| acc + p.1) / count;
    let spread = points
        .iter()
        .fold(0.0, |acc, p| acc + (p.0 - mean_w).powi(2));
    if spread <= 0.0 {
        return Err(invalid(
            "overlap.extrapolate",
            "the discarded weights are all equal, so there is no line to fit",
        ));
    }
    let slope = points
        .iter()
        .fold(0.0, |acc, p| acc + (p.0 - mean_w) * (p.1 - mean_p))
        / spread;
    let intercept = mean_p - slope * mean_w;
    let best_computed = points
        .iter()
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map_or(0.0, |p| p.1);
    Ok(Extrapolation {
        intercept,
        slope,
        best_computed,
        shift: (intercept - best_computed).abs(),
        points: points.len(),
    })
}

fn expand(ctx: &Ctx, system: &System, trial: &Trial<'_>) -> Result<Expansion> {
    let expansion = match trial {
        Trial::Determinants(e) => (*e).clone(),
        Trial::Mps(mps) => {
            let dimension = sector_dimension(system.orbitals(), system.alpha, system.beta);
            if dimension > MAX_TRIAL_DETERMINANTS as u128 {
                return Err(QError::Unsupported {
                    what: format!(
                        "the energy and variance of a matrix-product state in a sector of \
                         {dimension} determinants"
                    ),
                    hint: Some(format!(
                        "a matrix-product trial state is analysed through its full determinant \
                         expansion, up to {MAX_TRIAL_DETERMINANTS} determinants; use \
                         overlap::between for overlaps that need no Hamiltonian"
                    )),
                });
            }
            mps.expansion(ctx)?
        }
    };
    if expansion.orbitals() != system.orbitals() {
        return Err(invalid(
            "overlap.trial",
            format!(
                "the trial state has {} orbitals and the system {}",
                expansion.orbitals(),
                system.orbitals()
            ),
        ));
    }
    if expansion.len() > MAX_TRIAL_DETERMINANTS {
        return Err(QError::Unsupported {
            what: format!(
                "the analysis of a trial state of {} determinants",
                expansion.len()
            ),
            hint: Some(format!(
                "the ceiling is {MAX_TRIAL_DETERMINANTS} determinants"
            )),
        });
    }
    if !expansion.in_sector(system.alpha, system.beta) {
        return Err(invalid(
            "overlap.trial",
            format!(
                "the trial state has determinants outside the sector of {} alpha and {} beta \
                 electrons, where the bounds reported here do not hold",
                system.alpha, system.beta
            ),
        ));
    }
    Ok(expansion)
}

fn diagonalise(ctx: &Ctx, system: &System, trial: &Expansion, norm: f64) -> Result<Exact> {
    let lowest = exact::lowest(ctx, system, 2)?;
    let weight = |vector: &[f64]| {
        let inner = lowest
            .determinants
            .iter()
            .zip(vector)
            .fold(0.0, |acc, (&bits, v)| acc + v * trial.coefficient(bits));
        inner * inner / norm
    };
    let ground_energy = lowest.energies[0];
    let excited_energy = lowest.energies.get(1).copied();
    let degenerate = excited_energy
        .is_some_and(|e| e - ground_energy <= DEGENERACY_TOLERANCE * ground_energy.abs().max(1.0));
    let mut overlap = weight(&lowest.vectors[0]);
    if degenerate {
        overlap += weight(&lowest.vectors[1]);
    }
    Ok(Exact {
        ground_energy,
        excited_energy,
        degenerate,
        overlap,
    })
}

/// The best figure of a report, by kind: exact, else the larger bound when
/// it is positive, else the estimate. The figure the repetition counts of
/// [`Report::qpe`] are computed from.
#[must_use]
pub fn best(report: &Report) -> Option<(f64, Kind)> {
    if let Some(exact) = &report.exact {
        return Some((exact.overlap, Kind::Exact));
    }
    let bound = match (report.eckart_bound, report.variance_bound) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    if let Some(bound) = bound.filter(|b| *b > 0.0) {
        return Some((bound, Kind::LowerBound));
    }
    report.estimate.map(|e| (e, Kind::Estimate))
}

/// Analyse the overlap of `trial` with the ground state of `system`.
///
/// The trial state must lie in the system's `(N_α, N_β)` sector and be
/// normalised to [`NORM_TOLERANCE`]; its energy and variance are reported
/// per unit norm. See the module documentation for what each field of the
/// [`Report`] means and how sure it is.
///
/// # Errors
/// As [`System::validate`]; [`QError::InvalidInput`] for a trial state
/// outside the sector, not normalised or over a different number of
/// orbitals, for a confidence outside `(0, 1)` or a non-finite spectral
/// input; [`QError::Unsupported`] past [`MAX_TRIAL_DETERMINANTS`];
/// [`QError::Numeric`] if the exact eigensolve does not converge;
/// [`QError::MemoryExceeded`]; [`QError::Cancelled`].
pub fn run(ctx: &Ctx, system: &System, trial: &Trial<'_>, options: &Options) -> Result<Report> {
    ctx.check_cancelled()?;
    system.validate(ctx)?;
    if !(options.confidence > 0.0 && options.confidence < 1.0) {
        return Err(invalid(
            "overlap.confidence",
            format!("{} is not a confidence in (0, 1)", options.confidence),
        ));
    }
    let inputs = [
        options.ground_lower_bound,
        options.excited_lower_bound,
        options.ground_estimate,
        options.gap_estimate,
    ];
    if inputs.iter().flatten().any(|v| !v.is_finite()) {
        return Err(invalid("overlap.options", "a spectral input is not finite"));
    }
    let expansion = expand(ctx, system, trial)?;
    let norm = expansion.norm_squared();
    if (norm - 1.0).abs() > NORM_TOLERANCE {
        return Err(invalid(
            "overlap.trial",
            format!(
                "the squared norm is {norm}, further than {NORM_TOLERANCE:e} from one; \
                 normalise the trial state first"
            ),
        ));
    }
    // H|ψ⟩ stays in the sector and reaches at most the excitations of each
    // determinant; sixty-four bytes an entry of the ordered map.
    let reach = (expansion.len() as u128)
        .saturating_mul(exact::row_bound(
            system.orbitals(),
            system.alpha,
            system.beta,
        ))
        .min(sector_dimension(
            system.orbitals(),
            system.alpha,
            system.beta,
        ));
    let bytes = u64::try_from(reach.saturating_mul(64)).unwrap_or(u64::MAX);
    let _memory = Reservation::new(ctx, bytes)?;
    let applied = apply(ctx, system, &expansion)?;
    let active = applied
        .iter()
        .fold(0.0, |acc, (&bits, v)| acc + v * expansion.coefficient(bits))
        / norm;
    let squared = applied.values().fold(0.0, |acc, v| acc + v * v) / norm;
    let variance = (squared - active * active).max(0.0);
    let energy = active + system.core_energy;

    let dimension = sector_dimension(system.orbitals(), system.alpha, system.beta);
    let exact = if options.exact && dimension <= exact::MAX_DETERMINANTS as u128 {
        Some(diagonalise(ctx, system, &expansion, norm)?)
    } else {
        None
    };
    let below = options.excited_lower_bound.filter(|e1| energy < *e1);
    let eckart_bound = match (options.ground_lower_bound, below) {
        (Some(e0), Some(e1)) if e0 < e1 => Some((e1 - energy) / (e1 - e0)),
        _ => None,
    };
    let variance_bound = below.map(|e1| 1.0 - variance / (e1 - energy).powi(2));
    let estimate = match (options.ground_estimate, options.gap_estimate) {
        (Some(e0), Some(gap)) if gap > 0.0 => Some(((e0 + gap - energy) / gap).clamp(0.0, 1.0)),
        _ => None,
    };
    let mut report = Report {
        determinants: expansion.len(),
        norm_squared: norm,
        energy,
        variance,
        exact,
        eckart_bound,
        variance_bound,
        estimate,
        estimate_interval: None,
        qpe: None,
    };
    report.qpe = match best(&report) {
        Some((value, kind)) if value > 0.0 => Some(repetitions(value, kind, options.confidence)?),
        _ => None,
    };
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_counts_follow_the_closed_forms() {
        let q = repetitions(0.5, Kind::Exact, 0.95).unwrap();
        assert!((q.expected_repetitions - 2.0).abs() < 1e-15);
        // 1 − 0.5^k ≥ 0.95 first at k = 5.
        assert!((q.repetitions_for_confidence - 5.0).abs() < 1e-15);
        let sure = repetitions(1.0, Kind::Exact, 0.99).unwrap();
        assert!((sure.repetitions_for_confidence - 1.0).abs() < 1e-15);
        let rare = repetitions(0.01, Kind::LowerBound, 0.95).unwrap();
        // ln(0.05)/ln(0.99) = 298.07…
        assert!((rare.repetitions_for_confidence - 299.0).abs() < 1e-12);
        assert_eq!(rare.kind, Kind::LowerBound);
        assert!(repetitions(0.0, Kind::Exact, 0.95).is_err());
        assert!(repetitions(1.5, Kind::Exact, 0.95).is_err());
        assert!(repetitions(0.5, Kind::Exact, 1.0).is_err());
    }

    #[test]
    fn a_line_through_exact_points_is_recovered() {
        let points = [(0.04, 0.80), (0.02, 0.85), (0.01, 0.875)];
        let fit = extrapolate(&points).unwrap();
        assert!((fit.intercept - 0.9).abs() < 1e-13);
        assert!((fit.slope + 2.5).abs() < 1e-12);
        assert!((fit.best_computed - 0.875).abs() < 1e-15);
        assert!((fit.shift - 0.025).abs() < 1e-13);
        assert!(extrapolate(&points[..1]).is_err());
        assert!(extrapolate(&[(0.1, 0.5), (0.1, 0.6)]).is_err());
        assert!(extrapolate(&[(0.1, 0.5), (f64::NAN, 0.6)]).is_err());
    }
}
