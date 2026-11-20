//! Cutoff, k-mesh and supercell terms of the error budget (`ε_cutoff`,
//! `ε_kpoint`, `ε_supercell`), estimated by extrapolating a short
//! sequence of the user's own runs to its limit.
//!
//! The workflow's convergence ladder already reports the *difference* of its
//! last two rungs as a measured term, and says that a difference is not the
//! distance of the last rung from convergence. This module estimates that
//! distance: it fits an asymptotic form to the last runs of the sequence and
//! reports how far the last run sits from the fitted limit.
//!
//! # The forms
//!
//! A run is a parameter `x` (cutoff in Hartree, k points per direction or a
//! linear k density, supercell edge length) and an energy `E(x)` of one fixed
//! cell, in Hartree. With the last three runs `x₁ < x₂ < x₃`:
//!
//! - [`Form::Geometric`]: `E(x) = E∞ + A qˣ` on equally spaced `x`. With the
//!   steps `d₁ = E₂ − E₁`, `d₂ = E₃ − E₂` and their ratio `r = d₂/d₁`, the
//!   tail is the geometric sum `E∞ − E₃ = d₂ r / (1 − r)` — Aitken's Δ²
//!   process, exact for the form. Refused unless `0 < r < 1`.
//! - [`Form::PowerLaw`]: `E(x) = E∞ + A x^{−p}` with `p > 0` fitted: the ratio
//!   `(E₁ − E₂)/(E₂ − E₃) = (x₁^{−p} − x₂^{−p})/(x₂^{−p} − x₃^{−p})` is strictly
//!   increasing in `p` and is solved by bisection on `(0, MAX_EXPONENT]`;
//!   refused when no exponent there fits.
//! - [`Form::FixedPower`]: the same with `p` given, from the last two runs —
//!   Richardson's extrapolation, `E∞ = (x₂ᵖ E₂ − x₁ᵖ E₁)/(x₂ᵖ − x₁ᵖ)`. For a
//!   supercell of edge `L` the leading finite-size term of a charged cell is
//!   `L⁻¹` and of a neutral one with a dipole `L⁻³` (Makov and Payne 1995).
//!
//! Which form holds is the caller's knowledge, not this module's. Plane-wave
//! energies with a norm-conserving pseudopotential usually fall
//! monotonically with the cutoff; an insulator's energy converges roughly
//! geometrically in the number of k points per direction; a metal's, under
//! smearing, oscillates, and an oscillating sequence is refused rather than
//! extrapolated.
//!
//! # The term
//!
//! The tail `t = E∞ − E_last` sets the interval on the side the limit lies:
//! `|t|`. When the sequence is one run longer than the form needs, the same
//! form is fitted to the window ending one run earlier as well, and the
//! difference of the two limits, `s`, widens both sides: `|t| + s` towards
//! the limit and `s` away from it. With no spare run there is no such check
//! and the term says so. The basis is
//! [`ConfidenceBasis::Heuristic`]: the interval rests on the assumed form,
//! nothing calibrates it, and nothing bounds it.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind},
};

/// Most runs one extrapolation accepts.
pub const MAX_RUNS: usize = 64;

/// Largest exponent [`Form::PowerLaw`] searches.
pub const MAX_EXPONENT: f64 = 64.0;

/// Relative tolerance on equal spacing for [`Form::Geometric`].
pub const SPACING_TOLERANCE: f64 = 1e-9;

/// Which approximation the sequence converges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    /// The plane-wave kinetic cutoff; the parameter is the cutoff in Hartree.
    Cutoff,
    /// Brillouin-zone sampling; the parameter is the number of k points per
    /// direction or a linear k density.
    KMesh,
    /// Supercell size; the parameter is the supercell edge length.
    Supercell,
}

impl Axis {
    /// The budget kind of this axis.
    #[must_use]
    pub fn kind(self) -> TermKind {
        match self {
            Self::Cutoff => TermKind::PlaneWaveCutoff,
            Self::KMesh => TermKind::KPoint,
            Self::Supercell => TermKind::Supercell,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Cutoff => "cutoff",
            Self::KMesh => "k-mesh",
            Self::Supercell => "supercell",
        }
    }
}

/// The asymptotic form assumed for the sequence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Form {
    /// `E∞ + A qˣ`, equally spaced parameters, from the last three runs.
    Geometric,
    /// `E∞ + A x^{−p}`, `p` fitted, from the last three runs.
    PowerLaw,
    /// `E∞ + A x^{−p}` with this `p`, from the last two runs.
    FixedPower(f64),
}

impl Form {
    fn needs(self) -> usize {
        match self {
            Self::Geometric | Self::PowerLaw => 3,
            Self::FixedPower(_) => 2,
        }
    }
}

/// One run of the sequence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Run {
    /// The convergence parameter.
    pub parameter: f64,
    /// Energy of the cell, Hartree.
    pub energy: f64,
}

/// A sequence extrapolated to its limit, and the term it gives.
#[derive(Debug, Clone, PartialEq)]
pub struct Extrapolation {
    /// The axis.
    pub axis: Axis,
    /// The form assumed.
    pub form: Form,
    /// Energy of the last run, Hartree.
    pub last: f64,
    /// The extrapolated limit, Hartree.
    pub limit: f64,
    /// `limit − last`, Hartree.
    pub tail: f64,
    /// The exponent used, for the power forms.
    pub exponent: Option<f64>,
    /// The step ratio `r`, for the geometric form.
    pub ratio: Option<f64>,
    /// The limit from the window ending one run earlier, when there was one
    /// to spare and the form fitted it.
    pub previous_limit: Option<f64>,
    /// The term, Hartree, about the last run.
    pub term: ErrorTerm,
}

/// One extrapolation of the window `runs`, the last `form.needs()` of which
/// are used: `(limit, exponent, ratio)`.
fn extrapolate(axis: Axis, form: Form, runs: &[Run]) -> Result<(f64, Option<f64>, Option<f64>)> {
    let n = runs.len();
    match form {
        Form::Geometric => {
            let [a, b, c] = [runs[n - 3], runs[n - 2], runs[n - 1]];
            let (h1, h2) = (b.parameter - a.parameter, c.parameter - b.parameter);
            if (h1 - h2).abs() > SPACING_TOLERANCE * h1.abs().max(h2.abs()) {
                return Err(invalid(
                    axis,
                    format!(
                        "the geometric form needs equally spaced parameters; the last three are {}, {}, {}",
                        a.parameter, b.parameter, c.parameter
                    ),
                ));
            }
            let (d1, d2) = (b.energy - a.energy, c.energy - b.energy);
            if d1 == 0.0 && d2 == 0.0 {
                return Ok((c.energy, None, Some(0.0)));
            }
            let ratio = d2 / d1;
            if !(ratio > 0.0 && ratio < 1.0) {
                return Err(not_asymptotic(
                    axis,
                    &format!(
                        "the last two steps are {d1:e} and {d2:e} Ha, ratio {ratio}; a geometric tail needs a ratio strictly between 0 and 1 (monotone and contracting)"
                    ),
                ));
            }
            Ok((c.energy + d2 * ratio / (1.0 - ratio), None, Some(ratio)))
        }
        Form::PowerLaw => {
            let [a, b, c] = [runs[n - 3], runs[n - 2], runs[n - 1]];
            let (d1, d2) = (a.energy - b.energy, b.energy - c.energy);
            if d1 == 0.0 || d2 == 0.0 || d1.signum() != d2.signum() {
                return Err(not_asymptotic(
                    axis,
                    &format!(
                        "the last two steps are {:e} and {:e} Ha; a power law needs two non-zero steps of one sign",
                        -d1, -d2
                    ),
                ));
            }
            let target = d1 / d2;
            let g = |p: f64| {
                (a.parameter.powf(-p) - b.parameter.powf(-p))
                    / (b.parameter.powf(-p) - c.parameter.powf(-p))
            };
            let (mut lo, mut hi) = (1e-6, MAX_EXPONENT);
            if !(g(lo) < target && target < g(hi)) {
                return Err(not_asymptotic(
                    axis,
                    &format!(
                        "the step ratio {target} needs an exponent outside (0, {MAX_EXPONENT}]; the sequence does not decay as a power of the parameter"
                    ),
                ));
            }
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if g(mid) < target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let p = 0.5 * (lo + hi);
            let amplitude = (b.energy - c.energy) / (b.parameter.powf(-p) - c.parameter.powf(-p));
            Ok((c.energy - amplitude * c.parameter.powf(-p), Some(p), None))
        }
        Form::FixedPower(p) => {
            let [a, b] = [runs[n - 2], runs[n - 1]];
            let (wa, wb) = (a.parameter.powf(p), b.parameter.powf(p));
            Ok(((wb * b.energy - wa * a.energy) / (wb - wa), Some(p), None))
        }
    }
}

/// Extrapolate `runs` along `axis` under `form` and turn the distance of the
/// last run from the limit into a term of the axis's kind.
///
/// # Errors
/// [`QError::Cancelled`] when the context is cancelled;
/// [`QError::InvalidInput`] for fewer runs than the form needs, more than
/// [`MAX_RUNS`], a non-finite value, a non-positive parameter, parameters not
/// strictly increasing, unequal spacing under [`Form::Geometric`], or an
/// exponent of [`Form::FixedPower`] that is not finite and positive;
/// [`QError::Unsupported`] when the last runs do not follow the form
/// (oscillating, growing or not decaying as assumed).
pub fn run(ctx: &Ctx, axis: Axis, form: Form, runs: &[Run]) -> Result<Extrapolation> {
    ctx.check_cancelled()?;
    let needs = form.needs();
    if runs.len() < needs || runs.len() > MAX_RUNS {
        return Err(invalid(
            axis,
            format!(
                "{} runs; this form needs at least {needs} and at most {MAX_RUNS} are accepted",
                runs.len()
            ),
        ));
    }
    if let Form::FixedPower(p) = form
        && !(p.is_finite() && p > 0.0)
    {
        return Err(invalid(
            axis,
            format!("the fixed exponent is {p}; a finite positive exponent is required"),
        ));
    }
    for r in runs {
        if !(r.parameter.is_finite() && r.parameter > 0.0 && r.energy.is_finite()) {
            return Err(invalid(
                axis,
                format!(
                    "the run ({}, {}) is not a finite positive parameter with a finite energy",
                    r.parameter, r.energy
                ),
            ));
        }
    }
    if runs.windows(2).any(|w| w[1].parameter <= w[0].parameter) {
        return Err(invalid(
            axis,
            "the parameters must be strictly increasing".into(),
        ));
    }
    let (limit, exponent, ratio) = extrapolate(axis, form, runs)?;
    let previous_limit = if runs.len() > needs {
        extrapolate(axis, form, &runs[..runs.len() - 1])
            .ok()
            .map(|(l, _, _)| l)
    } else {
        None
    };
    let last = runs[runs.len() - 1].energy;
    let tail = limit - last;
    let spread = previous_limit.map_or(0.0, |p| (p - limit).abs());
    let (minus, plus) = if tail < 0.0 {
        (tail.abs() + spread, spread)
    } else {
        (spread, tail + spread)
    };
    if !(minus.is_finite() && plus.is_finite() && limit.is_finite()) {
        return Err(QError::Numeric {
            operation: format!("materials/convergence {}", axis.name()),
            message: "the extrapolation is not finite".into(),
        });
    }
    let mut term = ErrorTerm::asymmetric(axis.kind(), minus, plus, ConfidenceBasis::Heuristic);
    let shape = match form {
        Form::Geometric => format!("a geometric tail (step ratio {:.6})", ratio.unwrap_or(0.0)),
        Form::PowerLaw => format!(
            "a power law with fitted exponent {:.4}",
            exponent.unwrap_or(0.0)
        ),
        Form::FixedPower(p) => format!("a power law with the stated exponent {p}"),
    };
    let check = previous_limit.map_or_else(
        || {
            if runs.len() > needs {
                "the window one run earlier did not fit the form, so the extrapolation has no internal check".to_string()
            } else {
                "no run to spare, so the extrapolation has no internal check".to_string()
            }
        },
        |p| format!("the window one run earlier extrapolates to {p:.10} Ha, a spread of {spread:.3e} Ha added to both sides"),
    );
    term.source = Some(format!(
        "{} extrapolation of {} runs (last parameter {}) assuming {shape}: limit {limit:.10} Ha, last run {last:.10} Ha, tail {tail:.3e} Ha; {check}; a heuristic resting on the assumed form, not a bound",
        axis.name(),
        runs.len(),
        runs[runs.len() - 1].parameter
    ));
    Ok(Extrapolation {
        axis,
        form,
        last,
        limit,
        tail,
        exponent,
        ratio,
        previous_limit,
        term,
    })
}

fn invalid(axis: Axis, message: String) -> QError {
    QError::InvalidInput {
        field: format!("materials.convergence.{}", axis.name()),
        message,
    }
}

fn not_asymptotic(axis: Axis, why: &str) -> QError {
    QError::Unsupported {
        what: format!("{} extrapolation of this sequence", axis.name()),
        hint: Some(format!(
            "{why}; run further along the axis until the sequence is in its asymptotic regime, or report the measured difference instead"
        )),
    }
}
