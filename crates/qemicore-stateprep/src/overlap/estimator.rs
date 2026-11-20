//! `OverlapEstimator`: the trait an overlap predictor implements,
//! with [`super::run`] as its deterministic default.
//!
//! An overlap predictor's honest product is an *estimate* of `p₀` for a
//! state whose sector is too large to diagonalise and for which no spectral
//! bounds are known — the case where [`super::run`] reports no figure at
//! all. It is not an exact overlap and not a bound, and the never-worse check
//! below keeps it from being reported as either.
//!
//! # The never-worse check
//!
//! The default analysis always runs beside the proposal (its cost is the
//! energy and variance of the trial state, plus the sector diagonalisation
//! only when the caller asked for it with [`super::Options::exact`]), and the
//! proposal must agree with it everywhere except the estimate:
//!
//! - the determinant count, norm, energy and variance — exact statements —
//!   are the default's, bit for bit;
//! - the exact block and both lower bounds are the default's, bit for bit: a
//!   provider cannot claim a figure of a kind it did not compute;
//! - an estimate, if given, is finite, in `[0, 1]`, and not below a positive
//!   rigorous lower bound the default proved;
//! - an estimate interval, if given, comes with an estimate, lies in
//!   `[0, 1]` and contains it;
//! - the repetition counts are the ones [`super::repetitions`] gives for the
//!   proposal's best figure at the requested confidence.
//!
//! An accepted proposal therefore changes at most the estimate, and the
//! repetition counts follow from an estimate only when no exact figure or
//! positive bound exists, which [`super::best`] already ensures.
//!
//! # What is not here
//!
//! - **A job caller.** No `JobSpec` analyses a trial state's overlap; the
//!   workflow's quantum `prepare` document is the caller, through its
//!   `overlap.provider`. The workflow's `stationary::overlap` is a different
//!   quantity — the subspace overlap of two active spaces — and is not an
//!   `OverlapEstimator`.
//! - **A learned estimator.** [`Deterministic`] is the estimator in this
//!   crate; `qemicore-ai` holds a learned one.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::record::{
    Boundary, Compare, DecisionSite, InputHash, Judge, ProviderIdentity, Recorded, Value, Verdict,
    decide, json,
};

use super::{Options, Report, Trial, best, repetitions};
use crate::system::System;

/// Provider id of [`super::run`].
pub const DETERMINISTIC_ID: &str = "qemicore.stateprep.overlap";

/// Something that analyses a trial state's overlap with the ground state.
pub trait OverlapEstimator: Send + Sync {
    /// Who this is; fixed for the estimator's lifetime.
    fn identity(&self) -> &ProviderIdentity;

    /// Analyse `trial`. Callers should use [`recorded`], which checks and
    /// records the report.
    ///
    /// # Errors
    /// Whatever stopped the analysis; [`recorded`] falls back on any error
    /// but a cancellation.
    fn estimate(
        &self,
        ctx: &Ctx,
        system: &System,
        trial: &Trial<'_>,
        options: &Options,
    ) -> Result<Report>;
}

/// [`super::run`], as an estimator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Deterministic {
    identity: ProviderIdentity,
}

impl Default for Deterministic {
    fn default() -> Self {
        Self {
            identity: ProviderIdentity::deterministic(DETERMINISTIC_ID),
        }
    }
}

impl OverlapEstimator for Deterministic {
    fn identity(&self) -> &ProviderIdentity {
        &self.identity
    }

    fn estimate(
        &self,
        ctx: &Ctx,
        system: &System,
        trial: &Trial<'_>,
        options: &Options,
    ) -> Result<Report> {
        super::run(ctx, system, trial, options)
    }
}

/// Run `estimator` under the never-worse check of this module, falling back
/// to [`super::run`], and record the decision.
///
/// # Errors
/// A cancellation, or [`super::run`]'s own failure.
pub fn recorded(
    ctx: &Ctx,
    estimator: &dyn OverlapEstimator,
    system: &System,
    trial: &Trial<'_>,
    options: &Options,
) -> Result<Recorded<Report>> {
    let default = Deterministic::default();
    decide(
        ctx,
        &Boundary {
            site: DecisionSite::Overlap,
            provider: estimator.identity(),
            default: default.identity(),
            input_hash: input_hash(system, trial, options),
        },
        &Check { options },
        |ctx| estimator.estimate(ctx, system, trial, options),
        |ctx| default.estimate(ctx, system, trial, options),
    )
}

fn input_hash(
    system: &System,
    trial: &Trial<'_>,
    options: &Options,
) -> qemicore_common::hash::ContentHash {
    let optional = |v: Option<f64>| v.map_or([0.0, 0.0], |v| [1.0, v]);
    let mut hash = InputHash::new(DecisionSite::Overlap)
        .count(system.orbitals())
        .count(system.alpha)
        .count(system.beta)
        .floats(&[system.core_energy])
        .floats(system.one_body.as_slice())
        .floats(&system.two_body)
        .floats(&[options.confidence, f64::from(u8::from(options.exact))])
        .floats(&optional(options.ground_lower_bound))
        .floats(&optional(options.excited_lower_bound))
        .floats(&optional(options.ground_estimate))
        .floats(&optional(options.gap_estimate));
    match trial {
        Trial::Determinants(expansion) => {
            hash = hash.text("determinants").count(expansion.len());
            for &bits in expansion.determinants() {
                hash = hash.text(&format!("{bits:x}"));
            }
            hash = hash.floats(expansion.coefficients());
        }
        Trial::Mps(mps) => {
            hash = hash.text("mps").count(mps.sites().len());
            for &k in mps.ordering() {
                hash = hash.count(k);
            }
            for site in mps.sites() {
                hash = hash.count(site.left()).count(site.right());
                for s in 0..4 {
                    for l in 0..site.left() {
                        for r in 0..site.right() {
                            hash = hash.floats(&[site.get(s, l, r)]);
                        }
                    }
                }
            }
        }
    }
    hash.finish()
}

struct Check<'a> {
    options: &'a Options,
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

fn same_option(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => same(a, b),
        (None, None) => true,
        _ => false,
    }
}

impl Judge<Report> for Check<'_> {
    fn compare(&self) -> Compare {
        Compare::Always
    }

    fn never_worse(&self, proposal: &Report, deterministic: Option<&Report>) -> Result<Verdict> {
        let Some(default) = deterministic else {
            return Ok(Verdict::Refuse(
                "no deterministic analysis to compare with".into(),
            ));
        };
        let exact_agree = proposal.determinants == default.determinants
            && same(proposal.norm_squared, default.norm_squared)
            && same(proposal.energy, default.energy)
            && same(proposal.variance, default.variance);
        if !exact_agree {
            return Ok(Verdict::Refuse(
                "the norm, energy or variance differs from the exact analysis".into(),
            ));
        }
        let figures_agree = proposal.exact == default.exact
            && same_option(proposal.eckart_bound, default.eckart_bound)
            && same_option(proposal.variance_bound, default.variance_bound);
        if !figures_agree {
            return Ok(Verdict::Refuse(
                "an exact overlap or a lower bound differs from the deterministic analysis; \
                 a provider may only supply an estimate"
                    .into(),
            ));
        }
        if let Some([lower, upper]) = proposal.estimate_interval {
            let Some(estimate) = proposal.estimate else {
                return Ok(Verdict::Refuse(
                    "an estimate interval was given without an estimate".into(),
                ));
            };
            let probability = |p: f64| p.is_finite() && (0.0..=1.0).contains(&p);
            if !(probability(lower) && probability(upper) && lower <= estimate && estimate <= upper)
            {
                return Ok(Verdict::Refuse(format!(
                    "the interval [{lower}, {upper}] is not a probability interval around the \
                     estimate {estimate}"
                )));
            }
        }
        if let Some(estimate) = proposal.estimate {
            if !(estimate.is_finite() && (0.0..=1.0).contains(&estimate)) {
                return Ok(Verdict::Refuse(format!(
                    "an estimated overlap of {estimate} is not a probability"
                )));
            }
            let bound = match (default.eckart_bound, default.variance_bound) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            };
            if let Some(bound) = bound.filter(|b| *b > 0.0 && estimate < *b) {
                return Ok(Verdict::Refuse(format!(
                    "an estimated overlap of {estimate} lies below the proven lower bound {bound}"
                )));
            }
            // An interval reaching below a proven bound claims an overlap the
            // analysis has already ruled out, even when its estimate does not.
            if let (Some(bound), Some([lower, _])) =
                (bound.filter(|b| *b > 0.0), proposal.estimate_interval)
                && lower < bound
            {
                return Ok(Verdict::Refuse(format!(
                    "the estimate interval's lower end {lower} lies below the proven lower \
                     bound {bound}"
                )));
            }
        }
        let qpe = match best(proposal) {
            Some((value, kind)) if value > 0.0 => {
                Some(repetitions(value, kind, self.options.confidence)?)
            }
            _ => None,
        };
        if qpe != proposal.qpe {
            return Ok(Verdict::Refuse(
                "the repetition counts are not the ones the best figure gives".into(),
            ));
        }
        Ok(Verdict::Accept)
    }

    fn summary(&self, value: &Report) -> Value {
        let best = best(value).map(|(v, kind)| json!({ "value": v, "kind": format!("{kind:?}") }));
        json!({
            "determinants": value.determinants,
            "energy": value.energy,
            "variance": value.variance,
            "exact_overlap": value.exact.as_ref().map(|e| e.overlap),
            "eckart_bound": value.eckart_bound,
            "variance_bound": value.variance_bound,
            "estimate": value.estimate,
            "estimate_interval": value.estimate_interval,
            "best": best,
        })
    }
}

#[cfg(test)]
mod tests;
