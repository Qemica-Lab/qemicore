//! Interval propagation through a relation.
//!
//! # What this is for
//!
//! An error budget describes an interval about an *energy*. A chemist reads a
//! rate, an equilibrium constant, a pKa or a potential, and each of those is a
//! function of energy differences that can amplify the interval enormously:
//! `±1 kcal/mol` on a barrier is a factor of `5.4` on a rate at 298.15 K. The
//! design requires the interval to arrive at the answer *through the
//! relation*, and this module is that step.
//!
//! # The model of one error source
//!
//! A [`Source`] is one named cause of error — "the method error of level X",
//! "the solvation model" — and its effect on one quantity. The effect is a pair
//! of signed deviations: where the quantity moves when the source sits at its
//! upper extreme, and where when it sits at its lower. A typed
//! [`ErrorTerm`] becomes a source by [`Source::from_term`]: `+plus` and
//! `−minus`.
//!
//! **The identity is what makes cancellation expressible.** Two quantities that
//! carry a source with the same `id` are moved by the *same* underlying
//! deviation: one standardized variable `u ∈ [−1, 1]` displaces each of them by
//! `u·at_upper` for `u ≥ 0` and by `−u·at_lower` for `u < 0`. A linear
//! combination therefore adds their signed effects before anything is combined,
//! so an identical method error on both sides of a difference contributes
//! exactly zero and one on the same side adds coherently. Whether two species
//! really share a source is a scientific statement the caller makes by giving
//! them one id; nothing here infers it.
//!
//! Signed pairs rather than magnitudes, because magnitudes are not closed under
//! composition: `y = −x` has the same magnitudes as `x` and the opposite
//! orientation, and `y + x` must come out zero.
//!
//! # Distinct sources: the rule the budget already uses
//!
//! Sources with different ids are combined by [`Combination`], through
//! [`Budget::total`] itself — not by a second rule written here. The default is
//! therefore the schema's default, [`Combination::Linear`]: the sum of
//! magnitudes, which assumes worst-case correlation and never under-reports.
//! [`Combination::Quadrature`] is available for sources the caller knows to be
//! independent, and is recorded on the result either way.
//!
//! # Three routes
//!
//! - [`linear`] — exact for linear combinations.
//! - [`monotone`] — exact for a monotone map of one propagated quantity, by
//!   mapping the interval's endpoints; the result is asymmetric and reported so.
//! - [`delta`] — first order, for smooth relations that are not monotone; an
//!   estimate, labelled as one, with a second-order remainder.
//!
//! # What the result keeps
//!
//! The weakest [`ConfidenceBasis`] of every source that entered — a rate whose
//! barrier is `Heuristic` is a `Heuristic` rate — including sources whose net
//! effect cancelled, because the cancellation is itself the caller's assumption.
//! And a **dominant-term report**: each source's share of the output interval,
//! sorted, so the first entry is the energy to improve.
//!
//! The share is the Euler allocation of the combination rule, per side of the
//! interval: `m_k / Σm` under the linear rule, `m_k² / Σm²` in quadrature, all
//! of it to the largest under worst-case. Each side's shares sum to one, and a
//! source's [`Contribution::fraction`] is its two side shares weighted by the
//! two side widths, so the fractions sum to one as well.
//!
//! # Incomplete budgets
//!
//! A [`Quantity`] may name contributions nobody estimated. As in
//! [`Budget::total`], the propagated interval is then `NaN`, the basis is
//! `None` and no term is called dominant: finite known terms must not certify
//! an incomplete budget.

use std::collections::{BTreeMap, BTreeSet};

use qemicore_common::schema::error_term::{
    Budget, Combination, ConfidenceBasis, ErrorTerm, TermKind,
};
use qemicore_common::{QError, Result};

pub mod delta;
pub mod linear;
pub mod monotone;

/// Largest number of input quantities one propagation accepts.
pub const MAX_INPUTS: usize = 4096;

/// Largest number of distinct error sources one propagation accepts.
pub const MAX_SOURCES: usize = 4096;

/// One named error source's effect on one quantity, in that quantity's units.
#[derive(Debug, Clone, PartialEq)]
pub struct Source {
    /// Identity. Quantities sharing an id are displaced by the same deviation.
    pub id: String,
    /// Which approximation it accounts for.
    pub kind: TermKind,
    /// How much to trust it.
    pub basis: ConfidenceBasis,
    /// Coverage probability, where the term is calibrated.
    pub coverage: Option<f64>,
    /// Signed deviation of the quantity when the source is at its upper extreme.
    pub at_upper: f64,
    /// Signed deviation of the quantity when the source is at its lower extreme.
    pub at_lower: f64,
}

impl Source {
    /// The source a typed error term describes: `+plus` above, `−minus` below.
    ///
    /// The term's magnitudes are read in the units of the quantity it is
    /// attached to — Hartree for an energy, as the schema says.
    #[must_use]
    pub fn from_term(id: impl Into<String>, term: &ErrorTerm) -> Self {
        Self {
            id: id.into(),
            kind: term.kind,
            basis: term.basis,
            coverage: term.coverage,
            at_upper: term.plus,
            at_lower: -term.minus,
        }
    }

    /// Downward reach of this source alone, as a non-negative magnitude.
    #[must_use]
    pub fn minus(&self) -> f64 {
        (-self.at_upper).max(-self.at_lower).max(0.0) + 0.0
    }

    /// Upward reach of this source alone, as a non-negative magnitude.
    #[must_use]
    pub fn plus(&self) -> f64 {
        self.at_upper.max(self.at_lower).max(0.0) + 0.0
    }

    /// The typed error term of this source's reach. The orientation — which
    /// extreme of the source produces which side — is not representable in an
    /// [`ErrorTerm`] and is dropped, so the result is for reporting, not for
    /// further propagation.
    #[must_use]
    pub fn as_error_term(&self) -> ErrorTerm {
        ErrorTerm {
            kind: self.kind,
            minus: self.minus(),
            plus: self.plus(),
            basis: self.basis,
            coverage: self.coverage,
            source: Some(self.id.clone()),
            calibration: None,
        }
    }
}

/// A value with the error sources that act on it.
#[derive(Debug, Clone, PartialEq)]
pub struct Quantity {
    /// Name used in messages and reports.
    pub label: String,
    /// The value.
    pub value: f64,
    /// Error sources, in declaration order. Ids are unique within a quantity.
    pub sources: Vec<Source>,
    /// Known contributions nobody estimated. Non-empty means no interval.
    pub omitted: Vec<String>,
}

impl Quantity {
    /// A value with no error sources: exact by definition or by convention.
    #[must_use]
    pub fn exact(label: impl Into<String>, value: f64) -> Self {
        Self {
            label: label.into(),
            value,
            sources: Vec::new(),
            omitted: Vec::new(),
        }
    }

    /// A value with typed error terms, each under the identity given with it.
    #[must_use]
    pub fn with_terms<I, S>(label: impl Into<String>, value: f64, terms: I) -> Self
    where
        I: IntoIterator<Item = (S, ErrorTerm)>,
        S: Into<String>,
    {
        Self {
            label: label.into(),
            value,
            sources: terms
                .into_iter()
                .map(|(id, term)| Source::from_term(id, &term))
                .collect(),
            omitted: Vec::new(),
        }
    }

    /// Refuse a quantity no interval can be propagated from.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for a non-finite value or deviation, a
    /// coverage outside `(0, 1]`, an empty id, or an id listed twice.
    pub fn validate(&self) -> Result<()> {
        if !self.value.is_finite() {
            return Err(invalid(
                &self.label,
                format!("the value {} is not finite", self.value),
            ));
        }
        let mut seen = BTreeSet::new();
        for source in &self.sources {
            if source.id.trim().is_empty() {
                return Err(invalid(
                    &self.label,
                    "an error source has an empty id".into(),
                ));
            }
            if !(source.at_upper.is_finite() && source.at_lower.is_finite()) {
                return Err(invalid(
                    &self.label,
                    format!("error source {:?} has a non-finite deviation", source.id),
                ));
            }
            if source
                .coverage
                .is_some_and(|c| !(c.is_finite() && c > 0.0 && c <= 1.0))
            {
                return Err(invalid(
                    &self.label,
                    format!("error source {:?} has a coverage outside (0, 1]", source.id),
                ));
            }
            if !seen.insert(source.id.as_str()) {
                return Err(invalid(
                    &self.label,
                    format!(
                        "error source {:?} is listed twice on one quantity; a source acts on a \
                         quantity once, so merge the two entries or give them different ids",
                        source.id
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// How an interval was carried to the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// A linear combination: exact.
    Linear,
    /// A monotone map of one quantity, by its interval's endpoints: exact.
    MonotoneEndpoints,
    /// First order in the deviations: an estimate.
    FirstOrder,
}

/// Where a first-order gradient came from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GradientSource {
    /// Supplied by the caller.
    Analytic,
    /// Central differences at the stated step, relative to each input's scale.
    CentralDifference {
        /// The relative step.
        relative_step: f64,
    },
}

/// What a first-order propagation leaves out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Remainder {
    /// A rigorous bound on the second-order term, from a caller-supplied bound
    /// on every second derivative over the box of worst-case deviations.
    Bounded(f64),
    /// An estimate of the second-order term from finite-difference curvature at
    /// the centre. Not a bound: curvature elsewhere in the box may be larger.
    Estimated(f64),
}

/// The record a first-order propagation keeps of itself.
#[derive(Debug, Clone, PartialEq)]
pub struct FirstOrder {
    /// `∂f/∂x_i` at the centre, one per input.
    pub gradient: Vec<f64>,
    /// How the gradient was obtained.
    pub gradient_source: GradientSource,
    /// The neglected second-order term, in the output's units.
    pub remainder: Remainder,
}

/// One source's part in a propagated interval.
#[derive(Debug, Clone, PartialEq)]
pub struct Contribution {
    /// The source's own effect on the output, in the output's units: what the
    /// interval would be were this the only source.
    pub source: Source,
    /// Euler share of the interval's lower side.
    pub share_minus: f64,
    /// Euler share of the interval's upper side.
    pub share_plus: f64,
    /// Fraction of the whole interval attributable to this source. `NaN` for
    /// an incomplete budget.
    pub fraction: f64,
}

/// A value with its propagated interval and the report of what produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct Propagated {
    /// Name used in messages and reports.
    pub label: String,
    /// The value.
    pub value: f64,
    /// Lower deviation, a non-negative magnitude in the value's units.
    pub minus: f64,
    /// Upper deviation, a non-negative magnitude in the value's units.
    pub plus: f64,
    /// Weakest basis among the sources. `None` without sources, or when the
    /// budget is incomplete.
    pub basis: Option<ConfidenceBasis>,
    /// Rule that combined distinct sources.
    pub combination: Combination,
    /// How the interval reached this value.
    pub route: Route,
    /// The dominant-term report: every source, largest fraction first.
    pub contributions: Vec<Contribution>,
    /// Known contributions nobody estimated.
    pub omitted: Vec<String>,
    /// Present exactly when `route` is [`Route::FirstOrder`].
    pub first_order: Option<FirstOrder>,
}

impl Propagated {
    /// Lower end of the interval.
    #[must_use]
    pub fn lower(&self) -> f64 {
        self.value - self.minus
    }

    /// Upper end of the interval.
    #[must_use]
    pub fn upper(&self) -> f64 {
        self.value + self.plus
    }

    /// The larger of the two deviations.
    #[must_use]
    pub fn half_width(&self) -> f64 {
        self.minus.max(self.plus)
    }

    /// `upper / value`: the multiplicative reach above a positive value.
    #[must_use]
    pub fn factor_up(&self) -> f64 {
        self.upper() / self.value
    }

    /// `value / lower`: the multiplicative reach below a positive value.
    #[must_use]
    pub fn factor_down(&self) -> f64 {
        self.value / self.lower()
    }

    /// Whether every contribution to the budget was estimated.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.omitted.is_empty()
    }

    /// The source to improve first: the largest fraction of the interval.
    /// `None` for an incomplete budget or an interval of zero width.
    #[must_use]
    pub fn dominant(&self) -> Option<&Contribution> {
        self.contributions
            .first()
            .filter(|c| self.is_complete() && c.fraction > 0.0)
    }

    /// This result as an input to a further linear step, orientation intact.
    ///
    /// # Errors
    /// Returns [`QError::Unsupported`] unless the route is [`Route::Linear`]:
    /// only there are the per-source effects jointly exact.
    pub fn as_quantity(&self) -> Result<Quantity> {
        if self.route != Route::Linear {
            return Err(QError::Unsupported {
                what: format!(
                    "chaining {:?} after a {:?} propagation: per-source effects are jointly \
                     exact only for a linear combination",
                    self.label, self.route
                ),
                hint: Some(
                    "compose the nonlinear maps into one and apply it to the linear quantity"
                        .into(),
                ),
            });
        }
        Ok(Quantity {
            label: self.label.clone(),
            value: self.value,
            sources: self
                .contributions
                .iter()
                .map(|c| c.source.clone())
                .collect(),
            omitted: self.omitted.clone(),
        })
    }
}

pub(crate) fn invalid(label: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("propagate.{label}"),
        message,
    }
}

/// Per-identity accumulation of signed effects, in order of first appearance.
#[derive(Debug, Default)]
pub(crate) struct Ledger {
    sources: Vec<Source>,
    index: BTreeMap<String, usize>,
    omitted: Vec<String>,
}

impl Ledger {
    /// Add `coefficient ×` every source of `quantity`, coherently by id.
    pub(crate) fn add(&mut self, coefficient: f64, quantity: &Quantity) -> Result<()> {
        for source in &quantity.sources {
            if let Some(&at) = self.index.get(&source.id) {
                let held = &mut self.sources[at];
                if held.kind != source.kind {
                    return Err(invalid(
                        &quantity.label,
                        format!(
                            "error source {:?} is {:?} here and {:?} on an earlier input; one \
                             identity names one approximation",
                            source.id, source.kind, held.kind
                        ),
                    ));
                }
                held.basis = held.basis.weakest(source.basis);
                if held.coverage != source.coverage {
                    held.coverage = None;
                }
                held.at_upper += coefficient * source.at_upper;
                held.at_lower += coefficient * source.at_lower;
            } else {
                if self.sources.len() == MAX_SOURCES {
                    return Err(QError::Unsupported {
                        what: format!("more than {MAX_SOURCES} distinct error sources"),
                        hint: None,
                    });
                }
                self.index.insert(source.id.clone(), self.sources.len());
                self.sources.push(Source {
                    at_upper: coefficient * source.at_upper,
                    at_lower: coefficient * source.at_lower,
                    ..source.clone()
                });
            }
        }
        for name in &quantity.omitted {
            if !self.omitted.contains(name) {
                self.omitted.push(name.clone());
            }
        }
        Ok(())
    }

    /// Close the ledger into a linear-route result about `value`.
    pub(crate) fn finish(self, label: &str, value: f64, combination: Combination) -> Propagated {
        let (minus, plus) = compose(&self.sources, &self.omitted, combination);
        let minus_shares = shares(self.sources.iter().map(Source::minus), combination);
        let plus_shares = shares(self.sources.iter().map(Source::plus), combination);
        let contributions = self
            .sources
            .into_iter()
            .zip(minus_shares.into_iter().zip(plus_shares))
            .map(|(source, (share_minus, share_plus))| Contribution {
                source,
                share_minus,
                share_plus,
                fraction: 0.0,
            })
            .collect();
        report(Propagated {
            label: label.to_owned(),
            value,
            minus,
            plus,
            basis: None,
            combination,
            route: Route::Linear,
            contributions,
            omitted: self.omitted,
            first_order: None,
        })
    }
}

/// The interval of a set of per-identity sources, by the budget's own rule.
///
/// The sources become the terms of a [`Budget`] and [`Budget::total`] combines
/// them, so the rule applied to an answer is by construction the rule applied
/// to an energy — including the `NaN` total of an incomplete budget.
pub(crate) fn compose(
    sources: &[Source],
    omitted: &[String],
    combination: Combination,
) -> (f64, f64) {
    Budget {
        omitted: omitted.to_vec(),
        terms: sources.iter().map(Source::as_error_term).collect(),
        combination,
    }
    .total()
}

/// Euler shares of one side's total under `combination`; each sums to one
/// unless that side has no width, when every share is zero.
pub(crate) fn shares(magnitudes: impl Iterator<Item = f64>, combination: Combination) -> Vec<f64> {
    let magnitudes: Vec<f64> = magnitudes.collect();
    let weights: Vec<f64> = match combination {
        Combination::Linear => magnitudes,
        Combination::Quadrature => magnitudes.iter().map(|m| m * m).collect(),
        Combination::WorstCase => {
            // `Budget::total` reports the largest term; all of it belongs to
            // that term, the first in declaration order on a tie.
            let mut largest = 0;
            for (at, m) in magnitudes.iter().enumerate() {
                if *m > magnitudes[largest] {
                    largest = at;
                }
            }
            magnitudes
                .iter()
                .enumerate()
                .map(|(at, m)| if at == largest { *m } else { 0.0 })
                .collect()
        }
    };
    let total: f64 = weights.iter().sum();
    if total > 0.0 {
        weights.iter().map(|w| w / total).collect()
    } else {
        vec![0.0; weights.len()]
    }
}

/// Fill in the basis, the fractions and the order of the dominant-term report.
///
/// The side shares on each contribution must already be set; the fraction is
/// those shares weighted by the two side widths of the interval as it stands.
pub(crate) fn report(mut result: Propagated) -> Propagated {
    let complete = result.omitted.is_empty();
    result.basis = if complete {
        result
            .contributions
            .iter()
            .map(|c| c.source.basis)
            .reduce(ConfidenceBasis::weakest)
    } else {
        None
    };
    let width = result.minus + result.plus;
    for c in &mut result.contributions {
        c.fraction = if !complete {
            f64::NAN
        } else if width > 0.0 {
            (result.minus * c.share_minus + result.plus * c.share_plus) / width
        } else {
            0.0
        };
    }
    // Stable, so equal fractions keep declaration order and the report is a
    // pure function of the inputs.
    result
        .contributions
        .sort_by(|a, b| b.fraction.total_cmp(&a.fraction));
    result
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;

    fn term(magnitude: f64) -> ErrorTerm {
        ErrorTerm::symmetric(TermKind::Method, magnitude, ConfidenceBasis::Calibrated)
    }

    #[test]
    fn a_source_reads_a_term_as_signed_extremes() {
        let asymmetric =
            ErrorTerm::asymmetric(TermKind::Basis, 0.5, 0.0, ConfidenceBasis::Heuristic);
        let source = Source::from_term("basis", &asymmetric);
        assert_eq!((source.at_upper, source.at_lower), (0.0, -0.5));
        assert_eq!((source.minus(), source.plus()), (0.5, 0.0));
        assert_eq!(source.as_error_term().minus.to_bits(), 0.5_f64.to_bits());
        assert!(source.plus().is_sign_positive());
    }

    #[test]
    fn shares_follow_the_euler_allocation_of_each_rule() {
        let m = [3.0, 4.0];
        assert_eq!(
            shares(m.into_iter(), Combination::Linear),
            vec![3.0 / 7.0, 4.0 / 7.0]
        );
        assert_eq!(
            shares(m.into_iter(), Combination::Quadrature),
            vec![9.0 / 25.0, 16.0 / 25.0]
        );
        assert_eq!(
            shares(m.into_iter(), Combination::WorstCase),
            vec![0.0, 1.0]
        );
        assert_eq!(
            shares([0.0, 0.0].into_iter(), Combination::Linear),
            vec![0.0, 0.0]
        );
    }

    #[test]
    fn composition_is_the_budget_total() {
        let sources = [
            Source::from_term("a", &term(3.0)),
            Source::from_term("b", &term(4.0)),
        ];
        assert_eq!(compose(&sources, &[], Combination::Linear), (7.0, 7.0));
        assert_eq!(compose(&sources, &[], Combination::Quadrature), (5.0, 5.0));
        assert_eq!(compose(&sources, &[], Combination::WorstCase), (4.0, 4.0));
        let (minus, plus) = compose(&sources, &["basis".into()], Combination::Linear);
        assert!(minus.is_nan() && plus.is_nan());
    }

    #[test]
    fn a_duplicate_or_malformed_source_is_refused() {
        let mut q = Quantity::with_terms("x", 1.0, [("a", term(1.0)), ("a", term(2.0))]);
        assert!(q.validate().is_err());
        q.sources.pop();
        q.validate().unwrap();
        q.sources[0].coverage = Some(1.5);
        assert!(q.validate().is_err());
        q.sources[0].coverage = Some(0.9);
        q.sources[0].at_upper = f64::NAN;
        assert!(q.validate().is_err());
        assert!(Quantity::exact("y", f64::INFINITY).validate().is_err());
    }
}
