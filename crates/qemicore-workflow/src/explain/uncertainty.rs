//! The uncertainty an agent branches on.
//!
//! A human eyeballs an error bar; an agent has to decide from one. This
//! module renders what a plan or a result already holds into the two things a
//! decision needs, typed:
//!
//! - **the dominant term**, with its share of the interval and what would
//!   reduce it; and
//! - **the applicability verdict**: whether a calibrated model was consulted
//!   and, if so, whether the request is inside its measured distribution.
//!
//! # Nothing here is a second rule
//!
//! The dominant term is [`Budget::dominant`] — the largest single term, the
//! one the Markdown report marks and the store indexes as its `dominant`
//! column, so `query --dominant` and this report always agree. The shares are
//! the Euler allocation of the budget's own [`Combination`], computed by
//! `qemicore_uq::propagate::linear` exactly as an answer job's
//! dominant-term report is: per side, then weighted by the side widths into a
//! fraction. The verdict is a summary of the calibration records the terms
//! carry ([`CalibrationStatus`]); nothing is re-assessed.
//!
//! # Three intervals, never summed
//!
//! - `absolute` is the result's own budget (`unc`), an interval about the
//!   absolute energy this job computed. A plan has none: its widths are
//!   known only after the run.
//! - `relative` is the accuracy contract's accounting (`plan.contract`): the
//!   chosen level's error on a *relative* energy against the reference rung,
//!   and the reference rung's own. It is computed before the run, so a plan
//!   and the result of the same job give the same section.
//! - `answer` is an answer job's propagated interval, as the job reported it.
//!
//! They describe different quantities (`ContractInfo` says why), and this
//! report keeps them apart.
//!
//! # Not stored
//!
//! The report is derived on demand — by `plan` and `run` on the served
//! interface, and by `explain` — and never written into a result document,
//! so no stored result and no run id moves.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{
    Budget, CalibrationInfo, CalibrationStatus, Combination, ConfidenceBasis, ErrorTerm, TermKind,
};
use qemicore_common::schema::plan::PlanDocument;
use qemicore_common::schema::remediation::{PatchOp, Remediation};
use qemicore_common::schema::result::{AnswerInfo, CalcResult, ContractInfo};
use qemicore_common::units::Energy;
use qemicore_uq::propagate::{Quantity, linear};
use serde::{Deserialize, Serialize};

/// Schema identifier of an [`UncertaintyReport`].
pub const UNCERTAINTY_SCHEMA: &str = "uncertainty-report/0.1";

/// The trigger the dominant term's ways through carry.
pub const DOMINANT_TRIGGER: &str = "DOMINANT_TERM";

/// What a plan or a result says about its own uncertainty, typed for a caller
/// that must decide from it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UncertaintyReport {
    /// [`UNCERTAINTY_SCHEMA`].
    pub schema: String,
    /// The result's budget about its absolute energy; absent on a plan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub absolute: Option<Section>,
    /// The accuracy contract's relative-energy accounting, when a target
    /// chose the level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative: Option<Section>,
    /// An answer job's propagated interval.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer: Option<Section>,
    /// Whether the calibrated models consulted cover this request.
    pub applicability: Applicability,
}

/// One interval and its dominant-term report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Section {
    /// `absolute_energy`, `relative_energy` or `answer`.
    pub subject: String,
    /// Units of every width in the section.
    pub units: String,
    /// The rule that combined the terms.
    pub combination: Combination,
    /// Whether every contribution was estimated; an incomplete budget has no
    /// interval and no dominant term.
    pub complete: bool,
    /// Contributions known and not estimated.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted: Vec<String>,
    /// Lower deviation of the composed interval.
    pub minus: Option<f64>,
    /// Upper deviation of the composed interval.
    pub plus: Option<f64>,
    /// The weakest confidence basis — what the interval may claim.
    pub basis: Option<ConfidenceBasis>,
    /// Every term with its share, in declaration order.
    pub terms: Vec<TermShare>,
    /// The term to improve first.
    pub dominant: Option<Dominant>,
}

/// One term's part in a section's interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TermShare {
    /// Position in the budget as declared.
    pub index: usize,
    /// `level` / `reference` for the contract; the term's index and kind
    /// otherwise; an answer's source id.
    pub id: String,
    /// Which approximation.
    pub kind: TermKind,
    /// Lower deviation.
    pub minus: f64,
    /// Upper deviation.
    pub plus: f64,
    /// How much to trust it.
    pub basis: ConfidenceBasis,
    /// Euler share of the lower side.
    pub share_minus: Option<f64>,
    /// Euler share of the upper side.
    pub share_plus: Option<f64>,
    /// Share of the whole interval: the two side shares weighted by the two
    /// side widths. Absent for an incomplete budget.
    pub fraction: Option<f64>,
    /// The term's calibration status, when a benchmark model produced it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<CalibrationStatus>,
}

/// The dominant term and what would reduce it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dominant {
    /// Its position in the budget.
    pub index: usize,
    /// Its id, as in [`TermShare::id`].
    pub id: String,
    /// Which approximation.
    pub kind: TermKind,
    /// Its larger deviation.
    pub magnitude: f64,
    /// Its share of the whole interval.
    pub fraction: Option<f64>,
    /// How much to trust it.
    pub basis: ConfidenceBasis,
    /// Whether this build has a way to reduce it that is a change to the job.
    pub reducible: bool,
    /// The ways through, in the remediation schema: a patch to the job where
    /// one exists, a named alternative otherwise.
    pub reduce: Vec<Remediation>,
}

/// The out-of-distribution verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// No calibrated model was consulted: every width is a bound or a
    /// heuristic of its own.
    NotCalibrated,
    /// A benchmark statistic is quoted without any job assessment.
    BenchmarkOnly,
    /// A model was consulted, no measured-domain restriction is violated, and
    /// transfer to this job is not established.
    Unverified,
    /// At least one measured-domain restriction is violated: the request is
    /// outside the calibration distribution and the model's width is only a
    /// heuristic.
    OutOfDistribution,
}

/// The applicability of the calibrated models a plan or result consulted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Applicability {
    /// The worst verdict over every model consulted.
    pub verdict: Verdict,
    /// The verdict over the models behind the absolute budget.
    pub absolute: Verdict,
    /// The verdict over the models behind the relative-energy accounting.
    pub relative: Verdict,
    /// Whether job-level coverage is certified. False in this build for every
    /// model: passing the screens is not validation.
    pub coverage_certified: bool,
    /// Every model consulted, where, and its status and reasons.
    pub models: Vec<ModelUse>,
}

/// One calibrated model consulted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelUse {
    /// `absolute`, `relative.level` or `relative.reference`.
    pub role: String,
    /// The model's method/basis key.
    pub model: String,
    /// The embedded data file, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset: Option<String>,
    /// What the residuals were measured against.
    pub reference: String,
    /// Its status for this request.
    pub status: CalibrationStatus,
    /// Why.
    pub reasons: Vec<String>,
}

fn verdict_of(status: CalibrationStatus) -> Verdict {
    match status {
        CalibrationStatus::BenchmarkOnly => Verdict::BenchmarkOnly,
        CalibrationStatus::Unverified => Verdict::Unverified,
        CalibrationStatus::OutOfDomain => Verdict::OutOfDistribution,
    }
}

fn worst(models: &[ModelUse], prefix: &str) -> Verdict {
    models
        .iter()
        .filter(|m| m.role.starts_with(prefix))
        .map(|m| verdict_of(m.status))
        .max()
        .unwrap_or(Verdict::NotCalibrated)
}

fn model_use(role: &str, info: &CalibrationInfo) -> ModelUse {
    ModelUse {
        role: role.into(),
        model: info.model.clone(),
        dataset: info.dataset.clone(),
        reference: info.reference.clone(),
        status: info.status,
        reasons: info.reasons.clone(),
    }
}

fn applicability(absolute: &[&CalibrationInfo], contract: Option<&ContractInfo>) -> Applicability {
    let mut models: Vec<ModelUse> = absolute
        .iter()
        .map(|info| model_use("absolute", info))
        .collect();
    if let Some(contract) = contract {
        if let Some(info) = contract.level.calibration.as_ref() {
            models.push(model_use("relative.level", info));
        }
        if let Some(info) = contract
            .reference
            .as_ref()
            .and_then(|t| t.calibration.as_ref())
        {
            models.push(model_use("relative.reference", info));
        }
    }
    let absolute = worst(&models, "absolute");
    let relative = worst(&models, "relative");
    Applicability {
        verdict: absolute.max(relative),
        absolute,
        relative,
        coverage_certified: contract.is_some_and(|c| c.coverage_verified),
        models,
    }
}

/// The report for a finished result.
///
/// `spec` is the job as submitted, when the caller has it; it is not needed
/// for any number here.
#[must_use]
pub fn for_result(result: &CalcResult) -> UncertaintyReport {
    let absolute_models: Vec<&CalibrationInfo> = result
        .unc
        .terms
        .iter()
        .filter_map(|t| t.calibration.as_ref())
        .collect();
    let contract = result.plan.contract.as_ref();
    let has_budget = !result.unc.terms.is_empty() || !result.unc.omitted.is_empty();
    UncertaintyReport {
        schema: UNCERTAINTY_SCHEMA.into(),
        absolute: has_budget.then(|| absolute_section(&result.unc)),
        relative: contract.map(relative_section),
        answer: result.answer.as_ref().map(answer_section),
        applicability: applicability(&absolute_models, contract),
    }
}

/// The report for a plan: the relative-energy section and the applicability
/// verdict exactly as the result of the same job will give them.
#[must_use]
pub fn for_plan(plan: &PlanDocument) -> UncertaintyReport {
    let absolute_models: Vec<&CalibrationInfo> = plan.calibration.iter().collect();
    let contract = plan.plan.contract.as_ref();
    UncertaintyReport {
        schema: UNCERTAINTY_SCHEMA.into(),
        absolute: None,
        relative: contract.map(relative_section),
        answer: None,
        applicability: applicability(&absolute_models, contract),
    }
}

/// The Euler shares of `terms` under `combination`, as the answer jobs'
/// dominant-term report computes them: `(share_minus, share_plus, fraction)`
/// per term in declaration order, `None` everywhere for an incomplete budget.
fn shares(
    terms: &[(String, ErrorTerm)],
    combination: Combination,
    omitted: &[String],
) -> Vec<(Option<f64>, Option<f64>, Option<f64>)> {
    let none = vec![(None, None, None); terms.len()];
    if terms.is_empty() || !omitted.is_empty() {
        return none;
    }
    let quantity = Quantity::with_terms("interval", 0.0, terms.iter().cloned());
    let Ok(propagated) = linear::run(
        &Ctx::new(),
        "interval",
        &[(1.0, &quantity)],
        0.0,
        combination,
    ) else {
        return none;
    };
    terms
        .iter()
        .map(|(id, _)| {
            propagated
                .contributions
                .iter()
                .find(|c| &c.source.id == id)
                .map_or((None, None, None), |c| {
                    let finite = |x: f64| x.is_finite().then_some(x);
                    (
                        finite(c.share_minus),
                        finite(c.share_plus),
                        finite(c.fraction),
                    )
                })
        })
        .collect()
}

fn finite(x: f64) -> Option<f64> {
    x.is_finite().then_some(x)
}

fn section(
    subject: &str,
    units: &str,
    budget: &Budget,
    ids: &[String],
    reduce: &dyn Fn(usize, &ErrorTerm) -> (bool, Vec<Remediation>),
) -> Section {
    let named: Vec<(String, ErrorTerm)> = ids
        .iter()
        .cloned()
        .zip(budget.terms.iter().cloned())
        .collect();
    let shares = shares(&named, budget.combination, &budget.omitted);
    let terms: Vec<TermShare> = budget
        .terms
        .iter()
        .enumerate()
        .map(|(index, term)| TermShare {
            index,
            id: ids[index].clone(),
            kind: term.kind,
            minus: term.minus,
            plus: term.plus,
            basis: term.basis,
            share_minus: shares[index].0,
            share_plus: shares[index].1,
            fraction: shares[index].2,
            calibration: term.calibration.as_ref().map(|c| c.status),
        })
        .collect();
    let dominant = budget.dominant().and_then(|largest| {
        let index = budget.terms.iter().position(|t| std::ptr::eq(t, largest))?;
        let (reducible, reduce) = reduce(index, largest);
        Some(Dominant {
            index,
            id: ids[index].clone(),
            kind: largest.kind,
            magnitude: largest.magnitude(),
            fraction: shares[index].2,
            basis: largest.basis,
            reducible,
            reduce,
        })
    });
    let (minus, plus) = budget.total();
    Section {
        subject: subject.into(),
        units: units.into(),
        combination: budget.combination,
        complete: budget.omitted.is_empty(),
        omitted: budget.omitted.clone(),
        minus: finite(minus),
        plus: finite(plus),
        basis: budget.basis(),
        terms,
        dominant,
    }
}

fn absolute_section(budget: &Budget) -> Section {
    let ids: Vec<String> = budget
        .terms
        .iter()
        .enumerate()
        .map(|(index, term)| format!("{index}:{}", tag(&term.kind)))
        .collect();
    section("absolute_energy", "hartree", budget, &ids, &|_, term| {
        (false, absolute_ways(term.kind))
    })
}

/// What reduces an absolute-energy term of each kind, named: none of these is
/// a patch this build can promise the effect of.
fn absolute_ways(kind: TermKind) -> Vec<Remediation> {
    let (name, effect) = match kind {
        TermKind::Basis => (
            "a larger basis, or a two-point CBS ladder such as method.basis = cc-pV[DT]Z",
            "shrinks the basis-incompleteness term; its new width is the run's to report",
        ),
        TermKind::Method => (
            "a more complete correlation treatment, pinned (e.g. CCSD(T) in a finite basis)",
            "removes this method's calibrated miss; the replacement's own error is its card's, not a contract claim",
        ),
        TermKind::Numeric => (
            "tighter convergence thresholds or a finer grid (engine.scf, --grid fine)",
            "shrinks the numeric residue",
        ),
        TermKind::ActiveSpace => (
            "a larger active space (task.active_space)",
            "shrinks the truncation term",
        ),
        TermKind::Factorization => (
            "a higher factorization rank or tighter threshold",
            "shrinks the factorization term, which is exactly computable",
        ),
        _ => (
            "the control named by the term's source",
            "shrinks this term; the method card names the control",
        ),
    };
    vec![Remediation::alternative(DOMINANT_TRIGGER, name, effect)]
}

fn relative_section(contract: &ContractInfo) -> Section {
    let mut budget = Budget::new();
    budget.push(contract.level.clone());
    let mut ids = vec!["level".to_owned()];
    if let Some(reference) = contract.reference.clone() {
        budget.push(reference);
        ids.push("reference".to_owned());
    }
    let claim = budget.terms.iter().map(ErrorTerm::magnitude).sum::<f64>();
    let top = contract.reference.is_none();
    section("relative_energy", "hartree", &budget, &ids, &|index, _| {
        relative_ways(index, top, claim, &contract.reference_level)
    })
}

/// The ways through the contract's dominant term. The chosen level's own
/// band, below the top of the ladder, is reduced by asking the contract for
/// less than the current claim: it then chooses the cheapest level claiming
/// that, by its own rule. The reference rung's error, or the top rung's own,
/// has no level above it in this build.
fn relative_ways(
    index: usize,
    top: bool,
    claim: f64,
    reference_level: &str,
) -> (bool, Vec<Remediation>) {
    if index == 0 && !top {
        let kcal = Energy::hartree(claim).as_kcal_per_mol();
        // Hundredths, rounded down, so the request is strictly below the
        // claim the current level was chosen on.
        let tighter = ((kcal - 0.005) * 100.0).floor() / 100.0;
        if tighter > 0.0 {
            return (
                true,
                vec![
                    Remediation::patch(
                        DOMINANT_TRIGGER,
                        vec![
                            PatchOp::replace("/task/target", format!("{tighter:.2} kcal/mol")),
                        ],
                        &format!(
                            "asks the contract for less than the current level's ~{kcal:.1} kcal/mol claim; \
                             it chooses the cheapest level claiming that, up the ladder toward {reference_level}"
                        ),
                    )
                    .closing_with("success, or TARGET_UNREACHABLE when no level claims less"),
                ],
            );
        }
    }
    (
        false,
        vec![Remediation::alternative(
            DOMINANT_TRIGGER,
            "CCSD(T) near the basis-set limit under a measured error model, which this build's contract ladder does not have",
            "no change to the job reduces this term in this build: it is the error of the ladder's reference itself",
        )],
    )
}

fn answer_section(answer: &AnswerInfo) -> Section {
    let terms: Vec<TermShare> = answer
        .contributions
        .iter()
        .enumerate()
        .map(|(index, c)| TermShare {
            index,
            id: c.id.clone(),
            kind: c.kind,
            minus: (-c.at_upper).max(-c.at_lower).max(0.0),
            plus: c.at_upper.max(c.at_lower).max(0.0),
            basis: c.basis,
            share_minus: None,
            share_plus: None,
            fraction: finite(c.fraction),
            calibration: None,
        })
        .collect();
    let dominant = answer.dominant.as_ref().and_then(|id| {
        let term = terms.iter().find(|t| &t.id == id)?;
        Some(Dominant {
            index: term.index,
            id: id.clone(),
            kind: term.kind,
            magnitude: term.minus.max(term.plus),
            fraction: term.fraction,
            basis: term.basis,
            reducible: false,
            reduce: vec![Remediation::alternative(
                DOMINANT_TRIGGER,
                &format!("a better energy for {id}: rerun that species at a tighter level and update its record"),
                "shrinks the answer's largest source; the answer job itself runs no electronic structure",
            )],
        })
    });
    Section {
        subject: "answer".into(),
        units: answer.answer.units.clone(),
        combination: answer.combination,
        complete: answer.omitted.is_empty(),
        omitted: answer.omitted.clone(),
        minus: finite(answer.answer.minus),
        plus: finite(answer.answer.plus),
        basis: answer.basis,
        terms,
        dominant,
    }
}

fn tag<T: Serialize>(value: &T) -> String {
    serde_json::to_value(value)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn term(kind: TermKind, minus: f64, plus: f64) -> ErrorTerm {
        ErrorTerm::asymmetric(kind, minus, plus, ConfidenceBasis::Heuristic)
    }

    #[test]
    fn shares_are_the_euler_allocation_and_the_dominant_is_the_budgets() {
        let mut budget = Budget::new();
        budget.push(term(TermKind::Basis, 0.01, 0.0));
        budget.push(term(TermKind::Method, 0.008, 0.008));
        let section = absolute_section(&budget);
        // Linear rule: lower side 0.018 split 10:8, upper 0.008 all method;
        // fractions weight the sides by their widths (0.018 and 0.008).
        let basis = &section.terms[0];
        assert!((basis.share_minus.unwrap() - 10.0 / 18.0).abs() < 1e-12);
        assert!(basis.share_plus.unwrap().abs() < 1e-12);
        assert!((basis.fraction.unwrap() - 0.010 / 0.026).abs() < 1e-12);
        let method = &section.terms[1];
        assert!((method.fraction.unwrap() - 0.016 / 0.026).abs() < 1e-12);
        // The dominant term is the schema's rule — the largest single term —
        // which is what the store's `dominant` column holds.
        let dominant = section.dominant.unwrap();
        assert_eq!(dominant.kind, budget.dominant().unwrap().kind);
        assert_eq!(dominant.kind, TermKind::Basis);
    }

    #[test]
    fn an_incomplete_budget_has_no_interval_and_no_dominant_term() {
        let mut budget = Budget::new();
        budget.push(term(TermKind::Numeric, 1e-6, 1e-6));
        budget.omitted.push("method error".into());
        let section = absolute_section(&budget);
        assert!(!section.complete && section.minus.is_none() && section.dominant.is_none());
        assert!(section.terms[0].fraction.is_none());
    }

    #[test]
    fn the_tighter_target_is_strictly_below_the_claim() {
        let claim = Energy::kcal_per_mol(28.88).as_hartree();
        let (reducible, ways) = relative_ways(0, false, claim, "MP2/cc-pV[DT]Z");
        assert!(reducible);
        let patch = ways[0].patch_ops().unwrap();
        assert_eq!(patch[0].value.as_ref().unwrap(), "28.87 kcal/mol");
        let (reducible, _) = relative_ways(1, false, claim, "MP2/cc-pV[DT]Z");
        assert!(
            !reducible,
            "the reference rung's own error has nothing above it"
        );
        let (reducible, _) = relative_ways(0, true, claim, "MP2/cc-pV[DT]Z");
        assert!(!reducible, "the top rung's own error has nothing above it");
    }
}
