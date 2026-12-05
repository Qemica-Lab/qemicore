//! The accuracy contract: `(property, target uncertainty)` in, a level of
//! theory out.
//!
//! # What the contract replaces
//!
//! "B3LYP/6-31G\*" is chosen from folklore. A user who knows what they want can
//! pin it, and should; a user who wants *an answer good to a stated tolerance*
//! currently has to learn the folklore first. This is the other interface: state
//! the tolerance, and the engine picks the cheapest level that claims to meet
//! it, reports what it picked, why, and what error it expects.
//!
//! # The part that is honest and the part that is not yet
//!
//! The selection is real: a deterministic ladder, a stated expected error per
//! rung, the cheapest rung that clears the target, and a refusal naming what
//! would close the gap when none does.
//!
//! The ladder uses embedded reaction-energy fits, including W4-11 statistics
//! for its reference rung. The reference rung's figure is a held-out model
//! keyed by the job's spin class, closed-shell or open-shell, decided from the
//! multiplicity in the specification before anything runs ([`classes`]); the
//! rungs below it are same-sample bands against it. Those are measurements of
//! a benchmark, not validated coverage for a new molecule. Raw selections retain the benchmark statistics;
//! emitted job/plan terms are explicitly heuristic with applicability metadata.
//! In particular a single-molecule request does not establish exchangeability
//! with a reaction-energy distribution. `met` remains the numerical planning
//! verdict; `coverage_verified` is false until that separate question is resolved.
//!
//! # Why the figures are for *relative* energies
//!
//! An absolute total energy from any method implemented here is wrong by far
//! more than any target a user would set — Hartree–Fock misses the entire
//! correlation energy, hundreds of millihartree on a small molecule. Nobody
//! wants absolute total energies to chemical accuracy and no published error
//! statistic measures them. What "1 kcal/mol" means, universally, is a *reaction
//! energy* or a conformer difference, where the large common errors cancel.
//!
//! The figures describe benchmark relative-energy errors, not validated error
//! coverage for an arbitrary pair of calculations or an absolute total energy.
//!
//! # Chemical accuracy is refused, and that is the headline
//!
//! 1 kcal/mol is the target everyone asks for. No level here claims it. MP2 at
//! the complete-basis limit has an intrinsic error of several kcal/mol on
//! main-group thermochemistry. The coupled-cluster composite above it
//! ([`COMPOSITE`]: CCSD(T)/cc-pVDZ with an MP2 focal-point correction to the
//! cc-pV\[TQ\]Z limit) is measured against W4-11 like the reference rung, and
//! its held-out interval on closed-shell hydrogenation energies is about
//! 2.5 kcal/mol wide for molecules of hydrogen to neon and about 10 for
//! molecules with a second-row element ([`rows`]) — set by the hardest
//! molecules of each population, not by the typical one. The contract therefore still *refuses* the most common
//! request and names what would satisfy it, which is more useful than
//! returning a level and letting the user believe otherwise.

use std::sync::LazyLock;

use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use qemicore_uq::Calibration;
pub mod classes;
pub mod climb;
#[cfg(test)]
mod composite_tests;
pub(crate) mod dft;
#[cfg(test)]
mod dft_tests;
pub mod envelope;
mod estimator;
pub mod learned;
pub mod rows;
pub use classes::SpinClass;
pub use rows::Row;

/// What a job's error models are keyed by: its spin class and the row class
/// of its elements, both decided from the specification alone, before the
/// level is chosen ([`classes`], [`rows`]).
///
/// The spin class keys the reference rung's model and decides whether the
/// coupled-cluster composite has one at all; the row class keys the
/// composite's. With no job in hand both are `None`: the reference rung's
/// pooled model, and no composite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct JobClass {
    /// Closed-shell or open-shell, by `mol.mult`; `None` with no job in hand.
    pub spin: Option<SpinClass>,
    /// First-row or second-row, by the molecule's heaviest element; `None`
    /// with no job in hand, for an element past argon and for a molecule
    /// that cannot be read.
    pub row: Option<Row>,
}

impl JobClass {
    /// The class of a job, read from its specification.
    #[must_use]
    pub fn of(spec: &qemicore_common::schema::job::JobSpec) -> Self {
        Self {
            spin: SpinClass::of(spec),
            row: rows::row_of(spec),
        }
    }
}

impl From<Option<SpinClass>> for JobClass {
    /// A spin class with no molecule in hand: no row class.
    fn from(spin: Option<SpinClass>) -> Self {
        Self { spin, row: None }
    }
}

/// The vendored calibration, written by `tools/calibrate`.
///
/// Compiled in rather than read at runtime, for the same reason the basis sets
/// are: a calculation must not depend on a file that may or may not be beside
/// the binary, and a calibration from a different build is exactly the drift
/// the run id exists to prevent. `the_vendored_calibration_matches_this_build`
/// asserts the file's engine version is this one.
static CALIBRATION: LazyLock<Calibration> = LazyLock::new(|| {
    Calibration::from_json(include_str!(
        "../../../data/benchmarks/ladder-reactions.json"
    ))
    .expect("the vendored calibration parses: tools/calibrate wrote it and a test reads it")
});

/// The reference rung measured against W4-11, vendored by
/// `cargo run --release -p calibrate -- --set w4-11`. Two models from one
/// set: the 140 total atomization energies, the most demanding relative
/// energy there is, and 126 hydrogenation energies derived from them, which
/// conserve heavy atoms and (for closed shells) electron pairs and so see
/// what a relative energy between molecules of the same bonds sees. Before
/// these, the top rung's error was a literature heuristic. The contract no
/// longer takes its figure from the pooled same-sample summaries in these
/// files: [`classes`] replays held-out models per spin class from the
/// residuals they hold.
static W4: LazyLock<Calibration> = LazyLock::new(|| {
    serde_json::from_str(include_str!(
        "../../../data/benchmarks/w4-11-calibration.json"
    ))
    .expect("the vendored W4-11 calibration parses")
});
static W4_HYDROGENATION: LazyLock<Calibration> = LazyLock::new(|| {
    serde_json::from_str(include_str!(
        "../../../data/benchmarks/w4-11-hydrogenation-calibration.json"
    ))
    .expect("the vendored W4-11 hydrogenation calibration parses")
});

/// The composite measured against W4-11 ([`COMPOSITE`]), vendored by
/// `cargo run --release -p calibrate -- --set w4-11-composite`: the
/// hydrogenation energies of the closed-shell species, each at the job the
/// rung writes. [`classes`] replays the held-out model from these residuals.
static W4_COMPOSITE: LazyLock<Calibration> = LazyLock::new(|| {
    serde_json::from_str(include_str!(
        "../../../data/benchmarks/w4-11-composite-hydrogenation-calibration.json"
    ))
    .expect("the vendored W4-11 composite calibration parses")
});

/// MP2 against full CI on the systems small enough to diagonalise: how much
/// second-order perturbation theory misses, as a multiple of the correlation
/// energy it finds. Vendored by `cargo run --release -p calibrate -- --set
/// fci`; the model is over single-reference systems and says so.
static FCI: LazyLock<Calibration> = LazyLock::new(|| {
    serde_json::from_str(include_str!(
        "../../../data/benchmarks/fci-mp2-calibration.json"
    ))
    .expect("the vendored full-CI calibration parses")
});

/// MP2's method term for a job whose correlation energy is `correlation`.
///
/// The benchmark-derived multiple times this job's own correlation energy, which is
/// what a dimensionless model of a truncation buys: an absolute interval from
/// two-electron systems would say nothing about a molecule with forty. MP2
/// lands above the exact energy on every system in the set, so the interval
/// is asymmetric — the truth lies **below** the reported value by up to the
/// upper end, and barely above it at all.
///
/// Compatibility helper without a caller context. Returns `None` for unavailable
/// or invalid estimates; use [`mp2_method_term_with_ctx`] for typed errors.
/// `None` when the vendored file carries no model, which leaves the caller's
/// own heuristic in place rather than claiming a calibration that is missing.
/// The width is transferred as a heuristic with no job coverage claim; nominal
/// benchmark coverage and the missing applicability checks remain in metadata.
#[must_use]
pub fn mp2_method_term(correlation: f64) -> Option<ErrorTerm> {
    mp2_method_term_with_ctx(&qemicore_common::ctx::Ctx::new(), correlation)
        .ok()
        .flatten()
}

/// Context-aware native empirical MP2 transfer, with recorded model/unit identity.
/// # Errors
/// Propagates malformed calibration, nonfinite scaling, memory and cancellation.
pub fn mp2_method_term_with_ctx(
    ctx: &qemicore_common::ctx::Ctx,
    correlation: f64,
) -> Result<Option<ErrorTerm>> {
    let Some(model) = FCI.model("MP2", "any") else {
        return Ok(None);
    };
    let Some(mut term) = estimator::term(
        ctx,
        estimator::Dataset::Fci,
        "MP2",
        "any",
        Some(Energy::hartree(correlation.abs())),
    )?
    else {
        return Ok(None);
    };
    if let Some(info) = term.calibration.as_mut() {
        info.dataset = Some("data/benchmarks/fci-mp2-calibration.json".into());
    }
    term.restrict_calibration(
        qemicore_common::schema::error_term::CalibrationStatus::Unverified,
        vec!["no job context or validated single-reference diagnostic supplied".into()],
    );
    term.source = Some(format!(
        "native empirical interval over {} MP2-against-full-CI residuals, each the miss as a multiple \
         of MP2's own correlation energy, times this job's; single-reference systems within \
         twelve qubits, so a job whose reference is not dominant is outside this distribution \
         (see the calibration's note, which names the multireference case and what it misses by)",
        model.residuals.len()
    ));
    Ok(Some(term))
}

/// Transfer relative-energy statistics to a plan only as an explicit heuristic.
pub(crate) fn unverified_contract_term(mut term: ErrorTerm) -> ErrorTerm {
    if let Some(info) = term
        .calibration
        .as_mut()
        .filter(|info| info.dataset.is_none())
    {
        info.dataset = Some(
            if info.reference == "W4-11" {
                "data/benchmarks/w4-11-hydrogenation-calibration.json"
            } else {
                "data/benchmarks/ladder-reactions.json"
            }
            .into(),
        );
    }
    term.restrict_calibration(
        qemicore_common::schema::error_term::CalibrationStatus::Unverified,
        vec!["reaction-energy statistics are not calibrated absolute-energy errors".into(),
             "a single-molecule request does not specify a reaction or establish exchangeability with the benchmark".into()],
    );
    term
}

/// Surface the same assessment to plain-text and agent consumers.
pub(crate) fn warn_applicability(result: &mut qemicore_common::schema::result::CalcResult) {
    use qemicore_common::schema::error_term::CalibrationStatus;
    let mut assessments: Vec<_> = result
        .unc
        .terms
        .iter()
        .filter_map(|t| t.calibration.as_ref())
        .collect();
    if let Some(contract) = result.plan.contract.as_ref() {
        assessments.extend(contract.level.calibration.iter());
        assessments.extend(
            contract
                .reference
                .iter()
                .filter_map(|t| t.calibration.as_ref()),
        );
    }
    if assessments.is_empty() {
        return;
    }
    let outside = assessments
        .iter()
        .any(|a| a.status == CalibrationStatus::OutOfDomain);
    let code = if outside {
        "CALIBRATION_OUT_OF_DOMAIN"
    } else {
        "CALIBRATION_UNVERIFIED"
    };
    if result.warnings.iter().any(|w| w.code == code) {
        return;
    }
    result.warnings.push(qemicore_common::error::Warning {
        code: code.into(),
        severity: qemicore_common::error::Severity::Warning,
        stage: "calibration".into(),
        message: format!("Benchmark statistics are {} for this request. Nominal benchmark coverage is not certified job coverage; transferred widths are heuristics. See each term's calibration record for measured scope and reasons.", if outside { "outside their measured domain" } else { "unverified" }),
    });
}

/// Screen only the measured envelope of the embedded full-CI calibration:
/// its composition, charge and spin families, its system/basis pairs, its
/// twelve-spin-orbital ceiling, and the range of bonded-distance ratios of
/// the fitted molecules ([`envelope`]). Each is a necessary condition, so a
/// violation is `out_of_domain` and passing all of them is still
/// `unverified`: it does not establish single-reference character or
/// coverage for a new geometry. No fitted gap threshold is invented here.
pub(crate) fn assess_mp2_term(
    mut term: ErrorTerm,
    mol: &qemicore_mol::Molecule,
    basis: &qemicore_basis::BasisSet,
) -> ErrorTerm {
    use qemicore_common::schema::error_term::CalibrationStatus;
    let mut elements: Vec<_> = mol.atoms.iter().map(|a| a.z).collect();
    elements.sort_unstable();
    // These families/charges are the included SYSTEMS in tools/calibrate/src/fci.rs.
    let family = match (elements.as_slice(), mol.charge, mol.multiplicity) {
        ([1, 1], 0, 1) | ([1, 2] | [1, 1, 1], 1, 1) => "hydrogen",
        ([2], 0, 1) => "helium",
        ([4] | [1, 3], 0, 1) | ([1, 4], 1, 1) => "beryllium-lithium",
        _ => "absent",
    };
    let mut reasons = Vec::new();
    if family == "absent" {
        reasons.push(
            "composition/charge/spin is not represented among the fitted system families".into(),
        );
    }
    let basis_matches = match family {
        "hydrogen" => matches!(basis.name.as_str(), "STO-3G" | "6-31G"),
        "helium" => matches!(basis.name.as_str(), "6-31G" | "cc-pVDZ"),
        "beryllium-lithium" => basis.name == "STO-3G",
        _ => false,
    };
    if !basis_matches {
        reasons.push("system/basis pair is outside the fitted families".into());
    }
    if basis.n_functions() > 6 {
        reasons
            .push("more than twelve spin orbitals; the fitted systems use at most twelve".into());
    }
    let status = if reasons.is_empty() {
        CalibrationStatus::Unverified
    } else {
        CalibrationStatus::OutOfDomain
    };
    reasons.push("geometry transfer and single-reference dominance have not been validated; SCF convergence alone does not establish either".into());
    term.restrict_calibration(status, reasons);
    // After the restriction, which replaces the reasons: the bonded-distance
    // screen appends its own and can only demote the status set above.
    envelope::assess(envelope::FULL_CI, Some(mol), envelope::THIS_GEOMETRY).apply(&mut term);
    term
}

/// Whether `rung` is the reference rung: the one level measured against
/// W4-11, whose own error is a held-out class model.
fn is_reference(rung: &Rung) -> bool {
    rung == reference_rung()
}

/// A rung's own error for a job of class `class`: for the reference rung,
/// its held-out interval on W4-11 hydrogenation energies — for a
/// closed-shell job with a row class, that class's ([`rows::reference`]:
/// first-row or second-row); for every other job its spin class's
/// ([`classes`]), the pooled one when the class has no model or none is in
/// hand — and infinite when there is no model at all, so that nothing is
/// selected on a figure that does not exist. Any other rung has only its
/// heuristic. The hydrogenation figure is the one composed into every rung's
/// relative-energy claim; the atomization figure is reported beside it and is
/// not a worst case: it is the wider of the two for the closed-shell and
/// pooled populations and the narrower for the open-shell one.
fn own_error(rung: &Rung, class: JobClass) -> f64 {
    if is_reference(rung) {
        // A closed-shell job with a row class: that class's model. Every
        // other job: its spin class's. A bundle that does not replay is no
        // figure at all, never the other bundle's.
        match rows::reference(class) {
            Ok(Some(adopted)) => adopted.width(),
            Ok(None) => {
                classes::reference(class.spin).map_or(f64::INFINITY, classes::Adopted::width)
            }
            Err(_) => f64::INFINITY,
        }
    } else if is_composite(rung) {
        // Its own held-out model for the job's row class; infinite for a job
        // that is not known to be closed-shell, which has none.
        rows::composite(class).map_or(f64::INFINITY, rows::Adopted::width)
    } else {
        rung.expected_error
    }
}

/// A rung's own term, see [`own_error`].
fn own_term(rung: &Rung, class: JobClass) -> Result<ErrorTerm> {
    if is_reference(rung) {
        match rows::reference(class)? {
            Some(adopted) => Ok(adopted.term.clone()),
            None => Ok(classes::reference(class.spin)?.term.clone()),
        }
    } else if is_composite(rung) {
        Ok(rows::composite(class)?.term.clone())
    } else {
        Ok(heuristic_term(rung))
    }
}

/// How a rung's own error is known, for the rationale.
fn own_basis(rung: &Rung, class: JobClass) -> String {
    if is_reference(rung) {
        rows::describe_reference(class).unwrap_or_else(|| classes::describe(class.spin))
    } else if is_composite(rung) {
        rows::describe(class)
    } else {
        "uncalibrated".to_owned()
    }
}

/// How a rung's claim against the truth is known, for a refusal: the
/// reference rung's own model, or, for a rung measured against it, that
/// rung's band plus the model. [`own_basis`] alone would call such a rung
/// uncalibrated, which is its literature figure's standing and not its
/// claim's.
fn claim_basis(rung: &Rung, class: JobClass) -> String {
    let reference = reference_rung();
    let banded = calibration_for(rung)
        .model(rung.model_method(), rung.basis)
        .is_some();
    if banded && !is_reference(rung) {
        format!(
            "its same-sample band against {}/{} plus that reference's own error: {}",
            reference.model_method(),
            reference.basis,
            own_basis(reference, class)
        )
    } else {
        own_basis(rung, class)
    }
}

/// The reference rung's own error with no job in hand: the pooled model.
#[cfg(test)]
fn reference_error() -> f64 {
    reference_error_for(None)
}

/// The reference rung's own error for a job of spin class `class`, see
/// [`own_error`].
fn reference_error_for(class: impl Into<JobClass>) -> f64 {
    own_error(reference_rung(), class.into())
}

/// The vendored calibration, for anyone who wants to read the residuals.
#[must_use]
pub fn calibration() -> &'static Calibration {
    &CALIBRATION
}

/// The rung the bands of the rungs below it are relative to:
/// `MP2/cc-pV[DT]Z`, the top of the second-order ladder. It is no longer the
/// top of [`LADDER`]: the composite ([`COMPOSITE`]) stands above it with a
/// model of its own, and nothing is measured against the composite.
#[must_use]
pub fn reference_rung() -> &'static Rung {
    &WAVEFUNCTION_LADDER[WAVEFUNCTION_LADDER.len() - 1]
}

/// The job a contract's level runs as, written as a pinned request: `spec`
/// with its target and budget cleared and `rung` applied
/// ([`Rung::apply_to`]). It is the request a user would write to run that
/// level by hand, and it has the contracted job's run id.
///
/// Anything built from the request after the run — the second calculation of
/// the composite's focal-point correction — is built from this and not from
/// `spec`, which names no level at all.
#[must_use]
pub fn pinned(
    spec: &qemicore_common::schema::job::JobSpec,
    rung: &Rung,
) -> qemicore_common::schema::job::JobSpec {
    let mut pinned = spec.clone();
    pinned.task.target = None;
    pinned.task.budget = None;
    pinned.task.level = None;
    rung.apply_to(&mut pinned);
    pinned
}

/// A rung's key, as `task.level` and a result's `plan.level` spell it.
#[must_use]
pub fn key(rung: &Rung) -> String {
    Calibration::key(rung.model_method(), rung.basis)
}

/// The rung a `task.level` names.
///
/// # Errors
/// [`QError::InvalidInput`] naming the ladder's levels.
pub fn named_rung(level: &str) -> Result<Rung> {
    LADDER
        .iter()
        .find(|rung| key(rung) == level.trim())
        .copied()
        .ok_or_else(|| QError::InvalidInput {
            field: "task.level".into(),
            message: format!(
                "{level:?} is not a level of the accuracy contract's ladder; its levels are \
                 {} ({} is the coupled-cluster composite: {})",
                LADDER.iter().map(key).collect::<Vec<_>>().join(", "),
                key(&COMPOSITE),
                COMPOSITE.described()
            ),
        })
}

/// The contract on a level the request named (`task.level`): that rung's
/// selection for a job of spin class `class`, with a rationale that says it
/// was named and what it claims against the target. Nothing is chosen, so a
/// claim over the target is not a refusal: the verdict is the report's.
///
/// # Errors
/// [`QError::InvalidInput`] under `task.level` when the level has no error
/// model for the class or no cost prediction for the job — it is not a level
/// the contract can say anything about there; [`QError::TargetUnreachable`]
/// when a budget does not admit it.
pub fn named(
    class: JobClass,
    rung: Rung,
    target_hartree: f64,
    budget_seconds: Option<f64>,
    predict: &dyn Fn(&Rung) -> f64,
) -> Result<Selection> {
    let invalid = |message: String| QError::InvalidInput {
        field: "task.level".into(),
        message,
    };
    let claim = effective_error_in(&rung, class);
    if !claim.is_finite() {
        return Err(invalid(format!(
            "{} has no error model for this job ({}), so the contract can report nothing on \
             it; name another level, or pin the method without task.target",
            rung.described(),
            if is_composite(&rung) {
                COMPOSITE_CLOSED_SHELL_ONLY
            } else {
                "no calibration of this level covers the job's spin class"
            }
        )));
    }
    let seconds = predict(&rung);
    if !(seconds.is_finite() && seconds >= 0.0) {
        return Err(invalid(format!(
            "{} is not eligible for this job: the contract's cost model has no prediction for \
             it here. A restricted level needs a closed shell, a functional needs the default \
             grid and the dense build, and the coupled-cluster composite needs a closed shell \
             within its size ceiling, density-fitted with the conventional frozen core. Name \
             another level, or pin the method without task.target",
            rung.described()
        )));
    }
    if let Some(budget) = budget_seconds.filter(|budget| seconds > *budget) {
        return Err(QError::TargetUnreachable {
            target: format!(
                "{:.3} kcal/mol within {budget:.0} s",
                Energy::hartree(target_hartree).as_kcal_per_mol()
            ),
            achieved: format!(
                "{} was named by task.level and is predicted to take about {seconds:.0} s, \
                 over the {budget:.0} s budget. Raise the budget to about {:.0} s, name a \
                 cheaper level, or drop the budget ({COST_MODEL})",
                rung.described(),
                (seconds * 1.1).ceil()
            ),
        });
    }
    let mut selection = selection_in(class, rung, target_hartree, budget_seconds, predict)?;
    selection.named = true;
    // The same account of how the figure is known, under what it is: a
    // level the request named, and its verdict against the target.
    let account = selection
        .rationale
        .split_once(" expected to meet it: ")
        .map_or(selection.rationale.as_str(), |(_, account)| account);
    selection.rationale = format!(
        "named <- task.level {} against target {:.2} kcal/mol, which its claim of {:.1} \
         kcal/mol {}; nothing was selected and no other level is tried: {account}",
        key(&rung),
        Energy::hartree(target_hartree).as_kcal_per_mol(),
        Energy::hartree(claim).as_kcal_per_mol(),
        if claim <= target_hartree {
            "meets"
        } else {
            "does not meet"
        },
    );
    Ok(selection)
}

/// Whether `rung` is the coupled-cluster composite.
#[must_use]
pub fn is_composite(rung: &Rung) -> bool {
    *rung == COMPOSITE
}

/// What a rung's error against the **truth** is taken to be when choosing one.
///
/// A calibrated rung's model measures its distance from the reference rung, and
/// the reference has its own distance from the truth: its held-out class
/// model against W4-11 ([`classes`]). The error used for selection is the
/// sum, and that sum is what stops a cheap rung from claiming chemical
/// accuracy because it happens to agree with MP2: no rung can come out better
/// than the reference it was measured against.
///
/// The top rung has no model against a better level of this build; its own
/// error is its held-out interval against W4-11.
///
/// This is the figure with no job in hand: the reference's pooled model. A
/// job's figure is [`effective_error_for`] with its spin class.
#[must_use]
pub fn effective_error(rung: &Rung) -> f64 {
    effective_error_for(rung, None)
}

/// [`effective_error`] for a job of spin class `class`: the rung's band
/// against the reference rung plus the reference's held-out error **for that
/// class**. The sum is taken in every class, so in none of them does a rung
/// come out better than the reference it was measured against. `None` is the
/// pooled model. Infinite when the reference has no model for the class and
/// none pooled.
#[must_use]
pub fn effective_error_for(rung: &Rung, class: Option<SpinClass>) -> f64 {
    effective_error_in(rung, class.into())
}

/// [`effective_error_for`] for a job's whole class ([`JobClass`]): its spin
/// class and the row class of its elements. The row class keys the
/// coupled-cluster composite's own model; every other rung reads the spin
/// class alone. With no row class a closed-shell job's composite figure is
/// the pooled one.
#[must_use]
pub fn effective_error_in(rung: &Rung, class: JobClass) -> f64 {
    match estimator::term(
        &qemicore_common::ctx::Ctx::new(),
        dataset(rung),
        rung.model_method(),
        rung.basis,
        None,
    ) {
        Ok(Some(term)) => term.minus.max(term.plus) + reference_error_for(class),
        Ok(None) if rung.functional.is_some() => f64::INFINITY,
        Ok(None) => own_error(rung, class),
        Err(_) => f64::INFINITY,
    }
}

/// Conservative transient admission for the small embedded estimator models.
/// Each model's validation and isolated prediction fit this ceiling, unit-tested.
pub(crate) const ESTIMATOR_BYTES: u64 = 3 << 20;

/// Whether a stored term may be served by this build: the estimator's model,
/// request and width are what this build would write, and a term this build
/// screens carries a geometry-screen record under this build's rule, radius
/// table and quoted range, with a status that agrees with what the record
/// says ([`envelope::is_recorded`]). The screen's verdict is not re-derived
/// here, the geometry not being at hand. A document from before the screen,
/// from another rule or range, or whose record says out of domain while its
/// status does not, is recomputed under the same job identity.
pub(crate) fn estimator_is_current(
    ctx: &qemicore_common::ctx::Ctx,
    term: &ErrorTerm,
    correlation: Option<f64>,
) -> bool {
    estimator::current(ctx, term, correlation) && envelope::is_recorded(term)
}

/// Parse a target uncertainty.
///
/// Accepts `kcal/mol`, `kJ/mol`, `eV`, `mHa` and `Ha`, because a user thinks in
/// whichever their field uses and a contract that accepted only atomic units
/// would be asking them to convert before they could ask a question. The number
/// may carry a decimal exponent (`1e-3 Ha`), a small tolerance being naturally
/// written with one.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an unparseable target or an unknown
/// unit, naming the units that work — a target is a short string a user typed,
/// so the refusal is the only documentation they will read.
pub fn parse_target(text: &str) -> Result<f64> {
    let trimmed = text.trim();
    let split = trimmed
        .char_indices()
        .find(|&(at, c)| (c.is_alphabetic() || c == '/') && !is_exponent(trimmed, at))
        .map(|(at, _)| at)
        .ok_or_else(|| bad_target(trimmed, "no unit"))?;
    let (number, unit) = trimmed.split_at(split);
    let value: f64 = number
        .trim()
        .parse()
        .map_err(|_| bad_target(trimmed, "the number does not parse"))?;
    if !value.is_finite() || value <= 0.0 {
        return Err(bad_target(trimmed, "the tolerance must be positive"));
    }

    let hartree = match unit.trim().to_ascii_lowercase().as_str() {
        "kcal/mol" | "kcal" => Energy::kcal_per_mol(value).as_hartree(),
        "kj/mol" | "kj" => Energy::kj_per_mol(value).as_hartree(),
        "ev" => Energy::electronvolt(value).as_hartree(),
        "mha" | "mhartree" => value * 1e-3,
        "ha" | "hartree" | "au" => value,
        other => return Err(bad_target(trimmed, &format!("unknown unit {other:?}"))),
    };
    Ok(hartree)
}

/// Whether the byte at `at` is the `e` of a decimal exponent rather than the
/// start of a unit: after a digit or a point, and before a digit or a signed
/// digit. `1e-3 Ha` is then a number and a unit, while the `e` of `1 eV` and
/// of `1eV` still starts the unit.
fn is_exponent(text: &str, at: usize) -> bool {
    let bytes = text.as_bytes();
    let digit = |index: usize| bytes.get(index).is_some_and(u8::is_ascii_digit);
    let mantissa = at
        .checked_sub(1)
        .and_then(|before| bytes.get(before))
        .is_some_and(|b| b.is_ascii_digit() || *b == b'.');
    let signed = matches!(bytes.get(at + 1), Some(b'+' | b'-'));
    matches!(bytes.get(at), Some(b'e' | b'E'))
        && mantissa
        && (digit(at + 1) || (signed && digit(at + 2)))
}

fn bad_target(text: &str, why: &str) -> QError {
    QError::InvalidInput {
        field: "task.target".into(),
        message: format!(
            "cannot read the target {text:?}: {why}. Write a positive number and \
             a unit, one of kcal/mol, kJ/mol, eV, mHa or Ha — for example \
             \"1 kcal/mol\" or \"2 mHa\""
        ),
    }
}

/// One rung of the method/basis ladder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rung {
    /// Method name, as `method.method` would take it.
    pub method: &'static str,
    /// Named density functional, distinct from its SCF reference method.
    pub functional: Option<&'static str>,
    /// Basis name, as `method.basis` would take it.
    pub basis: &'static str,
    /// Expected error on a **relative** energy, in Hartree.
    ///
    /// Order-of-magnitude, from the literature, uncalibrated. See the module
    /// docs; a calibration is what would replace these with measured figures.
    pub expected_error: f64,
    /// Rough relative cost, for ordering. Not a timing.
    pub cost: u32,
    /// The basis set or ladder of an MP2 focal-point correction
    /// (`method.focal_point.basis`), for the one rung that is a composite
    /// ([`COMPOSITE`]); `None` on every other rung.
    pub focal_point: Option<&'static str>,
}

/// The ladder, cheapest first.
///
/// # Where these numbers come from, and how much to trust them
///
/// They are the typical mean absolute errors quoted for main-group
/// thermochemistry, rounded hard to one significant figure because that is all
/// the confidence they deserve. They are the fallback only: for selection every
/// rung below the top uses its calibrated interval against the top from
/// `data/benchmarks/ladder-reactions.json`, and the top rung its own interval
/// against W4-11 (see [`effective_error`]); a figure here is consulted only for
/// a rung no vendored calibration covers.
///
/// The ordering matters more than the values. A contract that picks MP2/cc-pVTZ
/// over MP2/cc-pVDZ for a tighter target is right whether the figures are 3 and
/// 5 or 2 and 6; only the refusal threshold depends on the values themselves,
/// and that one is stated in the refusal.
pub const WAVEFUNCTION_LADDER: [Rung; 5] = [
    Rung {
        method: "RHF",
        functional: None,
        basis: "6-31G",
        // Hartree-Fock omits correlation entirely. Tens of kcal/mol on a
        // reaction energy is generous to it.
        expected_error: 0.048, // ~30 kcal/mol
        cost: 1,
        focal_point: None,
    },
    Rung {
        method: "RHF",
        functional: None,
        basis: "cc-pVDZ",
        expected_error: 0.040, // ~25 kcal/mol
        cost: 2,
        focal_point: None,
    },
    Rung {
        method: "MP2",
        functional: None,
        basis: "cc-pVDZ",
        expected_error: 0.008, // ~5 kcal/mol
        cost: 10,
        focal_point: None,
    },
    Rung {
        method: "MP2",
        functional: None,
        basis: "cc-pVTZ",
        expected_error: 0.0064, // ~4 kcal/mol
        cost: 40,
        focal_point: None,
    },
    Rung {
        method: "MP2",
        functional: None,
        basis: "cc-pV[DT]Z",
        // Extrapolated: the basis-set error is largely removed, leaving MP2's
        // intrinsic error, which is what stops the ladder here.
        expected_error: 0.0048, // ~3 kcal/mol
        cost: 55,
        focal_point: None,
    },
];

/// The coupled-cluster composite above the reference rung: `CCSD(T)` in
/// cc-pVDZ with the MP2 focal-point correction to the cc-pV\[TQ\]Z limit
/// (`method.focal_point`, [`crate::focal_point`]), frozen core, density
/// fitted.
///
/// It is the level the refusal of a tight target used to name as not built:
/// coupled cluster near the basis-set limit under a measured error model.
/// Its claim is its own held-out model against W4-11, keyed by the row of
/// the job's elements ([`rows`]), measured on the hydrogenation energies of the
/// closed-shell species at exactly the job [`Rung::apply_to`] writes, so the
/// additivity assumption, the frozen core and the fit are inside the
/// measured interval and not beside it. It is not measured against the
/// reference rung and the reference rung is not measured against it: the two
/// are separate measurements against one benchmark.
///
/// Closed-shell jobs only: no open-shell species was measured, so an
/// open-shell job has no model here and the rung is not eligible for it
/// ([`COMPOSITE_CLOSED_SHELL_ONLY`]).
pub const COMPOSITE: Rung = Rung {
    method: "CCSD(T)",
    functional: None,
    basis: "cc-pVDZ",
    // The literature figure for composites of this kind on main-group
    // reaction energies; the fallback only, as for every rung.
    expected_error: 0.0016, // ~1 kcal/mol
    cost: 400,
    focal_point: Some("cc-pV[TQ]Z"),
};

/// The frozen core the composite was measured with, as `method.frozen_core`.
pub const COMPOSITE_FROZEN_CORE: &str = "conventional";

/// Why the composite is not offered to an open-shell job.
pub const COMPOSITE_CLOSED_SHELL_ONLY: &str = "the coupled-cluster composite was measured on \
     closed-shell species only (W4-11's closed-shell hydrogenation energies), so it has no error \
     model for a job that is not known to be closed-shell and is not eligible for one";

/// Seconds per `o³v³` of the composite's coupled-cluster part — fitted
/// CCSD(T) in cc-pVDZ, `o` correlated occupied and `v` virtual orbitals —
/// the upper envelope over 75 molecules of 6 to 22 atoms taking five seconds
/// or more, measured 2026-11-27 at four threads (ratios `0.9e-8` to
/// `1.5e-8`). The product `o³v³` is an empirical fit over that range, not the
/// method's asymptotic scaling: the iterations are `o²v⁴` and the triples
/// `o³v⁴`.
pub const COMPOSITE_SECONDS_PER_O3V3: f64 = 1.5e-8;

/// Selectable measured levels. Ordinals only break ties; molecular timings
/// determine selection, and measured errors need not follow this ordering.
pub const LADDER: [Rung; 11] = [
    WAVEFUNCTION_LADDER[0],
    WAVEFUNCTION_LADDER[1],
    dft_rung("SVWN", 5),
    dft_rung("PBE", 6),
    dft_rung("BLYP", 7),
    dft_rung("PBE0", 8),
    dft_rung("B3LYP", 9),
    WAVEFUNCTION_LADDER[2],
    WAVEFUNCTION_LADDER[3],
    WAVEFUNCTION_LADDER[4],
    COMPOSITE,
];

const fn dft_rung(functional: &'static str, cost: u32) -> Rung {
    Rung {
        method: "RHF",
        functional: Some(functional),
        basis: "6-31G*",
        expected_error: f64::INFINITY,
        cost,
        focal_point: None,
    }
}

fn dataset(rung: &Rung) -> estimator::Dataset {
    if rung.functional.is_some() {
        estimator::Dataset::Dft
    } else {
        estimator::Dataset::Ladder
    }
}

fn calibration_for(rung: &Rung) -> &'static Calibration {
    if rung.functional.is_some() {
        &dft::CALIBRATION
    } else {
        &CALIBRATION
    }
}

impl Rung {
    /// Method/functional key used by calibration records and level descriptions.
    #[must_use]
    pub const fn model_method(self) -> &'static str {
        match self.functional {
            Some(functional) => functional,
            None => self.method,
        }
    }

    /// Apply the full chosen level; a wavefunction rung clears an earlier XC choice.
    ///
    /// The composite ([`COMPOSITE`]) is more than a method and a basis: it
    /// writes the focal-point correction, the frozen core and the fitted
    /// route it was measured with, because its error model is of that job
    /// and of no other. Every other rung clears a focal-point member, which
    /// only a coupled-cluster method reads.
    pub fn apply_to(self, spec: &mut qemicore_common::schema::job::JobSpec) {
        use qemicore_common::schema::job::{FocalPointSpec, FrozenCoreSpec};
        spec.method.method = self.method.into();
        spec.method.basis = self.basis.into();
        spec.method.functional = self.functional.unwrap_or("").into();
        spec.method.xc = None;
        spec.method.focal_point = self.focal_point.map(|basis| FocalPointSpec {
            basis: basis.into(),
        });
        if self.focal_point.is_some() {
            spec.method.frozen_core = Some(FrozenCoreSpec::Named(COMPOSITE_FROZEN_CORE.into()));
            spec.engine.fock = Some("df".into());
        }
    }

    /// The level as a sentence names it: `method/basis`, and for the
    /// composite the correction it carries.
    #[must_use]
    pub fn described(self) -> String {
        match self.focal_point {
            Some(basis) => format!(
                "{}/{} with the MP2 focal-point correction to {basis}",
                self.model_method(),
                self.basis
            ),
            None => format!("{}/{}", self.model_method(), self.basis),
        }
    }
}

/// The level of theory chosen for a target, with its rationale.
#[derive(Debug, Clone)]
pub struct Selection {
    /// The chosen rung.
    pub rung: Rung,
    /// `auto <- target 1 kcal/mol`, as [`PlanInfo::rationale`] documents.
    ///
    /// [`PlanInfo::rationale`]: qemicore_common::schema::result::PlanInfo::rationale
    pub rationale: String,
    /// The target that produced this, in Hartree.
    pub target: f64,
    /// The chosen rung's error relative to the reference rung.
    ///
    /// The benchmark statistic as measured, `Calibrated`: a rung's
    /// same-sample band against the reference rung, or, for the reference
    /// rung itself, which no better level of this build covers, its held-out
    /// class model against W4-11 ([`classes`]). A plan or result reports it
    /// through [`Selection::contract_term`], which demotes it to a heuristic
    /// with no job coverage. Reported on the plan block and deliberately
    /// **not** pushed into the budget — see
    /// [`ContractInfo`](qemicore_common::schema::result::ContractInfo).
    pub level: ErrorTerm,
    /// The reference rung's own error against the truth, when the chosen rung
    /// is not itself the reference: its held-out class model against W4-11,
    /// as measured and demoted like `level` before it is reported.
    pub reference: Option<ErrorTerm>,
    /// The compute ceiling the caller gave, in seconds, when one was given.
    pub budget_seconds: Option<f64>,
    /// The cost model's prediction for the chosen rung, in seconds; see
    /// [`predict_seconds`]. Infinite when the rung's basis cannot be built for
    /// this molecule, which the executor will refuse on its own.
    pub predicted_seconds: f64,
    /// Levels tried and abandoned before this one, cheapest first, when the
    /// executor escalated after a run's own terms pushed it past the target.
    pub escalated_from: Vec<String>,
    /// The bonded-distance screen of the request's input geometry against the
    /// W4-11 molecules ([`envelope`]), once the resolver has supplied the
    /// molecule. `None` for a selection made without one, whose W4-11 terms
    /// are then reported as not screened.
    pub geometry: Option<envelope::Assessment>,
    /// The spin class the reference rung's held-out model was taken for
    /// ([`SpinClass::of`]): the job's, decided from its specification before
    /// the level was chosen. `None` for a selection made with no job in hand,
    /// which carries the pooled model.
    pub class: Option<SpinClass>,
    /// The row class of the job's elements ([`rows::row_of`]), which keys
    /// the coupled-cluster composite's model; decided, like the spin class,
    /// from the specification before the level was chosen. `None` with no
    /// job in hand, for an element past argon and for an unreadable
    /// molecule.
    pub row: Option<Row>,
    /// Whether the level was named by the request (`task.level`) and not
    /// chosen: the contract then reports on it and never climbs from it.
    pub named: bool,
}

/// Seconds per `n⁴` of a dense two-electron build and SCF, on the reference
/// laptop: water/cc-pVQZ, 115 functions, ran in 0.58 s (re-measured
/// 2026-11-02 after the packed build and the integral-kernel work; it was
/// 3.9 s). A heavier molecule costs more per `n⁴`: CO₂/cc-pVTZ, 90
/// functions, ran in 0.33 s, 5.0e-9 per `n⁴`.
pub const SECONDS_PER_N4_DENSE: f64 = 3.3e-9;
/// Seconds per `n³` of a density-fitted build and SCF, on the same machine:
/// water/cc-pVQZ fitted in 0.84 s and CO₂/cc-pVTZ (90 functions) in 0.51 s.
pub const SECONDS_PER_N3_FITTED: f64 = 6.0e-7;
/// What MP2 adds on top of its reference, as a factor: the transformation is
/// `o·n⁴` and `o` is small for anything this ladder runs.
pub const MP2_FACTOR: f64 = 1.5;
/// The cost model in one line, for the report.
pub const COST_MODEL: &str = "single-point HF: 3.3e-9·n⁴ s dense or 6e-7·n³ s fitted, \
     ×1.5 for MP2, extrapolation rungs added. Native default-grid DFT/6-31G*: \
     3.3e-9·n⁴ plus functional-specific measured upper-envelope seconds per atom·n² \
     over 32 species. The coupled-cluster composite: 1.5e-8·o³v³ s for fitted \
     CCSD(T)/cc-pVDZ (o correlated occupied, v virtual orbitals; an upper envelope over 75 \
     molecules at four threads) plus fitted MP2 in cc-pVTZ and cc-pVQZ. Fixed \
     reference-machine heuristics, not future runtime bounds; \
     custom XC, grids, open-shell DFT and other DFT bases have no fitted timing";

/// The size of one basis on one molecule, as the cost model sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Size {
    /// Basis functions.
    pub functions: usize,
    /// Whether the Fock build would be density-fitted at this size.
    pub fitted: bool,
}

/// The cost model: seconds predicted for `rung` given the size of each basis
/// it runs, `None` from `size_of` meaning the basis cannot be built for this
/// molecule and the rung is out of reach (infinite).
///
/// See [`COST_MODEL`] for the constants and the claim. The model is chosen to
/// be a property of the problem: the same spec predicts the same seconds on
/// every machine, so a budget selects the same level everywhere and a run id
/// never depends on where it was made.
#[must_use]
pub fn predict_seconds(method: &str, basis: &str, size_of: &dyn Fn(&str) -> Option<Size>) -> f64 {
    // DFT needs atom/grid information this compatibility API does not receive.
    if !matches!(
        method.to_ascii_uppercase().as_str(),
        "HF" | "RHF" | "UHF" | "ROHF" | "MP2"
    ) {
        return f64::INFINITY;
    }
    let one = |basis: &str| -> f64 {
        let Some(size) = size_of(basis) else {
            return f64::INFINITY;
        };
        #[allow(clippy::cast_precision_loss, reason = "a basis-function count")]
        let n = size.functions as f64;
        let scf = if size.fitted {
            SECONDS_PER_N3_FITTED * n * n * n
        } else {
            SECONDS_PER_N4_DENSE * n * n * n * n
        };
        if method.eq_ignore_ascii_case("MP2") {
            scf * MP2_FACTOR
        } else {
            scf
        }
    };
    match extrapolation_rungs(basis) {
        Some((low, high)) => one(low) + one(high),
        None => one(basis),
    }
}

/// The two rungs of a `cc-pV[XY]Z` extrapolation basis, when `basis` is one.
#[must_use]
pub fn extrapolation_rungs(basis: &str) -> Option<(&'static str, &'static str)> {
    match basis {
        "cc-pV[DT]Z" => Some(("cc-pVDZ", "cc-pVTZ")),
        "cc-pV[TQ]Z" => Some(("cc-pVTZ", "cc-pVQZ")),
        _ => None,
    }
}

/// Parse a compute budget such as `"60 s"`, `"10 min"` or `"2 h"` to seconds.
///
/// # Errors
/// [`QError::InvalidInput`] for anything but a positive number and a unit.
pub fn parse_budget(text: &str) -> Result<f64> {
    let trimmed = text.trim();
    let split = trimmed
        .char_indices()
        .find(|&(at, c)| c.is_ascii_alphabetic() && !is_exponent(trimmed, at))
        .map_or(trimmed.len(), |(at, _)| at);
    let (number, unit) = trimmed.split_at(split);
    let seconds_per_unit = match unit.trim().to_ascii_lowercase().as_str() {
        "s" | "sec" | "second" | "seconds" => Some(1.0),
        "min" | "minute" | "minutes" => Some(60.0),
        "h" | "hr" | "hour" | "hours" => Some(3600.0),
        _ => None,
    };
    match (number.trim().parse::<f64>(), seconds_per_unit) {
        (Ok(value), Some(scale)) if value.is_finite() && value > 0.0 => Ok(value * scale),
        _ => Err(QError::InvalidInput {
            field: "task.budget".into(),
            message: format!(
                "cannot read the budget {text:?}. Write a positive number and a unit, \
                 one of s, min or h — for example \"60 s\" or \"10 min\""
            ),
        }),
    }
}

fn ladder_term(rung: &Rung) -> Result<ErrorTerm> {
    estimator::term(
        &qemicore_common::ctx::Ctx::new(),
        dataset(rung),
        rung.model_method(),
        rung.basis,
        None,
    )?
    .ok_or_else(|| QError::Internal {
        location: "contract".into(),
        message: "selected empirical model is unavailable".into(),
    })
}

/// Choose the cheapest level expected to meet `target_hartree`.
///
/// # Errors
/// Returns [`QError::TargetUnreachable`] when no rung claims to meet the target.
/// The refusal names the best available level and what would close the gap,
/// because "not reachable" without either is a dead end rather than an answer.
///
/// # Panics
/// If [`LADDER`] is empty, which is a compile-time constant and therefore a bug
/// in this file rather than anything a caller can cause.
pub fn select(target_hartree: f64) -> Result<Selection> {
    select_within(target_hartree, None, &|_| 0.0)
}

/// Choose the cheapest level expected to meet `target_hartree` within
/// `budget_seconds` of predicted wall time, `predict` being the cost model
/// applied to this molecule ([`predict_seconds`]).
///
/// A rung the budget excludes is skipped even though it meets the target; when
/// that leaves nothing, the refusal names the cheapest rung that would meet
/// the target and its prediction, and the most accurate rung the budget does
/// admit and its error, so the caller knows which number to move.
///
/// # Errors
/// [`QError::TargetUnreachable`] when no implemented level meets the target, or
/// none does within the budget.
pub fn select_within(
    target_hartree: f64,
    budget_seconds: Option<f64>,
    predict: &dyn Fn(&Rung) -> f64,
) -> Result<Selection> {
    select_for(None, target_hartree, budget_seconds, predict)
}

/// [`select_within`] for a job of spin class `class` ([`SpinClass::of`]):
/// every rung's error is composed with the reference rung's held-out model
/// for that class. The class is the caller's to decide from the job
/// specification before anything runs; `None` is no job in hand, and takes
/// the pooled model.
///
/// # Errors
/// As [`select_within`]; and when the vendored class models do not replay,
/// or neither the class nor the pooled population supports the coverage,
/// that refusal, because no figure exists to select on.
pub fn select_for(
    class: Option<SpinClass>,
    target_hartree: f64,
    budget_seconds: Option<f64>,
    predict: &dyn Fn(&Rung) -> f64,
) -> Result<Selection> {
    select_in(class.into(), target_hartree, budget_seconds, predict)
}

/// [`select_for`] for a job's whole class ([`JobClass`]): the composite's
/// error is its row class's model.
///
/// # Errors
/// As [`select_for`].
pub fn select_in(
    class: JobClass,
    target_hartree: f64,
    budget_seconds: Option<f64>,
    predict: &dyn Fn(&Rung) -> f64,
) -> Result<Selection> {
    // No model, no selection: the refusal is the model's own, not a target
    // that happens to be unreachable at an infinite error.
    classes::reference(class.spin)?;
    let effective_error = |rung: &Rung| effective_error_in(rung, class);
    let within = |rung: &Rung| {
        let seconds = predict(rung);
        seconds.is_finite() && seconds >= 0.0 && budget_seconds.is_none_or(|b| seconds <= b)
    };
    // Molecular predictions choose cost; the fixed ordinal breaks ties (and
    // defines the context-free select() ordering). Accuracy need not be monotone.
    let best = LADDER
        .iter()
        .min_by_key(|rung| rung.cost)
        .copied()
        .unwrap_or(LADDER[0]);
    debug_assert!(
        LADDER.windows(2).all(|w| w[0].cost <= w[1].cost),
        "the ladder must be ordered by cost"
    );

    let chosen = LADDER
        .iter()
        .filter(|rung| effective_error(rung) <= target_hartree && within(rung))
        .min_by(|a, b| predict(a).total_cmp(&predict(b)).then(a.cost.cmp(&b.cost)));

    let Some(rung) = chosen.copied() else {
        if !LADDER
            .iter()
            .any(|rung| predict(rung).is_finite() && predict(rung) >= 0.0)
        {
            return Err(QError::TargetUnreachable {
                target: format!("{target_hartree} Ha"),
                achieved: "no eligible level has a usable timing model for this molecule and its controls. Pin a supported method/functional and basis without task.target or task.budget".into(),
            });
        }
        if let Some(refusal) = over_budget(class, target_hartree, budget_seconds, predict) {
            return Err(refusal);
        }
        let tightest = LADDER
            .iter()
            .filter(|rung| predict(rung).is_finite() && predict(rung) >= 0.0)
            .min_by(|a, b| effective_error(a).total_cmp(&effective_error(b)))
            .copied()
            .unwrap_or(best);
        return Err(QError::TargetUnreachable {
            target: format!(
                "{:.3} kcal/mol",
                Energy::hartree(target_hartree).as_kcal_per_mol()
            ),
            achieved: format!(
                "{} is the most accurate eligible level and is expected to \
                 reach only about {:.1} kcal/mol on a relative energy ({}). {} Pin a method \
                 explicitly to run anyway",
                tightest.described(),
                Energy::hartree(effective_error(&tightest)).as_kcal_per_mol(),
                claim_basis(&tightest, class),
                beyond(&tightest),
            ),
        });
    };

    selection_in(class, rung, target_hartree, budget_seconds, predict)
}

/// What would close the gap when the tightest eligible level misses the
/// target: said of the composite when it is that level, and of what kept the
/// composite out when it is not.
fn beyond(tightest: &Rung) -> &'static str {
    if is_composite(tightest) {
        "No level of this build claims less: the composite's interval is what was measured \
         against W4-11 on the closed-shell hydrogenation energies of this job's row class \
         (first-row molecules, or molecules with a second-row element, whose width \
         hypervalent species in a basis without tight d functions set), and a narrower \
         claim needs a measured model for a narrower class of molecules or reactions, which \
         is not built."
    } else {
        "The coupled-cluster composite (CCSD(T)/cc-pVDZ with the MP2 focal-point correction \
         to cc-pV[TQ]Z) claims less and is not eligible for this job: it runs on closed-shell \
         molecules, density-fitted with the conventional frozen core, within the \
         coupled-cluster size ceiling and, when a budget is set, within it. No basis set \
         removes MP2's own error."
    }
}

/// Where a rung with a model of its own stands, for the rationale.
fn standing(rung: &Rung) -> &'static str {
    if is_composite(rung) {
        "it is the top of the ladder, measured against the benchmark itself and not against \
         another level of this build"
    } else {
        "it is the top of the second-order ladder, so this is its own error against the \
         benchmark and not a band against a better level"
    }
}

/// [`selection_in`] with no job in hand.
#[cfg(test)]
fn selection_for(
    rung: Rung,
    target_hartree: f64,
    budget_seconds: Option<f64>,
    predict: &dyn Fn(&Rung) -> f64,
) -> Result<Selection> {
    selection_in(
        JobClass::default(),
        rung,
        target_hartree,
        budget_seconds,
        predict,
    )
}

/// The selection of one exact rung for a job of spin class `class`: its
/// terms, and the rationale that says how each figure is known.
fn selection_in(
    class: JobClass,
    rung: Rung,
    target_hartree: f64,
    budget_seconds: Option<f64>,
    predict: &dyn Fn(&Rung) -> f64,
) -> Result<Selection> {
    let target_kcal = Energy::hartree(target_hartree).as_kcal_per_mol();
    let reference = reference_rung();
    let reference_term = own_term(reference, class)?;
    let reference_basis = own_basis(reference, class);
    let (rationale, level, reference) =
        match calibration_for(&rung).model(rung.model_method(), rung.basis) {
            Some(model) => {
                let (minus, plus) = model.interval().deviations();
                let composed = Energy::hartree(effective_error_in(&rung, class)).as_kcal_per_mol();
                (
                    format!(
                        "auto <- target {target_kcal:.2} kcal/mol; {}/{} is the cheapest level \
                     expected to meet it: calibrated -{:.1}/+{:.1} kcal/mol at {:.0}% \
                     against {} on {} reactions (same-sample, not held out), plus that \
                     reference's own ~{:.0} kcal/mol ({reference_basis}), for \
                     ~{composed:.0} in all on a relative energy",
                        rung.model_method(),
                        rung.basis,
                        Energy::hartree(minus).as_kcal_per_mol(),
                        Energy::hartree(plus).as_kcal_per_mol(),
                        100.0 * model.coverage,
                        model.reference,
                        model.residuals.len(),
                        Energy::hartree(reference_error_for(class)).as_kcal_per_mol(),
                    ),
                    ladder_term(&rung)?,
                    Some(reference_term),
                )
            }
            None => (
                format!(
                    "auto <- target {target_kcal:.2} kcal/mol; {} is the cheapest level \
                 expected to meet it: ~{:.*} kcal/mol on a relative energy, {}; {}",
                    rung.described(),
                    usize::from(is_composite(&rung)),
                    Energy::hartree(own_error(&rung, class)).as_kcal_per_mol(),
                    own_basis(&rung, class),
                    standing(&rung),
                ),
                own_term(&rung, class)?,
                None,
            ),
        };
    let predicted_seconds = predict(&rung);
    let rationale = match budget_seconds {
        Some(budget) => format!(
            "{rationale}; predicted ~{predicted_seconds:.1} s of the {budget:.0} s budget \
             (reference-machine heuristic cost model, not a runtime bound)"
        ),
        None => rationale,
    };
    Ok(Selection {
        rung,
        rationale,
        target: target_hartree,
        level,
        reference,
        budget_seconds,
        predicted_seconds,
        escalated_from: Vec::new(),
        geometry: None,
        class: class.spin,
        row: class.row,
        named: false,
    })
}

/// The selection of one exact rung for a job of spin class `class`, as
/// [`select_for`] would report it had it chosen that rung: the level a
/// learned rung corrects towards is reported this way when the rung is
/// chosen ([`learned`]).
///
/// # Errors
/// When the reference rung's class model does not replay.
pub(crate) fn selection_of(
    class: Option<SpinClass>,
    rung: Rung,
    target_hartree: f64,
    budget_seconds: Option<f64>,
    predict: &dyn Fn(&Rung) -> f64,
) -> Result<Selection> {
    selection_in(class.into(), rung, target_hartree, budget_seconds, predict)
}

/// The refusal when some rung meets the target but none does within the
/// budget: it names the cheapest rung that would and its prediction, the most
/// accurate rung the budget admits and its error, and which number to move.
fn over_budget(
    class: JobClass,
    target_hartree: f64,
    budget_seconds: Option<f64>,
    predict: &dyn Fn(&Rung) -> f64,
) -> Option<QError> {
    let effective_error = |rung: &Rung| effective_error_in(rung, class);
    let budget = budget_seconds?;
    let meets = LADDER
        .iter()
        .filter(|rung| {
            effective_error(rung) <= target_hartree
                && predict(rung).is_finite()
                && predict(rung) >= 0.0
        })
        .min_by(|a, b| predict(a).total_cmp(&predict(b)).then(a.cost.cmp(&b.cost)))?;
    let admitted = LADDER
        .iter()
        .filter(|rung| predict(rung).is_finite() && predict(rung) >= 0.0 && predict(rung) <= budget)
        .min_by(|a, b| effective_error(a).total_cmp(&effective_error(b)));
    let target_kcal = Energy::hartree(target_hartree).as_kcal_per_mol();
    let alternative = admitted.map_or_else(
        || "no level at all is predicted to finish within it".to_owned(),
        |rung| {
            format!(
                "within it the most accurate level is {}/{} at about {:.0} kcal/mol",
                rung.model_method(),
                rung.basis,
                Energy::hartree(effective_error(rung)).as_kcal_per_mol()
            )
        },
    );
    Some(QError::TargetUnreachable {
        target: format!("{target_kcal:.3} kcal/mol within {budget:.0} s"),
        achieved: format!(
            "{}/{} is the cheapest level expected to meet {target_kcal:.1} kcal/mol and \
             is predicted to take about {:.0} s, over the {budget:.0} s budget; \
             {alternative}. Raise the budget to about {:.0} s, loosen the target, or \
             pin a method explicitly to run anyway ({COST_MODEL})",
            meets.model_method(),
            meets.basis,
            predict(meets),
            (predict(meets) * 1.1).ceil()
        ),
    })
}

/// The next rung up when a run at `from.rung` missed its target after all:
/// its own error terms, known only once it ran, came to `own_hartree` on top
/// of the calibrated claim. `None` when no rung above meets the target within
/// the budget, in which case the caller reports the miss rather than climbing.
#[must_use]
pub fn escalate(
    from: &Selection,
    own_hartree: f64,
    run_id: &str,
    predict: &dyn Fn(&Rung) -> f64,
) -> Option<Selection> {
    // The class is the request's, like the geometry: it carries over.
    let effective_error = |rung: &Rung| effective_error_in(rung, from.job_class());
    let above = LADDER
        .iter()
        .filter(|rung| effective_error(rung) < effective_error(&from.rung))
        .filter(|rung| effective_error(rung) + own_hartree <= from.target)
        .filter(|rung| {
            predict(rung).is_finite()
                && predict(rung) >= 0.0
                && from.budget_seconds.is_none_or(|b| predict(rung) <= b)
        })
        .min_by(|a, b| predict(a).total_cmp(&predict(b)).then(a.cost.cmp(&b.cost)))?;
    // Select this exact improving level. Re-running general selection at its
    // error threshold can pick an earlier rung and loop when costs cross.
    let mut next = selection_in(
        from.job_class(),
        *above,
        from.target,
        from.budget_seconds,
        predict,
    )
    .ok()?;
    next.target = from.target;
    let kcal = |h: f64| Energy::hartree(h).as_kcal_per_mol();
    next.rationale = format!(
        "escalated from {}/{} (run {run_id}): its own terms, {:.2} kcal/mol known only \
         once it ran, on top of its calibrated {:.1} exceeded the target {:.2}; {}",
        from.rung.model_method(),
        from.rung.basis,
        kcal(own_hartree),
        kcal(effective_error(&from.rung)),
        kcal(from.target),
        next.rationale
    );
    // The geometry is the request's, not the level's: the screen carries over.
    next.geometry.clone_from(&from.geometry);
    next.escalated_from.clone_from(&from.escalated_from);
    next.escalated_from
        .push(Calibration::key(from.rung.model_method(), from.rung.basis));
    Some(next)
}

impl Selection {
    /// The reference level this selection's `level` term is relative to.
    #[must_use]
    pub fn level_reference(&self) -> String {
        Calibration::key(reference_rung().method, reference_rung().basis)
    }

    /// Screen the request's input geometry against the W4-11 molecules, the
    /// population behind the reference rung every level is composed with.
    /// Done before any SCF, from the geometry alone; `None` when the request's
    /// molecule could not be built, which is recorded as not screened.
    ///
    /// The input geometry is the only one a contract screens. A job that
    /// moves the atoms reports its energy at another structure, which this
    /// does not see and the recorded reason says it does not
    /// ([`envelope::INPUT_ONLY`]).
    #[must_use]
    pub fn screened(mut self, mol: Option<&qemicore_mol::Molecule>) -> Self {
        self.geometry = Some(envelope::assess_input(envelope::W4_11, mol));
        self
    }

    /// One of this selection's terms as a plan or result reports it: the
    /// benchmark statistic transferred as an explicit heuristic, with the
    /// spin class its held-out model was taken for and the geometry screen
    /// recorded on it. A W4-11 term outside the envelope is `out_of_domain`;
    /// inside it stays `unverified`. Neither record raises a status.
    #[must_use]
    pub fn contract_term(&self, term: ErrorTerm) -> ErrorTerm {
        let mut term = unverified_contract_term(term);
        classes::record(self.class, &mut term);
        rows::record(self.job_class(), &mut term);
        envelope::record(self.geometry.as_ref(), &mut term);
        term
    }

    /// This selection's calibrated claim before a run's own terms are known:
    /// [`effective_error_for`] its rung and spin class.
    #[must_use]
    pub fn calibrated_error(&self) -> f64 {
        effective_error_in(&self.rung, self.job_class())
    }

    /// The job's whole class: the spin and row classes this selection's
    /// models were taken for.
    #[must_use]
    pub const fn job_class(&self) -> JobClass {
        JobClass {
            spin: self.class,
            row: self.row,
        }
    }

    /// The applicability clause of the plan rationale: what is known about
    /// this request against the benchmark, which is never that it is covered.
    #[must_use]
    pub fn applicability(&self) -> &'static str {
        let geometry = matches!(
            self.geometry.as_ref().map(|geometry| geometry.verdict),
            Some(envelope::Verdict::Outside)
        );
        // An open-shell job on a rung whose band was measured on closed-shell
        // reactions only ([`classes`]).
        let band =
            self.class == Some(SpinClass::OpenShell) && classes::on_closed_shells_only(&self.level);
        match (geometry, band) {
            (true, false) => {
                "out of domain (the input geometry has a bonded distance outside the W4-11 \
                 molecules' range)"
            }
            (false, true) => {
                "out of domain (the job is open-shell and the level's band against the \
                 reference was measured on closed-shell reactions only)"
            }
            (true, true) => {
                "out of domain (the input geometry has a bonded distance outside the W4-11 \
                 molecules' range, and the job is open-shell where the level's band against \
                 the reference was measured on closed-shell reactions only)"
            }
            (false, false) => "unverified",
        }
    }
}

/// A rung's literature figure as a term, for the rungs nothing measures.
fn heuristic_term(rung: &Rung) -> ErrorTerm {
    ErrorTerm {
        source: Some(format!(
            "ladder estimate for {}/{}: literature-typical main-group thermochemistry \
             error, order of magnitude only. NOT calibrated: this is the top of the \
             ladder, and nothing in this build — no coupled cluster, no vendored \
             experimental reference — can measure its distance from the truth. \
             Applies to relative energies; an absolute total energy from this level \
             is wrong by far more",
            rung.model_method(),
            rung.basis
        )),
        ..ErrorTerm::symmetric(
            TermKind::Method,
            rung.expected_error,
            ConfidenceBasis::Heuristic,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets_parse_in_the_units_chemists_use() {
        let kcal = parse_target("1 kcal/mol").expect("kcal");
        assert!((kcal - 0.001_593_6).abs() < 1e-6, "{kcal}");
        assert!((parse_target("2 mHa").expect("mHa") - 0.002).abs() < 1e-15);
        assert!((parse_target("0.5 Ha").expect("Ha") - 0.5).abs() < 1e-15);
        // Whitespace and case are a user's business, not the parser's.
        assert!((parse_target("1KCAL/MOL").expect("case") - kcal).abs() < 1e-15);
        assert!((parse_target("  1  kcal/mol  ").expect("space") - kcal).abs() < 1e-15);

        // kJ/mol is smaller than kcal/mol, so the same number is a tighter target.
        assert!(parse_target("1 kJ/mol").expect("kJ") < kcal);
        // An eV is much looser than a kcal/mol.
        assert!(parse_target("1 eV").expect("eV") > kcal);

        // An exponent belongs to the number; the `e` of eV is still the unit.
        assert!((parse_target("1e-3 Ha").expect("exponent") - 0.001).abs() < 1e-15);
        assert!((parse_target("2E0mHa").expect("exponent") - 0.002).abs() < 1e-15);
        let ev = parse_target("1 eV").expect("eV");
        assert!((parse_target("1eV").expect("eV") - ev).abs() < 1e-15);
        assert!((parse_budget("1e3 s").expect("exponent") - 1000.0).abs() < 1e-9);
        assert!(parse_budget("1e3").is_err());
    }

    /// A malformed target names the units that work.
    ///
    /// A target is a short string a user typed, so the refusal is the only
    /// documentation they will read — one that says "invalid" and stops has
    /// taught them nothing.
    #[test]
    fn a_bad_target_says_what_would_have_worked() {
        for bad in [
            "",
            "1",
            "kcal/mol",
            "-1 kcal/mol",
            "0 kcal/mol",
            "1 furlong",
        ] {
            let error = parse_target(bad).expect_err(bad);
            assert_eq!(error.code(), "INVALID_INPUT");
            assert!(
                error.to_string().contains("kcal/mol"),
                "the refusal for {bad:?} must name a unit that works: {error}"
            );
        }
    }

    /// A loose target gets the cheap rung; a tighter one climbs; and a target
    /// that only the top rung meets gets the top rung.
    ///
    /// The boundaries are **derived from the calibration**, not typed in. The
    /// first version of this test asserted that 6 kcal/mol lands on MP2/cc-pVDZ,
    /// which was a statement about a table entry; once the entries are measured
    /// they move, and a test pinned to them would fail on every recalibration
    /// while testing nothing about the selection rule.
    #[test]
    fn a_tighter_target_climbs_the_ladder() {
        let cheapest = LADDER.iter().min_by_key(|r| r.cost).expect("ladder");
        let loose = select(effective_error(cheapest) + 1e-9).expect("select");
        assert_eq!(
            loose.rung.cost, cheapest.cost,
            "a loose target takes the cheap rung"
        );

        let top = reference_rung();
        let just_above_top = effective_error(top) + 1e-9;
        let tight = select(just_above_top).expect("select");
        assert_eq!(
            tight.rung.basis, top.basis,
            "a target only the top rung meets must select the top rung"
        );

        // Monotone: as the target tightens, the cost of the chosen rung never
        // falls. Walked at every rung's own threshold so the whole ladder is
        // exercised, whatever the measured widths turn out to be.
        let mut thresholds: Vec<f64> = LADDER.iter().map(|r| effective_error(r) + 1e-9).collect();
        thresholds.sort_by(|a, b| b.total_cmp(a));
        let mut previous_cost = 0;
        for target in thresholds {
            let cost = select(target).expect("select").rung.cost;
            assert!(
                cost >= previous_cost,
                "tightening to {target:e} picked a cheaper rung"
            );
            previous_cost = cost;
        }
    }

    /// No rung can claim to beat the reference it was calibrated against.
    ///
    /// The composition invariant, and the one that keeps a cheap rung from
    /// claiming chemical accuracy because it happens to agree with MP2: a
    /// calibrated width is relative to the top rung, so the error against the
    /// truth is that width PLUS the top rung's own error, its held-out model
    /// against W4-11 (the pooled one here, with no job in hand).
    #[test]
    fn no_rung_claims_to_beat_the_reference() {
        let floor = effective_error(reference_rung());
        for rung in &LADDER {
            assert!(
                effective_error(rung) >= floor - 1e-15,
                "{}/{} claims {:e}, below the reference's own {floor:e}",
                rung.model_method(),
                rung.basis,
                effective_error(rung)
            );
        }
    }

    /// The vendored calibration belongs to this build.
    ///
    /// A calibration from another version is the drift the run id exists to
    /// prevent, with no other symptom: the numbers would be plausible and the
    /// engine that produced them would not be this one.
    /// The W4-11 vendoring is this build's, and it is what the top rung claims.
    #[test]
    fn the_vendored_w4_calibration_matches_this_build() {
        let top = reference_rung();
        for (calibration, quantity, at_least) in [
            (&*W4, "total atomization energy", 140),
            (&*W4_HYDROGENATION, "hydrogenation energy", 100),
        ] {
            assert_eq!(
                calibration.engine,
                env!("CARGO_PKG_VERSION"),
                "re-run `cargo run --release -p calibrate -- --set w4-11` for this build"
            );
            assert_eq!(calibration.reference, "W4-11");
            let model = calibration
                .model(top.method, top.basis)
                .expect("the reference rung is calibrated against W4-11");
            assert_eq!(model.quantity, quantity);
            assert_eq!(model.coverage.to_bits(), 0.9_f64.to_bits());
            assert_eq!(model.residuals.len(), calibration.reactions.len());
            assert!(
                model.residuals.len() >= at_least,
                "{quantity}: only {} reactions were run",
                model.residuals.len()
            );
            let (minus, plus) = model.interval().deviations();
            assert!(
                minus.max(plus) < Energy::kcal_per_mol(40.0).as_hartree(),
                "MP2 at the extrapolated limit should be within 40 kcal/mol on a {quantity}"
            );
        }
        let hydrogenation = W4_HYDROGENATION
            .model(top.method, top.basis)
            .expect("hydrogenation model");
        let (minus, plus) = hydrogenation.interval().deviations();
        // With no job in hand the top rung's error is the pooled held-out
        // model of those residuals: not the heuristic, and no longer the
        // same-sample band the file itself records.
        let pooled = classes::reference(None).expect("the pooled held-out model");
        assert_eq!(effective_error(top).to_bits(), pooled.width().to_bits());
        assert_ne!(effective_error(top).to_bits(), top.expected_error.to_bits());
        assert_ne!(effective_error(top).to_bits(), minus.max(plus).to_bits());
        let term = select(effective_error(top) + 1e-9)
            .expect("the top rung meets its own error")
            .level;
        assert_eq!(term.basis, ConfidenceBasis::Calibrated);
        assert_eq!(term.coverage.map(f64::to_bits), Some(0.9_f64.to_bits()));
        assert!(
            term.source
                .as_deref()
                .is_some_and(|source| source.contains("hydrogenation energy")),
            "{:?}",
            term.source
        );
    }

    #[test]
    fn the_vendored_calibration_matches_this_build() {
        let calibration = calibration();
        assert_eq!(
            calibration.engine,
            env!("CARGO_PKG_VERSION"),
            "re-run tools/calibrate after a version bump"
        );
        let top = reference_rung();
        assert_eq!(
            calibration.reference,
            Calibration::key(top.method, top.basis)
        );
        for rung in WAVEFUNCTION_LADDER
            .iter()
            .take(WAVEFUNCTION_LADDER.len() - 1)
        {
            let model = calibration
                .model(rung.model_method(), rung.basis)
                .unwrap_or_else(|| panic!("{}/{} has no model", rung.model_method(), rung.basis));
            assert_eq!(model.residuals.len(), calibration.reactions.len());
            assert!(
                (model.coverage - 0.90).abs() < 1e-12,
                "the recorded coverage is 90%"
            );
        }
        assert!(
            calibration.model(top.method, top.basis).is_none(),
            "the top rung must not carry a model: nothing measures it"
        );
    }

    /// **Chemical accuracy is refused, and the refusal names what closes it.**
    ///
    /// The most important behaviour here. 1 kcal/mol is what everyone asks for
    /// and no level claims it: MP2 at the basis-set limit has an intrinsic
    /// error of several kcal/mol, and the coupled-cluster composite's
    /// measured interval is a few. Returning a level and letting the user
    /// believe the target was met would be the single most damaging thing
    /// this module could do, because the number would look right. With no
    /// job in hand the composite has no model at all, and the refusal says
    /// who it is for.
    #[test]
    fn chemical_accuracy_is_refused_by_name() {
        let error = select(parse_target("1 kcal/mol").expect("t")).expect_err("must refuse");
        assert_eq!(error.code(), "TARGET_UNREACHABLE");
        let message = error.to_string();
        assert!(message.contains("CCSD(T)"), "{message}");
        assert!(
            message.contains("is not eligible for this job"),
            "{message}"
        );
        assert!(
            message.contains("Pin a method explicitly"),
            "the refusal must offer a way through: {message}"
        );
    }

    /// The ladder is ordered by cost, which is what makes "cheapest" meaningful.
    #[test]
    fn the_ladder_is_ordered_by_cost() {
        for pair in LADDER.windows(2) {
            assert!(
                pair[0].cost <= pair[1].cost,
                "{}/{} costs more than {}/{} but comes first",
                pair[0].method,
                pair[0].basis,
                pair[1].method,
                pair[1].basis
            );
            // Real measured DFT errors are not monotone in this tie-break order.
        }
    }

    /// **A calibrated rung's term is calibrated, and says what against.**
    ///
    /// The distinction between "expects about this much error" and "has measured
    /// this much error" is the whole point of `ConfidenceBasis`. And the source
    /// must name the reference, because a reader who took "calibrated" to mean
    /// "against experiment" would trust the interval more than it deserves.
    #[test]
    fn a_calibrated_rung_reports_its_measured_interval() {
        let cheapest = LADDER.iter().min_by_key(|r| r.cost).expect("ladder");
        let selection = select(effective_error(cheapest) + 1e-9).expect("select");
        assert_eq!(selection.level.basis, ConfidenceBasis::Calibrated);
        assert_eq!(selection.level.kind, TermKind::Method);
        assert_eq!(selection.level.coverage, Some(0.90));
        let source = selection.level.source.as_deref().expect("a source");
        assert!(source.contains("not experiment"), "{source}");
        assert!(source.contains(&selection.level_reference()), "{source}");

        let reference = selection
            .reference
            .as_ref()
            .expect("the reference's own term");
        assert_eq!(reference.basis, ConfidenceBasis::Calibrated);
        assert_eq!(reference.coverage, Some(0.90));
        assert!(
            selection.rationale.contains("calibrated"),
            "{}",
            selection.rationale
        );
        assert!(
            selection.rationale.contains(
                "held-out pooled model -8.0/+16.1 kcal/mol at nominal 90% against W4-11 on 126 \
                 hydrogenation energies of every multiplicity"
            ),
            "{}",
            selection.rationale
        );
        assert!(
            selection
                .rationale
                .contains("on 21 reactions (same-sample, not held out)"),
            "{}",
            selection.rationale
        );
        assert!(
            selection
                .rationale
                .contains("no job was in hand, so no spin class was decided"),
            "{}",
            selection.rationale
        );
        assert!(
            selection
                .rationale
                .contains("on its 140 atomization energies"),
            "{}",
            selection.rationale
        );
        assert!(
            !selection.rationale.contains("uncalibrated"),
            "{}",
            selection.rationale
        );
    }

    /// **The top rung reports its own measured error, and says what it is.**
    ///
    /// The first version of this test had the top rung admit it was
    /// uncalibrated, because it was the top of the ladder and nothing in the
    /// build could measure it. W4-11 measures it now: the level term is the
    /// calibrated interval, there is no separate reference term because the
    /// rung is its own reference, and the rationale says the number is an
    /// atomization-energy figure at the top of the ladder.
    #[test]
    fn the_top_rung_reports_its_w4_calibration() {
        let top = reference_rung();
        let selection = select(effective_error(top) + 1e-9).expect("select");
        assert_eq!(selection.rung.basis, top.basis);
        assert_eq!(selection.level.basis, ConfidenceBasis::Calibrated);
        assert_eq!(selection.level.coverage, Some(0.90));
        assert!(
            selection.reference.is_none(),
            "the top rung is its own reference"
        );
        let source = selection.level.source.as_deref().expect("a source");
        assert!(source.contains("W4-11"), "{source}");
        assert!(source.contains("not experiment"), "{source}");
        assert!(
            selection
                .rationale
                .contains("top of the second-order ladder"),
            "{}",
            selection.rationale
        );
        assert!(
            selection.rationale.contains("against W4-11"),
            "{}",
            selection.rationale
        );
        assert!(
            !selection.rationale.contains("uncalibrated"),
            "{}",
            selection.rationale
        );
    }

    /// The rationale names the target, in the shape `PlanInfo` documents.
    ///
    /// The target is quoted as written and the level named is the one chosen —
    /// checked against the selection itself rather than against a rung, so the
    /// test survives a recalibration. The first version asked for 6 kcal/mol and
    /// expected cc-pVDZ, which asserted the old heuristic table's rounding (its
    /// 0.008 Ha was 5.02 kcal/mol); the measured calibration moved that boundary
    /// — cc-pVDZ misses the extrapolated limit by up to 14 kcal/mol on reaction
    /// energies — and a test pinned to a boundary would have to move with every
    /// calibration, which is a test of the data, not of the rationale.
    #[test]
    fn the_rationale_records_the_target_that_produced_it() {
        let cheapest = LADDER.iter().min_by_key(|r| r.cost).expect("ladder");
        let kcal = Energy::hartree(effective_error(cheapest))
            .as_kcal_per_mol()
            .ceil()
            + 1.0;
        let selection =
            select(parse_target(&format!("{kcal} kcal/mol")).expect("t")).expect("select");
        assert!(
            selection.rationale.starts_with("auto <- target"),
            "{}",
            selection.rationale
        );
        assert!(
            selection.rationale.contains(&format!("{kcal:.2} kcal/mol")),
            "{}",
            selection.rationale
        );
        let level = format!("{}/{}", selection.rung.model_method(), selection.rung.basis);
        assert!(
            selection.rationale.contains(&level),
            "the rationale must name the level it chose ({level}): {}",
            selection.rationale
        );
    }
}
