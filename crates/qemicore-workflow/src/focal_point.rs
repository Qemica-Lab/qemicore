//! The MP2 focal-point composite: `method.focal_point` on a canonical
//! `CCSD` or `CCSD(T)` job.
//!
//! ```text
//! E ≈ E_HF(large) + E_MP2corr(large or CBS)
//!       + [E_CCcorr(small) − E_MP2corr(small)]
//! ```
//!
//! The job itself is the coupled-cluster calculation in `method.basis`, the
//! small basis set, and runs as it would without the member. A second
//! calculation — MP2 in the basis set or correlation-consistent ladder named
//! by `method.focal_point.basis`, an ordinary MP2 job of this engine — then
//! supplies the Hartree–Fock energy and the second-order correlation energy,
//! and the result's energy becomes the composite. With a ladder the MP2
//! correlation energy is the `X⁻³` two-point extrapolation and the
//! Hartree–Fock energy the largest rung's, exactly as an MP2 ladder job
//! reports them, because that job is what runs.
//!
//! # What it is, and what it is not
//!
//! The additivity assumption is the one of focal-point analysis (East and
//! Allen 1993; Császár, Allen and Schaefer 1998) and of the composite
//! thermochemistry schemes built on it: the difference between a high-level
//! and a low-level correlation energy converges with the basis set faster
//! than either does, so it may be taken from a smaller basis. It is an
//! assumption about the molecule, not a theorem, and nothing in this job
//! measures how well it holds: the basis-set incompleteness of the
//! coupled-cluster-minus-MP2 increment is **not estimated**, and the budget
//! says so by name ([`NOT_ESTIMATED`]) instead of carrying a number for it.
//! A budget with a named omission has no total. The composite is labelled a
//! heuristic in the result's `coupled_cluster.focal_point` block
//! ([`STATEMENT`]).
//!
//! Every piece is itemised there, with the run id of the MP2 calculation and
//! the energy the coupled-cluster job would have reported alone, so the
//! composite can be recomputed from its parts: it *is* their sum, formed
//! here from the two results and from nothing else.
//!
//! # The one setting that is measured
//!
//! The accuracy contract's top rung for closed-shell jobs is this job at one
//! fixed setting — `CCSD(T)/cc-pVDZ`, `cc-pV[TQ]Z`, conventional frozen
//! core, fitted ([`crate::contract::COMPOSITE`]) — and that setting's error
//! against W4-11 is measured on closed-shell hydrogenation energies. The
//! measurement is of that setting on that population and is carried by the
//! contract's term on a `task.target` job. It is not a statement about the
//! composite in other bases or on other molecules, and this module's budget
//! is unchanged by it: the omission below is still named on every result.
//!
//! # The budget
//!
//! The coupled-cluster job's own terms stay — its SCF's convergence
//! residue, the method terms of CCSD and `(T)`, a factorisation term — and
//! the MP2 calculation's are added, except its method term: the composite's
//! method is the coupled-cluster one, and MP2's error against it is what the
//! increment is for. With a ladder that brings the extrapolation's `Basis`
//! term, which describes the MP2 limit and nothing about the increment.
//!
//! # What runs
//!
//! Canonical `CCSD` and `CCSD(T)`, the energy only, on a closed shell over
//! the dense array or the fitted route and on an open shell over the dense
//! array; the MP2 calculation inherits the molecule, the frozen core and
//! the engine block. Refused, by name (`validate_request`): the
//! pair-natural-orbital methods, a Cholesky route, frozen natural orbitals,
//! a ladder in `method.basis`, an explicit `engine.auxiliary_correlation`
//! (each basis takes its own matched RI set), a low-level basis that is the
//! job's own, and every property but the energy.

use qemicore_common::ctx::Ctx;
use qemicore_common::error::Warning;
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, FocalPointBlock, Status};
use qemicore_common::{QError, Result};

use crate::coupled_cluster::Level;

/// What the composite is and assumes, as every result that carries one
/// states it.
pub const STATEMENT: &str = "A focal-point composite, a heuristic: Hartree-Fock and MP2 in the \
    larger basis plus the coupled-cluster-minus-MP2 correlation increment from the smaller one, \
    on the assumption that the increment converges with the basis set faster than either \
    correlation energy. It is not the coupled-cluster energy in the larger basis and no bound \
    on its distance from it is computed.";

/// What the composite's budget does not estimate.
pub const NOT_ESTIMATED: &str = "focal-point composite: the basis-set incompleteness of the \
    coupled-cluster-minus-MP2 increment, taken from the smaller basis, is not estimated; the \
    basis term (when a ladder ran) describes the MP2 limit only.";

/// Whether a job asks for the composite.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.method.focal_point.is_some()
}

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

/// The largest rung of a low-level basis, or the basis itself.
fn largest(basis: &str) -> Result<String> {
    Ok(match qemicore_basis::auto::ladder::parse(basis)? {
        Some(rungs) => rungs
            .last()
            .map_or_else(|| basis.to_owned(), |rung| rung.basis.to_owned()),
        None => qemicore_basis::library::canonical_name(basis)
            .map_err(|error| QError::InvalidInput {
                field: "method.focal_point.basis".into(),
                message: error.to_string(),
            })?
            .to_owned(),
    })
}

/// The door of the composite: the positive list of what it runs with.
///
/// Called by [`crate::coupled_cluster::validate_request`] for a job that
/// names a coupled-cluster level; a job that names none is refused the
/// member there.
///
/// # Errors
/// [`QError::Unsupported`] naming the combination, and
/// [`QError::InvalidInput`] naming `method.focal_point.basis` for a basis
/// this build does not have or a malformed ladder.
pub(crate) fn validate_request(spec: &JobSpec, level: Level) -> Result<()> {
    let Some(block) = spec.method.focal_point.as_ref() else {
        return Ok(());
    };
    let subject = format!(
        "a focal-point composite on coupled cluster ({}/{} with method.focal_point.basis = \
         {:?})",
        level.label(),
        spec.method.basis,
        block.basis
    );
    if level.is_pno() {
        return Err(refuse(
            format!("{subject}: a pair-natural-orbital method"),
            "the increment is the canonical coupled-cluster correlation energy less the \
             canonical MP2 one in the same basis; a pair-natural-orbital energy carries its \
             own truncation, which the composite is not validated with. Name CCSD or CCSD(T)",
        ));
    }
    if spec.task.prop != "energy" {
        return Err(refuse(
            format!("{subject} with task.prop = {:?}", spec.task.prop),
            "the composite is assembled from two single-point energies; no derivative, \
             response or excited state of it is implemented. Only task.prop = \"energy\" \
             runs with method.focal_point",
        ));
    }
    if let Some(threshold) = spec.engine.cholesky_threshold {
        return Err(refuse(
            format!("{subject} from Cholesky vectors (engine.cholesky_threshold = {threshold:e})"),
            "the MP2 part runs over the dense array or, with engine.fock = \"df\", over the \
             RI set matched to its basis; it has no Cholesky route, and the two parts would \
             read different integrals. Drop engine.cholesky_threshold",
        ));
    }
    if let Some(auxiliary) = spec.engine.auxiliary_correlation.as_deref() {
        return Err(refuse(
            format!("{subject} with engine.auxiliary_correlation = {auxiliary:?}"),
            "the two parts run in different orbital basis sets and each takes the RI set \
             matched to its own; one named set cannot serve both. Drop \
             engine.auxiliary_correlation",
        ));
    }
    let low = largest(&block.basis)?;
    let high = qemicore_basis::library::canonical_name(&spec.method.basis).ok();
    if high.is_some_and(|name| name.eq_ignore_ascii_case(&low)) {
        return Err(refuse(
            format!("{subject}: the low-level basis is the job's own"),
            "with one basis the composite is the coupled-cluster energy itself. Name a \
             larger basis set or a ladder in method.focal_point.basis, or drop the member",
        ));
    }
    Ok(())
}

/// What the capabilities document says of the composite.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "method.focal_point.basis on CCSD or CCSD(T), task.prop = energy: the basis set or ladder of the Hartree-Fock and MP2 parts; method.basis is the basis of the coupled-cluster increment",
        "formula": "E = E_HF(large) + E_MP2corr(large or CBS) + [E_CCcorr(small) - E_MP2corr(small)]",
        "low_level": "an ordinary MP2 job of this engine in method.focal_point.basis, with the job's molecule, frozen core and engine block; with a ladder, its X^-3 extrapolation and its largest-rung Hartree-Fock energy",
        "runs_on": [
            "closed shell (RHF), dense integrals",
            "closed shell (RHF), engine.fock = df, each basis over its own matched RI set",
            "open shell (UHF), dense integrals"
        ],
        "result": {
            "block": "coupled_cluster.focal_point",
            "energy.total": "the composite",
            "energy.scf": "the Hartree-Fock energy in the larger basis",
            "energy.correlation": "the MP2 correlation energy in the larger basis plus the increment",
            "itemised": ["reference_energy", "mp2_correlation", "high_level_correlation", "high_level_mp2_correlation", "increment", "correlation", "total", "high_level_total", "low_level_run_id"],
            "coupled_cluster": "every other member of the block is unchanged: the calculation in method.basis"
        },
        "basis": "heuristic",
        "statement": STATEMENT,
        "error_budget": {
            "terms": "the coupled-cluster job's own, plus the MP2 job's except its method term",
            "omitted": NOT_ESTIMATED,
            "total": "none: a budget with a named omission has no total"
        },
        "refused": [
            "PNO-CCSD and PNO-CCSD(T)", "task.prop other than energy",
            "engine.cholesky_threshold", "engine.auxiliary_correlation",
            "method.fno_threshold", "a ladder in method.basis",
            "method.focal_point.basis equal to method.basis",
            "the ECP, X2C and periodic routes"
        ],
        "certified_error_bound": false
    })
}

/// The MP2 job the composite's low level is: the request with the method,
/// the basis and the member itself replaced.
pub(crate) fn low_level_spec(spec: &JobSpec) -> Option<JobSpec> {
    let block = spec.method.focal_point.as_ref()?;
    let mut low = spec.clone();
    "MP2".clone_into(&mut low.method.method);
    low.method.basis.clone_from(&block.basis);
    low.method.focal_point = None;
    Some(low)
}

fn internal(message: String) -> QError {
    QError::Internal {
        location: "focal_point::run".into(),
        message,
    }
}

/// The composite of a finished coupled-cluster result `high` of the job
/// `spec`: the MP2 job in `method.focal_point.basis` is run, and the block
/// is assembled from the two results and from nothing else. Returns the
/// block and the MP2 job's result; `None` for a job that does not ask.
///
/// # Errors
/// Everything the MP2 job returns, and [`QError::Numeric`] when it ends as a
/// failed result; [`QError::Internal`] for a coupled-cluster result without
/// the pieces the door guarantees.
pub fn run(
    ctx: &Ctx,
    spec: &JobSpec,
    high: &CalcResult,
) -> Result<Option<(FocalPointBlock, CalcResult)>> {
    let (Some(block), Some(low_spec)) = (spec.method.focal_point.as_ref(), low_level_spec(spec))
    else {
        return Ok(None);
    };
    let cluster = high
        .coupled_cluster
        .as_ref()
        .ok_or_else(|| internal("the job carries no coupled-cluster block".into()))?;
    let high_level_mp2_correlation = cluster.mp2_correlation.ok_or_else(|| {
        internal(
            "the coupled-cluster reference is not canonical: no MP2 energy in its basis".into(),
        )
    })?;
    let high_level_correlation = high
        .energy
        .correlation
        .ok_or_else(|| internal("the job carries no correlation energy".into()))?;

    let low = {
        let stage = ctx.stage("focal_point/mp2");
        crate::execute::execute(stage.ctx(), &low_spec)?
    };
    if low.status == Status::Fail {
        return Err(QError::Numeric {
            operation: "focal_point".into(),
            message: format!(
                "the MP2 calculation in {} did not finish{}; no composite is formed from a \
                 failed part",
                block.basis,
                low.error
                    .as_ref()
                    .map_or_else(String::new, |error| format!(" ({error})"))
            ),
        });
    }
    let mp2_correlation = low
        .energy
        .correlation
        .ok_or_else(|| internal("the MP2 calculation returned no correlation energy".into()))?;
    let reference_energy = low.energy.scf;
    let increment = high_level_correlation - high_level_mp2_correlation;
    let correlation = mp2_correlation + increment;
    let total = reference_energy + correlation;
    let rungs = qemicore_basis::auto::ladder::parse(&block.basis)?.map_or(1, |rungs| rungs.len());
    let composite = FocalPointBlock {
        method: cluster.method.clone(),
        high_level_basis: spec.method.basis.clone(),
        low_level_basis: block.basis.clone(),
        rungs,
        reference_energy,
        mp2_correlation,
        high_level_correlation,
        high_level_mp2_correlation,
        increment,
        correlation,
        total,
        high_level_total: high.energy.total,
        low_level_run_id: low.run.id.clone(),
        basis: ConfidenceBasis::Heuristic,
        statement: STATEMENT.to_owned(),
        not_estimated: NOT_ESTIMATED.to_owned(),
    };
    Ok(Some((composite, low)))
}

/// Turn a finished coupled-cluster result into the composite ([`run`]): the
/// energies replaced, the block attached, the budget extended with the MP2
/// job's terms and its omission named.
///
/// A job that did not ask, or whose coupled-cluster calculation failed, is
/// returned as it is.
///
/// # Errors
/// As [`run`].
pub(crate) fn attach(ctx: &Ctx, spec: &JobSpec, result: &mut CalcResult) -> Result<()> {
    if result.status == Status::Fail {
        return Ok(());
    }
    let Some((composite, low)) = run(ctx, spec, result)? else {
        return Ok(());
    };
    result.energy.total = composite.total;
    result.energy.scf = composite.reference_energy;
    result.energy.correlation = Some(composite.correlation);
    let basis = composite.low_level_basis.clone();
    if let Some(cluster) = result.coupled_cluster.as_mut() {
        cluster.focal_point = Some(composite);
    }
    for mut term in low.unc.terms {
        // The composite's method is the coupled-cluster one; MP2's error
        // against it is what the increment is for.
        if term.kind == TermKind::Method {
            continue;
        }
        term.source = Some(format!(
            "focal point, MP2/{basis}: {}",
            term.source.unwrap_or_default()
        ));
        result.unc.push(term);
    }
    result.unc.omitted.extend(low.unc.omitted);
    result.unc.omitted.push(NOT_ESTIMATED.to_owned());
    result
        .warnings
        .extend(low.warnings.into_iter().map(|warning| Warning {
            message: format!("focal point, MP2/{basis}: {}", warning.message),
            ..warning
        }));
    if low.status == Status::Warn && result.status == Status::Ok {
        result.status = Status::Warn;
    }
    ctx.check_cancelled()
}

/// Whether a result carries the composite.
pub(crate) fn attached(result: &CalcResult) -> bool {
    result
        .coupled_cluster
        .as_ref()
        .is_some_and(|cluster| cluster.focal_point.is_some())
}

/// Whether a stored result still answers the request: a job that asks for
/// the composite is answered only by a result that carries it.
pub(crate) fn is_current(result: &CalcResult, spec: &JobSpec) -> bool {
    !requested(spec)
        || result.status == Status::Fail
        || result
            .coupled_cluster
            .as_ref()
            .is_some_and(|cluster| cluster.focal_point.is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(rest: &str) -> JobSpec {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},{rest}}}"#
        ))
        .expect("spec")
    }

    #[test]
    fn the_low_level_job_is_the_request_as_an_mp2_job_in_the_named_basis() {
        let job = spec(
            r#""method":{"method":"CCSD(T)","basis":"cc-pVDZ","frozen_core":"none","focal_point":{"basis":"cc-pV[DT]Z"}},"engine":{"fock":"df"}"#,
        );
        let low = low_level_spec(&job).expect("low level");
        assert_eq!(low.method.method, "MP2");
        assert_eq!(low.method.basis, "cc-pV[DT]Z");
        assert!(low.method.focal_point.is_none());
        assert_eq!(low.method.frozen_core, job.method.frozen_core);
        assert_eq!(low.engine.fock, job.engine.fock);
        assert_eq!(low.mol.geom, job.mol.geom);
        assert!(low_level_spec(&spec(r#""method":{"method":"CCSD"}"#)).is_none());
    }

    #[test]
    fn the_door_admits_the_tested_combinations_and_refuses_the_rest_by_name() {
        let door = crate::coupled_cluster::validate_request;
        for rest in [
            r#""method":{"method":"CCSD","basis":"cc-pVDZ","focal_point":{"basis":"cc-pVTZ"}}"#,
            r#""method":{"method":"CCSD(T)","basis":"cc-pVDZ","focal_point":{"basis":"cc-pV[DT]Z"}}"#,
            r#""method":{"method":"CCSD(T)","basis":"cc-pVDZ","focal_point":{"basis":"cc-pV[DT]Z"}},"engine":{"fock":"df"}"#,
        ] {
            door(&spec(rest)).expect(rest);
        }
        for (rest, names) in [
            (
                r#""method":{"method":"PNO-CCSD","basis":"cc-pVDZ","focal_point":{"basis":"cc-pVTZ"}}"#,
                "pair-natural-orbital",
            ),
            (
                r#""method":{"method":"CCSD","basis":"cc-pVDZ","focal_point":{"basis":"cc-pVTZ"}},"task":{"prop":"gradient"}"#,
                "task.prop",
            ),
            (
                r#""method":{"method":"CCSD","basis":"cc-pVDZ","focal_point":{"basis":"cc-pVTZ"}},"engine":{"cholesky_threshold":1e-6}"#,
                "Cholesky",
            ),
            (
                r#""method":{"method":"CCSD","basis":"cc-pVDZ","focal_point":{"basis":"cc-pVTZ"}},"engine":{"fock":"df","auxiliary_correlation":"cc-pVDZ-RIFIT"}"#,
                "engine.auxiliary_correlation",
            ),
            (
                r#""method":{"method":"CCSD","basis":"cc-pVDZ","focal_point":{"basis":"cc-pVDZ"}}"#,
                "the job's own",
            ),
            (
                r#""method":{"method":"CCSD","basis":"cc-pVDZ","fno_threshold":1e-4,"focal_point":{"basis":"cc-pVTZ"}}"#,
                "frozen natural orbitals",
            ),
            (
                r#""method":{"method":"CCSD","basis":"cc-pV[DT]Z","focal_point":{"basis":"cc-pVTZ"}}"#,
                "method.focal_point",
            ),
        ] {
            let error = door(&spec(rest)).expect_err(rest);
            assert_eq!(error.code(), "UNSUPPORTED", "{rest}: {error}");
            let text = error.to_string();
            assert!(text.contains(names), "{rest}: {text}");
        }
        // A basis this build does not have, by field.
        let error = door(&spec(
            r#""method":{"method":"CCSD","basis":"cc-pVDZ","focal_point":{"basis":"no-such-basis"}}"#,
        ))
        .expect_err("unknown basis");
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(
            error.to_string().contains("method.focal_point.basis"),
            "{error}"
        );
        // Not a coupled-cluster job: the member is refused by field.
        for method in ["MP2", "RHF"] {
            let error = door(&spec(&format!(
                r#""method":{{"method":"{method}","basis":"cc-pVDZ","focal_point":{{"basis":"cc-pVTZ"}}}}"#
            )))
            .expect_err(method);
            assert_eq!(error.code(), "INVALID_INPUT", "{error}");
            assert!(error.to_string().contains("method.focal_point"), "{error}");
        }
    }
}
