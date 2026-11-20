//! The MP2 focal-point composite, through the job layer.
//!
//! `E ≈ E_HF(large) + E_MP2corr(large or CBS) + [E_CCcorr(small) −
//! E_MP2corr(small)]`. Nothing here validates the additivity assumption —
//! the job says it is a heuristic and that the increment's basis-set error
//! is not estimated — but everything else is held: that the composite is
//! its parts, to the bit, and that the parts are the two ordinary jobs a
//! caller could have run; that the budget names its omission; that a job
//! without the member is the job it was; and that every combination outside
//! the positive list is refused by name.

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, FocalPointBlock, Status};
use qemicore::workflow;
use qemicore_workflow::focal_point::{NOT_ESTIMATED, STATEMENT};

const LIH: &str = "Li 0 0 0\nH 0 0 1.5957";
const H3: &str = "H 0 0 0\nH 0 0 0.93\nH 0 0 1.86";
const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";

fn job(geom: &str, mult: u32, method_block: &str, engine: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom},"mult":{mult}}},"method":{{{method_block}}}{engine}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

/// The composite's block: a member of the coupled-cluster one.
fn focal_point(result: &CalcResult) -> &FocalPointBlock {
    result
        .coupled_cluster
        .as_ref()
        .and_then(|block| block.focal_point.as_ref())
        .expect("coupled_cluster.focal_point")
}

fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("a refused job carries its error"),
    }
}

/// The composite against the two ordinary jobs it is assembled from: the
/// coupled-cluster job in the small basis and the MP2 job in the large one
/// (or ladder). Every piece of the block is one of their numbers, to the
/// bit, and the energy is their sum as the formula writes it.
#[allow(clippy::too_many_lines)] // One comparison per piece of the block: the list is the point.
fn assert_composite_is_its_parts(
    name: &str,
    geom: &str,
    mult: u32,
    method: &str,
    low_basis: &str,
    engine: &str,
) -> CalcResult {
    let high = run(&job(
        geom,
        mult,
        &format!(r#""method":"{method}","basis":"cc-pVDZ""#),
        engine,
    ));
    let low = run(&job(
        geom,
        mult,
        &format!(r#""method":"MP2","basis":"{low_basis}""#),
        engine,
    ));
    let composite = run(&job(
        geom,
        mult,
        &format!(
            r#""method":"{method}","basis":"cc-pVDZ","focal_point":{{"basis":"{low_basis}"}}"#
        ),
        engine,
    ));
    let block = focal_point(&composite);
    let cluster = high
        .coupled_cluster
        .as_ref()
        .expect("coupled-cluster block");
    let high_corr = high.energy.correlation.expect("CC correlation");
    let high_mp2 = cluster.mp2_correlation.expect("canonical");
    let low_corr = low.energy.correlation.expect("MP2 correlation");
    let increment = high_corr - high_mp2;
    let total = low.energy.scf + (low_corr + increment);
    println!(
        "{name} {method}/cc-pVDZ + MP2/{low_basis}{engine}: E_HF {:.10}  E_MP2corr(large) \
         {low_corr:.10}  E_CCcorr(small) {high_corr:.10}  E_MP2corr(small) {high_mp2:.10}  \
         increment {increment:+.10}  composite {total:.10}  ({method}/cc-pVDZ alone {:.10})",
        low.energy.scf, high.energy.total
    );
    for (got, want, what) in [
        (block.reference_energy, low.energy.scf, "reference"),
        (block.mp2_correlation, low_corr, "MP2 large"),
        (block.high_level_correlation, high_corr, "CC small"),
        (block.high_level_mp2_correlation, high_mp2, "MP2 small"),
        (block.increment, increment, "increment"),
        (block.correlation, low_corr + increment, "correlation"),
        (block.total, total, "total"),
        (block.high_level_total, high.energy.total, "CC total"),
        (composite.energy.total, total, "energy.total"),
        (composite.energy.scf, low.energy.scf, "energy.scf"),
        (
            composite.energy.correlation.expect("correlation"),
            low_corr + increment,
            "energy.correlation",
        ),
    ] {
        assert_eq!(got.to_bits(), want.to_bits(), "{name}: {what}");
    }
    assert_eq!(block.method, method);
    assert_eq!(block.high_level_basis, "cc-pVDZ");
    assert_eq!(block.low_level_basis, low_basis);
    assert_eq!(block.rungs, if low_basis.contains('[') { 2 } else { 1 });
    assert_eq!(
        block.low_level_run_id, low.run.id,
        "{name}: the MP2 job's identity"
    );
    assert_eq!(block.basis, ConfidenceBasis::Heuristic);
    assert_eq!(block.statement, STATEMENT);
    assert_eq!(block.not_estimated, NOT_ESTIMATED);
    // The coupled-cluster block is the small-basis calculation, untouched
    // but for the composite's member.
    let mut without = composite.coupled_cluster.clone().expect("block");
    without.focal_point = None;
    assert_eq!(Some(without), high.coupled_cluster, "{name}");
    assert!(composite.correlation.is_none());

    // The budget: the coupled-cluster job's terms, the MP2 job's except its
    // method term, and the omission by name — so no total.
    let borrowed = low
        .unc
        .terms
        .iter()
        .filter(|term| term.kind != TermKind::Method)
        .count();
    assert_eq!(
        composite.unc.terms.len(),
        high.unc.terms.len() + borrowed,
        "{name}: {:?}",
        composite.unc.terms
    );
    assert!(
        composite
            .unc
            .omitted
            .iter()
            .any(|omitted| omitted == NOT_ESTIMATED),
        "{name}: {:?}",
        composite.unc.omitted
    );
    let (minus, plus) = composite.unc.total();
    assert!(
        minus.is_nan() && plus.is_nan(),
        "{name}: a partial budget has no total"
    );
    let basis_terms = composite
        .unc
        .terms
        .iter()
        .filter(|term| term.kind == TermKind::Basis)
        .count();
    assert_eq!(basis_terms, usize::from(low_basis.contains('[')), "{name}");

    // Three jobs, three identities; the member is the difference.
    assert_ne!(composite.run.id, high.run.id);
    assert_ne!(composite.run.id, low.run.id);
    composite
}

/// **Closed shell, dense**: LiH, CCSD(T) in cc-pVDZ with MP2 in cc-pVTZ and
/// in the cc-pV[DT]Z ladder, where the MP2 part is the extrapolated one.
#[test]
fn a_dense_composite_is_its_parts() {
    let single = assert_composite_is_its_parts("LiH", LIH, 1, "CCSD(T)", "cc-pVTZ", "");
    let ladder = assert_composite_is_its_parts("LiH", LIH, 1, "CCSD(T)", "cc-pV[DT]Z", "");
    assert_ne!(single.run.id, ladder.run.id);
    // CCSD alone composes too.
    assert_composite_is_its_parts("LiH", LIH, 1, "CCSD", "cc-pVTZ", "");

    // A job without the member is the job it was: no key in its canonical
    // document, no block in its result.
    let plain = job(LIH, 1, r#""method":"CCSD(T)","basis":"cc-pVDZ""#, "");
    let plan = workflow::plan(&plain, u64::MAX).expect("plan");
    let document = serde_json::to_string(&plan.spec).expect("canonical document");
    assert!(!document.contains("focal_point"), "{document}");
    let result = run(&plain);
    assert_eq!(plan.run_id, result.run.id);
    assert!(
        result
            .coupled_cluster
            .as_ref()
            .is_some_and(|block| block.focal_point.is_none())
    );
    assert!(
        !serde_json::to_string(&result)
            .expect("json")
            .contains("focal_point")
    );
}

/// **Closed shell, fitted**: each part over the RI set matched to its own
/// basis.
#[test]
fn a_fitted_composite_is_its_parts() {
    assert_composite_is_its_parts(
        "LiH",
        LIH,
        1,
        "CCSD(T)",
        "cc-pV[DT]Z",
        r#","engine":{"fock":"df"}"#,
    );
}

/// **Open shell**: linear H₃, UCCSD(T) in cc-pVDZ on unrestricted MP2 in
/// cc-pVTZ.
#[test]
fn an_open_shell_composite_is_its_parts() {
    let composite = assert_composite_is_its_parts("H3", H3, 2, "CCSD(T)", "cc-pVTZ", "");
    assert!(
        composite
            .coupled_cluster
            .as_ref()
            .is_some_and(|block| block.open_shell.is_some())
    );
}

/// **The plan, the report, the round trip and a stored result.**
#[test]
fn the_plan_the_report_and_the_store_carry_the_composite() {
    use qemicore_workflow::store::{SqliteStore, execute_cached};

    let spec = job(
        LIH,
        1,
        r#""method":"CCSD(T)","basis":"cc-pVDZ","focal_point":{"basis":"cc-pVTZ"}"#,
        "",
    );
    // The plan: the larger of the two parts' needs, under the job's own id.
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    let high = workflow::plan(
        &job(LIH, 1, r#""method":"CCSD(T)","basis":"cc-pVDZ""#, ""),
        u64::MAX,
    )
    .expect("plan");
    let low = workflow::plan(
        &job(LIH, 1, r#""method":"MP2","basis":"cc-pVTZ""#, ""),
        u64::MAX,
    )
    .expect("plan");
    assert!(plan.memory.required_bytes >= high.memory.required_bytes);
    assert!(plan.memory.required_bytes >= low.memory.required_bytes);

    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().expect("store");
    let first = execute_cached(&ctx, &spec, Some(&mut store)).expect("first run");
    assert_eq!(first.run.id, plan.run_id);
    assert!(!first.run.cached);
    let block = focal_point(&first);
    let hit = execute_cached(&ctx, &spec, Some(&mut store)).expect("second run");
    assert!(hit.run.cached);
    assert_eq!(hit.coupled_cluster, first.coupled_cluster);
    assert_eq!(hit.energy.total.to_bits(), first.energy.total.to_bits());

    let round_trip: CalcResult =
        serde_json::from_str(&serde_json::to_string(&first).expect("json")).expect("parse");
    assert_eq!(round_trip.coupled_cluster, first.coupled_cluster);

    let report = qemicore::common::report::markdown::render(&first).expect("report");
    assert!(report.contains("Focal-point composite"), "{report}");
    assert!(report.contains("Not estimated"), "{report}");
    assert!(report.contains(&block.low_level_run_id), "{report}");

    let document = workflow::capabilities_document().expect("document");
    let capability = &document["coupled_cluster"]["focal_point"];
    assert_eq!(capability["basis"], "heuristic");
    assert_eq!(capability["certified_error_bound"], false);
    assert_eq!(capability["error_budget"]["omitted"], NOT_ESTIMATED);
}

/// **Outside the positive list, by name**, by the run and the plan alike.
#[test]
fn every_other_combination_is_refused_by_name() {
    for (method_block, engine, task, code, names) in [
        (
            r#""method":"PNO-CCSD","basis":"cc-pVDZ","focal_point":{"basis":"cc-pVTZ"}"#,
            "",
            "",
            "UNSUPPORTED",
            "a pair-natural-orbital method",
        ),
        (
            r#""method":"CCSD","basis":"cc-pVDZ","focal_point":{"basis":"cc-pVTZ"}"#,
            "",
            r#","task":{"prop":"gradient"}"#,
            "UNSUPPORTED",
            "a focal-point composite",
        ),
        (
            r#""method":"CCSD","basis":"cc-pVDZ","focal_point":{"basis":"cc-pVTZ"}"#,
            r#","engine":{"cholesky_threshold":1e-6}"#,
            "",
            "UNSUPPORTED",
            "from Cholesky vectors",
        ),
        (
            r#""method":"CCSD","basis":"cc-pVDZ","focal_point":{"basis":"cc-pVTZ"}"#,
            r#","engine":{"fock":"df","auxiliary_correlation":"cc-pVDZ-RIFIT"}"#,
            "",
            "UNSUPPORTED",
            "engine.auxiliary_correlation",
        ),
        (
            r#""method":"CCSD","basis":"cc-pVDZ","focal_point":{"basis":"cc-pVDZ"}"#,
            "",
            "",
            "UNSUPPORTED",
            "the low-level basis is the job's own",
        ),
        (
            r#""method":"CCSD","basis":"cc-pVDZ","fno_threshold":1e-4,"focal_point":{"basis":"cc-pVTZ"}"#,
            "",
            "",
            "UNSUPPORTED",
            "in a focal-point composite",
        ),
        (
            r#""method":"CCSD","basis":"cc-pVDZ","focal_point":{"basis":"no-such-basis"}"#,
            "",
            "",
            "INVALID_INPUT",
            "method.focal_point.basis",
        ),
        (
            r#""method":"MP2","basis":"cc-pVDZ","focal_point":{"basis":"cc-pVTZ"}"#,
            "",
            "",
            "INVALID_INPUT",
            "method.focal_point",
        ),
        (
            r#""method":"RHF","basis":"cc-pVDZ","focal_point":{"basis":"cc-pVTZ"}"#,
            "",
            "",
            "INVALID_INPUT",
            "method.focal_point",
        ),
    ] {
        let spec = job(LIH, 1, method_block, &format!("{engine}{task}"));
        let ctx = Ctx::new();
        let ran = refusal(workflow::execute(&ctx, &spec));
        let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
        assert_eq!(ctx.memory().used(), 0);
        for error in [&ran, &planned] {
            assert_eq!(error.code(), code, "{names}: {error}");
            assert!(error.to_string().contains(names), "{names}: {error}");
        }
        assert_eq!(ran.to_string(), planned.to_string(), "{names}");
    }
    // An unknown member of the block is a schema error, not a silent default.
    let error = JobSpec::from_json(
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"CCSD","basis":"cc-pVDZ","focal_point":{"basis":"cc-pVTZ","scale":1.0}}}"#,
    )
    .expect_err("an unknown member");
    assert!(error.to_string().contains("scale"), "{error}");
}

/// **Water**: the composite against the coupled-cluster energy it stands
/// for, CCSD(T)/cc-pVTZ computed directly, on the dense and the fitted
/// route. A measurement, printed; the only assertion on it is that the
/// composite is nearer the direct energy than the small-basis one is.
/// `#[ignore]`d for the cost of dense cc-pVTZ unoptimised; run with
/// `--release -- --ignored --nocapture`.
#[test]
#[ignore = "cc-pVTZ water; run optimised"]
fn water_composite_against_the_direct_larger_basis_energy() {
    for engine in ["", r#","engine":{"fock":"df"}"#] {
        let frozen = r#","frozen_core":"conventional""#;
        let cc = |basis: &str| {
            run(&job(
                WATER,
                1,
                &format!(r#""method":"CCSD(T)","basis":"{basis}"{frozen}"#),
                engine,
            ))
        };
        let composite = |low: &str| {
            run(&job(
                WATER,
                1,
                &format!(
                    r#""method":"CCSD(T)","basis":"cc-pVDZ"{frozen},"focal_point":{{"basis":"{low}"}}"#
                ),
                engine,
            ))
        };
        let (small, direct) = (cc("cc-pVDZ"), cc("cc-pVTZ"));
        let ladder = cc("cc-pV[DT]Z");
        let single = composite("cc-pVTZ");
        let extrapolated = composite("cc-pV[DT]Z");
        let block = focal_point(&single);
        println!(
            "water, frozen core{engine}\n  CCSD(T)/cc-pVDZ              {:.8}\n  \
             CCSD(T)/cc-pVTZ (direct)     {:.8}\n  composite, MP2/cc-pVTZ       {:.8}  \
             (− direct {:+.3e})\n    E_HF/TZ {:.8}  E_MP2corr/TZ {:.8}  increment {:+.8}\n  \
             CCSD(T)/cc-pV[DT]Z ladder    {:.8}\n  composite, MP2/cc-pV[DT]Z    {:.8}  \
             (− ladder {:+.3e})",
            small.energy.total,
            direct.energy.total,
            single.energy.total,
            single.energy.total - direct.energy.total,
            block.reference_energy,
            block.mp2_correlation,
            block.increment,
            ladder.energy.total,
            extrapolated.energy.total,
            extrapolated.energy.total - ladder.energy.total,
        );
        assert!(
            (single.energy.total - direct.energy.total).abs()
                < (small.energy.total - direct.energy.total).abs()
        );
    }
}
