//! Coupled-cluster basis-set ladders, through the job layer.
//!
//! The extrapolation formulas are validated where they live, in
//! `qemicore_basis::auto::ladder`, and the MP2 ladder end to end in
//! `golden_cbs.rs`. What is held here is what the coupled-cluster ladder
//! adds: that every rung runs the coupled-cluster method itself and is the
//! single-basis job's energy — so the extrapolated numbers are the formula
//! applied to those jobs, to the bit — on the dense and the fitted route and
//! on an open shell, and that what the ladder does not combine with is
//! refused by name.
//!
//! The molecules are the smallest that exercise each piece: H₂, for which
//! CCSD is exact; LiH, the smallest closed shell with a `(T)` correction;
//! linear H₃, a doublet. Water in cc-pV[DT]Z is `#[ignore]`d for its cost
//! unoptimised and is the measurement the manual quotes.

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

const H2: &str = "H 0 0 0\nH 0 0 0.74";
const LIH: &str = "Li 0 0 0\nH 0 0 1.5957";
const H3: &str = "H 0 0 0\nH 0 0 0.93\nH 0 0 1.86";
const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";

fn job(geom: &str, mult: u32, method: &str, basis: &str, engine: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom},"mult":{mult}}},"method":{{"method":"{method}","basis":"{basis}"}}{engine}}}"#,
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

fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("a refused job carries its error"),
    }
}

/// The Helgaker two-point form, written as the ladder module writes it so
/// that equality can be asked for to the bit.
fn two_point((x, ex): (u32, f64), (y, ey): (u32, f64)) -> f64 {
    let (x3, y3) = (f64::from(x).powi(3), f64::from(y).powi(3));
    (y3 * ey - x3 * ex) / (y3 - x3)
}

fn correlation(result: &CalcResult) -> f64 {
    result.energy.correlation.expect("a correlation energy")
}

/// The ladder against the two single-basis jobs it is built from: the
/// correlation energy is the two-point form on theirs, the reference energy
/// is the larger basis's, the total is their sum — all three to the bit,
/// which they can be only if each rung is the single-basis job's energy to
/// the bit.
fn assert_ladder_is_its_rungs(name: &str, geom: &str, mult: u32, method: &str, engine: &str) {
    let dz = run(&job(geom, mult, method, "cc-pVDZ", engine));
    let tz = run(&job(geom, mult, method, "cc-pVTZ", engine));
    let cbs = run(&job(geom, mult, method, "cc-pV[DT]Z", engine));
    let want = two_point((2, correlation(&dz)), (3, correlation(&tz)));
    println!(
        "{name} {method}{engine}: E_corr DZ {:.10} TZ {:.10} CBS {:.10} (formula {want:.10}); \
         E_HF TZ {:.10}; total {:.10}",
        correlation(&dz),
        correlation(&tz),
        correlation(&cbs),
        tz.energy.scf,
        cbs.energy.total
    );
    assert_eq!(correlation(&cbs).to_bits(), want.to_bits(), "{name}");
    assert_eq!(cbs.energy.scf.to_bits(), tz.energy.scf.to_bits(), "{name}");
    assert_eq!(
        cbs.energy.total.to_bits(),
        (tz.energy.scf + want).to_bits(),
        "{name}"
    );
    // The block describes the largest rung, as an MP2 ladder's does.
    assert_eq!(cbs.coupled_cluster, tz.coupled_cluster, "{name}");
    // More correlation is recovered at the limit than in either rung.
    assert!(correlation(&cbs) < correlation(&tz) && correlation(&tz) < correlation(&dz));

    // The budget: the largest rung's terms, and one Basis term, a heuristic,
    // whose size is the two residuals added.
    let basis: Vec<_> = cbs
        .unc
        .terms
        .iter()
        .filter(|term| term.kind == TermKind::Basis)
        .collect();
    assert_eq!(basis.len(), 1, "{name}: {:?}", cbs.unc.terms);
    assert_eq!(basis[0].basis, ConfidenceBasis::Heuristic);
    let residual = (tz.energy.scf - dz.energy.scf).abs() + (want - correlation(&tz)).abs();
    assert!((basis[0].plus - residual).abs() < 1e-12, "{name}");
    assert_eq!(cbs.unc.terms.len(), tz.unc.terms.len() + 1, "{name}");
    // Three jobs, three identities.
    assert_ne!(cbs.run.id, tz.run.id);
    assert_ne!(cbs.run.id, dz.run.id);
}

/// **Closed shell, dense.** H₂ with CCSD — exact for two electrons, so the
/// extrapolated number is the full-CI basis-set limit by this formula — and
/// LiH with CCSD(T).
#[test]
fn a_dense_closed_shell_ladder_is_the_formula_on_the_single_basis_jobs() {
    assert_ladder_is_its_rungs("H2", H2, 1, "CCSD", "");
    assert_ladder_is_its_rungs("LiH", LIH, 1, "CCSD(T)", "");
}

/// **Closed shell, fitted.** Each rung over its own matched RI set, as the
/// single-basis fitted job of that basis takes it.
#[test]
fn a_fitted_ladder_fits_each_rung_over_its_own_ri_set() {
    assert_ladder_is_its_rungs("LiH", LIH, 1, "CCSD(T)", r#","engine":{"fock":"df"}"#);
    let cbs = run(&job(
        LIH,
        1,
        "CCSD(T)",
        "cc-pV[DT]Z",
        r#","engine":{"fock":"df"}"#,
    ));
    let factors = cbs
        .coupled_cluster
        .as_ref()
        .and_then(|block| block.factorization.as_ref())
        .expect("the largest rung's factors");
    assert_eq!(factors.auxiliary.as_deref(), Some("cc-pVTZ-RIFIT"));
}

/// **Open shell.** Linear H₃, a doublet: UCCSD(T) in every rung.
#[test]
fn an_open_shell_ladder_runs_unrestricted_in_every_rung() {
    assert_ladder_is_its_rungs("H3", H3, 2, "CCSD(T)", "");
    let cbs = run(&job(H3, 2, "CCSD(T)", "cc-pV[DT]Z", ""));
    assert!(
        cbs.coupled_cluster
            .as_ref()
            .is_some_and(|block| block.open_shell.is_some())
    );
}

/// **A third rung measures the extrapolation.** With three rungs the two
/// largest give the limit and the two smallest a second estimate; their
/// disagreement replaces the assumed residual, as for MP2.
#[test]
fn three_rungs_extrapolate_the_two_largest_and_measure_the_disagreement() {
    let rung = |basis: &str| run(&job(H2, 1, "CCSD", basis, ""));
    let (dz, tz, qz) = (rung("cc-pVDZ"), rung("cc-pVTZ"), rung("cc-pVQZ"));
    let two = rung("cc-pV[DT]Z");
    let three = rung("cc-pV[DTQ]Z");
    let upper = two_point((3, correlation(&tz)), (4, correlation(&qz)));
    let lower = two_point((2, correlation(&dz)), (3, correlation(&tz)));
    assert_eq!(correlation(&three).to_bits(), upper.to_bits());
    assert_eq!(correlation(&two).to_bits(), lower.to_bits());
    assert_eq!(three.energy.scf.to_bits(), qz.energy.scf.to_bits());
    let term = |result: &CalcResult| {
        result
            .unc
            .terms
            .iter()
            .find(|term| term.kind == TermKind::Basis)
            .map(|term| term.plus)
            .expect("a basis term")
    };
    let measured = (upper - lower).abs() + (qz.energy.scf - tz.energy.scf).abs();
    println!(
        "H2 CCSD: [DT] {:.8} (term {:.2e}), [DTQ] {:.8} (term {:.2e})",
        two.energy.total,
        term(&two),
        three.energy.total,
        term(&three)
    );
    assert!((term(&three) - measured).abs() < 1e-12);
    assert!(term(&three) < term(&two));
    assert!((three.energy.total - two.energy.total).abs() < term(&two));
}

/// **What the ladder does not combine with is refused by name**, by the run
/// and the plan alike.
#[test]
fn what_the_ladder_does_not_combine_with_is_refused_by_name() {
    let h2 = |body: &str| {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},{body}}}"#
        ))
        .expect("spec")
    };
    for (body, names) in [
        (
            r#""method":{"method":"CCSD(T)","basis":"cc-pV[DT]Z"},"engine":{"cholesky_threshold":1e-6}"#,
            "from Cholesky vectors",
        ),
        (
            r#""method":{"method":"PNO-CCSD(T)","basis":"cc-pV[DT]Z"}"#,
            "a pair-natural-orbital method",
        ),
        (
            r#""method":{"method":"CCSD","basis":"cc-pV[DT]Z","fno_threshold":1e-4}"#,
            "on a basis-set ladder",
        ),
        (
            r#""method":{"method":"CCSD","basis":"cc-pV[DT]Z"},"task":{"prop":"gradient"}"#,
            "task.prop = \"gradient\"",
        ),
        (
            r#""method":{"method":"CCSD","basis":"cc-pV[DT]Z"},"task":{"prop":"excitations"}"#,
            "extrapolation",
        ),
        (
            r#""method":{"method":"CCSD","basis":"cc-pV[DT]Z","focal_point":{"basis":"cc-pV[TQ]Z"}}"#,
            "in a focal-point composite",
        ),
    ] {
        let spec = h2(body);
        let ctx = Ctx::new();
        let ran = refusal(workflow::execute(&ctx, &spec));
        let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
        assert_eq!(ctx.memory().used(), 0);
        for error in [&ran, &planned] {
            assert_eq!(error.code(), "UNSUPPORTED", "{names}: {error}");
            assert!(error.to_string().contains(names), "{names}: {error}");
        }
        assert_eq!(ran.to_string(), planned.to_string(), "{names}");
    }
    // An open shell on the fitted route is refused as it is without a
    // ladder: the factorised methods are closed-shell.
    let error = refusal(workflow::execute(
        &Ctx::new(),
        &job(H3, 2, "CCSD", "cc-pV[DT]Z", r#","engine":{"fock":"df"}"#),
    ));
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(
        error.to_string().contains("open-shell coupled cluster"),
        "{error}"
    );
    // A plan for a ladder is the largest rung's.
    let ladder = workflow::plan(&job(H2, 1, "CCSD", "cc-pV[DT]Z", ""), u64::MAX).expect("plan");
    let largest = workflow::plan(&job(H2, 1, "CCSD", "cc-pVTZ", ""), u64::MAX).expect("plan");
    assert_eq!(ladder.memory.required_bytes, largest.memory.required_bytes);
    assert_ne!(ladder.run_id, largest.run_id);
}

/// **Water, cc-pV[DT]Z, CCSD(T)**: the ladder against its rungs on the
/// molecule the manual quotes. `#[ignore]`d for the cost of dense cc-pVTZ
/// unoptimised; run with `--release -- --ignored --nocapture`.
#[test]
#[ignore = "cc-pVTZ water; run optimised"]
fn water_cc_pv_dt_z_ccsd_t_is_the_formula_on_its_rungs() {
    let frozen = r#","engine":{"fock":"dense"}"#;
    assert_ladder_is_its_rungs("water", WATER, 1, "CCSD(T)", frozen);
    assert_ladder_is_its_rungs("water", WATER, 1, "CCSD(T)", r#","engine":{"fock":"df"}"#);
}
