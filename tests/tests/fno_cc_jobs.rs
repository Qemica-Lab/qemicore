//! Frozen natural orbitals with coupled cluster, through the job layer.
//!
//! The method is validated where it lives, in
//! `crates/qemicore-corr/tests/fno_cc.rs`: the limit, the error against the
//! threshold with and without the second-order correction, the three entry
//! points against one another, natural auxiliary functions. What is held
//! here is the wiring: that `method.fno_threshold` and `method.naf_threshold`
//! on a `CCSD` or `CCSD(T)` job reach it with the reference the job
//! converged, that the result itemises what it did and budgets it as a
//! heuristic, that a job without the members is the job it was, and that
//! every combination outside the positive list is refused by name.

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::cc::frozen_natural::{self, ERROR_FRACTION, FnoSettings};
use qemicore_corr::cc::{self, CcsdSettings};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_scf::{ScfSettings, rhf};

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const HYDROXYL: &str = "O 0 0 0\nH 0 0 0.97";

fn job(geom: &str, mult: u32, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom},"mult":{mult}}},{body}}}"#,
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

/// The truncation's term in the budget: one, `ActiveSpace`, heuristic.
fn truncation_term(result: &CalcResult) -> f64 {
    let terms: Vec<_> = result
        .unc
        .terms
        .iter()
        .filter(|term| term.kind == TermKind::ActiveSpace)
        .collect();
    assert_eq!(terms.len(), 1, "{:?}", result.unc.terms);
    assert_eq!(terms[0].basis, ConfidenceBasis::Heuristic);
    assert!(
        terms[0]
            .source
            .as_deref()
            .is_some_and(|source| source.contains("not a bound")),
        "{:?}",
        terms[0].source
    );
    terms[0].plus
}

/// What every frozen-natural-orbital result must say of itself: the pieces
/// add up to the energy reported, to the bit, and the budget's term is the
/// block's estimate.
fn assert_itemised(result: &CalcResult) {
    let block = result.coupled_cluster.as_ref().expect("block");
    let fno = block.frozen_natural.as_ref().expect("frozen_natural block");
    let uncorrected = block.ccsd_correlation + block.triples_correction.unwrap_or(0.0);
    assert_eq!(fno.uncorrected_correlation.to_bits(), uncorrected.to_bits());
    assert_eq!(
        result.energy.correlation.expect("correlation").to_bits(),
        (uncorrected + fno.correction).to_bits()
    );
    assert_eq!(
        fno.correction.to_bits(),
        (fno.mp2_full - fno.mp2_truncated).to_bits()
    );
    // The enclosing block is the kept space's.
    assert_eq!(block.virtuals, fno.kept);
    assert_eq!(
        block.mp2_correlation.expect("canonical").to_bits(),
        fno.mp2_truncated.to_bits()
    );
    assert!(fno.kept <= fno.virtuals);
    assert_eq!(fno.error_basis, ConfidenceBasis::Heuristic);
    assert_eq!(
        truncation_term(result).to_bits(),
        fno.error_estimate.to_bits()
    );
    let naf = fno.auxiliary.as_ref().map_or(0.0, |naf| naf.error_estimate);
    assert!((fno.error_estimate - ERROR_FRACTION * fno.correction.abs() - naf).abs() < 1e-15);
    assert!(
        (result.energy.total - result.energy.scf - result.energy.correlation.expect("corr")).abs()
            < 1e-12
    );
}

/// **The job is the library, to the bit.** A dense closed-shell
/// `CCSD(T)` job with `method.fno_threshold` returns what
/// `cc::frozen_natural::run` returns on a reference built here from the same
/// geometry with the same SCF settings.
#[test]
fn a_dense_job_is_the_library_call_to_the_bit() {
    let spec = job(
        WATER,
        1,
        r#""method":{"method":"CCSD(T)","basis":"6-31G","frozen_core":1,"fno_threshold":1e-3},"engine":{"convergence":1e-10}"#,
    );
    let result = run(&spec);
    assert_itemised(&result);
    let block = result.coupled_cluster.as_ref().expect("block");
    let fno = block.frozen_natural.as_ref().expect("fno");
    assert!(fno.kept < fno.virtuals, "1e-3 drops virtuals in 6-31G");
    assert!(fno.auxiliary.is_none() && fno.kept_beta.is_none());
    assert!(block.factorization.is_none() && block.open_shell.is_none());

    let ctx = Ctx::new();
    let mol = qemicore::mol::io::xyz::parse(&format!("3\n\n{WATER}\n"), 0, 1).expect("water");
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core");
    let overlap = one(OneElectronOperator::Overlap);
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("eri");
    let scf = rhf::run(
        &ctx,
        &mol,
        &basis,
        &engine,
        ScfSettings {
            convergence: 1e-10,
            ..ScfSettings::default()
        },
    )
    .expect("scf");
    let direct = frozen_natural::run(
        &ctx,
        &cc::Reference {
            core_hamiltonian: &core,
            overlap: &overlap,
            eri: &eri,
            coefficients: &scf.coefficients,
            alpha: scf.n_occupied,
            beta: scf.n_occupied,
        },
        &scf.orbital_energies,
        CcsdSettings {
            frozen_core: Some(1),
            ..CcsdSettings::default()
        },
        FnoSettings {
            threshold: 1e-3,
            auxiliary_threshold: None,
            triples: true,
        },
    )
    .expect("library");
    println!(
        "job − library: E(corr) {:+.3e}  dMP2 {:+.3e}  kept {}/{}",
        result.energy.correlation.expect("corr") - direct.correlation,
        fno.correction - direct.truncation.correction,
        fno.kept,
        fno.virtuals
    );
    assert_eq!(fno.kept, direct.truncation.kept[0]);
    assert_eq!(fno.virtuals, direct.truncation.virtuals[0]);
    assert_eq!(
        result.energy.correlation.expect("corr").to_bits(),
        direct.correlation.to_bits()
    );
    assert_eq!(
        fno.correction.to_bits(),
        direct.truncation.correction.to_bits()
    );
    assert_eq!(fno.mp2_full.to_bits(), direct.truncation.mp2_full.to_bits());
    assert_eq!(
        fno.error_estimate.to_bits(),
        direct.truncation.error_estimate.to_bits()
    );
    assert_eq!(
        block.triples_correction.expect("(T)").to_bits(),
        direct.triples.expect("(T)").correction.to_bits()
    );
}

/// **The limit, and the identity.** A threshold below every occupation keeps
/// every virtual and gives the canonical job's energy to the amplitude
/// convergence — not to the bit: the kept orbitals are the canonical ones
/// rotated and rotated back. The threshold is part of the identity, and a
/// job without it carries no trace of the member.
#[test]
fn a_vanishing_threshold_is_the_canonical_job_and_the_member_is_the_identity() {
    let body = |extra: &str| format!(r#""method":{{"method":"CCSD(T)","basis":"6-31G"{extra}}}"#);
    let canonical = run(&job(WATER, 1, &body("")));
    let kept = run(&job(WATER, 1, &body(r#","fno_threshold":1e-13"#)));
    let loose = run(&job(WATER, 1, &body(r#","fno_threshold":1e-3"#)));
    assert_itemised(&kept);
    let fno = kept
        .coupled_cluster
        .as_ref()
        .and_then(|block| block.frozen_natural.as_ref())
        .expect("fno");
    assert_eq!(fno.kept, fno.virtuals);
    let difference = kept.energy.total - canonical.energy.total;
    println!("everything kept − canonical: {difference:+.3e} Eh");
    assert!(difference.abs() < 1e-8, "{difference:e}");
    assert!(fno.correction.abs() < 1e-9);

    // Three thresholds, three jobs.
    assert_ne!(canonical.run.id, kept.run.id);
    assert_ne!(kept.run.id, loose.run.id);
    // A job without the member: no key in its canonical document, no block
    // in its result, no truncation term in its budget.
    let plan = workflow::plan(&job(WATER, 1, &body("")), u64::MAX).expect("plan");
    assert_eq!(plan.run_id, canonical.run.id);
    let document = serde_json::to_string(&plan.spec).expect("canonical document");
    for key in ["fno_threshold", "naf_threshold", "focal_point"] {
        assert!(!document.contains(key), "{key} in {document}");
    }
    let json = serde_json::to_string(&canonical).expect("result");
    assert!(!json.contains("frozen_natural"), "{json}");
    assert!(
        canonical
            .unc
            .terms
            .iter()
            .all(|term| term.kind != TermKind::ActiveSpace)
    );
    // The error against the canonical energy is inside the budget's term.
    let error = (loose.energy.total - canonical.energy.total).abs();
    assert!(error <= truncation_term(&loose), "{error:e}");
}

/// **The factorised routes, and natural auxiliary functions.** A fitted job
/// truncates its fit when asked, itemises the fitting functions' part of the
/// correction and of the budget, and without the member is the
/// frozen-natural-orbital job alone; a Cholesky job runs the truncation and
/// is refused the functions.
#[test]
fn the_factorised_routes_run_and_the_fitted_one_truncates_its_fit() {
    let fitted = |extra: &str| {
        job(
            WATER,
            1,
            &format!(
                r#""method":{{"method":"CCSD(T)","basis":"cc-pVDZ","frozen_core":1,"fno_threshold":1e-4{extra}}},"engine":{{"fock":"df"}}"#
            ),
        )
    };
    let plain = run(&fitted(""));
    let truncated = run(&fitted(r#","naf_threshold":1e-2"#));
    for result in [&plain, &truncated] {
        assert_itemised(result);
        let block = result.coupled_cluster.as_ref().expect("block");
        assert_eq!(
            block.factorization.as_ref().expect("factors").kind,
            "density_fitting"
        );
    }
    let block = |result: &CalcResult| {
        result
            .coupled_cluster
            .as_ref()
            .and_then(|block| block.frozen_natural.clone())
            .expect("fno")
    };
    let (alone, with) = (block(&plain), block(&truncated));
    assert!(alone.auxiliary.is_none());
    let naf = with.auxiliary.as_ref().expect("naf");
    println!(
        "water/cc-pVDZ df: FNO kept {}/{}; NAF kept {}/{} (largest dropped {:.2e}); E(NAF) − \
         E(FNO) {:+.3e}, budgeted {:.2e}",
        with.kept,
        with.virtuals,
        naf.kept,
        naf.vectors,
        naf.largest_discarded,
        truncated.energy.total - plain.energy.total,
        naf.error_estimate
    );
    assert_eq!((with.kept, with.virtuals), (alone.kept, alone.virtuals));
    assert!(naf.kept < naf.vectors);
    assert_eq!(
        truncated
            .coupled_cluster
            .as_ref()
            .and_then(|b| b.factorization.as_ref())
            .expect("factors")
            .vectors,
        naf.kept
    );
    // The same energy from two summations: the pair loop here, the
    // coupled-cluster start in the job without the functions.
    assert!((naf.mp2_all_vectors - alone.mp2_truncated).abs() < 1e-12);
    assert_eq!(
        naf.correction.to_bits(),
        (naf.mp2_all_vectors - with.mp2_truncated).to_bits()
    );
    assert!((truncated.energy.total - plain.energy.total).abs() <= naf.error_estimate);
    assert_ne!(plain.run.id, truncated.run.id);

    let cholesky = run(&job(
        WATER,
        1,
        r#""method":{"method":"CCSD","basis":"6-31G","fno_threshold":1e-3},"engine":{"cholesky_threshold":1e-8}"#,
    ));
    assert_itemised(&cholesky);
    let dense = run(&job(
        WATER,
        1,
        r#""method":{"method":"CCSD","basis":"6-31G","fno_threshold":1e-3}"#,
    ));
    let difference = cholesky.energy.total - dense.energy.total;
    println!("Cholesky 1e-8 − dense, FNO-CCSD: {difference:+.3e} Eh");
    assert!(difference.abs() < 1e-6, "{difference:e}");
    assert_eq!(
        cholesky
            .coupled_cluster
            .as_ref()
            .and_then(|b| b.factorization.as_ref())
            .expect("factors")
            .kind,
        "cholesky"
    );
}

/// **An open shell.** UCCSD(T) in each spin's own natural orbitals, both
/// spins at one orbital count; the block says so and the pieces add up.
#[test]
fn an_open_shell_runs_unrestricted_with_one_orbital_count() {
    let body = |extra: &str| {
        format!(r#""method":{{"method":"CCSD(T)","basis":"6-31G","frozen_core":1{extra}}}"#)
    };
    let canonical = run(&job(HYDROXYL, 2, &body("")));
    let result = run(&job(HYDROXYL, 2, &body(r#","fno_threshold":1e-3"#)));
    let block = result.coupled_cluster.as_ref().expect("block");
    let open = block.open_shell.as_ref().expect("open shell");
    let fno = block.frozen_natural.as_ref().expect("fno");
    let (kept_beta, virtuals_beta) = (
        fno.kept_beta.expect("beta kept"),
        fno.virtuals_beta.expect("beta virtuals"),
    );
    println!(
        "OH/6-31G: kept α {}/{} β {kept_beta}/{virtuals_beta}; error {:+.3e}, budget {:.2e}",
        fno.kept,
        fno.virtuals,
        result.energy.total - canonical.energy.total,
        fno.error_estimate
    );
    assert_eq!(open.virtuals, [fno.kept, kept_beta]);
    // Five α and four β occupied orbitals: one orbital count for both.
    assert_eq!(5 + fno.kept, 4 + kept_beta);
    assert_eq!(virtuals_beta, fno.virtuals + 1);
    assert!(fno.kept < fno.virtuals);
    let uncorrected = block.ccsd_correlation + block.triples_correction.expect("(T)");
    assert_eq!(
        result.energy.correlation.expect("corr").to_bits(),
        (uncorrected + fno.correction).to_bits()
    );
    assert_eq!(
        truncation_term(&result).to_bits(),
        fno.error_estimate.to_bits()
    );
    assert!((result.energy.total - canonical.energy.total).abs() <= fno.error_estimate);
}

/// `(geometry, multiplicity, job body, error code, what the refusal names)`.
const REFUSED: &[(&str, u32, &str, &str, &str)] = &[
    (
        WATER,
        1,
        r#""method":{"method":"PNO-CCSD","basis":"6-31G","fno_threshold":1e-4}"#,
        "UNSUPPORTED",
        "a pair-natural-orbital method",
    ),
    (
        WATER,
        1,
        r#""method":{"method":"CCSD","basis":"6-31G","fno_threshold":1e-4},"task":{"prop":"gradient"}"#,
        "UNSUPPORTED",
        "frozen natural orbitals",
    ),
    (
        WATER,
        1,
        r#""method":{"method":"CCSD","basis":"6-31G","fno_threshold":1e-4},"task":{"prop":"excitations"}"#,
        "UNSUPPORTED",
        "frozen natural orbitals",
    ),
    (
        WATER,
        1,
        r#""method":{"method":"CCSD(T)","basis":"cc-pV[DT]Z","fno_threshold":1e-4}"#,
        "UNSUPPORTED",
        "on a basis-set ladder",
    ),
    (
        WATER,
        1,
        r#""method":{"method":"CCSD(T)","basis":"cc-pVDZ","fno_threshold":1e-4,"focal_point":{"basis":"cc-pVTZ"}}"#,
        "UNSUPPORTED",
        "in a focal-point composite",
    ),
    (
        WATER,
        1,
        r#""method":{"method":"CCSD","basis":"cc-pVDZ","naf_threshold":1e-2},"engine":{"fock":"df"}"#,
        "UNSUPPORTED",
        "without frozen natural orbitals",
    ),
    (
        WATER,
        1,
        r#""method":{"method":"CCSD","basis":"6-31G","fno_threshold":1e-4,"naf_threshold":1e-2}"#,
        "UNSUPPORTED",
        "without engine.fock = \"df\"",
    ),
    (
        WATER,
        1,
        r#""method":{"method":"CCSD","basis":"6-31G","fno_threshold":1e-4,"naf_threshold":1e-2},"engine":{"cholesky_threshold":1e-6}"#,
        "UNSUPPORTED",
        "without engine.fock = \"df\"",
    ),
    (
        HYDROXYL,
        2,
        r#""method":{"method":"CCSD","basis":"6-31G","fno_threshold":1e-4,"naf_threshold":1e-2}"#,
        "UNSUPPORTED",
        "on an open shell",
    ),
    (
        WATER,
        1,
        r#""method":{"method":"CCSD","basis":"6-31G","fno_threshold":1.5}"#,
        "INVALID_INPUT",
        "method.fno_threshold",
    ),
    (
        WATER,
        1,
        r#""method":{"method":"CCSD","basis":"cc-pVDZ","fno_threshold":1e-4,"naf_threshold":-1.0},"engine":{"fock":"df"}"#,
        "INVALID_INPUT",
        "method.naf_threshold",
    ),
    (
        WATER,
        1,
        r#""method":{"method":"MP2","basis":"6-31G","naf_threshold":1e-2}"#,
        "INVALID_INPUT",
        "method.naf_threshold",
    ),
    (
        WATER,
        1,
        r#""method":{"method":"RHF","basis":"6-31G","fno_threshold":1e-4}"#,
        "INVALID_INPUT",
        "method.fno_threshold",
    ),
    // MP2's own truncation is what it was: a closed shell only, by field.
    (
        HYDROXYL,
        2,
        r#""method":{"method":"MP2","basis":"6-31G","fno_threshold":1e-4}"#,
        "INVALID_INPUT",
        "fno_threshold",
    ),
];

/// **Outside the positive list, by name**, by the run and the plan alike,
/// before a run id exists.
#[test]
fn every_other_combination_is_refused_by_name() {
    for (geom, mult, body, code, names) in REFUSED {
        let spec = job(geom, *mult, body);
        let ctx = Ctx::new();
        let ran = refusal(workflow::execute(&ctx, &spec));
        let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
        assert_eq!(ctx.memory().used(), 0);
        for error in [&ran, &planned] {
            assert_eq!(error.code(), *code, "{names}: {error}");
            assert!(error.to_string().contains(names), "{names}: {error}");
        }
        assert_eq!(ran.to_string(), planned.to_string(), "{names}");
    }
}

/// **The plan, the report and the capabilities document.** A plan prices
/// the full virtual count and says it is an upper bound; a fitted plan is
/// never below the canonical one's storage; the report carries the
/// truncation's paragraph; the capabilities document lists what runs.
#[test]
fn the_plan_the_report_and_the_capabilities_document_state_the_truncation() {
    let body = |extra: &str, engine: &str| {
        format!(
            r#""method":{{"method":"CCSD(T)","basis":"cc-pVDZ","frozen_core":1{extra}}}{engine}"#
        )
    };
    for engine in ["", r#","engine":{"fock":"df"}"#] {
        let canonical = workflow::plan(&job(WATER, 1, &body("", engine)), u64::MAX).expect("plan");
        let truncated = workflow::plan(
            &job(WATER, 1, &body(r#","fno_threshold":1e-4"#, engine)),
            u64::MAX,
        )
        .expect("plan");
        assert_ne!(canonical.run_id, truncated.run_id);
        assert!(truncated.memory.required_bytes >= canonical.memory.required_bytes);
        let CostEstimate::NotYet { not_yet } = &truncated.cost else {
            panic!("a coupled-cluster plan quoted a time");
        };
        assert!(not_yet.contains("frozen natural orbitals"), "{not_yet}");
        assert!(not_yet.contains("upper bound"), "{not_yet}");
        let CostEstimate::NotYet { not_yet } = &canonical.cost else {
            panic!("a coupled-cluster plan quoted a time");
        };
        assert!(!not_yet.contains("frozen natural orbitals"), "{not_yet}");
    }

    let result = run(&job(
        WATER,
        1,
        r#""method":{"method":"CCSD(T)","basis":"6-31G","fno_threshold":1e-3}"#,
    ));
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Frozen natural orbitals"), "{report}");
    assert!(report.contains("ΔE(MP2, FNO)"), "{report}");
    let round_trip: CalcResult =
        serde_json::from_str(&serde_json::to_string(&result).expect("json")).expect("parse");
    assert_eq!(round_trip.coupled_cluster, result.coupled_cluster);

    let document = workflow::capabilities_document().expect("document");
    let block = &document["coupled_cluster"]["frozen_natural_orbitals"];
    assert_eq!(block["error_budget"]["basis"], "heuristic");
    assert_eq!(
        block["error_budget"]["fraction_of_correction"],
        ERROR_FRACTION
    );
    assert_eq!(block["certified_error_bound"], false);
    assert_eq!(block["runs_on"].as_array().expect("list").len(), 4);
}
