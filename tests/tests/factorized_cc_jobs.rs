//! Factorised CCSD and CCSD(T) through the job layer.
//!
//! The methods are validated where they live, in
//! `qemicore_corr::cc::factorized`. What is held here is the wiring: that a
//! coupled-cluster job naming `engine.fock = "df"` or
//! `engine.cholesky_threshold` reaches them with the factors and the mean
//! field its document describes, that what they return is what the result
//! carries, that the size ceiling of these routes is theirs and not the dense
//! one, and that the requests neither route serves are refused by name.
//!
//! # The references
//!
//! - **Direct.** A fitted job is held, to the bit, to the library called on a
//!   density-fitted SCF built here with the job's own resolved settings.
//! - **Dense.** A Cholesky job at a threshold far below the amplitude
//!   convergence is held to the dense job of the same molecule, whose own
//!   references are in `coupled_cluster_jobs.rs`.

use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::cc::factorized::{self, Dimensions, Factors, MeanField};
use qemicore_corr::cc::{self, CcsdSettings};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_scf::rhf;

const WATER: &str =
    "O 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161";

fn job(geom: &str, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

fn water(method: &str, basis: &str, engine: &str) -> JobSpec {
    job(
        WATER,
        &format!(r#""method":{{"method":"{method}","basis":"{basis}"}},"engine":{{{engine}}}"#),
    )
}

/// The molecule a job document's geometry describes, read as the executor
/// reads it.
fn molecule(geom: &str) -> qemicore_mol::Molecule {
    let format = qemicore_mol::io::Format::classify(geom).expect("format");
    qemicore_mol::io::parse(geom, format, 0, 1).expect("molecule")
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
        Ok(result) => result.error.expect("the job was refused"),
    }
}

fn fitted_spec() -> JobSpec {
    water("CCSD(T)", "cc-pVDZ", r#""fock":"df""#)
}

fn fitted_water() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&fitted_spec()))
}

/// **A fitted job is the library called directly.** The density-fitted SCF
/// is rebuilt here from the job's own resolved settings, the correlation
/// integrals are fitted over the set the resolver wrote back, and the
/// factorised CCSD and (T) are called on them with the SCF's orbital
/// energies as the mean field. Every number the job reports is that
/// calculation's, to the bit.
#[test]
fn a_fitted_job_is_the_direct_library_call_bit_for_bit() {
    let result = fitted_water();
    let block = result.coupled_cluster.as_ref().expect("block");
    let factors_block = block.factorization.as_ref().expect("factorization");

    let spec = fitted_spec();
    let resolved = workflow::resolve(&spec).expect("resolved");
    assert_eq!(resolved.spec.engine.fock.as_deref(), Some("df"));
    assert_eq!(
        resolved.spec.engine.auxiliary_correlation.as_deref(),
        Some("cc-pVDZ-RIFIT"),
        "the matched RI set is written back"
    );
    let auxiliary = resolved.correlation_auxiliary.expect("auxiliary");

    let ctx = Ctx::new();
    let mol = molecule(WATER);
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let engine = MdEngine::new();
    let scf = rhf::run_with(&ctx, &mol, &basis, &engine, resolved.scf, None).expect("scf");
    assert_eq!(scf.energy_total.to_bits(), result.energy.scf.to_bits());

    let one = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let overlap = one(OneElectronOperator::Overlap);
    let aux = BasisSet::build(auxiliary, &mol).expect("auxiliary basis");
    let fitted = qemicore_ints::df::fit(&ctx, &basis, &aux).expect("fit");
    let reference = factorized::Reference {
        core_hamiltonian: &core,
        overlap: &overlap,
        factors: Factors::from_fitted(
            &fitted,
            qemicore_corr::Fitting {
                auxiliary,
                n_atoms: mol.atoms.len(),
            },
        ),
        mean_field: MeanField::Canonical {
            orbital_energies: &scf.orbital_energies,
        },
        coefficients: &scf.coefficients,
        alpha: scf.n_occupied,
        beta: scf.n_occupied,
    };
    let singles_doubles =
        factorized::ccsd::run(&ctx, &reference, CcsdSettings::default()).expect("ccsd");
    let triples = factorized::triples::run(&ctx, &reference, &singles_doubles.ccsd).expect("(T)");

    assert_eq!(
        block.ccsd_correlation.to_bits(),
        singles_doubles.ccsd.correlation.to_bits()
    );
    assert_eq!(
        block.triples_correction.map(f64::to_bits),
        Some(triples.triples.correction.to_bits())
    );
    assert_eq!(
        result.energy.correlation.map(f64::to_bits),
        Some(triples.triples.correlation.to_bits())
    );
    assert_eq!(
        result.energy.total.to_bits(),
        (scf.energy_total + triples.triples.correlation).to_bits()
    );
    assert_eq!(block.iterations, singles_doubles.ccsd.iterations);
    assert_eq!(
        block.t1_diagnostic.to_bits(),
        singles_doubles.ccsd.t1_diagnostic.to_bits()
    );

    // The factors, as the method reports them.
    assert_eq!(factors_block.kind, "density_fitting");
    assert_eq!(factors_block.vectors, fitted.naux);
    assert_eq!(factors_block.auxiliary.as_deref(), Some("cc-pVDZ-RIFIT"));
    assert_eq!(factors_block.auxiliary_offered, Some(fitted.naux_offered));
    assert_eq!(factors_block.threshold, None);
    assert_eq!(factors_block.integral_bound, None);
    assert_eq!(
        factors_block.error_estimate.to_bits(),
        triples.factorization.error_estimate.to_bits()
    );
    assert_eq!(factors_block.error_basis, ConfidenceBasis::Heuristic);
    assert_eq!(
        Some(factors_block.error_label.as_str()),
        triples.factorization.error_term().source.as_deref()
    );
    assert!(factors_block.mean_field.contains("the SCF's own"));

    // The reference energy the method returned is the SCF's.
    let deviation = (singles_doubles.ccsd.reference_energy - scf.energy_electronic).abs();
    assert_eq!(
        block.reference_energy_deviation.to_bits(),
        deviation.to_bits()
    );
    assert!(deviation < workflow::coupled_cluster::REFERENCE_ENERGY_TOLERANCE);
    println!(
        "fitted water/cc-pVDZ: E(CCSD) {:.10}  (T) {:.3e}  |E_ref - E_SCF| {deviation:.2e}  \
         N = {}",
        block.ccsd_correlation, triples.triples.correction, fitted.naux
    );
}

/// **The factors' error is in the budget, labelled what it is.** The term
/// the method emitted is among the result's, a heuristic of kind
/// `factorization`, beside the SCF's own fitting term; nothing calibrated is
/// claimed.
#[test]
fn the_factorisation_term_reaches_the_budget_as_a_heuristic() {
    let result = fitted_water();
    let block = result
        .coupled_cluster
        .as_ref()
        .and_then(|cc| cc.factorization.as_ref())
        .expect("factorization");
    let term = result
        .unc
        .terms
        .iter()
        .find(|term| term.source.as_deref() == Some(block.error_label.as_str()))
        .expect("the method's factorisation term");
    assert_eq!(term.kind, TermKind::Factorization);
    assert_eq!(term.basis, ConfidenceBasis::Heuristic);
    assert_eq!(term.plus.to_bits(), block.error_estimate.to_bits());
    assert!(
        block
            .error_label
            .contains("density fitting over cc-pVDZ-RIFIT")
    );
    assert!(
        result
            .unc
            .terms
            .iter()
            .all(|term| term.basis != ConfidenceBasis::Calibrated)
    );
    // The level is the method's, and the SCF's own fit is reported beside it.
    assert_eq!(result.plan.level, "CCSD(T)/cc-pVDZ");
    assert!(
        result.fitting.is_some(),
        "the density-fitted SCF reports its fit"
    );
    assert!(result.correlation.is_none(), "no second-order block");

    let report = qemicore::common::report::markdown::render(result).expect("report");
    assert!(report.contains("Factorised integrals:"), "{report}");
    assert!(
        report.contains("density fitting over `cc-pVDZ-RIFIT`"),
        "{report}"
    );
    assert!(report.contains("basis `heur`"), "{report}");
}

/// **A tight Cholesky job is the dense job.** At a threshold of `1e-10` Eh
/// the vectors reproduce the integrals far below the amplitude convergence,
/// and the job's energies are the dense job's to `1e-9` Eh — through the
/// dense array's decomposition and through the integral-direct one, which
/// holds no `nbf⁴` array at any point.
#[test]
fn a_tight_cholesky_job_equals_the_dense_job() {
    let dense = run(&water("CCSD(T)", "STO-3G", r#""convergence":1e-10"#));
    let dense_block = dense.coupled_cluster.as_ref().expect("block");
    assert!(
        dense_block.factorization.is_none(),
        "a dense job gains no key"
    );
    for (name, engine) in [
        ("array", r#""convergence":1e-10,"cholesky_threshold":1e-10"#),
        (
            "direct",
            r#""convergence":1e-10,"cholesky_threshold":1e-10,"fock":"direct""#,
        ),
    ] {
        let spec = water("CCSD(T)", "STO-3G", engine);
        let result = run(&spec);
        let block = result.coupled_cluster.as_ref().expect("block");
        let factors = block.factorization.as_ref().expect("factorization");
        println!(
            "cholesky ({name}): CCSD {:+.3e}  (T) {:+.3e}  E {:+.3e}  rank {}",
            block.ccsd_correlation - dense_block.ccsd_correlation,
            block.triples_correction.expect("(T)") - dense_block.triples_correction.expect("(T)"),
            result.energy.total - dense.energy.total,
            factors.vectors
        );
        assert!((block.ccsd_correlation - dense_block.ccsd_correlation).abs() < 1e-9);
        assert!(
            (block.triples_correction.expect("(T)") - dense_block.triples_correction.expect("(T)"))
                .abs()
                < 1e-9
        );
        assert!((result.energy.total - dense.energy.total).abs() < 1e-9);
        assert_eq!(factors.kind, "cholesky");
        assert_eq!(factors.threshold, Some(1e-10));
        assert!(factors.residual.expect("residual") <= 1e-10);
        assert!(factors.vectors <= 7 * 8 / 2, "{}", factors.vectors);
        assert!(factors.integral_bound.is_some() && factors.fixed_amplitude_bound.is_some());
        assert_eq!(factors.error_basis, ConfidenceBasis::Heuristic);
        assert!(
            factors.error_label.contains("not a bound"),
            "{}",
            factors.error_label
        );
        // The job-level factorization block still reports the decomposition.
        let reported = result.factorization.as_ref().expect("top-level block");
        assert_eq!(reported.rank, factors.vectors);
        // A different Hamiltonian than the dense job's, and a different job.
        assert_ne!(result.run.id, dense.run.id);
        assert_eq!(
            workflow::plan(&spec, u64::MAX).expect("plan").run_id,
            result.run.id
        );
    }
}

/// Ethane in cc-pVTZ: 144 basis functions, 142 correlated orbitals with the
/// conventional frozen core — above the dense ceiling of 128.
const ETHANE: &str = "C 0.000000 0.000000 0.765000\nC 0.000000 0.000000 -0.765000\nH 0.000000 1.018000 1.157000\nH 0.881600 -0.509000 1.157000\nH -0.881600 -0.509000 1.157000\nH 0.000000 -1.018000 -1.157000\nH -0.881600 0.509000 -1.157000\nH 0.881600 0.509000 -1.157000";

/// **The factorised routes have their own ceiling.** A job the dense route
/// refuses for its orbital count is planned on both factorised routes: the
/// methods' own storage is admitted against their byte ceiling and priced in
/// the plan's memory, with the vector count the route fixes (a fit) or
/// assumes and says it assumes (a decomposition). Nothing here runs the
/// 144-function calculation, which no debug build finishes in a test's time.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one calculation and the assertions on it, read top to bottom"
)]
fn a_job_above_the_dense_ceiling_is_planned_on_the_factorised_routes() {
    let body = |engine: &str| {
        format!(
            r#""method":{{"method":"CCSD(T)","basis":"cc-pVTZ","frozen_core":"conventional"}}{engine}"#
        )
    };
    let dense = workflow::plan(&job(ETHANE, &body("")), u64::MAX).expect_err("dense");
    assert_eq!(dense.code(), "UNSUPPORTED");
    let text = dense.to_string();
    assert!(text.contains("142 correlated orbitals"), "{text}");
    assert!(
        text.contains(&format!("at most {}", cc::MAX_ACTIVE_ORBITALS)),
        "{text}"
    );
    assert!(
        text.contains("engine.cholesky_threshold"),
        "the way out: {text}"
    );

    let (functions, occupied, frozen) = (144, 9, 2);
    let threads = rayon::current_num_threads();
    let diis = CcsdSettings::default().diis_space;
    let priced = |vectors: usize| {
        let shape = Dimensions {
            basis_functions: functions,
            orbitals: functions,
            active_occupied: occupied - frozen,
            virtuals: functions - occupied,
            vectors,
        };
        let singles_doubles =
            factorized::ccsd::workspace_bytes(shape, diis, threads).expect("ccsd bytes");
        let triples = factorized::triples::workspace_bytes(shape, threads).expect("(T) bytes");
        assert!(singles_doubles <= factorized::MAX_WORKSPACE_BYTES);
        assert!(triples <= factorized::MAX_WORKSPACE_BYTES);
        let (o, v) = ((occupied - frozen) as u64, (functions - occupied) as u64);
        let amplitudes = (o * v + o * o * v * v) * 8;
        singles_doubles.max(triples + amplitudes) + (vectors * functions * functions * 8) as u64
    };

    // Density fitting: the vector count is the RI set's, known now.
    let fitted_spec = job(ETHANE, &body(r#","engine":{"fock":"df"}"#));
    let fitted = workflow::plan(&fitted_spec, u64::MAX).expect("the fitted route plans");
    assert_eq!(fitted.plan.level, "CCSD(T)/cc-pVTZ");
    assert_eq!(fitted.basis.functions, functions);
    assert_eq!(fitted.memory.fock, "df");
    let ri = BasisSet::build("cc-pVTZ-RIFIT", &molecule(ETHANE))
        .expect("RI set")
        .n_functions();
    let reference = workflow::plan(
        &job(
            ETHANE,
            r#""method":{"method":"RHF","basis":"cc-pVTZ"},"engine":{"fock":"df"}"#,
        ),
        u64::MAX,
    )
    .expect("reference plan");
    assert_eq!(
        fitted.memory.required_bytes - reference.memory.required_bytes,
        priced(ri),
        "the factorised methods' own reservation and the factors, over {ri} vectors"
    );
    match &fitted.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("factorised CCSD(T)"), "{not_yet}");
            assert!(not_yet.contains("½Nv⁴"), "{not_yet}");
            assert!(
                not_yet.contains(&format!("N = {ri} fitted vectors")),
                "{not_yet}"
            );
            assert!(
                not_yet.contains("o = 7") && not_yet.contains("v = 135"),
                "{not_yet}"
            );
        }
        CostEstimate::Predicted { seconds, .. } => panic!("quoted {seconds} s"),
    }

    // Cholesky on an integral-direct reference: no nbf^4 array anywhere, and
    // a vector count the plan states it assumes.
    let cholesky_spec = job(
        ETHANE,
        &body(r#","engine":{"fock":"direct","cholesky_threshold":1e-5}"#),
    );
    let cholesky = workflow::plan(&cholesky_spec, u64::MAX).expect("the Cholesky route plans");
    assert_eq!(cholesky.memory.fock, "direct");
    let assumed = functions * workflow::coupled_cluster::PLANNED_CHOLESKY_VECTORS_PER_FUNCTION;
    let direct_reference = workflow::plan(
        &job(
            ETHANE,
            r#""method":{"method":"RHF","basis":"cc-pVTZ"},"engine":{"fock":"direct","cholesky_threshold":1e-5}"#,
        ),
        u64::MAX,
    )
    .expect("reference plan");
    assert_eq!(
        cholesky.memory.required_bytes - direct_reference.memory.required_bytes,
        priced(assumed)
    );
    match &cholesky.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(
                not_yet.contains(&format!("N = {assumed} Cholesky vectors assumed")),
                "{not_yet}"
            );
            assert!(
                not_yet.contains("a planning figure and not a bound"),
                "{not_yet}"
            );
        }
        CostEstimate::Predicted { seconds, .. } => panic!("quoted {seconds} s"),
    }
}

/// **The factorised ceiling is enforced before the SCF, and the plan
/// agrees.** Naphthalene in cc-pVTZ with a fitted correlation has 24
/// correlated occupied and 378 virtual orbitals: the `o²v²` arrays the
/// iteration and its DIIS history hold come to several times the byte
/// ceiling, on one thread as on many.
///
/// cc-pVDZ (146 virtuals) was used while the `o·v³` block was stored; since
/// that block went, cc-pVDZ sits within one per cent of the ceiling and its
/// per-thread scratch decides the answer, so the job is refused on eight
/// threads and admitted on seven. The size here is chosen so the thread
/// count cannot, and the margin is asserted below.
#[test]
fn a_fitted_job_above_the_factorised_ceiling_is_refused_before_the_scf() {
    const NAPHTHALENE: &str = "18\nnaphthalene\nC 0.000 0.712 0.000\nC 0.000 -0.712 0.000\nC 1.225 1.400 0.000\nC 1.225 -1.400 0.000\nC -1.225 1.400 0.000\nC -1.225 -1.400 0.000\nC 2.430 0.700 0.000\nC 2.430 -0.700 0.000\nC -2.430 0.700 0.000\nC -2.430 -0.700 0.000\nH 1.230 2.485 0.000\nH 1.230 -2.485 0.000\nH -1.230 2.485 0.000\nH -1.230 -2.485 0.000\nH 3.370 1.240 0.000\nH 3.370 -1.240 0.000\nH -3.370 1.240 0.000\nH -3.370 -1.240 0.000\n";
    let spec = job(
        NAPHTHALENE,
        r#""method":{"method":"CCSD","basis":"cc-pVTZ","frozen_core":"conventional"},"engine":{"fock":"df"}"#,
    );
    // Above the ceiling with no thread scratch at all: on one thread, the
    // least the method ever reserves.
    let mol = molecule(NAPHTHALENE);
    let functions = BasisSet::build("cc-pVTZ", &mol)
        .expect("basis")
        .n_functions();
    let shape = Dimensions {
        basis_functions: functions,
        orbitals: functions,
        active_occupied: 24,
        virtuals: functions - 34,
        vectors: BasisSet::build("cc-pVTZ-RIFIT", &mol)
            .expect("fitting basis")
            .n_functions(),
    };
    assert_eq!(shape.virtuals, 378);
    let least = factorized::ccsd::workspace_bytes(shape, CcsdSettings::default().diis_space, 1)
        .expect("ccsd bytes");
    assert!(
        least > 2 * factorized::MAX_WORKSPACE_BYTES,
        "{least} bytes on one thread"
    );
    let planned = workflow::plan(&spec, u64::MAX).expect_err("above the ceiling");
    assert_eq!(planned.code(), "UNSUPPORTED");
    let text = planned.to_string();
    assert!(text.contains("factorised coupled cluster (CCSD)"), "{text}");
    assert!(
        text.contains("24 correlated occupied and 378 virtual"),
        "{text}"
    );
    assert!(
        text.contains(&format!(
            "at most {} bytes",
            factorized::MAX_WORKSPACE_BYTES
        )),
        "{text}"
    );
    let started = std::time::Instant::now();
    let ran = workflow::execute(&Ctx::new(), &spec).expect("a failed result with its run id");
    assert_eq!(ran.status, Status::Fail);
    assert_eq!(ran.error.as_ref().map(ToString::to_string), Some(text));
    assert!(started.elapsed().as_secs() < 120, "{:?}", started.elapsed());
}

/// **What neither route serves is refused by name**, by the run, the plan
/// and the identity alike: an integral-direct reference with no
/// decomposition behind it, both factorisations at once, a correlation
/// auxiliary basis with no fit, and either route on a pair-natural-orbital
/// method or under EOM-CCSD.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one calculation and the assertions on it, read top to bottom"
)]
fn requests_neither_route_serves_are_refused_by_name() {
    for (method, task, engine, code, names) in [
        (
            "CCSD(T)",
            "",
            r#""fock":"direct""#,
            "UNSUPPORTED",
            vec![
                "coupled cluster (CCSD(T)) with engine.fock = \"direct\"",
                "engine.cholesky_threshold",
            ],
        ),
        (
            "CCSD",
            "",
            r#""fock":"df","cholesky_threshold":1e-6"#,
            "UNSUPPORTED",
            vec![
                "engine.fock = \"df\" and a Cholesky factorization",
                "two factorisations",
            ],
        ),
        (
            "CCSD",
            "",
            r#""auxiliary_correlation":"cc-pVDZ-RIFIT""#,
            "UNSUPPORTED",
            vec!["engine.auxiliary_correlation", "density-fitted route only"],
        ),
        // The pair-natural-orbital methods run from factors only
        // (`pno_jobs.rs`): the dense route is refused by name, and an
        // integral-direct reference without a decomposition as for CCSD.
        (
            "PNO-CCSD(T)",
            "",
            r#""convergence":1e-10"#,
            "UNSUPPORTED",
            vec![
                "coupled cluster (PNO-CCSD(T)) on the dense-integral route",
                "engine.cholesky_threshold",
            ],
        ),
        (
            "PNO-CCSD",
            "",
            r#""fock":"direct""#,
            "UNSUPPORTED",
            vec![
                "coupled cluster (PNO-CCSD) with engine.fock = \"direct\"",
                "engine.cholesky_threshold",
            ],
        ),
        // EOM-CCSD runs on both routes for singlet energies
        // (`factorised_excitation_jobs.rs`); what it does not compute there
        // is refused by name.
        (
            "CCSD",
            r#","task":{"prop":"excitations","excitations":{"spin":"both"}}"#,
            r#""fock":"df""#,
            "UNSUPPORTED",
            vec!["excited states", "triplet states", "engine.fock = \"df\""],
        ),
        (
            "CCSD",
            r#","task":{"prop":"excitations","excitations":{"spectrum":{"shape":"gaussian","fwhm_ev":0.4,"start_ev":5,"end_ev":20,"points":11}}}"#,
            r#""cholesky_threshold":1e-6"#,
            "UNSUPPORTED",
            vec!["excited states", "a spectrum", "engine.cholesky_threshold"],
        ),
        (
            "CCSD",
            "",
            r#""fock":"df","auxiliary_correlation":"def2-universal-JKFIT""#,
            "INVALID_INPUT",
            vec!["not a correlation-fitting set"],
        ),
        (
            "CCSD",
            "",
            r#""cholesky_threshold":0.5"#,
            "INVALID_INPUT",
            vec!["cholesky_threshold"],
        ),
    ] {
        let spec = job(
            WATER,
            &format!(
                r#""method":{{"method":"{method}","basis":"cc-pVDZ"}},"engine":{{{engine}}}{task}"#
            ),
        );
        let ran = refusal(workflow::execute(&Ctx::new(), &spec));
        assert_eq!(ran.code(), code, "{method} {engine}: {ran}");
        let text = ran.to_string();
        for name in names {
            assert!(
                text.contains(name),
                "{method} {engine}: missing {name:?} in {text}"
            );
        }
        let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
        assert_eq!(planned.to_string(), text, "{method} {engine}");
    }
    // A basis with no vendored RI set, and none named.
    let spec = water("CCSD", "STO-3G", r#""fock":"df""#);
    let error = refusal(workflow::execute(&Ctx::new(), &spec));
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(
        error.to_string().contains("engine.auxiliary_correlation"),
        "{error}"
    );
}

/// **Identity.** The route and its controls are in a factorised job's run
/// id; a dense job's document names none of them and is unchanged by their
/// existence (its recorded ids are pinned in `pno_jobs.rs`).
#[test]
fn the_route_is_part_of_the_identity_and_a_dense_job_names_none() {
    let id = |spec: &JobSpec| workflow::plan(spec, u64::MAX).expect("plan").run_id;
    let dense = workflow::plan(&water("CCSD", "cc-pVDZ", ""), u64::MAX).expect("plan");
    assert_eq!(dense.spec.engine.fock.as_deref(), Some("dense"));
    assert_eq!(dense.spec.engine.auxiliary_correlation, None);
    assert_eq!(dense.spec.engine.cholesky_threshold, None);
    let fitted = id(&water("CCSD", "cc-pVDZ", r#""fock":"df""#));
    let named = id(&water(
        "CCSD",
        "cc-pVDZ",
        r#""fock":"df","auxiliary_correlation":"cc-pVDZ-RIFIT""#,
    ));
    let other = id(&water(
        "CCSD",
        "cc-pVDZ",
        r#""fock":"df","auxiliary_correlation":"cc-pVTZ-RIFIT""#,
    ));
    let loose = id(&water("CCSD", "cc-pVDZ", r#""cholesky_threshold":1e-4"#));
    let tight = id(&water("CCSD", "cc-pVDZ", r#""cholesky_threshold":1e-6"#));
    assert_eq!(fitted, named, "the default written out is one job");
    let mut ids = vec![dense.run_id, fitted, other, loose, tight];
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 5, "five different calculations: {ids:?}");
}

/// **The capabilities document** states the two routes, their ceiling and
/// what their error estimate is, from the constants the engine enforces.
#[test]
fn the_capabilities_document_states_the_factorised_routes() {
    let document = workflow::capabilities_document().expect("document");
    let block = &document["coupled_cluster"]["factorised"];
    assert_eq!(block["methods"], serde_json::json!(["CCSD", "CCSD(T)"]));
    assert_eq!(
        block["ceiling"]["max_workspace_bytes"],
        factorized::MAX_WORKSPACE_BYTES
    );
    assert_eq!(
        block["routes"]["cholesky"]["max_threshold_hartree"],
        factorized::MAX_CHOLESKY_THRESHOLD
    );
    assert_eq!(
        block["routes"]["cholesky"]["planned_vectors_per_function"],
        workflow::coupled_cluster::PLANNED_CHOLESKY_VECTORS_PER_FUNCTION
    );
    assert_eq!(block["certified_error_bound"], false);
    assert!(block.get("not_offered_for").is_none(), "{block}");
    assert!(
        block["pno_methods"]["methods"]
            .to_string()
            .contains("PNO-CCSD(T)")
    );
    assert_eq!(
        document["coupled_cluster"]["max_correlated_orbitals"],
        cc::MAX_ACTIVE_ORBITALS
    );
}
