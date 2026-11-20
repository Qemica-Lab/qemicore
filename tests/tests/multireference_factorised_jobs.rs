//! CASSCF, NEVPT2 and CASPT2 from three-index factors through the job layer
//! (no `n⁴` on the default path).
//!
//! The factorised methods are validated where they live, in `qemicore-corr`.
//! What is held here is the wiring: that `engine.fock = "df"` and
//! `engine.cholesky_threshold` reach them with the factors the job
//! describes, that the numbers they return are the numbers the result
//! carries, and that every combination this build cannot answer is refused in
//! words that say so.
//!
//! # The references
//!
//! - **Direct.** The factorised methods called on a reference assembled here
//!   from geometry — the job's own resolved SCF settings, fits over the sets
//!   the job names — must return the job's energy to the bit.
//! - **Dense.** With Cholesky vectors at a threshold far below the
//!   convergence criteria the factorised Hamiltonian is the exact one, so the
//!   job must reproduce the dense job of the same request: a different
//!   implementation of the same method, on integrals held another way.
//! - **Recorded identities.** The run ids of the dense jobs were computed by
//!   a build that predates these routes; they are pinned here.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::active;
use qemicore_corr::casci::Sector;
use qemicore_corr::casscf::{self, factorized};
use qemicore_corr::cc::factorized::Factors;
use qemicore_corr::mrpt::{self, caspt2, factorized as pt};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, df};
use qemicore_scf::rhf;

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
/// Dioxygen at its equilibrium bond length: a triplet ground state.
const O2: &str = "O 0 0 0\nO 0 0 1.2075";
const AMMONIA: &str =
    "N 0 0 0.1173\nH 0 0.9377 -0.2737\nH 0.8121 -0.4689 -0.2737\nH -0.8121 -0.4689 -0.2737";
const JK: &str = "def2-universal-JKFIT";
const RI: &str = "cc-pVDZ-RIFIT";
const CAS44: &str = r#""task":{"active_space":{"electrons":4,"orbitals":4}}"#;
/// CASSCF converged far below the agreement the comparisons ask for.
const TIGHT: &str = r#""energy_tolerance":1e-11,"gradient_tolerance":1e-8"#;

fn job(geom: &str, mult: u32, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom},"mult":{mult}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// A water job in STO-3G in the four-in-four window: seven orbitals.
fn water(method: &str, controls: &str, engine: &str) -> JobSpec {
    water_in("STO-3G", method, controls, engine)
}

/// The same job in another basis. A fit needs one with more symmetric
/// products than the auxiliary set has functions, which a minimal basis has
/// not: the factorised methods refuse such factors by name.
fn water_in(basis: &str, method: &str, controls: &str, engine: &str) -> JobSpec {
    job(
        WATER,
        1,
        &format!(
            r#""method":{{"method":"{method}","basis":"{basis}","multireference":{{{controls}}}}},"engine":{{{engine}}},{CAS44}"#
        ),
    )
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

/// A refusal, wherever it surfaced: before the run id exists it is an `Err`,
/// after it a failed result carrying the error.
fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    }
}

/// The run id: the hash of the canonical document, which exists whether or
/// not the job's size is admitted.
fn id(spec: &JobSpec) -> String {
    workflow::settings::canonical_spec(spec)
        .expect("canonical")
        .content_hash()
        .expect("hash")
        .short()
}

fn canonical(spec: &JobSpec) -> serde_json::Value {
    serde_json::to_value(workflow::settings::canonical_spec(spec).expect("canonical"))
        .expect("json")
}

/// **A fitted CASPT2 job is the factorised methods called directly, to the
/// bit**: a density-fitted SCF, CASSCF in the Hamiltonian fitted over the
/// same Coulomb-and-exchange set, and CASPT2 with its labelled integrals
/// read from the correlation-fitting set the job names.
#[test]
fn a_fitted_job_is_the_factorised_methods_called_directly_to_the_bit() {
    let spec = water_in(
        "cc-pVDZ",
        "CASPT2",
        "",
        &format!(r#""fock":"df","auxiliary_correlation":"{RI}""#),
    );
    let result = run(&spec);

    let ctx = Ctx::new();
    let resolved = workflow::resolve(&spec).expect("resolve");
    let format = qemicore::mol::io::Format::classify(&spec.mol.geom).expect("format");
    let mol = qemicore::mol::io::parse(&spec.mol.geom, format, 0, 1).expect("mol");
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let overlap = one(OneElectronOperator::Overlap);
    // The job's own SCF: density-fitted over the default set.
    let scf = rhf::run(&ctx, &mol, &basis, &engine, resolved.scf).expect("scf");
    let fit = |name: &str| {
        df::fit(
            &ctx,
            &basis,
            &BasisSet::build(name, &mol).expect("auxiliary"),
        )
        .expect("fit")
    };
    let (jk, ri) = (fit(JK), fit(RI));
    let fitting = |auxiliary| qemicore_corr::Fitting {
        auxiliary,
        n_atoms: mol.atoms.len(),
    };
    let reference = factorized::Reference {
        core_hamiltonian: &core,
        overlap: &overlap,
        factors: Factors::from_fitted(&jk, fitting(JK)),
        coefficients: &scf.coefficients,
        electrons: 2 * scf.n_occupied,
        nuclear_repulsion: scf.energy_nuclear,
    };
    let space = active::window(scf.n_occupied, scf.coefficients.cols(), 4, 4).expect("window");
    let sector = Sector { alpha: 2, beta: 2 };
    let optimised = factorized::run(
        &ctx,
        &reference,
        &space,
        sector,
        casscf::Settings::default(),
    )
    .expect("factorised casscf");
    let found = pt::run(
        &ctx,
        &optimised,
        &pt::Reference {
            correlation: Some(Factors::from_fitted(&ri, fitting(RI))),
            ..pt::Reference::from_casscf(&optimised, &reference)
        },
        &mrpt::Settings {
            nevpt2: None,
            caspt2: Some(caspt2::Settings::default()),
        },
    )
    .expect("factorised caspt2");
    let line = found.baseline.entries.last().expect("the CASPT2 line");

    assert_eq!(
        result.energy.total.to_bits(),
        line.energy_total.to_bits(),
        "{} against {}",
        result.energy.total,
        line.energy_total
    );
    assert_eq!(result.energy.scf.to_bits(), scf.energy_total.to_bits());
    let block = result.multireference.as_ref().expect("block");
    let detail = block.casscf.as_ref().expect("casscf");
    assert_eq!(
        detail.energy_total.to_bits(),
        optimised.energy_total.to_bits()
    );
    assert_eq!(detail.iterations, optimised.iterations);
    assert_eq!(block.baseline.len(), found.baseline.entries.len());
    assert_eq!(
        block
            .perturbation
            .as_ref()
            .expect("perturbation")
            .evaluation,
        Some("factored".into())
    );
    // No array was symmetrised: there is none to symmetrise.
    assert!(block.integral_symmetry.is_none());

    // The factors, as the result states them: the two sets, their sizes and
    // their heuristics under the methods' own labels.
    let factors = block.factorization.as_ref().expect("factorization");
    assert_eq!(factors.mean_field.kind, "density_fitting");
    assert_eq!(factors.mean_field.auxiliary.as_deref(), Some(JK));
    assert_eq!(factors.mean_field.vectors, jk.naux);
    assert_eq!(factors.mean_field.error_basis, ConfidenceBasis::Heuristic);
    assert_eq!(
        factors.mean_field.error_estimate.to_bits(),
        optimised.factorization.error_estimate.to_bits()
    );
    let second = factors.correlation.as_ref().expect("the second set");
    assert_eq!(second.auxiliary.as_deref(), Some(RI));
    assert_eq!(second.vectors, ri.naux);
    assert!(block.reference_energy_deviation <= factors.reference_energy_tolerance);
    assert!(block.reference_energy_deviation < 1e-8);

    // Both sets are terms of the budget, heuristics both, and the SCF's own
    // fit beside them.
    let terms: Vec<_> = result
        .unc
        .terms
        .iter()
        .filter(|term| term.kind == TermKind::Factorization)
        .collect();
    assert!(terms.len() >= 2, "{:?}", result.unc.terms);
    assert!(
        terms
            .iter()
            .all(|term| term.basis == ConfidenceBasis::Heuristic)
    );
    for name in [JK, RI] {
        assert!(
            terms
                .iter()
                .any(|term| term.source.as_deref().is_some_and(|s| s.contains(name))),
            "{name}: {terms:?}"
        );
    }
    // The fitted Hamiltonian is not the exact one, and is close to it: the
    // dense job of the same request, within what a fit budgets per atom.
    let dense = run(&water_in("cc-pVDZ", "CASPT2", "", ""));
    let difference = (result.energy.total - dense.energy.total).abs();
    assert!(
        difference > 1e-9 && difference < 3.0 * qemicore_corr::mp2::RI_ERROR_PER_ATOM,
        "{difference:e}"
    );
    assert_eq!(ctx.memory().used(), 0);
}

/// **With Cholesky vectors far below the convergence criteria the factorised
/// job is the dense job**: CASSCF, NEVPT2 in both contractions and CASPT2 to
/// `1e-9` Hartree, from a different implementation that never forms the
/// array the dense one transforms.
#[test]
fn a_tight_cholesky_job_is_the_dense_job() {
    for (method, controls) in [
        ("CASSCF", TIGHT.to_owned()),
        ("NEVPT2", TIGHT.to_owned()),
        ("NEVPT2", format!(r#"{TIGHT},"contraction":"pc""#)),
        ("CASPT2", TIGHT.to_owned()),
    ] {
        let dense = run(&water(method, &controls, ""));
        let factorised = run(&water(method, &controls, r#""cholesky_threshold":1e-11"#));
        let difference = (factorised.energy.total - dense.energy.total).abs();
        assert!(
            difference < 1e-9,
            "{method} {controls}: {} against {}, {difference:e}",
            factorised.energy.total,
            dense.energy.total
        );
        // The same reference, the same table shape and the same label.
        assert_eq!(
            factorised.energy.scf.to_bits(),
            dense.energy.scf.to_bits(),
            "{method}"
        );
        let (a, b) = (
            factorised.multireference.as_ref().expect("block"),
            dense.multireference.as_ref().expect("block"),
        );
        assert_eq!(a.reported, b.reported);
        assert_eq!(a.baseline.len(), b.baseline.len());
        for (x, y) in a.baseline.iter().zip(&b.baseline) {
            assert_eq!(x.method, y.method);
            assert!(
                (x.total - y.total).abs() < 1e-9,
                "{}: {}",
                x.method,
                x.total
            );
        }
        let factors = a.factorization.as_ref().expect("factorization");
        assert_eq!(factors.mean_field.kind, "cholesky");
        assert_eq!(factors.mean_field.threshold, Some(1e-11));
        assert!(factors.mean_field.residual.expect("residual") <= 1e-11);
        assert!(factors.correlation.is_none());
        assert!(b.factorization.is_none());
        // The Cholesky block the job always wrote for a factorisation.
        assert!(factorised.factorization.is_some());
    }
}

/// **An open shell runs on the Cholesky route from its ROHF orbitals**, and
/// with tight vectors reproduces the dense job: the reference check of a
/// restricted open-shell determinant in the factorised Hamiltonian, and the
/// high-spin sector, through the factorised CASSCF.
#[test]
fn an_open_shell_cholesky_job_is_the_dense_job() {
    let triplet = |engine: &str| {
        job(
            O2,
            3,
            &format!(
                r#""method":{{"method":"CASSCF","basis":"STO-3G","multireference":{{{TIGHT}}}}},"engine":{{{engine}}},"task":{{"active_space":{{"electrons":6,"orbitals":4}}}}"#
            ),
        )
    };
    let dense = run(&triplet(""));
    let factorised = run(&triplet(r#""cholesky_threshold":1e-11"#));
    let difference = (factorised.energy.total - dense.energy.total).abs();
    assert!(difference < 1e-9, "{difference:e}");
    let block = factorised.multireference.as_ref().expect("block");
    assert_eq!((block.space.alpha, block.space.beta), (4, 2));
    assert!((block.casscf.as_ref().expect("casscf").spin_squared - 2.0).abs() < 1e-8);
    assert!(block.reference_energy_deviation < 1e-8);
}

/// **A coarse decomposition is the calculation it says it is**: the energy
/// moves with the threshold by less than the term the budget carries for it,
/// and the reference check allows what the factorisation was asked to do.
#[test]
fn a_coarse_cholesky_job_carries_its_error_in_the_budget() {
    let dense = run(&water("NEVPT2", "", ""));
    let coarse = run(&water("NEVPT2", "", r#""cholesky_threshold":1e-4"#));
    let difference = (coarse.energy.total - dense.energy.total).abs();
    let term = coarse
        .unc
        .terms
        .iter()
        .find(|term| {
            term.kind == TermKind::Factorization
                && term
                    .source
                    .as_deref()
                    .is_some_and(|s| s.contains("Cholesky"))
        })
        .expect("the factorisation term");
    assert_eq!(term.basis, ConfidenceBasis::Heuristic);
    assert!(
        difference > 1e-10 && difference <= term.plus,
        "{difference:e} against {:e}",
        term.plus
    );
    let block = coarse.multireference.as_ref().expect("block");
    let factors = block.factorization.as_ref().expect("factorization");
    assert!(block.reference_energy_deviation <= factors.reference_energy_tolerance);
    assert!(factors.reference_energy_tolerance > 1e-6);
    assert_eq!(
        factors.mean_field.error_label,
        term.source.clone().unwrap_or_default()
    );
}

/// **A job the dense route refuses for size is planned on a factorised
/// one.** Ammonia in cc-pVQZ has 145 functions, above the dense form's
/// orbital ceiling; the fitted route is admitted by its own storage and
/// priced, with the time declined.
#[test]
fn a_job_above_the_dense_ceiling_is_planned_on_a_factorised_route() {
    let ammonia = |engine: &str| {
        job(
            AMMONIA,
            1,
            &format!(
                r#""method":{{"method":"CASPT2","basis":"cc-pVQZ","frozen_core":1}},"engine":{{{engine}}},{CAS44}"#
            ),
        )
    };
    match workflow::plan(&ammonia(""), u64::MAX).expect_err("the dense ceiling") {
        QError::Unsupported { what, hint } => {
            assert!(what.contains("145 orbitals"), "{what}");
            let hint = hint.expect("hint");
            assert!(hint.contains("engine.fock"), "{hint}");
            assert!(hint.contains("engine.cholesky_threshold"), "{hint}");
        }
        other => panic!("{other}"),
    }
    let dense_ceiling = casscf::MAX_ORBITALS;
    for (engine, fock) in [
        (r#""fock":"df""#, "df"),
        (r#""fock":"direct","cholesky_threshold":1e-6"#, "direct"),
    ] {
        let plan = workflow::plan(&ammonia(engine), u64::MAX).expect(engine);
        assert_eq!(plan.basis.functions, 145);
        assert!(plan.basis.functions > dense_ceiling);
        assert_eq!(plan.memory.fock, fock);
        assert!(plan.memory.required_bytes > 0);
        // No n⁴ array is priced: the dense figure is 8·145⁴ bytes.
        assert!(plan.memory.required_bytes < plan.memory.dense_bytes);
        match &plan.cost {
            CostEstimate::NotYet { not_yet } => {
                assert!(not_yet.contains("factorised CASPT2"), "{not_yet}");
                assert!(not_yet.contains("vectors"), "{not_yet}");
            }
            CostEstimate::Predicted { seconds, .. } => panic!("quoted {seconds} s"),
        }
    }
}

/// **A diffuse basis runs on the fitted route with no matched RI set.**
/// Water in aug-cc-pVDZ has no correlation-fitting set vendored; the
/// mean-field set serves both, so the job runs, and nothing is symmetrised.
#[test]
fn a_fitted_job_in_a_diffuse_basis_runs_with_one_set() {
    let spec = job(
        WATER,
        1,
        &format!(
            r#""method":{{"method":"CASSCF","basis":"aug-cc-pVDZ","frozen_core":1}},"engine":{{"fock":"df"}},{CAS44}"#
        ),
    );
    let result = run(&spec);
    let block = result.multireference.as_ref().expect("block");
    assert_eq!(block.space.orbitals, 4);
    assert!(result.energy.total < result.energy.scf);
    assert!(block.integral_symmetry.is_none());
    let factors = block.factorization.as_ref().expect("factorization");
    assert_eq!(factors.mean_field.auxiliary.as_deref(), Some(JK));
    assert!(factors.correlation.is_none());
    assert!(block.reference_energy_deviation < 1e-6);
    assert!(result.fitting.is_some(), "the SCF's own fit is reported");
}

/// **A correlation-fitting set is never the mean-field set**, and every
/// other combination the routes do not serve is refused by name from every
/// entry point.
#[test]
fn what_the_factorised_routes_do_not_serve_is_refused_by_name() {
    for (method, controls, engine, space, needle, invalid) in [
        (
            "CASSCF",
            "",
            format!(r#""fock":"df","auxiliary":"{RI}""#),
            "",
            "correlation-fitting set",
            false,
        ),
        (
            "CASPT2",
            "",
            r#""fock":"df","auxiliary":"cc-pVTZ-RIFIT""#.to_owned(),
            "",
            "by name",
            false,
        ),
        // Selected CI reads one set of factors and cannot tell a
        // correlation-fitting set from a Coulomb-and-exchange one.
        (
            "SCI",
            "",
            format!(r#""fock":"df","auxiliary":"{RI}""#),
            "",
            "correlation-fitting set",
            false,
        ),
        (
            "SCI",
            "",
            format!(r#""fock":"df","auxiliary_correlation":"{RI}""#),
            "",
            "engine.auxiliary_correlation",
            true,
        ),
        (
            "NEVPT2",
            "",
            r#""fock":"direct""#.to_owned(),
            "",
            "engine.cholesky_threshold",
            false,
        ),
        (
            "NEVPT2",
            "",
            r#""fock":"df","cholesky_threshold":1e-6"#.to_owned(),
            "",
            "two factorisations",
            false,
        ),
        (
            "NEVPT2",
            "",
            format!(r#""auxiliary_correlation":"{RI}""#),
            "",
            "engine.fock",
            false,
        ),
        (
            "CASSCF",
            "",
            format!(r#""fock":"df","auxiliary_correlation":"{RI}""#),
            "",
            "engine.auxiliary_correlation",
            true,
        ),
        (
            "CASPT2",
            r#""evaluation":"frame""#,
            r#""cholesky_threshold":1e-6"#.to_owned(),
            "",
            "frame",
            false,
        ),
        (
            "CASSCF",
            "",
            r#""fock":"df""#.to_owned(),
            r#","selection":"natural""#,
            "natural",
            false,
        ),
        (
            "CASSCF",
            "",
            r#""cholesky_threshold":0.5"#.to_owned(),
            "",
            "engine.cholesky_threshold",
            true,
        ),
    ] {
        let spec = job(
            WATER,
            1,
            &format!(
                r#""method":{{"method":"{method}","basis":"STO-3G","multireference":{{{controls}}}}},"engine":{{{engine}}},"task":{{"active_space":{{"electrons":4,"orbitals":4{space}}}}}"#
            ),
        );
        let label = format!("{method} {engine} {controls} {space}");
        let errors = [
            refusal(workflow::execute(&Ctx::new(), &spec)),
            workflow::plan(&spec, u64::MAX).expect_err(&label),
            workflow::settings::canonical_spec(&spec).expect_err(&label),
        ];
        for error in errors {
            let text = error.to_string();
            match (&error, invalid) {
                (QError::Unsupported { hint, .. }, false) => {
                    let hint = hint.clone().unwrap_or_default();
                    assert!(
                        text.contains(needle) || hint.contains(needle),
                        "{label}: {text} / {hint}"
                    );
                    assert!(text.contains(method), "{label}: {text}");
                }
                (QError::InvalidInput { field, .. }, true) => {
                    assert_eq!(field, needle, "{label}: {text}");
                }
                _ => panic!("{label}: {text}"),
            }
        }
    }
}

/// **A fit with more vectors than the basis has products is refused before
/// the SCF, from the counts**: water in a minimal basis has 28 symmetric
/// products and the fitting set more functions than that, which the
/// factorised methods would refuse as linearly dependent factors.
#[test]
fn a_fit_larger_than_the_integrals_it_stands_for_is_refused_from_the_counts() {
    let spec = water("CASSCF", "", r#""fock":"df""#);
    let errors = [
        refusal(workflow::execute(&Ctx::new(), &spec)),
        workflow::plan(&spec, u64::MAX).expect_err("plan"),
    ];
    for error in errors {
        match error {
            QError::Unsupported { what, hint } => {
                assert!(what.contains("28 symmetric products"), "{what}");
                assert!(what.contains("CASSCF"), "{what}");
                assert!(hint.expect("hint").contains("dense route"));
            }
            other => panic!("{other}"),
        }
    }
}

/// **Identity.** A dense job keeps the run id it had before these routes
/// existed and gains no key; a factorised one differs from it and from every
/// other, by the route, the threshold and the sets.
#[test]
fn dense_run_ids_are_unchanged_and_the_route_is_part_of_the_identity() {
    // Recorded with a build that predates the factorised routes.
    for (method, controls, recorded) in [
        ("CASSCF", "", "f28169e0"),
        ("NEVPT2", "", "9852dee5"),
        ("NEVPT2", r#""contraction":"pc""#, "4dd4cd75"),
        ("CASPT2", "", "c6f4cbf4"),
        ("SCI", "", "de1305c3"),
    ] {
        let spec = water(method, controls, "");
        assert_eq!(id(&spec), recorded, "{method} {controls}");
        assert_eq!(
            workflow::plan(&spec, u64::MAX).expect("plan").run_id,
            recorded
        );
        let document = canonical(&spec);
        assert!(document["engine"].get("auxiliary_correlation").is_none());
        assert!(document["engine"].get("cholesky_threshold").is_none());
        assert_eq!(document["engine"]["fock"], "dense");
        // A default spelled out is the default.
        assert_eq!(id(&water(method, controls, r#""fock":"dense""#)), recorded);
    }
    let dense = id(&water("NEVPT2", "", ""));
    let fitted = id(&water("NEVPT2", "", r#""fock":"df""#));
    let split = id(&water(
        "NEVPT2",
        "",
        &format!(r#""fock":"df","auxiliary_correlation":"{RI}""#),
    ));
    let cholesky = id(&water("NEVPT2", "", r#""cholesky_threshold":1e-6"#));
    let tighter = id(&water("NEVPT2", "", r#""cholesky_threshold":1e-8"#));
    let direct = id(&water(
        "NEVPT2",
        "",
        r#""fock":"direct","cholesky_threshold":1e-6"#,
    ));
    let all = [&dense, &fitted, &split, &cholesky, &tighter, &direct];
    for (i, a) in all.iter().enumerate() {
        for b in &all[i + 1..] {
            assert_ne!(a, b);
        }
    }
    // The default set spelled out is the default; a second set is written
    // back only when named.
    assert_eq!(
        id(&water(
            "NEVPT2",
            "",
            &format!(r#""fock":"df","auxiliary":"{JK}""#)
        )),
        fitted
    );
    let document = canonical(&water("NEVPT2", "", r#""fock":"df""#));
    assert_eq!(document["engine"]["auxiliary"], JK);
    assert!(document["engine"].get("auxiliary_correlation").is_none());
    let document = canonical(&water(
        "NEVPT2",
        "",
        r#""fock":"df","auxiliary_correlation":"cc-pvdz-rifit""#,
    ));
    assert_eq!(document["engine"]["auxiliary_correlation"], RI);
}

/// **The block round-trips, and the documents say what the routes are.**
#[test]
fn the_block_round_trips_and_the_capabilities_state_the_routes() {
    let result = run(&water("CASSCF", "", r#""cholesky_threshold":1e-8"#));
    let json = serde_json::to_string(&result).expect("json");
    let back: CalcResult = serde_json::from_str(&json).expect("round trip");
    assert_eq!(back.multireference, result.multireference);
    let value: serde_json::Value = serde_json::from_str(&json).expect("value");
    assert_eq!(
        value["multireference"]["factorization"]["mean_field"]["kind"],
        "cholesky"
    );
    // A dense result carries no such key.
    let dense = serde_json::to_value(run(&water("CASSCF", "", ""))).expect("json");
    assert!(dense["multireference"].get("factorization").is_none());

    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Cholesky"), "{report}");

    let document = workflow::capabilities_document().expect("capabilities");
    let factorised = &document["multireference"]["factorised"];
    assert_eq!(
        factorised["methods"],
        serde_json::json!(["CASSCF", "NEVPT2", "CASPT2", "SCI"])
    );
    assert_eq!(
        factorised["ceiling"]["max_workspace_bytes"],
        factorized::MAX_WORKSPACE_BYTES
    );
    assert_eq!(
        factorised["routes"]["density_fitting"]["correlation_set_as_mean_field"]["refused"],
        true
    );
    assert_eq!(
        factorised["routes"]["cholesky"]["max_threshold_hartree"],
        qemicore_corr::cc::factorized::MAX_CHOLESKY_THRESHOLD
    );
}
