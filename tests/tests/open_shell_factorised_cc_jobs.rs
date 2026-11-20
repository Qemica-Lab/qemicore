//! Open-shell CCSD and CCSD(T) from three-index factors through the job
//! layer: `engine.fock = "df"` and `engine.cholesky_threshold` on a
//! UHF-referenced job.
//!
//! The methods are validated where they live
//! (`qemicore_corr::cc::unrestricted::factorized`: against the dense
//! unrestricted methods and PySCF). What is held here is the wiring:
//!
//! - **The library, to the bit.** A fitted job is the factorised UCCSD and
//!   `(T)` called on a density-fitted UHF built here from the job's own
//!   resolved settings, with the UHF orbital energies as the mean field; a
//!   Cholesky job is the same calls on the vectors of the array the exact
//!   SCF ran on.
//! - **The dense job.** A Cholesky job at a threshold far below the
//!   amplitude convergence is the dense open-shell job, from the array and
//!   integral-directly.
//! - **The ceiling.** A job above the dense unrestricted ceiling of
//!   correlated orbitals is planned from factors and refused over the
//!   dense array.
//! - **Refusals**, by name: everything but the energy.
//! - **Identity.** Dense open-shell run ids recorded before the route
//!   existed are unchanged.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::ConfidenceBasis;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::CalcResult;
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::cc::CcsdSettings;
use qemicore_corr::cc::factorized::Factors;
use qemicore_corr::cc::unrestricted::factorized::{self, MeanField};
use qemicore_corr::cc::unrestricted::{self, SpinOrbitals};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::Molecule;
use qemicore_scf::{ScfSettings, uhf};
use qemicore_tensor::dense::Matrix;

/// The hydroxyl radical.
const OH: &str = "O 0 0 0\nH 0 0 0.97";
/// The lithium atom: three electrons, the smallest system with a triple.
const LI: &str = "Li 0 0 0";

fn job(geom: &str, mult: u32, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom},"mult":{mult}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// A doublet job converged as tightly as the direct references are.
fn doublet(geom: &str, method: &str, basis: &str, members: &str, engine: &str) -> JobSpec {
    job(
        geom,
        2,
        &format!(
            r#""method":{{"method":"{method}","basis":"{basis}"{members}}},"engine":{{"convergence":1e-10{engine}}}"#
        ),
    )
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("a refusal"),
    }
}

fn molecule(geom: &str, mult: u32) -> Molecule {
    let format = qemicore_mol::io::Format::classify(geom).expect("format");
    qemicore_mol::io::parse(geom, format, 0, mult).expect("molecule")
}

fn one_electron(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> (Matrix<f64>, Matrix<f64>) {
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(ctx, mol, basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    (
        one(OneElectronOperator::Kinetic)
            .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
            .expect("core Hamiltonian"),
        one(OneElectronOperator::Overlap),
    )
}

/// The factorised reference of a UHF determinant with its own orbital
/// energies as the mean field: what the job layer hands the method.
fn canonical<'a>(
    core: &'a Matrix<f64>,
    overlap: &'a Matrix<f64>,
    factors: Factors<'a>,
    scf: &'a uhf::UhfResult,
) -> factorized::Reference<'a> {
    factorized::Reference {
        core_hamiltonian: core,
        overlap,
        factors,
        mean_field: MeanField::Canonical {
            orbital_energies: [&scf.alpha.orbital_energies, &scf.beta.orbital_energies],
        },
        alpha: SpinOrbitals {
            coefficients: &scf.alpha.coefficients,
            occupied: scf.alpha.n_occupied,
        },
        beta: SpinOrbitals {
            coefficients: &scf.beta.coefficients,
            occupied: scf.beta.n_occupied,
        },
    }
}

/// **A fitted open-shell job is the library called directly, to the bit.**
/// The density-fitted UHF is rebuilt here from the job's resolved settings,
/// the correlation integrals fitted over the RI set the resolver wrote
/// back, and the factorised UCCSD and `(T)` called with the UHF orbital
/// energies as the mean field, one frozen core orbital of each spin.
#[test]
fn a_fitted_open_shell_job_is_the_direct_library_call_bit_for_bit() {
    for (name, geom, level) in [("Li", LI, "CCSD(T)"), ("OH", OH, "CCSD")] {
        let frozen = usize::from(name == "OH");
        let spec = doublet(
            geom,
            level,
            "cc-pVDZ",
            &format!(r#","frozen_core":{frozen}"#),
            r#","fock":"df""#,
        );
        let result = run(&spec);
        assert_eq!(result.plan.level, format!("{level}/cc-pVDZ"));
        let block = result.coupled_cluster.as_ref().expect("block");
        let open = block.open_shell.as_ref().expect("open-shell block");
        let factors_block = block.factorization.as_ref().expect("factorization");

        let resolved = workflow::resolve(&spec).expect("resolved");
        assert_eq!(resolved.spec.engine.fock.as_deref(), Some("df"));
        assert_eq!(
            resolved.spec.engine.auxiliary_correlation.as_deref(),
            Some("cc-pVDZ-RIFIT"),
            "the matched RI set is written back"
        );
        let auxiliary = resolved.correlation_auxiliary.expect("auxiliary");
        let ctx = Ctx::new();
        let mol = molecule(geom, 2);
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let scf =
            uhf::run_with(&ctx, &mol, &basis, &MdEngine::new(), resolved.scf, None).expect("uhf");
        assert_eq!(scf.energy_total.to_bits(), result.energy.scf.to_bits());
        let (core, overlap) = one_electron(&ctx, &mol, &basis);
        let aux = BasisSet::build(auxiliary, &mol).expect("auxiliary basis");
        let fitted = qemicore_ints::df::fit(&ctx, &basis, &aux).expect("fit");
        let reference = canonical(
            &core,
            &overlap,
            Factors::from_fitted(
                &fitted,
                qemicore_corr::Fitting {
                    auxiliary,
                    n_atoms: mol.atoms.len(),
                },
            ),
            &scf,
        );
        let settings = CcsdSettings {
            frozen_core: (frozen > 0).then_some(frozen),
            ..CcsdSettings::default()
        };
        let singles_doubles = factorized::ccsd::run(&ctx, &reference, settings).expect("UCCSD");
        assert_eq!(
            block.ccsd_correlation.to_bits(),
            singles_doubles.ccsd.correlation.to_bits(),
            "{name}"
        );
        assert_eq!(block.iterations, singles_doubles.ccsd.iterations);
        assert_eq!(block.frozen_core, frozen);
        let (correlation, measured) = if level == "CCSD(T)" {
            let triples =
                factorized::triples::run(&ctx, &reference, &singles_doubles.ccsd).expect("(T)");
            assert_eq!(
                block.triples_correction.map(f64::to_bits),
                Some(triples.triples.correction.to_bits())
            );
            let by_case: f64 = open.triples_by_spin_case.iter().map(|c| c.correction).sum();
            assert!((by_case - triples.triples.correction).abs() < 1e-14);
            (triples.triples.correlation, triples.factorization)
        } else {
            assert!(block.triples_correction.is_none());
            (
                singles_doubles.ccsd.correlation,
                singles_doubles.factorization.clone(),
            )
        };
        assert_eq!(
            result.energy.correlation.map(f64::to_bits),
            Some(correlation.to_bits())
        );
        assert_eq!(
            result.energy.total.to_bits(),
            (scf.energy_total + correlation).to_bits()
        );

        // The blocks: the UHF reference, the factors and their mean field.
        assert_eq!(open.reference, "UHF");
        assert!(open.semicanonical.is_none());
        assert_eq!(open.active_occupied, singles_doubles.ccsd.active_occupied);
        assert_eq!(open.virtuals, singles_doubles.ccsd.virtuals);
        assert_eq!(
            open.s_squared_reference.to_bits(),
            singles_doubles.ccsd.s_squared_reference.to_bits()
        );
        assert_eq!(factors_block.kind, "density_fitting");
        assert_eq!(factors_block.vectors, fitted.naux);
        assert_eq!(factors_block.auxiliary.as_deref(), Some("cc-pVDZ-RIFIT"));
        assert_eq!(
            factors_block.error_estimate.to_bits(),
            measured.error_estimate.to_bits()
        );
        assert_eq!(factors_block.error_basis, ConfidenceBasis::Heuristic);
        assert!(
            factors_block.mean_field.contains("UHF orbital energies"),
            "{}",
            factors_block.mean_field
        );
        let deviation = (singles_doubles.ccsd.reference_energy - scf.energy_electronic).abs();
        assert_eq!(
            block.reference_energy_deviation.to_bits(),
            deviation.to_bits()
        );
        assert!(deviation < workflow::coupled_cluster::REFERENCE_ENERGY_TOLERANCE);
        println!(
            "fitted {name}/cc-pVDZ {level}: E(CCSD) {:.10}  |E_ref - E_SCF| {deviation:.2e}  N = {}",
            block.ccsd_correlation, fitted.naux
        );
    }
}

/// **A Cholesky open-shell job is the library on the vectors of the SCF's
/// array, to the bit, and at a tight threshold the dense job** — from the
/// array and integral-directly.
#[test]
fn a_cholesky_open_shell_job_is_the_library_call_and_the_dense_job_in_the_limit() {
    let dense = run(&doublet(OH, "CCSD(T)", "STO-3G", "", ""));
    let dense_block = dense.coupled_cluster.as_ref().expect("block");
    assert!(
        dense_block.factorization.is_none(),
        "a dense job gains no key"
    );
    for (name, engine) in [
        ("array", r#","cholesky_threshold":1e-10"#),
        ("direct", r#","cholesky_threshold":1e-10,"fock":"direct""#),
    ] {
        let spec = doublet(OH, "CCSD(T)", "STO-3G", "", engine);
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
        assert!(factors.vectors <= 6 * 7 / 2, "{}", factors.vectors);
        assert_eq!(block.open_shell.as_ref().expect("open").reference, "UHF");
        // Another Hamiltonian than the dense job's, and another job.
        assert_ne!(result.run.id, dense.run.id);
        assert_eq!(
            workflow::plan(&spec, u64::MAX).expect("plan").run_id,
            result.run.id
        );
    }

    // The array route, to the bit: the exact UHF with its integrals kept,
    // the array decomposed at the job's threshold, the same two calls.
    let threshold = 1e-6;
    let spec = doublet(OH, "CCSD(T)", "6-31G", "", r#","cholesky_threshold":1e-6"#);
    let result = run(&spec);
    let block = result.coupled_cluster.as_ref().expect("block");
    let resolved = workflow::resolve(&spec).expect("resolved");
    let ctx = Ctx::new();
    let mol = molecule(OH, 2);
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let engine = MdEngine::new();
    let scf = uhf::run_with(
        &ctx,
        &mol,
        &basis,
        &engine,
        ScfSettings {
            keep_integrals: true,
            ..resolved.scf
        },
        None,
    )
    .expect("uhf");
    assert_eq!(scf.energy_total.to_bits(), result.energy.scf.to_bits());
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("integrals");
    let vectors = qemicore_ints::cholesky::decompose(&ctx, &eri, basis.n_functions(), threshold)
        .expect("cholesky");
    let (core, overlap) = one_electron(&ctx, &mol, &basis);
    let reference = canonical(
        &core,
        &overlap,
        Factors::from_cholesky(&vectors, threshold),
        &scf,
    );
    let singles_doubles =
        factorized::ccsd::run(&ctx, &reference, CcsdSettings::default()).expect("UCCSD");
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
        result.energy.total.to_bits(),
        (scf.energy_total + triples.triples.correlation).to_bits()
    );
    let factors = block.factorization.as_ref().expect("factorization");
    assert_eq!(factors.vectors, triples.factorization.vectors);
    assert_eq!(
        factors.error_estimate.to_bits(),
        triples.factorization.error_estimate.to_bits()
    );
    println!(
        "cholesky OH/6-31G at 1e-6: rank {}, E(CCSD) {:.10}, (T) {:.3e}",
        factors.vectors, block.ccsd_correlation, triples.triples.correction
    );
}

/// **The ceiling of the factorised route is its own.** Triplet dioxygen in
/// cc-pVQZ has 110 basis functions, above the 96 correlated orbitals of one
/// spin the dense unrestricted form accepts: refused over the dense array,
/// planned from factors, priced by the factorised methods' reservations.
#[test]
fn a_job_above_the_dense_open_shell_ceiling_is_planned_from_factors() {
    let oxygen = |engine: &str| {
        job(
            "O 0 0 0\nO 0 0 1.21",
            3,
            &format!(r#""method":{{"method":"CCSD(T)","basis":"cc-pVQZ"}}{engine}"#),
        )
    };
    let dense = workflow::plan(&oxygen(""), u64::MAX).expect_err("the dense ceiling");
    assert_eq!(dense.code(), "UNSUPPORTED", "{dense}");
    let text = dense.to_string();
    assert!(
        text.contains("110 correlated orbitals of each spin"),
        "{text}"
    );
    assert!(
        text.contains("engine.fock to \"df\"") && text.contains("engine.cholesky_threshold"),
        "the refusal names the routes that have no such ceiling: {text}"
    );

    let spec = oxygen(r#","engine":{"fock":"df"}"#);
    let plan = workflow::plan(&spec, u64::MAX).expect("planned from factors");
    assert_eq!(plan.plan.level, "CCSD(T)/cc-pVQZ");
    let resolved = workflow::resolve(&spec).expect("resolved");
    let mol = molecule("O 0 0 0\nO 0 0 1.21", 3);
    let auxiliary = resolved.correlation_auxiliary.expect("auxiliary");
    let vectors = BasisSet::build(auxiliary, &mol)
        .expect("auxiliary basis")
        .n_functions();
    // 9 alpha and 7 beta electrons, two frozen core orbitals of each spin
    // by the resolver's default or none: read from the plan's own counts.
    let frozen = resolved.frozen_core;
    let shape = factorized::Dimensions {
        basis_functions: 110,
        orbitals: 110,
        active_occupied: [9 - frozen, 7 - frozen],
        virtuals: [101, 103],
        vectors,
    };
    let threads = rayon::current_num_threads();
    let singles_doubles =
        factorized::ccsd::workspace_bytes(shape, CcsdSettings::default().diis_space, threads)
            .expect("bytes");
    let perturbative = factorized::triples::workspace_bytes(shape, threads).expect("bytes");
    for bytes in [singles_doubles, perturbative] {
        assert!(bytes <= qemicore_corr::cc::factorized::MAX_WORKSPACE_BYTES);
        assert!(plan.memory.required_bytes > bytes);
    }
    let CostEstimate::NotYet { not_yet } = &plan.cost else {
        panic!("a coupled-cluster plan carries no time");
    };
    assert!(not_yet.contains("from three-index factors"), "{not_yet}");
    assert!(not_yet.contains(&format!("{vectors} vectors")), "{not_yet}");
    const { assert!(unrestricted::MAX_ACTIVE_ORBITALS < 110) };
}

/// **Everything but the energy is refused from factors, by name**, by the
/// run and the plan alike; and what an open shell was always refused still
/// is.
#[test]
fn what_the_factorised_open_shell_route_lacks_is_refused_by_name() {
    let oh = |body: &str| job(OH, 2, body);
    for (body, names) in [
        (
            r#""method":{"method":"CCSD(T)","basis":"STO-3G"},"engine":{"fock":"df"},"task":{"prop":"gradient"}"#,
            "from three-index factors (engine.fock = \"df\" or engine.cholesky_threshold) with task.prop = \"gradient\"",
        ),
        (
            r#""method":{"method":"CCSD","basis":"STO-3G"},"engine":{"cholesky_threshold":1e-6},"task":{"prop":"frequencies"}"#,
            "with task.prop = \"frequencies\"",
        ),
        (
            r#""method":{"method":"CCSD","basis":"STO-3G","fno_threshold":1e-4},"engine":{"fock":"df"}"#,
            "with frozen natural orbitals (method.fno_threshold = 1e-4)",
        ),
        (
            r#""method":{"method":"CCSD","basis":"STO-3G","fno_threshold":1e-4},"engine":{"cholesky_threshold":1e-6}"#,
            "with frozen natural orbitals",
        ),
        (
            r#""method":{"method":"CCSD","basis":"cc-pV[DT]Z"},"engine":{"fock":"df"}"#,
            "with a basis-set ladder (method.basis)",
        ),
        (
            r#""method":{"method":"CCSD(T)","basis":"cc-pVDZ","focal_point":{"basis":"cc-pV[DT]Z"}},"engine":{"fock":"df"}"#,
            "with method.focal_point",
        ),
        (
            r#""method":{"method":"CCSD","basis":"STO-3G"},"engine":{"fock":"direct"}"#,
            "with engine.fock = \"direct\"",
        ),
        (
            r#""method":{"method":"PNO-CCSD(T)","basis":"STO-3G"},"engine":{"fock":"df"}"#,
            "open-shell coupled cluster (PNO-CCSD(T) at multiplicity 2",
        ),
        (
            r#""method":{"method":"CCSD","basis":"STO-3G"},"engine":{"fock":"df","cholesky_threshold":1e-6}"#,
            "engine.fock = \"df\" and a Cholesky factorization",
        ),
        (
            r#""method":{"method":"CCSD","basis":"STO-3G","frozen_core":5},"engine":{"cholesky_threshold":1e-6}"#,
            "5 frozen core orbitals and 4 beta electrons",
        ),
    ] {
        let spec = oh(body);
        let ctx = Ctx::new();
        let ran = refusal(workflow::execute(&ctx, &spec));
        let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
        assert_eq!(ctx.memory().used(), 0);
        for error in [&ran, &planned] {
            assert_eq!(error.code(), "UNSUPPORTED", "{names}: {error}");
            let text = error.to_string();
            assert!(text.contains("coupled cluster"), "{names}: {text}");
            assert!(text.contains(names), "{names}: {text}");
        }
        assert_eq!(ran.to_string(), planned.to_string(), "{names}");
    }
    // A finite-field property from factors: refused by that route's own
    // door, which every entry point also calls.
    let dipole = oh(
        r#""method":{"method":"CCSD","basis":"STO-3G"},"engine":{"fock":"df"},"task":{"prop":"dipole"}"#,
    );
    for error in [
        refusal(workflow::execute(&Ctx::new(), &dipole)),
        workflow::plan(&dipole, u64::MAX).expect_err("plan"),
    ] {
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        assert!(
            error.to_string().contains("task.prop = \"dipole\""),
            "{error}"
        );
    }
    // EOM-CCSD on an open shell, from factors: refused, naming the states.
    let error = refusal(workflow::execute(
        &Ctx::new(),
        &oh(
            r#""method":{"method":"CCSD","basis":"STO-3G"},"engine":{"fock":"df"},"task":{"prop":"excitations"}"#,
        ),
    ));
    assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    assert!(error.to_string().contains("excit"), "{error}");
}

/// **The dense open-shell jobs are the jobs they were**: run ids recorded
/// by a build that predates the factorised route and the ROHF names, and a
/// canonical document and a result that gain no key.
#[test]
fn dense_open_shell_run_ids_are_unchanged_and_the_route_is_stated() {
    for (geom, body, recorded) in [
        (
            OH,
            r#""method":{"method":"CCSD(T)","basis":"STO-3G"}"#,
            "a41b0699",
        ),
        (
            OH,
            r#""method":{"method":"CCSD","basis":"6-31G","frozen_core":1}"#,
            "54486f8c",
        ),
        (
            LI,
            r#""method":{"method":"CCSD(T)","basis":"6-31G"}"#,
            "d9dece50",
        ),
        (
            OH,
            r#""method":{"method":"ROHF","basis":"STO-3G"}"#,
            "df9fc925",
        ),
    ] {
        let spec = job(geom, 2, body);
        assert_eq!(
            workflow::plan(&spec, u64::MAX).expect("plan").run_id,
            recorded,
            "{body}"
        );
    }
    // The closed-shell fitted job likewise.
    let water = JobSpec::from_json(
        r#"{"mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},"method":{"method":"CCSD(T)","basis":"cc-pVDZ"},"engine":{"fock":"df"}}"#,
    )
    .expect("job");
    assert_eq!(
        workflow::plan(&water, u64::MAX).expect("plan").run_id,
        "ddabd41a"
    );
    // The route is part of an open-shell job's identity.
    let dense = job(OH, 2, r#""method":{"method":"CCSD","basis":"STO-3G"}"#);
    let fitted = job(
        OH,
        2,
        r#""method":{"method":"CCSD","basis":"cc-pVDZ"},"engine":{"fock":"df"}"#,
    );
    let document =
        serde_json::to_value(workflow::settings::canonical_spec(&fitted).expect("canonical"))
            .expect("json");
    assert_eq!(document["method"]["method"], "CCSD");
    assert_eq!(document["engine"]["fock"], "df");
    assert_eq!(document["engine"]["auxiliary_correlation"], "cc-pVDZ-RIFIT");
    assert_ne!(
        workflow::plan(&dense, u64::MAX).expect("plan").run_id,
        workflow::plan(&fitted, u64::MAX).expect("plan").run_id
    );

    let document = workflow::capabilities_document().expect("capabilities");
    let open = &document["coupled_cluster"]["open_shell"];
    assert_eq!(
        open["factorised"]["ceiling"]["max_workspace_bytes"],
        qemicore_corr::cc::factorized::MAX_WORKSPACE_BYTES
    );
    let measured = open["factorised"]["measured"].as_str().expect("measured");
    assert!(measured.contains("1.6 times slower") && measured.contains("457 to 58 MiB"));
    assert!(
        open["factorised"]["mean_field"]
            .as_str()
            .expect("statement")
            .contains("UHF orbital energies")
    );
}
