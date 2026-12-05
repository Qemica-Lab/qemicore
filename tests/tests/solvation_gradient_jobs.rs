//! Gradients in a continuum beyond Hartree–Fock, and the surface-solver
//! controls, through the job layer: a Kohn–Sham gradient in C-PCM and an SMD
//! gradient are the direct `qemicore_solv::gradient` calls to the bit; the
//! solver and IEF-diagonal controls (`method.continuum.solver`,
//! `ief_diagonal`) are the direct `run_with_solver` / `run_with_options`
//! calls; absent controls keep every job's identity; what the gradient does
//! not cover is refused by name, at the plan and at the run alike. Water in
//! STO-3G only.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_scf::rhf;
use qemicore_solv::cavity::CavitySettings;
use qemicore_solv::cpcm::{self, Screening};
use qemicore_solv::gradient::{self, Environment, KohnSham, Reference};
use qemicore_solv::krylov::{KrylovSettings, Solver};
use qemicore_solv::smd;
use qemicore_solv::sum::Sum;
use qemicore_tensor::dense::Matrix;
use serde_json::{Value, json};

/// The field in the continuum as a job converges it: after the gas phase's,
/// from its orbitals, on one preparation of the integrals
/// (`guided::rhf_after_reference`). The gas phase's term is the functional's,
/// or none.
fn after_gas(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: qemicore_scf::ScfSettings,
    gas_term: Option<&dyn qemicore_scf::fock::FockContribution>,
    term: &dyn qemicore_scf::fock::FockContribution,
) -> rhf::RhfResult {
    qemicore_scf::guess::guided::rhf_after_reference(
        ctx,
        &ctx.child("gas-phase"),
        mol,
        basis,
        &MdEngine::new(),
        settings,
        gas_term,
        Some(term),
    )
    .expect("the two fields")
    .1
    .result
}

/// Water near its equilibrium, in Angstrom.
const WATER: &str =
    "O 0.000000 0.000000 0.117320\nH 0.000000 0.757200 -0.469282\nH 0.000000 -0.757200 -0.469282";

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "every call site builds the value inline"
)]
fn water_job(method: Value, prop: &str, engine: Option<Value>) -> Value {
    let mut document = json!({
        "mol": {"geom": WATER, "charge": 0, "mult": 1},
        "method": method,
        "task": {"prop": prop}
    });
    if let Some(engine) = engine {
        document["engine"] = engine;
    }
    document
}

fn molecule() -> Molecule {
    let resolved =
        workflow::resolve(&spec(&water_job(json!({}), "energy", None))).expect("resolved");
    resolved_molecule(&resolved.spec)
}

fn resolved_molecule(job: &JobSpec) -> Molecule {
    qemicore_mol::io::parse(
        &job.mol.geom,
        qemicore_mol::io::Format::classify(&job.mol.geom).expect("format"),
        job.mol.charge,
        job.mol.mult,
    )
    .expect("molecule")
}

fn run(job: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, job).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn canonical_id(document: &Value) -> String {
    workflow::settings::canonical_spec(&spec(document))
        .expect("canonical")
        .content_hash()
        .expect("a hash")
        .short()
}

fn refused(document: &Value) -> QError {
    let job = spec(document);
    let ran = match workflow::execute(&Ctx::new(), &job) {
        Err(error) => error,
        Ok(result) => result.error.expect("refused"),
    };
    let planned = workflow::plan(&job, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ran.to_string(), planned.to_string());
    ran
}

fn cpcm_water() -> cpcm::Settings {
    cpcm::Settings {
        epsilon: 78.39,
        screening: Screening::Cpcm,
        cavity: CavitySettings {
            radius_scale: 1.2,
            frequency: 2,
        },
    }
}

fn assert_rows_bitwise(job: &[[f64; 3]], library: &[[f64; 3]]) {
    assert_eq!(job.len(), library.len());
    for (row, direct) in job.iter().zip(library) {
        for axis in 0..3 {
            assert_eq!(
                row[axis].to_bits(),
                direct[axis].to_bits(),
                "{row:?} {direct:?}"
            );
        }
    }
}

/// **A Kohn–Sham gradient in C-PCM is `gradient::run_kohn_sham`** on the
/// field converged with the sum of the functional's and the continuum's
/// terms, the exchange-correlation derivative on the job's own grid; and one
/// component is the central difference of two energy jobs.
#[test]
fn a_kohn_sham_gradient_in_cpcm_is_the_direct_library_call() {
    let method = json!({"method": "RHF", "functional": "PBE", "basis": "STO-3G",
        "solvent": "cpcm", "dielectric": 78.39, "cavity": {"frequency": 2}});
    let engine = Some(json!({"grid": {"preset": "coarse"}}));
    let job = spec(&water_job(method.clone(), "gradient", engine.clone()));
    let started = std::time::Instant::now();
    let result = run(&job);
    println!(
        "PBE/C-PCM gradient job: {:.2} s",
        started.elapsed().as_secs_f64()
    );
    assert_eq!(result.plan.level, "PBE+C-PCM/STO-3G");
    let block = result.gradient.as_ref().expect("a gradient");
    assert_eq!(block.method, "analytic");

    let resolved = workflow::resolve(&job).expect("resolved");
    let (ctx, engine_ints) = (Ctx::new(), MdEngine::new());
    let mol = resolved_molecule(&resolved.spec);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let xc = XcContribution::new(
        &ctx,
        &mol,
        &basis,
        Box::new(Pbe),
        resolved.grid.expect("grid"),
    )
    .expect("xc");
    let field = cpcm::run(&ctx, &mol, &basis, &engine_ints, cpcm_water()).expect("cpcm");
    // The reported energy is the field's that follows the gas phase; the
    // gradient is taken on a field the gradient converges for itself, from
    // the configured guess (as an optimization's is at every geometry
    // without a carried start), the same state to the convergence
    // threshold. Both under a sum that forwards the functional's warm-up.
    let forwarding = Sum::new(vec![&xc, &field])
        .expect("sum")
        .forwarding_warmup();
    let reported = after_gas(&ctx, &mol, &basis, resolved.scf, Some(&xc), &forwarding);
    let both = Sum::new(vec![&xc, &field])
        .expect("sum")
        .forwarding_warmup();
    let reference =
        rhf::run_with(&ctx, &mol, &basis, &engine_ints, resolved.scf, Some(&both)).expect("scf");
    let derivative = |c: &Ctx, a: &Matrix<f64>, b: &Matrix<f64>| xc.gradient(c, &basis, a, b);
    let direct = gradient::run_kohn_sham(
        &ctx,
        &mol,
        &basis,
        Environment::Continuum(&field),
        Reference::Restricted(&reference),
        KohnSham {
            exact_exchange: xc.exact_exchange(),
            exchange_correlation: &derivative,
        },
    )
    .expect("gradient");
    assert_eq!(
        result.energy.total.to_bits(),
        reported.energy_total.to_bits()
    );
    assert!((reported.energy_total - reference.energy_total).abs() < 1e-9);
    assert_rows_bitwise(&block.components, &direct.total);

    // The oxygen's z component against two displaced energy jobs.
    let step = 1e-3;
    let energy_at = |sign: f64| {
        let z = 0.117_32 + sign * step * 0.529_177_210_903;
        let geom = WATER.replacen("0.117320", &format!("{z:.12}"), 1);
        let mut document = water_job(method.clone(), "energy", engine.clone());
        document["mol"]["geom"] = json!(geom);
        run(&spec(&document)).energy.total
    };
    let central = (energy_at(1.0) - energy_at(-1.0)) / (2.0 * step);
    let difference = (central - block.components[0][2]).abs();
    println!(
        "PBE/C-PCM dE/dz(O): analytic {:.8e}, central {central:.8e}",
        block.components[0][2]
    );
    assert!(difference < 2e-5, "{difference:e}");
}

/// **An SMD gradient is `gradient::run` with `Environment::Smd`**, on the
/// model built with the derivative jobs' CDS slices
/// (`environment::SMD_GRADIENT_SLICES`), and its energy is that model's.
#[test]
fn an_smd_gradient_is_the_direct_library_call_with_the_gradient_slices() {
    let method = json!({"method": "RHF", "basis": "STO-3G", "solvent": "smd",
        "smd_solvent": "water", "cavity": {"frequency": 2}});
    let job = spec(&water_job(method.clone(), "gradient", None));
    let started = std::time::Instant::now();
    let result = run(&job);
    println!(
        "RHF/SMD gradient job: {:.2} s",
        started.elapsed().as_secs_f64()
    );
    // The energy a gradient job reports is the function its gradient
    // differentiates: one component against two displaced gradient jobs'
    // energies (on the same slices).
    let step = 1e-3;
    let energy_at = |sign: f64| {
        let z = 0.117_32 + sign * step * 0.529_177_210_903;
        let mut document = water_job(method.clone(), "gradient", None);
        document["mol"]["geom"] = json!(WATER.replacen("0.117320", &format!("{z:.12}"), 1));
        let displaced = run(&spec(&document));
        let cds = displaced
            .solvation
            .as_ref()
            .and_then(|s| s.smd.as_ref())
            .expect("the SMD block")
            .cds;
        displaced.energy.total + cds
    };
    let central = (energy_at(1.0) - energy_at(-1.0)) / (2.0 * step);
    let analytic = result.gradient.as_ref().expect("gradient").components[0][2];
    println!("RHF/SMD dE/dz(O): analytic {analytic:.8e}, central {central:.8e}");
    assert!((central - analytic).abs() < 2e-5, "{central} {analytic}");
    let resolved = workflow::resolve(&job).expect("resolved");
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = resolved_molecule(&resolved.spec);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let mut settings = smd::Settings::new(smd::Solvent::named("water").expect("water"));
    settings.frequency = 2;
    settings.areas.slices = workflow::environment::SMD_GRADIENT_SLICES;
    let model = smd::run(&ctx, &mol, &basis, &engine, settings).expect("smd");
    let reference =
        rhf::run_with(&ctx, &mol, &basis, &engine, resolved.scf, Some(&model)).expect("scf");
    let direct = gradient::run(
        &ctx,
        &mol,
        &basis,
        Environment::Smd(&model),
        Reference::Restricted(&reference),
    )
    .expect("gradient");
    assert_eq!(
        result.energy.total.to_bits(),
        reference.energy_total.to_bits()
    );
    assert_rows_bitwise(
        &result.gradient.as_ref().expect("gradient").components,
        &direct.total,
    );
    let block = result.solvation.as_ref().and_then(|s| s.smd.as_ref());
    // A gradient job reports no solvation block of its own; when it does,
    // its CDS term is on the gradient's slices.
    if let Some(block) = block {
        assert_eq!(
            block.area_slices,
            workflow::environment::SMD_GRADIENT_SLICES
        );
    }
}

/// **The solver and diagonal controls are the library's own entry points**:
/// `krylov` is `cpcm::run_with_solver` with the iterative solver and reports
/// its statistics; `automatic` below the dense ceiling is the dense job's
/// energy to the bit; SMD's `self_field` diagonal is `smd::run_with_options`.
#[test]
fn solver_and_diagonal_controls_are_the_direct_library_calls() {
    let base = json!({"method": "RHF", "basis": "STO-3G", "solvent": "cpcm",
        "dielectric": 78.39, "cavity": {"frequency": 2}});
    let dense = run(&spec(&water_job(base.clone(), "energy", None)));
    let mut automatic = base.clone();
    automatic["continuum"] = json!({"solver": "automatic"});
    let automatic = run(&spec(&water_job(automatic, "energy", None)));
    assert_eq!(
        automatic.energy.total.to_bits(),
        dense.energy.total.to_bits()
    );
    let info = automatic
        .solvation
        .as_ref()
        .and_then(|s| s.solver.as_ref())
        .expect("solver block");
    assert_eq!(info.solver, "automatic");
    assert!(!info.iterative && info.iterations.is_none());
    assert!(dense.solvation.as_ref().expect("block").solver.is_none());

    let mut krylov = base.clone();
    krylov["continuum"] = json!({"solver": "krylov", "krylov": {"tolerance": 1e-11}});
    let job = spec(&water_job(krylov, "energy", None));
    let result = run(&job);
    let resolved = workflow::resolve(&job).expect("resolved");
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule();
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let iterative = Solver::Krylov(KrylovSettings {
        tolerance: 1e-11,
        ..KrylovSettings::default()
    });
    let field =
        cpcm::run_with_solver(&ctx, &mol, &basis, &engine, cpcm_water(), iterative).expect("field");
    let reference = after_gas(&ctx, &mol, &basis, resolved.scf, None, &field);
    assert_eq!(
        result.energy.total.to_bits(),
        reference.energy_total.to_bits()
    );
    let stats = field
        .solver_stats(&ctx, &Density::Restricted(&reference.density))
        .expect("stats")
        .expect("an iterative solve");
    let info = result
        .solvation
        .as_ref()
        .and_then(|s| s.solver.as_ref())
        .expect("solver block");
    assert!(info.iterative);
    assert_eq!(info.iterations, Some(stats.iterations));
    assert!(info.relative_residual.expect("residual") <= 1e-11);
    println!(
        "water C-PCM krylov: dE vs dense {:.2e} Ha, {} iterations",
        result.energy.total - dense.energy.total,
        stats.iterations
    );
    assert!((result.energy.total - dense.energy.total).abs() < 1e-8);

    let smd_method = json!({"method": "RHF", "basis": "STO-3G", "solvent": "smd",
        "smd_solvent": "water", "cavity": {"frequency": 2},
        "continuum": {"ief_diagonal": "self_field"}});
    let job = spec(&water_job(smd_method, "energy", None));
    let result = run(&job);
    let mut settings = smd::Settings::new(smd::Solvent::named("water").expect("water"));
    settings.frequency = 2;
    let model = smd::run_with_options(
        &ctx,
        &mol,
        &basis,
        &engine,
        settings,
        qemicore_solv::ief::Options {
            solver: Solver::Dense,
            diagonal: qemicore_solv::ief::Diagonal::SelfField,
        },
    )
    .expect("smd");
    let resolved = workflow::resolve(&job).expect("resolved");
    let reference = after_gas(&ctx, &mol, &basis, resolved.scf, None, &model);
    assert_eq!(
        result.energy.total.to_bits(),
        reference.energy_total.to_bits()
    );
    let block = result.solvation.as_ref().expect("block");
    assert_eq!(block.ief_diagonal.as_deref(), Some("self_field"));
}

/// **Absent controls keep the job's identity**, a block of defaults spelled
/// out is the job without it, and a non-default control is another job.
#[test]
fn continuum_controls_keep_identity_until_they_change_something() {
    let method = |continuum: Option<Value>| {
        let mut m = json!({"basis": "STO-3G", "solvent": "cpcm", "dielectric": 78.39});
        if let Some(c) = continuum {
            m["continuum"] = c;
        }
        water_job(m, "gradient", None)
    };
    let absent = canonical_id(&method(None));
    assert_eq!(canonical_id(&method(Some(json!({})))), absent);
    assert_eq!(
        canonical_id(&method(Some(
            json!({"solver": "dense", "outlying": "none"})
        ))),
        absent
    );
    let krylov = canonical_id(&method(Some(json!({"solver": "krylov"}))));
    assert_ne!(krylov, absent);
    assert_eq!(
        canonical_id(&method(Some(
            json!({"solver": "krylov", "krylov": {"tolerance": 1e-10, "max_iterations": 2000, "restart": 60}})
        ))),
        krylov
    );
    // SMD: the 2009 radii spelled out are the job without the member.
    let smd = |radii: Option<&str>| {
        let mut m = json!({"basis": "STO-3G", "solvent": "smd", "smd_solvent": "water"});
        if let Some(r) = radii {
            m["smd_radii"] = json!(r);
        }
        water_job(m, "energy", None)
    };
    assert_eq!(canonical_id(&smd(Some("smd"))), canonical_id(&smd(None)));
    assert_ne!(canonical_id(&smd(Some("smd18"))), canonical_id(&smd(None)));
}

/// **What the environment gradient does not cover is refused by name**, at
/// the plan and at the run in the same words.
#[test]
fn uncovered_gradients_and_misplaced_controls_are_refused() {
    let cpcm = |extra: Value| {
        let mut m = json!({"basis": "STO-3G", "solvent": "cpcm", "dielectric": 78.39});
        for (k, v) in extra.as_object().expect("object") {
            m[k] = v.clone();
        }
        m
    };
    for (document, code, phrase) in [
        (
            water_job(
                cpcm(json!({})),
                "gradient",
                Some(json!({"hessian": {"seeded": true}})),
            ),
            "UNSUPPORTED",
            "engine.hessian on a job in an environment",
        ),
        (
            water_job(
                cpcm(json!({"continuum": {"krylov": {"restart": 30}}})),
                "energy",
                None,
            ),
            "INVALID_INPUT",
            "method.continuum.krylov",
        ),
        (
            water_job(
                cpcm(json!({"continuum": {"ief_diagonal": "self_field"}})),
                "energy",
                None,
            ),
            "UNSUPPORTED",
            "ief_diagonal",
        ),
        (
            water_job(
                cpcm(json!({"continuum": {"solver": "gmres"}})),
                "energy",
                None,
            ),
            "INVALID_INPUT",
            "method.continuum.solver",
        ),
        (
            water_job(
                json!({"basis": "STO-3G", "continuum": {"solver": "krylov"}}),
                "energy",
                None,
            ),
            "INVALID_INPUT",
            "method.continuum",
        ),
        (
            water_job(
                json!({"basis": "STO-3G", "solvent": "smd", "smd_solvent": "water",
                    "smd_radii": "smd18", "continuum": {"ief_diagonal": "self_field"}}),
                "optimize",
                None,
            ),
            "UNSUPPORTED",
            "smd18",
        ),
        (
            water_job(
                json!({"method": "RHF", "basis": "STO-3G", "solvent": "smd",
                    "smd_solvent": "water", "smd_electrostatics": "cpcm",
                    "continuum": {"ief_diagonal": "self_field"}}),
                "energy",
                None,
            ),
            "UNSUPPORTED",
            "ief_diagonal",
        ),
    ] {
        let error = refused(&document);
        assert_eq!(error.code(), code, "{document}: {error}");
        assert!(error.to_string().contains(phrase), "{document}: {error}");
    }
}
