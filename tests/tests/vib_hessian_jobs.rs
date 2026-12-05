//! The opt-in nuclear-Hessian controls through the job layer
//! (`engine.hessian`): a controlled finite-difference frequency job is the
//! direct `qemicore_opt::hessian` call to the bit (carried symmetry,
//! O1NumHess), Richardson columns and error bars reach the thermochemistry
//! as heuristic terms, seeded displaced SCFs reproduce the Hessian, the
//! rotated-grid recheck merges into the bars, the analytic block solve is the
//! library's `hessian_block` to the bit with residual error bars, polar-tensor
//! IR agrees with the per-mode responses, and a lowest-modes verification
//! agrees with the full one. Absence keeps every job and its identity; every
//! member on a route that does not read it is refused by name, at the plan
//! and at the run alike. Water and HeH⁺ in STO-3G only.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use serde_json::{Value, json};

/// C2v water, exactly symmetric in the input (Å).
const WATER: &str = "O 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n";

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

/// A water job with `engine` as given.
fn water(prop: &str, method: &str, engine: &Value) -> Value {
    json!({
        "mol": {"geom": WATER, "charge": 0, "mult": 1},
        "method": {"method": method, "basis": "STO-3G"},
        "task": {"prop": prop},
        "engine": engine
    })
}

fn run(document: &Value) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, &spec(document)).expect("a result");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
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
    let spec = spec(document);
    let ran = workflow::execute(&Ctx::new(), &spec).expect_err("refused");
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ran.to_string(), planned.to_string());
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("canonical refuses it");
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

fn molecule(document: &Value) -> Molecule {
    let s = spec(document);
    let format = qemicore_mol::io::Format::classify(&s.mol.geom).expect("format");
    qemicore_mol::io::parse(&s.mol.geom, format, s.mol.charge, s.mol.mult).expect("molecule")
}

/// The job's own RHF energy-and-gradient oracle, rebuilt from public parts
/// with the resolved SCF settings: what `gradient_at` evaluates.
fn rhf_oracle(
    document: &Value,
) -> impl Fn(&Ctx, &Molecule) -> qemicore::common::Result<(f64, Vec<[f64; 3]>)> + Copy {
    let scf = workflow::settings::resolve(&spec(document))
        .expect("resolved")
        .scf;
    move |ctx: &Ctx, mol: &Molecule| {
        let basis = BasisSet::build("STO-3G", mol)?;
        let converged = qemicore_scf::rhf::run_with(ctx, mol, &basis, &MdEngine, scf, None)?;
        let gradient = qemicore_scf::grad::analytic::gradient(ctx, mol, &basis, &converged)?;
        Ok((converged.energy_total, gradient))
    }
}

fn freq_report(result: &CalcResult) -> &qemicore::common::schema::hessian::HessianReport {
    result
        .freq
        .as_ref()
        .and_then(|f| f.hessian.as_deref())
        .expect("a Hessian report")
}

fn analytic_report(result: &CalcResult) -> &qemicore::common::schema::hessian::HessianReport {
    result
        .freq_analytic
        .as_ref()
        .and_then(|f| f.hessian.as_deref())
        .expect("a Hessian report")
}

fn waves(result: &CalcResult) -> Vec<f64> {
    result
        .freq
        .as_ref()
        .map(|f| f.wavenumbers.clone())
        .or_else(|| result.freq_analytic.as_ref().map(|f| f.wavenumbers.clone()))
        .expect("frequencies")
}

/// **An empty block changes no number**: the diagnosed build is the plain one
/// to the bit and only adds the asymmetry report.
#[test]
fn an_empty_block_reports_the_asymmetry_and_moves_no_number() {
    let plain = run(&water("frequencies", "RHF", &json!({})));
    let reported = run(&water("frequencies", "RHF", &json!({"hessian": {}})));
    assert_eq!(waves(&plain), waves(&reported));
    let freq = reported.freq.as_ref().expect("freq");
    let report = freq_report(&reported);
    assert_eq!(report.route, "central");
    assert_eq!(report.gradients, Some(18));
    assert_eq!(report.seeded, Some(false));
    let asymmetry = report.asymmetry.as_ref().expect("asymmetry");
    assert_eq!(asymmetry.max, freq.asymmetry);
    assert_eq!(asymmetry.columns.len(), 9);
    assert!(asymmetry.worst[0] < asymmetry.worst[1]);
    assert!(report.uncertainty.is_none());
    assert!(plain.freq.as_ref().expect("freq").hessian.is_none());
    assert!(
        reported
            .thermo
            .as_ref()
            .expect("thermo")
            .uncertainty
            .is_none()
    );
    assert_eq!(plain.unc.terms.len(), reported.unc.terms.len());
}

/// **Carried symmetry is the library's build to the bit**, on two thirds of
/// the gradients, and agrees with the full stencil.
#[test]
fn carried_symmetry_is_the_library_build_to_the_bit() {
    let document = water(
        "frequencies",
        "RHF",
        &json!({"hessian": {"symmetry": true}}),
    );
    let result = run(&document);
    let report = freq_report(&result);
    let symmetry = report.symmetry.as_ref().expect("carried symmetry");
    assert_eq!(symmetry.group, "C2v");
    assert_eq!(symmetry.representatives.len(), 2);
    assert_eq!(report.gradients, Some(12));

    let ctx = Ctx::new();
    let mol = molecule(&document);
    let detected = qemicore_mol::symmetry::detect_with_ctx(&ctx, &mol).expect("symmetry");
    let carried = qemicore_opt::hessian::carried_symmetry::CarriedSymmetry::from_reference(
        &mol,
        &detected,
        qemicore_opt::hessian::carried_symmetry::DEFAULT_MAX_DEVIATION,
    )
    .expect("carried");
    let oracle = rhf_oracle(&document);
    let built = qemicore_opt::hessian::carried_symmetry::build(
        &ctx,
        &mol,
        qemicore_opt::hessian::DEFAULT_STEP,
        &carried,
        |c, m, _| oracle(c, m),
    )
    .expect("library build");
    let direct = qemicore_opt::vibrations::run(&ctx, &mol, &built.hessian.matrix).expect("modes");
    assert_eq!(waves(&result), direct.wavenumbers);

    let plain = run(&water("frequencies", "RHF", &json!({})));
    for (a, b) in waves(&plain).iter().zip(waves(&result)) {
        assert!((a - b).abs() < 1e-3, "{a} vs {b}");
    }
}

/// **O1NumHess is the library's reconstruction to the bit.**
#[test]
fn o1numhess_is_the_library_reconstruction_to_the_bit() {
    let document = water(
        "frequencies",
        "RHF",
        &json!({"hessian": {"method": "o1numhess"}}),
    );
    let result = run(&document);
    let report = freq_report(&result);
    assert_eq!(report.route, "o1numhess");
    let o1 = report.o1numhess.as_ref().expect("o1numhess block");
    assert!(o1.directions > 0);

    let ctx = Ctx::new();
    let mol = molecule(&document);
    let settings = qemicore_opt::hessian::o1numhess::Settings {
        step: qemicore_opt::hessian::DEFAULT_STEP,
        ..qemicore_opt::hessian::o1numhess::Settings::default()
    };
    let semi =
        qemicore_opt::hessian::o1numhess::run(&ctx, &mol, settings, None, rhf_oracle(&document))
            .expect("library reconstruction");
    assert_eq!(report.gradients, Some(semi.gradients));
    let direct = qemicore_opt::vibrations::run(&ctx, &mol, &semi.matrix).expect("modes");
    assert_eq!(waves(&result), direct.wavenumbers);
}

/// **Richardson columns and error bars reach the thermochemistry**, as
/// heuristic numeric terms beside it, and leave the energy budget alone.
#[test]
fn richardson_and_error_bars_reach_the_thermochemistry() {
    let plain = run(&water("frequencies", "RHF", &json!({})));
    let result = run(&water(
        "frequencies",
        "RHF",
        &json!({"hessian": {"richardson": {"soft_below": 2500.0}, "uncertainty": true}}),
    ));
    let report = freq_report(&result);
    let richardson = report.richardson.as_ref().expect("richardson");
    assert!(!richardson.columns.is_empty());
    assert_eq!(richardson.extra_gradients, 2 * richardson.columns.len());
    assert_eq!(report.gradients, Some(18 + richardson.extra_gradients));
    let bars = report.uncertainty.as_ref().expect("bars");
    assert_eq!(bars.model, "finite-difference");
    assert_eq!(bars.modes.len(), waves(&result).len());
    for mode in &bars.modes {
        let sigma = mode.sigma.expect("a standard deviation");
        assert!(sigma.is_finite() && sigma >= 0.0);
        assert!(mode.sign_resolved);
    }
    // The refined bend moved by at most its own truncation.
    for (a, b) in waves(&plain).iter().zip(waves(&result)) {
        assert!((a - b).abs() < 5.0, "{a} vs {b}");
    }
    let thermo = result.thermo.as_ref().expect("thermo");
    let terms = thermo.uncertainty.as_ref().expect("thermo uncertainty");
    for quantity in [
        &terms.zero_point_energy,
        &terms.enthalpy,
        &terms.entropy,
        &terms.gibbs,
    ] {
        assert_eq!(quantity.len(), 1);
        let term = &quantity[0];
        assert_eq!(term.kind, TermKind::Numeric);
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
        assert_eq!(
            term.source.as_deref(),
            Some(workflow::hessian_controls::FINITE_DIFFERENCE_SIGMA_SOURCE)
        );
    }
    assert!(terms.zero_point_energy[0].plus > 0.0);
    assert_eq!(plain.unc.terms.len(), result.unc.terms.len());
}

/// **Seeded displaced SCFs reach the same Hessian.**
#[test]
fn seeded_displaced_scfs_reproduce_the_hessian() {
    let plain = run(&water("frequencies", "RHF", &json!({})));
    let seeded = run(&water(
        "frequencies",
        "RHF",
        &json!({"hessian": {"seeded": true}}),
    ));
    assert_eq!(freq_report(&seeded).seeded, Some(true));
    for (a, b) in waves(&plain).iter().zip(waves(&seeded)) {
        assert!((a - b).abs() < 0.05, "{a} vs {b}");
    }
}

/// **The rotated-grid recheck merges into the bars**: every rechecked mode
/// carries the largest orientation shift in its bound.
#[test]
fn the_grid_recheck_merges_into_the_error_bars() {
    let result = run(&json!({
        "mol": {"geom": WATER, "charge": 0, "mult": 1},
        "method": {"method": "RHF", "functional": "SVWN", "basis": "STO-3G"},
        "task": {"prop": "frequencies"},
        "engine": {
            "grid": {"preset": "coarse"},
            "hessian": {"grid_recheck": {"threshold": 5000.0}, "uncertainty": true}
        }
    }));
    let report = freq_report(&result);
    let recheck = report.grid_recheck.as_ref().expect("recheck");
    assert_eq!(recheck.modes, vec![0, 1, 2]);
    assert_eq!(recheck.gradients, 18);
    for ((reference, rotated), overlap) in waves(&result)
        .iter()
        .zip(&recheck.rotated_wavenumbers)
        .zip(&recheck.overlaps)
    {
        assert!((reference - rotated).abs() <= recheck.max_shift + 1e-12);
        assert!(*overlap > 0.9, "overlap {overlap}");
    }
    // The coarse grid's orientation dependence is visible (about 24 cm^-1
    // here): exactly what the recheck exists to expose.
    assert!(
        recheck.max_shift > 0.0 && recheck.max_shift < 100.0,
        "shift {}",
        recheck.max_shift
    );
    let bars = report.uncertainty.as_ref().expect("bars");
    for mode in &bars.modes {
        assert_eq!(mode.grid_shift, Some(recheck.max_shift));
        assert!(mode.bound.expect("a merged bound") >= recheck.max_shift);
    }
    let terms = result
        .thermo
        .as_ref()
        .and_then(|t| t.uncertainty.as_ref())
        .expect("thermo uncertainty");
    assert_eq!(terms.zero_point_energy.len(), 2);
    assert_eq!(
        terms.zero_point_energy[1].source.as_deref(),
        Some(workflow::hessian_controls::FINITE_DIFFERENCE_BOUND_SOURCE)
    );
}

fn analytic(engine_extra: &Value) -> Value {
    let mut engine = json!({"hessian_response": "analytic"});
    for (k, v) in engine_extra.as_object().expect("object") {
        engine[k] = v.clone();
    }
    water("frequencies", "HF", &engine)
}

/// **The analytic block solve is the library's `hessian_block` to the bit**,
/// within the solver tolerance of the per-coordinate Hessian, with residual
/// error bars and a frequency-stopping variant that spends fewer products.
#[test]
fn the_analytic_block_solve_is_the_library_call_with_residual_bars() {
    let per_coordinate = run(&analytic(&json!({})));
    let document = analytic(&json!({"hessian": {"solver": {}, "uncertainty": true}}));
    let block = run(&document);
    let freq = block.freq_analytic.as_ref().expect("analytic freq");
    let report = analytic_report(&block);
    assert_eq!(report.route, "analytic-block");
    let solver = report.solver.as_ref().expect("solver");
    assert_eq!(solver.stopping, "residual");
    assert!(solver.products > 0);
    assert_eq!(solver.residual_norms.len(), 9);

    let ctx = Ctx::new();
    let mol = molecule(&document);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let reference = qemicore_scf::cphf::directional::molecular::Reference::new(&ctx, &mol, &basis)
        .expect("reference");
    let direct = reference
        .hessian_block(&qemicore_scf::cphf::block::BlockSettings::default())
        .expect("block Hessian");
    for (i, row) in freq.hessian_hartree_per_bohr2.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            assert_eq!(*value, direct.hessian.matrix.get(i, j));
        }
    }
    for (a, b) in waves(&per_coordinate).iter().zip(waves(&block)) {
        assert!((a - b).abs() < 1e-3, "{a} vs {b}");
    }

    let bars = report.uncertainty.as_ref().expect("bars");
    assert_eq!(bars.model, "response-residual");
    for mode in &bars.modes {
        assert!(mode.bound.expect("bound") >= 0.0);
        assert!(mode.shift.is_some());
        assert!(mode.sigma.is_none());
    }
    let terms = block
        .thermo
        .as_ref()
        .and_then(|t| t.uncertainty.as_ref())
        .expect("thermo uncertainty");
    assert_eq!(terms.gibbs.len(), 1);
    assert_eq!(
        terms.gibbs[0].source.as_deref(),
        Some(workflow::hessian_controls::RESPONSE_BOUND_SOURCE)
    );

    let adaptive = run(&analytic(&json!({"hessian": {"solver": {
        "stopping": "frequency", "frequency_tolerance": 0.5
    }}})));
    let fast = analytic_report(&adaptive).solver.as_ref().expect("solver");
    assert_eq!(fast.stopping, "frequency");
    assert!(fast.products <= solver.products);
    for (a, b) in waves(&per_coordinate).iter().zip(waves(&adaptive)) {
        assert!((a - b).abs() < 0.5, "{a} vs {b}");
    }
}

/// **Polar-tensor IR agrees with the per-mode responses**, by both routes.
#[test]
fn polar_tensor_infrared_agrees_with_the_per_mode_responses() {
    let intensities = |result: &CalcResult| {
        result
            .freq_analytic
            .as_ref()
            .and_then(|f| f.infrared.as_ref())
            .map(|ir| ir.intensities_km_mol.clone())
            .expect("analytic IR")
    };
    let per_mode = run(&analytic(&json!({"ir_response": "analytic"})));
    let field = run(&analytic(
        &json!({"ir_response": "analytic", "hessian": {"polar_tensor": "field"}}),
    ));
    let density = run(&analytic(&json!({
        "ir_response": "analytic",
        "hessian": {"solver": {}, "polar_tensor": "density"}
    })));
    let reference = intensities(&per_mode);
    for result in [&field, &density] {
        for (a, b) in reference.iter().zip(intensities(result)) {
            let (a, b) = (a.expect("a band"), b.expect("a band"));
            assert!((a - b).abs() <= 1e-5 * a.abs().max(1.0), "{a} vs {b}");
        }
    }
    let tensor = analytic_report(&field)
        .polar_tensor
        .as_ref()
        .expect("tensor");
    assert_eq!((tensor.route.as_str(), tensor.solves), ("field", 3));
    assert!(tensor.sum_rule < 1e-6, "sum rule {}", tensor.sum_rule);
    let tensor = analytic_report(&density)
        .polar_tensor
        .as_ref()
        .expect("tensor");
    assert_eq!((tensor.route.as_str(), tensor.solves), ("density", 0));
}

/// **A lowest-modes verification agrees with the full one**, from
/// Hessian-vector products instead of a Hessian.
#[test]
fn a_lowest_modes_verification_agrees_with_the_full_one() {
    let start = "O 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.75 -0.47\n";
    let job = |hessian: Option<Value>| {
        let mut engine = json!({"opt": {"verify": true}});
        if let Some(h) = hessian {
            engine["hessian"] = h;
        }
        json!({
            "mol": {"geom": start, "charge": 0, "mult": 1},
            "method": {"method": "RHF", "basis": "STO-3G"},
            "task": {"prop": "optimize"},
            "engine": engine
        })
    };
    let full = run(&job(None));
    let lowest = run(&job(Some(json!({"lowest_modes": {"roots": 3}}))));
    let verified = |r: &CalcResult| {
        r.opt
            .as_ref()
            .and_then(|o| o.verification.clone())
            .expect("verification")
    };
    let (full, lowest) = (verified(&full), verified(&lowest));
    assert!(full.lowest_modes.is_none());
    let record = lowest.lowest_modes.as_ref().expect("lowest modes");
    assert!(record.converged);
    assert_eq!(record.gradients, 2 * record.products);
    assert_eq!(lowest.imaginary, 0);
    assert_eq!(full.imaginary, 0);
    for ((a, b), bound) in full
        .lowest_wavenumbers
        .iter()
        .zip(&lowest.lowest_wavenumbers)
        .zip(&record.bounds)
    {
        assert!((a - b).abs() <= bound + 1.0, "{a} vs {b} (bound {bound})");
    }
}

/// **Absent keeps the job; present is written back in full.**
#[test]
fn the_block_enters_the_identity_only_when_present() {
    let fd = |h: Option<Value>| {
        let engine = h.map_or_else(|| json!({}), |h| json!({"hessian": h}));
        water("frequencies", "RHF", &engine)
    };
    let absent = canonical_id(&fd(None));
    let empty = canonical_id(&fd(Some(json!({}))));
    assert_ne!(absent, empty);
    assert_eq!(
        empty,
        canonical_id(&fd(Some(json!({
            "method": "central", "symmetry": false, "seeded": false, "uncertainty": false
        }))))
    );
    assert_ne!(empty, canonical_id(&fd(Some(json!({"symmetry": true})))));
    assert_eq!(
        canonical_id(&fd(Some(json!({"richardson": {}})))),
        canonical_id(&fd(Some(
            json!({"richardson": {"soft_below": 200.0, "capture": 0.99}})
        )))
    );
    let canonical =
        workflow::settings::canonical_spec(&spec(&fd(Some(json!({}))))).expect("canonical");
    let written = serde_json::to_value(&canonical.engine.hessian).expect("json");
    assert_eq!(
        written,
        json!({"method": "central", "symmetry": false, "seeded": false, "uncertainty": false})
    );
    let plain = workflow::settings::canonical_spec(&spec(&fd(None))).expect("canonical");
    assert!(
        serde_json::to_value(&plain).expect("json")["engine"]
            .get("hessian")
            .is_none()
    );

    let an = |h: Value| analytic(&json!({"hessian": h}));
    assert_eq!(
        canonical_id(&an(json!({}))),
        canonical_id(&an(json!({"uncertainty": false})))
    );
    assert_eq!(
        canonical_id(&an(json!({"solver": {}}))),
        canonical_id(&an(json!({"solver": {
            "tolerance": 1e-9, "max_rounds": 100, "stopping": "residual", "correct": false
        }, "uncertainty": false})))
    );
    assert_ne!(
        canonical_id(&an(json!({"solver": {}}))),
        canonical_id(&an(json!({"solver": {"correct": true}})))
    );

    let verify = |h: Value| {
        water(
            "optimize",
            "RHF",
            &json!({"opt": {"verify": true}, "hessian": h}),
        )
    };
    assert_eq!(
        canonical_id(&verify(json!({}))),
        canonical_id(&verify(
            json!({"method": "central", "symmetry": false, "seeded": false})
        ))
    );
    assert_eq!(
        canonical_id(&verify(json!({"lowest_modes": {}}))),
        canonical_id(&verify(json!({
            "lowest_modes": {"roots": 3, "residual_tolerance": 100.0, "max_products": 60},
            "seeded": false
        })))
    );
}

/// **In an environment the block steers a frequency job alone, and reads
/// `seeded` alone there** (`environment_carried_scf_jobs.rs`).
#[test]
fn the_block_in_an_environment_is_a_frequency_jobs_seeded_alone() {
    let solvated = |prop: &str, engine: Value| {
        json!({
            "mol": {"geom": WATER, "charge": 0, "mult": 1},
            "method": {"method": "RHF", "basis": "STO-3G", "solvent": "cpcm", "dielectric": 78.4},
            "task": {"prop": prop},
            "engine": engine
        })
    };
    match refused(&solvated(
        "optimize",
        json!({"opt": {"verify": true}, "hessian": {}}),
    )) {
        QError::Unsupported { what, .. } => assert!(what.contains("environment"), "{what}"),
        other => panic!("expected an unsupported refusal, got {other}"),
    }
    match refused(&solvated(
        "frequencies",
        json!({"hessian": {"symmetry": true}}),
    )) {
        QError::InvalidInput { field, .. } => assert_eq!(field, "engine.hessian.symmetry"),
        other => panic!("expected engine.hessian.symmetry, got {other}"),
    }
}

/// **Refused by name wherever it does not run**, at the plan and the run alike.
#[test]
fn the_block_is_refused_where_it_does_not_run() {
    let fd = |h: Value| water("frequencies", "RHF", &json!({"hessian": h}));
    let unsupported = |document: &Value, needle: &str| match refused(document) {
        QError::Unsupported { what, .. } => assert!(what.contains(needle), "{what}"),
        other => panic!("expected an unsupported refusal, got {other}"),
    };
    let invalid = |document: &Value, member: &str| match refused(document) {
        QError::InvalidInput { field, .. } => {
            assert_eq!(field, format!("engine.hessian.{member}"));
        }
        other => panic!("expected engine.hessian.{member}, got {other}"),
    };
    unsupported(
        &water("energy", "RHF", &json!({"hessian": {}})),
        "task.prop",
    );
    unsupported(
        &water("optimize", "RHF", &json!({"hessian": {}})),
        "engine.opt.verify",
    );
    // A route canonicalised before the molecular resolver (X2C) refuses it
    // at the identity door too.
    unsupported(
        &water("frequencies", "X2C-RHF", &json!({"hessian": {}})),
        "X2C",
    );
    invalid(&fd(json!({"solver": {}})), "solver");
    invalid(&fd(json!({"lowest_modes": {}})), "lowest_modes");
    invalid(&fd(json!({"polar_tensor": "field"})), "polar_tensor");
    invalid(&fd(json!({"method": "exact"})), "method");
    invalid(
        &fd(json!({"method": "o1numhess", "uncertainty": true})),
        "uncertainty",
    );
    invalid(
        &fd(json!({"method": "o1numhess", "symmetry": true})),
        "symmetry",
    );
    invalid(&fd(json!({"grid_recheck": {}})), "grid_recheck");
    invalid(
        &fd(json!({"richardson": {"capture": 1.5}})),
        "richardson.capture",
    );
    invalid(
        &water("frequencies", "ROHF", &json!({"hessian": {"seeded": true}})),
        "seeded",
    );
    invalid(
        &analytic(&json!({"hessian": {"symmetry": true}})),
        "symmetry",
    );
    invalid(
        &analytic(&json!({"hessian": {"uncertainty": true}})),
        "uncertainty",
    );
    invalid(
        &analytic(&json!({"hessian": {"polar_tensor": "field"}})),
        "polar_tensor",
    );
    invalid(
        &analytic(&json!({"ir_response": "analytic", "hessian": {"polar_tensor": "density"}})),
        "polar_tensor",
    );
    invalid(
        &analytic(&json!({"hessian": {"solver": {"frequency_tolerance": 0.1}}})),
        "solver.frequency_tolerance",
    );
    invalid(
        &analytic(&json!({"hessian": {"solver": {"stopping": "never"}}})),
        "solver.stopping",
    );
    invalid(
        &water(
            "optimize",
            "RHF",
            &json!({"opt": {"verify": true}, "hessian": {"lowest_modes": {}, "symmetry": true}}),
        ),
        "symmetry",
    );
    invalid(
        &water(
            "optimize",
            "RHF",
            &json!({"opt": {"verify": true}, "hessian": {"uncertainty": true}}),
        ),
        "uncertainty",
    );
    // UHF has no field route.
    let mut uhf =
        analytic(&json!({"ir_response": "analytic", "hessian": {"polar_tensor": "field"}}));
    uhf["method"]["method"] = json!("UHF");
    uhf["mol"]["geom"] = json!("O 0 0 0\nH 0 0 0.97\n");
    uhf["mol"]["mult"] = json!(2);
    invalid(&uhf, "polar_tensor");
}
