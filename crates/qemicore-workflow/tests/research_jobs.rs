//! MP2-F12, molecular G₀W₀/BSE (research track) and Born–Oppenheimer
//! molecular dynamics through `qemicore_workflow::execute`, `plan` and the
//! canonical document.
//!
//! The methods are validated where they live (`qemicore-corr/tests/mp2_f12.rs`,
//! `qemicore-corr/tests/gw.rs`, `qemicore-opt`'s MD tests). What is held
//! here is the wiring: a `JobSpec` naming one reaches the method with the
//! reference it describes, the numbers are those of the PySCF fixtures the
//! libraries are held to (read from the library's own committed files, not
//! regenerated), the run id is the request's and not the job underneath,
//! the resolved blocks are written back, and every request the routes
//! cannot answer is refused by name, the same from the run, the plan and the
//! identity-bearing document.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    reason = "energies are compared to the bit; one scenario per function; documents built by value"
)]

#[rustfmt::skip]
#[allow(clippy::unreadable_literal, dead_code, unreachable_pub)]
#[path = "../../qemicore-corr/tests/fixtures/mp2_f12_pyscf.rs"]
mod f12_fixture;

#[rustfmt::skip]
#[allow(clippy::unreadable_literal, dead_code, unreachable_pub)]
#[path = "../../qemicore-corr/tests/fixtures/gw_pyscf.rs"]
mod gw_fixture;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, Status};
use qemicore_workflow::{execute, plan, settings};
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const HOMO: usize = 4;
const LUMO: usize = 5;

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job")
}

fn run(document: &Value) -> CalcResult {
    let result = execute(&Ctx::new(), &spec(document)).expect("a result");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result
}

fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = execute(&Ctx::new(), &spec).expect_err("refused");
    let planned = plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

fn helium(method: Value) -> Value {
    json!({
        "mol": {"geom": "He 0 0 0"},
        "method": method,
        "engine": {"convergence": 1e-10, "max_iterations": 200},
        "task": {"prop": "energy"}
    })
}

#[test]
fn an_mp2_f12_job_is_the_rhf_job_plus_the_library_correction() {
    let document = helium(json!({"method": "MP2-F12", "basis": "cc-pVDZ"}));
    let result = run(&document);
    let (scf, mp2, f12, singles, ncabs) = f12_fixture::HELIUM;
    let info = result.correlation.as_ref().expect("a correlation block");
    let block = info.f12.as_deref().expect("the F12 block");
    assert_eq!(block.track, "research");
    assert!(
        (result.energy.scf - scf).abs() < 1e-8,
        "SCF {}",
        result.energy.scf
    );
    assert!((block.mp2 - mp2).abs() < 1e-9, "MP2 {}", block.mp2);
    // The fixture is 3*C(FIX): PySCF's module has no coupling term.
    let fixed = block.f12 - block.ebc_coupling;
    assert!((fixed - f12).abs() < 1e-9, "F12 {fixed}");
    assert!((block.cabs_singles - singles).abs() < 1e-9);
    assert_eq!(block.cabs.retained, ncabs);
    assert_eq!(block.cabs.auxiliary, "cc-pVDZ-RIFIT");
    assert_eq!(result.energy.correlation, Some(block.correlation));
    assert_eq!(
        result.energy.total.to_bits(),
        (result.energy.scf + block.correlation).to_bits()
    );
    assert_eq!(block.total.to_bits(), result.energy.total.to_bits());
    assert_eq!(info.same_spin + info.opposite_spin, block.mp2);
    // The method's four heuristic terms ride on the SCF's own.
    assert!(result.unc.terms.len() >= 4);
    assert_eq!(result.plan.level, "MP2-F12/cc-pVDZ");
    // The run id is the request's, the energy job's is another.
    let rhf = run(&helium(json!({"method": "RHF", "basis": "cc-pVDZ"})));
    assert_ne!(rhf.run.id, result.run.id);
    assert_eq!(rhf.energy.scf.to_bits(), result.energy.scf.to_bits());
    // The resolved block is written back, and a spelled-out default is the
    // same identity.
    let canonical = settings::canonical_spec(&spec(&document)).expect("canonical");
    let written = canonical.method.f12.as_deref().expect("written back");
    assert_eq!(written.gamma, Some(1.0));
    assert_eq!(written.ri_basis.as_deref(), Some("cc-pVDZ-RIFIT"));
    assert_eq!(written.cabs_threshold, Some(1e-8));
    assert_eq!(canonical.method.method, "MP2-F12");
    let spelled = helium(json!({"method": "MP2-F12", "basis": "cc-pVDZ",
        "f12": {"gamma": 1.0, "ri_basis": "cc-pvdz-rifit"}}));
    assert_eq!(
        settings::canonical_spec(&spec(&spelled))
            .unwrap()
            .content_hash()
            .unwrap(),
        canonical.content_hash().unwrap()
    );
    let planned = plan(&spec(&document), u64::MAX).expect("a plan");
    assert_eq!(planned.run_id, result.run.id);
    assert!(planned.plan.rationale.contains("MP2-F12"));
    let report = qemicore_common::report::markdown::render(&result).expect("report");
    assert!(report.contains("MP2-F12 (research track)"), "{report}");
}

#[test]
fn what_mp2_f12_cannot_answer_is_refused_by_name() {
    let mut open = helium(json!({"method": "MP2-F12", "basis": "cc-pVDZ"}));
    open["mol"] = json!({"geom": "H 0 0 0", "mult": 2});
    let error = refused(&open);
    assert!(error.to_string().contains("open shell"), "{error}");
    let ways = qemicore_workflow::remediation::for_error(&error, &spec(&open));
    assert!(!ways.is_empty());

    let frozen = helium(json!({"method": "MP2-F12", "basis": "cc-pVDZ", "frozen_core": 1}));
    assert!(refused(&frozen).to_string().contains("frozen core"));

    let dft = helium(json!({"method": "MP2-F12", "basis": "cc-pVDZ", "functional": "PBE"}));
    assert!(refused(&dft).to_string().contains("functional"));

    let mut gradient = helium(json!({"method": "MP2-F12", "basis": "cc-pVDZ"}));
    gradient["task"]["prop"] = json!("gradient");
    assert!(refused(&gradient).to_string().contains("task.prop"));

    let orphan = helium(json!({"method": "MP2", "basis": "cc-pVDZ", "f12": {"gamma": 1.2}}));
    assert!(
        matches!(refused(&orphan), QError::InvalidInput { field, .. } if field == "method.f12")
    );

    let unmatched = helium(json!({"method": "MP2-F12", "basis": "6-31G"}));
    assert!(
        matches!(refused(&unmatched), QError::InvalidInput { field, .. } if field == "method.f12.ri_basis")
    );
    let negative = helium(json!({"method": "MP2-F12", "basis": "cc-pVDZ", "f12": {"gamma": -1.0}}));
    assert!(
        matches!(refused(&negative), QError::InvalidInput { field, .. } if field == "method.f12.gamma")
    );
    let df = json!({
        "mol": {"geom": "He 0 0 0"},
        "method": {"method": "MP2-F12", "basis": "cc-pVDZ"},
        "engine": {"fock": "df"}
    });
    assert!(refused(&df).to_string().contains("density fitting"));
}

fn water(gw: Value) -> Value {
    json!({
        "mol": {"geom": WATER},
        "method": {"method": "RHF", "basis": "cc-pVDZ"},
        "engine": {"convergence": 1e-10, "max_iterations": 200},
        "task": {"prop": "gw", "gw": gw}
    })
}

#[test]
fn a_g0w0_job_on_water_matches_the_pyscf_fixture_through_the_job_layer() {
    let f = &gw_fixture::HF;
    // Continuation over cc-pVDZ-RIFIT, iterative: the defaults.
    let document = water(json!({"bse": {"nstates": 3, "tda": true}}));
    let result = run(&document);
    assert!((result.energy.scf - f.energy).abs() < 1e-8);
    let block = result.gw.as_deref().expect("a gw block");
    assert_eq!(block.track, "research");
    assert_eq!(block.reference, "RHF");
    assert_eq!(block.frequency, "ac");
    let level = |orbital: usize| {
        block
            .quasiparticles
            .iter()
            .find(|q| q.orbital == orbital)
            .expect("computed")
            .energy
    };
    println!(
        "AC: HOMO {:.10} ({:+.2e}) LUMO {:.10} ({:+.2e})",
        level(HOMO),
        level(HOMO) - f.ac_iter.0,
        level(LUMO),
        level(LUMO) - f.ac_iter.1
    );
    assert!((level(HOMO) - f.ac_iter.0).abs() < 1e-7);
    assert!((level(LUMO) - f.ac_iter.1).abs() < 1e-7);
    assert_eq!(block.ionisation_potential, Some(-level(HOMO)));
    assert!(
        block.interaction.contains("cc-pVDZ-RIFIT"),
        "{}",
        block.interaction
    );
    assert_eq!(block.rank, gw_fixture::NAUX);
    // The BSE on the scissored spectrum: singlets, ascending, below the
    // quasiparticle gap's neighbourhood and positive.
    let bse = block.bse.as_ref().expect("bse");
    assert_eq!(bse.excitations.len(), 3);
    assert!(bse.tda && bse.spin == "singlet");
    assert!(bse.excitations[0].energy > 0.0);
    assert!(
        bse.excitations
            .windows(2)
            .all(|w| w[0].energy <= w[1].energy)
    );
    assert!(bse.excitations[0].energy < bse.quasiparticle_gap);
    // The energy job underneath is unchanged and its id is not this one.
    let mut energy = water(Value::Null);
    energy["task"] = json!({"prop": "energy"});
    let plain = run(&energy);
    assert_eq!(plain.energy.total.to_bits(), result.energy.total.to_bits());
    assert_ne!(plain.run.id, result.run.id);
    // Written back.
    let canonical = settings::canonical_spec(&spec(&document)).expect("canonical");
    let written = canonical.task.gw.as_deref().expect("written back");
    assert_eq!(written.frequency.as_deref(), Some("ac"));
    assert_eq!(written.interaction.as_deref(), Some("ri"));
    assert_eq!(written.auxiliary.as_deref(), Some("cc-pVDZ-RIFIT"));
    assert_eq!(written.bse.and_then(|b| b.nstates), Some(3));
    let report = qemicore_common::report::markdown::render(&result).expect("report");
    assert!(report.contains("G0W0 quasiparticles (research track)"));
    assert!(report.contains("Bethe–Salpeter"));
}

#[test]
fn the_exact_g0w0_over_a_cholesky_interaction_matches_the_fixture() {
    let f = &gw_fixture::HF;
    let result = run(&water(json!({
        "frequency": "exact", "interaction": "cholesky", "solution": "linearised"
    })));
    let block = result.gw.as_deref().expect("a gw block");
    let level = |orbital: usize| {
        block
            .quasiparticles
            .iter()
            .find(|q| q.orbital == orbital)
            .expect("computed")
            .energy
    };
    assert!((level(HOMO) - f.exact_lin.0).abs() < 1e-7);
    assert!((level(LUMO) - f.exact_lin.1).abs() < 1e-7);
    let lowest = block.lowest_excitation.expect("rpa");
    assert!((lowest - f.rpa_lowest).abs() < 1e-6);
}

#[test]
fn what_g0w0_cannot_answer_is_refused_by_name() {
    let mut open = water(Value::Null);
    open["mol"] = json!({"geom": "O 0 0 0\nH 0 0 0.97", "mult": 2});
    open["method"]["method"] = json!("UHF");
    assert!(refused(&open).to_string().contains("open shell"));
    let mut correlated = water(Value::Null);
    correlated["method"]["method"] = json!("MP2");
    assert!(refused(&correlated).to_string().contains("method.method"));
    let mut meta = water(Value::Null);
    meta["method"]["functional"] = json!("SCAN");
    assert_eq!(refused(&meta).code(), "UNSUPPORTED");
    let mut orphan = water(json!({"frequency": "ac"}));
    orphan["task"]["prop"] = json!("energy");
    assert!(matches!(refused(&orphan), QError::InvalidInput { field, .. } if field == "task.gw"));
    let bad = water(json!({"frequency": "contour"}));
    assert!(
        matches!(refused(&bad), QError::InvalidInput { field, .. } if field == "task.gw.frequency")
    );
    let stray = water(json!({"selected": [4]}));
    assert!(
        matches!(refused(&stray), QError::InvalidInput { field, .. } if field == "task.gw.selected")
    );
    let mut solvent = water(Value::Null);
    solvent["method"]["solvent"] = json!("water");
    assert!(refused(&solvent).to_string().contains("solvent"));
}

fn hydrogen_md(md: Value) -> Value {
    json!({
        "mol": {"geom": "H 0 0 0\nH 0 0 0.74"},
        "method": {"method": "RHF", "basis": "STO-3G"},
        "rng_seed": 7,
        "task": {"prop": "md", "md": md}
    })
}

#[test]
fn twenty_nve_steps_of_h2_conserve_energy_and_replay_to_the_bit() {
    let document = hydrogen_md(json!({"steps": 20}));
    let result = execute(&Ctx::new(), &spec(&document)).expect("a result");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let block = result.md.as_deref().expect("an md block");
    assert_eq!(block.thermostat, "nve");
    assert_eq!(block.steps, 20);
    assert_eq!(block.seed, 7, "the job's rng_seed");
    assert_eq!(block.evaluations, 21);
    // Frames 0, 10 and 20.
    assert_eq!(
        block.frames.iter().map(|f| f.step).collect::<Vec<_>>(),
        [0, 10, 20]
    );
    // The first frame is the gradient job's structure and energy.
    assert_eq!(
        block.frames[0].potential.to_bits(),
        result.energy.total.to_bits()
    );
    let gradient = result.gradient.as_ref().expect("the gradient job's block");
    assert_eq!(block.frames[0].gradient, gradient.components);
    // Velocity Verlet with converged forces: the conserved quantity moves by
    // O(dt^2), far below a millihartree.
    assert!(
        block.diagnostics.max_deviation < 1e-4,
        "{}",
        block.diagnostics.max_deviation
    );
    assert_eq!(block.gradient_error, 1e-8);
    // Twenty steps are too few for a blocking analysis, and the result says so.
    assert!(block.samples.is_none());
    assert!(result.warnings.iter().any(|w| w.code == "MD_WARNING"));
    // The same request is the same trajectory, bit for bit.
    let again = execute(&Ctx::new(), &spec(&document)).expect("a result");
    let other = again.md.as_deref().expect("md");
    for (a, b) in block.frames.iter().zip(&other.frames) {
        assert_eq!(a, b);
    }
    assert_eq!(again.run.id, result.run.id);
    // Another seed is another identity; the seed is written back.
    let canonical = settings::canonical_spec(&spec(&document)).expect("canonical");
    let written = canonical.task.md.as_deref().expect("written back");
    assert_eq!(written.seed, Some(7));
    assert_eq!(written.thermostat.as_deref(), Some("nve"));
    assert_eq!(written.dt_fs, Some(qemicore_opt::md::DT_FS));
    let mut reseeded = document.clone();
    reseeded["task"]["md"]["seed"] = json!(8);
    assert_ne!(
        settings::canonical_spec(&spec(&reseeded))
            .unwrap()
            .content_hash()
            .unwrap(),
        canonical.content_hash().unwrap()
    );
    let report = qemicore_common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Born–Oppenheimer molecular dynamics"));
}

#[test]
fn what_md_cannot_answer_is_refused_by_name() {
    let mut cell = hydrogen_md(json!({"steps": 2}));
    cell["cell"] = json!({"periodic": [true, true, true]});
    assert!(refused(&cell).to_string().contains("periodic cell"));
    let mut mp2 = hydrogen_md(json!({"steps": 2}));
    mp2["method"]["method"] = json!("MP2");
    let error = refused(&mp2);
    assert!(error.to_string().contains("method.method"), "{error}");
    assert!(!qemicore_workflow::remediation::for_error(&error, &spec(&mp2)).is_empty());
    let mut orphan = hydrogen_md(json!({"steps": 2}));
    orphan["task"]["prop"] = json!("energy");
    assert!(matches!(refused(&orphan), QError::InvalidInput { field, .. } if field == "task.md"));
    let unknown = hydrogen_md(json!({"thermostat": "nose_hoover"}));
    assert!(
        matches!(refused(&unknown), QError::InvalidInput { field, .. } if field == "task.md.thermostat")
    );
    let stray = hydrogen_md(json!({"friction_per_fs": 0.1}));
    assert!(
        matches!(refused(&stray), QError::InvalidInput { field, .. } if field == "task.md.friction_per_fs")
    );
    let cold = hydrogen_md(json!({"thermostat": "bussi", "temperature_k": 0.0}));
    assert!(
        matches!(refused(&cold), QError::InvalidInput { field, .. } if field == "task.md.temperature_k")
    );
}
