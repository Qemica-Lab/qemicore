//! The plane-wave continuum solvent through the job layer:
//! `cell.plane_wave.solvation` runs the engine's SCCS cycle
//! (`qemicore_pw::solvation`) and reports its terms.
//!
//! What is held here is the wiring: that a solvated job is the direct engine
//! call to the bit — energy, forces, stress, the re-evaluated decomposition
//! and, with the vacuum reference, the vacuum run and the solvation free
//! energy — with the Poisson certificate in the budget and the model-form
//! error named; that the block is in the identity only when present and is
//! written back fully resolved; and that every combination the continuum is
//! not derived or wired for is refused by name, by the plan in the words of
//! the run. Water in a 9 Bohr box at 4 Ha: far from converged, which does
//! not matter for identities of the numbers the code computes.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::ConfidenceBasis;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::CalcResult;
use qemicore::common::units::Energy;
use qemicore::workflow;
use qemicore::workflow::periodic::plane_wave::solvation as door;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::{Crystal, poscar};
use qemicore_pw::{
    forces,
    scf::{self, Settings},
    solvation::{self, Model},
    stress,
};
use serde_json::{Value, json};

/// Water in a cubic box of 4.8 Angstrom (about 9.07 Bohr).
const WATER: &str = "H2O\n1.0\n4.8 0 0\n0 4.8 0\n0 0 4.8\nO H\n1 2\nDirect\n0.5 0.45 0.5\n0.6578 0.572 0.5\n0.3422 0.572 0.5\n";
/// The same molecule in a tetragonal box.
const WATER_TETRAGONAL: &str = "H2O\n1.0\n4.8 0 0\n0 4.8 0\n0 0 5.4\nO H\n1 2\nDirect\n0.5 0.45 0.5\n0.6578 0.572 0.5\n0.3422 0.572 0.5\n";

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn crystal(ctx: &Ctx, text: &str) -> Crystal {
    poscar::parse(ctx, text, [true; 3]).expect("a crystal")
}

/// A PBE job on `geom` at 4 Ha with the given solvation block and property.
fn job(geom: &str, prop: &str, solvation: Option<Value>) -> Value {
    let mut plane_wave = json!({
        "cutoff_ha": 4.0,
        "kmesh": {"divisions": [1, 1, 1]},
        "allow_low_cutoff": true,
        "extra_bands": 0,
        "max_iterations": 120,
        "energy_tolerance_ha": 1e-9,
        "density_tolerance": 1e-7,
        "davidson": {"tolerance_ha": 1e-8}
    });
    if let Some(block) = solvation {
        plane_wave["solvation"] = block;
    }
    json!({
        "mol": {"geom": geom, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "task": {"prop": prop},
        "cell": {"periodic": [true, true, true], "plane_wave": plane_wave}
    })
}

/// The engine settings [`job`] stands for.
fn settings(model: Option<Model>) -> Settings {
    let mut settings = Settings::new(Energy::hartree(4.0), [1, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 0;
    settings.max_iterations = 120;
    settings.energy_tolerance = 1e-9;
    settings.density_tolerance = 1e-7;
    settings.davidson.tolerance = 1e-8;
    settings.solvation = model;
    settings
}

fn canonical(document: &Value) -> JobSpec {
    workflow::settings::canonical_spec(&spec(document)).expect("canonical")
}

fn canonical_id(document: &Value) -> String {
    canonical(document).content_hash().expect("a hash").short()
}

/// The refusal of `document` from the run and the plan, in the same words.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ctx = Ctx::new();
    let ran = workflow::execute(&ctx, &spec).expect_err("refused before the run id exists");
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.code(), planned.code());
    ran
}

fn run(document: &Value) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), &spec(document)).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    result
}

/// **A solvated gradient job is the direct engine call, to the bit**: the
/// energy with its solvation term, the forces and stress with theirs, the
/// decomposition `solvation::run` re-evaluates, the vacuum reference and
/// the solvation free energy; the Poisson certificate is a one-sided bound
/// in the budget and the model-form error is named as omitted.
#[test]
fn a_solvated_gradient_job_is_the_direct_engine_call() {
    let ctx = Ctx::new();
    let result = run(&job(
        WATER,
        "gradient",
        Some(json!({"vacuum_reference": true})),
    ));
    let water = crystal(&ctx, WATER);
    let ground = scf::run(&ctx, &water, &Pbe, &settings(Some(Model::water()))).unwrap();
    assert!(ground.converged);
    let vacuum = scf::run(&ctx, &water, &Pbe, &settings(None)).unwrap();
    let direct_forces = forces::run(&ctx, &ground).unwrap();
    let direct_stress = stress::run(&ctx, &Pbe, &ground).unwrap();
    let report = solvation::run(&ctx, &ground).unwrap();

    assert_eq!(
        result.energy.total.to_bits(),
        ground.energies.total.to_bits()
    );
    let block = result.plane_wave.as_ref().expect("the block");
    assert_eq!(block.reported, "total");
    assert_eq!(
        block.energies.solvation.to_bits(),
        ground.energies.solvation.to_bits()
    );
    assert!(
        block.energies.solvation < 0.0,
        "{}",
        block.energies.solvation
    );
    let f = block.forces.as_ref().expect("forces");
    assert_eq!(f.total, direct_forces.total);
    assert_eq!(f.solvation.as_ref(), Some(&direct_forces.solvation));
    let s = block.stress.as_ref().expect("stress");
    assert_eq!(s.total_ha_per_bohr3, direct_stress.total);
    assert_eq!(s.solvation, Some(direct_stress.solvation));

    let solvent = block.solvation.as_ref().expect("the solvation block");
    assert_eq!(solvent.preset, "water");
    assert_eq!(
        solvent.electrostatic.to_bits(),
        report.electrostatic.to_bits()
    );
    assert_eq!(solvent.cavitation.to_bits(), report.cavitation.to_bits());
    assert_eq!(
        solvent.pressure_volume.to_bits(),
        report.pressure_volume.to_bits()
    );
    assert_eq!(solvent.total.to_bits(), report.total.to_bits());
    assert_eq!(solvent.surface_bohr2.to_bits(), report.surface.to_bits());
    assert_eq!(solvent.volume_bohr3.to_bits(), report.volume.to_bits());
    assert_eq!(
        solvent.poisson_error.to_bits(),
        report.poisson_error.to_bits()
    );
    assert!(solvent.poisson_error_rigorous);
    assert_eq!(solvent.iterations, report.iterations);
    assert_eq!(solvent.solvent_potential_ha, report.solvent_potential);
    assert_eq!(solvent.ion_overlap.to_bits(), report.ion_overlap.to_bits());
    assert!(solvent.electrolyte_charge.is_none() && solvent.isolated.is_none());
    let reference = solvent.vacuum.expect("the vacuum reference");
    assert_eq!(reference.energy.to_bits(), vacuum.energies.total.to_bits());
    assert_eq!(
        reference.free_energy_solvation.to_bits(),
        (ground.energies.total - vacuum.energies.total).to_bits()
    );
    println!(
        "water at 4 Ha: dG_solv {:.6} Hartree, E_solv {:.6}, poisson bound {:.2e}",
        reference.free_energy_solvation, solvent.total, solvent.poisson_error
    );

    let term = result
        .unc
        .terms
        .iter()
        .find(|t| t.source.as_deref() == Some(door::POISSON_TERM_SOURCE))
        .expect("the Poisson term");
    assert_eq!(term.minus, 0.0);
    assert_eq!(term.plus.to_bits(), report.poisson_error.to_bits());
    assert_eq!(term.basis, ConfidenceBasis::Bound);
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|o| o == door::MODEL_FORM_OMISSION)
    );
}

/// **The block is in the identity only when present, and written back fully
/// resolved**: an empty block and its defaults spelled out are one job, a
/// changed parameter another; the job without the block writes neither key;
/// a custom set and an electrolyte are spelled one way and re-resolve to
/// themselves.
#[test]
fn the_block_enters_the_identity_only_when_present_and_resolved() {
    let plain = canonical(&job(WATER, "energy", None));
    let text = serde_json::to_string(&plain).unwrap();
    assert!(!text.contains("solvation") && !text.contains("fixed_potential"));

    let empty = job(WATER, "energy", Some(json!({})));
    let spelled = job(
        WATER,
        "energy",
        Some(json!({
            "preset": "water", "permittivity": 78.3, "rho_min": 1e-4, "rho_max": 5e-3,
            "surface_tension_dyn_cm": 50.0, "pressure_gpa": -0.35, "ion_spread_bohr": 0.5,
            "tolerance_ha": 1e-10, "smoothing_bohr": 0.0, "surface_floor": 0.0,
            "boundary": "periodic", "start": "immediate", "vacuum_reference": false
        })),
    );
    assert_eq!(canonical_id(&empty), canonical_id(&spelled));
    assert_ne!(
        canonical_id(&empty),
        canonical_id(&job(WATER, "energy", None))
    );
    let changed = job(WATER, "energy", Some(json!({"permittivity": 80.0})));
    assert_ne!(canonical_id(&empty), canonical_id(&changed));
    let delayed = job(
        WATER,
        "energy",
        Some(json!({"start": "delayed", "start_residual": 0.1})),
    );
    assert_ne!(canonical_id(&empty), canonical_id(&delayed));

    let written = canonical(&empty);
    let block = written.cell.as_ref().unwrap().plane_wave.as_ref().unwrap();
    let solvent = block.solvation.as_ref().expect("written back");
    assert_eq!(solvent.surface_tension_dyn_cm, Some(50.0));
    assert_eq!(solvent.vacuum_reference, Some(false));
    assert!(solvent.asymmetry.is_none() && solvent.electrolyte.is_none());

    // An electrolyte: the concentration alone and every default spelled.
    let salt = job(
        WATER,
        "energy",
        Some(json!({"electrolyte": {"concentration_molar": 0.1}})),
    );
    let salt_spelled = job(
        WATER,
        "energy",
        Some(json!({"electrolyte": {
            "concentration_molar": 0.1, "valence": 1.0, "temperature_k": 298.15,
            "response": "linear", "exclusion": [1e-4, 5e-3], "smoothing_bohr": 0.0
        }})),
    );
    assert_eq!(canonical_id(&salt), canonical_id(&salt_spelled));
    let size_modified = job(
        WATER,
        "energy",
        Some(json!({"electrolyte": {
            "concentration_molar": 0.1, "response": "size_modified", "ion_radius_bohr": 3.0
        }})),
    );
    assert_ne!(canonical_id(&salt), canonical_id(&size_modified));

    // A custom set and an asymmetric cavity re-resolve to themselves.
    let custom = job(
        WATER,
        "energy",
        Some(json!({
            "preset": "custom", "permittivity": 33.0, "rho_min": 2e-4, "rho_max": 4e-3,
            "asymmetry": {}
        })),
    );
    let once = canonical(&custom);
    let again = workflow::settings::canonical_spec(&once).expect("idempotent");
    assert_eq!(
        once.content_hash().unwrap().short(),
        again.content_hash().unwrap().short()
    );
    let block = once.cell.as_ref().unwrap().plane_wave.as_ref().unwrap();
    let solvent = block.solvation.as_ref().unwrap();
    assert_eq!(solvent.pressure_gpa, Some(0.0));
    let asymmetry = solvent.asymmetry.expect("CANDLE's values");
    assert_eq!(asymmetry.sensitivity, Some(36.5));
    assert_eq!(asymmetry.width_bohr, Some(0.994));
}

/// **Every combination the continuum is not derived or wired for is refused
/// by name**, by the plan in the words of the run.
#[test]
fn combinations_the_continuum_is_not_derived_for_are_refused() {
    let with = |prop: &str, block: Value| job(WATER, prop, Some(block));
    let names = |document: &Value, needle: &str| {
        let error = refused(document);
        assert!(error.to_string().contains(needle), "{needle}: {error}");
        error
    };
    // A slab keeps the dipole correction by default.
    let mut slab = with("energy", json!({}));
    slab["cell"]["periodic"] = json!([true, true, false]);
    let error = names(&slab, "dipole correction");
    assert_eq!(error.code(), "UNSUPPORTED");
    let mut salted_slab = with(
        "energy",
        json!({"electrolyte": {"concentration_molar": 1.0}}),
    );
    salted_slab["cell"]["periodic"] = json!([true, true, false]);
    names(&salted_slab, "and an electrolyte");
    // The isolated boundary.
    names(
        &with(
            "energy",
            json!({"boundary": "isolated", "electrolyte": {"concentration_molar": 1.0}}),
        ),
        "isolated\" with an electrolyte",
    );
    names(
        &job(
            WATER_TETRAGONAL,
            "energy",
            Some(json!({"boundary": "isolated"})),
        ),
        "outside a cubic cell",
    );
    // Properties that need the continuum's linear response, or are unwired.
    for prop in ["phonons", "dielectric", "downfold"] {
        names(&with(prop, json!({})), &format!("task.prop = {prop:?}"));
    }
    // A non-collinear ground state, and the contract.
    let mut spinor = with("energy", json!({}));
    spinor["cell"]["spin"] = json!("noncollinear");
    names(&spinor, "non-collinear");
    let mut contract = with("energy", json!({}));
    contract["task"]["target"] = json!("5 meV/atom");
    names(&contract, "task.target");
    // A free cell with an asymmetric cavity, the vacuum reference on a
    // relaxation.
    names(&with("optimize", json!({"asymmetry": {}})), "free to move");
    names(
        &with("optimize", json!({"vacuum_reference": true})),
        "vacuum_reference with task.prop = \"optimize\"",
    );
    // Values outside their domain, by member.
    for (block, field) in [
        (
            json!({"preset": "seawater"}),
            "cell.plane_wave.solvation.preset",
        ),
        (
            json!({"preset": "custom"}),
            "cell.plane_wave.solvation.permittivity",
        ),
        (
            json!({"rho_min": 1e-2}),
            "cell.plane_wave.solvation.rho_min",
        ),
        (
            json!({"electrolyte": {"concentration_molar": -1.0}}),
            "cell.plane_wave.solvation.electrolyte.concentration_molar",
        ),
        (
            json!({"start": "delayed", "start_residual": 0.0}),
            "cell.plane_wave.solvation.start_residual",
        ),
    ] {
        let error = refused(&with("energy", block));
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains(field), "{field}: {error}");
    }
}
