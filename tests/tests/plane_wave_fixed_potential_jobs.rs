//! The grand-canonical plane-wave run through the job layer:
//! `cell.plane_wave.fixed_potential` drives the cell charge until the Fermi
//! level, measured from the bulk electrolyte of the continuum, is on target
//! (`qemicore_pw::fixed_potential`).
//!
//! What is held here is the wiring: that the job is the direct engine call
//! to the bit — every cycle, the reported state, its charge and electron
//! count — with the potential against the solvent far field and, on request,
//! against the SHE of Kelly, Cramer and Truhlar; that the block is written
//! back fully resolved; and that what the loop needs (an electrolyte, a
//! smearing, an unpolarised run, the energy or forces) is refused by name
//! otherwise. A hydrogen atom in a 9 Bohr box at 4 Ha with the electrostatic
//! water model, as the engine's own test.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::units::{Energy, HARTREE_PER_EV};
use qemicore::workflow;
use qemicore_dft::functional::pbe::Pbe;
use qemicore_pbc::poscar;
use qemicore_pw::{
    fixed_potential::{self, Target},
    occupations::Occupations,
    scf::{self, Settings},
    solvation::{Electrolyte, Model},
};
use serde_json::{Value, json};

/// A hydrogen atom in a cubic box of 4.8 Angstrom.
const HYDROGEN: &str = "H\n1.0\n4.8 0 0\n0 4.8 0\n0 0 4.8\nH\n1\nDirect\n0.5 0.5 0.5\n";

/// The solvation block: the water dielectric with a 1 M salt.
fn solvent() -> Value {
    json!({"preset": "electrostatic", "electrolyte": {"concentration_molar": 1.0}})
}

/// A smeared PBE job on the atom with `fixed`, when given.
fn job(prop: &str, solvation: Option<Value>, fixed: Option<Value>) -> Value {
    let mut plane_wave = json!({
        "cutoff_ha": 4.0,
        "kmesh": {"divisions": [1, 1, 1]},
        "allow_low_cutoff": true,
        "extra_bands": 4,
        "occupations": {"kind": "gaussian", "width_ha": 0.01},
        "max_iterations": 120,
        "energy_tolerance_ha": 1e-9,
        "density_tolerance": 1e-6,
        "davidson": {"tolerance_ha": 1e-9}
    });
    if let Some(block) = solvation {
        plane_wave["solvation"] = block;
    }
    if let Some(block) = fixed {
        plane_wave["fixed_potential"] = block;
    }
    json!({
        "mol": {"geom": HYDROGEN, "format": "poscar"},
        "method": {"method": "PW-DFT", "functional": "PBE"},
        "task": {"prop": prop},
        "cell": {"periodic": [true, true, true], "plane_wave": plane_wave}
    })
}

/// The engine settings [`job`] stands for, with [`solvent`].
fn settings() -> Settings {
    let mut settings = Settings::new(Energy::hartree(4.0), [1, 1, 1]);
    settings.allow_low_cutoff = true;
    settings.extra_bands = 4;
    settings.occupations = Occupations::Gaussian { width: 0.01 };
    settings.max_iterations = 120;
    settings.energy_tolerance = 1e-9;
    settings.density_tolerance = 1e-6;
    settings.davidson.tolerance = 1e-9;
    settings.solvation = Some(Model {
        electrolyte: Some(Electrolyte::monovalent(1.0)),
        ..Model::electrostatic(78.3)
    });
    settings
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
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
    let ctx = Ctx::new();
    let ran = workflow::execute(&ctx, &spec).expect_err("refused before the run id exists");
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.code(), planned.code());
    ran
}

/// **A fixed-potential job is the direct loop, to the bit**: 20 meV below
/// the neutral atom's electron potential, every cycle, the reported state's
/// free energy, charge and electron count are the engine's, the electrode
/// potential is minus the electron potential, and against the SHE it is
/// that less 4.28 V.
#[test]
fn a_fixed_potential_job_is_the_direct_loop() {
    let ctx = Ctx::new();
    let atom = poscar::parse(&ctx, HYDROGEN, [true; 3]).unwrap();
    let neutral = scf::run(&ctx, &atom, &Pbe, &settings()).unwrap();
    let start = neutral.fermi_levels[0] - neutral.solvation.unwrap().solvent_potential.unwrap();
    let target_ev = start / HARTREE_PER_EV - 0.02;
    let result = workflow::execute(
        &ctx,
        &spec(&job(
            "energy",
            Some(solvent()),
            Some(json!({
                "electron_potential_ev": target_ev,
                "tolerance_ev": 0.005,
                "max_cycles": 6,
                "electrode_reference": "she-kelly2006"
            })),
        )),
    )
    .expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);

    let mut target = Target::new(target_ev * HARTREE_PER_EV);
    target.tolerance = 0.005 * HARTREE_PER_EV;
    target.max_cycles = 6;
    let direct = fixed_potential::run(&ctx, &atom, &Pbe, &settings(), &target).unwrap();
    assert!(direct.converged);

    assert_eq!(
        result.energy.total.to_bits(),
        direct.ground.energies.free.to_bits()
    );
    let block = result.plane_wave.as_ref().expect("the block");
    let record = block.fixed_potential.as_ref().expect("the loop's record");
    assert!(record.converged);
    assert_eq!(record.cycles.len(), direct.cycles.len());
    for (job, engine) in record.cycles.iter().zip(&direct.cycles) {
        assert_eq!(job.charge.to_bits(), engine.charge.to_bits());
        assert_eq!(job.fermi_level_ha.to_bits(), engine.fermi_level.to_bits());
        assert_eq!(
            job.grand_potential.to_bits(),
            engine.grand_potential.to_bits()
        );
    }
    let last = direct.cycles.last().unwrap();
    assert_eq!(record.charge.to_bits(), last.charge.to_bits());
    assert!(
        record.charge > 0.0,
        "a lower Fermi level takes electrons away"
    );
    assert_eq!(
        record.electrons.to_bits(),
        direct.ground.electrons.to_bits()
    );
    let mu = last.electron_potential / HARTREE_PER_EV;
    assert_eq!(record.electron_potential_ev.to_bits(), mu.to_bits());
    assert_eq!(record.electrode_potential_v.to_bits(), (-mu).to_bits());
    let she = record.against_reference.as_ref().expect("against the SHE");
    assert_eq!(she.absolute_potential_v, 4.28);
    assert_eq!(she.electrode_potential_v.to_bits(), (-mu - 4.28).to_bits());
    assert!(record.reference.contains("solvent far field"));
    // The continuum's own block on the reported state.
    let solvent = block.solvation.as_ref().expect("the solvation block");
    let charge = solvent.electrolyte_charge.expect("an electrolyte");
    assert!((charge + record.charge).abs() < 1e-3, "{charge}");
    println!(
        "H atom: {} cycles to charge {:+.5} e, U = {:.4} V vs solvent, {:.4} V vs SHE",
        record.cycles.len(),
        record.charge,
        record.electrode_potential_v,
        she.electrode_potential_v
    );
}

/// **The block is written back fully resolved**: the target alone and every
/// default spelled out are one job; another target or a named reference is
/// another.
#[test]
fn the_loop_enters_the_identity_resolved() {
    let short = job(
        "energy",
        Some(solvent()),
        Some(json!({"electron_potential_ev": -6.4})),
    );
    let spelled = job(
        "energy",
        Some(solvent()),
        Some(json!({
            "electron_potential_ev": -6.4, "tolerance_ev": 0.001, "max_cycles": 12,
            "capacitance_e_per_ev": 1.0, "max_step_e": 0.5
        })),
    );
    assert_eq!(canonical_id(&short), canonical_id(&spelled));
    assert_ne!(
        canonical_id(&short),
        canonical_id(&job("energy", Some(solvent()), None))
    );
    assert_ne!(
        canonical_id(&short),
        canonical_id(&job(
            "energy",
            Some(solvent()),
            Some(json!({"electron_potential_ev": -6.5}))
        ))
    );
    assert_ne!(
        canonical_id(&short),
        canonical_id(&job(
            "energy",
            Some(solvent()),
            Some(json!({"electron_potential_ev": -6.4, "electrode_reference": "she-kelly2006"}))
        ))
    );
}

/// **What the loop needs is refused by name otherwise**, by the plan in the
/// words of the run.
#[test]
fn what_the_loop_needs_is_refused_by_name() {
    let target = || Some(json!({"electron_potential_ev": -6.4}));
    let names = |document: &Value, needle: &str| {
        let error = refused(document);
        assert!(error.to_string().contains(needle), "{needle}: {error}");
        error
    };
    names(
        &job("energy", None, target()),
        "without cell.plane_wave.solvation",
    );
    names(
        &job("energy", Some(json!({"preset": "electrostatic"})), target()),
        "without an electrolyte",
    );
    let mut fixed = job("energy", Some(solvent()), target());
    fixed["cell"]["plane_wave"]
        .as_object_mut()
        .unwrap()
        .remove("occupations");
    names(&fixed, "fixed occupations");
    let mut polarised = job("energy", Some(solvent()), target());
    polarised["cell"]["plane_wave"]["spin"] = json!({"polarised": true, "initial_moment": 1.0});
    names(&polarised, "spin-polarised");
    names(
        &job("optimize", Some(solvent()), target()),
        "fixed_potential with task.prop = \"optimize\"",
    );
    let mut reference = solvent();
    reference["vacuum_reference"] = json!(true);
    names(
        &job("energy", Some(reference), target()),
        "vacuum_reference with",
    );
    for (block, field) in [
        (
            json!({"electron_potential_ev": -6.4, "tolerance_ev": 0.0}),
            "tolerance_ev",
        ),
        (
            json!({"electron_potential_ev": -6.4, "max_cycles": 0}),
            "max_cycles",
        ),
        (
            json!({"electron_potential_ev": -6.4, "electrode_reference": "she"}),
            "electrode_reference",
        ),
    ] {
        let error = refused(&job("energy", Some(solvent()), Some(block)));
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(
            error
                .to_string()
                .contains(&format!("cell.plane_wave.fixed_potential.{field}")),
            "{field}: {error}"
        );
    }
}
