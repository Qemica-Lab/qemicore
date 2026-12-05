//! The molecular SCCS continuum through the job layer:
//! `method.continuum.sccs` converges a Hartree–Fock or Kohn–Sham field in
//! the plane-wave engine's density-switched dielectric
//! (`qemicore_solv::sccs::molecular`).
//!
//! What is held here is the wiring: that the job is the direct library call
//! to the bit — the solvated and gas-phase fields and the decomposition at
//! the solvated density — with the solve's estimate in the budget and the
//! box quadrature and the model form named; that the block is in the
//! identity only when present and written back fully resolved; and that
//! every request the continuum cannot answer is refused by name, by the plan
//! in the words of the run. Water in RHF/STO-3G on a coarse box.

#![allow(clippy::float_cmp, reason = "tests compare library output to the bit")]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::ConfidenceBasis;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{Exclusion, Status};
use qemicore::common::units::Length;
use qemicore::workflow;
use qemicore::workflow::environment as door;
use qemicore_basis::BasisSet;
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_scf::ScfSettings;
use qemicore_scf::stability::{StabilityMode, StabilitySettings};
use qemicore_solv::sccs::molecular::{self, Settings};

/// Water at the geometry of the plane-wave test, in Bohr.
const WATER_BOHR: [(&str, [f64; 3]); 3] = [
    ("O", [0.0, 0.0, 0.0]),
    ("H", [1.430_9, 1.106_6, 0.0]),
    ("H", [-1.430_9, 1.106_6, 0.0]),
];

fn xyz() -> String {
    WATER_BOHR
        .iter()
        .map(|(symbol, [x, y, z])| {
            format!(
                "{symbol} {:.18} {:.18} {:.18}",
                Length::bohr(*x).as_angstrom(),
                Length::bohr(*y).as_angstrom(),
                Length::bohr(*z).as_angstrom()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn molecule(charge: i32, multiplicity: u32) -> Molecule {
    let geom = xyz();
    qemicore_mol::io::parse(
        &geom,
        qemicore_mol::io::Format::classify(&geom).expect("format"),
        charge,
        multiplicity,
    )
    .expect("molecule")
}

/// A job on water: `charge`, the method block's members after the method
/// and basis, and whatever follows.
fn job(charge: i32, method: &str, rest: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{},"charge":{charge},"mult":{}}},"method":{{"method":"{}","basis":"STO-3G"{}{method}}},"engine":{{"convergence":1e-6,"max_iterations":200}}{}{rest}}}"#,
        serde_json::to_string(&xyz()).unwrap(),
        if charge % 2 == 0 { 1 } else { 2 },
        if charge % 2 == 0 { "RHF" } else { "UHF" },
        if method.is_empty() { "" } else { "," },
        if rest.is_empty() { "" } else { "," },
    );
    JobSpec::from_json(&json).expect("job document")
}

/// The coarse box of the library's debug tests.
const COARSE: &str =
    r#""continuum":{"sccs":{"grid":{"spacing_bohr":0.5,"margin_bohr":6.0},"tolerance":1e-11}}"#;

fn scf() -> ScfSettings {
    ScfSettings {
        convergence: 1e-6,
        max_iterations: 200,
        stability: StabilitySettings {
            mode: StabilityMode::Off,
            ..StabilitySettings::default()
        },
        ..ScfSettings::default()
    }
}

fn canonical_id(spec: &JobSpec) -> String {
    workflow::settings::canonical_spec(spec)
        .expect("canonical")
        .content_hash()
        .expect("a hash")
        .short()
}

/// The error a job ends in, from the plan and the run, in the same words.
fn refused(spec: &JobSpec) -> QError {
    let ctx = Ctx::new();
    let ran = match workflow::execute(&ctx, spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was expected to be refused"),
    };
    let planned = workflow::plan(spec, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.code(), planned.code());
    ran
}

/// **An SCCS energy job is the direct library call, to the bit**: the
/// solvated field with the continuum, the gas-phase field, the decomposition
/// at the solvated density; the level names the model, the solve's estimate
/// is a numeric term and the box quadrature and the model form are named as
/// omitted.
#[test]
fn an_sccs_energy_job_is_the_direct_library_call() {
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let result = workflow::execute(&ctx, &job(0, COARSE, "")).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");

    let mol = molecule(0, 1);
    let basis = BasisSet::build("sto-3g", &mol).unwrap();
    let settings = Settings {
        spacing: 0.5,
        margin: 6.0,
        tolerance: 1e-11,
        ..Settings::water()
    };
    let term = molecular::run(&ctx, &mol, &basis, settings).unwrap();
    // The two fields as the job converges them: the gas phase first, the
    // continuum's from its orbitals, on one preparation.
    let (gas, solvated) = qemicore_scf::guess::guided::rhf_after_reference(
        &ctx,
        &ctx.child("gas-phase"),
        &mol,
        &basis,
        &engine,
        scf(),
        None,
        Some(&term),
    )
    .expect("the two fields");
    let solvated = solvated.result;
    let report = term.report(&ctx, &solvated.density).unwrap();

    assert_eq!(
        result.energy.total.to_bits(),
        solvated.energy_total.to_bits()
    );
    assert!(result.plan.level.contains("+SCCS"), "{}", result.plan.level);
    let block = result.solvation.as_ref().expect("the solvation block");
    assert_eq!(block.model, "sccs");
    assert_eq!(block.dielectric, 78.3);
    assert_eq!(block.energy_gas.to_bits(), gas.energy_total.to_bits());
    assert_eq!(
        block.free_energy_electrostatic.to_bits(),
        (solvated.energy_total - gas.energy_total).to_bits()
    );
    assert_eq!(block.non_electrostatic, Exclusion::Included);
    assert_eq!(
        (block.radius_scale, block.frequency, block.surface_elements),
        (0.0, 0, 0)
    );
    let sccs = block.sccs.as_ref().expect("the sccs block");
    assert_eq!(sccs.preset, "water");
    assert_eq!(sccs.electrostatic.to_bits(), report.electrostatic.to_bits());
    assert_eq!(sccs.cavitation.to_bits(), report.cavitation.to_bits());
    assert_eq!(
        sccs.pressure_volume.to_bits(),
        report.pressure_volume.to_bits()
    );
    assert_eq!(sccs.total.to_bits(), report.total.to_bits());
    assert_eq!(sccs.surface.to_bits(), report.surface.to_bits());
    assert_eq!(sccs.volume.to_bits(), report.volume.to_bits());
    assert_eq!(sccs.poisson_error.to_bits(), report.poisson_error.to_bits());
    assert_eq!(sccs.face_density.to_bits(), report.face_density.to_bits());
    assert_eq!(sccs.dims, term.grid().dims());
    assert_eq!(block.cavity_area.to_bits(), report.surface.to_bits());
    assert_eq!(
        block.reaction_field_energy.to_bits(),
        report.electrostatic.to_bits()
    );
    println!(
        "water RHF/STO-3G SCCS at 0.5 Bohr: dG {:.6} Hartree; E_el {:.6}, cav {:.6}, pV {:.6}",
        block.free_energy_electrostatic, sccs.electrostatic, sccs.cavitation, sccs.pressure_volume
    );

    let term = result
        .unc
        .terms
        .iter()
        .find(|t| t.source.as_deref() == Some(door::SCCS_POISSON_SOURCE))
        .expect("the Poisson term");
    assert_eq!(term.plus.to_bits(), report.poisson_error.to_bits());
    assert_eq!(term.basis, ConfidenceBasis::Heuristic);
    for omission in [door::SCCS_GRID_OMISSION, door::SCCS_MODEL_FORM_OMISSION] {
        assert!(result.unc.omitted.iter().any(|o| o == omission));
    }
    assert!(
        !result
            .unc
            .omitted
            .iter()
            .any(|o| o == door::DISCRETISATION_OMISSION)
    );
}

/// **The block is in the identity only when present, and written back fully
/// resolved**: an empty block and its defaults spelled out are one job; the
/// gas-phase job writes no continuum; another box or preset is another job,
/// and the library's presets are the job's to the bit.
#[test]
fn the_block_enters_the_identity_only_when_present_and_resolved() {
    let gas = workflow::settings::canonical_spec(&job(0, "", "")).unwrap();
    assert!(gas.method.continuum.is_none());
    let empty = job(0, r#""continuum":{"sccs":{}}"#, "");
    let spelled = job(
        0,
        r#""continuum":{"sccs":{"preset":"water","permittivity":78.3,"rho_min":1e-4,"rho_max":5e-3,"surface_tension_dyn_cm":50.0,"pressure_gpa":-0.35,"grid":{"spacing_bohr":0.25,"margin_bohr":7.0},"tolerance":1e-13}}"#,
        "",
    );
    assert_eq!(canonical_id(&empty), canonical_id(&spelled));
    assert_ne!(canonical_id(&empty), canonical_id(&job(0, "", "")));
    assert_ne!(canonical_id(&empty), canonical_id(&job(0, COARSE, "")));
    let electrostatic = job(0, r#""continuum":{"sccs":{"preset":"electrostatic"}}"#, "");
    assert_ne!(canonical_id(&empty), canonical_id(&electrostatic));

    // Written back with every member; the electrostatic preset has no
    // cavitation or pressure term.
    let written = workflow::settings::canonical_spec(&electrostatic).unwrap();
    let block = written
        .method
        .continuum
        .as_ref()
        .and_then(|c| c.sccs.as_ref())
        .expect("written back");
    assert_eq!(block.preset.as_deref(), Some("electrostatic"));
    assert_eq!(block.surface_tension_dyn_cm, Some(0.0));
    assert_eq!(block.pressure_gpa, Some(0.0));
    assert_eq!(block.tolerance, Some(1e-13));
    let grid = block.grid.expect("the box");
    assert_eq!(
        (grid.spacing_bohr, grid.margin_bohr),
        (Some(0.25), Some(7.0))
    );
    // An ion is admitted at the spacing the library resolves it at.
    let ion = job(
        1,
        r#""continuum":{"sccs":{"grid":{"spacing_bohr":0.15}}}"#,
        "",
    );
    workflow::settings::canonical_spec(&ion).expect("an ion at 0.15 Bohr");
}

/// **Every request the continuum cannot answer is refused by name**, by the
/// plan in the words of the run.
#[test]
fn requests_the_continuum_cannot_answer_are_refused() {
    let names = |spec: &JobSpec, needle: &str| {
        let error = refused(spec);
        assert!(error.to_string().contains(needle), "{needle}: {error}");
        error
    };
    // Beside another continuum model or its controls.
    names(
        &job(
            0,
            r#""solvent":"cpcm","dielectric":78.4,"continuum":{"sccs":{}}"#,
            "",
        ),
        "method.continuum.sccs with C-PCM or COSMO",
    );
    names(
        &job(0, r#""dielectric":78.4,"continuum":{"sccs":{}}"#, ""),
        "method.dielectric",
    );
    names(
        &job(0, r#""continuum":{"sccs":{},"certificate":{}}"#, ""),
        "other than sccs",
    );
    // Derivatives and excited states.
    for prop in ["gradient", "frequencies", "excitations"] {
        names(
            &job(0, COARSE, &format!(r#""task":{{"prop":"{prop}"}}"#)),
            &format!("implicit solvent (SCCS) with task.prop = {prop:?}"),
        );
    }
    // An ion on the default box, and with point charges.
    names(&job(1, r#""continuum":{"sccs":{}}"#, ""), "charged solute");
    let error = names(
        &job(
            0,
            COARSE,
            r#""embedding":{"unit":"bohr","charges":[{"position":[0,0,9],"charge":0.5}]}"#,
        ),
        "together with point-charge embedding",
    );
    assert_eq!(error.code(), "UNSUPPORTED");
    // Values outside their domain, and a box the transform cannot hold.
    for (method, field) in [
        (
            r#""continuum":{"sccs":{"preset":"seawater"}}"#,
            "method.continuum.sccs.preset",
        ),
        (
            r#""continuum":{"sccs":{"grid":{"spacing_bohr":0.0}}}"#,
            "method.continuum.sccs.grid.spacing_bohr",
        ),
        (
            r#""continuum":{"sccs":{"grid":{"margin_bohr":40.0}}}"#,
            "method.continuum.sccs.grid",
        ),
    ] {
        let error = refused(&job(0, method, ""));
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(error.to_string().contains(field), "{field}: {error}");
    }
}
