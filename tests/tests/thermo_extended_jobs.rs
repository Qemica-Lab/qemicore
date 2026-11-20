//! The extended thermochemistry of a molecular frequency job through the job
//! layer (`engine.thermo.{enthalpy, torsions, solvation, scale_table}`).
//!
//! The methods are validated where they live, in `qemicore_opt::thermo`.
//! What is held here is the wiring: a job that asks is the library called
//! directly on its own wavenumbers (and, for the torsions, its own normal
//! modes), to the bit; absence keeps the job and its identity; a default
//! spelled out is one job; and every member that cannot run is refused by
//! name, by the plan and the run alike. STO-3G water and HOOH only.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_mol::Molecule;
use qemicore_opt::thermo::{self, rotor::torsions, scaling, solvation};
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0.1272\nH 0 0.7581 -0.5086\nH 0 -0.7581 -0.5086";

/// The approximate HOOH fixture of `doc/examples/rigid-rotor-scan.toml`.
const HOOH: &str = "O 0 0 -0.7408480952642\nO 0 0 0.7408480952642\nH 0.9525189796254 0 -1.0054367007157\nH 0 0.9525189796254 1.0054367007157";

fn water(thermo: Option<Value>) -> Value {
    let mut document = json!({
        "mol": {"geom": WATER},
        "method": {"method": "RHF", "basis": "STO-3G"},
        "task": {"prop": "frequencies"},
        "engine": {"convergence": 1e-10}
    });
    if let Some(thermo) = thermo {
        document["engine"]["thermo"] = thermo;
    }
    document
}

/// The numerical members of the example's rigid scan.
fn template() -> Value {
    json!({
        "grids": [25, 33, 41], "potential_harmonics": 8, "inertia_harmonics": 8,
        "fit_tolerance_hartree": 1e-4, "inertia_fit_tolerance": 1e-5,
        "potential_tolerance_hartree": 1e-5, "inertia_tolerance": 1e-5,
        "cutoffs": [24, 32, 48], "quadrature_points": 257,
        "quadrature_energy_tolerance_hartree": 1e-8, "quadrature_overlap_tolerance": 1e-10,
        "tolerances": {"energy_hartree": 1e-6, "entropy_hartree_per_kelvin": 1e-8,
            "heat_capacity_hartree_per_kelvin": 1e-8, "log_partition": 1e-3, "tail_ratio": 1e-8}
    })
}

fn hooh(torsions: Option<Value>) -> Value {
    let mut thermo = json!({"temperature": 300.0, "masses_u": [16.0, 16.0, 1.0, 1.0]});
    if let Some(torsions) = torsions {
        thermo["torsions"] = torsions;
    }
    json!({
        "mol": {"geom": HOOH},
        "method": {"method": "RHF", "basis": "STO-3G"},
        "task": {"prop": "frequencies"},
        "engine": {"hessian_response": "analytic", "thermo": thermo}
    })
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
    let ran = match workflow::execute(&Ctx::new(), &spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("the run refused it"),
    };
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ran.to_string(), planned.to_string());
    ran
}

fn run(document: &Value) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, &spec(document)).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn molecule(geom: &str) -> Molecule {
    let format = qemicore_mol::io::Format::classify(geom).expect("format");
    qemicore_mol::io::parse(geom, format, 0, 1).expect("molecule")
}

/// Water at the experimental structure the job layer builds in for Garza's
/// solvent volume (`r_e = 0.9572 Å`, `θ_e = 104.52°`).
fn solvent_water() -> Molecule {
    let r = 0.9572_f64;
    let half = 104.52_f64.to_radians() / 2.0;
    let (x, z) = (r * half.sin(), r * half.cos());
    molecule(&format!(
        "O 0 0 0\nH {x:.10} 0 {z:.10}\nH {:.10} 0 {z:.10}",
        -x
    ))
}

/// **The job is the library called directly.** One water frequency job with
/// the Head-Gordon enthalpy, the CCCBDB HF/STO-3G factor and Garza's entropy
/// in water: the thermochemistry is `thermo::run` at the table's conditions
/// with the Li et al. enthalpy; the solvation block is `solvation::run` on
/// it with the built-in water geometry; and the scale factor's spread is
/// `scaling::propagate`'s, as Method terms in `thermo.uncertainty`.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one table of cases and the assertions on it, read top to bottom"
)]
fn the_extended_thermochemistry_is_the_library_called_directly() {
    let document = water(Some(json!({
        "enthalpy": "head-gordon",
        "solvation": {"solvent": "water"},
        "scale_table": {}
    })));
    let result = run(&document);
    let block = result.thermo.as_ref().expect("thermo block");
    let wavenumbers = &result.freq.as_ref().expect("frequencies").wavenumbers;
    let ctx = Ctx::new();
    let mol = molecule(WATER);
    let entry = scaling::lookup("HF", "STO-3G")
        .into_iter()
        .find(|e| e.source == scaling::Source::Cccbdb)
        .expect("tabulated");
    let conditions = entry
        .conditions(thermo::Conditions {
            enthalpy_model: thermo::EnthalpyModel::HeadGordon,
            ..thermo::Conditions::default()
        })
        .expect("conditions");
    let group = qemicore_mol::symmetry::detect_with_ctx(&ctx, &mol)
        .expect("group")
        .group;
    let gas = thermo::run(&ctx, &mol, group, wavenumbers, 1, conditions).expect("thermo");
    assert_eq!(block.enthalpy_model.as_deref(), Some("head-gordon"));
    assert_eq!(
        block.frequency_scale,
        Some(entry.fundamental.expect("factor").value)
    );
    for (got, want) in [
        (block.zero_point_energy, gas.zero_point_energy),
        (block.thermal_energy, gas.thermal_energy),
        (block.enthalpy, gas.enthalpy),
        (block.gibbs, gas.gibbs),
        (block.entropy, gas.entropy.total()),
    ] {
        assert_eq!(got.to_bits(), want.to_bits());
    }
    // The Head-Gordon energy differs from the harmonic one at these
    // conditions; the entropy does not.
    let harmonic = thermo::run(
        &ctx,
        &mol,
        group,
        wavenumbers,
        1,
        thermo::Conditions {
            enthalpy_model: thermo::EnthalpyModel::Harmonic,
            ..conditions
        },
    )
    .expect("harmonic");
    assert_ne!(harmonic.enthalpy, gas.enthalpy);
    assert_eq!(harmonic.entropy.total(), gas.entropy.total());

    let solvent = solvation::tabulated("water")
        .expect("water")
        .with_geometry(&ctx, &solvent_water(), solvation::GRID_SPACING_BOHR)
        .expect("solvent");
    let solvated = solvation::run(&ctx, &mol, &gas, &solvent, solvation::Settings::default())
        .expect("solvation");
    let garza = block.solvation.as_ref().expect("solvation block");
    assert_eq!(garza.solvent, "water");
    assert_eq!(garza.solvent_geometry, "built-in");
    assert_eq!(garza.cavity_model, "permittivity-expansion");
    assert_eq!(garza.concentration_molar, Some(1.0));
    for (got, want) in [
        (garza.solvation_entropy, solvated.solvation_entropy),
        (garza.entropy, solvated.entropy),
        (garza.gibbs, solvated.gibbs),
        (garza.cavity_volume_bohr3, solvated.cavity_volume_bohr3),
    ] {
        assert_eq!(got.to_bits(), want.to_bits());
    }
    assert!(garza.solvation_entropy < 0.0, "solvation costs entropy");

    let propagated = scaling::propagate(entry, wavenumbers, &conditions).expect("propagated");
    let table = block.scale_table.as_ref().expect("scale block");
    assert_eq!(table.source, "cccbdb");
    assert_eq!(
        (table.method.as_str(), table.basis.as_str()),
        ("HF", "STO-3G")
    );
    let uncertainty = block.uncertainty.as_ref().expect("uncertainty");
    let sigma = propagated.gibbs.sigma.expect("sigma");
    let bound = propagated.gibbs.bound.expect("bound");
    assert_eq!(uncertainty.gibbs.len(), 2);
    assert_eq!(uncertainty.gibbs[0].plus.to_bits(), sigma.to_bits());
    assert_eq!(uncertainty.gibbs[1].plus.to_bits(), bound.to_bits());
    assert!(
        uncertainty
            .gibbs
            .iter()
            .all(|t| t.kind == qemicore::common::schema::error_term::TermKind::Method)
    );
    assert_eq!(
        uncertainty.gibbs[0].source.as_deref(),
        Some(workflow::thermo_extended::SCALE_SIGMA_SOURCE)
    );
    assert_eq!(
        CalcResult::from_json(&result.to_json().expect("json"))
            .expect("parse")
            .thermo,
        result.thermo
    );
}

/// **Automatic torsions report their plan, which is `torsions::run` on the
/// job's own analytic normal modes.** With the wavenumber ceiling at 1 cm⁻¹
/// HOOH's torsion is assigned no mode, nothing is scanned, and the
/// thermochemistry is the plain rigid-rotor/harmonic-oscillator one with the
/// supplied masses, bit for bit.
#[test]
fn automatic_torsions_report_the_plan_of_the_library() {
    let document = hooh(Some(json!({"scan": template(), "max_wavenumber": 1.0})));
    let result = run(&document);
    let block = result.thermo.as_ref().expect("thermo block");
    let plan = block.torsions.as_ref().expect("torsion plan");
    let freq = result.freq_analytic.as_ref().expect("analytic frequencies");
    let ctx = Ctx::new();
    let mol = molecule(HOOH);
    let masses = [16.0, 16.0, 1.0, 1.0];
    let vibrations = qemicore_opt::vibrations::Vibrations {
        wavenumbers: freq.wavenumbers.clone(),
        normal_modes: freq
            .normal_modes
            .modes
            .iter()
            .map(|m| qemicore_opt::vibrations::NormalMode {
                displacements: m.displacements.clone(),
                reduced_mass: m.reduced_mass_u,
            })
            .collect(),
        imaginary: freq.wavenumbers.iter().filter(|w| **w < 0.0).count(),
        rigid: Vec::new(),
        zero_point_energy: 0.0,
    };
    let direct = torsions::run(
        &ctx,
        &mol,
        Some(&masses),
        &vibrations,
        &torsions::Settings {
            max_wavenumber: 1.0,
            ..torsions::Settings::default()
        },
    )
    .expect("torsions");
    assert_eq!(plan.bonds, direct.detection.bonds);
    assert_eq!(plan.torsions.len(), direct.detection.torsions.len());
    assert_eq!(plan.torsions.len(), 1, "the O-O torsion");
    for (listed, assignment) in plan.torsions.iter().zip(&direct.assignments) {
        let torsion = &direct.detection.torsions[assignment.torsion];
        assert_eq!(listed.axis, torsion.axis);
        assert_eq!(listed.symmetry_number, torsion.symmetry_number);
        assert_eq!(listed.mode, assignment.mode);
        assert_eq!(listed.leading, assignment.leading);
        assert_ne!(listed.decision, "replace");
    }
    assert!(plan.scanned_modes.is_empty());
    assert!(block.rotor_scans.is_none());
    let plain = thermo::run_with_masses(
        &ctx,
        &mol,
        &freq.wavenumbers,
        1,
        thermo::Conditions {
            temperature: 300.0,
            ..thermo::Conditions::default()
        },
        &masses,
    )
    .expect("thermo");
    assert_eq!(block.enthalpy.to_bits(), plain.enthalpy.to_bits());
    assert_eq!(block.gibbs.to_bits(), plain.gibbs.to_bits());
}

/// **Identity.** Absent, the canonical block carries none of the members;
/// an explicit harmonic enthalpy is the absent one; a default spelled out is
/// one job and a non-default another.
#[test]
fn the_members_enter_the_identity_only_when_present() {
    let plain = canonical_id(&water(None));
    let empty = canonical_id(&water(Some(json!({}))));
    assert_eq!(
        empty,
        canonical_id(&water(Some(json!({"enthalpy": "harmonic"})))),
        "the harmonic default is the absent member"
    );
    let canonical =
        workflow::settings::canonical_spec(&spec(&water(Some(json!({}))))).expect("canonical");
    let thermo = canonical.engine.thermo.expect("block");
    assert!(thermo.enthalpy.is_none() && thermo.torsions.is_none());
    assert!(thermo.solvation.is_none() && thermo.scale_table.is_none());
    let pairs: Vec<(Value, Value, Value)> = vec![
        (
            json!({"enthalpy": "head-gordon"}),
            json!({"enthalpy": "Head-Gordon"}),
            json!({"enthalpy": "head-gordon-undamped-zpe"}),
        ),
        (
            json!({"solvation": {"solvent": "water"}}),
            json!({"solvation": {"solvent": "Water", "cavity": "permittivity-expansion",
                "concentration_molar": 1.0, "pure_liquid": false, "grid_spacing_bohr": 0.05}}),
            json!({"solvation": {"solvent": "water", "pure_liquid": true}}),
        ),
        (
            json!({"scale_table": {}}),
            json!({"scale_table": {"method": "HF", "basis": "STO-3G", "source": "cccbdb"}}),
            json!({"scale_table": {"basis": "STO-3G", "method": "hf", "source": "CCCBDB"}}),
        ),
    ];
    for (index, (short, spelled, other)) in pairs.into_iter().enumerate() {
        let a = canonical_id(&water(Some(short.clone())));
        assert_ne!(a, empty, "{short} is not the plain block");
        assert_eq!(
            a,
            canonical_id(&water(Some(spelled.clone()))),
            "{short} and {spelled} are one job"
        );
        let b = canonical_id(&water(Some(other.clone())));
        // The third scale-table spelling is the same level, differently cased.
        if index == 2 {
            assert_eq!(a, b, "{other} is the same row");
        } else {
            assert_ne!(a, b, "{other} is another job");
        }
    }
    assert_ne!(
        plain,
        canonical_id(&water(Some(json!({"enthalpy": "head-gordon"}))))
    );
    let torsion = |extra: Value| {
        let mut block = json!({"scan": template()});
        for (k, v) in extra.as_object().expect("object") {
            block[k] = v.clone();
        }
        canonical_id(&hooh(Some(block)))
    };
    assert_eq!(
        torsion(json!({})),
        torsion(
            json!({"include_methyl_like": true, "include_terminal_hydrogen": true,
            "min_overlap": 0.5, "max_wavenumber": 600.0})
        )
    );
    assert_ne!(torsion(json!({})), torsion(json!({"max_wavenumber": 1.0})));
    assert_ne!(torsion(json!({})), canonical_id(&hooh(None)));
}

/// **Refusals**, by the run and the plan alike.
#[test]
fn the_members_are_refused_by_name() {
    let cases: Vec<(Value, &str, &str)> = vec![
        (
            water(Some(json!({"enthalpy": "grimme"}))),
            "engine.thermo.enthalpy",
            "INVALID_INPUT",
        ),
        (
            water(Some(json!({"solvation": {}}))),
            "engine.thermo.solvation.solvent",
            "INVALID_INPUT",
        ),
        (
            water(Some(json!({"solvation": {"solvent": "seawater"}}))),
            "engine.thermo.solvation.solvent",
            "INVALID_INPUT",
        ),
        (
            water(Some(json!({"solvation": {"solvent": "methanol"}}))),
            "engine.thermo.solvation.solvent_geom",
            "INVALID_INPUT",
        ),
        (
            water(Some(
                json!({"solvation": {"solvent": "methanol", "solvent_geom": WATER}}),
            )),
            "engine.thermo.solvation.solvent_geom",
            "INVALID_INPUT",
        ),
        (
            water(Some(
                json!({"solvation": {"solvent": "water", "pure_liquid": true,
                "concentration_molar": 2.0}}),
            )),
            "engine.thermo.solvation.concentration_molar",
            "INVALID_INPUT",
        ),
        (
            water(Some(json!({"scale_table": {"basis": "def2-QZVPP"}}))),
            "engine.thermo.scale_table",
            "INVALID_INPUT",
        ),
        (
            water(Some(json!({"scale_table": {"source": "nist"}}))),
            "engine.thermo.scale_table.source",
            "INVALID_INPUT",
        ),
        (
            water(Some(json!({"scale_table": {}, "frequency_scale": 0.9}))),
            "engine.thermo.frequency_scale",
            "INVALID_INPUT",
        ),
        (
            water(Some(json!({"torsions": {"scan": template()}}))),
            "automatic hindered rotors (engine.thermo.torsions) on a finite-difference",
            "UNSUPPORTED",
        ),
        (
            hooh(Some(json!({"scan": template(), "min_overlap": 2.0}))),
            "engine.thermo.torsions.min_overlap",
            "INVALID_INPUT",
        ),
    ];
    for (document, names, code) in cases {
        let error = refused(&document);
        assert_eq!(error.code(), code, "{document}: {error}");
        assert!(error.to_string().contains(names), "{document}: {error}");
    }
    // Beside explicit rotors.
    let mut beside = hooh(Some(json!({"scan": template()})));
    beside["engine"]["thermo"]["enthalpy"] = json!("head-gordon");
    let error = refused(&beside);
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error
            .to_string()
            .contains("engine.thermo.enthalpy beside hindered rotors"),
        "{error}"
    );
}
