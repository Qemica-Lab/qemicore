//! Finite-field dipole moments of correlated and multireference energies
//! (`task.prop = "dipole"`) through the job surface, against PySCF, and the
//! thermochemistry of a numerical correlated ECP frequency job.
//!
//! The dipole is `μ_k = −(E(+F e_k) − E(−F e_k)) / 2F` at the default field
//! (2e-3 au), the reference re-converged and the method re-run in each field.
//! PySCF differences its own energies with the same field in its core
//! Hamiltonian (`tests/fixtures/field-dipoles/pyscf-reference.json`, generated
//! once with PySCF 2.13.0 fed this repository's 6-31G numbers; the README
//! has the script). PySCF has no CASPT2: its dipole is checked against the
//! same difference at half the field. No test runs Python.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// Dipole components against PySCF's, atomic units: both differences share
/// the field, so what remains is each code's energy convergence over 2F.
const DIPOLE_TOL: f64 = 2e-6;
/// Energies against PySCF's, Hartree.
const ENERGY_TOL: f64 = 1e-8;

fn reference() -> Value {
    serde_json::from_str(include_str!(
        "../fixtures/field-dipoles/pyscf-reference.json"
    ))
    .expect("fixture")
}

fn system<'a>(fixture: &'a Value, label: &str) -> &'a Value {
    fixture["systems"]
        .as_array()
        .expect("systems")
        .iter()
        .find(|s| s["label"] == label)
        .unwrap_or_else(|| panic!("no fixture system {label}"))
}

fn geometry(atoms: &Value) -> String {
    atoms
        .as_array()
        .expect("atoms")
        .iter()
        .map(|atom| {
            let r = atom[1].as_array().expect("position");
            format!(
                "{} {:.17} {:.17} {:.17}",
                atom[0].as_str().unwrap(),
                r[0].as_f64().unwrap(),
                r[1].as_f64().unwrap(),
                r[2].as_f64().unwrap()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The dipole job for a fixture method name on `system`.
fn job(system: &Value, method: &str) -> JobSpec {
    let settings = &system["job"];
    let (name, averaged) = match method {
        "SA-CASSCF" => ("CASSCF", true),
        "SA-NEVPT2" => ("NEVPT2", true),
        other => (other, false),
    };
    let mut body = json!({
        "mol": {"geom": geometry(&system["atoms"]), "mult": system["multiplicity"]},
        "method": {"method": name, "basis": system["family"], "frozen_core": settings["frozen_core"]},
        "task": {"prop": "dipole"},
    });
    if settings.get("electrons").is_some() {
        body["task"]["active_space"] =
            json!({"electrons": settings["electrons"], "orbitals": settings["orbitals"]});
        let mut block =
            json!({"gradient_tolerance": 1e-9, "energy_tolerance": 1e-12, "max_iterations": 400});
        if averaged {
            block["states"] = settings["states"].clone();
            block["weights"] = settings["weights"].clone();
            block["target"] = settings["target"].clone();
        }
        body["method"]["multireference"] = block;
    }
    serde_json::from_value(body).expect("job")
}

fn run(spec: &JobSpec, label: &str) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("job runs");
    assert_ne!(result.status, Status::Fail, "{label}: {:?}", result.error);
    result
}

fn agree(label: &str, got: f64, want: f64, tolerance: f64) {
    let error = (got - want).abs();
    println!("{label:40} got {got:+.10e}  want {want:+.10e}  |Δ| {error:.1e}");
    assert!(error < tolerance, "{label}: {got} vs {want} ({error:e})");
}

fn check(label: &str) {
    let fixture = reference();
    let system = system(&fixture, label);
    for case in system["results"].as_array().expect("results") {
        let method = case["method"].as_str().unwrap();
        let name = format!("{label} {method}");
        let result = run(&job(system, method), &name);
        agree(
            &format!("{name} energy"),
            result.energy.total,
            case["energy"].as_f64().unwrap(),
            ENERGY_TOL,
        );
        let block = result.field_dipole.as_ref().expect("field_dipole");
        assert_eq!(block.field_au.to_bits(), 2e-3_f64.to_bits(), "{name}");
        assert_eq!(block.evaluations, 6, "{name}");
        for (axis, want) in case["dipole_au"].as_array().unwrap().iter().enumerate() {
            agree(
                &format!("{name} μ axis {axis}"),
                block.au[axis],
                want.as_f64().unwrap(),
                DIPOLE_TOL,
            );
        }
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.code == "FINITE_FIELD_DIPOLE"),
            "{name}"
        );
        // The reference's dipole stays beside it, a different number.
        let reference = result
            .props
            .as_ref()
            .and_then(|p| p.dipole.as_ref())
            .expect("props.dipole");
        assert!((reference.au[2] - block.au[2]).abs() > 1e-4, "{name}");
    }
}

#[test]
fn closed_shell_mp2_and_coupled_cluster_dipoles_match_pyscf() {
    check("water 6-31G");
}

#[test]
fn closed_shell_casscf_and_nevpt2_dipoles_match_pyscf() {
    check("water 6-31G CAS(4,4)");
}

#[test]
fn open_shell_dipoles_match_pyscf() {
    check("NH 6-31G");
    check("NH 6-31G CAS(4,4)");
}

#[test]
fn an_excited_state_dipole_of_a_state_average_matches_pyscf() {
    check("LiH 6-31G state 1");
}

/// CASPT2 (no PySCF): the dipole at the default field and at half of it
/// agree to the O(F²) truncation, and the reported label is the method's.
#[test]
fn a_caspt2_dipole_is_stable_in_the_field() {
    let fixture = reference();
    let water = system(&fixture, "water 6-31G CAS(4,4)");
    let full = run(&job(water, "CASPT2"), "CASPT2");
    let mut half = job(water, "CASPT2");
    half.engine.field = Some(1e-3);
    let half = run(&half, "CASPT2 half field");
    let (a, b) = (full.field_dipole.unwrap(), half.field_dipole.unwrap());
    assert_eq!(a.method, "CASPT2");
    // Measured 8.4e-6: the O(F²) truncation at 2e-3 au.
    agree("CASPT2 μz, F against F/2", a.au[2], b.au[2], 5e-5);
    assert!(a.au[0].abs() < 1e-7 && a.au[1].abs() < 1e-7, "{:?}", a.au);
}

/// What the dipole door refuses, by name.
#[test]
fn what_has_no_field_dipole_is_refused_by_name() {
    let refused = |body: Value| -> String {
        let spec: JobSpec = serde_json::from_value(body).expect("job");
        match workflow::execute(&Ctx::new(), &spec) {
            Err(error) => error.to_string(),
            Ok(result) => result.error.expect("refused").to_string(),
        }
    };
    let h2 = "H 0 0 0\nH 0 0 0.74";
    let message = refused(
        json!({"mol": {"geom": h2}, "method": {"method": "RHF"}, "task": {"prop": "dipole"}}),
    );
    assert!(message.contains("props.dipole"), "{message}");
    let message = refused(
        json!({"mol": {"geom": h2}, "method": {"method": "PNO-CCSD"}, "task": {"prop": "dipole"}}),
    );
    assert!(message.contains("pair-natural-orbital"), "{message}");
    let message = refused(
        json!({"mol": {"geom": h2}, "method": {"method": "CASSCF", "multireference": {"states": 2}}, "task": {"prop": "dipole", "active_space": {"electrons": 2, "orbitals": 2}}}),
    );
    assert!(
        message.contains("method.multireference.target"),
        "{message}"
    );
    let message = refused(
        json!({"mol": {"geom": h2}, "method": {"method": "MP2"}, "task": {"prop": "dipole"}, "engine": {"field": 0.5}}),
    );
    assert!(message.contains("engine.field"), "{message}");
}

/// A numerical correlated ECP frequency job that names a temperature
/// carries the ordinary RRHO block on its own modes.
#[test]
fn a_numerical_ecp_frequency_job_carries_its_thermochemistry() {
    let spec: JobSpec = serde_json::from_value(json!({
        "mol": {"geom": "Na 0 0 0\nH 0 0 1.887"},
        "method": {"method": "ECP-MP2", "basis": "LANL2DZ+6-31G"},
        "task": {"prop": "frequencies"},
        "engine": {"thermo": {"temperature": 298.15}},
    }))
    .expect("job");
    let result = run(&spec, "NaH ECP-MP2 frequencies");
    let freq = result.freq.as_ref().expect("frequencies");
    let thermo = result.thermo.as_ref().expect("thermo");
    agree(
        "NaH zero-point energy",
        thermo.zero_point_energy,
        freq.zero_point_energy,
        1e-12,
    );
    assert!(
        result
            .unc
            .omitted
            .iter()
            .any(|o| o.contains("rigid-rotor/harmonic-oscillator"))
    );
}
