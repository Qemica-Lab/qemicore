//! Finite-field dipoles and polarizabilities of correlated and
//! multireference energies on ECP references (`task.prop = "dipole"`,
//! `"polarizability"` on `ECP-MP2`, `ECP-CCSD`, `ECP-CASSCF`, `ECP-NEVPT2`),
//! and the IR intensity and Raman activity of a numerical `ECP-MP2`
//! frequency job, through the job surface, against PySCF.
//!
//! The field enters the model reference itself — `F·r` from the coordinate
//! origin in the model attraction, the effective ions' `−Z_eff F·R` in the
//! ion repulsion (`qemicore_scf::model::{general, extended}::run_*_in_field`)
//! — so the correlated stage built from the reference's attraction sees it.
//! Every job names `engine.field = 5e-3`. PySCF differences its own energies
//! with the same field in its ECP core Hamiltonian and the nuclear dipole of
//! its ECP-reduced charges (`tests/fixtures/ecp-field/pyscf-reference.json`;
//! the README has the script). No test runs Python.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// Dipole components against PySCF's, atomic units.
const DIPOLE_TOL: f64 = 1e-5;
/// Polarizability elements against PySCF's, atomic units.
const POLARIZABILITY_TOL: f64 = 5e-4;
/// Relative tolerance of an intensity or activity.
const SPECTRUM_TOL: f64 = 1e-3;

fn reference() -> Value {
    serde_json::from_str(include_str!("../fixtures/ecp-field/pyscf-reference.json"))
        .expect("fixture")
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

fn job(entry: &Value, method: &str, prop: &str) -> JobSpec {
    let settings = &entry["job"];
    let mut body = json!({
        "mol": {"geom": geometry(&entry["atoms"]), "mult": entry["multiplicity"]},
        "method": {"method": format!("ECP-{method}"), "basis": entry["family"]},
        "task": {"prop": prop},
        "engine": {"field": 5e-3},
    });
    let frozen = settings["frozen_core"].as_u64().unwrap();
    body["method"]["frozen_core"] = if frozen == 0 {
        json!("none")
    } else {
        json!(frozen)
    };
    if settings.get("electrons").is_some() {
        body["task"]["active_space"] =
            json!({"electrons": settings["electrons"], "orbitals": settings["orbitals"]});
        body["method"]["multireference"] =
            json!({"gradient_tolerance": 1e-9, "energy_tolerance": 1e-12, "max_iterations": 400});
        if method == "CASSCF" {
            // A CASSCF keeps no frozen core by default; "none" is CASCI's refusal.
            body["method"]
                .as_object_mut()
                .unwrap()
                .remove("frozen_core");
        }
    }
    if prop == "frequencies" {
        body["engine"]["ir_step"] = entry["step"].clone();
        body["engine"]["raman_step"] = entry["step"].clone();
        body["engine"]["thermo"] = json!({"masses_u": entry["masses_u"]});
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
    println!("{label:46} got {got:+.10e}  want {want:+.10e}  |Δ| {error:.1e}");
    assert!(error < tolerance, "{label}: {got} vs {want} ({error:e})");
}

fn check(label: &str) {
    let fixture = reference();
    let entry = fixture["systems"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["label"] == label)
        .unwrap_or_else(|| panic!("no fixture system {label}"));
    for case in entry["results"].as_array().unwrap() {
        let method = case["method"].as_str().unwrap();
        let name = format!("{label} ECP-{method}");
        if let Some(want) = case.get("dipole_au") {
            let result = run(&job(entry, method, "dipole"), &name);
            let block = result.field_dipole.as_ref().expect("field_dipole");
            for (axis, want) in want.as_array().unwrap().iter().enumerate() {
                agree(
                    &format!("{name} μ axis {axis}"),
                    block.au[axis],
                    want.as_f64().unwrap(),
                    DIPOLE_TOL,
                );
            }
        }
        if let Some(want) = case.get("polarizability_au") {
            let result = run(&job(entry, method, "polarizability"), &name);
            let block = result.polarizability.as_ref().expect("polarizability");
            assert_eq!(block.method, "finite-field-energy");
            for (i, row) in want.as_array().unwrap().iter().enumerate() {
                for (j, want) in row.as_array().unwrap().iter().enumerate() {
                    agree(
                        &format!("{name} α[{i}][{j}]"),
                        block.au[i][j],
                        want.as_f64().unwrap(),
                        POLARIZABILITY_TOL,
                    );
                }
            }
        }
    }
}

#[test]
fn def2_mp2_and_ccsd_dipoles_and_polarizability_match_pyscf() {
    check("HI def2-SVP");
}

#[test]
fn def2_casscf_and_nevpt2_dipoles_match_pyscf() {
    check("AgH def2-SVP");
}

#[test]
fn lanl2dz_dipoles_and_polarizability_match_pyscf() {
    check("NaH LANL2DZ+6-31G");
    check("NaH LANL2DZ+6-31G CAS(2,2)");
}

#[test]
fn an_open_shell_ecp_dipole_matches_pyscf() {
    check("SrH def2-SVP");
}

#[test]
fn an_ecp_mp2_ir_and_raman_spectrum_matches_pyscf() {
    let fixture = reference();
    let entry = &fixture["vibrational"][0];
    let result = run(&job(entry, "MP2", "frequencies"), "HI frequencies");
    let freq = result.freq.as_ref().expect("frequencies");
    let stretch = freq
        .wavenumbers
        .iter()
        .position(|w| *w > 100.0)
        .expect("stretch");
    let intensity =
        freq.infrared.as_ref().expect("infrared").intensities_km_mol[stretch].expect("intensity");
    let want = entry["ir_intensity_km_mol"].as_f64().unwrap();
    agree(
        "HI IR intensity (km/mol)",
        intensity,
        want,
        SPECTRUM_TOL * want.abs(),
    );
    let activity =
        freq.raman.as_ref().expect("raman").activities_angstrom4_u[stretch].expect("activity");
    let want = entry["raman_activity_angstrom4_u"].as_f64().unwrap();
    agree(
        "HI Raman activity (Å⁴/u)",
        activity,
        want,
        SPECTRUM_TOL * want.abs(),
    );
}

/// What the ECP field route refuses, by name.
#[test]
fn what_the_ecp_field_route_does_not_compute_is_refused() {
    let refused = |body: Value| -> String {
        let spec: JobSpec = serde_json::from_value(body).expect("job");
        match workflow::execute(&Ctx::new(), &spec) {
            Err(error) => error.to_string(),
            Ok(result) => result.error.expect("refused").to_string(),
        }
    };
    let hi = "I 0 0 0\nH 0 0 1.61";
    let message = refused(
        json!({"mol": {"geom": hi}, "method": {"method": "ECP-MP2", "basis": "def2-SVP"}, "task": {"prop": "polarizability"}, "engine": {"response": "analytic"}}),
    );
    assert!(message.contains("finite-field"), "{message}");
    let message = refused(
        json!({"mol": {"geom": hi}, "method": {"method": "ECP-MP2", "basis": "def2-SVP"}, "task": {"prop": "quadrupole"}}),
    );
    assert!(message.contains("finite-field properties"), "{message}");
    let message = refused(
        json!({"mol": {"geom": hi}, "method": {"method": "ECP-MP2", "basis": "def2-SVP"}, "task": {"prop": "dipole"}, "engine": {"field": 0.5}}),
    );
    assert!(message.contains("engine.field"), "{message}");
}
