//! Finite-field polarizabilities (`task.prop = "polarizability"`) of
//! correlated and multireference energies, and the IR intensities and Raman
//! activities of their numerical frequencies (`engine.ir_step`,
//! `engine.raman_step`), through the job surface, against PySCF.
//!
//! The polarizability is the second derivative of the method's energy in a
//! uniform field (nineteen field energies); the intensities difference the
//! method's field dipole and polarizability at `±0.01` bohr along each normal
//! mode. Every job names `engine.field = 5e-3`. PySCF differences its own
//! energies with the same fields and steps
//! (`tests/fixtures/field-spectra/pyscf-reference.json`, generated once with
//! PySCF 2.13.0 fed this repository's 6-31G numbers; the README has the
//! script). No test runs Python.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// Polarizability elements against PySCF's, atomic units: both differences
/// share the field, so what remains is each code's energy convergence over
/// `F²`.
const POLARIZABILITY_TOL: f64 = 1e-4;
/// Relative tolerance of an intensity or activity against PySCF's.
const SPECTRUM_TOL: f64 = 1e-4;

fn reference() -> Value {
    serde_json::from_str(include_str!(
        "../fixtures/field-spectra/pyscf-reference.json"
    ))
    .expect("fixture")
}

fn find<'a>(fixture: &'a Value, group: &str, label: &str) -> &'a Value {
    fixture[group]
        .as_array()
        .expect("group")
        .iter()
        .find(|s| s["label"] == label)
        .unwrap_or_else(|| panic!("no fixture entry {label}"))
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
        "method": {"method": method, "basis": entry["family"], "frozen_core": settings["frozen_core"]},
        "task": {"prop": prop},
        "engine": {"field": 5e-3},
    });
    if settings.get("electrons").is_some() {
        body["task"]["active_space"] =
            json!({"electrons": settings["electrons"], "orbitals": settings["orbitals"]});
        body["method"]["multireference"] =
            json!({"gradient_tolerance": 1e-9, "energy_tolerance": 1e-12, "max_iterations": 400});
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
    println!("{label:44} got {got:+.10e}  want {want:+.10e}  |Δ| {error:.1e}");
    assert!(error < tolerance, "{label}: {got} vs {want} ({error:e})");
}

fn check_polarizabilities(label: &str) {
    let fixture = reference();
    let entry = find(&fixture, "polarizabilities", label);
    for case in entry["results"].as_array().expect("results") {
        let method = case["method"].as_str().unwrap();
        let name = format!("{label} {method}");
        let result = run(&job(entry, method, "polarizability"), &name);
        let block = result.polarizability.as_ref().expect("polarizability");
        assert_eq!(block.method, "finite-field-energy", "{name}");
        for (i, row) in case["polarizability_au"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            for (j, want) in row.as_array().unwrap().iter().enumerate() {
                agree(
                    &format!("{name} α[{i}][{j}]"),
                    block.au[i][j],
                    want.as_f64().unwrap(),
                    POLARIZABILITY_TOL,
                );
            }
        }
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.code == "FINITE_FIELD_POLARIZABILITY"),
            "{name}"
        );
    }
}

#[test]
fn mp2_and_ccsd_polarizabilities_match_pyscf() {
    check_polarizabilities("water 6-31G");
}

#[test]
fn casscf_and_nevpt2_polarizabilities_match_pyscf() {
    check_polarizabilities("water 6-31G CAS(4,4)");
}

#[test]
fn an_open_shell_polarizability_matches_pyscf() {
    check_polarizabilities("NH 6-31G");
}

fn check_spectrum(label: &str) {
    let fixture = reference();
    let entry = find(&fixture, "vibrational", label);
    let method = entry["method"].as_str().unwrap();
    let result = run(&job(entry, method, "frequencies"), label);
    let freq = result.freq.as_ref().expect("frequencies");
    let stretch = freq
        .wavenumbers
        .iter()
        .position(|w| *w > 100.0)
        .expect("a stretch");
    let ir = freq.infrared.as_ref().expect("infrared");
    let intensity = ir.intensities_km_mol[stretch].expect("intensity");
    let want = entry["ir_intensity_km_mol"].as_f64().unwrap();
    agree(
        &format!("{label} IR intensity (km/mol)"),
        intensity,
        want,
        SPECTRUM_TOL * want.abs(),
    );
    let raman = freq.raman.as_ref().expect("raman");
    assert_eq!(raman.response, "static-finite-field-energy");
    let activity = raman.activities_angstrom4_u[stretch].expect("activity");
    let want = entry["raman_activity_angstrom4_u"].as_f64().unwrap();
    agree(
        &format!("{label} Raman activity (Å⁴/u)"),
        activity,
        want,
        SPECTRUM_TOL * want.abs(),
    );
}

#[test]
fn mp2_ir_and_raman_intensities_match_pyscf() {
    check_spectrum("HF 6-31G MP2");
}

#[test]
fn casscf_ir_and_raman_intensities_match_pyscf() {
    check_spectrum("LiH 6-31G CASSCF");
}

/// What the correlated spectroscopy refuses, by name.
#[test]
fn what_is_not_computed_is_refused_by_name() {
    let refused = |body: Value| -> String {
        let spec: JobSpec = serde_json::from_value(body).expect("job");
        match workflow::execute(&Ctx::new(), &spec) {
            Err(error) => error.to_string(),
            Ok(result) => result.error.expect("refused").to_string(),
        }
    };
    let h2 = "H 0 0 0\nH 0 0 0.74";
    let message = refused(
        json!({"mol": {"geom": h2}, "method": {"method": "MP2"}, "task": {"prop": "polarizability"}, "engine": {"response": "analytic"}}),
    );
    assert!(message.contains("analytic polarizability"), "{message}");
    let message = refused(
        json!({"mol": {"geom": h2}, "method": {"method": "MP2"}, "task": {"prop": "frequencies"}, "engine": {"ir_response": "analytic"}}),
    );
    assert!(message.contains("IR response route"), "{message}");
    let message = refused(
        json!({"mol": {"geom": h2}, "method": {"method": "MP2"}, "task": {"prop": "frequencies"}, "engine": {"raman_step": 0.01, "raman_field": 0.002}}),
    );
    assert!(message.contains("engine.raman_field"), "{message}");
}
