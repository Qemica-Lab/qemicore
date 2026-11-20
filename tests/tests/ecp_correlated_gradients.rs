//! Numerical correlated gradients on ECP references through the job surface
//! — `ECP-MP2`, `ECP-CCSD` and `ECP-CCSD(T)` with `task.prop = "gradient"`
//! — against PySCF's analytic gradients.
//!
//! Every job is an ordinary [`JobSpec`] run by [`workflow::execute`]: HI and
//! AgH on def2-SVP (closed shell, the conventional frozen core less the ECP
//! core: iodine 4, silver 0), the SrH doublet on def2-SVP (ECP-UHF, no
//! frozen core) and NaH on LANL2DZ+6-31G. The gradient is a central
//! difference of the correlated total energy at the default step (1e-3
//! bohr), the ECP reference re-converged and re-correlated at each
//! displacement.
//!
//! Reference: `tests/fixtures/ecp-corr-gradient/pyscf-reference.json`,
//! generated once with PySCF 2.13.0 fed this repository's own basis and ECP
//! numbers (the fixture's README has the script, versions and date): the
//! analytic relaxed MP2, CCSD and CCSD(T) gradients with the ECP derivative
//! integrals. No test runs Python.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// Gradient components against PySCF's analytic ones, Hartree per bohr: the
/// central difference's `O(h²)` truncation and the SCF and amplitude noise
/// over `2h`, both well below it at the default step.
const GRADIENT_TOL: f64 = 1e-6;
/// Total energies against PySCF's, Hartree.
const ENERGY_TOL: f64 = 1e-8;

fn reference() -> Value {
    serde_json::from_str(include_str!(
        "../fixtures/ecp-corr-gradient/pyscf-reference.json"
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

fn geometry(system: &Value) -> String {
    system["atoms"]
        .as_array()
        .expect("atoms")
        .iter()
        .map(|atom| {
            let r = atom[1].as_array().expect("position");
            format!(
                "{} {:.17} {:.17} {:.17}",
                atom[0].as_str().expect("symbol"),
                r[0].as_f64().unwrap(),
                r[1].as_f64().unwrap(),
                r[2].as_f64().unwrap()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn spec(system: &Value, method: &str, prop: &str) -> JobSpec {
    serde_json::from_value(json!({
        "mol": {
            "geom": geometry(system),
            "mult": system["multiplicity"],
            "charge": system["charge"],
        },
        "method": {
            "method": method,
            "basis": system["family"],
            "frozen_core": system["frozen_core"],
        },
        "task": {"prop": prop},
    }))
    .expect("job")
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

fn check(label: &str) {
    let fixture = reference();
    let system = system(&fixture, label);
    let paired = system["family"].as_str().unwrap().starts_with("LANL2DZ");
    for case in system["results"].as_array().expect("results") {
        let method = case["method"].as_str().unwrap();
        let name = format!("{label} {method}");
        let result = run(&spec(system, method, "gradient"), &name);
        if paired {
            // The paired route's refined projectors put the ECP-HF energies
            // about 1e-8 apart: the correlated energy above each reference.
            agree(
                &format!("{name} energy above the reference"),
                result.energy.total - result.energy.scf,
                case["energy"].as_f64().unwrap() - system["scf_energy"].as_f64().unwrap(),
                ENERGY_TOL,
            );
        } else {
            agree(
                &format!("{name} energy"),
                result.energy.total,
                case["energy"].as_f64().unwrap(),
                ENERGY_TOL,
            );
        }
        let gradient = result.gradient.as_ref().expect("gradient block");
        assert_eq!(gradient.method, "finite-difference", "{name}");
        assert_eq!(gradient.step, Some(1e-3), "{name}");
        let want = case["gradient"].as_array().unwrap();
        assert_eq!(gradient.components.len(), want.len(), "{name}");
        for (atom, (got, row)) in gradient.components.iter().zip(want).enumerate() {
            for axis in 0..3 {
                agree(
                    &format!("{name} atom {atom} axis {axis}"),
                    got[axis],
                    row[axis].as_f64().unwrap(),
                    GRADIENT_TOL,
                );
            }
        }
        assert!(gradient.net.iter().all(|x| x.abs() < 1e-7), "{name}");
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.code == "NUMERICAL_GRADIENT"),
            "{name}"
        );
        // The correlated energy is reported beside the gradient, in the
        // route's own blocks.
        assert!(result.energy.correlation.is_some(), "{name}");
        assert!(result.ecp.is_some(), "{name}");
    }
}

#[test]
fn hydrogen_iodide_gradients_match_pyscf_at_every_level() {
    check("HI def2-SVP");
}

#[test]
fn a_transition_metal_hydride_mp2_gradient_matches_pyscf() {
    check("AgH def2-SVP");
}

#[test]
fn an_open_shell_ump2_gradient_matches_pyscf() {
    check("SrH def2-SVP");
}

#[test]
fn lanl2dz_gradients_match_pyscf() {
    check("NaH LANL2DZ+6-31G");
}

/// Higher moments of a correlated ECP state are still refused by name (the
/// optimizations and frequencies are numerical, tests/tests/mr_derivatives.rs;
/// the dipole and polarizability finite-field, tests/tests/ecp_field_properties.rs),
/// and the step is part of a gradient job's identity.
#[test]
fn what_is_not_differentiated_is_refused_and_the_step_is_part_of_the_job() {
    let fixture = reference();
    let hi = system(&fixture, "HI def2-SVP");
    for prop in ["quadrupole", "hexadecapole"] {
        let error = match workflow::execute(&Ctx::new(), &spec(hi, "ECP-MP2", prop)) {
            Err(error) => error,
            Ok(result) => result.error.expect("refused"),
        };
        assert_eq!(error.code(), "INVALID_INPUT", "{prop}: {error}");
        assert!(
            error.to_string().contains("finite-field properties"),
            "{prop}: {error}"
        );
    }
    let id = |spec: &JobSpec| workflow::plan(spec, u64::MAX).expect("plan").run_id;
    let plain = spec(hi, "ECP-MP2", "gradient");
    let mut stepped = plain.clone();
    stepped.task.step = Some(2e-3);
    assert_ne!(id(&plain), id(&stepped));
}
