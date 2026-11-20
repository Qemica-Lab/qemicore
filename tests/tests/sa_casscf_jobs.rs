//! State-averaged CASSCF through the job surface — `CASSCF` on an
//! all-electron reference and `ECP-CASSCF` on the def2-SVP and
//! LANL2DZ+6-31G pairs, with `method.multireference.states` — against PySCF.
//!
//! Every job is an ordinary [`JobSpec`] run by [`workflow::execute`] in the
//! canonical window of at most four electrons in four orbitals: water (two
//! singlets, equal and 3:1 weights), H2Te (three singlets weighted 2:1:1),
//! the SrH doublet (its ²Σ⁺ state and both ²Π components, on ECP-ROHF
//! orbitals) and NaH. The CASSCF is converged tightly so that the state
//! energies, which are not stationary in the orbitals, are compared at the
//! stationary point of the average.
//!
//! References: `tests/fixtures/sa-casscf/pyscf-reference.json`, generated
//! once with PySCF 2.13.0 fed this repository's own basis and ECP numbers
//! (the fixture's README has the script, versions and date): the lowest
//! states of the molecule's spin (PySCF's spin penalty), and the lowest
//! stationary point PySCF's state-averaged CASSCF reaches from the reference
//! orbitals and six rotations of them, polished to an orbital gradient below
//! 1e-9. No test runs Python.
//!
//! An average can have several stationary points, and its model Hessian
//! (densities fixed) cannot see a descent that needs the states to relax:
//! from the reference orbitals water's three-singlet average first stops at
//! such a saddle, which the relaxed check leaves for PySCF's lowest point.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// Averaged and per-state total energies against PySCF, Hartree.
const TOL: f64 = 1e-8;
/// Natural occupations of the averaged density, which move with the
/// orbitals at first order.
const OCCUPATION_TOL: f64 = 1e-6;

fn reference() -> Value {
    serde_json::from_str(include_str!("../fixtures/sa-casscf/pyscf-reference.json"))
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

fn paired(system: &Value) -> bool {
    system["family"].as_str().unwrap().starts_with("LANL2DZ")
}

fn ecp(system: &Value) -> bool {
    system["ecp_core_electrons"].as_u64().unwrap() > 0
}

/// A job on the fixture system: `CASSCF`, or `ECP-CASSCF` on an ECP pair, in
/// the window of `space`, with `block` as `method.multireference`.
fn spec(system: &Value, method: &str, space: (u64, u64), block: &Value) -> JobSpec {
    serde_json::from_value(json!({
        "mol": {
            "geom": geometry(system),
            "mult": system["multiplicity"],
            "charge": system["charge"],
        },
        "method": {"method": method, "basis": system["family"], "multireference": block},
        "task": {
            "prop": "energy",
            "active_space": {"electrons": space.0, "orbitals": space.1},
        },
    }))
    .expect("job")
}

fn method(system: &Value) -> &'static str {
    if ecp(system) { "ECP-CASSCF" } else { "CASSCF" }
}

fn tight(states: usize, weights: &Value) -> Value {
    json!({
        "states": states,
        "weights": weights,
        "gradient_tolerance": 1e-9,
        "energy_tolerance": 1e-12,
        "max_iterations": 400,
    })
}

fn run(spec: &JobSpec, label: &str) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("job runs");
    assert_ne!(result.status, Status::Fail, "{label}: {:?}", result.error);
    assert!(result.diag.converged, "{label} did not converge");
    result
}

fn agree(label: &str, got: f64, want: f64, tolerance: f64) {
    let error = (got - want).abs();
    println!("{label:52} got {got:.12}  want {want:.12}  |Δ| {error:.1e}");
    assert!(error < tolerance, "{label}: {got} vs {want} ({error:e})");
}

/// An energy against PySCF's: as the total, and on the LANL2DZ pair as the
/// energy above each code's own reference (their refined projector
/// integrals put the ECP-HF energies about 1e-8 apart).
fn agree_energy(label: &str, system: &Value, result: &CalcResult, got: f64, want: f64) {
    if paired(system) {
        agree(
            &format!("{label} (above the reference)"),
            got - result.energy.scf,
            want - system["scf_energy"].as_f64().unwrap(),
            TOL,
        );
    } else {
        agree(label, got, want, TOL);
    }
}

fn check(label: &str) {
    let fixture = reference();
    let system = system(&fixture, label);
    for case in system["state_average"].as_array().expect("cases") {
        let space = (
            case["electrons"].as_u64().unwrap(),
            case["orbitals"].as_u64().unwrap(),
        );
        let weights = &case["weights"];
        let states = weights.as_array().unwrap().len();
        let name = format!("{label} {states} states");
        let result = run(
            &spec(system, method(system), space, &tight(states, weights)),
            &name,
        );
        let block = result.multireference.as_ref().expect("multireference");
        assert_eq!(block.method, "CASSCF");
        assert_eq!(block.reported, "CASSCF");
        let casscf = block.casscf.as_ref().expect("casscf block");
        agree_energy(
            &format!("{name} average"),
            system,
            &result,
            result.energy.total,
            case["energy"].as_f64().unwrap(),
        );
        assert_eq!(result.energy.total.to_bits(), casscf.energy_total.to_bits());
        assert_eq!(casscf.states.len(), states, "{name}");
        let want = case["state_energies"].as_array().unwrap();
        let normalised = case["weights_normalised"].as_array().unwrap();
        let lowest = casscf.states[0].energy_total;
        let mut weighted = 0.0;
        for (k, state) in casscf.states.iter().enumerate() {
            agree_energy(
                &format!("{name} state {}", k + 1),
                system,
                &result,
                state.energy_total,
                want[k].as_f64().unwrap(),
            );
            assert!((state.weight - normalised[k].as_f64().unwrap()).abs() < 1e-15);
            let spin = 0.5 * (system["multiplicity"].as_f64().unwrap() - 1.0);
            assert!((state.spin_squared - spin * (spin + 1.0)).abs() < 1e-8);
            assert_eq!(
                state.excitation_energy.to_bits(),
                (state.energy_total - lowest).to_bits()
            );
            weighted += state.weight * state.energy_total;
        }
        assert!((weighted - result.energy.total).abs() < 1e-10, "{name}");
        for (got, want) in casscf
            .natural_occupations
            .iter()
            .zip(case["natural_occupations"].as_array().unwrap())
        {
            agree(
                &format!("{name} occupation"),
                *got,
                want.as_f64().unwrap(),
                OCCUPATION_TOL,
            );
        }
        assert!(casscf.gradient_norm < 1e-9, "{name}");
        let relaxed = casscf.relaxed_curvature.expect("relaxed check");
        assert!(relaxed > -1e-4, "{name}: {relaxed}");
        let escapes = casscf.saddle_escapes.expect("escapes");
        if label == "water 6-31G" && states == 3 {
            // The model's minimum from the reference orbitals is a saddle of
            // the relaxed energy (module docs).
            assert!(escapes >= 1, "{name}");
            assert!(
                case["from_reference"].as_f64().unwrap() > case["energy"].as_f64().unwrap() + 1e-3
            );
        }
        // A state average is spin-pure by construction: no spin warning.
        assert!(
            !result
                .warnings
                .iter()
                .any(|w| w.code == "MULTIREFERENCE_SPIN_STATE"),
            "{name}"
        );
        assert!(
            result
                .unc
                .omitted
                .iter()
                .any(|o| o.starts_with("state averaging")),
            "{name}"
        );
        if ecp(system) {
            assert!(result.ecp.is_some(), "{name}");
        }
        let report = qemicore::common::report::markdown::render(&result).expect("report");
        assert!(
            report.contains(&format!("State average over `{states}` states")),
            "{report}"
        );
    }
}

#[test]
fn water_state_averages_match_pyscf() {
    check("water 6-31G");
}

#[test]
fn a_def2_ecp_state_average_matches_pyscf() {
    check("H2Te 2.6 def2-SVP");
}

#[test]
fn an_open_shell_ecp_state_average_takes_both_components_of_a_pi_state() {
    check("SrH def2-SVP");
}

#[test]
fn a_lanl2dz_state_average_matches_pyscf() {
    check("NaH LANL2DZ+6-31G");
}

fn id(spec: &JobSpec) -> String {
    workflow::plan(spec, u64::MAX).expect("plan").run_id
}

fn canonical(spec: &JobSpec) -> Value {
    serde_json::from_str(
        &workflow::settings::canonical_spec(spec)
            .expect("canonical")
            .to_json()
            .expect("json"),
    )
    .expect("canonical json")
}

/// **Identity.** The weights are relative and written back normalised, so
/// `states = 2`, `weights = [1, 1]` and `weights = [3, 3]` are one job; a
/// state average is not the state-specific job, and other weights are
/// another.
#[test]
fn weights_are_relative_and_part_of_the_identity() {
    let fixture = reference();
    for label in ["water 6-31G", "H2Te 2.6 def2-SVP"] {
        let system = system(&fixture, label);
        let method = method(system);
        let job = |block: Value| spec(system, method, (2, 2), &block);
        let plain = job(json!({"states": 2}));
        let block = &canonical(&plain)["method"]["multireference"];
        assert_eq!(block["states"], 2, "{label}");
        assert_eq!(block["weights"], json!([0.5, 0.5]), "{label}");
        for same in [
            json!({"states": 2, "weights": [1, 1]}),
            json!({"states": 2, "weights": [3.0, 3.0]}),
        ] {
            assert_eq!(id(&job(same)), id(&plain), "{label}");
        }
        for other in [
            json!({}),
            json!({"states": 1}),
            json!({"states": 2, "weights": [2, 1]}),
            json!({"states": 3}),
        ] {
            assert_ne!(id(&job(other)), id(&plain), "{label}");
        }
        // A job without the members keeps its document.
        let single = canonical(&job(json!({})));
        assert!(single["method"]["multireference"].get("states").is_none());
        assert!(single["method"]["multireference"].get("weights").is_none());
    }
}

fn refused(spec: &JobSpec) -> qemicore::common::QError {
    match workflow::execute(&Ctx::new(), spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    }
}

/// **Refusals, by name.** An average on ECP-CASCI, weights without states
/// or of the wrong count, a weight that is not positive, no states, more
/// states than the space holds of the multiplicity. (NEVPT2 and CASPT2 on an
/// average, and every average on the factorised routes, run since
/// 2026-11-07: `sa_mrpt_jobs.rs`.)
#[test]
fn every_state_average_the_build_cannot_run_is_refused_by_name() {
    let fixture = reference();
    let water = system(&fixture, "water 6-31G");
    let h2te = system(&fixture, "H2Te 2.6 def2-SVP");
    let error = refused(&spec(h2te, "ECP-CASCI", (2, 2), &json!({"states": 2})));
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    for (block, field) in [
        (json!({"weights": [1, 1]}), "weights"),
        (json!({"states": 2, "weights": [1]}), "weights"),
        (json!({"states": 2, "weights": [1, 0]}), "weights"),
        (json!({"states": 2, "weights": [1, -1]}), "weights"),
        (json!({"states": 0}), "states"),
    ] {
        for system in [water, h2te] {
            let error = refused(&spec(system, method(system), (2, 2), &block));
            assert_eq!(error.code(), "INVALID_INPUT", "{block}: {error}");
            assert!(error.to_string().contains(field), "{block}: {error}");
        }
    }
    // Two electrons in two orbitals hold three singlets.
    for system in [water, h2te] {
        let error = refused(&spec(system, method(system), (2, 2), &json!({"states": 4})));
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        assert!(error.to_string().contains("3 states"), "{error}");
    }
}
