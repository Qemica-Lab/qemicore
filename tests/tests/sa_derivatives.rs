//! Gradients, an optimization and frequencies of one state of a
//! state-averaged CASSCF (`method.multireference.target`) through the job
//! surface — the state's CASSCF energy in the averaged orbitals, and its own
//! NEVPT2 total — all-electron and on ECP references, against PySCF.
//!
//! Every job averages the two lowest singlets of a (2,2) window with equal
//! weights and targets state 1, the excited state. The derivative is a
//! central difference of that state's energy at the default step (1e-3
//! bohr), the average re-optimised at every displaced geometry: the
//! state-averaged CASSCF state's surface, which PySCF differentiates
//! analytically with the orbital and CI response.
//!
//! Reference: `tests/fixtures/sa-derivatives/pyscf-reference.json`,
//! generated once with PySCF 2.13.0 fed this repository's own basis and ECP
//! numbers (the fixture's README has the script, versions and date). No test
//! runs Python.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

/// Gradient components against PySCF's, Hartree per bohr.
const GRADIENT_TOL: f64 = 1e-6;
/// State energies against PySCF's, Hartree.
const ENERGY_TOL: f64 = 1e-8;
const BOHR_PER_ANGSTROM: f64 = 1.889_726_124_565_062;

fn reference() -> Value {
    serde_json::from_str(include_str!(
        "../fixtures/sa-derivatives/pyscf-reference.json"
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
                atom[0].as_str().expect("symbol"),
                r[0].as_f64().unwrap(),
                r[1].as_f64().unwrap(),
                r[2].as_f64().unwrap()
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The targeted state average of `entry` on `atoms`.
fn job(entry: &Value, atoms: &Value, method: &str, prop: &str) -> JobSpec {
    let mut spec: JobSpec = serde_json::from_value(json!({
        "mol": {"geom": geometry(atoms), "mult": entry["multiplicity"]},
        "method": {
            "method": method,
            "basis": entry["family"],
            "frozen_core": "none",
            "multireference": {
                "states": entry["weights"].as_array().unwrap().len(),
                "weights": entry["weights"],
                "target": entry["target"],
                "gradient_tolerance": 1e-9,
                "energy_tolerance": 1e-12,
                "max_iterations": 400,
            },
        },
        "task": {
            "prop": prop,
            "active_space": {"electrons": entry["electrons"], "orbitals": entry["orbitals"]},
        },
    }))
    .expect("job");
    if prop == "frequencies" {
        spec.engine.thermo =
            Some(serde_json::from_value(json!({"masses_u": entry["masses_u"]})).expect("thermo"));
    }
    spec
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

fn check_gradients(label: &str) {
    let fixture = reference();
    let system = find(&fixture, "gradients", label);
    for case in system["results"].as_array().expect("results") {
        let method = case["method"].as_str().unwrap();
        let name = format!("{label} {method} state 1");
        let result = run(&job(system, &system["atoms"], method, "gradient"), &name);
        agree(
            &format!("{name} energy"),
            result.energy.total,
            case["energy"].as_f64().unwrap(),
            ENERGY_TOL,
        );
        let block = result.multireference.as_ref().expect("multireference");
        assert!(block.reported.ends_with(", state 1"), "{}", block.reported);
        let gradient = result.gradient.as_ref().expect("gradient");
        assert_eq!(gradient.method, "finite-difference", "{name}");
        let want = case["gradient"].as_array().unwrap();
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
    }
}

#[test]
fn an_excited_state_casscf_and_nevpt2_gradient_matches_pyscf() {
    check_gradients("LiH 6-31G");
}

#[test]
fn a_lanl2dz_excited_state_gradient_matches_pyscf() {
    check_gradients("NaH LANL2DZ+6-31G");
}

#[test]
fn a_def2_excited_state_casscf_and_nevpt2_gradient_matches_pyscf() {
    check_gradients("AgH def2-SVP");
}

/// The targeted energy job reports the state, and the average is still on
/// the result: `energy.total` is state 1's, `casscf.states` both states.
#[test]
fn a_targeted_energy_reports_its_state_beside_the_average() {
    let fixture = reference();
    let lih = find(&fixture, "gradients", "LiH 6-31G");
    let result = run(&job(lih, &lih["atoms"], "CASSCF", "energy"), "energy");
    let states = &lih["state_energies"];
    agree(
        "LiH target energy",
        result.energy.total,
        states[1].as_f64().unwrap(),
        ENERGY_TOL,
    );
    let casscf = result
        .multireference
        .as_ref()
        .and_then(|m| m.casscf.as_ref())
        .expect("casscf");
    assert_eq!(casscf.states.len(), 2);
    let average = 0.5 * (states[0].as_f64().unwrap() + states[1].as_f64().unwrap());
    agree("LiH average", casscf.energy_total, average, ENERGY_TOL);
}

/// An excited-state optimization from the ground state's bond length reaches
/// PySCF's state-1 minimum (2.15 Å, from 1.62), and frequencies there match
/// its harmonic analysis.
#[test]
fn an_excited_state_optimization_and_frequencies_match_pyscf() {
    let fixture = reference();
    let point = find(&fixture, "stationary_points", "LiH 6-31G state 1");
    // The state-1 surface is soft (629 cm-1): the optimizer's default force
    // and step criteria leave the bond some 5e-3 bohr short, so the search
    // is held to tighter ones.
    let mut search = job(point, &point["start"], "CASSCF", "optimize");
    search.engine.opt = Some(
        serde_json::from_value(json!({
            "max_force": 2e-5, "rms_force": 1e-5,
            "max_displacement": 1e-4, "rms_displacement": 1e-4,
        }))
        .expect("opt"),
    );
    let optimized = run(&search, "optimize");
    let opt = optimized.opt.as_ref().expect("optimization");
    assert!(opt.converged);
    let (p, q) = (opt.geometry[0], opt.geometry[1]);
    let length = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
    agree(
        "LiH state 1 bond length (bohr)",
        length,
        point["bond_length"].as_f64().unwrap() * BOHR_PER_ANGSTROM,
        1e-3, // measured 3.7e-4
    );
    agree(
        "LiH state 1 energy at the minimum",
        optimized.energy.total,
        point["energy"].as_f64().unwrap(),
        1e-6,
    );
    let harmonic = run(
        &job(point, &point["minimum"], "CASSCF", "frequencies"),
        "frequencies",
    );
    let freq = harmonic.freq.as_ref().expect("frequencies");
    let modes: Vec<f64> = freq
        .wavenumbers
        .iter()
        .copied()
        .filter(|w| *w > 100.0)
        .collect();
    assert_eq!(modes.len(), 1, "{:?}", freq.wavenumbers);
    agree(
        "LiH state 1 wavenumber",
        modes[0],
        point["wavenumbers"][0].as_f64().unwrap(),
        0.5,
    );
}

/// A target needs an average and must name one of its states; a derivative
/// of an average without one is refused and says how to name it.
#[test]
fn a_target_is_one_state_of_an_average() {
    let fixture = reference();
    let lih = find(&fixture, "gradients", "LiH 6-31G");
    let refused = |spec: &JobSpec| -> String {
        match workflow::execute(&Ctx::new(), spec) {
            Err(error) => error.to_string(),
            Ok(result) => result.error.expect("refused").to_string(),
        }
    };
    let mut beyond = job(lih, &lih["atoms"], "CASSCF", "energy");
    beyond.method.multireference.as_mut().unwrap().target = Some(2);
    assert!(refused(&beyond).contains("counted from 0"));
    let mut alone = job(lih, &lih["atoms"], "CASSCF", "energy");
    let block = alone.method.multireference.as_mut().unwrap();
    block.states = None;
    block.weights = None;
    assert!(refused(&alone).contains("method.multireference.states"));
    let mut untargeted = job(lih, &lih["atoms"], "NEVPT2", "gradient");
    untargeted.method.multireference.as_mut().unwrap().target = None;
    assert!(refused(&untargeted).contains("method.multireference.target"));
    let identity = |spec: &JobSpec| workflow::plan(spec, u64::MAX).expect("plan").run_id;
    let zero = {
        let mut spec = job(lih, &lih["atoms"], "CASSCF", "energy");
        spec.method.multireference.as_mut().unwrap().target = Some(0);
        spec
    };
    assert_ne!(
        identity(&zero),
        identity(&job(lih, &lih["atoms"], "CASSCF", "energy"))
    );
}
