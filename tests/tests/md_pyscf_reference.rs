//! An MD job against another program's trajectory.
//!
//! `tests/fixtures/md-pyscf` holds microcanonical trajectories of water in
//! def2-SVP written once by PySCF's velocity-Verlet integrator from stated
//! positions and velocities. The same job here has to follow them: the
//! integrator, the masses, the unit of time and the forces all enter.
//!
//! - Hartree–Fock: every frame of 20 steps.
//! - PBE: the first 8 steps on the `fine` grid; what is left is the two
//!   programs' quadratures.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::Status;
use qemicore::workflow;
use serde_json::{Value, json};

fn reference() -> Value {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/md-pyscf/md-reference.json"
    ))
    .expect("the fixture");
    serde_json::from_str(&text).expect("the fixture is JSON")
}

fn numbers(value: &Value) -> Vec<f64> {
    match value {
        Value::Array(items) => items.iter().flat_map(numbers).collect(),
        other => vec![other.as_f64().expect("a number")],
    }
}

/// The largest differences in position (bohr), potential and kinetic energy
/// (Hartree) between a job from the reference's start and the reference's
/// run `label`, over the first `steps` steps.
fn deviation(label: &str, method: &Value, engine: &Value, steps: usize) -> (f64, f64, f64) {
    let reference = reference();
    let geometry = reference["geometry_angstrom"]
        .as_str()
        .expect("a geometry")
        .replace("; ", "\n");
    let spec = JobSpec::from_json(
        &json!({
            "mol": {"geom": geometry},
            "method": method,
            "engine": engine,
            "task": {"prop": "md", "md": {
                "steps": steps, "stride": 1, "dt_fs": 0.5, "thermostat": "nve",
                "velocities": reference["velocities"]
            }}
        })
        .to_string(),
    )
    .expect("a job document");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let frames = result.md.expect("the trajectory").frames;
    assert_eq!(frames.len(), steps + 1);
    let theirs = reference["runs"]
        .as_array()
        .expect("runs")
        .iter()
        .find(|run| run["label"] == label)
        .expect("the run")["frames"]
        .as_array()
        .expect("frames")
        .clone();
    let mut worst = (0.0_f64, 0.0_f64, 0.0_f64);
    for (ours, theirs) in frames.iter().zip(&theirs) {
        let positions: Vec<f64> = ours.positions.iter().flatten().copied().collect();
        for (a, b) in positions.iter().zip(numbers(&theirs["positions"])) {
            worst.0 = worst.0.max((a - b).abs());
        }
        let potential = theirs["potential"].as_f64().expect("potential");
        let kinetic = theirs["kinetic"].as_f64().expect("kinetic");
        worst.1 = worst.1.max((ours.potential - potential).abs());
        worst.2 = worst.2.max((ours.kinetic - kinetic).abs());
    }
    worst
}

#[test]
fn a_hartree_fock_trajectory_follows_the_reference_program() {
    let (position, potential, kinetic) = deviation(
        "RHF",
        &json!({"method": "RHF", "basis": "def2-SVP"}),
        &json!({"fock": "dense"}),
        20,
    );
    assert!(position < 1e-7, "{position} bohr");
    assert!(potential < 1e-8, "{potential} Eh");
    assert!(kinetic < 1e-8, "{kinetic} Eh");
}

#[test]
fn a_kohn_sham_trajectory_follows_it_to_the_quadrature() {
    let (position, potential, kinetic) = deviation(
        "PBE",
        &json!({"method": "RHF", "basis": "def2-SVP", "functional": "PBE"}),
        &json!({"fock": "dense", "grid": {"preset": "fine"}}),
        8,
    );
    assert!(position < 5e-6, "{position} bohr");
    assert!(potential < 1e-7, "{potential} Eh");
    assert!(kinetic < 1e-7, "{kinetic} Eh");
}
