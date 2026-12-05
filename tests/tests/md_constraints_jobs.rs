//! `task.md.constraints = "h-bonds"`: bonds to hydrogen held at their
//! starting lengths along an MD trajectory.
//!
//! The scheme is tested where it lives (`qemicore_opt::md::constraints`).
//! Held here is the job:
//!
//! - the bonds are found, reported and held, a degree of freedom is removed
//!   for each, and the energy stays conserved at three times the default
//!   step;
//! - the member is in the identity only when it holds something;
//! - it is refused, by name, with the Langevin thermostat, on a structure
//!   with nothing to hold, and for an unknown rule.
//!
//! Water in STO-3G.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::Status;
use qemicore::workflow;
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692";

fn document(geometry: &str, md: &Value) -> Value {
    json!({
        "mol": {"geom": geometry},
        "method": {"method": "RHF", "basis": "STO-3G"},
        "rng_seed": 4,
        "task": {"prop": "md", "md": md}
    })
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[test]
fn bonds_to_hydrogen_are_held_and_the_energy_is_conserved_at_a_longer_step() {
    let job = document(
        WATER,
        &json!({"steps": 40, "stride": 1, "dt_fs": 1.5, "constraints": "h-bonds"}),
    );
    let result = workflow::execute(&Ctx::new(), &spec(&job)).expect("execute");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    let md = result.md.expect("md");
    assert_eq!(md.constraints, Some(vec![[0, 1], [0, 2]]));
    // 9 coordinates, 6 rigid motions, 2 held lengths.
    assert_eq!(md.degrees_of_freedom, 1);
    let start = &md.frames[0].positions;
    let lengths = [distance(start[0], start[1]), distance(start[0], start[2])];
    for frame in &md.frames {
        let p = &frame.positions;
        assert!((distance(p[0], p[1]) - lengths[0]).abs() < 1e-9);
        assert!((distance(p[0], p[2]) - lengths[1]).abs() < 1e-9);
    }
    // The angle is free and moves.
    let first = distance(start[1], start[2]);
    assert!(
        md.frames
            .iter()
            .any(|f| (distance(f.positions[1], f.positions[2]) - first).abs() > 1e-3)
    );
    assert!(
        md.diagnostics.max_deviation < 1e-4,
        "{}",
        md.diagnostics.max_deviation
    );
}

#[test]
fn the_member_is_in_the_identity_only_when_it_holds_something() {
    let id = |md: &Value| {
        workflow::settings::canonical_spec(&spec(&document(WATER, md)))
            .expect("canonical")
            .content_hash()
            .expect("a hash")
            .short()
    };
    let plain = id(&json!({"steps": 10}));
    assert_eq!(plain, id(&json!({"steps": 10, "constraints": "none"})));
    assert_ne!(plain, id(&json!({"steps": 10, "constraints": "h-bonds"})));
}

#[test]
fn the_member_is_refused_where_nothing_can_be_held() {
    let refusal = |geometry: &str, md: &Value| {
        workflow::execute(&Ctx::new(), &spec(&document(geometry, md)))
            .map_or_else(|e| format!("{e:?}"), |r| format!("{:?}", r.error))
    };
    for (geometry, md) in [
        (
            WATER,
            json!({"steps": 10, "constraints": "h-bonds", "thermostat": "langevin"}),
        ),
        (
            "H 0 0 0\nH 0 0 0.74",
            json!({"steps": 10, "constraints": "h-bonds"}),
        ),
        (WATER, json!({"steps": 10, "constraints": "angles"})),
    ] {
        let message = refusal(geometry, &md);
        assert!(message.contains("task.md.constraints"), "{message}");
    }
}
