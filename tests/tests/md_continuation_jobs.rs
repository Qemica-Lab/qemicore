//! What is done with a finished MD job: its frames as extended XYZ, and the
//! job that continues it (`task.md.final_state`, `task.md.velocities`,
//! `qemicore_workflow::md::{extxyz, continuation}`, `qemicore trajectory`).
//!
//! - **A continuation carries the dynamics on.** Twenty NVE steps, continued
//!   for twenty more, end where forty uninterrupted steps end, to what the
//!   ångström text of the geometry allows.
//! - **The continuation job** has the final geometry and velocities, the
//!   seed moved on by one, and asks for its own final state.
//! - **Extended XYZ** has one block per stored frame, in ångström, eV and
//!   eV/Å, the forces minus the gradients.
//! - **Identity and refusals by name.**
//!
//! Water RHF/STO-3G.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0.1272\nH 0 0.7581 -0.5086\nH 0 -0.7581 -0.5086";
const HARTREE_PER_EV: f64 = 1.0 / 27.211_386_245_988;
const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

fn water_md(md: &Value) -> JobSpec {
    let document = json!({
        "mol": {"geom": WATER},
        "method": {"method": "RHF", "basis": "STO-3G"},
        "rng_seed": 7,
        "task": {"prop": "md", "md": md}
    });
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(spec: &JobSpec) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("execute");
    // Short runs draw no decorrelated sample, which is a warning.
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result
}

fn canonical_id(spec: &JobSpec) -> String {
    workflow::settings::canonical_spec(spec)
        .expect("canonical")
        .content_hash()
        .expect("a hash")
        .short()
}

#[test]
fn a_continued_trajectory_ends_where_the_uninterrupted_one_does() {
    let first = water_md(&json!({"steps": 20, "stride": 20, "final_state": true}));
    let half = run(&first);
    let state = half
        .md
        .as_ref()
        .unwrap()
        .final_state
        .as_ref()
        .expect("the final state");
    assert_eq!(state.positions.len(), 3);
    assert_eq!(state.velocities.len(), 3);
    assert!((state.time_fs - 10.0).abs() < 1e-12);

    // The continuation: the final geometry and velocities, the seed moved
    // on, the same number of steps unless another is given.
    let next = workflow::md::continuation(&first, &half, None).expect("a continuation");
    let block = next.task.md.as_deref().expect("the block");
    assert_eq!(block.velocities.as_ref(), Some(&state.velocities));
    assert_eq!(block.seed, Some(8));
    assert_eq!(block.steps, Some(20));
    assert_eq!(block.final_state, Some(true));
    let longer = workflow::md::continuation(&first, &half, Some(5)).expect("a continuation");
    assert_eq!(longer.task.md.as_deref().unwrap().steps, Some(5));

    // Carried on, it ends where forty uninterrupted steps end.
    let continued = run(&next);
    let whole = run(&water_md(
        &json!({"steps": 40, "stride": 20, "final_state": true}),
    ));
    let (a, b) = (
        continued.md.as_ref().unwrap().final_state.as_ref().unwrap(),
        whole.md.as_ref().unwrap().final_state.as_ref().unwrap(),
    );
    for (x, y) in a
        .positions
        .iter()
        .flatten()
        .zip(b.positions.iter().flatten())
    {
        assert!((x - y).abs() < 1e-8, "{x} against {y}");
    }
    for (x, y) in a
        .velocities
        .iter()
        .flatten()
        .zip(b.velocities.iter().flatten())
    {
        assert!((x - y).abs() < 1e-8, "{x} against {y}");
    }
    let last = |result: &CalcResult| result.md.as_ref().unwrap().frames.last().unwrap().potential;
    assert!((last(&continued) - last(&whole)).abs() < 1e-8);
}

#[test]
fn the_frames_are_written_as_extended_xyz() {
    let spec = water_md(&json!({"steps": 4, "stride": 2}));
    let result = run(&spec);
    let frames = &result.md.as_ref().unwrap().frames;
    assert_eq!(frames.len(), 3);
    let text = workflow::md::extxyz(&spec, &result).expect("extended xyz");
    let lines: Vec<&str> = text.lines().collect();
    // Three frames of a count line, a comment line and three atoms.
    assert_eq!(lines.len(), 3 * 5);
    for (block, frame) in lines.chunks(5).zip(frames) {
        assert_eq!(block[0], "3");
        assert!(block[1].starts_with("Properties=species:S:1:pos:R:3:forces:R:3 energy="));
        assert!(block[1].contains(&format!("step={} ", frame.step)));
        let energy: f64 = block[1]
            .split("energy=")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|value| value.parse().ok())
            .expect("an energy");
        assert!((energy * HARTREE_PER_EV - frame.potential).abs() < 1e-10);
        for (line, (position, gradient)) in block[2..]
            .iter()
            .zip(frame.positions.iter().zip(&frame.gradient))
        {
            let fields: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(fields.len(), 7);
            assert!(["O", "H"].contains(&fields[0]));
            let number = |i: usize| fields[i].parse::<f64>().expect("a number");
            for axis in 0..3 {
                assert!((number(1 + axis) * BOHR_PER_ANGSTROM - position[axis]).abs() < 1e-8);
                let force = number(4 + axis) * HARTREE_PER_EV / BOHR_PER_ANGSTROM;
                assert!((force + gradient[axis]).abs() < 1e-8);
            }
        }
    }
    assert!(lines[2].starts_with("O "));
}

#[test]
fn the_members_enter_the_identity_only_when_they_say_something() {
    let plain = canonical_id(&water_md(&json!({"steps": 20})));
    assert_eq!(
        plain,
        canonical_id(&water_md(&json!({"steps": 20, "final_state": false})))
    );
    assert_ne!(
        plain,
        canonical_id(&water_md(&json!({"steps": 20, "final_state": true})))
    );
    let rest = json!([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
    assert_ne!(
        plain,
        canonical_id(&water_md(&json!({"steps": 20, "velocities": rest})))
    );
}

#[test]
fn what_cannot_be_done_is_refused_by_name() {
    let message = |error: QError| match error {
        QError::InvalidInput { field, message } => (field, message),
        other => panic!("expected an input refusal, got {other:?}"),
    };
    // One velocity per atom.
    let short = water_md(&json!({"steps": 20, "velocities": [[0.0, 0.0, 0.0]]}));
    let refused = match workflow::execute(&Ctx::new(), &short) {
        Err(error) => error,
        Ok(result) => result.error.expect("a refusal"),
    };
    assert_eq!(message(refused).0, "task.md.velocities");

    // A result that does not say where it ended cannot be continued.
    let spec = water_md(&json!({"steps": 4}));
    let result = run(&spec);
    let (field, text) = message(workflow::md::continuation(&spec, &result, None).unwrap_err());
    assert_eq!(field, "result");
    assert!(text.contains("task.md.final_state"), "{text}");

    // A result of another kind of job has no trajectory.
    let mut gradient = spec.clone();
    gradient.task.prop = "gradient".into();
    gradient.task.md = None;
    let result = run(&gradient);
    assert_eq!(
        message(workflow::md::extxyz(&spec, &result).unwrap_err()).0,
        "result"
    );
}
