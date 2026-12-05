//! `task.md.equilibration`: where the decorrelated sample of an MD job starts.
//!
//! The choice itself is tested where it lives (`qemicore_opt::md::samples`).
//! Held here is the job:
//!
//! - `"auto"` changes the sample and nothing else: the trajectory is the
//!   default job's frame for frame, and `md.samples.discarded` is reported;
//! - the member is in the canonical job, and so the identity, only when it
//!   says `"auto"`;
//! - an unknown rule is refused by name.
//!
//! H₂ in STO-3G: 200 steps cost 200 two-function SCFs.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

fn document(rule: Option<&str>) -> Value {
    let mut md =
        json!({"steps": 200, "stride": 1, "thermostat": "langevin", "temperature_k": 600.0});
    if let Some(rule) = rule {
        md["equilibration"] = json!(rule);
    }
    json!({
        "mol": {"geom": "H 0 0 0\nH 0 0 0.9"},
        "method": {"method": "RHF", "basis": "STO-3G"},
        "rng_seed": 3,
        "task": {"prop": "md", "md": md}
    })
}

fn run(document: &Value) -> CalcResult {
    let spec = JobSpec::from_json(&document.to_string()).expect("a job document");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result
}

#[test]
fn the_chosen_start_changes_the_sample_and_not_the_trajectory() {
    let default = run(&document(None)).md.expect("md");
    let chosen = run(&document(Some("auto"))).md.expect("md");
    assert_eq!(default.frames, chosen.frames);
    let (fixed, free) = (
        default.samples.expect("a sample"),
        chosen.samples.expect("a sample"),
    );
    assert_eq!(fixed.discarded, None);
    let discarded = free.discarded.expect("the start is reported");
    // The search stays in the first half unless the default's own start
    // (a fifth of the 201 frames) wins.
    assert!(discarded <= 100, "{discarded}");
    assert!(
        free.steps[0] == discarded,
        "{:?} from {discarded}",
        free.steps
    );
    // Effective samples, frames over spacing: never fewer than the default's.
    let worth = |discarded: usize, interval: usize| (201 - discarded) as f64 / interval as f64;
    assert!(worth(discarded, free.interval) >= worth(41, fixed.interval) - 1.0);
}

#[test]
fn the_member_is_in_the_identity_only_when_it_says_auto() {
    let id = |rule| {
        let spec = JobSpec::from_json(&document(rule).to_string()).expect("a job document");
        workflow::settings::canonical_spec(&spec)
            .expect("canonical")
            .content_hash()
            .expect("a hash")
            .short()
    };
    assert_eq!(id(None), id(Some("fraction")));
    assert_ne!(id(None), id(Some("auto")));
}

#[test]
fn an_unknown_rule_is_refused_by_name() {
    let spec = JobSpec::from_json(&document(Some("half")).to_string()).expect("a job document");
    let error = workflow::execute(&Ctx::new(), &spec)
        .map_or_else(|e| format!("{e:?}"), |r| format!("{:?}", r.error));
    assert!(error.contains("task.md.equilibration"), "{error}");
}
