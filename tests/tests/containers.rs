//! One schema, three containers.
//!
//! The design principle is that the struct is canonical and every container is a view:
//! TOML, JSON and SQLite are three renderings of one schema, never three
//! parsers. That is a claim about behaviour, and this is where it is checked.
//!
//! The assertion that carries the most weight is not that each container parses
//! — it is that **the container does not reach the run id**. The id is the
//! content hash of the resolved spec, and it is what campaign deduplication,
//! the result store and the reproducibility promise all rest on. A
//! job authored in TOML and the same job as JSON must be the same run, or every
//! one of those breaks quietly the day someone converts a file.

use qemicore::common::schema::job::JobSpec;
use std::path::Path;

/// Water, written as a contract-first example.
const TOML: &str = r#"
[mol]
charge = 0
mult   = 1
geom = """
O   0.00000   0.00000   0.11730
H   0.00000   0.75720  -0.46920
H   0.00000  -0.75720  -0.46920
"""

[method]
method = "RHF"
basis  = "STO-3G"

[task]
prop = "energy"
"#;

fn from_toml() -> JobSpec {
    JobSpec::from_toml(TOML).expect("the plan's own example must parse")
}

/// TOML parses, and produces the fields it looks like it produces.
#[test]
fn the_hand_authored_container_parses() {
    let spec = from_toml();
    assert_eq!(spec.method.method, "RHF");
    assert_eq!(spec.method.basis, "STO-3G");
    assert_eq!(spec.task.prop, "energy");
    assert!(spec.mol.geom.contains("0.75720"), "{}", spec.mol.geom);
}

/// **The container does not reach the run id.**
///
/// The same job in TOML and in JSON is the same calculation, so it must hash to
/// the same id. If it did not, converting a file would fork every recorded run,
/// campaign dedup would stop deduplicating, and the result store would hold two
/// entries for one calculation — all silently, because both ids look fine.
#[test]
fn the_same_job_hashes_identically_in_either_container() {
    let via_toml = from_toml();
    let json = via_toml.to_json().expect("render JSON");
    let via_json = JobSpec::from_json(&json).expect("read back");

    assert_eq!(
        via_toml.content_hash().expect("hash").to_string(),
        via_json.content_hash().expect("hash").to_string(),
        "the container a job was authored in must not change its identity"
    );
}

/// A round trip through TOML is lossless, as promised.
///
/// Compared as canonical JSON rather than field by field, so a field added to
/// `JobSpec` tomorrow is covered without touching this test — the case a
/// hand-written comparison would silently stop covering.
#[test]
fn a_spec_round_trips_through_toml() {
    let original = from_toml();
    let rendered = original.to_toml().expect("render TOML");
    let read = JobSpec::from_toml(&rendered).expect("read back");
    assert_eq!(
        original.to_json().expect("json"),
        read.to_json().expect("json"),
        "TOML round trip lost or invented a field:\n{rendered}"
    );
}

/// The container is chosen by extension when the name says something.
#[test]
fn the_extension_selects_the_container() {
    let json = from_toml().to_json().expect("json");
    assert!(JobSpec::from_container(Path::new("j.json"), &json).is_ok());
    assert!(JobSpec::from_container(Path::new("j.toml"), TOML).is_ok());

    // And an extension that lies is believed, rather than silently corrected.
    // Guessing past a stated extension would mean a user who mislabels a file
    // never finds out.
    let error = JobSpec::from_container(Path::new("j.json"), TOML).expect_err("must refuse");
    assert!(error.to_string().contains("JSON"), "{error}");
}

/// An unnamed container is classified by content, and ambiguity is refused.
///
/// The refusal names *both* attempts. "malformed JSON" alone is misleading
/// advice for a file that was meant to be TOML, and the user who named their
/// file `input.dat` is exactly the one who needs to be told which it nearly was.
#[test]
fn an_unrecognized_extension_falls_back_to_content() {
    let json = from_toml().to_json().expect("json");
    assert!(JobSpec::from_container(Path::new("input.dat"), &json).is_ok());
    assert!(JobSpec::from_container(Path::new("input.dat"), TOML).is_ok());

    let error =
        JobSpec::from_container(Path::new("input.dat"), "!!! not a container").expect_err("refuse");
    let message = error.to_string();
    assert!(message.contains("as TOML"), "{message}");
    assert!(message.contains("as JSON"), "{message}");
    assert!(
        message.contains(".toml or .json"),
        "the refusal must say how to get one error instead of two: {message}"
    );
}

/// Unknown fields are rejected in TOML exactly as they are in JSON.
///
/// The alias and deny-unknown-fields behaviour lives on the struct, so both
/// containers inherit it — which is the payoff of that principle and the thing
/// three hand-written parsers would have got wrong in two different ways.
#[test]
fn an_unknown_field_is_refused_in_toml_too() {
    // Inside the table the example already has: a second `[method]` header is
    // refused by the TOML parser as a duplicate before the struct sees the key.
    let bad = TOML.replace("[method]", "[method]\nnot_a_field = 1");
    let refused = JobSpec::from_toml(&bad).expect_err("refuse").to_string();
    assert!(
        refused.contains("unknown field") && refused.contains("not_a_field"),
        "{refused}"
    );

    // ...and Qemica's field aliases work here as well.
    let aliased = r#"
[mol]
geom = "H 0 0 0\nH 0 0 0.74\n"
multiplicity = 1

[method]
method = "RHF"
basis  = "STO-3G"
"#;
    let spec = JobSpec::from_toml(aliased).expect("the `multiplicity` alias must work in TOML");
    assert_eq!(spec.mol.mult, 1);
}
