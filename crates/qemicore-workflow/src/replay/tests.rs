//! Replay against records made here and then tampered with.
//!
//! What stands in for an independent reference in these tests is the
//! tampering itself: a record is changed in one known place by one known
//! amount — a float moved by exactly one representable double, one string
//! replaced — and the report has to name that place and that amount and
//! nothing else. The numbers themselves are checked against literature
//! elsewhere; what is checked here is that replay cannot be fooled.

use super::capsule::{self, Refresh};
use super::*;
use qemicore_common::schema::job::JobSpec;
use serde_json::json;
use std::path::PathBuf;
use std::sync::OnceLock;

const H2: &str = r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"energy"}}"#;

fn h2() -> JobSpec {
    JobSpec::from_json(H2).unwrap()
}

/// One record of H2, made once: every test that tampers works on a clone.
fn recorded() -> &'static Record {
    static RECORD: OnceLock<Record> = OnceLock::new();
    RECORD.get_or_init(|| record::job(&Ctx::new(), &h2()).unwrap())
}

fn replay(record: &Record) -> Report {
    of_record(&Ctx::new(), record, Options::default()).unwrap()
}

fn refusal(result: Result<Report>) -> (String, String) {
    match result.expect_err("refused") {
        QError::InvalidInput { field, message } => (field, message),
        other => panic!("refused with {other:?}"),
    }
}

fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-replay-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&root).unwrap();
    root
}

/// The checks `tests/tests/release.rs` applies to a generated artifact, for
/// the ones generated here: no path, no clock, no date.
fn assert_nothing_volatile(text: &str, what: &str) {
    for forbidden in [
        "/Users/",
        "/home/",
        "/tmp/",
        "\\\\",
        "generated at",
        "timestamp",
        "hostname",
    ] {
        assert!(!text.contains(forbidden), "{what} contains {forbidden:?}");
    }
    let chars: Vec<char> = text.chars().collect();
    for window in chars.windows(10) {
        let dated = window[0] == '2'
            && window[1] == '0'
            && window[2..4].iter().all(char::is_ascii_digit)
            && window[4] == '-'
            && window[5..7].iter().all(char::is_ascii_digit)
            && window[7] == '-';
        assert!(
            !dated,
            "{what} contains a date: {}",
            window.iter().collect::<String>()
        );
    }
}

#[test]
fn a_record_replays_bitwise_and_every_artifact_is_byte_stable() {
    let record = recorded();
    assert_eq!(record.schema, RECORD_SCHEMA);
    assert_eq!(record.kind, Kind::Job);
    assert_eq!(record.release, release::running().unwrap());
    assert_eq!(record.platform, release::platform());
    assert_eq!(record.result["run"]["wall_seconds"], json!(0.0));
    assert!(
        record
            .request_hash
            .starts_with(record.result["run"]["id"].as_str().unwrap())
    );
    assert_eq!(record.request_hash.len(), 64);
    // The embedded request is the resolved one: settings the sparse request
    // left out are spelled out, and resolving it again changes nothing.
    assert!(record.request["engine"].is_object());
    let embedded: JobSpec = serde_json::from_value(record.request.clone()).unwrap();
    let again = crate::settings::canonical_spec(&embedded).unwrap();
    assert_eq!(
        again.content_hash().unwrap().to_string(),
        record.request_hash
    );

    let report = replay(record);
    assert!(report.is_identical(), "{}", report.summary());
    assert_eq!(report.verdict, Verdict::Identical);
    assert_eq!(report.release.matches, ReleaseMatch::Identity);
    assert_eq!(report.differences_total, 0);
    assert!(report.compared_fields >= 30, "{}", report.compared_fields);
    assert_eq!(report.recorded_digest, report.replayed_digest);
    assert_eq!(report.request.recorded, report.request.replayed);
    assert_eq!(report.memory_limit_bytes, u64::MAX);
    let excluded: Vec<&str> = report.excluded.iter().map(|e| e.pointer.as_str()).collect();
    assert_eq!(
        excluded,
        [
            "/run/wall_seconds",
            "/run/cached",
            "/run/intent",
            "/run/experiment",
            "/cache_audit"
        ]
    );
    assert!(report.excluded.iter().all(|e| !e.reason.is_empty()));
    assert!(report.summary().contains("bitwise identical"));

    // Two records of one request, two reports of one replay: the same bytes.
    let text = record.to_json().unwrap();
    assert_eq!(
        text,
        record::job(&Ctx::new(), &h2()).unwrap().to_json().unwrap()
    );
    assert_eq!(Record::from_json(&text).unwrap(), *record);
    assert_eq!(report.to_json().unwrap(), replay(record).to_json().unwrap());
    let parsed: Report = serde_json::from_str(&report.to_json().unwrap()).unwrap();
    assert_eq!(parsed, report);
    assert_nothing_volatile(&text, "the record");
    assert_nothing_volatile(&report.to_json().unwrap(), "the report");
}

#[test]
fn one_ulp_and_one_string_are_reported_at_their_pointers() {
    let mut tampered = recorded().clone();
    let energy = tampered.result["energy"]["total"].as_f64().unwrap();
    let moved = f64::from_bits(energy.to_bits() + 1);
    tampered.result["energy"]["total"] = json!(moved);
    let report = replay(&tampered);
    assert_eq!(report.verdict, Verdict::Different);
    assert_eq!(report.differences_total, 1, "{:?}", report.differences);
    let found = &report.differences[0];
    assert_eq!(found.pointer, "/energy/total");
    assert_eq!(found.ulps, Some(1));
    let bits = |v: &Option<Value>| v.as_ref().and_then(Value::as_f64).map(f64::to_bits);
    assert_eq!(bits(&found.recorded), Some(moved.to_bits()));
    assert_eq!(bits(&found.replayed), Some(energy.to_bits()));
    assert_ne!(report.recorded_digest, report.replayed_digest);
    assert!(
        report.summary().contains("/energy/total"),
        "{}",
        report.summary()
    );
    assert!(report.summary().contains("1 ulp"), "{}", report.summary());

    // A string, and a second float far away, together.
    let mut tampered = recorded().clone();
    tampered.result["plan"]["level"] = json!("RHF/STO-3G (edited)");
    let homo = tampered.result["diag"]["homo"].as_f64().unwrap();
    tampered.result["diag"]["homo"] = json!(homo * 2.0);
    let report = replay(&tampered);
    let pointers: Vec<&str> = report
        .differences
        .iter()
        .map(|d| d.pointer.as_str())
        .collect();
    assert_eq!(pointers, ["/diag/homo", "/plan/level"]);
    assert_eq!(
        report.differences[0].ulps,
        Some(1 << 52),
        "doubling is one binade"
    );
    assert_eq!(report.differences[1].ulps, None);
    assert_eq!(
        report.differences[1].recorded,
        Some(json!("RHF/STO-3G (edited)"))
    );
    assert_eq!(report.differences[1].replayed, Some(json!("RHF/STO-3G")));

    // A signed zero is a different bit pattern, and is reported as one.
    let mut tampered = recorded().clone();
    tampered.result["energy"]["total"] = json!(-0.0);
    let mut zero = tampered.clone();
    zero.result["energy"]["total"] = json!(0.0);
    let (a, b) = (replay(&tampered), replay(&zero));
    assert_ne!(a.differences[0].ulps, b.differences[0].ulps);
    assert_ne!(a.recorded_digest, b.recorded_digest);
}

#[test]
fn invocation_members_are_excluded_and_unmodelled_ones_are_not_dropped() {
    let mut record = recorded().clone();
    record.result["run"]["wall_seconds"] = json!(12.5);
    record.result["run"]["cached"] = json!(true);
    record.result["run"]["intent"] = json!("a caller's note");
    record.result["run"]["experiment"] = json!("sweep-7");
    assert!(replay(&record).is_identical());

    // A member this build's result type has no field for would be dropped by
    // the typed reader and so by the audit's projection; the walk reads the
    // record as written and reports it.
    record.result["from_a_later_release"] = json!({"value": 1.5});
    let report = replay(&record);
    assert_eq!(report.verdict, Verdict::Different);
    assert_eq!(
        report.recorded_digest, report.replayed_digest,
        "the audit cannot see it"
    );
    assert_eq!(report.differences.len(), 1);
    assert_eq!(report.differences[0].pointer, "/from_a_later_release");
    assert_eq!(report.differences[0].replayed, None);

    // And a member the record lacks is reported from the other side.
    let mut record = recorded().clone();
    record.result.as_object_mut().unwrap().remove("symmetry");
    let report = replay(&record);
    assert_eq!(report.differences[0].pointer, "/symmetry");
    assert_eq!(report.differences[0].recorded, None);
    assert!(report.differences[0].replayed.is_some());
}

#[test]
fn a_result_without_its_request_is_refused_by_name() {
    let ctx = Ctx::new();
    let result = serde_json::to_string(&recorded().result).unwrap();
    let (field, message) = refusal(of_result(&ctx, &result, None, Options::default()));
    assert_eq!(field, "replay.request");
    assert!(message.starts_with("no embedded request"), "{message}");
    let id = recorded().result["run"]["id"].as_str().unwrap();
    assert!(
        message.contains(id) && message.contains("qemicore record"),
        "{message}"
    );
    let (field, _) = refusal(of_document(&ctx, &result, None, Options::default()));
    assert_eq!(field, "replay.request");

    // With the request — sparse, as it was submitted — it replays, and says
    // that a bare result names its release by version only.
    let report = of_document(&ctx, &result, Some(&h2()), Options::default()).unwrap();
    assert!(report.is_identical(), "{}", report.summary());
    assert_eq!(report.release.matches, ReleaseMatch::Version);
    assert_eq!(report.release.recorded, None);
    assert_eq!(report.recorded_platform, None);
    assert_eq!(report.request.recorded, id);
    assert!(report.request.replayed.starts_with(id));

    // Another molecule's request is not this result's.
    let other = JobSpec::from_json(&H2.replace("0.74", "0.75")).unwrap();
    let (field, message) = refusal(of_result(&ctx, &result, Some(&other), Options::default()));
    assert_eq!(field, "replay.request");
    assert!(
        message.contains("not the request that produced the result"),
        "{message}"
    );
    // And a record embeds its own: a second one is refused.
    let text = recorded().to_json().unwrap();
    let (field, _) = refusal(of_document(&ctx, &text, Some(&h2()), Options::default()));
    assert_eq!(field, "replay.request");
    assert!(
        of_document(&ctx, &text, None, Options::default())
            .unwrap()
            .is_identical()
    );
}

#[test]
fn a_different_release_is_refused_unless_asked_for_and_then_compared() {
    let ctx = Ctx::new();
    let across = Options {
        across_releases: true,
    };
    let running = release::running().unwrap();

    // The same version built with another toolchain: a different identity.
    let mut other = recorded().clone();
    other.release = Release::of(
        &running.version,
        &running.numerical_convention,
        "[toolchain]\nchannel = \"1.60.0\"\n",
        release::LOCK,
    )
    .unwrap();
    assert_ne!(other.release.identity, running.identity);
    let (field, message) = refusal(of_record(&ctx, &other, Options::default()));
    assert_eq!(field, "replay.release");
    assert!(
        message.starts_with(&format!(
            "replaying under a different release: {} vs {}",
            other.release.identity, running.identity
        )),
        "{message}"
    );
    assert!(message.contains("differs in toolchain") && message.contains("--across-releases"));
    let report = of_record(&ctx, &other, across).unwrap();
    assert!(report.is_identical(), "{}", report.summary());
    assert_eq!(report.release.matches, ReleaseMatch::Different);
    assert_eq!(report.release.differs_in, ["toolchain"]);
    assert!(report.release.across_releases);
    assert!(
        report
            .summary()
            .contains("replaying under a different release")
    );
    assert!(report.excluded.iter().any(|e| e.pointer == "/run/version"));

    // Another version: the result names it too, and that member is excluded
    // across releases — the numbers still have to match, and a moved one is
    // still found.
    let mut older = recorded().clone();
    older.release = Release::of(
        "0.0.9",
        &running.numerical_convention,
        "channel = \"1.97.1\"",
        release::LOCK,
    )
    .unwrap();
    older.result["run"]["version"] = json!("0.0.9");
    assert_eq!(
        refusal(of_record(&ctx, &older, Options::default())).0,
        "replay.release"
    );
    assert!(of_record(&ctx, &older, across).unwrap().is_identical());
    let energy = older.result["energy"]["scf"].as_f64().unwrap();
    older.result["energy"]["scf"] = json!(f64::from_bits(energy.to_bits() - 2));
    let report = of_record(&ctx, &older, across).unwrap();
    assert_eq!(report.differences.len(), 1);
    assert_eq!(
        (
            report.differences[0].pointer.as_str(),
            report.differences[0].ulps
        ),
        ("/energy/scf", Some(2))
    );

    // A bare result of another version, likewise.
    let bare = serde_json::to_string(&older.result).unwrap();
    let (field, message) = refusal(of_result(&ctx, &bare, Some(&h2()), Options::default()));
    assert_eq!(field, "replay.release");
    assert!(
        message.contains("qemicore 0.0.9") && message.contains("differs in version"),
        "{message}"
    );
    assert_eq!(
        of_result(&ctx, &bare, Some(&h2()), across)
            .unwrap()
            .differences_total,
        1
    );

    // Editing only the identity string is not a different release; it is a
    // record that contradicts itself.
    let mut edited = recorded().clone();
    edited.release.identity = "qemicore-0.1.0-0000000000000000".into();
    let (field, message) = refusal(of_record(&ctx, &edited, across));
    assert_eq!(field, "replay.release");
    assert!(message.contains("edited"), "{message}");
    // As is a release block that disagrees with the result beside it.
    let mut split = recorded().clone();
    split.release = Release::of(
        "0.0.9",
        &running.numerical_convention,
        "channel = \"1.97.1\"",
        release::LOCK,
    )
    .unwrap();
    let (field, message) = refusal(of_record(&ctx, &split, across));
    assert_eq!(field, "replay.record");
    assert!(message.contains("contradicts itself"), "{message}");
}

#[test]
fn unreadable_schemas_tiers_and_contradictory_records_are_refused() {
    let ctx = Ctx::new();
    let options = Options::default();
    let with = |pointer: &str, value: Value| {
        let mut record = recorded().clone();
        *record.result.pointer_mut(pointer).unwrap() = value;
        record
    };
    let cases = [
        (
            with("/schema", json!("result/9.0")),
            "replay.schema",
            "result/9.0",
        ),
        (
            with("/run/determinism", json!("recorded/fp64")),
            "replay.determinism",
            "recorded/fp64",
        ),
        (
            with("/run/id", json!("unknown")),
            "replay.result",
            "no run id",
        ),
        (
            with("/run/id", json!("00000000")),
            "replay.record",
            "contradicts itself",
        ),
        (
            with("/run/memory_limit_bytes", json!(1024)),
            "replay.record",
            "ceiling",
        ),
        (
            with("/energy", json!("not an object")),
            "replay.result",
            "does not read as",
        ),
    ];
    for (record, field, wanted) in cases {
        let (got, message) = refusal(of_record(&ctx, &record, options));
        assert_eq!(got, field, "{message}");
        assert!(message.contains(wanted), "{wanted}: {message}");
    }
    let mut record = recorded().clone();
    record.request["mol"] = json!(7);
    assert_eq!(
        refusal(of_record(&ctx, &record, options)).0,
        "replay.request"
    );
    let mut record = recorded().clone();
    record.schema = "qemicore.replay-record/9".into();
    assert_eq!(
        refusal(of_record(&ctx, &record, options)).0,
        "replay.record"
    );
    assert!(Record::from_json(&record.to_json().unwrap()).is_err());
    assert!(Record::from_json("{}").is_err());
    let (field, message) = refusal(of_document(&ctx, r#"{"schema":"plan/0.1"}"#, None, options));
    assert_eq!(field, "replay.record");
    assert!(message.contains("plan/0.1"), "{message}");
    assert_eq!(
        refusal(of_document(&ctx, "not json", None, options)).0,
        "replay.record"
    );
    let (field, message) = refusal(of_document(
        &ctx,
        r#"{"schema":"qemicore.quantum-result/1"}"#,
        None,
        options,
    ));
    assert_eq!(field, "replay.request");
    assert!(message.contains("digest"), "{message}");

    ctx.cancel_token().cancel();
    assert_eq!(
        of_record(&ctx, recorded(), options).unwrap_err().code(),
        "CANCELLED"
    );
}

/// The record's ceiling drives the replay, whatever the caller's is — and a
/// caller with less is refused, since the ceiling is part of what a result
/// reports.
#[test]
fn the_recorded_memory_ceiling_drives_the_replay() {
    let gib = 1_u64 << 30;
    let record = record::job(&Ctx::new().with_memory_limit(gib), &h2()).unwrap();
    assert_eq!(record.memory_limit_bytes, gib);
    assert_eq!(record.result["run"]["memory_limit_bytes"], json!(gib));
    for ctx in [
        Ctx::new(),
        Ctx::new().with_memory_limit(4 * gib),
        Ctx::new().with_memory_limit(gib),
    ] {
        let report = of_record(&ctx, &record, Options::default()).unwrap();
        assert!(report.is_identical(), "{}", report.summary());
        assert_eq!(report.memory_limit_bytes, gib);
    }
    let small = Ctx::new().with_memory_limit(gib / 2);
    let (field, message) = refusal(of_record(&small, &record, Options::default()));
    assert_eq!(field, "replay.memory");
    assert!(message.contains(&gib.to_string()), "{message}");
}

#[test]
fn replay_does_not_depend_on_the_thread_count() {
    let water = JobSpec::from_json(
        r#"{"mol":{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},"method":{"method":"MP2","basis":"STO-3G"},"task":{"prop":"gradient"}}"#,
    )
    .unwrap();
    let pool = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    };
    let record = pool(3).install(|| record::job(&Ctx::new(), &water).unwrap());
    let reports: Vec<String> = [1, 2, 8]
        .into_iter()
        .map(|threads| {
            let report = pool(threads).install(|| replay(&record));
            assert!(
                report.is_identical(),
                "{threads} threads: {}",
                report.summary()
            );
            report.to_json().unwrap()
        })
        .collect();
    assert!(reports.windows(2).all(|pair| pair[0] == pair[1]));
}

#[test]
fn a_stored_run_replays_from_a_campaign_and_needs_its_request_from_a_store() {
    use crate::container::sqlite::Campaign;
    use crate::store::{SqliteStore, execute_cached};
    let ctx = Ctx::new();
    let root = scratch("stored");

    // A campaign keeps the requests it ran.
    let campaign_path = root.join("campaign.qdb");
    let id = {
        let mut campaign = Campaign::open(&campaign_path).unwrap();
        let job = campaign.add(&h2()).unwrap();
        let result = crate::execute(&ctx, &h2()).unwrap();
        campaign.finish(job, &result).unwrap();
        result.run.id
    };
    let report = of_stored(&ctx, &campaign_path, &id, None, Options::default()).unwrap();
    assert!(report.is_identical(), "{}", report.summary());
    assert_eq!(report.release.matches, ReleaseMatch::Version);
    let (field, message) = refusal(of_stored(
        &ctx,
        &campaign_path,
        "deadbeef",
        None,
        Options::default(),
    ));
    assert_eq!(field, "replay.run");
    assert!(message.contains("deadbeef"), "{message}");

    // A result store holds results by request hash, and not the requests.
    let store_path = root.join("store.qdb");
    {
        let mut store = SqliteStore::open(&store_path).unwrap();
        execute_cached(&ctx, &h2(), Some(&mut store)).unwrap();
    }
    let (field, message) = refusal(of_stored(&ctx, &store_path, &id, None, Options::default()));
    assert_eq!(field, "replay.request");
    assert!(message.starts_with("no embedded request"), "{message}");
    let report = of_stored(&ctx, &store_path, &id, Some(&h2()), Options::default()).unwrap();
    assert!(report.is_identical(), "{}", report.summary());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_quantum_request_is_recorded_and_replayed_through_the_same_mechanism() {
    let request = json!({"schema": crate::quantum::REQUEST_SCHEMA, "task": {
        "verb": "simulate",
        "circuit": {"format": "qasm3", "text":
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\nh q[0];\ncx q[0], q[1];\n"},
        "shots": 64, "seed": 11}});
    let ctx = Ctx::new();
    let record = record::quantum(&ctx, &request.to_string()).unwrap();
    assert_eq!(record.kind, Kind::Quantum);
    assert_eq!(record.result["status"], "ok", "{}", record.result);
    assert_eq!(record.result["content_hash"], json!(record.request_hash));
    // `document` tells the two kinds apart by the schema member.
    let by_document = record::document(
        &ctx,
        std::path::Path::new("bell.json"),
        &request.to_string(),
    )
    .unwrap();
    assert_eq!(by_document, record);

    let report = replay(&record);
    assert!(report.is_identical(), "{}", report.summary());
    assert_eq!(report.kind, Kind::Quantum);
    assert_eq!(report.recorded_digest, None);
    assert!(report.compared_fields >= 5);
    assert!(report.excluded.is_empty());

    // Move one integer of what the simulation produced by one.
    let mut tampered = record.clone();
    let data = tampered.result.pointer("/data").expect("data").clone();
    let pointer = find_integer(&data, "/data").expect("an integer in the data");
    let slot = tampered.result.pointer_mut(&pointer).unwrap();
    *slot = json!(slot.as_u64().unwrap() + 1);
    let report = replay(&tampered);
    assert_eq!(report.differences.len(), 1, "{:?}", report.differences);
    assert_eq!(report.differences[0].pointer, pointer);
    assert_eq!(report.differences[0].ulps, None);

    let mut contradictory = record.clone();
    contradictory.request_hash = "0".repeat(64);
    assert_eq!(
        refusal(of_record(&ctx, &contradictory, Options::default())).0,
        "replay.record"
    );
    // A different request under the recorded hash is not the recorded one.
    let mut swapped = record.clone();
    swapped.request["task"]["seed"] = json!(12);
    assert_eq!(
        refusal(of_record(&ctx, &swapped, Options::default())).0,
        "replay.request"
    );
}

/// The pointer of the first integer at or below `value`.
fn find_integer(value: &Value, pointer: &str) -> Option<String> {
    match value {
        Value::Number(n) if n.is_u64() => Some(pointer.to_string()),
        Value::Array(items) => items
            .iter()
            .enumerate()
            .find_map(|(i, item)| find_integer(item, &format!("{pointer}/{i}"))),
        Value::Object(members) => members
            .iter()
            .find_map(|(key, item)| find_integer(item, &format!("{pointer}/{key}"))),
        _ => None,
    }
}

fn write_requests(root: &std::path::Path) -> PathBuf {
    let requests = root.join("requests");
    std::fs::create_dir_all(&requests).unwrap();
    std::fs::write(requests.join("h2-rhf.json"), H2).unwrap();
    std::fs::write(
        requests.join("heh-uhf.toml"),
        "[mol]\ngeom = \"He 0 0 0\\nH 0 0 0.9\"\nmult = 2\n\n[method]\nmethod = \"UHF\"\nbasis = \"STO-3G\"\n",
    )
    .unwrap();
    std::fs::write(requests.join("README.md"), "not a request\n").unwrap();
    requests
}

#[test]
fn a_capsule_is_refreshed_checked_against_its_index_and_never_overwritten() {
    let ctx = Ctx::new();
    let root = scratch("capsule");
    let requests = write_requests(&root);
    let archive = root.join("archive");
    let running = release::running().unwrap();

    let directory = capsule::refresh(&ctx, &requests, &archive, Refresh::default()).unwrap();
    assert_eq!(
        directory,
        archive.join(&running.identity).join(release::platform())
    );
    let samples = capsule::load(&archive).unwrap();
    assert_eq!(samples.len(), 1);
    let index = &samples[0].index;
    assert_eq!(
        (index.release.clone(), index.sealed),
        (running.clone(), false)
    );
    let names: Vec<&str> = index.entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names, ["h2-rhf", "heh-uhf"]);
    assert_eq!(index.entries[0].request_hash, recorded().request_hash);
    assert_eq!(
        index.entries[0].result_hash,
        recorded().result_hash().unwrap()
    );
    assert!(index.entries.iter().all(|e| !e.must_stay_bitwise));
    let index_text = std::fs::read_to_string(directory.join(capsule::INDEX_FILE)).unwrap();
    assert_nothing_volatile(&index_text, "the index");

    let report = capsule::verify(&ctx, &archive).unwrap();
    assert!(report.passed() && report.release_sampled && report.build_sampled);
    assert_eq!(report.outcomes.len(), 2);
    assert!(
        report
            .outcomes
            .iter()
            .all(|o| o.same_build && o.is_identical())
    );
    assert!(report.findings().is_empty());
    assert_nothing_volatile(&report.to_json().unwrap(), "the capsule report");

    // Never overwritten; regenerated only on request, to the same bytes.
    let read_all = || -> Vec<(String, String)> {
        let mut files: Vec<_> = std::fs::read_dir(&directory)
            .unwrap()
            .map(|e| e.unwrap().path())
            .map(|p| {
                (
                    p.file_name().unwrap().to_string_lossy().into_owned(),
                    std::fs::read_to_string(p).unwrap(),
                )
            })
            .collect();
        files.sort();
        files
    };
    let before = read_all();
    let error = capsule::refresh(&ctx, &requests, &archive, Refresh::default()).unwrap_err();
    assert!(error.to_string().contains("--replace-unsealed"), "{error}");
    assert_eq!(read_all(), before);
    let replace = Refresh {
        seal: false,
        replace_unsealed: true,
    };
    capsule::refresh(&ctx, &requests, &archive, replace).unwrap();
    assert_eq!(
        read_all(),
        before,
        "a refresh reproduces the sample byte for byte"
    );

    // Sealed: a release's sample, not rewritten on any request.
    let seal = Refresh {
        seal: true,
        replace_unsealed: true,
    };
    capsule::refresh(&ctx, &requests, &archive, seal).unwrap();
    assert!(capsule::load(&archive).unwrap()[0].index.sealed);
    let sealed = read_all();
    for options in [Refresh::default(), replace, seal] {
        let error = capsule::refresh(&ctx, &requests, &archive, options).unwrap_err();
        assert!(error.to_string().contains("is sealed"), "{error}");
    }
    assert_eq!(read_all(), sealed);

    index_disagreements_are_refused(&archive, &directory, &running);
    unusable_requests_make_no_sample(&ctx, &root);
    std::fs::remove_dir_all(root).unwrap();
}

/// The index is checked against the files, each way it can disagree.
fn index_disagreements_are_refused(
    archive: &std::path::Path,
    directory: &std::path::Path,
    running: &Release,
) {
    let record_path = directory.join("h2-rhf.json");
    let original = std::fs::read_to_string(&record_path).unwrap();
    std::fs::write(&record_path, original.replace("\"H2\"", "\"D2\"")).unwrap();
    let error = capsule::load(archive).unwrap_err().to_string();
    assert!(
        error.contains("h2-rhf.json") && error.contains("the record's hash"),
        "{error}"
    );
    // Line endings alone are not a disagreement.
    std::fs::write(&record_path, original.replace('\n', "\r\n")).unwrap();
    capsule::load(archive).unwrap();
    std::fs::write(&record_path, &original).unwrap();
    std::fs::write(directory.join("stray.json"), "{}").unwrap();
    let error = capsule::load(archive).unwrap_err().to_string();
    assert!(
        error.contains("stray.json") && error.contains("does not list"),
        "{error}"
    );
    std::fs::remove_file(directory.join("stray.json")).unwrap();
    std::fs::write(directory.join(".DS_Store"), "").unwrap();
    capsule::load(archive).unwrap();
    std::fs::remove_file(&record_path).unwrap();
    let error = capsule::load(archive).unwrap_err().to_string();
    assert!(error.contains("cannot be read"), "{error}");
    std::fs::write(&record_path, &original).unwrap();
    let misplaced = archive.join(&running.identity).join("some-other-platform");
    std::fs::rename(directory, &misplaced).unwrap();
    let error = capsule::load(archive).unwrap_err().to_string();
    assert!(
        error.contains("lives in the directory its index names"),
        "{error}"
    );
}

/// Requests that cannot make a sample write nothing.
fn unusable_requests_make_no_sample(ctx: &Ctx, root: &std::path::Path) {
    let empty = root.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    assert!(capsule::refresh(ctx, &empty, &root.join("a"), Refresh::default()).is_err());
    std::fs::write(empty.join("Bad_Name.json"), H2).unwrap();
    let error = capsule::refresh(ctx, &empty, &root.join("a"), Refresh::default()).unwrap_err();
    assert!(error.to_string().contains("lower-case"), "{error}");
    std::fs::remove_file(empty.join("Bad_Name.json")).unwrap();
    std::fs::write(empty.join("broken.json"), "{\"mol\":{}}").unwrap();
    let error = capsule::refresh(ctx, &empty, &root.join("a"), Refresh::default()).unwrap_err();
    assert!(
        error.to_string().contains("broken.json")
            && error.to_string().contains("cannot be recorded"),
        "{error}"
    );
    assert!(
        !root.join("a").exists(),
        "nothing is written for a sample that cannot be completed"
    );
}

/// A sample from another release: replayed across releases, its differences
/// reported as findings, and binding only where the index says so.
#[test]
fn another_releases_sample_is_a_finding_unless_marked_binding() {
    let ctx = Ctx::new();
    let root = scratch("across");
    let archive = root.join("archive");
    let running = release::running().unwrap();
    let earlier = Release::of(
        "0.0.9",
        &running.numerical_convention,
        "channel = \"1.90.0\"",
        release::LOCK,
    )
    .unwrap();
    let platform = release::platform();

    let mut same = recorded().clone();
    same.release = earlier.clone();
    same.result["run"]["version"] = json!("0.0.9");
    let mut moved = same.clone();
    let energy = moved.result["energy"]["total"].as_f64().unwrap();
    moved.result["energy"]["total"] = json!(f64::from_bits(energy.to_bits() + 3));
    let mut unreadable = same.clone();
    unreadable.result["schema"] = json!("result/0.0");
    let records = [
        ("kept".to_string(), same),
        ("moved".to_string(), moved),
        ("unreadable".to_string(), unreadable),
    ];
    let write = |binding: bool| {
        let (index, files) = capsule::render_sample(&earlier, &platform, true, &records).unwrap();
        let index = if binding {
            index.replace(
                "\"must_stay_bitwise\": false",
                "\"must_stay_bitwise\": true",
            )
        } else {
            index
        };
        capsule::write_sample(
            &archive.join(&earlier.identity).join(&platform),
            &index,
            &files,
            &[],
        )
        .unwrap();
    };

    write(false);
    let report = capsule::verify(&ctx, &archive).unwrap();
    assert!(
        report.passed(),
        "nothing here is this build's, and nothing is marked"
    );
    assert!(!report.release_sampled && !report.build_sampled);
    let by_name = |name: &str| report.outcomes.iter().find(|o| o.name == name).unwrap();
    assert!(by_name("kept").is_identical() && !by_name("kept").same_build);
    let findings: Vec<String> = report.findings().iter().map(|o| o.name.clone()).collect();
    assert_eq!(findings, ["moved", "unreadable"]);
    let moved = by_name("moved").report.as_ref().unwrap();
    assert_eq!(
        (
            moved.differences[0].pointer.as_str(),
            moved.differences[0].ulps
        ),
        ("/energy/total", Some(3))
    );
    assert!(by_name("moved").summary().contains("different release"));
    let refusal = by_name("unreadable").refusal.as_ref().unwrap();
    assert!(refusal.to_string().contains("result/0.0"), "{refusal}");
    assert!(by_name("unreadable").summary().contains("not replayable"));

    write(true);
    let report = capsule::verify(&ctx, &archive).unwrap();
    assert!(!report.passed());
    let failures: Vec<String> = report.failures().iter().map(|o| o.path()).collect();
    assert_eq!(
        failures,
        [
            format!("{}/{platform}/moved", earlier.identity),
            format!("{}/{platform}/unreadable", earlier.identity)
        ]
    );
    assert!(report.findings().is_empty());

    another_platforms_sample_is_a_finding(&ctx, &root, &running);
    std::fs::remove_dir_all(root).unwrap();
}

/// The same release on another platform is replayed without crossing
/// releases, and is a finding, not a failure.
fn another_platforms_sample_is_a_finding(ctx: &Ctx, root: &std::path::Path, running: &Release) {
    let elsewhere = "another-platform";
    let mut foreign = recorded().clone();
    foreign.platform = elsewhere.into();
    let energy = foreign.result["energy"]["total"].as_f64().unwrap();
    foreign.result["energy"]["total"] = json!(f64::from_bits(energy.to_bits() + 1));
    let archive = root.join("platforms");
    let (index, files) =
        capsule::render_sample(running, elsewhere, false, &[("libm".to_string(), foreign)])
            .unwrap();
    capsule::write_sample(
        &archive.join(&running.identity).join(elsewhere),
        &index,
        &files,
        &[],
    )
    .unwrap();
    let report = capsule::verify(ctx, &archive).unwrap();
    assert!(report.passed() && report.release_sampled && !report.build_sampled);
    assert_eq!(report.findings().len(), 1);
    let finding = report.findings()[0].report.as_ref().unwrap();
    assert_eq!(finding.release.matches, ReleaseMatch::Identity);
    assert_eq!(finding.recorded_platform.as_deref(), Some(elsewhere));
    assert_eq!(finding.differences[0].ulps, Some(1));
}

/// The capability entry is assembled from the same constants the code
/// enforces, and says plainly what is not established.
#[test]
fn the_capability_entry_names_what_exists_and_what_does_not() {
    let entry = capabilities().unwrap();
    assert_eq!(entry["schemas"]["record"], RECORD_SCHEMA);
    assert_eq!(
        entry["release"]["identity"],
        release::running().unwrap().identity.as_str()
    );
    let excluded: Vec<&str> = entry["excluded"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p.as_str().unwrap())
        .collect();
    let report = replay(recorded());
    let reported: Vec<&str> = report.excluded.iter().map(|e| e.pointer.as_str()).collect();
    assert_eq!(excluded, reported);
    assert_eq!(entry["max_listed_differences"], compare::MAX_LISTED);
    assert_eq!(entry["earlier_release_binary_replay"], false);
    assert_eq!(entry["cross_platform_bitwise_established"], false);
    assert_eq!(entry["release_identity"]["source_hash"], false);
    assert_eq!(
        entry["sbom"]["data_sets"].as_array().unwrap().len(),
        sbom::DATA_SETS.len()
    );
    // Every refusal field the entry lists is one this module raises.
    let source = include_str!("../replay.rs");
    for field in entry["refusals"].as_array().unwrap() {
        let name = field.as_str().unwrap().strip_prefix("replay.").unwrap();
        assert!(
            source.contains(&format!("\"{name}\",")),
            "replay.{name} is raised somewhere"
        );
    }
}
