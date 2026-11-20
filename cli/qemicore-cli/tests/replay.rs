//! `qemicore record`, `replay`, `capsule` and `sbom`, as a user types them:
//! files in, files and exit codes out.
//!
//! ```text
//! qemicore record --request h2.json --output h2.record.json
//! qemicore replay h2.record.json
//! ```
//!
//! The comparison itself is tested where it lives
//! (`qemicore_workflow::replay`); what is held here is the contract of the
//! commands — which exit code means what, that the report is the standard
//! output, that a refusal names its reason on standard error and writes
//! nothing.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use qemicore::workflow::replay::Release;
use serde_json::{Value, json};

const H2: &str = r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"task":{"prop":"energy"}}"#;

fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "qemicore-replay-cli-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&root).unwrap();
    std::fs::write(root.join("h2.json"), H2).unwrap();
    root
}

fn qemicore_env(root: &Path, line: &str, env: &[(&str, &str)]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_qemicore"))
        .current_dir(root)
        .env_clear()
        .env("PATH", root.join("no-executables"))
        .env("RAYON_NUM_THREADS", "2")
        .envs(env.iter().copied())
        .args(line.split_whitespace())
        .output()
        .unwrap()
}

fn qemicore(root: &Path, line: &str) -> Output {
    qemicore_env(root, line, &[])
}

fn code(output: &Output) -> i32 {
    output.status.code().expect("an exit code")
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn json_of(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes)
        .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(bytes)))
}

fn read_json(path: &Path) -> Value {
    json_of(&std::fs::read(path).unwrap())
}

fn write_json(path: &Path, value: &Value) {
    std::fs::write(path, serde_json::to_string_pretty(value).unwrap()).unwrap();
}

#[test]
fn record_then_replay_is_identical_and_a_tampered_record_exits_twenty() {
    let root = scratch("record");
    let recorded = qemicore(&root, "record --request h2.json --output h2.record.json");
    assert_eq!(code(&recorded), 0, "{recorded:?}");
    assert!(recorded.stdout.is_empty(), "the record goes to its file");
    assert!(
        stderr(&recorded).contains("recorded"),
        "{}",
        stderr(&recorded)
    );
    assert!(!root.join("h2.record.json.part").exists());
    let record = read_json(&root.join("h2.record.json"));
    assert_eq!(record["schema"], "qemicore.replay-record/1");
    assert_eq!(record["kind"], "job");
    assert_eq!(record["result"]["run"]["wall_seconds"], json!(0.0));
    // The default ceiling of `run`, so a record is what `run` would report.
    assert_eq!(record["memory_limit_bytes"], json!(4_u64 << 30));
    let identity = record["release"]["identity"].as_str().unwrap();

    // Twice, to the same bytes.
    let again = qemicore(&root, "record -r h2.json -o again.json");
    assert_eq!(code(&again), 0, "{again:?}");
    assert_eq!(
        std::fs::read(root.join("again.json")).unwrap(),
        std::fs::read(root.join("h2.record.json")).unwrap()
    );

    let replayed = qemicore(&root, "replay h2.record.json");
    assert_eq!(code(&replayed), 0, "{replayed:?}");
    let report = json_of(&replayed.stdout);
    assert_eq!(report["schema"], "qemicore.replay-report/1");
    assert_eq!(report["verdict"], "identical");
    assert_eq!(report["release"]["matches"], "identity");
    assert_eq!(report["release"]["running"]["identity"], identity);
    assert_eq!(report["differences_total"], 0);
    assert!(
        stderr(&replayed).contains("bitwise identical"),
        "{}",
        stderr(&replayed)
    );
    // The same report to a file, and nothing on the standard output then.
    let to_file = qemicore(&root, "replay h2.record.json --output report.json");
    assert_eq!(code(&to_file), 0);
    assert!(to_file.stdout.is_empty());
    assert_eq!(
        std::fs::read(root.join("report.json")).unwrap(),
        replayed.stdout
    );

    // `about` names the same release.
    let about = qemicore(&root, "about");
    let about = String::from_utf8_lossy(&about.stdout).into_owned();
    assert!(
        about.lines().next().unwrap().starts_with("qemicore "),
        "{about}"
    );
    assert!(about.contains(&format!("release: {identity} ")), "{about}");
    assert!(about.contains("platform: "), "{about}");

    // One float, one representable double away.
    let mut tampered = record.clone();
    let energy = tampered["result"]["energy"]["total"].as_f64().unwrap();
    tampered["result"]["energy"]["total"] = json!(f64::from_bits(energy.to_bits() + 1));
    tampered["result"]["formula"] = json!("D2");
    write_json(&root.join("tampered.json"), &tampered);
    let differs = qemicore(&root, "replay tampered.json");
    assert_eq!(code(&differs), 20, "{differs:?}");
    let report = json_of(&differs.stdout);
    assert_eq!(report["verdict"], "different");
    assert_eq!(report["differences_total"], 2);
    assert_eq!(report["differences"][0]["pointer"], "/energy/total");
    assert_eq!(report["differences"][0]["ulps"], 1);
    assert_eq!(report["differences"][0]["replayed"], json!(energy));
    assert_eq!(report["differences"][1]["pointer"], "/formula");
    assert_eq!(report["differences"][1]["recorded"], "D2");
    assert_eq!(report["differences"][1]["replayed"], "H2");
    assert!(report["differences"][1].get("ulps").is_none());
    let said = stderr(&differs);
    assert!(
        said.contains("NUMERIC") && said.contains("/energy/total") && said.contains("1 ulp"),
        "{said}"
    );
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_result_file_needs_its_request_and_a_store_can_supply_the_result() {
    let root = scratch("result");
    let run = qemicore(
        &root,
        "run --request h2.json --output result.json --store runs.qdb",
    );
    assert_eq!(code(&run), 0, "{run:?}");
    let id = read_json(&root.join("result.json"))["run"]["id"]
        .as_str()
        .unwrap()
        .to_owned();

    let refused = qemicore(&root, "replay result.json");
    assert_eq!(code(&refused), 2, "{refused:?}");
    assert!(refused.stdout.is_empty());
    let said = stderr(&refused);
    assert!(
        said.contains("replay.request") && said.contains("no embedded request"),
        "{said}"
    );
    assert!(said.contains(&id), "{said}");

    let replayed = qemicore(&root, "replay result.json --request h2.json");
    assert_eq!(code(&replayed), 0, "{replayed:?}");
    let report = json_of(&replayed.stdout);
    assert_eq!(report["verdict"], "identical");
    assert_eq!(report["release"]["matches"], "version");
    assert_eq!(report["release"]["recorded"], Value::Null);
    assert_eq!(report["request"]["recorded"], id.as_str());
    let excluded: Vec<&str> = report["excluded"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["pointer"].as_str().unwrap())
        .collect();
    assert!(excluded.contains(&"/run/wall_seconds"), "{excluded:?}");

    // A request that is not the one that ran.
    std::fs::write(root.join("other.json"), H2.replace("0.74", "0.80")).unwrap();
    let wrong = qemicore(&root, "replay result.json --request other.json");
    assert_eq!(code(&wrong), 2, "{wrong:?}");
    assert!(
        stderr(&wrong).contains("not the request that produced the result"),
        "{}",
        stderr(&wrong)
    );

    // By run id out of the store, which holds the result and not the request.
    let stored = qemicore(&root, &format!("replay --db runs.qdb --run {id}"));
    assert_eq!(code(&stored), 2, "{stored:?}");
    assert!(
        stderr(&stored).contains("no embedded request"),
        "{}",
        stderr(&stored)
    );
    let stored = qemicore(
        &root,
        &format!("replay --db runs.qdb --run {id} --request h2.json"),
    );
    assert_eq!(code(&stored), 0, "{stored:?}");
    assert_eq!(json_of(&stored.stdout)["verdict"], "identical");
    let absent = qemicore(
        &root,
        "replay --db runs.qdb --run deadbeef --request h2.json",
    );
    assert_eq!(code(&absent), 2, "{absent:?}");
    assert!(
        stderr(&absent).contains("replay.run"),
        "{}",
        stderr(&absent)
    );

    // Neither a record nor a result.
    std::fs::write(root.join("plan.json"), r#"{"schema":"plan/0.1"}"#).unwrap();
    let neither = qemicore(&root, "replay plan.json");
    assert_eq!(code(&neither), 2);
    assert!(
        stderr(&neither).contains("replay.record"),
        "{}",
        stderr(&neither)
    );
    assert_eq!(code(&qemicore(&root, "replay missing.json")), 74);
    assert_eq!(code(&qemicore(&root, "replay")), 2);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn another_release_is_refused_by_name_and_compared_on_request() {
    let root = scratch("across");
    assert_eq!(
        code(&qemicore(&root, "record -r h2.json -o h2.record.json")),
        0
    );
    let record = read_json(&root.join("h2.record.json"));
    let running: Release = serde_json::from_value(record["release"].clone()).unwrap();

    // The same sources under an older toolchain: a release this build is not.
    let lock =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.lock"))
            .unwrap();
    let other = Release::of(
        &running.version,
        &running.numerical_convention,
        "[toolchain]\nchannel = \"1.80.0\"\n",
        &lock,
    )
    .unwrap();
    assert_ne!(other.identity, running.identity);
    let mut foreign = record.clone();
    foreign["release"] = serde_json::to_value(&other).unwrap();
    write_json(&root.join("foreign.json"), &foreign);

    let refused = qemicore(&root, "replay foreign.json");
    assert_eq!(code(&refused), 2, "{refused:?}");
    assert!(refused.stdout.is_empty());
    let said = stderr(&refused);
    assert!(
        said.contains(&format!(
            "replaying under a different release: {} vs {}",
            other.identity, running.identity
        )),
        "{said}"
    );
    assert!(
        said.contains("--across-releases") && said.contains("toolchain"),
        "{said}"
    );

    let across = qemicore(&root, "replay foreign.json --across-releases");
    assert_eq!(code(&across), 0, "{across:?}");
    let report = json_of(&across.stdout);
    assert_eq!(report["verdict"], "identical");
    assert_eq!(report["release"]["matches"], "different");
    assert_eq!(report["release"]["differs_in"], json!(["toolchain"]));
    assert_eq!(
        report["release"]["recorded"]["identity"],
        other.identity.as_str()
    );
    assert!(
        stderr(&across).contains("replaying under a different release"),
        "{}",
        stderr(&across)
    );

    // Editing the identity string alone is a record that contradicts itself.
    let mut edited = record.clone();
    edited["release"]["identity"] = json!("qemicore-0.1.0-ffffffffffffffff");
    write_json(&root.join("edited.json"), &edited);
    for line in ["replay edited.json", "replay edited.json --across-releases"] {
        let refused = qemicore(&root, line);
        assert_eq!(code(&refused), 2, "{refused:?}");
        assert!(stderr(&refused).contains("edited"), "{}", stderr(&refused));
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_capsule_is_refreshed_verified_and_not_overwritten() {
    let root = scratch("capsule");
    std::fs::create_dir(root.join("requests")).unwrap();
    std::fs::rename(root.join("h2.json"), root.join("requests/h2-rhf.json")).unwrap();
    std::fs::write(
        root.join("requests/heh-uhf.toml"),
        "[mol]\ngeom = \"He 0 0 0\\nH 0 0 0.9\"\nmult = 2\n\n[method]\nmethod = \"UHF\"\nbasis = \"STO-3G\"\n",
    )
    .unwrap();

    let refresh = "capsule refresh --requests requests --archive archive";
    let made = qemicore(&root, refresh);
    assert_eq!(code(&made), 0, "{made:?}");
    assert!(
        stderr(&made).contains("recorded 2 entries"),
        "{}",
        stderr(&made)
    );
    let release_dir = std::fs::read_dir(root.join("archive"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let sample = std::fs::read_dir(&release_dir)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let index = read_json(&sample.join("index.json"));
    assert_eq!(index["schema"], "qemicore.capsule-index/1");
    assert_eq!(index["sealed"], false);
    assert_eq!(
        index["release"]["identity"].as_str(),
        release_dir.file_name().unwrap().to_str()
    );
    assert_eq!(index["entries"][0]["name"], "h2-rhf");
    assert_eq!(index["entries"][1]["name"], "heh-uhf");
    assert!(sample.join("h2-rhf.json").is_file() && sample.join("heh-uhf.json").is_file());

    let verified = qemicore(&root, "capsule verify --archive archive --require-release");
    assert_eq!(code(&verified), 0, "{verified:?}");
    let report = json_of(&verified.stdout);
    assert_eq!(report["schema"], "qemicore.capsule-report/1");
    assert_eq!(report["build_sampled"], true);
    assert_eq!(report["outcomes"].as_array().unwrap().len(), 2);
    assert!(
        stderr(&verified).contains("capsule verified: 2 entries"),
        "{}",
        stderr(&verified)
    );

    // A second refresh is refused and changes nothing.
    let before = std::fs::read(sample.join("index.json")).unwrap();
    let again = qemicore(&root, refresh);
    assert_eq!(code(&again), 2, "{again:?}");
    assert!(
        stderr(&again).contains("--replace-unsealed"),
        "{}",
        stderr(&again)
    );
    assert_eq!(std::fs::read(sample.join("index.json")).unwrap(), before);
    assert_eq!(
        code(&qemicore(&root, &format!("{refresh} --replace-unsealed"))),
        0
    );
    assert_eq!(
        std::fs::read(sample.join("index.json")).unwrap(),
        before,
        "byte for byte"
    );
    // Sealed: not on any request.
    assert_eq!(
        code(&qemicore(
            &root,
            &format!("{refresh} --replace-unsealed --seal")
        )),
        0
    );
    let sealed = qemicore(&root, &format!("{refresh} --replace-unsealed"));
    assert_eq!(code(&sealed), 2, "{sealed:?}");
    assert!(stderr(&sealed).contains("is sealed"), "{}", stderr(&sealed));

    an_archived_result_this_build_does_not_reproduce_fails_the_gate(&root, &sample);
    std::fs::remove_dir_all(root).unwrap();
}

/// The record is edited, and the index with it, so that the archive is
/// self-consistent and only the replay can tell.
fn an_archived_result_this_build_does_not_reproduce_fails_the_gate(root: &Path, sample: &Path) {
    let path = sample.join("h2-rhf.json");
    let mut record = read_json(&path);
    let energy = record["result"]["energy"]["scf"].as_f64().unwrap();
    record["result"]["energy"]["scf"] = json!(f64::from_bits(energy.to_bits() + 1));
    let text = format!("{}\n", serde_json::to_string_pretty(&record).unwrap());
    std::fs::write(&path, &text).unwrap();
    let inconsistent = qemicore(root, "capsule verify --archive archive");
    assert_eq!(
        code(&inconsistent),
        2,
        "an archive that disagrees with its index is refused"
    );
    assert!(
        stderr(&inconsistent).contains("h2-rhf.json"),
        "{}",
        stderr(&inconsistent)
    );
    let mut index = read_json(&sample.join("index.json"));
    index["entries"][0]["record_hash"] = json!(blake3_hex(text.as_bytes()));
    index["entries"][0]["result_hash"] =
        json!(blake3_hex(&serde_json::to_vec(&record["result"]).unwrap()));
    write_json(&sample.join("index.json"), &index);
    let failed = qemicore(
        root,
        "capsule verify --archive archive --output verify.json",
    );
    assert_eq!(code(&failed), 20, "{failed:?}");
    let said = stderr(&failed);
    assert!(
        said.contains("FAILED") && said.contains("/energy/scf") && said.contains("h2-rhf"),
        "{said}"
    );
    let report = read_json(&root.join("verify.json"));
    assert_eq!(report["outcomes"][0]["report"]["differences"][0]["ulps"], 1);

    // A directory that holds no sample is not an archive.
    let empty = qemicore(root, "capsule verify --archive requests");
    assert_eq!(code(&empty), 2, "{empty:?}");
}

/// The archive's digest of plain bytes, from the library beside the binary.
fn blake3_hex(bytes: &[u8]) -> String {
    qemicore::workflow::replay::capsule::bytes_hash(bytes)
}

#[test]
fn the_sbom_is_cyclonedx_byte_stable_and_timestamped_only_on_request() {
    let root = scratch("sbom");
    let once = qemicore(&root, "sbom");
    assert_eq!(code(&once), 0, "{once:?}");
    assert_eq!(
        once.stdout,
        qemicore(&root, "sbom").stdout,
        "two runs, the same bytes"
    );
    let document = json_of(&once.stdout);
    assert_eq!(document["bomFormat"], "CycloneDX");
    assert_eq!(document["specVersion"], "1.5");
    assert_eq!(document["metadata"]["component"]["name"], "qemicore-cli");
    assert!(document["metadata"].get("timestamp").is_none());
    let names: Vec<&str> = document["components"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"qemicore-workflow") && names.contains(&"serde_json"));
    assert!(names.contains(&"qemicore-data-basis"));
    assert!(
        !names.contains(&"qemicore-tests"),
        "the binary's scope leaves the test crate out"
    );

    let workspace = json_of(&qemicore(&root, "sbom --scope workspace").stdout);
    let all: Vec<&str> = workspace["components"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    assert!(all.contains(&"qemicore-tests") && all.len() > names.len());

    let stamped = qemicore(
        &root,
        "sbom --timestamp 2031-05-06T07:08:09Z --output sbom.json",
    );
    assert_eq!(code(&stamped), 0, "{stamped:?}");
    assert!(stamped.stdout.is_empty());
    assert_eq!(
        read_json(&root.join("sbom.json"))["metadata"]["timestamp"],
        "2031-05-06T07:08:09Z"
    );
    // The reproducible-builds variable, when the flag is absent.
    let epoch = qemicore_env(&root, "sbom", &[("SOURCE_DATE_EPOCH", "1000000000")]);
    assert_eq!(
        json_of(&epoch.stdout)["metadata"]["timestamp"],
        "2001-09-09T01:46:40Z"
    );
    let bad = qemicore_env(&root, "sbom", &[("SOURCE_DATE_EPOCH", "tomorrow")]);
    assert_eq!(code(&bad), 2, "{bad:?}");
    assert_eq!(code(&qemicore(&root, "sbom --timestamp 2031-05-06")), 2);
    assert_eq!(code(&qemicore(&root, "sbom --scope everything")), 2);

    // The usage names the four commands.
    let help = String::from_utf8_lossy(&qemicore(&root, "help").stdout).into_owned();
    for command in [
        "qemicore record ",
        "qemicore replay ",
        "qemicore capsule refresh ",
        "qemicore capsule verify ",
        "qemicore sbom ",
    ] {
        assert!(help.contains(command), "help lacks {command:?}");
    }
    std::fs::remove_dir_all(root).unwrap();
}
