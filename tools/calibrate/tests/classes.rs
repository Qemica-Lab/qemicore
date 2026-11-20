//! `calibrate --set w4-11-classes`, run as a process on copies of the vendored
//! W4-11 files: what it writes, what it refuses, and that it runs nothing.
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

use qemicore_common::ctx::Ctx;
use qemicore_uq::{
    Calibration,
    calibration::classed::{Class, ClassBundle, ClassRecord, Species},
};

const SET: &str = "data/benchmarks/w4-11.json";
const ATOMIZATION: &str = "data/benchmarks/w4-11-calibration.json";
const HYDROGENATION: &str = "data/benchmarks/w4-11-hydrogenation-calibration.json";
const OUTPUT: &str = "data/benchmarks/w4-11-spin-classes.json";

static NEXT: AtomicU64 = AtomicU64::new(0);

fn checkout() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn vendored(file: &str) -> String {
    std::fs::read_to_string(checkout().join(file)).unwrap()
}

/// A directory the tool takes for a workspace root, holding copies of the
/// three files it reads and nothing else of the checkout.
struct Fixture {
    root: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "qemicore-classes-cli-{}-{stamp}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(root.join("data/basis")).unwrap();
        std::fs::create_dir_all(root.join("data/benchmarks")).unwrap();
        std::fs::write(root.join("Cargo.toml"), "").unwrap();
        for file in [SET, ATOMIZATION, HYDROGENATION] {
            std::fs::write(root.join(file), vendored(file)).unwrap();
        }
        Self { root }
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_calibrate"))
            .args(args)
            .current_dir(&self.root)
            .env_clear()
            .output()
            .unwrap()
    }

    fn read(&self, file: &str) -> String {
        std::fs::read_to_string(self.root.join(file)).unwrap()
    }

    fn write(&self, file: &str, text: &str) {
        std::fs::write(self.root.join(file), text).unwrap();
    }

    /// Rewrite one of the fixture's JSON files through `change`.
    fn edit(&self, file: &str, change: impl FnOnce(&mut serde_json::Value)) {
        let mut document: serde_json::Value = serde_json::from_str(&self.read(file)).unwrap();
        change(&mut document);
        self.write(file, &serde_json::to_string_pretty(&document).unwrap());
    }

    fn written(&self) -> bool {
        self.root.join(OUTPUT).exists()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// Multiplicity and formula of every species, read from the set here.
fn species() -> BTreeMap<String, Species> {
    use std::fmt::Write;
    let set: serde_json::Value = serde_json::from_str(&vendored(SET)).unwrap();
    set["species"]
        .as_array()
        .unwrap()
        .iter()
        .map(|species| {
            let mut counts = BTreeMap::new();
            for line in species["xyz"].as_str().unwrap().lines().skip(2) {
                if let Some(element) = line.split_whitespace().next() {
                    *counts
                        .entry(element.to_ascii_uppercase())
                        .or_insert(0_usize) += 1;
                }
            }
            let formula = counts
                .into_iter()
                .fold(String::new(), |mut label, (element, count)| {
                    write!(label, "{element}{count}").unwrap();
                    label
                });
            (
                species["name"].as_str().unwrap().to_owned(),
                Species {
                    multiplicity: u32::try_from(species["multiplicity"].as_u64().unwrap()).unwrap(),
                    formula,
                },
            )
        })
        .collect()
}

/// Whether the W4-11 set is absent. It is fetched, not redistributed with the
/// repository (`tools/calibrate/fetch-w4-11.py`), so a test that needs it
/// returns early, with a note, where it is missing.
fn w4_11_absent() -> bool {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/benchmarks/w4-11.json"
    );
    let absent = !std::path::Path::new(path).is_file();
    if absent {
        eprintln!("skipped: {path} is absent; python3 tools/calibrate/fetch-w4-11.py fetches it");
    }
    absent
}

#[test]
fn the_tool_writes_the_vendored_bundle_from_the_vendored_files_and_runs_nothing() {
    if w4_11_absent() {
        return;
    }
    let fixture = Fixture::new();
    let output = fixture.run(&["--set", "w4-11-classes"]);
    assert!(output.status.success(), "{}", stderr(&output));
    let log = stderr(&output);
    assert!(log.contains("no species was run"), "{log}");
    assert!(log.contains("coverage_verified=false"), "{log}");
    // Byte for byte the file in the checkout, from copies of its inputs.
    let written = fixture.read(OUTPUT);
    assert_eq!(written, vendored(OUTPUT));
    // The inputs are read and never rewritten, and nothing else appears: no
    // cache of totals, which is what a run would leave.
    for file in [SET, ATOMIZATION, HYDROGENATION] {
        assert_eq!(fixture.read(file), vendored(file), "{file}");
    }
    assert!(!fixture.root.join("target").exists());
    let mut files: Vec<_> = std::fs::read_dir(fixture.root.join("data/benchmarks"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    files.sort();
    assert_eq!(
        files,
        [
            "w4-11-calibration.json",
            "w4-11-hydrogenation-calibration.json",
            "w4-11-spin-classes.json",
            "w4-11.json"
        ]
    );
    let check = fixture.run(&["--set", "w4-11-classes", "--check"]);
    assert!(check.status.success(), "{}", stderr(&check));
    assert!(stderr(&check).contains("is current"));

    // No residual is copied into the bundle, and every label is the set's
    // multiplicity for the species the observation names.
    assert!(!written.contains("\"residuals\""));
    let species = species();
    let document: serde_json::Value = serde_json::from_str(&written).unwrap();
    assert_eq!(document["coverage_verified"], false);
    assert_eq!(
        document["provenance"]["population_blake3"],
        blake3::hash(vendored(SET).as_bytes()).to_hex().to_string()
    );
    let mut labelled = 0;
    for (quantity, file) in [
        ("hydrogenation energy", HYDROGENATION),
        ("total atomization energy", ATOMIZATION),
    ] {
        let record = &document["quantities"][quantity];
        assert_eq!(record["source_file"], file);
        let source = Calibration::from_json(&vendored(file)).unwrap();
        let members = record["members"].as_array().unwrap();
        assert_eq!(members.len(), source.reactions.len());
        for (member, name) in members.iter().zip(&source.reactions) {
            assert_eq!(member["observation"], name.as_str());
            // The substrate, read from the name: "W4-11 #40 acetaldehyde c o
            // h" or "W4-11 hydrogenation: acetaldehyde + 3 h2 -> ...".
            let substrate = match name.split_once(": ") {
                Some((_, reaction)) => reaction.split(" + ").next().unwrap(),
                None => name.split_whitespace().nth(2).unwrap(),
            };
            assert_eq!(member["substrate"], substrate, "{name}");
            let declared = &species[substrate];
            assert_eq!(member["multiplicity"], declared.multiplicity, "{name}");
            assert_eq!(member["formula"], declared.formula.as_str(), "{name}");
            let class = if declared.multiplicity == 1 {
                "closed_shell"
            } else {
                "open_shell"
            };
            assert_eq!(member["class"], class, "{name}");
            labelled += 1;
        }
    }
    assert_eq!(labelled, 126 + 140);

    // The library replays what the tool wrote, from the same two files, and
    // holds it to the set.
    let ctx = Ctx::new();
    let atomization = Calibration::from_json(&vendored(ATOMIZATION)).unwrap();
    let hydrogenation = Calibration::from_json(&vendored(HYDROGENATION)).unwrap();
    let bundle = ClassBundle::from_json(
        &ctx,
        &written,
        &[(ATOMIZATION, &atomization), (HYDROGENATION, &hydrogenation)],
    )
    .unwrap();
    bundle.hold_to_population(&species).unwrap();
    for record in bundle.quantities().values() {
        for class in Class::ALL {
            assert!(
                matches!(record.classes[&class], ClassRecord::Supported { .. }),
                "{} is supported at 0.9 on W4-11",
                class.label()
            );
        }
    }
}

#[test]
fn a_changed_input_is_a_different_bundle_or_a_refusal() {
    if w4_11_absent() {
        return;
    }
    // One residual moved in the last place: the check fails.
    let fixture = Fixture::new();
    fixture.write(OUTPUT, &vendored(OUTPUT));
    assert!(
        fixture
            .run(&["--set", "w4-11-classes", "--check"])
            .status
            .success()
    );
    fixture.edit(HYDROGENATION, |document| {
        let residuals = &mut document["models"]["MP2/cc-pV[DT]Z"]["residuals"];
        let value = residuals[0].as_f64().unwrap();
        residuals[0] = f64::from_bits(value.to_bits() + 1).into();
    });
    let moved = fixture.run(&["--set", "w4-11-classes", "--check"]);
    assert!(!moved.status.success());
    assert!(
        stderr(&moved).contains("not what this build derives"),
        "{}",
        stderr(&moved)
    );
    assert_eq!(
        fixture.read(OUTPUT),
        vendored(OUTPUT),
        "a check writes nothing"
    );

    // A multiplicity changed in the set: triplet oxygen declared a singlet
    // moves it to the other class, and the vendored bundle is no longer the
    // set's.
    let fixture = Fixture::new();
    fixture.write(OUTPUT, &vendored(OUTPUT));
    fixture.edit(SET, |document| {
        let species = document["species"].as_array_mut().unwrap();
        let o2 = species
            .iter_mut()
            .find(|species| species["name"] == "o2")
            .unwrap();
        assert_eq!(o2["multiplicity"], 3);
        o2["multiplicity"] = 1.into();
    });
    let relabelled = fixture.run(&["--set", "w4-11-classes", "--check"]);
    assert!(!relabelled.status.success());
    assert!(stderr(&relabelled).contains("not what this build derives"));

    // A flipped label in the vendored bundle itself.
    let fixture = Fixture::new();
    fixture.write(OUTPUT, &vendored(OUTPUT));
    fixture.edit(OUTPUT, |document| {
        let member = &mut document["quantities"]["hydrogenation energy"]["members"][0];
        assert_eq!(member["class"], "closed_shell");
        member["class"] = "open_shell".into();
    });
    assert!(
        !fixture
            .run(&["--set", "w4-11-classes", "--check"])
            .status
            .success()
    );

    // A calibration whose observations are not the set's: refused before
    // anything is labelled or written.
    let fixture = Fixture::new();
    fixture.edit(ATOMIZATION, |document| {
        document["reactions"][5] = "W4-11 #6 something else".into();
    });
    let foreign = fixture.run(&["--set", "w4-11-classes"]);
    assert!(!foreign.status.success());
    assert!(
        stderr(&foreign).contains("name for name"),
        "{}",
        stderr(&foreign)
    );
    assert!(!fixture.written());

    // A calibration measured by another engine version.
    let fixture = Fixture::new();
    fixture.edit(HYDROGENATION, |document| {
        document["engine"] = "0.0.0-other".into();
    });
    let stale = fixture.run(&["--set", "w4-11-classes"]);
    assert!(!stale.status.success());
    assert!(stderr(&stale).contains("re-run"), "{}", stderr(&stale));
    assert!(!fixture.written());

    // A missing input.
    let fixture = Fixture::new();
    std::fs::remove_file(fixture.root.join(SET)).unwrap();
    assert!(!fixture.run(&["--set", "w4-11-classes"]).status.success());
    assert!(!fixture.written());
}

#[test]
fn options_that_do_not_apply_are_refused_before_anything_is_written() {
    if w4_11_absent() {
        return;
    }
    let fixture = Fixture::new();
    for (args, message) in [
        (
            &["--set", "w4-11-classes", "--dry-run"][..],
            "--dry-run currently supports only the default ladder",
        ),
        (
            &["--set", "w4-11-classes", "--limit", "3"],
            "--limit applies only to",
        ),
        (&["--set", "w4-11", "--check"], "--check applies only to"),
        (&["--check"], "--check applies only to"),
        (&["--set", "fci", "--check"], "--check applies only to"),
        (
            &["--set", "w4-11-classes", "--check", "--check"],
            "duplicate option",
        ),
        (&["--set", "w4-11-class"], "unknown set"),
        (
            &["--set", "w4-11-classes", "--coverage", "1.0"],
            "coverage must be finite and strictly between 0 and 1",
        ),
    ] {
        let output = fixture.run(args);
        assert!(!output.status.success(), "{args:?}");
        assert!(
            stderr(&output).contains(message),
            "{args:?}: {}",
            stderr(&output)
        );
        assert!(!fixture.written(), "{args:?}");
        assert!(!fixture.root.join("target").exists(), "{args:?}");
    }
    // Another coverage is another bundle: written when asked for, and not
    // what the vendored one records.
    let output = fixture.run(&["--set", "w4-11-classes", "--coverage", "0.8"]);
    assert!(output.status.success(), "{}", stderr(&output));
    assert_ne!(fixture.read(OUTPUT), vendored(OUTPUT));
    let document: serde_json::Value = serde_json::from_str(&fixture.read(OUTPUT)).unwrap();
    assert_eq!(document["coverage"], 0.8);
    assert_eq!(document["coverage_verified"], false);
}
