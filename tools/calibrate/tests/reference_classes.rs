//! `calibrate --set w4-11-reference-classes --check`, run as a process on
//! copies of the vendored W4-11 files: what it accepts, what it refuses, that
//! it runs nothing and writes nothing, and that the vendored bundle is what
//! independent arithmetic on the vendored residuals gives.
//!
//! The command without `--check` runs every species of the set and is not
//! run here as a whole. What is run: its refusal, before any species, when a
//! calibration it will need is missing; and `--limit 2` on a copy of the set
//! with two small species moved to the front, at one, two and eight workers,
//! whose cached totals and diagnostics must be each other's and the vendored
//! bundle's bit for bit. Its labelling of one cheap reaction and its drift
//! guard are tested inside the tool.
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

use qemicore_common::ctx::Ctx;
use qemicore_uq::{
    Calibration,
    calibration::classed::{Class as SpinClass, ClassBundle, ClassRecord},
    reference_class::{
        Class, Diagnostics, Gap, Population, ReferenceBundle, Spin, Stability, Thresholds,
    },
};

const SET: &str = "data/benchmarks/w4-11.json";
const ATOMIZATION: &str = "data/benchmarks/w4-11-calibration.json";
const HYDROGENATION: &str = "data/benchmarks/w4-11-hydrogenation-calibration.json";
const SPIN_CLASSES: &str = "data/benchmarks/w4-11-spin-classes.json";
const OUTPUT: &str = "data/benchmarks/w4-11-reference-classes.json";
const CHECK: [&str; 3] = ["--set", "w4-11-reference-classes", "--check"];
const RUN: [&str; 2] = ["--set", "w4-11-reference-classes"];
/// Where a run keeps what its species gave, under the root it is run in.
const CACHE: &str = "target/w4-11-reference-diagnostics.json";

static NEXT: AtomicU64 = AtomicU64::new(0);

fn checkout() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn vendored(file: &str) -> String {
    std::fs::read_to_string(checkout().join(file)).unwrap()
}

/// A directory the tool takes for a workspace root, holding copies of the
/// four files the check reads and nothing else of the checkout.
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
            "qemicore-reference-classes-cli-{}-{stamp}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(root.join("data/basis")).unwrap();
        std::fs::create_dir_all(root.join("data/benchmarks")).unwrap();
        std::fs::write(root.join("Cargo.toml"), "").unwrap();
        for file in [SET, ATOMIZATION, HYDROGENATION, OUTPUT] {
            std::fs::write(root.join(file), vendored(file)).unwrap();
        }
        Self { root }
    }

    fn run_with(&self, args: &[&str], workers: Option<usize>) -> Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_calibrate"));
        command.args(args).current_dir(&self.root).env_clear();
        if let Some(workers) = workers {
            command.env("RAYON_NUM_THREADS", workers.to_string());
        }
        command.output().unwrap()
    }

    fn run(&self, args: &[&str]) -> Output {
        self.run_with(args, None)
    }

    /// As [`Fixture::run_with`], for a command that runs species: an
    /// unoptimised engine needs more than the default stack on its worker
    /// threads, which is the one variable let through besides the count.
    fn run_species(&self, args: &[&str], workers: usize) -> Output {
        Command::new(env!("CARGO_BIN_EXE_calibrate"))
            .args(args)
            .current_dir(&self.root)
            .env_clear()
            .env("RAYON_NUM_THREADS", workers.to_string())
            .env("RUST_MIN_STACK", "67108864")
            .output()
            .unwrap()
    }

    fn read(&self, file: &str) -> String {
        std::fs::read_to_string(self.root.join(file)).unwrap()
    }

    /// Rewrite one of the fixture's JSON files through `change`.
    fn edit(&self, file: &str, change: impl FnOnce(&mut serde_json::Value)) {
        let mut document: serde_json::Value = serde_json::from_str(&self.read(file)).unwrap();
        change(&mut document);
        std::fs::write(
            self.root.join(file),
            serde_json::to_string_pretty(&document).unwrap(),
        )
        .unwrap();
    }

    fn files(&self) -> Vec<String> {
        let mut files: Vec<_> = std::fs::read_dir(self.root.join("data/benchmarks"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        files.sort();
        files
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

/// The formula of every species, counted from the set's geometry here.
fn formulas() -> BTreeMap<String, String> {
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
            (species["name"].as_str().unwrap().to_owned(), formula)
        })
        .collect()
}

/// The engine's thresholds, as the literals its warnings use.
const ENGINE: Thresholds = Thresholds {
    stability: 1e-6,
    spin_excess: 0.1,
    small_gap: 0.1,
};

/// The class of one species from its recorded diagnostics, by the three
/// warning predicates written out here.
fn class_of(diagnostics: &Diagnostics) -> Class {
    let unstable = matches!(
        diagnostics.stability,
        Stability::Analysed { lowest_eigenvalue: Some(lowest), .. } if lowest < -1e-6
    );
    let contaminated = matches!(
        diagnostics.spin,
        Spin::Measured { s_squared, exact } if s_squared - exact > 0.1
    );
    let small = matches!(
        diagnostics.mp2,
        Gap::Smallest { denominator } if denominator < 0.1
    );
    if unstable || contaminated || small {
        Class::Flagged
    } else if matches!(
        diagnostics.stability,
        Stability::Analysed {
            converged: true,
            ..
        }
    ) {
        Class::Clean
    } else {
        Class::Undiagnosed
    }
}

/// What a population's model must be, by arithmetic done here: distinct
/// formulas sorted bytewise and dealt training, calibration, calibration,
/// calibration, validation; the training median; one largest absolute
/// deviation per calibration formula; and, for the binary 0.9, which lies
/// just above 9/10, the score of rank floor(9 (G + 1) / 10) + 1. `None` when
/// that rank does not exist or a part is empty.
struct Expected {
    parts: [Vec<String>; 3],
    median: f64,
    half_width: f64,
    groups: usize,
    covered: usize,
}

fn expected(rows: &[(String, String, f64)]) -> Option<Expected> {
    let mut formulas: Vec<&[u8]> = rows.iter().map(|row| row.1.as_bytes()).collect();
    formulas.sort_unstable();
    formulas.dedup();
    let part = |formula: &str| {
        let position = formulas
            .iter()
            .position(|known| *known == formula.as_bytes())
            .unwrap();
        match position % 5 {
            0 => 0,
            4 => 2,
            _ => 1,
        }
    };
    let named = |wanted: usize| -> Vec<String> {
        rows.iter()
            .filter(|row| part(&row.1) == wanted)
            .map(|row| row.0.clone())
            .collect()
    };
    let parts = [named(0), named(1), named(2)];
    if parts.iter().any(Vec::is_empty) || rows.len() < 9 {
        return None;
    }
    let mut sorted: Vec<f64> = rows
        .iter()
        .filter(|row| part(&row.1) == 0)
        .map(|row| row.2)
        .collect();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    let median = if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        sorted[middle - 1].midpoint(sorted[middle])
    };
    let mut largest: BTreeMap<&str, f64> = BTreeMap::new();
    for row in rows.iter().filter(|row| part(&row.1) == 1) {
        let entry = largest.entry(row.1.as_str()).or_insert(0.0);
        *entry = entry.max((row.2 - median).abs());
    }
    let mut scores: Vec<f64> = largest.values().copied().collect();
    scores.sort_by(f64::total_cmp);
    let rank = 9 * (scores.len() + 1) / 10 + 1;
    if rank > scores.len() {
        return None;
    }
    let half_width = scores[rank - 1];
    let covered = rows
        .iter()
        .filter(|row| part(&row.1) == 2 && (row.2 - median).abs() <= half_width)
        .count();
    Some(Expected {
        parts,
        median,
        half_width,
        groups: scores.len(),
        covered,
    })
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

/// **The vendored bundle is what the vendored residuals and its own recorded
/// diagnostics give**, by arithmetic done here: every label from the three
/// warning predicates, every population from those labels, every partition by
/// sort and modulo, every bias and half-width from the residuals in the two
/// calibration files. Clean and not-clean together are each vendored
/// observation exactly once, bit for bit, and the pooled population is all of
/// them.
#[test]
#[allow(clippy::too_many_lines)] // One pass over the file: labels, populations, partitions, fits.
fn the_vendored_bundle_is_independent_arithmetic_on_the_vendored_residuals() {
    if w4_11_absent() {
        return;
    }
    let ctx = Ctx::new();
    let atomization = Calibration::from_json(&vendored(ATOMIZATION)).unwrap();
    let hydrogenation = Calibration::from_json(&vendored(HYDROGENATION)).unwrap();
    let text = vendored(OUTPUT);
    let bundle = ReferenceBundle::from_json(
        &ctx,
        &text,
        &[(ATOMIZATION, &atomization), (HYDROGENATION, &hydrogenation)],
    )
    .unwrap();
    assert_eq!(bundle.to_json().unwrap() + "\n", text);
    bundle.hold_to_thresholds(&ENGINE).unwrap();
    let formulas = formulas();
    bundle.hold_to_population(&formulas).unwrap();
    assert_eq!(bundle.coverage().to_bits(), 0.9_f64.to_bits());
    assert_eq!(
        bundle.provenance().population_blake3,
        blake3::hash(vendored(SET).as_bytes()).to_hex().to_string()
    );
    assert!(!text.contains("\"residuals\""));
    let document: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(document["coverage_verified"], false);
    assert_eq!(document["schema"], "reference-class-calibration/1");
    assert_eq!(document["rule"], "native-reference-flags/1");
    // The note says what the choice of rule rests on.
    let note = &bundle.provenance().note;
    assert!(note.contains("chosen after the pooled W4-11 residuals had been inspected"));
    assert!(note.contains("not independent of it"));

    // Every species of the set has a record, labelled as the predicates say;
    // stability was analysed, so the classes are not all undiagnosed.
    let species = &bundle.rule().species;
    assert_eq!(species.len(), 152);
    assert_eq!(
        species.keys().collect::<Vec<_>>(),
        formulas.keys().collect::<Vec<_>>()
    );
    let mut counts = BTreeMap::new();
    for (name, record) in species {
        assert_eq!(record.class, class_of(&record.diagnostics), "{name}");
        assert_eq!(record.reasons.is_empty(), record.class == Class::Clean);
        // Every species has a pair of electrons to correlate and records a
        // denominator, but for the hydrogen atom, which has one electron.
        if name == "h" {
            assert!(matches!(record.diagnostics.mp2, Gap::NoPairs), "{name}");
        } else {
            assert!(
                matches!(record.diagnostics.mp2, Gap::Smallest { .. }),
                "{name}"
            );
        }
        *counts.entry(record.class).or_insert(0_usize) += 1;
    }
    assert!(counts[&Class::Clean] > 0 && counts[&Class::Flagged] > 0);

    for (source, file) in [(&hydrogenation, HYDROGENATION), (&atomization, ATOMIZATION)] {
        let legacy = source.models.values().next().unwrap();
        let record = &bundle.quantities()[legacy.quantity.as_str()];
        assert_eq!(record.source_file, file);
        assert_eq!(record.members.len(), source.reactions.len());
        // Each member's substrate, read here from the observation's name:
        // "W4-11 #40 acetaldehyde c o h" or
        // "W4-11 hydrogenation: acetaldehyde + 3 h2 -> 2 ch4 + 1 h2o".
        let mut rows: BTreeMap<Population, Vec<(String, String, f64)>> = BTreeMap::new();
        for ((member, name), residual) in record
            .members
            .iter()
            .zip(&source.reactions)
            .zip(&legacy.residuals)
        {
            let substrate = match name.split_once(": ") {
                Some((_, reaction)) => reaction.split(" + ").next().unwrap(),
                None => name.split_whitespace().nth(2).unwrap(),
            };
            assert_eq!(member.observation, *name);
            assert_eq!(member.substrate, substrate, "{name}");
            assert_eq!(member.formula, formulas[substrate], "{name}");
            let class = class_of(&species[substrate].diagnostics);
            assert_eq!(member.class, class, "{name}");
            let own = if class == Class::Clean {
                Population::Clean
            } else {
                Population::NotClean
            };
            for population in [own, Population::Pooled] {
                rows.entry(population).or_default().push((
                    name.clone(),
                    member.formula.clone(),
                    *residual,
                ));
            }
        }
        // Clean and not-clean are a partition of the source.
        assert_eq!(
            rows[&Population::Clean].len() + rows[&Population::NotClean].len(),
            source.reactions.len()
        );
        let mut union = BTreeSet::new();
        for population in [Population::Clean, Population::NotClean] {
            for row in &rows[&population] {
                assert!(union.insert(row.0.clone()), "{} is in two classes", row.0);
            }
        }
        assert_eq!(union, source.reactions.iter().cloned().collect());

        for population in Population::ALL {
            let own = &rows[&population];
            let expected = expected(own);
            match (&record.classes[&population], expected) {
                (
                    ClassRecord::Supported {
                        members,
                        plan,
                        models,
                        ..
                    },
                    Some(expected),
                ) => {
                    assert_eq!(*members, own.len());
                    assert_eq!(
                        [&plan.training, &plan.calibration, &plan.validation],
                        [&expected.parts[0], &expected.parts[1], &expected.parts[2]],
                        "{} {}",
                        legacy.quantity,
                        population.label()
                    );
                    // Its artifact holds exactly its own observations, each
                    // residual the vendored one bit for bit.
                    let artifact = bundle.artifact(&legacy.quantity, population).unwrap();
                    let held = artifact.source();
                    let held_model = held.models.values().next().unwrap();
                    assert_eq!(held.reactions.len(), own.len());
                    for ((name, value), row) in
                        held.reactions.iter().zip(&held_model.residuals).zip(own)
                    {
                        assert_eq!(*name, row.0);
                        assert_eq!(value.to_bits(), row.2.to_bits(), "{name}");
                    }
                    let model = models.values().next().unwrap();
                    assert_eq!(model.median.to_bits(), expected.median.to_bits());
                    assert_eq!(model.half_width.to_bits(), expected.half_width.to_bits());
                    assert_eq!(model.covered_count, expected.covered);
                    let adopted = bundle.adopt(&legacy.quantity, population).unwrap();
                    assert_eq!(adopted.used, population);
                    assert_eq!(adopted.evidence.calibration_groups, expected.groups);
                    assert_eq!(adopted.evidence.covered, expected.covered);
                    assert_eq!(adopted.evidence.validation, expected.parts[2].len());
                }
                (ClassRecord::Unsupported { members, .. }, None) => {
                    assert_eq!(*members, own.len());
                    assert!(bundle.artifact(&legacy.quantity, population).is_none());
                }
                (recorded, expected) => panic!(
                    "{} {}: recorded {recorded:?}, independent arithmetic {}",
                    legacy.quantity,
                    population.label(),
                    if expected.is_some() {
                        "supports it"
                    } else {
                        "does not"
                    }
                ),
            }
        }
        // The pooled population is the whole source, and the vendored
        // same-sample summary is untouched.
        assert_eq!(rows[&Population::Pooled].len(), source.reactions.len());
        let refit = qemicore_uq::interval(&legacy.residuals, legacy.coverage).unwrap();
        assert_eq!(refit.median.to_bits(), legacy.median.to_bits());
        assert_eq!(refit.half_width.to_bits(), legacy.half_width.to_bits());
    }

    // The pooled population does not depend on the rule, so the spin-class
    // bundle, written by other code from the same residuals, has the same
    // pooled partition and the same pooled numbers bit for bit, under another
    // model identity.
    let spin = ClassBundle::from_json(
        &ctx,
        &vendored(SPIN_CLASSES),
        &[(ATOMIZATION, &atomization), (HYDROGENATION, &hydrogenation)],
    )
    .unwrap();
    for quantity in ["hydrogenation energy", "total atomization energy"] {
        let ours = bundle.artifact(quantity, Population::Pooled).unwrap();
        let theirs = spin.artifact(quantity, SpinClass::Pooled).unwrap();
        assert_eq!(ours.plan().training, theirs.plan().training);
        assert_eq!(ours.plan().calibration, theirs.plan().calibration);
        assert_eq!(ours.plan().validation, theirs.plan().validation);
        let (ours_model, theirs_model) = (
            ours.models().values().next().unwrap(),
            theirs.models().values().next().unwrap(),
        );
        assert_eq!(ours_model.median.to_bits(), theirs_model.median.to_bits());
        assert_eq!(
            ours_model.half_width.to_bits(),
            theirs_model.half_width.to_bits()
        );
        assert_eq!(ours_model.covered_count, theirs_model.covered_count);
        assert_ne!(ours.source_plan_hash(), theirs.source_plan_hash());
        assert_ne!(ours.plan().system_class, theirs.plan().system_class);
    }
    drop((bundle, spin));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn the_check_accepts_the_vendored_files_runs_nothing_and_writes_nothing() {
    if w4_11_absent() {
        return;
    }
    let fixture = Fixture::new();
    let before = fixture.files();
    let mut logs = Vec::new();
    for workers in [None, Some(1), Some(2), Some(8)] {
        let output = fixture.run_with(&CHECK, workers);
        assert!(output.status.success(), "{workers:?}: {}", stderr(&output));
        let log = stderr(&output);
        assert!(log.contains("is current; no species was run"), "{log}");
        assert!(log.contains("coverage_verified=false"), "{log}");
        assert!(log.contains("native-reference-flags/1"), "{log}");
        logs.push(log);
    }
    // The same report, to the byte, whatever the worker count.
    assert!(logs.iter().all(|log| *log == logs[0]));
    // Nothing is rewritten and nothing appears: no cache of totals, which is
    // what a run would leave.
    for file in [SET, ATOMIZATION, HYDROGENATION, OUTPUT] {
        assert_eq!(fixture.read(file), vendored(file), "{file}");
    }
    assert_eq!(fixture.files(), before);
    assert!(!fixture.root.join("target").exists());
    // The spin-class bundle is not this command's and is not required by it.
    assert!(!fixture.root.join(SPIN_CLASSES).exists());
}

#[test]
fn a_changed_input_or_bundle_fails_the_check() {
    if w4_11_absent() {
        return;
    }
    let refused = |fixture: &Fixture, why: &str| -> String {
        let output = fixture.run(&CHECK);
        assert!(!output.status.success(), "{why}");
        stderr(&output)
    };
    // One residual moved in the last place.
    let fixture = Fixture::new();
    fixture.edit(HYDROGENATION, |document| {
        let residuals = &mut document["models"]["MP2/cc-pV[DT]Z"]["residuals"];
        let value = residuals[0].as_f64().unwrap();
        residuals[0] = f64::from_bits(value.to_bits() + 1).into();
    });
    let log = refused(&fixture, "residual");
    assert!(
        log.contains("are not the ones this bundle was built from"),
        "{log}"
    );
    assert_eq!(
        fixture.read(OUTPUT),
        vendored(OUTPUT),
        "a check writes nothing"
    );

    // A diagnostic flipped so that a clean species would be flagged, and one
    // changed without changing a class.
    let fixture = Fixture::new();
    fixture.edit(OUTPUT, |document| {
        let water = &mut document["evidence"]["species"]["h2o"];
        assert_eq!(water["class"], "clean");
        water["diagnostics"]["mp2"]["denominator"] = 0.05.into();
    });
    let log = refused(&fixture, "flipped diagnostic");
    assert!(log.contains("\"h2o\" is recorded as clean"), "{log}");
    let fixture = Fixture::new();
    fixture.edit(OUTPUT, |document| {
        let water = &mut document["evidence"]["species"]["h2o"];
        water["diagnostics"]["mp2"]["denominator"] = 0.75.into();
    });
    let log = refused(&fixture, "changed diagnostic");
    assert!(log.contains("disagrees with native replay"), "{log}");

    // A recorded total moved by a micro-Hartree.
    let fixture = Fixture::new();
    fixture.edit(OUTPUT, |document| {
        let water = &mut document["evidence"]["species"]["h2o"];
        let total = water["energy_hartree"].as_f64().unwrap();
        water["energy_hartree"] = (total + 1e-6).into();
    });
    refused(&fixture, "total");

    // A threshold changed, a member's label flipped, a class removed.
    let fixture = Fixture::new();
    fixture.edit(OUTPUT, |document| {
        document["evidence"]["thresholds"]["spin_excess"] = 0.11.into();
    });
    refused(&fixture, "threshold");
    let fixture = Fixture::new();
    fixture.edit(OUTPUT, |document| {
        let member = &mut document["quantities"]["hydrogenation energy"]["members"][0];
        let flipped = if member["class"] == "clean" {
            "flagged"
        } else {
            "clean"
        };
        member["class"] = flipped.into();
    });
    let log = refused(&fixture, "label");
    assert!(
        log.contains("the label is not native-reference-flags/1's"),
        "{log}"
    );
    let fixture = Fixture::new();
    fixture.edit(OUTPUT, |document| {
        document["quantities"]["total atomization energy"]["classes"]
            .as_object_mut()
            .unwrap()
            .remove("pooled");
    });
    let log = refused(&fixture, "missing class");
    assert!(log.contains("pooled class is missing"), "{log}");

    // A geometry whose composition changed: the recorded formula is no
    // longer the set's.
    let fixture = Fixture::new();
    fixture.edit(SET, |document| {
        let species = document["species"].as_array_mut().unwrap();
        let water = species
            .iter_mut()
            .find(|species| species["name"] == "h2o")
            .unwrap();
        let xyz = water["xyz"].as_str().unwrap().replacen('O', "S", 1);
        water["xyz"] = xyz.into();
    });
    refused(&fixture, "formula");

    // A calibration measured by another engine version, and a missing bundle.
    let fixture = Fixture::new();
    fixture.edit(ATOMIZATION, |document| {
        document["engine"] = "0.0.0-other".into();
    });
    let log = refused(&fixture, "engine");
    assert!(log.contains("re-run"), "{log}");
    let fixture = Fixture::new();
    std::fs::remove_file(fixture.root.join(OUTPUT)).unwrap();
    refused(&fixture, "missing bundle");
    assert!(!fixture.root.join(OUTPUT).exists());
    assert!(!fixture.root.join("target").exists());
}

#[test]
fn options_that_do_not_apply_are_refused_before_anything_runs() {
    if w4_11_absent() {
        return;
    }
    let fixture = Fixture::new();
    let before = fixture.files();
    for (args, message) in [
        (
            &["--set", "w4-11-reference-classes", "--dry-run"][..],
            "--dry-run currently supports only the default ladder",
        ),
        (
            &[
                "--set",
                "w4-11-reference-classes",
                "--check",
                "--limit",
                "2",
            ],
            "--check runs no species",
        ),
        (
            &["--set", "w4-11-reference-classes", "--limit", "0"],
            "limit must be a positive integer",
        ),
        (
            &["--set", "w4-11-reference-classes", "--check", "--check"],
            "duplicate option",
        ),
        (&["--set", "w4-11-reference-class"], "unknown set"),
        (
            &["--set", "w4-11-reference-classes", "--coverage", "1.0"],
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
        assert_eq!(fixture.files(), before, "{args:?}");
        assert!(!fixture.root.join("target").exists(), "{args:?}");
    }
    // Another coverage is another bundle: the vendored one is not it.
    let other = fixture.run(&[
        "--set",
        "w4-11-reference-classes",
        "--check",
        "--coverage",
        "0.8",
    ]);
    assert!(!other.status.success());
    assert_eq!(fixture.read(OUTPUT), vendored(OUTPUT));
}

/// **A full run is refused before its first species when a calibration it
/// will need is missing**, and leaves no cache behind: the run takes minutes,
/// and the refusal used to come after it.
///
/// The fixture's set is cut down to H2, H and their one reaction, so that a
/// build which ran species first would finish them in seconds and fail here
/// on the cache it left, instead of running all of W4-11 inside a test.
#[test]
fn a_full_run_without_a_calibration_is_refused_before_any_species() {
    if w4_11_absent() {
        return;
    }
    for missing in [ATOMIZATION, HYDROGENATION] {
        let fixture = Fixture::new();
        fixture.edit(SET, |document| {
            document["species"]
                .as_array_mut()
                .unwrap()
                .retain(|species| species["name"] == "h2" || species["name"] == "h");
            let reactions = document["reactions"].as_array_mut().unwrap();
            reactions.truncate(1);
            assert_eq!(reactions[0]["systems"], serde_json::json!(["h2", "h"]));
        });
        std::fs::remove_file(fixture.root.join(missing)).unwrap();
        let before = fixture.files();
        let output = fixture.run(&RUN);
        let log = stderr(&output);
        assert!(!output.status.success(), "{missing}: {log}");
        assert!(log.contains(missing), "{log}");
        assert!(!fixture.root.join("target").exists(), "{missing}: {log}");
        assert_eq!(fixture.files(), before, "{missing}");
        assert_eq!(fixture.read(OUTPUT), vendored(OUTPUT), "{missing}");
    }
}

/// **A species run again gives its vendored record, at any worker count.**
/// The hydrogen atom and the hydroxyl radical are moved to the front of a
/// copy of the set and `--limit 2` runs them, by the measuring request, in a
/// fresh root at one, two and eight workers. The three caches must be the same
/// bytes, and each total and diagnostic in them the vendored bundle's record
/// of that species bit for bit.
///
/// The vendored records were written by another build (optimised, six
/// workers) and reach the bundle through a cache keyed by engine version and
/// level alone, so this is what holds a recorded eigenvalue, `<S²>` and
/// denominator to a calculation that can be repeated. Both species are
/// open-shell and clean with an eigenvalue at the noise of the converged
/// density, `-2.1e-9` and `-4.3e-12` Ha: numbers with no digit to spare for a
/// change in the order of a sum.
#[test]
fn species_run_again_at_one_two_and_eight_workers_give_the_vendored_records() {
    const RUN_AGAIN: [&str; 2] = ["h", "oh"];
    if w4_11_absent() {
        return;
    }
    let mut caches = Vec::new();
    for workers in [1, 2, 8] {
        let fixture = Fixture::new();
        fixture.edit(SET, |document| {
            // Stable: the two first, every other species in its own order.
            document["species"]
                .as_array_mut()
                .unwrap()
                .sort_by_key(|species| {
                    RUN_AGAIN
                        .iter()
                        .position(|name| species["name"] == *name)
                        .unwrap_or(RUN_AGAIN.len())
                });
        });
        let output = fixture.run_species(
            &["--set", "w4-11-reference-classes", "--limit", "2"],
            workers,
        );
        let log = stderr(&output);
        assert!(output.status.success(), "{workers} workers: {log}");
        assert!(log.contains("nothing fitted"), "{log}");
        // A smoke run leaves its cache and touches nothing vendored.
        assert_eq!(fixture.read(OUTPUT), vendored(OUTPUT));
        caches.push(fixture.read(CACHE));
    }
    assert!(
        caches.iter().all(|cache| *cache == caches[0]),
        "the cached records differ with the worker count:\n{}",
        caches.join("\n")
    );
    let cache: serde_json::Value = serde_json::from_str(&caches[0]).unwrap();
    let run = cache["species"].as_object().unwrap();
    assert_eq!(run.keys().collect::<Vec<_>>(), RUN_AGAIN);
    let bundle: serde_json::Value = serde_json::from_str(&vendored(OUTPUT)).unwrap();
    for name in RUN_AGAIN {
        let recorded = &bundle["evidence"]["species"][name];
        assert_eq!(recorded["class"], "clean", "{name}");
        let lowest = &recorded["diagnostics"]["stability"]["lowest_eigenvalue"];
        assert!(lowest.as_f64().unwrap().abs() < 1e-8, "{name}: {lowest}");
        assert_eq!(
            run[name]["energy_hartree"].as_f64().unwrap().to_bits(),
            recorded["energy_hartree"].as_f64().unwrap().to_bits(),
            "{name}"
        );
        // A float is written as its shortest round-trip decimal and read
        // back exactly, so equal text is equal bits.
        assert_eq!(
            run[name]["diagnostics"].to_string(),
            recorded["diagnostics"].to_string(),
            "{name}"
        );
    }
}

/// **What the recorded stability evidence does and does not show**, counted
/// here from the vendored records and the set's multiplicities, so that the
/// limits the module, the card and the file's note state are the file's own.
///
/// An eigenvalue is the lowest the engine's Davidson solves returned, an
/// upper bound. An unrestricted determinant with unpaired spin has an exact
/// zero mode (a rotation of the total spin) among the rotations analysed, so
/// every open-shell record must be either below the threshold or that zero
/// mode at noise level. The file this one replaced, measured with a solve
/// that followed one root, failed that for `cch` (`+0.055` Ha, converged);
/// this one does not, and `cch` is pinned at the zero mode. So a clean label
/// is "no flag was found"; this test fails, and the labels must be measured
/// again, when the solver or the file changes that.
#[test]
fn the_vendored_eigenvalues_are_upper_bounds_and_every_open_shell_one_is_the_zero_mode_or_below() {
    if w4_11_absent() {
        return;
    }
    let ctx = Ctx::new();
    let atomization = Calibration::from_json(&vendored(ATOMIZATION)).unwrap();
    let hydrogenation = Calibration::from_json(&vendored(HYDROGENATION)).unwrap();
    let bundle = ReferenceBundle::from_json(
        &ctx,
        &vendored(OUTPUT),
        &[(ATOMIZATION, &atomization), (HYDROGENATION, &hydrogenation)],
    )
    .unwrap();
    let set: serde_json::Value = serde_json::from_str(&vendored(SET)).unwrap();
    let open: BTreeSet<&str> = set["species"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|species| species["multiplicity"] != 1)
        .map(|species| species["name"].as_str().unwrap())
        .collect();
    assert_eq!(open.len(), 46);

    let species = &bundle.rule().species;
    let (mut unstable, mut zero_mode, mut clean) = (0, 0, 0);
    for name in &open {
        let record = &species[*name];
        // An unrestricted determinant: <S^2> is reported, the solves
        // converged and returned an eigenvalue.
        assert!(
            matches!(record.diagnostics.spin, Spin::Measured { .. }),
            "{name}"
        );
        let Stability::Analysed {
            converged: true,
            lowest_eigenvalue: Some(lowest),
        } = record.diagnostics.stability
        else {
            panic!("{name}: {:?}", record.diagnostics.stability);
        };
        if *name == "cch" {
            // The zero mode, where the file this replaced recorded the pair
            // five hundredths of a Hartree above it.
            assert!(lowest.abs() < 1e-12, "cch: {lowest:e}");
            assert_eq!(record.class, Class::Flagged);
            assert!(
                matches!(
                    record.diagnostics.spin,
                    Spin::Measured { s_squared, exact } if s_squared - exact > 0.1
                ),
                "cch is flagged by its contamination, not by its eigenvalue"
            );
        }
        if lowest < -1e-6 {
            unstable += 1;
            assert_eq!(record.class, Class::Flagged, "{name}");
        } else {
            // The zero mode, at the noise of the converged density.
            assert!(lowest.abs() <= 2.1e-9, "{name}: {lowest:e}");
            zero_mode += 1;
            clean += usize::from(record.class == Class::Clean);
        }
    }
    assert_eq!((unstable, zero_mode, clean), (11, 35, 26));

    // The classes the module and the card count, and the limits the note
    // carries for a reader who has only the file.
    let count = |class: Class| {
        species
            .values()
            .filter(|record| record.class == class)
            .count()
    };
    assert_eq!(
        [Class::Clean, Class::Flagged, Class::Undiagnosed].map(count),
        [100, 52, 0]
    );
    let note = &bundle.provenance().note;
    for limit in [
        "Clean means no flag was found, not that the reference is a minimum",
        "not that no lower root exists",
        "That file recorded cch at +0.055 Ha",
        "cch is recorded here at +2.0e-13 Ha",
        "oxirane and propane",
        "those of the cc-pVTZ calculation alone",
        "all electrons correlated",
        "no pair of electrons",
        "diagonalized whole",
        "the eigenvalue of H2 moved by 1.7e-13 Ha",
    ] {
        assert!(note.contains(limit), "{limit}");
    }
    // What the note says of the third measurement, from the records: the
    // one species without a pair, and the two whose every class is small
    // enough to be diagonalized (27 rotations a class for H2 in cc-pVTZ, 13
    // and 14 for the atom), which the note names and no record can show.
    let without_pairs: Vec<&str> = species
        .iter()
        .filter(|(_, record)| matches!(record.diagnostics.mp2, Gap::NoPairs))
        .map(|(name, _)| name.as_str())
        .collect();
    assert_eq!(without_pairs, ["h"]);
    assert!(matches!(
        species["h2"].diagnostics.stability,
        Stability::Analysed {
            converged: true,
            lowest_eigenvalue: Some(lowest),
        } if (lowest - 0.533_635_791_396).abs() < 1e-12
    ));
    drop(bundle);
    assert_eq!(ctx.memory().used(), 0);
}

/// **What the second measurement changed, record by record.** The file this
/// one replaced was measured with a stability solve that followed one root.
/// Besides `cch` (the test above), that solve left two species undiagnosed
/// because it did not converge on them, and recorded four closed-shell
/// eigenvalues that were not the lowest. The numbers the note quotes for the
/// earlier file are held here to the vendored records that replaced them.
#[test]
fn the_remeasured_records_are_converged_and_at_the_lower_roots() {
    let ctx = Ctx::new();
    let atomization = Calibration::from_json(&vendored(ATOMIZATION)).unwrap();
    let hydrogenation = Calibration::from_json(&vendored(HYDROGENATION)).unwrap();
    let bundle = ReferenceBundle::from_json(
        &ctx,
        &vendored(OUTPUT),
        &[(ATOMIZATION, &atomization), (HYDROGENATION, &hydrogenation)],
    )
    .unwrap();
    let species = &bundle.rule().species;
    // Every solve converged.
    assert!(species.values().all(|record| matches!(
        record.diagnostics.stability,
        Stability::Analysed {
            converged: true,
            ..
        }
    )));
    // The two the earlier file left undiagnosed are clean.
    for name in ["oxirane", "propane"] {
        let record = &species[name];
        assert_eq!(record.class, Class::Clean, "{name}");
        assert!(
            matches!(
                record.diagnostics.stability,
                Stability::Analysed {
                    converged: true,
                    lowest_eigenvalue: Some(lowest),
                } if lowest > 0.1
            ),
            "{name}: {:?}",
            record.diagnostics.stability
        );
    }
    // The four closed-shell eigenvalues the earlier file had recorded too
    // high: each is now the lower root, to the three figures the note quotes.
    for (name, was, is) in [
        ("alf3", 0.745, 0.722),
        ("cl2o", 0.109, 0.090),
        ("hocl", 0.162, 0.154),
        ("sif4", 0.920, 0.907),
    ] {
        let Stability::Analysed {
            converged: true,
            lowest_eigenvalue: Some(lowest),
        } = species[name].diagnostics.stability
        else {
            panic!("{name}: {:?}", species[name].diagnostics.stability);
        };
        assert!(
            (lowest - is).abs() < 5e-4 && lowest < was,
            "{name}: {lowest}"
        );
        assert_eq!(species[name].class, Class::Clean, "{name}");
    }
    let note = &bundle.provenance().note;
    for quoted in [
        "alf3 (0.745 to 0.722)",
        "cl2o (0.109 to 0.090)",
        "hocl (0.162 to 0.154)",
        "sif4 (0.920 to 0.907)",
    ] {
        assert!(note.contains(quoted), "{quoted}");
    }
    drop(bundle);
    assert_eq!(ctx.memory().used(), 0);
}
