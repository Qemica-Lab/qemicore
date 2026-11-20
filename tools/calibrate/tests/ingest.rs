//! `calibrate ingest-set` on a benchmark file the user holds: outside the
//! checkout, with nothing on PATH, against totals this test measures itself.
use std::{
    collections::BTreeMap,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

use qemicore_common::{ctx::Ctx, hash::content_hash, schema::job::JobSpec};
use qemicore_uq::{
    Calibration,
    calibration::split::{Artifact, PLAN_SCHEMA, Plan, Unit},
    estimator::ResidualUnits,
};
use serde_json::{Value, json};

/// Synthetic: invented geometries and invented reference values.
const MINIMAL: &str = include_str!("../../../tests/fixtures/benchmark-set-minimal.json");
/// The level the tool measures at, written out so a change of rung is a
/// failure here and not a silent change of what the calibration is about.
const METHOD: &str = "MP2";
const BASIS: &str = "cc-pV[DT]Z";
const LEVEL: &str = "MP2/cc-pV[DT]Z";
/// Not taken from the units module the tool converts with.
const KCAL_PER_HARTREE: f64 = 627.509_474_063_1;
const CHECKPOINT: &str = "set.json.ingest-checkpoint.json";

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture {
    dir: PathBuf,
    executable: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "qemicore-ingest-cli-{}-{stamp}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let executable = dir.join("calibrate");
        let adjacent = std::env::current_exe()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("calibrate");
        // As tests/split.rs: the tool beside this test's own cohort, and
        // Cargo's path only in a layout that has none there.
        let source = if adjacent.is_file() {
            adjacent
        } else {
            PathBuf::from(env!("CARGO_BIN_EXE_calibrate"))
        };
        std::fs::copy(source, &executable).unwrap();
        std::fs::write(dir.join("set.json"), MINIMAL).unwrap();
        Self { dir, executable }
    }
    fn invoke(&self, args: &[&str], workers: usize) -> Output {
        Command::new(&self.executable)
            .current_dir(&self.dir)
            .env_clear()
            .env("PATH", "")
            .env("RAYON_NUM_THREADS", workers.to_string())
            .args(args)
            .output()
            .unwrap()
    }
    fn ingest(&self, set: &str, output: &str) -> (bool, String) {
        let result = self.invoke(&["ingest-set", set, output], 2);
        (
            result.status.success(),
            String::from_utf8_lossy(&result.stderr).into_owned(),
        )
    }
    fn json(&self, path: &str) -> Value {
        serde_json::from_slice(&std::fs::read(self.dir.join(path)).unwrap()).unwrap()
    }
    fn exists(&self, path: &str) -> bool {
        std::fs::symlink_metadata(self.dir.join(path)).is_ok()
    }
    /// Everything in the directory but the tool: what a run left behind.
    fn files(&self) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(&self.dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name != "calibrate")
            .collect();
        names.sort();
        names
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// How many species a run measured: one ` Ha ` line each on stderr.
fn measured(stderr: &str) -> usize {
    stderr.lines().filter(|line| line.contains(" Ha ")).count()
}

/// A checkpoint as the tool would have written it, after an edit made here.
fn reseal(checkpoint: &mut Value) -> String {
    checkpoint["digest"] = content_hash(&checkpoint["totals"], "benchmark-ingest-checkpoint/1")
        .unwrap()
        .to_string()
        .into();
    checkpoint.to_string()
}

fn residuals(document: &Value) -> Vec<f64> {
    document["models"][LEVEL]["residuals"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r.as_f64().unwrap())
        .collect()
}

/// The set's species at the reference rung, run here through the workflow
/// from a request this test writes: name to (total, run id).
fn independent_totals(set: &Value) -> BTreeMap<String, (f64, String)> {
    let ctx = Ctx::new();
    set["species"]
        .as_array()
        .unwrap()
        .iter()
        .map(|species| {
            let spec = JobSpec::from_json(
                &json!({
                    "mol": {
                        "geom": species["xyz"],
                        "charge": species["charge"],
                        "mult": species["multiplicity"]
                    },
                    "method": {"method": METHOD, "basis": BASIS},
                    "engine": {"fock": "df"}
                })
                .to_string(),
            )
            .unwrap();
            let result = qemicore_workflow::execute(&ctx, &spec).unwrap();
            assert!(result.error.is_none() && result.diag.converged);
            (
                species["name"].as_str().unwrap().to_owned(),
                (result.energy.total, result.run.id),
            )
        })
        .collect()
}

/// Reaction energies from totals less the references, by a plain loop.
fn expected_residuals(set: &Value, total: &dyn Fn(&str) -> f64) -> Vec<f64> {
    set["reactions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|reaction| {
            let mut energy = 0.0;
            for (name, coefficient) in reaction["systems"]
                .as_array()
                .unwrap()
                .iter()
                .zip(reaction["stoichiometry"].as_array().unwrap())
            {
                energy += coefficient.as_f64().unwrap() * total(name.as_str().unwrap());
            }
            energy - reaction["reference_kcal_mol"].as_f64().unwrap() / KCAL_PER_HARTREE
        })
        .collect()
}

#[test]
fn a_local_set_is_measured_identically_at_any_worker_count_against_independent_totals() {
    let fixture = Fixture::new();
    let mut first: Option<Vec<u8>> = None;
    for workers in [1, 2, 8] {
        // A checkpoint of its own, so every worker count measures every species.
        let output = format!("calibration-{workers}.json");
        let checkpoint = format!("checkpoint-{workers}.json");
        let result = fixture.invoke(
            &[
                "ingest-set",
                "set.json",
                &output,
                "--checkpoint",
                &checkpoint,
            ],
            workers,
        );
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{stderr}");
        assert!(stderr.contains("0 of 7 species resumed"), "{stderr}");
        let bytes = std::fs::read(fixture.dir.join(&output)).unwrap();
        if let Some(first) = &first {
            assert_eq!(&bytes, first, "{workers} workers");
        } else {
            first = Some(bytes);
        }
    }
    // Three outputs and the three checkpoints that were named: no temporary
    // left behind, and nothing at the default checkpoint path.
    assert_eq!(
        fixture.files(),
        [
            "calibration-1.json",
            "calibration-2.json",
            "calibration-8.json",
            "checkpoint-1.json",
            "checkpoint-2.json",
            "checkpoint-8.json",
            "set.json",
        ]
    );

    let set: Value = serde_json::from_str(MINIMAL).unwrap();
    let document = fixture.json("calibration-1.json");
    let totals = independent_totals(&set);
    assert_eq!(totals.len(), 7);
    let record = &document["ingest"];
    assert_eq!(record["species"].as_object().unwrap().len(), 7);
    for (name, (total, run_id)) in &totals {
        let species = &record["species"][name];
        assert_eq!(
            species["total"].as_f64().unwrap().to_bits(),
            total.to_bits(),
            "{name}"
        );
        assert_eq!(species["run_id"], run_id.as_str(), "{name}");
        assert_eq!(species["warnings"], json!([]), "{name}");
    }
    assert_eq!(record["species"]["heh+"]["charge"], 1);
    assert_eq!(record["species"]["h"]["multiplicity"], 2);

    let expected = expected_residuals(&set, &|name| totals[name].0);
    let measured = residuals(&document);
    assert_eq!(measured.len(), 9);
    for (got, want) in measured.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-12, "{got} {want}");
    }
    // The residuals are not round-off: these references were invented.
    assert!(measured.iter().all(|r| r.abs() > 1e-3));

    // Nine residuals at 90%: the median is the fifth sorted and the half-width
    // the ninth of nine scores, the largest.
    let mut sorted = expected.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[4];
    let widest = expected
        .iter()
        .map(|r| (r - median).abs())
        .fold(0.0, f64::max);
    let model = &document["models"][LEVEL];
    assert!((model["median"].as_f64().unwrap() - median).abs() < 1e-12);
    assert!((model["half_width"].as_f64().unwrap() - widest).abs() < 1e-12);
    assert_eq!(model["coverage"], 0.9);
    assert_eq!(model["method"], METHOD);
    assert_eq!(model["basis"], BASIS);
    assert_eq!(model["reference"], "synthetic-minimal");
    assert_eq!(model["quantity"], "synthetic reaction energy");

    let set_hash = blake3::hash(MINIMAL.as_bytes()).to_hex().to_string();
    assert_eq!(document["schema"], "calibration/0.1");
    assert_eq!(document["reference"], "synthetic-minimal");
    assert_eq!(
        document["reactions"][4],
        "synthetic-minimal #5 h2 heh+ he h3+"
    );
    assert!(
        document["reference_note"]
            .as_str()
            .unwrap()
            .contains(&set_hash)
    );
    assert_eq!(record["schema"], "benchmark-ingest/1");
    assert_eq!(record["coverage_verified"], false);
    assert_eq!(record["set_blake3"], set_hash.as_str());
    assert_eq!(record["level"], LEVEL);
    assert_eq!(record["fock"], "df");
    let executable = blake3::hash(&std::fs::read(&fixture.executable).unwrap());
    assert_eq!(
        record["executable_blake3"],
        executable.to_hex().to_string().as_str()
    );
}

#[test]
fn a_second_run_resumes_from_the_checkpoint_and_a_changed_set_starts_again() {
    let fixture = Fixture::new();
    let (ok, stderr) = fixture.ingest("set.json", "first.json");
    assert!(ok, "{stderr}");
    assert!(stderr.contains("0 of 7 species resumed"), "{stderr}");
    assert!(fixture.exists(CHECKPOINT));

    let (ok, stderr) = fixture.ingest("set.json", "second.json");
    assert!(ok, "{stderr}");
    assert!(stderr.contains("7 of 7 species resumed"), "{stderr}");
    assert!(stderr.contains(", 0 run"), "{stderr}");
    assert_eq!(
        std::fs::read(fixture.dir.join("first.json")).unwrap(),
        std::fs::read(fixture.dir.join("second.json")).unwrap()
    );
    let first = fixture.json("first.json");
    let first_residuals = residuals(&first);
    let h2 = first["ingest"]["species"]["h2"]["total"].as_f64().unwrap();

    // What a resumed run reports is what the checkpoint holds: move h2 by one
    // Hartree under a digest recomputed here, and the fit moves with it while
    // no species is run again.
    let mut checkpoint = fixture.json(CHECKPOINT);
    assert_eq!(checkpoint["schema"], "benchmark-ingest-checkpoint/1");
    assert_eq!(
        checkpoint["totals"]["h2"]["total"]
            .as_f64()
            .unwrap()
            .to_bits(),
        h2.to_bits()
    );
    let shifted = h2 + 1.0;
    checkpoint["totals"]["h2"]["total"] = shifted.into();
    std::fs::write(fixture.dir.join(CHECKPOINT), reseal(&mut checkpoint)).unwrap();
    let (ok, stderr) = fixture.ingest("set.json", "third.json");
    assert!(ok, "{stderr}");
    assert!(stderr.contains("7 of 7 species resumed"), "{stderr}");
    let third = fixture.json("third.json");
    let third_residuals = residuals(&third);
    assert_eq!(
        third["ingest"]["species"]["h2"]["total"]
            .as_f64()
            .unwrap()
            .to_bits(),
        shifted.to_bits()
    );
    // h2 -> 2 h consumes one h2; heh+ -> heh+-long has none.
    assert!((third_residuals[0] - (first_residuals[0] - 1.0)).abs() < 1e-12);
    assert_eq!(third_residuals[3].to_bits(), first_residuals[3].to_bits());

    // One reference value changed: another file, so the shifted checkpoint is
    // stale. Every species runs again and h2 is the measured total once more.
    let edited = MINIMAL.replace(
        "\"reference_kcal_mol\": 100.0",
        "\"reference_kcal_mol\": 101.0",
    );
    assert_ne!(edited, MINIMAL);
    std::fs::write(fixture.dir.join("set.json"), &edited).unwrap();
    let (ok, stderr) = fixture.ingest("set.json", "fourth.json");
    assert!(ok, "{stderr}");
    assert!(stderr.contains("starting again"), "{stderr}");
    assert!(stderr.contains("0 of 7 species resumed"), "{stderr}");
    let fourth = fixture.json("fourth.json");
    assert_eq!(
        fourth["ingest"]["species"]["h2"]["total"]
            .as_f64()
            .unwrap()
            .to_bits(),
        h2.to_bits()
    );
    let fourth_residuals = residuals(&fourth);
    assert!((fourth_residuals[0] - (first_residuals[0] - 1.0 / KCAL_PER_HARTREE)).abs() < 1e-12);
    assert_eq!(fourth_residuals[3].to_bits(), first_residuals[3].to_bits());
    assert_eq!(
        fourth["ingest"]["set_blake3"],
        blake3::hash(edited.as_bytes())
            .to_hex()
            .to_string()
            .as_str()
    );
    assert_ne!(
        fourth["ingest"]["set_blake3"],
        first["ingest"]["set_blake3"]
    );
}

#[test]
fn an_interrupted_run_measures_what_it_lacks_and_writes_the_same_file() {
    let fixture = Fixture::new();
    let (ok, stderr) = fixture.ingest("set.json", "first.json");
    assert!(ok, "{stderr}");
    assert_eq!(measured(&stderr), 7, "{stderr}");

    // An interrupted run: the checkpoint as it stood with three species still
    // to go, one of them in the middle of the file's order. Those three run,
    // the other four do not, and the file written is the uninterrupted one.
    let complete = std::fs::read(fixture.dir.join(CHECKPOINT)).unwrap();
    let mut partial = fixture.json(CHECKPOINT);
    for name in ["he", "heh+", "h3+"] {
        assert!(
            partial["totals"]
                .as_object_mut()
                .unwrap()
                .remove(name)
                .is_some()
        );
    }
    std::fs::write(fixture.dir.join(CHECKPOINT), reseal(&mut partial)).unwrap();
    let (ok, stderr) = fixture.ingest("set.json", "interrupted.json");
    assert!(ok, "{stderr}");
    assert!(stderr.contains("4 of 7 species resumed"), "{stderr}");
    assert!(stderr.contains(", 3 run"), "{stderr}");
    assert_eq!(measured(&stderr), 3, "{stderr}");
    for name in ["he", "heh+", "h3+"] {
        assert!(stderr.contains(&format!("] {name} ")), "{name}: {stderr}");
    }
    assert_eq!(
        std::fs::read(fixture.dir.join("interrupted.json")).unwrap(),
        std::fs::read(fixture.dir.join("first.json")).unwrap()
    );
    // And the checkpoint is whole again, byte for byte.
    assert_eq!(
        std::fs::read(fixture.dir.join(CHECKPOINT)).unwrap(),
        complete
    );
}

#[test]
fn a_checkpoint_that_was_edited_or_is_another_file_is_refused_and_left_alone() {
    let fixture = Fixture::new();
    let (ok, stderr) = fixture.ingest("set.json", "first.json");
    assert!(ok, "{stderr}");

    // A total under a consistent digest that another job measured: h2 filed
    // with the run id of h. The header says this build and this set, the entry
    // says otherwise, and the file is refused as it stands. The same for a
    // total filed under a species the set does not have.
    let h = fixture.json(CHECKPOINT)["totals"]["h"].clone();
    let mut swapped = fixture.json(CHECKPOINT);
    assert_ne!(swapped["totals"]["h2"]["run_id"], h["run_id"]);
    swapped["totals"]["h2"]["run_id"] = h["run_id"].clone();
    let mut extra = fixture.json(CHECKPOINT);
    extra["totals"]["d2"] = h;
    for (mut edited, name) in [(swapped, "h2"), (extra, "d2")] {
        let foreign = reseal(&mut edited);
        std::fs::write(fixture.dir.join(CHECKPOINT), &foreign).unwrap();
        let result = fixture.invoke(&["ingest-set", "set.json", "refused.json"], 2);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(1), "{stderr}");
        assert!(
            stderr.contains(&format!("holds a total for {name:?} from another job")),
            "{stderr}"
        );
        assert_eq!(measured(&stderr), 0, "{stderr}");
        assert_eq!(
            std::fs::read_to_string(fixture.dir.join(CHECKPOINT)).unwrap(),
            foreign
        );
        assert!(!fixture.exists("refused.json"));
    }

    // A total changed without its digest: refused, and nothing is replaced.
    let mut checkpoint = fixture.json(CHECKPOINT);
    let h2 = checkpoint["totals"]["h2"]["total"].as_f64().unwrap();
    checkpoint["totals"]["h2"]["total"] = (h2 + 2.0).into();
    let inconsistent = checkpoint.to_string();
    std::fs::write(fixture.dir.join(CHECKPOINT), &inconsistent).unwrap();
    let (ok, stderr) = fixture.ingest("set.json", "refused.json");
    assert!(!ok);
    assert!(stderr.contains("do not match its digest"), "{stderr}");
    assert!(!stderr.contains(" Ha "), "{stderr}");
    assert_eq!(
        std::fs::read_to_string(fixture.dir.join(CHECKPOINT)).unwrap(),
        inconsistent
    );

    // A file that was never a checkpoint is not overwritten with one.
    let before = std::fs::read(fixture.dir.join("first.json")).unwrap();
    let result = fixture.invoke(
        &[
            "ingest-set",
            "set.json",
            "refused.json",
            "--checkpoint",
            "first.json",
        ],
        2,
    );
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("is not a usable"));
    assert_eq!(
        std::fs::read(fixture.dir.join("first.json")).unwrap(),
        before
    );
    assert_eq!(fixture.files(), ["first.json", "set.json", CHECKPOINT]);
}

#[test]
fn refusals_come_before_any_species_runs_and_write_nothing() {
    let fixture = Fixture::new();
    let minimal: Value = serde_json::from_str(MINIMAL).unwrap();
    let mut unbalanced = minimal.clone();
    unbalanced["reactions"][4]["stoichiometry"][0] = (-2).into();
    let mut unknown = minimal.clone();
    unknown["reactions"][0]["systems"][1] = "d".into();
    let mut duplicate = minimal.clone();
    let again = duplicate["species"][2].clone();
    duplicate["species"].as_array_mut().unwrap().push(again);
    // An element the reader knows and the rung's cc-pVDZ/cc-pVTZ do not
    // cover. Which K-Rn elements those sets cover is the basis library's
    // business, so the element is found rather than named; if the sets cover
    // all of them, an element past radon is refused by the reader instead.
    let gap = (19..=qemicore_mol::element::MAX_Z).find_map(|z| {
        ["cc-pVDZ", "cc-pVTZ"]
            .into_iter()
            .find(|basis| {
                !qemicore_basis::library::covered_elements(basis)
                    .unwrap()
                    .contains(&z)
            })
            .map(|basis| (qemicore_mol::element::symbol(z).unwrap(), basis))
    });
    let (symbol, unsupported_expected) = match gap {
        Some((symbol, basis)) => (symbol, format!("x2/{basis}")),
        None => ("Fr", "unknown element".to_owned()),
    };
    let mut unsupported = minimal.clone();
    for (name, bond) in [("x2", "2.0"), ("x2-long", "2.4")] {
        unsupported["species"].as_array_mut().unwrap().push(json!({
            "name": name, "charge": 0, "multiplicity": 1,
            "xyz": format!("{symbol} 0.0 0.0 0.0\n{symbol} 0.0 0.0 {bond}\n")
        }));
    }
    unsupported["reactions"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "index": 10, "systems": ["x2", "x2-long"], "stoichiometry": [-1, 1],
            "reference_kcal_mol": 1.0
        }));
    for (name, document, expected) in [
        (
            "unbalanced.json",
            &unbalanced,
            "benchmark.reactions[#5]: h2 heh+ he h3+ is not balanced; products minus \
             reactants leave H:-2",
        ),
        ("unknown.json", &unknown, "unknown species \"d\""),
        ("duplicate.json", &duplicate, "duplicate species \"h2\""),
        (
            "unsupported.json",
            &unsupported,
            unsupported_expected.as_str(),
        ),
    ] {
        std::fs::write(fixture.dir.join(name), document.to_string()).unwrap();
        let (ok, stderr) = fixture.ingest(name, "absent.json");
        assert!(!ok, "{name}");
        assert!(stderr.contains(expected), "{name}: {stderr}");
        assert!(!stderr.contains(" Ha "), "{name} ran a species: {stderr}");
    }

    // One byte over the 8 MiB the tool reads, refused on its size alone.
    let oversized = std::fs::File::create(fixture.dir.join("oversized.json")).unwrap();
    oversized.set_len((8 << 20) + 1).unwrap();
    drop(oversized);
    let (ok, stderr) = fixture.ingest("oversized.json", "absent.json");
    assert!(!ok);
    assert!(stderr.contains("at most 8 MiB"), "{stderr}");

    // Nine reactions cannot support 95%; a directory and a missing file are not sets.
    let result = fixture.invoke(
        &[
            "ingest-set",
            "set.json",
            "absent.json",
            "--coverage",
            "0.95",
        ],
        2,
    );
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("cannot support 95%"));
    assert!(!fixture.ingest(".", "absent.json").0);
    assert!(!fixture.ingest("missing.json", "absent.json").0);
    assert!(
        !fixture
            .invoke(&["ingest-set", "set.json"], 2)
            .status
            .success()
    );

    // No output, no checkpoint and no temporary from any of the above.
    assert_eq!(
        fixture.files(),
        [
            "duplicate.json",
            "oversized.json",
            "set.json",
            "unbalanced.json",
            "unknown.json",
            "unsupported.json",
        ]
    );
}

#[test]
fn an_existing_output_is_refused_before_the_first_species_and_left_alone() {
    let fixture = Fixture::new();
    std::fs::write(fixture.dir.join("existing.json"), "keep me").unwrap();
    let (ok, stderr) = fixture.ingest("set.json", "existing.json");
    assert!(!ok);
    assert!(stderr.contains("already exists"), "{stderr}");
    assert!(!stderr.contains(" Ha "), "{stderr}");
    assert_eq!(
        std::fs::read_to_string(fixture.dir.join("existing.json")).unwrap(),
        "keep me"
    );
    // The set itself is never the output.
    let (ok, _) = fixture.ingest("set.json", "set.json");
    assert!(!ok);
    assert_eq!(
        std::fs::read_to_string(fixture.dir.join("set.json")).unwrap(),
        MINIMAL
    );
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut expected = vec!["existing.json", "set.json"];
    #[cfg(unix)]
    {
        // Nor is a symlink followed to a path that does not exist yet.
        std::os::unix::fs::symlink("absent.json", fixture.dir.join("alias.json")).unwrap();
        let (ok, stderr) = fixture.ingest("set.json", "alias.json");
        assert!(!ok);
        assert!(stderr.contains("already exists"), "{stderr}");
        expected.insert(0, "alias.json");
    }
    // No checkpoint: nothing was measured for an output that could not be written.
    assert_eq!(fixture.files(), expected);
}

#[test]
fn the_output_feeds_split_and_verify_split_unchanged() {
    let fixture = Fixture::new();
    let (ok, stderr) = fixture.ingest("set.json", "calibration.json");
    assert!(ok, "{stderr}");
    let document = fixture.json("calibration.json");
    let names: Vec<String> = document["reactions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap().to_owned())
        .collect();
    assert_eq!(names.len(), 9);
    let plan = Plan {
        schema: PLAN_SCHEMA.into(),
        dataset: "synthetic-minimal".into(),
        system_class: "synthetic-not-a-population".into(),
        units: ResidualUnits::Hartree,
        coverage: 0.5,
        training: names[..2].to_vec(),
        calibration: names[2..6].to_vec(),
        validation: names[6..].to_vec(),
        groups: names
            .iter()
            .map(|name| (name.clone(), name.clone()))
            .collect(),
        unit: Unit::Observation,
    };
    std::fs::write(
        fixture.dir.join("plan.json"),
        serde_json::to_string_pretty(&plan).unwrap(),
    )
    .unwrap();
    let split = fixture.invoke(
        &["split", "calibration.json", "plan.json", "artifact.json"],
        1,
    );
    assert!(
        split.status.success(),
        "{}",
        String::from_utf8_lossy(&split.stderr)
    );
    let verified = fixture.invoke(&["verify-split", "artifact.json"], 1);
    assert!(
        verified.status.success(),
        "{}",
        String::from_utf8_lossy(&verified.stderr)
    );

    // The artifact's source is the ingested calibration, residual for residual,
    // and its held-out fit is the one those residuals give by hand: the bias
    // from the two training reactions, the width the third smallest of four
    // calibration scores (ceil(0.5 * 5) = 3).
    let text = std::fs::read_to_string(fixture.dir.join("artifact.json")).unwrap();
    let artifact = Artifact::from_json(&Ctx::new(), &text).unwrap();
    let ingested = Calibration::from_json(
        &std::fs::read_to_string(fixture.dir.join("calibration.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(artifact.source(), &ingested);
    let measured = residuals(&document);
    let median = measured[0].midpoint(measured[1]);
    let mut scores: Vec<f64> = measured[2..6].iter().map(|r| (r - median).abs()).collect();
    scores.sort_by(f64::total_cmp);
    let model = &fixture.json("artifact.json")["models"][LEVEL];
    assert_eq!(
        model["median"].as_f64().unwrap().to_bits(),
        median.to_bits()
    );
    assert_eq!(
        model["half_width"].as_f64().unwrap().to_bits(),
        scores[2].to_bits()
    );
    assert_eq!(model["validation"].as_array().unwrap().len(), 3);
    assert_eq!(fixture.json("artifact.json")["coverage_verified"], false);
}

/// A set whose last species parses, plans and then fails when it runs: two
/// hydrogens a millionth of an Angstrom apart, which is not two atoms in one
/// place by the reader's rule and is nothing an SCF converges on.
fn set_with_a_species_that_fails() -> Value {
    json!({
        "schema": "benchmark/0.1",
        "name": "synthetic-failing",
        "quantity": "synthetic reaction energy",
        "units": "kcal/mol",
        "license_note": "SYNTHETIC. Invented geometries and reference values.",
        "species": [
            {"name": "h2", "charge": 0, "multiplicity": 1, "xyz": "H 0.0 0.0 0.0\nH 0.0 0.0 0.75\n"},
            {"name": "h2-long", "charge": 0, "multiplicity": 1, "xyz": "H 0.0 0.0 0.0\nH 0.0 0.0 0.95\n"},
            {"name": "h2-fused", "charge": 0, "multiplicity": 1, "xyz": "H 0 0 0\nH 0 0 0.000001\n"}
        ],
        "reactions": [
            {"index": 1, "systems": ["h2", "h2-long"], "stoichiometry": [-1, 1], "reference_kcal_mol": 10.0},
            {"index": 2, "systems": ["h2", "h2-fused"], "stoichiometry": [-1, 1], "reference_kcal_mol": 20.0}
        ]
    })
}

#[test]
fn a_species_that_fails_stops_the_run_and_a_rerun_resumes_to_the_same_refusal() {
    let fixture = Fixture::new();
    let set = set_with_a_species_that_fails();
    std::fs::write(fixture.dir.join("failing.json"), set.to_string()).unwrap();
    let checkpoint = "failing.json.ingest-checkpoint.json";
    let run = || {
        let result = fixture.invoke(
            &[
                "ingest-set",
                "failing.json",
                "absent.json",
                "--coverage",
                "0.5",
            ],
            2,
        );
        (
            result.status.code(),
            String::from_utf8_lossy(&result.stderr).into_owned(),
        )
    };
    let refusal = |stderr: &str| {
        // It was accepted as a file and failed as a calculation.
        assert!(stderr.contains("every job planned"), "{stderr}");
        assert!(stderr.contains("benchmark.species[h2-fused]"), "{stderr}");
        assert!(stderr.contains("did not converge"), "{stderr}");
        assert!(
            stderr.contains("no calibration is written and no species is left out"),
            "{stderr}"
        );
        assert!(!stderr.contains("wrote"), "{stderr}");
    };

    let (code, stderr) = run();
    assert_eq!(code, Some(1), "{stderr}");
    refusal(&stderr);
    assert_eq!(measured(&stderr), 2, "{stderr}");
    // No calibration over the two that worked, and no temporary; the
    // checkpoint holds exactly those two.
    assert_eq!(fixture.files(), ["failing.json", checkpoint, "set.json"]);
    let kept = fixture.json(checkpoint);
    let names: Vec<&String> = kept["totals"].as_object().unwrap().keys().collect();
    assert_eq!(names, ["h2", "h2-long"]);
    // They are the totals of those two jobs, run here from this test's request.
    let mut two = set.clone();
    two["species"].as_array_mut().unwrap().truncate(2);
    for (name, (total, run_id)) in independent_totals(&two) {
        assert_eq!(
            kept["totals"][&name]["total"].as_f64().unwrap().to_bits(),
            total.to_bits(),
            "{name}"
        );
        assert_eq!(kept["totals"][&name]["run_id"], run_id.as_str(), "{name}");
    }
    let before = std::fs::read(fixture.dir.join(checkpoint)).unwrap();

    // Again: the two are resumed, not run, and the third fails as it did.
    let (code, stderr) = run();
    assert_eq!(code, Some(1), "{stderr}");
    refusal(&stderr);
    assert_eq!(measured(&stderr), 0, "{stderr}");
    assert_eq!(fixture.files(), ["failing.json", checkpoint, "set.json"]);
    assert_eq!(std::fs::read(fixture.dir.join(checkpoint)).unwrap(), before);
}

#[test]
fn a_place_that_cannot_be_written_is_refused_before_the_first_species() {
    let fixture = Fixture::new();
    let refused = |args: &[&str], expected: &str| {
        let result = fixture.invoke(args, 2);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(1), "{args:?}: {stderr}");
        assert!(stderr.contains(expected), "{args:?}: {stderr}");
        assert_eq!(measured(&stderr), 0, "{args:?} ran a species: {stderr}");
    };
    // The output's directory does not exist; this tool makes no directory.
    refused(
        &["ingest-set", "set.json", "nodir/out.json"],
        "nodir does not exist, so nodir/out.json cannot be created in it",
    );
    // The checkpoint's does not: found before a total could be lost to it.
    refused(
        &[
            "ingest-set",
            "set.json",
            "out.json",
            "--checkpoint",
            "nodir/checkpoint.json",
        ],
        "nodir/checkpoint.json cannot be written",
    );
    // One file by two spellings: a checkpoint written where the output goes.
    refused(
        &[
            "ingest-set",
            "set.json",
            "out.json",
            "--checkpoint",
            "./out.json",
        ],
        "three different paths",
    );
    refused(
        &["ingest-set", "set.json", "./set.json"],
        "three different paths",
    );
    assert_eq!(fixture.files(), ["set.json"]);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // A directory that exists and takes no new file. (An account that
        // ignores permissions cannot show this, and is told apart by trying.)
        let locked = fixture.dir.join("locked");
        std::fs::create_dir(&locked).unwrap();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
        if std::fs::File::create(locked.join("trial")).is_err() {
            refused(
                &["ingest-set", "set.json", "locked/out.json"],
                "a file cannot be created beside locked/out.json",
            );
            refused(
                &[
                    "ingest-set",
                    "set.json",
                    "out.json",
                    "--checkpoint",
                    "locked/checkpoint.json",
                ],
                "locked/checkpoint.json cannot be written",
            );
            assert_eq!(std::fs::read_dir(&locked).unwrap().count(), 0);
            assert_eq!(fixture.files(), ["locked", "set.json"]);
        }
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
}

/// The comment line of a counted XYZ block is free text. One with a combining
/// accent, which the job request must escape as JSON, is measured and gives
/// the totals of the same set without it.
#[test]
fn a_comment_line_that_needs_json_escaping_is_measured_like_any_other() {
    let fixture = Fixture::new();
    let mut plain = set_with_a_species_that_fails();
    plain["species"].as_array_mut().unwrap().truncate(2);
    plain["reactions"].as_array_mut().unwrap().truncate(1);
    let mut accented = plain.clone();
    accented["species"][0]["xyz"] = "2\ncafe\u{301} \"h2\"\nH 0.0 0.0 0.0\nH 0.0 0.0 0.75\n".into();
    std::fs::write(fixture.dir.join("accented.json"), accented.to_string()).unwrap();
    let result = fixture.invoke(
        &[
            "ingest-set",
            "accented.json",
            "accented-out.json",
            "--coverage",
            "0.5",
        ],
        2,
    );
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{stderr}");
    let document = fixture.json("accented-out.json");
    // The plain set's totals, from this test's own requests. A comment is not
    // part of the molecule; it is part of the job text, so the run id differs.
    let totals = independent_totals(&plain);
    for (name, (total, _)) in &totals {
        assert_eq!(
            document["ingest"]["species"][name]["total"]
                .as_f64()
                .unwrap()
                .to_bits(),
            total.to_bits(),
            "{name}"
        );
    }
    assert_ne!(
        document["ingest"]["species"]["h2"]["run_id"],
        totals["h2"].1.as_str()
    );
    assert_eq!(
        document["ingest"]["species"]["h2-long"]["run_id"],
        totals["h2-long"].1.as_str()
    );
    let expected = expected_residuals(&plain, &|name| totals[name].0);
    let got = residuals(&document);
    assert_eq!(got.len(), 1);
    assert!((got[0] - expected[0]).abs() < 1e-12, "{got:?} {expected:?}");
}

/// Charge conservation shuts out reactions that shed or take an electron, and
/// not a proton affinity: the bare proton is a species, of no electrons, and
/// its energy is zero by definition and not by calculation. He + H+ -> HeH+
/// is then HeH+ less He, from totals this test measures itself.
#[test]
fn a_bare_proton_is_a_species_with_a_total_of_exactly_zero() {
    let fixture = Fixture::new();
    let set = json!({
        "schema": "benchmark/0.1",
        "name": "synthetic-proton-affinity",
        "quantity": "synthetic reaction energy",
        "units": "kcal/mol",
        "license_note": "SYNTHETIC. Invented geometries and reference values.",
        "species": [
            {"name": "he", "charge": 0, "multiplicity": 1, "xyz": "He 0.0 0.0 0.0\n"},
            {"name": "h+", "charge": 1, "multiplicity": 1, "xyz": "H 0.0 0.0 0.0\n"},
            {"name": "heh+", "charge": 1, "multiplicity": 1, "xyz": "He 0.0 0.0 0.0\nH 0.0 0.0 0.8\n"}
        ],
        "reactions": [
            {"index": 1, "systems": ["he", "h+", "heh+"], "stoichiometry": [-1, -1, 1], "reference_kcal_mol": -40.0}
        ]
    });
    std::fs::write(fixture.dir.join("proton.json"), set.to_string()).unwrap();
    let arguments = [
        "ingest-set",
        "proton.json",
        "proton-out.json",
        "--coverage",
        "0.5",
    ];
    let result = fixture.invoke(&arguments, 2);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{stderr}");
    let document = fixture.json("proton-out.json");
    let total = |name: &str| {
        document["ingest"]["species"][name]["total"]
            .as_f64()
            .unwrap()
    };
    assert_eq!(total("h+").to_bits(), 0.0_f64.to_bits());
    // The other two, from requests written here; the proton is left to its
    // definition and never asked of the engine by this test.
    let mut molecules = set.clone();
    molecules["species"].as_array_mut().unwrap().remove(1);
    let totals = independent_totals(&molecules);
    for (name, (energy, _)) in &totals {
        assert_eq!(total(name).to_bits(), energy.to_bits(), "{name}");
    }
    let expected = totals["heh+"].0 - totals["he"].0 + 40.0 / KCAL_PER_HARTREE;
    let got = residuals(&document);
    assert_eq!(got.len(), 1);
    assert!((got[0] - expected).abs() < 1e-12, "{got:?} {expected}");

    // An ionization is what the same rule does refuse: He -> He+.
    let mut ionization = set.clone();
    ionization["species"][1] =
        json!({"name": "he+", "charge": 1, "multiplicity": 2, "xyz": "He 0.0 0.0 0.0\n"});
    ionization["species"].as_array_mut().unwrap().truncate(2);
    ionization["reactions"][0] = json!({
        "index": 1, "systems": ["he", "he+"], "stoichiometry": [-1, 1], "reference_kcal_mol": 500.0
    });
    std::fs::write(fixture.dir.join("ionization.json"), ionization.to_string()).unwrap();
    let arguments = [
        "ingest-set",
        "ionization.json",
        "absent.json",
        "--coverage",
        "0.5",
    ];
    let result = fixture.invoke(&arguments, 2);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("he he+ is not balanced"), "{stderr}");
    assert!(stderr.contains("leave charge:+1"), "{stderr}");
    assert_eq!(measured(&stderr), 0, "{stderr}");
    assert!(!fixture.exists("absent.json"));
}
