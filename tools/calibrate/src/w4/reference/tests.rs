use std::collections::BTreeSet;
use std::path::PathBuf;

use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::StabilitySearch;
use qemicore_uq::calibration::ErrorModel;
use qemicore_uq::reference_class::{Gap, classify};

use super::*;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The three warnings whose predicates the rule repeats.
const WARNINGS: [&str; 3] = ["SCF_UNSTABLE", "SPIN_CONTAMINATION", "MP2_SMALL_GAP"];

/// **A reference is flagged exactly when the engine warns**, reason for
/// warning, on small native jobs that between them raise each of the three
/// and none. The warning codes are read off each result; the class comes from
/// the diagnostics of the same result under [`thresholds`]. The expected
/// codes are also written here as literals, so a job that stopped exercising
/// its flag would fail rather than agree vacuously.
#[test]
#[allow(clippy::too_many_lines)] // One table of jobs, each beside what it must raise.
fn a_reference_is_flagged_exactly_when_the_engine_warns() {
    let h2 = |separation: f64| format!("2\n\nH 0 0 0\nH 0 0 {separation}\n");
    let square = "4\n\nH 0 0 0\nH 1.2 0 0\nH 1.2 1.2 0\nH 0 1.2 0\n".to_owned();
    let cyano = "2\n\nC 0 0 0\nN 0 0 1.17\n".to_owned();
    let methyl = "4\n\nC 0 0 0\nH 1.079 0 0\nH -0.5395 0.9344 0\nH -0.5395 -0.9344 0\n".to_owned();
    let mp2 = serde_json::json!({"method": "MP2", "basis": "STO-3G"});
    let hf = serde_json::json!({"method": "HF", "basis": "STO-3G"});
    let pbe = serde_json::json!({"method": "RHF", "basis": "STO-3G", "functional": "PBE"});
    let analysed = serde_json::json!({});
    let unanalysed = serde_json::json!({"stability": {"mode": "off"}});
    // Geometry, multiplicity, method, engine; then what must come out: the
    // warnings, the class and why stability is not established when it is not.
    let jobs: [(
        &str,
        String,
        u32,
        &serde_json::Value,
        &serde_json::Value,
        &[&str],
        Class,
    ); 10] = [
        (
            "H2 at equilibrium",
            h2(0.74),
            1,
            &mp2,
            &analysed,
            &[],
            Class::Clean,
        ),
        (
            "H2 stretched to 2.5 A",
            h2(2.5),
            1,
            &mp2,
            &analysed,
            &["SCF_UNSTABLE"],
            Class::Flagged,
        ),
        // Its smallest denominator is 0.088 Ha, below the 0.1 of the warning.
        (
            "Li2 stretched to 12 A",
            "2\n\nLi 0 0 0\nLi 0 0 12.0\n".to_owned(),
            1,
            &mp2,
            &analysed,
            &["SCF_UNSTABLE", "MP2_SMALL_GAP"],
            Class::Flagged,
        ),
        (
            "square H4",
            square,
            1,
            &mp2,
            &analysed,
            &["SCF_UNSTABLE"],
            Class::Flagged,
        ),
        (
            "CN, a contaminated radical",
            cyano.clone(),
            2,
            &mp2,
            &analysed,
            &["SPIN_CONTAMINATION"],
            Class::Flagged,
        ),
        (
            "CH3, a clean radical",
            methyl,
            2,
            &mp2,
            &analysed,
            &[],
            Class::Clean,
        ),
        (
            "H2, Hartree-Fock only",
            h2(0.74),
            1,
            &hf,
            &analysed,
            &[],
            Class::Clean,
        ),
        (
            "H2 with a functional",
            h2(0.74),
            1,
            &pbe,
            &analysed,
            &[],
            Class::Undiagnosed,
        ),
        (
            "H2, stability switched off",
            h2(0.74),
            1,
            &mp2,
            &unanalysed,
            &[],
            Class::Undiagnosed,
        ),
        // Switched off, the instability is not looked for, and the
        // contamination is still seen: a flag wins over an unestablished
        // stability.
        (
            "CN, stability switched off",
            cyano,
            2,
            &mp2,
            &unanalysed,
            &["SPIN_CONTAMINATION"],
            Class::Flagged,
        ),
    ];
    let ctx = Ctx::new();
    let mut raised = BTreeSet::new();
    for (label, geometry, multiplicity, method, engine, expected, class) in jobs {
        let spec = JobSpec::from_json(
            &serde_json::json!({
                "mol": {"geom": geometry, "charge": 0, "mult": multiplicity},
                "method": method,
                "engine": engine
            })
            .to_string(),
        )
        .expect(label);
        let result = qemicore_workflow::execute(&ctx, &spec).expect(label);
        assert!(result.error.is_none(), "{label}: {:?}", result.error);
        // The engine's codes, as the constants above spell them.
        let warned: BTreeSet<&str> = WARNINGS
            .into_iter()
            .filter(|code| result.warnings.iter().any(|warning| warning.code == *code))
            .collect();
        assert_eq!(
            warned,
            expected.iter().copied().collect::<BTreeSet<_>>(),
            "{label}"
        );
        let diagnostics = Diagnostics::from_result(&result).expect(label);
        let verdict = classify(&diagnostics, &thresholds()).expect(label);
        let flags: BTreeSet<&str> = verdict
            .reasons
            .iter()
            .filter_map(|reason| reason.warning())
            .collect();
        assert_eq!(flags, warned, "{label}: {diagnostics:?}");
        assert_eq!(
            verdict.class == Class::Flagged,
            !warned.is_empty(),
            "{label}"
        );
        assert_eq!(verdict.class, class, "{label}: {diagnostics:?}");
        // The run analysed stability under the threshold the labels use.
        match (&result.diag.stability, diagnostics.stability) {
            (Some(report), Stability::Analysed { .. }) => {
                assert_eq!(
                    report.threshold.to_bits(),
                    thresholds().stability.to_bits(),
                    "{label}"
                );
                assert!(report.converged, "{label}");
                // Every job here is in a minimal basis, where each class has
                // at most 48 rotations: diagonalized whole, a product per
                // start in one step, and the block says the eigenvalue is the
                // lowest there is and not the lowest found.
                let search = report
                    .search
                    .as_ref()
                    .unwrap_or_else(|| panic!("{label}: no search record"));
                assert!(search.exhaustive, "{label}: {search:?}");
                assert!(search.starts > 0 && search.products == search.starts);
                assert_eq!(search.roots_converged, search.roots, "{label}");
                assert_eq!(search.restarts, 0, "{label}");
            }
            (None, Stability::NotRun) => {
                assert_eq!(verdict.class == Class::Undiagnosed, warned.is_empty());
            }
            other => panic!("{label}: {other:?}"),
        }
        assert_eq!(
            matches!(diagnostics.mp2, Gap::NotRun),
            result.correlation.is_none(),
            "{label}"
        );
        raised.extend(warned);
    }
    // Each of the three was raised by some job above.
    assert_eq!(raised, WARNINGS.into_iter().collect::<BTreeSet<_>>());
}

/// **A job that correlates no pair of electrons raises no small-gap
/// warning**, so on it too the rule and the engine agree. Three real jobs:
///
/// - H2 with its one occupied orbital frozen. MP2 then sums over nothing: the
///   correlation energy is exactly zero and the result carries the schema's
///   placeholder denominator, `0.0`. The engine's warning compared that
///   placeholder with its threshold and fired.
/// - The hydrogen atom, one electron. Its same-spin sum does run, over the
///   single occupied orbital taken twice, every term of which vanishes by
///   antisymmetry: the correlation energy is zero, but a denominator is
///   recorded, `2(ε_a − ε_i)`, here far above the threshold.
/// - H2+ stretched to 12 Å, one electron again, where the same denominator is
///   `0.088` Ha: below the threshold. The warning fired on it, over a
///   correlation energy of zero, for as long as it read the recorded number;
///   a marker that only asked whether the loops had run fired on it too.
///
/// The engine now asks whether there was a pair to correlate, the result
/// says so in `correlation.no_pairs`, and the rule reads that marker: all
/// three are [`Gap::NoPairs`], and the recorded denominators are what they
/// were.
#[test]
fn a_job_that_correlates_no_pair_raises_no_small_gap_warning() {
    let ctx = Ctx::new();
    let run = |label: &str, job: serde_json::Value| {
        let spec = JobSpec::from_json(&job.to_string()).expect(label);
        let result = qemicore_workflow::execute(&ctx, &spec).expect(label);
        assert!(result.error.is_none(), "{label}: {:?}", result.error);
        assert!(
            !result
                .warnings
                .iter()
                .any(|warning| warning.code == "MP2_SMALL_GAP"),
            "{label}: {:?}",
            result.warnings
        );
        let correlation = result.correlation.clone().expect(label);
        assert!(correlation.no_pairs, "{label}");
        let energy = result.energy.correlation.expect(label);
        assert_eq!(energy.abs().to_bits(), 0.0_f64.to_bits(), "{label}");
        let diagnostics = Diagnostics::from_result(&result).expect(label);
        assert!(
            matches!(diagnostics.mp2, Gap::NoPairs),
            "{label}: {diagnostics:?}"
        );
        let verdict = classify(&diagnostics, &thresholds()).expect(label);
        assert_eq!(verdict.class, Class::Clean, "{label}: {diagnostics:?}");
        let search = result
            .diag
            .stability
            .as_ref()
            .and_then(|block| block.search.clone())
            .expect(label);
        (correlation.smallest_denominator, search)
    };
    // The search record of a job whose every class is diagonalized whole,
    // from its rotations counted by hand: a start, a product and a followed
    // root per rotation (no class here has more than four), nothing
    // restarted, and `supplied` spin-rotation generators.
    let whole = |rotations: u32, supplied: u32| StabilitySearch {
        starts: rotations,
        supplied_starts: supplied,
        roots: rotations,
        roots_converged: rotations,
        products: rotations,
        restarts: 0,
        exhaustive: true,
    };

    let (stored, search) = run(
        "H2, every occupied orbital frozen",
        serde_json::json!({
            "mol": {"geom": "2\n\nH 0 0 0\nH 0 0 0.74\n", "charge": 0, "mult": 1},
            "method": {"method": "MP2", "basis": "STO-3G", "frozen_core": 1}
        }),
    );
    assert_eq!(stored.to_bits(), 0.0_f64.to_bits());
    // One occupied and one virtual orbital: one rotation in each of the four
    // closed-shell classes.
    assert_eq!(search, whole(4, 0));

    let (stored, search) = run(
        "the hydrogen atom",
        serde_json::json!({
            "mol": {"geom": "1\n\nH 0 0 0\n", "charge": 0, "mult": 2},
            "method": {"method": "MP2", "basis": "6-31G"}
        }),
    );
    assert!(stored > 1.0, "{stored}");
    // Two functions, one alpha electron: one real and one imaginary rotation
    // of the alpha orbital, and two spin-flip ones onto the two beta
    // virtuals, started along the generator of the spin rotation.
    assert_eq!(search, whole(1 + 1 + 2, 1));

    let (stored, search) = run(
        "H2+ at 12 Angstrom",
        serde_json::json!({
            "mol": {"geom": "2\n\nH 0 0 0\nH 0 0 12.0\n", "charge": 1, "mult": 2},
            "method": {"method": "MP2", "basis": "6-31G"}
        }),
    );
    assert!(
        stored > 0.0 && stored < thresholds().small_gap,
        "the fixture's self-pair denominator is no longer below the threshold: {stored}"
    );
    // Four functions: three alpha virtuals, four beta ones.
    assert_eq!(search, whole(3 + 3 + 4, 1));

    // A pair is still a pair: the same molecule with its second electron
    // carries no marker, and its denominator is read as the gap it is.
    let spec = JobSpec::from_json(
        &serde_json::json!({
            "mol": {"geom": "2\n\nH 0 0 0\nH 0 0 0.74\n", "charge": 0, "mult": 1},
            "method": {"method": "MP2", "basis": "6-31G"}
        })
        .to_string(),
    )
    .expect("H2");
    let result = qemicore_workflow::execute(&ctx, &spec).expect("H2");
    let correlation = result.correlation.clone().expect("H2");
    assert!(!correlation.no_pairs);
    assert!(result.energy.correlation.expect("H2") < -1e-3);
    assert!(matches!(
        Diagnostics::from_result(&result).expect("H2").mp2,
        Gap::Smallest { denominator } if denominator.to_bits() == correlation.smallest_denominator.to_bits()
    ));
}

/// **A job's stability block says whether its eigenvalue is the lowest or the
/// lowest found.** Water in 6-31G* has five occupied and fourteen virtual
/// orbitals, seventy rotations in each of the four closed-shell classes: more
/// than the solver diagonalizes whole, so each class is a search that follows
/// four roots, and the block must not call the result exhaustive. In 6-31G
/// the same molecule has forty rotations a class and the block must say the
/// opposite, at exactly a product per rotation. The labels of this tool rest
/// on the first kind of block for all but the smallest species.
#[test]
fn a_searched_job_and_a_diagonalized_one_say_which_they_were() {
    let ctx = Ctx::new();
    let block = |basis: &str| {
        let spec = JobSpec::from_json(
            &serde_json::json!({
                "mol": {"geom": "3\n\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n",
                        "charge": 0, "mult": 1},
                "method": {"method": "HF", "basis": basis}
            })
            .to_string(),
        )
        .expect(basis);
        let result = qemicore_workflow::execute(&ctx, &spec).expect(basis);
        assert!(result.error.is_none(), "{basis}: {:?}", result.error);
        let block = result.diag.stability.expect(basis);
        assert!(block.converged, "{basis}");
        (
            block.lowest_eigenvalue.expect(basis),
            block.search.expect(basis),
        )
    };

    let (lowest, search) = block("6-31G*");
    assert!(lowest > 1e-6, "{lowest:e}");
    assert!(!search.exhaustive, "{search:?}");
    assert_eq!((search.roots, search.roots_converged), (16, 16));
    assert_eq!(search.supplied_starts, 0);
    // The dense vector and at least the sixteen softest rotations in each
    // class, and corrections on top of them.
    assert!(
        search.starts >= 4 * 17 && search.starts <= 4 * 48,
        "{search:?}"
    );
    assert!(search.products > search.starts, "{search:?}");

    let (lowest, search) = block("6-31G");
    assert!(lowest > 1e-6, "{lowest:e}");
    assert_eq!(
        search,
        StabilitySearch {
            starts: 160,
            supplied_starts: 0,
            roots: 16,
            roots_converged: 16,
            products: 160,
            restarts: 0,
            exhaustive: true,
        }
    );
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

/// **The labelling run reproduces the vendored measurement**, on the one
/// reaction cheap enough to run here: H2 and H at the reference rung, by the
/// request the tool measures with, give the first vendored atomization
/// residual within [`DRIFT`]. The whole set is held to the same bound before
/// the bundle is written; this keeps the bound from being about a run nobody
/// can repeat.
///
/// **And it reproduces the vendored evidence**, which the drift bound does
/// not reach: the total and the three diagnostics of each species run here
/// are the vendored bundle's record of it bit for bit. The records were
/// written by another build (optimised, six workers) and are reused from a
/// cache keyed by engine version and level alone, so nothing else holds a
/// recorded eigenvalue, `<S²>` or denominator to a calculation that can be
/// repeated. BH is run besides, so a flagged record is among them: its
/// eigenvalue is the restricted solution's spin instability.
#[test]
fn hydrogen_run_again_reproduces_its_vendored_residual() {
    if w4_11_absent() {
        return;
    }
    let (_, set) = set(&root()).expect("set");
    let (atomization, _) = sources(&root()).expect("sources");
    let ctx = Ctx::new().with_memory_limit(1 << 30);
    let (_, rule) = vendored_rule(&Ctx::new());
    let mut totals = BTreeMap::new();
    for (name, class) in [
        ("h2", Class::Clean),
        ("h", Class::Clean),
        ("bh", Class::Flagged),
    ] {
        let species = set
            .species
            .iter()
            .find(|species| species.name == name)
            .expect(name);
        let measured = measure(&ctx, species).expect(name);
        let verdict = classify(&measured.diagnostics, &thresholds()).expect(name);
        assert_eq!(verdict.class, class, "{name}: {measured:?}");
        let recorded = &rule.species[name];
        assert_eq!(
            measured.energy_hartree.to_bits(),
            recorded.energy_hartree.to_bits(),
            "{name}: {:e} run here, {:e} vendored",
            measured.energy_hartree,
            recorded.energy_hartree
        );
        // Serialized, a float is its shortest round-trip decimal: equal text
        // is equal bits, sign of zero included.
        assert_eq!(
            serde_json::to_string(&measured.diagnostics).expect("json"),
            serde_json::to_string(&recorded.diagnostics).expect("json"),
            "{name}"
        );
        assert_eq!(recorded.class, class, "{name}");
        totals.insert(name.to_owned(), measured.energy_hartree);
    }
    assert_eq!(rule.species["bh"].reasons, [Reason::ScfUnstable]);
    let reaction = &set.reactions[0];
    assert_eq!(reaction.systems, ["h2", "h"]);
    assert_eq!(atomization.reactions[0], "W4-11 #1 h2 h");
    let computed = super::super::atomization_energy(reaction, &totals).expect("energy");
    let residual = computed - Energy::kcal_per_mol(reaction.reference_kcal_mol).as_hartree();
    let vendored = atomization.models.values().next().expect("model").residuals[0];
    assert!(
        (residual - vendored).abs() <= DRIFT,
        "{residual:e} against {vendored:e}"
    );
}

/// A directory the tool takes for a workspace root, holding copies of the set
/// and the two calibrations and nothing else of the checkout.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "qemicore-reference-classes-preflight-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("data/benchmarks")).expect("scratch");
        for file in [SET, ATOMIZATION_OUTPUT, HYDROGENATION_OUTPUT] {
            std::fs::copy(root().join(file), dir.join(file)).expect(file);
        }
        Self(dir)
    }

    /// Every file under the root, by path from it.
    fn listing(&self) -> Vec<String> {
        fn walk(dir: &Path, root: &Path, found: &mut Vec<String>) {
            for entry in std::fs::read_dir(dir).expect("listing") {
                let path = entry.expect("entry").path();
                if path.is_dir() {
                    walk(&path, root, found);
                } else {
                    found.push(
                        path.strip_prefix(root)
                            .expect("under the root")
                            .display()
                            .to_string(),
                    );
                }
            }
        }
        let mut found = Vec::new();
        walk(&self.0, &self.0, &mut found);
        found.sort();
        found
    }

    /// Rewrite one of the JSON files through `change`.
    fn edit(&self, file: &str, change: impl FnOnce(&mut serde_json::Value)) {
        let path = self.0.join(file);
        let mut document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).expect(file)).expect(file);
        change(&mut document);
        std::fs::write(path, serde_json::to_string(&document).expect(file)).expect(file);
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// **What a full run writes from is tried before its first species.** The run
/// takes minutes, and each of these was once refused only after it. No
/// species runs in this test: [`preflight`] runs none, and each refusal below
/// is one `run` meets before its loop. A root it accepts is left exactly as it
/// was: the probe beside the output is gone, the output is not created, and
/// there is no cache.
#[test]
fn what_a_full_run_writes_from_is_tried_before_any_species() {
    if w4_11_absent() {
        return;
    }
    let complete = Scratch::new();
    let (_, whole) = set(&complete.0).expect("set");
    let before = complete.listing();
    assert_eq!(before.len(), 3, "{before:?}");
    preflight(&complete.0, &whole).expect("a complete root");
    assert_eq!(complete.listing(), before);

    let refusal = |scratch: &Scratch| -> String {
        let (_, set) = set(&scratch.0).expect("set");
        let listed = scratch.listing();
        let error = preflight(&scratch.0, &set).expect_err("refused");
        // Refused, and nothing made on the way.
        assert_eq!(scratch.listing(), listed, "{error}");
        error.to_string()
    };
    // Either calibration missing.
    for file in [ATOMIZATION_OUTPUT, HYDROGENATION_OUTPUT] {
        let scratch = Scratch::new();
        std::fs::remove_file(scratch.0.join(file)).expect(file);
        let error = refusal(&scratch);
        assert!(error.contains(file), "{file}: {error}");
    }
    // One measured by another engine version.
    let scratch = Scratch::new();
    scratch.edit(HYDROGENATION_OUTPUT, |document| {
        document["engine"] = "0.0.0-other".into();
    });
    let error = refusal(&scratch);
    assert!(
        error.contains(HYDROGENATION_OUTPUT) && error.contains("re-run"),
        "{error}"
    );
    // One whose observations are not the set's, name for name.
    for file in [ATOMIZATION_OUTPUT, HYDROGENATION_OUTPUT] {
        let scratch = Scratch::new();
        scratch.edit(file, |document| {
            document["reactions"][0] = "W4-11 #1 d2 d".into();
        });
        let error = refusal(&scratch);
        assert!(
            error.contains(file) && error.contains("name for name"),
            "{file}: {error}"
        );
    }
    // A set that lost a reaction: the observations this build derives from
    // it are no longer the calibration's.
    let scratch = Scratch::new();
    scratch.edit(SET, |document| {
        let reactions = document["reactions"].as_array_mut().expect("reactions");
        reactions.pop();
    });
    let error = refusal(&scratch);
    assert!(error.contains("name for name"), "{error}");

    // The output's directory: one that is not there, and, where the platform
    // has permissions to take away, one that cannot be written to.
    let nowhere = complete.0.join("data/nowhere").join("out.json");
    let error = writable_beside(&nowhere).expect_err("no directory");
    assert!(error.to_string().contains("no species was run"), "{error}");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let scratch = Scratch::new();
        let directory = scratch.0.join("data/benchmarks");
        let listed = scratch.listing();
        let (_, set) = set(&scratch.0).expect("set");
        std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o555))
            .expect("read-only");
        let outcome = preflight(&scratch.0, &set);
        std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o755))
            .expect("writable again");
        // A superuser writes where the mode says nobody may; then there is
        // nothing to refuse and nothing left behind either.
        if let Err(error) = outcome {
            assert!(error.to_string().contains("no species was run"), "{error}");
            assert!(error.to_string().contains(OUTPUT), "{error}");
        }
        assert_eq!(scratch.listing(), listed);
    }
    assert_eq!(complete.listing(), before);
}

#[test]
fn a_recomputed_residual_is_held_to_the_vendored_one_within_the_drift_bound() {
    let residuals = vec![
        0.01, -0.02, 0.03, 0.0, 0.005, -0.01, 0.02, 0.001, -0.002, 0.004,
    ];
    let names: Vec<String> = (0..residuals.len()).map(|i| format!("obs {i}")).collect();
    let model =
        ErrorModel::fit("MP2", "test", "fixture", "energy", residuals.clone(), 0.5).expect("model");
    let vendored = Calibration {
        schema: crate::SCHEMA.into(),
        engine: env!("CARGO_PKG_VERSION").into(),
        reference: "fixture".into(),
        reference_note: "Synthetic".into(),
        reactions: names.clone(),
        models: BTreeMap::from([(Calibration::key("MP2", "test"), model)]),
    };
    let recomputed = |shift: f64, at: usize| -> Vec<(String, f64)> {
        names
            .iter()
            .zip(&residuals)
            .enumerate()
            .map(|(index, (name, residual))| {
                (
                    name.clone(),
                    if index == at {
                        residual + shift
                    } else {
                        *residual
                    },
                )
            })
            .collect()
    };
    assert_eq!(
        held_to_residuals("f.json", &vendored, &recomputed(0.0, 0))
            .expect("same")
            .to_bits(),
        0.0_f64.to_bits()
    );
    let largest = held_to_residuals("f.json", &vendored, &recomputed(5e-8, 3)).expect("inside");
    assert!((largest - 5e-8).abs() < 1e-15, "{largest:e}");
    for (shift, at) in [(2e-7, 0), (-2e-7, 9), (1.0, 4), (f64::NAN, 2)] {
        let error = held_to_residuals("f.json", &vendored, &recomputed(shift, at))
            .expect_err("beyond the bound");
        assert!(error.to_string().contains("nothing is written"), "{error}");
        assert!(error.to_string().contains(&format!("obs {at}")), "{error}");
    }
    // One residual short.
    assert!(held_to_residuals("f.json", &vendored, &recomputed(0.0, 0)[1..]).is_err());
}

/// The vendored bundle, replayed, and the rule it records.
fn vendored_rule(ctx: &Ctx) -> (String, NativeReferenceFlags) {
    let text = std::fs::read_to_string(root().join(OUTPUT)).expect("vendored file");
    let rule = vendored(ctx, &root(), &text)
        .expect("replay")
        .rule()
        .clone();
    (text, rule)
}

/// **The vendored file is what this tool derives today**, byte for byte, from
/// the diagnostics it records, the set and the two calibrations as vendored.
/// A residual, a formula, a threshold or either rule changing without the
/// file being re-derived fails here.
#[test]
fn the_vendored_reference_class_models_are_what_this_tool_derives() {
    if w4_11_absent() {
        return;
    }
    let ctx = Ctx::new();
    let (text, rule) = vendored_rule(&ctx);
    assert_eq!(rule.thresholds, thresholds());
    let derived = bundle(&ctx, &root(), 0.9, rule).expect("derive");
    assert_eq!(text, derived.bundle.to_json().expect("json") + "\n");
    // The totals the file records reproduce both vendored calibrations.
    assert!(derived.drift.iter().all(|drift| *drift <= DRIFT));
    drop(derived);
    assert_eq!(ctx.memory().used(), 0);
}

/// A recorded total that no longer reproduces a vendored residual is refused
/// before any model is fitted; so are thresholds that are not the engine's
/// and a species the set does not have.
#[test]
fn a_bundle_is_not_derived_from_drifted_totals_or_other_thresholds() {
    if w4_11_absent() {
        return;
    }
    let ctx = Ctx::new();
    let (_, rule) = vendored_rule(&ctx);
    let mut drifted = rule.clone();
    drifted
        .species
        .get_mut("h2o")
        .expect("water")
        .energy_hartree += 1e-6;
    let error = bundle(&ctx, &root(), 0.9, drifted)
        .map(|_| ())
        .expect_err("drift");
    assert!(error.to_string().contains("nothing is written"), "{error}");
    // Half the bound on one species is inside it, for a reaction it enters once.
    let mut inside = rule.clone();
    inside
        .species
        .get_mut("acetaldehyde")
        .expect("acetaldehyde")
        .energy_hartree += 4e-8;
    let derived = bundle(&ctx, &root(), 0.9, inside).expect("inside the bound");
    assert!(derived.drift.iter().all(|drift| *drift <= DRIFT));
    assert!(derived.drift.iter().any(|drift| *drift > 1e-8));
    drop(derived);

    let other = NativeReferenceFlags::new(
        Thresholds {
            spin_excess: 0.2,
            ..thresholds()
        },
        rule.species
            .iter()
            .map(|(name, record)| (name.clone(), record.energy_hartree, record.diagnostics)),
    )
    .expect("another rule");
    let error = bundle(&ctx, &root(), 0.9, other)
        .map(|_| ())
        .expect_err("thresholds");
    assert!(error.to_string().contains("were decided under"), "{error}");

    let mut foreign = rule.clone();
    let record = foreign.species["h2o"].clone();
    foreign.species.insert("not-a-species".into(), record);
    let error = bundle(&ctx, &root(), 0.9, foreign)
        .map(|_| ())
        .expect_err("foreign");
    assert!(error.to_string().contains("not a species"), "{error}");
    let mut short = rule;
    short.species.remove("acetaldehyde");
    assert!(bundle(&ctx, &root(), 0.9, short).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

/// The thresholds are the engine's own constants, and the spin-class file
/// this slice generalised the machinery under is the one that was vendored
/// before it: the same bytes, by content hash.
#[test]
fn the_thresholds_are_the_engines_and_the_spin_class_file_is_untouched() {
    let thresholds = thresholds();
    assert_eq!(
        thresholds.stability.to_bits(),
        qemicore_scf::stability::DEFAULT_THRESHOLD.to_bits()
    );
    assert_eq!(
        thresholds.small_gap.to_bits(),
        qemicore_corr::mp2::SMALL_GAP.to_bits()
    );
    assert_eq!(thresholds.spin_excess.to_bits(), 0.1_f64.to_bits());
    let spin = std::fs::read(root().join(super::super::classes::OUTPUT)).expect("spin classes");
    assert_eq!(blake3::hash(&spin).to_hex().as_str(), SPIN_CLASSES_BLAKE3);
}

/// BLAKE3 of `data/benchmarks/w4-11-spin-classes.json`, taken from the file
/// as it stood (written 2026-10-11) when the class machinery was made generic
/// over its rule on 2026-10-12. The file is not rewritten by this module.
const SPIN_CLASSES_BLAKE3: &str =
    "3014f5822c9b200e2f50c15983b3f633b7d1f0b916eb5d774e2c6e26d79f2b67";
