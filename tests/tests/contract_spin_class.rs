//! The accuracy contract's reference figure by spin class, end to end.
//!
//! The reference rung's error against W4-11 is a held-out model keyed by the
//! job's multiplicity. These tests recompute every vendored class model from
//! the three vendored W4-11 files with their own arithmetic, and then hold
//! real jobs to those figures: a closed-shell job carries the closed-shell
//! model, an open-shell job the open-shell one, the class is settled before
//! anything runs, and no job's identity moves.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{CalibrationStatus, ConfidenceBasis, ErrorTerm};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, ContractInfo, Status};
use qemicore::common::units::Energy;
use qemicore::workflow;
use qemicore::workflow::contract::classes::{ATOMIZATION, FILE, HYDROGENATION};
use qemicore::workflow::contract::{
    JobClass, LADDER, Row, SpinClass, effective_error, effective_error_for, effective_error_in,
    envelope, reference_rung,
};

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\n";
const HYDROXYL: &str = "O 0 0 0\nH 0 0 0.97\n";

fn vendored(file: &str) -> serde_json::Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join(file);
    serde_json::from_str(&std::fs::read_to_string(path).expect("vendored file")).expect("json")
}

fn contracted(geom: &str, mult: u32, target: &str) -> JobSpec {
    JobSpec::from_json(
        &serde_json::json!({
            "mol": {"geom": geom, "mult": mult},
            "task": {"target": target}
        })
        .to_string(),
    )
    .expect("job")
}

fn pinned(geom: &str, mult: u32, method: &str, basis: &str) -> JobSpec {
    JobSpec::from_json(
        &serde_json::json!({
            "mol": {"geom": geom, "mult": mult},
            "method": {"method": method, "basis": basis}
        })
        .to_string(),
    )
    .expect("job")
}

fn run(spec: &JobSpec) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("execute");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    result
}

fn planned(spec: &JobSpec) -> (String, ContractInfo) {
    let document = workflow::plan(spec, u64::MAX).expect("plan");
    let contract = document.plan.contract.expect("a contracted plan");
    (document.plan.level, contract)
}

/// One population's held-out model, computed here.
#[derive(Debug)]
struct Fit {
    members: usize,
    training: Vec<String>,
    calibration: Vec<String>,
    validation: Vec<String>,
    calibration_groups: usize,
    median: f64,
    half_width: f64,
    covered: usize,
}

impl Fit {
    /// The two deviations a term carries, each floored at zero.
    fn deviations(&self) -> (f64, f64) {
        (
            (self.median + self.half_width).max(0.0),
            (self.half_width - self.median).max(0.0),
        )
    }

    fn width(&self) -> f64 {
        let (minus, plus) = self.deviations();
        minus.max(plus)
    }
}

/// Multiplicity and formula of every W4-11 species, from the set.
fn species() -> BTreeMap<String, (u64, String)> {
    use std::fmt::Write;
    vendored("data/benchmarks/w4-11.json")["species"]
        .as_array()
        .expect("species")
        .iter()
        .map(|species| {
            let mut counts = BTreeMap::new();
            for line in species["xyz"].as_str().expect("xyz").lines().skip(2) {
                if let Some(element) = line.split_whitespace().next() {
                    *counts
                        .entry(element.to_ascii_uppercase())
                        .or_insert(0_usize) += 1;
                }
            }
            let formula = counts
                .into_iter()
                .fold(String::new(), |mut label, (element, count)| {
                    write!(label, "{element}{count}").expect("write");
                    label
                });
            (
                species["name"].as_str().expect("name").to_owned(),
                (
                    species["multiplicity"].as_u64().expect("multiplicity"),
                    formula,
                ),
            )
        })
        .collect()
}

/// The substrate an observation is about, read from its name:
/// "W4-11 #40 acetaldehyde c o h" or
/// "W4-11 hydrogenation: acetaldehyde + 3 h2 -> 2 ch4 + 1 h2o".
fn substrate(name: &str) -> &str {
    match name.split_once(": ") {
        Some((_, reaction)) => reaction.split(" + ").next().expect("a substrate"),
        None => name.split_whitespace().nth(2).expect("a substrate"),
    }
}

/// The held-out model of the observations `keep` admits: formulas sorted
/// bytewise and dealt one to training, three to calibration, one to
/// validation; the training median; the largest calibration score per
/// formula; and the rank for the binary 0.9, which lies just above 9/10, so
/// that it is `floor(9 (G + 1) / 10) + 1` over `G` groups.
fn fit(
    file: &str,
    species: &BTreeMap<String, (u64, String)>,
    keep: impl Fn(u64, &str) -> bool,
) -> Fit {
    let source = vendored(file);
    let model = &source["models"]["MP2/cc-pV[DT]Z"];
    assert_eq!(model["coverage"], 0.9);
    let rows: Vec<(String, &str, f64)> = source["reactions"]
        .as_array()
        .expect("reactions")
        .iter()
        .zip(model["residuals"].as_array().expect("residuals"))
        .map(|(name, residual)| {
            let name = name.as_str().expect("name").to_owned();
            let (multiplicity, formula) = &species[substrate(&name)];
            (
                name,
                formula.as_str(),
                residual.as_f64().expect("residual"),
                *multiplicity,
            )
        })
        .filter(|row| keep(row.3, row.1))
        .map(|row| (row.0, row.1, row.2))
        .collect();
    let mut formulas: Vec<&str> = rows.iter().map(|row| row.1).collect();
    formulas.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    formulas.dedup();
    let part = |formula: &str| {
        formulas
            .iter()
            .position(|other| *other == formula)
            .expect("a formula")
            % 5
    };
    let names = |wanted: &dyn Fn(usize) -> bool| -> Vec<String> {
        rows.iter()
            .filter(|row| wanted(part(row.1)))
            .map(|row| row.0.clone())
            .collect()
    };
    let mut training: Vec<f64> = rows
        .iter()
        .filter(|row| part(row.1) == 0)
        .map(|row| row.2)
        .collect();
    training.sort_by(f64::total_cmp);
    let middle = training.len() / 2;
    let median = if training.len() % 2 == 1 {
        training[middle]
    } else {
        training[middle - 1].midpoint(training[middle])
    };
    let mut largest: BTreeMap<&str, f64> = BTreeMap::new();
    for row in rows.iter().filter(|row| (1..=3).contains(&part(row.1))) {
        let entry = largest.entry(row.1).or_insert(0.0);
        *entry = entry.max((row.2 - median).abs());
    }
    let mut scores: Vec<f64> = largest.values().copied().collect();
    scores.sort_by(f64::total_cmp);
    let rank = 9 * (scores.len() + 1) / 10 + 1;
    assert!(rank <= scores.len(), "{file}: too few calibration groups");
    let half_width = scores[rank - 1];
    Fit {
        members: rows.len(),
        training: names(&|slot| slot == 0),
        calibration: names(&|slot| (1..=3).contains(&slot)),
        validation: names(&|slot| slot == 4),
        calibration_groups: scores.len(),
        median,
        half_width,
        covered: rows
            .iter()
            .filter(|row| part(row.1) == 4 && (row.2 - median).abs() <= half_width)
            .count(),
    }
}

/// Whether a formula as [`species`] writes one — `C2H4O1`, `AL1CL3` — names
/// an element from sodium to argon. W4-11 holds nothing heavier.
fn second_row(formula: &str) -> bool {
    formula
        .split(|c: char| c.is_ascii_digit())
        .any(|element| ["NA", "MG", "AL", "SI", "P", "S", "CL", "AR"].contains(&element))
}

fn keeps(class: &str) -> fn(u64, &str) -> bool {
    match class {
        "closed_shell" => |multiplicity, _| multiplicity == 1,
        "open_shell" => |multiplicity, _| multiplicity != 1,
        "closed_first_row" => |multiplicity, formula| multiplicity == 1 && !second_row(formula),
        "closed_second_row" => |multiplicity, formula| multiplicity == 1 && second_row(formula),
        _ => |_, _| true,
    }
}

/// How a job's class model records itself on the term: the reader's marker,
/// its file, and the words that say how the class was decided.
struct Recorded<'a> {
    marker: &'a str,
    file: &'a str,
    label: &'a str,
    decided: &'a str,
    /// What the estimator's record of the population says.
    system: &'a str,
}

const SPIN_MARKER: &str = "spin-class model";
const ROW_MARKER: &str = "row-class model";
const ROW_FILE: &str = workflow::contract::rows::REFERENCE_FILE;
const SULFIDE: &str = "S 0 0 0\nH 0 0.96 0.92\nH 0 -0.96 0.92\n";
const SECOND: JobClass = JobClass {
    spin: Some(SpinClass::ClosedShell),
    row: Some(Row::SecondRow),
};

const FIRST: JobClass = JobClass {
    spin: Some(SpinClass::ClosedShell),
    row: Some(Row::FirstRow),
};

fn strings(value: &serde_json::Value) -> Vec<String> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|name| name.as_str().expect("string").to_owned())
        .collect()
}

const QUANTITIES: [(&str, &str); 2] = [
    (
        HYDROGENATION,
        "data/benchmarks/w4-11-hydrogenation-calibration.json",
    ),
    (ATOMIZATION, "data/benchmarks/w4-11-calibration.json"),
];

/// Whether the W4-11 set is absent. It is fetched, not redistributed with the
/// repository (`tools/calibrate/fetch-w4-11.py`), so a test that needs it
/// returns early, with a note, where it is missing.
fn w4_11_absent() -> bool {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../data/benchmarks/w4-11.json");
    let absent = !std::path::Path::new(path).is_file();
    if absent {
        eprintln!("skipped: {path} is absent; python3 tools/calibrate/fetch-w4-11.py fetches it");
    }
    absent
}

/// **The vendored class models are the set's labels and held-out fits.**
/// Every label is the multiplicity `w4-11.json` declares for the species the
/// observation names; every partition is the sorted-formula deal; every
/// recorded median, half-width and validation count is what the arithmetic
/// above gives from the vendored residuals; and the two classes together are
/// those residuals, each once.
#[test]
fn the_vendored_class_models_are_independent_held_out_fits_of_the_vendored_residuals() {
    if w4_11_absent() {
        return;
    }
    let bundle = vendored(FILE);
    assert_eq!(bundle["schema"], "class-calibration/1");
    assert_eq!(bundle["coverage_verified"], false);
    assert_eq!(bundle["rule"], "substrate-multiplicity/1");
    assert_eq!(bundle["partition"], "formula-round-robin-1-3-1/1");
    assert_eq!(bundle["coverage"], 0.9);
    assert_eq!(bundle["engine"], env!("CARGO_PKG_VERSION"));
    // The set the labels came from is the set the geometry envelope was
    // derived from: one file, hashed twice by two commands.
    assert_eq!(
        bundle["provenance"]["population_blake3"],
        envelope::population(envelope::W4_11)
            .expect("envelope")
            .source_blake3
            .as_str()
    );
    // No residual lives in the bundle.
    assert!(
        !serde_json::to_string(&bundle)
            .expect("text")
            .contains("\"residuals\"")
    );
    let species = species();
    for (quantity, file) in QUANTITIES {
        let record = &bundle["quantities"][quantity];
        assert_eq!(record["source_file"], file);
        let source = vendored(file);
        let reactions = strings(&source["reactions"]);
        let members = record["members"].as_array().expect("members");
        assert_eq!(members.len(), reactions.len());
        for (member, name) in members.iter().zip(&reactions) {
            let (multiplicity, formula) = &species[substrate(name)];
            assert_eq!(member["observation"], name.as_str());
            assert_eq!(member["substrate"], substrate(name));
            assert_eq!(member["multiplicity"], *multiplicity);
            assert_eq!(member["formula"], formula.as_str());
            let label = if *multiplicity == 1 {
                "closed_shell"
            } else {
                "open_shell"
            };
            assert_eq!(member["class"], label, "{name}");
        }
        let mut seen = BTreeSet::new();
        for class in ["closed_shell", "open_shell", "pooled"] {
            let recorded = &record["classes"][class];
            assert_eq!(recorded["status"], "supported", "{quantity} {class}");
            let expected = fit(file, &species, keeps(class));
            assert_eq!(recorded["members"], expected.members);
            let plan = &recorded["plan"];
            assert_eq!(plan["unit"], "group");
            assert_eq!(plan["dataset"], file);
            assert_eq!(strings(&plan["training"]), expected.training);
            assert_eq!(strings(&plan["calibration"]), expected.calibration);
            assert_eq!(strings(&plan["validation"]), expected.validation);
            let model = &recorded["models"]["MP2/cc-pV[DT]Z"];
            assert_eq!(
                model["median"].as_f64().expect("median").to_bits(),
                expected.median.to_bits(),
                "{quantity} {class}"
            );
            assert_eq!(
                model["half_width"].as_f64().expect("half-width").to_bits(),
                expected.half_width.to_bits(),
                "{quantity} {class}"
            );
            assert_eq!(model["covered_count"], expected.covered);
            assert_eq!(
                model["groups"]["calibration_groups"],
                expected.calibration_groups
            );
            if class != "pooled" {
                for part in [
                    &expected.training,
                    &expected.calibration,
                    &expected.validation,
                ] {
                    for name in part {
                        assert!(seen.insert(name.clone()), "{name} is in two classes");
                    }
                }
            }
        }
        assert_eq!(seen, reactions.iter().cloned().collect::<BTreeSet<_>>());
    }
}

/// **The figures a contract is selected on are those fits**, for each class:
/// the reference rung's claim is the width the arithmetic above gives, and
/// with no job in hand it is the pooled one.
#[test]
fn the_reference_rung_claims_the_recomputed_width_of_each_class() {
    if w4_11_absent() {
        return;
    }
    let species = species();
    let top = reference_rung();
    for (class, key) in [
        (Some(SpinClass::ClosedShell), "closed_shell"),
        (Some(SpinClass::OpenShell), "open_shell"),
        (None, "pooled"),
    ] {
        let expected = fit(QUANTITIES[0].1, &species, keeps(key));
        let claimed = effective_error_for(top, class);
        assert!(
            (claimed - expected.width()).abs() <= 1e-15,
            "{key}: {claimed:e} against {:e}",
            expected.width()
        );
    }
    assert_eq!(
        effective_error(top).to_bits(),
        effective_error_for(top, None).to_bits()
    );
    // A closed-shell job with a row class: the recomputed width of the
    // closed-shell substrates of that row, 65 and 26 of the 91.
    for (class, key, members) in [
        (FIRST, "closed_first_row", 65),
        (SECOND, "closed_second_row", 26),
    ] {
        let expected = fit(QUANTITIES[0].1, &species, keeps(key));
        assert_eq!(expected.members, members, "{key}");
        let claimed = effective_error_in(top, class);
        assert!(
            (claimed - expected.width()).abs() <= 1e-15,
            "{key}: {claimed:e} against {:e}",
            expected.width()
        );
    }
}

/// What a contract term must be for a job, whatever its class.
fn held_to(term: &ErrorTerm, expected: &Fit, recorded: &Recorded<'_>) {
    let Recorded {
        marker,
        file,
        label,
        decided,
        system,
    } = *recorded;
    let (minus, plus) = expected.deviations();
    assert!(
        (term.minus - minus).abs() <= 1e-15,
        "{} {minus}",
        term.minus
    );
    assert!((term.plus - plus).abs() <= 1e-15, "{} {plus}", term.plus);
    // A transferred benchmark width is a heuristic with no coverage.
    assert_eq!(term.basis, ConfidenceBasis::Heuristic);
    assert_eq!(term.coverage, None);
    let info = term.calibration.as_ref().expect("provenance");
    assert_eq!(info.status, CalibrationStatus::Unverified);
    assert_eq!(info.reference, "W4-11");
    assert_eq!(info.quantity, HYDROGENATION);
    assert_eq!(info.sample_count, expected.calibration_groups);
    assert_eq!(info.nominal_coverage.to_bits(), 0.9_f64.to_bits());
    let artifact = info.split_artifact.as_ref().expect("held-out evidence");
    assert_eq!(artifact.training_count, expected.training.len());
    assert_eq!(artifact.calibration_count, expected.calibration.len());
    assert_eq!(artifact.validation_count, expected.validation.len());
    assert_eq!(artifact.covered_count, expected.covered);
    assert_eq!(artifact.source_plan_hash.len(), 64);
    let record = info.estimator.as_ref().expect("estimator record");
    assert_eq!(record.implementation, "native-group-split-conformal/1");
    assert!(
        record.system_class.contains(system),
        "{}",
        record.system_class
    );
    let class_record = info
        .reasons
        .iter()
        .find(|reason| reason.starts_with(marker))
        .expect("the class record");
    for part in [
        decided,
        &format!("the held-out {label} model"),
        "is applied",
        "does not establish single-reference character",
        file,
    ] {
        assert!(class_record.contains(part), "{part}: {class_record}");
    }
    assert!(
        info.reasons
            .iter()
            .any(|reason| reason.starts_with("bonded-distance screen")),
        "the geometry screen still records itself: {:?}",
        info.reasons
    );
}

/// **A closed-shell job carries the closed-shell model**, the same before
/// the run as after it, and is the calculation it would be if its level had
/// been pinned.
#[test]
fn a_closed_shell_job_carries_the_closed_shell_model_and_keeps_its_identity() {
    if w4_11_absent() {
        return;
    }
    let species = species();
    let first = fit(QUANTITIES[0].1, &species, keeps("closed_first_row"));
    let second = fit(QUANTITIES[0].1, &species, keeps("closed_second_row"));

    // Closed-shell water, of the first row: the reference term is that row
    // class's model. 45 kcal/mol buys the cheapest rung.
    let water = contracted(WATER, 1, "45 kcal/mol");
    let (level, before) = planned(&water);
    assert_eq!(level, "RHF/6-31G");
    held_to(
        before.reference.as_ref().expect("reference term"),
        &first,
        &Recorded {
            marker: ROW_MARKER,
            file: ROW_FILE,
            label: "first-row",
            decided: "every element of the job is hydrogen to neon",
            system: "closed-shell substrates of hydrogen to neon",
        },
    );
    // Hydrogen sulfide, of the second row: the wider model of its own class,
    // decided before anything runs.
    let (_, sulfide) = planned(&contracted(SULFIDE, 1, "80 kcal/mol"));
    held_to(
        sulfide.reference.as_ref().expect("reference term"),
        &second,
        &Recorded {
            marker: ROW_MARKER,
            file: ROW_FILE,
            label: "second-row",
            decided: "the job's heaviest element is sodium to argon",
            system: "closed-shell substrates whose heaviest element is sodium to argon",
        },
    );
    assert!(second.width() > 2.0 * first.width());
    assert!(!before.coverage_verified);
    let result = run(&water);
    assert_eq!(result.plan.level, level);
    let after = result.plan.contract.clone().expect("contract");
    // Decided before the run: nothing the run produced moved a term.
    assert_eq!(after.level, before.level);
    assert_eq!(after.reference, before.reference);
    assert!(!after.coverage_verified);
    assert!(
        result.plan.rationale.contains("held-out first-row model"),
        "{}",
        result.plan.rationale
    );
    assert!(
        result
            .plan
            .rationale
            .contains("on 65 hydrogenation energies of closed-shell species of hydrogen to neon"),
        "{}",
        result.plan.rationale
    );
    assert!(
        result.plan.rationale.contains("no coverage is certified"),
        "{}",
        result.plan.rationale
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|warning| warning.code == "CALIBRATION_UNVERIFIED"),
        "{:?}",
        result.warnings
    );
    // The lower rung's own term stays the same-sample ladder band.
    let level_info = after.level.calibration.as_ref().expect("level record");
    assert!(level_info.split_artifact.is_none());
    assert_eq!(
        level_info.dataset.as_deref(),
        Some("data/benchmarks/ladder-reactions.json")
    );
    let same = run(&pinned(WATER, 1, "RHF", "6-31G"));
    assert_eq!(result.run.id, same.run.id, "the contract chooses a job");
    assert_eq!(result.energy.total.to_bits(), same.energy.total.to_bits());
    assert!(same.plan.contract.is_none());
}

/// **An open-shell job carries the open-shell model**, decided before the
/// run like the closed-shell one, and keeps its identity too. Below the top
/// rung its level's band is the closed-shell one, out of domain and said so.
#[test]
fn an_open_shell_job_carries_the_open_shell_model_and_keeps_its_identity() {
    if w4_11_absent() {
        return;
    }
    let open = fit(QUANTITIES[0].1, &species(), keeps("open_shell"));

    // The hydroxyl radical. The restricted rungs are not its to run; 60
    // kcal/mol buys MP2/cc-pVDZ on the open-shell figure.
    // The job is the documented example, doc/examples/contract-spin-class.json.
    let radical = JobSpec::from_json(include_str!("../../doc/examples/contract-spin-class.json"))
        .expect("example");
    assert_eq!(radical, contracted(HYDROXYL, 2, "60 kcal/mol"));
    let (level, before) = planned(&radical);
    assert_eq!(level, "MP2/cc-pVDZ");
    held_to(
        before.reference.as_ref().expect("reference term"),
        &open,
        &Recorded {
            marker: SPIN_MARKER,
            file: FILE,
            label: "open-shell",
            decided: "mol.mult is above 1",
            system: "open-shell",
        },
    );
    let result = run(&radical);
    assert_eq!(result.plan.level, level);
    let after = result.plan.contract.clone().expect("contract");
    assert_eq!(after.reference, before.reference);
    assert!(!after.coverage_verified);
    assert!(
        result
            .plan
            .rationale
            .contains("on 35 hydrogenation energies of open-shell species"),
        "{}",
        result.plan.rationale
    );
    // The level's own band against the reference was measured on
    // closed-shell reactions only: same width as water would get, out of
    // domain for the radical, and the rationale and a warning say so.
    let band = &after.level;
    assert_eq!(band.basis, ConfidenceBasis::Heuristic);
    let info = band.calibration.as_ref().expect("level record");
    assert_eq!(info.status, CalibrationStatus::OutOfDomain);
    assert!(info.split_artifact.is_none());
    assert!(
        info.reasons.iter().any(|reason| {
            reason.starts_with("spin-class model")
                && reason.contains("measured on closed-shell reactions only")
        }),
        "{:?}",
        info.reasons
    );
    let (_, closed_shell) = planned(&contracted(WATER, 1, "29 kcal/mol"));
    assert_eq!(closed_shell.level.minus.to_bits(), band.minus.to_bits());
    assert_eq!(closed_shell.level.plus.to_bits(), band.plus.to_bits());
    assert_eq!(
        closed_shell
            .level
            .calibration
            .as_ref()
            .expect("level record")
            .status,
        CalibrationStatus::Unverified
    );
    assert!(
        result.plan.rationale.contains(
            "job applicability is out of domain (the job is open-shell and the level's band"
        ),
        "{}",
        result.plan.rationale
    );
    assert!(
        result
            .warnings
            .iter()
            .any(|warning| warning.code == "CALIBRATION_OUT_OF_DOMAIN"),
        "{:?}",
        result.warnings
    );
    let same = run(&pinned(HYDROXYL, 2, "MP2", "cc-pVDZ"));
    assert_eq!(result.run.id, same.run.id);
    assert_eq!(result.energy.total.to_bits(), same.energy.total.to_bits());
}

/// **The class moves what a target buys, in both directions**, and never
/// below what the class's own model supports: chemical accuracy is refused
/// for both.
#[test]
fn the_class_moves_what_a_target_buys_in_both_directions() {
    if w4_11_absent() {
        return;
    }
    let kcal = |hartree: f64| Energy::hartree(hartree).as_kcal_per_mol();
    let species = species();
    let file = QUANTITIES[0].1;
    let closed = fit(file, &species, keeps("closed_shell")).width();
    let open = fit(file, &species, keeps("open_shell")).width();
    let pooled = fit(file, &species, keeps("pooled")).width();
    // As measured: the closed-shell figure is the narrowest and the
    // open-shell one the widest.
    assert!(closed < pooled && pooled < open);
    assert!((kcal(closed) - 11.27).abs() < 0.01, "{}", kcal(closed));
    assert!((kcal(open) - 38.26).abs() < 0.01, "{}", kcal(open));
    assert!((kcal(pooled) - 16.13).abs() < 0.01, "{}", kcal(pooled));
    // A closed shell's figure is its row's: water's is the first-row one,
    // narrower than the closed-shell pooled, hydrogen sulfide's the
    // second-row one, wider.
    let first = fit(file, &species, keeps("closed_first_row")).width();
    let second = fit(file, &species, keeps("closed_second_row")).width();
    assert!(first < closed && closed < second && second < open);
    assert!((kcal(first) - 10.29).abs() < 0.01, "{}", kcal(first));
    assert!((kcal(second) - 23.38).abs() < 0.01, "{}", kcal(second));
    // Between the pooled closed-shell figure and its own, hydrogen sulfide
    // no longer gets the reference rung, which its class does not support
    // there: it gets the coupled-cluster composite. Just above its own
    // figure it gets the reference rung.
    let (level, _) = planned(&contracted(SULFIDE, 1, "15 kcal/mol"));
    assert_eq!(level, "CCSD(T)/cc-pVDZ");
    let above_second = format!("{:.6} kcal/mol", kcal(second) + 0.5);
    let (level, _) = planned(&contracted(SULFIDE, 1, &above_second));
    assert_eq!(level, "MP2/cc-pV[DT]Z");
    let closed = first;

    // Just above water's figure: the top rung for water, a refusal for the
    // radical that names its own, wider model.
    let between = format!("{:.6} kcal/mol", kcal(closed) + 0.5);
    let (level, contract) = planned(&contracted(WATER, 1, &between));
    assert_eq!(level, "MP2/cc-pV[DT]Z");
    assert!(
        contract.reference.is_none(),
        "the top rung is its own reference"
    );
    assert!(
        contract
            .level
            .calibration
            .as_ref()
            .and_then(|info| info.split_artifact.as_ref())
            .is_some()
    );
    let refusal = workflow::plan(&contracted(HYDROXYL, 2, &between), u64::MAX)
        .expect_err("the open-shell figure is wider");
    assert_eq!(refusal.code(), "TARGET_UNREACHABLE");
    let message = refusal.to_string();
    assert!(message.contains("held-out open-shell model"), "{message}");
    assert!(message.contains("about 38.3 kcal/mol"), "{message}");
    // Just above the open-shell figure the radical gets the top rung too.
    let above = format!("{:.6} kcal/mol", kcal(open) + 0.5);
    let (level, _) = planned(&contracted(HYDROXYL, 2, &above));
    assert_eq!(level, "MP2/cc-pV[DT]Z");
    // Just below its own figure water has one more level, the
    // coupled-cluster composite with its own closed-shell model; the radical
    // has none below its own figure.
    let below = format!("{:.6} kcal/mol", kcal(closed) - 0.01);
    let (level, contract) = planned(&contracted(WATER, 1, &below));
    assert_eq!(level, "CCSD(T)/cc-pVDZ");
    assert!(contract.reference.is_none(), "its own model, not a band");
    let below_open = format!("{:.6} kcal/mol", kcal(open) - 0.01);
    for (geom, mult, target) in [
        (WATER, 1, "1 kcal/mol"),
        (HYDROXYL, 2, below_open.as_str()),
        (HYDROXYL, 2, "1 kcal/mol"),
    ] {
        let job = contracted(geom, mult, target);
        let refusal = workflow::plan(&job, u64::MAX).expect_err("no level meets it");
        assert_eq!(refusal.code(), "TARGET_UNREACHABLE");
        assert!(refusal.to_string().contains("CCSD(T)"), "{refusal}");
    }
    // In every class, every rung measured against the reference claims at
    // least the reference's own error. The coupled-cluster composite is
    // measured against the benchmark instead: narrower for a closed shell,
    // and without a figure anywhere else.
    for class in [
        JobClass::from(Some(SpinClass::ClosedShell)),
        JobClass::from(Some(SpinClass::OpenShell)),
        JobClass::from(None),
        FIRST,
        SECOND,
    ] {
        let floor = effective_error_in(reference_rung(), class);
        for rung in &LADDER {
            let claimed = effective_error_in(rung, class);
            if workflow::contract::is_composite(rung) {
                assert_eq!(
                    claimed.is_finite(),
                    class.spin == Some(SpinClass::ClosedShell),
                    "{class:?}"
                );
                assert!(!claimed.is_finite() || claimed < floor);
            } else {
                assert!(claimed >= floor);
            }
        }
    }
}

/// The contract block and the energy are bit for bit the same at one, two
/// and eight workers.
#[test]
fn a_classed_contract_is_bitwise_reproducible_across_worker_counts() {
    let job = contracted(WATER, 1, "45 kcal/mol");
    let mut previous = None;
    for threads in [1, 2, 8] {
        let value = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| {
                let result = run(&job);
                (
                    serde_json::to_value(&result.plan).expect("plan"),
                    result.energy.total.to_bits(),
                    result.run.id.clone(),
                )
            });
        if let Some(old) = &previous {
            assert_eq!(&value, old, "{threads} workers");
        }
        previous = Some(value);
    }
}
