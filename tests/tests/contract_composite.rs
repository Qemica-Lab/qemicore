//! The accuracy contract's coupled-cluster composite, end to end:
//! `CCSD(T)/cc-pVDZ` with the MP2 focal-point correction to the cc-pV[TQ]Z
//! limit, as a rung above `MP2/cc-pV[DT]Z` with a held-out model of its own.
//!
//! What is held here:
//!
//! - **A target the reference rung cannot claim runs the composite**, and the
//!   job is the pinned composite job: one run id, one energy.
//! - **Who is refused it, and in what words**: an open shell, a job that
//!   pins another Fock build or frozen core, a budget it does not fit.
//! - **The band holds on reactions it was not fitted on.** The vendored
//!   residuals are hydrogenation energies; a balanced reaction between the
//!   same species is a signed sum of them, because the hydrides and H₂
//!   cancel. Every isomerisation among the closed-shell species is formed
//!   that way, with no calculation, and held to the claimed interval.

use std::collections::BTreeMap;

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::common::units::Energy;
use qemicore::workflow;
use qemicore::workflow::contract::{
    COMPOSITE, JobClass, Row, SpinClass, effective_error_for, effective_error_in, reference_rung,
};

const WATER: &str = r#""geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587""#;

fn kcal(hartree: f64) -> f64 {
    Energy::hartree(hartree).as_kcal_per_mol()
}

const FIRST: JobClass = JobClass {
    spin: Some(SpinClass::ClosedShell),
    row: Some(Row::FirstRow),
};
const SECOND: JobClass = JobClass {
    spin: Some(SpinClass::ClosedShell),
    row: Some(Row::SecondRow),
};
const SULFIDE: &str = r#""geom":"S 0 0 0\nH 0 0.96 0.92\nH 0 -0.96 0.92""#;

/// The composite's claim for a first-row closed shell: water, hydrogen and
/// every isomer pair of the gate below.
fn claim() -> f64 {
    effective_error_in(&COMPOSITE, FIRST)
}

/// A target halfway between the composite's claim and the reference rung's,
/// as the request spells it.
fn between() -> String {
    let reference = effective_error_for(reference_rung(), Some(SpinClass::ClosedShell));
    format!("{:.3} kcal/mol", kcal(0.5 * (claim() + reference)))
}

fn spec(mol: &str, rest: &str) -> JobSpec {
    JobSpec::from_json(&format!(r#"{{"mol":{{{mol}}}{rest}}}"#)).expect("spec")
}

fn run(spec: &JobSpec) -> CalcResult {
    workflow::execute(&Ctx::new(), spec).expect("execute")
}

fn refusal(spec: &JobSpec) -> String {
    let ran = match workflow::execute(&Ctx::new(), spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("a refusal"),
    };
    let planned = workflow::plan(spec, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ran.code(), planned.code());
    assert_eq!(ran.to_string(), planned.to_string());
    format!("{}: {ran}", ran.code())
}

/// **A target below the reference rung's claim runs the composite.** The
/// result names the level and how its interval is known, carries the
/// focal-point block, reports the target met, and is the pinned composite
/// job: the same run id and the same energy, bit for bit.
#[test]
fn a_tight_target_runs_the_composite() {
    let target = between();
    let asked = spec(WATER, &format!(r#","task":{{"target":"{target}"}}"#));
    let result = run(&asked);
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(result.plan.level, "CCSD(T)/cc-pVDZ");
    let rationale = &result.plan.rationale;
    for said in [
        "auto <- target",
        "CCSD(T)/cc-pVDZ with the MP2 focal-point correction to cc-pV[TQ]Z",
        "held-out first-row model",
        "no coverage is certified",
    ] {
        assert!(rationale.contains(said), "{said}: {rationale}");
    }
    let contract = result.plan.contract.as_ref().expect("a contract block");
    assert!(contract.met);
    assert!(!contract.coverage_verified);
    assert!(
        contract.reference.is_none(),
        "not a band against another level"
    );
    assert!(contract.escalated_from.is_empty());
    let width = contract.level.minus.max(contract.level.plus);
    assert_eq!(width.to_bits(), claim().to_bits());
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code.starts_with("CALIBRATION_"))
    );
    assert!(!result.warnings.iter().any(|w| w.code == "TARGET_MISSED"));
    let block = result.coupled_cluster.as_ref().expect("coupled cluster");
    assert!(block.focal_point.is_some(), "the composite ran");

    let pinned = spec(
        WATER,
        r#","method":{"method":"CCSD(T)","basis":"cc-pVDZ","focal_point":{"basis":"cc-pV[TQ]Z"},"frozen_core":"conventional"},"engine":{"fock":"df"}"#,
    );
    let direct = run(&pinned);
    assert_eq!(direct.run.id, result.run.id);
    assert_eq!(direct.energy.total.to_bits(), result.energy.total.to_bits());
    assert!(
        direct.plan.contract.is_none(),
        "a pinned job carries no claim"
    );

    let plan = workflow::plan(&asked, u64::MAX).expect("plan");
    assert_eq!(plan.run_id, result.run.id);
    assert_eq!(plan.plan.level, "CCSD(T)/cc-pVDZ");
}

/// **The looser targets are the jobs they were.** Above the reference
/// rung's claim nothing changed: the composite is dearer than every rung
/// that already met the target.
#[test]
fn looser_targets_keep_their_levels() {
    for (target, level) in [
        ("45 kcal/mol", "RHF/6-31G"),
        ("30 kcal/mol", "MP2/cc-pVDZ"),
        ("17 kcal/mol", "MP2/cc-pVTZ"),
    ] {
        let plan = workflow::plan(
            &spec(WATER, &format!(r#","task":{{"target":"{target}"}}"#)),
            u64::MAX,
        )
        .expect("plan");
        assert_eq!(plan.plan.level, level, "{target}");
    }
}

/// **What is refused, and how.** Chemical accuracy still is, by the
/// composite's own width; an open shell has no composite; a job that pins
/// the dense build or another frozen core is not the measured job; a budget
/// the composite does not fit is refused with both numbers.
#[test]
fn refusals_name_the_composite_and_what_keeps_it_out() {
    let chemical = refusal(&spec(WATER, r#","task":{"target":"1 kcal/mol"}"#));
    assert!(chemical.starts_with("TARGET_UNREACHABLE"), "{chemical}");
    assert!(
        chemical.contains("CCSD(T)/cc-pVDZ with the MP2 focal-point"),
        "{chemical}"
    );
    assert!(
        chemical.contains("No level of this build claims less"),
        "{chemical}"
    );

    let target = between();
    let task = format!(r#","task":{{"target":"{target}"}}"#);
    let hydroxyl = refusal(&spec(r#""geom":"O 0 0 0\nH 0 0 0.97","mult":2"#, &task));
    assert!(hydroxyl.starts_with("TARGET_UNREACHABLE"), "{hydroxyl}");
    for rest in [
        r#","engine":{"fock":"dense"}"#,
        r#","method":{"frozen_core":"none"}"#,
    ] {
        let text = refusal(&spec(WATER, &format!("{task}{rest}")));
        assert!(text.starts_with("TARGET_UNREACHABLE"), "{rest}: {text}");
        assert!(
            text.contains("is not eligible for this job"),
            "{rest}: {text}"
        );
    }
    let budget = refusal(&spec(
        WATER,
        &format!(r#","task":{{"target":"{target}","budget":"0.001 s"}}"#),
    ));
    assert!(budget.starts_with("TARGET_UNREACHABLE"), "{budget}");
    assert!(budget.contains("CCSD(T)/cc-pVDZ"), "{budget}");
    assert!(budget.contains("budget"), "{budget}");
}

/// The vendored hydrogenation residuals of a level, by substrate, Hartree.
fn residuals(file: &str, model: &str) -> BTreeMap<String, f64> {
    let path = format!("{}/../data/benchmarks/{file}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let value: serde_json::Value = serde_json::from_str(&text).expect("json");
    let names = value["reactions"].as_array().expect("reactions");
    let values = value["models"][model]["residuals"]
        .as_array()
        .expect("residuals");
    assert_eq!(names.len(), values.len());
    names
        .iter()
        .zip(values)
        .map(|(name, residual)| {
            let name = name.as_str().expect("name");
            let substrate = name
                .trim_start_matches("W4-11 hydrogenation: ")
                .split_whitespace()
                .next()
                .expect("a substrate");
            (substrate.to_owned(), residual.as_f64().expect("number"))
        })
        .collect()
}

/// The element counts of a substrate, from the products of its
/// hydrogenation as its name writes them, with the hydrogen the reaction
/// consumed taken off.
fn formulas(file: &str) -> BTreeMap<String, String> {
    let path = format!("{}/../data/benchmarks/{file}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let value: serde_json::Value = serde_json::from_str(&text).expect("json");
    value["reactions"]
        .as_array()
        .expect("reactions")
        .iter()
        .map(|name| {
            let name = name
                .as_str()
                .expect("name")
                .trim_start_matches("W4-11 hydrogenation: ");
            let (left, right) = name.split_once(" -> ").expect("a reaction");
            let mut words = left.split_whitespace();
            let substrate = words.next().expect("substrate");
            // "X + n h2": the hydrogen consumed, possibly negative.
            let consumed: f64 = words.nth(1).expect("n").parse().expect("number");
            // The heavy atoms are the products' hydrides; H is fixed by them
            // and by n, so the products and n together are the formula.
            (substrate.to_owned(), format!("{right} | {consumed}"))
        })
        .collect()
}

/// **The band holds on reactions it was not fitted on.** For a balanced
/// reaction between substrates the hydrides and H₂ cancel, so its residual
/// is minus the signed sum of the substrates' hydrogenation residuals. Every
/// pair of isomers among the closed-shell species — same hydrogenation
/// products, same hydrogen consumed — is an isomerisation formed that way.
/// The composite's claimed interval holds for at least nine in ten of them,
/// and its largest miss is smaller than the reference rung's.
#[test]
fn the_band_holds_on_isomerisations_it_was_not_fitted_on() {
    let file = "w4-11-composite-hydrogenation-calibration.json";
    let composite = residuals(file, "CCSD(T)/cc-pVDZ");
    let second_order = residuals("w4-11-hydrogenation-calibration.json", "MP2/cc-pV[DT]Z");
    let formulas = formulas(file);
    assert_eq!(composite.len(), 91);
    let mut groups: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (substrate, formula) in &formulas {
        groups.entry(formula).or_default().push(substrate);
    }
    let width = claim();
    let (mut pairs, mut inside) = (0_u32, 0_u32);
    let (mut worst, mut worst_second) = (0.0_f64, 0.0_f64);
    for isomers in groups.values() {
        for (k, a) in isomers.iter().enumerate() {
            for b in &isomers[k + 1..] {
                let error = (composite[*a] - composite[*b]).abs();
                pairs += 1;
                inside += u32::from(error <= width);
                worst = worst.max(error);
                worst_second = worst_second.max((second_order[*a] - second_order[*b]).abs());
            }
        }
    }
    println!(
        "{pairs} isomerisations: {inside} inside ±{:.2} kcal/mol; largest error {:.2} \
         (MP2/cc-pV[DT]Z: {:.2})",
        kcal(width),
        kcal(worst),
        kcal(worst_second)
    );
    assert!(pairs >= 15, "{pairs} isomer pairs");
    assert!(
        f64::from(inside) >= 0.9 * f64::from(pairs),
        "{inside} of {pairs}"
    );
    assert!(worst < worst_second, "{worst} against {worst_second}");
}

/// **The claim follows the job's elements.** Water is first-row and
/// hydrogen sulfide second-row: one target, two verdicts. A target between
/// the first-row claim and the pooled one, which the pooled model of the
/// first version refused, plans the composite for water; hydrogen sulfide,
/// whose class claims several times more, is refused there and told its
/// own class's figure; and just above its own claim it too gets the
/// composite, with the second-row model on the term.
#[test]
fn the_claim_follows_the_jobs_elements() {
    let first = claim();
    let second = effective_error_in(&COMPOSITE, SECOND);
    let pooled = effective_error_for(&COMPOSITE, Some(SpinClass::ClosedShell));
    assert!(first < pooled && pooled < second);
    let task = |hartree: f64| format!(r#","task":{{"target":"{:.4} kcal/mol"}}"#, kcal(hartree));

    let tight = task(0.5 * (first + pooled));
    let plan = workflow::plan(&spec(WATER, &tight), u64::MAX).expect("water plans");
    assert_eq!(plan.plan.level, "CCSD(T)/cc-pVDZ");
    let contract = plan.plan.contract.as_ref().expect("contract");
    let width = contract.level.minus.max(contract.level.plus);
    assert_eq!(width.to_bits(), first.to_bits());
    let reasons = contract
        .level
        .calibration
        .as_ref()
        .expect("a record")
        .reasons
        .join(" | ");
    assert!(
        reasons.contains("every element of the job is hydrogen to neon"),
        "{reasons}"
    );
    assert!(
        plan.plan.rationale.contains("held-out first-row model"),
        "{}",
        plan.plan.rationale
    );

    let refused = refusal(&spec(SULFIDE, &tight));
    assert!(refused.starts_with("TARGET_UNREACHABLE"), "{refused}");
    assert!(refused.contains("held-out second-row model"), "{refused}");
    assert!(
        refused.contains(&format!("about {:.1} kcal/mol", kcal(second))),
        "{refused}"
    );

    let reference = effective_error_for(reference_rung(), Some(SpinClass::ClosedShell));
    assert!(
        second < reference,
        "the composite still claims less than the reference rung"
    );
    let loose = task(0.5 * (second + reference));
    let plan = workflow::plan(&spec(SULFIDE, &loose), u64::MAX).expect("the sulfide plans");
    assert_eq!(plan.plan.level, "CCSD(T)/cc-pVDZ");
    let contract = plan.plan.contract.as_ref().expect("contract");
    assert_eq!(
        contract.level.minus.max(contract.level.plus).to_bits(),
        second.to_bits()
    );
    assert!(
        plan.plan.rationale.contains("held-out second-row model"),
        "{}",
        plan.plan.rationale
    );
}
