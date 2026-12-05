//! The accuracy contract, end to end.
//!
//! "This property, this target uncertainty" instead of a level of theory chosen
//! from folklore. The engine picks, and — the part that matters — reports what
//! it picked and why.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::TermKind;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

/// The contract's claim at a rung for the jobs of this file, H2: a closed
/// shell of the first row, whose reference-rung term is that row class's
/// model and not the pooled closed-shell one.
fn claim_for_h2(rung: &qemicore::workflow::contract::Rung) -> f64 {
    use qemicore::workflow::contract::{JobClass, Row, SpinClass, effective_error_in};
    effective_error_in(
        rung,
        JobClass {
            spin: Some(SpinClass::ClosedShell),
            row: Some(Row::FirstRow),
        },
    )
}

fn run(json: &str) -> CalcResult {
    let spec = JobSpec::from_json(json).expect("spec");
    workflow::execute(&Ctx::new(), &spec).expect("execute")
}

fn with_target(target: &str) -> String {
    format!(r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74\n"}},"task":{{"target":"{target}"}}}}"#)
}

/// **A target chooses a level, and the result says which and why.**
///
/// 10 kcal/mol buys cc-pVTZ, not cc-pVDZ as it did while the ladder's figures
/// were guesses: the vendored calibration measured MP2/cc-pVDZ up to 14 kcal/mol
/// from the extrapolated limit on reaction energies. The
/// assertion on the level is the assertion that the contract reads the
/// measurement rather than the old table.
#[test]
fn a_target_selects_a_level_and_reports_the_decision() {
    let result = run(&with_target("25 kcal/mol"));
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    assert_eq!(result.plan.level, "MP2/cc-pVTZ");
    assert!(
        result.plan.rationale.starts_with("auto <- target"),
        "{}",
        result.plan.rationale
    );
    assert!(
        result.plan.rationale.contains("25.00 kcal/mol"),
        "the rationale must name the target that produced the choice: {}",
        result.plan.rationale
    );
    assert!(
        result.plan.rationale.contains("calibrated -"),
        "the rationale must quote the measured interval: {}",
        result.plan.rationale
    );
    // H2 is a singlet of the first row, so the reference's own figure is the
    // held-out first-row model: the 65 closed-shell substrates of hydrogen
    // to neon among the 126 hydrogenation energies, not all of them pooled.
    assert!(
        result.plan.rationale.contains(
            "held-out first-row model -5.0/+10.3 kcal/mol at nominal 90% against W4-11 on 65 \
             hydrogenation energies of closed-shell species of hydrogen to neon"
        ),
        "the rationale must say how the reference's own figure is known: {}",
        result.plan.rationale
    );
    assert!(
        result
            .plan
            .rationale
            .contains("on 21 reactions (same-sample, not held out)"),
        "the level's own band is not held out and must say so: {}",
        result.plan.rationale
    );
    assert!(
        !result.plan.rationale.contains("uncalibrated"),
        "the reference rung is calibrated against W4-11 now: {}",
        result.plan.rationale
    );
    let contract = result
        .plan
        .contract
        .expect("a contracted job reports its terms");
    assert_eq!(contract.reference_level, "MP2/cc-pV[DT]Z");
    assert!(
        contract.reference.is_some(),
        "a calibrated rung carries the reference's own term beside its measured one"
    );
}

/// A looser target buys a cheaper level.
#[test]
fn a_looser_target_gets_a_cheaper_level() {
    let loose = run(&with_target("50 kcal/mol"));
    let tight = run(&with_target("25 kcal/mol"));
    assert_eq!(loose.plan.level, "RHF/6-31G");
    assert_eq!(tight.plan.level, "MP2/cc-pVTZ");
    // The cheaper level is also the less accurate one, so the energies differ.
    assert!(loose.energy.total > tight.energy.total, "MP2 must be lower");
}

/// **The target is not part of the calculation's identity.**
///
/// Two targets that select the same level are the same calculation and must
/// share a run id. The target is *why* a level was chosen — provenance — and the
/// level is *what* ran. Folding the target into the hash would fork the id of
/// two jobs that computed exactly the same number, which is what the id exists
/// not to do; the memory ceiling is kept out of the hash for the same reason.
#[test]
#[allow(
    clippy::float_cmp,
    reason = "one calculation must give one number, not a nearby one"
)]
fn two_targets_selecting_one_level_are_one_calculation() {
    let a = run(&with_target("25 kcal/mol"));
    let b = run(&with_target("22 kcal/mol"));
    assert_eq!(a.plan.level, b.plan.level, "both must select the same rung");
    assert_eq!(
        a.run.id, b.run.id,
        "two targets landing on one level are the same calculation"
    );
    assert_eq!(a.energy.total, b.energy.total);

    // ...and it is the same calculation as pinning that level directly, which is
    // the strongest form of the statement: the contract chooses a job, it does
    // not create a different kind of job.
    let pinned = run(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
            "method":{"method":"MP2","basis":"cc-pVTZ"}}"#);
    assert_eq!(
        a.run.id, pinned.run.id,
        "a contracted job and the same job pinned must share an id"
    );
}

/// **Chemical accuracy is refused, naming what would close it.**
///
/// The target everyone asks for, and nothing implemented reaches it. Returning
/// MP2 and letting the user believe otherwise would be the most damaging
/// possible behaviour here, because the number would look entirely reasonable.
#[test]
fn chemical_accuracy_is_refused() {
    let spec = JobSpec::from_json(&with_target("1 kcal/mol")).expect("spec");
    let error = workflow::execute(&Ctx::new(), &spec).expect_err("must refuse");
    assert_eq!(error.code(), "TARGET_UNREACHABLE");
    let message = error.to_string();
    assert!(message.contains("CCSD(T)"), "{message}");
    assert!(
        message.contains("Pin a method explicitly"),
        "a refusal must offer a way through: {message}"
    );
}

/// A target alongside a pinned level is a contradiction, and is refused.
///
/// Honouring either silently would mean a user who asked for an accuracy got
/// folklore, or a user who pinned a level got something else — and neither is
/// visible in the result.
#[test]
fn a_target_and_a_pinned_level_together_are_refused() {
    let spec = JobSpec::from_json(
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
            "method":{"method":"MP2","basis":"cc-pVTZ"},
            "task":{"target":"10 kcal/mol"}}"#,
    )
    .expect("spec");
    let error = workflow::execute(&Ctx::new(), &spec).expect_err("must refuse");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(
        error.to_string().contains("Give one or the other"),
        "{error}"
    );
}

/// An unreadable target names the units that work.
#[test]
fn a_malformed_target_is_refused_with_the_units() {
    let spec = JobSpec::from_json(&with_target("very accurate")).expect("spec");
    let error = workflow::execute(&Ctx::new(), &spec).expect_err("must refuse");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("kcal/mol"), "{error}");
}

/// A pinned job is untouched — the contract only fires when asked.
///
/// The shortest path in must stay the shortest path in: a user who pins a level
/// gets exactly what they pinned, with the rationale that says so.
#[test]
fn a_pinned_job_still_reports_that_it_was_pinned() {
    let result = run(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
            "method":{"method":"RHF","basis":"STO-3G"}}"#);
    assert_eq!(result.plan.level, "RHF/STO-3G");
    assert_eq!(result.plan.rationale, "pinned");
}

fn with_target_and_budget(target: &str, budget: &str) -> String {
    format!(
        r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74\n"}},"task":{{"target":"{target}","budget":"{budget}"}}}}"#
    )
}

/// **A budget the level fits changes nothing but the accounting**: the same
/// level, with the prediction and the ceiling on the contract block.
#[test]
fn a_budget_that_admits_the_level_is_recorded() {
    let result = run(&with_target_and_budget("25 kcal/mol", "10 min"));
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    assert_eq!(result.plan.level, "MP2/cc-pVTZ");
    let contract = result.plan.contract.expect("contract");
    assert_eq!(contract.budget_seconds, Some(600.0));
    assert!(contract.predicted_seconds > 0.0 && contract.predicted_seconds < 600.0);
    assert!(contract.met);
    assert!(contract.escalated_from.is_empty());
    assert!(
        contract.cost_model.contains("n⁴"),
        "{}",
        contract.cost_model
    );
    assert!(
        result.plan.rationale.contains("of the 600 s budget"),
        "{}",
        result.plan.rationale
    );
}

/// **A budget the level does not fit is refused with both numbers**: the
/// level that would meet the target and what it costs, and what to move.
#[test]
fn a_budget_that_excludes_the_level_is_refused_with_both_numbers() {
    let spec =
        JobSpec::from_json(&with_target_and_budget("25 kcal/mol", "0.0001 s")).expect("spec");
    let error = workflow::execute(&Ctx::new(), &spec).expect_err("must refuse");
    assert_eq!(error.code(), "TARGET_UNREACHABLE");
    let message = error.to_string();
    assert!(message.contains("MP2/cc-pVTZ"), "{message}");
    assert!(message.contains("budget"), "{message}");
    assert!(message.contains("Raise the budget"), "{message}");
}

/// **A budget without a target is a contradiction**, like a target with a
/// pinned level: the budget is the contract's to spend.
#[test]
fn a_budget_needs_a_target() {
    let spec =
        JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},"task":{"budget":"60 s"}}"#)
            .expect("spec");
    let error = workflow::execute(&Ctx::new(), &spec).expect_err("must refuse");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("task.target"), "{error}");
}

/// A pinned run at `method`/`basis`: the error terms the contract can only
/// learn by running (every term but the method and basis heuristics, which the
/// calibration already covers), in Hartree, and the level string it reports.
fn pinned(method: &str, basis: &str) -> (f64, String) {
    let result = run(&format!(
        r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74\n"}},"method":{{"method":"{method}","basis":"{basis}"}}}}"#
    ));
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    let own: f64 = result
        .unc
        .terms
        .iter()
        .filter(|t| !matches!(t.kind, TermKind::Method | TermKind::Basis))
        .map(|t| t.minus.max(t.plus))
        .sum();
    assert!(
        own > 0.0,
        "a run always carries at least its convergence residue"
    );
    (own, result.plan.level)
}

/// **A run that misses its target escalates.** The target is set between
/// cc-pVTZ's calibrated claim and that claim plus the run's own terms, so
/// selection picks cc-pVTZ and the run proves it insufficient; the executor
/// climbs to the extrapolated limit, and the delivered result names the level
/// it abandoned and says why, with the first run's id.
#[test]
fn a_run_that_misses_its_target_escalates() {
    use qemicore::workflow::contract::LADDER;
    // The claim the contract selects on is the job's class's.
    let effective_error = claim_for_h2;
    let tz = LADDER
        .iter()
        .find(|r| r.basis == "cc-pVTZ")
        .expect("the cc-pVTZ rung");
    let (own, _) = pinned("MP2", "cc-pVTZ");
    let (_, top_level) = pinned("MP2", "cc-pV[DT]Z");
    let target = effective_error(tz) + 0.5 * own;
    let result = run(&with_target(&format!("{target:.12} Ha")));
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    assert_eq!(result.plan.level, top_level, "{}", result.plan.rationale);
    let contract = result.plan.contract.as_ref().expect("contract");
    assert_eq!(contract.escalated_from, vec!["MP2/cc-pVTZ".to_string()]);
    assert!(
        result
            .plan
            .rationale
            .starts_with("escalated from MP2/cc-pVTZ (run "),
        "{}",
        result.plan.rationale
    );
    let missed = result.warnings.iter().any(|w| w.code == "TARGET_MISSED");
    assert_eq!(contract.met, !missed, "{:?}", result.warnings);
}

/// The coupled-cluster composite pinned on H2, as the contract's rung writes
/// it: the terms its run adds that its measured interval does not already
/// hold — every term but the method and basis ones and, the composite
/// having been measured fitted, the factorisation ones.
fn composite_own_terms() -> f64 {
    let result = run(
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},"method":{"method":"CCSD(T)","basis":"cc-pVDZ","focal_point":{"basis":"cc-pV[TQ]Z"},"frozen_core":"conventional"},"engine":{"fock":"df"}}"#,
    );
    assert!(result.error.is_none(), "{:?}", result.error);
    let own: f64 = result
        .unc
        .terms
        .iter()
        .filter(|t| {
            !matches!(
                t.kind,
                TermKind::Method | TermKind::Basis | TermKind::Factorization
            )
        })
        .map(|t| t.minus.max(t.plus))
        .sum();
    assert!(own > 0.0, "a run always carries its convergence residues");
    own
}

/// **A miss at the second-order top climbs to the composite.** H2 is a
/// closed shell, so the coupled-cluster composite stands above
/// `MP2/cc-pV[DT]Z`: a target that level's own terms push it past is met by
/// the composite, and the delivered result names the level abandoned.
#[test]
fn a_miss_at_the_reference_rung_escalates_to_the_composite() {
    use qemicore::workflow::contract::reference_rung;
    let reference = reference_rung();
    let (own, _) = pinned(reference.method, reference.basis);
    let target = claim_for_h2(reference) + 0.5 * own;
    let result = run(&with_target(&format!("{target:.12} Ha")));
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(
        result.plan.level, "CCSD(T)/cc-pVDZ",
        "{}",
        result.plan.rationale
    );
    let contract = result.plan.contract.as_ref().expect("contract");
    assert!(contract.met);
    assert_eq!(contract.escalated_from, vec!["MP2/cc-pV[DT]Z".to_string()]);
    assert!(
        result
            .plan
            .rationale
            .starts_with("escalated from MP2/cc-pV[DT]Z (run "),
        "{}",
        result.plan.rationale
    );
    let block = result.coupled_cluster.as_ref().expect("coupled cluster");
    assert!(
        block.focal_point.is_some(),
        "the composite it climbed to ran"
    );
    assert!(!result.warnings.iter().any(|w| w.code == "TARGET_MISSED"));
}

/// **A miss at the top of the ladder is delivered, marked.** Nothing above
/// can be run, so the result comes back with `met = false` and a warning
/// that says what the claim is, rather than a refusal after the work. For a
/// closed shell the top is the coupled-cluster composite.
#[test]
fn a_miss_at_the_top_is_delivered_marked() {
    use qemicore::workflow::contract::{COMPOSITE, JobClass, Row, SpinClass, effective_error_in};
    let own = composite_own_terms();
    // The claim the contract selects on is the job's class's: H2 is a
    // singlet of the first row.
    let class = JobClass {
        spin: Some(SpinClass::ClosedShell),
        row: Some(Row::FirstRow),
    };
    let target = effective_error_in(&COMPOSITE, class) + 0.5 * own;
    let result = run(&with_target(&format!("{target:.12} Ha")));
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(result.plan.level, "CCSD(T)/cc-pVDZ");
    let contract = result.plan.contract.as_ref().expect("contract");
    assert!(!contract.met);
    assert!(contract.escalated_from.is_empty());
    let warning = result
        .warnings
        .iter()
        .find(|w| w.code == "TARGET_MISSED")
        .expect("the miss is a warning");
    assert!(
        warning.message.contains("no level above it"),
        "{}",
        warning.message
    );
}

fn with_level(target: &str, level: &str) -> String {
    format!(
        r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74\n"}},"task":{{"target":"{target}","level":"{level}"}}}}"#
    )
}

/// **A named level is that level pinned, with the contract's report on it.**
/// `task.level` runs the rung it names whatever the target: the job has the
/// pinned job's run id and energy, the rationale says the level was named,
/// and the verdict is the claim against the target — met for a loose one,
/// not met, before anything runs, for one the level does not claim. The
/// level and the target are provenance: neither is in the canonical
/// document.
#[test]
fn a_named_level_is_the_pinned_job_with_a_claim() {
    use qemicore::workflow::contract::LADDER;
    let rung = LADDER
        .iter()
        .find(|rung| rung.method == "MP2" && rung.basis == "cc-pVTZ")
        .expect("the rung");
    let claim = claim_for_h2(rung);
    let pinned = run(
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},"method":{"method":"MP2","basis":"cc-pVTZ"}}"#,
    );
    assert!(pinned.plan.contract.is_none());
    for (target, met) in [("45 kcal/mol", true), ("5 kcal/mol", false)] {
        let json = with_level(target, "MP2/cc-pVTZ");
        let result = run(&json);
        assert!(result.error.is_none(), "{:?}", result.error);
        assert_eq!(result.plan.level, "MP2/cc-pVTZ", "{target}");
        assert_eq!(result.run.id, pinned.run.id, "{target}");
        assert_eq!(result.energy.total.to_bits(), pinned.energy.total.to_bits());
        let contract = result.plan.contract.as_ref().expect("a contract block");
        assert_eq!(contract.met, met, "{target}");
        assert!(contract.escalated_from.is_empty());
        let width = contract.level.minus.max(contract.level.plus)
            + contract
                .reference
                .as_ref()
                .map_or(0.0, |term| term.minus.max(term.plus));
        assert!((width - claim).abs() <= 1e-15, "{width} against {claim}");
        let rationale = &result.plan.rationale;
        assert!(
            rationale.starts_with("named <- task.level MP2/cc-pVTZ against target"),
            "{rationale}"
        );
        assert!(
            rationale.contains(if met { " meets;" } else { " does not meet;" }),
            "{rationale}"
        );
        assert_eq!(
            result.warnings.iter().any(|w| w.code == "TARGET_MISSED"),
            !met,
            "{:?}",
            result.warnings
        );
        // The plan says the same before anything runs.
        let spec = JobSpec::from_json(&json).expect("spec");
        let plan = workflow::plan(&spec, u64::MAX).expect("plan");
        assert_eq!(plan.run_id, pinned.run.id);
        assert_eq!(plan.plan.contract.expect("contract").met, met);
        let canonical = workflow::resolve(&spec).expect("resolved").spec;
        assert!(canonical.task.level.is_none() && canonical.task.target.is_none());
    }
}

/// **A named level never climbs.** A target the level's own terms push it
/// past: chosen by the contract it escalates
/// (`a_run_that_misses_its_target_escalates`); named, it stays, and the miss
/// says the level was named.
#[test]
fn a_named_level_does_not_climb() {
    use qemicore::workflow::contract::LADDER;
    let rung = LADDER
        .iter()
        .find(|rung| rung.method == "MP2" && rung.basis == "cc-pVTZ")
        .expect("the rung");
    let (own, _) = pinned("MP2", "cc-pVTZ");
    let target = claim_for_h2(rung) + 0.5 * own;
    let result = run(&with_level(&format!("{target:.12} Ha"), "MP2/cc-pVTZ"));
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(result.plan.level, "MP2/cc-pVTZ");
    let contract = result.plan.contract.as_ref().expect("contract");
    assert!(!contract.met);
    assert!(contract.escalated_from.is_empty());
    let warning = result
        .warnings
        .iter()
        .find(|w| w.code == "TARGET_MISSED")
        .expect("the miss is a warning");
    assert!(
        warning
            .message
            .contains("the level was named by task.level, so no other is tried"),
        "{}",
        warning.message
    );
}

/// **What a named level is refused with.** No target to hold it against; a
/// level that is not a rung; a pinned method beside it; a level with no
/// model for the job's class; and the composite on a job it is not eligible
/// for. The run and the plan refuse alike.
#[test]
fn a_named_level_is_refused_where_it_says_nothing() {
    let refused = |json: &str| {
        let spec = JobSpec::from_json(json).expect("spec");
        let ran = match workflow::execute(&Ctx::new(), &spec) {
            Err(error) => error,
            Ok(result) => result.error.expect("a refusal"),
        };
        let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
        assert_eq!(ran.to_string(), planned.to_string());
        format!("{}: {ran}", ran.code())
    };
    let h2 = r#""geom":"H 0 0 0\nH 0 0 0.74\n""#;
    for (json, says) in [
        (
            format!(r#"{{"mol":{{{h2}}},"task":{{"level":"MP2/cc-pVTZ"}}}}"#),
            "there is no task.target to hold that claim against",
        ),
        (
            with_level("30 kcal/mol", "B3LYP/def2-SVP"),
            "is not a level of the accuracy contract's ladder",
        ),
        (
            format!(
                r#"{{"mol":{{{h2}}},"method":{{"method":"MP2","basis":"cc-pVTZ"}},"task":{{"target":"30 kcal/mol","level":"MP2/cc-pVTZ"}}}}"#
            ),
            "asks the engine to choose the level",
        ),
        (
            format!(
                r#"{{"mol":{{{h2},"mult":3}},"task":{{"target":"60 kcal/mol","level":"CCSD(T)/cc-pVDZ"}}}}"#
            ),
            "has no error model for this job",
        ),
        (
            format!(
                r#"{{"mol":{{{h2},"mult":3}},"task":{{"target":"60 kcal/mol","level":"RHF/6-31G"}}}}"#
            ),
            "is not eligible for this job",
        ),
        (
            format!(
                r#"{{"mol":{{{h2}}},"task":{{"target":"30 kcal/mol","level":"CCSD(T)/cc-pVDZ"}},"engine":{{"fock":"dense"}}}}"#
            ),
            "is not eligible for this job",
        ),
    ] {
        let text = refused(&json);
        assert!(text.starts_with("INVALID_INPUT"), "{json}: {text}");
        assert!(text.contains(says), "{says}: {text}");
    }
}
