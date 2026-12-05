//! The coupled-cluster composite as a rung: what it claims, who gets it, the
//! job it writes and how selection and escalation reach it.

use std::fmt::Write as _;

use qemicore_common::schema::error_term::ConfidenceBasis;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::units::Energy;

use super::*;

const CLOSED: Option<SpinClass> = Some(SpinClass::ClosedShell);
const OPEN: Option<SpinClass> = Some(SpinClass::OpenShell);
/// A closed-shell job of hydrogen to neon, of a second-row element, and
/// with no row class (an element past argon).
const FIRST: JobClass = JobClass {
    spin: CLOSED,
    row: Some(Row::FirstRow),
};
const SECOND: JobClass = JobClass {
    spin: CLOSED,
    row: Some(Row::SecondRow),
};
const NO_ROW: JobClass = JobClass {
    spin: CLOSED,
    row: None,
};

fn kcal(hartree: f64) -> f64 {
    Energy::hartree(hartree).as_kcal_per_mol()
}

fn job(rest: &str) -> JobSpec {
    JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"{rest}}}"#
    ))
    .expect("spec")
}

/// **It stands above the reference rung with a narrower model of its own.**
/// The reference rung is still `MP2/cc-pV[DT]Z`, which the bands below it
/// are measured against; the composite is measured against the benchmark
/// and its closed-shell interval is several times narrower, but not
/// chemical accuracy.
#[test]
fn the_composite_is_the_top_with_a_model_of_its_own() {
    assert_eq!(LADDER[LADDER.len() - 1], COMPOSITE);
    assert_eq!(reference_rung().method, "MP2");
    assert_eq!(reference_rung().basis, "cc-pV[DT]Z");
    assert!(!is_composite(reference_rung()));
    let own = effective_error_in(&COMPOSITE, FIRST);
    let reference = effective_error_for(reference_rung(), CLOSED);
    println!(
        "closed-shell claims: composite {:.2}, reference {:.2} kcal/mol",
        kcal(own),
        kcal(reference)
    );
    assert!(own.is_finite());
    assert!(own < 0.5 * reference, "{own} against {reference}");
    assert!(kcal(own) > 1.0, "chemical accuracy is not claimed: {own}");
    for rung in LADDER.iter().filter(|rung| !is_composite(rung)) {
        assert!(
            effective_error_in(rung, FIRST) > own,
            "{}",
            rung.described()
        );
    }
}

/// **A closed-shell job gets it and nothing else does.** Every member of the
/// measured population is closed-shell: an open-shell job and a selection
/// with no job in hand have no model, an infinite error and no selection.
#[test]
fn it_is_given_to_closed_shell_jobs_only() {
    assert!(effective_error_for(&COMPOSITE, OPEN).is_infinite());
    assert!(effective_error_for(&COMPOSITE, None).is_infinite());
    let tight = 0.5
        * (effective_error_in(&COMPOSITE, FIRST) + effective_error_for(reference_rung(), CLOSED));
    for class in [OPEN, None] {
        let refusal = select_for(class, tight, None, &|_| 1.0).expect_err("no composite to select");
        assert_eq!(refusal.code(), "TARGET_UNREACHABLE");
        let text = refusal.to_string();
        assert!(text.contains("is not eligible for this job"), "{text}");
        assert!(text.contains("closed-shell"), "{text}");
    }
}

/// **A target between the two models selects it**, with its own term and no
/// reference term: it is not a band against another level. A target below
/// its claim is refused, and the refusal says what the width is made of.
#[test]
fn a_target_between_the_two_models_selects_it() {
    let own = effective_error_in(&COMPOSITE, FIRST);
    let reference = effective_error_for(reference_rung(), CLOSED);
    let selection = select_in(FIRST, 0.5 * (own + reference), None, &|_| 1.0).expect("selected");
    assert_eq!(selection.rung, COMPOSITE);
    assert!(selection.reference.is_none());
    assert_eq!(selection.level.basis, ConfidenceBasis::Calibrated);
    assert_eq!(
        selection.level.minus.max(selection.level.plus).to_bits(),
        own.to_bits()
    );
    let info = selection.level.calibration.as_ref().expect("a record");
    assert_eq!(
        info.dataset.as_deref(),
        Some("data/benchmarks/w4-11-composite-hydrogenation-calibration.json")
    );
    assert!(info.split_artifact.is_some());
    assert_eq!(info.reference, "W4-11");
    let rationale = &selection.rationale;
    for said in [
        "CCSD(T)/cc-pVDZ with the MP2 focal-point correction to cc-pV[TQ]Z",
        "hydrogenation energies of closed-shell species",
        "top of the ladder",
    ] {
        assert!(rationale.contains(said), "{said}: {rationale}");
    }
    assert_eq!(selection.calibrated_error().to_bits(), own.to_bits());
    // The same target with any rung free picks it over nothing cheaper.
    assert!(select_in(FIRST, own, None, &|_| 1.0).is_ok());

    let refusal = select_in(FIRST, own * 0.999, None, &|_| 1.0).expect_err("below its claim");
    let text = refusal.to_string();
    assert!(
        text.contains("CCSD(T)/cc-pVDZ with the MP2 focal-point"),
        "{text}"
    );
    assert!(
        text.contains("No level of this build claims less"),
        "{text}"
    );
    assert!(text.contains("Pin a method explicitly"), "{text}");
}

/// **The rung writes the job it was measured on**: the focal-point member,
/// the conventional frozen core and the fitted route. Every other rung
/// clears the focal-point member.
#[test]
fn the_rung_writes_the_job_it_was_measured_on() {
    let mut spec = job("}");
    COMPOSITE.apply_to(&mut spec);
    let value = serde_json::to_value(&spec).expect("json");
    assert_eq!(value["method"]["method"], "CCSD(T)");
    assert_eq!(value["method"]["basis"], "cc-pVDZ");
    assert_eq!(value["method"]["focal_point"]["basis"], "cc-pV[TQ]Z");
    assert_eq!(value["method"]["frozen_core"], COMPOSITE_FROZEN_CORE);
    assert_eq!(value["engine"]["fock"], "df");
    crate::settings::resolve(&spec).expect("the job resolves");
    reference_rung().apply_to(&mut spec);
    assert!(spec.method.focal_point.is_none());
    assert_eq!(spec.method.method, "MP2");
}

/// **A miss at the reference rung escalates to it.** The reference rung's
/// claim plus what its run added is over the target; the composite's claim
/// plus the same is not.
#[test]
fn a_miss_below_escalates_to_it() {
    let own = effective_error_in(&COMPOSITE, FIRST);
    let reference = effective_error_for(reference_rung(), CLOSED);
    let from = selection_in(FIRST, *reference_rung(), reference, None, &|_| 1.0)
        .expect("the reference rung");
    let added = 0.25 * (reference - own);
    let next = escalate(&from, added, "run", &|_| 1.0).expect("a level above");
    assert_eq!(next.rung, COMPOSITE);
    assert_eq!(next.escalated_from, vec!["MP2/cc-pV[DT]Z".to_owned()]);
    assert!(next.rationale.starts_with("escalated from MP2/cc-pV[DT]Z"));
    // Nothing is above the composite.
    assert!(escalate(&next, added, "run", &|_| 1.0).is_none());
    // An open-shell job has nothing above the reference rung at all.
    let open = selection_in(OPEN.into(), *reference_rung(), 1.0, None, &|_| 1.0).expect("open");
    assert!(escalate(&open, 0.9, "run", &|_| 1.0).is_none());
}

/// **The predictor keeps it from jobs it was not measured on.** A closed
/// shell with nothing pinned, or with the fitted route and the conventional
/// frozen core spelled out, is eligible and priced; another multiplicity,
/// Fock build or frozen core, a grid, or a molecule the fitted
/// coupled-cluster methods refuse by size, is not.
#[test]
fn the_predictor_keeps_it_from_jobs_it_was_not_measured_on() {
    let seconds = |spec: &JobSpec| crate::settings::rung_predictor(spec)(&COMPOSITE);
    let plain = seconds(&job(r#"},"task":{"target":"5 kcal/mol"}"#));
    assert!(plain.is_finite() && plain > 0.0, "{plain}");
    let spelled = seconds(&job(
        r#"},"method":{"frozen_core":"conventional"},"engine":{"fock":"df"}"#,
    ));
    assert_eq!(spelled.to_bits(), plain.to_bits());
    // Dearer than the reference rung on the same molecule.
    let reference = crate::settings::rung_predictor(&job("}"))(reference_rung());
    assert!(plain > reference, "{plain} against {reference}");
    for rest in [
        r#","mult":3}"#,
        r#"},"engine":{"fock":"dense"}"#,
        r#"},"engine":{"fock":"direct"}"#,
        r#"},"method":{"frozen_core":"none"}"#,
        r#"},"method":{"frozen_core":0}"#,
        r#"},"engine":{"grid":{"radial":50}}"#,
    ] {
        assert!(seconds(&job(rest)).is_infinite(), "{rest}");
    }
    // Icosane in cc-pVDZ is past the fitted coupled-cluster ceiling.
    let mut chain = String::from("C 0 0 0");
    for k in 1..20 {
        let _ = write!(
            chain,
            "\\nC {} {} 0",
            1.26 * f64::from(k),
            0.9 * f64::from(k % 2)
        );
    }
    for k in 0..42 {
        let _ = write!(
            chain,
            "\\nH {} 2.2 {}",
            0.6 * f64::from(k),
            1.1 + f64::from(k % 3)
        );
    }
    let large = JobSpec::from_json(&format!(r#"{{"mol":{{"geom":"{chain}"}}}}"#)).expect("spec");
    assert!(seconds(&large).is_infinite());
}

/// **No learned rung corrects towards it.** Its key is its coupled-cluster
/// part's, and a rung trained on that plain level is another level.
#[test]
fn a_learned_rung_cannot_name_it() {
    assert!(learned::ladder_level("CCSD(T)/cc-pVDZ").is_none());
    assert!(learned::ladder_level("MP2/cc-pV[DT]Z").is_some());
}

/// **The capabilities document states it** from the replayed bundle.
#[test]
fn the_capabilities_document_states_the_composite() {
    let document = classes::capabilities();
    let block = &document["composite"];
    assert_eq!(block["job"]["method.focal_point.basis"], "cc-pV[TQ]Z");
    assert_eq!(block["job"]["engine.fock"], "df");
    for (key, class) in [
        ("first_row", FIRST),
        ("second_row", SECOND),
        ("pooled", NO_ROW),
    ] {
        let plus = block[key]["plus_kcal_mol"].as_f64().expect("a model");
        let minus = block[key]["minus_kcal_mol"].as_f64().expect("a model");
        assert!(
            (plus.max(minus) - kcal(effective_error_in(&COMPOSITE, class))).abs() < 1e-9,
            "{key}: {plus} {minus}"
        );
    }
    assert_eq!(block["rule"], "substrate-heaviest-row/1");
    assert_eq!(block["key_chosen_after_the_residuals_were_seen"], true);
    assert_eq!(block["measured_against_the_reference_rung"], false);
    assert_eq!(block["job_coverage_certified"], false);
}

/// **A named level is reported on, not chosen.** `task.level` takes a rung by
/// its key: the selection is that rung whatever the target, its rationale
/// says it was named and whether its claim meets the target, and nothing
/// climbs from it. A level with no model for the job, or that the job is not
/// eligible for, is refused under `task.level`.
#[test]
fn a_named_level_is_reported_on_and_never_chosen() {
    let rung = named_rung(" MP2/cc-pVTZ ").expect("a rung");
    assert_eq!(key(&rung), "MP2/cc-pVTZ");
    assert_eq!(
        named_rung("CCSD(T)/cc-pVDZ").expect("the composite"),
        COMPOSITE
    );
    let unknown = named_rung("B3LYP/def2-SVP").expect_err("not a rung");
    assert_eq!(unknown.code(), "INVALID_INPUT");
    let text = unknown.to_string();
    assert!(text.contains("task.level"), "{text}");
    assert!(text.contains("MP2/cc-pV[DT]Z"), "{text}");

    let claim = effective_error_in(&rung, FIRST);
    for (target, verdict) in [(2.0 * claim, "meets"), (0.5 * claim, "does not meet")] {
        let selection = named(FIRST, rung, target, None, &|_| 1.0).expect("named");
        assert!(selection.named);
        assert_eq!(selection.rung, rung);
        assert_eq!(selection.calibrated_error().to_bits(), claim.to_bits());
        let rationale = &selection.rationale;
        assert!(rationale.starts_with("named <- task.level MP2/cc-pVTZ against target "));
        assert!(
            rationale.contains(&format!("kcal/mol {verdict}")),
            "{rationale}"
        );
        assert!(rationale.contains("no other level is tried"), "{rationale}");
        assert!(rationale.contains("calibrated -"), "{rationale}");
        assert!(!rationale.contains("cheapest"), "{rationale}");
        // Nothing climbs from a named level: the executor asks `named`.
        assert!(
            !select_in(FIRST, 2.0 * claim, None, &|_| 1.0)
                .expect("chosen")
                .named
        );
    }
    // No model for the class; no prediction for the job; over the budget.
    let open = named(OPEN.into(), COMPOSITE, 1.0, None, &|_| 1.0).expect_err("no model");
    assert!(
        open.to_string().contains("has no error model for this job"),
        "{open}"
    );
    let ineligible = named(FIRST, rung, 1.0, None, &|_| f64::INFINITY).expect_err("no prediction");
    assert!(
        ineligible
            .to_string()
            .contains("is not eligible for this job"),
        "{ineligible}"
    );
    let dear = named(FIRST, rung, 1.0, Some(10.0), &|_| 60.0).expect_err("over the budget");
    assert_eq!(dear.code(), "TARGET_UNREACHABLE");
    assert!(dear.to_string().contains("named by task.level"), "{dear}");
}

/// **The composite's claim is its row class's.** A molecule of hydrogen to
/// neon claims less than the pooled population and a molecule with a
/// second-row element more: the widest residuals are hypervalent second-row
/// molecules, and one pooled width overstated the first and understated the
/// second. A closed-shell job with no row class — an element past argon —
/// is given the pooled model, out of domain; an open shell has none in any
/// row.
#[test]
fn the_claim_is_the_row_class_s() {
    let first = effective_error_in(&COMPOSITE, FIRST);
    let second = effective_error_in(&COMPOSITE, SECOND);
    let pooled = effective_error_in(&COMPOSITE, NO_ROW);
    println!(
        "composite claims: first-row {:.2}, pooled {:.2}, second-row {:.2} kcal/mol",
        kcal(first),
        kcal(pooled),
        kcal(second)
    );
    assert!(
        first < pooled && pooled < second,
        "{first} {pooled} {second}"
    );
    assert!((kcal(first) - 2.54).abs() < 0.01, "{}", kcal(first));
    assert!((kcal(pooled) - 3.53).abs() < 0.01, "{}", kcal(pooled));
    assert!((kcal(second) - 10.37).abs() < 0.01, "{}", kcal(second));
    // With a spin class and no molecule in hand: the pooled figure.
    assert_eq!(
        effective_error_for(&COMPOSITE, CLOSED).to_bits(),
        pooled.to_bits()
    );
    // Still under the reference rung in every row.
    assert!(second < effective_error_for(reference_rung(), CLOSED));
    for row in [Some(Row::FirstRow), Some(Row::SecondRow), None] {
        let open = JobClass { spin: OPEN, row };
        assert!(
            effective_error_in(&COMPOSITE, open).is_infinite(),
            "{row:?}"
        );
        let unknown = JobClass { spin: None, row };
        assert!(
            effective_error_in(&COMPOSITE, unknown).is_infinite(),
            "{row:?}"
        );
    }
    // The other rungs carry the reference rung's term, which has row models
    // of its own for a closed shell (`the_reference_rung_s_claim_is_the_row_class_s`);
    // with no row class they read the spin class alone.
    for rung in LADDER.iter().filter(|rung| !is_composite(rung)) {
        assert_eq!(
            effective_error_in(rung, NO_ROW).to_bits(),
            effective_error_for(rung, CLOSED).to_bits(),
            "{}",
            rung.described()
        );
    }

    // The class is the job's elements, and the term says how it was decided.
    let class_of = |geom: &str| {
        JobClass::of(
            &JobSpec::from_json(&format!(r#"{{"mol":{{"geom":"{geom}"}}}}"#)).expect("spec"),
        )
    };
    assert_eq!(
        class_of("O 0 0 0\\nH 0 0.757 0.587\\nH 0 -0.757 0.587"),
        FIRST
    );
    assert_eq!(class_of("S 0 0 0\\nH 0 0.96 0.92\\nH 0 -0.96 0.92"), SECOND);
    assert_eq!(class_of("Na 0 0 0\\nCl 0 0 2.36"), SECOND);
    assert_eq!(class_of("K 0 0 0\\nH 0 0 2.24"), NO_ROW);
    for (class, says, status) in [
        (
            FIRST,
            "every element of the job is hydrogen to neon",
            "unverified",
        ),
        (SECOND, "heaviest element is sodium to argon", "unverified"),
        (NO_ROW, "has an element past argon", "out_of_domain"),
    ] {
        let selection = selection_in(class, COMPOSITE, 1.0, None, &|_| 1.0).expect("selected");
        assert_eq!(selection.row, class.row);
        let term = selection.contract_term(selection.level.clone());
        let info = term.calibration.as_ref().expect("a record");
        let reasons = info.reasons.join(" | ");
        assert!(reasons.contains("row-class model"), "{reasons}");
        assert!(reasons.contains(says), "{says}: {reasons}");
        let recorded = serde_json::to_value(info.status).expect("status");
        assert_eq!(recorded, status, "{reasons}");
        assert!(estimator::current(
            &qemicore_common::ctx::Ctx::new(),
            &term,
            None
        ));
    }
}

/// **The reference rung's claim is its row class's too.** `MP2/cc-pV[DT]Z`
/// misses second-row closed-shell molecules by far more than first-row ones
/// (P4 by +20.8 kcal/mol), and one closed-shell interval at nominal 90% left
/// those in the excluded tenth. A closed-shell job with a row class takes
/// that class's model; every rung below composes its band with it, so a
/// second-row job's claim widens at each of them and a first-row job's
/// narrows. An open shell and a job with no row class keep the spin-class
/// model they had.
#[test]
fn the_reference_rung_s_claim_is_the_row_class_s() {
    let reference = reference_rung();
    let first = effective_error_in(reference, FIRST);
    let second = effective_error_in(reference, SECOND);
    let pooled = effective_error_for(reference, CLOSED);
    println!(
        "reference claims: first-row {:.2}, closed-shell pooled {:.2}, second-row {:.2} kcal/mol",
        kcal(first),
        kcal(pooled),
        kcal(second)
    );
    assert!((kcal(first) - 10.29).abs() < 0.01, "{}", kcal(first));
    assert!((kcal(pooled) - 11.27).abs() < 0.01, "{}", kcal(pooled));
    assert!((kcal(second) - 23.38).abs() < 0.01, "{}", kcal(second));
    assert_eq!(
        effective_error_in(reference, NO_ROW).to_bits(),
        pooled.to_bits()
    );
    // The composite still claims less than the reference rung in each row.
    assert!(effective_error_in(&COMPOSITE, FIRST) < first);
    assert!(effective_error_in(&COMPOSITE, SECOND) < second);

    // Open shells: the spin-class model, whatever the row.
    let open = effective_error_for(reference, OPEN);
    for row in [Some(Row::FirstRow), Some(Row::SecondRow), None] {
        let class = JobClass { spin: OPEN, row };
        assert_eq!(
            effective_error_in(reference, class).to_bits(),
            open.to_bits(),
            "{row:?}"
        );
    }
    // No spin class in hand: the pooled spin model, whatever the row.
    let unknown = effective_error_for(reference, None);
    let class = JobClass {
        spin: None,
        row: Some(Row::SecondRow),
    };
    assert_eq!(
        effective_error_in(reference, class).to_bits(),
        unknown.to_bits()
    );

    // Every rung measured against the reference moves by exactly the
    // difference of the reference terms: the bands are unchanged.
    for rung in WAVEFUNCTION_LADDER.iter().filter(|rung| *rung != reference) {
        println!(
            "{}: first-row {:.1}, pooled {:.1}, second-row {:.1} kcal/mol",
            rung.described(),
            kcal(effective_error_in(rung, FIRST)),
            kcal(effective_error_for(rung, CLOSED)),
            kcal(effective_error_in(rung, SECOND))
        );
        let band = effective_error_for(rung, CLOSED) - pooled;
        for (class, own) in [(FIRST, first), (SECOND, second)] {
            let claim = effective_error_in(rung, class);
            assert!((claim - (band + own)).abs() < 1e-12, "{}", rung.described());
        }
    }

    // The term says whose model it is and how the class was decided; a
    // stored one is this build's.
    for (class, says, label) in [
        (
            FIRST,
            "every element of the job is hydrogen to neon",
            "first-row",
        ),
        (SECOND, "heaviest element is sodium to argon", "second-row"),
    ] {
        let selection = selection_in(class, *reference, 1.0, None, &|_| 1.0).expect("selected");
        let term = selection.contract_term(selection.level.clone());
        let info = term.calibration.as_ref().expect("a record");
        let reasons = info.reasons.join(" | ");
        assert!(reasons.contains("row-class model"), "{reasons}");
        assert!(
            reasons.contains("closed-shell-substrate-heaviest-row/1"),
            "{reasons}"
        );
        assert!(reasons.contains(says), "{reasons}");
        assert!(
            reasons.contains(&format!("held-out {label} model of MP2/cc-pV[DT]Z")),
            "{reasons}"
        );
        assert_eq!(
            serde_json::to_value(info.status).expect("status"),
            "unverified"
        );
        assert!(estimator::current(
            &qemicore_common::ctx::Ctx::new(),
            &term,
            None
        ));
        let basis = own_basis(reference, class);
        assert!(
            basis.contains(&format!("held-out {label} model")),
            "{basis}"
        );
    }
    // The capabilities document states both figures from the replayed bundle.
    let block = &classes::capabilities()["reference_rows"];
    for (key, own) in [("first_row", first), ("second_row", second)] {
        let plus = block[key]["plus_kcal_mol"].as_f64().expect("a model");
        let minus = block[key]["minus_kcal_mol"].as_f64().expect("a model");
        assert!((plus.max(minus) - kcal(own)).abs() < 1e-9, "{key}");
    }
    assert_eq!(block["rule"], "closed-shell-substrate-heaviest-row/1");
}
