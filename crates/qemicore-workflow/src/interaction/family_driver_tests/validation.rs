//! Borrowed validation and fresh native replay are separate trust boundaries.
use super::*;
use qemicore_common::schema::interaction_family::{Candidate, FitObjective};

fn check<'a>(
    ctx: &Ctx,
    fixture: &Fixture<'_>,
    value: &'a report::Selection,
) -> Result<family_validation::Checked<'a>> {
    family_validation::check(
        ctx,
        &fixture.controls,
        2,
        fixture.settings.dependency_threshold,
        value,
    )
}

#[test]
fn actual_both_objective_histories_validate_without_additional_storage() {
    let ctx = Ctx::new();
    let mut fixture = Fixture::new(&ctx);
    for objective in ["factors", "integrals"] {
        let mut request = family_evaluation::controls(2, objective).spec().clone();
        request.thc.as_mut().unwrap().residual_target = Some(0.);
        fixture.controls = family_config::resolve(&request).unwrap();
        let selected = fixture.run(&ctx, |_, _| Ok(())).unwrap();
        let held = ctx.memory().used();
        let checked = check(&ctx, &fixture, selected.report()).unwrap();
        assert!(
            checked
                .matches_native(&ctx, selected.result(), &selected)
                .unwrap()
        );
        assert_eq!(ctx.memory().used(), held);
        // Validation borrows already admitted input and needs no heap workspace.
        let empty = Ctx::new().with_memory_limit(0);
        assert!(check(&empty, &fixture, selected.report()).is_ok());
        assert_eq!(empty.memory().used(), 0);
        let mut different_wire = selected.report().clone();
        different_wire.request.thc.as_mut().unwrap().residual_target = Some(-0.);
        assert_eq!(&different_wire, selected.report()); // ordinary float equality
        assert!(
            !check(&ctx, &fixture, &different_wire)
                .unwrap()
                .matches_native(&ctx, selected.result(), &selected)
                .unwrap()
        );
    }
}

#[test]
fn protocol_shape_order_frame_and_digest_domains_are_checked_before_replay() {
    let ctx = Ctx::new();
    let mut fixture = Fixture::new(&ctx);
    let selected = fixture.run(&ctx, |_, _| Ok(())).unwrap();
    let mutations: &[fn(&mut report::Selection)] = &[
        |v| v.method.push('x'),
        |v| v.limitations.clear(),
        |v| v.candidates.clear(),
        |v| v.candidates.push(v.candidates[0].clone()),
        |v| v.candidates.swap(0, 1),
        |v| v.request.candidates.reverse(),
        |v| v.request.thc = None,
        |v| v.frame.orbitals = usize::MAX,
        |v| v.frame.linear_dependency_threshold *= 2.,
        |v| v.frame.identity_tolerance *= 2.,
        |v| v.frame.metric_residual = f64::NAN,
        |v| v.frame.inverse_residual = 1.,
        |v| v.frame.orthogonalizer_hash = "g".repeat(64),
        |v| v.frame.inverse_map_hash.clear(),
        |v| v.candidates[0].retained_hash = "a".repeat(1 << 20),
        |v| v.candidates[0].resource_frame_hash.clear(),
        |v| v.candidates[0].resource_factors_hash.clear(),
        |v| v.candidates[0].payload_hash.clear(),
        |v| v.selected_candidate = usize::MAX,
        |v| v.selected_encoding = Some(usize::MAX),
        |v| v.provider_met = !v.provider_met,
        |v| v.outcome = report::Outcome::NoCostableEncoding,
    ];
    for (index, amend) in mutations.iter().enumerate() {
        let mut bad = selected.report().clone();
        amend(&mut bad);
        assert!(check(&ctx, &fixture, &bad).is_err(), "mutation {index}");
    }
    assert!(
        family_validation::check(
            &ctx,
            &fixture.controls,
            usize::MAX,
            1e-10,
            selected.report()
        )
        .is_err()
    );
    assert!(
        family_validation::check(&ctx, &fixture.controls, 2, f64::NAN, selected.report()).is_err()
    );
    ctx.cancel_token().cancel();
    assert!(matches!(
        check(&ctx, &fixture, selected.report()),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn bounded_fit_diagnostics_rows_and_comparison_decisions_are_not_trusted() {
    let ctx = Ctx::new();
    let mut fixture = Fixture::new(&ctx);
    let selected = fixture.run(&ctx, |_, _| Ok(())).unwrap();
    let mutations: &[fn(&mut report::Selection)] = &[
        |v| v.candidates[0].candidate = Candidate::Thc { rank: 2 },
        |v| v.candidates[0].fit = v.candidates[1].fit.clone(),
        |v| v.candidates[0].spectral_eigenvectors = Some(usize::MAX),
        |v| v.candidates[0].spectral_eigenvectors = None,
        |v| v.candidates[1].spectral_eigenvectors = Some(0),
        |v| v.candidates[1].fit = None,
        |v| v.candidates[1].fit.as_mut().unwrap().accepted_steps = usize::MAX,
        |v| v.candidates[1].fit.as_mut().unwrap().objective = FitObjective::Integrals,
        |v| v.candidates[1].fit.as_mut().unwrap().relative_residual = f64::INFINITY,
        |v| {
            v.candidates[1]
                .fit
                .as_mut()
                .unwrap()
                .factor_relative_residual = -1.;
        },
        |v| v.candidates[1].fit.as_mut().unwrap().gradient_norm = f64::NAN,
        |v| v.candidates[1].fit.as_mut().unwrap().metric_ratio = 0.,
        |v| v.candidates[1].fit.as_mut().unwrap().metric_ratio = 1.1,
        |v| {
            let f = v.candidates[1].fit.as_mut().unwrap();
            f.relative_residual = 0.;
            f.stop = report::Stop::Stationary;
        },
        |v| v.candidates[0].replacement_bound_ha = Energy::hartree(f64::NAN),
        |v| v.candidates[0].replacement_bound_ha = Energy::hartree(-1.),
        |v| v.candidates[0].provider_met = !v.candidates[0].provider_met,
        |v| v.candidates[0].best_row = Some(usize::MAX),
        |v| {
            let c = &mut v.candidates[0];
            c.rows.push(c.rows[0].clone());
        },
        |v| v.candidates[0].rows[0].rank = usize::MAX,
        |v| v.candidates[0].rows[0].lambda = f64::NAN,
        |v| v.candidates[0].rows[0].toffolis = 0,
        |v| v.candidates[0].rows[0].logical_qubits = 0,
        |v| v.candidates[0].rows[0].steps = 0,
        |v| v.candidates[0].rows[0].toffolis_per_step = 0,
        |v| v.candidates[0].rows[0].eigenvectors = Some(usize::MAX),
        |v| v.candidates[0].rows[0].encoding = report::Encoding::TensorHypercontraction,
    ];
    for (index, amend) in mutations.iter().enumerate() {
        let mut bad = selected.report().clone();
        amend(&mut bad);
        assert!(check(&ctx, &fixture, &bad).is_err(), "mutation {index}");
    }
}

#[test]
fn internally_consistent_hash_changes_still_require_complete_native_replay() {
    let ctx = Ctx::new();
    let mut fixture = Fixture::new(&ctx);
    let selected = fixture.run(&ctx, |_, _| Ok(())).unwrap();
    let replay = fixture.run(&ctx, |_, _| Ok(())).unwrap();
    let checked = check(&ctx, &fixture, selected.report()).unwrap();
    assert!(
        checked
            .matches_native(&ctx, selected.result(), &replay)
            .unwrap()
    );
    let mut stored = selected.result().clone();
    stored.run.cached = true;
    stored.run.wall_seconds += 1.;
    stored.run.intent = Some("caller-only".into());
    assert!(checked.matches_native(&ctx, &stored, &replay).unwrap());
    stored.energy.total += 1e-6;
    assert!(!checked.matches_native(&ctx, &stored, &replay).unwrap());
    let mut coherent = selected.report().clone();
    coherent.candidates[coherent.selected_candidate].payload_hash =
        family_history::payload_hash(&ctx, &stored).unwrap();
    assert!(
        !check(&ctx, &fixture, &coherent)
            .unwrap()
            .matches_native(&ctx, &stored, &replay)
            .unwrap()
    );
    for candidate in 0..selected.report().candidates.len() {
        let mut altered = selected.report().clone();
        altered.candidates[candidate].payload_hash = "0".repeat(64);
        let accepted_shape = check(&ctx, &fixture, &altered).unwrap();
        assert!(
            !accepted_shape
                .matches_native(&ctx, selected.result(), &replay)
                .unwrap()
        );
    }
    let mut altered = selected.report().clone();
    altered.frame.orthogonalizer_hash = "0".repeat(64);
    assert!(
        !check(&ctx, &fixture, &altered)
            .unwrap()
            .matches_native(&ctx, selected.result(), &replay)
            .unwrap()
    );
    ctx.cancel_token().cancel();
    assert!(matches!(
        checked.matches_native(&ctx, selected.result(), &replay),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn explicit_unsuccessful_fallback_histories_keep_provider_status_separate() {
    let ctx = Ctx::new();
    let mut fixture = Fixture::new(&ctx);
    let selected = fixture.run(&ctx, |_, _| Ok(())).unwrap();
    let mut value = selected.report().clone();
    for entry in &mut value.candidates {
        entry.rows.clear();
        entry.best_row = None;
        entry.replacement_bound_ha = Energy::hartree(0.);
        entry.provider_met = true;
    }
    value.selected_candidate = 0;
    value.selected_encoding = None;
    value.provider_met = true;
    value.outcome = report::Outcome::NoCostableEncoding;
    assert!(check(&ctx, &fixture, &value).is_ok());
    value.outcome = report::Outcome::Met;
    assert!(check(&ctx, &fixture, &value).is_err());
    let mut value = selected.report().clone();
    let mut decision = family_decision::Decision::new(value.request.replacement_target_ha).unwrap();
    for entry in &mut value.candidates {
        entry.replacement_bound_ha =
            Energy::hartree(value.request.replacement_target_ha.as_hartree() * 2.);
        let (choice, _) = decision
            .consider_recorded(&ctx, entry.replacement_bound_ha, &entry.rows)
            .unwrap();
        entry.best_row = choice.row;
        entry.provider_met = false;
    }
    let choice = decision.choice().unwrap();
    value.selected_candidate = choice.candidate;
    value.selected_encoding = choice.row;
    value.provider_met = false;
    value.outcome = report::Outcome::UnmetAllowance;
    assert!(check(&ctx, &fixture, &value).is_ok());
    // Such edits are consistent declarations, but do not match actual native work.
    assert!(
        !check(&ctx, &fixture, &value)
            .unwrap()
            .matches_native(&ctx, selected.result(), &selected)
            .unwrap()
    );
}
