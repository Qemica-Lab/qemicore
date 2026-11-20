//! Final result decoration must not invalidate the native candidate binding.
use super::*;

#[test]
fn selection_header_does_not_inline_the_scientific_payload() {
    // This guards the storage boundary, not the platform's complete call-stack
    // size. Public ensemble/cache tests must still run on normal test stacks.
    assert!(std::mem::size_of::<family_driver::Selected<()>>() < 4096);
    assert!(std::mem::size_of::<family_driver::Selected<()>>() < std::mem::size_of::<CalcResult>());
}

#[test]
fn actual_winner_and_history_move_out_with_identical_payload_and_released_guards() {
    let ctx = Ctx::new();
    let mut fixture = Fixture::new(&ctx);
    let baseline = ctx.memory().used();
    let selected = fixture.run(&ctx, |_, _| Ok(())).unwrap();
    let expected = family_history::payload_hash(&ctx, selected.result()).unwrap();
    let report = selected.report().clone();
    let result = selected.into_result(&ctx).unwrap();
    assert_eq!(ctx.memory().used(), baseline);
    assert_eq!(family_result::history(&result), Some(&report));
    assert_eq!(
        family_history::payload_hash(&ctx, &result).unwrap(),
        expected
    );
    drop(fixture);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn only_the_exact_unique_final_outcome_warning_is_excluded_from_payload_binding() {
    let ctx = Ctx::new();
    let mut fixture = Fixture::new(&ctx);
    let selected = fixture.run(&ctx, |_, _| Ok(())).unwrap();
    let expected = family_history::payload_hash(&ctx, selected.result()).unwrap();
    for outcome in [
        report::Outcome::UnmetAllowance,
        report::Outcome::NoCostableEncoding,
    ] {
        // Synthetic decoration cases; these do not claim native cost outcomes.
        let mut report = selected.report().clone();
        report.outcome = outcome;
        let mut result = selected.result().clone();
        family_result::attach(&mut result, report).unwrap();
        assert_eq!(
            family_history::payload_hash(&ctx, &result).unwrap(),
            expected
        );
        for case in 0..7 {
            let mut bad = result.clone();
            match case {
                0 => {
                    bad.warnings.pop();
                }
                1 => bad.warnings.last_mut().unwrap().message.push('x'),
                2 => bad.warnings.last_mut().unwrap().stage.push('x'),
                3 => {
                    bad.warnings.last_mut().unwrap().severity =
                        qemicore_common::error::Severity::Info;
                }
                4 => bad.warnings.last_mut().unwrap().code.push('x'),
                5 => bad.warnings.push(bad.warnings.last().unwrap().clone()),
                _ => {
                    let warning = bad.warnings.pop().unwrap();
                    bad.warnings.insert(0, warning);
                }
            }
            // Moving to index zero is only a change if other warnings exist.
            if case != 6 || result.warnings.len() > 1 {
                assert!(family_history::payload_hash(&ctx, &bad).is_err(), "{case}");
            }
        }
        let mut altered = result;
        altered.warnings.insert(
            0,
            qemicore_common::error::Warning {
                code: "DIFFERENT_NATIVE_WARNING".into(),
                severity: qemicore_common::error::Severity::Warning,
                stage: "native".into(),
                message: "must remain payload-bound".into(),
            },
        );
        assert_ne!(
            family_history::payload_hash(&ctx, &altered).unwrap(),
            expected
        );
    }
}

#[test]
fn selected_result_decoration_is_single_use_and_cancellable() {
    let ctx = Ctx::new();
    let mut fixture = Fixture::new(&ctx);
    let held = ctx.memory().used();
    let selected = fixture.run(&ctx, |_, _| Ok(())).unwrap();
    let mut value = selected.result().clone();
    family_result::attach(&mut value, selected.report().clone()).unwrap();
    assert!(family_result::attach(&mut value, selected.report().clone()).is_err());
    ctx.cancel_token().cancel();
    assert!(matches!(
        selected.into_result(&ctx),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), held);
}

#[test]
fn finalization_keeps_selected_owners_live_and_releases_them_on_error() {
    let ctx = Ctx::new();
    let mut fixture = Fixture::new(&ctx);
    let baseline = ctx.memory().used();
    for fail in [false, true] {
        let selected = fixture.run(&ctx, |_, _| Ok(())).unwrap();
        let held = ctx.memory().used();
        assert!(held > baseline);
        let value = selected.with_result(&ctx, |result| {
            assert_eq!(ctx.memory().used(), held);
            assert!(family_result::history(&result).is_some());
            if fail {
                Err(QError::InvalidInput {
                    field: "test.finalization".into(),
                    message: "injected failure".into(),
                })
            } else {
                Ok(result)
            }
        });
        assert_eq!(value.is_err(), fail);
        assert_eq!(ctx.memory().used(), baseline);
    }
}
