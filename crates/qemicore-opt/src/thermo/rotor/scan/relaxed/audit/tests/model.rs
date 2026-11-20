use super::*;
use crate::thermo::rotor::scan::model;

fn controls() -> model::Settings {
    model::Settings {
        harmonics: 8,
        relative_tolerance: 1e-5,
    }
}

#[test]
fn fresh_relaxed_model_matches_independent_audit_and_ignores_source_summaries() {
    let mut scan_controls = fixture::settings();
    scan_controls.scan.points = 33;
    let mut source =
        fixture::scan(&Ctx::new(), scan_controls, |_, m| Ok(fixture::coupled(m))).unwrap();
    source.status = Status::SamplingMismatch;
    source.diagnostics.training_error = Energy::hartree(f64::NAN);
    source.potential = flat(5).potential;
    let (_, _, masses) = fixture::fixture();
    let bytes = model::relaxed_workspace_bytes(source.settings, settings(), controls()).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let calls = Cell::new(0);
    let result = model::run_relaxed(
        &ctx,
        &source,
        &masses,
        settings(),
        controls(),
        |child, m| {
            calls.set(calls.get() + 1);
            derivatives(child, m)
        },
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    assert_eq!(calls.get(), 67);
    let independent = run(&ctx, &source, &masses, settings(), derivatives).unwrap();
    assert_eq!(format!("{:?}", result.source), format!("{independent:?}"));
    let fitted = result.model.unwrap();
    assert_eq!(fitted.reference_energy, independent.reference_energy);
    assert_eq!(
        format!("{:?}", fitted.potential),
        format!("{:?}", independent.potential)
    );
    for p in independent
        .training
        .iter()
        .chain(&independent.midpoints)
        .chain([&independent.closure])
    {
        let expected = p.analysis.metric.as_ref().unwrap().inertia_au;
        let observed = fitted.evaluate_inertia(p.displacement).unwrap();
        assert!(
            (expected - observed).abs() / fitted.diagnostics.reference_inertia_au
                <= controls().relative_tolerance
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn negative_or_unresolved_fresh_metric_never_manufactures_a_model() {
    let source = flat(5);
    let (_, _, masses) = fixture::fixture();
    for factor in [-1., 0.] {
        let calls = Cell::new(0);
        let result = model::run_relaxed(
            &Ctx::new(),
            &source,
            &masses,
            settings(),
            model::Settings {
                harmonics: 0,
                ..controls()
            },
            |ctx, m| {
                let i = calls.get();
                calls.set(i + 1);
                let mut d = quadratic(ctx, m)?;
                if i == 1 {
                    for row in 0..d.hessian.rows() {
                        for col in 0..d.hessian.cols() {
                            d.hessian.set(row, col, factor * d.hessian.get(row, col));
                        }
                    }
                }
                Ok(d)
            },
        )
        .unwrap();
        assert_eq!(calls.get(), 11);
        assert_eq!(result.status, model::Status::SourceMismatch);
        assert!(result.model.is_none());
        assert_eq!(
            result.source.diagnostics.negative_points + result.source.diagnostics.unresolved_points,
            1
        );
        assert!(result.into_accepted().is_err());
    }
}

#[test]
fn relaxed_admission_callback_and_final_cancellation_release_full_peak() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("scan_model") && p.iteration.is_none() {
                self.0.cancel_token().cancel();
            }
        }
    }
    let source = flat(5);
    let (_, _, masses) = fixture::fixture();
    let fit = model::Settings {
        harmonics: 0,
        ..controls()
    };
    let bytes = model::relaxed_workspace_bytes(source.settings, settings(), fit).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        model::run_relaxed(&ctx, &source, &masses, settings(), fit, |_, _| panic!(
            "unfunded callback"
        ))
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    assert_eq!(
        model::run_relaxed(
            &Ctx::new().with_memory_limit(bytes - 1),
            &source,
            &masses,
            settings(),
            fit,
            quadratic
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert!(
        model::run_relaxed(
            &ctx,
            &source,
            &masses,
            settings(),
            controls(),
            |_, _| panic!("invalid fit")
        )
        .is_err()
    );
    assert!(
        model::run_relaxed(&ctx, &source, &masses, settings(), fit, |child, _| {
            let _over = child.reserve_memory(settings().callback_workspace_bytes + 1)?;
            unreachable!()
        })
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    model::run_relaxed(&ctx, &source, &masses, settings(), fit, quadratic).unwrap();
    let live = ctx.clone().with_progress(Arc::new(Cancel(ctx.clone())));
    assert_eq!(
        model::run_relaxed(&live, &source, &masses, settings(), fit, quadratic)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
