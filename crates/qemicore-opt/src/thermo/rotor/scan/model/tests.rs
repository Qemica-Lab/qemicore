use super::*;
use std::{cell::Cell, f64::consts::TAU};

fn controls() -> Settings {
    Settings {
        harmonics: 4,
        relative_tolerance: 1e-10,
    }
}

fn scan_settings() -> super::super::Settings {
    super::super::Settings {
        points: 25,
        harmonics: 4,
        symmetry: 1,
        tolerance: Energy::hartree(1e-10),
        callback_workspace_bytes: 1 << 20,
    }
}

fn analytic(
    scan: super::super::Settings,
    settings: Settings,
    inertia: impl Fn(f64) -> f64,
    closure: Option<f64>,
) -> Model {
    validate(settings, scan).unwrap();
    fit::build(
        &Ctx::new(),
        settings,
        scan,
        Energy::hartree(-40.),
        Potential {
            offset: Energy::hartree(0.),
            coefficients: vec![],
        },
        |i| inertia(TAU * i as f64 / scan.points as f64),
        |i| inertia(TAU * (i as f64 + 0.5) / scan.points as f64),
        closure.unwrap_or_else(|| inertia(TAU)),
    )
    .unwrap()
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a} versus {b}; tolerance {tolerance}"
    );
}

fn metric(theta: f64) -> f64 {
    1000. * (1. + 0.2 * (theta - 0.3).cos()).powi(2)
}

#[test]
fn exact_sine_cosine_metric_matches_dense_values_and_arc_length_spectrum() {
    let model = analytic(scan_settings(), controls(), metric, None);
    assert_eq!(status(true, Some(&model)), Status::ObservedAgreement);
    close(model.inertia().mean, 1020., 1e-10);
    for (i, amplitude) in [400., 20.].iter().enumerate() {
        let (s, c) = (0.3 * (i + 1) as f64).sin_cos();
        close(model.inertia().coefficients[i][0], amplitude * c, 1e-10);
        close(model.inertia().coefficients[i][1], amplitude * s, 1e-10);
    }
    for i in 0..1000 {
        let theta = TAU * (f64::from(i) + 0.17) / 1000.;
        close(
            model.evaluate_inertia(Angle::radians(theta)).unwrap(),
            metric(theta),
            1e-9,
        );
    }
    let result = variable::run(
        &Ctx::new(),
        model.inertia(),
        model.potential.fourier(),
        variable::Settings {
            cutoff: 24,
            symmetry: 1,
            points: 257,
            energy_tolerance: Energy::hartree(1e-10),
            overlap_tolerance: 1e-10,
        },
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    for (i, &level) in result
        .spectrum
        .levels_relative_to_offset()
        .iter()
        .take(21)
        .enumerate()
    {
        close(level, i.div_ceil(2).pow(2) as f64 / 2000., 1e-9);
    }
}

#[test]
fn midpoint_alias_symmetry_and_full_turn_closure_are_independent_gates() {
    let mut scan = scan_settings();
    scan.points = 9;
    let fit_controls = Settings {
        harmonics: 2,
        ..controls()
    };
    let alias = analytic(scan, fit_controls, |x| 1000. + 100. * (10. * x).cos(), None);
    assert!(alias.diagnostics.training_error < 1e-12);
    assert!(alias.diagnostics.midpoint_error > 0.1);
    assert_eq!(status(true, Some(&alias)), Status::InertiaMismatch);
    scan.symmetry = 2;
    let symmetry = analytic(scan, fit_controls, |x| 1000. + 100. * x.cos(), None);
    assert_eq!(symmetry.inertia().coefficients[0].map(f64::to_bits), [0; 2]);
    assert!(!symmetry.diagnostics.fit_accepted);
    let closure = analytic(scan_settings(), controls(), metric, Some(metric(0.) * 1.05));
    assert!(closure.diagnostics.training_error < 1e-12);
    assert!(closure.diagnostics.midpoint_error < 1e-12);
    close(closure.diagnostics.closure_error, 0.05, 1e-12);
    close(closure.diagnostics.full_turn_error, 0.05, 1e-12);
    assert_eq!(status(true, Some(&closure)), Status::InertiaMismatch);
}

#[test]
fn positive_samples_do_not_bypass_the_conservative_quantizer_envelope() {
    let model = analytic(
        scan_settings(),
        controls(),
        |x| 1000. * (1. + 0.9 * x.cos()).powi(2),
        None,
    );
    assert!(model.diagnostics.fit_accepted);
    assert!(!model.diagnostics.envelope_accepted);
    assert!(model.diagnostics.envelope.lower < 0.);
    assert_eq!(status(true, Some(&model)), Status::UnsupportedInertia);
    let result = Construction {
        status: Status::UnsupportedInertia,
        source: (),
        model: Some(model),
    };
    assert_eq!(
        result.into_accepted().unwrap_err().code(),
        "TARGET_UNREACHABLE"
    );
}

#[test]
fn mass_and_angular_origin_transformations_preserve_the_fitted_metric() {
    let baseline = analytic(scan_settings(), controls(), metric, None);
    for scale in [1e-100, 3., 1e100] {
        let scaled = analytic(scan_settings(), controls(), |x| scale * metric(x), None);
        assert_eq!(status(true, Some(&scaled)), Status::ObservedAgreement);
        close(scaled.inertia().mean / scale, baseline.inertia().mean, 1e-9);
        for (a, b) in scaled
            .inertia()
            .coefficients
            .iter()
            .zip(baseline.inertia().coefficients)
        {
            for (&a, &b) in a.iter().zip(b) {
                close(a / scale, b, 1e-9);
            }
        }
    }
    let shifted = analytic(scan_settings(), controls(), |x| metric(x + 0.71), None);
    for i in 0..100 {
        let theta = TAU * f64::from(i) / 100.;
        close(
            shifted.evaluate_inertia(Angle::radians(theta)).unwrap(),
            metric(theta + 0.71),
            1e-9,
        );
    }
}

fn rigid(
    ctx: &Ctx,
    scan: super::super::Settings,
    settings: Settings,
) -> Result<Construction<super::super::Scan>> {
    let (mol, graph, masses) = super::super::tests::molecule(false);
    run(
        ctx,
        &mol,
        &graph,
        [0, 1],
        &masses,
        scan,
        settings,
        |_, m| {
            let theta = m.atoms[3].position.y.atan2(m.atoms[3].position.x);
            Ok(Energy::hartree(-40. + 0.002 * theta.sin()))
        },
    )
}

#[test]
fn native_rigid_construction_preserves_reference_and_matches_independent_geometry() {
    let scan = super::super::Settings {
        points: 65,
        ..scan_settings()
    };
    let settings = Settings {
        harmonics: 16,
        relative_tolerance: 1e-6,
    };
    let ctx = Ctx::new().with_memory_limit(workspace_bytes(scan, settings).unwrap());
    let result = rigid(&ctx, scan, settings)
        .unwrap()
        .into_accepted()
        .unwrap();
    let model = result.model.unwrap();
    close(
        model.reference_energy.as_hartree(),
        result.source.reference_energy.as_hartree(),
        0.,
    );
    assert_eq!(
        format!("{:?}", model.potential),
        format!("{:?}", result.source.potential)
    );
    let (mol, graph, masses) = super::super::tests::molecule(false);
    for theta in [0.17, 1.35, 3.71, 5.27] {
        let direct = super::super::super::geometry::run(
            &ctx,
            &mol,
            &graph,
            [0, 1],
            &masses,
            Angle::radians(theta),
        )
        .unwrap();
        let predicted = model.evaluate_inertia(Angle::radians(theta)).unwrap();
        assert!(
            (predicted - direct.inertia_au).abs() / model.diagnostics.reference_inertia_au < 1e-6
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn fresh_source_mismatch_is_retained_even_when_inertia_fits() {
    let (mol, graph, masses) = super::super::tests::molecule(true);
    let scan = super::super::Settings {
        harmonics: 0,
        ..scan_settings()
    };
    let result = run(
        &Ctx::new(),
        &mol,
        &graph,
        [0, 1],
        &masses,
        scan,
        controls(),
        |_, m| Ok(Energy::hartree(m.atoms[5].position.y)),
    )
    .unwrap();
    assert_eq!(result.status, Status::SourceMismatch);
    assert!(result.model.as_ref().unwrap().diagnostics.fit_accepted);
    assert_eq!(result.source.status, super::super::Status::SamplingMismatch);
    assert!(result.into_accepted().is_err());
}

#[test]
fn malformed_controls_and_short_or_occupied_parent_fail_before_callbacks() {
    let (mol, graph, masses) = super::super::tests::molecule(true);
    let scan = scan_settings();
    let mut bad = controls();
    for case in 0..5 {
        match case {
            0 => bad.harmonics = 65,
            1 => bad.harmonics = 12,
            2 => {
                bad = Settings {
                    relative_tolerance: 0.,
                    ..controls()
                }
            }
            3 => bad.relative_tolerance = f64::NAN,
            _ => bad.relative_tolerance = 1.1,
        }
        assert!(
            run(
                &Ctx::new(),
                &mol,
                &graph,
                [0, 1],
                &masses,
                scan,
                bad,
                |_, _| panic!("invalid controls reached callback")
            )
            .is_err()
        );
    }
    let bytes = workspace_bytes(scan, controls()).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        rigid(&ctx, scan, controls()).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    assert_eq!(
        rigid(&Ctx::new().with_memory_limit(bytes - 1), scan, controls())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    rigid(&ctx, scan, controls()).unwrap();
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn callback_caps_errors_and_final_progress_cancellation_return_no_partial_model() {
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
    let scan = scan_settings();
    let (mol, graph, masses) = super::super::tests::molecule(true);
    let ctx = Ctx::new();
    let calls = Cell::new(0);
    for case in 0..3 {
        let result = run(
            &ctx,
            &mol,
            &graph,
            [0, 1],
            &masses,
            scan,
            controls(),
            |child, _| {
                calls.set(calls.get() + 1);
                match case {
                    0 => {
                        let _over = child.reserve_memory(scan.callback_workspace_bytes + 1)?;
                        unreachable!()
                    }
                    1 => Err(invalid("deliberate callback failure")),
                    _ => Ok(Energy::hartree(f64::NAN)),
                }
            },
        );
        assert!(result.is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_eq!(calls.get(), 3);
    let live = ctx.clone().with_progress(Arc::new(Cancel(ctx.clone())));
    assert_eq!(
        rigid(&live, scan, controls()).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        rigid(&ctx, scan, controls()).unwrap_err().code(),
        "CANCELLED"
    );
}

#[test]
fn maximum_fit_domain_and_invalid_evaluation_are_explicit() {
    let scan = super::super::Settings {
        points: 513,
        harmonics: 64,
        ..scan_settings()
    };
    let model = analytic(
        scan,
        Settings {
            harmonics: 64,
            ..controls()
        },
        |x| 1000. + 10. * (64. * x).sin(),
        None,
    );
    assert_eq!(status(true, Some(&model)), Status::ObservedAgreement);
    assert_eq!(model.inertia().coefficients.len(), 64);
    close(model.inertia().coefficients[63][1], 10., 1e-9);
    for theta in [f64::NAN, f64::INFINITY, TAU + 0.01] {
        assert!(model.evaluate_inertia(Angle::radians(theta)).is_err());
    }
}

#[test]
fn independent_workers_preserve_full_native_construction_bits() {
    let once = || {
        format!(
            "{:?}",
            rigid(&Ctx::new(), scan_settings(), controls()).unwrap()
        )
    };
    let expected = once();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(once)).collect();
            for h in handles {
                assert_eq!(h.join().unwrap(), expected);
            }
        });
    }
}
