use super::*;

struct Cancel {
    ctx: Ctx,
    stage: Option<u64>,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.strip_prefix(self.ctx.scope()) == Some("/symmetry/automatic")
            && p.iteration == self.stage
        {
            self.ctx.cancel_token().cancel();
        }
    }
}
#[derive(Debug)]
struct Owned(Arc<AtomicUsize>);
impl Drop for Owned {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn entry_every_stage_and_after_consumer_cancellation_drop_all_owned_values() {
    for stage in 0..=7 {
        let ctx = Ctx::new();
        let running = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            stage: Some(stage),
        }));
        if stage == 0 {
            ctx.cancel_token().cancel();
        }
        let called = AtomicUsize::new(0);
        let dropped = Arc::new(AtomicUsize::new(0));
        let result = run(&running, &small([true; 3]), SETTINGS, &LIMITS, |_| {
            called.fetch_add(1, Ordering::SeqCst);
            Ok(Owned(dropped.clone()))
        });
        assert_eq!(result.unwrap_err().code(), "CANCELLED", "stage {stage}");
        let consumed = usize::from(stage == 7);
        assert_eq!(called.load(Ordering::SeqCst), consumed);
        assert_eq!(dropped.load(Ordering::SeqCst), consumed);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn consumer_error_and_consumer_requested_cancellation_propagate_without_leaks() {
    let ctx = Ctx::new();
    let called = AtomicUsize::new(0);
    let error = run(&ctx, &small([true; 3]), SETTINGS, &LIMITS, |_| {
        called.fetch_add(1, Ordering::SeqCst);
        Err::<(), _>(QError::Unsupported {
            what: "consumer sentinel".into(),
            hint: Some("unchanged".into()),
        })
    })
    .unwrap_err();
    assert!(
        matches!(error, QError::Unsupported { what, hint } if what == "consumer sentinel" && hint.as_deref() == Some("unchanged"))
    );
    assert_eq!(called.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.memory().used(), 0);
    let dropped = Arc::new(AtomicUsize::new(0));
    let error = run(&ctx, &small([true; 3]), SETTINGS, &LIMITS, |_| {
        ctx.cancel_token().cancel();
        Ok(Owned(dropped.clone()))
    })
    .unwrap_err();
    assert_eq!(error.code(), "CANCELLED");
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn a_native_unresolved_maximal_candidate_is_consumed_without_a_lower_symmetry_fallback() {
    let positions = [
        [0.125, 0., 0.],
        [-0.125, 0., 0.],
        [0., 0.25, 0.],
        [0., -0.25, 0.],
        [0., 0., 0.375],
        [0., 0., -0.375],
    ];
    let sites = positions
        .into_iter()
        .enumerate()
        .map(|(i, mut fractional)| {
            fractional[0] += if i < 4 { 0.01 } else { -0.01 };
            Site {
                z: if i < 2 {
                    1
                } else if i < 4 {
                    2
                } else {
                    3
                },
                fractional,
            }
        })
        .collect();
    let ctx = Ctx::new();
    let source = Crystal::new(
        &ctx,
        Lattice::new([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(|r| r.map(Length::bohr)))
            .unwrap(),
        [true; 3],
        sites,
    )
    .unwrap();
    let settings = Settings {
        bounds: action_groups::Settings {
            max_principal_strain: 0.01,
            max_site_displacement: Length::bohr(0.012),
        },
        validation_tolerance: Length::bohr(1e-9),
    };
    let limits = Limits {
        fitting: family::Limits {
            iterations_per_group: 1,
            ..LIMITS.fitting
        },
        ..LIMITS
    };
    let called = AtomicUsize::new(0);
    let decision = run(&ctx, &source, settings, &limits, |selected| {
        called.fetch_add(1, Ordering::SeqCst);
        assert!(
            selected.candidates().iter().any(|c| c.witnessed),
            "lower-symmetry witnesses exist"
        );
        assert!(
            selected
                .frontier()
                .iter()
                .any(|&i| !selected.candidates()[i].witnessed)
        );
        assert!(selected.selected_witness().is_none());
        Ok(selected.decision())
    })
    .unwrap();
    assert_eq!(decision, selection::Decision::Unresolved);
    assert_eq!(called.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_one_cycle_family_is_consumed_with_its_recovered_and_unresolved_history() {
    let mut sites = Vec::new();
    for (orbit, seed) in [0.07, -0.07, 0.14, -0.14].into_iter().enumerate() {
        for image in 0..3 {
            let sign = if image == 0 { -1. } else { 1. };
            let error = 0.001 * sign * if orbit < 2 { 1. } else { -1. };
            sites.push(Site {
                z: if orbit < 2 { 1 } else { 2 },
                fractional: [seed + f64::from(image) / 3. + error, 0., 0.],
            });
        }
    }
    let ctx = Ctx::new();
    let original = Crystal::new(
        &ctx,
        Lattice::new([[1., 0., 0.], [0.23, 2., 0.], [0.17, 0.31, 4.]].map(|r| r.map(Length::bohr)))
            .unwrap(),
        [true; 3],
        sites,
    )
    .unwrap();
    let settings = Settings {
        bounds: action_groups::Settings {
            max_principal_strain: 1e-6,
            max_site_displacement: Length::bohr(0.00101),
        },
        validation_tolerance: Length::bohr(1e-8),
    };
    let limits = Limits {
        fitting: family::Limits {
            iterations_per_group: 1,
            ..LIMITS.fitting
        },
        ..LIMITS
    };
    let called = AtomicUsize::new(0);
    let recovered = run(&ctx, &original, settings, &limits, |selected| {
        called.fetch_add(1, Ordering::SeqCst);
        let mut recovered = 0;
        for candidate in selected.candidates() {
            let Some(family::Outcome::Groups(groups)) =
                selected.evidence().fits().outcome(candidate.index.frame)
            else {
                panic!()
            };
            if let family::GroupOutcome::Unresolved(exhaustion) =
                groups[candidate.index.group].outcome()
            {
                assert_eq!(exhaustion.iterations, 1);
                if candidate.witnessed {
                    recovered += 1;
                }
            }
        }
        Ok(recovered)
    })
    .unwrap();
    assert_eq!(called.load(Ordering::SeqCst), 1);
    assert!(recovered > 0);
    assert_eq!(ctx.memory().used(), 0);
}
