use super::*;
use qemicore_common::units::Length;

#[test]
fn native_recovered_targets_keep_original_unresolved_attempts_after_selection() {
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
    let original = crystal([[1., 0., 0.], [0.23, 2., 0.], [0.17, 0.31, 4.]], sites);
    search_family(&original, bounds(1e-6, 0.00101), |searches| {
        let ctx = Ctx::new();
        let fits = family::run(
            &ctx,
            &original,
            searches,
            Length::bohr(1e-8),
            family::Limits {
                iterations_per_group: 1,
                ..FIT_LIMITS
            },
        )
        .unwrap();
        let evidence = cross::run(&ctx, &original, &fits, CROSS).unwrap();
        let result = run(&ctx, &original, &evidence, LIMITS).unwrap();
        let mut recovered = 0;
        for candidate in result.candidates() {
            let Some(family::Outcome::Groups(groups)) =
                result.evidence().fits().outcome(candidate.index.frame)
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
        assert!(
            recovered > 0,
            "native donor evidence survives selection without rewriting attempts"
        );
        assert!(std::ptr::eq(result.evidence().fits(), &raw const fits));
        if let Decision::Selected { donor, .. } = result.decision() {
            let witness = result.selected_witness().unwrap();
            assert_eq!(witness.donor(), donor);
            for (old, new) in original.sites().iter().zip(witness.crystal().sites()) {
                let delta = std::array::from_fn(|a| new.fractional[a] - old.fractional[a]);
                let cart = witness.crystal().lattice().cartesian(delta).unwrap();
                assert!(cart.x.hypot(cart.y).hypot(cart.z) <= 0.00101);
            }
        }
    });
}

#[test]
fn native_exact_frame_and_group_rejections_are_retained_without_matrix_placeholders() {
    let original = crystal(
        [[1., 0., 0.], [0.23, 2., 0.], [0.17, 0.31, 4.]],
        vec![
            Site {
                z: 1,
                fractional: [0.; 3],
            },
            Site {
                z: 1,
                fractional: [0.0625, 0., 0.],
            },
            Site {
                z: 8,
                fractional: [0.5, 0., 0.],
            },
        ],
    );
    search_family(&original, bounds(1e-7, 0.04), |searches| {
        let ctx = Ctx::new();
        let fits = family::run(
            &ctx,
            &original,
            searches,
            TOL,
            family::Limits {
                iterations_per_group: 1,
                ..FIT_LIMITS
            },
        )
        .unwrap();
        let evidence = cross::run(&ctx, &original, &fits, CROSS).unwrap();
        let out = run(&ctx, &original, &evidence, LIMITS).unwrap();
        let (mut frames, mut groups) = (0, 0);
        for frame in 0..fits.frame_count() {
            match (
                fits.outcome(frame).unwrap(),
                out.evidence().outcome(frame).unwrap(),
            ) {
                (family::Outcome::Rejected(a), cross::Outcome::Rejected(b)) => {
                    assert_eq!(a, b);
                    frames += 1;
                    assert!(!out.candidates().iter().any(|c| c.index.frame == frame));
                }
                (family::Outcome::Groups(original), cross::Outcome::Groups(checked)) => {
                    for (group, (a, b)) in original.iter().zip(checked).enumerate() {
                        if let family::GroupOutcome::Rejected(a) = a.outcome() {
                            let cross::Group::Rejected(b) = b else {
                                panic!()
                            };
                            assert_eq!(a, b);
                            groups += 1;
                            assert!(
                                !out.candidates()
                                    .iter()
                                    .any(|c| c.index == Index { frame, group })
                            );
                        }
                    }
                }
                _ => panic!("original rejection lineage changed"),
            }
        }
        assert!(frames > 0 && groups > 0);
    });
}

#[test]
fn synthetic_no_donor_metadata_remains_unresolved_and_final_cancellation_is_outer() {
    let original = small();
    search_family(&original, bounds(1e-7, 1e-7), |searches| {
        let owner = Ctx::new();
        let mut fits = family::run(&owner, &original, searches, TOL, FIT_LIMITS).unwrap();
        // Private metadata coverage only: no claim this is native solver exhaustion.
        for outcome in &mut fits.outcomes {
            if let family::Outcome::Groups(groups) = outcome {
                for group in groups {
                    if let family::GroupOutcome::Fitted(w) = &group.outcome {
                        group.outcome =
                            family::GroupOutcome::Unresolved(family::IterationExhaustion {
                                iterations: w.diagnostics().iterations,
                                products: w.diagnostics().products,
                            });
                    }
                }
            }
        }
        let evidence = cross::run(&owner, &original, &fits, CROSS).unwrap();
        assert!(evidence.donors().is_empty());
        let ctx = Ctx::new();
        let out = run(&ctx, &original, &evidence, LIMITS).unwrap();
        assert_eq!(out.decision(), Decision::Unresolved);
        assert!(out.selected_witness().is_none());
        assert_eq!(out.frontier().len(), out.candidates().len());
        assert!(
            out.candidates()
                .iter()
                .all(|c| !c.witnessed && c.dominated_by.is_none())
        );
        drop(out);
        assert_eq!(ctx.memory().used(), 0);
        let running = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            stage: "symmetry/source_selection",
            final_event: true,
        }));
        assert_eq!(
            run(&running, &original, &evidence, LIMITS)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    });
}
