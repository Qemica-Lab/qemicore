use super::*;

#[test]
fn native_donors_supply_new_witnesses_without_replacing_unresolved_attempts() {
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
        let out = run(&ctx, &original, &fits, LIMITS).unwrap();
        let (mut recovered, mut nonvalidated) = (0, 0);
        for (frame, outcome) in fits.outcomes.iter().enumerate() {
            let family::Outcome::Groups(groups) = outcome else {
                continue;
            };
            let Outcome::Groups(evidence) = out.outcome(frame).unwrap() else {
                panic!()
            };
            for (group, entry) in groups.iter().enumerate() {
                let Group::Checks { checks, .. } = &evidence[group] else {
                    continue;
                };
                assert_eq!(checks.len(), out.donors().len());
                for check in checks {
                    match check {
                        Check::Validated(w) => {
                            if let family::GroupOutcome::Unresolved(exhaustion) = &entry.outcome {
                                assert_eq!(exhaustion.iterations, 1);
                                assert_eq!(w.target(), Index { frame, group });
                                recovered += 1;
                            }
                            for (old, new) in original.sites().iter().zip(w.crystal().sites()) {
                                let delta =
                                    std::array::from_fn(|a| new.fractional[a] - old.fractional[a]);
                                let cart = w.crystal().lattice().cartesian(delta).unwrap();
                                assert!(cart.x.hypot(cart.y).hypot(cart.z) <= 0.00101);
                            }
                        }
                        Check::NotValidated { .. } => nonvalidated += 1,
                    }
                }
            }
        }
        assert!(
            recovered > 0,
            "full-family donor validates an iteration-unresolved target"
        );
        assert!(
            nonvalidated > 0,
            "weaker donor cannot validate every stronger target"
        );
        assert!(std::ptr::eq(out.fits(), &raw const fits));
    });
}

#[test]
fn exact_frame_and_affine_rejections_remain_in_original_positions() {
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
        let out = run(&ctx, &original, &fits, LIMITS).unwrap();
        let (mut rejected_frames, mut collisions) = (0, 0);
        assert_eq!(out.outcomes.len(), fits.frame_count());
        for (original, checked) in fits.outcomes.iter().zip(&out.outcomes) {
            match (original, checked) {
                (family::Outcome::Rejected(a), Outcome::Rejected(b)) => {
                    assert_eq!(a, b);
                    rejected_frames += 1;
                }
                (family::Outcome::Groups(a), Outcome::Groups(b)) => {
                    assert_eq!(a.len(), b.len());
                    for (original, checked) in a.iter().zip(b) {
                        match (&original.outcome, checked) {
                            (family::GroupOutcome::Rejected(a), Group::Rejected(b)) => {
                                assert_eq!(a, b);
                                collisions += 1;
                            }
                            (
                                family::GroupOutcome::Fitted(_)
                                | family::GroupOutcome::Unresolved(_),
                                Group::Checks { checks, .. },
                            ) => {
                                assert_eq!(checks.len(), out.donors().len());
                            }
                            _ => panic!("group order/outcome changed"),
                        }
                    }
                }
                _ => panic!("frame order/outcome changed"),
            }
        }
        assert!(rejected_frames > 0 && collisions > 0);
    });
}
