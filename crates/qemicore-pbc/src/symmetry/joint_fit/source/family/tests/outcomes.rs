use super::*;

#[test]
fn complete_family_preserves_lineage_physical_witnesses_and_three_pass_counts() {
    let source = doubled();
    let settings = bounds(1e-7, 1e-7);
    family(&source, settings, |searches| {
        let ctx = Ctx::new();
        let out = run(&ctx, &source, searches, TOL, LIMITS).unwrap();
        assert!(std::ptr::eq(out.searches(), searches));
        assert_eq!(out.source_hash(), source.content_hash(&ctx).unwrap());
        assert_eq!(out.frame_count(), 2);
        assert_eq!(out.group_count(), searches.group_count());
        assert!(out.outcome(out.frame_count()).is_none());
        let mut expected = Work::default();
        for fi in 0..out.frame_count() {
            let Outcome::Groups(groups) = out.outcome(fi).unwrap() else {
                panic!("exact frame")
            };
            let primitive_searches::Outcome::Candidates(c) = searches.outcome(fi).unwrap() else {
                panic!("candidates")
            };
            assert_eq!(groups.len(), c.groups().group_count());
            for (gi, group) in groups.iter().enumerate() {
                let GroupOutcome::Fitted(w) = group.outcome() else {
                    panic!("exact fit")
                };
                assert_eq!(
                    (w.source_hash(), w.frame_index(), w.group_index()),
                    (out.source_hash(), fi, gi)
                );
                independent_witness(&source, c, w, settings);
                let cw = group.canonical_work().unwrap();
                let rw = group.constraint_work().unwrap();
                let d = w.diagnostics();
                let m = u64::try_from(c.groups().group(gi).unwrap().len()).unwrap();
                let p = u64::try_from(c.representatives().len()).unwrap();
                let products = m * m * (2 * p + 1);
                assert_eq!(cw.products, products);
                assert_eq!(d.products, products);
                assert_eq!(cw.pair_tests, m * (m - 1) / 2);
                assert_eq!(rw.rows, 3 * (2 + m * p));
                expected.products += 3 * products;
                expected.classification_products += products;
                expected.canonical_products += products;
                expected.fitting_products += products;
                expected.pair_tests += cw.pair_tests;
                expected.rows += rw.rows;
                expected.reductions += rw.reductions;
                expected.iterations += u64::from(d.iterations);
            }
        }
        assert_eq!(out.work(), expected);
        assert_eq!(source.content_hash(&ctx).unwrap(), out.source_hash());
    });
}

fn independent_witness(
    source: &Crystal,
    c: &crate::symmetry::primitive_search::Candidates<'_>,
    w: &Witness<'_>,
    settings: action_groups::Settings,
) {
    assert_eq!(w.crystal().sites().len(), source.sites().len());
    assert_eq!(w.fractional_corrections().len(), source.sites().len());
    // The doubled orthogonal source gives an analytic inverse. Its symmetric
    // Cartesian stretch is bounded by the Frobenius norm, without production eigensolves.
    let b = w.crystal().lattice().vectors_bohr();
    let scales = [2., 4., 8.];
    let mut norm = 0.;
    for (i, row) in b.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let delta = value / scales[i] - if i == j { 1. } else { 0. };
            norm += delta * delta;
        }
    }
    assert!(norm.sqrt() <= settings.max_principal_strain);
    for (i, (old, new)) in source.sites().iter().zip(w.crystal().sites()).enumerate() {
        assert_eq!(old.z, new.z);
        let correction = std::array::from_fn(|a| new.fractional[a] - old.fractional[a]);
        assert_eq!(
            correction.map(f64::to_bits),
            w.fractional_corrections()[i].map(f64::to_bits)
        );
        let cart = w.crystal().lattice().cartesian(correction).unwrap();
        assert!(cart.x.hypot(cart.y).hypot(cart.z) <= settings.max_site_displacement.as_bohr());
    }
    let members = c.groups().group(w.group_index()).unwrap();
    assert_eq!(w.translations().len(), members.len());
    for (g, &member) in members.iter().enumerate() {
        let action = c.groups().action(member).unwrap();
        for (i, image) in action.images.iter().enumerate() {
            let x = w.primitive().sites()[i].fractional;
            let target = w.primitive().sites()[image.target].fractional;
            let residual = std::array::from_fn(|a| {
                f64::from(action.rotation[a][0]) * x[0]
                    + f64::from(action.rotation[a][1]) * x[1]
                    + f64::from(action.rotation[a][2]) * x[2]
                    + w.translations()[g][a]
                    - target[a]
                    - f64::from(image.shift[a])
            });
            let cart = w.primitive().lattice().cartesian(residual).unwrap();
            assert!(cart.x.hypot(cart.y).hypot(cart.z) <= TOL.as_bohr());
        }
    }
}

#[test]
fn exact_frame_rejections_and_affine_collisions_remain_in_input_order() {
    let source = crystal(
        [[1., 0., 0.], [0., 2., 0.], [0., 0., 4.]],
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
    family(&source, bounds(1e-7, 0.04), |searches| {
        let ctx = Ctx::new();
        let out = run(
            &ctx,
            &source,
            searches,
            TOL,
            Limits {
                iterations_per_group: 1,
                ..LIMITS
            },
        )
        .unwrap();
        let (mut rejected_frames, mut collisions, mut classification, mut faithful) = (0, 0, 0, 0);
        for fi in 0..out.frame_count() {
            match out.outcome(fi).unwrap() {
                Outcome::Rejected(r) => {
                    let primitive_searches::Outcome::Rejected(original) =
                        searches.outcome(fi).unwrap()
                    else {
                        panic!("original rejection")
                    };
                    assert_eq!(r, original);
                    rejected_frames += 1;
                }
                Outcome::Groups(groups) => {
                    let primitive_searches::Outcome::Candidates(c) = searches.outcome(fi).unwrap()
                    else {
                        panic!("candidates")
                    };
                    assert_eq!(groups.len(), c.groups().group_count());
                    for (gi, group) in groups.iter().enumerate() {
                        let mut rotations = Vec::new();
                        let mut images = Vec::new();
                        for &member in c.groups().group(gi).unwrap() {
                            let a = c.groups().action(member).unwrap();
                            rotations.push(*a.rotation);
                            images.extend_from_slice(a.images);
                        }
                        let resolved = lifted::run(
                            &ctx,
                            &rotations,
                            &images,
                            c.representatives().len(),
                            u64::MAX,
                        )
                        .unwrap();
                        let m = u64::try_from(rotations.len()).unwrap();
                        let products =
                            m * m * (2 * u64::try_from(c.representatives().len()).unwrap() + 1);
                        classification += products;
                        if let GroupOutcome::Rejected(w) = group.outcome() {
                            assert!(w.first < w.second);
                            assert_eq!(rotations[w.first], rotations[w.second]);
                            assert_eq!(resolved.denominator(), w.denominator);
                            for index in [w.first, w.second] {
                                assert_eq!(
                                    resolved.translation_numerators()[index]
                                        .map(|v| v.rem_euclid(i64::from(w.denominator))),
                                    w.residue
                                );
                            }
                            assert!(
                                group.canonical_work().is_none()
                                    && group.constraint_work().is_none()
                            );
                            collisions += 1;
                        } else {
                            faithful += products;
                        }
                    }
                }
            }
        }
        assert!(rejected_frames > 0 && collisions > 0);
        assert_eq!(out.work().classification_products, classification);
        assert_eq!(out.work().canonical_products, faithful);
        assert_eq!(out.work().fitting_products, faithful);
        assert_eq!(out.work().products, classification + 2 * faithful);
    });
}

#[test]
fn bounded_family_retains_fitted_and_iteration_unresolved_competitors() {
    let points = [
        [0.125, 0., 0.],
        [-0.125, 0., 0.],
        [0., 0.25, 0.],
        [0., -0.25, 0.],
        [0., 0., 0.375],
        [0., 0., -0.375],
    ];
    let sites = points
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
    let source = crystal([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], sites);
    family(&source, bounds(0.01, 0.012), |searches| {
        let ctx = Ctx::new();
        let out = run(
            &ctx,
            &source,
            searches,
            TOL,
            Limits {
                iterations_per_group: 1,
                ..LIMITS
            },
        )
        .unwrap();
        let (mut fitted, mut unresolved) = (0, 0);
        for fi in 0..out.frame_count() {
            if let Outcome::Groups(groups) = out.outcome(fi).unwrap() {
                for group in groups {
                    match group.outcome() {
                        GroupOutcome::Fitted(w) => {
                            assert_eq!(w.diagnostics().iterations, 1);
                            fitted += 1;
                        }
                        GroupOutcome::Unresolved(e) => {
                            assert_eq!(e.iterations, 1);
                            unresolved += 1;
                        }
                        GroupOutcome::Rejected(_) => panic!("faithful fixture"),
                    }
                }
            }
        }
        assert!(fitted > 0 && unresolved > 0);
        assert_eq!(fitted + unresolved, out.group_count());
        assert_eq!(
            out.work().iterations,
            u64::try_from(out.group_count()).unwrap()
        );
    });
}
