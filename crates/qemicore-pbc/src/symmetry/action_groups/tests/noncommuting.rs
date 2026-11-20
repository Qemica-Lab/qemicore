use super::*;

fn multiply(a: [[i32; 3]; 3], b: [[i32; 3]; 3]) -> [[i32; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn act(r: [[i32; 3]; 3], f: [i32; 3]) -> [i32; 3] {
    r.map(|row| (0..3).map(|j| row[j] * f[j]).sum())
}

struct Fixture {
    rotations: Vec<[[i32; 3]; 3]>,
    translations: Vec<[i32; 3]>,
    sites: Vec<[i32; 3]>,
}

fn fixture(shear: i32) -> Fixture {
    // Independent integer orbit construction from an origin-shifted screw
    // and a half turn; no Hall data, floating candidate bounds or carry solver.
    let p = [[1, shear, 0], [0, 1, 0], [0, 0, 1]];
    let inverse = [[1, -shear, 0], [0, 1, 0], [0, 0, 1]];
    let origin = [692, 868, 476];
    let mut rotations = Vec::new();
    let mut translations = Vec::new();
    for coset in [
        Operation::IDENTITY.rotation,
        [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
    ] {
        let mut power = Operation::IDENTITY.rotation;
        for k in 0..4 {
            let r = multiply(power, coset);
            let ro = act(r, origin);
            let t = std::array::from_fn(|a| origin[a] - ro[a] + if a == 2 { k * 1024 } else { 0 });
            rotations.push(multiply(multiply(p, r), inverse));
            translations.push(act(p, t));
            power = multiply(power, [[0, -1, 0], [1, 0, 0], [0, 0, 1]]);
        }
    }
    let seed = act(p, [1240, 1800, 2152]);
    let sites: Vec<[i32; 3]> = rotations
        .iter()
        .zip(&translations)
        .map(|(&r, t)| {
            let f = act(r, seed);
            std::array::from_fn(|a| (f[a] + t[a]).rem_euclid(4096))
        })
        .collect();
    Fixture {
        rotations,
        translations,
        sites,
    }
}

fn screws(shear: i32, anchor: usize) -> Vec<Action> {
    let Fixture {
        rotations,
        translations,
        sites,
    } = fixture(shear);
    let mut actions: Vec<_> = rotations
        .into_iter()
        .zip(translations)
        .map(|(rotation, t)| {
            let mut images: Vec<_> = sites
                .iter()
                .map(|&f| {
                    let f = act(rotation, f);
                    let transformed: [i32; 3] = std::array::from_fn(|a| f[a] + t[a]);
                    let target = sites
                        .iter()
                        .position(|f| *f == transformed.map(|v| v.rem_euclid(4096)))
                        .unwrap();
                    SiteImage {
                        target,
                        shift: std::array::from_fn(|a| (transformed[a] - sites[target][a]) / 4096),
                    }
                })
                .collect();
            let base = images[anchor].shift;
            for image in &mut images {
                image.shift = std::array::from_fn(|a| image.shift[a] - base[a]);
            }
            Action { rotation, images }
        })
        .collect();
    actions.sort_unstable_by(Action::compare);
    actions
}

#[test]
fn complete_noisy_search_retains_known_screws_in_both_handednesses() {
    let ctx = Ctx::new();
    let h = 2.0_f64.powi(-18);
    let delta = 2.0_f64.powi(-10);
    let settings = Settings {
        max_principal_strain: 2.0_f64.powi(-9),
        max_site_displacement: Length::bohr(4. * h),
    };
    for shear in [0, 5, -5] {
        let exact = fixture(shear);
        let expected = screws(shear, 0);
        for hand in [1., -1.] {
            // F=diag(1,1/(1+delta),1) restores the exact tetragonal metric.
            // Each x-only site error needs at most 3*h Bohr correction in it.
            let basis = [
                [3. * hand, 0., 0.],
                [-3. * hand * f64::from(shear), 3. * (1. + delta), 0.],
                [0., 0., 5.],
            ];
            let sites = exact
                .sites
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    let error = match i % 3 {
                        0 => -h,
                        1 => 0.,
                        _ => h,
                    };
                    Site {
                        z: 1,
                        fractional: std::array::from_fn(|a| {
                            f64::from(f[a]) / 4096. + if a == 0 { error } else { 0. }
                        }),
                    }
                })
                .collect();
            let crystal = Crystal::new(
                &ctx,
                Lattice::new(basis.map(|v| v.map(Length::bohr))).unwrap(),
                [true; 3],
                sites,
            )
            .unwrap();
            let before = crystal.content_hash(&ctx).unwrap();
            let out = run(
                &ctx,
                &crystal,
                settings,
                Limits {
                    actions: 256,
                    groups: 512,
                    ..LIMITS
                },
            )
            .unwrap();
            let mut members: Vec<_> = expected
                .iter()
                .map(|expected| {
                    out.actions
                        .binary_search_by(|a| a.compare(expected))
                        .expect("true normalized action was lost")
                })
                .collect();
            members.sort_unstable();
            assert!(
                out.members.binary_search(&members).is_ok(),
                "known screw group lost at shear={shear}, hand={hand}"
            );
            assert_eq!(crystal.content_hash(&ctx).unwrap(), before);
        }
    }
}

#[test]
fn noncommuting_screws_close_in_sheared_frames_with_nonzero_anchors() {
    let ctx = Ctx::new();
    for shear in [0, 5, -5] {
        for anchor in [0, 4] {
            let actions = screws(shear, anchor);
            let groups =
                closure::enumerate(&ctx, &actions, anchor, LIMITS, &mut Work::default()).unwrap();
            // D4: identity, five C2 groups, one C4, two V4 and the full group.
            assert_eq!(groups.len(), 10);
            for (order, count) in [(1, 1), (2, 5), (4, 3), (8, 1)] {
                assert_eq!(groups.iter().filter(|g| g.len() == order).count(), count);
            }
            let rotations: Vec<_> = actions.iter().map(|a| a.rotation).collect();
            let images: Vec<_> = actions
                .iter()
                .flat_map(|a| a.images.iter().copied())
                .collect();
            let resolved = lifted::run(&ctx, &rotations, &images, 8, 1088).unwrap();
            assert_eq!(resolved.denominator(), 8);
            assert!((0..8).any(|g| {
                (0..8).any(|h| resolved.products()[8 * g + h] != resolved.products()[8 * h + g])
            }));
            for a in &actions {
                assert_eq!(a.images[anchor].shift, [0; 3]);
            }
        }
    }
}
