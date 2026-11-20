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
    exact: Vec<[i32; 3]>,
    sites: Vec<Site>,
}

fn fixture(shear: i32, h: f64) -> Fixture {
    // Independent integer orbit/image construction, not the production interval
    // arithmetic, candidate detector, Hall tables or lifted carry solver.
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
            let rotated_origin = act(r, origin);
            let translation = std::array::from_fn(|a| {
                origin[a] - rotated_origin[a] + if a == 2 { k * 1024 } else { 0 }
            });
            rotations.push(multiply(multiply(p, r), inverse));
            translations.push(act(p, translation));
            power = multiply(power, [[0, -1, 0], [1, 0, 0], [0, 0, 1]]);
        }
    }
    let mut exact = Vec::new();
    for seed in [[548, 932, 1676], [772, 1084, 1348]] {
        let seed = act(p, std::array::from_fn(|a| seed[a] + origin[a]));
        for (r, t) in rotations.iter().zip(&translations) {
            let f = act(*r, seed);
            exact.push(std::array::from_fn::<_, 3, _>(|a| {
                (f[a] + t[a]).rem_euclid(4096)
            }));
        }
    }
    let sites: Vec<_> = exact
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let error = match i {
                0 => [-1, 0, 0],
                1 => [0, 1, 0],
                8 => [1, 0, 0],
                9 => [0, -1, 0],
                _ => [0; 3],
            };
            let error = act(p, error);
            Site {
                z: if i < 8 { 1 } else { 2 },
                fractional: std::array::from_fn(|a| {
                    f64::from(f[a]) / 4096. + h * f64::from(error[a])
                }),
            }
        })
        .collect();
    Fixture {
        rotations,
        translations,
        exact,
        sites,
    }
}

fn exact_images(
    rotation: [[i32; 3]; 3],
    translation: [i32; 3],
    exact: &[[i32; 3]],
) -> Vec<SiteImage> {
    exact
        .iter()
        .map(|f| {
            let transformed = act(rotation, *f);
            let unwrapped: [i32; 3] = std::array::from_fn(|a| transformed[a] + translation[a]);
            let target = exact
                .iter()
                .position(|f| *f == unwrapped.map(|v| v.rem_euclid(4096)))
                .unwrap();
            SiteImage {
                target,
                shift: std::array::from_fn(|a| (unwrapped[a] - exact[target][a]) / 4096),
            }
        })
        .collect()
}

#[test]
fn dyadic_screws_retain_all_true_edges_at_the_sharp_radius_in_sheared_frames() {
    let ctx = Ctx::new();
    let h = 2.0_f64.powi(-14);
    let d = 3. * h;
    for shear in [0, 5, -5] {
        let Fixture {
            rotations,
            translations,
            exact,
            sites,
        } = fixture(shear, h);
        for handedness in [1., -1.] {
            let basis = [
                [3. * handedness, 0., 0.],
                [-3. * handedness * f64::from(shear), 4., 0.],
                [0., 0., 3.],
            ];
            let c = Crystal::new(
                &ctx,
                Lattice::new(basis.map(|v| v.map(Length::bohr))).unwrap(),
                [true; 3],
                sites.clone(),
            )
            .unwrap();
            let mut selected = Vec::new();
            for (g, (&rotation, t)) in rotations.iter().zip(&translations).enumerate() {
                let images = exact_images(rotation, *t, &exact);
                let s = Settings {
                    rotation,
                    anchor: [0, images[0].target],
                    max_principal_strain: 0.25,
                    max_site_displacement: Length::bohr(d),
                };
                let out = run(&ctx, &c, s, LIMITS).unwrap();
                for (i, image) in images.iter().enumerate() {
                    let shift = std::array::from_fn(|a| image.shift[a] - images[0].shift[a]);
                    selected.push(SiteImage {
                        target: image.target,
                        shift,
                    });
                    assert!(
                        out.site_images(i).unwrap().contains(&SiteImage {
                            target: image.target,
                            shift
                        }),
                        "lost g={g}, i={i}, shear={shear}, hand={handedness}"
                    );
                }
                if g == 1 {
                    assert_eq!(images[0].target, 1);
                    assert_eq!(images[8].target, 9);
                    let n: [i32; 3] =
                        std::array::from_fn(|a| images[8].shift[a] - images[0].shift[a]);
                    let difference: [f64; 3] =
                        std::array::from_fn(|a| sites[8].fractional[a] - sites[0].fractional[a]);
                    let residual: [f64; 3] = std::array::from_fn(|a| {
                        (0..3)
                            .map(|k| f64::from(rotation[a][k]) * difference[k])
                            .sum::<f64>()
                            + sites[1].fractional[a]
                            - sites[9].fractional[a]
                            - f64::from(n[a])
                    });
                    let cartesian: [f64; 3] =
                        std::array::from_fn(|a| (0..3).map(|k| basis[k][a] * residual[k]).sum());
                    assert_eq!(
                        cartesian.map(|v| (v + 0.).to_bits()),
                        [0., 16. * h, 0.].map(f64::to_bits)
                    );
                    assert_eq!((16. * h).to_bits(), (4. * d / (1. - 0.25)).to_bits());
                    let half = Settings {
                        max_site_displacement: Length::bohr(d / 2.),
                        ..s
                    };
                    assert!(
                        !run(&ctx, &c, half, LIMITS)
                            .unwrap()
                            .site_images(8)
                            .unwrap()
                            .contains(&SiteImage {
                                target: 9,
                                shift: n
                            })
                    );
                }
            }
            let resolved = lifted::run(&ctx, &rotations, &selected, sites.len(), 2112).unwrap();
            assert_eq!(resolved.denominator(), 8);
            assert_eq!(resolved.product_tests(), 2112);
        }
    }
}
