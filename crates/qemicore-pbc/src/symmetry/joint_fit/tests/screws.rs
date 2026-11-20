use super::*;

struct Fixture {
    crystal: Crystal,
    rotations: Vec<[[i32; 3]; 3]>,
    images: Vec<SiteImage>,
}

// Independent q^a r^b construction: q is a quarter-turn screw with z/4
// translation, r a half-turn about x. r q r = q^-1 modulo integer z images.
fn fixture(shear: i32, hand: i32, gauges: bool) -> Fixture {
    let q = quarter_turns();
    let r = [[1, 0, 0], [0, -1, 0], [0, 0, -1]];
    let p = [[hand, shear, 0], [0, 1, 0], [0, 0, 1]];
    let inverse = [[hand, -hand * shear, 0], [0, 1, 0], [0, 0, 1]];
    let rotations: Vec<_> = (0..8)
        .map(|g| {
            let original = integer_product(
                q[g / 2],
                if g % 2 == 0 {
                    Operation::IDENTITY.rotation
                } else {
                    r
                },
            );
            integer_product(integer_product(inverse, original), p)
        })
        .collect();
    let shifts: Vec<[i32; 3]> = (0_i32..8)
        .map(|i| {
            if gauges {
                [i % 3 - 1, (2 * i) % 5 - 2, i % 4 - 2]
            } else {
                [0; 3]
            }
        })
        .collect();
    let seed = [513., 897., 321.].map(|v| v / 4096.);
    let origin = [692., 868., 476.].map(|v| v / 4096.);
    let positions: Vec<_> = (0..8)
        .map(|g| {
            let rotation = integer_product(
                q[g / 2],
                if g % 2 == 0 {
                    Operation::IDENTITY.rotation
                } else {
                    r
                },
            );
            let mut x = math::vector(rotation.map(|row| row.map(f64::from)), seed);
            for a in 0..3 {
                x[a] += origin[a];
            }
            x[2] += f64::from(u32::try_from(g / 2).unwrap()) / 4.;
            // Small deterministic source error, not an operation tolerance.
            x[0] += f64::from(i32::try_from(g % 3).unwrap() - 1) / 262_144.;
            let x = math::vector(inverse.map(|row| row.map(f64::from)), x);
            std::array::from_fn(|a| x[a] + f64::from(shifts[g][a]))
        })
        .collect();
    let mut images = Vec::new();
    for (g, rotation) in rotations.iter().enumerate() {
        for (h, source_shift) in shifts.iter().enumerate() {
            let exponent = i32::try_from(g / 2).unwrap()
                + if g % 2 == 0 { 1 } else { -1 } * i32::try_from(h / 2).unwrap();
            let target = 2 * usize::try_from(exponent.rem_euclid(4)).unwrap() + ((g % 2) ^ (h % 2));
            let carry = [0, 0, exponent.div_euclid(4)];
            let shift = std::array::from_fn(|a| {
                let transformed: i32 = (0..3).map(|k| rotation[a][k] * source_shift[k]).sum();
                carry[a] + transformed - shifts[target][a]
            });
            images.push(SiteImage { target, shift });
        }
    }
    let rows = [
        [3. * f64::from(hand), 0., 0.],
        [3. * f64::from(shear), 3. * (1. + 1. / 1024.), 0.],
        [0., 0., 5.],
    ];
    Fixture {
        crystal: crystal(rows, &positions),
        rotations,
        images,
    }
}

#[test]
fn noisy_noncommuting_screws_keep_carries_origin_gauges_and_source_bounds() {
    let ctx = Ctx::new();
    for shear in [0, 5, -5] {
        for hand in [1, -1] {
            for gauges in [false, true] {
                let input = fixture(shear, hand, gauges);
                let before = input.crystal.content_hash(&ctx).unwrap();
                let s = Settings {
                    max_principal_strain: 1. / 512.,
                    max_site_displacement: Length::bohr(1. / 65_536.),
                    validation_tolerance: Length::bohr(1e-8),
                };
                let result = run(
                    &ctx,
                    &input.crystal,
                    &input.rotations,
                    &input.images,
                    s,
                    LIMITS,
                )
                .unwrap();
                assert_eq!(before, input.crystal.content_hash(&ctx).unwrap());
                assert!(result.diagnostics().principal_strain <= s.max_principal_strain);
                assert!(result.diagnostics().max_site_displacement <= s.max_site_displacement);
                // Re-evaluate each supplied image relation in source operation order.
                for (g, rotation) in input.rotations.iter().enumerate() {
                    for (i, site) in result.crystal().sites().iter().enumerate() {
                        let mapped =
                            math::vector(rotation.map(|row| row.map(f64::from)), site.fractional);
                        let image = input.images[g * 8 + i];
                        let target = result.crystal().sites()[image.target].fractional;
                        let delta = std::array::from_fn(|a| {
                            mapped[a] + result.translations()[g][a]
                                - target[a]
                                - f64::from(image.shift[a])
                        });
                        let p = result.crystal().lattice().cartesian(delta).unwrap();
                        assert!(p.x.hypot(p.y).hypot(p.z) <= s.validation_tolerance.as_bohr());
                    }
                }
                let resolution =
                    lifted::run(&ctx, &input.rotations, &input.images, 8, LIMITS.products).unwrap();
                assert_ne!(
                    resolution.products()[2 * 8 + 1],
                    resolution.products()[8 + 2]
                );
            }
        }
    }
}
