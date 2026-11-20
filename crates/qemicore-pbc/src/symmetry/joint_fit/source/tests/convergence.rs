use super::*;

#[test]
fn a_feasible_noncentroid_origin_requires_and_survives_multiple_cycles() {
    let ctx = Ctx::new();
    let source = fixture(&ctx);
    let identity: Vec<_> = (0..6)
        .map(|target| SiteImage {
            target,
            shift: [0; 3],
        })
        .collect();
    let frame = translation_frame::run(&ctx, &source, &[ID], &identity, 100).unwrap();
    let settings = Settings {
        max_principal_strain: 0.01,
        max_site_displacement: Length::bohr(0.012),
        validation_tolerance: Length::bohr(1e-9),
    };
    let candidates = primitive_search::run(
        &ctx,
        &source,
        &frame,
        action_groups::Settings {
            max_principal_strain: settings.max_principal_strain,
            max_site_displacement: settings.max_site_displacement,
        },
        action_groups::Limits {
            rotations: candidates::Limits {
                vector_trials: 1_000_000,
                rotation_trials: 1_000_000,
            },
            site_pairs: 1_000_000,
            image_trials: 1_000_000,
            bijection_trials: 1_000_000,
            actions: 128,
            extension_trials: 1_000_000,
            product_work: 10_000_000,
            groups: 256,
        },
    )
    .unwrap();
    let groups = candidates.groups();
    let inversion = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]];
    let index = (0..groups.group_count())
        .find(|&index| {
            let members = groups.group(index).unwrap();
            members.len() == 2
                && members.iter().any(|&member| {
                    let action = groups.action(member).unwrap();
                    *action.rotation == inversion
                        && action
                            .images
                            .iter()
                            .enumerate()
                            .all(|(i, image)| image.target == (i ^ 1) && image.shift == [0; 3])
                })
        })
        .expect("native source-bound paired inversion");
    let form = affine_canonical::run(&ctx, &source, &candidates, index, FORMS).unwrap();
    let constraints =
        crate::symmetry::affine_canonical::constraints::run(&ctx, &form, ROWS).unwrap();
    let first = attempt(
        &ctx,
        &source,
        &constraints,
        settings,
        Limits {
            iterations: 1,
            ..LIMITS
        },
    )
    .unwrap();
    assert!(matches!(
        first,
        Attempt::Unresolved(IterationExhaustion {
            iterations: 1,
            products: 52
        })
    ));
    let Attempt::Fitted(fitted) = attempt(
        &ctx,
        &source,
        &constraints,
        settings,
        Limits {
            iterations: 2000,
            ..LIMITS
        },
    )
    .unwrap() else {
        panic!("bounded physical witness");
    };
    assert!(fitted.diagnostics().iterations > 1);
    assert!(fitted.origin()[0].abs() < 0.003);
    independent_bounds(&source, &fitted, settings);
    assert_eq!(
        source.content_hash(&ctx).unwrap(),
        fixture(&ctx).content_hash(&ctx).unwrap()
    );
}

fn fixture(ctx: &Ctx) -> Crystal {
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
            // Distinct pair species constrain the native search without injecting an action.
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
    Crystal::new(
        ctx,
        Lattice::new([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(|r| r.map(Length::bohr)))
            .unwrap(),
        [true; 3],
        sites,
    )
    .unwrap()
}

fn independent_bounds(source: &Crystal, fitted: &Fitted<'_, '_, '_, '_, '_>, settings: Settings) {
    let basis = fitted.crystal().lattice().vectors_bohr();
    // For this identity-source, x-only perturbation fixture, the stored basis
    // is the Cartesian stretch and remains diagonal: no production strain path.
    for (i, row) in basis.iter().enumerate() {
        assert!((row[i] - 1.).abs() <= settings.max_principal_strain);
        for (j, &value) in row.iter().enumerate() {
            if i != j {
                assert!(value.abs() < 1e-9);
            }
        }
    }
    for (old, new) in source.sites().iter().zip(fitted.crystal().sites()) {
        assert_eq!(old.z, new.z);
        let delta = std::array::from_fn(|i| new.fractional[i] - old.fractional[i]);
        let cart = fitted.crystal().lattice().cartesian(delta).unwrap();
        assert!(cart.x.hypot(cart.y).hypot(cart.z) <= settings.max_site_displacement.as_bohr());
    }
    let form = fitted.constraints().form();
    for (g, &member) in form
        .candidates()
        .groups()
        .group(form.group_index())
        .unwrap()
        .iter()
        .enumerate()
    {
        let action = form.candidates().groups().action(member).unwrap();
        for (i, image) in action.images.iter().enumerate() {
            let input = fitted.primitive().sites()[i].fractional;
            let target = fitted.primitive().sites()[image.target].fractional;
            let residual = std::array::from_fn(|a| {
                f64::from(action.rotation[a][0]) * input[0]
                    + f64::from(action.rotation[a][1]) * input[1]
                    + f64::from(action.rotation[a][2]) * input[2]
                    + fitted.translations()[g][a]
                    - target[a]
                    - f64::from(image.shift[a])
            });
            let cart = fitted.primitive().lattice().cartesian(residual).unwrap();
            assert!(cart.x.hypot(cart.y).hypot(cart.z) <= settings.validation_tolerance.as_bohr());
        }
    }
}
