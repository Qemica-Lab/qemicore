use super::*;

#[test]
fn pure_translations_visit_both_target_anchors_and_keep_all_subgroups() {
    let ctx = Ctx::new();
    let c = Crystal::new(
        &ctx,
        *orthorhombic().lattice(),
        [true; 3],
        vec![
            Site {
                z: 1,
                fractional: [0.; 3],
            },
            Site {
                z: 1,
                fractional: [0.5, 0., 0.],
            },
        ],
    )
    .unwrap();
    let out = run(
        &ctx,
        &c,
        settings(),
        Limits {
            groups: 128,
            ..LIMITS
        },
    )
    .unwrap();
    assert_eq!((out.action_count(), out.group_count()), (16, 67));
    for (order, count) in [(1, 1), (2, 15), (4, 35), (8, 15), (16, 1)] {
        assert_eq!(
            out.members.iter().filter(|g| g.len() == order).count(),
            count
        );
    }
    let w = out.work();
    assert_eq!(
        (w.site_pairs, w.image_trials, w.bijection_trials),
        (128, 32, 32)
    );
    let group = out.members.iter().find(|g| g.len() == 16).unwrap();
    let rotations: Vec<_> = group.iter().map(|&i| out.actions[i].rotation).collect();
    let images: Vec<_> = group
        .iter()
        .flat_map(|&i| out.actions[i].images.iter().copied())
        .collect();
    let resolved = lifted::run(&ctx, &rotations, &images, 2, 1280).unwrap();
    let translation = group
        .iter()
        .position(|&i| {
            let a = &out.actions[i];
            a.rotation == Operation::IDENTITY.rotation && a.images[0].target == 1
        })
        .unwrap();
    assert_eq!(resolved.denominator(), 16);
    assert_eq!(resolved.translation_numerators()[translation], [8, 0, 0]);
}

fn rare_species() -> Crystal {
    Crystal::new(
        &Ctx::new(),
        *orthorhombic().lattice(),
        [true; 3],
        vec![
            Site {
                z: 1,
                fractional: [0.25, 0., 0.],
            },
            Site {
                z: 1,
                fractional: [-0.25, 0., 0.],
            },
            Site {
                z: 2,
                fractional: [0.; 3],
            },
        ],
    )
    .unwrap()
}

#[test]
fn rare_anchor_and_original_integer_gauges_survive_site_reordering() {
    let ctx = Ctx::new();
    let c = rare_species();
    let out = run(&ctx, &c, settings(), LIMITS).unwrap();
    assert_eq!(
        (out.anchor(), out.action_count(), out.group_count()),
        (2, 8, 16)
    );
    let gauges = [[2, -3, 4], [-7, 5, -6], [11, 3, -4]];
    let order = [2, 0, 1];
    let mut inverse = [0; 3];
    for (new, &old) in order.iter().enumerate() {
        inverse[old] = new;
    }
    let sites = order
        .iter()
        .map(|&old| Site {
            z: c.sites()[old].z,
            fractional: std::array::from_fn(|a| {
                c.sites()[old].fractional[a] + f64::from(gauges[old][a])
            }),
        })
        .collect();
    let shifted = Crystal::new(&ctx, *c.lattice(), [true; 3], sites).unwrap();
    let actual = run(&ctx, &shifted, settings(), LIMITS).unwrap();
    assert_eq!(actual.anchor(), 0);
    assert_eq!(actual.action_count(), out.action_count());
    assert_eq!(actual.members, out.members);
    for (old, new) in out.actions.iter().zip(&actual.actions) {
        assert_eq!(old.rotation, new.rotation);
        let b = old.images[2].target;
        for (i, &source) in order.iter().enumerate() {
            let image = old.images[source];
            let expected = std::array::from_fn(|a| {
                image.shift[a]
                    + (0..3)
                        .map(|k| old.rotation[a][k] * (gauges[source][k] - gauges[2][k]))
                        .sum::<i32>()
                    + gauges[b][a]
                    - gauges[image.target][a]
            });
            assert_eq!(
                new.images[i],
                SiteImage {
                    target: inverse[image.target],
                    shift: expected
                }
            );
        }
    }
}

#[test]
fn nonperiodic_blocks_are_filtered_before_site_pool_construction() {
    let ctx = Ctx::new();
    let c = Crystal::new(
        &ctx,
        Lattice::new([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(|v| v.map(Length::bohr)))
            .unwrap(),
        [true, false, false],
        vec![Site {
            z: 1,
            fractional: [0.; 3],
        }],
    )
    .unwrap();
    let out = run(
        &ctx,
        &c,
        settings(),
        Limits {
            groups: 256,
            ..LIMITS
        },
    )
    .unwrap();
    assert_eq!(out.action_count(), 16);
    assert_eq!(out.work().site_pairs, 32);
    for action in &out.actions {
        for (i, row) in action.rotation.iter().enumerate() {
            for (j, &value) in row.iter().enumerate() {
                assert!(value == 0 || c.periodic()[i] == c.periodic()[j]);
            }
        }
    }
}

#[test]
fn product_domain_refusals_never_clip_rotations_or_normalized_images() {
    let ctx = Ctx::new();
    let shear = Action {
        rotation: [[1, 1024, 0], [0, 1, 0], [0, 0, 1]],
        images: vec![image(0, 0), image(1, 0)],
    };
    let mut product = Action {
        rotation: Operation::IDENTITY.rotation,
        images: vec![image(0, 0), image(1, 0)],
    };
    assert!(!closure::compose(&ctx, &shear, &shear, 0, &mut product).unwrap());
    let branch = Action {
        rotation: [[-1, 0, 0], [0, 1, 0], [0, 0, 1]],
        images: vec![image(1, 0), image(0, i32::MAX)],
    };
    assert!(!closure::compose(&ctx, &branch, &branch, 0, &mut product).unwrap());
    assert!(
        run(
            &ctx,
            &rare_species(),
            settings(),
            Limits {
                groups: usize::MAX,
                ..LIMITS
            }
        )
        .is_err()
    );
    let many = Crystal::new(
        &ctx,
        *orthorhombic().lattice(),
        [true; 3],
        vec![
            Site {
                z: 1,
                fractional: [0.; 3]
            };
            8192
        ],
    )
    .unwrap();
    let limited = Ctx::new().with_memory_limit(0);
    assert_eq!(
        run(&limited, &many, settings(), LIMITS).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(limited.memory().used(), 0);
}
