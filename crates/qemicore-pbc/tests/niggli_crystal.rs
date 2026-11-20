//! Reduced crystal tests compare unchanged Cartesian positions and native groups.
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::{
    Crystal, Lattice, Site, niggli, point_group, primitive,
    spacegroup::{self, SearchLimits},
};

const SETTINGS: niggli::Settings = niggli::Settings {
    relative_tolerance: 1e-10,
    max_steps: 10_000,
};

fn crystal(v: [[f64; 3]; 3], periodic: [bool; 3], sites: Vec<Site>) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new(v.map(|row| row.map(Length::bohr))).unwrap(),
        periodic,
        sites,
    )
    .unwrap()
}

fn check_positions(source: &Crystal, result: &niggli::crystal::Reduction<'_>) {
    assert_eq!(source.sites().len(), result.crystal().sites().len());
    let u = result.lattice_reduction().transform;
    let inverse = result.inverse_transform();
    let inverse_columns: [[i64; 3]; 3] =
        std::array::from_fn(|j| std::array::from_fn(|i| inverse[i][j]));
    for (old, new) in source.sites().iter().zip(result.crystal().sites()) {
        assert_eq!(old.z, new.z);
        let a = source.lattice().cartesian(old.fractional).unwrap();
        let b = result
            .crystal()
            .lattice()
            .cartesian(new.fractional)
            .unwrap();
        assert!((a.x - b.x).hypot(a.y - b.y).hypot(a.z - b.z) < 1e-10);
        for (i, row) in u.iter().enumerate() {
            let back = new
                .fractional
                .iter()
                .zip(&u)
                .map(|(coordinate, basis_row)| coordinate * basis_row[i] as f64)
                .sum::<f64>();
            assert!((back - old.fractional[i]).abs() < 1e-11);
            for (j, column) in inverse_columns.iter().enumerate() {
                assert_eq!(
                    row.iter().zip(column).map(|(a, b)| a * b).sum::<i64>(),
                    i64::from(i == j)
                );
            }
        }
    }
    assert!(result.max_cartesian_residual().as_bohr() <= result.tolerance().as_bohr());
}

#[test]
fn unwrapped_sites_and_element_order_survive_shear_handedness_and_origin_shifts() {
    let ctx = Ctx::new();
    for sign in [-1., 1.] {
        let c = crystal(
            [[2., 0., 0.], [12., 3., 0.], [5., 7., 4. * sign]],
            [true; 3],
            vec![
                Site {
                    z: 8,
                    fractional: [-1.125, 2.25, 0.375],
                },
                Site {
                    z: 1,
                    fractional: [0.1, -0.2, 0.3],
                },
                Site {
                    z: 14,
                    fractional: [1.25, 0.125, -0.75],
                },
            ],
        );
        let hash = c.content_hash(&ctx).unwrap();
        let r = niggli::crystal::run(&ctx, &c, SETTINGS, Length::bohr(1e-10)).unwrap();
        check_positions(&c, &r);
        assert_eq!(
            c.lattice().is_right_handed(),
            r.crystal().lattice().is_right_handed()
        );
        assert!(
            r.crystal()
                .sites()
                .iter()
                .any(|s| s.fractional.iter().any(|v| *v < 0. || *v >= 1.))
        );
        assert_ne!(hash, r.crystal().content_hash(&ctx).unwrap());
        assert_eq!(hash, c.content_hash(&ctx).unwrap());
        let again = niggli::crystal::run(&ctx, r.crystal(), SETTINGS, Length::bohr(0.)).unwrap();
        assert_eq!(again.lattice_reduction().steps, 0);
        assert_eq!(again.crystal(), r.crystal());
        drop(again);
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn reduced_basis_enables_native_symmetry_and_primitive_search_with_the_same_work_limit() {
    let ctx = Ctx::new();
    let c = crystal(
        [[2., 0., 0.], [24., 2., 0.], [0., 0., 2.]],
        [true; 3],
        vec![
            Site {
                z: 14,
                fractional: [0.; 3],
            },
            Site {
                z: 14,
                fractional: [-5.5, 0.5, 0.5],
            },
        ],
    );
    let limits = SearchLimits {
        vector_trials: 10_000,
        ..SearchLimits::default()
    };
    let tol = Length::bohr(1e-7);
    assert_eq!(
        spacegroup::detect(&ctx, &c, tol, limits)
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    let r = niggli::crystal::run(&ctx, &c, SETTINGS, Length::bohr(1e-10)).unwrap();
    check_positions(&c, &r);
    let detected = spacegroup::detect(&ctx, r.crystal(), tol, limits).unwrap();
    assert_eq!(detected.operations().len(), 96);
    assert_eq!(
        point_group::from_detection(&ctx, &detected).unwrap().symbol,
        "m-3m"
    );
    let p = primitive::run(&ctx, r.crystal(), tol, limits).unwrap();
    assert_eq!(p.multiplicity(), 2);
    assert_eq!(p.mapping(), &[0, 0]);
    assert_eq!(p.crystal().sites().len(), 1);
    assert!((p.crystal().lattice().volume_bohr3() - 4.).abs() < 1e-12);
    let reduced_primitive =
        niggli::crystal::run(&ctx, p.crystal(), SETTINGS, Length::bohr(1e-10)).unwrap();
    check_positions(p.crystal(), &reduced_primitive);
    let group = spacegroup::detect(&ctx, reduced_primitive.crystal(), tol, limits).unwrap();
    assert_eq!(group.operations().len(), 48);
    assert_eq!(
        point_group::from_detection(&ctx, &group).unwrap().symbol,
        "m-3m"
    );
}

#[test]
fn admission_partial_periodicity_bad_coordinates_and_cancellation_return_no_crystal() {
    let sites = vec![Site {
        z: 1,
        fractional: [0.; 3],
    }];
    let vectors = [[2., 0., 0.], [0., 3., 0.], [0., 0., 4.]];
    let c = crystal(vectors, [true; 3], sites.clone());
    // Reservation intentionally exempts storage below the shared 1 MiB policy.
    // Exercise actual accounting with a linear-size, dyadic-coordinate fixture.
    let count = usize::try_from(qemicore_common::ctx::MemoryBudget::THRESHOLD / 128).unwrap();
    let large = crystal(
        vectors,
        [true; 3],
        (0..count)
            .map(|i| Site {
                z: 1,
                fractional: [i as f64 / count as f64, 0., 0.],
            })
            .collect(),
    );
    let needed = 4096 + 128 * u64::try_from(count).unwrap();
    let exact = Ctx::new().with_memory_limit(needed);
    let r = niggli::crystal::run(&exact, &large, SETTINGS, Length::bohr(0.)).unwrap();
    assert_eq!(exact.memory().used(), needed);
    drop(r);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(needed - 1);
    assert_eq!(
        niggli::crystal::run(&short, &large, SETTINGS, Length::bohr(0.))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let mut bad_sites = large.sites().to_vec();
    bad_sites.last_mut().unwrap().fractional[0] = 4_503_599_627_370_496.;
    let bad = crystal(vectors, [true; 3], bad_sites);
    assert!(niggli::crystal::run(&exact, &bad, SETTINGS, Length::bohr(0.)).is_err());
    assert_eq!(exact.memory().used(), 0);
    let small = Ctx::new().with_memory_limit(0);
    let untracked = niggli::crystal::run(&small, &c, SETTINGS, Length::bohr(0.)).unwrap();
    assert_eq!(small.memory().used(), 0);
    drop(untracked);
    let slab = crystal(vectors, [true, true, false], sites);
    assert!(niggli::crystal::run(&exact, &slab, SETTINGS, Length::bohr(1e-10)).is_err());
    for tolerance in [-1., f64::NAN, f64::INFINITY] {
        assert!(niggli::crystal::run(&exact, &c, SETTINGS, Length::bohr(tolerance)).is_err());
    }
    let huge = crystal(
        vectors,
        [true; 3],
        vec![Site {
            z: 1,
            fractional: [4_503_599_627_370_496., 0., 0.],
        }],
    );
    assert!(niggli::crystal::run(&exact, &huge, SETTINGS, Length::bohr(1e-10)).is_err());
    assert_eq!(exact.memory().used(), 0);
    exact.cancel_token().cancel();
    assert_eq!(
        niggli::crystal::run(&exact, &c, SETTINGS, Length::bohr(0.))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn transformed_coordinate_overflow_roundoff_and_work_refusals_release_storage() {
    let ctx = Ctx::new();
    let vectors = [[2., 0., 0.], [12., 3., 0.], [5., 7., 4.]];
    let huge = crystal(
        vectors,
        [true; 3],
        vec![Site {
            z: 1,
            fractional: [1e15; 3],
        }],
    );
    assert!(niggli::crystal::run(&ctx, &huge, SETTINGS, Length::bohr(1e-10)).is_err());
    assert_eq!(ctx.memory().used(), 0);
    let mut observed_roundoff = false;
    for n in 1..17 {
        let n = f64::from(n);
        let c = crystal(
            vectors,
            [true; 3],
            vec![Site {
                z: 8,
                fractional: [n / 19., n / 23., -n / 29.],
            }],
        );
        assert!(
            niggli::crystal::run(
                &ctx,
                &c,
                niggli::Settings {
                    max_steps: 0,
                    ..SETTINGS
                },
                Length::bohr(1e-10)
            )
            .is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
        let r = niggli::crystal::run(&ctx, &c, SETTINGS, Length::bohr(1e-10)).unwrap();
        check_positions(&c, &r);
        let a = c.lattice().cartesian(c.sites()[0].fractional).unwrap();
        let b = r
            .crystal()
            .lattice()
            .cartesian(r.crystal().sites()[0].fractional)
            .unwrap();
        let measured = (a.x - b.x).hypot(a.y - b.y).hypot(a.z - b.z);
        assert_eq!(
            measured.to_bits(),
            r.max_cartesian_residual().as_bohr().to_bits()
        );
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
        if measured > 0. {
            assert!(niggli::crystal::run(&ctx, &c, SETTINGS, Length::bohr(0.)).is_err());
            assert_eq!(ctx.memory().used(), 0);
            observed_roundoff = true;
            break;
        }
    }
    assert!(
        observed_roundoff,
        "nonbinary coordinates must exercise the strict reconstruction guard"
    );
}

#[test]
fn crystal_reduction_is_thread_identical() {
    let calculate = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let c = crystal(
                    [[2., 0., 0.], [6., 3., 0.], [0., 0., -4.]],
                    [true; 3],
                    vec![Site {
                        z: 8,
                        fractional: [0.125, -0.75, 1.25],
                    }],
                );
                let r = niggli::crystal::run(&ctx, &c, SETTINGS, Length::bohr(1e-10)).unwrap();
                (
                    r.crystal().to_json(&ctx).unwrap(),
                    r.lattice_reduction().transform,
                    r.inverse_transform(),
                    r.max_cartesian_residual().as_bohr().to_bits(),
                )
            })
    };
    assert_eq!(calculate(1), calculate(2));
    assert_eq!(calculate(1), calculate(8));
}
