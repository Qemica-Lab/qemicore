//! Native conventional bases against all fourteen independently specified Bravais cells.
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::{
    Crystal, Lattice, Site,
    conventional::{self, Basis, Centering, Settings},
    niggli,
    point_group::CrystalSystem,
    primitive,
    spacegroup::SearchLimits,
};

const SETTINGS: Settings = Settings {
    niggli: niggli::Settings {
        relative_tolerance: 1e-10,
        max_steps: 10_000,
    },
    max_plane_steps: 10_000,
};

fn crystal(vectors: [[f64; 3]; 3], sites: Vec<Site>) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new(vectors.map(|v| v.map(Length::bohr))).unwrap(),
        [true; 3],
        sites,
    )
    .unwrap()
}

fn centered(vectors: [[f64; 3]; 3], center: Centering) -> Crystal {
    let fractional = match center {
        Centering::P => vec![[0.; 3]],
        Centering::A => vec![[0.; 3], [0., 0.5, 0.5]],
        Centering::B => vec![[0.; 3], [0.5, 0., 0.5]],
        Centering::C => vec![[0.; 3], [0.5, 0.5, 0.]],
        Centering::I => vec![[0.; 3], [0.5; 3]],
        Centering::F => vec![[0.; 3], [0., 0.5, 0.5], [0.5, 0., 0.5], [0.5, 0.5, 0.]],
        Centering::R => vec![
            [0.; 3],
            [2. / 3., 1. / 3., 1. / 3.],
            [1. / 3., 2. / 3., 2. / 3.],
        ],
    };
    crystal(
        vectors,
        fractional
            .into_iter()
            .map(|fractional| Site { z: 14, fractional })
            .collect(),
    )
}

fn check_basis(primitive: &primitive::Reduction<'_>, out: &Basis) {
    let input = primitive.crystal().lattice();
    let m = out.transform;
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    assert_eq!(det.unsigned_abs(), u64::from(out.index));
    assert_eq!(det > 0, input.is_right_handed());
    assert!(out.lattice.is_right_handed());
    assert!(
        (out.lattice.volume_bohr3() / input.volume_bohr3() - f64::from(out.index)).abs() < 1e-9
    );
    let old = input.vectors_bohr();
    for (row, vector) in m.iter().zip(out.lattice.vectors_bohr()) {
        for (i, x) in vector.into_iter().enumerate() {
            let expected = row
                .iter()
                .zip(old)
                .map(|(&a, b)| a as f64 * b[i])
                .sum::<f64>();
            assert!((x - expected).abs() < 1e-10);
        }
    }
    // Each exact centering translation is an old-lattice vector, and every
    // old unit generator is represented by exactly one of the returned cosets.
    let d = i64::from(out.index);
    let translations = &out.translation_numerators[..out.index as usize];
    for t in translations {
        for i in 0..3 {
            assert_eq!(
                t.iter()
                    .zip(m)
                    .map(|(&a, b)| a * b[i])
                    .sum::<i64>()
                    .rem_euclid(d),
                0
            );
        }
        assert!(t.iter().all(|&x| (0..d).contains(&x)));
    }
    for (i, e) in old.into_iter().enumerate() {
        let f = out
            .lattice
            .fractional(qemicore_mol::Point::bohr(e[0], e[1], e[2]))
            .unwrap();
        assert_eq!(
            translations
                .iter()
                .filter(|t| {
                    f.iter().zip(t.iter()).all(|(&x, &n)| {
                        let delta = x - n as f64 / f64::from(out.index);
                        (delta - delta.round()).abs() < 1e-10
                    })
                })
                .count(),
            1,
            "missing old unit generator {i}"
        );
    }
}

#[test]
fn fourteen_bravais_cells_recover_conventional_volume_centering_and_metric() {
    use Centering::{C, F, I, P, R};
    use CrystalSystem::{
        Cubic, Hexagonal, Monoclinic, Orthorhombic, Tetragonal, Triclinic, Trigonal,
    };
    let cube = [[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]];
    let tet = [[2., 0., 0.], [0., 2., 0.], [0., 0., 3.7]];
    let ortho = [[2., 0., 0.], [0., 3.1, 0.], [0., 0., 4.3]];
    let mono = [[2., 0., 0.], [0., 3.1, 0.], [-0.7, 0., 4.3]];
    let hex = [[2., 0., 0.], [-1., 3_f64.sqrt(), 0.], [0., 0., 5.]];
    let tri = [[2., 0., 0.], [0.31, 3.1, 0.], [-0.7, 0.23, 4.3]];
    let cases = [
        (cube, P, Cubic),
        (cube, I, Cubic),
        (cube, F, Cubic),
        (tet, P, Tetragonal),
        (tet, I, Tetragonal),
        (ortho, P, Orthorhombic),
        (ortho, C, Orthorhombic),
        (ortho, I, Orthorhombic),
        (ortho, F, Orthorhombic),
        (mono, P, Monoclinic),
        (mono, C, Monoclinic),
        (hex, P, Hexagonal),
        (hex, R, Trigonal),
        (tri, P, Triclinic),
    ];
    for (vectors, center, system) in cases {
        let ctx = Ctx::new();
        let c = centered(vectors, center);
        let p = primitive::run(&ctx, &c, Length::bohr(1e-7), SearchLimits::default()).unwrap();
        let b = conventional::run(&ctx, &p, SETTINGS).unwrap();
        assert_eq!(b.point_group.crystal_system, system);
        assert_eq!(b.centering, center, "{system:?}");
        assert_eq!(b.index, p.multiplicity(), "{system:?}");
        check_basis(&p, &b);
        assert!((b.lattice.volume_bohr3() / c.lattice().volume_bohr3() - 1.).abs() < 1e-10);
        check_metric(&b);
    }
}

fn check_metric(b: &Basis) {
    let v = b.lattice.vectors_bohr();
    let dot = |i: usize, j: usize| v[i].iter().zip(v[j]).map(|(&a, b)| a * b).sum::<f64>();
    match b.point_group.crystal_system {
        CrystalSystem::Triclinic => {}
        CrystalSystem::Monoclinic => {
            assert!(dot(0, 1).abs() < 1e-10 && dot(1, 2).abs() < 1e-10);
            assert!(dot(0, 2) <= 1e-10);
        }
        CrystalSystem::Trigonal | CrystalSystem::Hexagonal => {
            assert!(dot(0, 2).abs() < 1e-10 && dot(1, 2).abs() < 1e-10);
            assert!((dot(0, 0) - dot(1, 1)).abs() < 1e-10);
            assert!((2. * dot(0, 1) + dot(0, 0)).abs() < 1e-10);
        }
        _ => {
            assert!(dot(0, 1).abs() < 1e-10 && dot(0, 2).abs() < 1e-10 && dot(1, 2).abs() < 1e-10);
            if matches!(
                b.point_group.crystal_system,
                CrystalSystem::Cubic | CrystalSystem::Tetragonal
            ) {
                assert!((dot(0, 0) - dot(1, 1)).abs() < 1e-10);
            }
            if b.point_group.crystal_system == CrystalSystem::Cubic {
                assert!((dot(0, 0) - dot(2, 2)).abs() < 1e-10);
            }
        }
    }
}

#[test]
fn axis_centering_normalization_and_left_handed_inputs_preserve_the_lattice() {
    for center in [Centering::A, Centering::B, Centering::C, Centering::I] {
        for handedness in [-1., 1.] {
            let ctx = Ctx::new();
            let c = centered(
                [[2., 0., 0.], [0., 3.1, 0.], [0., 0., 4.3 * handedness]],
                center,
            );
            let p = primitive::run(&ctx, &c, Length::bohr(1e-7), SearchLimits::default()).unwrap();
            let b = conventional::run(&ctx, &p, SETTINGS).unwrap();
            assert_eq!(
                b.centering,
                if center == Centering::I {
                    Centering::I
                } else {
                    Centering::C
                }
            );
            check_basis(&p, &b);
            check_metric(&b);
        }
    }
}

#[test]
fn exact_plane_work_invalid_settings_cancellation_and_thread_identity() {
    let ctx = Ctx::new();
    let c = centered(
        [[2., 0., 0.], [-1., 3_f64.sqrt(), 0.], [0., 0., 5.]],
        Centering::R,
    );
    let p = primitive::run(&ctx, &c, Length::bohr(1e-7), SearchLimits::default()).unwrap();
    let expected = conventional::run(&ctx, &p, SETTINGS).unwrap();
    let empty = Ctx::new().with_memory_limit(0);
    let constant_storage = conventional::run(&empty, &p, SETTINGS).unwrap();
    assert_eq!(constant_storage.transform, expected.transform);
    assert_eq!(empty.memory().used(), 0);
    assert!(expected.plane_steps > 0);
    let exact = Settings {
        max_plane_steps: expected.plane_steps,
        ..SETTINGS
    };
    assert_eq!(
        conventional::run(&ctx, &p, exact).unwrap().transform,
        expected.transform
    );
    assert!(
        conventional::run(
            &ctx,
            &p,
            Settings {
                max_plane_steps: expected.plane_steps - 1,
                ..SETTINGS
            }
        )
        .is_err()
    );
    for tolerance in [0., -1., f64::NAN, f64::INFINITY, 1e-5] {
        let mut bad = SETTINGS;
        bad.niggli.relative_tolerance = tolerance;
        assert!(conventional::run(&ctx, &p, bad).is_err());
    }
    for n in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap();
        let out = pool
            .install(|| conventional::run(&ctx, &p, SETTINGS))
            .unwrap();
        assert_eq!(out.transform, expected.transform);
        assert_eq!(out.translation_numerators, expected.translation_numerators);
        assert_eq!(out.plane_steps, expected.plane_steps);
        assert_eq!(
            out.lattice.vectors_bohr().map(|v| v.map(f64::to_bits)),
            expected.lattice.vectors_bohr().map(|v| v.map(f64::to_bits))
        );
    }
    drop(p);
    assert_eq!(ctx.memory().used(), 0);
    let p = primitive::run(&ctx, &c, Length::bohr(1e-7), SearchLimits::default()).unwrap();
    ctx.cancel_token().cancel();
    assert_eq!(
        conventional::run(&ctx, &p, SETTINGS).unwrap_err().code(),
        "CANCELLED"
    );
}
