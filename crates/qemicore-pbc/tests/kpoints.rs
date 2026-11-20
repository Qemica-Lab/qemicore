//! Exact regular-grid orbits, crystal symmetry validation and resource contracts.
use qemicore_common::{QError, ctx::Ctx, units::Length};
use qemicore_pbc::{
    Crystal, Lattice, Site,
    kpoints::{self, Centering, Mesh, MeshSpec},
    symmetry::Operation,
};

fn cell(vectors: [[f64; 3]; 3], sites: Vec<Site>, periodic: [bool; 3]) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new(vectors.map(|v| v.map(Length::bohr))).unwrap(),
        periodic,
        sites,
    )
    .unwrap()
}
fn cubic() -> Crystal {
    cell(
        [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        vec![Site {
            z: 14,
            fractional: [0.; 3],
        }],
        [true; 3],
    )
}
fn spec(divisions: [u32; 3], centering: Centering) -> MeshSpec {
    MeshSpec {
        divisions,
        centering,
        half_shift: [false; 3],
    }
}
fn build(c: &Crystal, s: MeshSpec, ops: &[Operation], tr: bool) -> Mesh {
    kpoints::build(&Ctx::new(), c, s, ops, tr, Length::bohr(1e-7)).unwrap()
}
fn cubic_group() -> Vec<Operation> {
    let mut group = Vec::new();
    for p in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        for mask in 0..8 {
            let mut rotation = [[0; 3]; 3];
            for i in 0..3 {
                rotation[i][p[i]] = if mask & (1 << i) == 0 { 1 } else { -1 };
            }
            group.push(Operation {
                rotation,
                translation: [0.; 3],
            });
        }
    }
    group
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} != {b}");
}
fn check_partition(mesh: &Mesh) {
    let mut counts = vec![0; mesh.points().len()];
    for &i in mesh.full_to_irreducible() {
        counts[i] += 1;
    }
    for (point, count) in mesh.points().iter().zip(counts) {
        assert_eq!(point.multiplicity, count);
    }
    assert_eq!(
        mesh.points().iter().map(|p| p.multiplicity).sum::<usize>(),
        mesh.full_to_irreducible().len()
    );
    close(mesh.points().iter().map(|p| p.weight).sum(), 1.0);
}

#[test]
fn gamma_and_monkhorst_pack_have_exact_small_grid_locations() {
    for (centering, expected) in [
        (Centering::Gamma, [0., 0.25, 0.5, 0.75]),
        (Centering::MonkhorstPack, [0.125, 0.375, 0.625, 0.875]),
    ] {
        let mesh = build(&cubic(), spec([4, 1, 1], centering), &[], false);
        for (p, x) in mesh.points().iter().zip(expected) {
            close(p.fractional[0], x);
            close(p.weight, 0.25);
        }
        check_partition(&mesh);
    }
    let a = build(&cubic(), spec([3, 5, 1], Centering::Gamma), &[], false);
    let b = build(
        &cubic(),
        spec([3, 5, 1], Centering::MonkhorstPack),
        &[],
        false,
    );
    assert_eq!(a.points(), b.points());
    assert_eq!(a.full_to_irreducible(), &(0..15).collect::<Vec<_>>());
}

#[test]
fn time_reversal_is_explicit_and_counts_self_inverse_points_once() {
    for (n, centering, count) in [
        (4, Centering::Gamma, 3),
        (4, Centering::MonkhorstPack, 2),
        (3, Centering::Gamma, 2),
        (1, Centering::Gamma, 1),
    ] {
        let mesh = build(&cubic(), spec([n, 1, 1], centering), &[], true);
        assert_eq!(mesh.points().len(), count);
        check_partition(&mesh);
    }
    let mesh = build(&cubic(), spec([4, 1, 1], Centering::Gamma), &[], true);
    assert_eq!(mesh.full_to_irreducible(), [0, 1, 2, 1]);
}

#[test]
fn full_cubic_group_produces_expected_orbits_and_invariant_integrals() {
    for (centering, count) in [(Centering::Gamma, 10), (Centering::MonkhorstPack, 4)] {
        let s = spec([4; 3], centering);
        let reduced = build(&cubic(), s, &cubic_group(), false);
        let full = build(&cubic(), s, &[], false);
        assert_eq!(reduced.points().len(), count);
        check_partition(&reduced);
        let invariant = |f: [f64; 3]| {
            f.iter()
                .map(|x| (std::f64::consts::TAU * x).cos())
                .sum::<f64>()
        };
        for (i, p) in full.points().iter().enumerate() {
            close(
                invariant(p.fractional),
                invariant(reduced.points()[reduced.full_to_irreducible()[i]].fractional),
            );
        }
        close(
            full.points()
                .iter()
                .map(|p| p.weight * invariant(p.fractional))
                .sum(),
            reduced
                .points()
                .iter()
                .map(|p| p.weight * invariant(p.fractional))
                .sum(),
        );
    }
}

#[test]
fn group_order_and_duplicates_do_not_change_representatives_or_identity() {
    let mut group = cubic_group();
    let c = cubic();
    let s = spec([5; 3], Centering::Gamma);
    let a = build(&c, s, &group, true);
    group.reverse();
    group.push(Operation::IDENTITY);
    let b = build(&c, s, &group, true);
    assert_eq!(a, b);
    assert_eq!(
        a.content_hash(&Ctx::new()).unwrap(),
        b.content_hash(&Ctx::new()).unwrap()
    );
    check_partition(&b);
}

/// The stored list is deduplicated on bits, not on the 1e-12 identity that the
/// closure check uses, so two spellings of one translation are two entries. A
/// translation moves no k point: the points are fixed by counting, and only the
/// document identity follows the spelling.
#[test]
fn respelled_translations_keep_the_points_and_move_only_the_identity() {
    let third = 1.0_f64 / 3.0;
    let c = cell(
        [[3., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        (0..3)
            .map(|i| Site {
                z: 1,
                fractional: [f64::from(i) * third, 0., 0.],
            })
            .collect(),
        [true; 3],
    );
    let shift = |x: f64| Operation {
        translation: [x, 0., 0.],
        ..Operation::IDENTITY
    };
    // 4/3 names the same translation and wraps to a neighbouring double.
    let respelled = 4.0_f64 / 3.0;
    assert_ne!(respelled.rem_euclid(1.0).to_bits(), third.to_bits());
    assert!((respelled.rem_euclid(1.0) - third).abs() < 1e-15);
    let s = spec([4, 2, 2], Centering::Gamma);
    let identity = Operation::IDENTITY;
    let lists = [
        vec![identity, shift(third), shift(2. * third)],
        vec![identity, shift(respelled), shift(2. * third)],
        vec![identity, shift(third), shift(respelled), shift(2. * third)],
    ];
    let ctx = Ctx::new();
    let mut stored = Vec::new();
    let mut hashes = Vec::new();
    for list in &lists {
        let mesh = build(&c, s, list, false);
        check_partition(&mesh);
        assert_eq!(mesh.points().len(), 16);
        assert!(mesh.points().iter().all(|p| p.multiplicity == 1));
        assert_eq!(mesh.full_to_irreducible(), (0..16).collect::<Vec<_>>());
        let document: serde_json::Value =
            serde_json::from_str(&mesh.to_json(&ctx).unwrap()).unwrap();
        stored.push(document["operations"].as_array().unwrap().len());
        hashes.push(mesh.content_hash(&ctx).unwrap());
    }
    assert_eq!(stored, [3, 3, 4]);
    assert_ne!(hashes[0], hashes[1]);
    assert_ne!(hashes[0], hashes[2]);
    assert_ne!(hashes[1], hashes[2]);
}

/// A translation the wrap cannot represent is refused there, under the cell's
/// own field and not one of the symmetry fields.
#[test]
fn unrepresentable_translations_are_refused_by_the_coordinate_wrap() {
    for bad in [f64::NAN, f64::INFINITY, 4_503_599_627_370_496.0] {
        let operation = Operation {
            translation: [0., bad, 0.],
            ..Operation::IDENTITY
        };
        let error = kpoints::build(
            &Ctx::new(),
            &cubic(),
            spec([2; 3], Centering::Gamma),
            &[Operation::IDENTITY, operation],
            false,
            Length::bohr(1e-7),
        )
        .unwrap_err();
        assert!(
            matches!(&error, QError::InvalidInput { field, .. } if field == "cell.fractional"),
            "{error}"
        );
    }
}

fn hexagonal() -> (Crystal, Vec<Operation>) {
    let c = cell(
        [[1., 0., 0.], [-0.5, 3.0_f64.sqrt() / 2., 0.], [0., 0., 2.]],
        vec![Site {
            z: 6,
            fractional: [0.; 3],
        }],
        [true; 3],
    );
    let generator = [[1, -1, 0], [1, 0, 0], [0, 0, 1]];
    let mut group = vec![Operation::IDENTITY];
    for _ in 1..6 {
        let last = group.last().unwrap().rotation;
        let rotation = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..3).map(|k| generator[i][k] * last[k][j]).sum())
        });
        group.push(Operation {
            rotation,
            translation: [0.; 3],
        });
    }
    (c, group)
}

#[test]
fn nonorthogonal_reciprocal_action_is_inverse_transpose_and_mesh_must_be_compatible() {
    let (c, group) = hexagonal();
    let mesh = build(&c, spec([3, 3, 1], Centering::Gamma), &group, false);
    let mut sizes = mesh
        .points()
        .iter()
        .map(|p| p.multiplicity)
        .collect::<Vec<_>>();
    sizes.sort_unstable();
    assert_eq!(sizes, [1, 2, 6]);
    check_partition(&mesh);
    // q' = [-q_y, q_x+q_y], not the direct-coordinate rotation.
    assert_eq!(mesh.full_to_irreducible()[4], mesh.full_to_irreducible()[8]);
    assert_ne!(mesh.full_to_irreducible()[4], mesh.full_to_irreducible()[1]);
    assert!(
        kpoints::build(
            &Ctx::new(),
            &c,
            spec([2, 2, 1], Centering::MonkhorstPack),
            &group,
            false,
            Length::bohr(1e-7)
        )
        .unwrap_err()
        .to_string()
        .contains("preserve this grid")
    );
}

#[test]
fn affine_fractional_translations_validate_sites_but_do_not_shift_k_points() {
    let c = cell(
        [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        vec![
            Site {
                z: 1,
                fractional: [0.1, 0.2, 0.1],
            },
            Site {
                z: 1,
                fractional: [-0.1, -0.2, 0.6],
            },
        ],
        [true; 3],
    );
    let screw = Operation {
        rotation: [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
        translation: [0., 0., 0.5],
    };
    let mesh = build(
        &c,
        spec([3, 3, 2], Centering::Gamma),
        &[Operation::IDENTITY, screw],
        false,
    );
    assert_eq!(mesh.points().len(), 10);
    check_partition(&mesh);
    let bad = Operation {
        translation: [0.; 3],
        ..screw
    };
    assert!(
        kpoints::build(
            &Ctx::new(),
            &c,
            spec([3, 3, 2], Centering::Gamma),
            &[Operation::IDENTITY, bad],
            false,
            Length::bohr(1e-7)
        )
        .is_err()
    );
}

#[test]
fn wrong_elements_or_missing_bijections_cannot_create_symmetry() {
    let inversion = Operation {
        rotation: [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
        translation: [0.; 3],
    };
    let sites = vec![
        Site {
            z: 1,
            fractional: [0.1, 0., 0.],
        },
        Site {
            z: 8,
            fractional: [-0.1, 0., 0.],
        },
    ];
    let c = cell([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], sites, [true; 3]);
    assert!(
        kpoints::build(
            &Ctx::new(),
            &c,
            spec([3; 3], Centering::Gamma),
            &[Operation::IDENTITY, inversion],
            false,
            Length::bohr(1e-7)
        )
        .is_err()
    );
    let sites = [-0.005, 0.005, 0.006]
        .map(|x| Site {
            z: 1,
            fractional: [x, 0., 0.],
        })
        .to_vec();
    let c = cell([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], sites, [true; 3]);
    let err = kpoints::build(
        &Ctx::new(),
        &c,
        spec([3; 3], Centering::Gamma),
        &[Operation::IDENTITY, inversion],
        false,
        Length::bohr(0.002),
    )
    .unwrap_err();
    assert!(err.to_string().contains("bijectively"));
    // Nearby sites with an actual perfect matching must not be refused by a greedy match:
    // at this tolerance the inverted third site reaches only the first two, which
    // first-fit and nearest-first both spend on the inverted first and second sites.
    assert!(
        kpoints::build(
            &Ctx::new(),
            &c,
            spec([1; 3], Centering::Gamma),
            &[Operation::IDENTITY, inversion],
            false,
            Length::bohr(0.0115)
        )
        .is_ok()
    );
}

#[test]
fn supplied_groups_must_be_unimodular_metric_preserving_and_closed() {
    let c = cubic();
    let s = spec([3; 3], Centering::Gamma);
    for r in [
        [[2, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[1, 1, 0], [0, 1, 0], [0, 0, 1]],
        [[1025, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    ] {
        let op = Operation {
            rotation: r,
            translation: [0.; 3],
        };
        assert!(
            kpoints::build(
                &Ctx::new(),
                &c,
                s,
                &[Operation::IDENTITY, op],
                false,
                Length::bohr(1e-7)
            )
            .is_err()
        );
    }
    let no_identity = Operation {
        rotation: [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
        translation: [0.; 3],
    };
    assert!(
        kpoints::build(
            &Ctx::new(),
            &c,
            s,
            &[no_identity],
            false,
            Length::bohr(1e-7)
        )
        .is_err()
    );
}

#[test]
fn nonperiodic_axes_are_singleton_and_symmetries_cannot_mix_them() {
    let mut c = cubic();
    c = cell(
        c.lattice().vectors_bohr(),
        c.sites().to_vec(),
        [true, true, false],
    );
    let s = spec([4, 4, 1], Centering::MonkhorstPack);
    let mesh = build(&c, s, &[], true);
    check_partition(&mesh);
    assert!(
        mesh.points()
            .iter()
            .all(|p| p.fractional[2].to_bits() == 0.0_f64.to_bits())
    );
    for bad in [
        spec([4, 4, 2], Centering::Gamma),
        MeshSpec {
            half_shift: [false, false, true],
            ..s
        },
    ] {
        assert!(kpoints::build(&Ctx::new(), &c, bad, &[], false, Length::bohr(1e-7)).is_err());
    }
    let swap = Operation {
        rotation: [[0, 0, 1], [0, 1, 0], [1, 0, 0]],
        translation: [0.; 3],
    };
    assert!(
        kpoints::build(
            &Ctx::new(),
            &c,
            s,
            &[Operation::IDENTITY, swap],
            false,
            Length::bohr(1e-7)
        )
        .is_err()
    );
}

#[test]
fn half_shifts_are_canonical_modulo_full_grid_steps() {
    let s = spec([4, 3, 1], Centering::MonkhorstPack);
    let shifted = build(
        &cubic(),
        MeshSpec {
            half_shift: [true, false, false],
            ..s
        },
        &[],
        false,
    );
    let gamma = build(&cubic(), spec([4, 3, 1], Centering::Gamma), &[], false);
    assert_eq!(shifted.points(), gamma.points());
    assert_ne!(
        shifted.content_hash(&Ctx::new()).unwrap(),
        gamma.content_hash(&Ctx::new()).unwrap()
    );
}

#[test]
fn invalid_controls_and_memory_admission_are_refused_and_cleaned_up() {
    let c = cubic();
    for n in [[0, 1, 1], [1_000_001, 1, 1]] {
        assert!(
            kpoints::build(
                &Ctx::new(),
                &c,
                spec(n, Centering::Gamma),
                &[],
                false,
                Length::bohr(1e-7)
            )
            .is_err()
        );
    }
    for tol in [0., -1., f64::NAN, f64::INFINITY, 0.25] {
        assert!(
            kpoints::build(
                &Ctx::new(),
                &c,
                spec([1; 3], Centering::Gamma),
                &[],
                false,
                Length::bohr(tol)
            )
            .is_err()
        );
    }
    let tiny = Ctx::new().with_memory_limit(1 << 20);
    assert_eq!(
        kpoints::build(
            &tiny,
            &c,
            spec([100, 100, 10], Centering::Gamma),
            &[],
            false,
            Length::bohr(1e-7)
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    let ctx = Ctx::new();
    let swap = Operation {
        rotation: [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
        translation: [0.; 3],
    };
    assert!(
        kpoints::build(
            &ctx,
            &c,
            spec([100, 101, 1], Centering::Gamma),
            &[Operation::IDENTITY, swap],
            false,
            Length::bohr(1e-7)
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(tiny.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        kpoints::build(
            &ctx,
            &c,
            spec([1; 3], Centering::Gamma),
            &[],
            false,
            Length::bohr(1e-7)
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
}

#[test]
fn meshes_and_hashes_repeat_bitwise_across_thread_pools() {
    let mut baseline = None;
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let result = pool.install(|| {
            let m = build(
                &cubic(),
                spec([4; 3], Centering::Gamma),
                &cubic_group(),
                true,
            );
            (
                m.content_hash(&Ctx::new()).unwrap(),
                m.to_json(&Ctx::new()).unwrap(),
            )
        });
        if let Some(expected) = &baseline {
            assert_eq!(expected, &result);
        }
        baseline = Some(result);
    }
}

#[test]
fn versioned_mesh_identity_and_serialization_obey_resource_controls() {
    let ctx = Ctx::new();
    let c = cubic();
    let s = spec([3; 3], Centering::Gamma);
    let a = build(&c, s, &[], false);
    assert_eq!(a, build(&c, s, &[Operation::IDENTITY], false));
    let value: serde_json::Value = serde_json::from_str(&a.to_json(&ctx).unwrap()).unwrap();
    assert_eq!(value["schema"], "kmesh/0.1");
    assert_eq!(value["operations"].as_array().unwrap().len(), 1);
    assert_eq!(
        value["operations"][0]["rotation"],
        serde_json::json!([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    );
    assert_eq!(
        value["crystal_hash"],
        c.content_hash(&ctx).unwrap().to_hex()
    );
    assert_eq!(value["full_to_irreducible"].as_array().unwrap().len(), 27);
    assert_eq!(a.spec(), s);
    let b = build(&c, s, &[], true);
    assert_ne!(a.content_hash(&ctx).unwrap(), b.content_hash(&ctx).unwrap());
    let large = build(&c, spec([10; 3], Centering::Gamma), &[], false);
    let tiny = Ctx::new().with_memory_limit(1 << 20);
    assert_eq!(large.to_json(&tiny).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(
        large.content_hash(&tiny).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tiny.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(a.to_json(&ctx).unwrap_err().code(), "CANCELLED");
    assert_eq!(a.content_hash(&ctx).unwrap_err().code(), "CANCELLED");
}

#[test]
fn symmetry_group_limits_and_matching_storage_are_admitted() {
    let ctx = Ctx::new();
    let s = spec([1; 3], Centering::Gamma);
    let bad = Operation {
        translation: [f64::NAN, 0.0, 0.0],
        ..Operation::IDENTITY
    };
    for ops in [vec![bad], vec![Operation::IDENTITY; 385]] {
        assert!(kpoints::build(&ctx, &cubic(), s, &ops, false, Length::bohr(1e-7)).is_err());
    }
    let c = cell(
        [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        vec![
            Site {
                z: 1,
                fractional: [0.; 3]
            };
            1100
        ],
        [true; 3],
    );
    let tiny = Ctx::new().with_memory_limit(1 << 20);
    let error = kpoints::build(
        &tiny,
        &c,
        s,
        &[Operation::IDENTITY],
        false,
        Length::bohr(1e-7),
    )
    .unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(tiny.memory().used(), 0);
}
