//! Private algebra fixtures, not source-bound candidate discovery or physical fits.
use super::*;
use crate::origin::exact::{Operations, Origin};

fn input<'a>(
    data: &'a data::Data,
    rotations: &'a [[[i32; 3]; 3]],
    basis: [[i64; 3]; 3],
    index: u32,
) -> transport::Input<'a> {
    transport::Input {
        data,
        rotations,
        basis,
        index,
    }
}
fn search(
    ctx: &Ctx,
    source: transport::Input<'_>,
    target: &transport::Expanded<'_>,
) -> inclusion::Search {
    inclusion::run(
        ctx,
        Operations {
            rotations: source.rotations,
            numerators: &source.data.translations,
            denominator: source.data.denominator,
        },
        Operations {
            rotations: &target.rotations,
            numerators: &target.numerators,
            denominator: target.denominator,
        },
        LIMITS.origin,
    )
    .unwrap()
}
fn verify(source: transport::Input<'_>, target: &transport::Expanded<'_>, origin: Origin) {
    // Independent injection by common-denominator cross multiplication, with an
    // explicit target-use mask; no production frame or origin arithmetic helpers.
    let d =
        i128::from(source.data.denominator) * i128::from(target.denominator) * origin.denominator;
    let mut used = vec![false; target.rotations.len()];
    for (r, n) in source.rotations.iter().zip(&source.data.translations) {
        let found = target
            .rotations
            .iter()
            .enumerate()
            .position(|(i, t)| {
                !used[i]
                    && r == t
                    && (0..3).all(|a| {
                        let shift: i128 = (0..3)
                            .map(|b| {
                                (i128::from(r[a][b]) - i128::from(a == b)) * origin.numerators[b]
                            })
                            .sum();
                        (i128::from(n[a]) * (d / i128::from(source.data.denominator))
                            + shift * (d / origin.denominator)
                            - i128::from(target.numerators[i][a])
                                * (d / i128::from(target.denominator)))
                        .rem_euclid(d)
                            == 0
                    })
            })
            .expect("independent exact injection");
        used[found] = true;
    }
}

#[test]
fn coefficient_2048_is_not_narrowed_when_transporting_to_the_supplied_basis() {
    let ctx = Ctx::new();
    let (rotations, images) =
        fixtures::reflected_half([1, 0, 0], [[1, 1024, 0], [0, -1, 0], [0, 0, 1]]);
    let data = fixtures::raw(&ctx, &rotations, &images, UNIT, 1);
    assert!(data.points.iter().any(|p| p.rotation[0][1] == 2048));
    let source = input(&data, &rotations, UNIT, 1);
    let frame = transport::Frame::new(source, source).unwrap().unwrap();
    let mut work = Work::default();
    let expanded = transport::run(&ctx, source, source, &frame, LIMITS, &mut work)
        .unwrap()
        .unwrap();
    assert_eq!(expanded.rotations.len(), 4);
    assert!(
        expanded
            .rotations
            .iter()
            .all(|r| r.iter().flatten().all(|v| v.unsigned_abs() <= 1024))
    );
    assert_eq!(expanded.group_index, 1);
    verify(
        source,
        &expanded,
        search(&ctx, source, &expanded).included_at.unwrap(),
    );
}

#[test]
fn nonzero_origins_and_screw_glide_exclusions_are_verified_without_float_tolerances() {
    let ctx = Ctx::new();
    for (case, (rotation, axis)) in [
        ([[-1, 0, 0], [0, 1, 0], [0, 0, 1]], 0),
        ([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], 2),
        ([[1, 0, 0], [0, 1, 0], [0, 0, -1]], 1),
    ]
    .into_iter()
    .enumerate()
    {
        let (rotations, images) = fixtures::reflected_half([1, 0, 0], rotation);
        let a = fixtures::raw(&ctx, &rotations, &images, UNIT, 1);
        let mut b = fixtures::raw(&ctx, &rotations, &images, UNIT, 1);
        for point in &mut b.points {
            if point.rotation != UNIT.map(|r| r.map(i128::from)) {
                point.numerator[axis] = (point.numerator[axis] + 2) % 4;
            }
        }
        let source = input(&a, &rotations, UNIT, 1);
        let target = input(&b, &rotations, UNIT, 1);
        let frame = transport::Frame::new(source, target).unwrap().unwrap();
        let expanded = transport::run(&ctx, source, target, &frame, LIMITS, &mut Work::default())
            .unwrap()
            .unwrap();
        let result = search(&ctx, source, &expanded);
        if case == 0 {
            let origin = result.included_at.unwrap();
            assert_ne!(origin.numerators, [0; 3]);
            assert!(result.candidates > 1);
            verify(source, &expanded, origin);
            assert_eq!(
                inclusion::run(
                    &ctx,
                    Operations {
                        rotations: source.rotations,
                        numerators: &a.translations,
                        denominator: a.denominator
                    },
                    Operations {
                        rotations: &expanded.rotations,
                        numerators: &expanded.numerators,
                        denominator: expanded.denominator
                    },
                    inclusion::Limits {
                        max_candidates: result.candidates - 1,
                        ..LIMITS.origin
                    }
                )
                .unwrap_err()
                .code(),
                "UNSUPPORTED"
            );
        } else {
            assert!(result.included_at.is_none());
        }
    }
}

#[test]
fn larger_translation_quotients_have_independently_complete_cosets_and_exact_admission() {
    let owner = Ctx::new();
    let images = [lifted::SiteImage {
        target: 0,
        shift: [0; 3],
    }];
    let source_data = fixtures::raw(&owner, &[ID], &images, UNIT, 1);
    let source = input(&source_data, &[ID], UNIT, 1);
    let basis = [[1, 0, 0], [0, 512, 0], [0, 0, 512]];
    let target_data = fixtures::raw(&owner, &[ID], &images, basis, 512);
    let target = input(&target_data, &[ID], basis, 512);
    let frame = transport::Frame::new(source, target).unwrap().unwrap();
    let mut work = Work::default();
    let expanded = transport::run(&owner, source, target, &frame, LIMITS, &mut work)
        .unwrap()
        .unwrap();
    assert_eq!(expanded.group_index, 512);
    assert_eq!(work.coset_generations, 3 * 512);
    assert_eq!(work.expanded_operations, 512);
    assert_eq!(expanded.denominator, 512);
    // Analytic quotient: all and only j/512 along x, in sorted order.
    assert_eq!(
        expanded.numerators,
        (0..512).map(|j| [j, 0, 0]).collect::<Vec<_>>()
    );
    verify(
        source,
        &expanded,
        search(&owner, source, &expanded).included_at.unwrap(),
    );
    let basis = [[1, 0, 0], [0, 8192, 0], [0, 0, 8192]];
    let target_data = fixtures::raw(&owner, &[ID], &images, basis, 8192);
    let target = input(&target_data, &[ID], basis, 8192);
    let frame = transport::Frame::new(source, target).unwrap().unwrap();
    let bytes = 128 * (8192 + 1 + 8192 + 1) + 4096;
    let limits = Limits {
        max_coset_pair_tests: 1,
        ..LIMITS
    };
    let ctx = Ctx::new().with_memory_limit(bytes);
    assert_eq!(
        transport::run(&ctx, source, target, &frame, limits, &mut Work::default())
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        transport::run(&short, source, target, &frame, limits, &mut Work::default())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    assert!(std::mem::size_of::<[i128; 3]>() <= 128);
    assert!(std::mem::size_of::<[[i32; 3]; 3]>() + std::mem::size_of::<[i64; 3]>() <= 128);
    assert!(
        std::mem::size_of::<Containment<'_, '_, '_>>() + std::mem::size_of::<transport::Frame>()
            < 4096
    );
}

#[test]
fn sheared_multi_axis_cosets_match_an_independent_complete_residue_oracle() {
    let ctx = Ctx::new();
    let images = [lifted::SiteImage {
        target: 0,
        shift: [0; 3],
    }];
    let source_data = fixtures::raw(&ctx, &[ID], &images, UNIT, 1);
    let source = input(&source_data, &[ID], UNIT, 1);
    // Each explicit coordinate matrix M satisfies M*transpose(basis)=q*I.
    // The second quotient is noncyclic: it has 32 elements, all killed by 8.
    for (q, basis, matrix) in [
        (
            12_u32,
            [[4, 2, 1], [0, 6, 3], [0, 0, 6]],
            [[3_i64, 0, 0], [-1, 2, 0], [0, -1, 2]],
        ),
        (
            32,
            // Canonical row Hermite representative: subtract the second row
            // from [16, 8, 4], preserving the lattice and noncyclic quotient.
            [[16, 0, 0], [0, 8, 4], [0, 0, 8]],
            [[2, 0, 0], [0, 4, 0], [0, -2, 4]],
        ),
    ] {
        let modulus = i64::from(q);
        for (i, row) in matrix.iter().enumerate() {
            for (j, column) in basis.iter().enumerate() {
                assert_eq!(
                    row.iter().zip(column).map(|(a, b)| a * b).sum::<i64>(),
                    if i == j { modulus } else { 0 }
                );
            }
        }
        let target_data = fixtures::raw(&ctx, &[ID], &images, basis, q);
        let target = input(&target_data, &[ID], basis, q);
        let frame = transport::Frame::new(source, target).unwrap().unwrap();
        let mut work = Work::default();
        let expanded = transport::run(&ctx, source, target, &frame, LIMITS, &mut work)
            .unwrap()
            .unwrap();
        // Enumerate the full q^3 residue cube, without production inverse,
        // generator closure, sorting, or coordinate-transform helpers.
        let mut expected = Vec::new();
        for x in 0..modulus {
            for y in 0..modulus {
                for z in 0..modulus {
                    let residue = [x, y, z];
                    if matrix.iter().all(|row| {
                        row.iter()
                            .zip(residue)
                            .map(|(a, b)| a * b)
                            .sum::<i64>()
                            .rem_euclid(modulus)
                            == 0
                    }) {
                        expected.push(residue);
                    }
                }
            }
        }
        assert_eq!(expected.len(), usize::try_from(q).unwrap());
        assert_eq!(expanded.numerators, expected);
        assert_eq!(expanded.denominator, q);
        assert_eq!(expanded.group_index, u64::from(q));
        assert!(expanded.rotations.iter().all(|r| *r == ID));
        assert_eq!(work.coset_generations, 3 * u64::from(q));
        assert_eq!(work.expanded_operations, u64::from(q));
        if q == 32 {
            assert!(expected.iter().flatten().all(|v| (8 * v) % modulus == 0));
        }
        verify(
            source,
            &expanded,
            search(&ctx, source, &expanded).included_at.unwrap(),
        );
    }
}

#[test]
fn unsupported_denominator_and_inconsistent_private_coordinates_fail_closed() {
    let ctx = Ctx::new();
    let images = [lifted::SiteImage {
        target: 0,
        shift: [0; 3],
    }];
    let source_data = fixtures::raw(&ctx, &[ID], &images, UNIT, 1);
    let source = input(&source_data, &[ID], UNIT, 1);
    let k = u32::MAX;
    let basis = [[1, 0, 0], [0, i64::from(k), 0], [0, 0, i64::from(k)]];
    let rotations = [ID, [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]];
    let mut target_data = fixtures::raw(&ctx, &rotations, &[images[0]; 2], basis, k);
    let target = input(&target_data, &rotations, basis, k);
    let frame = transport::Frame::new(source, target).unwrap().unwrap();
    let limits = Limits {
        max_cosets: u64::MAX,
        max_expanded_operations: u64::MAX,
        origin: inclusion::Limits {
            max_target_operations: usize::MAX,
            ..LIMITS.origin
        },
        ..LIMITS
    };
    assert_eq!(
        transport::run(&ctx, source, target, &frame, limits, &mut Work::default())
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
    assert_eq!(ctx.memory().used(), 0);
    target_data.coordinates[0][0] -= 1;
    assert_eq!(
        transport::Frame::new(source, input(&target_data, &rotations, basis, k))
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        math::product([[i128::MAX; 3]; 3], [[2; 3]; 3])
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
}
