use super::*;
use crate::{
    Lattice, Site,
    symmetry::{Operation, action_groups, candidates, translation_frame},
};
use qemicore_common::{
    ctx::{Progress, ProgressSink},
    units::Length,
};
use std::sync::Arc;

const ID: [[i32; 3]; 3] = Operation::IDENTITY.rotation;
const UNIT: [[i64; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const LIMITS: Limits = Limits {
    max_products: 100_000_000,
    max_pair_tests: 1_000_000,
};
pub(super) const SEARCH: action_groups::Limits = action_groups::Limits {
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
};

pub(super) fn crystal(second: f64) -> Crystal {
    Crystal::new(
        &Ctx::new(),
        Lattice::new([[2., 0., 0.], [0., 4., 0.], [0., 0., 8.]].map(|r| r.map(Length::bohr)))
            .unwrap(),
        [true; 3],
        vec![
            Site {
                z: 1,
                fractional: [0.; 3],
            },
            Site {
                z: 1,
                fractional: [second, 0., 0.],
            },
        ],
    )
    .unwrap()
}
fn translations(axis: [i32; 3]) -> Vec<lifted::SiteImage> {
    vec![
        lifted::SiteImage {
            target: 0,
            shift: [0; 3],
        },
        lifted::SiteImage {
            target: 1,
            shift: [0; 3],
        },
        lifted::SiteImage {
            target: 1,
            shift: [0; 3],
        },
        lifted::SiteImage {
            target: 0,
            shift: axis,
        },
    ]
}
pub(super) fn search<'ctx>(
    ctx: &'ctx Ctx,
    source: &Crystal,
    reduced: bool,
) -> primitive_search::Candidates<'ctx> {
    let images = translations([1, 0, 0]);
    let order = if reduced { 2 } else { 1 };
    let frame =
        translation_frame::run(ctx, source, &[ID; 2][..order], &images[..order * 2], 100).unwrap();
    primitive_search::run(
        ctx,
        source,
        &frame,
        action_groups::Settings {
            max_principal_strain: 0.,
            max_site_displacement: Length::bohr(0.),
        },
        SEARCH,
    )
    .unwrap()
}
pub(super) fn group(
    candidates: &primitive_search::Candidates<'_>,
    order: usize,
    pure: bool,
) -> usize {
    (0..candidates.groups().group_count())
        .find(|&index| {
            let members = candidates.groups().group(index).unwrap();
            members.len() == order
                && (!pure
                    || members
                        .iter()
                        .all(|&g| *candidates.groups().action(g).unwrap().rotation == ID))
        })
        .expect("requested native group")
}

// Independent integer arithmetic for small native fixtures, not production
// matrix helpers. Separate linear and translation identities prove the entire
// affine commuting diagram, not just one sampled point.
fn product(a: [[i128; 3]; 3], b: [[i128; 3]; 3]) -> [[i128; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}
fn transpose(a: [[i128; 3]; 3]) -> [[i128; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}
fn det(a: [[i128; 3]; 3]) -> i128 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}
fn verify(data: &data::Data, basis: [[i64; 3]; 3], index: u32, rotations: &[[[i32; 3]; 3]]) {
    let identity = UNIT.map(|r| r.map(i128::from));
    let h = data.numerator.map(|r| r.map(i128::from));
    let a = data.coordinates.map(|r| r.map(i128::from));
    let m = data.supplied_to_canonical.map(|r| r.map(i128::from));
    let q = data.kernel.len();
    assert_eq!(det(h), i128::from(data.index).pow(2));
    assert_eq!(
        product(h, transpose(a)),
        identity.map(|r| r.map(|v| v * i128::from(data.index)))
    );
    assert_eq!(
        product(a, transpose(basis.map(|r| r.map(i128::from)))),
        m.map(|r| r.map(|v| v * i128::from(index)))
    );
    assert_eq!(det(m), i128::try_from(q).unwrap());
    assert_eq!(data.index, index * u32::try_from(q).unwrap());
    assert_eq!(data.points.len() * q, rotations.len());
    assert_eq!(data.point_indices.len(), rotations.len());
    assert_eq!(data.lifted_translations.len(), rotations.len());
    for (raw, wrapped) in data.lifted_translations.iter().zip(&data.translations) {
        assert_eq!(
            raw.map(|v| v.rem_euclid(i64::from(data.denominator))),
            *wrapped
        );
    }
    assert!(
        data.points
            .windows(2)
            .all(|p| p[0].rotation < p[1].rotation)
    );
    for (g, rotation) in rotations.iter().enumerate() {
        let point = &data.points[data.point_indices[g]];
        assert_eq!(
            product(point.rotation, m),
            product(m, rotation.map(|r| r.map(i128::from)))
        );
        assert_eq!(det(point.rotation).abs(), 1);
        for (axis, row) in m.iter().enumerate() {
            let translated: i128 = row
                .iter()
                .zip(data.translations[g])
                .map(|(&a, b)| a * i128::from(b))
                .sum();
            assert_eq!(
                (translated - i128::from(point.numerator[axis]))
                    .rem_euclid(i128::from(data.denominator)),
                0
            );
        }
        assert_eq!(data.kernel.contains(&g), *rotation == ID);
        if *rotation == ID {
            assert_eq!(point.rotation, identity);
            assert_eq!(point.numerator, [0; 3]);
        }
    }
    for (point, operation) in data.points.iter().enumerate() {
        assert_eq!(
            data.point_indices.iter().filter(|&&p| p == point).count(),
            q
        );
        assert_eq!(
            data.point_indices.iter().position(|&p| p == point),
            Some(operation.original_operation)
        );
    }
}

#[test]
fn every_source_bound_group_preserves_all_observations_and_exact_identities() {
    let ctx = Ctx::new();
    let source = crystal(0.5);
    let original = source.to_json(&ctx).unwrap();
    for reduced in [false, true] {
        let candidates = search(&ctx, &source, reduced);
        let baseline = ctx.memory().used();
        for index in 0..candidates.groups().group_count() {
            let form = run(&ctx, &source, &candidates, index, LIMITS).unwrap();
            assert!(std::ptr::eq(
                form.candidates(),
                std::ptr::from_ref(&candidates)
            ));
            assert_eq!(form.source_hash(), source.content_hash(&ctx).unwrap());
            assert_eq!(form.group_index(), index);
            assert_eq!(form.candidates().mapping().len(), source.sites().len());
            assert_eq!(
                form.candidates().primitive_images().len(),
                source.sites().len()
            );
            let members = candidates.groups().group(index).unwrap();
            for (&member, rotation) in members.iter().zip(form.rotations()) {
                assert_eq!(
                    candidates.groups().action(member).unwrap().rotation,
                    rotation
                );
            }
            let order = u64::try_from(members.len()).unwrap();
            let p = u64::try_from(candidates.representatives().len()).unwrap();
            assert_eq!(
                form.work(),
                Work {
                    products: order * order * (2 * p + 1),
                    pair_tests: order * (order - 1) / 2
                }
            );
            verify(
                &form.data,
                candidates.numerator(),
                candidates.multiplicity(),
                form.rotations(),
            );
            drop(form);
            assert_eq!(ctx.memory().used(), baseline);
        }
    }
    assert_eq!(source.to_json(&ctx).unwrap(), original);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn translated_source_retains_distinct_lineage_and_the_same_algebraic_forms() {
    let ctx = Ctx::new();
    let source = crystal(0.5);
    let offset = [0.125, 0.0625, 0.03125];
    let moved = Crystal::new(
        &ctx,
        *source.lattice(),
        [true; 3],
        source
            .sites()
            .iter()
            .map(|site| Site {
                z: site.z,
                fractional: std::array::from_fn(|a| site.fractional[a] + offset[a]),
            })
            .collect(),
    )
    .unwrap();
    let a = search(&ctx, &source, false);
    let b = search(&ctx, &moved, false);
    assert_ne!(a.source_hash(), b.source_hash());
    assert_eq!(a.groups().group_count(), b.groups().group_count());
    for index in 0..a.groups().group_count() {
        let left = run(&ctx, &source, &a, index, LIMITS).unwrap();
        let right = run(&ctx, &moved, &b, index, LIMITS).unwrap();
        assert_eq!(left.numerator(), right.numerator());
        assert_eq!(left.index(), right.index());
        assert_eq!(left.coordinate_transform(), right.coordinate_transform());
        assert_eq!(left.point_operations(), right.point_operations());
        assert_eq!(left.work(), right.work());
        assert_ne!(left.source_hash(), right.source_hash());
        assert!(std::ptr::eq(left.candidates(), std::ptr::from_ref(&a)));
        assert!(std::ptr::eq(right.candidates(), std::ptr::from_ref(&b)));
    }
    // Algebraic agreement never permits substitution of the original source.
    assert!(run(&ctx, &moved, &a, 0, LIMITS).is_err());
    assert!(run(&ctx, &source, &b, 0, LIMITS).is_err());
}

#[test]
fn unwrapped_cochain_preserves_negative_translation_image_equations() {
    let ctx = Ctx::new();
    let source = crystal(-0.5);
    let candidates = search(&ctx, &source, false);
    let index = group(&candidates, 2, true);
    let form = run(&ctx, &source, &candidates, index, LIMITS).unwrap();
    let denominator = i64::from(form.denominator());
    let twice_positions = [0_i64, -1];
    let mut wrapped_violates_images = false;
    for (g, &member) in candidates.groups().group(index).unwrap().iter().enumerate() {
        let action = candidates.groups().action(member).unwrap();
        assert_eq!(*action.rotation, ID);
        let raw = form.lifted_translation_numerators()[g];
        let wrapped = form.translation_numerators()[g];
        assert_eq!(raw.map(|n| n.rem_euclid(denominator)), wrapped);
        for (i, image) in action.images.iter().enumerate() {
            let original = denominator
                * (twice_positions[i]
                    - twice_positions[image.target]
                    - 2 * i64::from(image.shift[0]));
            assert_eq!(original + 2 * raw[0], 0);
            wrapped_violates_images |= original + 2 * wrapped[0] != 0;
            assert_eq!(raw[1..], [0, 0]);
            assert_eq!(image.shift[1..], [0, 0]);
        }
    }
    assert!(
        form.lifted_translation_numerators()
            .iter()
            .any(|n| n[0] < 0)
    );
    assert!(wrapped_violates_images);
    verify(
        &form.data,
        candidates.numerator(),
        candidates.multiplicity(),
        form.rotations(),
    );
}

#[test]
fn nonmaximal_supplied_frames_have_the_same_full_translation_lattice() {
    let ctx = Ctx::new();
    let source = crystal(0.5);
    let left = search(&ctx, &source, false);
    let right = search(&ctx, &source, true);
    let a = run(&ctx, &source, &left, group(&left, 2, true), LIMITS).unwrap();
    let b = run(&ctx, &source, &right, group(&right, 1, true), LIMITS).unwrap();
    assert_eq!(left.multiplicity(), 1);
    assert_eq!(right.multiplicity(), 2);
    assert_eq!(a.index(), 2);
    assert_eq!(a.numerator(), b.numerator());
    assert_eq!(a.coordinate_transform(), b.coordinate_transform());
    assert_eq!(a.kernel_operations().len(), 2);
    assert_eq!(b.kernel_operations().len(), 1);
    assert_eq!(
        a.point_operations()[0].rotation,
        b.point_operations()[0].rotation
    );
    assert_eq!(a.point_operations()[0].numerator, [0; 3]);
    assert_eq!(b.point_operations()[0].numerator, [0; 3]);
    assert_eq!(
        a.candidates().mapping().len(),
        b.candidates().mapping().len()
    );
    assert_eq!(a.work().products, 20);
    assert_eq!(b.work().products, 3);
}

#[test]
fn exact_and_one_short_work_limits_and_invalid_public_inputs() {
    let owner = Ctx::new();
    let source = crystal(0.5);
    let candidates = search(&owner, &source, false);
    let index = group(&candidates, 4, false);
    let ctx = Ctx::new();
    let expected = run(&ctx, &source, &candidates, index, LIMITS)
        .unwrap()
        .work();
    assert_eq!(
        expected,
        Work {
            products: 80,
            pair_tests: 6
        }
    );
    let exact = Limits {
        max_products: expected.products,
        max_pair_tests: expected.pair_tests,
    };
    assert_eq!(
        run(&ctx, &source, &candidates, index, exact)
            .unwrap()
            .work(),
        expected
    );
    for limits in [
        Limits {
            max_products: 79,
            ..exact
        },
        Limits {
            max_pair_tests: 5,
            ..exact
        },
    ] {
        assert!(matches!(
            run(&ctx, &source, &candidates, index, limits),
            Err(QError::Unsupported { .. })
        ));
    }
    for limits in [
        Limits {
            max_products: 0,
            ..exact
        },
        Limits {
            max_pair_tests: 0,
            ..exact
        },
    ] {
        assert!(matches!(
            run(&ctx, &source, &candidates, index, limits),
            Err(QError::InvalidInput { .. })
        ));
    }
    assert!(run(&ctx, &source, &candidates, usize::MAX, LIMITS).is_err());
    assert!(
        run(&ctx, &crystal(1.5), &candidates, index, LIMITS)
            .unwrap_err()
            .to_string()
            .contains("unchanged bulk")
    );
    let slab = Crystal::new(
        &Ctx::new(),
        *source.lattice(),
        [true, true, false],
        source.sites().to_vec(),
    )
    .unwrap();
    assert!(run(&ctx, &slab, &candidates, index, LIMITS).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn nonfaithful_affine_actions_are_outer_errors() {
    let ctx = Ctx::new();
    let source = crystal(1.);
    let candidates = search(&ctx, &source, false);
    let index = group(&candidates, 2, true);
    let baseline = ctx.memory().used();
    let error = run(&ctx, &source, &candidates, index, LIMITS).unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("nonfaithful affine group"));
    assert_eq!(ctx.memory().used(), baseline);
}

struct Cancel {
    ctx: Ctx,
    stage: &'static str,
    final_event: bool,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.stage)
            && if self.final_event {
                p.fraction == Some(1.)
            } else {
                p.iteration == Some(1)
            }
        {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn entry_pair_kernel_operation_and_final_cancellation_preserve_borrowed_storage() {
    let owner = Ctx::new();
    let source = crystal(0.5);
    let candidates = search(&owner, &source, false);
    let index = group(&candidates, 2, true);
    let baseline = owner.memory().used();
    for stage in [
        "entry",
        "affine_canonical/pairs",
        "affine_canonical/kernel",
        "affine_canonical/operations",
        "symmetry/affine_canonical",
    ] {
        let ctx = Ctx::new().child("test-job");
        let running = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            stage,
            final_event: stage == "symmetry/affine_canonical",
        }));
        if stage == "entry" {
            ctx.cancel_token().cancel();
        }
        assert!(
            matches!(
                run(&running, &source, &candidates, index, LIMITS),
                Err(QError::Cancelled { .. })
            ),
            "{stage}"
        );
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(owner.memory().used(), baseline);
    }
}

#[test]
fn hash_admission_packing_budget_and_checked_layout_bounds() {
    let owner = Ctx::new();
    let source = crystal(0.5);
    let candidates = search(&owner, &source, false);
    let large = Crystal::new(
        &Ctx::new(),
        *source.lattice(),
        [true; 3],
        vec![source.sites()[0]; 8192],
    )
    .unwrap();
    let small = Ctx::new().with_memory_limit(1);
    assert_eq!(
        run(&small, &large, &candidates, 0, LIMITS)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(small.memory().used(), 0);
    let plan = plan(2, 16_384, LIMITS).unwrap();
    let bytes = 64 * 2 * (16_384 + 2) + 4096;
    assert_eq!(plan.packing, 2 * (16_384 + 2));
    let ctx = Ctx::new().with_memory_limit(bytes);
    let reservation = admit(&ctx, plan.packing, 64).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    drop(reservation);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        admit(&short, plan.packing, 64).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    assert!(
        super::plan(
            1,
            usize::MAX,
            Limits {
                max_products: u64::MAX,
                max_pair_tests: u64::MAX
            }
        )
        .is_err()
    );
    assert!(super::plan(385, 1, LIMITS).is_err());
    assert!(std::mem::size_of::<lifted::SiteImage>() <= 64);
    assert!(
        std::mem::size_of::<PointOperation>()
            + std::mem::size_of::<[[i32; 3]; 3]>()
            + 2 * std::mem::size_of::<[i64; 3]>()
            + 2 * std::mem::size_of::<usize>()
            <= 512
    );
    assert!(std::mem::size_of::<Form<'_, '_>>() < 4096);
}

pub(super) fn raw(
    ctx: &Ctx,
    rotations: &[[[i32; 3]; 3]],
    images: &[lifted::SiteImage],
    basis: [[i64; 3]; 3],
    index: u32,
) -> data::Data {
    let resolution = lifted::run(
        ctx,
        rotations,
        images,
        images.len() / rotations.len(),
        100_000,
    )
    .unwrap();
    let out = data::build(ctx, basis, index, rotations, &resolution).unwrap();
    verify(&out, basis, index, rotations);
    out
}

pub(super) fn reflected_half(v: [i32; 3], r: [[i32; 3]; 3]) -> Packed {
    let rotations = vec![ID, ID, r, r];
    let mut images = Vec::new();
    for (g, rotation) in rotations.iter().enumerate() {
        let translation = i64::try_from(g % 2).unwrap();
        for site in 0..2 {
            let target = (site + g % 2) % 2;
            let shift = std::array::from_fn(|axis| {
                let numerator = (0..3)
                    .map(|j| {
                        i64::from(rotation[axis][j])
                            * i64::try_from(site).unwrap()
                            * i64::from(v[j])
                    })
                    .sum::<i64>()
                    + (translation - i64::try_from(target).unwrap()) * i64::from(v[axis]);
                assert_eq!(numerator % 2, 0);
                i32::try_from(numerator / 2).unwrap()
            });
            images.push(lifted::SiteImage { target, shift });
        }
    }
    (rotations, images)
}

#[test]
fn wider_rotations_and_nondiagonal_full_frames_have_exact_commuting_diagrams() {
    let ctx = Ctx::new();
    let r = [[1, 1024, 0], [0, -1, 0], [0, 0, 1]];
    let (rotations, images) = reflected_half([1, 0, 0], r);
    let out = raw(&ctx, &rotations, &images, UNIT, 1);
    assert_eq!(out.index, 2);
    assert_eq!(out.supplied_to_canonical, [[2, 0, 0], [0, 1, 0], [0, 0, 1]]);
    assert!(
        out.points
            .iter()
            .any(|p| p.rotation == [[1, 2048, 0], [0, -1, 0], [0, 0, 1]])
    );
    let (rotations, images) = reflected_half([1, 1, 0], [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]);
    let out = raw(&ctx, &rotations, &images, UNIT, 1);
    assert_eq!(out.numerator, [[1, 1, 0], [0, 2, 0], [0, 0, 2]]);
    assert_eq!(out.coordinates, [[2, 0, 0], [-1, 1, 0], [0, 0, 1]]);
    assert!(out.points.iter().any(|p| p.numerator != [0; 3]));
}

#[test]
fn equal_index_is_not_lattice_equality_and_composed_frames_are_canonical() {
    let ctx = Ctx::new();
    let x = translations([1, 0, 0]);
    let y = translations([0, 1, 0]);
    let a = raw(&ctx, &[ID; 2], &x, UNIT, 1);
    let b = raw(&ctx, &[ID; 2], &y, UNIT, 1);
    assert_eq!(a.index, b.index);
    assert_ne!(a.numerator, b.numerator);
    let xy = raw(&ctx, &[ID; 2], &y, a.numerator, a.index);
    let yx = raw(&ctx, &[ID; 2], &x, b.numerator, b.index);
    assert_eq!(xy.index, 4);
    assert_eq!(xy.numerator, yx.numerator);
    assert_eq!(xy.numerator, [[2, 0, 0], [0, 2, 0], [0, 0, 4]]);
}

#[test]
fn site_gauges_and_operation_reordering_preserve_canonical_integer_content() {
    let ctx = Ctx::new();
    let (rotations, images) = reflected_half([1, 1, 0], [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]);
    let expected = raw(&ctx, &rotations, &images, UNIT, 1);
    let gauge = [[3, -2, 1], [-4, 1, -3]];
    let gauged: Vec<_> = images
        .iter()
        .enumerate()
        .map(|(i, image)| {
            let g = i / 2;
            let site = i % 2;
            lifted::SiteImage {
                target: image.target,
                shift: std::array::from_fn(|a| {
                    image.shift[a]
                        + (0..3)
                            .map(|j| rotations[g][a][j] * gauge[site][j])
                            .sum::<i32>()
                        - gauge[image.target][a]
                }),
            }
        })
        .collect();
    let order = [2, 0, 3, 1];
    let rs = order.map(|g| rotations[g]);
    let is: Vec<_> = order
        .iter()
        .flat_map(|&g| gauged[2 * g..2 * g + 2].iter().copied())
        .collect();
    let actual = raw(&ctx, &rs, &is, UNIT, 1);
    assert_eq!(actual.numerator, expected.numerator);
    assert_eq!(actual.coordinates, expected.coordinates);
    assert_eq!(actual.supplied_to_canonical, expected.supplied_to_canonical);
    assert_eq!(
        actual
            .points
            .iter()
            .map(|p| (p.rotation, p.numerator))
            .collect::<Vec<_>>(),
        expected
            .points
            .iter()
            .map(|p| (p.rotation, p.numerator))
            .collect::<Vec<_>>()
    );
    assert_eq!(actual.pair_tests, expected.pair_tests);
}

#[test]
fn thread_counts_preserve_bound_form_and_counters() {
    let owner = Ctx::new();
    let source = crystal(0.5);
    let candidates = search(&owner, &source, false);
    let index = group(&candidates, 4, false);
    let snapshot = |ctx: &Ctx| {
        let f = run(ctx, &source, &candidates, index, LIMITS).unwrap();
        format!(
            "{:?}",
            (
                f.numerator(),
                f.index(),
                f.coordinate_transform(),
                f.supplied_to_canonical(),
                f.translation_numerators(),
                f.lifted_translation_numerators(),
                f.kernel_operations(),
                f.point_operations(),
                f.point_indices(),
                f.work()
            )
        )
    };
    let expected = snapshot(&Ctx::new());
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        assert_eq!(pool.install(|| snapshot(&Ctx::new())), expected);
    }
}

#[test]
fn invalid_frames_nonexact_division_and_arithmetic_overflow_fail_closed() {
    assert_eq!(math::frame(UNIT, 1).unwrap(), UNIT);
    for (basis, index) in [
        (UNIT, 0),
        ([[1, 0, 0], [0, 1, 0], [0, 0, 4]], 2),
        ([[1, 2, 0], [0, 1, 0], [0, 0, 1]], 1),
        ([[-1, 0, 0], [0, 1, 0], [0, 0, 1]], 1),
    ] {
        assert!(math::frame(basis, index).is_err());
    }
    assert!(math::divide(1, 2).is_err());
    assert!(math::divide(1, 0).is_err());
    for value in [
        math::add(i128::MAX, 1),
        math::sub(i128::MIN, 1),
        math::mul(i128::MAX, 2),
        math::divide(i128::MIN, -1),
    ] {
        assert!(matches!(value, Err(QError::Unsupported { .. })));
    }
    assert!(math::narrow(i128::MAX).is_err());
    assert!(math::inverse_identities(math::ID, math::ID, 2).is_err());
}
