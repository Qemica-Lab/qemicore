use super::*;
use crate::symmetry::affine_canonical::{
    self as canonical,
    tests::{crystal, group, search},
};
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::Arc;

mod coefficients;

const LIMITS: Limits = Limits {
    max_rows: 100_000,
    max_reductions: 100_000,
};
const FORMS: canonical::Limits = canonical::Limits {
    max_products: 100_000_000,
    max_pair_tests: 1_000_000,
};

#[test]
fn private_zero_reduction_tail_preserves_public_positive_controls() {
    let ctx = Ctx::new();
    let source = crystal(0.5);
    let candidates = search(&ctx, &source, false);
    let identity = canonical::run(
        &ctx,
        &source,
        &candidates,
        group(&candidates, 1, true),
        FORMS,
    )
    .unwrap();
    let zero = Limits {
        max_reductions: 0,
        ..LIMITS
    };
    assert_eq!(
        run(&ctx, &identity, zero).unwrap_err().code(),
        "INVALID_INPUT"
    );
    let rows = run_remaining(&ctx, &identity, zero).unwrap();
    assert_eq!(rows.work().reductions, 0);
    assert!(rows.rows().is_empty());
    let translated = canonical::run(
        &ctx,
        &source,
        &candidates,
        group(&candidates, 2, true),
        FORMS,
    )
    .unwrap();
    assert_eq!(
        run_remaining(&ctx, &translated, zero).unwrap_err().code(),
        "UNSUPPORTED"
    );
    let mut reducer = space::Space::new(7, zero);
    let row = vec![0, 0, 0, 1, -1, 0, 0];
    reducer.insert(&ctx, row.clone()).unwrap();
    assert_eq!(reducer.insert(&ctx, row).unwrap_err().code(), "UNSUPPORTED");
    assert_eq!(reducer.work.reductions, 0);
}

fn reduced(rows: &[Vec<i128>]) -> (Vec<Vec<i128>>, usize, Work) {
    let ctx = Ctx::new();
    let mut space = space::Space::new(rows[0].len(), LIMITS);
    for row in rows {
        space.insert(&ctx, row.clone()).unwrap();
    }
    space.finish(&ctx).unwrap()
}

#[test]
fn independent_origin_elimination_is_order_scale_and_dependency_invariant() {
    // o_x+x=2, 2o_x+2y=6, o_y+z=4, and the sum of the first two.
    // Hence x-y+1=0; o_y and unconstrained o_z add no site equation.
    let rows = vec![
        vec![1, 0, 0, 1, 0, 0, -2],
        vec![2, 0, 0, 0, 2, 0, -6],
        vec![0, 1, 0, 0, 0, 1, -4],
        vec![3, 0, 0, 1, 2, 0, -8],
    ];
    let expected = vec![vec![1, -1, 0, 1]];
    for reverse in [false, true] {
        for shift in 0..rows.len() {
            let mut changed = rows.clone();
            changed.rotate_left(shift);
            if reverse {
                changed.reverse();
            }
            for (i, row) in changed.iter_mut().enumerate() {
                let factor = if i % 2 == 0 { -6 } else { 4 };
                for value in row {
                    *value *= factor;
                }
            }
            let (actual, rank, work) = reduced(&changed);
            assert_eq!(actual, expected);
            assert_eq!(rank, 2);
            assert_eq!(work.rows, 4);
            assert!(work.reductions > 0);
        }
    }
    // Independently cross-multiply the expected equation on valid/invalid sites.
    for (x, y) in [(2, 3), (-1, 0), (8, 9)] {
        assert_eq!(expected[0][0] * x + expected[0][1] * y + expected[0][3], 0);
    }
    assert_ne!(expected[0][0] * 2 + expected[0][1] * 2 + expected[0][3], 0);
}

#[test]
fn rational_pivots_backward_elimination_and_constant_rows_are_exact() {
    let rows = vec![vec![0, 0, 0, 2, 1, -1], vec![0, 0, 0, 1, 2, -1]];
    assert_eq!(reduced(&rows).0, vec![vec![3, 0, -1], vec![0, 3, -1]]);
    let mut contradictory = rows;
    contradictory.push(vec![0, 0, 0, 0, 0, -7]);
    assert_eq!(
        reduced(&contradictory).0,
        vec![vec![1, 0, 0], vec![0, 1, 0], vec![0, 0, 1]]
    );
    assert!(reduced(&[vec![0; 7], vec![0; 7]]).0.is_empty());
    assert_eq!(reduced(&[vec![0; 7], vec![0; 7]]).2.rows, 2);
}

#[test]
fn private_shape_and_checked_integer_failures_do_not_return_partial_spaces() {
    let ctx = Ctx::new();
    let mut space = space::Space::new(7, LIMITS);
    assert!(space.insert(&ctx, vec![0; 6]).is_err());
    assert!(
        space
            .insert(&ctx, vec![i128::MIN, 0, 0, 0, 0, 0, 1])
            .is_err()
    );
    let mut space = space::Space::new(7, LIMITS);
    space
        .insert(&ctx, vec![i128::MAX, 1, 0, 0, 0, 0, 0])
        .unwrap();
    assert!(matches!(
        space.insert(&ctx, vec![1, i128::MAX, 0, 0, 0, 0, 0]),
        Err(QError::Unsupported { .. })
    ));
}

#[test]
fn the_same_inversion_group_can_have_different_site_constraints() {
    // Identical affine operations {I,-I}, but different permutations of two
    // labelled sites. Fixed sites both equal the origin; swapped sites need
    // only have that origin as their midpoint. No physical fit is inferred.
    let mut fixed = Vec::new();
    let mut swapped = Vec::new();
    for axis in 0..3 {
        for site in 0..2 {
            let mut row = vec![0; 10];
            row[axis] = 2;
            row[3 + 3 * site + axis] = -2;
            fixed.push(row);
            let mut row = vec![0; 10];
            row[axis] = 2;
            row[3 + axis] = -1;
            row[6 + axis] = -1;
            swapped.push(row);
        }
    }
    let (fixed_rows, fixed_rank, _) = reduced(&fixed);
    let (swapped_rows, swapped_rank, _) = reduced(&swapped);
    assert_eq!(fixed_rank, 3);
    assert_eq!(swapped_rank, 3);
    assert_eq!(
        fixed_rows,
        vec![
            vec![1, 0, 0, -1, 0, 0, 0],
            vec![0, 1, 0, 0, -1, 0, 0],
            vec![0, 0, 1, 0, 0, -1, 0],
        ]
    );
    assert!(swapped_rows.is_empty());
}

fn translation_rows(sign: i128) -> Vec<Vec<i128>> {
    vec![
        vec![2, 0, 0, -2, 0, 0, sign],
        vec![0, 1, 0, 0, -1, 0, 0],
        vec![0, 0, 1, 0, 0, -1, 0],
    ]
}

#[test]
fn original_observations_agree_across_supplied_primitive_frames() {
    let ctx = Ctx::new();
    let source = crystal(0.5);
    let full = search(&ctx, &source, false);
    let primitive = search(&ctx, &source, true);
    let a = canonical::run(&ctx, &source, &full, group(&full, 2, true), FORMS).unwrap();
    let b = canonical::run(&ctx, &source, &primitive, group(&primitive, 1, true), FORMS).unwrap();
    let left = run(&ctx, &a, LIMITS).unwrap();
    let right = run(&ctx, &b, LIMITS).unwrap();
    assert_eq!(left.rows(), translation_rows(1));
    assert_eq!(left.rows(), right.rows());
    assert_eq!(left.origin_rank(), 0);
    assert_eq!(right.origin_rank(), 0);
    assert_eq!(left.work().rows, 18);
    assert_eq!(right.work().rows, 9);
    assert!(std::ptr::eq(left.form(), std::ptr::from_ref(&a)));
    assert!(std::ptr::eq(right.form(), std::ptr::from_ref(&b)));
    assert_eq!(left.form().source_hash(), right.form().source_hash());
    assert_eq!(right.form().candidates().mapping().len(), 2);
}

#[test]
fn negative_lifted_translations_keep_original_unwrapped_site_equations() {
    let ctx = Ctx::new();
    let source = crystal(-0.5);
    let candidates = search(&ctx, &source, false);
    let form = canonical::run(
        &ctx,
        &source,
        &candidates,
        group(&candidates, 2, true),
        FORMS,
    )
    .unwrap();
    assert!(
        form.lifted_translation_numerators()
            .iter()
            .any(|n| n[0] < 0)
    );
    assert_eq!(
        run(&ctx, &form, LIMITS).unwrap().rows(),
        translation_rows(-1)
    );
}

#[test]
fn every_native_group_annihilates_the_independent_exact_source_configuration() {
    let ctx = Ctx::new();
    let source = crystal(0.5);
    let candidates = search(&ctx, &source, false);
    let twice_configuration = [0, 0, 0, 1, 0, 0, 2];
    let mut nonzero_origin_rank = false;
    for index in 0..candidates.groups().group_count() {
        let form = canonical::run(&ctx, &source, &candidates, index, FORMS).unwrap();
        let equations = run(&ctx, &form, LIMITS).unwrap();
        nonzero_origin_rank |= equations.origin_rank() > 0;
        for row in equations.rows() {
            assert_eq!(row.len(), twice_configuration.len());
            assert_eq!(
                row.iter()
                    .zip(twice_configuration)
                    .map(|(a, b)| a * b)
                    .sum::<i128>(),
                0
            );
        }
    }
    assert!(nonzero_origin_rank);
    let form = canonical::run(
        &ctx,
        &source,
        &candidates,
        group(&candidates, 1, true),
        FORMS,
    )
    .unwrap();
    let equations = run(&ctx, &form, LIMITS).unwrap();
    assert!(equations.rows().is_empty());
    assert_eq!(
        equations.work(),
        Work {
            rows: 12,
            reductions: 0
        }
    );
}

#[test]
fn actual_row_and_reduction_limits_are_exact_and_failure_releases_storage() {
    let owner = Ctx::new();
    let source = crystal(0.5);
    let candidates = search(&owner, &source, false);
    let form = canonical::run(
        &owner,
        &source,
        &candidates,
        group(&candidates, 2, true),
        FORMS,
    )
    .unwrap();
    let ctx = Ctx::new();
    let work = run(&ctx, &form, LIMITS).unwrap().work();
    assert!(work.reductions > 0);
    let exact = Limits {
        max_rows: work.rows,
        max_reductions: work.reductions,
    };
    assert_eq!(run(&ctx, &form, exact).unwrap().work(), work);
    for limits in [
        Limits {
            max_rows: work.rows - 1,
            ..exact
        },
        Limits {
            max_reductions: work.reductions - 1,
            ..exact
        },
    ] {
        assert!(matches!(
            run(&ctx, &form, limits),
            Err(QError::Unsupported { .. })
        ));
        assert_eq!(ctx.memory().used(), 0);
    }
    for limits in [
        Limits {
            max_rows: 0,
            ..exact
        },
        Limits {
            max_reductions: 0,
            ..exact
        },
    ] {
        assert!(matches!(
            run(&ctx, &form, limits),
            Err(QError::InvalidInput { .. })
        ));
    }
    let (_, _, units) = plan(&form, LIMITS).unwrap();
    let bytes = u64::try_from(units).unwrap() * 16 + 4096;
    assert!(bytes < qemicore_common::ctx::MemoryBudget::THRESHOLD);
    // This small public fixture retains the shared small-allocation exemption.
    let exact_memory = Ctx::new().with_memory_limit(bytes);
    let result = run(&exact_memory, &form, LIMITS).unwrap();
    assert_eq!(exact_memory.memory().used(), 0);
    drop(result);
    assert_eq!(exact_memory.memory().used(), 0);
    // Independently exercise the same admission at a genuinely tracked size.
    let units = storage_units(300).unwrap();
    assert_eq!(units, 300 * 300 + 8 * 300 + 256);
    let bytes = u64::try_from(units).unwrap() * 16 + 4096;
    assert!(bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD);
    let large = Ctx::new().with_memory_limit(bytes);
    let reservation = admit(&large, units, 16).unwrap();
    assert_eq!(large.memory().used(), bytes);
    drop(reservation);
    assert_eq!(large.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(admit(&short, units, 16).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
    assert!(storage_units(usize::MAX).is_err());
    assert!(std::mem::size_of::<Vec<i128>>() + std::mem::size_of::<usize>() <= 7 * 16);
    assert!(std::mem::size_of::<Constraints<'_, '_, '_, '_>>() <= 4096);
}

struct Cancel {
    ctx: Ctx,
    final_event: bool,
}
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if (self.final_event && p.stage.ends_with("site_constraints") && p.fraction == Some(1.))
            || (!self.final_event && p.stage.ends_with("rows") && p.iteration == Some(2))
        {
            self.ctx.cancel_token().cancel();
        }
    }
}

#[test]
fn entry_intermediate_and_final_cancellation_never_leak_output_storage() {
    let owner = Ctx::new();
    let source = crystal(0.5);
    let candidates = search(&owner, &source, false);
    let form = canonical::run(
        &owner,
        &source,
        &candidates,
        group(&candidates, 2, true),
        FORMS,
    )
    .unwrap();
    let baseline = owner.memory().used();
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        run(&cancelled, &form, LIMITS).unwrap_err().code(),
        "CANCELLED"
    );
    for final_event in [false, true] {
        let base = Ctx::new();
        let ctx = base.clone().with_progress(Arc::new(Cancel {
            ctx: base,
            final_event,
        }));
        assert_eq!(run(&ctx, &form, LIMITS).unwrap_err().code(), "CANCELLED");
        assert_eq!(ctx.memory().used(), 0);
    }
    assert_eq!(owner.memory().used(), baseline);
}

#[test]
fn thread_counts_preserve_rows_origin_rank_and_actual_work() {
    let snapshots: Vec<_> = [1, 2, 8]
        .into_iter()
        .map(|threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let source = crystal(0.5);
                    let candidates = search(&ctx, &source, false);
                    let form = canonical::run(
                        &ctx,
                        &source,
                        &candidates,
                        group(&candidates, 4, false),
                        FORMS,
                    )
                    .unwrap();
                    let result = run(&ctx, &form, LIMITS).unwrap();
                    (result.rows().to_vec(), result.origin_rank(), result.work())
                })
        })
        .collect();
    assert_eq!(snapshots[0], snapshots[1]);
    assert_eq!(snapshots[0], snapshots[2]);
}
