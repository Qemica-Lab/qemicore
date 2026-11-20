use super::*;
use crate::symmetry::affine_canonical::{
    self as canonical, constraints,
    tests::{crystal, group, search},
};
use qemicore_common::ctx::{Progress, ProgressSink};
use std::sync::Arc;

const ID: [[f64; 3]; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
const LIMITS: Limits = Limits {
    max_coordinates: 6,
    max_rank: 6,
};
const FORMS: canonical::Limits = canonical::Limits {
    max_products: 100_000_000,
    max_pair_tests: 1_000_000,
};
const ROWS: constraints::Limits = constraints::Limits {
    max_rows: 100_000,
    max_reductions: 100_000,
};

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 2e-12, "{actual:?} != {expected:?}");
    }
}

#[test]
fn independent_affine_projection_is_orthogonal_and_idempotent() {
    // x-z=-1, y+z=4. The closest point to zero is (2,7,5)/3.
    let ctx = Ctx::new();
    let basis = Basis::build(&ctx, &[vec![1, 0, -1, 1], vec![0, 1, 1, -4]], 3, ID).unwrap();
    assert_eq!(basis.orthogonal.len(), 2);
    let mut result = [99.; 3];
    basis.project_into(&ctx, &[0.; 3], &mut result).unwrap();
    close(&result, &[2. / 3., 7. / 3., 5. / 3.]);
    // Null direction (1,-1,1) is orthogonal to the correction.
    assert!((result[0] - result[1] + result[2]).abs() < 1e-12);
    let mut twice = [99.; 3];
    basis.project_into(&ctx, &result, &mut twice).unwrap();
    close(&result, &twice);
    basis
        .project_into(&ctx, &[1., -1., 1.], &mut twice)
        .unwrap();
    close(&twice, &[5. / 3., 4. / 3., 8. / 3.]);
}

#[test]
fn oblique_frame_projects_in_working_norm_and_preserves_original_equations() {
    let ctx = Ctx::new();
    let t = [[2., 1., 0.], [0., 1., 0.], [0., 0., 3.]];
    let basis = Basis::build(&ctx, &[vec![1, 0, 0, -1], vec![0, 0, 1, -6]], 3, t).unwrap();
    let mut result = [0.; 3];
    basis.project_into(&ctx, &[0.; 3], &mut result).unwrap();
    close(&result, &[0.4, 0.2, 2.]);
    assert!((2. * result[0] + result[1] - 1.).abs() < 1e-12);
    assert!((3. * result[2] - 6.).abs() < 1e-12);
    for scale in [1e-100, 1., 1e100] {
        let scaled = t.map(|r| r.map(|v| v * scale));
        let basis = Basis::build(&ctx, &[vec![1, 1, 0, 0]], 3, scaled).unwrap();
        basis
            .project_into(&ctx, &[1., 0., 4.], &mut result)
            .unwrap();
        close(&result, &[0.5, -0.5, 4.]);
    }
}

#[test]
fn full_rank_and_constants_survive_both_orthogonalization_passes() {
    let ctx = Ctx::new();
    let rows = [vec![2, 1, 0, -4], vec![0, 3, 1, -9], vec![0, 0, 1, -3]];
    let basis = Basis::build(&ctx, &rows, 3, ID).unwrap();
    assert_eq!(basis.orthogonal.len(), rows.len());
    let mut result = [0.; 3];
    basis
        .project_into(&ctx, &[10., -4., 17.], &mut result)
        .unwrap();
    close(&result, &[1., 2., 3.]);
}

#[test]
fn collapsed_exact_directions_are_refused_not_dropped() {
    let ctx = Ctx::new();
    for rows in [
        [
            vec![1, 0, 1_000_000_000_000, 0],
            vec![0, 1, 1_000_000_000_000, 0],
        ],
        [vec![1, 0, 0, 0], vec![2, 0, 0, 0]],
    ] {
        assert!(matches!(
            Basis::build(&ctx, &rows, 3, ID),
            Err(QError::Unsupported { .. })
        ));
    }
}

#[test]
fn integer_constant_shape_and_frame_domains_fail_closed() {
    let ctx = Ctx::new();
    for row in [
        vec![0, 0, 0, 1],
        vec![0; 4],
        vec![1, 0, 0],
        vec![MAX_INTEGER + 1, 0, 0, 0],
        vec![i128::MIN, 0, 0, 0],
    ] {
        assert!(Basis::build(&ctx, &[row], 3, ID).is_err());
    }
    assert!(Basis::build(&ctx, &[vec![MAX_INTEGER, 0, 0, -MAX_INTEGER]], 3, ID).is_ok());
    for t in [
        [[0.; 3]; 3],
        [[1., 0., 0.], [1., 0., 0.], [0., 0., 1.]],
        [[1., 0., 0.], [0., 1., 0.], [0., 0., 1e-12]],
        [[f64::NAN; 3]; 3],
    ] {
        assert!(Basis::build(&ctx, &[], 3, t).is_err());
    }
}

#[test]
fn empty_space_preserves_coordinates_including_signed_zero() {
    let ctx = Ctx::new();
    let basis = Basis::build(&ctx, &[], 3, ID).unwrap();
    let input = [-0., 3., -8.];
    let mut output = [99.; 3];
    basis.project_into(&ctx, &input, &mut output).unwrap();
    assert_eq!(input.map(f64::to_bits), output.map(f64::to_bits));
}

#[test]
fn failed_application_never_modifies_the_caller_buffer() {
    let ctx = Ctx::new();
    let mut basis = Basis::build(&ctx, &[vec![1, 1, 0, -2]], 3, ID).unwrap();
    let mut output = [99.; 3];
    for input in [vec![0.; 2], vec![0., f64::NAN, 0.], vec![f64::MAX; 3]] {
        assert!(basis.project_into(&ctx, &input, &mut output).is_err());
        assert_eq!(output.map(f64::to_bits), [99_f64.to_bits(); 3]);
    }
    assert!(
        basis
            .project_into(&ctx, &[0.; 3], &mut output[..2])
            .is_err()
    );
    basis.equations[0][3] = 100.; // Independent equation check, not self-reported basis residual.
    assert!(basis.project_into(&ctx, &[0.; 3], &mut output).is_err());
    assert_eq!(output.map(f64::to_bits), [99_f64.to_bits(); 3]);
}

#[test]
fn dimension_and_tracked_memory_boundaries_are_exact() {
    let exact = Limits {
        max_coordinates: 6,
        max_rank: 3,
    };
    assert!(plan(6, 3, exact).is_ok());
    for limits in [
        Limits {
            max_coordinates: 5,
            ..exact
        },
        Limits {
            max_rank: 2,
            ..exact
        },
        Limits {
            max_coordinates: 0,
            ..exact
        },
        Limits {
            max_rank: 0,
            ..exact
        },
    ] {
        assert!(plan(6, 3, limits).is_err());
    }
    assert!(plan(6, 7, LIMITS).is_err());
    assert!(storage_units(usize::MAX, 1).is_err());
    let units = storage_units(600, 300).unwrap();
    assert_eq!(units, 2 * 300 * 604 + 8 * 600 + 8 * 300 + 128);
    let bytes = units as u64 * 8 + 4096;
    assert!(bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD);
    let ctx = Ctx::new().with_memory_limit(bytes);
    let held = admit(&ctx, units, 8).unwrap();
    assert_eq!(ctx.memory().used(), bytes);
    drop(held);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(admit(&short, units, 8).unwrap_err().code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
    assert!(std::mem::size_of::<Vec<f64>>() <= 3 * 8);
    assert!(std::mem::size_of::<Projector<'_, '_, '_, '_, '_>>() <= 4096);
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
fn source_bound_native_projection_and_all_construction_cancellation_points() {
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
    let constraints = constraints::run(&owner, &form, ROWS).unwrap();
    let projector = run(&owner, &constraints, ID, LIMITS).unwrap();
    assert_eq!(projector.rank(), 3);
    assert_eq!(projector.source_from_working(), ID);
    assert!(std::ptr::eq(
        projector.constraints(),
        std::ptr::from_ref(&constraints)
    ));
    let mut output = [99.; 6];
    projector
        .project_into(&owner, &[0., 1., 2., 0., 3., 4.], &mut output)
        .unwrap();
    close(&output, &[-0.25, 2., 3., 0.25, 2., 3.]);
    // Same original observations through a different supplied primitive frame.
    let reduced_candidates = search(&owner, &source, true);
    let reduced_form = canonical::run(
        &owner,
        &source,
        &reduced_candidates,
        group(&reduced_candidates, 1, true),
        FORMS,
    )
    .unwrap();
    let reduced_rows = constraints::run(&owner, &reduced_form, ROWS).unwrap();
    assert_eq!(constraints.rows(), reduced_rows.rows());
    let reduced_projector = run(&owner, &reduced_rows, ID, LIMITS).unwrap();
    let mut reduced_output = [99.; 6];
    reduced_projector
        .project_into(&owner, &[0., 1., 2., 0., 3., 4.], &mut reduced_output)
        .unwrap();
    assert_eq!(output.map(f64::to_bits), reduced_output.map(f64::to_bits));
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        run(&cancelled, &constraints, ID, LIMITS)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    for final_event in [false, true] {
        let base = Ctx::new();
        let ctx = base.clone().with_progress(Arc::new(Cancel {
            ctx: base,
            stage: "site_projector",
            final_event,
        }));
        assert_eq!(
            run(&ctx, &constraints, ID, LIMITS).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn application_entry_and_final_cancellation_are_transactional() {
    let owner = Ctx::new();
    let basis = Basis::build(&owner, &[vec![1, 0, 0, -2]], 3, ID).unwrap();
    for at_entry in [true, false] {
        let base = Ctx::new();
        if at_entry {
            base.cancel_token().cancel();
        }
        let ctx = base.clone().with_progress(Arc::new(Cancel {
            ctx: base,
            stage: "site_projection",
            final_event: true,
        }));
        let mut output = [99.; 3];
        assert_eq!(
            basis
                .project_into(&ctx, &[0.; 3], &mut output)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(output.map(f64::to_bits), [99_f64.to_bits(); 3]);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn threads_preserve_every_basis_and_projection_bit() {
    let snapshots: Vec<_> = [1, 2, 8]
        .into_iter()
        .map(|threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let ctx = Ctx::new();
                    let basis =
                        Basis::build(&ctx, &[vec![1, 0, -1, 1], vec![0, 1, 1, -4]], 3, ID).unwrap();
                    let mut output = [0.; 3];
                    basis
                        .project_into(&ctx, &[2., 1., 6.], &mut output)
                        .unwrap();
                    (
                        basis
                            .orthogonal
                            .into_iter()
                            .flatten()
                            .map(f64::to_bits)
                            .collect::<Vec<_>>(),
                        output.map(f64::to_bits),
                    )
                })
        })
        .collect();
    assert_eq!(snapshots[0], snapshots[1]);
    assert_eq!(snapshots[0], snapshots[2]);
}
