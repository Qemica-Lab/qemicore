//! Source-owned peak for the Gaussian value/gradient sampler.
use qemicore_basis::{BasisSet, view::GaussianBasis};
use qemicore_common::{QError, Result, ctx::Ctx};

/// Conservative simultaneous output and scratch bytes for [`super::evaluate`].
/// Includes all potentially concurrent point tasks, component lists and pure
/// transforms/normalization. Caller inputs and output retained after evaluation
/// are additional. Does not reserve storage or bound arbitrary basis providers,
/// Hessians/third derivatives, worker stacks or process RSS.
///
/// # Errors
/// Refuses malformed native bases, checked size overflow and cancellation.
pub fn workspace_bytes(ctx: &Ctx, basis: &BasisSet, points: usize, gradients: bool) -> Result<u64> {
    let view = GaussianBasis::new(ctx, basis)?;
    let mut scratch = 0_u64;
    for shell in view.shells() {
        ctx.check_cancelled()?;
        let cart = number(shell.cart_size())?;
        // One shell is active at a time in each point task. Price two full
        // Cartesian matrices (transform and normalization overlap), all growing
        // component/pure-index lists, and fixed kernel bookkeeping. The fixed
        // on-stack Cartesian value/gradient arrays are covered as logical data,
        // not a bound on each worker's complete stack allocation.
        scratch = scratch.max(16 * cart * cart + 128 * cart + 1024);
    }
    let bytes = layout(
        number(view.dimension())?,
        number(points)?,
        scratch,
        gradients,
    )?;
    ctx.check_cancelled()?;
    Ok(bytes)
}

/// Bytes of the table [`super::evaluate`] returns: one `f64` per function and
/// point, and three more of each when gradients are sampled.
///
/// This is the part of [`workspace_bytes`] that outlives the evaluation. An
/// owner retaining the table prices its lifetime with this figure, and the
/// sampler's scratch with the difference between the two.
///
/// # Errors
/// Refuses checked size overflow.
pub fn table_bytes(functions: usize, points: usize, gradients: bool) -> Result<u64> {
    retained(number(functions)?, number(points)?, gradients).ok_or_else(overflow)
}

fn retained(n: u64, points: u64, gradients: bool) -> Option<u64> {
    points
        .checked_mul(n)
        .and_then(|v| v.checked_mul(if gradients { 32 } else { 8 }))
        .filter(|&v| isize::try_from(v).is_ok())
}

fn layout(n: u64, points: u64, scratch: u64, gradients: bool) -> Result<u64> {
    let tasks = points.div_ceil(number(qemicore_tensor::basis::POINT_CHUNK)?);
    retained(n, points, gradients)
        .and_then(|v| v.checked_add(tasks.checked_mul(scratch.checked_add(256)?)?))
        .and_then(|v| v.checked_add(4096))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)
}

/// Bytes of the table [`super::hessians`] returns: six `f64` per function and
/// point, the packed second derivatives.
///
/// [`super::hessians`] admits exactly this before it allocates, so a planner
/// pricing the gradient of a gradient-corrected functional asks here.
///
/// # Errors
/// Refuses checked size overflow.
pub fn hessian_table_bytes(functions: usize, points: usize) -> Result<u64> {
    hessian_retained(number(functions)?, number(points)?).ok_or_else(overflow)
}

pub(super) fn hessian_retained(n: u64, points: u64) -> Option<u64> {
    points
        .checked_mul(n)
        .and_then(|v| v.checked_mul(6))
        .and_then(|v| v.checked_mul(std::mem::size_of::<f64>() as u64))
        .filter(|&v| isize::try_from(v).is_ok())
}

// Source-owned output plus all potentially concurrent Hessian tasks. The
// six-component fixed Cartesian array is larger than the value/gradient array;
// components and pure transforms also allocate per task, not once per grid.
pub(crate) fn hessian_workspace_bytes(ctx: &Ctx, basis: &BasisSet, points: usize) -> Result<u64> {
    let view = GaussianBasis::new(ctx, basis)?;
    let mut scratch = 0_u64;
    for shell in view.shells() {
        ctx.check_cancelled()?;
        let cart = number(shell.cart_size())?;
        scratch = scratch.max(16 * cart * cart + 128 * cart + 2048);
    }
    let tasks = number(points.div_ceil(super::POINT_CHUNK))?;
    let bytes = hessian_retained(number(view.dimension())?, number(points)?)
        .and_then(|v| v.checked_add(tasks.checked_mul(scratch.checked_add(256)?)?))
        .and_then(|v| v.checked_add(4096))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)?;
    ctx.check_cancelled()?;
    Ok(bytes)
}
fn number(n: usize) -> Result<u64> {
    u64::try_from(n).map_err(|_| overflow())
}
fn overflow() -> QError {
    QError::InvalidInput {
        field: "basis.sampling_workspace".into(),
        message: "Gaussian sampling workspace size overflow".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_basis::Shell;
    use qemicore_mol::{Point, io::xyz};

    #[test]
    fn hessian_quote_prices_every_parallel_task_and_refuses_overflow() {
        let ctx = Ctx::new();
        let basis = BasisSet {
            name: "pure-d Hessian quota".into(),
            shells: vec![Shell::new_pure(2, vec![0.6], &[1.], Point::bohr(0., 0., 0.), 0).unwrap()],
        };
        let scratch = 16 * 6 * 6 + 128 * 6 + 2048 + 256;
        for points in [
            0,
            1,
            super::super::POINT_CHUNK,
            super::super::POINT_CHUNK + 1,
            317_520,
        ] {
            let tasks = number(points.div_ceil(super::super::POINT_CHUNK)).unwrap();
            let quote = hessian_workspace_bytes(&ctx, &basis, points).unwrap();
            assert_eq!(
                quote,
                48 * 5 * number(points).unwrap() + tasks * scratch + 4096
            );
            if points == 317_520 {
                assert!(quote - 48 * 5 * number(points).unwrap() > 1 << 20);
            }
        }
        assert!(hessian_workspace_bytes(&ctx, &basis, usize::MAX).is_err());
        ctx.cancel_token().cancel();
        assert_eq!(
            hessian_workspace_bytes(&ctx, &basis, 1).unwrap_err().code(),
            "CANCELLED"
        );
    }

    #[test]
    fn source_task_bound_and_pure_scratch_are_included() {
        let mol = xyz::parse("1\ncarbon\nC 0 0 0\n", 0, 1).unwrap();
        let basis = BasisSet::build("cc-pVDZ", &mol).unwrap();
        let n = number(basis.n_functions()).unwrap();
        let scratch = 16 * 6 * 6 + 128 * 6 + 1024;
        let chunk = qemicore_tensor::basis::POINT_CHUNK;
        for points in [0, 1, chunk, chunk + 1, 8192] {
            let p = number(points).unwrap();
            let expected =
                8 * p * n + number(points.div_ceil(chunk)).unwrap() * (scratch + 256) + 4096;
            assert_eq!(
                workspace_bytes(&Ctx::new(), &basis, points, false).unwrap(),
                expected
            );
            assert_eq!(
                workspace_bytes(&Ctx::new(), &basis, points, true).unwrap() - expected,
                24 * p * n
            );
        }
    }

    #[test]
    fn value_and_gradient_quotes_preserve_native_tables_and_thread_bits() {
        let basis = BasisSet {
            name: "synthetic".into(),
            shells: vec![
                Shell::new(1, vec![0.8], &[1.], Point::bohr(0., 0., 0.), 0).unwrap(),
                Shell::new_pure(2, vec![0.6], &[1.], Point::bohr(0., 0., 0.), 0).unwrap(),
            ],
        };
        let points = vec![Point::bohr(0.2, -0.1, 0.3); 513];
        for gradients in [false, true] {
            let expected = super::super::evaluate(&Ctx::new(), &basis, &points, gradients).unwrap();
            let quote = workspace_bytes(&Ctx::new(), &basis, points.len(), gradients).unwrap();
            for threads in [1, 2, 8] {
                let ctx = Ctx::new().with_memory_limit(quote);
                let actual = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| super::super::evaluate(&ctx, &basis, &points, gradients))
                    .unwrap();
                assert_eq!(
                    actual
                        .values
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    expected
                        .values
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    actual
                        .gradients
                        .as_ref()
                        .map(|g| g.iter().map(|v| v.to_bits()).collect::<Vec<_>>()),
                    expected
                        .gradients
                        .as_ref()
                        .map(|g| g.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
                );
            }
        }
    }

    #[test]
    fn invalid_cancelled_and_overflowing_sampling_quotes_are_typed() {
        let ctx = Ctx::new();
        let mut basis = BasisSet {
            name: "synthetic".into(),
            shells: vec![Shell::new(0, vec![1.], &[1.], Point::bohr(0., 0., 0.), 0).unwrap()],
        };
        assert!(workspace_bytes(&ctx, &basis, usize::MAX, true).is_err());
        assert!(layout(u64::MAX, 2, 1, false).is_err());
        assert!(layout(1, 2, u64::MAX, false).is_err());
        basis.shells[0].l = 7;
        assert_eq!(
            workspace_bytes(&ctx, &basis, 1, false).unwrap_err().code(),
            "INVALID_INPUT"
        );
        ctx.cancel_token().cancel();
        assert_eq!(
            workspace_bytes(&ctx, &basis, 1, false).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}
