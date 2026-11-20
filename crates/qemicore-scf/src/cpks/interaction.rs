//! Freeze direct screening at the reference, not the Krylov-vector amplitude.
use crate::driver::density_from_coefficients;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::{Repulsion, repulsion::Linearized};
use qemicore_tensor::dense::Matrix;

pub(super) fn linearized<'a>(
    ctx: &Ctx,
    eri: &'a Repulsion,
    coefficients: [&Matrix<f64>; 2],
    occupied: [usize; 2],
    restricted: bool,
) -> Result<Linearized<'a>> {
    let n = coefficients[0].rows();
    if restricted {
        let total = density_from_coefficients(coefficients[0], occupied[0], n, 2.0);
        eri.linearized(ctx, &[&total])
    } else {
        let alpha = density_from_coefficients(coefficients[0], occupied[0], n, 1.0);
        let beta = density_from_coefficients(coefficients[1], occupied[1], n, 1.0);
        eri.linearized(ctx, &[&alpha, &beta])
    }
}
