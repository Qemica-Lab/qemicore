use super::unresolved;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg, reduce};

pub(super) type Mat3 = [[f64; 3]; 3];
pub(super) type Block = [[f64; 4]; 4];
pub(super) const IDENTITY: Mat3 = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

pub(super) fn transpose(a: Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

pub(super) fn vector(a: Mat3, x: [f64; 3]) -> [f64; 3] {
    a.map(|row| reduce::dot(&row, &x))
}

pub(super) fn product(a: Mat3, b: Mat3) -> Mat3 {
    let columns = transpose(b);
    a.map(|row| columns.map(|column| reduce::dot(&row, &column)))
}

pub(super) fn congruence(a: Mat3, b: Mat3) -> Mat3 {
    symmetric(product(product(a, b), transpose(a)))
}

pub(super) fn symmetric(a: Mat3) -> Mat3 {
    std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * a[i][j] + 0.5 * a[j][i]))
}

pub(super) fn scale(a: Mat3, factor: f64) -> Mat3 {
    a.map(|r| r.map(|v| v * factor))
}

pub(super) fn spectrum<const N: usize>(
    ctx: &Ctx,
    a: [[f64; N]; N],
) -> Result<(Vec<f64>, Matrix<f64>)> {
    if a.iter().flatten().any(|v| !v.is_finite()) {
        return Err(unresolved("nonfinite matrix"));
    }
    let mut matrix = Matrix::square(N);
    for (i, row) in a.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            matrix.set(i, j, 0.5 * value + 0.5 * a[j][i]);
        }
    }
    linalg::eigh(ctx, &matrix)
}

pub(super) fn reconstruct<const N: usize>(values: &[f64], vectors: &Matrix<f64>) -> [[f64; N]; N] {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            reduce::sum(&std::array::from_fn::<_, N, _>(|k| {
                vectors.get(i, k) * values[k] * vectors.get(j, k)
            }))
        })
    })
}

pub(super) fn positive_power(ctx: &Ctx, a: Mat3, power: f64) -> Result<Mat3> {
    let (values, vectors) = spectrum(ctx, a)?;
    if values.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Err(unresolved("positive metric unresolved"));
    }
    let powers: Vec<_> = values.iter().map(|v| v.powf(power)).collect();
    if powers.iter().any(|v| !v.is_finite()) {
        return Err(unresolved("metric power overflow"));
    }
    Ok(reconstruct(&powers, &vectors))
}

pub(super) fn psd(ctx: &Ctx, block: Block) -> Result<Block> {
    let (values, vectors) = spectrum(ctx, block)?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(unresolved("nonfinite cone spectrum"));
    }
    let clipped: Vec<_> = values.into_iter().map(|v| v.max(0.)).collect();
    Ok(reconstruct(&clipped, &vectors))
}

pub(super) fn sum(terms: impl IntoIterator<Item = Result<f64>>) -> Result<f64> {
    let value = reduce::try_sum_in_order(0., terms)?;
    if !value.is_finite() {
        return Err(unresolved("nonfinite reduction"));
    }
    Ok(value)
}

pub(super) fn combine(ctx: &Ctx, a: &[Block], b: &[Block], sign: f64) -> Result<Vec<Block>> {
    a.iter()
        .zip(b)
        .map(|(a, b)| {
            ctx.check_cancelled()?;
            let block: Block =
                std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + sign * b[i][j]));
            if block.iter().flatten().any(|v| !v.is_finite()) {
                return Err(unresolved("projection correction overflow"));
            }
            Ok(block)
        })
        .collect()
}
