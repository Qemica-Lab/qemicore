use super::super::{
    math::{Mat3, reconstruct, spectrum, sum},
    unresolved,
};
use qemicore_common::{Result, ctx::Ctx};

pub(super) const POSITIVE_FLOOR: f64 = 1e-12;
const MAX_INTEGER: i128 = 1_i128 << 53;

pub(super) fn integer(value: i128) -> Result<f64> {
    if !(-MAX_INTEGER..=MAX_INTEGER).contains(&value) {
        return Err(unresolved("source-fit exact integer conversion domain"));
    }
    Ok(value as f64)
}

pub(super) fn checked_product(a: [[i128; 3]; 3], b: [[i128; 3]; 3]) -> Result<[[i128; 3]; 3]> {
    let mut out = [[0_i128; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            for (k, b_row) in b.iter().enumerate() {
                *value = a[i][k]
                    .checked_mul(b_row[j])
                    .and_then(|v| value.checked_add(v))
                    .ok_or_else(|| unresolved("source-fit rotation numerator overflow"))?;
            }
        }
    }
    Ok(out)
}

pub(super) fn rational(a: [[i128; 3]; 3], denominator: u32) -> Result<Mat3> {
    if denominator == 0 {
        return Err(unresolved("source-fit zero denominator"));
    }
    let mut out = [[0.; 3]; 3];
    for (row, exact) in out.iter_mut().zip(a) {
        for (value, coefficient) in row.iter_mut().zip(exact) {
            *value = integer(coefficient)? / f64::from(denominator);
        }
    }
    Ok(out)
}

pub(super) fn finite<const N: usize>(a: [[f64; N]; N]) -> Result<[[f64; N]; N]> {
    if a.iter().flatten().any(|v| !v.is_finite()) {
        return Err(unresolved("source-fit nonfinite matrix"));
    }
    Ok(a)
}

fn normalized<const N: usize>(a: [[f64; N]; N]) -> Result<([[f64; N]; N], f64)> {
    finite(a)?;
    let scale = a.iter().flatten().fold(0_f64, |m, v| m.max(v.abs()));
    Ok((
        if scale > 0. {
            a.map(|r| r.map(|v| v / scale))
        } else {
            a
        },
        scale,
    ))
}

pub(super) fn positive_power(ctx: &Ctx, a: Mat3, power: f64) -> Result<Mat3> {
    let (scaled, scale) = normalized(a)?;
    if scale == 0. {
        return Err(unresolved("source-fit zero positive matrix"));
    }
    let (values, vectors) = spectrum(ctx, scaled)?;
    if values
        .iter()
        .any(|v| !v.is_finite() || *v <= POSITIVE_FLOOR)
    {
        return Err(unresolved("source-fit positive matrix conditioning"));
    }
    let factor = scale.powf(power);
    let powers: Vec<_> = values.into_iter().map(|v| v.powf(power) * factor).collect();
    if powers.iter().any(|v| !v.is_finite()) {
        return Err(unresolved("source-fit matrix power overflow"));
    }
    finite(reconstruct(&powers, &vectors))
}

pub(super) fn is_positive(ctx: &Ctx, a: Mat3) -> Result<bool> {
    let (scaled, scale) = normalized(a)?;
    if scale == 0. {
        return Ok(false);
    }
    let (values, _) = spectrum(ctx, scaled)?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(unresolved("source-fit nonfinite positive spectrum"));
    }
    Ok(values.iter().all(|v| *v > 0.))
}

pub(super) fn eigenvalues(ctx: &Ctx, a: Mat3) -> Result<Vec<f64>> {
    let (scaled, scale) = normalized(a)?;
    if scale == 0. {
        return Ok(vec![0.; 3]);
    }
    let (values, _) = spectrum(ctx, scaled)?;
    let actual: Vec<_> = values.into_iter().map(|v| v * scale).collect();
    if actual.iter().any(|v| !v.is_finite()) {
        return Err(unresolved("source-fit eigenvalue rescaling overflow"));
    }
    Ok(actual)
}

pub(super) fn psd(ctx: &Ctx, a: [[f64; 4]; 4]) -> Result<[[f64; 4]; 4]> {
    let (scaled, scale) = normalized(a)?;
    if scale == 0. {
        return Ok(a);
    }
    let (values, vectors) = spectrum(ctx, scaled)?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(unresolved("source-fit nonfinite cone spectrum"));
    }
    let clipped: Vec<_> = values.into_iter().map(|v| v.max(0.) * scale).collect();
    finite(reconstruct(&clipped, &vectors))
}

pub(super) fn average(ctx: &Ctx, matrices: &[Mat3]) -> Result<Mat3> {
    let denominator = f64::from(
        u32::try_from(matrices.len())
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| unresolved("source-fit matrix count"))?,
    );
    let mut out = [[0.; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = sum(matrices.iter().map(|a| {
                ctx.check_cancelled()?;
                Ok(a[i][j] / denominator)
            }))?;
        }
    }
    finite(out)
}
