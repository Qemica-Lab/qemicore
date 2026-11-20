use super::{MAX_ROTATION_COEFFICIENT, exhausted};
use crate::lattice::invalid;
use qemicore_common::Result;

pub(in crate::symmetry) fn validate_rotation(r: [[i32; 3]; 3]) -> Result<()> {
    if r.iter()
        .flatten()
        .any(|v| v.unsigned_abs() > MAX_ROTATION_COEFFICIENT)
    {
        return Err(invalid(
            "symmetry.lifted",
            "rotation coefficient exceeds 1024",
        ));
    }
    let r = r.map(|row| row.map(i64::from));
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    if det.abs() != 1 {
        return Err(invalid("symmetry.lifted", "rotation must be unimodular"));
    }
    Ok(())
}

pub(super) fn multiply(a: [[i32; 3]; 3], b: [[i32; 3]; 3]) -> Result<[[i32; 3]; 3]> {
    let mut out = [[0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            let mut sum = 0_i64;
            for (k, &coefficient) in a[i].iter().enumerate() {
                let term = i64::from(coefficient) * i64::from(b[k][j]);
                sum = sum
                    .checked_add(term)
                    .ok_or_else(|| exhausted("rotation product overflow"))?;
            }
            *value = i32::try_from(sum).map_err(|_| exhausted("rotation product exceeds i32"))?;
        }
    }
    Ok(out)
}

/// Checked `left + rotation*right - subtract`, also used by Hall validation.
pub(crate) fn carry(
    rotation: [[i32; 3]; 3],
    left: [i64; 3],
    right: [i64; 3],
    subtract: [i64; 3],
) -> Result<[i64; 3]> {
    let mut out = left;
    for (axis, value) in out.iter_mut().enumerate() {
        for (&r, &n) in rotation[axis].iter().zip(&right) {
            *value = i64::from(r)
                .checked_mul(n)
                .and_then(|v| value.checked_add(v))
                .ok_or_else(|| exhausted("integer image product overflow"))?;
        }
        *value = value
            .checked_sub(subtract[axis])
            .ok_or_else(|| exhausted("integer image subtraction overflow"))?;
    }
    Ok(out)
}

/// Exact bounded conversion after rounding; never uses a saturating float cast.
pub(crate) fn image_shift(difference: f64, bound: i32) -> Result<i32> {
    let rounded = difference.round() + 0.0;
    if bound < 0 || !rounded.is_finite() || rounded.abs() > f64::from(bound) {
        return Err(invalid("symmetry.lifted", "image lift is out of range"));
    }
    let (mut low, mut high) = (-i64::from(bound), i64::from(bound));
    while low <= high {
        let middle = low + (high - low) / 2;
        let integer = i32::try_from(middle).map_err(|_| exhausted("image conversion overflow"))?;
        match f64::from(integer).total_cmp(&rounded) {
            std::cmp::Ordering::Equal => return Ok(integer),
            std::cmp::Ordering::Less => low = middle + 1,
            std::cmp::Ordering::Greater => high = middle - 1,
        }
    }
    Err(invalid(
        "symmetry.lifted",
        "image lift is not representable",
    ))
}
