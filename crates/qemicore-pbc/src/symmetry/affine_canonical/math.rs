//! Checked exact coordinate algebra; input row frames are positive Hermite bases.
use super::{exhausted, failure};
use qemicore_common::Result;

pub(super) type Matrix = [[i128; 3]; 3];
pub(super) const ID: Matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

pub(super) fn add(a: i128, b: i128) -> Result<i128> {
    a.checked_add(b)
        .ok_or_else(|| exhausted("integer addition overflow"))
}
pub(super) fn sub(a: i128, b: i128) -> Result<i128> {
    a.checked_sub(b)
        .ok_or_else(|| exhausted("integer subtraction overflow"))
}
pub(super) fn mul(a: i128, b: i128) -> Result<i128> {
    a.checked_mul(b)
        .ok_or_else(|| exhausted("integer multiplication overflow"))
}
pub(super) fn divide(a: i128, b: i128) -> Result<i128> {
    if b == 0 {
        return Err(failure("zero integer divisor"));
    }
    let remainder = a
        .checked_rem(b)
        .ok_or_else(|| exhausted("integer division overflow"))?;
    if remainder != 0 {
        return Err(failure("nonexact integer division"));
    }
    a.checked_div(b)
        .ok_or_else(|| exhausted("integer division overflow"))
}
pub(super) fn narrow(a: i128) -> Result<i64> {
    i64::try_from(a).map_err(|_| exhausted("integer coordinate exceeds i64"))
}
pub(super) fn transpose(a: Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}
pub(super) fn cofactor(a: Matrix) -> Result<Matrix> {
    let mut out = [[0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = sub(
                mul(a[(i + 1) % 3][(j + 1) % 3], a[(i + 2) % 3][(j + 2) % 3])?,
                mul(a[(i + 1) % 3][(j + 2) % 3], a[(i + 2) % 3][(j + 1) % 3])?,
            )?;
        }
    }
    Ok(out)
}
pub(super) fn determinant(a: Matrix) -> Result<i128> {
    let cof = cofactor(a)?;
    let mut out = 0;
    for (value, minor) in a[0].into_iter().zip(cof[0]) {
        out = add(out, mul(value, minor)?)?;
    }
    Ok(out)
}
pub(super) fn product(a: Matrix, b: Matrix) -> Result<Matrix> {
    let mut out = [[0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            for (k, &left) in a[i].iter().enumerate() {
                *value = add(*value, mul(left, b[k][j])?)?;
            }
        }
    }
    Ok(out)
}
pub(super) fn vector(a: Matrix, b: [i64; 3]) -> Result<[i128; 3]> {
    let mut out = [0; 3];
    for (i, value) in out.iter_mut().enumerate() {
        for (left, right) in a[i].into_iter().zip(b) {
            *value = add(*value, mul(left, i128::from(right))?)?;
        }
    }
    Ok(out)
}
pub(super) fn quotient(a: Matrix, divisor: i128) -> Result<Matrix> {
    let mut out = a;
    for value in out.iter_mut().flatten() {
        *value = divide(*value, divisor)?;
    }
    Ok(out)
}
pub(super) fn narrow_matrix(a: Matrix) -> Result<[[i64; 3]; 3]> {
    let mut out = [[0; 3]; 3];
    for (row, values) in out.iter_mut().zip(a) {
        for (value, input) in row.iter_mut().zip(values) {
            *value = narrow(input)?;
        }
    }
    Ok(out)
}
pub(super) fn inverse_identities(
    a: Matrix,
    inverse_numerator: Matrix,
    denominator: i128,
) -> Result<()> {
    let expected = ID.map(|r| r.map(|v| if v == 0 { 0 } else { denominator }));
    if product(a, inverse_numerator)? != expected || product(inverse_numerator, a)? != expected {
        return Err(failure("inverse-coordinate identity failed"));
    }
    Ok(())
}

/// For H/index row vectors and det(H)=index^2, coordinates are cofactor(H)/index.
pub(super) fn frame(h: [[i64; 3]; 3], index: u32) -> Result<[[i64; 3]; 3]> {
    if index == 0 {
        return Err(failure("zero translation index"));
    }
    for (i, row) in h.iter().enumerate() {
        if row[i] <= 0 {
            return Err(failure("nonpositive Hermite diagonal"));
        }
        for (j, &value) in row.iter().enumerate() {
            if (i > j && value != 0) || (i < j && (value < 0 || value >= h[j][j])) {
                return Err(failure("noncanonical row Hermite basis"));
            }
        }
    }
    let h = h.map(|r| r.map(i128::from));
    let index = i128::from(index);
    if determinant(h)? != mul(index, index)? {
        return Err(failure("translation lattice index mismatch"));
    }
    let coordinates = quotient(cofactor(h)?, index)?;
    inverse_identities(h, transpose(coordinates), index)?;
    narrow_matrix(coordinates)
}
