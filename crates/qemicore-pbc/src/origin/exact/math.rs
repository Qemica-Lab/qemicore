//! Checked fixed-size integer algebra; no conversion of rational data to floats.
use super::{Origin, System, unresolved};
use qemicore_common::Result;

fn overflow() -> qemicore_common::QError {
    unresolved("integer arithmetic overflow; comparison unresolved")
}

pub(super) fn add(a: i128, b: i128) -> Result<i128> {
    a.checked_add(b).ok_or_else(overflow)
}
pub(super) fn sub(a: i128, b: i128) -> Result<i128> {
    a.checked_sub(b).ok_or_else(overflow)
}
pub(super) fn mul(a: i128, b: i128) -> Result<i128> {
    a.checked_mul(b).ok_or_else(overflow)
}
pub(super) fn gcd(mut a: i128, mut b: i128) -> i128 {
    // Callers pass only nonnegative residues and positive denominators.
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}
pub(super) fn lcm(a: i128, b: i128) -> Result<i128> {
    mul(a / gcd(a, b), b)
}
pub(super) fn reduced(numerators: [i128; 3], denominator: i128) -> Origin {
    let divisor = numerators.into_iter().fold(denominator, gcd);
    Origin {
        numerators: numerators.map(|n| n / divisor),
        denominator: denominator / divisor,
    }
}

fn determinant(a: [[i128; 3]; 3]) -> Result<i128> {
    let mut out = 0;
    for j in 0..3 {
        let k = (j + 1) % 3;
        let l = (j + 2) % 3;
        out = add(
            out,
            mul(
                a[0][j],
                sub(mul(a[1][k], a[2][l])?, mul(a[1][l], a[2][k])?)?,
            )?,
        )?;
    }
    Ok(out)
}

/// Return wrapped origin numerators and positive pivot determinant. The common
/// denominator is L*det, so matching can scale translations by det directly.
pub(super) fn solve(system: &System, rhs: [i128; 3], common: i128) -> Result<([i128; 3], i128)> {
    let rank = system.rank();
    let rows = system.constraints.map(|c| c.row.map(i128::from));
    let mut columns = [0, 1, 2];
    if rank == 1 {
        columns[0] = rows[0]
            .iter()
            .position(|&x| x != 0)
            .ok_or_else(|| unresolved("inconsistent rank-one pivot"))?;
    } else if rank == 2 {
        let mut found = false;
        for [i, j] in [[0, 1], [0, 2], [1, 2]] {
            if sub(mul(rows[0][i], rows[1][j])?, mul(rows[0][j], rows[1][i])?)? != 0 {
                columns = [i, j, 0];
                found = true;
                break;
            }
        }
        if !found {
            return Err(unresolved("inconsistent rank-two pivot"));
        }
    }
    let mut matrix = [[0; 3]; 3];
    for (i, row) in matrix.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = if i < rank && j < rank {
                rows[i][columns[j]]
            } else {
                i128::from(i == j)
            };
        }
    }
    let det = determinant(matrix)?;
    if det == 0 {
        return Err(unresolved("singular exact pivot system"));
    }
    let positive = if det < 0 { sub(0, det)? } else { det };
    let denominator = mul(common, positive)?;
    let mut out = [0; 3];
    for (j, &column) in columns.iter().enumerate().take(rank) {
        let mut replaced = matrix;
        for i in 0..rank {
            replaced[i][j] = rhs[i];
        }
        let numerator = determinant(replaced)?;
        let numerator = if det < 0 {
            sub(0, numerator)?
        } else {
            numerator
        };
        out[column] = numerator.rem_euclid(denominator);
    }
    Ok((out, positive))
}
