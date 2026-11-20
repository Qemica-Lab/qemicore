//! Exact bounded integer arithmetic for conventional-basis selection.

use super::{Matrix, Vector, invalid};
use qemicore_common::Result;

pub(super) const LIMIT: i64 = 67_108_864;
pub(super) const ID: Matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

pub(super) fn checked(value: i128) -> Result<i64> {
    if value.abs() > i128::from(LIMIT) {
        return Err(invalid(
            "conventional.integer",
            "integer entry exceeds 2^26",
        ));
    }
    i64::try_from(value).map_err(|_| invalid("conventional.integer", "integer overflow"))
}

pub(super) fn cross(a: Vector, b: Vector) -> [i128; 3] {
    std::array::from_fn(|i| {
        i128::from(a[(i + 1) % 3]) * i128::from(b[(i + 2) % 3])
            - i128::from(a[(i + 2) % 3]) * i128::from(b[(i + 1) % 3])
    })
}

pub(super) fn determinant(m: Matrix) -> i128 {
    m[0].iter()
        .zip(cross(m[1], m[2]))
        .map(|(&a, b)| i128::from(a) * b)
        .sum()
}

pub(super) fn apply(m: Matrix, v: Vector) -> Result<Vector> {
    let mut out = [0; 3];
    for (value, row) in out.iter_mut().zip(m) {
        *value = checked(
            row.iter()
                .zip(v)
                .map(|(&a, b)| i128::from(a) * i128::from(b))
                .sum(),
        )?;
    }
    Ok(out)
}

pub(super) fn primitive(v: [i128; 3]) -> Result<Vector> {
    let gcd = v.iter().fold(0, |g, &x| gcd(g, x.abs()));
    if gcd == 0 {
        return Err(invalid("conventional.axis", "zero integer direction"));
    }
    let sign = if v.iter().find(|&&x| x != 0).is_some_and(|&x| x < 0) {
        -1
    } else {
        1
    };
    let mut out = [0; 3];
    for (value, x) in out.iter_mut().zip(v) {
        *value = checked(sign * (x / gcd))?;
    }
    Ok(out)
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Saturated integer kernel of a primitive covector, not merely two null vectors.
pub(super) fn plane(normal: Vector) -> Result<[Vector; 2]> {
    let [a, b, c] = normal.map(i128::from);
    if a == 0 && b == 0 {
        return Ok([[1, 0, 0], [0, 1, 0]]);
    }
    let (mut r, mut next) = (a.abs(), b.abs());
    let (mut x, mut nx, mut y, mut ny) = (1, 0, 0, 1);
    while next != 0 {
        let q = r / next;
        (r, next) = (next, r - q * next);
        (x, nx) = (nx, x - q * nx);
        (y, ny) = (ny, y - q * ny);
    }
    x *= a.signum();
    y *= b.signum();
    Ok([
        [checked(b / r)?, checked(-a / r)?, 0],
        [checked(-c * x)?, checked(-c * y)?, checked(r)?],
    ])
}

pub(super) fn subtract(a: Vector, b: Vector, q: i64) -> Result<Vector> {
    let mut out = [0; 3];
    for ((value, a), b) in out.iter_mut().zip(a).zip(b) {
        *value = checked(i128::from(a) - i128::from(q) * i128::from(b))?;
    }
    Ok(out)
}

/// Return all old-lattice translations modulo the new integer row basis.
pub(super) fn cosets(m: Matrix) -> Result<(u32, [[i64; 3]; 4])> {
    let det = determinant(m);
    let index =
        u32::try_from(det.abs()).map_err(|_| invalid("conventional.index", "index overflow"))?;
    if !(1..=4).contains(&index) {
        return Err(invalid(
            "conventional.index",
            "expected conventional index 1..=4",
        ));
    }
    let d = i128::from(index);
    let cofactors = [cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])];
    let generators: Matrix = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            i64::try_from((det.signum() * cofactors[j][i]).rem_euclid(d))
                .expect("residue below four")
        })
    });
    let mut out = [[0; 3]; 4];
    let mut count = 1;
    let mut cursor = 0;
    while cursor < count {
        for generator in generators {
            let next = std::array::from_fn(|i| {
                (out[cursor][i] + generator[i]).rem_euclid(i64::from(index))
            });
            if !out[..count].contains(&next) {
                if count >= index as usize {
                    return Err(invalid(
                        "conventional.index",
                        "inconsistent translation quotient",
                    ));
                }
                out[count] = next;
                count += 1;
            }
        }
        cursor += 1;
    }
    if count != index as usize {
        return Err(invalid(
            "conventional.index",
            "incomplete translation quotient",
        ));
    }
    out[..count].sort_unstable();
    Ok((index, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_plane_is_saturated_for_signed_and_zero_components() {
        for a in -4..=4 {
            for b in -4..=4 {
                for c in -4..=4 {
                    if [a, b, c] == [0; 3] {
                        continue;
                    }
                    let n = primitive([a, b, c]).unwrap();
                    let [u, v] = plane(n).unwrap();
                    assert_eq!(primitive(cross(u, v)).unwrap(), n);
                    for e in [u, v] {
                        assert_eq!(e.iter().zip(n).map(|(&x, y)| x * y).sum::<i64>(), 0);
                    }
                    // No extra common factor in the cross product: a full kernel basis.
                    assert!(
                        cross(u, v) == n.map(i128::from)
                            || cross(u, v) == n.map(|x| -i128::from(x))
                    );
                }
            }
        }
    }

    #[test]
    fn cosets_preserve_signed_orientation_and_refuse_invalid_index() {
        for sign in [-1, 1] {
            let (d, sites) = cosets([[sign, 1, 0], [-sign, 1, 0], [0, 0, 1]]).unwrap();
            assert_eq!(d, 2);
            assert_eq!(&sites[..2], &[[0, 0, 0], [1, 1, 0]]);
        }
        assert!(cosets([[1, 0, 0], [0, 1, 0], [0, 0, 0]]).is_err());
        assert!(cosets([[5, 0, 0], [0, 1, 0], [0, 0, 1]]).is_err());
        assert!(checked(i128::from(LIMIT) + 1).is_err());
        assert!(checked(-i128::from(LIMIT) - 1).is_err());
    }
}
