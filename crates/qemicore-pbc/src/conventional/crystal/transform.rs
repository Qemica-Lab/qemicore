//! Rational coordinate mapping and exactly divisible affine rotation conjugation.
use super::super::{Matrix, integer};
use crate::lattice::invalid;
use qemicore_common::Result;

pub(super) struct Transform {
    rows: Matrix,
    cofactor: [[i128; 3]; 3],
    determinant: i128,
}

impl Transform {
    pub(super) fn new(rows: Matrix) -> Result<Self> {
        if rows
            .iter()
            .flatten()
            .any(|v| v.unsigned_abs() > integer::LIMIT.unsigned_abs())
        {
            return Err(invalid(
                "conventional.transform",
                "integer entry exceeds 2^26",
            ));
        }
        let determinant = integer::determinant(rows);
        if !(1..=4).contains(&determinant.abs()) {
            return Err(invalid(
                "conventional.transform",
                "expected absolute determinant one through four",
            ));
        }
        let cofactor = [
            integer::cross(rows[1], rows[2]),
            integer::cross(rows[2], rows[0]),
            integer::cross(rows[0], rows[1]),
        ];
        if cofactor
            .iter()
            .flatten()
            .any(|x| x.abs() > 9_007_199_254_740_992)
        {
            return Err(invalid(
                "conventional.transform",
                "cofactor exceeds exact f64 range",
            ));
        }
        Ok(Self {
            rows,
            cofactor,
            determinant,
        })
    }

    pub(super) fn fractional(&self, f: [f64; 3]) -> Result<[f64; 3]> {
        check_fractional(f)?;
        let out = if self.rows == integer::ID {
            f
        } else {
            self.cofactor.map(|r| {
                ((r[0] as f64 * f[0] + r[1] as f64 * f[1]) + r[2] as f64 * f[2])
                    / self.determinant as f64
            })
        };
        check_fractional(out)?;
        Ok(out)
    }

    pub(super) fn rotation(&self, rotation: [[i32; 3]; 3]) -> Result<[[i32; 3]; 3]> {
        let mut result = [[0; 3]; 3];
        for (i, row) in result.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                let mut numerator = 0_i128;
                for (k, r) in rotation.iter().enumerate() {
                    for (l, &x) in r.iter().enumerate() {
                        numerator +=
                            self.cofactor[i][k] * i128::from(x) * i128::from(self.rows[j][l]);
                    }
                }
                if numerator % self.determinant != 0 {
                    return Err(invalid(
                        "conventional.rotation",
                        "basis does not preserve integral group rotations",
                    ));
                }
                *value = i32::try_from(numerator / self.determinant).map_err(|_| {
                    invalid("conventional.rotation", "conjugated rotation overflow")
                })?;
            }
        }
        Ok(result)
    }
}

pub(super) fn check_fractional(f: [f64; 3]) -> Result<()> {
    if f.iter()
        .any(|x| !x.is_finite() || x.abs() >= 4_503_599_627_370_496.)
    {
        return Err(invalid(
            "conventional.fractional",
            "finite fractional magnitudes must be below 2^52",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_conjugation_matches_an_independent_commuting_diagram() {
        let rotations = [
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
            [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        ];
        for m in [
            integer::ID,
            [[1, 2, 1], [0, 1, 1], [0, 0, -1]],
            [[0, 1, 1], [1, 0, 1], [1, 1, 0]],
        ] {
            let t = Transform::new(m).unwrap();
            for r in rotations {
                let new = t.rotation(r).unwrap();
                // M^T W_new = W_old M^T, entirely integer and independent
                // of production cofactors/division. All these rotations preserve
                // the selected sublattice; an unexpected refusal must fail.
                for (i, rrow) in r.iter().enumerate() {
                    for (j, mrow) in m.iter().enumerate() {
                        let left = m
                            .iter()
                            .zip(new)
                            .map(|(row, n)| row[i] * i64::from(n[j]))
                            .sum::<i64>();
                        let right = rrow
                            .iter()
                            .zip(mrow)
                            .map(|(&a, &b)| i64::from(a) * b)
                            .sum::<i64>();
                        assert_eq!(left, right);
                    }
                }
            }
            let f = [-0.125, 2.25, 0.375];
            let mapped = t.fractional(f).unwrap();
            for (i, old) in f.into_iter().enumerate() {
                let back = (0..3).map(|j| m[j][i] as f64 * mapped[j]).sum::<f64>();
                assert!((back - old).abs() < 1e-12);
            }
        }
        let anisotropic = Transform::new([[2, 0, 0], [0, 1, 0], [0, 0, 1]]).unwrap();
        assert!(anisotropic.rotation(rotations[1]).is_err());
        assert!(Transform::new([[0; 3]; 3]).is_err());
        assert!(Transform::new([[5, 0, 0], [0, 1, 0], [0, 0, 1]]).is_err());
        assert!(anisotropic.fractional([f64::NAN, 0., 0.]).is_err());
        assert!(
            anisotropic
                .fractional([4_503_599_627_370_496., 0., 0.])
                .is_err()
        );
    }
}
