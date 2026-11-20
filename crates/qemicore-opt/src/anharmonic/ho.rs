//! Harmonic-oscillator matrix elements in the number basis.
//!
//! Dimensionless coordinate and momentum, `q = (a + a†)/√2` and
//! `p = (a − a†)/(i√2)`, so `½(p² + q²) = a†a + ½`.
//!
//! # Truncation is applied once, at the end
//!
//! The `d × d` matrix of `qⁿ` returned here is the block `P qⁿ P` of the
//! *exact* operator, not the `n`-th power of the truncated matrix `(P q P)ⁿ`.
//! The two differ in the last `n − 1` rows and columns, because `q` connects
//! the highest retained level to one that was dropped. `P qⁿ P` is the matrix
//! of the true operator in the truncated basis, which is what makes a
//! configuration-interaction calculation in that basis variational; powers of
//! the truncated matrix are the matrix of a different operator.
//!
//! It is computed by multiplying the tridiagonal `q` in a basis padded by `n`
//! levels and cropping. Each multiplication reaches one level further, so the
//! padded product is exact on the retained block — no quadrature, no
//! recurrence to truncate, and the closed forms (`⟨n|q²|n⟩ = n + ½`,
//! `⟨n|q⁴|n⟩ = ¾(2n² + 2n + 1)`, …) are what the tests compare against.

use qemicore_tensor::dense::Matrix;

/// The `levels × levels` block of `q^power` in the number basis.
///
/// `power = 0` is the identity. Element `(m, n)` is `⟨m|q^power|n⟩`.
#[must_use]
pub fn position_power(levels: usize, power: usize) -> Matrix<f64> {
    let padded = levels + power;
    let mut q = Matrix::zeros(padded, padded);
    for n in 0..padded.saturating_sub(1) {
        let element = ((n + 1) as f64 / 2.0).sqrt();
        q.set(n, n + 1, element);
        q.set(n + 1, n, element);
    }
    let mut product = Matrix::identity(padded);
    for _ in 0..power {
        product = multiply(&product, &q);
    }
    crop(&product, levels)
}

/// The `levels × levels` block of `p²` in the number basis.
///
/// `⟨n|p²|n⟩ = n + ½` and `⟨n|p²|n+2⟩ = −½√((n+1)(n+2))`: the same diagonal as
/// `q²` and the opposite off-diagonal, which is why `½(p² + q²)` is diagonal.
///
/// It is formed as `(2a†a + 1) − q²` from [`position_power`]'s `q²` rather
/// than from the closed form, so that the off-diagonal elements of
/// `p² + q²` cancel **exactly** instead of to round-off. A harmonic term that
/// is diagonal only to `10⁻¹³` would otherwise show up downstream as spurious
/// hopping strings in the encoded operator's term count.
#[must_use]
pub fn momentum_squared(levels: usize) -> Matrix<f64> {
    let q2 = position_power(levels, 2);
    let mut p2 = Matrix::zeros(levels, levels);
    for j in 0..levels {
        for i in 0..levels {
            let number = if i == j { 2.0 * i as f64 + 1.0 } else { 0.0 };
            p2.set(i, j, number - q2.get(i, j));
        }
    }
    p2
}

/// Plain triple loop: these matrices are at most a few dozen on a side, and a
/// fixed summation order is what keeps every downstream number reproducible.
pub(crate) fn multiply(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
    let (rows, inner, cols) = (a.rows(), a.cols(), b.cols());
    let mut out = Matrix::zeros(rows, cols);
    for j in 0..cols {
        for i in 0..rows {
            let mut sum = 0.0;
            for k in 0..inner {
                sum += a.get(i, k) * b.get(k, j);
            }
            out.set(i, j, sum);
        }
    }
    out
}

/// `cᵀ a c`, symmetrized so the result is bitwise symmetric.
pub(crate) fn congruence(a: &Matrix<f64>, c: &Matrix<f64>) -> Matrix<f64> {
    let mut out = multiply(&c.transpose(), &multiply(a, c));
    symmetrize(&mut out);
    out
}

/// Replace each off-diagonal pair by its mean.
///
/// A product of symmetric matrices that commute is symmetric in exact
/// arithmetic and off by an ulp in floating point, because the two elements
/// are summed in different orders. Every eigensolver call in this family
/// needs exact symmetry — the solver refuses `1e-9` of asymmetry in absolute
/// terms, and these matrices are in cm⁻¹.
pub(crate) fn symmetrize(a: &mut Matrix<f64>) {
    for i in 0..a.rows() {
        for j in (i + 1)..a.cols() {
            let mean = 0.5 * (a.get(i, j) + a.get(j, i));
            a.set(i, j, mean);
            a.set(j, i, mean);
        }
    }
}

fn crop(a: &Matrix<f64>, levels: usize) -> Matrix<f64> {
    let mut out = Matrix::zeros(levels, levels);
    for j in 0..levels {
        for i in 0..levels {
            out.set(i, j, a.get(i, j));
        }
    }
    symmetrize(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12 * (1.0 + b.abs()), "{a} vs {b}");
    }

    /// The textbook closed forms, written from the ladder-operator algebra
    /// rather than from this module.
    #[test]
    fn powers_of_q_match_the_closed_forms_on_the_whole_retained_block() {
        let d = 9;
        let (q1, q2, q3, q4) = (
            position_power(d, 1),
            position_power(d, 2),
            position_power(d, 3),
            position_power(d, 4),
        );
        for n in 0..d {
            let x = n as f64;
            close(q2.get(n, n), x + 0.5);
            close(q4.get(n, n), 0.75 * (2.0 * x * x + 2.0 * x + 1.0));
            close(q1.get(n, n), 0.0);
            close(q3.get(n, n), 0.0);
            if n + 1 < d {
                close(q1.get(n, n + 1), (0.5 * (x + 1.0)).sqrt());
                close(q3.get(n, n + 1), 3.0 * (0.5 * (x + 1.0)).powf(1.5));
            }
            if n + 2 < d {
                close(q2.get(n, n + 2), 0.5 * ((x + 1.0) * (x + 2.0)).sqrt());
                close(q4.get(n, n + 2), (x + 1.5) * ((x + 1.0) * (x + 2.0)).sqrt());
            }
            if n + 3 < d {
                close(
                    q3.get(n, n + 3),
                    ((x + 1.0) * (x + 2.0) * (x + 3.0) / 8.0).sqrt(),
                );
            }
            if n + 4 < d {
                close(
                    q4.get(n, n + 4),
                    0.25 * ((x + 1.0) * (x + 2.0) * (x + 3.0) * (x + 4.0)).sqrt(),
                );
            }
        }
        assert!(q3.is_symmetric(0.0) && q4.is_symmetric(0.0));
    }

    /// The point of padding: the top corner of `P q² P` is `d − ½`, where the
    /// square of the truncated matrix gives `(d − 1)/2`.
    #[test]
    fn the_block_of_the_power_is_not_the_power_of_the_block() {
        let d = 4;
        let exact = position_power(d, 2);
        let q = position_power(d, 1);
        let squared = multiply(&q, &q);
        close(exact.get(d - 1, d - 1), d as f64 - 0.5);
        close(squared.get(d - 1, d - 1), (d as f64 - 1.0) / 2.0);
        close(exact.get(0, 0), squared.get(0, 0));
    }

    #[test]
    fn half_p_squared_plus_q_squared_is_the_number_operator_plus_a_half() {
        let d = 7;
        let (p2, q2) = (momentum_squared(d), position_power(d, 2));
        for i in 0..d {
            for j in 0..d {
                let h = 0.5 * (p2.get(i, j) + q2.get(i, j));
                close(h, if i == j { i as f64 + 0.5 } else { 0.0 });
                if i != j {
                    assert_eq!(h.to_bits(), 0.0_f64.to_bits(), "exactly diagonal");
                }
            }
            // The closed forms of p² itself.
            close(p2.get(i, i), i as f64 + 0.5);
            if i + 2 < d {
                close(p2.get(i, i + 2), -0.5 * (((i + 1) * (i + 2)) as f64).sqrt());
            }
        }
        assert_eq!(position_power(3, 0), Matrix::identity(3));
    }
}
