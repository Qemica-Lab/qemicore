//! Spin matrices and Clebsch–Gordan coefficients.
//!
//! Spin labels are `0 = α`, `1 = β`. Every angular-momentum quantum number
//! is passed doubled (`2j`, `2m`), so half-integer spins are exact integers.

use qemicore_tensor::complex::Complex;

/// A one-electron spin operator, `[σ][τ] = ⟨σ|O|τ⟩`.
pub(crate) type SpinMatrix = [[Complex; 2]; 2];

const ZERO: Complex = Complex::ZERO;

fn re(x: f64) -> Complex {
    Complex::real(x)
}

/// `s_x, s_y, s_z` = `σ/2`.
pub(crate) fn components() -> [SpinMatrix; 3] {
    [
        [[ZERO, re(0.5)], [re(0.5), ZERO]],
        [
            [ZERO, Complex::new(0.0, -0.5)],
            [Complex::new(0.0, 0.5), ZERO],
        ],
        [[re(0.5), ZERO], [ZERO, re(-0.5)]],
    ]
}

/// The identity on spin: a spin-free operator.
pub(crate) fn identity() -> SpinMatrix {
    [[re(1.0), ZERO], [ZERO, re(1.0)]]
}

fn factorial(n: i64) -> f64 {
    (1..=n).fold(1.0, |acc, k| acc * k as f64)
}

/// `⟨j1 m1; j2 m2 | J M⟩` (Condon–Shortley), every argument doubled, by
/// Racah's closed formula. Zero outside the triangle or when `m1 + m2 ≠ M`.
pub fn clebsch_gordan(j1: i64, m1: i64, j2: i64, m2: i64, j: i64, m: i64) -> f64 {
    if m1 + m2 != m
        || m1.abs() > j1
        || m2.abs() > j2
        || m.abs() > j
        || j > j1 + j2
        || j < (j1 - j2).abs()
        || (j1 + j2 + j) % 2 != 0
        || (j1 + m1) % 2 != 0
        || (j2 + m2) % 2 != 0
        || (j + m) % 2 != 0
    {
        return 0.0;
    }
    // Undoubled, exactly: every combination below is an even number halved.
    let h = |x: i64| x / 2;
    let prefactor = ((j + 1) as f64
        * factorial(h(j + j1 - j2))
        * factorial(h(j - j1 + j2))
        * factorial(h(j1 + j2 - j))
        / factorial(h(j1 + j2 + j) + 1))
    .sqrt()
        * (factorial(h(j + m))
            * factorial(h(j - m))
            * factorial(h(j1 - m1))
            * factorial(h(j1 + m1))
            * factorial(h(j2 - m2))
            * factorial(h(j2 + m2)))
        .sqrt();
    let mut sum = 0.0;
    for k in 0..=h(j1 + j2 - j) {
        let terms = [
            h(j1 + j2 - j) - k,
            h(j1 - m1) - k,
            h(j2 + m2) - k,
            h(j - j2 + m1) + k,
            h(j - j1 - m2) + k,
        ];
        if terms.iter().any(|&t| t < 0) {
            continue;
        }
        let denominator = factorial(k) * terms.iter().map(|&t| factorial(t)).product::<f64>();
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        sum += sign / denominator;
    }
    prefactor * sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coefficients_are_orthonormal_and_couple_to_zero_in_closed_form() {
        for (j1, j2) in [
            (1_i64, 1_i64),
            (2, 2),
            (2, 1),
            (1, 2),
            (3, 2),
            (4, 2),
            (2, 4),
        ] {
            let mut couplings = Vec::new();
            let mut j = (j1 - j2).abs();
            while j <= j1 + j2 {
                for m in (-j..=j).step_by(2) {
                    couplings.push((j, m));
                }
                j += 2;
            }
            for &(ja, ma) in &couplings {
                for &(jb, mb) in &couplings {
                    let mut dot = 0.0;
                    for m1 in (-j1..=j1).step_by(2) {
                        for m2 in (-j2..=j2).step_by(2) {
                            dot += clebsch_gordan(j1, m1, j2, m2, ja, ma)
                                * clebsch_gordan(j1, m1, j2, m2, jb, mb);
                        }
                    }
                    let expected = if (ja, ma) == (jb, mb) { 1.0 } else { 0.0 };
                    assert!(
                        (dot - expected).abs() < 1e-12,
                        "{j1} {j2} {ja} {ma} {jb} {mb}"
                    );
                }
            }
        }
        // ⟨j m; j −m|0 0⟩ = (−1)^(j−m)/√(2j+1), and the stretched state is one.
        for j in [1, 2, 3, 4] {
            for m in (-j..=j).step_by(2) {
                let sign = if ((j - m) / 2) % 2 == 0 { 1.0 } else { -1.0 };
                let expected = sign / ((j + 1) as f64).sqrt();
                assert!((clebsch_gordan(j, m, j, -m, 0, 0) - expected).abs() < 1e-14);
            }
            assert!((clebsch_gordan(j, j, 2, 2, j + 2, j + 2) - 1.0).abs() < 1e-14);
        }
    }
}
