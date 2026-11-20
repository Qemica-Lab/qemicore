//! Compatibility path for the shared native complex scalar and statevector
//! contractions. Moving the scalar down to the tensor layer changes neither
//! Pauli phases nor the arithmetic order of these existing contractions.

// Compatibility re-export: every existing Pauli/statevector caller retains
// the same type and arithmetic, now shared with lower representation layers.
pub use qemicore_tensor::complex::Complex;

/// `Σ conj(a)·b`.
#[must_use]
pub fn inner(a: &[Complex], b: &[Complex]) -> Complex {
    a.iter()
        .zip(b)
        .fold(Complex::ZERO, |acc, (x, y)| acc + x.conj() * *y)
}

/// Euclidean norm of a vector.
#[must_use]
pub fn norm(v: &[Complex]) -> f64 {
    v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

/// `‖a − b‖`.
#[must_use]
pub fn distance(a: &[Complex], b: &[Complex]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x - *y).norm_sqr())
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powers_of_i_cycle() {
        assert_eq!(Complex::i_pow(0), Complex::ONE);
        assert_eq!(Complex::i_pow(1), Complex::I);
        assert_eq!(Complex::i_pow(2), -Complex::ONE);
        assert_eq!(Complex::i_pow(3), -Complex::I);
        assert_eq!(Complex::i_pow(4), Complex::ONE);
        assert_eq!(Complex::I * Complex::I, -Complex::ONE);
    }

    #[test]
    fn inner_product_conjugates_the_left() {
        let a = [Complex::I];
        let b = [Complex::ONE];
        assert_eq!(inner(&a, &b), -Complex::I);
        assert!((norm(&[Complex::new(3.0, 4.0)]) - 5.0).abs() < 1e-15);
    }
}
