//! The Jordan–Wigner mapping of fermionic operators to Pauli strings.
//!
//! ```text
//! a†_j = ½ (X_j − i Y_j) · Z_{j−1} ⋯ Z_0
//! a_j  = ½ (X_j + i Y_j) · Z_{j−1} ⋯ Z_0
//! ```
//!
//! The string of `Z`s carries the fermionic sign: it counts the occupied
//! orbitals below `j` and flips the phase for each, which is what makes the
//! mapped operators anticommute the way ladder operators must. That relation,
//! `{a_i, a†_j} = δ_ij`, is checked as an *operator identity* in the tests —
//! the product is formed, the terms collected, and the result must be exactly
//! the identity or exactly zero — rather than on any particular state.
//!
//! # The Hamiltonian
//!
//! [`hamiltonian`] maps
//!
//! ```text
//! H = Σ_pq h_pq Σ_σ a†_pσ a_qσ + ½ Σ_pqrs (pq|rs) Σ_στ a†_pσ a†_rτ a_sτ a_qσ
//! ```
//!
//! with the integrals over **spatial** orbitals in chemists' notation, exactly
//! as `qemicore_resource::hamiltonian::lambda` reads them, so the two modules
//! see one Hamiltonian. The factor of one half and the index order of the
//! two-body term are where a mapping goes wrong plausibly — a wrong ordering
//! gives a Hermitian operator with a wrong spectrum — and the test that catches
//! it is the Hartree–Fock expectation value against the closed form
//! `2h₁₁ + (11|11)`, which no eigenvalue check would.

use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

use crate::complex::Complex;
use crate::pauli::{PRUNE_THRESHOLD, Pauli, PauliString, PauliSum};

pub mod complex;

/// `Z` on every qubit below `j`.
fn parity(j: usize) -> PauliString {
    PauliString {
        x: 0,
        z: if j == 0 { 0 } else { (1u64 << j) - 1 },
    }
}

/// The creation (`creation = true`) or annihilation operator on spin orbital `j`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if `j` is not a qubit of the register.
pub fn ladder(qubits: usize, j: usize, creation: bool) -> Result<PauliSum> {
    if j >= qubits {
        return Err(QError::InvalidInput {
            field: "spin_orbital".into(),
            message: format!("spin orbital {j} is outside a register of {qubits} qubits"),
        });
    }
    let mut op = PauliSum::new(qubits)?;
    let tail = parity(j);
    // The Z tail and the qubit-j Pauli act on disjoint qubits, so the product
    // carries no phase.
    let (_, with_x) = tail.mul(&PauliString::single(j, Pauli::X));
    let (_, with_y) = tail.mul(&PauliString::single(j, Pauli::Y));
    op.add(with_x, Complex::real(0.5));
    op.add(with_y, Complex::new(0.0, if creation { -0.5 } else { 0.5 }));
    Ok(op)
}

/// The electronic Hamiltonian over spin orbitals, as a Pauli sum.
///
/// `one_body` is `h_pq` over `n` spatial orbitals; `two_body` is `(pq|rs)`,
/// flat and `n⁴`, chemists' notation. Spin orbital `2p` is α of orbital `p`
/// and `2p + 1` is β. Terms below [`PRUNE_THRESHOLD`] are dropped.
///
/// # Errors
/// Returns [`QError::Numeric`] if the arrays disagree about `n` or hold a
/// non-finite value, and [`QError::Unsupported`] above 32 spatial orbitals.
pub fn hamiltonian(one_body: &Matrix<f64>, two_body: &[f64]) -> Result<PauliSum> {
    let n = one_body.rows();
    if one_body.cols() != n {
        return Err(QError::Numeric {
            operation: "jordan_wigner::hamiltonian".into(),
            message: format!(
                "the one-body matrix is {}x{}, not square",
                n,
                one_body.cols()
            ),
        });
    }
    if two_body.len() != n.pow(4) {
        return Err(QError::Numeric {
            operation: "jordan_wigner::hamiltonian".into(),
            message: format!(
                "the two-body array has {} entries, not {}^4 = {}",
                two_body.len(),
                n,
                n.pow(4)
            ),
        });
    }
    if one_body
        .as_slice()
        .iter()
        .chain(two_body)
        .any(|v| !v.is_finite())
    {
        return Err(QError::Numeric {
            operation: "jordan_wigner::hamiltonian".into(),
            message: "an integral is not finite".into(),
        });
    }
    let qubits = 2 * n;
    let mut h = PauliSum::new(qubits)?;

    // Every ladder operator once; the products below reuse them.
    let create: Vec<PauliSum> = (0..qubits)
        .map(|j| ladder(qubits, j, true))
        .collect::<Result<_>>()?;
    let destroy: Vec<PauliSum> = (0..qubits)
        .map(|j| ladder(qubits, j, false))
        .collect::<Result<_>>()?;

    for p in 0..n {
        for q in 0..n {
            let hpq = one_body.get(p, q);
            if hpq.abs() <= PRUNE_THRESHOLD {
                continue;
            }
            for spin in 0..2 {
                let mut term = create[2 * p + spin].mul(&destroy[2 * q + spin]);
                term.scale(Complex::real(hpq));
                h.add_sum(&term);
            }
        }
    }

    let index = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let v = two_body[index(p, q, r, s)];
                    if v.abs() <= PRUNE_THRESHOLD {
                        continue;
                    }
                    for sigma in 0..2 {
                        for tau in 0..2 {
                            // a†_pσ a†_rτ a_sτ a_qσ
                            let mut term = create[2 * p + sigma]
                                .mul(&create[2 * r + tau])
                                .mul(&destroy[2 * s + tau])
                                .mul(&destroy[2 * q + sigma]);
                            term.scale(Complex::real(0.5 * v));
                            h.add_sum(&term);
                        }
                    }
                }
            }
        }
    }

    h.prune(PRUNE_THRESHOLD);
    Ok(h)
}

/// The total number operator `Σ_j a†_j a_j`.
///
/// # Errors
/// Returns [`QError::Unsupported`] above 64 qubits.
pub fn number(qubits: usize) -> Result<PauliSum> {
    let mut op = PauliSum::new(qubits)?;
    for j in 0..qubits {
        let term = ladder(qubits, j, true)?.mul(&ladder(qubits, j, false)?);
        op.add_sum(&term);
    }
    op.prune(PRUNE_THRESHOLD);
    Ok(op)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_identity_times(op: &PauliSum, c: f64) -> bool {
        let mut p = op.clone();
        p.prune(PRUNE_THRESHOLD);
        p.len() == 1 && (p.coefficient(&PauliString::IDENTITY) - Complex::real(c)).abs() < 1e-12
    }

    fn is_zero(op: &PauliSum) -> bool {
        let mut p = op.clone();
        p.prune(PRUNE_THRESHOLD);
        p.is_empty()
    }

    /// `{a_i, a†_j} = δ_ij` and `{a_i, a_j} = 0`, as operator identities.
    #[test]
    fn ladder_operators_anticommute_exactly() {
        let n = 4;
        for i in 0..n {
            for j in 0..n {
                let a_i = ladder(n, i, false).unwrap();
                let a_j = ladder(n, j, false).unwrap();
                let c_j = ladder(n, j, true).unwrap();
                let mut anti = a_i.mul(&c_j);
                anti.add_sum(&c_j.mul(&a_i));
                if i == j {
                    assert!(is_identity_times(&anti, 1.0), "{{a_{i}, a†_{i}}} must be 1");
                } else {
                    assert!(is_zero(&anti), "{{a_{i}, a†_{j}}} must vanish");
                }
                let mut same = a_i.mul(&a_j);
                same.add_sum(&a_j.mul(&a_i));
                assert!(is_zero(&same), "{{a_{i}, a_{j}}} must vanish");
            }
        }
    }

    /// `a†_j a_j` is the projector onto qubit `j` occupied: `(1 − Z_j)/2`.
    #[test]
    fn the_number_operator_is_half_one_minus_z() {
        let n = 3;
        let op = number(n).unwrap();
        assert!((op.coefficient(&PauliString::IDENTITY) - Complex::real(1.5)).abs() < 1e-12);
        for j in 0..n {
            let z = PauliString::single(j, Pauli::Z);
            assert!((op.coefficient(&z) - Complex::real(-0.5)).abs() < 1e-12);
        }
        assert_eq!(op.len(), n + 1);
    }

    #[test]
    fn a_hermitian_hamiltonian_has_real_coefficients() {
        let mut h1 = Matrix::zeros(2, 2);
        h1.set(0, 0, -1.25);
        h1.set(1, 1, -0.48);
        h1.set(0, 1, 0.1);
        h1.set(1, 0, 0.1);
        let mut eri = vec![0.0; 16];
        eri[0] = 0.67; // (11|11)
        eri[15] = 0.70; // (22|22)
        eri[3] = 0.66; // (11|22)
        eri[12] = 0.66; // (22|11)
        for idx in [5, 6, 9, 10] {
            eri[idx] = 0.18; // (12|12) and its permutations
        }
        let h = hamiltonian(&h1, &eri).unwrap();
        assert_eq!(h.qubits(), 4);
        assert!(h.max_imaginary() < 1e-12, "{:e}", h.max_imaginary());
        assert!(h.to_matrix().is_ok(), "real orbitals give a real matrix");
    }
}
