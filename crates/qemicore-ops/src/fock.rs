//! Exact work in the full Fock space, for systems small enough to hold it.
//!
//! Three things, each honest only because the dimension is `2^n` with `n`
//! small: the exact ground state (which for the electronic Hamiltonian is
//! **full configuration interaction**), exact time evolution by
//! diagonalisation, and product-formula (Trotter) evolution applied
//! term by term. The last two are what turn a Trotter error *bound* into a
//! Trotter error *measurement* — `qemicore_resource::dynamics` states the
//! bound; the test there runs both evolutions and checks the bound bounds.
//!
//! None of this is a method a user selects. It is the oracle for the quantum
//! stack the way finite differences are the oracle for analytic gradients.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

use crate::complex::Complex;
use crate::pauli::{PRUNE_THRESHOLD, PauliString, PauliSum};

pub mod complex;

/// The order of a product formula.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    /// Lie–Trotter: one exponential per term per step.
    First,
    /// Strang splitting: half-steps forward then backward, `2Γ − 1`
    /// distinct exponentials per step once the middle pair merges.
    Second,
}

/// The closed-shell reference determinant as a state vector.
///
/// Occupies the first `electrons` spin orbitals, which with the interleaved
/// convention of this crate are the lowest `electrons / 2` spatial orbitals
/// with both spins.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for more electrons than qubits or an odd
/// count — an open-shell reference has a different occupation and is refused
/// rather than given the closed-shell one.
pub fn hartree_fock_state(qubits: usize, electrons: usize) -> Result<Vec<Complex>> {
    if electrons > qubits || !electrons.is_multiple_of(2) {
        return Err(QError::InvalidInput {
            field: "electrons".into(),
            message: format!(
                "{electrons} electrons in {qubits} spin orbitals is not a closed-shell \
                 occupation this state describes"
            ),
        });
    }
    let dim = crate::pauli::dimension(qubits)?;
    let mut state = vec![Complex::ZERO; dim];
    let occupied = if electrons == 0 {
        0
    } else {
        (1usize << electrons) - 1
    };
    state[occupied] = Complex::ONE;
    Ok(state)
}

/// `⟨ψ|H|ψ⟩`, which for a Hermitian `H` is real.
///
/// # Errors
/// Propagates a length mismatch from [`PauliSum::apply`].
pub fn expectation(h: &PauliSum, state: &[Complex]) -> Result<f64> {
    let hs = h.apply(state)?;
    Ok(crate::complex::inner(state, &hs).re)
}

/// The lowest eigenvalue and its eigenvector, by dense diagonalisation.
///
/// For the electronic Hamiltonian this is the FCI ground state in the given
/// orbital basis, up to the nuclear repulsion the Hamiltonian omits.
///
/// # Errors
/// Propagates [`PauliSum::to_matrix`]'s size and reality refusals, and the
/// eigensolver's.
pub fn ground_state(ctx: &Ctx, h: &PauliSum) -> Result<(f64, Vec<f64>)> {
    let m = h.to_matrix()?;
    let (values, vectors) = eigh(ctx, &m)?;
    let dim = m.rows();
    let vector = (0..dim).map(|r| vectors.get(r, 0)).collect();
    Ok((values[0], vector))
}

/// The lowest eigenvalue and eigenvector within one particle-number and
/// spin sector: `electrons` occupied spin orbitals, of which `alpha_excess`
/// more α than β.
///
/// [`ground_state`] minimises over the whole Fock space, and for a cation
/// that is the wrong answer: the electronic Hamiltonian omits the nuclear
/// repulsion, so adding electrons to HeH⁺ lowers its electronic energy, and
/// the global minimum sits in a sector with more electrons than the molecule
/// has. Full CI for a molecule is the minimum in *its* sector — `N` electrons
/// and, for a closed shell, `S_z = 0` — which is what this computes, by
/// restricting the dense matrix to the basis states of that sector before
/// diagonalising. Spin orbital `2p` is α and `2p + 1` is β, as
/// [`crate::jordan_wigner`] lays them out.
///
/// The vector comes back in the full space, zero outside the sector.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a sector the qubit count cannot hold,
/// and propagates [`PauliSum::to_matrix`]'s refusals and the eigensolver's. A
/// Hermitian operator that is not real is among those refusals;
/// [`complex::ground_state_in_sector`] serves it.
pub fn ground_state_in_sector(
    ctx: &Ctx,
    h: &PauliSum,
    electrons: usize,
    alpha_excess: usize,
) -> Result<(f64, Vec<f64>)> {
    let qubits = h.qubits();
    if electrons > qubits
        || alpha_excess > electrons
        || !(electrons - alpha_excess).is_multiple_of(2)
    {
        return Err(QError::InvalidInput {
            field: "sector".into(),
            message: format!(
                "{electrons} electrons with an α excess of {alpha_excess} is not a sector of \
                 {qubits} spin orbitals"
            ),
        });
    }
    let m = h.to_matrix()?;
    let dim = m.rows();
    let alpha_mask: usize = (0..qubits)
        .filter(|q| q % 2 == 0)
        .map(|q| 1usize << q)
        .sum();
    let members: Vec<usize> = (0..dim)
        .filter(|&index| {
            let occupied = index.count_ones() as usize;
            let alpha = (index & alpha_mask).count_ones() as usize;
            occupied == electrons && 2 * alpha == electrons + alpha_excess
        })
        .collect();
    if members.is_empty() {
        return Err(QError::InvalidInput {
            field: "sector".into(),
            message: format!("no basis state has {electrons} electrons in {qubits} spin orbitals"),
        });
    }
    let mut block = Matrix::zeros(members.len(), members.len());
    for (r, &i) in members.iter().enumerate() {
        for (c, &j) in members.iter().enumerate() {
            block.set(r, c, m.get(i, j));
        }
    }
    let (values, vectors) = eigh(ctx, &block)?;
    let mut vector = vec![0.0; dim];
    for (r, &i) in members.iter().enumerate() {
        vector[i] = vectors.get(r, 0);
    }
    Ok((values[0], vector))
}

/// `exp(−iHt)|ψ⟩` by diagonalisation.
///
/// # Errors
/// As [`ground_state`], plus a length mismatch.
pub fn evolve_exact(ctx: &Ctx, h: &PauliSum, state: &[Complex], t: f64) -> Result<Vec<Complex>> {
    let m = h.to_matrix()?;
    let dim = m.rows();
    if state.len() != dim {
        return Err(QError::InvalidInput {
            field: "state".into(),
            message: format!("{} amplitudes for a {dim}-dimensional space", state.len()),
        });
    }
    let (values, vectors) = eigh(ctx, &m)?;
    // c = Vᵀ ψ, then phases, then V c.
    let mut coefficients = vec![Complex::ZERO; dim];
    for (k, c) in coefficients.iter_mut().enumerate() {
        for (r, amplitude) in state.iter().enumerate() {
            *c += amplitude.scale(vectors.get(r, k));
        }
        let phase = Complex::new((-values[k] * t).cos(), (-values[k] * t).sin());
        *c = *c * phase;
    }
    let mut out = vec![Complex::ZERO; dim];
    for (r, amplitude) in out.iter_mut().enumerate() {
        for (k, c) in coefficients.iter().enumerate() {
            *amplitude += c.scale(vectors.get(r, k));
        }
    }
    Ok(out)
}

/// The Hamiltonian's terms in canonical order with real coefficients.
///
/// # Errors
/// Returns [`QError::Numeric`] if a coefficient has an imaginary part above
/// [`PRUNE_THRESHOLD`]: a product formula exponentiates `−i c P`, and a complex
/// `c` would not be a unitary.
pub fn real_terms(h: &PauliSum) -> Result<Vec<(PauliString, f64)>> {
    if h.max_imaginary() > PRUNE_THRESHOLD {
        return Err(QError::Numeric {
            operation: "fock::real_terms".into(),
            message: format!(
                "a coefficient has imaginary part {:.3e}; the operator is not Hermitian",
                h.max_imaginary()
            ),
        });
    }
    Ok(h.terms().map(|(s, c)| (*s, c.re)).collect())
}

/// `exp(−iθP)|ψ⟩ = cos θ |ψ⟩ − i sin θ P|ψ⟩`, since `P² = 1`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the target index came from a usize index and the x mask fits it"
)]
fn rotate(string: &PauliString, theta: f64, state: &mut [Complex]) {
    let (c, s) = (theta.cos(), theta.sin());
    let mut out = vec![Complex::ZERO; state.len()];
    for (bits, amplitude) in state.iter().enumerate() {
        let (phase, target) = string.apply_basis(bits as u64);
        out[target as usize] += phase * *amplitude;
    }
    for (a, pa) in state.iter_mut().zip(&out) {
        *a = a.scale(c) - (Complex::I * *pa).scale(s);
    }
}

/// Product-formula evolution: `steps` steps of `t / steps`, terms in the
/// canonical order [`PauliSum::terms`] iterates in.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for zero steps or a wrong-length state, and
/// [`real_terms`]'s refusal of a non-Hermitian operator.
pub fn evolve_trotter(
    h: &PauliSum,
    state: &[Complex],
    t: f64,
    steps: u64,
    order: Order,
) -> Result<Vec<Complex>> {
    if steps == 0 {
        return Err(QError::InvalidInput {
            field: "steps".into(),
            message: "a product formula needs at least one step".into(),
        });
    }
    let dim = crate::pauli::dimension(h.qubits())?;
    if state.len() != dim {
        return Err(QError::InvalidInput {
            field: "state".into(),
            message: format!("{} amplitudes for a {dim}-dimensional space", state.len()),
        });
    }
    let terms = real_terms(h)?;
    #[allow(clippy::cast_precision_loss, reason = "a step count is far below 2^53")]
    let dt = t / steps as f64;
    let mut psi = state.to_vec();
    for _ in 0..steps {
        match order {
            Order::First => {
                for (string, c) in &terms {
                    rotate(string, c * dt, &mut psi);
                }
            }
            Order::Second => {
                for (string, c) in &terms {
                    rotate(string, 0.5 * c * dt, &mut psi);
                }
                for (string, c) in terms.iter().rev() {
                    rotate(string, 0.5 * c * dt, &mut psi);
                }
            }
        }
    }
    Ok(psi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::complex::{distance, norm};
    use crate::jordan_wigner;
    use qemicore_tensor::dense::Matrix;

    /// H₂/STO-3G at R = 1.4 bohr, molecular-orbital integrals as tabulated by
    /// Szabo and Ostlund (Modern Quantum Chemistry, §3.5.2 and Appendix A).
    fn h2() -> (Matrix<f64>, Vec<f64>, f64) {
        let mut h1 = Matrix::zeros(2, 2);
        h1.set(0, 0, -1.2528);
        h1.set(1, 1, -0.4756);
        let mut eri = vec![0.0; 16];
        let idx = |p: usize, q: usize, r: usize, s: usize| ((p * 2 + q) * 2 + r) * 2 + s;
        eri[idx(0, 0, 0, 0)] = 0.6746;
        eri[idx(1, 1, 1, 1)] = 0.6975;
        eri[idx(0, 0, 1, 1)] = 0.6636;
        eri[idx(1, 1, 0, 0)] = 0.6636;
        for (p, q, r, s) in [(0, 1, 0, 1), (1, 0, 0, 1), (0, 1, 1, 0), (1, 0, 1, 0)] {
            eri[idx(p, q, r, s)] = 0.1813;
        }
        (h1, eri, 1.0 / 1.4)
    }

    /// The Hartree–Fock determinant's energy is `2h₁₁ + (11|11)` in closed
    /// form, which pins the two-body term's factor and index order.
    #[test]
    fn the_reference_energy_has_its_closed_form() {
        let (h1, eri, nuc) = h2();
        let h = jordan_wigner::hamiltonian(&h1, &eri).unwrap();
        let hf = hartree_fock_state(4, 2).unwrap();
        let e = expectation(&h, &hf).unwrap();
        let closed = 2.0 * -1.2528 + 0.6746;
        assert!((e - closed).abs() < 1e-12, "{e} vs {closed}");
        assert!(
            (e + nuc - -1.1167).abs() < 1e-3,
            "Szabo–Ostlund give −1.1167"
        );
        // Two electrons, exactly.
        let n = jordan_wigner::number(4).unwrap();
        assert!((expectation(&n, &hf).unwrap() - 2.0).abs() < 1e-12);
    }

    /// The two-electron, `S_z = 0` sector holds H₂'s ground state, so the
    /// sector minimum is the global one; the empty sector is the vacuum at
    /// zero; the vector lives in its sector.
    #[test]
    fn the_sector_ground_state_is_the_global_one_where_the_global_one_is_physical() {
        let (h1, eri, _) = h2();
        let h = jordan_wigner::hamiltonian(&h1, &eri).unwrap();
        let ctx = Ctx::new();
        let (global, _) = ground_state(&ctx, &h).unwrap();
        let (sector, vector) = ground_state_in_sector(&ctx, &h, 2, 0).unwrap();
        assert!((sector - global).abs() < 1e-12, "{sector} vs {global}");
        for (index, amplitude) in vector.iter().enumerate() {
            let alpha = (index & 0b0101).count_ones();
            let beta = (index & 0b1010).count_ones();
            if index.count_ones() != 2 || alpha != beta {
                assert_eq!(
                    amplitude.to_bits(),
                    0.0_f64.to_bits(),
                    "amplitude outside the sector at {index:#b}"
                );
            }
        }
        let (vacuum, _) = ground_state_in_sector(&ctx, &h, 0, 0).unwrap();
        assert!(vacuum.abs() < 1e-12, "the vacuum has energy {vacuum}");
        // A triplet sector exists in four spin orbitals; an odd one does not
        // pair with a zero excess.
        assert!(ground_state_in_sector(&ctx, &h, 2, 2).is_ok());
        assert!(ground_state_in_sector(&ctx, &h, 3, 0).is_err());
        assert!(ground_state_in_sector(&ctx, &h, 5, 1).is_err());
    }

    /// The exact ground state is FCI: −1.1373 Ha for H₂/STO-3G at 1.4 bohr.
    #[test]
    fn the_ground_state_is_full_ci() {
        let (h1, eri, nuc) = h2();
        let h = jordan_wigner::hamiltonian(&h1, &eri).unwrap();
        let (e0, vector) = ground_state(&Ctx::new(), &h).unwrap();
        let total = e0 + nuc;
        assert!((total - -1.1373).abs() < 1e-3, "FCI total {total}");
        let correlation = total - -1.1167;
        assert!(
            (correlation - -0.0206).abs() < 1e-3,
            "correlation {correlation}"
        );
        // The eigenvector lives in the two-electron sector: only |0011> and
        // |1100> — both electrons in orbital 1 or both in orbital 2 — carry
        // weight for a singlet ground state.
        let weight: f64 = vector.iter().map(|v| v * v).sum();
        assert!((weight - 1.0).abs() < 1e-12);
        assert!(vector[0b0011].abs() > 0.9, "the reference dominates");
        assert!(
            vector[0b1100].abs() > 0.05,
            "the double excitation mixes in"
        );
    }

    /// Product-formula evolution converges to the exact one as steps grow,
    /// and second order converges faster.
    #[test]
    fn trotter_converges_to_exact_evolution() {
        let (h1, eri, _) = h2();
        let h = jordan_wigner::hamiltonian(&h1, &eri).unwrap();
        let ctx = Ctx::new();
        // Start away from an eigenstate, or the evolution is a phase.
        let mut psi = hartree_fock_state(4, 2).unwrap();
        psi[0b1100] = Complex::real(0.6);
        psi[0b0011] = Complex::real(0.8);
        let t = 2.0;
        let exact = evolve_exact(&ctx, &h, &psi, t).unwrap();
        assert!((norm(&exact) - 1.0).abs() < 1e-12, "unitary");
        let e1 = |steps| {
            distance(
                &evolve_trotter(&h, &psi, t, steps, Order::First).unwrap(),
                &exact,
            )
        };
        let e2 = |steps| {
            distance(
                &evolve_trotter(&h, &psi, t, steps, Order::Second).unwrap(),
                &exact,
            )
        };
        assert!(e1(40) < e1(10), "first order improves with steps");
        assert!(e1(10) / e1(40) > 3.0, "roughly linear: {}", e1(10) / e1(40));
        assert!(
            e2(10) / e2(40) > 12.0,
            "roughly quadratic: {}",
            e2(10) / e2(40)
        );
        assert!(e2(40) < e1(40));
        assert!(e2(200) < 1e-4, "{}", e2(200));
    }

    #[test]
    fn an_open_shell_reference_is_refused() {
        assert!(hartree_fock_state(4, 3).is_err());
        assert!(hartree_fock_state(2, 4).is_err());
    }
}
