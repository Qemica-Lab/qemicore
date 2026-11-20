//! Shared fixtures for the selected-CI tests: Hamiltonians, and a dense
//! sector matrix assembled from operator strings with no Slater–Condon rule
//! and no code of the crate in it.

#![allow(
    dead_code,
    reason = "each test target uses the part of this module it needs"
)]

use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::Sector;
use qemicore_tensor::dense::Matrix;

/// Deterministic pseudo-random numbers in `(−1, 1)`.
pub(crate) fn stream(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// A random Hamiltonian with the real symmetries of molecular integrals and
/// nothing else: no spatial symmetry, no small elements, orbital energies
/// spread so the lowest-index determinant is a sensible start.
pub(crate) fn random_hamiltonian(n: usize, seed: u64) -> ActiveHamiltonian {
    let mut next = stream(seed);
    let mut one_body = Matrix::square(n);
    for p in 0..n {
        for q in 0..=p {
            let value = if p == q {
                0.8 * p as f64 + 0.1 * next()
            } else {
                0.25 * next()
            };
            one_body.set(p, q, value);
            one_body.set(q, p, value);
        }
    }
    let mut two_body = vec![0.0; n.pow(4)];
    for p in 0..n {
        for q in 0..=p {
            for r in 0..n {
                for s in 0..=r {
                    if (p, q) < (r, s) {
                        continue;
                    }
                    let value = 0.2 * next();
                    for (a, b, c, e) in [
                        (p, q, r, s),
                        (q, p, r, s),
                        (p, q, s, r),
                        (q, p, s, r),
                        (r, s, p, q),
                        (s, r, p, q),
                        (r, s, q, p),
                        (s, r, q, p),
                    ] {
                        two_body[((a * n + b) * n + c) * n + e] = value;
                    }
                }
            }
        }
    }
    ActiveHamiltonian {
        one_body,
        two_body,
        core_energy: 0.37,
    }
}

/// Every determinant of the sector, ascending, by testing every bit string.
pub(crate) fn sector_determinants(n: usize, sector: Sector) -> Vec<u64> {
    let alpha_mask = 0x5555_5555_5555_5555_u64;
    (0..1_u64 << (2 * n))
        .filter(|state| {
            (state & alpha_mask).count_ones() as usize == sector.alpha
                && (state & !alpha_mask).count_ones() as usize == sector.beta
        })
        .collect()
}

/// A fermion operator on an occupation string: the new string and the sign
/// from the occupied spin orbitals below it, or `None` when it annihilates.
fn fermion(state: u64, orbital: usize, create: bool) -> Option<(u64, f64)> {
    let bit = 1_u64 << orbital;
    if (state & bit != 0) == create {
        return None;
    }
    let below = (state & (bit - 1)).count_ones();
    Some((
        state ^ bit,
        if below.is_multiple_of(2) { 1.0 } else { -1.0 },
    ))
}

/// `⟨bra|H|ket⟩` over `states` for
/// `H = Σ h_pq a†_pσ a_qσ + ½ Σ (pq|rs) a†_pσ a†_rτ a_sτ a_qσ`, by applying
/// every operator string of the sum to every ket.
pub(crate) fn operator_matrix(h: &ActiveHamiltonian, states: &[u64]) -> Matrix<f64> {
    let n = h.one_body.rows();
    let mut matrix = Matrix::square(states.len());
    let mut add = |bra: u64, column: usize, value: f64| {
        if let Ok(row) = states.binary_search(&bra) {
            matrix.set(row, column, matrix.get(row, column) + value);
        }
    };
    for (column, &ket) in states.iter().enumerate() {
        for sigma in 0..2 {
            for q in 0..n {
                let Some((s1, x1)) = fermion(ket, 2 * q + sigma, false) else {
                    continue;
                };
                for p in 0..n {
                    if let Some((out, x2)) = fermion(s1, 2 * p + sigma, true) {
                        add(out, column, x1 * x2 * h.one_body.get(p, q));
                    }
                }
                for tau in 0..2 {
                    for s in 0..n {
                        let Some((s2, x2)) = fermion(s1, 2 * s + tau, false) else {
                            continue;
                        };
                        for r in 0..n {
                            let Some((s3, x3)) = fermion(s2, 2 * r + tau, true) else {
                                continue;
                            };
                            for p in 0..n {
                                if let Some((out, x4)) = fermion(s3, 2 * p + sigma, true) {
                                    let integral = h.two_body[((p * n + q) * n + r) * n + s];
                                    add(out, column, 0.5 * x1 * x2 * x3 * x4 * integral);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    matrix
}
