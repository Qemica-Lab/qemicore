//! Test systems and independent references shared by the integration tests.
//!
//! Nothing here calls the code under test. The Hamiltonians are built from
//! closed forms — the Hubbard model, s-type Gaussian integrals for hydrogen
//! atoms in the STO-3G basis — and the references come from
//! `qemicore_ops`: the Jordan–Wigner Hamiltonian as a Pauli sum, its dense
//! matrix, and the ground state of one particle sector of that matrix.

#![allow(dead_code, reason = "each integration test uses a different subset")]

use qemicore_common::ctx::Ctx;
use qemicore_ops::{Complex, PauliSum, fock, jordan_wigner};
use qemicore_stateprep::{Expansion, System};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::{linalg, special};

/// The flat index of `(pq|rs)`.
pub(crate) fn index(n: usize, p: usize, q: usize, r: usize, s: usize) -> usize {
    ((p * n + q) * n + r) * n + s
}

/// The Hubbard chain with open ends in its site basis: `-t` between
/// neighbours and `U` on site.
pub(crate) fn hubbard_sites(n: usize, t: f64, u: f64, alpha: usize, beta: usize) -> System {
    let mut one_body = Matrix::zeros(n, n);
    for p in 0..n - 1 {
        one_body.set(p, p + 1, -t);
        one_body.set(p + 1, p, -t);
    }
    let mut two_body = vec![0.0; n.pow(4)];
    for p in 0..n {
        two_body[index(n, p, p, p, p)] = u;
    }
    System {
        one_body,
        two_body,
        core_energy: 0.0,
        alpha,
        beta,
    }
}

/// The same system in the orbitals `coefficients` (columns), which must be
/// orthonormal.
pub(crate) fn rotated(system: &System, coefficients: &Matrix<f64>) -> System {
    let n = system.orbitals();
    let c = |i: usize, p: usize| coefficients.get(i, p);
    let mut one_body = Matrix::zeros(n, n);
    for p in 0..n {
        for q in 0..n {
            let mut sum = 0.0;
            for i in 0..n {
                for j in 0..n {
                    sum += c(i, p) * system.one_body.get(i, j) * c(j, q);
                }
            }
            one_body.set(p, q, sum);
        }
    }
    // Four quarter transformations.
    let mut current = system.two_body.clone();
    for axis in 0..4 {
        let mut next = vec![0.0; n.pow(4)];
        for (flat, slot) in next.iter_mut().enumerate() {
            let mut idx = [flat / n.pow(3), flat / n.pow(2) % n, flat / n % n, flat % n];
            let target = idx[axis];
            let mut sum = 0.0;
            for i in 0..n {
                idx[axis] = i;
                sum += c(i, target) * current[index(n, idx[0], idx[1], idx[2], idx[3])];
            }
            *slot = sum;
        }
        current = next;
    }
    // Rounding leaves the eightfold symmetry true to 1e-16; make it exact so
    // the validation tolerance is not what the tests exercise.
    let mut two_body = vec![0.0; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let images = [
                        (p, q, r, s),
                        (q, p, r, s),
                        (p, q, s, r),
                        (q, p, s, r),
                        (r, s, p, q),
                        (s, r, p, q),
                        (r, s, q, p),
                        (s, r, q, p),
                    ];
                    two_body[index(n, p, q, r, s)] =
                        images.iter().fold(0.0, |acc, &(a, b, c, d)| {
                            acc + current[index(n, a, b, c, d)]
                        }) / 8.0;
                }
            }
        }
    }
    for p in 0..n {
        for q in p + 1..n {
            let mean = 0.5 * (one_body.get(p, q) + one_body.get(q, p));
            one_body.set(p, q, mean);
            one_body.set(q, p, mean);
        }
    }
    System {
        one_body,
        two_body,
        core_energy: system.core_energy,
        alpha: system.alpha,
        beta: system.beta,
    }
}

/// The half-filled Hubbard chain in the eigenvectors of its hopping matrix,
/// energy-ordered. At half filling on a bipartite lattice the restricted
/// Hartree–Fock density is uniform, so the Fock matrix is the hopping matrix
/// plus a constant and these are the Hartree–Fock orbitals: the determinant
/// that fills the lowest ones is the Hartree–Fock state.
pub(crate) fn hubbard_molecular(n: usize, t: f64, u: f64) -> System {
    let sites = hubbard_sites(n, t, u, n / 2, n / 2);
    let (_, vectors) = linalg::eigh(&Ctx::new(), &sites.one_body).unwrap();
    rotated(&sites, &vectors)
}

/// A dense random symmetric Hamiltonian with the eightfold symmetry of real
/// orbitals, from a fixed linear congruential stream.
pub(crate) fn random_system(n: usize, alpha: usize, beta: usize, seed: u64) -> System {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5
    };
    let mut one_body = Matrix::zeros(n, n);
    for p in 0..n {
        for q in p..n {
            let v = next();
            one_body.set(p, q, v);
            one_body.set(q, p, v);
        }
    }
    let mut two_body = vec![0.0; n.pow(4)];
    for p in 0..n {
        for q in p..n {
            for r in 0..n {
                for s in r..n {
                    if p * n + q > r * n + s {
                        continue;
                    }
                    let v = 0.4 * next();
                    for (a, b) in [(p, q), (q, p)] {
                        for (c, d) in [(r, s), (s, r)] {
                            two_body[index(n, a, b, c, d)] = v;
                            two_body[index(n, c, d, a, b)] = v;
                        }
                    }
                }
            }
        }
    }
    System {
        one_body,
        two_body,
        core_energy: 0.25,
        alpha,
        beta,
    }
}

/// STO-3G for hydrogen: exponents and contraction coefficients of the three
/// s primitives (Hehre, Stewart and Pople 1969, scaled by ζ = 1.24).
const EXPONENTS: [f64; 3] = [3.425_250_91, 0.623_913_73, 0.168_855_40];
const CONTRACTION: [f64; 3] = [0.154_328_97, 0.535_328_14, 0.444_634_54];

/// The Boys function of order zero.
fn boys(t: f64) -> f64 {
    if t < 1e-8 {
        1.0 - t / 3.0
    } else {
        0.5 * (std::f64::consts::PI / t).sqrt() * (1.0 - special::erfc(t.sqrt()))
    }
}

fn distance_squared(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).fold(0.0, |acc, k| acc + (a[k] - b[k]).powi(2))
}

fn weighted(a: f64, x: [f64; 3], b: f64, y: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|k| (a * x[k] + b * y[k]) / (a + b))
}

fn norm(a: f64) -> f64 {
    (2.0 * a / std::f64::consts::PI).powf(0.75)
}

/// Hydrogen atoms at `positions` (bohr) in the STO-3G basis, one electron
/// per atom with `S_z = 0`, in canonically orthogonalised atomic orbitals.
/// The core energy is the nuclear repulsion, so energies are totals.
///
/// The integrals are the closed forms for s-type Gaussians (Szabo and
/// Ostlund, *Modern Quantum Chemistry*, Appendix A).
pub(crate) fn hydrogens(positions: &[[f64; 3]]) -> System {
    use std::f64::consts::PI;
    let n = positions.len();
    let mut overlap = Matrix::zeros(n, n);
    let mut core = Matrix::zeros(n, n);
    let mut eri = vec![0.0; n.pow(4)];
    let primitives = |mu: usize| {
        (0..3).map(move |k| {
            (
                EXPONENTS[k],
                CONTRACTION[k] * norm(EXPONENTS[k]),
                positions[mu],
            )
        })
    };
    for mu in 0..n {
        for nu in 0..n {
            let (mut s, mut h) = (0.0, 0.0);
            for (a, ca, ra) in primitives(mu) {
                for (b, cb, rb) in primitives(nu) {
                    let p = a + b;
                    let reduced = a * b / p;
                    let r2 = distance_squared(ra, rb);
                    let gauss = (-reduced * r2).exp();
                    let prefactor = ca * cb * (PI / p).powf(1.5) * gauss;
                    s += prefactor;
                    h += prefactor * reduced * (3.0 - 2.0 * reduced * r2);
                    let centre = weighted(a, ra, b, rb);
                    for &nucleus in positions {
                        h -= ca * cb * 2.0 * PI / p
                            * gauss
                            * boys(p * distance_squared(centre, nucleus));
                    }
                }
            }
            overlap.set(mu, nu, s);
            core.set(mu, nu, h);
        }
    }
    for mu in 0..n {
        for nu in 0..n {
            for la in 0..n {
                for si in 0..n {
                    let mut sum = 0.0;
                    for (a, ca, ra) in primitives(mu) {
                        for (b, cb, rb) in primitives(nu) {
                            for (c, cc, rc) in primitives(la) {
                                for (d, cd, rd) in primitives(si) {
                                    let (p, q) = (a + b, c + d);
                                    let (cp, cq) = (weighted(a, ra, b, rb), weighted(c, rc, d, rd));
                                    sum += ca * cb * cc * cd * 2.0 * PI.powf(2.5)
                                        / (p * q * (p + q).sqrt())
                                        * (-a * b / p * distance_squared(ra, rb)
                                            - c * d / q * distance_squared(rc, rd))
                                        .exp()
                                        * boys(p * q / (p + q) * distance_squared(cp, cq));
                                }
                            }
                        }
                    }
                    eri[index(n, mu, nu, la, si)] = sum;
                }
            }
        }
    }
    let mut repulsion = 0.0;
    for a in 0..n {
        for b in a + 1..n {
            repulsion += 1.0 / distance_squared(positions[a], positions[b]).sqrt();
        }
    }
    let atomic = System {
        one_body: core,
        two_body: eri,
        core_energy: repulsion,
        alpha: n.div_ceil(2),
        beta: n / 2,
    };
    let x = linalg::sqrt_inv_sym(&Ctx::new(), &overlap, 1e-10).unwrap();
    assert_eq!(x.cols(), n, "the hydrogen basis is linearly dependent");
    rotated(&atomic, &x)
}

/// A linear chain of `n` hydrogen atoms `spacing` bohr apart.
pub(crate) fn hydrogen_chain(n: usize, spacing: f64) -> System {
    let positions: Vec<[f64; 3]> = (0..n).map(|k| [0.0, 0.0, spacing * k as f64]).collect();
    hydrogens(&positions)
}

/// Four hydrogen atoms on a square of the given side.
pub(crate) fn hydrogen_square(side: f64) -> System {
    hydrogens(&[
        [0.0, 0.0, 0.0],
        [side, 0.0, 0.0],
        [side, side, 0.0],
        [0.0, side, 0.0],
    ])
}

/// The Jordan–Wigner Hamiltonian of the system, core energy excluded.
pub(crate) fn pauli_hamiltonian(system: &System) -> PauliSum {
    jordan_wigner::hamiltonian(&system.one_body, &system.two_body).unwrap()
}

/// The ground energy (core included) and the ground vector over all `4^n`
/// basis states, from the dense Jordan–Wigner matrix restricted to the
/// system's sector. Requires `alpha ≥ beta`.
pub(crate) fn reference_ground_state(system: &System) -> (f64, Vec<f64>) {
    let h = pauli_hamiltonian(system);
    let (energy, vector) = fock::ground_state_in_sector(
        &Ctx::new(),
        &h,
        system.alpha + system.beta,
        system.alpha - system.beta,
    )
    .unwrap();
    (energy + system.core_energy, vector)
}

/// The statevector of an expansion over the `2n` Jordan–Wigner qubits.
pub(crate) fn statevector(expansion: &Expansion) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; 1 << (2 * expansion.orbitals())];
    for (&bits, &c) in expansion
        .determinants()
        .iter()
        .zip(expansion.coefficients())
    {
        out[usize::try_from(bits).unwrap()] = Complex::real(c);
    }
    out
}

/// `⟨ψ|O|ψ⟩` of a real vector for a Pauli sum.
pub(crate) fn expectation(operator: &PauliSum, vector: &[f64]) -> f64 {
    let state: Vec<Complex> = vector.iter().map(|&v| Complex::real(v)).collect();
    fock::expectation(operator, &state).unwrap()
}

/// Every eigenvalue, core included and ascending, of the block of the dense
/// Jordan–Wigner matrix on the basis states with the system's particle
/// numbers.
pub(crate) fn sector_spectrum(system: &System) -> Vec<f64> {
    let dense = pauli_hamiltonian(system).to_matrix().unwrap();
    let qubits = 2 * system.orbitals();
    let determinants: Vec<u64> = (0..1_u64 << qubits)
        .filter(|bits| {
            (bits & 0x5555_5555_5555_5555).count_ones() as usize == system.alpha
                && (bits & 0xAAAA_AAAA_AAAA_AAAA).count_ones() as usize == system.beta
        })
        .collect();
    let d = determinants.len();
    let mut block = Matrix::zeros(d, d);
    for (r, &x) in determinants.iter().enumerate() {
        for (c, &y) in determinants.iter().enumerate() {
            block.set(
                r,
                c,
                dense.get(usize::try_from(x).unwrap(), usize::try_from(y).unwrap()),
            );
        }
    }
    // The dense matrix is symmetric to rounding; the eigensolver wants it exact.
    for r in 0..d {
        for c in r + 1..d {
            let mean = 0.5 * (block.get(r, c) + block.get(c, r));
            block.set(r, c, mean);
            block.set(c, r, mean);
        }
    }
    let (values, _) = linalg::eigh(&Ctx::new(), &block).unwrap();
    values.iter().map(|e| e + system.core_energy).collect()
}
