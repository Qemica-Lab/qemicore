//! References the tests compare against, written without the code under
//! test: fermionic operators acting on occupation bit strings with the sign
//! counted directly, random states from the native generator, and the
//! minimal-basis hydrogen molecule.
#![allow(
    dead_code,
    unreachable_pub,
    reason = "each test binary uses a different subset of this shared module"
)]

use qemicore_common::ctx::Ctx;
use qemicore_ops::{Complex, PauliSum, fock, jordan_wigner};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::Statevector;
use qemicore_tensor::dense::Matrix;

/// A Haar-like random state: independent uniform complex amplitudes,
/// normalised.
pub fn random_state(rng: &mut SplitMix64, qubits: usize) -> Statevector {
    let raw: Vec<Complex> = (0..1usize << qubits)
        .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
        .collect();
    normalised(qubits, &raw)
}

/// A random state supported on basis states with `electrons` bits set.
pub fn random_sector_state(rng: &mut SplitMix64, qubits: usize, electrons: u32) -> Statevector {
    let raw: Vec<Complex> = (0..1usize << qubits)
        .map(|bits| {
            let z = Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5);
            if bits.count_ones() == electrons {
                z
            } else {
                Complex::ZERO
            }
        })
        .collect();
    normalised(qubits, &raw)
}

/// A random state with real amplitudes, `alpha` electrons on the even
/// (α) qubits and `beta` on the odd (β) ones: a real state of definite
/// particle number and `S_z`, as a phase-estimated eigenstate of a real
/// Hamiltonian would be.
pub fn random_real_spin_sector_state(
    rng: &mut SplitMix64,
    qubits: usize,
    alpha: u32,
    beta: u32,
) -> Statevector {
    let alpha_mask = (0..qubits)
        .filter(|q| q % 2 == 0)
        .fold(0usize, |acc, q| acc | 1 << q);
    let raw: Vec<Complex> = (0..1usize << qubits)
        .map(|bits| {
            let x = rng.next_f64() - 0.5;
            if (bits & alpha_mask).count_ones() == alpha
                && (bits & !alpha_mask).count_ones() == beta
            {
                Complex::real(x)
            } else {
                Complex::ZERO
            }
        })
        .collect();
    normalised(qubits, &raw)
}

pub fn normalised(qubits: usize, raw: &[Complex]) -> Statevector {
    let norm = raw.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let amplitudes = raw.iter().map(|z| z.scale(1.0 / norm)).collect();
    Statevector::from_amplitudes(qubits, amplitudes).unwrap()
}

/// `a_j` (or `a†_j`) on an occupation bit string: the sign is `−1` to the
/// number of occupied orbitals below `j`, and the result is `None` when the
/// orbital is already empty (or full).
pub fn ladder_on_bits(bits: usize, j: usize, creation: bool) -> Option<(f64, usize)> {
    let occupied = bits >> j & 1 == 1;
    if occupied == creation {
        return None;
    }
    let below = (bits & ((1usize << j) - 1)).count_ones();
    let sign = if below.is_multiple_of(2) { 1.0 } else { -1.0 };
    Some((sign, bits ^ (1 << j)))
}

/// `a_j |ψ⟩` or `a†_j |ψ⟩` by direct action on the occupation basis.
pub fn apply_ladder(state: &[Complex], j: usize, creation: bool) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; state.len()];
    for (bits, amplitude) in state.iter().enumerate() {
        if let Some((sign, target)) = ladder_on_bits(bits, j, creation) {
            out[target] += amplitude.scale(sign);
        }
    }
    out
}

pub fn inner(a: &[Complex], b: &[Complex]) -> Complex {
    a.iter()
        .zip(b)
        .fold(Complex::ZERO, |acc, (x, y)| acc + x.conj() * *y)
}

/// `D[i,j] = ⟨a†_j a_i⟩ = ⟨a_j ψ | a_i ψ⟩`, by direct fermionic action.
pub fn direct_one(state: &[Complex], n: usize) -> Vec<Complex> {
    let lowered: Vec<Vec<Complex>> = (0..n).map(|i| apply_ladder(state, i, false)).collect();
    let mut out = vec![Complex::ZERO; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = inner(&lowered[j], &lowered[i]);
        }
    }
    out
}

/// `Γ[i,j,k,l] = ⟨a†_i a†_k a_l a_j⟩ = ⟨a_k a_i ψ | a_l a_j ψ⟩`, by direct
/// fermionic action.
pub fn direct_two(state: &[Complex], n: usize) -> Vec<Complex> {
    let lowered: Vec<Vec<Complex>> = (0..n).map(|i| apply_ladder(state, i, false)).collect();
    // twice[a][b] = a_a a_b ψ.
    let twice: Vec<Vec<Vec<Complex>>> = (0..n)
        .map(|a| {
            (0..n)
                .map(|b| apply_ladder(&lowered[b], a, false))
                .collect()
        })
        .collect();
    let mut out = vec![Complex::ZERO; n * n * n * n];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    out[((i * n + j) * n + k) * n + l] = inner(&twice[k][i], &twice[l][j]);
                }
            }
        }
    }
    out
}

/// The same two matrices through `qemicore_ops`' Jordan–Wigner ladder
/// operators applied as Pauli sums.
pub fn ops_one_and_two(state: &[Complex], n: usize) -> (Vec<Complex>, Vec<Complex>) {
    let destroy: Vec<PauliSum> = (0..n)
        .map(|j| jordan_wigner::ladder(n, j, false).unwrap())
        .collect();
    let lowered: Vec<Vec<Complex>> = destroy.iter().map(|a| a.apply(state).unwrap()).collect();
    let mut one = vec![Complex::ZERO; n * n];
    for i in 0..n {
        for j in 0..n {
            one[i * n + j] = inner(&lowered[j], &lowered[i]);
        }
    }
    let twice: Vec<Vec<Vec<Complex>>> = (0..n)
        .map(|a| {
            (0..n)
                .map(|b| destroy[a].apply(&lowered[b]).unwrap())
                .collect()
        })
        .collect();
    let mut two = vec![Complex::ZERO; n * n * n * n];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    two[((i * n + j) * n + k) * n + l] = inner(&twice[k][i], &twice[l][j]);
                }
            }
        }
    }
    (one, two)
}

/// Minimal-basis H₂ at R = 1.4 bohr in the molecular-orbital basis.
///
/// The integrals are the STO-3G values commonly quoted from Szabo and
/// Ostlund, "Modern Quantum Chemistry" (chapter 3, the minimal-basis H₂
/// model), to four decimals: `h₁₁ = −1.2528`, `h₂₂ = −0.4756`,
/// `J₁₁ = 0.6746`, `J₁₂ = 0.6636`, `J₂₂ = 0.6975`, `K₁₂ = 0.1813`; they give
/// the restricted Hartree–Fock electronic energy `2h₁₁ + J₁₁ = −1.8310`
/// quoted there. The tests use them as a realistic Hamiltonian only: every
/// assertion compares two computations from these same numbers, and none
/// depends on their provenance.
pub struct H2 {
    pub one_body: Matrix<f64>,
    pub two_body: Vec<f64>,
    pub hamiltonian: PauliSum,
    /// The lowest eigenvalue in the two-electron `S_z = 0` sector.
    pub energy: f64,
    pub state: Statevector,
}

pub const H2_H11: f64 = -1.2528;
pub const H2_H22: f64 = -0.4756;
pub const H2_J11: f64 = 0.6746;
pub const H2_J12: f64 = 0.6636;
pub const H2_J22: f64 = 0.6975;
pub const H2_K12: f64 = 0.1813;

pub fn h2(ctx: &Ctx) -> H2 {
    let mut one_body = Matrix::zeros(2, 2);
    one_body.set(0, 0, H2_H11);
    one_body.set(1, 1, H2_H22);
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * 2 + q) * 2 + r) * 2 + s;
    let mut two_body = vec![0.0; 16];
    two_body[at(0, 0, 0, 0)] = H2_J11;
    two_body[at(1, 1, 1, 1)] = H2_J22;
    two_body[at(0, 0, 1, 1)] = H2_J12;
    two_body[at(1, 1, 0, 0)] = H2_J12;
    for (p, q, r, s) in [(0, 1, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1), (1, 0, 1, 0)] {
        two_body[at(p, q, r, s)] = H2_K12;
    }
    let hamiltonian = jordan_wigner::hamiltonian(&one_body, &two_body).unwrap();
    let (energy, vector) = fock::ground_state_in_sector(ctx, &hamiltonian, 2, 0).unwrap();
    let amplitudes = vector.into_iter().map(Complex::real).collect();
    H2 {
        one_body,
        two_body,
        hamiltonian,
        energy,
        state: Statevector::from_amplitudes(4, amplitudes).unwrap(),
    }
}

/// Random symmetric one-body integrals and two-body integrals with the
/// eightfold symmetry of real orbitals, over `m` spatial orbitals.
pub fn random_integrals(rng: &mut SplitMix64, m: usize) -> (Matrix<f64>, Vec<f64>) {
    let mut one_body = Matrix::zeros(m, m);
    for p in 0..m {
        for q in 0..=p {
            let v = rng.next_f64() - 0.5;
            one_body.set(p, q, v);
            one_body.set(q, p, v);
        }
    }
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;
    let raw: Vec<f64> = (0..m.pow(4)).map(|_| rng.next_f64() - 0.5).collect();
    let mut two_body = vec![0.0; m.pow(4)];
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    let images = [
                        at(p, q, r, s),
                        at(q, p, r, s),
                        at(p, q, s, r),
                        at(q, p, s, r),
                        at(r, s, p, q),
                        at(s, r, p, q),
                        at(r, s, q, p),
                        at(s, r, q, p),
                    ];
                    two_body[at(p, q, r, s)] = images.iter().map(|&i| raw[i]).sum::<f64>() / 8.0;
                }
            }
        }
    }
    (one_body, two_body)
}

/// Run `f` on a rayon pool of `threads` threads.
pub fn with_threads<T: Send>(threads: usize, f: impl FnOnce() -> T + Send) -> T {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(f)
}

/// `⌈x⌉` for the small positive counts the tests compute by hand, without
/// the crate's own rounding.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test values are small and positive"
)]
pub fn ceil(x: f64) -> u64 {
    x.ceil() as u64
}

/// The exact spin-summed spatial two-particle matrix,
/// `Σ_στ Re Γ[pσ,qσ,rτ,sτ]` at `((p·m + q)·m + r)·m + s`, from a function
/// returning the real part of a spin-orbital element.
pub fn spin_summed(m: usize, element: impl Fn(usize, usize, usize, usize) -> f64) -> Vec<f64> {
    let mut values = vec![0.0; m.pow(4)];
    for (at, value) in values.iter_mut().enumerate() {
        let (p, q, r, s) = (at / (m * m * m), at / (m * m) % m, at / m % m, at % m);
        for sigma in 0..2 {
            for tau in 0..2 {
                *value += element(2 * p + sigma, 2 * q + sigma, 2 * r + tau, 2 * s + tau);
            }
        }
    }
    values
}

/// The bit patterns of a slice of doubles, for bitwise comparison.
pub fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The integrals of an FCIDUMP with every symmetry image written out, its
/// core energy and its electron count. Enough of the format for the
/// fixtures: one record per line after `&END`.
pub fn read_fcidump(text: &str) -> (Matrix<f64>, Vec<f64>, f64, usize) {
    let header = text.split("&END").next().expect("a header");
    let key = |name: &str| -> usize {
        let at = header.find(name).expect("key") + name.len();
        header[at..]
            .trim_start_matches(|c: char| c == '=' || c.is_whitespace())
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .expect("value")
            .parse()
            .expect("integer")
    };
    let n = key("NORB");
    let electrons = key("NELEC");
    let mut one_body = Matrix::square(n);
    let mut two_body = vec![0.0; n * n * n * n];
    let mut core_energy = 0.0;
    for line in text.split("&END").nth(1).expect("records").lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() != 5 {
            continue;
        }
        let value: f64 = fields[0].parse().expect("value");
        let [i, j, k, l] = [1, 2, 3, 4].map(|f| fields[f].parse::<usize>().expect("index"));
        match (i, j, k, l) {
            (0, 0, 0, 0) => core_energy = value,
            (_, _, 0, 0) => {
                one_body.set(i - 1, j - 1, value);
                one_body.set(j - 1, i - 1, value);
            }
            _ => {
                let (i, j, k, l) = (i - 1, j - 1, k - 1, l - 1);
                for (a, b, c, d) in [
                    (i, j, k, l),
                    (j, i, k, l),
                    (i, j, l, k),
                    (j, i, l, k),
                    (k, l, i, j),
                    (l, k, i, j),
                    (k, l, j, i),
                    (l, k, j, i),
                ] {
                    two_body[((a * n + b) * n + c) * n + d] = value;
                }
            }
        }
    }
    (one_body, two_body, core_energy, electrons)
}
