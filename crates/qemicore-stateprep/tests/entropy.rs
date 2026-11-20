//! Orbital entropies, mutual information and the one-particle density matrix
//! against the same quantities computed directly from the exact wave function.
//!
//! The reference never touches a matrix-product state. One-orbital
//! occupation probabilities are sums of squared amplitudes of the exact
//! vector. A two-orbital reduced density matrix is assembled element by
//! element from expectation values of fermionic operators built as Pauli
//! sums with `qemicore_ops::jordan_wigner::ladder`: the operator whose image
//! on the four spin orbitals of the pair, taken as four qubits, is the
//! matrix unit `|x⟩⟨y|`.

mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ops::{Complex, PauliString, PauliSum, jordan_wigner};
use qemicore_stateprep::dmrg::{self, Options};
use qemicore_stateprep::mps::SiteTensor;
use qemicore_stateprep::{Expansion, Mps, System, entropy};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use support::{expectation, hubbard_sites, hydrogen_chain, random_system, reference_ground_state};

fn identity(qubits: usize) -> PauliSum {
    let mut op = PauliSum::new(qubits).unwrap();
    op.add(PauliString::IDENTITY, Complex::ONE);
    op
}

/// `1 − 2n` on one spin orbital.
fn parity(qubits: usize, mode: usize) -> PauliSum {
    let number = jordan_wigner::ladder(qubits, mode, true)
        .unwrap()
        .mul(&jordan_wigner::ladder(qubits, mode, false).unwrap());
    let mut op = identity(qubits);
    let mut twice = number;
    twice.scale(Complex::real(-2.0));
    op.add_sum(&twice);
    op
}

/// The fermionic operator whose Jordan–Wigner image on the listed spin
/// orbitals, taken as qubits in that order, is the matrix unit `|x⟩⟨y|`.
fn matrix_unit(qubits: usize, modes: &[usize], x: usize, y: usize) -> PauliSum {
    let mut op = identity(qubits);
    for (m, &mode) in modes.iter().enumerate() {
        let (out, input) = (x >> m & 1, y >> m & 1);
        let create = jordan_wigner::ladder(qubits, mode, true).unwrap();
        let destroy = jordan_wigner::ladder(qubits, mode, false).unwrap();
        // |out⟩⟨in| on qubit m is σ^± or a projector; σ^± is the ladder
        // operator times the parity of the qubits below it.
        let local = match (out, input) {
            (1, 0) => create,
            (0, 1) => destroy,
            (1, 1) => create.mul(&destroy),
            _ => destroy.mul(&create),
        };
        let mut factor = identity(qubits);
        if out != input {
            for &below in &modes[..m] {
                factor = factor.mul(&parity(qubits, below));
            }
        }
        op = op.mul(&factor).mul(&local);
    }
    op
}

fn von_neumann(values: &[f64]) -> f64 {
    values
        .iter()
        .filter(|v| **v > 1e-15)
        .fold(0.0, |acc, v| acc - v * v.ln())
}

/// One-orbital entropies and the mutual information of the exact vector.
fn reference_entropies(n: usize, vector: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let qubits = 2 * n;
    let mut one = vec![0.0; n];
    for (p, slot) in one.iter_mut().enumerate() {
        let mut weights = [0.0; 4];
        for (index, amplitude) in vector.iter().enumerate() {
            weights[index >> (2 * p) & 3] += amplitude * amplitude;
        }
        *slot = von_neumann(&weights);
    }
    let mut mutual = vec![0.0; n * n];
    for p in 0..n {
        for q in p + 1..n {
            let modes = [2 * p, 2 * p + 1, 2 * q, 2 * q + 1];
            let mut rho = Matrix::zeros(16, 16);
            for x in 0..16_usize {
                for y in x..16_usize {
                    // Both particle numbers are conserved, so an element
                    // between different occupations of either spin vanishes.
                    let alpha = |s: usize| (s & 1) + (s >> 2 & 1);
                    let beta = |s: usize| (s >> 1 & 1) + (s >> 3 & 1);
                    if alpha(x) != alpha(y) || beta(x) != beta(y) {
                        continue;
                    }
                    let value = expectation(&matrix_unit(qubits, &modes, x, y), vector);
                    rho.set(x, y, value);
                    rho.set(y, x, value);
                }
            }
            let (values, _) = linalg::eigh(&Ctx::new(), &rho).unwrap();
            let entropy = von_neumann(&values);
            mutual[p * n + q] = 0.5 * (one[p] + one[q] - entropy);
            mutual[q * n + p] = mutual[p * n + q];
        }
    }
    (one, mutual)
}

fn full_bond() -> Options {
    Options {
        max_bond: 256,
        ..Options::default()
    }
}

fn ground_state_mps(ctx: &Ctx, system: &System, ordering: Option<Vec<usize>>) -> Mps {
    let options = Options {
        ordering,
        ..full_bond()
    };
    dmrg::run(ctx, system, &options).unwrap().mps
}

/// The Hubbard dimer: with `E = (U − √(U² + 16t²))/2` the ground state is
/// `c_S |singlet⟩ + c_I |ionic⟩` with `c_I/c_S = −E/(2t)`, so each site is
/// empty or doubly occupied with probability `c_I²/2` each and singly
/// occupied with either spin with probability `c_S²/2` each. The two sites
/// are the whole system, so `s(2) = 0` and `I = s(1)`.
#[test]
fn the_hubbard_dimer_has_its_closed_form_entropies() {
    let ctx = Ctx::new();
    for (t, u) in [(1.0_f64, 0.0_f64), (1.0, 4.0), (0.5, 7.0)] {
        let system = hubbard_sites(2, t, u, 1, 1);
        let mps = ground_state_mps(&ctx, &system, None);
        let found = entropy::run(&ctx, &mps).unwrap();
        let energy = 0.5 * (u - (u * u + 16.0 * t * t).sqrt());
        let ratio = energy / (2.0 * t);
        let covalent = 1.0 / (1.0 + ratio * ratio);
        let ionic = 1.0 - covalent;
        let expected = von_neumann(&[0.5 * ionic, 0.5 * covalent, 0.5 * covalent, 0.5 * ionic]);
        for p in 0..2 {
            assert!((found.one_orbital[p] - expected).abs() < 1e-9, "U={u}");
            assert!((found.occupations[p][0] - 0.5 * ionic).abs() < 1e-9);
            assert!((found.occupations[p][3] - 0.5 * ionic).abs() < 1e-9);
            assert!((found.occupations[p][1] - 0.5 * covalent).abs() < 1e-9);
        }
        assert!(
            found.two_orbital[1].abs() < 1e-9,
            "a pure state of the pair"
        );
        assert!((found.mutual_information[1] - expected).abs() < 1e-9);
        assert!((found.total - 2.0 * expected).abs() < 1e-9);
    }
    // Without interaction every local state is equally likely: s(1) = ln 4.
    let free = ground_state_mps(&ctx, &hubbard_sites(2, 1.0, 0.0, 1, 1), None);
    let found = entropy::run(&ctx, &free).unwrap();
    assert!((found.one_orbital[0] - 4.0_f64.ln()).abs() < 1e-9);
}

#[test]
fn entropies_match_the_exact_wave_function() {
    let ctx = Ctx::new();
    for system in [hydrogen_chain(4, 2.2), random_system(4, 2, 1, 31)] {
        let n = system.orbitals();
        let (_, vector) = reference_ground_state(&system);
        let (one, mutual) = reference_entropies(n, &vector);
        // Through the DMRG state, and through a state compressed directly
        // from the exact vector, which shares nothing with the DMRG.
        let terms = vector
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0.0)
            .map(|(bits, &v)| (bits as u64, v))
            .collect();
        let direct = Mps::from_expansion(&ctx, &Expansion::new(n, terms).unwrap(), 256)
            .unwrap()
            .mps;
        for mps in [ground_state_mps(&ctx, &system, None), direct] {
            let found = entropy::run(&ctx, &mps).unwrap();
            for p in 0..n {
                assert!((found.one_orbital[p] - one[p]).abs() < 1e-7, "s(1)_{p}");
                assert!(found.mutual_information[p * n + p].abs() < 1e-15);
                for q in 0..n {
                    let (a, b) = (found.mutual_information[p * n + q], mutual[p * n + q]);
                    assert!((a - b).abs() < 1e-7, "I_{p}{q}: {a} vs {b}");
                    assert!((a - found.mutual_information[q * n + p]).abs() < 1e-15);
                    assert!(a > -1e-9, "mutual information is not negative");
                }
            }
            assert!(one.iter().any(|s| *s > 0.05), "the state is correlated");
        }
    }
}

/// The diagnostics are properties of the state and its orbitals, not of the
/// order the orbitals were laid along the chain.
#[test]
fn a_reordered_chain_reports_the_same_orbitals() {
    let ctx = Ctx::new();
    let system = hydrogen_chain(4, 2.2);
    let natural = entropy::run(&ctx, &ground_state_mps(&ctx, &system, None)).unwrap();
    let shuffled = entropy::run(
        &ctx,
        &ground_state_mps(&ctx, &system, Some(vec![2, 0, 3, 1])),
    )
    .unwrap();
    for (a, b) in natural.one_orbital.iter().zip(&shuffled.one_orbital) {
        assert!((a - b).abs() < 1e-7);
    }
    for (a, b) in natural
        .mutual_information
        .iter()
        .zip(&shuffled.mutual_information)
    {
        assert!((a - b).abs() < 1e-7);
    }
}

#[test]
fn a_product_state_has_no_entropy_and_no_mutual_information() {
    let ctx = Ctx::new();
    let determinant = Expansion::hartree_fock(4, 2, 1).unwrap();
    let mps = Mps::from_expansion(&ctx, &determinant, 4).unwrap().mps;
    assert_eq!(mps.max_bond(), 1);
    let found = entropy::run(&ctx, &mps).unwrap();
    assert!(found.one_orbital.iter().all(|s| s.abs() < 1e-12));
    assert!(found.mutual_information.iter().all(|i| i.abs() < 1e-12));
    assert!(found.total.abs() < 1e-12);
    assert!((found.occupations[0][3] - 1.0).abs() < 1e-12);
    assert!((found.occupations[1][1] - 1.0).abs() < 1e-12);
    assert!((found.occupations[2][0] - 1.0).abs() < 1e-12);
}

/// `⟨a†_pσ a_qσ⟩` of the matrix-product state against the same expectation
/// value of the exact vector through the Pauli sums of `qemicore_ops`.
#[test]
fn the_one_particle_density_matches_the_exact_wave_function() {
    let ctx = Ctx::new();
    let system = random_system(4, 2, 1, 33);
    let n = system.orbitals();
    let (_, vector) = reference_ground_state(&system);
    for ordering in [None, Some(vec![3, 1, 0, 2])] {
        let mps = ground_state_mps(&ctx, &system, ordering);
        let density = mps.one_particle_density(&ctx).unwrap();
        let (mut trace_a, mut trace_b) = (0.0, 0.0);
        for p in 0..n {
            trace_a += density.alpha[p * n + p];
            trace_b += density.beta[p * n + p];
            for q in 0..n {
                for (spin, found) in [density.alpha[p * n + q], density.beta[p * n + q]]
                    .into_iter()
                    .enumerate()
                {
                    let operator = jordan_wigner::ladder(2 * n, 2 * p + spin, true)
                        .unwrap()
                        .mul(&jordan_wigner::ladder(2 * n, 2 * q + spin, false).unwrap());
                    let expected = expectation(&operator, &vector);
                    assert!((found - expected).abs() < 1e-7, "gamma_{p}{q} spin {spin}");
                }
            }
        }
        assert!((trace_a - 2.0).abs() < 1e-9);
        assert!((trace_b - 1.0).abs() < 1e-9);
    }
}

#[test]
fn a_state_that_is_not_normalised_is_refused_and_a_cancellation_honoured() {
    let ctx = Ctx::new();
    let site = SiteTensor::new(1, 1, vec![0.0, 2.0, 0.0, 0.0]).unwrap();
    let doubled = Mps::new(vec![site.clone(), site], None).unwrap();
    assert!(matches!(
        entropy::run(&ctx, &doubled),
        Err(QError::InvalidInput { .. })
    ));
    let mps = Mps::from_expansion(&ctx, &Expansion::hartree_fock(3, 1, 1).unwrap(), 2)
        .unwrap()
        .mps;
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        entropy::run(&cancelled, &mps),
        Err(QError::Cancelled { .. })
    ));
}
