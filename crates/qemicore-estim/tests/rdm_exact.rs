//! The exact reduced density matrices against references that share no code
//! with them: fermionic operators applied to occupation bit strings with the
//! sign counted by hand, `qemicore_ops` ladder operators applied as Pauli
//! sums, and closed forms — a Slater determinant's `D = C C†` with Wick's
//! theorem for `Γ`, and the two-configuration hydrogen molecule.

mod support;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::observable::{Estimate, Observable};
use qemicore_estim::rdm::{self, MAX_SPIN_ORBITALS, ObservableSet, Options, Request};
use qemicore_estim::readout;
use qemicore_ops::{Complex, jordan_wigner};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::Statevector;
use support::{
    H2_H11, H2_H22, H2_J11, H2_J22, H2_K12, apply_ladder, bits, direct_one, direct_two, h2,
    normalised, ops_one_and_two, random_integrals, random_sector_state, random_state, with_threads,
};

fn assert_matrices(label: &str, re: &[f64], im: &[f64], reference: &[Complex], tolerance: f64) {
    assert_eq!(re.len(), reference.len(), "{label}: length");
    for (at, expected) in reference.iter().enumerate() {
        let error = (Complex::new(re[at], im[at]) - *expected).abs();
        assert!(
            error < tolerance,
            "{label}: entry {at} is ({}, {}), expected {expected:?}",
            re[at],
            im[at]
        );
    }
}

/// Every element of both matrices, on random complex number-conserving
/// states of six and eight qubits, against direct fermionic action and
/// against the Jordan–Wigner ladder operators of `qemicore_ops`.
#[test]
fn matrices_match_direct_fermionic_action_and_ops_ladders() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x5EED_0001);
    for (qubits, electrons) in [(6, 3), (8, 4), (8, 3)] {
        let state = random_sector_state(&mut rng, qubits, electrons);
        let out = rdm::run(&ctx, &state, &Options::default()).unwrap();
        let two = out.two.as_ref().unwrap();

        let amplitudes = state.amplitudes();
        assert_matrices(
            "D direct",
            &out.one.re,
            &out.one.im,
            &direct_one(amplitudes, qubits),
            1e-12,
        );
        assert_matrices(
            "Γ direct",
            &two.re,
            &two.im,
            &direct_two(amplitudes, qubits),
            1e-12,
        );
        let (ops_one, ops_two) = ops_one_and_two(amplitudes, qubits);
        assert_matrices("D ops", &out.one.re, &out.one.im, &ops_one, 1e-12);
        assert_matrices("Γ ops", &two.re, &two.im, &ops_two, 1e-12);

        // A number eigenstate meets every necessary condition.
        assert!((out.checks.trace - f64::from(electrons)).abs() < 1e-12);
        assert!(
            out.checks.violations(1e-10).is_empty(),
            "{:?}",
            out.checks.violations(1e-10)
        );
        let checks = out.checks.two.unwrap();
        let pairs = f64::from(electrons * (electrons - 1));
        assert!((checks.trace - pairs).abs() < 1e-11);
        assert!(checks.number_variance.abs() < 1e-10);
        assert!(checks.partial_trace < 1e-12);
        assert!(checks.hermiticity < 1e-13 && checks.antisymmetry < 1e-15);
        assert!(out.checks.min_occupation > -1e-12 && out.checks.max_occupation < 1.0 + 1e-12);
    }
}

/// A state that is not a number eigenstate: the matrices are still right,
/// and the partial-trace condition reports that the state is not one.
#[test]
fn a_state_without_definite_particle_number_is_measured_and_flagged() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x5EED_0002);
    let state = random_state(&mut rng, 4);
    let out = rdm::run(&ctx, &state, &Options::default()).unwrap();
    let two = out.two.as_ref().unwrap();
    assert_matrices(
        "D",
        &out.one.re,
        &out.one.im,
        &direct_one(state.amplitudes(), 4),
        1e-13,
    );
    assert_matrices(
        "Γ",
        &two.re,
        &two.im,
        &direct_two(state.amplitudes(), 4),
        1e-13,
    );
    let checks = out.checks.two.unwrap();
    assert!(
        checks.number_variance > 0.1,
        "variance {}",
        checks.number_variance
    );
    let violations = out.checks.violations(1e-8);
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert!(violations[0].contains("particle-number eigenstate"));
    // The number variance against ⟨N²⟩ − ⟨N⟩² from the number operator.
    let number = jordan_wigner::number(4).unwrap();
    let n1 = state.expectation_sum(&ctx, &number).unwrap().re;
    let n2 = state
        .expectation_sum(&ctx, &number.mul(&number))
        .unwrap()
        .re;
    assert!((checks.number_variance - (n2 - n1 * n1)).abs() < 1e-12);
}

/// Three orthonormal complex orbitals over six spin orbitals, by
/// Gram–Schmidt on random vectors.
fn random_orbitals(rng: &mut SplitMix64, n: usize, occupied: usize) -> Vec<Vec<Complex>> {
    let mut columns: Vec<Vec<Complex>> = Vec::new();
    while columns.len() < occupied {
        let mut v: Vec<Complex> = (0..n)
            .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
            .collect();
        for u in &columns {
            let overlap = support::inner(u, &v);
            for (x, y) in v.iter_mut().zip(u) {
                *x = *x - overlap * *y;
            }
        }
        let norm = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        columns.push(v.iter().map(|z| z.scale(1.0 / norm)).collect());
    }
    columns
}

/// A Slater determinant of rotated orbitals `φ_a = Σ_i C_ia χ_i`: the
/// one-particle matrix is `D[i,j] = Σ_a C_ia conj(C_ja)`, it is idempotent,
/// and Wick's theorem gives
/// `Γ[i,j,k,l] = D[j,i] D[l,k] − D[l,i] D[j,k]`.
#[test]
fn a_rotated_determinant_is_idempotent_and_obeys_wick() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x5EED_0003);
    let (n, occupied) = (6, 3);
    let orbitals = random_orbitals(&mut rng, n, occupied);
    // |Φ⟩ = Π_a (Σ_i C_ia a†_i)|vac⟩, built by direct fermionic action.
    let mut vector = vec![Complex::ZERO; 1 << n];
    vector[0] = Complex::ONE;
    for column in &orbitals {
        let mut next = vec![Complex::ZERO; 1 << n];
        for (i, c) in column.iter().enumerate() {
            for (slot, amplitude) in next.iter_mut().zip(apply_ladder(&vector, i, true)) {
                *slot += *c * amplitude;
            }
        }
        vector = next;
    }
    let state = normalised(n, &vector);
    // Orthonormal orbitals give a normalised determinant without rescaling.
    let norm: f64 = vector.iter().map(|z| z.norm_sqr()).sum();
    assert!((norm - 1.0).abs() < 1e-12, "norm {norm}");

    let out = rdm::run(&ctx, &state, &Options::default()).unwrap();
    let d = |i: usize, j: usize| out.one.get(i, j);
    for i in 0..n {
        for j in 0..n {
            let closed = orbitals
                .iter()
                .fold(Complex::ZERO, |acc, c| acc + c[i] * c[j].conj());
            assert!((d(i, j) - closed).abs() < 1e-12, "D[{i},{j}]");
            let squared = (0..n).fold(Complex::ZERO, |acc, k| acc + d(i, k) * d(k, j));
            assert!((squared - d(i, j)).abs() < 1e-12, "D² ≠ D at [{i},{j}]");
        }
    }
    let two = out.two.as_ref().unwrap();
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    let wick = d(j, i) * d(l, k) - d(l, i) * d(j, k);
                    assert!(
                        (two.get(i, j, k, l) - wick).abs() < 1e-12,
                        "Γ[{i},{j},{k},{l}]"
                    );
                }
            }
        }
    }
    assert!((out.checks.min_occupation).abs() < 1e-10);
    assert!((out.checks.max_occupation - 1.0).abs() < 1e-10);
}

/// The Hartree–Fock determinant: diagonal occupations and `Γ = D ∧ D`.
#[test]
fn the_hartree_fock_determinant_has_unit_occupations() {
    let ctx = Ctx::new();
    let amplitudes = qemicore_ops::fock::hartree_fock_state(8, 4).unwrap();
    let state = Statevector::from_amplitudes(8, amplitudes).unwrap();
    let out = rdm::run(&ctx, &state, &Options::default()).unwrap();
    let two = out.two.as_ref().unwrap();
    for i in 0..8 {
        for j in 0..8 {
            let expected = if i == j && i < 4 { 1.0 } else { 0.0 };
            assert!((out.one.get(i, j) - Complex::real(expected)).abs() < 1e-15);
            for k in 0..8 {
                for l in 0..8 {
                    let occ = |a: usize, b: usize| if a == b && a < 4 { 1.0 } else { 0.0 };
                    let wick = occ(i, j) * occ(k, l) - occ(i, l) * occ(k, j);
                    assert!((two.get(i, j, k, l) - Complex::real(wick)).abs() < 1e-15);
                }
            }
        }
    }
    assert!((out.properties.particles - 4.0).abs() < 1e-15);
    assert!(out.properties.sz.abs() < 1e-15);
    assert!(out.properties.s_squared.unwrap().abs() < 1e-14);
}

/// Minimal-basis H₂: the full-CI state from exact diagonalisation of the
/// Jordan–Wigner Hamiltonian. The energy contracted from the matrices must
/// equal the eigenvalue, and both must equal the closed form of the 2×2
/// configuration-interaction problem,
/// `½(E₁ + E₂) − √(¼(E₂ − E₁)² + K₁₂²)` with `E₁ = 2h₁₁ + J₁₁` and
/// `E₂ = 2h₂₂ + J₂₂`.
#[test]
fn the_h2_energy_from_the_matrices_is_the_eigenvalue() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let out = rdm::run(&ctx, &molecule.state, &Options::default()).unwrap();
    let two = out.two.as_ref().unwrap();
    let energy = rdm::energy(&out.one, two, &molecule.one_body, &molecule.two_body).unwrap();
    assert!(
        (energy - molecule.energy).abs() < 1e-12,
        "contracted {energy}, eigenvalue {}",
        molecule.energy
    );
    let e1 = 2.0 * H2_H11 + H2_J11;
    let e2 = 2.0 * H2_H22 + H2_J22;
    let closed = 0.5 * (e1 + e2) - (0.25 * (e2 - e1).powi(2) + H2_K12 * H2_K12).sqrt();
    assert!(
        (energy - closed).abs() < 1e-12,
        "contracted {energy}, closed form {closed}"
    );

    // A closed-shell singlet with two electrons.
    assert!((out.properties.particles - 2.0).abs() < 1e-13);
    assert!(out.properties.sz.abs() < 1e-13);
    assert!(out.properties.s_squared.unwrap().abs() < 1e-12);
    assert!(out.checks.violations(1e-10).is_empty());

    // Natural occupations: c₁² and c₂² per spin orbital, from the 2×2
    // eigenvector (c₁, c₂) ∝ (K₁₂, E − E₁).
    let ratio = (closed - e1) / H2_K12;
    let c1_squared = 1.0 / (1.0 + ratio * ratio);
    assert!((out.checks.max_occupation - c1_squared).abs() < 1e-12);
    assert!((out.checks.min_occupation - (1.0 - c1_squared)).abs() < 1e-12);

    // The same energy from the classical spatial layout.
    let spatial_one = readout::spatial_one(&out.one, None).unwrap();
    let spatial_two = readout::spatial_two(two).unwrap();
    let m = 2;
    let mut from_layout = 0.0;
    for p in 0..m {
        for q in 0..m {
            from_layout += molecule.one_body.get(p, q)
                * (spatial_one.alpha[q * m + p] + spatial_one.beta[q * m + p]);
        }
    }
    for (value, integral) in spatial_two.values.iter().zip(&molecule.two_body) {
        from_layout += 0.5 * integral * value;
    }
    assert!((from_layout - molecule.energy).abs() < 1e-12);
}

/// The contraction against the expectation of the Jordan–Wigner Hamiltonian
/// itself, for random integrals with the symmetry of real orbitals and a
/// random complex state: this is what fixes the index order of `Γ` against
/// the chemists'-notation integrals.
#[test]
fn the_energy_contraction_agrees_with_the_hamiltonian_expectation() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x5EED_0004);
    let (one_body, two_body) = random_integrals(&mut rng, 3);
    let hamiltonian = jordan_wigner::hamiltonian(&one_body, &two_body).unwrap();
    for electrons in [2, 3] {
        let state = random_sector_state(&mut rng, 6, electrons);
        let out = rdm::run(&ctx, &state, &Options::default()).unwrap();
        let energy =
            rdm::energy(&out.one, out.two.as_ref().unwrap(), &one_body, &two_body).unwrap();
        let direct = state.expectation_sum(&ctx, &hamiltonian).unwrap();
        assert!(direct.im.abs() < 1e-12);
        assert!(
            (energy - direct.re).abs() < 1e-12,
            "contraction {energy}, expectation {}",
            direct.re
        );
    }
    // Integrals that do not define a Hermitian operator are refused when the
    // state makes the difference visible.
    let mut skewed = one_body.clone();
    skewed.set(0, 1, one_body.get(0, 1) + 0.7);
    let state = random_sector_state(&mut rng, 6, 3);
    let out = rdm::run(&ctx, &state, &Options::default()).unwrap();
    assert!(matches!(
        rdm::energy(&out.one, out.two.as_ref().unwrap(), &skewed, &two_body),
        Err(QError::InvalidInput { .. })
    ));
    assert!(
        rdm::energy(
            &out.one,
            out.two.as_ref().unwrap(),
            &one_body,
            &two_body[1..]
        )
        .is_err()
    );
}

/// `⟨S²⟩` and `⟨S_z⟩` on states whose spin is known in closed form, and on a
/// random state against the operators built from ladder products.
#[test]
fn spin_properties_match_closed_forms_and_the_spin_operators() {
    let ctx = Ctx::new();
    let basis = |bits: usize| {
        let mut v = vec![Complex::ZERO; 16];
        v[bits] = Complex::ONE;
        v
    };
    let mix = |a: usize, b: usize, sign: f64| {
        let mut v = vec![Complex::ZERO; 16];
        v[a] = Complex::real(0.5f64.sqrt());
        v[b] = Complex::real(sign * 0.5f64.sqrt());
        v
    };
    // Qubits: 0 = 1α, 1 = 1β, 2 = 2α, 3 = 2β. With a†_0 a†_3|0⟩ = +|1001⟩
    // and a†_1 a†_2|0⟩ = +|0110⟩ (neither creation crosses an occupied
    // orbital), the singlet a†_1α a†_2β − a†_1β a†_2α is the difference of
    // the two kets and the S_z = 0 triplet is their sum.
    let cases: [(&str, Vec<Complex>, f64, f64); 5] = [
        ("closed shell", basis(0b0011), 0.0, 0.0),
        ("triplet, both α", basis(0b0101), 2.0, 1.0),
        ("triplet, both β", basis(0b1010), 2.0, -1.0),
        ("open-shell singlet", mix(0b1001, 0b0110, -1.0), 0.0, 0.0),
        ("open-shell triplet", mix(0b1001, 0b0110, 1.0), 2.0, 0.0),
    ];
    let spin_squared = rdm::spin_squared_observable(4).unwrap();
    let sz = rdm::sz_observable(4).unwrap();
    for (label, vector, expected_s2, expected_sz) in &cases {
        let state = Statevector::from_amplitudes(4, vector.clone()).unwrap();
        let out = rdm::run(&ctx, &state, &Options::default()).unwrap();
        let got = out.properties.s_squared.unwrap();
        assert!((got - expected_s2).abs() < 1e-13, "{label}: S² = {got}");
        // The same number from S² = S₋S₊ + S_z + S_z² applied to the
        // occupation basis directly, and from the operator as a Pauli sum.
        assert!(
            (direct_spin_squared(vector) - expected_s2).abs() < 1e-13,
            "{label}"
        );
        assert!((spin_squared.exact(&state).unwrap() - expected_s2).abs() < 1e-13);
        assert!((out.properties.sz - expected_sz).abs() < 1e-14, "{label}");
        assert!((sz.exact(&state).unwrap() - expected_sz).abs() < 1e-14);
    }

    let mut rng = SplitMix64::new(0x5EED_0005);
    let state = random_state(&mut rng, 6);
    let out = rdm::run(&ctx, &state, &Options::default()).unwrap();
    let number = rdm::number_observable(6).unwrap();
    assert!((out.properties.particles - number.exact(&state).unwrap()).abs() < 1e-12);
    assert!(
        (out.properties.sz - rdm::sz_observable(6).unwrap().exact(&state).unwrap()).abs() < 1e-12
    );
    let s2 = rdm::spin_squared_observable(6)
        .unwrap()
        .exact(&state)
        .unwrap();
    assert!((out.properties.s_squared.unwrap() - s2).abs() < 1e-12);
    assert!((s2 - direct_spin_squared(state.amplitudes())).abs() < 1e-12);
}

/// `⟨ψ|S²|ψ⟩` with `S² = S₋S₊ + S_z + S_z²`, each operator applied to the
/// occupation basis directly.
fn direct_spin_squared(state: &[Complex]) -> f64 {
    let n = state.len().trailing_zeros() as usize;
    let mut raised = vec![Complex::ZERO; state.len()];
    for p in 0..n / 2 {
        let step = apply_ladder(&apply_ladder(state, 2 * p + 1, false), 2 * p, true);
        for (slot, value) in raised.iter_mut().zip(step) {
            *slot += value;
        }
    }
    let lowering_raising: f64 = raised.iter().map(|z| z.norm_sqr()).sum();
    let (mut sz, mut sz2) = (0.0, 0.0);
    for (bits, amplitude) in state.iter().enumerate() {
        let mut m = 0.0;
        for j in 0..n {
            if bits >> j & 1 == 1 {
                m += if j % 2 == 0 { 0.5 } else { -0.5 };
            }
        }
        sz += m * amplitude.norm_sqr();
        sz2 += m * m * amplitude.norm_sqr();
    }
    lowering_raising + sz + sz2
}

/// The observable set, evaluated exactly, assembles into the same matrices
/// `run` computes element by element, including the spin-summed spatial
/// matrix; with imaginary parts not requested, into their real parts.
#[test]
fn the_observable_set_assembles_into_the_exact_matrices() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(0x5EED_0006);
    let state = random_sector_state(&mut rng, 6, 3);
    let out = rdm::run(&ctx, &state, &Options::default()).unwrap();
    let two = out.two.as_ref().unwrap();
    let exact = |set: &ObservableSet| -> Vec<Estimate> {
        set.observables()
            .iter()
            .map(|o: &Observable| Estimate {
                value: o.exact(&state).unwrap(),
                standard_error: 0.25,
            })
            .collect()
    };

    let request = Request {
        two_body: true,
        spatial_two_body: true,
        imaginary_parts: true,
    };
    let set = ObservableSet::new(6, &request).unwrap();
    // 21 + 15 one-body components; 120 + 105 two-body ones.
    let assembled = set.assemble(&exact(&set)).unwrap();
    assert!(!assembled.assumed_real);
    let assembled_two = assembled.two.as_ref().unwrap();
    for at in 0..36 {
        assert!((assembled.one.re[at] - out.one.re[at]).abs() < 1e-13);
        assert!((assembled.one.im[at] - out.one.im[at]).abs() < 1e-13);
    }
    for at in 0..6usize.pow(4) {
        assert!((assembled_two.re[at] - two.re[at]).abs() < 1e-13, "re {at}");
        assert!((assembled_two.im[at] - two.im[at]).abs() < 1e-13, "im {at}");
    }
    // Every entry that can be non-zero carries the standard error of the
    // component it was filled from.
    let errors = assembled.two_error.as_ref().unwrap();
    for i in 0..6 {
        for j in 0..6 {
            for k in 0..6 {
                for l in 0..6 {
                    let at = ((i * 6 + j) * 6 + k) * 6 + l;
                    let expected = if i == k || j == l { 0.0 } else { 0.25 };
                    assert!((errors.re[at] - expected).abs() < 1e-15, "{i}{j}{k}{l}");
                }
            }
        }
    }
    // The spin-summed matrix of a complex state has imaginary parts, so the
    // exact readout refuses it; the comparison is of real parts.
    let spatial = assembled.spatial_two.as_ref().unwrap();
    assert!(readout::spatial_two(two).is_err());
    let m = 3;
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    let mut expected = 0.0;
                    for sigma in 0..2 {
                        for tau in 0..2 {
                            expected += two
                                .get(2 * p + sigma, 2 * q + sigma, 2 * r + tau, 2 * s + tau)
                                .re;
                        }
                    }
                    let at = ((p * m + q) * m + r) * m + s;
                    assert!(
                        (spatial.values[at] - expected).abs() < 1e-13,
                        "{p}{q}{r}{s}"
                    );
                    assert!((spatial.errors[at] - 0.25).abs() < 1e-15);
                }
            }
        }
    }

    let real_only = ObservableSet::new(
        6,
        &Request {
            two_body: false,
            spatial_two_body: false,
            imaginary_parts: false,
        },
    )
    .unwrap();
    assert_eq!(real_only.observables().len(), 21);
    let assembled = real_only.assemble(&exact(&real_only)).unwrap();
    assert!(assembled.assumed_real && assembled.two.is_none());
    assert!(assembled.one.im.iter().all(|v| *v == 0.0));
    assert!(real_only.assemble(&[]).is_err());
}

#[test]
fn refusals_ceiling_cancellation_and_memory() {
    let ctx = Ctx::new();
    // An odd register cannot hold α/β pairs.
    let odd = Statevector::zero(&ctx, 3).unwrap();
    assert!(matches!(
        rdm::run(&ctx, &odd, &Options::default()),
        Err(QError::InvalidInput { .. })
    ));
    // The ceiling: 16 spin orbitals are accepted (one-body only, to keep the
    // test quick), 18 are not.
    let at_ceiling = Statevector::basis(&ctx, MAX_SPIN_ORBITALS, 0b1111).unwrap();
    let out = rdm::run(&ctx, &at_ceiling, &Options { two_body: false }).unwrap();
    assert!((out.properties.particles - 4.0).abs() < 1e-14);
    assert!(out.two.is_none() && out.properties.s_squared.is_none());
    let above = Statevector::zero(&ctx, MAX_SPIN_ORBITALS + 2).unwrap();
    assert!(matches!(
        rdm::run(&ctx, &above, &Options::default()),
        Err(QError::Unsupported { .. })
    ));

    // Cancellation before any work.
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        rdm::run(&cancelled, &at_ceiling, &Options::default()),
        Err(QError::Cancelled { .. })
    ));

    // The two-body workspace at the ceiling is about 13 MiB; a 2 MiB budget
    // refuses it and names the request.
    let tight = Ctx::new().with_memory_limit(2 << 20);
    assert!(matches!(
        rdm::run(&tight, &at_ceiling, &Options::default()),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(tight.memory().used(), 0, "a refusal holds nothing");
    assert!(rdm::run(&tight, &at_ceiling, &Options { two_body: false }).is_ok());
}

#[test]
fn the_matrices_are_bitwise_identical_at_one_two_and_eight_threads() {
    let mut rng = SplitMix64::new(0x5EED_0007);
    let state = random_sector_state(&mut rng, 8, 4);
    let run = |threads: usize| {
        with_threads(threads, || {
            let out = rdm::run(&Ctx::new(), &state, &Options::default()).unwrap();
            let two = out.two.unwrap();
            (
                bits(&out.one.re),
                bits(&out.one.im),
                bits(&two.re),
                bits(&two.im),
            )
        })
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
}
