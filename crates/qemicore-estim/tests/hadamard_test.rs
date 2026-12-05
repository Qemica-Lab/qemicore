//! The Hadamard test against independent references.
//!
//! Exact evolution is `qemicore_ops::fock::evolve_exact`; the product formula
//! is `fock::evolve_trotter`, which shares nothing with the circuit lowering
//! of `qemicore_qir::trotter`; Chebyshev moments are the three-term
//! recurrence applied with `PauliSum::apply`; the closed form of the
//! transverse-field Ising ring checks the spectrum itself. Sampled tests fix
//! their seeds and state the probability of a false alarm.

mod eft_support;
mod support;

use eft_support::{
    apply_string, chebyshev_vectors, exact_signal, inner, ising_ring, ising_ring_ground_energy,
    random_hermitian, random_real_state,
};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_estim::exact::Spectrum;
use qemicore_estim::hadamard_test::{
    self, Engine, MAX_DEPTH, Meter, Options, Quadrature, Readout, Unitary, Word,
};
use qemicore_estim::solver::System;
use qemicore_ops::fock::{self, Order};
use qemicore_ops::{Complex, Pauli, PauliString, PauliSum};
use qemicore_qir::{trotter, unitary};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::Statevector;
use support::{h2, random_state, with_threads};

fn close(a: Complex, b: Complex, tolerance: f64) -> bool {
    (a - b).abs() < tolerance
}

/// The spectrum this crate computes satisfies the eigen-equation under
/// `PauliSum::apply`, for a real and for a complex Hamiltonian, and its
/// lowest value is the closed-form ground energy of the Ising ring.
#[test]
fn the_exact_spectrum_is_an_eigendecomposition() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(41);
    let ring = ising_ring(6, 1.0, 0.7);
    let spectrum = Spectrum::new(&ctx, &ring).unwrap();
    assert!((spectrum.energies()[0] - ising_ring_ground_energy(6, 1.0, 0.7)).abs() < 1e-10);
    for h in [
        ring,
        random_hermitian(&mut rng, 3, 12),
        h2(&ctx).hamiltonian,
    ] {
        let spectrum = Spectrum::new(&ctx, &h).unwrap();
        let dim = 1usize << h.qubits();
        let mut trace = 0.0;
        for k in 0..dim {
            let vector = spectrum.vectors().column(k);
            let image = h.apply(vector).unwrap();
            let residual: f64 = image
                .iter()
                .zip(vector)
                .map(|(a, b)| (*a - b.scale(spectrum.energies()[k])).norm_sqr())
                .sum::<f64>()
                .sqrt();
            assert!(residual < 1e-10, "eigenpair {k}: residual {residual:e}");
            assert!((inner(vector, vector).re - 1.0).abs() < 1e-12);
            trace += spectrum.energies()[k];
        }
        // The trace is the identity coefficient times the dimension.
        let offset = h.coefficient(&PauliString::IDENTITY).re;
        assert!((trace - offset * dim as f64).abs() < 1e-9);
    }
}

/// Oracle mode is `⟨ψ|e^{-iHkτ}|ψ⟩` and `⟨U^jψ|P|U^kψ⟩` as
/// `fock::evolve_exact` gives them.
#[test]
fn the_oracle_is_exact_evolution() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(3);
    let ring = ising_ring(4, 1.0, 0.6);
    for (h, state) in [
        (h2(&ctx).hamiltonian, random_real_state(&mut rng, 4)),
        (ring, random_state(&mut rng, 4)),
    ] {
        let system = System::with_spectrum(&ctx, &h, &state).unwrap();
        let engine = Engine::new(&ctx, &system, Unitary::Exact { time: 0.37 }).unwrap();
        for k in [0u64, 1, 4, 9] {
            let got = engine.amplitude(&ctx, &Word::power(k)).unwrap();
            let want = exact_signal(&ctx, &h, &state, 0.37 * k as f64);
            assert!(close(got, want, 1e-12), "power {k}: {got:?} vs {want:?}");
        }
        let string = PauliString {
            x: 0b0110,
            z: 0b0011,
        };
        let word = Word {
            power: 3,
            pauli: Some(string),
            back: 2,
        };
        let right = fock::evolve_exact(&ctx, &h, state.amplitudes(), 3.0 * 0.37).unwrap();
        let left = fock::evolve_exact(&ctx, &h, state.amplitudes(), 2.0 * 0.37).unwrap();
        let want = inner(&left, &apply_string(4, string, &right));
        assert!(close(engine.amplitude(&ctx, &word).unwrap(), want, 1e-12));
        let series = engine.series(&ctx, 5).unwrap();
        assert!(close(series[0], Complex::ONE, 1e-12));
        assert!(close(
            series[5],
            exact_signal(&ctx, &h, &state, 5.0 * 0.37),
            1e-12
        ));
    }
}

/// The controlled product-formula circuit, simulated gate by gate, gives
/// `⟨ψ|S^k|ψ⟩` for the formula `S` as `fock::evolve_trotter` applies it —
/// to 1e-10, with no sampling — and the same for words with a Pauli string
/// and a backward run.
#[test]
fn the_circuit_agrees_with_the_product_formula_to_rounding() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(8);
    let molecule = h2(&ctx);
    let cases = [
        (molecule.hamiltonian.clone(), random_real_state(&mut rng, 4)),
        (ising_ring(4, 1.0, 0.8), random_state(&mut rng, 4)),
        (random_hermitian(&mut rng, 3, 9), random_state(&mut rng, 3)),
    ];
    for (h, state) in &cases {
        let n = h.qubits();
        let system = System::new(h, state).unwrap();
        for (order, reference) in [(1, Order::First), (2, Order::Second)] {
            let unitary = Unitary::Trotter {
                time: 0.3,
                order,
                steps: 2,
            };
            let engine = Engine::new(&ctx, &system, unitary).unwrap();
            assert_eq!(engine.register(), Some(n + 1));
            let power = |k: u64| {
                let mut psi = state.amplitudes().to_vec();
                for _ in 0..k {
                    psi = fock::evolve_trotter(h, &psi, 0.3, 2, reference).unwrap();
                }
                psi
            };
            for k in [0u64, 1, 3] {
                let got = engine.amplitude(&ctx, &Word::power(k)).unwrap();
                let want = inner(state.amplitudes(), &power(k));
                assert!(close(got, want, 1e-10), "order {order} power {k}");
            }
            let series = engine.series(&ctx, 3).unwrap();
            assert!(close(
                series[3],
                inner(state.amplitudes(), &power(3)),
                1e-10
            ));
            let string = PauliString { x: 0b101, z: 0b110 };
            let word = Word {
                power: 2,
                pauli: Some(string),
                back: 1,
            };
            let want = inner(&power(1), &apply_string(n, string, &power(2)));
            assert!(close(engine.amplitude(&ctx, &word).unwrap(), want, 1e-10));
        }
    }
}

/// The reported product-formula term is the Frobenius distance between the
/// circuit `qemicore_qir::trotter::run` lowers and exact evolution, it
/// bounds the measured deviation of every signal value, and it falls with
/// the step count at the order of the formula.
#[test]
fn the_trotter_term_is_the_measured_error_of_the_lowered_circuit() {
    let ctx = Ctx::new();
    let h = ising_ring(4, 1.0, 0.9);
    let mut rng = SplitMix64::new(77);
    let state = random_state(&mut rng, 4);
    let system = System::with_spectrum(&ctx, &h, &state).unwrap();
    let time = 0.4;
    let independent = |order: u32, steps: u32| {
        let lowered = trotter::run(&ctx, &h, time, trotter::Options { order, steps }).unwrap();
        let matrix = unitary::matrix(&ctx, &lowered.circuit).unwrap();
        let mut total = 0.0;
        for column in 0..16 {
            let mut basis = vec![Complex::ZERO; 16];
            basis[column] = Complex::ONE;
            let exact = fock::evolve_exact(&ctx, &h, &basis, time).unwrap();
            for (row, amplitude) in exact.iter().enumerate() {
                total += (matrix.get(row, column) - *amplitude).norm_sqr();
            }
        }
        total.sqrt()
    };
    for order in [1u32, 2, 4] {
        let mut distances = Vec::new();
        for steps in [1u32, 2, 4] {
            let unitary = Unitary::Trotter { time, order, steps };
            let engine = Engine::new(&ctx, &system, unitary).unwrap();
            let term = engine.trotter_term(&ctx).unwrap().unwrap();
            let want = independent(order, steps);
            assert!((term.unitary_distance - want).abs() < 1e-10 * want.max(1.0));
            assert!(
                (term.energy_bound - 2.0 * (want / 2.0).asin() / time).abs() < 1e-9,
                "the energy bound is the chord of the distance"
            );
            for k in [1u64, 2, 5] {
                let out = hadamard_test::run(
                    &ctx,
                    &system,
                    unitary,
                    &Word::power(k),
                    &Options::default(),
                )
                .unwrap();
                let deviation = out.trotter_deviation.unwrap();
                let exact = exact_signal(&ctx, &h, &state, time * k as f64);
                assert!((deviation - (out.analytic - exact).abs()).abs() < 1e-11);
                // |⟨ψ|S^k − U^k|ψ⟩| ≤ k ‖S − U‖ ≤ k ‖S − U‖_F.
                assert!(deviation <= k as f64 * term.unitary_distance + 1e-12);
            }
            distances.push(term.unitary_distance);
        }
        // Halving the step divides the error by 2^order, asymptotically;
        // these steps are small enough for the ratio to sit within 30 %.
        for pair in distances.windows(2) {
            let ratio = pair[0] / pair[1];
            let ideal = f64::from(2u32.pow(order));
            assert!(
                ratio > 0.7 * ideal && ratio < 1.3 * ideal,
                "order {order}: ratio {ratio} against {ideal}"
            );
        }
    }
    // The exact unitary and the walk carry no product-formula term.
    for unitary in [Unitary::Exact { time }, Unitary::Walk] {
        let engine = Engine::new(&ctx, &system, unitary).unwrap();
        assert!(engine.trotter_term(&ctx).unwrap().is_none());
        let out = engine
            .test(&ctx, &Word::power(1), &Options::default())
            .unwrap();
        assert!(out.trotter_deviation.is_none());
    }
}

/// The circuit the engine writes out is the circuit it simulates: run from
/// `|ψ⟩` on the system qubits and zero elsewhere, the ancilla reads `1` with
/// probability `(1 − Re⟨V⟩)/2` or `(1 − Im⟨V⟩)/2` before its measurement, to
/// 1e-12, for a product formula and for the walk, with a Pauli string and a
/// backward run in the word. The oracle has no circuit.
#[test]
fn the_written_circuit_reads_the_amplitude_the_engine_reports() {
    let ctx = Ctx::new();
    let h2 = h2(&ctx);
    let system = System::with_spectrum(&ctx, &h2.hamiltonian, &h2.state).unwrap();
    let string = PauliString::single(1, Pauli::Y);
    let words = [
        Word::power(1),
        Word::power(3),
        Word {
            power: 2,
            pauli: Some(string),
            back: 1,
        },
    ];
    let trotter = Unitary::Trotter {
        time: 0.4,
        order: 2,
        steps: 2,
    };
    for unitary in [trotter, Unitary::Walk] {
        let engine = Engine::new(&ctx, &system, unitary).unwrap();
        let register = engine.register().unwrap();
        let ancilla = engine.ancilla().unwrap();
        for word in &words {
            let want = engine.amplitude(&ctx, word).unwrap();
            for (quadrature, part) in [
                (Quadrature::Real, want.re),
                (Quadrature::Imaginary, want.im),
            ] {
                let circuit = engine.circuit(word, quadrature).unwrap();
                assert_eq!(circuit.qubits(), register);
                assert_eq!(circuit.clbits(), 1);
                // Everything but the closing measurement, as one unitary.
                let (last, body) = circuit.instructions().split_last().unwrap();
                assert_eq!(
                    *last,
                    qemicore_qir::circuit::Instruction::Measure {
                        qubit: ancilla,
                        clbit: 0
                    }
                );
                let mut unitary_part = qemicore_qir::Circuit::new(register, 0).unwrap();
                for instruction in body {
                    let qemicore_qir::circuit::Instruction::Gate {
                        gate,
                        qubits,
                        condition: None,
                    } = instruction
                    else {
                        panic!("the body of the test is unconditioned gates");
                    };
                    unitary_part.gate(*gate, qubits).unwrap();
                }
                let mut padded = vec![Complex::ZERO; 1usize << register];
                padded[..16].copy_from_slice(h2.state.amplitudes());
                let start = Statevector::from_amplitudes(register, padded).unwrap();
                let end = qemicore_sim::statevector::evolve(
                    &ctx,
                    start,
                    &unitary_part,
                    &qemicore_sim::statevector::Options::default(),
                )
                .unwrap();
                let one = end.state.probability_one(ancilla).unwrap();
                assert!(
                    (2.0f64.mul_add(-one, 1.0) - part).abs() < 1e-12,
                    "{unitary:?} {word:?} {quadrature:?}"
                );
            }
        }
    }
    let oracle = Engine::new(&ctx, &system, Unitary::Exact { time: 0.4 }).unwrap();
    assert!(matches!(
        oracle.circuit(&Word::power(1), Quadrature::Real),
        Err(QError::Unsupported { .. })
    ));
    assert!(oracle.ancilla().is_none());
    // A word too long to write out is refused, not truncated.
    let engine = Engine::new(&ctx, &system, trotter).unwrap();
    assert!(matches!(
        engine.circuit(&Word::power(MAX_DEPTH), Quadrature::Real),
        Err(QError::Unsupported { .. })
    ));
}

/// Walk powers are Chebyshev moments: `⟨L,ψ|W^k|L,ψ⟩ = ⟨ψ|T_k(H/λ)|ψ⟩`
/// with `λ` the coefficient one-norm, to 1e-10, and the imaginary
/// quadrature vanishes.
#[test]
fn walk_powers_are_chebyshev_moments() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(19);
    let cases = [
        (h2(&ctx).hamiltonian, random_real_state(&mut rng, 4)),
        (ising_ring(3, 1.0, 0.5), random_state(&mut rng, 3)),
        (random_hermitian(&mut rng, 2, 5), random_state(&mut rng, 2)),
    ];
    for (h, state) in &cases {
        let system = System::new(h, state).unwrap();
        let engine = Engine::new(&ctx, &system, Unitary::Walk).unwrap();
        let lambda = h.one_norm();
        assert!((engine.normalisation().unwrap() - lambda).abs() < 1e-13);
        let vectors = chebyshev_vectors(h, lambda, state.amplitudes(), 6);
        let series = engine.series(&ctx, 6).unwrap();
        for (k, vector) in vectors.iter().enumerate() {
            let want = inner(state.amplitudes(), vector);
            assert!(want.im.abs() < 1e-12);
            assert!(close(series[k], want, 1e-10), "moment {k}: {:?}", series[k]);
            let direct = engine.amplitude(&ctx, &Word::power(k as u64)).unwrap();
            assert!(close(direct, want, 1e-10));
        }
    }
}

/// The amplitude the engine reports — from the states the base unitary
/// reaches without its control — is the one the ancilla of the test's own
/// circuit reads when every gate of that circuit is applied, for a product
/// formula and for the walk, for powers, for words with a string and a way
/// back, asked for in an order that is not ascending.
#[test]
fn the_shared_states_read_what_the_circuit_of_each_word_reads() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(23);
    let molecule = h2(&ctx);
    let cases = [
        (molecule.hamiltonian.clone(), random_real_state(&mut rng, 4)),
        (ising_ring(4, 1.0, 0.8), random_state(&mut rng, 4)),
        (random_hermitian(&mut rng, 3, 9), random_state(&mut rng, 3)),
    ];
    let trotter = |order| Unitary::Trotter {
        time: 0.37,
        order,
        steps: 2,
    };
    for (h, state) in &cases {
        let system = System::new(h, state).unwrap();
        for unitary in [trotter(1), trotter(2), Unitary::Walk] {
            let engine = Engine::new(&ctx, &system, unitary).unwrap();
            let string = PauliString { x: 0b101, z: 0b110 };
            let words = [
                Word::power(5),
                Word::power(0),
                Word::power(2),
                Word {
                    power: 3,
                    pauli: Some(string),
                    back: 1,
                },
                Word {
                    power: 0,
                    pauli: Some(string),
                    back: 4,
                },
                Word {
                    power: 2,
                    pauli: Some(PauliString { x: 0b010, z: 0 }),
                    back: 2,
                },
                Word::power(70),
                Word::power(68),
                Word::power(71),
            ];
            for word in &words {
                let shared = engine.amplitude(&ctx, word).unwrap();
                let circuit = engine
                    .simulated_amplitude(&ctx, word)
                    .unwrap()
                    .expect("a circuit unitary");
                assert!(
                    close(shared, circuit, 1e-11),
                    "{unitary:?} {word:?}: {shared:?} against {circuit:?}"
                );
                // A state kept is the state computed: asked again, the same bits.
                let again = engine.amplitude(&ctx, word).unwrap();
                assert_eq!(again.re.to_bits(), shared.re.to_bits());
                assert_eq!(again.im.to_bits(), shared.im.to_bits());
            }
            // And the same bits from an engine asked in another order.
            let fresh = Engine::new(&ctx, &system, unitary).unwrap();
            for word in words.iter().rev() {
                let first = engine.amplitude(&ctx, word).unwrap();
                let other = fresh.amplitude(&ctx, word).unwrap();
                assert_eq!(
                    first.re.to_bits(),
                    other.re.to_bits(),
                    "{unitary:?} {word:?}"
                );
                assert_eq!(
                    first.im.to_bits(),
                    other.im.to_bits(),
                    "{unitary:?} {word:?}"
                );
            }
        }
        // The oracle has no circuit.
        let exact = System::with_spectrum(&ctx, h, state).unwrap();
        let oracle = Engine::new(&ctx, &exact, Unitary::Exact { time: 0.37 }).unwrap();
        assert!(
            oracle
                .simulated_amplitude(&ctx, &Word::power(1))
                .unwrap()
                .is_none()
        );
    }
}

/// The spectrum of the sector a state lies in says of that state what the
/// whole spectrum says: its levels, its evolution, its ground energy and
/// overlap; and the oracle built on it reads the same amplitudes. A
/// Hamiltonian that leaves the sector and a state outside it are refused.
#[test]
fn the_sector_spectrum_is_the_whole_spectrum_on_its_sector() {
    use qemicore_estim::exact::{sector_dimension, sector_of};
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let h = &molecule.hamiltonian;
    // One α and one β electron in two orbitals: qubits 0 and 2 are α.
    let hf = Statevector::basis(&ctx, 4, 0b0011).unwrap();
    for state in [&hf, &molecule.state] {
        let amplitudes = state.amplitudes();
        assert_eq!(sector_of(4, amplitudes), Some((1, 1)));
        assert_eq!(sector_dimension(4, 1, 1), 4);
        let whole = Spectrum::new(&ctx, h).unwrap();
        let sector = Spectrum::in_sector(&ctx, h, 1, 1).unwrap();
        assert_eq!(sector.energies().len(), 4);
        assert_eq!(sector.sector().map(<[usize]>::len), Some(4));
        assert!(whole.sector().is_none());
        let (a, b) = (
            whole.classical(amplitudes).unwrap(),
            sector.classical(amplitudes).unwrap(),
        );
        assert_eq!((a.dimension, b.dimension), (16, 4));
        assert!((a.ground_energy - b.ground_energy).abs() < 1e-12);
        assert!((a.overlap - b.overlap).abs() < 1e-12);
        // The sector's lowest level is its own: here the molecule's ground
        // state, which the whole operator undercuts in no other sector of
        // this dump only by accident, so it is compared with the reference.
        assert!((b.lowest_eigenvalue - molecule.energy).abs() < 1e-10);
        let (la, lb) = (
            whole.levels(amplitudes).unwrap(),
            sector.levels(amplitudes).unwrap(),
        );
        assert_eq!(la.len(), lb.len());
        for (x, y) in la.iter().zip(&lb) {
            assert!((x.energy - y.energy).abs() < 1e-12 && (x.weight - y.weight).abs() < 1e-12);
        }
        for time in [0.0, 0.4, 7.5] {
            let (x, y) = (
                whole.evolve(amplitudes, time).unwrap(),
                sector.evolve(amplitudes, time).unwrap(),
            );
            let distance: f64 = x.iter().zip(&y).map(|(p, q)| (*p - *q).norm_sqr()).sum();
            assert!(distance.sqrt() < 1e-12, "t = {time}: {distance:e}");
        }
        // The oracle on either: powers, and a word with a string that
        // leaves the sector on the way.
        let full = System::with_spectrum(&ctx, h, state).unwrap();
        let narrow = System::with_sector_spectrum(&ctx, h, state).unwrap();
        assert!(narrow.spectrum().is_some_and(|s| s.sector().is_some()));
        let unitary = Unitary::Exact { time: 0.6 };
        let (wide_engine, narrow_engine) = (
            Engine::new(&ctx, &full, unitary).unwrap(),
            Engine::new(&ctx, &narrow, unitary).unwrap(),
        );
        for word in [
            Word::power(3),
            Word {
                power: 2,
                pauli: Some(PauliString {
                    x: 0b0101,
                    z: 0b0010,
                }),
                back: 1,
            },
        ] {
            let (x, y) = (
                wide_engine.amplitude(&ctx, &word).unwrap(),
                narrow_engine.amplitude(&ctx, &word).unwrap(),
            );
            assert!(close(x, y, 1e-12), "{word:?}: {x:?} against {y:?}");
        }
    }
    // A state of two sectors has none, and the system is built without.
    let mut mixed = vec![Complex::ZERO; 16];
    mixed[0b0011] = Complex::real(0.6);
    mixed[0b0001] = Complex::real(0.8);
    let mixed = Statevector::from_amplitudes(4, mixed).unwrap();
    assert_eq!(sector_of(4, mixed.amplitudes()), None);
    assert!(
        System::with_sector_spectrum(&ctx, h, &mixed)
            .unwrap()
            .spectrum()
            .is_none()
    );
    // A state outside the sector of a sector spectrum is refused by it.
    let sector = Spectrum::in_sector(&ctx, h, 1, 1).unwrap();
    assert!(matches!(
        sector.levels(mixed.amplitudes()).unwrap_err(),
        QError::InvalidInput { .. }
    ));
    // The Ising ring flips one qubit at a time: no sector is conserved.
    let ring = ising_ring(4, 1.0, 0.7);
    assert!(matches!(
        Spectrum::in_sector(&ctx, &ring, 1, 1).unwrap_err(),
        QError::Unsupported { .. }
    ));
    assert!(
        System::with_sector_spectrum(&ctx, &ring, &hf)
            .unwrap()
            .spectrum()
            .is_none()
    );
    // A sector with no state, and one too large to hold.
    assert!(matches!(
        Spectrum::in_sector(&ctx, h, 3, 0).unwrap_err(),
        QError::Unsupported { .. }
    ));
    assert!(sector_dimension(20, 5, 5) > qemicore_estim::exact::MAX_SECTOR_DIMENSION as u128);
}

/// Sampled means lie within five standard errors of the analytic value at
/// three shot counts, the reported standard error is the binomial one, and
/// the error falls as `1/√N`.
///
/// Each of the twelve comparisons fails with probability about 6e-7 under
/// the normal approximation; the seeds are fixed, so the test is
/// deterministic.
#[test]
fn sampled_tests_have_binomial_statistics() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let mut rng = SplitMix64::new(5);
    let state = random_real_state(&mut rng, 4);
    let system = System::with_spectrum(&ctx, &molecule.hamiltonian, &state).unwrap();
    let trotter = Unitary::Trotter {
        time: 0.8,
        order: 2,
        steps: 1,
    };
    for unitary in [Unitary::Exact { time: 0.8 }, trotter] {
        let mut errors = Vec::new();
        for (index, shots) in [100usize, 10_000, 1_000_000].into_iter().enumerate() {
            let options = Options {
                readout: Readout::Sampled { shots },
                seed: Some(1000 + index as u64),
            };
            let out =
                hadamard_test::run(&ctx, &system, unitary, &Word::power(2), &options).unwrap();
            let n = shots as f64;
            for (value, mu, variance, error) in [
                (
                    out.value.re,
                    out.analytic.re,
                    out.single_shot_variance[0],
                    out.standard_error[0],
                ),
                (
                    out.value.im,
                    out.analytic.im,
                    out.single_shot_variance[1],
                    out.standard_error[1],
                ),
            ] {
                assert!((variance - (1.0 - mu * mu)).abs() < 1e-12);
                let sigma = (variance / n).sqrt();
                assert!((value - mu).abs() < 5.0 * sigma, "{shots} shots");
                assert!((error - ((1.0 - value * value) / n).sqrt()).abs() < 1e-12);
            }
            // Two circuits, `shots` each, of depth two.
            assert_eq!(out.cost.circuits, 2);
            assert_eq!(out.cost.repetitions, 2 * shots as u64);
            assert_eq!(out.cost.max_depth, 2);
            assert!((out.cost.max_evolution_time - 1.6).abs() < 1e-12);
            assert!((out.cost.total_evolution_time - 3.2 * n).abs() < 1e-6 * n);
            errors.push((out.value - out.analytic).abs());
            // The same seed reproduces the sample bit for bit.
            let again =
                hadamard_test::run(&ctx, &system, unitary, &Word::power(2), &options).unwrap();
            assert_eq!(out.value, again.value);
        }
        // 1/√N: a hundredfold more shots, about a tenfold smaller error; the
        // two-quadrature error at 10⁶ shots is below 5σ√2 ≈ 0.0071.
        assert!(errors[2] < 0.0071, "{errors:?}");
        assert!(errors[2] < errors[0], "{errors:?}");
    }
    // A meter gives every measurement its own stream.
    let engine = Engine::new(&ctx, &system, Unitary::Exact { time: 0.8 }).unwrap();
    let mut meter = Meter::new(&ctx, &engine, Some(9));
    let readout = Readout::Sampled { shots: 64 };
    let first = meter.read(&ctx, &Word::power(1), readout).unwrap();
    let second = meter.read(&ctx, &Word::power(1), readout).unwrap();
    assert_ne!(first.value, second.value);
    assert_eq!(meter.cost().repetitions, 256);
}

#[test]
fn refusals_ceilings_cancellation_and_memory() {
    let ctx = Ctx::new();
    let molecule = h2(&ctx);
    let state = molecule.state.clone();
    let h = &molecule.hamiltonian;
    let bare = System::new(h, &state).unwrap();
    let full = System::with_spectrum(&ctx, h, &state).unwrap();
    // The oracle needs the spectrum.
    assert!(matches!(
        Engine::new(&ctx, &bare, Unitary::Exact { time: 1.0 }),
        Err(QError::Unsupported { .. })
    ));
    // Times that give no signal, and formulas qir refuses.
    for time in [0.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            Engine::new(&ctx, &full, Unitary::Exact { time }),
            Err(QError::InvalidInput { .. })
        ));
    }
    for (order, steps) in [(3, 1), (2, 0)] {
        let unitary = Unitary::Trotter {
            time: 1.0,
            order,
            steps,
        };
        assert!(matches!(
            Engine::new(&ctx, &bare, unitary),
            Err(QError::InvalidInput { .. })
        ));
    }
    let engine = Engine::new(&ctx, &full, Unitary::Exact { time: 1.0 }).unwrap();
    assert!(matches!(
        engine.amplitude(&ctx, &Word::power(MAX_DEPTH + 1)),
        Err(QError::Unsupported { .. })
    ));
    let outside = Word {
        power: 1,
        pauli: Some(PauliString::single(4, Pauli::Z)),
        back: 0,
    };
    assert!(matches!(
        engine.amplitude(&ctx, &outside),
        Err(QError::InvalidInput { .. })
    ));
    let none = Options {
        readout: Readout::Sampled { shots: 0 },
        seed: Some(1),
    };
    assert!(matches!(
        engine.test(&ctx, &Word::power(1), &none),
        Err(QError::InvalidInput { .. })
    ));
    // A mismatched state and a non-Hermitian operator.
    let small = Statevector::zero(&ctx, 3).unwrap();
    assert!(System::new(h, &small).is_err());
    let mut skew = PauliSum::new(4).unwrap();
    skew.add(PauliString::single(0, Pauli::X), Complex::I);
    assert!(System::new(&skew, &state).is_err());
    // The spectrum stops at ten qubits, the register at twenty.
    let mut wide = PauliSum::new(11).unwrap();
    wide.add(PauliString::single(0, Pauli::Z), Complex::ONE);
    let wide_state = Statevector::zero(&ctx, 11).unwrap();
    assert!(matches!(
        System::with_spectrum(&ctx, &wide, &wide_state),
        Err(QError::Unsupported { .. })
    ));
    let mut widest = PauliSum::new(20).unwrap();
    widest.add(PauliString::single(0, Pauli::Z), Complex::ONE);
    let widest_state = Statevector::zero(&ctx, 20).unwrap();
    let widest_system = System::new(&widest, &widest_state).unwrap();
    let step = Unitary::Trotter {
        time: 1.0,
        order: 1,
        steps: 1,
    };
    assert!(matches!(
        Engine::new(&ctx, &widest_system, step),
        Err(QError::Unsupported { .. })
    ));
    // Cancellation.
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        Engine::new(&cancelled, &full, Unitary::Exact { time: 1.0 }),
        Err(QError::Cancelled { .. })
    ));
    assert!(matches!(
        engine.amplitude(&cancelled, &Word::power(1)),
        Err(QError::Cancelled { .. })
    ));
    // Memory: a fifteen-qubit register is half a mebibyte a copy, and the
    // engine holds two while it builds and three while it runs.
    let mut medium = PauliSum::new(14).unwrap();
    medium.add(PauliString::single(0, Pauli::X), Complex::ONE);
    let medium_state = Statevector::zero(&ctx, 14).unwrap();
    let medium_system = System::new(&medium, &medium_state).unwrap();
    let tight = Ctx::new().with_memory_limit(1 << 19);
    assert!(matches!(
        Engine::new(&tight, &medium_system, step),
        Err(QError::MemoryExceeded { .. })
    ));
    let roomy = Ctx::new().with_memory_limit(64 << 20);
    let engine = Engine::new(&roomy, &medium_system, step).unwrap();
    // e^{-iX}|0⟩ has ⟨0|e^{-iX}|0⟩ = cos 1.
    let value = engine.amplitude(&roomy, &Word::power(1)).unwrap();
    assert!(close(value, Complex::real(1.0f64.cos()), 1e-12));
    assert_eq!(roomy.memory().used(), 0);
}

/// This crate's new modules run serially; the simulator beneath them goes
/// parallel at sixteen qubits. A sixteen-qubit register — fifteen system
/// qubits and the ancilla — gives the same bits on one, two and eight
/// threads, analytic and sampled.
#[test]
fn results_are_bitwise_identical_at_one_two_and_eight_threads() {
    let mut h = PauliSum::new(15).unwrap();
    h.add(PauliString::single(0, Pauli::X), Complex::real(0.7));
    h.add(PauliString::single(14, Pauli::Z), Complex::real(-0.4));
    h.add(PauliString { x: 0b11, z: 0b10 }, Complex::real(0.3));
    h.add(
        PauliString {
            x: 1 << 7,
            z: 1 << 13,
        },
        Complex::real(0.25),
    );
    let run = || {
        let ctx = Ctx::new();
        let mut rng = SplitMix64::new(99);
        let state = random_state(&mut rng, 15);
        let system = System::new(&h, &state).unwrap();
        let unitary = Unitary::Trotter {
            time: 0.6,
            order: 2,
            steps: 1,
        };
        let options = Options {
            readout: Readout::Sampled { shots: 2000 },
            seed: Some(3),
        };
        let out = hadamard_test::run(&ctx, &system, unitary, &Word::power(2), &options).unwrap();
        [
            out.analytic.re.to_bits(),
            out.analytic.im.to_bits(),
            out.value.re.to_bits(),
            out.value.im.to_bits(),
        ]
    };
    let one = with_threads(1, run);
    assert_eq!(one, with_threads(2, run));
    assert_eq!(one, with_threads(8, run));
}
