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
    self, Engine, MAX_DEPTH, Meter, Options, Readout, Unitary, Word,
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
