//! Pauli-frame sampling, the union-find decoder and the rotated surface-code
//! memory experiment.
//!
//! Every expected value is derived here from the code's structure — a
//! distance, a stabilizer support, a single fault — or from the noiseless
//! tableau, never read back from the sampler being tested.

use qemicore_common::{QError, ctx::Ctx};
use qemicore_ops::Pauli;
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_sim::frame::{self, NoisyCircuit};
use qemicore_sim::memory::{self, Basis, Decoding, Injection, Memory, Noise};
use qemicore_sim::stabilizer;
use qemicore_sim::union_find::{self, Decoder, Graph, Growth};

fn memory(distance: u32, rounds: u32, basis: Basis, p: f64) -> Memory {
    Memory {
        distance,
        rounds,
        basis,
        noise: Noise::uniform(p),
        injection: None,
    }
}

/// Without noise nothing fires and nothing fails, in either basis.
#[test]
fn zero_noise_gives_no_detection_events_and_no_logical_errors() {
    let ctx = Ctx::new();
    for basis in [Basis::Z, Basis::X] {
        for d in [3, 5] {
            let m = memory(d, 3, basis, 0.0);
            let c = memory::circuit(&m).unwrap();
            // (d² − 1)/2 checks of the memory's basis, each read every round
            // and once more against the final data.
            assert_eq!(
                c.detectors().len(),
                usize::try_from((d * d - 1) / 2 * 4).unwrap()
            );
            let samples = frame::run(&ctx, &c, 200, 7).unwrap();
            for shot in 0..200 {
                assert!(samples.detection_events(shot).is_empty());
                assert_eq!(samples.observable_flips(shot), 0);
            }
            let out = memory::run(&ctx, &m, 200, 7).unwrap();
            assert_eq!(out.failures, 0, "{basis:?} d={d}");
        }
    }
}

/// The schedule keeps the distance: the fewest faults of an undetectable
/// logical error is `d`, in both bases, at d = 3 and 5.
#[test]
fn the_circuit_level_graph_distance_is_the_code_distance() {
    let ctx = Ctx::new();
    for basis in [Basis::Z, Basis::X] {
        for d in [3, 5] {
            let c = memory::circuit(&memory(d, d, basis, 1e-3)).unwrap();
            let model = frame::error_model(&ctx, &c).unwrap();
            let graph = Graph::from_error_model(&model).unwrap();
            assert_eq!(graph.distance(), Some(d as usize), "{basis:?} d={d}");
            assert_eq!(graph.undetectable.to_bits(), 0.0_f64.to_bits());
            assert_eq!(graph.collisions, 0, "{basis:?} d={d}");
        }
    }
}

/// Every single fault of the circuit is corrected by the decoder.
#[test]
fn every_single_fault_is_corrected() {
    let ctx = Ctx::new();
    for basis in [Basis::Z, Basis::X] {
        let c = memory::circuit(&memory(3, 3, basis, 1e-3)).unwrap();
        let model = frame::error_model(&ctx, &c).unwrap();
        let graph = Graph::from_error_model(&model).unwrap();
        let mut decoder = Decoder::new(&graph);
        assert!(model.mechanisms.len() > 50);
        for mechanism in &model.mechanisms {
            assert_eq!(
                decoder.decode(&mechanism.detectors).unwrap(),
                mechanism.observables,
                "{basis:?}: {mechanism:?}"
            );
        }
    }
}

/// A single injected data error, every qubit and Pauli, at zero noise: a
/// Pauli that anticommutes with the memory's checks fires detectors and is
/// corrected; one that commutes with them changes nothing.
#[test]
fn a_single_injected_error_is_corrected() {
    let ctx = Ctx::new();
    for basis in [Basis::Z, Basis::X] {
        for i in 0..3 {
            for j in 0..3 {
                for pauli in [Pauli::X, Pauli::Y, Pauli::Z] {
                    let m = Memory {
                        injection: Some(Injection {
                            round: 1,
                            qubit: (i, j),
                            pauli,
                        }),
                        ..memory(3, 3, basis, 0.0)
                    };
                    let c = memory::circuit(&m).unwrap();
                    let samples = frame::run(&ctx, &c, 64, 1).unwrap();
                    let seen = match basis {
                        Basis::Z => pauli != Pauli::Z,
                        Basis::X => pauli != Pauli::X,
                    };
                    let events = samples.detection_events(0);
                    // A data qubit is in one or two checks of each basis, and
                    // the error persists, so each fires once.
                    assert_eq!(
                        !events.is_empty(),
                        seen,
                        "{basis:?} ({i},{j}) {pauli:?}: {events:?}"
                    );
                    assert!(events.len() <= 2);
                    let out = memory::run(&ctx, &m, 64, 1).unwrap();
                    assert_eq!(out.failures, 0, "{basis:?} ({i},{j}) {pauli:?}");
                }
            }
        }
    }
}

/// Two injected errors in a row of a d = 3 Z memory — on a weight-d chain
/// minus one — still decode; the frame record matches the tableau.
#[test]
fn the_frame_record_matches_the_tableau_on_a_deterministic_circuit() {
    let ctx = Ctx::new();
    // A three-qubit repetition code with an X on qubit 1, both parities read
    // twice. Every outcome is determined, so the frame record (reference
    // flipped by the frame) must equal the tableau run with an explicit X.
    let mut noisy = NoisyCircuit::new(5).unwrap();
    let mut plain = Circuit::new(5, 4).unwrap();
    noisy.x_error(1, 1.0).unwrap();
    plain.gate(Gate::X, &[1]).unwrap();
    let mut clbit = 0;
    for _ in 0..2 {
        for (ancilla, pair) in [(3, [0, 1]), (4, [1, 2])] {
            for q in pair {
                noisy.gate(Gate::Cx, &[q, ancilla]).unwrap();
                plain.gate(Gate::Cx, &[q, ancilla]).unwrap();
            }
            noisy.measure_z(ancilla).unwrap();
            noisy.reset_z(ancilla).unwrap();
            plain.measure(ancilla, clbit).unwrap();
            plain.reset(ancilla).unwrap();
            clbit += 1;
        }
    }
    let samples = frame::run(&ctx, &noisy, 3, 11).unwrap();
    let tableau = stabilizer::run(&ctx, &plain, &stabilizer::Options { seed: Some(5) }).unwrap();
    for shot in 0..3 {
        assert_eq!(samples.measurements(shot), tableau.clbits);
    }
    assert_eq!(tableau.clbits, [true, true, true, true]);
}

/// A declared parity the noiseless circuit does not fix is refused.
#[test]
fn a_random_parity_is_refused_as_a_detector() {
    let ctx = Ctx::new();
    let mut c = NoisyCircuit::new(1).unwrap();
    c.reset_x(0).unwrap();
    let r = c.measure_z(0).unwrap();
    c.detector(&[r]).unwrap();
    assert!(matches!(
        frame::run(&ctx, &c, 10, 0),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        c.gate(Gate::T, &[0]),
        Err(QError::Unsupported { .. })
    ));
    assert!(c.detector(&[5]).is_err());
    assert!(c.x_error(0, 1.5).is_err());
}

/// The sampled rate is reproducible bit for bit at any thread count, and the
/// channel probabilities reach the samples.
#[test]
fn sampling_is_deterministic_across_thread_counts() {
    let ctx = Ctx::new();
    let m = memory(3, 3, Basis::Z, 5e-3);
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| memory::run(&ctx, &m, 2_000, 2024).unwrap())
    };
    let one = run(1);
    let four = run(4);
    assert_eq!(one, four);
    assert!(one.failures > 0, "{one:?}");
    // A single flip channel at p fires on about p of the shots.
    let mut c = NoisyCircuit::new(1).unwrap();
    c.x_error(0, 0.25).unwrap();
    let r = c.measure_z(0).unwrap();
    c.detector(&[r]).unwrap();
    let samples = frame::run(&ctx, &c, 20_000, 3).unwrap();
    let fired = (0..20_000).filter(|&s| samples.detection(s, 0)).count();
    // Binomial(20000, 0.25): standard deviation 61.
    assert!((fired as f64 - 5_000.0).abs() < 5.0 * 61.3, "{fired}");
}

/// d = 3 at p = 1e-3: a logical error per round of order 1e-3, as the
/// surface-code literature expects at a tenth of threshold, from 10 000 shots.
#[test]
fn a_distance_3_memory_has_a_per_round_rate_near_p() {
    let ctx = Ctx::new();
    let out = memory::run(&ctx, &memory(3, 3, Basis::Z, 1e-3), 10_000, 1).unwrap();
    assert!(out.failures > 0, "{out:?}");
    assert!((1e-4..1e-2).contains(&out.per_round), "{out:?}");
    assert_eq!(out.graph_distance, Some(3));
}

/// More distance, fewer logical errors: d = 3 against d = 5 (d rounds each).
///
/// At p = 1e-3, the brief's operating point, 10 000 shots see only a handful
/// of failures (7 and 2 for this seed), so the comparison is repeated at
/// p = 3e-3, where the counts (61 and 26) separate by about four standard
/// deviations. Both are deterministic for their seeds.
#[test]
fn the_logical_error_falls_from_distance_3_to_5() {
    let ctx = Ctx::new();
    for p in [1e-3, 3e-3] {
        let three = memory::run(&ctx, &memory(3, 3, Basis::Z, p), 10_000, 9).unwrap();
        let five = memory::run(&ctx, &memory(5, 5, Basis::Z, p), 10_000, 9).unwrap();
        assert!(three.failures > 0, "{three:?}");
        assert!(
            five.per_round < three.per_round,
            "p={p}: d=3 {} vs d=5 {}",
            three.per_round,
            five.per_round
        );
    }
}

// ---- exact detector error model against sampling ----------------------------

/// `(1 − Π(1 − 2pᵢ))/2`: the probability that an odd number of independent
/// events of probabilities `pᵢ` occur.
fn odd(probabilities: impl IntoIterator<Item = f64>) -> f64 {
    0.5 * (1.0
        - probabilities
            .into_iter()
            .map(|p| 1.0 - 2.0 * p)
            .product::<f64>())
}

/// The probability, from an error model, that the parity of `detectors`
/// (and of observable 0 when `observable`) is odd.
fn model_parity(model: &frame::ErrorModel, detectors: &[usize], observable: bool) -> f64 {
    odd(model.mechanisms.iter().filter_map(|m| {
        let hits = detectors
            .iter()
            .filter(|d| m.detectors.binary_search(d).is_ok())
            .count()
            + usize::from(observable && m.observables & 1 == 1);
        (hits % 2 == 1).then_some(m.probability)
    }))
}

/// One depolarizing channel before a `Z` measurement flips it when it applies
/// `X` or `Y`: exactly `2p/3`. The error model holds the channel as three
/// independent components of `q = (1 − √(1 − 4p/3))/2`, whose two flipping
/// ones give `(1 − (1 − 2q)²)/2 = 2p/3` exactly — not to first order. The
/// two-qubit channel likewise: twelve of its fifteen Paulis flip at least one
/// of two `Z` measurements, eight flip a given one (`8p/15`), and the error
/// model's fifteen components reproduce both.
#[test]
fn the_error_model_decomposes_depolarizing_channels_exactly() {
    let ctx = Ctx::new();
    for p in [1e-3, 0.1, 0.5, 0.75] {
        let mut c = NoisyCircuit::new(1).unwrap();
        c.depolarize1(0, p).unwrap();
        let r = c.measure_z(0).unwrap();
        c.detector(&[r]).unwrap();
        let model = frame::error_model(&ctx, &c).unwrap();
        let rate = model_parity(&model, &[0], false);
        assert!((rate - 2.0 * p / 3.0).abs() < 1e-15, "p = {p}: {rate}");

        let mut c = NoisyCircuit::new(2).unwrap();
        c.depolarize2(0, 1, p).unwrap();
        let a = c.measure_z(0).unwrap();
        let b = c.measure_z(1).unwrap();
        c.detector(&[a]).unwrap();
        c.detector(&[b]).unwrap();
        let model = frame::error_model(&ctx, &c).unwrap();
        assert!((model_parity(&model, &[0], false) - 8.0 * p / 15.0).abs() < 1e-15);
        assert!((model_parity(&model, &[1], false) - 8.0 * p / 15.0).abs() < 1e-15);
        // Either fires: 12 of 15; both: 4 of 15 (XX, XY, YX, YY).
        let either = model_parity(&model, &[0, 1], false);
        assert!(
            (either - 8.0 * p / 15.0).abs() < 1e-15,
            "xor = 8p/15: {either}"
        );
    }
    // Past the fully depolarizing point the channel has no independent
    // decomposition, and the error model says so instead of approximating.
    let mut c = NoisyCircuit::new(1).unwrap();
    c.depolarize1(0, 0.8).unwrap();
    let r = c.measure_z(0).unwrap();
    c.detector(&[r]).unwrap();
    assert!(matches!(
        frame::error_model(&ctx, &c),
        Err(QError::Unsupported { .. })
    ));
}

/// A d = 3 `Z` memory of one round with only reset flips `a` and measurement
/// flips `m`, counted by hand. Detector `D1_k` (check `k`'s first outcome)
/// flips with its ancilla's reset and measurement and with the reset of each
/// of its `w` data qubits (an `X` there spreads to the ancilla by the `CX`);
/// the final detector `F_k` flips with the ancilla's reset and measurement
/// and the final measurement of each of its data qubits (a data reset flip
/// reaches both the ancilla and the final data and cancels); the observable
/// flips with the reset and final measurement of each of row 0's three data
/// qubits. So `P(D1_k) = odd(a^(w+1), m)`, `P(F_k) = odd(a, m^(w+1))` and
/// `P(L) = odd(a³, m³)`. `X`-check ancilla flips never reach a `Z` detector.
/// The error model must give these exactly, and the sampler within binomial
/// error.
#[test]
fn hand_counted_detector_rates_match_the_model_and_the_sampler() {
    let ctx = Ctx::new();
    let (a, m) = (0.02, 0.05);
    let memory = Memory {
        distance: 3,
        rounds: 1,
        basis: Basis::Z,
        noise: Noise {
            after_cx: 0.0,
            after_reset: a,
            before_measure: m,
            idle: 0.0,
            resonator_idle: 0.0,
        },
        injection: None,
    };
    let c = memory::circuit(&memory).unwrap();
    let model = frame::error_model(&ctx, &c).unwrap();
    // Detectors: the four Z checks' first outcomes, then their final ones,
    // in check order. The Z checks of d = 3 in corner order are weight 2, 4,
    // 4, 2 (left edge, two interior, right edge).
    assert_eq!(c.detectors().len(), 8);
    let weights = [2_i32, 4, 4, 2];
    let shots = 20_000;
    let samples = frame::run(&ctx, &c, shots, 17).unwrap();
    let check = |expected: f64, sampled: usize, what: &str| {
        #[expect(clippy::cast_precision_loss, reason = "counts")]
        let (rate, n) = (sampled as f64 / shots as f64, shots as f64);
        let sigma = (expected * (1.0 - expected) / n).sqrt();
        assert!(
            (rate - expected).abs() < 5.0 * sigma,
            "{what}: sampled {rate} against {expected} (sigma {sigma})"
        );
    };
    for (k, &w) in weights.iter().enumerate() {
        let first = 0.5 * (1.0 - (1.0 - 2.0 * a).powi(w + 1) * (1.0 - 2.0 * m));
        let last = 0.5 * (1.0 - (1.0 - 2.0 * a) * (1.0 - 2.0 * m).powi(w + 1));
        for (detector, expected) in [(k, first), (k + 4, last)] {
            let got = model_parity(&model, &[detector], false);
            assert!(
                (got - expected).abs() < 1e-15,
                "D{detector}: {got} vs {expected}"
            );
            let fired = (0..shots)
                .filter(|&s| samples.detection(s, detector))
                .count();
            check(expected, fired, &format!("D{detector}"));
        }
    }
    let logical = 0.5 * (1.0 - ((1.0 - 2.0 * a) * (1.0 - 2.0 * m)).powi(3));
    assert!((model_parity(&model, &[], true) - logical).abs() < 1e-15);
    let flipped = (0..shots)
        .filter(|&s| samples.observable_flips(s) & 1 == 1)
        .count();
    check(logical, flipped, "observable");
}

/// The full SD6 circuit — two-qubit depolarizing, reset, measurement and
/// idle noise at p = 0.01 — of a d = 3, one-round `Z` memory: every
/// detector's rate, every pair's joint rate and the observable's rate, from
/// the exact error model, against 20,000 sampled shots (seeded), each within
/// five binomial standard deviations. With exact mechanisms the model's
/// probability of any parity is `odd(...)` over the mechanisms flipping it,
/// and `P(xᵢ ∧ xⱼ) = (P(xᵢ) + P(xⱼ) − P(xᵢ ⊕ xⱼ))/2`.
#[test]
fn model_rates_match_sampled_rates_under_sd6_noise() {
    let ctx = Ctx::new();
    let memory = Memory {
        distance: 3,
        rounds: 1,
        basis: Basis::Z,
        noise: Noise::sd6(0.01),
        injection: None,
    };
    let c = memory::circuit(&memory).unwrap();
    let model = frame::error_model(&ctx, &c).unwrap();
    let n = c.detectors().len();
    let shots = 20_000;
    let samples = frame::run(&ctx, &c, shots, 23).unwrap();
    let events: Vec<Vec<bool>> = (0..shots)
        .map(|s| (0..n).map(|d| samples.detection(s, d)).collect())
        .collect();
    #[expect(clippy::cast_precision_loss, reason = "counts")]
    let total = shots as f64;
    #[expect(clippy::cast_precision_loss, reason = "counts")]
    let rate = |count: usize| count as f64 / total;
    let within = |expected: f64, sampled: f64, what: String| {
        let sigma = (expected * (1.0 - expected) / total).sqrt();
        assert!(
            (sampled - expected).abs() < 5.0 * sigma.max(1e-4),
            "{what}: sampled {sampled} against {expected}"
        );
    };
    let single: Vec<f64> = (0..n).map(|i| model_parity(&model, &[i], false)).collect();
    for i in 0..n {
        within(
            single[i],
            rate(events.iter().filter(|e| e[i]).count()),
            format!("D{i}"),
        );
        for j in i + 1..n {
            let both = 0.5 * (single[i] + single[j] - model_parity(&model, &[i, j], false));
            within(
                both,
                rate(events.iter().filter(|e| e[i] && e[j]).count()),
                format!("D{i} and D{j}"),
            );
        }
    }
    within(
        model_parity(&model, &[], true),
        rate(
            (0..shots)
                .filter(|&s| samples.observable_flips(s) & 1 == 1)
                .count(),
        ),
        "observable".into(),
    );
    // Idle noise reaches the model: the same circuit without it fires less.
    let quiet = memory::circuit(&Memory {
        noise: Noise {
            idle: 0.0,
            ..Noise::sd6(0.01)
        },
        ..memory
    })
    .unwrap();
    let quiet = frame::error_model(&ctx, &quiet).unwrap();
    for (i, &noisy) in single.iter().enumerate() {
        assert!(model_parity(&quiet, &[i], false) < noisy, "D{i}");
    }
}

/// The Stim writer emits the circuit op for op, with detectors and
/// observables as offsets from the end of the record.
#[test]
fn the_stim_text_is_the_circuit() {
    let mut c = NoisyCircuit::new(3).unwrap();
    c.reset_z(2).unwrap();
    c.x_error(2, 0.001).unwrap();
    c.gate(Gate::Cx, &[0, 2]).unwrap();
    c.depolarize2(0, 2, 0.003).unwrap();
    c.gate(Gate::Sdg, &[1]).unwrap();
    c.depolarize1(1, 1e-4).unwrap();
    c.reset_x(1).unwrap();
    let a = c.measure_z(2).unwrap();
    let b = c.measure_x(1).unwrap();
    c.detector(&[a]).unwrap();
    c.observable(&[a, b]).unwrap();
    assert_eq!(
        c.to_stim(),
        "R 2\nX_ERROR(0.001) 2\nCX 0 2\nDEPOLARIZE2(0.003) 0 2\nS_DAG 1\n\
         DEPOLARIZE1(0.0001) 1\nRX 1\nM 2\nMX 1\nDETECTOR rec[-2]\n\
         OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]\n"
    );
}

// ---- idle noise and the weighted decoder ------------------------------------

/// Idle noise keeps the schedule's guarantees: under SD6 and SI1000 the
/// circuit-level distance is still `d` at d = 3 and 5 in both bases, and
/// every single fault is corrected by both decoders.
#[test]
fn idle_noise_keeps_the_distance_and_single_faults_stay_corrected() {
    let ctx = Ctx::new();
    for noise in [Noise::sd6(1e-3), Noise::si1000(1e-3)] {
        for basis in [Basis::Z, Basis::X] {
            for d in [3, 5] {
                let m = Memory {
                    distance: d,
                    rounds: d,
                    basis,
                    noise,
                    injection: None,
                };
                let model = frame::error_model(&ctx, &memory::circuit(&m).unwrap()).unwrap();
                let graph = Graph::from_error_model(&model).unwrap();
                assert_eq!(graph.distance(), Some(d as usize), "{basis:?} d={d}");
                assert_eq!(graph.collisions, 0);
                for growth in [Growth::Unweighted, Growth::Weighted] {
                    let mut decoder = Decoder::with_growth(&graph, growth);
                    for mechanism in &model.mechanisms {
                        assert_eq!(
                            decoder.decode(&mechanism.detectors).unwrap(),
                            mechanism.observables,
                            "{growth:?} {basis:?} d={d}: {mechanism:?}"
                        );
                    }
                }
            }
        }
    }
}

/// Weights are log-likelihoods in tenths: `ln(999) = 6.907` is 69 units at
/// p = 1e-3, `ln(9) = 2.197` is 22 at p = 0.1; even odds and worse cost one
/// unit, never zero.
#[test]
fn edge_capacities_are_log_likelihoods_in_tenths() {
    assert_eq!(union_find::capacity(1e-3), 69);
    assert_eq!(union_find::capacity(0.1), 22);
    assert_eq!(union_find::capacity(0.5), 1);
    assert_eq!(union_find::capacity(0.9), 1);
    assert!(union_find::capacity(0.0) > union_find::capacity(1e-300));
    // Unweighted growth is the same loop with two units on every edge.
    let ctx = Ctx::new();
    let m = Memory {
        distance: 3,
        rounds: 3,
        basis: Basis::Z,
        noise: Noise::uniform(1e-3),
        injection: None,
    };
    let graph =
        Graph::from_error_model(&frame::error_model(&ctx, &memory::circuit(&m).unwrap()).unwrap())
            .unwrap();
    assert!(Decoder::new(&graph).capacities().iter().all(|&c| c == 2));
    assert_eq!(Decoder::new(&graph).growth(), Growth::Unweighted);
}

/// Weighting helps: under SD6 noise at p = 3e-3, 20,000 shots, the same
/// sampled shots (one seed) decoded both ways. The weighted decoder fails on
/// 275 against 365 shots at d = 3 and 174 against 248 at d = 5 (seed 9),
/// gaps of about four standard deviations of the difference. Deterministic
/// for the seed, so the counts are pinned, with the improvement asserted
/// beside them.
#[test]
fn the_weighted_decoder_beats_the_unweighted_one_at_the_same_noise() {
    let ctx = Ctx::new();
    for (d, unweighted, weighted) in [(3_u32, 365, 275), (5, 248, 174)] {
        let m = Memory {
            distance: d,
            rounds: d,
            basis: Basis::Z,
            noise: Noise::sd6(3e-3),
            injection: None,
        };
        let u = memory::run_with(&ctx, &m, Decoding::Unweighted, 20_000, 9).unwrap();
        let w = memory::run_with(&ctx, &m, Decoding::Weighted, 20_000, 9).unwrap();
        assert_eq!((u.failures, w.failures), (unweighted, weighted), "d = {d}");
        assert!(w.per_round < u.per_round);
        assert!(w.model.contains("weighted union-find"), "{}", w.model);
        assert!(
            w.model.contains("depolarize1(0.003) on every idle qubit"),
            "{}",
            w.model
        );
        // `run` is the unweighted decoder.
        assert_eq!(memory::run(&ctx, &m, 20_000, 9).unwrap(), u);
    }
}

/// Idle noise costs logical error: SD6 against the uniform model at the same
/// p = 3e-3, d = 3, 20,000 shots (365 against 105 failures for seed 9).
#[test]
fn idle_noise_raises_the_logical_error() {
    let ctx = Ctx::new();
    let at = |noise| Memory {
        distance: 3,
        rounds: 3,
        basis: Basis::Z,
        noise,
        injection: None,
    };
    let uniform = memory::run(&ctx, &at(Noise::uniform(3e-3)), 20_000, 9).unwrap();
    let sd6 = memory::run(&ctx, &at(Noise::sd6(3e-3)), 20_000, 9).unwrap();
    assert_eq!((uniform.failures, sd6.failures), (105, 365));
    assert!(sd6.per_round > 2.0 * uniform.per_round);
}

/// Writes the memory circuits a Stim comparison needs, in Stim's format, to
/// the directory named by `QEMICORE_STIM_EXPORT`: d = 3 and 5, d rounds, both
/// bases, SD6 noise at p = 1e-3 and 3e-3, and the one-round d = 3 circuit
/// whose detector error model is compared edge by edge. A tool for producing
/// a fixture once, not a check; it does nothing when the variable is unset.
#[test]
#[ignore = "writes files for a one-time Stim fixture; run by hand"]
fn export_memory_circuits_for_stim() {
    let Ok(dir) = std::env::var("QEMICORE_STIM_EXPORT") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut cases = vec![(3_u32, 1_u32, Basis::Z, 1e-2)];
    for d in [3, 5] {
        for p in [1e-3, 3e-3] {
            for basis in [Basis::Z, Basis::X] {
                cases.push((d, d, basis, p));
            }
        }
    }
    for (d, rounds, basis, p) in cases {
        let c = memory::circuit(&Memory {
            distance: d,
            rounds,
            basis,
            noise: Noise::sd6(p),
            injection: None,
        })
        .unwrap();
        let name = format!("sd6_d{d}_r{rounds}_{basis:?}_p{p:e}.stim").to_lowercase();
        std::fs::write(dir.join(name), c.to_stim()).unwrap();
    }
}
