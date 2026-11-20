//! The matrix-product backend against the statevector backend where nothing
//! is truncated, and — where something is — the reported loss against the
//! loss the exact state shows.

use std::f64::consts::FRAC_1_SQRT_2;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_ops::complex::{distance, inner, norm};
use qemicore_ops::{Complex, Pauli, PauliString, PauliSum};
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_sim::mps::{self, DENSE_MAX_QUBITS, MAX_BOND, Mps, Options};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector;

fn below(rng: &mut SplitMix64, bound: usize) -> usize {
    usize::try_from(rng.next_u64() % u64::try_from(bound).unwrap()).unwrap()
}

fn angle(rng: &mut SplitMix64) -> f64 {
    (rng.next_f64() - 0.5) * 6.0
}

/// A random circuit over the whole gate set, operands anywhere on the chain,
/// after a layer of random one-qubit rotations.
fn random_circuit(rng: &mut SplitMix64, n: usize, length: usize, dynamic: bool) -> Circuit {
    let clbits = 3;
    let mut c = Circuit::new(n, clbits).unwrap();
    // A generic product state first: on |0…0⟩ most controlled gates would do
    // nothing and the chain would never need a bond wider than two.
    for q in 0..n {
        c.gate(Gate::Ry(angle(rng)), &[q]).unwrap();
        c.gate(Gate::Rz(angle(rng)), &[q]).unwrap();
    }
    for _ in 0..length {
        let a = below(rng, n);
        let b = (a + 1 + below(rng, n - 1)) % n;
        let third = (0..n).find(|q| *q != a && *q != b);
        let one = [
            Gate::H,
            Gate::X,
            Gate::Y,
            Gate::Z,
            Gate::S,
            Gate::Sdg,
            Gate::Sx,
            Gate::Sxdg,
            Gate::T,
            Gate::Tdg,
            Gate::Rx(angle(rng)),
            Gate::Ry(angle(rng)),
            Gate::Rz(angle(rng)),
            Gate::Phase(angle(rng)),
        ];
        let two = [Gate::Cx, Gate::Cy, Gate::Cz, Gate::Swap];
        match below(rng, if dynamic { 12 } else { 9 }) {
            0..=3 => {
                c.gate(one[below(rng, one.len())], &[a]).unwrap();
            }
            4..=6 => {
                c.gate(two[below(rng, two.len())], &[a, b]).unwrap();
            }
            7 | 8 => {
                let gate = if below(rng, 2) == 0 {
                    Gate::Ccx
                } else {
                    Gate::Ccz
                };
                match third {
                    Some(t) => c.gate(gate, &[a, t, b]).unwrap(),
                    None => c.gate(Gate::Cx, &[a, b]).unwrap(),
                };
            }
            9 => {
                c.measure(a, below(rng, clbits)).unwrap();
            }
            10 => {
                c.reset(a).unwrap();
            }
            _ => {
                c.gate_if(below(rng, clbits), two[below(rng, two.len())], &[a, b])
                    .unwrap();
            }
        }
    }
    c.add_global_phase(angle(rng)).unwrap();
    c
}

fn untruncated(n: usize) -> Options {
    Options {
        seed: Some(0),
        max_bond: 1 << (n / 2),
        cutoff: 0.0,
    }
}

/// Unitary circuits on two to ten qubits with a bond dimension large enough
/// to hold any state: every amplitude agrees with the statevector to 1e-10,
/// global phase included, and nothing above rounding is reported discarded.
#[test]
fn untruncated_states_match_the_statevector_amplitude_for_amplitude() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(31);
    for n in 2..=10 {
        for _ in 0..3 {
            let circuit = random_circuit(&mut rng, n, 12 + 3 * n, false);
            let chain = mps::run(&ctx, &circuit, &untruncated(n)).unwrap();
            let dense = statevector::run(&ctx, &circuit, &statevector::Options::default()).unwrap();
            let amplitudes = chain.state.amplitudes(&ctx).unwrap();
            let error = distance(&amplitudes, dense.state.amplitudes());
            assert!(error < 1e-10, "{n} qubits: {error:e}");
            assert!(chain.truncation.discarded_weight < 1e-24);
            assert_eq!(chain.truncation.truncations, 0);
            assert!((chain.state.norm_squared(&ctx).unwrap() - 1.0).abs() < 1e-11);
            // Single amplitudes by direct contraction.
            for _ in 0..4 {
                let index = below(&mut rng, 1 << n);
                let bits: Vec<bool> = (0..n).map(|q| index >> q & 1 == 1).collect();
                let amplitude = chain.state.amplitude(&bits).unwrap();
                assert!((amplitude - dense.state.amplitudes()[index]).abs() < 1e-10);
            }
        }
    }
}

/// Twelve qubits, the size the brief names: a shallower circuit so the bond
/// dimension stays moderate, same tolerance.
#[test]
fn a_twelve_qubit_state_matches_the_statevector() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(32);
    let n = 12;
    let circuit = random_circuit(&mut rng, n, 40, false);
    let chain = mps::run(&ctx, &circuit, &untruncated(n)).unwrap();
    let dense = statevector::run(&ctx, &circuit, &statevector::Options::default()).unwrap();
    let amplitudes = chain.state.amplitudes(&ctx).unwrap();
    assert!(distance(&amplitudes, dense.state.amplitudes()) < 1e-10);
    assert_eq!(chain.truncation.truncations, 0);
    let widest = chain.state.bond_dimensions().into_iter().max().unwrap();
    assert!(widest > 2, "the circuit entangles: widest bond {widest}");
    assert!(chain.truncation.largest_bond >= widest);
}

#[test]
fn expectation_values_match_the_statevector() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(33);
    let n = 8;
    let circuit = random_circuit(&mut rng, n, 50, false);
    let chain = mps::run(&ctx, &circuit, &untruncated(n)).unwrap().state;
    let dense = statevector::run(&ctx, &circuit, &statevector::Options::default())
        .unwrap()
        .state;
    let mut sum = PauliSum::new(n).unwrap();
    for _ in 0..30 {
        let string = PauliString {
            x: rng.next_u64() & 0xFF,
            z: rng.next_u64() & 0xFF,
        };
        let expected = dense.expectation(&string).unwrap();
        let found = chain.expectation(&ctx, &string).unwrap();
        assert!((found - expected).abs() < 1e-11, "{}", string.label(n));
        sum.add(
            string,
            Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5),
        );
    }
    let expected = dense.expectation_sum(&ctx, &sum).unwrap();
    let found = chain.expectation_sum(&ctx, &sum).unwrap();
    assert!((found - expected).abs() < 1e-11);
}

/// With measurement, reset and feed-forward: on one seed an untruncated chain
/// reads the same classical bits as the statevector and ends in its state.
#[test]
fn dynamic_circuits_agree_with_the_statevector_outcome_for_outcome() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(34);
    for n in 2..=7 {
        for trial in 0..4 {
            let circuit = random_circuit(&mut rng, n, 14 + 3 * n, true);
            let seed = Some(50 * n as u64 + trial);
            let options = Options {
                seed,
                ..untruncated(n)
            };
            let chain = mps::run(&ctx, &circuit, &options).unwrap();
            let dense = statevector::run(
                &ctx,
                &circuit,
                &statevector::Options {
                    seed,
                    ..statevector::Options::default()
                },
            )
            .unwrap();
            assert_eq!(chain.clbits, dense.clbits, "{n} qubits, trial {trial}");
            assert_eq!(
                (chain.measurements, chain.resets),
                (dense.measurements, dense.resets)
            );
            let amplitudes = chain.state.amplitudes(&ctx).unwrap();
            assert!(distance(&amplitudes, dense.state.amplitudes()) < 1e-10);
        }
    }
}

/// One truncation, isolated. Four qubits with bond dimension two everywhere,
/// then one gate on the middle pair that needs four: the single
/// decomposition that discards reports `w`, the squared norm falls to
/// `1 − w`, and the infidelity with the exact state is exactly `w`.
#[test]
fn a_single_truncation_loses_exactly_the_weight_it_reports() {
    let ctx = Ctx::new();
    let mut c = Circuit::new(4, 0).unwrap();
    c.gate(Gate::Ry(0.9), &[1]).unwrap();
    c.gate(Gate::Cx, &[1, 2]).unwrap();
    c.gate(Gate::Ry(1.3), &[0]).unwrap();
    c.gate(Gate::Cx, &[0, 1]).unwrap();
    c.gate(Gate::Ry(0.7), &[3]).unwrap();
    c.gate(Gate::Cx, &[3, 2]).unwrap();
    let capped = Options {
        seed: None,
        max_bond: 2,
        cutoff: 0.0,
    };
    let before = mps::run(&ctx, &c, &capped).unwrap();
    assert_eq!(before.truncation.truncations, 0);
    assert_eq!(before.state.bond_dimensions(), [2, 2, 2]);

    c.gate(Gate::Ry(0.5), &[1]).unwrap();
    c.gate(Gate::Rx(1.1), &[2]).unwrap();
    c.gate(Gate::Cx, &[2, 1]).unwrap();
    let exact = statevector::run(&ctx, &c, &statevector::Options::default())
        .unwrap()
        .state;
    let out = mps::run(&ctx, &c, &capped).unwrap();
    let report = out.truncation;
    assert_eq!(report.truncations, 1);
    assert!(report.discarded_weight > 1e-3, "{report:?}");
    assert!((report.error_norm_bound - report.discarded_weight.sqrt()).abs() < 1e-14);

    let stored = out.state.amplitudes(&ctx).unwrap();
    let norm_squared = out.state.norm_squared(&ctx).unwrap();
    assert!((norm_squared - (1.0 - report.discarded_weight)).abs() < 1e-13);
    assert!((norm(&stored).powi(2) - norm_squared).abs() < 1e-13);
    let overlap = inner(exact.amplitudes(), &stored);
    let infidelity = 1.0 - overlap.norm_sqr() / norm_squared;
    assert!(
        (infidelity - report.discarded_weight).abs() < 1e-13,
        "{infidelity} vs {}",
        report.discarded_weight
    );
    // The move of the vector is exactly √w, the bound with equality.
    let moved = distance(exact.amplitudes(), &stored);
    assert!((moved - report.error_norm_bound).abs() < 1e-13);
    // The same state with room for it loses nothing.
    let roomy = mps::run(&ctx, &c, &untruncated(4)).unwrap();
    assert_eq!(roomy.state.bond_dimensions(), [2, 4, 2]);
    assert!(roomy.truncation.discarded_weight < 1e-28);
}

/// Many truncations: the reported `Σ√w` bounds the distance to the exact
/// vector and `(Σ√w)²/⟨φ|φ⟩` bounds the infidelity, for caps from severe to
/// mild.
#[test]
fn the_reported_weight_bounds_the_observed_loss_under_a_capped_bond() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(35);
    let n = 8;
    for trial in 0..3 {
        let circuit = random_circuit(&mut rng, n, 60, false);
        let exact = statevector::run(&ctx, &circuit, &statevector::Options::default())
            .unwrap()
            .state;
        for max_bond in [2, 4, 8, 16] {
            let options = Options {
                seed: None,
                max_bond,
                cutoff: 0.0,
            };
            let out = mps::run(&ctx, &circuit, &options).unwrap();
            let report = out.truncation;
            assert!(report.largest_bond <= max_bond);
            assert!(out.state.bond_dimensions().iter().all(|&d| d <= max_bond));
            let stored = out.state.amplitudes(&ctx).unwrap();
            let norm_squared = out.state.norm_squared(&ctx).unwrap();
            assert!(norm_squared <= 1.0 + 1e-12);
            let moved = distance(exact.amplitudes(), &stored);
            let infidelity = 1.0 - inner(exact.amplitudes(), &stored).norm_sqr() / norm_squared;
            if max_bond < 16 {
                assert!(report.truncations > 0 && report.discarded_weight > 1e-6);
                assert!(
                    infidelity > 1e-8,
                    "trial {trial}: the cap did cost something"
                );
            } else {
                // Sixteen holds any state of eight qubits.
                assert_eq!(report.truncations, 0);
                assert!(infidelity.abs() < 1e-10);
            }
            assert!(
                moved <= report.error_norm_bound + 1e-10,
                "trial {trial}, cap {max_bond}: moved {moved}, bound {}",
                report.error_norm_bound
            );
            assert!(
                infidelity <= report.infidelity_bound(norm_squared) + 1e-10,
                "trial {trial}, cap {max_bond}: {infidelity} above {}",
                report.infidelity_bound(norm_squared)
            );
        }
    }
}

/// The cutoff rule: weight is discarded only up to the stated fraction per
/// decomposition, it is reported, and the bound holds.
#[test]
fn the_cutoff_discards_no_more_than_it_states_and_reports_it() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(36);
    let n = 8;
    let circuit = random_circuit(&mut rng, n, 60, false);
    let exact = statevector::run(&ctx, &circuit, &statevector::Options::default())
        .unwrap()
        .state;
    let options = Options {
        seed: None,
        max_bond: 16,
        cutoff: 1e-3,
    };
    let out = mps::run(&ctx, &circuit, &options).unwrap();
    let report = out.truncation;
    assert!(report.truncations > 0);
    assert!(report.discarded_weight > 0.0);
    let stored = out.state.amplitudes(&ctx).unwrap();
    let norm_squared = out.state.norm_squared(&ctx).unwrap();
    assert!((norm(&stored).powi(2) - norm_squared).abs() < 1e-12);
    assert!(distance(exact.amplitudes(), &stored) <= report.error_norm_bound + 1e-10);
    let infidelity = 1.0 - inner(exact.amplitudes(), &stored).norm_sqr() / norm_squared;
    assert!(infidelity <= report.infidelity_bound(norm_squared) + 1e-10);
    // With a cutoff of zero and the same cap, nothing is lost.
    let exact_run = mps::run(&ctx, &circuit, &untruncated(n)).unwrap();
    assert_eq!(exact_run.truncation.truncations, 0);
}

/// A GHZ state on 200 qubits needs bond dimension two and no more.
#[test]
fn a_ghz_state_on_two_hundred_qubits_has_bond_dimension_two() {
    let ctx = Ctx::new();
    let n = 200;
    let mut c = Circuit::new(n, 0).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    for q in 1..n {
        c.gate(Gate::Cx, &[q - 1, q]).unwrap();
    }
    let out = mps::run(&ctx, &c, &Options::default()).unwrap();
    assert!(out.state.bond_dimensions().iter().all(|&d| d == 2));
    assert_eq!(out.truncation.truncations, 0);
    assert!(out.truncation.discarded_weight < 1e-26);
    let zeros = vec![false; n];
    let ones = vec![true; n];
    let mut mixed = zeros.clone();
    mixed[57] = true;
    let r = Complex::real(FRAC_1_SQRT_2);
    assert!((out.state.amplitude(&zeros).unwrap() - r).abs() < 1e-12);
    assert!((out.state.amplitude(&ones).unwrap() - r).abs() < 1e-12);
    assert!(out.state.amplitude(&mixed).unwrap().abs() < 1e-12);
    assert!((out.state.norm_squared(&ctx).unwrap() - 1.0).abs() < 1e-12);
    // ⟨Z₃Z₆₀⟩ = 1, ⟨Z₃⟩ = 0, and ⟨X…X⟩ on only 64 of the 200 qubits is 0.
    let zz = PauliString {
        x: 0,
        z: (1 << 3) | (1 << 60),
    };
    assert!((out.state.expectation(&ctx, &zz).unwrap() - 1.0).abs() < 1e-12);
    let z = PauliString::single(3, Pauli::Z);
    assert!(out.state.expectation(&ctx, &z).unwrap().abs() < 1e-12);
    let x64 = PauliString { x: u64::MAX, z: 0 };
    assert!(out.state.expectation(&ctx, &x64).unwrap().abs() < 1e-12);
    // Samples are all zeros or all ones, about half each.
    let shots = out.state.sample(&ctx, 400, 5).unwrap();
    assert!(shots.iter().all(|s| *s == zeros || *s == ones));
    let count = shots.iter().filter(|s| **s == ones).count();
    assert!((count as f64 - 200.0).abs() < 5.0 * 10.0, "{count}");
    assert_eq!(shots, out.state.sample(&ctx, 400, 5).unwrap());

    // On 64 qubits the X string covers the chain and has value +1.
    let mut c = Circuit::new(64, 0).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    for q in 1..64 {
        c.gate(Gate::Cx, &[q - 1, q]).unwrap();
    }
    let out = mps::run(&ctx, &c, &Options::default()).unwrap();
    assert!((out.state.expectation(&ctx, &x64).unwrap() - 1.0).abs() < 1e-12);
}

#[test]
fn sampling_follows_the_exact_distribution() {
    let ctx = Ctx::new();
    let mut rng = SplitMix64::new(37);
    let n = 4;
    let circuit = random_circuit(&mut rng, n, 30, false);
    let chain = mps::run(&ctx, &circuit, &untruncated(n)).unwrap().state;
    let dense = statevector::run(&ctx, &circuit, &statevector::Options::default())
        .unwrap()
        .state;
    let probabilities = dense.probabilities(&ctx).unwrap();
    let shots = 20_000_usize;
    let mut counts = vec![0_u32; 1 << n];
    for sample in chain.sample(&ctx, shots, 9).unwrap() {
        let index = sample
            .iter()
            .enumerate()
            .fold(0, |acc, (q, &bit)| acc | (usize::from(bit) << q));
        counts[index] += 1;
    }
    for (count, p) in counts.iter().zip(&probabilities) {
        let sigma = (shots as f64 * p * (1.0 - p)).sqrt().max(1.0);
        assert!((f64::from(*count) - shots as f64 * p).abs() < 5.0 * sigma);
    }
}

/// A chain that grows past the memory budget is refused when it would, and
/// holds nothing against the budget afterwards. Three thousand sites at bond
/// dimension four is about 1.5 MiB; the budget is 1 MiB.
#[test]
fn a_chain_that_outgrows_the_budget_is_refused() {
    let n = 3000;
    let mut c = Circuit::new(n, 0).unwrap();
    for layer in 0..4 {
        for q in 0..n {
            c.gate(Gate::Ry(0.3 + 0.01 * (q % 17) as f64), &[q])
                .unwrap();
        }
        for q in (layer % 2..n - 1).step_by(2) {
            c.gate(Gate::Cx, &[q, q + 1]).unwrap();
        }
    }
    let small = Ctx::new().with_memory_limit(1 << 20);
    let err = mps::run(&small, &c, &Options::default()).unwrap_err();
    assert!(matches!(err, QError::MemoryExceeded { .. }), "{err}");
    assert_eq!(small.memory().used(), 0);
    // The first two layers stay at bond dimension two, under the budget.
    let mut shallow = Circuit::new(n, 0).unwrap();
    for q in 0..n {
        shallow.gate(Gate::Ry(0.4), &[q]).unwrap();
    }
    for q in (0..n - 1).step_by(2) {
        shallow.gate(Gate::Cx, &[q, q + 1]).unwrap();
    }
    let out = mps::run(&small, &shallow, &Options::default()).unwrap();
    assert_eq!(out.truncation.largest_bond, 2);
}

#[test]
fn ceilings_the_budget_cancellation_and_malformed_input_are_refused() {
    let ctx = Ctx::new();
    let options = Options::default();
    assert!(matches!(
        Mps::zero(0, &options),
        Err(QError::InvalidInput { .. })
    ));
    for (max_bond, cutoff) in [(0, 0.0), (4, -1e-3), (4, 1.0), (4, f64::NAN)] {
        let bad = Options {
            seed: None,
            max_bond,
            cutoff,
        };
        assert!(matches!(
            Mps::zero(3, &bad),
            Err(QError::InvalidInput { .. })
        ));
    }
    let too_wide = Options {
        max_bond: MAX_BOND + 1,
        ..Options::default()
    };
    assert!(matches!(
        Mps::zero(3, &too_wide),
        Err(QError::Unsupported { .. })
    ));
    assert!(matches!(
        Mps::zero(mps::MAX_QUBITS + 1, &options),
        Err(QError::Unsupported { .. })
    ));

    let mut chain = Mps::zero(3, &options).unwrap();
    assert!(chain.apply_gate(&ctx, Gate::Cx, &[0]).is_err());
    assert!(chain.apply_gate(&ctx, Gate::Cx, &[1, 1]).is_err());
    assert!(chain.apply_gate(&ctx, Gate::H, &[3]).is_err());
    assert!(chain.apply_gate(&ctx, Gate::Ry(f64::NAN), &[0]).is_err());
    assert!(chain.apply_global_phase(f64::INFINITY).is_err());
    assert!(chain.amplitude(&[false, true]).is_err());
    let mut rng = SplitMix64::new(0);
    assert!(chain.measure(&ctx, 3, &mut rng).is_err());
    let outside = PauliString::single(3, Pauli::Z);
    assert!(chain.expectation(&ctx, &outside).is_err());
    assert!(
        chain
            .expectation_sum(&ctx, &PauliSum::new(4).unwrap())
            .is_err()
    );

    // The dense expansion has the statevector's ceiling and is admitted
    // against the budget: sixteen qubits is 1 MiB of amplitudes, twice over.
    let long = Mps::zero(DENSE_MAX_QUBITS + 1, &options).unwrap();
    assert!(matches!(
        long.amplitudes(&ctx),
        Err(QError::Unsupported { .. })
    ));
    let small = Ctx::new().with_memory_limit(1 << 20);
    let sixteen = Mps::zero(16, &options).unwrap();
    assert!(matches!(
        sixteen.amplitudes(&small),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(small.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let mut c = Circuit::new(3, 0).unwrap();
    c.gate(Gate::H, &[0]).unwrap();
    c.gate(Gate::Cx, &[0, 2]).unwrap();
    let err = mps::run(&cancelled, &c, &options).unwrap_err();
    assert!(matches!(err, QError::Cancelled { .. }), "{err}");
    // Cancellation also reaches a decomposition in progress.
    let err = chain.apply_gate(&cancelled, Gate::Cx, &[0, 2]).unwrap_err();
    assert!(matches!(err, QError::Cancelled { .. }), "{err}");
    assert!(chain.norm_squared(&cancelled).is_err());
}
