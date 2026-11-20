//! Independent gate replay: amplitude/norm gates 3e-13; LCU spectral bound
//! slack 3e-12 Ha. Declared before execution, with no external circuit engine.
use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_resource::encoding::{alias, uniform};
use qemicore_tensor::{dense::Matrix, linalg::eigh};

fn hadamards(state: &mut [f64], bits: u32) {
    for bit in 0..bits {
        let stride = 1 << (bit + 1); // Low bit is the rotation ancilla.
        for start in (0..state.len()).step_by(2 * stride) {
            for offset in 0..stride {
                let i = start + offset;
                let (a, b) = (state[i], state[i + stride]);
                state[i] = (a + b) * std::f64::consts::FRAC_1_SQRT_2;
                state[i + stride] = (a - b) * std::f64::consts::FRAC_1_SQRT_2;
            }
        }
    }
}

fn rotate(state: &mut [f64], angle: f64) {
    for pair in state.chunks_exact_mut(2) {
        let (a, b) = (pair[0], pair[1]);
        pair[0] = angle.cos() * a - angle.sin() * b;
        pair[1] = angle.sin() * a + angle.cos() * b;
    }
}

fn replay(p: &uniform::Prepared, valid: &[bool]) -> Vec<f64> {
    assert_eq!(valid.len(), 1 << p.index_bits());
    let mut state = vec![0.0; 2 * valid.len()];
    state[0] = 1.0;
    hadamards(&mut state, p.index_bits());
    if let Some(angle) = p.angle() {
        let theta =
            angle.numerator as f64 / (1_u128 << p.angle_bits()) as f64 * std::f64::consts::TAU;
        assert_eq!(theta.to_bits(), angle.encoded.to_bits());
        rotate(&mut state, theta);
        for (i, &good) in valid.iter().enumerate() {
            if good {
                state[2 * i] *= -1.0;
            }
        }
        rotate(&mut state, -theta);
        hadamards(&mut state, p.index_bits());
        for x in &mut state[1..] {
            *x *= -1.0;
        }
        hadamards(&mut state, p.index_bits());
    }
    state
}

fn check_replay(valid: &[bool], bits: u32) {
    let ctx = Ctx::new();
    let d = valid.iter().filter(|&&x| x).count();
    let p = uniform::prepare(&ctx, d as u64, valid.len().ilog2(), bits).unwrap();
    let actual = replay(&p, valid);
    let mut norm = 0.0;
    let mut failure = 0.0;
    for (i, &good) in valid.iter().enumerate() {
        let group_size = if good { d } else { valid.len() - d };
        let group = if good {
            p.good_amplitudes()
        } else {
            p.bad_amplitudes()
        };
        for a in 0..2 {
            let x = actual[2 * i + a];
            assert!((x - group[a] / (group_size as f64).sqrt()).abs() < 3e-13);
            norm += x * x;
            if !good {
                failure += x * x;
            }
        }
    }
    assert!((norm - 1.0).abs() < 3e-13);
    assert!((failure - p.failure_probability()).abs() < 3e-13);
    assert!(p.normalization_residual() < 3e-13);
}

#[test]
fn rounded_preparation_matches_gate_replay_for_all_small_cardinalities() {
    for n in 0..=6 {
        let size = 1_usize << n;
        for d in 1..=size {
            // An odd affine permutation makes the predicate non-contiguous.
            let valid: Vec<_> = (0..size).map(|i| (5 * i + 3) % size < d).collect();
            for bits in [1, 2, 3, 7, 16, 32, 64] {
                check_replay(&valid, bits);
            }
        }
    }
}

#[test]
fn triangular_pair_predicates_match_the_same_physical_circuit() {
    for orbitals in 2_usize..=8 {
        let padded = orbitals.next_power_of_two();
        let valid: Vec<_> = (0..padded * padded)
            .map(|i| i / padded <= i % padded && i % padded < orbitals)
            .collect();
        for bits in [1, 3, 7, 16, 64] {
            check_replay(&valid, bits);
        }
    }
}

#[test]
fn exact_domains_and_complete_failure_are_not_postselected_away() {
    let ctx = Ctx::new();
    for n in 0..=uniform::MAX_INDEX_BITS {
        let p = uniform::prepare(&ctx, 1 << n, n, 1).unwrap();
        assert!(p.exact_target_reachable());
        assert_eq!(p.angle(), None);
        assert_eq!(
            p.good_amplitudes().map(f64::to_bits),
            [1.0, 0.0].map(f64::to_bits)
        );
        assert_eq!(p.failure_probability().to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            p.flag_preserving_lcu_error(Energy::hartree(f64::MAX))
                .unwrap()
                .as_hartree()
                .to_bits(),
            0.0_f64.to_bits()
        );
        if n >= 2 {
            let quarter = uniform::prepare(&ctx, 1 << (n - 2), n, 1).unwrap();
            assert!(quarter.exact_target_reachable());
            assert_eq!(quarter.angle().unwrap().numerator, 0);
            assert_eq!(
                quarter.good_amplitudes().map(f64::to_bits),
                [1.0, -0.0].map(f64::to_bits)
            );
            assert_eq!(quarter.failure_probability().to_bits(), 0.0_f64.to_bits());
        }
    }
    let failed = uniform::prepare(&ctx, 3, 2, 1).unwrap();
    assert_eq!(failed.success_probability().to_bits(), 0.0_f64.to_bits());
    assert_eq!(failed.failure_probability().to_bits(), 1.0_f64.to_bits());
    assert_eq!(
        failed
            .flag_preserving_lcu_error(Energy::hartree(7.0))
            .unwrap()
            .as_hartree()
            .to_bits(),
        14.0_f64.to_bits()
    );
}

#[test]
fn insufficient_one_round_amplification_retains_failure_at_all_widths() {
    let ctx = Ctx::new();
    for (d, n) in [(1, 3), (15, 6), (1, 52)] {
        for bits in [1, 7, 16, 64] {
            let p = uniform::prepare(&ctx, d, n, bits).unwrap();
            assert!(!p.exact_target_reachable());
            let angle = p.angle().unwrap();
            assert_eq!(angle.ideal.to_bits(), 0.0_f64.to_bits());
            assert_eq!(angle.numerator, 0);
            // Independent Grover-plane angle: no auxiliary rotation is used.
            let r = d as f64 / (1_u64 << n) as f64;
            let expected_failure = (3.0 * r.sqrt().asin()).cos().powi(2);
            assert!((p.failure_probability() - expected_failure).abs() < 3e-13);
            assert!(p.failure_probability() > 0.0);
        }
    }
}

#[test]
fn actual_alias_lcu_with_failure_identity_obeys_spectral_bound() {
    let ctx = Ctx::new();
    // Noncommuting Hermitian unitary SELECT blocks: Z, X and Hadamard.
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let operators = [[1.0, 0.0, 0.0, -1.0], [0.0, 1.0, 1.0, 0.0], [h, h, h, -h]];
    let lambda = Energy::hartree(3.7);
    for weights in [[0.0, 1.0, 7.0], [2.0, 5.0, 1.0]] {
        for keep_bits in [2, 3, 5] {
            let table = alias::build(&ctx, &weights, keep_bits).unwrap();
            for angle_bits in [1, 2, 3, 7, 16, 64] {
                let p = uniform::prepare(&ctx, 3, 2, angle_bits).unwrap();
                let state = replay(&p, &[true, true, true, false]);
                for failure_sign in [-1.0, 1.0] {
                    let mut actual = [0.0; 4];
                    let mut target = [0.0; 4];
                    for (i, op) in operators.iter().enumerate() {
                        let probability = table.counts()[i] as f64 / table.denominator() as f64;
                        for k in 0..4 {
                            target[k] += probability * op[k];
                        }
                    }
                    // Explicitly enumerate coherent alias input branches. Their
                    // row/sigma garbage stays orthogonal under the reversible map.
                    for index in 0..4 {
                        for ancilla in 0..2 {
                            for sigma in 0..1_u64 << keep_bits {
                                let weight = state[2 * index + ancilla].powi(2)
                                    / (1_u64 << keep_bits) as f64;
                                let op = if index == 3 {
                                    [failure_sign, 0.0, 0.0, failure_sign]
                                } else {
                                    let row = table.rows()[index];
                                    operators[if sigma < row.keep {
                                        index
                                    } else {
                                        row.alternate
                                    }]
                                };
                                for k in 0..4 {
                                    actual[k] += weight * op[k];
                                }
                            }
                        }
                    }
                    let mut difference = Matrix::zeros(2, 2);
                    for i in 0..2 {
                        for j in 0..2 {
                            difference.set(
                                i,
                                j,
                                lambda.as_hartree() * (actual[2 * i + j] - target[2 * i + j]),
                            );
                        }
                    }
                    let bound = p.flag_preserving_lcu_error(lambda).unwrap().as_hartree();
                    for e in eigh(&ctx, &difference).unwrap().0 {
                        assert!(e.abs() <= bound + 3e-12);
                    }
                }
            }
        }
    }
}

#[test]
fn high_precision_large_registers_are_constant_storage_and_repeatable() {
    let ctx = Ctx::new().with_memory_limit(0);
    for (d, n) in [(3, 2), (7, 3), (19, 6), ((1_u64 << 52) - 1, 52)] {
        let fine = uniform::prepare(&ctx, d, n, 32).unwrap();
        assert!(fine.failure_probability() < 1e-16);
        for bits in [1, 7, 16, 32, 64] {
            let a = uniform::prepare(&ctx, d, n, bits).unwrap();
            let b = uniform::prepare(&ctx, d, n, bits).unwrap();
            assert_eq!(a, b);
            assert_eq!(a.valid_states(), d);
            println!(
                "UNIFORM_FINGERPRINT {d} {n} {bits} {:?} {:?} {:?}",
                a.angle()
                    .map(|x| (x.ideal.to_bits(), x.numerator, x.encoded.to_bits())),
                a.good_amplitudes().map(f64::to_bits),
                a.bad_amplitudes().map(f64::to_bits)
            );
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn domain_cancellation_and_energy_overflow_are_typed_refusals() {
    let ctx = Ctx::new();
    for (d, n, bits) in [
        (0, 0, 1),
        (2, 0, 1),
        (1, 53, 8),
        (1, 0, 0),
        (1, 0, 65),
        (u64::MAX, 52, 64),
        (1, u32::MAX, 8),
    ] {
        assert!(matches!(
            uniform::prepare(&ctx, d, n, bits),
            Err(QError::InvalidInput { .. })
        ));
    }
    let p = uniform::prepare(&ctx, 3, 2, 1).unwrap();
    for value in [-1.0, f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(matches!(
            p.flag_preserving_lcu_error(Energy::hartree(value)),
            Err(QError::InvalidInput { .. })
        ));
    }
    assert_eq!(
        p.flag_preserving_lcu_error(Energy::hartree(0.0))
            .unwrap()
            .as_hartree()
            .to_bits(),
        0.0_f64.to_bits()
    );
    ctx.cancel_token().cancel();
    assert!(matches!(
        uniform::prepare(&ctx, 3, 2, 8),
        Err(QError::Cancelled { .. })
    ));
}
