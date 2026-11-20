//! Joint allocations checked against independent candidates and full-Fock operators.
use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_resource::encoding::{
    self, BlockEncoding, Inputs, SingleFactorization,
    allocation::{self, Candidate, Outcome, Settings},
    sf_precision,
};
use qemicore_tensor::{dense::Matrix, linalg::eigh};

fn matrix(values: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, values.to_vec()).unwrap()
}
fn fixture() -> (Matrix<f64>, Matrix<f64>, Vec<Matrix<f64>>) {
    let h = matrix([-0.8, 0.13, 0.13, -0.2]);
    let vectors = vec![
        matrix([0.8, 0.2, 0.2, 0.15]),
        matrix([0.1, -0.06, -0.06, -0.3]),
        matrix([0.01, 0.003, 0.003, 0.02]),
    ];
    let mut t = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
    // Exercise the fixed-T-prime shift even at the full prefix.
    t.set(0, 0, t.get(0, 0) + 0.001);
    (h, t, vectors)
}
fn settings(target: f64) -> Settings {
    Settings {
        target: Energy::hartree(target),
        fixed_bound: Energy::hartree(0.001),
        min_rank: 1,
        max_rank: 3,
        min_bits: 1,
        max_bits: 16,
    }
}
fn key(candidate: &Candidate) -> Option<(u64, u64, u64, usize, u32)> {
    let Outcome::Feasible(cost) = candidate.outcome else {
        return None;
    };
    Some((
        cost.toffolis,
        cost.logical_qubits,
        cost.steps,
        candidate.rank,
        candidate.coefficient_bits,
    ))
}

#[test]
fn every_candidate_replays_and_selection_is_global_not_first_feasible() {
    let ctx = Ctx::new();
    let (h, t, vectors) = fixture();
    let mut chose_later = false;
    let mut ranks = std::collections::BTreeSet::new();
    for target in [0.006, 0.05, 0.2, 1.0] {
        let controls = settings(target);
        let search = allocation::select(&ctx, &h, &t, &vectors, controls).unwrap();
        assert_eq!(search.candidates.len(), 48);
        for (index, candidate) in search.candidates.iter().enumerate() {
            assert_eq!(candidate.rank, index / 16 + 1);
            assert_eq!(candidate.coefficient_bits as usize, index % 16 + 1);
            let prefix = &vectors[..candidate.rank];
            let nested =
                sf_precision::analyze(&ctx, &t, prefix, candidate.coefficient_bits).unwrap();
            assert_eq!(candidate.lambda, nested.lambda);
            assert_eq!(candidate.coefficient_bound, nested.bound);
            let dropped: f64 = vectors[candidate.rank..]
                .iter()
                .map(|w| 2.0 * w.as_slice().iter().map(|x| x.abs()).sum::<f64>().powi(2))
                .sum();
            assert!((candidate.discarded_bound.as_hartree() - dropped).abs() < 2e-12);
            let corrected = encoding::corrected_one_body_from_vectors(&h, prefix).unwrap();
            let shift: f64 = t
                .as_slice()
                .iter()
                .zip(corrected.as_slice())
                .map(|(a, b)| 2.0 * (a - b).abs())
                .sum();
            assert!((candidate.one_body_bound.as_hartree() - shift).abs() < 2e-12);
            if let Outcome::Feasible(counts) = candidate.outcome {
                let precision = candidate.qpe_precision.unwrap().as_hartree();
                assert!(precision > 0.0);
                assert!(candidate.non_qpe_bound.as_hartree() + precision <= target);
                let replay = SingleFactorization {
                    rank: candidate.rank,
                }
                .cost(&Inputs {
                    spin_orbitals: 4,
                    lambda: candidate.lambda.as_hartree(),
                    precision,
                    coefficient_bits: candidate.coefficient_bits,
                })
                .unwrap();
                assert_eq!(counts.toffolis, replay.toffolis);
                assert_eq!(counts.steps, replay.steps);
                assert_eq!(counts.logical_qubits, replay.logical_qubits);
                assert_eq!(counts.toffolis_per_step, replay.toffolis_per_step);
                assert_eq!(counts.preparation_rotation_bits, replay.rotation_bits);
            } else {
                assert_eq!(candidate.outcome, Outcome::AllowanceExhausted);
                assert!(candidate.qpe_precision.is_none());
            }
        }
        let best = search
            .candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| key(c).map(|k| (k, i)))
            .min()
            .unwrap()
            .1;
        assert_eq!(search.selected, Some(best));
        let first = search
            .candidates
            .iter()
            .position(|c| key(c).is_some())
            .unwrap();
        chose_later |= best != first;
        ranks.insert(search.candidates[best].rank);
    }
    assert!(
        chose_later,
        "first feasible is not generally the cheapest allocation"
    );
    assert!(
        ranks.len() > 1,
        "allowance must affect rank as well as width/QPE"
    );
}

fn hamiltonian(h: &Matrix<f64>, vectors: &[Matrix<f64>]) -> Matrix<f64> {
    let mut eri = vec![0.0; 16];
    for p in 0..2 {
        for q in 0..2 {
            for r in 0..2 {
                for s in 0..2 {
                    eri[8 * p + 4 * q + 2 * r + s] =
                        vectors.iter().map(|w| w.get(p, q) * w.get(r, s)).sum();
                }
            }
        }
    }
    qemicore_ops::jordan_wigner::hamiltonian(h, &eri)
        .unwrap()
        .to_matrix()
        .unwrap()
}
fn centered(m: &Matrix<f64>) -> Matrix<f64> {
    hamiltonian(m, &[])
        .axpy(-m.get(0, 0) - m.get(1, 1), &Matrix::identity(16))
        .unwrap()
}
fn finite_operator(ctx: &Ctx, t: &Matrix<f64>, vectors: &[Matrix<f64>], bits: u32) -> Matrix<f64> {
    let nested = sf_precision::analyze(ctx, t, vectors, bits).unwrap();
    let mut result = Matrix::zeros(16, 16);
    let identity = Matrix::identity(16);
    for (i, matrix) in std::iter::once(t).chain(vectors).enumerate() {
        let prepared = sf_precision::prepare_branch(ctx, matrix, bits).unwrap();
        let c = centered(&prepared.normalized);
        let weight = nested.lambda.as_hartree() * nested.root.counts()[i] as f64
            / nested.root.denominator() as f64;
        result = if i == 0 {
            result.axpy(weight, &c).unwrap()
        } else {
            result
                .axpy(2.0 * weight, &c.matmul(&c).unwrap())
                .unwrap()
                .axpy(-weight, &identity)
                .unwrap()
        };
    }
    // Independently restore the SF scalar; no DF eigensolve belongs in this
    // oracle, especially for tiny antisymmetric residues projected by SF.
    let centering = vectors
        .iter()
        .map(|w| {
            let trace = w.get(0, 0) + w.get(1, 1);
            -0.5 * trace * trace
        })
        .sum::<f64>();
    let amplification = vectors
        .iter()
        .map(|w| {
            let norm = w.as_slice().iter().map(|v| v.abs()).sum::<f64>();
            0.25 * norm * norm
        })
        .sum::<f64>();
    let offset = t.get(0, 0) + t.get(1, 1) + centering + amplification;
    result.axpy(offset, &identity).unwrap()
}

#[test]
fn composite_bound_covers_full_fock_operator_and_every_eigenvalue_at_candidate_offset() {
    let ctx = Ctx::new();
    let (h, t, vectors) = fixture();
    let reference = hamiltonian(&h, &vectors);
    let spectrum = eigh(&ctx, &reference).unwrap().0;
    for bits in [1, 4, 10, 64] {
        let controls = Settings {
            min_bits: bits,
            max_bits: bits,
            ..settings(1.0)
        };
        let search = allocation::select(&ctx, &h, &t, &vectors, controls).unwrap();
        for c in &search.candidates {
            let finite = finite_operator(&ctx, &t, &vectors[..c.rank], bits);
            let bound = c.discarded_bound.as_hartree()
                + c.one_body_bound.as_hartree()
                + c.coefficient_bound.as_hartree();
            for value in eigh(&ctx, &finite.axpy(-1.0, &reference).unwrap())
                .unwrap()
                .0
            {
                assert!(value.abs() <= bound + 2e-12);
            }
            for (a, b) in eigh(&ctx, &finite).unwrap().0.iter().zip(&spectrum) {
                assert!((a - b).abs() <= bound + 2e-12);
            }
        }
    }
}

#[test]
fn exhausted_allowance_unrepresentable_cost_and_extreme_phase_precision_are_distinct() {
    let ctx = Ctx::new();
    let (h, t, vectors) = fixture();
    let exhausted = allocation::select(&ctx, &h, &t, &vectors, settings(0.0005)).unwrap();
    assert!(exhausted.selected.is_none());
    assert!(
        exhausted
            .candidates
            .iter()
            .all(|c| c.outcome == Outcome::AllowanceExhausted)
    );
    // Exact dyadic nested tables and exact full-prefix correction leave zero
    // modeled non-QPE error, isolating the logical-count representability guard.
    let h = matrix([-1.0, 0.0, 0.0, -1.0]);
    let t = matrix([0.5, 0.0, 0.0, 0.5]);
    let vectors = vec![Matrix::identity(2)];
    let controls = Settings {
        fixed_bound: Energy::hartree(0.0),
        max_rank: 1,
        max_bits: 1,
        ..settings(1e-300)
    };
    let tiny = allocation::select(&ctx, &h, &t, &vectors, controls).unwrap();
    assert!(tiny.selected.is_none());
    assert_eq!(
        tiny.candidates[0].non_qpe_bound.as_hartree().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(tiny.candidates[0].outcome, Outcome::CostUnavailable);
    assert!(tiny.candidates[0].qpe_precision.is_some());
    let huge = allocation::select(
        &ctx,
        &h,
        &t,
        &vectors,
        Settings {
            target: Energy::hartree(1e308),
            ..controls
        },
    )
    .unwrap();
    assert_eq!(huge.selected, Some(0));
    let Outcome::Feasible(counts) = huge.candidates[0].outcome else {
        panic!("feasible")
    };
    assert_eq!(counts.steps, 1);
    assert!(counts.toffolis > 0);
    let balanced = SingleFactorization { rank: 1 }
        .cost(&Inputs {
            spin_orbitals: 4,
            lambda: 1e308,
            precision: 1e308,
            coefficient_bits: 1,
        })
        .unwrap();
    assert_eq!(balanced.steps, 2);
}

#[test]
fn accepted_antisymmetric_residue_uses_the_same_hermitian_operator_as_preparation() {
    let ctx = Ctx::new();
    let s = 1e-10;
    let h = Matrix::zeros(2, 2);
    let vectors = vec![matrix([s, -s, s, s])];
    let t = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
    let controls = Settings {
        min_rank: 1,
        max_rank: 1,
        min_bits: 64,
        max_bits: 64,
        target: Energy::hartree(1.0),
        fixed_bound: Energy::hartree(0.0),
    };
    let result = allocation::select(&ctx, &h, &t, &vectors, controls).unwrap();
    let candidate = result.candidates[0];
    // A(W) differs from A(S(W)); omitting that difference would give zero.
    assert!((candidate.one_body_bound.as_hartree() - 2e-20).abs() < 1e-30);
    // With S(W)=s I and h=0, the exact reference is s² N(N-1)/2.
    // Construct it directly: the generic JW helper intentionally prunes
    // coefficients below 1e-12, larger than this entire fixture.
    let mut reference = Matrix::zeros(16, 16);
    for state in 0_usize..16 {
        let electrons = f64::from(state.count_ones());
        reference.set(state, state, 0.5 * s * s * electrons * (electrons - 1.0));
    }
    let finite = finite_operator(&ctx, &t, &vectors, 64);
    for value in eigh(&ctx, &finite.axpy(-1.0, &reference).unwrap())
        .unwrap()
        .0
    {
        assert!(
            value.abs() <= candidate.non_qpe_bound.as_hartree() + 1e-30,
            "eigenvalue shift {value:e} exceeds candidate {candidate:?}"
        );
    }
}

#[test]
fn inclusive_windows_and_supplied_factor_order_are_not_silently_changed() {
    let ctx = Ctx::new();
    let (h, t, vectors) = fixture();
    let controls = Settings {
        min_rank: 2,
        max_rank: 2,
        min_bits: 5,
        max_bits: 7,
        ..settings(1.0)
    };
    let search = allocation::select(&ctx, &h, &t, &vectors, controls).unwrap();
    assert_eq!(search.candidates.len(), 3);
    assert_eq!(
        search
            .candidates
            .iter()
            .map(|c| (c.rank, c.coefficient_bits))
            .collect::<Vec<_>>(),
        vec![(2, 5), (2, 6), (2, 7)]
    );
    let mut reversed = vectors.clone();
    reversed.reverse();
    let changed = allocation::select(&ctx, &h, &t, &reversed, controls).unwrap();
    assert_ne!(
        search.candidates[0].discarded_bound,
        changed.candidates[0].discarded_bound
    );
}

#[test]
fn domains_arithmetic_memory_and_cancellation_fail_closed() {
    let ctx = Ctx::new();
    let (h, t, vectors) = fixture();
    for controls in [
        Settings {
            min_rank: 0,
            ..settings(1.0)
        },
        Settings {
            min_rank: 3,
            max_rank: 2,
            ..settings(1.0)
        },
        Settings {
            max_rank: 4,
            ..settings(1.0)
        },
        Settings {
            min_bits: 0,
            ..settings(1.0)
        },
        Settings {
            max_bits: 65,
            ..settings(1.0)
        },
        Settings {
            min_bits: 20,
            ..settings(1.0)
        },
        Settings {
            target: Energy::hartree(f64::NAN),
            ..settings(1.0)
        },
        Settings {
            fixed_bound: Energy::hartree(-1.0),
            ..settings(1.0)
        },
    ] {
        assert!(allocation::select(&ctx, &h, &t, &vectors, controls).is_err());
    }
    assert!(allocation::workspace_bytes(usize::MAX, 3, settings(1.0)).is_err());
    let overflow = Settings {
        max_rank: usize::MAX,
        max_bits: 64,
        ..settings(1.0)
    };
    assert!(allocation::workspace_bytes(2, usize::MAX, overflow).is_err());
    for bad in [
        Matrix::zeros(2, 1),
        matrix([1.0, 0.1, 0.3, 1.0]),
        matrix([f64::NAN, 0.0, 0.0, 1.0]),
        matrix([1e200, 0.0, 0.0, 1.0]),
    ] {
        assert!(
            allocation::select(
                &ctx,
                &h,
                &t,
                &[bad, vectors[1].clone(), vectors[2].clone()],
                settings(1.0)
            )
            .is_err()
        );
    }
    let bytes = allocation::workspace_bytes(2, 3, settings(1.0)).unwrap();
    let limited = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        allocation::select(&limited, &h, &t, &vectors, settings(1.0)),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(limited.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert!(matches!(
        allocation::select(&ctx, &h, &t, &vectors, settings(1.0)),
        Err(QError::Cancelled { .. })
    ));
}

#[test]
fn history_retention_is_admitted_and_released_without_retaining_each_operator() {
    let h = matrix([-1.0, 0.0, 0.0, -1.0]);
    let vectors = vec![matrix([0.125, 0.0, 0.0, 0.125]); 65];
    let t = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
    let controls = Settings {
        max_rank: 65,
        max_bits: 64,
        ..settings(100.0)
    };
    let bytes = allocation::workspace_bytes(2, 65, controls).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let search = allocation::select(&ctx, &h, &t, &vectors, controls).unwrap();
    assert_eq!(search.candidates.len(), 65 * 64);
    assert!(ctx.memory().used() >= 65 * 64 * 256);
    drop(search);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn physical_scaling_preserves_the_selected_allocation() {
    let (h, t, vectors) = fixture();
    let original_ctx = Ctx::new();
    let original_search =
        allocation::select(&original_ctx, &h, &t, &vectors, settings(0.2)).unwrap();
    let original = (original_search.selected, original_search.candidates.clone());
    // A nocapture run at 1/2/8 Rayon threads can compare this exact record without
    // introducing a direct Rayon dependency solely for the test harness.
    println!("allocation-reference: {original:?}");
    let scale = |m: &Matrix<f64>, factor: f64| {
        Matrix::from_col_major(2, 2, m.as_slice().iter().map(|v| factor * v).collect()).unwrap()
    };
    let scaled_vectors: Vec<_> = vectors.iter().map(|w| scale(w, 2.0)).collect();
    let ctx = Ctx::new();
    let a = allocation::select(
        &ctx,
        &scale(&h, 4.0),
        &scale(&t, 4.0),
        &scaled_vectors,
        Settings {
            target: Energy::hartree(0.8),
            fixed_bound: Energy::hartree(0.004),
            ..settings(0.2)
        },
    )
    .unwrap();
    assert_eq!(a.selected, original.0);
    for (scaled, base) in a.candidates.iter().zip(&original.1) {
        assert_eq!(scaled.outcome, base.outcome);
        assert_eq!(
            scaled.non_qpe_bound.as_hartree().to_bits(),
            (4.0 * base.non_qpe_bound.as_hartree()).to_bits()
        );
        assert_eq!(
            scaled.qpe_precision.map(|v| v.as_hartree().to_bits()),
            base.qpe_precision.map(|v| (4.0 * v.as_hartree()).to_bits())
        );
    }
}

#[test]
fn live_candidate_progress_cancellation_cannot_return_a_partial_optimum() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, event: &Progress) {
            if !event.stage.contains("sf-allocation-coefficients") {
                self.0.cancel_token().cancel();
            }
        }
    }
    let base = Ctx::new();
    let ctx = base.clone().with_progress(Arc::new(Cancel(base)));
    let (h, t, vectors) = fixture();
    assert!(matches!(
        allocation::select(&ctx, &h, &t, &vectors, settings(1.0)),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}
