//! Native DF search; predeclared operator/eigenvalue gate is bound + 2e-12 Ha.
use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_resource::{
    budget,
    encoding::{
        self, BlockEncoding, DoubleFactorization, Inputs,
        df_allocation::{self, Candidate, Outcome, Settings},
        df_precision,
    },
};
use qemicore_tensor::{dense::Matrix, linalg::eigh};

fn matrix(v: [f64; 4]) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, v.to_vec()).unwrap()
}
fn fixture() -> (Matrix<f64>, Matrix<f64>, Vec<Matrix<f64>>) {
    let h = matrix([-0.8, 0.13, 0.13, -0.2]);
    let factors = vec![
        matrix([0.8, 0.2, 0.2, 0.15]),
        matrix([0.1, -0.06, -0.06, -0.3]),
        matrix([0.01, 0.003, 0.003, 0.02]),
    ];
    let mut t = encoding::corrected_one_body_from_vectors(&h, &factors).unwrap();
    t.set(0, 0, t.get(0, 0) + 0.001);
    (h, t, factors)
}
fn settings(target: f64) -> Settings {
    Settings {
        target: Energy::hartree(target),
        fixed_bound: Energy::hartree(0.001),
        thresholds: [0.0, 0.001, 0.03, 0.2, 10.0].map(Energy::hartree).to_vec(),
        min_bits: 1,
        max_bits: 12,
        rotation_bits: 16,
    }
}
fn key(c: &Candidate) -> Option<(u64, u64, u64, usize, usize, usize, u32)> {
    let Outcome::Feasible(v) = c.outcome else {
        return None;
    };
    Some((
        v.toffolis,
        v.logical_qubits,
        v.steps,
        c.rank,
        c.eigenvectors,
        c.threshold_index,
        c.coefficient_bits,
    ))
}

#[test]
fn every_candidate_replays_and_minimization_covers_the_whole_declared_family() {
    let ctx = Ctx::new();
    let (h, t, factors) = fixture();
    let mut later = false;
    for target in [0.02, 0.2, 2.0] {
        let controls = settings(target);
        let result = df_allocation::select(&ctx, &h, &t, &factors, &controls).unwrap();
        assert_eq!(result.settings, controls);
        assert_eq!(result.candidates.len(), 60);
        for (i, c) in result.candidates.iter().enumerate() {
            assert_eq!(c.threshold_index, i / 12);
            assert_eq!(c.coefficient_bits as usize, i % 12 + 1);
            let errors =
                budget::encoding_errors(&ctx, &h, &t, &factors, c.threshold.as_hartree()).unwrap();
            assert_eq!(c.rank, errors.double.rank);
            assert_eq!(c.eigenvectors, errors.double.eigenvectors);
            assert_eq!(
                c.second_factorization_bound.as_hartree().to_bits(),
                errors.second_factorization.magnitude().to_bits()
            );
            assert_eq!(
                c.one_body_bound.as_hartree().to_bits(),
                errors.double_one_body.magnitude().to_bits()
            );
            if c.rank == 0 {
                assert_eq!(c.outcome, Outcome::NoRetainedFactors);
                assert!(
                    c.lambda.is_none()
                        && c.coefficient_bound.is_none()
                        && c.non_qpe_bound.is_none()
                        && c.qpe_precision.is_none()
                );
                continue;
            }
            let nested =
                df_precision::analyze(&ctx, &t, &errors.double, c.coefficient_bits).unwrap();
            assert_eq!(c.lambda, Some(nested.lambda));
            assert_eq!(c.coefficient_bound, Some(nested.bound));
            let used = ((controls.fixed_bound.as_hartree()
                + errors.second_factorization.magnitude())
                + errors.double_one_body.magnitude())
                + nested.bound.as_hartree();
            assert_eq!(
                c.non_qpe_bound.unwrap().as_hartree().to_bits(),
                used.to_bits()
            );
            if let Outcome::Feasible(counts) = c.outcome {
                let qpe = c.qpe_precision.unwrap().as_hartree();
                assert!(qpe > 0.0 && used + qpe <= target);
                let cost = DoubleFactorization {
                    rank: c.rank,
                    eigenvectors: c.eigenvectors,
                    rotation_bits: controls.rotation_bits,
                }
                .cost(&Inputs {
                    spin_orbitals: 4,
                    lambda: nested.lambda.as_hartree(),
                    precision: qpe,
                    coefficient_bits: c.coefficient_bits,
                })
                .unwrap();
                assert_eq!(counts.toffolis, cost.toffolis);
                assert_eq!(counts.toffolis_per_step, cost.toffolis_per_step);
                assert_eq!(counts.logical_qubits, cost.logical_qubits);
                assert_eq!(counts.steps, cost.steps);
                assert_eq!(counts.preparation_rotation_bits, cost.rotation_bits);
            } else {
                assert_eq!(c.outcome, Outcome::AllowanceExhausted);
                assert!(c.qpe_precision.is_none());
            }
        }
        let expected = result
            .candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| key(c).map(|k| (k, i)))
            .min()
            .unwrap()
            .1;
        assert_eq!(result.selected, Some(expected));
        later |= result.candidates.iter().position(|c| key(c).is_some()) != result.selected;
    }
    assert!(
        later,
        "a first-feasible shortcut is not global family minimization"
    );
}

fn hamiltonian(h: &Matrix<f64>, factors: &[Matrix<f64>]) -> Matrix<f64> {
    let mut eri = vec![0.0; 16];
    for p in 0..2 {
        for q in 0..2 {
            for r in 0..2 {
                for s in 0..2 {
                    eri[8 * p + 4 * q + 2 * r + s] =
                        factors.iter().map(|w| w.get(p, q) * w.get(r, s)).sum();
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
fn rotated(values: &[f64], u: &Matrix<f64>) -> Matrix<f64> {
    let mut m = Matrix::zeros(2, 2);
    for p in 0..2 {
        for q in 0..2 {
            m.set(
                p,
                q,
                values
                    .iter()
                    .enumerate()
                    .map(|(i, e)| u.get(p, i) * e * u.get(q, i))
                    .sum(),
            );
        }
    }
    m
}
fn finite_operator(
    ctx: &Ctx,
    t: &Matrix<f64>,
    factors: &[Matrix<f64>],
    c: &Candidate,
) -> Matrix<f64> {
    let retained =
        encoding::DoubleFactorized::from_vectors(ctx, factors, c.threshold.as_hartree()).unwrap();
    let summary = retained.summary();
    let a = df_precision::analyze(ctx, t, summary, c.coefficient_bits).unwrap();
    let (one, u) = eigh(ctx, t).unwrap();
    let mut result = Matrix::zeros(16, 16);
    let identity = Matrix::identity(16);
    for (row, &label) in a.root_labels.iter().enumerate() {
        let (values, rotation) = if label == 0 {
            (&one, &u)
        } else {
            (
                &summary.eigenvalues[label - 1],
                &retained.rotations()[label - 1],
            )
        };
        let branch = df_precision::prepare_branch(ctx, values, c.coefficient_bits).unwrap();
        let operator = centered(&rotated(&branch.normalized, rotation));
        let weight =
            a.lambda.as_hartree() * a.root.counts()[row] as f64 / a.root.denominator() as f64;
        result = if label == 0 {
            result.axpy(weight, &operator).unwrap()
        } else {
            result
                .axpy(2.0 * weight, &operator.matmul(&operator).unwrap())
                .unwrap()
                .axpy(-weight, &identity)
                .unwrap()
        };
    }
    // Restore this candidate independently, not the untruncated reference offset.
    let centering: f64 = summary
        .eigenvalues
        .iter()
        .map(|v| -0.5 * v.iter().sum::<f64>().powi(2))
        .sum();
    let amplification: f64 = summary
        .eigenvalues
        .iter()
        .map(|v| 0.25 * v.iter().map(|e| e.abs()).sum::<f64>().powi(2))
        .sum();
    result
        .axpy(
            t.get(0, 0) + t.get(1, 1) + centering + amplification,
            &identity,
        )
        .unwrap()
}

#[test]
fn composite_bound_covers_every_full_fock_eigenvalue_at_each_candidate_offset() {
    let ctx = Ctx::new();
    let (h, t, factors) = fixture();
    let original = hamiltonian(&h, &factors);
    let spectrum = eigh(&ctx, &original).unwrap().0;
    for bits in [1, 4, 10, 64] {
        let controls = Settings {
            min_bits: bits,
            max_bits: bits,
            ..settings(10.0)
        };
        let search = df_allocation::select(&ctx, &h, &t, &factors, &controls).unwrap();
        for c in search.candidates.iter().filter(|c| c.rank > 0) {
            let finite = finite_operator(&ctx, &t, &factors, c);
            let bound = (c.second_factorization_bound.as_hartree() + c.one_body_bound.as_hartree())
                + c.coefficient_bound.unwrap().as_hartree();
            for error in eigh(&ctx, &finite.axpy(-1.0, &original).unwrap())
                .unwrap()
                .0
            {
                assert!(error.abs() <= bound + 2e-12);
            }
            for (a, b) in eigh(&ctx, &finite).unwrap().0.iter().zip(&spectrum) {
                assert!((a - b).abs() <= bound + 2e-12);
            }
        }
    }
}

#[test]
fn empty_factorizations_exhausted_allowance_and_count_overflow_are_distinct() {
    let ctx = Ctx::new();
    let (h, t, factors) = fixture();
    let result = df_allocation::select(&ctx, &h, &t, &factors, &settings(0.0005)).unwrap();
    assert!(result.selected.is_none());
    assert!(
        result
            .candidates
            .iter()
            .filter(|c| c.rank > 0)
            .all(|c| c.outcome == Outcome::AllowanceExhausted)
    );
    assert!(
        result
            .candidates
            .iter()
            .any(|c| c.outcome == Outcome::NoRetainedFactors)
    );
    // Dyadic exact factors leave zero non-QPE error, isolating count overflow.
    let h = matrix([-1.0, 0.0, 0.0, -1.0]);
    let t = matrix([0.5, 0.0, 0.0, 0.5]);
    let factors = vec![Matrix::identity(2)];
    let mut controls = Settings {
        fixed_bound: Energy::hartree(0.0),
        thresholds: vec![Energy::hartree(0.0)],
        min_bits: 1,
        max_bits: 1,
        ..settings(1e-300)
    };
    let result = df_allocation::select(&ctx, &h, &t, &factors, &controls).unwrap();
    assert_eq!(
        result.candidates[0]
            .non_qpe_bound
            .unwrap()
            .as_hartree()
            .to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(result.candidates[0].outcome, Outcome::CostUnavailable);
    assert!(result.selected.is_none());
    controls.target = Energy::hartree(f64::from_bits(1));
    assert_eq!(
        df_allocation::select(&ctx, &h, &t, &factors, &controls)
            .unwrap()
            .candidates[0]
            .outcome,
        Outcome::CostUnavailable
    );
    // The opposite extreme must not turn overflow in 2*precision into a
    // zero-step or unavailable estimate for an otherwise supported candidate.
    controls.target = Energy::hartree(f64::MAX);
    let large = df_allocation::select(&ctx, &h, &t, &factors, &controls).unwrap();
    let Outcome::Feasible(counts) = large.candidates[0].outcome else {
        panic!("a large finite allowance still has a supported one-step cost");
    };
    assert_eq!(large.selected, Some(0));
    assert_eq!(counts.steps, 1);
    assert!(counts.toffolis > 0);
}

#[test]
fn domains_size_arithmetic_and_live_history_cancellation_are_checked() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, event: &Progress) {
            if event.stage.ends_with("/allocation-test") {
                self.0.cancel_token().cancel();
            }
        }
    }
    let (h, t, factors) = fixture();
    let ctx = Ctx::new();
    for thresholds in [
        vec![],
        vec![-1.0],
        vec![f64::NAN],
        vec![f64::INFINITY],
        vec![0.1, 0.1],
        vec![0.2, 0.1],
    ] {
        let controls = Settings {
            thresholds: thresholds.into_iter().map(Energy::hartree).collect(),
            ..settings(1.0)
        };
        assert!(df_allocation::select(&ctx, &h, &t, &factors, &controls).is_err());
    }
    for (min_bits, max_bits, rotation_bits) in
        [(0, 1, 16), (2, 1, 16), (1, 65, 16), (1, 1, 2), (1, 1, 65)]
    {
        let controls = Settings {
            min_bits,
            max_bits,
            rotation_bits,
            ..settings(1.0)
        };
        assert!(df_allocation::select(&ctx, &h, &t, &factors, &controls).is_err());
    }
    assert!(df_allocation::workspace_bytes(usize::MAX, usize::MAX, &settings(1.0)).is_err());
    assert!(
        df_allocation::select(&ctx, &h, &Matrix::zeros(3, 3), &factors, &settings(1.0)).is_err()
    );
    let mut bad = h.clone();
    bad.set(0, 1, f64::NAN);
    assert!(df_allocation::select(&ctx, &bad, &t, &factors, &settings(1.0)).is_err());
    // A large retained history is admitted and stays charged until drop, even
    // when its empty-factor candidates need no coefficient-table allocation.
    let controls = Settings {
        thresholds: (0..65)
            .map(|i| Energy::hartree(10.0 + f64::from(i)))
            .collect(),
        max_bits: 64,
        ..settings(1.0)
    };
    let bytes = df_allocation::workspace_bytes(2, factors.len(), &controls).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    let result = df_allocation::select(&exact, &h, &t, &factors, &controls).unwrap();
    assert_eq!(exact.memory().used(), 65 * 64 * 256);
    assert!(result.selected.is_none());
    drop(result);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        df_allocation::select(&short, &h, &t, &factors, &controls),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let base = Ctx::new();
    let cancelling = base
        .clone()
        .with_progress(Arc::new(Cancel(base)))
        .child("allocation-test");
    assert!(matches!(
        df_allocation::select(&cancelling, &h, &t, &factors, &controls),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(cancelling.memory().used(), 0);
}

#[test]
fn energy_controls_refuse_invalid_values_and_rotation_width_only_changes_costs() {
    let (h, t, factors) = fixture();
    let ctx = Ctx::new();
    for (target, fixed) in [
        (0.0, 0.0),
        (-1.0, 0.0),
        (f64::NAN, 0.0),
        (f64::INFINITY, 0.0),
        (1.0, -1.0),
        (1.0, f64::NAN),
        (1.0, f64::INFINITY),
    ] {
        let controls = Settings {
            target: Energy::hartree(target),
            fixed_bound: Energy::hartree(fixed),
            ..settings(1.0)
        };
        assert!(matches!(
            df_allocation::select(&ctx, &h, &t, &factors, &controls),
            Err(QError::InvalidInput { .. })
        ));
    }
    let cheap = Settings {
        min_bits: 10,
        max_bits: 10,
        rotation_bits: 3,
        ..settings(2.0)
    };
    let fine = Settings {
        rotation_bits: 64,
        ..cheap.clone()
    };
    let a = df_allocation::select(&ctx, &h, &t, &factors, &cheap).unwrap();
    let b = df_allocation::select(&ctx, &h, &t, &factors, &fine).unwrap();
    assert!(a.selected.is_some() && b.selected.is_some());
    for (a, b) in a.candidates.iter().zip(&b.candidates) {
        assert_eq!(a.lambda, b.lambda);
        assert_eq!(a.coefficient_bound, b.coefficient_bound);
        assert_eq!(a.non_qpe_bound, b.non_qpe_bound);
        assert_eq!(a.qpe_precision, b.qpe_precision);
        if let (Outcome::Feasible(a), Outcome::Feasible(b)) = (a.outcome, b.outcome) {
            assert!(b.toffolis >= a.toffolis);
        } else {
            assert_eq!(a.outcome, b.outcome);
        }
    }
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        df_allocation::select(&cancelled, &h, &t, &factors, &cheap),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(cancelled.memory().used(), 0);
}

#[test]
fn physical_scaling_and_repeated_search_preserve_selection_and_costs() {
    let (h, t, factors) = fixture();
    let controls = settings(0.2);
    let compute = || {
        let ctx = Ctx::new();
        let result = df_allocation::select(&ctx, &h, &t, &factors, &controls).unwrap();
        (result.candidates.clone(), result.selected)
    };
    let original = compute();
    assert_eq!(original, compute());
    // As in df_precision, compare --nocapture output from separate native
    // executions with RAYON_NUM_THREADS=1/2/8. Record every field, using bits
    // rather than floating-point equality so signed zeros remain distinct.
    println!("DF_ALLOCATION_FINGERPRINT selected {:?}", original.1);
    for c in &original.0 {
        let bits = [
            Some(c.threshold),
            c.lambda,
            Some(c.second_factorization_bound),
            Some(c.one_body_bound),
            c.coefficient_bound,
            c.non_qpe_bound,
            c.qpe_precision,
        ]
        .map(|e| e.map(|v| v.as_hartree().to_bits()));
        println!(
            "DF_ALLOCATION_FINGERPRINT {} {} {} {} {:?} {:?}",
            c.threshold_index, c.rank, c.eigenvectors, c.coefficient_bits, bits, c.outcome
        );
    }
    let scaled = |m: &Matrix<f64>, factor| {
        Matrix::from_col_major(2, 2, m.as_slice().iter().map(|x| x * factor).collect()).unwrap()
    };
    let scaled_controls = Settings {
        target: Energy::hartree(0.8),
        fixed_bound: Energy::hartree(0.004),
        thresholds: controls
            .thresholds
            .iter()
            .map(|e| Energy::hartree(4.0 * e.as_hartree()))
            .collect(),
        ..controls
    };
    let ctx = Ctx::new();
    let result = df_allocation::select(
        &ctx,
        &scaled(&h, 4.0),
        &scaled(&t, 4.0),
        &factors.iter().map(|w| scaled(w, 2.0)).collect::<Vec<_>>(),
        &scaled_controls,
    )
    .unwrap();
    assert_eq!(result.selected, original.1);
    for (a, b) in result.candidates.iter().zip(&original.0) {
        assert_eq!(a.outcome, b.outcome);
        assert_eq!(a.rank, b.rank);
        assert_eq!(a.eigenvectors, b.eigenvectors);
        assert_eq!(
            a.non_qpe_bound,
            b.non_qpe_bound
                .map(|e| Energy::hartree(4.0 * e.as_hartree()))
        );
        assert_eq!(
            a.lambda,
            b.lambda.map(|e| Energy::hartree(4.0 * e.as_hartree()))
        );
    }
}
