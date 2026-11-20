//! Predeclared full-Fock operator/eigenvalue gate: modeled bound + 2e-12 Ha.
use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_resource::{
    budget,
    encoding::{
        self, BlockEncoding, DoubleFactorization, Inputs,
        df_allocation::{
            self, Outcome,
            rotations::{self, Candidate, Settings},
        },
        df_precision, df_rotation, givens,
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
    ];
    let mut t = encoding::corrected_one_body_from_vectors(&h, &factors).unwrap();
    t.set(0, 0, t.get(0, 0) + 0.001);
    (h, t, factors)
}

fn settings(target: f64) -> Settings {
    Settings {
        target: Energy::hartree(target),
        fixed_bound: Energy::hartree(0.001),
        thresholds: [0.0, 0.03, 10.0].map(Energy::hartree).to_vec(),
        min_bits: 2,
        max_bits: 8,
        min_rotation_bits: 3,
        max_rotation_bits: 10,
    }
}

type Key = (u64, u64, u64, usize, usize, usize, u32, u32);
fn key(c: &Candidate) -> Option<Key> {
    let a = c.allocation;
    let Outcome::Feasible(k) = a.outcome else {
        return None;
    };
    Some((
        k.toffolis,
        k.logical_qubits,
        k.steps,
        a.rank,
        a.eigenvectors,
        a.threshold_index,
        a.coefficient_bits,
        c.rotation_bits,
    ))
}

#[test]
fn every_threshold_coefficient_angle_triple_replays_and_is_considered_for_selection() {
    let ctx = Ctx::new();
    let (h, t, factors) = fixture();
    let mut selected_after_first = false;
    for target in [0.2, 2.0, 10.0] {
        let s = settings(target);
        let result = rotations::select(&ctx, &h, &t, &factors, &s).unwrap();
        assert_eq!(result.settings, s);
        assert_eq!(result.candidates.len(), 3 * 7 * 8);
        for (index, c) in result.candidates.iter().enumerate() {
            let a = &c.allocation;
            assert_eq!(a.threshold_index, index / 56);
            assert_eq!(a.coefficient_bits as usize, (index / 8) % 7 + 2);
            assert_eq!(c.rotation_bits as usize, index % 8 + 3);
            let errors =
                budget::encoding_errors(&ctx, &h, &t, &factors, a.threshold.as_hartree()).unwrap();
            assert_eq!(
                (a.rank, a.eigenvectors),
                (errors.double.rank, errors.double.eigenvectors)
            );
            assert_eq!(
                a.second_factorization_bound.as_hartree().to_bits(),
                errors.second_factorization.magnitude().to_bits()
            );
            assert_eq!(
                a.one_body_bound.as_hartree().to_bits(),
                errors.double_one_body.magnitude().to_bits()
            );
            if a.rank == 0 {
                assert_eq!(a.outcome, Outcome::NoRetainedFactors);
                assert!(
                    c.rotation_bound.is_none()
                        && a.non_qpe_bound.is_none()
                        && a.qpe_precision.is_none()
                );
                continue;
            }
            let native = df_rotation::analyze_vectors(
                &ctx,
                &t,
                &factors,
                &errors.double,
                a.coefficient_bits,
                c.rotation_bits,
            )
            .unwrap();
            assert_eq!(a.lambda, Some(native.coefficients.lambda));
            assert_eq!(a.coefficient_bound, Some(native.coefficients.bound));
            assert_eq!(c.rotation_bound, Some(native.rotation_bound));
            let used = (((s.fixed_bound.as_hartree() + errors.second_factorization.magnitude())
                + errors.double_one_body.magnitude())
                + native.coefficients.bound.as_hartree())
                + native.rotation_bound.as_hartree();
            assert_eq!(
                a.non_qpe_bound.unwrap().as_hartree().to_bits(),
                used.to_bits()
            );
            check_cost(c, used, target);
        }
        let best = result
            .candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| key(c).map(|k| (k, i)))
            .min()
            .unwrap()
            .1;
        assert_eq!(result.selected, Some(best));
        selected_after_first |=
            result.candidates.iter().position(|c| key(c).is_some()) != result.selected;
    }
    assert!(
        selected_after_first,
        "must minimize all feasible costs, not stop at first success"
    );
    assert_eq!(ctx.memory().used(), 0);
}

fn check_cost(c: &Candidate, used: f64, target: f64) {
    let a = &c.allocation;
    if let Outcome::Feasible(counts) = a.outcome {
        let precision = a.qpe_precision.unwrap().as_hartree();
        assert!(precision > 0.0 && used + precision <= target);
        let cost = DoubleFactorization {
            rank: a.rank,
            eigenvectors: a.eigenvectors,
            rotation_bits: c.rotation_bits,
        }
        .cost(&Inputs {
            spin_orbitals: 4,
            lambda: a.lambda.unwrap().as_hartree(),
            precision,
            coefficient_bits: a.coefficient_bits,
        })
        .unwrap();
        assert_eq!(
            (
                counts.toffolis,
                counts.steps,
                counts.logical_qubits,
                counts.toffolis_per_step,
                counts.preparation_rotation_bits
            ),
            (
                cost.toffolis,
                cost.steps,
                cost.logical_qubits,
                cost.toffolis_per_step,
                cost.rotation_bits
            )
        );
    } else {
        assert_eq!(a.outcome, Outcome::AllowanceExhausted);
        assert!(a.qpe_precision.is_none());
    }
}

fn operator(h: &Matrix<f64>, factors: &[Matrix<f64>]) -> Matrix<f64> {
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

fn finite_operator(
    ctx: &Ctx,
    t: &Matrix<f64>,
    factors: &[Matrix<f64>],
    c: &Candidate,
) -> Matrix<f64> {
    let a = &c.allocation;
    let retained =
        encoding::DoubleFactorized::from_vectors(ctx, factors, a.threshold.as_hartree()).unwrap();
    let summary = retained.summary();
    let coefficient = df_precision::analyze(ctx, t, summary, a.coefficient_bits).unwrap();
    let (values, rotation) = eigh(ctx, t).unwrap();
    let id = Matrix::identity(16);
    let mut result = Matrix::zeros(16, 16);
    for (i, (values, u)) in std::iter::once((&values, &rotation))
        .chain(summary.eigenvalues.iter().zip(retained.rotations()))
        .enumerate()
    {
        let branch = df_precision::prepare_branch(ctx, values, a.coefficient_bits).unwrap();
        let mut m = Matrix::zeros(2, 2);
        for (j, &b) in branch.normalized.iter().enumerate() {
            let orbital =
                givens::prepare(ctx, &[u.get(0, j), u.get(1, j)], c.rotation_bits).unwrap();
            for p in 0..2 {
                for q in 0..2 {
                    m.set(
                        p,
                        q,
                        m.get(p, q) + b * orbital.encoded()[p] * orbital.encoded()[q],
                    );
                }
            }
        }
        let centered = operator(&m, &[])
            .axpy(-m.get(0, 0) - m.get(1, 1), &id)
            .unwrap();
        let weight = coefficient.branches[i].encoded_weight;
        result = if i == 0 {
            result.axpy(weight, &centered).unwrap()
        } else {
            result
                .axpy(2.0 * weight, &centered.matmul(&centered).unwrap())
                .unwrap()
                .axpy(-weight, &id)
                .unwrap()
        };
    }
    // Independent ideal restoration from this threshold's spectral traces, not
    // the original factors' scalar and not the rounded orbitals' measured trace.
    let scalar = t.get(0, 0)
        + t.get(1, 1)
        + summary
            .eigenvalues
            .iter()
            .map(|v| -0.5 * v.iter().sum::<f64>().powi(2))
            .sum::<f64>()
        + summary
            .eigenvalues
            .iter()
            .map(|v| 0.25 * v.iter().map(|x| x.abs()).sum::<f64>().powi(2))
            .sum::<f64>();
    result.axpy(scalar, &id).unwrap()
}

#[test]
fn total_model_bounds_finite_rotated_operators_and_every_full_fock_eigenvalue() {
    let ctx = Ctx::new();
    let (h, t, factors) = fixture();
    let original = operator(&h, &factors);
    let spectrum = eigh(&ctx, &original).unwrap().0;
    for cb in [1, 10, 64] {
        for rb in [3, 8, 64] {
            let s = Settings {
                fixed_bound: Energy::hartree(0.0),
                min_bits: cb,
                max_bits: cb,
                min_rotation_bits: rb,
                max_rotation_bits: rb,
                ..settings(100.0)
            };
            let result = rotations::select(&ctx, &h, &t, &factors, &s).unwrap();
            for c in result.candidates.iter().filter(|c| c.allocation.rank > 0) {
                let finite = finite_operator(&ctx, &t, &factors, c);
                let bound = c.allocation.non_qpe_bound.unwrap().as_hartree();
                for error in eigh(&ctx, &finite.axpy(-1.0, &original).unwrap())
                    .unwrap()
                    .0
                {
                    assert!(
                        error.abs() <= bound + 2e-12,
                        "cb={cb} rb={rb}: {error} > {bound}"
                    );
                }
                for (a, b) in eigh(&ctx, &finite).unwrap().0.iter().zip(&spectrum) {
                    assert!((a - b).abs() <= bound + 2e-12);
                }
            }
        }
    }
}

#[test]
fn angle_error_changes_allowance_instead_of_only_changing_costs() {
    let ctx = Ctx::new();
    let (h, t, factors) = fixture();
    let s = Settings {
        min_bits: 16,
        max_bits: 16,
        thresholds: vec![Energy::hartree(0.0)],
        min_rotation_bits: 3,
        max_rotation_bits: 64,
        ..settings(10.0)
    };
    let result = rotations::select(&ctx, &h, &t, &factors, &s).unwrap();
    let coarse = result.candidates.first().unwrap();
    let fine = result.candidates.last().unwrap();
    assert!(coarse.rotation_bound.unwrap().as_hartree() > 1e-5);
    assert!(fine.rotation_bound.unwrap().as_hartree() < 2e-12);
    assert_eq!(
        coarse.allocation.coefficient_bound,
        fine.allocation.coefficient_bound
    );
    assert!(
        coarse.allocation.qpe_precision.unwrap().as_hartree()
            < fine.allocation.qpe_precision.unwrap().as_hartree()
    );
    let fixed = df_allocation::Settings {
        target: s.target,
        fixed_bound: s.fixed_bound,
        thresholds: s.thresholds.clone(),
        min_bits: s.min_bits,
        max_bits: s.max_bits,
        rotation_bits: 3,
    };
    let legacy = df_allocation::select(&ctx, &h, &t, &factors, &fixed).unwrap();
    assert!(
        coarse.allocation.non_qpe_bound.unwrap().as_hartree()
            > legacy.candidates[0].non_qpe_bound.unwrap().as_hartree()
    );
    assert_eq!(
        fine.allocation
            .non_qpe_bound
            .unwrap()
            .as_hartree()
            .to_bits(),
        (legacy.candidates[0].non_qpe_bound.unwrap().as_hartree()
            + fine.rotation_bound.unwrap().as_hartree())
        .to_bits()
    );
}

#[test]
fn unsupported_exhausted_and_unrepresentable_candidates_are_distinct() {
    let ctx = Ctx::new();
    let (h, t, factors) = fixture();
    let result = rotations::select(&ctx, &h, &t, &factors, &settings(0.0005)).unwrap();
    assert!(result.selected.is_none());
    assert!(
        result
            .candidates
            .iter()
            .any(|c| c.allocation.outcome == Outcome::NoRetainedFactors)
    );
    assert!(
        result
            .candidates
            .iter()
            .filter(|c| c.allocation.rank > 0)
            .all(|c| c.allocation.outcome == Outcome::AllowanceExhausted)
    );
    let h = matrix([-1.0, 0.0, 0.0, -1.0]);
    let t = matrix([0.5, 0.0, 0.0, 0.5]);
    let factors = vec![Matrix::identity(2)];
    for target in [1e-300, f64::from_bits(1), f64::MAX] {
        let s = Settings {
            fixed_bound: Energy::hartree(0.0),
            thresholds: vec![Energy::hartree(0.0)],
            min_bits: 1,
            max_bits: 1,
            min_rotation_bits: 3,
            max_rotation_bits: 3,
            ..settings(target)
        };
        let result = rotations::select(&ctx, &h, &t, &factors, &s).unwrap();
        let c = &result.candidates[0];
        assert_eq!(c.rotation_bound, Some(Energy::hartree(0.0)));
        assert_eq!(c.allocation.non_qpe_bound, Some(Energy::hartree(0.0)));
        if target < 1.0 {
            assert_eq!(c.allocation.outcome, Outcome::CostUnavailable);
            assert!(result.selected.is_none());
        } else {
            let Outcome::Feasible(counts) = c.allocation.outcome else {
                panic!("large allowance must remain representable");
            };
            assert_eq!(counts.steps, 1);
            assert_eq!(result.selected, Some(0));
        }
    }
}

#[test]
fn invalid_controls_admission_retained_history_and_live_cancellation_are_checked() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, event: &Progress) {
            if event.stage.ends_with("/df-rotation-allocation-candidate") {
                self.0.cancel_token().cancel();
            }
        }
    }
    let (h, t, factors) = fixture();
    let ctx = Ctx::new();
    for (min, max) in [(0, 3), (2, 3), (4, 3), (3, 65)] {
        let s = Settings {
            min_rotation_bits: min,
            max_rotation_bits: max,
            ..settings(1.0)
        };
        assert!(rotations::workspace_bytes(2, 2, &s).is_err());
        assert!(rotations::select(&ctx, &h, &t, &factors, &s).is_err());
    }
    for thresholds in [
        vec![],
        vec![-1.0],
        vec![f64::NAN],
        vec![f64::INFINITY],
        vec![0.1, 0.1],
        vec![0.2, 0.1],
    ] {
        let s = Settings {
            thresholds: thresholds.into_iter().map(Energy::hartree).collect(),
            ..settings(1.0)
        };
        assert!(rotations::select(&ctx, &h, &t, &factors, &s).is_err());
    }
    assert!(rotations::workspace_bytes(usize::MAX, usize::MAX, &settings(1.0)).is_err());
    assert!(rotations::select(&ctx, &h, &Matrix::zeros(3, 3), &factors, &settings(1.0)).is_err());
    let s = Settings {
        thresholds: (0..65)
            .map(|i| Energy::hartree(10.0 + f64::from(i)))
            .collect(),
        min_bits: 1,
        max_bits: 64,
        min_rotation_bits: 3,
        max_rotation_bits: 4,
        ..settings(1.0)
    };
    let bytes = rotations::workspace_bytes(2, factors.len(), &s).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    let result = rotations::select(&exact, &h, &t, &factors, &s).unwrap();
    assert_eq!(result.candidates.len(), 65 * 64 * 2);
    assert_eq!(exact.memory().used(), 65 * 64 * 2 * 320);
    drop(result);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        rotations::select(&short, &h, &t, &factors, &s),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let base = Ctx::new();
    let cancelling = base.clone().with_progress(Arc::new(Cancel(base)));
    assert!(matches!(
        rotations::select(&cancelling, &h, &t, &factors, &s),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(cancelling.memory().used(), 0);
}

#[test]
fn scalar_controls_malformed_matrices_and_precancelled_searches_fail_closed() {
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
        let s = Settings {
            target: Energy::hartree(target),
            fixed_bound: Energy::hartree(fixed),
            ..settings(1.0)
        };
        assert!(matches!(
            rotations::select(&ctx, &h, &t, &factors, &s),
            Err(QError::InvalidInput { .. })
        ));
    }
    for (min_bits, max_bits) in [(0, 1), (2, 1), (1, 65)] {
        let s = Settings {
            min_bits,
            max_bits,
            ..settings(1.0)
        };
        assert!(rotations::workspace_bytes(2, factors.len(), &s).is_err());
        assert!(rotations::select(&ctx, &h, &t, &factors, &s).is_err());
    }
    for bad in [
        Matrix::zeros(3, 3),
        matrix([1.0, f64::NAN, 0.0, 1.0]),
        matrix([1.0, 0.3, 0.0, 1.0]),
    ] {
        assert!(rotations::select(&ctx, &bad, &t, &factors, &settings(1.0)).is_err());
        assert!(rotations::select(&ctx, &h, &bad, &factors, &settings(1.0)).is_err());
        assert!(rotations::select(&ctx, &h, &t, &[bad], &settings(1.0)).is_err());
    }
    assert!(rotations::select(&ctx, &h, &t, &[], &settings(1.0)).is_err());
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert!(matches!(
        rotations::select(&ctx, &h, &t, &factors, &settings(1.0)),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn repeated_searches_preserve_every_candidate_and_selection_bit() {
    let (h, t, factors) = fixture();
    let s = Settings {
        max_bits: 5,
        max_rotation_bits: 5,
        ..settings(2.0)
    };
    let ctx = Ctx::new();
    let a = rotations::select(&ctx, &h, &t, &factors, &s).unwrap();
    let b = rotations::select(&ctx, &h, &t, &factors, &s).unwrap();
    assert_eq!(a.candidates, b.candidates);
    assert_eq!(a.selected, b.selected);
    for (index, c) in a.candidates.iter().enumerate() {
        let a = c.allocation;
        let bits = [
            Some(a.threshold),
            Some(a.second_factorization_bound),
            Some(a.one_body_bound),
            a.lambda,
            a.coefficient_bound,
            c.rotation_bound,
            a.non_qpe_bound,
            a.qpe_precision,
        ]
        .map(|v| v.map(|e| e.as_hartree().to_bits()));
        let representation = (
            a.threshold_index,
            a.rank,
            a.eigenvectors,
            a.coefficient_bits,
            c.rotation_bits,
        );
        println!(
            "DF_ROTATION_ALLOCATION_FINGERPRINT {index} {representation:?} {bits:?} {:?} {:?}",
            c.allocation.outcome,
            key(c)
        );
    }
    println!("DF_ROTATION_ALLOCATION_SELECTED {:?}", a.selected);
}
