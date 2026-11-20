//! Native DF preparation search; independent full-Fock gate: bound + 2e-12 Ha.
use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_resource::{
    budget,
    encoding::{
        self, DoubleFactorization, Inputs,
        df_allocation::{
            Outcome, rotations,
            uniform::{self, Candidate, Settings},
        },
        df_precision, df_rotation, givens, uniform_cost, uniform_encoding,
    },
};
use qemicore_tensor::{dense::Matrix, linalg::eigh};

fn fixture() -> (Matrix<f64>, Matrix<f64>, Vec<Matrix<f64>>) {
    let m = |v: [f64; 9]| Matrix::from_col_major(3, 3, v.to_vec()).unwrap();
    let h = m([-0.8, 0.13, -0.04, 0.13, -0.2, 0.03, -0.04, 0.03, 0.1]);
    let vectors = vec![
        m([0.8, 0.2, 0.04, 0.2, 0.15, -0.02, 0.04, -0.02, 0.1]),
        Matrix::zeros(3, 3),
        m([0.1, -0.06, 0.02, -0.06, -0.3, 0.05, 0.02, 0.05, 0.01]),
    ];
    let mut t = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
    t.set(0, 0, t.get(0, 0) + 0.001);
    (h, t, vectors)
}

fn settings(target: f64) -> Settings {
    Settings {
        allocation: rotations::Settings {
            target: Energy::hartree(target),
            fixed_bound: Energy::hartree(0.001),
            thresholds: [0.0, 0.04, 10.0].map(Energy::hartree).to_vec(),
            min_bits: 3,
            max_bits: 4,
            min_rotation_bits: 3,
            max_rotation_bits: 4,
        },
        min_root_bits: 3,
        max_root_bits: 4,
        min_conditional_bits: 3,
        max_conditional_bits: 4,
    }
}

type Key = ((u64, u64, u64, usize, usize, usize, u32), u32, u32, u32);
fn key(c: &Candidate) -> Option<Key> {
    let a = c.allocation.allocation;
    let Outcome::Feasible(k) = a.outcome else {
        return None;
    };
    Some((
        (
            k.toffolis,
            k.logical_qubits,
            k.steps,
            a.rank,
            a.eigenvectors,
            a.threshold_index,
            a.coefficient_bits,
        ),
        c.allocation.rotation_bits,
        c.angles.root,
        c.angles.conditional,
    ))
}

#[test]
fn every_declared_threshold_and_four_widths_are_replayed_before_selection() {
    let ctx = Ctx::new();
    let (h, t, vectors) = fixture();
    let mut later = false;
    for target in [0.2, 2.0, 10.0] {
        let s = settings(target);
        let search = uniform::select(&ctx, &h, &t, &vectors, &s).unwrap();
        assert_eq!(search.candidates.len(), 48);
        assert_eq!(search.settings, s);
        for (index, c) in search.candidates.iter().enumerate() {
            let a = c.allocation.allocation;
            assert_eq!(a.threshold_index, index / 16);
            assert_eq!(a.coefficient_bits as usize, index / 8 % 2 + 3);
            assert_eq!(c.allocation.rotation_bits as usize, index / 4 % 2 + 3);
            assert_eq!(c.angles.root as usize, index / 2 % 2 + 3);
            assert_eq!(c.angles.conditional as usize, index % 2 + 3);
            check_candidate(&ctx, &h, &t, &vectors, &s, c);
        }
        let best = search
            .candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| key(c).map(|k| (k, i)))
            .min()
            .map(|(_, i)| i);
        assert_eq!(search.selected, best);
        if let Some(best) = best {
            later |= Some(best) != search.candidates.iter().position(|c| key(c).is_some());
        }
    }
    assert!(later, "search must not stop at first feasible member");
    assert_eq!(ctx.memory().used(), 0);
}

fn check_candidate(
    ctx: &Ctx,
    h: &Matrix<f64>,
    t: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    s: &Settings,
    c: &Candidate,
) {
    let a = c.allocation.allocation;
    let errors = budget::encoding_errors(ctx, h, t, vectors, a.threshold.as_hartree()).unwrap();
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
            c.uniform_bound.is_none()
                && c.allocation.rotation_bound.is_none()
                && a.non_qpe_bound.is_none()
                && a.qpe_precision.is_none()
        );
        return;
    }
    let rotation = df_rotation::analyze_vectors(
        ctx,
        t,
        vectors,
        &errors.double,
        a.coefficient_bits,
        c.allocation.rotation_bits,
    )
    .unwrap();
    let preparation =
        uniform_encoding::double(ctx, t, &errors.double, a.coefficient_bits, c.angles).unwrap();
    assert_eq!(a.lambda, Some(rotation.coefficients.lambda));
    assert_eq!(a.coefficient_bound, Some(rotation.coefficients.bound));
    assert_eq!(c.allocation.rotation_bound, Some(rotation.rotation_bound));
    assert_eq!(c.uniform_bound, Some(preparation.preparation.bound));
    if a.threshold_index == 1 {
        assert_eq!(preparation.coefficients.root_labels, vec![0, 1, 3]);
    }
    let used = ((((s.allocation.fixed_bound.as_hartree()
        + a.second_factorization_bound.as_hartree())
        + a.one_body_bound.as_hartree())
        + rotation.coefficients.bound.as_hartree())
        + rotation.rotation_bound.as_hartree())
        + preparation.preparation.bound.as_hartree();
    assert_eq!(
        a.non_qpe_bound.unwrap().as_hartree().to_bits(),
        used.to_bits()
    );
    if let Outcome::Feasible(k) = a.outcome {
        let precision = a.qpe_precision.unwrap().as_hartree();
        assert!(precision > 0.0 && used + precision <= s.allocation.target.as_hartree());
        let cost = uniform_cost::double(
            DoubleFactorization {
                rank: a.rank,
                eigenvectors: a.eigenvectors,
                rotation_bits: c.allocation.rotation_bits,
            },
            &Inputs {
                spin_orbitals: 6,
                lambda: a.lambda.unwrap().as_hartree(),
                precision,
                coefficient_bits: a.coefficient_bits,
            },
            c.angles,
        )
        .unwrap();
        assert_eq!(
            (
                k.toffolis,
                k.steps,
                k.toffolis_per_step,
                k.logical_qubits,
                k.preparation_rotation_bits
            ),
            (
                cost.toffolis,
                cost.steps,
                cost.toffolis_per_step,
                cost.logical_qubits,
                cost.rotation_bits
            )
        );
    } else {
        assert_eq!(a.outcome, Outcome::AllowanceExhausted);
        assert!(a.qpe_precision.is_none());
    }
}

fn operator(h: &Matrix<f64>, vectors: &[Matrix<f64>]) -> Matrix<f64> {
    let n = h.rows();
    let mut eri = vec![0.0; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    eri[((p * n + q) * n + r) * n + s] =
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

fn scaled(m: &Matrix<f64>, x: f64) -> Matrix<f64> {
    Matrix::from_col_major(
        m.rows(),
        m.cols(),
        m.as_slice().iter().map(|v| x * v).collect(),
    )
    .unwrap()
}

fn finite_operator(
    ctx: &Ctx,
    t: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    c: &Candidate,
) -> Matrix<f64> {
    let a = c.allocation.allocation;
    let retained =
        encoding::DoubleFactorized::from_vectors(ctx, vectors, a.threshold.as_hartree()).unwrap();
    let summary = retained.summary();
    let prep = uniform_encoding::double(ctx, t, summary, a.coefficient_bits, c.angles).unwrap();
    let (values, u) = eigh(ctx, t).unwrap();
    let n = t.rows();
    let id = Matrix::identity(1 << (2 * n));
    let root_failure = prep.preparation.root.failure_probability();
    let mut result = scaled(&id, root_failure);
    for (row, &label) in prep.coefficients.root_labels.iter().enumerate() {
        let (spectrum, rotation) = if label == 0 {
            (&values, &u)
        } else {
            (
                &summary.eigenvalues[label - 1],
                &retained.rotations()[label - 1],
            )
        };
        let branch = df_precision::prepare_branch(ctx, spectrum, a.coefficient_bits).unwrap();
        let mut m = Matrix::zeros(n, n);
        for (j, &weight) in branch.normalized.iter().enumerate() {
            let orbital =
                givens::prepare(ctx, rotation.column(j), c.allocation.rotation_bits).unwrap();
            for p in 0..n {
                for q in 0..n {
                    m.set(
                        p,
                        q,
                        m.get(p, q) + weight * orbital.encoded()[p] * orbital.encoded()[q],
                    );
                }
            }
        }
        let trace: f64 = (0..n).map(|p| m.get(p, p)).sum();
        let centered = operator(&m, &[]).axpy(-trace, &id).unwrap();
        let diagnostics = &prep.preparation.branches[row];
        let failure = diagnostics.preparation.failure_probability();
        let b = scaled(&centered, 1.0 - failure).axpy(failure, &id).unwrap();
        let block = if label == 0 {
            b
        } else {
            scaled(&b.matmul(&b).unwrap(), 2.0).axpy(-1.0, &id).unwrap()
        };
        result = result
            .axpy((1.0 - root_failure) * diagnostics.probability, &block)
            .unwrap();
    }
    let scalar = (0..n).map(|p| t.get(p, p)).sum::<f64>()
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
    scaled(&result, a.lambda.unwrap().as_hartree())
        .axpy(scalar, &id)
        .unwrap()
}

#[test]
fn coefficient_orbital_and_uniform_terms_bound_independent_full_fock_operators() {
    let ctx = Ctx::new();
    let (h, t, vectors) = fixture();
    let original = operator(&h, &vectors);
    let original_values = eigh(&ctx, &original).unwrap().0;
    for width in [3, 10, 64] {
        let mut s = settings(100.0);
        s.allocation.fixed_bound = Energy::hartree(0.0);
        s.allocation.min_bits = width;
        s.allocation.max_bits = width;
        s.allocation.min_rotation_bits = width;
        s.allocation.max_rotation_bits = width;
        s.min_root_bits = width;
        s.max_root_bits = width;
        s.min_conditional_bits = width;
        s.max_conditional_bits = width;
        let search = uniform::select(&ctx, &h, &t, &vectors, &s).unwrap();
        for c in search
            .candidates
            .iter()
            .filter(|c| c.allocation.allocation.rank > 0)
        {
            let finite = finite_operator(&ctx, &t, &vectors, c);
            let bound = c.allocation.allocation.non_qpe_bound.unwrap().as_hartree();
            for error in eigh(&ctx, &finite.axpy(-1.0, &original).unwrap())
                .unwrap()
                .0
            {
                assert!(
                    error.abs() <= bound + 2e-12,
                    "width {width}: {} > {bound}",
                    error.abs()
                );
            }
            for (actual, original) in eigh(&ctx, &finite).unwrap().0.iter().zip(&original_values) {
                assert!((actual - original).abs() <= bound + 2e-12);
            }
        }
    }
}

#[test]
fn overflow_exhaustion_and_invalid_windows_thresholds_are_explicit() {
    let ctx = Ctx::new();
    let h = scaled(&Matrix::identity(2), -1.0);
    let vectors = vec![Matrix::identity(2)];
    let t = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
    let mut s = settings(1e-24);
    s.allocation.fixed_bound = Energy::hartree(0.0);
    s.allocation.thresholds = vec![Energy::hartree(0.0)];
    s.allocation.min_bits = 64;
    s.allocation.max_bits = 64;
    s.allocation.min_rotation_bits = 64;
    s.allocation.max_rotation_bits = 64;
    s.min_root_bits = 64;
    s.max_root_bits = 64;
    s.min_conditional_bits = 64;
    s.max_conditional_bits = 64;
    let search = uniform::select(&ctx, &h, &t, &vectors, &s).unwrap();
    assert!(search.selected.is_none());
    assert!(
        search.candidates[0]
            .allocation
            .allocation
            .qpe_precision
            .is_some()
    );
    assert_eq!(
        search.candidates[0].allocation.allocation.outcome,
        Outcome::CostUnavailable
    );
    drop(search);
    for (lo, hi) in [(0, 3), (2, 3), (3, 65), (9, 8)] {
        for root in [true, false] {
            let mut bad = s.clone();
            if root {
                bad.min_root_bits = lo;
                bad.max_root_bits = hi;
            } else {
                bad.min_conditional_bits = lo;
                bad.max_conditional_bits = hi;
            }
            assert!(uniform::workspace_bytes(2, 1, &bad).is_err());
            assert!(uniform::select(&ctx, &h, &t, &vectors, &bad).is_err());
        }
    }
    for thresholds in [vec![0.1, 0.1], vec![0.2, 0.1], vec![f64::NAN], vec![-0.1]] {
        let mut bad = s.clone();
        bad.allocation.thresholds = thresholds.into_iter().map(Energy::hartree).collect();
        assert!(uniform::select(&ctx, &h, &t, &vectors, &bad).is_err());
    }
    s.allocation.fixed_bound = s.allocation.target;
    let exhausted = uniform::select(&ctx, &h, &t, &vectors, &s).unwrap();
    assert_eq!(
        exhausted.candidates[0].allocation.allocation.outcome,
        Outcome::AllowanceExhausted
    );
}

#[test]
fn large_history_is_admitted_retained_and_released_on_live_cancellation() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Stop(Ctx);
    impl ProgressSink for Stop {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("df-uniform-allocation-candidate") && p.fraction.is_some() {
                self.0.cancel_token().cancel();
            }
        }
    }
    let (h, t, vectors) = fixture();
    let mut s = settings(2.0);
    s.allocation.min_bits = 2;
    s.allocation.max_bits = 5;
    s.allocation.max_rotation_bits = 6;
    s.max_root_bits = 10;
    s.max_conditional_bits = 10;
    let bytes = uniform::workspace_bytes(3, 3, &s).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    let history = uniform::select(&exact, &h, &t, &vectors, &s).unwrap();
    assert_eq!(history.candidates.len(), 3072);
    assert!(exact.memory().used() >= 3072 * 512);
    drop(history);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        uniform::select(&short, &h, &t, &vectors, &s),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let base = Ctx::new();
    let ctx = base.clone().with_progress(Arc::new(Stop(base)));
    assert!(matches!(
        uniform::select(&ctx, &h, &t, &vectors, &s),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complete_history_replays_and_compact_empty_padding_preserves_selection() {
    let (h, t, vectors) = fixture();
    let run = || {
        let ctx = Ctx::new();
        let search = uniform::select(&ctx, &h, &t, &vectors, &settings(2.0)).unwrap();
        let bits: Vec<_> = search
            .candidates
            .iter()
            .map(|c| {
                let a = c.allocation.allocation;
                [
                    a.threshold.as_hartree().to_bits(),
                    a.lambda.map_or(0, |v| v.as_hartree().to_bits()),
                    a.second_factorization_bound.as_hartree().to_bits(),
                    a.one_body_bound.as_hartree().to_bits(),
                    a.coefficient_bound.map_or(0, |v| v.as_hartree().to_bits()),
                    c.uniform_bound.map_or(0, |v| v.as_hartree().to_bits()),
                    c.allocation
                        .rotation_bound
                        .map_or(0, |v| v.as_hartree().to_bits()),
                    c.allocation
                        .allocation
                        .non_qpe_bound
                        .map_or(0, |v| v.as_hartree().to_bits()),
                    c.allocation
                        .allocation
                        .qpe_precision
                        .map_or(0, |v| v.as_hartree().to_bits()),
                ]
            })
            .collect();
        (search.selected, search.candidates.clone(), bits)
    };
    let first = run();
    assert_eq!(first, run());
    for (index, (candidate, bits)) in first.1.iter().zip(&first.2).enumerate() {
        let a = candidate.allocation.allocation;
        let layout = (
            a.threshold_index,
            a.rank,
            a.eigenvectors,
            a.coefficient_bits,
            candidate.allocation.rotation_bits,
            candidate.angles,
        );
        println!(
            "DF_UNIFORM_ALLOCATION_FINGERPRINT {index} {layout:?} {bits:?} {:?} {:?}",
            a.outcome,
            key(candidate)
        );
    }
    println!("DF_UNIFORM_ALLOCATION_SELECTED {:?}", first.0);
    let ctx = Ctx::new();
    let mut s = settings(2.0);
    s.allocation.thresholds = vec![Energy::hartree(0.04)];
    let unpadded = [vectors[0].clone(), vectors[2].clone()];
    let a = uniform::select(&ctx, &h, &t, &vectors, &s).unwrap();
    let b = uniform::select(&ctx, &h, &t, &unpadded, &s).unwrap();
    assert_eq!(a.selected, b.selected);
    assert_eq!(a.candidates, b.candidates);
}
