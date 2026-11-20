//! Exhaustive preparation-aware SF allocation; reference arithmetic gate 2e-12.
use qemicore_common::{QError, ctx::Ctx, units::Energy};
use qemicore_resource::encoding::{
    self,
    allocation::{
        self, Outcome,
        uniform::{self, Settings},
    },
    uniform_cost, uniform_encoding,
};
use qemicore_tensor::dense::Matrix;

fn fixture() -> (Matrix<f64>, Matrix<f64>, Vec<Matrix<f64>>) {
    let m = |v: [f64; 4]| Matrix::from_col_major(2, 2, v.to_vec()).unwrap();
    let h = m([-0.8, 0.13, 0.13, -0.2]);
    let vectors = vec![
        m([0.8, 0.2, 0.2, 0.15]),
        m([0.1, -0.06, -0.06, -0.3]),
        m([0.01, 0.003, 0.003, 0.02]),
    ];
    let t = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
    (h, t, vectors)
}

fn settings(target: f64) -> Settings {
    Settings {
        allocation: allocation::Settings {
            target: Energy::hartree(target),
            fixed_bound: Energy::hartree(0.001),
            min_rank: 1,
            max_rank: 3,
            min_bits: 2,
            max_bits: 10,
        },
        min_root_bits: 3,
        max_root_bits: 7,
        min_conditional_bits: 3,
        max_conditional_bits: 7,
    }
}

type Key = (u64, u64, u64, usize, u32, u32, u32);
fn key(c: &uniform::Candidate) -> Option<Key> {
    let a = c.allocation;
    if let Outcome::Feasible(n) = a.outcome {
        Some((
            n.toffolis,
            n.logical_qubits,
            n.steps,
            a.rank,
            a.coefficient_bits,
            c.angles.root,
            c.angles.conditional,
        ))
    } else {
        None
    }
}

#[test]
fn every_candidate_uses_actual_preparation_and_global_cost_selection() {
    let ctx = Ctx::new();
    let (h, t, vectors) = fixture();
    let mut later = false;
    for target in [0.03, 0.2, 1.0] {
        let s = settings(target);
        let result = uniform::select(&ctx, &h, &t, &vectors, s).unwrap();
        assert_eq!(result.candidates.len(), 675);
        for (i, c) in result.candidates.iter().enumerate() {
            let a = c.allocation;
            assert_eq!(
                (
                    a.rank,
                    a.coefficient_bits,
                    c.angles.root,
                    c.angles.conditional
                ),
                (
                    i / 225 + 1,
                    u32::try_from(i / 25 % 9).unwrap() + 2,
                    u32::try_from(i / 5 % 5).unwrap() + 3,
                    u32::try_from(i % 5).unwrap() + 3
                )
            );
            let native = uniform_encoding::single(
                &ctx,
                &t,
                &vectors[..a.rank],
                a.coefficient_bits,
                c.angles,
            )
            .unwrap();
            assert_eq!(
                a.coefficient_bound.as_hartree().to_bits(),
                native.coefficients.bound.as_hartree().to_bits()
            );
            assert_eq!(
                c.uniform_bound.as_hartree().to_bits(),
                native.preparation.bound.as_hartree().to_bits()
            );
            let discarded: f64 = vectors[a.rank..]
                .iter()
                .map(|v| 2.0 * v.as_slice().iter().map(|x| x.abs()).sum::<f64>().powi(2))
                .sum();
            let rebuilt =
                encoding::corrected_one_body_from_vectors(&h, &vectors[..a.rank]).unwrap();
            let shift: f64 = t
                .as_slice()
                .iter()
                .zip(rebuilt.as_slice())
                .map(|(x, y)| 2.0 * (x - y).abs())
                .sum();
            assert!((a.discarded_bound.as_hartree() - discarded).abs() < 2e-12);
            assert!((a.one_body_bound.as_hartree() - shift).abs() < 2e-12);
            let sum = (((s.allocation.fixed_bound.as_hartree() + a.discarded_bound.as_hartree())
                + a.one_body_bound.as_hartree())
                + a.coefficient_bound.as_hartree())
                + c.uniform_bound.as_hartree();
            assert_eq!(sum.to_bits(), a.non_qpe_bound.as_hartree().to_bits());
            check_cost(c, sum, target);
        }
        let best = result
            .candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| key(c).map(|k| (k, i)))
            .min()
            .map(|(_, i)| i);
        assert_eq!(result.selected, best);
        if let Some(best) = best {
            later |= Some(best) != result.candidates.iter().position(|c| key(c).is_some());
        }
    }
    assert!(later, "do not choose merely the first feasible candidate");
}

fn check_cost(c: &uniform::Candidate, used: f64, target: f64) {
    let a = c.allocation;
    if let Outcome::Feasible(counts) = a.outcome {
        let precision = a.qpe_precision.unwrap().as_hartree();
        assert!(precision > 0.0 && used + precision <= target);
        let cost = uniform_cost::single(
            encoding::SingleFactorization { rank: a.rank },
            &encoding::Inputs {
                spin_orbitals: 4,
                lambda: a.lambda.as_hartree(),
                precision,
                coefficient_bits: a.coefficient_bits,
            },
            c.angles,
        )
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

#[test]
fn irreducible_triangular_failure_cannot_be_allocated_away_with_more_bits() {
    let ctx = Ctx::new();
    let h = Matrix::identity(5);
    let vectors = vec![Matrix::identity(5)];
    let t = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
    let mut s = settings(0.001);
    s.allocation.fixed_bound = Energy::hartree(0.0);
    s.allocation.max_rank = 1;
    s.allocation.min_bits = 64;
    s.allocation.max_bits = 64;
    s.min_root_bits = 64;
    s.max_root_bits = 64;
    s.min_conditional_bits = 63;
    s.max_conditional_bits = 64;
    let a = uniform::select(&ctx, &h, &t, &vectors, s).unwrap();
    assert_eq!(a.candidates.len(), 2);
    assert!(a.selected.is_none());
    for c in &a.candidates {
        assert!(c.uniform_bound.as_hartree() > 0.001);
        assert_eq!(c.allocation.outcome, Outcome::AllowanceExhausted);
    }
    assert_eq!(
        a.candidates[0].uniform_bound.as_hartree().to_bits(),
        a.candidates[1].uniform_bound.as_hartree().to_bits()
    );
}

#[test]
fn cost_overflow_is_an_explicit_candidate_outcome_and_bad_windows_are_refused() {
    let ctx = Ctx::new();
    let h = Matrix::from_col_major(2, 2, vec![-1.0, 0.0, 0.0, -1.0]).unwrap();
    let vectors = vec![Matrix::identity(2)];
    let t = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
    let mut s = settings(1e-24);
    s.allocation.fixed_bound = Energy::hartree(0.0);
    s.allocation.max_rank = 1;
    s.allocation.min_bits = 64;
    s.allocation.max_bits = 64;
    s.min_root_bits = 64;
    s.max_root_bits = 64;
    s.min_conditional_bits = 64;
    s.max_conditional_bits = 64;
    let a = uniform::select(&ctx, &h, &t, &vectors, s).unwrap();
    assert!(a.selected.is_none());
    assert!(a.candidates[0].allocation.qpe_precision.is_some());
    assert_eq!(a.candidates[0].allocation.outcome, Outcome::CostUnavailable);
    for (lo, hi) in [(0, 3), (2, 3), (3, 65), (9, 8)] {
        for root in [false, true] {
            let mut bad = s;
            if root {
                bad.min_root_bits = lo;
                bad.max_root_bits = hi;
            } else {
                bad.min_conditional_bits = lo;
                bad.max_conditional_bits = hi;
            }
            assert!(uniform::workspace_bytes(2, 1, bad).is_err());
            assert!(uniform::select(&ctx, &h, &t, &vectors, bad).is_err());
        }
    }
}

#[test]
fn history_admission_retention_and_live_candidate_cancellation_are_checked() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Stop(Ctx);
    impl ProgressSink for Stop {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("sf-uniform-allocation-candidate") && p.fraction.is_some() {
                self.0.cancel_token().cancel();
            }
        }
    }
    let (h, t, vectors) = fixture();
    let mut s = settings(0.2);
    s.allocation.min_bits = 1;
    s.allocation.max_bits = 16;
    s.max_root_bits = 10;
    s.max_conditional_bits = 10;
    let bytes = uniform::workspace_bytes(2, 3, s).unwrap();
    let exact = Ctx::new().with_memory_limit(bytes);
    let a = uniform::select(&exact, &h, &t, &vectors, s).unwrap();
    assert_eq!(a.candidates.len(), 3072);
    assert!(exact.memory().used() >= 3072 * 512);
    drop(a);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        uniform::select(&short, &h, &t, &vectors, s),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let base = Ctx::new();
    let ctx = base.clone().with_progress(Arc::new(Stop(base)));
    assert!(matches!(
        uniform::select(&ctx, &h, &t, &vectors, s),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn complete_history_replays_bitwise_and_exports_thread_fingerprint() {
    let (h, t, vectors) = fixture();
    let run = |target| {
        let ctx = Ctx::new();
        let mut s = settings(target);
        s.allocation.min_bits = 3;
        s.allocation.max_bits = 5;
        s.max_root_bits = 4;
        s.max_conditional_bits = 4;
        let a = uniform::select(&ctx, &h, &t, &vectors, s).unwrap();
        (
            a.selected,
            a.candidates.clone(),
            a.candidates
                .iter()
                .map(|c| {
                    [
                        c.allocation.lambda.as_hartree().to_bits(),
                        c.allocation.discarded_bound.as_hartree().to_bits(),
                        c.allocation.one_body_bound.as_hartree().to_bits(),
                        c.allocation.coefficient_bound.as_hartree().to_bits(),
                        c.allocation.non_qpe_bound.as_hartree().to_bits(),
                        c.uniform_bound.as_hartree().to_bits(),
                        c.allocation
                            .qpe_precision
                            .map_or(0, |p| p.as_hartree().to_bits()),
                    ]
                })
                .collect::<Vec<_>>(),
        )
    };
    // Preserve the exhausted family and independently exercise actual costs,
    // a positive QPE remainder and selection in the mixed-outcome family.
    for target in [0.2, 1.0] {
        let first = run(target);
        assert_eq!(first, run(target));
        assert_eq!(first.0.is_some(), target > 0.2);
        assert!(first.1.iter().any(|c| matches!(
            c.allocation.outcome,
            allocation::Outcome::AllowanceExhausted
        )));
        // Compare every exact record across separate 1/2/8-thread processes.
        // No direct Rayon dependency is needed solely for this harness.
        for (index, (candidate, bits)) in first.1.iter().zip(&first.2).enumerate() {
            let a = candidate.allocation;
            println!(
                "SF_UNIFORM_ALLOCATION_FINGERPRINT {} {index} {} {} {:?} {bits:?} {:?} {:?}",
                target.to_bits(),
                a.rank,
                a.coefficient_bits,
                candidate.angles,
                a.outcome,
                key(candidate)
            );
        }
        println!(
            "SF_UNIFORM_ALLOCATION_SELECTED {} {:?}",
            target.to_bits(),
            first.0
        );
    }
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

fn scaled(m: &Matrix<f64>, factor: f64) -> Matrix<f64> {
    Matrix::from_col_major(
        m.rows(),
        m.cols(),
        m.as_slice().iter().map(|x| factor * x).collect(),
    )
    .unwrap()
}

#[test]
fn combined_rank_coefficient_preparation_bound_covers_every_full_fock_eigenvalue() {
    let ctx = Ctx::new();
    let (h, t, vectors) = fixture();
    let mut s = settings(5.0);
    s.allocation.min_bits = 8;
    s.allocation.max_bits = 8;
    s.min_root_bits = 3;
    s.max_root_bits = 3;
    s.min_conditional_bits = 4;
    s.max_conditional_bits = 4;
    let search = uniform::select(&ctx, &h, &t, &vectors, s).unwrap();
    let original = hamiltonian(&h, &vectors);
    let identity = Matrix::identity(16);
    for c in &search.candidates {
        let a = c.allocation;
        let prefix = &vectors[..a.rank];
        let prepared =
            uniform_encoding::single(&ctx, &t, prefix, a.coefficient_bits, c.angles).unwrap();
        let root_failure = prepared.preparation.root.failure_probability();
        let mut finite = scaled(&identity, root_failure);
        for (j, m) in std::iter::once(&t).chain(prefix).enumerate() {
            let coefficient =
                encoding::sf_precision::prepare_branch(&ctx, m, a.coefficient_bits).unwrap();
            let centered = hamiltonian(&coefficient.normalized, &[])
                .axpy(
                    -coefficient.normalized.get(0, 0) - coefficient.normalized.get(1, 1),
                    &identity,
                )
                .unwrap();
            let branch = &prepared.preparation.branches[j];
            let failure = branch.preparation.failure_probability();
            let b = scaled(&centered, 1.0 - failure)
                .axpy(failure, &identity)
                .unwrap();
            let block = if j == 0 {
                b
            } else {
                scaled(&b.matmul(&b).unwrap(), 2.0)
                    .axpy(-1.0, &identity)
                    .unwrap()
            };
            finite = finite
                .axpy((1.0 - root_failure) * branch.probability, &block)
                .unwrap();
        }
        let centering: f64 = prefix
            .iter()
            .map(|m| -0.5 * (m.get(0, 0) + m.get(1, 1)).powi(2))
            .sum();
        let amplification: f64 = prefix
            .iter()
            .map(|m| 0.25 * m.as_slice().iter().map(|x| x.abs()).sum::<f64>().powi(2))
            .sum();
        finite = scaled(&finite, a.lambda.as_hartree())
            .axpy(
                t.get(0, 0) + t.get(1, 1) + centering + amplification,
                &identity,
            )
            .unwrap();
        let difference = finite.axpy(-1.0, &original).unwrap();
        let (values, _) = qemicore_tensor::linalg::eigh(&ctx, &difference).unwrap();
        let norm = values.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(
            norm <= a.non_qpe_bound.as_hartree() + 2e-12,
            "rank {}: {norm} > {}",
            a.rank,
            a.non_qpe_bound.as_hartree()
        );
    }
}
