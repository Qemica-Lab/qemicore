//! Independent actual-residual oracles, including indefinite residuals.
use qemicore_common::{
    QError,
    ctx::{Ctx, Progress, ProgressSink},
    schema::error_term::{ConfidenceBasis, TermKind},
};
use qemicore_resource::budget::active_subspace::determinants::transformed::factorized::residual as bound;
use qemicore_tensor::{dense::Matrix, linalg};
use std::sync::Arc;

fn at(a: usize, p: usize, q: usize, r: usize, s: usize) -> usize {
    ((p * a + q) * a + r) * a + s
}
fn fixture() -> (Vec<f64>, Vec<Matrix<f64>>, Matrix<f64>) {
    let mut factors = vec![Matrix::square(3); 3];
    for (l, f) in factors.iter_mut().enumerate() {
        for p in 0..3 {
            for q in 0..3 {
                f.set(p, q, (p + q + l) as f64 / 8. - 0.25);
            }
        }
    }
    let mut g = vec![0.; 81];
    for p in 0..3 {
        for q in 0..3 {
            for r in 0..3 {
                for s in 0..3 {
                    g[at(3, p, q, r, s)] = factors
                        .iter()
                        .map(|f| f.get(p, q) * f.get(r, s))
                        .sum::<f64>()
                        + (p + q + r + s) as f64 / 64.
                        - 0.0625;
                }
            }
        }
    }
    (
        g,
        factors,
        Matrix::from_col_major(3, 2, vec![1., 0.5, -0.25, -0.5, 1., 0.25]).unwrap(),
    )
}
fn exact_residual(g: &[f64], factors: &[Matrix<f64>], a: usize) -> Vec<f64> {
    let mut r = g.to_vec();
    for p in 0..a {
        for q in 0..a {
            for s in 0..a {
                for t in 0..a {
                    r[at(a, p, q, s, t)] -= factors
                        .iter()
                        .map(|f| f.get(p, q) * f.get(s, t))
                        .sum::<f64>();
                }
            }
        }
    }
    r
}
fn weighted(r: &[f64], c: &Matrix<f64>) -> f64 {
    let a = c.rows();
    let w: Vec<f64> = (0..a)
        .map(|p| (0..c.cols()).map(|q| c.get(p, q).abs()).sum())
        .collect();
    let mut total = 0.;
    for p in 0..a {
        for q in 0..a {
            for s in 0..a {
                for t in 0..a {
                    total += r[at(a, p, q, s, t)].abs() * w[p] * w[q] * w[s] * w[t];
                }
            }
        }
    }
    total
}
fn transformed(r: &[f64], c: &Matrix<f64>) -> Vec<f64> {
    let (a, n) = (c.rows(), c.cols());
    let mut g = vec![0.; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for s in 0..n {
                for t in 0..n {
                    for mu in 0..a {
                        for nu in 0..a {
                            for rho in 0..a {
                                for sigma in 0..a {
                                    g[at(n, p, q, s, t)] += r[at(a, mu, nu, rho, sigma)]
                                        * c.get(mu, p)
                                        * c.get(nu, q)
                                        * c.get(rho, s)
                                        * c.get(sigma, t);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    g
}

#[test]
fn exact_dyadic_weights_transforms_and_independent_pauli_spectra_are_bounded() {
    let (g, f, c) = fixture();
    let residual = exact_residual(&g, &f, 3);
    let exact = weighted(&residual, &c);
    let e = bound::run(&Ctx::new(), &g, &f, &c).unwrap();
    assert_eq!((e.ao_functions(), e.orbitals(), e.factors()), (3, 2, 3));
    assert!(e.weighted_residual_upper_ha() >= exact);
    assert!(e.weighted_residual_upper_ha() < exact + 1e-12);
    assert!(e.operator_norm_upper_ha() >= 2. * exact);
    let two = transformed(&residual, &c);
    assert!(two.iter().map(|v| v.abs()).sum::<f64>() <= e.weighted_residual_upper_ha());
    let matrix = qemicore_ops::jordan_wigner::hamiltonian(&Matrix::square(2), &two)
        .unwrap()
        .to_matrix()
        .unwrap();
    let eigenvalues = linalg::eigh(&Ctx::new(), &matrix).unwrap().0;
    assert!(
        eigenvalues
            .iter()
            .all(|v| v.abs() <= e.operator_norm_upper_ha())
    );
    let term = e.term();
    assert_eq!(term.kind, TermKind::Factorization);
    assert_eq!(term.basis, ConfidenceBasis::Bound);
    assert_eq!(term.minus.to_bits(), e.operator_norm_upper_ha().to_bits());
    assert_eq!(term.minus.to_bits(), term.plus.to_bits());
    assert!(term.source.unwrap().contains("no PSD"));
}

#[test]
fn zero_diagonal_indefinite_residual_is_not_reported_as_zero() {
    let mut g = vec![0.; 16];
    g[at(2, 0, 0, 1, 1)] = 0.125;
    g[at(2, 1, 1, 0, 0)] = 0.125;
    let c = Matrix::identity(2);
    let e = bound::run(&Ctx::new(), &g, &[], &c).unwrap();
    assert!(e.maximum_residual_upper_ha() >= 0.125);
    assert!(e.operator_norm_upper_ha() >= 0.5 && e.operator_norm_upper_ha() < 0.5 + 1e-12);
    let old = qemicore_resource::budget::factorization_bound(&[0.; 4], &c);
    assert_eq!(old.magnitude().to_bits(), 0_f64.to_bits());
}

#[test]
fn composition_is_outward_without_counting_a_bound_twice() {
    assert_eq!(
        bound::compose_correction(0., 1., 2.)
            .unwrap()
            .map(f64::to_bits),
        [1_f64.to_bits(), 2_f64.to_bits()]
    );
    let half_ulp = 2_f64.powi(-53);
    let result = bound::compose_correction(1., half_ulp, 0.).unwrap();
    assert_eq!(result[0].to_bits(), 1_f64.next_up().to_bits());
    assert_eq!(result[1].to_bits(), 1_f64.to_bits());
    assert!(bound::compose_correction(f64::MAX, f64::MAX, 0.).is_err());
    assert!(bound::compose_correction(-1., 0., 0.).is_err());
    assert!(bound::compose_correction(0., f64::NAN, 0.).is_err());
}

#[test]
fn streamed_and_dense_evidence_match_and_every_ordered_quartet_is_visited_once() {
    let (g, f, c) = fixture();
    let ctx = Ctx::new();
    let mut visits = vec![0; g.len()];
    let e = bound::run_with(&ctx, &f, &c, |i| {
        visits[i] += 1;
        Ok(g[i])
    })
    .unwrap();
    assert_eq!(e, bound::run(&ctx, &g, &f, &c).unwrap());
    assert!(visits.iter().all(|&v| v == 1));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn empty_targets_zero_rank_and_maximum_dimensions_are_explicit() {
    let c = Matrix::zeros(32, 8);
    let quote = bound::workspace_bytes(32, 8, 0).unwrap();
    assert!(quote < 8192);
    let ctx = Ctx::new().with_memory_limit(quote);
    let mut visits = 0;
    let e = bound::run_with(&ctx, &[], &c, |_| {
        visits += 1;
        Ok(0.)
    })
    .unwrap();
    assert_eq!(visits, 32_usize.pow(4));
    assert_eq!(e.operator_norm_upper_ha().to_bits(), 0_f64.to_bits());
    let c = Matrix::zeros(2, 0);
    let e = bound::run(&Ctx::new(), &[1.; 16], &[], &c).unwrap();
    assert_eq!(e.operator_norm_upper_ha().to_bits(), 0_f64.to_bits());
    assert!(e.maximum_residual_upper_ha() >= 1.);
    let mut bad = [1.; 16];
    bad[15] = f64::NAN;
    assert!(bound::run(&Ctx::new(), &bad, &[], &c).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn maximum_nonzero_rank_accumulation_and_signed_factors_are_enclosed() {
    let f: Vec<_> = (0..1024)
        .map(|i| {
            Matrix::from_col_major(1, 1, vec![if i % 2 == 0 { 0.125 } else { -0.125 }]).unwrap()
        })
        .collect();
    let e = bound::run(&Ctx::new(), &[16. + 1. / 64.], &f, &Matrix::identity(1)).unwrap();
    assert!(e.operator_norm_upper_ha() >= 1. / 32.);
    assert!(e.operator_norm_upper_ha() < 0.032);
    for (a, n, r) in [(0, 0, 0), (33, 1, 0), (8, 9, 0), (1, 2, 0), (1, 1, 1025)] {
        assert!(bound::workspace_bytes(a, n, r).is_err());
    }
}

#[test]
fn subnormal_residuals_and_underflowed_products_are_not_pruned() {
    let ctx = Ctx::new();
    let c = Matrix::identity(1);
    let tiny = f64::from_bits(1);
    let e = bound::run(&ctx, &[tiny], &[], &c).unwrap();
    assert!(e.operator_norm_upper_ha() >= tiny * 2.);
    let f = Matrix::from_col_major(1, 1, vec![2_f64.powi(-538)]).unwrap();
    assert!(
        bound::run(&ctx, &[0.], &[f], &c)
            .unwrap()
            .operator_norm_upper_ha()
            > 0.
    );
    let huge = Matrix::from_col_major(1, 1, vec![f64::MAX]).unwrap();
    assert!(bound::run(&ctx, &[0.], &[huge], &c).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_shapes_finiteness_and_single_ulp_asymmetry_refuse_without_repair() {
    let ctx = Ctx::new();
    let (g, mut f, mut c) = fixture();
    assert!(bound::run(&ctx, &g[..80], &f, &c).is_err());
    let mut bad = g.clone();
    bad[1] = bad[1].next_up();
    assert!(bound::run(&ctx, &bad, &f, &c).is_err());
    let changed = f[0].get(0, 1).next_up();
    f[0].set(0, 1, changed);
    assert!(bound::run(&ctx, &g, &f, &c).is_err());
    assert!(bound::run(&ctx, &g, &[Matrix::square(2)], &c).is_err());
    c.set(0, 0, f64::INFINITY);
    assert!(bound::run(&ctx, &g, &[], &c).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

struct Cancel(Ctx, &'static str);
impl ProgressSink for Cancel {
    fn emit(&self, p: &Progress) {
        if p.stage.ends_with(self.1) {
            self.0.cancel_token().cancel();
        }
    }
}
#[test]
fn exact_short_occupied_memory_and_callback_failure_release_all_scratch() {
    let (g, f, c) = fixture();
    let bytes = bound::workspace_bytes(3, 2, 3).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    bound::run(&ctx, &g, &f, &c).unwrap();
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        bound::run_with(&short, &f, &c, |_| panic!("unadmitted source"))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let owner = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        bound::run(&ctx, &g, &f, &c).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(owner);
    let error = bound::run_with(&ctx, &f, &c, |i| {
        if i == 80 {
            Err(QError::Internal {
                location: "test-provider".into(),
                message: "original provider failure".into(),
            })
        } else {
            Ok(g[i])
        }
    })
    .unwrap_err();
    assert!(error.to_string().contains("original provider failure"));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn cancellation_at_every_stage_never_publishes_evidence() {
    let (g, f, c) = fixture();
    for stage in [
        "factor_residual_validate",
        "factor_residual_weights",
        "factor_residual_quartets",
        "factor_residual_publish",
    ] {
        let ctx = Ctx::new();
        let live = ctx
            .clone()
            .with_progress(Arc::new(Cancel(ctx.clone(), stage)));
        assert_eq!(
            bound::run(&live, &g, &f, &c).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

fn bits(e: bound::Evidence) -> [u64; 6] {
    [
        e.ao_functions() as u64,
        e.orbitals() as u64,
        e.factors() as u64,
        e.maximum_residual_upper_ha().to_bits(),
        e.weighted_residual_upper_ha().to_bits(),
        e.operator_norm_upper_ha().to_bits(),
    ]
}
#[test]
fn complete_evidence_is_bitwise_identical_across_workers() {
    let (g, f, c) = fixture();
    let expected = bits(bound::run(&Ctx::new(), &g, &f, &c).unwrap());
    for n in [1, 2, 8] {
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..n)
                .map(|_| scope.spawn(|| bits(bound::run(&Ctx::new(), &g, &f, &c).unwrap())))
                .collect();
            for worker in workers {
                assert_eq!(worker.join().unwrap(), expected);
            }
        });
    }
    println!(
        "factor residual witness: {}",
        qemicore_common::hash::content_hash(&expected, "ao-factor-residual-bits/1")
            .unwrap()
            .to_hex()
    );
}
