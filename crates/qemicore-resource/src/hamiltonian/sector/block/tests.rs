use super::*;
use crate::{encoding::DoubleFactorized, hamiltonian::SpectralHamiltonian};

fn fixture(n: usize) -> (Matrix<f64>, Vec<Matrix<f64>>) {
    let mut h = Matrix::zeros(n, n);
    let mut w = Matrix::zeros(n, n);
    for p in 0..n {
        h.set(p, p, p as f64 * 0.7 - 2.);
        w.set(p, p, 0.3 - p as f64 * 0.11);
        for q in 0..p {
            let x = 0.07 / (p + q + 1) as f64;
            h.set(p, q, x);
            h.set(q, p, x);
            w.set(p, q, -x);
            w.set(q, p, -x);
        }
    }
    (h, vec![w])
}

#[test]
fn multiple_roots_match_independent_jordan_wigner_matrices_in_every_small_sector() {
    let ctx = Ctx::new();
    let (h, vectors) = fixture(3);
    let factors = DoubleFactorized::from_vectors(&ctx, &vectors, 0.).unwrap();
    let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.7, -1.2).unwrap();
    let eri: Vec<_> = (0..81)
        .map(|i| vectors[0].get(i / 27, i / 9 % 3) * vectors[0].get(i / 3 % 3, i % 3))
        .collect();
    let full = qemicore_ops::jordan_wigner::hamiltonian(&h, &eri)
        .unwrap()
        .to_matrix()
        .unwrap();
    for a in 0..=3 {
        for b in 0..=3 {
            let sector = view.sector(&ctx, a, b).unwrap();
            let d = sector.determinants().len();
            let mut matrix = Matrix::zeros(d, d);
            for p in 0..d {
                for q in 0..d {
                    matrix.set(
                        p,
                        q,
                        full.get(
                            usize::try_from(sector.determinants()[p]).unwrap(),
                            usize::try_from(sector.determinants()[q]).unwrap(),
                        ),
                    );
                }
            }
            let (exact, _) = linalg::eigh(&ctx, &matrix).unwrap();
            let roots = d.min(3);
            let block = sector
                .lowest_ritz_pairs(&ctx, &SectorSolverOptions::default(), roots, None)
                .unwrap();
            assert_eq!(block.stop, SectorStop::ResidualConverged);
            assert_eq!(block.roots.len(), roots);
            assert!(block.orthogonality_error < 1e-12);
            for (root, expected) in block.roots.iter().zip(exact) {
                assert!((root.electronic_energy - expected).abs() < 3e-9);
                assert!((root.energy - (expected - 0.5)).abs() < 3e-9);
                let c = &root.coefficients;
                let mut residual = 0_f64;
                for p in 0..d {
                    let product: f64 = (0..d).map(|q| matrix.get(p, q) * c[q]).sum();
                    residual = residual.hypot(product - root.electronic_energy * c[p]);
                }
                assert!((residual - root.residual_norm_ha).abs() < 3e-12);
                let pivot = c
                    .iter()
                    .fold(&c[0], |p, x| if x.abs() > p.abs() { x } else { p });
                assert!(*pivot >= 0.);
            }
        }
    }
}

#[test]
fn degenerate_cluster_and_full_sector_keep_independent_orthogonal_states() {
    let ctx = Ctx::new();
    let mut h = Matrix::identity(4);
    for (i, e) in [-2., -2., -2. + 1e-10, 1.].into_iter().enumerate() {
        h.set(i, i, e);
    }
    let factors = DoubleFactorized::from_vectors(&ctx, &[Matrix::zeros(4, 4)], 0.).unwrap();
    let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0., 0.).unwrap();
    let sector = view.sector(&ctx, 1, 0).unwrap();
    for count in [3, 4] {
        let got = sector
            .lowest_ritz_pairs(&ctx, &SectorSolverOptions::default(), count, None)
            .unwrap();
        assert_eq!(got.stop, SectorStop::ResidualConverged);
        assert!(got.full_sector_subspace);
        assert!(got.orthogonality_error < 1e-12);
        for (root, e) in got.roots.iter().zip([-2., -2., -2. + 1e-10, 1.]) {
            assert!((root.energy - e).abs() < 1e-12);
        }
    }
}

#[test]
fn retained_block_restarts_converge_and_iteration_limits_keep_each_residual() {
    let ctx = Ctx::new();
    let (h, vectors) = fixture(8);
    let factors = DoubleFactorized::from_vectors(&ctx, &vectors, 0.).unwrap();
    let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0., 0.).unwrap();
    let sector = view.sector(&ctx, 1, 0).unwrap();
    let options = SectorSolverOptions {
        max_subspace: 4,
        ..SectorSolverOptions::default()
    };
    let got = sector.lowest_ritz_pairs(&ctx, &options, 2, None).unwrap();
    let (exact, _) = linalg::eigh(&ctx, &h).unwrap();
    assert_eq!(got.stop, SectorStop::ResidualConverged);
    assert!(got.restarts > 0);
    assert!(!got.full_sector_subspace);
    for (root, e) in got.roots.iter().zip(exact) {
        assert!((root.energy - e).abs() < 1e-9);
    }
    let limited = sector
        .lowest_ritz_pairs(
            &ctx,
            &SectorSolverOptions {
                max_iterations: 1,
                ..options
            },
            2,
            None,
        )
        .unwrap();
    assert_eq!(limited.stop, SectorStop::IterationLimit);
    assert_eq!(limited.operator_applications, 4);
    assert!(
        limited
            .roots
            .iter()
            .any(|r| r.residual_norm_ha > options.residual_tolerance_ha)
    );
}

#[test]
fn work_admission_and_returned_block_storage_are_accounted() {
    let owner = Ctx::new();
    let (h, v) = fixture(3);
    let factors = DoubleFactorized::from_vectors(&owner, &v, 0.).unwrap();
    let view = SpectralHamiltonian::new(&owner, &h, &factors, 0., 0.).unwrap();
    let sector = view.sector(&owner, 1, 1).unwrap();
    let options = SectorSolverOptions::default();
    let plan = work_plan(3, 1, 1, options, 2).unwrap();
    let solver_bytes = plan.bytes - 8 * plan.determinants as u64;
    let small = Ctx::new().with_memory_limit(solver_bytes - 1);
    assert_eq!(
        sector
            .lowest_ritz_pairs(&small, &options, 2, None)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(small.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(solver_bytes);
    let got = solve_roots(&exact, &sector, &options, 2, None).unwrap();
    assert!(exact.memory().used() >= 1 << 20);
    drop(got);
    assert_eq!(exact.memory().used(), 0);
    assert!(maximum_work_plan(options, 2).unwrap().bytes >= plan.bytes);
}

#[test]
fn multi_root_sector_beyond_dense_oracle_fits_below_a_sector_matrix_budget() {
    let owner = Ctx::new();
    let n = 8;
    let mut h = Matrix::zeros(n, n);
    for p in 0..n {
        h.set(p, p, -2. + 0.7 * p as f64);
    }
    let factors = DoubleFactorized::from_vectors(&owner, &[Matrix::zeros(n, n)], 0.).unwrap();
    let view = SpectralHamiltonian::new(&owner, &h, &factors, 0.5, -0.1).unwrap();
    let ctx = Ctx::new().with_memory_limit(3 << 20);
    let sector = view.sector(&ctx, 2, 2).unwrap();
    let d = sector.determinants().len();
    assert_eq!(d, 784);
    assert!(8 * d * d > 3 << 20);
    let options = SectorSolverOptions {
        max_subspace: 16,
        ..SectorSolverOptions::default()
    };
    let got = solve_roots(&ctx, &sector, &options, 3, None).unwrap();
    assert_eq!(got.stop, SectorStop::ResidualConverged);
    assert!(!got.full_sector_subspace);
    for (root, energy) in got.roots.iter().zip([-6.6, -5.9, -5.9]) {
        assert!(
            (root.electronic_energy - energy).abs() < 1e-9,
            "expected {energy}, roots {:?}",
            got.roots
                .iter()
                .map(|r| (r.electronic_energy, r.residual_norm_ha))
                .collect::<Vec<_>>()
        );
        assert!((root.energy - (energy + 0.4)).abs() < 1e-9);
    }
    drop(got);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_dependent_and_nonfinite_starts_and_invalid_controls_are_refused() {
    let ctx = Ctx::new();
    let (h, v) = fixture(3);
    let factors = DoubleFactorized::from_vectors(&ctx, &v, 0.).unwrap();
    let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0., 0.).unwrap();
    let sector = view.sector(&ctx, 1, 0).unwrap();
    let options = SectorSolverOptions::default();
    for roots in [0, 4, 65] {
        assert!(
            sector
                .lowest_ritz_pairs(&ctx, &options, roots, None)
                .is_err()
        );
    }
    assert!(
        sector
            .lowest_ritz_pairs(
                &ctx,
                &SectorSolverOptions {
                    max_subspace: 2,
                    ..options
                },
                2,
                None
            )
            .is_err()
    );
    for initial in [
        Matrix::zeros(3, 2),
        Matrix::identity(3),
        Matrix::from_col_major(3, 2, vec![1.; 6]).unwrap(),
        Matrix::from_col_major(3, 2, vec![f64::NAN; 6]).unwrap(),
    ] {
        assert!(
            sector
                .lowest_ritz_pairs(&ctx, &options, 2, Some(&initial))
                .is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(work_plan(usize::MAX, 0, 0, options, 1).is_err());
    assert!(work_plan(32, 16, 16, options, 2).is_err());
}

#[test]
fn supplied_excited_invariant_block_is_not_misrepresented_as_global_root_certification() {
    let ctx = Ctx::new();
    let mut h = Matrix::identity(3);
    h.set(0, 0, -3.);
    h.set(1, 1, -2.);
    let factors = DoubleFactorized::from_vectors(&ctx, &[Matrix::zeros(3, 3)], 0.).unwrap();
    let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0., 0.).unwrap();
    let sector = view.sector(&ctx, 1, 0).unwrap();
    let initial = Matrix::from_col_major(3, 2, vec![0., 1., 0., 0., 0., 1.]).unwrap();
    let got = sector
        .lowest_ritz_pairs(&ctx, &SectorSolverOptions::default(), 2, Some(&initial))
        .unwrap();
    assert_eq!(got.stop, SectorStop::ResidualConverged);
    assert!(!got.full_sector_subspace);
    assert!((got.roots[0].energy + 2.).abs() < 1e-14);
}

#[test]
fn live_cancellation_releases_block_storage_and_concurrent_runs_are_identical() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel(Ctx);
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.iteration.is_some() {
                self.0.cancel_token().cancel();
            }
        }
    }
    let owner = Ctx::new();
    let (h, v) = fixture(3);
    let factors = DoubleFactorized::from_vectors(&owner, &v, 0.).unwrap();
    let view = SpectralHamiltonian::new(&owner, &h, &factors, 0., 0.).unwrap();
    let sector = view.sector(&owner, 1, 1).unwrap();
    let base = Ctx::new();
    let live = base.clone().with_progress(Arc::new(Cancel(base.clone())));
    assert_eq!(
        sector
            .lowest_ritz_pairs(&live, &SectorSolverOptions::default(), 2, None)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(base.memory().used(), 0);
    let run = || {
        let ctx = Ctx::new();
        let got = sector
            .lowest_ritz_pairs(&ctx, &SectorSolverOptions::default(), 2, None)
            .unwrap();
        got.roots
            .iter()
            .flat_map(|r| {
                [r.energy.to_bits(), r.residual_norm_ha.to_bits()]
                    .into_iter()
                    .chain(r.coefficients.iter().map(|x| x.to_bits()))
            })
            .collect::<Vec<_>>()
    };
    let expected = run();
    std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..8).map(|_| scope.spawn(run)).collect();
        for job in jobs {
            assert_eq!(job.join().unwrap(), expected);
        }
    });
}
