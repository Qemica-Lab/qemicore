use super::*;
use crate::encoding::DoubleFactorized;
use qemicore_tensor::{dual::Dual, linalg::eigh};

fn fixture(n: usize) -> (Matrix<f64>, Vec<Matrix<f64>>) {
    let mut h = Matrix::zeros(n, n);
    let mut w = Matrix::zeros(n, n);
    for p in 0..n {
        h.set(p, p, p as f64 * 0.7 - 2.0);
        w.set(p, p, 0.3 - p as f64 * 0.11);
        for q in 0..p {
            let x = 0.07 / (p + q + 1) as f64;
            h.set(p, q, x);
            h.set(q, p, x);
            w.set(p, q, -x);
            w.set(q, p, -x);
        }
    }
    (
        h,
        vec![
            w,
            Matrix::identity(n)
                .axpy(-0.98, &Matrix::identity(n))
                .unwrap(),
        ],
    )
}

#[test]
fn enumeration_matches_full_fock_and_handles_bit_63() {
    let ctx = Ctx::new();
    for n in 1..=6 {
        let h = Matrix::identity(n);
        let factors = DoubleFactorized::from_vectors(&ctx, &[Matrix::zeros(n, n)], 0.0).unwrap();
        let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.0, 0.0).unwrap();
        for alpha in 0..=n {
            for beta in 0..=n {
                let sector = view.sector(&ctx, alpha, beta).unwrap();
                let reference: Vec<_> = (0..1_u64 << (2 * n))
                    .filter(|bits| {
                        (bits & 0x5555_5555_5555_5555).count_ones() as usize == alpha
                            && (bits & 0xaaaa_aaaa_aaaa_aaaa).count_ones() as usize == beta
                    })
                    .collect();
                assert_eq!(sector.determinants(), reference);
                assert_eq!(sector.occupations(), (alpha, beta));
            }
        }
    }
    let h = Matrix::identity(32);
    let factors = DoubleFactorized::from_vectors(&ctx, &[Matrix::zeros(32, 32)], 0.0).unwrap();
    let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.0, 0.0).unwrap();
    for (a, b, bits, energy) in [
        (0, 0, 0, 0.0_f64),
        (32, 32, u64::MAX, 64.0),
        (0, 32, 0xaaaa_aaaa_aaaa_aaaa, 32.0),
    ] {
        let sector = view.sector(&ctx, a, b).unwrap();
        assert_eq!(sector.determinants(), &[bits]);
        let pair = sector
            .lowest_ritz(&ctx, &SectorSolverOptions::default(), None)
            .unwrap();
        assert_eq!(pair.energy.to_bits(), energy.to_bits());
        assert_eq!(pair.stop, SectorStop::ResidualConverged);
        assert!(pair.full_sector_subspace);
    }
}

#[test]
fn shape_only_work_plan_matches_solver_workspace_and_reservation_policy() {
    let owner = Ctx::new();
    let (h, vectors) = fixture(3);
    let factors = DoubleFactorized::from_vectors(&owner, &vectors, 0.0).unwrap();
    let view = SpectralHamiltonian::new(&owner, &h, &factors, 0.0, 0.0).unwrap();
    for (alpha, beta) in [(0, 0), (1, 1), (3, 3)] {
        let options = SectorSolverOptions::default();
        let plan = work_plan(3, alpha, beta, options).unwrap();
        let exact = Ctx::new().with_memory_limit(plan.bytes);
        let sector = view.sector(&exact, alpha, beta).unwrap();
        assert_eq!(sector.determinants().len(), plan.determinants);
        let pair = sector.lowest_ritz(&exact, &options, None).unwrap();
        // The plan includes all owned bytes; the shared manager intentionally
        // does not charge individual reservations smaller than one MiB.
        assert_eq!(exact.memory().used(), 0);
        drop(pair);
        drop(sector);
        assert_eq!(exact.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(plan.bytes - 8 * plan.determinants as u64 - 1);
        let sector = view.sector(&short, alpha, beta).unwrap();
        assert_eq!(
            sector
                .lowest_ritz(&short, &options, None)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert!(maximum_work_plan(options).unwrap().bytes >= plan.bytes);
    }
    let options = SectorSolverOptions::default();
    assert!(work_plan(33, 1, 1, options).is_err());
    assert!(work_plan(3, 4, 1, options).is_err());
    assert!(work_plan(32, 16, 16, options).is_err());
    assert!(
        maximum_work_plan(SectorSolverOptions {
            max_iterations: 0,
            ..options
        })
        .is_err()
    );
    // Above the accounting threshold, retained determinants participate in
    // admission: one byte below the combined plan refuses before solver allocation.
    let h = Matrix::identity(32);
    let factors = DoubleFactorized::from_vectors(&owner, &[Matrix::zeros(32, 32)], 0.0).unwrap();
    let view = SpectralHamiltonian::new(&owner, &h, &factors, 0.0, 0.0).unwrap();
    let plan = work_plan(32, 2, 2, options).unwrap();
    let short = Ctx::new().with_memory_limit(plan.bytes - 1);
    let sector = view.sector(&short, 2, 2).unwrap();
    assert_eq!(short.memory().used(), 8 * plan.determinants as u64);
    assert_eq!(
        sector
            .lowest_ritz(&short, &options, None)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(sector);
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn actions_and_ritz_match_independent_pauli_and_dense_oracles() {
    let ctx = Ctx::new();
    let (h, vectors) = fixture(3);
    for threshold in [0.0, 0.015, 1.0] {
        let factors = DoubleFactorized::from_vectors(&ctx, &vectors, threshold).unwrap();
        let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.7, -1.2).unwrap();
        let rebuilt: Vec<_> = (0..vectors.len())
            .map(|l| factors.reconstruct_factor(&ctx, l).unwrap())
            .collect();
        // Deliberately materialize n^4/Pauli only in the small independent test.
        let eri: Vec<_> = (0..81)
            .map(|i| {
                rebuilt
                    .iter()
                    .map(|w| w.get(i / 27, i / 9 % 3) * w.get(i / 3 % 3, i % 3))
                    .sum()
            })
            .collect();
        let full = qemicore_ops::jordan_wigner::hamiltonian(&h, &eri)
            .unwrap()
            .to_matrix()
            .unwrap();
        for alpha in 0..=3 {
            for beta in 0..=3 {
                let sector = view.sector(&ctx, alpha, beta).unwrap();
                let d = sector.determinants.len();
                for col in 0..d {
                    let mut unit = vec![0.0; d];
                    unit[col] = 1.0;
                    let mut out = vec![0.0; d];
                    sector.apply(&ctx, &unit, &mut out).unwrap();
                    for (row, value) in out.iter().enumerate() {
                        let expected = full.get(
                            usize::try_from(sector.determinants[row]).unwrap(),
                            usize::try_from(sector.determinants[col]).unwrap(),
                        );
                        assert!(
                            (value - expected).abs() < 2e-12,
                            "({alpha},{beta})[{row},{col}]: {value} != {expected}"
                        );
                    }
                }
                let pair = sector
                    .lowest_ritz(&ctx, &SectorSolverOptions::default(), None)
                    .unwrap();
                let exact = view.ground_state_sector(&ctx, alpha, beta).unwrap();
                assert_eq!(pair.stop, SectorStop::ResidualConverged);
                assert!((pair.energy - exact.energy).abs() < 2e-11);
                assert_eq!(pair.operator_applications, pair.iterations * 2);
                let norm: f64 = pair.coefficients.iter().map(|x| x * x).sum();
                assert!((norm - 1.0).abs() < 2e-14);
                let mut hc = vec![0.0; d];
                sector.apply(&ctx, &pair.coefficients, &mut hc).unwrap();
                let residual = hc
                    .iter()
                    .zip(&pair.coefficients)
                    .fold(0.0_f64, |r, (h, c)| r.hypot(h - pair.electronic_energy * c));
                assert!((residual - pair.residual_norm_ha).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn generic_action_preserves_state_tangents_and_rejects_nonfinite_channels() {
    let ctx = Ctx::new();
    let (h, vectors) = fixture(3);
    let factors = DoubleFactorized::from_vectors(&ctx, &vectors, 0.0).unwrap();
    let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.0, 0.0).unwrap();
    let sector = view.sector(&ctx, 2, 1).unwrap();
    let d = sector.determinants.len();
    let input: Vec<_> = (0..d)
        .map(|i| Dual {
            value: i as f64 * 0.17,
            derivative: 0.3 - i as f64 * 0.1,
        })
        .collect();
    let mut dual = vec![Dual::constant(0.0); d];
    sector.apply(&ctx, &input, &mut dual).unwrap();
    let mut values = vec![0.0; d];
    let mut derivatives = vec![0.0; d];
    sector
        .apply(
            &ctx,
            &input.iter().map(|v| v.value).collect::<Vec<_>>(),
            &mut values,
        )
        .unwrap();
    sector
        .apply(
            &ctx,
            &input.iter().map(|v| v.derivative).collect::<Vec<_>>(),
            &mut derivatives,
        )
        .unwrap();
    for i in 0..d {
        assert_eq!(dual[i].value.to_bits(), values[i].to_bits());
        assert!((dual[i].derivative - derivatives[i]).abs() < 1e-14);
    }
    let bad = vec![
        Dual {
            value: 0.0,
            derivative: f64::NAN
        };
        d
    ];
    assert_eq!(
        sector.apply(&ctx, &bad, &mut dual).unwrap_err().code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        sector.apply(&ctx, &[0.0], &mut values).unwrap_err().code(),
        "INVALID_INPUT"
    );
}

#[test]
fn larger_noninteracting_sector_fits_where_dense_matrix_cannot() {
    let ctx = Ctx::new().with_memory_limit(1024 * 1024);
    let (h, _) = fixture(8);
    let factors = DoubleFactorized::from_vectors(&ctx, &[Matrix::zeros(8, 8)], 0.0).unwrap();
    let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.7, -0.2).unwrap();
    let sector = view.sector(&ctx, 2, 2).unwrap();
    assert_eq!(sector.determinants.len(), 784);
    assert!(ctx.memory().check(784 * 784 * 8).is_err());
    let options = SectorSolverOptions {
        max_subspace: 12,
        residual_tolerance_ha: 1e-8,
        ..SectorSolverOptions::default()
    };
    let got = sector.lowest_ritz(&ctx, &options, None).unwrap();
    let orbital = eigh(&ctx, &h).unwrap().0;
    assert_eq!(got.stop, SectorStop::ResidualConverged);
    assert!((got.energy - (2.0 * (orbital[0] + orbital[1]) + 0.5)).abs() < 1e-10);
    assert!(got.restarts > 0);
    assert!(!got.full_sector_subspace);
}

#[test]
fn larger_interacting_sector_matches_occupation_energy_formula() {
    let ctx = Ctx::new();
    let n = 7;
    let mut h = Matrix::zeros(n, n);
    let mut w = Matrix::zeros(n, n);
    for p in 0..n {
        h.set(p, p, p as f64 * 0.31 - 1.8);
        w.set(p, p, 0.4 - p as f64 * 0.07);
    }
    let factors = DoubleFactorized::from_vectors(&ctx, &[w.clone()], 0.0).unwrap();
    let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.0, 0.0).unwrap();
    let sector = view.sector(&ctx, 2, 1).unwrap();
    let exact = sector
        .determinants
        .iter()
        .map(|bits| {
            let mut one = 0.0;
            let mut linear = 0.0;
            let mut square = 0.0;
            for p in 0..n {
                let count = f64::from(((bits >> (2 * p)) & 3).count_ones());
                one += count * h.get(p, p);
                linear += count * w.get(p, p);
                square += count * w.get(p, p).powi(2);
            }
            one + 0.5 * (linear * linear - square)
        })
        .fold(f64::INFINITY, f64::min);
    let got = sector
        .lowest_ritz(&ctx, &SectorSolverOptions::default(), None)
        .unwrap();
    assert_eq!(got.stop, SectorStop::ResidualConverged);
    assert!((got.energy - exact).abs() < 1e-11);
}

#[test]
fn limits_constants_and_excited_invariant_starts_are_explicit() {
    let ctx = Ctx::new();
    let h = Matrix::from_col_major(2, 2, vec![-2.0, 0.0, 0.0, 1.0]).unwrap();
    let factors = DoubleFactorized::from_vectors(&ctx, &[Matrix::zeros(2, 2)], 0.0).unwrap();
    let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.0, 0.0).unwrap();
    let sector = view.sector(&ctx, 1, 0).unwrap();
    let options = SectorSolverOptions::default();
    let excited = sector
        .lowest_ritz(&ctx, &options, Some(&[0.0, 1.0]))
        .unwrap();
    assert_eq!(excited.energy.to_bits(), 1.0_f64.to_bits());
    assert_eq!(excited.stop, SectorStop::ResidualConverged);
    assert!(
        !excited.full_sector_subspace,
        "residual convergence must not imply complete search"
    );
    let limited = sector
        .lowest_ritz(
            &ctx,
            &SectorSolverOptions {
                max_iterations: 1,
                ..options
            },
            None,
        )
        .unwrap();
    assert_eq!(limited.stop, SectorStop::IterationLimit);
    assert!(limited.residual_norm_ha > 1e-3);
    let ground = sector.lowest_ritz(&ctx, &options, None).unwrap();
    assert!((ground.energy + 2.0).abs() < 1e-13);
    let shifted = SpectralHamiltonian::new(&ctx, &h, &factors, 1e15, -0.5).unwrap();
    let shifted = shifted
        .sector(&ctx, 1, 0)
        .unwrap()
        .lowest_ritz(&ctx, &options, None)
        .unwrap();
    assert_eq!(shifted.coefficients, ground.coefficients);
    assert_eq!(
        shifted.residual_norm_ha.to_bits(),
        ground.residual_norm_ha.to_bits()
    );
    assert_eq!(
        shifted.electronic_energy.to_bits(),
        ground.electronic_energy.to_bits()
    );
    for start in [&[0.0, 0.0][..], &[1.0][..], &[f64::NAN, 0.0][..]] {
        assert_eq!(
            sector
                .lowest_ritz(&ctx, &options, Some(start))
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for bad in [
        SectorSolverOptions {
            max_subspace: 1,
            ..options
        },
        SectorSolverOptions {
            max_iterations: 0,
            ..options
        },
        SectorSolverOptions {
            residual_tolerance_ha: f64::NAN,
            ..options
        },
    ] {
        assert_eq!(
            sector.lowest_ritz(&ctx, &bad, None).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    let huge_start = sector
        .lowest_ritz(&ctx, &options, Some(&[f64::MAX, f64::MAX]))
        .unwrap();
    assert!((huge_start.energy + 2.0).abs() < 1e-13);
}

#[test]
fn memory_admission_retention_cancellation_and_dimension_guards() {
    let ctx = Ctx::new();
    let (h, vectors) = fixture(3);
    let factors = DoubleFactorized::from_vectors(&ctx, &vectors, 0.0).unwrap();
    let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.0, 0.0).unwrap();
    assert!(view.sector(&ctx, 4, 0).is_err());
    assert!(sector_dimension(33, 0, 0).is_err());
    assert!(sector_dimension(32, 16, 16).is_err());
    assert!(sector_dimension(usize::MAX, 0, 0).is_err());
    let tiny = Ctx::new().with_memory_limit(1);
    assert_eq!(view.sector(&tiny, 1, 1).unwrap_err().code(), "MEM_EXCEEDED");
    let sector = view.sector(&ctx, 1, 1).unwrap();
    let mut out = vec![0.0; 9];
    assert_eq!(
        sector.apply(&tiny, &[1.0; 9], &mut out).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(
        sector
            .lowest_ritz(&tiny, &SectorSolverOptions::default(), None)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(tiny.memory().used(), 0);
    let exact_action = Ctx::new().with_memory_limit(sector.action_workspace_bytes::<f64>());
    sector.apply(&exact_action, &[1.0; 9], &mut out).unwrap();
    let short = Ctx::new().with_memory_limit(sector.action_workspace_bytes::<f64>() - 1);
    assert_eq!(
        sector
            .apply(&short, &[1.0; 9], &mut out)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        view.sector(&cancelled, 1, 1).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(
        sector
            .apply(&cancelled, &[1.0; 9], &mut out)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        sector
            .lowest_ritz(&cancelled, &SectorSolverOptions::default(), None)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );

    let retained = Ctx::new().with_memory_limit(4 * 1024 * 1024);
    let h = Matrix::identity(20);
    let factors = DoubleFactorized::from_vectors(&ctx, &[Matrix::zeros(20, 20)], 0.0).unwrap();
    let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.0, 0.0).unwrap();
    let sector = view.sector(&retained, 3, 2).unwrap();
    assert_eq!(sector.determinants.len(), 216_600);
    assert_eq!(retained.memory().used(), 216_600 * 8);
    drop(sector);
    assert_eq!(retained.memory().used(), 0);
}

#[test]
fn overflow_is_refused_in_actions_and_total_energy() {
    let ctx = Ctx::new();
    let h = Matrix::from_col_major(1, 1, vec![f64::MAX]).unwrap();
    let factors = DoubleFactorized::from_vectors(&ctx, &[Matrix::zeros(1, 1)], 0.0).unwrap();
    let view = SpectralHamiltonian::new(&ctx, &h, &factors, f64::MAX, 0.0).unwrap();
    let sector = view.sector(&ctx, 1, 1).unwrap();
    assert_eq!(
        sector.apply(&ctx, &[1.0], &mut [0.0]).unwrap_err().code(),
        "NUMERIC"
    );
    let sector = view.sector(&ctx, 1, 0).unwrap();
    assert_eq!(
        sector
            .lowest_ritz(&ctx, &SectorSolverOptions::default(), None)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
}

#[test]
fn live_iteration_cancellation_releases_solver_scratch() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;

    struct CancelOnIteration(Ctx);
    impl ProgressSink for CancelOnIteration {
        fn emit(&self, progress: &Progress) {
            if progress.iteration.is_some() {
                self.0.cancel_token().cancel();
            }
        }
    }
    let base = Ctx::new().with_memory_limit(8 * 1024 * 1024);
    let ctx = base
        .clone()
        .with_progress(Arc::new(CancelOnIteration(base)));
    let (h, vectors) = fixture(9);
    let factors = DoubleFactorized::from_vectors(&ctx, &vectors, 0.0).unwrap();
    let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.0, 0.0).unwrap();
    let sector = view.sector(&ctx, 2, 2).unwrap();
    let before = ctx.memory().used();
    let options = SectorSolverOptions {
        max_subspace: 64,
        ..SectorSolverOptions::default()
    };
    assert_eq!(
        sector.lowest_ritz(&ctx, &options, None).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), before);
}
