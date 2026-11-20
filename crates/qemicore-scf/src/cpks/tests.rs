use super::*;
use crate::fock::{Contribution, Density, Evaluated, FockContribution};

fn diagonal(values: &[f64]) -> Matrix<f64> {
    let mut m = Matrix::square(values.len());
    for (i, &v) in values.iter().enumerate() {
        m.set(i, i, v);
    }
    m
}

use fixture::LinearKernel;

// A test-only mock, nested so method-card discovery does not advertise it as
// a production Fock contribution. The parent module is already cfg(test).
mod fixture {
    use super::*;

    pub(super) struct LinearKernel {
        pub(super) coupling: [[f64; 2]; 2],
        pub(super) exchange: f64,
    }

    impl FockContribution for LinearKernel {
        fn name(&self) -> &'static str {
            "test-linear"
        }
        fn exact_exchange(&self) -> f64 {
            self.exchange
        }
        fn evaluate(&self, _: &Ctx, _: &Density<'_>) -> Result<Evaluated> {
            Ok(Evaluated {
                energy: 0.0,
                fock: None,
            })
        }
    }

    impl FockResponse for LinearKernel {
        fn response_workspace_bytes(&self) -> Result<u64> {
            Ok(1 << 20)
        }
        fn response(
            &self,
            ctx: &Ctx,
            reference: [&Matrix<f64>; 2],
            direction: [&Matrix<f64>; 2],
        ) -> Result<Contribution> {
            let _memory = Reservation::new(ctx, self.response_workspace_bytes()?)?;
            assert!(reference[0].get(0, 0) > 0.0);
            let alpha = soscf::scaled(direction[0], self.coupling[0][0])
                .axpy(self.coupling[0][1], direction[1])?;
            let beta = soscf::scaled(direction[0], self.coupling[1][0])
                .axpy(self.coupling[1][1], direction[1])?;
            Ok(Contribution::Unrestricted { alpha, beta })
        }
    }
}

#[test]
fn coupled_spin_factors_match_an_independent_two_by_two_inverse() {
    let c = diagonal(&[1.0, 1.0]);
    let fa = diagonal(&[-1.0, 2.0]);
    let fb = diagonal(&[-0.5, 1.5]);
    let v = Matrix::from_col_major(2, 2, vec![0.0, 0.3, 0.3, 0.0]).unwrap();
    let eri = Repulsion::Dense(vec![0.0; 16]);
    for coupling in [[[0.4, 0.2], [0.2, 0.6]], [[0.4, 0.7], [-0.1, 0.6]]] {
        let kernel = LinearKernel {
            coupling,
            exchange: 0.0,
        };
        let got = solve_uks(
            &Ctx::new(),
            [&fa, &fb],
            [&c; 2],
            [1, 1],
            &eri,
            std::slice::from_ref(&v),
            &kernel,
        )
        .unwrap();
        // H=2*(diag(gaps)+coupling), rhs=(0.6,0.6).
        let a = 2.0 * (3.0 + coupling[0][0]);
        let b = 2.0 * coupling[0][1];
        let d = 2.0 * (2.0 + coupling[1][1]);
        let cc = 2.0 * coupling[1][0];
        let expected = 0.36 * (a + d - b - cc) / (a * d - b * cc);
        assert!((got.tensor[0][0] - expected).abs() < 1e-13);
        assert!(got.residual <= TOLERANCE);
    }
}

#[test]
fn restricted_and_empty_spin_limits_match_hf() {
    let c = diagonal(&[1.0, 1.0]);
    let f = diagonal(&[-1.0, 2.0]);
    let v = [Matrix::from_col_major(2, 2, vec![0.0, 0.3, 0.3, 0.0]).unwrap()];
    let eri = Repulsion::Dense(vec![0.0; 16]);
    let kernel = LinearKernel {
        coupling: [[0.0; 2]; 2],
        exchange: 1.0,
    };
    let ctx = Ctx::new();
    let restricted = solve_rks(&ctx, &f, &c, 1, &eri, &v, &kernel).unwrap();
    let hf = crate::cphf::solve(&ctx, &f, &c, 1, &eri, &v, 1.0).unwrap();
    assert!((restricted.tensor[0][0] - hf.tensor[0][0]).abs() < 1e-14);
    let one = solve_uks(&ctx, [&f; 2], [&c; 2], [1, 0], &eri, &v, &kernel).unwrap();
    assert!((2.0 * one.tensor[0][0] - restricted.tensor[0][0]).abs() < 1e-14);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn restricted_response_enforces_shared_rotations_for_asymmetric_spin_kernels() {
    let c = diagonal(&[1.0, 1.0]);
    let f = diagonal(&[-1.0, 2.0]);
    let v = [Matrix::from_col_major(2, 2, vec![0.0, 0.3, 0.3, 0.0]).unwrap()];
    let eri = Repulsion::Dense(vec![0.0; 16]);
    let kernel = LinearKernel {
        coupling: [[0.4, 0.7], [-0.1, 0.6]],
        exchange: 0.0,
    };
    let ctx = Ctx::new();
    let restricted = solve_rks(&ctx, &f, &c, 1, &eri, &v, &kernel).unwrap();
    let open = solve_uks(&ctx, [&f; 2], [&c; 2], [1, 1], &eri, &v, &kernel).unwrap();
    let expected = 4.0 * 0.3 * 0.3 / (3.0 + 0.5 * (0.4 + 0.7 - 0.1 + 0.6));
    assert!((restricted.tensor[0][0] - expected).abs() < 1e-13);
    assert!((restricted.tensor[0][0] - open.tensor[0][0]).abs() > 1e-5);
}

#[test]
fn gmres_checks_true_residual_for_a_nonsymmetric_indefinite_operator() {
    let matrix =
        Matrix::from_col_major(3, 3, vec![-2.0, 0.4, 0.0, 1.3, 3.0, -0.2, 0.0, 0.7, 1.0]).unwrap();
    let exact = Matrix::from_col_major(3, 1, vec![0.7, -0.2, 0.5]).unwrap();
    let rhs = vec![matrix.matmul(&exact).unwrap()];
    let diagonal = vec![Matrix::from_col_major(3, 1, vec![-2.0, 3.0, 1.0]).unwrap()];
    let (got, _, residual) = gmres::solve(&Ctx::new(), &rhs, &diagonal, |v| {
        Ok(vec![matrix.matmul(&v[0])?])
    })
    .unwrap();
    assert!(got[0].axpy(-1.0, &exact).unwrap().max_abs() < 1e-13);
    assert!(residual < 1e-13);
    let zero = vec![Matrix::zeros(3, 1)];
    assert!(gmres::solve(&Ctx::new(), &rhs, &diagonal, |_| Ok(zero.clone())).is_err());
}

#[test]
fn gmres_restarts_without_a_dense_excitation_matrix() {
    let n = 48;
    let rhs = vec![
        Matrix::from_col_major(n, 1, (0..n).map(|i| 1.0 + (i as f64).sin()).collect()).unwrap(),
    ];
    let diagonal = vec![Matrix::from_col_major(n, 1, vec![1.0; n]).unwrap()];
    let apply = |v: &Rotation| -> Result<Rotation> {
        Ok(vec![Matrix::from_col_major(
            n,
            1,
            (0..n)
                .map(|i| (0.2 + i as f64 / 7.0) * v[0].get(i, 0) + 0.07 * v[0].get((i + 1) % n, 0))
                .collect(),
        )?])
    };
    let (solution, iterations, residual) =
        gmres::solve(&Ctx::new(), &rhs, &diagonal, apply).unwrap();
    assert!(iterations > RESTART);
    assert!(residual <= TOLERANCE);
    assert!(
        soscf::norm(&soscf::axpy(&rhs, -1.0, &apply(&solution).unwrap()).unwrap())
            / soscf::norm(&rhs)
            <= TOLERANCE
    );
}

#[test]
fn combined_admission_reference_validation_and_cancellation() {
    let c = diagonal(&[1.0, 1.0]);
    let f = diagonal(&[-1.0, 2.0]);
    let v = [Matrix::from_col_major(2, 2, vec![0.0, 0.3, 0.3, 0.0]).unwrap()];
    let eri = Repulsion::Dense(vec![0.0; 16]);
    let kernel = LinearKernel {
        coupling: [[0.1, 0.2], [0.2, 0.1]],
        exchange: 0.25,
    };
    let bytes = workspace_bytes(2, 1).unwrap() + kernel.response_workspace_bytes().unwrap();
    let small = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        solve_rks(&small, &f, &c, 1, &eri, &v, &kernel),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(small.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    solve_rks(&exact, &f, &c, 1, &eri, &v, &kernel).unwrap();
    assert_eq!(exact.memory().used(), 0);
    assert!(workspace_bytes(usize::MAX, 1).is_err());
    assert!(solve_rks(&exact, &f, &c, 3, &eri, &v, &kernel).is_err());
    let mut moving = f.clone();
    moving.set(0, 1, 0.01);
    moving.set(1, 0, 0.01);
    assert!(solve_rks(&exact, &moving, &c, 1, &eri, &v, &kernel).is_err());
    exact.cancel_token().cancel();
    assert!(matches!(
        solve_rks(&exact, &f, &c, 1, &eri, &v, &kernel),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(exact.memory().used(), 0);
}

#[test]
fn malformed_callbacks_and_live_cancellation_do_not_leak_reservations() {
    struct BadKernel(u8);
    impl FockContribution for BadKernel {
        fn name(&self) -> &'static str {
            "bad-kernel"
        }
        fn exact_exchange(&self) -> f64 {
            if self.0 == 6 { f64::NAN } else { 0.0 }
        }
        fn evaluate(&self, _: &Ctx, _: &Density<'_>) -> Result<Evaluated> {
            Ok(Evaluated {
                energy: 0.0,
                fock: None,
            })
        }
    }
    impl FockResponse for BadKernel {
        fn response_workspace_bytes(&self) -> Result<u64> {
            Ok(if self.0 == 7 { u64::MAX } else { 1 << 20 })
        }
        fn response(
            &self,
            ctx: &Ctx,
            _: [&Matrix<f64>; 2],
            _: [&Matrix<f64>; 2],
        ) -> Result<Contribution> {
            let _memory = Reservation::new(ctx, 1 << 20)?;
            let mut m = Matrix::zeros(2, 2);
            match self.0 {
                0 => {
                    return Err(QError::Unsupported {
                        what: "test kernel".into(),
                        hint: None,
                    });
                }
                1 => m = Matrix::zeros(3, 3),
                2 => m.set(0, 0, f64::NAN),
                3 => m.set(0, 1, 1.0),
                4 => m.set(0, 0, 1.0),
                5 => ctx.cancel_token().cancel(),
                _ => panic!("invalid metadata must be refused before callback"),
            }
            Ok(Contribution::Restricted(m))
        }
    }
    let c = diagonal(&[1.0, 1.0]);
    let f = diagonal(&[-1.0, 2.0]);
    let v = [Matrix::from_col_major(2, 2, vec![0.0, 0.3, 0.3, 0.0]).unwrap()];
    let eri = Repulsion::Dense(vec![0.0; 16]);
    for mode in 0..8 {
        let ctx = Ctx::new().with_memory_limit(workspace_bytes(2, 1).unwrap() + (1 << 20));
        let error = solve_rks(&ctx, &f, &c, 1, &eri, &v, &BadKernel(mode)).unwrap_err();
        match mode {
            0 => assert!(matches!(error, QError::Unsupported { .. })),
            5 => assert!(matches!(error, QError::Cancelled { .. })),
            6 | 7 => assert!(matches!(error, QError::InvalidInput { .. })),
            _ => assert!(matches!(error, QError::Numeric { .. })),
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn a_false_arnoldi_residual_cannot_claim_success() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let count = AtomicUsize::new(0);
    let rhs = vec![diagonal(&[1.0])];
    let result = gmres::solve(&Ctx::new(), &rhs, &rhs, |v| {
        // Simulate an inconsistent callback: the Krylov estimate is zero,
        // but applying the actual verification operator leaves a residual.
        let factor = if count.fetch_add(1, Ordering::SeqCst) == 0 {
            2.0
        } else {
            3.0
        };
        Ok(vec![soscf::scaled(&v[0], factor)])
    });
    assert!(matches!(result, Err(QError::Numeric { .. })));
    assert!(count.load(Ordering::SeqCst) >= 2);
    let zero = vec![diagonal(&[0.0])];
    let (_, iterations, residual) = gmres::solve(&Ctx::new(), &zero, &rhs, |_| {
        panic!("zero rhs needs no solve")
    })
    .unwrap();
    assert_eq!(iterations, 0);
    assert_eq!(residual.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn a_nonreciprocal_kernel_returns_raw_unsymmetrized_response() {
    struct Nonreciprocal;
    impl FockContribution for Nonreciprocal {
        fn name(&self) -> &'static str {
            "nonreciprocal"
        }
        fn exact_exchange(&self) -> f64 {
            0.0
        }
        fn evaluate(&self, _: &Ctx, _: &Density<'_>) -> Result<Evaluated> {
            Ok(Evaluated {
                energy: 0.0,
                fock: None,
            })
        }
    }
    impl FockResponse for Nonreciprocal {
        fn response_workspace_bytes(&self) -> Result<u64> {
            Ok(0)
        }
        fn response(
            &self,
            _: &Ctx,
            _: [&Matrix<f64>; 2],
            direction: [&Matrix<f64>; 2],
        ) -> Result<Contribution> {
            let mut alpha = Matrix::zeros(3, 3);
            alpha.set(0, 1, 0.7 * direction[0].get(0, 2));
            alpha.set(1, 0, alpha.get(0, 1));
            Ok(Contribution::Unrestricted {
                alpha,
                beta: Matrix::zeros(3, 3),
            })
        }
    }
    let c = diagonal(&[1.0; 3]);
    let f = diagonal(&[-1.0, 1.0, 2.0]);
    let operators: Vec<_> = [1, 2]
        .map(|i| {
            let mut v = Matrix::zeros(3, 3);
            v.set(0, i, 1.0);
            v.set(i, 0, 1.0);
            v
        })
        .into();
    let response = solve_uks(
        &Ctx::new(),
        [&f; 2],
        [&c; 2],
        [1, 0],
        &Repulsion::Dense(vec![0.0; 81]),
        &operators,
        &Nonreciprocal,
    )
    .unwrap();
    assert!(response.tensor[0][1].abs() < 1e-13);
    assert!((response.tensor[1][0] + 2.0 * 0.7 / (2.0 * 3.0)).abs() < 1e-13);
    assert!((response.tensor[0][0] - 1.0).abs() < 1e-13);
    assert!((response.tensor[1][1] - 2.0 / 3.0).abs() < 1e-13);
}
