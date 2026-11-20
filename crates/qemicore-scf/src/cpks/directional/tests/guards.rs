use super::*;
use crate::fock::{Contribution, Density, Evaluated, FockContribution, FockResponse};
use qemicore_common::QError;

struct BadKernel(u8);
mod bad_callback {
    use super::*;
    impl FockContribution for BadKernel {
        fn name(&self) -> &'static str {
            "test-bad-directional"
        }
        fn exact_exchange(&self) -> f64 {
            match self.0 {
                6 => f64::NAN,
                7 => 1.1,
                _ => 0.0,
            }
        }
        fn evaluate(&self, _: &Ctx, _: &Density<'_>) -> Result<Evaluated> {
            panic!("no SCF evaluation")
        }
    }
    impl FockResponse for BadKernel {
        fn response_workspace_bytes(&self) -> Result<u64> {
            if self.0 == 8 {
                return Err(QError::Unsupported {
                    what: "kernel scratch unavailable".into(),
                    hint: None,
                });
            }
            Ok(1 << 20)
        }
        fn response(
            &self,
            ctx: &Ctx,
            _: [&Matrix<f64>; 2],
            _: [&Matrix<f64>; 2],
        ) -> Result<Contribution> {
            let _memory = Reservation::new(ctx, 1 << 20)?;
            assert!(ctx.memory().used() > 1 << 20);
            let mut m = Matrix::square(4);
            match self.0 {
                0 => {
                    return Err(QError::Unsupported {
                        what: "kernel unavailable".into(),
                        hint: None,
                    });
                }
                1 => m = Matrix::square(3),
                2 => m.set(0, 0, f64::NAN),
                3 => m.set(0, 1, 0.1),
                4 => m.set(0, 0, 0.1),
                5 => ctx.cancel_token().cancel(),
                _ => panic!("bad metadata must be refused before callback"),
            }
            Ok(Contribution::Restricted(m))
        }
    }
}

#[test]
fn malformed_callbacks_and_live_cancellation_are_not_hidden_by_zero_drive() {
    let f = Fixture::new(Kernel::default());
    let zero = Matrix::square(4);
    for mode in 0..9 {
        let ctx = Ctx::new();
        let err = solve_uks(
            &ctx,
            f.reference(),
            Perturbation {
                overlap: &zero,
                fock_explicit: [&zero; 2],
            },
            &BadKernel(mode),
        )
        .unwrap_err();
        let code = match mode {
            0 | 8 => "UNSUPPORTED",
            5 => "CANCELLED",
            6 | 7 => "INVALID_INPUT",
            _ => "NUMERIC",
        };
        assert_eq!(err.code(), code, "mode {mode}: {err}");
        assert_eq!(ctx.memory().used(), 0);
    }
}

struct Mapped<'a> {
    inner: &'a Kernel,
    a: Matrix<f64>,
}
mod mapped_callback {
    use super::*;
    impl FockContribution for Mapped<'_> {
        fn name(&self) -> &'static str {
            "test-mapped-directional"
        }
        fn exact_exchange(&self) -> f64 {
            self.inner.exchange
        }
        fn evaluate(&self, _: &Ctx, _: &Density<'_>) -> Result<Evaluated> {
            panic!("no SCF evaluation")
        }
    }
    impl FockResponse for Mapped<'_> {
        fn response_workspace_bytes(&self) -> Result<u64> {
            Ok(2 << 20)
        }
        fn response(
            &self,
            ctx: &Ctx,
            reference: [&Matrix<f64>; 2],
            direction: [&Matrix<f64>; 2],
        ) -> Result<Contribution> {
            let _memory = Reservation::new(ctx, 1 << 20)?;
            let density = reference.map(|m| {
                self.a
                    .matmul(m)
                    .unwrap()
                    .matmul(&self.a.transpose())
                    .unwrap()
            });
            let tangent = direction.map(|m| {
                self.a
                    .matmul(m)
                    .unwrap()
                    .matmul(&self.a.transpose())
                    .unwrap()
            });
            let xc = self
                .inner
                .response(ctx, density.each_ref(), tangent.each_ref())?;
            let map = |m: &Matrix<f64>| self.a.transpose().matmul(m)?.matmul(&self.a);
            Ok(Contribution::Unrestricted {
                alpha: map(xc.alpha())?,
                beta: map(xc.beta())?,
            })
        }
    }
}

#[test]
fn nonidentity_ao_metric_covariance_includes_density_and_xc_transport() {
    let f = Fixture::new(Kernel::default());
    let ctx = Ctx::new();
    let base = solve_uks(&ctx, f.reference(), f.perturbation(), &f.kernel).unwrap();
    let scale = [0.8, 1.1, 0.9, 1.3];
    let a = diagonal(&scale);
    let inverse = diagonal(&scale.map(|s| 1.0 / s));
    let map = |m: &Matrix<f64>| a.transpose().matmul(m).unwrap().matmul(&a).unwrap();
    let s = a.transpose().matmul(&a).unwrap();
    let fock = f.f.each_ref().map(map);
    let ds = map(&f.ds);
    let df = f.df.each_ref().map(map);
    let mut eri = vec![0.0; 256];
    for i in 0..4 {
        for j in 0..4 {
            for k in 0..4 {
                for l in 0..4 {
                    let ix = eri_index(4, i, j, k, l);
                    eri[ix] =
                        f.eri.as_dense().unwrap()[ix] * scale[i] * scale[j] * scale[k] * scale[l];
                }
            }
        }
    }
    let eri = Repulsion::Dense(eri);
    let kernel = Mapped {
        inner: &f.kernel,
        a: a.clone(),
    };
    let r = solve_uks(
        &ctx,
        Reference {
            overlap: &s,
            coefficients: [&inverse; 2],
            fock: fock.each_ref(),
            repulsion: &eri,
            ..f.reference()
        },
        Perturbation {
            overlap: &ds,
            fock_explicit: df.each_ref(),
        },
        &kernel,
    )
    .unwrap();
    for spin in 0..2 {
        near(
            &a.matmul(&r.spin[spin].coefficients).unwrap(),
            &base.spin[spin].coefficients,
            2e-10,
        );
        near(
            &a.matmul(&r.spin[spin].density)
                .unwrap()
                .matmul(&a.transpose())
                .unwrap(),
            &base.spin[spin].density,
            2e-10,
        );
        near(&r.spin[spin].fock, &map(&base.spin[spin].fock), 2e-10);
        near(&r.spin[spin].mo_fock, &base.spin[spin].mo_fock, 2e-10);
    }
}
