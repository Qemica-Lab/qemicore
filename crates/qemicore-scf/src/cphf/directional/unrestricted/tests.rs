use super::*;
use crate::driver::{density_from_coefficients, diagonalize, trace_product};
use qemicore_tensor::linalg;

mod native;

fn near(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (a, b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!(
            (a - b).abs() < tolerance,
            "{a} != {b}, tolerance {tolerance}"
        );
    }
}

fn symmetric(n: usize, scale: f64) -> Matrix<f64> {
    let mut result = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            #[allow(clippy::cast_precision_loss, reason = "small test dimensions")]
            let value = scale * ((i + 2 * j + 1) as f64).sin();
            result.set(i, j, value);
            result.set(j, i, value);
        }
    }
    result
}

fn diagonal(values: &[f64]) -> Matrix<f64> {
    let mut result = Matrix::zeros(values.len(), values.len());
    for (i, &value) in values.iter().enumerate() {
        result.set(i, i, value);
    }
    result
}

fn integrals(b: &Matrix<f64>) -> Repulsion {
    let n = b.rows();
    let mut result = vec![0.; n.pow(4)];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    result[qemicore_ints::eri_index(n, i, j, k, l)] = b.get(i, j) * b.get(k, l);
                }
            }
        }
    }
    Repulsion::Dense(result)
}

struct Fixture {
    c: Matrix<f64>,
    f: [Matrix<f64>; 2],
    eri: Repulsion,
    ds: Matrix<f64>,
    df: [Matrix<f64>; 2],
}

impl Fixture {
    fn new() -> Self {
        Self {
            c: Matrix::identity(4),
            f: [
                diagonal(&[-1., -1., 0.7, 0.7]),
                diagonal(&[-1.2, 0.4, 0.4, 0.4]),
            ],
            eri: integrals(&symmetric(4, 0.13)),
            ds: symmetric(4, 0.18),
            df: [symmetric(4, -0.27), symmetric(4, 0.31)],
        }
    }
    fn reference(&self) -> Reference<'_> {
        Reference {
            overlap: &self.c,
            fock: self.f.each_ref(),
            coefficients: [&self.c; 2],
            occupied: [2, 1],
            repulsion: &self.eri,
        }
    }
    fn perturbation(&self) -> Perturbation<'_> {
        Perturbation {
            overlap: &self.ds,
            fock_explicit: self.df.each_ref(),
        }
    }
}

// Independent four-index contraction, not the production spin-response builder.
fn oracle_fock(h: [&Matrix<f64>; 2], eri: &[f64], p: [&Matrix<f64>; 2]) -> [Matrix<f64>; 2] {
    let n = h[0].rows();
    std::array::from_fn(|spin| {
        let mut f = h[spin].clone();
        for i in 0..n {
            for j in 0..n {
                let mut value = h[spin].get(i, j);
                for k in 0..n {
                    for l in 0..n {
                        value += (p[0].get(k, l) + p[1].get(k, l))
                            * eri[qemicore_ints::eri_index(n, i, j, k, l)]
                            - p[spin].get(k, l) * eri[qemicore_ints::eri_index(n, i, k, j, l)];
                    }
                }
                f.set(i, j, value);
            }
        }
        f
    })
}

fn reconverge(
    ctx: &Ctx,
    s: &Matrix<f64>,
    h: [&Matrix<f64>; 2],
    eri: &[f64],
    occupied: [usize; 2],
) -> ([Matrix<f64>; 2], [Matrix<f64>; 2]) {
    let n = s.rows();
    let x = linalg::sqrt_inv_sym(ctx, s, 1e-12).unwrap();
    let mut p = [Matrix::zeros(n, n), Matrix::zeros(n, n)];
    for _ in 0..200 {
        let f = oracle_fock(h, eri, p.each_ref());
        let next: [Matrix<f64>; 2] = std::array::from_fn(|spin| {
            let (_, c) = diagonalize(ctx, &f[spin], &x).unwrap();
            density_from_coefficients(&c, occupied[spin], n, 1.)
        });
        let change = next
            .iter()
            .zip(&p)
            .flat_map(|(a, b)| a.as_slice().iter().zip(b.as_slice()))
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        p = next;
        if change < 2e-14 {
            return (p, f);
        }
    }
    panic!("independent UHF fixed point did not converge");
}

fn check_metric_identities(fixture: &Fixture, response: &Response<'_>) {
    for (spin, r) in response.spin.iter().enumerate() {
        let occupied = fixture.reference().occupied[spin];
        let p = density_from_coefficients(&fixture.c, occupied, 4, 1.);
        let normalization = r
            .coefficients
            .transpose()
            .axpy(1., &r.coefficients)
            .unwrap()
            .axpy(1., &fixture.ds)
            .unwrap();
        near(&normalization, &Matrix::zeros(4, 4), 2e-14);
        assert!(
            (trace_product(&r.density, &fixture.c) + trace_product(&p, &fixture.ds)).abs() < 2e-13
        );
        let idempotency = r
            .density
            .matmul(&p)
            .unwrap()
            .axpy(1., &p.matmul(&r.density).unwrap())
            .unwrap()
            .axpy(1., &p.matmul(&fixture.ds).unwrap().matmul(&p).unwrap())
            .unwrap()
            .axpy(-1., &r.density)
            .unwrap();
        near(&idempotency, &Matrix::zeros(4, 4), 2e-13);
        for a in occupied..4 {
            for i in 0..occupied {
                assert!(r.mo_fock.get(a, i).abs() < 2e-10);
            }
        }
    }
}

#[test]
fn moving_metric_and_spin_specific_integrals_match_independent_reconvergence() {
    // Preset gate: two central steps, 2e-7 absolute for densities/Focks/properties.
    let ctx = Ctx::new();
    let mut fixture = Fixture::new();
    let p = [
        density_from_coefficients(&fixture.c, 2, 4, 1.),
        density_from_coefficients(&fixture.c, 1, 4, 1.),
    ];
    let zero = Matrix::zeros(4, 4);
    let g = oracle_fock([&zero; 2], fixture.eri.as_dense().unwrap(), p.each_ref());
    let h: [Matrix<f64>; 2] = std::array::from_fn(|s| fixture.f[s].axpy(-1., &g[s]).unwrap());
    let dh = fixture.df.clone();
    fixture.df = std::array::from_fn(|s| dh[s].axpy(0.3, &g[s]).unwrap());
    let response = solve(&ctx, fixture.reference(), fixture.perturbation()).unwrap();
    check_metric_identities(&fixture, &response);
    for step in [1e-4, 5e-5] {
        let side = |t: f64| {
            let eri: Vec<_> = fixture
                .eri
                .as_dense()
                .unwrap()
                .iter()
                .map(|x| (1. + 0.3 * t) * x)
                .collect();
            let shifted: [Matrix<f64>; 2] = std::array::from_fn(|s| h[s].axpy(t, &dh[s]).unwrap());
            reconverge(
                &ctx,
                &fixture.c.axpy(t, &fixture.ds).unwrap(),
                shifted.each_ref(),
                &eri,
                [2, 1],
            )
        };
        let (plus, fp) = side(step);
        let (minus, fm) = side(-step);
        for spin in 0..2 {
            let fd = soscf::scaled(&plus[spin].axpy(-1., &minus[spin]).unwrap(), 0.5 / step);
            near(&response.spin[spin].density, &fd, 2e-7);
            near(
                &response.spin[spin].fock,
                &soscf::scaled(&fp[spin].axpy(-1., &fm[spin]).unwrap(), 0.5 / step),
                2e-7,
            );
            let v = symmetric(4, 0.4);
            let dv = symmetric(4, -0.1);
            let expected =
                trace_product(&response.spin[spin].density, &v) + trace_product(&p[spin], &dv);
            let finite = (trace_product(&plus[spin], &v.axpy(step, &dv).unwrap())
                - trace_product(&minus[spin], &v.axpy(-step, &dv).unwrap()))
                / (2. * step);
            assert!((expected - finite).abs() < 2e-7);
        }
    }
}

fn bits(r: &Response<'_>) -> Vec<u64> {
    r.spin
        .iter()
        .flat_map(|s| [&s.coefficients, &s.density, &s.fock, &s.mo_fock])
        .flat_map(Matrix::as_slice)
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn spin_interchange_and_addition_preserve_the_coupled_linear_map() {
    let ctx = Ctx::new();
    let fixture = Fixture::new();
    let zero = Matrix::zeros(4, 4);
    let base = solve(&ctx, fixture.reference(), fixture.perturbation()).unwrap();
    let first = solve(
        &ctx,
        fixture.reference(),
        Perturbation {
            overlap: &fixture.ds,
            fock_explicit: [&fixture.df[0], &zero],
        },
    )
    .unwrap();
    let second = solve(
        &ctx,
        fixture.reference(),
        Perturbation {
            overlap: &zero,
            fock_explicit: [&zero, &fixture.df[1]],
        },
    )
    .unwrap();
    // A beta-only drive must induce a nonzero alpha response through Coulomb.
    assert!(
        second.spin[0]
            .density
            .as_slice()
            .iter()
            .any(|x| x.abs() > 1e-6)
    );
    let swapped = solve(
        &ctx,
        Reference {
            fock: [&fixture.f[1], &fixture.f[0]],
            occupied: [1, 2],
            ..fixture.reference()
        },
        Perturbation {
            fock_explicit: [&fixture.df[1], &fixture.df[0]],
            ..fixture.perturbation()
        },
    )
    .unwrap();
    for spin in 0..2 {
        near(
            &first.spin[spin]
                .density
                .axpy(1., &second.spin[spin].density)
                .unwrap(),
            &base.spin[spin].density,
            2e-10,
        );
        near(
            &swapped.spin[1 - spin].density,
            &base.spin[spin].density,
            2e-10,
        );
        near(&swapped.spin[1 - spin].fock, &base.spin[spin].fock, 2e-10);
    }
}

#[test]
fn one_electron_exchange_cancels_self_interaction_in_moving_metric_response() {
    let ctx = Ctx::new();
    let mut fixture = Fixture::new();
    // Nondegenerate occupied orbital. Only one alpha electron, no beta charge.
    let h = diagonal(&[-1.2, 0.4, 0.7, 0.9]);
    let p = density_from_coefficients(&fixture.c, 1, 4, 1.);
    let zero = Matrix::zeros(4, 4);
    fixture.f = oracle_fock([&h; 2], fixture.eri.as_dense().unwrap(), [&p, &zero]);
    let occupied = [1, 0];
    let interacting = solve(
        &ctx,
        Reference {
            occupied,
            ..fixture.reference()
        },
        fixture.perturbation(),
    )
    .unwrap();
    let absent = Repulsion::Dense(vec![0.; 256]);
    let independent = solve(
        &ctx,
        Reference {
            occupied,
            fock: [&h; 2],
            repulsion: &absent,
            ..fixture.reference()
        },
        fixture.perturbation(),
    )
    .unwrap();
    near(
        &interacting.spin[0].density,
        &independent.spin[0].density,
        2e-10,
    );
    near(
        &interacting.spin[0].coefficients,
        &independent.spin[0].coefficients,
        2e-10,
    );
    near(&interacting.spin[1].density, &zero, 1e-15);
}

#[test]
fn independent_spin_gauges_linearity_and_thread_bits() {
    let ctx = Ctx::new();
    let fixture = Fixture::new();
    let base = solve(&ctx, fixture.reference(), fixture.perturbation()).unwrap();
    let mut rotations = [Matrix::identity(4), Matrix::identity(4)];
    for (spin, first, angle) in [(0, 0, 0.4_f64), (0, 2, -0.3), (1, 1, 0.6)] {
        let (s, c) = angle.sin_cos();
        rotations[spin].set(first, first, c);
        rotations[spin].set(first + 1, first + 1, c);
        rotations[spin].set(first + 1, first, s);
        rotations[spin].set(first, first + 1, -s);
    }
    let rotated = solve(
        &ctx,
        Reference {
            coefficients: rotations.each_ref(),
            ..fixture.reference()
        },
        fixture.perturbation(),
    )
    .unwrap();
    for (spin, rotation) in rotations.iter().enumerate() {
        near(&rotated.spin[spin].density, &base.spin[spin].density, 2e-10);
        near(
            &rotated.spin[spin].coefficients,
            &base.spin[spin].coefficients.matmul(rotation).unwrap(),
            2e-10,
        );
        near(
            &rotated.spin[spin].mo_fock,
            &rotation
                .transpose()
                .matmul(&base.spin[spin].mo_fock)
                .unwrap()
                .matmul(rotation)
                .unwrap(),
            2e-10,
        );
    }
    let ds = soscf::scaled(&fixture.ds, -1.7);
    let df = fixture.df.each_ref().map(|m| soscf::scaled(m, -1.7));
    let scaled = solve(
        &ctx,
        fixture.reference(),
        Perturbation {
            overlap: &ds,
            fock_explicit: df.each_ref(),
        },
    )
    .unwrap();
    for spin in 0..2 {
        near(
            &scaled.spin[spin].density,
            &soscf::scaled(&base.spin[spin].density, -1.7),
            2e-10,
        );
    }
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let current =
            pool.install(|| solve(&ctx, fixture.reference(), fixture.perturbation()).unwrap());
        assert_eq!(bits(&current), bits(&base));
        assert_eq!(current.iterations, base.iterations);
        assert_eq!(current.residual.to_bits(), base.residual.to_bits());
    }
}

#[test]
fn nonidentity_ao_metric_transports_both_spin_responses_covariantly() {
    let ctx = Ctx::new();
    let fixture = Fixture::new();
    let base = solve(&ctx, fixture.reference(), fixture.perturbation()).unwrap();
    let c = diagonal(&[1., 0.8, 1.2, 0.9]);
    let inverse = diagonal(&[1., 1. / 0.8, 1. / 1.2, 1. / 0.9]);
    let transform = |m: &Matrix<f64>| inverse.matmul(m).unwrap().matmul(&inverse).unwrap();
    let overlap = transform(&fixture.c);
    let f = fixture.f.each_ref().map(transform);
    let df = fixture.df.each_ref().map(transform);
    let ds = transform(&fixture.ds);
    let eri = integrals(&transform(&symmetric(4, 0.13)));
    let response = solve(
        &ctx,
        Reference {
            overlap: &overlap,
            fock: f.each_ref(),
            coefficients: [&c; 2],
            repulsion: &eri,
            ..fixture.reference()
        },
        Perturbation {
            overlap: &ds,
            fock_explicit: df.each_ref(),
        },
    )
    .unwrap();
    for spin in 0..2 {
        near(
            &response.spin[spin].density,
            &c.matmul(&base.spin[spin].density)
                .unwrap()
                .matmul(&c)
                .unwrap(),
            2e-10,
        );
        near(
            &response.spin[spin].coefficients,
            &c.matmul(&base.spin[spin].coefficients).unwrap(),
            2e-10,
        );
        near(
            &response.spin[spin].fock,
            &transform(&base.spin[spin].fock),
            2e-10,
        );
        near(
            &response.spin[spin].mo_fock,
            &base.spin[spin].mo_fock,
            2e-10,
        );
    }
}

#[test]
fn closed_shell_limit_matches_restricted_response_and_fitted_matches_dense() {
    let ctx = Ctx::new();
    let fixture = Fixture::new();
    let reference = Reference {
        fock: [&fixture.f[0]; 2],
        occupied: [2, 2],
        ..fixture.reference()
    };
    let perturbation = Perturbation {
        fock_explicit: [&fixture.df[0]; 2],
        ..fixture.perturbation()
    };
    let uhf = solve(&ctx, reference, perturbation).unwrap();
    let rhf = super::super::solve(
        &ctx,
        super::super::Reference {
            overlap: &fixture.c,
            fock: &fixture.f[0],
            coefficients: &fixture.c,
            occupied: 2,
            repulsion: &fixture.eri,
        },
        super::super::Perturbation {
            overlap: &fixture.ds,
            fock_explicit: &fixture.df[0],
        },
    )
    .unwrap();
    near(
        &uhf.spin[0].density.axpy(1., &uhf.spin[1].density).unwrap(),
        &rhf.density,
        2e-10,
    );
    for spin in &uhf.spin {
        near(&spin.fock, &rhf.fock, 2e-10);
        near(&spin.coefficients, &rhf.coefficients, 2e-10);
    }
    let fitted = Repulsion::Fitted(qemicore_ints::df::Fitted {
        nbf: 4,
        naux: 1,
        naux_offered: 1,
        b: symmetric(4, 0.13).as_slice().to_vec(),
    });
    let dense = solve(&ctx, fixture.reference(), fixture.perturbation()).unwrap();
    let fit = solve(
        &ctx,
        Reference {
            repulsion: &fitted,
            ..fixture.reference()
        },
        fixture.perturbation(),
    )
    .unwrap();
    for spin in 0..2 {
        near(&fit.spin[spin].density, &dense.spin[spin].density, 2e-10);
        near(&fit.spin[spin].fock, &dense.spin[spin].fock, 2e-10);
    }
}

#[test]
fn empty_full_spin_and_zero_direction_limits() {
    let ctx = Ctx::new();
    let fixture = Fixture::new();
    let zero = Matrix::zeros(4, 4);
    for occupied in [[0, 0], [4, 0], [0, 4], [4, 4], [2, 1], [1, 0]] {
        let reference = Reference {
            occupied,
            ..fixture.reference()
        };
        let stationary = solve(
            &ctx,
            reference,
            Perturbation {
                overlap: &zero,
                fock_explicit: [&zero; 2],
            },
        )
        .unwrap();
        assert_eq!(stationary.iterations, 0);
        for spin in &stationary.spin {
            near(&spin.density, &zero, 1e-15);
        }
        if occupied.iter().all(|&n| n == 0 || n == 4) {
            let moving = solve(&ctx, reference, fixture.perturbation()).unwrap();
            assert_eq!(moving.iterations, 0);
            for (spin, n) in occupied.into_iter().enumerate() {
                near(
                    &moving.spin[spin].density,
                    &soscf::scaled(&fixture.ds, if n == 0 { 0. } else { -1. }),
                    2e-14,
                );
            }
        }
    }
}

#[test]
fn admission_retained_output_and_cancellation_release_all_reservations() {
    let fixture = Fixture::new();
    let retained = output_bytes(4).unwrap();
    // Constructor admission is additional to the retained response workspace.
    // Dense provider output checks are smaller than this 16-matrix allowance.
    let peak = retained + open_shell::workspace_bytes(4, 1).unwrap() + 16 * 4 * 4 * 8;
    for limit in [0, retained, peak - 1] {
        let ctx = Ctx::new().with_memory_limit(limit);
        assert_eq!(
            solve(&ctx, fixture.reference(), fixture.perturbation())
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new().with_memory_limit(peak);
    let live = solve(&ctx, fixture.reference(), fixture.perturbation()).unwrap();
    assert_eq!(ctx.memory().used(), retained);
    assert_eq!(
        solve(&ctx, fixture.reference(), fixture.perturbation())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), retained);
    drop(live);
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        solve(&ctx, fixture.reference(), fixture.perturbation())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
    assert!(output_bytes(0).is_err());
    assert!(output_bytes(usize::MAX).is_err());
}

#[test]
fn malformed_spin_matrices_and_metric_derivatives_are_refused() {
    let ctx = Ctx::new();
    let fixture = Fixture::new();
    let mut asymmetric = Matrix::zeros(4, 4);
    asymmetric.set(1, 0, 0.1);
    let mut nonfinite = Matrix::identity(4);
    nonfinite.set(1, 1, f64::NAN);
    for bad in [Matrix::zeros(3, 3), asymmetric, nonfinite] {
        for spin in 0..2 {
            let mut df = fixture.df.each_ref();
            df[spin] = &bad;
            assert_eq!(
                solve(
                    &ctx,
                    fixture.reference(),
                    Perturbation {
                        fock_explicit: df,
                        ..fixture.perturbation()
                    }
                )
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
            let mut f = fixture.f.each_ref();
            f[spin] = &bad;
            assert!(
                solve(
                    &ctx,
                    Reference {
                        fock: f,
                        ..fixture.reference()
                    },
                    fixture.perturbation()
                )
                .is_err()
            );
        }
        assert!(
            solve(
                &ctx,
                Reference {
                    overlap: &bad,
                    ..fixture.reference()
                },
                fixture.perturbation()
            )
            .is_err()
        );
        assert!(
            solve(
                &ctx,
                fixture.reference(),
                Perturbation {
                    overlap: &bad,
                    ..fixture.perturbation()
                }
            )
            .is_err()
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_spin_references_integrals_and_negative_curvature_are_refused() {
    let ctx = Ctx::new();
    let fixture = Fixture::new();
    for bad in [Matrix::zeros(4, 3), soscf::scaled(&fixture.c, 2.)] {
        assert!(
            solve(
                &ctx,
                Reference {
                    coefficients: [&fixture.c, &bad],
                    ..fixture.reference()
                },
                fixture.perturbation()
            )
            .is_err()
        );
    }
    for occupied in [[5, 1], [2, 5]] {
        assert!(
            solve(
                &ctx,
                Reference {
                    occupied,
                    ..fixture.reference()
                },
                fixture.perturbation()
            )
            .is_err()
        );
    }
    let nonstationary = fixture.f[1].axpy(1., &fixture.df[1]).unwrap();
    assert!(
        solve(
            &ctx,
            Reference {
                fock: [&fixture.f[0], &nonstationary],
                ..fixture.reference()
            },
            fixture.perturbation()
        )
        .unwrap_err()
        .to_string()
        .contains("stationary")
    );
    let inverted = fixture.f.each_ref().map(|f| soscf::scaled(f, -1.));
    assert!(
        solve(
            &ctx,
            Reference {
                fock: inverted.each_ref(),
                ..fixture.reference()
            },
            fixture.perturbation()
        )
        .unwrap_err()
        .to_string()
        .contains("curvature")
    );
    for bad in [
        Repulsion::Dense(vec![]),
        Repulsion::Dense(vec![f64::NAN; 256]),
    ] {
        assert!(
            solve(
                &ctx,
                Reference {
                    repulsion: &bad,
                    ..fixture.reference()
                },
                fixture.perturbation()
            )
            .is_err()
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}
