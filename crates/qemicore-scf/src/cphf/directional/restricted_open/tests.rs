use super::*;
use crate::driver::trace_product;

mod native;

fn diagonal(values: &[f64]) -> Matrix<f64> {
    let mut m = Matrix::square(values.len());
    for (i, &v) in values.iter().enumerate() {
        m.set(i, i, v);
    }
    m
}
fn symmetric_matrix(n: usize, scale: f64) -> Matrix<f64> {
    let mut m = Matrix::square(n);
    for i in 0..n {
        for j in 0..=i {
            let v = scale * ((i + 2 * j + 1) as f64).sin();
            m.set(i, j, v);
            m.set(j, i, v);
        }
    }
    m
}
fn near(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (&x, &y) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((x - y).abs() < tolerance, "{x} vs {y}, gate {tolerance}");
    }
}
fn density(c: &Matrix<f64>, occupied: usize) -> Matrix<f64> {
    let mut p = Matrix::square(c.rows());
    for i in 0..c.rows() {
        for j in 0..c.rows() {
            p.set(i, j, (0..occupied).map(|k| c.get(i, k) * c.get(j, k)).sum());
        }
    }
    p
}
fn eri(b: &Matrix<f64>) -> Vec<f64> {
    let n = b.rows();
    let mut values = vec![0.; n.pow(4)];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                for l in 0..n {
                    values[qemicore_ints::eri_index(n, i, j, k, l)] = b.get(i, j) * b.get(k, l);
                }
            }
        }
    }
    values
}
// Independent four-index spin contraction, not the production provider.
fn oracle_fock(h: [&Matrix<f64>; 2], v: &[f64], p: [&Matrix<f64>; 2]) -> [Matrix<f64>; 2] {
    let n = h[0].rows();
    std::array::from_fn(|spin| {
        let mut f = h[spin].clone();
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    for l in 0..n {
                        let value = f.get(i, j)
                            + (p[0].get(k, l) + p[1].get(k, l))
                                * v[qemicore_ints::eri_index(n, i, j, k, l)]
                            - p[spin].get(k, l) * v[qemicore_ints::eri_index(n, i, k, j, l)];
                        f.set(i, j, value);
                    }
                }
            }
        }
        f
    })
}

struct Fixture {
    s: Matrix<f64>,
    c: Matrix<f64>,
    f: [Matrix<f64>; 2],
    h: [Matrix<f64>; 2],
    b: Matrix<f64>,
    db: Matrix<f64>,
    ds: Matrix<f64>,
    dh: [Matrix<f64>; 2],
    explicit: [Matrix<f64>; 2],
    interaction: Repulsion,
}
impl Fixture {
    fn new() -> Self {
        let c = Matrix::identity(3);
        let mut f = [diagonal(&[-3., -1., 2.]), diagonal(&[-2., 0., 4.])];
        for (spin, value) in [(0, 0.35), (1, -0.35)] {
            f[spin].set(2, 0, value);
            f[spin].set(0, 2, value);
        }
        // Redundant within-spin couplings are permitted at ROHF stationarity.
        f[0].set(0, 1, 0.17);
        f[0].set(1, 0, 0.17);
        f[1].set(1, 2, -0.13);
        f[1].set(2, 1, -0.13);
        let b = symmetric_matrix(3, 0.12);
        let db = symmetric_matrix(3, -0.07);
        let v = eri(&b);
        let p = [density(&c, 2), density(&c, 1)];
        let zero = Matrix::square(3);
        let g = oracle_fock([&zero; 2], &v, p.each_ref());
        let h = std::array::from_fn(|spin| f[spin].axpy(-1., &g[spin]).unwrap());
        let dh = [symmetric_matrix(3, 0.23), symmetric_matrix(3, -0.31)];
        let mut dv = vec![0.; 81];
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    for l in 0..3 {
                        dv[qemicore_ints::eri_index(3, i, j, k, l)] =
                            db.get(i, j) * b.get(k, l) + b.get(i, j) * db.get(k, l);
                    }
                }
            }
        }
        let explicit = oracle_fock(dh.each_ref(), &dv, p.each_ref());
        Self {
            s: c.clone(),
            c,
            f,
            h,
            b,
            db,
            ds: symmetric_matrix(3, 0.09),
            dh,
            explicit,
            interaction: Repulsion::Dense(v),
        }
    }
    fn reference(&self) -> Reference<'_> {
        Reference {
            overlap: &self.s,
            fock: self.f.each_ref(),
            coefficients: &self.c,
            occupied: [2, 1],
            repulsion: &self.interaction,
        }
    }
    fn perturbation(&self) -> Perturbation<'_> {
        Perturbation {
            overlap: &self.ds,
            fock_explicit: self.explicit.each_ref(),
        }
    }
}

// Independent shared-frame stationary solve. Each update is a product of three
// elementary rotations, and its Newton Jacobian is a two-sided difference of
// independently contracted physical gradients. No production ROHF/CPHF Hessian,
// rotation helper, effective Fock or orbital energy is used.
fn rotate(c: &Matrix<f64>, angles: [f64; 3]) -> Matrix<f64> {
    let mut result = c.clone();
    for ((a, i), angle) in [(1, 0), (2, 0), (2, 1)].into_iter().zip(angles) {
        let (s, t) = angle.sin_cos();
        let mut r = Matrix::identity(3);
        r.set(a, a, t);
        r.set(i, i, t);
        r.set(a, i, s);
        r.set(i, a, -s);
        result = result.matmul(&r).unwrap();
    }
    result
}
fn gradient(c: &Matrix<f64>, h: [&Matrix<f64>; 2], v: &[f64]) -> [f64; 3] {
    let p = [density(c, 2), density(c, 1)];
    let f = oracle_fock(h, v, p.each_ref());
    let mo = f
        .each_ref()
        .map(|f| c.transpose().matmul(f).unwrap().matmul(c).unwrap());
    [
        2. * mo[1].get(1, 0),
        2. * (mo[0].get(2, 0) + mo[1].get(2, 0)),
        2. * mo[0].get(2, 1),
    ]
}
fn solve_three(mut a: [[f64; 3]; 3], mut rhs: [f64; 3]) -> [f64; 3] {
    for k in 0..3 {
        let pivot = (k..3)
            .max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))
            .unwrap();
        a.swap(k, pivot);
        rhs.swap(k, pivot);
        assert!(a[k][k].abs() > 1e-8);
        let d = a[k][k];
        for value in &mut a[k][k..] {
            *value /= d;
        }
        rhs[k] /= d;
        let normalized = a[k];
        for i in 0..3 {
            if i != k {
                let d = a[i][k];
                for (value, &pivot) in a[i][k..].iter_mut().zip(&normalized[k..]) {
                    *value -= d * pivot;
                }
                rhs[i] -= d * rhs[k];
            }
        }
    }
    rhs
}
fn reconverge(f: &Fixture, t: f64) -> (Matrix<f64>, [Matrix<f64>; 2], [Matrix<f64>; 2]) {
    let s = f.s.axpy(t, &f.ds).unwrap();
    let h: [Matrix<f64>; 2] = std::array::from_fn(|spin| f.h[spin].axpy(t, &f.dh[spin]).unwrap());
    let v = eri(&f.b.axpy(t, &f.db).unwrap());
    // Symmetric inverse square root near I, independently evaluated by its
    // convergent binomial series. A canonical eigenvector orthogonalizer would
    // jump by a finite rotation at the triply degenerate identity metric.
    // Here ||t*S'|| < 1e-4; eight terms are far below the derivative gate.
    let mut c = Matrix::identity(3);
    let mut power = Matrix::identity(3);
    let mut coefficient = 1.;
    for order in 1..=8 {
        power = soscf::scaled(&power.matmul(&f.ds).unwrap(), t);
        coefficient *= (-0.5 - f64::from(order - 1)) / f64::from(order);
        c = c.axpy(coefficient, &power).unwrap();
    }
    near(
        &c.transpose().matmul(&s).unwrap().matmul(&c).unwrap(),
        &Matrix::identity(3),
        2e-13,
    );
    for _ in 0..20 {
        let g = gradient(&c, h.each_ref(), &v);
        if g.iter().all(|g| g.abs() < 2e-13) {
            let p = [density(&c, 2), density(&c, 1)];
            let f = oracle_fock(h.each_ref(), &v, p.each_ref());
            return (c, p, f);
        }
        let mut jac = [[0.; 3]; 3];
        for j in 0..3 {
            let mut plus = [0.; 3];
            plus[j] = 2e-5;
            let minus = plus.map(|x| -x);
            let p = gradient(&rotate(&c, plus), h.each_ref(), &v);
            let m = gradient(&rotate(&c, minus), h.each_ref(), &v);
            for i in 0..3 {
                jac[i][j] = (p[i] - m[i]) / 4e-5;
            }
        }
        c = rotate(&c, solve_three(jac, g.map(|g| -g)));
    }
    panic!("independent stationary solve did not converge");
}

#[test]
fn moving_metric_core_and_integrals_match_independent_two_step_reconvergence() {
    let f = Fixture::new();
    let ctx = Ctx::new();
    let r = solve(&ctx, f.reference(), f.perturbation()).unwrap();
    // Predeclared density/Fock 2e-7 at two steps; stationarity/metric 2e-9.
    for t in [2e-4, 1e-4] {
        let (_, pp, fp) = reconverge(&f, t);
        let (_, pm, fm) = reconverge(&f, -t);
        for spin in 0..2 {
            near(
                &r.density[spin],
                &soscf::scaled(&pp[spin].axpy(-1., &pm[spin]).unwrap(), 0.5 / t),
                2e-7,
            );
            near(
                &r.fock[spin],
                &soscf::scaled(&fp[spin].axpy(-1., &fm[spin]).unwrap(), 0.5 / t),
                2e-7,
            );
        }
    }
    assert!(r.mo_fock[1].get(1, 0).abs() < 2e-9);
    assert!(r.mo_fock[0].get(2, 1).abs() < 2e-9);
    assert!((r.mo_fock[0].get(2, 0) + r.mo_fock[1].get(2, 0)).abs() < 2e-9);
    assert!(r.mo_fock[0].get(2, 0).abs() > 1e-3);
    let metric = r
        .coefficients
        .transpose()
        .matmul(&f.c)
        .unwrap()
        .axpy(1., &f.c.transpose().matmul(&r.coefficients).unwrap())
        .unwrap()
        .axpy(1., &f.ds)
        .unwrap();
    near(&metric, &Matrix::square(3), 2e-12);
    for (spin, occ) in [2, 1].into_iter().enumerate() {
        let p = density(&f.c, occ);
        let dp = &r.density[spin];
        assert!((trace_product(dp, &f.s) + trace_product(&p, &f.ds)).abs() < 2e-12);
        let idempotent = dp
            .matmul(&p)
            .unwrap()
            .axpy(1., &p.matmul(dp).unwrap())
            .unwrap()
            .axpy(1., &p.matmul(&f.ds).unwrap().matmul(&p).unwrap())
            .unwrap()
            .axpy(-1., dp)
            .unwrap();
        near(&idempotent, &Matrix::square(3), 2e-12);
    }
}

#[test]
fn closed_shell_empty_and_fully_occupied_spin_limits() {
    let ctx = Ctx::new();
    let c = Matrix::identity(3);
    let f = diagonal(&[-3., -1., 2.]);
    let v = Repulsion::Dense(vec![0.; 81]);
    let ds = symmetric_matrix(3, 0.1);
    let b = symmetric_matrix(3, 0.2);
    for occ in [[1, 1], [1, 0], [2, 0], [3, 1], [3, 3], [0, 0], [3, 0]] {
        let p = Perturbation {
            overlap: &ds,
            fock_explicit: [&b; 2],
        };
        let r = solve(
            &ctx,
            Reference {
                overlap: &c,
                fock: [&f; 2],
                coefficients: &c,
                occupied: occ,
                repulsion: &v,
            },
            p,
        )
        .unwrap();
        let u = unrestricted::solve(
            &ctx,
            unrestricted::Reference {
                overlap: &c,
                fock: [&f; 2],
                coefficients: [&c; 2],
                occupied: occ,
                repulsion: &v,
            },
            p,
        )
        .unwrap();
        for spin in 0..2 {
            near(&r.density[spin], &u.spin[spin].density, 2e-12);
        }
        if occ == [1, 1] {
            let rhf = super::super::solve(
                &ctx,
                super::super::Reference {
                    overlap: &c,
                    fock: &f,
                    coefficients: &c,
                    occupied: 1,
                    repulsion: &v,
                },
                super::super::Perturbation {
                    overlap: &ds,
                    fock_explicit: &b,
                },
            )
            .unwrap();
            near(
                &r.density[0].axpy(1., &r.density[1]).unwrap(),
                &rhf.density,
                2e-12,
            );
        }
    }
}

#[test]
fn internal_degenerate_block_rotations_preserve_shared_response() {
    let ctx = Ctx::new();
    let c = Matrix::identity(6);
    let f = [
        diagonal(&[-3., -3., -1., -1., 2., 2.]),
        diagonal(&[-2., -2., 0., 0., 4., 4.]),
    ];
    let v = Repulsion::Dense(vec![0.; 6usize.pow(4)]);
    let ds = symmetric_matrix(6, 0.1);
    let b = [symmetric_matrix(6, 0.2), symmetric_matrix(6, -0.3)];
    let reference = Reference {
        overlap: &c,
        fock: f.each_ref(),
        coefficients: &c,
        occupied: [4, 2],
        repulsion: &v,
    };
    let perturbation = Perturbation {
        overlap: &ds,
        fock_explicit: b.each_ref(),
    };
    let r = solve(&ctx, reference, perturbation).unwrap();
    let mut rotation = Matrix::identity(6);
    for (i, angle) in [(0, 0.37_f64), (2, -0.23), (4, 0.61)] {
        let (s, c) = angle.sin_cos();
        rotation.set(i, i, c);
        rotation.set(i + 1, i + 1, c);
        rotation.set(i + 1, i, s);
        rotation.set(i, i + 1, -s);
    }
    let rotated = solve(
        &ctx,
        Reference {
            coefficients: &rotation,
            ..reference
        },
        perturbation,
    )
    .unwrap();
    near(
        &rotated.coefficients,
        &r.coefficients.matmul(&rotation).unwrap(),
        2e-11,
    );
    for spin in 0..2 {
        near(&r.density[spin], &rotated.density[spin], 2e-11);
    }
}

#[test]
fn constant_nonorthogonal_ao_change_is_covariant() {
    let ctx = Ctx::new();
    let f = Fixture::new();
    let r = solve(&ctx, f.reference(), f.perturbation()).unwrap();
    let scales = [1.2, 0.8, 1.1];
    let a = diagonal(&scales);
    let inv = diagonal(&scales.map(|x| 1. / x));
    let transform = |m: &Matrix<f64>| a.matmul(m).unwrap().matmul(&a).unwrap();
    let s = transform(&f.s);
    let fs = f.f.each_ref().map(transform);
    let ds = transform(&f.ds);
    let bs = f.explicit.each_ref().map(transform);
    let v = Repulsion::Dense(eri(&transform(&f.b)));
    let transformed = solve(
        &ctx,
        Reference {
            overlap: &s,
            fock: fs.each_ref(),
            coefficients: &inv,
            occupied: [2, 1],
            repulsion: &v,
        },
        Perturbation {
            overlap: &ds,
            fock_explicit: bs.each_ref(),
        },
    )
    .unwrap();
    near(
        &transformed.coefficients,
        &inv.matmul(&r.coefficients).unwrap(),
        2e-11,
    );
    for spin in 0..2 {
        near(
            &transformed.density[spin],
            &inv.matmul(&r.density[spin]).unwrap().matmul(&inv).unwrap(),
            2e-11,
        );
        near(&transformed.fock[spin], &transform(&r.fock[spin]), 2e-11);
    }
}

fn bits(r: &Response<'_>) -> Vec<u64> {
    std::iter::once(&r.coefficients)
        .chain(&r.density)
        .chain(&r.fock)
        .chain(&r.mo_fock)
        .flat_map(Matrix::as_slice)
        .map(|v| v.to_bits())
        .chain([r.residual.to_bits(), r.iterations as u64])
        .collect()
}
#[test]
fn zero_linearity_and_thread_bits() {
    let ctx = Ctx::new();
    let f = Fixture::new();
    let r = solve(&ctx, f.reference(), f.perturbation()).unwrap();
    let expected = bits(&r);
    let fitted = Repulsion::Fitted(qemicore_ints::df::Fitted {
        nbf: 3,
        naux: 1,
        naux_offered: 1,
        b: f.b.as_slice().to_vec(),
    });
    let fit = solve(
        &ctx,
        Reference {
            repulsion: &fitted,
            ..f.reference()
        },
        f.perturbation(),
    )
    .unwrap();
    for spin in 0..2 {
        near(&fit.density[spin], &r.density[spin], 2e-11);
        near(&fit.fock[spin], &r.fock[spin], 2e-11);
    }
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        assert_eq!(
            expected,
            pool.install(|| bits(&solve(&ctx, f.reference(), f.perturbation()).unwrap()))
        );
    }
    let ds = soscf::scaled(&f.ds, -0.3);
    let b = f.explicit.each_ref().map(|b| soscf::scaled(b, -0.3));
    let scaled = solve(
        &ctx,
        f.reference(),
        Perturbation {
            overlap: &ds,
            fock_explicit: b.each_ref(),
        },
    )
    .unwrap();
    for spin in 0..2 {
        near(
            &scaled.density[spin],
            &soscf::scaled(&r.density[spin], -0.3),
            2e-12,
        );
    }
    let zero = Matrix::square(3);
    let r = solve(
        &ctx,
        f.reference(),
        Perturbation {
            overlap: &zero,
            fock_explicit: [&zero; 2],
        },
    )
    .unwrap();
    assert_eq!(r.iterations, 0);
    assert_eq!(r.residual.to_bits(), 0_f64.to_bits());
    near(&r.coefficients, &zero, 1e-15);
}

#[test]
fn invalid_references_and_exact_short_retained_admission() {
    let f = Fixture::new();
    let peak =
        output_bytes(3).unwrap() + open_shell::workspace_bytes(3, 1).unwrap() + 16 * 3 * 3 * 8;
    let ctx = Ctx::new().with_memory_limit(peak);
    let r = solve(&ctx, f.reference(), f.perturbation()).unwrap();
    assert_eq!(ctx.memory().used(), output_bytes(3).unwrap());
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(peak - 1);
    assert!(solve(&short, f.reference(), f.perturbation()).is_err());
    assert_eq!(short.memory().used(), 0);
    let ctx = Ctx::new();
    for case in 0..9 {
        let mut f = Fixture::new();
        match case {
            0 => f.c.set(0, 0, 2.),
            1 => f.f[1].set(0, 0, f64::NAN),
            2 => f.explicit[1].set(0, 1, 0.9),
            3 => f.ds.set(0, 0, f64::INFINITY),
            4 => {
                f.f[1].set(1, 0, 0.2);
                f.f[1].set(0, 1, 0.2);
            }
            5 => f.s = Matrix::identity(2),
            6 => f.c = Matrix::zeros(3, 2),
            7 => f.f[0].set(2, 2, -20.),
            _ => f.interaction = Repulsion::Dense(vec![0.; 3]),
        }
        assert!(
            solve(&ctx, f.reference(), f.perturbation()).is_err(),
            "case {case}"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(
        solve(
            &ctx,
            Reference {
                occupied: [1, 2],
                ..f.reference()
            },
            f.perturbation()
        )
        .is_err()
    );
    assert!(output_bytes(0).is_err());
    assert!(output_bytes(usize::MAX).is_err());
    ctx.cancel_token().cancel();
    assert!(solve(&ctx, f.reference(), f.perturbation()).is_err());
    assert_eq!(ctx.memory().used(), 0);
}
