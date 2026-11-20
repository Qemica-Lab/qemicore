use super::*;
use sampled::directional::{Direction, Response};

#[test]
fn native_cell_and_point_tangents_feed_xc_and_match_displaced_quadrature() {
    use qemicore_pbc::plane_wave::PlaneWaveDirection;
    use qemicore_tensor::basis;
    let ctx = Ctx::new();
    let (cell, points, weights) = plane_grid();
    let waves = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(0.8)).unwrap();
    let rate = 0.2;
    let cell_rate = cell
        .vectors_bohr()
        .map(|v| v.map(|x| Length::bohr(rate * x)));
    let d = PlaneWaveDirection::new(&ctx, &waves, cell_rate).unwrap();
    let velocity: Vec<_> = points
        .iter()
        .map(|p| p.map(|x| Length::bohr(rate * x.as_bohr())))
        .collect();
    let table = basis::evaluate_direction(&ctx, &d, &points, &velocity, true).unwrap();
    let dw: Vec<_> = weights.iter().map(|w| 3. * rate * w).collect();
    let n = waves.dimension();
    let zero = waves.modes().iter().position(|m| *m == [0, 0, 0]).unwrap();
    let x = waves.modes().iter().position(|m| *m == [1, 0, 0]).unwrap();
    let mut a = Matrix::zeros(n, n);
    let b = Matrix::zeros(n, n);
    a.set(zero, zero, C::real(0.7));
    a.set(x, x, C::real(0.3));
    a.set(zero, x, C::new(0., -(0.21_f64).sqrt()));
    a.set(x, zero, a.get(zero, x).conj());
    for gga in [false, true] {
        let xc = ComplexIntegrator::new(
            &ctx,
            Box::new(Polynomial(gga)),
            &waves,
            &points,
            &weights,
            0,
        )
        .unwrap();
        let actual = xc
            .directional_response(
                &ctx,
                [&a, &b],
                Direction {
                    values: &table.values,
                    gradients: table.gradients.as_deref(),
                    weights: &dw,
                },
            )
            .unwrap();
        // Independent Fourier integral: rho^2 scales as L^-3, sigma as L^-5.
        let expected = -3. * rate * 1.42 / 125.
            - if gga {
                5. * rate * 0.168 * (TAU / 5.).powi(2) / 125.
            } else {
                0.
            };
        assert!((actual.energy_derivative - expected).abs() < 3e-14);
        for h in [1e-4, 5e-5] {
            let displaced = |t: f64| {
                let scale = 1. + rate * t;
                let cell = Lattice::new(
                    cell.vectors_bohr()
                        .map(|v| v.map(|x| Length::bohr(x * scale))),
                )
                .unwrap();
                let shifted = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(0.8)).unwrap();
                assert_eq!(shifted.modes(), waves.modes());
                let points: Vec<_> = points
                    .iter()
                    .map(|p| p.map(|x| Length::bohr(x.as_bohr() * scale)))
                    .collect();
                let weights: Vec<_> = weights.iter().map(|w| w * scale.powi(3)).collect();
                ComplexIntegrator::new(
                    &ctx,
                    Box::new(Polynomial(gga)),
                    &shifted,
                    &points,
                    &weights,
                    0,
                )
                .unwrap()
                .evaluate(&ctx, &a, &b)
                .unwrap()
            };
            let plus = displaced(h);
            let minus = displaced(-h);
            assert!(
                ((plus.energy - minus.energy) / (2. * h) - actual.energy_derivative).abs() < 2e-10
            );
            for ((p, m), a) in entries(&plus.potential)
                .into_iter()
                .zip(entries(&minus.potential))
                .zip(entries(&actual.potential))
            {
                assert!(((p - m).scale(0.5 / h) - a).abs() < 2e-10);
            }
        }
    }
}

pub(super) struct MovingWaves {
    pub(super) t: f64,
    pub(super) rates: [C; 2],
    pub(super) phases: [C; 2],
}
impl Basis for MovingWaves {
    type Value = C;
    fn dimension(&self) -> usize {
        2
    }
    fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        ctx.check_cancelled()?;
        content_hash(
            &(
                self.t,
                self.rates.map(|z| [z.re, z.im]),
                self.phases.map(|z| [z.re, z.im]),
            ),
            "moving-waves/1",
        )
    }
    fn evaluate_point(
        &self,
        ctx: &Ctx,
        p: [Length; 3],
        v: &mut [C],
        g: Option<&mut [C]>,
    ) -> Result<()> {
        ctx.check_cancelled()?;
        let (s, c) = p[0].as_bohr().sin_cos();
        v[0] = (C::ONE + self.rates[0].scale(self.t)) * self.phases[0];
        v[1] = (C::ONE + self.rates[1].scale(self.t)) * self.phases[1] * C::new(c, s);
        if let Some(g) = g {
            g.fill(C::ZERO);
            g[3] = C::I * v[1];
        }
        Ok(())
    }
}
pub(super) fn tangents(points: &[[Length; 3]], rates: [C; 2], phases: [C; 2]) -> (Vec<C>, Vec<C>) {
    let mut v = Vec::new();
    let mut g = Vec::new();
    for p in points {
        let (s, c) = p[0].as_bohr().sin_cos();
        let dv = rates[1] * phases[1] * C::new(c, s);
        v.extend([rates[0] * phases[0], dv]);
        g.extend([C::ZERO, C::ZERO, C::ZERO, C::I * dv, C::ZERO, C::ZERO]);
    }
    (v, g)
}
fn entries(p: &qemicore_dft::xc::XcPotential<C>) -> Vec<C> {
    p.alpha()
        .as_slice()
        .iter()
        .chain(p.beta().as_slice())
        .copied()
        .collect()
}
fn response_bits(r: &Response<C>) -> Vec<u64> {
    [r.energy_derivative]
        .into_iter()
        .chain(entries(&r.potential).into_iter().flat_map(|z| [z.re, z.im]))
        .map(f64::to_bits)
        .collect()
}
fn shifted(p: &Matrix<C>, d: &Matrix<C>, t: f64) -> Matrix<C> {
    Matrix::from_col_major(
        2,
        2,
        p.as_slice()
            .iter()
            .zip(d.as_slice())
            .map(|(&p, &d)| p + d.scale(t))
            .collect(),
    )
    .unwrap()
}

#[test]
fn real_limit_keeps_explicit_energy_and_potential_derivatives() {
    let ctx = Ctx::new();
    let (x, w) = qemicore_tensor::quadrature::gauss_legendre(7);
    let points: Vec<_> = x
        .iter()
        .map(|&x| [Length::bohr(x), Length::bohr(0.), Length::bohr(0.)])
        .collect();
    let values: Vec<_> = x
        .iter()
        .flat_map(|&x| [0.2 + 0.1 * x, -0.3 * x + 0.2 * x * x])
        .collect();
    let gradients: Vec<_> = x
        .iter()
        .flat_map(|&x| [0.1, 0., 0., -0.3 + 0.4 * x, 0., 0.])
        .collect();
    let dw: Vec<_> = w.iter().map(|w| 0.3 * w).collect();
    let cv: Vec<_> = values.iter().copied().map(C::real).collect();
    let cg: Vec<_> = gradients.iter().copied().map(C::real).collect();
    let a = Matrix::from_col_major(2, 2, vec![0.8, 0.1, 0.1, 0.4]).unwrap();
    let b = Matrix::from_col_major(2, 2, vec![0.3, -0.04, -0.04, 0.2]).unwrap();
    let lift = |p: &Matrix<f64>| {
        Matrix::from_col_major(2, 2, p.as_slice().iter().copied().map(C::real).collect()).unwrap()
    };
    for gga in [false, true] {
        let real =
            Integrator::<f64>::new(&ctx, Box::new(Polynomial(gga)), &RealLine, &points, &w, 0)
                .unwrap();
        let complex =
            ComplexIntegrator::new(&ctx, Box::new(Polynomial(gga)), &Lift, &points, &w, 0).unwrap();
        let r = real
            .directional_response(
                &ctx,
                [&a, &b],
                Direction {
                    values: &values,
                    gradients: Some(&gradients),
                    weights: &dw,
                },
            )
            .unwrap();
        let c = complex
            .directional_response(
                &ctx,
                [&lift(&a), &lift(&b)],
                Direction {
                    values: &cv,
                    gradients: Some(&cg),
                    weights: &dw,
                },
            )
            .unwrap();
        assert!((r.energy_derivative - c.energy_derivative).abs() < 2e-13);
        for (a, b) in [
            (r.potential.alpha(), c.potential.alpha()),
            (r.potential.beta(), c.potential.beta()),
        ] {
            for (&r, &c) in a.as_slice().iter().zip(b.as_slice()) {
                assert!((C::real(r) - c).abs() < 2e-13);
            }
        }
    }
}
fn induced(p: &Matrix<C>, rates: [C; 2]) -> Matrix<C> {
    let mut out = Matrix::zeros(2, 2);
    for j in 0..2 {
        for i in 0..=j {
            let v = p.get(i, j) * (rates[i] + rates[j].conj());
            out.set(i, j, v);
            out.set(j, i, v.conj());
        }
    }
    out
}
fn build(
    ctx: &Ctx,
    gga: bool,
    t: f64,
    rates: [C; 2],
    phases: [C; 2],
    points: &[[Length; 3]],
    weights: &[f64],
) -> ComplexIntegrator {
    ComplexIntegrator::new(
        ctx,
        Box::new(Polynomial(gga)),
        &MovingWaves { t, rates, phases },
        points,
        weights,
        0,
    )
    .unwrap()
}

#[test]
fn fourier_product_rule_and_complex_displacements_match_independent_energy() {
    let ctx = Ctx::new();
    let (points, weights) = grid(33);
    let [a, b] = densities();
    let rates = [C::new(0.2, 0.3), C::new(-0.15, 0.4)];
    let phases = [C::ONE; 2];
    let (values, gradients) = tangents(&points, rates, phases);
    let dw = vec![0.; points.len()];
    let direction = Direction {
        values: &values,
        gradients: Some(&gradients),
        weights: &dw,
    };
    let (da, db) = (induced(&a, rates), induced(&b, rates));
    for gga in [false, true] {
        let xc = build(&ctx, gga, 0., rates, phases, &points, &weights);
        let r = xc.directional_response(&ctx, [&a, &b], direction).unwrap();
        let expected = oracle(&shifted(&a, &da, 1.), &shifted(&b, &db, 1.), gga)
            - oracle(&a, &b, gga)
            - oracle(&da, &db, gga);
        assert!((r.energy_derivative - expected).abs() < 3e-12);
        hermitian(r.potential.alpha());
        hermitian(r.potential.beta());
        for step in [1e-4, 5e-5] {
            let eval = |t| {
                build(&ctx, gga, t, rates, phases, &points, &weights)
                    .evaluate(&ctx, &a, &b)
                    .unwrap()
            };
            let plus = eval(step);
            let minus = eval(-step);
            assert!(
                ((plus.energy - minus.energy) / (2. * step) - r.energy_derivative).abs() < 3e-7
            );
            for ((p, m), want) in entries(&plus.potential)
                .into_iter()
                .zip(entries(&minus.potential))
                .zip(entries(&r.potential))
            {
                assert!(((p - m).scale(0.5 / step) - want).abs() < 3e-7);
            }
        }
        let closed = xc.directional_response_closed(&ctx, &a, direction).unwrap();
        let open = xc.directional_response(&ctx, [&a, &a], direction).unwrap();
        assert_eq!(response_bits(&closed), response_bits(&open));
    }
}

#[test]
fn basis_phase_covariance_global_phase_zero_and_worker_identity() {
    let ctx = Ctx::new();
    let (points, weights) = grid(513);
    let [a, b] = densities();
    let rates = [C::new(0.2, 0.3), C::new(-0.15, 0.4)];
    let dw = vec![0.; points.len()];
    let phases = [C::new(0.6, 0.8), C::new(0.8, -0.6)];
    let (values, gradients) = tangents(&points, rates, [C::ONE; 2]);
    let direction = Direction {
        values: &values,
        gradients: Some(&gradients),
        weights: &dw,
    };
    let xc = build(&ctx, true, 0., rates, [C::ONE; 2], &points, &weights);
    let base = xc.directional_response(&ctx, [&a, &b], direction).unwrap();
    let transform = |p: &Matrix<C>| {
        let mut m = Matrix::zeros(2, 2);
        for j in 0..2 {
            for i in 0..=j {
                let v = phases[i].conj() * p.get(i, j) * phases[j];
                let v = if i == j { C::real(v.re) } else { v };
                m.set(i, j, v);
                m.set(j, i, v.conj());
            }
        }
        m
    };
    let (pa, pb) = (transform(&a), transform(&b));
    let (pv, pg) = tangents(&points, rates, phases);
    let phased = build(&ctx, true, 0., rates, phases, &points, &weights);
    let r = phased
        .directional_response(
            &ctx,
            [&pa, &pb],
            Direction {
                values: &pv,
                gradients: Some(&pg),
                weights: &dw,
            },
        )
        .unwrap();
    assert!((r.energy_derivative - base.energy_derivative).abs() < 3e-12);
    for (got, want) in [
        (r.potential.alpha(), transform(base.potential.alpha())),
        (r.potential.beta(), transform(base.potential.beta())),
    ] {
        for (&a, &b) in got.as_slice().iter().zip(want.as_slice()) {
            assert!((a - b).abs() < 3e-12);
        }
    }
    let (gv, gg) = tangents(&points, [C::I; 2], [C::ONE; 2]);
    let global = xc
        .directional_response(
            &ctx,
            [&a, &b],
            Direction {
                values: &gv,
                gradients: Some(&gg),
                weights: &dw,
            },
        )
        .unwrap();
    assert!(global.energy_derivative.abs() < 3e-12);
    assert!(entries(&global.potential).iter().all(|z| z.abs() < 3e-12));
    let expected = response_bits(&base);
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        assert_eq!(
            pool.install(|| response_bits(
                &xc.directional_response(&ctx, [&a, &b], direction).unwrap()
            )),
            expected
        );
    }
}

#[test]
fn complex_zero_weight_response_admission_and_bad_tables_keep_ownership() {
    let owner = Ctx::new();
    let (points, mut weights) = grid(17);
    weights[0] = 0.;
    let [a, b] = densities();
    let rates = [C::ZERO; 2];
    let phases = [C::ONE; 2];
    let values = vec![C::ZERO; 34];
    let gradients = vec![C::ZERO; 102];
    let mut dw = vec![0.; 17];
    dw[0] = -0.2;
    let xc = build(&owner, true, 0., rates, phases, &points, &weights);
    let direction = Direction {
        values: &values,
        gradients: Some(&gradients),
        weights: &dw,
    };
    let bytes = xc.directional_workspace_bytes(false).unwrap();
    let output = xc.directional_output_bytes(false).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let r = xc.directional_response(&ctx, [&a, &b], direction).unwrap();
    let expected = build(&owner, true, 0., rates, phases, &points, &dw)
        .evaluate(&owner, &a, &b)
        .unwrap();
    assert!((r.energy_derivative - expected.energy).abs() < 3e-14);
    for (a, b) in entries(&r.potential)
        .into_iter()
        .zip(entries(&expected.potential))
    {
        assert!((a - b).abs() < 3e-14);
    }
    assert_eq!(ctx.memory().used(), output);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        xc.directional_response(&short, [&a, &b], direction)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let mut bad = values.clone();
    bad[1].im = f64::INFINITY;
    assert_eq!(
        xc.directional_response(
            &ctx,
            [&a, &b],
            Direction {
                values: &bad,
                ..direction
            }
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    let mut wrong = a.clone();
    wrong.set(0, 0, C::new(1., 0.01));
    assert_eq!(
        xc.directional_response(&ctx, [&wrong, &b], direction)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(ctx.memory().used(), 0);
    owner.cancel_token().cancel();
    assert_eq!(
        xc.directional_response(&ctx, [&a, &b], direction)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
