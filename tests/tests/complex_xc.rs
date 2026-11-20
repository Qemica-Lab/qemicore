//! Complex XC: independent Fourier identities and native plane-wave consumers.
use qemicore_common::{
    Result,
    ctx::Ctx,
    hash::{ContentHash, content_hash},
    units::{Energy, Length},
};
use qemicore_dft::{
    functional::{
        Density, Functional, Value,
        lda::Svwn,
        pbe::{Pbe, Pbe0},
    },
    xc::{
        XcValue,
        sampled::{self, ComplexIntegrator, Integrator},
    },
};
use qemicore_pbc::{Lattice, plane_wave::PlaneWaves};
use qemicore_tensor::{basis::Basis, complex::Complex as C, dense::Matrix};
use std::{f64::consts::TAU, sync::Mutex};

#[path = "complex_xc/scf.rs"]
mod scf;

struct Waves {
    phases: [C; 2],
    extra: u64,
    retain: bool,
    context: Mutex<Option<Ctx>>,
    bad: bool,
}
impl Default for Waves {
    fn default() -> Self {
        Self {
            phases: [C::ONE; 2],
            extra: 0,
            retain: false,
            context: Mutex::new(None),
            bad: false,
        }
    }
}
impl Basis for Waves {
    type Value = C;
    fn dimension(&self) -> usize {
        2
    }
    fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        ctx.check_cancelled()?;
        content_hash(&self.phases.map(|z| [z.re, z.im]), "test-complex-waves/1")
    }
    fn evaluate_point(
        &self,
        ctx: &Ctx,
        p: [Length; 3],
        v: &mut [C],
        g: Option<&mut [C]>,
    ) -> Result<()> {
        ctx.check_cancelled()?;
        let _scratch = if self.extra > 0 {
            Some(ctx.reserve_memory(self.extra)?)
        } else {
            None
        };
        if self.retain {
            *self.context.lock().unwrap() = Some(ctx.clone());
        }
        let (s, c) = p[0].as_bohr().sin_cos();
        v[0] = self.phases[0];
        v[1] = C::new(c, s) * self.phases[1];
        if self.bad {
            v[0].im = f64::NAN;
        }
        if let Some(g) = g {
            g.fill(C::ZERO);
            g[3] = C::new(-s, c) * self.phases[1];
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Polynomial(bool);
impl Functional for Polynomial {
    fn linearize(
        &self,
        d: &Density,
        delta: &Density,
    ) -> Result<qemicore_dft::functional::kernel::LinearizedValue> {
        let v = self.evaluate(d);
        Ok(qemicore_dft::functional::kernel::LinearizedValue {
            potential: v,
            change: Value {
                e: v.v_rho_alpha * delta.rho_alpha
                    + v.v_rho_beta * delta.rho_beta
                    + v.v_sigma_aa * delta.sigma_aa
                    + v.v_sigma_ab * delta.sigma_ab
                    + v.v_sigma_bb * delta.sigma_bb,
                v_rho_alpha: 2. * delta.rho_alpha + 0.3 * delta.rho_beta,
                v_rho_beta: 2. * delta.rho_beta + 0.3 * delta.rho_alpha,
                ..Value::default()
            },
        })
    }
    fn name(&self) -> &'static str {
        "complex-polynomial-oracle"
    }
    fn needs_gradient(&self) -> bool {
        self.0
    }
    fn evaluate(&self, d: &Density) -> Value {
        let (a, b) = (d.rho_alpha, d.rho_beta);
        let g = if self.0 { 1. } else { 0. };
        Value {
            e: a * a
                + b * b
                + 0.3 * a * b
                + g * (0.4 * (d.sigma_aa + d.sigma_bb) + 0.2 * d.sigma_ab),
            v_rho_alpha: 2. * a + 0.3 * b,
            v_rho_beta: 2. * b + 0.3 * a,
            v_sigma_aa: 0.4 * g,
            v_sigma_ab: 0.2 * g,
            v_sigma_bb: 0.4 * g,
        }
    }
}

#[path = "complex_xc/response.rs"]
mod response;

#[path = "complex_xc/directional.rs"]
mod directional;
fn grid(n: usize) -> (Vec<[Length; 3]>, Vec<f64>) {
    (
        (0..n)
            .map(|j| {
                [
                    Length::bohr(TAU * (j as f64 + 0.17) / n as f64),
                    Length::bohr(0.),
                    Length::bohr(0.),
                ]
            })
            .collect(),
        vec![TAU / n as f64; n],
    )
}
fn matrix(a: f64, b: f64, z: C) -> Matrix<C> {
    Matrix::from_col_major(2, 2, vec![C::real(a), z.conj(), z, C::real(b)]).unwrap()
}
fn densities() -> [Matrix<C>; 2] {
    [
        matrix(0.8, 0.4, C::new(0.1, 0.15)),
        matrix(0.3, 0.2, C::new(-0.04, 0.06)),
    ]
}
fn coefficients(p: &Matrix<C>) -> [f64; 3] {
    [
        p.get(0, 0).re + p.get(1, 1).re,
        2. * p.get(0, 1).re,
        2. * p.get(0, 1).im,
    ]
}
fn oracle(a: &Matrix<C>, b: &Matrix<C>, gga: bool) -> f64 {
    let (a, b) = (coefficients(a), coefficients(b));
    let k = if gga { 0.4 } else { 0. };
    let cross = if gga { 0.2 } else { 0. };
    TAU * (a[0] * a[0] + b[0] * b[0] + 0.3 * a[0] * b[0])
        + 0.5
            * TAU
            * ((1. + k) * (a[1] * a[1] + a[2] * a[2] + b[1] * b[1] + b[2] * b[2])
                + (0.3 + cross) * (a[1] * b[1] + a[2] * b[2]))
}
fn hermitian(v: &Matrix<C>) {
    for i in 0..v.rows() {
        for j in 0..v.cols() {
            assert_eq!(v.get(i, j), v.get(j, i).conj());
        }
    }
}
fn value_bits(v: &XcValue<C>) -> Vec<u64> {
    [v.energy, v.electrons]
        .into_iter()
        .chain(
            v.potential
                .alpha()
                .as_slice()
                .iter()
                .chain(v.potential.beta().as_slice())
                .flat_map(|z| [z.re, z.im]),
        )
        .map(f64::to_bits)
        .collect()
}

#[test]
fn fourier_lda_gga_energies_and_all_hermitian_directions_match_closed_forms() {
    let ctx = Ctx::new();
    let (points, weights) = grid(33);
    let [a, b] = densities();
    for gga in [false, true] {
        let xc = ComplexIntegrator::new(
            &ctx,
            Box::new(Polynomial(gga)),
            &Waves::default(),
            &points,
            &weights,
            0,
        )
        .unwrap();
        let value = xc.evaluate(&ctx, &a, &b).unwrap();
        assert!((value.energy - oracle(&a, &b, gga)).abs() < 2e-13);
        assert!((value.electrons - TAU * (1.2 + 0.5)).abs() < 2e-13);
        for potential in [value.potential.alpha(), value.potential.beta()] {
            hermitian(potential);
        }
        for spin in 0..2 {
            for direction in 0..4 {
                for step in [1e-4, 5e-5] {
                    let mut plus = [a.clone(), b.clone()];
                    let mut minus = plus.clone();
                    let (i, j, d) = match direction {
                        0 => (0, 0, C::ONE),
                        1 => (1, 1, C::ONE),
                        2 => (0, 1, C::ONE),
                        _ => (0, 1, C::I),
                    };
                    for (p, sign) in [(&mut plus[spin], 1.), (&mut minus[spin], -1.)] {
                        p.set(i, j, p.get(i, j) + d.scale(sign * step));
                        if i != j {
                            p.set(j, i, p.get(i, j).conj());
                        }
                    }
                    let expected = (oracle(&plus[0], &plus[1], gga)
                        - oracle(&minus[0], &minus[1], gga))
                        / (2. * step);
                    let potential =
                        [value.potential.alpha(), value.potential.beta()][spin].get(i, j);
                    let actual = if i == j {
                        potential.re
                    } else if direction == 2 {
                        2. * potential.re
                    } else {
                        2. * potential.im
                    };
                    assert!(
                        (actual - expected).abs() < 2e-9,
                        "spin {spin}, direction {direction}"
                    );
                    let diff = (xc.evaluate(&ctx, &plus[0], &plus[1]).unwrap().energy
                        - xc.evaluate(&ctx, &minus[0], &minus[1]).unwrap().energy)
                        / (2. * step);
                    assert!((actual - diff).abs() < 2e-9);
                }
            }
        }
        assert_eq!(
            value_bits(&xc.evaluate_closed(&ctx, &a).unwrap()),
            value_bits(&xc.evaluate(&ctx, &a, &a).unwrap())
        );
    }
}

#[test]
fn signed_rule_detects_the_complex_density_conjugation_sign() {
    let ctx = Ctx::new();
    let (points, mut weights) = grid(65);
    let [a, b] = densities();
    let mut expected_e = 0.;
    let mut expected_n = 0.;
    for (p, w) in points.iter().zip(&mut weights) {
        let (s, c) = p[0].as_bohr().sin_cos();
        *w *= 0.2 + 0.7 * s - 0.4 * c;
        let rho = |m: &Matrix<C>| {
            let [a, c0, s0] = coefficients(m);
            (a + c0 * c + s0 * s, -c0 * s + s0 * c)
        };
        let (ra, ga) = rho(&a);
        let (rb, gb) = rho(&b);
        expected_n += *w * (ra + rb);
        expected_e +=
            *w * (ra * ra + rb * rb + 0.3 * ra * rb + 0.4 * (ga * ga + gb * gb) + 0.2 * ga * gb);
    }
    let xc = ComplexIntegrator::new(
        &ctx,
        Box::new(Polynomial(true)),
        &Waves::default(),
        &points,
        &weights,
        0,
    )
    .unwrap();
    let result = xc.evaluate(&ctx, &a, &b).unwrap();
    assert!((result.energy - expected_e).abs() < 2e-13);
    assert!((result.electrons - expected_n).abs() < 2e-13);
    let mut field = vec![0.; points.len()];
    qemicore_props::field::density_into(&ctx, &Waves::default(), &a, &points, &mut field).unwrap();
    let field_count: f64 = field.iter().zip(&weights).map(|(r, w)| r * w).sum();
    let zero = Matrix::zeros(2, 2);
    assert!((xc.evaluate(&ctx, &a, &zero).unwrap().electrons - field_count).abs() < 2e-13);
}

#[test]
fn basis_phase_changes_preserve_energy_and_transform_potentials_covariantly() {
    let ctx = Ctx::new();
    let (points, weights) = grid(65);
    let [a, b] = densities();
    let phases = [C::new(0.8, 0.6), C::new(0.6, -0.8)];
    let transform = |p: &Matrix<C>| {
        matrix(
            p.get(0, 0).re,
            p.get(1, 1).re,
            phases[0].conj() * p.get(0, 1) * phases[1],
        )
    };
    let original = ComplexIntegrator::new(
        &ctx,
        Box::new(Polynomial(true)),
        &Waves::default(),
        &points,
        &weights,
        0,
    )
    .unwrap();
    let shifted = ComplexIntegrator::new(
        &ctx,
        Box::new(Polynomial(true)),
        &Waves {
            phases,
            ..Waves::default()
        },
        &points,
        &weights,
        0,
    )
    .unwrap();
    let base = original.evaluate(&ctx, &a, &b).unwrap();
    let value = shifted
        .evaluate(&ctx, &transform(&a), &transform(&b))
        .unwrap();
    assert!((base.energy - value.energy).abs() < 2e-13);
    assert!((base.electrons - value.electrons).abs() < 2e-13);
    for (p, q) in [
        (base.potential.alpha(), value.potential.alpha()),
        (base.potential.beta(), value.potential.beta()),
    ] {
        for (a, b) in transform(p).as_slice().iter().zip(q.as_slice()) {
            assert!((*a - *b).abs() < 2e-13);
        }
    }
}

fn plane_grid() -> (Lattice, Vec<[Length; 3]>, Vec<f64>) {
    let lattice =
        Lattice::new([[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]].map(|r| r.map(Length::bohr)))
            .unwrap();
    let mut p = vec![];
    for i in 0..8 {
        for j in 0..8 {
            for k in 0..8 {
                p.push([i, j, k].map(|x| Length::bohr(5. * (f64::from(x) + 0.13) / 8.)));
            }
        }
    }
    (lattice, p, vec![125. / 512.; 512])
}

#[test]
fn native_plane_waves_recover_electrons_and_independent_interference_energy() {
    let ctx = Ctx::new();
    let (cell, points, weights) = plane_grid();
    let waves = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(0.8)).unwrap();
    let n = waves.dimension();
    assert_eq!(n, 7);
    let zero = waves.modes().iter().position(|m| *m == [0, 0, 0]).unwrap();
    let x = waves.modes().iter().position(|m| *m == [1, 0, 0]).unwrap();
    let mut a = Matrix::zeros(n, n);
    let b = Matrix::zeros(n, n);
    a.set(zero, zero, C::real(0.7));
    a.set(x, x, C::real(0.3));
    a.set(zero, x, C::new(0., -(0.7_f64 * 0.3).sqrt()));
    a.set(x, zero, a.get(zero, x).conj());
    let xc = ComplexIntegrator::new(
        &ctx,
        Box::new(Polynomial(true)),
        &waves,
        &points,
        &weights,
        0,
    )
    .unwrap();
    let result = xc.evaluate(&ctx, &a, &b).unwrap();
    let expected = (1.42 + 0.168 * (TAU / 5.).powi(2)) / 125.;
    assert!((result.energy - expected).abs() < 2e-15);
    assert!((result.electrons - 1.).abs() < 2e-14);
    hermitian(result.potential.alpha());
    hermitian(result.potential.beta());
}

#[test]
fn native_lda_gga_hybrid_uniform_plane_wave_potentials_are_constant_operators() {
    let ctx = Ctx::new();
    let (cell, points, weights) = plane_grid();
    let waves = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(0.8)).unwrap();
    let n = waves.dimension();
    let mut a = Matrix::zeros(n, n);
    let mut b = Matrix::zeros(n, n);
    a.set(0, 0, C::real(0.7));
    b.set(0, 0, C::real(0.3));
    let factories: [fn() -> Box<dyn Functional>; 3] =
        [|| Box::new(Svwn), || Box::new(Pbe), || Box::new(Pbe0)];
    for make in factories {
        let f = make();
        let expected = f.evaluate(&Density {
            rho_alpha: 0.7 / 125.,
            rho_beta: 0.3 / 125.,
            ..Density::default()
        });
        let exchange = f.exact_exchange();
        let xc = ComplexIntegrator::new(&ctx, f, &waves, &points, &weights, 0).unwrap();
        assert_eq!(xc.exact_exchange().to_bits(), exchange.to_bits());
        let result = xc.evaluate(&ctx, &a, &b).unwrap();
        assert!((result.energy - 125. * expected.e).abs() < 2e-13);
        for (v, target) in [
            (result.potential.alpha(), expected.v_rho_alpha),
            (result.potential.beta(), expected.v_rho_beta),
        ] {
            hermitian(v);
            for i in 0..n {
                for j in 0..n {
                    let expected = if i == j { target } else { 0. };
                    assert!((v.get(i, j) - C::real(expected)).abs() < 2e-13);
                }
            }
        }
    }
}

#[test]
fn complex_worker_identity_and_empty_rule_are_exact() {
    let ctx = Ctx::new();
    let (points, weights) = grid(1025);
    let [a, b] = densities();
    let mut reference = None;
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let bits = pool.install(|| {
            let xc = ComplexIntegrator::new(
                &ctx,
                Box::new(Polynomial(true)),
                &Waves::default(),
                &points,
                &weights,
                0,
            )
            .unwrap();
            value_bits(&xc.evaluate(&ctx, &a, &b).unwrap())
        });
        if let Some(old) = &reference {
            assert_eq!(old, &bits);
        } else {
            reference = Some(bits);
        }
    }
    let empty: Vec<[Length; 3]> = vec![];
    let xc = ComplexIntegrator::new(
        &ctx,
        Box::new(Polynomial(true)),
        &Waves::default(),
        &empty,
        &[],
        0,
    )
    .unwrap();
    let value = xc.evaluate(&ctx, &a, &b).unwrap();
    assert_eq!(value.energy.to_bits(), 0.0_f64.to_bits());
    assert!(
        value
            .potential
            .alpha()
            .as_slice()
            .iter()
            .all(|z| *z == C::ZERO)
    );
}

#[test]
fn complex_shape_finiteness_and_exact_hermiticity_are_checked_before_contractions() {
    let ctx = Ctx::new();
    let (points, weights) = grid(5);
    let [a, b] = densities();
    let xc = ComplexIntegrator::new(
        &ctx,
        Box::new(Polynomial(true)),
        &Waves::default(),
        &points,
        &weights,
        0,
    )
    .unwrap();
    assert_eq!(
        xc.evaluate(&ctx, &Matrix::zeros(1, 1), &b)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    for (i, j, v) in [
        (0, 0, C::new(0.8, 1e-15)),
        (0, 1, C::new(0.1, 0.151)),
        (0, 0, C::new(f64::NAN, 0.)),
        (1, 1, C::new(0., f64::INFINITY)),
    ] {
        let mut bad = a.clone();
        bad.set(i, j, v);
        assert_eq!(
            xc.evaluate(&ctx, &bad, &b).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    let mut huge = a.clone();
    huge.set(0, 0, C::real(1e200));
    assert_eq!(xc.evaluate(&ctx, &huge, &b).unwrap_err().code(), "NUMERIC");
    let bad = Waves {
        bad: true,
        ..Waves::default()
    };
    assert_eq!(
        ComplexIntegrator::new(&ctx, Box::new(Polynomial(true)), &bad, &points, &weights, 0)
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
}

#[test]
fn complex_multi_mib_ownership_exact_short_and_occupied_quotas() {
    let points = vec![[Length::bohr(0.2), Length::bohr(0.), Length::bohr(0.)]; 16385];
    let weights = vec![1. / 16385.; points.len()];
    let retained = sampled::storage_bytes_for::<C>(2, points.len(), true).unwrap();
    let scratch = sampled::sampling_workspace_bytes_for::<C>(2, points.len(), true, 0).unwrap();
    assert!(retained > 2 * (1 << 20));
    assert!(retained > sampled::storage_bytes(2, points.len(), true).unwrap());
    let [a, b] = densities();
    for short in [true, false] {
        let owner = Ctx::new().with_memory_limit(retained + scratch - u64::from(short));
        let result = ComplexIntegrator::new(
            &owner,
            Box::new(Polynomial(true)),
            &Waves::default(),
            &points,
            &weights,
            0,
        );
        if short {
            assert_eq!(result.unwrap_err().code(), "MEM_EXCEEDED");
        } else {
            let xc = result.unwrap();
            assert_eq!(owner.memory().used(), retained);
            let bytes = xc.workspace_bytes(false).unwrap();
            for short in [true, false] {
                let work = Ctx::new().with_memory_limit(bytes - u64::from(short));
                let value = xc.evaluate(&work, &a, &b);
                if short {
                    assert_eq!(value.unwrap_err().code(), "MEM_EXCEEDED");
                } else {
                    assert!(value.unwrap().energy.is_finite());
                }
                assert_eq!(work.memory().used(), 0);
            }
            let work = Ctx::new().with_memory_limit(bytes);
            let occupied = work.reserve_memory(1).unwrap();
            assert_eq!(
                xc.evaluate(&work, &a, &b).unwrap_err().code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(work.memory().used(), 1);
            drop(occupied);
            drop(xc);
        }
        assert_eq!(owner.memory().used(), 0);
    }
    assert!(sampled::storage_bytes_for::<C>(usize::MAX, usize::MAX, true).is_err());
    assert!(sampled::sampling_workspace_bytes_for::<C>(2, 5, true, u64::MAX).is_err());
}

#[test]
fn complex_provider_contexts_and_cancellation_keep_parent_ownership() {
    let ctx = Ctx::new();
    let (points, weights) = grid(1);
    let [a, b] = densities();
    let quota = sampled::sampling_workspace_bytes_for::<C>(2, 1, true, 0).unwrap();
    let basis = Waves {
        extra: quota + 1,
        ..Waves::default()
    };
    assert_eq!(
        ComplexIntegrator::new(
            &ctx,
            Box::new(Polynomial(true)),
            &basis,
            &points,
            &weights,
            0
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let xc = ComplexIntegrator::new(
        &ctx,
        Box::new(Polynomial(true)),
        &basis,
        &points,
        &weights,
        1,
    )
    .unwrap();
    drop(xc);
    assert_eq!(ctx.memory().used(), 0);
    let basis = Waves {
        retain: true,
        ..Waves::default()
    };
    let xc = ComplexIntegrator::new(
        &ctx,
        Box::new(Polynomial(true)),
        &basis,
        &points,
        &weights,
        0,
    )
    .unwrap();
    let caller = Ctx::new();
    caller.cancel_token().cancel();
    assert_eq!(
        xc.evaluate(&caller, &a, &b).unwrap_err().code(),
        "CANCELLED"
    );
    ctx.cancel_token().cancel();
    assert_eq!(
        xc.evaluate(&Ctx::new(), &a, &b).unwrap_err().code(),
        "CANCELLED"
    );
    drop(xc);
    assert_eq!(ctx.memory().used(), quota);
    basis.context.lock().unwrap().take();
    assert_eq!(ctx.memory().used(), 0);
}

struct RealLine;
impl Basis for RealLine {
    type Value = f64;
    fn dimension(&self) -> usize {
        2
    }
    fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        ctx.check_cancelled()?;
        content_hash(&"real-line", "test/1")
    }
    fn evaluate_point(
        &self,
        ctx: &Ctx,
        p: [Length; 3],
        v: &mut [f64],
        g: Option<&mut [f64]>,
    ) -> Result<()> {
        ctx.check_cancelled()?;
        v[0] = 1.;
        v[1] = p[0].as_bohr();
        if let Some(g) = g {
            g.fill(0.);
            g[3] = 1.;
        }
        Ok(())
    }
}
struct Lift;
impl Basis for Lift {
    type Value = C;
    fn dimension(&self) -> usize {
        2
    }
    fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        ctx.check_cancelled()?;
        content_hash(&"complex-lift", "test/1")
    }
    fn evaluate_point(
        &self,
        ctx: &Ctx,
        p: [Length; 3],
        v: &mut [C],
        g: Option<&mut [C]>,
    ) -> Result<()> {
        let mut values = [0.; 2];
        let mut gradients = [0.; 6];
        if let Some(g) = g {
            RealLine.evaluate_point(ctx, p, &mut values, Some(&mut gradients))?;
            for (g, value) in g.iter_mut().zip(gradients) {
                *g = C::real(value);
            }
        } else {
            RealLine.evaluate_point(ctx, p, &mut values, None)?;
        }
        for (v, value) in v.iter_mut().zip(values) {
            *v = C::real(value);
        }
        Ok(())
    }
}

#[test]
fn complex_real_limit_matches_the_existing_real_kernel() {
    let ctx = Ctx::new();
    let (x, w) = qemicore_tensor::quadrature::gauss_legendre(7);
    let points: Vec<_> = x
        .into_iter()
        .map(|x| [Length::bohr(x), Length::bohr(0.), Length::bohr(0.)])
        .collect();
    let a = Matrix::from_col_major(2, 2, vec![0.8, 0.1, 0.1, 0.4]).unwrap();
    let b = Matrix::from_col_major(2, 2, vec![0.3, -0.04, -0.04, 0.2]).unwrap();
    let lift = |m: &Matrix<f64>| {
        Matrix::from_col_major(2, 2, m.as_slice().iter().copied().map(C::real).collect()).unwrap()
    };
    for gga in [false, true] {
        let real =
            Integrator::<f64>::new(&ctx, Box::new(Polynomial(gga)), &RealLine, &points, &w, 0)
                .unwrap();
        let complex =
            ComplexIntegrator::new(&ctx, Box::new(Polynomial(gga)), &Lift, &points, &w, 0).unwrap();
        let r = real.evaluate(&ctx, &a, &b).unwrap();
        let c = complex.evaluate(&ctx, &lift(&a), &lift(&b)).unwrap();
        assert!((r.energy - c.energy).abs() < 2e-13);
        assert!((r.electrons - c.electrons).abs() < 2e-13);
        for (r, c) in [
            (r.potential.alpha(), c.potential.alpha()),
            (r.potential.beta(), c.potential.beta()),
        ] {
            for (&r, &c) in r.as_slice().iter().zip(c.as_slice()) {
                assert!((c - C::real(r)).abs() < 2e-13);
            }
        }
    }
}
