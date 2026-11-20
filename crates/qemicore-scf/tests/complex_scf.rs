//! Complex SCF against independent separable interactions and variational identities.
use qemicore_common::{Result, ctx::Ctx, units::Energy};
use qemicore_scf::{
    finite_basis::{self as real, complex as scf},
    fock::{Contribution, Density, Evaluated, FockContribution},
    soscf::SecondOrderMode,
    stability::StabilityMode,
};
use qemicore_tensor::{
    complex::Complex as C,
    dense::Matrix,
    hermitian as h,
    mean_field::{SpinPair, TwoElectron},
};
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

#[path = "complex_scf/response.rs"]
mod response;

struct Factor {
    b: Matrix<C>,
    strength: f64,
    retain: bool,
    held: Mutex<Option<Ctx>>,
    mode: usize,
}
impl Factor {
    fn new(b: Matrix<C>, strength: f64) -> Self {
        Self {
            b,
            strength,
            retain: false,
            held: Mutex::new(None),
            mode: 0,
        }
    }
    fn jk(&self, ctx: &Ctx, p: &Matrix<C>) -> Result<(Matrix<C>, Matrix<C>)> {
        h::validate(ctx, p)?;
        let n = self.b.rows();
        let mut charge = C::ZERO;
        for i in 0..n {
            for j in 0..n {
                charge += p.get(i, j) * self.b.get(j, i);
            }
        }
        let j = scale(&self.b, self.strength * charge.re);
        let k = scale(&h::congruence(ctx, p, &self.b)?, self.strength);
        Ok((j, k))
    }
}
impl TwoElectron for Factor {
    type Value = C;
    fn build_g(&self, ctx: &Ctx, p: &Matrix<C>) -> Result<Matrix<C>> {
        let (j, k) = self.jk(ctx, p)?;
        Ok(add(&j, &k, -0.5))
    }
    fn build_j(&self, ctx: &Ctx, p: &Matrix<C>) -> Result<Matrix<C>> {
        Ok(self.jk(ctx, p)?.0)
    }
    fn build_jk(&self, ctx: &Ctx, p: &Matrix<C>) -> Result<(Matrix<C>, Matrix<C>)> {
        self.jk(ctx, p)
    }
    fn build_jk_pair(&self, ctx: &Ctx, a: &Matrix<C>, b: &Matrix<C>) -> Result<SpinPair<C>> {
        if self.retain {
            *self.held.lock().unwrap() = Some(ctx.clone());
        }
        if self.mode == 4 {
            ctx.cancel_token().cancel();
            ctx.check_cancelled()?;
        }
        if self.mode == 5 {
            let _too_large = ctx.reserve_memory(ctx.memory().limit() + 1)?;
        }
        let (mut ja, ka) = self.jk(ctx, a)?;
        let (jb, kb) = self.jk(ctx, b)?;
        match self.mode {
            1 => ja = Matrix::zeros(1, 1),
            2 => ja.set(0, 0, C::I),
            3 => ja.set(0, 0, C::real(f64::NAN)),
            _ => {}
        }
        Ok((ja, ka, jb, kb))
    }
    fn build_exchange_general(&self, ctx: &Ctx, p: &Matrix<C>) -> Result<Matrix<C>> {
        Ok(scale(
            &h::matmul(ctx, &h::matmul(ctx, &self.b, p)?, &self.b)?,
            self.strength,
        ))
    }
}
fn scale(a: &Matrix<C>, s: f64) -> Matrix<C> {
    Matrix::from_col_major(
        a.rows(),
        a.cols(),
        a.as_slice().iter().map(|z| z.scale(s)).collect(),
    )
    .unwrap()
}
fn add(a: &Matrix<C>, b: &Matrix<C>, s: f64) -> Matrix<C> {
    Matrix::from_col_major(
        a.rows(),
        a.cols(),
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .map(|(&a, &b)| a + b.scale(s))
            .collect(),
    )
    .unwrap()
}
fn two(a: f64, b: f64, z: C) -> Matrix<C> {
    Matrix::from_col_major(2, 2, vec![C::real(a), z.conj(), z, C::real(b)]).unwrap()
}
fn data() -> (Matrix<C>, Matrix<C>, Matrix<C>) {
    (
        two(1.2, 0.9, C::new(0.07, 0.09)),
        two(-1., 0.4, C::new(0.2, 0.17)),
        two(0.5, -0.2, C::new(0.03, -0.02)),
    )
}
fn settings() -> scf::Settings {
    scf::Settings {
        convergence: 1e-11,
        max_iterations: 200,
        ..Default::default()
    }
}
fn ham<'a>(s: &'a Matrix<C>, h: &'a Matrix<C>, factor: &'a Factor) -> scf::Hamiltonian<'a> {
    scf::Hamiltonian {
        overlap: s,
        core: h,
        interaction: factor,
        constant: Energy::hartree(0.13),
    }
}
fn close(a: &Matrix<C>, b: &Matrix<C>, tol: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (&a, &b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((a - b).re.hypot((a - b).im) < tol, "{a:?} vs {b:?}");
    }
}
fn trace(p: &Matrix<C>, a: &Matrix<C>) -> f64 {
    let mut z = C::ZERO;
    for i in 0..p.rows() {
        for j in 0..p.cols() {
            z += p.get(i, j) * a.get(j, i);
        }
    }
    assert!(z.im.abs() < 1e-12);
    z.re
}

#[test]
fn complex_metric_closed_open_and_finite_field_energy_are_consistent() {
    let ctx = Ctx::new();
    let (s, h, b) = data();
    let factor = Factor::new(b, 0.3);
    for occupied in [[1, 1], [2, 1], [1, 0], [0, 0], [2, 2]] {
        let state =
            scf::run_uhf(&ctx, ham(&s, &h, &factor), occupied, settings(), None, None).unwrap();
        for channel in &state.channels {
            h::validate(&ctx, &channel.density).unwrap();
            h::validate(&ctx, &channel.fock).unwrap();
            close(
                &h::congruence(&ctx, &s, &channel.coefficients).unwrap(),
                &Matrix::identity(2),
                2e-12,
            );
            assert!((trace(&channel.density, &s) - channel.occupied as f64).abs() < 2e-12);
            let psp = h::matmul(
                &ctx,
                &h::matmul(&ctx, &channel.density, &s).unwrap(),
                &channel.density,
            )
            .unwrap();
            close(&psp, &channel.density, 2e-12);
        }
        assert!(state.residual < settings().convergence);
        let probe = two(0.17, -0.11, C::new(0.06, -0.08));
        let expected = trace(
            &add(&state.channels[0].density, &state.channels[1].density, 1.),
            &probe,
        );
        for step in [1e-4, 5e-5] {
            let energy = |t| {
                scf::run_uhf(
                    &ctx,
                    ham(&s, &add(&h, &probe, t), &factor),
                    occupied,
                    settings(),
                    None,
                    None,
                )
                .unwrap()
                .energy_total
            };
            assert!(((energy(step) - energy(-step)) / (2. * step) - expected).abs() < 2e-8);
        }
        if occupied == [1, 1] {
            let restricted =
                scf::run_rhf(&ctx, ham(&s, &h, &factor), 1, settings(), None, None).unwrap();
            assert!((state.energy_total - restricted.energy_total).abs() < 1e-13);
            close(
                &state.channels[0].density,
                &restricted.channels[0].density,
                1e-13,
            );
            assert!(restricted.channels[0].density.get(0, 1).im.abs() > 0.01);
        }
    }
}

#[test]
fn unitary_basis_covariance_and_nonorthogonal_rescaling_preserve_the_state() {
    let ctx = Ctx::new();
    let (s, h, b) = data();
    let factor = Factor::new(b.clone(), 0.3);
    let reference = scf::run_rhf(&ctx, ham(&s, &h, &factor), 1, settings(), None, None).unwrap();
    let q = std::f64::consts::FRAC_1_SQRT_2;
    let u = Matrix::from_col_major(
        2,
        2,
        vec![C::real(q), C::new(0., q), C::new(0., q), C::real(q)],
    )
    .unwrap();
    for (t, inverse) in [
        (u.clone(), h::adjoint(&ctx, &u).unwrap()),
        (two(1.2, 0.8, C::ZERO), two(1. / 1.2, 1. / 0.8, C::ZERO)),
    ] {
        let s = h::congruence(&ctx, &s, &t).unwrap();
        let core = h::congruence(&ctx, &h, &t).unwrap();
        let b = h::congruence(&ctx, &b, &t).unwrap();
        let factor = Factor::new(b, 0.3);
        let state = scf::run_rhf(&ctx, ham(&s, &core, &factor), 1, settings(), None, None).unwrap();
        assert!((state.energy_total - reference.energy_total).abs() < 2e-12);
        let want = h::congruence(
            &ctx,
            &reference.channels[0].density,
            &h::adjoint(&ctx, &inverse).unwrap(),
        )
        .unwrap();
        close(&state.channels[0].density, &want, 2e-10);
    }
}

#[test]
fn complex_solver_real_limit_matches_native_supplied_hf() {
    let ctx = Ctx::new();
    let s = Matrix::identity(2);
    let core = two(-1., 0.4, C::real(0.2));
    let b = two(0.5, -0.2, C::ZERO);
    let factor = Factor::new(b.clone(), 0.3);
    let complex = scf::run_rhf(&ctx, ham(&s, &core, &factor), 1, settings(), None, None).unwrap();
    let core =
        Matrix::from_col_major(2, 2, core.as_slice().iter().map(|z| z.re).collect()).unwrap();
    let mut eri = vec![0.; 16];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                for l in 0..2 {
                    eri[((i * 2 + j) * 2 + k) * 2 + l] = 0.3 * b.get(i, j).re * b.get(k, l).re;
                }
            }
        }
    }
    let interaction = qemicore_ints::Repulsion::Dense(eri);
    let metric = Matrix::identity(2);
    let h = real::Hamiltonian {
        overlap: &metric,
        core: &core,
        interaction: &interaction,
        constant: Energy::hartree(0.13),
    };
    let mut controls = real::Settings {
        convergence: 1e-11,
        max_iterations: 200,
        ..Default::default()
    };
    controls.second_order.mode = SecondOrderMode::Off;
    controls.stability.mode = StabilityMode::Off;
    let real = real::run_rhf(&ctx, h, 1, controls, None).unwrap();
    assert!((real.energy_total - complex.energy_total).abs() < 2e-12);
    for (&p, &r) in complex.channels[0]
        .density
        .as_slice()
        .iter()
        .zip(real.density.as_slice())
    {
        assert!((2. * p.re - r).abs() < 2e-10);
        assert!(p.im.abs() < 1e-14);
    }
}

struct Probe {
    held: Mutex<Option<Ctx>>,
    names: AtomicUsize,
    exchanges: AtomicUsize,
    mode: usize,
}
impl Probe {
    fn new(mode: usize) -> Self {
        Self {
            held: Mutex::new(None),
            names: AtomicUsize::new(0),
            exchanges: AtomicUsize::new(0),
            mode,
        }
    }
}
impl FockContribution<C> for Probe {
    fn name(&self) -> &'static str {
        self.names.fetch_add(1, Ordering::Relaxed);
        if self.mode == 9 { "" } else { "complex-probe" }
    }
    fn exact_exchange(&self) -> f64 {
        self.exchanges.fetch_add(1, Ordering::Relaxed);
        match self.mode {
            8 => f64::NAN,
            10 => 0.25,
            _ => 1.,
        }
    }
    fn evaluate(&self, ctx: &Ctx, _: &Density<'_, C>) -> Result<Evaluated<C>> {
        if self.mode == 1 {
            *self.held.lock().unwrap() = Some(ctx.clone());
        }
        if self.mode == 2 {
            ctx.cancel_token().cancel();
        }
        if self.mode == 3 {
            let _held = ctx.reserve_memory(ctx.memory().limit() + 1)?;
        }
        Ok(Evaluated {
            energy: match self.mode {
                4 => f64::NAN,
                10 => 0.7,
                _ => 0.,
            },
            fock: match self.mode {
                5 => Some(Contribution::Restricted(Matrix::zeros(1, 1))),
                6 => {
                    let mut v = Matrix::zeros(2, 2);
                    v.set(0, 0, C::I);
                    Some(Contribution::Restricted(v))
                }
                7 => Some(Contribution::Unrestricted {
                    alpha: Matrix::identity(2),
                    beta: Matrix::zeros(2, 2),
                }),
                _ => None,
            },
        })
    }
}

#[test]
fn hybrid_exchange_and_energy_only_contributions_have_independent_spin_factors() {
    let ctx = Ctx::new();
    let (s, core, b) = data();
    let factor = Factor::new(b, 0.3);
    let probe = Probe::new(10);
    for occupied in [[1, 1], [2, 1], [1, 0]] {
        let state = scf::run_uhf(
            &ctx,
            ham(&s, &core, &factor),
            occupied,
            settings(),
            None,
            Some(&probe),
        )
        .unwrap();
        let total = add(&state.channels[0].density, &state.channels[1].density, 1.);
        let j = factor.build_j(&ctx, &total).unwrap();
        let mut energy = 0.13 + 0.7;
        for channel in &state.channels {
            let (_, k) = factor.build_jk(&ctx, &channel.density).unwrap();
            let g = add(&j, &k, -0.25);
            close(&channel.fock, &add(&core, &g, 1.), 2e-13);
            energy += trace(&channel.density, &core) + 0.5 * trace(&channel.density, &g);
        }
        assert!((state.energy_total - energy).abs() < 2e-13);
    }
    assert_eq!(probe.names.load(Ordering::Relaxed), 3);
    assert_eq!(probe.exchanges.load(Ordering::Relaxed), 3);
}

#[test]
fn malformed_contributions_guesses_and_controls_are_refused_without_leaks() {
    let (s, core, b) = data();
    let factor = Factor::new(b, 0.3);
    let ctx = Ctx::new();
    for mode in 4..=9 {
        let probe = Probe::new(mode);
        let error = scf::run_rhf(
            &ctx,
            ham(&s, &core, &factor),
            1,
            settings(),
            None,
            Some(&probe),
        )
        .unwrap_err();
        assert_eq!(
            error.code(),
            if mode == 4 {
                "NUMERIC"
            } else {
                "INVALID_INPUT"
            }
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for guess in [
        Matrix::zeros(2, 1),
        Matrix::zeros(2, 2),
        Matrix::identity(2),
    ] {
        assert_eq!(
            scf::run_rhf(
                &ctx,
                ham(&s, &core, &factor),
                1,
                settings(),
                Some(&guess),
                None,
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for case in 0..5 {
        let mut bad = settings();
        match case {
            0 => bad.convergence = f64::NAN,
            1 => bad.max_iterations = 0,
            2 => bad.linear_dependency_threshold = 0.,
            3 => bad.damping = 1.,
            _ => bad.diis_space = usize::MAX,
        }
        assert_eq!(
            scf::run_rhf(&ctx, ham(&s, &core, &factor), 1, bad, None, None,)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    ctx.cancel_token().cancel();
    assert_eq!(
        scf::run_rhf(&ctx, ham(&s, &core, &factor), 1, settings(), None, None,)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn output_provider_and_callback_funding_survive_their_own_lifetimes() {
    let (s, h, b) = data();
    let mut factor = Factor::new(b, 0.3);
    factor.retain = true;
    let probe = Probe::new(1);
    let quote = scf::workspace_bytes(2, settings()).unwrap();
    let ctx = Ctx::new().with_memory_limit(quote);
    let state = scf::run_rhf(
        &ctx,
        ham(&s, &h, &factor),
        1,
        settings(),
        None,
        Some(&probe),
    )
    .unwrap();
    assert_eq!(probe.names.load(Ordering::Relaxed), 1);
    assert_eq!(probe.exchanges.load(Ordering::Relaxed), 1);
    let provider = factor.held.lock().unwrap().take().unwrap();
    let callback = probe.held.lock().unwrap().take().unwrap();
    let remaining = provider.memory().limit() + callback.memory().limit();
    assert_eq!(
        ctx.memory().used(),
        remaining + scf::output_bytes(2).unwrap()
    );
    drop(state);
    assert_eq!(ctx.memory().used(), remaining);
    drop(provider);
    drop(callback);
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(quote - 1);
    assert_eq!(
        scf::run_rhf(&short, ham(&s, &h, &factor), 1, settings(), None, None)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        scf::run_rhf(&ctx, ham(&s, &h, &factor), 1, settings(), None, None)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
}

#[test]
fn malformed_inputs_provider_failures_and_live_cancellation_refund_storage() {
    let (s, h, b) = data();
    for mode in 1..=5 {
        let ctx = Ctx::new();
        let mut factor = Factor::new(b.clone(), 0.3);
        factor.mode = mode;
        let error =
            scf::run_rhf(&ctx, ham(&s, &h, &factor), 1, settings(), None, None).unwrap_err();
        assert_eq!(
            error.code(),
            match mode {
                1 | 2 => "INVALID_INPUT",
                3 => "NUMERIC",
                4 => "CANCELLED",
                _ => "MEM_EXCEEDED",
            }
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for mode in [2, 3] {
        let ctx = Ctx::new();
        let factor = Factor::new(b.clone(), 0.3);
        let probe = Probe::new(mode);
        assert_eq!(
            scf::run_rhf(
                &ctx,
                ham(&s, &h, &factor),
                1,
                settings(),
                None,
                Some(&probe)
            )
            .unwrap_err()
            .code(),
            if mode == 2 {
                "CANCELLED"
            } else {
                "MEM_EXCEEDED"
            }
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    let factor = Factor::new(b, 0.3);
    let mut settings = settings();
    settings.max_iterations = 1;
    assert_eq!(
        scf::run_rhf(&ctx, ham(&s, &h, &factor), 1, settings, None, None)
            .unwrap_err()
            .code(),
        "SCF_NO_CONV"
    );
    for metric in [two(1., -1., C::ZERO), two(0., 0., C::ZERO)] {
        assert!(scf::run_rhf(&ctx, ham(&metric, &h, &factor), 1, settings, None, None).is_err());
    }
    assert!(scf::workspace_bytes(usize::MAX, settings).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn projected_and_excited_guesses_preserve_occupations_and_worker_identity() {
    let ctx = Ctx::new();
    let s = two(1., 0., C::ZERO);
    let core = two(-1., 2., C::ZERO);
    let factor = Factor::new(two(0.2, 0., C::ZERO), 0.3);
    let state = scf::run_rhf(&ctx, ham(&s, &core, &factor), 1, settings(), None, None).unwrap();
    assert_eq!(state.channels[0].coefficients.cols(), 1);
    assert!(scf::run_rhf(&ctx, ham(&s, &core, &factor), 2, settings(), None, None).is_err());
    let s = Matrix::identity(2);
    let guess = Matrix::from_col_major(2, 2, vec![C::ZERO, C::I, C::ONE, C::ZERO]).unwrap();
    let excited = scf::run_rhf(
        &ctx,
        ham(&s, &core, &factor),
        1,
        settings(),
        Some(&guess),
        None,
    )
    .unwrap();
    assert_eq!(excited.channels[0].density.get(1, 1), C::ONE);
    assert!(excited.channels[0].orbital_energies[0] > excited.channels[0].orbital_energies[1]);
    let (s, h, b) = data();
    let factor = Factor::new(b, 0.3);
    let bits = |r: scf::State| {
        let mut bits = vec![
            r.energy_total.to_bits(),
            r.residual.to_bits(),
            u64::from(r.iterations),
        ];
        for c in &r.channels {
            bits.extend(c.orbital_energies.iter().map(|x| x.to_bits()));
            bits.extend(
                c.density
                    .as_slice()
                    .iter()
                    .chain(c.fock.as_slice())
                    .chain(c.coefficients.as_slice())
                    .flat_map(|z| [z.re.to_bits(), z.im.to_bits()]),
            );
        }
        bits
    };
    let expected =
        bits(scf::run_uhf(&ctx, ham(&s, &h, &factor), [2, 1], settings(), None, None).unwrap());
    for threads in [1, 2, 8] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                bits(
                    scf::run_uhf(&ctx, ham(&s, &h, &factor), [2, 1], settings(), None, None)
                        .unwrap(),
                )
            });
        assert_eq!(actual, expected);
    }
}
