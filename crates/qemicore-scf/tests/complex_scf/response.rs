use super::*;
use qemicore_scf::{cpks::complex as cp, fock::FockResponse};

#[path = "response/directional.rs"]
mod directional;

fn reference<'a>(
    s: &'a Matrix<C>,
    f: [&'a Matrix<C>; 2],
    c: [&'a Matrix<C>; 2],
    occupied: [usize; 2],
    restricted: bool,
) -> cp::Reference<'a> {
    cp::Reference {
        overlap: s,
        fock: f,
        coefficients: c,
        occupied,
        restricted,
    }
}
fn from_state<'a>(s: &'a Matrix<C>, state: &'a scf::State, restricted: bool) -> cp::Reference<'a> {
    reference(
        s,
        state.channels.each_ref().map(|s| &s.fock),
        state.channels.each_ref().map(|s| &s.coefficients),
        state.channels.each_ref().map(|s| s.occupied),
        restricted,
    )
}
fn close(a: &Matrix<C>, b: &Matrix<C>, tolerance: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (&a, &b) in a.as_slice().iter().zip(b.as_slice()) {
        assert!((a - b).abs() < tolerance, "{a:?} vs {b:?}");
    }
}
fn trace(a: &Matrix<C>, b: &Matrix<C>) -> f64 {
    (0..a.rows())
        .flat_map(|i| (0..a.cols()).map(move |j| (a.get(i, j) * b.get(j, i)).re))
        .sum()
}

struct Kernel {
    self_term: [f64; 2],
    cross: [f64; 2],
    mode: usize,
    held: Mutex<Option<Ctx>>,
}
impl Kernel {
    fn new() -> Self {
        Self {
            self_term: [0.4, 0.3],
            cross: [0.17, -0.11],
            mode: 0,
            held: Mutex::new(None),
        }
    }
}
impl FockContribution<C> for Kernel {
    fn name(&self) -> &'static str {
        "complex-response-oracle"
    }
    fn exact_exchange(&self) -> f64 {
        if self.mode == 5 { f64::NAN } else { 0.37 }
    }
    fn evaluate(&self, _: &Ctx, _: &Density<'_, C>) -> Result<Evaluated<C>> {
        panic!("no SCF callback during response")
    }
}
impl FockResponse<C> for Kernel {
    fn response_workspace_bytes(&self) -> Result<u64> {
        Ok(1 << 20)
    }
    fn response(
        &self,
        ctx: &Ctx,
        _: [&Matrix<C>; 2],
        dp: [&Matrix<C>; 2],
    ) -> Result<Contribution<C>> {
        if self.mode == 6 {
            *self.held.lock().unwrap() = Some(ctx.clone());
        }
        if self.mode == 7 {
            let _over = ctx.reserve_memory((1 << 20) + 1)?;
        }
        if self.mode == 8 {
            ctx.cancel_token().cancel();
            ctx.check_cancelled()?;
        }
        let mut v: [Matrix<C>; 2] = std::array::from_fn(|s| {
            let z = dp[s].get(0, 1).scale(self.self_term[s])
                + dp[1 - s].get(0, 1).conj().scale(self.cross[s]);
            two(0., 0., z)
        });
        match self.mode {
            1 => v[0].set(0, 0, C::ONE), // invisible to the vo projection
            2 => v[0].set(0, 0, C::I),
            3 => v[0].set(0, 0, C::real(f64::NAN)),
            4 => v[0] = Matrix::square(1),
            _ => {}
        }
        let [alpha, beta] = v;
        Ok(Contribution::Unrestricted { alpha, beta })
    }
}

#[test]
fn complex_response_has_independent_real_linear_coupled_spin_inverse() {
    let ctx = Ctx::new();
    let s = Matrix::identity(2);
    let fa = two(-1., 1., C::ZERO);
    let fb = two(-1., 2., C::ZERO);
    let zero = Factor::new(s.clone(), 0.);
    let v = [
        two(0.2, -0.1, C::new(0.3, 0.4)),
        two(-0.1, 0.3, C::new(-0.2, 0.17)),
    ];
    let kernel = Kernel::new();
    let result = cp::run(
        &ctx,
        reference(&s, [&fa, &fb], [&s, &s], [1, 1], false),
        &zero,
        &v,
        Some(&kernel),
        cp::Settings::default(),
    )
    .unwrap();
    assert!(result.residual() < 1e-12);
    for (k, probe) in v.iter().enumerate() {
        let b = probe.get(1, 0);
        let mut rot = [C::ZERO; 2];
        for (component, sign) in [(b.re, 1.), (b.im, -1.)] {
            let (a, d) = (2. + kernel.self_term[0], 3. + kernel.self_term[1]);
            let (u, w) = (sign * kernel.cross[0], sign * kernel.cross[1]);
            let values = [
                component * (d - u) / (a * d - u * w),
                component * (a - w) / (a * d - u * w),
            ];
            for spin in 0..2 {
                if sign > 0. {
                    rot[spin].re = values[spin];
                } else {
                    rot[spin].im = values[spin];
                }
            }
        }
        for (spin, r) in rot.into_iter().enumerate() {
            close(&result.densities()[k][spin], &two(0., 0., -r.conj()), 2e-13);
        }
        for (l, other) in v.iter().enumerate() {
            let expected = 2. * (other.get(0, 1) * (rot[0] + rot[1])).re;
            assert!((result.tensor()[k][l] - expected).abs() < 2e-13);
        }
    }
}

#[test]
fn complex_response_shared_spin_projection_and_empty_full_channels() {
    let ctx = Ctx::new();
    let s = Matrix::identity(2);
    let f = two(-1., 1., C::ZERO);
    let zero = Factor::new(s.clone(), 0.);
    let v = two(0., 0., C::new(0.3, 0.4));
    let mut kernel = Kernel::new();
    kernel.cross = [0.17; 2];
    kernel.self_term = [0.4; 2];
    let result = cp::run(
        &ctx,
        reference(&s, [&f, &f], [&s, &s], [1, 1], true),
        &zero,
        std::slice::from_ref(&v),
        Some(&kernel),
        cp::Settings::default(),
    )
    .unwrap();
    let expected = 4. * (0.09 / (2. + 0.4 + 0.17) + 0.16 / (2. + 0.4 - 0.17));
    assert!((result.tensor()[0][0] - expected).abs() < 2e-13);
    for occ in [[0, 0], [2, 2], [2, 0]] {
        let result = cp::run(
            &ctx,
            reference(&s, [&f, &f], [&s, &s], occ, false),
            &zero,
            std::slice::from_ref(&v),
            None,
            cp::Settings::default(),
        )
        .unwrap();
        assert_eq!(result.tensor()[0][0].abs().to_bits(), 0_f64.to_bits());
        assert_eq!(result.iterations(), [0]);
        for p in &result.densities()[0] {
            assert!(p.as_slice().iter().all(|&z| z == C::ZERO));
        }
    }
}

#[test]
fn complex_response_matches_reconverged_interacting_hf_density_and_energy() {
    let ctx = Ctx::new();
    let (s, core, b) = data();
    let interaction = Factor::new(b, 0.3);
    let fields = [
        two(0.1, -0.2, C::new(0.11, -0.09)),
        two(-0.07, 0.03, C::new(-0.08, 0.05)),
    ];
    let settings = scf::Settings {
        convergence: 1e-12,
        max_iterations: 200,
        ..Default::default()
    };
    for closed in [true, false] {
        let solve = |core: &Matrix<C>| {
            let ham = scf::Hamiltonian {
                overlap: &s,
                core,
                interaction: &interaction,
                constant: Energy::hartree(0.2),
            };
            if closed {
                scf::run_rhf(&ctx, ham, 1, settings, None, None)
            } else {
                scf::run_uhf(&ctx, ham, [1, 0], settings, None, None)
            }
            .unwrap()
        };
        let state = solve(&core);
        let result = cp::run(
            &ctx,
            from_state(&s, &state, closed),
            &interaction,
            &fields,
            None,
            cp::Settings::default(),
        )
        .unwrap();
        for (k, v) in fields.iter().enumerate() {
            for step in [1e-4, 5e-5] {
                let plus = solve(&add(&core, v, step));
                let minus = solve(&add(&core, v, -step));
                for spin in 0..2 {
                    let fd = scale(
                        &add(
                            &plus.channels[spin].density,
                            &minus.channels[spin].density,
                            -1.,
                        ),
                        0.5 / step,
                    );
                    close(&result.densities()[k][spin], &fd, 2e-8);
                    assert!(trace(&result.densities()[k][spin], &s).abs() < 2e-12);
                }
                for (l, other) in fields.iter().enumerate() {
                    let observable = |state: &scf::State| {
                        state
                            .channels
                            .iter()
                            .map(|s| trace(&s.density, other))
                            .sum::<f64>()
                    };
                    let fd = -(observable(&plus) - observable(&minus)) / (2. * step);
                    assert!((result.tensor()[k][l] - fd).abs() < 2e-8);
                }
                let curvature = (plus.energy_total + minus.energy_total - 2. * state.energy_total)
                    / (step * step);
                assert!((curvature + result.tensor()[k][k]).abs() < 2e-6);
            }
        }
    }
}

impl FockResponse<C> for Probe {
    fn response_workspace_bytes(&self) -> Result<u64> {
        Ok(1 << 20)
    }
    fn response(
        &self,
        ctx: &Ctx,
        _: [&Matrix<C>; 2],
        dp: [&Matrix<C>; 2],
    ) -> Result<Contribution<C>> {
        ctx.check_cancelled()?;
        Ok(Contribution::Restricted(Matrix::square(dp[0].rows())))
    }
}

#[test]
fn hybrid_response_captures_exchange_once_and_keeps_actual_provider() {
    let ctx = Ctx::new();
    let (s, core, b) = data();
    let interaction = Factor::new(b, 0.3);
    let kernel = Probe::new(10); // quarter exact exchange, energy-only offset
    let v = two(0.12, -0.09, C::new(0.03, -0.04));
    let solve = |core: &Matrix<C>| {
        scf::run_uhf(
            &ctx,
            ham(&s, core, &interaction),
            [1, 1],
            settings(),
            None,
            Some(&kernel),
        )
        .unwrap()
    };
    let state = solve(&core);
    let before = kernel.exchanges.load(Ordering::Relaxed);
    let response = cp::run(
        &ctx,
        from_state(&s, &state, false),
        &interaction,
        std::slice::from_ref(&v),
        Some(&kernel),
        cp::Settings::default(),
    )
    .unwrap();
    assert_eq!(kernel.exchanges.load(Ordering::Relaxed), before + 1);
    for step in [1e-4, 5e-5] {
        let plus = solve(&add(&core, &v, step));
        let minus = solve(&add(&core, &v, -step));
        for spin in 0..2 {
            let fd = scale(
                &add(
                    &plus.channels[spin].density,
                    &minus.channels[spin].density,
                    -1.,
                ),
                0.5 / step,
            );
            close(&response.densities()[0][spin], &fd, 2e-8);
        }
    }
}

#[test]
fn noncanonical_complex_blocks_and_retained_frames_preserve_response() {
    let ctx = Ctx::new();
    let identity = Matrix::identity(4);
    let mut u = identity.clone();
    for (offset, angle) in [(0, 0.31_f64), (2, -0.27_f64)] {
        let (s, c) = angle.sin_cos();
        u.set(offset, offset, C::real(c));
        u.set(offset + 1, offset + 1, C::real(c));
        u.set(offset, offset + 1, C::new(0., s));
        u.set(offset + 1, offset, C::new(0., s));
    }
    let eps = [-1., -0.7, 0.4, 1.2];
    let mut d = Matrix::square(4);
    for (i, &e) in eps.iter().enumerate() {
        d.set(i, i, C::real(e));
    }
    let f = h::congruence(&ctx, &d, &h::adjoint(&ctx, &u).unwrap()).unwrap();
    let mut v = Matrix::square(4);
    for i in 0..4 {
        for j in 0..i {
            let z = C::new(0.03 * (i + j + 1) as f64, 0.07 * (i - j) as f64);
            v.set(i, j, z);
            v.set(j, i, z.conj());
        }
    }
    let vd = h::congruence(&ctx, &v, &u).unwrap();
    let mut dp = Matrix::square(4);
    for i in 0..2 {
        for a in 2..4 {
            let z = vd.get(a, i).scale(-1. / (eps[a] - eps[i]));
            dp.set(a, i, z);
            dp.set(i, a, z.conj());
        }
    }
    let expected = h::congruence(&ctx, &dp, &h::adjoint(&ctx, &u).unwrap()).unwrap();
    let zero = Factor::new(identity.clone(), 0.);
    let result = cp::run(
        &ctx,
        reference(&identity, [&f, &f], [&identity, &identity], [2, 2], true),
        &zero,
        std::slice::from_ref(&v),
        None,
        cp::Settings::default(),
    )
    .unwrap();
    close(&result.densities()[0][0], &expected, 3e-12);
    // Covariant nonorthogonal/complex-phase basis change, not just orbital phases.
    let factors = [
        C::new(1.1, 0.2),
        C::new(0.8, -0.3),
        C::new(1.3, 0.1),
        C::new(0.9, 0.4),
    ];
    let mut b = Matrix::square(4);
    let mut c = Matrix::square(4);
    for (i, &z) in factors.iter().enumerate() {
        b.set(i, i, z);
        c.set(i, i, z.conj().scale(1. / z.norm_sqr()));
    }
    let metric = h::congruence(&ctx, &identity, &b).unwrap();
    let shifted_f = h::congruence(&ctx, &f, &b).unwrap();
    let shifted_v = h::congruence(&ctx, &v, &b).unwrap();
    let shifted = cp::run(
        &ctx,
        reference(&metric, [&shifted_f, &shifted_f], [&c, &c], [2, 2], true),
        &zero,
        &[shifted_v],
        None,
        cp::Settings::default(),
    )
    .unwrap();
    assert!((shifted.tensor()[0][0] - result.tensor()[0][0]).abs() < 2e-12);
    let rectangular = Matrix::from_col_major(4, 3, u.as_slice()[..12].to_vec()).unwrap();
    // The retained columns are canonical with one virtual: only its row responds.
    let mut dp = Matrix::square(4);
    for i in 0..2 {
        let z = vd.get(2, i).scale(-1. / (eps[2] - eps[i]));
        dp.set(2, i, z);
        dp.set(i, 2, z.conj());
    }
    let expected = h::congruence(&ctx, &dp, &h::adjoint(&ctx, &u).unwrap()).unwrap();
    let retained = cp::run(
        &ctx,
        reference(
            &identity,
            [&f, &f],
            [&rectangular, &rectangular],
            [2, 2],
            true,
        ),
        &zero,
        &[v],
        None,
        cp::Settings::default(),
    )
    .unwrap();
    close(&retained.densities()[0][0], &expected, 3e-12);
}

#[test]
fn complex_response_refuses_invalid_references_callbacks_and_live_failures() {
    let ctx = Ctx::new();
    let s = Matrix::identity(2);
    let f = two(-1., 1., C::ZERO);
    let v = two(0., 0., C::I);
    let r = reference(&s, [&f, &f], [&s, &s], [1, 1], true);
    let zero = Factor::new(s.clone(), 0.);
    for mode in 1..=5 {
        let mut kernel = Kernel::new();
        kernel.mode = mode;
        assert!(
            cp::run(
                &ctx,
                r,
                &zero,
                std::slice::from_ref(&v),
                Some(&kernel),
                cp::Settings::default()
            )
            .is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for mode in [1, 2, 3, 4, 5] {
        let mut provider = Factor::new(s.clone(), 0.);
        provider.mode = mode;
        let local = Ctx::new();
        assert!(
            cp::run(
                &local,
                r,
                &provider,
                std::slice::from_ref(&v),
                None,
                cp::Settings::default()
            )
            .is_err()
        );
        assert_eq!(local.memory().used(), 0);
    }
    for mode in [7, 8] {
        let mut kernel = Kernel::new();
        kernel.mode = mode;
        let local = Ctx::new();
        let e = cp::run(
            &local,
            r,
            &zero,
            std::slice::from_ref(&v),
            Some(&kernel),
            cp::Settings::default(),
        )
        .unwrap_err();
        assert_eq!(
            e.code(),
            if mode == 7 {
                "MEM_EXCEEDED"
            } else {
                "CANCELLED"
            }
        );
        assert_eq!(local.memory().used(), 0);
    }
    let bad = two(1., -1., C::ZERO);
    let nonstationary = two(-1., 1., C::new(0.01, 0.02));
    for r in [
        cp::Reference { overlap: &bad, ..r },
        cp::Reference {
            fock: [&nonstationary; 2],
            ..r
        },
        cp::Reference {
            occupied: [3, 3],
            ..r
        },
        cp::Reference {
            occupied: [1, 0],
            ..r
        },
    ] {
        assert!(
            cp::run(
                &ctx,
                r,
                &zero,
                std::slice::from_ref(&v),
                None,
                cp::Settings::default()
            )
            .is_err()
        );
    }
    assert!(cp::output_bytes(usize::MAX, 1).is_err());
    assert!(cp::workspace_bytes(2, usize::MAX, 0, cp::Settings::default()).is_err());
    assert!(cp::workspace_bytes(2, 1, u64::MAX, cp::Settings::default()).is_err());
}

#[test]
fn complex_response_retains_output_and_callback_funding_and_worker_bits() {
    let s = Matrix::identity(2);
    let f = two(-1., 1., C::ZERO);
    let v = [two(0., 0., C::new(0.3, 0.4))];
    let r = reference(&s, [&f, &f], [&s, &s], [1, 1], true);
    let settings = cp::Settings::default();
    let mut provider = Factor::new(s.clone(), 0.);
    provider.retain = true;
    let mut kernel = Kernel::new();
    kernel.mode = 6;
    let peak = cp::workspace_bytes(2, 1, 1 << 20, settings).unwrap();
    for limit in [0, peak - 1] {
        let ctx = Ctx::new().with_memory_limit(limit);
        assert_eq!(
            cp::run(&ctx, r, &provider, &v, Some(&kernel), settings)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut bits = None;
    for workers in [1, 2, 8] {
        let ctx = Ctx::new().with_memory_limit(peak);
        let occupied = ctx.reserve_memory(1).unwrap();
        assert!(cp::run(&ctx, r, &provider, &v, Some(&kernel), settings).is_err());
        drop(occupied);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let result = pool
            .install(|| cp::run(&ctx, r, &provider, &v, Some(&kernel), settings))
            .unwrap();
        assert_eq!(
            ctx.memory().used(),
            cp::output_bytes(2, 1).unwrap() + 2 * (1 << 20)
        );
        let actual: Vec<_> = result
            .tensor()
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .chain(
                result
                    .densities()
                    .iter()
                    .flatten()
                    .flat_map(Matrix::as_slice)
                    .flat_map(|z| [z.re.to_bits(), z.im.to_bits()]),
            )
            .collect();
        if let Some(expected) = &bits {
            assert_eq!(expected, &actual);
        } else {
            bits = Some(actual);
        }
        drop(result);
        assert_eq!(ctx.memory().used(), 2 * (1 << 20));
        provider.held.lock().unwrap().take();
        kernel.held.lock().unwrap().take();
        assert_eq!(ctx.memory().used(), 0);
    }
}
