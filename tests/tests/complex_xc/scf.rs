use super::*;
use qemicore_scf::{
    finite_basis::complex as driver,
    fock::{Density as ScfDensity, FockContribution},
};
use qemicore_tensor::{
    hermitian,
    mean_field::{SpinPair, TwoElectron},
    operator::OneBody,
};

#[path = "moving.rs"]
mod moving;

struct Zero(usize);
impl Zero {
    fn zero(&self, ctx: &Ctx, p: &Matrix<C>) -> Result<Matrix<C>> {
        hermitian::validate(ctx, p)?;
        assert_eq!(p.rows(), self.0);
        ctx.memory().check((self.0 * self.0 * 16 * 4) as u64)?;
        Ok(Matrix::zeros(self.0, self.0))
    }
}
impl TwoElectron for Zero {
    type Value = C;
    fn build_g(&self, ctx: &Ctx, p: &Matrix<C>) -> Result<Matrix<C>> {
        self.zero(ctx, p)
    }
    fn build_j(&self, ctx: &Ctx, p: &Matrix<C>) -> Result<Matrix<C>> {
        self.zero(ctx, p)
    }
    fn build_jk(&self, ctx: &Ctx, p: &Matrix<C>) -> Result<(Matrix<C>, Matrix<C>)> {
        Ok((self.zero(ctx, p)?, self.zero(ctx, p)?))
    }
    fn build_jk_pair(&self, ctx: &Ctx, a: &Matrix<C>, b: &Matrix<C>) -> Result<SpinPair<C>> {
        Ok((
            self.zero(ctx, a)?,
            self.zero(ctx, a)?,
            self.zero(ctx, b)?,
            self.zero(ctx, b)?,
        ))
    }
    fn build_exchange_general(&self, ctx: &Ctx, p: &Matrix<C>) -> Result<Matrix<C>> {
        self.zero(ctx, p)
    }
}
fn trace(p: &Matrix<C>, h: &Matrix<C>) -> f64 {
    let mut value = C::ZERO;
    for i in 0..p.rows() {
        for j in 0..p.cols() {
            value += p.get(i, j) * h.get(j, i);
        }
    }
    assert!(value.im.abs() < 2e-12);
    value.re
}
fn controls() -> driver::Settings {
    driver::Settings {
        convergence: 1e-11,
        max_iterations: 200,
        damping: 0.1,
        ..Default::default()
    }
}
fn solve(
    ctx: &Ctx,
    s: &Matrix<C>,
    h: &Matrix<C>,
    zero: &Zero,
    xc: &ComplexIntegrator,
    closed: bool,
) -> driver::State {
    let h = driver::Hamiltonian {
        overlap: s,
        core: h,
        interaction: zero,
        constant: Energy::hartree(0.17),
    };
    let settings = driver::Settings {
        contribution_workspace_bytes: xc.workspace_bytes(closed).unwrap(),
        ..controls()
    };
    if closed {
        driver::run_rhf(ctx, h, 1, settings, None, Some(xc)).unwrap()
    } else {
        driver::run_uhf(ctx, h, [1, 0], settings, None, Some(xc)).unwrap()
    }
}

#[test]
fn native_complex_plane_wave_xc_drives_restricted_and_unrestricted_scf() {
    let ctx = Ctx::new();
    let (cell, points, weights) = plane_grid();
    let waves = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(0.8)).unwrap();
    let metric = waves.overlap_operator().matrix(&ctx).unwrap();
    let mut core = waves.kinetic_operator().matrix(&ctx).unwrap();
    let zero = waves.modes().iter().position(|m| *m == [0, 0, 0]).unwrap();
    let x = waves.modes().iter().position(|m| *m == [1, 0, 0]).unwrap();
    core.set(zero, x, C::new(0.02, 0.04));
    core.set(x, zero, core.get(zero, x).conj());
    let interaction = Zero(waves.dimension());
    for functional in [
        Box::new(Polynomial(true)) as Box<dyn Functional>,
        Box::new(Svwn),
        Box::new(Pbe),
        Box::new(Pbe0),
    ] {
        let xc = ComplexIntegrator::new(&ctx, functional, &waves, &points, &weights, 0).unwrap();
        for closed in [true, false] {
            let state = solve(&ctx, &metric, &core, &interaction, &xc, closed);
            let pa = &state.channels[0].density;
            let pb = &state.channels[1].density;
            assert!(pa.get(zero, x).im.abs() > 0.01);
            let value = xc.evaluate(&ctx, pa, pb).unwrap();
            let expected = trace(pa, &core) + trace(pb, &core) + value.energy + 0.17;
            assert!((state.energy_total - expected).abs() < 3e-13);
            assert!((value.electrons - if closed { 2. } else { 1. }).abs() < 2e-12);
            assert!(state.residual < controls().convergence);
            for (channel, v) in state
                .channels
                .iter()
                .zip([value.potential.alpha(), value.potential.beta()])
            {
                for i in 0..core.rows() {
                    for j in 0..core.cols() {
                        assert!(
                            (channel.fock.get(i, j) - core.get(i, j) - v.get(i, j)).abs() < 3e-13
                        );
                    }
                }
            }
            let mut probe = Matrix::zeros(core.rows(), core.cols());
            probe.set(zero, x, C::new(0.03, -0.04));
            probe.set(x, zero, probe.get(zero, x).conj());
            let expected = trace(pa, &probe) + trace(pb, &probe);
            for step in [1e-4, 5e-5] {
                let energy = |t| {
                    let h = Matrix::from_col_major(
                        core.rows(),
                        core.cols(),
                        core.as_slice()
                            .iter()
                            .zip(probe.as_slice())
                            .map(|(&h, &p)| h + p.scale(t))
                            .collect(),
                    )
                    .unwrap();
                    solve(&ctx, &metric, &h, &interaction, &xc, closed).energy_total
                };
                assert!(((energy(step) - energy(-step)) / (2. * step) - expected).abs() < 2e-8);
            }
        }
    }
}

#[test]
fn scalar_typed_complex_contribution_preserves_spin_factors_and_owner_checks() {
    let ctx = Ctx::new();
    let (cell, points, weights) = plane_grid();
    let waves = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(0.8)).unwrap();
    let xc = ComplexIntegrator::new(&ctx, Box::new(Pbe), &waves, &points, &weights, 0).unwrap();
    let mut half = Matrix::zeros(waves.dimension(), waves.dimension());
    half.set(0, 0, C::ONE);
    let total = Matrix::from_col_major(
        half.rows(),
        half.cols(),
        half.as_slice().iter().map(|z| z.scale(2.)).collect(),
    )
    .unwrap();
    let reference = xc.evaluate_closed(&ctx, &half).unwrap();
    let term: &dyn FockContribution<C> = &xc;
    let closed = term
        .evaluate(&ctx, &ScfDensity::Restricted(&total))
        .unwrap();
    let open = term
        .evaluate(
            &ctx,
            &ScfDensity::Unrestricted {
                alpha: &half,
                beta: &half,
            },
        )
        .unwrap();
    assert_eq!(closed.energy.to_bits(), reference.energy.to_bits());
    assert_eq!(closed.energy.to_bits(), open.energy.to_bits());
    assert_eq!(
        closed.fock.as_ref().unwrap().alpha(),
        reference.potential.alpha()
    );
    assert_eq!(
        closed.fock.as_ref().unwrap().alpha(),
        open.fock.as_ref().unwrap().alpha()
    );
    let zero = Ctx::new().with_memory_limit(0);
    assert_eq!(
        term.evaluate(&zero, &ScfDensity::Restricted(&total))
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let other = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(
        term.evaluate(&other, &ScfDensity::Restricted(&total))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn native_complex_sampled_cpks_matches_relaxed_plane_wave_finite_fields() {
    use qemicore_scf::cpks::complex as cp;
    let ctx = Ctx::new();
    let (cell, points, weights) = plane_grid();
    let waves = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(0.8)).unwrap();
    let metric = waves.overlap_operator().matrix(&ctx).unwrap();
    let mut core = waves.kinetic_operator().matrix(&ctx).unwrap();
    let zero = waves.modes().iter().position(|m| *m == [0, 0, 0]).unwrap();
    let x = waves.modes().iter().position(|m| *m == [1, 0, 0]).unwrap();
    core.set(zero, x, C::new(0.02, 0.04));
    core.set(x, zero, core.get(zero, x).conj());
    let interaction = Zero(waves.dimension());
    let fields: Vec<_> = [C::new(0.03, -0.04), C::new(-0.05, 0.02)]
        .map(|z| {
            let mut v = Matrix::square(core.rows());
            v.set(zero, x, z);
            v.set(x, zero, z.conj());
            v
        })
        .into_iter()
        .collect();
    for functional in [
        Box::new(Polynomial(true)) as Box<dyn Functional>,
        Box::new(Svwn),
        Box::new(Pbe),
        Box::new(Pbe0),
    ] {
        let xc = ComplexIntegrator::new(&ctx, functional, &waves, &points, &weights, 0).unwrap();
        for closed in [true, false] {
            let state = solve(&ctx, &metric, &core, &interaction, &xc, closed);
            let reference = cp::Reference {
                overlap: &metric,
                fock: state.channels.each_ref().map(|s| &s.fock),
                coefficients: state.channels.each_ref().map(|s| &s.coefficients),
                occupied: state.channels.each_ref().map(|s| s.occupied),
                restricted: closed,
            };
            let response = cp::run(
                &ctx,
                reference,
                &interaction,
                &fields,
                Some(&xc),
                cp::Settings::default(),
            )
            .unwrap();
            assert!(response.residual() <= qemicore_scf::cpks::TOLERANCE);
            assert!((response.tensor()[0][1] - response.tensor()[1][0]).abs() < 2e-10);
            for (k, field) in fields.iter().enumerate() {
                for step in [1e-4, 5e-5] {
                    let displaced = |t| {
                        let h = Matrix::from_col_major(
                            core.rows(),
                            core.cols(),
                            core.as_slice()
                                .iter()
                                .zip(field.as_slice())
                                .map(|(&h, &v)| h + v.scale(t))
                                .collect(),
                        )
                        .unwrap();
                        solve(&ctx, &metric, &h, &interaction, &xc, closed)
                    };
                    let plus = displaced(step);
                    let minus = displaced(-step);
                    for spin in 0..2 {
                        for ((&p, &m), &a) in plus.channels[spin]
                            .density
                            .as_slice()
                            .iter()
                            .zip(minus.channels[spin].density.as_slice())
                            .zip(response.densities()[k][spin].as_slice())
                        {
                            assert!(((p - m).scale(0.5 / step) - a).abs() < 2e-7);
                        }
                    }
                    for (l, observable) in fields.iter().enumerate() {
                        let expectation = |state: &driver::State| {
                            state
                                .channels
                                .iter()
                                .map(|s| trace(&s.density, observable))
                                .sum::<f64>()
                        };
                        let fd = -(expectation(&plus) - expectation(&minus)) / (2. * step);
                        assert!((fd - response.tensor()[k][l]).abs() < 2e-8);
                    }
                }
            }
        }
    }
}
