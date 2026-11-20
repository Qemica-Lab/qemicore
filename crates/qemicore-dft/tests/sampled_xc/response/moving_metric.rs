//! Rebuild an actual sampled basis, overlap and core at each displacement.
use super::*;
use qemicore_ints::Repulsion;
use qemicore_scf::{
    cpks::directional::operators,
    finite_basis::{Hamiltonian, contributed},
};

struct ScaledPolynomial([f64; 2]);
impl Basis for ScaledPolynomial {
    type Value = f64;
    fn dimension(&self) -> usize {
        2
    }
    fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        ctx.check_cancelled()?;
        content_hash(&self.0, "test-scaled-polynomial/1")
    }
    fn evaluate_point(
        &self,
        ctx: &Ctx,
        p: [Length; 3],
        values: &mut [f64],
        gradients: Option<&mut [f64]>,
    ) -> Result<()> {
        ctx.check_cancelled()?;
        values[0] = self.0[0];
        values[1] = self.0[1] * p[0].as_bohr();
        if let Some(g) = gradients {
            g.fill(0.);
            g[3] = self.0[1];
        }
        Ok(())
    }
}
fn sampled(ctx: &Ctx, gga: bool, t: f64) -> Integrator {
    let (points, weights) = grid(5);
    Integrator::new(
        ctx,
        Box::new(FunctionalPolynomial(gga)),
        &ScaledPolynomial([1. + 0.2 * t, 1. - 0.3 * t]),
        &points,
        &weights,
        0,
    )
    .unwrap()
}
fn diagonal(a: f64, b: f64) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, vec![a, 0., 0., b]).unwrap()
}
struct State {
    c: [Matrix<f64>; 2],
    p: [Matrix<f64>; 2],
    f: [Matrix<f64>; 2],
}
fn state(
    ctx: &Ctx,
    ham: Hamiltonian<'_>,
    xc: &Integrator,
    beta: usize,
    restricted: bool,
    guess: Option<[&Matrix<f64>; 2]>,
) -> State {
    let mut settings = contributed::Settings {
        contribution_workspace_bytes: xc.workspace_bytes(false).unwrap(),
        ..Default::default()
    };
    settings.scf.convergence = 1e-12;
    settings.scf.max_iterations = 200;
    let (c, p) = if restricted {
        let r = contributed::run_rhf(ctx, ham, 1, settings, guess.map(|c| c[0]), xc)
            .unwrap()
            .scf;
        let half = r.density.axpy(-0.5, &r.density).unwrap();
        (
            [r.coefficients.clone(), r.coefficients],
            [half.clone(), half],
        )
    } else {
        let r = contributed::run_uhf(
            ctx,
            ham,
            qemicore_mol::Occupation { alpha: 1, beta },
            settings,
            guess,
            xc,
        )
        .unwrap()
        .scf;
        (
            [r.alpha.coefficients, r.beta.coefficients],
            [r.alpha.density, r.beta.density],
        )
    };
    let v = xc.evaluate(ctx, &p[0], &p[1]).unwrap();
    State {
        c,
        p,
        f: [
            ham.core.axpy(1., v.potential.alpha()).unwrap(),
            ham.core.axpy(1., v.potential.beta()).unwrap(),
        ],
    }
}
fn near(a: &Matrix<f64>, b: &Matrix<f64>, tol: f64) {
    let error = a.axpy(-1., b).unwrap().max_abs();
    assert!(error < tol, "error {error}, tolerance {tol}");
}
fn response<'ctx>(
    ctx: &'ctx Ctx,
    reference: operators::Reference<'_>,
    perturbation: operators::Perturbation<'_>,
    xc: &Integrator,
    restricted: bool,
) -> operators::Response<'ctx> {
    if restricted {
        operators::solve_rks(
            ctx,
            operators::RestrictedReference {
                overlap: reference.overlap,
                fock: reference.fock[0],
                coefficients: reference.coefficients[0],
                occupied: reference.occupied[0],
                interaction: reference.interaction,
            },
            operators::RestrictedPerturbation {
                overlap: perturbation.overlap,
                fock_explicit: perturbation.fock_explicit[0],
            },
            xc,
        )
        .unwrap()
    } else {
        operators::solve_uks(ctx, reference, perturbation, xc).unwrap()
    }
}
fn transport(d: &Matrix<f64>, m: &Matrix<f64>) -> Matrix<f64> {
    d.matmul(m)
        .unwrap()
        .axpy(1., &m.matmul(d).unwrap())
        .unwrap()
}
fn explicit(
    ctx: &Ctx,
    base: &State,
    xc: &Integrator,
    d: &Matrix<f64>,
    dh: &Matrix<f64>,
) -> [Matrix<f64>; 2] {
    let potential = xc.evaluate(ctx, &base.p[0], &base.p[1]).unwrap();
    // Changing samples induce D P + P D at fixed AO coefficients, and both
    // outer potential factors also change. Relaxed density is not included.
    let dp = base.p.each_ref().map(|p| transport(d, p));
    let dv = xc.response(ctx, base.p.each_ref(), dp.each_ref()).unwrap();
    let expected: [Matrix<f64>; 2] = std::array::from_fn(|spin| {
        let potential = if spin == 0 {
            potential.potential.alpha()
        } else {
            potential.potential.beta()
        };
        let delta = if spin == 0 { dv.alpha() } else { dv.beta() };
        dh.axpy(1., &transport(d, potential))
            .unwrap()
            .axpy(1., delta)
            .unwrap()
    });
    let (points, _) = grid(5);
    let values: Vec<f64> = points
        .iter()
        .flat_map(|p| [0.2, -0.3 * p[0].as_bohr()])
        .collect();
    let gradients: Vec<f64> = points
        .iter()
        .flat_map(|_| [0., 0., 0., -0.3, 0., 0.])
        .collect();
    let weights = vec![0.; points.len()];
    let explicit = xc
        .directional_response(
            ctx,
            base.p.each_ref(),
            sampled::directional::Direction {
                values: &values,
                gradients: Some(&gradients),
                weights: &weights,
            },
        )
        .unwrap();
    let actual =
        [explicit.potential.alpha(), explicit.potential.beta()].map(|p| dh.axpy(1., p).unwrap());
    for spin in 0..2 {
        near(&actual[spin], &expected[spin], 2e-12);
    }
    actual
}
fn verify(restricted: bool, beta: usize) {
    let ctx = Ctx::new();
    let s = diagonal(2., 2. / 3.);
    let h = diagonal(-4., 2.);
    let v = Matrix::from_col_major(2, 2, vec![0.1, 0.3, 0.3, -0.2]).unwrap();
    let d = diagonal(0.2, -0.3);
    let eri = Repulsion::Dense(vec![0.; 16]);
    let ham = Hamiltonian {
        overlap: &s,
        core: &h,
        interaction: &eri,
        constant: Energy::hartree(0.),
    };
    let ds = transport(&d, &s);
    for gga in [false, true] {
        let xc = sampled(&ctx, gga, 0.);
        let base = state(&ctx, ham, &xc, beta, restricted, None);
        let dh = transport(&d, &h).axpy(1., &v).unwrap();
        let df = explicit(&ctx, &base, &xc, &d, &dh);
        let interaction = operators::Interaction {
            operator: &eri,
            extra_workspace_bytes: 0,
        };
        let response = response(
            &ctx,
            operators::Reference {
                overlap: &s,
                fock: base.f.each_ref(),
                coefficients: base.c.each_ref(),
                occupied: [1, beta],
                interaction,
            },
            operators::Perturbation {
                overlap: &ds,
                fock_explicit: df.each_ref(),
            },
            &xc,
            restricted,
        );
        assert!(response.residual <= qemicore_scf::cpks::TOLERANCE);
        for (spin, channel) in response.spin.iter().enumerate() {
            assert!((trace(&channel.density, &s) + trace(&base.p[spin], &ds)).abs() < 2e-11);
        }
        for step in [1e-4, 5e-5] {
            let displaced = |t: f64| {
                let a = diagonal(1. + 0.2 * t, 1. - 0.3 * t);
                let inverse = diagonal(1. / (1. + 0.2 * t), 1. / (1. - 0.3 * t));
                let overlap = a.matmul(&s).unwrap().matmul(&a).unwrap();
                let core = a
                    .matmul(&h.axpy(t, &v).unwrap())
                    .unwrap()
                    .matmul(&a)
                    .unwrap();
                let xc = sampled(&ctx, gga, t);
                let guess = base.c.each_ref().map(|c| inverse.matmul(c).unwrap());
                state(
                    &ctx,
                    Hamiltonian {
                        overlap: &overlap,
                        core: &core,
                        ..ham
                    },
                    &xc,
                    beta,
                    restricted,
                    Some(guess.each_ref()),
                )
            };
            let plus = displaced(step);
            let minus = displaced(-step);
            for spin in 0..2 {
                let difference = |a: &Matrix<f64>, b: &Matrix<f64>| {
                    let m = a.axpy(-1., b).unwrap();
                    Matrix::from_col_major(
                        2,
                        2,
                        m.as_slice().iter().map(|x| x / (2. * step)).collect(),
                    )
                    .unwrap()
                };
                near(
                    &response.spin[spin].density,
                    &difference(&plus.p[spin], &minus.p[spin]),
                    3e-7,
                );
                near(
                    &response.spin[spin].fock,
                    &difference(&plus.f[spin], &minus.f[spin]),
                    3e-7,
                );
            }
        }
    }
}

#[test]
fn moving_sampled_rks_basis_and_hamiltonian_match_reconverged_displacements() {
    verify(true, 1);
}
#[test]
fn moving_sampled_uks_basis_and_hamiltonian_match_reconverged_displacements() {
    for beta in [0, 1] {
        verify(false, beta);
    }
}
