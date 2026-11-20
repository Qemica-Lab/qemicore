use super::*;
use qemicore_scf::{
    cpks::operators,
    finite_basis::{Hamiltonian, contributed},
};

fn controls(xc: &Integrator) -> contributed::Settings {
    let mut settings = contributed::Settings {
        contribution_workspace_bytes: xc.workspace_bytes(false).unwrap(),
        ..Default::default()
    };
    settings.scf.convergence = 1e-12;
    settings.scf.max_iterations = 200;
    settings
}
fn fixture() -> (
    Matrix<f64>,
    Matrix<f64>,
    [Matrix<f64>; 1],
    qemicore_ints::Repulsion,
) {
    (
        Matrix::from_col_major(2, 2, vec![2., 0., 0., 2. / 3.]).unwrap(),
        Matrix::from_col_major(2, 2, vec![-4., 0., 0., 2.]).unwrap(),
        [Matrix::from_col_major(2, 2, vec![0.1, 0.3, 0.3, -0.2]).unwrap()],
        qemicore_ints::Repulsion::Dense(vec![0.; 16]),
    )
}

#[test]
fn supplied_sampled_rks_response_matches_relaxed_finite_field_derivatives() {
    let ctx = Ctx::new();
    let (s, h, v, eri) = fixture();
    for gga in [false, true] {
        let xc = make(&ctx, gga);
        let settings = controls(&xc);
        let ham = Hamiltonian {
            overlap: &s,
            core: &h,
            interaction: &eri,
            constant: Energy::hartree(0.),
        };
        let r = contributed::run_rhf(&ctx, ham, 1, settings, None, &xc)
            .unwrap()
            .scf;
        let half = r.density.axpy(-0.5, &r.density).unwrap();
        let term = xc.evaluate_closed(&ctx, &half).unwrap();
        let f = h.axpy(1., term.potential.alpha()).unwrap();
        let response = operators::solve_rks(
            &ctx,
            &f,
            &r.coefficients,
            1,
            operators::Interaction {
                operator: &eri,
                extra_workspace_bytes: 0,
            },
            &v,
            &xc,
        )
        .unwrap();
        assert!(response.residual <= qemicore_scf::cpks::TOLERANCE);
        let native =
            qemicore_scf::cpks::solve_rks(&ctx, &f, &r.coefficients, 1, &eri, &v, &xc).unwrap();
        assert_eq!(response.tensor, native.tensor);
        assert_eq!(response.iterations, native.iterations);
        for step in [1e-3, 5e-4] {
            let moment = |lambda: f64| {
                let shifted = h.axpy(lambda, &v[0]).unwrap();
                let state = contributed::run_rhf(
                    &ctx,
                    Hamiltonian {
                        core: &shifted,
                        ..ham
                    },
                    1,
                    settings,
                    Some(&r.coefficients),
                    &xc,
                )
                .unwrap()
                .scf;
                trace(&state.density, &v[0])
            };
            let expected = -(moment(step) - moment(-step)) / (2. * step);
            assert!(
                (response.tensor[0][0] - expected).abs() < 3e-8,
                "{} vs {expected}",
                response.tensor[0][0]
            );
        }
    }
}

#[test]
fn supplied_sampled_uks_response_matches_empty_and_equal_spin_finite_fields() {
    let ctx = Ctx::new();
    let (s, h, v, eri) = fixture();
    for gga in [false, true] {
        for beta in [0, 1] {
            let xc = make(&ctx, gga);
            let settings = controls(&xc);
            let occupation = qemicore_mol::Occupation { alpha: 1, beta };
            let ham = Hamiltonian {
                overlap: &s,
                core: &h,
                interaction: &eri,
                constant: Energy::hartree(0.),
            };
            let r = contributed::run_uhf(&ctx, ham, occupation, settings, None, &xc)
                .unwrap()
                .scf;
            let term = xc
                .evaluate(&ctx, &r.alpha.density, &r.beta.density)
                .unwrap();
            let fa = h.axpy(1., term.potential.alpha()).unwrap();
            let fb = h.axpy(1., term.potential.beta()).unwrap();
            let response = operators::solve_uks(
                &ctx,
                [&fa, &fb],
                [&r.alpha.coefficients, &r.beta.coefficients],
                [1, beta],
                operators::Interaction {
                    operator: &eri,
                    extra_workspace_bytes: 0,
                },
                &v,
                &xc,
            )
            .unwrap();
            assert!(response.residual <= qemicore_scf::cpks::TOLERANCE);
            for step in [1e-3, 5e-4] {
                let moment = |lambda: f64| {
                    let shifted = h.axpy(lambda, &v[0]).unwrap();
                    let state = contributed::run_uhf(
                        &ctx,
                        Hamiltonian {
                            core: &shifted,
                            ..ham
                        },
                        occupation,
                        settings,
                        Some([&r.alpha.coefficients, &r.beta.coefficients]),
                        &xc,
                    )
                    .unwrap()
                    .scf;
                    trace(&state.alpha.density, &v[0]) + trace(&state.beta.density, &v[0])
                };
                let expected = -(moment(step) - moment(-step)) / (2. * step);
                assert!(
                    (response.tensor[0][0] - expected).abs() < 3e-8,
                    "{} vs {expected}",
                    response.tensor[0][0]
                );
            }
        }
    }
}
