use super::*;
use crate::cpks::directional::{solve_rks, solve_uks};
use crate::driver::density_from_coefficients;
use qemicore_ints::{Repulsion, eri_index};

// The per-direction suite's fixture: a 4-function UKS reference with a
// nonlinear, nonreciprocal (nonsymmetric) test kernel and a moving metric.
#[path = "../tests/fixture.rs"]
#[allow(
    dead_code,
    clippy::duplicate_mod,
    reason = "the per-direction suite's fixture, shared by path; this suite uses part of it"
)]
mod fixture;
use fixture::{Fixture, Kernel, near, symmetric};

fn monitor() -> impl FnMut(&Setup<'_>, &Progress<'_>) -> Result<bool> {
    |_, _| Ok(false)
}

const CONTROLS: Controls = Controls {
    tolerance: 1e-11,
    max_rounds: 50,
};

#[test]
fn block_uks_matches_per_direction_gmres_for_a_nonsymmetric_kernel() {
    let ctx = Ctx::new();
    for kernel in [Kernel::default(), Kernel::hf()] {
        let fixture = Fixture::new(kernel);
        let overlaps = [fixture.ds.clone(), symmetric(4, -0.07), symmetric(4, 0.02)];
        let explicit: Vec<[Matrix<f64>; 2]> = (0..3)
            .map(|k| {
                let scale = [1.0, -0.6, 0.3][k];
                [
                    fixture.df[0].axpy(scale - 1.0, &fixture.df[0]).unwrap(),
                    fixture.df[1].axpy(scale - 1.0, &fixture.df[1]).unwrap(),
                ]
            })
            .collect();
        let perturbations: Vec<Perturbation<'_>> = overlaps
            .iter()
            .zip(&explicit)
            .map(|(s, f)| Perturbation {
                overlap: s,
                fock_explicit: f.each_ref(),
            })
            .collect();
        let hf = fixture.kernel.coupling == [[0.0; 2]; 2];
        let kernel: Option<&dyn FockResponse> = if hf { None } else { Some(&fixture.kernel) };
        let block = solve_block(
            &ctx,
            fixture.reference(),
            &perturbations,
            kernel,
            false,
            CONTROLS,
            &mut monitor(),
        )
        .unwrap();
        for (p, got) in perturbations.iter().zip(&block.responses) {
            let want = solve_uks(&ctx, fixture.reference(), *p, &fixture.kernel).unwrap();
            for s in 0..2 {
                near(&got.spin[s].density, &want.spin[s].density, 1e-8);
                near(&got.spin[s].mo_fock, &want.spin[s].mo_fock, 1e-8);
                near(&got.spin[s].fock, &want.spin[s].fock, 1e-8);
            }
        }
        // Builds: right-hand sides, solve products and finishing.
        assert_eq!(
            block.response_builds,
            block.solution.products + 2 * perturbations.len()
        );
    }
}

#[test]
fn block_rks_shares_one_rotation_like_the_restricted_solver() {
    let ctx = Ctx::new();
    let c = Matrix::identity(2);
    let f = fixture::diagonal(&[-1.0, 2.0]);
    let ds = symmetric(2, 0.1);
    let dv = symmetric(2, -0.2);
    let eri = Repulsion::Dense(vec![0.0; 16]);
    let kernel = Kernel {
        coupling: [[0.4, 0.7], [-0.1, 0.6]],
        quadratic: 0.0,
        exchange: 0.0,
    };
    let reference = Reference {
        overlap: &c,
        fock: [&f; 2],
        coefficients: [&c; 2],
        occupied: [1; 2],
        repulsion: &eri,
    };
    let block = solve_block(
        &ctx,
        reference,
        &[Perturbation {
            overlap: &ds,
            fock_explicit: [&dv; 2],
        }],
        Some(&kernel),
        true,
        CONTROLS,
        &mut monitor(),
    )
    .unwrap();
    let want = solve_rks(
        &ctx,
        hf::Reference {
            overlap: &c,
            fock: &f,
            coefficients: &c,
            occupied: 1,
            repulsion: &eri,
        },
        hf::Perturbation {
            overlap: &ds,
            fock_explicit: &dv,
        },
        &kernel,
    )
    .unwrap();
    for s in 0..2 {
        near(
            &block.responses[0].spin[s].density,
            &want.spin[s].density,
            1e-10,
        );
        near(
            &block.responses[0].spin[s].mo_fock,
            &want.spin[s].mo_fock,
            1e-10,
        );
    }
    assert_eq!(block.solution.solutions[0].len(), 1);
}
