//! Actual native functional callbacks: AO scaling covariance and static limits.
use super::*;
use qemicore_scf::{cphf::directional as hf, fock::FockResponse};
use qemicore_tensor::mean_field::TwoElectron;

fn near(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    let defect = a.axpy(-1.0, b).unwrap().max_abs();
    assert!(
        defect < tolerance,
        "matrix defect {defect}, gate {tolerance}"
    );
}

fn solve<'ctx>(
    ctx: &'ctx Ctx,
    prep: &driver::Prepared,
    xc: &XcContribution,
    reference: &Reference,
    fock: &[Matrix<f64>; 2],
    derivative: (&Matrix<f64>, [&Matrix<f64>; 2]),
    open: bool,
) -> Result<cpks::directional::Response<'ctx>> {
    if open {
        cpks::directional::solve_uks(
            ctx,
            cpks::directional::Reference {
                overlap: &prep.overlap,
                fock: fock.each_ref(),
                coefficients: reference.coefficients.each_ref(),
                occupied: reference.occupied,
                repulsion: &prep.eri,
            },
            cpks::directional::Perturbation {
                overlap: derivative.0,
                fock_explicit: derivative.1,
            },
            xc,
        )
    } else {
        cpks::directional::solve_rks(
            ctx,
            hf::Reference {
                overlap: &prep.overlap,
                fock: &fock[0],
                coefficients: &reference.coefficients[0],
                occupied: reference.occupied[0],
                repulsion: &prep.eri,
            },
            hf::Perturbation {
                overlap: derivative.0,
                fock_explicit: derivative.1[0],
            },
            xc,
        )
    }
}

pub(super) fn check(
    ctx: &Ctx,
    prep: &driver::Prepared,
    xc: &XcContribution,
    reference: &Reference,
    fock: &[Matrix<f64>; 2],
    operators: &[Matrix<f64>],
    static_result: (&cpks::Response, bool),
) -> Result<()> {
    let (static_response, open) = static_result;
    let n = prep.overlap.rows();
    let p: [Matrix<f64>; 2] = std::array::from_fn(|s| {
        driver::density_from_coefficients(&reference.coefficients[s], reference.occupied[s], n, 1.0)
    });
    let total = p[0].axpy(1.0, &p[1])?;
    let interaction = if open {
        prep.eri.linearized(ctx, &p.each_ref())?
    } else {
        prep.eri.linearized(ctx, &[&total])?
    };
    let (ja, ka, jb, kb) = interaction.build_jk_pair(ctx, &p[0], &p[1])?;
    let j = ja.axpy(1.0, &jb)?;
    let dg = [
        j.axpy(-xc.exact_exchange(), &ka)?,
        j.axpy(-xc.exact_exchange(), &kb)?,
    ];
    let kernel_p = FockResponse::response(xc, ctx, p.each_ref(), p.each_ref())?;
    // Uniform AO scaling chi(t)=(1+t)chi is an exactly known moving metric:
    // S'=2S, P'=-2P, F'=2F, C'=-C. At fixed P the Fock derivative is
    // B=2F+2G(P)+2K_xc(P), including explicit basis dependence of the XC map.
    let ds = prep.overlap.axpy(1.0, &prep.overlap)?;
    let df = [
        fock[0]
            .axpy(1.0, &fock[0])?
            .axpy(2.0, &dg[0])?
            .axpy(2.0, kernel_p.alpha())?,
        fock[1]
            .axpy(1.0, &fock[1])?
            .axpy(2.0, &dg[1])?
            .axpy(2.0, kernel_p.beta())?,
    ];
    let r =
        solve(ctx, prep, xc, reference, fock, (&ds, df.each_ref()), open).unwrap_or_else(|error| {
            panic!(
                "AO-scaling response {} open={open}, direct={}, fitted={}: {error}",
                xc.name(),
                prep.eri.is_direct(),
                prep.eri.is_fitted()
            )
        });
    for (s, ch) in r.spin.iter().enumerate() {
        near(&ch.density, &p[s].axpy(-3.0, &p[s])?, 2e-7);
        near(
            &ch.coefficients,
            &reference.coefficients[s].axpy(-2.0, &reference.coefficients[s])?,
            2e-7,
        );
        near(&ch.fock, &fock[s].axpy(1.0, &fock[s])?, 2e-7);
        near(&ch.mo_fock, &Matrix::square(n), 2e-7);
    }
    drop(r);
    // The zero-metric electric perturbation must reproduce the independent
    // static-response interface, whose full tensor is checked against SCF fields.
    let zero = Matrix::square(n);
    for scale in [1.0, 1e-16, -0.4] {
        let operator = qemicore_scf::soscf::scaled(&operators[2], scale);
        let r = solve(
            ctx,
            prep,
            xc,
            reference,
            fock,
            (&zero, [&operator; 2]),
            open,
        )
        .unwrap_or_else(|error| panic!("fixed-metric response {} open={open}: {error}", xc.name()));
        let dp = r.spin[0].density.axpy(1.0, &r.spin[1].density)?;
        for (axis, v) in operators.iter().enumerate() {
            let observable = -driver::trace_product(&dp, v) / scale;
            let expected = static_response.tensor[2][axis];
            assert!(
                (observable - expected).abs() < 2e-7 + 1e-8 * expected.abs(),
                "{}: {observable} != {expected}",
                xc.name()
            );
        }
    }
    Ok(())
}
