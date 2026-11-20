use super::{
    BasisSet, Ctx, Matrix, Molecule, NuclearContribution, REFERENCE_BYTES, Reference, Reservation,
    Result, Settings, Site, Spin, analytic, invalid, work_plan,
};
use crate::{driver, finite_basis::contributed::adapter, fock::Density};

impl<'a, C: NuclearContribution> Reference<'a, C> {
    /// Converge once on the immutable finest model mesh and retain the actual
    /// contribution. Uses native core guesses, dense unscreened integrals and
    /// physical unshifted Focks; fixed occupations/full rank/smooth roots only.
    /// # Errors
    /// Refuses domain/admission, radial/SCF, reconstruction/frame, callback and
    /// cancellation failures. No partially initialized reference is returned.
    pub fn new(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        sites: &'a [Site<'a>],
        settings: Settings,
        spin: Spin,
        contribution: C,
    ) -> Result<Self> {
        let plan = work_plan(
            ctx,
            mol,
            basis,
            sites,
            settings,
            spin,
            contribution.response_workspace_bytes()?,
        )?;
        ctx.memory().check(plan.construction_bytes)?;
        let memory = Reservation::new(ctx, REFERENCE_BYTES)?;
        let first = analytic::extended::directional_terms_on_finest_mesh(
            ctx,
            mol,
            basis,
            sites,
            &vec![[0.; 3]; mol.len()],
            settings.ks.model.envelope,
            analytic::DirectionalSettings {
                value: settings.ks.model.radial(),
                derivative_tolerance: settings.derivative_tolerance,
            },
        )?;
        let model = analytic::Terms {
            hamiltonian: first.hamiltonian.hamiltonian,
            refinement: first
                .refinement
                .into_iter()
                .map(|mut r| {
                    r.derivative = None;
                    r
                })
                .collect(),
        };
        let state = super::super::solve(
            ctx,
            mol,
            basis,
            sites,
            settings.ks,
            spin,
            &contribution,
            Some(model),
            true,
        )?;
        let work = ctx
            .child("model-ks-response/reference")
            .reserve_memory(plan.construction_scratch_bytes)?;
        let prep = driver::prepare_model_unscreened(
            &work,
            mol,
            basis,
            super::super::super::scf_settings(settings.ks.model.scf),
            &state.model().hamiltonian,
        )?;
        if prep.x.cols() != basis.n_functions() {
            return Err(invalid("KS response requires full overlap rank"));
        }
        let term = adapter::Checked::new(
            &contribution,
            ctx.child("model-ks-response/value")
                .reserve_memory(plan.native.ks.contribution_bytes)?,
            state.contribution(),
            basis.n_functions(),
            spin == Spin::Restricted,
        );
        let fock = physical_fock(&work, &prep, &state, &term)?;
        validate(&work, &state, &prep.overlap, &fock)?;
        let p = [&state.alpha().density, &state.beta().density];
        let weighted = p[0]
            .matmul(&fock[0])?
            .matmul(p[0])?
            .axpy(1., &p[1].matmul(&fock[1])?.matmul(p[1])?)?;
        if !weighted.all_finite() {
            return Err(invalid("nonfinite physical Pulay multiplier"));
        }
        drop(term);
        ctx.check_cancelled()?;
        Ok(Self {
            ctx,
            mol,
            basis,
            sites,
            settings,
            plan,
            contribution,
            state,
            overlap: prep.overlap,
            core: prep.h_core,
            fock,
            weighted,
            eri: prep.eri,
            _memory: memory,
        })
    }
}

fn physical_fock(
    ctx: &Ctx,
    prep: &driver::Prepared,
    state: &super::super::KohnSham<'_>,
    term: &dyn crate::fock::FockContribution,
) -> Result<[Matrix<f64>; 2]> {
    let p = [&state.alpha().density, &state.beta().density];
    let (ja, ka, jb, kb) = prep.eri.build_jk_pair(ctx, p[0], p[1])?;
    let common = prep.h_core.axpy(1., &ja)?.axpy(1., &jb)?;
    let exchange = state.contribution().exact_exchange;
    let mut fock = [common.axpy(-exchange, &ka)?, common.axpy(-exchange, &kb)?];
    let trace = driver::trace_product;
    let mut energy = prep.e_nuclear;
    for s in 0..2 {
        energy += 0.5 * (trace(p[s], &prep.h_core) + trace(p[s], &fock[s]));
    }
    let value = term.evaluate(
        ctx,
        &Density::Unrestricted {
            alpha: p[0],
            beta: p[1],
        },
    )?;
    energy += value.energy;
    if let Some(v) = value.fock {
        for (s, v) in [v.alpha(), v.beta()].into_iter().enumerate() {
            fock[s] = fock[s].axpy(1., v)?;
        }
    }
    if !energy.is_finite() || (energy - state.energy_total()).abs() > 1e-8 {
        return Err(invalid("inconsistent reconstructed KS energy"));
    }
    if state.spin() == Spin::Restricted && fock[0].axpy(-1., &fock[1])?.max_abs() > 2e-12 {
        return Err(invalid("restricted KS requires equal physical spin Focks"));
    }
    Ok(fock)
}

fn validate(
    ctx: &Ctx,
    state: &super::super::KohnSham<'_>,
    overlap: &Matrix<f64>,
    fock: &[Matrix<f64>; 2],
) -> Result<()> {
    let n = overlap.rows();
    for (s, ch) in [state.alpha(), state.beta()].into_iter().enumerate() {
        let c = &ch.coefficients;
        let metric = c.transpose().matmul(overlap)?.matmul(c)?;
        let rebuilt = driver::density_from_coefficients(c, ch.n_occupied, n, 1.);
        if c.rows() != n
            || c.cols() != n
            || !metric.all_finite()
            || !rebuilt.all_finite()
            || metric.axpy(-1., &Matrix::identity(n))?.max_abs() > 1e-8
            || rebuilt.axpy(-1., &ch.density)?.max_abs() > 1e-7 * ch.density.max_abs().max(1.)
            || driver::commutator_error(&fock[s], &ch.density, overlap)?.max_abs() > 2e-8
        {
            return Err(invalid("inconsistent KS occupied frame or stationarity"));
        }
        crate::cphf::directional::symmetric(ctx, &fock[s], n)?;
    }
    Ok(())
}
