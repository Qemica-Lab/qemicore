use super::{
    BasisSet, Ctx, Matrix, Molecule, REFERENCE_BYTES, Reference, Repulsion, Reservation, Result,
    Settings, Site, analytic, invalid, scf_settings, work_plan,
};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_tensor::linalg;

impl<'a> Reference<'a> {
    /// Converge one restricted valence reference on the native fixed finest mesh.
    /// Uses [`scf_settings`], with physical atoms/core bookkeeping unchanged.
    /// Construction scratch is parent-funded; retained storage refunds on drop.
    /// Smooth fixed-rank/occupation roots are assumed, not stability certified.
    ///
    /// # Errors
    /// Inherits [`work_plan`], radial/SCF convergence and cancellation failures.
    /// Refuses projected rank, inconsistent occupied frames or energy reconstruction.
    #[allow(clippy::too_many_lines)]
    pub fn new(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        basis: &'a BasisSet,
        sites: &'a [Site<'a>],
        settings: Settings,
    ) -> Result<Self> {
        let plan = work_plan(ctx, mol, basis, sites, settings)?;
        ctx.memory().check(plan.construction_bytes)?;
        let memory = Reservation::new(ctx, REFERENCE_BYTES)?;
        let first = analytic::extended::directional_terms_on_finest_mesh(
            ctx,
            mol,
            basis,
            sites,
            &vec![[0.; 3]; mol.len()],
            settings.envelope,
            settings.radial,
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
        let work = ctx
            .child("model-rhf-response/reference")
            .reserve_memory(plan.construction_scratch_bytes)?;
        let controls = scf_settings();
        let n = basis.n_functions();
        let overlap = MdEngine.one_electron(
            &work,
            mol,
            basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )?;
        let core = MdEngine
            .one_electron(
                &work,
                mol,
                basis,
                OneElectronOperator::Kinetic,
                Derivative::Value,
            )?
            .axpy(1., &model.hamiltonian.attraction)?;
        let x = linalg::sqrt_inv_sym(&work, &overlap, controls.linear_dependency_threshold)?;
        if x.cols() != n {
            return Err(invalid(
                "restricted model response requires full overlap rank",
            ));
        }
        let eri = Repulsion::Dense(MdEngine.eri_dense(
            &work,
            basis,
            Screening { threshold: 0. },
            Derivative::Value,
        )?);
        let (_, c) = crate::driver::diagonalize(&work, &core, &x)?;
        let occupied = model.hamiltonian.occupation.alpha;
        let density = crate::driver::density_from_coefficients(&c, occupied, n, 2.);
        let prep = crate::driver::Prepared {
            overlap: overlap.clone(),
            h_core: core.clone(),
            x,
            eri,
            fitting: None,
            fit_root: None,
            e_nuclear: model.hamiltonian.nuclear_repulsion,
            nbf: n,
        };
        let mut state = crate::rhf::iterate(&work, prep, density, occupied, controls, None)?;
        crate::model::honest_budget(&mut state.budget);
        let eri = Repulsion::from(
            state
                .eri
                .take()
                .ok_or_else(|| invalid("restricted model reference omitted its integrals"))?,
        );
        let fock = core.axpy(1., &eri.build_g(&work, &state.density)?)?;
        validate_frame(&work, &state, &overlap, &fock, &eri)?;
        let weighted =
            crate::soscf::scaled(&state.density.matmul(&fock)?.matmul(&state.density)?, 0.5);
        let trace = crate::driver::trace_product;
        let reconstructed = model.hamiltonian.nuclear_repulsion
            + 0.5 * (trace(&state.density, &core) + trace(&state.density, &fock));
        if !weighted.all_finite()
            || !reconstructed.is_finite()
            || (reconstructed - state.energy_total).abs() > 1e-8
        {
            return Err(invalid(
                "inconsistent restricted model energy or physical Pulay multiplier",
            ));
        }
        ctx.check_cancelled()?;
        Ok(Self {
            ctx,
            mol,
            basis,
            sites,
            settings,
            plan,
            state: crate::rhf::analytic_model::ModelRhfResult { scf: state, model },
            overlap,
            core,
            fock,
            weighted,
            eri,
            _memory: memory,
        })
    }
}

fn validate_frame(
    ctx: &Ctx,
    state: &crate::rhf::RhfResult,
    s: &Matrix<f64>,
    f: &Matrix<f64>,
    eri: &Repulsion,
) -> Result<()> {
    let n = s.rows();
    let c = &state.coefficients;
    let metric = c.transpose().matmul(s)?.matmul(c)?;
    if c.rows() != n
        || c.cols() != n
        || !metric.all_finite()
        || metric.axpy(-1., &Matrix::identity(n))?.max_abs() > 1e-8
    {
        return Err(invalid(
            "incomplete or nonorthonormal restricted model frame",
        ));
    }
    let p = crate::driver::density_from_coefficients(c, state.n_occupied, n, 2.);
    if !p.all_finite()
        || p.axpy(-1., &state.density)?.max_abs() > 1e-7 * state.density.max_abs().max(1.)
    {
        return Err(invalid(
            "restricted occupied frame does not reproduce its density",
        ));
    }
    let problem = crate::soscf::Rhf::new(ctx, f, c, state.n_occupied, eri)?;
    crate::cphf::open_shell::stationary(&problem, [f; 2])
}
