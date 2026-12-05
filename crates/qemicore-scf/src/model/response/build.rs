use super::{
    BasisSet, Ctx, Matrix, Molecule, REFERENCE_BYTES, Reference, Repulsion, Reservation, Result,
    Settings, Site, analytic, coupled, invalid, work_plan,
};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_tensor::linalg;

impl<'a> Reference<'a> {
    /// Converge one full-rank finest-mesh valence UHF reference.
    ///
    /// Native coupled-spin DIIS, core guess, convergence 1e-11, at most 256
    /// iterations, overlap cutoff 1e-10, unscreened ERIs and zero field/shift.
    /// Physical atoms/core bookkeeping and requested radial controls stay fixed.
    /// Retains 16 MiB until drop; construction scratch is parent-funded.
    /// Smooth fixed-occupation roots are assumed, not a global stability proof.
    ///
    /// # Errors
    /// Inherits [`work_plan`], radial/SCF nonconvergence, projected-rank and
    /// inconsistent occupied-frame refusals. No partially built reference escapes.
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
        let state_memory = Reservation::new(ctx, super::super::RESULT_BYTES)?;
        let memory = Reservation::new(ctx, REFERENCE_BYTES - super::super::RESULT_BYTES)?;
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
        let scf = super::super::Settings {
            convergence: 1e-11,
            max_iterations: 256,
            linear_dependency_threshold: 1e-10,
            radial: analytic::wide::Settings {
                tolerance: settings.radial.value.tolerance,
                max_rounds: settings.radial.value.max_rounds,
            },
            ..Default::default()
        };
        let controls = super::super::scf_settings(scf);
        let work = ctx
            .child("model-uhf-response/reference")
            .reserve_memory(plan.construction_scratch_bytes)?;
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
            return Err(invalid("model response requires full overlap rank"));
        }
        let eri = Repulsion::Dense(MdEngine.eri_dense(
            &work,
            basis,
            Screening { threshold: 0. },
            Derivative::Value,
        )?);
        let (_, c) = crate::driver::diagonalize(&work, &core, &x)?;
        let occ = model.hamiltonian.occupation;
        let densities =
            [occ.alpha, occ.beta].map(|o| crate::driver::density_from_coefficients(&c, o, n, 1.));
        let prep = crate::driver::Prepared {
            overlap,
            h_core: core,
            x,
            eri,
            fitting: None,
            fit_root: None,
            e_nuclear: model.hamiltonian.nuclear_repulsion,
            nbf: n,
        };
        let mut state = crate::uhf::iterate(
            &work,
            &prep,
            densities,
            occ,
            controls,
            None,
            crate::uhf::DiisMode::Coupled,
        )?;
        super::super::honest_budget(&mut state.budget);
        let p = [&state.alpha.density, &state.beta.density];
        let g = coupled::spin_fock(&work, &prep.eri, p)?;
        let fock = [prep.h_core.axpy(1., &g[0])?, prep.h_core.axpy(1., &g[1])?];
        validate_frame(&work, &state, &prep.overlap, &fock, &prep.eri)?;
        let weighted = p[0]
            .matmul(&fock[0])?
            .matmul(p[0])?
            .axpy(1., &p[1].matmul(&fock[1])?.matmul(p[1])?)?;
        let trace = crate::driver::trace_product;
        let reconstructed = prep.e_nuclear
            + 0.5
                * (trace(p[0], &prep.h_core)
                    + trace(p[0], &fock[0])
                    + trace(p[1], &prep.h_core)
                    + trace(p[1], &fock[1]));
        if !weighted.all_finite()
            || !reconstructed.is_finite()
            || (reconstructed - state.energy_total).abs() > 1e-8
        {
            return Err(invalid(
                "inconsistent model reference energy or physical Pulay multiplier",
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
            state: super::super::Uhf {
                state,
                model,
                settings: scf,
                _memory: state_memory,
            },
            overlap: prep.overlap,
            core: prep.h_core,
            fock,
            weighted,
            eri: prep.eri,
            _memory: memory,
        })
    }
}

fn validate_frame(
    ctx: &Ctx,
    state: &crate::uhf::UhfResult,
    s: &Matrix<f64>,
    f: &[Matrix<f64>; 2],
    eri: &Repulsion,
) -> Result<()> {
    let n = s.rows();
    for spin in [&state.alpha, &state.beta] {
        let c = &spin.coefficients;
        let metric = c.transpose().matmul(s)?.matmul(c)?;
        if c.rows() != n
            || c.cols() != n
            || !metric.all_finite()
            || metric.axpy(-1., &Matrix::identity(n))?.max_abs() > 1e-8
        {
            return Err(invalid("incomplete or nonorthonormal model spin frame"));
        }
        let reconstructed = crate::driver::density_from_coefficients(c, spin.n_occupied, n, 1.);
        if !reconstructed.all_finite()
            || reconstructed.axpy(-1., &spin.density)?.max_abs()
                > 1e-7 * spin.density.max_abs().max(1.)
        {
            return Err(invalid(
                "occupied model spin frames do not reproduce the densities",
            ));
        }
    }
    let problem = crate::soscf::Uhf::new(
        ctx,
        f.each_ref(),
        [&state.alpha.coefficients, &state.beta.coefficients],
        [state.alpha.n_occupied, state.beta.n_occupied],
        eri,
    )?;
    crate::cphf::open_shell::stationary(&problem, f.each_ref())
}
