//! Displaced spectra use the same unscreened HF/KS model as the Hessian.
use super::molecular;
use qemicore_basis::BasisSet;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        frequency::AnalyticFrequencyBlock,
        job::JobSpec,
        result::{InfraredBlock, RamanBlock},
    },
};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_mol::Molecule;
use qemicore_opt::vibrations::{self, Vibrations};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

// Deliberately private: this is not a selectable production backend. All callers
// below validate the bounded AD domain, fixed dense settings and full AO rank.
struct Unscreened;
impl IntegralEngine for Unscreened {
    fn name(&self) -> &'static str {
        "native-md-unscreened"
    }
    fn one_electron(
        &self,
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        op: OneElectronOperator,
        derivative: Derivative,
    ) -> Result<Matrix<f64>> {
        MdEngine.one_electron(ctx, mol, basis, op, derivative)
    }
    fn eri_dense(
        &self,
        ctx: &Ctx,
        basis: &BasisSet,
        _: Screening,
        derivative: Derivative,
    ) -> Result<Vec<f64>> {
        MdEngine.eri_dense(ctx, basis, Screening { threshold: 0. }, derivative)
    }
}

fn dipole(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    field: [f64; 3],
) -> Result<qemicore_props::dipole::Dipole> {
    ctx.check_cancelled()?;
    let basis = BasisSet::build(&spec.method.basis, mol)?;
    super::validate_domain(spec, mol, &basis)?;
    let kohn_sham = super::kohn_sham(spec);
    let bytes = if kohn_sham {
        super::ks::field_workspace(spec, basis.n_functions(), mol.len())?
    } else {
        48 << 20
    };
    let _storage = Reservation::new(ctx, bytes)?;
    let work = ctx.child("unscreened-spectrum").with_memory_limit(bytes);
    crate::infrared_response::validate_primary_rank(
        &work,
        mol,
        &basis,
        molecular::LINEAR_DEPENDENCY_THRESHOLD,
    )?;
    let mut settings = molecular::settings();
    settings.electric_field = field;
    settings.keep_integrals = false;
    let contribution = kohn_sham
        .then(|| {
            let f = super::ks::functional(spec)?;
            let grid = super::ks::grid(spec)?;
            let memory = crate::ks_response::memory(
                basis.n_functions(),
                mol.len(),
                grid,
                f.needs_gradient(),
            )?;
            let xc = qemicore_dft::contribution::XcContribution::new(&work, mol, &basis, f, grid)?;
            let retained = Reservation::new(&work, memory.persistent + memory.reference)?;
            Ok::<_, qemicore_common::QError>((xc, retained))
        })
        .transpose()?;
    let term = contribution
        .as_ref()
        .map(|(xc, _)| xc as &dyn qemicore_scf::fock::FockContribution);
    let density = if super::unrestricted(spec) {
        let state = qemicore_scf::uhf::run_with(&work, mol, &basis, &Unscreened, settings, term)?;
        state.alpha.density.axpy(1., &state.beta.density)?
    } else if super::restricted_open(spec) {
        qemicore_scf::rohf::run_with(
            &work,
            mol,
            &basis,
            &Unscreened,
            settings,
            qemicore_scf::rohf::Convention::Roothaan,
        )?
        .density_total()?
    } else {
        qemicore_scf::rhf::run_with(&work, mol, &basis, &Unscreened, settings, term)?.density
    };
    qemicore_props::dipole(&work, &MdEngine, mol, &basis, &density)
}

fn polarizability(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
) -> Result<qemicore_props::polarizability::Polarizability> {
    let response = static_response(ctx, spec, mol)?;
    let solved = response.solved;
    let mut asymmetry = 0.0_f64;
    let tensor_au = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            asymmetry = asymmetry.max((solved.tensor[i][j] - solved.tensor[j][i]).abs());
            0.5 * (solved.tensor[i][j] + solved.tensor[j][i])
        })
    });
    Ok(qemicore_props::polarizability::Polarizability {
        tensor_au,
        field: 0.,
        asymmetry,
    })
}

pub(crate) struct StaticResponse {
    pub solved: qemicore_scf::cphf::Response,
    pub energy: f64,
    pub iterations: u32,
    pub kohn_sham: Option<qemicore_common::schema::result::KohnShamInfraredBlock>,
}

// Caller funds retained compact evidence and displaced reference workspace.
// Reuse exactly the native static solver; KS needs only first nuclear tables.
pub(crate) fn static_response(ctx: &Ctx, spec: &JobSpec, mol: &Molecule) -> Result<StaticResponse> {
    ctx.check_cancelled()?;
    let basis = BasisSet::build(&spec.method.basis, mol)?;
    super::validate_domain(spec, mol, &basis)?;
    let reference = if super::kohn_sham(spec) {
        super::Reference::Ks(Box::new(super::ks::reference(
            ctx, spec, mol, &basis, false,
        )?))
    } else {
        super::Reference::new(ctx, spec, mol, &basis)?
    };
    let one = |op| MdEngine.one_electron(ctx, mol, &basis, op, Derivative::Value);
    let h = one(OneElectronOperator::Kinetic)?
        .axpy(1., &one(OneElectronOperator::NuclearAttraction)?)?;
    let dipoles = qemicore_ints::Axis::ALL
        .iter()
        .map(|&axis| one(OneElectronOperator::Dipole(axis)))
        .collect::<Result<Vec<_>>>()?;
    let solved = match &reference {
        super::Reference::Ks(r) => r.electronic_response(&dipoles)?,
        super::Reference::Rohf(r) => {
            let state = r.state();
            let (ja, ka, jb, kb) =
                r.repulsion()
                    .build_jk_pair(ctx, &state.density_alpha, &state.density_beta)?;
            let total = h.axpy(1., &ja.axpy(1., &jb)?)?;
            let fock = [total.axpy(-1., &ka)?, total.axpy(-1., &kb)?];
            qemicore_scf::cphf::open_shell::solve_rohf(
                ctx,
                [&fock[0], &fock[1]],
                &state.coefficients,
                [state.occupation.alpha, state.occupation.beta],
                r.repulsion(),
                &dipoles,
            )?
        }
        super::Reference::Rhf(r) => {
            let fock = h.axpy(1., &r.repulsion().build_g(ctx, &r.state().density)?)?;
            qemicore_scf::cphf::solve(
                ctx,
                &fock,
                &r.state().coefficients,
                r.state().n_occupied,
                r.repulsion(),
                &dipoles,
                1.,
            )?
        }
        super::Reference::Uhf(r) => {
            let state = r.state();
            let (ja, ka, jb, kb) =
                r.repulsion()
                    .build_jk_pair(ctx, &state.alpha.density, &state.beta.density)?;
            let total = h.axpy(1., &ja.axpy(1., &jb)?)?;
            let fock = [total.axpy(-1., &ka)?, total.axpy(-1., &kb)?];
            qemicore_scf::cphf::open_shell::solve_uhf(
                ctx,
                [&fock[0], &fock[1]],
                [&state.alpha.coefficients, &state.beta.coefficients],
                [state.alpha.n_occupied, state.beta.n_occupied],
                r.repulsion(),
                &dipoles,
            )?
        }
    };
    ctx.check_cancelled()?;
    Ok(StaticResponse {
        solved,
        energy: reference.energy(),
        iterations: reference.iterations(),
        kohn_sham: reference
            .ks()
            .map(|r| crate::infrared_response::ks_metadata(spec, Some(r.grid_points())))
            .transpose()?,
    })
}

fn ks_polarizability(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
) -> Result<crate::ks_response::Solved> {
    let basis = BasisSet::build(&spec.method.basis, mol)?;
    super::validate_domain(spec, mol, &basis)?;
    // Displaced static response needs no second nuclear derivative tables.
    let reference = super::ks::reference(ctx, spec, mol, &basis, false)?;
    let _operators = Reservation::new(ctx, 1 << 20)?;
    let dipoles = qemicore_ints::Axis::ALL
        .iter()
        .map(|&axis| {
            MdEngine.one_electron(
                ctx,
                mol,
                &basis,
                OneElectronOperator::Dipole(axis),
                Derivative::Value,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(crate::ks_response::assemble(
        reference.electronic_response(&dipoles)?,
        !super::unrestricted(spec),
    ))
}

pub(super) fn raman_label(spec: &JobSpec) -> &'static str {
    if spec.engine.raman_field.is_some() {
        "static-finite-field"
    } else if super::kohn_sham(spec) {
        if super::unrestricted(spec) {
            "static-uks-cpks"
        } else {
            "static-rks-cpks"
        }
    } else if super::unrestricted(spec) {
        "static-uhf-cphf"
    } else if super::restricted_open(spec) {
        "static-rohf-cphf"
    } else {
        "static-rhf-cphf"
    }
}

pub(crate) fn attach(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    modes: &Vibrations,
    block: &mut AnalyticFrequencyBlock,
) -> Result<()> {
    block.infrared_finite_difference = spec
        .engine
        .ir_step
        .map(|step| {
            let ir = vibrations::infrared(ctx, mol, modes, step, |c, displaced| {
                let mu = dipole(c, spec, displaced, [0.; 3])?;
                Ok(std::array::from_fn(|axis| {
                    mu.au[axis] + f64::from(mol.charge) * mu.origin[axis]
                }))
            })?;
            Ok(InfraredBlock {
                step_bohr: step,
                dipole_evaluations: ir.evaluations,
                origin_bohr: [0.; 3],
                dipole_derivatives_au: ir.dipole_derivatives,
                intensities_km_mol: ir.intensities,
            })
        })
        .transpose()?;
    block.raman = spec
        .engine
        .raman_step
        .map(|step| {
            let asymmetry = std::cell::Cell::new(0.0_f64);
            let evaluations = std::cell::Cell::new(0);
            let ks_details = std::cell::RefCell::new(Vec::new());
            let data = vibrations::raman(ctx, mol, modes, step, |c, displaced| {
                let alpha = if let Some(field) = spec.engine.raman_field {
                    qemicore_props::polarizability::finite_field(field, &|f| {
                        let mu = dipole(c, spec, displaced, f)?;
                        evaluations.set(evaluations.get() + 1);
                        Ok(mu.au)
                    })?
                } else if super::kohn_sham(spec) {
                    let solved = ks_polarizability(c, spec, displaced)?;
                    evaluations.set(evaluations.get() + 1);
                    ks_details.borrow_mut().push(solved.details);
                    solved.polarizability
                } else {
                    let alpha = polarizability(c, spec, displaced)?;
                    evaluations.set(evaluations.get() + 1);
                    alpha
                };
                asymmetry.set(asymmetry.get().max(alpha.asymmetry));
                Ok(alpha.tensor_au)
            })?;
            Ok(RamanBlock {
                intensity: None,
                response: raman_label(spec).into(),
                field_au: spec.engine.raman_field,
                scf_evaluations: Some(evaluations.get()),
                kohn_sham: (super::kohn_sham(spec) && spec.engine.raman_field.is_none())
                    .then(|| ks_details.into_inner()),
                hartree_fock: None,
                step_bohr: step,
                polarizability_evaluations: data.evaluations,
                max_response_asymmetry_au: asymmetry.get(),
                polarizability_derivatives_au: data.polarizability_derivatives,
                activities_angstrom4_u: data.activities,
                depolarization_ratios: data.depolarization_ratios,
            })
        })
        .transpose()?;
    block.spectroscopy_screening_threshold =
        (block.infrared_finite_difference.is_some() || block.raman.is_some()).then_some(0.);
    ctx.check_cancelled()
}
