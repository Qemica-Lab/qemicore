//! Same-functional/grid KS IR over ordinary numerical normal modes.
use super::{
    AnalyticInfraredBlock, BasisSet, Ctx, InfraredModeResponseBlock, JobSpec, Molecule,
    RETAINED_BYTES, Result, Vibrations, invalid, molecular, vibrations,
};
use crate::molecular_response::KohnShamReference;
use qemicore_common::schema::{job::GridSpec, result::KohnShamInfraredBlock};
use qemicore_dft::{
    functional::Functional,
    grid::{GridSettings, MolecularGrid},
    molecular::Spin,
    xc::{XcIntegrator, geometry::Integrator},
};
use qemicore_scf::{cpks, rhf::RhfResult, uhf::UhfResult};

pub(crate) const RKS_ALGORITHM: &str = "native-rks-nuclear-cpks-ir-v1";
pub(crate) const UKS_ALGORITHM: &str = "native-uks-nuclear-cpks-ir-v1";
const RESIDUAL: &str = "true-relative-gmres-orbital-equation";

fn functional(spec: &JobSpec) -> Result<(String, Box<dyn Functional>)> {
    crate::execute::select_functional(spec, &mut Vec::new())?
        .ok_or_else(|| invalid("missing KS functional"))
}
fn grid(spec: &JobSpec) -> Result<GridSettings> {
    crate::settings::resolve_grid(spec.engine.grid.as_ref())
}
pub(crate) fn metadata(spec: &JobSpec, points: Option<usize>) -> Result<KohnShamInfraredBlock> {
    let (label, f) = functional(spec)?;
    let grid = grid(spec)?;
    Ok(KohnShamInfraredBlock {
        functional: label,
        exact_exchange: f.exact_exchange(),
        grid: GridSpec {
            preset: None,
            radial: Some(u32::try_from(grid.radial).map_err(|_| invalid("radial count overflow"))?),
            angular_degree: Some(grid.angular_degree),
            prune: Some(grid.prune),
        },
        grid_points: points,
        residual_convention: RESIDUAL.into(),
    })
}

// Pre-SCF, allocation-free bound. The 224-byte point allowance bounds grid
// vector growth/rules; 32/80 bytes per AO-point are the geometry tables. The
// primary ordinary tables/reference remain charged while the new reference runs.
pub(crate) fn workspace_bytes(spec: &JobSpec, functions: usize, atoms: usize) -> Result<u64> {
    if !(1..=32).contains(&functions) || !(1..=32).contains(&atoms) {
        return Err(invalid("KS nuclear response requires 1..=32 atoms and AOs"));
    }
    let (_, f) = functional(spec)?;
    let grid = grid(spec)?;
    let points = grid.max_points(atoms)?;
    let n = functions as u64;
    let a = atoms as u64;
    let p = points as u64;
    let add = |a: u64, b: u64| {
        a.checked_add(b)
            .ok_or_else(|| invalid("KS IR workspace overflow"))
    };
    let tables = p
        .checked_mul(n * if f.needs_gradient() { 80 } else { 32 } + 224)
        .and_then(|x| x.checked_add(32 * a * a + 256 * a + (1 << 20)))
        .filter(|x| isize::try_from(*x).is_ok())
        .ok_or_else(|| invalid("KS IR tables overflow"))?;
    let primary =
        crate::ks_response::memory(functions, atoms, grid, f.needs_gradient())?.total()?;
    let callback = XcIntegrator::estimate_response_workspace(functions, points, false)?;
    let construct = add(molecular::REFERENCE_SCRATCH_BYTES, (16 << 20).max(callback))?.max(
        p.div_ceil(256)
            .checked_mul(16 * 1024)
            .ok_or_else(|| invalid("sampling overflow"))?,
    );
    let closed = !super::unrestricted(spec);
    let geometry = Integrator::estimate_workspace_bytes(functions, points, atoms, closed)?;
    let output = Integrator::estimate_output_bytes(functions, closed)?;
    let solve = add(
        cpks::directional::output_bytes(functions)?,
        cpks::workspace_bytes(functions, 1)?,
    )?;
    let solve = add(solve, callback.max(16 * n * n * 8))?;
    // Outer 1 MiB Focks, integral output, plus the dipole consumer's spin sums.
    let direction = add(
        3 << 20,
        (16 << 20)
            .max(callback)
            .max(geometry)
            .max(add(output, solve)?),
    )?;
    add(
        add(RETAINED_BYTES + (1 << 20), primary)?,
        add(
            add(tables, molecular::REFERENCE_BYTES)?,
            construct.max(direction),
        )?,
    )
}

pub(super) fn run(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    modes: &Vibrations,
    primary_rhf: Option<&RhfResult>,
    primary_uhf: Option<&UhfResult>,
) -> Result<AnalyticInfraredBlock> {
    ctx.check_cancelled()?;
    let basis = BasisSet::build(&crate::settings::largest_rung(&spec.method.basis), mol)?;
    super::validate_domain(spec, mol, &basis)?;
    let stage = ctx.stage("analytic_ks_ir");
    let ctx = &*stage;
    let spin = if super::unrestricted(spec) {
        Spin::Unrestricted
    } else {
        Spin::Restricted
    };
    let mut reference = None;
    let mut primary_match = None;
    let mut responses = Vec::with_capacity(modes.normal_modes.len());
    let result = vibrations::infrared_response(ctx, mol, modes, |c, direction| {
        c.check_cancelled()?;
        if reference.is_none() {
            let (_, f) = functional(spec)?;
            let next = KohnShamReference::new(
                ctx,
                mol,
                &basis,
                f,
                MolecularGrid::build(ctx, mol, grid(spec)?)?,
                spin,
            )?;
            primary_match = Some(match_primary(primary_rhf, primary_uhf, &next, spin)?);
            reference = Some(next);
        }
        let r = reference
            .as_ref()
            .ok_or_else(|| invalid("missing KS IR reference"))?
            .dipole(direction)?;
        responses.push(InfraredModeResponseBlock {
            dipole_derivative_au: r.dipole.fixed_origin_derivative,
            energy_derivative: r.energy_derivative,
            iterations: r.iterations,
            relative_residual: r.residual,
        });
        Ok(r.dipole.fixed_origin_derivative)
    })?;
    let mut responses = responses.into_iter();
    Ok(AnalyticInfraredBlock {
        algorithm: super::algorithm(spec).into(),
        reference: super::reference_label(spec).into(),
        kohn_sham: Some(metadata(
            spec,
            reference.as_ref().map(KohnShamReference::grid_points),
        )?),
        reference_convention: None,
        basis: basis.name.clone(),
        screening_threshold: 0.,
        reference_convergence: molecular::CONVERGENCE,
        reference_max_iterations: molecular::MAX_SCF_ITERATIONS,
        reference_linear_dependency_threshold: molecular::LINEAR_DEPENDENCY_THRESHOLD,
        reference_iterations: reference.as_ref().map(|r| r.state().iterations()),
        reference_energy_hartree: reference.as_ref().map(|r| r.state().energy_total()),
        primary_density_max_difference: primary_match.map(|x| x.0),
        primary_energy_difference_hartree: primary_match.map(|x| x.1),
        scf_evaluations: usize::from(reference.is_some()),
        response_evaluations: result.bands.evaluations,
        response_tolerance: cpks::TOLERANCE,
        origin_bohr: [0.; 3],
        dipole_derivatives_au: result.bands.dipole_derivatives,
        intensities_km_mol: result.bands.intensities,
        modes: modes
            .wavenumbers
            .iter()
            .map(|&w| if w > 0. { responses.next() } else { None })
            .collect(),
    })
}

fn match_primary(
    rhf: Option<&RhfResult>,
    uhf: Option<&UhfResult>,
    response: &KohnShamReference<'_>,
    spin: Spin,
) -> Result<(f64, f64)> {
    let state = response.state();
    let channels = state.channels();
    let (half, primary, occ, energy);
    match spin {
        Spin::Restricted => {
            let r = rhf.ok_or_else(|| invalid("missing primary RKS state"))?;
            half = r.density.axpy(-0.5, &r.density)?;
            primary = [&half; 2];
            occ = [r.n_occupied; 2];
            energy = r.energy_total;
        }
        Spin::Unrestricted => {
            let r = uhf.ok_or_else(|| invalid("missing primary UKS state"))?;
            primary = [&r.alpha.density, &r.beta.density];
            occ = [r.alpha.n_occupied, r.beta.n_occupied];
            energy = r.energy_total;
        }
    }
    super::match_spin_data(
        primary,
        channels.map(|s| &s.density),
        occ,
        channels.map(|s| s.n_occupied),
        [energy, state.energy_total()],
        "KS",
    )
}
