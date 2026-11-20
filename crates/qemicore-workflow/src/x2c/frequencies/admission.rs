//! Conservative source-priced native peaks; no SCF during planning.
use super::super::{Input, ks};
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        x2c::frequency::{FrequencyPlan, InfraredPlan},
    },
};
use qemicore_dft::{
    grid::MolecularGrid,
    xc::{XcIntegrator, geometry},
};
use qemicore_scf::{cpks, x2c::response};
use qemicore_tensor::workspace::Reservation;

pub(super) fn grid(ctx: &Ctx, input: &Input<'_>) -> Result<MolecularGrid> {
    let work = &input.ks.as_ref().expect("KS grid").work;
    MolecularGrid::build(ctx, &input.mol, work.grid)
}

pub(in crate::x2c) fn plan(
    ctx: &Ctx,
    spec: &JobSpec,
    input: &Input<'_>,
) -> Result<Option<FrequencyPlan>> {
    if !super::needed(spec) {
        return Ok(None);
    }
    let masses_u = qemicore_mol::molecule::masses_u(
        &input.mol,
        spec.engine
            .thermo
            .as_ref()
            .and_then(|t| t.masses_u.as_deref()),
    )?;
    let peak = if ks::requested(spec) {
        ks_peak(ctx, spec, input)?
    } else {
        let hessian = if super::super::restricted_open(spec) {
            response::restricted_open::hessian::PEAK_BYTES
        } else if super::super::unrestricted(spec) {
            response::unrestricted::hessian::PEAK_BYTES
        } else {
            response::hessian::PEAK_BYTES
        };
        // Native construction ceiling also bounds the retained Hamiltonian/state
        // and the second ERI provider; response's 12 MiB owns its AO matrices.
        input.work.memory_bytes
            + response::REFERENCE_BYTES
            + hessian.max((1 << 20) + qemicore_opt::vibrations::workspace_bytes(input.mol.len())?)
    };
    let coordinates = 3 * input.mol.len();
    let infrared = super::infrared::requested(spec).then(|| InfraredPlan {
        convention: qemicore_props::x2c::directional::CONVENTION.into(),
        max_response_evaluations: coordinates,
        additional_bytes: super::infrared::ADDITIONAL_BYTES,
    });
    // Opt-in; evaluated after the Hessian while its owners are still live.
    let thermochemistry =
        super::thermo::plan(&super::thermo::X2C, ctx, spec, &input.mol, &masses_u)?;
    Ok(Some(FrequencyPlan {
        masses_u,
        coordinates,
        mixed_pairs: coordinates * (coordinates + 1) / 2,
        native_required_bytes: peak
            + infrared.as_ref().map_or(0, |i| i.additional_bytes)
            + thermochemistry.as_ref().map_or(0, |t| t.additional_bytes),
        infrared,
        thermochemistry,
    }))
}

fn ks_peak(ctx: &Ctx, spec: &JobSpec, input: &Input<'_>) -> Result<u64> {
    let controls = input.ks.as_ref().expect("KS input");
    let n = input.basis.n_functions();
    let a = input.mol.len();
    let functional = ks::functional(spec)?;
    let gga = functional.needs_gradient();
    let (p, construction, storage) = if super::super::optimization::verification_requested(spec) {
        moving_grid_tables(input, gga)?
    } else {
        let _grid = Reservation::new(ctx, controls.work.grid_bytes)?;
        let grid = grid(ctx, input)?;
        (
            grid.len(),
            qemicore_dft::x2c::response::Reference::second_order_construction_workspace_bytes(
                ctx,
                &input.mol,
                &input.basis,
                input.settings,
                ks::spin(spec),
                &input.nuclei,
                &grid,
                gga,
            )?,
            geometry::second::Integrator::storage_bytes(&grid, n, gga)?,
        )
    };
    let retained = storage + response::REFERENCE_BYTES + input.work.memory_bytes;
    let callback = XcIntegrator::estimate_response_workspace(n, p, false)?;
    let first = (48 << 20)
        .max((2 << 20) + geometry::Integrator::estimate_workspace_bytes(n, p, a, false)?)
        .max(
            (18 << 20)
                + geometry::Integrator::estimate_output_bytes(n, false)?
                + cpks::directional::estimate_workspace_bytes(n, callback)?,
        );
    let mixed = (9 << 20)
        + qemicore_ints::relativistic::x2c::response::MOLECULAR_MIXED_BYTES.max(
            geometry::second::Integrator::estimate_workspace_bytes(n, a)?,
        );
    let hessian = (17 << 20) + first.max(mixed);
    let modes = (1 << 20) + qemicore_opt::vibrations::workspace_bytes(a)?;
    // Grid assembly and later ownership transfer may overlap conservative table
    // accounting. Retain this allowance until transfer, never unprice a live grid.
    Ok(controls.work.grid_bytes + construction.max(retained + hessian.max(modes)))
}

// Final optimization geometry is unknown during admission. Weight-cutoff
// screening can add points, so actual starting-grid storage is not a bound.
// Source-price xc::geometry's first/second tables at the native unpruned upper
// count. grid_bytes already bounds geometrically grown point/weight/owner
// vectors; the extra MiB covers AO owners and the <=32-centre partition.
fn moving_grid_tables(input: &Input<'_>, gga: bool) -> Result<(usize, u64, u64)> {
    let work = &input.ks.as_ref().expect("KS input").work;
    let n = input.basis.n_functions();
    let p = work.max_points;
    let first = (p * n * if gga { 80 } else { 32 }) as u64 + work.grid_bytes + (1 << 20);
    // Native geometry construction uses 16 KiB per 256-point task with a
    // MiB floor, which also dominates its 40-byte/atom partition validation.
    let scratch = ((p.div_ceil(256) * (16 << 10)) as u64).max(1 << 20);
    let (extra, extra_construction) = if gga {
        (
            qemicore_dft::basis_eval::third::output_bytes(n, p)?,
            qemicore_dft::basis_eval::third::workspace_bytes(n, p)?,
        )
    } else {
        let extra = ((48 * p * n) as u64).max(1 << 20);
        (extra, extra + scratch)
    };
    let storage = first + extra;
    let construction = (first + scratch + extra_construction).max(
        storage
            + response::REFERENCE_BYTES
            + input.work.memory_bytes
            + XcIntegrator::estimate_response_workspace(n, p, false)?,
    );
    Ok((p, construction, storage))
}
