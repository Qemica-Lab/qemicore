//! Native iterative Hirshfeld populations with finite-basis ionic references.
//! Integer ions use explicit Aufbau/Hund RHF/ROHF followed by an analytic
//! spherical average. This is not the paper's ATOMSCF term-averaged solver or
//! a free-anion binding, ground-state, basis-convergence or charge certificate.
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        hirshfeld_i::{HirshfeldIBlock, HirshfeldIResult, HirshfeldISpec},
        job::JobSpec,
        result::CalcResult,
    },
};
use qemicore_dft::{
    basis_eval::Gaussian,
    grid::{GridSettings, MolecularGrid},
};
use qemicore_mol::Molecule;
use qemicore_props::{
    field,
    hirshfeld_i::{self as core, Settings},
};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};
use std::collections::{BTreeMap, btree_map::Entry};

mod admission;
mod atomic;
pub mod owned;
/// Versioned reference generation, angular average and fixed-point convention.
pub const METHOD: &str = "hirshfeld-i-native-rohf-spherical/1";
const MAX_POINTS: usize = 2_097_152;
const MAX_ATOMS: usize = 128;

/// Resolve optional controls to explicit identity values.
/// # Errors
/// Refuses invalid fixed-point controls.
pub fn canonical(spec: HirshfeldISpec) -> Result<HirshfeldISpec> {
    let value = settings(spec)?;
    Ok(HirshfeldISpec {
        max_iterations: Some(value.max_iterations),
        convergence: Some(value.convergence),
        mixing: Some(value.mixing),
    })
}

fn settings(spec: HirshfeldISpec) -> Result<Settings> {
    let defaults = Settings::default();
    Settings {
        max_iterations: spec.max_iterations.unwrap_or(defaults.max_iterations),
        convergence: spec.convergence.unwrap_or(defaults.convergence),
        mixing: spec.mixing.unwrap_or(defaults.mixing),
    }
    .validate()
}

struct Workspace {
    total: u64,
    core: u64,
    atomic: u64,
    field: u64,
    points: usize,
}

/// Conservative admitted peak for ionic references, grid and population solve.
/// Includes embedded basis preparation under a temporary reservation, all
/// prepared ionic bases, lazy reference/cache storage and source-owned native
/// numerical/sampling quotes. Molecular input/result storage is additional.
/// The bound depends on the unpruned grid, not a runtime fit or worker count.
/// # Errors
/// Refuses unsupported basis/size/grid domains, overflow and cancellation.
pub fn workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    grid: GridSettings,
) -> Result<u64> {
    admission::prepare(ctx, mol, basis, grid)?.total()
}

/// Partition a supplied native Gaussian SCF density using integer-ion RHF/ROHF.
/// References span Z-2..Z+2, truncated at zero and twenty electrons; no
/// extrapolation or substitution for an unavailable ionic reference is made.
/// Charged and open-shell molecules are supported via their spin-summed density.
/// A cycle-limited result is retained with converged=false, never relabelled.
/// # Errors
/// Propagates malformed input, atomic SCF/provider/refinement failures, exhausted
/// memory, nonfinite/negative samples and cancellation. No partial result on error.
pub fn charges(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    grid_settings: GridSettings,
    spec: HirshfeldISpec,
) -> Result<HirshfeldIBlock> {
    let controls = settings(spec)?;
    crate::becke::validate_density(ctx, mol, basis, density, None)?;
    let mut prepared = admission::prepare(ctx, mol, basis, grid_settings)?;
    let _memory = Reservation::new(ctx, prepared.execution.total)?;
    let scope = ctx
        .child("hirshfeld-i")
        .with_memory_limit(prepared.execution.total);
    let stage = scope.stage("evaluate");
    stage.ctx().check_cancelled()?;
    let result = charges_with_reference(
        stage.ctx(),
        mol,
        basis,
        density,
        grid_settings,
        controls,
        &prepared.execution,
        |call, z, electrons| {
            prepared
                .plans
                .remove(&(z, electrons))
                .ok_or_else(|| invalid("missing prepared ionic reference"))?
                .run(call)
        },
    )?;
    stage.ctx().check_cancelled()?;
    drop(stage);
    ctx.check_cancelled()?;
    Ok(result)
}

// Shared numerical body: preparation/admission must not change quadrature,
// lazy reference requests, fixed-point iteration or result construction.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn charges_with_reference<F>(
    scope: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    grid_settings: GridSettings,
    controls: Settings,
    plan: &Workspace,
    mut reference: F,
) -> Result<HirshfeldIBlock>
where
    F: FnMut(&Ctx, u32, u32) -> Result<atomic::Reference>,
{
    let atomic_ctx = scope.child("references").with_memory_limit(plan.atomic);
    let field_ctx = scope.child("density").with_memory_limit(plan.field);
    let core_ctx = scope.child("partition").with_memory_limit(plan.core);
    // The complete grid/storage region is charged in the parent already.
    let grid_ctx = scope
        .child("grid")
        .with_memory_limit(plan.total - plan.core - plan.atomic - plan.field);
    let grid = MolecularGrid::build(&grid_ctx, mol, grid_settings)?;
    if grid.len() > plan.points {
        return Err(numeric("grid exceeded its admitted bound"));
    }
    let mut molecular = vec![0.0; grid.len()];
    field::density_into(
        &field_ctx,
        &Gaussian::new(&field_ctx, basis)?,
        density,
        &grid.points,
        &mut molecular,
    )?;
    let mut distances = Vec::with_capacity(mol.len());
    for atom in &mol.atoms {
        scope.check_cancelled()?;
        let values: Vec<_> = grid
            .points
            .iter()
            .map(|p| {
                (p.x - atom.position.x).powi(2)
                    + (p.y - atom.position.y).powi(2)
                    + (p.z - atom.position.z).powi(2)
            })
            .collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(numeric("squared atomic distance overflow"));
        }
        distances.push(values);
    }
    let initial: Vec<_> = mol.atoms.iter().map(|a| f64::from(a.z)).collect();
    let ranges: Vec<_> = mol.atoms.iter().map(|a| admission::range(a.z)).collect();
    let mut ions = BTreeMap::new();
    let mut samples: BTreeMap<(usize, u32), Vec<f64>> = BTreeMap::new();
    let result = core::partition_grid(
        &core_ctx,
        &grid.weights,
        &molecular,
        &initial,
        &ranges,
        controls,
        |call, a, electrons, out| {
            call.check_cancelled()?;
            let z = mol.atoms[a].z;
            if let Entry::Vacant(entry) = ions.entry((z, electrons)) {
                entry.insert(reference(&atomic_ctx, z, electrons)?);
            }
            if let Entry::Vacant(entry) = samples.entry((a, electrons)) {
                let mut values = vec![0.0; grid.len()];
                ions[&(z, electrons)].samples(call, &distances[a], &mut values)?;
                entry.insert(values);
            }
            out.copy_from_slice(&samples[&(a, electrons)]);
            Ok(())
        },
    )?;
    scope.check_cancelled()?;
    Ok(HirshfeldIBlock {
        method: METHOD.into(),
        density: "scf-spin-summed".into(),
        geometry_hash: mol.content_hash()?.to_string(),
        basis: basis.name.clone(),
        charges: mol
            .atoms
            .iter()
            .zip(&result.populations)
            .map(|(a, p)| f64::from(a.z) - p)
            .collect(),
        populations: result.populations,
        reference_populations: result.reference_populations,
        converged: result.converged,
        iterations: result.iterations,
        residual: result.residual,
        max_iterations: controls.max_iterations,
        convergence: controls.convergence,
        mixing: controls.mixing,
        electrons: result.electrons,
        expected_electrons: f64::from(mol.n_electrons()?),
        promolecule_electrons: result.promolecule_electrons,
        unassigned_electrons: result.unassigned_electrons,
        grid: crate::becke::grid_spec(grid_settings)?,
        points: grid.len(),
        references: ions.into_values().map(|r| r.metadata).collect(),
    })
}

pub(crate) fn analyze(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    grid: GridSettings,
    spec: HirshfeldISpec,
) -> Result<(HirshfeldIResult, Option<Ctx>)> {
    match owned::charges(ctx, mol, basis, density, grid, spec) {
        Ok(owned) => {
            let (data, memory) = owned.into_parts();
            Ok((
                HirshfeldIResult::Computed {
                    data: Box::new(data),
                },
                Some(memory),
            ))
        }
        Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => Err(error),
        Err(error) => Ok((HirshfeldIResult::Unavailable { error }, None)),
    }
}

pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task
        .charges
        .as_deref()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("hirshfeld-i"))
}

pub(crate) fn is_current(result: &CalcResult, spec: &JobSpec) -> bool {
    if !requested(spec) {
        return result
            .props
            .as_ref()
            .is_none_or(|p| p.hirshfeld_i.is_none());
    }
    let Some(HirshfeldIResult::Computed { data }) =
        result.props.as_ref().and_then(|p| p.hirshfeld_i.as_ref())
    else {
        return false;
    };
    controls_current(data, spec) && current_record(data, spec).unwrap_or(false)
}

fn controls_current(data: &HirshfeldIBlock, spec: &JobSpec) -> bool {
    let Ok(controls) = settings(spec.task.hirshfeld_i.unwrap_or_default()) else {
        return false;
    };
    data.method == METHOD
        && data.converged
        && data.max_iterations == controls.max_iterations
        && data.convergence.to_bits() == controls.convergence.to_bits()
        && data.mixing.to_bits() == controls.mixing.to_bits()
        && data.residual.is_finite()
        && data.residual <= controls.convergence
        && data.unassigned_electrons <= controls.convergence
}

// These are record-consistency checks, not a re-integration or accuracy claim.
fn current_record(data: &HirshfeldIBlock, spec: &JobSpec) -> Result<bool> {
    let mol = crate::settings::molecule_of(spec)?;
    let basis = qemicore_basis::library::canonical_name(&spec.method.basis)?;
    record_is_current(data, spec, &mol, basis)
}

// Retained callers already have an admitted molecule and canonical basis name.
// Avoid another basis parse in the bounded cache guard. Ordinary cache checks
// also use the registry name and retain the existing convergence policy.
pub(crate) fn record_is_current(
    data: &HirshfeldIBlock,
    spec: &JobSpec,
    mol: &Molecule,
    basis: &str,
) -> Result<bool> {
    let grid = crate::settings::resolve_grid(spec.task.charge_grid.as_ref())?;
    crate::becke::validate_grid(grid)?;
    if !controls_current(data, spec)
        || data.density != "scf-spin-summed"
        || data.geometry_hash != mol.content_hash()?.to_string()
        || data.basis != basis
        || data.grid != crate::becke::grid_spec(grid)?
        || data.points == 0
        || data.points > grid.max_points(mol.len())?
        || data.iterations == 0
        || data.iterations > data.max_iterations
        || data.charges.len() != mol.len()
        || data.populations.len() != mol.len()
        || data.reference_populations.len() != mol.len()
        || data.expected_electrons.to_bits() != f64::from(mol.n_electrons()?).to_bits()
        || [
            data.electrons,
            data.promolecule_electrons,
            data.unassigned_electrons,
            data.residual,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.0)
        || data.references.is_empty()
        || data.references.len() > 5 * mol.len()
    {
        return Ok(false);
    }
    if !references_current(data, mol)? {
        return Ok(false);
    }
    Ok(populations_current(data, mol))
}

fn references_current(data: &HirshfeldIBlock, mol: &Molecule) -> Result<bool> {
    let mut previous = None;
    for reference in &data.references {
        let key = (reference.z, reference.electrons);
        if previous.is_some_and(|p| p >= key)
            || !mol.atoms.iter().any(|a| a.z == reference.z)
            || reference.electrons < reference.z.saturating_sub(2)
            || reference.electrons > (reference.z + 2).min(20)
            || reference.multiplicity != atomic::multiplicity(reference.electrons)?
            || !reference.energy_hartree.is_finite()
            || !reference.density_electrons.is_finite()
            || (reference.density_electrons - f64::from(reference.electrons)).abs()
                > 1e-7 * f64::from(reference.electrons).max(1.0)
            || (reference.electrons == 0
                && (reference.iterations != 0
                    || reference.residual.is_some()
                    || reference.energy_hartree != 0.0))
            || (reference.electrons != 0
                && (reference.iterations == 0
                    || reference.iterations > 256
                    || reference.residual.is_none_or(|r| !r.is_finite() || r < 0.0)))
        {
            return Ok(false);
        }
        previous = Some(key);
    }
    Ok(true)
}

fn populations_current(data: &HirshfeldIBlock, mol: &Molecule) -> bool {
    let mut residual = 0.0_f64;
    let mut count = 0.0;
    for (a, atom) in mol.atoms.iter().enumerate() {
        let population = data.populations[a];
        let reference = data.reference_populations[a];
        if !population.is_finite()
            || population < 0.0
            || !reference.is_finite()
            || reference < f64::from(atom.z.saturating_sub(2))
            || reference > f64::from((atom.z + 2).min(20))
            || !data.charges[a].is_finite()
            || data.charges[a].to_bits() != (f64::from(atom.z) - population).to_bits()
        {
            return false;
        }
        for endpoint in [reference.floor(), reference.ceil()] {
            if !data
                .references
                .iter()
                .any(|r| r.z == atom.z && f64::from(r.electrons).to_bits() == endpoint.to_bits())
            {
                return false;
            }
        }
        residual = residual.max((population - reference).abs());
        count += population;
    }
    residual.to_bits() == data.residual.to_bits()
        && (count + data.unassigned_electrons - data.electrons).abs()
            <= 1e-10 * data.electrons.max(1.0)
}

fn rounded(bytes: Option<usize>) -> Result<u64> {
    bytes
        .and_then(|v| v.checked_add((1 << 20) - 1))
        .map(|v| (v >> 20) << 20)
        .filter(|&v| isize::try_from(v).is_ok())
        .and_then(|v| u64::try_from(v).ok())
        .ok_or_else(|| invalid("workspace size overflow"))
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "hirshfeld_i".into(),
        message: message.into(),
    }
}
fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "native Hirshfeld-I".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
