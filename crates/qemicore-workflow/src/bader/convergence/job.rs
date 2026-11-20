//! Job dispatch and cheap structural cache checks, not physical recomputation.
use super::{Analysis, Changes, METHOD, Sample, Settings, Stop, analyze, assess, plan, sample_of};
use crate::bader::{MolecularGrid, invalid};
use qemicore_basis::BasisSet;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        bader::{BaderBlock, BaderSpec},
        bader_convergence::{BaderConvergenceInfo, BaderConvergenceSpec},
    },
    units::Length,
};
use qemicore_mol::Molecule;
use qemicore_props::bader::Grid;
use qemicore_tensor::dense::Matrix;

pub(in crate::bader) fn settings(initial: BaderSpec, controls: BaderConvergenceSpec) -> Settings {
    Settings {
        initial,
        population_tolerance: controls.population_tolerance,
        count_tolerance: controls.count_tolerance,
        expansion_cells: controls.expansion_cells,
        max_rounds: controls.max_rounds,
        consecutive_rounds: controls.consecutive_rounds,
    }
}

pub(crate) fn job_workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    functions: usize,
    initial: BaderSpec,
    controls: Option<BaderConvergenceSpec>,
) -> Result<u64> {
    match controls {
        Some(controls) => super::workspace_bytes(ctx, mol, functions, settings(initial, controls)),
        None => crate::bader::workspace_bytes(ctx, mol, functions, initial),
    }
}

/// Existing grid-domain maximum and full requested history, without building
/// grids. Used by staged optimization; actual geometry validation still applies.
pub(crate) fn geometry_bound_job_workspace_bytes(
    functions: usize,
    atoms: usize,
    initial: BaderSpec,
    controls: Option<BaderConvergenceSpec>,
) -> Result<u64> {
    crate::bader::canonical(initial)?;
    if !(1..=crate::bader::MAX_ATOMS).contains(&atoms) {
        return Err(invalid("Bader atom count outside native domain"));
    }
    let grid = super::grid_workspace_bytes(qemicore_props::bader::MAX_POINTS, functions, atoms)?;
    match controls {
        Some(controls) => {
            let settings = settings(initial, controls);
            super::validate(settings)?;
            grid.checked_add(super::retained_bytes(atoms, settings.max_rounds)?)
                .ok_or_else(|| invalid("Bader whole-geometry workspace overflow"))
        }
        None => Ok(grid),
    }
}

pub(crate) fn analyze_job(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
    initial: BaderSpec,
    controls: BaderConvergenceSpec,
) -> Result<BaderBlock> {
    Ok(into_job(
        analyze(ctx, mol, basis, density, spins, settings(initial, controls))?,
        controls,
    ))
}

pub(in crate::bader) fn into_job(
    analysis: Analysis<'_>,
    controls: BaderConvergenceSpec,
) -> BaderBlock {
    let Analysis {
        method,
        stop,
        mut data,
        history,
        _storage,
    } = analysis;
    data.convergence = Some(BaderConvergenceInfo {
        method: method.into(),
        settings: controls.into(),
        stop,
        history,
    });
    data
}

pub(in crate::bader) fn current(
    ctx: &Ctx,
    mol: &Molecule,
    initial: BaderSpec,
    controls: BaderConvergenceSpec,
    data: &BaderBlock,
) -> Result<Option<MolecularGrid>> {
    let Some(info) = &data.convergence else {
        return Ok(None);
    };
    if info.method != METHOD
        || info.settings != controls.into()
        || info.stop != Stop::Converged
        || info.history.is_empty()
        || info.history.len() > controls.max_rounds
    {
        return Ok(None);
    }
    let settings = settings(initial, controls);
    let plan = plan(ctx, mol, settings)?;
    if info.history.len() > plan.rounds.len() {
        return Ok(None);
    }
    let mut streak = 0;
    for (index, round) in info.history.iter().enumerate() {
        ctx.check_cancelled()?;
        for (sample, grid) in round.samples.iter().zip(&plan.rounds[index]) {
            if !sample_current(sample, grid, mol.len(), data.spin.is_some()) {
                return Ok(None);
            }
        }
        let expected = assess(round.samples.clone(), settings);
        if round.passed != expected.passed
            || changes_bits(round.charge_changes) != changes_bits(expected.charge_changes)
            || changes_bits(round.spin_changes) != changes_bits(expected.spin_changes)
        {
            return Ok(None);
        }
        streak = if round.passed { streak + 1 } else { 0 };
        if (streak >= settings.consecutive_rounds) != (index + 1 == info.history.len()) {
            return Ok(None);
        }
        if index > 0 && !same_sample(&round.samples[0], &info.history[index - 1].samples[3]) {
            return Ok(None);
        }
    }
    let index = info.history.len() - 1;
    let grid = plan.rounds[index][3].clone();
    if !same_sample(&info.history[index].samples[3], &sample_of(&grid, data)) {
        return Ok(None);
    }
    Ok(Some(MolecularGrid {
        origin: grid
            .point(0)
            .ok_or_else(|| invalid("empty cached convergence grid"))?
            .map(Length::as_bohr),
        counts: grid.counts(),
        grid,
    }))
}

fn changes_bits(value: Option<Changes>) -> Option<(u64, u64)> {
    value.map(|v| (v.spacing.to_bits(), v.extent.to_bits()))
}

fn sample_current(sample: &Sample, grid: &Grid, atoms: usize, spin: bool) -> bool {
    let valid_values = |values: &[Option<f64>]| {
        values.len() == atoms && values.iter().all(|v| v.is_none_or(f64::is_finite))
    };
    sample.bounds_bohr.map(|p| p.map(f64::to_bits))
        == grid.cell_bounds().map(|p| p.map(|v| v.as_bohr().to_bits()))
        && sample.spacing_bohr.to_bits() == grid.spacing()[0].as_bohr().to_bits()
        && sample.counts == grid.counts()
        && valid_values(&sample.charges)
        && sample.spin.is_some() == spin
        && sample.spin_difference.is_some() == spin
        && sample.spin.as_ref().is_none_or(|v| valid_values(v))
        && sample.spin_difference.is_none_or(f64::is_finite)
        && [
            sample.electron_difference,
            sample.partition_difference,
            sample.unassigned_electrons,
            sample.boundary_electrons,
        ]
        .iter()
        .all(|v| v.is_finite())
        && sample.unassigned_electrons >= 0.
        && sample.boundary_electrons >= 0.
        && sample.unassigned_basins <= crate::bader::MAX_BASINS
}

fn same_values(a: &[Option<f64>], b: &[Option<f64>]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(a, b)| a.map(f64::to_bits) == b.map(f64::to_bits))
}

fn same_sample(a: &Sample, b: &Sample) -> bool {
    a.bounds_bohr.map(|p| p.map(f64::to_bits)) == b.bounds_bohr.map(|p| p.map(f64::to_bits))
        && a.spacing_bohr.to_bits() == b.spacing_bohr.to_bits()
        && a.counts == b.counts
        && same_values(&a.charges, &b.charges)
        && match (&a.spin, &b.spin) {
            (Some(a), Some(b)) => same_values(a, b),
            (None, None) => true,
            _ => false,
        }
        && a.electron_difference.to_bits() == b.electron_difference.to_bits()
        && a.spin_difference.map(f64::to_bits) == b.spin_difference.map(f64::to_bits)
        && a.partition_difference.to_bits() == b.partition_difference.to_bits()
        && a.unassigned_electrons.to_bits() == b.unassigned_electrons.to_bits()
        && a.unassigned_basins == b.unassigned_basins
        && a.boundary_electrons.to_bits() == b.boundary_electrons.to_bits()
}
