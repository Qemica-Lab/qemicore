//! Independent finite-box and spacing convergence of supplied native densities.
//!
//! Each round evaluates coarse/fine spacing in small/large physical boxes.
//! Both spacing comparisons and both box comparisons must pass, including
//! atom-resolved spin when present. Raw count/partition checks and complete
//! geometric assignments are also required. This is measured numerical
//! stability, not a continuum, topology, basis or chemical-error certificate.
use super::{MolecularGrid, charges_on_grid, grid_workspace_bytes, invalid, molecular_grid};
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::bader::{BaderBlock, BaderSpec},
    units::Length,
};
use qemicore_mol::Molecule;
use qemicore_props::bader::Grid;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

mod job;
pub(super) use job::current;
pub(crate) use job::geometry_bound_job_workspace_bytes;
pub(crate) use job::{analyze_job, job_workspace_bytes};
pub(super) use job::{into_job, settings as job_settings};
pub use qemicore_common::schema::bader_convergence::{
    BaderConvergenceChanges as Changes, BaderConvergenceRound as Round,
    BaderConvergenceSample as Sample, BaderConvergenceStop as Stop,
};

/// Versioned four-corner comparison and deterministic refinement schedule.
pub const METHOD: &str = "bader-independent-box-spacing/1";

/// Explicit convergence controls; no default numerical accuracy is implied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Initial molecular grid and fixed geometric association radius.
    pub initial: BaderSpec,
    /// Maximum atomic charge/spin change in electrons for each comparison.
    pub population_tolerance: f64,
    /// Maximum absolute total-electron/spin and partition discrepancy.
    pub count_tolerance: f64,
    /// Cells added on each side in units of the initial spacing, per round.
    /// All axes grow by this fixed physical distance as spacing is halved.
    pub expansion_cells: usize,
    /// Maximum complete four-grid rounds, in 1..=8.
    pub max_rounds: usize,
    /// Required consecutive passing rounds, in 1..=max_rounds.
    pub consecutive_rounds: usize,
}

/// Retained final basin report plus all compact convergence evidence.
/// The memory reservation follows this result's lifetime.
#[derive(Debug)]
pub struct Analysis<'a> {
    /// Controller convention, separate from the basin partition convention.
    pub method: &'static str,
    /// Explicit successful or unsuccessful termination.
    pub stop: Stop,
    /// Fine-expanded result from the last complete round. `padding_bohr`
    /// retains the initial requested margin; history records actual cell faces.
    pub data: BaderBlock,
    /// Complete four-corner evidence, in evaluation order.
    pub history: Vec<Round>,
    _storage: Reservation<'a>,
}

struct Plan {
    rounds: Vec<[Grid; 4]>,
    limit: Option<QError>,
}

fn validate(settings: Settings) -> Result<()> {
    super::canonical(settings.initial)?;
    if [settings.population_tolerance, settings.count_tolerance]
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.)
        || settings.expansion_cells == 0
        || !(1..=8).contains(&settings.max_rounds)
        || !(1..=settings.max_rounds).contains(&settings.consecutive_rounds)
    {
        return Err(invalid(
            "convergence requires positive finite tolerances, positive expansion_cells, 1..=8 rounds and 1..=max_rounds consecutive passes",
        ));
    }
    Ok(())
}

fn corners(base: &Grid, cells: usize) -> Result<[Grid; 4]> {
    let fine = base.subdivide([2; 3])?;
    let expanded = base.expanded([cells; 3])?;
    let fine_expanded = expanded.subdivide([2; 3])?;
    Ok([base.clone(), fine, expanded, fine_expanded])
}

fn plan(ctx: &Ctx, mol: &Molecule, settings: Settings) -> Result<Plan> {
    ctx.check_cancelled()?;
    validate(settings)?;
    let mut base = molecular_grid(ctx, mol, settings.initial)?.grid;
    let mut rounds = Vec::with_capacity(settings.max_rounds);
    for round in 0..settings.max_rounds {
        ctx.check_cancelled()?;
        let next = settings
            .expansion_cells
            .checked_mul(1 << round)
            .ok_or_else(|| invalid("convergence box expansion overflow"))
            .and_then(|cells| corners(&base, cells));
        match next {
            Ok(grids) => {
                base = grids[3].clone();
                rounds.push(grids);
            }
            Err(error) if rounds.is_empty() => return Err(error),
            Err(error) => {
                return Ok(Plan {
                    rounds,
                    limit: Some(error),
                });
            }
        }
    }
    Ok(Plan {
        rounds,
        limit: None,
    })
}

fn retained_bytes(atoms: usize, rounds: usize) -> Result<u64> {
    // All summaries + planned grids + one full report, including bounded
    // diagnostic strings. Round to MiB to retain budget accounting on return.
    let bytes = atoms
        .checked_mul(64)
        .and_then(|n| n.checked_add(4096))
        .and_then(|n| n.checked_mul(4 * rounds))
        .and_then(|n| {
            n.checked_add(
                super::MAX_BASINS * (size_of::<qemicore_common::schema::bader::BaderBasin>() + 128),
            )
        })
        .and_then(|n| n.checked_add(2 * (1 << 20) - 1))
        .and_then(|n| u64::try_from((n >> 20) << 20).ok());
    bytes.ok_or_else(|| invalid("convergence history size overflow"))
}

fn planned_bytes(plan: &Plan, functions: usize, atoms: usize) -> Result<u64> {
    let mut peak = 0;
    for grids in &plan.rounds {
        peak = peak.max(grid_workspace_bytes(grids[3].len(), functions, atoms)?);
    }
    peak.checked_add(retained_bytes(atoms, plan.rounds.len())?)
        .ok_or_else(|| invalid("convergence peak size overflow"))
}

/// Conservative peak for the structurally admissible schedule prefix, including
/// retained history/output. Caller-owned basis/densities are additional.
/// Admission never chooses a looser schedule to fit available memory.
///
/// # Errors
/// Refuses invalid settings/geometry, an inadmissible first round, overflow and
/// cancellation. A later grid-domain limit is returned by [`analyze`].
pub fn workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    functions: usize,
    settings: Settings,
) -> Result<u64> {
    planned_bytes(&plan(ctx, mol, settings)?, functions, mol.len())
}

/// Refine a fixed supplied density without rerunning SCF. Both grid spacing and
/// box extent are tested independently in every round. No rescaling, tail
/// extrapolation, fallback assignment or accuracy certificate is introduced.
/// Existing fixed-grid jobs and defaults are unchanged.
///
/// # Errors
/// Refuses malformed density/basis/geometry/controls, inadmissible initial
/// grids, insufficient memory, sampling/partition failures and cancellation.
/// Later structural grid limits return an explicitly nonconverged analysis;
/// numerical/sampling failures never become a successful partial result.
pub fn analyze<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
    settings: Settings,
) -> Result<Analysis<'a>> {
    let plan = plan(ctx, mol, settings)?;
    super::validate_density(ctx, mol, basis, density, spins)?;
    analyze_planned(
        ctx,
        mol,
        basis.n_functions(),
        settings,
        &plan,
        |ctx, grid| charges_on_grid(ctx, mol, basis, density, spins, settings.initial, grid),
    )
}

pub(super) fn analyze_with<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    functions: usize,
    settings: Settings,
    calculate: impl Fn(&Ctx, &MolecularGrid) -> Result<BaderBlock>,
) -> Result<Analysis<'a>> {
    analyze_planned(
        ctx,
        mol,
        functions,
        settings,
        &plan(ctx, mol, settings)?,
        calculate,
    )
}

fn analyze_planned<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    functions: usize,
    settings: Settings,
    plan: &Plan,
    calculate: impl Fn(&Ctx, &MolecularGrid) -> Result<BaderBlock>,
) -> Result<Analysis<'a>> {
    ctx.memory()
        .check(planned_bytes(plan, functions, mol.len())?)?;
    let storage = Reservation::new(ctx, retained_bytes(mol.len(), plan.rounds.len())?)?;
    let stage = ctx.stage("population/bader/convergence");
    let work = stage.ctx();
    let mut history = Vec::with_capacity(plan.rounds.len());
    let mut streak = 0;
    for (index, grids) in plan.rounds.iter().enumerate() {
        let (round, data) = evaluate(work, settings, grids, &calculate)?;
        streak = if round.passed { streak + 1 } else { 0 };
        history.push(round);
        let converged = streak >= settings.consecutive_rounds;
        work.progress(
            Some((index + 1) as u64),
            None,
            Some((index + 1) as f64 / plan.rounds.len() as f64),
        );
        work.check_cancelled()?;
        if converged || index + 1 == plan.rounds.len() {
            let stop = if converged {
                Stop::Converged
            } else {
                plan.limit.clone().map_or(Stop::RoundLimit, Stop::GridLimit)
            };
            drop(stage);
            ctx.check_cancelled()?;
            return Ok(Analysis {
                method: METHOD,
                stop,
                data,
                history,
                _storage: storage,
            });
        }
        // Drop the full report before the next grid; only compact evidence lives.
    }
    Err(invalid("convergence requires at least one complete round"))
}

fn evaluate(
    ctx: &Ctx,
    settings: Settings,
    grids: &[Grid; 4],
    calculate: &impl Fn(&Ctx, &MolecularGrid) -> Result<BaderBlock>,
) -> Result<(Round, BaderBlock)> {
    let mut samples = Vec::with_capacity(4);
    for (index, grid) in grids.iter().enumerate() {
        let molecular = MolecularGrid {
            origin: grid
                .point(0)
                .ok_or_else(|| invalid("empty convergence grid"))?
                .map(Length::as_bohr),
            counts: grid.counts(),
            grid: grid.clone(),
        };
        let data = calculate(ctx, &molecular)?;
        samples.push(sample_of(grid, &data));
        ctx.progress(Some(index as u64), Some(data.electron_difference), None);
        ctx.check_cancelled()?;
        if index == 3 {
            let samples = samples
                .try_into()
                .map_err(|_| invalid("incomplete convergence round"))?;
            return Ok((assess(samples, settings), data));
        }
    }
    Err(invalid("incomplete convergence round"))
}

fn sample_of(grid: &Grid, data: &BaderBlock) -> Sample {
    Sample {
        bounds_bohr: grid.cell_bounds().map(|p| p.map(Length::as_bohr)),
        spacing_bohr: data.spacing_bohr,
        counts: data.counts,
        charges: data.charges.clone(),
        spin: data.spin.clone(),
        electron_difference: data.electron_difference,
        spin_difference: data
            .integrated_spin
            .zip(data.expected_spin)
            .map(|(a, b)| a - b),
        partition_difference: data.partition_difference,
        unassigned_electrons: data.unassigned_electrons,
        unassigned_basins: data.basins.iter().filter(|b| b.atom.is_none()).count(),
        boundary_electrons: data.boundary_electrons,
    }
}

fn changes(values: [&[Option<f64>]; 4]) -> Option<Changes> {
    if values.iter().any(|v| {
        v.len() != values[0].len()
            || v.is_empty()
            || v.iter().any(|x| x.is_none_or(|x| !x.is_finite()))
    }) {
        return None;
    }
    let difference = |a: usize, b: usize| -> Option<f64> {
        values[a]
            .iter()
            .zip(values[b])
            .try_fold(0.0_f64, |max, (x, y)| {
                let d = ((*x)? - (*y)?).abs();
                d.is_finite().then_some(max.max(d))
            })
    };
    Some(Changes {
        spacing: difference(0, 1)?.max(difference(2, 3)?),
        extent: difference(0, 2)?.max(difference(1, 3)?),
    })
}

fn assess(samples: [Sample; 4], settings: Settings) -> Round {
    let charge_changes = changes(samples.each_ref().map(|s| s.charges.as_slice()));
    let spin_changes = match samples.each_ref().map(|s| s.spin.as_deref()) {
        [Some(a), Some(b), Some(c), Some(d)] => changes([a, b, c, d]),
        _ => None,
    };
    let small = |c: Changes| {
        c.spacing <= settings.population_tolerance && c.extent <= settings.population_tolerance
    };
    let count_ok = |v: f64| v.is_finite() && v.abs() <= settings.count_tolerance;
    let has_spin = samples.iter().any(|s| s.spin.is_some());
    let passed = charge_changes.is_some_and(small)
        && (!has_spin || spin_changes.is_some_and(small))
        && samples.iter().all(|s| {
            s.unassigned_basins == 0
                && count_ok(s.electron_difference)
                && count_ok(s.partition_difference)
                && count_ok(s.unassigned_electrons)
                && if has_spin {
                    s.spin_difference.is_some_and(count_ok)
                } else {
                    s.spin_difference.is_none()
                }
        });
    Round {
        samples,
        charge_changes,
        spin_changes,
        passed,
    }
}

#[cfg(test)]
mod tests;
