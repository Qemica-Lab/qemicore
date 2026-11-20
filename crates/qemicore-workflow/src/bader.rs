//! Native molecular Bader populations with explicit geometric association.
//!
//! This uses the supplied SCF reference density, not neutral free atoms or an
//! external program. Every sample of a maximum plateau must belong to exactly
//! one nucleus-centered association ball, and all must name the same atom.
//! Boundary maxima and multiple maxima assigned to one atom remain unresolved.
//! This rule is geometric, not a certification of continuous density topology.
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::bader::{BaderBasin, BaderBlock, BaderSpec},
    units::Length,
};
use qemicore_dft::basis_eval::Gaussian;
use qemicore_mol::Molecule;
use qemicore_props::{
    bader::{self, Grid, Partition},
    field,
};
use qemicore_tensor::{dense::Matrix, reduce, workspace::Reservation};

pub mod convergence;
pub mod owned;
mod source;
pub mod x2c;

/// Versioned core flux/plateau convention and molecular association policy.
pub const METHOD: &str = "yu-trinkle-closed-box-plateaus-unique-radius/1";
const CHUNK: usize = 256;
const MAX_ATOMS: usize = 128;
const MAX_BASINS: usize = 4096;

/// Validate and materialize the independent controls.
///
/// # Errors
/// Refuses nonpositive/nonfinite lengths. Grid size is validated separately
/// against the actual geometry, not by an arbitrary accuracy threshold.
pub fn canonical(settings: BaderSpec) -> Result<BaderSpec> {
    for length in [
        settings.spacing,
        settings.padding,
        settings.association_radius,
    ] {
        if !length.as_bohr().is_finite() || length.as_bohr() <= 0.0 {
            return Err(invalid(
                "spacing, padding and association_radius must be finite positive lengths",
            ));
        }
    }
    Ok(settings)
}

struct MolecularGrid {
    grid: Grid,
    origin: [f64; 3],
    counts: [usize; 3],
}
fn molecular_grid(ctx: &Ctx, mol: &Molecule, settings: BaderSpec) -> Result<MolecularGrid> {
    ctx.check_cancelled()?;
    canonical(settings)?;
    mol.validate()?;
    if mol.is_empty() || mol.len() > MAX_ATOMS {
        return Err(invalid("requires 1..=128 atoms"));
    }
    let h = settings.spacing.as_bohr();
    let padding = settings.padding.as_bohr();
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for atom in &mol.atoms {
        ctx.check_cancelled()?;
        for (a, c) in [atom.position.x, atom.position.y, atom.position.z]
            .into_iter()
            .enumerate()
        {
            low[a] = low[a].min(c - padding);
            high[a] = high[a].max(c + padding);
        }
    }
    let mut counts = [0; 3];
    for a in 0..3 {
        let steps = ((high[a] - low[a]) / h).ceil();
        if !steps.is_finite() || steps < 1.0 || steps >= bader::MAX_POINTS as f64 {
            return Err(invalid(
                "molecular grid extent exceeds the native grid domain",
            ));
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "finite positive integral count bounded by MAX_POINTS"
        )]
        {
            counts[a] = steps as usize + 1;
        }
    }
    let grid = Grid::new(low.map(Length::bohr), [settings.spacing; 3], counts)?;
    Ok(MolecularGrid {
        grid,
        origin: low,
        counts,
    })
}

fn retained(points: usize, functions: usize, atoms: usize) -> Result<u64> {
    // Density + reusable spin/ones buffer, three basin fields, association
    // buffers, output records and their bounded diagnostic strings. All are
    // admitted for the worst case of one basin per point, with no Vec growth.
    let width = size_of::<BaderBasin>() + 128;
    points
        .checked_mul(width)
        .and_then(|n| {
            functions
                .checked_mul(functions)?
                .checked_mul(8)?
                .checked_add(n)
        })
        .and_then(|n| {
            n.checked_add(atoms * 4096 + CHUNK * size_of::<[Length; 3]>() + 4096 + (1 << 20) - 1)
        })
        .filter(|&n| isize::try_from(n).is_ok())
        .and_then(|n| u64::try_from((n >> 20) << 20).ok())
        .ok_or_else(|| invalid("molecular Bader workspace overflow"))
}

/// Conservative additional peak for sampling, partition and result assembly.
/// Caller-owned matrices/basis and SCF workspace are additional.
///
/// # Errors
/// Refuses invalid geometry/settings, grid bounds and size overflow.
pub fn workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    functions: usize,
    settings: BaderSpec,
) -> Result<u64> {
    let g = molecular_grid(ctx, mol, settings)?;
    grid_workspace_bytes(g.grid.len(), functions, mol.len())
}

fn grid_workspace_bytes(n: usize, functions: usize, atoms: usize) -> Result<u64> {
    retained(n, functions, atoms)?
        .checked_add(bader::partition_bytes(n)?)
        .and_then(|v| v.checked_add(bader::integration_bytes::<f64>(n).ok()?))
        .and_then(|v| v.checked_add(field::workspace_bytes::<f64>(functions).ok()?))
        .ok_or_else(|| invalid("molecular Bader peak overflow"))
}

// Native job handoff: up to eight live AO-sized reference/diagnostic matrices
// (spin densities, coefficients, total density, overlap and stability vectors).
// Direct callers own their inputs; the execution layer reserves this allowance.
pub(crate) fn reference_bytes(functions: usize) -> Result<u64> {
    functions
        .checked_mul(functions)
        .and_then(|n| n.checked_mul(64))
        .and_then(|n| n.checked_add(4096 + (1 << 20) - 1))
        .filter(|&n| isize::try_from(n).is_ok())
        .and_then(|n| u64::try_from((n >> 20) << 20).ok())
        .ok_or_else(|| invalid("Bader reference handoff size overflow"))
}

/// Integrate native total and optional alpha/beta AO densities, retaining every
/// basin even when geometric association cannot produce an atomic charge.
/// No rescaling, core reconstruction, physical accuracy claim or nearest-atom
/// fallback is performed. The returned record is admission-only after return.
///
/// # Errors
/// Refuses malformed Gaussian density/basis/geometry/spin inputs, negative
/// sampled total density, excessive grids/workspace, numeric errors and
/// cancellation. This does not accept a picture-changed X2C density contract.
pub fn charges(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
    settings: BaderSpec,
) -> Result<BaderBlock> {
    ctx.check_cancelled()?;
    let grid = molecular_grid(ctx, mol, settings)?;
    charges_on_grid(ctx, mol, basis, density, spins, settings, &grid)
}

fn charges_on_grid(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
    settings: BaderSpec,
    grid: &MolecularGrid,
) -> Result<BaderBlock> {
    ctx.check_cancelled()?;
    validate_density(ctx, mol, basis, density, spins)?;
    let gaussian = Gaussian::new(ctx, basis)?;
    let source = source::GaussianSource {
        gaussian,
        density,
        spins,
    };
    assemble(ctx, mol, &source, settings, grid)
}

fn assemble(
    ctx: &Ctx,
    mol: &Molecule,
    source: &impl source::Source,
    settings: BaderSpec,
    grid: &MolecularGrid,
) -> Result<BaderBlock> {
    ctx.check_cancelled()?;
    let functions = source.functions();
    let occupation = mol.occupation()?;
    let n = grid.grid.len();
    ctx.memory()
        .check(grid_workspace_bytes(n, functions, mol.len())?)?;
    let _memory = Reservation::new(ctx, retained(n, functions, mol.len())?)?;
    let parent = ctx;
    let stage = ctx.stage("population/bader");
    let ctx = stage.ctx();
    let mut rho = vec![0.; n];
    source.sample_total(ctx, &grid.grid, &mut rho)?;
    let mut buffer = vec![1.; n];
    if source.has_spin() {
        source.sample_spin(ctx, &grid.grid, &mut buffer)?;
    }
    let partition = Partition::new(ctx, &grid.grid, &rho)?;
    let count = partition.basins().len();
    if count > MAX_BASINS {
        return Err(invalid(
            "molecular reports support at most 4096 basins; no basins were dropped or merged",
        ));
    }
    let mut populations = vec![0.; count];
    let mut volumes = vec![0.; count];
    partition.integrate_into(ctx, &rho, &mut populations)?;
    let mut spin = source.has_spin().then(|| vec![0.; count]);
    let integrated_spin = if let Some(spin) = spin.as_mut() {
        partition.integrate_into(ctx, &buffer, spin)?;
        Some(integral(ctx, &buffer, grid.grid.cell_volume())?)
    } else {
        None
    };
    buffer.fill(1.);
    partition.integrate_into(ctx, &buffer, &mut volumes)?;
    let (owners, issues) = associate(
        ctx,
        mol,
        &grid.grid,
        &partition,
        settings.association_radius,
    )?;
    let mut charges = vec![None; mol.len()];
    let mut atom_spin = source.has_spin().then(|| vec![None; mol.len()]);
    let mut basins = Vec::with_capacity(count);
    for (i, basin) in partition.basins().iter().enumerate() {
        ctx.check_cancelled()?;
        if let Some(a) = owners[i] {
            charges[a] = Some(finite(f64::from(mol.atoms[a].z) - populations[i])?);
            if let (Some(values), Some(spin)) = (&mut atom_spin, &spin) {
                values[a] = Some(spin[i]);
            }
        }
        basins.push(BaderBasin {
            representative: basin.representative,
            position_bohr: position_bohr(&grid.grid, basin.representative)?,
            maximum_points: basin.maximum_points,
            maximum_density: basin.maximum_density,
            boundary_maximum: basin.boundary_maximum,
            atom: owners[i],
            assignment: issues[i].into(),
            population: populations[i],
            volume_bohr3: volumes[i],
            spin: spin.as_ref().map(|s| s[i]),
        });
    }
    let electrons = integral(ctx, &rho, grid.grid.cell_volume())?;
    let sum_basins = integral(ctx, &populations, 1.)?;
    let unassigned_electrons = unassigned_electrons(ctx, &basins)?;
    let (boundary_electrons, boundary_max_density) = boundary(ctx, grid, &rho)?;
    ctx.check_cancelled()?;
    let result = BaderBlock {
        method: METHOD.into(),
        density: source.label().into(),
        geometry_hash: mol.content_hash()?.to_hex(),
        origin_bohr: grid.origin,
        spacing_bohr: grid.grid.spacing()[0].as_bohr(),
        padding_bohr: settings.padding.as_bohr(),
        association_radius_bohr: settings.association_radius.as_bohr(),
        counts: grid.counts,
        points: n,
        plateau_points: partition.plateau_points(),
        basins,
        charges,
        spin: atom_spin,
        electrons,
        expected_electrons: occupation.total() as f64,
        electron_difference: finite(electrons - occupation.total() as f64)?,
        partition_difference: finite(sum_basins - electrons)?,
        unassigned_electrons: finite(unassigned_electrons)?,
        boundary_electrons: finite(boundary_electrons)?,
        boundary_max_density,
        integrated_spin,
        expected_spin: source.has_spin().then_some(occupation.unpaired() as f64),
        convergence: None,
    };
    drop(partition);
    drop(stage);
    parent.check_cancelled()?;
    Ok(result)
}

fn position_bohr(grid: &Grid, index: usize) -> Result<[f64; 3]> {
    grid.point(index)
        .ok_or_else(|| invalid("invalid maximum index"))
        .map(|p| p.map(Length::as_bohr))
}

fn unassigned_electrons(ctx: &Ctx, basins: &[BaderBasin]) -> Result<f64> {
    reduce::try_sum_in_order(
        0.,
        basins.iter().enumerate().map(|(i, b)| {
            check(ctx, i)?;
            Ok(if b.atom.is_none() { b.population } else { 0. })
        }),
    )
}

fn spin_difference(ctx: &Ctx, alpha: &Matrix<f64>, beta: &Matrix<f64>) -> Result<Matrix<f64>> {
    let mut difference = Matrix::square(alpha.rows());
    for i in 0..alpha.rows() {
        ctx.check_cancelled()?;
        for j in 0..alpha.rows() {
            difference.set(i, j, alpha.get(i, j) - beta.get(i, j));
        }
    }
    Ok(difference)
}

fn validate_density(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
) -> Result<()> {
    crate::becke::validate_density(ctx, mol, basis, density, spins).map_err(|e| match e {
        QError::InvalidInput { field, message } => QError::InvalidInput {
            field: field.replace("becke.", "bader."),
            message,
        },
        other => other,
    })?;
    for matrix in [Some(density), spins.map(|s| s.0), spins.map(|s| s.1)]
        .into_iter()
        .flatten()
    {
        for i in 0..matrix.rows() {
            ctx.check_cancelled()?;
            for j in 0..i {
                if matrix.get(i, j).partial_cmp(&matrix.get(j, i))
                    != Some(std::cmp::Ordering::Equal)
                {
                    return Err(invalid(
                        "sampling requires exactly symmetric total and spin density matrices",
                    ));
                }
            }
        }
    }
    Ok(())
}

fn boundary(ctx: &Ctx, grid: &MolecularGrid, rho: &[f64]) -> Result<(f64, f64)> {
    let mut maximum = 0.0f64;
    let electrons = reduce::try_sum_in_order(
        0.,
        rho.iter().enumerate().map(|(i, &value)| {
            check(ctx, i)?;
            let c = [
                i / (grid.counts[1] * grid.counts[2]),
                i / grid.counts[2] % grid.counts[1],
                i % grid.counts[2],
            ];
            if (0..3).any(|a| c[a] == 0 || c[a] + 1 == grid.counts[a]) {
                maximum = maximum.max(value);
                finite(value * grid.grid.cell_volume())
            } else {
                Ok(0.)
            }
        }),
    )?;
    Ok((electrons, maximum))
}

pub(crate) fn analyze(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
    settings: BaderSpec,
    convergence: Option<qemicore_common::schema::bader_convergence::BaderConvergenceSpec>,
) -> qemicore_common::schema::bader::BaderResult {
    use qemicore_common::schema::bader::BaderResult;
    let calculate = || -> Result<_> {
        let _reference = Reservation::new(ctx, reference_bytes(basis.n_functions())?)?;
        match convergence {
            Some(controls) => {
                convergence::analyze_job(ctx, mol, basis, density, spins, settings, controls)
            }
            None => charges(ctx, mol, basis, density, spins, settings),
        }
    };
    match calculate() {
        Ok(data) => BaderResult::Computed {
            data: Box::new(data),
        },
        Err(error) => BaderResult::Unavailable { error },
    }
}

pub(crate) fn requested(spec: &qemicore_common::schema::job::JobSpec) -> bool {
    spec.task
        .charges
        .as_deref()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("bader"))
}

pub(crate) fn is_current(
    ctx: &Ctx,
    result: &qemicore_common::schema::result::CalcResult,
    spec: &qemicore_common::schema::job::JobSpec,
) -> bool {
    use qemicore_common::schema::bader::BaderResult;
    if !requested(spec) || crate::x2c::requested(spec) {
        return result.props.as_ref().is_none_or(|p| p.bader.is_none());
    }
    let Some(BaderResult::Computed { data }) = result.props.as_ref().and_then(|p| p.bader.as_ref())
    else {
        return false;
    };
    if data.spin.is_some() != result.props.as_ref().is_some_and(|p| p.spin.is_some()) {
        return false;
    }
    current_record(ctx, data, spec, "scf-spin-summed").unwrap_or(false)
}

pub(crate) fn current_record(
    ctx: &Ctx,
    data: &BaderBlock,
    spec: &qemicore_common::schema::job::JobSpec,
    density: &str,
) -> Result<bool> {
    ctx.check_cancelled()?;
    let _memory = Reservation::new(ctx, 1 << 20)?;
    let mol = crate::settings::molecule_of(spec)?;
    let settings = canonical(spec.task.bader.unwrap_or_default())?;
    let Some(grid) = current_grid(ctx, &mol, settings, spec.task.bader_convergence, data)? else {
        return Ok(false);
    };
    let occ = mol.occupation()?;
    if data.method != METHOD
        || data.density != density
        || data.geometry_hash != mol.content_hash()?.to_hex()
        || data.origin_bohr.map(f64::to_bits) != grid.origin.map(f64::to_bits)
        || data.counts != grid.counts
        || data.points != grid.grid.len()
        || data.spacing_bohr.to_bits() != grid.grid.spacing()[0].as_bohr().to_bits()
        || data.padding_bohr.to_bits() != settings.padding.as_bohr().to_bits()
        || data.association_radius_bohr.to_bits() != settings.association_radius.as_bohr().to_bits()
        || data.charges.len() != mol.len()
        || data.basins.is_empty()
        || data.basins.len() > data.points.min(MAX_BASINS)
        || data.plateau_points > data.points
        || data.expected_electrons.to_bits() != (occ.total() as f64).to_bits()
        || data.spin.as_ref().is_some_and(|s| s.len() != mol.len())
        || data.spin.is_some() != data.integrated_spin.is_some()
        || data.spin.is_some() != data.expected_spin.is_some()
        || data
            .expected_spin
            .is_some_and(|s| s.to_bits() != (occ.unpaired() as f64).to_bits())
    {
        return Ok(false);
    }
    let mut observed = vec![false; mol.len()];
    let mut previous = None;
    let mut maximum_points = 0usize;
    for (i, b) in data.basins.iter().enumerate() {
        check(ctx, i)?;
        if b.representative >= data.points
            || previous.is_some_and(|p| p >= b.representative)
            || b.maximum_points == 0
            || b.maximum_points > data.points
            || b.population < 0.
            || b.volume_bohr3 <= 0.
            || !b.population.is_finite()
            || !b.volume_bohr3.is_finite()
            || !b.maximum_density.is_finite()
            || b.maximum_density <= 0.
            || b.spin.is_some() != data.spin.is_some()
            || b.spin.is_some_and(|v| !v.is_finite())
            || b.position_bohr.map(f64::to_bits)
                != grid
                    .grid
                    .point(b.representative)
                    .ok_or_else(|| invalid("cached maximum index"))?
                    .map(|v| v.as_bohr().to_bits())
        {
            return Ok(false);
        }
        previous = Some(b.representative);
        maximum_points = maximum_points.saturating_add(b.maximum_points);
        if let Some(a) = b.atom {
            if a >= mol.len()
                || observed[a]
                || b.boundary_maximum
                || b.assignment != "unique_radius"
                || data.charges[a].is_none_or(|v| {
                    v.to_bits() != (f64::from(mol.atoms[a].z) - b.population).to_bits()
                })
                || data
                    .spin
                    .as_ref()
                    .is_some_and(|s| s[a].map(f64::to_bits) != b.spin.map(f64::to_bits))
            {
                return Ok(false);
            }
            observed[a] = true;
        } else if !matches!(
            b.assignment.as_str(),
            "boundary_maximum" | "outside_radius" | "ambiguous_plateau" | "multiple_maxima"
        ) || (b.boundary_maximum && b.assignment != "boundary_maximum")
        {
            return Ok(false);
        }
    }
    if maximum_points > data.points
        || observed.iter().enumerate().any(|(i, &v)| {
            v != data.charges[i].is_some()
                || data.spin.as_ref().is_some_and(|s| v != s[i].is_some())
        })
    {
        return Ok(false);
    }
    current_diagnostics(data)
}

fn current_grid(
    ctx: &Ctx,
    mol: &Molecule,
    settings: BaderSpec,
    controls: Option<qemicore_common::schema::bader_convergence::BaderConvergenceSpec>,
    data: &BaderBlock,
) -> Result<Option<MolecularGrid>> {
    if data.charges.len() != mol.len()
        || data.basins.len() > MAX_BASINS
        || data.spin.as_ref().is_some_and(|s| s.len() != mol.len())
    {
        return Ok(None);
    }
    match (controls, data.convergence.as_ref()) {
        (Some(controls), _) => convergence::current(ctx, mol, settings, controls, data),
        (None, None) => molecular_grid(ctx, mol, settings).map(Some),
        (None, Some(_)) => Ok(None),
    }
}

fn current_diagnostics(data: &BaderBlock) -> Result<bool> {
    let total = reduce::try_sum_in_order(0., data.basins.iter().map(|b| Ok(b.population)))?;
    let unassigned = reduce::try_sum_in_order(
        0.,
        data.basins
            .iter()
            .map(|b| Ok(if b.atom.is_none() { b.population } else { 0. })),
    )?;
    let finite_diagnostics = [
        data.electrons,
        data.expected_electrons,
        data.electron_difference,
        data.partition_difference,
        data.unassigned_electrons,
        data.boundary_electrons,
        data.boundary_max_density,
    ];
    Ok(finite_diagnostics.iter().all(|v| v.is_finite())
        && data.integrated_spin.is_none_or(f64::is_finite)
        && data.electrons > 0.
        && data.unassigned_electrons >= 0.
        && data.boundary_electrons >= 0.
        && data.boundary_max_density >= 0.
        && data.electron_difference.to_bits()
            == (data.electrons - data.expected_electrons).to_bits()
        && data.partition_difference.to_bits() == (total - data.electrons).to_bits()
        && data.unassigned_electrons.to_bits() == unassigned.to_bits())
}

fn sample(
    ctx: &Ctx,
    basis: &Gaussian<'_>,
    density: &Matrix<f64>,
    grid: &Grid,
    output: &mut [f64],
) -> Result<()> {
    sample_with(ctx, grid, output, |ctx, positions, values| {
        field::density_into(ctx, basis, density, positions, values)
    })
}

fn sample_with(
    ctx: &Ctx,
    grid: &Grid,
    output: &mut [f64],
    evaluate: impl Fn(&Ctx, &[[Length; 3]], &mut [f64]) -> Result<()>,
) -> Result<()> {
    let mut positions = Vec::with_capacity(CHUNK);
    for (chunk, values) in output.chunks_mut(CHUNK).enumerate() {
        ctx.check_cancelled()?;
        positions.clear();
        for i in 0..values.len() {
            positions.push(
                grid.point(chunk * CHUNK + i)
                    .ok_or_else(|| invalid("invalid sample index"))?,
            );
        }
        evaluate(ctx, &positions, values)?;
    }
    Ok(())
}

fn associate(
    ctx: &Ctx,
    mol: &Molecule,
    grid: &Grid,
    partition: &Partition<'_, '_>,
    radius: Length,
) -> Result<(Vec<Option<usize>>, Vec<&'static str>)> {
    let mut owners = vec![None; partition.basins().len()];
    let mut issues: Vec<_> = partition
        .basins()
        .iter()
        .map(|b| {
            if b.boundary_maximum {
                "boundary_maximum"
            } else {
                "unique_radius"
            }
        })
        .collect();
    for i in 0..grid.len() {
        check(ctx, i)?;
        let Some(b) = partition.maximum_basin(i) else {
            continue;
        };
        if issues[b] != "unique_radius" {
            continue;
        }
        let point = position_bohr(grid, i)?;
        let mut candidate = None;
        for (a, atom) in mol.atoms.iter().enumerate() {
            let distance = (point[0] - atom.position.x)
                .hypot(point[1] - atom.position.y)
                .hypot(point[2] - atom.position.z);
            if distance <= radius.as_bohr() {
                if candidate.is_some() {
                    issues[b] = "ambiguous_plateau";
                    break;
                }
                candidate = Some(a);
            }
        }
        if candidate.is_none() {
            issues[b] = "outside_radius";
        }
        if owners[b].is_some() && owners[b] != candidate {
            issues[b] = "ambiguous_plateau";
        }
        owners[b] = candidate;
    }
    let mut counts = vec![0usize; mol.len()];
    for (owner, issue) in owners.iter().zip(&issues) {
        if *issue == "unique_radius"
            && let Some(a) = owner
        {
            counts[*a] += 1;
        }
    }
    for (owner, issue) in owners.iter_mut().zip(&mut issues) {
        if *issue == "unique_radius" && owner.is_some_and(|a| counts[a] > 1) {
            *issue = "multiple_maxima";
        }
        if *issue != "unique_radius" {
            *owner = None;
        }
    }
    Ok((owners, issues))
}
fn integral(ctx: &Ctx, values: &[f64], volume: f64) -> Result<f64> {
    finite(reduce::try_sum_in_order(
        0.,
        values.iter().enumerate().map(|(i, &v)| {
            check(ctx, i)?;
            finite(v * volume)
        }),
    )?)
}
fn check(ctx: &Ctx, i: usize) -> Result<()> {
    if i.is_multiple_of(256) {
        ctx.check_cancelled()?;
    }
    Ok(())
}
fn finite(v: f64) -> Result<f64> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(QError::Numeric {
            operation: "molecular Bader populations".into(),
            message: "nonfinite integrated field or diagnostic".into(),
        })
    }
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.bader".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Point};
    fn molecule(points: &[[f64; 3]]) -> Molecule {
        Molecule::new(
            points
                .iter()
                .map(|p| Atom::new("H", Point::bohr(p[0], p[1], p[2])).unwrap())
                .collect(),
            0,
            if points.len().is_multiple_of(2) { 1 } else { 2 },
        )
        .unwrap()
    }
    #[test]
    fn association_preserves_ambiguous_outside_boundary_and_multiple_maxima() {
        let ctx = Ctx::new();
        let grid = Grid::new([Length::bohr(0.); 3], [Length::bohr(1.); 3], [5, 3, 3]).unwrap();
        let mut rho = vec![0.; grid.len()];
        rho[13] = 2.;
        rho[31] = 2.;
        let p = Partition::new(&ctx, &grid, &rho).unwrap();
        let mol = molecule(&[[1., 1., 1.], [3., 1., 1.]]);
        let (owners, issues) = associate(&ctx, &mol, &grid, &p, Length::bohr(0.4)).unwrap();
        assert_eq!(owners, [Some(0), Some(1)]);
        assert_eq!(issues, ["unique_radius"; 2]);
        let (owners, issues) = associate(&ctx, &mol, &grid, &p, Length::bohr(3.)).unwrap();
        assert_eq!(owners, [None; 2]);
        assert_eq!(issues, ["ambiguous_plateau"; 2]);
        let one = molecule(&[[2., 1., 1.]]);
        let (owners, issues) = associate(&ctx, &one, &grid, &p, Length::bohr(1.1)).unwrap();
        assert_eq!(owners, [None; 2]);
        assert_eq!(issues, ["multiple_maxima"; 2]);
        let (owners, issues) = associate(&ctx, &one, &grid, &p, Length::bohr(0.4)).unwrap();
        assert_eq!(owners, [None; 2]);
        assert_eq!(issues, ["outside_radius"; 2]);
        rho.fill(0.);
        rho[4] = 2.;
        let p = Partition::new(&ctx, &grid, &rho).unwrap();
        let (owners, issues) = associate(
            &ctx,
            &molecule(&[[0., 1., 1.]]),
            &grid,
            &p,
            Length::bohr(0.4),
        )
        .unwrap();
        assert_eq!(owners, [None]);
        assert_eq!(issues, ["boundary_maximum"]);
    }
    #[test]
    fn every_plateau_sample_must_agree_not_only_its_representative() {
        let ctx = Ctx::new();
        let grid = Grid::new([Length::bohr(0.); 3], [Length::bohr(1.); 3], [4, 3, 3]).unwrap();
        let mut rho = vec![0.; grid.len()];
        rho[13] = 2.;
        rho[22] = 2.;
        let p = Partition::new(&ctx, &grid, &rho).unwrap();
        assert_eq!(p.maximum_basin(13), Some(0));
        assert_eq!(p.maximum_basin(22), Some(0));
        assert_eq!(p.maximum_basin(0), None);
        assert_eq!(p.maximum_basin(grid.len()), None);
        let (owners, _) = associate(
            &ctx,
            &molecule(&[[1., 1., 1.]]),
            &grid,
            &p,
            Length::bohr(0.4),
        )
        .unwrap();
        assert_eq!(owners, [None]);
        let (owners, _) = associate(
            &ctx,
            &molecule(&[[1.5, 1., 1.]]),
            &grid,
            &p,
            Length::bohr(0.6),
        )
        .unwrap();
        assert_eq!(owners, [Some(0)]);
        let (owners, _) = associate(
            &ctx,
            &molecule(&[[1., 1., 1.], [2., 1., 1.]]),
            &grid,
            &p,
            Length::bohr(0.4),
        )
        .unwrap();
        assert_eq!(owners, [None]);
    }
}
