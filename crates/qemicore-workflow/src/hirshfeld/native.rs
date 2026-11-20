//! Complete native neutral-reference preparation and quadrature admission.
use super::{BasisSet, Ctx, GridSettings, Hirshfeld, Matrix, Molecule, QError, Result};
use qemicore_basis::view::GaussianBasis;
use qemicore_scf::guess::sad::NativeAtomPlan;
use qemicore_tensor::workspace::Reservation;
use std::collections::BTreeMap;

/// Conservative simultaneous logical-buffer quote for [`charges_native`].
///
/// Plans actual embedded neutral-atom bases under a preparation reservation;
/// performs no integral, SCF, grid or sampling work. Includes that reservation,
/// retained atomic references, grid growth/rules/partition scratch, molecular and
/// promolecule samples, shifted points, native atomic-SCF/provider buffers and
/// concurrently live Gaussian sampling scratch. The atomic SCF's dense
/// integral build is priced for the current rayon pool — its array, one batch
/// of blocks and one quartet kernel per worker — not for every quartet's
/// kernel at once ([`qemicore_ints::MdEngine::eri_dense_execution_bytes`]);
/// quote inside the pool that will run the partition.
/// Caller-owned molecule/basis/density and storage retained after return are
/// additional. This is not a minimum-memory estimate or process-RSS bound.
///
/// # Errors
/// Refuses malformed native inputs/grid, unsupported embedded reference bases,
/// names over 256 bytes, size overflow, insufficient preparation memory and
/// cancellation. Every preparation reservation is released before returning.
pub fn native_workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: GridSettings,
) -> Result<u64> {
    let prepared = prepare(ctx, mol, basis, settings)?;
    ctx.check_cancelled()?;
    add(prepared.storage.bytes(), prepared.execution)
}

/// Neutral Hirshfeld partition with complete native temporary-memory admission.
///
/// Reuses the legacy producer's grid, fractional-occupation references,
/// per-element reuse, convergence requirement and reduction order. No extra
/// molecular SCF, charge normalization, ionic-reference substitution or CM5
/// correction is performed. The ordinary engine-selectable [`super::charges`]
/// entry point, job defaults and identities are unchanged.
///
/// Preparation is admitted first; its reservation stays live while the
/// remaining numerical peak is admitted, before grid/provider work. A local
/// child budget avoids charging those same buffers twice. All owners release
/// on every return, including cancellation. Caller inputs and returned storage
/// remain the caller's responsibility.
///
/// # Errors
/// Propagates invalid inputs, memory exhaustion, cancellation and native
/// numerical or atomic-convergence failures. Never returns a partial partition.
pub fn charges_native(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    settings: GridSettings,
) -> Result<Hirshfeld> {
    validate_structure(ctx, mol, basis, settings)?;
    validate_density(ctx, basis.n_functions(), density)?;
    let mut prepared = prepare(ctx, mol, basis, settings)?;
    let _execution = Reservation::new(ctx, prepared.execution)?;
    let work = ctx
        .child("hirshfeld-native")
        .with_memory_limit(prepared.execution);
    let stage = work.stage("evaluate");
    stage.ctx().check_cancelled()?;
    let result = super::charges_with_reference(
        stage.ctx(),
        mol,
        basis,
        density,
        settings,
        false,
        |ctx, z| {
            let plan = prepared
                .plans
                .remove(&z)
                .ok_or_else(|| invalid("missing prepared neutral reference"))?;
            plan.run(ctx, super::ATOM_CONVERGENCE, super::ATOM_MAX_ITERATIONS)
        },
    )?;
    stage.ctx().check_cancelled()?;
    if result.points > settings.max_points(mol.len())?
        || result.charges.iter().any(|v| !v.is_finite())
        || !result.electrons.is_finite()
        || !result.promolecule_electrons.is_finite()
    {
        return Err(QError::Numeric {
            operation: "native Hirshfeld partition".into(),
            message: "nonfinite partition or grid beyond its admitted bound".into(),
        });
    }
    drop(stage);
    ctx.check_cancelled()?;
    Ok(result)
}

struct Prepared<'a> {
    // Fields drop in declaration order: plans before their preparation owner.
    plans: BTreeMap<u32, NativeAtomPlan>,
    execution: u64,
    storage: Reservation<'a>,
}

fn prepare<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: GridSettings,
) -> Result<Prepared<'a>> {
    let elements = validate_structure(ctx, mol, basis, settings)?;
    let points = settings.max_points(mol.len())?;
    let mut sampling =
        qemicore_dft::basis_eval::workspace_bytes(ctx, basis, points.min(super::CHUNK), false)?;
    let grid = grid_bytes(mol.len(), settings)?;
    let count = elements.iter().filter(|&&present| present).count();
    let preparation = add(
        BasisSet::build_workspace_bytes(ctx, &basis.name, count)?,
        product(&[number(count)?, 4096])?,
    )?;
    let storage = Reservation::new(ctx, preparation)?;
    let stage = ctx.stage("hirshfeld-native/prepare");
    stage.ctx().check_cancelled()?;
    let mut plans = BTreeMap::new();
    let mut atomic_peak = 0;
    let mut densities = 0;
    for (z, present) in elements.into_iter().enumerate() {
        if !present {
            continue;
        }
        stage.ctx().check_cancelled()?;
        let plan = NativeAtomPlan::new(
            stage.ctx(),
            u32::try_from(z).map_err(|_| overflow())?,
            &basis.name,
        )?;
        let n = number(plan.basis().n_functions())?;
        atomic_peak = atomic_peak.max(plan.workspace_bytes());
        densities = add(densities, product(&[8, n, n])?)?;
        sampling = sampling.max(qemicore_dft::basis_eval::workspace_bytes(
            stage.ctx(),
            plan.basis(),
            points.min(super::CHUNK),
            false,
        )?);
        plans.insert(u32::try_from(z).map_err(|_| overflow())?, plan);
    }
    let execution = add(add(grid, densities)?, add(atomic_peak, sampling)?)?;
    // Both owners coexist intentionally. This also covers the returned bases
    // while they move from prepared plans into converged reference records.
    isize::try_from(add(preparation, execution)?).map_err(|_| overflow())?;
    stage.ctx().check_cancelled()?;
    Ok(Prepared {
        plans,
        execution,
        storage,
    })
}

fn validate_structure(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: GridSettings,
) -> Result<[bool; 37]> {
    ctx.check_cancelled()?;
    mol.validate()?;
    crate::becke::validate_grid(settings)?;
    GaussianBasis::new(ctx, basis)?;
    let mut elements = [false; 37];
    for (i, atom) in mol.atoms.iter().enumerate() {
        ctx.check_cancelled()?;
        if [atom.position.x, atom.position.y, atom.position.z]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(invalid("requires finite atomic centres"));
        }
        for other in &mol.atoms[..i] {
            let distance2 = (atom.position.x - other.position.x).powi(2)
                + (atom.position.y - other.position.y).powi(2)
                + (atom.position.z - other.position.z).powi(2);
            if !distance2.is_finite() || distance2 <= 0. {
                return Err(invalid(
                    "fuzzy cells require distinct centres at finite separations",
                ));
            }
        }
        let slot = usize::try_from(atom.z)
            .ok()
            .and_then(|z| elements.get_mut(z))
            .filter(|_| atom.z > 0)
            .ok_or_else(|| invalid("neutral spherical references support H through Kr"))?;
        *slot = true;
    }
    for shell in &basis.shells {
        ctx.check_cancelled()?;
        if shell.atom >= mol.len() || shell.center != mol.atoms[shell.atom].position {
            return Err(invalid(
                "basis shells must be attached to the supplied molecule",
            ));
        }
    }
    Ok(elements)
}

fn validate_density(ctx: &Ctx, n: usize, density: &Matrix<f64>) -> Result<()> {
    if density.rows() != n || density.cols() != n || !density.all_finite() {
        return Err(invalid("requires a finite conforming density matrix"));
    }
    let scale = density.max_abs();
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..i {
            if (density.get(i, j) - density.get(j, i)).abs() > 1e-12 * scale {
                return Err(invalid("requires a symmetric density matrix"));
            }
        }
    }
    Ok(())
}

fn grid_bytes(atoms: usize, settings: GridSettings) -> Result<u64> {
    let n = number(atoms)?;
    let points = number(settings.max_points(atoms)?)?;
    let degree = u64::from(settings.angular_degree.max(5));
    let angular = product(&[degree / 2 + 1, degree + 1])?;
    let parts = [
        product(&[96, points])?,                   // doubled growing grid arrays
        product(&[160, angular])?,                 // cached angular rules and Gauss construction
        product(&[16, n, n])?,                     // Becke pair matrices
        product(&[1024, n])?, // partition scratch/centres, record headers/results
        product(&[32, number(settings.radial)?])?, // radial rule and construction
        product(&[8, add(n, 2)?, points])?, // atom, molecular and promolecule values
        product(&[24, points])?, // shifted points for the current reference
        1 << 20,              // fixed bookkeeping; keeps admission above the accounting floor
    ];
    let bytes = parts.into_iter().try_fold(0, add)?;
    isize::try_from(bytes).map_err(|_| overflow())?;
    Ok(bytes)
}
fn number(n: usize) -> Result<u64> {
    u64::try_from(n).map_err(|_| overflow())
}
fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or_else(overflow)
}
fn product(values: &[u64]) -> Result<u64> {
    values
        .iter()
        .try_fold(1_u64, |a, &b| a.checked_mul(b).ok_or_else(overflow))
}
fn overflow() -> QError {
    invalid("native neutral partition workspace size overflow")
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "hirshfeld.native".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
