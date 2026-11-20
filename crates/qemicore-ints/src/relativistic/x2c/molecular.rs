//! Decontract, decouple, and recontract a point/Gaussian nuclear Hamiltonian.

use super::{
    GaussianNuclei, Hamiltonian, MAX_AOS, NuclearModel, RESIDUAL_TOL, congruence, decouple,
    gaussian_nuclear_integrals, integrals, numeric, point_nuclear_integrals, reserve, roots,
};
use qemicore_basis::{
    BasisSet,
    contraction::{Decontracted, decontract},
};
use qemicore_common::{Result, ctx::Ctx, units::SPEED_OF_LIGHT_AU};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// Structural work and conservative reservation ceiling, without solving X2C.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkPlan {
    /// Original contracted AO functions.
    pub original_functions: usize,
    /// Shared primitive AO functions used by the Dirac problem.
    pub primitive_functions: usize,
    /// Sum of native molecular reservations, deliberately above peak live use.
    /// This is admission accounting, not a prediction of process RSS.
    pub memory_bytes: u64,
}

/// Validate structural inputs and count the actual shared primitive expansion.
///
/// # Errors
/// Inherits the assembly/expansion domain, memory and cancellation refusals.
/// Does not compute integrals or certify metric conditioning, spectral branch
/// separation, SCF convergence or physical suitability of a supplied basis.
pub fn point_nuclear_work_plan(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<WorkPlan> {
    ctx.check_cancelled()?;
    integrals::validate(mol, basis)?;
    let expansion = decontract(ctx, basis, MAX_AOS)?;
    integrals::validate(mol, expansion.basis())?;
    let nc = basis.n_functions();
    let nu = expansion.basis().n_functions();
    // Sum even mutually exclusive scratch reservations, preserving minimum
    // admission classes for expansion metadata/map and integral scratch.
    let memory_bytes = [
        MAX_AOS * 1024,
        8 * nu * nc,
        32 * nu * nu,
        1 << 20,
        8 * (4 * nu * nu + nu),
        640 * nu * nu,
        16 * (nc * nc + nu * nc),
        128 * (nu * nu + nc * nc),
    ]
    .into_iter()
    .map(|bytes| (bytes as u64).max(1 << 20))
    .sum();
    ctx.check_cancelled()?;
    Ok(WorkPlan {
        original_functions: nc,
        primitive_functions: nu,
        memory_bytes,
    })
}

/// Structural Gaussian-nucleus plan with the same conservative memory classes.
///
/// # Errors
/// Inherits [`point_nuclear_work_plan`] and validates explicit atom-ordered radii.
pub fn gaussian_nuclear_work_plan(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    nuclei: &GaussianNuclei,
) -> Result<WorkPlan> {
    ctx.check_cancelled()?;
    nuclei.validate(mol)?;
    point_nuclear_work_plan(ctx, mol, basis)
}

/// Recontracted one-electron Hamiltonian with explicit primitive-space lifts.
#[derive(Debug)]
pub struct MolecularHamiltonian<'ctx> {
    /// Nuclear charge distribution used consistently in primitive V and W.
    pub nuclear_model: NuclearModel,
    /// Hamiltonian in the ORIGINAL contracted AO basis, in Hartree.
    pub hcore: Matrix<f64>,
    /// Overlap in the original contracted AO basis.
    pub overlap: Matrix<f64>,
    /// Original two-component coefficients → primitive large components, R_u C.
    pub large_component: Matrix<f64>,
    /// Original two-component coefficients → primitive RKB small components, X_u R_u C.
    pub small_component: Matrix<f64>,
    /// Primitive basis and C such that phi_original = phi_primitive C.
    pub expansion: Decontracted<'ctx>,
    /// Full decoupling in the primitive basis. Its energies are NOT eigenvalues
    /// of the smaller recontracted problem, which is a Rayleigh–Ritz projection.
    pub primitive: Hamiltonian<'ctx>,
    /// Maximum element of the lifted metric error in orthogonal contracted AOs.
    pub metric_residual: f64,
    _reservation: Reservation<'ctx>,
}

/// Build molecular SF-X2C-1e through explicit primitive expansion/recontraction.
///
/// For phi_c = phi_u C, returns h_c = C^T h_u C and S_c = C^T S_u C.
/// X and R are coefficient maps, NOT AO operators: their contracted lifts are
/// R_u C and X_u R_u C, never C^T X_u C or C^T R_u C.
/// Does not alter the requested contractions or load a different basis.
///
/// # Errors
/// Inherits [`point_nuclear_integrals`] and [`decouple`] restrictions. BOTH the
/// original and expanded bases must fit 128 AOs. Refuses unresolved primitive
/// or contracted metrics instead of pruning near-duplicate functions; exact
/// duplicates are shared by [`decontract`]. Memory/cancellation checks include
/// expansion, all retained arrays and nested integral/eigensolver scratch.
/// This operator builder does not itself iterate SCF or supply properties/gradients.
pub fn point_nuclear_hamiltonian<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
) -> Result<MolecularHamiltonian<'ctx>> {
    molecular_hamiltonian(ctx, mol, basis, NuclearModel::Point)
}

/// Decontract, decouple and recontract using explicit finite Gaussian nuclei.
/// Returns the model with the Hamiltonian/lifts. Nuclear pair energy is NOT
/// part of this electronic operator; use [`GaussianNuclei::repulsion`].
///
/// # Errors
/// Inherits the matrix/basis/resource domain of [`point_nuclear_hamiltonian`]
/// and requires validated radii in atom order. The native SCF/job layers use
/// this operator; it does not supply properties/gradients or certify accuracy.
pub fn gaussian_nuclear_hamiltonian<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    nuclei: &GaussianNuclei,
) -> Result<MolecularHamiltonian<'ctx>> {
    ctx.check_cancelled()?;
    nuclei.validate(mol)?;
    molecular_hamiltonian(ctx, mol, basis, NuclearModel::Gaussian(nuclei.clone()))
}

fn molecular_hamiltonian<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    nuclear_model: NuclearModel,
) -> Result<MolecularHamiltonian<'ctx>> {
    ctx.check_cancelled()?;
    integrals::validate(mol, basis)?;
    let expansion = decontract(ctx, basis, MAX_AOS)?;
    let ints = match &nuclear_model {
        NuclearModel::Point => point_nuclear_integrals(ctx, mol, expansion.basis())?,
        NuclearModel::Gaussian(nuclei) => {
            gaussian_nuclear_integrals(ctx, mol, expansion.basis(), nuclei)?
        }
    };
    let primitive = decouple(
        ctx,
        &ints.overlap,
        &ints.kinetic,
        &ints.potential,
        &ints.momentum_potential,
    )?;
    let c = expansion.transformation();
    let (nu, nc) = (c.rows(), c.cols());
    let retained = reserve(ctx, 8 * (2 * nc * nc + 2 * nu * nc))?;
    let _scratch = reserve(ctx, 8 * (16 * nu * nu + 16 * nc * nc))?;
    let hcore = congruence(c, &primitive.hcore)?;
    let overlap = congruence(c, &primitive.overlap)?;
    let (_, inverse) = roots(ctx, &overlap)?;
    let large_component = primitive.renormalization.matmul(c)?;
    let small_component = primitive.decoupling.matmul(&large_component)?;
    let metric = congruence(&large_component, &ints.overlap)?.axpy(
        1.0 / (2.0 * SPEED_OF_LIGHT_AU.powi(2)),
        &congruence(&small_component, &ints.kinetic)?,
    )?;
    let error = congruence(&inverse, &metric.axpy(-1.0, &overlap)?)?;
    let metric_residual = error.max_abs();
    if !hcore.all_finite() || !error.all_finite() || metric_residual > RESIDUAL_TOL {
        return Err(numeric(
            "nonfinite recontracted Hamiltonian or unresolved lifted metric",
        ));
    }
    ctx.check_cancelled()?;
    Ok(MolecularHamiltonian {
        nuclear_model,
        hcore,
        overlap,
        large_component,
        small_component,
        expansion,
        primitive,
        metric_residual,
        _reservation: retained,
    })
}

#[cfg(test)]
mod tests;
