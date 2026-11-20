//! Native all-electron ROHF gradients, without effective orbital energies.
//!
//! Rebuilds physical spin Focks once using unscreened integral-direct J/K.
//! The stationary shared-orbital multiplier is
//! `W = C sym(Fa_mo na + Fb_mo nb) C^T`, including closed/open cross terms.
//! Existing native derivative-integral contractions supply the nuclear gradient;
//! no displacement, extra SCF or four-index ERI array is used here.

use crate::{driver, rohf::RohfResult};
use qemicore_basis::{BasisSet, view::GaussianBasis};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::{
    Derivative, Direct, IntegralEngine, MdEngine, OneElectronOperator, Screening,
    gradient::{OneElectron, one_electron, two_electron_unrestricted},
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

mod workspace;
pub use workspace::{WorkPlan, work_plan};

/// Reference-consistency gates, not physical-error or root certificates.
pub const REFERENCE_TOLERANCE: f64 = 2e-7;

/// Analytic gradient and its retained output admission.
#[derive(Debug)]
pub struct Gradient<'a> {
    /// `dE/dR` in atom order, Hartree/Bohr.
    pub components: Vec<[f64; 3]>,
    /// Absolute primary-versus-reconstructed native energy difference, Hartree.
    pub reference_energy_difference: f64,
    _memory: Reservation<'a>,
}

/// Differentiate a stationary full-rank native all-electron ROHF reference.
///
/// Accepts both ROHF effective-Fock conventions and Cartesian/pure s-through-i
/// shells, without the molecular response API's 32-AO/primitive-count limits.
/// The caller must supply a zero-field point-nuclear native reference for this
/// molecule and atom-attached basis. Raw `RohfResult` does not attest Hamiltonian
/// provenance; consistency checks do not establish it. Fixed contractions,
/// overlap rank, occupations and a smooth stationary root are assumed.
/// The derivative contractions retain their existing native screening policy.
///
/// # Errors
/// Refuses fitted or projected references, malformed/nonfinite inputs,
/// inconsistent occupations/densities/metric/energy, or a nonstationary shared
/// multiplier. Propagates memory admission, cancellation and integral failures.
/// No numerical fallback or physical-accuracy certificate is supplied.
pub fn gradient<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    state: &RohfResult,
) -> Result<Gradient<'a>> {
    let plan = work_plan(ctx, mol, basis)?;
    ctx.memory().check(plan.required_bytes)?;
    let memory = Reservation::new(ctx, plan.output_bytes)?;
    let _scratch = Reservation::new(ctx, plan.workspace_bytes)?;
    // Parent owns the complete peak; nested integral admission uses this
    // isolated workspace rather than charging the same allocations twice.
    let stage = ctx.stage("gradient/analytic-rohf");
    let work = stage
        .ctx()
        .child("workspace")
        .with_memory_limit(plan.workspace_bytes);
    validate_state(&work, mol, basis, state)?;
    let one = |op| MdEngine.one_electron(&work, mol, basis, op, Derivative::Value);
    let overlap = one(OneElectronOperator::Overlap)?;
    validate_metric(&work, &overlap, &state.coefficients)?;
    let core = one(OneElectronOperator::Kinetic)?
        .axpy(1., &one(OneElectronOperator::NuclearAttraction)?)?;
    let direct = Direct::new(&work, basis, Screening { threshold: 0. })?;
    let (ja, ka, jb, kb) =
        direct.coulomb_exchange_pair(&work, &state.density_alpha, &state.density_beta)?;
    let common = core.axpy(1., &ja)?.axpy(1., &jb)?;
    let fock = [common.axpy(-1., &ka)?, common.axpy(-1., &kb)?];
    let total = state.density_total()?;
    let electronic = 0.5
        * (driver::trace_product(&total, &core)
            + driver::trace_product(&state.density_alpha, &fock[0])
            + driver::trace_product(&state.density_beta, &fock[1]));
    let nuclear = mol.nuclear_repulsion()?;
    let difference = (electronic + nuclear - state.energy_total).abs();
    if !difference.is_finite()
        || difference > REFERENCE_TOLERANCE
        || (electronic - state.energy_electronic).abs() > REFERENCE_TOLERANCE
        || (nuclear - state.energy_nuclear).abs() > REFERENCE_TOLERANCE
    {
        return Err(invalid(
            "reference energy disagrees with the native zero-field Hamiltonian",
        ));
    }
    let weighted = crate::cphf::directional::restricted_open::molecular::shared_multiplier(
        &work,
        &fock,
        &state.coefficients,
        state.occupation,
    )?;
    let kinetic = one_electron(&work, mol, basis, OneElectron::Kinetic, &total)?;
    let attraction = one_electron(&work, mol, basis, OneElectron::NuclearAttraction, &total)?;
    let pulay = one_electron(&work, mol, basis, OneElectron::Overlap, &weighted)?;
    let two = two_electron_unrestricted(&work, basis, &state.density_alpha, &state.density_beta)?;
    let repulsion = mol.nuclear_repulsion_gradient()?;
    let mut components = vec![[0.; 3]; mol.len()];
    for (atom, gradient) in components.iter_mut().enumerate() {
        work.check_cancelled()?;
        for (axis, component) in gradient.iter_mut().enumerate() {
            // A valid custom basis need not have functions on the last atom.
            *component = kinetic[atom][axis] + attraction[atom][axis] - pulay[atom][axis]
                + two.get(atom).map_or(0., |g| g[axis])
                + repulsion[atom][axis];
            if !component.is_finite() {
                return Err(invalid("nonfinite analytic gradient"));
            }
        }
    }
    Ok(Gradient {
        components,
        reference_energy_difference: difference,
        _memory: memory,
    })
}

fn validate_state(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, state: &RohfResult) -> Result<()> {
    let n = basis.n_functions();
    let occ = mol.occupation()?;
    if state.fitting.is_some()
        || state.occupation.alpha != occ.alpha
        || state.occupation.beta != occ.beta
        || occ.beta > occ.alpha
        || occ.alpha > n
        || [
            state.energy_total,
            state.energy_electronic,
            state.energy_nuclear,
        ]
        .iter()
        .any(|x| !x.is_finite())
        || [
            &state.coefficients,
            &state.density_alpha,
            &state.density_beta,
        ]
        .iter()
        .any(|m| m.rows() != n || m.cols() != n || !m.all_finite())
    {
        return Err(invalid(
            "expected a full-rank, unfitted finite ROHF state with matching occupation",
        ));
    }
    for (density, occupied) in [
        (&state.density_alpha, occ.alpha),
        (&state.density_beta, occ.beta),
    ] {
        for i in 0..n {
            ctx.check_cancelled()?;
            for j in 0..n {
                let expected: f64 = (0..occupied)
                    .map(|o| state.coefficients.get(i, o) * state.coefficients.get(j, o))
                    .sum();
                if (expected - density.get(i, j)).abs() > REFERENCE_TOLERANCE {
                    return Err(invalid(
                        "spin density disagrees with the shared occupied orbitals",
                    ));
                }
            }
        }
    }
    Ok(())
}

fn validate_metric(ctx: &Ctx, overlap: &Matrix<f64>, c: &Matrix<f64>) -> Result<()> {
    let gram = c.transpose().matmul(overlap)?.matmul(c)?;
    for i in 0..gram.rows() {
        ctx.check_cancelled()?;
        for j in 0..gram.cols() {
            let expected = if i == j { 1. } else { 0. };
            let defect = (gram.get(i, j) - expected).abs();
            if !defect.is_finite() || defect > 1e-8 {
                return Err(invalid("shared orbital frame is not metric-orthonormal"));
            }
        }
    }
    Ok(())
}

fn validate_basis(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<()> {
    ctx.check_cancelled()?;
    mol.validate()?;
    GaussianBasis::new(ctx, basis)?;
    for shell in &basis.shells {
        let Some(atom) = mol.atoms.get(shell.atom) else {
            return Err(invalid("basis atom index is out of range"));
        };
        if [shell.center.x, shell.center.y, shell.center.z]
            .into_iter()
            .zip([atom.position.x, atom.position.y, atom.position.z])
            .any(|(a, b)| (a - b).abs() > 0.)
        {
            return Err(invalid("basis centres must follow their declared atoms"));
        }
    }
    Ok(())
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "gradient.rohf".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
