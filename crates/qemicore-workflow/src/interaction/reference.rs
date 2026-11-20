//! One actual retained-provider SCF, without correlation or property consumers.
//!
//! The caller funds basis/provider storage and the live one-body/result matrices
//! through the existing retained-workflow envelope. Native SCF reserves its own
//! transient workspace. Cross-conformer result retention needs separate admission;
//! merely returning this internal value does not establish that ownership.
use super::{Input, config};
use crate::execute::{Flavour, flavour_for};
use qemicore_common::{Result, ctx::Ctx, units::Energy};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_scf::{finite_basis as fb, rohf::Convention};
use qemicore_tensor::{dense::Matrix, mean_field::TwoElectron};

/// Native states stay distinct; neither an alpha resource frame nor MP2 data
/// replaces their full reference densities. Boxes keep dispatch stack-bounded.
#[derive(Debug)]
pub(super) enum State {
    Restricted(Box<fb::RhfResult>),
    Unrestricted(Box<fb::UhfResult>),
    Rohf(Box<fb::RohfResult>),
}

#[derive(Debug)]
pub(super) struct Reference {
    pub overlap: Matrix<f64>,
    pub core: Matrix<f64>,
    pub nuclear: f64,
    pub state: State,
}

/// Evaluate exactly the supplied provider. No original-source reconstruction,
/// molecular SCF fallback, provider selection, property request or cache access.
pub(super) fn run(
    ctx: &Ctx,
    input: &Input<'_>,
    provider: &dyn TwoElectron<Value = f64>,
    provider_bytes: u64,
) -> Result<Reference> {
    ctx.check_cancelled()?;
    let one = |op| MdEngine.one_electron(ctx, &input.mol, &input.basis, op, Derivative::Value);
    let overlap = one(OneElectronOperator::Overlap)?;
    let core = one(OneElectronOperator::Kinetic)?
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction)?)?;
    let nuclear = input.mol.nuclear_repulsion()?;
    let h = fb::Hamiltonian {
        overlap: &overlap,
        core: &core,
        interaction: provider,
        constant: Energy::hartree(nuclear),
    };
    let settings = config::settings(&input.resolved, provider_bytes);
    let occ = input.mol.occupation()?;
    let state = match flavour_for(&input.spec.method.method, input.spec.mol.mult, &occ)? {
        Flavour::Rhf => {
            State::Restricted(Box::new(fb::run_rhf(ctx, h, occ.alpha, settings, None)?))
        }
        Flavour::Uhf => State::Unrestricted(Box::new(fb::run_uhf(ctx, h, occ, settings, None)?)),
        Flavour::Rohf => {
            let convention = if input.spec.engine.rohf_convention.as_deref() == Some("davidson") {
                Convention::Davidson
            } else {
                Convention::Roothaan
            };
            State::Rohf(Box::new(fb::run_rohf(
                ctx, h, occ, settings, convention, None,
            )?))
        }
    };
    ctx.check_cancelled()?;
    Ok(Reference {
        overlap,
        core,
        nuclear,
        state,
    })
}

#[cfg(test)]
mod tests;
