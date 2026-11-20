//! Stationary valence gradients on the general ECP model, assembled from the
//! ordinary analytic derivative integrals.
//!
//! Only the model attraction is differentiated by the ECP evaluator; every
//! other term is the all-electron analytic gradient's own kernel:
//!
//! ```text
//! dE/dR = P:∂V_model/∂R + ∂E_ion/∂R       general::directional_terms, one per direction
//!       + P:∂T/∂R + Γ(a):∂(μν|λσ)/∂R      qemicore_ints::gradient (McMurchie–Davidson)
//!       − W:∂S/∂R                          the same, with the stationary Pulay weight
//!       + ∂E_c/∂R                          the contribution's explicit response (KS)
//! ```
//!
//! `V_model = −Σ_A Z_eff,A/r_A + Σ_C U_C` moves its AO centres, effective
//! charges and potentials with the atoms; the radial panels of the
//! undisplaced geometry are kept for every direction, and a direction whose
//! value Hamiltonian or report differs from the reference's is refused as a
//! component mismatch. `Γ(a)` is the spin Lagrangian with same-spin exchange
//! scaled by `a` (one for HF, the captured fraction for a hybrid).
//!
//! The kinetic, overlap and two-electron derivative contractions run once and
//! carry no dual-number envelope: any shell the McMurchie–Davidson kernels
//! admit (to l = 6, the derivative raising one more), any atom count. The
//! energy is reconstructed once from the reference's own spin densities and
//! model (`E_ion + P:(T+V_model) + ½P:J − ½a Σ_σ P_σ:K_σ + E_c`) and must
//! match the SCF energy within 1e-8 Ha, as on the dual-number route; the
//! same change is reported for every component.

use super::{
    Gradient, REPORT_BYTES,
    contraction::{Reference, mismatch, same_model},
    values,
};
use crate::grad::autodiff::analytic_model::{Assembly, DerivativeRefinement};
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::{Ctx, Detail},
};
use qemicore_ints::{
    gradient::{OneElectron, one_electron, two_electron_scaled},
    relativistic::semilocal::{Site, analytic, general},
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

/// Converge one reference on the first direction's value terms and assemble
/// the full Cartesian gradient.
///
/// # Errors
/// Inherits the general evaluator, the reference solve and validation, the
/// ordinary derivative-integral contractions (cancellation and shape), the
/// component-identity check and the 1e-8 Ha energy-reconstruction gate. No
/// partial vector is returned.
pub(in crate::model) fn gradient<'ctx, R: Reference>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    quadrature: general::Settings,
    solve: impl FnOnce(analytic::Terms) -> Result<R>,
) -> Result<Gradient<'ctx, R>> {
    ctx.check_cancelled()?;
    mol.nuclear_repulsion()?;
    let memory = Reservation::new(ctx, REPORT_BYTES)?;
    let assembly = Assembly::General(quadrature);
    let mut direction = vec![[0.; 3]; mol.len()];
    direction[0][0] = 1.;
    let first = assembly.directional(ctx, mol, basis, sites, &direction, true)?;
    let reference = solve(values(&first))?;
    reference.validate_reference(ctx, mol, basis)?;
    let w = reference.weighted(ctx, mol, basis)?;
    let fixed = fixed_terms(ctx, mol, basis, &reference, &w)?;
    let change = reconstruction_change(ctx, mol, basis, &reference)?;
    let [alpha, beta] = reference.spins();
    let total = alpha.axpy(1., beta)?;
    let mut first = Some(first);
    direction[0][0] = 0.;
    let mut gradient = vec![[0.; 3]; mol.len()];
    let mut refinement = Vec::with_capacity(mol.len());
    for atom in 0..mol.len() {
        let mut reports = std::array::from_fn(|_| Vec::new());
        for axis in 0..3 {
            ctx.check_cancelled()?;
            direction[atom][axis] = 1.;
            let differential = if let Some(first) = first.take() {
                first
            } else {
                assembly.directional(ctx, mol, basis, sites, &direction, true)?
            };
            if !same_model(reference.terms(), &differential) {
                return Err(mismatch());
            }
            let model = &differential.hamiltonian;
            let value = crate::driver::trace_product(&total, &model.attraction_derivative)
                + model.nuclear_repulsion_derivative
                + fixed[atom][axis];
            if !value.is_finite() {
                return Err(QError::Numeric {
                    operation: "general model gradient".into(),
                    message: "nonfinite nuclear derivative".into(),
                });
            }
            gradient[atom][axis] = value;
            reports[axis] = differential
                .refinement
                .into_iter()
                .map(|r| {
                    Ok(DerivativeRefinement {
                        atom: r.atom,
                        radial_order: r.radial_order,
                        comparison_order: r.comparison_order,
                        changes: r.derivative.ok_or_else(mismatch)?,
                    })
                })
                .collect::<Result<_>>()?;
            direction[atom][axis] = 0.;
            ctx.partial(
                None,
                None,
                None,
                Detail::GradientComponent { atom, axis, value },
            );
        }
        refinement.push(reports);
    }
    ctx.check_cancelled()?;
    Ok(Gradient {
        reference,
        gradient,
        refinement,
        energy_consistency_change: vec![[change; 3]; mol.len()],
        memory,
    })
}

/// The exact-exchange fraction of the reference: one for HF.
fn exchange<R: Reference>(reference: &R) -> f64 {
    reference.contribution().map_or(1., |c| c.exact_exchange)
}

/// Every density-only term, per atom: kinetic, two-electron, Pulay (with its
/// minus sign) and the contribution's explicit response.
fn fixed_terms<R: Reference>(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &R,
    w: &Matrix<f64>,
) -> Result<Vec<[f64; 3]>> {
    let [alpha, beta] = reference.spins();
    let total = alpha.axpy(1., beta)?;
    let kinetic = one_electron(ctx, mol, basis, OneElectron::Kinetic, &total)?;
    let overlap = one_electron(ctx, mol, basis, OneElectron::Overlap, w)?;
    let two = two_electron_scaled(ctx, basis, alpha, beta, exchange(reference))?;
    let contribution = reference.contribution();
    let mut out = vec![[0.; 3]; mol.len()];
    for (atom, row) in out.iter_mut().enumerate() {
        for (axis, slot) in row.iter_mut().enumerate() {
            // A valid basis need not have functions on the last atoms.
            *slot = kinetic[atom][axis] - overlap[atom][axis]
                + two.get(atom).map_or(0., |g| g[axis])
                + contribution.as_ref().map_or(0., |c| c.gradient[atom][axis]);
        }
    }
    ctx.check_cancelled()?;
    Ok(out)
}

/// `|E_reconstructed − E_SCF|` from the reference's own densities and model.
fn reconstruction_change<R: Reference>(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &R,
) -> Result<f64> {
    let _scratch = Reservation::new(ctx, crate::model::WORKSPACE_BYTES)?;
    let model = &reference.terms().hamiltonian;
    let prep = crate::driver::prepare_model(
        ctx,
        mol,
        basis,
        crate::model::scf_settings(crate::model::Settings::default()),
        model,
    )?;
    let [alpha, beta] = reference.spins();
    let (ja, ka, jb, kb) = prep.eri.build_jk_pair(ctx, alpha, beta)?;
    let total = alpha.axpy(1., beta)?;
    let coulomb = ja.axpy(1., &jb)?;
    let exact = exchange(reference);
    let trace = crate::driver::trace_product;
    let reconstructed =
        model.nuclear_repulsion + trace(&total, &prep.h_core) + 0.5 * trace(&total, &coulomb)
            - 0.5 * exact * (trace(alpha, &ka) + trace(beta, &kb))
            + reference.contribution().map_or(0., |c| c.energy);
    let change = (reconstructed - reference.energy()).abs();
    if !change.is_finite() || change > 1e-8 {
        return Err(QError::Numeric {
            operation: "general model gradient energy consistency".into(),
            message: format!("reconstructed energy differs from SCF by {change:e} Ha"),
        });
    }
    ctx.check_cancelled()?;
    Ok(change)
}
