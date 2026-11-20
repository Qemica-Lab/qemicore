//! Stationary energy derivatives using native analytic-angular ECP models.
//!
//! Opt-in bounded model API, not a physical ECP/optimization certificate.
//! Shares the existing stationary Lagrangian contraction (kinetic, ERI,
//! attraction, effective-ion and Pulay terms). Assumes a smooth isolated
//! stationary branch, fixed full overlap rank and fixed mesh choices; neither
//! mesh adaptation nor DIIS/eigensolver iterations are differentiated.

use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::{Site, analytic, general};
use qemicore_mol::Molecule;
use qemicore_tensor::workspace::Reservation;

use crate::rhf::analytic_model::ModelRhfResult;

pub mod wide;

#[derive(Clone, Copy)]
pub(crate) enum Assembly {
    Reference(analytic::DirectionalSettings),
    Wide(analytic::wide::DirectionalSettings),
    Extended(analytic::extended::Envelope, analytic::DirectionalSettings),
    /// The general (no-envelope, s–f projector) evaluator. Its panels are laid
    /// out at the undisplaced geometry for every seed, so `finest` changes
    /// nothing; a direction that refines further is refused as a mismatch.
    General(general::Settings),
}

impl Assembly {
    pub(crate) fn directional(
        self,
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        sites: &[Site<'_>],
        direction: &[[f64; 3]],
        finest: bool,
    ) -> Result<analytic::DirectionalTerms> {
        match (self, finest) {
            (Self::Reference(settings), false) => {
                analytic::directional_terms(ctx, mol, basis, sites, direction, settings)
            }
            (Self::Reference(settings), true) => analytic::directional_terms_on_finest_mesh(
                ctx, mol, basis, sites, direction, settings,
            ),
            (Self::Wide(settings), false) => {
                analytic::wide::directional_terms(ctx, mol, basis, sites, direction, settings)
            }
            (Self::Wide(settings), true) => analytic::wide::directional_terms_on_finest_mesh(
                ctx, mol, basis, sites, direction, settings,
            ),
            (Self::Extended(envelope, settings), false) => analytic::extended::directional_terms(
                ctx, mol, basis, sites, direction, envelope, settings,
            ),
            (Self::Extended(envelope, settings), true) => {
                analytic::extended::directional_terms_on_finest_mesh(
                    ctx, mol, basis, sites, direction, envelope, settings,
                )
            }
            (Self::General(settings), _) => crate::model::general::directional_terms(
                ctx, mol, basis, sites, direction, settings,
            ),
        }
    }
}

/// One energy derivative and its own exact accepted-mesh RHF reference.
#[derive(Debug)]
pub struct ModelDirectionalDerivative {
    /// Consistent valence state; its residual budget remains heuristic.
    pub reference: ModelRhfResult,
    /// `dE/dt` in Ha/Bohr for the supplied dimensionless Cartesian direction.
    pub derivative: f64,
    /// Radial value/derivative changes, not certified error bars.
    pub refinement: Vec<analytic::Refinement>,
    /// Absolute unscreened-versus-SCF energy reconstruction change, in Ha.
    pub energy_consistency_change: f64,
}

/// Per-component radial diagnostics, without duplicating common value reports.
#[derive(Debug, Clone, PartialEq)]
pub struct DerivativeRefinement {
    /// ECP atom index.
    pub atom: usize,
    /// Accepted fine radial order.
    pub radial_order: usize,
    /// Comparison radial order.
    pub comparison_order: usize,
    /// Net and noncancelling raw-term derivative changes, in Ha/Bohr.
    pub changes: analytic::Changes,
}

/// Full Cartesian gradient sharing one fixed-mesh model RHF reference.
#[derive(Debug)]
pub struct ModelGradient {
    /// Common state and value reports (`derivative=None` in each report).
    pub reference: ModelRhfResult,
    /// `dE/dR` in Ha/Bohr, atom then x/y/z order.
    pub gradient: Vec<[f64; 3]>,
    /// Derivative-only radial reports per atom/axis, in canonical ECP-site order.
    pub refinement: Vec<[Vec<DerivativeRefinement>; 3]>,
    /// Per-component absolute reconstructed energy discrepancy in Ha.
    pub energy_consistency_change: Vec<[f64; 3]>,
}

impl ModelGradient {
    /// Forces in Ha/Bohr, exactly the negative gradient.
    #[must_use]
    pub fn forces(&self) -> Vec<[f64; 3]> {
        self.gradient.iter().map(|g| g.map(|x| -x)).collect()
    }
}

/// Adapt the radial value/derivative mesh, solve that Hamiltonian, and contract.
///
/// Each direction may select a different mesh. Use [`gradient`] for a shared
/// reference across Cartesian components. SCF uses convergence `1e-11`, at most
/// 200 iterations, and the native default `1e-12` ERI screening; contraction
/// is unscreened. Radial reports do not imply angular-grid error estimates.
///
/// # Errors
/// Inherits [`analytic::directional_terms`] and model RHF refusals. Rejects
/// projected overlap rank, inconsistent Hamiltonian/reports, or energy
/// reconstruction differing by more than `1e-8` Ha. Admits 8 MiB of retained
/// state/reports in addition to temporary integral/SCF/contraction workspaces;
/// reservations release on all exits. No stability or accuracy bound is implied.
pub fn directional(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    settings: analytic::DirectionalSettings,
) -> Result<ModelDirectionalDerivative> {
    let ctx = ctx.child("scf/analytic-model-directional");
    directional_impl(
        &ctx,
        mol,
        basis,
        sites,
        direction,
        Assembly::Reference(settings),
    )
}

pub(crate) fn directional_impl(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    assembly: Assembly,
) -> Result<ModelDirectionalDerivative> {
    ctx.check_cancelled()?;
    qemicore_ints::autodiff::validate(mol, basis)?;
    let _memory = Reservation::new(ctx, super::MODEL_GRADIENT_WORKSPACE_BYTES)?;
    let differential = assembly.directional(ctx, mol, basis, sites, direction, false)?;
    let reference = model_reference(ctx, mol, basis, &differential)?;
    let (derivative, energy_consistency_change) =
        contract(ctx, mol, basis, &reference, direction, &differential)?;
    ctx.check_cancelled()?;
    Ok(ModelDirectionalDerivative {
        reference,
        derivative,
        refinement: differential.refinement,
        energy_consistency_change,
    })
}

/// Stream all Cartesian derivatives against one seed-independent finest mesh.
///
/// Every component must independently pass radial value and derivative
/// convergence. Exact Hamiltonian/value-report identity is checked before
/// contraction. Only one SCF is solved, and no partial vector is returned.
///
/// # Errors
/// Inherits [`directional`] refusals and memory admission. Retains 8 MiB for
/// state/reports, with one temporary differential Hamiltonian at a time.
pub fn gradient(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    settings: analytic::DirectionalSettings,
) -> Result<ModelGradient> {
    let ctx = ctx.child("scf/analytic-model-gradient");
    gradient_impl(&ctx, mol, basis, sites, Assembly::Reference(settings))
}

pub(crate) fn gradient_impl(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    assembly: Assembly,
) -> Result<ModelGradient> {
    ctx.check_cancelled()?;
    qemicore_ints::autodiff::validate(mol, basis)?;
    let _memory = Reservation::new(ctx, super::MODEL_GRADIENT_WORKSPACE_BYTES)?;
    let mut direction = vec![[0.0; 3]; mol.len()];
    direction[0][0] = 1.0;
    let first = assembly.directional(ctx, mol, basis, sites, &direction, true)?;
    let reference = model_reference(ctx, mol, basis, &first)?;
    let mut first = Some(first);
    let mut gradient = vec![[0.0; 3]; mol.len()];
    let mut refinement = Vec::with_capacity(mol.len());
    let mut energy_consistency_change = vec![[0.0; 3]; mol.len()];
    direction[0][0] = 0.0;
    for atom in 0..mol.len() {
        let mut reports = std::array::from_fn(|_| Vec::new());
        for axis in 0..3 {
            ctx.check_cancelled()?;
            direction[atom][axis] = 1.0;
            let differential = if let Some(first) = first.take() {
                first
            } else {
                assembly.directional(ctx, mol, basis, sites, &direction, true)?
            };
            (gradient[atom][axis], energy_consistency_change[atom][axis]) =
                contract(ctx, mol, basis, &reference, &direction, &differential)?;
            reports[axis] = differential
                .refinement
                .into_iter()
                .map(|r| {
                    Ok(DerivativeRefinement {
                        atom: r.atom,
                        radial_order: r.radial_order,
                        comparison_order: r.comparison_order,
                        changes: r.derivative.ok_or_else(super::model_component_mismatch)?,
                    })
                })
                .collect::<Result<_>>()?;
            direction[atom][axis] = 0.0;
        }
        refinement.push(reports);
    }
    ctx.check_cancelled()?;
    Ok(ModelGradient {
        reference,
        gradient,
        refinement,
        energy_consistency_change,
    })
}

fn model_reference(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    differential: &analytic::DirectionalTerms,
) -> Result<ModelRhfResult> {
    let model = analytic::Terms {
        hamiltonian: differential.hamiltonian.hamiltonian.clone(),
        refinement: differential
            .refinement
            .iter()
            .map(|r| {
                let mut value = r.clone();
                value.derivative = None;
                value
            })
            .collect(),
    };
    let reference = crate::rhf::analytic_model::solve(
        ctx,
        mol,
        basis,
        model,
        crate::rhf::ModelSettings {
            convergence: 1e-11,
            max_iterations: 200,
            ..crate::rhf::ModelSettings::default()
        },
    )?;
    if reference.scf.coefficients.cols() != basis.n_functions() {
        return Err(QError::Unsupported {
            what: "model derivative on an overlap-projected reference".into(),
            hint: Some(
                "use a linearly independent basis; projected-subspace response is not implemented"
                    .into(),
            ),
        });
    }
    Ok(reference)
}

fn contract(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &ModelRhfResult,
    direction: &[[f64; 3]],
    differential: &analytic::DirectionalTerms,
) -> Result<(f64, f64)> {
    if reference.model.refinement.len() != differential.refinement.len()
        || !reference
            .model
            .refinement
            .iter()
            .zip(&differential.refinement)
            .all(|(a, b)| {
                a.atom == b.atom
                    && a.radial_order == b.radial_order
                    && a.comparison_order == b.comparison_order
                    && a.value == b.value
                    && a.derivative.is_none()
                    && b.derivative.is_some()
            })
    {
        return Err(super::model_component_mismatch());
    }
    super::contract_model_hamiltonian(
        ctx,
        mol,
        basis,
        &reference.scf,
        &reference.model.hamiltonian,
        direction,
        &differential.hamiltonian,
    )
}

#[cfg(test)]
mod tests;
