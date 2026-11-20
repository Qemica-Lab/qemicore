//! Stationary valence UHF/ROHF model derivatives on the wider native domain.
//!
//! Assumes a smooth stationary branch, full overlap rank and fixed basis/mesh
//! choices. Native dual kernels differentiate the physical spin Lagrangian, not
//! SCF iterations or mesh selection. No stability or physical ECP certificate.
//! Final occupied orbital labels must reproduce the converged spin densities;
//! inconsistent/non-Aufbau labels are refused, not silently reassigned.

use super::{Rohf, Settings, Uhf};
use crate::grad::autodiff::analytic_model::Assembly;
use crate::rohf::Convention;
use qemicore_basis::BasisSet;
use qemicore_common::{
    Result,
    ctx::{Ctx, Detail},
};
use qemicore_ints::relativistic::semilocal::{
    Site,
    analytic::{self, wide},
};
use qemicore_mol::Molecule;
use qemicore_tensor::workspace::Reservation;

pub use crate::grad::autodiff::analytic_model::DerivativeRefinement;
use contraction::{Reference, contract};
pub use wide::DirectionalSettings;
pub(in crate::model) mod contraction;
pub(in crate::model) mod ordinary;

pub(in crate::model) const REPORT_BYTES: u64 = 8 << 20;

/// One derivative with its own accepted-mesh, typed model reference.
#[derive(Debug)]
pub struct Directional<'ctx, R> {
    /// Converged native reference on exactly the accepted derivative mesh.
    pub reference: R,
    /// Directional energy derivative, in Ha/Bohr.
    pub derivative: f64,
    /// Net and raw-term radial changes, not certified error bounds.
    pub refinement: Vec<analytic::Refinement>,
    /// Absolute unscreened energy reconstruction discrepancy, in Ha.
    pub energy_consistency_change: f64,
    _memory: Reservation<'ctx>,
}

/// Full Cartesian gradient and a single common finest-mesh model reference.
#[derive(Debug)]
pub struct Gradient<'ctx, R> {
    /// Typed common reference and value reports without derivative channels.
    pub reference: R,
    /// Energy derivatives in atom/x-y-z order, in Ha/Bohr.
    pub gradient: Vec<[f64; 3]>,
    /// Independent derivative-only radial comparisons for each component.
    pub refinement: Vec<[Vec<DerivativeRefinement>; 3]>,
    /// Per-component absolute unscreened energy discrepancy, in Ha.
    pub energy_consistency_change: Vec<[f64; 3]>,
    memory: Reservation<'ctx>,
}

impl<R> Gradient<'_, R> {
    /// Forces in Ha/Bohr, exactly the negative gradient.
    #[must_use]
    pub fn forces(&self) -> Vec<[f64; 3]> {
        self.gradient.iter().map(|g| g.map(|x| -x)).collect()
    }
}

impl<'ctx, R> Gradient<'ctx, R> {
    pub(in crate::model) fn map_reference<T>(self, map: impl FnOnce(R) -> T) -> Gradient<'ctx, T> {
        Gradient {
            reference: map(self.reference),
            gradient: self.gradient,
            refinement: self.refinement,
            energy_consistency_change: self.energy_consistency_change,
            memory: self.memory,
        }
    }
}

fn settings(radial: wide::Settings) -> Settings {
    Settings {
        convergence: 1e-11,
        max_iterations: 256,
        radial,
        ..Settings::default()
    }
}

/// Refine and solve a native model UHF directional energy derivative.
/// SCF uses 1e-11 convergence, at most 256 iterations and coupled-spin DIIS.
///
/// # Errors
/// Inherits wider integral and model UHF guards. Refuses projected overlap rank,
/// inconsistent Hamiltonian/value reports and energy reconstruction above 1e-8
/// Ha. Retains 8 MiB reports plus the reference's 8 MiB and temporary native
/// workspaces. All reservations release on failure or when results are dropped.
pub fn uhf_directional<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    controls: DirectionalSettings,
) -> Result<Directional<'ctx, Uhf<'ctx>>> {
    directional(
        ctx,
        mol,
        basis,
        sites,
        direction,
        Assembly::Wide(controls),
        |terms| super::solve_uhf(ctx, mol, basis, settings(controls.value), || Ok(terms)),
    )
}

/// Refine and solve a native model ROHF directional energy derivative.
/// Uses the physical shared-orbital multiplier, not effective orbital energies.
///
/// # Errors
/// Inherits [`uhf_directional`] and ROHF stationarity guards for either diagonal
/// convention. Neither a symmetric multiplier nor convergence certifies stability.
pub fn rohf_directional<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    controls: DirectionalSettings,
    convention: Convention,
) -> Result<Directional<'ctx, Rohf<'ctx>>> {
    directional(
        ctx,
        mol,
        basis,
        sites,
        direction,
        Assembly::Wide(controls),
        |terms| {
            super::solve_rohf(
                ctx,
                mol,
                basis,
                settings(controls.value),
                convention,
                || Ok(terms),
            )
        },
    )
}

/// Full native UHF model gradient on one finest-mesh reference.
///
/// # Errors
/// Inherits [`uhf_directional`]. Every component must independently satisfy
/// value/derivative refinement and exact common-reference identity. Returns no
/// partial vector on any failure, including late cancellation/refinement failure.
pub fn uhf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    controls: DirectionalSettings,
) -> Result<Gradient<'ctx, Uhf<'ctx>>> {
    gradient(ctx, mol, basis, sites, Assembly::Wide(controls), |terms| {
        super::solve_uhf(ctx, mol, basis, settings(controls.value), || Ok(terms))
    })
}

/// Full native ROHF model gradient on one finest-mesh shared-orbital reference.
/// Both existing ROHF conventions use physical spin Focks for Pulay response.
///
/// # Errors
/// Inherits [`rohf_directional`] and [`uhf`]'s common-reference/failure contract.
pub fn rohf<'ctx>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    controls: DirectionalSettings,
    convention: Convention,
) -> Result<Gradient<'ctx, Rohf<'ctx>>> {
    gradient(ctx, mol, basis, sites, Assembly::Wide(controls), |terms| {
        super::solve_rohf(
            ctx,
            mol,
            basis,
            settings(controls.value),
            convention,
            || Ok(terms),
        )
    })
}

pub(in crate::model) fn values(differential: &analytic::DirectionalTerms) -> analytic::Terms {
    analytic::Terms {
        hamiltonian: differential.hamiltonian.hamiltonian.clone(),
        refinement: differential
            .refinement
            .iter()
            .map(|r| {
                let mut r = r.clone();
                r.derivative = None;
                r
            })
            .collect(),
    }
}

pub(in crate::model) fn directional<'ctx, R: Reference>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    direction: &[[f64; 3]],
    assembly: Assembly,
    solve: impl FnOnce(analytic::Terms) -> Result<R>,
) -> Result<Directional<'ctx, R>> {
    ctx.check_cancelled()?;
    qemicore_ints::autodiff::validate(mol, basis)?;
    let memory = Reservation::new(ctx, REPORT_BYTES)?;
    let differential = assembly.directional(ctx, mol, basis, sites, direction, false)?;
    let reference = solve(values(&differential))?;
    reference.validate_reference(ctx, mol, basis)?;
    let w = reference.weighted(ctx, mol, basis)?;
    let (derivative, energy_consistency_change) =
        contract(ctx, mol, basis, &reference, direction, &differential, &w)?;
    ctx.check_cancelled()?;
    Ok(Directional {
        reference,
        derivative,
        refinement: differential.refinement,
        energy_consistency_change,
        _memory: memory,
    })
}

pub(in crate::model) fn gradient<'ctx, R: Reference>(
    ctx: &'ctx Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    sites: &[Site<'_>],
    assembly: Assembly,
    solve: impl FnOnce(analytic::Terms) -> Result<R>,
) -> Result<Gradient<'ctx, R>> {
    ctx.check_cancelled()?;
    qemicore_ints::autodiff::validate(mol, basis)?;
    let memory = Reservation::new(ctx, REPORT_BYTES)?;
    let mut direction = vec![[0.; 3]; mol.len()];
    direction[0][0] = 1.;
    let first = assembly.directional(ctx, mol, basis, sites, &direction, true)?;
    let reference = solve(values(&first))?;
    reference.validate_reference(ctx, mol, basis)?;
    let w = reference.weighted(ctx, mol, basis)?;
    let mut first = Some(first);
    direction[0][0] = 0.;
    let mut gradient = vec![[0.; 3]; mol.len()];
    let mut energy_consistency_change = vec![[0.; 3]; mol.len()];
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
            (gradient[atom][axis], energy_consistency_change[atom][axis]) =
                contract(ctx, mol, basis, &reference, &direction, &differential, &w)?;
            reports[axis] = differential
                .refinement
                .into_iter()
                .map(|r| {
                    Ok(DerivativeRefinement {
                        atom: r.atom,
                        radial_order: r.radial_order,
                        comparison_order: r.comparison_order,
                        changes: r.derivative.ok_or_else(contraction::mismatch)?,
                    })
                })
                .collect::<Result<_>>()?;
            direction[atom][axis] = 0.;
            ctx.partial(
                None,
                None,
                None,
                Detail::GradientComponent {
                    atom,
                    axis,
                    value: gradient[atom][axis],
                },
            );
        }
        refinement.push(reports);
    }
    ctx.check_cancelled()?;
    Ok(Gradient {
        reference,
        gradient,
        refinement,
        energy_consistency_change,
        memory,
    })
}

#[cfg(test)]
mod tests;
