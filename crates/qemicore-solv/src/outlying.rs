//! An opt-in correction for the solute charge outside the cavity, reported
//! beside the uncorrected numbers.
//!
//! # The deficit
//!
//! If the solute's charge lay wholly inside the cavity, Gauss's law would fix
//! the total surface charge: `Σ q = −f Q` with `Q` the solute charge and `f`
//! the monopole factor (`f(ε)` for C-PCM and COSMO, `(ε − 1)/ε` for IEF-PCM).
//! An electron density has tails beyond any realistic cavity, so the
//! electronic part of the surface charge falls short of `+f N` and the
//! total misses its target. [`crate::cpcm::Solvation`] and
//! [`crate::smd::SmdReport`] already report both numbers; nothing corrects
//! the difference, and by default nothing here does either.
//!
//! # The correction offered
//!
//! [`run`] splits the surface charge by linearity into the part the nuclei
//! induce and the part the electrons induce, `q = q_nuc + q_el`, and scales
//! each to its own Gauss value:
//!
//! ```text
//! λ_nuc = −f Z / Σ q_nuc      λ_el = +f N / Σ q_el      q' = λ_nuc q_nuc + λ_el q_el
//! E'    = ½ Σ q'_k V_k
//! ```
//!
//! Scaling the parts separately, rather than the total, is what makes it work
//! for a neutral solute, whose total target is zero. The nuclear part is
//! a set of point charges inside the cavity, so `λ_nuc` differs from 1 only by
//! the discretisation error; `λ_el` carries the outlying charge.
//!
//! # What it is worth
//!
//! It is post-SCF and not variational: the density is not reconverged with
//! the corrected charges, and nothing differentiates it. It is one of the
//! charge-rescaling schemes Herbert (2021) lists as ad hoc, of which he
//! writes that tests against exact Poisson solutions suggest none is very
//! satisfactory. It is offered because COSMO-RS-type tools expect a surface
//! whose total charge obeys Gauss's law (the `.cosmo` format has a
//! "corrected" charge column, [`crate::cosmo_file`]), and because the size of
//! the correction is itself a diagnostic of how much density escapes. The
//! deficit and the energy change are always reported with it; the
//! uncorrected energy stays the model's answer.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_scf::fock::Density;

use crate::cavity::Cavity;
use crate::surface::{Response, SurfacePotential, SurfaceSolver};

/// Whether to apply the correction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutlyingCorrection {
    /// Report the deficit only: the default and the existing behaviour.
    #[default]
    None,
    /// Rescale the nuclear and electronic surface charges separately to their
    /// Gauss values (module documentation).
    Renormalise,
}

/// The correction's record.
#[derive(Debug, Clone, PartialEq)]
pub struct Correction {
    /// Name of the scheme, for provenance.
    pub scheme: &'static str,
    /// The monopole factor `f`.
    pub monopole_factor: f64,
    /// `Σ q_nuc` before scaling.
    pub nuclear_sum: f64,
    /// `Σ q_el` before scaling.
    pub electronic_sum: f64,
    /// `−f Z`.
    pub ideal_nuclear: f64,
    /// `+f N`.
    pub ideal_electronic: f64,
    /// `λ_nuc`.
    pub nuclear_scale: f64,
    /// `λ_el`.
    pub electronic_scale: f64,
    /// `Σ q − (−f Q)` before correction, in elementary charges.
    pub deficit: f64,
    /// The corrected charges, one per element.
    pub charges: Vec<f64>,
    /// The uncorrected reaction-field energy, Hartree.
    pub energy: f64,
    /// `½ Σ q'_k V_k`, Hartree.
    pub corrected_energy: f64,
}

impl Correction {
    /// `corrected_energy − energy`, Hartree.
    #[must_use]
    pub fn energy_correction(&self) -> f64 {
        self.corrected_energy - self.energy
    }
}

fn scale(ideal: f64, actual: f64) -> f64 {
    // No charge of this kind (no electrons, or a vacuum) leaves it alone.
    if ideal == 0.0 || actual == 0.0 {
        1.0
    } else {
        ideal / actual
    }
}

/// Apply the correction to `potential` on `solver`, for a solute of total
/// nuclear (or classical) charge `nuclear_charge` and `electrons` electrons.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a non-finite charge count and
/// [`QError::Numeric`] for a potential that does not match the cavity.
pub fn correct(
    solver: &SurfaceSolver,
    potential: &SurfacePotential,
    nuclear_charge: f64,
    electrons: f64,
) -> Result<Correction> {
    if !(nuclear_charge.is_finite() && electrons.is_finite()) {
        return Err(QError::InvalidInput {
            field: "outlying".into(),
            message: "the solute's charge counts must be finite".into(),
        });
    }
    let f = solver.monopole_factor();
    let nuclear = solver.charges(&potential.nuclear)?;
    let electronic = solver.charges(&potential.electronic)?;
    let total = potential.total();
    let nuclear_sum: f64 = nuclear.iter().sum();
    let electronic_sum: f64 = electronic.iter().sum();
    let ideal_nuclear = -f * nuclear_charge;
    let ideal_electronic = f * electrons;
    let nuclear_scale = scale(ideal_nuclear, nuclear_sum);
    let electronic_scale = scale(ideal_electronic, electronic_sum);
    let charges: Vec<f64> = nuclear
        .iter()
        .zip(&electronic)
        .map(|(n, e)| nuclear_scale * n + electronic_scale * e)
        .collect();
    let energy = 0.5
        * nuclear
            .iter()
            .zip(&electronic)
            .zip(&total)
            .map(|((n, e), v)| (n + e) * v)
            .sum::<f64>();
    let corrected_energy = 0.5 * charges.iter().zip(&total).map(|(q, v)| q * v).sum::<f64>();
    Ok(Correction {
        scheme: "separate nuclear/electronic renormalisation",
        monopole_factor: f,
        nuclear_sum,
        electronic_sum,
        ideal_nuclear,
        ideal_electronic,
        nuclear_scale,
        electronic_scale,
        deficit: nuclear_sum + electronic_sum + f * (nuclear_charge - electrons),
        charges,
        energy,
        corrected_energy,
    })
}

/// The outlying-charge correction of `mol`'s converged `density` on `cavity`
/// in the continuum `response`.
///
/// # Errors
/// As [`SurfaceSolver::new`] and [`SurfacePotential::quantum`].
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Density<'_>,
    cavity: Cavity,
    response: Response,
) -> Result<Correction> {
    let ctx = ctx.child("outlying-charge");
    let potential = SurfacePotential::quantum(&ctx, mol, basis, density, &cavity, false)?;
    let solver = SurfaceSolver::new(&ctx, cavity, response)?;
    let nuclear: f64 = mol.atoms.iter().map(|a| f64::from(a.z)).sum();
    let electrons = nuclear - f64::from(mol.charge);
    correct(&solver, &potential, nuclear, electrons)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cavity::{self, Sphere};
    use crate::cpcm::{Screening, SoluteCharge};

    /// Classical charges inside a sphere: no escaped charge, so the scales
    /// are 1 to the discretisation error and the correction is tiny; a
    /// charge placed outside is the escaped charge, and the correction
    /// restores Gauss's law exactly.
    #[test]
    fn the_correction_restores_gauss_and_is_inert_without_escaped_charge() {
        let ctx = Ctx::new();
        let cavity = cavity::from_spheres(
            &ctx,
            &[Sphere {
                centre: [0.0; 3],
                radius: 3.0,
            }],
            4,
        )
        .unwrap();
        let solver = SurfaceSolver::new(
            &ctx,
            cavity.clone(),
            Response::Conductor {
                screening: Screening::Cpcm,
                epsilon: 78.39,
            },
        )
        .unwrap();
        let inside = SurfacePotential::classical(
            &cavity,
            &[SoluteCharge {
                position: [0.3, 0.2, -0.4],
                charge: 1.0,
            }],
        )
        .unwrap();
        let record = correct(&solver, &inside, 1.0, 0.0).unwrap();
        assert!(record.deficit.abs() < 1e-3, "{}", record.deficit);
        assert!((record.nuclear_scale - 1.0).abs() < 1e-3);
        assert_eq!(record.electronic_scale.to_bits(), 1.0_f64.to_bits());
        let corrected: f64 = record.charges.iter().sum();
        assert!((corrected + record.monopole_factor).abs() < 1e-13);
        assert!(record.energy_correction().abs() < 1e-3 * record.energy.abs());

        // An "electron" cloud with charge outside: put a classical negative
        // charge beyond the surface, labelled electronic by hand.
        let mut potential = SurfacePotential::classical(
            &cavity,
            &[SoluteCharge {
                position: [0.0, 0.0, 0.0],
                charge: 1.0,
            }],
        )
        .unwrap();
        let cloud = SurfacePotential::classical(
            &cavity,
            &[
                SoluteCharge {
                    position: [0.0, 0.0, 1.0],
                    charge: -0.6,
                },
                SoluteCharge {
                    position: [0.0, 0.0, 3.6],
                    charge: -0.4,
                },
            ],
        )
        .unwrap();
        potential.electronic = cloud.nuclear;
        let record = correct(&solver, &potential, 1.0, 1.0).unwrap();
        assert!(record.deficit.abs() > 0.05, "{}", record.deficit);
        let corrected: f64 = record.charges.iter().sum();
        assert!(corrected.abs() < 1e-13);
        assert!(record.electronic_scale > 1.0);
    }
}
