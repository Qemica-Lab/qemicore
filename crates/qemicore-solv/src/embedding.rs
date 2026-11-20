//! Electrostatic embedding in external point charges: the QM side of QM/MM.
//!
//! # Placement
//!
//! Electrostatic embedding is one module — a one-electron operator, a constant
//! and their derivatives — and shares its only machinery (potential integrals
//! at points that are not nuclei) with the continuum model, so it lives here
//! rather than in a crate of its own. A molecular-mechanics force field is *not*
//! here and is never required: it sits behind the plain-data contract at the
//! bottom of this module ([`EmbeddingRequest`], [`EmbeddingResponse`]).
//!
//! # The model, and its signs
//!
//! External charges `q_k` at `r_k` act on the quantum system through their
//! Coulomb potential and are not themselves polarised. An electron carries
//! charge −1, so with `A_k,μν = ⟨μ| 1/|r − r_k| |ν⟩`:
//!
//! ```text
//! h^emb_μν = −Σ_k q_k A_k,μν                 one-electron term
//! E^nuc    = Σ_A Σ_k Z_A q_k / |R_A − r_k|   nuclei–charge energy
//! E^emb    = Tr(P h^emb) + E^nuc
//! ```
//!
//! A positive charge lowers the energy of nearby electrons and raises that of
//! nearby nuclei; for a neutral atom far away the two cancel. `h^emb` does not
//! depend on the density, so the term is its own Fock contribution and the
//! SCF stays variational. The tests pin the sign and the magnitude against a
//! closed form (a one-function hydrogen atom, whose density is fixed) and
//! against the charge–dipole law at long range.
//!
//! The Coulomb energy of the charges with *one another* is **excluded**: it
//! belongs to whoever owns the charges, and every result says so through
//! [`SelfEnergy::Excluded`].
//!
//! # Forces
//!
//! The embedding energy depends on the charge positions only through `A_k`
//! and `E^nuc`, and the basis functions do not move with an external charge,
//! so the force on a charge is the Hellmann–Feynman one — exact for a
//! converged SCF density — and is the charge times the quantum system's
//! electric field at its site. [`Embedding::sites`] returns potential, field
//! and force for every charge.
//!
//! The force on a *quantum* atom also needs the derivative of `A_k` with
//! respect to the basis-function centres. [`Embedding::forces_on_atoms`]
//! returns the embedding's contribution at fixed density, to be added to the
//! ordinary SCF gradient evaluated on the embedded solution
//! ([`crate::gradient::run`] does that sum). Both come from one batched
//! derivative sweep over all charges, `qemicore_ints::site_potential`, whose
//! cost is that of the value integrals: `K · n_shell²` shell pairs.
//!
//! # Gaussian charges
//!
//! A point charge close to the quantum region over-polarises it: the
//! electrons are drawn into a `1/r` well that a real atom's charge cloud does
//! not have. [`run_gaussian`] replaces each charge by a normalised Gaussian
//! `q_k (ζ_k/π)^{3/2} exp(−ζ_k|r − r_k|²)`, whose potential is
//! `q_k erf(√ζ_k |r − r_k|)/|r − r_k|` — for the electrons through the
//! attenuated integrals, for the nuclei in closed form. As `ζ_k → ∞` it is
//! the point charge, which a test asserts for energies and forces. The
//! exponents are the caller's model: none is defaulted.
//!
//! The [`EmbeddingRequest`] contract has no width field; Gaussian charges are
//! a library entry point only.
//!
//! # Not implemented
//!
//! Charges closer than [`MIN_NUCLEUS_DISTANCE`] to a nucleus are refused,
//! Gaussian or not.
//!
//! # Units
//!
//! Bohr, elementary charges and Hartree throughout, including across the
//! serialization boundary: positions in Bohr, potentials in Hartree per
//! elementary charge, fields in Hartree per elementary charge per Bohr,
//! forces in Hartree per Bohr.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::IntegralEngine;
use qemicore_ints::site_potential::{self, Kernel};
use qemicore_mol::{Atom, Molecule};
use qemicore_scf::driver::trace_product;
use qemicore_scf::fock::{Contribution, Density, Evaluated, FockContribution};
use qemicore_tensor::dense::Matrix;
use serde::{Deserialize, Serialize};

use crate::cavity::{smeared_coulomb, smeared_coulomb_slope};
use crate::potential::accumulate;

/// Identifier of the data contract in this module.
pub const CONTRACT_SCHEMA: &str = "qemicore.embedding/1";

/// An external charge closer to a nucleus than this, in Bohr, is refused.
///
/// A charge on top of a nucleus has an infinite nuclei–charge energy, and one
/// within rounding of it a meaningless one. This is a guard against that
/// singularity, not a statement about how close a charge may physically sit:
/// a bare point charge well inside an atom over-polarises it long before this
/// bound is reached, which is the caller's modelling decision.
pub const MIN_NUCLEUS_DISTANCE: f64 = 1e-6;

/// The most external charges one embedding accepts.
pub const MAX_CHARGES: usize = 1_000_000;

/// One external point charge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PointCharge {
    /// Position, in Bohr.
    pub position: [f64; 3],
    /// Charge, in elementary charges.
    pub charge: f64,
}

/// What an embedding result leaves out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelfEnergy {
    /// The Coulomb energy of the external charges with one another is not in
    /// any number returned here.
    Excluded,
}

/// The embedding energy of one density, split by origin.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingEnergy {
    /// `Tr(P h^emb)`: electrons with the external charges, in Hartree.
    pub electronic: f64,
    /// `E^nuc`: nuclei with the external charges, in Hartree.
    pub nuclear: f64,
    /// Their sum.
    pub total: f64,
    /// The charges' mutual energy, which is not included.
    pub charge_self_energy: SelfEnergy,
}

/// What a molecular-mechanics engine hands the quantum calculation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingRequest {
    /// Must equal [`CONTRACT_SCHEMA`].
    pub schema: String,
    /// The external charges, in the engine's own order.
    pub charges: Vec<PointCharge>,
}

impl EmbeddingRequest {
    /// Wrap a list of charges in the current schema.
    #[must_use]
    pub fn new(charges: Vec<PointCharge>) -> Self {
        Self {
            schema: CONTRACT_SCHEMA.into(),
            charges,
        }
    }

    /// Check the schema identifier and every charge.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for a foreign schema, an empty or
    /// oversized list, or a non-finite position or charge.
    pub fn validate(&self) -> Result<()> {
        if self.schema != CONTRACT_SCHEMA {
            return Err(invalid(format!(
                "schema {:?} is not {CONTRACT_SCHEMA:?}",
                self.schema
            )));
        }
        validate_charges(&self.charges)
    }
}

/// What the quantum calculation hands back.
///
/// Per-charge arrays are in the request's order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingResponse {
    /// [`CONTRACT_SCHEMA`].
    pub schema: String,
    /// The embedding energy.
    pub energy: EmbeddingEnergy,
    /// Electrostatic potential of the quantum system (nuclei and electrons)
    /// at each charge: `∂E^emb/∂q_k`, in Hartree per elementary charge.
    pub potential: Vec<f64>,
    /// Electric field of the quantum system at each charge.
    pub field: Vec<[f64; 3]>,
    /// Force on each charge, `q_k` times the field there.
    pub forces_on_charges: Vec<[f64; 3]>,
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "embedding.charges".into(),
        message,
    }
}

fn validate_charges(charges: &[PointCharge]) -> Result<()> {
    if charges.is_empty() {
        return Err(invalid("an embedding needs at least one charge".into()));
    }
    if charges.len() > MAX_CHARGES {
        return Err(invalid(format!(
            "{} charges exceed the limit of {MAX_CHARGES}",
            charges.len()
        )));
    }
    for (index, charge) in charges.iter().enumerate() {
        if !(charge.charge.is_finite() && charge.position.iter().all(|c| c.is_finite())) {
            return Err(invalid(format!(
                "charge {index} has a non-finite position or value"
            )));
        }
    }
    Ok(())
}

fn separation(atom: &Atom, position: [f64; 3]) -> ([f64; 3], f64) {
    let delta = [
        atom.position.x - position[0],
        atom.position.y - position[1],
        atom.position.z - position[2],
    ];
    let distance = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    (delta, distance)
}

/// The embedding of one molecule in one set of external charges.
///
/// Built by [`run`]; passed to the SCF drivers as their Fock contribution.
#[derive(Debug, Clone)]
pub struct Embedding {
    one_electron: Matrix<f64>,
    nuclear_energy: f64,
    charges: Vec<PointCharge>,
    exponents: Option<Vec<f64>>,
}

/// Prepare the embedding of `mol` in `charges`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an empty or oversized list, a
/// non-finite charge or position, or a charge within
/// [`MIN_NUCLEUS_DISTANCE`] of a nucleus; [`QError::MemoryExceeded`],
/// [`QError::Cancelled`] and the integral engine's refusals otherwise.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    charges: &[PointCharge],
) -> Result<Embedding> {
    let ctx = ctx.child("embedding");
    ctx.check_cancelled()?;
    validate_charges(charges)?;
    let nuclear_energy = nuclear_energy(mol, charges, None)?;
    let points: Vec<[f64; 3]> = charges.iter().map(|c| c.position).collect();
    // Weights −q_k: the electron's charge.
    let weights: Vec<f64> = charges.iter().map(|c| -c.charge).collect();
    let one_electron = accumulate(&ctx, basis, engine, &points, &weights)?;
    Ok(Embedding {
        one_electron,
        nuclear_energy,
        charges: charges.to_vec(),
        exponents: None,
    })
}

/// Prepare the embedding of `mol` in Gaussian charges: charge `charges[k]`
/// spread as `q_k (ζ_k/π)^{3/2} exp(−ζ_k|r − r_k|²)` with
/// `ζ_k = exponents[k]`, in inverse square Bohr.
///
/// The one-electron term is evaluated by the native batched integrals
/// (`qemicore_ints::site_potential`), whatever engine the SCF uses.
///
/// # Errors
/// As [`run`], and [`QError::InvalidInput`] unless there is one positive,
/// finite exponent per charge.
pub fn run_gaussian(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    charges: &[PointCharge],
    exponents: &[f64],
) -> Result<Embedding> {
    let ctx = ctx.child("embedding");
    ctx.check_cancelled()?;
    validate_charges(charges)?;
    if exponents.len() != charges.len() {
        return Err(QError::InvalidInput {
            field: "embedding.exponents".into(),
            message: format!(
                "{} Gaussian exponents for {} charges; one per charge is required",
                exponents.len(),
                charges.len()
            ),
        });
    }
    if let Some(index) = exponents.iter().position(|z| !(z.is_finite() && *z > 0.0)) {
        return Err(QError::InvalidInput {
            field: "embedding.exponents".into(),
            message: format!(
                "charge {index} has Gaussian exponent {}; an exponent must be positive and \
                 finite (a point charge is embedding::run)",
                exponents[index]
            ),
        });
    }
    let nuclear_energy = nuclear_energy(mol, charges, Some(exponents))?;
    let points: Vec<[f64; 3]> = charges.iter().map(|c| c.position).collect();
    let weights: Vec<f64> = charges.iter().map(|c| -c.charge).collect();
    let one_electron = site_potential::weighted_matrix(
        &ctx,
        basis,
        &points,
        Kernel::Gaussian(exponents),
        &weights,
    )?;
    Ok(Embedding {
        one_electron,
        nuclear_energy,
        charges: charges.to_vec(),
        exponents: Some(exponents.to_vec()),
    })
}

/// The interaction of a unit nuclear charge with unit external charge `k` at
/// distance `d`, and `(1/d) d/dd` of it: `1/d` for a point charge,
/// `erf(√ζ d)/d` for a Gaussian.
fn nuclear_kernel(exponents: Option<&[f64]>, k: usize, d: f64) -> (f64, f64) {
    match exponents {
        None => (1.0 / d, -1.0 / (d * d * d)),
        Some(exponents) => {
            let kappa = exponents[k].sqrt();
            (smeared_coulomb(kappa, d), smeared_coulomb_slope(kappa, d))
        }
    }
}

/// `E^nuc`, refusing a charge on top of a nucleus.
fn nuclear_energy(
    mol: &Molecule,
    charges: &[PointCharge],
    exponents: Option<&[f64]>,
) -> Result<f64> {
    let mut energy = 0.0;
    for (index, charge) in charges.iter().enumerate() {
        for (label, atom) in mol.atoms.iter().enumerate() {
            let (_, distance) = separation(atom, charge.position);
            if distance < MIN_NUCLEUS_DISTANCE {
                return Err(invalid(format!(
                    "charge {index} is {distance:e} Bohr from the nucleus of atom {label}; \
                     a charge on top of a nucleus has no finite energy"
                )));
            }
            energy +=
                f64::from(atom.z) * charge.charge * nuclear_kernel(exponents, index, distance).0;
        }
    }
    Ok(energy)
}

impl Embedding {
    /// The one-electron term `h^emb`, in Hartree.
    #[must_use]
    pub fn one_electron(&self) -> &Matrix<f64> {
        &self.one_electron
    }

    /// The external charges, in the order given.
    #[must_use]
    pub fn charges(&self) -> &[PointCharge] {
        &self.charges
    }

    /// The Gaussian exponents, one per charge, or `None` for point charges.
    #[must_use]
    pub fn exponents(&self) -> Option<&[f64]> {
        self.exponents.as_deref()
    }

    fn kernel(&self) -> Kernel<'_> {
        self.exponents
            .as_deref()
            .map_or(Kernel::Point, Kernel::Gaussian)
    }

    fn total_density(&self, density: &Density<'_>) -> Result<Matrix<f64>> {
        let total = density.total()?;
        let n = self.one_electron.rows();
        if total.rows() != n || total.cols() != n {
            return Err(QError::Numeric {
                operation: "embedding".into(),
                message: format!(
                    "the density is {}x{}, not {n}x{n}",
                    total.rows(),
                    total.cols()
                ),
            });
        }
        Ok(total)
    }

    /// The embedding energy of `density`.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] if the density does not match the basis.
    pub fn energy(&self, density: &Density<'_>) -> Result<EmbeddingEnergy> {
        let total = self.total_density(density)?;
        let electronic = trace_product(&total, &self.one_electron);
        Ok(EmbeddingEnergy {
            electronic,
            nuclear: self.nuclear_energy,
            total: electronic + self.nuclear_energy,
            charge_self_energy: SelfEnergy::Excluded,
        })
    }

    /// Energy, and the quantum system's potential, field and force at every
    /// external charge: the reply to an [`EmbeddingRequest`].
    ///
    /// For Gaussian charges the potential and field are those the Gaussian
    /// feels, averaged over its own distribution, so that the potential is
    /// still `∂E^emb/∂q_k` and the force still `−∂E^emb/∂r_k`.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] for a density that does not match the
    /// basis, [`QError::Cancelled`] on cancellation, and the integral layer's
    /// refusals.
    pub fn sites(
        &self,
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        density: &Density<'_>,
    ) -> Result<EmbeddingResponse> {
        let ctx = ctx.child("embedding/sites");
        let total = self.total_density(density)?;
        let points: Vec<[f64; 3]> = self.charges.iter().map(|c| c.position).collect();
        let kernel = self.kernel();
        let electrons = site_potential::potentials(&ctx, basis, &total, &points, kernel)?;
        // Unit weights: the derivative of each site's own Tr(P A_k).
        let unit = vec![1.0; points.len()];
        let derivative =
            site_potential::gradient(&ctx, basis, mol.len(), &total, &points, kernel, &unit)?;

        let mut potential = Vec::with_capacity(points.len());
        let mut field = Vec::with_capacity(points.len());
        for (index, site) in points.iter().enumerate() {
            ctx.check_cancelled()?;
            // The electrons' potential is −Tr(P A_k), so their field,
            // −∇ of it, is +∇ Tr(P A_k).
            let mut value = -electrons[index];
            let mut vector = derivative.sites[index];
            for atom in &mol.atoms {
                let (delta, distance) = separation(atom, *site);
                let (kernel_value, slope) =
                    nuclear_kernel(self.exponents.as_deref(), index, distance);
                let z = f64::from(atom.z);
                value += z * kernel_value;
                for axis in 0..3 {
                    // −∂/∂r_k of Z s(|r_k − R_A|) = −Z s′/d (r_k − R_A)
                    // = Z (s′/d) delta: away from a positive nucleus.
                    vector[axis] += z * slope * delta[axis];
                }
            }
            potential.push(value);
            field.push(vector);
        }
        let forces_on_charges = self
            .charges
            .iter()
            .zip(&field)
            .map(|(charge, e)| {
                [
                    charge.charge * e[0],
                    charge.charge * e[1],
                    charge.charge * e[2],
                ]
            })
            .collect();
        Ok(EmbeddingResponse {
            schema: CONTRACT_SCHEMA.into(),
            energy: self.energy(density)?,
            potential,
            field,
            forces_on_charges,
        })
    }

    /// The embedding's contribution to the force on every quantum atom, at
    /// fixed density: `−∂E^emb/∂R_A`, in Hartree per Bohr.
    ///
    /// Add it to the negative of the ordinary SCF gradient evaluated on the
    /// embedded solution to obtain the total force, or call
    /// [`crate::gradient::run`], which does. One batched derivative sweep over
    /// all charges.
    ///
    /// # Errors
    /// As [`Self::sites`].
    pub fn forces_on_atoms(
        &self,
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        density: &Density<'_>,
    ) -> Result<Vec<[f64; 3]>> {
        let ctx = ctx.child("embedding/forces");
        let total = self.total_density(density)?;
        let points: Vec<[f64; 3]> = self.charges.iter().map(|c| c.position).collect();
        let weights: Vec<f64> = self.charges.iter().map(|c| c.charge).collect();
        let derivative = site_potential::gradient(
            &ctx,
            basis,
            mol.len(),
            &total,
            &points,
            self.kernel(),
            &weights,
        )?;

        // E^emb = −Σ_k q_k Tr(P A_k) + Σ_Ak Z_A q_k s_k(d): the electronic
        // term's force on the basis centres is +Σ_k q_k ∂Tr(P A_k)/∂R_A.
        let mut forces = derivative.centres;
        for (index, charge) in self.charges.iter().enumerate() {
            for (label, atom) in mol.atoms.iter().enumerate() {
                let (delta, distance) = separation(atom, charge.position);
                let (_, slope) = nuclear_kernel(self.exponents.as_deref(), index, distance);
                let z = f64::from(atom.z);
                for axis in 0..3 {
                    // ∂E^nuc/∂R_A = Z q (s′/d)(R_A − r_k).
                    forces[label][axis] -= z * charge.charge * slope * delta[axis];
                }
            }
        }
        Ok(forces)
    }
}

impl FockContribution for Embedding {
    fn name(&self) -> &'static str {
        "point-charge-embedding"
    }

    fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        ctx.check_cancelled()?;
        let energy = self.energy(density)?;
        Ok(Evaluated {
            energy: energy.total,
            fock: Some(Contribution::Restricted(self.one_electron.clone())),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_request_validates_its_schema_and_charges() {
        let good = PointCharge {
            position: [1.0, 2.0, 3.0],
            charge: -0.8,
        };
        assert!(EmbeddingRequest::new(vec![good]).validate().is_ok());
        let foreign = EmbeddingRequest {
            schema: "someone.else/1".into(),
            charges: vec![good],
        };
        assert_eq!(foreign.validate().unwrap_err().code(), "INVALID_INPUT");
        assert_eq!(
            EmbeddingRequest::new(Vec::new())
                .validate()
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        for bad in [
            PointCharge {
                position: [f64::NAN, 0.0, 0.0],
                charge: 1.0,
            },
            PointCharge {
                position: [0.0; 3],
                charge: f64::INFINITY,
            },
        ] {
            assert_eq!(
                EmbeddingRequest::new(vec![good, bad])
                    .validate()
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
    }
}
