//! Explicit finite Gaussian charge distributions, without an isotope database.
//! rho_A(r)=Z_A (zeta_A/pi)^(3/2) exp(-zeta_A |r-R_A|²),
//! zeta_A=3/(2 r_rms,A²). V_A=-Z_A erf(sqrt(zeta_A)*r)/r.
//! See Saue (1996), section 1.7, equations 1.120–1.125:
//! <https://www.diracprogram.org/lib/exe/fetch.php?media=dissertations:trond_saue.pdf>.

use super::{MAX_AOS, invalid};
use qemicore_common::{
    Result,
    ctx::Ctx,
    units::{Energy, Length},
};
use qemicore_mol::Molecule;
use qemicore_tensor::dual::Real;

/// Nuclear potential actually used by native molecular assembly.
#[derive(Debug, Clone, PartialEq)]
pub enum NuclearModel {
    /// Bare Coulomb point charges; unchanged default of existing job methods.
    Point,
    /// Spherical normalized Gaussian charges, one explicit radius per atom.
    Gaussian(GaussianNuclei),
}

/// Validated explicit RMS charge radii in molecule atom order.
/// These radii are not fitted, inferred from masses, or isotope-certified.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianNuclei {
    radii: Vec<Length>,
    exponents: Vec<f64>,
}

impl GaussianNuclei {
    /// Construct a normalized Gaussian nuclear model from explicit RMS radii.
    ///
    /// # Errors
    /// Requires 1..=128 finite radii in the bounded range 1e-8..=1e3 Bohr.
    /// The broad numerical range includes nonphysical validation models; it
    /// does not certify the suitability of any radius for a real isotope.
    pub fn from_rms_radii(radii: &[Length]) -> Result<Self> {
        if !(1..=MAX_AOS).contains(&radii.len())
            || radii.iter().any(|r| !(1e-8..=1e3).contains(&r.as_bohr()))
        {
            return Err(invalid(
                "Gaussian nuclei require 1..=128 finite RMS radii in 1e-8..=1e3 Bohr",
            ));
        }
        Ok(Self {
            radii: radii.to_vec(),
            exponents: radii.iter().map(|r| 1.5 / r.as_bohr().powi(2)).collect(),
        })
    }

    /// Supplied RMS radii, in atom order; no hidden empirical defaults.
    #[must_use]
    pub fn rms_radii(&self) -> &[Length] {
        &self.radii
    }

    /// Gaussian charge exponents in inverse squared Bohr, in atom order.
    #[must_use]
    pub fn exponents(&self) -> &[f64] {
        &self.exponents
    }

    pub(super) fn validate(&self, mol: &Molecule) -> Result<()> {
        if self.radii.len() != mol.atoms.len()
            || mol.atoms.iter().any(|a| {
                !(1..=118).contains(&a.z)
                    || [a.position.x, a.position.y, a.position.z]
                        .iter()
                        .any(|x| !x.is_finite() || x.abs() > 1e6)
            })
        {
            return Err(invalid(
                "Gaussian nuclear radii must match atom order/count, physical Z and coordinates within ±1e6 Bohr",
            ));
        }
        mol.validate()
    }

    /// Pair interaction of the finite charge distributions; excludes nuclear
    /// self energies. This is separate from the electronic Hamiltonian.
    ///
    /// # Errors
    /// Refuses mismatched atom/radius counts, malformed molecules or cancellation.
    pub fn repulsion(&self, ctx: &Ctx, mol: &Molecule) -> Result<Energy> {
        ctx.check_cancelled()?;
        self.validate(mol)?;
        let positions: Vec<_> = mol
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect();
        Ok(Energy::hartree(self.repulsion_at(ctx, mol, &positions)?))
    }

    /// The pair energy at scalar-generic positions: `F₀` of the Boys ladder
    /// and exact arithmetic around it, so its derivatives are certified exactly
    /// as far as the ladder's are.
    ///
    /// # Errors
    /// Refuses a scalar nested deeper than
    /// [`BOYS_CERTIFICATE`](crate::boys::BOYS_CERTIFICATE), and cancellation.
    pub(super) fn repulsion_at<R: Real>(
        &self,
        ctx: &Ctx,
        mol: &Molecule,
        positions: &[[R; 3]],
    ) -> Result<R> {
        crate::boys::BOYS_CERTIFICATE.admit::<R>()?;
        let mut energy = R::ZERO;
        let mut boys = Vec::new();
        for i in 0..mol.atoms.len() {
            ctx.check_cancelled()?;
            for j in 0..i {
                let a = self.exponents[i];
                let b = self.exponents[j];
                let rho = a * (b / (a + b));
                let mut r2 = R::ZERO;
                for (&a, &b) in positions[i].iter().zip(&positions[j]) {
                    r2 += (a - b).powi(2);
                }
                crate::boys::boys_ladder_real_into(&mut boys, 0, R::from_f64(rho) * r2);
                energy += R::from_f64(
                    2.0 * f64::from(mol.atoms[i].z)
                        * f64::from(mol.atoms[j].z)
                        * (rho / std::f64::consts::PI).sqrt(),
                ) * boys[0];
            }
        }
        ctx.check_cancelled()?;
        Ok(energy)
    }
}
