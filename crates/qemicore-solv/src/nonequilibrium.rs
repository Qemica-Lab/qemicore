//! The continuum's response to an electronic excitation: the optical (fast)
//! and the static (full) reaction field of a density *change*.
//!
//! # Why a second dielectric constant
//!
//! A vertical excitation is faster than any nuclear motion of the solvent.
//! Only the solvent's electrons follow it, so the part of the polarisation
//! that can respond is the one the optical dielectric constant `ε∞ = n²`
//! describes; the orientational remainder stays where the ground state put
//! it. With the Pekar partition the surface charges split as
//!
//! ```text
//! q_fast(V)  = −f(ε∞) S⁻¹ V                   follows the new density
//! q_slow     = q(ε_s; V₀) − q(ε∞; V₀)         frozen at the ground state
//! ```
//!
//! and the nonequilibrium free energy of a state with surface potential
//! `V₁ = V₀ + ΔV` exceeds the equilibrium ground state's by
//!
//! ```text
//! G_neq − G₀ = ΔE_solute + ΔV·q(ε_s; V₀) + ½ ΔV·q_fast(ΔV)
//! ```
//!
//! The first two terms are what a calculation in the frozen ground-state
//! reaction field sees; the last is the fast-polarisation correction of the
//! perturbative state-specific (ptSS) and corrected-linear-response (cLR)
//! schemes (Herbert 2022, eqs 5.21–5.22; Caricato et al. 2006). It is a
//! quadratic form in the potential *change* and therefore needs only the
//! density change, not the nuclei.
//!
//! # What this module provides
//!
//! [`Continuum`] holds one cavity, its potential integrals and two factorised
//! reaction fields, at `ε∞` and at `ε_s`. [`Continuum::optical`] and
//! [`Continuum::statics`] hand out a [`Response`] for either, which is a
//! [`FockResponse`]: the AO potential `−Σ_k δq_k A_k` of the charges a density
//! change `δP` induces, with no nuclear term and no reference dependence.
//! That is exactly the shape a linear-response excitation kernel takes, so
//! the excited-state code consumes it through the SCF layer's trait and never
//! names this crate. [`Continuum::quadratic`] evaluates `½ ΔV·q(ΔV)` on the
//! surface directly, an independent route to the same number that the
//! excited-state code computes as `½ Tr[ΔP F(ΔP)]`.
//!
//! As an ordinary [`FockContribution`] a [`Response`] is the equilibrium
//! reaction field at its dielectric constant, nuclei included, computed by
//! the same arithmetic as [`crate::cpcm::Cpcm`]; the static one evaluated on
//! a ground-state density is the C-PCM Fock term bit for bit.
//!
//! # Limits
//!
//! - Conductor-like screening only (C-PCM, COSMO). The IEF-PCM response SMD
//!   uses is not offered here: SMD's non-electrostatic term has no
//!   nonequilibrium partition, and the IEF kernel is not symmetric.
//! - The cavity and potential table are built here, a second time if the
//!   caller also holds a [`crate::cpcm::Cpcm`] for the SCF; both are the
//!   same bits because the cavity construction is deterministic. Two dense
//!   factorisations of the `K × K` surface matrix are held.
//! - No named-solvent table: [`optical_dielectric`] knows water only.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::IntegralEngine;
use qemicore_mol::Molecule;
use qemicore_scf::fock::{Contribution, Density, Evaluated, FockContribution, FockResponse};
use qemicore_tensor::dense::Matrix;

use crate::cavity::{self, Cavity, CavitySettings};
use crate::cpcm::{self, ReactionField, Screening};
use crate::potential::{Held, PointPotentials, bytes_of};

/// The optical dielectric constant of water, `n_D²` with `n_D = 1.3328`
/// (rounded to the three decimals the literature quotes). Used only when the
/// solvent is named as water; every other solvent must state its own.
pub const WATER_OPTICAL_DIELECTRIC: f64 = 1.776;

/// The optical dielectric constant of a named solvent.
///
/// Only `water` (case and surrounding blanks ignored) is known, at
/// [`WATER_OPTICAL_DIELECTRIC`]. The crate vendors no solvent table for the
/// same reason [`crate::cpcm`] has no named static constants: a value that
/// differs between programs in the third figure should be visible in the
/// input.
///
/// # Errors
/// Returns [`QError::Unsupported`] for any other name, asking for `n²`.
pub fn optical_dielectric(solvent: &str) -> Result<f64> {
    let key = solvent.trim().to_ascii_lowercase();
    if key == "water" {
        return Ok(WATER_OPTICAL_DIELECTRIC);
    }
    Err(QError::Unsupported {
        what: format!("an optical dielectric constant for the solvent {key:?}"),
        hint: Some(
            "only water is named (n^2 = 1.776); give the optical dielectric constant, the \
             square of the solvent's refractive index, as a number"
                .into(),
        ),
    })
}

/// Everything a nonequilibrium continuum needs to be told. No `Default`:
/// both dielectric constants are physical inputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Static dielectric constant `ε_s`: the ground state's equilibrium.
    pub static_epsilon: f64,
    /// Optical dielectric constant `ε∞ = n²`: the fast part, `1 ≤ ε∞ ≤ ε_s`.
    pub optical_epsilon: f64,
    /// Which scaling function both fields use.
    pub screening: Screening,
    /// How the cavity is built; the ground-state SCF must use the same.
    pub cavity: CavitySettings,
}

impl Settings {
    /// The C-PCM/COSMO settings the ground-state SCF runs with: the static
    /// dielectric on the same cavity.
    #[must_use]
    pub fn ground_state(&self) -> cpcm::Settings {
        cpcm::Settings {
            epsilon: self.static_epsilon,
            screening: self.screening,
            cavity: self.cavity,
        }
    }

    /// Refuse a non-finite constant, one below 1, and an optical constant
    /// above the static one.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] naming the offending field.
    pub fn validate(&self) -> Result<()> {
        self.screening.factor(self.static_epsilon)?;
        if !(self.optical_epsilon.is_finite() && self.optical_epsilon >= 1.0) {
            return Err(QError::InvalidInput {
                field: "solvent.optical_epsilon".into(),
                message: format!(
                    "the optical dielectric constant must be finite and at least 1 (1 is \
                     vacuum), got {}",
                    self.optical_epsilon
                ),
            });
        }
        if self.optical_epsilon > self.static_epsilon {
            return Err(QError::InvalidInput {
                field: "solvent.optical_epsilon".into(),
                message: format!(
                    "the optical dielectric constant {} exceeds the static one {}: the fast \
                     polarisation is part of the total and cannot exceed it",
                    self.optical_epsilon, self.static_epsilon
                ),
            });
        }
        Ok(())
    }
}

/// Which part of the solvent polarisation responds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Polarisation {
    /// The electronic part only, at `ε∞`: a vertical (nonequilibrium) process.
    Optical,
    /// The whole polarisation, at `ε_s`: the solvent in equilibrium.
    Static,
}

/// One cavity with its potential integrals and the optical and static
/// reaction fields on it. Built by [`run`].
#[derive(Debug)]
pub struct Continuum {
    optical: ReactionField,
    statics: ReactionField,
    potentials: PointPotentials,
    nuclear: Vec<f64>,
    functions: usize,
    settings: Settings,
}

/// Build the nonequilibrium continuum of `mol` in `basis`.
///
/// # Errors
/// Refuses inadmissible dielectric constants ([`Settings::validate`]) before
/// any work; otherwise as [`crate::cpcm::run`] — the cavity's refusals, the
/// memory budget for two surface factorisations and the potential table, the
/// integral engine and cancellation.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: Settings,
) -> Result<Continuum> {
    settings.validate()?;
    let ctx = ctx.child("nonequilibrium");
    let cavity = cavity::run(&ctx, mol, settings.cavity)?;
    let n = cavity.len();
    let surface = bytes_of(n, n)?;
    let table = PointPotentials::table_bytes(basis.n_functions(), n)?;
    ctx.memory()
        .check(surface.saturating_mul(2).saturating_add(table))?;
    let statics = ReactionField::new(
        &ctx,
        cavity.clone(),
        settings.static_epsilon,
        settings.screening,
    )?;
    let optical = ReactionField::new(&ctx, cavity, settings.optical_epsilon, settings.screening)?;
    let potentials = PointPotentials::build(&ctx, basis, engine, statics.cavity().positions())?;
    let nuclear = nuclear_potential(mol, statics.cavity());
    Ok(Continuum {
        optical,
        statics,
        potentials,
        nuclear,
        functions: basis.n_functions(),
        settings,
    })
}

/// The nuclei's potential at each surface element, as [`crate::cpcm`] forms it.
fn nuclear_potential(mol: &Molecule, cavity: &Cavity) -> Vec<f64> {
    cavity
        .positions()
        .iter()
        .map(|position| {
            mol.atoms
                .iter()
                .map(|atom| {
                    let distance = ((position[0] - atom.position.x).powi(2)
                        + (position[1] - atom.position.y).powi(2)
                        + (position[2] - atom.position.z).powi(2))
                    .sqrt();
                    f64::from(atom.z) / distance
                })
                .sum()
        })
        .collect()
}

impl Continuum {
    /// The settings it was built with.
    #[must_use]
    pub fn settings(&self) -> Settings {
        self.settings
    }

    /// The cavity both fields share.
    #[must_use]
    pub fn cavity(&self) -> &Cavity {
        self.statics.cavity()
    }

    /// The reaction field of one polarisation.
    #[must_use]
    pub fn field(&self, which: Polarisation) -> &ReactionField {
        match which {
            Polarisation::Optical => &self.optical,
            Polarisation::Static => &self.statics,
        }
    }

    /// The fast (optical, `ε∞`) response: the kernel of a vertical excitation.
    #[must_use]
    pub fn optical(&self) -> Response<'_> {
        Response {
            continuum: self,
            which: Polarisation::Optical,
        }
    }

    /// The full (static, `ε_s`) response: the kernel of a solvent in
    /// equilibrium with the excited state.
    #[must_use]
    pub fn statics(&self) -> Response<'_> {
        Response {
            continuum: self,
            which: Polarisation::Static,
        }
    }

    /// The surface potential `ΔV_k = −Tr(ΔP A_k)` of an electron-density
    /// change and the charges `q(ΔV)` it induces in `which`.
    fn induced(&self, which: Polarisation, change: &Matrix<f64>) -> Result<(Vec<f64>, Vec<f64>)> {
        let potential: Vec<f64> = self
            .potentials
            .contract_density(change)?
            .into_iter()
            .map(|electrons| -electrons)
            .collect();
        let charges = self.field(which).charges(&potential)?;
        Ok((potential, charges))
    }

    /// `½ ΔV·q(ΔV)` for a total (spin-summed) electron-density change `ΔP`,
    /// in Hartree: the polarisation energy of the change alone, never
    /// positive. With [`Polarisation::Optical`] this is the ptSS/cLR
    /// fast-polarisation correction to a vertical excitation energy.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] if `change` does not match the basis, and
    /// [`QError::Cancelled`] on cancellation.
    pub fn quadratic(&self, ctx: &Ctx, which: Polarisation, change: &Matrix<f64>) -> Result<f64> {
        ctx.check_cancelled()?;
        if self.field(which).scale() == 0.0 {
            return Ok(0.0);
        }
        let (potential, charges) = self.induced(which, change)?;
        Ok(0.5
            * charges
                .iter()
                .zip(&potential)
                .map(|(q, v)| q * v)
                .sum::<f64>())
    }
}

/// One polarisation of a [`Continuum`], as a Fock contribution with a
/// density kernel.
#[derive(Debug, Clone, Copy)]
pub struct Response<'a> {
    continuum: &'a Continuum,
    which: Polarisation,
}

impl Response<'_> {
    /// Which polarisation this is.
    #[must_use]
    pub fn polarisation(&self) -> Polarisation {
        self.which
    }

    /// Its dielectric constant.
    #[must_use]
    pub fn epsilon(&self) -> f64 {
        self.continuum.field(self.which).epsilon()
    }

    fn field(&self) -> &ReactionField {
        self.continuum.field(self.which)
    }
}

impl FockContribution for Response<'_> {
    fn name(&self) -> &'static str {
        match (self.continuum.settings.screening, self.which) {
            (Screening::Cpcm, Polarisation::Optical) => "cpcm-optical",
            (Screening::Cpcm, Polarisation::Static) => "cpcm-static",
            (Screening::Cosmo, Polarisation::Optical) => "cosmo-optical",
            (Screening::Cosmo, Polarisation::Static) => "cosmo-static",
        }
    }

    /// The equilibrium reaction field at this dielectric constant, nuclei
    /// and electrons together: [`crate::cpcm::Cpcm`]'s arithmetic, step for
    /// step, so the static response on a ground-state density is its Fock
    /// term to the bit.
    fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        ctx.check_cancelled()?;
        let field = self.field();
        if field.scale() == 0.0 {
            return Ok(Evaluated {
                energy: 0.0,
                fock: None,
            });
        }
        let electrons = match density {
            Density::Restricted(total) => self.continuum.potentials.contract_density(total)?,
            Density::Unrestricted { .. } => self
                .continuum
                .potentials
                .contract_density(&density.total()?)?,
        };
        let potential: Vec<f64> = self
            .continuum
            .nuclear
            .iter()
            .zip(&electrons)
            .map(|(nuclei, electrons)| nuclei - electrons)
            .collect();
        let charges = field.charges(&potential)?;
        let energy = 0.5
            * charges
                .iter()
                .zip(&potential)
                .map(|(q, v)| q * v)
                .sum::<f64>();
        let weights: Vec<f64> = charges.iter().map(|q| -q).collect();
        let fock = self.continuum.potentials.contract_weights(&weights);
        Ok(Evaluated {
            energy,
            fock: Some(Contribution::Restricted(fock)),
        })
    }

    fn density_kernel(&self) -> Option<&dyn FockResponse> {
        Some(self)
    }
}

impl FockResponse for Response<'_> {
    /// The packed density, the surface potential and charges, the weights
    /// and the returned AO matrix.
    fn response_workspace_bytes(&self) -> Result<u64> {
        let n = self.continuum.functions;
        let k = self.continuum.cavity().len();
        let pairs = n.saturating_mul(n + 1) / 2;
        bytes_of(
            1,
            pairs
                .saturating_add(k.saturating_mul(3))
                .saturating_add(n * n),
        )
    }

    /// `δF = −Σ_k δq_k A_k` with `δq = −f S⁻¹ δV` and `δV_k = −Tr[(δP_α + δP_β) A_k]`,
    /// the same matrix for both spins. The reference densities are not
    /// read: the reaction field is linear in the density. At `ε = 1` the
    /// response is an exact zero matrix.
    fn response(
        &self,
        ctx: &Ctx,
        _reference: [&Matrix<f64>; 2],
        direction: [&Matrix<f64>; 2],
    ) -> Result<Contribution> {
        ctx.check_cancelled()?;
        let _held = Held::new(ctx, self.response_workspace_bytes()?)?;
        let n = self.continuum.functions;
        if direction
            .iter()
            .any(|d| d.rows() != n || d.cols() != n || !d.all_finite())
        {
            return Err(QError::InvalidInput {
                field: "solvent.response.direction".into(),
                message: format!("density directions must be finite {n}x{n} matrices"),
            });
        }
        if self.field().scale() == 0.0 {
            return Ok(Contribution::Restricted(Matrix::zeros(n, n)));
        }
        let total = direction[0].axpy(1.0, direction[1])?;
        let (_, charges) = self.continuum.induced(self.which, &total)?;
        let weights: Vec<f64> = charges.iter().map(|q| -q).collect();
        Ok(Contribution::Restricted(
            self.continuum.potentials.contract_weights(&weights),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_is_the_only_named_optical_constant() {
        assert_eq!(
            optical_dielectric(" Water ").unwrap().to_bits(),
            WATER_OPTICAL_DIELECTRIC.to_bits()
        );
        // n_D = 1.3328 squared, to the quoted three decimals.
        assert!((1.3328_f64.powi(2) - WATER_OPTICAL_DIELECTRIC).abs() < 5e-4);
        let refused = optical_dielectric("acetonitrile").unwrap_err();
        assert_eq!(refused.code(), "UNSUPPORTED");
        assert!(refused.to_string().contains("refractive index"));
    }

    #[test]
    fn inadmissible_constants_are_refused() {
        let good = Settings {
            static_epsilon: 78.39,
            optical_epsilon: WATER_OPTICAL_DIELECTRIC,
            screening: Screening::Cpcm,
            cavity: CavitySettings::default(),
        };
        good.validate().unwrap();
        for optical in [0.5, f64::NAN, f64::INFINITY, 80.0] {
            let bad = Settings {
                optical_epsilon: optical,
                ..good
            };
            assert_eq!(bad.validate().unwrap_err().code(), "INVALID_INPUT");
        }
        let vacuum = Settings {
            static_epsilon: 1.0,
            optical_epsilon: 1.0,
            ..good
        };
        vacuum.validate().unwrap();
        assert_eq!(good.ground_state().epsilon.to_bits(), 78.39_f64.to_bits());
    }
}
