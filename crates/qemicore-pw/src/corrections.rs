//! Finite-size correction for a charged supercell: the monopole term only.
//!
//! A cell of net charge `q` is computed with a uniform compensating background
//! ([`crate::scf::Settings::charge`]), so its energy contains the interaction
//! of the charge with its periodic images and that background. To first order
//! in the inverse cell size that interaction is the Madelung energy of a point
//! charge `q` on the same lattice, screened by the host's static dielectric
//! constant `ε` (Leslie and Gillan; the leading term of Makov and Payne). The
//! correction to **add** to the supercell energy is therefore
//!
//! `ΔE = −E_Madelung(q)/ε`, `E_Madelung(q) = −q² α_M/(2L) < 0`,
//!
//! with the Madelung energy evaluated for the actual cell by the Ewald sum of
//! one point charge in its background, not from a tabulated cubic constant.
//!
//! This is the monopole term and nothing else: `ε` is the caller's number, an
//! isotropic scalar; there is no quadrupole (`L⁻³`) term and no potential
//! alignment, and the correction assumes a charge localised well inside the
//! cell. The dipole correction of a slab is a different thing and lives in
//! [`crate::dipole`].

use qemicore_common::{
    Result,
    ctx::Ctx,
    units::{Charge, Energy, Length},
};
use qemicore_pbc::{
    Crystal, Lattice, Site,
    ewald::{self, ChargePolicy},
};

use crate::basis::invalid;

/// The monopole finite-size correction in Hartree, to be added to the energy
/// of a supercell of net charge `charge` (elementary charges) in a host of
/// static dielectric constant `dielectric`.
///
/// # Errors
/// Refuses a nonfinite charge, a dielectric constant below one or nonfinite,
/// and whatever the Ewald sum refuses.
pub fn makov_payne_monopole(
    ctx: &Ctx,
    lattice: Lattice,
    charge: f64,
    dielectric: f64,
) -> Result<f64> {
    if !charge.is_finite() || !dielectric.is_finite() || dielectric < 1.0 {
        return Err(invalid(
            "pw.correction",
            "need a finite charge and a finite dielectric constant of at least one",
        ));
    }
    if charge == 0.0 {
        return Ok(0.0);
    }
    // Hydrogen is a placeholder element: only the lattice and the charge enter.
    let probe = Crystal::new(
        ctx,
        lattice,
        [true; 3],
        vec![Site {
            z: 1,
            fractional: [0.0; 3],
        }],
    )?;
    let width = 0.6 * lattice.volume_bohr3().cbrt();
    let sum = ewald::compute(
        ctx,
        &probe,
        &[Charge::elementary(charge)],
        ewald::Settings {
            screening_length: Length::bohr(width),
            real_cutoff: Length::bohr(6.5 * width),
            reciprocal_cutoff: Energy::hartree(84.5 / (width * width)),
            charge_policy: ChargePolicy::UniformBackground,
            max_real_trials: 200_000_000,
            max_reciprocal_trials: 200_000_000,
        },
    )?;
    Ok(-sum.components().total.as_hartree() / dielectric)
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::needless_range_loop,
        reason = "tests compare exact values and index small fixed tables"
    )]
    use super::*;

    /// The Madelung constant of a point charge on a simple cubic lattice in a
    /// neutralising background is 2.837297479 (the Wigner-lattice value), so
    /// the correction is `q² × 2.837297479/(2 ε L)`.
    #[test]
    fn a_cubic_cell_reproduces_the_wigner_madelung_constant() {
        let ctx = Ctx::new();
        let length = 17.0;
        let lattice = Lattice::new(
            [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]]
                .map(|v| v.map(Length::bohr)),
        )
        .unwrap();
        for (charge, dielectric) in [(1.0, 1.0), (-2.0, 11.7)] {
            let correction = makov_payne_monopole(&ctx, lattice, charge, dielectric).unwrap();
            let expected = charge * charge * 2.837_297_479 / (2.0 * dielectric * length);
            assert!(
                (correction - expected).abs() < 1e-9,
                "{correction} vs {expected}"
            );
        }
        assert!(makov_payne_monopole(&ctx, lattice, 0.0, 5.0).unwrap().abs() < f64::MIN_POSITIVE);
        assert!(makov_payne_monopole(&ctx, lattice, 1.0, 0.5).is_err());
        assert!(makov_payne_monopole(&ctx, lattice, f64::NAN, 2.0).is_err());
    }
}
