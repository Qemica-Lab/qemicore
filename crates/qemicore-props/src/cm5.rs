//! Charge Model 5: the Hirshfeld charges, corrected pairwise.
//!
//! Hirshfeld charges are famously too small — water's oxygen comes out near
//! `−0.3` where every other measure of its polarity says more — because the
//! stockholder partition hands each atom the density its own neutral atom
//! would have claimed, and a bond moves less density than that. Marenich,
//! Jerome, Cramer and Truhlar (2012) fit a correction on top of them:
//!
//! ```text
//! q_A^CM5 = q_A^HPA + Σ_{B≠A} T_AB · B_AB,
//! B_AB    = exp[−α (r_AB − R_A − R_B)],
//! T_AB    = D_A − D_B,   except for the six pairs H–C, H–N, H–O, C–N, C–O,
//!                        N–O, which carry their own D_AB, with D_BA = −D_AB.
//! ```
//!
//! `B_AB` is a Pauling-style bond order that is one when two atoms sit at the
//! sum of their covalent radii and decays with `α = 2.4740 Å⁻¹` beyond it;
//! `T_AB` is the charge the correction moves along that bond. Two atoms of one
//! element move nothing between them, and the sum over every pair is zero by
//! antisymmetry, so the total charge is exactly what the Hirshfeld charges
//! summed to.
//!
//! # Where every number came from, since the paper is paywalled
//!
//! The parameters are Table 1 and Eq. (2) of Marenich *et al.*, J. Chem.
//! Theory Comput. 8, 527 (2012), doi:10.1021/ct200866d. That paper was not
//! open when this module was written. Its table was read instead from two
//! independent open-source implementations that transcribed it — `xtb`
//! (`src/solv/cm5.f90`) and `tblite` (`src/tblite/solvation/cm5.f90`), both
//! LGPL-3.0 — which agree on every atomic `D_Z` through argon, every pairwise
//! `D_ZZ′`, the value of `α`, and the covalent radii, and which apply exactly
//! the formula above. Two transcriptions that agree are not the paper, but
//! they are far better than one recollection: the oxygen parameter recalled
//! before these were opened was `−0.1035`, and the table says `−0.0802`.
//!
//! The covalent radii are the ones the paper uses, and they are **not** this
//! workspace's Cordero table: M. Mantina, R. Valero, C. J. Cramer and D. G.
//! Truhlar, "Atomic Radii of the Elements", *CRC Handbook of Chemistry and
//! Physics*, 91st ed. (2010), pp. 9-49 to 9-50, as `xtb` cites and vendors
//! them. Carbon is `0.75` here against Cordero's `0.76`, oxygen `0.64` against
//! `0.66`; small, but `B_AB` is an exponential in them and a model is its
//! parameters, so the table it was fitted with is the one used.
//!
//! Transcribed 2026-09-06.
//!
//! Subsequent primary-source review (2026-09-27) matched all 43 supported
//! decimal entries against CM5PAC 2015, distributed under Apache-2.0. The
//! repository's `data/cm5` bundle retains the extracted parameters, pinned
//! source hashes, full license, Mantina/CRC attribution and adaptation notice.
//! The historical verification above is retained, not retroactively relicensed.
//! No parameter or arithmetic is changed, and no CM5PAC code or runtime is used.
//! See <https://comp.chem.umn.edu/cm5pac/>; this scoped material review is not
//! a universal patent-clearance claim.

use qemicore_common::units::Length;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;

/// `α`, in inverse Ångström: the decay of the bond-order factor past contact.
pub const ALPHA_PER_ANGSTROM: f64 = 2.4740;

/// `D_Z` for H through Ar, indexed by atomic number; index 0 is a placeholder.
///
/// Dimensionless charges. Lithium, magnesium — and, beyond this table,
/// potassium and calcium — are zero in the source.
const D_ATOM: [f64; 19] = [
    0.0, // Z = 0, placeholder
    0.0056, -0.1543, // H, He
    0.0000, 0.0333, -0.1030, -0.0446, -0.1072, -0.0802, -0.0629, -0.1088, // Li–Ne
    0.0184, 0.0000, -0.0726, -0.0790, -0.0756, -0.0565, -0.0444, -0.0767, // Na–Ar
];

/// `D_ZZ′` for the six pairs the model fits separately, `(Z, Z′, D)` with
/// `Z < Z′`; the reverse pair carries the negative.
const D_PAIR: [(u32, u32, f64); 6] = [
    (1, 6, 0.0502),  // H–C
    (1, 7, 0.1747),  // H–N
    (1, 8, 0.1671),  // H–O
    (6, 7, 0.0556),  // C–N
    (6, 8, 0.0234),  // C–O
    (7, 8, -0.0346), // N–O
];

/// Covalent radii in Ångström, H through Ar, indexed by atomic number.
///
/// Mantina, Valero, Cramer and Truhlar, CRC Handbook 91st ed.; see the module
/// docs for why this is not the Cordero table.
const COVALENT_ANGSTROM: [f64; 19] = [
    0.0, // Z = 0, placeholder
    0.32, 0.37, // H, He
    1.30, 0.99, 0.84, 0.75, 0.71, 0.64, 0.60, 0.62, // Li–Ne
    1.60, 1.40, 1.24, 1.14, 1.09, 1.04, 1.00, 1.01, // Na–Ar
];

/// `T_AB`, the charge the correction moves from `B` to `A` per unit bond
/// order: the pair's own parameter where the model has one, the difference
/// of the atomic ones otherwise. Antisymmetric, and zero for one element.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an element outside the vendored
/// table.
pub fn pair_parameter(z_a: u32, z_b: u32) -> Result<f64> {
    let d = |z: u32| {
        D_ATOM
            .get(z as usize)
            .filter(|_| z > 0)
            .copied()
            .ok_or_else(|| outside_table(z))
    };
    let (d_a, d_b) = (d(z_a)?, d(z_b)?);
    for &(low, high, value) in &D_PAIR {
        if (z_a, z_b) == (low, high) {
            return Ok(value);
        }
        if (z_b, z_a) == (low, high) {
            return Ok(-value);
        }
    }
    Ok(d_a - d_b)
}

/// The covalent radius the model uses for `z`, in Bohr.
///
/// # Errors
/// Returns [`QError::Unsupported`] outside the vendored table.
pub fn covalent_radius(z: u32) -> Result<f64> {
    COVALENT_ANGSTROM
        .get(z as usize)
        .filter(|_| z > 0)
        .map(|r| Length::angstrom(*r).as_bohr())
        .ok_or_else(|| outside_table(z))
}

/// The pairwise correction for every atom, `Σ_{B≠A} T_AB B_AB`, in
/// elementary charges. Sums to zero over the molecule.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an element outside the vendored
/// table.
pub fn correction(mol: &Molecule) -> Result<Vec<f64>> {
    let alpha = ALPHA_PER_ANGSTROM / Length::angstrom(1.0).as_bohr();
    let radii = mol
        .atoms
        .iter()
        .map(|atom| covalent_radius(atom.z))
        .collect::<Result<Vec<f64>>>()?;
    let n = mol.atoms.len();
    let mut out = vec![0.0; n];
    for a in 0..n {
        for b in (a + 1)..n {
            let (atom_a, atom_b) = (&mol.atoms[a], &mol.atoms[b]);
            if atom_a.z == atom_b.z {
                continue;
            }
            let t_ab = pair_parameter(atom_a.z, atom_b.z)?;
            let r = atom_a.position.distance(&atom_b.position);
            let bond_order = (-alpha * (r - radii[a] - radii[b])).exp();
            // Applied to both ends from one pair, so the antisymmetry is
            // arithmetic rather than a property two loops have to share.
            out[a] += t_ab * bond_order;
            out[b] -= t_ab * bond_order;
        }
    }
    Ok(out)
}

/// CM5 charges from Hirshfeld ones.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the charge count disagrees with the
/// molecule, and [`QError::Unsupported`] for an element outside the table.
pub fn cm5(mol: &Molecule, hirshfeld: &[f64]) -> Result<Vec<f64>> {
    if hirshfeld.len() != mol.atoms.len() {
        return Err(QError::InvalidInput {
            field: "hirshfeld".into(),
            message: format!(
                "{} Hirshfeld charges for {} atoms",
                hirshfeld.len(),
                mol.atoms.len()
            ),
        });
    }
    let correction = correction(mol)?;
    Ok(hirshfeld
        .iter()
        .zip(correction)
        .map(|(q, dq)| q + dq)
        .collect())
}

fn outside_table(z: u32) -> QError {
    QError::Unsupported {
        what: format!("a CM5 parameter for Z = {z}"),
        hint: Some(
            "the vendored table runs from hydrogen to argon, the element range \
             of this build; the model itself is parameterized for the whole \
             periodic table"
                .into(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Point};

    fn diatomic(a: &str, b: &str, r_bohr: f64, mult: u32) -> Molecule {
        Molecule::new(
            vec![
                Atom::new(a, Point::bohr(0.0, 0.0, 0.0)).expect("atom"),
                Atom::new(b, Point::bohr(0.0, 0.0, r_bohr)).expect("atom"),
            ],
            0,
            mult,
        )
        .expect("molecule")
    }

    /// The six fitted pairs are their own parameter, antisymmetric; every
    /// other pair is the difference of the atomic ones.
    #[test]
    fn pair_parameters_are_the_tables_and_antisymmetric() {
        assert!((pair_parameter(1, 8).expect("H-O") - 0.1671).abs() < 1e-15);
        assert!((pair_parameter(8, 1).expect("O-H") + 0.1671).abs() < 1e-15);
        assert!((pair_parameter(7, 8).expect("N-O") + 0.0346).abs() < 1e-15);
        // H–F is not a fitted pair: D_H − D_F = 0.0056 − (−0.0629).
        assert!((pair_parameter(1, 9).expect("H-F") - 0.0685).abs() < 1e-15);
        assert!((pair_parameter(9, 1).expect("F-H") + 0.0685).abs() < 1e-15);
        for z in 1..=18u32 {
            assert!(pair_parameter(z, z).expect("same element").abs() < 1e-15);
        }
        assert_eq!(
            pair_parameter(19, 1).expect_err("beyond argon").code(),
            "UNSUPPORTED"
        );
    }

    /// At contact, `B_AB = 1` and the correction is `T_AB` exactly; twice the
    /// contact distance, it has decayed by `exp(−α(R_A + R_B))`.
    #[test]
    fn the_bond_order_is_one_at_contact_and_decays_past_it() {
        let contact = covalent_radius(1).expect("H") + covalent_radius(9).expect("F");
        let hf = diatomic("H", "F", contact, 1);
        let correction = correction(&hf).expect("correction");
        assert!((correction[0] - 0.0685).abs() < 1e-12, "{correction:?}");
        assert!((correction[1] + 0.0685).abs() < 1e-12, "{correction:?}");

        let far = diatomic("H", "F", 2.0 * contact, 1);
        let decayed = super::correction(&far).expect("correction");
        let alpha = ALPHA_PER_ANGSTROM / Length::angstrom(1.0).as_bohr();
        let expected = 0.0685 * (-alpha * contact).exp();
        assert!((decayed[0] - expected).abs() < 1e-12, "{decayed:?}");
    }

    /// Two atoms of one element exchange nothing, so a homonuclear molecule
    /// is uncorrected.
    #[test]
    fn a_homonuclear_pair_is_uncorrected() {
        let n2 = diatomic("N", "N", 2.07, 1);
        assert_eq!(correction(&n2).expect("correction"), vec![0.0, 0.0]);
    }

    /// The corrections sum to zero, so CM5 conserves the total charge of the
    /// Hirshfeld charges it corrects.
    #[test]
    fn the_correction_conserves_charge() {
        let mol = Molecule::new(
            vec![
                Atom::new("C", Point::angstrom(0.0, 0.0, 0.0)).expect("C"),
                Atom::new("O", Point::angstrom(1.2, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::angstrom(-0.6, 0.9, 0.0)).expect("H"),
                Atom::new("H", Point::angstrom(-0.6, -0.9, 0.0)).expect("H"),
            ],
            0,
            1,
        )
        .expect("formaldehyde");
        let correction = correction(&mol).expect("correction");
        let total: f64 = correction.iter().sum();
        assert!(total.abs() < 1e-14, "{correction:?}");
        // Oxygen draws charge from carbon (D_CO > 0 moves charge to C from O:
        // T_CO = +0.0234 adds to C, subtracts from O) — the sign the table
        // carries, checked here so a transposed pair would show.
        assert!(correction[1] < 0.0, "{correction:?}");
        let hirshfeld = [0.1, -0.2, 0.05, 0.05];
        let cm5 = cm5(&mol, &hirshfeld).expect("cm5");
        let sum: f64 = cm5.iter().sum();
        assert!((sum - 0.0).abs() < 1e-14, "{cm5:?}");
        assert!((cm5[0] - (0.1 + correction[0])).abs() < 1e-15);
    }

    #[test]
    fn a_mismatched_charge_vector_is_refused() {
        let hf = diatomic("H", "F", 1.7, 1);
        assert_eq!(
            cm5(&hf, &[0.0]).expect_err("refused").code(),
            "INVALID_INPUT"
        );
    }
}
