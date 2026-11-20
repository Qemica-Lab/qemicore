//! Nuclear spins and `g`-factors of the stable magnetic isotopes, hydrogen
//! to krypton.
//!
//! # Source
//!
//! Every row is the EasySpin nuclear isotope database as distributed with
//! PySCF 2.13 (`pyscf/data/nuclear_g_factor.dat`), whose magnetic moments it
//! states are taken from N. J. Stone, *Table of Nuclear Magnetic Dipole and
//! Electric Quadrupole Moments*, IAEA INDC(NDS)-0658 (2014), and whose
//! abundances are IUPAC's. The rows were extracted from that file
//! mechanically (stable isotopes, `I > 0`, `Z ≤ 36`), not typed. `g_N =
//! μ / (I μ_N)` is dimensionless and signed.
//!
//! # The default isotope
//!
//! For an element with more than one magnetic isotope the default is the most
//! abundant one, which is also the isotope PySCF's `get_nuc_g_factor` uses
//! for every element listed here (`¹H`, `¹³C`, `¹⁴N`, `¹⁷O`, `³³S`, …).
//! An element with no stable magnetic isotope (Ar) has no default and its
//! nuclei are refused by name.

use qemicore_common::{QError, Result};
use serde::{Deserialize, Serialize};

/// One isotope's nuclear spin and `g`-factor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Isotope {
    /// Atomic number.
    pub z: u32,
    /// Mass number.
    pub mass_number: u32,
    /// Twice the nuclear spin, `2I`.
    pub two_spin: u32,
    /// Nuclear `g`-factor `g_N`, signed.
    pub g_factor: f64,
    /// Natural abundance in percent.
    pub abundance_percent: f64,
    /// Whether this is the element's default (most abundant magnetic) isotope.
    pub default: bool,
}

/// The table, in `(Z, A)` order.
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
pub const ISOTOPES: &[Isotope] = &[
    Isotope { z: 1, mass_number: 1, two_spin: 1, g_factor: 5.58569468, abundance_percent: 99.9885, default: true }, // 1H
    Isotope { z: 1, mass_number: 2, two_spin: 2, g_factor: 0.8574382, abundance_percent: 0.0115, default: false }, // 2H
    Isotope { z: 2, mass_number: 3, two_spin: 1, g_factor: -4.25499544, abundance_percent: 0.000137, default: true }, // 3He
    Isotope { z: 3, mass_number: 6, two_spin: 2, g_factor: 0.8220473, abundance_percent: 7.59, default: false }, // 6Li
    Isotope { z: 3, mass_number: 7, two_spin: 3, g_factor: 2.170951, abundance_percent: 92.41, default: true }, // 7Li
    Isotope { z: 4, mass_number: 9, two_spin: 3, g_factor: -0.78495, abundance_percent: 100.0, default: true }, // 9Be
    Isotope { z: 5, mass_number: 10, two_spin: 6, g_factor: 0.600215, abundance_percent: 19.9, default: false }, // 10B
    Isotope { z: 5, mass_number: 11, two_spin: 3, g_factor: 1.7924326, abundance_percent: 80.1, default: true }, // 11B
    Isotope { z: 6, mass_number: 13, two_spin: 1, g_factor: 1.4048236, abundance_percent: 1.07, default: true }, // 13C
    Isotope { z: 7, mass_number: 14, two_spin: 2, g_factor: 0.40376100, abundance_percent: 99.632, default: true }, // 14N
    Isotope { z: 7, mass_number: 15, two_spin: 1, g_factor: -0.56637768, abundance_percent: 0.368, default: false }, // 15N
    Isotope { z: 8, mass_number: 17, two_spin: 5, g_factor: -0.757516, abundance_percent: 0.038, default: true }, // 17O
    Isotope { z: 9, mass_number: 19, two_spin: 1, g_factor: 5.257736, abundance_percent: 100.0, default: true }, // 19F
    Isotope { z: 10, mass_number: 21, two_spin: 3, g_factor: -0.441198, abundance_percent: 0.27, default: true }, // 21Ne
    Isotope { z: 11, mass_number: 23, two_spin: 3, g_factor: 1.478348, abundance_percent: 100.0, default: true }, // 23Na
    Isotope { z: 12, mass_number: 25, two_spin: 5, g_factor: -0.34218, abundance_percent: 10.00, default: true }, // 25Mg
    Isotope { z: 13, mass_number: 27, two_spin: 5, g_factor: 1.4566028, abundance_percent: 100.0, default: true }, // 27Al
    Isotope { z: 14, mass_number: 29, two_spin: 1, g_factor: -1.11058, abundance_percent: 4.6832, default: true }, // 29Si
    Isotope { z: 15, mass_number: 31, two_spin: 1, g_factor: 2.26320, abundance_percent: 100.0, default: true }, // 31P
    Isotope { z: 16, mass_number: 33, two_spin: 3, g_factor: 0.429214, abundance_percent: 0.76, default: true }, // 33S
    Isotope { z: 17, mass_number: 35, two_spin: 3, g_factor: 0.5479162, abundance_percent: 75.78, default: true }, // 35Cl
    Isotope { z: 17, mass_number: 37, two_spin: 3, g_factor: 0.4560824, abundance_percent: 24.22, default: false }, // 37Cl
    Isotope { z: 19, mass_number: 39, two_spin: 3, g_factor: 0.26098, abundance_percent: 93.2581, default: true }, // 39K
    Isotope { z: 19, mass_number: 40, two_spin: 8, g_factor: -0.324525, abundance_percent: 0.0117, default: false }, // 40K
    Isotope { z: 19, mass_number: 41, two_spin: 3, g_factor: 0.1432467, abundance_percent: 6.7302, default: false }, // 41K
    Isotope { z: 20, mass_number: 43, two_spin: 7, g_factor: -0.37637, abundance_percent: 0.135, default: true }, // 43Ca
    Isotope { z: 21, mass_number: 45, two_spin: 7, g_factor: 1.35899, abundance_percent: 100.0, default: true }, // 45Sc
    Isotope { z: 22, mass_number: 47, two_spin: 5, g_factor: -0.31539, abundance_percent: 7.44, default: true }, // 47Ti
    Isotope { z: 22, mass_number: 49, two_spin: 7, g_factor: -0.315477, abundance_percent: 5.41, default: false }, // 49Ti
    Isotope { z: 23, mass_number: 50, two_spin: 12, g_factor: 0.5576148, abundance_percent: 0.25, default: false }, // 50V
    Isotope { z: 23, mass_number: 51, two_spin: 7, g_factor: 1.47106, abundance_percent: 99.75, default: true }, // 51V
    Isotope { z: 24, mass_number: 53, two_spin: 3, g_factor: -0.31636, abundance_percent: 9.501, default: true }, // 53Cr
    Isotope { z: 25, mass_number: 55, two_spin: 5, g_factor: 1.3813, abundance_percent: 100.0, default: true }, // 55Mn
    Isotope { z: 26, mass_number: 57, two_spin: 1, g_factor: 0.1809, abundance_percent: 2.119, default: true }, // 57Fe
    Isotope { z: 27, mass_number: 59, two_spin: 7, g_factor: 1.322, abundance_percent: 100.0, default: true }, // 59Co
    Isotope { z: 28, mass_number: 61, two_spin: 3, g_factor: -0.50001, abundance_percent: 1.1399, default: true }, // 61Ni
    Isotope { z: 29, mass_number: 63, two_spin: 3, g_factor: 1.4824, abundance_percent: 69.17, default: true }, // 63Cu
    Isotope { z: 29, mass_number: 65, two_spin: 3, g_factor: 1.5878, abundance_percent: 30.83, default: false }, // 65Cu
    Isotope { z: 30, mass_number: 67, two_spin: 5, g_factor: 0.350192, abundance_percent: 4.10, default: true }, // 67Zn
    Isotope { z: 31, mass_number: 69, two_spin: 3, g_factor: 1.34439, abundance_percent: 60.108, default: true }, // 69Ga
    Isotope { z: 31, mass_number: 71, two_spin: 3, g_factor: 1.70818, abundance_percent: 39.892, default: false }, // 71Ga
    Isotope { z: 32, mass_number: 73, two_spin: 9, g_factor: -0.1954373, abundance_percent: 7.73, default: true }, // 73Ge
    Isotope { z: 33, mass_number: 75, two_spin: 3, g_factor: 0.95965, abundance_percent: 100.0, default: true }, // 75As
    Isotope { z: 34, mass_number: 77, two_spin: 1, g_factor: 1.07008, abundance_percent: 7.63, default: true }, // 77Se
    Isotope { z: 35, mass_number: 79, two_spin: 3, g_factor: 1.404267, abundance_percent: 50.69, default: true }, // 79Br
    Isotope { z: 35, mass_number: 81, two_spin: 3, g_factor: 1.513708, abundance_percent: 49.31, default: false }, // 81Br
    Isotope { z: 36, mass_number: 83, two_spin: 9, g_factor: -0.215704, abundance_percent: 11.49, default: true }, // 83Kr
];

/// The isotope `mass_number` of element `z`, or the element's default.
///
/// # Errors
/// [`QError::InvalidInput`] naming the element and mass number when the table
/// has no such stable magnetic isotope.
pub fn lookup(z: u32, mass_number: Option<u32>) -> Result<Isotope> {
    ISOTOPES
        .iter()
        .find(|i| i.z == z && mass_number.map_or(i.default, |a| i.mass_number == a))
        .copied()
        .ok_or_else(|| QError::InvalidInput {
            field: "nucleus.isotope".into(),
            message: match mass_number {
                Some(a) => format!(
                    "no stable magnetic isotope with mass number {a} for Z = {z} in the                      nuclear g-factor table (Z ≤ 36)"
                ),
                None => format!(
                    "Z = {z} has no stable magnetic isotope in the nuclear g-factor table (Z ≤ 36)"
                ),
            },
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_default_per_element_and_the_familiar_ones() {
        for z in 1..=36 {
            let n = ISOTOPES.iter().filter(|i| i.z == z && i.default).count();
            let any = ISOTOPES.iter().any(|i| i.z == z);
            assert_eq!(n, usize::from(any), "Z = {z}");
        }
        assert_eq!(lookup(1, None).unwrap().mass_number, 1);
        assert_eq!(lookup(1, Some(2)).unwrap().two_spin, 2);
        assert_eq!(lookup(6, None).unwrap().mass_number, 13);
        assert_eq!(lookup(7, None).unwrap().mass_number, 14);
        assert!(lookup(7, Some(15)).unwrap().g_factor < 0.0);
        assert_eq!(lookup(8, None).unwrap().mass_number, 17);
        assert!(lookup(18, None).is_err());
        assert!(lookup(6, Some(12)).is_err());
        assert!(lookup(54, None).is_err());
    }
}
