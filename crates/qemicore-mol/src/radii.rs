//! Vendored covalent radii, for the geometry sanity checks.
//!
//! [`crate::validate`] deliberately takes its radii from the caller and ships
//! none, on the grounds that inventing them would produce a check that looks
//! like it works and flags the wrong structures. This module is the table that
//! satisfies that requirement: published values, transcribed from a cited
//! source, cross-checked against a second one.
//!
//! # Source
//!
//! B. Cordero, V. Gómez, A. E. Platero-Prats, M. Revés, J. Echeverría,
//! E. Cremades, F. Barragán and S. Alvarez, *Covalent radii revisited*,
//! **Dalton Trans.**, 2008, 2832–2838, [doi:10.1039/B801115J].
//!
//! H-Ar were transcribed 2026-08-13 from two independent implementations of
//! that paper — ASE's `ase/data/__init__.py` and `PySCF`'s
//! `pyscf/data/radii.py`, both of which cite it directly. The two agree to the
//! last digit on **seventeen of the eighteen** elements in that range.
//!
//! K-Kr were read 2026-10-20 from `PySCF` 2.13's `pyscf/data/radii.py`
//! (`COVALENT`, Apache-2.0) and RDKit's `Code/GraphMol/atomic_data.cpp`
//! (`rCov` column, BSD-3-Clause, master branch), and checked against ASE's
//! `ase/data/__init__.py` and the reproduction of the paper's table on the
//! English Wikipedia *Covalent radius* page, which prints both spin states.
//! Numbers only; no code was copied. The paper itself was not reachable
//! (publisher HTTP 403). Per element:
//!
//! | Z | El | Å | `PySCF` | RDKit | Note |
//! |---|----|---|---------|-------|------|
//! | 19-22 | K Ca Sc Ti | 2.03 1.76 1.70 1.60 | same | same | |
//! | 23 | V | 1.53 | 1.53 | **1.52** | ASE and Wikipedia 1.53; RDKit's is a slip |
//! | 24 | Cr | 1.39 | same | same | |
//! | 25 | Mn | 1.39 | **1.50** | 1.39 | low spin; high spin 1.61 |
//! | 26 | Fe | 1.32 | **1.42** | 1.32 | low spin; high spin 1.52 |
//! | 27 | Co | 1.26 | **1.38** | 1.26 | low spin; high spin 1.50 |
//! | 28-36 | Ni-Kr | 1.24 1.32 1.22 1.22 1.20 1.19 1.20 1.20 1.16 | same | same | |
//!
//! # Manganese, iron and cobalt: two spin states, one number
//!
//! Cordero *et al.* publish a low-spin and a high-spin radius for Mn, Fe and
//! Co. RDKit and ASE store the low-spin value (RDKit's header says so);
//! `PySCF` stores the mean of the two (1.50, 1.42, 1.38), which is neither
//! published radius. This table takes the **low-spin** value: it is a number
//! the paper prints, two of the three implementations agree on it, and it is
//! the smaller one, so neither check in [`crate::validate`] becomes noisier
//! for it — the close-contact threshold (0.7 of a radius sum) is lower, and
//! fewer neighbours count as bonded towards another atom's valence bound. The
//! cost is the mirror image of carbon's below: a high-spin metal-ligand bond
//! sits at a larger ratio of this table's radius sum than it would under the
//! high-spin radius, which is a convention a reader comparing ratios should
//! know about, not an error.
//!
//! # Rb-Rn, added 2026-10-25
//!
//! Read from three implementations of the paper, which agree on every one of
//! the fifty values: RDKit 2026.03.2 (`Chem.GetPeriodicTable().GetRcovalent`,
//! the `rCov` column of `atomic_data.cpp`, BSD-3-Clause; the package installed
//! beside `PySCF`, which returns the stored K-Kr block unchanged, V's 1.52
//! slip included), `PySCF` 2.13's `pyscf/data/radii.py` (`COVALENT`,
//! Apache-2.0) and ASE's `ase/data/__init__.py` (`covalent_radii`, master
//! branch, retrieved 2026-10-25). Numbers only; no code was copied. Cordero
//! *et al.* print one radius for each of these elements (the spin-state pairs
//! are Mn, Fe and Co only), so there is no choice to record:
//!
//! | Z | El | Å |
//! |---|----|---|
//! | 37-46 | Rb-Pd | 2.20 1.95 1.90 1.75 1.64 1.54 1.47 1.46 1.42 1.39 |
//! | 47-54 | Ag-Xe | 1.45 1.44 1.42 1.39 1.39 1.38 1.39 1.40 |
//! | 55-56 | Cs Ba | 2.44 2.15 |
//! | 57-71 | La-Lu | 2.07 2.04 2.03 2.01 1.99 1.98 1.98 1.96 1.94 1.92 1.92 1.89 1.90 1.87 1.87 |
//! | 72-80 | Hf-Hg | 1.75 1.70 1.62 1.51 1.44 1.41 1.36 1.36 1.32 |
//! | 81-86 | Tl-Rn | 1.45 1.46 1.48 1.40 1.50 1.50 |
//!
//! # Carbon, and why the two sources disagree about it
//!
//! ASE gives carbon `0.76 Å`; PySCF gives `0.73 Å`. Neither is a transcription
//! error. Cordero *et al.* publish three carbon radii, one per hybridization —
//! `sp³ 0.76`, `sp² 0.73`, `sp 0.69` — because carbon's covalent radius is not
//! one number, and each implementation collapsed that differently.
//!
//! This table takes **0.76**, the `sp³` value, for two reasons. It is the larger
//! of the two, and these radii are used to decide whether atoms are absurdly
//! *close* (see [`crate::validate::Policy::close_contact_fraction`], 0.7 of the
//! sum) — so the larger radius is the one that does not manufacture warnings
//! about ordinary sp² geometry. And it is what ASE, RDKit and the standard
//! tabulations report when asked for "the" covalent radius of carbon, so a user
//! comparing against another tool sees the same threshold.
//!
//! The consequence is worth stating plainly, because it is a real limit rather
//! than a rounding: an `sp` carbon in a genuinely short triple bond sits at
//! about `0.69 + 0.69 = 1.38 Å`, which is `0.91` of this table's carbon–carbon
//! sum. The close-contact threshold is `0.7`, so it does not fire — but the
//! margin is smaller for carbon than for any other element here, and a future
//! hybridization-aware table is the fix rather than a tuned threshold.
//!
//! [doi:10.1039/B801115J]: https://doi.org/10.1039/B801115J

use crate::validate::CovalentRadii;
use qemicore_common::units::Length;

/// Covalent radii in Ångström, indexed by atomic number; index 0 is a
/// placeholder so the array is indexed by `Z` directly.
///
/// Ångström because that is the unit the paper publishes;
/// [`CovalentRadii::from_angstrom`] converts. Storing the published unit means a
/// reviewer can check these against the paper without doing arithmetic, which is
/// the whole point of vendoring rather than deriving.
const CORDERO_ANGSTROM: [f64; 87] = [
    0.0, // Z = 0, placeholder
    0.31, 0.28, // H, He
    1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, // Li–Ne  (C is sp³; see module docs)
    1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06, // Na–Ar
    2.03, 1.76, // K, Ca
    // Sc–Zn  (Mn, Fe, Co low spin; see module docs)
    1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22, 1.22, 1.20, 1.19, 1.20, 1.20,
    1.16, // Ga–Kr
    2.20, 1.95, // Rb, Sr
    1.90, 1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, // Y–Cd
    1.42, 1.39, 1.39, 1.38, 1.39, 1.40, // In–Xe
    2.44, 2.15, // Cs, Ba
    2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90, 1.87,
    1.87, // La–Lu
    1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32, // Hf–Hg
    1.45, 1.46, 1.48, 1.40, 1.50, 1.50, // Tl–Rn
];

/// The Cordero table, for every element this build knows.
///
/// Stops at radon because [`crate::element`] does; an element outside the table
/// produces a [`crate::validate::Finding::RadiusUnavailable`] rather than a
/// silently skipped check, which is the behaviour
/// [`crate::validate::check`] is built around.
///
/// # Panics
/// Never, for the vendored table: every entry is positive, finite and unique by
/// inspection, and the two structural tests below re-check that on every build.
/// The `expect` is what makes an editing slip in `CORDERO_ANGSTROM` loud
/// rather than a `Result` that every caller would have to pretend to handle.
#[must_use]
pub fn cordero() -> CovalentRadii {
    let entries: Vec<(u32, f64)> = (1..CORDERO_ANGSTROM.len())
        .map(|z| (u32::try_from(z).unwrap_or(u32::MAX), CORDERO_ANGSTROM[z]))
        .collect();
    // Every value is positive, finite and unique by inspection, so the only
    // error this could return is unreachable; `expect` names that rather than
    // hiding it behind a `Result` no caller could act on.
    CovalentRadii::from_angstrom(&entries).expect("the vendored table is positive and finite")
}

/// Van der Waals radii in Angstrom, indexed by atomic number; index 0 is a
/// placeholder so the array is indexed by `Z` directly.
///
/// # Source
///
/// A. Bondi, *van der Waals Volumes and Radii*, **J. Phys. Chem.** 68 (1964)
/// 441-451, [doi:10.1021/j100785a001], for the fifteen H-Ar elements that paper
/// covers. Bondi gives no radius for beryllium, boron or aluminium; those
/// three are taken from M. Mantina, A. C. Chamberlin, R. Valero, C. J. Cramer
/// and D. G. Truhlar, *Consistent van der Waals Radii for the Whole Main
/// Group*, **J. Phys. Chem. A** 113 (2009) 5806-5812,
/// [doi:10.1021/jp8111556], which extends Bondi's set by the same method and
/// reproduces his values where both exist.
///
/// H-Ar transcribed 2026-09-05.
///
/// # K-Kr, added 2026-10-20
///
/// Three sources, by block, each cross-checked against a second table:
///
/// | Z | El | Å | Source | Cross-check |
/// |---|----|---|--------|-------------|
/// | 19 | K | 2.75 | Bondi | Mantina Table 12; `PySCF` `VDW` |
/// | 20 | Ca | 2.31 | Mantina | `PySCF` `VDW` |
/// | 21-30 | Sc-Zn | 2.58 2.46 2.42 2.45 2.45 2.44 2.40 2.40 2.38 2.39 | Alvarez | ASE `vdw_alvarez.py` |
/// | 31 | Ga | 1.87 | Bondi | Mantina Table 12; `PySCF` `VDW` |
/// | 32 | Ge | 2.11 | Mantina | `PySCF` `VDW` |
/// | 33-34 | As Se | 1.85 1.90 | Bondi | Mantina Table 12; `PySCF` `VDW` |
/// | 35 | Br | 1.83 | Bondi, as printed by Mantina | see below |
/// | 36 | Kr | 2.02 | Bondi | Mantina Table 12; `PySCF` `VDW` |
///
/// Bondi values are read from Mantina *et al.* Table 12 (the PMC full text,
/// where Bondi's values are marked as his) because Bondi's 1964 paper was not
/// reachable; `PySCF`'s `pyscf/data/radii.py` (Apache-2.0, taken from ASE) is
/// the second table. Sc-Zn are from S. Alvarez, *A cartography of the van der
/// Waals territories*, **Dalton Trans.** 42 (2013) 8617-8636,
/// [doi:10.1039/C3DT50599E], Table 1, read from the open-access article
/// (University of Barcelona repository copy) and checked against ASE's
/// `ase/data/vdw_alvarez.py`, which agrees on all ten.
///
/// **Bromine is the one disagreement.** `PySCF`/ASE (and the English Wikipedia
/// table) give 1.85 and attribute it to Bondi; Mantina *et al.* print 1.83 as
/// Bondi's value in both their Table 9 and Table 12, and Alvarez's Table 1
/// "Bondi" column also prints 1.83. This table takes **1.83**, the value two
/// papers that cite Bondi directly agree on. The same two papers print 1.81 for
/// lithium where this table (from ASE) has had 1.82 since 2026-09-05; that
/// earlier value is left unchanged here and noted rather than silently moved.
///
/// **Why Alvarez for the transition metals.** Bondi covers only Ni, Cu and Zn
/// in this block, and his copper (1.40 Å) is barely above copper's covalent
/// radius (1.32 Å): a contact radius that small would put an exclusion surface
/// inside the bonding region. Alvarez's radii come from a statistical analysis
/// of crystal-structure contacts rather than Bondi's method, so Sc-Zn here are
/// systematically larger than a Bondi-style value would be. The table is
/// therefore mixed by construction, and says so, rather than one convention
/// stretched over elements it has no data for.
///
/// # Rb-Rn, added 2026-10-25
///
/// The same rule by block: the main-group elements (groups 1, 2 and 13-18)
/// from Mantina *et al.* Table 12, which prints Bondi's value where he has
/// one and its own otherwise; the transition metals, lanthanides and group 12
/// from Alvarez 2013 Table 1, as Sc-Zn were.
///
/// | Z | El | Å | Source | Cross-check |
/// |---|----|---|--------|-------------|
/// | 37-38 | Rb Sr | 3.03 2.49 | Mantina | `PySCF` `VDW` |
/// | 39-48 | Y-Cd | 2.75 2.52 2.56 2.45 2.44 2.46 2.44 2.15 2.53 2.49 | Alvarez | ASE `vdw_alvarez.py` |
/// | 49-50 | In Sn | 1.93 2.17 | Bondi | `PySCF` `VDW` |
/// | 51 | Sb | 2.06 | Mantina | `PySCF` `VDW` |
/// | 52 | Te | 2.06 | Bondi, as printed by Mantina | see below |
/// | 53-54 | I Xe | 1.98 2.16 | Bondi | `PySCF` `VDW` |
/// | 55 | Cs | 3.43 | Mantina | `PySCF` `VDW` |
/// | 56 | Ba | 2.68 | Mantina | see below |
/// | 57-60 | La-Nd | 2.98 2.88 2.92 2.95 | Alvarez | ASE `vdw_alvarez.py` |
/// | 61 | Pm | none | no source | see below |
/// | 62-71 | Sm-Lu | 2.90 2.87 2.83 2.79 2.87 2.81 2.83 2.79 2.80 2.74 | Alvarez | ASE `vdw_alvarez.py` |
/// | 72-80 | Hf-Hg | 2.63 2.53 2.57 2.49 2.48 2.41 2.29 2.32 2.45 | Alvarez | ASE `vdw_alvarez.py` |
/// | 81-82 | Tl Pb | 1.96 2.02 | Bondi | `PySCF` `VDW` |
/// | 83-86 | Bi Po At Rn | 2.07 1.97 2.02 2.20 | Mantina | `PySCF` `VDW` |
///
/// Mantina Table 12 was read from the PMC full text (PMC3658832) and Alvarez
/// Table 1 from the University of Barcelona repository copy (record
/// 2445/48823), both 2026-10-25; ASE's `vdw_alvarez.py` (master branch) agrees
/// with that Table 1 on every value used, and `PySCF`'s `VDW` (from ASE's
/// `vdw.py`) agrees with Mantina Table 12 on every main-group value but
/// barium.
///
/// **Barium is the one disagreement.** `PySCF` and ASE's `vdw.py` give 2.49,
/// attributed to Mantina; Mantina's Table 12 prints 2.68 (2.49 is its
/// strontium). This table takes **2.68**, the paper's value.
///
/// **Tellurium is the paper against Alvarez's copy of Bondi.** Mantina Table
/// 12, `PySCF` and ASE give Bondi's tellurium as 2.06; Alvarez's Table 1
/// "Bondi" column prints 2.00. This table takes 2.06, as Mantina prints it,
/// the same rule that settled bromine. (Alvarez's Bondi column also differs
/// from the transcription used here for Cd, Pt and Hg, but those elements take
/// Alvarez's own radius, not Bondi's.)
///
/// **Promethium has no radius.** Neither Bondi nor Mantina covers the
/// lanthanides, and Alvarez's Table 1 skips Z = 61 (ASE stores `nan` there). A
/// neighbour's value is not substituted: [`van_der_waals`] returns `None` for
/// promethium, the one gap in the element table, and a consumer refuses or
/// reports it as it would an unknown element.
///
/// # Why a second radius table
///
/// [`CORDERO_ANGSTROM`] is a *covalent* table, and the two measure different
/// things: a covalent radius is half a bond length, a van der Waals radius is
/// where a non-bonded contact starts. They differ by roughly a factor of two —
/// carbon is 0.76 against 1.70 — so using either in the other's place is not a
/// small error. The van der Waals set is what an electrostatic-potential fit
/// needs, because the surface it samples on is defined by where another
/// molecule could approach.
///
/// # What this changes downstream
///
/// The original CHELPG paper excludes grid points inside its own tabulated
/// radii, which are not Bondi's for every element. Charges fitted here will
/// therefore differ in the last figure or two from a code that uses the paper's
/// table. That is stated rather than hidden: the exclusion radius is a
/// convention, it is reported on the result, and the alternative — claiming
/// numbers match a reference implementation that was never run — would be worse
/// than a documented difference.
///
/// [doi:10.1021/j100785a001]: https://doi.org/10.1021/j100785a001
/// [doi:10.1021/jp8111556]: https://doi.org/10.1021/jp8111556
/// [doi:10.1039/C3DT50599E]: https://doi.org/10.1039/C3DT50599E
const VAN_DER_WAALS_ANGSTROM: [f64; 87] = [
    0.0, // Z = 0, placeholder
    1.20, 1.40, // H, He
    1.82, 1.53, 1.92, 1.70, 1.55, 1.52, 1.47, 1.54, // Li-Ne  (Be, B from Mantina)
    2.27, 1.73, 1.84, 2.10, 1.80, 1.80, 1.75, 1.88, // Na-Ar  (Al from Mantina)
    2.75, 2.31, // K (Bondi), Ca (Mantina)
    2.58, 2.46, 2.42, 2.45, 2.45, 2.44, 2.40, 2.40, 2.38, 2.39, // Sc-Zn  (Alvarez 2013)
    1.87, 2.11, 1.85, 1.90, 1.83, 2.02, // Ga-Kr  (Ge from Mantina; Br see above)
    3.03, 2.49, // Rb, Sr (Mantina)
    2.75, 2.52, 2.56, 2.45, 2.44, 2.46, 2.44, 2.15, 2.53, 2.49, // Y-Cd  (Alvarez 2013)
    1.93, 2.17, 2.06, 2.06, 1.98, 2.16, // In-Xe  (Sb from Mantina; Te see above)
    3.43, 2.68, // Cs, Ba (Mantina; Ba see above)
    2.98, 2.88, 2.92, 2.95, // La-Nd  (Alvarez 2013)
    0.0,  // Pm: no source (see above); `van_der_waals` returns None
    2.90, 2.87, 2.83, 2.79, 2.87, 2.81, 2.83, 2.79, 2.80, 2.74, // Sm-Lu  (Alvarez 2013)
    2.63, 2.53, 2.57, 2.49, 2.48, 2.41, 2.29, 2.32, 2.45, // Hf-Hg  (Alvarez 2013)
    1.96, 2.02, 2.07, 1.97, 2.02, 2.20, // Tl-Rn  (Bi-Rn from Mantina)
];

/// The van der Waals radius of an element, in Bohr.
///
/// `None` outside the vendored range and for promethium, which no source
/// covers; the caller has to handle that rather than substitute a default for
/// it: a fit whose exclusion surface is wrong around
/// one atom is wrong everywhere, since the charges are coupled.
#[must_use]
pub fn van_der_waals(z: u32) -> Option<f64> {
    let index = usize::try_from(z).ok()?;
    VAN_DER_WAALS_ANGSTROM
        .get(index)
        .filter(|r| **r > 0.0)
        .map(|r| Length::angstrom(*r).as_bohr())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The covalent table covers exactly the element table, H-Rn.
    #[test]
    fn coverage_matches_the_element_table() {
        let radii = cordero();
        for z in 1..=crate::element::MAX_Z {
            assert!(radii.get(z).is_some(), "no covalent radius for Z = {z}");
        }
        assert!(
            radii.get(crate::element::MAX_Z + 1).is_none(),
            "the reviewed radii table stops at radon"
        );
        assert!(radii.get(0).is_none());
    }

    /// Spot values against the paper, at the two ends and at the disputed one.
    ///
    /// Not every entry — that would be this file written twice — but the ones a
    /// transcription slip would most likely land on: the first, the last, and
    /// carbon, whose value the two cross-check sources disagree about.
    #[test]
    fn the_transcribed_values_are_the_published_ones() {
        let radii = cordero();
        let angstrom =
            |z| qemicore_common::units::Length::bohr(radii.get(z).expect("present")).as_angstrom();
        assert!((angstrom(1) - 0.31).abs() < 1e-9, "H");
        assert!((angstrom(6) - 0.76).abs() < 1e-9, "C must be the sp3 value");
        assert!((angstrom(18) - 1.06).abs() < 1e-9, "Ar");
    }

    /// K-Kr spot values, each against the paper's table as the cross-check
    /// sources reproduce it: the first and last of the block, vanadium (where
    /// RDKit prints 1.52 and `PySCF`, ASE and the paper's table 1.53), and the
    /// three spin-state elements, which must be the low-spin values (`PySCF`
    /// stores the low/high mean, 1.50, 1.42 and 1.38, which no source prints).
    #[test]
    fn the_fourth_row_values_are_the_published_ones() {
        let radii = cordero();
        let angstrom =
            |z| qemicore_common::units::Length::bohr(radii.get(z).expect("present")).as_angstrom();
        for (z, want, what) in [
            (19, 2.03, "K"),
            (23, 1.53, "V"),
            (25, 1.39, "Mn low spin"),
            (26, 1.32, "Fe low spin"),
            (27, 1.26, "Co low spin"),
            (29, 1.32, "Cu"),
            (35, 1.20, "Br"),
            (36, 1.16, "Kr"),
        ] {
            assert!((angstrom(z) - want).abs() < 1e-9, "{what}");
        }
    }

    /// Rb-Rn spot values: each block's ends, and the lanthanide contraction's
    /// two ends, where the three implementations' agreement is the check.
    #[test]
    fn the_fifth_and_sixth_row_values_are_the_published_ones() {
        let radii = cordero();
        let angstrom =
            |z| qemicore_common::units::Length::bohr(radii.get(z).expect("present")).as_angstrom();
        for (z, want, what) in [
            (37, 2.20, "Rb"),
            (46, 1.39, "Pd"),
            (53, 1.39, "I"),
            (54, 1.40, "Xe"),
            (55, 2.44, "Cs"),
            (57, 2.07, "La"),
            (71, 1.87, "Lu"),
            (79, 1.36, "Au"),
            (82, 1.46, "Pb"),
            (86, 1.50, "Rn"),
        ] {
            assert!((angstrom(z) - want).abs() < 1e-9, "{what}");
        }
    }

    /// Radii rise down a group and fall across a period.
    ///
    /// Two real periodic trends, so this is a cheap structural check on the
    /// whole table rather than on the three values spot-checked above: a digit
    /// dropped or two entries transposed breaks one of them.
    #[test]
    fn the_table_follows_the_periodic_trends() {
        let radii = cordero();
        let r = |z| radii.get(z).expect("present");

        // Down groups 1, 2, 17 and 18, through radon.
        for group in [
            [1, 3, 11, 19, 37, 55],
            [4, 4, 12, 20, 38, 56],
            [9, 9, 17, 35, 53, 85],
            [2, 10, 18, 36, 54, 86],
        ] {
            for pair in group.windows(2) {
                assert!(
                    pair[0] == pair[1] || r(pair[0]) < r(pair[1]),
                    "Z = {} is not smaller than Z = {}",
                    pair[0],
                    pair[1]
                );
            }
        }

        // Across period 2 (Li→F), period 3 (Na→Cl) and period 4 from
        // potassium to nickel (split at Cr and Mn, which tie at 1.39), radii
        // shrink as the nuclear charge grows. The noble gases are excluded:
        // their radii come from a different kind of measurement and break the
        // trend. So is the rest of period 4: copper (1.32) is larger than
        // nickel (1.24), and Ge, Se and Br share 1.20, which is the paper's
        // data and not a slip. Period 5 shrinks from rubidium to palladium;
        // period 6 from caesium to samarium (Sm and Eu tie at 1.98, and the
        // late lanthanides tie and turn: Tb and Dy 1.92, Er 1.89 below Tm
        // 1.90) and again from lutetium to platinum (Pt and Au tie at 1.36).
        for period in [
            3..=9_u32,
            11..=17,
            19..=24,
            25..=28,
            37..=46,
            55..=62,
            71..=78,
        ] {
            let mut previous = f64::MAX;
            for z in period {
                let current = r(z);
                assert!(
                    current < previous,
                    "Z = {z} is not smaller than Z = {}",
                    z - 1
                );
                previous = current;
            }
        }
    }

    /// The van der Waals table covers the element table but promethium, and
    /// carries the values its sources agree on to the digit.
    #[test]
    fn the_van_der_waals_table_covers_the_element_range() {
        for z in 1..=crate::element::MAX_Z {
            assert_eq!(
                van_der_waals(z).is_some(),
                z != 61,
                "van der Waals radius for Z = {z}"
            );
        }
        assert!(van_der_waals(0).is_none(), "Z = 0 is not an element");
        assert!(
            van_der_waals(87).is_none(),
            "francium is outside the element table"
        );

        let angstrom = |z| {
            qemicore_common::units::Length::bohr(van_der_waals(z).expect("present")).as_angstrom()
        };
        assert!((angstrom(1) - 1.20).abs() < 1e-9, "H");
        assert!((angstrom(6) - 1.70).abs() < 1e-9, "C");
        assert!((angstrom(8) - 1.52).abs() < 1e-9, "O");
        // One per K-Kr source block (Bondi, Mantina, Alvarez), and bromine,
        // the value the sources disagree on.
        assert!((angstrom(19) - 2.75).abs() < 1e-9, "K, Bondi");
        assert!((angstrom(20) - 2.31).abs() < 1e-9, "Ca, Mantina");
        assert!((angstrom(21) - 2.58).abs() < 1e-9, "Sc, Alvarez");
        assert!((angstrom(26) - 2.44).abs() < 1e-9, "Fe, Alvarez");
        assert!((angstrom(29) - 2.38).abs() < 1e-9, "Cu, Alvarez not Bondi");
        assert!((angstrom(32) - 2.11).abs() < 1e-9, "Ge, Mantina");
        assert!(
            (angstrom(35) - 1.83).abs() < 1e-9,
            "Br, Mantina's Bondi value"
        );
        assert!((angstrom(36) - 2.02).abs() < 1e-9, "Kr, Bondi");
        // Rb-Rn: one per source block, and the two disagreements.
        assert!((angstrom(37) - 3.03).abs() < 1e-9, "Rb, Mantina");
        assert!((angstrom(39) - 2.75).abs() < 1e-9, "Y, Alvarez");
        assert!((angstrom(46) - 2.15).abs() < 1e-9, "Pd, Alvarez not Bondi");
        assert!((angstrom(52) - 2.06).abs() < 1e-9, "Te, Mantina's Bondi");
        assert!((angstrom(53) - 1.98).abs() < 1e-9, "I, Bondi");
        assert!((angstrom(56) - 2.68).abs() < 1e-9, "Ba, Mantina not 2.49");
        assert!((angstrom(57) - 2.98).abs() < 1e-9, "La, Alvarez");
        assert!((angstrom(71) - 2.74).abs() < 1e-9, "Lu, Alvarez");
        assert!((angstrom(79) - 2.32).abs() < 1e-9, "Au, Alvarez not Bondi");
        assert!((angstrom(82) - 2.02).abs() < 1e-9, "Pb, Bondi");
        assert!((angstrom(86) - 2.20).abs() < 1e-9, "Rn, Mantina");
    }

    /// A van der Waals radius is where contact starts; a covalent radius is half
    /// a bond length. The first must exceed the second for every element, which
    /// is what would catch the two tables being swapped — the one editing
    /// mistake here that would otherwise produce plausible-looking output
    /// everywhere, since both are lengths of the right order.
    ///
    /// The margin asserted is `1.2`, and magnesium is why: Bondi's `1.73` over
    /// Cordero's `1.41` is `1.23`, the tightest ratio in the table, where the
    /// second-row non-metals sit above `2`. Alkaline-earth metals have unusually
    /// long covalent radii for how far their electron clouds actually reach, so
    /// that is chemistry rather than a transcription slip.
    #[test]
    fn contact_radii_are_larger_than_bonding_radii() {
        let covalent = cordero();
        for z in (1..=crate::element::MAX_Z).filter(|&z| z != 61) {
            let vdw = van_der_waals(z).expect("present");
            let cov = covalent.get(z).expect("present");
            assert!(
                vdw > cov * 1.2,
                "Z = {z}: van der Waals {vdw:.3} is not above covalent {cov:.3} bohr by the \
                 margin every element in this range clears"
            );
        }
    }
}
