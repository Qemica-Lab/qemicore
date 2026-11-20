//! Element data.
//!
//! Symbol identity and default masses cover **H-Rn (Z = 1-86)**, contiguously.
//! An unknown symbol is an error, never a silent default — a mistyped element
//! that silently became carbon would produce a plausible wrong answer, which is
//! the failure mode this codebase is built to avoid.
//!
//! # Identity is not method or metadata coverage
//!
//! A recognized symbol and a default mass do not register a basis set, an ECP,
//! a SAD configuration, a DFT grid or a method for that element; those
//! consumers keep their own coverage checks and refuse by name. Nor does a
//! default mass make an isotope available: the named-isotope data
//! ([`crate::isotope`]) stay H-Ar, and K-Rn isotopes are refused there. The
//! lanthanides La-Lu (57-71) are here as symbols and masses only; whether any
//! method reaches them is decided by the ECP and basis coverage, not by this
//! table.
//!
//! # Provenance of the masses
//!
//! **H-Ar (Z = 1-18).** Legacy most-abundant-isotope relative atomic masses,
//! historically attributed to the NIST *Atomic Weights and Isotopic
//! Compositions* database. The original retrieved snapshot is not bundled. The
//! current [NIST version history] identifies version 4.1 (2015), with AME2012
//! masses, not AME2020/IUPAC2021; the previous newer-edition attribution was not
//! substantiated by that source. The numerical defaults are retained unchanged
//! for compatibility, not represented as a newly verified or updated isotope
//! dataset.
//!
//! **K-Kr (Z = 19-36), added 2026-10-20.** Read from RDKit's
//! `Code/GraphMol/atomic_data.cpp` (BSD-3-Clause; "most common isotopic mass"
//! column, master branch, retrieved 2026-10-20) and cross-checked against
//! `PySCF` 2.13's `pyscf/data/elements.py` (Apache-2.0; `ISOTOPE_MAIN` and
//! `COMMON_ISOTOPE_MASSES`). Numbers only; no code was copied. The two agree on
//! the nuclide (mass number) for every element. They agree on the mass within
//! one micro-u (the last of the six decimals `PySCF` prints) for K, Ca, Ti, Ge,
//! As, Se, Br and Kr; for Sc, V, Cr, Mn, Fe, Co, Ni, Cu, Zn and Ga they differ
//! by 2-7 micro-u, an
//! older-evaluation offset (`PySCF` attributes its column to an NCSU table of
//! older masses). The RDKit value, the more precise and more recent of the two,
//! is the one stored. Neither is AME2020: the AME2020 rows for K-Kr were not
//! approved for import, and a micro-u is seven orders of magnitude below
//! anything a vibrational frequency or a center of mass resolves.
//!
//! **Rb-Rn (Z = 37-86), added 2026-10-25.** The same RDKit table, read through
//! the RDKit 2026.03.2 package installed beside `PySCF` 2.13
//! (`Chem.GetPeriodicTable()`, `GetMostCommonIsotope` and
//! `GetMostCommonIsotopeMass`); that build returns the stored K-Kr block
//! bit for bit, so it is the table the K-Kr block was read from. Cross-checked
//! against the same two `PySCF` columns. Per element:
//!
//! | Z | El | nuclide | `PySCF` | Note |
//! |---|----|---------|---------|------|
//! | 37-42, 44-59 | Rb-Mo, Ru-Pr | RDKit | same nuclide; mass within 7 micro-u | |
//! | 43 | Tc | **97** | `ISOTOPE_MAIN` 98, mass 98.907 (Tc-99's) | no stable isotope; see below |
//! | 60 | Nd | 142 | `ISOTOPE_MAIN` **144**, mass column Nd-142 | `PySCF`'s two columns disagree |
//! | 61 | Pm | 145 | same | no stable isotope; see below |
//! | 62-65 | Sm-Tb | RDKit | same | |
//! | 66 | Dy | 164 | `ISOTOPE_MAIN` **162**, mass column Dy-164 | as Nd |
//! | 67 | Ho | 165 | `ISOTOPE_MAIN` **162**, mass column Ho-165 | as Nd |
//! | 68 | Er | 166 | `ISOTOPE_MAIN` **168**, mass column Er-166 | as Nd |
//! | 69-83 | Tm-Bi | RDKit | same nuclide; Pt-Bi masses 15-17 micro-u above `PySCF`'s | older-evaluation offset, as for K-Kr |
//! | 84-86 | Po At Rn | 209 210 222 | same | no stable isotope; see below |
//!
//! Where `PySCF`'s two columns disagree (Nd, Dy, Ho, Er) its mass column names
//! the nuclide RDKit does, so the stored value has a second source for its
//! nuclide in every case but technetium.
//!
//! **No stable isotope: Tc, Pm, Po, At, Rn.** "Most abundant" has no meaning
//! for an element with no stable or primordial nuclide. RDKit's "most common
//! isotope" for these is a convention, and the value stored is RDKit's: Pm-145,
//! Po-209, At-210 and Rn-222, on which `PySCF` agrees, and **Tc-97**, where
//! the sources part: `PySCF`'s `ISOTOPE_MAIN` says 98 and its mass column holds
//! Tc-99's mass (98.907), and its standard-weight column (from ASE) Tc-98's. A
//! default mass for these five is a label, not a sample: a calculation on a
//! real technetium compound should pass the mass of the nuclide it means
//! (`molecule::masses_u` takes one).
//!
//! [NIST version history]: https://www.nist.gov/pml/atomic-weights-and-isotopic-compositions-version-history
//!
//! "Most abundant" means largest isotopic composition, which is why chlorine is
//! `35` (75.76%) and not the `35.45` of the standard atomic weight, and bromine
//! is `79` (50.7%) and not the `79.904` — masses here identify a *nuclide*,
//! because that is what a vibrational frequency or a center-of-mass depends on.

use qemicore_common::{QError, Result};

/// Highest recognized atomic number. Symbols and default masses are
/// contiguous from 1 to this value; method coverage is separate.
pub const MAX_Z: u32 = 86;

/// Highest atomic number with a default mass. Equal to [`MAX_Z`]: every
/// recognized element has a default most-abundant-isotope mass.
pub const MAX_MASS_Z: u32 = 86;

/// Symbols indexed by atomic number; index 0 is a placeholder.
const SYMBOLS: [&str; 87] = [
    "X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
];

/// Most-abundant-isotope masses in unified atomic mass units.
///
/// See the module docs for the source of each block. Index 0 is a placeholder,
/// so this array and [`SYMBOLS`] are the same length by construction — a fact
/// [`tests::the_two_tables_agree_on_their_length`] pins, because a table that
/// grew by one entry on one side is exactly the silent corruption this crate
/// exists to refuse.
const MASSES: [f64; 87] = [
    0.0,
    1.007_825_032,
    4.002_603_254,
    7.016_003_44,
    9.012_183_1,
    11.009_305_4,
    12.0,
    14.003_074_004,
    15.994_914_62,
    18.998_403_16,
    19.992_440_18,
    22.989_769_28,
    23.985_041_7,
    26.981_538_53,
    27.976_926_53,
    30.973_762_0,
    31.972_071_17,
    34.968_852_68,
    39.962_383_12,
    // K-Kr: RDKit atomic_data.cpp, cross-checked against PySCF (module docs).
    38.963_706_68, // K-39
    39.962_590_98, // Ca-40
    44.955_911_9,  // Sc-45
    47.947_946_3,  // Ti-48
    50.943_959_5,  // V-51
    51.940_507_5,  // Cr-52
    54.938_045_1,  // Mn-55
    55.934_937_5,  // Fe-56
    58.933_195,    // Co-59
    57.935_342_9,  // Ni-58
    62.929_597_5,  // Cu-63
    63.929_142_2,  // Zn-64
    68.925_573_6,  // Ga-69
    73.921_177_8,  // Ge-74
    74.921_596_5,  // As-75
    79.916_521_3,  // Se-80
    78.918_337_1,  // Br-79
    83.911_507,    // Kr-84
    // Rb-Rn: RDKit, cross-checked against PySCF (module docs; Tc, Pm, Po, At
    // and Rn have no stable isotope).
    84.911_789_74, // Rb-85
    87.905_612_1,  // Sr-88
    88.905_848_3,  // Y-89
    89.904_704_4,  // Zr-90
    92.906_378_1,  // Nb-93
    97.905_408_2,  // Mo-98
    96.906_365,    // Tc-97
    101.904_349_3, // Ru-102
    102.905_504,   // Rh-103
    105.903_486,   // Pd-106
    106.905_097,   // Ag-107
    113.903_358_5, // Cd-114
    114.903_878,   // In-115
    119.902_194_7, // Sn-120
    120.903_815_7, // Sb-121
    129.906_224_4, // Te-130
    126.904_473,   // I-127
    131.904_153_5, // Xe-132
    132.905_451_9, // Cs-133
    137.905_247_2, // Ba-138
    138.906_353_3, // La-139
    139.905_438_7, // Ce-140
    140.907_652_8, // Pr-141
    141.907_723_3, // Nd-142
    144.912_749,   // Pm-145
    151.919_732_4, // Sm-152
    152.921_230_3, // Eu-153
    157.924_103_9, // Gd-158
    158.925_346_8, // Tb-159
    163.929_174_8, // Dy-164
    164.930_322_1, // Ho-165
    165.930_293_1, // Er-166
    168.934_213_3, // Tm-169
    173.938_862_1, // Yb-174
    174.940_771_8, // Lu-175
    179.946_55,    // Hf-180
    180.947_995_8, // Ta-181
    183.950_931_2, // W-184
    186.955_753_1, // Re-187
    191.961_480_7, // Os-192
    192.962_926_4, // Ir-193
    194.964_791_1, // Pt-195
    196.966_568_7, // Au-197
    201.970_643,   // Hg-202
    204.974_427_5, // Tl-205
    207.976_652_1, // Pb-208
    208.980_398_7, // Bi-209
    208.982_430_4, // Po-209
    209.987_148,   // At-210
    222.017_570_6, // Rn-222
];

/// Atomic number for a symbol, case-insensitive on the trailing character.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an unknown symbol.
pub fn atomic_number(symbol: &str) -> Result<u32> {
    let want = normalize(symbol);
    SYMBOLS
        .iter()
        .position(|s| *s == want)
        .filter(|z| *z > 0)
        .and_then(|z| u32::try_from(z).ok())
        .ok_or_else(|| QError::InvalidInput {
            field: "mol.geom.element".into(),
            message: format!(
                "unknown element {symbol:?}; recognized symbols are H-Rn (Z = 1-86); \
                 basis, method and isotope coverage are separate"
            ),
        })
}

/// Symbol for an atomic number.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if `z` is outside 1..=[`MAX_Z`].
pub fn symbol(z: u32) -> Result<&'static str> {
    SYMBOLS
        .get(z as usize)
        .copied()
        .filter(|_| z > 0)
        .ok_or_else(|| QError::InvalidInput {
            field: "mol.geom.element".into(),
            message: format!("no symbol for atomic number {z}; recognized elements are H-Rn"),
        })
}

/// Default (most-abundant-isotope) atomic mass in u.
///
/// # Errors
/// Returns [`QError::InvalidInput`] outside 1..=[`MAX_MASS_Z`].
pub fn mass(z: u32) -> Result<f64> {
    MASSES
        .get(z as usize)
        .copied()
        .filter(|_| z > 0)
        .ok_or_else(|| QError::InvalidInput {
            field: "mol.geom.element".into(),
            message: format!("no mass for atomic number {z}; default masses cover H-Rn"),
        })
}

/// `"he"`, `"HE"`, `"He"` all normalize to `"He"`.
fn normalize(symbol: &str) -> String {
    let s = symbol.trim();
    let mut chars = s.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase(),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbols_round_trip() {
        for z in 1..=MAX_Z {
            assert_eq!(atomic_number(symbol(z).expect("sym")).expect("z"), z);
        }
    }

    /// The two tables are indexed by the same number, so a table that grew on
    /// one side only would hand out an argon symbol with a chlorine mass.
    #[test]
    fn the_two_tables_agree_on_their_length() {
        assert_eq!(SYMBOLS.len(), MASSES.len());
        assert_eq!(SYMBOLS.len(), MAX_MASS_Z as usize + 1);
        assert_eq!(MAX_Z, MAX_MASS_Z);
    }

    /// Every element in range has both a symbol and a mass, the placeholder
    /// row is unreachable through the public API, and the first element past
    /// radon is refused rather than defaulted.
    #[test]
    fn the_range_is_contiguous_and_bounded() {
        for z in 1..=MAX_Z {
            assert!(mass(z).is_ok(), "no mass for Z = {z}");
            assert!(symbol(z).is_ok(), "no symbol for Z = {z}");
        }
        assert!(
            symbol(0).is_err(),
            "Z = 0 is the placeholder, not an element"
        );
        assert!(mass(0).is_err(), "Z = 0 is the placeholder, not an element");
        assert_eq!(symbol(MAX_Z).unwrap(), "Rn");
        for z in [87, 92, 118, u32::MAX] {
            assert!(symbol(z).is_err(), "Z = {z} must be refused");
            assert!(mass(z).is_err(), "Z = {z} must be refused");
        }
        for unknown in ["Fr", "Ra", "U", "Og", "X", "Xx", ""] {
            assert!(atomic_number(unknown).is_err(), "{unknown:?}");
        }
    }

    /// Masses rise with atomic number except where the most abundant isotope
    /// of the heavier element is lighter.
    ///
    /// Not a law of nature, and through radon it fails at exactly five
    /// places: argon-40 above potassium-39, cobalt-59 above nickel-58,
    /// selenium-80 above bromine-79, molybdenum-98 above technetium-97 (the
    /// stored technetium nuclide; see the module docs) and tellurium-130 above
    /// iodine-127. Asserting that the inversions are those five and no others
    /// makes this a cheap transcription check: a digit dropped from any entry,
    /// or two rows transposed, adds or removes one.
    #[test]
    fn masses_ascend_except_at_the_five_known_inversions() {
        let mut inversions = Vec::new();
        for z in 2..=MAX_MASS_Z {
            let (lighter, heavier) = (mass(z - 1).expect("prev"), mass(z).expect("this"));
            if heavier <= lighter {
                inversions.push((z - 1, z));
            }
        }
        assert_eq!(
            inversions,
            [(18, 19), (27, 28), (34, 35), (42, 43), (52, 53)]
        );
    }

    /// Each mass sits within 0.1 u of its nucleon count, and that count is the
    /// most abundant isotope's.
    ///
    /// Nuclear binding keeps every nuclide in this range within 0.1 u of an
    /// integer (tin-120 is the extreme, 0.098 u below 120), so the bound is
    /// tight enough to mean something and loose enough never to move. It
    /// catches chlorine's standard atomic weight, 35.45. It cannot catch every
    /// standard weight — selenium's 78.97 is 0.03 from 79 — which is why the
    /// rounded mass is also compared with the mass number of the most abundant
    /// isotope, listed independently below from `PySCF`'s `ISOTOPE_MAIN`
    /// (`pyscf/data/elements.py`) for H-Kr and from the nuclide of `PySCF`'s
    /// `COMMON_ISOTOPE_MASSES` for Rb-Rn, where `ISOTOPE_MAIN` disagrees with
    /// that column four times (module docs). Selenium-80 and bromine-79, whose
    /// standard weights round to the *other* element's nuclide, are the cases
    /// aimed at; neodymium-142 (standard weight 144.24) is the heavy one.
    /// Technetium is the one element whose nuclide no second source confirms,
    /// and the list holds RDKit's 97 for it, marked.
    #[test]
    fn every_mass_is_the_most_abundant_nuclide() {
        const MASS_NUMBER: [u32; 86] = [
            1, 4, 7, 9, 11, 12, 14, 16, 19, 20, 23, 24, 27, 28, 31, 32, 35, 40, // H-Ar
            39, 40, 45, 48, 51, 52, 55, 56, 59, 58, 63, 64, 69, 74, 75, 80, 79, 84, // K-Kr
            85, 88, 89, 90, 93, 98, 97, 102, 103, 106, 107, 114, 115, 120, 121, 130, 127,
            132, // Rb-Xe (Tc: RDKit's 97; PySCF's mass column holds Tc-99)
            133, 138, 139, 140, 141, 142, 145, 152, 153, 158, 159, 164, 165, 166, 169, 174,
            175, // Cs, Ba, La-Lu
            180, 181, 184, 187, 192, 193, 195, 197, 202, 205, 208, 209, 209, 210,
            222, // Hf-Rn
        ];
        for z in 1..=MAX_MASS_Z {
            let m = mass(z).expect("mass");
            let defect = (m - m.round()).abs();
            assert!(
                defect < 0.1,
                "mass({z}) = {m} is {defect} from the nearest integer; \
                 that looks like a standard atomic weight, not a nuclide mass"
            );
            assert!(
                (m - f64::from(MASS_NUMBER[z as usize - 1])).abs() < 0.5,
                "mass({z}) = {m} is not the most abundant isotope"
            );
        }
    }

    /// Spot values for the K-Kr block, against both sources it was read from.
    ///
    /// RDKit's value is stored; `PySCF` prints six decimals and, for the
    /// transition metals, an older evaluation a few micro-u away. Each spot
    /// value is checked against the RDKit number exactly and against the
    /// `PySCF` one to 1e-5 u, the documented size of that disagreement.
    #[test]
    fn fourth_row_masses_match_both_sources() {
        // (Z, RDKit atomic_data.cpp, PySCF COMMON_ISOTOPE_MASSES)
        for (z, rdkit, pyscf) in [
            (19, 38.963_706_68, 38.963_707),
            (26, 55.934_937_5, 55.934_942),
            (29, 62.929_597_5, 62.929_601),
            (35, 78.918_337_1, 78.918_338),
            (36, 83.911_507, 83.911_507),
        ] {
            let m = mass(z).expect("mass");
            assert!(
                (m - rdkit).abs() < 1e-12,
                "Z = {z}: {m} against RDKit {rdkit}"
            );
            assert!(
                (m - pyscf).abs() < 1e-5,
                "Z = {z}: {m} against PySCF {pyscf}"
            );
        }
    }

    /// Spot values for the Rb-Rn block, as for K-Kr: RDKit exactly, `PySCF`
    /// to 2e-5 u, the size of the platinum-to-bismuth offset (17 micro-u).
    #[test]
    fn fifth_and_sixth_row_masses_match_both_sources() {
        // (Z, RDKit, PySCF COMMON_ISOTOPE_MASSES)
        for (z, rdkit, pyscf) in [
            (37, 84.911_789_74, 84.911_789),
            (53, 126.904_473, 126.904_468),
            (60, 141.907_723_3, 141.907_719),
            (67, 164.930_322_1, 164.930_319),
            (79, 196.966_568_7, 196.966_552),
            (82, 207.976_652_1, 207.976_636),
            (86, 222.017_570_6, 222.017_570),
        ] {
            let m = mass(z).expect("mass");
            assert!(
                (m - rdkit).abs() < 1e-12,
                "Z = {z}: {m} against RDKit {rdkit}"
            );
            assert!(
                (m - pyscf).abs() < 2e-5,
                "Z = {z}: {m} against PySCF {pyscf}"
            );
        }
        // Technetium: RDKit's Tc-97, not PySCF's Tc-99 mass.
        assert!((mass(43).unwrap() - 96.906_365).abs() < 1e-12);
    }

    #[test]
    fn lookup_is_case_insensitive() {
        assert_eq!(atomic_number("he").expect("he"), 2);
        assert_eq!(atomic_number("HE").expect("HE"), 2);
        assert_eq!(atomic_number(" He ").expect("padded"), 2);
        assert_eq!(atomic_number(" fE ").unwrap(), 26);
        assert_eq!(atomic_number("BR").unwrap(), 35);
        assert_eq!(atomic_number("kr").unwrap(), 36);
        assert_eq!(atomic_number("XE").unwrap(), 54);
        assert_eq!(atomic_number("rn").unwrap(), 86);
    }

    /// Case-insensitivity is on the trailing character only after the first is
    /// upper-cased, so a two-letter spelling never splits into two elements:
    /// `CO` is cobalt, not carbon monoxide, and `Co` and `CO` agree. A file
    /// that means carbon and oxygen writes two atoms.
    #[test]
    fn two_letter_spellings_name_one_element() {
        assert_eq!(atomic_number("CO").unwrap(), 27);
        assert_eq!(atomic_number("co").unwrap(), 27);
        assert_eq!(atomic_number("SC").unwrap(), 21);
        assert_eq!(atomic_number("NI").unwrap(), 28);
        assert_eq!(atomic_number("C").unwrap(), 6);
        assert_eq!(atomic_number("K").unwrap(), 19);
        assert_eq!(atomic_number("V").unwrap(), 23);
        // Past krypton more spellings that read as two lighter atoms are one
        // heavy element: CS caesium, HF hafnium, PO polonium, SN tin, PB lead.
        assert_eq!(atomic_number("CS").unwrap(), 55);
        assert_eq!(atomic_number("HF").unwrap(), 72);
        assert_eq!(atomic_number("PO").unwrap(), 84);
        assert_eq!(atomic_number("SN").unwrap(), 50);
        assert_eq!(atomic_number("PB").unwrap(), 82);
        assert_eq!(atomic_number("I").unwrap(), 53);
        assert_eq!(atomic_number("W").unwrap(), 74);
    }

    #[test]
    fn unknown_element_fails_loudly() {
        let err = atomic_number("Xx").expect_err("must reject");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(format!("{err}").contains("H-Rn"), "{err}");
    }
}
