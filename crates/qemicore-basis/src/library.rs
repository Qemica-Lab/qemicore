//! The basis-set library.
//!
//! [`BasisSet::build`] resolves a basis-set *name* to vendored data and applies
//! it to a molecule. The data lives in `data/basis/*.qbas`, compiled in and
//! hash-verified on every load; see [`crate::format`] for the file
//! format and [`crate::loader`] for the verification rule.
//!
//! # The inline table, and what it is for now
//!
//! The earliest code carried STO-3G for H-Ne as literals in this file, and that table was
//! the source the golden energy tests validated. It is still here, but it is no
//! longer on the energy path: [`sto3g_inline`] exists only as an independent
//! transcription to cross-check the vendored file against.
//!
//! Keeping it turned out to be worth it. Re-vendoring STO-3G from the Basis Set
//! Exchange showed the inline table is a **rounded** copy of the published data,
//! and unevenly so: hydrogen's leading exponent is `3.425_250_91` here against
//! `3.425250914` upstream — nine significant figures — while beryllium's
//! outermost `2sp` exponent is `0.099_370_7` against `0.0993707456`, which is
//! six. The largest relative deviation across the table is `4.6e-7`.
//!
//! `data/basis/manifest.toml` had anticipated exactly this check ("Re-vendoring
//! STO-3G from BSE should reproduce the same numbers; if it does not, the
//! discrepancy is the finding"), and this was the finding. The vendored file is
//! now the source of truth, the golden energies moved with it, and
//! [`crate::loader`]'s cross-check asserts agreement at the precision the inline
//! table was actually written at rather than bitwise.

use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;

use crate::shell::Shell;

mod workspace;
pub(crate) use workspace::text_quote;

/// A primitive set for one shell of one element: `(l, [(exponent, coeff)])`.
type ShellData = (u32, &'static [(f64, f64)]);

/// STO-3G hydrogen 1s.
const STO3G_H: &[ShellData] = &[(
    0,
    &[
        (3.425_250_91, 0.154_328_97),
        (0.623_913_73, 0.535_328_14),
        (0.168_855_40, 0.444_634_54),
    ],
)];

/// STO-3G helium 1s. Same contraction coefficients as hydrogen — they are the
/// STO-3G fit to a Slater function — with exponents scaled by the Slater zeta.
const STO3G_HE: &[ShellData] = &[(
    0,
    &[
        (6.362_421_39, 0.154_328_97),
        (1.158_923_00, 0.535_328_14),
        (0.313_649_79, 0.444_634_54),
    ],
)];

/// Second-row elements: 1s, 2s, 2p.
///
/// The 2s and 2p share exponents — STO-3G's "SP" shell — but carry different
/// contraction coefficients, so they are stored as two shells over one exponent
/// set rather than as a fused shell type. That keeps [`Shell`] uniform; the
/// shared-exponent optimization belongs in the integral engine, not the data
/// model.
///
/// Note the negative leading 2s coefficient: the 2s Slater function has a radial
/// node, and the fit reproduces it. A normalization routine that assumed
/// positive coefficients would silently mangle every second-row element.
macro_rules! second_row {
    ($e1s:expr, $e2:expr) => {
        &[
            (
                0,
                &[
                    ($e1s[0], 0.154_328_97),
                    ($e1s[1], 0.535_328_14),
                    ($e1s[2], 0.444_634_54),
                ] as &[(f64, f64)],
            ),
            (
                0,
                &[
                    ($e2[0], -0.099_967_23),
                    ($e2[1], 0.399_512_83),
                    ($e2[2], 0.700_115_47),
                ],
            ),
            (
                1,
                &[
                    ($e2[0], 0.155_916_27),
                    ($e2[1], 0.607_683_72),
                    ($e2[2], 0.391_957_39),
                ],
            ),
        ]
    };
}

const STO3G_LI: &[ShellData] = second_row!(
    [16.119_575_0, 2.936_200_7, 0.794_650_5],
    [0.636_289_7, 0.147_860_1, 0.048_088_7]
);
const STO3G_BE: &[ShellData] = second_row!(
    [30.167_871_0, 5.495_115_3, 1.487_192_7],
    [1.314_833_1, 0.305_538_9, 0.099_370_7]
);
const STO3G_B: &[ShellData] = second_row!(
    [48.791_113_0, 8.887_362_2, 2.405_267_0],
    [2.236_956_1, 0.519_820_5, 0.169_061_8]
);
const STO3G_C: &[ShellData] = second_row!(
    [71.616_837_0, 13.045_096_0, 3.530_512_2],
    [2.941_249_4, 0.683_483_1, 0.222_289_9]
);
const STO3G_N: &[ShellData] = second_row!(
    [99.106_169_0, 18.052_312_0, 4.885_660_2],
    [3.780_455_9, 0.878_496_6, 0.285_714_4]
);
const STO3G_O: &[ShellData] = second_row!(
    [130.709_320_0, 23.808_861_0, 6.443_608_3],
    [5.033_151_3, 1.169_596_1, 0.380_389_0]
);
const STO3G_F: &[ShellData] = second_row!(
    [166.679_130_0, 30.360_812_0, 8.216_820_7],
    [6.464_803_2, 1.502_281_2, 0.488_588_5]
);
const STO3G_NE: &[ShellData] = second_row!(
    [207.015_610_0, 37.708_151_0, 10.205_297_0],
    [8.246_315_1, 1.916_266_2, 0.623_229_3]
);

/// The inline STO-3G table, applied to `mol`.
///
/// **Not the energy path.** [`BasisSet::build`] reads `data/basis/sto-3g.qbas`;
/// this is the independent transcription that file is checked against, kept so
/// the check has two sources rather than one source and a copy of itself.
///
/// It covers H-Ne only, and is short by a digit — see the module docs. Both
/// facts are why it is a cross-check and not a fallback: a fallback would
/// quietly answer with these numbers the day the vendored file went missing,
/// which is precisely when the difference would matter.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an element beyond neon, and
/// [`QError::InvalidInput`] for a degenerate shell (see [`Shell::new`]).
pub fn sto3g_inline(mol: &Molecule) -> Result<BasisSet> {
    let mut shells = Vec::new();
    for (atom_index, atom) in mol.atoms.iter().enumerate() {
        let table = match atom.z {
            1 => STO3G_H,
            2 => STO3G_HE,
            3 => STO3G_LI,
            4 => STO3G_BE,
            5 => STO3G_B,
            6 => STO3G_C,
            7 => STO3G_N,
            8 => STO3G_O,
            9 => STO3G_F,
            10 => STO3G_NE,
            z => {
                return Err(QError::Unsupported {
                    what: format!("element Z = {z} in the inline STO-3G table"),
                    hint: Some(
                        "the inline table is a cross-check and covers \
                         H-Ne; BasisSet::build reads data/basis/sto-3g.qbas and \
                         sto-3g-row4.qbas, which cover H-Kr"
                            .into(),
                    ),
                });
            }
        };
        for (l, primitives) in table {
            let exponents: Vec<f64> = primitives.iter().map(|(e, _)| *e).collect();
            let coefficients: Vec<f64> = primitives.iter().map(|(_, c)| *c).collect();
            shells.push(Shell::new(
                *l,
                exponents,
                &coefficients,
                atom.position,
                atom_index,
            )?);
        }
    }
    Ok(BasisSet {
        shells,
        name: "STO-3G (inline cross-check)".to_string(),
    })
}

/// A basis set applied to a molecule: the ordered shell list and its index map.
#[derive(Debug, Clone)]
pub struct BasisSet {
    /// Shells in canonical order (see [`crate::ordering`]).
    pub shells: Vec<Shell>,
    /// Name as requested, recorded for provenance.
    pub name: String,
}

/// One `.qbas` file of a vendored basis set.
struct Part {
    /// Path relative to the workspace root, quoted in error messages.
    path: &'static str,
    /// The file, compiled in.
    ///
    /// Embedded rather than read at runtime for the reason [`crate::loader`]
    /// gives: a binary that finds no `data/` must still reproduce a published
    /// number, and a `data/` that has drifted from the binary must not be able
    /// to change one.
    text: &'static str,
    /// Lowest and highest atomic number in the file, inclusive.
    ///
    /// A filter, not a coverage claim: it lets [`BasisSet::build`] skip parsing
    /// a file that cannot hold any of the molecule's elements, so a water job in
    /// cc-pVQZ does not parse a quarter of a megabyte of transition metals.
    /// Coverage *inside* the span comes from the verified file and nowhere else
    /// — 6-31G*'s fourth-period file spans K-Kr and holds eight of those
    /// eighteen elements. A test pins every span to its file.
    span: (u32, u32),
}

/// A [`Part`] whose file lives in `data/basis`.
macro_rules! part {
    ($file:literal, $lo:literal, $hi:literal) => {
        Part {
            path: concat!("data/basis/", $file),
            text: include_str!(concat!("../../../data/basis/", $file)),
            span: ($lo, $hi),
        }
    };
}

/// One vendored basis set: the spellings that reach it, and its files.
struct Vendored {
    /// The published name, as a user would write it and as help text shows it.
    ///
    /// Distinct from [`Vendored::names`] because those are *folded* spellings —
    /// `631gdp` — and an error message that offers a user `631gdp` when they
    /// typed `cc-pVDZ` reads as though the code has mangled something. What is
    /// matched and what is displayed are different jobs.
    display: &'static str,
    /// Accepted spellings, already run through [`normalize`].
    ///
    /// A list rather than one canonical name because published basis sets have
    /// several equally standard spellings — `6-31G*` and `6-31G(d)` are the same
    /// table — and refusing one of them is an error message about punctuation
    /// where the user made no mistake.
    names: &'static [&'static str],
    /// The files, element-disjoint, in ascending order of atomic number.
    ///
    /// More than one because a family is vendored in retrievals, and each
    /// retrieval is a self-verifying file with its own provenance: H-Ar came
    /// from the Basis Set Exchange in August and September 2026, the fourth
    /// period on 2026-10-20. Re-converting the October export's H-Ar elements
    /// reproduces the earlier files byte for byte, so they were left as they
    /// were — every content hash already recorded anywhere stays valid — and
    /// one convention per file still holds where a family changes convention
    /// between periods (STO-3G's transition-metal d shells are spherical; its
    /// H-Ar file has nothing above p).
    parts: &'static [Part],
    /// What this build does not vendor of the family through krypton, and why.
    ///
    /// Quoted in the refusal for an uncovered element, because "not vendored"
    /// covers two different situations: BSE publishes nothing (cc-pVDZ for K),
    /// or BSE publishes something this format or engine cannot carry (6-31G*
    /// on Sc-Zn, 6d with 7f). Empty when the family is complete through Kr.
    gaps: &'static str,
    /// Where the family continues past krypton, if it does: elements whose
    /// published basis is valence-only and pairs with an effective core
    /// potential, and therefore never reach [`BasisSet::build`].
    ///
    /// Empty for every all-electron family. For def2-SVP and def2-TZVP it names
    /// the paired route, because the refusal for rubidium must not read as
    /// "not vendored" when the data is vendored and simply cannot be used
    /// without its potential. For def2-TZVPP and def2-QZVP, whose valence part
    /// was not retrieved, it says so and names the families that are paired.
    ecp_pair: &'static str,
}

/// Every basis set this build can apply, in the order help text should list it.
///
/// Adding a row is the whole procedure for adding a basis set: convert the
/// upstream export with `tools/basis-vendor`, drop the `.qbas` in `data/basis`,
/// and name it here. Nothing else in the workspace knows a basis-set name.
const VENDORED: &[Vendored] = &[
    Vendored {
        display: "STO-3G",
        names: &["sto3g"],
        parts: &[
            part!("sto-3g.qbas", 1, 18),
            part!("sto-3g-row4.qbas", 19, 36),
        ],
        gaps: "",
        ecp_pair: "",
    },
    // Pople's minimal split-valence set. H-Ar have nothing above p; the
    // Sc-Kr d shells are Cartesian in the source, so both files are too.
    Vendored {
        display: "3-21G",
        names: &["321g"],
        parts: &[part!("3-21g.qbas", 1, 18), part!("3-21g-row4.qbas", 19, 36)],
        gaps: "",
        ecp_pair: "",
    },
    Vendored {
        display: "6-31G",
        names: &["631g"],
        parts: &[part!("6-31g.qbas", 1, 18), part!("6-31g-row4.qbas", 19, 36)],
        gaps: "",
        ecp_pair: "",
    },
    Vendored {
        display: "6-31G*",
        names: &["631g*", "631gd"],
        parts: &[
            part!("6-31g-d.qbas", 1, 18),
            part!("6-31g-d-row4.qbas", 19, 36),
        ],
        gaps: POPLE_POLARIZED_GAP,
        ecp_pair: "",
    },
    Vendored {
        display: "6-31G**",
        names: &["631g**", "631gdp"],
        parts: &[
            part!("6-31g-dp.qbas", 1, 18),
            part!("6-31g-dp-row4.qbas", 19, 36),
        ],
        gaps: POPLE_POLARIZED_GAP,
        ecp_pair: "",
    },
    // Triple-zeta Pople sets, three files each because the source changes
    // convention between periods: the Basis Set Exchange tags the Li-Ne, K-Ca
    // and Ga-Kr d shells spherical and the McLean-Chandler Na-Ar d shells
    // Cartesian, and a file records one convention. H and He have nothing
    // above p, so they sit in the spherical first file without changing it.
    Vendored {
        display: "6-311G**",
        names: &["6311g**", "6311gdp"],
        parts: &[
            part!("6-311g-dp.qbas", 1, 10),
            part!("6-311g-dp-row3.qbas", 11, 18),
            part!("6-311g-dp-row4.qbas", 19, 36),
        ],
        gaps: "Sc-Zn: the Basis Set Exchange publishes no 6-311G** for them \
               (data version 0, its only version)",
        ecp_pair: "",
    },
    Vendored {
        display: "6-311++G**",
        names: &["6311++g**", "6311++gdp"],
        parts: &[
            part!("6-311ppg-dp.qbas", 1, 10),
            part!("6-311ppg-dp-row3.qbas", 11, 18),
            part!("6-311ppg-dp-row4.qbas", 19, 20),
        ],
        gaps: "He, Sc-Kr: the Basis Set Exchange publishes no 6-311++G** for \
               them (data version 0, its only version)",
        ecp_pair: "",
    },
    // Spherical, correlation-consistent. The family CBS extrapolation needs.
    Vendored {
        display: "cc-pVDZ",
        names: &["ccpvdz"],
        parts: &[
            part!("cc-pvdz.qbas", 1, 18),
            part!("cc-pvdz-row4.qbas", 20, 36),
        ],
        gaps: CORRELATION_CONSISTENT_GAP,
        ecp_pair: "",
    },
    Vendored {
        display: "cc-pVTZ",
        names: &["ccpvtz"],
        parts: &[
            part!("cc-pvtz.qbas", 1, 18),
            part!("cc-pvtz-row4.qbas", 20, 36),
        ],
        gaps: CORRELATION_CONSISTENT_GAP,
        ecp_pair: "",
    },
    Vendored {
        display: "aug-cc-pVDZ",
        names: &["augccpvdz"],
        parts: &[
            part!("aug-cc-pvdz.qbas", 1, 18),
            part!("aug-cc-pvdz-row4.qbas", 21, 36),
        ],
        gaps: "K and Ca: the Basis Set Exchange (data version 1) publishes no \
               aug-cc-pVDZ for them",
        ecp_pair: "",
    },
    Vendored {
        display: "aug-cc-pVTZ",
        names: &["augccpvtz"],
        parts: &[
            part!("aug-cc-pvtz.qbas", 1, 18),
            part!("aug-cc-pvtz-row4.qbas", 21, 36),
        ],
        gaps: "K and Ca: the Basis Set Exchange (data version 1) publishes no \
               aug-cc-pVTZ for them",
        ecp_pair: "",
    },
    Vendored {
        display: "cc-pVQZ",
        names: &["ccpvqz"],
        parts: &[
            part!("cc-pvqz.qbas", 1, 18),
            part!("cc-pvqz-row4.qbas", 20, 36),
        ],
        gaps: CORRELATION_CONSISTENT_GAP,
        ecp_pair: "",
    },
    // Quintuple zeta, the fourth rung of the ladder: h functions on the heavy
    // atoms (l = 5), g on hydrogen. H-Ar only: the fourth period was not
    // retrieved.
    Vendored {
        display: "cc-pV5Z",
        names: &["ccpv5z"],
        parts: &[part!("cc-pv5z.qbas", 1, 18)],
        gaps: "K-Kr: cc-pV5Z was retrieved for H-Ar only",
        ecp_pair: "",
    },
    // An *auxiliary* set: fitted to expand products of cc-pVDZ functions, not
    // to describe orbitals. Requesting it as `method.basis` would run a
    // calculation in a basis nobody fitted for that. It lives in the same
    // registry all the same — one place knows basis names — and nothing in
    // this crate refuses it as an orbital basis: the registry resolves a name
    // to a file and does not know which role the caller wants it in.
    Vendored {
        display: "cc-pVDZ-RIFIT",
        names: &["ccpvdzrifit", "ccpvdzri"],
        parts: &[
            part!("cc-pvdz-rifit.qbas", 1, 18),
            part!("cc-pvdz-rifit-row4.qbas", 31, 36),
        ],
        gaps: "K-Zn: the Basis Set Exchange (data version 1) publishes no \
               cc-pVDZ-RIFIT for them",
        ecp_pair: "",
    },
    // The same family for the larger correlation-consistent sets, so a
    // density-fitted job in cc-pVTZ or cc-pVQZ has a correlation auxiliary
    // matched to its orbital basis rather than borrowing the double-zeta one.
    Vendored {
        display: "cc-pVTZ-RIFIT",
        names: &["ccpvtzrifit", "ccpvtzri"],
        parts: &[
            part!("cc-pvtz-rifit.qbas", 1, 18),
            part!("cc-pvtz-rifit-row4.qbas", 21, 36),
        ],
        gaps: "K and Ca: the Basis Set Exchange (data version 1) publishes no \
               cc-pVTZ-RIFIT for them",
        ecp_pair: "",
    },
    Vendored {
        display: "cc-pVQZ-RIFIT",
        names: &["ccpvqzrifit", "ccpvqzri"],
        parts: &[
            part!("cc-pvqz-rifit.qbas", 1, 18),
            part!("cc-pvqz-rifit-row4.qbas", 31, 36),
        ],
        gaps: "K and Ca: the Basis Set Exchange (data version 1) publishes no \
               cc-pVQZ-RIFIT for them; Sc-Zn: the published set reaches k \
               functions (l = 7), past the l = 6 ceiling of the .qbas format \
               and the integral engine",
        ecp_pair: "",
    },
    Vendored {
        display: "cc-pV5Z-RIFIT",
        names: &["ccpv5zrifit", "ccpv5zri"],
        parts: &[part!("cc-pv5z-rifit.qbas", 1, 18)],
        gaps: "K-Kr: cc-pV5Z-RIFIT was retrieved for H-Ar only",
        ecp_pair: "",
    },
    // The JK-fitting set: fitted to expand the products a Coulomb or exchange
    // build contracts, which the RIFIT set above is not. Universal in Weigend's
    // sense — one auxiliary set serving orbital bases up to quadruple zeta —
    // so it is the auxiliary basis every density-fitted Fock build here uses.
    Vendored {
        display: "def2-universal-JKFIT",
        names: &["def2universaljkfit", "def2jkfit", "universaljkfit", "jkfit"],
        parts: &[
            part!("def2-universal-jkfit.qbas", 1, 18),
            part!("def2-universal-jkfit-row4.qbas", 19, 36),
        ],
        gaps: "",
        ecp_pair: "",
    },
    // Weigend and Ahlrichs's Karlsruhe sets, spherical. All-electron through
    // krypton, which is what this registry holds; from rubidium on the
    // published basis is valence-only with a def2 ECP, and those elements live
    // in data/ecp beside their potentials, reachable only as a pair.
    Vendored {
        display: "def2-SVP",
        names: &["def2svp"],
        parts: &[part!("def2-svp.qbas", 1, 36)],
        gaps: "",
        ecp_pair: DEF2_ECP_PAIR,
    },
    Vendored {
        display: "def2-TZVP",
        names: &["def2tzvp"],
        parts: &[part!("def2-tzvp.qbas", 1, 36)],
        gaps: "",
        ecp_pair: DEF2_ECP_PAIR,
    },
    // The larger Karlsruhe sets, all-electron H-Kr only: their valence-only
    // Rb-Rn part was not retrieved, so no pair exists for them yet.
    Vendored {
        display: "def2-TZVPP",
        names: &["def2tzvpp"],
        parts: &[part!("def2-tzvpp.qbas", 1, 36)],
        gaps: "",
        ecp_pair: DEF2_UNPAIRED,
    },
    Vendored {
        display: "def2-QZVP",
        names: &["def2qzvp"],
        parts: &[part!("def2-qzvp.qbas", 1, 36)],
        gaps: "",
        ecp_pair: DEF2_UNPAIRED,
    },
];

/// Why def2 refuses rubidium onward here, and where it is instead.
const DEF2_ECP_PAIR: &str = "from Rb (Z = 37) the published def2 basis is \
    valence-only and pairs with the def2 effective core potential \
    (Stuttgart-Koeln); Rb-La and Hf-Rn are vendored as that pair in data/ecp \
    and are built only together, through \
    qemicore_basis::ecp_library::build with this basis name (in a job: method \
    ECP-RHF, ECP-UHF, ECP-ROHF, ECP-RKS or ECP-UKS: energy, analytic \
    gradient, Cartesian optimization, frequencies and properties; correlated \
    energies as method ECP-MP2, ECP-CCSD or ECP-CCSD(T), multireference ones \
    as ECP-CASCI, ECP-CASSCF, ECP-NEVPT2 or ECP-CASPT2). Ce-Lu are not \
    vendored: their def2 ECP has semilocal projectors through g (l = 4), past \
    the projector ceiling of the native ECP model";

/// Why def2-TZVPP and def2-QZVP stop at krypton.
const DEF2_UNPAIRED: &str = "from Rb (Z = 37) the published def2 basis is \
    valence-only and pairs with the def2 effective core potential \
    (Stuttgart-Koeln). This build vendors that valence part only for def2-SVP \
    and def2-TZVP (Rb-La and Hf-Rn, through qemicore_basis::ecp_library::build); \
    for def2-TZVPP and def2-QZVP it was not retrieved, so they stop at Kr";

/// Why 6-31G* and 6-31G** stop short on the first transition series.
const POPLE_POLARIZED_GAP: &str = "Sc-Zn: the Basis Set Exchange publishes \
    their polarized 6-31G with Cartesian d (6d) and spherical f (7f) shells \
    together, and a .qbas file records one convention, so vendoring it would mean \
    choosing one and changing the energy";

/// Why the correlation-consistent orbital sets skip potassium.
const CORRELATION_CONSISTENT_GAP: &str = "K: the Basis Set Exchange (data \
    version 1) publishes no all-electron correlation-consistent set for it";

/// Sets registered at run time by [`register_derived`], each under the name
/// its content determines.
static DERIVED: std::sync::RwLock<Vec<&'static Vendored>> = std::sync::RwLock::new(Vec::new());

/// Prefix of the name a derived set is registered under.
pub const DERIVED_PREFIX: &str = "adapted-";

/// Hex digits of the content hash in a derived set's name.
const DERIVED_DIGITS: usize = 16;

/// The name a derived set is known by: [`DERIVED_PREFIX`] and the first
/// sixteen hex digits of its content hash.
///
/// # Errors
/// What [`crate::loader::load_str`] refuses: a malformed file, or one whose
/// recorded hash is not the hash of its content.
pub fn derived_name(text: &str) -> Result<String> {
    let file = crate::loader::load_str("derived basis", text)?;
    Ok(format!(
        "{DERIVED_PREFIX}{}",
        &file.content_hash()?.to_hex()[..DERIVED_DIGITS]
    ))
}

/// Whether `name` is spelled as a derived set's name.
#[must_use]
pub fn is_derived_name(name: &str) -> bool {
    name.trim().to_ascii_lowercase().starts_with(DERIVED_PREFIX)
}

/// Make a derived set — a `.qbas` document that is not vendored, such as one
/// written by [`crate::auto::adapt`] — reachable through [`BasisSet::build`]
/// and the other lookups, and return the name it is reachable under.
///
/// The name is a function of the content ([`derived_name`]), so a name never
/// stands for two sets and [`BasisSet::build`] stays a function of its
/// arguments: registering is idempotent and nothing is ever replaced or
/// removed. The text is verified exactly as a vendored file is. It is kept
/// for the life of the process (a few kilobytes a set).
///
/// # Errors
/// As [`derived_name`].
pub fn register_derived(text: &str) -> Result<String> {
    let name = derived_name(text)?;
    let folded = normalize(&name);
    let mut derived = DERIVED.write().map_err(|_| QError::Internal {
        location: "qemicore_basis::library::register_derived".into(),
        message: "the derived-basis registry is poisoned".into(),
    })?;
    if derived.iter().any(|v| v.names.contains(&folded.as_str())) {
        return Ok(name);
    }
    let display: &'static str = Box::leak(name.clone().into_boxed_str());
    let folded: &'static str = Box::leak(folded.into_boxed_str());
    let names: &'static [&'static str] = Box::leak(vec![folded].into_boxed_slice());
    let part = Part {
        path: "derived basis",
        text: Box::leak(text.to_owned().into_boxed_str()),
        span: (1, 118),
    };
    let parts: &'static [Part] = Box::leak(vec![part].into_boxed_slice());
    derived.push(Box::leak(Box::new(Vendored {
        display,
        names,
        parts,
        gaps: "",
        ecp_pair: "",
    })));
    Ok(name)
}

/// The registry row for any accepted spelling.
fn lookup(name: &str) -> Result<&'static Vendored> {
    let normalized = normalize(name);
    if let Some(found) = VENDORED
        .iter()
        .find(|v| v.names.contains(&normalized.as_str()))
    {
        return Ok(found);
    }
    if is_derived_name(name) {
        let derived = DERIVED.read().map_err(|_| QError::Internal {
            location: "qemicore_basis::library::lookup".into(),
            message: "the derived-basis registry is poisoned".into(),
        })?;
        return derived
            .iter()
            .copied()
            .find(|v| v.names.contains(&normalized.as_str()))
            .ok_or_else(|| QError::Unsupported {
                what: format!("derived basis set {name:?}"),
                hint: Some(
                    "a derived set is defined by its text: give the `.qbas` document it \
                     names as method.basis_definition (the name is the content hash of \
                     that document)"
                        .into(),
                ),
            });
    }
    VENDORED
        .iter()
        .find(|v| v.names.contains(&normalized.as_str()))
        .ok_or_else(|| QError::Unsupported {
            what: format!("basis set {name:?}"),
            hint: Some(format!(
                "this build vendors {}. Basis sets are vendored, not \
                 downloaded: see data/basis/manifest.toml for how to add one",
                available_bases().join(", ")
            )),
        })
}

/// `[1, 2, ..., 18, 20, ...]` as `H-Ar, Ca-Kr`, for messages.
pub(crate) fn show_elements(zs: &[u32]) -> String {
    let name =
        |z: u32| qemicore_mol::element::symbol(z).map_or_else(|_| format!("Z={z}"), str::to_string);
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &z in zs {
        match runs.last_mut() {
            Some((_, hi)) if *hi + 1 == z => *hi = z,
            _ => runs.push((z, z)),
        }
    }
    runs.iter()
        .map(|&(lo, hi)| {
            if lo == hi {
                name(lo)
            } else {
                format!("{}-{}", name(lo), name(hi))
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Fold a user's spelling to the form [`Vendored::names`] is written in.
///
/// Case, hyphens, underscores, spaces, parentheses and commas all vary between
/// publications and input decks for the same basis set, so they are removed.
/// `*` is **kept**: it is the only thing distinguishing `6-31G` from `6-31G*`,
/// and folding it away would silently give a user polarization functions they
/// did not ask for — or take away ones they did.
fn normalize(name: &str) -> String {
    name.trim()
        .to_ascii_lowercase()
        .replace(['-', '_', ' ', '(', ')', ','], "")
}

/// Every basis set this build vendors, by published name.
///
/// What help text and error messages should show. For the folded spellings that
/// actually match, see [`accepted_spellings`].
#[must_use]
pub fn available_bases() -> Vec<&'static str> {
    VENDORED.iter().map(|v| v.display).collect()
}

/// The display name a basis is vendored under, for any of its accepted
/// spellings.
///
/// `"def2jkfit"`, `"def2-universal-jkfit"` and `"JKFIT"` all resolve to
/// `"def2-universal-JKFIT"`. This is what a caller records when the *name* of a
/// basis becomes part of an identity: two spellings of one set must hash alike.
///
/// # Errors
/// Returns [`QError::Unsupported`] for a name this build does not vendor, with
/// the same hint [`BasisSet::build`] gives.
pub fn canonical_name(name: &str) -> Result<&'static str> {
    lookup(name).map(|v| v.display)
}

/// Every element a vendored basis set covers, ascending, across all its files.
///
/// Read from the verified files rather than from `data/basis/manifest.toml`:
/// the manifest is the human index, and a test holds it to these answers.
///
/// # Errors
/// [`QError::Unsupported`] for a name this build does not vendor, and
/// [`QError::InvalidInput`] if a vendored file fails verification.
pub fn covered_elements(name: &str) -> Result<Vec<u32>> {
    family_coverage(lookup(name)?)
}

fn family_coverage(entry: &Vendored) -> Result<Vec<u32>> {
    let mut zs = Vec::new();
    for part in entry.parts {
        zs.extend(crate::loader::load_str(part.path, part.text)?.covered_elements());
    }
    zs.sort_unstable();
    Ok(zs)
}

/// Every verified file of a vendored family, in part order.
///
/// For [`crate::ecp_library`], whose def2 pairs take their all-electron
/// H-Kr orbitals from this registry rather than from a second copy.
pub(crate) fn family_files(name: &str) -> Result<Vec<crate::format::BasisFile>> {
    lookup(name)?
        .parts
        .iter()
        .map(|part| crate::loader::load_str(part.path, part.text))
        .collect()
}

/// Every folded spelling that resolves to a basis set.
///
/// Exposed for tests that want to prove each one reaches a file; a user should
/// never see these, which is what [`available_bases`] is for.
#[must_use]
pub fn accepted_spellings() -> Vec<&'static str> {
    VENDORED
        .iter()
        .flat_map(|v| v.names.iter().copied())
        .collect()
}

/// Every vendored file as `(path, contents)`, for the gates that check them.
///
/// Exposed so [`crate::loader`]'s tests iterate the real registry rather than a
/// hand-maintained second list — the two would drift, and the drift would be
/// invisible in exactly the direction that matters: a new basis added to the
/// registry and never checked.
#[must_use]
pub fn vendored_files() -> Vec<(&'static str, &'static str)> {
    VENDORED
        .iter()
        .flat_map(|v| v.parts.iter().map(|p| (p.path, p.text)))
        .collect()
}

/// The refusal for an element no file of `entry` covers.
///
/// Names what *is* covered and, when the element falls in a documented gap,
/// why — never a substitution, never a skipped atom.
fn uncovered(entry: &Vendored, z: u32) -> QError {
    let covered = family_coverage(entry).unwrap_or_default();
    let why = if z > 36 && !entry.ecp_pair.is_empty() {
        format!(" Not here: {}.", entry.ecp_pair)
    } else if z > 36 {
        " No file of this family reaches past Kr (Z = 36).".to_string()
    } else if entry.gaps.is_empty() {
        String::new()
    } else {
        format!(" Not vendored through Kr: {}.", entry.gaps)
    };
    QError::Unsupported {
        what: format!("element Z = {z} in basis {:?}", entry.display),
        hint: Some(format!(
            "this build vendors {} for {}.{why} Extend it from the upstream \
             source rather than substituting a nearby element or basis",
            entry.display,
            show_elements(&covered)
        )),
    }
}

impl BasisSet {
    /// Conservative simultaneous logical-buffer peak of [`Self::build`].
    ///
    /// Covers the complete embedded table's parse, content-hash projection and
    /// canonical JSON tree, plus instantiation for `atoms` centres. Numerical
    /// data, normalization and hash verification are unchanged. Caller inputs
    /// and storage retained after construction are additional. This is a quote,
    /// not a reservation, allocator measurement or process-RSS bound.
    ///
    /// # Errors
    /// Refuses names longer than 256 bytes, unsupported names, zero centres,
    /// size overflow and cancellation. No file or external service is accessed.
    pub fn build_workspace_bytes(
        ctx: &qemicore_common::ctx::Ctx,
        name: &str,
        atoms: usize,
    ) -> Result<u64> {
        workspace::bytes(ctx, name, atoms)
    }

    /// Build a basis for `mol`.
    ///
    /// The file is parsed and its content hash verified on every call rather
    /// than cached. The cost is a parse and a blake3 of a few kilobytes against
    /// an SCF, which is not measurable; what it buys is that this function stays
    /// a pure function of its arguments, with no cache to invalidate and no
    /// shared state for a job to observe.
    ///
    /// # Errors
    /// Returns [`QError::Unsupported`] for an unknown basis name, for an element
    /// the file does not cover, or for a basis this build cannot yet evaluate —
    /// never a silent substitution. Returns [`QError::InvalidInput`] if a
    /// vendored file fails verification, which means the repository is corrupt.
    pub fn build(name: &str, mol: &Molecule) -> Result<Self> {
        let entry = lookup(name)?;
        // Parse only the files whose span can hold one of the molecule's
        // elements. Every file parsed is verified in full first, as before.
        let mut files = Vec::new();
        for part in entry.parts {
            let (lo, hi) = part.span;
            if mol.atoms.iter().any(|a| (lo..=hi).contains(&a.z)) {
                files.push(crate::loader::load_str(part.path, part.text)?);
            }
        }

        let mut shells = Vec::new();
        for (atom_index, atom) in mol.atoms.iter().enumerate() {
            let (file, block) = files
                .iter()
                .find_map(|f| f.element(atom.z).map(|b| (f, b)))
                .ok_or_else(|| uncovered(entry, atom.z))?;
            file.append_shells(block, atom_index, atom.position, &mut shells)?;
        }
        Ok(Self {
            shells,
            // Every file of a family carries the family's published name, which
            // a test pins; the first loaded one speaks for all.
            // A derived set is known by the name its content determines:
            // that is the name the rest of the engine can look it up by.
            name: if is_derived_name(entry.display) {
                entry.display.to_string()
            } else {
                files
                    .first()
                    .map_or_else(|| entry.display.to_string(), |f| f.name.clone())
            },
        })
    }

    /// Total number of basis functions.
    #[must_use]
    pub fn n_functions(&self) -> usize {
        self.shells.iter().map(Shell::size).sum()
    }

    /// Number of shells.
    #[must_use]
    pub fn n_shells(&self) -> usize {
        self.shells.len()
    }

    /// Index of the first basis function of each shell.
    #[must_use]
    pub fn shell_offsets(&self) -> Vec<usize> {
        let mut offsets = Vec::with_capacity(self.shells.len());
        let mut acc = 0;
        for shell in &self.shells {
            offsets.push(acc);
            acc += shell.size();
        }
        offsets
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::Harmonic;
    use qemicore_mol::{Atom, Point};

    fn h2() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, 1.4)).expect("H"),
            ],
            0,
            1,
        )
        .expect("h2")
    }

    #[test]
    fn h2_sto3g_has_two_functions() {
        let basis = BasisSet::build("STO-3G", &h2()).expect("basis");
        assert_eq!(basis.n_functions(), 2);
        assert_eq!(basis.n_shells(), 2);
        assert_eq!(basis.shell_offsets(), vec![0, 1]);
    }

    #[test]
    fn name_spelling_is_forgiving() {
        for spelling in ["STO-3G", "sto3g", "STO_3G", " sto-3g "] {
            BasisSet::build(spelling, &h2()).unwrap_or_else(|e| panic!("{spelling}: {e}"));
        }
    }

    #[test]
    fn shells_follow_atom_order() {
        let basis = BasisSet::build("STO-3G", &h2()).expect("basis");
        assert_eq!(basis.shells[0].atom, 0);
        assert_eq!(basis.shells[1].atom, 1);
        assert!((basis.shells[1].center.z - 1.4).abs() < 1e-12);
    }

    #[test]
    fn unknown_basis_fails_loudly() {
        let err = BasisSet::build("def2-QZVPP", &h2()).expect_err("must reject");
        assert_eq!(err.code(), "UNSUPPORTED");
    }

    fn atom(symbol: &str, multiplicity: u32) -> Molecule {
        Molecule::new(
            vec![Atom::new(symbol, Point::bohr(0.0, 0.0, 0.0)).expect("known element")],
            0,
            multiplicity,
        )
        .expect("valid atom")
    }

    /// Where the boundary now sits, and which layer refuses at it.
    ///
    /// The element table reaches radon, so an element past it (francium) is
    /// refused at the *element* layer before a basis is consulted. Below it the
    /// basis-level guard is the normal state: every all-electron family stops
    /// at krypton or earlier, and says so, while def2 names the paired route
    /// its heavier elements take instead.
    #[test]
    fn elements_beyond_the_tables_fail_loudly() {
        let err = Atom::new("Fr", Point::bohr(0.0, 0.0, 0.0))
            .expect_err("francium is outside the element table and must be refused");
        assert_eq!(err.code(), "INVALID_INPUT");

        // Potassium is a supported element in a vendored basis.
        let potassium = atom("K", 2);
        let basis = BasisSet::build("STO-3G", &potassium).expect("K is vendored in STO-3G");
        assert_eq!(basis.n_functions(), 13, "K/STO-3G: 1s 2sp 3sp 4sp");
        assert_eq!(basis.name, "STO-3G");

        // ...but not in cc-pVDZ, which BSE does not publish for it. The refusal
        // names the coverage and the reason.
        let err = BasisSet::build("cc-pVDZ", &potassium).expect_err("no cc-pVDZ for K");
        assert_eq!(err.code(), "UNSUPPORTED");
        let text = err.to_string();
        assert!(text.contains("Z = 19"), "{text}");
        assert!(text.contains("H-Ar, Ca-Kr"), "{text}");
        assert!(text.contains("publishes no"), "{text}");

        // Rubidium is an element now, and no all-electron family reaches it.
        let rubidium = atom("Rb", 2);
        let text = BasisSet::build("STO-3G", &rubidium)
            .expect_err("no STO-3G past Kr")
            .to_string();
        assert!(
            text.contains("Z = 37") && text.contains("past Kr"),
            "{text}"
        );

        // And an unknown basis is still refused at the basis layer.
        assert_eq!(
            BasisSet::build("nonesuch-TZVP", &potassium)
                .expect_err("unknown basis")
                .code(),
            "UNSUPPORTED"
        );
    }

    /// def2 from rubidium on is a valence basis with a potential: the
    /// all-electron registry refuses it and says where the pair is, rather
    /// than reporting data it holds as missing.
    #[test]
    fn def2_beyond_krypton_is_refused_here_and_pointed_at_its_pair() {
        for name in ["def2-SVP", "def2-TZVP"] {
            for (symbol, multiplicity) in [("Rb", 2), ("I", 2), ("Au", 2), ("Ce", 1)] {
                let err = BasisSet::build(name, &atom(symbol, multiplicity))
                    .expect_err("valence-only def2 must not build all-electron");
                assert_eq!(err.code(), "UNSUPPORTED");
                let text = err.to_string();
                assert!(text.contains("ecp_library::build"), "{text}");
                assert!(text.contains("Ce-Lu"), "{text}");
                assert!(text.contains("H-Kr"), "{text}");
            }
            // Krypton is all-electron def2 and builds here.
            let krypton = BasisSet::build(name, &atom("Kr", 1)).expect("Kr all-electron def2");
            assert!(krypton.shells.iter().all(|s| s.pure), "def2 is spherical");
        }
    }

    /// def2-TZVPP and def2-QZVP were retrieved for H-Kr only: past krypton
    /// the refusal says the valence part was not retrieved and names the
    /// families that are paired, rather than pointing at a pair that does not
    /// exist for them.
    #[test]
    fn unpaired_def2_families_stop_at_krypton_and_say_why() {
        for name in ["def2-TZVPP", "def2-QZVP"] {
            let text = BasisSet::build(name, &atom("Rb", 2))
                .expect_err("no Rb-Rn part vendored")
                .to_string();
            assert!(text.contains("Z = 37"), "{text}");
            assert!(text.contains("not retrieved"), "{text}");
            assert!(text.contains("def2-SVP and def2-TZVP"), "{text}");
            assert!(text.contains("H-Kr"), "{text}");
            let krypton = BasisSet::build(name, &atom("Kr", 1)).expect("Kr all-electron");
            assert!(krypton.shells.iter().all(|s| s.pure), "{name} is spherical");
        }
    }

    /// The 6-311 sets change convention between periods, and each element
    /// keeps its own: spherical d on O and Br, Cartesian d on S.
    #[test]
    fn triple_zeta_pople_sets_keep_each_periods_convention() {
        for name in ["6-311G**", "6-311++G**"] {
            let oxygen = BasisSet::build(name, &atom("O", 3)).expect("O");
            let d = oxygen.shells.iter().find(|s| s.l == 2).expect("O d");
            assert!(d.pure, "{name}: Li-Ne d shells are published spherical");
            let sulfur = BasisSet::build(name, &atom("S", 3)).expect("S");
            let d = sulfur.shells.iter().find(|s| s.l == 2).expect("S d");
            assert!(!d.pure, "{name}: Na-Ar d shells are published Cartesian");
            assert_eq!(d.size(), 6);
        }
        let bromine = BasisSet::build("6-311G**", &atom("Br", 2)).expect("Br");
        assert!(bromine.shells.iter().all(|s| s.pure));
        let text = BasisSet::build("6-311++G**", &atom("He", 1))
            .expect_err("no He in BSE")
            .to_string();
        assert!(text.contains("publishes no 6-311++G**"), "{text}");
    }

    /// Every family's coverage, pinned: what reaches krypton, and what stops
    /// short and why. A re-vendoring that silently gained or lost an element
    /// fails here, and each gap must be named in the refusal text.
    #[test]
    fn every_family_covers_what_the_basis_set_exchange_publishes_through_krypton() {
        let span = |lo: u32, hi: u32| (lo..=hi).collect::<Vec<u32>>();
        let join = |a: Vec<u32>, b: Vec<u32>| [a, b].concat();
        let h_kr = span(1, 36);
        let expected: Vec<(&str, Vec<u32>)> = vec![
            ("STO-3G", h_kr.clone()),
            ("3-21G", h_kr.clone()),
            ("6-31G", h_kr.clone()),
            ("6-31G*", join(span(1, 20), span(31, 36))),
            ("6-31G**", join(span(1, 20), span(31, 36))),
            ("6-311G**", join(span(1, 20), span(31, 36))),
            ("6-311++G**", join(vec![1], span(3, 20))),
            ("cc-pVDZ", join(span(1, 18), span(20, 36))),
            ("cc-pVTZ", join(span(1, 18), span(20, 36))),
            ("aug-cc-pVDZ", join(span(1, 18), span(21, 36))),
            ("aug-cc-pVTZ", join(span(1, 18), span(21, 36))),
            ("cc-pVQZ", join(span(1, 18), span(20, 36))),
            ("cc-pV5Z", span(1, 18)),
            ("cc-pVDZ-RIFIT", join(span(1, 18), span(31, 36))),
            ("cc-pVTZ-RIFIT", join(span(1, 18), span(21, 36))),
            ("cc-pVQZ-RIFIT", join(span(1, 18), span(31, 36))),
            ("cc-pV5Z-RIFIT", span(1, 18)),
            ("def2-universal-JKFIT", h_kr.clone()),
            ("def2-SVP", h_kr.clone()),
            ("def2-TZVP", h_kr.clone()),
            ("def2-TZVPP", h_kr.clone()),
            ("def2-QZVP", h_kr.clone()),
        ];
        assert_eq!(
            available_bases(),
            expected.iter().map(|(n, _)| *n).collect::<Vec<_>>(),
            "the table above must name every vendored family"
        );
        for (name, zs) in &expected {
            assert_eq!(&covered_elements(name).expect(name), zs, "{name}");
            let entry = lookup(name).expect(name);
            // A family is complete through Kr exactly when it documents no gap.
            assert_eq!(entry.gaps.is_empty(), zs == &h_kr, "{name}: gaps text");
            // Gap text is `<elements>: <reason>; <elements>: <reason>` (no `;`
            // inside a reason), with
            // elements as symbols or symbol ranges; it must name exactly the
            // elements missing through Kr.
            let mut named: Vec<u32> = Vec::new();
            for clause in entry.gaps.split(';').filter(|c| !c.trim().is_empty()) {
                let head = clause.split(':').next().expect("clause");
                for token in head
                    .split([',', ' '])
                    .filter(|t| !t.is_empty() && *t != "and")
                {
                    let z = |s: &str| qemicore_mol::element::atomic_number(s).expect(s);
                    let (lo, hi) = token
                        .split_once('-')
                        .map_or_else(|| (z(token), z(token)), |(a, b)| (z(a), z(b)));
                    named.extend(lo..=hi);
                }
            }
            named.sort_unstable();
            let missing: Vec<u32> = h_kr.iter().copied().filter(|z| !zs.contains(z)).collect();
            assert_eq!(named, missing, "{name}: gap text names the wrong elements");
            for z in missing {
                let text = uncovered(entry, z).to_string();
                assert!(text.contains(&format!("Z = {z}")), "{text}");
                assert!(text.contains(entry.gaps), "{text}");
            }
        }
    }

    /// The parts of a family are one basis set split by retrieval: the same
    /// published name in every file, no element in two files, and each span
    /// exactly its file's first and last element (a span is a parse filter, so
    /// one that excluded a covered element would hide it).
    #[test]
    fn family_parts_are_disjoint_and_spans_are_exact() {
        for entry in VENDORED {
            let mut seen: Vec<u32> = Vec::new();
            for part in entry.parts {
                let file = crate::loader::load_str(part.path, part.text).expect(part.path);
                assert_eq!(file.name, entry.display, "{}: published name", part.path);
                let zs = file.covered_elements();
                assert_eq!(
                    (zs[0], zs[zs.len() - 1]),
                    part.span,
                    "{}: span must be the file's first and last element",
                    part.path
                );
                for z in &zs {
                    assert!(!seen.contains(z), "{}: Z = {z} in two files", part.path);
                }
                seen.extend(zs);
            }
            let mut sorted = seen.clone();
            sorted.sort_unstable();
            assert_eq!(seen, sorted, "{}: parts must ascend", entry.display);
        }
    }

    /// Spot checks of fourth-period data against two independent sources.
    ///
    /// The exponents below were compared, before vendoring, against the Basis
    /// Set Exchange JSON export the files were converted from and against the
    /// basis files bundled with PySCF 2.13 (`cc-pvdz.dat` for Fe;
    /// `pople-basis/6-31Gs.dat` for Kr, whose PySCF `6-31G.dat` stops at Zn).
    /// All exponents of Fe/cc-pVDZ and Kr/6-31G* agree bitwise; the values are
    /// copied from those files, not typed from memory.
    #[test]
    fn fourth_period_spot_checks_match_the_published_shells() {
        // Fe cc-pVDZ: [6s5p3d1f], spherical: 6 + 15 + 15 + 7 functions.
        let iron = BasisSet::build("cc-pVDZ", &atom("Fe", 5)).expect("Fe cc-pVDZ");
        let ls: Vec<u32> = iron.shells.iter().map(|s| s.l).collect();
        assert_eq!(ls, [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 3]);
        assert_eq!(iron.n_functions(), 43);
        assert!(iron.shells.iter().all(|s| s.pure), "cc-pVDZ is spherical");
        assert_eq!(iron.shells[0].n_primitives(), 20);
        assert_eq!(
            iron.shells[0].exponents[0].to_bits(),
            4_316_265.0_f64.to_bits()
        );

        // Kr 6-31G: [5s4p2d], Cartesian: 5 + 12 + 12 functions.
        let krypton = BasisSet::build("6-31G", &atom("Kr", 1)).expect("Kr 6-31G");
        let ls: Vec<u32> = krypton.shells.iter().map(|s| s.l).collect();
        assert_eq!(ls, [0, 0, 1, 0, 1, 0, 1, 0, 1, 2, 2]);
        assert_eq!(krypton.n_functions(), 29);
        assert!(krypton.shells.iter().all(|s| !s.pure), "6-31G is Cartesian");
        assert_eq!(
            krypton.shells[0].exponents[0].to_bits(),
            120_552.4_f64.to_bits()
        );

        // STO-3G's transition-metal d shells are spherical in the source, and
        // its H-Ar file has nothing above p: one molecule may draw on both.
        let iron_hydride = Molecule::new(
            vec![
                Atom::new("Fe", Point::bohr(0.0, 0.0, 0.0)).expect("Fe"),
                Atom::new("H", Point::bohr(0.0, 0.0, 3.0)).expect("H"),
            ],
            0,
            4,
        )
        .expect("FeH quartet");
        let feh = BasisSet::build("STO-3G", &iron_hydride).expect("FeH STO-3G");
        let d = feh.shells.iter().find(|s| s.l == 2).expect("Fe 3d");
        assert!(d.pure, "STO-3G Fe 3d is published spherical");
        assert_eq!(
            feh.n_functions(),
            1 + 4 + 4 + 4 + 5 + 1,
            "Fe 1s 2sp 3sp 4sp 3d, H 1s"
        );
        assert_eq!(feh.shells.last().map(|s| s.atom), Some(1), "atom order");
    }

    /// The two documented refusals that are about the format, not about BSE.
    #[test]
    fn transition_metals_the_format_cannot_carry_are_refused_with_the_reason() {
        let iron = atom("Fe", 5);
        let text = BasisSet::build("6-31G*", &iron)
            .expect_err("6d with 7f is not representable")
            .to_string();
        assert!(text.contains("7f"), "{text}");
        let text = BasisSet::build("cc-pVQZ-RIFIT", &iron)
            .expect_err("k functions exceed l = 6")
            .to_string();
        assert!(text.contains("l = 7"), "{text}");
        // ...while the same atom builds in the sets that can carry it.
        for name in ["STO-3G", "6-31G", "cc-pVTZ-RIFIT", "def2-universal-JKFIT"] {
            BasisSet::build(name, &iron).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }

    /// A light-element job parses only the light-element file: the fourth-
    /// period data is neither loaded nor able to change a first-row result.
    #[test]
    fn light_molecules_are_built_from_the_light_element_file_alone() {
        let h2 = h2();
        for entry in VENDORED {
            let from_family = BasisSet::build(entry.display, &h2).expect(entry.display);
            let first = &entry.parts[0];
            let alone = crate::loader::load_str(first.path, first.text)
                .expect("verifies")
                .instantiate(&h2)
                .expect("H is in the first file");
            assert_eq!(from_family.shells, alone.shells, "{}", entry.display);
            assert_eq!(from_family.name, alone.name);
        }
    }

    /// **The `harmonic` key changes the answer, which is why the file carries it.**
    ///
    /// This used to assert that a spherical basis was *refused*; the
    /// Cartesian-to-pure transformation replaced the refusal, so the test
    /// becomes the demonstration the refusal was standing in for.
    ///
    /// 6-31G\* is the right subject because it has a `d` shell. Relabelling it
    /// spherical changes nothing about its numbers — the exponents and
    /// contraction coefficients are byte-identical — and changes carbon from
    /// fifteen basis functions to fourteen. That is the whole argument for the
    /// key in one comparison: the data cannot tell you which convention it was
    /// fitted for, and getting it wrong silently changes the size of the space
    /// the SCF minimizes over.
    #[test]
    fn the_harmonic_key_decides_how_many_functions_a_shell_has() {
        let carbon = Molecule::new(
            vec![Atom::new("C", Point::bohr(0.0, 0.0, 0.0)).expect("C")],
            0,
            3,
        )
        .expect("carbon");

        let cartesian = crate::loader::load_str(
            "data/basis/6-31g-d.qbas",
            include_str!("../../../data/basis/6-31g-d.qbas"),
        )
        .expect("verifies");
        assert_eq!(
            cartesian.harmonic,
            Harmonic::Cartesian,
            "6-31G* is a 6d set"
        );

        // The same document, relabelled and re-stamped so the only difference is
        // the convention rather than a hash mismatch.
        let mut spherical = cartesian.clone();
        spherical.harmonic = Harmonic::Spherical;
        spherical.provenance.recorded_hash = spherical.stamp().expect("stamp");
        spherical.verify("<relabelled>").expect("self-consistent");

        assert_eq!(
            cartesian.elements, spherical.elements,
            "relabelling must not touch a single number"
        );
        assert_ne!(
            cartesian.content_hash().expect("hash"),
            spherical.content_hash().expect("hash"),
            "the convention is part of the file's identity"
        );

        let as_cartesian = cartesian.instantiate(&carbon).expect("instantiate");
        let as_spherical = spherical.instantiate(&carbon).expect("instantiate");
        assert_eq!(as_cartesian.n_functions(), 15, "6d carbon");
        assert_eq!(as_spherical.n_functions(), 14, "5d carbon");

        // Same shells, same exponents — only the count of functions differs.
        assert_eq!(as_cartesian.n_shells(), as_spherical.n_shells());
        for (a, b) in as_cartesian.shells.iter().zip(&as_spherical.shells) {
            assert_eq!(a.exponents, b.exponents, "the data must be identical");
            assert_eq!(a.l, b.l);
            assert!(!a.pure, "the Cartesian file's shells must all be Cartesian");
            // Every shell of a spherical file is marked pure, including s and p
            // where the distinction is empty — `size()` and `transform()` both
            // reduce to the Cartesian answer below l = 2. Marking them anyway
            // keeps the flag a statement about the *file* rather than a
            // per-shell inference.
            assert!(b.pure, "the spherical file's shells must all be pure");
        }
    }

    /// Second-row elements bring p shells, so the function count jumps from
    /// 1-per-atom to 5 (1s, 2s, 2p x3). Getting this wrong misindexes every
    /// matrix downstream.
    #[test]
    fn second_row_elements_have_five_functions() {
        for symbol in ["Li", "Be", "B", "C", "N", "O", "F", "Ne"] {
            let mol = Molecule::new(
                vec![Atom::new(symbol, Point::bohr(0.0, 0.0, 0.0)).expect("atom")],
                0,
                1,
            );
            // Odd-electron atoms cannot be singlets; only parity-valid ones build.
            let Ok(mol) = mol else { continue };
            let basis = BasisSet::build("STO-3G", &mol).expect("basis");
            assert_eq!(basis.n_functions(), 5, "{symbol}");
            assert_eq!(basis.n_shells(), 3, "{symbol}: 1s, 2s, 2p");
            assert_eq!(basis.shells[2].l, 1, "{symbol}: third shell must be p");
        }
    }

    /// Water is the canonical polyatomic: O contributes 5 functions and each H
    /// one, so 7 in total, with the p shell last on oxygen.
    #[test]
    fn water_has_seven_functions_in_atom_order() {
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.4, 1.1)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.4, 1.1)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        assert_eq!(basis.n_functions(), 7);
        assert_eq!(basis.shell_offsets(), vec![0, 1, 2, 5, 6]);
        assert_eq!(basis.shells[0].atom, 0);
        assert_eq!(basis.shells[3].atom, 1, "shells follow atom order");
    }

    /// The 2s contraction has a negative leading coefficient — the radial node
    /// of the Slater 2s. A normalization routine that assumed positivity would
    /// mangle every second-row element, so the sign is pinned here.
    #[test]
    fn the_second_row_2s_contraction_has_a_node() {
        let mol = Molecule::new(
            vec![Atom::new("C", Point::bohr(0.0, 0.0, 0.0)).expect("C")],
            0,
            1,
        )
        .expect("carbon");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let two_s = &basis.shells[1];
        assert_eq!(two_s.l, 0);
        assert!(
            two_s.coefficients[0] < 0.0,
            "2s leading coefficient must be negative, got {}",
            two_s.coefficients[0]
        );
    }
}
