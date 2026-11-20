//! Named double-hybrid functionals, as data.
//!
//! ```text
//! E = E_1e+J + c_X E_x^exact + (1 − c_X) E_x^DFT + c_C E_c^DFT
//!     + c_O E_2^OS + c_S E_2^SS + E_disp(s6, s8, a1, a2, s9)
//! ```
//!
//! A double hybrid is three steps: a Kohn–Sham calculation with a global
//! hybrid whose semilocal correlation is scaled by `c_C`; a second-order
//! perturbative correlation energy on those orbitals, its opposite-spin and
//! same-spin parts scaled by `c_O` and `c_S`; and a dispersion correction
//! with its own `s6`. Nothing here runs any of them. A [`DoubleHybrid`]
//! holds the published coefficients and hands each step what it needs:
//! [`DoubleHybrid::mixture`] for the self-consistent step,
//! [`DoubleHybrid::mp2_scaling`] for the perturbative one and
//! [`DoubleHybrid::dispersion`] ([`DispersionTerm::parameters`]) for the
//! correction.
//!
//! All definitions here use the same `c_X` and `c_C` in the orbital step as
//! in the final energy (the original Grimme and DSD convention, not the
//! "xDSD" one with full semilocal correlation in the orbitals).
//!
//! # A name is one parameter set
//!
//! The refitted functionals of Santra, Sylvetsky and Martin exist once per
//! dispersion model: revDSD-PBEP86-D3(BJ) and revDSD-PBEP86-D4 differ in
//! `c_C`, `c_O` and `c_S`, not only in the damping row. The dispersion model
//! is therefore part of the name, and the damping parameters are part of
//! the definition rather than looked up from the functional's name; a test
//! holds them to the vendored rows of [`crate::dispersion::data`], which
//! were extracted independently from the simple-dftd3 and dftd4 files.
//!
//! # Sources
//!
//! - revDSD/revDOD and the 2013 DSD parameters: G. Santra, N. Sylvetsky and
//!   J. M. L. Martin, J. Phys. Chem. A 123, 5129 (2019), Tables 3 and 4
//!   (read from the Europe PMC full text of PMC9479158 on 2026-11-15).
//!   Table 3 restates the original DSD-BLYP-D3(BJ) and DSD-PBEP86-D3(BJ)
//!   parameters of S. Kozuch and J. M. L. Martin, J. Comput. Chem. 34, 2327
//!   (2013); that paper itself was not opened.
//! - B2PLYP: S. Grimme, J. Chem. Phys. 124, 034108 (2006), `a_x = 0.53`,
//!   `c = 0.27`, as restated by K. Sharkas, J. Toulouse and A. Savin,
//!   J. Chem. Phys. 134, 064113 (2011) (arXiv:1012.5823, read 2026-11-15);
//!   the 2006 paper itself was not opened.
//! - Damping rows: the simple-dftd3 v1.6.0 and dftd4 v4.3.0 parameter files
//!   (`data/dispersion/`).
//! - P86 on PZ81 as the pairing of the published revDSD-PBEP86 parameters:
//!   N. Mehta, G. Santra and J. M. L. Martin, arXiv:2211.03105v2 (read
//!   2026-11-15): "the published parameters were obtained using the
//!   Perdew-Zunger LDA correlation which is the default in Q-Chem (used for
//!   most of that paper) as well as Gaussian"; ORCA defaults to PW92 and
//!   MOLPRO to VWN5 under P86, and parameters refitted for VWN5 differ
//!   slightly.

use qemicore_common::{QError, Result};

use super::mixture::Mixture;
use crate::dispersion::d3::{DampingOverride, Parameters};
use crate::dispersion::d4;

/// Which dispersion model a definition's damping parameters belong to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispersionModel {
    /// DFT-D3 with Becke–Johnson damping ([`crate::dispersion::d3`]).
    D3Bj,
    /// DFT-D4 ([`crate::dispersion::d4`]).
    D4,
}

/// The dispersion correction that is part of a double-hybrid definition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DispersionTerm {
    /// The model the parameters were fitted for.
    pub model: DispersionModel,
    /// `C₆` scale.
    pub s6: f64,
    /// `C₈` scale.
    pub s8: f64,
    /// Rational damping `a1` (dimensionless).
    pub a1: f64,
    /// Rational damping `a2` (Bohr).
    pub a2: f64,
    /// Three-body scale: `0` for the D3(BJ) fits (two-body corrections),
    /// `1` for the D4 fits (dftd4 lists them under `bj-eeq-atm`).
    pub s9: f64,
    /// The key of the same row in the vendored extended table of the model.
    pub vendored_key: &'static str,
}

impl DispersionTerm {
    /// The parameters as a complete explicit override.
    #[must_use]
    pub const fn damping(&self) -> DampingOverride {
        DampingOverride::complete(self.s6, self.s8, self.a1, self.a2, self.s9)
    }

    /// The parameters in the form [`crate::dispersion::d3::run`] or
    /// [`crate::dispersion::d4::run`] takes, according to [`Self::model`].
    ///
    /// # Errors
    /// [`QError::Internal`] if an embedded damping table is damaged (the
    /// model's `alp` is read from it).
    pub fn parameters(&self) -> Result<Parameters> {
        let damping = self.damping();
        match self.model {
            DispersionModel::D3Bj => Parameters::resolve(None, &damping),
            DispersionModel::D4 => d4::resolve_parameters(None, &damping),
        }
    }
}

/// One named double-hybrid functional.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DoubleHybrid {
    /// The canonical name, dispersion model included where the definition
    /// has one.
    pub name: &'static str,
    /// Fraction of exact exchange, `c_X`, in the orbital step and the energy.
    pub exact_exchange: f64,
    /// Semilocal exchange: `(1 − c_X, mixture component)`.
    pub exchange: (f64, &'static str),
    /// Semilocal correlation: `(c_C, mixture component)`.
    pub correlation: (f64, &'static str),
    /// Scale of the opposite-spin second-order correlation energy, `c_O`.
    pub opposite_spin: f64,
    /// Scale of the same-spin second-order correlation energy, `c_S`; zero
    /// for the opposite-spin-only (DOD) functionals.
    pub same_spin: f64,
    /// The dispersion correction of the definition; `None` for a functional
    /// defined without one.
    pub dispersion: Option<DispersionTerm>,
    /// What the published parameters assume: basis sets, frozen-core
    /// convention, program and local-correlation pairing, and what was not
    /// verified.
    pub conventions: &'static str,
    /// The source of the coefficients.
    pub source: &'static str,
}

/// The conventions of the 2019 refits (Santra, Sylvetsky and Martin).
const REVDSD_CONVENTIONS: &str = "Fitted to GMTKN55 with def2-QZVPP (def2-QZVPPD for WATER27, \
    RG18, IL16, G21EA and AHB21; def2-TZVPP for C60ISO and UPU23) in Q-Chem 5.1.1. The tabulated \
    parameters are the valence-correlated (frozen inner shell) fits: inner-shell orbitals are \
    frozen in the perturbative step, except that subvalence (n-1)spd electrons of the metal and \
    metalloid atoms of MB16-43, HEAVY28, HEAVYSB11, ALK8 and ALKBDE10 and of the heavy elements \
    of HAL59 were correlated; the paper tabulates separate 'with core correlation' sets, which \
    are not these. Same c_X and c_C in the orbital step as in the energy. The D3(BJ) fits fix \
    a1 = 0 and s8 = 0; the D4 fits fix s8 = 0, and their s9 = 1 is dftd4's listing of the rows \
    under bj-eeq-atm (the paper's table does not state it).";

/// The same, for the PBEP86 members.
const REVDSD_P86_CONVENTIONS: &str = "Fitted to GMTKN55 with def2-QZVPP (def2-QZVPPD for WATER27, \
    RG18, IL16, G21EA and AHB21; def2-TZVPP for C60ISO and UPU23) in Q-Chem 5.1.1. The tabulated \
    parameters are the valence-correlated (frozen inner shell) fits: inner-shell orbitals are \
    frozen in the perturbative step, except that subvalence (n-1)spd electrons of the metal and \
    metalloid atoms of MB16-43, HEAVY28, HEAVYSB11, ALK8 and ALKBDE10 and of the heavy elements \
    of HAL59 were correlated; the paper tabulates separate 'with core correlation' sets, which \
    are not these. Same c_X and c_C in the orbital step as in the energy. The D3(BJ) fits fix \
    a1 = 0 and s8 = 0; the D4 fits fix s8 = 0, and their s9 = 1 is dftd4's listing of the rows \
    under bj-eeq-atm (the paper's table does not state it). P86 correlation is the gradient \
    correction on Perdew-Zunger 1981 local correlation (the `p86` component, libxc GGA_C_P86), \
    the Q-Chem pairing the parameters were obtained with; a program that puts VWN5 or PW92 under \
    P86 evaluates a different functional with these coefficients.";

const REVDSD_SOURCE: &str = "G. Santra, N. Sylvetsky and J. M. L. Martin, J. Phys. Chem. A 123, \
    5129 (2019), DOI 10.1021/acs.jpca.9b03157";

/// The conventions that could be stated for the 2013 DSD functionals.
const DSD_2013_CONVENTIONS: &str = "The 2013 parameters of Kozuch and Martin as restated in \
    Table 3 of Santra, Sylvetsky and Martin (2019); the 2013 paper was not opened, so its fitting \
    basis sets and frozen-core convention are not restated here and must be checked there before \
    a published number is compared. a1 = 0 and s8 = 0 in the D3(BJ) term, two-body. Same c_X and \
    c_C in the orbital step as in the energy.";

const DSD_2013_SOURCE: &str = "S. Kozuch and J. M. L. Martin, J. Comput. Chem. 34, 2327 (2013), \
    DOI 10.1002/jcc.23391, as tabulated in J. Phys. Chem. A 123, 5129 (2019), Table 3";

const B2PLYP_CONVENTIONS: &str = "a_x = 0.53 and c = 0.27 were optimized for the G2/97 heats of \
    formation; one perturbative coefficient scales both spin components. The 2006 paper was not \
    opened: its basis sets and whether core electrons were correlated in the perturbative step \
    are not restated here and must be checked there (a secondary source reports that B2-PLYP \
    correlates all electrons). The functional itself has no dispersion term; the -D3BJ and -D4 \
    entries add the rows fitted for it by Goerigk and Grimme (2011) and Caldeweyher et al. \
    (2019), with s6 = 0.64.";

const B2PLYP_SOURCE: &str = "S. Grimme, J. Chem. Phys. 124, 034108 (2006), DOI 10.1063/1.2148954, \
    as restated in K. Sharkas, J. Toulouse and A. Savin, J. Chem. Phys. 134, 064113 (2011)";

const fn with_d3bj(
    s6: f64,
    s8: f64,
    a1: f64,
    a2: f64,
    vendored_key: &'static str,
) -> DispersionTerm {
    DispersionTerm {
        model: DispersionModel::D3Bj,
        s6,
        s8,
        a1,
        a2,
        s9: 0.0,
        vendored_key,
    }
}

const fn with_d4(s6: f64, s8: f64, a1: f64, a2: f64, vendored_key: &'static str) -> DispersionTerm {
    DispersionTerm {
        model: DispersionModel::D4,
        s6,
        s8,
        a1,
        a2,
        s9: 1.0,
        vendored_key,
    }
}

const fn b2plyp(name: &'static str, dispersion: Option<DispersionTerm>) -> DoubleHybrid {
    DoubleHybrid {
        name,
        exact_exchange: 0.53,
        exchange: (0.47, "b88"),
        correlation: (0.73, "lyp"),
        opposite_spin: 0.27,
        same_spin: 0.27,
        dispersion,
        conventions: B2PLYP_CONVENTIONS,
        source: B2PLYP_SOURCE,
    }
}

/// A BLYP-based DSD functional (`c_X = 0.71`).
const fn dsd_blyp(
    name: &'static str,
    correlation: f64,
    opposite_spin: f64,
    same_spin: f64,
    dispersion: Option<DispersionTerm>,
    conventions: &'static str,
    source: &'static str,
) -> DoubleHybrid {
    DoubleHybrid {
        name,
        exact_exchange: 0.71,
        exchange: (0.29, "b88"),
        correlation: (correlation, "lyp"),
        opposite_spin,
        same_spin,
        dispersion,
        conventions,
        source,
    }
}

/// A PBE-exchange, P86-correlation DSD functional (`c_X = 0.69`).
const fn dsd_pbep86(
    name: &'static str,
    correlation: f64,
    opposite_spin: f64,
    same_spin: f64,
    dispersion: Option<DispersionTerm>,
    conventions: &'static str,
    source: &'static str,
) -> DoubleHybrid {
    DoubleHybrid {
        name,
        exact_exchange: 0.69,
        exchange: (0.31, "pbe-x"),
        correlation: (correlation, "p86"),
        opposite_spin,
        same_spin,
        dispersion,
        conventions,
        source,
    }
}

/// Every double hybrid this crate defines.
///
/// Coefficients in the order `c_C, c_O, c_S`, then `s6, s8, a1, a2`, as the
/// sources tabulate them.
pub const DOUBLE_HYBRIDS: [DoubleHybrid; 11] = [
    // Grimme (2006): a_x = 0.53, c = 0.27; B88 at 1 − a_x, LYP at 1 − c.
    b2plyp("B2PLYP", None),
    // simple-dftd3 parameters.toml line 106.
    b2plyp(
        "B2PLYP-D3BJ",
        Some(with_d3bj(0.64, 0.9147, 0.3065, 5.0570, "b2plyp")),
    ),
    // dftd4 parameters.toml line 37.
    b2plyp(
        "B2PLYP-D4",
        Some(with_d4(
            0.64,
            1.168_886_46,
            0.441_546_04,
            4.731_146_42,
            "b2plyp",
        )),
    ),
    // 2019 Table 3, "orig DSD-BLYP-D3(BJ)": 0.71 | 0.54 | 0.47 | 0.4 | 0.57 | [0] | 5.4.
    dsd_blyp(
        "DSD-BLYP-D3BJ",
        0.54,
        0.47,
        0.40,
        Some(with_d3bj(0.57, 0.0, 0.0, 5.4, "dsdblyp_2013")),
        DSD_2013_CONVENTIONS,
        DSD_2013_SOURCE,
    ),
    // 2019 Table 3: 0.71 | 0.5313 | 0.5477 | 0.1979 | 0.5451 | [0] | 5.2.
    dsd_blyp(
        "revDSD-BLYP-D3BJ",
        0.5313,
        0.5477,
        0.1979,
        Some(with_d3bj(0.5451, 0.0, 0.0, 5.2, "revdsdblyp")),
        REVDSD_CONVENTIONS,
        REVDSD_SOURCE,
    ),
    // 2019 Table 4, DSD-BLYP revD4: 0.71 | 0.5169 | 0.5586 | 0.1972 | 0.6141 | 0 | 0.38 | 3.52.
    dsd_blyp(
        "revDSD-BLYP-D4",
        0.5169,
        0.5586,
        0.1972,
        Some(with_d4(0.6141, 0.0, 0.38, 3.52, "revdsdblyp")),
        REVDSD_CONVENTIONS,
        REVDSD_SOURCE,
    ),
    // 2019 Table 3, "orig DSD-PBEP86-D3(BJ)": 0.69 | 0.44 | 0.52 | 0.22 | 0.48 | [0] | 5.6.
    dsd_pbep86(
        "DSD-PBEP86-D3BJ",
        0.44,
        0.52,
        0.22,
        Some(with_d3bj(0.48, 0.0, 0.0, 5.6, "dsdpbep86")),
        DSD_2013_CONVENTIONS,
        DSD_2013_SOURCE,
    ),
    // 2019 Table 3: 0.69 | 0.4296 | 0.5785 | 0.0799 | 0.4377 | [0] | 5.5.
    dsd_pbep86(
        "revDSD-PBEP86-D3BJ",
        0.4296,
        0.5785,
        0.0799,
        Some(with_d3bj(0.4377, 0.0, 0.0, 5.5, "revdsdpbep86")),
        REVDSD_P86_CONVENTIONS,
        REVDSD_SOURCE,
    ),
    // 2019 Table 4, DSD-PBEP86 revD4: 0.69 | 0.4210 | 0.5922 | 0.0636 | 0.5132 | 0 | 0.44 | 3.60.
    dsd_pbep86(
        "revDSD-PBEP86-D4",
        0.4210,
        0.5922,
        0.0636,
        Some(with_d4(0.5132, 0.0, 0.44, 3.60, "revdsdpbep86")),
        REVDSD_P86_CONVENTIONS,
        REVDSD_SOURCE,
    ),
    // 2019 Table 3: 0.69 | 0.4449 | 0.6055 | [0] | 0.477 | [0] | 5.5.
    dsd_pbep86(
        "revDOD-PBEP86-D3BJ",
        0.4449,
        0.6055,
        0.0,
        Some(with_d3bj(0.4770, 0.0, 0.0, 5.5, "revdodpbep86")),
        REVDSD_P86_CONVENTIONS,
        REVDSD_SOURCE,
    ),
    // 2019 Table 4, DOD-PBEP86 revD4: 0.69 | 0.4323 | 0.6122 | 0 | 0.5552 | 0 | 0.44 | 3.60.
    dsd_pbep86(
        "revDOD-PBEP86-D4",
        0.4323,
        0.6122,
        0.0,
        Some(with_d4(0.5552, 0.0, 0.44, 3.60, "revdodpbep86")),
        REVDSD_P86_CONVENTIONS,
        REVDSD_SOURCE,
    ),
];

/// A name as [`DoubleHybrid::named`] compares it: trimmed, upper-cased,
/// `D3(BJ)` written `D3BJ`, and `B2-PLYP` written `B2PLYP`.
fn normalised(name: &str) -> String {
    name.trim()
        .to_uppercase()
        .replace("D3(BJ)", "D3BJ")
        .replace("B2-PLYP", "B2PLYP")
}

impl DoubleHybrid {
    /// The definition of a name, case-insensitively.
    ///
    /// The dispersion model is part of the name (`revDSD-PBEP86-D4`,
    /// `revDSD-PBEP86-D3BJ` or `-D3(BJ)`); only `B2PLYP` exists without one.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for any other name, listing those defined. A
    /// revDSD/revDOD/DSD name without its dispersion model is refused
    /// rather than resolved to one of the two parameter sets.
    pub fn named(name: &str) -> Result<&'static Self> {
        let wanted = normalised(name);
        DOUBLE_HYBRIDS
            .iter()
            .find(|d| d.name.to_uppercase() == wanted)
            .ok_or_else(|| QError::Unsupported {
                what: format!("double-hybrid functional `{name}`"),
                hint: Some(format!(
                    "defined: {}. The dispersion model is part of a DSD name: the D3(BJ) and D4 \
                     refits have different mixing coefficients",
                    DOUBLE_HYBRIDS.map(|d| d.name).join(", ")
                )),
            })
    }

    /// The global hybrid of the self-consistent step: `c_X` exact exchange,
    /// `(1 − c_X)` semilocal exchange and `c_C` semilocal correlation.
    ///
    /// # Errors
    /// As [`Mixture::new`]; none for the definitions of [`DOUBLE_HYBRIDS`].
    pub fn mixture(&self) -> Result<Mixture> {
        Mixture::new(
            self.name,
            self.exact_exchange,
            &[self.exchange, self.correlation],
        )
    }

    /// The scales of the perturbative step, `(c_O, c_S)`: opposite-spin
    /// first.
    #[must_use]
    pub const fn mp2_scaling(&self) -> (f64, f64) {
        (self.opposite_spin, self.same_spin)
    }

    /// Whether the perturbative step needs only the opposite-spin energy.
    #[must_use]
    pub fn opposite_spin_only(&self) -> bool {
        self.same_spin == 0.0
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // Typed coefficients against vendored decimals: exact.
mod tests {
    use super::*;
    use crate::dispersion::data;
    use crate::functional::Functional;

    /// Each definition is internally consistent the way its source states
    /// the form: exchange fractions sum to one; Grimme's form has one
    /// perturbative coefficient and LYP at its complement; DOD has no
    /// same-spin term; every coefficient is a fraction.
    #[test]
    fn the_component_weights_are_internally_consistent() {
        for d in &DOUBLE_HYBRIDS {
            assert!(
                (d.exact_exchange + d.exchange.0 - 1.0).abs() < 1e-15,
                "{}",
                d.name
            );
            for c in [
                d.exact_exchange,
                d.correlation.0,
                d.opposite_spin,
                d.same_spin,
            ] {
                assert!((0.0..=1.0).contains(&c), "{}", d.name);
            }
            assert!(d.opposite_spin > 0.0, "{}", d.name);
            if d.name.starts_with("B2PLYP") {
                assert_eq!(d.opposite_spin, d.same_spin);
                assert!((d.correlation.0 + d.opposite_spin - 1.0).abs() < 1e-15);
            }
            assert_eq!(d.name.contains("DOD"), d.opposite_spin_only(), "{}", d.name);
            assert_eq!(d.mp2_scaling(), (d.opposite_spin, d.same_spin));
            let family_exchange = if d.name.contains("PBEP86") {
                (0.69, "pbe-x", "p86")
            } else {
                (
                    if d.name.starts_with("B2") { 0.53 } else { 0.71 },
                    "b88",
                    "lyp",
                )
            };
            assert_eq!(
                (d.exact_exchange, d.exchange.1, d.correlation.1),
                family_exchange,
                "{}",
                d.name
            );
            assert!(!d.conventions.is_empty() && !d.source.is_empty());
        }
    }

    /// The name states the dispersion model, and the model's defaults for
    /// the three-body term are the definition's.
    #[test]
    fn the_name_states_the_dispersion_model() {
        for d in &DOUBLE_HYBRIDS {
            match d.dispersion {
                None => assert_eq!(d.name, "B2PLYP"),
                Some(x) if x.model == DispersionModel::D3Bj => {
                    assert!(d.name.ends_with("-D3BJ"), "{}", d.name);
                    assert_eq!(x.s9, 0.0);
                }
                Some(x) => {
                    assert!(d.name.ends_with("-D4"), "{}", d.name);
                    assert_eq!(x.s9, 1.0);
                }
            }
        }
        let mut names: Vec<&str> = DOUBLE_HYBRIDS.iter().map(|d| d.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), DOUBLE_HYBRIDS.len());
    }

    /// The damping parameters typed here from the papers equal the rows
    /// extracted from the simple-dftd3 and dftd4 parameter files, and the
    /// row lookup by the definition's name returns the same numbers.
    #[test]
    fn the_damping_parameters_equal_the_vendored_rows() {
        for d in &DOUBLE_HYBRIDS {
            let Some(x) = d.dispersion else { continue };
            let table = match x.model {
                DispersionModel::D3Bj => data::bj_extended_table().unwrap(),
                DispersionModel::D4 => data::d4_bj_extended_table().unwrap(),
            };
            let row = table.row(x.vendored_key).unwrap();
            assert_eq!(
                (row.s6, row.s8, row.a1, row.a2),
                (Some(x.s6), x.s8, x.a1, x.a2),
                "{}",
                d.name
            );
            let own = x.parameters().unwrap();
            let looked_up = match x.model {
                DispersionModel::D3Bj => Parameters::for_functional(d.name).unwrap(),
                DispersionModel::D4 => d4::parameters_for_functional(d.name).unwrap(),
            };
            assert_eq!(own.label, "custom");
            assert_eq!(
                (own.s6, own.s8, own.a1, own.a2, own.s9, own.alp),
                (
                    looked_up.s6,
                    looked_up.s8,
                    looked_up.a1,
                    looked_up.a2,
                    looked_up.s9,
                    looked_up.alp
                ),
                "{}",
                d.name
            );
        }
    }

    /// The self-consistent step is a mixture with the definition's weights.
    #[test]
    fn the_mixture_carries_the_definition() {
        for d in &DOUBLE_HYBRIDS {
            let m = d.mixture().unwrap();
            assert_eq!(m.exact_exchange(), d.exact_exchange);
            assert!(m.needs_gradient());
            let description = m.description();
            assert_eq!(description.len(), 2);
            assert_eq!(description[0].0, d.exchange.0);
            assert_eq!(description[1].0, d.correlation.0);
        }
        let m = DoubleHybrid::named("revDSD-PBEP86-D4")
            .unwrap()
            .mixture()
            .unwrap();
        assert_eq!(m.description()[1], (0.4210, "P86"));
    }

    #[test]
    fn names_resolve_and_ambiguous_ones_are_refused() {
        for (given, name) in [
            ("b2plyp", "B2PLYP"),
            ("B2-PLYP", "B2PLYP"),
            ("B2PLYP-D3(BJ)", "B2PLYP-D3BJ"),
            ("revdsd-pbep86-d4", "revDSD-PBEP86-D4"),
            ("revDSD-PBEP86-D3(BJ)", "revDSD-PBEP86-D3BJ"),
            (" revDOD-PBEP86-D4 ", "revDOD-PBEP86-D4"),
            ("DSD-BLYP-D3BJ", "DSD-BLYP-D3BJ"),
            ("revDSD-BLYP-D4", "revDSD-BLYP-D4"),
        ] {
            assert_eq!(DoubleHybrid::named(given).unwrap().name, name);
        }
        for given in ["revDSD-PBEP86", "DSD-BLYP", "revDOD-BLYP-D4", "B3LYP", ""] {
            let error = DoubleHybrid::named(given).unwrap_err();
            assert!(matches!(error, QError::Unsupported { .. }), "{given}");
            assert!(error.to_string().contains("revDSD-PBEP86-D4"));
        }
    }

    /// Spot values against the source tables, typed a second time.
    #[test]
    fn the_published_coefficients_are_the_tabulated_ones() {
        let get = |n: &str| *DoubleHybrid::named(n).unwrap();
        let d = get("revDSD-PBEP86-D4");
        assert_eq!(
            (
                d.exact_exchange,
                d.correlation.0,
                d.opposite_spin,
                d.same_spin
            ),
            (0.69, 0.4210, 0.5922, 0.0636)
        );
        let d = get("revDOD-PBEP86-D4");
        assert_eq!(
            (d.correlation.0, d.opposite_spin, d.same_spin),
            (0.4323, 0.6122, 0.0)
        );
        let d = get("revDSD-BLYP-D4");
        assert_eq!(
            (
                d.exact_exchange,
                d.correlation.0,
                d.opposite_spin,
                d.same_spin
            ),
            (0.71, 0.5169, 0.5586, 0.1972)
        );
        let d = get("revDSD-BLYP-D3BJ");
        assert_eq!(
            (d.correlation.0, d.opposite_spin, d.same_spin),
            (0.5313, 0.5477, 0.1979)
        );
        let d = get("DSD-BLYP-D3BJ");
        assert_eq!(
            (d.correlation.0, d.opposite_spin, d.same_spin),
            (0.54, 0.47, 0.40)
        );
        let d = get("B2PLYP");
        assert_eq!(
            (
                d.exact_exchange,
                d.exchange.0,
                d.correlation.0,
                d.opposite_spin
            ),
            (0.53, 0.47, 0.73, 0.27)
        );
    }
}
