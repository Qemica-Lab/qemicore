//! Named solvents: the Minnesota Solvent Descriptor Database, by name or
//! alias, as SMD descriptors and as the dielectric constants of every
//! continuum model.
//!
//! # Why a table
//!
//! SMD's non-aqueous parameters enter through seven macroscopic descriptors
//! of the solvent (`ε`, `n`, `α`, `β`, `γ`, `φ`, `ψ`; section 2 of Marenich,
//! Cramer and Truhlar 2009), and the paper's own tables give only `ε`, `α`
//! and `β`. The database this module vendors is where the paper's authors
//! keep the rest: its preamble says "the SMD model is defined as using these
//! parameters". Without it every solvent but water had to be typed in by the
//! user, number by number.
//!
//! # Source and transcription
//!
//! P. Winget, D. M. Dolney, D. J. Giesen, C. J. Cramer and D. G. Truhlar,
//! *Minnesota Solvent Descriptor Database*, University of Minnesota, version
//! date July 9, 1999, updated June 6, 2010, May 22, 2021 (DMSO) and January
//! 6, 2026 (water), <https://comp.chem.umn.edu/solvation/mnsddb.pdf>,
//! downloaded 2026-11-09. Its 179 rows are vendored verbatim, footnote
//! letters included, as `data/solvation/minnesota-solvents.tsv`; the file's
//! README records the download's BLAKE3 hash, the terms the source states
//! (none), and how the rows were parsed and checked. This module parses that
//! file once and never edits a value.
//!
//! # Names
//!
//! A name matches when its ASCII letters and digits, lower-cased, equal those
//! of a source name or of an alias: `"1,2-Dichloroethane"`, `"DiChloroEthane"`
//! and `"12dichloroethane"` are one key, which also accepts the run-together
//! keywords other programs use (`"TetraHydroFuran"`, `"CarbonTetraChloride"`).
//! The aliases ([`ALIASES`]) are this crate's additions — common names and
//! abbreviations such as `"DMSO"`, `"THF"` or `"octanol"` — and each points at
//! one source row; a test holds every key to exactly one row.
//!
//! # Water
//!
//! Water is SMD's special solvent (its own surface-tension column and no
//! molecular term), and the crate has used SI Part II Table S4's
//! `ε = 78.36` for it since SMD landed. The database's water row
//! (added January 2026) prints `ε = 78.355`. [`SolventRecord::dielectric`]
//! keeps 78.36 for water, so a named-water calculation stays bit-identical to
//! the one before this table existed; [`SolventRecord::epsilon`] is the
//! database's value, untouched, for anyone who wants it. The 0.005 difference
//! moves a water solvation energy by roughly `Δε/ε² ≈ 10⁻⁶` of its
//! electrostatic part.
//!
//! # The optical dielectric constant
//!
//! A nonequilibrium (vertical) response needs the solvent's fast dielectric
//! constant, `ε_∞ = n²`. The database prints two refractive indices: `n` at
//! 293 K, which SMD's eq 8 uses, and `n25` at 298 K, which the database names
//! as the one for vertical excitations at room temperature (its VEM42 note).
//! [`SolventRecord::optical_dielectric`] squares `n25` where it is tabulated
//! and falls back to `n` where it is not (11 rows), and says which it used.

use std::sync::OnceLock;

use qemicore_common::{QError, Result};

use crate::smd::{Solvent, SolventDescriptors, WATER_DIELECTRIC};

/// The vendored database, verbatim.
const TABLE_TEXT: &str = include_str!("../../../data/solvation/minnesota-solvents.tsv");

/// The number of solvents in the database (its pages 1–7).
pub const SOLVENT_COUNT: usize = 179;

/// The database's name of water, the one solvent SMD treats specially.
const WATER: &str = "water";

/// The source, for provenance and messages.
pub const SOURCE: &str = "Minnesota Solvent Descriptor Database (Winget, Dolney, Giesen, Cramer \
                          and Truhlar; version 1999-07-09, updated 2010-06-06, 2021-05-22 and \
                          2026-01-06), comp.chem.umn.edu/solvation/mnsddb.pdf";

/// This crate's aliases, `(alias, source name)`. Each source name is spelled
/// exactly as the database prints it; matching is by [`key`].
pub const ALIASES: &[(&str, &str)] = &[
    ("h2o", WATER),
    ("octanol", "1-octanol"),
    ("n-octanol", "1-octanol"),
    ("wet octanol", "1-octanol"),
    ("butanol", "1-butanol"),
    ("n-butanol", "1-butanol"),
    ("propanol", "1-propanol"),
    ("n-propanol", "1-propanol"),
    ("pentanol", "1-pentanol"),
    ("hexanol", "1-hexanol"),
    ("heptanol", "1-heptanol"),
    ("nonanol", "1-nonanol"),
    ("decanol", "1-decanol"),
    ("isopropanol", "2-propanol"),
    ("isopropyl alcohol", "2-propanol"),
    ("ipa", "2-propanol"),
    ("sec-butanol", "2-butanol"),
    ("isobutanol", "2-methyl-1-propanol"),
    ("tert-butanol", "2-methyl-2-propanol"),
    ("t-butanol", "2-methyl-2-propanol"),
    ("tert-butyl alcohol", "2-methyl-2-propanol"),
    ("allyl alcohol", "2-propen-1-ol"),
    ("ethylene glycol", "1,2-ethanediol"),
    ("tfe", "2,2,2-trifluoroethanol"),
    ("meoh", "methanol"),
    ("etoh", "ethanol"),
    ("trichloromethane", "chloroform"),
    ("chcl3", "chloroform"),
    ("dcm", "dichloromethane"),
    ("methylene chloride", "dichloromethane"),
    ("ch2cl2", "dichloromethane"),
    ("dce", "1,2-dichloroethane"),
    ("ccl4", "carbon tetrachloride"),
    ("tetrachloromethane", "carbon tetrachloride"),
    ("tetrachloroethylene", "tetrachloroethene"),
    ("perchloroethylene", "tetrachloroethene"),
    ("trichloroethylene", "trichloroethene"),
    ("dmso", "dimethyl sulfoxide (DMSO)"),
    ("dimethyl sulfoxide", "dimethyl sulfoxide (DMSO)"),
    ("dmf", "N,N-dimethylformamide"),
    ("dimethylformamide", "N,N-dimethylformamide"),
    ("dma", "N,N-dimethylacetamide"),
    ("dmac", "N,N-dimethylacetamide"),
    ("dimethylacetamide", "N,N-dimethylacetamide"),
    ("nmf", "N-methylformamide (E/Z mixture)"),
    ("n-methylformamide", "N-methylformamide (E/Z mixture)"),
    ("thf", "tetrahydrofuran"),
    ("dioxane", "1,4-dioxane"),
    ("ether", "diethyl ether"),
    ("mecn", "acetonitrile"),
    ("acn", "acetonitrile"),
    ("ch3cn", "acetonitrile"),
    ("propionitrile", "propanonitrile"),
    ("butyronitrile", "butanonitrile"),
    ("mek", "butanone"),
    ("methyl ethyl ketone", "butanone"),
    ("2-butanone", "butanone"),
    ("ethyl acetate", "ethyl ethanoate"),
    ("etoac", "ethyl ethanoate"),
    ("methyl acetate", "methyl ethanoate"),
    ("propyl acetate", "propyl ethanoate"),
    ("butyl acetate", "butyl ethanoate"),
    ("pentyl acetate", "pentyl ethanoate"),
    ("ethyl formate", "ethyl methanoate"),
    ("methyl formate", "methyl methanoate"),
    ("pentane", "n-pentane"),
    ("hexane", "n-hexane"),
    ("heptane", "n-heptane"),
    ("octane", "n-octane"),
    ("nonane", "n-nonane"),
    ("decane", "n-decane"),
    ("undecane", "n-undecane"),
    ("dodecane", "n-dodecane"),
    ("pentadecane", "n-pentadecane"),
    ("hexadecane", "n-hexadecane"),
    ("isooctane", "2,2,4-trimethylpentane"),
    ("decalin", "decalin (cis/trans mixture)"),
    ("xylene", "xylene (mixture)"),
    ("cumene", "isopropylbenzene"),
    ("benzyl chloride", "alpha-chlorotoluene"),
    ("hexafluorobenzene", "perfluorobenzene"),
    ("sulfolane", "tetrahydrothiophene-S,S-dioxide"),
    ("methyl iodide", "iodomethane"),
    ("ethyl iodide", "iodoethane"),
    ("ethyl bromide", "bromoethane"),
];

/// The database's footnote letters for one row's values, verbatim
/// (comma-separated; empty where the source prints none). The footnote texts
/// are in `data/solvation/README.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct References {
    /// For `n`.
    pub refractive_index: &'static str,
    /// For `n25`.
    pub refractive_index_298: &'static str,
    /// For `α` and `β` (the source prints one set for the pair).
    pub acidity_basicity: &'static str,
    /// For `γ`.
    pub surface_tension: &'static str,
    /// For `ε`.
    pub epsilon: &'static str,
}

/// One row of the database, as printed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolventRecord {
    /// The solvent's name as the database prints it (Greek α written
    /// `alpha`).
    pub name: &'static str,
    /// Refractive index `n_D` at 293 K: SMD's `n` (eq 8).
    pub refractive_index: f64,
    /// Refractive index `n_D` at 298 K, where tabulated.
    pub refractive_index_298: Option<f64>,
    /// Abraham's hydrogen-bond acidity `α` (`Σα₂^H`).
    pub acidity: f64,
    /// Abraham's hydrogen-bond basicity `β` (`Σβ₂^H`).
    pub basicity: f64,
    /// Macroscopic surface tension `γ` at 298 K, cal mol⁻¹ Å⁻².
    pub surface_tension: f64,
    /// Static dielectric constant at 298 K, as the database prints it (for
    /// water 78.355; see [`SolventRecord::dielectric`]).
    pub epsilon: f64,
    /// `φ`: fraction of the non-hydrogen atoms that are aromatic carbon.
    pub aromatic_carbon_fraction: f64,
    /// `ψ`: fraction of the non-hydrogen atoms that are F, Cl or Br.
    pub halogen_fraction: f64,
    /// The source's footnote letters for each value.
    pub references: References,
}

/// Which refractive index an optical dielectric constant was squared from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpticalSource {
    /// `n25`, at 298 K.
    RefractiveIndex298,
    /// `n` at 293 K, because the database prints no `n25` for this solvent.
    RefractiveIndex293,
}

impl SolventRecord {
    /// Whether this is water, which SMD treats as its own case.
    #[must_use]
    pub fn is_water(&self) -> bool {
        self.name == WATER
    }

    /// The static dielectric constant every continuum model here uses for
    /// this solvent: the database's, except water at SMD's
    /// [`WATER_DIELECTRIC`] (78.36, SI Part II Table S4), so that a named
    /// water is the same number in C-PCM, COSMO, IEF-PCM and SMD and the same
    /// number it was before this table (see the module documentation).
    #[must_use]
    pub fn dielectric(&self) -> f64 {
        if self.is_water() {
            WATER_DIELECTRIC
        } else {
            self.epsilon
        }
    }

    /// `ε_∞ = n²` for a nonequilibrium response, from `n25` where tabulated
    /// and from `n` otherwise, with which one it was.
    #[must_use]
    pub fn optical_dielectric(&self) -> (f64, OpticalSource) {
        match self.refractive_index_298 {
            Some(n) => (n * n, OpticalSource::RefractiveIndex298),
            None => (
                self.refractive_index * self.refractive_index,
                OpticalSource::RefractiveIndex293,
            ),
        }
    }

    /// The seven SMD descriptors of this row, with `ε` from
    /// [`SolventRecord::dielectric`]. For water these are the database's
    /// numbers, but SMD does not read them: use [`SolventRecord::smd_solvent`].
    #[must_use]
    pub fn descriptors(&self) -> SolventDescriptors {
        SolventDescriptors {
            epsilon: self.dielectric(),
            refractive_index: self.refractive_index,
            acidity: self.acidity,
            basicity: self.basicity,
            surface_tension: self.surface_tension,
            aromatic_carbon_fraction: self.aromatic_carbon_fraction,
            halogen_fraction: self.halogen_fraction,
        }
    }

    /// The SMD solvent: [`Solvent::Water`] at [`WATER_DIELECTRIC`] for water
    /// (SMD's own column, exactly as [`Solvent::named`] gave it before this
    /// table), [`Solvent::Descriptors`] otherwise.
    #[must_use]
    pub fn smd_solvent(&self) -> Solvent {
        if self.is_water() {
            Solvent::Water {
                epsilon: WATER_DIELECTRIC,
            }
        } else {
            Solvent::Descriptors(self.descriptors())
        }
    }
}

/// The lookup key of a name: its ASCII letters and digits, lower-cased.
#[must_use]
pub fn key(name: &str) -> String {
    name.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn parse_number(field: &'static str, column: &str, row: &str) -> std::result::Result<f64, String> {
    field
        .parse::<f64>()
        .ok()
        .filter(|value| value.is_finite())
        .ok_or_else(|| format!("row {row:?}: column {column} is not a number: {field:?}"))
}

fn parse_table() -> std::result::Result<Vec<SolventRecord>, String> {
    let mut lines = TABLE_TEXT
        .lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty());
    let header = lines.next().ok_or("the table has no header")?;
    let expected = "name\tn\tn_ref\tn25\tn25_ref\talpha\tbeta\talpha_beta_ref\tgamma\tgamma_ref\t\
                    epsilon\tepsilon_ref\tphi\tpsi";
    if header != expected {
        return Err(format!("unexpected header {header:?}"));
    }
    let mut records = Vec::with_capacity(SOLVENT_COUNT);
    for line in lines {
        let fields: Vec<&'static str> = line.split('\t').collect();
        let [
            name,
            n,
            n_ref,
            n25,
            n25_ref,
            alpha,
            beta,
            ab_ref,
            gamma,
            gamma_ref,
            epsilon,
            epsilon_ref,
            phi,
            psi,
        ] = fields[..]
        else {
            return Err(format!("row {line:?} does not have 14 columns"));
        };
        records.push(SolventRecord {
            name,
            refractive_index: parse_number(n, "n", name)?,
            refractive_index_298: if n25.is_empty() {
                None
            } else {
                Some(parse_number(n25, "n25", name)?)
            },
            acidity: parse_number(alpha, "alpha", name)?,
            basicity: parse_number(beta, "beta", name)?,
            surface_tension: parse_number(gamma, "gamma", name)?,
            epsilon: parse_number(epsilon, "epsilon", name)?,
            aromatic_carbon_fraction: parse_number(phi, "phi", name)?,
            halogen_fraction: parse_number(psi, "psi", name)?,
            references: References {
                refractive_index: n_ref,
                refractive_index_298: n25_ref,
                acidity_basicity: ab_ref,
                surface_tension: gamma_ref,
                epsilon: epsilon_ref,
            },
        });
    }
    if records.len() != SOLVENT_COUNT {
        return Err(format!(
            "{} rows, where the database has {SOLVENT_COUNT}",
            records.len()
        ));
    }
    Ok(records)
}

/// Every solvent of the database, in its order.
///
/// # Errors
/// Returns [`QError::Internal`] if the vendored file does not parse, which a
/// test rules out.
pub fn all() -> Result<&'static [SolventRecord]> {
    static TABLE: OnceLock<std::result::Result<Vec<SolventRecord>, String>> = OnceLock::new();
    TABLE
        .get_or_init(parse_table)
        .as_deref()
        .map_err(|message| QError::Internal {
            location: "qemicore_solv::solvents".into(),
            message: format!("the vendored solvent table does not parse: {message}"),
        })
}

/// The solvent a name or alias denotes (see the module documentation for how
/// names match).
///
/// # Errors
/// Returns [`QError::Unsupported`] for a name neither the database nor
/// [`ALIASES`] knows, and [`QError::Internal`] as [`all`].
pub fn lookup(name: &str) -> Result<&'static SolventRecord> {
    let table = all()?;
    let wanted = key(name);
    if !wanted.is_empty() {
        let target = ALIASES
            .iter()
            .find(|(alias, _)| key(alias) == wanted)
            .map_or(wanted, |(_, source)| key(source));
        if let Some(record) = table.iter().find(|record| key(record.name) == target) {
            return Ok(record);
        }
    }
    Err(QError::Unsupported {
        what: format!("the named solvent {:?}", name.trim()),
        hint: Some(format!(
            "not among the {SOLVENT_COUNT} solvents of the {SOURCE} or this crate's aliases; \
             give the solvent by its descriptors (eps, n, alpha, beta, gamma, phi, psi) instead"
        )),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_vendored_table_parses_completely() {
        let table = all().unwrap();
        assert_eq!(table.len(), SOLVENT_COUNT);
        // 11 rows print no n25.
        let missing = table
            .iter()
            .filter(|r| r.refractive_index_298.is_none())
            .count();
        assert_eq!(missing, 11);
    }

    #[test]
    fn every_key_names_exactly_one_row() {
        let table = all().unwrap();
        let mut keys: Vec<String> = table.iter().map(|r| key(r.name)).collect();
        keys.sort();
        let before = keys.len();
        keys.dedup();
        assert_eq!(keys.len(), before, "two source names share a key");
        for (alias, source) in ALIASES {
            let k = key(alias);
            assert!(
                table.iter().all(|r| key(r.name) != k),
                "alias {alias:?} shadows a source name"
            );
            assert_eq!(
                ALIASES.iter().filter(|(a, _)| key(a) == k).count(),
                1,
                "alias {alias:?} is listed twice"
            );
            assert_eq!(
                table.iter().filter(|r| r.name == *source).count(),
                1,
                "alias {alias:?} points at {source:?}, which is not a source name"
            );
        }
    }
}
