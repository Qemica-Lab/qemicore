//! Compile-time bundled H–Ar PseudoDojo v0.4 PBE standard data: the
//! scalar-relativistic set ([`COLLECTION`]) and the fully relativistic set
//! with `j`-labelled projectors ([`FR_COLLECTION`]); and the opt-in
//! scalar-relativistic semicore set ([`SEMICORE_COLLECTION`]), generated
//! from PseudoDojo's semicore inputs, and the opt-in refitted-model-core set
//! ([`REFIT_COLLECTION`]) (`data/pseudo/README.md`).
//! No filesystem, installed chemistry package, subprocess or download is used.
//!
//! ```
//! use qemicore_common::ctx::Ctx;
//! use qemicore_pbc::pseudo::library;
//! # fn main() -> qemicore_common::Result<()> {
//! let ctx = Ctx::new();
//! let silicon = library::load(&ctx, library::COLLECTION, "Si")?;
//! assert_eq!(silicon.document().payload.header["z_valence"].trim(), "4.00");
//! # Ok(())
//! # }
//! ```
use super::{Loaded, Provenance, admit, invalid};
use qemicore_common::{QError, Result, ctx::Ctx};
use serde::Deserialize;
use std::collections::BTreeMap;

/// Exact bundled collection identifier of the scalar-relativistic set.
pub const COLLECTION: &str = "pd04-pbe-sr-standard";
/// Exact bundled collection identifier of the fully relativistic set
/// (`relativistic="full"`, `has_so="T"`), for spin–orbit coupling.
pub const FR_COLLECTION: &str = "pd04-pbe-fr-standard";
/// Exact bundled collection identifier of the semicore set: PseudoDojo v0.4
/// semicore inputs (the `n = 2` shell in valence) for [`SEMICORE_SYMBOLS`]
/// (standard sodium and magnesium already carry it),
/// scalar-relativistic PBE, generated with ONCVPSP 3.3.1. Opt-in: several
/// times the cutoff and the band count of [`COLLECTION`], for an all-electron
/// equation of state where the frozen `2s2p` core limits the standard set.
pub const SEMICORE_COLLECTION: &str = "pd04-pbe-sr-semicore";
/// Symbols of the semicore set, in atomic-number order.
pub const SEMICORE_SYMBOLS: [&str; 5] = ["Al", "Si", "P", "S", "Cl"];
/// Exact bundled collection identifier of the refitted-model-core set: the
/// PseudoDojo v0.4 standard input of each element in [`REFIT_SYMBOLS`] with
/// only its Teter model-core parameters changed, refitted so the equation of
/// state matches the semicore potential's, generated with ONCVPSP 3.3.1. Same
/// valence, cutoff and band count as [`COLLECTION`]; opt-in.
pub const REFIT_COLLECTION: &str = "pd04-pbe-sr-refit";
/// Symbols of the refitted-model-core set.
pub const REFIT_SYMBOLS: [&str; 1] = ["Al"];
/// Available symbols, in atomic-number order.
pub const SYMBOLS: [&str; 18] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "Ar",
];

/// Embedded curator manifest including each native hash and upstream provenance.
pub const MANIFEST: &str = include_str!("../../../../data/pseudo/manifest.json");
/// The curator manifest of the fully relativistic set.
pub const FR_MANIFEST: &str = include_str!("../../../../data/pseudo/manifest-fr.json");

/// The curator manifest of the semicore set.
pub const SEMICORE_MANIFEST: &str = include_str!("../../../../data/pseudo/manifest-semicore.json");

/// The embedded document of `symbol` in the semicore set.
fn semicore(symbol: &str) -> Option<&'static str> {
    match symbol {
        "Al" => Some(include_str!(
            "../../../../data/pseudo/pd04-pbe-sr-semicore/Al.qpp"
        )),
        "Si" => Some(include_str!(
            "../../../../data/pseudo/pd04-pbe-sr-semicore/Si.qpp"
        )),
        "P" => Some(include_str!(
            "../../../../data/pseudo/pd04-pbe-sr-semicore/P.qpp"
        )),
        "S" => Some(include_str!(
            "../../../../data/pseudo/pd04-pbe-sr-semicore/S.qpp"
        )),
        "Cl" => Some(include_str!(
            "../../../../data/pseudo/pd04-pbe-sr-semicore/Cl.qpp"
        )),
        _ => None,
    }
}

/// The curator manifest of the refitted-model-core set.
pub const REFIT_MANIFEST: &str = include_str!("../../../../data/pseudo/manifest-refit.json");

/// The embedded document of `symbol` in the refitted-model-core set.
fn refit(symbol: &str) -> Option<&'static str> {
    match symbol {
        "Al" => Some(include_str!(
            "../../../../data/pseudo/pd04-pbe-sr-refit/Al.qpp"
        )),
        _ => None,
    }
}

/// Attribution, source references and native conversion notice, available offline.
pub const NOTICE: &str = include_str!("../../../../data/pseudo/README.md");
/// Complete CC BY 4.0 data license, distinct from Qemicore's code license.
pub const LICENSE: &str = include_str!("../../../../data/pseudo/LICENSE-CC-BY-4.0.txt");

/// The embedded document of `symbol` in the collection directory `$dir`.
macro_rules! bundled {
    ($dir:literal, $symbol:expr) => {
        match $symbol {
            "H" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/H.qpp"
            ))),
            "He" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/He.qpp"
            ))),
            "Li" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/Li.qpp"
            ))),
            "Be" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/Be.qpp"
            ))),
            "B" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/B.qpp"
            ))),
            "C" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/C.qpp"
            ))),
            "N" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/N.qpp"
            ))),
            "O" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/O.qpp"
            ))),
            "F" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/F.qpp"
            ))),
            "Ne" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/Ne.qpp"
            ))),
            "Na" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/Na.qpp"
            ))),
            "Mg" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/Mg.qpp"
            ))),
            "Al" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/Al.qpp"
            ))),
            "Si" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/Si.qpp"
            ))),
            "P" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/P.qpp"
            ))),
            "S" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/S.qpp"
            ))),
            "Cl" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/Cl.qpp"
            ))),
            "Ar" => Some(include_str!(concat!(
                "../../../../data/pseudo/",
                $dir,
                "/Ar.qpp"
            ))),
            _ => None,
        }
    };
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: String,
    #[serde(deserialize_with = "super::format::unique_map")]
    elements: BTreeMap<String, Entry>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    recorded_hash: String,
    provenance: Provenance,
}

/// Load a bundled potential, verifying both native data and manifest identity.
///
/// # Errors
/// Refuses unknown symbols/collections, hash/provenance mismatch, memory limits
/// or cancellation; an element the molecular table knows past argon (K–Kr) is
/// refused by name as [`QError::Unsupported`]: no pseudopotential beyond Ar is
/// vendored; so is an element outside [`SEMICORE_SYMBOLS`] in the semicore
/// set or outside [`REFIT_SYMBOLS`] in the refitted-model-core set. This does not run or certify periodic SCF.
pub fn load<'ctx>(ctx: &'ctx Ctx, collection: &str, symbol: &str) -> Result<Loaded<'ctx>> {
    ctx.check_cancelled()?;
    let (text, manifest_text, symbols): (_, _, &[&str]) = match collection {
        COLLECTION => (bundled!("pd04-pbe-sr-standard", symbol), MANIFEST, &SYMBOLS),
        FR_COLLECTION => (
            bundled!("pd04-pbe-fr-standard", symbol),
            FR_MANIFEST,
            &SYMBOLS,
        ),
        SEMICORE_COLLECTION => (semicore(symbol), SEMICORE_MANIFEST, &SEMICORE_SYMBOLS),
        REFIT_COLLECTION => (refit(symbol), REFIT_MANIFEST, &REFIT_SYMBOLS),
        _ => return Err(invalid("unknown bundled pseudopotential collection")),
    };
    if text.is_none() && collection == SEMICORE_COLLECTION {
        return Err(QError::Unsupported {
            what: format!("a bundled semicore pseudopotential for {symbol}"),
            hint: Some(
                "the semicore set covers Al, Si, P, S and Cl (standard Na and Mg already carry the n = 2 shell); the standard set covers H–Ar"
                    .into(),
            ),
        });
    }
    if text.is_none() && collection == REFIT_COLLECTION {
        return Err(QError::Unsupported {
            what: format!("a bundled refitted-model-core pseudopotential for {symbol}"),
            hint: Some("the refitted-model-core set covers Al only".into()),
        });
    }
    let Some(text) = text else {
        if qemicore_mol::element::atomic_number(symbol).is_ok_and(|z| z > 18) {
            return Err(QError::Unsupported {
                what: format!("a bundled pseudopotential for {symbol}"),
                hint: Some(
                    "pseudopotentials beyond Ar not vendored: the bundled PseudoDojo v0.4 \
                     sets cover H–Ar"
                        .into(),
                ),
            });
        }
        return Err(invalid(
            "bundled pseudopotentials cover H–Ar with exact element symbols",
        ));
    };
    let _manifest_memory = admit(ctx, manifest_text.len())?;
    let manifest: Manifest =
        serde_json::from_str(manifest_text).map_err(|e| invalid(e.to_string()))?;
    if manifest.schema != "qemicore-pseudo-manifest/0.1"
        || manifest.elements.len() != symbols.len()
        || symbols.iter().any(|s| !manifest.elements.contains_key(*s))
    {
        return Err(invalid("bundled manifest schema/coverage mismatch"));
    }
    let entry = manifest
        .elements
        .get(symbol)
        .ok_or_else(|| invalid("missing manifest entry"))?;
    let loaded = Loaded::parse(ctx, text)?;
    let d = loaded.document();
    if d.payload.header["element"].trim() != symbol
        || d.payload.provenance.collection != collection
        || d.recorded_hash != entry.recorded_hash
        || serde_json::to_value(&d.payload.provenance).map_err(|e| invalid(e.to_string()))?
            != serde_json::to_value(&entry.provenance).map_err(|e| invalid(e.to_string()))?
    {
        return Err(invalid(
            "bundled data does not match manifest identity/provenance",
        ));
    }
    ctx.check_cancelled()?;
    Ok(loaded)
}
