//! The geometry envelopes of the vendored calibration populations.
//!
//! `calibrate geometry-envelope` writes `data/benchmarks/geometry-envelopes.json`,
//! and `calibrate geometry-envelope --check` compares what it would write with
//! what is there and writes nothing. No SCF runs: the envelope is arithmetic on
//! geometries the repository already holds.
//!
//! Two populations are measured, each the molecules behind one statistic the
//! workflow transfers to a job:
//!
//! * **W4-11**, the species of `data/benchmarks/w4-11.json`, behind the
//!   contract's reference rung. Only the derived range, the element pairs and
//!   the two species that set the range are written; the set's geometries stay
//!   in the file they were vendored in and are identified here by its hash.
//! * **full CI**, the systems inside the MP2-against-full-CI fit. Their
//!   geometries are this repository's own and live in [`super::fci`], so they
//!   are written out beside the range — a reader cannot otherwise check it —
//!   and the fitted pairs are held, name for name, to the `reactions` of the
//!   vendored `fci-mp2-calibration.json`, which is read and never rewritten.
//!   Names are the whole of that tie: the fit records no geometry, so a
//!   geometry edited in `fci.rs` without the fit being re-run keeps every name
//!   and would be measured here as if the model had been fitted at it. The
//!   file's `source` says so; the byte-for-byte test below fails on such an
//!   edit, which is a prompt to re-run the fit and not a check that it was.
//!
//! The measurement is the workflow's own
//! ([`qemicore_workflow::contract::envelope::measure`]), so the population and
//! the job it screens are measured by the same code. What the envelope is and
//! is not — a necessary condition on bonded distances, never a validation — is
//! that module's documentation and the `note` this tool writes into the file.

use std::collections::BTreeMap;
use std::path::Path;

use qemicore_common::{QError, Result};
use qemicore_mol::{Molecule, io};
use qemicore_uq::calibration::Calibration;
use qemicore_workflow::contract::envelope::{
    Document, FILE, FULL_CI, Geometry, Population, RADII, RULE, SCHEMA, W4_11, measure,
};
use serde::Deserialize;

/// The set the reference rung was measured against.
const W4_FILE: &str = "data/benchmarks/w4-11.json";

/// What the tool writes into the file about itself.
const COMMAND: &str = "cargo run --offline -p calibrate -- geometry-envelope";

/// What the file's numbers mean, for a reader who has only the file.
const NOTE: &str = "For each population: the smallest and the largest edge of any member's \
     minimum spanning tree, an edge being the separation of two atoms over the sum of their \
     Cordero 2008 covalent radii. A job with an edge outside that range has a bonded distance, \
     or a gap between fragments, that no member has, and the term fitted on the population is \
     out_of_domain for it. A job inside the range has passed a necessary condition on bonded \
     distances and nothing more: nothing here validates a geometry, its angles or rings, its \
     electronic character or single-reference dominance, and no coverage is certified. The \
     range is as loose as the population's most unusual member; `closest` and `widest` name \
     the members that set it. Element pairs absent from `pairs` are screened by the pooled \
     range only.";

/// The fields of a `benchmark/0.1` file this tool reads.
#[derive(Deserialize)]
struct Set {
    name: String,
    species: Vec<Species>,
}

#[derive(Deserialize)]
struct Species {
    name: String,
    charge: i32,
    multiplicity: u32,
    xyz: String,
}

fn read(root: &Path, file: &str) -> Result<Vec<u8>> {
    let path = root.join(file);
    std::fs::read(&path).map_err(|e| QError::io(path.display().to_string(), &e))
}

fn text(bytes: &[u8], file: &str) -> Result<String> {
    String::from_utf8(bytes.to_vec()).map_err(|e| QError::InvalidInput {
        field: file.into(),
        message: format!("not UTF-8: {e}"),
    })
}

/// The W4-11 envelope, from the vendored set.
fn w4(root: &Path) -> Result<Population> {
    let bytes = read(root, W4_FILE)?;
    let set: Set = serde_json::from_slice(&bytes).map_err(|e| QError::InvalidInput {
        field: W4_FILE.into(),
        message: format!("not a benchmark file: {e}"),
    })?;
    if set.name != W4_11 {
        return Err(QError::InvalidInput {
            field: W4_FILE.into(),
            message: format!("expected the {W4_11} set, found {:?}", set.name),
        });
    }
    let members = set
        .species
        .iter()
        .map(|s| {
            io::parse(&s.xyz, io::Format::Xyz, s.charge, s.multiplicity)
                .map(|mol| (s.name.clone(), mol))
        })
        .collect::<Result<Vec<(String, Molecule)>>>()?;
    let mut population = measure(&members)?;
    population.source =
        "the species of the vendored W4-11 set, at the geometries `calibrate --set w4-11` \
         runs them at"
            .into();
    population.source_file = W4_FILE.into();
    population.source_blake3 = blake3::hash(&bytes).to_hex().to_string();
    population.selection = format!(
        "every species of the set; its {} single atoms have no bonded distance and \
         contribute nothing to the range",
        population.monatomic
    );
    Ok(population)
}

/// The full-CI envelope, from the systems inside the fit.
fn full_ci(root: &Path) -> Result<Population> {
    let bytes = read(root, super::fci::OUTPUT)?;
    let calibration = Calibration::from_json(&text(&bytes, super::fci::OUTPUT)?)?;
    let fitted = super::fci::fitted();
    let names: Vec<String> = fitted
        .iter()
        .map(|pair| format!("{}/{}", pair.name, pair.basis))
        .collect();
    if names != calibration.reactions {
        return Err(QError::InvalidInput {
            field: super::fci::OUTPUT.into(),
            message: format!(
                "the vendored fit lists {:?} and this tool's systems are {names:?}; the \
                 envelope would describe molecules the model was not fitted on. Re-run \
                 `calibrate --set fci` and then this command",
                calibration.reactions
            ),
        });
    }
    // One geometry per system: a system measured in two bases is one molecule.
    let mut geometries: Vec<Geometry> = Vec::new();
    for pair in &fitted {
        match geometries.iter_mut().find(|g| g.name == pair.name) {
            Some(known) if known.xyz == pair.geom && known.charge == pair.charge => {
                known.bases.push(pair.basis.to_owned());
            }
            Some(_) => {
                return Err(QError::Internal {
                    location: "calibrate::envelope".into(),
                    message: format!("{} is listed at two different geometries", pair.name),
                });
            }
            None => geometries.push(Geometry {
                name: pair.name.to_owned(),
                charge: pair.charge,
                multiplicity: 1,
                bases: vec![pair.basis.to_owned()],
                xyz: pair.geom.to_owned(),
            }),
        }
    }
    let members = geometries
        .iter()
        .map(|g| {
            io::parse(&g.xyz, io::Format::Xyz, g.charge, g.multiplicity)
                .map(|mol| (g.name.clone(), mol))
        })
        .collect::<Result<Vec<(String, Molecule)>>>()?;
    let mut population = measure(&members)?;
    // Names are all the vendored fit records of its systems, so names are all
    // this can hold them to, and the file says no more than that.
    population.source =
        "tools/calibrate/src/fci.rs, SYSTEMS, listed under `geometries`: held to the vendored \
         fit by system and basis name only. The fit records no geometry, so that these are \
         the geometries it was run at is not verified here; a geometry edited in fci.rs \
         without re-running `calibrate --set fci` would not be detected"
            .into();
    population.source_file = super::fci::OUTPUT.into();
    population.source_blake3 = blake3::hash(&bytes).to_hex().to_string();
    population.selection = format!(
        "the systems inside the fit, held name for name to the calibration's {} fitted \
         system-basis pairs; a system measured and left out of the fit is left out here, and \
         the {} single atoms have no bonded distance",
        names.len(),
        population.monatomic
    );
    population.geometries = geometries;
    Ok(population)
}

/// The document this tool writes, from the files under `root`.
///
/// # Errors
/// An unreadable or malformed source file, a fit whose pairs are not this
/// tool's systems, or a population that cannot be measured.
pub(crate) fn document(root: &Path) -> Result<Document> {
    let mut populations = BTreeMap::new();
    populations.insert(W4_11.to_owned(), w4(root)?);
    populations.insert(FULL_CI.to_owned(), full_ci(root)?);
    Ok(Document {
        schema: SCHEMA.into(),
        engine: env!("CARGO_PKG_VERSION").into(),
        rule: RULE.into(),
        radii: RADII.into(),
        command: COMMAND.into(),
        note: NOTE.into(),
        populations,
    })
}

/// `calibrate geometry-envelope [--check]`.
///
/// # Errors
/// Anything [`document`] refuses, an unknown argument, a write that fails,
/// or — under `--check` — a vendored file that is not what would be written.
pub(crate) fn dispatch(args: &[String]) -> Result<()> {
    let check = match args {
        [_] => false,
        [_, flag] if flag == "--check" => true,
        _ => {
            return Err(QError::InvalidInput {
                field: "argv".into(),
                message: "usage: calibrate geometry-envelope [--check]; no files were written"
                    .into(),
            });
        }
    };
    let root = super::workspace_root()?;
    let document = document(&root)?;
    let json = document.to_json()?;
    // What was just serialized is what the workflow will accept, or nothing
    // is written.
    Document::from_json(&json)?;
    for (name, population) in &document.populations {
        eprintln!(
            "calibrate: {name}: edge ratios {:.4} ({} in {}) to {:.4} ({} in {}) over {} \
             molecules, {} edges, {} element pairs",
            population.ratio_min,
            population.closest.pair,
            population.closest.species,
            population.ratio_max,
            population.widest.pair,
            population.widest.species,
            population.molecules,
            population.edges,
            population.pairs.len()
        );
    }
    let out = root.join(FILE);
    if check {
        let vendored =
            std::fs::read_to_string(&out).map_err(|e| QError::io(out.display().to_string(), &e))?;
        if vendored != json {
            return Err(QError::InvalidInput {
                field: FILE.into(),
                message: "the vendored envelopes are not what this build derives from the \
                          vendored geometries; re-run `calibrate geometry-envelope`"
                    .into(),
            });
        }
        eprintln!("calibrate: {} is current", out.display());
        return Ok(());
    }
    std::fs::write(&out, json).map_err(|e| QError::io(out.display().to_string(), &e))?;
    eprintln!("calibrate: wrote {}", out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether the W4-11 set is absent. It is fetched, not redistributed with the
    /// repository (`tools/calibrate/fetch-w4-11.py`), so a test that needs it
    /// returns early, with a note, where it is missing.
    fn w4_11_absent() -> bool {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../data/benchmarks/w4-11.json"
        );
        let absent = !std::path::Path::new(path).is_file();
        if absent {
            eprintln!(
                "skipped: {path} is absent; python3 tools/calibrate/fetch-w4-11.py fetches it"
            );
        }
        absent
    }

    /// **The vendored file is what this tool writes today**, byte for byte:
    /// from the W4-11 file as vendored, the systems in `fci.rs` as they stand
    /// and the workflow's own measurement. A geometry, a radius or the rule
    /// changing without the file being re-derived fails here.
    #[test]
    fn the_vendored_envelopes_are_what_this_tool_writes() {
        if w4_11_absent() {
            return;
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let derived = document(&root).expect("derive").to_json().expect("json");
        let vendored = std::fs::read_to_string(root.join(FILE)).expect("vendored file");
        assert_eq!(vendored, derived);
    }

    /// Anything but the bare command or `--check` is refused before a file is
    /// touched.
    #[test]
    fn stray_arguments_are_refused() {
        for args in [
            vec!["geometry-envelope", "--chekc"],
            vec!["geometry-envelope", "--check", "extra"],
        ] {
            let args: Vec<String> = args.into_iter().map(str::to_owned).collect();
            let error = dispatch(&args).expect_err("refused");
            assert!(error.to_string().contains("no files were written"));
        }
    }
}
