//! A benchmark set the user holds, measured at the contract's reference rung.
//!
//! `calibrate ingest-set <benchmark.json> <new-calibration.json>` does to a
//! `benchmark/0.1` file named on the command line what `w4.rs` does to the
//! vendored W4-11: every species runs at the top of the ladder, each reaction
//! energy is formed from the totals, and the residuals against the file's
//! reference values are fitted and written as a `calibration/0.1` document.
//! The job and the reaction sum are `w4.rs`'s own, shared rather than copied.
//!
//! Nothing is downloaded and nothing is vendored. `data/benchmarks/manifest.toml`
//! leaves the rest of GMTKN55 out because its redistribution terms are not
//! settled; this is the route for a set whose holder may use it and this
//! repository may not ship it. The file stays where its holder put it, and what
//! is recorded of it is its name and the BLAKE3 hash of its bytes.
//!
//! # What is refused before chemistry, and what cannot be
//!
//! A typo in a coefficient produces a residual that is enormous and entirely
//! fictional, and a species that fails an hour in costs the hour. So what can
//! be known without a calculation is checked first: the file's size and
//! counts, the schema and units, duplicate or unused species, a geometry that
//! is not XYZ alone or has two atoms in one place, a reaction naming a species
//! the file does not define, a reaction that does not conserve every element
//! and the charge, an element the rung's basis sets do not cover, a coverage
//! the number of reactions cannot support, an output path that already exists
//! or whose directory does not, and a checkpoint that is not this run's. Every
//! species is then planned against the memory ceiling, and the output's
//! directory and the checkpoint are written to once, before the first one runs.
//!
//! What a calculation alone can show is not known until that species' turn: a
//! geometry that parses and does not converge fails there, after the species
//! before it have run. Those totals are in the checkpoint for a rerun of the
//! same file; a corrected file is another set by its hash and starts again.
//!
//! Charge conservation is a limit as well as a check. An ionization potential
//! or an electron affinity changes the total charge, and there is no species
//! to carry the electron: sets of those cannot be written in this form and are
//! refused, as is any species beyond radon, the end of the element table.
//! (A proton affinity can be written. The bare proton is a species of charge
//! +1 with no electrons, and its total is exactly zero.)
//!
//! # Nothing is dropped
//!
//! A species that fails, does not converge or returns a non-finite energy stops
//! the run with its name. A calibration over the species that happened to work
//! would be biased toward them, so there is no partial fit. The totals that
//! did land are kept in a checkpoint keyed by the hash of this executable and
//! of the set file, and the next run resumes from it; a rebuilt tool or an
//! edited set starts again, because either can change a total.
//!
//! # What the output is not
//!
//! A tool artifact. The accuracy contract reads the calibrations embedded in
//! the build and never this file, and `task.split_calibration` binds same-basis
//! total energies, which a reaction-energy residual is not. It feeds
//! `calibrate split` and `verify-split` unchanged, inside split's own limit of
//! one MiB of observation names. The fit is the same-sample
//! empirical interval of `qemicore_uq::conformal`, not a held-out one, and the
//! reference values are the file's declarations: this tool checks that the
//! reactions balance, not that the numbers are right.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_basis::auto::ladder;
use qemicore_common::ctx::Ctx;
use qemicore_common::error::Severity;
use qemicore_common::hash::content_hash;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::Status;
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_mol::io::{self, Format};
use qemicore_uq::calibration::split::MAX_JSON_BYTES;
use qemicore_uq::calibration::{Calibration, ErrorModel};
use qemicore_workflow::contract::{Rung, reference_rung};
use serde::{Deserialize, Serialize};

#[cfg(test)]
mod tests;

/// The set schema this reads: the one `data/benchmarks/w4-11.json` is written in.
const SET_SCHEMA: &str = "benchmark/0.1";
/// The only unit a `benchmark/0.1` reference value is read in.
const UNITS: &str = "kcal/mol";
/// Schema of the record this adds beside the calibration.
const RECORD_SCHEMA: &str = "benchmark-ingest/1";
/// Schema of the resumable checkpoint.
const CHECKPOINT_SCHEMA: &str = "benchmark-ingest-checkpoint/1";
/// What the default checkpoint path appends to the set file's path.
const CHECKPOINT_SUFFIX: &str = ".ingest-checkpoint.json";

/// The largest set file read. W4-11 with its geometries is 56 kB.
const MAX_SET_BYTES: usize = 8 << 20;
/// The largest checkpoint written or read back.
const MAX_CHECKPOINT_BYTES: usize = 8 << 20;
/// The largest calibration written: what `calibrate split` will read.
const MAX_OUTPUT_BYTES: usize = MAX_JSON_BYTES;
const MAX_SPECIES: usize = 4096;
const MAX_REACTIONS: usize = 8192;
/// Species one reaction may name.
const MAX_TERMS: usize = 32;
/// The largest stoichiometric coefficient, in magnitude.
const MAX_COEFFICIENT: i32 = 1024;
const MAX_NAME_BYTES: usize = 256;
const MAX_GEOMETRY_BYTES: usize = 16_384;
/// Missing species/basis pairs listed in one refusal before the rest are counted.
const MAX_LISTED: usize = 16;

// A set inside the limits above cannot produce a file over the ones it is
// written under, so neither refusal can come after the species have run. The
// output repeats the file's names and provenance once, and adds the set name,
// a residual and a line of syntax per reaction and a record per species; the
// checkpoint is a record per species. Names are free of control characters,
// so escaping at most doubles them. (A species raising dozens of distinct
// warning codes could still outgrow its allowance; the checks at the writes
// stay for that.)
const _: () = assert!(
    MAX_SET_BYTES
        + MAX_REACTIONS * (2 * MAX_NAME_BYTES + 96)
        + MAX_SPECIES * (2 * MAX_NAME_BYTES + 512)
        + (64 << 10)
        <= MAX_OUTPUT_BYTES
);
const _: () =
    assert!(MAX_SPECIES * (2 * MAX_NAME_BYTES + 512) + (64 << 10) <= MAX_CHECKPOINT_BYTES);

/// Warnings every job at this rung carries about its own error budget: how far
/// the benchmark statistics embedded in the build transfer to that molecule. A
/// total measured for a calibration does not use that budget, so these two are
/// not recorded and a recorded warning is one about the calculation itself.
const BUDGET_WARNINGS: [&str; 2] = ["CALIBRATION_UNVERIFIED", "CALIBRATION_OUT_OF_DOMAIN"];

/// What `calibrate split` allows the names of a source and its plan together
/// (`MAX_METADATA` in `qemicore_uq::calibration::split`, private there). A plan
/// has to place every reaction, naming it in a partition and in the group map,
/// so each reaction name counts three times against this.
const SPLIT_NAME_BUDGET: usize = 1 << 20;

/// The ceiling `w4.rs` runs the same jobs under.
const MEMORY_LIMIT: u64 = 4 << 30;

const USAGE: &str = "usage: calibrate ingest-set <benchmark.json> <new-calibration.json> \
                     [--coverage c] [--checkpoint <path>]";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Set {
    schema: String,
    name: String,
    /// What a reaction energy of this set is, e.g. `"total atomization energy"`;
    /// it becomes the model's `quantity`, which a split request must match.
    quantity: String,
    units: String,
    // Provenance as the holder wrote it, in the vendored file's layout. Copied
    // into the record unread, so the citation and the terms travel with the
    // residuals that were measured against the set.
    #[serde(default)]
    upstream: Option<String>,
    #[serde(default)]
    retrieved: Option<String>,
    #[serde(default)]
    citation: Option<Vec<String>>,
    #[serde(default)]
    license_note: Option<String>,
    species: Vec<Species>,
    reactions: Vec<Reaction>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Species {
    name: String,
    charge: i32,
    multiplicity: u32,
    /// Optional atom count; when present it must be the geometry's.
    #[serde(default)]
    atoms: Option<usize>,
    /// Plain or counted XYZ in Angstrom.
    xyz: String,
}

/// Products positive, reactants negative, the energy in the set's units.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reaction {
    index: u32,
    systems: Vec<String>,
    stoichiometry: Vec<i32>,
    reference_kcal_mol: f64,
}

/// One species' measured total, and what identifies the job that produced it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Measured {
    run_id: String,
    total: f64,
    /// Codes of the warnings the job raised above informational severity,
    /// less [`BUDGET_WARNINGS`]. Recorded rather than refused: the vendored
    /// W4-11 calibration was measured the same way, and here a reader sees them.
    warnings: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    schema: String,
    executable_hash: String,
    set_hash: String,
    level: String,
    digest: String,
    totals: BTreeMap<String, Measured>,
}

/// The calibration with the record of how it was measured beside it.
/// `Calibration::from_json` ignores the extra block, so `calibrate split`
/// reads this file as it reads any other calibration.
#[derive(Serialize)]
struct Document<'a> {
    #[serde(flatten)]
    calibration: &'a Calibration,
    ingest: Record<'a>,
}

#[derive(Serialize)]
struct Record<'a> {
    schema: &'static str,
    /// Always false: a same-sample fit certifies nothing about a new job.
    coverage_verified: bool,
    set_name: &'a str,
    set_schema: &'static str,
    /// BLAKE3 of the set file's bytes, as `b3sum` prints it.
    set_blake3: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    set_upstream: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    set_retrieved: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    set_citation: Option<&'a [String]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    set_license_note: Option<&'a str>,
    level: &'a str,
    fock: &'static str,
    /// BLAKE3 of the executable that measured the totals.
    executable_blake3: &'a str,
    species: BTreeMap<&'a str, SpeciesRecord<'a>>,
}

#[derive(Serialize)]
struct SpeciesRecord<'a> {
    charge: i32,
    multiplicity: u32,
    #[serde(flatten)]
    measured: &'a Measured,
}

struct Arguments {
    set: PathBuf,
    output: PathBuf,
    checkpoint: PathBuf,
    coverage: f64,
}

/// A species' job and the identity its plan gives it.
struct Planned {
    spec: JobSpec,
    run_id: String,
}

fn refuse(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

pub(super) fn dispatch(args: &[String]) -> Result<()> {
    let arguments = arguments(args)?;
    let ctx = Ctx::new().with_memory_limit(MEMORY_LIMIT);
    // Admission for the bounded input text, then for the parsed set, the
    // checkpoint and the serialized output, held while the jobs run in the rest.
    let _input = ctx.reserve_memory(MAX_SET_BYTES as u64)?;
    refuse_missing_directory(&arguments.output)?;
    refuse_existing(&arguments.output)?;
    let bytes = read_bounded(&arguments.set, MAX_SET_BYTES, "benchmark")?;
    let _records = ctx.reserve_memory(
        (bytes.len() as u64 * 32 + (MAX_OUTPUT_BYTES + MAX_CHECKPOINT_BYTES) as u64 + (32 << 20))
            .next_multiple_of(1 << 20),
    )?;
    let text = ingest(
        &ctx,
        &bytes,
        &arguments.output,
        &arguments.checkpoint,
        arguments.coverage,
    )?;
    write_new(&ctx, &arguments.output, &text)?;
    eprintln!(
        "calibrate: wrote {}; a tool artifact, not read by the accuracy contract; \
         coverage_verified=false",
        arguments.output.display()
    );
    Ok(())
}

fn arguments(args: &[String]) -> Result<Arguments> {
    let invalid = |message: String| refuse("argv", message);
    let [command, set, output, options @ ..] = args else {
        return Err(invalid(USAGE.into()));
    };
    if command != "ingest-set" || set.starts_with("--") || output.starts_with("--") {
        return Err(invalid(USAGE.into()));
    }
    let mut coverage = None;
    let mut checkpoint = None;
    let mut options = options.iter();
    while let Some(flag) = options.next() {
        if !["--coverage", "--checkpoint"].contains(&flag.as_str()) {
            return Err(invalid(format!("unknown option {flag:?}; {USAGE}")));
        }
        let value = options
            .next()
            .filter(|v| !v.starts_with("--"))
            .ok_or_else(|| invalid(format!("{flag} requires a value")))?;
        let repeated = if flag == "--coverage" {
            coverage.replace(super::parse_coverage(value)?).is_some()
        } else {
            checkpoint.replace(PathBuf::from(value)).is_some()
        };
        if repeated {
            return Err(invalid(format!("duplicate option {flag}")));
        }
    }
    let set = PathBuf::from(set);
    let output = PathBuf::from(output);
    let checkpoint = checkpoint.unwrap_or_else(|| {
        let mut path = set.clone().into_os_string();
        path.push(CHECKPOINT_SUFFIX);
        PathBuf::from(path)
    });
    // Compared as the file system resolves them, not as typed: `out.json` and
    // `./out.json` are one file, and a checkpoint written there would be found
    // in the output's place after every species had run.
    let (at_set, at_output, at_checkpoint) =
        (resolved(&set), resolved(&output), resolved(&checkpoint));
    if at_checkpoint == at_output || at_checkpoint == at_set || at_output == at_set {
        return Err(invalid(
            "the set, the output and the checkpoint must be three different paths".into(),
        ));
    }
    Ok(Arguments {
        set,
        output,
        checkpoint,
        coverage: coverage.unwrap_or(super::COVERAGE),
    })
}

/// A path as the file system will resolve it, as far as that can be known
/// before the file exists: its directory with symbolic links and `..`
/// resolved, and its name. A directory that does not exist resolves to
/// nothing and the path stands as written from the working directory; the
/// output is refused for that on its own account.
///
/// Two names for one file that differ in another way (letter case on a file
/// system that folds it, a hard link) are not seen here. [`prepare`] looks
/// again once the checkpoint is on disk.
fn resolved(path: &Path) -> PathBuf {
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    match (absolute.parent(), absolute.file_name()) {
        (Some(parent), Some(name)) => parent
            .canonicalize()
            .map_or_else(|_| absolute.clone(), |parent| parent.join(name)),
        _ => absolute,
    }
}

/// The directory a path names a file in; the working directory for a bare name.
fn directory(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

/// The output's directory exists. This tool creates one file there and no
/// directory, and would otherwise find that out after the last species.
fn refuse_missing_directory(output: &Path) -> Result<()> {
    let parent = directory(output);
    let not_there = |why: &str| {
        refuse(
            "argv",
            format!(
                "{} {why}, so {} cannot be created in it; the output's directory is not \
                 made by this tool",
                parent.display(),
                output.display()
            ),
        )
    };
    match std::fs::metadata(parent) {
        Ok(metadata) if metadata.is_dir() => Ok(()),
        Ok(_) => Err(not_there("is not a directory")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(not_there("does not exist")),
        Err(e) => Err(QError::io(parent.display().to_string(), &e)),
    }
}

/// A file can be created beside the output: tried with one that is removed at
/// once, because a directory's permissions are known only by using them.
fn refuse_unwritable_directory(output: &Path) -> Result<()> {
    let mut probe = output.as_os_str().to_owned();
    probe.push(format!(".{}.tmp", std::process::id()));
    let probe = PathBuf::from(probe);
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
        .map_err(|e| {
            refuse(
                "argv",
                format!(
                    "a file cannot be created beside {} ({e}); no species was run",
                    output.display()
                ),
            )
        })?;
    std::fs::remove_file(&probe).map_err(|e| QError::io(probe.display().to_string(), &e))
}

/// The output is a new path: an existing file, directory or symlink is refused
/// here, before an hour of jobs, and again atomically when it is written.
fn refuse_existing(output: &Path) -> Result<()> {
    match std::fs::symlink_metadata(output) {
        Ok(_) => Err(refuse(
            "argv",
            format!(
                "{} already exists; the calibration is written to a new path and nothing \
                 is overwritten",
                output.display()
            ),
        )),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(QError::io(output.display().to_string(), &e)),
    }
}

fn read_bounded(path: &Path, limit: usize, field: &str) -> Result<Vec<u8>> {
    let shown = path.display().to_string();
    let file = File::open(path).map_err(|e| QError::io(shown.clone(), &e))?;
    let metadata = file.metadata().map_err(|e| QError::io(shown.clone(), &e))?;
    let oversized = || {
        refuse(
            field,
            format!(
                "{shown} must be a regular file of at most {} MiB",
                limit >> 20
            ),
        )
    };
    if !metadata.is_file() || metadata.len() > limit as u64 {
        return Err(oversized());
    }
    let mut bytes = Vec::new();
    file.take(limit as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| QError::io(shown.clone(), &e))?;
    if bytes.len() > limit {
        return Err(oversized());
    }
    Ok(bytes)
}

fn parse(bytes: &[u8]) -> Result<Set> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| refuse("benchmark", format!("not UTF-8 text: {e}")))?;
    serde_json::from_str(text).map_err(|e| {
        refuse(
            "benchmark",
            format!("not a {SET_SCHEMA} benchmark set: {e}"),
        )
    })
}

/// A name that is recorded and compared byte for byte: non-empty, bounded, and
/// free of the whitespace and control characters that make two names look alike.
fn label(field: &str, value: &str, spaces: bool) -> Result<()> {
    let bad = |c: char| c.is_control() || (c.is_whitespace() && !(spaces && c == ' '));
    if value.is_empty()
        || value.len() > MAX_NAME_BYTES
        || value.trim() != value
        || value.chars().any(bad)
    {
        return Err(refuse(
            field,
            format!(
                "{value:?} must be 1 to {MAX_NAME_BYTES} bytes without control characters, \
                 surrounding whitespace{}",
                if spaces { "" } else { " or inner whitespace" }
            ),
        ));
    }
    Ok(())
}

/// The basis sets the rung runs: one, or the rungs of its ladder.
fn bases(rung: &Rung) -> Result<Vec<&'static str>> {
    Ok(match ladder::parse(rung.basis)? {
        Some(rungs) => rungs.iter().map(|r| r.basis).collect(),
        None => vec![rung.basis],
    })
}

/// What balance and basis coverage need of a species.
struct Checked {
    molecule: Molecule,
    /// Atoms by atomic number, so `CL` and `Cl` are one element.
    counts: BTreeMap<u32, i64>,
    charge: i64,
}

/// Everything about the file that can be wrong without running a calculation.
///
/// # Errors
/// The refusals of the module note, each naming the species or reaction.
fn validate(set: &Set, rung: &Rung, coverage: f64) -> Result<()> {
    header(set)?;
    let species = species(set)?;
    reactions(set, &species)?;
    basis_coverage(set, &species, rung)?;
    // The rank rule on placeholder residuals: too few reactions for the
    // coverage is known now. These zeros are never fitted or published.
    qemicore_uq::interval(&vec![0.0; set.reactions.len()], coverage)?;
    Ok(())
}

fn header(set: &Set) -> Result<()> {
    if set.schema != SET_SCHEMA {
        return Err(refuse(
            "benchmark.schema",
            format!("expected {SET_SCHEMA:?}, got {:?}", set.schema),
        ));
    }
    label("benchmark.name", &set.name, true)?;
    label("benchmark.quantity", &set.quantity, true)?;
    if set.units != UNITS {
        return Err(refuse(
            "benchmark.units",
            format!(
                "reference values are read as {UNITS:?} and nothing is converted; got {:?}",
                set.units
            ),
        ));
    }
    if set.species.is_empty() || set.species.len() > MAX_SPECIES {
        return Err(refuse(
            "benchmark.species",
            format!("{} species; 1 to {MAX_SPECIES} are read", set.species.len()),
        ));
    }
    if set.reactions.is_empty() || set.reactions.len() > MAX_REACTIONS {
        return Err(refuse(
            "benchmark.reactions",
            format!(
                "{} reactions; 1 to {MAX_REACTIONS} are read",
                set.reactions.len()
            ),
        ));
    }
    Ok(())
}

/// Every species parsed as the molecule its job will be, under a unique name.
fn species(set: &Set) -> Result<BTreeMap<&str, Checked>> {
    let mut known = BTreeMap::new();
    for species in &set.species {
        label("benchmark.species.name", &species.name, false)?;
        let field = format!("benchmark.species[{}]", species.name);
        if species.xyz.len() > MAX_GEOMETRY_BYTES {
            return Err(refuse(
                &field,
                format!("geometry over {MAX_GEOMETRY_BYTES} bytes"),
            ));
        }
        // The job carries no `mol.format`, as the W4-11 jobs did not, so the
        // executor classifies this text itself. It has to come out XYZ there
        // for the molecule checked here to be the molecule that runs.
        let found = Format::classify(&species.xyz);
        if !matches!(found, Ok(Format::Xyz)) {
            return Err(refuse(
                &field,
                format!(
                    "the geometry is not recognised as XYZ and nothing else ({}). Its job is \
                     sent without a format and {SET_SCHEMA} has no field for one: write plain \
                     or counted XYZ, and keep the comment line of a counted block from \
                     beginning ATOM, HETATM, MODEL or HEADER or holding `M  END`, `$$$$` or \
                     `@<TRIPOS>`",
                    match found {
                        Ok(other) => format!("it reads as {other:?}"),
                        Err(_) => "it matches no structure format, or more than one".into(),
                    }
                ),
            ));
        }
        let molecule = io::parse(
            &species.xyz,
            Format::Xyz,
            species.charge,
            species.multiplicity,
        )
        .map_err(|e| refuse(&field, e.to_string()))?;
        // The executor's own refusal of two atoms in one place, made here
        // instead of at this species' turn.
        molecule
            .nuclear_repulsion()
            .map_err(|e| refuse(&field, e.to_string()))?;
        if let Some(atoms) = species.atoms.filter(|atoms| *atoms != molecule.len()) {
            return Err(refuse(
                &field,
                format!(
                    "declares {atoms} atoms and its geometry has {}",
                    molecule.len()
                ),
            ));
        }
        let mut counts = BTreeMap::new();
        for atom in &molecule.atoms {
            *counts.entry(atom.z).or_insert(0_i64) += 1;
        }
        let checked = Checked {
            molecule,
            counts,
            charge: i64::from(species.charge),
        };
        if known.insert(species.name.as_str(), checked).is_some() {
            return Err(refuse(
                "benchmark.species",
                format!("duplicate species {:?}", species.name),
            ));
        }
    }
    Ok(known)
}

/// Every reaction over known species, conserving each element and the charge
/// (and so the electrons), and every species in at least one of them.
fn reactions(set: &Set, known: &BTreeMap<&str, Checked>) -> Result<()> {
    let mut indices = BTreeSet::new();
    let mut used = BTreeSet::new();
    for reaction in &set.reactions {
        let field = format!("benchmark.reactions[#{}]", reaction.index);
        if !indices.insert(reaction.index) {
            return Err(refuse(
                "benchmark.reactions",
                format!("duplicate reaction index {}", reaction.index),
            ));
        }
        if reaction.systems.is_empty()
            || reaction.systems.len() > MAX_TERMS
            || reaction.systems.len() != reaction.stoichiometry.len()
        {
            return Err(refuse(
                &field,
                format!(
                    "{} systems and {} coefficients; they pair one to one, 1 to {MAX_TERMS}",
                    reaction.systems.len(),
                    reaction.stoichiometry.len()
                ),
            ));
        }
        if !reaction.reference_kcal_mol.is_finite() {
            return Err(refuse(&field, "non-finite reference value"));
        }
        let mut net: BTreeMap<u32, i64> = BTreeMap::new();
        let mut charge = 0_i64;
        let mut named = BTreeSet::new();
        for (name, &coefficient) in reaction.systems.iter().zip(&reaction.stoichiometry) {
            let Some(species) = known.get(name.as_str()) else {
                return Err(refuse(&field, format!("unknown species {name:?}")));
            };
            if !named.insert(name.as_str()) {
                return Err(refuse(&field, format!("names {name:?} twice")));
            }
            if coefficient == 0 || coefficient.unsigned_abs() > MAX_COEFFICIENT.unsigned_abs() {
                return Err(refuse(
                    &field,
                    format!(
                        "coefficient {coefficient} of {name:?}; non-zero and at most \
                         {MAX_COEFFICIENT} in magnitude"
                    ),
                ));
            }
            for (&z, &count) in &species.counts {
                *net.entry(z).or_insert(0) += i64::from(coefficient) * count;
            }
            charge += i64::from(coefficient) * species.charge;
            used.insert(name.as_str());
        }
        let mut excess = String::new();
        for (&z, &n) in net.iter().filter(|(_, n)| **n != 0) {
            let symbol = qemicore_mol::element::symbol(z).unwrap_or("?");
            let _ = write!(excess, " {symbol}:{n:+}");
        }
        if charge != 0 {
            let _ = write!(excess, " charge:{charge:+}");
        }
        if !excess.is_empty() {
            return Err(refuse(
                &field,
                format!(
                    "{} is not balanced; products minus reactants leave{excess}",
                    reaction.systems.join(" ")
                ),
            ));
        }
    }
    if let Some(unused) = set
        .species
        .iter()
        .find(|species| !used.contains(species.name.as_str()))
    {
        return Err(refuse(
            "benchmark.species",
            format!(
                "{:?} is in no reaction; it would be run and then left out, so remove it \
                 or add its reaction",
                unused.name
            ),
        ));
    }
    Ok(())
}

/// An element the rung has no basis for fails here in milliseconds and would
/// fail after every species before it otherwise.
fn basis_coverage(set: &Set, known: &BTreeMap<&str, Checked>, rung: &Rung) -> Result<()> {
    let bases = bases(rung)?;
    let mut missing = Vec::new();
    for species in &set.species {
        let Some(checked) = known.get(species.name.as_str()) else {
            continue;
        };
        for basis in &bases {
            if let Err(error) = BasisSet::build(basis, &checked.molecule) {
                missing.push(format!("{}/{basis}: {error}", species.name));
            }
        }
    }
    if missing.is_empty() {
        return Ok(());
    }
    let more = missing.len().saturating_sub(MAX_LISTED);
    let mut hint = missing[..missing.len().min(MAX_LISTED)].join("; ");
    if more > 0 {
        let _ = write!(hint, "; and {more} more");
    }
    Err(QError::Unsupported {
        what: format!(
            "{} species/basis pairs of benchmark set {:?} at {}",
            missing.len(),
            set.name,
            Calibration::key(rung.method, rung.basis)
        ),
        hint: Some(hint),
    })
}

/// Every species as its job, admitted against the memory ceiling before any runs.
fn plan(ctx: &Ctx, set: &Set, rung: &Rung) -> Result<Vec<Planned>> {
    let mut planned = Vec::with_capacity(set.species.len());
    for species in &set.species {
        ctx.check_cancelled()?;
        let field = format!("benchmark.species[{}]", species.name);
        let spec = super::w4::job(&species.xyz, species.charge, species.multiplicity, rung)
            .map_err(|e| refuse(&field, e.to_string()))?;
        let plan = qemicore_workflow::plan_with_ctx(ctx, &spec)
            .map_err(|e| refuse(&field, format!("cannot be planned: {e}")))?;
        if !plan.memory.fits || ctx.memory().check(plan.memory.required_bytes).is_err() {
            return Err(refuse(
                &field,
                format!(
                    "needs {} bytes, over what the {} GiB ceiling of this tool leaves; \
                     nothing was run",
                    plan.memory.required_bytes,
                    MEMORY_LIMIT >> 30
                ),
            ));
        }
        planned.push(Planned {
            spec,
            run_id: plan.run_id,
        });
    }
    Ok(planned)
}

/// BLAKE3 of the running executable, as `b3sum` prints it.
fn executable_hash(ctx: &Ctx) -> Result<String> {
    let path = std::env::current_exe().map_err(|e| QError::io("current executable", &e))?;
    let mut file = File::open(&path).map_err(|e| QError::io(path.display().to_string(), &e))?;
    let mut hash = blake3::Hasher::new();
    let mut buffer = [0_u8; 16_384];
    loop {
        ctx.check_cancelled()?;
        let count = file
            .read(&mut buffer)
            .map_err(|e| QError::io(path.display().to_string(), &e))?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(hash.finalize().to_hex().to_string())
}

fn digest(totals: &BTreeMap<String, Measured>) -> Result<String> {
    Ok(content_hash(totals, CHECKPOINT_SCHEMA)?.to_string())
}

/// The totals a previous run of this executable on this set left behind.
///
/// A checkpoint for another executable, set or level is stale and is started
/// again. A file that is not a checkpoint at all, or one whose totals do not
/// match their digest, is refused: the path may be a mistake, and overwriting
/// what is there would be this tool destroying a file it did not write.
fn load(path: &Path, executable: &str, set_hash: &str, level: &str) -> Result<Checkpoint> {
    let fresh = || Checkpoint {
        schema: CHECKPOINT_SCHEMA.into(),
        executable_hash: executable.into(),
        set_hash: set_hash.into(),
        level: level.into(),
        digest: String::new(),
        totals: BTreeMap::new(),
    };
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(fresh()),
        Err(e) => return Err(QError::io(path.display().to_string(), &e)),
        Ok(_) => {}
    }
    let not_ours = |why: String| {
        refuse(
            "checkpoint",
            format!(
                "{} is not a usable {CHECKPOINT_SCHEMA} checkpoint ({why}); it is left \
                 untouched, so remove it or name another with --checkpoint",
                path.display()
            ),
        )
    };
    let bytes = read_bounded(path, MAX_CHECKPOINT_BYTES, "checkpoint")?;
    let found: Checkpoint = serde_json::from_slice(&bytes).map_err(|e| not_ours(e.to_string()))?;
    if found.schema != CHECKPOINT_SCHEMA {
        return Err(not_ours(format!("schema {:?}", found.schema)));
    }
    if found.digest != digest(&found.totals)? {
        return Err(not_ours("its totals do not match its digest".into()));
    }
    if found.executable_hash != executable || found.set_hash != set_hash || found.level != level {
        eprintln!(
            "calibrate: {} was measured by another build, on another set or at another \
             level; starting again",
            path.display()
        );
        return Ok(fresh());
    }
    Ok(found)
}

/// Replace the checkpoint atomically: a run killed mid-write leaves the last
/// complete one, not half of the next.
fn save(path: &Path, checkpoint: &mut Checkpoint) -> Result<()> {
    checkpoint.digest = digest(&checkpoint.totals)?;
    let text = serde_json::to_string(checkpoint).map_err(|e| QError::Internal {
        location: "calibrate::ingest".into(),
        message: e.to_string(),
    })?;
    if text.len() > MAX_CHECKPOINT_BYTES {
        return Err(refuse(
            "checkpoint",
            format!("exceeds {} MiB", MAX_CHECKPOINT_BYTES >> 20),
        ));
    }
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(format!(".{}.tmp", std::process::id()));
    let temporary = PathBuf::from(temporary);
    let shown = temporary.display().to_string();
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|e| QError::io(shown.clone(), &e))?;
    let written = file
        .write_all(text.as_bytes())
        .and_then(|()| file.write_all(b"\n"))
        .and_then(|()| file.sync_all())
        .map_err(|e| QError::io(shown, &e));
    drop(file);
    written
        .and_then(|()| {
            std::fs::rename(&temporary, path)
                .map_err(|e| QError::io(path.display().to_string(), &e))
        })
        .inspect_err(|_| {
            // The temporary is this call's own; the checkpoint is as it was.
            let _ = std::fs::remove_file(&temporary);
        })
}

/// Run one species. A result that is not a converged, finite energy of the
/// planned job is an error naming the species, never a missing sample.
fn measure(ctx: &Ctx, species: &Species, planned: &Planned, level: &str) -> Result<Measured> {
    let failed = |why: String| {
        refuse(
            &format!("benchmark.species[{}]", species.name),
            format!(
                "{level} {why}; no calibration is written and no species is left out. \
                 The checkpoint keeps the totals that landed for a rerun of this same \
                 file; an edited file is another set and starts again"
            ),
        )
    };
    let result = qemicore_workflow::execute(ctx, &planned.spec)
        .map_err(|e| failed(format!("was refused: {e}")))?;
    if let Some(error) = result.error {
        return Err(failed(format!("failed: {error}")));
    }
    if result.status == Status::Fail || !result.diag.converged {
        return Err(failed("did not converge".into()));
    }
    if !result.energy.total.is_finite() {
        return Err(failed("returned a non-finite energy".into()));
    }
    if result.run.id != planned.run_id {
        return Err(QError::Internal {
            location: "calibrate::ingest".into(),
            message: format!(
                "{} ran as {} and was planned as {}",
                species.name, result.run.id, planned.run_id
            ),
        });
    }
    let warnings: Vec<String> = result
        .warnings
        .iter()
        .filter(|warning| {
            warning.severity != Severity::Info && !BUDGET_WARNINGS.contains(&warning.code.as_str())
        })
        .map(|warning| warning.code.clone())
        .collect();
    if !warnings.is_empty() {
        eprintln!(
            "calibrate: {} completed with warnings, recorded beside its total: {}",
            species.name,
            warnings.join(", ")
        );
    }
    Ok(Measured {
        run_id: result.run.id,
        total: result.energy.total,
        warnings,
    })
}

/// The bytes the reaction names of the output will hold, as [`residuals`]
/// writes them: `<set name> #<index> <systems>`.
fn reaction_name_bytes(set: &Set) -> usize {
    set.reactions
        .iter()
        .map(|reaction| {
            let systems: usize = reaction.systems.iter().map(String::len).sum();
            set.name.len()
                + " #".len()
                + reaction.index.to_string().len()
                + reaction.systems.len()
                + systems
        })
        .sum()
}

/// Every total the checkpoint holds is one of this set's species, measured by
/// the job that species was planned as. The header already says the same
/// executable and the same set bytes, so anything else means the checkpoint is
/// not what its header says, and it is refused before it is written to.
fn refuse_foreign_totals(
    set: &Set,
    planned: &[Planned],
    checkpoint: &Checkpoint,
    path: &Path,
) -> Result<()> {
    let foreign = |name: &str| {
        refuse(
            "checkpoint",
            format!(
                "{} holds a total for {name:?} from another job; it is left untouched, so \
                 remove it or name another with --checkpoint",
                path.display()
            ),
        )
    };
    let jobs: BTreeMap<&str, &str> = set
        .species
        .iter()
        .zip(planned)
        .map(|(species, planned)| (species.name.as_str(), planned.run_id.as_str()))
        .collect();
    for (name, found) in &checkpoint.totals {
        if jobs.get(name.as_str()) != Some(&found.run_id.as_str()) || !found.total.is_finite() {
            return Err(foreign(name));
        }
    }
    Ok(())
}

/// The two places this run writes to, tried before the first species: a file
/// can be created beside the output, and the checkpoint can be replaced.
///
/// A run with nothing left to measure writes no checkpoint, so a finished one
/// can be refitted at another coverage from a directory that is read-only.
fn prepare(
    set: &Set,
    planned: &[Planned],
    checkpoint: &mut Checkpoint,
    checkpoint_path: &Path,
    output: &Path,
) -> Result<()> {
    refuse_foreign_totals(set, planned, checkpoint, checkpoint_path)?;
    refuse_unwritable_directory(output)?;
    if set
        .species
        .iter()
        .all(|species| checkpoint.totals.contains_key(&species.name))
    {
        return Ok(());
    }
    save(checkpoint_path, checkpoint).map_err(|e| {
        refuse(
            "checkpoint",
            format!(
                "{} cannot be written ({e}); no species was run. Name a writable place with \
                 --checkpoint",
                checkpoint_path.display()
            ),
        )
    })?;
    // Two names for one file that `resolved` could not see as one.
    if std::fs::symlink_metadata(output).is_ok() {
        return Err(refuse(
            "argv",
            format!(
                "{} exists now that the checkpoint {} has been written: the two name one \
                 file, or something else created it. No species was run; name a different \
                 output or --checkpoint",
                output.display(),
                checkpoint_path.display()
            ),
        ));
    }
    Ok(())
}

/// Check, run or resume, fit: the calibration document as text.
///
/// # Errors
/// Every refusal of the module note; a failed species; a checkpoint that
/// cannot be read or written.
fn ingest(
    ctx: &Ctx,
    bytes: &[u8],
    output: &Path,
    checkpoint_path: &Path,
    coverage: f64,
) -> Result<String> {
    let set = parse(bytes)?;
    let rung = reference_rung();
    let level = Calibration::key(rung.method, rung.basis);
    validate(&set, rung, coverage)?;
    let planned = plan(ctx, &set, rung)?;
    eprintln!(
        "calibrate: {:?} checked: {} species, {} reactions, every reaction balanced, \
         every job planned at {level}",
        set.name,
        set.species.len(),
        set.reactions.len()
    );
    let names = reaction_name_bytes(&set);
    if 3 * names > SPLIT_NAME_BUDGET {
        eprintln!(
            "calibrate: note: the reaction names of this set come to {names} bytes. \
             `calibrate split` allows one MiB for the names of a source and its plan \
             together, and a plan has to name every reaction in a partition and in its \
             group map, three times in all, so split will refuse this output. The \
             calibration itself is unaffected; shorter set and species names lift this"
        );
    }

    let set_hash = blake3::hash(bytes).to_hex().to_string();
    let executable = executable_hash(ctx)?;
    let mut checkpoint = load(checkpoint_path, &executable, &set_hash, &level)?;
    prepare(&set, &planned, &mut checkpoint, checkpoint_path, output)?;
    let started = Instant::now();
    let mut resumed = 0_usize;
    for (k, (species, planned)) in set.species.iter().zip(&planned).enumerate() {
        ctx.check_cancelled()?;
        if checkpoint.totals.contains_key(&species.name) {
            resumed += 1;
            continue;
        }
        let measured = measure(ctx, species, planned, &level)?;
        eprintln!(
            "calibrate: [{:>4}/{}] {:<16} {:>18.10} Ha  ({:.0} s)",
            k + 1,
            set.species.len(),
            species.name,
            measured.total,
            started.elapsed().as_secs_f64()
        );
        checkpoint.totals.insert(species.name.clone(), measured);
        save(checkpoint_path, &mut checkpoint)?;
    }
    eprintln!(
        "calibrate: {resumed} of {} species resumed from {}, {} run",
        set.species.len(),
        checkpoint_path.display(),
        set.species.len() - resumed
    );
    ctx.check_cancelled()?;
    document(
        &set,
        &set_hash,
        &executable,
        rung,
        coverage,
        &checkpoint.totals,
    )
}

/// Each reaction's residual and the name it is recorded under, in file order.
fn residuals(set: &Set, measured: &BTreeMap<String, Measured>) -> Result<(Vec<f64>, Vec<String>)> {
    let totals: BTreeMap<String, f64> = measured
        .iter()
        .map(|(name, measured)| (name.clone(), measured.total))
        .collect();
    let mut residuals = Vec::with_capacity(set.reactions.len());
    let mut names = Vec::with_capacity(set.reactions.len());
    let mut table = String::new();
    for reaction in &set.reactions {
        let computed =
            super::w4::reaction_energy(&reaction.systems, &reaction.stoichiometry, &totals)
                .ok_or_else(|| QError::Internal {
                    location: "calibrate::ingest".into(),
                    message: format!("reaction {} has a species without a total", reaction.index),
                })?;
        // Products minus reactants, the stoichiometry carrying the signs, as
        // `w4.rs` reads the same schema.
        let residual = computed - Energy::kcal_per_mol(reaction.reference_kcal_mol).as_hartree();
        residuals.push(residual);
        names.push(format!(
            "{} #{} {}",
            set.name,
            reaction.index,
            reaction.systems.join(" ")
        ));
        let _ = writeln!(
            table,
            "{:>5} {:<32} {:>10.2} {:>10.2} {:>+9.2}",
            reaction.index,
            reaction.systems.join(" "),
            Energy::hartree(computed).as_kcal_per_mol(),
            reaction.reference_kcal_mol,
            Energy::hartree(residual).as_kcal_per_mol()
        );
    }
    eprintln!(
        "calibrate: {} (kcal/mol): computed, reference, residual\n{table}",
        set.quantity
    );
    Ok((residuals, names))
}

/// The fit and the document, from complete totals.
fn document(
    set: &Set,
    set_hash: &str,
    executable: &str,
    rung: &Rung,
    coverage: f64,
    measured: &BTreeMap<String, Measured>,
) -> Result<String> {
    let level = Calibration::key(rung.method, rung.basis);
    let (residuals, names) = residuals(set, measured)?;
    let model = ErrorModel::fit(
        rung.method,
        rung.basis,
        &set.name,
        &set.quantity,
        residuals,
        coverage,
    )?;
    eprintln!(
        "calibrate: {level} vs {}: median {:+.3} kcal/mol, ±{:.3} at {:.0}% ({} reactions)",
        set.name,
        Energy::hartree(model.median).as_kcal_per_mol(),
        model.half_width_kcal(),
        100.0 * coverage,
        model.residuals.len()
    );
    let calibration = Calibration {
        schema: super::SCHEMA.into(),
        engine: env!("CARGO_PKG_VERSION").into(),
        reference: set.name.clone(),
        reference_note: format!(
            "Benchmark set {:?} supplied as a local {SET_SCHEMA} file (BLAKE3 {set_hash}), not \
             vendored with this engine: {} reactions over {} species, quantity {:?}. The \
             reference values are the file's declarations in {UNITS}; this tool checked that \
             every reaction conserves its elements and charge, not that the values are right. \
             Every species ran at {level}, density-fitted (engine.fock = \"df\", RI-MP2 over \
             the matched RIFIT sets), open shells unrestricted; none failed and none was left \
             out. The interval is a same-sample empirical fit, not a held-out one and not a \
             certificate of coverage for any job. A tool artifact: the accuracy contract reads \
             only the calibrations embedded in the build, and task.split_calibration binds \
             same-basis total energies, which these residuals are not. The residuals and \
             totals recorded here determine the reference values, so this file is covered by \
             whatever terms cover the set.",
            set.name,
            set.reactions.len(),
            set.species.len(),
            set.quantity
        ),
        reactions: names,
        models: BTreeMap::from([(level.clone(), model)]),
    };
    let species = set
        .species
        .iter()
        .map(|species| {
            measured
                .get(&species.name)
                .map(|measured| {
                    (
                        species.name.as_str(),
                        SpeciesRecord {
                            charge: species.charge,
                            multiplicity: species.multiplicity,
                            measured,
                        },
                    )
                })
                .ok_or_else(|| QError::Internal {
                    location: "calibrate::ingest".into(),
                    message: format!("{} has no total", species.name),
                })
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let text = serde_json::to_string_pretty(&Document {
        calibration: &calibration,
        ingest: Record {
            schema: RECORD_SCHEMA,
            coverage_verified: false,
            set_name: &set.name,
            set_schema: SET_SCHEMA,
            set_blake3: set_hash,
            set_upstream: set.upstream.as_deref(),
            set_retrieved: set.retrieved.as_deref(),
            set_citation: set.citation.as_deref(),
            set_license_note: set.license_note.as_deref(),
            level: &level,
            fock: "df",
            executable_blake3: executable,
            species,
        },
    })
    .map_err(|e| QError::Internal {
        location: "calibrate::ingest".into(),
        message: e.to_string(),
    })?;
    Ok(text + "\n")
}

/// Create the output, refusing an existing file, directory or symlink.
fn write_new(ctx: &Ctx, output: &Path, text: &str) -> Result<()> {
    if text.len() > MAX_OUTPUT_BYTES {
        return Err(refuse(
            "argv",
            format!("the calibration exceeds {} MiB", MAX_OUTPUT_BYTES >> 20),
        ));
    }
    ctx.check_cancelled()?;
    let shown = output.display().to_string();
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)
        .map_err(|e| QError::io(shown.clone(), &e))?;
    file.write_all(text.as_bytes())
        .and_then(|()| file.sync_all())
        .map_err(|e| QError::io(shown, &e))
}
