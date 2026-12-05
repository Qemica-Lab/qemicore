//! `calibrate --set w4-11-classes [--check]`: the reference rung's W4-11
//! residuals, already measured and vendored, refitted as held-out models per
//! spin class.
//!
//! # What it reads and what it does not do
//!
//! Three vendored files and nothing else: the set (`w4-11.json`) and the two
//! calibrations `--set w4-11` wrote from it. No species is run, no total is
//! recomputed and no residual is changed or copied: the output carries labels,
//! partitions and summaries, and names the two calibration files as where the
//! numbers are.
//!
//! # How an observation gets its label
//!
//! Not by reading its name. The observations of both calibrations are
//! regenerated from the set by the code that named them, [`super::atomization_name`]
//! and [`super::hydrogenation_name`], each with the species it is about in
//! hand; the regenerated names must be the vendored calibration's, in order,
//! or nothing is written. The label is then the set's own multiplicity for
//! that species, under [`RULE`]: closed-shell exactly when it is one. The
//! formula that groups isomers is counted from the set's geometry.
//!
//! # What is written
//!
//! `data/benchmarks/w4-11-spin-classes.json`, a `class-calibration/1` bundle
//! ([`qemicore_uq::calibration::classed`]). What was serialized is replayed
//! from the vendored calibrations and held to the set before it is written or
//! compared, so the file is never one the workflow would refuse.

use std::collections::BTreeMap;
use std::path::Path;

use qemicore_common::ctx::Ctx;
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use qemicore_uq::Calibration;
use qemicore_uq::calibration::classed::{
    Class, ClassBundle, ClassRecord, Input, Member, PARTITION, Provenance, RULE, Request, Species,
};
use qemicore_uq::estimator::ResidualUnits;

use super::{HYDROGENATION_OUTPUT, OUTPUT as ATOMIZATION_OUTPUT, SET, Set};

/// What this writes.
pub(crate) const OUTPUT: &str = "data/benchmarks/w4-11-spin-classes.json";

/// What the tool writes into the file about itself.
const COMMAND: &str = "cargo run --offline -p calibrate -- --set w4-11-classes";

/// What the file's numbers mean, for a reader who has only the file.
const NOTE: &str = "Held-out models of MP2/cc-pV[DT]Z against W4-11, one per spin class and one \
     pooled, for each of two quantities. An observation is closed-shell exactly when the species \
     it is about has multiplicity 1 in the set, and open-shell otherwise; nothing computed decides \
     a label, and a job's class is decided the same way from its specification alone. Within a \
     class the distinct substrate formulas, sorted bytewise, are dealt in turn one to training, \
     three to calibration and one to validation. The bias is the median of the training \
     residuals; the half-width is the exact-rank order statistic, at the stated coverage, of the \
     largest calibration score per formula; the validation observations fit nothing and are only \
     assessed. No residual is stored here: they are in the two calibration files named under \
     each quantity, and a reader of this file rebuilds every model from them. What this is not: \
     the key was chosen after the pooled W4-11 spread was seen to differ by class, so the choice \
     is not blind even though the key is a property of the specification; the same H2 and \
     hydride totals enter most of the hydrogenation energies, a dependence that formula groups \
     do not remove; a class with too few calibration groups for the coverage has no model and is \
     recorded as unsupported, never given a narrower one; the validation counts are \
     measurements on W4-11 and certify nothing about a job; and a job is one molecule where \
     these are reaction energies. coverage_verified is false.";

pub(super) fn read(root: &Path, file: &str) -> Result<Vec<u8>> {
    let path = root.join(file);
    std::fs::read(&path).map_err(|e| QError::io(path.display().to_string(), &e))
}

pub(super) fn refused(file: &str, message: String) -> QError {
    QError::InvalidInput {
        field: file.into(),
        message,
    }
}

fn calibration(root: &Path, file: &str) -> Result<Calibration> {
    let text = String::from_utf8(read(root, file)?)
        .map_err(|e| refused(file, format!("not UTF-8: {e}")))?;
    let calibration = Calibration::from_json(&text)?;
    if calibration.engine != env!("CARGO_PKG_VERSION") {
        return Err(refused(
            file,
            format!(
                "measured by engine {} and this build is {}; re-run `calibrate --set w4-11` \
                 first",
                calibration.engine,
                env!("CARGO_PKG_VERSION")
            ),
        ));
    }
    Ok(calibration)
}

/// A species' formula: its element counts in bytewise order of the upper-cased
/// symbol, each followed by its count, `C2H4O1` for acetaldehyde. A label for
/// grouping isomers, not Hill notation.
pub(super) fn formula(xyz: &str) -> String {
    use std::fmt::Write as _;
    let mut counts: BTreeMap<String, i32> = BTreeMap::new();
    for (symbol, count) in super::composition(xyz) {
        *counts.entry(symbol.to_ascii_uppercase()).or_insert(0) += count;
    }
    counts
        .into_iter()
        .fold(String::new(), |mut label, (symbol, count)| {
            let _ = write!(label, "{symbol}{count}");
            label
        })
}

/// Every species of the set as the bundle is held to it.
pub(super) fn population(set: &Set) -> BTreeMap<String, Species> {
    set.species
        .iter()
        .map(|species| {
            (
                species.name.clone(),
                Species {
                    multiplicity: species.multiplicity,
                    formula: formula(&species.xyz),
                },
            )
        })
        .collect()
}

/// The members of one calibration: each regenerated observation with the
/// species it is about, held name for name to the vendored file.
pub(super) fn members(
    file: &str,
    vendored: &Calibration,
    regenerated: &[(String, &str)],
    population: &BTreeMap<String, Species>,
) -> Result<Vec<Member>> {
    held_to_names(file, vendored, regenerated)?;
    regenerated
        .iter()
        .map(|(name, substrate)| {
            let species = population.get(*substrate).ok_or_else(|| {
                refused(
                    SET,
                    format!("{name:?} is about {substrate:?}, not a species"),
                )
            })?;
            Member::new(name, substrate, species.multiplicity, &species.formula)
        })
        .collect()
}

/// The regenerated observations are the vendored calibration's, name for name
/// and in order.
pub(super) fn held_to_names(
    file: &str,
    vendored: &Calibration,
    regenerated: &[(String, &str)],
) -> Result<()> {
    let names: Vec<&str> = regenerated.iter().map(|(name, _)| name.as_str()).collect();
    if names
        != vendored
            .reactions
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
    {
        return Err(refused(
            file,
            format!(
                "its {} observations are not the {} this build derives from {SET}, name for \
                 name and in order; re-run `calibrate --set w4-11` first",
                vendored.reactions.len(),
                names.len()
            ),
        ));
    }
    Ok(())
}

/// Every atomization energy of the set as its calibration names it, with the
/// one species it consumes: the species it is about.
pub(super) fn atomizations(set: &Set) -> Result<Vec<(String, &str)>> {
    let mut atomizations = Vec::with_capacity(set.reactions.len());
    for reaction in &set.reactions {
        let mut consumed = reaction
            .systems
            .iter()
            .zip(&reaction.stoichiometry)
            .filter(|(_, coefficient)| **coefficient < 0);
        let (Some((substrate, -1)), None) = (consumed.next(), consumed.next()) else {
            return Err(refused(
                SET,
                format!(
                    "reaction {} does not consume exactly one species once",
                    reaction.index
                ),
            ));
        };
        atomizations.push((super::atomization_name(reaction), substrate.as_str()));
    }
    Ok(atomizations)
}

/// The bundle this tool writes, from the files under `root`.
///
/// # Errors
/// An unreadable or malformed file, a calibration from another engine or
/// whose observations are not the set's, a reaction with no single substrate,
/// and anything [`ClassBundle::build`] refuses.
pub(crate) fn bundle(ctx: &Ctx, root: &Path, coverage: f64) -> Result<ClassBundle> {
    let bytes = read(root, SET)?;
    let set: Set = serde_json::from_slice(&bytes)
        .map_err(|e| refused(SET, format!("not a benchmark set: {e}")))?;
    let population = population(&set);
    let (atomization, hydrogenation) = sources(root)?;

    let atomizations = atomizations(&set)?;
    let derived = super::hydrogenations(&set);
    let hydrogenations: Vec<(String, &str)> = derived
        .iter()
        .map(|reaction| {
            (
                super::hydrogenation_name(reaction),
                reaction.systems[0].as_str(),
            )
        })
        .collect();

    let hydrogenation_members = members(
        HYDROGENATION_OUTPUT,
        &hydrogenation,
        &hydrogenations,
        &population,
    )?;
    let atomization_members =
        members(ATOMIZATION_OUTPUT, &atomization, &atomizations, &population)?;
    let provenance = Provenance {
        population: set.name.clone(),
        population_file: SET.into(),
        population_blake3: blake3::hash(&bytes).to_hex().to_string(),
        command: COMMAND.into(),
        note: NOTE.into(),
    };
    let built = ClassBundle::build(
        ctx,
        &Request {
            coverage,
            provenance: &provenance,
            inputs: &[
                Input {
                    source: &hydrogenation,
                    source_file: HYDROGENATION_OUTPUT,
                    units: ResidualUnits::Hartree,
                    members: &hydrogenation_members,
                },
                Input {
                    source: &atomization,
                    source_file: ATOMIZATION_OUTPUT,
                    units: ResidualUnits::Hartree,
                    members: &atomization_members,
                },
            ],
        },
    )?;
    built.hold_to_population(&population)?;
    Ok(built)
}

/// The two vendored calibrations: atomization, hydrogenation.
pub(super) fn sources(root: &Path) -> Result<(Calibration, Calibration)> {
    Ok((
        calibration(root, ATOMIZATION_OUTPUT)?,
        calibration(root, HYDROGENATION_OUTPUT)?,
    ))
}

/// One line per population: what was fitted, or why nothing was.
pub(super) fn report(bundle: &ClassBundle) -> Result<()> {
    let kcal = |hartree: f64| Energy::hartree(hartree).as_kcal_per_mol();
    for (quantity, record) in bundle.quantities() {
        for class in Class::ALL {
            match record.classes.get(&class) {
                Some(ClassRecord::Supported { .. }) => {
                    let adopted = bundle.adopt(quantity, class)?;
                    let fitted = adopted.estimate.prediction();
                    let evidence = &adopted.evidence;
                    eprintln!(
                        "calibrate: {quantity}, {}: {} observations; training {} gives median \
                         {:+.3} kcal/mol; {} calibration observations in {} formula groups give \
                         ±{:.3} at nominal {:.0}%; validation {}/{} observations and {}/{} \
                         groups inside (descriptive, coverage_verified=false)",
                        class.label(),
                        evidence.members,
                        evidence.training,
                        kcal(fitted.median),
                        evidence.calibration,
                        evidence.calibration_groups,
                        kcal(fitted.half_width),
                        100.0 * fitted.request.coverage,
                        evidence.covered,
                        evidence.validation,
                        evidence.covered_groups,
                        evidence.validation_groups
                    );
                }
                Some(ClassRecord::Unsupported { reason, .. }) => {
                    eprintln!(
                        "calibrate: {quantity}, {}: no model ({reason})",
                        class.label()
                    );
                }
                None => {}
            }
        }
    }
    Ok(())
}

/// `calibrate --set w4-11-classes [--check]`.
///
/// # Errors
/// Anything [`bundle`] refuses, a serialized bundle the reader would not
/// accept, a write that fails, or — under `--check` — a vendored file that is
/// not what would be written.
pub(crate) fn run(root: &Path, coverage: f64, check: bool) -> Result<()> {
    let ctx = Ctx::new().with_memory_limit(crate::MEMORY_LIMIT);
    let built = bundle(&ctx, root, coverage)?;
    let json = built.to_json()? + "\n";
    // What was just serialized is what the workflow will accept, or nothing
    // is written.
    let (atomization, hydrogenation) = sources(root)?;
    ClassBundle::from_json(
        &ctx,
        &json,
        &[
            (ATOMIZATION_OUTPUT, &atomization),
            (HYDROGENATION_OUTPUT, &hydrogenation),
        ],
    )?;
    report(&built)?;
    eprintln!("calibrate: classes by {RULE}, partition {PARTITION}; no species was run");
    let out = root.join(OUTPUT);
    if check {
        let vendored =
            std::fs::read_to_string(&out).map_err(|e| QError::io(out.display().to_string(), &e))?;
        if vendored != json {
            return Err(refused(
                OUTPUT,
                "the vendored class models are not what this build derives from the vendored \
                 W4-11 files; re-run `calibrate --set w4-11-classes`"
                    .into(),
            ));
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

    fn root() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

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

    /// **The vendored file is what this tool writes today**, byte for byte,
    /// from the set and the two calibrations as vendored. A residual, a
    /// multiplicity, a geometry's composition or either rule changing without
    /// the file being re-derived fails here.
    #[test]
    fn the_vendored_class_models_are_what_this_tool_writes() {
        if w4_11_absent() {
            return;
        }
        let ctx = Ctx::new();
        let derived = bundle(&ctx, &root(), 0.9).expect("derive");
        let vendored = std::fs::read_to_string(root().join(OUTPUT)).expect("vendored file");
        assert_eq!(vendored, derived.to_json().expect("json") + "\n");
    }

    /// The formula label counts elements whatever their case and orders them
    /// bytewise, so isomers and re-cased symbols share one.
    #[test]
    fn a_formula_counts_elements_in_bytewise_order() {
        assert_eq!(formula("3\nx\nO 0 0 0\nH 0 0 1\nh 0 1 0\n"), "H2O1");
        assert_eq!(formula("2\nx\nCl 0 0 0\nAL 0 0 2\n"), "AL1CL1");
        assert_eq!(formula("1\nx\nC 0 0 0\n"), "C1");
    }

    /// A calibration whose observations are not the set's is refused before
    /// anything is labelled, and so is one about a species the set lacks.
    #[test]
    fn observations_are_held_to_the_set_name_for_name() {
        if w4_11_absent() {
            return;
        }
        let set: Set =
            serde_json::from_slice(&read(&root(), SET).expect("set")).expect("benchmark");
        let population = population(&set);
        let (atomization, _) = sources(&root()).expect("sources");
        let regenerated: Vec<(String, &str)> = set
            .reactions
            .iter()
            .map(|reaction| {
                (
                    super::super::atomization_name(reaction),
                    reaction.systems[0].as_str(),
                )
            })
            .collect();
        let labelled =
            members(ATOMIZATION_OUTPUT, &atomization, &regenerated, &population).expect("members");
        assert_eq!(labelled.len(), 140);
        assert_eq!(labelled[0].substrate, "h2");
        assert_eq!(labelled[0].class, Class::ClosedShell);
        // One observation short, and two exchanged.
        let error = members(
            ATOMIZATION_OUTPUT,
            &atomization,
            &regenerated[1..],
            &population,
        )
        .expect_err("short");
        assert!(error.to_string().contains("name for name"), "{error}");
        let mut exchanged = regenerated.clone();
        exchanged.swap(3, 4);
        assert!(members(ATOMIZATION_OUTPUT, &atomization, &exchanged, &population).is_err());
        // A substrate the set does not have.
        let mut foreign = regenerated.clone();
        foreign[0].1 = "not-a-species";
        let error =
            members(ATOMIZATION_OUTPUT, &atomization, &foreign, &population).expect_err("foreign");
        assert!(error.to_string().contains("not a species"), "{error}");
    }
}
