//! `calibrate --set w4-11-rows [--check]`: the reference rung's W4-11
//! hydrogenation residuals, already measured and vendored, refitted as
//! held-out models per row class of the closed-shell substrates.
//!
//! # Why
//!
//! The spin-class models ([`super::classes`]) give every closed-shell job
//! one interval. Its population is five parts first-row to two parts
//! second-row, and the level misses the second-row molecules by far more:
//! P₄ by `+20.8` kcal/mol, with SO₃, CCl₂ and S₄ past ten. One interval at a
//! nominal 90% over the mixed population leaves those in the excluded tenth,
//! so it overstates the error of a first-row molecule and understates that
//! of a second-row one. The coupled-cluster composite has the same split
//! ([`super::composite`]); this is the second-order level's.
//!
//! # What it reads and what it does not do
//!
//! The set (`w4-11.json`) and the hydrogenation calibration `--set w4-11`
//! wrote from it. No species is run and no residual is changed or copied.
//! The observations are regenerated from the set and held to the vendored
//! calibration name for name, as in [`super::classes`]; a label is the set's
//! own multiplicity and the elements of the set's own geometry.
//!
//! # What is written
//!
//! `data/benchmarks/w4-11-row-classes.json`, a
//! `closed-shell-row-class-calibration/1` bundle
//! ([`qemicore_uq::calibration::closed_row`]): a first-row model, a
//! second-row model, and one pooled over the closed-shell substrates, which
//! is the spin-class bundle's closed-shell model again. The open-shell
//! substrates are members with no label and fit nothing here: their error is
//! set by spin contamination in either row, and the second-row open shells
//! are too few to fit.

use std::path::Path;

use qemicore_common::ctx::Ctx;
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use qemicore_uq::calibration::classed::{ClassRecord, PARTITION, Provenance};
use qemicore_uq::calibration::closed_row::{self, ClosedRowBundle};
use qemicore_uq::calibration::row::Row;
use qemicore_uq::estimator::ResidualUnits;

use super::classes::{held_to_names, population, read, refused, sources};
use super::{HYDROGENATION_OUTPUT, SET, Set};

/// What this writes.
pub(crate) const OUTPUT: &str = "data/benchmarks/w4-11-row-classes.json";

/// What the tool writes into the file about itself.
const COMMAND: &str = "cargo run --offline -p calibrate -- --set w4-11-rows";

/// What the file's numbers mean, for a reader who has only the file.
const NOTE: &str = "Held-out models of MP2/cc-pV[DT]Z against W4-11 on hydrogenation energies, \
     one per row class of the closed-shell substrates and one pooled over them. An observation \
     has a label only when the species it is about has multiplicity 1 in the set: first-row \
     when every element of that species is hydrogen to neon, second-row when its heaviest \
     element is sodium to argon. Nothing computed decides a label, and a job's class is decided \
     the same way from its specification alone. An observation about an open-shell species is \
     recorded with no label and belongs to no population here, the pooled one included: the \
     level's error on open shells is set by spin contamination in either row, the second-row \
     open shells are too few to fit, and their model is the spin-class file's. Within a class \
     the distinct substrate formulas, sorted bytewise, are dealt in turn one to training, three \
     to calibration and one to validation. The bias is the median of the training residuals; \
     the half-width is the exact-rank order statistic, at the stated coverage, of the largest \
     calibration score per formula; the validation observations fit nothing and are only \
     assessed. No residual is stored here: they are in the calibration file named under the \
     quantity. What this is not: the key was chosen after the residuals were seen — the widest \
     closed-shell ones are P4, SO3, CCl2 and S4 — so the choice is not blind even though the \
     key is a property of the specification; the second-row class is every closed-shell \
     molecule with a sodium-to-argon element and takes the width its worst members set; it is \
     a small population, so its half-width is the largest of its calibration scores, one \
     molecule's, and its validation part a few formulas; the first-row class holds no lithium, \
     helium or neon species and is a claim about them only by the rule; the same H2 and hydride \
     totals enter most of the hydrogenation energies; the validation counts are measurements \
     on W4-11 and certify nothing about a job; and a job is one molecule where these are \
     reaction energies. coverage_verified is false.";

/// The bundle this tool writes, from the files under `root`.
///
/// # Errors
/// An unreadable or malformed file, a calibration from another engine or
/// whose observations are not the set's, a closed-shell substrate with an
/// element past argon, and anything [`ClosedRowBundle::build`] refuses.
pub(crate) fn bundle(ctx: &Ctx, root: &Path, coverage: f64) -> Result<ClosedRowBundle> {
    let bytes = read(root, SET)?;
    let set: Set = serde_json::from_slice(&bytes)
        .map_err(|e| refused(SET, format!("not a benchmark set: {e}")))?;
    let population = population(&set);
    let (_, hydrogenation) = sources(root)?;
    let derived = super::hydrogenations(&set);
    let regenerated: Vec<(String, &str)> = derived
        .iter()
        .map(|reaction| {
            (
                super::hydrogenation_name(reaction),
                reaction.systems[0].as_str(),
            )
        })
        .collect();
    held_to_names(HYDROGENATION_OUTPUT, &hydrogenation, &regenerated)?;
    let members = regenerated
        .iter()
        .map(|(name, substrate)| {
            let species = population.get(*substrate).ok_or_else(|| {
                refused(
                    SET,
                    format!("{name:?} is about {substrate:?}, not a species"),
                )
            })?;
            closed_row::Member::new(name, substrate, species.multiplicity, &species.formula)
        })
        .collect::<Result<Vec<_>>>()?;
    let provenance = Provenance {
        population: set.name.clone(),
        population_file: SET.into(),
        population_blake3: blake3::hash(&bytes).to_hex().to_string(),
        command: COMMAND.into(),
        note: NOTE.into(),
    };
    let built = ClosedRowBundle::build(
        ctx,
        &closed_row::Request {
            coverage,
            provenance: &provenance,
            inputs: &[closed_row::Input {
                source: &hydrogenation,
                source_file: HYDROGENATION_OUTPUT,
                units: ResidualUnits::Hartree,
                members: &members,
            }],
        },
    )?;
    built.hold_to_population(&population)?;
    Ok(built)
}

/// One line per row population: what was fitted, or why nothing was.
fn report(bundle: &ClosedRowBundle) -> Result<()> {
    let kcal = |hartree: f64| Energy::hartree(hartree).as_kcal_per_mol();
    for (quantity, record) in bundle.quantities() {
        for class in Row::ALL {
            match record.classes.get(&class) {
                Some(ClassRecord::Supported { .. }) => {
                    let adopted = bundle.adopt(quantity, class)?;
                    let fitted = adopted.estimate.prediction();
                    let evidence = &adopted.evidence;
                    eprintln!(
                        "calibrate: {quantity}, closed-shell {}: {} observations; training {} \
                         gives median {:+.3} kcal/mol; {} calibration observations in {} formula \
                         groups give ±{:.3} at nominal {:.0}%; validation {}/{} observations \
                         inside (descriptive, coverage_verified=false)",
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
                    );
                }
                Some(ClassRecord::Unsupported { reason, .. }) => {
                    eprintln!(
                        "calibrate: {quantity}, closed-shell {}: no model ({reason})",
                        class.label()
                    );
                }
                None => {}
            }
        }
    }
    Ok(())
}

/// `calibrate --set w4-11-rows [--check]`.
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
    let (_, hydrogenation) = sources(root)?;
    ClosedRowBundle::from_json(&ctx, &json, &[(HYDROGENATION_OUTPUT, &hydrogenation)])?;
    report(&built)?;
    eprintln!(
        "calibrate: classes by {}, partition {PARTITION}; no species was run",
        closed_row::RULE
    );
    let out = root.join(OUTPUT);
    if check {
        let vendored =
            std::fs::read_to_string(&out).map_err(|e| QError::io(out.display().to_string(), &e))?;
        if vendored != json {
            return Err(refused(
                OUTPUT,
                "the vendored row models are not what this build derives from the vendored \
                 W4-11 files; re-run `calibrate --set w4-11-rows`"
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

    /// **The vendored row bundle is what this tool writes today**, byte for
    /// byte; its classes are the 65 first-row and 26 second-row closed-shell
    /// substrates, and the 35 open-shell ones are in none.
    #[test]
    fn the_vendored_row_models_are_what_this_tool_writes() {
        if !root().join(SET).is_file() {
            return;
        }
        let derived = bundle(&Ctx::new(), &root(), 0.9).expect("derive");
        let vendored = std::fs::read_to_string(root().join(OUTPUT)).expect("vendored");
        assert_eq!(vendored, derived.to_json().expect("json") + "\n");
        let count = |class: Row| {
            derived
                .adopt("hydrogenation energy", class)
                .expect("a model")
                .evidence
                .members
        };
        assert_eq!(count(Row::FirstRow), 65);
        assert_eq!(count(Row::SecondRow), 26);
        assert_eq!(count(Row::Pooled), 91);
        let record = &derived.quantities()["hydrogenation energy"];
        assert_eq!(record.members.len(), 126);
        let unlabelled = record
            .members
            .iter()
            .filter(|member| member.class.is_none())
            .count();
        assert_eq!(unlabelled, 35, "the open-shell substrates");
    }
}
