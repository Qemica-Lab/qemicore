//! `calibrate --set w4-11-reference-classes [--check] [--limit N]`: the
//! reference rung's W4-11 residuals refitted as held-out models keyed by what
//! each species' own run reports about its reference.
//!
//! # What it runs
//!
//! Every species of the vendored set, by the request [`super::job`] measured
//! the vendored residuals with, to read three diagnostics off each result:
//! the lowest orbital-Hessian eigenvalue the stability analysis returned,
//! `<S²>` against its pure-state value, and the smallest MP2 denominator. They
//! describe the cc-pVTZ calculation alone: the engine runs the cc-pVDZ leg of
//! the extrapolated energy without stability analysis and reports no
//! diagnostics for it. The results are cached under `target/` as they land, so
//! an interrupted run resumes. `--limit N` runs the first `N` species, reads
//! the set and nothing else, and fits nothing.
//!
//! Before the first species of a full run, everything else the write depends
//! on is tried ([`preflight`]): both calibrations are read and held to the
//! set's observations, and a file is created beside the output and removed.
//! A missing or foreign calibration is then refused in a second, not after
//! the run.
//!
//! # What it will not write
//!
//! The diagnostics label residuals that were measured earlier and are
//! vendored. So the residuals of both quantities are recomputed from the
//! totals of *this* run and held to the vendored ones: if any differs by more
//! than [`DRIFT`], the engine no longer reproduces the measurement the models
//! are fitted to and nothing is written. The two calibration files are never
//! rewritten here. Nothing is written either when no species had its
//! stability analysed, since every reference would then be undiagnosed.
//!
//! # How an observation gets its label
//!
//! As in [`super::classes`], not by reading its name: the observations are
//! regenerated from the set with the species each is about in hand and must
//! be the vendored calibration's, name for name. The label is then
//! [`RULE`]'s verdict on that species' recorded diagnostics under the
//! engine's own thresholds ([`thresholds`]); an undiagnosed species joins the
//! not-clean population. Atoms, H2 and the hydrides are recorded and key
//! nothing.
//!
//! A clean label says no flag was found. It does not say the reference is a
//! minimum: the eigenvalue is the lowest the Davidson solves returned, an
//! upper bound. The file this replaced, measured with a solve that followed
//! one root, recorded one for `cch` that was not the lowest; the vendored
//! file was measured again after that solve was replaced (see
//! [`qemicore_uq::reference_class`]).
//!
//! # What is written
//!
//! `data/benchmarks/w4-11-reference-classes.json`, a
//! `reference-class-calibration/1` bundle ([`qemicore_uq::reference_class`]).
//! `--check` runs no species: it replays the vendored file from the two
//! calibrations, re-derives it from the diagnostics it records, holds the
//! totals it records to the vendored residuals, and compares bytes.
//!
//! Nothing consumes the file yet: the accuracy contract keeps the spin-class
//! models, which a specification can select before a run. This class is known
//! only afterwards.

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::time::Instant;

use qemicore_common::ctx::Ctx;
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use qemicore_uq::calibration::classed::{ClassRecord, PARTITION, Provenance};
use qemicore_uq::calibration::{Calibration, ErrorModel};
use qemicore_uq::estimator::ResidualUnits;
use qemicore_uq::reference_class::{
    Class, Diagnostics, Input, Member, NativeReferenceFlags, Population, RULE, Reason,
    ReferenceBundle, Request, Stability, Thresholds,
};
use qemicore_workflow::contract::reference_rung;
use serde::{Deserialize, Serialize};

use super::classes::{atomizations, formula, held_to_names, read, refused, sources};
use super::{HYDROGENATION_OUTPUT, OUTPUT as ATOMIZATION_OUTPUT, SET, Set};

/// What this writes.
pub(crate) const OUTPUT: &str = "data/benchmarks/w4-11-reference-classes.json";

/// The resumable cache of totals and diagnostics, per engine version and
/// level. Nothing else keys it: records cached by an earlier build of the same
/// version are reused as they are, and what ties the vendored records to this
/// build is the tests that run species again and compare bits.
const CACHE: &str = "target/w4-11-reference-diagnostics.json";

/// Largest difference, in Hartree, between a residual recomputed from this
/// run's totals and the vendored one before nothing is written.
pub(crate) const DRIFT: f64 = 1e-7;

/// The `<S²>` excess above which the engine warns `SPIN_CONTAMINATION`. That
/// warning compares against a literal in `qemicore_workflow::execute`, which
/// names no constant for it; the test below runs a contaminated radical and
/// holds the two together.
const SPIN_EXCESS: f64 = 0.1;

/// What the tool writes into the file about itself: the command that derives
/// the file. The profile is not part of the result; [`NOTE`] says which builds
/// ran the species and wrote the vendored bytes.
const COMMAND: &str = "cargo run --offline --release -p calibrate -- --set w4-11-reference-classes";

/// What the file's numbers mean, for a reader who has only the file.
const NOTE: &str = "Held-out models of MP2/cc-pV[DT]Z against W4-11, one for substrates whose \
     reference the rule finds clean, one for the rest and one pooled, for each of two quantities. \
     Every species was run again by the request that measured the vendored residuals \
     (density-fitted, all electrons correlated), and three diagnostics were read off its result: \
     the lowest orbital-Hessian eigenvalue the stability analysis returned, <S^2> against its \
     pure-state value, and the smallest MP2 denominator. They are those of the cc-pVTZ \
     calculation alone: the cc-pVDZ leg of the extrapolated energy is run without stability \
     analysis and reports no diagnostics. A species is flagged when the eigenvalue is below \
     minus the stability threshold, or the <S^2> excess is above its threshold, or the \
     denominator is below its threshold: the engine's own SCF_UNSTABLE, SPIN_CONTAMINATION and \
     MP2_SMALL_GAP predicates under the engine's own thresholds, recorded under evidence. A \
     result marks itself no_pairs when MP2 had no pair of electrons to correlate; the engine \
     does not warn on it and the rule reads it as no gap, whatever denominator it stores. One \
     species here is so marked, the hydrogen atom, whose single electron leaves a same-spin sum \
     of terms that vanish identically. With no \
     flag a species is clean only if stability was analysed \
     and converged, and undiagnosed otherwise; an undiagnosed species is counted with the \
     flagged ones, never with the clean. Clean means no flag was found, not that the reference \
     is a minimum: the recorded eigenvalue is the lowest the engine's Davidson solves returned, \
     which is an upper bound. Each solve starts from the sixteen softest rotations with their \
     degenerate shell completed, one dense vector and, among spin-flip rotations, the generator \
     of a rotation of the total spin; it follows four roots, and converged says those four were \
     resolved, not that no lower root exists. A class of at most 48 rotations is not searched \
     but diagonalized whole, and only then is its eigenvalue the lowest there is: in this set \
     that is the hydrogen atom and H2 and no other species. This file was measured with that solve on \
     2026-10-12 and replaces one measured the same day with a solve that followed a single \
     root from six coordinates. That file recorded cch at +0.055 Ha, converged, although an \
     unrestricted determinant with unpaired spin has an exact zero spin-rotation mode among the \
     rotations analysed; cch is recorded here at +2.0e-13 Ha, and is flagged as before by its \
     spin contamination. Five recorded eigenvalues moved by more than 1e-6 Ha, all downward and \
     none across the threshold: cch, and alf3 (0.745 to 0.722), cl2o (0.109 to 0.090), hocl \
     (0.162 to 0.154) and sif4 (0.920 to 0.907). Two labels moved: oxirane and propane, \
     undiagnosed before because their solves did not converge, are clean; every solve of this \
     run converged. Every total and <S^2> is the earlier file's bit for bit, and every \
     denominator but the hydrogen atom's, which that file recorded as a gap of 1.70 Ha. The set \
     was measured a third time the same day, after small classes came to be diagonalized and \
     the no-pairs marker was added: against the second measurement the eigenvalue of H2 moved \
     by 1.7e-13 Ha, the hydrogen atom's denominator became no pairs, and no other record \
     changed in any bit. Of \
     the 46 open-shell species 11 record an eigenvalue below the threshold and 35 one within \
     2.1e-9 Ha of zero, a zero mode at the noise of the converged density, which says nothing \
     about the distance to an instability. An observation's class is that of the species it is \
     about; atoms, H2 and the hydrides are recorded and key nothing. Within a population the \
     distinct substrate formulas, sorted bytewise, are dealt in turn one to training, three to \
     calibration and one to validation. The bias is the median of the training residuals; the \
     half-width is the exact-rank order statistic, at the stated coverage, of the largest \
     calibration score per formula; the validation observations fit nothing and are only \
     assessed. No residual is stored here: they are in the two calibration files named under \
     each quantity, the recomputed residuals of this run were held to them within 1e-7 Ha before \
     anything was written, and a reader of this file rebuilds every model from them. The species \
     were run by an optimised build and this file was derived from their cached records by an \
     unoptimised one, which runs no species; the tool's tests run H2, H, BH and OH again \
     unoptimised, H and OH at one, two and eight workers, and hold each total and diagnostic to \
     its record here bit for bit. What this is \
     not: the rule was chosen after the pooled W4-11 residuals had been inspected and their \
     largest outliers seen to be mostly spin-contaminated radicals, so although no threshold was \
     fitted to a residual the choice of rule is not blind and the validation counts are not \
     independent of it; a flag is a warning predicate and not a multireference diagnostic; the \
     class is known only after a calculation has run, so it can label a result and cannot select \
     a level beforehand; the same H2 and hydride totals enter most of the hydrogenation \
     energies, a dependence that formula groups do not remove; a population with too few \
     calibration groups for the coverage has no model and is recorded as unsupported, never \
     given a narrower one; the validation counts are measurements on W4-11 and certify nothing \
     about a job; and a job is one molecule where these are reaction energies. Nothing in the \
     engine consumes this file. coverage_verified is false.";

/// The thresholds of the three warnings whose predicates the rule repeats.
pub(crate) fn thresholds() -> Thresholds {
    Thresholds {
        stability: qemicore_scf::stability::DEFAULT_THRESHOLD,
        spin_excess: SPIN_EXCESS,
        small_gap: qemicore_corr::mp2::SMALL_GAP,
    }
}

/// One species as its run left it.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Measured {
    energy_hartree: f64,
    diagnostics: Diagnostics,
}

#[derive(Debug, Serialize, Deserialize)]
struct Cache {
    engine: String,
    level: String,
    species: BTreeMap<String, Measured>,
}

fn set(root: &Path) -> Result<(Vec<u8>, Set)> {
    let bytes = read(root, SET)?;
    let set = serde_json::from_slice(&bytes)
        .map_err(|e| refused(SET, format!("not a benchmark set: {e}")))?;
    Ok((bytes, set))
}

/// One species: its total and what its result reports about its reference.
///
/// # Errors
/// A job that fails, and a run whose stability analysis resolved another
/// threshold than the one the labels are decided under.
fn measure(ctx: &Ctx, species: &super::Species) -> Result<Measured> {
    let spec = super::job(
        &species.xyz,
        species.charge,
        species.multiplicity,
        reference_rung(),
    )?;
    let result = qemicore_workflow::execute(ctx, &spec)?;
    if let Some(error) = &result.error {
        return Err(QError::Internal {
            location: "calibrate::w4::reference".into(),
            message: format!("{}: {error}", species.name),
        });
    }
    if let Some(report) = &result.diag.stability
        && report.threshold.to_bits() != thresholds().stability.to_bits()
    {
        return Err(refused(
            SET,
            format!(
                "{}: stability was analysed under threshold {:e}, not the {:e} the labels are \
                 decided under",
                species.name,
                report.threshold,
                thresholds().stability
            ),
        ));
    }
    Ok(Measured {
        energy_hartree: result.energy.total,
        diagnostics: Diagnostics::from_result(&result)?,
    })
}

/// Run every species not yet cached, at most the first `limit` of the set.
fn measure_all(root: &Path, set: &Set, limit: Option<usize>) -> Result<BTreeMap<String, Measured>> {
    let rung = reference_rung();
    let level = Calibration::key(rung.method, rung.basis);
    let engine = env!("CARGO_PKG_VERSION").to_string();
    let cache_path = root.join(CACHE);
    let mut cache: Cache = std::fs::read_to_string(&cache_path)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .filter(|cache: &Cache| cache.engine == engine && cache.level == level)
        .unwrap_or(Cache {
            engine,
            level,
            species: BTreeMap::new(),
        });
    let ctx = Ctx::new().with_memory_limit(4 << 30);
    let started = Instant::now();
    let to_run: Vec<&super::Species> = set
        .species
        .iter()
        .take(limit.unwrap_or(usize::MAX))
        .collect();
    for (k, species) in to_run.iter().enumerate() {
        if cache.species.contains_key(&species.name) {
            continue;
        }
        let measured = measure(&ctx, species)?;
        let verdict = qemicore_uq::reference_class::classify(&measured.diagnostics, &thresholds())?;
        eprintln!(
            "calibrate: [{:>3}/{}] {:<10} {:>16.8} Ha  {:<11} {:?}  ({:.0} s)",
            k + 1,
            to_run.len(),
            species.name,
            measured.energy_hartree,
            verdict.class.label(),
            verdict.reasons,
            started.elapsed().as_secs_f64()
        );
        cache.species.insert(species.name.clone(), measured);
        if let Some(parent) = cache_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(
            &cache_path,
            serde_json::to_string(&cache).unwrap_or_default(),
        )
        .map_err(|e| QError::io(cache_path.display().to_string(), &e))?;
    }
    Ok(cache.species)
}

/// The one model of a vendored calibration, with a residual for each of the
/// `observations` this build derives from the set.
///
/// # Errors
/// A calibration with no model or several, and one whose residuals are not
/// one per observation.
fn one_model<'a>(
    file: &str,
    vendored: &'a Calibration,
    observations: usize,
) -> Result<&'a ErrorModel> {
    let mut models = vendored.models.values();
    let (Some(model), None) = (models.next(), models.next()) else {
        return Err(refused(file, "must hold exactly one model".into()));
    };
    if model.residuals.len() != observations {
        return Err(refused(
            file,
            format!(
                "{} vendored residuals for {observations} recomputed ones",
                model.residuals.len()
            ),
        ));
    }
    Ok(model)
}

/// Every derived hydrogenation energy as its calibration names it, with the
/// species it is about: the first it lists.
fn hydrogenation_observations(derived: &[super::Derived]) -> Vec<(String, &str)> {
    derived
        .iter()
        .map(|reaction| {
            (
                super::hydrogenation_name(reaction),
                reaction.systems[0].as_str(),
            )
        })
        .collect()
}

/// Everything a full run's write depends on besides the species themselves,
/// tried before the first one runs: both vendored calibrations are read, are
/// this engine's, hold one model each and name the observations this build
/// derives from the set, and a file can be created beside the output. The
/// run takes minutes; without this a missing calibration was refused only
/// after it. Runs no species and leaves nothing behind.
///
/// # Errors
/// Each of those, by file.
fn preflight(root: &Path, set: &Set) -> Result<()> {
    let (atomization, hydrogenation) = sources(root)?;
    let atomizations = atomizations(set)?;
    held_to_names(ATOMIZATION_OUTPUT, &atomization, &atomizations)?;
    one_model(ATOMIZATION_OUTPUT, &atomization, atomizations.len())?;
    let derived = super::hydrogenations(set);
    let hydrogenations = hydrogenation_observations(&derived);
    held_to_names(HYDROGENATION_OUTPUT, &hydrogenation, &hydrogenations)?;
    one_model(HYDROGENATION_OUTPUT, &hydrogenation, hydrogenations.len())?;
    writable_beside(&root.join(OUTPUT))
}

/// A file can be created beside the output: tried with one that is removed at
/// once, because a directory's permissions are known only by using them.
fn writable_beside(output: &Path) -> Result<()> {
    let mut probe = output.as_os_str().to_owned();
    probe.push(format!(".{}.tmp", std::process::id()));
    let probe = PathBuf::from(probe);
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
        .map_err(|e| {
            refused(
                OUTPUT,
                format!(
                    "a file cannot be created beside {} ({e}); no species was run",
                    output.display()
                ),
            )
        })?;
    std::fs::remove_file(&probe).map_err(|e| QError::io(probe.display().to_string(), &e))
}

/// The residuals of one calibration recomputed from this run's totals, held to
/// the vendored ones. Returns the largest difference, in Hartree.
///
/// # Errors
/// A calibration that is not one model over these observations, and a
/// residual further than [`DRIFT`] from its vendored value.
fn held_to_residuals(
    file: &str,
    vendored: &Calibration,
    recomputed: &[(String, f64)],
) -> Result<f64> {
    let model = one_model(file, vendored, recomputed.len())?;
    let mut largest = 0.0_f64;
    for ((name, residual), vendored) in recomputed.iter().zip(&model.residuals) {
        let drift = (residual - vendored).abs();
        // A drift that is not a number is refused with the large ones.
        if drift.is_nan() || drift > DRIFT {
            return Err(refused(
                file,
                format!(
                    "the residual of {name:?} recomputed from the labelling run is {drift:.3e} Ha \
                     from the vendored one, beyond {DRIFT:e}; the diagnostics would label a \
                     measurement this engine no longer reproduces, so nothing is written"
                ),
            ));
        }
        largest = largest.max(drift);
    }
    Ok(largest)
}

/// What [`bundle`] derived besides the bundle.
pub(crate) struct Derived {
    pub(crate) bundle: ReferenceBundle,
    /// Largest drift of a recomputed residual, Hartree: atomization, then
    /// hydrogenation.
    pub(crate) drift: [f64; 2],
}

/// The bundle this tool writes, from the files under `root` and a rule that
/// holds every species' recorded total and diagnostics.
///
/// # Errors
/// An unreadable or malformed file, a calibration from another engine or
/// whose observations are not the set's, a species without a record, a
/// recomputed residual beyond [`DRIFT`], thresholds that are not the
/// engine's, and anything [`ReferenceBundle::build_under`] refuses.
pub(crate) fn bundle(
    ctx: &Ctx,
    root: &Path,
    coverage: f64,
    rule: NativeReferenceFlags,
) -> Result<Derived> {
    let (bytes, set) = set(root)?;
    let (atomization, hydrogenation) = sources(root)?;
    let formulas: BTreeMap<String, String> = set
        .species
        .iter()
        .map(|species| (species.name.clone(), formula(&species.xyz)))
        .collect();
    let totals: BTreeMap<String, f64> = rule
        .species
        .iter()
        .map(|(name, record)| (name.clone(), record.energy_hartree))
        .collect();

    let atomizations = atomizations(&set)?;
    held_to_names(ATOMIZATION_OUTPUT, &atomization, &atomizations)?;
    let mut recomputed = Vec::with_capacity(atomizations.len());
    for (reaction, (name, _)) in set.reactions.iter().zip(&atomizations) {
        let computed = super::atomization_energy(reaction, &totals)?;
        let reference = Energy::kcal_per_mol(reaction.reference_kcal_mol).as_hartree();
        recomputed.push((name.clone(), computed - reference));
    }
    let atomization_drift = held_to_residuals(ATOMIZATION_OUTPUT, &atomization, &recomputed)?;

    let derived = super::hydrogenations(&set);
    let hydrogenations = hydrogenation_observations(&derived);
    held_to_names(HYDROGENATION_OUTPUT, &hydrogenation, &hydrogenations)?;
    let references = super::atomization_references(&set);
    let mut recomputed = Vec::with_capacity(derived.len());
    for (reaction, (name, _)) in derived.iter().zip(&hydrogenations) {
        let (computed, reference_kcal) =
            super::hydrogenation_energy(reaction, &totals, &references)?;
        recomputed.push((
            name.clone(),
            computed - Energy::kcal_per_mol(reference_kcal).as_hartree(),
        ));
    }
    let hydrogenation_drift = held_to_residuals(HYDROGENATION_OUTPUT, &hydrogenation, &recomputed)?;

    let members = |observations: &[(String, &str)]| -> Result<Vec<Member>> {
        observations
            .iter()
            .map(|(name, substrate)| {
                let formula = formulas.get(*substrate).ok_or_else(|| {
                    refused(
                        SET,
                        format!("{name:?} is about {substrate:?}, not a species"),
                    )
                })?;
                rule.member(name, substrate, formula)
            })
            .collect()
    };
    let hydrogenation_members = members(&hydrogenations)?;
    let atomization_members = members(&atomizations)?;
    let provenance = Provenance {
        population: set.name.clone(),
        population_file: SET.into(),
        population_blake3: blake3::hash(&bytes).to_hex().to_string(),
        command: COMMAND.into(),
        note: NOTE.into(),
    };
    let built = ReferenceBundle::build_under(
        ctx,
        rule,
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
    built.hold_to_thresholds(&thresholds())?;
    built.hold_to_population(&formulas)?;
    Ok(Derived {
        bundle: built,
        drift: [atomization_drift, hydrogenation_drift],
    })
}

/// The vendored bundle, replayed from the two vendored calibrations.
fn vendored(ctx: &Ctx, root: &Path, json: &str) -> Result<ReferenceBundle> {
    let (atomization, hydrogenation) = sources(root)?;
    ReferenceBundle::from_json(
        ctx,
        json,
        &[
            (ATOMIZATION_OUTPUT, &atomization),
            (HYDROGENATION_OUTPUT, &hydrogenation),
        ],
    )
}

/// How the species divide, then one line per population: what was fitted, or
/// why nothing was.
fn report(derived: &Derived) -> Result<()> {
    let bundle = &derived.bundle;
    let kcal = |hartree: f64| Energy::hartree(hartree).as_kcal_per_mol();
    let species = &bundle.rule().species;
    for class in [Class::Clean, Class::Flagged, Class::Undiagnosed] {
        let named: Vec<String> = species
            .iter()
            .filter(|(_, record)| record.class == class)
            .map(|(name, record)| {
                if record.reasons.is_empty() {
                    name.clone()
                } else {
                    let reasons: Vec<&str> = record
                        .reasons
                        .iter()
                        .map(|reason| match reason {
                            Reason::ScfUnstable => "unstable",
                            Reason::SpinContamination => "spin",
                            Reason::Mp2SmallGap => "gap",
                            Reason::StabilityNotRun => "not analysed",
                            Reason::StabilityUnconverged => "unconverged",
                        })
                        .collect();
                    format!("{name} ({})", reasons.join(", "))
                }
            })
            .collect();
        eprintln!(
            "calibrate: {} of {} species {}{}",
            named.len(),
            species.len(),
            class.label(),
            if class == Class::Clean || named.is_empty() {
                String::new()
            } else {
                format!(": {}", named.join(", "))
            }
        );
    }
    for (quantity, record) in bundle.quantities() {
        for class in Population::ALL {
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
                Some(ClassRecord::Unsupported {
                    members, reason, ..
                }) => {
                    eprintln!(
                        "calibrate: {quantity}, {}: {members} observations, no model ({reason})",
                        class.label()
                    );
                }
                None => {}
            }
        }
    }
    eprintln!(
        "calibrate: recomputed residuals are within {:.1e} Ha (atomization) and {:.1e} Ha \
         (hydrogenation) of the vendored ones; classes by {RULE}, partition {PARTITION}",
        derived.drift[0], derived.drift[1]
    );
    Ok(())
}

/// `calibrate --set w4-11-reference-classes [--check] [--limit N]`.
///
/// # Errors
/// On a full run, anything [`preflight`] refuses, before any species; a
/// species that fails (the cache keeps what landed), a run in which no
/// species had its stability analysed, anything [`bundle`] refuses, a
/// serialized bundle the reader would not accept, a write that fails, or —
/// under `--check` — a vendored file that is not what its own recorded
/// diagnostics derive.
pub(crate) fn run(root: &Path, coverage: f64, check: bool, limit: Option<usize>) -> Result<()> {
    let ctx = Ctx::new().with_memory_limit(crate::MEMORY_LIMIT);
    let out = root.join(OUTPUT);
    if check {
        let text =
            std::fs::read_to_string(&out).map_err(|e| QError::io(out.display().to_string(), &e))?;
        let replayed = vendored(&ctx, root, &text)?;
        let derived = bundle(&ctx, root, coverage, replayed.rule().clone())?;
        if derived.bundle.to_json()? + "\n" != text {
            return Err(refused(
                OUTPUT,
                "the vendored reference-class models are not what this build derives from the \
                 diagnostics they record and the vendored W4-11 files; re-run `calibrate --set \
                 w4-11-reference-classes`"
                    .into(),
            ));
        }
        report(&derived)?;
        eprintln!(
            "calibrate: {} is current; no species was run",
            out.display()
        );
        return Ok(());
    }
    let (_, set) = set(root)?;
    if limit.is_none() {
        preflight(root, &set)?;
    }
    let measured = measure_all(root, &set, limit)?;
    if limit.is_some() {
        eprintln!("calibrate: smoke run done; nothing fitted");
        return Ok(());
    }
    if !measured
        .values()
        .any(|species| matches!(species.diagnostics.stability, Stability::Analysed { .. }))
    {
        return Err(refused(
            OUTPUT,
            "no species had its stability analysed, so every reference is undiagnosed and there \
             is no clean class to fit; nothing is written"
                .into(),
        ));
    }
    let rule = NativeReferenceFlags::new(
        thresholds(),
        measured
            .into_iter()
            .map(|(name, species)| (name, species.energy_hartree, species.diagnostics)),
    )?;
    let derived = bundle(&ctx, root, coverage, rule)?;
    let json = derived.bundle.to_json()? + "\n";
    // What was just serialized is what a reader will accept, or nothing is
    // written.
    vendored(&ctx, root, &json)?.hold_to_thresholds(&thresholds())?;
    report(&derived)?;
    std::fs::write(&out, json).map_err(|e| QError::io(out.display().to_string(), &e))?;
    eprintln!("calibrate: wrote {}", out.display());
    Ok(())
}

#[cfg(test)]
mod tests;
