//! `calibrate --set w4-11-composite` and `--set w4-11-composite-rows
//! [--check]`: the accuracy contract's coupled-cluster composite against
//! W4-11.
//!
//! # What is measured
//!
//! The composite ([`COMPOSITE`]) is `CCSD(T)/cc-pVDZ` with the MP2
//! focal-point correction to the cc-pV\[TQ\]Z limit, frozen core, density
//! fitted. Every species is run as the job the contract's rung writes
//! ([`qemicore_workflow::contract::Rung::apply_to`]) and as nothing else, so
//! the residuals are of the calculation a `task.target` job would run: its
//! additivity assumption, its frozen core and its fit are inside them.
//!
//! The quantity is the **hydrogenation energy of the closed-shell species**:
//! the derived reactions of [`super::hydrogenations`] whose substrate has
//! multiplicity one, 91 of the 126. H₂ and the hydrides are closed-shell, so
//! no open-shell calculation enters. There is no atomization model: an atom
//! is an open shell, and the composite is not offered to one.
//!
//! # What is written
//!
//! The first command runs the species and writes one `calibration/0.1` file
//! of residuals, with a same-sample summary that nothing in the engine
//! reads. The second runs nothing: it derives the held-out bundle
//! (`row-class-calibration/1`) from that file and the set, keyed by the
//! heaviest row of the substrate's elements
//! ([`qemicore_uq::calibration::row`]) — hydrogen to neon, or sodium to
//! argon — with one formula group in five fitting the bias, three setting
//! the half-width and one only assessed, as [`super::classes`] does for the
//! reference rung. The composite misses hypervalent second-row molecules by
//! several times what it misses first-row ones by, and the row is the key a
//! specification can decide. The pooled model is the whole closed-shell
//! population; the engine gives it to a closed-shell job with no row class.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use qemicore_uq::calibration::classed::{ClassRecord, PARTITION, Provenance};
use qemicore_uq::calibration::row::{self, Row, RowBundle};
use qemicore_uq::calibration::{Calibration, ErrorModel};
use qemicore_uq::estimator::ResidualUnits;
use qemicore_workflow::contract::COMPOSITE;

use super::classes::{formula, read, refused};
use super::{Cache, Derived, SET, Set};

/// The residuals this writes.
pub(crate) const OUTPUT: &str = "data/benchmarks/w4-11-composite-hydrogenation-calibration.json";
/// The held-out bundle by the heaviest row of the substrate's elements.
pub(crate) const ROWS_OUTPUT: &str = "data/benchmarks/w4-11-composite-row-classes.json";
/// The resumable cache of totals, per engine version.
const CACHE: &str = "target/w4-11-composite-energies.json";
/// The ceiling one species runs under: the cc-pVQZ second-order calculation
/// of the largest closed-shell species (propane, 405 functions) is what sets
/// it.
const MEMORY: u64 = 8 << 30;

/// One closed-shell species as the job the composite rung writes.
///
/// # Errors
/// As [`JobSpec::from_json`].
pub(super) fn job(xyz: &str, charge: i32) -> Result<JobSpec> {
    let mut spec = JobSpec::from_json(
        &serde_json::json!({"mol": {"geom": xyz, "charge": charge, "mult": 1}}).to_string(),
    )?;
    COMPOSITE.apply_to(&mut spec);
    Ok(spec)
}

/// The derived hydrogenations whose every species is closed-shell, in the
/// set's order.
fn closed_shell(set: &Set) -> Vec<Derived> {
    let multiplicity: BTreeMap<&str, u32> = set
        .species
        .iter()
        .map(|species| (species.name.as_str(), species.multiplicity))
        .collect();
    super::hydrogenations(set)
        .into_iter()
        .filter(|reaction| {
            reaction
                .systems
                .iter()
                .all(|name| multiplicity.get(name.as_str()) == Some(&1))
        })
        .collect()
}

fn set(root: &Path) -> Result<(Vec<u8>, Set)> {
    let bytes = read(root, SET)?;
    let set = serde_json::from_slice(&bytes)
        .map_err(|e| refused(SET, format!("not a benchmark set: {e}")))?;
    Ok((bytes, set))
}

/// Run every species of the closed-shell hydrogenations at the composite,
/// resuming from the cache, and return the totals.
fn totals(root: &Path, set: &Set, derived: &[Derived], limit: Option<usize>) -> Result<Cache> {
    let level = Calibration::key(COMPOSITE.method, COMPOSITE.basis);
    let engine = env!("CARGO_PKG_VERSION").to_string();
    let cache_path = root.join(CACHE);
    let mut cache: Cache = std::fs::read_to_string(&cache_path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .filter(|c: &Cache| c.engine == engine && c.level == level)
        .unwrap_or(Cache {
            engine,
            level,
            totals: BTreeMap::new(),
        });
    let needed: std::collections::BTreeSet<&str> = derived
        .iter()
        .flat_map(|reaction| reaction.systems.iter().map(String::as_str))
        .collect();
    let to_run: Vec<_> = set
        .species
        .iter()
        .filter(|species| needed.contains(species.name.as_str()))
        .take(limit.unwrap_or(usize::MAX))
        .collect();
    let ctx = Ctx::new().with_memory_limit(MEMORY);
    let started = Instant::now();
    for (k, species) in to_run.iter().enumerate() {
        if cache.totals.contains_key(&species.name) {
            continue;
        }
        let spec = job(&species.xyz, species.charge)?;
        let result = qemicore_workflow::execute(&ctx, &spec)?;
        if let Some(error) = result.error {
            return Err(QError::Internal {
                location: "calibrate::w4::composite".into(),
                message: format!("{}: {error}", species.name),
            });
        }
        cache
            .totals
            .insert(species.name.clone(), result.energy.total);
        eprintln!(
            "calibrate: [{:>3}/{}] {:<10} {:>16.8} Ha  ({:.0} s)",
            k + 1,
            to_run.len(),
            species.name,
            result.energy.total,
            started.elapsed().as_secs_f64()
        );
        if let Some(parent) = cache_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(
            &cache_path,
            serde_json::to_string(&cache).unwrap_or_default(),
        )
        .map_err(|e| QError::io(cache_path.display().to_string(), &e))?;
    }
    Ok(cache)
}

/// `calibrate --set w4-11-composite [--limit N]`: run the species and write
/// the residuals. `limit` runs only the first species, for a smoke test that
/// fits nothing.
///
/// # Errors
/// A species that fails is reported with its name and stops the run; the
/// cache keeps what landed.
pub(crate) fn run(root: &Path, coverage: f64, limit: Option<usize>) -> Result<()> {
    let (_, set) = set(root)?;
    let derived = closed_shell(&set);
    let cache = totals(root, &set, &derived, limit)?;
    if limit.is_some() {
        eprintln!("calibrate: smoke run done; nothing fitted");
        return Ok(());
    }
    let atomization = super::atomization_references(&set);
    let mut residuals = Vec::with_capacity(derived.len());
    let mut names = Vec::with_capacity(derived.len());
    let mut table = String::new();
    for reaction in &derived {
        let (computed, reference_kcal) =
            super::hydrogenation_energy(reaction, &cache.totals, &atomization)?;
        let residual = computed - Energy::kcal_per_mol(reference_kcal).as_hartree();
        residuals.push(residual);
        names.push(super::hydrogenation_name(reaction));
        let _ = writeln!(
            table,
            "{:<44} {:>9.2} {:>9.2} {:>+8.2}",
            reaction.name,
            Energy::hartree(computed).as_kcal_per_mol(),
            reference_kcal,
            Energy::hartree(residual).as_kcal_per_mol()
        );
    }
    eprintln!("calibrate: hydrogenation energies (kcal/mol): computed, W4, residual\n{table}");
    let model = ErrorModel::fit(
        COMPOSITE.method,
        COMPOSITE.basis,
        &set.name,
        "hydrogenation energy",
        residuals,
        coverage,
    )?;
    eprintln!(
        "calibrate: the composite vs {} hydrogenation: median {:+.3} kcal/mol, ±{:.3} at {:.0}% \
         ({} reactions, same-sample; the engine reads the held-out bundle, not this)",
        set.name,
        Energy::hartree(model.median).as_kcal_per_mol(),
        model.half_width_kcal(),
        100.0 * coverage,
        model.residuals.len()
    );
    let mut models = BTreeMap::new();
    models.insert(Calibration::key(COMPOSITE.method, COMPOSITE.basis), model);
    let calibration = Calibration {
        schema: crate::SCHEMA.into(),
        engine: env!("CARGO_PKG_VERSION").to_owned(),
        reference: set.name.clone(),
        reference_note: format!(
            "Hydrogenation energies of the closed-shell species of W4-11 ({SET}): every neutral \
             polyatomic species of multiplicity 1 closed to its elements' hydrides, X + n H2 -> \
             hydrides, with the reference energy minus the signed sum of the W4 atomization \
             energies, exact because the atoms cancel in a balanced reaction. The level is the \
             accuracy contract's coupled-cluster composite, keyed here by its coupled-cluster \
             part: {} — CCSD(T) in cc-pVDZ plus the MP2 focal-point correction to the \
             cc-pV[TQ]Z limit (method.focal_point), conventional frozen core, density-fitted \
             (engine.fock = \"df\"), each species run as the job the contract's rung writes. It \
             is NOT plain CCSD(T)/cc-pVDZ, whose residuals are several times wider. Every \
             species is closed-shell; no atom is run.",
            COMPOSITE.described()
        ),
        reactions: names,
        models,
    };
    let out = root.join(OUTPUT);
    std::fs::write(&out, calibration.to_json()? + "\n")
        .map_err(|e| QError::io(out.display().to_string(), &e))?;
    eprintln!("calibrate: wrote {}", out.display());
    Ok(())
}

fn calibration(root: &Path) -> Result<Calibration> {
    let text = String::from_utf8(read(root, OUTPUT)?)
        .map_err(|e| refused(OUTPUT, format!("not UTF-8: {e}")))?;
    let calibration = Calibration::from_json(&text)?;
    if calibration.engine != env!("CARGO_PKG_VERSION") {
        return Err(refused(
            OUTPUT,
            format!(
                "measured by engine {} and this build is {}; re-run `calibrate --set \
                 w4-11-composite` first",
                calibration.engine,
                env!("CARGO_PKG_VERSION")
            ),
        ));
    }
    Ok(calibration)
}

/// What the tool writes into the row bundle about itself.
const ROWS_COMMAND: &str = "cargo run --offline -p calibrate -- --set w4-11-composite-rows";

/// What the row bundle's numbers mean, for a reader who has only the file.
const ROWS_NOTE: &str = "Held-out models of the accuracy contract's coupled-cluster composite \
     against W4-11 (CCSD(T)/cc-pVDZ with the MP2 focal-point correction to the cc-pV[TQ]Z limit, \
     conventional frozen core, density-fitted), one per row class and one pooled, on the \
     hydrogenation energies of the closed-shell species. An observation is first-row when \
     every element of the species it is about is hydrogen to neon, and second-row when its \
     heaviest element is sodium to argon; nothing computed decides a label, and a job's class \
     is decided the same way from its elements alone. Within a class the distinct substrate \
     formulas, sorted bytewise, are dealt in turn one to training, three to calibration and \
     one to validation. The bias is the median of the training residuals; the half-width is \
     the exact-rank order statistic, at the stated coverage, of the largest calibration score \
     per formula; the validation observations fit nothing and are only assessed. No residual \
     is stored here: they are in the calibration file named under the quantity. What this is \
     not: the key was chosen after the pooled residuals were seen — the widest are SO3, SiF4, \
     SO2 and AlF3, hypervalent second-row molecules in a basis without tight d functions — so \
     the choice is not blind even though the key is a property of the specification; the \
     second-row class is every molecule with a sodium-to-argon element, hypervalent or not, \
     and takes the width the hypervalent ones set; it is a small population, so its \
     half-width is the largest of a handful of calibration scores and its validation part a \
     few formulas; the first-row class holds no lithium, helium or neon species and is a \
     claim about them only by the rule; the same H2 and hydride totals enter every \
     hydrogenation energy; the validation counts are measurements on W4-11 and certify \
     nothing about a job; and a job is one molecule where these are reaction energies. \
     coverage_verified is false.";

/// The row bundle this tool writes, from the files under `root`.
///
/// # Errors
/// An unreadable or malformed file, a calibration from another engine or
/// whose observations are not the set's, a substrate with an element past
/// argon, and anything [`RowBundle::build`] refuses.
pub(crate) fn row_bundle(ctx: &Ctx, root: &Path, coverage: f64) -> Result<RowBundle> {
    let (bytes, set) = set(root)?;
    let source = calibration(root)?;
    let derived = closed_shell(&set);
    let formulas: BTreeMap<String, String> = set
        .species
        .iter()
        .map(|species| (species.name.clone(), formula(&species.xyz)))
        .collect();
    let regenerated: Vec<(String, &str)> = derived
        .iter()
        .map(|reaction| {
            (
                super::hydrogenation_name(reaction),
                reaction.systems[0].as_str(),
            )
        })
        .collect();
    super::classes::held_to_names(OUTPUT, &source, &regenerated)?;
    let members = regenerated
        .iter()
        .map(|(name, substrate)| {
            let formula = formulas.get(*substrate).ok_or_else(|| {
                refused(
                    SET,
                    format!("{name:?} is about {substrate:?}, not a species"),
                )
            })?;
            row::Member::new(name, substrate, formula)
        })
        .collect::<Result<Vec<_>>>()?;
    let provenance = Provenance {
        population: set.name.clone(),
        population_file: SET.into(),
        population_blake3: blake3::hash(&bytes).to_hex().to_string(),
        command: ROWS_COMMAND.into(),
        note: ROWS_NOTE.into(),
    };
    let built = RowBundle::build(
        ctx,
        &row::Request {
            coverage,
            provenance: &provenance,
            inputs: &[row::Input {
                source: &source,
                source_file: OUTPUT,
                units: ResidualUnits::Hartree,
                members: &members,
            }],
        },
    )?;
    built.hold_to_population(&formulas)?;
    Ok(built)
}

/// One line per row population: what was fitted, or why nothing was.
fn report_rows(bundle: &RowBundle) -> Result<()> {
    let kcal = |hartree: f64| Energy::hartree(hartree).as_kcal_per_mol();
    for (quantity, record) in bundle.quantities() {
        for class in Row::ALL {
            match record.classes.get(&class) {
                Some(ClassRecord::Supported { .. }) => {
                    let adopted = bundle.adopt(quantity, class)?;
                    let fitted = adopted.estimate.prediction();
                    let evidence = &adopted.evidence;
                    eprintln!(
                        "calibrate: {quantity}, {}: {} observations; training {} gives median \
                         {:+.3} kcal/mol; {} calibration observations in {} formula groups give \
                         ±{:.3} at nominal {:.0}%; validation {}/{} observations inside \
                         (descriptive, coverage_verified=false)",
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

/// `calibrate --set w4-11-composite-rows [--check]`.
///
/// # Errors
/// Anything [`row_bundle`] refuses, a serialized bundle the reader would not
/// accept, a write that fails, or — under `--check` — a vendored file that is
/// not what would be written.
pub(crate) fn run_rows(root: &Path, coverage: f64, check: bool) -> Result<()> {
    let ctx = Ctx::new().with_memory_limit(crate::MEMORY_LIMIT);
    let built = row_bundle(&ctx, root, coverage)?;
    let json = built.to_json()? + "\n";
    let source = calibration(root)?;
    RowBundle::from_json(&ctx, &json, &[(OUTPUT, &source)])?;
    report_rows(&built)?;
    eprintln!(
        "calibrate: classes by {}, partition {PARTITION}; no species was run",
        row::RULE
    );
    let out = root.join(ROWS_OUTPUT);
    if check {
        let vendored =
            std::fs::read_to_string(&out).map_err(|e| QError::io(out.display().to_string(), &e))?;
        if vendored != json {
            return Err(refused(
                ROWS_OUTPUT,
                "the vendored composite row models are not what this build derives from the \
                 vendored W4-11 files; re-run `calibrate --set w4-11-composite-rows`"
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

    fn w4_11_absent() -> bool {
        !root().join(SET).is_file()
    }

    /// The job measured is the job the contract's rung writes: the
    /// focal-point member, the conventional frozen core and the fitted
    /// route, on a closed shell.
    #[test]
    fn a_species_is_run_as_the_rung_writes_it() {
        let spec = job("2\nh2\nH 0 0 0\nH 0 0 0.74\n", 0).expect("job");
        let value = serde_json::to_value(&spec).expect("json");
        assert_eq!(value["method"]["method"], "CCSD(T)");
        assert_eq!(value["method"]["basis"], "cc-pVDZ");
        assert_eq!(value["method"]["focal_point"]["basis"], "cc-pV[TQ]Z");
        assert_eq!(value["method"]["frozen_core"], "conventional");
        assert_eq!(value["engine"]["fock"], "df");
        assert_eq!(value["mol"]["mult"], 1);
    }

    /// Every species of a measured reaction is closed-shell, and the
    /// closed-shell substrates are the 91 the reference rung's closed-shell
    /// class holds.
    #[test]
    fn only_closed_shell_reactions_are_measured() {
        if w4_11_absent() {
            return;
        }
        let (_, set) = set(&root()).expect("set");
        let derived = closed_shell(&set);
        assert_eq!(derived.len(), 91);
        let multiplicity: BTreeMap<&str, u32> = set
            .species
            .iter()
            .map(|species| (species.name.as_str(), species.multiplicity))
            .collect();
        for reaction in &derived {
            for name in &reaction.systems {
                assert_eq!(multiplicity[name.as_str()], 1, "{}", reaction.name);
            }
        }
    }

    /// **The vendored row bundle is what this tool writes today**, byte for
    /// byte, and its two classes are the 65 first-row and 26 second-row
    /// substrates of the 91.
    #[test]
    fn the_vendored_row_models_are_what_this_tool_writes() {
        if w4_11_absent() {
            return;
        }
        let derived = row_bundle(&Ctx::new(), &root(), 0.9).expect("derive");
        let vendored = std::fs::read_to_string(root().join(ROWS_OUTPUT)).expect("vendored");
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
    }
}
