//! The top rung against W4-11: the calibration that turns the accuracy
//! contract's reference error from a literature heuristic into a measured
//! interval.
//!
//! Every species of the vendored set runs at the contract's reference rung,
//! `MP2/cc-pV[DT]Z`; each of the 140 atomization energies is formed from the
//! totals and its residual against the W4 value taken; one split-conformal
//! model at the requested coverage is fitted and written beside the set.
//!
//! Two things about how it runs. The jobs are density-fitted throughout
//! (`engine.fock = "df"`, RI-MP2 over the matched sets): the fit's error is
//! tens of micro-Hartree, three orders below the residuals being measured,
//! and it keeps a laptop's memory out of the picture where the dense
//! double-zeta-to-triple-zeta ladder would not. And the totals are cached
//! under `target/` as they land, so an interrupted run resumes rather than
//! restarts — a hundred and fifty species is long enough for a laptop to
//! sleep on.
//!
//! [`classes`] reads the two files this writes and the set, runs nothing, and
//! derives the held-out closed-shell, open-shell and pooled models the
//! contract adopts by a job's multiplicity.
//!
//! `reference` runs every species again to record what each run reports
//! about its own reference, holds the recomputed residuals to the two files
//! this writes, and derives held-out clean, not-clean and pooled models. It
//! changes neither file.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use qemicore_uq::calibration::{Calibration, ErrorModel};
use qemicore_workflow::contract::{Rung, reference_rung};
use serde::{Deserialize, Serialize};

pub(crate) mod classes;
pub(crate) mod composite;
pub(crate) mod reference;
pub(crate) mod rows;

/// The vendored set.
pub(crate) const SET: &str = "data/benchmarks/w4-11.json";
/// What this writes.
pub(crate) const OUTPUT: &str = "data/benchmarks/w4-11-calibration.json";
/// Where the hydrogenation-energy calibration derived from the same set goes.
pub(crate) const HYDROGENATION_OUTPUT: &str =
    "data/benchmarks/w4-11-hydrogenation-calibration.json";

/// The hydride each element closes to under hydrogenation, and its hydrogen
/// count. Elements absent here (beryllium, in W4-11) have no hydride in the
/// set and their species are left out of the derived reactions.
const HYDRIDES: &[(&str, &str, i32)] = &[
    ("B", "bh3", 3),
    ("C", "ch4", 4),
    ("N", "nh3", 3),
    ("O", "h2o", 2),
    ("F", "hf", 1),
    ("Al", "alh3", 3),
    ("Si", "sih4", 4),
    ("P", "ph3", 3),
    ("S", "h2s", 2),
    ("Cl", "hcl", 1),
];
/// The resumable cache of totals, per engine version.
const CACHE: &str = "target/w4-11-energies.json";

#[derive(Debug, Deserialize)]
struct Set {
    name: String,
    species: Vec<Species>,
    reactions: Vec<Reaction>,
}

#[derive(Debug, Deserialize)]
struct Species {
    name: String,
    charge: i32,
    multiplicity: u32,
    xyz: String,
}

#[derive(Debug, Deserialize)]
struct Reaction {
    index: u32,
    systems: Vec<String>,
    stoichiometry: Vec<i32>,
    reference_kcal_mol: f64,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct Cache {
    engine: String,
    level: String,
    totals: BTreeMap<String, f64>,
}

/// One species as the job this tool measures it with: the rung's method and
/// basis, density-fitted, the charge and multiplicity the set declares.
///
/// Shared with [`super::ingest`], so a set the user supplies is measured by the
/// request W4-11 was and the two calibrations are about the same calculation.
///
/// The request is built as a JSON value, so the geometry is escaped as JSON.
/// It was once written with `{:?}`, which is Rust's escaping and not JSON's:
/// the two agree on every byte of the vendored set, and part on a character
/// Rust writes as `\u{..}`, which a file the user supplies may hold.
///
/// # Errors
/// As [`JobSpec::from_json`].
pub(super) fn job(xyz: &str, charge: i32, multiplicity: u32, rung: &Rung) -> Result<JobSpec> {
    JobSpec::from_json(
        &serde_json::json!({
            "mol": {"geom": xyz, "charge": charge, "mult": multiplicity},
            "method": {"method": rung.method, "basis": rung.basis},
            "engine": {"fock": "df"}
        })
        .to_string(),
    )
}

/// A reaction energy from species totals, Hartree: the signed sum in the
/// order the reaction lists its species. `None` when one has no total.
///
/// Shared with [`super::ingest`] for the same reason as [`job`], and because
/// the order of a floating-point sum is part of the number.
pub(super) fn reaction_energy(
    systems: &[String],
    stoichiometry: &[i32],
    totals: &BTreeMap<String, f64>,
) -> Option<f64> {
    systems
        .iter()
        .zip(stoichiometry)
        .map(|(name, coefficient)| {
            totals
                .get(name)
                .copied()
                .map(|e| f64::from(*coefficient) * e)
        })
        .sum::<Option<f64>>()
}

/// Run the set and write the calibration. `limit` runs only the first
/// species, for a smoke test that does not fit anything.
///
/// # Errors
/// A species that fails is reported with its name and stops the run; the
/// cache keeps what landed.
#[allow(
    clippy::too_many_lines,
    reason = "one pass: load, run or resume, tabulate, fit, write; the smoke-run and cache branches are what make it long and they read best inline"
)]
pub(crate) fn run(root: &Path, coverage: f64, limit: Option<usize>) -> Result<()> {
    let path = root.join(SET);
    let text =
        std::fs::read_to_string(&path).map_err(|e| QError::io(path.display().to_string(), &e))?;
    let set: Set = serde_json::from_str(&text).map_err(|e| QError::InvalidInput {
        field: SET.into(),
        message: format!("not a benchmark set: {e}"),
    })?;
    let rung = reference_rung();
    let level = Calibration::key(rung.method, rung.basis);
    let engine = env!("CARGO_PKG_VERSION").to_string();

    let cache_path = root.join(CACHE);
    let mut cache: Cache = std::fs::read_to_string(&cache_path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .filter(|c: &Cache| c.engine == engine && c.level == level)
        .unwrap_or(Cache {
            engine: engine.clone(),
            level: level.clone(),
            totals: BTreeMap::new(),
        });

    let ctx = Ctx::new().with_memory_limit(4 << 30);
    let started = Instant::now();
    let to_run: Vec<&Species> = set
        .species
        .iter()
        .take(limit.unwrap_or(usize::MAX))
        .collect();
    for (k, species) in to_run.iter().enumerate() {
        if cache.totals.contains_key(&species.name) {
            continue;
        }
        let spec = job(&species.xyz, species.charge, species.multiplicity, rung)?;
        let result = qemicore_workflow::execute(&ctx, &spec)?;
        if let Some(error) = result.error {
            return Err(QError::Internal {
                location: "calibrate::w4".into(),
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
    if limit.is_some() {
        eprintln!("calibrate: smoke run done; nothing fitted");
        return Ok(());
    }

    let mut residuals = Vec::with_capacity(set.reactions.len());
    let mut names = Vec::with_capacity(set.reactions.len());
    let mut table = String::new();
    for reaction in &set.reactions {
        let computed = atomization_energy(reaction, &cache.totals)?;
        let reference = Energy::kcal_per_mol(reaction.reference_kcal_mol).as_hartree();
        // Atomization energies are written as products minus reactants; the
        // stoichiometry above already carries the signs.
        let residual = computed - reference;
        residuals.push(residual);
        names.push(atomization_name(reaction));
        let _ = writeln!(
            table,
            "{:>4} {:<32} {:>9.2} {:>9.2} {:>+8.2}",
            reaction.index,
            reaction.systems.join(" "),
            Energy::hartree(computed).as_kcal_per_mol(),
            reaction.reference_kcal_mol,
            Energy::hartree(residual).as_kcal_per_mol()
        );
    }
    eprintln!("calibrate: atomization energies (kcal/mol): computed, W4, residual\n{table}");
    let model = ErrorModel::fit(
        rung.method,
        rung.basis,
        &set.name,
        "total atomization energy",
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
    let mut models = BTreeMap::new();
    models.insert(level.clone(), model);
    let calibration = Calibration {
        schema: super::SCHEMA.into(),
        engine: engine.clone(),
        reference: set.name.clone(),
        reference_note: format!(
            "W4-11: 140 total atomization energies at the W4 level (CCSD(T)/CBS with core, \
             relativistic and higher-order corrections; Karton, Daon, Martin and Ruscic 2011), \
             the vendored set data/benchmarks/w4-11.json. The rung was run density-fitted \
             (engine.fock = \"df\", RI-MP2 over the matched RIFIT sets), whose error is three \
             orders below these residuals. Open-shell species ran unrestricted. This is a \
             calibration against a CCSD(T)-quality truth on main-group atomization energies; \
             it says how far {level} lies from that on molecules of this kind, and nothing \
             about other kinds."
        ),
        reactions: names,
        models,
    };
    let out = root.join(OUTPUT);
    std::fs::write(&out, calibration.to_json()? + "\n")
        .map_err(|e| QError::io(out.display().to_string(), &e))?;
    eprintln!("calibrate: wrote {}", out.display());
    hydrogenation(
        root,
        &set,
        &cache,
        (rung.method, rung.basis),
        &engine,
        coverage,
    )
}

/// An atomization energy of the set from species totals, Hartree.
/// `reference` recomputes the vendored residuals through this and
/// [`hydrogenation_energy`], so its drift guard compares like with like.
fn atomization_energy(reaction: &Reaction, totals: &BTreeMap<String, f64>) -> Result<f64> {
    reaction_energy(&reaction.systems, &reaction.stoichiometry, totals).ok_or_else(|| {
        QError::Internal {
            location: "calibrate::w4".into(),
            message: format!("reaction {} has a species without a total", reaction.index),
        }
    })
}

/// The W4 atomization energy of every species the set gives one for,
/// kcal/mol.
fn atomization_references(set: &Set) -> BTreeMap<&str, f64> {
    set.reactions
        .iter()
        .filter(|reaction| reaction.stoichiometry.first() == Some(&-1))
        .map(|reaction| (reaction.systems[0].as_str(), reaction.reference_kcal_mol))
        .collect()
}

/// A derived hydrogenation energy from species totals, in Hartree, and its W4
/// reference, in kcal/mol.
///
/// The atoms cancel in a balanced reaction, so the reference is minus the
/// signed sum of the atomization energies.
fn hydrogenation_energy(
    reaction: &Derived,
    totals: &BTreeMap<String, f64>,
    atomization: &BTreeMap<&str, f64>,
) -> Result<(f64, f64)> {
    let terms = reaction.systems.iter().zip(&reaction.coefficients);
    let computed: Option<f64> = terms
        .clone()
        .map(|(name, c)| totals.get(name.as_str()).map(|e| c * e))
        .sum();
    let reference_kcal: Option<f64> = terms
        .map(|(name, c)| atomization.get(name.as_str()).map(|tae| -c * tae))
        .sum();
    let (Some(computed), Some(reference_kcal)) = (computed, reference_kcal) else {
        return Err(QError::Internal {
            location: "calibrate::w4".into(),
            message: format!("{} has a species without a total", reaction.name),
        });
    };
    Ok((computed, reference_kcal))
}

/// What an atomization energy is called in the calibration this writes.
/// [`classes`] regenerates the names to tie each observation to its species.
fn atomization_name(reaction: &Reaction) -> String {
    format!("W4-11 #{} {}", reaction.index, reaction.systems.join(" "))
}

/// What a derived hydrogenation energy is called in its calibration.
fn hydrogenation_name(reaction: &Derived) -> String {
    format!("W4-11 hydrogenation: {}", reaction.name)
}

/// A reaction derived from the set: products positive, reactants negative.
struct Derived {
    name: String,
    systems: Vec<String>,
    coefficients: Vec<f64>,
}

/// The element counts of an xyz block, keyed by the symbol as written.
fn composition(xyz: &str) -> BTreeMap<String, i32> {
    let mut counts = BTreeMap::new();
    for line in xyz.lines().skip(2) {
        if let Some(symbol) = line.split_whitespace().next() {
            *counts.entry(symbol.to_owned()).or_insert(0) += 1;
        }
    }
    counts
}

/// Every neutral polyatomic species closed to its elements' hydrides.
///
/// X + n H₂ → Σ hydride, with n fixed by hydrogen balance and half-integral
/// for a radical. Heavy atoms are conserved and, for closed-shell species, so
/// are electron pairs; the hydrides themselves and H₂ are left out because
/// their reaction would be empty.
fn hydrogenations(set: &Set) -> Vec<Derived> {
    let mut out = Vec::new();
    for species in &set.species {
        let is_hydride = HYDRIDES.iter().any(|(_, name, _)| *name == species.name);
        if species.charge != 0 || species.name == "h2" || is_hydride {
            continue;
        }
        let counts = composition(&species.xyz);
        if counts.values().sum::<i32>() < 2 {
            continue;
        }
        let mut systems = vec![species.name.clone(), "h2".to_owned()];
        let mut coefficients = vec![-1.0, 0.0];
        let mut needed = 0;
        let mut have = 0;
        let mut closes = true;
        for (symbol, &n) in &counts {
            if symbol.eq_ignore_ascii_case("H") {
                have += n;
                continue;
            }
            let Some((_, hydride, hydrogens)) = HYDRIDES
                .iter()
                .find(|(element, _, _)| element.eq_ignore_ascii_case(symbol))
            else {
                closes = false;
                break;
            };
            systems.push((*hydride).to_owned());
            coefficients.push(f64::from(n));
            needed += n * hydrogens;
        }
        if !closes {
            continue;
        }
        coefficients[1] = -f64::from(needed - have) / 2.0;
        let products = systems[2..]
            .iter()
            .zip(&coefficients[2..])
            .map(|(name, c)| format!("{c} {name}"))
            .collect::<Vec<_>>()
            .join(" + ");
        let name = format!("{} + {} h2 -> {products}", species.name, -coefficients[1]);
        out.push(Derived {
            name,
            systems,
            coefficients,
        });
    }
    out
}

/// Fits the hydrogenation-energy model over the cached totals and writes it.
fn hydrogenation(
    root: &Path,
    set: &Set,
    cache: &Cache,
    (method, basis): (&str, &str),
    engine: &str,
    coverage: f64,
) -> Result<()> {
    let atomization = atomization_references(set);
    let derived = hydrogenations(set);
    let mut residuals = Vec::with_capacity(derived.len());
    let mut names = Vec::with_capacity(derived.len());
    let mut table = String::new();
    for reaction in &derived {
        let (computed, reference_kcal) =
            hydrogenation_energy(reaction, &cache.totals, &atomization)?;
        let residual = computed - Energy::kcal_per_mol(reference_kcal).as_hartree();
        residuals.push(residual);
        names.push(hydrogenation_name(reaction));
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
        method,
        basis,
        &set.name,
        "hydrogenation energy",
        residuals,
        coverage,
    )?;
    eprintln!(
        "calibrate: {method}/{basis} vs {} hydrogenation: median {:+.3} kcal/mol, ±{:.3} at \
         {:.0}% ({} reactions)",
        set.name,
        Energy::hartree(model.median).as_kcal_per_mol(),
        model.half_width_kcal(),
        100.0 * coverage,
        model.residuals.len()
    );
    let mut models = BTreeMap::new();
    models.insert(Calibration::key(method, basis), model);
    let calibration = Calibration {
        schema: super::SCHEMA.into(),
        engine: engine.to_owned(),
        reference: set.name.clone(),
        reference_note: format!(
            "Hydrogenation energies derived from W4-11 (data/benchmarks/w4-11.json): every \
             neutral polyatomic species closed to its elements' hydrides, X + n H2 -> hydrides, \
             with the reference energy minus the signed sum of the W4 atomization energies, \
             exact because the atoms cancel in a balanced reaction. Heavy atoms are conserved \
             and, for closed-shell species, electron pairs, so these measure what a relative \
             energy between molecules of the same bonds sees, where the atomization energies \
             in {OUTPUT} measure the worst case. Totals as for that file: {method}/{basis} \
             density-fitted, open shells unrestricted."
        ),
        reactions: names,
        models,
    };
    let out = root.join(HYDROGENATION_OUTPUT);
    std::fs::write(&out, calibration.to_json()? + "\n")
        .map_err(|e| QError::io(out.display().to_string(), &e))?;
    eprintln!("calibrate: wrote {}", out.display());
    Ok(())
}
