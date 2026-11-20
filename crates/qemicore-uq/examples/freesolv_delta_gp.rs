//! The training driver of the SMD residual model
//! (`qemicore_uq::learned::residual`) on FreeSolv hydration free energies.
//!
//! Run once, in release, never as a test:
//!
//! ```text
//! cargo run --release --offline -p qemicore-uq \
//!     --example freesolv_delta_gp -- compute data/solvation/freesolv \
//!     data/solvation/delta-gp/smd-hf-631gs-water-features.jsonl --max-heavy 10
//! cargo run --release --offline -p qemicore-uq \
//!     --example freesolv_delta_gp -- train \
//!     data/solvation/delta-gp/smd-hf-631gs-water-features.jsonl \
//!     data/solvation/delta-gp/smd-hf-631gs-water-model.json \
//!     data/solvation/delta-gp/smd-hf-631gs-water-report.json
//! ```
//!
//! `compute` runs, for every FreeSolv molecule of SMD's elements with at most
//! `--max-heavy` heavy atoms, a gas-phase RHF/6-31G* SCF and one in SMD water
//! (IEF-PCM, the crate defaults) at the FreeSolv geometry, without
//! optimisation, and appends one JSON line of features per molecule
//! (`qemicore_solv::residual_features`). It resumes: molecules already in the
//! output file are skipped, and a molecule whose calculation fails is written
//! with its error and not retried.
//!
//! `train` groups molecules by their first checkmol functional group
//! (FreeSolv's `groups.txt`), runs five group folds, an element hold-out of
//! bromine, and writes the fold-0 model and a report of every metric.
//!
//! `hash <files…>` prints the BLAKE3 of each file.

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::print_stdout,
    reason = "a driver: counts to floats for averages, one long main per subcommand, progress on stdout"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;
use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::HARTREE_PER_KCAL_MOL;
use qemicore_common::{QError, Result};
use qemicore_ints::MdEngine;
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_scf::fock::Density;
use qemicore_scf::{ScfSettings, rhf};
use qemicore_solv::ief;
use qemicore_solv::krylov::{KrylovSettings, Solver};
use qemicore_solv::residual_features::{self, Features, Input};
use qemicore_solv::smd::{self, Solvent};
use qemicore_uq::learned::calibrate::Score;
use qemicore_uq::learned::residual::{
    self, FOLDS, Metrics, Model, Partition, Provenance, Record, Settings, Stamp, TrainingSet,
};
use serde::{Deserialize, Serialize};

const LEVEL: &str = "RHF/6-31G*";
const BASIS: &str = "6-31G*";
const DATASET: &str =
    "FreeSolv v0.52 (MobleyLab/FreeSolv 6c7d19b4b565537365ffd22006aa2cd4643200c6)";
const SEED: u64 = 0;

/// One line of the features file.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Line {
    id: String,
    name: String,
    group: String,
    /// Experimental hydration free energy, kcal/mol.
    expt: f64,
    /// Its FreeSolv uncertainty, kcal/mol.
    expt_uncertainty: f64,
    heavy_atoms: usize,
    features: Option<Features>,
    error: Option<String>,
    seconds: f64,
}

struct Entry {
    name: String,
    expt: f64,
    uncertainty: f64,
}

fn read(path: &Path) -> Result<String> {
    std::fs::read_to_string(path).map_err(|error| QError::InvalidInput {
        field: "path".into(),
        message: format!("{}: {error}", path.display()),
    })
}

fn database(dir: &Path) -> Result<BTreeMap<String, Entry>> {
    let mut out = BTreeMap::new();
    for line in read(&dir.join("database.txt"))?.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split(';').map(str::trim).collect();
        let number = |i: usize| -> Result<f64> {
            fields[i].parse().map_err(|_| QError::InvalidInput {
                field: "database.txt".into(),
                message: line.to_string(),
            })
        };
        out.insert(
            fields[0].to_string(),
            Entry {
                name: fields[2].to_string(),
                expt: number(3)?,
                uncertainty: number(4)?,
            },
        );
    }
    Ok(out)
}

/// The first checkmol group of each compound, or `no functional group`.
fn groups(dir: &Path) -> Result<BTreeMap<String, String>> {
    let mut out = BTreeMap::new();
    for line in read(&dir.join("groups.txt"))?.lines().skip(1) {
        let fields: Vec<&str> = line.split(';').map(str::trim).collect();
        if fields.len() < 2 {
            continue;
        }
        let first = fields[2..]
            .iter()
            .find(|g| !g.is_empty())
            .map_or("no functional group", |g| g);
        out.insert(fields[0].to_string(), first.to_string());
    }
    Ok(out)
}

fn geometries(dir: &Path) -> Result<BTreeMap<String, Vec<(String, [f64; 3])>>> {
    let text = read(&dir.join("geometries.xyz"))?;
    let mut lines = text.lines();
    let mut out = BTreeMap::new();
    let bad = |what: &str| QError::InvalidInput {
        field: "geometries.xyz".into(),
        message: what.into(),
    };
    while let Some(count) = lines.next() {
        let n: usize = count.trim().parse().map_err(|_| bad(count))?;
        let id = lines
            .next()
            .ok_or_else(|| bad("missing id"))?
            .trim()
            .to_string();
        let mut atoms = Vec::with_capacity(n);
        for _ in 0..n {
            let line = lines.next().ok_or_else(|| bad("missing atom"))?;
            let t: Vec<&str> = line.split_whitespace().collect();
            let coordinate = |i: usize| t[i].parse::<f64>().map_err(|_| bad(line));
            atoms.push((
                t[0].to_string(),
                [coordinate(1)?, coordinate(2)?, coordinate(3)?],
            ));
        }
        out.insert(id, atoms);
    }
    Ok(out)
}

/// SMD's water, written out rather than looked up by name, so that the
/// stamp does not move if the named-solvent table does.
fn water() -> Solvent {
    Solvent::Water {
        epsilon: smd::WATER_DIELECTRIC,
    }
}

/// IEF-PCM options: dense below the dense ceiling (bit for bit the default
/// path), Krylov above it, so molecules past 2048 surface elements are not
/// refused.
fn options() -> ief::Options {
    ief::Options {
        solver: Solver::Automatic(KrylovSettings::default()),
        ..ief::Options::default()
    }
}

fn stamp() -> Stamp {
    Stamp {
        quantity: "hydration free energy, 1 M ideal gas to 1 M aqueous solution, Hartree".into(),
        model: residual_features::stamp_settings(&smd::Settings::new(water()), &options()),
        level: LEVEL.into(),
        engine: format!("qemicore {}", env!("CARGO_PKG_VERSION")),
        feature_schema: residual_features::SCHEMA.into(),
        feature_names: residual_features::NAMES
            .iter()
            .map(|name| (*name).to_string())
            .collect(),
    }
}

fn compute_one(ctx: &Ctx, atoms: &[(String, [f64; 3])]) -> Result<Features> {
    let atoms: Vec<Atom> = atoms
        .iter()
        .map(|(symbol, r)| Atom::new(symbol, Point::angstrom(r[0], r[1], r[2])))
        .collect::<Result<_>>()?;
    let mol = Molecule::new(atoms, 0, 1)?;
    let engine = MdEngine::new();
    let basis = BasisSet::build(BASIS, &mol)?;
    let gas = rhf::run(ctx, &mol, &basis, &engine, ScfSettings::default())?;
    let settings = smd::Settings::new(water());
    let term = smd::run_with_options(ctx, &mol, &basis, &engine, settings, options())?;
    let solvated = rhf::run_with(
        ctx,
        &mol,
        &basis,
        &engine,
        ScfSettings::default(),
        Some(&term),
    )?;
    residual_features::run(
        ctx,
        &Input {
            molecule: &mol,
            basis: &basis,
            smd: &term,
            gas_density: Density::Restricted(&gas.density),
            gas_total: gas.energy_total,
            solvated_density: Density::Restricted(&solvated.density),
            solvated_total: solvated.energy_total,
        },
        &residual_features::Settings::default(),
    )
}

fn compute(args: &[String]) -> Result<()> {
    let dir = Path::new(&args[0]);
    let output = Path::new(&args[1]);
    let mut max_heavy = 10_usize;
    let mut limit = usize::MAX;
    let mut only: Option<String> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--max-heavy" => max_heavy = args[i + 1].parse().unwrap_or(max_heavy),
            "--limit" => limit = args[i + 1].parse().unwrap_or(limit),
            "--only" => only = Some(args[i + 1].clone()),
            other => println!("ignoring {other}"),
        }
        i += 2;
    }
    let entries = database(dir)?;
    let families = groups(dir)?;
    let structures = geometries(dir)?;
    let done: BTreeSet<String> = std::fs::read_to_string(output)
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str::<Line>(line).ok())
        .map(|line| line.id)
        .collect();
    let allowed: BTreeSet<&str> = ["H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br"].into();
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(output)
        .map_err(|error| QError::InvalidInput {
            field: "output".into(),
            message: error.to_string(),
        })?;
    let ctx = Ctx::new();
    let mut count = 0;
    let started = Instant::now();
    for (id, atoms) in &structures {
        if only.as_ref().is_some_and(|wanted| wanted != id) {
            continue;
        }
        let heavy = atoms.iter().filter(|(symbol, _)| symbol != "H").count();
        if heavy > max_heavy
            || !atoms
                .iter()
                .all(|(symbol, _)| allowed.contains(symbol.as_str()))
            || done.contains(id)
        {
            continue;
        }
        if count >= limit {
            break;
        }
        count += 1;
        let entry = &entries[id];
        let clock = Instant::now();
        let result = compute_one(&ctx, atoms);
        let seconds = clock.elapsed().as_secs_f64();
        let (features, error) = match result {
            Ok(features) => (Some(features), None),
            Err(error) => (None, Some(format!("{error:?}"))),
        };
        let line = Line {
            id: id.clone(),
            name: entry.name.clone(),
            group: families
                .get(id)
                .cloned()
                .unwrap_or_else(|| "no functional group".into()),
            expt: entry.expt,
            expt_uncertainty: entry.uncertainty,
            heavy_atoms: heavy,
            features,
            error,
            seconds,
        };
        println!(
            "{count:4} {id:>16} {:>40} heavy {heavy:2} {seconds:7.1} s  total {:7.0} s  {}",
            line.name,
            started.elapsed().as_secs_f64(),
            line.features.as_ref().map_or_else(
                || line.error.clone().unwrap_or_default(),
                |f| format!(
                    "SMD {:+.2} vs expt {:+.2} kcal/mol",
                    f.base / HARTREE_PER_KCAL_MOL,
                    line.expt
                )
            )
        );
        let text = serde_json::to_string(&line).map_err(|error| QError::Internal {
            location: "freesolv_delta_gp".into(),
            message: error.to_string(),
        })?;
        writeln!(file, "{text}").map_err(|error| QError::Internal {
            location: "freesolv_delta_gp".into(),
            message: error.to_string(),
        })?;
    }
    Ok(())
}

fn print_metrics(label: &str, m: &Metrics) -> String {
    format!(
        "{label:<34} n {:4} groups {:3} | base MAE {:5.2} RMSE {:5.2} MSE {:+5.2} | corrected \
         MAE {:5.2} RMSE {:5.2} MSE {:+5.2} | in domain {:4} | coverage {:.3} (in domain {:.3}, \
         groups {:.3}) | mean half-width {:5.2}",
        m.count,
        m.groups,
        m.base_mae,
        m.base_rmse,
        m.base_mse,
        m.corrected_mae,
        m.corrected_rmse,
        m.corrected_mse,
        m.in_domain,
        m.coverage,
        m.in_domain_coverage,
        m.group_coverage,
        m.mean_half_width
    )
}

/// Pool test metrics of several folds by their record counts.
fn pool(all: &[Metrics]) -> Metrics {
    let n: usize = all.iter().map(|m| m.count).sum();
    let weight = |f: &dyn Fn(&Metrics) -> f64| -> f64 {
        all.iter().map(|m| f(m) * m.count as f64).sum::<f64>() / n as f64
    };
    let rms = |f: &dyn Fn(&Metrics) -> f64| -> f64 {
        (all.iter()
            .map(|m| f(m).powi(2) * m.count as f64)
            .sum::<f64>()
            / n as f64)
            .sqrt()
    };
    let in_domain: usize = all.iter().map(|m| m.in_domain).sum();
    let covered_in: f64 = all
        .iter()
        .filter(|m| m.in_domain > 0)
        .map(|m| m.in_domain_coverage * m.in_domain as f64)
        .sum();
    let groups: usize = all.iter().map(|m| m.groups).sum();
    let group_hits: f64 = all.iter().map(|m| m.group_coverage * m.groups as f64).sum();
    Metrics {
        count: n,
        groups,
        base_mse: weight(&|m| m.base_mse),
        base_mae: weight(&|m| m.base_mae),
        base_rmse: rms(&|m| m.base_rmse),
        corrected_mse: weight(&|m| m.corrected_mse),
        corrected_mae: weight(&|m| m.corrected_mae),
        corrected_rmse: rms(&|m| m.corrected_rmse),
        in_domain,
        coverage: weight(&|m| m.coverage),
        in_domain_coverage: covered_in / in_domain.max(1) as f64,
        group_coverage: group_hits / groups as f64,
        mean_half_width: weight(&|m| m.mean_half_width),
    }
}

fn train(args: &[String]) -> Result<()> {
    let features = Path::new(&args[0]);
    let model_path = Path::new(&args[1]);
    let report_path = Path::new(&args[2]);
    let date = args.get(3).cloned().unwrap_or_else(|| "2026-11-09".into());
    let lines: Vec<Line> = read(features)?
        .lines()
        .filter_map(|line| serde_json::from_str::<Line>(line).ok())
        .collect();
    let failed: Vec<&Line> = lines
        .iter()
        .filter(|line| line.features.is_none())
        .collect();
    let max_heavy = lines.iter().map(|line| line.heavy_atoms).max().unwrap_or(0);
    let records: Vec<Record> = lines
        .iter()
        .filter_map(|line| {
            let f = line.features.as_ref()?;
            Some(Record {
                id: line.id.clone(),
                group: line.group.clone(),
                features: f.values.clone(),
                elements: f.elements.clone(),
                base: f.base,
                reference: line.expt * HARTREE_PER_KCAL_MOL,
            })
        })
        .collect();
    let provenance = Provenance {
        dataset: DATASET.into(),
        reference: "experiment (FreeSolv expt, kcal/mol converted to Hartree)".into(),
        system_class: format!(
            "neutral FreeSolv solutes of H, C, N, O, F, P, S, Cl, Br with at most {max_heavy} \
             heavy atoms, FreeSolv geometries unoptimised"
        ),
        date,
    };
    let set = TrainingSet {
        stamp: stamp(),
        provenance: provenance.clone(),
        records: records.clone(),
    };
    let ctx = Ctx::new();
    let mut report = String::new();
    let mut json = serde_json::Map::new();
    writeln!(
        report,
        "{} molecules computed, {} failed, {} groups",
        records.len(),
        failed.len(),
        records
            .iter()
            .map(|r| r.group.as_str())
            .collect::<BTreeSet<_>>()
            .len()
    )
    .ok();
    for line in &failed {
        writeln!(
            report,
            "  failed {} {}: {:?}",
            line.id, line.name, line.error
        )
        .ok();
    }

    let partitions = residual::folds(&records, FOLDS, SEED)?;
    let mut fold_models = Vec::new();
    for (score_name, score) in [
        ("normalised", Score::Normalised),
        ("absolute", Score::Absolute),
    ] {
        let mut settings = Settings::default();
        settings.calibration.score = score;
        let mut tests = Vec::new();
        for (index, partition) in partitions.iter().enumerate() {
            let clock = Instant::now();
            let model = residual::run(&ctx, &set, partition, &settings)?;
            let metrics = model
                .stored()
                .test_metrics
                .clone()
                .ok_or_else(|| QError::Internal {
                    location: "train".into(),
                    message: "no test metrics".into(),
                })?;
            let trial = model
                .stored()
                .trials
                .iter()
                .map(|t| {
                    format!(
                        "{:?} l={:.3} eta={:.3e} lml={:.2}",
                        t.kernel, t.length_scale, t.nugget, t.log_marginal_likelihood
                    )
                })
                .collect::<Vec<_>>()
                .join("; ");
            writeln!(
                report,
                "{}  [{:.1} s; train {} cal {} test {}; {trial}; quantile {:.3}, threshold {:.4}]",
                print_metrics(&format!("{score_name} fold {index}"), &metrics),
                clock.elapsed().as_secs_f64(),
                model.stored().training.len(),
                model.stored().calibration.len(),
                metrics.count,
                model.stored().interval.quantile,
                model.stored().interval.threshold,
            )
            .ok();
            tests.push(metrics);
            if score == Score::Absolute {
                fold_models.push(model);
            }
        }
        let pooled = pool(&tests);
        writeln!(
            report,
            "{}",
            print_metrics(&format!("{score_name} pooled 5 folds"), &pooled)
        )
        .ok();
        json.insert(
            format!("folds_{score_name}"),
            serde_json::to_value(&tests).unwrap_or_default(),
        );
        json.insert(
            format!("pooled_{score_name}"),
            serde_json::to_value(&pooled).unwrap_or_default(),
        );
    }

    // A comparison, not the vendored model: the physics features alone
    // (energies, cavity, ε, σ moments, charge), without the element counts.
    // Unseen elements are still caught by the element list.
    let physics: Vec<usize> = (0..14).collect();
    let mut physics_stamp = stamp();
    physics_stamp.feature_names = physics
        .iter()
        .map(|&i| residual_features::NAMES[i].to_string())
        .collect();
    let physics_set = TrainingSet {
        stamp: physics_stamp,
        provenance: provenance.clone(),
        records: records
            .iter()
            .map(|r| Record {
                features: physics.iter().map(|&i| r.features[i]).collect(),
                ..r.clone()
            })
            .collect(),
    };
    let mut tests = Vec::new();
    for partition in &partitions {
        let model = residual::run(&ctx, &physics_set, partition, &Settings::default())?;
        if let Some(metrics) = model.stored().test_metrics.clone() {
            tests.push(metrics);
        }
    }
    let pooled = pool(&tests);
    writeln!(
        report,
        "{}",
        print_metrics("physics-only features, pooled", &pooled)
    )
    .ok();
    json.insert(
        "pooled_physics_only".into(),
        serde_json::to_value(&pooled).unwrap_or_default(),
    );

    // Element hold-out: every bromine compound is the test group.
    let mut held = records.clone();
    for record in &mut held {
        if record.elements.contains(&35) {
            record.group = "held-out: contains Br".into();
        }
    }
    let rest: Vec<Record> = held
        .iter()
        .filter(|r| !r.elements.contains(&35))
        .cloned()
        .collect();
    let base = residual::folds(&rest, FOLDS, SEED)?.remove(0);
    let mut training = base.training.clone();
    training.extend(base.test.clone());
    training.sort();
    let partition = Partition {
        training,
        calibration: base.calibration,
        test: vec!["held-out: contains Br".into()],
    };
    let model = residual::run(
        &ctx,
        &TrainingSet {
            stamp: stamp(),
            provenance: provenance.clone(),
            records: held,
        },
        &partition,
        &Settings::default(),
    )?;
    if let Some(metrics) = &model.stored().test_metrics {
        writeln!(report, "{}", print_metrics("bromine held out", metrics)).ok();
        json.insert(
            "bromine_held_out".into(),
            serde_json::to_value(metrics).unwrap_or_default(),
        );
    }

    let model: Model = fold_models.swap_remove(0);
    let text = model.to_json()?;
    std::fs::write(model_path, &text).map_err(|error| QError::Internal {
        location: "write model".into(),
        message: error.to_string(),
    })?;
    // The written file must load and replay.
    let loaded = Model::from_json(&ctx, &text, &stamp())?;
    writeln!(
        report,
        "model: fold 0, hash {}, blake3 of file {}, reloaded and replayed: {}",
        model.hash(),
        blake3::hash(text.as_bytes()).to_hex(),
        loaded.hash() == model.hash()
    )
    .ok();
    json.insert("model_hash".into(), model.hash().into());
    json.insert("report".into(), report.clone().into());
    std::fs::write(
        report_path,
        serde_json::to_string_pretty(&json).unwrap_or_default(),
    )
    .map_err(|error| QError::Internal {
        location: "write report".into(),
        message: error.to_string(),
    })?;
    print!("{report}");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("compute") if args.len() >= 3 => compute(&args[1..]),
        Some("train") if args.len() >= 4 => train(&args[1..]),
        Some("hash") => {
            for path in &args[1..] {
                let bytes = std::fs::read(path).map_err(|error| QError::InvalidInput {
                    field: "path".into(),
                    message: error.to_string(),
                })?;
                println!("{}  {path}", blake3::hash(&bytes).to_hex());
            }
            Ok(())
        }
        _ => {
            println!(
                "usage: compute <freesolv dir> <features.jsonl> [--max-heavy N] [--limit M] \
                 [--only ID] | train <features.jsonl> <model.json> <report.json> [date] | hash \
                 <files>"
            );
            Ok(())
        }
    }
}
