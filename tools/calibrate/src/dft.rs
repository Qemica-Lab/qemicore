//! Native DFT reaction calibration with complete, build-keyed measurement records.
//! Fits are empirical benchmark bands, not predictive-coverage certificates.
use std::{collections::BTreeMap, path::Path, time::Instant};

use qemicore_common::{QError, Result, ctx::Ctx, hash::content_hash, schema::job::JobSpec};
use qemicore_uq::{Calibration, ErrorModel};
use serde::{Deserialize, Serialize};

mod cache;
#[cfg(test)]
mod tests;

pub(super) const FUNCTIONALS: [&str; 5] = ["SVWN", "PBE", "BLYP", "PBE0", "B3LYP"];
pub(super) const BASIS: &str = "6-31G*";
const REFERENCE: &str = "MP2/cc-pV[DT]Z";
const OUTPUT: &str = "data/benchmarks/dft-ladder-reactions.json";
const MEASUREMENT_SCHEMA: &str = "dft-ladder-measurements/1";
const MEMORY_LIMIT: u64 = 4 << 30;
const RECORD_BYTES: u64 = 512 << 20;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Measurement {
    species: String,
    level: String,
    spec: JobSpec,
    request_hash: String,
    total: f64,
    scf: f64,
    correlation: Option<f64>,
    iterations: u32,
    residual: f64,
    xc_electrons: Option<f64>,
    seconds: f64,
}

/// One self-contained artifact: the normal calibration surface plus the exact
/// jobs and observations from which every residual can be independently rebuilt.
#[derive(Debug, Serialize, Deserialize)]
struct Artifact {
    #[serde(flatten)]
    calibration: Calibration,
    measurement_schema: String,
    executable_hash: String,
    measurement_hash: String,
    costs: BTreeMap<String, CostFit>,
    measurements: BTreeMap<String, Measurement>,
}

#[derive(Debug, Serialize, Deserialize)]
struct CostFit {
    seconds_per_atom_n2: f64,
    scf_seconds_per_n4: f64,
    sample_count: usize,
    median_ratio: f64,
    minimum_ratio: f64,
    maximum_ratio: f64,
}

fn cost_fit(
    ctx: &Ctx,
    measurements: &BTreeMap<String, Measurement>,
    functional: &str,
) -> Result<CostFit> {
    let mut ratios = Vec::new();
    for species in super::SPECIES {
        ctx.check_cancelled()?;
        let record = &measurements[&key(species.name, &level(Some(functional)))];
        let mol =
            qemicore_mol::io::parse(&record.spec.mol.geom, qemicore_mol::io::Format::Xyz, 0, 1)?;
        let n = u32::try_from(qemicore_basis::BasisSet::build(BASIS, &mol)?.n_functions())
            .map_err(|_| invalid("basis count exceeds timing model domain"))?;
        let scf = qemicore_workflow::contract::SECONDS_PER_N4_DENSE * f64::from(n).powi(4);
        let atoms = u32::try_from(mol.atoms.len())
            .map_err(|_| invalid("atom count exceeds timing model domain"))?;
        let ratio = (record.seconds - scf).max(0.0) / (f64::from(atoms) * f64::from(n).powi(2));
        if !ratio.is_finite() || ratio <= 0.0 {
            return Err(invalid("nonpositive or nonfinite measured timing"));
        }
        ratios.push(ratio);
    }
    ratios.sort_by(f64::total_cmp);
    let n = ratios.len();
    let median = if n % 2 == 0 {
        (ratios[n / 2 - 1] + ratios[n / 2]) * 0.5
    } else {
        ratios[n / 2]
    };
    Ok(CostFit {
        // Observed upper envelope, not a bound on future runtimes. Retain
        // the spread so the conservatism is visible rather than hidden.
        seconds_per_atom_n2: ratios[n - 1],
        scf_seconds_per_n4: qemicore_workflow::contract::SECONDS_PER_N4_DENSE,
        sample_count: n,
        median_ratio: median,
        minimum_ratio: ratios[0],
        maximum_ratio: ratios[n - 1],
    })
}

fn request(species: &super::Species, functional: Option<&str>) -> Result<JobSpec> {
    let mut spec = JobSpec::from_json(
        &serde_json::json!({
            "mol": {"geom": super::xyz_block(species)},
            "method": {
                "method": if functional.is_some() { "RHF" } else { "MP2" },
                "basis": if functional.is_some() { BASIS } else { "cc-pV[DT]Z" },
                "functional": functional.unwrap_or("")
            }
        })
        .to_string(),
    )?;
    // These are the same compiled defaults used by an ordinary pinned job.
    spec = qemicore_workflow::settings::canonical_spec(&spec)?;
    Ok(spec)
}

fn level(functional: Option<&str>) -> String {
    functional.map_or_else(|| REFERENCE.into(), |f| Calibration::key(f, BASIS))
}

fn key(species: &str, level: &str) -> String {
    format!("{level}::{species}")
}

fn invalid(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "dft_calibration".into(),
        message: message.into(),
    }
}

fn validate(
    measurement: &Measurement,
    species: &super::Species,
    functional: Option<&str>,
) -> Result<()> {
    let expected = request(species, functional)?.content_hash()?.to_string();
    if measurement.species != species.name
        || measurement.level != level(functional)
        || measurement.request_hash != expected
        || measurement.spec.content_hash()?.to_string() != expected
        || !measurement.total.is_finite()
        || !measurement.scf.is_finite()
        || measurement.correlation.is_some_and(|x| !x.is_finite())
        || measurement.correlation.is_some() != functional.is_none()
        || measurement.iterations == 0
        || !measurement.residual.is_finite()
        || measurement.residual < 0.0
        || !measurement.seconds.is_finite()
        || measurement.seconds < 0.0
        || measurement.xc_electrons.is_some_and(|x| !x.is_finite())
        || measurement.xc_electrons.is_some() != functional.is_some()
    {
        return Err(invalid(format!(
            "invalid or stale measurement {}",
            key(species.name, &level(functional))
        )));
    }
    Ok(())
}

fn measure(ctx: &Ctx, species: &super::Species, functional: Option<&str>) -> Result<Measurement> {
    let spec = request(species, functional)?;
    let result = qemicore_workflow::execute(ctx, &spec)?;
    if let Some(error) = result.error {
        return Err(error);
    }
    if !result.diag.converged {
        return Err(invalid(format!(
            "{} did not converge; no sample admitted",
            species.name
        )));
    }
    let measurement = Measurement {
        species: species.name.into(),
        level: level(functional),
        request_hash: spec.content_hash()?.to_string(),
        spec,
        total: result.energy.total,
        scf: result.energy.scf,
        correlation: result.energy.correlation,
        iterations: result.diag.iterations,
        residual: result.diag.residual,
        xc_electrons: result.diag.xc_electrons,
        seconds: result.run.wall_seconds,
    };
    validate(&measurement, species, functional)?;
    Ok(measurement)
}

/// Validate every job before running any, then resume native measurements.
/// A smoke limit never fits or overwrites a calibration, even if a cache is full.
pub(super) fn run(root: &Path, coverage: f64, dry_run: bool, limit: Option<usize>) -> Result<()> {
    let ctx = Ctx::new().with_memory_limit(MEMORY_LIMIT);
    // Covers bounded JSON decoding, retained records, validation hashes and
    // atomic-output serialization concurrently; numerical jobs use the rest.
    let _records = qemicore_tensor::workspace::Reservation::new(&ctx, RECORD_BYTES)?;
    super::check_reactions_balance()?;
    qemicore_uq::interval(&vec![0.0; super::REACTIONS.len()], coverage)?;
    let levels: Vec<_> = std::iter::once(None)
        .chain(FUNCTIONALS.iter().map(|f| Some(*f)))
        .collect();
    for functional in &levels {
        for species in super::SPECIES {
            ctx.check_cancelled()?;
            let plan = qemicore_workflow::plan(
                &request(species, *functional)?,
                MEMORY_LIMIT - RECORD_BYTES,
            )?;
            if !plan.memory.fits {
                return Err(invalid(format!(
                    "{} on {} exceeds calibration memory",
                    level(*functional),
                    species.name
                )));
            }
        }
    }
    eprintln!(
        "calibrate: native DFT preflight passed, {} species, {} reactions, {} levels",
        super::SPECIES.len(),
        super::REACTIONS.len(),
        levels.len()
    );
    if dry_run {
        return Ok(());
    }
    let executable = cache::executable_hash(&ctx)?;
    let path = root
        .join("target/dft-ladder")
        .join(format!("{executable}.json"));
    let mut cache = cache::load(&path, &executable)?;
    let started = Instant::now();
    for functional in levels {
        for species in super::SPECIES.iter().take(limit.unwrap_or(usize::MAX)) {
            ctx.check_cancelled()?;
            let key = key(species.name, &level(functional));
            if let Some(record) = cache.measurements.get(&key) {
                validate(record, species, functional)?;
                eprintln!("calibrate: resumed {key}");
                continue;
            }
            let record = measure(&ctx, species, functional)?;
            eprintln!(
                "calibrate: {key} {:.12} Ha ({:.1}s job, {:.0}s elapsed)",
                record.total,
                record.seconds,
                started.elapsed().as_secs_f64()
            );
            cache.measurements.insert(key, record);
            cache::save(&path, &mut cache)?;
        }
    }
    if limit.is_some() {
        eprintln!("calibrate: DFT smoke run complete; no calibration fitted or written");
        return Ok(());
    }
    let artifact = fit(&ctx, &cache.measurements, &executable, coverage)?;
    cache::write(&root.join(OUTPUT), &artifact)?;
    eprintln!("calibrate: wrote {OUTPUT}, five complete empirical DFT models");
    Ok(())
}

fn fit(
    ctx: &Ctx,
    measurements: &BTreeMap<String, Measurement>,
    executable: &str,
    coverage: f64,
) -> Result<Artifact> {
    let mut scientific = BTreeMap::new();
    for functional in std::iter::once(None).chain(FUNCTIONALS.iter().map(|f| Some(*f))) {
        for species in super::SPECIES {
            ctx.check_cancelled()?;
            let key = key(species.name, &level(functional));
            let record = measurements
                .get(&key)
                .ok_or_else(|| invalid(format!("missing measurement {key}; no fit written")))?;
            validate(record, species, functional)?;
            scientific.insert(
                key,
                (
                    &record.request_hash,
                    record.total,
                    record.scf,
                    record.correlation,
                ),
            );
        }
    }
    if scientific.len() != measurements.len() {
        return Err(invalid("unexpected measurements in calibration"));
    }
    let measurement_hash = content_hash(&scientific, MEASUREMENT_SCHEMA)?.to_string();
    let reaction_energy = |level: &str, reaction: &super::Reaction| -> f64 {
        reaction
            .terms
            .iter()
            .map(|(c, name)| f64::from(*c) * measurements[&key(name, level)].total)
            .sum()
    };
    let mut models = BTreeMap::new();
    for functional in FUNCTIONALS {
        ctx.check_cancelled()?;
        let level = level(Some(functional));
        let residuals = super::REACTIONS
            .iter()
            .map(|r| reaction_energy(&level, r) - reaction_energy(REFERENCE, r))
            .collect();
        let model = ErrorModel::fit(
            functional,
            BASIS,
            REFERENCE,
            "reaction energy",
            residuals,
            coverage,
        )?;
        eprintln!(
            "calibrate: {level} median {:+.4} kcal/mol, half-width {:.4}, {} samples",
            qemicore_common::units::Energy::hartree(model.median).as_kcal_per_mol(),
            model.half_width_kcal(),
            model.residuals.len()
        );
        models.insert(level, model);
    }
    let calibration = Calibration {
        schema: qemicore_uq::calibration::SCHEMA.into(),
        engine: env!("CARGO_PKG_VERSION").into(),
        reference: REFERENCE.into(),
        reference_note: format!(
            "Native closed-shell fixed-geometry reaction differences against actual {REFERENCE} jobs, not experiment. All five functionals at {BASIS} use recorded compiled-default grids and SCF settings. Geometry is shared, not claimed exact or geometry-error-free. Same-sample empirical median/score fits do not certify predictive coverage or new-system applicability. Complete scientific measurement identity {measurement_hash}; full job records are embedded in this artifact."
        ),
        reactions: super::REACTIONS.iter().map(|r| r.name.into()).collect(),
        models,
    };
    let costs = FUNCTIONALS
        .iter()
        .map(|f| Ok((Calibration::key(f, BASIS), cost_fit(ctx, measurements, f)?)))
        .collect::<Result<BTreeMap<_, _>>>()?;
    Ok(Artifact {
        calibration,
        measurement_schema: MEASUREMENT_SCHEMA.into(),
        executable_hash: executable.into(),
        measurement_hash,
        costs,
        measurements: measurements.clone(),
    })
}
