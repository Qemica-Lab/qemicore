//! Native molecular measurements with predeclared held-out partitions.
//! Original orchestration of existing Apache-2.0 kernels, not a coverage proof.
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    hash::content_hash,
    schema::{job::JobSpec, result::Status},
};
use qemicore_mol::io::{self, Format};
use qemicore_uq::{
    Calibration, ErrorModel,
    calibration::split::{Artifact, MAX_JSON_BYTES, PLAN_SCHEMA, Plan},
    estimator::ResidualUnits,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

mod reference;
#[cfg(test)]
mod tests;

const SCHEMA: &str = "native-split-measurement-request/1";
const BUNDLE_SCHEMA: &str = "native-split-measurements/1";
const QUANTITY: &str = "same-basis total energy";
const REFERENCE: &str = "native full CI in the same basis and fixed N_alpha/N_beta sector";
// Includes canonical requests, result temporaries, measurement records and
// simultaneous artifact/JSON serialization. Returned text is caller-owned.
const RECORD_BYTES: u64 = 96 << 20;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: String,
    basis: String,
    methods: Vec<String>,
    observations: Vec<Observation>,
    plan: Plan,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    id: String,
    /// Plain or counted XYZ in Angstrom; no external geometry lookup.
    geom: String,
    charge: i32,
    mult: u32,
}

#[derive(Debug, Serialize)]
struct EnergyRecord {
    spec: JobSpec,
    run_id: String,
    numerical_convention: Option<String>,
    total: f64,
    residual: f64,
}

#[derive(Debug, Serialize)]
struct Measurement {
    id: String,
    reference: reference::Reference,
    energies: BTreeMap<String, EnergyRecord>,
}

#[derive(Serialize)]
struct Bundle<'a> {
    schema: &'static str,
    coverage_verified: bool,
    request: &'a Request,
    request_hash: String,
    measurements_hash: String,
    measurements: Vec<Measurement>,
    artifact: serde_json::Value,
}

pub(super) fn dispatch(args: &[String]) -> Result<()> {
    let [command, input, output] = args else {
        return Err(invalid(
            "usage: calibrate measure-split <request.json> <new-output.json>",
        ));
    };
    if command != "measure-split" {
        return Err(invalid("unknown measurement command"));
    }
    let ctx = Ctx::new().with_memory_limit(super::MEMORY_LIMIT);
    let _input = ctx.reserve_memory(MAX_JSON_BYTES as u64)?;
    let text = super::split::read(Path::new(input))?;
    let _parsed =
        ctx.reserve_memory((text.len() as u64 * 32 + (32 << 20)).next_multiple_of(1 << 20))?;
    let request: Request = serde_json::from_str(&text)
        .map_err(|e| invalid(&format!("invalid measurement request: {e}")))?;
    let result = measure(&ctx, &request)?;
    super::split::write_new(&ctx, output, &result)?;
    eprintln!("calibrate: native measured split bundle written; coverage_verified=false");
    Ok(())
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "calibrate.measure_split".into(),
        message: message.into(),
    }
}

/// Return the native job and its exact production-artifact method key.
fn job(request: &Request, observation: &Observation, method: &str) -> Result<(JobSpec, String)> {
    let upper = method.to_ascii_uppercase();
    let (reference, functional, key) = match upper.as_str() {
        "RHF" | "UHF" | "ROHF" => (upper.as_str(), "", upper.clone()),
        "RMP2" if observation.mult == 1 => ("MP2", "", upper.clone()),
        "UMP2" if observation.mult > 1 => ("MP2", "", upper.clone()),
        _ => {
            let (prefix, functional) = upper
                .split_once('-')
                .ok_or_else(|| invalid("unknown method or incompatible MP2 spin sector"))?;
            let reference = match prefix {
                "RKS" => "RHF",
                "UKS" => "UHF",
                _ => return Err(invalid("unknown reference prefix")),
            };
            // Match the existing native Functional::name(), not an alias or
            // a literature convention different from the implementation.
            let native = match functional {
                "SVWN" | "PW92" | "PBE" | "PBE0" => functional,
                "B3LYP" => "B3LYP-VWN5",
                "BLYP" => "CUSTOM", // fixed named Mixture; custom user XC is absent
                _ => return Err(invalid("unknown named native functional")),
            };
            (reference, functional, format!("{prefix}-{native}"))
        }
    };
    let spec: JobSpec = serde_json::from_value(serde_json::json!({
        "mol":{"geom":observation.geom,"format":"xyz","charge":observation.charge,"mult":observation.mult},
        "method":{"method":reference,"functional":functional,"basis":request.basis},
        "engine":{"fock":"dense","convergence":1e-10,"stability":{"mode":"off"}},
        "task":{"prop":"energy"}
    })).map_err(|e| invalid(&e.to_string()))?;
    Ok((qemicore_workflow::settings::canonical_spec(&spec)?, key))
}

fn source(
    request: &Request,
    basis: &str,
    values: &BTreeMap<String, Vec<f64>>,
    note: String,
) -> Result<Calibration> {
    let mut models = BTreeMap::new();
    for (method, residuals) in values {
        models.insert(
            Calibration::key(method, basis),
            ErrorModel::fit(
                method,
                basis,
                REFERENCE,
                QUANTITY,
                residuals.clone(),
                request.plan.coverage,
            )?,
        );
    }
    Ok(Calibration {
        schema: qemicore_uq::calibration::SCHEMA.into(),
        engine: env!("CARGO_PKG_VERSION").into(),
        reference: REFERENCE.into(),
        reference_note: note,
        reactions: request.observations.iter().map(|o| o.id.clone()).collect(),
        models,
    })
}

fn validate(ctx: &Ctx, request: &Request) -> Result<(String, BTreeMap<String, Vec<f64>>)> {
    ctx.check_cancelled()?;
    if request.schema != SCHEMA
        || request.plan.schema != PLAN_SCHEMA
        || request.plan.units != ResidualUnits::Hartree
        || request.observations.is_empty()
        || request.observations.len() > 256
        || request.methods.is_empty()
        || request.methods.len() > 16
        || request.methods.iter().any(|method| method.len() > 64)
        || request.basis.len() > 128
        || request.basis.contains('[')
    {
        return Err(invalid(
            "unsupported schema, units or measurement dimensions",
        ));
    }
    let mut ids = BTreeSet::new();
    let mut geometry_ids = BTreeSet::new();
    let mut resolved_basis = None;
    let mut values = BTreeMap::new();
    for observation in &request.observations {
        if observation.id.is_empty()
            || observation.id.len() > 256
            || observation.geom.len() > 16_384
            || !ids.insert(&observation.id)
        {
            return Err(invalid(
                "empty/duplicate observation identity or oversized geometry",
            ));
        }
        let mol = io::parse(
            &observation.geom,
            Format::Xyz,
            observation.charge,
            observation.mult,
        )?;
        if mol.len() > 32 {
            return Err(invalid("reference is limited to 32 atoms"));
        }
        let basis = BasisSet::build(&request.basis, &mol)?;
        reference::admit(ctx, &mol, &basis)?;
        if resolved_basis
            .as_ref()
            .is_some_and(|name| name != &basis.name)
        {
            return Err(invalid("inconsistent resolved basis"));
        }
        resolved_basis = Some(basis.name);
        let mut keys = BTreeSet::new();
        for method in &request.methods {
            let (spec, key) = job(request, observation, method)?;
            let plan = qemicore_workflow::plan_with_ctx(ctx, &spec)?;
            ctx.memory().check(plan.memory.required_bytes)?;
            if !keys.insert(key.clone()) {
                return Err(invalid("duplicate resolved method"));
            }
            values
                .entry(key)
                .or_insert_with(|| vec![0.0; request.observations.len()]);
        }
        // Detect exact canonical geometry/charge/spin reuse, including renamed
        // XYZ comments. Rotated/near duplicates still need honest group labels.
        if !geometry_ids.insert(mol.content_hash()?.to_string()) {
            return Err(invalid(
                "repeated canonical geometry under different observation identities",
            ));
        }
    }
    let basis = resolved_basis.expect("nonempty");
    // Zero residuals check only shape/partition/rank rules before any science;
    // they are never published or substituted for measured observations.
    let placeholder = source(request, &basis, &values, "preflight only".into())?;
    drop(Artifact::build(ctx, &placeholder, &request.plan)?);
    Ok((basis, values))
}

fn measure(ctx: &Ctx, request: &Request) -> Result<String> {
    ctx.check_cancelled()?;
    let _records = ctx.reserve_memory(RECORD_BYTES)?;
    let (basis, mut residuals) = validate(ctx, request)?;
    let request_hash = content_hash(request, SCHEMA)?.to_string();
    let mut measurements = Vec::new();
    for (index, observation) in request.observations.iter().enumerate() {
        ctx.check_cancelled()?;
        let stage = ctx.stage("calibration/measure");
        let result = measure_observation(stage.ctx(), request, observation);
        drop(stage);
        ctx.check_cancelled()?;
        let measurement = result?;
        for (key, energy) in &measurement.energies {
            residuals.get_mut(key).expect("preflight key")[index] = energy.residual;
        }
        measurements.push(measurement);
    }
    let measurements_hash = content_hash(&measurements, BUNDLE_SCHEMA)?.to_string();
    let calibration = source(
        request,
        &basis,
        &residuals,
        format!(
            "Request {request_hash}; measurements {measurements_hash}. Numerical full CI fixes N_alpha/N_beta, not total S squared. Finite-basis differences only; no chemical-class or predictive-coverage certificate. See the measurement bundle for every canonical job and reference diagnostic."
        ),
    )?;
    let artifact = Artifact::build(ctx, &calibration, &request.plan)?;
    let artifact =
        serde_json::from_str(&artifact.to_json()?).map_err(|e| invalid(&e.to_string()))?;
    let bundle = Bundle {
        schema: BUNDLE_SCHEMA,
        coverage_verified: false,
        request,
        request_hash,
        measurements_hash,
        measurements,
        artifact,
    };
    let text = serde_json::to_string_pretty(&bundle).map_err(|e| invalid(&e.to_string()))?;
    if text.len() > MAX_JSON_BYTES {
        return Err(invalid("measurement output exceeds 32 MiB"));
    }
    ctx.check_cancelled()?;
    Ok(text)
}

fn measure_observation(
    ctx: &Ctx,
    request: &Request,
    observation: &Observation,
) -> Result<Measurement> {
    let mol = io::parse(
        &observation.geom,
        Format::Xyz,
        observation.charge,
        observation.mult,
    )?;
    let basis = BasisSet::build(&request.basis, &mol)?;
    let reference = reference::run(ctx, &mol, &basis)?;
    let mut energies = BTreeMap::new();
    for method in &request.methods {
        ctx.check_cancelled()?;
        let (spec, key) = job(request, observation, method)?;
        let plan = qemicore_workflow::plan_with_ctx(ctx, &spec)?;
        ctx.memory().check(plan.memory.required_bytes)?;
        let result = qemicore_workflow::execute(ctx, &spec)?;
        if result.status != Status::Ok
            || !result.energy.total.is_finite()
            || result.run.id != plan.run_id
        {
            return Err(invalid(&format!(
                "failed measurement {}/{method}: {:?}",
                observation.id, result.error
            )));
        }
        let residual = result.energy.total - reference.total;
        if !residual.is_finite() {
            return Err(invalid("nonfinite energy residual"));
        }
        energies.insert(
            key,
            EnergyRecord {
                spec: plan.spec,
                run_id: result.run.id,
                numerical_convention: result.run.numerical_convention,
                total: result.energy.total,
                residual,
            },
        );
    }
    ctx.check_cancelled()?;
    Ok(Measurement {
        id: observation.id.clone(),
        reference,
        energies,
    })
}
