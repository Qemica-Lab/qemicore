//! Named embedded scalar ECP jobs; no all-electron fallback or accuracy claim.
mod config;
pub(crate) mod correlation;
pub(crate) mod exports;
pub(crate) mod frequencies;
pub(crate) mod general;
pub(crate) mod ks;
pub(crate) mod multireference;
pub(crate) mod numerical;
pub(crate) mod optimization;
pub(crate) mod polarizability;
pub(crate) mod properties;
pub(crate) mod resource;
mod solve;
pub(crate) use config::canonical;

use crate::execute::Exports;
use qemicore_basis::ecp_library::{self, PairedBasis};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    hash::content_hash,
    schema::{
        ecp::EcpPlan,
        job::JobSpec,
        plan::{BasisNeed, CostEstimate, MemoryNeed, PlanDocument},
        result::{CalcResult, PlanInfo, Status},
        version::PLAN_SCHEMA,
    },
};
use qemicore_ints::relativistic::semilocal::{Site, analytic::extended};
use qemicore_mol::io;
use std::time::Instant;

pub(crate) const METHODS: [&str; 5] = ["ECP-RHF", "ECP-UHF", "ECP-ROHF", "ECP-RKS", "ECP-UKS"];
pub(crate) const ENGINE: &str = "native-md/paired-ecp-hf";
const CONVENTION: &str = "native-paired-hf/1";
pub(crate) const WARNING: &str = "ECP_ACCURACY_UNCALIBRATED";
pub(crate) const OMISSION: &str = "Paired ECP-HF: basis, correlation, ECP transferability, spin-orbit, SCF root/stability and total physical errors are not calibrated. Radial comparisons and stationarity residuals are numerical diagnostics, not certified energy or force error bounds.";
const ENVELOPE: extended::Envelope = extended::Envelope {
    exponent_ratio: 65536,
    scaled_displacement: 256,
};
// Bounded typed cache decode/encode, cached report and exact-field materialization.
pub(crate) const CACHE_BYTES: u64 = 64 << 20;
pub(crate) const OUTPUT_BYTES: u64 = 8 << 20;
pub(crate) const CACHE_PAYLOAD: u64 = 1 << 20;

pub(crate) fn engine(spec: &JobSpec) -> &'static str {
    if general::route(spec) {
        general::engine(spec)
    } else if correlation::requested(spec) {
        correlation::PAIRED_ENGINE
    } else if multireference::requested(spec) {
        multireference::PAIRED_ENGINE
    } else if ks::requested(spec) {
        "native-md/paired-ecp-ks"
    } else {
        ENGINE
    }
}

pub(crate) fn output_bytes(spec: &JobSpec) -> Result<u64> {
    Ok(OUTPUT_BYTES + optimization::bytes(spec)? + allocation_output_bytes(spec)?)
}
fn allocation_output_bytes(spec: &JobSpec) -> Result<u64> {
    resource::allocation_payload(spec)?
        .checked_mul(8)
        .ok_or_else(|| invalid("resource", "allocation output workspace overflow"))
}
pub(crate) fn cache_payload(spec: &JobSpec) -> Result<u64> {
    let base: u64 = if spec.task.prop.eq_ignore_ascii_case("optimize")
        || frequencies::requested(spec)
        || resource::requested(spec)
    {
        4 << 20
    } else {
        CACHE_PAYLOAD
    };
    (base + optimization::verification_payload(spec))
        .checked_add(resource::allocation_payload(spec)?)
        .ok_or_else(|| invalid("resource", "allocation cache payload overflow"))
}

pub(crate) fn cache_bytes(spec: &JobSpec) -> Result<u64> {
    // Preserve the existing 64x bounded-input decode/encode allowance.
    cache_payload(spec)?
        .checked_mul(CACHE_BYTES / CACHE_PAYLOAD)
        .ok_or_else(|| invalid("resource", "allocation cache workspace overflow"))
}

/// Whether a job takes an ECP route: an ECP-HF/KS method, a correlated
/// method ([`correlation::METHODS`]), a multireference one
/// ([`multireference::METHODS`]), or a correlated name on an ECP basis the
/// routes refuse by name.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    METHODS
        .iter()
        .any(|m| spec.method.method.eq_ignore_ascii_case(m))
        || correlation::requested(spec)
        || multireference::requested(spec)
        || correlation::refused(spec)
}

/// The plan's correlation block of a correlated or multireference job on
/// either family; `None` for an HF/KS job.
fn correlation_plan(
    spec: &JobSpec,
    pair: &PairedBasis,
) -> Result<Option<qemicore_common::schema::ecp::EcpCorrelationPlan>> {
    Ok(match correlation::plan(spec, pair)? {
        Some(block) => Some(block),
        None => multireference::plan(spec, pair)?,
    })
}

/// The correlated stage's allowance beyond the reference, either family.
fn correlation_bytes(ctx: &Ctx, spec: &JobSpec, pair: &PairedBasis) -> Result<u64> {
    Ok(correlation::workspace_bytes(ctx, spec, pair)?
        + multireference::workspace_bytes(ctx, spec, pair)?)
}

struct Input {
    pair: PairedBasis,
    identity: EcpPlan,
    work: extended::WorkPlan,
    // Requested cube/Molden files: admitted here, before any integral, and
    // holding the rendered text until the job hands it over.
    exports: exports::Plan,
    _storage: Ctx,
}

fn sites(pair: &PairedBasis) -> Vec<Site<'_>> {
    pair.potentials()
        .iter()
        .enumerate()
        .map(|(atom, potential)| Site { atom, potential })
        .collect()
}

fn load(ctx: &Ctx, spec: &JobSpec) -> Result<Input> {
    ctx.check_cancelled()?;
    let storage = ctx.reserve_memory(OUTPUT_BYTES)?;
    let mol = {
        let _parser = ctx.reserve_memory(32 << 20)?;
        let format = match spec.mol.format.as_deref() {
            Some(f) => io::Format::from_name(f)?,
            None => io::Format::classify(&spec.mol.geom)?,
        };
        io::parse(&spec.mol.geom, format, spec.mol.charge, spec.mol.mult)?
    };
    if mol.len() > 4 {
        return Err(invalid(
            "mol",
            "paired ECP jobs require at most four atoms (32 native AOs)",
        ));
    }
    let pair = ecp_library::build(ctx, &spec.method.basis, &mol)?;
    if ks::requested(spec) {
        ks::validate_elements(spec, &mol)?;
    }
    if matches!(spec.method.method.as_str(), "ECP-RHF" | "ECP-RKS")
        && !pair.occupation().is_closed_shell()
    {
        return Err(invalid(
            "mol.mult",
            "restricted ECP jobs require closed-shell valence occupation",
        ));
    }
    if matches!(spec.task.prop.as_str(), "gradient" | "optimize") {
        qemicore_ints::autodiff::validate(pair.molecule(), pair.basis())?;
    }
    let work = extended::work_plan(
        ctx,
        pair.molecule(),
        pair.basis(),
        &sites(&pair),
        ENVELOPE,
        qemicore_ints::relativistic::semilocal::analytic::DirectionalSettings::default(),
    )?;
    let basis_hash = basis_hash(pair.basis(), pair.molecule())?;
    let identity = EcpPlan {
        resource: resource::plan(ctx, spec, &pair)?,
        frequencies: frequencies::plan(ctx, spec, &pair)?,
        ks: ks::plan(ctx, spec, &pair)?,
        correlation: correlation_plan(spec, &pair)?,
        identity: config::identity(pair.entry(), spec).into(),
        basis_hash,
        physical_electrons: mol.n_electrons()?,
        removed_core_electrons: pair.removed_core_electrons(),
        alpha_electrons: pair.occupation().alpha,
        beta_electrons: pair.occupation().beta,
        effective_charges: pair
            .potentials()
            .iter()
            .map(|p| p.local().effective_charge())
            .collect(),
        exponent_ratio: ENVELOPE.exponent_ratio,
        scaled_displacement: ENVELOPE.scaled_displacement,
        radial_tolerance: qemicore_ints::relativistic::semilocal::analytic::Settings::default()
            .tolerance,
        derivative_tolerance:
            qemicore_ints::relativistic::semilocal::analytic::DirectionalSettings::default()
                .derivative_tolerance,
        radial_rounds: qemicore_ints::relativistic::semilocal::analytic::Settings::default()
            .max_rounds,
        data_license: pair.entry().license.into(),
        citations: pair.entry().citations.iter().map(|s| (*s).into()).collect(),
    };
    let exports = exports::plan(ctx, spec, &pair)?;
    ctx.check_cancelled()?;
    Ok(Input {
        pair,
        identity,
        work,
        exports,
        _storage: storage,
    })
}

fn basis_hash(basis: &qemicore_basis::BasisSet, mol: &qemicore_mol::Molecule) -> Result<String> {
    let shells: Vec<_> = basis
        .shells
        .iter()
        .map(|s| {
            (
                s.atom,
                [
                    mol.atoms[s.atom].position.x,
                    mol.atoms[s.atom].position.y,
                    mol.atoms[s.atom].position.z,
                ],
                s.l,
                s.pure,
                &s.exponents,
                &s.coefficients,
            )
        })
        .collect();
    Ok(content_hash(&shells, "ecp-paired-basis/1")?.to_string())
}

fn required(ctx: &Ctx, input: &Input, spec: &JobSpec) -> Result<u64> {
    // At <=32 AOs: 16 MiB solver scratch, 8 MiB spin reference, 8 MiB gradient
    // reports, <=8 MiB dense ERIs and remaining driver/result/pair/parser peaks
    // fit this conservative 64 MiB class in addition to integral peaks.
    let native = (64 << 20)
        + if let Some(f) = &input.identity.frequencies {
            f.native_required_bytes
        } else if ks::requested(spec) {
            ks::memory_bytes(ctx, spec, &input.pair)?
        } else if numerical::requested(spec) {
            // A numerical correlated derivative runs energies only.
            input.work.value_bytes + correlation_bytes(ctx, spec, &input.pair)?
        } else if matches!(spec.task.prop.as_str(), "gradient" | "optimize") {
            input.work.directional_bytes
        } else {
            input.work.value_bytes + correlation_bytes(ctx, spec, &input.pair)?
        };
    Ok(native.max(
        cache_bytes(spec)?
            + OUTPUT_BYTES
            + allocation_output_bytes(spec)?
            + crate::store::audit::REPLAY_WORKSPACE_BYTES,
    ) + properties::workspace_bytes(ctx, spec, &input.pair)?
        + input.exports.bytes
        // The opt-in stability analysis reserves the solver class again after
        // the SCF released it; priced on top, conservatively and explicitly.
        + if config::stability(spec).is_some() {
            qemicore_scf::model::extended::stability::WORKSPACE_BYTES
        } else {
            0
        }
        + input
            .identity
            .resource
            .as_ref()
            .map_or(0, |r| r.workspace_bytes))
}

fn info(spec: &JobSpec) -> PlanInfo {
    let mut info = reference_info(spec);
    if exports::requested(spec) {
        info.rationale.push_str(exports::RATIONALE);
    }
    if config::stability(spec).is_some() {
        info.rationale.push_str(crate::x2c::stability::RATIONALE);
    }
    if polarizability::requested(spec) {
        info.rationale.push_str(polarizability::RATIONALE);
    }
    if frequencies::requested(spec) && general::route(spec) {
        info.rationale.push_str(frequencies::differenced::RATIONALE);
    }
    if numerical::requested(spec) {
        info.rationale.push_str(numerical::RATIONALE);
    }
    if frequencies::requested(spec) && frequencies::thermo::requested(spec) {
        info.rationale.push_str(frequencies::thermo::RATIONALE);
    }
    if optimization::verification_requested(spec) {
        info.rationale.push_str(if general::route(spec) {
            optimization::GENERAL_VERIFICATION_RATIONALE
        } else {
            optimization::VERIFICATION_RATIONALE
        });
    }
    info
}

fn reference_info(spec: &JobSpec) -> PlanInfo {
    if general::route(spec) {
        return PlanInfo {
            level: format!("{}/{}", spec.method.method, spec.method.basis),
            rationale: general::rationale(spec).into(),
            contract: None,
        };
    }
    if ks::requested(spec) {
        return ks::info(spec);
    }
    if correlation::requested(spec) || multireference::requested(spec) {
        return PlanInfo {
            level: format!("{}/{}", spec.method.method, spec.method.basis),
            rationale: if correlation::requested(spec) {
                correlation::PAIRED_RATIONALE
            } else {
                multireference::PAIRED_RATIONALE
            }
            .into(),
            contract: None,
        };
    }
    PlanInfo {
        level: format!("{}/{}", spec.method.method, spec.method.basis),
        rationale: if spec.method.basis == "LANL2DZ" {
            "Pinned embedded scalar LANL2DZ Na/Cl/Fe pair; physical nuclei, explicit valence occupations and effective-ion repulsion; native analytic-angular radial refinement and dense HF; no physical accuracy or stability certificate".into()
        } else {
            "Pinned LANL2DZ Na/Cl/Fe ECP plus all-electron 6-31G H/He; physical nuclei, explicit core removal and effective-ion repulsion; native analytic-angular radial refinement and dense HF; no physical accuracy or stability certificate".into()
        },
        contract: None,
    }
}

pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    let spec = canonical(spec)?;
    if general::route(&spec) {
        return general_plan(ctx, spec);
    }
    let input = load(ctx, &spec)?;
    let bytes = required(ctx, &input, &spec)?
        + optimization::bytes(&spec)?
        + optimization::verification_bytes(ctx, &spec, &input.pair)?;
    let n = input.work.functions;
    Ok(PlanDocument {
        ecp: Some(input.identity), x2c: None, schema: PLAN_SCHEMA.into(), run_id: spec.content_hash()?.short(),
        formula: input.pair.molecule().formula(), plan: info(&spec),
        basis: BasisNeed { name: spec.method.basis.clone(), functions: n, auxiliary_functions: None },
        memory: MemoryNeed { fock: "dense".into(), dense_bytes: 8*(n as u64).pow(4), fitted_bytes: None,
            required_bytes: bytes, ceiling_bytes: ctx.memory().limit(), fits: bytes <= ctx.memory().limit(), dense_fits: bytes <= ctx.memory().limit() },
        cost: CostEstimate::NotYet {not_yet: "No calibrated paired ECP timing model. Conservative memory includes native work and full cache replay; planning does not establish SCF/radial convergence, overlap rank, stability or physical accuracy.".into()},
        calibration: Vec::new(), spec,
    })
}

fn general_plan(ctx: &Ctx, spec: JobSpec) -> Result<PlanDocument> {
    let (pair, identity) = general::load(ctx, &spec)?;
    // As the paired route prices them: the requested moment or response, the
    // admitted files and the opt-in analysis, each on top of the reference.
    let files = exports::plan(ctx, &spec, &pair)?;
    let bytes = general::required(ctx, &spec, &pair)?
        + properties::workspace_bytes(ctx, &spec, &pair)?
        + files.bytes
        + if config::stability(&spec).is_some() {
            qemicore_scf::model::extended::stability::WORKSPACE_BYTES
        } else {
            0
        }
        + optimization::general_bytes(&spec, pair.molecule().len())?
        // The Hessian, modes and dipoles on top of one gradient job at a time.
        + identity
            .frequencies
            .as_ref()
            .map_or(0, |f| f.native_required_bytes)
        + optimization::verification_bytes(ctx, &spec, &pair)?;
    let n = pair.basis().n_functions();
    Ok(PlanDocument {
        ecp: Some(identity), x2c: None, schema: PLAN_SCHEMA.into(), run_id: spec.content_hash()?.short(),
        formula: pair.molecule().formula(), plan: info(&spec),
        basis: BasisNeed { name: spec.method.basis.clone(), functions: n, auxiliary_functions: None },
        memory: MemoryNeed { fock: "dense".into(), dense_bytes: 8*(n as u64).pow(4), fitted_bytes: None,
            required_bytes: bytes, ceiling_bytes: ctx.memory().limit(), fits: bytes <= ctx.memory().limit(), dense_fits: bytes <= ctx.memory().limit() },
        cost: CostEstimate::NotYet {not_yet: "No calibrated def2 ECP timing model. Conservative memory includes native work, dense ERIs and full cache replay; planning does not establish SCF/radial convergence, overlap rank, stability or physical accuracy.".into()},
        calibration: Vec::new(), spec,
    })
}

pub(crate) fn execute(ctx: &Ctx, spec: &JobSpec) -> Result<CalcResult> {
    with_result(ctx, spec, |_, _, result| Ok(result))
}

/// The same run with the cube and Molden files it asked for, which travel
/// beside the result and are empty for a job that asked for none or failed.
pub(crate) fn execute_with_exports(ctx: &Ctx, spec: &JobSpec) -> Result<(CalcResult, Exports)> {
    let mut files = Exports::default();
    let result = run(ctx, spec, &mut files, |_, _, result| Ok(result))?;
    Ok((result, files))
}

// Keep the complete caller-funded execution envelope alive through cache replay.
pub(crate) fn with_result(
    ctx: &Ctx,
    spec: &JobSpec,
    consume: impl FnOnce(&Ctx, &JobSpec, CalcResult) -> Result<CalcResult>,
) -> Result<CalcResult> {
    let mut files = Exports::default();
    if exports::requested(spec) {
        // A job that writes files is neither looked up nor recorded, as for an
        // ordinary job: the store holds documents, and a later hit would
        // return the numbers with none of the files that were asked for. The
        // consumer is the cache, so it is not run; this caller takes no files.
        return run(ctx, spec, &mut files, |_, _, result| Ok(result));
    }
    run(ctx, spec, &mut files, consume)
}

fn run(
    ctx: &Ctx,
    spec: &JobSpec,
    files: &mut Exports,
    consume: impl FnOnce(&Ctx, &JobSpec, CalcResult) -> Result<CalcResult>,
) -> Result<CalcResult> {
    let canonical = canonical(spec)?;
    let started = Instant::now();
    let mut result = CalcResult::failed(
        crate::run_info(ctx, &canonical.content_hash()?.short(), 0.),
        String::new(),
        invalid("execution", "paired ECP calculation not completed"),
    );
    result.run.engine = engine(&canonical).into();
    result.run.intent.clone_from(&spec.task.intent);
    result.run.experiment.clone_from(&spec.task.experiment);
    result.plan = info(&canonical);
    let computation = (|| -> Result<(Ctx, Exports)> {
        let plan = plan(ctx, &canonical)?;
        result.formula.clone_from(&plan.formula);
        let stage = ctx.reserve_memory(plan.memory.required_bytes)?;
        let rendered = if general::route(&canonical) {
            general::run(&stage, &canonical, &mut result)?
        } else {
            let mut input = load(&stage, &canonical)?;
            if canonical.task.prop == "optimize" && !numerical::requested(&canonical) {
                optimization::run(&stage, &canonical, &input, &mut result)?;
            } else {
                solve::run(&stage, &canonical, &input, &mut result)?;
            }
            input.exports.take(exports::LOCATION)?
        };
        stage.check_cancelled()?;
        result.status = if result.opt.as_ref().is_some_and(|o| !o.converged) {
            Status::Fail
        } else {
            Status::Warn
        };
        if result.status != Status::Fail {
            result.error = None;
        }
        result.diag.converged = true;
        Ok((stage, rendered))
    })();
    result.run.wall_seconds = started.elapsed().as_secs_f64();
    match computation {
        // No file leaves a failed job: a partial set is not a smaller answer.
        Ok(_) if result.status == Status::Fail => Ok(result),
        Ok((stage, rendered)) => {
            *files = rendered;
            consume(&stage, &canonical, result)
        }
        Err(error) => {
            result.status = Status::Fail;
            result.error = Some(error);
            result.diag.converged = false;
            Ok(result)
        }
    }
}

fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("ecp.{field}"),
        message: message.into(),
    }
}
