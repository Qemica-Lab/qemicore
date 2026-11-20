//! Public native full/selected X2C SF/DF jobs with admitted exact cache replay.
//!
//! Selected spaces are closed-shell restricted (every selector, with a
//! diagnostic) or an open-shell X2C-ROHF window (no diagnostic, named so).
//! A closed-shell enclosed selection also takes original-source SF/DF/THC
//! allocation and their joint decision, and any closed-shell restricted job
//! takes factory scenarios; an open-shell reference is refused for all of them.
mod active;
mod correction;
mod enclosed;
mod factories;
mod operator;
use super::{Input, invalid};
pub(crate) use active::{OPEN_RATIONALE, open as open_active};
pub(super) use operator::record;
use qemicore_common::{
    Result,
    ctx::Ctx,
    error::{Severity, Warning},
    hash::content_hash,
    schema::{
        job::{EncodingSpec, JobSpec},
        result::{CalcResult, Status},
        x2c::resource::{ResourcePlan, factor},
    },
};
use qemicore_resource::encoding::{self, PrecisionSettings};
use std::time::Instant;

pub(crate) const CONVENTION: &str = "native-sf-x2c-1e-full-space-resource/1";
pub(crate) const ENCLOSED_CONVENTION: &str = enclosed::CONVENTION;
pub(crate) const PAYLOAD_BYTES: u64 = 4 << 20;
/// Ceiling of the base report plus every declared history, witness and
/// scenario; the cache replay workspace is sized for it.
pub(crate) const ENVELOPE_BYTES: u64 = 64 << 20;
const OPEN_REFUSAL: &str = "X2C allocation, THC, joint-allocation and factory-scenario options require a closed-shell restricted X2C-RHF/RKS reference (mol.mult = 1); allocation, THC and joint options need its enclosed comparison, which no X2C-UHF/UKS frame or X2C-ROHF reference or window has, and factory scenarios are not yet integrated on those references";
pub(crate) const OMISSION: &str = "Full all-electron SF-X2C-1e interacting Hamiltonian: no basis, correlation, spin-orbit, two-electron picture-change, state-preparation or complete circuit/physical energy-error certificate; no precision-dominance claim. Integral transforms and residuals use ordinary f64, not outward-rounded enclosures. KS orbitals supply only a complete frame, not an XC quantum operator or the KS total energy. Nuclear pair energy excludes self energies. No frozen core or active-space projection.";

pub(crate) fn requested(spec: &JobSpec) -> bool {
    super::requested(spec) && spec.task.prop.eq_ignore_ascii_case("resource")
}

/// What an open-shell X2C-ROHF window is, and everything it refuses.
pub(crate) fn open_shell_capabilities() -> serde_json::Value {
    serde_json::json!({
        "methods": [crate::x2c::ROHF_METHOD],
        "selections": ["window"],
        "convention": active::OPEN_CONVENTION,
        "frame": "the reference's own shared spatial orbitals, unrotated, in the job's engine.rohf_convention (roothaan or davidson)",
        "partition": "class membership by occupation: every singly occupied orbital active, the highest doubly occupied columns active as pairs, the remaining doubly occupied columns folded, the lowest virtual columns active; inside the doubly occupied and virtual classes the column order is the effective-Fock eigenvalue order of engine.rohf_convention",
        "convention_dependence": "the ROHF energy does not depend on engine.rohf_convention, but the orbitals inside the doubly occupied and virtual classes do: the encoded matrix elements and lambda are those of the chosen convention, and a window that splits either class can also fold and keep different subspaces, with a different folded core energy and in-sector spectrum (it does unless the split falls where neither convention mixes orbitals, as between symmetry blocks); a window that takes each of those two classes whole or not at all keeps both, though not lambda; the convention is part of the job identity",
        "electrons": "mol.mult - 1 unpaired electrons plus whole pairs, at most 64; 2..=32 active orbitals",
        "sector": "active alpha/beta counts of the reference determinant; the encoded operator is spin-free and fixes neither the sector nor total spin",
        "diagnostic": null,
        "diagnostic_omission": qemicore_resource::budget::ACTIVE_SPACE_OPEN_SHELL,
        "diagnostic_omission_when_nothing_is_outside": qemicore_resource::budget::ACTIVE_SPACE_OPEN_SHELL_COMPLETE,
        "budget": "no active_space term; the omission is named once in every budget and never written as zero",
        "report": ["resource.active_space.spin_electrons", "resource.active_space.correlation_outside_omitted"],
        "refused": ["natural", "entropy", "avas", "diagnostic=mp2", "diagnostic=nevpt2", "diagnostic=enclosed",
            "construction=enclosed-hermitian", "unrestricted references", "closed-shell references through ROHF"],
        "open": ["a correlation diagnostic of any kind", "a convention-invariant choice of the paired and virtual window orbitals"],
        "uncertainty_omission": active::OPEN_MODEL})
}

/// What this route still refuses, as `capabilities` prints it.
pub(crate) const UNSUPPORTED: [&str; 9] = [
    "open-shell natural/entropy/AVAS selection and open-shell diagnostics",
    "allocation, THC, joint allocation and factory scenarios on an open-shell reference",
    "enclosed frames above eight orbitals or 4096 full determinants",
    "SF/DF/THC allocation, THC and joint allocation outside closed-shell enclosed construction",
    "fixed top-level uniform preparation",
    "a finite-angle DF row without a DF allocation",
    "logical counts",
    "routed or pipelined physical factory layouts",
    "accompanying properties",
];

/// What a closed-shell job takes beyond the two widths, and where each ends.
pub(crate) fn family_capabilities() -> serde_json::Value {
    serde_json::json!({
        "methods": [super::METHOD, super::RKS_METHOD],
        "requires": "closed-shell reference (mol.mult = 1); allocation, THC and joint options also need task.active_space.diagnostic = enclosed with construction = enclosed-hermitian",
        "open_shell": "refused by name for every option below: X2C-UHF/UKS frames and the X2C-ROHF reference or window",
        "factor_residual": {"result": "x2c.resource.active_factor_residual", "method": factor::METHOD,
            "scope": "outward actual active-tensor minus Hermitian-factor products, composed once with the AO-to-active comparison; the prior of every family and the factorization Bound of a job that asks for one; absent on every other job, which keeps its measured f64 residual"},
        "sf_operator": {"method": factor::SF_METHOD, "allocated_method": factor::SF_ALLOCATION_METHOD,
            "scope": "actual finite-table SF discrepancy against all original factors, on every job that asks for a family"},
        "sf_allocation": {"option": "task.encoding.sf_allocation", "convention": enclosed::allocation::CONVENTION,
            "history": "resource.encodings[].sf_enclosed_allocation",
            "scope": "complete prefix/coefficient and optional nested preparation family; downward QPE remainder, deterministic native cost minimum, explicit exhausted or unavailable outcomes; DF row unchanged"},
        "df_allocation": {"option": "task.encoding.df_allocation", "convention": enclosed::df_allocation::CONVENTION,
            "history": "resource.df_enclosed_allocation", "operator_method": factor::DF_METHOD,
            "requires": "explicit orbital accounting: task.encoding.df_rotation_precision = true or a rotation/preparation window; beside a window the flag is redundant and is dropped from the job identity",
            "scope": "complete threshold/coefficient/orbital and optional nested preparation family; the surviving row carries its own finite-table/integer-angle comparison; no fictitious row when no factor is retained"},
        "thc": {"option": "task.encoding.thc", "convention": enclosed::thc::CONVENTION,
            "row": "tensor-hypercontraction, a third resource.encodings row on a job that asks for it",
            "objectives": ["factors", "integrals"], "rank": "n <= rank <= n(n+1)/2, at most 36",
            "controls": ["task.encoding.thc_rotation_precision", "task.encoding.thc_preparation_bits"],
            "operator_method": factor::THC_METHOD,
            "scope": "native fit of all original active factors; coefficient-only point diagnostics, or explicit orbital accounting with one source-to-THC enclosure and optional flagged preparation",
            "allocation": {"option": "task.encoding.thc_allocation", "convention": enclosed::thc::ALLOCATION_CONVENTION,
                "method": factor::THC_ALLOCATION_METHOD, "history": "resource.encodings[].thc_allocation",
                "scope": "complete coefficient/orbital/preparation widths and optional independent-fit rank window"}},
        "joint_allocation": {"option": "task.encoding.joint_allocation", "convention": enclosed::JOINT_CONVENTION,
            "method": factor::JOINT_METHOD, "decision": "resource.joint_allocation",
            "requires": "bit-identical positive targets; explicit SF/DF preparation search windows",
            "scope": factor::JOINT_CONVENTION},
        "factory_scenarios": {
            "controls": ["task.encoding.parallel_factory", "task.encoding.factory_optimization", "task.encoding.heterogeneous_optimization"],
            "routes": "any closed-shell X2C-RHF/RKS resource job: full space, selected, nevpt2 or enclosed",
            "scope": "additional independent native expectation models over every final row; logical rows, winners, budgets and the serial factory report are unchanged; no routed/pipelined hardware or energy-accuracy certificate"},
        "ao_cholesky_source": false,
        "payload_envelope_bytes": ENVELOPE_BYTES,
        "payload_policy": "base report plus every declared history, witness and scenario, summed and refused above the envelope",
        "cache_policy": "full native recomputation and exact scientific comparison, including losing candidates",
        "physical_accuracy_certified": false, "external_runtime": false})
}

pub(super) fn validate(spec: &JobSpec) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    active::validate_controls(spec)?;
    if spec.task.charges.is_some()
        || spec.task.bader.is_some()
        || spec.task.bader_convergence.is_some()
    {
        return Err(invalid(
            "task",
            "X2C resource jobs do not combine population/property analysis",
        ));
    }
    let e = spec.task.encoding.clone().unwrap_or_default();
    crate::resource_counts::refuse(&e, "X2C")?;
    controls(spec)?;
    let precision = spec
        .task
        .precision
        .unwrap_or(crate::settings::DEFAULT_PRECISION);
    let threshold = spec.engine.cholesky_threshold.unwrap_or(1e-8);
    if !(1e-12..=1.).contains(&precision) || !(1e-12..=1e-2).contains(&threshold) {
        return Err(invalid(
            "resource",
            "precision requires [1e-12,1] Ha and Cholesky threshold [1e-12,1e-2]",
        ));
    }
    Ok(())
}

fn closed_restricted(spec: &JobSpec) -> bool {
    spec.mol.mult == 1
        && [super::METHOD, super::RKS_METHOD]
            .iter()
            .any(|m| spec.method.method.eq_ignore_ascii_case(m))
}

/// The canonical encoding controls, or the refusal of what this route does
/// not integrate. Two widths alone resolve to exactly the pair they always
/// did, so a job without a new option keeps its identity. `validate` has
/// refused logical counts by then; an explicit false is the omission.
fn controls(spec: &JobSpec) -> Result<EncodingSpec> {
    let mut e = spec.task.encoding.clone().unwrap_or_default();
    if e.uniform_preparation.is_some() {
        return Err(invalid(
            "task.encoding.uniform_preparation",
            "X2C resource rows take no fixed top-level flagged preparation; use the nested uniform_preparation window of task.encoding.sf_allocation or df_allocation",
        ));
    }
    // An explicit false is the omission spelled out, as on every other route.
    let families = e.sf_allocation.is_some()
        || e.df_allocation.is_some()
        || e.thc.is_some()
        || e.thc_allocation.is_some()
        || e.joint_allocation == Some(true)
        || e.df_rotation_precision == Some(true)
        || e.thc_rotation_precision == Some(true)
        || e.thc_preparation_bits.is_some();
    let scenarios = e.parallel_factory.is_some()
        || e.factory_optimization.is_some()
        || e.heterogeneous_optimization.is_some();
    if (families || scenarios) && !closed_restricted(spec) {
        return Err(invalid("task.encoding", OPEN_REFUSAL));
    }
    factories::canonical(&mut e)?;
    let sf_allocation = enclosed::allocation::canonical(spec, &e)?;
    let df_allocation = enclosed::df_allocation::canonical(spec, &e)?;
    let thc = enclosed::thc::canonical(spec, &e)?;
    let thc_allocation = enclosed::thc::canonical_allocation(spec, &e)?;
    let joint_allocation = crate::resource_joint::validate(&e)?.then_some(true);
    let b = bits(&e);
    b.validate()?;
    Ok(EncodingSpec {
        parallel_factory: e.parallel_factory,
        logical_counts: None,
        factory_optimization: e.factory_optimization,
        heterogeneous_optimization: e.heterogeneous_optimization,
        joint_allocation,
        coefficient_bits: Some(b.coefficient_bits),
        rotation_bits: Some(b.rotation_bits),
        // A rotation or preparation window is the orbital accounting itself:
        // beside one the flag changes nothing, so it is not a second identity.
        df_rotation_precision: (e.df_rotation_precision == Some(true)
            && !df_allocation
                .as_ref()
                .is_some_and(crate::resource_df_allocation::rotations_requested))
        .then_some(true),
        uniform_preparation: None,
        sf_allocation,
        df_allocation,
        thc,
        thc_allocation,
        thc_rotation_precision: (e.thc_rotation_precision == Some(true)
            || e.thc_preparation_bits.is_some()
            || thc_allocation.is_some())
        .then_some(true),
        thc_preparation_bits: e.thc_preparation_bits,
    })
}

fn bits(e: &EncodingSpec) -> PrecisionSettings {
    let defaults = PrecisionSettings::default();
    PrecisionSettings {
        coefficient_bits: e.coefficient_bits.unwrap_or(defaults.coefficient_bits),
        rotation_bits: e.rotation_bits.unwrap_or(defaults.rotation_bits),
    }
}

/// The base report plus every declared history, witness and scenario of the
/// job, summed: one envelope for the fresh document, the cache record and
/// its replay. Exactly the base for a job without a new option.
pub(crate) fn payload(spec: &JobSpec) -> Result<u64> {
    let parts = [
        PAYLOAD_BYTES,
        enclosed::allocation::cache_payload(spec)?,
        enclosed::df_allocation::cache_payload(spec)?,
        enclosed::thc::cache_payload(spec)?,
        factories::payload(spec)?,
        if crate::resource_joint::requested(spec) {
            4096
        } else {
            0
        },
    ];
    parts
        .iter()
        .try_fold(0_u64, |sum, bytes| sum.checked_add(*bytes))
        .filter(|sum| *sum <= ENVELOPE_BYTES)
        .ok_or_else(|| {
            invalid(
                "task.encoding",
                "summed X2C histories, witnesses and factory scenarios exceed the 64 MiB payload envelope; use smaller explicit windows",
            )
        })
}

pub(super) fn canonical(spec: &mut JobSpec) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    validate(spec)?;
    active::canonical(spec)?;
    spec.task.encoding = Some(controls(spec)?);
    spec.task.precision = Some(
        spec.task
            .precision
            .unwrap_or(crate::settings::DEFAULT_PRECISION),
    );
    spec.engine.cholesky_threshold = Some(spec.engine.cholesky_threshold.unwrap_or(1e-8));
    payload(spec)?;
    Ok(())
}

pub(super) fn plan(ctx: &Ctx, spec: &JobSpec, input: &Input<'_>) -> Result<Option<ResourcePlan>> {
    if !requested(spec) {
        return Ok(None);
    }
    let n = input.basis.n_functions();
    active::validate(input)?;
    if n < 2 {
        return Err(invalid(
            "resource",
            "SF/DF costs require at least two spatial orbitals",
        ));
    }
    let assembly =
        qemicore_corr::ao2mo::x2c::workspace_bytes(ctx, &input.mol, &input.basis, &input.nuclei)?;
    // Native source/output plus 64 n^4 doubles for transforms, original-minus-
    // encoded tensors, both factor layouts, DF rotations/eigensolver scratch.
    // Separately quote nested precision kernels and a 64 MiB report allowance.
    let precision = encoding::sf_precision::workspace_bytes(n, n * n)?
        .max(encoding::df_precision::workspace_bytes(n, n * n)?);
    // The enclosed frame limit is refused before any family is priced on it.
    let comparison = enclosed::workspace_bytes(ctx, input)?;
    // Zero unless a family, a joint decision or a factory scenario is asked.
    let families = enclosed::extension_bytes(spec, n)?
        .checked_add(factories::workspace(spec)?)
        .and_then(|b| {
            b.checked_add(if crate::resource_joint::requested(spec) {
                4096
            } else {
                0
            })
        })
        .ok_or_else(|| invalid("resource", "workspace overflow"))?;
    let workspace_bytes = assembly
        + correction::workspace_bytes(input)?
        + comparison
        + families
        + 512 * (n as u64).pow(4)
        + (64 << 20)
        + precision
        + if input.resource_active.is_some() {
            128 * (n as u64).pow(4) + (32 << 20)
        } else {
            0
        };
    let e = spec.task.encoding.as_ref().expect("canonical widths");
    let b = bits(e);
    Ok(Some(ResourcePlan {
        parallel_factory: e.parallel_factory,
        factory_optimization: e.factory_optimization,
        heterogeneous_optimization: e.heterogeneous_optimization,
        joint_allocation: e.joint_allocation,
        thc_allocation: e.thc_allocation,
        thc: e.thc,
        thc_rotation_precision: e.thc_rotation_precision,
        thc_preparation_bits: e.thc_preparation_bits,
        df_allocation: e.df_allocation.clone(),
        sf_allocation: e.sf_allocation,
        df_rotation_precision: e.df_rotation_precision,
        active_space: spec.task.active_space.clone(),
        convention: if active::open(spec) {
            active::OPEN_CONVENTION
        } else if input.resource_active.as_ref().is_some_and(|s| s.enclosed) {
            enclosed::convention(spec)
        } else if input.resource_active.as_ref().is_some_and(|s| s.correlated) {
            correction::CONVENTION
        } else if input.resource_active.is_some() {
            active::CONVENTION
        } else {
            CONVENTION
        }
        .into(),
        frame: if super::unrestricted(spec) {
            "complete alpha spatial frame for both spins"
        } else {
            "complete shared spatial frame for both spins"
        }
        .into(),
        precision: spec.task.precision.expect("canonical precision"),
        threshold: spec.engine.cholesky_threshold.expect("canonical threshold"),
        coefficient_bits: b.coefficient_bits,
        rotation_bits: b.rotation_bits,
        workspace_bytes,
    }))
}

pub(super) fn extra_bytes(spec: &JobSpec) -> u64 {
    if requested(spec) {
        // 8x fresh output, 64x bounded decoded cache, plus exact replay buffers.
        // Canonicalization has admitted the sum; the ceiling is the fallback.
        72 * payload(spec).unwrap_or(ENVELOPE_BYTES) + crate::store::audit::REPLAY_WORKSPACE_BYTES
    } else {
        0
    }
}

// The joint decision and the factory scenarios are taken over the finished
// logical rows, and both are part of the report the metadata binds.
fn finish(ctx: &Ctx, spec: &JobSpec, result: &mut CalcResult) -> Result<()> {
    if !crate::resource_joint::requested(spec) && !factories::requested(spec) {
        return Ok(());
    }
    crate::resource_joint::finish(ctx, spec, result)?;
    factories::finish(ctx, spec, result)?;
    let report = result
        .resource
        .as_ref()
        .ok_or_else(|| invalid("task.encoding", "missing finalized X2C workload"))?;
    let hash = content_hash(report, operator::REPORT_HASH)?.to_string();
    result
        .x2c
        .as_mut()
        .and_then(|x| x.resource.as_mut())
        .ok_or_else(|| invalid("task.encoding", "missing X2C resource binding"))?
        .report_hash = hash;
    ctx.check_cancelled()
}

pub(crate) fn with_result(
    ctx: &Ctx,
    spec: &JobSpec,
    consume: impl FnOnce(&Ctx, &JobSpec, CalcResult) -> Result<CalcResult>,
) -> Result<CalcResult> {
    let canonical = super::canonical(spec)?;
    let started = Instant::now();
    let mut failed = CalcResult::failed(
        crate::run_info(ctx, &canonical.content_hash()?.short(), 0.),
        String::new(),
        invalid("resource", "not completed"),
    );
    failed.run.engine = "native-md/x2c-1e".into();
    failed.run.intent.clone_from(&spec.task.intent);
    failed.run.experiment.clone_from(&spec.task.experiment);
    failed.plan = super::info(&canonical);
    let calculation = (|| -> Result<CalcResult> {
        ctx.check_cancelled()?;
        let planned = super::plan(ctx, &canonical)?;
        failed.formula.clone_from(&planned.formula);
        let work = ctx.reserve_memory(planned.memory.required_bytes)?;
        let _output = work.reserve_memory(8 * payload(&canonical)?)?;
        let mut result = failed.clone();
        {
            let mut input = super::load(&work, &canonical)?;
            input.identity.resource = planned.x2c.and_then(|x| x.resource);
            super::admit(&work, &input)?;
            if super::ks::requested(&canonical) {
                super::ks::solve(&work, &input, &canonical, &mut result)?;
            } else if super::restricted_open(&canonical) {
                super::solve_rohf(&work, &input, &mut result)?;
            } else if super::unrestricted(&canonical) {
                super::solve_uhf(&work, &input, &mut result)?;
            } else {
                super::solve_rhf(&work, &input, &mut result)?;
            }
        }
        finish(&work, &canonical, &mut result)?;
        for (code, omission) in [
            (super::WARNING, super::omission(&canonical)),
            (
                "X2C_RESOURCE_ACCURACY_UNVALIDATED",
                if active::open(&canonical) {
                    active::OPEN_MODEL
                } else if crate::resource_active_bound::requested(&canonical) {
                    enclosed::model(&canonical)
                } else if crate::resource_active_correction::requested(&canonical) {
                    correction::MODEL
                } else if canonical.task.active_space.is_some() {
                    active::MODEL
                } else {
                    OMISSION
                },
            ),
        ] {
            if code == super::WARNING && !result.unc.omitted.iter().any(|v| v == omission) {
                result.unc.omitted.push(omission.into());
            }
            result.warnings.push(Warning {
                code: code.into(),
                severity: Severity::Warning,
                stage: if code == super::WARNING {
                    "x2c"
                } else {
                    "x2c/resource"
                }
                .into(),
                message: omission.into(),
            });
        }
        result.diag.converged = true;
        result.status = Status::Warn;
        result.error = None;
        result.run.wall_seconds = started.elapsed().as_secs_f64();
        work.child("x2c/resource-publish")
            .progress(None, None, None);
        work.check_cancelled()?;
        consume(&work, &canonical, result)
    })();
    match calculation {
        Ok(result) => Ok(result),
        Err(error) => {
            failed.error = Some(error);
            failed.run.wall_seconds = started.elapsed().as_secs_f64();
            Ok(failed)
        }
    }
}
