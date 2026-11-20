//! Cross-family decisions over complete existing native workflow searches.
//! No duplicate fitting and no copying full histories into a second result field.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        allocation::SfAllocationCounts as Counts,
        job::{EncodingSpec, JobSpec},
        joint_allocation::{Decision, FamilyDecision, Representation},
        result::{CalcResult, EncodingInfo, ResourceInfo},
    },
};

pub(crate) mod decision;
mod enclosed;
mod memory;
mod sources;
pub(crate) use memory::{
    cache_payload_bytes, cache_storage_bytes, workspace_bytes, workspace_spec,
};
pub(crate) use sources::Sources;

const METHOD: &str = "native-cross-representation-workflow/1";
pub(crate) const PAIRED_METHOD: &str = "native-paired-enclosed-cross-representation-workflow/1";
pub(crate) const PAIRED_CONVENTION: &str = "Complete preparation-aware paired SF/DF/THC histories share the actual bare AO-to-active plus active-tensor-minus-Hermitian-factor correction and a bit-identical positive target. No invented AO Cholesky source. Each family compares with all original active factors and counts its representation/preparation discrepancy once, with separate electronic valence-core/common effective-ion scalars and downward QPE remainder. Minimize Toffolis, logical qubits, steps, then SF/DF/THC order; retain native family ties and complete histories in their original fields. Failed families and unallocated references cannot win; no winner refit. Full native replay precedes cache comparison. Earlier AO generation, physical orthonormality, ECP transferability, basis/spin-orbit/physical accuracy, catalyst initialization, synthesis and QPE validity are not certified.";
const CONVENTION: &str = "Complete requested preparation-aware SF/DF/THC histories share a positive algorithmic target and actual source frame. Minimize total Toffolis, logical qubits, steps, then SF/DF/THC order; preserve each native family's tie rule. Histories remain in the SF row allocation, resource DF allocation and THC row allocation. Failed families and unallocated reference rows cannot win. Retained providers are never refitted; physical/source/active-space errors, synthesis/catalyst creation and roundoff enclosure are not certified. Cache reuse recomputes all native scientific results before exact comparison; no speedup is promised.";

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.encoding.joint_allocation".into(),
        message: message.into(),
    }
}

pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task
        .encoding
        .as_ref()
        .is_some_and(|e| e.joint_allocation == Some(true))
}

fn automatic_enclosed(spec: &JobSpec) -> bool {
    crate::resource_active_bound::requested(spec)
        && matches!(
            spec.engine.interaction,
            Some(qemicore_common::schema::interaction::InteractionSpec::Automatic { .. })
        )
}

pub(crate) fn validate(e: &EncodingSpec) -> Result<bool> {
    if e.joint_allocation != Some(true) {
        return Ok(false);
    }
    let targets = [
        e.sf_allocation.map(|s| s.algorithm_target_ha),
        e.df_allocation.as_ref().map(|s| s.algorithm_target_ha),
        e.thc_allocation.map(|s| s.algorithm_target_ha),
    ];
    let mut targets = targets.into_iter().flatten();
    let target = targets
        .next()
        .ok_or_else(|| invalid("enable at least one SF, DF or THC allocation family"))?
        .as_hartree();
    if !target.is_finite()
        || target <= 0.0
        || targets.any(|t| t.as_hartree().to_bits() != target.to_bits())
    {
        return Err(invalid(
            "enabled allocations must use bit-identical positive algorithm_target_ha values",
        ));
    }
    if e.sf_allocation
        .is_some_and(|s| s.uniform_preparation.is_none())
        || e.df_allocation
            .as_ref()
            .is_some_and(|s| s.uniform_preparation.is_none())
    {
        return Err(invalid(
            "joint SF/DF allocations require explicit uniform_preparation search windows",
        ));
    }
    Ok(true)
}

/// Called only after all native family rows have been finalized, including
/// transported THC providers. Missing pinned families are errors; automatic
/// spectral candidates explicitly report requested THC as unavailable.
pub(crate) fn finish(ctx: &Ctx, spec: &JobSpec, result: &mut CalcResult) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    ctx.check_cancelled()?;
    let paired = if crate::ecp::requested(spec) {
        Some(
            result
                .ecp
                .as_ref()
                .and_then(|e| e.resource.as_ref())
                .and_then(|r| r.active_factor_residual.as_ref())
                .ok_or_else(|| invalid("missing paired original-source prior"))?,
        )
    } else if crate::x2c::requested(spec) {
        // The native X2C source owns the same kind of prior under its own name.
        Some(
            result
                .x2c
                .as_ref()
                .and_then(|x| x.resource.as_ref())
                .and_then(|r| r.active_factor_residual.as_ref())
                .ok_or_else(|| invalid("missing X2C original-source prior"))?,
        )
    } else {
        None
    };
    let Some(resource) = result.resource.as_mut() else {
        return Ok(());
    };
    let controls = spec
        .task
        .encoding
        .as_ref()
        .ok_or_else(|| invalid("missing controls"))?;
    validate(controls)?;
    let _storage = ctx.reserve_memory(4096)?;
    let target = controls
        .sf_allocation
        .map(|s| s.algorithm_target_ha)
        .or_else(|| {
            controls
                .df_allocation
                .as_ref()
                .map(|s| s.algorithm_target_ha)
        })
        .or_else(|| controls.thc_allocation.map(|s| s.algorithm_target_ha))
        .ok_or_else(|| invalid("no enabled allocation"))?
        .as_hartree();
    let mut families = Vec::with_capacity(3);
    if crate::resource_active_bound::requested(spec) {
        families = enclosed::families(
            ctx,
            resource,
            controls,
            target,
            automatic_enclosed(spec),
            paired,
        )?;
    } else {
        if controls.sf_allocation.is_some() {
            families.push(decision::single(ctx, resource, target)?);
        }
        if controls.df_allocation.is_some() {
            families.push(decision::double(ctx, resource, target)?);
        }
        if controls.thc_allocation.is_some() {
            families.push(decision::thc(ctx, resource, target)?);
        }
    }
    let selected = families
        .iter()
        .filter_map(|f| {
            f.counts
                .map(|c| (key(c, f.representation), f.representation))
        })
        .min_by_key(|(key, _)| *key)
        .map(|(_, r)| r);
    ctx.child("joint-allocation-workflow-publish")
        .progress(None, None, None);
    ctx.check_cancelled()?;
    let (method, convention) = naming(spec, paired.is_some());
    resource.joint_allocation = Some(Decision {
        method: method.into(),
        target,
        families,
        selected,
        convention: convention.into(),
    });
    if selected.is_none() {
        result.warnings.push(qemicore_common::error::Warning {
            code:"JOINT_ALLOCATION_TARGET_NOT_REACHED".into(), severity:qemicore_common::error::Severity::Warning,
            stage:"resource/joint_allocation".into(), message:"No declared family has a feasible representable candidate. Reference rows are not joint allocation success.".into(),
        });
    }
    Ok(())
}

// The decision is named for its source: a route-owned prior (native X2C or
// paired ECP), an enclosed AO source, or the ordinary workflow.
fn naming(spec: &JobSpec, owned: bool) -> (&'static str, &'static str) {
    use qemicore_common::schema::x2c::resource::factor;
    if owned && crate::x2c::requested(spec) {
        (factor::JOINT_METHOD, factor::JOINT_CONVENTION)
    } else if owned {
        (PAIRED_METHOD, PAIRED_CONVENTION)
    } else if crate::resource_active_bound::requested(spec) {
        (enclosed::METHOD, enclosed::CONVENTION)
    } else {
        (METHOD, CONVENTION)
    }
}

fn key(c: Counts, r: Representation) -> (u64, u64, u64, u8) {
    (
        c.toffolis,
        c.logical_qubits,
        c.steps,
        match r {
            Representation::Single => 0,
            Representation::Double => 1,
            Representation::Thc => 2,
        },
    )
}

fn row<'a>(resource: &'a ResourceInfo, name: &str) -> Result<&'a EncodingInfo> {
    resource.encodings.iter().find(|e|e.encoding==name)
        .ok_or_else(||invalid("a requested allocation has no actual encoding row; retained representations cannot be refitted"))
}

#[inline(never)]
pub(crate) fn execute(ctx: &Ctx, spec: &JobSpec) -> Result<(CalcResult, crate::Exports)> {
    ctx.check_cancelled()?;
    let plan = crate::plan::plan_with_ctx(ctx, spec)?;
    ctx.memory().check(plan.memory.required_bytes)?;
    let (mut result, exports) = crate::execute::execute_with_cache_credit(ctx, spec, 0)?;
    if !automatic_enclosed(spec) {
        finish(ctx, spec, &mut result)?;
    } else if result
        .resource
        .as_ref()
        .is_some_and(|r| r.joint_allocation.is_none())
    {
        return Err(invalid(
            "automatic candidate did not bind its joint decision",
        ));
    }
    Ok((result, exports))
}

pub(crate) fn check_row(row: &EncodingInfo, counts: Counts) -> Result<()> {
    if (
        row.toffolis_per_step,
        row.steps,
        row.toffolis,
        row.logical_qubits,
        row.preparation_rotation_bits,
    ) != (
        counts.toffolis_per_step,
        counts.steps,
        counts.toffolis,
        counts.logical_qubits,
        Some(counts.preparation_rotation_bits),
    ) {
        return Err(invalid(
            "selected family history and actual row counts disagree",
        ));
    }
    Ok(())
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({"path":"task.encoding.joint_allocation","default":false,
        "requires":"explicit allocation blocks with identical positive targets; SF/DF preparation windows",
        "decision":"resource.joint_allocation", "history_policy":"complete existing SF/DF/THC histories",
        "retained_policy":"never refit; requested THC must have an actual supported THC row",
        "cache_policy":"full native recomputation and exact scientific-field comparison before reuse",
        "external_runtime":false,"physical_accuracy_certified":false,"verification_in_progress":false,
        "enclosed":{"method":enclosed::METHOD,"scope":enclosed::CONVENTION,"ordinary_cholesky_only":false,"pinned_retained_providers":true,"same_outward_prior_required":true,"source_reprojection":false,"history_envelopes":"summed within the 64 MiB payload ceiling"},
        "scope":CONVENTION})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joint_cost_order_and_representation_ties_are_stable() {
        let c = Counts {
            toffolis_per_step: 1,
            toffolis: 100,
            logical_qubits: 20,
            steps: 10,
            preparation_rotation_bits: 6,
        };
        assert!(key(c, Representation::Single) < key(c, Representation::Double));
        assert!(key(c, Representation::Double) < key(c, Representation::Thc));
        assert!(
            key(
                Counts {
                    toffolis: 99,
                    logical_qubits: 999,
                    ..c
                },
                Representation::Thc
            ) < key(c, Representation::Single)
        );
        assert!(
            key(
                Counts {
                    logical_qubits: 19,
                    steps: 999,
                    ..c
                },
                Representation::Thc
            ) < key(c, Representation::Single)
        );
        assert!(
            key(Counts { steps: 9, ..c }, Representation::Thc) < key(c, Representation::Single)
        );
    }

    #[test]
    fn shared_projection_preserves_sources_and_funds_small_owners() {
        use qemicore_tensor::dense::Matrix;
        let mut h = Matrix::zeros(2, 2);
        h.set(0, 1, 0.5);
        h.set(1, 0, 0.5 + 1e-12);
        let expected = 0.5 * h.get(0, 1) + 0.5 * h.get(1, 0);
        let ctx = Ctx::new();
        let held = Sources::new(&ctx, &h, &h, std::slice::from_ref(&h)).unwrap();
        assert_eq!(ctx.memory().used(), sources::bytes(2, 1).unwrap());
        for m in [&held.h, &held.corrected, &held.vectors[0]] {
            assert_eq!(m.get(0, 1).to_bits(), expected.to_bits());
            assert_eq!(m.get(1, 0).to_bits(), expected.to_bits());
        }
        assert_ne!(h.get(0, 1).to_bits(), h.get(1, 0).to_bits());
        drop(held);
        assert_eq!(ctx.memory().used(), 0);
        let short = Ctx::new().with_memory_limit(sources::bytes(2, 1).unwrap() - 1);
        assert!(Sources::new(&short, &h, &h, std::slice::from_ref(&h)).is_err());
        assert_eq!(short.memory().used(), 0);
        ctx.cancel_token().cancel();
        assert!(matches!(
            Sources::new(&ctx, &h, &h, &[]),
            Err(QError::Cancelled { .. })
        ));
    }
}
