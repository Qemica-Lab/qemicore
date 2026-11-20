//! Ordinary SF preparation-aware allocation, with the other encodings unchanged.
use super::{
    Ctx, EncodingInfo, QError, Request, Reservation, ResourceInfo, Result, SfAllocationCandidate,
    SfAllocationInfo, SfAllocationSpec, TermKind, allocation, candidate_info, controls, encoding,
    fixed_bound, invalid, selected_row,
};
use qemicore_common::schema::{
    job::JobSpec,
    uniform_preparation::{AllocationInfo, Spec, Window, WindowInfo},
};
use qemicore_resource::encoding::allocation::uniform as native;

mod cache;
pub(super) use cache::current;

const CONVENTION: &str = "native-sf-uniform-allocation/1: exhaustive ordered prefix ranks, coefficient widths and explicit root/conditional preparation widths; minimize (Toffolis, logical qubits, steps, rank, coefficient bits, root bits, conditional bits); inherited bounded factorization + discarded suffix + fixed-T-prime one-body shift + finite coefficients + uniform preparation + positive remaining QPE; actual finite aliases and matching native explicit-width costs; each prefix has its own ideal scalar restoration; active-space/physical errors, catalyst initialization, gate synthesis, routing and outward-rounded certification are excluded; other encodings and task.precision retain their reference controls";

pub(super) fn validate(w: Window) -> Result<()> {
    if !(3..=64).contains(&w.min_root_bits)
        || !(w.min_root_bits..=64).contains(&w.max_root_bits)
        || !(3..=64).contains(&w.min_conditional_bits)
        || !(w.min_conditional_bits..=64).contains(&w.max_conditional_bits)
    {
        return Err(invalid(
            "uniform_preparation requires ordered inclusive root/conditional windows in 3..=64",
        ));
    }
    Ok(())
}

fn settings(base: allocation::Settings, w: Window) -> native::Settings {
    native::Settings {
        allocation: base,
        min_root_bits: w.min_root_bits,
        max_root_bits: w.max_root_bits,
        min_conditional_bits: w.min_conditional_bits,
        max_conditional_bits: w.max_conditional_bits,
    }
}

fn window_info(w: Window) -> WindowInfo {
    WindowInfo {
        min_root_bits: w.min_root_bits,
        max_root_bits: w.max_root_bits,
        min_conditional_bits: w.min_conditional_bits,
        max_conditional_bits: w.max_conditional_bits,
    }
}

fn history_bytes(base: allocation::Settings, w: Window) -> Result<u64> {
    validate(w)?;
    // Larger additive result rows coexist with the native retained history.
    super::history_bytes(base)?
        .checked_mul(2)
        .and_then(|v| v.checked_mul(u64::from(w.max_root_bits - w.min_root_bits + 1)))
        .and_then(|v| {
            v.checked_mul(u64::from(
                w.max_conditional_bits - w.min_conditional_bits + 1,
            ))
        })
        .ok_or_else(|| invalid("preparation allocation report history overflow"))
}

pub(super) fn workspace_bytes(
    n: usize,
    factors: usize,
    base: allocation::Settings,
    w: Window,
) -> Result<u64> {
    native::workspace_bytes(n, factors, settings(base, w))?
        .checked_add(history_bytes(base, w)?)
        .and_then(|v| v.checked_add(crate::resource_uniform::workspace_bytes(factors).ok()?))
        .ok_or_else(|| invalid("preparation allocation report workspace overflow"))
}

pub(super) fn apply(
    ctx: &Ctx,
    row: &mut EncodingInfo,
    request: &Request<'_>,
    w: Window,
) -> Result<()> {
    let scoped = ctx.child("sf-preparation-allocation");
    let fixed = fixed_bound(ctx, &request.projected.budget)?;
    let base = controls(request.search, request.vectors.len(), fixed)?;
    scoped.memory().check(workspace_bytes(
        request.operators.0.rows(),
        request.vectors.len(),
        base,
        w,
    )?)?;
    let _report = Reservation::new(&scoped, history_bytes(base, w)?)?;
    let search = native::select(
        &scoped,
        request.operators.0,
        request.operators.1,
        request.vectors,
        settings(base, w),
    )?;
    if let Some(index) = search.selected {
        let selected = search.candidates[index];
        let a = selected.allocation;
        let mut fresh = selected_row(&scoped, request, a)?;
        crate::resource_uniform::apply(
            &scoped,
            std::slice::from_mut(&mut fresh),
            request.operators.0.rows(),
            a.qpe_precision
                .expect("selected candidate has QPE")
                .as_hartree(),
            Spec {
                root_bits: selected.angles.root,
                conditional_bits: selected.angles.conditional,
            },
        )?;
        if fresh
            .uniform_preparation
            .as_ref()
            .map(|p| p.bound.to_bits())
            != Some(selected.uniform_bound.as_hartree().to_bits())
            || !counts_match(&fresh, a.outcome)
        {
            return Err(invalid(
                "selected preparation bounds or costs differ from candidate",
            ));
        }
        *row = fresh;
    }
    let info = SfAllocationInfo {
        method: native::METHOD.into(),
        target: base.target.as_hartree(),
        fixed_bound: fixed.as_hartree(),
        reference_rank: request.vectors.len(),
        min_rank: base.min_rank,
        max_rank: base.max_rank,
        min_bits: base.min_bits,
        max_bits: base.max_bits,
        uniform_preparation: Some(window_info(w)),
        candidates: search
            .candidates
            .iter()
            .map(|c| {
                let mut result = candidate_info(&c.allocation);
                result.uniform_preparation = Some(AllocationInfo {
                    root_bits: c.angles.root,
                    conditional_bits: c.angles.conditional,
                    bound: c.uniform_bound.as_hartree(),
                });
                result
            })
            .collect(),
        selected: search.selected,
        convention: CONVENTION.into(),
    };
    row.model
        .push_str("\nSF preparation-aware algorithmic allocation: ");
    row.model.push_str(if info.selected.is_some() {
        "this SF row costs the selected candidate. "
    } else {
        "no feasible representable candidate; the row retains the unallocated reference. "
    });
    row.model.push_str(CONVENTION);
    row.allocation = Some(info);
    ctx.check_cancelled()
}

fn counts_match(row: &EncodingInfo, outcome: allocation::Outcome) -> bool {
    let allocation::Outcome::Feasible(c) = outcome else {
        return false;
    };
    row.steps == c.steps
        && row.toffolis == c.toffolis
        && row.toffolis_per_step == c.toffolis_per_step
        && row.logical_qubits == c.logical_qubits
        && row.preparation_rotation_bits == Some(c.preparation_rotation_bits)
}

/// Called after the allocation cache guard when validating a stored result.
pub(crate) fn selected_preparation(row: &EncodingInfo, spec: &JobSpec) -> Option<(Spec, f64, u32)> {
    if row.encoding != "single-factorization" {
        return None;
    }
    spec.task
        .encoding
        .as_ref()?
        .sf_allocation?
        .uniform_preparation?;
    if row.sf_enclosed_allocation.is_some() {
        return super::enclosed::uniform::selected(row);
    }
    let info = row.allocation.as_ref()?;
    let selected = info.candidates.get(info.selected?)?;
    let p = selected.uniform_preparation?;
    Some((
        Spec {
            root_bits: p.root_bits,
            conditional_bits: p.conditional_bits,
        },
        selected.qpe_precision?,
        selected.coefficient_bits,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::units::Energy;
    use qemicore_resource::budget::Projected;

    #[test]
    fn large_preparation_history_cache_guard_admits_memory_and_cancellation() {
        let mut spec = JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF","basis":"STO-3G"},"engine":{"cholesky_threshold":0.01,"stability":{"mode":"off"}},"task":{"prop":"resource","encoding":{}}}"#).unwrap();
        let ctx = Ctx::new();
        let mut result = crate::execute(&ctx, &spec).unwrap();
        let w = Window {
            min_root_bits: 3,
            max_root_bits: 6,
            min_conditional_bits: 3,
            max_conditional_bits: 6,
        };
        let request = SfAllocationSpec {
            algorithm_target_ha: Energy::hartree(100.0),
            min_rank: None,
            max_rank: Some(3),
            min_bits: None,
            max_bits: None,
            uniform_preparation: Some(w),
        };
        // Synthetic metadata fixture only: this is not H2's actual factorization.
        // Full cache replay, not an arithmetic guard, checks that correspondence.
        let h = qemicore_tensor::dense::Matrix::identity(2);
        let vectors = vec![qemicore_tensor::dense::Matrix::identity(2); 3];
        let t = encoding::corrected_one_body_from_vectors(&h, &vectors).unwrap();
        let resource = result.resource.as_mut().unwrap();
        let projected = Projected {
            budget: resource.budget.clone().unwrap(),
            missing: Vec::new(),
        };
        apply(
            &ctx,
            &mut resource.encodings[0],
            &Request {
                vectors: &vectors,
                operators: (&h, &t, 0.0, 0.0),
                threshold: 0.01,
                bits: encoding::PrecisionSettings::default(),
                projected: &projected,
                search: request,
            },
            w,
        )
        .unwrap();
        spec.task.encoding.as_mut().unwrap().sf_allocation = Some(request);
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(
            result.resource.as_ref().unwrap().encodings[0]
                .allocation
                .as_ref()
                .unwrap()
                .candidates
                .len(),
            3072
        );
        assert!(super::super::current(&ctx, &result, &spec));
        assert_eq!(ctx.memory().used(), 0);
        let limited = Ctx::new().with_memory_limit(3072 * 1024 - 1);
        assert!(!super::super::current(&limited, &result, &spec));
        assert_eq!(limited.memory().used(), 0);
        ctx.cancel_token().cancel();
        assert!(!super::super::current(&ctx, &result, &spec));
    }
}
