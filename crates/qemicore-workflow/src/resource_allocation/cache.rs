//! Structural and arithmetic cache checks; physical replay remains --verify-cache.
use super::{
    CONVENTION, Ctx, DISCARDED_SOURCE, EncodingInfo, QError, Reservation, ResourceInfo,
    SfAllocationCandidate, SfAllocationCounts, SfAllocationInfo, SfAllocationSpec, TermKind,
    allocation, controls, discarded_term, encoding, fixed_bound, history_bytes, one_body_term,
};
use qemicore_common::schema::{job::JobSpec, result::CalcResult};
use qemicore_resource::encoding::BlockEncoding;

pub(crate) fn current(ctx: &Ctx, result: &CalcResult, spec: &JobSpec) -> bool {
    if ctx.check_cancelled().is_err() {
        return false;
    }
    let requested = spec.task.encoding.as_ref().and_then(|e| e.sf_allocation);
    let Some(resource) = &result.resource else {
        return requested.is_none();
    };
    if resource.encodings.iter().any(|e| {
        e.encoding != "single-factorization"
            && (e.allocation.is_some() || e.sf_enclosed_allocation.is_some())
    }) {
        return false;
    }
    let mut rows = resource
        .encodings
        .iter()
        .filter(|e| e.encoding == "single-factorization");
    let Some(row) = rows.next() else {
        return requested.is_none();
    };
    if rows.next().is_some() {
        return false;
    }
    if crate::resource_active_bound::requested(spec)
        && let Some(request) = requested
    {
        return super::enclosed::current(row, request);
    }
    if row.sf_enclosed_allocation.is_some() {
        return false;
    }
    match (requested, row.allocation.as_ref()) {
        (None, None) => true,
        (Some(request), Some(info)) => info_current(ctx, resource, row, info, request, spec),
        _ => false,
    }
}

fn info_current(
    ctx: &Ctx,
    resource: &ResourceInfo,
    row: &EncodingInfo,
    info: &SfAllocationInfo,
    request: SfAllocationSpec,
    spec: &JobSpec,
) -> bool {
    if request.uniform_preparation.is_some() {
        return super::uniform::current(ctx, resource, row, info, request, spec);
    }
    let Some(reference_budget) = &resource.budget else {
        return false;
    };
    if reference_budget
        .terms
        .iter()
        .filter(|t| t.kind == TermKind::QpePrecision)
        .count()
        != 1
    {
        return false;
    }
    let Ok(fixed) = fixed_bound(ctx, reference_budget) else {
        return false;
    };
    let Ok(settings) = controls(request, info.reference_rank, fixed) else {
        return false;
    };
    let Ok(bytes) = history_bytes(settings) else {
        return false;
    };
    if allocation::workspace_bytes(resource.orbitals, info.reference_rank, settings).is_err()
        || info.uniform_preparation.is_some()
        || info.method != allocation::METHOD
        || info.convention != CONVENTION
        || !row.model.contains(CONVENTION)
        || info.target.to_bits() != settings.target.as_hartree().to_bits()
        || info.fixed_bound.to_bits() != fixed.as_hartree().to_bits()
        || (info.min_rank, info.max_rank, info.min_bits, info.max_bits)
            != (
                settings.min_rank,
                settings.max_rank,
                settings.min_bits,
                settings.max_bits,
            )
        || info.candidates.len() as u64 != bytes / 512
    {
        return false;
    }
    let Ok(_scratch) = Reservation::new(ctx, bytes) else {
        return false;
    };
    let widths = (settings.max_bits - settings.min_bits + 1) as usize;
    let mut selected = None;
    for (index, candidate) in info.candidates.iter().enumerate() {
        if ctx.check_cancelled().is_err()
            || candidate.rank != settings.min_rank + index / widths
            || u32::try_from(index % widths)
                .ok()
                .map(|b| b + settings.min_bits)
                != Some(candidate.coefficient_bits)
            || !candidate_current(candidate, info, resource.orbitals)
        {
            return false;
        }
        if let Some(key) = key(candidate)
            && selected.is_none_or(|i| key < key_of(&info.candidates[i]))
        {
            selected = Some(index);
        }
    }
    selected == info.selected
        && row_current(resource, row, info, spec)
        && ctx.check_cancelled().is_ok()
}

fn candidate_current(c: &SfAllocationCandidate, info: &SfAllocationInfo, n: usize) -> bool {
    if c.uniform_preparation.is_some()
        || ![
            c.lambda,
            c.discarded_bound,
            c.one_body_bound,
            c.coefficient_bound,
            c.non_qpe_bound,
        ]
        .iter()
        .all(|v| v.is_finite() && *v >= 0.0)
        || c.lambda == 0.0
    {
        return false;
    }
    let non_qpe = ((info.fixed_bound + c.discarded_bound) + c.one_body_bound) + c.coefficient_bound;
    if !non_qpe.is_finite() || non_qpe.to_bits() != c.non_qpe_bound.to_bits() {
        return false;
    }
    let mut remaining = info.target - non_qpe;
    if remaining > 0.0 && non_qpe + remaining > info.target {
        remaining = f64::from_bits(remaining.to_bits() - 1);
    }
    if !(remaining > 0.0 && non_qpe + remaining <= info.target) {
        return c.outcome == "allowance_exhausted"
            && c.qpe_precision.is_none()
            && c.counts.is_none();
    }
    if c.qpe_precision.map(f64::to_bits) != Some(remaining.to_bits()) {
        return false;
    }
    match (encoding::SingleFactorization { rank: c.rank }).cost(&encoding::Inputs {
        spin_orbitals: 2 * n,
        lambda: c.lambda,
        precision: remaining,
        coefficient_bits: c.coefficient_bits,
    }) {
        Ok(cost) => c.outcome == "feasible" && c.counts == Some(counts(&cost)),
        Err(QError::Numeric { operation, .. }) if operation == "encoding cost" => {
            c.outcome == "cost_unavailable" && c.counts.is_none()
        }
        _ => false,
    }
}

pub(super) fn counts(c: &encoding::Cost) -> SfAllocationCounts {
    SfAllocationCounts {
        toffolis_per_step: c.toffolis_per_step,
        steps: c.steps,
        toffolis: c.toffolis,
        logical_qubits: c.logical_qubits,
        preparation_rotation_bits: c.rotation_bits,
    }
}

fn key(c: &SfAllocationCandidate) -> Option<(u64, u64, u64, usize, u32)> {
    c.counts.map(|v| {
        (
            v.toffolis,
            v.logical_qubits,
            v.steps,
            c.rank,
            c.coefficient_bits,
        )
    })
}
fn key_of(c: &SfAllocationCandidate) -> (u64, u64, u64, usize, u32) {
    key(c).unwrap_or((u64::MAX, u64::MAX, u64::MAX, usize::MAX, u32::MAX))
}

pub(super) fn row_current(
    resource: &ResourceInfo,
    row: &EncodingInfo,
    info: &SfAllocationInfo,
    spec: &JobSpec,
) -> bool {
    let Some(c) = info.selected.and_then(|i| info.candidates.get(i)) else {
        return reference_row_current(resource, row, info, spec);
    };
    let Some(cost) = c.counts else { return false };
    if row.rank != c.rank
        || row.coefficient_bits != Some(c.coefficient_bits)
        || row.lambda.to_bits() != c.lambda.to_bits()
        || row
            .coefficient_precision
            .as_ref()
            .is_none_or(|p| p.bound.to_bits() != c.coefficient_bound.to_bits())
        || row.steps != cost.steps
        || row.toffolis != cost.toffolis
        || row.toffolis_per_step != cost.toffolis_per_step
        || row.logical_qubits != cost.logical_qubits
        || row.preparation_rotation_bits != Some(cost.preparation_rotation_bits)
    {
        return false;
    }
    match (c.uniform_preparation, row.uniform_preparation.as_ref()) {
        (Some(p), Some(actual))
            if p.root_bits == actual.root_bits
                && p.conditional_bits == actual.conditional_bits
                && p.bound.to_bits() == actual.bound.to_bits() => {}
        (None, None) => {}
        _ => return false,
    }
    selected_budget_current(resource, row, c)
}

fn reference_row_current(
    resource: &ResourceInfo,
    row: &EncodingInfo,
    info: &SfAllocationInfo,
    spec: &JobSpec,
) -> bool {
    let bits = spec
        .task
        .encoding
        .as_ref()
        .and_then(|e| e.coefficient_bits)
        .unwrap_or(encoding::DEFAULT_COEFFICIENT_BITS);
    let (Some(reference), Some(budget)) = (&resource.budget, &row.budget) else {
        return false;
    };
    if row.rank != info.reference_rank
        || row.coefficient_bits != Some(bits)
        || reference.terms.len().checked_add(2) != Some(budget.terms.len())
        || !budget.terms.starts_with(&reference.terms)
        || budget
            .terms
            .iter()
            .any(|t| t.source.as_deref() == Some(DISCARDED_SOURCE))
    {
        return false;
    }
    let Ok(cost) = (encoding::SingleFactorization { rank: row.rank }).cost(&encoding::Inputs {
        spin_orbitals: 2 * resource.orbitals,
        lambda: row.lambda,
        precision: resource.precision,
        coefficient_bits: bits,
    }) else {
        return false;
    };
    row.steps == cost.steps
        && row.toffolis == cost.toffolis
        && row.toffolis_per_step == cost.toffolis_per_step
        && row.logical_qubits == cost.logical_qubits
        && row.preparation_rotation_bits == Some(cost.rotation_bits)
}

fn selected_budget_current(
    resource: &ResourceInfo,
    row: &EncodingInfo,
    c: &SfAllocationCandidate,
) -> bool {
    let Some(budget) = &row.budget else {
        return false;
    };
    let Some(precision) = c.qpe_precision else {
        return false;
    };
    let Some(reference_budget) = &resource.budget else {
        return false;
    };
    let reference = &reference_budget.terms;
    let n = reference.len();
    if n.checked_add(3 + usize::from(c.uniform_preparation.is_some())) != Some(budget.terms.len()) {
        return false;
    }
    for (original, actual) in reference.iter().zip(&budget.terms) {
        if original.kind == TermKind::QpePrecision {
            if *actual != qemicore_resource::budget::qpe_precision(precision) {
                return false;
            }
        } else if original != actual {
            return false;
        }
    }
    budget.terms[n] == discarded_term(c.discarded_bound)
        && budget.terms[n + 1] == one_body_term(c.one_body_bound)
        && budget.terms[n + 2].magnitude().to_bits() == c.coefficient_bound.to_bits()
        && budget.terms[n + 2].kind == TermKind::Numeric
        && c.uniform_preparation
            .is_none_or(|p| budget.terms[n + 3] == crate::resource_uniform::term(p.bound))
}
