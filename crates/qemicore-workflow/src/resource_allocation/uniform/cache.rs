//! Validate every declared candidate and the selected native-cost row.
use super::{
    CONVENTION, Ctx, EncodingInfo, JobSpec, QError, Reservation, ResourceInfo,
    SfAllocationCandidate, SfAllocationInfo, SfAllocationSpec, TermKind, controls, encoding,
    fixed_bound, history_bytes, native, settings, window_info,
};
use qemicore_resource::encoding::{uniform_cost, uniform_encoding::AngleBits};

pub(in crate::resource_allocation) fn current(
    ctx: &Ctx,
    resource: &ResourceInfo,
    row: &EncodingInfo,
    info: &SfAllocationInfo,
    request: SfAllocationSpec,
    spec: &JobSpec,
) -> bool {
    let Some(w) = request.uniform_preparation else {
        return false;
    };
    let Some(budget) = &resource.budget else {
        return false;
    };
    let Ok(fixed) = fixed_bound(ctx, budget) else {
        return false;
    };
    let Ok(base) = controls(request, info.reference_rank, fixed) else {
        return false;
    };
    let Ok(bytes) = history_bytes(base, w) else {
        return false;
    };
    if native::workspace_bytes(resource.orbitals, info.reference_rank, settings(base, w)).is_err()
        || budget
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::QpePrecision)
            .count()
            != 1
        || info.method != native::METHOD
        || info.convention != CONVENTION
        || !row.model.contains(CONVENTION)
        || info.target.to_bits() != base.target.as_hartree().to_bits()
        || info.fixed_bound.to_bits() != fixed.as_hartree().to_bits()
        || info.uniform_preparation != Some(window_info(w))
        || (info.min_rank, info.max_rank, info.min_bits, info.max_bits)
            != (base.min_rank, base.max_rank, base.min_bits, base.max_bits)
        || info.candidates.len() as u64 != bytes / 1024
    {
        return false;
    }
    let Ok(_scratch) = Reservation::new(ctx, bytes) else {
        return false;
    };
    let conditional = (w.max_conditional_bits - w.min_conditional_bits + 1) as usize;
    let root = (w.max_root_bits - w.min_root_bits + 1) as usize;
    let coefficient = (base.max_bits - base.min_bits + 1) as usize;
    let preparations = root * conditional;
    let variants = coefficient * preparations;
    let mut selected = None;
    for (index, c) in info.candidates.iter().enumerate() {
        let Some(p) = c.uniform_preparation else {
            return false;
        };
        if ctx.check_cancelled().is_err()
            || c.rank != base.min_rank + index / conditional / root / coefficient
            || c.coefficient_bits as usize
                != base.min_bits as usize + index / conditional / root % coefficient
            || p.root_bits as usize != w.min_root_bits as usize + index / conditional % root
            || p.conditional_bits as usize != w.min_conditional_bits as usize + index % conditional
            || !candidate_current(c, info, resource.orbitals)
            || !representation_current(c, &info.candidates[index - index % variants])
            // Preparation widths reuse the exact same finite coefficient tables.
            || c.coefficient_bound.to_bits()
                != info.candidates[index - index % preparations]
                    .coefficient_bound
                    .to_bits()
        {
            return false;
        }
        if let Some(k) = key(c)
            && selected.is_none_or(|i| key(&info.candidates[i]).is_none_or(|old| k < old))
        {
            selected = Some(index);
        }
    }
    selected == info.selected
        && super::super::cache::row_current(resource, row, info, spec)
        && ctx.check_cancelled().is_ok()
}

fn representation_current(a: &SfAllocationCandidate, b: &SfAllocationCandidate) -> bool {
    a.lambda.to_bits() == b.lambda.to_bits()
        && a.discarded_bound.to_bits() == b.discarded_bound.to_bits()
        && a.one_body_bound.to_bits() == b.one_body_bound.to_bits()
}

fn candidate_current(c: &SfAllocationCandidate, info: &SfAllocationInfo, n: usize) -> bool {
    let Some(p) = c.uniform_preparation else {
        return false;
    };
    if ![
        c.lambda,
        c.discarded_bound,
        c.one_body_bound,
        c.coefficient_bound,
        p.bound,
        c.non_qpe_bound,
    ]
    .iter()
    .all(|v| v.is_finite() && *v >= 0.0)
        || c.lambda == 0.0
    {
        return false;
    }
    let used = (((info.fixed_bound + c.discarded_bound) + c.one_body_bound) + c.coefficient_bound)
        + p.bound;
    if !used.is_finite() || used.to_bits() != c.non_qpe_bound.to_bits() {
        return false;
    }
    let mut remaining = info.target - used;
    if remaining > 0.0 && used + remaining > info.target {
        remaining = f64::from_bits(remaining.to_bits() - 1);
    }
    if !(remaining > 0.0 && used + remaining <= info.target) {
        return c.outcome == "allowance_exhausted"
            && c.qpe_precision.is_none()
            && c.counts.is_none();
    }
    if c.qpe_precision.map(f64::to_bits) != Some(remaining.to_bits()) {
        return false;
    }
    match uniform_cost::single(
        encoding::SingleFactorization { rank: c.rank },
        &encoding::Inputs {
            spin_orbitals: 2 * n,
            lambda: c.lambda,
            precision: remaining,
            coefficient_bits: c.coefficient_bits,
        },
        AngleBits {
            root: p.root_bits,
            conditional: p.conditional_bits,
        },
    ) {
        Ok(cost) => c.outcome == "feasible" && c.counts == Some(super::super::cache::counts(&cost)),
        Err(QError::Numeric { operation, .. }) if operation == "encoding cost" => {
            c.outcome == "cost_unavailable" && c.counts.is_none()
        }
        Err(QError::InvalidInput { field, .. }) if field == "encoding.uniform_cost" => {
            c.outcome == "cost_unavailable" && c.counts.is_none()
        }
        _ => false,
    }
}

type Key = (u64, u64, u64, usize, u32, u32, u32);
fn key(c: &SfAllocationCandidate) -> Option<Key> {
    let p = c.uniform_preparation?;
    let k = c.counts?;
    Some((
        k.toffolis,
        k.logical_qubits,
        k.steps,
        c.rank,
        c.coefficient_bits,
        p.root_bits,
        p.conditional_bits,
    ))
}
