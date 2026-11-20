//! Cheap structural/arithmetic freshness; --verify-cache still replays physics.
use super::{
    CONVENTION, Ctx, DfAllocationCandidate, DfAllocationCounts, DfAllocationInfo, DfAllocationSpec,
    EncodingInfo, QError, Reservation, ResourceInfo, TermKind, controls, counts_info,
    df_allocation, encoding, history_bytes, native_counts,
};
use qemicore_common::schema::{error_term::ConfidenceBasis, job::JobSpec, result::CalcResult};
use qemicore_resource::encoding::BlockEncoding;

pub(crate) fn current(ctx: &Ctx, result: &CalcResult, spec: &JobSpec) -> bool {
    if ctx.check_cancelled().is_err() {
        return false;
    }
    if crate::resource_active_bound::requested(spec) {
        return super::enclosed::current(ctx, result, spec);
    }
    if result
        .resource
        .as_ref()
        .is_some_and(|r| r.df_enclosed_allocation.is_some())
    {
        return false;
    }
    let request = spec
        .task
        .encoding
        .as_ref()
        .and_then(|e| e.df_allocation.as_ref());
    let Some(resource) = &result.resource else {
        return request.is_none();
    };
    match (request, &resource.df_allocation) {
        (None, None) => true,
        (Some(request), Some(info)) => info_current(ctx, resource, request, info, spec),
        _ => false,
    }
}

fn info_current(
    ctx: &Ctx,
    r: &ResourceInfo,
    request: &DfAllocationSpec,
    info: &DfAllocationInfo,
    spec: &JobSpec,
) -> bool {
    let Some(budget) = &r.budget else {
        return false;
    };
    let Ok(fixed) = crate::resource_allocation::fixed_bound(ctx, budget) else {
        return false;
    };
    let rotation = spec
        .task
        .encoding
        .as_ref()
        .and_then(|e| e.rotation_bits)
        .unwrap_or(encoding::DEFAULT_ROTATION_BITS);
    let Ok(s) = controls(request, rotation, fixed) else {
        return false;
    };
    let window = super::rotations::window(request);
    let rotations = window.map_or(1, |(min, max)| max - min + 1);
    let uniform = request.uniform_preparation;
    let storage = if uniform.is_some() {
        super::uniform::controls(request, fixed).and_then(|s| {
            df_allocation::uniform::workspace_bytes(r.orbitals, info.reference_rank, &s)?;
            super::uniform::history_bytes(&s)
        })
    } else {
        history_bytes(&s).and_then(|n| {
            n.checked_mul(u64::from(rotations))
                .ok_or_else(|| super::invalid("rotation cache history overflow"))
        })
    };
    let Ok(bytes) = storage else {
        return false;
    };
    let original_rank = r
        .encodings
        .iter()
        .find(|e| e.encoding == "single-factorization")
        .map(|e| e.allocation.as_ref().map_or(e.rank, |a| a.reference_rank));
    if original_rank != Some(info.reference_rank)
        || df_allocation::workspace_bytes(r.orbitals, info.reference_rank, &s).is_err()
        || info.method
            != if uniform.is_some() {
                df_allocation::uniform::METHOD
            } else if window.is_some() {
                df_allocation::rotations::METHOD
            } else {
                df_allocation::METHOD
            }
        || info.convention
            != if uniform.is_some() {
                super::uniform::CONVENTION
            } else if window.is_some() {
                super::rotations::CONVENTION
            } else {
                CONVENTION
            }
        || info.min_rotation_bits != window.map(|w| w.0)
        || info.max_rotation_bits != window.map(|w| w.1)
        || info.uniform_preparation != uniform.map(super::uniform::window_info)
        || info.target.to_bits() != s.target.as_hartree().to_bits()
        || info.fixed_bound.to_bits() != fixed.as_hartree().to_bits()
        || (info.min_bits, info.max_bits, info.rotation_bits)
            != (s.min_bits, s.max_bits, s.rotation_bits)
        || info.thresholds.len() != s.thresholds.len()
        || !info
            .thresholds
            .iter()
            .zip(&s.thresholds)
            .all(|(a, b)| a.to_bits() == b.as_hartree().to_bits())
        || info.candidates.len() as u64 != bytes / if uniform.is_some() { 1024 } else { 512 }
        || budget
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::QpePrecision)
            .count()
            != 1
    {
        return false;
    }
    let Ok(_scratch) = Reservation::new(ctx, bytes) else {
        return false;
    };
    history_current(ctx, info, &s, window, r.orbitals)
        && row_current(r, info, spec)
        && ctx.check_cancelled().is_ok()
}

fn history_current(
    ctx: &Ctx,
    info: &DfAllocationInfo,
    s: &df_allocation::Settings,
    window: Option<(u32, u32)>,
    n: usize,
) -> bool {
    let angles = window.map_or(1, |(min, max)| max - min + 1) as usize;
    let uniform = info.uniform_preparation;
    let roots = uniform.map_or(1, |w| w.max_root_bits - w.min_root_bits + 1) as usize;
    let conditional =
        uniform.map_or(1, |w| w.max_conditional_bits - w.min_conditional_bits + 1) as usize;
    let preparations = roots * conditional;
    let variants = angles * preparations;
    let widths = (s.max_bits - s.min_bits + 1) as usize * variants;
    let mut selected = None;
    for (index, c) in info.candidates.iter().enumerate() {
        if ctx.check_cancelled().is_err()
            || c.threshold_index != index / widths
            || c.threshold.to_bits() != info.thresholds[index / widths].to_bits()
            || u32::try_from((index % widths) / variants)
                .ok()
                .map(|v| s.min_bits + v)
                != Some(c.coefficient_bits)
            || c.rotation_bits
                != window.and_then(|(min, _)| u32::try_from(index / preparations % angles).ok().map(|i| min + i))
            || !preparation_current(c, uniform, index, roots, conditional)
            || !candidate_current(c, info, n)
            || !representation_current(c, &info.candidates[index - index % widths])
            // Angle variants reuse one coefficient analysis, not just one spectrum.
            || c.coefficient_bound.map(f64::to_bits)
                != info.candidates[index - index % variants]
                    .coefficient_bound
                    .map(f64::to_bits)
            || c.rotation_bound.map(f64::to_bits) != info.candidates[index - index % preparations].rotation_bound.map(f64::to_bits)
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
}

fn preparation_current(
    c: &DfAllocationCandidate,
    w: Option<qemicore_common::schema::uniform_preparation::WindowInfo>,
    index: usize,
    roots: usize,
    conditional: usize,
) -> bool {
    match (c.uniform_preparation, w) {
        (None, None) => true,
        (Some(p), Some(w)) => {
            p.root_bits as usize == w.min_root_bits as usize + index / conditional % roots
                && p.conditional_bits as usize
                    == w.min_conditional_bits as usize + index % conditional
        }
        _ => false,
    }
}

fn representation_current(a: &DfAllocationCandidate, b: &DfAllocationCandidate) -> bool {
    a.rank == b.rank
        && a.eigenvectors == b.eigenvectors
        && a.lambda.map(f64::to_bits) == b.lambda.map(f64::to_bits)
        && a.second_factorization_bound.to_bits() == b.second_factorization_bound.to_bits()
        && a.one_body_bound.to_bits() == b.one_body_bound.to_bits()
}

fn candidate_current(c: &DfAllocationCandidate, info: &DfAllocationInfo, n: usize) -> bool {
    let valid = |v: f64| v.is_finite() && v >= 0.0;
    if c.rank > info.reference_rank
        || c.eigenvectors < c.rank
        || c.rank.checked_mul(n).is_none_or(|max| c.eigenvectors > max)
        || !valid(c.second_factorization_bound)
        || !valid(c.one_body_bound)
    {
        return false;
    }
    if c.rank == 0 {
        return c.outcome == "no_retained_factors"
            && c.eigenvectors == 0
            && c.lambda.is_none()
            && c.coefficient_bound.is_none()
            && c.rotation_bound.is_none()
            && c.uniform_preparation.is_none_or(|p| p.bound.is_none())
            && c.non_qpe_bound.is_none()
            && c.qpe_precision.is_none()
            && c.counts.is_none();
    }
    let (Some(lambda), Some(coefficient), Some(used)) =
        (c.lambda, c.coefficient_bound, c.non_qpe_bound)
    else {
        return false;
    };
    let coefficient_total =
        ((info.fixed_bound + c.second_factorization_bound) + c.one_body_bound) + coefficient;
    let rotation_total = if info.min_rotation_bits.is_some() {
        let Some(rotation) = c.rotation_bound.filter(|v| valid(*v)) else {
            return false;
        };
        coefficient_total + rotation
    } else {
        if c.rotation_bound.is_some() {
            return false;
        }
        coefficient_total
    };
    let total = if let Some(p) = c.uniform_preparation {
        let Some(bound) = p.bound.filter(|v| valid(*v)) else {
            return false;
        };
        rotation_total + bound
    } else {
        rotation_total
    };
    if !valid(lambda)
        || lambda == 0.0
        || !valid(coefficient)
        || !valid(used)
        || total.to_bits() != used.to_bits()
    {
        return false;
    }
    let mut precision = info.target - used;
    if precision > 0.0 && used + precision > info.target {
        precision = f64::from_bits(precision.to_bits() - 1);
    }
    if !(precision > 0.0 && used + precision <= info.target) {
        return c.outcome == "allowance_exhausted"
            && c.qpe_precision.is_none()
            && c.counts.is_none();
    }
    if c.qpe_precision.map(f64::to_bits) != Some(precision.to_bits()) {
        return false;
    }
    let model = encoding::DoubleFactorization {
        rank: c.rank,
        eigenvectors: c.eigenvectors,
        rotation_bits: c.rotation_bits.unwrap_or(info.rotation_bits),
    };
    let inputs = encoding::Inputs {
        spin_orbitals: 2 * n,
        lambda,
        precision,
        coefficient_bits: c.coefficient_bits,
    };
    let cost = super::preparation_cost(
        model,
        &inputs,
        c.uniform_preparation
            .map(|p| qemicore_common::schema::uniform_preparation::Spec {
                root_bits: p.root_bits,
                conditional_bits: p.conditional_bits,
            }),
    );
    match cost {
        Ok(cost) => c.outcome == "feasible" && c.counts == Some(counts_info(native_counts(&cost))),
        Err(QError::Numeric { operation, .. }) if operation == "encoding cost" => {
            c.outcome == "cost_unavailable" && c.counts.is_none()
        }
        Err(QError::InvalidInput { field, .. })
            if field == "encoding.uniform_cost" && c.uniform_preparation.is_some() =>
        {
            c.outcome == "cost_unavailable" && c.counts.is_none()
        }
        _ => false,
    }
}

type CostKey = (u64, u64, u64, usize, usize, usize, u32, u32, u32, u32);

fn key(c: &DfAllocationCandidate) -> Option<CostKey> {
    c.counts.map(|v| {
        (
            v.toffolis,
            v.logical_qubits,
            v.steps,
            c.rank,
            c.eigenvectors,
            c.threshold_index,
            c.coefficient_bits,
            c.rotation_bits.unwrap_or(0),
            c.uniform_preparation.map_or(0, |p| p.root_bits),
            c.uniform_preparation.map_or(0, |p| p.conditional_bits),
        )
    })
}

fn row_current(r: &ResourceInfo, info: &DfAllocationInfo, spec: &JobSpec) -> bool {
    let mut rows = r
        .encodings
        .iter()
        .filter(|e| e.encoding == "double-factorization");
    let row = rows.next();
    if rows.next().is_some() {
        return false;
    }
    let selected = info.selected.and_then(|i| info.candidates.get(i));
    let Some(row) = row else {
        return selected.is_none();
    };
    if row
        .df_coefficient_precision
        .as_ref()
        .is_none_or(|p| info.reference_rank.checked_add(1) != Some(p.conditional_eigenvalues.len()))
    {
        return false;
    }
    if let Some(c) = selected {
        let Some(cost) = c.counts else { return false };
        if row.rank != c.rank
            || row.eigenvectors != Some(c.eigenvectors)
            || row.coefficient_bits != Some(c.coefficient_bits)
            || row.rotation_bits != Some(c.rotation_bits.unwrap_or(info.rotation_bits))
            || Some(row.lambda.to_bits()) != c.lambda.map(f64::to_bits)
            || row
                .df_coefficient_precision
                .as_ref()
                .map(|p| p.bound.to_bits())
                != c.coefficient_bound.map(f64::to_bits)
            || !row.model.contains(if info.uniform_preparation.is_some() {
                super::uniform::CONVENTION
            } else if info.min_rotation_bits.is_some() {
                super::rotations::CONVENTION
            } else {
                CONVENTION
            })
            || (c.rotation_bits.is_some()
                && row.df_rotation_precision.as_ref().is_none_or(|p| {
                    Some(p.rotation_bound.to_bits()) != c.rotation_bound.map(f64::to_bits)
                }))
            || !counts_match(row, cost)
            || match (c.uniform_preparation, &row.uniform_preparation) {
                (None, None) => false,
                (Some(p), Some(r)) => {
                    p.root_bits != r.root_bits
                        || p.conditional_bits != r.conditional_bits
                        || p.bound.map(f64::to_bits) != Some(r.bound.to_bits())
                }
                _ => true,
            }
        {
            return false;
        }
        budget_current(r, row, Some(c), spec) && offset_current(row)
    } else {
        reference_current(r, row, info, spec)
            && budget_current(r, row, None, spec)
            && offset_current(row)
    }
}

fn counts_match(row: &EncodingInfo, c: DfAllocationCounts) -> bool {
    row.steps == c.steps
        && row.toffolis == c.toffolis
        && row.toffolis_per_step == c.toffolis_per_step
        && row.logical_qubits == c.logical_qubits
        && row.preparation_rotation_bits == Some(c.preparation_rotation_bits)
}

fn reference_current(
    r: &ResourceInfo,
    row: &EncodingInfo,
    info: &DfAllocationInfo,
    spec: &JobSpec,
) -> bool {
    let bits = spec
        .task
        .encoding
        .as_ref()
        .and_then(|e| e.coefficient_bits)
        .unwrap_or(encoding::DEFAULT_COEFFICIENT_BITS);
    let Some(eigenvectors) = row.eigenvectors else {
        return false;
    };
    if row.coefficient_bits != Some(bits)
        || row.rotation_bits != Some(info.rotation_bits)
        || row.model.contains(CONVENTION)
        || row.model.contains(super::rotations::CONVENTION)
        || row.model.contains(super::uniform::CONVENTION)
        || row.uniform_preparation.is_some()
    {
        return false;
    }
    let Ok(cost) = (encoding::DoubleFactorization {
        rank: row.rank,
        eigenvectors,
        rotation_bits: info.rotation_bits,
    })
    .cost(&encoding::Inputs {
        spin_orbitals: 2 * r.orbitals,
        lambda: row.lambda,
        precision: r.precision,
        coefficient_bits: bits,
    }) else {
        return false;
    };
    counts_match(row, counts_info(native_counts(&cost)))
}

fn budget_current(
    r: &ResourceInfo,
    row: &EncodingInfo,
    selected: Option<&DfAllocationCandidate>,
    spec: &JobSpec,
) -> bool {
    let (Some(reference), Some(budget)) = (&r.budget, &row.budget) else {
        return false;
    };
    let n = reference.terms.len();
    let rotation = row.df_rotation_precision.is_some();
    let preparation = row.uniform_preparation.is_some();
    if n.checked_add(3 + usize::from(rotation) + usize::from(preparation))
        != Some(budget.terms.len())
        || budget.combination != reference.combination
        || !budget_omissions_current(
            r,
            row,
            reference,
            budget,
            rotation,
            spec.engine.interaction.is_some(),
        )
    {
        return false;
    }
    for (original, actual) in reference.terms.iter().zip(&budget.terms) {
        if original.kind == TermKind::QpePrecision && selected.is_some() {
            let Some(precision) = selected.and_then(|c| c.qpe_precision) else {
                return false;
            };
            if *actual != qemicore_resource::budget::qpe_precision(precision) {
                return false;
            }
        } else if original != actual {
            return false;
        }
    }
    for (term, prefix) in budget.terms[n..n + 2].iter().zip([
        "second-factorization:",
        "DF normal-ordering one-body shift:",
    ]) {
        if term.kind != TermKind::Factorization
            || term.basis != ConfidenceBasis::Bound
            || !term.minus.is_finite()
            || term.minus < 0.0
            || term.minus.to_bits() != term.plus.to_bits()
            || !term
                .source
                .as_deref()
                .is_some_and(|s| s.starts_with(prefix))
        {
            return false;
        }
    }
    if let Some(c) = selected
        && (budget.terms[n].magnitude().to_bits() != c.second_factorization_bound.to_bits()
            || budget.terms[n + 1].magnitude().to_bits() != c.one_body_bound.to_bits())
    {
        return false;
    }
    if let Some(p) = &row.uniform_preparation
        && budget.terms.last() != Some(&crate::resource_uniform::term(p.bound))
    {
        return false;
    }
    budget.terms[n + 2].kind == TermKind::Numeric
        && row
            .df_coefficient_precision
            .as_ref()
            .is_some_and(|p| budget.terms[n + 2].magnitude().to_bits() == p.bound.to_bits())
}

fn budget_omissions_current(
    r: &ResourceInfo,
    row: &EncodingInfo,
    reference: &qemicore_common::schema::error_term::Budget,
    budget: &qemicore_common::schema::error_term::Budget,
    rotation: bool,
    retained_interaction: bool,
) -> bool {
    // Reproduce encoding_budget followed by df::attach, without allocations.
    // The resource omissions contain the shared missing terms and the generic
    // finite-register placeholder that DF replaces with its specific warning.
    // Retained-interaction reports already materialize the complete omission
    // list in both reference fields. Ordinary reports keep projected.missing
    // separate. Check that exact retained convention instead of counting it
    // twice; no-control report bytes and the legacy convention stay unchanged.
    // An all-electron report now also carries the job's omissions in its
    // resource-level budget, after any enclosed scope statements, which is
    // the list every encoding inherited: it is likewise not counted twice.
    let additional = if retained_interaction {
        if reference.omitted != r.budget_omits {
            return false;
        }
        &[][..]
    } else if !r.budget_omits.is_empty() && reference.omitted.ends_with(&r.budget_omits) {
        &[][..]
    } else {
        r.budget_omits.as_slice()
    };
    let expected = reference
        .omitted
        .iter()
        .chain(additional)
        .map(String::as_str)
        .filter(|s| *s != encoding::FINITE_PRECISION_OMISSION)
        .chain([
            "floating-point arithmetic: representation bounds are not outward-rounded enclosures",
            crate::resource_uniform::omission(
                row,
                if rotation {
                    encoding::df_rotation::OMISSION
                } else {
                    encoding::df_precision::OMISSION
                },
            ),
        ]);
    budget.omitted.iter().map(String::as_str).eq(expected)
}

fn offset_current(row: &EncodingInfo) -> bool {
    let Some(o) = &row.energy_offset else {
        return false;
    };
    [
        o.one_body_trace,
        o.factor_centering,
        o.amplification,
        o.nuclear_repulsion,
        o.core_energy,
        o.total,
    ]
    .iter()
    .all(|v| v.is_finite())
        && o.factor_centering <= 0.0
        && o.amplification >= 0.0
        && o.convention.starts_with("amplified-sf-df/1:")
        && o.total.to_bits()
            == (o.one_body_trace
                + o.factor_centering
                + o.amplification
                + o.nuclear_repulsion
                + o.core_energy)
                .to_bits()
}
