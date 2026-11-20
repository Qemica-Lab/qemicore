//! Requested enclosed searches, never reference-row costs, drive eligibility.
use super::{family_history, invalid};
use crate::resource_joint::decision;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        allocation::SfAllocationCounts as Counts,
        interaction_family::report::{
            self, AllocationEligibility as Eligibility, AllocationPolicy,
        },
        job::JobSpec,
        joint_allocation::Representation,
        result::{CalcResult, EncodingInfo, ResourceInfo},
        thc_allocation::Report,
    },
};

const METHOD: &str = "native-enclosed-family-allocation-selection/1";
const LIMITS: &str = "Actual canonical-frame providers and their complete enclosed searches only. Only feasible requested SF/DF/transported-THC rows may win; exhausted searches and unallocated references cannot win. Missing THC on a spectral candidate is unavailable, never refitted. Provider replacement allowance remains separate in the shared full canonical frame. Original finite AO/active and encoded/preparation bounds enter each allocation once; earlier AO generation, physical orthonormality/accuracy, omitted sectors, synthesis and QPE validity remain uncertified. Native replay authenticates all candidate histories and actual joint decisions.";

pub(super) fn cache_bounds(spec: &JobSpec) -> Result<Option<(u64, u64)>> {
    if !super::automatic::requested(spec) || policy(spec).is_none() {
        return Ok(None);
    }
    let mut payload = super::automatic::CACHE_PAYLOAD_BYTES;
    let parts = if crate::resource_joint::requested(spec) {
        [crate::resource_joint::cache_payload_bytes(spec)?, 0, 0]
    } else {
        [
            crate::resource_allocation::enclosed::cache_payload(spec)?,
            crate::resource_df_allocation::enclosed::cache_payload(spec)?,
            crate::resource_thc::precision::cache_payload_bytes(spec)?,
        ]
    };
    for bytes in parts {
        payload = payload
            .checked_add(bytes)
            .ok_or_else(|| invalid("family allocation payload overflow"))?;
    }
    let storage = payload
        .checked_mul(65)
        .and_then(|v| v.checked_add(1 << 20))
        .ok_or_else(|| invalid("family allocation decoded storage overflow"))?;
    Ok(Some((payload, storage)))
}

pub(super) fn policy(spec: &JobSpec) -> Option<AllocationPolicy> {
    // Called by automatic planning, whose canonical settings surrogate has no
    // provider. Preserve its already validated enclosure/allocation controls.
    if !crate::resource_active_bound::requested(spec) {
        return None;
    }
    let e = spec.task.encoding.as_ref()?;
    let p = AllocationPolicy {
        requested: [
            e.sf_allocation.is_some(),
            e.df_allocation.is_some(),
            e.thc_allocation.is_some(),
        ],
        joint: e.joint_allocation == Some(true),
    };
    p.requested.iter().any(|&v| v).then_some(p)
}
pub(super) fn method(policy: Option<AllocationPolicy>) -> &'static str {
    if policy.is_some() {
        METHOD
    } else {
        family_history::METHOD
    }
}
pub(super) fn limits(policy: Option<AllocationPolicy>) -> &'static str {
    if policy.is_some() {
        LIMITS
    } else {
        family_history::LIMITS
    }
}
pub(super) fn enabled(p: AllocationPolicy, e: report::Encoding) -> bool {
    match e {
        report::Encoding::SingleFactorization => p.requested[0],
        report::Encoding::DoubleFactorization => p.requested[1],
        report::Encoding::TensorHypercontraction => p.requested[2],
    }
}

pub(super) fn rows(
    ctx: &Ctx,
    result: &CalcResult,
    policy: Option<AllocationPolicy>,
) -> Result<Vec<report::Row>> {
    let r = result
        .resource
        .as_ref()
        .ok_or_else(|| invalid("missing candidate resource"))?;
    if r.encodings.len() > 3 {
        return Err(invalid("too many candidate rows"));
    }
    let mut out = Vec::with_capacity(r.encodings.len());
    for row in &r.encodings {
        ctx.check_cancelled()?;
        let mut record = family_history::row(row)?;
        if let Some(p) = policy {
            record.allocation = Some(if enabled(p, record.encoding) {
                eligibility(ctx, r, row)?
            } else {
                Eligibility::Reference
            });
        }
        out.push(record);
    }
    if let Some(p) = policy {
        check_joint(r, p, &out)?;
    }
    Ok(out)
}

fn eligibility(ctx: &Ctx, r: &ResourceInfo, row: &EncodingInfo) -> Result<Eligibility> {
    let counts = match row.encoding.as_str() {
        "single-factorization" => {
            let a = row
                .sf_enclosed_allocation
                .as_ref()
                .ok_or_else(|| invalid("missing enclosed SF search"))?;
            choose(
                ctx,
                a.selected,
                a.candidates
                    .iter()
                    .map(|c| decision::legacy(&c.outcome, c.counts)),
            )?
        }
        "double-factorization" => {
            let a = r
                .df_enclosed_allocation
                .as_ref()
                .ok_or_else(|| invalid("missing enclosed DF search"))?;
            choose(
                ctx,
                a.selected,
                a.candidates
                    .iter()
                    .map(|c| decision::legacy(&c.outcome, c.counts)),
            )?
        }
        "tensor-hypercontraction" => {
            let Some(Report::Enclosed { history: a }) = &row.thc_allocation else {
                return Err(invalid("missing enclosed THC search"));
            };
            if a.ranks.len() != 1
                || a.settings.rank_window.is_some()
                || a.selected.is_some_and(|(rank, _)| rank != 0)
            {
                return Err(invalid("automatic retained THC must not refit ranks"));
            }
            choose(
                ctx,
                a.selected.map(|(_, c)| c),
                a.ranks[0]
                    .candidates
                    .iter()
                    .map(|c| Ok(decision::thc_counts(c.outcome))),
            )?
        }
        _ => return Err(invalid("unknown allocation row")),
    };
    if let Some(counts) = counts {
        crate::resource_joint::check_row(row, counts)?;
        Ok(Eligibility::Feasible)
    } else {
        Ok(Eligibility::Exhausted)
    }
}

fn choose(
    ctx: &Ctx,
    selected: Option<usize>,
    candidates: impl Iterator<Item = Result<Option<Counts>>>,
) -> Result<Option<Counts>> {
    let mut chosen = None;
    let best = decision::minimum(
        ctx,
        candidates.enumerate().map(|(index, value)| {
            let value = value?;
            if selected == Some(index) {
                chosen = value;
            }
            Ok(value)
        }),
    )?;
    decision::selected(chosen, best)?;
    if selected.is_some() != chosen.is_some() {
        return Err(invalid("allocation selected index is not feasible"));
    }
    Ok(chosen)
}

fn check_joint(r: &ResourceInfo, p: AllocationPolicy, rows: &[report::Row]) -> Result<()> {
    if !p.joint {
        return Ok(());
    }
    let joint = r
        .joint_allocation
        .as_ref()
        .ok_or_else(|| invalid("candidate joint decision missing"))?;
    for (enabled, representation, encoding) in [
        (
            p.requested[0],
            Representation::Single,
            report::Encoding::SingleFactorization,
        ),
        (
            p.requested[1],
            Representation::Double,
            report::Encoding::DoubleFactorization,
        ),
        (
            p.requested[2],
            Representation::Thc,
            report::Encoding::TensorHypercontraction,
        ),
    ] {
        let family = joint
            .families
            .iter()
            .find(|f| f.representation == representation);
        if family.is_some() != enabled {
            return Err(invalid("joint requested family mismatch"));
        }
        if let Some(family) = family {
            let row = rows.iter().find(|r| r.encoding == encoding);
            if (family.unavailable
                && (representation != Representation::Thc
                    || row.is_some()
                    || family.candidate.is_some()
                    || family.rank_index.is_some()))
                || family.counts.is_some()
                    != row.is_some_and(|r| r.allocation == Some(Eligibility::Feasible))
            {
                return Err(invalid("joint family and row eligibility disagree"));
            }
        }
    }
    Ok(())
}
