//! Actual X2C-factor THC fits, witnesses, source enclosures and rank/width
//! families.
use crate::{resource_thc::allocation as shared, settings::ThcSettings};
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        active_bound::ActiveBoundInfo,
        job::{EncodingSpec, JobSpec, ThcSpec},
        result::EncodingInfo,
        thc_allocation::Spec,
        x2c::resource::{FactorResidual, ResourcePlan, factor},
    },
};
use qemicore_resource::{budget::Projected, encoding::PrecisionSettings, thc};
use qemicore_tensor::dense::Matrix;

pub(in crate::x2c::resource) const CONVENTION: &str =
    "native-sf-x2c-1e-restricted-enclosed-thc-resource/1";
pub(in crate::x2c::resource) const MODEL: &str = "Bare SF-X2C-1e AO finite-input resources with native fitted THC: actual all-electron active comparison plus active-tensor-minus-Hermitian-factor residual. THC fits all original active factors at fixed normal-ordered h, using its own fitted J/K correction and actual restoration, not SF/DF dense-target T-prime. Separate doubly occupied electronic-core and common nuclear-pair constants enter once. SF/DF follow their own controls and optional independent allocations; classical results are unchanged. THC coefficient-only controls carry point diagnostics, not a source-to-THC enclosure. Explicit THC orbital accounting encloses fitting/coefficients/orbitals/normal ordering/restoration once; optional THC-specific flagged preparation then composes outward. Only explicit combined corrections are outward enclosures about finite operator lowest eigenvalues, not ordinary budget sums or classical energies. Ascending rank-search replacement targets are point fit-selection criteria, not total outward allowances or nonlinear global optima. Earlier AO generation, X2C decoupling and recontraction, physical orthonormality, basis, spin-orbit, two-electron picture-change and physical errors, omitted sectors, catalyst initialization, synthesis and QPE validity remain unestimated. THC/joint precision allocation and complete circuit/physical certification remain open. Full native source/fit/control replay is mandatory.";
pub(in crate::x2c::resource) const ALLOCATION_CONVENTION: &str =
    "native-sf-x2c-1e-restricted-enclosed-thc-allocation/1";
pub(in crate::x2c::resource) const ALLOCATION_MODEL: &str = factor::THC_ALLOCATION_MODEL;

// Eight full orbitals bound the active frame: n(n+1)/2 leaves at most.
const MAX_RANK: usize = 36;

pub(in crate::x2c::resource) fn requested(spec: &JobSpec) -> bool {
    spec.task.encoding.as_ref().is_some_and(|e| e.thc.is_some())
}

pub(in crate::x2c::resource) fn allocation_requested(spec: &JobSpec) -> bool {
    spec.task
        .encoding
        .as_ref()
        .is_some_and(|e| e.thc_allocation.is_some())
}

pub(in crate::x2c::resource) fn canonical(
    spec: &JobSpec,
    e: &EncodingSpec,
) -> Result<Option<ThcSpec>> {
    let Some(s) = e.thc else {
        if e.thc_rotation_precision.is_some() || e.thc_preparation_bits.is_some() {
            return Err(invalid(
                "THC orbital/preparation controls require task.encoding.thc",
            ));
        }
        return Ok(None);
    };
    if !crate::resource_active_bound::requested(spec) || !(2..=MAX_RANK).contains(&s.rank) {
        return Err(invalid(
            "X2C THC requires closed-shell restricted enclosed construction and a rank compatible with its at-most-eight-orbital frame (2..36)",
        ));
    }
    if let Some(b) = e.thc_preparation_bits {
        crate::resource_thc::preparation::validate_bits(b)?;
        if e.thc_rotation_precision == Some(false) {
            return Err(invalid(
                "THC preparation requires orbital accounting; do not explicitly disable it",
            ));
        }
    }
    ThcSettings::resolve(s).map(|s| Some(s.canonical()))
}

pub(in crate::x2c::resource) fn canonical_allocation(
    spec: &JobSpec,
    e: &EncodingSpec,
) -> Result<Option<Spec>> {
    let Some(a) = shared::resolve(e)? else {
        return Ok(None);
    };
    if !crate::resource_active_bound::requested(spec)
        || e.thc.is_none()
        || a.rank_window.is_some_and(|[_, max]| max > MAX_RANK)
    {
        return Err(invalid(
            "X2C THC allocation requires a closed-shell restricted enclosed THC fit and ranks at most 36",
        ));
    }
    shared::history_payload(a)?;
    Ok(Some(a))
}

pub(in crate::x2c::resource) fn cache_payload(spec: &JobSpec) -> Result<u64> {
    let Some(e) = spec.task.encoding.as_ref().filter(|e| e.thc.is_some()) else {
        return Ok(0);
    };
    let rank = crate::resource_thc::precision::rank(spec)
        .ok_or_else(|| invalid("missing canonical THC rank"))?;
    crate::resource_thc::precision::payload(
        8,
        rank,
        e.thc_rotation_precision == Some(true),
        e.thc_preparation_bits.is_some() || e.thc_allocation.is_some(),
    )?
    .checked_add(
        e.thc_allocation
            .map(shared::history_payload)
            .transpose()?
            .unwrap_or(0),
    )
    .filter(|&v| v <= 64 << 20)
    .ok_or_else(|| invalid("THC witness/history exceeds the 64 MiB record envelope"))
}

pub(super) fn workspace_bytes(spec: &JobSpec, full: usize) -> Result<u64> {
    let Some(e) = spec.task.encoding.as_ref().filter(|e| e.thc.is_some()) else {
        return Ok(0);
    };
    let s = ThcSettings::resolve(e.thc.expect("filtered THC controls"))?;
    let rank = crate::resource_thc::precision::rank(spec)
        .ok_or_else(|| invalid("missing canonical THC rank"))?;
    let chosen = spec
        .task
        .active_space
        .as_ref()
        .map_or(0, |a| a.orbitals as usize);
    let mut maximum = None;
    // A dimension the fixed rank fits but the rank window does not: the
    // refusal then names the window, not the rank.
    let mut window_only = false;
    // Selectors may determine the dimension only after SCF. Admit every eligible
    // final dimension without changing its rank or pretending a point fit is exact.
    for n in 2..=full {
        if (chosen != 0 && chosen != n) || s.rank < n || s.rank > n * (n + 1) / 2 {
            continue;
        }
        if e.thc_allocation
            .and_then(|a| a.rank_window)
            .is_some_and(|[min, max]| min < n || max > n * (n + 1) / 2)
        {
            window_only = true;
            continue;
        }
        let fit = if let Some(target) = s.replacement_target {
            thc::rank::workspace_bytes(
                n,
                full * full,
                thc::rank::Controls {
                    min_rank: n,
                    max_rank: s.rank,
                    replacement_target: target,
                    fit: s.fit,
                },
            )?
        } else {
            thc::fit_workspace_bytes(n, s.rank, full * full, s.fit)?
        };
        let bound = if e.thc_rotation_precision == Some(true) {
            qemicore_resource::budget::active_subspace::determinants::transformed::factorized::thc::workspace_bytes(n, rank, full * full)?
        } else {
            0
        };
        let prepared = if e.thc_preparation_bits.is_some() || e.thc_allocation.is_some() {
            crate::resource_thc::preparation::enclosure::workspace_bytes()?
        } else {
            0
        };
        let family = e
            .thc_allocation
            .map(|a| shared::enclosed::workspace(n, full * full, s.rank, a, s.fit))
            .transpose()?
            .unwrap_or(0);
        let bytes = fit
            .checked_add(bound)
            .and_then(|v| v.checked_add(prepared))
            .and_then(|v| v.checked_add(family))
            .and_then(|v| {
                v.checked_add(crate::resource_thc::precision::workspace_bytes(spec, n).ok()?)
            })
            .ok_or_else(|| invalid("THC workspace overflow"))?;
        maximum = Some(maximum.unwrap_or(0).max(bytes));
    }
    maximum.ok_or_else(|| {
        if window_only {
            super::invalid(
                "task.encoding.thc_allocation.rank_window",
                "no active dimension that admits the THC rank also admits the rank window; require n <= min and max <= n(n+1)/2",
            )
        } else {
            invalid(
                "no active dimension admits the requested THC rank; require n <= rank <= n(n+1)/2",
            )
        }
    })
}

pub(in crate::x2c::resource) fn append(
    ctx: &Ctx,
    rows: &mut Vec<EncodingInfo>,
    inputs: (&[Matrix<f64>], (&Matrix<f64>, &Matrix<f64>, f64, f64)),
    plan: &ResourcePlan,
    projected: &Projected,
    (active, source): (&ActiveBoundInfo, &FactorResidual),
) -> Result<()> {
    let Some(s) = plan.thc else {
        return Ok(());
    };
    let stage = ctx.stage(if plan.thc_allocation.is_some() {
        "x2c/resource/thc-allocation"
    } else {
        "x2c/resource/thc"
    });
    ctx.check_cancelled()?;
    let row = crate::resource_thc::estimate(
        ctx,
        inputs.0,
        inputs.1,
        plan.precision,
        (
            PrecisionSettings {
                coefficient_bits: plan.coefficient_bits,
                rotation_bits: plan.rotation_bits,
            },
            plan.thc_rotation_precision == Some(true),
            plan.thc_preparation_bits,
            plan.thc_allocation,
        ),
        projected,
        ThcSettings::resolve(s)?,
        // The caller-owned prior of this route: no AO factor source is
        // fabricated, and the binding names the X2C comparison it carries.
        Some(crate::resource_thc::enclosure::Source::Paired(
            crate::resource_precision::enclosure::Prior {
                scalar: active.active_scalar_ha,
                minus: source.combined_minus_ha,
                plus: source.combined_plus_ha,
                method: factor::THC_METHOD,
                model: factor::THC_MODEL,
            },
        )),
    )?;
    drop(stage);
    ctx.check_cancelled()?;
    rows.push(row);
    Ok(())
}

fn invalid(message: &str) -> qemicore_common::QError {
    super::invalid("task.encoding.thc", message)
}
