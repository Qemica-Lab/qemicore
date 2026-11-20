//! Preparation-aware DF jobs share the native exhaustive search and diagnostics.
use super::{
    Ctx, DfAllocationInfo, DfAllocationSpec, EncodingInfo, Energy, Request, Reservation, Result,
    encoding, invalid, rotations,
};
use qemicore_common::schema::{
    df_allocation::DfAllocationPreparation,
    uniform_preparation::{Spec, Window, WindowInfo},
};
use qemicore_resource::encoding::df_allocation::uniform as native;

pub(super) const CONVENTION: &str = "native-df-uniform-allocation/1: exhaustive ordered C41 threshold, coefficient, orbital, root and conditional preparation widths; minimize (Toffolis, logical qubits, steps, retained factors, retained eigenvalues, threshold index, coefficient bits, orbital bits, root bits, conditional bits); inherited bounded factorization + actual factor replacement + fixed-T-prime shift + finite coefficients + finite-root-weighted orbital replacement + uniform preparation + positive remaining QPE; matching explicit-width costs and candidate-specific ideal scalar restoration; active-space/physical errors, catalyst initialization, synthesis, routing and outward-rounded certification are excluded; other encodings and task.precision retain reference controls";

pub(super) fn validate(w: Window) -> Result<()> {
    for (min, max) in [
        (w.min_root_bits, w.max_root_bits),
        (w.min_conditional_bits, w.max_conditional_bits),
    ] {
        if !(3..=64).contains(&min) || !(min..=64).contains(&max) {
            return Err(invalid(
                "uniform_preparation requires ordered inclusive root/conditional windows in 3..=64",
            ));
        }
    }
    Ok(())
}

pub(super) fn controls(s: &DfAllocationSpec, fixed: Energy) -> Result<native::Settings> {
    let w = s
        .uniform_preparation
        .ok_or_else(|| invalid("missing preparation search window"))?;
    validate(w)?;
    Ok(native::Settings {
        allocation: rotations::controls(s, fixed)?,
        min_root_bits: w.min_root_bits,
        max_root_bits: w.max_root_bits,
        min_conditional_bits: w.min_conditional_bits,
        max_conditional_bits: w.max_conditional_bits,
    })
}

pub(super) fn window_info(w: Window) -> WindowInfo {
    WindowInfo {
        min_root_bits: w.min_root_bits,
        max_root_bits: w.max_root_bits,
        min_conditional_bits: w.min_conditional_bits,
        max_conditional_bits: w.max_conditional_bits,
    }
}

pub(super) fn history_bytes(s: &native::Settings) -> Result<u64> {
    let a = &s.allocation;
    u64::try_from(a.thresholds.len())
        .ok()
        .and_then(|v| v.checked_mul(u64::from(a.max_bits - a.min_bits + 1)))
        .and_then(|v| v.checked_mul(u64::from(a.max_rotation_bits - a.min_rotation_bits + 1)))
        .and_then(|v| v.checked_mul(u64::from(s.max_root_bits - s.min_root_bits + 1)))
        .and_then(|v| {
            v.checked_mul(u64::from(
                s.max_conditional_bits - s.min_conditional_bits + 1,
            ))
        })
        .and_then(|v| v.checked_mul(1024))
        .ok_or_else(|| invalid("preparation allocation report history overflow"))
}

pub(super) fn workspace_bytes(n: usize, factors: usize, s: &DfAllocationSpec) -> Result<u64> {
    let s = controls(s, Energy::hartree(0.0))?;
    native::workspace_bytes(n, factors, &s)?
        .checked_add(history_bytes(&s)?)
        .and_then(|v| v.checked_add(crate::resource_uniform::workspace_bytes(factors).ok()?))
        .ok_or_else(|| invalid("preparation allocation workspace overflow"))
}

pub(super) fn apply(
    ctx: &Ctx,
    rows: &mut Vec<EncodingInfo>,
    request: &Request<'_>,
) -> Result<DfAllocationInfo> {
    let scoped = ctx.child("df-preparation-allocation");
    let fixed = crate::resource_allocation::fixed_bound(ctx, &request.projected.budget)?;
    let settings = controls(request.search, fixed)?;
    scoped.memory().check(workspace_bytes(
        request.operators.0.rows(),
        request.vectors.len(),
        request.search,
    )?)?;
    let _report = Reservation::new(&scoped, history_bytes(&settings)?)?;
    let search = native::select(
        &scoped,
        request.operators.0,
        request.operators.1,
        request.vectors,
        &settings,
    )?;
    if let Some(index) = search.selected {
        let c = search.candidates[index];
        let selected_request = Request {
            bits: encoding::PrecisionSettings {
                rotation_bits: c.allocation.rotation_bits,
                ..request.bits
            },
            vectors: request.vectors,
            operators: request.operators,
            projected: request.projected,
            search: request.search,
        };
        let mut row = super::selected_row(
            &scoped,
            &selected_request,
            c.allocation.allocation,
            Some(Spec {
                root_bits: c.angles.root,
                conditional_bits: c.angles.conditional,
            }),
        )?;
        row.model = row.model.replace(super::CONVENTION, CONVENTION);
        if let Some(old) = rows
            .iter_mut()
            .find(|r| r.encoding == "double-factorization")
        {
            *old = row;
        } else {
            rows.push(row);
        }
    }
    let s = &settings.allocation;
    let info = DfAllocationInfo {
        method: native::METHOD.into(),
        target: s.target.as_hartree(),
        fixed_bound: fixed.as_hartree(),
        reference_rank: request.vectors.len(),
        thresholds: s.thresholds.iter().map(|v| v.as_hartree()).collect(),
        min_bits: s.min_bits,
        max_bits: s.max_bits,
        rotation_bits: request.bits.rotation_bits,
        min_rotation_bits: Some(s.min_rotation_bits),
        max_rotation_bits: Some(s.max_rotation_bits),
        uniform_preparation: request.search.uniform_preparation.map(window_info),
        candidates: search
            .candidates
            .iter()
            .map(|c| {
                ctx.check_cancelled()?;
                let mut info = super::candidate_info(&c.allocation.allocation);
                info.rotation_bits = Some(c.allocation.rotation_bits);
                info.rotation_bound = c.allocation.rotation_bound.map(Energy::as_hartree);
                info.uniform_preparation = Some(DfAllocationPreparation {
                    root_bits: c.angles.root,
                    conditional_bits: c.angles.conditional,
                    bound: c.uniform_bound.map(Energy::as_hartree),
                });
                Ok(info)
            })
            .collect::<Result<_>>()?,
        selected: search.selected,
        convention: CONVENTION.into(),
    };
    ctx.check_cancelled()?;
    Ok(info)
}

/// Run after orbital accounting and before optional parallel-factory scenarios.
pub(crate) fn apply_selected(
    ctx: &Ctx,
    rows: &mut [EncodingInfo],
    n: usize,
    info: Option<&DfAllocationInfo>,
) -> Result<()> {
    let Some(info) = info.filter(|a| a.uniform_preparation.is_some()) else {
        return Ok(());
    };
    let Some(c) = info.selected.and_then(|i| info.candidates.get(i)) else {
        return Ok(());
    };
    let p = c
        .uniform_preparation
        .ok_or_else(|| invalid("selected preparation controls missing"))?;
    let row = rows
        .iter_mut()
        .find(|r| r.encoding == "double-factorization")
        .ok_or_else(|| invalid("selected DF row missing"))?;
    if row
        .df_rotation_precision
        .as_ref()
        .map(|r| r.rotation_bound.to_bits())
        != c.rotation_bound.map(f64::to_bits)
    {
        return Err(invalid(
            "selected orbital bound differs from reconstructed DF row",
        ));
    }
    crate::resource_uniform::apply(
        ctx,
        std::slice::from_mut(row),
        n,
        c.qpe_precision
            .ok_or_else(|| invalid("selected QPE allowance missing"))?,
        Spec {
            root_bits: p.root_bits,
            conditional_bits: p.conditional_bits,
        },
    )?;
    let counts = c
        .counts
        .ok_or_else(|| invalid("selected native counts missing"))?;
    if row.uniform_preparation.as_ref().map(|a| a.bound.to_bits()) != p.bound.map(f64::to_bits)
        || row.steps != counts.steps
        || row.toffolis != counts.toffolis
        || row.toffolis_per_step != counts.toffolis_per_step
        || row.logical_qubits != counts.logical_qubits
        || row.preparation_rotation_bits != Some(counts.preparation_rotation_bits)
    {
        return Err(invalid(
            "selected preparation bound or costs differ from native search",
        ));
    }
    row.model.push_str(
        "\nDF preparation-aware algorithmic allocation: this DF row costs the selected candidate. ",
    );
    row.model.push_str(CONVENTION);
    ctx.check_cancelled()
}

pub(crate) fn selected_preparation(
    row: &EncodingInfo,
    info: Option<&DfAllocationInfo>,
) -> Option<(Spec, f64, u32)> {
    if row.encoding != "double-factorization" {
        return None;
    }
    let info = info.filter(|a| a.uniform_preparation.is_some())?;
    let c = info.candidates.get(info.selected?)?;
    let p = c.uniform_preparation?;
    Some((
        Spec {
            root_bits: p.root_bits,
            conditional_bits: p.conditional_bits,
        },
        c.qpe_precision?,
        c.coefficient_bits,
    ))
}
