//! Opt-in rotation-aware DF search; legacy allocation remains unchanged.
use super::{
    Ctx, DfAllocationInfo, DfAllocationSpec, EncodingInfo, Energy, Request, Reservation, Result,
    canonical, encoding, invalid,
};
use qemicore_resource::encoding::df_allocation::rotations as native;

pub(super) const CONVENTION: &str = "native-df-rotation-allocation/1: exhaustive explicitly ordered C41 threshold/shared coefficient-width/orbital-width family; minimize (Toffolis, logical qubits, steps, retained factors, retained eigenvalues, threshold index, coefficient bits, rotation bits); fixed inherited bounded factorization + actual reconstructed-factor replacement + fixed-T-prime one-body shift + nested coefficient replacement + finite-root-weighted orbital replacement + remaining QPE allowance; candidate-specific ideal scalar restoration with fixed nuclear/core constants; rotation error included once in the searched allowance and in its selected DF budget; active-space and other inherited physical terms remain outside the searched allowance; uniform preparation, synthesis, physical errors and outward-rounded arithmetic are not certified; resource-level precision and other encodings retain their own controls";

pub(crate) fn requested(s: &DfAllocationSpec) -> bool {
    s.min_rotation_bits.is_some()
        || s.max_rotation_bits.is_some()
        || s.uniform_preparation.is_some()
}

pub(super) fn window(s: &DfAllocationSpec) -> Option<(u32, u32)> {
    requested(s).then_some((
        s.min_rotation_bits.unwrap_or(3),
        s.max_rotation_bits.unwrap_or(64),
    ))
}

pub(super) fn controls(s: &DfAllocationSpec, fixed: Energy) -> Result<native::Settings> {
    let s = canonical(s.clone())?;
    let (min_rotation_bits, max_rotation_bits) =
        window(&s).ok_or_else(|| invalid("missing rotation search window"))?;
    Ok(native::Settings {
        target: s.algorithm_target_ha,
        fixed_bound: fixed,
        thresholds: s.thresholds_ha,
        min_bits: s.min_bits.unwrap_or(1),
        max_bits: s.max_bits.unwrap_or(64),
        min_rotation_bits,
        max_rotation_bits,
    })
}

fn history_bytes(s: &native::Settings) -> Result<u64> {
    u64::try_from(s.thresholds.len())
        .ok()
        .and_then(|n| n.checked_mul(u64::from(s.max_bits - s.min_bits + 1)))
        .and_then(|n| n.checked_mul(u64::from(s.max_rotation_bits - s.min_rotation_bits + 1)))
        .and_then(|n| n.checked_mul(512))
        .ok_or_else(|| invalid("rotation allocation report overflow"))
}

pub(super) fn workspace_bytes(n: usize, factors: usize, s: &DfAllocationSpec) -> Result<u64> {
    let controls = controls(s, Energy::hartree(0.0))?;
    native::workspace_bytes(n, factors, &controls)?
        .checked_add(history_bytes(&controls)?)
        .ok_or_else(|| invalid("rotation allocation workspace overflow"))
}

pub(super) fn apply(
    ctx: &Ctx,
    rows: &mut Vec<EncodingInfo>,
    request: &Request<'_>,
) -> Result<DfAllocationInfo> {
    let scoped = ctx.child("df-rotation-allocation");
    let fixed = crate::resource_allocation::fixed_bound(ctx, &request.projected.budget)?;
    let settings = controls(request.search, fixed)?;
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
                rotation_bits: c.rotation_bits,
                ..request.bits
            },
            vectors: request.vectors,
            operators: request.operators,
            projected: request.projected,
            search: request.search,
        };
        let mut row = super::selected_row(&scoped, &selected_request, c.allocation, None)?;
        row.model = row.model.replace(super::CONVENTION, CONVENTION);
        if let Some(old) = rows
            .iter_mut()
            .find(|e| e.encoding == "double-factorization")
        {
            *old = row;
        } else {
            rows.push(row);
        }
    }
    let info = DfAllocationInfo {
        method: native::METHOD.into(),
        target: settings.target.as_hartree(),
        fixed_bound: fixed.as_hartree(),
        reference_rank: request.vectors.len(),
        thresholds: settings.thresholds.iter().map(|v| v.as_hartree()).collect(),
        min_bits: settings.min_bits,
        max_bits: settings.max_bits,
        rotation_bits: request.bits.rotation_bits,
        min_rotation_bits: Some(settings.min_rotation_bits),
        max_rotation_bits: Some(settings.max_rotation_bits),
        uniform_preparation: None,
        candidates: search
            .candidates
            .iter()
            .map(|c| {
                ctx.check_cancelled()?;
                let mut info = super::candidate_info(&c.allocation);
                info.rotation_bits = Some(c.rotation_bits);
                info.rotation_bound = c.rotation_bound.map(Energy::as_hartree);
                Ok(info)
            })
            .collect::<Result<_>>()?,
        selected: search.selected,
        convention: CONVENTION.into(),
    };
    ctx.check_cancelled()?;
    Ok(info)
}
