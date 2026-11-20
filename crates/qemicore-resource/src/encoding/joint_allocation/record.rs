//! Exact owned wire copies and full native joint replay. Copies are not source
//! authentication; replay uses trusted settings and sources, not record controls.
//! Caller-created clones, decoded records and serialization buffers are additional.
use qemicore_common::{Result, ctx::Ctx, schema::joint_allocation as wire};
use qemicore_tensor::dense::Matrix;

use super::{Selection, Settings, df, invalid, sf, thc};
use crate::encoding::thc::allocation::record as thc_record;

mod compare;
mod conversion;

/// Immutable record and exact parent-funded owners, including small histories.
#[derive(Debug)]
pub struct Owned {
    info: wire::Info,
    _storage: Ctx,
    _thc_storage: Option<Ctx>,
}

impl Owned {
    /// Borrow for reporting/serialization; caller-created clones need admission.
    pub fn get(&self) -> &wire::Info {
        &self.info
    }
}

/// Wire-copy envelope beyond the already retained native result.
/// # Errors
/// Refuses invalid native controls/shapes or checked size/address-space overflow.
pub fn workspace_bytes(n: usize, factors: usize, s: &Settings) -> Result<u64> {
    super::workspace_bytes(n, factors, s)?;
    let (base, thc) = sizes(n, factors, s.single, s.double.as_ref(), s.thc)?;
    total(base, thc)
}

/// Copy the complete native decision without refitting or rebuilding candidates.
/// Checks shape and lengths, not scientific validity of mutable native fields;
/// use [`replay`] against trusted sources to validate imported or modified data.
/// # Errors
/// Refuses malformed controls/history shapes, memory exhaustion and cancellation.
pub fn copy(ctx: &Ctx, s: &Selection<'_>) -> Result<Owned> {
    ctx.check_cancelled()?;
    let (base, thc_bytes) = sizes(
        s.orbitals,
        s.reference_rank,
        s.single.as_ref().map(|a| a.settings),
        s.double.as_ref().map(|a| &a.settings),
        s.thc.as_ref().map(|a| a.settings),
    )?;
    check_shape(s)?;
    ctx.memory().check(total(base, thc_bytes)?)?;
    let storage = ctx.reserve_memory(base)?;
    let single = s
        .single
        .as_ref()
        .map(|a| conversion::single(ctx, a))
        .transpose()?;
    let double = s
        .double
        .as_ref()
        .map(|a| conversion::double(ctx, a))
        .transpose()?;
    let (thc, thc_storage) = if let Some(a) = &s.thc {
        let (info, owner) = thc_record::copy_family(ctx, s.reference_rank, a)?.into_parts();
        (Some(info), Some(owner))
    } else {
        (None, None)
    };
    let info = wire::Info {
        method: super::METHOD.into(),
        orbitals: s.orbitals,
        reference_rank: s.reference_rank,
        target: s.target.as_hartree(),
        fixed_bound: s.fixed_bound.as_hartree(),
        single,
        double,
        thc,
        selected: s.selected.map(conversion::representation),
    };
    stage(ctx, "joint-allocation-record-publish")?;
    Ok(Owned {
        info,
        _storage: storage,
        _thc_storage: thc_storage,
    })
}

/// Recompute every enabled native family and compare every recorded field.
/// Additional peak is [`super::workspace_bytes`]; the decoded record is borrowed.
/// THC fits are recomputed once per declared rank, not once per comparison.
/// This is not permission to refit a retained SCF provider or a full fit witness.
/// # Errors
/// Propagates native scientific, memory and cancellation failures. Record
/// mismatch is false; neither mismatch nor error authorizes accepting a cache.
pub fn replay(
    ctx: &Ctx,
    h: &Matrix<f64>,
    corrected: &Matrix<f64>,
    factors: &[Matrix<f64>],
    settings: &Settings,
    record: &wire::Info,
) -> Result<bool> {
    ctx.check_cancelled()?;
    super::workspace_bytes(h.rows(), factors.len(), settings)?;
    if record.method != super::METHOD
        || record.orbitals != h.rows()
        || record.reference_rank != factors.len()
        || !compare::header(ctx, settings, record)?
    {
        return Ok(false);
    }
    let expected = super::select(ctx, h, corrected, factors, settings)?;
    compare::matches(ctx, &expected, record)
}

fn total(base: u64, thc: u64) -> Result<u64> {
    base.checked_add(thc)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("joint record size overflow"))
}

fn sizes(
    n: usize,
    factors: usize,
    single: Option<sf::Settings>,
    double: Option<&df::Settings>,
    thc: Option<thc::Settings>,
) -> Result<(u64, u64)> {
    if single.is_none() && double.is_none() && thc.is_none() {
        return Err(invalid("joint record requires an enabled family"));
    }
    let mut base = 4096_u64;
    if let Some(s) = single {
        sf::workspace_bytes(n, factors, s)?;
        base = total(base, sf::history_bytes(s)?)?;
    }
    if let Some(s) = double {
        df::workspace_bytes(n, factors, s)?;
        base = total(base, df::history_bytes(s)?)?;
        let thresholds = u64::try_from(s.allocation.thresholds.len())
            .ok()
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| invalid("joint threshold record overflow"))?;
        base = total(base, thresholds)?;
    }
    let thc = thc
        .map(|s| thc_record::family_bytes(n, factors, s))
        .transpose()?
        .unwrap_or(0);
    total(base, thc)?;
    Ok((base, thc))
}

fn check_shape(s: &Selection<'_>) -> Result<()> {
    let common = (
        s.target.as_hartree().to_bits(),
        s.fixed_bound.as_hartree().to_bits(),
    );
    let equal = |target: qemicore_common::units::Energy, fixed: qemicore_common::units::Energy| {
        (target.as_hartree().to_bits(), fixed.as_hartree().to_bits()) == common
    };
    if let Some(a) = &s.single
        && (!equal(
            a.settings.allocation.target,
            a.settings.allocation.fixed_bound,
        ) || u64::try_from(a.candidates.len()).ok()
            != Some(sf::history_bytes(a.settings)? / 512))
    {
        return Err(invalid("joint SF history differs from its controls"));
    }
    if let Some(a) = &s.double
        && (!equal(
            a.settings.allocation.target,
            a.settings.allocation.fixed_bound,
        ) || u64::try_from(a.candidates.len()).ok()
            != Some(df::history_bytes(&a.settings)? / 512))
    {
        return Err(invalid("joint DF history differs from its controls"));
    }
    if let Some(a) = &s.thc
        && (!equal(a.settings.widths.target, a.settings.widths.fixed_bound)
            || a.ranks.first().map(|r| r.allocation.layout.orbitals()) != Some(s.orbitals))
    {
        return Err(invalid("joint THC history differs from its controls"));
    }
    Ok(())
}

fn stage(ctx: &Ctx, name: &str) -> Result<()> {
    ctx.child(name).progress(None, None, None);
    ctx.check_cancelled()
}
