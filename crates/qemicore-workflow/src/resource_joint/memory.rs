use super::{invalid, requested};
use qemicore_common::{Result, schema::job::JobSpec};

const LIMIT: u64 = 64 << 20;

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).filter(|&v|v<=LIMIT).ok_or_else(||invalid("joint histories and witnesses exceed the 64 MiB payload envelope; narrow explicit windows"))
}
fn count(values: &[u64]) -> Result<u64> {
    values.iter().try_fold(1_u64, |a, &b| {
        a.checked_mul(b)
            .ok_or_else(|| invalid("joint candidate count overflow"))
    })
}
fn factors(n: usize) -> Result<usize> {
    n.checked_add(1)
        .and_then(|v| v.checked_mul(n))
        .map(|v| v / 2)
        .ok_or_else(|| invalid("factor planning overflow"))
}

fn payload(spec: &JobSpec, n: usize) -> Result<u64> {
    let e = spec
        .task
        .encoding
        .as_ref()
        .ok_or_else(|| invalid("missing joint controls"))?;
    super::validate(e)?;
    if crate::resource_active_bound::requested(spec) {
        return enclosed_payload(spec);
    }
    let factors = factors(n)?;
    let mut bytes = add(2 << 20, count(&[n as u64, n as u64, factors as u64, 4096])?)?;
    if let Some(s) = e.sf_allocation {
        let s = crate::resource_allocation::canonical(s)?;
        let p = s
            .uniform_preparation
            .ok_or_else(|| invalid("missing SF preparation windows"))?;
        let lo = s.min_rank.unwrap_or(1);
        let hi = s.max_rank.unwrap_or(factors).min(factors);
        let ranks = hi
            .checked_sub(lo)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| invalid("empty SF rank interval"))?;
        bytes = add(
            bytes,
            count(&[
                ranks as u64,
                u64::from(s.max_bits.unwrap_or(64) - s.min_bits.unwrap_or(1) + 1),
                u64::from(p.max_root_bits - p.min_root_bits + 1),
                u64::from(p.max_conditional_bits - p.min_conditional_bits + 1),
                4096,
            ])?,
        )?;
    }
    if let Some(s) = &e.df_allocation {
        let s = crate::resource_df_allocation::canonical(s.clone())?;
        let p = s
            .uniform_preparation
            .ok_or_else(|| invalid("missing DF preparation windows"))?;
        bytes = add(
            bytes,
            count(&[
                s.thresholds_ha.len() as u64,
                u64::from(s.max_bits.unwrap_or(64) - s.min_bits.unwrap_or(1) + 1),
                u64::from(s.max_rotation_bits.unwrap_or(64) - s.min_rotation_bits.unwrap_or(3) + 1),
                u64::from(p.max_root_bits - p.min_root_bits + 1),
                u64::from(p.max_conditional_bits - p.min_conditional_bits + 1),
                4096,
            ])?,
        )?;
    }
    // Includes fixed/rank-family histories and actual finite THC witnesses,
    // even if THC is an unallocated reference outside the declared union.
    add(
        bytes,
        crate::resource_thc::precision::cache_payload_bytes(spec)?,
    )
}

pub(crate) fn cache_payload_bytes(spec: &JobSpec) -> Result<u64> {
    if !requested(spec) {
        return Ok(0);
    }
    let mol = crate::settings::molecule_of(spec)?;
    let basis =
        qemicore_basis::BasisSet::build(&crate::settings::largest_rung(&spec.method.basis), &mol)?;
    payload(spec, basis.n_functions())
}

fn enclosed_payload(spec: &JobSpec) -> Result<u64> {
    let mut bytes = add(crate::resource_active_bound::CACHE_PAYLOAD, 4096)?;
    for extra in [
        crate::resource_allocation::enclosed::cache_payload(spec)?,
        crate::resource_df_allocation::enclosed::cache_payload(spec)?,
        crate::resource_thc::precision::cache_payload_bytes(spec)?,
    ] {
        bytes = add(bytes, extra)?;
    }
    Ok(bytes)
}
pub(crate) fn cache_storage_bytes(spec: &JobSpec) -> Result<u64> {
    cache_payload_bytes(spec)?
        .checked_mul(65)
        .ok_or_else(|| invalid("joint decoded storage overflow"))
}

pub(crate) fn workspace_bytes(resolved: &crate::settings::Resolved, n: usize) -> Result<u64> {
    if !resolved
        .encoding
        .as_ref()
        .is_some_and(|e| e.joint_allocation)
    {
        return Ok(0);
    }
    workspace_spec(&resolved.spec, n)
}

pub(crate) fn workspace_spec(spec: &JobSpec, n: usize) -> Result<u64> {
    if !requested(spec) {
        return Ok(0);
    }
    let bytes = payload(spec, n)?;
    // Both exact comparison owners, comparison buffers, finalized decision,
    // and simultaneous shared source copies for ordinary/retained adapters.
    let source = super::sources::bytes(n, factors(n)?)?;
    bytes
        .checked_mul(130)
        .and_then(|v| v.checked_add(crate::store::audit::REPLAY_WORKSPACE_BYTES))
        .and_then(|v| v.checked_add(source.checked_mul(3)?))
        .and_then(|v| v.checked_add(4096))
        .ok_or_else(|| invalid("joint workflow workspace overflow"))
}
