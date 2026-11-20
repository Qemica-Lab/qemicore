use super::{any_requested, canonical, heterogeneous, request, requested};
use qemicore_common::{QError, Result, schema::job::JobSpec};
use qemicore_resource::factory::optimization as opt;

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.encoding".into(),
        message: message.into(),
    }
}

fn mul(values: &[u64]) -> Result<u64> {
    values.iter().try_fold(1_u64, |a, b| {
        a.checked_mul(*b)
            .ok_or_else(|| invalid("payload size overflow"))
    })
}
fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).filter(|&v| v <= 64 << 20).ok_or_else(|| {
        invalid("complete histories exceed the 64 MiB payload envelope; narrow windows")
    })
}

fn payload(spec: &JobSpec, n: usize) -> Result<u64> {
    let e = spec
        .task
        .encoding
        .as_ref()
        .ok_or_else(|| invalid("missing encoding"))?;
    let factors = n
        .checked_mul(
            n.checked_add(1)
                .ok_or_else(|| invalid("dimension overflow"))?,
        )
        .map(|v| v / 2)
        .ok_or_else(|| invalid("factor count overflow"))?;
    let mut bytes = add(2 << 20, mul(&[n as u64, n as u64, factors as u64, 4096])?)?;
    if let Some(s) = e.sf_allocation {
        let s = crate::resource_allocation::canonical(s)?;
        let hi = s.max_rank.unwrap_or(factors).min(factors);
        let lo = s.min_rank.unwrap_or(1);
        let ranks = hi
            .checked_sub(lo)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| invalid("empty SF window"))?;
        let prep = s.uniform_preparation.map_or(1, |p| {
            u64::from(p.max_root_bits - p.min_root_bits + 1)
                * u64::from(p.max_conditional_bits - p.min_conditional_bits + 1)
        });
        bytes = add(
            bytes,
            mul(&[
                ranks as u64,
                u64::from(s.max_bits.unwrap_or(64) - s.min_bits.unwrap_or(1) + 1),
                prep,
                4096,
            ])?,
        )?;
    }
    if let Some(s) = &e.df_allocation {
        let s = crate::resource_df_allocation::canonical(s.clone())?;
        let prep = s.uniform_preparation.map_or(1, |p| {
            u64::from(p.max_root_bits - p.min_root_bits + 1)
                * u64::from(p.max_conditional_bits - p.min_conditional_bits + 1)
        });
        bytes = add(
            bytes,
            mul(&[
                s.thresholds_ha.len() as u64,
                u64::from(s.max_bits.unwrap_or(64) - s.min_bits.unwrap_or(1) + 1),
                u64::from(s.max_rotation_bits.unwrap_or(64) - s.min_rotation_bits.unwrap_or(3) + 1),
                prep,
                4096,
            ])?,
        )?;
    }
    bytes = add(
        bytes,
        crate::resource_thc::precision::cache_payload_bytes(spec)?,
    )?;
    add(bytes, scenario_payload(spec)?)
}

/// Complete physical histories for three final encoding rows, independent of
/// the source representation or any logical allocation-history envelope.
pub(crate) fn scenario_payload(spec: &JobSpec) -> Result<u64> {
    let mut bytes = 0;
    if let Some(s) = requested(spec).map(canonical).transpose()? {
        bytes = add(
            bytes,
            mul(&[
                3,
                u64::from(s.factories[1] - s.factories[0] + 1),
                u64::from(s.levels[1] - s.levels[0] + 1),
                u64::from((s.distances[1] - s.distances[0]) / 2 + 1),
                1024 + 512 * u64::from(s.levels[1]),
            ])?,
        )?;
    }
    if let Some(s) = heterogeneous::requested(spec) {
        bytes = add(bytes, heterogeneous::payload(s)?)?;
    }
    Ok(bytes)
}

pub(crate) fn cache_payload_bytes(spec: &JobSpec) -> Result<u64> {
    let mol = crate::settings::molecule_of(spec)?;
    let basis =
        qemicore_basis::BasisSet::build(&crate::settings::largest_rung(&spec.method.basis), &mol)?;
    payload(spec, basis.n_functions())
}
pub(crate) fn cache_storage_bytes(spec: &JobSpec) -> Result<u64> {
    cache_payload_bytes(spec)?
        .checked_mul(65)
        .ok_or_else(|| invalid("decoded storage overflow"))
}
pub(crate) fn workspace(spec: &JobSpec, n: usize) -> Result<u64> {
    if !any_requested(spec) {
        return Ok(0);
    }
    let scenarios = scenario_workspace(spec)?;
    payload(spec, n)?
        .checked_mul(130)
        .and_then(|v| v.checked_add(crate::store::audit::REPLAY_WORKSPACE_BYTES))
        .and_then(|v| v.checked_add(scenarios))
        .ok_or_else(|| invalid("workflow workspace overflow"))
}

/// Native search scratch plus retained wire owners for all three rows.
pub(crate) fn scenario_workspace(spec: &JobSpec) -> Result<u64> {
    let common = requested(spec)
        .map(|s| -> Result<u64> {
            let r = request(canonical(s)?, 1, 0);
            Ok(opt::workspace_bytes(r)? + 3 * opt::record::workspace_bytes(r)?)
        })
        .transpose()?
        .unwrap_or(0);
    let heterogeneous = heterogeneous::requested(spec)
        .map(heterogeneous::workspace)
        .transpose()?
        .unwrap_or(0);
    common
        .checked_add(heterogeneous)
        .ok_or_else(|| invalid("workflow workspace overflow"))
}
