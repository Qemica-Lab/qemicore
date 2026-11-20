//! Complete original-source paired THC rank/width families.
use crate::{resource_thc::allocation as shared, settings::ThcSettings};
use qemicore_common::{
    Result,
    schema::{
        job::{EncodingSpec, JobSpec},
        thc_allocation::Spec,
    },
};

pub(in crate::ecp::resource) const CONVENTION: &str =
    "native-paired-restricted-enclosed-thc-allocation/1";
pub(in crate::ecp::resource) const MODEL: &str =
    qemicore_common::schema::thc_allocation::enclosed::PAIRED_MODEL;

pub(in crate::ecp::resource) fn requested(s: &JobSpec) -> bool {
    s.task
        .encoding
        .as_ref()
        .is_some_and(|e| e.thc_allocation.is_some())
}
pub(in crate::ecp::resource) fn canonical(s: &JobSpec, e: &EncodingSpec) -> Result<Option<Spec>> {
    let Some(a) = shared::resolve(e)? else {
        return Ok(None);
    };
    if !crate::resource_active_bound::requested(s)
        || e.thc.is_none()
        || a.rank_window.is_some_and(|[_, max]| max > 36)
    {
        return Err(super::invalid(
            "paired THC allocation requires a restricted enclosed THC fit and ranks at most 36",
        ));
    }
    shared::history_payload(a)?;
    Ok(Some(a))
}
pub(super) fn payload(s: Option<Spec>) -> Result<u64> {
    s.map(shared::history_payload)
        .transpose()
        .map(|v| v.unwrap_or(0))
}
pub(super) fn workspace(
    n: usize,
    factors: usize,
    fit: ThcSettings,
    s: Option<Spec>,
) -> Result<u64> {
    s.map(|s| shared::enclosed::workspace(n, factors, fit.rank, s, fit.fit))
        .transpose()
        .map(|v| v.unwrap_or(0))
}
