//! Shared fitted-charge invariants, not a substitute for native cache replay.
use qemicore_common::schema::{
    job::JobSpec,
    result::{CalcResult, EspBlock},
};
use qemicore_mol::Molecule;
use qemicore_props::esp::Scheme;

pub(crate) fn valid_esp(value: &EspBlock, scheme: &str, mol: &Molecule) -> bool {
    value.scheme == scheme
        && value.charges.len() == mol.len()
        && value.charges.iter().all(|v| v.is_finite())
        && value.points > mol.len()
        && value.points <= (1 << 20)
        && [value.rms, value.relative_rms]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
        && value.conditioning.is_finite()
        && value.conditioning >= 1.0
        && value.dipole_au.iter().all(|v| v.is_finite())
        && (qemicore_tensor::reduce::sum(&value.charges) - f64::from(mol.charge)).abs()
            <= 1e-9 * (1.0 + f64::from(mol.charge).abs())
}

pub(crate) fn is_current(hit: &CalcResult, spec: &JobSpec) -> bool {
    if crate::interaction::requested(spec) {
        // Retained fits, including typed scientific failures, retain their
        // stronger source/density-bound native replay and validation.
        return true;
    }
    let requested = spec
        .task
        .charges
        .as_deref()
        .and_then(|s| Scheme::parse(s).ok());
    let value = hit.props.as_ref().and_then(|props| props.esp.as_ref());
    match (requested, value) {
        (None, None) => true,
        (Some(scheme), Some(value)) => crate::settings::molecule_of(spec)
            .is_ok_and(|mol| valid_esp(value, scheme.name(), &mol)),
        // Ordinary scientific failure is optional output, not evidence of a
        // currently valid fit. A missing requested fit must be recomputed.
        _ => false,
    }
}
