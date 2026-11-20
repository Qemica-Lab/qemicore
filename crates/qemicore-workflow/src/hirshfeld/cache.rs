//! Ordinary structural freshness; retained jobs keep full native replay.
use qemicore_common::schema::{job::JobSpec, result::CalcResult};

pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task.charges.as_deref().is_some_and(|s| {
        matches!(
            crate::settings::ChargeScheme::parse(s),
            Ok(crate::settings::ChargeScheme::Hirshfeld | crate::settings::ChargeScheme::Cm5)
        )
    })
}

pub(crate) fn is_current(hit: &CalcResult, spec: &JobSpec) -> bool {
    if crate::interaction::requested(spec) {
        return true;
    }
    let value = hit.props.as_ref().and_then(|p| p.hirshfeld.as_ref());
    let requested = spec.task.charges.as_deref().and_then(|s| {
        match crate::settings::ChargeScheme::parse(s).ok()? {
            crate::settings::ChargeScheme::Hirshfeld => Some("hirshfeld"),
            crate::settings::ChargeScheme::Cm5 => Some("cm5"),
            _ => None,
        }
    });
    match (requested, value) {
        (None, None) => true,
        (Some(scheme), Some(p)) => {
            let Ok(mol) = crate::settings::molecule_of(spec) else {
                return false;
            };
            let Ok(resolved) = crate::settings::resolve(spec) else {
                return false;
            };
            let grid = resolved.charge_grid.or(resolved.grid).unwrap_or_default();
            p.scheme == scheme
                && p.charges.len() == mol.len()
                && p.charges.iter().all(|v| v.is_finite())
                && p.electrons.is_finite()
                && p.promolecule_electrons.is_finite()
                && p.points > 0
                && grid.max_points(mol.len()).is_ok_and(|n| p.points <= n)
                && match (&p.cm5, scheme) {
                    (None, "hirshfeld") => true,
                    (Some(values), "cm5") => {
                        values.len() == mol.len() && values.iter().all(|v| v.is_finite())
                    }
                    _ => false,
                }
        }
        // An absent optional scientific diagnostic is not a reusable partition.
        _ => false,
    }
}
