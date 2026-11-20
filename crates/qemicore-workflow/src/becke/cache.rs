//! Structural freshness of Becke records; not a replay of the input density.
use super::{BeckeBlock, Molecule, Result};
use qemicore_common::schema::{
    job::JobSpec,
    result::{BeckeResult, CalcResult},
};

pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task
        .charges
        .as_deref()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("becke"))
}

pub(crate) fn is_current(hit: &CalcResult, spec: &JobSpec) -> bool {
    // Retained jobs already validate this record and replay the actual density.
    if crate::interaction::requested(spec) {
        return true;
    }
    let block = hit.props.as_ref().and_then(|p| p.becke.as_ref());
    if !requested(spec) {
        return block.is_none();
    }
    let Some(BeckeResult::Computed { data }) = block else {
        return false;
    };
    let Ok(resolved) = crate::settings::resolve(spec) else {
        return false;
    };
    let Ok(mol) = crate::settings::molecule_of(&resolved.spec) else {
        return false;
    };
    data_current(data, &resolved.spec, &mol).unwrap_or(false)
}

pub(crate) fn data_current(data: &BeckeBlock, spec: &JobSpec, mol: &Molecule) -> Result<bool> {
    let grid = crate::settings::resolve_grid(spec.task.charge_grid.as_ref())?;
    let occ = mol.occupation()?;
    let spin = spec.method.method.eq_ignore_ascii_case("UHF")
        || spec.method.method.eq_ignore_ascii_case("ROHF")
        || spec.mol.mult != 1;
    let finite = |v: &[f64]| v.len() == mol.len() && v.iter().all(|v| v.is_finite());
    let close = |a: f64, b: f64| {
        a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-10 * (1. + a.abs().max(b.abs()))
    };
    Ok(data.method == crate::becke::METHOD
        && data.grid == crate::becke::grid_spec(grid)?
        && data.points > 0
        && data.points <= grid.max_points(mol.len())?
        && finite(&data.charges)
        && finite(&data.populations)
        && data
            .charges
            .iter()
            .zip(&data.populations)
            .zip(&mol.atoms)
            .all(|((q, p), a)| q.to_bits() == (f64::from(a.z) - p).to_bits())
        && data.expected_electrons.to_bits() == (occ.total() as f64).to_bits()
        && close(
            qemicore_tensor::reduce::sum(&data.populations),
            data.electrons,
        )
        && data.electron_difference.to_bits()
            == (data.electrons - data.expected_electrons).to_bits()
        && data.spin.is_some() == spin
        && data.integrated_spin.is_some() == spin
        && data.expected_spin.is_some() == spin
        && data
            .expected_spin
            .is_none_or(|s| s.to_bits() == (occ.unpaired() as f64).to_bits())
        && data.spin.as_ref().is_none_or(|s| {
            finite(s)
                && data
                    .integrated_spin
                    .is_some_and(|v| close(qemicore_tensor::reduce::sum(s), v))
        }))
}
