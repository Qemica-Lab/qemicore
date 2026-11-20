//! A complete fresh primary reference and isotope spectrum precede every hit.
use super::{Ctx, JobSpec, Reference, Result, frequency_response, invalid, requested, wire_bytes};
use qemicore_common::schema::result::CalcResult;
use qemicore_tensor::workspace::Reservation;

pub(crate) fn is_current(ctx: &Ctx, spec: &JobSpec, result: &CalcResult) -> Result<bool> {
    let stored = result
        .freq_analytic
        .as_ref()
        .and_then(|f| f.isotope_spectrum.as_ref());
    if !requested(spec) {
        return Ok(stored.is_none()
            && result
                .freq_analytic
                .as_ref()
                .is_none_or(|f| f.isotope_raman.is_none() && f.isotope_thermo.is_none()));
    }
    let (Some(stored), Some(parent)) = (stored, result.freq_analytic.as_ref()) else {
        return Ok(false);
    };
    ctx.check_cancelled()?;
    let mol = crate::settings::molecule_of(spec)?;
    let basis = qemicore_basis::BasisSet::build(&spec.method.basis, &mol)?;
    let primary = 8 * (basis.n_functions() as u64).pow(4)
        + frequency_response::workspace_bytes(spec, basis.n_functions(), mol.len())?;
    let peak = primary
        .checked_add(super::memory::execution_bytes(spec, &mol)?)
        .ok_or_else(|| invalid("isotope spectrum replay workspace overflow"))?;
    let child = ctx
        .reserve_memory(peak)?
        .child("isotope-spectrum-cache-replay");
    let _output = Reservation::new(
        &child,
        frequency_response::RETAINED_BYTES + wire_bytes(spec)?,
    )?;
    let reference = Reference::new(&child, spec, &mol, &basis)?;
    let (fresh, _) = frequency_response::run(&child, spec, &mol, &basis, &reference)?;
    let expected = fresh
        .isotope_spectrum
        .as_ref()
        .ok_or_else(|| invalid("missing fresh isotope spectrum"))?;
    // Fresh parent derivatives/modes are required, not merely an algebraic
    // reconstruction from potentially tampered cached derivatives. Ordinary
    // frequency guards separately check its remaining scalar/spectroscopy fields.
    let same = same_json(stored, expected)?
        && same_json(&fresh.isotope_thermo, &parent.isotope_thermo)?
        && same_json(&fresh.isotope_raman, &parent.isotope_raman)?
        && fresh.reference_energy_hartree.to_bits() == parent.reference_energy_hartree.to_bits()
        && fresh.reference_energy_hartree.to_bits() == result.energy.total.to_bits()
        && fresh.reference_iterations == parent.reference_iterations
        && same_json(
            &fresh.gradient_hartree_per_bohr,
            &parent.gradient_hartree_per_bohr,
        )?
        && same_json(
            &fresh.hessian_hartree_per_bohr2,
            &parent.hessian_hartree_per_bohr2,
        )?
        && same_json(&fresh.normal_modes, &parent.normal_modes)?;
    ctx.check_cancelled()?;
    Ok(same)
}

fn same_json<T: serde::Serialize>(a: &T, b: &T) -> Result<bool> {
    let encode = |value: &T| serde_json::to_vec(value).map_err(|e| invalid(&e.to_string()));
    Ok(encode(a)? == encode(b)?)
}
