//! Fund live primary/reference work, native output, wire buffers and bounded cache input.
use super::{Ctx, JobSpec, Molecule, Result, invalid, native_quote, requested};

pub(super) fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("isotope spectrum workspace overflow"))
}

pub(crate) fn cache_payload_bytes(spec: &JobSpec) -> Result<u64> {
    let Some(request) = &spec.engine.isotope_spectrum else {
        return Ok(0);
    };
    let mol = crate::settings::molecule_of(spec)?;
    let quote = native_quote(&mol, request)?;
    let n = 3 * mol.len() as u64;
    // Complete typed mode matrices, component labels/arrays, source records and
    // scientific number spelling. The fixed part includes the ordinary result.
    let ir = add(8 << 20, quote.isotopologues as u64 * (16_384 + 128 * n * n))?;
    let ir = add(ir, super::thermo::payload_bytes(&mol, request)?)?;
    if request.raman.is_none() {
        return Ok(ir);
    }
    // Raw displaced coordinates/tensors/metadata plus complete component and
    // weighted channel arrays. Retain the unchanged IR-only envelope on omission.
    add(
        ir,
        add(
            4 << 20,
            4096 * n * n + quote.isotopologues as u64 * (4096 + 4096 * n),
        )?,
    )
}

pub(crate) fn cache_storage_bytes(spec: &JobSpec) -> Result<u64> {
    let payload = cache_payload_bytes(spec)?;
    if payload == 0 {
        return Ok(0);
    }
    // Match the existing bounded rotor/RESP decoder envelope: hostile short
    // numeric tokens and empty nested arrays can expand substantially in typed
    // vectors before scientific shape validation. Fund input plus 64x decoded
    // storage, not just the compact valid spectrum's expected representation.
    let decoded = payload
        .checked_mul(65)
        .ok_or_else(|| invalid("isotope cache storage overflow"))?;
    add(decoded, 1 << 20)
}

pub(crate) fn wire_bytes(spec: &JobSpec) -> Result<u64> {
    // Fresh typed output and both serialized scientific comparison buffers.
    // Compact typed vectors use substantially less than the conservative JSON cap.
    let payload = cache_payload_bytes(spec)?;
    add(payload, payload)
}

pub(super) fn execution_bytes(spec: &JobSpec, mol: &Molecule) -> Result<u64> {
    let Some(request) = &spec.engine.isotope_spectrum else {
        return Ok(0);
    };
    let ir = add(
        native_quote(mol, request)?.required_bytes,
        wire_bytes(spec)?,
    )?;
    let ir = add(ir, super::thermo::workspace_bytes(spec, mol, request)?)?;
    if request.raman.is_none() {
        return Ok(ir);
    }
    let native = qemicore_opt::isotope_spectra::raman::quote_request(
        &mol.atoms.iter().map(|a| a.z).collect::<Vec<_>>(),
        super::native_settings(request),
    )?
    .required_bytes;
    let response = if crate::frequency_response::kohn_sham(spec) {
        let basis = qemicore_basis::BasisSet::build(&spec.method.basis, mol)?;
        add(
            crate::infrared_response::ks_workspace_bytes(spec, basis.n_functions(), mol.len())?,
            64 << 20,
        )?
    } else {
        64 << 20
    };
    // The live primary/Hessian and isotope source are already funded separately.
    // Sum rather than overlap new native output and serial displaced response work.
    add(ir, add(native, response)?)
}

pub(crate) fn add_workspace(spec: &JobSpec, mol: &Molecule, base: u64) -> Result<u64> {
    if !requested(spec) {
        return Ok(base);
    }
    add(
        add(base, execution_bytes(spec, mol)?)?,
        cache_storage_bytes(spec)?,
    )
}

pub(crate) fn admit(ctx: &Ctx, spec: &JobSpec) -> Result<()> {
    if requested(spec) {
        ctx.check_cancelled()?;
        let plan = crate::plan_with_ctx(ctx, spec)?;
        ctx.memory().check(plan.memory.required_bytes)?;
    }
    Ok(())
}
