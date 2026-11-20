//! Explicit frozen-core properties; ordinary all-electron diagnostics stay absent.
//!
//! Shared by both ECP models: the LANL2DZ pairs and the def2 pairs
//! ([`super::general`]), one rank per job on the job's one reference.
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        ecp::{EcpDipole, EcpHexadecapole, EcpOctupole, EcpQuadrupole},
        job::JobSpec,
        result::CalcResult,
    },
};
use qemicore_props::ecp;
use qemicore_tensor::dense::Matrix;

pub(crate) const OMISSION: &str = "ECP electric moments use valence density and effective point ions with frozen spherical cores. Core polarization, reconstructed core density, effective property-operator corrections, spin-orbit effects and physical property errors are not included; the energy budget does not bound these moments.";

const FIELD_RELAXED: &str = "ECP octupole and hexadecapole jobs publish expectation values of the converged valence density; a field-relaxed moment or field-gradient response is not implemented";

/// The explicit moment requests. Each publishes its own rank and no other.
pub(crate) const MOMENTS: [&str; 4] = ["dipole", "quadrupole", "octupole", "hexadecapole"];

fn requested(spec: &JobSpec) -> bool {
    MOMENTS.contains(&spec.task.prop.as_str())
}

/// The two ranks above the quadrupole, evaluated one rank per job.
fn higher(spec: &JobSpec) -> bool {
    matches!(spec.task.prop.as_str(), "octupole" | "hexadecapole")
}

/// What the capabilities document says about the two higher ranks.
pub(crate) fn higher_capabilities() -> serde_json::Value {
    serde_json::json!({
        "requests": ["task.prop = octupole", "task.prop = hexadecapole"],
        "results": ["ecp.octupole", "ecp.hexadecapole"],
        "published": "the requested rank only",
        "methods": super::METHODS,
        "convention": ecp::CONVENTION,
        "tensors": "Buckingham traceless octupole and hexadecapole, the ordinary props.octupole and props.hexadecapole definitions",
        "units": ["e Bohr^3", "Debye angstrom^2", "e Bohr^4", "Debye angstrom^3"],
        "model": "valence pseudo-density plus effective point ions of charge Z minus the replaced core; not an all-electron moment",
        "origin": "physical nuclear charge centre",
        "origin_dependence": "origin-dependent unless every lower moment of the model vanishes",
        "core_density": false,
        "core_polarization": false,
        "property_operator_correction": false,
        "field_relaxed": false,
        "field_relaxed_refusal": "engine.response and engine.field are refused by name on these jobs",
        "exports": false,
        "stability_analysis": false,
        "additional_scf": false,
        "physical_accuracy_certified": false,
        "uncertainty_omission": OMISSION
    })
}

/// Refuse the field-relaxed variant of a higher moment by its own name: the
/// published tensor is an expectation value of the converged valence density.
/// Both controls that would ask for it are named, the response route and the
/// finite-field step.
pub(super) fn validate(spec: &JobSpec) -> Result<()> {
    if !["octupole", "hexadecapole"]
        .iter()
        .any(|p| spec.task.prop.eq_ignore_ascii_case(p))
    {
        return Ok(());
    }
    for (field, set) in [
        ("engine.response", spec.engine.response.is_some()),
        ("engine.field", spec.engine.field.is_some()),
    ] {
        if set {
            return Err(super::invalid(field, FIELD_RELAXED));
        }
    }
    Ok(())
}

fn density_bytes(pair: &PairedBasis) -> u64 {
    // Paired workflow already enforces <=32 AOs before this quote.
    8 * (pair.basis().n_functions() as u64).pow(2) + 512
}

pub(super) fn workspace_bytes(ctx: &Ctx, spec: &JobSpec, pair: &PairedBasis) -> Result<u64> {
    if requested(spec) {
        Ok(ecp::workspace_bytes(ctx, pair)? + density_bytes(pair))
    } else {
        // The other explicit property: the valence response, zero unless asked.
        super::polarizability::workspace_bytes(ctx, spec, pair)
    }
}

pub(super) fn record(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    result: &mut CalcResult,
    density: impl FnOnce() -> Matrix<f64>,
) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    let work = ctx.reserve_memory(workspace_bytes(ctx, spec, pair)?)?;
    let _density = work.reserve_memory(density_bytes(pair))?;
    let density = density();
    if higher(spec) {
        record_higher(&work, spec, pair, result, &density)?;
        result.unc.omitted.push(OMISSION.into());
        return work.check_cancelled();
    }
    let moments = ecp::moments(&work, pair, &density)?;
    let output = result.ecp.as_mut().expect("recorded ECP reference");
    if spec.task.prop == "dipole" {
        let d = moments.dipole;
        output.dipole = Some(EcpDipole {
            convention: ecp::CONVENTION.into(),
            au: d.au,
            debye: d.debye(),
            magnitude_debye: d.magnitude_debye(),
            origin_bohr: d.origin,
            electron_count: moments.electron_count,
        });
    } else {
        let q = moments.quadrupole;
        output.quadrupole = Some(EcpQuadrupole {
            convention: ecp::CONVENTION.into(),
            traceless_au: q.traceless_au,
            debye_angstrom: q.debye_angstrom(),
            origin_bohr: q.origin,
            electron_count: moments.electron_count,
        });
    }
    result.unc.omitted.push(OMISSION.into());
    work.check_cancelled()
}

/// Third or fourth moment of the valence model: explicit valence electrons in
/// pseudo-orbitals plus effective point ions. The block says what is absent.
fn record_higher(
    work: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    result: &mut CalcResult,
    density: &Matrix<f64>,
) -> Result<()> {
    let output = result.ecp.as_mut().expect("recorded ECP reference");
    let replaced_core_electrons = pair.removed_core_electrons();
    if spec.task.prop == "octupole" {
        let got = ecp::octupole(work, pair, density)?;
        output.octupole = Some(EcpOctupole {
            convention: ecp::CONVENTION.into(),
            traceless_au: got.octupole.traceless_au,
            debye_angstrom_squared: got.octupole.debye_angstrom_squared(),
            origin_bohr: got.octupole.origin,
            electron_count: got.electron_count,
            replaced_core_electrons,
            core_density: false,
            property_operator_correction: false,
        });
    } else {
        let got = ecp::hexadecapole(work, pair, density)?;
        output.hexadecapole = Some(EcpHexadecapole {
            convention: ecp::CONVENTION.into(),
            traceless_au: got.hexadecapole.traceless_au,
            debye_angstrom_cubed: got.hexadecapole.debye_angstrom_cubed(),
            origin_bohr: got.hexadecapole.origin,
            electron_count: got.electron_count,
            replaced_core_electrons,
            core_density: false,
            property_operator_correction: false,
        });
    }
    Ok(())
}
