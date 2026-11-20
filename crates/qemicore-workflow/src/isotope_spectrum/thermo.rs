//! Standalone ordinary-job composition of complete native isotope thermochemistry.
use super::{Ctx, IsotopeSpectrumSpec, JobSpec, Molecule, Result, invalid, native_settings};
use isotope_spectra::thermo as native;
use qemicore_common::schema::isotope::spectrum::thermo::{IsotopeThermoBlock, IsotopeThermoSpec};
use qemicore_opt::{isotope_species, isotope_spectra, proper_symmetry};

mod wire;

pub(crate) const METHOD: &str = "native-shared-reference-isotope-thermochemistry/1";
pub(crate) const NOTE: &str = "Fixed independent-site isotope composition on the unchanged ordinary analytic HF/KS reference. Complete proper-action species, actual assignment stabilizers/masses and native RRHO/quasi-RRHO corrections; ideal species mixing entropy is counted once. Every raw correction, mass, low-frequency warning and numerical local-model check is retained. Thermal conditions and empirical scaling follow engine.thermo; nonpositive modes are excluded by the native convention. No extra SCF, mean masses/frequencies, probability renormalization, isotope-exchange equilibrium, nuclear-spin weights, internal-rotor replacement, stationarity, full-Hamiltonian or physical-accuracy certificate. Electronic energy is separate and primary-reference thermochemistry is unchanged.";

pub(super) fn canonical(mut r: IsotopeThermoSpec) -> IsotopeThermoSpec {
    for value in [
        &mut r.hessian_relative_tolerance,
        &mut r.frequency_tolerance_cm1,
        &mut r.inertia_relative_tolerance,
        &mut r.energy_tolerance_hartree,
        &mut r.entropy_tolerance_hartree_per_kelvin,
    ] {
        if *value == 0. {
            *value = 0.;
        }
    }
    r
}

fn group_settings(r: IsotopeThermoSpec) -> proper_symmetry::Settings {
    proper_symmetry::Settings {
        rms_tolerance_bohr: r.rms_tolerance_bohr,
        max_search_nodes: r.max_search_nodes,
        max_group_order: r.max_group_order,
        max_group_products: r.max_group_products,
    }
}

fn settings(spec: &JobSpec, r: IsotopeThermoSpec) -> Result<native::Settings> {
    if spec.engine.thermo.as_ref().is_some_and(|t| {
        t.rotors.as_ref().is_some_and(|r| !r.is_empty())
            || t.rotor_scans.as_ref().is_some_and(|r| !r.is_empty())
            || t.rotor_matching.is_some()
            || t.rotor_counting.is_some()
    }) {
        return Err(invalid(
            "isotope mixture thermochemistry does not resolve isotope-dependent rotor replacements",
        ));
    }
    Ok(native::Settings {
        conditions: crate::settings::resolve_thermo(spec)?
            .ok_or_else(|| invalid("mixture thermochemistry requires frequency conditions"))?,
        hessian_relative_tolerance: r.hessian_relative_tolerance,
        frequency_tolerance_cm1: r.frequency_tolerance_cm1,
        inertia_relative_tolerance: r.inertia_relative_tolerance,
        energy_tolerance_hartree: r.energy_tolerance_hartree,
        entropy_tolerance_hartree_per_kelvin: r.entropy_tolerance_hartree_per_kelvin,
        max_symmetry_work: r.max_symmetry_work,
    })
}

/// Shape-only worst-case admission, before source construction or electronic work.
pub(super) fn workspace_bytes(
    spec: &JobSpec,
    mol: &Molecule,
    source: &IsotopeSpectrumSpec,
) -> Result<u64> {
    let Some(r) = source.thermo else {
        return Ok(0);
    };
    let elements: Vec<_> = mol.atoms.iter().map(|a| a.z).collect();
    let group = proper_symmetry::quote(mol.len(), group_settings(r))?;
    let species = isotope_species::quote_request(
        &elements,
        source.max_isotopologues,
        r.max_group_order,
        isotope_species::Settings {
            max_action_applications: r.max_action_applications,
        },
    )?;
    let correction = native::quote_request(
        &elements,
        native_settings(source),
        r.max_group_order,
        settings(spec, r)?,
    )?;
    super::memory::add(
        group.required_bytes,
        super::memory::add(species.required_bytes, correction.required_bytes)?,
    )
}

pub(super) fn payload_bytes(mol: &Molecule, source: &IsotopeSpectrumSpec) -> Result<u64> {
    let Some(r) = source.thermo else {
        return Ok(0);
    };
    let k = super::native_quote(mol, source)?.isotopologues as u64;
    let n = mol.len() as u64;
    // Called after native request validation bounds N, K and G. Wider integer
    // arithmetic still fails closed if this helper is reached on invalid input.
    let g = r.max_group_order as u128;
    let bytes = (8_u128 << 20)
        + 4096 * g * (u128::from(n) + 1)
        + u128::from(k) * (16384 + 256 * u128::from(n) + 256 * g);
    let bytes = u64::try_from(bytes).map_err(|_| invalid("isotope thermal wire size overflow"))?;
    super::memory::add(0, bytes)
}

pub(super) fn build(
    ctx: &Ctx,
    spec: &JobSpec,
    source: &isotope_spectra::Spectrum,
    r: IsotopeThermoSpec,
    energy: f64,
) -> Result<IsotopeThermoBlock> {
    ctx.check_cancelled()?;
    let group = proper_symmetry::run(ctx, source.molecule(), group_settings(r))?;
    let species = isotope_species::run(
        ctx,
        &group,
        source.mixture(),
        isotope_species::Settings {
            max_action_applications: r.max_action_applications,
        },
    )?;
    let result = native::run(ctx, source, &species, settings(spec, r)?)?;
    let block = wire::convert(ctx, &result, r, energy)?;
    ctx.check_cancelled()?;
    Ok(block)
}
