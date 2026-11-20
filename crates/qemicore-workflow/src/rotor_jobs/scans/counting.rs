//! Adopt one complete-group divisor after fresh fitted-model correspondence.
use super::{Ctx, JobSpec, Molecule, Native, Result, RotorScanSpec, ThermoBlock, finite, invalid};
use qemicore_common::{
    schema::rotor::scan::counting::RotorCountingSpec, units::BOLTZMANN_HARTREE_PER_KELVIN,
};
use qemicore_opt::thermo::rotor::{axial_symmetry, counting, equivariance};

mod bounds;
#[cfg(test)]
mod tests;
mod wire;
pub(super) use bounds::bounded;

pub(crate) const METHOD: &str = "native-joint-counted-rigid-rotor-thermochemistry/1";
pub(crate) const MATCHED_METHOD: &str =
    "native-joint-counted-matched-rigid-rotor-thermochemistry/1";
pub(crate) const NOTE: &str = "Complete native rigid-torsion permutation counting is adopted only after all angular actions compose and every fitted independent potential/inertia model passes analytic whole-group correspondence. Individual spectra cover full circles with divisor one; the native external order replaces the reference rotational divisor and one joint/external index adjusts combined torsional entropy. Original mode assignments or native matching evidence are retained. This is conventional symmetry division of finite quantum-rotor statistics, not nuclear-spin sectors, a coupled rovibrational reduction, chemical candidate discovery or calibrated physical accuracy.";

pub(super) fn requested(spec: &JobSpec) -> Option<RotorCountingSpec> {
    spec.engine.thermo.as_ref()?.rotor_counting
}

pub(super) fn settings(s: RotorCountingSpec) -> equivariance::Settings {
    equivariance::Settings {
        counting: counting::Settings {
            axial: axial_symmetry::Settings {
                position_tolerance_bohr: s.axial_position_tolerance_bohr,
                max_search_nodes: s.max_axial_search_nodes,
            },
            external_rms_tolerance_bohr: s.external_rms_tolerance_bohr,
            fragment_rms_tolerance_bohr: s.fragment_rms_tolerance_bohr,
            minimum_tangent_eigenvalue: s.minimum_tangent_eigenvalue,
            max_external_search_nodes: s.max_external_search_nodes,
            max_model_search_nodes: s.max_model_search_nodes,
            max_group_order: s.max_group_order,
            max_group_products: s.max_group_products,
        },
        minimum_chart_sine: s.minimum_chart_sine,
        angular_tolerance_radians: s.angular_tolerance_radians,
        potential_tolerance_hartree: s.potential_tolerance_hartree,
        relative_inertia_tolerance: s.relative_inertia_tolerance,
        max_action_products: s.max_action_products,
        max_model_comparisons: s.max_model_comparisons,
    }
}

pub(super) fn validate_settings(spec: &JobSpec) -> Result<()> {
    let Some(s) = requested(spec) else {
        return Ok(());
    };
    let models =
        super::request(spec).ok_or_else(|| invalid("rotor_counting requires fresh scan models"))?;
    if models.iter().any(|m| m.symmetry.is_some_and(|v| v != 1)) {
        return Err(invalid(
            "joint counting requires full-circle per-axis spectra: omit symmetry or assert one",
        ));
    }
    let mol = crate::settings::molecule_of(spec)?;
    equivariance::workspace_bytes(mol.len(), models.len(), settings(s))?;
    Ok(())
}

pub(super) fn convention(spec: &JobSpec) -> (&'static str, &'static str) {
    if super::relaxed::requested(spec) && super::matching::model_paths(spec) {
        super::matching::convention(spec)
    } else if super::relaxed::requested(spec) {
        (super::relaxed::METHOD, super::relaxed::NOTE)
    } else if requested(spec).is_some() {
        (
            if super::matching::requested(spec).is_some() {
                MATCHED_METHOD
            } else {
                METHOD
            },
            NOTE,
        )
    } else {
        super::matching::convention(spec)
    }
}

pub(super) fn peak(spec: &JobSpec, atoms: usize, axes: usize) -> Result<u64> {
    requested(spec).map_or(Ok(0), |s| {
        equivariance::workspace_bytes(atoms, axes, settings(s))
    })
}

pub(super) fn retained_bytes(spec: &JobSpec, atoms: usize, axes: usize) -> Result<u64> {
    let Some(s) = requested(spec) else {
        return Ok(0);
    };
    let native = equivariance::workspace_bytes(atoms, axes, settings(s))?;
    // Native evidence plus typed conversion and both complete cache-comparison
    // JSON buffers. Per-member storage bounds all permutation/fragment/action/
    // polynomial arrays and field names at worst numeric text widths. Separate
    // per-axis MiB blocks cover the retained all-order axial evidence and JSON.
    Ok(native
        + (8 << 20)
        + axes as u64 * (4 << 20)
        + 4 * u64::from(s.max_group_order) * (128 * atoms as u64 + 512 * (axes as u64 + 1) + 4096))
}

pub(super) fn analyze(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    models: &[RotorScanSpec],
    native: &[Native],
    masses: &[f64],
) -> Result<Option<equivariance::Analysis>> {
    let Some(s) = requested(spec) else {
        return Ok(None);
    };
    if models.is_empty() || models.len() != native.len() {
        return Err(invalid(
            "joint counting requires one accepted scan per model",
        ));
    }
    let graph = super::topology(mol, &models[0])?;
    let inputs: Vec<_> = models
        .iter()
        .zip(native)
        .map(|(m, r)| {
            let fit = r
                .model()
                .ok_or_else(|| invalid("missing accepted counting model"))?;
            if fit.symmetry != 1 {
                return Err(invalid("joint model contains an already divided rotor"));
            }
            Ok(equivariance::Model {
                axis: m.axis,
                potential: fit.potential.fourier(),
                inertia: fit.inertia(),
            })
        })
        .collect::<Result<_>>()?;
    let analysis = equivariance::run(
        &ctx.child("joint-counting"),
        mol,
        &graph,
        masses,
        &inputs,
        settings(s),
    )?
    .into_accepted()?;
    Ok(Some(analysis))
}

pub(super) fn attach(
    value: &mut ThermoBlock,
    spec: &JobSpec,
    analysis: equivariance::Analysis,
) -> Result<()> {
    let s = requested(spec).ok_or_else(|| invalid("missing requested joint-counting controls"))?;
    let previous = value
        .symmetry_number
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid("missing positive external divisor"))?;
    let orders = analysis.counting.orders;
    let external = finite(
        BOLTZMANN_HARTREE_PER_KELVIN * (f64::from(previous) / f64::from(orders.external)).ln(),
    )?;
    let internal = finite(-BOLTZMANN_HARTREE_PER_KELVIN * f64::from(orders.internal_index).ln())?;
    value.entropy_rotational = finite(value.entropy_rotational + external)?;
    value.entropy = finite(value.entropy + external + internal)?;
    value.gibbs = finite(value.enthalpy - value.temperature * value.entropy)?;
    value.symmetry_number = Some(orders.external);
    let block = value
        .rotor_scans
        .as_mut()
        .ok_or_else(|| invalid("missing scan results for joint counting"))?;
    block.entropy_torsional_hartree_per_kelvin =
        finite(block.entropy_torsional_hartree_per_kelvin + internal)?;
    block.counting = Some(wire::convert(s, analysis, previous, external, internal)?);
    let (method, note) = convention(spec);
    block.method = method.into();
    block.model_note = note.into();
    Ok(())
}
