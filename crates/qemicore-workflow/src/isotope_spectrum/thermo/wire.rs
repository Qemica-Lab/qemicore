//! Output copies live under the caller's separately funded frequency wire quota.
use super::{
    Ctx, IsotopeThermoBlock, IsotopeThermoSpec, METHOD, NOTE, Result, isotope_species, native,
    proper_symmetry,
};
use qemicore_common::schema::isotope::spectrum::thermo::{
    IsotopeMixtureCorrection, IsotopeThermoComponent, IsotopeThermoModelCheck,
    IsotopeThermoOperation, IsotopeThermoSpecies,
};

pub(super) fn convert(
    ctx: &Ctx,
    native: &native::Thermochemistry<'_>,
    request: IsotopeThermoSpec,
    energy: f64,
) -> Result<IsotopeThermoBlock> {
    let partition = native.partition();
    let group = partition.group();
    let mut components = Vec::with_capacity(native.components().len());
    for (index, c) in native.components().iter().enumerate() {
        ctx.check_cancelled()?;
        let a = &partition.assignments()[index];
        let mut warnings = Vec::new();
        let correction = crate::execute::thermo_block(
            c.clone(),
            Some(
                native.source().mixture().isotopologues()[index]
                    .masses_u
                    .clone(),
            ),
            &mut warnings,
        );
        components.push(IsotopeThermoComponent {
            species: a.orbit,
            operation_to_representative: a.operation_to_representative,
            stabilizer_operations: a.stabilizer_operations.clone(),
            inertia_au: c.inertia,
            correction,
            warnings,
        });
    }
    let mut operations = Vec::with_capacity(group.operations().len());
    for op in group.operations() {
        ctx.check_cancelled()?;
        operations.push(IsotopeThermoOperation {
            permutation: op.permutation.clone(),
            rms_error_bohr: op.rms_error_bohr,
            maximum_error_bohr: op.maximum_error_bohr,
        });
    }
    let mut species = Vec::with_capacity(partition.orbits().len());
    for (orbit, a) in partition.orbits().iter().zip(native.agreement()) {
        ctx.check_cancelled()?;
        species.push(IsotopeThermoSpecies {
            representative: orbit.representative,
            members: orbit.members.clone(),
            probability: orbit.probability,
            frequency_difference_cm1: a.frequency_difference_cm1,
            inertia_relative_difference: a.inertia_relative_difference,
            energy_difference_hartree: a.energy_difference_hartree,
            entropy_difference_hartree_per_kelvin: a.entropy_difference_hartree_per_kelvin,
        });
    }
    let mut model_checks = Vec::with_capacity(native.model_checks().len());
    for c in native.model_checks() {
        ctx.check_cancelled()?;
        let (kind, index) = match c.operation {
            native::ModelOperation::Proper(i) => ("proper", i),
            native::ModelOperation::LinearKernel => ("linear-kernel", 0),
            native::ModelOperation::AtomicKernel(i) => ("atomic-kernel", i),
        };
        model_checks.push(IsotopeThermoModelCheck {
            kind: kind.into(),
            index,
            rotation: c.rotation,
            geometry_rms_error_bohr: c.geometry_rms_error_bohr,
            hessian_relative_residual: c.hessian_relative_residual,
        });
    }
    Ok(IsotopeThermoBlock {
        method: METHOD.into(),
        native_method: native::METHOD.into(),
        symmetry_method: proper_symmetry::METHOD.into(),
        species_method: isotope_species::METHOD.into(),
        model_note: NOTE.into(),
        request,
        reference_energy_hartree: energy,
        additional_scf_evaluations: 0,
        operations,
        search_nodes: group.search_nodes(),
        group_products: group.group_products(),
        action_applications: partition.quote().action_applications,
        symmetry_work: native.quote().symmetry_work,
        components,
        species,
        model_checks,
        total_probability: partition.total_probability(),
        probability_sum_difference: partition.probability_sum_difference(),
        correction: correction(native.corrections()),
    })
}

fn correction(c: native::Corrections) -> IsotopeMixtureCorrection {
    IsotopeMixtureCorrection {
        zero_point_energy: c.zero_point_energy,
        thermal_energy: c.thermal_energy,
        enthalpy: c.enthalpy,
        gibbs: c.gibbs,
        entropy_translational: c.entropy.components.translational,
        entropy_rotational: c.entropy.components.rotational,
        entropy_vibrational: c.entropy.components.vibrational,
        entropy_electronic: c.entropy.components.electronic,
        entropy_mixing: c.entropy.mixing,
        entropy: c.entropy.total(),
    }
}
