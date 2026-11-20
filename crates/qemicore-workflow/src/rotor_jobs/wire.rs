use super::{
    METHOD, MODEL_NOTE, QError, Result, RotorSpec, ThermoBlock, Warning, refinement, replacement,
    rotor,
};
use qemicore_common::schema::rotor::{
    RotorBlock, RotorChanges, RotorRecord, RotorStep, RotorThermal,
};

pub(super) fn compose(
    models: &[RotorSpec],
    refined: &[refinement::Refinement],
    corrected: replacement::Corrected,
    masses: Option<&[f64]>,
    warnings: &mut Vec<Warning>,
) -> Result<ThermoBlock> {
    let mut torsional_entropy = 0.;
    let mut records = Vec::with_capacity(models.len());
    for ((model, native), contribution) in models.iter().zip(refined).zip(&corrected.rotors) {
        torsional_entropy += contribution.thermal.entropy;
        records.push(RotorRecord {
            model: model.clone(),
            raw_wavenumber_cm1: contribution.raw_wavenumber_cm1,
            status: "observed-convergence".into(),
            cutoff: native.spectrum.cutoff(),
            levels_relative_to_offset_hartree: native.spectrum.levels_relative_to_offset().to_vec(),
            thermal: thermal(contribution.thermal),
            history: native.history.iter().copied().map(step).collect(),
        });
    }
    if !torsional_entropy.is_finite() {
        return Err(QError::Numeric {
            operation: "rotor thermochemistry wire".into(),
            message: "nonfinite torsional entropy".into(),
        });
    }
    let mut block =
        crate::execute::thermo_block(corrected.harmonic, masses.map(<[f64]>::to_vec), warnings);
    block.thermal_energy = corrected.thermal_energy;
    block.enthalpy = corrected.enthalpy;
    block.entropy = corrected.entropy;
    block.gibbs = corrected.gibbs;
    block.rotors = Some(RotorBlock {
        method: METHOD.into(),
        model_note: MODEL_NOTE.into(),
        ground_energy_correction_hartree: corrected.ground_energy_correction,
        entropy_torsional_hartree_per_kelvin: torsional_entropy,
        records,
    });
    Ok(block)
}

pub(super) fn thermal(t: rotor::Thermal) -> RotorThermal {
    RotorThermal {
        log_partition: t.log_partition,
        ground_energy_hartree: t.ground_energy,
        energy_hartree: t.energy,
        entropy_hartree_per_kelvin: t.entropy,
        heat_capacity_hartree_per_kelvin: t.heat_capacity,
        helmholtz_hartree: t.helmholtz,
    }
}

fn step(s: refinement::Step) -> RotorStep {
    RotorStep {
        cutoff: s.cutoff,
        relative_ground_energy_hartree: s.relative_ground_energy,
        eigenpair_residual_hartree: s.eigenpair_residual,
        changes: s.changes.map(|c| RotorChanges {
            ground_energy_hartree: c.ground_energy,
            energy_hartree: c.energy,
            helmholtz_hartree: c.helmholtz,
            entropy_hartree_per_kelvin: c.entropy,
            heat_capacity_hartree_per_kelvin: c.heat_capacity,
            log_partition: c.log_partition,
        }),
        log_tail_ratio_bound: s.log_tail_ratio_bound,
        stable_intervals: s.stable_intervals,
    }
}
