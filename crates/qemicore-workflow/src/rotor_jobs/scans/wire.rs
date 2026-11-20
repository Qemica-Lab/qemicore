use super::{
    Ctx, JobSpec, Molecule, Native, Result, RotorScanEvaluation, RotorScanSpec, ThermoBlock,
    Warning, finite, invalid, joint, relaxed, replacement, scan, variable,
};
use qemicore_common::schema::rotor::{
    RotorChanges,
    scan::{
        RotorInertiaFit, RotorSampling, RotorScanBlock, RotorScanCutoff, RotorScanGrid,
        RotorScanRecord, RotorScanSpectrum,
    },
};

#[derive(Clone, Copy)]
pub(super) struct Composition<'a> {
    pub ctx: &'a Ctx,
    pub mol: &'a Molecule,
    pub spec: &'a JobSpec,
    pub callback: u64,
    pub molecular_energy: f64,
}

pub(super) fn compose(
    input: Composition<'_>,
    models: &[RotorScanSpec],
    native: &[Native],
    evaluations: Vec<Vec<RotorScanEvaluation>>,
    mut corrected: replacement::Corrected,
    masses: Vec<f64>,
    explicit_masses: Option<&[f64]>,
    warnings: &mut Vec<Warning>,
) -> Result<ThermoBlock> {
    let Composition {
        ctx,
        mol,
        spec,
        callback,
        molecular_energy,
    } = input;
    let temperature = corrected.harmonic.conditions.temperature;
    let mut records = Vec::with_capacity(models.len());
    let mut entropy = 0.;
    for (((model, r), calls), contribution) in models
        .iter()
        .zip(native)
        .zip(evaluations)
        .zip(&mut corrected.rotors)
    {
        let final_energy = r.final_reference().as_hartree();
        let shift = finite(final_energy - molecular_energy)?;
        if shift.abs() > model.potential_tolerance_hartree
            || finite(r.initial_reference().as_hartree() - molecular_energy)?.abs()
                > model.potential_tolerance_hartree
        {
            return Err(qemicore_common::QError::TargetUnreachable {
                target: "scan reference agrees with the primary molecular reference".into(),
                achieved: format!(
                    "initial {}, final {final_energy}, primary {molecular_energy}",
                    r.initial_reference().as_hartree()
                ),
            });
        }
        // Shift energies and log Q in a common frame, once per independent rotor.
        // No absolute electronic energy enters the eigensolver or thermal sums.
        shift_thermal(&mut contribution.thermal, shift, temperature)?;
        contribution.potential_offset_hartree =
            finite(contribution.potential_offset_hartree + shift)?;
        corrected.ground_energy_correction = finite(corrected.ground_energy_correction + shift)?;
        corrected.thermal_energy = finite(corrected.thermal_energy + shift)?;
        corrected.enthalpy = finite(corrected.enthalpy + shift)?;
        entropy = finite(entropy + contribution.thermal.entropy)?;
        records.push(record(ctx, mol, model, r, calls, contribution, shift)?);
    }
    corrected.gibbs = finite(corrected.enthalpy - temperature * corrected.entropy)?;
    let mut block = crate::execute::thermo_block(
        corrected.harmonic,
        explicit_masses.map(<[f64]>::to_vec),
        warnings,
    );
    block.thermal_energy = corrected.thermal_energy;
    block.enthalpy = corrected.enthalpy;
    block.entropy = corrected.entropy;
    block.gibbs = corrected.gibbs;
    block.rotor_scans = Some(RotorScanBlock {
        counting: None,
        matching: None,
        method: super::counting::convention(spec).0.into(),
        model_note: super::counting::convention(spec).1.into(),
        reference_algorithm: crate::frequency_response::algorithm(spec).into(),
        molecular_reference_energy_hartree: molecular_energy,
        masses_u: masses,
        callback_workspace_bytes: callback,
        ground_energy_correction_hartree: corrected.ground_energy_correction,
        entropy_torsional_hartree_per_kelvin: entropy,
        records,
    });
    Ok(block)
}

pub(super) fn shift_thermal(
    t: &mut qemicore_opt::thermo::rotor::Thermal,
    delta: f64,
    temperature: f64,
) -> Result<()> {
    t.ground_energy = finite(t.ground_energy + delta)?;
    t.energy = finite(t.energy + delta)?;
    t.helmholtz = finite(t.helmholtz + delta)?;
    t.log_partition = finite(
        t.log_partition
            - delta / (qemicore_common::units::BOLTZMANN_HARTREE_PER_KELVIN * temperature),
    )?;
    Ok(())
}

fn record(
    ctx: &Ctx,
    mol: &Molecule,
    model: &RotorScanSpec,
    r: &Native,
    evaluations: Vec<RotorScanEvaluation>,
    contribution: &replacement::Contribution,
    shift: f64,
) -> Result<RotorScanRecord> {
    let fitted = r.model().ok_or_else(|| invalid("missing accepted model"))?;
    let reference = r
        .inertia_reference()
        .ok_or_else(|| invalid("missing sampled inertia reference"))?;
    let (training, midpoints, closure, relaxation) = match r {
        Native::Rigid(r) => {
            let s = &r.construction.source;
            (
                s.training.iter().map(sample).collect(),
                s.midpoints.iter().map(sample).collect(),
                sample(&s.closure),
                None,
            )
        }
        Native::Relaxed(r) => {
            let s = &r.construction.source;
            (
                s.training
                    .iter()
                    .map(relaxed::wire::sample)
                    .collect::<Result<_>>()?,
                s.midpoints
                    .iter()
                    .map(relaxed::wire::sample)
                    .collect::<Result<_>>()?,
                relaxed::wire::sample(&s.closure)?,
                Some(relaxed::wire::record(ctx, mol, model, r)?),
            )
        }
    };
    Ok(RotorScanRecord {
        relaxation,
        assigned_mode: None,
        request: model.clone(),
        raw_wavenumber_cm1: contribution.raw_wavenumber_cm1,
        evaluations,
        initial_reference_energy_hartree: r.initial_reference().as_hartree(),
        inertia_reference_grid: reference.points,
        inertia_reference_au: reference.inertia_au,
        history: r.history().iter().map(grid).collect::<Result<_>>()?,
        final_reference_energy_hartree: r.final_reference().as_hartree(),
        reference_shift_hartree: shift,
        training,
        midpoints,
        closure,
        potential_offset_hartree: fitted.potential.fourier().offset.as_hartree(),
        potential_coefficients_hartree: fitted
            .potential
            .fourier()
            .coefficients
            .iter()
            .map(|p| p.map(qemicore_common::units::Energy::as_hartree))
            .collect(),
        inertia_mean_au: fitted.inertia().mean,
        inertia_coefficients_au: fitted.inertia().coefficients.to_vec(),
        thermal: super::super::wire::thermal(contribution.thermal),
    })
}

fn sample(s: &scan::Sample) -> [f64; 3] {
    [
        s.angle.as_radians(),
        s.relative_energy.as_hartree(),
        s.inertia_au,
    ]
}

fn inertia(d: scan::model::Diagnostics) -> RotorInertiaFit {
    RotorInertiaFit {
        reference_inertia_au: d.reference_inertia_au,
        relative_errors: [
            d.training_error,
            d.midpoint_error,
            d.full_turn_error,
            d.closure_error,
        ],
        envelope_au: [d.envelope.lower, d.envelope.upper],
        fit_accepted: d.fit_accepted,
        envelope_accepted: d.envelope_accepted,
    }
}

fn changes(c: qemicore_opt::thermo::rotor::refinement::Changes) -> RotorChanges {
    RotorChanges {
        ground_energy_hartree: c.ground_energy,
        energy_hartree: c.energy,
        helmholtz_hartree: c.helmholtz,
        entropy_hartree_per_kelvin: c.entropy,
        heat_capacity_hartree_per_kelvin: c.heat_capacity,
        log_partition: c.log_partition,
    }
}

fn grid(s: &joint::Step) -> Result<RotorScanGrid> {
    let sampling = match s.sampling {
        joint::Sampling::Rigid(d) => Some(RotorSampling {
            energy_errors_hartree: [
                d.training_error.as_hartree(),
                d.midpoint_error.as_hartree(),
                d.closure_error.as_hartree(),
            ],
            inertias_au: [
                d.reference_inertia_au,
                d.minimum_inertia_au,
                d.maximum_inertia_au,
            ],
            relative_inertia_span: d.relative_inertia_span,
        }),
        joint::Sampling::Relaxed(_) => None,
    };
    Ok(RotorScanGrid {
        relaxed_sampling: relaxed::wire::sampling(s)?,
        points: s.points,
        sampling,
        model_status: match s.model_status {
            scan::model::Status::ObservedAgreement => "observed-agreement",
            scan::model::Status::SourceMismatch => "source-mismatch",
            scan::model::Status::InertiaMismatch => "inertia-mismatch",
            scan::model::Status::UnsupportedInertia => "unsupported-inertia",
        }
        .into(),
        inertia: s.inertia.map(inertia),
        reference_energy_drift_hartree: s.reference_energy_drift.as_hartree(),
        changes: s.changes.map(|c| {
            [
                c.potential_envelope.as_hartree(),
                c.relative_inertia_envelope,
            ]
        }),
        spectral: s.spectral.as_ref().map(spectrum).transpose()?,
        thermal_changes: s.thermal_changes.map(changes),
        stable_intervals: s.stable_intervals,
    })
}

fn spectrum(r: &variable::refinement::Refinement) -> Result<RotorScanSpectrum> {
    let thermal = *r
        .thermal
        .first()
        .ok_or_else(|| invalid("missing scan temperature"))?;
    Ok(RotorScanSpectrum {
        status: match r.status {
            qemicore_opt::thermo::rotor::refinement::Status::ObservedConvergence => {
                "observed-convergence"
            }
            qemicore_opt::thermo::rotor::refinement::Status::CutoffExhausted => "cutoff-exhausted",
        }
        .into(),
        inertia_bounds_au: [r.inertia_bounds.lower, r.inertia_bounds.upper],
        potential_envelope_hartree: r.potential_envelope.as_hartree(),
        kinetic_lower_scale_hartree: r.kinetic_lower_scale,
        history: r.history.iter().map(cutoff).collect(),
        potential_offset_hartree: r.quantization.spectrum.potential_offset().as_hartree(),
        levels_relative_to_offset_hartree: r
            .quantization
            .spectrum
            .levels_relative_to_offset()
            .to_vec(),
        thermal: super::super::wire::thermal(thermal),
    })
}

fn cutoff(s: &variable::refinement::Step) -> RotorScanCutoff {
    RotorScanCutoff {
        cutoff: s.cutoff,
        quadrature_status: match s.quadrature_status {
            variable::Status::ObservedAgreement => "observed-agreement",
            variable::Status::QuadratureMismatch => "quadrature-mismatch",
        }
        .into(),
        grids: s.grids,
        quadrature_changes: s
            .quadrature_changes
            .map(|c| [c.overlap, c.hamiltonian.as_hartree(), c.levels.as_hartree()]),
        algebra: s.algebra.map(|a| {
            [
                a.generalized_residual,
                a.normalization_error,
                a.overlap_condition,
            ]
        }),
        relative_ground_energy_hartree: s.relative_ground_energy,
        eigenpair_residual_hartree: s.eigenpair_residual,
        changes: s.changes.map(changes),
        log_tail_ratio_bound: s.log_tail_ratio_bound,
        stable_intervals: s.stable_intervals,
    }
}
