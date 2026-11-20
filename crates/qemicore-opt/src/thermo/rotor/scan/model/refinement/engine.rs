use super::{
    Changes, Construction, Ctx, Energy, Geometry, InertiaReference, Length, Model, Molecule,
    OWNED_BYTES, Refinement, Result, Sampling, Settings, Status, Step, finite, invalid, scan,
    thermal, variable,
};
use qemicore_tensor::workspace::Reservation;

pub(super) struct Fresh<S> {
    pub construction: Construction<S>,
    pub relaxation: Option<scan::relaxed::Scan>,
    pub reference: Energy,
    pub sampling: Sampling,
}

struct References {
    energy: Energy,
    molecule: Option<Molecule>,
    inertia: Option<InertiaReference>,
}

pub(super) fn run<S>(
    ctx: &Ctx,
    settings: Settings<'_>,
    peak: u64,
    geometry_tolerance: Option<Length>,
    sample: impl Fn(&Ctx, usize) -> Result<Fresh<S>>,
) -> Result<Refinement<S>> {
    let workspace = ctx.reserve_memory(peak)?.child("joint_rotor_refinement");
    let _owner = Reservation::new(&workspace, OWNED_BYTES)?;
    let mut previous: Option<Fresh<S>> = None;
    let mut history = Vec::with_capacity(settings.grids.len());
    let mut references = References {
        energy: Energy::hartree(0.),
        molecule: None,
        inertia: None,
    };
    let mut stable = 0;
    for (index, &points) in settings.grids.iter().enumerate() {
        workspace.check_cancelled()?;
        let current = sample(&workspace, points)?;
        if index == 0 {
            references.energy = current.reference;
            references.molecule = current
                .relaxation
                .as_ref()
                .map(|s| s.training[0].molecule.clone());
        }
        if references.inertia.is_none() {
            references.inertia = current
                .construction
                .model
                .as_ref()
                .map(|m| InertiaReference {
                    points,
                    inertia_au: m.diagnostics.reference_inertia_au,
                });
        }
        let mut step = record(
            &workspace,
            points,
            settings,
            previous.as_ref(),
            history.last(),
            &current,
            &references,
        )?;
        stable = if history
            .last()
            .is_some_and(|p| passes(p, &step, settings, geometry_tolerance))
        {
            stable + 1
        } else {
            0
        };
        step.stable_intervals = stable;
        history.push(step);
        workspace.progress(
            Some(points as u64),
            None,
            Some((index + 1) as f64 / settings.grids.len() as f64),
        );
        workspace.check_cancelled()?;
        if stable == 2 || index + 1 == settings.grids.len() {
            return Ok(Refinement {
                status: if stable == 2 {
                    Status::ObservedConvergence
                } else {
                    Status::GridExhausted
                },
                requested_grids: settings.grids.to_vec(),
                inertia_settings: settings.inertia,
                requested_cutoffs: settings.spectral.cutoffs.to_vec(),
                temperatures: settings.spectral.temperatures.to_vec(),
                quantization: settings.spectral.quantization,
                thermal_tolerances: settings.spectral.tolerances,
                potential_tolerance: settings.potential_tolerance,
                inertia_tolerance: settings.inertia_tolerance,
                geometry_tolerance,
                initial_reference_energy: references.energy,
                initial_reference_molecule: references.molecule,
                inertia_reference: references.inertia,
                history,
                construction: current.construction,
                relaxation: current.relaxation,
            });
        }
        previous = Some(current);
    }
    Err(invalid("empty joint rotor grid schedule"))
}

fn record<S>(
    ctx: &Ctx,
    points: usize,
    settings: Settings<'_>,
    previous: Option<&Fresh<S>>,
    previous_step: Option<&Step>,
    current: &Fresh<S>,
    reference: &References,
) -> Result<Step> {
    let model = current.construction.model.as_ref();
    let spectral = if current.construction.status == super::super::Status::ObservedAgreement {
        let model = model.ok_or_else(|| invalid("accepted native construction lacks a model"))?;
        Some(variable::refinement::run(
            ctx,
            model.inertia(),
            model.potential.fourier(),
            settings.spectral,
        )?)
    } else {
        None
    };
    let thermal_changes = previous_step
        .and_then(|s| s.spectral.as_ref())
        .zip(spectral.as_ref())
        .zip(previous)
        .map(|((p, c), source)| {
            compare_thermal(
                &p.thermal,
                &c.thermal,
                finite(current.reference.as_hartree() - source.reference.as_hartree())?,
                settings.spectral.temperatures,
            )
        })
        .transpose()?;
    let changes = previous
        .and_then(|p| p.construction.model.as_ref())
        .zip(model)
        .zip(reference.inertia)
        .map(|((p, c), r)| compare(p, c, r.inertia_au))
        .transpose()?;
    let geometry = if let Some(scan) = &current.relaxation {
        let initial = reference
            .molecule
            .as_ref()
            .ok_or_else(|| invalid("missing initial relaxed geometry"))?;
        Some(Geometry {
            reference_rmsd: scan::relaxed::refinement::aligned_rmsd(
                ctx,
                initial,
                &scan.training[0].molecule,
            )?,
            changes: previous
                .and_then(|p| p.relaxation.as_ref())
                .map(|p| scan::relaxed::refinement::compare(ctx, p, scan))
                .transpose()?,
        })
    } else {
        None
    };
    Ok(Step {
        points,
        sampling: current.sampling,
        model_status: current.construction.status,
        inertia: model.map(|m| m.diagnostics),
        reference_energy_drift: Energy::hartree(
            finite(current.reference.as_hartree() - reference.energy.as_hartree())?.abs(),
        ),
        changes,
        geometry,
        spectral,
        thermal_changes,
        stable_intervals: 0,
    })
}

fn compare(previous: &Model, current: &Model, inertia: f64) -> Result<Changes> {
    let a = previous.potential.fourier();
    let b = current.potential.fourier();
    let ai = previous.inertia();
    let bi = current.inertia();
    if a.coefficients.len() != b.coefficients.len()
        || ai.coefficients.len() != bi.coefficients.len()
    {
        return Err(invalid(
            "joint refinement must preserve both harmonic counts",
        ));
    }
    let mut potential = finite(a.offset.as_hartree() - b.offset.as_hartree())?.abs();
    for (p, c) in a.coefficients.iter().zip(b.coefficients) {
        let cosine = finite(p[0].as_hartree() - c[0].as_hartree())?;
        let sine = finite(p[1].as_hartree() - c[1].as_hartree())?;
        potential = finite(potential + cosine.hypot(sine))?;
    }
    let mut metric = finite(ai.mean - bi.mean)?.abs();
    for (p, c) in ai.coefficients.iter().zip(bi.coefficients) {
        metric = finite(metric + finite(p[0] - c[0])?.hypot(finite(p[1] - c[1])?))?;
    }
    Ok(Changes {
        potential_envelope: Energy::hartree(potential),
        relative_inertia_envelope: finite(metric / inertia)?,
    })
}

// Compare signed differences before taking magnitudes. E0_current-E0_previous
// converts the two relative spectra to a common frame without adding either
// huge absolute reference. A constant changes log Q by -delta/(kT), not S or Cv.
fn compare_thermal(
    previous: &[crate::thermo::rotor::Thermal],
    current: &[crate::thermo::rotor::Thermal],
    delta: f64,
    temperatures: &[f64],
) -> Result<thermal::Changes> {
    use qemicore_common::units::BOLTZMANN_HARTREE_PER_KELVIN as KB;
    let mut changes = thermal::Changes::default();
    for ((p, c), &temperature) in previous.iter().zip(current).zip(temperatures) {
        for (output, before, after, shift) in [
            (
                &mut changes.ground_energy,
                p.ground_energy,
                c.ground_energy,
                delta,
            ),
            (&mut changes.energy, p.energy, c.energy, delta),
            (&mut changes.helmholtz, p.helmholtz, c.helmholtz, delta),
            (&mut changes.entropy, p.entropy, c.entropy, 0.),
            (
                &mut changes.heat_capacity,
                p.heat_capacity,
                c.heat_capacity,
                0.,
            ),
            (
                &mut changes.log_partition,
                p.log_partition,
                c.log_partition,
                finite(-delta / (KB * temperature))?,
            ),
        ] {
            *output = output.max(finite(finite(after - before)? + shift)?.abs());
        }
    }
    Ok(changes)
}

pub(super) fn passes(
    previous: &Step,
    current: &Step,
    settings: Settings<'_>,
    geometry: Option<Length>,
) -> bool {
    let accepted = |s: &Step| {
        s.model_status == super::super::Status::ObservedAgreement
            && s.reference_energy_drift.as_hartree() <= settings.potential_tolerance.as_hartree()
            && s.spectral
                .as_ref()
                .is_some_and(|r| r.status == thermal::Status::ObservedConvergence)
            && geometry.is_none_or(|limit| {
                s.geometry
                    .is_some_and(|g| g.reference_rmsd.as_bohr() <= limit.as_bohr())
            })
    };
    accepted(previous)
        && accepted(current)
        && current.changes.is_some_and(|c| {
            c.potential_envelope.as_hartree() <= settings.potential_tolerance.as_hartree()
                && c.relative_inertia_envelope <= settings.inertia_tolerance
        })
        && current
            .thermal_changes
            .is_some_and(|c| c.within(settings.spectral.tolerances))
        && geometry.is_none_or(|limit| {
            current
                .geometry
                .and_then(|g| g.changes)
                .is_some_and(|g| g.maximum_common_rmsd.as_bohr() <= limit.as_bohr())
        })
}
