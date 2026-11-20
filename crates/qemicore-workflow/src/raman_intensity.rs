//! Ordinary-job adapter for the reviewed native harmonic Raman postprocessor.
//! No electronic solve, external resource or thermochemical reweighting.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        raman::{
            RamanIntensityBlock, RamanIntensityChannel, RamanIntensityLine, RamanIntensitySpec,
        },
        result::{CalcResult, Status},
    },
    units::{BOLTZMANN_HARTREE_PER_KELVIN, Energy, METRES_PER_BOHR, WAVENUMBERS_PER_HARTREE},
};
use qemicore_opt::raman;
use qemicore_tensor::workspace::Reservation;

pub(crate) const GEOMETRY: &str = "random orientations; 90-degree observation; linear incident polarization perpendicular to scattering plane; unanalysed outgoing polarization";
const WIRE_OVERHEAD: u64 = 2 * 1024 * 1024;

pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.engine.raman_intensity.is_some()
}

pub(crate) fn resolve(spec: &JobSpec) -> Result<Option<RamanIntensitySpec>> {
    let Some(mut request) = spec.engine.raman_intensity else {
        return Ok(None);
    };
    if spec.task.prop != "frequencies" || spec.engine.raman_step.is_none() {
        return Err(invalid("requires a frequency job with engine.raman_step"));
    }
    conditions(request)?;
    if request.temperature_kelvin == 0. {
        request.temperature_kelvin = 0.;
    }
    Ok(Some(request))
}

pub(crate) fn conditions(request: RamanIntensitySpec) -> Result<raman::Settings> {
    let wavelength = request.laser_wavelength_nm;
    let temperature = request.temperature_kelvin;
    if !wavelength.is_finite() || wavelength <= 0. || !temperature.is_finite() || temperature < 0. {
        return Err(invalid(
            "require finite wavelength > 0 nm and temperature >= 0 kelvin",
        ));
    }
    let settings = raman::Settings {
        incident_energy: Energy::hartree((1e7 / WAVENUMBERS_PER_HARTREE) / wavelength),
        thermal_energy: Energy::hartree(temperature * BOLTZMANN_HARTREE_PER_KELVIN),
    };
    settings.validate()?;
    if temperature > 0. && settings.thermal_energy.as_hartree() == 0. {
        return Err(invalid(
            "positive temperature underflows atomic thermal energy",
        ));
    }
    Ok(settings)
}

fn workspace_bytes(modes: usize) -> Result<u64> {
    // Two wire copies cover stored/fresh cache comparison. The native array
    // also coexists during conversion. Returned storage becomes caller-owned.
    u64::try_from(modes)
        .ok()
        .and_then(|n| n.checked_mul(2 * std::mem::size_of::<Option<RamanIntensityLine>>() as u64))
        .and_then(|bytes| bytes.checked_add(WIRE_OVERHEAD))
        .and_then(|bytes| bytes.checked_add(raman::workspace_bytes(modes).ok()?))
        .ok_or_else(|| invalid("cross-section workspace size overflow"))
}

pub(crate) fn add_workspace(spec: &JobSpec, atoms: usize, base: u64) -> Result<u64> {
    if !requested(spec) {
        return Ok(base);
    }
    let modes = atoms
        .checked_mul(3)
        .ok_or_else(|| invalid("mode count overflow"))?;
    base.checked_add(workspace_bytes(modes)?)
        .ok_or_else(|| invalid("combined job workspace size overflow"))
}

pub(crate) fn admit(ctx: &Ctx, spec: &JobSpec) -> Result<()> {
    if requested(spec) {
        ctx.check_cancelled()?;
        let plan = crate::plan_with_ctx(ctx, spec)?;
        ctx.memory().check(plan.memory.required_bytes)?;
    }
    Ok(())
}

#[derive(Debug)]
struct Retained<'a> {
    value: RamanIntensityBlock,
    _memory: Reservation<'a>,
}

fn build(
    ctx: &Ctx,
    waves: &[f64],
    activities: &[Option<f64>],
    request: RamanIntensitySpec,
) -> Result<RamanIntensityBlock> {
    // Ordinary returned storage becomes caller-owned. Cache comparison keeps
    // the retained owner below alive until every known field is compared.
    Ok(build_retained(ctx, waves, activities, request)?.value)
}

fn build_retained<'a>(
    ctx: &'a Ctx,
    waves: &[f64],
    activities: &[Option<f64>],
    request: RamanIntensitySpec,
) -> Result<Retained<'a>> {
    ctx.check_cancelled()?;
    let settings = conditions(request)?;
    let memory = Reservation::new(ctx, workspace_bytes(waves.len())?)?;
    // The parent funds the complete combined bound above. A separately capped
    // child admits the native subset without charging that subset twice.
    // Cloning with a new ceiling retains cancellation and progress sinks.
    let child = ctx
        .clone()
        .with_memory_limit(raman::workspace_bytes(waves.len())?);
    let native = raman::run(&child, waves, activities, settings)?;
    let mut lines = Vec::with_capacity(native.lines.len());
    for line in native.lines {
        ctx.check_cancelled()?;
        lines.push(line.map(|line| RamanIntensityLine {
            stokes: line.stokes.map(channel),
            anti_stokes: channel(line.anti_stokes),
        }));
    }
    ctx.check_cancelled()?;
    let value = RamanIntensityBlock {
        method: raman::METHOD.into(),
        geometry: GEOMETRY.into(),
        laser_wavelength_nm: request.laser_wavelength_nm,
        temperature_kelvin: if request.temperature_kelvin == 0. {
            0.
        } else {
            request.temperature_kelvin
        },
        incident_energy_hartree: settings.incident_energy.as_hartree(),
        thermal_energy_hartree: if settings.thermal_energy.as_hartree() == 0. {
            0.
        } else {
            settings.thermal_energy.as_hartree()
        },
        lines,
    };
    Ok(Retained {
        value,
        _memory: memory,
    })
}

pub(crate) fn channel(value: raman::Channel) -> RamanIntensityChannel {
    let area = METRES_PER_BOHR.powi(2);
    RamanIntensityChannel {
        scattered_energy_hartree: value.scattered_energy.as_hartree(),
        power_m2_sr: value.power_bohr2_sr * area,
        photon_m2_sr: value.photon_bohr2_sr * area,
    }
}

pub(crate) fn attach(ctx: &Ctx, spec: &JobSpec, result: &mut CalcResult) -> Result<()> {
    let Some(request) = resolve(spec)? else {
        return Ok(());
    };
    if result.status == Status::Fail {
        return Ok(());
    }
    let (waves, block) = if crate::frequency_response::requested(spec) {
        let freq = result.freq_analytic.as_mut().ok_or_else(missing)?;
        (&freq.wavenumbers, freq.raman.as_mut().ok_or_else(missing)?)
    } else {
        let freq = result.freq.as_mut().ok_or_else(missing)?;
        (&freq.wavenumbers, freq.raman.as_mut().ok_or_else(missing)?)
    };
    block.intensity = Some(build(ctx, waves, &block.activities_angstrom4_u, request)?);
    Ok(())
}

pub(crate) fn is_current(ctx: &Ctx, spec: &JobSpec, result: &CalcResult) -> Result<bool> {
    let Some(request) = resolve(spec)? else {
        return Ok(result
            .freq
            .as_ref()
            .and_then(|f| f.raman.as_ref())
            .is_none_or(|r| r.intensity.is_none())
            && result
                .freq_analytic
                .as_ref()
                .and_then(|f| f.raman.as_ref())
                .is_none_or(|r| r.intensity.is_none()));
    };
    ctx.check_cancelled()?;
    let bands = if crate::frequency_response::requested(spec) {
        result
            .freq_analytic
            .as_ref()
            .and_then(|f| f.raman.as_ref().map(|r| (&f.wavenumbers, r)))
    } else {
        result
            .freq
            .as_ref()
            .and_then(|f| f.raman.as_ref().map(|r| (&f.wavenumbers, r)))
    };
    let Some((waves, block)) = bands else {
        return Ok(false);
    };
    let Some(stored) = &block.intensity else {
        return Ok(false);
    };
    let atoms = crate::settings::molecule_of(spec)?.len();
    if waves.len() > atoms.saturating_mul(3) || stored.lines.len() != waves.len() {
        return Ok(false);
    }
    match build_retained(ctx, waves, &block.activities_angstrom4_u, request) {
        Ok(expected) => {
            let current = same_report(stored, &expected.value);
            ctx.check_cancelled()?;
            Ok(current)
        }
        Err(error) if matches!(error.code(), "CANCELLED" | "MEM_EXCEEDED") => Err(error),
        Err(_) => Ok(false),
    }
}

fn same_report(a: &RamanIntensityBlock, b: &RamanIntensityBlock) -> bool {
    let bits = |r: &RamanIntensityBlock| {
        [
            r.laser_wavelength_nm,
            r.temperature_kelvin,
            r.incident_energy_hartree,
            r.thermal_energy_hartree,
        ]
        .map(f64::to_bits)
    };
    a.method == b.method
        && a.geometry == b.geometry
        && bits(a) == bits(b)
        && a.lines.len() == b.lines.len()
        && a.lines.iter().zip(&b.lines).all(|(a, b)| match (a, b) {
            (Some(a), Some(b)) => {
                same_channel(a.stokes, b.stokes)
                    && same_channel(Some(a.anti_stokes), Some(b.anti_stokes))
            }
            (None, None) => true,
            _ => false,
        })
}

fn same_channel(a: Option<RamanIntensityChannel>, b: Option<RamanIntensityChannel>) -> bool {
    let bits = |c: RamanIntensityChannel| {
        [c.scattered_energy_hartree, c.power_m2_sr, c.photon_m2_sr].map(f64::to_bits)
    };
    a.map(bits) == b.map(bits)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.raman_intensity".into(),
        message: message.into(),
    }
}

fn missing() -> QError {
    QError::Internal {
        location: "raman_intensity/attach".into(),
        message: "requested Raman cross sections have no frequency/activity result".into(),
    }
}

#[cfg(test)]
mod tests;
