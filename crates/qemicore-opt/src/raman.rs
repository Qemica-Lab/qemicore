//! Absolute off-resonant harmonic Raman cross sections from native activities.
//!
//! Random molecular orientations, linear incident polarization perpendicular to
//! the scattering plane, 90-degree observation and unanalysed outgoing light.
//! This is a vibrational envelope, not resolved rotational lines. The supplied
//! static activity is not a dynamic or resonant polarizability. No scaling,
//! broadening, extra degeneracy factor, apparatus response or accuracy bound is
//! supplied. A cross section is not a measured count without incident flux,
//! sample population and collection solid angle.
//!
//! The mathematical/reference and licensing adoption precedes this module;
//! no paper material or code is imported.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    units::{ANGSTROM4_U_PER_AU_RAMAN, Energy, SPEED_OF_LIGHT_AU, WAVENUMBERS_PER_HARTREE},
};
use qemicore_tensor::{dual::Real, workspace::Reservation};

/// Version of the normalization, thermal and power/photon conventions.
pub const METHOD: &str = "native-harmonic-raman-cross-section/1";

const STORAGE_OVERHEAD: u64 = 1_048_576;

/// Explicit conditions; no default laser or temperature is inferred.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Positive incident photon energy h*nu, not angular frequency in Hz.
    pub incident_energy: Energy,
    /// Nonnegative k_B*T, in energy units. Zero is the exact T=0 branch.
    pub thermal_energy: Energy,
}

impl Settings {
    /// Validate both explicit conditions, including for an empty spectrum.
    ///
    /// # Errors
    /// Refuses a nonpositive/nonfinite laser or a negative/nonfinite kT.
    pub fn validate(self) -> Result<()> {
        let laser = self.incident_energy.as_hartree();
        let thermal = self.thermal_energy.as_hartree();
        if !laser.is_finite() || laser <= 0. || !thermal.is_finite() || thermal < 0. {
            return Err(invalid(
                "require finite incident energy > 0 and thermal energy >= 0",
            ));
        }
        Ok(())
    }
}

/// One energetically open scattered-light channel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Channel {
    /// Positive scattered photon energy.
    pub scattered_energy: Energy,
    /// Scattered power per incident irradiance and solid angle, in a0^2/sr.
    pub power_bohr2_sr: f64,
    /// Scattered photon rate per incident photon flux and solid angle, a0^2/sr.
    pub photon_bohr2_sr: f64,
}

/// A real mode, including a dark one whose open-channel cross sections are zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Line {
    /// None when the mode energy equals or exceeds the incident photon energy.
    pub stokes: Option<Channel>,
    /// Always energetically open; its strength is zero at T=0.
    pub anti_stokes: Channel,
}

/// Complete ordered spectrum. Returned storage is caller-owned after `run`.
#[derive(Debug, Clone, PartialEq)]
pub struct Spectrum {
    /// Conditions actually used, retained independently of thermochemistry.
    pub settings: Settings,
    /// Input order; None for nonpositive modes, never for a merely dark mode.
    pub lines: Vec<Option<Line>>,
}

/// Conservative per-call output allowance, including fixed allocator overhead.
///
/// # Errors
/// Refuses a count whose storage cannot be represented; allocates nothing.
pub fn workspace_bytes(modes: usize) -> Result<u64> {
    u64::try_from(modes)
        .ok()
        .and_then(|n| n.checked_mul(std::mem::size_of::<Option<Line>>() as u64))
        .and_then(|n| n.checked_add(STORAGE_OVERHEAD))
        .ok_or_else(|| invalid("spectrum storage size overflow"))
}

/// Convert native harmonic bands to both absolute cross-section conventions.
///
/// The input boundary accepts the units emitted by `vibrations::raman` and
/// `Vibrations`: cm^-1 and Angstrom^4/u. Arithmetic is converted to atomic units;
/// multiply returned areas by `METRES_PER_BOHR.powi(2)` for m^2/sr. Each supplied
/// mode occurs once; callers own the activity/frequency/model correspondence.
/// Positive modes require a finite nonnegative activity; nonpositive modes must
/// have None. Inputs are not modified or reweighted by thermochemical scaling.
/// Binary64 underflow may produce zero, but overflow/nonfinite results fail.
/// The numerical kernel is scalar-generic on each positive-activity/open-channel
/// branch; no derivative is claimed across absent/closed/dark branch switches.
///
/// ```
/// use qemicore_common::{ctx::Ctx, units::Energy};
/// use qemicore_opt::raman::{self, Settings};
/// let spectrum = raman::run(&Ctx::new(), &[1000.], &[Some(10.)], Settings {
///     incident_energy: Energy::electronvolt(2.33),
///     thermal_energy: Energy::hartree(0.),
/// }).unwrap();
/// let line = spectrum.lines[0].unwrap();
/// assert!(line.stokes.unwrap().power_bohr2_sr > 0.);
/// assert_eq!(line.anti_stokes.photon_bohr2_sr, 0.);
/// ```
///
/// # Errors
/// Refuses mismatched arrays, invalid conditions/bands, numerical overflow,
/// insufficient workspace or cancellation. Returns no partial spectrum.
pub fn run(
    ctx: &Ctx,
    wavenumbers_cm1: &[f64],
    activities_angstrom4_u: &[Option<f64>],
    settings: Settings,
) -> Result<Spectrum> {
    ctx.check_cancelled()?;
    settings.validate()?;
    if wavenumbers_cm1.len() != activities_angstrom4_u.len() {
        return Err(invalid(
            "frequency and activity arrays must have equal length",
        ));
    }
    let _memory = Reservation::new(ctx, workspace_bytes(wavenumbers_cm1.len())?)?;
    let stage = ctx.stage("raman-intensity");
    let ctx = &*stage;
    let mut lines = Vec::with_capacity(wavenumbers_cm1.len());
    for (index, (&wave, &activity)) in wavenumbers_cm1
        .iter()
        .zip(activities_angstrom4_u)
        .enumerate()
    {
        ctx.check_cancelled()?;
        lines.push(band(wave, activity, settings)?);
        ctx.progress(
            None,
            None,
            Some((index + 1) as f64 / wavenumbers_cm1.len() as f64),
        );
    }
    ctx.check_cancelled()?;
    Ok(Spectrum { settings, lines })
}

fn band(wave: f64, activity: Option<f64>, settings: Settings) -> Result<Option<Line>> {
    if !wave.is_finite() {
        return Err(invalid("require finite signed wavenumbers"));
    }
    if wave <= 0. {
        return if activity.is_none() {
            Ok(None)
        } else {
            Err(invalid("nonpositive modes require null activity"))
        };
    }
    let Some(activity) = activity.filter(|a| a.is_finite() && *a >= 0.) else {
        return Err(invalid(
            "positive modes require finite nonnegative activity",
        ));
    };
    let energy = wave / WAVENUMBERS_PER_HARTREE;
    if energy <= 0. {
        return Err(numeric("positive mode energy underflows atomic units"));
    }
    let laser = settings.incident_energy.as_hartree();
    let thermal = settings.thermal_energy.as_hartree();
    let (stokes, anti_stokes) = positive_band(energy, laser, activity, thermal)?;
    Ok(Some(Line {
        stokes: stokes.map(Channel::from),
        anti_stokes: Channel::from(anti_stokes),
    }))
}

#[derive(Debug)]
struct Computed<R> {
    energy: R,
    power: R,
    photon: R,
}

impl From<Computed<f64>> for Channel {
    fn from(value: Computed<f64>) -> Self {
        Self {
            scattered_energy: Energy::hartree(value.energy),
            power_bohr2_sr: value.power,
            photon_bohr2_sr: value.photon,
        }
    }
}

// Both the kinematic/thermal composition and strength arithmetic are shared
// by f64 and nested duals; the public wrapper alone handles I/O units/types.
fn positive_band<R: Real>(
    energy: R,
    laser: R,
    activity: R,
    thermal: R,
) -> Result<(Option<Computed<R>>, Computed<R>)> {
    let (stokes_weight, anti_weight) = thermal_weights(energy, thermal);
    let stokes = (laser > energy)
        .then(|| channel(energy, laser, laser - energy, activity, Some(stokes_weight)))
        .transpose()?;
    let anti_stokes = channel(energy, laser, laser + energy, activity, anti_weight)?;
    Ok((stokes, anti_stokes))
}

fn channel<R: Real>(
    energy: R,
    laser: R,
    scattered: R,
    activity: R,
    weight: Option<R>,
) -> Result<Computed<R>> {
    if !scattered.value().is_finite() || scattered.value() <= 0. {
        return Err(numeric("scattered photon energy is not representable"));
    }
    let (power, photon) = if activity.value() > 0. {
        weight.map_or((R::ZERO, R::ZERO), |w| {
            strengths(energy, laser, scattered, activity, w)
        })
    } else {
        (R::ZERO, R::ZERO)
    };
    if !power.value().is_finite()
        || !photon.value().is_finite()
        || power.value() < 0.
        || photon.value() < 0.
    {
        return Err(numeric("absolute cross section exceeds the binary64 range"));
    }
    Ok(Computed {
        energy: scattered,
        power,
        photon,
    })
}

// Logarithms of n+1 and n. None is an exactly vanishing anti-Stokes weight.
fn thermal_weights<R: Real>(energy: R, thermal: R) -> (R, Option<R>) {
    if thermal.value() == 0. {
        return (R::ZERO, None);
    }
    let ratio = energy.value() / thermal.value();
    if ratio.is_infinite() {
        return (R::ZERO, None);
    }
    if ratio < f64::MIN_POSITIVE {
        // A subnormal e/kT loses relative precision, even before it rounds to
        // zero. Its correction to -ln(e/kT) is below binary64 resolution.
        let weight = thermal.ln() - energy.ln();
        return (weight, Some(weight));
    }
    let x = energy / thermal;
    let denominator = -(-x).exp_m1();
    let stokes = -denominator.ln();
    (stokes, Some(stokes - x))
}

// Atomic units: s^4*S*b/(90*c^4*e). Log evaluation avoids spurious intermediate
// overflow/underflow. Compute the photon form independently, not 0 * (l/s).
fn strengths<R: Real>(energy: R, laser: R, scattered: R, activity: R, weight: R) -> (R, R) {
    let base = activity.ln()
        - R::from_f64(ANGSTROM4_U_PER_AU_RAMAN.ln())
        - R::from_f64(90_f64.ln() + 4. * SPEED_OF_LIGHT_AU.ln())
        - energy.ln()
        + weight;
    let log_scattered = scattered.ln();
    (
        (base + R::from_f64(4.) * log_scattered).exp(),
        (base + R::from_f64(3.) * log_scattered + laser.ln()).exp(),
    )
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "raman_intensity".into(),
        message: message.into(),
    }
}
fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "raman_intensity".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
