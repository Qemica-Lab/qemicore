//! Harmonic thermodynamics of a crystal, per primitive cell.
//!
//! Every mode of the mesh is an independent quantum harmonic oscillator, and
//! the Brillouin-zone average is the mean over the mesh points. With
//! `x = ħω / k_B T`:
//!
//! ```text
//! E_zp  = (1/N_q) Σ ½ ħω
//! F(T)  = E_zp + k_B T (1/N_q) Σ ln(1 − e^{−x})
//! U(T)  = E_zp + (1/N_q) Σ ħω / (e^{x} − 1)
//! S(T)  = k_B (1/N_q) Σ [ x / (e^{x} − 1) − ln(1 − e^{−x}) ]
//! C_v(T) = k_B (1/N_q) Σ x² e^{x} / (e^{x} − 1)²
//! ```
//!
//! These are the vibrational parts only, at fixed volume. The static lattice
//! energy is the caller's to add, and nothing here knows about thermal
//! expansion.
//!
//! # Modes that are not oscillators are excluded, and counted
//!
//! Two kinds of mode have no place in those sums:
//!
//! - **Zero modes**: `|ħω|` at or below [`ZERO_WAVENUMBER`]. The three
//!   acoustic modes at Γ are these whenever the mesh contains Γ. They are the
//!   free translation of the crystal, `ln(1 − e^{−x})` diverges for them, and
//!   their weight in the average is `3 / (3 N_prim N_q)`, which vanishes as
//!   the mesh is refined.
//! - **Imaginary modes**: `ħω` below `−`[`ZERO_WAVENUMBER`]. The structure is
//!   not a minimum along them.
//!
//! Both are left out of every sum, as [`crate::thermo`] leaves the imaginary
//! mode of a transition state out, and both are counted on the result. The
//! precedent has a limit that must be said here: a transition state is meant
//! to have its imaginary mode, a crystal is not. Thermodynamic functions
//! returned beside a non-zero [`Thermodynamics::imaginary_modes`] are those of
//! the remaining modes and describe no stable crystal;
//! [`Thermodynamics::unstable`] is the error a caller who needs a stable
//! crystal fails with.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::{BOLTZMANN_HARTREE_PER_KELVIN, WAVENUMBERS_PER_HARTREE};
use qemicore_common::{QError, Result};

use super::mesh::Mesh;

/// Frequency magnitude, in cm⁻¹, at or below which a mode is a zero mode and
/// below whose negative it is imaginary.
///
/// Far above the round-off of an acoustic mode at Γ once the sum rule is
/// imposed (about `1e-5` cm⁻¹) and far below the lowest frequency of any mesh
/// that could be afforded: a mode at this frequency with a sound velocity of
/// 1 km/s has a wavelength of ten million lattice constants.
pub const ZERO_WAVENUMBER: f64 = 1e-2;
/// `ħω / k_B T` above which a mode is frozen out: its thermal terms are below
/// `e^{-700}`, the smallest magnitudes a double holds.
const FROZEN: f64 = 700.0;
/// Largest number of temperatures in one call.
pub const MAX_TEMPERATURES: usize = 100_000;

/// The harmonic thermodynamic functions at one temperature, per primitive
/// cell, vibrational part only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct State {
    /// Temperature, Kelvin.
    pub temperature: f64,
    /// Helmholtz free energy `F`, Hartree, zero-point energy included.
    pub free_energy: f64,
    /// Internal energy `U`, Hartree, zero-point energy included.
    pub internal_energy: f64,
    /// Entropy `S`, Hartree per Kelvin.
    pub entropy: f64,
    /// Heat capacity at constant volume `C_v`, Hartree per Kelvin.
    pub heat_capacity: f64,
}

/// Harmonic thermodynamics from a mesh, and what was left out of it.
#[derive(Debug, Clone, PartialEq)]
pub struct Thermodynamics {
    /// Zero-point energy per primitive cell, Hartree.
    pub zero_point_energy: f64,
    /// One entry per requested temperature, in the order given.
    pub states: Vec<State>,
    /// Modes per primitive cell, `3 N_prim`.
    pub modes: usize,
    /// Mesh points averaged over.
    pub points: usize,
    /// Modes of the mesh excluded as zero modes.
    pub zero_modes: usize,
    /// Modes of the mesh excluded as imaginary.
    pub imaginary_modes: usize,
    /// The most negative frequency among them, Hartree; `None` without one.
    pub lowest_imaginary: Option<f64>,
    /// The threshold used, cm⁻¹.
    pub zero_wavenumber: f64,
    /// What these functions do not contain.
    pub omitted: Vec<String>,
}

impl Thermodynamics {
    /// Fraction of all modes of the mesh that entered the sums.
    #[must_use]
    pub fn included_fraction(&self) -> f64 {
        let all = (self.modes * self.points) as f64;
        (all - (self.zero_modes + self.imaginary_modes) as f64) / all
    }

    /// The error a caller should fail with when the crystal is dynamically
    /// unstable; `None` when no mode of the mesh is imaginary. The functions
    /// stay on this result either way.
    #[must_use]
    pub fn unstable(&self) -> Option<QError> {
        (self.imaginary_modes > 0).then(|| QError::Unsupported {
            what: format!(
                "harmonic thermodynamics of a dynamically unstable crystal: {} of the {} modes \
                 on the mesh are imaginary, the lowest at {:.4}i cm^-1",
                self.imaginary_modes,
                self.modes * self.points,
                -self.lowest_imaginary.unwrap_or(0.0) * WAVENUMBERS_PER_HARTREE
            ),
            hint: Some(
                "relax the structure along the unstable mode, or check the supercell and the \
                 forces; the returned functions exclude these modes"
                    .into(),
            ),
        })
    }
}

/// Harmonic thermodynamic functions per primitive cell at each temperature.
///
/// `zero_wavenumber` is the threshold of the module documentation, in cm⁻¹;
/// [`ZERO_WAVENUMBER`] is the value to pass unless there is a reason.
///
/// # Errors
/// [`QError::InvalidInput`] for a temperature that is negative or not finite,
/// more than [`MAX_TEMPERATURES`] of them, or a threshold that is negative or
/// not finite; [`QError::Cancelled`].
pub fn harmonic(
    ctx: &Ctx,
    mesh: &Mesh,
    temperatures: &[f64],
    zero_wavenumber: f64,
) -> Result<Thermodynamics> {
    ctx.check_cancelled()?;
    let invalid = |field: &str, message: String| QError::InvalidInput {
        field: field.into(),
        message,
    };
    if temperatures.len() > MAX_TEMPERATURES {
        return Err(invalid(
            "phonons.temperatures",
            format!(
                "{} temperatures exceed {MAX_TEMPERATURES}",
                temperatures.len()
            ),
        ));
    }
    if let Some(bad) = temperatures.iter().find(|t| !(t.is_finite() && **t >= 0.0)) {
        return Err(invalid(
            "phonons.temperatures",
            format!("expected finite non-negative temperatures in Kelvin, got {bad}"),
        ));
    }
    if !(zero_wavenumber.is_finite() && zero_wavenumber >= 0.0) {
        return Err(invalid(
            "phonons.zero_wavenumber",
            format!("expected a finite non-negative threshold in cm^-1, got {zero_wavenumber}"),
        ));
    }
    let threshold = zero_wavenumber / WAVENUMBERS_PER_HARTREE;

    let mut real = Vec::with_capacity(mesh.frequencies().len());
    let mut zero_modes = 0;
    let mut imaginary_modes = 0;
    let mut lowest_imaginary: Option<f64> = None;
    for frequency in mesh.frequencies() {
        if *frequency > threshold {
            real.push(*frequency);
        } else if *frequency < -threshold {
            imaginary_modes += 1;
            lowest_imaginary = Some(lowest_imaginary.map_or(*frequency, |l| l.min(*frequency)));
        } else {
            zero_modes += 1;
        }
    }
    let per_point = 1.0 / mesh.points.len() as f64;
    let zero_point_energy = per_point * real.iter().map(|w| 0.5 * w).sum::<f64>();

    let mut states = Vec::with_capacity(temperatures.len());
    for temperature in temperatures {
        ctx.check_cancelled()?;
        let kt = BOLTZMANN_HARTREE_PER_KELVIN * temperature;
        let mut state = State {
            temperature: *temperature,
            free_energy: zero_point_energy,
            internal_energy: zero_point_energy,
            entropy: 0.0,
            heat_capacity: 0.0,
        };
        if kt > 0.0 {
            let (mut logarithm, mut thermal, mut entropy, mut capacity) = (0.0, 0.0, 0.0, 0.0);
            for quantum in &real {
                let x = quantum / kt;
                if x > FROZEN {
                    // Every thermal term is below `e^{-700}`; skipping the
                    // mode also keeps `x · 0` from being formed with an
                    // overflowed `x`.
                    continue;
                }
                // `1 − e^{−x}` and `e^{x} − 1` through `exp_m1`: a soft mode
                // at high temperature has `x` near zero, where the plain
                // forms lose their digits to cancellation.
                let depleted = -(-x).exp_m1();
                let log_term = depleted.ln();
                let occupation = 1.0 / x.exp_m1();
                logarithm += log_term;
                thermal += quantum * occupation;
                entropy += x * occupation - log_term;
                // `x² e^{x}/(e^{x} − 1)²` written with `e^{−x}`, which cannot
                // overflow for a stiff mode at low temperature.
                capacity += x * x * (-x).exp() / (depleted * depleted);
            }
            state.free_energy += kt * per_point * logarithm;
            state.internal_energy += per_point * thermal;
            state.entropy = BOLTZMANN_HARTREE_PER_KELVIN * per_point * entropy;
            state.heat_capacity = BOLTZMANN_HARTREE_PER_KELVIN * per_point * capacity;
        }
        states.push(state);
    }
    Ok(Thermodynamics {
        zero_point_energy,
        states,
        modes: mesh.modes,
        points: mesh.points.len(),
        zero_modes,
        imaginary_modes,
        lowest_imaginary,
        zero_wavenumber,
        omitted: super::omitted(),
    })
}
