//! The quasi-harmonic approximation: harmonic phonons at several volumes
//! turned into a free energy `F(V, T)` and minimised.
//!
//! # What goes in
//!
//! The caller computes, at each of four or more volumes of the same crystal
//! (each structure relaxed at its volume): the static energy `E(V)` of the
//! primitive cell, and the harmonic thermodynamics of
//! [`super::thermo::harmonic`] on one mesh at one list of temperatures —
//! from [`super::run`], from [`super::regression`], from linear response,
//! wherever. Nothing here calls an engine.
//!
//! # What is computed
//!
//! At each temperature `T` and pressure `p`,
//!
//! ```text
//! G(V; T, p) = E(V) + F_vib(V, T) + p V
//! ```
//!
//! is fitted by the third-order Birch–Murnaghan form of
//! [`qemicore_resource::materials::eos::fit`] (linear least squares in
//! `V^{−2/3}`), whose minimum gives the equilibrium volume `V(T)`, the Gibbs
//! energy and the isothermal bulk modulus `B_T = V ∂²F/∂V²` and its
//! pressure derivative there. The fit refuses a minimum outside the sampled
//! volumes rather than extrapolate, and its residual is reported at every
//! temperature. Then, with no derivative taken across the temperature grid:
//!
//! ```text
//! α     = (∂S/∂V)_T / B_T                 volumetric thermal expansion
//! C_p   = C_v + α² B_T V T
//! γ     = α B_T V / C_v                   thermodynamic Grüneisen parameter
//! ```
//!
//! — the first from `∂²F/∂V∂T = −(∂S/∂V)_T` and the implicit-function
//! theorem on `∂F/∂V = −p`. `S(V)` and `C_v(V)` at fixed `T` are
//! interpolated to `V(T)` by a least-squares polynomial in `V` of degree
//! [`POLYNOMIAL_DEGREE`] (lower with fewer volumes).
//!
//! # What is not here
//!
//! Anharmonicity at fixed volume (phonon–phonon shifts, which
//! [`super::tdep`] addresses), electronic excitations, and any anisotropy:
//! the volume is the only coordinate, so a crystal whose shape changes with
//! temperature is described by its isotropic part only.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_resource::materials::eos;

use super::thermo::Thermodynamics;

/// Degree of the polynomial `S(V)` and `C_v(V)` are interpolated by.
pub const POLYNOMIAL_DEGREE: usize = 3;
/// Pascals per Hartree per Bohr³.
pub const PASCALS_PER_ATOMIC_PRESSURE: f64 = qemicore_common::units::JOULES_PER_HARTREE
    / (qemicore_common::units::METRES_PER_BOHR
        * qemicore_common::units::METRES_PER_BOHR
        * qemicore_common::units::METRES_PER_BOHR);
/// How far two temperature lists may differ, Kelvin, to count as the same.
const TEMPERATURE_MATCH: f64 = 1e-9;

/// One volume of the scan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Volume<'a> {
    /// Volume of the primitive cell, Bohr³.
    pub volume: f64,
    /// Static energy of the primitive cell at that volume, Hartree.
    pub energy: f64,
    /// Harmonic thermodynamics per primitive cell at that volume.
    pub thermodynamics: &'a Thermodynamics,
}

/// What [`run`] is asked for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// External pressure, Hartree per Bohr³. Zero by default.
    pub pressure: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self { pressure: 0.0 }
    }
}

/// The quasi-harmonic state at one temperature, per primitive cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct State {
    /// Temperature, Kelvin.
    pub temperature: f64,
    /// Equilibrium volume `V(T)`, Bohr³.
    pub volume: f64,
    /// Gibbs energy `min_V [E + F_vib + pV]`, Hartree.
    pub gibbs_energy: f64,
    /// Isothermal bulk modulus at `V(T)`, Hartree per Bohr³.
    pub bulk_modulus: f64,
    /// Its pressure derivative.
    pub bulk_derivative: f64,
    /// Volumetric thermal expansion coefficient, per Kelvin.
    pub thermal_expansion: f64,
    /// Vibrational entropy at `V(T)`, Hartree per Kelvin.
    pub entropy: f64,
    /// Heat capacity at constant volume at `V(T)`, Hartree per Kelvin.
    pub heat_capacity_volume: f64,
    /// Heat capacity at constant pressure, Hartree per Kelvin.
    pub heat_capacity_pressure: f64,
    /// Thermodynamic Grüneisen parameter; zero when `C_v` is.
    pub gruneisen: f64,
    /// Root-mean-square residual of the equation-of-state fit, Hartree.
    pub fit_residual: f64,
}

/// What [`run`] returns.
#[derive(Debug, Clone, PartialEq)]
pub struct QuasiHarmonic {
    /// One state per temperature, in the order given.
    pub states: Vec<State>,
    /// The volumes used, Bohr³, in the order given.
    pub volumes: Vec<f64>,
    /// The pressure, Hartree per Bohr³.
    pub pressure: f64,
    /// What the states do not contain.
    pub omitted: Vec<String>,
}

/// What every [`QuasiHarmonic`] leaves out.
pub const OMITTED: [&str; 3] = [
    "anharmonicity at fixed volume: phonon-phonon frequency shifts and lifetimes",
    "electronic excitations: the static energy is the ground state's at every temperature",
    "anisotropy: the volume is the only coordinate; cell shape is fixed by the caller's scan",
];

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "phonons.qha".into(),
        message,
    }
}

/// Least-squares polynomial `Σ c_k t^k` in the centred, scaled variable
/// `t = (V − centre)/scale`, by the normal equations (degree at most three).
struct Polynomial {
    centre: f64,
    scale: f64,
    coefficients: Vec<f64>,
}

impl Polynomial {
    fn fit(xs: &[f64], ys: &[f64], degree: usize) -> Result<Self> {
        let n = xs.len();
        let centre = xs.iter().sum::<f64>() / n as f64;
        let scale = xs
            .iter()
            .map(|x| (x - centre).abs())
            .fold(0.0_f64, f64::max)
            .max(f64::MIN_POSITIVE);
        let terms = degree + 1;
        let mut normal = vec![0.0; terms * terms];
        let mut rhs = vec![0.0; terms];
        for (x, y) in xs.iter().zip(ys) {
            let t = (x - centre) / scale;
            let powers: Vec<f64> = (0..terms)
                .scan(1.0, |power, _| {
                    let current = *power;
                    *power *= t;
                    Some(current)
                })
                .collect();
            for i in 0..terms {
                rhs[i] += powers[i] * y;
                for j in 0..terms {
                    normal[i * terms + j] += powers[i] * powers[j];
                }
            }
        }
        // Gaussian elimination with partial pivoting on a matrix of size ≤ 4.
        let mut a = normal;
        let mut b = rhs;
        for k in 0..terms {
            let pivot = (k..terms)
                .max_by(|&i, &j| a[i * terms + k].abs().total_cmp(&a[j * terms + k].abs()))
                .unwrap_or(k);
            if a[pivot * terms + k].abs() < 1e-14 {
                return Err(invalid(
                    "the volumes do not determine the interpolating polynomial".into(),
                ));
            }
            for j in 0..terms {
                a.swap(k * terms + j, pivot * terms + j);
            }
            b.swap(k, pivot);
            for i in (k + 1)..terms {
                let factor = a[i * terms + k] / a[k * terms + k];
                for j in k..terms {
                    a[i * terms + j] -= factor * a[k * terms + j];
                }
                b[i] -= factor * b[k];
            }
        }
        let mut coefficients = vec![0.0; terms];
        for k in (0..terms).rev() {
            let tail: f64 = ((k + 1)..terms)
                .map(|j| a[k * terms + j] * coefficients[j])
                .sum();
            coefficients[k] = (b[k] - tail) / a[k * terms + k];
        }
        Ok(Self {
            centre,
            scale,
            coefficients,
        })
    }

    fn value(&self, x: f64) -> f64 {
        let t = (x - self.centre) / self.scale;
        self.coefficients
            .iter()
            .rev()
            .fold(0.0, |acc, c| acc * t + c)
    }

    fn slope(&self, x: f64) -> f64 {
        let t = (x - self.centre) / self.scale;
        // Horner on the derivative's coefficients k c_k.
        let mut out = 0.0;
        for (k, c) in self.coefficients.iter().enumerate().skip(1).rev() {
            out = out * t + k as f64 * c;
        }
        out / self.scale
    }
}

/// The quasi-harmonic states at the temperatures of the thermodynamics.
///
/// # Errors
/// [`QError::InvalidInput`] for fewer than four volumes (the
/// Birch–Murnaghan fit's minimum), a volume that is not finite and positive
/// or repeated, a non-finite energy or pressure, thermodynamics at different
/// temperatures, or a volume whose thermodynamics have imaginary modes (its
/// free energy is that of the remaining modes and describes no crystal);
/// [`QError::Numeric`] from the fit when `G(V)` has no minimum inside the
/// sampled volumes at some temperature; [`QError::Cancelled`].
#[allow(
    clippy::too_many_lines,
    reason = "validation, the fit and the derived quantities per temperature"
)]
pub fn run(ctx: &Ctx, volumes: &[Volume<'_>], settings: &Settings) -> Result<QuasiHarmonic> {
    ctx.check_cancelled()?;
    if volumes.len() < eos::MIN_POINTS {
        return Err(invalid(format!(
            "{} volumes; the quasi-harmonic fit needs at least {}",
            volumes.len(),
            eos::MIN_POINTS
        )));
    }
    if !settings.pressure.is_finite() {
        return Err(invalid("the pressure must be finite".into()));
    }
    let temperatures: Vec<f64> = volumes[0]
        .thermodynamics
        .states
        .iter()
        .map(|s| s.temperature)
        .collect();
    for (index, point) in volumes.iter().enumerate() {
        if !(point.volume.is_finite() && point.volume > 0.0 && point.energy.is_finite()) {
            return Err(invalid(format!(
                "volume {index} is not a finite positive volume with a finite energy"
            )));
        }
        let same = point.thermodynamics.states.len() == temperatures.len()
            && point
                .thermodynamics
                .states
                .iter()
                .zip(&temperatures)
                .all(|(s, t)| (s.temperature - t).abs() <= TEMPERATURE_MATCH);
        if !same {
            return Err(invalid(format!(
                "the thermodynamics of volume {index} are not at the temperatures of volume 0"
            )));
        }
        if point.thermodynamics.imaginary_modes > 0 {
            return Err(invalid(format!(
                "volume {index} ({:.4} Bohr^3) has {} imaginary modes on its mesh: its free \
                 energy omits them and the quasi-harmonic minimum would be meaningless",
                point.volume, point.thermodynamics.imaginary_modes
            )));
        }
    }
    let xs: Vec<f64> = volumes.iter().map(|v| v.volume).collect();
    let degree = POLYNOMIAL_DEGREE.min(volumes.len() - 1);
    let mut states = Vec::with_capacity(temperatures.len());
    for (t, temperature) in temperatures.iter().enumerate() {
        ctx.check_cancelled()?;
        let points: Vec<(f64, f64)> = volumes
            .iter()
            .map(|v| {
                (
                    v.volume,
                    v.energy
                        + v.thermodynamics.states[t].free_energy
                        + settings.pressure * v.volume,
                )
            })
            .collect();
        let fitted = eos::fit(&points).map_err(|error| match error {
            QError::Numeric { message, .. } => QError::Numeric {
                operation: "phonons/qha".into(),
                message: format!("at {temperature} K: {message}"),
            },
            other => other,
        })?;
        let volume = fitted.eos.volume;
        let bulk_modulus = fitted.eos.bulk_modulus;
        let entropies: Vec<f64> = volumes
            .iter()
            .map(|v| v.thermodynamics.states[t].entropy)
            .collect();
        let capacities: Vec<f64> = volumes
            .iter()
            .map(|v| v.thermodynamics.states[t].heat_capacity)
            .collect();
        let entropy = Polynomial::fit(&xs, &entropies, degree)?;
        let capacity = Polynomial::fit(&xs, &capacities, degree)?;
        let thermal_expansion = entropy.slope(volume) / bulk_modulus;
        let heat_capacity_volume = capacity.value(volume);
        let heat_capacity_pressure = heat_capacity_volume
            + thermal_expansion * thermal_expansion * bulk_modulus * volume * temperature;
        let gruneisen = if heat_capacity_volume > 0.0 {
            thermal_expansion * bulk_modulus * volume / heat_capacity_volume
        } else {
            0.0
        };
        states.push(State {
            temperature: *temperature,
            volume,
            gibbs_energy: fitted.minimum_energy,
            bulk_modulus,
            bulk_derivative: fitted.eos.bulk_derivative,
            thermal_expansion,
            entropy: entropy.value(volume),
            heat_capacity_volume,
            heat_capacity_pressure,
            gruneisen,
            fit_residual: fitted.residual_rms,
        });
    }
    Ok(QuasiHarmonic {
        states,
        volumes: xs,
        pressure: settings.pressure,
        omitted: OMITTED.iter().map(|s| (*s).to_string()).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cubic_is_interpolated_exactly() {
        let xs = [1.0, 1.5, 2.2, 3.1, 4.0];
        let ys: Vec<f64> = xs
            .iter()
            .map(|x| 2.0 - x + 0.5 * x * x - 0.1 * x * x * x)
            .collect();
        let p = Polynomial::fit(&xs, &ys, 3).expect("fit");
        assert!((p.value(2.5) - (2.0 - 2.5 + 0.5 * 6.25 - 0.1 * 15.625)).abs() < 1e-12);
        assert!((p.slope(2.5) - (-1.0 + 2.5 - 0.3 * 6.25)).abs() < 1e-12);
    }
}
