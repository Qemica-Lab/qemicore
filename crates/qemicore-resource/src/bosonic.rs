//! What the vibrational quantum solvers cost: product-formula steps and
//! T gates for a bosonic Hamiltonian on qubits, and the photonic device and
//! sample count for a vibronic profile by Gaussian boson sampling.
//!
//! # Bosonic Hamiltonian simulation
//!
//! `qemicore_opt::anharmonic::bosonic_resource` stops at the Pauli-term count:
//! it has no commutator norms and no synthesis model. This module supplies
//! both, for the encoded operator `qemicore_qir::vibrational::encode` builds.
//!
//! - **Steps** — [`crate::dynamics::run`] on the encoded Pauli sum: the
//!   commutator sums `S₁` (exact) and `S₂` (bounded) of Childs, Su, Tran,
//!   Wiebe and Zhu (2021) over its terms, and the step count guaranteeing an
//!   operator-norm error `ε_T` over the time `t`. Units are the
//!   Hamiltonian's: in cm⁻¹, `t` is in cm and `E·t` a phase.
//! - **T gates** — each Pauli exponential is one `Rz` conjugated by Cliffords.
//!   Synthesising `N_R` rotations to a total error `ε_S` costs
//!   `1.15 log₂(N_R/ε_S) + 9.2` T gates each: Campbell (2022) Eq. (F4), the
//!   model [`crate::hubbard::trotter`] uses, there written per step with
//!   `Δ_HT·t` as the budget. The total error of the evolution is then at most
//!   `ε_T + ε_S` (triangle inequality).
//! - **The time a resolution needs** — [`time_for_resolution`]: resolving two
//!   lines `Δν` apart from a time series takes `t ≥ 2π/Δν`, the Fourier
//!   limit. A definition, stated so the caller does not invent one.
//!
//! # Gaussian boson sampling for a vibronic profile
//!
//! The device of `qemicore_qir::vibronic::Device` (Huh *et al.* 2015):
//! [`photonic`] reports its optical modes, the squeezing of each in decibels
//! (`20 log₁₀(e)·|r|`), the input displacements, the mean photon number at the
//! detectors, and the **samples** for a histogram of `B` bins whose every bin
//! is within `ε` of its probability with probability `1 − η`: Hoeffding's
//! inequality per bin and a union bound over the bins,
//! `S = ⌈ln(2B/η)/(2ε²)⌉` (Hoeffding 1963). It needs no property of the
//! distribution, which is why it is a bound and not an estimate.
//!
//! # What is not here
//!
//! - Error correction and physical qubits for the bosonic simulation: the
//!   logical T count goes to [`crate::qec`] like any other.
//! - Optical loss, detector efficiency and photon-number resolution limits:
//!   the device is ideal. A lossy device samples a different distribution,
//!   and no correction for it is modelled.
//! - Term grouping or ordering that would lower the step count.

use qemicore_common::{QError, Result};
use qemicore_ops::{PauliString, PauliSum};
use qemicore_qir::vibronic::Device;

use crate::dynamics::{self, Dynamics, Order};

/// Slope of the synthesis cost: Campbell (2022) Eq. (F4).
pub const SYNTHESIS_SLOPE: f64 = 1.15;

/// Offset of the synthesis cost: Campbell (2022) Eq. (F4).
pub const SYNTHESIS_OFFSET: f64 = 9.2;

/// Default failure probability of the histogram guarantee.
pub const DEFAULT_FAILURE_PROBABILITY: f64 = 0.05;

/// What a bosonic simulation is asked to do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Evolution time, in the inverse of the Hamiltonian's energy unit.
    pub time: f64,
    /// Operator-norm error of the product formula.
    pub trotter_error: f64,
    /// Total operator-norm error spent on rotation synthesis.
    pub synthesis_error: f64,
    /// Product-formula order.
    pub order: Order,
}

/// The cost of evolving under an encoded bosonic Hamiltonian.
#[derive(Debug, Clone, PartialEq)]
pub struct Cost {
    /// Qubits of the encoding.
    pub qubits: usize,
    /// Non-identity Pauli strings.
    pub terms: usize,
    /// `Σ|c_P|` over the non-identity strings.
    pub one_norm: f64,
    /// The step bound, with its commutator sums.
    pub dynamics: Dynamics,
    /// Pauli rotations of the whole evolution.
    pub rotations: u64,
    /// T gates per synthesised rotation.
    pub t_per_rotation: f64,
    /// T gates of the whole evolution, rounded up.
    pub t_count: u64,
    /// Total error guaranteed, `ε_T + ε_S`.
    pub total_error: f64,
    /// The formulas and what they omit.
    pub model: String,
}

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

/// `2π/Δν`: the evolution time that resolves lines `resolution` apart.
///
/// # Errors
/// [`QError::InvalidInput`] for a resolution that is not positive and finite.
pub fn time_for_resolution(resolution: f64) -> Result<f64> {
    if !(resolution.is_finite() && resolution > 0.0) {
        return Err(invalid(
            "bosonic.resolution",
            format!("resolution {resolution} must be positive and finite"),
        ));
    }
    Ok(2.0 * std::f64::consts::PI / resolution)
}

/// Steps and T gates for evolving under the encoded bosonic Hamiltonian
/// `h`.
///
/// # Errors
/// [`QError::InvalidInput`] for a synthesis error outside `(0, 1)` and the
/// refusals of [`crate::dynamics::run`]; [`QError::Unsupported`] when the T
/// count leaves `u64`.
pub fn run(h: &PauliSum, settings: &Settings) -> Result<Cost> {
    if !(settings.synthesis_error.is_finite()
        && settings.synthesis_error > 0.0
        && settings.synthesis_error < 1.0)
    {
        return Err(invalid(
            "bosonic.synthesis_error",
            format!(
                "synthesis error {} must lie in (0, 1)",
                settings.synthesis_error
            ),
        ));
    }
    let dynamics = dynamics::run(
        h,
        dynamics::Settings {
            time: settings.time,
            error: settings.trotter_error,
            order: settings.order,
        },
    )?;
    let identity = h.coefficient(&PauliString::IDENTITY);
    let terms = h.len() - usize::from(identity.abs() > 0.0);
    let one_norm = h.one_norm() - identity.abs();
    // The identity is a global phase: not a rotation. dynamics::run counts
    // every term, so the count is rebuilt over the non-identity strings.
    let terms_u = terms as u64;
    let rotations = match settings.order {
        Order::First => dynamics.steps.saturating_mul(terms_u),
        Order::Second => dynamics
            .steps
            .saturating_mul((2 * terms_u).saturating_sub(1)),
    };
    #[expect(
        clippy::cast_precision_loss,
        reason = "a rotation count past 2^53 is already a refusal-sized plan"
    )]
    let n_r = rotations as f64;
    let t_per_rotation =
        SYNTHESIS_SLOPE * (n_r.max(1.0) / settings.synthesis_error).log2() + SYNTHESIS_OFFSET;
    let t_total = (n_r * t_per_rotation).ceil();
    if !(t_total.is_finite() && t_total < 1.8e19) {
        return Err(QError::Unsupported {
            what: format!("a T count of {t_total:.3e}"),
            hint: Some("shorten the time or loosen the errors".into()),
        });
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "checked finite, non-negative and below u64::MAX above"
    )]
    let t_count = t_total as u64;
    let total_error = settings.trotter_error + settings.synthesis_error;
    let model = format!(
        "{} bound of qemicore_resource::dynamics on the encoded operator ({} qubits, {terms} \
         non-identity strings, one-norm {one_norm:.6e}): {} steps for operator-norm error \
         {:.3e} over t = {:.6e} (Childs, Su, Tran, Wiebe, Zhu 2021). {rotations} Pauli \
         rotations, each synthesised with 1.15 log2(N_R/eps_S) + 9.2 = {t_per_rotation:.3} T \
         gates for a total synthesis error eps_S = {:.3e} (Campbell 2022 Eq. (F4), the model \
         of hubbard::trotter); {t_count} T gates; total error <= eps_T + eps_S = \
         {total_error:.3e}. The identity term is a global phase and costs nothing. NOT \
         included: Clifford gates, routing, error correction, state preparation and \
         measurement; term grouping that would lower the step count.",
        match settings.order {
            Order::First => "First-order",
            Order::Second => "Second-order",
        },
        h.qubits(),
        dynamics.steps,
        settings.trotter_error,
        settings.time,
        settings.synthesis_error,
    );
    Ok(Cost {
        qubits: h.qubits(),
        terms,
        one_norm,
        dynamics,
        rotations,
        t_per_rotation,
        t_count,
        total_error,
        model,
    })
}

/// What the sampled histogram must achieve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhotonicSettings {
    /// Largest absolute error of any bin's probability.
    pub histogram_error: f64,
    /// Probability that some bin misses it.
    pub failure_probability: f64,
    /// Number of bins of the histogram.
    pub bins: usize,
}

/// A photonic device and the samples it must deliver.
#[derive(Debug, Clone, PartialEq)]
pub struct Photonic {
    /// Optical modes: one per vibrational mode.
    pub modes: usize,
    /// Squeezing per mode in dB of quadrature variance.
    pub squeezing_db: Vec<f64>,
    /// The largest of them.
    pub max_squeezing_db: f64,
    /// Coherent amplitude of each input before its squeezer.
    pub input_displacement: Vec<f64>,
    /// Mean photons at the detectors per shot.
    pub mean_photons: f64,
    /// Samples for the histogram guarantee.
    pub samples: u64,
    /// The formulas and what they omit.
    pub model: String,
}

/// The device and sample count for a vibronic histogram.
///
/// # Errors
/// [`QError::InvalidInput`] for an error or failure probability outside
/// `(0, 1)` or no bins.
pub fn photonic(device: &Device, settings: &PhotonicSettings) -> Result<Photonic> {
    let unit = |x: f64| x.is_finite() && x > 0.0 && x < 1.0;
    if !unit(settings.histogram_error) || !unit(settings.failure_probability) || settings.bins == 0
    {
        return Err(invalid(
            "bosonic.photonic",
            "the histogram error and failure probability must lie in (0, 1), with at least \
             one bin",
        ));
    }
    #[expect(clippy::cast_precision_loss, reason = "a bin count is far below 2^53")]
    let bins = settings.bins as f64;
    let eps = settings.histogram_error;
    let raw = ((2.0 * bins / settings.failure_probability).ln() / (2.0 * eps * eps)).ceil();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "positive, and below 1e19 for any error above 1e-9"
    )]
    let samples = raw.min(1.8e19) as u64;
    let squeezing_db = device.squeezing_db();
    let max_squeezing_db = squeezing_db.iter().fold(0.0_f64, |a, b| a.max(*b));
    let mean_photons = device.mean_photons();
    let model = format!(
        "Gaussian boson sampler of Huh et al. (2015) Eq. (19)-(20): {} modes, squeezing r_k = \
         ln sigma_k of the scaled Duschinsky matrix (largest {max_squeezing_db:.3} dB), \
         squeezed coherent inputs, interferometer C_L, photon-number-resolving detection; \
         {mean_photons:.4} photons per shot on average. Samples S = ceil(ln(2B/eta)/(2 \
         eps^2)) = {samples} for every one of B = {} bins within eps = {eps:.3e} with \
         probability 1 - eta = {:.4} (Hoeffding 1963, union bound). NOT included: optical \
         loss, detector efficiency and dark counts, finite photon-number resolution, hot \
         bands and Herzberg-Teller intensities.",
        device.modes(),
        settings.bins,
        1.0 - settings.failure_probability,
    );
    Ok(Photonic {
        modes: device.modes(),
        squeezing_db,
        max_squeezing_db,
        input_displacement: device.input_displacement.clone(),
        mean_photons,
        samples,
        model,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::ctx::Ctx;
    use qemicore_ops::{Complex, Pauli};
    use qemicore_tensor::dense::Matrix;

    fn toy() -> PauliSum {
        let mut h = PauliSum::new(2).unwrap();
        h.add(PauliString::IDENTITY, Complex::real(2000.0));
        h.add(PauliString::single(0, Pauli::Z), Complex::real(-800.0));
        h.add(PauliString::single(1, Pauli::Z), Complex::real(-650.0));
        let mut xx = PauliString::single(0, Pauli::X);
        xx.x |= 2;
        h.add(xx, Complex::real(30.0));
        h
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "rounding small positive test figures"
    )]
    fn the_t_count_is_rotations_times_the_synthesis_cost() {
        let h = toy();
        let cost = run(
            &h,
            &Settings {
                time: 0.01,
                trotter_error: 1e-3,
                synthesis_error: 1e-3,
                order: Order::Second,
            },
        )
        .unwrap();
        assert_eq!(cost.terms, 3, "the identity is not a rotation");
        assert_eq!(cost.rotations, cost.dynamics.steps * 5);
        let expected = 1.15 * (cost.rotations as f64 / 1e-3).log2() + 9.2;
        assert!((cost.t_per_rotation - expected).abs() < 1e-12);
        assert_eq!(
            cost.t_count,
            (cost.rotations as f64 * expected).ceil() as u64
        );
        assert!((cost.one_norm - 1480.0).abs() < 1e-9);
        assert!(cost.model.contains("NOT included"));
    }

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "rounding small positive test figures"
    )]
    fn resolution_and_samples_are_the_stated_formulas() {
        let t = time_for_resolution(1.0).unwrap();
        assert!((t - 2.0 * std::f64::consts::PI).abs() < 1e-15);
        assert!(time_for_resolution(0.0).is_err());
        let ctx = Ctx::new();
        let device = Device::new(
            &ctx,
            &[1000.0, 1500.0],
            &[900.0, 1600.0],
            &Matrix::identity(2),
            &[0.5, 0.2],
        )
        .unwrap();
        let p = photonic(
            &device,
            &PhotonicSettings {
                histogram_error: 0.01,
                failure_probability: 0.05,
                bins: 20,
            },
        )
        .unwrap();
        let expected = ((2.0 * 20.0 / 0.05_f64).ln() / (2.0 * 1e-4)).ceil() as u64;
        assert_eq!(p.samples, expected);
        assert_eq!(p.modes, 2);
        let r = 0.5 * (1600.0_f64 / 1500.0).ln();
        assert!(
            p.squeezing_db
                .iter()
                .any(|db| (db - 20.0 * std::f64::consts::LOG10_E * r).abs() < 1e-10)
        );
        assert!(
            photonic(
                &device,
                &PhotonicSettings {
                    histogram_error: 0.0,
                    failure_probability: 0.05,
                    bins: 1
                }
            )
            .is_err()
        );
    }
}
