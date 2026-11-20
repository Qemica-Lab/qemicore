//! Forces from a learned rung: the nuclear gradient of the correction, and
//! an interval on it measured on held-out gradients.
//!
//! # The gradient
//!
//! The rung's correction is a function of the descriptor, `Δ̂(x(R))`, and
//! its nuclear gradient is the chain rule through the caller's descriptor
//! Jacobian `J = ∂x/∂R` (one row per Cartesian coordinate, as
//! [`super::descriptor::Descriptor::jacobian`] lays it out):
//!
//! ```text
//! ∂Δ̂/∂R_c = Σ_k J_ck ∂Δ̂/∂x_k
//! ```
//!
//! `∂Δ̂/∂x` is [`Fit::gradient`]: the gradient of the posterior mean, and,
//! under [`Score::Normalised`], less the bias times the gradient of the
//! predictive deviation, since the correction is then `mean − b·deviation`.
//! It is the derivative of exactly the number [`super::rung`] reports, so it
//! agrees with finite differences of that number to rounding; it is the same
//! kernel algebra by which derivative observations enter training, read in
//! the other direction. Because the descriptor is invariant under rigid
//! motion, its Jacobian annihilates rigid translations and rotations, and the
//! gradient carries no net force and no net torque.
//!
//! # Why the energy interval does not transfer, and what is reported
//!
//! The conformal interval of [`super::calibrate`] bounds the error of the
//! *value* of the correction at an exchangeable configuration. It says
//! nothing about the error of its slope: a small-amplitude error that
//! oscillates quickly is consistent with any bound on values and has
//! arbitrarily large derivatives. A force interval has to be measured on
//! forces. When every held-out record carries gradients at both levels and
//! its descriptor Jacobian, [`run`] measures it the way the energy interval
//! is measured: for each held-out configuration the score is the Euclidean
//! norm over its Cartesian coordinates of predicted minus reference
//! gradient of the correction, and the radius at coverage `c` is the
//! `⌈c(n + 1)⌉`-th smallest score, from the crate's split-conformal
//! estimator with its bias pinned to zero (as the envelope threshold is). An
//! exchangeable configuration's whole gradient error then lies in that ball
//! with probability at least `c`, marginally; each component's error is
//! bounded by the same radius. The norm is rotation-invariant, so the
//! interval does not depend on how a molecule is oriented. A configuration
//! is the unit of exchangeability, which is why its components are pooled
//! into one score rather than ranked as separate observations.
//!
//! The coordinates are whatever the Jacobian's rows are taken with respect
//! to: Cartesian for forces, or any other set (a bond length, say) for which
//! the caller supplies gradients at both levels; the norm and the radius are
//! then in that coordinate's units, and the rotation-invariance above is a
//! property of Cartesian coordinates only.
//!
//! When the held-out records carry no gradients, the gradient is still
//! returned and the interval is [`ForceInterval::Uncalibrated`] with that
//! reason: no force interval is fabricated from the energy one.
//!
//! The estimator has no force unit. The score is the norm in Hartree per
//! Bohr read as a dimensionless number, and the dimensionless tag keeps the
//! estimator from ever converting it into an energy term.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::EstimatorRecord;
use qemicore_common::{QError, Result};
use serde::{Deserialize, Serialize};

use super::calibrate::{Calibration, Domain, METHOD, ORIGIN, Score};
use super::gp::Fit;
use super::{MAX_FEATURES, MAX_RECORDS, invalid, too_large};
use crate::estimator::split::{Observation, Source, SplitEstimator};
use crate::estimator::{self, ResidualUnits};

/// Quantity the force interval is about.
pub const QUANTITY: &str =
    "Euclidean norm of the Cartesian gradient error of E_high - E_low, Hartree per Bohr";
/// Most Cartesian coordinates a query or record may have.
pub const MAX_COORDINATES: usize = 3 * MAX_FEATURES;

/// One held-out configuration with its gradients.
#[derive(Debug, Clone, Copy)]
pub struct HeldGradient<'a> {
    /// Its identity, the one its energy sample carries.
    pub id: &'a str,
    /// Its descriptor.
    pub features: &'a [f64],
    /// `∂x/∂R`, row-major, one row per Cartesian coordinate.
    pub jacobian: &'a [f64],
    /// The reference `∇_R(E_high − E_low)`, Hartree per Bohr.
    pub reference: &'a [f64],
}

/// The force error measured at one held-out configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForceSample {
    /// The record's identity.
    pub id: String,
    /// Euclidean norm of predicted minus reference gradient, Hartree per
    /// Bohr.
    pub error: f64,
    /// Largest absolute component of that error.
    pub largest_component: f64,
    /// Cartesian coordinates.
    pub coordinates: usize,
}

/// The measured force interval, with the samples it replays from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForceCalibration {
    /// Nominal coverage.
    pub coverage: f64,
    /// Radius of the ball, Hartree per Bohr.
    pub radius: f64,
    /// One sample per held-out configuration, in the calibration's order.
    pub samples: Vec<ForceSample>,
    /// The estimator call that produced the radius.
    pub record: EstimatorRecord,
}

impl ForceCalibration {
    /// Recompute the radius and record from the stored samples and require
    /// both to be bit for bit what is stored.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when they are not, and whatever the
    /// estimator refuses.
    pub fn replay(&self, ctx: &Ctx, domain: &Domain) -> Result<()> {
        let (radius, record) = measure(ctx, domain, self.coverage, &self.samples)?;
        if radius.to_bits() != self.radius.to_bits() || record != self.record {
            return Err(invalid(
                "forces",
                "the stored radius or estimator record is not what the stored samples give",
            ));
        }
        Ok(())
    }

    /// The interval a prediction carries.
    #[must_use]
    pub fn interval(&self) -> ForceInterval {
        ForceInterval::Calibrated {
            radius: self.radius,
            coverage: self.coverage,
            held_out: self.samples.len(),
        }
    }
}

/// The interval on a predicted gradient.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ForceInterval {
    /// A ball about the predicted gradient of the correction, measured on
    /// held-out gradients.
    Calibrated {
        /// Radius, Hartree per Bohr, in the Euclidean norm over all
        /// Cartesian components.
        radius: f64,
        /// Nominal marginal coverage.
        coverage: f64,
        /// Held-out configurations it was measured on.
        held_out: usize,
    },
    /// No interval: the reason none was measured.
    Uncalibrated {
        /// Why.
        reason: String,
    },
}

/// Refuse a Jacobian that cannot belong to a descriptor of length `d`;
/// the number of its rows otherwise.
pub(crate) fn check_jacobian(jacobian: &[f64], d: usize) -> Result<usize> {
    if d == 0 || jacobian.is_empty() || !jacobian.len().is_multiple_of(d) {
        return Err(invalid(
            "jacobian",
            format!(
                "{} entries do not form rows of descriptor length {d}",
                jacobian.len()
            ),
        ));
    }
    let coordinates = jacobian.len() / d;
    if coordinates > MAX_COORDINATES {
        return Err(too_large(format!(
            "a Jacobian of {coordinates} rows; the ceiling is {MAX_COORDINATES}"
        )));
    }
    if jacobian.iter().any(|value| !value.is_finite()) {
        return Err(invalid("jacobian", "a non-finite Jacobian entry"));
    }
    Ok(coordinates)
}

/// `∂Δ̂/∂R`: the nuclear gradient of the correction the rung reports, in
/// Hartree per Bohr, one entry per row of `jacobian`.
///
/// # Errors
/// [`QError::InvalidInput`] for a descriptor or Jacobian of the wrong shape
/// or with a non-finite entry, and for a non-finite result;
/// [`QError::Unsupported`] past [`MAX_COORDINATES`].
pub fn gradient(
    fit: &Fit,
    calibration: &Calibration,
    features: &[f64],
    jacobian: &[f64],
) -> Result<Vec<f64>> {
    let d = fit.feature_count;
    check_jacobian(jacobian, d)?;
    let slope = fit.gradient(features)?;
    let along: Vec<f64> = match calibration.score {
        Score::Absolute => slope.mean,
        Score::Normalised => slope
            .mean
            .iter()
            .zip(&slope.deviation)
            .map(|(m, s)| m - calibration.bias * s)
            .collect(),
    };
    let result: Vec<f64> = jacobian
        .chunks_exact(d)
        .map(|row| super::kernel::dot(row, &along))
        .collect();
    if result.iter().any(|value| !value.is_finite()) {
        return Err(invalid("jacobian", "the gradient is not finite"));
    }
    Ok(result)
}

/// Measure the force interval of a fit on held-out gradients.
///
/// `held` must hold one entry per held-out energy sample of `calibration`,
/// in the same order and under the same identities: the force interval is
/// a statement about the same configurations as the energy interval.
///
/// # Errors
/// [`QError::InvalidInput`] for held-out gradients that do not match the
/// calibration's records, a Jacobian or reference of the wrong shape, a
/// non-finite number, a coverage outside `(0, 1)`, and a held-out set too
/// small for the coverage, which the estimator refuses by its own rule;
/// [`QError::Unsupported`] past [`MAX_RECORDS`] or [`MAX_COORDINATES`]; and
/// the context's memory and cancellation refusals.
pub fn run(
    ctx: &Ctx,
    fit: &Fit,
    calibration: &Calibration,
    domain: &Domain,
    held: &[HeldGradient<'_>],
    coverage: f64,
) -> Result<ForceCalibration> {
    ctx.check_cancelled()?;
    domain.validate()?;
    if held.len() > MAX_RECORDS {
        return Err(too_large(format!(
            "{} held-out gradients; the ceiling is {MAX_RECORDS}",
            held.len()
        )));
    }
    if held.len() != calibration.held_out.len()
        || held
            .iter()
            .zip(&calibration.held_out)
            .any(|(record, sample)| record.id != sample.id)
    {
        return Err(invalid(
            "forces",
            format!(
                "{} held-out gradients for {} held-out energy samples; one per sample, in \
                 order and under the same identities",
                held.len(),
                calibration.held_out.len()
            ),
        ));
    }
    let mut samples = Vec::with_capacity(held.len());
    for record in held {
        ctx.check_cancelled()?;
        let coordinates = check_jacobian(record.jacobian, fit.feature_count)?;
        if record.reference.len() != coordinates
            || record.reference.iter().any(|value| !value.is_finite())
        {
            return Err(invalid(
                "forces",
                format!(
                    "record {:?}: {} reference gradient components for {coordinates} \
                     Jacobian rows, or a non-finite one",
                    record.id,
                    record.reference.len()
                ),
            ));
        }
        let predicted = gradient(fit, calibration, record.features, record.jacobian)?;
        let (mut sum, mut largest) = (0.0, 0.0_f64);
        for (p, r) in predicted.iter().zip(record.reference) {
            let error = p - r;
            sum += error * error;
            largest = largest.max(error.abs());
        }
        samples.push(ForceSample {
            id: record.id.to_string(),
            error: sum.sqrt(),
            largest_component: largest,
            coordinates,
        });
    }
    let (radius, record) = measure(ctx, domain, coverage, &samples)?;
    Ok(ForceCalibration {
        coverage,
        radius,
        samples,
        record,
    })
}

/// The estimator call shared by [`run`] and [`ForceCalibration::replay`].
fn measure(
    ctx: &Ctx,
    domain: &Domain,
    coverage: f64,
    samples: &[ForceSample],
) -> Result<(f64, EstimatorRecord)> {
    if samples.is_empty() {
        return Err(invalid("forces", "no held-out gradients"));
    }
    if samples
        .iter()
        .any(|sample| !(sample.error.is_finite() && sample.error >= 0.0))
    {
        return Err(invalid("forces", "a force error that is not a finite norm"));
    }
    let levels = domain.levels();
    let origin = [Observation {
        id: ORIGIN,
        residual: 0.0,
    }];
    let held: Vec<Observation<'_>> = samples
        .iter()
        .map(|sample| Observation {
            id: &sample.id,
            residual: sample.error,
        })
        .collect();
    let split = SplitEstimator::new(
        ctx,
        Source {
            training: &origin,
            calibration: &held,
            dataset: &domain.dataset,
            engine: &domain.engine,
            method: METHOD,
            basis: &levels,
            reference: &domain.high_level,
            quantity: QUANTITY,
            system_class: &domain.system_class,
            units: ResidualUnits::Dimensionless,
        },
    )?;
    let estimate =
        estimator::estimate(ctx, &split, &split.request(coverage)).map_err(
            |error| match error {
                QError::InvalidInput { message, .. } => invalid(
                    "forces",
                    format!(
                        "{} held-out gradients at coverage {coverage}: {message}. The \
                     ceil(c*(n+1))-th smallest of n scores must exist",
                        samples.len()
                    ),
                ),
                other => other,
            },
        )?;
    if estimate.prediction().median != 0.0 {
        return Err(QError::Internal {
            location: "learned::forces".into(),
            message: "the force estimator's bias is not pinned to zero".into(),
        });
    }
    Ok((estimate.prediction().half_width, estimate.record().clone()))
}
