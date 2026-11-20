//! Is a query exchangeable with the held-out records? Two conformal tests,
//! reported on every prediction.
//!
//! # Why a test, and what it can and cannot see
//!
//! The interval of [`super::calibrate`] covers with probability `c` a new
//! configuration that is **exchangeable** with the held-out records: its
//! joint distribution with them is unchanged by permuting the lot. That is a
//! premise, and nothing about one configuration can prove it. What can be
//! done is to test it against the alternative that matters most for a
//! learned rung, covariate shift: the query was not drawn as the held-out
//! records were. Under exchangeability a conformal p-value is
//! super-uniform, `Pr{p ≤ t} ≤ t` for every `t` (Shafer and Vovk 2008), so a
//! query whose p-value is at most a level `α` is declared not exchangeable
//! and loses its interval, and an exchangeable one is wrongly dropped with
//! probability at most `α`. A query that passes is *not shown* exchangeable;
//! it is one the test could not tell apart. Shift in the correction itself at
//! an unchanged descriptor (another level of theory, another engine build) is
//! invisible to any test of the descriptor.
//!
//! # The two tests
//!
//! 1. **The envelope, as a p-value.** The envelope statistic `v` of
//!    [`super::calibrate`] (the share of prior variance the training set
//!    leaves unexplained) is a function of a configuration given the
//!    training set, so the held-out values and the query's are exchangeable
//!    when the configurations are, and
//!
//!    ```text
//!    p_env = (1 + #{i : vᵢ ≥ v_q}) / (n + 1)
//!    ```
//!
//!    is a conformal p-value. The existing envelope **is** this test: with
//!    `m = #{i : vᵢ ≥ τ}` held-out values at or above the threshold `τ`, a
//!    query passes `v_q ≤ τ` exactly when `p_env > m/(n + 1)`, and
//!    `m/(n + 1) ≤ 1 − q` for the keep probability `q`. This needs only what
//!    every rung file already stores, so it is reported for every rung,
//!    including those written before this module existed.
//! 2. **Nearest held-out neighbour, full conformal.** The envelope measures
//!    distance from the *training* set. A query close to training data but
//!    far from every held-out record (a region the calibration never
//!    measured, as when a caller calibrates on a narrower population than it
//!    trained on) passes it, and the interval there is a statement about
//!    other configurations. The second test uses the held-out descriptors
//!    themselves. In the bag `B` of the `n` held-out descriptors and the
//!    query, each member's score is its Euclidean distance to the nearest
//!    *other* member, a symmetric function of the bag, and
//!
//!    ```text
//!    p_nn = #{z ∈ B : α(z) ≥ α(q)} / (n + 1)
//!    ```
//!
//!    (the query counted) is a full-conformal p-value (Vovk, Gammerman and
//!    Shafer 2005). Adding the query can only shorten a held-out record's
//!    distance, `α(xᵢ) = min(dᵢ, |xᵢ − q|)` with `dᵢ` its distance within the
//!    held-out set, so a query costs `O(n·d)` after `dᵢ` is computed once.
//!    It needs the held-out descriptors, which a rung stores in a
//!    [`Reference`] when trained with them; a rung without one reports the
//!    first test only and says so.
//!
//! Both tests run at level `1 − q` (the default `0.05`): the condition that
//! the envelope's order statistic exists, `(1 − q)(n + 1) ≥ 1`, is the
//! condition that a p-value of `1/(n + 1)` can reach the level, so any
//! held-out set the envelope accepts gives the second test the power to
//! reject. An exchangeable query passes both with probability at least
//! `1 − 2(1 − q)` by the union bound; it passes the envelope, passes this
//! test and is covered with probability at least `c − 2(1 − q)`.
//!
//! The distance is the plain Euclidean one in descriptor units. Any fixed
//! metric gives a valid p-value; the metric decides only which departures
//! the test sees well.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;
use serde::{Deserialize, Serialize};

use super::calibrate::Calibration;
use super::gp::Fit;
use super::{MAX_FEATURES, invalid, too_large};

/// Name of the descriptor-space test.
pub const TEST: &str = "nearest held-out neighbour, full-conformal p-value";
/// Most held-out descriptors a [`Reference`] holds: building it compares
/// every pair.
pub const MAX_REFERENCE: usize = 4096;

/// The held-out descriptors the second test compares a query with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    /// Length of a descriptor.
    pub feature_count: usize,
    /// The held-out descriptors, row-major, in the order of the
    /// calibration's held-out samples.
    pub features: Vec<f64>,
    /// The level at or below which a p-value declares a query not
    /// exchangeable.
    pub level: f64,
}

/// What the two tests found at one query.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Exchangeability {
    /// Conformal p-value of the envelope statistic among the held-out
    /// values: `(1 + #{vᵢ ≥ v_q})/(n + 1)`.
    pub envelope_p_value: f64,
    /// `m/(n + 1)`: the envelope drops the query exactly when
    /// `envelope_p_value` is at most this.
    pub envelope_level: f64,
    /// Distance from the query to the nearest held-out descriptor, when the
    /// rung stores them.
    pub nearest_distance: Option<f64>,
    /// Full-conformal nearest-neighbour p-value, when the rung stores the
    /// held-out descriptors.
    pub descriptor_p_value: Option<f64>,
    /// The level of that test.
    pub descriptor_level: Option<f64>,
    /// Neither test rejects.
    pub exchangeable: bool,
}

impl Exchangeability {
    /// Whether the envelope test passes.
    #[must_use]
    pub fn envelope_passes(&self) -> bool {
        self.envelope_p_value > self.envelope_level
    }

    /// Whether the descriptor-space test passes; `true` when it was not run.
    #[must_use]
    pub fn descriptor_passes(&self) -> bool {
        match (self.descriptor_p_value, self.descriptor_level) {
            (Some(p), Some(level)) => p > level,
            _ => true,
        }
    }
}

/// A [`Reference`] with each held-out record's distance to its nearest
/// held-out neighbour, ready to test queries.
#[derive(Debug, Clone, PartialEq)]
pub struct Prepared {
    reference: Reference,
    nearest: Vec<f64>,
}

impl Prepared {
    /// The reference it was built from.
    #[must_use]
    pub fn reference(&self) -> &Reference {
        &self.reference
    }

    /// The nearest-neighbour p-value of a query and its distance to the
    /// nearest held-out descriptor.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a descriptor of the wrong length or
    /// with a non-finite entry.
    pub fn test(&self, query: &[f64]) -> Result<(f64, f64)> {
        let d = self.reference.feature_count;
        if query.len() != d || query.iter().any(|value| !value.is_finite()) {
            return Err(invalid(
                "features",
                format!(
                    "a descriptor of length {} where the held-out descriptors have {d}, or \
                     with a non-finite entry",
                    query.len()
                ),
            ));
        }
        let mut distances = Vec::with_capacity(self.nearest.len());
        let mut closest = f64::INFINITY;
        for row in self.reference.features.chunks_exact(d) {
            let distance = euclidean(row, query);
            closest = closest.min(distance);
            distances.push(distance);
        }
        // The query counts itself: `α(q) ≥ α(q)`.
        let mut at_least = 1_usize;
        for (own, to_query) in self.nearest.iter().zip(&distances) {
            if own.min(*to_query) >= closest {
                at_least += 1;
            }
        }
        Ok((ratio(at_least, self.nearest.len() + 1), closest))
    }
}

/// Build the reference of the descriptor-space test from the held-out
/// descriptors, row-major in the calibration's held-out order.
///
/// # Errors
/// [`QError::InvalidInput`] for a level outside `(0, 1)`, ragged or
/// non-finite descriptors, fewer than two of them, or a level no p-value of
/// `n + 1` members can reach (`level·(n + 1) < 1`), since a test that cannot
/// reject is not a test; [`QError::Unsupported`] past [`MAX_REFERENCE`]
/// descriptors or [`MAX_FEATURES`] features; and the context's memory and
/// cancellation refusals.
pub fn run(ctx: &Ctx, features: &[f64], feature_count: usize, level: f64) -> Result<Prepared> {
    ctx.check_cancelled()?;
    let reference = Reference {
        feature_count,
        features: features.to_vec(),
        level,
    };
    prepare(ctx, reference)
}

/// Check a reference that was read rather than built and compute its
/// nearest-neighbour distances.
///
/// # Errors
/// As [`run`].
pub fn prepare(ctx: &Ctx, reference: Reference) -> Result<Prepared> {
    let d = reference.feature_count;
    if d == 0 || d > MAX_FEATURES {
        return Err(too_large(format!(
            "held-out descriptors of length {d}; the length must be 1 to {MAX_FEATURES}"
        )));
    }
    if !reference.features.len().is_multiple_of(d) {
        return Err(invalid(
            "exchange.features",
            format!(
                "{} numbers do not divide into descriptors of length {d}",
                reference.features.len()
            ),
        ));
    }
    let n = reference.features.len() / d;
    if n > MAX_REFERENCE {
        return Err(QError::Unsupported {
            what: format!(
                "{n} held-out descriptors in the exchangeability reference; the ceiling is \
                 {MAX_REFERENCE}, since building it compares every pair"
            ),
            hint: Some(
                "hold out fewer records, or train with train::Settings::exchange off and \
                 rely on the envelope's rank test alone"
                    .into(),
            ),
        });
    }
    if n < 2 || reference.features.iter().any(|value| !value.is_finite()) {
        return Err(invalid(
            "exchange.features",
            "at least two finite held-out descriptors are needed to give each a nearest \
             neighbour",
        ));
    }
    let level = reference.level;
    if !(level.is_finite() && level > 0.0 && level < 1.0) {
        return Err(invalid(
            "exchange.level",
            format!("{level}; a level lies strictly between zero and one"),
        ));
    }
    if ratio(1, n + 1) > level {
        return Err(invalid(
            "exchange.level",
            format!(
                "level {level} on {n} held-out descriptors: the smallest p-value is 1/{}, so \
                 the test could never reject; hold out at least {} records or raise the level",
                n + 1,
                minimum_records(level)
            ),
        ));
    }
    let _memory = Reservation::new(ctx, 8 * n as u64)?;
    let mut nearest = vec![f64::INFINITY; n];
    for i in 0..n {
        ctx.check_cancelled()?;
        let row = &reference.features[i * d..(i + 1) * d];
        for j in 0..i {
            let distance = euclidean(row, &reference.features[j * d..(j + 1) * d]);
            nearest[i] = nearest[i].min(distance);
            nearest[j] = nearest[j].min(distance);
        }
    }
    Ok(Prepared { reference, nearest })
}

/// Fewest held-out records for which a test at `level` can reject.
#[must_use]
pub fn minimum_records(level: f64) -> usize {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let records = (1.0 / level).ceil() as usize;
    records.saturating_sub(1).max(1)
}

/// Both tests at a query, from the fit, the calibration and, when present,
/// the prepared reference.
///
/// # Errors
/// As [`Fit::predict`] and [`Prepared::test`].
pub fn assess(
    fit: &Fit,
    calibration: &Calibration,
    prepared: Option<&Prepared>,
    features: &[f64],
) -> Result<Exchangeability> {
    let statistic = fit.predict(features)?.variance_fraction;
    report(calibration, prepared, features, statistic)
}

/// Both tests at a query whose envelope statistic is already known.
///
/// # Errors
/// As [`Prepared::test`].
pub fn report(
    calibration: &Calibration,
    prepared: Option<&Prepared>,
    features: &[f64],
    statistic: f64,
) -> Result<Exchangeability> {
    let (p, level) = envelope(calibration, statistic);
    let (nearest_distance, descriptor_p_value, descriptor_level) = match prepared {
        Some(prepared) => {
            let (p_value, distance) = prepared.test(features)?;
            (
                Some(distance),
                Some(p_value),
                Some(prepared.reference.level),
            )
        }
        None => (None, None, None),
    };
    let mut report = Exchangeability {
        envelope_p_value: p,
        envelope_level: level,
        nearest_distance,
        descriptor_p_value,
        descriptor_level,
        exchangeable: false,
    };
    report.exchangeable = report.envelope_passes() && report.descriptor_passes();
    Ok(report)
}

/// The envelope's p-value at a statistic and the level it rejects at.
#[must_use]
pub fn envelope(calibration: &Calibration, statistic: f64) -> (f64, f64) {
    let n = calibration.held_out.len();
    let (mut at_least, mut above_threshold) = (1_usize, 0_usize);
    for sample in &calibration.held_out {
        at_least += usize::from(sample.statistic >= statistic);
        above_threshold += usize::from(sample.statistic >= calibration.threshold);
    }
    (ratio(at_least, n + 1), ratio(above_threshold, n + 1))
}

/// Require a stored reference to belong to the calibration: one descriptor
/// per held-out sample, at which the fit gives that sample's envelope
/// statistic and predictive deviation bit for bit.
///
/// # Errors
/// [`QError::InvalidInput`] naming the mismatch.
pub fn bind(fit: &Fit, calibration: &Calibration, reference: &Reference) -> Result<()> {
    let d = fit.feature_count;
    if reference.feature_count != d || reference.features.len() != d * calibration.held_out.len() {
        return Err(invalid(
            "exchange.features",
            format!(
                "{} numbers of length-{} descriptors for {} held-out samples of a {d}-feature fit",
                reference.features.len(),
                reference.feature_count,
                calibration.held_out.len()
            ),
        ));
    }
    for (sample, row) in calibration
        .held_out
        .iter()
        .zip(reference.features.chunks_exact(d))
    {
        let prediction = fit.predict(row)?;
        if prediction.variance_fraction.to_bits() != sample.statistic.to_bits()
            || prediction.deviation.to_bits() != sample.deviation.to_bits()
        {
            return Err(invalid(
                "exchange.features",
                format!(
                    "the stored descriptor of held-out record {:?} is not the one its \
                     calibration sample was measured at",
                    sample.id
                ),
            ));
        }
    }
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn ratio(count: usize, total: usize) -> f64 {
    count as f64 / total as f64
}

fn euclidean(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (x, y) in a.iter().zip(b) {
        sum += (x - y) * (x - y);
    }
    sum.sqrt()
}
