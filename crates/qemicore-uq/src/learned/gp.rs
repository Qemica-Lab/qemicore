//! Gaussian-process regression on values and derivative observations.
//!
//! # The model
//!
//! `f(x) = μ + g(x)`, `g` a zero-mean Gaussian process with covariance
//! `σ²·ρ(|x − x′|²)` ([`Kernel`]). The observations are values `f(xᵢ)` and,
//! optionally, values of linear functionals of the gradient, `u·∇f(xᵢ)`: the
//! Cartesian gradient components of the learned quantity, each `u` a row of
//! the caller's descriptor Jacobian. Their joint covariance is `σ²·C`, with
//! `C` assembled from the four blocks of [`kernel::covariance`].
//!
//! Every observation carries noise in proportion to its own prior variance:
//! the conditioned matrix is `σ²·C̃`, `C̃ = C + η·diag(C)`. The nugget `η` is
//! therefore a noise-to-signal ratio, the same number for an energy and for a
//! gradient component whatever the units of either, and a derivative
//! observation of small prior variance is not drowned by a noise level set
//! for the energies. Electronic-structure data are deterministic; the nugget
//! is what absorbs the part of the data the kernel cannot represent,
//! including the exact redundancy of a Cartesian gradient under rigid motion.
//!
//! `μ` is the mean of the value targets, fixed before the fit. A correction
//! `Δ = E_high − E_low` has a large mean, and a zero-mean process would return
//! to zero between training points.
//!
//! # Hyperparameters
//!
//! The signal variance has a closed-form maximiser at fixed `(ℓ, η)`,
//! `σ̂² = rᵀC̃⁻¹r / N` for the centred targets `r`, which leaves the profiled
//! log marginal likelihood
//!
//! ```text
//! L(ℓ, η) = −(N/2)·ln(2π σ̂²) − ½·ln det C̃ − N/2
//! ```
//!
//! over two parameters. It is maximised by a nested grid: a log-spaced grid
//! over `(ℓ, η)` whose range is then narrowed to the cells around its best
//! point, [`Search::rounds`] times. Marginal likelihood is chosen over
//! leave-one-out because it is the criterion that sees the derivative
//! observations as data rather than as conditioning, and a nested grid over
//! a gradient ascent because the surface is multimodal in `ℓ` and a grid has
//! no starting point to be unlucky with: the candidates are a pure function
//! of the data and the settings. A candidate whose matrix is not positive
//! definite is not a candidate; the search never adds jitter to make it one.
//!
//! With [`Hyper::Fixed`] nothing is searched, and a matrix that is singular
//! to working precision is retried with relative jitter from
//! [`JITTER_LADDER`]; the jitter used is recorded in [`Fit::jitter`], and a
//! matrix the last rung does not rescue is refused.
//!
//! # What the variance is for
//!
//! [`Prediction::variance_fraction`] is `1 − c*ᵀC̃⁻¹c*`: the share of the prior
//! variance the observations leave unexplained at a query, between zero and
//! one and independent of `σ²`. It is conditional on the kernel being the
//! truth. It is used as a distance from the training set
//! ([`super::calibrate`]) and never as the reported uncertainty.
//!
//! # Leave-one-configuration-out
//!
//! [`Fit::loo_residuals`] holds, for each configuration, the error of
//! predicting its value from every *other* configuration, its own gradient
//! observations left out with it: with `B` the configuration's observations
//! and `A = C̃⁻¹`, the left-out prediction errors are `A_BB⁻¹ (A r)_B`. The
//! mean `μ` and the hyperparameters are not refitted, so these are
//! optimistic; they are a training-only statistic and are used as one.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;
use serde::{Deserialize, Serialize};

use super::cholesky::{self, packed_len, row};
use super::kernel::{self, Kernel, Site};
use super::{MAX_FEATURES, MAX_OBSERVATIONS, invalid, too_large};

/// Relative jitter tried, in order, when fixed hyperparameters give a matrix
/// that is singular to working precision.
pub const JITTER_LADDER: [f64; 5] = [0.0, 1e-14, 1e-12, 1e-10, 1e-8];
/// Fewest configurations a hyperparameter search is run on.
pub const MIN_SEARCH_POINTS: usize = 3;
/// Default bounds of the length-scale search, as factors of the largest
/// distance between two training points.
pub const LENGTH_SCALE_FACTORS: (f64, f64) = (1e-2, 1e1);
/// Default bounds of the nugget search.
pub const NUGGET_BOUNDS: (f64, f64) = (1e-10, 1e-1);
/// Default grid: points per round in the length scale and in the nugget.
pub const GRID: (usize, usize) = (7, 5);
/// Default number of rounds of the nested grid.
pub const ROUNDS: usize = 5;

/// One training configuration.
#[derive(Debug, Clone, Copy)]
pub struct Point<'a> {
    /// The descriptor `x`.
    pub features: &'a [f64],
    /// The value observed, `f(x)`.
    pub value: f64,
    /// Directions `u` of the derivative observations, row-major: one row of
    /// `features.len()` entries per observation. Empty for none.
    pub directions: &'a [f64],
    /// The observed `u·∇f(x)`, one per direction.
    pub derivatives: &'a [f64],
}

/// How the length scale and the nugget are chosen.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Hyper {
    /// The caller's values, with jitter escalation if they are singular.
    Fixed {
        /// `ℓ`, in descriptor units.
        length_scale: f64,
        /// `η`, the noise-to-signal ratio.
        nugget: f64,
    },
    /// Maximise the profiled log marginal likelihood.
    MaximumLikelihood(Search),
}

/// The nested grid of the hyperparameter search.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Search {
    /// Absolute bounds on `ℓ`; `None` takes [`LENGTH_SCALE_FACTORS`] times
    /// the largest distance between two training points.
    pub length_scale: Option<(f64, f64)>,
    /// Bounds on `η`.
    pub nugget: (f64, f64),
    /// Grid points per round, in `ℓ` and in `η`. At least three in `ℓ`.
    pub grid: (usize, usize),
    /// Rounds of narrowing, at least one.
    pub rounds: usize,
}

impl Default for Search {
    fn default() -> Self {
        Self {
            length_scale: None,
            nugget: NUGGET_BOUNDS,
            grid: GRID,
            rounds: ROUNDS,
        }
    }
}

/// What to fit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    /// The correlation function.
    pub kernel: Kernel,
    /// Its hyperparameters, or how to find them.
    pub hyper: Hyper,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            kernel: Kernel::Matern52,
            hyper: Hyper::MaximumLikelihood(Search::default()),
        }
    }
}

/// What the hyperparameter search did.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchReport {
    /// Candidates evaluated.
    pub evaluations: usize,
    /// Candidates rejected because their matrix was not positive definite.
    pub rejected: usize,
    /// The bounds on `ℓ` the search started from.
    pub length_scale_bounds: (f64, f64),
    /// The bounds on `η` the search started from.
    pub nugget_bounds: (f64, f64),
    /// The chosen `ℓ` lies on a bound: no interior maximum was found.
    pub length_scale_at_bound: bool,
    /// The chosen `η` is the lower bound: the data were fitted as noise-free
    /// as the search allows, which is expected of deterministic data.
    pub nugget_at_lower_bound: bool,
    /// The chosen `η` is the upper bound: the model reads the data as mostly
    /// noise.
    pub nugget_at_upper_bound: bool,
}

/// A fitted process: everything a prediction needs, and nothing recomputed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fit {
    /// The correlation function.
    pub kernel: Kernel,
    /// `ℓ`, in descriptor units.
    pub length_scale: f64,
    /// `η`, the noise-to-signal ratio.
    pub nugget: f64,
    /// Relative jitter added beyond the nugget by escalation; zero normally.
    pub jitter: f64,
    /// `σ̂²`, in the square of the target's unit.
    pub signal_variance: f64,
    /// `μ`, the mean of the value targets.
    pub mean: f64,
    /// Length of a descriptor.
    pub feature_count: usize,
    /// Training descriptors, row-major, one row per configuration.
    pub features: Vec<f64>,
    /// For each derivative observation, the configuration it belongs to.
    pub direction_points: Vec<usize>,
    /// Directions of the derivative observations, row-major.
    pub directions: Vec<f64>,
    /// `C̃⁻¹ r`: values first, then derivative observations.
    pub weights: Vec<f64>,
    /// The packed lower Cholesky factor of `C̃`.
    pub factor: Vec<f64>,
    /// The log marginal likelihood at `σ̂²`.
    pub log_marginal_likelihood: f64,
    /// The search, when one ran.
    pub search: Option<SearchReport>,
    /// Leave-one-configuration-out error of each value, predicted minus
    /// observed, in the target's unit.
    pub loo_residuals: Vec<f64>,
    /// Leave-one-configuration-out predictive standard deviation of each
    /// value, noise included.
    pub loo_deviations: Vec<f64>,
}

/// The posterior at one query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prediction {
    /// Posterior mean, in the target's unit.
    pub mean: f64,
    /// Share of the prior variance left unexplained, in `[0, 1]`.
    pub variance_fraction: f64,
    /// Predictive standard deviation, noise included:
    /// `√(σ̂²·(variance_fraction + η + jitter))`. Model-conditional.
    pub deviation: f64,
}

/// The gradient of a prediction with respect to the descriptor.
#[derive(Debug, Clone, PartialEq)]
pub struct Gradient {
    /// `∇ₓ` of [`Prediction::mean`], target unit per descriptor unit.
    pub mean: Vec<f64>,
    /// `∇ₓ` of [`Prediction::deviation`], in the same unit.
    pub deviation: Vec<f64>,
}

impl Fit {
    /// Training configurations.
    #[must_use]
    pub fn points(&self) -> usize {
        self.loo_residuals.len()
    }

    /// Observations conditioned on: values plus derivative observations.
    #[must_use]
    pub fn observations(&self) -> usize {
        self.weights.len()
    }

    fn site(&self, index: usize) -> Site<'_> {
        site(
            &self.features,
            &self.direction_points,
            &self.directions,
            self.feature_count,
            self.points(),
            index,
        )
    }

    fn check_query(&self, features: &[f64]) -> Result<()> {
        if features.len() != self.feature_count {
            return Err(invalid(
                "features",
                format!(
                    "a descriptor of length {} was given to a model fitted on length {}",
                    features.len(),
                    self.feature_count
                ),
            ));
        }
        if features.iter().any(|value| !value.is_finite()) {
            return Err(invalid("features", "a non-finite descriptor entry"));
        }
        Ok(())
    }

    /// The gradient with respect to the descriptor of the posterior mean and
    /// of the predictive deviation at a query.
    ///
    /// With `c*` the correlations of the query with the observations and
    /// `a = C̃⁻¹c*`, the mean `μ + c*ᵀ(C̃⁻¹r)` has gradient
    /// `Σⱼ (C̃⁻¹r)ⱼ ∇c*ⱼ`, the unexplained fraction `1 − c*ᵀa` has gradient
    /// `−2 Σⱼ aⱼ ∇c*ⱼ`, and the deviation `√(σ̂²(v + η + jitter))` has
    /// `σ̂²∇v / 2·deviation`, taken as zero where [`Fit::predict`] clamps the
    /// fraction to `[0, 1]`. Each `∇c*ⱼ` is
    /// [`kernel::add_covariance_gradient`]. These are exact derivatives of
    /// what [`Fit::predict`] returns, not of the process.
    ///
    /// # Errors
    /// As [`Fit::predict`].
    pub fn gradient(&self, features: &[f64]) -> Result<Gradient> {
        self.check_query(features)?;
        let query = Site {
            point: features,
            direction: None,
        };
        let (count, d) = (self.observations(), self.feature_count);
        let mut solved: Vec<f64> = (0..count)
            .map(|index| {
                kernel::covariance(self.kernel, self.length_scale, query, self.site(index))
            })
            .collect();
        cholesky::forward(&self.factor, count, &mut solved);
        let explained = kernel::dot(&solved, &solved);
        cholesky::backward(&self.factor, count, &mut solved);
        let (mut mean, mut fraction) = (vec![0.0; d], vec![0.0; d]);
        let mut scratch = vec![0.0; d];
        for (index, coefficient) in solved.iter().enumerate() {
            scratch.fill(0.0);
            kernel::add_covariance_gradient(
                self.kernel,
                self.length_scale,
                features,
                self.site(index),
                1.0,
                &mut scratch,
            );
            for ((m, v), g) in mean.iter_mut().zip(&mut fraction).zip(&scratch) {
                *m += self.weights[index] * g;
                *v -= 2.0 * coefficient * g;
            }
        }
        let unexplained = 1.0 - explained;
        let deviation_value = (self.signal_variance
            * (unexplained.clamp(0.0, 1.0) + self.nugget + self.jitter))
            .sqrt();
        let deviation = if unexplained > 0.0 && unexplained < 1.0 {
            let factor = self.signal_variance / (2.0 * deviation_value);
            fraction.iter().map(|g| factor * g).collect()
        } else {
            vec![0.0; d]
        };
        if !mean.iter().chain(&deviation).all(|value| value.is_finite()) {
            return Err(invalid("features", "the gradient is not finite"));
        }
        Ok(Gradient { mean, deviation })
    }

    /// The posterior mean and unexplained-variance share at a descriptor.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a descriptor of the wrong length or with a
    /// non-finite entry, and for a non-finite result.
    pub fn predict(&self, features: &[f64]) -> Result<Prediction> {
        self.check_query(features)?;
        let query = Site {
            point: features,
            direction: None,
        };
        let count = self.observations();
        let mut cross = Vec::with_capacity(count);
        let mut mean = self.mean;
        for index in 0..count {
            let value = kernel::covariance(self.kernel, self.length_scale, query, self.site(index));
            mean += value * self.weights[index];
            cross.push(value);
        }
        cholesky::forward(&self.factor, count, &mut cross);
        let explained = kernel::dot(&cross, &cross);
        let variance_fraction = (1.0 - explained).clamp(0.0, 1.0);
        let deviation =
            (self.signal_variance * (variance_fraction + self.nugget + self.jitter)).sqrt();
        if !(mean.is_finite() && explained.is_finite() && deviation.is_finite()) {
            return Err(invalid("features", "the prediction is not finite"));
        }
        Ok(Prediction {
            mean,
            variance_fraction,
            deviation,
        })
    }

    /// Check a fit that was read rather than computed: shapes, finiteness,
    /// ceilings and a positive factor diagonal.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] naming the first inconsistency;
    /// [`QError::Unsupported`] past a ceiling.
    pub fn validate(&self) -> Result<()> {
        let (d, n, total) = (self.feature_count, self.points(), self.observations());
        if d > MAX_FEATURES || total > MAX_OBSERVATIONS {
            return Err(too_large(format!(
                "a model of {total} observations on {d} features; the ceilings are \
                 {MAX_OBSERVATIONS} and {MAX_FEATURES}"
            )));
        }
        let derivative_count = self.direction_points.len();
        let shapes = n >= 1
            && d >= 1
            && self.features.len() == n * d
            && self.directions.len() == derivative_count * d
            && total == n + derivative_count
            && self.factor.len() == packed_len(total)
            && self.loo_deviations.len() == n
            && self.direction_points.iter().all(|&point| point < n);
        if !shapes {
            return Err(invalid("fit", "array shapes are inconsistent"));
        }
        let finite = |values: &[f64]| values.iter().all(|value| value.is_finite());
        let scalars = [
            self.length_scale,
            self.nugget,
            self.jitter,
            self.signal_variance,
            self.mean,
            self.log_marginal_likelihood,
        ];
        if !(finite(&scalars)
            && finite(&self.features)
            && finite(&self.directions)
            && finite(&self.weights)
            && finite(&self.factor)
            && finite(&self.loo_residuals)
            && finite(&self.loo_deviations))
        {
            return Err(invalid("fit", "a non-finite number"));
        }
        if !(self.length_scale > 0.0
            && self.signal_variance > 0.0
            && self.nugget >= 0.0
            && self.jitter >= 0.0
            && (0..total).all(|i| self.factor[row(i) + i] > 0.0)
            && self.loo_deviations.iter().all(|&value| value > 0.0))
        {
            return Err(invalid(
                "fit",
                "a hyperparameter, deviation or factor pivot is not positive",
            ));
        }
        Ok(())
    }
}

/// Bytes [`run`] admits against the memory budget for `observations`
/// observations on `features` features: the packed matrix being factored,
/// the factor returned, and the leave-one-out columns of the largest
/// configuration (`block` observations).
#[must_use]
pub fn workspace_bytes(observations: usize, features: usize, block: usize) -> u64 {
    let n = observations as u64;
    let packed = 8 * n * (n + 1) / 2;
    2 * packed + 8 * n * (features as u64 + block as u64 + 8)
}

/// Fit a Gaussian process to values and derivative observations.
///
/// # Errors
/// [`QError::InvalidInput`] for no points, ragged or non-finite input, a
/// derivative observation whose direction is zero, two configurations with
/// the same descriptor, targets with nothing to regress, malformed settings,
/// or a search on fewer than [`MIN_SEARCH_POINTS`] configurations;
/// [`QError::Unsupported`] past [`MAX_OBSERVATIONS`] or [`MAX_FEATURES`];
/// [`QError::Numeric`] when no candidate, or no rung of [`JITTER_LADDER`],
/// gives a positive-definite matrix; [`QError::MemoryExceeded`] and
/// [`QError::Cancelled`] from the context.
pub fn run(ctx: &Ctx, points: &[Point<'_>], settings: &Settings) -> Result<Fit> {
    ctx.check_cancelled()?;
    // Sizes first, from the shapes alone, so that the admission precedes
    // every allocation it accounts for.
    let (d, derivative_count, largest_block) = shape(points)?;
    let _memory = Reservation::new(
        ctx,
        workspace_bytes(points.len() + derivative_count, d, largest_block),
    )?;
    let data = Data::new(ctx, points)?;
    let (length_scale, nugget, search) = match settings.hyper {
        Hyper::Fixed {
            length_scale,
            nugget,
        } => {
            if !(length_scale.is_finite()
                && length_scale > 0.0
                && nugget.is_finite()
                && nugget >= 0.0)
            {
                return Err(invalid(
                    "settings.hyper",
                    "the length scale must be positive and the nugget non-negative, both finite",
                ));
            }
            (length_scale, nugget, None)
        }
        Hyper::MaximumLikelihood(search) => {
            let (length_scale, nugget, report) = maximise(ctx, &data, settings.kernel, &search)?;
            (length_scale, nugget, Some(report))
        }
    };

    let mut chosen = None;
    for jitter in JITTER_LADDER {
        if let Some(evaluation) =
            evaluate(ctx, &data, settings.kernel, length_scale, nugget + jitter)?
        {
            chosen = Some((jitter, evaluation));
            break;
        }
    }
    let Some((jitter, evaluation)) = chosen else {
        return Err(QError::Numeric {
            operation: "cholesky".into(),
            message: format!(
                "the kernel matrix of {} observations is singular to working precision at \
                 length scale {length_scale:e} and nugget {nugget:e}, and relative jitter up \
                 to {:e} does not rescue it",
                data.total,
                JITTER_LADDER[JITTER_LADDER.len() - 1]
            ),
        });
    };
    let (loo_residuals, loo_deviations) = leave_one_out(ctx, &data, &evaluation)?;
    let fit = Fit {
        kernel: settings.kernel,
        length_scale,
        nugget,
        jitter,
        signal_variance: evaluation.signal_variance,
        mean: data.mean,
        feature_count: data.d,
        features: data.features,
        direction_points: data.direction_points,
        directions: data.directions,
        weights: evaluation.weights,
        factor: evaluation.factor,
        log_marginal_likelihood: evaluation.log_marginal_likelihood,
        search,
        loo_residuals,
        loo_deviations,
    };
    fit.validate()?;
    Ok(fit)
}

fn site<'a>(
    features: &'a [f64],
    direction_points: &'a [usize],
    directions: &'a [f64],
    d: usize,
    n: usize,
    index: usize,
) -> Site<'a> {
    if index < n {
        Site {
            point: &features[index * d..(index + 1) * d],
            direction: None,
        }
    } else {
        let g = index - n;
        let point = direction_points[g];
        Site {
            point: &features[point * d..(point + 1) * d],
            direction: Some(&directions[g * d..(g + 1) * d]),
        }
    }
}

/// The validated, flattened training data.
struct Data {
    d: usize,
    n: usize,
    total: usize,
    mean: f64,
    features: Vec<f64>,
    direction_points: Vec<usize>,
    directions: Vec<f64>,
    /// Centred targets: values minus the mean, then derivative observations.
    targets: Vec<f64>,
    /// Largest distance between two configurations.
    span: f64,
}

impl Data {
    fn new(ctx: &Ctx, points: &[Point<'_>]) -> Result<Self> {
        let n = points.len();
        let (d, derivative_count, _) = shape(points)?;
        let total = n + derivative_count;

        let mut features = Vec::with_capacity(n * d);
        let mut direction_points = Vec::with_capacity(derivative_count);
        let mut directions = Vec::with_capacity(derivative_count * d);
        let mut targets = Vec::with_capacity(total);
        let mut derivatives = Vec::with_capacity(derivative_count);
        for (index, point) in points.iter().enumerate() {
            ctx.check_cancelled()?;
            let finite = point.value.is_finite()
                && point
                    .features
                    .iter()
                    .chain(point.directions)
                    .chain(point.derivatives)
                    .all(|value| value.is_finite());
            if !finite {
                return Err(invalid(
                    "points",
                    format!(
                        "configuration {index} carries a non-finite number; a failed \
                         calculation cannot be a training record"
                    ),
                ));
            }
            features.extend_from_slice(point.features);
            targets.push(point.value);
            for (g, direction) in point.directions.chunks_exact(d).enumerate() {
                if kernel::dot(direction, direction) == 0.0 {
                    return Err(invalid(
                        "points",
                        format!(
                            "derivative observation {g} of configuration {index} has a zero \
                             direction: it observes nothing about the model and makes the \
                             kernel matrix singular"
                        ),
                    ));
                }
                direction_points.push(index);
                directions.extend_from_slice(direction);
                derivatives.push(point.derivatives[g]);
            }
        }
        let mut mean = 0.0;
        for value in &targets {
            mean += value;
        }
        mean /= n as f64;
        for value in &mut targets {
            *value -= mean;
        }
        targets.extend_from_slice(&derivatives);
        if !mean.is_finite() || targets.iter().any(|value| !value.is_finite()) {
            return Err(invalid("points", "the centred targets overflow"));
        }
        if targets.iter().all(|&value| value == 0.0) {
            return Err(invalid(
                "points",
                "every target equals the mean and every derivative is zero: there is nothing \
                 to regress, and a process with no signal variance has no posterior",
            ));
        }

        let span = span(ctx, &features, d, n)?;
        Ok(Self {
            d,
            n,
            total,
            mean,
            features,
            direction_points,
            directions,
            targets,
            span,
        })
    }

    fn site(&self, index: usize) -> Site<'_> {
        site(
            &self.features,
            &self.direction_points,
            &self.directions,
            self.d,
            self.n,
            index,
        )
    }
}

/// The descriptor length, the number of derivative observations and the
/// most observations at one configuration, refusing ragged input and sizes
/// past the ceilings.
fn shape(points: &[Point<'_>]) -> Result<(usize, usize, usize)> {
    let Some(first) = points.first() else {
        return Err(invalid("points", "no training configurations"));
    };
    let (d, n) = (first.features.len(), points.len());
    if d == 0 {
        return Err(invalid("points", "an empty descriptor"));
    }
    let mut derivative_count = 0_usize;
    let mut largest_block = 1;
    for (index, point) in points.iter().enumerate() {
        let m = point.derivatives.len();
        if point.features.len() != d || point.directions.len() != m * d {
            return Err(invalid(
                "points",
                format!(
                    "configuration {index} has a descriptor of length {} and {} direction \
                     entries for {m} derivative observations; expected length {d} and {}",
                    point.features.len(),
                    point.directions.len(),
                    m * d
                ),
            ));
        }
        derivative_count = derivative_count.saturating_add(m);
        largest_block = largest_block.max(m + 1);
    }
    let total = n.saturating_add(derivative_count);
    if total > MAX_OBSERVATIONS || d > MAX_FEATURES {
        return Err(too_large(format!(
            "{n} configurations with {derivative_count} derivative observations on {d} \
             features: {total} observations against a ceiling of {MAX_OBSERVATIONS}, and \
             {MAX_FEATURES} features"
        )));
    }
    Ok((d, derivative_count, largest_block))
}

/// The largest distance between two configurations, refusing two that
/// coincide.
fn span(ctx: &Ctx, features: &[f64], d: usize, n: usize) -> Result<f64> {
    let mut largest = 0.0_f64;
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..i {
            let (a, b) = (&features[i * d..(i + 1) * d], &features[j * d..(j + 1) * d]);
            let mut s = 0.0;
            for (x, y) in a.iter().zip(b) {
                s += (x - y) * (x - y);
            }
            if s == 0.0 {
                return Err(invalid(
                    "points",
                    format!(
                        "configurations {j} and {i} have the same descriptor: the descriptor \
                         cannot tell them apart, and the kernel matrix is singular"
                    ),
                ));
            }
            largest = largest.max(s);
        }
    }
    Ok(largest.sqrt())
}

/// One factored candidate.
struct Evaluation {
    factor: Vec<f64>,
    weights: Vec<f64>,
    signal_variance: f64,
    log_marginal_likelihood: f64,
}

/// Assemble `C + noise·diag(C)`, factor it and profile the signal variance.
/// `None` when the matrix is not positive definite to working precision.
fn evaluate(
    ctx: &Ctx,
    data: &Data,
    kernel: Kernel,
    length_scale: f64,
    noise: f64,
) -> Result<Option<Evaluation>> {
    let total = data.total;
    let mut matrix = Vec::with_capacity(packed_len(total));
    for p in 0..total {
        ctx.check_cancelled()?;
        let a = data.site(p);
        for q in 0..p {
            matrix.push(kernel::covariance(kernel, length_scale, a, data.site(q)));
        }
        matrix.push(kernel::covariance(kernel, length_scale, a, a) * (1.0 + noise));
    }
    if !cholesky::factor(ctx, &mut matrix, total)? {
        return Ok(None);
    }
    let mut weights = data.targets.clone();
    cholesky::forward(&matrix, total, &mut weights);
    // `rᵀC̃⁻¹r` is the squared length of the half-solved targets.
    let quadratic = kernel::dot(&weights, &weights);
    cholesky::backward(&matrix, total, &mut weights);
    let count = total as f64;
    let signal_variance = quadratic / count;
    let log_marginal_likelihood = -0.5 * count * (std::f64::consts::TAU * signal_variance).ln()
        - 0.5 * cholesky::log_determinant(&matrix, total)
        - 0.5 * count;
    if !(signal_variance.is_finite()
        && signal_variance > 0.0
        && log_marginal_likelihood.is_finite()
        && weights.iter().all(|value| value.is_finite()))
    {
        return Ok(None);
    }
    Ok(Some(Evaluation {
        factor: matrix,
        weights,
        signal_variance,
        log_marginal_likelihood,
    }))
}

/// `count` log-spaced values from `low` to `high`, both included.
fn log_grid(low: f64, high: f64, count: usize) -> Vec<f64> {
    if count == 1 || high <= low {
        return vec![(low.ln() + 0.5 * (high.ln() - low.ln())).exp(); count.max(1)];
    }
    let (a, b) = (low.ln(), high.ln());
    (0..count)
        .map(|index| (a + (b - a) * index as f64 / (count - 1) as f64).exp())
        .collect()
}

/// The nested-grid maximiser of the profiled log marginal likelihood.
fn maximise(
    ctx: &Ctx,
    data: &Data,
    kernel: Kernel,
    search: &Search,
) -> Result<(f64, f64, SearchReport)> {
    if data.n < MIN_SEARCH_POINTS {
        return Err(invalid(
            "points",
            format!(
                "{} configurations cannot support a hyperparameter search; at least \
                 {MIN_SEARCH_POINTS} are needed, or fixed hyperparameters",
                data.n
            ),
        ));
    }
    let length_bounds = search.length_scale.unwrap_or((
        LENGTH_SCALE_FACTORS.0 * data.span,
        LENGTH_SCALE_FACTORS.1 * data.span,
    ));
    let nugget_bounds = search.nugget;
    let ordered =
        |(low, high): (f64, f64)| low.is_finite() && high.is_finite() && 0.0 < low && low <= high;
    if !(ordered(length_bounds)
        && ordered(nugget_bounds)
        && search.grid.0 >= 3
        && search.grid.1 >= 1
        && search.grid.0 <= 64
        && search.grid.1 <= 64
        && (1..=16).contains(&search.rounds))
    {
        return Err(invalid(
            "settings.hyper",
            "search bounds must be positive, finite and ordered; the grid needs 3 to 64 \
             length scales and 1 to 64 nuggets; rounds must be 1 to 16",
        ));
    }

    let (mut lengths, mut nuggets) = (length_bounds, nugget_bounds);
    let mut best: Option<(f64, f64, f64)> = None;
    let (mut evaluations, mut rejected) = (0, 0);
    for _ in 0..search.rounds {
        let length_grid = log_grid(lengths.0, lengths.1, search.grid.0);
        let nugget_grid = log_grid(nuggets.0, nuggets.1, search.grid.1);
        let mut round_best: Option<(usize, usize, f64)> = None;
        for (i, &length_scale) in length_grid.iter().enumerate() {
            for (j, &nugget) in nugget_grid.iter().enumerate() {
                evaluations += 1;
                let Some(evaluation) = evaluate(ctx, data, kernel, length_scale, nugget)? else {
                    rejected += 1;
                    continue;
                };
                let value = evaluation.log_marginal_likelihood;
                if round_best.is_none_or(|(_, _, held)| value > held) {
                    round_best = Some((i, j, value));
                }
                if best.is_none_or(|(_, _, held)| value > held) {
                    best = Some((length_scale, nugget, value));
                }
            }
        }
        // Narrow to the cells on either side of this round's best point.
        let Some((i, j, _)) = round_best else { break };
        lengths = (
            length_grid[i.saturating_sub(1)],
            length_grid[(i + 1).min(length_grid.len() - 1)],
        );
        nuggets = (
            nugget_grid[j.saturating_sub(1)],
            nugget_grid[(j + 1).min(nugget_grid.len() - 1)],
        );
    }
    let Some((length_scale, nugget, _)) = best else {
        return Err(QError::Numeric {
            operation: "cholesky".into(),
            message: format!(
                "no candidate of the hyperparameter search gave a positive-definite kernel \
                 matrix: {evaluations} tried over length scales {:e}..{:e} and nuggets \
                 {:e}..{:e}",
                length_bounds.0, length_bounds.1, nugget_bounds.0, nugget_bounds.1
            ),
        });
    };
    let at_low = |value: f64, (low, high): (f64, f64)| low < high && value <= low * (1.0 + 1e-9);
    let at_high = |value: f64, (low, high): (f64, f64)| low < high && value >= high * (1.0 - 1e-9);
    Ok((
        length_scale,
        nugget,
        SearchReport {
            evaluations,
            rejected,
            length_scale_bounds: length_bounds,
            nugget_bounds,
            length_scale_at_bound: at_low(length_scale, length_bounds)
                || at_high(length_scale, length_bounds),
            nugget_at_lower_bound: at_low(nugget, nugget_bounds),
            nugget_at_upper_bound: at_high(nugget, nugget_bounds),
        },
    ))
}

/// Leave-one-configuration-out value errors and predictive deviations.
fn leave_one_out(ctx: &Ctx, data: &Data, evaluation: &Evaluation) -> Result<(Vec<f64>, Vec<f64>)> {
    let total = data.total;
    let mut members: Vec<Vec<usize>> = (0..data.n).map(|index| vec![index]).collect();
    for (g, &point) in data.direction_points.iter().enumerate() {
        members[point].push(data.n + g);
    }
    let mut residuals = Vec::with_capacity(data.n);
    let mut deviations = Vec::with_capacity(data.n);
    let mut columns: Vec<Vec<f64>> = Vec::new();
    for block in &members {
        ctx.check_cancelled()?;
        // Columns of `L⁻¹` at the block's indices; their Gram matrix is the
        // block of `C̃⁻¹`.
        columns.clear();
        for &index in block {
            let mut column = vec![0.0; total];
            column[index] = 1.0;
            cholesky::forward(&evaluation.factor, total, &mut column);
            columns.push(column);
        }
        let size = block.len();
        let mut gram = Vec::with_capacity(packed_len(size));
        for a in 0..size {
            for b in 0..=a {
                gram.push(kernel::dot(&columns[a], &columns[b]));
            }
        }
        if !cholesky::factor(ctx, &mut gram, size)? {
            return Err(QError::Numeric {
                operation: "leave-one-out".into(),
                message: "a block of the inverse kernel matrix is not positive definite".into(),
            });
        }
        let mut error: Vec<f64> = block
            .iter()
            .map(|&index| evaluation.weights[index])
            .collect();
        cholesky::forward(&gram, size, &mut error);
        cholesky::backward(&gram, size, &mut error);
        // `error[0]` is observed minus left-out prediction for the value.
        residuals.push(-error[0]);
        let mut unit = vec![0.0; size];
        unit[0] = 1.0;
        cholesky::forward(&gram, size, &mut unit);
        deviations.push((evaluation.signal_variance * kernel::dot(&unit, &unit)).sqrt());
    }
    Ok((residuals, deviations))
}
