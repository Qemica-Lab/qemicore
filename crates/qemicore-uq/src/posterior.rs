//! A linearised Bayesian posterior over the parameters of a physical model
//! fitted to benchmark data, and its propagation to new predictions.
//!
//! # What it is for
//!
//! A continuum solvation model has a handful of parameters — density
//! thresholds, a surface tension, a pressure — fitted to measured free
//! energies. They are strongly coupled, and a point estimate hides both the
//! coupling and how much a prediction depends on choices the data do not
//! pin down. This module returns the fit as a correlated Gaussian posterior
//! and the per-prediction standard deviation it implies, from the model's
//! predictions and their Jacobian with respect to the parameters, which the
//! caller computes (for a variational model, at no extra self-consistent
//! cost: the parameter derivative of a stationary energy is its explicit
//! derivative at fixed density).
//!
//! # The model
//!
//! `yᵢ = fᵢ(θ) + eᵢ`, `eᵢ ~ N(0, σᵢ² + σ_d²)`, `θ ~ N(μ₀, diag(s₀²))`,
//!
//! with `σᵢ` the experimental uncertainty of observation `i` and `σ_d` a
//! model-discrepancy standard deviation common to all observations: the
//! part of the error no parameter value removes. Linearising `f` about the
//! current parameters `θₖ` (Gauss–Newton), `f(θ) ≈ f(θₖ) + J(θ − θₖ)`, makes
//! the posterior Gaussian,
//!
//! `Σ = (JᵀV⁻¹J + Σ₀⁻¹)⁻¹`,
//! `θ* = θₖ + Σ[JᵀV⁻¹(y − f(θₖ)) − Σ₀⁻¹(θₖ − μ₀)]`,
//!
//! `V = diag(σᵢ² + σ_d²)` — exact for a linear model and the Laplace
//! approximation at the maximum otherwise (MacKay 1992). [`run`] returns
//! one such step; the caller re-evaluates `f` and `J` at `θ*` and repeats
//! until the step is small, at which point `θ*` is the maximum a posteriori
//! estimate and `Σ` its linearised covariance. An optional Levenberg damping
//! shortens the step without changing the covariance it reports.
//!
//! # The discrepancy
//!
//! `σ_d` is either fixed by the caller or chosen by maximising the evidence
//! of the linearised model (type-II maximum likelihood, MacKay 1992):
//!
//! `ln p(y) = −½ rᵀC⁻¹r − ½ ln det C − (N/2) ln 2π`,
//! `r = y − f(θₖ) − J(μ₀ − θₖ)`, `C = JΣ₀Jᵀ + V`,
//!
//! over a log-spaced bracket refined by golden-section search. The search
//! is a pure function of the data (no random start).
//!
//! # Prediction
//!
//! For a new case with Jacobian row `j` and prediction `f`, the linearised
//! predictive distribution is `N(f + j(θ* − θₖ), jΣjᵀ + σ_d²)`:
//! [`Posterior::predict`] reports the parameter part `√(jΣjᵀ)` and the total
//! separately, because the first shrinks with more data and the second does
//! not.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use crate::learned::cholesky;

/// Golden-section refinements of the discrepancy search.
pub const GOLDEN_STEPS: u32 = 60;

/// Points of the log-spaced bracket of the discrepancy search.
pub const BRACKET_POINTS: u32 = 41;

/// A Gaussian prior with independent components.
#[derive(Debug, Clone, PartialEq)]
pub struct Prior {
    /// Prior mean of each parameter.
    pub mean: Vec<f64>,
    /// Prior standard deviation of each parameter, positive.
    pub sd: Vec<f64>,
}

/// How the model-discrepancy standard deviation is set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Discrepancy {
    /// The given value, in the units of the observations.
    Fixed(f64),
    /// The maximiser of the linearised evidence between the two bounds.
    Evidence {
        /// Smallest value searched, positive.
        low: f64,
        /// Largest value searched.
        high: f64,
    },
}

/// The model evaluated at the current parameters.
#[derive(Debug, Clone, Copy)]
pub struct Linearisation<'a> {
    /// The parameters `θₖ` the predictions were made at.
    pub parameters: &'a [f64],
    /// `fᵢ(θₖ)`, one per observation.
    pub predicted: &'a [f64],
    /// `∂fᵢ/∂θ`, one row of `parameters.len()` per observation.
    pub jacobian: &'a [Vec<f64>],
}

/// The observations.
#[derive(Debug, Clone, Copy)]
pub struct Data<'a> {
    /// Measured values.
    pub observed: &'a [f64],
    /// Their standard uncertainties, nonnegative.
    pub sigma: &'a [f64],
}

/// The linearised posterior after one Gauss–Newton step.
#[derive(Debug, Clone, PartialEq)]
pub struct Posterior {
    /// The updated parameters `θ*` (damped when asked).
    pub mean: Vec<f64>,
    /// The step `θ* − θₖ`.
    pub step: Vec<f64>,
    /// `Σ`, row-major `p × p`.
    pub covariance: Vec<Vec<f64>>,
    /// Posterior standard deviations, `√Σᵢᵢ`.
    pub sd: Vec<f64>,
    /// Posterior correlations, `Σᵢⱼ/(sdᵢ sdⱼ)`.
    pub correlation: Vec<Vec<f64>>,
    /// The model-discrepancy standard deviation used.
    pub discrepancy: f64,
    /// The linearised log evidence at that discrepancy.
    pub log_evidence: f64,
    /// Root-mean-square residual `y − f(θₖ)`.
    pub rms: f64,
    /// Residuals `y − f(θₖ)` divided by `√(σᵢ² + σ_d²)`.
    pub standardised: Vec<f64>,
    /// The parameters the step was taken from.
    pub linearised_at: Vec<f64>,
}

/// A linearised prediction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prediction {
    /// The prediction moved to the posterior mean: `f + j(θ* − θₖ)`.
    pub mean: f64,
    /// `√(jΣjᵀ)`: the parameter uncertainty alone.
    pub parameter_sd: f64,
    /// `√(jΣjᵀ + σ_d²)`: with the model discrepancy.
    pub total_sd: f64,
}

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

fn not_definite(what: &str) -> QError {
    QError::Numeric {
        operation: "posterior".into(),
        message: format!("{what} is not positive definite to working precision"),
    }
}

/// Cholesky-factor the packed `n × n` matrix, refusing an indefinite one.
fn factored(ctx: &Ctx, mut packed: Vec<f64>, n: usize, what: &str) -> Result<Vec<f64>> {
    if cholesky::factor(ctx, &mut packed, n)? {
        Ok(packed)
    } else {
        Err(not_definite(what))
    }
}

fn check(data: &Data<'_>, prior: &Prior, lin: &Linearisation<'_>) -> Result<(usize, usize)> {
    let n = data.observed.len();
    let p = prior.mean.len();
    if n == 0 || p == 0 {
        return Err(invalid(
            "posterior",
            "need at least one observation and one parameter",
        ));
    }
    if data.sigma.len() != n || lin.predicted.len() != n || lin.jacobian.len() != n {
        return Err(invalid(
            "posterior.data",
            "observations, uncertainties, predictions and Jacobian rows must match in number",
        ));
    }
    if prior.sd.len() != p || lin.parameters.len() != p || lin.jacobian.iter().any(|r| r.len() != p)
    {
        return Err(invalid(
            "posterior.prior",
            "the prior, the parameters and every Jacobian row must have one entry per parameter",
        ));
    }
    let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
    if !finite(data.observed)
        || !finite(lin.predicted)
        || !finite(lin.parameters)
        || !finite(&prior.mean)
        || lin.jacobian.iter().any(|r| !finite(r))
        || data.sigma.iter().any(|s| !(*s >= 0.0 && s.is_finite()))
        || prior.sd.iter().any(|s| !(*s > 0.0 && s.is_finite()))
    {
        return Err(invalid(
            "posterior",
            "every value must be finite, the uncertainties nonnegative and the prior widths positive",
        ));
    }
    Ok((n, p))
}

/// `ln p(y)` of the linearised model for discrepancy `sd`.
fn log_evidence(
    ctx: &Ctx,
    data: &Data<'_>,
    prior: &Prior,
    lin: &Linearisation<'_>,
    sd: f64,
) -> Result<f64> {
    let n = data.observed.len();
    let p = prior.mean.len();
    let mut c = vec![0.0; cholesky::packed_len(n)];
    for i in 0..n {
        for k in 0..=i {
            let mut value = 0.0;
            for a in 0..p {
                value += lin.jacobian[i][a] * prior.sd[a] * prior.sd[a] * lin.jacobian[k][a];
            }
            if i == k {
                value += data.sigma[i] * data.sigma[i] + sd * sd;
            }
            c[cholesky::row(i) + k] = value;
        }
    }
    let factor = factored(ctx, c, n, "the evidence covariance")?;
    let mut r: Vec<f64> = (0..n)
        .map(|i| {
            let shift: f64 = (0..p)
                .map(|a| lin.jacobian[i][a] * (prior.mean[a] - lin.parameters[a]))
                .sum();
            data.observed[i] - lin.predicted[i] - shift
        })
        .collect();
    cholesky::forward(&factor, n, &mut r);
    let quadratic: f64 = r.iter().map(|x| x * x).sum();
    Ok(-0.5 * quadratic
        - 0.5 * cholesky::log_determinant(&factor, n)
        - 0.5 * n as f64 * (2.0 * std::f64::consts::PI).ln())
}

/// The discrepancy that maximises the linearised evidence in `[low, high]`.
fn maximise(
    ctx: &Ctx,
    data: &Data<'_>,
    prior: &Prior,
    lin: &Linearisation<'_>,
    low: f64,
    high: f64,
) -> Result<f64> {
    let (a, b) = (low.ln(), high.ln());
    let at = |x: f64| log_evidence(ctx, data, prior, lin, x.exp());
    let mut best = (f64::NEG_INFINITY, 0);
    let mut values = Vec::with_capacity(BRACKET_POINTS as usize);
    for k in 0..BRACKET_POINTS {
        let x = a + (b - a) * f64::from(k) / f64::from(BRACKET_POINTS - 1);
        let v = at(x)?;
        if v > best.0 {
            best = (v, values.len());
        }
        values.push(x);
    }
    let i = best.1;
    let mut lo = values[i.saturating_sub(1)];
    let mut hi = values[(i + 1).min(values.len() - 1)];
    let ratio = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut x1 = hi - ratio * (hi - lo);
    let mut x2 = lo + ratio * (hi - lo);
    let mut f1 = at(x1)?;
    let mut f2 = at(x2)?;
    for _ in 0..GOLDEN_STEPS {
        if f1 >= f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - ratio * (hi - lo);
            f1 = at(x1)?;
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + ratio * (hi - lo);
            f2 = at(x2)?;
        }
    }
    Ok((0.5 * (lo + hi)).exp())
}

/// One Gauss–Newton step of the linearised posterior, with the
/// discrepancy fixed or chosen by the evidence, and Levenberg damping
/// `damping ≥ 0` on the step (zero for the undamped step).
///
/// # Errors
/// `INVALID_INPUT` for mismatched lengths, non-finite values, negative
/// uncertainties, nonpositive prior widths, a negative damping or an empty
/// or reversed discrepancy bracket; `NUMERIC` if a covariance is not
/// positive definite; cancellation.
#[allow(
    clippy::too_many_lines,
    clippy::needless_range_loop,
    reason = "validation, discrepancy choice, precision, covariance and step in sequence, over parallel index sets"
)]
pub fn run(
    ctx: &Ctx,
    data: &Data<'_>,
    prior: &Prior,
    lin: &Linearisation<'_>,
    discrepancy: Discrepancy,
    damping: f64,
) -> Result<Posterior> {
    let (n, p) = check(data, prior, lin)?;
    if !(damping >= 0.0 && damping.is_finite()) {
        return Err(invalid(
            "posterior.damping",
            "the damping must be nonnegative",
        ));
    }
    let sd = match discrepancy {
        Discrepancy::Fixed(sd) => {
            if !(sd >= 0.0 && sd.is_finite()) {
                return Err(invalid("posterior.discrepancy", "must be nonnegative"));
            }
            sd
        }
        Discrepancy::Evidence { low, high } => {
            if !(low > 0.0 && high > low && high.is_finite()) {
                return Err(invalid(
                    "posterior.discrepancy",
                    "the bracket needs 0 < low < high, finite",
                ));
            }
            maximise(ctx, data, prior, lin, low, high)?
        }
    };
    let variance: Vec<f64> = data.sigma.iter().map(|s| s * s + sd * sd).collect();
    if variance.iter().any(|v| *v <= 0.0) {
        return Err(invalid(
            "posterior.discrepancy",
            "an observation without uncertainty needs a positive discrepancy",
        ));
    }
    let residual: Vec<f64> = (0..n)
        .map(|i| data.observed[i] - lin.predicted[i])
        .collect();
    // H = JᵀV⁻¹J + Σ₀⁻¹ and g = JᵀV⁻¹r − Σ₀⁻¹(θₖ − μ₀).
    let mut h = vec![0.0; cholesky::packed_len(p)];
    let mut g = vec![0.0; p];
    for a in 0..p {
        for b in 0..=a {
            let mut value = 0.0;
            for i in 0..n {
                value += lin.jacobian[i][a] * lin.jacobian[i][b] / variance[i];
            }
            if a == b {
                value += 1.0 / (prior.sd[a] * prior.sd[a]);
            }
            h[cholesky::row(a) + b] = value;
        }
        let mut value = 0.0;
        for i in 0..n {
            value += lin.jacobian[i][a] * residual[i] / variance[i];
        }
        g[a] = value - (lin.parameters[a] - prior.mean[a]) / (prior.sd[a] * prior.sd[a]);
    }
    let factor = factored(ctx, h.clone(), p, "the posterior precision")?;
    let mut covariance = vec![vec![0.0; p]; p];
    for b in 0..p {
        let mut column = vec![0.0; p];
        column[b] = 1.0;
        cholesky::forward(&factor, p, &mut column);
        cholesky::backward(&factor, p, &mut column);
        for a in 0..p {
            covariance[a][b] = column[a];
        }
    }
    let step = if damping == 0.0 {
        let mut x = g.clone();
        cholesky::forward(&factor, p, &mut x);
        cholesky::backward(&factor, p, &mut x);
        x
    } else {
        let mut damped = h;
        for a in 0..p {
            damped[cholesky::row(a) + a] *= 1.0 + damping;
        }
        let damped = factored(ctx, damped, p, "the damped precision")?;
        let mut x = g.clone();
        cholesky::forward(&damped, p, &mut x);
        cholesky::backward(&damped, p, &mut x);
        x
    };
    let mean: Vec<f64> = (0..p).map(|a| lin.parameters[a] + step[a]).collect();
    let sds: Vec<f64> = (0..p).map(|a| covariance[a][a].sqrt()).collect();
    let correlation = (0..p)
        .map(|a| {
            (0..p)
                .map(|b| covariance[a][b] / (sds[a] * sds[b]))
                .collect()
        })
        .collect();
    let rms = (residual.iter().map(|r| r * r).sum::<f64>() / n as f64).sqrt();
    let standardised = (0..n).map(|i| residual[i] / variance[i].sqrt()).collect();
    Ok(Posterior {
        mean,
        step,
        covariance,
        sd: sds,
        correlation,
        discrepancy: sd,
        log_evidence: log_evidence(ctx, data, prior, lin, sd)?,
        rms,
        standardised,
        linearised_at: lin.parameters.to_vec(),
    })
}

impl Posterior {
    /// The linearised predictive distribution of a case predicted as
    /// `predicted` at the parameters the step was taken from, with Jacobian
    /// row `jacobian`.
    ///
    /// # Errors
    /// `INVALID_INPUT` for a Jacobian row of the wrong length or non-finite
    /// values.
    pub fn predict(&self, predicted: f64, jacobian: &[f64]) -> Result<Prediction> {
        let p = self.mean.len();
        if jacobian.len() != p || !predicted.is_finite() || jacobian.iter().any(|x| !x.is_finite())
        {
            return Err(invalid(
                "posterior.predict",
                "need a finite prediction and one finite Jacobian entry per parameter",
            ));
        }
        let shift: f64 = (0..p).map(|a| jacobian[a] * self.step[a]).sum();
        let mut variance = 0.0;
        for a in 0..p {
            for b in 0..p {
                variance += jacobian[a] * self.covariance[a][b] * jacobian[b];
            }
        }
        let variance = variance.max(0.0);
        Ok(Prediction {
            mean: predicted + shift,
            parameter_sd: variance.sqrt(),
            total_sd: (variance + self.discrepancy * self.discrepancy).sqrt(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic pseudo-random sequence in (−1, 1).
    fn noise(k: usize) -> f64 {
        let x = ((k as f64 + 1.0) * 12.9898).sin() * 43_758.545_3;
        2.0 * (x - x.floor()) - 1.0
    }

    #[test]
    fn a_linear_model_reaches_the_closed_form_posterior_in_one_step() {
        let ctx = Ctx::new();
        // y = 2 + 0.5 x, exact, with σ = 0.1 and a broad prior.
        let xs: Vec<f64> = (0..8).map(|k| f64::from(k) - 3.5).collect();
        let observed: Vec<f64> = xs.iter().map(|x| 2.0 + 0.5 * x).collect();
        let sigma = vec![0.1; xs.len()];
        let jacobian: Vec<Vec<f64>> = xs.iter().map(|x| vec![1.0, *x]).collect();
        let start = [0.3, -1.0];
        let predicted: Vec<f64> = xs.iter().map(|x| start[0] + start[1] * x).collect();
        let prior = Prior {
            mean: vec![0.0, 0.0],
            sd: vec![100.0, 100.0],
        };
        let post = run(
            &ctx,
            &Data {
                observed: &observed,
                sigma: &sigma,
            },
            &prior,
            &Linearisation {
                parameters: &start,
                predicted: &predicted,
                jacobian: &jacobian,
            },
            Discrepancy::Fixed(0.0),
            0.0,
        )
        .unwrap();
        assert!((post.mean[0] - 2.0).abs() < 1e-5 && (post.mean[1] - 0.5).abs() < 1e-5);
        // Centred x: Σ = σ² diag(1/N, 1/Σx²) up to the prior's 1e-4 shrinkage.
        let sxx: f64 = xs.iter().map(|x| x * x).sum();
        assert!((post.covariance[0][0] - 0.01 / 8.0).abs() < 1e-8);
        assert!((post.covariance[1][1] - 0.01 / sxx).abs() < 1e-8);
        assert!(post.correlation[0][1].abs() < 1e-8);
        let at = post.predict(0.3 - 2.0, &[1.0, 2.0]).unwrap();
        assert!((at.mean - 3.0).abs() < 1e-5);
        let expected = (0.01 / 8.0 + 4.0 * 0.01 / sxx).sqrt();
        assert!((at.parameter_sd - expected).abs() < 1e-5 * expected);
        assert_eq!(at.parameter_sd.to_bits(), at.total_sd.to_bits());
    }

    #[test]
    fn the_evidence_recovers_the_scatter_the_parameters_cannot_explain() {
        let ctx = Ctx::new();
        let n = 400;
        let xs: Vec<f64> = (0..n)
            .map(|k| f64::from(k) / f64::from(n) * 4.0 - 2.0)
            .collect();
        // Uniform noise of half-width 0.6 has standard deviation 0.6/√3.
        let truth = 0.6 / 3.0_f64.sqrt();
        let observed: Vec<f64> = xs
            .iter()
            .enumerate()
            .map(|(k, x)| 1.0 - 0.7 * x + 0.6 * noise(k))
            .collect();
        let sigma = vec![0.05; xs.len()];
        let jacobian: Vec<Vec<f64>> = xs.iter().map(|x| vec![1.0, *x]).collect();
        let start = [1.0, -0.7];
        let predicted: Vec<f64> = xs.iter().map(|x| 1.0 - 0.7 * x).collect();
        let post = run(
            &ctx,
            &Data {
                observed: &observed,
                sigma: &sigma,
            },
            &Prior {
                mean: vec![0.0, 0.0],
                sd: vec![10.0, 10.0],
            },
            &Linearisation {
                parameters: &start,
                predicted: &predicted,
                jacobian: &jacobian,
            },
            Discrepancy::Evidence {
                low: 1e-3,
                high: 10.0,
            },
            0.0,
        )
        .unwrap();
        let fitted = (post.discrepancy * post.discrepancy + 0.05 * 0.05).sqrt();
        assert!((fitted - truth).abs() < 0.1 * truth, "{fitted} {truth}");
        // Fixing the discrepancy elsewhere lowers the evidence.
        for other in [0.5 * post.discrepancy, 2.0 * post.discrepancy] {
            let worse = run(
                &ctx,
                &Data {
                    observed: &observed,
                    sigma: &sigma,
                },
                &Prior {
                    mean: vec![0.0, 0.0],
                    sd: vec![10.0, 10.0],
                },
                &Linearisation {
                    parameters: &start,
                    predicted: &predicted,
                    jacobian: &jacobian,
                },
                Discrepancy::Fixed(other),
                0.0,
            )
            .unwrap();
            assert!(worse.log_evidence < post.log_evidence);
        }
    }

    #[test]
    fn a_parameter_the_data_do_not_see_keeps_its_prior_and_bad_input_is_refused() {
        let ctx = Ctx::new();
        let observed = [1.0, 2.0, 3.0];
        let sigma = [0.1; 3];
        // The second parameter has a zero Jacobian column.
        let jacobian = vec![vec![1.0, 0.0]; 3];
        let start = [0.0, 0.4];
        let predicted = [0.0; 3];
        let prior = Prior {
            mean: vec![0.0, 0.4],
            sd: vec![1.0, 0.25],
        };
        let lin = Linearisation {
            parameters: &start,
            predicted: &predicted,
            jacobian: &jacobian,
        };
        let data = Data {
            observed: &observed,
            sigma: &sigma,
        };
        let post = run(&ctx, &data, &prior, &lin, Discrepancy::Fixed(0.0), 0.0).unwrap();
        assert!((post.sd[1] - 0.25).abs() < 1e-12);
        assert!(post.step[1].abs() < 1e-12);
        let damped = run(&ctx, &data, &prior, &lin, Discrepancy::Fixed(0.0), 1.0).unwrap();
        assert!(damped.step[0].abs() < post.step[0].abs());
        assert_eq!(damped.covariance, post.covariance);
        let short = Data {
            observed: &observed[..2],
            sigma: &sigma,
        };
        assert_eq!(
            run(&ctx, &short, &prior, &lin, Discrepancy::Fixed(0.0), 0.0)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        let zero = Data {
            observed: &observed,
            sigma: &[0.0; 3],
        };
        assert_eq!(
            run(&ctx, &zero, &prior, &lin, Discrepancy::Fixed(0.0), 0.0)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert!(post.predict(0.0, &[1.0]).is_err());
    }
}
