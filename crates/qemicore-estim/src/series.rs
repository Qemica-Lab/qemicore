//! The randomised single-shot Fourier estimator the filtered methods share.
//!
//! [`crate::statistical_phase_estimation`] and [`crate::gaussian_filter`]
//! both estimate a function of the form
//!
//! ```text
//! f(θ) = prefactor · Σ_n w_n · Im(e^{inθ} Z_n),     Z_n = ⟨ψ|U^n|ψ⟩
//! ```
//!
//! with non-negative weights `w_n`. Exactly, the terms are the signal times
//! its weight. Sampled, one sample draws `n` with probability `w_n/W`,
//! `W = Σ w_n`, runs one shot of each quadrature of the Hadamard test at
//! depth `n` — `X, Y = ±1` with `E[X + iY] = Z_n` — and contributes
//! `prefactor·W·Im(e^{inθ}(X + iY))`, whose mean over the draw of `n` and
//! the shots is `f(θ)` and whose magnitude is at most `√2·prefactor·W`.
//! The shots of one harmonic are summed once and the sum serves every `θ`.
//!
//! The engine's circuit carries the identity term `c` of the Hamiltonian as
//! a phase on the ancilla. The signal of `e^{-i(H−c)τ}` is the engine's
//! rotated by `e^{+icnτ}`; the rotation is applied to the measured pair
//! classically, which changes neither the mean relation nor the bound.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::Complex;
use qemicore_sim::rng::SplitMix64;
use qemicore_tensor::workspace::Reservation;

use crate::exact::phase;
use crate::hadamard_test::{Engine, Evolution, Word};
use crate::measure::{check_shots, derive_seed};
use crate::solver::{Assurance, Cost, Sampling};

/// What one run of the estimator reduces to.
#[derive(Debug, Clone)]
pub(crate) struct Harmonics {
    terms: Vec<Complex>,
    prefactor: f64,
    /// Samples drawn; zero when analytic.
    pub(crate) drawn: u64,
    /// Depth and repetitions of the circuits behind the terms.
    pub(crate) cost: Cost,
}

impl Harmonics {
    /// `f(θ)`.
    pub(crate) fn evaluate(&self, theta: f64) -> f64 {
        self.prefactor
            * self
                .terms
                .iter()
                .enumerate()
                .fold(0.0, |acc, (n, c)| acc + (phase(n as f64 * theta) * *c).im)
    }
}

/// How one run reads the signal.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Plan {
    /// `c·τ`: the rotation per harmonic that removes the identity term.
    pub(crate) rotation: f64,
    /// The prefactor of the exact Fourier sum.
    pub(crate) prefactor: f64,
    /// Analytic, guaranteed or fixed sampling.
    pub(crate) sampling: Sampling,
    /// The sample count of `Sampling::Guaranteed`.
    pub(crate) required: u64,
    /// Seed of the sample stream.
    pub(crate) seed: u64,
    /// Stream label of the calling method.
    pub(crate) stream: u64,
}

/// Collect the harmonics `1..weights.len()` of `engine`'s signal, exactly or
/// from single shots at randomly drawn depths.
///
/// # Errors
/// [`QError::InvalidInput`] for a fixed sample count of zero;
/// [`QError::Unsupported`] for a count above [`crate::measure::MAX_SHOTS`];
/// [`QError::MemoryExceeded`] for the per-harmonic tables;
/// [`QError::Cancelled`]; the refusals of [`Engine::series`].
pub(crate) fn collect(
    ctx: &Ctx,
    engine: &Engine<'_>,
    weights: &[f64],
    plan: &Plan,
) -> Result<Harmonics> {
    let slots = weights.len();
    let _memory = Reservation::new(ctx, 80 * slots as u64)?;
    let raw = engine.series(ctx, slots as u64 - 1)?;
    let rotation = |n: usize| phase(plan.rotation * n as f64);
    let mut cost = Cost::default();
    let count = match plan.sampling {
        Sampling::Analytic => {
            for (n, _) in weights.iter().enumerate().filter(|(_, w)| **w > 0.0) {
                engine.record(&mut cost, &Word::power(n as u64), 0);
            }
            return Ok(Harmonics {
                terms: (0..slots)
                    .map(|n| (raw[n] * rotation(n)).scale(weights[n]))
                    .collect(),
                prefactor: plan.prefactor,
                drawn: 0,
                cost,
            });
        }
        Sampling::Fixed(count) => count,
        Sampling::Guaranteed => {
            usize::try_from(plan.required).map_err(|_| QError::Unsupported {
                what: format!("{} samples", plan.required),
                hint: None,
            })?
        }
    };
    check_shots(count)?;
    let mut cumulative = Vec::with_capacity(slots);
    let mut running = 0.0;
    for w in weights {
        running += w;
        cumulative.push(running);
    }
    let mut rng = SplitMix64::new(derive_seed(plan.seed, plan.stream, 0));
    let mut sums = vec![Complex::ZERO; slots];
    let mut counts = vec![0u64; slots];
    // One shot of a quadrature of expectation μ: the ancilla reads 1 with
    // probability (1 − μ)/2, and the shot is then −1.
    let shot = |mu: f64, draw: f64| if draw < 0.5 * (1.0 - mu) { -1.0 } else { 1.0 };
    for sample in 0..count {
        if sample % (1 << 16) == 0 {
            ctx.check_cancelled()?;
        }
        let r = rng.next_f64() * running;
        let n = cumulative.partition_point(|&c| c <= r).min(slots - 1);
        let x = shot(raw[n].re, rng.next_f64());
        let y = shot(raw[n].im, rng.next_f64());
        sums[n] += Complex::new(x, y);
        counts[n] += 1;
    }
    for (n, &shots) in counts.iter().enumerate() {
        if shots > 0 {
            engine.record(&mut cost, &Word::power(n as u64), shots);
        }
    }
    Ok(Harmonics {
        terms: (0..slots).map(|n| sums[n] * rotation(n)).collect(),
        prefactor: plan.prefactor * running / count as f64,
        drawn: count as u64,
        cost,
    })
}

/// Whether a run at this sampling carries its method's guarantee, and what
/// its result is therefore labelled.
///
/// A product formula turns a bound into an estimate: the finite-sample
/// statement is then about the formula's eigenphases and assumes they lie
/// where the exact ones do.
pub(crate) fn standing(
    sampling: Sampling,
    required: u64,
    evolution: Evolution,
) -> (bool, Assurance) {
    let guaranteed = match sampling {
        Sampling::Analytic | Sampling::Guaranteed => true,
        Sampling::Fixed(count) => count as u64 >= required,
    };
    let assurance = match (guaranteed, evolution) {
        (true, Evolution::Exact) => Assurance::Bound,
        (true, Evolution::Trotter { .. }) => Assurance::Estimate,
        (false, _) => Assurance::Heuristic,
    };
    (guaranteed, assurance)
}

/// The failure probability a guaranteed run states: zero when analytic.
pub(crate) fn stated_failure(sampling: Sampling, guaranteed: bool, failure: f64) -> Option<f64> {
    match sampling {
        Sampling::Analytic => Some(0.0),
        _ => guaranteed.then_some(failure),
    }
}
