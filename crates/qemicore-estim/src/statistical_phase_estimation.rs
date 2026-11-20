//! Statistical phase estimation: the ground energy from single-ancilla
//! Hadamard tests at randomly sampled times, after Lin and Tong (2022).
//!
//! # The idea
//!
//! Let `x_k = τ(E_k − c)` be the scaled eigenvalues and `p_k` the weights of
//! the initial state. Its spectral cumulative distribution
//! `C(x) = Σ_{x_k ≤ x} p_k` jumps by `p₀` at the ground energy, so the first
//! jump locates `E₀` provided `p₀` is not small — and a *smoothed* `C` is a
//! Fourier series whose coefficients are the signal `Z_j = ⟨ψ|U^j|ψ⟩`,
//! `U = e^{-i(H−c)τ}`, each one a Hadamard test of depth `j`. Sampling `j`
//! in proportion to its Fourier weight gives an unbiased estimator of the
//! smoothed distribution at **every** `x` from one data set, with maximal
//! depth `~1/ε` and total evolution time `~1/(ε η²)` for a precision `ε` and
//! an overlap bound `p₀ ≥ η` (the paper's scalings; the constants below are
//! this module's own and are derived here).
//!
//! # The filter this module uses, and how it differs from the paper
//!
//! Lin and Tong build their approximate Heaviside from a Chebyshev-based
//! mollifier. This module convolves the `2π`-periodic square wave
//! `Θ(x) = 1` on `[0, π)`, `0` on `[−π, 0)` with a wrapped Gaussian of
//! width `s` and truncates at harmonic `d`:
//!
//! ```text
//! F(x) = 1/2 + (2/π) Σ_{j odd, j ≤ d} w_j sin(jx),     w_j = e^{-s²j²/2} / j
//! ```
//!
//! because every bound it needs is elementary. Untruncated, `F` is the
//! probability that `x − sG` (mod `2π`, `G` standard normal) lies in
//! `[0, π)`: it is in `[0, 1]`, at least `1 − erfc(δ/(s√2))` on `[δ, π − δ]`
//! and at most `erfc(δ/(s√2))` on `[−π + δ, −δ]`. Truncation moves it by at
//! most `(2/π) Σ_{j>d, odd} w_j ≤ (2/π)·e^{-s²a²/2}(1 + 1/(2s²a))/a`,
//! `a = d + 2`. With both errors at `η/16`, and all scaled eigenvalues and
//! query points in `[−π/3, π/3 + δ]`, `δ ≤ π/6`, the smoothed distribution
//! `C̃(x) = Σ_k p_k F(x − x_k) = 1/2 + (2/π) Σ_j w_j Im(e^{ijx} Z_j)`
//! satisfies
//!
//! ```text
//! C(x − δ) − η/8  ≤  C̃(x)  ≤  C(x + δ) + η/8 .
//! ```
//!
//! # The estimator
//!
//! One sample draws an odd `J` with probability `w_J/W`, `W = Σ w_j`, runs
//! one shot of each quadrature at depth `J` (`X, Y = ±1`) and contributes
//! `g = 1/2 + (2W/π)(X sin Jx + Y cos Jx)`, whose mean is `C̃(x)`. Since
//! `|X sin + Y cos| ≤ √2`, Hoeffding gives, for the mean `Ḡ` of `N` samples
//! at `M` fixed points at once,
//!
//! ```text
//! P(∃m: |Ḡ(x_m) − C̃(x_m)| ≥ t) ≤ 2M exp(−N t² π² / (16 W²)) .
//! ```
//!
//! # The search, and the guarantee
//!
//! The points are a fixed grid of spacing `δ` over `[−π/3, π/3 + δ)`, so the
//! union bound covers whatever path the search takes — the adaptivity that a
//! bound over visited points alone would not license. With `t = η/8`, call a
//! point *high* when `Ḡ(x) > η/2`. A high point has `C(x + δ) > η/4 > 0`,
//! so `x₀ ≤ x + δ`; a low one has `C(x − δ) ≤ 3η/4 < p₀`, so `x₀ > x − δ`.
//! The ends are low and high a priori. Bisection therefore ends with
//! adjacent grid points bracketing `x₀` within `(x_lo − δ, x_hi + δ]`, of
//! width `3δ`, and with `δ = 2τε/3` the midpoint is within `ε` of `E₀` with
//! probability at least `1 − failure_probability`, **given** `p₀ ≥ η`.
//! `E₀` here is the lowest level the state has weight on. No monotonicity of
//! `Ḡ` is used. Differences from the paper, besides the filter: the paper's
//! CERTIFY step uses majority votes over independent batches where this
//! module uses one batch and a union bound over the grid, and the paper's
//! constants are not reproduced.
//!
//! # Product formulas
//!
//! With `Evolution::Trotter` the signal is `⟨ψ|S^j|ψ⟩` for one fixed formula
//! `S`, an exact Fourier series in the eigenphases of `S`. The search then
//! finds the lowest eigenphase of the formula; the finite-sample statement
//! assumes those eigenphases lie where the exact ones do, which the run does
//! not certify, so the result is labelled an estimate and the measured
//! product-formula term is reported beside it, never folded in.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

pub use crate::hadamard_test::Evolution;
use crate::hadamard_test::{Engine, MAX_DEPTH};
use crate::series::{Plan, collect, standing, stated_failure};
pub use crate::solver::Sampling;
use crate::solver::{Overlap, Solution, System, positive, probability};
use crate::stats::{ceil_count, normal_two_sided_quantile};

/// `τ·radius`: the scaled spectrum lies in `[−π/3, π/3]`.
pub const WINDOW: f64 = std::f64::consts::FRAC_PI_3;

/// Largest phase resolution `δ` the bounds hold for.
pub const MAX_RESOLUTION: f64 = std::f64::consts::FRAC_PI_6;

/// Stream label of the sampled harmonics and shots.
const STREAM: u64 = 0x4C49_4E54;

/// What to estimate and how.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Target precision `ε` of the energy.
    pub precision: f64,
    /// Lower bound `η` on the weight of the ground level in the state.
    pub overlap: f64,
    /// Probability with which the stated precision may fail.
    pub failure_probability: f64,
    /// Exact evolution or a product formula.
    pub evolution: Evolution,
    /// Analytic, guaranteed or fixed sampling.
    pub sampling: Sampling,
    /// Seed of the sample stream; `None` takes the context's seed.
    pub seed: Option<u64>,
}

impl Options {
    /// Precision `ε` at overlap bound `η`, failure probability `0.01`, exact
    /// evolution and the guaranteed sample count.
    #[must_use]
    pub const fn new(precision: f64, overlap: f64) -> Self {
        Self {
            precision,
            overlap,
            failure_probability: 0.01,
            evolution: Evolution::Exact,
            sampling: Sampling::Guaranteed,
            seed: None,
        }
    }
}

/// Every derived parameter of one run, computed before anything is sampled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Design {
    /// Evolution time `τ = π/(3·radius)` of one application.
    pub tau: f64,
    /// Phase resolution `δ = 2τε/3`.
    pub resolution: f64,
    /// Width `s` of the Gaussian mollifier.
    pub width: f64,
    /// Largest harmonic `d`: the deepest circuit applies the unitary `d` times.
    pub harmonics: u64,
    /// `W = Σ_{j odd ≤ d} e^{-s²j²/2}/j`.
    pub weight: f64,
    /// Bound on `|C̃ − C|` away from the jumps: Gaussian tail plus truncation.
    pub filter_error: f64,
    /// Points of the search grid.
    pub grid_points: u64,
    /// Samples the Hoeffding bound asks for at the stated failure probability.
    pub samples: u64,
    /// `d·τ`: evolution time of the deepest circuit.
    pub max_evolution_time: f64,
    /// `2·N·τ·E[J]`: expected evolution time summed over all shots.
    pub expected_total_evolution_time: f64,
}

/// What a run returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// The energy in the common solver shape.
    pub solution: Solution,
    /// The derived parameters.
    pub design: Design,
    /// The bracket: under the guarantee the ground level lies in
    /// `(interval.0, interval.1]`.
    pub interval: (f64, f64),
    /// The search: `(energy of the grid point, estimate of C̃ there)`.
    pub evaluations: Vec<(f64, f64)>,
    /// Samples actually drawn; zero in analytic mode.
    pub samples: u64,
}

/// `(2/π)·e^{-s²a²/2}(1 + 1/(2s²a))/a` with `a = d + 2`: the bound on the
/// truncation error of the filter at harmonic `d`.
fn truncation_bound(width: f64, harmonics: u64) -> f64 {
    let a = harmonics as f64 + 2.0;
    let s2 = width * width;
    std::f64::consts::FRAC_2_PI * (-0.5 * s2 * a * a).exp() * (1.0 + 1.0 / (2.0 * s2 * a)) / a
}

/// The parameters of a run on `system`, without running it.
///
/// # Errors
/// [`QError::InvalidInput`] for a precision that is not positive or is
/// coarser than `3·radius/4` (the window already says more), an overlap or
/// failure probability outside `(0, 1)`, or a Hamiltonian that is a multiple
/// of the identity; [`QError::Unsupported`] when the precision needs a
/// circuit deeper than [`MAX_DEPTH`] or a sample count that is not
/// representable.
pub fn design(system: &System, options: &Options) -> Result<Design> {
    let epsilon = positive("statistical_phase_estimation.precision", options.precision)?;
    let eta = probability("statistical_phase_estimation.overlap", options.overlap)?;
    let failure = probability(
        "statistical_phase_estimation.failure_probability",
        options.failure_probability,
    )?;
    let radius = system.radius();
    if radius <= 0.0 {
        return Err(QError::InvalidInput {
            field: "statistical_phase_estimation.hamiltonian".into(),
            message: "the Hamiltonian is a multiple of the identity; its energy is its \
                      coefficient and there is nothing to estimate"
                .into(),
        });
    }
    let tau = WINDOW / radius;
    let resolution = 2.0 * tau * epsilon / 3.0;
    if resolution > MAX_RESOLUTION {
        return Err(QError::InvalidInput {
            field: "statistical_phase_estimation.precision".into(),
            message: format!(
                "a precision of {epsilon} is coarser than three quarters of the spectral \
                 radius bound {radius}"
            ),
        });
    }
    // erfc(δ/(s√2)) = η/16.
    let width = resolution / normal_two_sided_quantile(eta / 16.0)?;
    let mut harmonics = 1;
    while truncation_bound(width, harmonics) > eta / 16.0 {
        harmonics += 2;
        if harmonics > MAX_DEPTH {
            return Err(QError::Unsupported {
                what: format!("a filter of more than {MAX_DEPTH} harmonics"),
                hint: Some(
                    "one circuit holds at most that many applications; ask for a coarser \
                     precision"
                        .into(),
                ),
            });
        }
    }
    let (mut weight, mut mean_harmonic) = (0.0, 0.0);
    for j in (1..=harmonics).step_by(2) {
        let gaussian = (-0.5 * width * width * (j as f64) * (j as f64)).exp();
        weight += gaussian / j as f64;
        mean_harmonic += gaussian;
    }
    mean_harmonic /= weight;
    let grid_points = ceil_count(2.0 * WINDOW / resolution)? + 1;
    let t = eta / 8.0;
    let samples = ceil_count(
        16.0 * weight * weight * (2.0 * grid_points as f64 / failure).ln()
            / (std::f64::consts::PI.powi(2) * t * t),
    )?;
    Ok(Design {
        tau,
        resolution,
        width,
        harmonics,
        weight,
        filter_error: eta / 16.0 + truncation_bound(width, harmonics),
        grid_points,
        samples,
        max_evolution_time: harmonics as f64 * tau,
        expected_total_evolution_time: 2.0 * samples as f64 * tau * mean_harmonic,
    })
}

/// Estimate the ground energy of `system` by the filtered spectral
/// distribution of its initial state.
///
/// # Errors
/// As [`design`] and [`Engine::new`]; [`QError::InvalidInput`] for a fixed
/// sample count of zero and [`QError::Unsupported`] for one above
/// [`crate::measure::MAX_SHOTS`]; [`QError::MemoryExceeded`];
/// [`QError::Cancelled`].
pub fn run(ctx: &Ctx, system: &System, options: &Options) -> Result<Output> {
    let design = design(system, options)?;
    let engine = Engine::new(ctx, system, options.evolution.at(design.tau))?;
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the harmonic count is at most MAX_DEPTH"
    )]
    let slots = design.harmonics as usize + 1;
    let weights: Vec<f64> = (0..slots)
        .map(|j| {
            if j % 2 == 1 {
                (-0.5 * (design.width * j as f64).powi(2)).exp() / j as f64
            } else {
                0.0
            }
        })
        .collect();
    // C̃(x) = 1/2 + (2/π) Σ_j w_j Im(e^{ijx} Z_j).
    let plan = Plan {
        rotation: system.center() * design.tau,
        prefactor: std::f64::consts::FRAC_2_PI,
        sampling: options.sampling,
        required: design.samples,
        seed: options.seed.unwrap_or_else(|| ctx.seed()),
        stream: STREAM,
    };
    let harmonics = collect(ctx, &engine, &weights, &plan)?;
    // Bisection over the fixed grid x_i = −π/3 + i·δ.
    let eta = options.overlap;
    let point = |i: u64| (i as f64).mul_add(design.resolution, -WINDOW);
    let energy = |x: f64| system.center() + x / design.tau;
    let (mut low, mut high) = (0, design.grid_points - 1);
    let mut evaluations = Vec::new();
    while high - low > 1 {
        ctx.check_cancelled()?;
        let mid = low + (high - low) / 2;
        let value = 0.5 + harmonics.evaluate(point(mid));
        evaluations.push((energy(point(mid)), value));
        if value > 0.5 * eta {
            high = mid;
        } else {
            low = mid;
        }
    }
    let (guaranteed, assurance) = standing(options.sampling, design.samples, options.evolution);
    Ok(Output {
        solution: Solution {
            method: "statistical phase estimation (filtered spectral distribution)",
            energy: energy(0.5 * (point(low) + point(high))),
            error: guaranteed.then_some(options.precision),
            failure_probability: stated_failure(
                options.sampling,
                guaranteed,
                options.failure_probability,
            ),
            assurance,
            cost: harmonics.cost,
            overlap: Overlap::AtLeast(eta),
            trotter: engine.trotter_term(ctx)?,
            classical: system.classical()?,
        },
        design,
        interval: (
            energy(point(low) - design.resolution),
            energy(point(high) + design.resolution),
        ),
        evaluations,
        samples: harmonics.drawn,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The truncated filter against its definition: within the stated error
    /// of the square wave away from the jumps, summed directly.
    #[test]
    fn the_filter_approximates_the_square_wave_as_bounded() {
        let (resolution, eta) = (0.05, 0.3);
        let width = resolution / normal_two_sided_quantile(eta / 16.0).unwrap();
        let mut harmonics = 1;
        while truncation_bound(width, harmonics) > eta / 16.0 {
            harmonics += 2;
        }
        let filter = |x: f64| {
            (1..=harmonics).step_by(2).fold(0.5, |acc, j: u64| {
                let j = j as f64;
                acc + std::f64::consts::FRAC_2_PI * (-0.5 * width * width * j * j).exp() / j
                    * (j * x).sin()
            })
        };
        let bound = eta / 8.0;
        let mut x = resolution;
        while x <= std::f64::consts::PI - resolution {
            assert!((filter(x) - 1.0).abs() <= bound, "F({x}) = {}", filter(x));
            assert!(filter(-x).abs() <= bound, "F(−{x}) = {}", filter(-x));
            x += 0.01;
        }
        // The tail bound really bounds the tail it is for.
        let tail: f64 = (harmonics + 2..harmonics + 20_000)
            .step_by(2)
            .map(|j| {
                let j = j as f64;
                std::f64::consts::FRAC_2_PI * (-0.5 * width * width * j * j).exp() / j
            })
            .sum();
        assert!(tail <= truncation_bound(width, harmonics));
    }
}
