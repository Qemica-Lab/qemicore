//! Robust phase estimation: a single-ancilla, low-depth phase estimation
//! for an eigenstate or a state dominated by one.
//!
//! # The method
//!
//! Kitaev's iterative idea in the multi-generation form of Kimmel, Low and
//! Yoder (2015): generation `j = 0..K−1` runs Hadamard tests of `U^{2^j}`,
//! `U = e^{-i(H−c)τ}`, and reads the angle of the measured signal,
//! `ϑ_j ≈ 2^j x mod 2π` with `x = (E − c)τ` the phase of the dominant
//! level. Generation 0 fixes `x` roughly; each later generation knows
//! `2^j x` only modulo `2π` — `x` modulo `2π/2^j` — and picks the candidate
//! nearest to the previous estimate. There is no quantum Fourier transform
//! and no phase register: one ancilla, and circuits of depth `1, 2, 4, …`.
//!
//! # The guarantee, derived
//!
//! **Refinement.** If every `ϑ_j` is within `π/3` of `2^j x` on the circle,
//! then `|x̂_j − x| < π/(3·2^j)` for every `j`. Induction: the candidates of
//! generation `j` are `2π/2^j` apart and the true-branch candidate is within
//! `π/(3·2^j)` of `x`; the previous estimate is within `2π/(3·2^j)` of `x`;
//! so the true-branch candidate is within `π/2^j`, half the spacing, of the
//! previous estimate and is the one chosen.
//!
//! **Angle error.** The measured signal is `ẑ = p e^{-i2^j x} + r + e`: the
//! dominant level of weight `p`, the other levels with `|r| ≤ 1 − p`, and
//! shot noise with both components below `t` in magnitude, so `|e| < √2·t`.
//! The angle between `ẑ` and the dominant term is at most
//! `arcsin((1 − p + √2 t)/p)`, which decreases in `p`. With `p ≥ η` and
//!
//! ```text
//! t = (η(1 + √3/2) − 1)/√2
//! ```
//!
//! it is below `π/3`. This needs `η > 2/(2 + √3) ≈ 0.536`: the method is for
//! a prepared eigenstate or a high-overlap state, and below that bound it is
//! refused, not attempted — the low-overlap regime belongs to
//! [`crate::statistical_phase_estimation`] and [`crate::krylov`].
//!
//! **Shots.** One quadrature of `M` shots misses its mean by `t` or more
//! with probability at most `2 exp(−M t²/2)` (Hoeffding, range 2). Over `K`
//! generations of two quadratures, `M = ⌈2 ln(4K/δ)/t²⌉` makes every one
//! hold with probability at least `1 − δ`.
//!
//! **Result.** With `τ = π/(2·radius)` the phase lies in `[−π/2, π/2]`, the
//! first angle is unambiguous, and `K` generations give
//! `|Ê − E| < π/(3·2^{K−1}·τ)` with probability at least `1 − δ`, for the
//! level of weight at least `η` — which is the ground level only if the
//! state is dominated by it. The deepest circuit applies `U` `2^{K−1}` times
//! and the total evolution time is `2Mτ(2^K − 1)`: both `∝ 1/ε`, the
//! Heisenberg scaling, up to the `ln K` in `M`.
//!
//! # How this differs from Kimmel, Low and Yoder
//!
//! Their schedule gives early generations more shots than late ones and
//! bounds the *variance* of the estimate with exact Heisenberg scaling; this
//! module uses the same number of shots in every generation and a union
//! bound, which costs a `ln K` factor and buys an explicit failure
//! probability. Their tolerance to additive measurement errors is stated for
//! the outcome probabilities; the tolerance here is derived above in terms
//! of the overlap. Neither their constants nor their theorem is asserted.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use crate::exact::phase;
pub use crate::hadamard_test::Evolution;
use crate::hadamard_test::{Engine, MAX_DEPTH, Meter, Readout, Word};
use crate::measure::check_shots;
use crate::series::standing;
pub use crate::solver::Sampling;
use crate::solver::{Overlap, Solution, System, positive, probability};
use crate::stats::ceil_count;

/// `2/(2 + √3)`: the overlap bound must exceed this.
pub const MIN_OVERLAP: f64 = 0.535_898_384_862_245_4;

/// What to estimate and how.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Target precision `ε` of the energy.
    pub precision: f64,
    /// Lower bound `η` on the weight of the dominant level; above
    /// [`MIN_OVERLAP`].
    pub overlap: f64,
    /// Probability with which the stated precision may fail.
    pub failure_probability: f64,
    /// Exact evolution or a product formula.
    pub evolution: Evolution,
    /// Analytic, guaranteed or fixed sampling.
    pub sampling: Sampling,
    /// Seed of the outcome streams; `None` takes the context's seed.
    pub seed: Option<u64>,
}

impl Options {
    /// Precision `ε` at overlap bound `η`, failure probability `0.01`, exact
    /// evolution and the guaranteed shot count.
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

/// The derived parameters of one run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Design {
    /// Evolution time `τ = π/(2·radius)` of one application.
    pub tau: f64,
    /// Number of generations `K`.
    pub generations: u32,
    /// Tolerance `t` on each measured quadrature.
    pub tolerance: f64,
    /// Shots per quadrature per generation the Hoeffding bound asks for.
    pub shots: u64,
    /// `π/(3·2^{K−1}·τ)`: the precision the generations deliver, at most the
    /// one asked for.
    pub precision: f64,
    /// `2^{K−1}·τ`: evolution time of the deepest circuit.
    pub max_evolution_time: f64,
    /// `2·shots·τ·(2^K − 1)`: evolution time summed over all shots.
    pub total_evolution_time: f64,
}

/// What a run returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// The energy in the common solver shape.
    pub solution: Solution,
    /// The derived parameters.
    pub design: Design,
    /// The energy estimate after each generation.
    pub generations: Vec<f64>,
}

/// The parameters of a run on `system`, without running it.
///
/// # Errors
/// [`QError::InvalidInput`] for a precision or failure probability out of
/// range, an overlap bound not in `(MIN_OVERLAP, 1]`, or a Hamiltonian that
/// is a multiple of the identity; [`QError::Unsupported`] when the precision
/// needs a circuit deeper than [`MAX_DEPTH`].
pub fn design(system: &System, options: &Options) -> Result<Design> {
    let epsilon = positive("robust_phase_estimation.precision", options.precision)?;
    let failure = probability(
        "robust_phase_estimation.failure_probability",
        options.failure_probability,
    )?;
    let eta = options.overlap;
    if eta.is_nan() || eta <= MIN_OVERLAP || eta > 1.0 {
        return Err(QError::InvalidInput {
            field: "robust_phase_estimation.overlap".into(),
            message: format!(
                "an overlap bound of {eta} is not in ({MIN_OVERLAP:.4}, 1]: below it the \
                 other levels can turn the measured angle by more than π/3 and the refinement \
                 has no guarantee; use statistical phase estimation or a Krylov method"
            ),
        });
    }
    let radius = system.radius();
    if radius <= 0.0 {
        return Err(QError::InvalidInput {
            field: "robust_phase_estimation.hamiltonian".into(),
            message: "the Hamiltonian is a multiple of the identity; its energy is its \
                      coefficient and there is nothing to estimate"
                .into(),
        });
    }
    let tau = std::f64::consts::FRAC_PI_2 / radius;
    let deepest = |generations: u32| (1u64 << (generations - 1)) as f64;
    let reach = |generations: u32| std::f64::consts::FRAC_PI_3 / (deepest(generations) * tau);
    let mut generations = 1u32;
    while reach(generations) > epsilon {
        generations += 1;
        if 1u64 << (generations - 1) > MAX_DEPTH {
            return Err(QError::Unsupported {
                what: format!("{generations} generations of robust phase estimation"),
                hint: Some(format!(
                    "one circuit holds at most {MAX_DEPTH} applications; ask for a coarser \
                     precision"
                )),
            });
        }
    }
    let tolerance = (eta * (1.0 + 0.75f64.sqrt()) - 1.0) / std::f64::consts::SQRT_2;
    let shots =
        ceil_count(2.0 * (4.0 * f64::from(generations) / failure).ln() / (tolerance * tolerance))?;
    let deepest = deepest(generations);
    Ok(Design {
        tau,
        generations,
        tolerance,
        shots,
        precision: reach(generations),
        max_evolution_time: deepest * tau,
        total_evolution_time: 2.0 * shots as f64 * tau * (2.0 * deepest - 1.0),
    })
}

/// Estimate the energy of the dominant level of `system`'s initial state.
///
/// # Errors
/// As [`design`] and [`Engine::new`]; [`QError::InvalidInput`] for a fixed
/// shot count of zero; [`QError::Numeric`] when a measured signal is exactly
/// zero and has no angle; [`QError::Cancelled`].
pub fn run(ctx: &Ctx, system: &System, options: &Options) -> Result<Output> {
    let design = design(system, options)?;
    let engine = Engine::new(ctx, system, options.evolution.at(design.tau))?;
    let mut meter = Meter::new(ctx, &engine, options.seed);
    let (readout, guaranteed) = match options.sampling {
        Sampling::Analytic => (Readout::Analytic, true),
        Sampling::Guaranteed => {
            let shots = usize::try_from(design.shots).map_err(|_| QError::Unsupported {
                what: format!("{} shots per circuit", design.shots),
                hint: None,
            })?;
            (Readout::Sampled { shots }, true)
        }
        Sampling::Fixed(shots) => {
            check_shots(shots)?;
            (Readout::Sampled { shots }, shots as u64 >= design.shots)
        }
    };
    let two_pi = 2.0 * std::f64::consts::PI;
    let mut estimate = 0.0;
    let mut trace = Vec::with_capacity(design.generations as usize);
    for generation in 0..design.generations {
        ctx.check_cancelled()?;
        let power = 1u64 << generation;
        let scale = power as f64;
        // The engine's signal carries the identity term of H; rotating it by
        // e^{+ic·2^j·τ} gives the signal of U = e^{-i(H−c)τ}.
        let measured = meter.read(ctx, &Word::power(power), readout)?.value
            * phase(system.center() * design.tau * scale);
        if measured.re == 0.0 && measured.im == 0.0 {
            return Err(QError::Numeric {
                operation: "robust_phase_estimation::run".into(),
                message: format!("the signal of generation {generation} is zero: no angle"),
            });
        }
        // ẑ ≈ p·e^{-i·2^j·x}.
        let angle = -measured.im.atan2(measured.re);
        estimate = if generation == 0 {
            angle
        } else {
            let branch = ((scale * estimate - angle) / two_pi).round();
            two_pi.mul_add(branch, angle) / scale
        };
        trace.push(system.center() + estimate / design.tau);
    }
    let assurance = standing(options.sampling, design.shots, options.evolution).1;
    Ok(Output {
        solution: Solution {
            method: "robust phase estimation",
            energy: system.center() + estimate / design.tau,
            error: guaranteed.then_some(design.precision),
            failure_probability: match options.sampling {
                Sampling::Analytic => Some(0.0),
                _ => guaranteed.then_some(options.failure_probability),
            },
            assurance,
            cost: meter.cost(),
            overlap: Overlap::AtLeast(options.overlap),
            trotter: engine.trotter_term(ctx)?,
            classical: system.classical()?,
        },
        design,
        generations: trace,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_overlap_floor_is_where_the_tolerance_vanishes() {
        let floor = 2.0 / (2.0 + 3.0f64.sqrt());
        assert!((MIN_OVERLAP - floor).abs() < 1e-15);
        // At the floor t = 0; at η = 1 the angle bound arcsin(√2·t) is π/3.
        let t = |eta: f64| (eta * (1.0 + 0.75f64.sqrt()) - 1.0) / std::f64::consts::SQRT_2;
        assert!(t(floor).abs() < 1e-15);
        let angle = (std::f64::consts::SQRT_2 * t(1.0)).asin();
        assert!((angle - std::f64::consts::FRAC_PI_3).abs() < 1e-12);
        // And in between: arcsin((1 − η + √2 t)/η) = π/3 exactly.
        let eta = 0.8;
        let between = ((1.0 - eta + std::f64::consts::SQRT_2 * t(eta)) / eta).asin();
        assert!((between - std::f64::consts::FRAC_PI_3).abs() < 1e-12);
    }
}
