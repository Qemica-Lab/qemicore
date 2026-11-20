//! Gaussian-filtered energy estimation: precision from repetitions, depth
//! from the gap.
//!
//! # The idea
//!
//! Smooth the spectral measure of the initial state with a Gaussian of
//! width `σ`: `ρ_σ(x) = Σ_k p_k g(x − E_k)`, `g(u) = e^{-u²/2σ²}`. Its
//! Fourier coefficients decay as `e^{-σ²t²/2}`, so it is determined by the
//! signal `⟨ψ|e^{-iHt}|ψ⟩` for `t ≲ 1/σ` — a depth set by the *width*, not
//! by the precision. If the levels next to `E₀` are a gap `Δ ≳ σ` away, the
//! filtered measure near `E₀` is one Gaussian, and the zero of its
//! derivative is `E₀` up to a bias exponentially small in `(Δ/σ)²`. The
//! precision then comes from how well the zero is located, which is a
//! matter of shots. This is the trade of the Gaussian-filter family (Wang,
//! França, Zhang, Zhu and Johnson 2023) and of fitting a complex
//! exponential to a short time series (Ding and Lin 2023): circuit depth
//! `~1/Δ` in place of `~1/ε`, repetitions `~σ²/(η²ε²)` in place of `~1/η²`.
//! `σ` is the explicit knob.
//!
//! # What is estimated
//!
//! With `τ = π/(3·radius)`, `Z_n = ⟨ψ|U^n|ψ⟩` for `U = e^{-i(H−c)τ}` and
//! `a_n = (στ/√(2π)) e^{-σ²τ²n²/2}`, the function
//!
//! ```text
//! D̃(x) = 2σ²τ Σ_{n=1}^{d} n·a_n · Im(e^{inτ(x−c)} Z_n)
//! ```
//!
//! is, by Poisson summation, `−σ² ρ'` of the *periodised* filtered measure,
//! truncated: `D̃(x) = Σ_k p_k Σ_m (u_k + mP) g(u_k + mP) + (truncation)`
//! with `u_k = x − E_k` and period `P = 2π/τ = 6·radius`. One sample draws
//! `n` with probability `n·a_n/B`, `B = Σ n·a_n`, runs one shot of each
//! quadrature at depth `n` and contributes `2σ²τB·(X sin + Y cos)`, bounded
//! by `A = 2√2·σ²τB` in magnitude, with mean `D̃(x)`.
//!
//! # Error budget, every term derived
//!
//! The caller supplies three assumptions: `p₀ ≥ η`; every other level the
//! state has weight on is at least `Δ` from `E₀`; and a prior
//! `|E_c − E₀| ≤ r`. The search visits grid points of spacing `h = ε/2` in
//! `[E_c − r, E_c + r + h)`, so `|x − E₀| ≤ w = 2r + h`. Required:
//! `w ≤ σ`, `σ + w ≤ Δ`, `σ ≤ radius/3`.
//!
//! - **Filter bias** (finite width). `u·g(u)` decreases for `u ≥ σ`, so the
//!   other levels contribute at most `ρ_out = (1 − η)(Δ − w) g(Δ − w)`.
//! - **Aliasing.** Copies `m ≠ 0` are at least `3·radius·|m|` away; with
//!   `σ ≤ radius/3` they sum to at most `6.02·radius·e^{-9·radius²/(2σ²)}`.
//! - **Truncation.** For `d ≥ 1/(στ)`, `Σ_{n>d} n e^{-σ²τ²n²/2} ≤
//!   e^{-σ²τ²d²/2}/(σ²τ²)`, so the truncated tail is at most
//!   `(2σ/√(2π)) e^{-σ²τ²d²/2}`.
//! - **Statistics.** Hoeffding over the `M` grid points at once:
//!   `P(∃m: |D̂ − D̃| ≥ t) ≤ 2M exp(−N t²/(2A²))`.
//!
//! On `|u| ≤ σ`, `g(u) ≥ e^{-1/2}`. With `E_tot` the sum of the four terms
//! and `u_tol = √e·E_tot/η`: `D̂(x) > 0` implies `x > E₀ − u_tol`, and
//! `D̂(x) ≤ 0` implies `x ≤ E₀ + u_tol`. The ends of the grid are below and
//! above `E₀` a priori, so bisection on the sign ends with adjacent points
//! and `|Ê − E₀| ≤ h/2 + u_tol`. The budget gives the bias `ε/4`, aliasing
//! and truncation together `ε/8`, statistics `3ε/8` and the grid `ε/4`:
//! `|Ê − E₀| ≤ ε` with probability at least `1 − failure_probability`,
//! under the three assumptions. When no width is given, the widest `σ` whose
//! bias fits `ε/4` is used — the shallowest circuits the gap allows.
//!
//! # How this differs from the papers it is named after
//!
//! It is this module's own derivation in their spirit, not an
//! implementation of either algorithm: the prior interval is an input
//! (Wang *et al.* locate the peak themselves; Ding and Lin iterate a
//! least-squares fit over doubling time steps), the zero is found by a sign
//! bisection on a fixed grid, and none of their constants or theorems is
//! asserted. What is kept is the mechanism — a Gaussian window in time, and
//! a depth that follows the gap.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

pub use crate::hadamard_test::Evolution;
use crate::hadamard_test::{Engine, MAX_DEPTH};
use crate::series::{Plan, collect, standing, stated_failure};
pub use crate::solver::Sampling;
use crate::solver::{Overlap, Solution, System, positive, probability};
use crate::stats::ceil_count;

/// Stream label of the sampled times and shots.
const STREAM: u64 = 0x4741_5553;

/// What the caller knows about where the ground energy is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prior {
    /// A coarse estimate `E_c`.
    pub energy: f64,
    /// `r` with `|E_c − E₀| ≤ r`.
    pub radius: f64,
}

/// What to estimate and how.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Target precision `ε` of the energy.
    pub precision: f64,
    /// Lower bound `η` on the weight of the ground level.
    pub overlap: f64,
    /// Lower bound `Δ` on the distance from the ground level to any other
    /// level the state has weight on; `f64::INFINITY` for an eigenstate.
    pub gap: f64,
    /// The coarse estimate the search starts from.
    pub prior: Prior,
    /// Filter width `σ`; `None` takes the widest the bias budget allows.
    pub width: Option<f64>,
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
    /// Precision `ε` from `prior`, with overlap bound `η` and gap `Δ`, the
    /// widest admissible filter, failure probability `0.01`, exact evolution
    /// and the guaranteed sample count.
    #[must_use]
    pub const fn new(precision: f64, overlap: f64, gap: f64, prior: Prior) -> Self {
        Self {
            precision,
            overlap,
            gap,
            prior,
            width: None,
            failure_probability: 0.01,
            evolution: Evolution::Exact,
            sampling: Sampling::Guaranteed,
            seed: None,
        }
    }
}

/// Every derived parameter of one run, with the error budget term by term.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Design {
    /// Evolution time `τ = π/(3·radius)` of one application.
    pub tau: f64,
    /// Filter width `σ`.
    pub width: f64,
    /// Largest harmonic `d`.
    pub harmonics: u64,
    /// Grid spacing `h = ε/2`.
    pub spacing: f64,
    /// Points of the search grid.
    pub grid_points: u64,
    /// Energy error from the levels a gap away: `√e·ρ_out/η`.
    pub bias: f64,
    /// Energy error from aliasing and truncation of the filter.
    pub filter_error: f64,
    /// Energy error allowed to statistics: `√e·t/η`.
    pub statistical_error: f64,
    /// Half-range `A` of one sample.
    pub sample_range: f64,
    /// Samples the Hoeffding bound asks for.
    pub samples: u64,
    /// `d·τ`: evolution time of the deepest circuit.
    pub max_evolution_time: f64,
    /// `2·N·τ·E[n]`: expected evolution time summed over all shots.
    pub expected_total_evolution_time: f64,
}

/// What a run returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// The energy in the common solver shape.
    pub solution: Solution,
    /// The derived parameters and the error budget.
    pub design: Design,
    /// The search: `(energy of the grid point, estimate of D̃ there)`.
    pub evaluations: Vec<(f64, f64)>,
    /// Samples actually drawn; zero in analytic mode.
    pub samples: u64,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("gaussian_filter.{field}"),
        message,
    }
}

/// `√e·(1 − η)·v·g(v)/η` at `v = gap − window`: the energy bias of a filter
/// of this width.
fn bias(width: f64, eta: f64, distance: f64) -> f64 {
    if distance.is_infinite() {
        return 0.0;
    }
    let ratio = distance / width;
    1.0f64.exp().sqrt() * (1.0 - eta) * distance * (-0.5 * ratio * ratio).exp() / eta
}

/// The checked inputs of a design: `(ε, η, δ, r, Δ, radius)`.
fn checked(system: &System, options: &Options) -> Result<(f64, f64, f64, f64, f64, f64)> {
    let epsilon = positive("gaussian_filter.precision", options.precision)?;
    let eta = options.overlap;
    if eta.is_nan() || eta <= 0.0 || eta > 1.0 {
        return Err(invalid(
            "overlap",
            format!("{eta} is not an overlap bound in (0, 1]"),
        ));
    }
    let failure = probability(
        "gaussian_filter.failure_probability",
        options.failure_probability,
    )?;
    let prior = positive("gaussian_filter.prior.radius", options.prior.radius)?;
    if !options.prior.energy.is_finite() {
        return Err(invalid("prior.energy", "the prior is not finite".into()));
    }
    let gap = options.gap;
    if gap.is_nan() || gap <= 0.0 {
        return Err(invalid("gap", format!("{gap} is not a positive gap")));
    }
    let radius = system.radius();
    if radius <= 0.0 {
        return Err(invalid(
            "hamiltonian",
            "the Hamiltonian is a multiple of the identity; there is nothing to estimate".into(),
        ));
    }
    Ok((epsilon, eta, failure, prior, gap, radius))
}

/// The filter width: the caller's, checked against `[window, widest]`, or
/// the widest whose bias fits a quarter of the precision.
fn choose_width(
    requested: Option<f64>,
    window: f64,
    widest: f64,
    eta: f64,
    distance: f64,
    epsilon: f64,
) -> Result<f64> {
    if widest.is_nan() || widest < window {
        return Err(invalid(
            "gap",
            format!(
                "no filter width fits: it must be at least 2r + ε/2 = {window} and at most \
                 min(Δ − 2r − ε/2, radius/3) = {widest}; tighten the prior"
            ),
        ));
    }
    let budget = 0.25 * epsilon;
    let width = match requested {
        Some(width) => {
            if width.is_nan() || width < window || width > widest {
                return Err(invalid(
                    "width",
                    format!("a width of {width} is outside [{window}, {widest}]"),
                ));
            }
            width
        }
        None if bias(widest, eta, distance) <= budget => widest,
        None => {
            // The bias grows with the width: bisect for the widest that fits.
            let (mut low, mut high) = (window, widest);
            for _ in 0..200 {
                let mid = 0.5 * (low + high);
                if bias(mid, eta, distance) <= budget {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            low
        }
    };
    let bias_term = bias(width, eta, distance);
    if bias_term > budget {
        return Err(invalid(
            "width",
            format!(
                "a filter of width {width} has a bias of {bias_term:e} from levels a gap \
                 away, above the ε/4 = {budget:e} the budget gives it; narrow the filter or \
                 tighten the prior"
            ),
        ));
    }
    Ok(width)
}

/// `n·a_n` for `n = 0..=harmonics`: the weights of the derivative filter.
fn weights(width: f64, tau: f64, harmonics: u64) -> Vec<f64> {
    let scale = width * tau / (2.0 * std::f64::consts::PI).sqrt();
    (0..=harmonics)
        .map(|n| {
            let n = n as f64;
            n * scale * (-0.5 * (width * tau * n).powi(2)).exp()
        })
        .collect()
}

/// The parameters of a run on `system`, without running it.
///
/// # Errors
/// [`QError::InvalidInput`] for a precision, overlap, failure probability,
/// gap, prior or width out of range; for a width outside
/// `[2r + ε/2, min(Δ − 2r − ε/2, radius/3)]`; for a width whose bias exceeds
/// `ε/4`, or a gap so small that no width fits; and for a Hamiltonian that
/// is a multiple of the identity. [`QError::Unsupported`] when the filter
/// needs more than [`MAX_DEPTH`] harmonics or the precision is below what
/// the aliasing bound resolves.
pub fn design(system: &System, options: &Options) -> Result<Design> {
    let (epsilon, eta, failure, prior, gap, radius) = checked(system, options)?;
    let spacing = 0.5 * epsilon;
    let window = 2.0f64.mul_add(prior, spacing);
    let widest = (gap - window).min(radius / 3.0);
    let width = choose_width(options.width, window, widest, eta, gap - window, epsilon)?;
    let root_e = 1.0f64.exp().sqrt();
    let tau = crate::statistical_phase_estimation::WINDOW / radius;
    // Aliasing and truncation share ε/8 of energy: η·ε/(8√e) of D̃.
    let filter_budget = eta * epsilon / (8.0 * root_e);
    let alias = 6.02 * radius * (-4.5 * (radius / width).powi(2)).exp();
    if alias > 0.5 * filter_budget {
        return Err(QError::Unsupported {
            what: format!("a precision of {epsilon} at filter width {width}"),
            hint: Some("the aliasing bound of the periodised filter exceeds its budget".into()),
        });
    }
    let prefactor = 2.0 * width / (2.0 * std::f64::consts::PI).sqrt();
    let reach = (2.0 * (prefactor / (filter_budget - alias)).ln().max(0.0)).sqrt();
    let harmonics = ceil_count(reach.max(1.0) / (width * tau))?;
    if harmonics > MAX_DEPTH {
        return Err(QError::Unsupported {
            what: format!("a filter of {harmonics} harmonics"),
            hint: Some(format!(
                "one circuit holds at most {MAX_DEPTH} applications; widen the filter"
            )),
        });
    }
    let truncation = prefactor * (-0.5 * (width * tau * harmonics as f64).powi(2)).exp();
    let (mut b, mut second) = (0.0, 0.0);
    for (n, weight) in weights(width, tau, harmonics).into_iter().enumerate() {
        b += weight;
        second += n as f64 * weight;
    }
    let sample_range = 2.0 * std::f64::consts::SQRT_2 * width * width * tau * b;
    let t = 3.0 * eta * epsilon / (8.0 * root_e);
    let grid_points = ceil_count(2.0 * prior / spacing)? + 1;
    let samples = ceil_count(
        2.0 * sample_range * sample_range * (2.0 * grid_points as f64 / failure).ln() / (t * t),
    )?;
    Ok(Design {
        tau,
        width,
        harmonics,
        spacing,
        grid_points,
        bias: bias(width, eta, gap - window),
        filter_error: root_e * (alias + truncation) / eta,
        statistical_error: root_e * t / eta,
        sample_range,
        samples,
        max_evolution_time: harmonics as f64 * tau,
        expected_total_evolution_time: 2.0 * samples as f64 * tau * second / b,
    })
}

/// Estimate the ground energy of `system` from the zero of the
/// Gaussian-filtered spectral derivative near the prior.
///
/// # Errors
/// As [`design`] and [`Engine::new`]; [`QError::InvalidInput`] for a fixed
/// sample count of zero; [`QError::MemoryExceeded`]; [`QError::Cancelled`].
pub fn run(ctx: &Ctx, system: &System, options: &Options) -> Result<Output> {
    let design = design(system, options)?;
    let engine = Engine::new(ctx, system, options.evolution.at(design.tau))?;
    let (sigma, tau, center) = (design.width, design.tau, system.center());
    // D̃(x) = 2σ²τ Σ_n n·a_n Im(e^{inτ(x−c)} Z_n).
    let plan = Plan {
        rotation: center * tau,
        prefactor: 2.0 * sigma * sigma * tau,
        sampling: options.sampling,
        required: design.samples,
        seed: options.seed.unwrap_or_else(|| ctx.seed()),
        stream: STREAM,
    };
    let harmonics = collect(ctx, &engine, &weights(sigma, tau, design.harmonics), &plan)?;
    let point =
        |i: u64| (i as f64).mul_add(design.spacing, options.prior.energy - options.prior.radius);
    let (mut low, mut high) = (0, design.grid_points - 1);
    let mut evaluations = Vec::new();
    while high - low > 1 {
        ctx.check_cancelled()?;
        let mid = low + (high - low) / 2;
        let value = harmonics.evaluate(tau * (point(mid) - center));
        evaluations.push((point(mid), value));
        if value > 0.0 {
            high = mid;
        } else {
            low = mid;
        }
    }
    let (guaranteed, assurance) = standing(options.sampling, design.samples, options.evolution);
    Ok(Output {
        solution: Solution {
            method: "Gaussian-filtered energy estimation",
            energy: 0.5 * (point(low) + point(high)),
            error: guaranteed.then_some(options.precision),
            failure_probability: stated_failure(
                options.sampling,
                guaranteed,
                options.failure_probability,
            ),
            assurance,
            cost: harmonics.cost,
            overlap: Overlap::AtLeast(options.overlap),
            trotter: engine.trotter_term(ctx)?,
            classical: system.classical()?,
        },
        design,
        evaluations,
        samples: harmonics.drawn,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two analytic tail bounds the budget rests on, against direct sums.
    #[test]
    fn the_truncation_and_aliasing_bounds_hold() {
        let (sigma, tau, radius) = (0.21, 0.4, 2.618);
        let scale = sigma * tau / (2.0 * std::f64::consts::PI).sqrt();
        for d in [12u64, 20, 40] {
            assert!(d as f64 >= 1.0 / (sigma * tau));
            let tail: f64 = (d + 1..d + 4000)
                .map(|n| {
                    let n = n as f64;
                    2.0 * sigma * sigma * tau * n * scale * (-0.5 * (sigma * tau * n).powi(2)).exp()
                })
                .sum();
            let bound = 2.0 * sigma / (2.0 * std::f64::consts::PI).sqrt()
                * (-0.5 * (sigma * tau * d as f64).powi(2)).exp();
            assert!(tail <= bound, "d = {d}: {tail:e} > {bound:e}");
        }
        // Aliases: Σ_{m≠0} |v_m| g(v_m) with |v_m| ≥ 3·radius·|m|, at the
        // widest filter the design admits.
        let sigma = radius / 3.0;
        let direct: f64 = (1..50)
            .map(|m| {
                let v = 3.0 * radius * f64::from(m);
                2.0 * v * (-0.5 * (v / sigma).powi(2)).exp()
            })
            .sum();
        let bound = 6.02 * radius * (-4.5 * (radius / sigma).powi(2)).exp();
        assert!(direct <= bound);
        // The bias vanishes for an eigenstate and grows with the width.
        assert!(bias(0.3, 0.5, f64::INFINITY).abs() < f64::EPSILON);
        assert!(bias(0.2, 0.5, 0.6) < bias(0.3, 0.5, 0.6));
    }
}
