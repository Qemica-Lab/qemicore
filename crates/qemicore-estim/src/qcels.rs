//! Quantum complex exponential least squares (QCELS): the energy of the
//! level that dominates a state, from a least-squares fit of one complex
//! exponential to the Hadamard-test signal, after Ding and Lin (2023).
//!
//! # The fit
//!
//! With `U = e^{-i(H−c)τ}` the signal is `Z_n ≈ ⟨ψ|U^n|ψ⟩ = Σ_k p_k
//! e^{-iλ_k nτ}`, `n = 0..N−1`, each `Z_n` the mean of `N_s` shots of both
//! quadratures of one Hadamard test (the paper's Eqs. 4–7). QCELS minimises
//!
//! ```text
//! L(r, θ) = (1/N) Σ_n |Z_n − r e^{-iθnτ}|²                       (Eq. 9)
//! ```
//!
//! over `r ∈ ℂ` and `θ`. The minimum over `r` is `r(θ) = (1/N) Σ_n Z_n
//! e^{iθnτ}` (Eq. 11), which leaves the maximisation of
//!
//! ```text
//! f(θ) = |Σ_n Z_n e^{iθnτ}|²                                     (Eq. 13)
//! ```
//!
//! and `min_r L = (1/N) Σ|Z_n|² − f(θ)/N²` (Eq. 12), whose square root is the
//! residual reported for every level. `f` is periodic in `θ` with period
//! `2π/τ` and is a trigonometric polynomial of degree `N − 1` in `θτ`; it is
//! maximised here on a uniform grid of [`GRID_PER_POINT`]`·N` points over
//! one period (the paper's "uniform grid … and gradient ascent from each
//! grid point" reduced to the best grid point, whose cell lies inside the
//! main lobe), then by golden-section search in the two neighbouring cells
//! and Newton steps on `f′`.
//!
//! # The multi-level schedule (the paper's Algorithm 1 and Theorem 2)
//!
//! One fit at a long `τ` knows `θ` only modulo `2π/τ`; one at a short `τ`
//! needs `N ∝ 1/ε` points. The paper's schedule doubles the time step,
//! `τ_{j+1} = 2τ_j`, and searches level `j + 1` in the interval
//! `[θ_j − π/(2τ_j), θ_j + π/(2τ_j)]` — exactly one period of level `j + 1`,
//! centred on the previous estimate. In the paper's units the spectrum lies
//! in `[−π, π]` and
//!
//! ```text
//! J = ⌈log₂(1/ε)⌉ + 1,   τ_j = 2^{j−1−⌈log₂(1/ε)⌉} · δ/(Nε),   0 < ε < 1/2     (Eq. 35)
//! ```
//!
//! so that `T_max = Nτ_J = δ/ε`. This module applies that schedule to
//! `H̃ = π(H − c)/radius`, whose spectrum lies in `[−π, π]` because
//! `‖H − c‖ ≤ radius` (the coefficient one-norm): with `ε̃ = πε/radius` the
//! number of levels is `J = ⌈log₂(1/ε̃)⌉ + 1`, and in the Hamiltonian's own
//! units `τ_J = δ/(Nε)` and `τ_1 = τ_J/2^{J−1}`. All levels are powers of
//! one base unitary `e^{-iHτ_1}`: level `j` reads `U^{n·2^{j−1}}`. The first
//! level searches one full period centred on `c`; since `τ̃_1 ≤ δ/N < 1`
//! that period contains the whole interval `[c − radius, c + radius]`, which
//! is the paper's initial interval `[−π, π]`.
//!
//! # What is and is not guaranteed
//!
//! The paper proves (Proposition 8, and Theorem 11 for the levels) that the
//! maximiser is within `δ/(Nτ)` of `λ₀` modulo the period when the target
//! level has weight `p₀ > 0.71` and
//!
//! ```text
//! p₀ / ((1 + α)p₀ − α − ξ)  ≤  δ cos(δ/10) / (2 sin(δ/2)),     0 < δ ≤ 4,     (B3)
//! α = 1 + max_{c ∈ (0, π/2]} sin(c)/(π + c) ≈ 1.217,                          (B1)
//! ```
//!
//! where `ξ` bounds the averaged sampling error; the induction over levels
//! uses `δ/N < π/4`. [`proven_depth_constant`] is the smallest `δ` that
//! satisfies (B3) at `ξ = 0`, i.e. for the exact signal. It is `Θ(√(1−p₀))`
//! as the paper's Eq. (32) says, about `3.0` at `p₀ = 0.8`, `2.0` at `0.9`
//! and `1.0` at `0.97`: below `p₀ ≈ 0.97` it is **larger** than the `π/3` of
//! [`crate::robust_phase_estimation`], so at its proven setting QCELS is the
//! shorter circuit only for a nearly exact eigenstate.
//!
//! - **Exact signal, `δ` at or above that value:** the result is within `ε`
//!   of the dominant level — the paper's statement with every sampling term
//!   zero — and is labelled a bound resting on that proof and on the
//!   maximiser above. With a product formula it is an estimate of the
//!   formula's eigenphase, as for the sibling estimators.
//! - **Sampled signal:** the paper's sample condition is `N·N_s =
//!   Ω̃(δ^{-(2+o(1))})` with unspecified constants. No shot count can be
//!   derived from it, so [`Sampling::Guaranteed`] is refused, a fixed count
//!   is run as given, and the result is labelled heuristic with no error
//!   stated. The paper's own experiments use `N = 5`, `N_s = 100`.
//!   One floor is applied, and it is this module's, not the paper's. For a
//!   single exponential `e^{-i(θnτ+φ)}` of unit amplitude read with variance
//!   `σ² = 1/N_s` on each quadrature, the Fisher information of `(θ, φ)` is
//!   `σ⁻²[[τ²Σn², τΣn], [τΣn, N]]`, and since `NΣn² − (Σn)² = N²(N²−1)/12`
//!   the Cramér–Rao bound on the fitted frequency is
//!   `√(12/(N_s N(N²−1)))/τ` — the single-tone bound of Rife and Boorstyn
//!   (1974), derived here rather than transcribed. Over the target
//!   `ε = δ/(Nτ)` it is
//!
//!   ```text
//!   ρ = √(12N / (N_s (N² − 1))) / δ        ([`Design::shot_noise_ratio`])
//!   ```
//!
//!   — the paper's `N·N_s ∝ δ⁻²` with a constant. A run with `ρ > 1`, whose
//!   shot noise alone is estimated to exceed the precision asked for, is
//!   refused instead of returning a number that looks like an answer. `ρ`
//!   is an estimate for the last level, not a bound: it ignores the other
//!   levels of the state and uses the largest variance a quadrature can
//!   have.
//! - **A smaller `δ` than the proven one** ([`Options::depth_constant`]):
//!   allowed, because the paper reports that far smaller values work in
//!   practice, and labelled heuristic.
//!
//! The method finds the level of weight above 0.71, which is the ground
//! level only if the state is dominated by it. The paper's extension to
//! small overlap (its Algorithm 2: a Lin–Tong filter first) and the
//! multi-modal variant (MM-QCELS, Ding and Lin 2023b) are not implemented.
//!
//! # Cost
//!
//! Level `j` runs `2N` circuits (two quadratures of `n = 0..N−1`), the
//! deepest of evolution time `(N − 1)τ_j`. [`Design::max_evolution_time`] is
//! that of the last level, `(N − 1)τ_J = (1 − 1/N)·δ/ε`; the paper's nominal
//! `T_max = Nτ_J = δ/ε` is reported beside it. The total evolution time of
//! [`crate::solver::Cost`] counts both quadratures of every shot,
//! `2N_s Σ_j τ_j N(N−1)/2`, twice the paper's `Σ_j N(N−1)N_s τ_j/2`, which
//! counts a pair of quadrature shots once. The `n = 0` circuits are counted
//! and sampled as the paper's data set has them, although their expectation
//! is known.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::Complex;

use crate::exact::phase;
pub use crate::hadamard_test::Evolution;
use crate::hadamard_test::{Engine, MAX_DEPTH, Meter, Readout, Word};
use crate::measure::check_shots;
pub use crate::solver::Sampling;
use crate::solver::{Assurance, Overlap, Solution, System, positive};

/// The overlap bound must exceed this: the paper's `p₀ > 0.71`.
pub const MIN_OVERLAP: f64 = 0.71;

/// Largest depth constant `δ` of the paper's analysis.
pub const MAX_DEPTH_CONSTANT: f64 = 4.0;

/// Smallest depth constant this module designs for. Inequality (B3) allows
/// any `δ > 0` for an exact eigenstate; a zero evolution time gives no
/// signal, so the design stops here. This module's choice, not the paper's.
pub const MIN_DEPTH_CONSTANT: f64 = 1e-2;

/// Data points per level in the paper's experiments.
pub const DEFAULT_POINTS: usize = 5;

/// Most data points per level.
pub const MAX_POINTS: usize = 4096;

/// Grid points per data point over one period of the objective.
pub const GRID_PER_POINT: usize = 16;

/// Largest estimated ratio of shot noise to target precision a sampled run
/// is attempted at; see [`Design::shot_noise_ratio`].
pub const MAX_SHOT_NOISE_RATIO: f64 = 1.0;

/// What to estimate and how.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Target precision `ε` of the energy.
    pub precision: f64,
    /// Lower bound `η` on the weight of the dominant level; above
    /// [`MIN_OVERLAP`].
    pub overlap: f64,
    /// Data points `N` per level: the powers `n = 0..N−1` of the level's
    /// unitary.
    pub points: usize,
    /// The depth constant `δ = T_max·ε`. `None` takes
    /// [`proven_depth_constant`] at the overlap bound; a smaller value is
    /// run and labelled heuristic.
    pub depth_constant: Option<f64>,
    /// Exact evolution or a product formula.
    pub evolution: Evolution,
    /// Analytic signal or a fixed number of shots per quadrature per data
    /// point; [`Sampling::Guaranteed`] is refused.
    pub sampling: Sampling,
    /// Seed of the outcome streams; `None` takes the context's seed.
    pub seed: Option<u64>,
}

impl Options {
    /// Precision `ε` at overlap bound `η`: five points per level, the proven
    /// depth constant, exact evolution and the analytic signal.
    #[must_use]
    pub const fn new(precision: f64, overlap: f64) -> Self {
        Self {
            precision,
            overlap,
            points: DEFAULT_POINTS,
            depth_constant: None,
            evolution: Evolution::Exact,
            sampling: Sampling::Analytic,
            seed: None,
        }
    }
}

/// The derived parameters of one run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Design {
    /// The depth constant `δ` the schedule is built with.
    pub depth_constant: f64,
    /// The smallest `δ` inequality (B3) allows at the overlap bound for an
    /// exact signal.
    pub proven_depth_constant: f64,
    /// Whether `δ` is at least the proven one.
    pub proven: bool,
    /// Data points `N` per level.
    pub points: usize,
    /// Number of levels `J`.
    pub levels: u32,
    /// Evolution time `τ_1` of one application of the base unitary.
    pub tau: f64,
    /// Time step `τ_J = δ/(Nε)` of the last level.
    pub last_time_step: f64,
    /// `(N − 1)·τ_J`: evolution time of the deepest circuit.
    pub max_evolution_time: f64,
    /// `N·τ_J = δ/ε`: the paper's nominal maximal runtime.
    pub nominal_max_evolution_time: f64,
    /// `Σ_j τ_j N(N−1)`: evolution time of one shot of every circuit, both
    /// quadratures. Times the shots per circuit it is the total.
    pub evolution_time_per_shot: f64,
    /// `√(12N/(N_s(N²−1)))/δ`: the single-exponential Cramér–Rao estimate of
    /// the shot noise on the fitted energy over the target precision. A
    /// heuristic, not a bound; `None` for the analytic signal.
    pub shot_noise_ratio: Option<f64>,
}

/// One fitted exponential.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fit {
    /// The maximiser `θ*` of the objective in the searched period.
    pub theta: f64,
    /// `r(θ*) = (1/N) Σ_n Z_n e^{iθ*nτ}`; its modulus estimates the weight of
    /// the fitted level.
    pub amplitude: Complex,
    /// `√(min_r L(r, θ*))`: the root-mean-square misfit of the data.
    pub residual: f64,
}

/// One level of the schedule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Level {
    /// Time step `τ_j` of the level.
    pub time_step: f64,
    /// The interval of energies searched: one period centred on the previous
    /// estimate.
    pub interval: (f64, f64),
    /// The energy estimate after the level.
    pub energy: f64,
    /// `|r(θ*)|` of the level's fit.
    pub amplitude: f64,
    /// Root-mean-square misfit of the level's fit.
    pub residual: f64,
}

/// What a run returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// The energy in the common solver shape.
    pub solution: Solution,
    /// The derived parameters.
    pub design: Design,
    /// Every level, first to last.
    pub levels: Vec<Level>,
    /// Complex signal values read: `J·N`.
    pub evaluations: u64,
    /// Shots per quadrature per data point; zero when analytic.
    pub shots: u64,
    /// Root-mean-square misfit of the last level's fit.
    pub residual: f64,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("qcels.{field}"),
        message,
    }
}

/// `α = 1 + max_{c ∈ (0, π/2]} sin(c)/(π + c)` of the paper's Eq. (B1). The
/// maximiser solves `tan c = π + c`; it is found by bisection.
#[must_use]
pub fn alpha() -> f64 {
    let slope = |c: f64| c.cos().mul_add(std::f64::consts::PI + c, -c.sin());
    let (mut low, mut high) = (0.0f64, std::f64::consts::FRAC_PI_2);
    for _ in 0..200 {
        let mid = 0.5 * (low + high);
        if slope(mid) > 0.0 {
            low = mid;
        } else {
            high = mid;
        }
    }
    let c = 0.5 * (low + high);
    1.0 + c.sin() / (std::f64::consts::PI + c)
}

/// The right side of inequality (B3) minus its left side at `ξ = 0`.
fn margin(delta: f64, overlap: f64) -> f64 {
    let alpha = alpha();
    let beta = overlap / (1.0 + alpha).mul_add(overlap, -alpha);
    delta * (delta / 10.0).cos() / (2.0 * (delta / 2.0).sin()) - beta
}

/// The smallest depth constant `δ ∈ (0, 4]` that satisfies the paper's
/// inequality (B3) at overlap `η` with no sampling error, and not below
/// [`MIN_DEPTH_CONSTANT`].
///
/// # Errors
/// [`QError::InvalidInput`] for an overlap not in `(MIN_OVERLAP, 1]`.
pub fn proven_depth_constant(overlap: f64) -> Result<f64> {
    if overlap.is_nan() || overlap <= MIN_OVERLAP || overlap > 1.0 {
        return Err(invalid(
            "overlap",
            format!(
                "an overlap bound of {overlap} is not in ({MIN_OVERLAP}, 1]: the fit of one \
                 exponential is proven to find the level only when it holds more than \
                 {MIN_OVERLAP} of the weight; use statistical phase estimation, the Gaussian \
                 filter or a Krylov method"
            ),
        ));
    }
    if margin(MAX_DEPTH_CONSTANT, overlap) < 0.0 {
        return Err(QError::Internal {
            location: "qemicore_estim::qcels".into(),
            message: format!("inequality (B3) has no solution at overlap {overlap}"),
        });
    }
    if margin(MIN_DEPTH_CONSTANT, overlap) >= 0.0 {
        return Ok(MIN_DEPTH_CONSTANT);
    }
    // The right side grows with δ on (0, 4]; bisect for the crossing and
    // keep the side on which the inequality holds.
    let (mut low, mut high) = (MIN_DEPTH_CONSTANT, MAX_DEPTH_CONSTANT);
    for _ in 0..200 {
        let mid = 0.5 * (low + high);
        if margin(mid, overlap) >= 0.0 {
            high = mid;
        } else {
            low = mid;
        }
    }
    Ok(high)
}

/// The estimated ratio of shot noise to target precision of a sampled run,
/// `√(12N/(N_s(N²−1)))/δ`; `None` for the analytic signal.
///
/// # Errors
/// [`QError::InvalidInput`] for zero shots or a ratio above
/// [`MAX_SHOT_NOISE_RATIO`]; [`QError::Unsupported`] for
/// [`Sampling::Guaranteed`].
fn shot_noise_ratio(sampling: Sampling, points: usize, depth_constant: f64) -> Result<Option<f64>> {
    Ok(match sampling {
        Sampling::Analytic => None,
        Sampling::Fixed(shots) => {
            check_shots(shots)?;
            let n = points as f64;
            let ratio = (12.0 * n / (shots as f64 * (n * n - 1.0))).sqrt() / depth_constant;
            if ratio > MAX_SHOT_NOISE_RATIO {
                return Err(invalid(
                    "sampling",
                    format!(
                        "{shots} shots on {points} points at a depth constant of \
                         {depth_constant} put the estimated shot noise at {ratio:.2} times the \
                         precision asked for: use more shots or points, or a larger depth \
                         constant"
                    ),
                ));
            }
            Some(ratio)
        }
        Sampling::Guaranteed => {
            return Err(QError::Unsupported {
                what: "a guaranteed shot count for QCELS".into(),
                hint: Some(
                    "the sample condition of Ding and Lin is stated up to unspecified constants; \
                     give a fixed count per quadrature per data point (their experiments use 100)"
                        .into(),
                ),
            });
        }
    })
}

/// The parameters of a run on `system`, without running it.
///
/// # Errors
/// [`QError::InvalidInput`] for a precision that is not positive or is not
/// below `radius/(2π)` (the paper's `ε < 1/2`), an overlap bound not in
/// `(MIN_OVERLAP, 1]`, fewer than two or more than [`MAX_POINTS`] points, a
/// depth constant not in `(0, 4]`, `δ/N ≥ π/4`, or a Hamiltonian that is a
/// multiple of the identity, a fixed shot count of zero, or a sampled run
/// whose estimated shot noise exceeds the precision
/// ([`MAX_SHOT_NOISE_RATIO`]); [`QError::Unsupported`] when the schedule
/// needs a circuit deeper than [`MAX_DEPTH`], and for
/// [`Sampling::Guaranteed`], for which the paper gives no count.
pub fn design(system: &System, options: &Options) -> Result<Design> {
    let epsilon = positive("qcels.precision", options.precision)?;
    let proven_depth_constant = proven_depth_constant(options.overlap)?;
    let points = options.points;
    if !(2..=MAX_POINTS).contains(&points) {
        return Err(invalid(
            "points",
            format!("{points} data points per level is not in 2..={MAX_POINTS}"),
        ));
    }
    let depth_constant = match options.depth_constant {
        None => proven_depth_constant,
        Some(delta) if delta > 0.0 && delta <= MAX_DEPTH_CONSTANT => delta,
        Some(delta) => {
            return Err(invalid(
                "depth_constant",
                format!("a depth constant of {delta} is not in (0, {MAX_DEPTH_CONSTANT}]"),
            ));
        }
    };
    if depth_constant / points as f64 >= std::f64::consts::FRAC_PI_4 {
        return Err(invalid(
            "points",
            format!(
                "δ/N = {depth_constant}/{points} is not below π/4: two candidates of the next \
                 level could then fall inside one level's uncertainty; use more points"
            ),
        ));
    }
    let radius = system.radius();
    if radius <= 0.0 {
        return Err(invalid(
            "hamiltonian",
            "the Hamiltonian is a multiple of the identity; its energy is its coefficient and \
             there is nothing to estimate"
                .into(),
        ));
    }
    // The paper's ε for H̃ = π(H − c)/radius.
    let scaled = std::f64::consts::PI * epsilon / radius;
    if scaled >= 0.5 {
        return Err(invalid(
            "precision",
            format!(
                "a precision of {epsilon} is not below radius/(2π) = {}: the schedule is \
                 stated for a precision below half the unit in which the spectrum fits [−π, π]",
                radius / (2.0 * std::f64::consts::PI)
            ),
        ));
    }
    let doublings = (1.0 / scaled).log2().ceil();
    let deepest = (points - 1) as f64 * doublings.exp2();
    if deepest > MAX_DEPTH as f64 {
        return Err(QError::Unsupported {
            what: format!(
                "a QCELS schedule whose deepest circuit applies the unitary {deepest} times"
            ),
            hint: Some(format!(
                "one circuit holds at most {MAX_DEPTH} applications; ask for a coarser precision \
                 or fewer points"
            )),
        });
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "between 2 and 20: the scaled precision is below 1/2 and the depth is capped"
    )]
    let levels = doublings as u32 + 1;
    let last_time_step = depth_constant / (points as f64 * epsilon);
    let tau = last_time_step / doublings.exp2();
    // Σ_j τ_j = τ_1 (2^J − 1).
    let summed = tau * (2.0 * doublings.exp2() - 1.0);
    let shot_noise_ratio = shot_noise_ratio(options.sampling, points, depth_constant)?;
    Ok(Design {
        depth_constant,
        proven_depth_constant,
        proven: depth_constant >= proven_depth_constant,
        points,
        levels,
        tau,
        last_time_step,
        max_evolution_time: (points - 1) as f64 * last_time_step,
        nominal_max_evolution_time: points as f64 * last_time_step,
        evolution_time_per_shot: summed * (points * (points - 1)) as f64,
        shot_noise_ratio,
    })
}

/// `S(θ) = Σ_n Z_n e^{iθnτ}` and its first two derivatives in `θ`.
fn sums(samples: &[Complex], time_step: f64, theta: f64) -> [Complex; 3] {
    let mut out = [Complex::ZERO; 3];
    for (n, z) in samples.iter().enumerate() {
        let t = n as f64 * time_step;
        let term = *z * phase(theta * t);
        out[0] += term;
        out[1] += (Complex::I * term).scale(t);
        out[2] += term.scale(-t * t);
    }
    out
}

/// `f(θ) = |S(θ)|²`.
fn objective(samples: &[Complex], time_step: f64, theta: f64) -> f64 {
    sums(samples, time_step, theta)[0].norm_sqr()
}

/// Fit `r e^{-iθnτ}` to `samples[n]`, `n = 0..N−1`, with `θ` in the period
/// `[centre − π/τ, centre + π/τ]`: the global maximiser of the paper's
/// Eq. (13) there.
///
/// # Errors
/// [`QError::InvalidInput`] for fewer than two samples, a sample that is not
/// finite, or a time step or centre that is not finite and positive
/// (finite, for the centre); [`QError::Numeric`] when the data vanish at the
/// maximiser and there is nothing to fit.
pub fn fit(samples: &[Complex], time_step: f64, centre: f64) -> Result<Fit> {
    let count = samples.len();
    if count < 2 {
        return Err(invalid(
            "samples",
            format!("{count} data points do not determine a frequency"),
        ));
    }
    if samples
        .iter()
        .any(|z| !(z.re.is_finite() && z.im.is_finite()))
    {
        return Err(invalid("samples", "a data point is not finite".into()));
    }
    let time_step = positive("qcels.time_step", time_step)?;
    if !centre.is_finite() {
        return Err(invalid(
            "centre",
            format!("a centre of {centre} is not finite"),
        ));
    }
    let half = std::f64::consts::PI / time_step;
    let grid = (GRID_PER_POINT * count).max(64);
    let cell = 2.0 * half / grid as f64;
    let at = |i: usize| (i as f64).mul_add(cell, centre - half);
    let (mut best, mut best_value) = (0, f64::NEG_INFINITY);
    for i in 0..=grid {
        let value = objective(samples, time_step, at(i));
        if value > best_value {
            (best, best_value) = (i, value);
        }
    }
    // Golden-section search in the two cells around the best grid point.
    let ratio = 0.5 * (5.0f64.sqrt() - 1.0);
    let (mut low, mut high) = (at(best) - cell, at(best) + cell);
    let mut inner = (high - ratio * (high - low), low + ratio * (high - low));
    let mut values = (
        objective(samples, time_step, inner.0),
        objective(samples, time_step, inner.1),
    );
    for _ in 0..64 {
        if values.0 > values.1 {
            high = inner.1;
            inner = (high - ratio * (high - low), inner.0);
            values = (objective(samples, time_step, inner.0), values.0);
        } else {
            low = inner.0;
            inner = (inner.1, low + ratio * (high - low));
            values = (values.1, objective(samples, time_step, inner.1));
        }
    }
    let mut theta = 0.5 * (low + high);
    // Newton on f′ = 2 Re(S̄ S′), f″ = 2(|S′|² + Re(S̄ S″)). A step is kept
    // only where f is concave, while it stays in the two cells and brings
    // the gradient down: near the maximum f itself is flat to rounding and
    // cannot judge a step, its gradient can.
    let slope = |theta: f64| {
        let [s, first, second] = sums(samples, time_step, theta);
        (
            2.0 * (s.conj() * first).re,
            2.0 * (first.norm_sqr() + (s.conj() * second).re),
        )
    };
    let (mut gradient, mut curvature) = slope(theta);
    for _ in 0..8 {
        if curvature >= 0.0 {
            break;
        }
        let next = theta - gradient / curvature;
        if (next - at(best)).abs() > cell {
            break;
        }
        let (next_gradient, next_curvature) = slope(next);
        if next_gradient.abs() >= gradient.abs() {
            break;
        }
        (theta, gradient, curvature) = (next, next_gradient, next_curvature);
    }
    let value = objective(samples, time_step, theta);
    if value <= 0.0 {
        return Err(QError::Numeric {
            operation: "qcels::fit".into(),
            message: "the data vanish at the maximiser: there is no exponential to fit".into(),
        });
    }
    let n = count as f64;
    let power = samples.iter().fold(0.0, |acc, z| acc + z.norm_sqr()) / n;
    Ok(Fit {
        theta,
        amplitude: sums(samples, time_step, theta)[0].scale(1.0 / n),
        residual: (power - value / (n * n)).max(0.0).sqrt(),
    })
}

/// Estimate the energy of the dominant level of `system`'s initial state by
/// multi-level QCELS.
///
/// # Errors
/// As [`design`], [`Engine::new`] and [`fit`]; [`QError::Cancelled`].
pub fn run(ctx: &Ctx, system: &System, options: &Options) -> Result<Output> {
    let design = design(system, options)?;
    let (readout, shots) = match options.sampling {
        Sampling::Fixed(shots) => (Readout::Sampled { shots }, shots as u64),
        // The design has refused a guaranteed count.
        Sampling::Analytic | Sampling::Guaranteed => (Readout::Analytic, 0),
    };
    let engine = Engine::new(ctx, system, options.evolution.at(design.tau))?;
    let mut meter = Meter::new(ctx, &engine, options.seed);
    let points = design.points as u64;
    // A circuit unitary is advanced once through every power; the oracle
    // answers each power directly.
    let series = if engine.register().is_some() {
        Some(engine.series(ctx, (points - 1) << (design.levels - 1))?)
    } else {
        None
    };
    let mut centre = 0.0;
    let mut levels = Vec::with_capacity(design.levels as usize);
    let mut samples = Vec::with_capacity(design.points);
    for level in 0..design.levels {
        ctx.check_cancelled()?;
        let stride = 1u64 << level;
        let time_step = design.tau * stride as f64;
        samples.clear();
        for n in 0..points {
            let word = Word::power(n * stride);
            let amplitude = match &series {
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "the power is at most MAX_DEPTH"
                )]
                Some(series) => series[(n * stride) as usize],
                None => engine.amplitude(ctx, &word)?,
            };
            // The engine's signal carries the identity term of H; rotating it
            // by e^{+ic·nτ_j} gives the signal of e^{-i(H−c)τ_j}.
            let measured = meter.read_at(ctx, &word, amplitude, readout)?.value;
            samples.push(measured * phase(system.center() * design.tau * (n * stride) as f64));
        }
        let fitted = fit(&samples, time_step, centre)?;
        let half = std::f64::consts::PI / time_step;
        levels.push(Level {
            time_step,
            interval: (
                system.center() + centre - half,
                system.center() + centre + half,
            ),
            energy: system.center() + fitted.theta,
            amplitude: fitted.amplitude.abs(),
            residual: fitted.residual,
        });
        centre = fitted.theta;
    }
    let exact_signal = matches!(options.sampling, Sampling::Analytic);
    let stated = exact_signal && design.proven;
    let assurance = match (stated, options.evolution) {
        (true, Evolution::Exact) => Assurance::Bound,
        (true, Evolution::Trotter { .. }) => Assurance::Estimate,
        (false, _) => Assurance::Heuristic,
    };
    let residual = levels.last().map_or(0.0, |level: &Level| level.residual);
    Ok(Output {
        solution: Solution {
            method: "quantum complex exponential least squares (multi-level)",
            energy: system.center() + centre,
            error: stated.then_some(options.precision),
            failure_probability: stated.then_some(0.0),
            assurance,
            cost: meter.cost(),
            overlap: Overlap::AtLeast(options.overlap),
            trotter: engine.trotter_term(ctx)?,
            classical: system.classical()?,
        },
        design,
        levels,
        evaluations: u64::from(design.levels) * points,
        shots,
        residual,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_sim::rng::SplitMix64;

    /// The constant of Eq. (B1) against its definition on a grid, and the
    /// paper's quoted value.
    #[test]
    fn alpha_is_the_maximum_the_paper_defines() {
        let scanned = (1..=200_000).fold(0.0f64, |best, i| {
            let c = std::f64::consts::FRAC_PI_2 * f64::from(i) / 200_000.0;
            best.max(c.sin() / (std::f64::consts::PI + c))
        });
        assert!((alpha() - (1.0 + scanned)).abs() < 1e-9);
        // "≈ 1.217" in the paper.
        assert!((alpha() - 1.217).abs() < 5e-4);
    }

    /// The proven depth constant satisfies (B3) with equality where it is
    /// not floored, grows as the overlap falls, behaves as √(1 − p₀) near
    /// one, and the overlap floor of the paper is where (B3) stops having a
    /// solution in (0, 4].
    #[test]
    fn the_proven_depth_constant_solves_the_inequality() {
        // The right side of (B3) increases on (0, 4]: one crossing.
        let mut previous = f64::NEG_INFINITY;
        for i in 1..=400 {
            let value = margin(f64::from(i) * 0.01, 0.9);
            assert!(value > previous);
            previous = value;
        }
        let mut last = 0.0;
        for overlap in [0.999, 0.99, 0.97, 0.9, 0.8, 0.75, 0.711] {
            let delta = proven_depth_constant(overlap).unwrap();
            assert!(delta > last && delta <= MAX_DEPTH_CONSTANT);
            assert!(margin(delta, overlap) >= 0.0);
            assert!(margin(delta - 1e-6, overlap) < 0.0);
            last = delta;
        }
        // δ² → (1 − p₀)·α/(1/24 − 1/200) as p₀ → 1: Θ(√(1 − p₀)), Eq. (32).
        let near = proven_depth_constant(0.9999).unwrap();
        let leading = (1e-4 * alpha() / (1.0 / 24.0 - 1.0 / 200.0)).sqrt();
        assert!((near / leading - 1.0).abs() < 0.01);
        assert!((proven_depth_constant(1.0).unwrap() - MIN_DEPTH_CONSTANT).abs() < f64::EPSILON);
        // The paper's threshold: p₀/((1 + α)p₀ − α) ≤ 2 gives p₀ ≥ 2α/(1 + 2α).
        let threshold = 2.0 * alpha() / (1.0 + 2.0 * alpha());
        assert!(threshold < MIN_OVERLAP && MIN_OVERLAP - threshold < 2e-3);
        for overlap in [0.71, 0.5, 1.01, f64::NAN] {
            assert!(matches!(
                proven_depth_constant(overlap),
                Err(QError::InvalidInput { .. })
            ));
        }
    }

    /// One exponential is recovered to rounding; a dominated mixture within
    /// the paper's `δ/(Nτ)` for random spectra, weights and point counts.
    #[test]
    fn the_fit_finds_the_dominant_frequency_within_the_proven_distance() {
        let single: Vec<Complex> = (0..6).map(|n| phase(-0.37 * 0.8 * f64::from(n))).collect();
        let fitted = fit(&single, 0.8, 0.0).unwrap();
        assert!((fitted.theta - 0.37).abs() < 1e-12);
        assert!((fitted.amplitude - Complex::ONE).abs() < 1e-12);
        assert!(fitted.residual < 1e-7);
        let mut rng = SplitMix64::new(17);
        for _ in 0..200 {
            let overlap = 0.711 + 0.289 * rng.next_f64();
            let delta = proven_depth_constant(overlap).unwrap();
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a small non-negative number"
            )]
            let count = 6 + (rng.next_f64() * 6.0) as usize;
            let others = 1 + (rng.next_u64() % 6) as usize;
            // Levels in [−π, π], the target first; the rest share 1 − p₀.
            let levels: Vec<f64> = (0..=others)
                .map(|_| std::f64::consts::PI * (2.0 * rng.next_f64() - 1.0))
                .collect();
            let raw: Vec<f64> = (0..others).map(|_| rng.next_f64() + 0.05).collect();
            let total: f64 = raw.iter().sum();
            let mut weights = vec![overlap];
            weights.extend(raw.iter().map(|w| (1.0 - overlap) * w / total));
            let time_step = 0.2 + 0.7 * rng.next_f64();
            let samples: Vec<Complex> = (0..count)
                .map(|n| {
                    levels
                        .iter()
                        .zip(&weights)
                        .fold(Complex::ZERO, |acc, (e, p)| {
                            acc + phase(-e * time_step * n as f64).scale(*p)
                        })
                })
                .collect();
            let fitted = fit(&samples, time_step, 0.0).unwrap();
            let period = 2.0 * std::f64::consts::PI / time_step;
            let distance = (fitted.theta - levels[0]).rem_euclid(period);
            let distance = distance.min(period - distance);
            assert!(
                distance < delta / (count as f64 * time_step),
                "p0 {overlap}, N {count}: {distance}"
            );
        }
        assert!(fit(&single[..1], 0.8, 0.0).is_err());
        assert!(fit(&single, 0.0, 0.0).is_err());
        assert!(fit(&single, 0.8, f64::NAN).is_err());
        assert!(matches!(
            fit(&[Complex::ZERO; 4], 0.8, 0.0),
            Err(QError::Numeric { .. })
        ));
    }
}
