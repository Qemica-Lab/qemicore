//! Observable dynamic mode decomposition (ODMD): the ground energy from a
//! linear model fitted to time-delayed samples of the Hadamard-test signal,
//! after Shen, Camps, Szasz, Darbha, Klymko, Williams-Young, Tubman and
//! Van Beeumen (2023).
//!
//! # The construction
//!
//! The samples are `s_k = ⟨ψ|e^{-iH′kΔt}|ψ⟩ = Σ_n p_n λ_n^k` with
//! `λ_n = e^{-iE′_nΔt}`, `k = 0..K + d`, on a uniform grid (the paper's
//! Eqs. 10 and 25); `H′` is `H` shifted by a known constant, below. The
//! time-delay vectors `o_k = (s_k, s_{k+1}, …, s_{k+d−1})` are the columns
//! of two Hankel matrices of shape `d × (K + 1)`,
//!
//! ```text
//! X = [o_0 … o_K],   X′ = [o_1 … o_{K+1}],     X_{ik} = s_{i+k},  X′_{ik} = s_{i+k+1}   (Eqs. 8, 11)
//! ```
//!
//! and the system matrix is the least-squares solution of `X′ = AX`,
//! `A = X′ X⁺` (Eq. 9), with `d = ⌊α(K + 1)⌋` and `α = 1/2` in the paper.
//! The pseudo-inverse is regularised by truncating the singular values of
//! `X = Σ_ℓ σ_ℓ u_ℓ v_ℓ†` at a relative threshold `δ̃`,
//!
//! ```text
//! X_δ̃ = Σ_{ℓ: σ_ℓ > δ̃ σ_max} σ_ℓ u_ℓ v_ℓ†,     A = X′ X_δ̃⁺                               (Eq. 14)
//! ```
//!
//! and the ground energy is read from the eigenvalue of largest phase,
//! `Ẽ₀Δt = −max_ℓ Im log λ̃_ℓ` (Algorithm 1, line 6). The paper's loop
//! "while not converged" states no stopping rule; this module runs one size
//! and reports the estimate at a few smaller sizes of the same data
//! ([`Output::trace`]) so that convergence can be looked at, and the
//! difference between the last two as a heuristic indicator.
//!
//! # The time step
//!
//! `λ̃₀` fixes `E₀Δt` only modulo `2π`, so the eigenangles may wrap the
//! circle at most once and the dividing line between its top and bottom
//! must be known (the paper's Fig. 4). With the spectrum inside
//! `[c − radius, c + radius]` — `c` the identity coefficient, `radius` the
//! one-norm of the rest, a bound on `‖H − c‖` —
//!
//! - **complex signal** ([`Signal::Complex`]): `H′ = H − c`, the angles lie
//!   in `[−radius·Δt, radius·Δt]`, and the paper's `Δt < π/‖H‖` becomes
//!   `radius·Δt < π`;
//! - **real part only** ([`Signal::Real`]): `Re s_k = Σ p_n cos(kE′_nΔt)`
//!   gives a real system matrix whose eigenvalues come in pairs
//!   `e^{±iE′Δt}`, so the largest phase is `max|E′_n|Δt`, and it is the
//!   ground level's only if `|E′_{N−1}| ≤ |E′₀|`. The paper asks for a shift
//!   that makes `E′₀ < 0` the eigenvalue of largest modulus. `H′ = H − c −
//!   radius` has its spectrum in `[−2·radius, 0]` whatever the spectrum is,
//!   and the condition becomes `2·radius·Δt < π`. The shift is a phase on
//!   the ancilla (a controlled global phase of the evolution), not a change
//!   of the evolution: the real quadrature that is sampled is that of the
//!   rotated signal `Re(e^{i(c+radius)kΔt} ⟨ψ|e^{-iHkΔt}|ψ⟩)`. Half the
//!   circuits of the complex signal.
//!
//! A time step at or beyond the limit is refused. The default is three
//! quarters of it, the paper's `C = 3/4`. The paper's further condition for
//! convergence, `Δt < 2π/((E_{N−1} − E₀) + (E₁ − E₀))` (Eq. 15), involves
//! the gap and cannot be checked from the bound alone; it holds for every
//! spectrum when `2·radius·Δt < π` ([`Design::unconditional_time_step`]).
//!
//! # The linear algebra, and two departures that are stated
//!
//! The workspace has no singular value decomposition and no eigen-solver
//! for a matrix that is not Hermitian; both are in `crate::general`, on
//! the Hermitian solver of `qemicore_tensor` and a complex shifted QR
//! iteration.
//!
//! - **The projected matrix.** With the `r` kept triplets, `A = X′ V_r
//!   Σ_r⁻¹ U_r†` has rank at most `r`, and its `d − r` remaining eigenvalues
//!   are zeros whose computed phases are rounding. The eigenvalues are taken
//!   from `Ã = U_r† X′ V_r Σ_r⁻¹ ∈ ℂ^{r×r}` instead: `A = B U_r†` and
//!   `Ã = U_r† B` with `B = X′ V_r Σ_r⁻¹`, and `BC` and `CB` have the same
//!   non-zero eigenvalues. This is the projected form of dynamic mode
//!   decomposition (Tu et al. 2014), identical where the paper's is defined.
//! - **The spectral window.** An eigenvalue whose phase lies outside the
//!   window the time-step condition confines the true eigenangles to
//!   (`|arg λ̃| ≤ radius·Δt`, or `2·radius·Δt` for the real signal) cannot
//!   be an eigenphase of `H′` and is not a candidate. Without this the real
//!   signal fails outright: a real matrix of odd rank has a real eigenvalue,
//!   noise makes it small and negative, and its phase `π` is the largest.
//!   The number so excluded is reported. Nothing is filtered by modulus; the
//!   modulus of the chosen eigenvalue is reported, and one far from 1 marks
//!   a mode that is not an eigenphase.
//!
//! # The threshold and the noise level
//!
//! The paper's rule is empirical: with additive noise of standard deviation
//! `ε` on each sample, `δ̃ = 10ε` "typically leads to an optimal
//! performance" for `ε ≲ 10⁻²`. Shot noise of `M` shots per quadrature has
//! standard deviation at most `1/√M`, and that is the `ε` used when no
//! threshold is given; whether `ε ≤ 10⁻²` (`M ≥ 10⁴`) is reported, and below
//! 100 shots the rule gives no threshold below one and an explicit one is
//! required. The exact signal takes [`DEFAULT_THRESHOLD`].
//!
//! # What is and is not guaranteed
//!
//! The paper's convergence statement is for exact data: `|Ẽ₀ − E₀| ≤
//! O(K e^{-βd})` with unspecified constants (Eq. 27). No error bar follows
//! from it and none is reported: every result is labelled heuristic,
//! [`Sampling::Guaranteed`] is refused, and the residual of the linear
//! model, the kept rank and the trace are diagnostics, not bounds. The only
//! assumption on the state is a non-zero weight on the ground level; with a
//! small weight the ground mode can fall below the threshold and the lowest
//! *kept* mode is returned.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::Complex;
use qemicore_tensor::dense::Matrix;

use crate::exact::phase;
use crate::general;
pub use crate::hadamard_test::Evolution;
use crate::hadamard_test::{Engine, Meter, Readout, Word};
use crate::measure::check_shots;
pub use crate::solver::Sampling;
use crate::solver::{Assurance, Overlap, Solution, System, positive};

/// Largest number of columns `K + 1` of the data matrices.
pub const MAX_SNAPSHOTS: usize = 128;

/// The paper's ratio `α` of delays to columns, `d = ⌊α(K + 1)⌋`.
pub const DEFAULT_EMBEDDING: f64 = 0.5;

/// The fraction of the time-step limit used by default: the paper's
/// `C = 3/4`.
pub const STEP_FRACTION: f64 = 0.75;

/// The paper's empirical ratio `δ̃/ε` of threshold to noise level.
pub const THRESHOLD_PER_NOISE: f64 = 10.0;

/// The noise level up to which the paper states its threshold rule.
pub const RULE_NOISE_LIMIT: f64 = 1e-2;

/// Relative threshold for a signal exact to rounding.
pub const DEFAULT_THRESHOLD: f64 = 1e-10;

/// Sizes at which the estimate is recomputed for [`Output::trace`].
pub const TRACE_POINTS: usize = 6;

/// Slack on the spectral window, relative to its half-width.
const WINDOW_SLACK: f64 = 1e-9;

/// Which part of the signal is measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Signal {
    /// Both quadratures: two circuits per time step.
    Complex,
    /// The real quadrature alone, of the signal shifted so that the ground
    /// level has the largest modulus: one circuit per time step.
    Real,
}

/// What to estimate and how.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// Columns `K + 1` of the data matrices.
    pub snapshots: usize,
    /// The ratio `α` in `d = ⌊α(K + 1)⌋`, in `(0, 1]`.
    pub embedding: f64,
    /// The time step `Δt`; `None` takes [`STEP_FRACTION`] of the limit.
    pub time_step: Option<f64>,
    /// The relative singular-value threshold `δ̃` in `(0, 1)`; `None` takes
    /// [`DEFAULT_THRESHOLD`] for the exact signal and the paper's `10ε`
    /// rule for a sampled one.
    pub threshold: Option<f64>,
    /// The complex signal or its real part.
    pub signal: Signal,
    /// Exact evolution or a product formula.
    pub evolution: Evolution,
    /// Analytic signal or a fixed number of shots per circuit;
    /// [`Sampling::Guaranteed`] is refused.
    pub sampling: Sampling,
    /// Seed of the outcome streams; `None` takes the context's seed.
    pub seed: Option<u64>,
}

impl Options {
    /// `snapshots` columns with the paper's `α = 1/2`, the default time
    /// step and threshold, the complex signal, exact evolution and the
    /// analytic signal.
    #[must_use]
    pub const fn new(snapshots: usize) -> Self {
        Self {
            snapshots,
            embedding: DEFAULT_EMBEDDING,
            time_step: None,
            threshold: None,
            signal: Signal::Complex,
            evolution: Evolution::Exact,
            sampling: Sampling::Analytic,
            seed: None,
        }
    }
}

/// The derived parameters of one run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Design {
    /// The time step `Δt`.
    pub time_step: f64,
    /// The limit `Δt` must stay below: `π/radius` for the complex signal,
    /// `π/(2·radius)` for the real one.
    pub time_step_limit: f64,
    /// `π/(2·radius)`: below it the paper's Eq. (15) holds for every
    /// spectrum inside the bound.
    pub unconditional_time_step: f64,
    /// The constant subtracted from `H`: `c`, or `c + radius` for the real
    /// signal.
    pub shift: f64,
    /// Half-width of the window of admissible eigenphases.
    pub window: f64,
    /// Columns `K + 1` of the data matrices.
    pub snapshots: usize,
    /// Rows `d` of the data matrices: the number of delays.
    pub delays: usize,
    /// Signal samples `K + d + 1`, at the times `0, Δt, …, (K + d)Δt`.
    pub observables: usize,
    /// The relative singular-value threshold `δ̃`.
    pub threshold: f64,
    /// The noise level `ε = 1/√shots` behind the threshold rule; `None` for
    /// the exact signal.
    pub noise_level: Option<f64>,
    /// Whether the threshold is the paper's `10ε` at a noise level inside
    /// the range the paper states the rule for.
    pub rule_in_range: bool,
    /// `(K + d)·Δt`: evolution time of the deepest circuit.
    pub max_evolution_time: f64,
    /// Evolution time of one shot of every circuit: `Δt (K + d)(K + d + 1)/2`
    /// per quadrature measured.
    pub evolution_time_per_shot: f64,
}

/// One eigenvalue of the system matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mode {
    /// The energy its phase stands for, `shift − arg(λ̃)/Δt`.
    pub energy: f64,
    /// `|λ̃|`: one for an eigenphase of the Hamiltonian.
    pub modulus: f64,
    /// Whether its phase lies in the window of admissible eigenphases.
    pub admissible: bool,
}

/// The decomposition of one set of samples.
#[derive(Debug, Clone, PartialEq)]
pub struct Decomposition {
    /// The energy of the admissible eigenvalue of largest phase.
    pub energy: f64,
    /// The modulus of that eigenvalue.
    pub modulus: f64,
    /// Every eigenvalue of the projected system matrix.
    pub modes: Vec<Mode>,
    /// Singular values of `X` above rounding, largest first.
    pub singular_values: Vec<f64>,
    /// Number of singular values kept.
    pub rank: usize,
    /// `‖X′ − AX‖_F / ‖X′‖_F`: the relative residual of the linear model.
    pub residual: f64,
}

/// The estimate at one smaller size of the same data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TracePoint {
    /// Columns of the data matrices.
    pub snapshots: usize,
    /// Rows of the data matrices.
    pub delays: usize,
    /// Singular values kept; zero when the decomposition failed.
    pub rank: usize,
    /// The estimate; `None` when no eigenvalue was admissible.
    pub energy: Option<f64>,
}

/// What a run returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// The energy in the common solver shape.
    pub solution: Solution,
    /// The derived parameters.
    pub design: Design,
    /// The decomposition at the full size.
    pub decomposition: Decomposition,
    /// The estimate at up to [`TRACE_POINTS`] sizes, the full one last.
    pub trace: Vec<TracePoint>,
    /// `|E(full) − E(previous size)|`: a heuristic convergence indicator,
    /// not an error bar. `None` when there is no previous estimate.
    pub drift: Option<f64>,
    /// Signal values read: `K + d + 1`.
    pub evaluations: u64,
    /// Shots per circuit; zero when analytic.
    pub shots: u64,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("odmd.{field}"),
        message,
    }
}

/// `d = ⌊α·snapshots⌋`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "α is in (0, 1] and the snapshot count is at most MAX_SNAPSHOTS"
)]
fn delays_for(embedding: f64, snapshots: usize) -> usize {
    (embedding * snapshots as f64).floor() as usize
}

/// The noise level `1/√shots` of one sample and the shot count; `None` and
/// zero for the analytic signal.
///
/// # Errors
/// [`QError::InvalidInput`] for zero shots; [`QError::Unsupported`] for
/// [`Sampling::Guaranteed`].
fn noise_level_of(sampling: Sampling) -> Result<(Option<f64>, usize)> {
    match sampling {
        Sampling::Analytic => Ok((None, 0)),
        Sampling::Fixed(shots) => {
            check_shots(shots)?;
            Ok((Some(1.0 / (shots as f64).sqrt()), shots))
        }
        Sampling::Guaranteed => Err(QError::Unsupported {
            what: "a guaranteed shot count for ODMD".into(),
            hint: Some(
                "the method has no finite-sample statement; give a fixed count per circuit".into(),
            ),
        }),
    }
}

/// The relative threshold, and whether it is the paper's rule inside the
/// range the paper states it for.
///
/// # Errors
/// [`QError::InvalidInput`] for an explicit threshold outside `(0, 1)` or a
/// rule that gives one at or above one.
fn threshold_for(
    explicit: Option<f64>,
    noise_level: Option<f64>,
    shots: usize,
) -> Result<(f64, bool)> {
    match (explicit, noise_level) {
        (Some(threshold), _) => {
            if !(threshold > 0.0 && threshold < 1.0) {
                return Err(invalid(
                    "threshold",
                    format!("a relative threshold of {threshold} is not in (0, 1)"),
                ));
            }
            Ok((threshold, false))
        }
        (None, None) => Ok((DEFAULT_THRESHOLD, false)),
        (None, Some(noise)) => {
            let threshold = THRESHOLD_PER_NOISE * noise;
            if threshold >= 1.0 {
                return Err(invalid(
                    "threshold",
                    format!(
                        "the rule δ̃ = {THRESHOLD_PER_NOISE}·ε gives {threshold} at {shots} \
                         shots, which keeps nothing; use more than 100 shots or give a threshold"
                    ),
                ));
            }
            Ok((threshold, noise <= RULE_NOISE_LIMIT))
        }
    }
}

/// The parameters of a run on `system`, without running it.
///
/// # Errors
/// [`QError::InvalidInput`] for fewer than two or more than
/// [`MAX_SNAPSHOTS`] snapshots, an embedding ratio outside `(0, 1]` or one
/// that leaves no delay, a time step that is not positive or is at or beyond
/// the aliasing limit, a threshold outside `(0, 1)`, a sampled run of 100
/// shots or fewer without an explicit threshold, a fixed shot count of zero,
/// or a Hamiltonian that is a multiple of the identity;
/// [`QError::Unsupported`] for [`Sampling::Guaranteed`].
pub fn design(system: &System, options: &Options) -> Result<Design> {
    let snapshots = options.snapshots;
    if !(2..=MAX_SNAPSHOTS).contains(&snapshots) {
        return Err(invalid(
            "snapshots",
            format!("{snapshots} snapshots is not in 2..={MAX_SNAPSHOTS}"),
        ));
    }
    let embedding = options.embedding;
    if embedding.is_nan() || embedding <= 0.0 || embedding > 1.0 {
        return Err(invalid(
            "embedding",
            format!("an embedding ratio of {embedding} is not in (0, 1]"),
        ));
    }
    let delays = delays_for(embedding, snapshots);
    if delays == 0 {
        return Err(invalid(
            "embedding",
            format!("⌊{embedding}·{snapshots}⌋ = 0 leaves no delay"),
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
    let unconditional_time_step = std::f64::consts::FRAC_PI_2 / radius;
    let (time_step_limit, shift, span) = match options.signal {
        Signal::Complex => (std::f64::consts::PI / radius, system.center(), radius),
        Signal::Real => (
            unconditional_time_step,
            system.center() + radius,
            2.0 * radius,
        ),
    };
    let time_step = match options.time_step {
        None => STEP_FRACTION * time_step_limit,
        Some(step) => positive("odmd.time_step", step)?,
    };
    if time_step >= time_step_limit {
        return Err(invalid(
            "time_step",
            format!(
                "a time step of {time_step} is not below {time_step_limit}: the eigenangles \
                 of a spectrum of radius bound {radius} would wrap the circle and the ground \
                 phase could not be told from an alias"
            ),
        ));
    }
    let (noise_level, shots) = noise_level_of(options.sampling)?;
    let (threshold, rule_in_range) = threshold_for(options.threshold, noise_level, shots)?;
    let deepest = snapshots + delays - 1;
    let quadratures = match options.signal {
        Signal::Complex => 2.0,
        Signal::Real => 1.0,
    };
    Ok(Design {
        time_step,
        time_step_limit,
        unconditional_time_step,
        shift,
        window: span * time_step,
        snapshots,
        delays,
        observables: snapshots + delays,
        threshold,
        noise_level,
        rule_in_range,
        max_evolution_time: deepest as f64 * time_step,
        evolution_time_per_shot: quadratures * time_step * (deepest * (deepest + 1)) as f64 / 2.0,
    })
}

/// The projected system matrix `Ã = U_r† X′ V_r Σ_r⁻¹` of the `rank` kept
/// triplets, and the relative residual `‖X′ − AX‖_F/‖X′‖_F` of the model.
fn project(svd: &general::Svd, shifted: &Matrix<Complex>, rank: usize) -> (Matrix<Complex>, f64) {
    let (delays, columns) = (shifted.rows(), shifted.cols());
    // W = X′ V_r, then Ã = U_r† W Σ_r⁻¹.
    let mut w = Matrix::zeros(delays, rank);
    for l in 0..rank {
        for i in 0..delays {
            let value = (0..columns).fold(Complex::ZERO, |acc, k| {
                acc + shifted.get(i, k) * svd.right.get(k, l)
            });
            w.set(i, l, value);
        }
    }
    let mut projected = Matrix::zeros(rank, rank);
    for l in 0..rank {
        for a in 0..rank {
            let value = (0..delays).fold(Complex::ZERO, |acc, i| {
                acc + svd.left.get(i, a).conj() * w.get(i, l)
            });
            projected.set(a, l, value.scale(1.0 / svd.values[l]));
        }
    }
    // AX = X′ V_r V_r†, so the residual is that of X′ projected on the kept
    // right singular vectors.
    let (mut misfit, mut norm) = (0.0, 0.0);
    for k in 0..columns {
        for i in 0..delays {
            let fitted = (0..rank).fold(Complex::ZERO, |acc, l| {
                acc + w.get(i, l) * svd.right.get(k, l).conj()
            });
            misfit += (shifted.get(i, k) - fitted).norm_sqr();
            norm += shifted.get(i, k).norm_sqr();
        }
    }
    let residual = if norm > 0.0 {
        (misfit / norm).sqrt()
    } else {
        0.0
    };
    (projected, residual)
}

/// Decompose the samples `signal[k] = s_k` of a Hamiltonian shifted by
/// `shift`, on a grid of spacing `time_step`: `delays` rows, `signal.len() −
/// delays` columns, singular values kept above `threshold·σ_max`, and the
/// eigenvalue of largest phase among those with `|arg λ̃| ≤ window`.
///
/// A real-part signal is passed with zero imaginary parts.
///
/// # Errors
/// [`QError::InvalidInput`] for a signal too short for one delay and two
/// columns, a sample that is not finite, a time step or window that is not
/// positive, or a threshold outside `(0, 1)`; [`QError::Unsupported`] above
/// [`MAX_SNAPSHOTS`] columns; [`QError::Numeric`] when the signal vanishes
/// or no eigenvalue is admissible; what the dense solvers refuse;
/// [`QError::Cancelled`].
pub fn decompose(
    ctx: &Ctx,
    signal: &[Complex],
    delays: usize,
    time_step: f64,
    shift: f64,
    threshold: f64,
    window: f64,
) -> Result<Decomposition> {
    let time_step = positive("odmd.time_step", time_step)?;
    let window = positive("odmd.window", window)?;
    if !(threshold > 0.0 && threshold < 1.0) {
        return Err(invalid(
            "threshold",
            format!("a relative threshold of {threshold} is not in (0, 1)"),
        ));
    }
    if delays == 0 || signal.len() < delays + 2 {
        return Err(invalid(
            "signal",
            format!(
                "{} samples do not fill {delays} delays and two columns",
                signal.len()
            ),
        ));
    }
    if signal
        .iter()
        .any(|z| !(z.re.is_finite() && z.im.is_finite()))
        || !shift.is_finite()
    {
        return Err(invalid(
            "signal",
            "a sample or the shift is not finite".into(),
        ));
    }
    // X has K + 1 columns and X′ the same, one step later: K + d + 1 samples.
    let columns = signal.len() - delays;
    if columns > MAX_SNAPSHOTS {
        return Err(QError::Unsupported {
            what: format!("ODMD data matrices of {columns} columns"),
            hint: Some(format!("the decomposition stops at {MAX_SNAPSHOTS}")),
        });
    }
    let mut x = Matrix::zeros(delays, columns);
    let mut shifted = Matrix::zeros(delays, columns);
    for k in 0..columns {
        for i in 0..delays {
            x.set(i, k, signal[i + k]);
            shifted.set(i, k, signal[i + k + 1]);
        }
    }
    let svd = general::svd(ctx, &x)?;
    let Some(&largest) = svd.values.first() else {
        return Err(QError::Numeric {
            operation: "odmd::decompose".into(),
            message: "the data matrix vanishes: there is no signal to decompose".into(),
        });
    };
    let rank = svd
        .values
        .iter()
        .take_while(|&&sigma| sigma > threshold * largest)
        .count();
    let (projected, residual) = project(&svd, &shifted, rank);
    let eigenvalues = general::eigenvalues(ctx, &projected)?;
    let limit = window * (1.0 + WINDOW_SLACK);
    let mut modes = Vec::with_capacity(eigenvalues.len());
    let mut chosen: Option<(f64, f64)> = None;
    for value in eigenvalues {
        let modulus = value.abs();
        let angle = if modulus == 0.0 {
            0.0
        } else {
            value.im.atan2(value.re)
        };
        let admissible = modulus > 0.0 && angle.abs() <= limit;
        modes.push(Mode {
            energy: shift - angle / time_step,
            modulus,
            admissible,
        });
        if admissible && chosen.is_none_or(|(best, _)| angle > best) {
            chosen = Some((angle, modulus));
        }
    }
    let Some((angle, modulus)) = chosen else {
        return Err(QError::Numeric {
            operation: "odmd::decompose".into(),
            message: format!(
                "none of the {rank} eigenvalues of the system matrix has its phase in the \
                 window of ±{window} the spectral bound allows"
            ),
        });
    };
    Ok(Decomposition {
        energy: shift - angle / time_step,
        modulus,
        modes,
        singular_values: svd.values,
        rank,
        residual,
    })
}

/// Estimate the ground energy of `system` by observable dynamic mode
/// decomposition of its Hadamard-test signal.
///
/// # Errors
/// As [`design`], [`Engine::new`] and [`decompose`]; [`QError::Cancelled`].
pub fn run(ctx: &Ctx, system: &System, options: &Options) -> Result<Output> {
    let design = design(system, options)?;
    let (readout, shots) = match options.sampling {
        Sampling::Fixed(shots) => (Readout::Sampled { shots }, shots as u64),
        // The design has refused a guaranteed count.
        Sampling::Analytic | Sampling::Guaranteed => (Readout::Analytic, 0),
    };
    let engine = Engine::new(ctx, system, options.evolution.at(design.time_step))?;
    let mut meter = Meter::new(ctx, &engine, options.seed);
    let raw = engine.series(ctx, design.observables as u64 - 1)?;
    let mut signal = Vec::with_capacity(design.observables);
    for (k, amplitude) in raw.iter().enumerate() {
        ctx.check_cancelled()?;
        let word = Word::power(k as u64);
        // The signal of H − shift: the engine's, rotated by e^{+i·shift·kΔt}.
        let rotation = phase(design.shift * design.time_step * k as f64);
        let sample = match options.signal {
            Signal::Complex => meter.read_at(ctx, &word, *amplitude, readout)?.value * rotation,
            // The rotation is a phase gate on the ancilla before its
            // readout: the real quadrature measured is the rotated one.
            Signal::Real => Complex::real(
                meter
                    .read_real_at(ctx, &word, (*amplitude * rotation).re, readout)?
                    .0,
            ),
        };
        signal.push(sample);
    }
    let decomposition = decompose(
        ctx,
        &signal,
        design.delays,
        design.time_step,
        design.shift,
        design.threshold,
        design.window,
    )?;
    // The same data at smaller sizes: Algorithm 1's loop, looked back on.
    let mut trace = Vec::with_capacity(TRACE_POINTS);
    for point in 1..TRACE_POINTS {
        let snapshots = design.snapshots * point / TRACE_POINTS;
        let delays = delays_for(options.embedding, snapshots);
        if snapshots < 2
            || delays == 0
            || trace
                .last()
                .is_some_and(|p: &TracePoint| p.snapshots == snapshots)
        {
            continue;
        }
        let smaller = decompose(
            ctx,
            &signal[..snapshots + delays],
            delays,
            design.time_step,
            design.shift,
            design.threshold,
            design.window,
        );
        trace.push(match smaller {
            Ok(found) => TracePoint {
                snapshots,
                delays,
                rank: found.rank,
                energy: Some(found.energy),
            },
            Err(QError::Numeric { .. }) => TracePoint {
                snapshots,
                delays,
                rank: 0,
                energy: None,
            },
            Err(other) => return Err(other),
        });
    }
    let drift = trace
        .last()
        .and_then(|point| point.energy)
        .map(|previous| (decomposition.energy - previous).abs());
    trace.push(TracePoint {
        snapshots: design.snapshots,
        delays: design.delays,
        rank: decomposition.rank,
        energy: Some(decomposition.energy),
    });
    Ok(Output {
        solution: Solution {
            method: "observable dynamic mode decomposition",
            energy: decomposition.energy,
            error: None,
            failure_probability: None,
            assurance: Assurance::Heuristic,
            cost: meter.cost(),
            overlap: Overlap::Nonzero,
            trotter: engine.trotter_term(ctx)?,
            classical: system.classical()?,
        },
        design,
        decomposition,
        trace,
        drift,
        evaluations: design.observables as u64,
        shots,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A signal of `m` exact modes is reproduced by a rank-`m` model: the
    /// residual vanishes, the eigenvalues are the modes, and the largest
    /// admissible phase is the lowest energy. For the real part the modes
    /// come in pairs and the rank doubles.
    #[test]
    fn exact_modes_are_recovered_from_their_samples() {
        let ctx = Ctx::new();
        let energies = [-1.3, -0.4, 0.2, 0.9];
        let weights = [0.1, 0.4, 0.3, 0.2];
        let time_step = 0.9;
        let samples = |shift: f64, count: usize| -> Vec<Complex> {
            (0..count)
                .map(|k| {
                    energies
                        .iter()
                        .zip(&weights)
                        .fold(Complex::ZERO, |acc, (e, p)| {
                            acc + phase(-(e - shift) * time_step * k as f64).scale(*p)
                        })
                })
                .collect()
        };
        // Complex signal, spectrum inside [−1.5, 1.5].
        let signal = samples(0.0, 18);
        let out = decompose(&ctx, &signal, 6, time_step, 0.0, 1e-10, 1.5 * time_step).unwrap();
        assert_eq!(out.rank, 4);
        assert!((out.energy + 1.3).abs() < 1e-10);
        assert!((out.modulus - 1.0).abs() < 1e-10);
        assert!(out.residual < 1e-10);
        for energy in energies {
            assert!(out.modes.iter().any(|m| (m.energy - energy).abs() < 1e-9));
        }
        // Real part of the signal shifted by 1.5: energies in [−3, 0].
        let time_step = 0.45;
        let real: Vec<Complex> = (0..36)
            .map(|k| {
                Complex::real(energies.iter().zip(&weights).fold(0.0, |acc, (e, p)| {
                    acc + p * ((e - 1.5) * time_step * f64::from(k)).cos()
                }))
            })
            .collect();
        let out = decompose(&ctx, &real, 12, time_step, 1.5, 1e-10, 3.0 * time_step).unwrap();
        assert_eq!(out.rank, 8);
        assert!((out.energy + 1.3).abs() < 1e-9);
        // A window that excludes every mode, and malformed input.
        assert!(matches!(
            decompose(&ctx, &signal, 6, 0.9, 0.0, 1e-10, 1e-3),
            Err(QError::Numeric { .. })
        ));
        assert!(matches!(
            decompose(&ctx, &[Complex::ZERO; 12], 4, 0.9, 0.0, 1e-10, 1.0),
            Err(QError::Numeric { .. })
        ));
        assert!(decompose(&ctx, &signal[..7], 6, 0.9, 0.0, 1e-10, 1.0).is_err());
        assert!(decompose(&ctx, &signal, 0, 0.9, 0.0, 1e-10, 1.0).is_err());
        assert!(decompose(&ctx, &signal, 6, 0.9, 0.0, 1.0, 1.0).is_err());
        assert!(decompose(&ctx, &signal, 6, 0.0, 0.0, 1e-10, 1.0).is_err());
    }
}
