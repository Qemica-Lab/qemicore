//! Samples of time-evolved states: the sampler of sample-based Krylov
//! diagonalisation.
//!
//! A sample-based diagonalisation is only as good as the state it samples,
//! and the published method samples a variational circuit. Yu et al. (2025)
//! replace it with the states of a real-time Krylov space,
//!
//! ```text
//! |ψ_k⟩ = exp(−i k Δt H) |ψ_0⟩,        k = 0 … d − 1,
//! ```
//!
//! each measured in the computational basis and the outcomes pooled: no
//! parameters to optimise, and a convergence statement of its own, under
//! the assumptions that the ground state is concentrated on few
//! determinants and that the reference overlaps it.
//!
//! Here the states are evolved exactly, in the particle-number sector, by
//! [`crate::sector`]: `ψ_k = exp(−i Δt H) ψ_{k−1}` to a truncation bound of
//! `tolerance / d` a step, so every state is within `tolerance` of the
//! exact one in exact arithmetic. That is the method without its two
//! sources of error on hardware — the product formula that stands in for
//! `exp(−i Δt H)` and the noise of the device — and it is also a
//! distribution a classical computer produced, which
//! [`super::diagnose`] says of every result built on it.
//!
//! # The time step
//!
//! By default `Δt = π / (E_upper − E_lower)` over the interval
//! [`crate::sector::spectral_enclosure`] encloses the spectrum in. The
//! convergence theorem of Yu et al. takes `Δt = π / (E_{N−1} − E_0)`, the
//! spread between the highest and the lowest eigenvalue, which is not known
//! here; the enclosure is wider than that spread, so the step is shorter
//! than theirs, never longer.
//!
//! # Determinism
//!
//! State `k` is sampled from its own stream, derived from the seed and
//! `k`, so the outcomes of one state do not depend on how many were asked
//! for, and the pooled counts are ascending.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::Sector;

use super::invalid;
use crate::measure::{self, derive_seed};
use crate::sector::{self, Hamiltonian, Simulator};

/// Krylov states sampled by default: the reference and seven evolved ones.
pub const DEFAULT_KRYLOV_DIMENSION: usize = 8;

/// Largest number of Krylov states.
pub const MAX_KRYLOV_DIMENSION: usize = 256;

/// Stream tag of the draws of one Krylov state.
const KRYLOV_STREAM: u64 = 0x5344_514B;

/// The state the evolution starts from.
#[derive(Debug, Clone, Copy)]
pub enum Start<'a> {
    /// One determinant: bit `2p` is orbital `p` with α spin, `2p + 1` with β.
    Determinant(u64),
    /// `Σ c_i |d_i⟩`, normalised, in the convention of
    /// `qemicore_corr::casci`.
    Vector {
        /// The determinants `d_i`.
        determinants: &'a [u64],
        /// Their amplitudes `c_i`.
        coefficients: &'a [f64],
    },
}

/// Settings of [`sample_time_evolution`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrylovOptions {
    /// Krylov states `d`: `ψ_0 … ψ_{d−1}`.
    pub dimension: usize,
    /// `Δt`, in the inverse of the Hamiltonian's unit; `None` takes
    /// `π / (E_upper − E_lower)` of the spectral enclosure.
    pub time_step: Option<f64>,
    /// Shots drawn from each state.
    pub shots_per_state: usize,
    /// Seed of every draw.
    pub seed: u64,
    /// Bound on the truncation error of every state, in the Euclidean norm.
    pub tolerance: f64,
}

impl Default for KrylovOptions {
    fn default() -> Self {
        Self {
            dimension: DEFAULT_KRYLOV_DIMENSION,
            time_step: None,
            shots_per_state: 1000,
            seed: 0,
            tolerance: 1e-10,
        }
    }
}

/// One sampled Krylov state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrylovState {
    /// `k`.
    pub power: usize,
    /// `k Δt`.
    pub time: f64,
    /// Shots drawn from it.
    pub shots: u64,
    /// Distinct determinants among them.
    pub distinct: usize,
    /// Of those, the ones no earlier state returned.
    pub new_distinct: usize,
    /// `|⟨ψ_0|ψ_k⟩|²`: how far the state has moved from the reference.
    pub survival: f64,
    /// Chebyshev terms of the step that produced it; zero for `k = 0`.
    pub terms: usize,
    /// The truncation bound of that step.
    pub truncation_bound: f64,
    /// `⟨ψ_k|ψ_k⟩ − 1`.
    pub norm_error: f64,
}

/// The pooled samples of a Krylov space.
#[derive(Debug, Clone, PartialEq)]
pub struct KrylovSamples {
    /// Distinct outcomes with their shots over every state, ascending: the
    /// counts [`super::run`] reads.
    pub counts: Vec<(u64, u64)>,
    /// Shots in all.
    pub shots: u64,
    /// The time step used.
    pub time_step: f64,
    /// The interval the spectrum of the active Hamiltonian was enclosed in.
    pub bounds: (f64, f64),
    /// Every state, in order.
    pub states: Vec<KrylovState>,
    /// Determinants in the sector.
    pub sector_dimension: usize,
}

/// The refusals of options that are out of range.
fn validate(options: &KrylovOptions) -> Result<()> {
    if options.dimension == 0 || options.dimension > MAX_KRYLOV_DIMENSION {
        return Err(invalid(
            "estim.sample_diagonalisation.krylov.dimension",
            format!(
                "{} is not between 1 and {MAX_KRYLOV_DIMENSION}",
                options.dimension
            ),
        ));
    }
    if options.shots_per_state == 0 {
        return Err(invalid(
            "estim.sample_diagonalisation.krylov.shots_per_state",
            "a state that is not sampled adds nothing".into(),
        ));
    }
    measure::check_shots(options.shots_per_state.saturating_mul(options.dimension))?;
    if let Some(step) = options.time_step
        && !(step.is_finite() && step > 0.0)
    {
        return Err(invalid(
            "estim.sample_diagonalisation.krylov.time_step",
            format!("{step} is not a positive finite time"),
        ));
    }
    if !(options.tolerance.is_finite() && options.tolerance > 0.0 && options.tolerance <= 1.0) {
        return Err(invalid(
            "estim.sample_diagonalisation.krylov.tolerance",
            format!("{} is not between 0 and 1", options.tolerance),
        ));
    }
    Ok(())
}

/// Sample `ψ_k = exp(−i k Δt H) ψ_0`, `k = 0 … d − 1`, in the computational
/// basis, `shots_per_state` shots each, and pool the outcomes.
///
/// # Errors
/// [`QError::InvalidInput`] for a dimension outside
/// `1..=`[`MAX_KRYLOV_DIMENSION`], no shots, a time step that is not
/// positive and finite, a tolerance the evolution refuses, or a start that
/// is not a normalised state of the sector; the refusals of
/// [`crate::sector`] — a sector above its ceiling, memory admission, an
/// expansion above its term ceiling; [`QError::Unsupported`] for more
/// shots in all than one run draws; cancellation.
pub fn sample_time_evolution(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    sector: Sector,
    start: Start<'_>,
    options: &KrylovOptions,
) -> Result<KrylovSamples> {
    let ctx = ctx.child("estim/sample_diagonalisation/time_evolution");
    ctx.check_cancelled()?;
    validate(options)?;
    let simulator = Simulator::new(&ctx, h.one_body.rows(), sector)?;
    let hamiltonian = Hamiltonian::new(&ctx, h, sector)?;
    let bounds = hamiltonian.bounds();
    let time_step = options
        .time_step
        .unwrap_or(std::f64::consts::PI / (bounds.1 - bounds.0));
    let reference = match start {
        Start::Determinant(word) => simulator.determinant(&ctx, word)?,
        Start::Vector {
            determinants,
            coefficients,
        } => simulator.from_determinants(&ctx, determinants, coefficients)?,
    };
    let step_tolerance = (options.tolerance / options.dimension as f64).max(1e-14);
    let mut state = reference.clone();
    let mut pooled: Vec<u64> = Vec::new();
    let mut seen: Vec<u64> = Vec::new();
    let mut states = Vec::with_capacity(options.dimension);
    let (mut terms, mut truncation_bound) = (0, 0.0);
    for power in 0..options.dimension {
        ctx.check_cancelled()?;
        if power > 0 {
            let report =
                simulator.evolve(&ctx, &mut state, &hamiltonian, time_step, step_tolerance)?;
            (terms, truncation_bound) = (report.terms, report.truncation_bound);
        }
        let drawn = simulator.sample(
            &ctx,
            &state,
            options.shots_per_state,
            derive_seed(options.seed, KRYLOV_STREAM, power as u64),
        )?;
        let histogram = sector::counts(drawn.clone());
        let new_distinct = histogram
            .iter()
            .filter(|(word, _)| seen.binary_search(word).is_err())
            .count();
        seen.extend(histogram.iter().map(|&(word, _)| word));
        seen.sort_unstable();
        seen.dedup();
        states.push(KrylovState {
            power,
            time: power as f64 * time_step,
            shots: options.shots_per_state as u64,
            distinct: histogram.len(),
            new_distinct,
            survival: reference.inner(&state)?.norm_sqr(),
            terms,
            truncation_bound,
            norm_error: state.norm_squared() - 1.0,
        });
        pooled.extend(drawn);
        ctx.progress(Some(power as u64 + 1), None, None);
    }
    let counts = sector::counts(pooled);
    let shots = counts.iter().map(|&(_, count)| count).sum();
    if states.iter().any(|s| !s.survival.is_finite()) {
        return Err(QError::Numeric {
            operation: "sample_diagonalisation::time_evolution".into(),
            message: "an evolved state is not finite".into(),
        });
    }
    Ok(KrylovSamples {
        counts,
        shots,
        time_step,
        bounds,
        states,
        sector_dimension: simulator.dimension(),
    })
}
