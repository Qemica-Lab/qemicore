//! The surface code's per-cycle logical error, measured by simulation and
//! held against the law the estimates use.
//!
//! [`SurfaceCode`] costs every estimate with `p_L = A·(p/p_th)^((d+1)/2)` per
//! tile per code cycle, with Litinski's `A = 0.1`, `p_th = 10⁻²` by default:
//! a fitted law, quoted rather than derived. This module measures the same
//! quantity on this repository's own simulator — a rotated surface-code
//! memory under circuit-level depolarizing noise, sampled by Pauli frames
//! and decoded by union-find (`qemicore_sim::memory`) — and puts the
//! two side by side ([`compare`]). With two distances it also fits both
//! constants of the law to the simulation ([`calibrate`]), giving a
//! `SurfaceCode` whose estimates are costed under the simulated code and
//! decoder rather than the quoted ones. That is the refinement: the scheme's
//! law, re-derived from an error-correction simulation.
//!
//! # What is measured
//!
//! A tile fails when either logical observable flips, so the per-cycle rate
//! is measured in both bases — a `Z`-basis memory sees `X` errors, an
//! `X`-basis memory `Z` errors — and combined as `1 − (1 − p_Z)(1 − p_X)`,
//! treating the two as independent. Each basis's rate per round is
//! `(1 − (1 − 2P)^(1/r))/2` from its failure fraction `P` over `r` rounds.
//! The interval is the Wilson score interval at `z = 1.96` on each `P`,
//! mapped through the same relation and combined bound with bound; it is a
//! sampling interval for this simulated circuit, not an uncertainty on the
//! law.
//!
//! # Noise and decoder
//!
//! [`compare`] and [`calibrate`] simulate uniform circuit-level noise —
//! every gate, reset and measurement at `p`, no idling — and decode with
//! unweighted union-find, as they always have. [`compare_with`] and
//! [`calibrate_with`] take a [`Refinement`]: SD6 or SI1000 noise, which add
//! idle depolarizing channels (Gidney, Newman, Fowler and Broughton 2021),
//! the weighted union-find decoder (Huang, Newman and Brown 2020), and the
//! exact minimum-weight perfect-matching decoder (`qemicore_sim::matching`).
//! Decoders run with one seed decode the same sampled shots.
//!
//! Measured with this crate's tests (20,000 shots per basis, seed 5): at
//! p = 1e-3, d = 3, the idle-free circuit sits at 0.37× the law and SD6 at
//! 1.43×, the law just below SD6's 95% interval. At p = 3e-3 the
//! two-distance calibration (d = 3 and 5) fits `p_th` = 8.6e-3 under uniform
//! noise with the unweighted decoder, 1.45e-2 with the weighted one and
//! 1.43e-2 with matching; under SD6, 7.6e-3, 9.8e-3 and 1.00e-2. Matching
//! and weighted union-find are within sampling error of each other at these
//! two distances.
//!
//! # What it does not say
//!
//! The law's `A` and `p_th` are not properties of the code alone but of
//! code, circuit, noise and decoder together. The quoted constants come
//! from matching decoders; the matching decoder here is exact on its
//! integer weights but decodes `X` and `Z` separately on this circuit, so
//! its fit is not the quoted one either. A fit from two distances at one noise strength fixes two constants
//! and checks nothing; it is a calibration, not a validation of the law's
//! form. The circuit changes bases by `X`-basis resets and measurements, so
//! SD6 and SI1000 have no single-qubit-gate layers to act on and a round is
//! six time steps, not the paper's eight.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_sim::memory::{self, Basis, Decoding, Memory, Noise};

use super::{Device, QecScheme, SurfaceCode};

/// One basis of a measured memory.
#[derive(Debug, Clone, PartialEq)]
pub struct Measured {
    /// Shots sampled.
    pub shots: usize,
    /// Shots decoded wrongly.
    pub failures: usize,
    /// The per-round rate.
    pub per_round: f64,
    /// Its Wilson interval, mapped per round.
    pub interval: (f64, f64),
}

/// The simulated per-cycle error at one distance against the law.
#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    /// Code distance simulated.
    pub distance: u32,
    /// Rounds per shot.
    pub rounds: u32,
    /// Physical error rate, the uniform circuit noise strength.
    pub error_rate: f64,
    /// The `Z`-basis memory.
    pub z: Measured,
    /// The `X`-basis memory.
    pub x: Measured,
    /// Either observable flipping, per round: `1 − (1 − p_Z)(1 − p_X)`.
    pub simulated: f64,
    /// Interval on `simulated`.
    pub interval: (f64, f64),
    /// The scheme's [`QecScheme::tile_cycle_error`] at this distance.
    pub law: f64,
    /// `simulated / law`.
    pub ratio: f64,
    /// The simulation and law, stated.
    pub model: String,
}

/// Which noise model a refinement simulates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum NoiseModel {
    /// [`Noise::uniform`]: every gate, reset and measurement at `p`, no
    /// idling. The model [`compare`] and [`calibrate`] have always used.
    #[default]
    Uniform,
    /// [`Noise::sd6`]: as uniform, plus a one-qubit depolarizing channel of
    /// strength `p` on every idle qubit in every time step.
    Sd6,
    /// [`Noise::si1000`]: Gidney *et al.*'s superconducting-inspired model.
    Si1000,
}

impl NoiseModel {
    /// The memory's noise at physical error rate `p`.
    #[must_use]
    pub fn at(self, p: f64) -> Noise {
        match self {
            Self::Uniform => Noise::uniform(p),
            Self::Sd6 => Noise::sd6(p),
            Self::Si1000 => Noise::si1000(p),
        }
    }
}

/// How a refinement simulates: noise, decoder, shots per basis and seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Refinement {
    /// The circuit noise, at the device's error rate.
    pub noise: NoiseModel,
    /// The decoder.
    pub decoding: Decoding,
    /// Shots per basis.
    pub shots: usize,
    /// The `Z`-basis seed; the `X` basis takes `seed + 1`.
    pub seed: u64,
}

impl Refinement {
    /// Uniform noise and the unweighted decoder: what [`compare`] and
    /// [`calibrate`] run.
    #[must_use]
    pub const fn uniform(shots: usize, seed: u64) -> Self {
        Self {
            noise: NoiseModel::Uniform,
            decoding: Decoding::Unweighted,
            shots,
            seed,
        }
    }
}

const Z_95: f64 = 1.96;

/// The Wilson score interval on a binomial proportion.
fn wilson(failures: usize, shots: usize) -> (f64, f64) {
    #[expect(clippy::cast_precision_loss, reason = "shot counts enter a rate")]
    let (k, n) = (failures as f64, shots as f64);
    let p = k / n;
    let z2 = Z_95 * Z_95;
    let centre = (p + z2 / (2.0 * n)) / (1.0 + z2 / n);
    let half = Z_95 * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt() / (1.0 + z2 / n);
    ((centre - half).max(0.0), (centre + half).min(1.0))
}

fn basis(ctx: &Ctx, m: &Memory, decoding: Decoding, shots: usize, seed: u64) -> Result<Measured> {
    let out = memory::run_with(ctx, m, decoding, shots, seed)?;
    let (lo, hi) = wilson(out.failures, out.shots);
    Ok(Measured {
        shots: out.shots,
        failures: out.failures,
        per_round: out.per_round,
        interval: (
            memory::per_round(lo, m.rounds),
            memory::per_round(hi, m.rounds),
        ),
    })
}

fn either(z: f64, x: f64) -> f64 {
    1.0 - (1.0 - z) * (1.0 - x)
}

/// Simulate a distance-`distance` memory for `rounds` rounds at the device's
/// error rate, `shots` shots per basis, under uniform noise with the
/// unweighted decoder, and compare with `code`'s law.
///
/// The `X`-basis memory is seeded `seed + 1`.
///
/// # Errors
/// As [`compare_with`].
pub fn compare(
    ctx: &Ctx,
    code: SurfaceCode,
    device: Device,
    distance: u32,
    rounds: u32,
    shots: usize,
    seed: u64,
) -> Result<Comparison> {
    compare_with(
        ctx,
        code,
        device,
        distance,
        rounds,
        Refinement::uniform(shots, seed),
    )
}

/// Simulate a distance-`distance` memory for `rounds` rounds at the device's
/// error rate as `refinement` says, and compare with `code`'s law.
///
/// # Errors
/// [`QError::InvalidInput`] for zero shots, a device the law does not cover
/// (at or above threshold, or a distance the code does not admit), and as
/// `qemicore_sim::memory::run_with`.
pub fn compare_with(
    ctx: &Ctx,
    code: SurfaceCode,
    device: Device,
    distance: u32,
    rounds: u32,
    refinement: Refinement,
) -> Result<Comparison> {
    let Refinement {
        noise,
        decoding,
        shots,
        seed,
    } = refinement;
    if shots == 0 {
        return Err(invalid("shots", "at least one shot is required"));
    }
    code.validate().map_err(|m| invalid("code", m))?;
    let law = code.tile_cycle_error(device, distance).ok_or_else(|| {
        invalid(
            "distance",
            "the law does not apply: above threshold or an inadmissible distance",
        )
    })?;
    let noise = noise.at(device.error_rate);
    let spec = |basis| Memory {
        distance,
        rounds,
        basis,
        noise,
        injection: None,
    };
    let z = basis(ctx, &spec(Basis::Z), decoding, shots, seed)?;
    let x = basis(ctx, &spec(Basis::X), decoding, shots, seed.wrapping_add(1))?;
    let simulated = either(z.per_round, x.per_round);
    let interval = (
        either(z.interval.0, x.interval.0),
        either(z.interval.1, x.interval.1),
    );
    let decoder = match decoding {
        Decoding::Unweighted => "unweighted union-find decoding",
        Decoding::Weighted => "weighted union-find decoding (log-likelihood weights in tenths)",
        Decoding::Matching => {
            "exact minimum-weight perfect matching decoding (log-likelihood weights in millionths)"
        }
    };
    Ok(Comparison {
        distance,
        rounds,
        error_rate: device.error_rate,
        simulated,
        interval,
        law,
        ratio: simulated / law,
        model: format!(
            "simulated: rotated surface-code memory, d={distance}, {rounds} rounds, Z and X \
             bases, {shots} shots each, circuit-level noise at p={}: {}; Pauli-frame \
             sampling, {decoder}; per round (1-(1-2P)^(1/r))/2, bases combined as \
             1-(1-p_Z)(1-p_X); 95% Wilson intervals. law: {}",
            device.error_rate,
            noise.describe(),
            code.relations().tile_cycle_error
        ),
        z,
        x,
    })
}

/// A [`SurfaceCode`] whose law passes through the simulated per-cycle error
/// at two distances.
///
/// With `p_L(d) = A·(p/p_th)^((d+1)/2)` at `d₁ < d₂`, the ratio
/// `R = p_L(d₁)/p_L(d₂) = (p_th/p)^((d₂−d₁)/2)` gives
/// `p_th = p·R^(2/(d₂−d₁))` and then `A = p_L(d₁)·(p_th/p)^((d₁+1)/2)`.
/// The comparisons against the law of `start` are returned beside it.
///
/// # Errors
/// [`QError::InvalidInput`] when the distances are not ascending, admissible
/// and distinct; [`QError::Numeric`] when either simulation saw no failure
/// (no rate to fit), when the larger distance is not better (no threshold
/// below this device), or when the fitted constants fall outside `(0, 1]`;
/// and as [`compare`].
pub fn calibrate(
    ctx: &Ctx,
    start: SurfaceCode,
    device: Device,
    distances: [u32; 2],
    shots: usize,
    seed: u64,
) -> Result<(SurfaceCode, [Comparison; 2])> {
    calibrate_with(
        ctx,
        start,
        device,
        distances,
        Refinement::uniform(shots, seed),
    )
}

/// [`calibrate`] with the noise, decoder, shots and seed of `refinement`:
/// the two distances are simulated at seeds `seed` and `seed + 2`.
///
/// # Errors
/// As [`calibrate`].
pub fn calibrate_with(
    ctx: &Ctx,
    start: SurfaceCode,
    device: Device,
    distances: [u32; 2],
    refinement: Refinement,
) -> Result<(SurfaceCode, [Comparison; 2])> {
    let [d1, d2] = distances;
    if d1 >= d2 || !start.admissible_distance(d1) || !start.admissible_distance(d2) {
        return Err(invalid(
            "distances",
            "two ascending odd distances from 3 are required",
        ));
    }
    let low = compare_with(ctx, start, device, d1, d1, refinement)?;
    let high = compare_with(
        ctx,
        start,
        device,
        d2,
        d2,
        Refinement {
            seed: refinement.seed.wrapping_add(2),
            ..refinement
        },
    )?;
    if low.z.failures + low.x.failures == 0 || high.z.failures + high.x.failures == 0 {
        return Err(numeric(
            "a distance saw no logical failure, so there is no rate to fit; take more shots \
             or a noisier device",
        ));
    }
    let ratio = low.simulated / high.simulated;
    if ratio <= 1.0 {
        return Err(numeric(
            "the larger distance is not better: the simulated device is not below threshold",
        ));
    }
    let p = device.error_rate;
    let threshold = p * ratio.powf(2.0 / f64::from(d2 - d1));
    let prefactor = low.simulated * (threshold / p).powf(f64::from(d1 + 1) / 2.0);
    let fitted = SurfaceCode {
        threshold,
        prefactor,
    };
    fitted
        .validate()
        .map_err(|_| numeric("the fitted threshold or prefactor falls outside (0, 1]"))?;
    Ok((fitted, [low, high]))
}

fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("qec.simulated.{field}"),
        message: message.into(),
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "surface-code law calibration".into(),
        message: message.into(),
    }
}
