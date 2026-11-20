//! Explicit heterogeneous independent-retry barriers, not a routed machine.
//!
//! Each lane reuses one block at one distance throughout its recursive levels.
//! Data, the shared consumption ancilla and four ready states use the data
//! distance. Transfers/code conversion are unmodeled, NOT established free.
//! All reserved tiles accrue their own distance-specific fault rate during the
//! entire upper expected duration. No preparation overlaps consumption.
//!
//! The code is a [`QecScheme`]: each lane's tile error, tile size and step
//! length are read from it at that lane's distance, and a lane or data
//! distance the scheme does not admit is refused. The lane's tile count is the
//! 15-to-1 protocol's and does not vary with the scheme.

use super::{Settings, cycles_per_step, invalid, overflow, parallel, tile_cycle_error, validate};
use crate::{Device, QecScheme, SurfaceCode};
use parallel::{ExpectedBounds, LevelProfile};
use qemicore_common::{Result, ctx::Ctx};

/// Complete bounded searches over unlabelled lane layouts and data distances.
pub mod optimization;

pub use qemicore_common::schema::heterogeneous_factory::{Lane, LaneResources, Resources};

/// Borrowed explicit machine; all lane states must sum to exactly four.
#[derive(Debug, Clone, Copy)]
pub struct Request<'a, S = SurfaceCode> {
    /// The code's law, timing and distance rule; the surface code by default.
    pub code: S,
    /// Physical error and syndrome-extraction cycle duration.
    pub device: Device,
    /// Positive data-register count, excluding the consumption ancilla.
    pub logical_qubits: u64,
    /// Four-state consumptions; may be zero.
    pub toffolis: u64,
    /// Injection, failure target, validation ceilings and consumption steps.
    pub model: Settings,
    /// Admissible distance (odd, for the surface code) for data, shared
    /// ancilla and ready-state storage.
    pub data_distance: u32,
    /// One through four lanes. Order is canonicalized, not optimized.
    pub lanes: &'a [Lane],
}

/// Owned, complete controls, including requested lanes on unavailable/zero work.
#[derive(Debug, Clone, PartialEq)]
pub struct Controls<S = SurfaceCode> {
    /// The code's law; the surface code by default.
    pub code: S,
    /// Device assumptions.
    pub device: Device,
    /// Logical data registers.
    pub logical_qubits: u64,
    /// Actual workload.
    pub toffolis: u64,
    /// Explicit model controls; ceilings never trigger an implicit search.
    pub model: Settings,
    /// Data/ready-state distance.
    pub data_distance: u32,
    /// Increasing (distance, levels, states) order, duplicates preserved.
    pub lanes: Vec<Lane>,
}

/// Explicit outcome; above-threshold noise does not fabricate physical counts.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// Complete scenario, retaining costs even if its target is missed.
    Evaluated(Resources),
    /// The requested device is outside the below-threshold model domain.
    AboveThreshold,
}

/// Immutable report whose complete storage remains charged until drop.
#[derive(Debug)]
pub struct Evaluation<S = SurfaceCode> {
    controls: Controls<S>,
    outcome: Outcome,
    _storage: Ctx,
}

impl<S> Evaluation<S> {
    /// All actual controls; caller-created clones need separate admission.
    #[must_use]
    pub fn controls(&self) -> &Controls<S> {
        &self.controls
    }
    /// Full outcome; no recomputation or hidden level/distance search.
    #[must_use]
    pub fn outcome(&self) -> &Outcome {
        &self.outcome
    }
}

fn check<S: QecScheme + Copy>(r: Request<'_, S>) -> Result<()> {
    validate(r.code, r.device, r.logical_qubits, r.model)?;
    let distance = |d: u32| d <= r.model.max_distance && r.code.admissible_distance(d);
    if !distance(r.data_distance)
        || !(1..=4).contains(&r.lanes.len())
        || r.lanes.iter().any(|l| {
            !distance(l.distance)
                || !(1..=r.model.max_levels).contains(&l.levels)
                || !(1..=4).contains(&l.states)
        })
    {
        return Err(invalid(
            "heterogeneous",
            &format!(
                "requires {} distances within ceilings and 1–4 valid lanes",
                r.code.relations().distances
            ),
        ));
    }
    if r.lanes.iter().map(|l| l.states).sum::<u32>() != 4 {
        return Err(invalid(
            "heterogeneous",
            "lane assignments must sum to four states",
        ));
    }
    Ok(())
}

/// Parent-funded retained controls, reports, complete profiles and bounded scratch.
/// # Errors
/// Refuses invalid workload, model, lane assignments and distances, even at zero work.
pub fn workspace_bytes<S: QecScheme + Copy>(r: Request<'_, S>) -> Result<u64> {
    check(r)?;
    let levels: u64 = r.lanes.iter().map(|l| u64::from(l.levels)).sum();
    Ok(4096
        + r.lanes.len() as u64 * (size_of::<Lane>() + size_of::<LaneResources>()) as u64
        + levels * size_of::<LevelProfile>() as u64)
}

/// Evaluate the declared heterogeneous barrier without searching or routing it.
/// # Errors
/// Refuses malformed controls, short/occupied memory, cancellation, integer
/// overflow and nonfinite arithmetic; no partial scientific report is returned.
pub fn estimate<S: QecScheme + Copy>(ctx: &Ctx, r: Request<'_, S>) -> Result<Evaluation<S>> {
    ctx.check_cancelled()?;
    let storage = ctx.reserve_memory(workspace_bytes(r)?)?;
    let mut controls = Controls {
        code: r.code,
        device: r.device,
        logical_qubits: r.logical_qubits,
        toffolis: r.toffolis,
        model: r.model,
        data_distance: r.data_distance,
        lanes: r.lanes.to_vec(),
    };
    controls
        .lanes
        .sort_unstable_by_key(|l| (l.distance, l.levels, l.states));
    let outcome = if r.code.below_threshold(r.device) {
        Outcome::Evaluated(evaluate(ctx, &controls)?)
    } else {
        Outcome::AboveThreshold
    };
    ctx.child("heterogeneous-factory-publish")
        .progress(None, None, None);
    ctx.check_cancelled()?;
    Ok(Evaluation {
        controls,
        outcome,
        _storage: storage,
    })
}

fn qubits<S: QecScheme + Copy>(code: S, tiles: u64, distance: u32) -> Result<u64> {
    tiles
        .checked_mul(code.tile_qubits(distance).ok_or_else(overflow)?)
        .ok_or_else(overflow)
}

// An explicit machine has no other distance to fall back on, so a distance at
// which the scheme states no rate is refused; it is never costed as fault-free.
fn rate<S: QecScheme + Copy>(c: &Controls<S>, distance: u32) -> Result<f64> {
    tile_cycle_error(c.code, c.device, distance)?.ok_or_else(|| {
        invalid(
            "heterogeneous",
            "the code scheme states no per-cycle tile error at a requested distance",
        )
    })
}

fn finite(values: &[f64]) -> Result<()> {
    if values.iter().any(|x| !x.is_finite() || *x < 0.) {
        Err(overflow())
    } else {
        Ok(())
    }
}

fn lane_resources<S: QecScheme + Copy>(
    ctx: &Ctx,
    c: &Controls<S>,
    lane: Lane,
) -> Result<LaneResources> {
    let mut profiles = Vec::with_capacity(lane.levels as usize);
    for level in 0..lane.levels {
        ctx.child("heterogeneous-factory-level")
            .progress(Some(u64::from(level)), None, None);
        ctx.check_cancelled()?;
        profiles.push(parallel::next_profile(
            ctx,
            profiles.last(),
            c.model.injection_error,
            1,
        )?);
    }
    let last = profiles.last().ok_or_else(overflow)?;
    let n = f64::from(lane.states);
    // Cycles per step at this lane's distance: steps become cycles here, so
    // lanes at different distances are compared in one unit.
    let d = cycles_per_step(c.code, lane.distance)?;
    let mean = n * d * last.protocol.expected_steps_per_output;
    let var = n * d * d * last.variance_steps_per_output;
    let states = c
        .toffolis
        .checked_mul(u64::from(lane.states))
        .ok_or_else(overflow)?;
    let expected_raw_states = states as f64 * last.protocol.expected_raw_states_per_output;
    let magic_state_failure_estimate = states as f64 * last.protocol.output_error;
    let tiles = 11 + 15 * u64::from(lane.levels - 1);
    Ok(LaneResources {
        lane,
        profiles,
        tiles,
        qubits: qubits(c.code, tiles, lane.distance)?,
        mean_cycles_per_barrier: mean,
        variance_cycles_per_barrier: var,
        t_states: states,
        expected_raw_states,
        magic_state_failure_estimate,
        logical_failure_upper_estimate: 0.,
    })
}

fn evaluate<S: QecScheme + Copy>(ctx: &Ctx, c: &Controls<S>) -> Result<Resources> {
    let t_states = c.toffolis.checked_mul(4).ok_or_else(overflow)?;
    let data_tiles = c
        .logical_qubits
        .checked_add(u64::from(t_states != 0))
        .ok_or_else(overflow)?;
    let ready_tiles = if t_states == 0 { 0 } else { 4 };
    let data_and_ready = data_tiles.checked_add(ready_tiles).ok_or_else(overflow)?;
    let data_and_ready_qubits = qubits(c.code, data_and_ready, c.data_distance)?;
    let mut total_qubits = data_and_ready_qubits;
    let mut lanes = Vec::with_capacity(if t_states == 0 { 0 } else { c.lanes.len() });
    let (mut lower, mut total_mean, mut variance) = (0_f64, 0., 0.);
    let (mut raw, mut state_failure) = (0., 0.);
    if t_states != 0 {
        for &lane in &c.lanes {
            let report = lane_resources(ctx, c, lane)?;
            lower = lower.max(report.mean_cycles_per_barrier);
            total_mean += report.mean_cycles_per_barrier;
            variance += report.variance_cycles_per_barrier;
            raw += report.expected_raw_states;
            state_failure += report.magic_state_failure_estimate;
            total_qubits = total_qubits
                .checked_add(report.qubits)
                .ok_or_else(overflow)?;
            lanes.push(report);
        }
    }
    finite(&[lower, total_mean, variance, raw, state_failure])?;
    let upper = if lanes.len() <= 1 {
        lower
    } else {
        total_mean.min(lower + variance.sqrt())
    };
    let expected_factory_cycles = ExpectedBounds {
        lower: lower * c.toffolis as f64,
        upper: upper * c.toffolis as f64,
    };
    let consumption = c.toffolis as f64
        * f64::from(c.model.toffoli_steps)
        * cycles_per_step(c.code, c.data_distance)?;
    let expected_code_cycles = ExpectedBounds {
        lower: expected_factory_cycles.lower + consumption,
        upper: expected_factory_cycles.upper + consumption,
    };
    let expected_seconds = ExpectedBounds {
        lower: expected_code_cycles.lower * c.device.cycle_seconds,
        upper: expected_code_cycles.upper * c.device.cycle_seconds,
    };
    let duration = expected_code_cycles.upper;
    let data_failure = data_and_ready as f64 * duration * rate(c, c.data_distance)?;
    let mut logical_failure = data_failure;
    for lane in &mut lanes {
        ctx.check_cancelled()?;
        lane.logical_failure_upper_estimate =
            lane.tiles as f64 * duration * rate(c, lane.lane.distance)?;
        logical_failure += lane.logical_failure_upper_estimate;
    }
    let total_failure = state_failure + logical_failure;
    finite(&[
        expected_seconds.lower,
        expected_seconds.upper,
        duration,
        data_failure,
        total_failure,
    ])?;
    Ok(Resources {
        data_tiles,
        ready_tiles,
        data_and_ready_qubits,
        lanes,
        total_qubits,
        t_states,
        expected_raw_states: raw,
        expected_factory_cycles,
        expected_code_cycles,
        expected_seconds,
        data_logical_failure_upper_estimate: data_failure,
        magic_state_failure_estimate: state_failure,
        logical_failure_upper_estimate: logical_failure,
        total_failure_upper_estimate: total_failure,
        meets_target: total_failure <= c.model.target_failure,
    })
}
