//! Parallel copies of the native serial recursive factory.
//!
//! Each Toffoli begins with four fresh T states, assigned in fixed round-robin
//! order to 1–4 independent factories. Each factory prepares its assigned states
//! serially; ready states wait until every factory finishes, then the Toffoli
//! consumes them. Preparation and computation do not overlap. This is an
//! explicit barrier schedule, not a pipelined or routed architecture.
//!
//! Recursive preparation times have a compound-geometric distribution. Their
//! first two moments give bounds on the expected barrier time: the largest lane
//! mean is a lower bound, and that mean plus the square root of the sum of lane
//! variances is an upper bound. Serial execution has its exact mean instead.
//! These are real-arithmetic model bounds, evaluated without outward rounding;
//! they are neither runtime quantiles nor certified hardware probabilities.

use super::{
    Settings, cycles_per_step, distances, fifteen_to_one, invalid, overflow, smallest_distance,
    tile_cycle_error, validate,
};
use crate::{Device, QecScheme};
use qemicore_common::{Result, ctx::Ctx, schema::result::DistillationLevelInfo};

/// Versioned independent-retry barrier schedule and moment-bound convention.
pub const METHOD: &str = "parallel-independent-retry-barrier/1";

pub use qemicore_common::schema::parallel_factory::{
    Estimate, ExpectedBounds, LevelProfile, Resources,
};

fn scaled(bounds: ExpectedBounds, scale: f64) -> Result<ExpectedBounds> {
    let result = ExpectedBounds {
        lower: bounds.lower * scale,
        upper: bounds.upper * scale,
    };
    if !result.lower.is_finite() || !result.upper.is_finite() {
        return Err(overflow());
    }
    Ok(result)
}

/// Estimate 1–4 independent recursive factories feeding a four-state barrier.
///
/// Each attempt at level l takes A=15 independent child preparations + 11
/// steps, then accepts with probability a_l. Thus `mu_l=E[A]/a_l` and
/// v_l=15*v_(l-1)/a_l+(1-a_l)*mu_l². Independent accepted-output errors and
/// preparation times follow the ideal fresh-input/retry assumptions, not a
/// noisy postselection model. Fixed assignments are `[4]`, `[2,2]`, `[2,1,1]` or
/// `[1,1,1,1]`. Each Toffoli waits for all four states before consuming any.
///
/// Search uses the upper expected tile-cycle count with the scheme's own
/// per-tile law, step length and admissible distances, which for the surface
/// code are the relations this model has always used. All data, factory and
/// storage tiles accrue modeled faults
/// for the whole duration. More than four factories would be idle under this
/// schedule and require a different, pipelined model. The ordinary serial
/// estimator and all workflow defaults remain unchanged.
///
/// # Errors
/// Refuses invalid controls, zero logical qubits, unsupported factory counts,
/// cancellation and count/nonfinite arithmetic. Infeasibility is an explicit
/// [`Estimate::Unavailable`], never fabricated resource counts.
pub fn estimate<S: QecScheme + Copy>(
    ctx: &Ctx,
    code: S,
    device: Device,
    logical_qubits: u64,
    toffolis: u64,
    settings: Settings,
    factories: u32,
) -> Result<Estimate> {
    ctx.check_cancelled()?;
    validate(code, device, logical_qubits, settings)?;
    if !(1..=4).contains(&factories) {
        return Err(invalid(
            "factories",
            "barrier schedule requires 1–4 factories",
        ));
    }
    let model = model(code, device, settings, factories)?;
    if !code.below_threshold(device) {
        return Ok(Estimate::Unavailable {
            reason: format!(
                "physical error is at or above the {} threshold",
                code.name()
            ),
            model,
        });
    }
    let mut profiles = Vec::new();
    for _ in 1..=settings.max_levels {
        ctx.check_cancelled()?;
        profiles.push(next_profile(
            ctx,
            profiles.last(),
            settings.injection_error,
            factories,
        )?);
        let request = Machine {
            code,
            device,
            logical_qubits,
            toffolis,
            settings,
            factories,
        };
        if let Some(resources) = fit(
            ctx,
            request,
            &profiles,
            distances(code, 0, settings.max_distance),
        )? {
            return Ok(Estimate::Estimated { resources, model });
        }
    }
    Ok(Estimate::Unavailable {
        reason:
            "no level/distance meets the modeled failure target using the expected-time upper bound"
                .into(),
        model,
    })
}

// Shared by legacy first-feasible and exhaustive searches. Keep the arithmetic
// order frozen: accepted-output reports and serial parity are bitwise contracts.
pub(super) fn next_profile(
    ctx: &Ctx,
    previous: Option<&LevelProfile>,
    injection_error: f64,
    factories: u32,
) -> Result<LevelProfile> {
    let (p, mut mean, mut variance, mut raw) =
        previous.map_or((injection_error, 0., 0., 1.), |a| {
            (
                a.protocol.output_error,
                a.protocol.expected_steps_per_output,
                a.variance_steps_per_output,
                a.protocol.expected_raw_states_per_output,
            )
        });
    let protocol = fifteen_to_one(ctx, p)?;
    mean = (15. * mean + 11.) / protocol.acceptance;
    variance = 15. * variance / protocol.acceptance + (1. - protocol.acceptance) * mean * mean;
    raw *= 15. / protocol.acceptance;
    if [mean, variance, raw]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.)
    {
        return Err(overflow());
    }
    let lower = f64::from(4_u32.div_ceil(factories)) * mean;
    // max centered lane time <= Euclidean norm; Jensen bounds its expectation.
    // Total serial work independently caps the upper expected barrier time.
    let upper = if factories == 1 {
        lower
    } else {
        (lower + (4. * variance).sqrt()).min(4. * mean)
    };
    Ok(LevelProfile {
        protocol: DistillationLevelInfo {
            input_error: p,
            acceptance: protocol.acceptance,
            output_error: protocol.output_error,
            expected_steps_per_output: mean,
            expected_raw_states_per_output: raw,
        },
        variance_steps_per_output: variance,
        four_state_steps: ExpectedBounds { lower, upper },
    })
}

#[derive(Clone, Copy)]
pub(super) struct Machine<S> {
    pub(super) code: S,
    pub(super) device: Device,
    pub(super) logical_qubits: u64,
    pub(super) toffolis: u64,
    pub(super) settings: Settings,
    pub(super) factories: u32,
}

pub(super) fn fit<S: QecScheme + Copy>(
    ctx: &Ctx,
    m: Machine<S>,
    profiles: &[LevelProfile],
    distances: impl Iterator<Item = u32>,
) -> Result<Option<Resources>> {
    let last = profiles.last().ok_or_else(overflow)?;
    let level = u32::try_from(profiles.len()).map_err(|_| overflow())?;
    let t_states = m.toffolis.checked_mul(4).ok_or_else(overflow)?;
    let factories = if t_states == 0 { 0 } else { m.factories };
    let data_tiles = m
        .logical_qubits
        .checked_add(u64::from(t_states != 0))
        .ok_or_else(overflow)?;
    let factory_tiles = 11 * u64::from(factories);
    let buffer_tiles = if t_states == 0 {
        0
    } else {
        15 * u64::from(factories) * u64::from(level - 1) + 4
    };
    let tiles = data_tiles
        .checked_add(factory_tiles + buffer_tiles)
        .ok_or_else(overflow)?;
    let preparation = if factories == 1 {
        // Preserve the serial estimator's operation order, including large N.
        let steps = t_states as f64 * last.protocol.expected_steps_per_output;
        ExpectedBounds {
            lower: steps,
            upper: steps,
        }
    } else {
        scaled(last.four_state_steps, m.toffolis as f64)?
    };
    let consumption = m.toffolis as f64 * f64::from(m.settings.toffoli_steps);
    let steps = ExpectedBounds {
        lower: preparation.lower + consumption,
        upper: preparation.upper + consumption,
    };
    let raw_states = t_states as f64 * last.protocol.expected_raw_states_per_output;
    if !steps.upper.is_finite() || !raw_states.is_finite() {
        return Err(overflow());
    }
    let state_failure = t_states as f64 * last.protocol.output_error;
    if state_failure > m.settings.target_failure {
        return Ok(None);
    }
    for distance in distances {
        ctx.check_cancelled()?;
        let per_step = cycles_per_step(m.code, distance)?;
        let cycles = scaled(steps, per_step)?;
        // No rate at this distance is a distance that cannot meet the target.
        let Some(per_cycle) = tile_cycle_error(m.code, m.device, distance)? else {
            continue;
        };
        let logical_failure = tiles as f64 * cycles.upper * per_cycle;
        if state_failure + logical_failure > m.settings.target_failure {
            continue;
        }
        let total_qubits = tiles
            .checked_mul(m.code.tile_qubits(distance).ok_or_else(overflow)?)
            .ok_or_else(overflow)?;
        return Ok(Some(Resources {
            factories,
            levels: if t_states == 0 { 0 } else { level },
            distance,
            t_states,
            data_tiles,
            factory_tiles,
            buffer_tiles,
            total_qubits,
            expected_seconds: scaled(cycles, m.device.cycle_seconds)?,
            expected_factory_seconds: scaled(
                scaled(preparation, per_step)?,
                m.device.cycle_seconds,
            )?,
            expected_code_cycles: cycles,
            expected_raw_states: raw_states,
            output_error: if t_states == 0 {
                0.
            } else {
                last.protocol.output_error
            },
            magic_state_failure_estimate: state_failure,
            logical_failure_upper_estimate: logical_failure,
            total_failure_upper_estimate: state_failure + logical_failure,
            target_failure: m.settings.target_failure,
            level_profiles: if t_states == 0 {
                Vec::new()
            } else {
                profiles.to_vec()
            },
        }));
    }
    Ok(None)
}

// As in the serial line: the code's clauses are the scheme's wording, the
// protocol's are fixed.
fn model<S: QecScheme + Copy>(
    code: S,
    device: Device,
    s: Settings,
    factories: u32,
) -> Result<String> {
    let law = code.relations();
    let floor = smallest_distance(code)?;
    Ok(format!(
        "{METHOD}: HEURISTIC physical scenario, not a compiled layout or hardware guarantee. \
        {factories} independent serial-recursive 11-tile/11-step factories; four states per Toffoli, \
        fixed round-robin assignment and a fresh four-state barrier per Toffoli; no preparation/computation overlap. \
        Independent raw Z errors p_in={}; exact ideal syndrome probabilities in f64. \
        mu_l=(15mu_previous+11)/a_l; v_l=15v_previous/a_l+(1-a_l)*mu_l^2. \
        Expected barrier time lies between ceil(4/f)*mu and min(4mu,ceil(4/f)*mu+sqrt(4v)); f=1 uses exact 4mu. \
        Bounds are real-arithmetic expectations evaluated without outward rounding, not runtime quantiles or deadlines. \
        Reserve 15 intermediate tiles per non-leaf level per factory, four ready-state tiles and one shared Toffoli ancilla. \
        Consumption={} {} steps per Toffoli. All tiles accrue faults during the upper expected duration. \
        {} per tile per code cycle; p={}, cycle={} s, {} qubits per tile. \
        Target={}, first feasible level 1..{}, smallest {} distance {floor}..{}. \
        Protocol/noise conventions: Litinski (2019), https://arxiv.org/abs/1808.02892; \
        four-T-state Toffoli: Jones (2013), https://arxiv.org/abs/1212.5069. Barrier schedule and moment bounds are Qemicore choices. \
        Excludes routing, injection infrastructure/latency, decoder/feedforward latency, leakage/correlated noise, \
        faulty-postselection changes, pipelining and automatic factory-count optimization. No energy-error certification.",
        s.injection_error,
        s.toffoli_steps,
        law.step,
        law.tile_cycle_error,
        device.error_rate,
        device.cycle_seconds,
        law.tile_qubits,
        s.target_failure,
        s.max_levels,
        law.distances,
        s.max_distance
    ))
}
