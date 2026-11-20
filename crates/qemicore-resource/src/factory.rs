//! Native, explicitly scheduled 15-to-1 magic-state factory scenario.
//!
//! This is not a lattice-surgery compiler or an optimal factory layout. One
//! 11-tile block is reused serially at every concatenation level. Intermediate
//! outputs occupy reserved storage tiles; computation and preparation do not
//! overlap. Rejections are included in the expected work, not hidden in a
//! leading-order throughput. Hardware error/latency predictions remain heuristic.
//! [`estimate_parallel`] adds a distinct independent-retry barrier scenario;
//! [`estimate`] and its workflow defaults remain the original serial model.
//!
//! # The code is a parameter; the protocol is not
//!
//! Every scenario here takes its code as a [`QecScheme`] and reads the code's
//! law only through it: the error of a tile per code cycle, the qubits in a
//! tile, the cycles one step lasts, which distances a search may visit, and
//! whether the device is below threshold. None of those is written into this
//! module or its children, so passing another scheme re-costs every scenario
//! under that scheme's law, timing and distance rule.
//!
//! The distillation protocol is not abstracted. Eleven tiles for eleven steps
//! per 15-to-1 block, fifteen stored outputs per non-leaf level, four states
//! and one ancilla per Toffoli are the surface-code layout of Litinski (2019)
//! and the Toffoli of Jones (2013), and they stay fixed whatever scheme is
//! passed. A code whose factory is not that block needs a different factory
//! model beside this one; [`cultivation`] is one, costed from its paper's
//! printed table, and a scheme without logical operations (a bivariate
//! bicycle memory) is refused by every scenario here.
//!
//! # What is held to a published table
//!
//! [`fifteen_to_one`] reproduces Litinski's exact ideal output error at
//! `p = 10⁻⁴` (3.501 × 10⁻¹¹, Quantum 3, 205 (2019), §1) and his acceptances
//! and 225-to-1 error (Quantum 3, 128 (2019), §§3.5, 4.1–4.2); [`estimate`]'s
//! level search makes his §4.1 choice of one level at `p = 10⁻⁴` and two at
//! `10⁻³`. The scenarios' totals have no published table — their schedules
//! are this crate's, with their own tile counts — and are not compared; the
//! per-tile law they read is held to Litinski's Table 2 through [`QecScheme`].
//! See `tests/published_tables.rs`.
//!
//! Sources: Litinski, Quantum 3, 128 (2019), §3.3 and Eq. (10),
//! <https://arxiv.org/abs/1808.02892>; Jones, PRA 87, 022328 (2013),
//! <https://arxiv.org/abs/1212.5069> (four T states and an ancilla per Toffoli).

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::result::{DistillationLevelInfo, FactoryInfo, FactoryResources},
};

use crate::qec::{Device, QecScheme};

/// Independent-retry parallel factories with a four-state consumption barrier.
pub mod parallel;

/// Exhaustive count/level/distance choices and space/time Pareto frontiers.
pub mod optimization;

/// Explicit lane-specific distances/levels with separately costed data storage.
pub mod heterogeneous;

pub mod cultivation;

/// Which magic-state source a job costs: the selector a job field names.
///
/// The serialized names are the stable spelling of a future
/// `resource.factory_model` field. Omission means
/// [`FactoryModelId::FifteenToOne`], the scenarios of this module, which are
/// every estimate's factory today. [`FactoryModelId::Cultivation`] is
/// [`cultivation::estimate`], which reports errors and attempts but no
/// physical qubits or time.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize,
)]
pub enum FactoryModelId {
    /// The 15-to-1 scenarios: [`estimate`] and its neighbours.
    #[default]
    #[serde(rename = "fifteen_to_one")]
    FifteenToOne,
    /// [`cultivation::estimate`].
    #[serde(rename = "cultivation")]
    Cultivation,
}

/// Cost 1–4 independent recursive factories feeding each Toffoli's four states.
///
/// Fixed round-robin assignments and a barrier before consumption give bounds
/// on expected preparation time from recursive retry moments. All reserved
/// tiles accrue modeled faults for the upper expected duration. There is no
/// preparation/computation overlap, automatic factory-count search, routing
/// or runtime-quantile guarantee. See [`parallel`] for the moment derivation.
/// Opt-in job controls call this API separately from unchanged serial estimates.
///
/// # Errors
/// Refuses invalid controls, factory counts outside 1–4, overflow and cancellation.
/// Valid but infeasible searches return [`parallel::Estimate::Unavailable`].
pub fn estimate_parallel<S: QecScheme + Copy>(
    ctx: &Ctx,
    code: S,
    device: Device,
    logical_qubits: u64,
    toffolis: u64,
    settings: Settings,
    factories: u32,
) -> Result<parallel::Estimate> {
    parallel::estimate(
        ctx,
        code,
        device,
        logical_qubits,
        toffolis,
        settings,
        factories,
    )
}

/// The largest distance any factory search visits, whatever the code.
///
/// A bound on the search, not a property of a code. It keeps every enumerated
/// family and every retained history finite and small, and it is far beyond
/// the distance any device below threshold by a useful margin needs. Which
/// distances at or under it exist is the scheme's
/// [`admissible_distance`](QecScheme::admissible_distance).
pub const MAX_DISTANCE: u32 = 255;

/// The distances a search visits in `lo..=hi`: those the scheme admits, ascending.
///
/// The one enumeration rule shared by the first-feasible, exhaustive and
/// heterogeneous searches, so no loop can step a window by a rule the scheme
/// did not give.
pub(crate) fn distances<S: QecScheme>(code: S, lo: u32, hi: u32) -> impl Iterator<Item = u32> {
    (lo..=hi).filter(move |&distance| code.admissible_distance(distance))
}

/// The smallest distance the scheme admits within [`MAX_DISTANCE`].
pub(crate) fn smallest_distance<S: QecScheme>(code: S) -> Result<u32> {
    distances(code, 0, MAX_DISTANCE)
        .next()
        .ok_or_else(|| invalid("code", "admits no distance within the search ceiling"))
}

/// A tile's error per code cycle, or `None` where the scheme's law does not
/// apply. A value that is not a finite nonnegative number is refused here,
/// once, because a NaN would pass every `>` comparison against a target.
pub(crate) fn tile_cycle_error<S: QecScheme + Copy>(
    code: S,
    device: Device,
    distance: u32,
) -> Result<Option<f64>> {
    match code.tile_cycle_error(device, distance) {
        Some(rate) if !rate.is_finite() || rate < 0.0 => Err(scheme(
            "per-cycle tile error is not a finite nonnegative number",
        )),
        rate => Ok(rate),
    }
}

/// Code cycles per logical step, refused unless positive and finite.
pub(crate) fn cycles_per_step<S: QecScheme + Copy>(code: S, distance: u32) -> Result<f64> {
    let cycles = code.cycles_per_step(distance);
    if !cycles.is_finite() || cycles <= 0.0 {
        return Err(scheme("cycles per step is not positive and finite"));
    }
    Ok(cycles)
}

/// Bounds and noise assumptions for the serial factory scenario.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Independent input Z-error probability, distinct from physical gate noise.
    pub injection_error: f64,
    /// Total modeled failure target, not a certified hardware guarantee.
    pub target_failure: f64,
    /// Search levels 1 through this value (supported range 1–8).
    pub max_levels: u32,
    /// Largest allowed code distance: one the scheme admits, at most
    /// [`MAX_DISTANCE`] (odd, 3–255, for the surface code).
    pub max_distance: u32,
    /// Serial consumption/Clifford time per Toffoli, in logical steps of
    /// [`QecScheme::cycles_per_step`] cycles (d-cycle steps for the surface
    /// code). A scheduling assumption, not a compiled circuit depth.
    pub toffoli_steps: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            injection_error: 1e-3,
            target_failure: 0.01,
            max_levels: 3,
            max_distance: 255,
            toffoli_steps: 1,
        }
    }
}

/// Exact ideal-protocol probabilities for independent Z errors, evaluated in f64.
#[derive(Debug, Clone, Copy)]
pub struct Distillation {
    /// Probability that the four X checks accept.
    pub acceptance: f64,
    /// Logical error conditional on acceptance.
    pub output_error: f64,
}

/// Evaluate the punctured Reed–Muller protocol without a small-p approximation.
/// The four check columns are the nonzero four-bit labels; logical X is all ones.
/// A 16-syndrome/two-parity dynamic program sums positive pattern probabilities.
/// This avoids cancellation in the closed-form numerator near p=0.
///
/// # Errors
/// Refuses nonfinite p or p outside [0, 1/2], and honors cancellation.
pub fn fifteen_to_one(ctx: &Ctx, p: f64) -> Result<Distillation> {
    ctx.check_cancelled()?;
    if !p.is_finite() || !(0.0..=0.5).contains(&p) {
        return Err(invalid("injection_error", "must be finite and in [0, 0.5]"));
    }
    let mut state = [[0.0; 2]; 16];
    state[0][0] = 1.0;
    for column in 1..16 {
        ctx.check_cancelled()?;
        let mut next = [[0.0; 2]; 16];
        for syndrome in 0..16 {
            for parity in 0..2 {
                next[syndrome][parity] =
                    state[syndrome][parity] * (1.0 - p) + state[syndrome ^ column][parity ^ 1] * p;
            }
        }
        state = next;
    }
    let acceptance = state[0][0] + state[0][1];
    Ok(Distillation {
        acceptance,
        output_error: state[0][1] / acceptance,
    })
}

/// Cost one serial, reusable factory and its data/storage registers.
///
/// At level l, expected preparation steps satisfy t_l=(15 t_(l-1)+11)/a_l,
/// t_0=0; raw-input consumption satisfies r_l=15 r_(l-1)/a_l, r_0=1.
/// This models whole-batch rejection and fresh independent children on retries.
/// Reserve 15 storage tiles per non-leaf level plus four Toffoli input tiles,
/// eleven factory tiles and one extra Toffoli ancilla. Raw injection is assumed
/// available on demand at zero additional latency/footprint.
///
/// Choose the first feasible level and the smallest distance the scheme admits
/// (the smallest odd distance, for the surface code), not an optimized
/// space-time layout. All reserved tiles are charged for the entire expected
/// duration, including waits. The scheme's error is per tile per *code cycle*
/// (Litinski's Eq. (10) for the surface code), unlike the legacy data-only
/// operation-count estimate. Add this modeled
/// circuit-fault contribution to N_T times the ideal distillation output error.
/// The noise law, treatment of faulty postselection and runtime are heuristic;
/// no rejection-tail deadline, routing or full hardware guarantee is supplied.
///
/// The tile counts above are the 15-to-1 protocol's and do not vary with `code`.
///
/// # Errors
/// Refuses invalid controls, zero logical qubits, count/float overflow and
/// cancellation. A valid but infeasible search returns `FactoryInfo::Unavailable`.
pub fn estimate<S: QecScheme + Copy>(
    ctx: &Ctx,
    code: S,
    device: Device,
    logical_qubits: u64,
    toffolis: u64,
    settings: Settings,
) -> Result<FactoryInfo> {
    ctx.check_cancelled()?;
    validate(code, device, logical_qubits, settings)?;
    let model = model(code, device, settings)?;
    if !code.below_threshold(device) {
        return Ok(FactoryInfo::Unavailable {
            reason: format!(
                "physical error is at or above the {} threshold",
                code.name()
            ),
            model,
        });
    }
    let mut levels = Vec::new();
    let mut p = settings.injection_error;
    let mut steps = 0.0;
    let mut raw = 1.0;
    for _ in 1..=settings.max_levels {
        ctx.check_cancelled()?;
        let distilled = fifteen_to_one(ctx, p)?;
        steps = (15.0 * steps + 11.0) / distilled.acceptance;
        raw *= 15.0 / distilled.acceptance;
        levels.push(DistillationLevelInfo {
            input_error: p,
            acceptance: distilled.acceptance,
            output_error: distilled.output_error,
            expected_steps_per_output: steps,
            expected_raw_states_per_output: raw,
        });
        p = distilled.output_error;
        if let Some(resources) = fit_distance(
            ctx,
            code,
            device,
            logical_qubits,
            toffolis,
            settings,
            &levels,
        )? {
            return Ok(FactoryInfo::Estimated { resources, model });
        }
    }
    Ok(FactoryInfo::Unavailable {
        reason:
            "no level/distance within the stated search limits meets the modeled failure target"
                .into(),
        model,
    })
}

#[expect(
    clippy::cast_precision_loss,
    reason = "physical cost estimates use f64 counts"
)]
fn fit_distance<S: QecScheme + Copy>(
    ctx: &Ctx,
    code: S,
    device: Device,
    logical_qubits: u64,
    toffolis: u64,
    settings: Settings,
    levels: &[DistillationLevelInfo],
) -> Result<Option<FactoryResources>> {
    let Some(last) = levels.last() else {
        return Ok(None);
    };
    let level = u32::try_from(levels.len()).map_err(|_| overflow())?;
    let t_states = toffolis.checked_mul(4).ok_or_else(overflow)?;
    let buffers = if t_states == 0 {
        0
    } else {
        15 * u64::from(level - 1) + 4
    };
    let factory_tiles = if t_states == 0 { 0 } else { 11 };
    let data_tiles = logical_qubits
        .checked_add(u64::from(t_states != 0))
        .ok_or_else(overflow)?;
    let tiles = data_tiles
        .checked_add(buffers + factory_tiles)
        .ok_or_else(overflow)?;
    let factory_steps = t_states as f64 * last.expected_steps_per_output;
    let all_steps = factory_steps + toffolis as f64 * f64::from(settings.toffoli_steps);
    let state_failure = t_states as f64 * last.output_error;
    if state_failure > settings.target_failure {
        return Ok(None);
    }
    for distance in distances(code, 0, settings.max_distance) {
        ctx.check_cancelled()?;
        let per_step = cycles_per_step(code, distance)?;
        let cycles = all_steps * per_step;
        // No rate at this distance is a distance that cannot meet the target.
        let Some(per_cycle) = tile_cycle_error(code, device, distance)? else {
            continue;
        };
        let logical_failure = tiles as f64 * cycles * per_cycle;
        if state_failure + logical_failure > settings.target_failure {
            continue;
        }
        let per_tile = code.tile_qubits(distance).ok_or_else(overflow)?;
        let total_qubits = tiles.checked_mul(per_tile).ok_or_else(overflow)?;
        let seconds = cycles * device.cycle_seconds;
        let raw_states = t_states as f64 * last.expected_raw_states_per_output;
        if !seconds.is_finite() || !raw_states.is_finite() || !cycles.is_finite() {
            return Err(overflow());
        }
        return Ok(Some(FactoryResources {
            levels: if t_states == 0 { 0 } else { level },
            distance,
            t_states,
            data_tiles,
            factory_tiles,
            buffer_tiles: buffers,
            data_qubits: data_tiles * per_tile,
            factory_qubits: factory_tiles * per_tile,
            buffer_qubits: buffers * per_tile,
            total_qubits,
            expected_seconds: seconds,
            expected_factory_seconds: factory_steps * per_step * device.cycle_seconds,
            expected_code_cycles: cycles,
            expected_raw_states: raw_states,
            output_error: if t_states == 0 {
                0.0
            } else {
                last.output_error
            },
            magic_state_failure_estimate: state_failure,
            logical_failure_estimate: logical_failure,
            total_failure_estimate: state_failure + logical_failure,
            target_failure: settings.target_failure,
            level_profiles: if t_states == 0 {
                Vec::new()
            } else {
                levels.to_vec()
            },
        }));
    }
    Ok(None)
}

fn validate<S: QecScheme + Copy>(code: S, device: Device, qubits: u64, s: Settings) -> Result<()> {
    if qubits == 0 {
        return Err(invalid("logical_qubits", "must be positive"));
    }
    code.validate()
        .map_err(|message| invalid("code", message))?;
    // A memory-only code has no lattice surgery to consume a state with and
    // no logical step to schedule; refused before any relation is read.
    code.logical_operations()
        .map_err(|reason| QError::Unsupported {
            what: format!(
                "a magic-state factory scenario under the {} scheme",
                code.name()
            ),
            hint: Some(reason.into()),
        })?;
    let floor = smallest_distance(code)?;
    if !device.error_rate.is_finite()
        || !(0.0..=1.0).contains(&device.error_rate)
        || !device.cycle_seconds.is_finite()
        || device.cycle_seconds <= 0.0
    {
        return Err(invalid(
            "device",
            "requires finite probability and positive finite cycle time",
        ));
    }
    if !s.injection_error.is_finite()
        || !(0.0..=0.5).contains(&s.injection_error)
        || !s.target_failure.is_finite()
        || s.target_failure <= 0.0
        || s.target_failure >= 1.0
    {
        return Err(invalid(
            "probabilities",
            "requires input error in [0, 0.5] and failure target in (0, 1)",
        ));
    }
    // The ceiling is itself a distance the search may select, so it has to be
    // one the scheme admits; the bound above it is this module's, not a code's.
    if !(1..=8).contains(&s.max_levels)
        || s.max_distance > MAX_DISTANCE
        || !code.admissible_distance(s.max_distance)
        || s.toffoli_steps == 0
    {
        return Err(invalid(
            "limits",
            &format!(
                "requires 1–8 levels, {} distance {floor}–{MAX_DISTANCE}, and positive Toffoli steps",
                code.relations().distances
            ),
        ));
    }
    Ok(())
}

fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("factory.{field}"),
        message: message.into(),
    }
}

fn overflow() -> QError {
    QError::Numeric {
        operation: "magic-state factory estimate".into(),
        message: "count or floating-point overflow".into(),
    }
}

/// A scheme that answered outside its own contract; never a silent bad cost.
fn scheme(message: &str) -> QError {
    QError::Numeric {
        operation: "magic-state factory estimate".into(),
        message: format!("the code scheme's {message}"),
    }
}

// Every clause about the code is the scheme's own wording; the clauses about
// the 15-to-1 block and the Toffoli are fixed, because the protocol is.
fn model<S: QecScheme + Copy>(code: S, device: Device, s: Settings) -> Result<String> {
    let law = code.relations();
    let floor = smallest_distance(code)?;
    Ok(format!(
        "serial-15-to-1/1: HEURISTIC physical scenario, not a compiled layout or hardware guarantee. \
        Jones (2013), https://arxiv.org/abs/1212.5069: four T states and one extra ancilla per Toffoli. \
        Litinski (2019), https://arxiv.org/abs/1808.02892, section 3.3: one reusable 11-tile, 11-step 15-to-1 block. \
        Independent input Z errors p_in={}; exact ideal syndrome probabilities in f64. \
        Serial recursive batches, full-batch retries: t_l=(15t_previous+11)/acceptance, r_l=15r_previous/acceptance. \
        Reserve 15 storage tiles per non-leaf level plus four T-input tiles; no preparation/computation overlap. \
        Raw injection has zero extra latency/footprint. Consumption is an assumed {} {} steps per Toffoli, not T-depth. \
        {}: {} per tile per code cycle, p={}, cycle={} s; {} physical qubits per tile. \
        Charge all tiles for the full expected runtime. Modeled failure=N_T*p_out+tiles*expected_cycles*p_L; target={}. \
        First feasible level 1..{}, smallest {} d {floor}..{}; not space-time optimized. \
        Excludes routing/interconnect, raw injection infrastructure, decoder/feedforward latency, leakage/correlated noise, \
        fault-conditioned rejection changes and rejection-tail deadlines. Runtime is an expectation; arithmetic is not outward-rounded. \
        This probability is not an energy error and is not added to the quantum-energy budget.",
        s.injection_error,
        s.toffoli_steps,
        law.step,
        law.source,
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
