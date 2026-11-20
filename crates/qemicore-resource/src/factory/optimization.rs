//! Exhaustive space/time choices within the existing independent-retry barrier
//! family. Not a routed layout, heterogeneous-distance model or hardware bound.
use super::{Settings, distances, invalid, parallel, validate};
use crate::{Device, QecScheme, SurfaceCode};
use qemicore_common::{Result, ctx::Ctx};

mod search;

pub mod record;

/// Versioned exhaustive native barrier-family policy.
pub const METHOD: &str = "exhaustive-barrier-factory-space-time/1";
/// Scope of every candidate, cap, objective and reported frontier.
///
/// The text of the typed record and of the job capability, both of which are
/// surface-code only, so it says "odd". A [`Selection`] under another scheme
/// visits that scheme's admissible distances and carries no copy of this text.
pub const CONVENTION: &str = "Optimize the existing independent-retry four-state barrier model over every declared factory count, concatenation level and odd common distance. Physical qubits are exact integers; runtime is an upper bound on a model expectation in ordinary f64, not a deadline or quantile. Failure targets and qubit/time caps apply before selection. Ties minimize the other objective, then requested factory count, level and distance. The Pareto frontier contains the first representative of each nondominated feasible qubit/time pair. No pipelining, heterogeneous distances, routing, decoder latency, hardware accuracy, energy-error or outward-rounding certification; no external runtime.";

/// Primary objective; the other quantity is the first tie-breaker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Objective {
    /// Minimize exact total physical qubits, then upper expected seconds.
    Qubits,
    /// Minimize upper expected seconds, then exact total physical qubits.
    ExpectedSeconds,
}

/// Explicit finite family and optional feasibility caps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Search {
    /// Inclusive independent-factory window within 1–4.
    pub factories: [u32; 2],
    /// Inclusive concatenation-level window within the model's 1–8 ceiling.
    pub levels: [u32; 2],
    /// Inclusive common-distance endpoints, both admitted by the scheme and
    /// within the model's ceiling (odd, 3–255, for the surface code).
    pub distances: [u32; 2],
    /// Primary cost objective.
    pub objective: Objective,
    /// Optional physical-qubit ceiling; zero is a meaningful empty budget.
    pub max_qubits: Option<u64>,
    /// Optional nonnegative upper-expectation cap in seconds, not a deadline.
    pub max_expected_seconds: Option<f64>,
}

// The default window is the surface code's whole range. Under a scheme that
// does not admit either endpoint it is refused, not silently narrowed.
impl Default for Search {
    fn default() -> Self {
        Self {
            factories: [1, 4],
            levels: [1, 3],
            distances: [3, 255],
            objective: Objective::Qubits,
            max_qubits: None,
            max_expected_seconds: None,
        }
    }
}

/// Actual logical workload, noise/schedule assumptions and bounded family.
///
/// Generic over the code so every candidate is costed through the scheme's
/// law; `Request` written without a parameter is the surface-code request it
/// has always been.
#[derive(Debug, Clone, Copy)]
pub struct Request<S = SurfaceCode> {
    /// The code's law, timing and distance rule; the surface code by default.
    pub code: S,
    /// Device noise and syndrome-extraction cycle time.
    pub device: Device,
    /// Positive logical data-register count.
    pub logical_qubits: u64,
    /// Number of four-state Toffoli consumptions; may be zero.
    pub toffolis: u64,
    /// Injection, target failure, native limits and consumption assumptions.
    pub model: Settings,
    /// Enumerated family, objective and optional caps.
    pub search: Search,
}

/// Complete disposition of one declared machine, never fabricated costs.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// Meets the native modeled failure target and both optional caps.
    Feasible(parallel::Resources),
    /// Meets the failure target, but fails one or both explicit resource caps.
    Limited {
        /// Actual native resources, retained despite the resource-cap failure.
        resources: parallel::Resources,
        /// True if physical qubits exceed the requested cap.
        qubits: bool,
        /// True if the upper expected time exceeds the requested cap.
        expected_time: bool,
    },
    /// Native noise law is outside its below-threshold domain.
    AboveThreshold,
    /// Does not meet the modeled failure target at this level/distance.
    FailureTarget,
}

impl Outcome {
    /// Borrow physical counts when the native failure target is satisfied.
    #[must_use]
    pub fn resources(&self) -> Option<&parallel::Resources> {
        match self {
            Self::Feasible(r) | Self::Limited { resources: r, .. } => Some(r),
            Self::AboveThreshold | Self::FailureTarget => None,
        }
    }
}

/// Candidate parameters are requested values, including for zero-work machines
/// whose actual active factory/level counts are zero.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// Requested independent factories.
    pub factories: u32,
    /// Requested concatenation level.
    pub level: u32,
    /// Requested common code distance, one the scheme admits.
    pub distance: u32,
    /// Native feasibility and complete available resource report.
    pub outcome: Outcome,
}

/// Immutable complete search with exact parent-funded ownership through drop.
/// Copies made by a caller need their own admission.
#[derive(Debug)]
pub struct Selection<S = SurfaceCode> {
    request: Request<S>,
    candidates: Vec<Candidate>,
    frontier: Vec<usize>,
    selected: Option<usize>,
    _storage: Ctx,
}

impl<S: Copy> Selection<S> {
    /// Controls that actually produced this history.
    #[must_use]
    pub fn request(&self) -> Request<S> {
        self.request
    }
    /// Complete count-major, then level-major, then distance-major history.
    #[must_use]
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }
    /// Nondominated feasible representatives, in candidate order.
    #[must_use]
    pub fn frontier(&self) -> &[usize] {
        &self.frontier
    }
    /// Minimum feasible objective; absent when no declared machine is feasible.
    #[must_use]
    pub fn selected_index(&self) -> Option<usize> {
        self.selected
    }
    /// Borrow the actual selected candidate; no machine is recomputed on access.
    #[must_use]
    pub fn selected(&self) -> Option<&Candidate> {
        self.selected.map(|i| &self.candidates[i])
    }
}

fn count<S: QecScheme + Copy>(r: Request<S>) -> Result<usize> {
    validate(r.code, r.device, r.logical_qubits, r.model)?;
    let s = r.search;
    if s.factories[0] < 1
        || s.factories[1] > 4
        || s.factories[0] > s.factories[1]
        || s.levels[0] < 1
        || s.levels[1] > r.model.max_levels
        || s.levels[0] > s.levels[1]
        || s.distances[1] > r.model.max_distance
        || s.distances[0] > s.distances[1]
        || s.distances.iter().any(|&d| !r.code.admissible_distance(d))
        || s.max_expected_seconds
            .is_some_and(|t| !t.is_finite() || t < 0.)
    {
        return Err(invalid(
            "optimization",
            "invalid windows, model ceilings or expected-time cap",
        ));
    }
    // The scheme's own enumeration, counted, so the admitted history and the
    // one `search::enumerate` builds cannot differ in length.
    Ok(
        ((s.factories[1] - s.factories[0] + 1) * (s.levels[1] - s.levels[0] + 1)) as usize
            * distances(r.code, s.distances[0], s.distances[1]).count(),
    )
}

/// Complete history/frontier and scratch peak; even small owners remain charged.
/// # Errors
/// Refuses invalid workload, noise, model limits, search windows and time caps.
pub fn workspace_bytes<S: QecScheme + Copy>(request: Request<S>) -> Result<u64> {
    let n = count(request)? as u64;
    let profiles =
        u64::from(request.search.levels[1]) * std::mem::size_of::<parallel::LevelProfile>() as u64;
    Ok(n * (std::mem::size_of::<Candidate>() as u64
        + profiles
        + std::mem::size_of::<usize>() as u64)
        + 2 * profiles
        + 4096)
}

/// Enumerate every declared machine and retain the true feasible union minimum.
/// The Pareto frontier spans qubits and upper expected time after optional caps.
/// # Errors
/// Refuses malformed inputs, short/occupied memory, cancellation and native
/// arithmetic failures. Errors discard all partial candidates and selected costs.
pub fn select<S: QecScheme + Copy>(ctx: &Ctx, request: Request<S>) -> Result<Selection<S>> {
    ctx.check_cancelled()?;
    let bytes = workspace_bytes(request)?;
    let storage = ctx.reserve_memory(bytes)?;
    let candidates = search::enumerate(ctx, request, count(request)?)?;
    let (selected, frontier) = search::choose(ctx, &candidates, request.search.objective)?;
    ctx.child("factory-optimization-publish")
        .progress(None, None, None);
    ctx.check_cancelled()?;
    Ok(Selection {
        request,
        candidates,
        frontier,
        selected,
        _storage: storage,
    })
}
