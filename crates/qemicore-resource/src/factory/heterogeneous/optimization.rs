//! Exhaustive canonical heterogeneous barriers, not routed layout optimization.
use super::{Controls, Evaluation, Lane, Outcome, Request as Machine, Resources};
use crate::{
    Device, QecScheme, SurfaceCode,
    factory::{Settings, distances, invalid},
};
use qemicore_common::{Result, ctx::Ctx};

mod family;
mod search;

/// Owned typed histories and exact trusted-control replay.
pub mod record;

pub use crate::factory::optimization::Objective;

/// Versioned full-family enumeration, objective and frontier convention.
pub const METHOD: &str = "exhaustive-heterogeneous-barrier/1";
/// Hard whole-family ceiling, never a limit on a partially evaluated prefix.
pub const MAX_CANDIDATES: usize = 4096;
/// Enumeration, ties and scope of every result.
///
/// The text of the typed record and of the job capability, both of which are
/// surface-code only, so it says "odd". A [`Selection`] under another scheme
/// visits that scheme's admissible distances and carries no copy of this text.
pub const CONVENTION: &str = "Evaluate every canonical unlabelled lane multiset with positive state assignments summing to four in the declared count, level and odd distance windows, crossed with every declared odd data distance. Order by data distance, lane count, then lexicographic (distance, level, states) lanes. Retain all native outcomes and cap exclusions. Minimize exact qubits or upper expected seconds, then the other objective, then enumeration order. Pareto frontiers use feasible qubits/time pairs and keep the first exact duplicate. Full-family work/memory admission precedes evaluation; no truncated history or partial winner. This optimizes a heuristic independent-retry barrier, not code conversion, routing, pipelining, hardware accuracy or an energy-error bound. No external runtime.";

/// Explicit finite family, objective and optional resource caps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Search {
    /// Inclusive lane-count range within 1–4.
    pub factories: [u32; 2],
    /// Inclusive concatenation levels allowed independently in every lane.
    pub levels: [u32; 2],
    /// Inclusive distance endpoints allowed independently in every lane, both
    /// admitted by the scheme (odd, for the surface code).
    pub distances: [u32; 2],
    /// Inclusive data/ready-storage distance endpoints, under the same rule.
    pub data_distances: [u32; 2],
    /// Complete candidate limit, 1 through [`MAX_CANDIDATES`].
    pub max_candidates: usize,
    /// Primary objective; the other objective breaks ties before family order.
    pub objective: Objective,
    /// Inclusive physical-qubit cap; zero is a meaningful empty budget.
    pub max_qubits: Option<u64>,
    /// Inclusive upper-expectation cap in seconds, not a deadline or quantile.
    pub max_expected_seconds: Option<f64>,
}

// Default windows are surface-code distances. Under a scheme that does not
// admit an endpoint they are refused, not silently narrowed.
impl Default for Search {
    fn default() -> Self {
        Self {
            factories: [1, 4],
            levels: [1, 2],
            distances: [3, 7],
            data_distances: [3, 7],
            max_candidates: MAX_CANDIDATES,
            objective: Objective::Qubits,
            max_qubits: None,
            max_expected_seconds: None,
        }
    }
}

/// Actual logical workload, noise assumptions and complete finite family.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Request<S = SurfaceCode> {
    /// The code's law, timing and distance rule; the surface code by default.
    pub code: S,
    /// Device assumptions.
    pub device: Device,
    /// Positive logical data-register count.
    pub logical_qubits: u64,
    /// Four-state consumptions; may be zero.
    pub toffolis: u64,
    /// Native model settings, including declared hard validation ceilings.
    pub model: Settings,
    /// Full search family, objective and resource caps.
    pub search: Search,
}

impl<S: Copy> Request<S> {
    fn machine(self, data_distance: u32, lanes: &[Lane]) -> Machine<'_, S> {
        Machine {
            code: self.code,
            device: self.device,
            logical_qubits: self.logical_qubits,
            toffolis: self.toffolis,
            model: self.model,
            data_distance,
            lanes,
        }
    }
}

/// Native feasibility plus separately recorded physical resource-cap exclusions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Meets both native modeled failure target and optional resource caps.
    Feasible,
    /// Target met, but at least one requested physical resource cap was missed.
    Limited {
        /// Physical-qubit cap exceeded.
        qubits: bool,
        /// Upper expected-seconds cap exceeded.
        expected_time: bool,
    },
    /// Complete native evaluation missed its modeled failure target.
    FailureTarget,
    /// Device is outside the below-threshold noise domain.
    AboveThreshold,
}

/// One complete immutable native evaluation, not copied or recomputed on access.
#[derive(Debug)]
pub struct Candidate<S = SurfaceCode> {
    evaluation: Evaluation<S>,
    status: Status,
}

impl<S> Candidate<S> {
    /// Actual canonical layout and all model/workload controls.
    #[must_use]
    pub fn controls(&self) -> &Controls<S> {
        self.evaluation.controls()
    }
    /// Full underlying native outcome, including failed-target resource reports.
    #[must_use]
    pub fn outcome(&self) -> &Outcome {
        self.evaluation.outcome()
    }
    /// Target/resource-cap disposition.
    #[must_use]
    pub fn status(&self) -> Status {
        self.status
    }
    /// Borrow physical costs whenever the native model was evaluated.
    #[must_use]
    pub fn resources(&self) -> Option<&Resources> {
        match self.outcome() {
            Outcome::Evaluated(r) => Some(r),
            Outcome::AboveThreshold => None,
        }
    }
}

/// Complete retained family, minimum and Pareto frontier under one parent quota.
#[derive(Debug)]
pub struct Selection<S = SurfaceCode> {
    request: Request<S>,
    candidates: Vec<Candidate<S>>,
    frontier: Vec<usize>,
    selected: Option<usize>,
    _storage: Ctx,
}

impl<S: Copy> Selection<S> {
    /// Actual workload and family controls.
    #[must_use]
    pub fn request(&self) -> Request<S> {
        self.request
    }
    /// Full canonical history, never only successful or visited candidates.
    #[must_use]
    pub fn candidates(&self) -> &[Candidate<S>] {
        &self.candidates
    }
    /// Nondominated feasible representatives, in candidate order.
    #[must_use]
    pub fn frontier(&self) -> &[usize] {
        &self.frontier
    }
    /// Minimum feasible candidate index, absent on whole-family exhaustion.
    #[must_use]
    pub fn selected_index(&self) -> Option<usize> {
        self.selected
    }
    /// Borrow the selected native candidate, without recomputing it.
    #[must_use]
    pub fn selected(&self) -> Option<&Candidate<S>> {
        self.selected.map(|i| &self.candidates[i])
    }
}

/// Count every unique layout before allocation; an oversized family is refused.
/// # Errors
/// Refuses malformed windows, controls, caps or exceeded complete-family work limits.
pub fn candidate_count<S: QecScheme + Copy>(r: Request<S>) -> Result<usize> {
    family::count(r)
}

fn quote<S: QecScheme + Copy>(r: Request<S>) -> Result<(usize, u64)> {
    let count = family::count(r)?;
    // Bound each native owner by the largest lane count and level. Assignments
    // affect costs, not this storage layout; duplicate lanes remain independent.
    let mut lanes = [Lane {
        distance: r.search.distances[1],
        levels: r.search.levels[1],
        states: 1,
    }; 4];
    let n = r.search.factories[1] as usize;
    lanes[0].states += 4 - r.search.factories[1];
    let native = super::workspace_bytes(r.machine(r.search.data_distances[1], &lanes[..n]))?;
    let options = family::options_count(r) as u64 * size_of::<Lane>() as u64;
    let bytes = count as u64
        * (native + size_of::<Candidate<S>>() as u64 + size_of::<usize>() as u64)
        + options
        + 4096;
    Ok((count, bytes))
}

/// Conservative complete-history quote, including all nested native owners.
/// # Errors
/// Inherits [`candidate_count`]; no allocation or cost evaluation occurs here.
pub fn workspace_bytes<S: QecScheme + Copy>(r: Request<S>) -> Result<u64> {
    Ok(quote(r)?.1)
}

/// Evaluate the complete admitted family and choose the true feasible minimum.
/// # Errors
/// Refuses invalid/over-limit families, memory exhaustion, cancellation or any
/// native arithmetic error. Never returns a partial history/frontier/winner.
pub fn select<S: QecScheme + Copy>(ctx: &Ctx, r: Request<S>) -> Result<Selection<S>> {
    ctx.check_cancelled()?;
    let (count, bytes) = quote(r)?;
    let storage = ctx.reserve_memory(bytes)?;
    let candidates = search::enumerate(&storage, r, count)?;
    let (selected, frontier) = search::choose(&storage, &candidates, r.search.objective)?;
    storage
        .child("heterogeneous-optimization-publish")
        .progress(None, None, None);
    storage.check_cancelled()?;
    Ok(Selection {
        request: r,
        candidates,
        frontier,
        selected,
        _storage: storage,
    })
}
