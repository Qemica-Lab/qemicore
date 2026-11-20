//! Active-space loss for an exactly supplied spin-free integral Hamiltonian.
//!
//! Assembly is enclosed, not rounded and passed off as an exact matrix. In one
//! complete alpha/beta sector, the selected states have occupied core pairs and
//! empty external orbitals. The same full operator defines both spectra.

use qemicore_common::{Result, ctx::Ctx, schema::error_term::ErrorTerm};
use qemicore_tensor::dense::Matrix;

use super::{I, invalid};

mod assembly;
pub mod transformed;

/// Version of the integral, occupation and assembly-enclosure convention.
pub const METHOD: &str = "integral-determinant-active-subspace-enclosure/1";
/// Explicit dense-reference orbital ceiling, independent of available memory.
pub const MAX_ORBITALS: usize = 8;

/// Fixed electron counts in the complete supplied spatial-orbital basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sector {
    /// Alpha electrons, including selected core pairs.
    pub alpha: usize,
    /// Beta electrons, including selected core pairs.
    pub beta: usize,
}

/// Spatial-orbital masks in the supplied integral ordering (bit p is orbital p).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Space {
    /// Every selected determinant doubly occupies these orbitals.
    pub core: u32,
    /// These orbitals may be occupied; every other noncore orbital is empty.
    pub active: u32,
}

/// Complete shape-only peak admission, excluding caller-owned integral/trial data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkPlan {
    /// Full fixed-alpha/beta sector dimension.
    pub full_dimension: usize,
    /// Core/active-restricted sector dimension.
    pub selected_dimension: usize,
    /// Two dense endpoint matrices, indices and complete block-bound scratch.
    pub bytes: u64,
}

/// Immutable scalar evidence; prior integral generation errors are not covered.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evidence {
    bound: super::Evidence,
    sector: Sector,
    space: Space,
    orbitals: usize,
}
impl Evidence {
    /// Full supplied spatial-orbital dimension.
    pub fn orbitals(&self) -> usize {
        self.orbitals
    }
    /// Complete particle sector, not an assertion of total spin.
    pub fn sector(&self) -> Sector {
        self.sector
    }
    /// Actual core/active masks used to restrict the operator.
    pub fn space(&self) -> Space {
        self.space
    }
    /// Full sector and selected determinant counts.
    pub fn dimensions(&self) -> (usize, usize) {
        (self.bound.dimension(), self.bound.selected_dimension())
    }
    /// Upper bound on selected ground energy minus full-sector ground energy.
    pub fn loss_upper_ha(&self) -> f64 {
        self.bound.loss_upper_ha()
    }
    /// Upper enclosure of the selected trial energy, excluding common constants.
    /// This is not asserted to be the selected ground energy.
    pub fn trial_energy_upper_ha(&self) -> f64 {
        self.bound.trial_energy_upper_ha()
    }
    /// Lower enclosure of the excluded determinant block; absent for full space.
    pub fn complement_lower_ha(&self) -> Option<f64> {
        self.bound.complement_lower_ha()
    }
    /// Upper enclosure of coupling between selected and excluded determinants.
    pub fn coupling_norm_upper_ha(&self) -> f64 {
        self.bound.coupling_norm_upper_ha()
    }
    /// One-sided correction about the exact selected ground energy, not trial/SCF.
    pub fn term(&self) -> ErrorTerm {
        let mut term = self.bound.term();
        term.source = Some(format!(
            "{METHOD}: {} spatial orbitals, alpha={}, beta={}, core={:#x}, active={:#x}; exact supplied orthonormal integrals, enclosed determinant assembly and actual coordinate restriction. Applies about the selected ground eigenvalue, not trial/SCF energy. Prior integral generation/transformation/factorization errors, other particle sectors and molecular/job provenance are not covered.",
            self.orbitals, self.sector.alpha, self.sector.beta, self.space.core, self.space.active
        ));
        term
    }
}

fn choose(n: usize, k: usize) -> usize {
    (0..k.min(n - k)).fold(1, |a, i| a * (n - i) / (i + 1))
}

/// Preflight masks, sector dimensions and the full assembly/bound memory peak.
/// Vacuum and completely frozen selected spaces each have one determinant.
///
/// # Errors
/// Refuses more than eight orbitals, impossible/disjointness-violating masks,
/// occupations incompatible with the selected core/active space, or more than
/// 4096 determinants in the complete sector. Never truncates to fit memory.
pub fn work_plan(n: usize, sector: Sector, space: Space) -> Result<WorkPlan> {
    if n > MAX_ORBITALS
        || sector.alpha > n
        || sector.beta > n
        || space.core & space.active != 0
        || (space.core | space.active) >> n != 0
    {
        return Err(invalid(
            "invalid integral-sector dimensions or core/active masks",
        ));
    }
    let core = space.core.count_ones() as usize;
    let active = space.active.count_ones() as usize;
    if sector.alpha < core
        || sector.beta < core
        || sector.alpha - core > active
        || sector.beta - core > active
    {
        return Err(invalid(
            "particle sector has no selected core/active determinants",
        ));
    }
    let d = choose(n, sector.alpha) * choose(n, sector.beta);
    let scratch = super::workspace_bytes(d)?;
    let k = choose(active, sector.alpha - core) * choose(active, sector.beta - core);
    let bytes = 16 * d as u64 * d as u64 + 64 * d as u64 + scratch;
    Ok(WorkPlan {
        full_dimension: d,
        selected_dimension: k,
        bytes,
    })
}

/// Bound ground-energy loss from core/active restriction of supplied integrals.
///
/// `h[p,q]` and chemists' `g[((p*n+q)*n+r)*n+s]` are exact f64 real values in
/// Hartree, in one orthonormal spatial basis. Require exact h symmetry and real
/// eightfold g symmetry. The operator is `sum h a† a + 1/2 sum g a† a† a a`
/// with alpha/beta interleaved as bits `2p,2p+1`. Trial amplitudes are ordered
/// by ascending selected *full-space* occupation strings, including core bits.
/// They need not be normalized or eigenvectors. No core folding is performed.
/// Common nuclear/other scalar constants cancel from loss and are not inputs.
///
/// Adjacent-endpoint assembly feeds the same enclosed block comparison as the
/// finite-matrix API. The bound includes this assembly's rounding, not earlier
/// integral generation, AO-to-MO transforms or factorization. It covers only
/// this particle sector, not other sectors or a total-spin-pure ground state.
/// Time is O(D n^4 log D + D²); memory is O(D²). Output retains no allocations.
/// Default IEEE nearest-even arithmetic with gradual underflow is required.
///
/// # Errors
/// Refuses malformed/symmetry-violating/nonfinite inputs, unsupported dimensions,
/// nonfinite arithmetic and invalid trials. Admission and cancellation propagate
/// before publication; there is no rounded-matrix or heuristic fallback.
pub fn run(
    ctx: &Ctx,
    h: &Matrix<f64>,
    g: &[f64],
    sector: Sector,
    space: Space,
    trial: &[f64],
) -> Result<Evidence> {
    run_impl(ctx, h, g, None, sector, space, trial)
}

fn run_impl(
    ctx: &Ctx,
    h: &Matrix<f64>,
    g: &[f64],
    upper: Option<(&Matrix<f64>, &[f64])>,
    sector: Sector,
    space: Space,
    trial: &[f64],
) -> Result<Evidence> {
    with_matrix(
        ctx,
        Integrals { h, g, upper },
        sector,
        space,
        trial,
        |_, frame| Ok(frame.evidence),
    )
}

#[derive(Clone, Copy)]
struct Integrals<'a> {
    h: &'a Matrix<f64>,
    g: &'a [f64],
    upper: Option<(&'a Matrix<f64>, &'a [f64])>,
}

struct Restriction<'a> {
    evidence: Evidence,
    lo: &'a Matrix<f64>,
    hi: &'a Matrix<f64>,
    states: &'a [u64],
    selected: &'a [usize],
}

fn with_matrix<T>(
    ctx: &Ctx,
    input: Integrals<'_>,
    sector: Sector,
    space: Space,
    trial: &[f64],
    finish: impl FnOnce(&Ctx, Restriction<'_>) -> Result<T>,
) -> Result<T> {
    let Integrals { h, g, upper } = input;
    ctx.check_cancelled()?;
    let n = h.rows();
    let plan = work_plan(n, sector, space)?;
    let work = ctx.reserve_memory(plan.bytes)?;
    super::enclosure::check_environment()?;
    if h.cols() != n
        || g.len() != n.pow(4)
        || trial.len() != plan.selected_dimension
        || trial.iter().any(|v| !v.is_finite())
        || !trial.iter().any(|&v| v != 0.)
    {
        return Err(invalid("invalid integral shape or selected trial"));
    }
    validate(&work, h, g)?;
    if let Some((uh, ug)) = upper {
        if uh.rows() != n || uh.cols() != n || ug.len() != g.len() {
            return Err(invalid("integral enclosure endpoint shapes differ"));
        }
        validate(&work, uh, ug)?;
        if h.as_slice()
            .iter()
            .chain(g)
            .zip(uh.as_slice().iter().chain(ug))
            .any(|(lo, hi)| lo > hi)
        {
            return Err(invalid("reversed integral enclosure"));
        }
    }
    let states = states(&work, n, sector, plan.full_dimension)?;
    let core = interleave(space.core) | (interleave(space.core) << 1);
    let allowed = core | interleave(space.active) | (interleave(space.active) << 1);
    let selected: Vec<_> = states
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| (s & core == core && s & !allowed == 0).then_some(i))
        .collect();
    if selected.len() != plan.selected_dimension {
        return Err(super::numeric(
            "selected determinant count disagrees with plan",
        ));
    }
    let (lo, hi) = assembly::build(&work, h, g, upper, &states)?;
    let bound = super::run_impl(&work, &lo, Some(&hi), &selected, trial)?;
    let evidence = Evidence {
        bound,
        sector,
        space,
        orbitals: n,
    };
    let output = finish(
        &work,
        Restriction {
            evidence,
            lo: &lo,
            hi: &hi,
            states: &states,
            selected: &selected,
        },
    )?;
    work.child("determinant_bound_publish")
        .progress(None, None, Some(1.));
    work.check_cancelled()?;
    Ok(output)
}

#[allow(clippy::float_cmp)] // Exact integrals, not tolerance-based operator repair.
fn validate(ctx: &Ctx, h: &Matrix<f64>, g: &[f64]) -> Result<()> {
    let n = h.rows();
    for p in 0..n {
        ctx.child("determinant_bound_validate")
            .progress(Some(p as u64), None, None);
        ctx.check_cancelled()?;
        for q in 0..n {
            if !h.get(p, q).is_finite() || h.get(p, q) != h.get(q, p) {
                return Err(invalid(
                    "one-body integrals must be finite and exactly symmetric",
                ));
            }
            for r in 0..n {
                for s in 0..n {
                    let at = |a, b, c, d| g[((a * n + b) * n + c) * n + d];
                    let v = at(p, q, r, s);
                    if !v.is_finite()
                        || v != at(q, p, r, s)
                        || v != at(p, q, s, r)
                        || v != at(r, s, p, q)
                    {
                        return Err(invalid(
                            "two-body integrals require exact real eightfold symmetry",
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

fn interleave(bits: u32) -> u64 {
    (0..MAX_ORBITALS).fold(0, |a, p| a | (u64::from((bits >> p) & 1) << (2 * p)))
}
fn states(ctx: &Ctx, n: usize, sector: Sector, d: usize) -> Result<Vec<u64>> {
    let mut out = Vec::with_capacity(d);
    for a in (0..1_u32 << n).filter(|a| a.count_ones() as usize == sector.alpha) {
        ctx.child("determinant_bound_states")
            .progress(Some(out.len() as u64), None, None);
        ctx.check_cancelled()?;
        for b in (0..1_u32 << n).filter(|b| b.count_ones() as usize == sector.beta) {
            out.push(interleave(a) | (interleave(b) << 1));
        }
    }
    out.sort_unstable();
    Ok(out)
}
