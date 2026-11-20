//! Compare the exact reference restriction with the actual supplied active operator.
use super::super::{self as det, Integrals, Restriction};
use super::{Ctx, I, Matrix, Result, Sector, Space, WorkPlan, invalid};
use qemicore_common::schema::error_term::ErrorTerm;

/// Version of the operator-difference and two-sided composition convention.
pub const METHOD: &str = "actual-active-operator-comparison-enclosure/1";

/// Exact supplied AO arrays and coefficients defining the reference transform.
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    /// AO one-body matrix, in Hartree.
    pub one_body: &'a Matrix<f64>,
    /// Flat chemists' AO ERIs, in Hartree.
    pub two_body: &'a [f64],
    /// AO rows, full target-orbital columns; no overlap inference is made.
    pub coefficients: &'a Matrix<f64>,
}

/// The actual active operator, not an assertion that it equals the restriction.
#[derive(Clone, Copy, Debug)]
pub struct Active<'a> {
    /// Active one-body matrix in ascending active-mask orbital order.
    pub one_body: &'a Matrix<f64>,
    /// Active chemists' ERIs, flat in that same ordering.
    pub two_body: &'a [f64],
    /// Actual electronic scalar added once to every active determinant diagonal.
    /// Common nuclear constants are excluded from both compared operators.
    pub scalar_ha: f64,
}

/// Scalar-only comparison about the actual active operator's lowest eigenvalue.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evidence {
    reference: super::Evidence,
    mismatch: f64,
    minus: f64,
    scalar: f64,
}
impl Evidence {
    /// Exact transformed reference's restriction evidence and bound L.
    pub fn reference(&self) -> super::Evidence {
        self.reference
    }
    /// Upper bound delta on the active-minus-reference-restriction operator norm.
    pub fn operator_mismatch_upper_ha(&self) -> f64 {
        self.mismatch
    }
    /// Actual supplied electronic scalar included in the comparison.
    pub fn active_scalar_ha(&self) -> f64 {
        self.scalar
    }
    /// Lower-side deviation L+delta about the actual active ground energy.
    pub fn minus_ha(&self) -> f64 {
        self.minus
    }
    /// Upper-side deviation delta about the actual active ground energy.
    pub fn plus_ha(&self) -> f64 {
        self.mismatch
    }
    /// Two-sided Bound; it is not an error interval about an approximate trial.
    pub fn term(&self) -> ErrorTerm {
        let mut term = self.reference.term();
        term.minus = self.minus;
        term.plus = self.mismatch;
        let r = self.reference;
        term.source = Some(format!(
            "{METHOD}: {} AO functions, {} target orbitals, alpha={}, beta={}, core={:#x}, active={:#x}; enclosed exact-supplied-array transform/restriction plus actual supplied active-operator and electronic-scalar comparison. Correction about the actual active lowest eigenvalue is [-(L+delta), delta], not an interval about trial/SCF energy. Earlier AO generation, physical orthonormality, omitted sectors, unspecified later encoding approximations and molecule/job provenance remain outside scope.",
            r.ao_functions(),
            r.orbitals(),
            r.sector().alpha,
            r.sector().beta,
            r.space().core,
            r.space().active
        ));
        term
    }
}

pub(super) fn comparison_bytes(k: usize) -> u64 {
    16 * k as u64 * k as u64 + 64 * k as u64 + (1 << 20)
}

/// Complete source transform, full/active endpoint matrices and comparison peak.
/// Caller-owned input arrays/trial are additional; output retains no arrays.
///
/// # Errors
/// Propagates the transformed bound's AO/orbital/sector/mask size refusals.
pub fn work_plan(ao: usize, orbitals: usize, sector: Sector, space: Space) -> Result<WorkPlan> {
    let mut plan = super::work_plan(ao, orbitals, sector, space)?;
    plan.bytes += comparison_bytes(plan.selected_dimension);
    Ok(plan)
}

/// Bind a supplied active operator to the exact algebraic reference restriction.
///
/// Source conventions match [`super::run`]. The actual active h/ERIs must be
/// finite and exactly symmetric, with dimension equal to the active-mask count.
/// No tolerance repair or symmetrization is performed. Active orbitals follow
/// ascending set bits of the full-frame active mask. The active particle counts
/// subtract the core-pair count from both full spin counts. Its exact supplied
/// electronic scalar is included once; nuclear constants common to both sides
/// are excluded. The full/selected reference matrix is assembled only once and
/// remains charged while the active comparison runs.
///
/// Enclose the symmetric difference K-A and bound its norm by maximum absolute
/// row sum delta. Variational stability bounds the lowest-eigenvalue mismatch
/// by delta. Composing with restriction loss L gives the correction to K's
/// ground energy in `[-(L+delta),delta]`. No eigenstate/trial accuracy is assumed.
/// Earlier AO generation, physical orthonormality, other sectors and unspecified
/// later encoding approximations remain outside scope. This does not itself
/// authenticate a molecular job or identify a workflow's actual encoded inputs.
///
/// # Errors
/// Refuses malformed/asymmetric/nonfinite inputs, incompatible masks or scalar,
/// nonfinite endpoint arithmetic, failed embedding, memory or cancellation.
/// Returns no partial evidence or heuristic fallback.
pub fn run(
    ctx: &Ctx,
    source: Source<'_>,
    sector: Sector,
    space: Space,
    trial: &[f64],
    active: Active<'_>,
) -> Result<Evidence> {
    ctx.check_cancelled()?;
    let (a, n) = (source.one_body.rows(), source.coefficients.cols());
    let plan = work_plan(a, n, sector, space)?;
    let work = ctx.reserve_memory(plan.bytes)?;
    super::super::super::enclosure::check_environment()?;
    validate(&work, source, active, space, plan.selected_dimension, trial)?;
    let (lo, hi, lg, ug) =
        super::contractions::build(&work, source.one_body, source.two_body, source.coefficients)?;
    let evidence = det::with_matrix(
        &work,
        Integrals {
            h: &lo,
            g: &lg,
            upper: Some((&hi, &ug)),
        },
        sector,
        space,
        trial,
        |_, frame| {
            let compare = work.reserve_memory(comparison_bytes(plan.selected_dimension))?;
            let mismatch = difference(&compare, &frame, active)?;
            let reference = super::Evidence {
                inner: frame.evidence,
                ao: a,
            };
            let minus = I::point(reference.loss_upper_ha())
                .plus(I::point(mismatch))?
                .hi;
            Ok(Evidence {
                reference,
                mismatch,
                minus,
                scalar: active.scalar_ha,
            })
        },
    )?;
    work.child("active_operator_publish")
        .progress(None, None, Some(1.));
    work.check_cancelled()?;
    Ok(evidence)
}

fn validate(
    ctx: &Ctx,
    source: Source<'_>,
    active: Active<'_>,
    space: Space,
    k: usize,
    trial: &[f64],
) -> Result<()> {
    let a = source.one_body.rows();
    let m = space.active.count_ones() as usize;
    if source.one_body.cols() != a
        || source.two_body.len() != a.pow(4)
        || source.coefficients.rows() != a
        || !source.coefficients.all_finite()
        || active.one_body.rows() != m
        || active.one_body.cols() != m
        || active.two_body.len() != m.pow(4)
        || !active.scalar_ha.is_finite()
        || trial.len() != k
        || trial.iter().any(|v| !v.is_finite())
        || !trial.iter().any(|&v| v != 0.)
    {
        return Err(invalid(
            "invalid reference/actual active operator shapes, scalar or trial",
        ));
    }
    det::validate(ctx, source.one_body, source.two_body)?;
    det::validate(ctx, active.one_body, active.two_body)
}

fn embedded(state: u64, space: Space) -> u64 {
    let core = det::interleave(space.core);
    let mut out = core | (core << 1);
    let mut local = 0;
    for p in 0..det::MAX_ORBITALS {
        if space.active & (1 << p) != 0 {
            out |= ((state >> (2 * local)) & 3) << (2 * p);
            local += 1;
        }
    }
    out
}

fn difference(ctx: &Ctx, frame: &Restriction<'_>, active: Active<'_>) -> Result<f64> {
    difference_enclosed(
        ctx,
        frame,
        Integrals {
            h: active.one_body,
            g: active.two_body,
            upper: None,
        },
        active.scalar_ha,
    )
}

pub(super) fn difference_enclosed(
    ctx: &Ctx,
    frame: &Restriction<'_>,
    active: Integrals<'_>,
    scalar: f64,
) -> Result<f64> {
    ctx.child("active_operator_compare")
        .progress(None, None, None);
    ctx.check_cancelled()?;
    let space = frame.evidence.space();
    let full = frame.evidence.sector();
    let core = space.core.count_ones() as usize;
    let sector = Sector {
        alpha: full.alpha - core,
        beta: full.beta - core,
    };
    let k = frame.selected.len();
    let states = det::states(ctx, active.h.rows(), sector, k)?;
    if states.len() != k
        || states
            .iter()
            .enumerate()
            .any(|(i, &s)| embedded(s, space) != frame.states[frame.selected[i]])
    {
        return Err(invalid(
            "actual active determinant ordering does not embed in reference selection",
        ));
    }
    let (lo, hi) = det::assembly::build(ctx, active.h, active.g, active.upper, &states)?;
    let mut delta = 0_f64;
    for (i, &p) in frame.selected.iter().enumerate() {
        ctx.child("active_operator_difference")
            .progress(Some(i as u64), None, None);
        ctx.check_cancelled()?;
        let mut row = I::ZERO;
        for (j, &q) in frame.selected.iter().enumerate() {
            let mut actual = I {
                lo: lo.get(i, j),
                hi: hi.get(i, j),
            };
            if i == j {
                actual = actual.plus(I::point(scalar))?;
            }
            let difference = actual.minus(I {
                lo: frame.lo.get(p, q),
                hi: frame.hi.get(p, q),
            })?;
            row = row.plus(I::point(difference.lo.abs().max(difference.hi.abs())))?;
        }
        delta = delta.max(row.hi);
    }
    Ok(delta)
}
