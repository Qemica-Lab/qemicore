//! Exact pair-factor products, enclosed transforms and actual-operator comparison.
use super::super::{self as det, Integrals};
use super::{Ctx, I, Matrix, Result, Sector, Space, WorkPlan, invalid};
use qemicore_common::schema::error_term::ErrorTerm;

pub mod df;
mod endpoints;
mod finite;
pub mod orbital;
pub mod residual;
pub mod retained;
pub mod sf;
pub mod thc;
pub mod uniform;

/// Version of the exact-factor reference and actual-factor comparison.
pub const METHOD: &str = "factor-input-active-operator-enclosure/1";
/// Explicit pair-point and enclosed core-fold construction convention.
pub const CONSTRUCTION: &str = "enclosed-hermitian-factor-projection/1";
/// Independent bound on both source and actual factor counts.
pub const MAX_FACTORS: usize = 1024;

/// Exact supplied AO data, defining g(pq,rs) = sum_l L_l(pq) L_l(rs).
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    /// Exactly symmetric AO one-body matrix, in Hartree.
    pub one_body: &'a Matrix<f64>,
    /// Exactly symmetric real AO pair factors; no sign/positivity assumption on entries.
    pub factors: &'a [Matrix<f64>],
    /// AO rows, full target-orbital columns; no physical metric inference.
    pub coefficients: &'a Matrix<f64>,
}

/// Actual active operator in ascending active-mask order, including its scalar.
#[derive(Clone, Copy, Debug)]
pub struct Active<'a> {
    /// Exactly symmetric active one-body matrix, in Hartree.
    pub one_body: &'a Matrix<f64>,
    /// Actual final pair factors, interpreted as exact real inputs to their product sum.
    pub factors: &'a [Matrix<f64>],
    /// Electronic scalar included once; common nuclear constants are excluded.
    pub scalar_ha: f64,
}

/// Explicitly constructed approximation; not a certificate by itself.
///
/// Outputs are caller-owned after return, at most 1024 eight-by-eight matrices
/// plus one-body/scalar storage (under 1 MiB including matrix descriptors).
#[derive(Debug)]
pub struct Hamiltonian {
    /// Symmetric point from enclosed reference core folding.
    pub one_body: Matrix<f64>,
    /// Active blocks of symmetric points from enclosed transformed pair factors.
    pub factors: Vec<Matrix<f64>>,
    /// Point from the enclosed full-reference electronic core scalar.
    pub core_energy: f64,
}

/// Immutable two-sided finite-factor-model evidence, without retained arrays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evidence {
    restriction: det::Evidence,
    ao: usize,
    source_rank: usize,
    active_rank: usize,
    mismatch: f64,
    minus: f64,
    scalar: f64,
}
impl Evidence {
    /// Supplied AO dimension.
    pub fn ao_functions(&self) -> usize {
        self.ao
    }
    /// Full transformed spatial-orbital count.
    pub fn orbitals(&self) -> usize {
        self.restriction.orbitals()
    }
    /// Source factor count, not a numerical-rank assertion.
    pub fn source_factors(&self) -> usize {
        self.source_rank
    }
    /// Actual factor count, not a numerical-rank assertion.
    pub fn active_factors(&self) -> usize {
        self.active_rank
    }
    /// Fixed full alpha/beta sector.
    pub fn sector(&self) -> Sector {
        self.restriction.sector()
    }
    /// Full-frame core/active masks.
    pub fn space(&self) -> Space {
        self.restriction.space()
    }
    /// Full and selected determinant counts.
    pub fn dimensions(&self) -> (usize, usize) {
        self.restriction.dimensions()
    }
    /// Selected trial's Rayleigh upper enclosure, not an assumed ground root.
    pub fn trial_energy_upper_ha(&self) -> f64 {
        self.restriction.trial_energy_upper_ha()
    }
    /// Excluded-block lower bound, absent exactly for full selection.
    pub fn complement_lower_ha(&self) -> Option<f64> {
        self.restriction.complement_lower_ha()
    }
    /// Selected/excluded coupling norm upper enclosure.
    pub fn coupling_norm_upper_ha(&self) -> f64 {
        self.restriction.coupling_norm_upper_ha()
    }
    /// Reference restriction loss upper bound L.
    pub fn loss_upper_ha(&self) -> f64 {
        self.restriction.loss_upper_ha()
    }
    /// Actual factor operator minus reference restriction norm bound delta.
    pub fn operator_mismatch_upper_ha(&self) -> f64 {
        self.mismatch
    }
    /// Actual electronic scalar included once.
    pub fn active_scalar_ha(&self) -> f64 {
        self.scalar
    }
    /// Lower-side magnitude L+delta, added outward.
    pub fn minus_ha(&self) -> f64 {
        self.minus
    }
    /// Upper-side magnitude delta.
    pub fn plus_ha(&self) -> f64 {
        self.mismatch
    }
    /// Correction about the actual factor operator's ground eigenvalue.
    pub fn term(&self) -> ErrorTerm {
        let mut term = self.restriction.term();
        term.minus = self.minus;
        term.plus = self.mismatch;
        term.source = Some(format!(
            "{METHOD}: {} AO functions, {} target orbitals, {} source and {} actual factors; alpha={}, beta={}, core={:#x}, active={:#x}. Exact supplied pair-factor product sums with enclosed transforms, core/active restriction and actual factor-operator comparison. Correction about the actual active lowest eigenvalue is [-(L+delta), delta], not an interval about trial/SCF energy. Earlier factorization/AO generation, physical orthonormality, omitted sectors, later encodings and molecule/job provenance remain outside scope.",
            self.ao,
            self.orbitals(),
            self.source_rank,
            self.active_rank,
            self.sector().alpha,
            self.sector().beta,
            self.space().core,
            self.space().active,
        ));
        term
    }
}

/// Complete transform/product/core-fold/construction peak; caller inputs additional.
///
/// No AO fourth-power tensor is allocated. Storage scales as AO squared plus
/// retained transformed factors and target fourth-power endpoints. Returned
/// point factors are caller-owned and included while they coexist with scratch.
/// # Errors
/// Refuses more than 32 AOs/eight targets/1024 factors, excess target rank or masks.
pub fn projection_workspace_bytes(ao: usize, n: usize, rank: usize, space: Space) -> Result<u64> {
    super::projection::workspace_bytes(ao, n, space)?;
    if rank > MAX_FACTORS {
        return Err(invalid("too many source pair factors"));
    }
    let (a, n, r) = (ao as u64, n as u64, rank as u64);
    Ok(96 * a * a + 32 * n.pow(4) + (r + 1) * (32 * n * n + 128) + (1 << 20))
}

/// Complete endpoint transforms/products, full/active matrices and comparison peak.
/// # Errors
/// Propagates native dimensions, sector/mask and independent factor-count limits.
pub fn work_plan(
    ao: usize,
    n: usize,
    source_rank: usize,
    active_rank: usize,
    sector: Sector,
    space: Space,
) -> Result<WorkPlan> {
    let mut plan = det::work_plan(n, sector, space)?;
    if active_rank > MAX_FACTORS {
        return Err(invalid("too many actual pair factors"));
    }
    let m = u64::from(space.active.count_ones());
    plan.bytes += projection_workspace_bytes(ao, n, source_rank, space)?
        + super::comparison::comparison_bytes(plan.selected_dimension)
        + 32 * m.pow(4)
        + (active_rank as u64 + 1) * (32 * m * m + 128);
    Ok(plan)
}

/// Explicitly construct a Hermitian active factor approximation.
///
/// Enclose C^T h C and each C^T L C, with exact-symmetry intersections. Enclose
/// full transformed product sums and reference core folding. Select a clamped
/// midpoint once per one-body/factor pair and copy to its transpose. Actual
/// active factors and folded h/scalar therefore need not define the exact
/// restriction; call [`run`] on the final (possibly recompressed) factors.
/// This neither repairs asymmetric input nor changes a classical SCF operator.
/// # Errors
/// Refuses bad shapes/nonfinite/exact-symmetry violations, nonfinite endpoints,
/// invalid masks, memory or cancellation. No partial operator or fallback.
pub fn project(ctx: &Ctx, source: Source<'_>, space: Space) -> Result<Hamiltonian> {
    ctx.check_cancelled()?;
    let (a, n) = (source.one_body.rows(), source.coefficients.cols());
    let work = ctx.reserve_memory(projection_workspace_bytes(
        a,
        n,
        source.factors.len(),
        space,
    )?)?;
    validate_source(&work, source)?;
    let full = endpoints::transform(&work, source)?;
    let folded = super::projection::fold(&work, &full.lo, &full.hi, &full.lg, &full.ug, space)?;
    let active: Vec<_> = (0..n).filter(|&p| space.active & (1 << p) != 0).collect();
    let mut factors = Vec::with_capacity(full.pairs.len());
    for (l, (lo, hi)) in full.pairs.iter().enumerate() {
        work.child("factor_bound_project")
            .progress(Some(l as u64), None, None);
        work.check_cancelled()?;
        let mut factor = Matrix::square(active.len());
        for (p, &pp) in active.iter().enumerate() {
            for (q, &qq) in active.iter().enumerate().skip(p) {
                let value = super::projection::point(I {
                    lo: lo.get(pp, qq),
                    hi: hi.get(pp, qq),
                });
                factor.set(p, q, value);
                factor.set(q, p, value);
            }
        }
        factors.push(factor);
    }
    work.child("factor_bound_project_publish")
        .progress(None, None, Some(1.));
    work.check_cancelled()?;
    Ok(Hamiltonian {
        one_body: folded.one_body,
        factors,
        core_energy: folded.core_energy,
    })
}

/// Compare the actual active factor operator to the exact transformed factor reference.
///
/// All supplied arrays are exact binary64 real data. Pair products, source
/// transforms and both determinant assemblies are enclosed, never reconstructed
/// as rounded point ERIs. Exact source/actual one-body and pair-factor symmetry
/// is mandatory. Core/active masks and trial ordering match the dense API.
/// An arbitrary nonzero trial suffices; no ground-root assumption is made.
/// The electronic active scalar is included once, common nuclear constants cancel.
///
/// Reference restriction loss L and actual-minus-reference norm bound delta give
/// `lambda_min(full)-lambda_min(actual) in [-(L+delta), delta]`. Source generation/
/// factorization errors, physical metric, omitted sectors and later encoding are
/// not certified. This native API does not authenticate a public job/cache entry.
/// No AO n^4 array is formed; O(D^2) sector matrices and O(n^4) target endpoints remain.
/// # Errors
/// Refuses malformed/asymmetric/nonfinite input, unsupported domains, invalid
/// trials, nonfinite endpoint arithmetic, memory or cancellation; no fallback.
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
    let plan = work_plan(
        a,
        n,
        source.factors.len(),
        active.factors.len(),
        sector,
        space,
    )?;
    let work = ctx.reserve_memory(plan.bytes)?;
    validate_source(&work, source)?;
    let m = space.active.count_ones() as usize;
    endpoints::validate(&work, active.one_body, active.factors, m)?;
    if !active.scalar_ha.is_finite()
        || trial.len() != plan.selected_dimension
        || trial.iter().any(|v| !v.is_finite())
        || !trial.iter().any(|&v| v != 0.)
    {
        return Err(invalid(
            "invalid factor comparison scalar or selected trial",
        ));
    }
    let full = endpoints::transform(&work, source)?;
    let (lg, ug) = endpoints::actual(&work, active.factors, m)?;
    let evidence = det::with_matrix(
        &work,
        Integrals {
            h: &full.lo,
            g: &full.lg,
            upper: Some((&full.hi, &full.ug)),
        },
        sector,
        space,
        trial,
        |_, frame| {
            let compare =
                work.reserve_memory(super::comparison::comparison_bytes(plan.selected_dimension))?;
            let mismatch = super::comparison::difference_enclosed(
                &compare,
                &frame,
                Integrals {
                    h: active.one_body,
                    g: &lg,
                    upper: Some((active.one_body, &ug)),
                },
                active.scalar_ha,
            )?;
            let minus = I::point(frame.evidence.loss_upper_ha())
                .plus(I::point(mismatch))?
                .hi;
            Ok(Evidence {
                restriction: frame.evidence,
                ao: a,
                source_rank: source.factors.len(),
                active_rank: active.factors.len(),
                mismatch,
                minus,
                scalar: active.scalar_ha,
            })
        },
    )?;
    work.child("factor_bound_publish")
        .progress(None, None, Some(1.));
    work.check_cancelled()?;
    Ok(evidence)
}

fn validate_source(ctx: &Ctx, source: Source<'_>) -> Result<()> {
    super::super::super::enclosure::check_environment()?;
    if source.coefficients.rows() != source.one_body.rows() || !source.coefficients.all_finite() {
        return Err(invalid("invalid pair-factor coefficient frame"));
    }
    endpoints::validate(ctx, source.one_body, source.factors, source.one_body.rows())
}
