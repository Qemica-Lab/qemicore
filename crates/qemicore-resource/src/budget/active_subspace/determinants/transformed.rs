//! Enclosed orbital contractions followed by enclosed determinant restriction.
use super::{I, Sector, Space, WorkPlan, invalid};
use qemicore_common::{Result, ctx::Ctx, schema::error_term::ErrorTerm};
use qemicore_tensor::dense::Matrix;

pub mod comparison;
mod contractions;
pub mod factorized;
pub mod metric;
pub mod projection;

/// Bounded dense AO input dimension, independent of available memory.
pub const MAX_AO: usize = 32;
/// Version of the exact-supplied-array transform and restriction convention.
pub const METHOD: &str = "transformed-integral-active-subspace-enclosure/1";

/// Immutable evidence for the exact algebraic transform, not a physical AO oracle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evidence {
    inner: super::Evidence,
    ao: usize,
}
impl Evidence {
    /// Supplied AO dimension.
    pub fn ao_functions(&self) -> usize {
        self.ao
    }
    /// Target spatial-orbital count.
    pub fn orbitals(&self) -> usize {
        self.inner.orbitals()
    }
    /// Full and selected determinant counts.
    pub fn dimensions(&self) -> (usize, usize) {
        self.inner.dimensions()
    }
    /// Full target particle sector.
    pub fn sector(&self) -> Sector {
        self.inner.sector()
    }
    /// Actual target core/active masks.
    pub fn space(&self) -> Space {
        self.inner.space()
    }
    /// Bound on selected-minus-full ground energy of the exact transform.
    pub fn loss_upper_ha(&self) -> f64 {
        self.inner.loss_upper_ha()
    }
    /// Trial Rayleigh upper enclosure, not a ground-energy assertion.
    pub fn trial_energy_upper_ha(&self) -> f64 {
        self.inner.trial_energy_upper_ha()
    }
    /// Excluded block lower enclosure, absent for full selection.
    pub fn complement_lower_ha(&self) -> Option<f64> {
        self.inner.complement_lower_ha()
    }
    /// Selected/excluded coupling norm upper enclosure.
    pub fn coupling_norm_upper_ha(&self) -> f64 {
        self.inner.coupling_norm_upper_ha()
    }
    /// One-sided Bound about the exact selected lowest eigenvalue.
    pub fn term(&self) -> ErrorTerm {
        let mut term = self.inner.term();
        term.source = Some(format!(
            "{METHOD}: {} AO functions to {} target orbitals; alpha={}, beta={}, core={:#x}, active={:#x}. Exact supplied AO integrals and coefficients with enclosed orbital transform, determinant assembly and restriction. Applies about the selected ground eigenvalue, not trial/SCF or separately rounded/core-folded encoding energy. Prior AO integral generation, physical orthonormality, omitted sectors and molecule/job provenance are not covered.",
            self.ao,
            self.orbitals(),
            self.sector().alpha,
            self.sector().beta,
            self.space().core,
            self.space().active
        ));
        term
    }
}

/// Complete transform/retention/determinant peak; caller-owned inputs additional.
///
/// # Errors
/// Refuses more than 32 AOs, more target orbitals than AOs, or invalid native
/// determinant dimensions/selection. Target orbitals remain limited to eight.
pub fn work_plan(ao: usize, orbitals: usize, sector: Sector, space: Space) -> Result<WorkPlan> {
    if ao > MAX_AO || orbitals > ao {
        return Err(invalid("unsupported AO/target transform dimensions"));
    }
    let mut plan = super::work_plan(orbitals, sector, space)?;
    let a = ao as u64;
    plan.bytes += 64 * a.pow(4) + 256 * a * a + (1 << 20);
    Ok(plan)
}

/// Bound the restriction of the exact algebraic AO-to-orbital transform.
///
/// AO h and chemists' ERIs must be finite and exactly symmetric; all supplied
/// f64 entries and the rectangular coefficients are interpreted as exact reals.
/// Compute `C^T h C` and four-index ERI contractions with outward endpoints.
/// Symmetry-equivalent interval intersections retain the same exact operator;
/// no rounded midpoint or averaged integral is substituted. Carry endpoints
/// through determinant assembly and core/active restriction. Trial order and
/// particle-sector conventions are those of [`super::run`].
///
/// The resulting integrals define a model in an abstract orthonormal Fock basis.
/// No overlap matrix is supplied: physical orbital orthonormality, SCF/selection
/// accuracy and earlier AO integral errors are NOT certified. Nor is this the
/// error of an independently rounded/core-folded resource Hamiltonian. Common
/// scalar constants cancel from loss and are excluded from reported energies.
/// Native staged contractions cost O(A^5) for target dimension no larger than A;
/// determinant work is additionally as documented by [`super::run`]. All peak
/// storage is admitted before allocation; output retains no arrays.
///
/// # Errors
/// Refuses malformed/nonfinite/asymmetric inputs, invalid shapes/selection/trial,
/// nonfinite enclosures or disjoint symmetry intervals. Memory/cancellation
/// errors propagate with no partial result. No external runtime or fallback.
pub fn run(
    ctx: &Ctx,
    h: &Matrix<f64>,
    g: &[f64],
    coefficients: &Matrix<f64>,
    sector: Sector,
    space: Space,
    trial: &[f64],
) -> Result<Evidence> {
    ctx.check_cancelled()?;
    let (a, n) = (h.rows(), coefficients.cols());
    let plan = work_plan(a, n, sector, space)?;
    let work = ctx.reserve_memory(plan.bytes)?;
    super::super::enclosure::check_environment()?;
    if h.cols() != a
        || g.len() != a.pow(4)
        || coefficients.rows() != a
        || !coefficients.all_finite()
        || trial.len() != plan.selected_dimension
        || trial.iter().any(|v| !v.is_finite())
        || !trial.iter().any(|&v| v != 0.)
    {
        return Err(invalid(
            "invalid orbital transform inputs or selected trial",
        ));
    }
    super::validate(&work, h, g)?;
    let (lo, hi, lg, ug) = contractions::build(&work, h, g, coefficients)?;
    let inner = super::run_impl(&work, &lo, &lg, Some((&hi, &ug)), sector, space, trial)?;
    work.child("orbital_bound_publish")
        .progress(None, None, Some(1.));
    work.check_cancelled()?;
    Ok(Evidence { inner, ao: a })
}
