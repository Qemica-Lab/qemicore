//! One-sided ground-energy loss from a coordinate-subspace restriction.
//!
//! For `H = [[A,B],[B^T,C]]`, let a = min spectrum(A), ell <= min spectrum(C),
//! beta >= ||B||_2, and u >= a from any nonzero trial in A. Cauchy-Schwarz
//! gives `min spectrum(H) >= min spectrum([[a,-beta],[-beta,ell]])`.
//! Therefore 0 <= a-min spectrum(H) <= (sqrt(g²+4 beta²)-g)/2, g=ell-u.
//! The right side increases with u and beta and decreases with ell.
//!
//! Every supplied binary64 entry is interpreted as an exact real number.
//! Adjacent-number enclosures cover this API's arithmetic, not earlier matrix
//! assembly, basis/factorization/embedding errors or an incomplete sector.
//! No eigensolver, approximate spectral gap, physical root or molecular binding
//! is assumed. This API does not replace the workflow's active-space heuristics.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind},
};
use qemicore_tensor::dense::Matrix;

mod enclosure;
use enclosure::Interval as I;

pub mod determinants;
pub mod gaussian;

/// Version of the supplied-matrix arithmetic and block-comparison convention.
pub const METHOD: &str = "finite-matrix-active-subspace-enclosure/1";
/// Explicit dense-input/work ceiling; not a scalable determinant solver.
pub const MAX_DIMENSION: usize = 4096;

/// Immutable evidence for the exact supplied matrix, not molecular provenance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Evidence {
    dimension: usize,
    selected: usize,
    trial_upper: f64,
    complement_lower: Option<f64>,
    coupling_upper: f64,
    loss_upper: f64,
}

impl Evidence {
    /// Full finite-matrix dimension, not a spatial-orbital count.
    pub fn dimension(&self) -> usize {
        self.dimension
    }
    /// Dimension of the selected coordinate subspace.
    pub fn selected_dimension(&self) -> usize {
        self.selected
    }
    /// Upper enclosure of the selected trial Rayleigh quotient in Hartree.
    /// This is not asserted to equal the selected ground-state energy.
    pub fn trial_energy_upper_ha(&self) -> f64 {
        self.trial_upper
    }
    /// Gershgorin lower enclosure of the excluded block, absent for full space.
    pub fn complement_lower_ha(&self) -> Option<f64> {
        self.complement_lower
    }
    /// Upper enclosure of the inter-block spectral norm in Hartree.
    pub fn coupling_norm_upper_ha(&self) -> f64 {
        self.coupling_upper
    }
    /// Upper bound on min spectrum(A) minus min spectrum(H), in Hartree.
    pub fn loss_upper_ha(&self) -> f64 {
        self.loss_upper
    }

    /// One-sided correction about the *selected ground energy*, not trial energy.
    /// The caller must bind the exact full matrix and selected subspace to its
    /// actual calculation. No integral assembly or other physical error is added.
    pub fn term(&self) -> ErrorTerm {
        let mut term = ErrorTerm::symmetric(
            TermKind::ActiveSpace,
            self.loss_upper,
            ConfidenceBasis::Bound,
        );
        term.plus = 0.;
        term.source = Some(format!(
            "{METHOD}: {} of {} coordinate states; exact supplied real symmetric matrix only, with outward-enclosed block comparison. Applies about its selected lowest eigenvalue, not the trial Rayleigh quotient. Prior matrix assembly, physical basis/factorization/embedding errors and omitted sectors are excluded; molecular binding is the caller's responsibility.",
            self.selected, self.dimension
        ));
        term
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "active_subspace".into(),
        message: message.into(),
    }
}
fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "active_subspace/enclosure".into(),
        message: message.into(),
    }
}

/// Conservative O(n) scratch admission, rounded upward to a MiB class.
/// Borrowed input matrix, indices and trial are additional; scalar-only output
/// has no retained allocation. No n-by-n matrix or eigensolver is allocated.
///
/// # Errors
/// Refuses zero or more than [`MAX_DIMENSION`] states.
pub fn workspace_bytes(dimension: usize) -> Result<u64> {
    if !(1..=MAX_DIMENSION).contains(&dimension) {
        return Err(invalid("matrix dimension must be 1..=4096"));
    }
    Ok(((96 * dimension as u64 + (1 << 20) + (1 << 20) - 1) >> 20) << 20)
}

/// Bound the lowest-eigenvalue loss of an explicitly selected coordinate space.
///
/// The matrix is real, finite, exactly symmetric and expressed in an orthonormal
/// basis, in Hartree. Selection is nonempty, strictly ascending and in range;
/// trial coefficients follow its order and need not be normalized or stationary.
/// Subtract the first diagonal entry as a common scalar before enclosed matrix
/// rescaling; restore it in energy evidence, not in loss or coupling bounds.
/// Matrix/trial rescaling is enclosed, not a change of the supplied operator.
/// All basic operations and square roots use adjacent binary64 endpoints under
/// the default IEEE environment. Finite underflow is enclosed; fast-math and
/// flush-to-zero execution are unsupported. Signed zero is mathematically zero.
/// A few environment probes detect common violations, not arbitrary host faults.
///
/// Full space has exactly zero truncation. Zero coupling alone does NOT imply
/// zero loss: an excluded lower state can be the full ground state. No total-spin,
/// physical accuracy, integral-assembly or chemical-selection claim follows.
///
/// # Errors
/// Refuses malformed inputs, nonfinite endpoint arithmetic, unsupported floating
/// environment, unresolvable positive trial norm, insufficient memory or
/// cancellation. No partial evidence is returned.
pub fn run(ctx: &Ctx, matrix: &Matrix<f64>, selected: &[usize], trial: &[f64]) -> Result<Evidence> {
    run_impl(ctx, matrix, None, selected, trial)
}

// The determinant adapter supplies enclosing endpoints of one exact symmetric
// operator. Keep this private: its evidence must retain the adapter's scope.
fn run_impl(
    ctx: &Ctx,
    matrix: &Matrix<f64>,
    upper: Option<&Matrix<f64>>,
    selected: &[usize],
    trial: &[f64],
) -> Result<Evidence> {
    ctx.check_cancelled()?;
    let n = matrix.rows();
    let work = ctx.reserve_memory(workspace_bytes(n)?)?;
    enclosure::check_environment()?;
    if matrix.cols() != n
        || selected.is_empty()
        || selected.len() > n
        || selected.len() != trial.len()
        || selected.iter().any(|&i| i >= n)
        || selected.windows(2).any(|w| w[0] >= w[1])
        || trial.iter().any(|x| !x.is_finite())
    {
        return Err(invalid(
            "square matrix, ordered nonempty selection and finite matching trial required",
        ));
    }
    let trial_scale = trial.iter().fold(0_f64, |v, x| v.max(x.abs()));
    if trial_scale == 0. {
        return Err(invalid("trial vector must be nonzero"));
    }
    let shift = matrix.get(0, 0);
    let scale = validate(&work, matrix, upper, shift)?.max(f64::from_bits(1));
    let coefficients = trial
        .iter()
        .map(|&x| I::point(x).over(I::point(trial_scale)))
        .collect::<Result<Vec<_>>>()?;
    let frame = Centered {
        matrix,
        upper,
        shift,
        scale,
    };
    let u = rayleigh(&work, &frame, selected, &coefficients)?;
    let mut evidence = Evidence {
        dimension: n,
        selected: selected.len(),
        trial_upper: I::point(u)
            .times(I::point(scale))?
            .plus(I::point(shift))?
            .hi,
        complement_lower: None,
        coupling_upper: 0.,
        loss_upper: 0.,
    };
    if selected.len() != n {
        let (ell, beta) = complement(&work, &frame, selected)?;
        let gap = I::point(ell).minus(I::point(u))?.lo;
        let loss = comparison(gap, beta)?;
        evidence.complement_lower = Some(
            I::point(ell)
                .times(I::point(scale))?
                .plus(I::point(shift))?
                .lo,
        );
        evidence.coupling_upper = I::point(beta).times(I::point(scale))?.hi;
        evidence.loss_upper = I::point(loss).times(I::point(scale))?.hi;
    }
    work.child("active_subspace_publish")
        .progress(None, None, Some(1.));
    work.check_cancelled()?;
    Ok(evidence)
}

#[allow(clippy::float_cmp)] // Exact symmetry binds the exact supplied matrix.
fn validate(ctx: &Ctx, h: &Matrix<f64>, upper: Option<&Matrix<f64>>, shift: f64) -> Result<f64> {
    if upper.is_some_and(|u| u.rows() != h.rows() || u.cols() != h.cols()) {
        return Err(invalid("enclosure endpoint shapes differ"));
    }
    let mut scale = 0_f64;
    for i in 0..h.rows() {
        ctx.child("active_subspace_validate")
            .progress(Some(i as u64), None, None);
        ctx.check_cancelled()?;
        for j in 0..h.cols() {
            let x = h.get(i, j);
            let hi = upper.map_or(x, |u| u.get(i, j));
            if !x.is_finite()
                || !hi.is_finite()
                || x > hi
                || x != h.get(j, i)
                || upper.is_some_and(|u| hi != u.get(j, i))
            {
                return Err(invalid(
                    "matrix must be finite and exactly symmetric; no averaging",
                ));
            }
            let centered = if i == j {
                I { lo: x, hi }.minus(I::point(shift))?
            } else {
                I { lo: x, hi }
            };
            scale = scale.max(centered.lo.abs().max(centered.hi.abs()));
        }
    }
    Ok(scale)
}

struct Centered<'a> {
    matrix: &'a Matrix<f64>,
    upper: Option<&'a Matrix<f64>>,
    shift: f64,
    scale: f64,
}
impl Centered<'_> {
    fn entry(&self, i: usize, j: usize) -> Result<I> {
        let lo = self.matrix.get(i, j);
        let x = I {
            lo,
            hi: self.upper.map_or(lo, |u| u.get(i, j)),
        };
        let centered = if i == j {
            x.minus(I::point(self.shift))?
        } else {
            x
        };
        centered.over(I::point(self.scale))
    }
}

fn rayleigh(ctx: &Ctx, h: &Centered<'_>, selected: &[usize], c: &[I]) -> Result<f64> {
    let mut numerator = I::ZERO;
    let mut norm = I::ZERO;
    for (i, &p) in selected.iter().enumerate() {
        ctx.child("active_subspace_rayleigh")
            .progress(Some(i as u64), None, None);
        ctx.check_cancelled()?;
        norm = norm.plus(c[i].squared()?)?;
        for (j, &q) in selected.iter().enumerate() {
            let value = h.entry(p, q)?;
            numerator = numerator.plus(c[i].times(value)?.times(c[j])?)?;
        }
    }
    if norm.lo <= 0. {
        return Err(numeric("positive trial norm cannot be enclosed"));
    }
    Ok(numerator.over(norm)?.hi)
}

fn complement(ctx: &Ctx, h: &Centered<'_>, selected: &[usize]) -> Result<(f64, f64)> {
    let n = h.matrix.rows();
    let mut included = vec![false; n];
    for &i in selected {
        included[i] = true;
    }
    let mut row_sums = vec![I::ZERO; n];
    let mut max_column = 0_f64;
    let mut frobenius_squared = I::ZERO;
    let mut ell = f64::INFINITY;
    for i in 0..n {
        ctx.child("active_subspace_complement")
            .progress(Some(i as u64), None, None);
        ctx.check_cancelled()?;
        if included[i] {
            continue;
        }
        let mut radius = I::ZERO;
        let mut column = I::ZERO;
        for j in 0..n {
            if i == j {
                continue;
            }
            let entry = h.entry(i, j)?;
            let absolute = I::point(entry.lo.abs().max(entry.hi.abs()));
            if included[j] {
                row_sums[j] = row_sums[j].plus(absolute)?;
                column = column.plus(absolute)?;
                frobenius_squared = frobenius_squared.plus(absolute.squared()?)?;
            } else {
                radius = radius.plus(absolute)?;
            }
        }
        max_column = max_column.max(column.hi);
        let diagonal = h.entry(i, i)?;
        ell = ell.min(diagonal.minus(radius)?.lo);
    }
    let max_row = row_sums.iter().fold(0_f64, |v, x| v.max(x.hi));
    let product = I::point(max_row).times(I::point(max_column))?;
    let beta = product
        .nonnegative()
        .sqrt()?
        .hi
        .min(frobenius_squared.nonnegative().sqrt()?.hi);
    Ok((ell, beta))
}

fn comparison(gap: f64, beta: f64) -> Result<f64> {
    if beta == 0. {
        return Ok((-gap).max(0.));
    }
    let g = I::point(gap);
    let b2 = I::point(beta).squared()?;
    let root = g
        .squared()?
        .plus(I::point(4.).times(b2)?)?
        .nonnegative()
        .sqrt()?;
    let value = if gap >= 0. {
        I::point(2.).times(b2)?.over(root.plus(g)?)?
    } else {
        root.minus(g)?.over(I::point(2.))?
    };
    Ok(value.hi)
}
