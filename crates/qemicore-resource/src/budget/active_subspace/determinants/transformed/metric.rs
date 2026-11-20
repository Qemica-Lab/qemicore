//! Enclosed orthonormality correction for a supplied AO overlap matrix.
//!
//! [`super::run`] reads `C^T h C` and the transformed ERIs as integrals of an
//! abstract orthonormal Fock basis. Given an overlap matrix S, the frame metric
//! `G = C^T S C` is a polynomial in the supplied binary64 values, so its defect
//! `D = G - I` can be enclosed. When `delta >= ||D||_inf` is small, G is positive
//! definite and `X = G^(-1/2)` is the binomial series in D. The frame `C X` is
//! exactly orthonormal in S, and its integrals are `X h~ X` and the four-index
//! image of g~ under X. With `eps >= ||X - I||_inf` and entrywise one-norms,
//! `|X h~ X - h~|_1 <= ((1+eps)^2 - 1) |h~|_1` and
//! `|X^(x4) g~ - g~|_1 <= ((1+eps)^4 - 1) |g~|_1`. Every spin-summed operator
//! string has norm at most one, hence the two operators differ in spectral norm
//! by at most `b = ((1+eps)^2 - 1) 2|h~|_1 + ((1+eps)^4 - 1) 2|g~|_1`.
//!
//! This is a statement about the supplied finite arrays. S is an input, not a
//! computed physical overlap; its own generation error is not covered.
use super::comparison::Source;
use super::{Ctx, I, Matrix, Result, invalid};
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};

#[cfg(test)]
mod tests;

/// Version of the metric-defect, series and one-norm composition convention.
pub const METHOD: &str = "supplied-overlap-orthonormality-enclosure/1";
/// Exclusive ceiling on the enclosed `||C^T S C - I||_inf`; larger is refused.
pub const MAX_DEFECT: f64 = 1. / 1024.;
/// Explicit binomial terms of `(I + D)^(-1/2) - I` before the enclosed tail.
pub const SERIES_TERMS: usize = 6;

// (-1)^k binom(2k,k)/4^k for k = 1..=6. Every value is dyadic, hence an exact
// binary64 constant; magnitudes decrease and are below one.
const BINOMIAL: [f64; SERIES_TERMS] = [
    -1. / 2.,
    3. / 8.,
    -5. / 16.,
    35. / 128.,
    -63. / 256.,
    231. / 1024.,
];

/// Immutable scalar evidence for the supplied arrays, not a physical overlap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evidence {
    ao: usize,
    orbitals: usize,
    defect: f64,
    shift: f64,
    one_body: f64,
    two_body: f64,
    correction: f64,
}
impl Evidence {
    /// Supplied AO dimension.
    pub fn ao_functions(&self) -> usize {
        self.ao
    }
    /// Target spatial-orbital count of the supplied frame.
    pub fn orbitals(&self) -> usize {
        self.orbitals
    }
    /// Upper bound delta on the maximum absolute row sum of `C^T S C - I`.
    /// It includes this enclosure's own width, so it can exceed the exact defect.
    pub fn metric_defect_upper(&self) -> f64 {
        self.defect
    }
    /// Upper bound eps on the maximum absolute row sum of `(C^T S C)^(-1/2) - I`.
    pub fn orthonormalizer_shift_upper(&self) -> f64 {
        self.shift
    }
    /// Upper bound on `2 sum |(C^T h C)_pq|`, the spin-summed one-body weight.
    pub fn one_body_weight_upper_ha(&self) -> f64 {
        self.one_body
    }
    /// Upper bound on `2 sum |(pq|rs)|` of the transformed ERIs, spin-summed.
    pub fn two_body_weight_upper_ha(&self) -> f64 {
        self.two_body
    }
    /// Upper bound b on the spectral norm of the operator difference, in Hartree.
    pub fn correction_upper_ha(&self) -> f64 {
        self.correction
    }
    /// Two-sided Bound about any eigenvalue of the abstract orthonormal model.
    /// The matching eigenvalue of the Lowdin-orthonormalized frame is within b.
    pub fn term(&self) -> ErrorTerm {
        let mut term =
            ErrorTerm::symmetric(TermKind::Numeric, self.correction, ConfidenceBasis::Bound);
        term.source = Some(format!(
            "{METHOD}: {} AO functions, {} target orbitals; metric defect <= {:e}, orthonormalizer shift <= {:e}. Exact supplied binary64 overlap, AO integrals and coefficients; bounds the spectral norm between the operator that reads the transformed integrals as orthonormal and the operator of the frame C (C^T S C)^(-1/2), on every particle sector and on coordinate-determinant restrictions taken in that Lowdin frame. Coefficient one-norm bound, not a tight estimate. The supplied overlap is not verified to be the physical overlap; earlier AO integral and overlap generation, SCF/selection accuracy and molecule/job provenance are not covered.",
            self.ao, self.orbitals, self.defect, self.shift
        ));
        term
    }
}

/// Complete metric, transform and weight peak; caller-owned inputs additional.
///
/// # Errors
/// Refuses more than 32 AOs, more than eight target orbitals, or more target
/// orbitals than AOs. Never truncates a frame to fit.
pub fn workspace_bytes(ao: usize, orbitals: usize) -> Result<u64> {
    if ao > super::MAX_AO || orbitals > super::super::MAX_ORBITALS || orbitals > ao {
        return Err(invalid("unsupported AO/target metric dimensions"));
    }
    let (a, n) = (ao as u64, orbitals as u64);
    Ok(64 * a.pow(4) + 256 * a * a + 1024 * n * n + (1 << 20))
}

/// Bound the cost of reading a supplied frame as orthonormal in a supplied S.
///
/// The overlap, AO h, chemists' ERIs and rectangular coefficients are exact
/// binary64 reals. S must be finite and exactly symmetric; asymmetry is refused,
/// never repaired. Neither positive definiteness nor unit diagonal of S is
/// required: only `G = C^T S C` enters. Source conventions are [`super::run`]'s.
///
/// Enclose G by the staged contractions, `D = G - I` and its maximum absolute
/// row sum delta. Refuse unless `delta < 2^-10`. Then G is symmetric positive
/// definite and `X = G^(-1/2) = sum_k c_k D^k`. Six explicit interval terms and
/// the entrywise tail `delta^7/(1-delta)` enclose `X - I`; eps is its maximum
/// absolute row sum. The reported correction is
/// `((1+eps)^2-1) 2|h~|_1 + ((1+eps)^4-1) 2|g~|_1` with enclosed one-norms of
/// the transformed integrals, every step rounded outward.
///
/// It bounds the spectral norm of `H(X h~ X, X^(x4) g~) - H(h~, g~)` on the
/// whole Fock space. By Weyl's inequality same-index eigenvalues differ by no
/// more in every particle sector, and in every coordinate-determinant
/// restriction whose core/active masks are read in the frame `C X`. Full-sector
/// spectra do not depend on the choice of orthonormalization; restrictions do.
/// Common scalar constants cancel. This is a one-norm bound and can exceed the
/// actual shift by orders of magnitude. With the restriction loss L of
/// [`super::run`] about the model's selected ground energy E, the full-sector
/// ground energy of the frame `C X` lies in `[E - L - b, E + b]`; this API
/// returns b alone and performs no such composition.
///
/// NOT covered: whether S is the physical overlap of the functions h and the
/// ERIs were integrated over, earlier AO generation, SCF/selection accuracy,
/// and any job or molecule identity. No public job reaches this API yet.
/// Cost is O(A^5) with every peak admitted before allocation; output retains
/// no arrays. Default IEEE nearest-even arithmetic with gradual underflow.
///
/// # Errors
/// Refuses unsupported dimensions, malformed/nonfinite/asymmetric inputs, an
/// enclosed defect not below 2^-10, nonfinite enclosures and disjoint symmetry
/// intervals. Memory and cancellation propagate; no partial evidence, repaired
/// overlap or unenclosed fallback is returned.
pub fn run(ctx: &Ctx, overlap: &Matrix<f64>, source: Source<'_>) -> Result<Evidence> {
    ctx.check_cancelled()?;
    let (a, n) = (source.one_body.rows(), source.coefficients.cols());
    let work = ctx.reserve_memory(workspace_bytes(a, n)?)?;
    super::super::super::enclosure::check_environment()?;
    if overlap.rows() != a
        || overlap.cols() != a
        || source.one_body.cols() != a
        || source.two_body.len() != a.pow(4)
        || source.coefficients.rows() != a
        || !source.coefficients.all_finite()
    {
        return Err(invalid(
            "invalid overlap, source or coefficient shapes for the frame metric",
        ));
    }
    symmetric(&work, overlap)?;
    super::super::validate(&work, source.one_body, source.two_body)?;
    let (d, defect) = defect(&work, overlap, source.coefficients)?;
    if defect.is_nan() || defect >= MAX_DEFECT {
        return Err(super::super::super::numeric(
            "enclosed frame metric defect is not below 2^-10",
        ));
    }
    let (_, shift) = inverse_root(&work, &d, n, defect)?;
    drop(d);
    let (lo, hi, lg, ug) =
        super::contractions::build(&work, source.one_body, source.two_body, source.coefficients)?;
    work.child("orbital_metric_weights")
        .progress(None, None, None);
    work.check_cancelled()?;
    let one_body = weight(lo.as_slice(), hi.as_slice())?;
    let two_body = weight(&lg, &ug)?;
    let correction = correction(shift, one_body, two_body)?;
    work.child("orbital_metric_publish")
        .progress(None, None, Some(1.));
    work.check_cancelled()?;
    Ok(Evidence {
        ao: a,
        orbitals: n,
        defect,
        shift,
        one_body,
        two_body,
        correction,
    })
}

#[allow(clippy::float_cmp)] // Exact supplied overlap, not tolerance-based repair.
fn symmetric(ctx: &Ctx, s: &Matrix<f64>) -> Result<()> {
    ctx.child("orbital_metric_validate")
        .progress(None, None, None);
    ctx.check_cancelled()?;
    for p in 0..s.rows() {
        for q in 0..=p {
            if !s.get(p, q).is_finite() || s.get(p, q) != s.get(q, p) {
                return Err(invalid(
                    "overlap matrix must be finite and exactly symmetric",
                ));
            }
        }
    }
    Ok(())
}

fn magnitude(v: I) -> I {
    I::point(v.lo.abs().max(v.hi.abs()))
}

// Upper endpoint of the largest absolute row sum of a row-major n-by-n array.
fn row_norm(values: &[I], n: usize) -> Result<f64> {
    let mut norm = 0_f64;
    for row in values.chunks_exact(n.max(1)) {
        let mut sum = I::ZERO;
        for &v in row {
            sum = sum.plus(magnitude(v))?;
        }
        norm = norm.max(sum.hi);
    }
    Ok(norm)
}

// Row-major enclosure of D = C^T S C - I and delta >= ||D||_inf.
fn defect(ctx: &Ctx, s: &Matrix<f64>, c: &Matrix<f64>) -> Result<(Vec<I>, f64)> {
    ctx.child("orbital_metric_overlap")
        .progress(None, None, None);
    ctx.check_cancelled()?;
    let n = c.cols();
    let (lo, hi) = super::contractions::one(ctx, s, c)?;
    let mut d = Vec::with_capacity(n * n);
    for p in 0..n {
        for q in 0..n {
            let g = I {
                lo: lo.get(p, q),
                hi: hi.get(p, q),
            };
            d.push(if p == q { g.minus(I::point(1.))? } else { g });
        }
    }
    let delta = row_norm(&d, n)?;
    Ok((d, delta))
}

// Row-major enclosure of (I + D)^(-1/2) - I and eps >= its row-sum norm.
// |c_k| <= 1 and |(D^k)_pq| <= ||D||_inf^k bound every omitted entry by the
// geometric tail, which needs delta < 1; the caller has enforced 2^-10.
fn inverse_root(ctx: &Ctx, d: &[I], n: usize, delta: f64) -> Result<(Vec<I>, f64)> {
    let mut power = d.to_vec();
    let mut shift = vec![I::ZERO; n * n];
    for (k, &c) in BINOMIAL.iter().enumerate() {
        ctx.child("orbital_metric_series")
            .progress(Some(k as u64), None, None);
        ctx.check_cancelled()?;
        if k > 0 {
            let mut next = vec![I::ZERO; n * n];
            for p in 0..n {
                for q in 0..n {
                    for r in 0..n {
                        next[p * n + q] =
                            next[p * n + q].plus(power[p * n + r].times(d[r * n + q])?)?;
                    }
                }
            }
            power = next;
        }
        for (slot, &v) in shift.iter_mut().zip(&power) {
            *slot = slot.plus(I::point(c).times(v)?)?;
        }
    }
    let delta = I::point(delta);
    let mut tail = delta;
    for _ in 0..SERIES_TERMS {
        tail = tail.times(delta)?;
    }
    let tail = tail.over(I::point(1.).minus(delta)?)?.hi;
    let tail = I {
        lo: -tail,
        hi: tail,
    };
    for slot in &mut shift {
        *slot = slot.plus(tail)?;
    }
    let eps = row_norm(&shift, n)?;
    Ok((shift, eps))
}

// Upper endpoint of 2 sum max(|lo|,|hi|): both spins of every operator string.
fn weight(lo: &[f64], hi: &[f64]) -> Result<f64> {
    let mut sum = I::ZERO;
    for (&lo, &hi) in lo.iter().zip(hi) {
        sum = sum.plus(magnitude(I { lo, hi }))?;
    }
    Ok(sum.times(I::point(2.))?.hi)
}

// Upper endpoint of ((1+eps)^2-1) w1 + ((1+eps)^4-1) w2, in cancellation-free
// form: e1 = eps (2+eps) and (1+e1)^2-1 = e1 (2+e1). All operands nonnegative.
fn correction(eps: f64, one_body: f64, two_body: f64) -> Result<f64> {
    let (eps, two) = (I::point(eps), I::point(2.));
    let first = eps.times(two.plus(eps)?)?;
    let second = first.times(two.plus(first)?)?;
    Ok(first
        .times(I::point(one_body))?
        .plus(second.times(I::point(two_body))?)?
        .hi)
}
