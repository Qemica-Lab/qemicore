//! Outward-rounded AO integrals of contracted s-type Gaussians.
//!
//! For unnormalized primitives `exp(-a|r-A|^2)` and `exp(-b|r-B|^2)` write
//! `p = a+b`, `mu = ab/p`, `P = (aA+bB)/p` and `K = exp(-mu|A-B|^2)`. Then
//!
//! ```text
//! S = (pi/p)^(3/2) K
//! T = mu (3 - 2 mu |A-B|^2) S
//! V = -Z (2 pi/p) K F0(p|P-C|^2)
//! (ab|cd) = 2 pi^(5/2) K_ab K_cd F0(pq/(p+q) |P-Q|^2) / (p q sqrt(p+q))
//! ```
//!
//! with `q = c+d`, Q the second product centre and `F0(x) = int_0^1
//! exp(-x t^2) dt`. Each is a finite composition of sums, products, quotients,
//! square roots, pi, the exponential and F0, so the contracted integral of
//! stored binary64 exponents, coefficients, centres and charges can be enclosed
//! by adjacent-number arithmetic and explicitly bounded series.
//!
//! The product centre is never formed from absolute coordinates. It enters only
//! as `P - C = (A - C) + (b/p)(B - A)`, so every endpoint depends on coordinate
//! differences alone and the width does not grow with distance from the origin.
//!
//! The statement is about the stored basis: every supplied binary64 value is an
//! exact real, nuclei are points and the operators are nonrelativistic. Whether
//! the stored values are the intended basis set, normalization or geometry is
//! not examined. Functions above s are refused, never approximated.
use super::determinants::transformed::comparison::Source;
use super::{I, numeric};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind},
};
use qemicore_tensor::dense::Matrix;

mod series;
#[cfg(test)]
mod tests;

/// Version of the closed forms, series remainders and endpoint convention.
pub const METHOD: &str = "s-gaussian-ao-integral-enclosure/1";
/// Explicit ceiling on contracted functions, independent of available memory.
pub const MAX_AO: usize = 32;
/// Explicit ceiling on the primitives of one contracted function.
pub const MAX_PRIMITIVES: usize = 16;
/// Explicit ceiling on point nuclei.
pub const MAX_NUCLEI: usize = 32;

/// One contracted shell of the stored basis; every value an exact binary64 real.
#[derive(Clone, Copy, Debug)]
pub struct Shell<'a> {
    /// Angular momentum. Only 0 is supported; anything else is refused.
    pub angular_momentum: u32,
    /// Centre, in Bohr.
    pub center: [f64; 3],
    /// Primitive exponents, in Bohr^-2; finite and positive.
    pub exponents: &'a [f64],
    /// Contraction coefficients, one per exponent, already carrying every
    /// primitive and contracted normalization factor. Not normalized again.
    pub coefficients: &'a [f64],
}

/// One point nucleus.
#[derive(Clone, Copy, Debug)]
pub struct Nucleus {
    /// Charge in units of e; finite and nonnegative.
    pub charge: f64,
    /// Position, in Bohr.
    pub center: [f64; 3],
}

/// Scalar evidence of one enclosure; widths are of the endpoints, not errors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evidence {
    ao: usize,
    primitives: usize,
    nuclei: usize,
    widths: [f64; 4],
}
impl Evidence {
    /// Contracted s functions, one per supplied shell.
    pub fn ao_functions(&self) -> usize {
        self.ao
    }
    /// Primitives summed over every supplied shell.
    pub fn primitives(&self) -> usize {
        self.primitives
    }
    /// Supplied point nuclei, including any of zero charge.
    pub fn nuclei(&self) -> usize {
        self.nuclei
    }
    /// Upper bound on the largest `upper - lower` over overlap entries.
    pub fn overlap_width_upper(&self) -> f64 {
        self.widths[0]
    }
    /// Upper bound on the largest endpoint width over kinetic entries, Hartree.
    pub fn kinetic_width_upper_ha(&self) -> f64 {
        self.widths[1]
    }
    /// Upper bound on the largest endpoint width over nuclear-attraction entries.
    pub fn nuclear_width_upper_ha(&self) -> f64 {
        self.widths[2]
    }
    /// Upper bound on the largest endpoint width over repulsion integrals.
    pub fn repulsion_width_upper_ha(&self) -> f64 {
        self.widths[3]
    }
}

/// Endpoints of S, T, V and the unscreened ERIs of one stored s-type basis.
///
/// Matrices are indexed by shell order. ERIs are chemists' `(pq|rs)`, flat
/// row-major `((p*A+q)*A+r)*A+s`. Lower and upper arrays are exactly symmetric:
/// one canonical element is enclosed and copied to its permutations.
///
/// The charge for these arrays, [`retained_bytes`] (at most 16 MiB of ERI
/// endpoints and 48 KiB of matrices), stays admitted against the caller's
/// context until this is dropped. Immutable and not clonable, so no uncharged
/// copy of the endpoints can be made through it.
#[derive(Debug)]
pub struct Integrals {
    overlap: [Matrix<f64>; 2],
    kinetic: [Matrix<f64>; 2],
    nuclear: [Matrix<f64>; 2],
    repulsion: [Vec<f64>; 2],
    evidence: Evidence,
    _storage: Ctx,
}
impl Integrals {
    /// Lower and upper endpoints of the overlap matrix.
    pub fn overlap(&self) -> (&Matrix<f64>, &Matrix<f64>) {
        (&self.overlap[0], &self.overlap[1])
    }
    /// Lower and upper endpoints of the kinetic-energy matrix, in Hartree.
    pub fn kinetic(&self) -> (&Matrix<f64>, &Matrix<f64>) {
        (&self.kinetic[0], &self.kinetic[1])
    }
    /// Lower and upper endpoints of the nuclear-attraction matrix, in Hartree.
    pub fn nuclear(&self) -> (&Matrix<f64>, &Matrix<f64>) {
        (&self.nuclear[0], &self.nuclear[1])
    }
    /// Lower and upper endpoints of the dense repulsion integrals, in Hartree.
    pub fn repulsion(&self) -> (&[f64], &[f64]) {
        (&self.repulsion[0], &self.repulsion[1])
    }
    /// Dimensions and the largest endpoint width of each block.
    pub fn evidence(&self) -> Evidence {
        self.evidence
    }
}

/// Scalar evidence that supplied binary64 AO arrays are close to an enclosure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Discrepancy {
    ao: usize,
    orbitals: usize,
    overlap: [f64; 2],
    one_body: [f64; 2],
    two_body: [f64; 2],
    norm: f64,
}
impl Discrepancy {
    /// AO dimension of the enclosure and of the supplied arrays.
    pub fn ao_functions(&self) -> usize {
        self.ao
    }
    /// Columns of the supplied coefficient frame.
    pub fn orbitals(&self) -> usize {
        self.orbitals
    }
    /// Upper bound on every `|S_supplied - S_stored-basis|` entry.
    pub fn overlap_maximum_upper(&self) -> f64 {
        self.overlap[0]
    }
    /// Upper bound on the entrywise one-norm of `C^T (S_supplied - S) C`, hence
    /// on its maximum absolute row sum. Reported, not composed into the term.
    pub fn overlap_weighted_upper(&self) -> f64 {
        self.overlap[1]
    }
    /// Upper bound on every `|h_supplied - (T+V)|` entry, in Hartree.
    pub fn one_body_maximum_upper_ha(&self) -> f64 {
        self.one_body[0]
    }
    /// Upper bound on the entrywise one-norm of the transformed one-body
    /// difference, in Hartree.
    pub fn one_body_weighted_upper_ha(&self) -> f64 {
        self.one_body[1]
    }
    /// Upper bound on every absolute ERI difference, in Hartree.
    pub fn two_body_maximum_upper_ha(&self) -> f64 {
        self.two_body[0]
    }
    /// Upper bound on the entrywise one-norm of the transformed ERI difference.
    pub fn two_body_weighted_upper_ha(&self) -> f64 {
        self.two_body[1]
    }
    /// Upper bound on the spectral norm of the operator difference, in Hartree.
    pub fn operator_norm_upper_ha(&self) -> f64 {
        self.norm
    }
    /// Symmetric eigenvalue-shift bound between the operator of the supplied
    /// arrays and that of the stored-basis integrals, both in the frame C.
    pub fn term(&self) -> ErrorTerm {
        let mut term = ErrorTerm::symmetric(TermKind::Numeric, self.norm, ConfidenceBasis::Bound);
        term.source = Some(format!(
            "{METHOD}: supplied binary64 {}-AO h and ERIs against outward-enclosed closed-form integrals of the stored s-type Gaussian basis, in the supplied {}-orbital coefficient frame read as orthonormal. Coefficient one-norm bound on the operator difference, not a tight estimate. The stored exponents, coefficients, centres and charges are exact inputs: basis-set and geometry provenance, normalization, functions above s, physical orbital orthonormality, SCF/selection accuracy and later active/factor/encoding replacements are not covered.",
            self.ao, self.orbitals
        ));
        term
    }
}

fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("gaussian.{field}"),
        message: message.into(),
    }
}

// A numeric refusal of the endpoint arithmetic, named by block and shells.
// Every other error passes through unchanged.
fn located(error: QError, what: impl FnOnce() -> String) -> QError {
    match error {
        QError::Numeric { message, .. } => QError::Numeric {
            operation: "active_subspace/gaussian".into(),
            message: format!(
                "{} cannot be enclosed in binary64 endpoint arithmetic: {message}",
                what()
            ),
        },
        other => other,
    }
}

/// Complete enclosure peak: returned endpoint arrays and the primitive-pair
/// table. Caller-owned shells and nuclei are additional. Of this,
/// [`retained_bytes`] stays admitted with the returned [`Integrals`].
///
/// `primitives` is the total over every shell.
///
/// # Errors
/// Refuses no or more than [`MAX_AO`] functions, a primitive total below the
/// function count or above [`MAX_PRIMITIVES`] per function, and more than
/// [`MAX_NUCLEI`] nuclei. Nothing is truncated to fit.
pub fn workspace_bytes(ao: usize, primitives: usize, nuclei: usize) -> Result<u64> {
    if !(1..=MAX_AO).contains(&ao) {
        return Err(invalid("shells", "function count must be 1..=32"));
    }
    if primitives < ao || primitives > ao * MAX_PRIMITIVES {
        return Err(invalid(
            "shells",
            "each function needs 1..=16 primitives with matching coefficients",
        ));
    }
    if nuclei > MAX_NUCLEI {
        return Err(invalid("nuclei", "at most 32 point nuclei"));
    }
    let (a, k) = (ao as u64, primitives as u64);
    Ok(16 * a.pow(4) + 64 * a * a + 96 * k * k + (1 << 20))
}

/// Share of [`workspace_bytes`] that outlives [`run`]: two ERI endpoint arrays
/// and six matrices, `16 A^4 + 48 A^2` bytes. Charged until the result drops.
///
/// # Errors
/// Refuses an AO count outside `1..=32`.
pub fn retained_bytes(ao: usize) -> Result<u64> {
    if !(1..=MAX_AO).contains(&ao) {
        return Err(invalid("shells", "function count must be 1..=32"));
    }
    let a = ao as u64;
    Ok(16 * a.pow(4) + 48 * a * a)
}

/// Scalar scratch of [`Integrals::discrepancy`]; borrowed arrays are additional.
///
/// # Errors
/// Refuses an AO count outside `1..=32` and more target columns than AOs.
pub fn discrepancy_workspace_bytes(ao: usize, orbitals: usize) -> Result<u64> {
    if !(1..=MAX_AO).contains(&ao) || orbitals > ao {
        return Err(invalid(
            "source",
            "unsupported AO/target dimensions for the source discrepancy",
        ));
    }
    Ok(4096 + 32 * ao as u64)
}

// Product-centre data of one primitive pair of shells centred at A and B.
// `offset` is (b/p)(B - A), so the product centre is A + offset; `weight` is
// c_a c_b K / p.
#[derive(Clone, Copy)]
struct Pair {
    p: I,
    offset: [I; 3],
    weight: I,
}

// A point centre has no offset.
const AT_CENTRE: [I; 3] = [I::ZERO; 3];

fn negate(v: I) -> I {
    I {
        lo: -v.hi,
        hi: -v.lo,
    }
}

// |(A + da) - (C + dc)|^2 as sum of ((A - C) + da - dc)^2 over the axes, A and
// C exact points. Only coordinate differences are formed: equal coordinates
// give exactly zero, and a rigid translation that is exact in binary64 changes
// no endpoint bit.
fn gap(a: &[f64; 3], da: &[I; 3], c: &[f64; 3], dc: &[I; 3]) -> Result<I> {
    let mut sum = I::ZERO;
    for axis in 0..3 {
        let between = I::point(a[axis]).minus(I::point(c[axis]))?;
        sum = sum.plus(between.plus(da[axis])?.minus(dc[axis])?.squared()?)?;
    }
    Ok(sum.nonnegative())
}

// Upper endpoint of hi - lo; identical endpoints give exactly zero.
fn width(lo: f64, hi: f64) -> Result<f64> {
    Ok(I::point(hi).minus(I::point(lo))?.hi)
}

// The first shell above s, by index. Checked before any count, admission or
// arithmetic, so such a basis is never reported as a size or memory problem.
fn s_only(shells: &[Shell<'_>]) -> Result<()> {
    if let Some((index, s)) = shells
        .iter()
        .enumerate()
        .find(|(_, s)| s.angular_momentum != 0)
    {
        return Err(QError::Unsupported {
            what: format!(
                "angular momentum l = {} of shell {index} in the enclosed Gaussian source",
                s.angular_momentum
            ),
            hint: Some(
                "only s functions have enclosed closed forms here; higher shells are refused, not approximated"
                    .into(),
            ),
        });
    }
    Ok(())
}

fn validate(ctx: &Ctx, shells: &[Shell<'_>], nuclei: &[Nucleus]) -> Result<()> {
    ctx.child("gaussian_source_validate")
        .progress(None, None, None);
    ctx.check_cancelled()?;
    for shell in shells {
        if shell.exponents.len() != shell.coefficients.len()
            || !(1..=MAX_PRIMITIVES).contains(&shell.exponents.len())
        {
            return Err(invalid(
                "shells",
                "each function needs 1..=16 primitives with matching coefficients",
            ));
        }
        if shell.exponents.iter().any(|a| !(a.is_finite() && *a > 0.)) {
            return Err(invalid("shells", "exponents must be finite and positive"));
        }
        if shell.coefficients.iter().any(|c| !c.is_finite())
            || shell.center.iter().any(|x| !x.is_finite())
        {
            return Err(invalid("shells", "coefficients and centres must be finite"));
        }
    }
    if nuclei.iter().any(|n| {
        !(n.charge.is_finite() && n.charge >= 0.) || n.center.iter().any(|x| !x.is_finite())
    }) {
        return Err(invalid(
            "nuclei",
            "charges must be finite and nonnegative at finite positions",
        ));
    }
    Ok(())
}

/// Enclose S, T, V and every unscreened ERI of a stored s-type Gaussian basis.
///
/// One contracted function per shell, in the supplied order. Exponents,
/// coefficients, centres, charges and positions are exact binary64 reals in
/// atomic units; coefficients are used as given and no function is normalized
/// here. Every lower endpoint is at most, and every upper endpoint at least,
/// the exact real integral of those stored values under the module's closed
/// forms.
///
/// pi comes from the enclosed Machin series, the exponential from an exactly
/// halved argument, a positive Taylor sum with an explicit tail and repeated
/// enclosed squaring, and F0 from its positive series with an explicit tail up
/// to argument 30 and from the bracket `[sqrt(pi/x)/2 - exp(-x)/(2x),
/// sqrt(pi/x)/2]` above. A Gaussian product factor whose exponent exceeds 512
/// is enclosed by `[0, exp(-512)]` rather than refused. Every sum, product,
/// quotient and square root is rounded outward to adjacent endpoints. Product
/// centres enter through coordinate differences only, so a shared coordinate
/// contributes exactly zero and a translation that is exact in binary64 changes
/// no bit. No screening, table, libm call or rounded constant enters.
///
/// Width is not error: it bounds how far the exact integral can sit from either
/// endpoint. It grows with the largest Gaussian exponent `mu|A-B|^2` through
/// the squarings, with cancellation between primitives of opposite sign, and
/// with contraction length: every accumulated term adds one outward step, and
/// the sums are nested so the steps add over the loop lengths, not over their
/// product. See the method card for measured figures.
///
/// NOT covered: whether the stored values are the intended basis set or
/// geometry, their normalization, functions above s, finite nuclei,
/// relativistic operators, and every later step. No public job reaches this API
/// yet. Cost is O(A^4 K^4) Boys evaluations for K primitives per function,
/// serial in fixed index order and cancellable between contracted quartets:
/// 9.2e9 primitive quartets at the ceilings, hours of one core, never run. The
/// complete peak is admitted before allocation and [`retained_bytes`] of it
/// stays charged until the result is dropped. Default IEEE nearest-even
/// arithmetic with gradual underflow.
///
/// # Errors
/// Any shell above s is refused first, as unsupported, whatever else is wrong
/// with the input. Then refuses unsupported counts, mismatched or empty
/// contractions, nonpositive or nonfinite exponents, nonfinite coefficients or
/// positions, negative or nonfinite charges, and endpoint arithmetic that
/// leaves binary64, naming the block and shells. Memory and cancellation
/// propagate; no partial enclosure is returned.
pub fn run(ctx: &Ctx, shells: &[Shell<'_>], nuclei: &[Nucleus]) -> Result<Integrals> {
    ctx.check_cancelled()?;
    s_only(shells)?;
    let n = shells.len();
    let primitives = shells
        .iter()
        .fold(0_usize, |sum, s| sum.saturating_add(s.exponents.len()));
    let peak = workspace_bytes(n, primitives, nuclei.len())?;
    let retained = retained_bytes(n)?;
    ctx.memory().check(peak)?;
    let storage = ctx.reserve_memory(retained)?;
    let work = ctx.reserve_memory(peak - retained)?;
    super::enclosure::check_environment()?;
    validate(&work, shells, nuclei)?;
    work.child("gaussian_source_constants")
        .progress(None, None, None);
    work.check_cancelled()?;
    let pi = super::enclosure::pi(&work)?;
    let two_pi = I {
        lo: 2. * pi.lo,
        hi: 2. * pi.hi,
    };
    // 2 pi^(5/2) = (2 pi) pi sqrt(pi).
    let repulsion_factor = two_pi.times(pi)?.times(pi.sqrt()?)?;

    let mut pairs = Vec::with_capacity(n * (n + 1) / 2);
    let mut overlap = [Matrix::square(n), Matrix::square(n)];
    let mut kinetic = [Matrix::square(n), Matrix::square(n)];
    let mut nuclear = [Matrix::square(n), Matrix::square(n)];
    let mut widths = [0_f64; 4];
    let mut store = |block: &mut [Matrix<f64>; 2], kind: usize, i, j, v: I| -> Result<()> {
        for (p, q) in [(i, j), (j, i)] {
            block[0].set(p, q, v.lo);
            block[1].set(p, q, v.hi);
        }
        widths[kind] = widths[kind].max(width(v.lo, v.hi)?);
        Ok(())
    };
    for (i, si) in shells.iter().enumerate() {
        work.child("gaussian_source_pairs")
            .progress(Some(i as u64), None, None);
        work.check_cancelled()?;
        for (j, sj) in shells.iter().enumerate().take(i + 1) {
            let named = |e| {
                located(e, || {
                    format!("overlap and kinetic integrals of shells ({i}, {j})")
                })
            };
            let (list, s, t) = pair_list(si, sj, pi).map_err(named)?;
            store(&mut overlap, 0, i, j, s).map_err(named)?;
            store(&mut kinetic, 1, i, j, t).map_err(named)?;
            pairs.push(list);
        }
    }
    for (i, si) in shells.iter().enumerate() {
        work.child("gaussian_source_nuclear")
            .progress(Some(i as u64), None, None);
        work.check_cancelled()?;
        for j in 0..=i {
            let named = |e| {
                located(e, || {
                    format!("nuclear-attraction integral of shells ({i}, {j})")
                })
            };
            let list = &pairs[i * (i + 1) / 2 + j];
            let v = attraction(list, &si.center, nuclei, two_pi, pi).map_err(named)?;
            store(&mut nuclear, 2, i, j, v).map_err(named)?;
        }
    }
    let (repulsion, widest) = wedge(&work, shells, &pairs, repulsion_factor, pi)?;
    widths[3] = widest;
    work.child("gaussian_source_publish")
        .progress(None, None, Some(1.));
    work.check_cancelled()?;
    Ok(Integrals {
        overlap,
        kinetic,
        nuclear,
        repulsion,
        evidence: Evidence {
            ao: n,
            primitives,
            nuclei: nuclei.len(),
            widths,
        },
        _storage: storage,
    })
}

// Both endpoint arrays of the dense ERIs and their largest width: the canonical
// wedge (ij) >= (kl), i >= j, k >= l in fixed order, each copied to its orbit.
fn wedge(
    ctx: &Ctx,
    shells: &[Shell<'_>],
    pairs: &[Vec<Pair>],
    factor: I,
    pi: I,
) -> Result<([Vec<f64>; 2], f64)> {
    let n = shells.len();
    let mut repulsion = [vec![0_f64; n.pow(4)], vec![0_f64; n.pow(4)]];
    let mut widest = 0_f64;
    for (i, si) in shells.iter().enumerate() {
        ctx.child("gaussian_source_repulsion")
            .progress(Some(i as u64), None, None);
        for j in 0..=i {
            let bra = (&pairs[i * (i + 1) / 2 + j][..], &si.center);
            for (k, sk) in shells.iter().enumerate().take(i + 1) {
                for l in 0..=(if k == i { j } else { k }) {
                    ctx.check_cancelled()?;
                    let named = |e| {
                        located(e, || {
                            format!("repulsion integral of shells ({i} {j}|{k} {l})")
                        })
                    };
                    let ket = (&pairs[k * (k + 1) / 2 + l][..], &sk.center);
                    let v = quartet(bra, ket, factor, pi).map_err(named)?;
                    for index in permutations(n, i, j, k, l) {
                        repulsion[0][index] = v.lo;
                        repulsion[1][index] = v.hi;
                    }
                    widest = widest.max(width(v.lo, v.hi).map_err(named)?);
                }
            }
        }
    }
    Ok((repulsion, widest))
}

fn permutations(n: usize, p: usize, q: usize, r: usize, s: usize) -> [usize; 8] {
    let at = |a, b, c, d| ((a * n + b) * n + c) * n + d;
    [
        at(p, q, r, s),
        at(q, p, r, s),
        at(p, q, s, r),
        at(q, p, s, r),
        at(r, s, p, q),
        at(s, r, p, q),
        at(r, s, q, p),
        at(s, r, q, p),
    ]
}

// Every primitive pair of two contracted functions, with their contracted
// overlap and kinetic enclosures. S = pi sqrt(pi/p) (c_a c_b K / p).
//
// Here and below each inner loop has its own accumulator. Every addition
// steps both endpoints outward once, so a sum over two nested loops of length
// m and n widens by about m + n steps this way, against m n in one accumulator.
fn pair_list(si: &Shell<'_>, sj: &Shell<'_>, pi: I) -> Result<(Vec<Pair>, I, I)> {
    let distance = gap(&si.center, &AT_CENTRE, &sj.center, &AT_CENTRE)?;
    // B - A; exactly zero on an axis where the two coordinates agree bit for bit.
    let mut step = AT_CENTRE;
    for (axis, slot) in step.iter_mut().enumerate() {
        *slot = I::point(sj.center[axis]).minus(I::point(si.center[axis]))?;
    }
    let mut list = Vec::with_capacity(si.exponents.len() * sj.exponents.len());
    let (mut overlap, mut kinetic) = (I::ZERO, I::ZERO);
    for (&a, &wa) in si.exponents.iter().zip(si.coefficients) {
        let (mut row_overlap, mut row_kinetic) = (I::ZERO, I::ZERO);
        for (&b, &wb) in sj.exponents.iter().zip(sj.coefficients) {
            let (a, b) = (I::point(a), I::point(b));
            let p = a.plus(b)?;
            let mu = a.times(b)?.over(p)?;
            let exponent = mu.times(distance)?.nonnegative();
            let weight = I::point(wa)
                .times(I::point(wb))?
                .times(series::exp_negative(exponent)?)?
                .over(p)?;
            // P = (aA + bB)/p = A + (b/p)(B - A).
            let ratio = b.over(p)?;
            let mut offset = AT_CENTRE;
            for (slot, &d) in offset.iter_mut().zip(&step) {
                *slot = ratio.times(d)?;
            }
            let s = pi.times(pi.over(p)?.sqrt()?)?.times(weight)?;
            let bracket = I::point(3.).minus(I {
                lo: 2. * exponent.lo,
                hi: 2. * exponent.hi,
            })?;
            row_overlap = row_overlap.plus(s)?;
            row_kinetic = row_kinetic.plus(s.times(mu)?.times(bracket)?)?;
            list.push(Pair { p, offset, weight });
        }
        overlap = overlap.plus(row_overlap)?;
        kinetic = kinetic.plus(row_kinetic)?;
    }
    Ok((list, overlap, kinetic))
}

// V = -sum_ab (2 pi) (c_a c_b K / p) sum_C Z_C F0(p |P-C|^2), nuclei in supplied
// order. `a` is the centre of the pair list's first shell.
fn attraction(pairs: &[Pair], a: &[f64; 3], nuclei: &[Nucleus], two_pi: I, pi: I) -> Result<I> {
    let mut sum = I::ZERO;
    for pair in pairs {
        let mut charges = I::ZERO;
        for nucleus in nuclei {
            let argument = pair
                .p
                .times(gap(a, &pair.offset, &nucleus.center, &AT_CENTRE)?)?
                .nonnegative();
            let term = I::point(nucleus.charge).times(series::boys_f0(argument, pi)?)?;
            charges = charges.plus(term)?;
        }
        sum = sum.plus(negate(two_pi.times(pair.weight)?.times(charges)?))?;
    }
    Ok(sum)
}

// (ab|cd) = 2 pi^(5/2) sum_ab w_ab sum_cd w_cd F0(pq/(p+q) |P-Q|^2) / sqrt(p+q),
// w = cK/p. Each side is a pair list with the centre of its first shell.
fn quartet(bra: (&[Pair], &[f64; 3]), ket: (&[Pair], &[f64; 3]), factor: I, pi: I) -> Result<I> {
    let mut sum = I::ZERO;
    for ab in bra.0 {
        let mut row = I::ZERO;
        for cd in ket.0 {
            let total = ab.p.plus(cd.p)?;
            let argument =
                ab.p.times(cd.p)?
                    .over(total)?
                    .times(gap(bra.1, &ab.offset, ket.1, &cd.offset)?)?
                    .nonnegative();
            let term = cd
                .weight
                .over(total.sqrt()?)?
                .times(series::boys_f0(argument, pi)?)?;
            row = row.plus(term)?;
        }
        sum = sum.plus(factor.times(ab.weight)?.times(row)?)?;
    }
    Ok(sum)
}

fn magnitude(v: I) -> I {
    I::point(v.lo.abs().max(v.hi.abs()))
}

impl Integrals {
    /// Bound how far supplied binary64 AO arrays sit from this enclosure.
    ///
    /// `overlap`, `source.one_body` (h = T + V) and `source.two_body` are the
    /// arrays some rounded engine produced for the same stored basis, in this
    /// enclosure's shell order and ERI layout; `source.coefficients` has AO
    /// rows and target-orbital columns. Supplied arrays must be finite and
    /// exactly symmetric, as the transformed reference requires of them.
    ///
    /// For every entry the distance from the supplied value to the farther
    /// endpoint bounds its difference from the exact stored-basis integral.
    /// With `a_mu = sum_p |C_mu,p|`, `B1 = sum |dh_mu,nu| a_mu a_nu` and
    /// `B2 = sum |dg| a a a a` bound the entrywise one-norms of the transformed
    /// differences. Two spin copies per one-body entry, four at weight one half
    /// per ERI entry and unit-norm fermion strings give
    /// `||H(h, g) - H(T+V, ERI)|| <= 2 B1 + 2 B2` in the Fock model that reads
    /// the frame as orthonormal, hence by Weyl's inequality the same bound on
    /// every same-index eigenvalue of every particle sector and coordinate
    /// restriction. The overlap figures are reported beside it and enter no
    /// composition: orthonormality in the exact overlap is a separate question.
    ///
    /// A coefficient one-norm bound, loose by construction, and dominated by
    /// this enclosure's own width when the supplied arrays are accurate.
    ///
    /// # Errors
    /// Refuses shape mismatch, more target columns than AOs, nonfinite or
    /// asymmetric arrays and nonfinite endpoint arithmetic. Memory and
    /// cancellation propagate; no partial evidence is returned.
    pub fn discrepancy(
        &self,
        ctx: &Ctx,
        overlap: &Matrix<f64>,
        source: Source<'_>,
    ) -> Result<Discrepancy> {
        ctx.check_cancelled()?;
        let (a, n) = (self.evidence.ao, source.coefficients.cols());
        if source.coefficients.rows() != a {
            return Err(invalid(
                "source",
                "coefficient rows do not match the enclosure",
            ));
        }
        let work = ctx.reserve_memory(discrepancy_workspace_bytes(a, n)?)?;
        super::enclosure::check_environment()?;
        if [overlap, source.one_body]
            .iter()
            .any(|m| m.rows() != a || m.cols() != a || !m.all_finite())
            || source.two_body.len() != a.pow(4)
            || source.two_body.iter().any(|v| !v.is_finite())
            || !source.coefficients.all_finite()
        {
            return Err(invalid(
                "source",
                "supplied arrays must be finite and match the enclosure's dimensions",
            ));
        }
        let mut rows = Vec::with_capacity(a);
        for mu in 0..a {
            let mut sum = I::ZERO;
            for p in 0..n {
                sum = sum.plus(magnitude(I::point(source.coefficients.get(mu, p))))?;
            }
            rows.push(I::point(sum.hi));
        }
        work.child("gaussian_discrepancy_one_body")
            .progress(None, None, None);
        work.check_cancelled()?;
        let at = |block: &[Matrix<f64>; 2], p, q| I {
            lo: block[0].get(p, q),
            hi: block[1].get(p, q),
        };
        let overlap = matrix_distance(overlap, &rows, |p, q| Ok(at(&self.overlap, p, q)))?;
        let one_body = matrix_distance(source.one_body, &rows, |p, q| {
            at(&self.kinetic, p, q).plus(at(&self.nuclear, p, q))
        })?;
        let two_body = self.repulsion_distance(&work, source.two_body, &rows)?;
        let two = I::point(2.);
        let norm = two
            .times(I::point(one_body[1]))?
            .plus(two.times(I::point(two_body[1]))?)?
            .hi;
        work.child("gaussian_discrepancy_publish")
            .progress(None, None, Some(1.));
        work.check_cancelled()?;
        Ok(Discrepancy {
            ao: a,
            orbitals: n,
            overlap,
            one_body,
            two_body,
            norm,
        })
    }

    // Largest entry distance and row-weighted distance sum of supplied ERIs.
    fn repulsion_distance(&self, ctx: &Ctx, supplied: &[f64], rows: &[I]) -> Result<[f64; 2]> {
        let a = rows.len();
        let (mut largest, mut weighted) = (0_f64, I::ZERO);
        for (p, &wp) in rows.iter().enumerate() {
            ctx.child("gaussian_discrepancy_two_body")
                .progress(Some(p as u64), None, None);
            ctx.check_cancelled()?;
            for (q, &wq) in rows.iter().enumerate() {
                let pair = wp.times(wq)?;
                for (r, &wr) in rows.iter().enumerate() {
                    let triple = pair.times(wr)?;
                    for (s, &ws) in rows.iter().enumerate() {
                        let orbit = permutations(a, p, q, r, s);
                        let value = supplied[orbit[0]];
                        for index in &orbit[1..] {
                            symmetric(value, supplied[*index])?;
                        }
                        let enclosure = I {
                            lo: self.repulsion[0][orbit[0]],
                            hi: self.repulsion[1][orbit[0]],
                        };
                        let d = distance(value, enclosure)?;
                        largest = largest.max(d.hi);
                        weighted = weighted.plus(d.times(triple.times(ws)?)?)?;
                    }
                }
            }
        }
        Ok([largest, weighted.hi])
    }
}

// Largest entry distance and row-weighted distance sum of a supplied symmetric
// matrix from an entrywise enclosure.
fn matrix_distance(
    supplied: &Matrix<f64>,
    rows: &[I],
    enclosure: impl Fn(usize, usize) -> Result<I>,
) -> Result<[f64; 2]> {
    let (mut largest, mut weighted) = (0_f64, I::ZERO);
    for (p, &wp) in rows.iter().enumerate() {
        for (q, &wq) in rows.iter().enumerate() {
            symmetric(supplied.get(p, q), supplied.get(q, p))?;
            let d = distance(supplied.get(p, q), enclosure(p, q)?)?;
            largest = largest.max(d.hi);
            weighted = weighted.plus(d.times(wp.times(wq)?)?)?;
        }
    }
    Ok([largest, weighted.hi])
}

#[allow(clippy::float_cmp)] // Exact symmetry binds the supplied arrays; no repair.
fn symmetric(a: f64, b: f64) -> Result<()> {
    if a != b {
        return Err(invalid(
            "source",
            "supplied arrays must be exactly symmetric; no averaging",
        ));
    }
    Ok(())
}

// Point upper bound on |x - y| over every y in the enclosure.
fn distance(x: f64, enclosure: I) -> Result<I> {
    Ok(magnitude(I::point(x).minus(enclosure)?))
}
