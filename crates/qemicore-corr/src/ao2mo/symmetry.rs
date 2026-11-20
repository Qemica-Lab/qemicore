//! Permutational symmetry of transformed integrals: measured, and restored
//! exactly where the transformation's own rounding broke it.
//!
//! `(pq|rs)` over real orbitals equals its seven images under `p↔q`, `r↔s`
//! and `(pq)↔(rs)`, and the configuration solver refuses an array in which
//! they differ by more than [`TOLERANCE`] of its largest element
//! ([`crate::casci`]): a caller who passes such an array has a bug. But
//! [`super::full`] computes each image by its own sequence of four
//! contractions, so the images of an *exactly* symmetric source agree only to
//! rounding — and that rounding grows with the orbital coefficients.
//!
//! # How large the rounding is
//!
//! Every element is four nested dot products over the `N` source functions.
//! A dot product of length `N` computed in any order satisfies
//! `|fl(xᵀy) − xᵀy| ≤ γ_N |x|ᵀ|y|` with `γ_k = k·u/(1 − k·u)` and
//! `u = 2⁻⁵³` (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd
//! ed., SIAM 2002, §3.1), and the factors compound as
//! `(1 + γ_N)⁴ ≤ 1 + γ_{4N}` (Lemma 3.3 there). So
//!
//! ```text
//! |fl(pq|rs) − (pq|rs)| ≤ γ_{4N} · A_pqrs,
//! A_pqrs = Σ_μνλσ |C_μp| |C_νq| |C_λr| |C_σs| |(μν|λσ)|
//! ```
//!
//! — the transformation of the absolute integrals by the absolute
//! coefficients. `A` exceeds the integral itself by the cancellation in the
//! sum: with coefficients of magnitude `c` it is of order `c⁴`. Measured on
//! this engine's integrals the largest relative difference between images is
//! between 0.3 and 1 times `2.2e-16 · max|C|⁴`, nearly independent of the
//! number of orbitals: `4e-16` for N₂/STO-3G (`max|C| = 1.2`), `7e-13` for
//! N₂/cc-pVDZ (7.8), `7e-12` for N₂/cc-pVTZ (13), `2.1e-10` for
//! N₂/aug-cc-pVDZ (34) and `1.4e-6` for a compressed H₄ chain in
//! aug-cc-pVDZ (281). A basis with diffuse functions therefore fails a
//! tolerance that a minimal basis passes by four orders of magnitude,
//! through no fault of the caller.
//!
//! # The bound used
//!
//! Forming `A` costs a second transformation. With
//! `ρ_μν = √(max_λσ max(|(μν|λσ)|, |(λσ|μν)|, |(νμ|λσ)|, |(λσ|νμ)|))` every
//! source element obeys `|(μν|λσ)| ≤ ρ_μν ρ_λσ`, hence
//!
//! ```text
//! A_pqrs ≤ W_pq · W_rs,     W_pq = Σ_μν |C_μp| ρ_μν |C_νq|
//! ```
//!
//! which is one matrix product. `W` is symmetric, so every image of an
//! element has the same bound, and two images of one exact value differ by
//! at most `2 γ_{4N} W_pq W_rs`. A source that is itself symmetric only to
//! `d` (accepted when `d` is within [`TOLERANCE`] of its largest element)
//! adds the exact transform of that difference, at most
//! `d · ℓ_p ℓ_q ℓ_r ℓ_s` with `ℓ_p = Σ_μ |C_μp|`. The whole is multiplied by
//! `1 + γ_{4N+9}` for the rounding of `W`, `ℓ` and the bound's own
//! arithmetic. On the molecules above the largest observed difference is
//! between 0.1% and 2% of this bound element by element.
//!
//! # What is done
//!
//! [`settle`] measures the defect of a transformed array. Within
//! [`TOLERANCE`] the array is returned untouched, bit for bit. Above it, the
//! source is checked for symmetry and every element against the bound; when
//! both hold the eight images of each element are replaced by their mean —
//! an exactly symmetric array, within the bound of the one supplied — and
//! the record says so. Otherwise the array is left as it is and the
//! consumer's own check refuses it, as it always has: an asymmetry the
//! transformation cannot have produced is the caller's.
//!
//! The one-electron matrix `CᵀhC` has the same structure with a single
//! double sum of `N²` terms of two factors each, `γ_{N²+1}` and
//! `V_pq = Σ_μν |C_μp| |h_μν| |C_νq|`; [`settle_one`] is its counterpart.
//!
//! The analysis is that of [`super::full`] and [`super::one_electron`] and
//! holds for arrays those two functions produced from the stated source and
//! coefficients, not for integrals from elsewhere.

use std::ops::Range;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

/// Largest difference between permutation images, relative to the largest
/// element of the array, that the configuration solver accepts: the figure
/// [`crate::casci`] tests its input against.
pub const TOLERANCE: f64 = 1e-12;

/// The unit roundoff of IEEE double precision, `2⁻⁵³`.
const UNIT_ROUNDOFF: f64 = f64::EPSILON / 2.0;

/// `γ_k = k·u / (1 − k·u)`, or infinity where `k·u` reaches one and the
/// analysis says nothing.
fn gamma(k: usize) -> f64 {
    let ku = k as f64 * UNIT_ROUNDOFF;
    if ku < 1.0 {
        ku / (1.0 - ku)
    } else {
        f64::INFINITY
    }
}

/// How far an array is from its permutational symmetry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Defect {
    /// Largest `|x − x′|` over an element and its images, in the array's
    /// units.
    pub absolute: f64,
    /// Largest `|x|`.
    pub scale: f64,
}

impl Defect {
    /// The defect as a fraction of the largest element; zero for an array of
    /// zeros.
    #[must_use]
    pub fn relative(self) -> f64 {
        if self.scale > 0.0 {
            self.absolute / self.scale
        } else {
            0.0
        }
    }

    /// Whether the configuration solver accepts the array: the same
    /// comparison, element for element, as its own check.
    #[must_use]
    pub fn accepted(self) -> bool {
        self.absolute <= TOLERANCE * self.scale
    }
}

/// What was found in one transformed array and what was done about it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Symmetry {
    /// Relative defect of the array as the transformation left it.
    pub defect: f64,
    /// Whether the array was replaced by the mean of its permutation images.
    /// `false` with a defect above [`TOLERANCE`] means the asymmetry was not
    /// roundoff and the array was left for its consumer to refuse.
    pub symmetrised: bool,
    /// Largest fraction of the derived roundoff bound any difference
    /// reached, when the bound was evaluated: at most one when the array was
    /// symmetrised, above one when an element exceeded it. `None` when the
    /// array was within tolerance or its source was itself asymmetric.
    pub bound_fraction: Option<f64>,
}

impl Symmetry {
    /// The record of an array that needed nothing.
    #[must_use]
    pub fn untouched(defect: Defect) -> Self {
        Self {
            defect: defect.relative(),
            symmetrised: false,
            bound_fraction: None,
        }
    }
}

/// The records of a Hamiltonian's two arrays.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntegralSymmetry {
    /// The one-electron matrix.
    pub one_body: Symmetry,
    /// The two-electron integrals.
    pub two_body: Symmetry,
}

impl IntegralSymmetry {
    /// Whether either array was replaced by its symmetric mean.
    #[must_use]
    pub fn symmetrised(&self) -> bool {
        self.one_body.symmetrised || self.two_body.symmetrised
    }
}

fn shape(message: String) -> QError {
    QError::Numeric {
        operation: "ao2mo/symmetry".into(),
        message,
    }
}

/// The eightfold defect of the block of `g` — flat `n⁴`, chemists' notation —
/// whose four indices all lie in `window`.
///
/// The scale is the largest element of that block, so the result is what
/// [`crate::casci`] would find in the block extracted on its own.
///
/// # Errors
/// [`QError::Numeric`] when the array is not `n⁴` or the window runs past
/// `n`; [`QError::Cancelled`] on cancellation.
pub fn defect(ctx: &Ctx, g: &[f64], n: usize, window: Range<usize>) -> Result<Defect> {
    if n.checked_pow(4) != Some(g.len()) || window.end > n {
        return Err(shape(format!(
            "an array of {} elements and a window to {} do not fit {n} orbitals",
            g.len(),
            window.end
        )));
    }
    let at = |p: usize, q: usize, r: usize, s: usize| g[((p * n + q) * n + r) * n + s];
    // One slot per first index, folded in index order afterwards.
    let rows: Vec<usize> = window.clone().collect();
    let mut found = vec![(0.0_f64, 0.0_f64); rows.len()];
    found
        .par_iter_mut()
        .zip(rows.par_iter())
        .try_for_each(|(slot, &p)| -> Result<()> {
            ctx.check_cancelled()?;
            let (mut worst, mut scale) = (0.0_f64, 0.0_f64);
            for q in window.clone() {
                for r in window.clone() {
                    for s in window.clone() {
                        let value = at(p, q, r, s);
                        scale = scale.max(value.abs());
                        for image in [at(q, p, r, s), at(p, q, s, r), at(r, s, p, q)] {
                            worst = worst.max((value - image).abs());
                        }
                    }
                }
            }
            *slot = (worst, scale);
            Ok(())
        })?;
    let mut total = Defect {
        absolute: 0.0,
        scale: 0.0,
    };
    for (worst, scale) in found {
        total.absolute = total.absolute.max(worst);
        total.scale = total.scale.max(scale);
    }
    Ok(total)
}

/// `|C|` row-major and the column sums `ℓ_p = Σ_μ |C_μp|`.
fn magnitudes(coefficients: &Matrix<f64>) -> (Vec<f64>, Vec<f64>) {
    let (nbf, nmo) = (coefficients.rows(), coefficients.cols());
    let mut absolute = vec![0.0; nbf * nmo];
    let mut sums = vec![0.0; nmo];
    for mu in 0..nbf {
        for (p, sum) in sums.iter_mut().enumerate() {
            let value = coefficients.get(mu, p).abs();
            absolute[mu * nmo + p] = value;
            *sum += value;
        }
    }
    (absolute, sums)
}

/// `|C|ᵀ M |C|` for a symmetric non-negative `M`, flat `nbf²`, returned flat
/// `nmo²` with its two triangles set to the larger of the pair.
fn weighted(middle: &[f64], absolute: &[f64], nbf: usize, nmo: usize) -> Vec<f64> {
    let mut half = vec![0.0; nbf * nmo];
    for mu in 0..nbf {
        for nu in 0..nbf {
            let m = middle[mu * nbf + nu];
            for q in 0..nmo {
                half[mu * nmo + q] += m * absolute[nu * nmo + q];
            }
        }
    }
    let mut out = vec![0.0; nmo * nmo];
    for mu in 0..nbf {
        for p in 0..nmo {
            let c = absolute[mu * nmo + p];
            for q in 0..nmo {
                out[p * nmo + q] += c * half[mu * nmo + q];
            }
        }
    }
    for p in 0..nmo {
        for q in 0..p {
            let larger = out[p * nmo + q].max(out[q * nmo + p]);
            out[p * nmo + q] = larger;
            out[q * nmo + p] = larger;
        }
    }
    out
}

/// Replace every element of `g`, flat `n⁴`, by the mean of its eight
/// permutation images.
fn average_images(ctx: &Ctx, g: &mut [f64], n: usize) -> Result<()> {
    // One orbit at a time, from its canonical member: p ≥ q, r ≥ s and
    // (p, q) ≥ (r, s). The eight are summed in one fixed order and every
    // member receives the same bits.
    for p in 0..n {
        ctx.check_cancelled()?;
        for q in 0..=p {
            for r in 0..=p {
                let last = if r == p { q } else { r };
                for s in 0..=last {
                    let images = [
                        [p, q, r, s],
                        [q, p, r, s],
                        [p, q, s, r],
                        [q, p, s, r],
                        [r, s, p, q],
                        [s, r, p, q],
                        [r, s, q, p],
                        [s, r, q, p],
                    ];
                    let mut sum = 0.0;
                    for [a, b, c, d] in images {
                        sum += g[((a * n + b) * n + c) * n + d];
                    }
                    let mean = 0.125 * sum;
                    for [a, b, c, d] in images {
                        g[((a * n + b) * n + c) * n + d] = mean;
                    }
                }
            }
        }
    }
    Ok(())
}

/// What [`symmetrise`] did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Outcome {
    /// Every difference was within the roundoff bound and the array now
    /// holds the mean of its images; the largest fraction of the bound used.
    Symmetrised(f64),
    /// The source is itself asymmetric beyond [`TOLERANCE`]; nothing was
    /// changed.
    SourceAsymmetric,
    /// A difference exceeds the roundoff bound by this factor; nothing was
    /// changed.
    BeyondRoundoff(f64),
}

/// Replace `transformed` — the result of [`super::full`] on `source` and
/// `coefficients` — by the mean of its eight permutation images, provided
/// the differences among them are no larger than that transformation's
/// rounding can make them (module documentation).
///
/// The test is made on every element before anything is written: an array is
/// symmetrised whole or not at all.
///
/// # Errors
/// [`QError::Numeric`] for arrays that do not fit the coefficient matrix,
/// [`QError::MemoryExceeded`] when the `N²` work arrays do not fit the
/// budget, and [`QError::Cancelled`] on cancellation.
pub fn symmetrise(
    ctx: &Ctx,
    source: &[f64],
    coefficients: &Matrix<f64>,
    transformed: &mut [f64],
) -> Result<Outcome> {
    let (nbf, n) = (coefficients.rows(), coefficients.cols());
    if nbf.checked_pow(4) != Some(source.len()) || n.checked_pow(4) != Some(transformed.len()) {
        return Err(shape(format!(
            "arrays of {} and {} elements do not fit a {nbf}x{n} coefficient matrix",
            source.len(),
            transformed.len()
        )));
    }
    let work = ((2 * nbf * nbf + nbf * n + 2 * n * n) * size_of::<f64>()) as u64;
    if work >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
        ctx.memory().check(work)?;
    }
    let given = defect(ctx, source, nbf, 0..nbf)?;
    if !given.accepted() {
        return Ok(Outcome::SourceAsymmetric);
    }

    // ρ: the square root of the largest magnitude in each pair's row and
    // column of the source, made symmetric in the pair.
    let pairs = nbf * nbf;
    let mut largest = vec![0.0_f64; pairs];
    for (bra, row) in source.chunks(pairs.max(1)).enumerate() {
        ctx.check_cancelled()?;
        for (ket, value) in row.iter().enumerate() {
            let magnitude = value.abs();
            largest[bra] = largest[bra].max(magnitude);
            largest[ket] = largest[ket].max(magnitude);
        }
    }
    let mut rho = vec![0.0; pairs];
    for mu in 0..nbf {
        for nu in 0..nbf {
            rho[mu * nbf + nu] = largest[mu * nbf + nu].max(largest[nu * nbf + mu]).sqrt();
        }
    }
    let (absolute, sums) = magnitudes(coefficients);
    let w = weighted(&rho, &absolute, nbf, n);
    let rounding = 2.0 * gamma(4 * nbf);
    let slack = 1.0 + gamma(4 * nbf + 9);

    let at = |g: &[f64], p: usize, q: usize, r: usize, s: usize| g[((p * n + q) * n + r) * n + s];
    let read: &[f64] = transformed;
    let mut fractions = vec![0.0_f64; n];
    fractions
        .par_iter_mut()
        .enumerate()
        .try_for_each(|(p, slot)| -> Result<()> {
            ctx.check_cancelled()?;
            let mut worst = 0.0_f64;
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let bound = slack
                            * (rounding * w[p * n + q] * w[r * n + s]
                                + given.absolute * sums[p] * sums[q] * sums[r] * sums[s]);
                        let value = at(read, p, q, r, s);
                        for image in [
                            at(read, q, p, r, s),
                            at(read, p, q, s, r),
                            at(read, r, s, p, q),
                        ] {
                            let difference = (value - image).abs();
                            if difference > 0.0 {
                                // A zero bound with a nonzero difference is
                                // an infinite fraction: refused.
                                worst = worst.max(difference / bound);
                            }
                        }
                    }
                }
            }
            *slot = worst;
            Ok(())
        })?;
    let mut fraction = 0.0_f64;
    for value in fractions {
        fraction = fraction.max(value);
    }
    if fraction.is_nan() || fraction > 1.0 {
        return Ok(Outcome::BeyondRoundoff(fraction));
    }

    average_images(ctx, transformed, n)?;
    Ok(Outcome::Symmetrised(fraction))
}

/// Measure the block of `transformed` over `window` and, when the
/// configuration solver would refuse it, symmetrise the whole array if its
/// asymmetry is the transformation's rounding.
///
/// An array whose block is within [`TOLERANCE`] is not written to. The
/// defect recorded is that of the block.
///
/// # Errors
/// As [`defect`] and [`symmetrise`].
pub fn settle(
    ctx: &Ctx,
    source: &[f64],
    coefficients: &Matrix<f64>,
    transformed: &mut [f64],
    window: Range<usize>,
) -> Result<Symmetry> {
    let found = defect(ctx, transformed, coefficients.cols(), window)?;
    if found.accepted() {
        return Ok(Symmetry::untouched(found));
    }
    let outcome = symmetrise(ctx, source, coefficients, transformed)?;
    Ok(Symmetry::of(found, outcome))
}

/// [`super::full`], with the result settled over all its orbitals: the
/// transformed integrals as a consumer that checks their symmetry can take
/// them, and the record of what that needed.
///
/// # Errors
/// As [`super::full`], [`defect`] and [`symmetrise`].
pub fn full(ctx: &Ctx, eri: &[f64], coefficients: &Matrix<f64>) -> Result<(Vec<f64>, Symmetry)> {
    let mut transformed = super::full(ctx, eri, coefficients)?;
    let n = coefficients.cols();
    let record = settle(ctx, eri, coefficients, &mut transformed, 0..n)?;
    Ok((transformed, record))
}

/// The defect of a square matrix against its transpose.
#[must_use]
pub fn defect_one(matrix: &Matrix<f64>) -> Defect {
    let n = matrix.rows().min(matrix.cols());
    let mut found = Defect {
        absolute: 0.0,
        scale: matrix.max_abs(),
    };
    for p in 0..n {
        for q in 0..p {
            found.absolute = found
                .absolute
                .max((matrix.get(p, q) - matrix.get(q, p)).abs());
        }
    }
    found
}

/// The one-electron counterpart of [`symmetrise`]: `transformed` is the
/// result of [`super::one_electron`] on `source` and `coefficients`, and is
/// replaced by the mean of itself and its transpose when the source is
/// symmetric and every difference is within the rounding of that double sum.
///
/// # Errors
/// [`QError::Numeric`] for matrices that do not conform.
pub fn symmetrise_one(
    source: &Matrix<f64>,
    coefficients: &Matrix<f64>,
    transformed: &mut Matrix<f64>,
) -> Result<Outcome> {
    let (nbf, n) = (coefficients.rows(), coefficients.cols());
    if source.rows() != nbf
        || source.cols() != nbf
        || transformed.rows() != n
        || transformed.cols() != n
    {
        return Err(shape(format!(
            "a {}x{} source and a {}x{} result do not fit a {nbf}x{n} coefficient matrix",
            source.rows(),
            source.cols(),
            transformed.rows(),
            transformed.cols()
        )));
    }
    let given = defect_one(source);
    if !given.accepted() {
        return Ok(Outcome::SourceAsymmetric);
    }
    let mut middle = vec![0.0; nbf * nbf];
    for mu in 0..nbf {
        for nu in 0..nbf {
            middle[mu * nbf + nu] = source.get(mu, nu).abs().max(source.get(nu, mu).abs());
        }
    }
    let (absolute, sums) = magnitudes(coefficients);
    let v = weighted(&middle, &absolute, nbf, n);
    let rounding = 2.0 * gamma(nbf * nbf + 1);
    let slack = 1.0 + gamma(4 * nbf + 9);
    let mut fraction = 0.0_f64;
    for p in 0..n {
        for q in 0..p {
            let difference = (transformed.get(p, q) - transformed.get(q, p)).abs();
            if difference > 0.0 {
                let bound = slack * (rounding * v[p * n + q] + given.absolute * sums[p] * sums[q]);
                fraction = fraction.max(difference / bound);
            }
        }
    }
    if fraction.is_nan() || fraction > 1.0 {
        return Ok(Outcome::BeyondRoundoff(fraction));
    }
    for p in 0..n {
        for q in 0..p {
            let mean = 0.5 * transformed.get(p, q) + 0.5 * transformed.get(q, p);
            transformed.set(p, q, mean);
            transformed.set(q, p, mean);
        }
    }
    Ok(Outcome::Symmetrised(fraction))
}

impl Symmetry {
    /// The record of an array found with `defect` and then passed to
    /// [`symmetrise`] or [`symmetrise_one`] with this outcome.
    #[must_use]
    pub fn of(defect: Defect, outcome: Outcome) -> Self {
        Self {
            defect: defect.relative(),
            symmetrised: matches!(outcome, Outcome::Symmetrised(_)),
            bound_fraction: match outcome {
                Outcome::Symmetrised(fraction) | Outcome::BeyondRoundoff(fraction) => {
                    Some(fraction)
                }
                Outcome::SourceAsymmetric => None,
            },
        }
    }
}

/// The one-electron counterpart of [`settle`]: within [`TOLERANCE`] the
/// matrix is not written to; above it, [`symmetrise_one`] decides.
///
/// # Errors
/// As [`symmetrise_one`].
pub fn settle_one(
    source: &Matrix<f64>,
    coefficients: &Matrix<f64>,
    transformed: &mut Matrix<f64>,
) -> Result<Symmetry> {
    let found = defect_one(transformed);
    if found.accepted() && transformed.rows() == coefficients.cols() {
        return Ok(Symmetry::untouched(found));
    }
    let outcome = symmetrise_one(source, coefficients, transformed)?;
    Ok(Symmetry::of(found, outcome))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::active::ActiveHamiltonian;
    use crate::casci;

    /// A deterministic stream in `(−1, 1)`.
    struct Stream(u64);

    impl Stream {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    fn images([p, q, r, s]: [usize; 4]) -> [[usize; 4]; 8] {
        [
            [p, q, r, s],
            [q, p, r, s],
            [p, q, s, r],
            [q, p, s, r],
            [r, s, p, q],
            [s, r, p, q],
            [r, s, q, p],
            [s, r, q, p],
        ]
    }

    /// Give every orbit the value of its canonical member.
    fn mirror(g: &mut [f64], n: usize) {
        for p in 0..n {
            for q in 0..=p {
                for r in 0..=p {
                    let last = if r == p { q } else { r };
                    for s in 0..=last {
                        let value = g[((p * n + q) * n + r) * n + s];
                        for [a, b, c, d] in images([p, q, r, s]) {
                            g[((a * n + b) * n + c) * n + d] = value;
                        }
                    }
                }
            }
        }
    }

    /// A Hamiltonian in a nearly linearly dependent basis, as a diffuse
    /// basis set gives one.
    struct Model {
        /// One-electron matrix over the basis functions, exactly symmetric.
        h: Matrix<f64>,
        /// Two-electron integrals over them, exactly eightfold symmetric.
        eri: Vec<f64>,
        /// Orbital coefficients, of magnitude about `size`.
        c: Matrix<f64>,
    }

    /// Integrals of order one over three pairs of basis functions, the two
    /// of a pair differing by `1/size`, with the orbitals that undo the
    /// near-dependence: the transform back cancels terms of order `size⁴`
    /// to a result of order one.
    ///
    /// The metric factor of a pair is `[[1, 1], [1, 1 + δ]]`, whose inverse
    /// `[[1 + δ, −1], [−1, 1]] / δ` is the block of the coefficients.
    fn model(size: f64, seed: u64) -> Model {
        let ctx = Ctx::new();
        let n: usize = 6;
        let delta = 1.0 / size;
        let mut stream = Stream(seed);
        let mut factor = Matrix::zeros(n, n);
        let mut c = Matrix::zeros(n, n);
        for block in 0..n / 2 {
            let (a, b) = (2 * block, 2 * block + 1);
            for (row, col, value, inverse) in [
                (a, a, 1.0, (1.0 + delta) / delta),
                (a, b, 1.0, -1.0 / delta),
                (b, a, 1.0, -1.0 / delta),
                (b, b, 1.0 + delta, 1.0 / delta),
            ] {
                factor.set(row, col, value);
                c.set(row, col, inverse);
            }
        }
        let mut target = vec![0.0; n.pow(4)];
        for value in &mut target {
            *value = stream.next();
        }
        mirror(&mut target, n);
        let mut eri = super::super::full(&ctx, &target, &factor).expect("model integrals");
        mirror(&mut eri, n);
        let mut one = Matrix::zeros(n, n);
        for p in 0..n {
            for q in 0..=p {
                let value = stream.next();
                one.set(p, q, value);
                one.set(q, p, value);
            }
        }
        let mut h = super::super::one_electron(&one, &factor).expect("model matrix");
        for p in 0..n {
            for q in 0..p {
                let value = h.get(p, q);
                h.set(q, p, value);
            }
        }
        Model { h, eri, c }
    }

    fn hamiltonian(two_body: Vec<f64>, n: usize) -> ActiveHamiltonian {
        ActiveHamiltonian {
            one_body: Matrix::square(n),
            two_body,
            core_energy: 0.0,
        }
    }

    fn same_bits(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// **The acceptance test is the solver's**: on arrays whose defect is
    /// set either side of the tolerance, [`Defect::accepted`] and
    /// `casci::validate` decide alike — so "untouched when accepted" means
    /// untouched exactly when the solver would have taken the array.
    #[test]
    fn the_acceptance_decision_is_the_configuration_solvers() {
        let ctx = Ctx::new();
        let n: usize = 3;
        let mut stream = Stream(7);
        let mut base = vec![0.0; n.pow(4)];
        for value in &mut base {
            *value = stream.next();
        }
        mirror(&mut base, n);
        let scale = base.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for factor in [0.0, 0.5, 0.999, 1.001, 2.0, 1e6] {
            let mut g = base.clone();
            g[((n + 2) * n) * n + 1] += factor * TOLERANCE * scale;
            let found = defect(&ctx, &g, n, 0..n).expect("defect");
            let solver = casci::validate(&ctx, &hamiltonian(g, n)).is_ok();
            assert_eq!(found.accepted(), solver, "factor {factor}");
            assert_eq!(solver, factor < 1.0, "factor {factor}");
        }
    }

    /// **Rounding is symmetrised and the result is exact**: in a nearly
    /// dependent basis the transform of a symmetric source fails the
    /// tolerance; afterwards every image holds the same bits, no element
    /// moved by more than the defect found, and the solver accepts it.
    #[test]
    fn roundoff_is_averaged_into_an_exactly_symmetric_array() {
        let ctx = Ctx::new();
        let Model { eri, c, .. } = model(40.0, 11);
        let n = c.cols();
        let raw = super::super::full(&ctx, &eri, &c).expect("transform");
        let before = defect(&ctx, &raw, n, 0..n).expect("defect");
        assert!(!before.accepted(), "relative {:e}", before.relative());
        assert!(casci::validate(&ctx, &hamiltonian(raw.clone(), n)).is_err());

        let (settled, record) = full(&ctx, &eri, &c).expect("settled");
        assert!(record.symmetrised);
        assert_eq!(record.defect.to_bits(), before.relative().to_bits());
        let fraction = record.bound_fraction.expect("bound evaluated");
        assert!(fraction > 0.0 && fraction <= 1.0, "fraction {fraction}");
        let after = defect(&ctx, &settled, n, 0..n).expect("defect");
        assert_eq!(after.absolute.to_bits(), 0.0_f64.to_bits());
        for (new, old) in settled.iter().zip(&raw) {
            assert!((new - old).abs() <= before.absolute);
        }
        casci::validate(&ctx, &hamiltonian(settled, n)).expect("accepted");
    }

    /// **An accepted array is not written to**, and a second pass over a
    /// symmetrised one changes nothing.
    #[test]
    fn an_accepted_array_keeps_its_bits() {
        let ctx = Ctx::new();
        let Model { eri, c, .. } = model(0.5, 3);
        let n = c.cols();
        let raw = super::super::full(&ctx, &eri, &c).expect("transform");
        let (settled, record) = full(&ctx, &eri, &c).expect("settled");
        assert!(!record.symmetrised && record.bound_fraction.is_none());
        assert!(record.defect <= TOLERANCE);
        assert!(same_bits(&raw, &settled));

        let Model { eri, c, .. } = model(40.0, 5);
        let (once, record) = full(&ctx, &eri, &c).expect("settled");
        assert!(record.symmetrised);
        let mut twice = once.clone();
        let again = settle(&ctx, &eri, &c, &mut twice, 0..n).expect("again");
        assert!(!again.symmetrised && again.defect == 0.0);
        assert!(same_bits(&once, &twice));
    }

    /// **Only the window decides, the whole array is treated**: a window
    /// that passes leaves an array untouched whose other elements fail.
    #[test]
    fn the_window_decides_and_the_whole_array_is_treated() {
        let ctx = Ctx::new();
        let Model { eri, c, .. } = model(40.0, 17);
        let n = c.cols();
        let raw = super::super::full(&ctx, &eri, &c).expect("transform");
        assert!(!defect(&ctx, &raw, n, 0..n).expect("defect").accepted());
        // A single orbital is its own image: its window always passes.
        let mut kept = raw.clone();
        let record = settle(&ctx, &eri, &c, &mut kept, 2..3).expect("record");
        assert!(!record.symmetrised && record.defect == 0.0);
        assert!(same_bits(&raw, &kept));
        // A failing window symmetrises every element, inside it and out.
        let window = (0..n - 1)
            .find(|&p| !defect(&ctx, &raw, n, p..p + 2).expect("defect").accepted())
            .expect("a failing pair");
        let mut settled = raw.clone();
        let record = settle(&ctx, &eri, &c, &mut settled, window..window + 2).expect("record");
        assert!(record.symmetrised);
        let after = defect(&ctx, &settled, n, 0..n).expect("defect");
        assert_eq!(after.absolute.to_bits(), 0.0_f64.to_bits());
    }

    /// **A real asymmetry is left for the solver to refuse**, wherever it
    /// sits: one source element off its images by `1e-6` is found in the
    /// source; one transformed element moved by `1e-6` exceeds the roundoff
    /// bound. Neither array is touched, and the solver names the fault.
    #[test]
    fn an_asymmetry_that_is_not_roundoff_is_not_symmetrised() {
        let ctx = Ctx::new();
        let Model { eri, c, .. } = model(3.0, 13);
        let n = c.cols();
        let mut broken = eri.clone();
        broken[((n + 2) * n + 3) * n + 1] += 1e-6;
        let raw = super::super::full(&ctx, &broken, &c).expect("transform");
        let (kept, record) = full(&ctx, &broken, &c).expect("settled");
        assert!(!record.symmetrised && record.bound_fraction.is_none());
        assert!(record.defect > TOLERANCE);
        assert!(same_bits(&raw, &kept));
        let error = casci::validate(&ctx, &hamiltonian(kept, n)).expect_err("refused");
        assert!(
            error.to_string().contains("chemists' symmetries"),
            "{error}"
        );

        let mut moved = super::super::full(&ctx, &eri, &c).expect("transform");
        moved[((2 * n + 1) * n + 4) * n + 3] += 1e-6;
        let copy = moved.clone();
        let outcome = symmetrise(&ctx, &eri, &c, &mut moved).expect("outcome");
        assert!(
            matches!(outcome, Outcome::BeyondRoundoff(f) if f > 1.0),
            "{outcome:?}"
        );
        assert!(same_bits(&copy, &moved));
        let record = settle(&ctx, &eri, &c, &mut moved, 0..n).expect("record");
        assert!(!record.symmetrised && record.bound_fraction.expect("evaluated") > 1.0);
        let error = casci::validate(&ctx, &hamiltonian(moved, n)).expect_err("refused");
        assert!(
            error.to_string().contains("chemists' symmetries"),
            "{error}"
        );
    }

    /// **The bound holds and is not vacuous**: as the near-dependence
    /// tightens over two decades the defect grows by eight, stays below the
    /// bound, and stays within three orders of magnitude of it.
    #[test]
    fn the_roundoff_bound_holds_as_the_coefficients_grow() {
        let ctx = Ctx::new();
        let mut defects = Vec::new();
        for (size, seed) in [(10.0, 1), (100.0, 2), (1000.0, 3)] {
            let Model { eri, c, .. } = model(size, seed);
            let n = c.cols();
            let mut g = super::super::full(&ctx, &eri, &c).expect("transform");
            defects.push(defect(&ctx, &g, n, 0..n).expect("defect").absolute);
            let outcome = symmetrise(&ctx, &eri, &c, &mut g).expect("outcome");
            let Outcome::Symmetrised(fraction) = outcome else {
                panic!("size {size}: {outcome:?}");
            };
            assert!(
                fraction > 1e-3 && fraction <= 1.0,
                "size {size}: {fraction}"
            );
        }
        // Fourth power of the coefficients: four decades per decade, to
        // within the scatter of three random arrays.
        for pair in defects.windows(2) {
            let growth = pair[1] / pair[0];
            assert!(growth > 1e3 && growth < 1e5, "growth {growth:e}");
        }
    }

    /// The one-electron counterpart: untouched when accepted, averaged when
    /// the asymmetry is rounding, left alone when the source is asymmetric.
    #[test]
    fn the_one_electron_matrix_is_settled_the_same_way() {
        let Model { h, c, .. } = model(0.5, 21);
        let raw = super::super::one_electron(&h, &c).expect("transform");
        let mut kept = raw.clone();
        let record = settle_one(&h, &c, &mut kept).expect("record");
        assert!(!record.symmetrised && record.bound_fraction.is_none());
        assert_eq!(raw.as_slice(), kept.as_slice());

        let Model { h, c, .. } = model(3.0e4, 22);
        let raw = super::super::one_electron(&h, &c).expect("transform");
        let before = defect_one(&raw);
        assert!(!before.accepted(), "relative {:e}", before.relative());
        let mut settled = raw.clone();
        let record = settle_one(&h, &c, &mut settled).expect("record");
        assert!(record.symmetrised && record.bound_fraction.expect("bound") <= 1.0);
        assert_eq!(defect_one(&settled).absolute.to_bits(), 0.0_f64.to_bits());
        for (new, old) in settled.as_slice().iter().zip(raw.as_slice()) {
            assert!((new - old).abs() <= before.absolute);
        }

        let mut skewed = h.clone();
        skewed.set(1, 4, skewed.get(1, 4) + 1e-6);
        let raw = super::super::one_electron(&skewed, &c).expect("transform");
        let mut kept = raw.clone();
        let record = settle_one(&skewed, &c, &mut kept).expect("record");
        assert!(!record.symmetrised && record.bound_fraction.is_none());
        assert_eq!(raw.as_slice(), kept.as_slice());
    }

    /// Shapes that do not fit are errors, and the scan honours cancellation.
    #[test]
    fn malformed_shapes_and_cancellation_are_refused() {
        let ctx = Ctx::new();
        let Model { eri, c, .. } = model(1.0, 9);
        let n = c.cols();
        assert_eq!(
            defect(&ctx, &eri[1..], n, 0..n).expect_err("shape").code(),
            "NUMERIC"
        );
        assert_eq!(
            defect(&ctx, &eri, n, 0..n + 1).expect_err("window").code(),
            "NUMERIC"
        );
        let mut short = vec![0.0; 80];
        assert_eq!(
            symmetrise(&ctx, &eri, &c, &mut short)
                .expect_err("shape")
                .code(),
            "NUMERIC"
        );
        let mut wrong = Matrix::zeros(2, 2);
        assert!(settle_one(&Matrix::square(n), &c, &mut wrong).is_err());
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert_eq!(
            defect(&cancelled, &eri, n, 0..n)
                .expect_err("cancelled")
                .code(),
            "CANCELLED"
        );
    }
}
