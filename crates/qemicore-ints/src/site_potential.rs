//! The potential of external charges at many sites — point or Gaussian — as
//! batched one-electron integrals, and their first derivatives.
//!
//! The environment models need `A_k,μν = ⟨μ| O_k |ν⟩` at sites that are not
//! nuclei — surface elements of a continuum, charges of a molecular-mechanics
//! environment — three ways: contracted with a density at every site, summed
//! with one weight per site into a matrix, and differentiated. The kernel is
//!
//! ```text
//! O_k = 1/|r − C_k|                       Kernel::Point
//! O_k = erf(√ζ_k |r − C_k|)/|r − C_k|      Kernel::Gaussian(ζ)
//! ```
//!
//! the potential of a unit point charge, or of a unit normalised Gaussian
//! charge `(ζ_k/π)^{3/2} exp(−ζ_k|r − C_k|²)`, at `C_k`. Both are positive and
//! carry no sign: the electron's charge is the caller's to write down, beside
//! the nuclear term it cancels against (as in [`crate::esp`]).
//!
//! # The derivative, and who it is credited to
//!
//! [`gradient`] returns, for weights `w_k` and a density `P`,
//!
//! ```text
//! centres[A] = Σ_k w_k Σ_μν P_μν ∂A_k,μν/∂R_A    (basis functions on atom A)
//! sites[k]   =     w_k Σ_μν P_μν ∂A_k,μν/∂C_k    (the site itself)
//! ```
//!
//! The kernel computes the bra-centre and site derivatives of each shell
//! pair; the ket centre's is `−(bra + site)`, because moving bra, ket and site
//! together changes nothing. Every derivative is credited: the bra's and the
//! ket's to the atoms the shells sit on, the site's to the site. Translational
//! invariance is therefore a property of the output — `Σ_A centres[A] +
//! Σ_k sites[k] = 0` — and a test asserts it. Neither part is a force: a
//! caller turns them into one with its own signs and charges.
//!
//! # Walking the lower triangle
//!
//! Shell pairs are walked with `j ≤ i` and an off-diagonal block weighted by
//! `P_μν + P_νμ`. That is exact for any `P`, symmetric or not, because the
//! integral and each of its derivatives are symmetric in `μν`; nothing here
//! assumes the density is.
//!
//! # Determinism and cost
//!
//! Sites are processed in chunks in parallel. A chunk owns its sites'
//! outputs and, in [`gradient`], its own per-atom accumulator, and the
//! accumulators are summed serially in chunk order, so every result is the
//! same bits at any thread count; [`weighted_matrix`] and
//! [`weighted_field_matrix`] are parallel over shell pairs instead, each pair
//! owning its block. The memory is the output plus a per-thread scratch,
//! quoted against the budget before any integral is evaluated.
//!
//! [`potentials`], [`potentials_and_fields`] and the two weighted matrices
//! form no block per site: the density, or the sites' weights, are contracted
//! in the Hermite basis, and a site costs each overlapping primitive pair one
//! Hermite Coulomb table and a dot product over it
//! (`backend::native::mcmurchie_davidson::site_potential`). A primitive pair
//! whose whole contribution is bounded below `1e-20` is not evaluated.
//! [`gradient`], which credits the basis centres, still forms the derivative
//! blocks: `K · n_shell²` shell-pair evaluations for `K` sites.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use crate::backend::native::check_angular_momentum;
use crate::backend::native::mcmurchie_davidson::{
    SiteScratch, cartesian_weights, site_density_into, site_derivative_blocks, site_weighted_into,
};

/// Sites evaluated per pass over the shell pairs.
///
/// A performance constant, not a numerical one: the sum inside a site does
/// not depend on how the sites are grouped. It does fix the order in which
/// [`gradient`] folds its per-atom partial sums, which is why it is a
/// constant rather than a function of the thread count.
pub const CHUNK: usize = 64;

/// Sites a task of the density-contracted passes takes.
///
/// Each site's outputs are its own, so this constant reaches no number. It
/// is larger than [`CHUNK`] because such a task re-expands every primitive
/// pair's Hermite coefficients, a cost the sites of the task share.
const VALUE_CHUNK: usize = 256;

/// The most sites one call accepts.
///
/// The outputs are `3K` numbers and the cost `K · n_shell²` shell pairs; past
/// a million sites an environment wants a multipole or Ewald treatment, not a
/// direct sum, and this refuses rather than starting a run that cannot end.
pub const MAX_SITES: usize = 1_000_000;

/// The operator at each site.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kernel<'a> {
    /// `1/|r − C_k|`: a unit point charge.
    Point,
    /// `erf(√ζ_k |r − C_k|)/|r − C_k|`: a unit Gaussian charge of exponent
    /// `ζ_k`, in inverse square Bohr, one exponent per site.
    Gaussian(&'a [f64]),
}

impl<'a> Kernel<'a> {
    fn exponents(self) -> Option<&'a [f64]> {
        match self {
            Self::Point => None,
            Self::Gaussian(exponents) => Some(exponents),
        }
    }
}

/// The derivative of `Σ_k w_k Tr(P A_k)`, split by what moves.
#[derive(Debug, Clone, PartialEq)]
pub struct SiteGradient {
    /// With respect to each atom's basis-function centres, in atom order:
    /// `Σ_k w_k Σ_μν P_μν ∂A_k,μν/∂R_A`, in Hartree per Bohr per unit weight.
    pub centres: Vec<[f64; 3]>,
    /// With respect to each site's position, in site order:
    /// `w_k Σ_μν P_μν ∂A_k,μν/∂C_k`.
    pub sites: Vec<[f64; 3]>,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn validate(basis: &BasisSet, points: &[[f64; 3]], kernel: Kernel<'_>) -> Result<()> {
    check_angular_momentum(basis)?;
    if points.len() > MAX_SITES {
        return Err(QError::Unsupported {
            what: format!(
                "{} potential sites in one call, above the limit of {MAX_SITES}",
                points.len()
            ),
            hint: Some(
                "the sum over sites is direct; a larger environment needs a multipole \
                 treatment"
                    .into(),
            ),
        });
    }
    if let Some(index) = points.iter().position(|p| !p.iter().all(|c| c.is_finite())) {
        return Err(invalid(
            "sites",
            format!("site {index} has a non-finite position"),
        ));
    }
    if let Kernel::Gaussian(exponents) = kernel {
        if exponents.len() != points.len() {
            return Err(invalid(
                "sites.exponents",
                format!(
                    "{} Gaussian exponents for {} sites; one per site is required",
                    exponents.len(),
                    points.len()
                ),
            ));
        }
        if let Some(index) = exponents.iter().position(|z| !(z.is_finite() && *z > 0.0)) {
            return Err(invalid(
                "sites.exponents",
                format!(
                    "site {index} has Gaussian exponent {}; an exponent must be positive \
                     and finite (a point charge is Kernel::Point)",
                    exponents[index]
                ),
            ));
        }
    }
    Ok(())
}

fn validate_weights(points: &[[f64; 3]], weights: &[f64]) -> Result<()> {
    if weights.len() != points.len() {
        return Err(invalid(
            "sites.weights",
            format!(
                "{} weights for {} sites; one per site is required",
                weights.len(),
                points.len()
            ),
        ));
    }
    if let Some(index) = weights.iter().position(|w| !w.is_finite()) {
        return Err(invalid(
            "sites.weights",
            format!("site {index} has a non-finite weight"),
        ));
    }
    Ok(())
}

fn validate_density(basis: &BasisSet, density: &Matrix<f64>) -> Result<()> {
    let n = basis.n_functions();
    if density.rows() != n || density.cols() != n {
        return Err(QError::Numeric {
            operation: "site_potential".into(),
            message: format!(
                "the density is {}x{}, not {n}x{n}",
                density.rows(),
                density.cols()
            ),
        });
    }
    Ok(())
}

fn overflow() -> QError {
    QError::Numeric {
        operation: "site_potential".into(),
        message: "the workspace byte count overflows".into(),
    }
}

/// `a · b · 8`, refusing overflow.
fn doubles(a: usize, b: usize) -> Result<u64> {
    a.checked_mul(b)
        .and_then(|n| n.checked_mul(8))
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(overflow)
}

/// Bytes one in-flight chunk holds: Cartesian and transformed bra and site
/// derivative blocks for the largest shell pair, three axes each.
fn chunk_scratch(basis: &BasisSet) -> Result<u64> {
    let largest = basis
        .shells
        .iter()
        .map(|s| s.cart_size().max(s.size()))
        .max()
        .unwrap_or(0);
    doubles(CHUNK.saturating_mul(12), largest.saturating_mul(largest))
}

/// Conservative bytes for [`gradient`] over `sites` sites and `atoms` atoms.
///
/// The returned site and atom vectors, the per-chunk atom accumulators held
/// until the serial fold, and one chunk's derivative scratch per thread of
/// the current pool. It is what [`gradient`] checks the budget for before
/// any integral is evaluated, and it bounds [`potentials`] as well.
///
/// # Errors
/// Returns [`QError::Numeric`] if the count overflows.
pub fn workspace_bytes(basis: &BasisSet, sites: usize, atoms: usize) -> Result<u64> {
    let chunks = sites.div_ceil(CHUNK);
    let outputs = doubles(sites.saturating_add(atoms), 3)?;
    let partials = doubles(chunks, atoms.saturating_mul(3))?;
    let scratch = chunk_scratch(basis)?
        .checked_mul(u64::try_from(rayon::current_num_threads()).map_err(|_| overflow())?)
        .ok_or_else(overflow)?;
    outputs
        .checked_add(partials)
        .and_then(|n| n.checked_add(scratch))
        .ok_or_else(overflow)
}

/// The density weight of one element of block `(i, j)` in the lower-triangle
/// walk: `P_μν`, or `P_μν + P_νμ` off the diagonal.
fn pair_weight(density: &Matrix<f64>, diagonal: bool, mu: usize, nu: usize) -> f64 {
    if diagonal {
        density.get(mu, nu)
    } else {
        density.get(mu, nu) + density.get(nu, mu)
    }
}

/// The density's weights over each shell pair's raw Cartesian integrals, in
/// the order of the lower-triangle walk `(i, j ≤ i)`; an off-diagonal pair
/// carries `P_μν + P_νμ`.
fn pair_densities(basis: &BasisSet, density: &Matrix<f64>) -> Vec<Vec<f64>> {
    let offsets = basis.shell_offsets();
    let pairs: Vec<(usize, usize)> = (0..basis.shells.len())
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .collect();
    pairs
        .par_iter()
        .map(|&(i, j)| {
            let (si, sj) = (&basis.shells[i], &basis.shells[j]);
            let (ni, nj) = (si.size(), sj.size());
            let mut weights = vec![0.0; ni * nj];
            for m in 0..ni {
                for n in 0..nj {
                    weights[m * nj + n] =
                        pair_weight(density, i == j, offsets[i] + m, offsets[j] + n);
                }
            }
            cartesian_weights(si, sj, &weights)
        })
        .collect()
}

/// The density-contracted pass behind [`potentials`] and
/// [`potentials_and_fields`]: chunks of [`VALUE_CHUNK`] sites in parallel,
/// each walking the shell pairs in order and owning its sites' outputs.
fn contracted(
    ctx: &Ctx,
    basis: &BasisSet,
    density: &Matrix<f64>,
    points: &[[f64; 3]],
    kernel: Kernel<'_>,
    fields: bool,
) -> Result<(Vec<f64>, Vec<[f64; 3]>)> {
    ctx.check_cancelled()?;
    validate(basis, points, kernel)?;
    validate_density(basis, density)?;
    ctx.memory()
        .check(workspace_bytes(basis, points.len(), 0)?)?;
    let exponents = kernel.exponents();
    let cartesian = pair_densities(basis, density);

    let chunks: Vec<(Vec<f64>, Vec<[f64; 3]>)> = points
        .par_chunks(VALUE_CHUNK)
        .enumerate()
        .map(|(index, chunk)| -> Result<(Vec<f64>, Vec<[f64; 3]>)> {
            ctx.check_cancelled()?;
            let start = index * VALUE_CHUNK;
            let chunk_exponents = exponents.map(|e| &e[start..start + chunk.len()]);
            let mut values = vec![0.0; chunk.len()];
            let mut gradients = vec![[0.0; 3]; if fields { chunk.len() } else { 0 }];
            let mut scratch = SiteScratch::new();
            let mut pair = 0;
            for (i, si) in basis.shells.iter().enumerate() {
                for sj in basis.shells.iter().take(i + 1) {
                    let weights = &cartesian[pair];
                    pair += 1;
                    if weights.iter().all(|w| *w == 0.0) {
                        continue;
                    }
                    site_density_into(
                        si,
                        sj,
                        weights,
                        chunk,
                        chunk_exponents,
                        &mut values,
                        fields.then_some(gradients.as_mut_slice()),
                        &mut scratch,
                    );
                }
            }
            Ok((values, gradients))
        })
        .collect::<Result<_>>()?;
    let mut values = Vec::with_capacity(points.len());
    let mut gradients = Vec::with_capacity(if fields { points.len() } else { 0 });
    for (v, g) in chunks {
        values.extend(v);
        gradients.extend(g);
    }
    Ok((values, gradients))
}

/// `Σ_μν P_μν A_k,μν` at every site, in Hartree per unit charge.
///
/// For [`Kernel::Point`] this is [`crate::esp::electron_potential`],
/// evaluated in parallel; a test holds the two equal.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a non-finite site or a malformed
/// Gaussian exponent list, [`QError::Unsupported`] above [`MAX_SITES`] or for
/// angular momentum the engine does not support, [`QError::Numeric`] for a
/// misshapen density, [`QError::MemoryExceeded`] if [`workspace_bytes`] does
/// not fit the budget, and [`QError::Cancelled`] on cancellation.
pub fn potentials(
    ctx: &Ctx,
    basis: &BasisSet,
    density: &Matrix<f64>,
    points: &[[f64; 3]],
    kernel: Kernel<'_>,
) -> Result<Vec<f64>> {
    Ok(contracted(ctx, basis, density, points, kernel, false)?.0)
}

/// [`potentials`] and, from the same tables, each site's own derivative
/// `Σ_μν P_μν ∂A_k,μν/∂C_k` — [`gradient`]'s `sites` at unit weights, without
/// the basis-centre derivatives a caller that moves no atom does not need.
///
/// # Errors
/// As [`potentials`].
pub fn potentials_and_fields(
    ctx: &Ctx,
    basis: &BasisSet,
    density: &Matrix<f64>,
    points: &[[f64; 3]],
    kernel: Kernel<'_>,
) -> Result<(Vec<f64>, Vec<[f64; 3]>)> {
    contracted(ctx, basis, density, points, kernel, true)
}

/// The weighted pass behind [`weighted_matrix`] and
/// [`weighted_field_matrix`]: parallel over shell pairs, each owning its
/// block and taking the sites in order.
fn weighted(
    ctx: &Ctx,
    basis: &BasisSet,
    points: &[[f64; 3]],
    kernel: Kernel<'_>,
    weights: &[f64],
    vectors: Option<&[[f64; 3]]>,
) -> Result<Matrix<f64>> {
    ctx.check_cancelled()?;
    validate(basis, points, kernel)?;
    validate_weights(points, weights)?;
    if let Some(vectors) = vectors {
        if vectors.len() != points.len() {
            return Err(invalid(
                "sites.vectors",
                format!(
                    "{} vectors for {} sites; one per site is required",
                    vectors.len(),
                    points.len()
                ),
            ));
        }
        if let Some(index) = vectors
            .iter()
            .position(|v| !v.iter().all(|c| c.is_finite()))
        {
            return Err(invalid(
                "sites.vectors",
                format!("site {index} has a non-finite vector"),
            ));
        }
    }
    let n = basis.n_functions();
    // The matrix, the per-pair blocks it is assembled from, and one chunk of
    // value blocks per thread.
    let quote = doubles(n, n)?
        .checked_mul(2)
        .and_then(|b| b.checked_add(chunk_scratch(basis).ok()?))
        .ok_or_else(overflow)?;
    ctx.memory().check(quote)?;
    let offsets = basis.shell_offsets();
    let exponents = kernel.exponents();
    let magnitude = weights.iter().map(|w| w.abs()).sum::<f64>()
        + vectors.map_or(0.0, |v| {
            v.iter()
                .map(|v| v[0].abs() + v[1].abs() + v[2].abs())
                .sum::<f64>()
        });

    let pairs: Vec<(usize, usize)> = (0..basis.shells.len())
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .collect();
    let blocks: Vec<Vec<f64>> = pairs
        .par_iter()
        .map(|&(i, j)| -> Result<Vec<f64>> {
            ctx.check_cancelled()?;
            let (si, sj) = (&basis.shells[i], &basis.shells[j]);
            let mut block = vec![0.0; si.size() * sj.size()];
            let mut scratch = SiteScratch::new();
            site_weighted_into(
                si,
                sj,
                points,
                exponents,
                weights,
                vectors,
                magnitude,
                &mut block,
                &mut scratch,
            );
            Ok(block)
        })
        .collect::<Result<_>>()?;

    let mut out = Matrix::zeros(n, n);
    for (&(i, j), block) in pairs.iter().zip(&blocks) {
        let nj = basis.shells[j].size();
        for m in 0..basis.shells[i].size() {
            for k in 0..nj {
                let value = block[m * nj + k];
                out.set(offsets[i] + m, offsets[j] + k, value);
                out.set(offsets[j] + k, offsets[i] + m, value);
            }
        }
    }
    Ok(out)
}

/// `Σ_k w_k A_k` as a full symmetric matrix, in Hartree per unit weight.
///
/// # Errors
/// As [`potentials`], with [`QError::InvalidInput`] for a weight list of the
/// wrong length or a non-finite weight in place of the density check.
pub fn weighted_matrix(
    ctx: &Ctx,
    basis: &BasisSet,
    points: &[[f64; 3]],
    kernel: Kernel<'_>,
    weights: &[f64],
) -> Result<Matrix<f64>> {
    weighted(ctx, basis, points, kernel, weights, None)
}

/// `Σ_k [w_k A_k + v_k·∂A_k/∂C_k]` as a full symmetric matrix: the weighted
/// sum of the potential integrals and of their derivatives with respect to
/// the sites' own positions, one weight and one vector a site.
///
/// It is the density derivative of `Σ_k [w_k Tr(P A_k) + v_k·∂Tr(P A_k)/∂C_k]`,
/// the adjoint of [`potentials_and_fields`]; a test holds the two to that.
///
/// # Errors
/// As [`weighted_matrix`], with [`QError::InvalidInput`] for a vector list of
/// the wrong length or a non-finite vector.
pub fn weighted_field_matrix(
    ctx: &Ctx,
    basis: &BasisSet,
    points: &[[f64; 3]],
    kernel: Kernel<'_>,
    weights: &[f64],
    vectors: &[[f64; 3]],
) -> Result<Matrix<f64>> {
    weighted(ctx, basis, points, kernel, weights, Some(vectors))
}

/// The derivative of `Σ_k w_k Σ_μν P_μν A_k,μν` with respect to every
/// basis-function centre and every site; see the module docs for the
/// convention and the crediting.
///
/// `atoms` is the length of [`SiteGradient::centres`]; every shell's atom
/// index must be below it.
///
/// # Errors
/// As [`potentials`]; additionally [`QError::InvalidInput`] for a weight list
/// of the wrong length or a non-finite weight, and for a shell whose atom
/// index is not below `atoms`.
pub fn gradient(
    ctx: &Ctx,
    basis: &BasisSet,
    atoms: usize,
    density: &Matrix<f64>,
    points: &[[f64; 3]],
    kernel: Kernel<'_>,
    weights: &[f64],
) -> Result<SiteGradient> {
    ctx.check_cancelled()?;
    validate(basis, points, kernel)?;
    validate_weights(points, weights)?;
    validate_density(basis, density)?;
    if let Some(shell) = basis.shells.iter().find(|s| s.atom >= atoms) {
        return Err(invalid(
            "atoms",
            format!(
                "a shell sits on atom {} but only {atoms} atoms were given",
                shell.atom
            ),
        ));
    }
    ctx.memory()
        .check(workspace_bytes(basis, points.len(), atoms)?)?;
    let offsets = basis.shell_offsets();
    let exponents = kernel.exponents();

    let chunks: Vec<(Vec<[f64; 3]>, Vec<[f64; 3]>)> = points
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(index, chunk)| -> Result<(Vec<[f64; 3]>, Vec<[f64; 3]>)> {
            ctx.check_cancelled()?;
            let start = index * CHUNK;
            let chunk_exponents = exponents.map(|e| &e[start..start + chunk.len()]);
            let chunk_weights = &weights[start..start + chunk.len()];
            let mut centres = vec![[0.0; 3]; atoms];
            let mut sites = vec![[0.0; 3]; chunk.len()];
            for (i, si) in basis.shells.iter().enumerate() {
                for (j, sj) in basis.shells.iter().enumerate().take(i + 1) {
                    let (bra, site) = site_derivative_blocks(si, sj, chunk, chunk_exponents);
                    let (ni, nj) = (si.size(), sj.size());
                    let stride = ni * nj;
                    for (q, &w) in chunk_weights.iter().enumerate() {
                        for axis in 0..3 {
                            let at = (q * 3 + axis) * stride;
                            let (mut d_bra, mut d_site) = (0.0, 0.0);
                            for m in 0..ni {
                                for n in 0..nj {
                                    let p = pair_weight(
                                        density,
                                        i == j,
                                        offsets[i] + m,
                                        offsets[j] + n,
                                    );
                                    d_bra += p * bra[at + m * nj + n];
                                    d_site += p * site[at + m * nj + n];
                                }
                            }
                            // Bra to its atom, ket by translational
                            // invariance to its own, site to the site.
                            centres[si.atom][axis] += w * d_bra;
                            centres[sj.atom][axis] -= w * (d_bra + d_site);
                            sites[q][axis] += w * d_site;
                        }
                    }
                }
            }
            Ok((centres, sites))
        })
        .collect::<Result<_>>()?;

    let mut centres = vec![[0.0; 3]; atoms];
    let mut sites = Vec::with_capacity(points.len());
    for (partial, chunk_sites) in chunks {
        for (acc, value) in centres.iter_mut().zip(&partial) {
            for axis in 0..3 {
                acc[axis] += value[axis];
            }
        }
        sites.extend(chunk_sites);
    }
    Ok(SiteGradient { centres, sites })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::native::mcmurchie_davidson::site_blocks;
    use crate::backend::native::potential_blocks;
    use qemicore_basis::Shell;
    use qemicore_mol::geometry::Point;

    /// The Gaussian kernel at an enormous exponent is the point kernel, block
    /// for block, through the kernels themselves; the public functions build
    /// on these blocks.
    #[test]
    fn a_very_narrow_gaussian_block_is_the_point_block() {
        let si = Shell::new_pure(
            2,
            vec![1.7, 0.5],
            &[0.6, 0.5],
            Point::bohr(0.0, 0.0, 0.0),
            0,
        )
        .unwrap();
        let sj = Shell::new(
            1,
            vec![0.9, 0.3],
            &[0.7, 0.4],
            Point::bohr(1.1, 0.4, -0.7),
            1,
        )
        .unwrap();
        let points = [[2.0, -1.0, 0.5], [-0.4, 0.3, 1.9]];
        let point = potential_blocks(&si, &sj, &points);
        let ours = site_blocks(&si, &sj, &points, None);
        assert_eq!(point.len(), ours.len());
        for (a, b) in point.iter().zip(&ours) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "the point kernel is the probe kernel"
            );
        }
        let narrow = site_blocks(&si, &sj, &points, Some(&[1e14, 1e14]));
        for (a, b) in point.iter().zip(&narrow) {
            assert!((a - b).abs() < 1e-10 * a.abs().max(1.0), "{a} vs {b}");
        }
    }

    /// Water-like: pure `d`, Cartesian `d`, `p` and contracted `s` shells on
    /// three centres.
    fn basis() -> BasisSet {
        let at = |x: f64, y: f64, z: f64| Point::bohr(x, y, z);
        BasisSet {
            shells: vec![
                Shell::new(
                    0,
                    vec![130.7, 23.8, 6.4],
                    &[0.15, 0.53, 0.44],
                    at(0.0, 0.0, 0.2),
                    0,
                )
                .unwrap(),
                Shell::new(1, vec![5.0, 1.1], &[0.3, 0.8], at(0.0, 0.0, 0.2), 0).unwrap(),
                Shell::new_pure(2, vec![1.2], &[1.0], at(0.0, 0.0, 0.2), 0).unwrap(),
                Shell::new(2, vec![0.8, 0.3], &[0.6, 0.5], at(0.0, 1.4, -0.9), 1).unwrap(),
                Shell::new(
                    0,
                    vec![3.4, 0.6, 0.17],
                    &[0.15, 0.53, 0.44],
                    at(0.0, 1.4, -0.9),
                    1,
                )
                .unwrap(),
                Shell::new_pure(1, vec![0.7], &[1.0], at(0.0, -1.4, -0.9), 2).unwrap(),
            ],
            name: "oracle".into(),
        }
    }

    fn density(n: usize) -> Matrix<f64> {
        let mut p = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                p.set(
                    i,
                    j,
                    0.2 + 0.1 * ((i * 7 + j * 3) % 5) as f64 - 0.015 * j as f64,
                );
            }
        }
        p
    }

    fn sites() -> (Vec<[f64; 3]>, Vec<f64>, Vec<f64>) {
        let points: Vec<[f64; 3]> = (0..40)
            .map(|k| {
                let t = f64::from(k) * 0.37;
                [3.0 * t.cos(), 2.5 * t.sin(), 0.1 * f64::from(k) - 2.0]
            })
            .collect();
        let weights = (0..40).map(|k| 0.4 - 0.03 * f64::from(k)).collect();
        let exponents = (0..40).map(|k| 0.3 + 0.2 * f64::from(k)).collect();
        (points, weights, exponents)
    }

    /// The contracted passes against the route they replaced: a block per
    /// site from `site_blocks`, contracted with the density or summed with
    /// the weights function pair by function pair.
    #[test]
    fn the_contracted_passes_are_the_block_route() {
        let b = basis();
        let n = b.n_functions();
        let p = density(n);
        let offsets = b.shell_offsets();
        let (points, weights, exponents) = sites();
        let ctx = Ctx::new();
        for kernel in [Kernel::Point, Kernel::Gaussian(&exponents)] {
            let mut values = vec![0.0; points.len()];
            let mut matrix = Matrix::zeros(n, n);
            for (i, si) in b.shells.iter().enumerate() {
                for (j, sj) in b.shells.iter().enumerate().take(i + 1) {
                    let blocks = site_blocks(si, sj, &points, kernel.exponents());
                    let (ni, nj) = (si.size(), sj.size());
                    for q in 0..points.len() {
                        for m in 0..ni {
                            for k in 0..nj {
                                let v = blocks[q * ni * nj + m * nj + k];
                                let (mu, nu) = (offsets[i] + m, offsets[j] + k);
                                values[q] += pair_weight(&p, i == j, mu, nu) * v;
                                let sum = matrix.get(mu, nu) + weights[q] * v;
                                matrix.set(mu, nu, sum);
                                if i != j {
                                    matrix.set(nu, mu, sum);
                                }
                            }
                        }
                    }
                }
            }
            let ours = potentials(&ctx, &b, &p, &points, kernel).unwrap();
            for (a, w) in ours.iter().zip(&values) {
                assert!(
                    (a - w).abs() < 1e-12 * w.abs().max(1.0),
                    "{kernel:?}: {a} vs {w}"
                );
            }
            let ours = weighted_matrix(&ctx, &b, &points, kernel, &weights).unwrap();
            assert!(
                ours.axpy(-1.0, &matrix).unwrap().max_abs() < 1e-12 * matrix.max_abs().max(1.0),
                "{kernel:?}: {}",
                ours.axpy(-1.0, &matrix).unwrap().max_abs()
            );
        }
    }
}
