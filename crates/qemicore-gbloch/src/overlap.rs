//! Bloch-summed overlap and kinetic matrices, and the linear-dependency
//! control of the Bloch basis.
//!
//! A Bloch function is `φ_μk(r) = Σ_T e^{ik·T} μ(r − T)`, and per unit cell
//!
//! ```text
//! S_μν(k) = Σ_T e^{ik·T} ⟨μ₀|ν_T⟩        T_μν(k) = Σ_T e^{ik·T} ⟨μ₀|−½∇²|ν_T⟩
//! ```
//!
//! Both sums converge absolutely and are truncated shell pair by shell pair
//! on a rigorous bound ([`crate::bounds`]): a displaced pair enters while the
//! envelope overlap that bounds `|S|`, or the one that bounds `|T|`, is at
//! least [`Settings::pair_threshold`]. The bounds of the pairs left out are
//! then summed term by term out to where they are a millionth of the
//! threshold, the rest is bounded in closed form
//! (`crate::bounds::Envelope::remainder`), and the total is reported as a
//! rigorous bound on the element-wise truncation error of each matrix. The
//! cut depends only on the two shells and their separation, so a supercell
//! and the k-mesh it folds to keep exactly the same terms.
//!
//! # Linear dependency
//!
//! Diffuse Gaussians that are harmless in a molecule overlap their own images
//! in a solid, and `S(k)` loses rank. Each `S(k)` is diagonalised; directions
//! below [`Settings::linear_dependency_threshold`] are projected out and
//! counted, and an eigenvalue below [`Settings::condition_refusal`] refuses
//! the calculation, because below it the truncation error of the lattice sum
//! is no longer small against the eigenvalue it is divided by.

use rayon::prelude::*;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use crate::bounds::{Envelope, reach};
use crate::cell::{Cell, KPoints};
use crate::hermite::{self, ShellData};
use crate::linalg::{C, CMatrix, eigh, phase};
use crate::settings::Settings;

/// The lattice translations one shell pair keeps, and what it leaves out.
#[derive(Debug, Clone)]
pub(crate) struct PairImages {
    pub(crate) kept: Vec<[f64; 3]>,
    pub(crate) overlap_tail: f64,
    pub(crate) kinetic_tail: f64,
}

/// Envelopes of every shell of a basis, computed once.
#[derive(Debug)]
pub(crate) struct ShellBounds {
    pub(crate) value: Vec<Envelope>,
    laplacian: Vec<Envelope>,
}

impl ShellBounds {
    pub(crate) fn new(shells: &[ShellData]) -> Self {
        Self {
            value: shells.iter().map(Envelope::value).collect(),
            laplacian: shells.iter().map(Envelope::laplacian).collect(),
        }
    }

    /// Translations `T` of shell `j` kept against shell `i` in the reference
    /// cell, and the summed bounds of the ones left out.
    pub(crate) fn images(
        &self,
        cell: &Cell<'_>,
        shells: &[ShellData],
        i: usize,
        j: usize,
        threshold: f64,
    ) -> Result<PairImages> {
        let (a, b) = (shells[i].centre, shells[j].centre);
        let overlap = |r2: f64| self.value[i].overlap(&self.value[j], r2);
        // The kinetic bound is taken in both orders. The integral is symmetric
        // but `∫|μ||½∇²ν|` is not, and a cut that depended on which shell is
        // called `i` would keep different terms for a cell and for a supercell
        // that happens to number the same two shells the other way round.
        let kinetic = |r2: f64| {
            let forward = self.value[i].overlap(&self.laplacian[j], r2);
            forward.max(self.value[j].overlap(&self.laplacian[i], r2))
        };
        let both = |r2: f64| overlap(r2).max(kinetic(r2));
        let radius = reach(both, threshold * 1e-6);
        let centre = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        // Beyond the enumerated sphere the terms are bounded in closed form.
        let (half, volume) = (cell.half_diagonal(), cell.volume());
        let mut out = PairImages {
            kept: Vec::new(),
            overlap_tail: self.value[i].remainder(&self.value[j], radius, half, volume),
            kinetic_tail: self.value[i]
                .remainder(&self.laplacian[j], radius, half, volume)
                .max(self.value[j].remainder(&self.laplacian[i], radius, half, volume)),
        };
        for t in cell.translations(centre, radius)? {
            let d = [0, 1, 2].map(|c| b[c] + t[c] - a[c]);
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if both(r2) >= threshold {
                out.kept.push(t);
            } else {
                out.overlap_tail += overlap(r2);
                out.kinetic_tail += kinetic(r2);
            }
        }
        Ok(out)
    }
}

/// Lattice-summed one-electron matrices at every k-point.
#[derive(Debug, Clone)]
pub struct OneElectron {
    /// `S(k)`, Hermitian, one per k-point.
    pub overlap: Vec<CMatrix>,
    /// `T(k)`, Hermitian, in Hartree.
    pub kinetic: Vec<CMatrix>,
    /// `X(k)` with `X† S X = 1` on the retained space, `nbf × retained`.
    pub orthogonalizer: Vec<CMatrix>,
    /// Smallest eigenvalue of each `S(k)`.
    pub smallest_eigenvalue: Vec<f64>,
    /// Directions projected out of each `S(k)`.
    pub dropped: Vec<usize>,
    /// Largest summed bound of the overlap terms a shell pair leaves out.
    pub overlap_tail: f64,
    /// Largest summed bound of the kinetic terms a shell pair leaves out, in Hartree.
    pub kinetic_tail: f64,
    /// Largest number of lattice translations any shell pair keeps.
    pub pair_images: usize,
    /// Largest antihermitian element of `S(k)` or `T(k)` as summed, before it
    /// was removed. The cut is symmetric in the two shells, so this is rounding;
    /// anything larger is a fault in a kernel, not a truncation.
    pub asymmetry: f64,
}

struct PairBlock {
    overlap: Vec<C>,
    kinetic: Vec<C>,
    images: PairImages,
}

/// Build `S(k)` and `T(k)` and orthogonalise the Bloch basis at every k-point.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for settings out of range,
/// [`QError::Numeric`] when an eigenvalue of `S(k)` is below
/// [`Settings::condition_refusal`], and propagates cancellation, memory and
/// eigensolver failures.
pub fn run(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    settings: &Settings,
) -> Result<OneElectron> {
    settings.validate()?;
    let ctx = ctx.child("gbloch/overlap");
    let shells: Vec<ShellData> = cell.basis().shells.iter().map(ShellData::new).collect();
    let bounds = ShellBounds::new(&shells);
    let offsets = cell.basis().shell_offsets();
    let (nbf, nk, ns) = (cell.basis().n_functions(), kpoints.len(), shells.len());

    let pairs: Vec<(usize, usize)> = (0..ns).flat_map(|i| (0..ns).map(move |j| (i, j))).collect();
    let blocks: Vec<PairBlock> = pairs
        .par_iter()
        .map(|&(i, j)| {
            ctx.check_cancelled()?;
            pair_block(
                cell,
                kpoints,
                &shells,
                &bounds,
                i,
                j,
                settings.pair_threshold,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let mut overlap = vec![CMatrix::zeros(nbf, nbf); nk];
    let mut kinetic = vec![CMatrix::zeros(nbf, nbf); nk];
    let (mut overlap_tail, mut kinetic_tail, mut pair_images) = (0.0_f64, 0.0_f64, 0_usize);
    for (&(i, j), block) in pairs.iter().zip(&blocks) {
        let (ni, nj) = (shells[i].size, shells[j].size);
        for k in 0..nk {
            for a in 0..ni {
                for b in 0..nj {
                    let at = (k * ni + a) * nj + b;
                    overlap[k].set(offsets[i] + a, offsets[j] + b, block.overlap[at]);
                    kinetic[k].set(offsets[i] + a, offsets[j] + b, block.kinetic[at]);
                }
            }
        }
        overlap_tail = overlap_tail.max(block.images.overlap_tail);
        kinetic_tail = kinetic_tail.max(block.images.kinetic_tail);
        pair_images = pair_images.max(block.images.kept.len());
    }

    let mut out = OneElectron {
        overlap,
        kinetic,
        orthogonalizer: Vec::with_capacity(nk),
        smallest_eigenvalue: Vec::with_capacity(nk),
        dropped: Vec::with_capacity(nk),
        overlap_tail,
        kinetic_tail,
        pair_images,
        asymmetry: 0.0,
    };
    for k in 0..nk {
        ctx.check_cancelled()?;
        let skew = out.overlap[k]
            .anti_hermitian_norm()
            .max(out.kinetic[k].anti_hermitian_norm());
        out.asymmetry = out.asymmetry.max(skew);
        out.overlap[k].hermitize();
        out.kinetic[k].hermitize();
        let (x, smallest, dropped) = orthogonalizer(&ctx, &out.overlap[k], k, settings)?;
        out.orthogonalizer.push(x);
        out.smallest_eigenvalue.push(smallest);
        out.dropped.push(dropped);
    }
    Ok(out)
}

/// One shell pair summed over its kept translations, for every k-point:
/// `[k][a][b]` over the shells' own functions.
fn pair_block(
    cell: &Cell<'_>,
    kpoints: &KPoints,
    shells: &[ShellData],
    bounds: &ShellBounds,
    i: usize,
    j: usize,
    threshold: f64,
) -> Result<PairBlock> {
    let (si, sj) = (&shells[i], &shells[j]);
    let images = bounds.images(cell, shells, i, j, threshold)?;
    let (ni, nj, nk) = (si.size, sj.size, kpoints.len());
    let mut overlap = vec![C::ZERO; nk * ni * nj];
    let mut kinetic = vec![C::ZERO; nk * ni * nj];
    for t in &images.kept {
        let shifted = [0, 1, 2].map(|c| sj.centre[c] + t[c]);
        let dist = hermite::pair(si, si.centre, sj, shifted, 2, 0.0);
        let (s, k) = hermite::overlap_kinetic(&dist, si, sj);
        let mut dims = [si.ncart(), sj.ncart()];
        let s = hermite::to_ao(hermite::to_ao(s, &mut dims, 0, si), &mut dims, 1, sj);
        let mut dims = [si.ncart(), sj.ncart()];
        let k = hermite::to_ao(hermite::to_ao(k, &mut dims, 0, si), &mut dims, 1, sj);
        for (n, kvec) in kpoints.cartesian().iter().enumerate() {
            let factor = phase(kvec[0] * t[0] + kvec[1] * t[1] + kvec[2] * t[2]);
            let range = n * ni * nj..(n + 1) * ni * nj;
            for (slot, &value) in overlap[range.clone()].iter_mut().zip(&s) {
                *slot += factor.scale(value);
            }
            for (slot, &value) in kinetic[range].iter_mut().zip(&k) {
                *slot += factor.scale(value);
            }
        }
    }
    Ok(PairBlock {
        overlap,
        kinetic,
        images,
    })
}

/// Canonical orthogonalisation of one `S(k)`: `(X, λ_min, dropped)`.
fn orthogonalizer(
    ctx: &Ctx,
    overlap: &CMatrix,
    k: usize,
    settings: &Settings,
) -> Result<(CMatrix, f64, usize)> {
    let n = overlap.rows();
    let (values, vectors) = eigh(ctx, overlap)?;
    let smallest = values.first().copied().unwrap_or(0.0);
    if smallest < settings.condition_refusal {
        return Err(QError::Numeric {
            operation: "gbloch::overlap".into(),
            message: format!(
                "the Bloch basis is linearly dependent at k-point {k}: the smallest eigenvalue \
                 of S(k) is {smallest:.3e}, below the refusal threshold {:.1e}; remove the most \
                 diffuse functions",
                settings.condition_refusal
            ),
        });
    }
    let dropped = values
        .iter()
        .filter(|&&v| v < settings.linear_dependency_threshold)
        .count();
    let mut x = CMatrix::zeros(n, n - dropped);
    for (column, source) in (dropped..n).enumerate() {
        let scale = 1.0 / values[source].sqrt();
        for row in 0..n {
            x.set(row, column, vectors.get(row, source).scale(scale));
        }
    }
    Ok((x, smallest, dropped))
}
