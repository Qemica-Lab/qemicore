//! A matrix-product state over spatial orbitals, as plain dense tensors.
//!
//! This is the interchange form: what the native DMRG returns, what the
//! sequential preparation circuit is built from and what the overlap and
//! entropy analyses read. It carries no symmetry labels and assumes none.
//!
//! # Conventions
//!
//! Site `k` has the four local states `s = n_α + 2·n_β` — empty, α, β,
//! doubly occupied — and a tensor `A_k[s]` of shape `χ_k × χ_{k+1}`, with `χ_0 = χ_n = 1`. The
//! amplitude of a product of local states is the product of the matrices,
//! and that product state is the Jordan–Wigner basis state of the *site
//! order*: site `k` on qubits `2k` (α) and `2k + 1` (β).
//!
//! Site `k` holds orbital `ordering[k]`. Everything reported in terms of
//! orbitals — determinant amplitudes, density matrices, entropies — is in
//! the caller's orbital labels, and a determinant amplitude carries the sign
//! of the reordering: the site-order basis state is the product of the same
//! creation operators in a different order, and differs from the
//! orbital-order determinant by the parity of the inversions among the
//! occupied spin orbitals.
//!
//! # Gauge
//!
//! [`Mps::right_canonical`] returns the same state with every tensor a
//! right isometry, `Σ_s A[s]·A[s]ᵀ = 1`, and its norm separately. Rank
//! deficiency is removed at [`crate::RANK_TOLERANCE`]; that is the only
//! change to the state and it is below rounding of the amplitudes.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use crate::expansion::{Expansion, Truncated};
use crate::numeric::{Mat, svd};
use crate::site::{SITE_IDENTITY, SiteTable, string_of};
use crate::system::{MAX_ORBITALS, check_permutation, invalid};

/// Largest number of determinants [`Mps::expansion`] will enumerate.
pub const MAX_ENUMERATED: usize = 1 << 20;

/// Most orbitals [`Mps::from_expansion`] accepts: it holds all `4^n`
/// amplitudes.
pub const MAX_DENSE_ORBITALS: usize = 8;

/// The tensor of one site: `A[s]` of shape `left × right` for `s = 0..4`.
#[derive(Debug, Clone, PartialEq)]
pub struct SiteTensor {
    left: usize,
    right: usize,
    data: Vec<f64>,
}

impl SiteTensor {
    /// A site tensor from its entries, flat at `(s·left + l)·right + r`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a zero bond dimension, a slice that is
    /// not `4·left·right` long or a non-finite entry.
    pub fn new(left: usize, right: usize, data: Vec<f64>) -> Result<Self> {
        if left == 0 || right == 0 || data.len() != 4 * left * right {
            return Err(invalid(
                "mps.site",
                format!(
                    "{} entries do not make a 4 x {left} x {right} site tensor",
                    data.len()
                ),
            ));
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(invalid("mps.site", "a tensor entry is not finite"));
        }
        Ok(Self { left, right, data })
    }

    /// Left bond dimension.
    #[must_use]
    pub fn left(&self) -> usize {
        self.left
    }

    /// Right bond dimension.
    #[must_use]
    pub fn right(&self) -> usize {
        self.right
    }

    /// The entry `A[s][l, r]`.
    #[must_use]
    pub fn get(&self, s: usize, l: usize, r: usize) -> f64 {
        self.data[(s * self.left + l) * self.right + r]
    }

    /// The matrix `A[s]`.
    pub(crate) fn matrix(&self, s: usize) -> Mat {
        let size = self.left * self.right;
        Mat {
            rows: self.left,
            cols: self.right,
            data: self.data[s * size..(s + 1) * size].to_vec(),
        }
    }

    pub(crate) fn from_matrices(matrices: &[Mat; 4]) -> Self {
        let (left, right) = (matrices[0].rows, matrices[0].cols);
        let mut data = Vec::with_capacity(4 * left * right);
        for m in matrices {
            data.extend_from_slice(&m.data);
        }
        Self { left, right, data }
    }
}

/// A matrix-product state of `n` spatial orbitals.
#[derive(Debug, Clone, PartialEq)]
pub struct Mps {
    ordering: Vec<usize>,
    sites: Vec<SiteTensor>,
}

/// Spin-resolved one-particle density matrices, in orbital labels.
#[derive(Debug, Clone, PartialEq)]
pub struct Density {
    /// Number of orbitals.
    pub orbitals: usize,
    /// `⟨a†_pα a_qα⟩`, flat at `p·n + q`.
    pub alpha: Vec<f64>,
    /// `⟨a†_pβ a_qβ⟩`, flat at `p·n + q`.
    pub beta: Vec<f64>,
}

/// A state compressed into a matrix-product state, with what that cost.
#[derive(Debug, Clone, PartialEq)]
pub struct Compressed {
    /// The matrix-product state, right-canonical and normalised to one.
    pub mps: Mps,
    /// Squared norm of the expansion that was compressed.
    pub source_norm_squared: f64,
    /// Sum over the bonds of the fraction of the squared norm each
    /// truncation discarded. Zero when no bond exceeded the cap.
    pub discarded_weight: f64,
}

/// `Σ v · A[out]ᵀ · E · B[in]`: one site of a transfer from the left, with
/// the bra on the left index of `E`.
pub(crate) fn transfer_left(
    e: &Mat,
    bra: &SiteTensor,
    ket: &SiteTensor,
    op: &[(usize, usize, f64)],
) -> Mat {
    let mut out = Mat::zeros(bra.right, ket.right);
    let mut cache: [Option<Mat>; 4] = [None, None, None, None];
    for &(o, i, v) in op {
        let half = cache[i].get_or_insert_with(|| e.mul(&ket.matrix(i)));
        out.add_scaled(v, &bra.matrix(o).transpose().mul(half));
    }
    out
}

/// `Σ v · A[out] · F · B[in]ᵀ`: one site of a transfer from the right.
pub(crate) fn transfer_right(
    f: &Mat,
    bra: &SiteTensor,
    ket: &SiteTensor,
    op: &[(usize, usize, f64)],
) -> Mat {
    let mut out = Mat::zeros(bra.left, ket.left);
    let mut cache: [Option<Mat>; 4] = [None, None, None, None];
    for &(o, i, v) in op {
        let half = cache[i].get_or_insert_with(|| f.mul(&ket.matrix(i).transpose()));
        out.add_scaled(v, &bra.matrix(o).mul(half));
    }
    out
}

impl Mps {
    /// A state from its site tensors, site `k` holding orbital `ordering[k]`
    /// (the identity when `None`).
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for no sites, more than [`MAX_ORBITALS`],
    /// bonds that do not match, boundary bonds other than one, or an
    /// ordering that is not a permutation.
    pub fn new(sites: Vec<SiteTensor>, ordering: Option<Vec<usize>>) -> Result<Self> {
        let n = sites.len();
        if n == 0 || n > MAX_ORBITALS {
            return Err(invalid(
                "mps.sites",
                format!("{n} sites; between 1 and {MAX_ORBITALS} are supported"),
            ));
        }
        if sites[0].left != 1 || sites[n - 1].right != 1 {
            return Err(invalid(
                "mps.sites",
                "the boundary bonds must have dimension one",
            ));
        }
        if sites.windows(2).any(|w| w[0].right != w[1].left) {
            return Err(invalid(
                "mps.sites",
                "neighbouring tensors disagree about their bond",
            ));
        }
        let ordering = ordering.unwrap_or_else(|| (0..n).collect());
        check_permutation(&ordering, n)?;
        Ok(Self { ordering, sites })
    }

    /// Number of spatial orbitals.
    #[must_use]
    pub fn orbitals(&self) -> usize {
        self.sites.len()
    }

    /// The site tensors, in site order.
    #[must_use]
    pub fn sites(&self) -> &[SiteTensor] {
        &self.sites
    }

    /// The orbital each site holds.
    #[must_use]
    pub fn ordering(&self) -> &[usize] {
        &self.ordering
    }

    /// The `n + 1` bond dimensions, boundaries included.
    #[must_use]
    pub fn bond_dimensions(&self) -> Vec<usize> {
        let mut out = vec![1];
        out.extend(self.sites.iter().map(|s| s.right));
        out
    }

    /// The largest bond dimension.
    #[must_use]
    pub fn max_bond(&self) -> usize {
        self.sites.iter().map(|s| s.right).max().unwrap_or(1)
    }

    /// The local state of every site in the determinant `bits` (orbital
    /// labels), and the sign of the reordering to site order.
    fn site_states(&self, bits: u64) -> (Vec<usize>, f64) {
        let mut states = Vec::with_capacity(self.sites.len());
        let mut occupied = Vec::new();
        for &orbital in &self.ordering {
            let s = usize::from(bits >> (2 * orbital) & 1 == 1)
                + 2 * usize::from(bits >> (2 * orbital + 1) & 1 == 1);
            if s & 1 == 1 {
                occupied.push(2 * orbital);
            }
            if s & 2 == 2 {
                occupied.push(2 * orbital + 1);
            }
            states.push(s);
        }
        let mut inversions = 0_usize;
        for (index, &x) in occupied.iter().enumerate() {
            inversions += occupied[index + 1..].iter().filter(|&&y| y < x).count();
        }
        let sign = if inversions.is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        (states, sign)
    }

    /// The amplitude `⟨D|ψ⟩` of the determinant `bits`, in orbital labels.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a bit outside the `2n` spin orbitals.
    pub fn amplitude(&self, bits: u64) -> Result<f64> {
        let n = self.sites.len();
        if n < MAX_ORBITALS && bits >> (2 * n) != 0 {
            return Err(invalid(
                "mps.determinant",
                format!("{bits:#b} occupies a spin orbital outside the {n} orbitals"),
            ));
        }
        let (states, sign) = self.site_states(bits);
        let mut row = vec![1.0];
        for (site, &s) in self.sites.iter().zip(&states) {
            let mut next = vec![0.0; site.right];
            for (l, &weight) in row.iter().enumerate() {
                if weight == 0.0 {
                    continue;
                }
                for (r, slot) in next.iter_mut().enumerate() {
                    *slot += weight * site.get(s, l, r);
                }
            }
            row = next;
        }
        Ok(sign * row[0])
    }

    fn same_frame(&self, other: &Self) -> Result<()> {
        if self.sites.len() != other.sites.len() {
            return Err(invalid(
                "mps.orbitals",
                format!(
                    "states of {} and {} orbitals have no inner product",
                    self.sites.len(),
                    other.sites.len()
                ),
            ));
        }
        if self.ordering != other.ordering {
            return Err(QError::Unsupported {
                what: "the inner product of matrix-product states in different orbital orderings"
                    .into(),
                hint: Some(
                    "expand one of them in determinants, or run both in one ordering".into(),
                ),
            });
        }
        Ok(())
    }

    /// `⟨self|other⟩`, signed.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for different orbital counts;
    /// [`QError::Unsupported`] for different orderings.
    pub fn inner(&self, other: &Self) -> Result<f64> {
        self.same_frame(other)?;
        let table = SiteTable::new();
        let identity = table.entries(SITE_IDENTITY);
        let mut e = Mat::identity(1);
        for (bra, ket) in self.sites.iter().zip(&other.sites) {
            e = transfer_left(&e, bra, ket, identity);
        }
        Ok(e.data[0])
    }

    /// `⟨ψ|ψ⟩`.
    #[must_use]
    pub fn norm_squared(&self) -> f64 {
        let table = SiteTable::new();
        let identity = table.entries(SITE_IDENTITY);
        let mut e = Mat::identity(1);
        for site in &self.sites {
            e = transfer_left(&e, site, site, identity);
        }
        e.data[0]
    }

    /// `⟨ψ| ⊗_k O_k |ψ⟩` for one site operator per site, in site order.
    pub(crate) fn expectation_string(&self, table: &SiteTable, string: &[u8]) -> f64 {
        let mut e = Mat::identity(1);
        for (site, &id) in self.sites.iter().zip(string) {
            e = transfer_left(&e, site, site, table.entries(id));
        }
        e.data[0]
    }

    /// The same state with every tensor a right isometry, normalised to one,
    /// and the norm it had.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a state of zero norm; [`QError::Numeric`]
    /// from the decomposition; [`QError::Cancelled`].
    pub fn right_canonical(&self, ctx: &Ctx) -> Result<(Self, f64)> {
        let n = self.sites.len();
        let mut sites: Vec<Option<SiteTensor>> = vec![None; n];
        let mut carry = Mat::identity(1);
        for k in (0..n).rev() {
            ctx.check_cancelled()?;
            let site = &self.sites[k];
            let width = carry.cols;
            let mut m = Mat::zeros(site.left, 4 * width);
            for s in 0..4 {
                let block = site.matrix(s).mul(&carry);
                for l in 0..site.left {
                    for j in 0..width {
                        *m.at(l, s * width + j) = block.get(l, j);
                    }
                }
            }
            let d = svd(ctx, &m)?;
            let rank = d.rank();
            if rank == 0 {
                return Err(invalid("mps.sites", "the state has zero norm"));
            }
            let mut matrices = [
                Mat::zeros(rank, width),
                Mat::zeros(rank, width),
                Mat::zeros(rank, width),
                Mat::zeros(rank, width),
            ];
            for (s, matrix) in matrices.iter_mut().enumerate() {
                for i in 0..rank {
                    for j in 0..width {
                        *matrix.at(i, j) = d.vt.get(i, s * width + j);
                    }
                }
            }
            sites[k] = Some(SiteTensor::from_matrices(&matrices));
            carry = Mat::zeros(site.left, rank);
            for l in 0..site.left {
                for i in 0..rank {
                    *carry.at(l, i) = d.u.get(l, i) * d.s[i];
                }
            }
        }
        // The left boundary has dimension one, so what is carried out is the
        // norm with a sign, and the sign belongs to the state.
        let scalar = carry.data[0];
        let norm = scalar.abs();
        if norm <= 0.0 || !norm.is_finite() {
            return Err(invalid("mps.sites", "the state has zero norm"));
        }
        let mut sites: Vec<SiteTensor> = sites.into_iter().flatten().collect();
        if scalar < 0.0 {
            for v in &mut sites[0].data {
                *v = -*v;
            }
        }
        Ok((
            Self {
                ordering: self.ordering.clone(),
                sites,
            },
            norm,
        ))
    }

    fn enumerate(
        &self,
        ctx: &Ctx,
        k: usize,
        row: &[f64],
        states: &mut Vec<usize>,
        out: &mut Vec<(u64, f64)>,
    ) -> Result<()> {
        if k == self.sites.len() {
            if row[0] != 0.0 {
                if out.len() >= MAX_ENUMERATED {
                    return Err(QError::Unsupported {
                        what: "a determinant expansion of a matrix-product state with more than \
                               2^20 determinants"
                            .into(),
                        hint: Some(format!(
                            "enumeration stops at {MAX_ENUMERATED} determinants"
                        )),
                    });
                }
                // The list is handed back, so it is checked against the
                // budget as it grows and not held against it.
                if out.len().is_multiple_of(1 << 16) {
                    ctx.memory().check(16 * (out.len() as u64 + (1 << 16)))?;
                }
                let mut bits = 0_u64;
                for (site, &s) in states.iter().enumerate() {
                    bits |= (s as u64) << (2 * self.ordering[site]);
                }
                let (_, sign) = self.site_states(bits);
                out.push((bits, sign * row[0]));
            }
            return Ok(());
        }
        ctx.check_cancelled()?;
        let site = &self.sites[k];
        for s in 0..4 {
            let mut next = vec![0.0; site.right];
            for (l, &weight) in row.iter().enumerate() {
                if weight == 0.0 {
                    continue;
                }
                for (r, slot) in next.iter_mut().enumerate() {
                    *slot += weight * site.get(s, l, r);
                }
            }
            // A prefix whose partial product is exactly zero has no
            // determinant below it. A state with conserved particle numbers
            // is exactly zero outside its sector, so this is what keeps the
            // walk to the sector and not to all 4^n strings.
            if next.iter().all(|v| *v == 0.0) {
                continue;
            }
            states.push(s);
            self.enumerate(ctx, k + 1, &next, states, out)?;
            states.pop();
        }
        Ok(())
    }

    /// Every determinant with a non-zero amplitude, in orbital labels, with
    /// the amplitudes as they are (nothing normalised).
    ///
    /// # Errors
    /// [`QError::Unsupported`] past [`MAX_ENUMERATED`] determinants;
    /// [`QError::InvalidInput`] for a state with no non-zero amplitude;
    /// [`QError::MemoryExceeded`]; [`QError::Cancelled`].
    pub fn expansion(&self, ctx: &Ctx) -> Result<Expansion> {
        let mut out = Vec::new();
        self.enumerate(ctx, 0, &[1.0], &mut Vec::new(), &mut out)?;
        Expansion::new(self.sites.len(), out)
    }

    /// The `max_terms` determinants of largest weight, normalised, with the
    /// fraction of the state's squared norm they capture.
    ///
    /// # Errors
    /// As [`Self::expansion`] and [`Expansion::truncated`].
    pub fn leading(&self, ctx: &Ctx, max_terms: usize) -> Result<Truncated> {
        self.expansion(ctx)?.truncated(max_terms)
    }

    /// The matrix-product state of a determinant expansion, with bonds capped
    /// at `max_bond`.
    ///
    /// All `4^n` amplitudes are held and split bond by bond from the right
    /// by singular value decompositions. Where a bond's rank exceeds
    /// `max_bond` the smallest singular values are discarded, the fraction of
    /// the squared norm they carried is added to
    /// [`Compressed::discarded_weight`], and the kept ones are rescaled; the
    /// result is normalised to one whatever the norm of the expansion, which
    /// is returned beside it. With `max_bond` at least the largest Schmidt
    /// rank the state is reproduced to rounding.
    ///
    /// # Errors
    /// [`QError::Unsupported`] above [`MAX_DENSE_ORBITALS`];
    /// [`QError::InvalidInput`] for `max_bond = 0` or an expansion of zero
    /// norm; [`QError::Numeric`]; [`QError::Cancelled`].
    pub fn from_expansion(ctx: &Ctx, expansion: &Expansion, max_bond: usize) -> Result<Compressed> {
        let n = expansion.orbitals();
        if n > MAX_DENSE_ORBITALS {
            return Err(QError::Unsupported {
                what: format!("the dense compression of a state of {n} orbitals"),
                hint: Some(format!(
                    "all 4^n amplitudes are held, so this stops at {MAX_DENSE_ORBITALS} orbitals; \
                     the native DMRG builds larger states directly"
                )),
            });
        }
        if max_bond == 0 {
            return Err(invalid("mps.max_bond", "a bond needs at least one state"));
        }
        let source = expansion.norm_squared();
        if source <= 0.0 || !source.is_finite() {
            return Err(invalid(
                "mps.expansion",
                "an expansion of zero norm has no direction",
            ));
        }
        // rest[low + 4^k · j]: amplitude of the low k sites' states `low` with
        // the right block in its state j.
        let mut rest = vec![0.0; 1 << (2 * n)];
        for (&bits, &c) in expansion
            .determinants()
            .iter()
            .zip(expansion.coefficients())
        {
            rest[usize::try_from(bits).map_err(|_| invalid("mps.expansion", "bits overflow"))?] =
                c / source.sqrt();
        }
        let mut width = 1;
        let mut discarded = 0.0;
        let mut sites: Vec<Option<SiteTensor>> = vec![None; n];
        for k in (0..n).rev() {
            ctx.check_cancelled()?;
            let low = 1_usize << (2 * k);
            // Rows: the low k sites. Columns: (s, j).
            let mut m = Mat::zeros(low, 4 * width);
            for j in 0..width {
                for s in 0..4 {
                    for l in 0..low {
                        *m.at(l, s * width + j) = rest[l + low * (s + 4 * j)];
                    }
                }
            }
            let d = svd(ctx, &m)?;
            let rank = d.rank();
            let kept = rank.min(max_bond).max(1);
            let total = d.s.iter().fold(0.0, |acc, s| acc + s * s);
            let kept_weight = d.s[..kept].iter().fold(0.0, |acc, s| acc + s * s);
            if kept_weight <= 0.0 {
                return Err(invalid("mps.expansion", "the state has zero norm"));
            }
            if kept < rank {
                discarded += 1.0 - kept_weight / total;
            }
            let rescale = (total / kept_weight).sqrt();
            let mut matrices = [
                Mat::zeros(kept, width),
                Mat::zeros(kept, width),
                Mat::zeros(kept, width),
                Mat::zeros(kept, width),
            ];
            for (s, matrix) in matrices.iter_mut().enumerate() {
                for i in 0..kept {
                    for j in 0..width {
                        *matrix.at(i, j) = d.vt.get(i, s * width + j);
                    }
                }
            }
            sites[k] = Some(SiteTensor::from_matrices(&matrices));
            let mut next = vec![0.0; low * kept];
            for l in 0..low {
                for i in 0..kept {
                    next[l + low * i] = d.u.get(l, i) * d.s[i] * rescale;
                }
            }
            rest = next;
            width = kept;
        }
        // One row and one column remain: the norm, with the sign of the state.
        let mut sites: Vec<SiteTensor> = sites.into_iter().flatten().collect();
        let scalar = rest[0];
        for v in &mut sites[0].data {
            *v *= scalar;
        }
        let mps = Self::new(sites, None)?;
        let (mps, _) = mps.right_canonical(ctx)?;
        Ok(Compressed {
            mps,
            source_norm_squared: source,
            discarded_weight: discarded,
        })
    }

    /// The spin-resolved one-particle density matrices `⟨a†_pσ a_qσ⟩`, in
    /// orbital labels, for the state as it is (not normalised here).
    ///
    /// # Errors
    /// [`QError::Cancelled`].
    pub fn one_particle_density(&self, ctx: &Ctx) -> Result<Density> {
        let n = self.sites.len();
        let table = SiteTable::new();
        let mut density = Density {
            orbitals: n,
            alpha: vec![0.0; n * n],
            beta: vec![0.0; n * n],
        };
        for i in 0..n {
            ctx.check_cancelled()?;
            for j in 0..n {
                for spin in 0..2 {
                    let ops = [(2 * i + spin, true), (2 * j + spin, false)];
                    let value = string_of(&ops, n).map_or(0.0, |(sign, string)| {
                        sign * self.expectation_string(&table, &string)
                    });
                    let index = self.ordering[i] * n + self.ordering[j];
                    if spin == 0 {
                        density.alpha[index] = value;
                    } else {
                        density.beta[index] = value;
                    }
                }
            }
        }
        Ok(density)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bell_like() -> Expansion {
        // Two orbitals, one α and one β electron, all four determinants.
        Expansion::new(
            2,
            vec![(0b0011, 0.7), (0b1100, -0.4), (0b0110, 0.5), (0b1001, 0.3)],
        )
        .unwrap()
    }

    #[test]
    fn an_expansion_survives_the_round_trip_through_a_matrix_product_state() {
        let ctx = Ctx::new();
        let source = bell_like();
        let norm = source.norm_squared().sqrt();
        let packed = Mps::from_expansion(&ctx, &source, 16).unwrap();
        assert!(packed.discarded_weight.abs() < 1e-15);
        assert!((packed.mps.norm_squared() - 1.0).abs() < 1e-13);
        for (&bits, &c) in source.determinants().iter().zip(source.coefficients()) {
            assert!((packed.mps.amplitude(bits).unwrap() - c / norm).abs() < 1e-13);
        }
        let back = packed.mps.expansion(&ctx).unwrap();
        assert_eq!(back.determinants(), source.determinants());
        assert!((back.inner(&source).unwrap() - norm).abs() < 1e-13);
    }

    #[test]
    fn a_capped_bond_reports_the_weight_it_discards() {
        let ctx = Ctx::new();
        let source = bell_like();
        let capped = Mps::from_expansion(&ctx, &source, 1).unwrap();
        assert_eq!(capped.mps.max_bond(), 1);
        assert!(capped.discarded_weight > 1e-3);
        assert!((capped.mps.norm_squared() - 1.0).abs() < 1e-13);
        // The overlap with the source is what the discarded weight leaves.
        let overlap = capped
            .mps
            .expansion(&ctx)
            .unwrap()
            .inner(&source.truncated(4).unwrap().expansion)
            .unwrap();
        assert!((overlap * overlap - (1.0 - capped.discarded_weight)).abs() < 1e-12);
    }

    /// With the two orbitals exchanged, the determinant with one α electron
    /// in each orbital changes sign and the others do not: the reordering
    /// sign is the parity of the inversions among occupied spin orbitals.
    #[test]
    fn a_reordered_state_carries_the_fermionic_sign() {
        let ctx = Ctx::new();
        // One α in orbital 0 and one α in orbital 1: bits 0 and 2.
        let source = Expansion::new(2, vec![(0b0101, 1.0)]).unwrap();
        let packed = Mps::from_expansion(&ctx, &source, 4).unwrap().mps;
        let swapped = Mps::new(packed.sites().to_vec(), Some(vec![1, 0])).unwrap();
        // The same tensors read with the sites holding the other orbitals
        // describe the same determinant with the opposite sign.
        assert!((swapped.amplitude(0b0101).unwrap() + 1.0).abs() < 1e-14);
        assert!((packed.amplitude(0b0101).unwrap() - 1.0).abs() < 1e-14);
        assert!(packed.inner(&swapped).is_err());
    }

    #[test]
    fn malformed_states_are_refused() {
        assert!(SiteTensor::new(1, 1, vec![0.0; 3]).is_err());
        assert!(SiteTensor::new(0, 1, Vec::new()).is_err());
        let a = SiteTensor::new(1, 2, vec![0.0; 8]).unwrap();
        let b = SiteTensor::new(1, 1, vec![1.0; 4]).unwrap();
        assert!(Mps::new(vec![a.clone(), b.clone()], None).is_err());
        assert!(Mps::new(vec![a], None).is_err());
        assert!(Mps::new(vec![b.clone()], Some(vec![1])).is_err());
        assert!(Mps::new(vec![b], None).unwrap().amplitude(0b100).is_err());
        let ctx = Ctx::new();
        let big = Expansion::single(9, 1).unwrap();
        assert!(matches!(
            Mps::from_expansion(&ctx, &big, 4),
            Err(QError::Unsupported { .. })
        ));
    }
}
