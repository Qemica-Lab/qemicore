//! Density fitting: the resolution of the identity over an auxiliary basis.
//!
//! Every AO product `μ(r)ν(r)` is a charge distribution, and there are `n²` of
//! them — but they are enormously redundant, because a product of two Gaussians
//! is itself a Gaussian and the set of them spans a space far smaller than
//! `n²`. Density fitting exploits that by expanding each product in a fixed
//! **auxiliary** basis:
//!
//! ```text
//! μν ≈ Σ_P c^{μν}_P · P        (μν|λσ) ≈ Σ_PQ (μν|P) [J⁻¹]_PQ (Q|λσ)
//! ```
//!
//! with `J_PQ = (P|Q)` the Coulomb metric. Absorbing `J^{-1/2}` into the
//! three-centre integrals gives the symmetric form this module produces:
//!
//! ```text
//! B^P_μν = Σ_Q (μν|Q) [J^{-1/2}]_QP        (μν|λσ) ≈ Σ_P B^P_μν B^P_λσ
//! ```
//!
//! which is the same shape [`crate::cholesky`] produces, reached differently.
//!
//! # Cholesky and density fitting, side by side
//!
//! They are worth comparing because the choice between them is not about speed
//! alone:
//!
//! | | Cholesky | Density fitting |
//! |---|---|---|
//! | rank | chosen by a threshold | fixed by the auxiliary basis |
//! | error | bounded for free, in exact arithmetic under the PSD-residual premise | depends on a basis someone else fitted |
//! | cost | needs the integrals it decomposes | needs only 3- and 2-centre integrals |
//!
//! The last row is why DF is what production codes use: it never forms the `n⁴`
//! array at all, and its integrals are `O(n²·N_aux)` rather than `O(n⁴)`. The
//! middle row is why Cholesky landed first here — an approximation whose error
//! you can state is worth more, early, than one that is faster. The statement
//! has a premise, and [`crate::cholesky`] spells it out: the bound is the
//! Cauchy–Schwarz inequality on the remaining diagonal of a positive
//! semidefinite residual, which that module assumes and does not certify, and
//! it describes the truncation, not the rounding of the stored factors.
//!
//! # An auxiliary basis is fitted for a purpose, and it is not this one
//!
//! Measured on water with `cc-pVDZ-RIFIT` as the auxiliary set, worst *single
//! integral* error against the exact four-centre values:
//!
//! | Orbital basis | `N_aux` | worst error | compression |
//! |---|---:|---:|---:|
//! | STO-3G | 84 | `5.1e-4` | 0.6× |
//! | cc-pVDZ | 84 | `2.5e-2` | 6.9× |
//!
//! The larger orbital basis fits **worse**, which looks backwards and is not.
//! `RIFIT` sets are fitted to reproduce the *correlation* integrals `(ia|jb)` —
//! occupied–virtual blocks — because that is all RI-MP2 consumes. They are not
//! fitted for the core-dominated integrals that dominate a Coulomb or exchange
//! build, and reproducing those to `2.5e-2` Ha is the set behaving as designed
//! rather than failing. A `JKFIT` set is the one to pair with a Fock build, and
//! one is vendored for it: `def2-universal-JKFIT`, in
//! `data/basis/def2-universal-jkfit.qbas`, which the SCF driver names as the
//! default auxiliary set of a density-fitted Fock build. The table above is
//! measured with the correlation-fitted set this module's unit tests fit over,
//! not with that one.
//!
//! That dependence on purpose is the concrete reason the DF error term cannot
//! be a bound, even in the conditional sense [`crate::cholesky`]'s is: the
//! error depends on what the auxiliary set was fitted for and on which
//! integrals the consumer actually touches, and neither is knowable from the
//! fit alone. Stating a single number for "the DF error" would be inventing
//! one.
//!
//! The compression column carries its own warning. At STO-3G the auxiliary basis
//! is *larger* than the `n²` products it expands, so fitting costs more storage
//! than the dense array — density fitting pays off at scale and is a pessimization
//! below it.
//!
//! # The metric is inverted through its eigendecomposition
//!
//! `J` is positive definite in exact arithmetic, but auxiliary sets are close to
//! linearly dependent by design — that is what makes them small — so the
//! smallest eigenvalues run into rounding. Inverting through
//! [`qemicore_tensor::linalg::sqrt_inv_sym`] with a threshold discards those
//! directions instead of amplifying them, which is the same canonical
//! orthogonalization the SCF applies to the overlap matrix and for the same
//! reason.
//!
//! # The fit is streamed
//!
//! The three-centre integrals are `n²·N_aux` doubles and the fitted tensor is
//! as large again, but a pair's fitted row needs that pair's integrals and
//! the inverse root and nothing else. So the integrals are evaluated a slab
//! of orbital pairs at a time (only `μ ≥ ν`: the product does not care which
//! function is written first), each slab is multiplied by the inverse root,
//! and its rows are scattered into the tensor before the next slab exists.
//! The peak is the tensor plus two slabs and the metric's copies
//! ([`fit_peak_bytes`]); it was about 2.5 tensors while the unfitted array
//! and its per-pair blocks were held beside the result.
//!
//! The integrals come from
//! `backend::native::mcmurchie_davidson::three_centre`, which prepares each
//! orbital shell pair once for every auxiliary shell instead of once per
//! block, and neglects a block only under the Schwarz bound at
//! [`PAIR_NEGLECT`].
//!
//! # Square and triangular storage
//!
//! [`Fitted`] stores both `μν` and `νμ`, which is what every consumer written
//! against it indexes. [`PackedFitted`] ([`fit_packed`]) stores `μ ≥ ν` only,
//! half the memory, for the builders of [`crate::rij`] that take it; the two
//! convert into each other bit for bit.

use rayon::prelude::*;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op, Order};
use qemicore_tensor::linalg;

use crate::backend::native::mcmurchie_davidson::three_centre::{Neglected, Plan, Scratch};
use crate::backend::native::{check_angular_momentum, two_centre_block};

/// Eigenvalue floor for the fitting metric, relative to its largest diagonal
/// element.
///
/// Auxiliary basis sets are deliberately near-linearly-dependent, so `J` has a
/// long tail of tiny eigenvalues that carry no information and, inverted,
/// amplify rounding into the fit. `1e-10` discards those and keeps everything
/// that matters; it is the same reasoning as the SCF's linear-dependency
/// threshold on the overlap matrix.
///
/// The scale is `max_P (P|P)`, read off the metric before it is diagonalized,
/// and not the largest eigenvalue. A diagonal element of a symmetric matrix
/// never exceeds its largest eigenvalue, so this floor is at or below the one
/// an eigenvalue-relative rule would set and discards no direction that rule
/// would keep.
pub const METRIC_THRESHOLD: f64 = 1e-10;

/// Schwarz threshold of the three-centre integrals: a shell-pair by
/// auxiliary-shell block whose bound `√max(μν|μν) · √max(P|P)` is at or below
/// this is left zero.
///
/// The bound is the Cauchy–Schwarz inequality of the Coulomb kernel, so every
/// neglected integral is at or below the threshold in magnitude. That is a
/// statement about the integrals; the energy sees them through `J^{-1/2}`,
/// whose amplification no a-priori bound captures usefully, so the effect is
/// measured instead (2026-11-15, alanine dipeptide, 22 atoms, RHF/cc-pVDZ
/// over def2-universal-JKFIT, 1,499,232 blocks, energy −492.8948378858 Eh):
///
/// | threshold | blocks neglected | converged energy moves by |
/// |---|---:|---:|
/// | `1e-14` | 11,148 (0.74%) | `3.2e-12` Eh |
/// | `1e-12` | 16,042 (1.07%) | `8.9e-12` Eh |
/// | `1e-10` | 25,254 (1.68%) | `1.35e-11` Eh |
///
/// each against the same build with no Schwarz screening. At `1e-14` that is
/// 56 units in the last place of the energy, and inside what reordering the
/// arithmetic alone does to a fitted energy of this size: the kernel and
/// summation-order change that came with the screening, with the screening
/// off, moved the same energy by `5.3e-12` Eh. On a molecule that compact the
/// primitive-pair cutoff has already removed nearly everything the bound
/// finds, and the screening bought no measurable time there (the bounds
/// themselves cost 0.05 s of a 2.5 s fit). It is kept for extended molecules,
/// where a pair product of `1e-14` is reached at about three quarters of the
/// distance at which the primitive cutoff's `e^-60` is; that case has not
/// been timed. A molecule a few bonds across neglects nothing and keeps
/// every bit.
pub const PAIR_NEGLECT: f64 = 1e-14;

/// Doubles of three-centre integrals evaluated, fitted and scattered at a
/// time: a memory knob only. Every row of a slab is fitted on its own, so the
/// slab boundaries cannot reach a number.
const SLAB_DOUBLES: usize = 1 << 20;

/// Doubles of one slab for `nbf` functions over `naux` auxiliary ones: the
/// target, or every pair's integrals when those are fewer. (A single task
/// larger than the target is a slab of its own and exceeds it; that takes a
/// family pair of `i` shells.)
fn slab_doubles(nbf: usize, naux: usize) -> usize {
    SLAB_DOUBLES.min(pair_count(nbf).saturating_mul(naux))
}

/// The three-index tensor `B^P_μν`.
#[derive(Debug, Clone)]
pub struct Fitted {
    /// Basis-function count.
    pub nbf: usize,
    /// Auxiliary function count actually retained after the metric's
    /// near-null directions were discarded.
    pub naux: usize,
    /// Auxiliary functions the basis offered, before that discarding.
    pub naux_offered: usize,
    /// `naux × nbf²`, row-major: `B^P_μν` at `p * nbf² + μ*nbf + ν`.
    pub b: Vec<f64>,
}

impl Fitted {
    /// The fitted approximation to `(μν|λσ)`.
    #[must_use]
    pub fn integral(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        let (bra, ket) = (mu * self.nbf + nu, lambda * self.nbf + sigma);
        let stride = self.nbf * self.nbf;
        (0..self.naux)
            .map(|p| self.b[p * stride + bra] * self.b[p * stride + ket])
            .sum()
    }

    /// Storage ratio against the dense array.
    #[must_use]
    pub fn compression(&self) -> f64 {
        let dense = (self.nbf * self.nbf) as f64 * (self.nbf * self.nbf) as f64;
        let factored = self.naux as f64 * (self.nbf * self.nbf) as f64;
        if factored == 0.0 {
            f64::INFINITY
        } else {
            dense / factored
        }
    }

    /// The same tensor in triangular pair storage: the `μ ≥ ν` half of every
    /// slab, bit for bit. What [`fit`] returns is symmetric in `μν` exactly,
    /// so nothing is lost; a tensor from elsewhere loses its upper triangle.
    ///
    /// # Errors
    /// [`QError::Numeric`] when the storage is not `naux × nbf²`; memory
    /// admission for the packed copy.
    pub fn pack(&self, ctx: &Ctx) -> Result<PackedFitted> {
        let n = self.nbf;
        if self.b.len() != self.naux * n * n {
            return Err(QError::Numeric {
                operation: "df::Fitted::pack".into(),
                message: format!(
                    "the fitted tensor holds {} entries, not naux × nbf² for {} retained \
                     directions and {n} basis functions",
                    self.b.len(),
                    self.naux
                ),
            });
        }
        let pairs = pair_count(n);
        check_budget(ctx, self.naux * pairs)?;
        let mut b = vec![0.0; self.naux * pairs];
        if n > 0 {
            b.par_chunks_mut(pairs)
                .zip(self.b.par_chunks(n * n))
                .for_each(|(packed, square)| {
                    let mut at = 0;
                    for mu in 0..n {
                        packed[at..=at + mu].copy_from_slice(&square[mu * n..=mu * n + mu]);
                        at += mu + 1;
                    }
                });
        }
        Ok(PackedFitted {
            nbf: n,
            naux: self.naux,
            naux_offered: self.naux_offered,
            b,
        })
    }
}

/// Number of basis-function pairs `μ ≥ ν`.
#[must_use]
pub const fn pair_count(nbf: usize) -> usize {
    nbf * (nbf + 1) / 2
}

/// Position of the pair `μ ≥ ν` in triangular pair storage.
#[must_use]
pub const fn pair_index(mu: usize, nu: usize) -> usize {
    mu * (mu + 1) / 2 + nu
}

/// The three-index tensor `B^P_μν` in triangular pair storage: the `μ ≥ ν`
/// half, which is all of it, since `B^P_μν = B^P_νμ`.
///
/// Half the memory of [`Fitted`] and half the traffic of a Coulomb build. It
/// is what [`fit_packed`] returns and what the `*_packed` builders of
/// [`crate::rij`] contract; [`Self::unpack`] gives the square tensor every
/// other consumer indexes.
#[derive(Debug, Clone)]
pub struct PackedFitted {
    /// Basis-function count.
    pub nbf: usize,
    /// Auxiliary functions retained.
    pub naux: usize,
    /// Auxiliary functions the basis offered.
    pub naux_offered: usize,
    /// `naux × nbf(nbf+1)/2`, row-major: `B^P_μν`, `μ ≥ ν`, at
    /// `p · pairs + pair_index(μ, ν)`.
    pub b: Vec<f64>,
}

impl PackedFitted {
    /// The square tensor, bit for bit: each stored element at `μν` and `νμ`.
    ///
    /// # Errors
    /// [`QError::Numeric`] when the storage is not `naux × nbf(nbf+1)/2`;
    /// memory admission for the square copy.
    pub fn unpack(&self, ctx: &Ctx) -> Result<Fitted> {
        let n = self.nbf;
        let pairs = pair_count(n);
        if self.b.len() != self.naux * pairs {
            return Err(QError::Numeric {
                operation: "df::PackedFitted::unpack".into(),
                message: format!(
                    "the packed tensor holds {} entries, not naux × nbf(nbf+1)/2 for {} \
                     retained directions and {n} basis functions",
                    self.b.len(),
                    self.naux
                ),
            });
        }
        check_budget(ctx, self.naux * n * n)?;
        let mut b = vec![0.0; self.naux * n * n];
        if n > 0 {
            b.par_chunks_mut(n * n)
                .zip(self.b.par_chunks(pairs))
                .for_each(|(square, packed)| unpack_slab(packed, square, n));
        }
        Ok(Fitted {
            nbf: n,
            naux: self.naux,
            naux_offered: self.naux_offered,
            b,
        })
    }

    /// The fit's rank compression against the dense array, `nbf² / naux`:
    /// the figure [`Fitted::compression`] reports for the same fit, so a
    /// record of the fit does not depend on which storage held it. The
    /// triangular storage itself is about half that tensor again.
    #[must_use]
    pub fn compression(&self) -> f64 {
        let dense = (self.nbf * self.nbf) as f64 * (self.nbf * self.nbf) as f64;
        let factored = self.naux as f64 * (self.nbf * self.nbf) as f64;
        if factored == 0.0 {
            f64::INFINITY
        } else {
            dense / factored
        }
    }

    /// The fitted approximation to `(μν|λσ)`, as [`Fitted::integral`].
    #[must_use]
    pub fn integral(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        let at = |a: usize, b: usize| pair_index(a.max(b), a.min(b));
        let (bra, ket) = (at(mu, nu), at(lambda, sigma));
        let pairs = pair_count(self.nbf);
        (0..self.naux)
            .map(|p| self.b[p * pairs + bra] * self.b[p * pairs + ket])
            .sum()
    }
}

/// One slab of triangular pair storage written out square, both triangles.
pub(crate) fn unpack_slab(packed: &[f64], square: &mut [f64], n: usize) {
    let mut at = 0;
    for mu in 0..n {
        let row = &packed[at..=at + mu];
        square[mu * n..=mu * n + mu].copy_from_slice(row);
        for (nu, &value) in row.iter().enumerate() {
            square[nu * n + mu] = value;
        }
        at += mu + 1;
    }
}

/// Bytes [`fit`] holds at its peak for `nbf` functions over `naux` auxiliary
/// ones: the tensor it returns, the slab of integrals being fitted and its
/// fitted image, and the metric with the eigensolver's copies of it.
///
/// The three-centre integrals are never held whole: before 2026-11-15 the fit
/// kept them (`naux·nbf²`), their per-pair blocks (half that again) and the
/// tensor together, about 2.5 times this figure's first term.
#[must_use]
pub fn fit_peak_bytes(nbf: usize, naux: usize) -> u64 {
    peak_bytes(nbf.saturating_mul(nbf), nbf, naux)
}

/// [`fit_peak_bytes`] of [`fit_packed`].
#[must_use]
pub fn fit_packed_peak_bytes(nbf: usize, naux: usize) -> u64 {
    peak_bytes(pair_count(nbf), nbf, naux)
}

/// Bytes of the triangular tensor [`fit_packed`] returns when it keeps every
/// one of `naux` auxiliary functions: what a fitted Fock build holds for the
/// length of its SCF.
#[must_use]
pub fn packed_bytes(nbf: usize, naux: usize) -> u64 {
    (naux as u64)
        .saturating_mul(pair_count(nbf) as u64)
        .saturating_mul(size_of::<f64>() as u64)
}

fn peak_bytes(stride: usize, nbf: usize, naux: usize) -> u64 {
    let slab = slab_doubles(nbf, naux) as u64;
    let (stride, naux) = (stride as u64, naux as u64);
    let tensor = naux.saturating_mul(stride);
    // Two slabs (integrals and their fitted image) and four `naux²` matrices
    // (metric, eigenvectors, the eigensolver's workspace, the inverse root).
    let scratch = (2 * slab).saturating_add(naux.saturating_mul(naux).saturating_mul(4));
    tensor
        .saturating_add(scratch)
        .saturating_mul(size_of::<f64>() as u64)
}

/// Fit the two-electron integrals over `auxiliary`.
///
/// The three-centre integrals are evaluated a slab of orbital pairs at a
/// time, each slab multiplied by `J^{-1/2}` and scattered into the tensor
/// before the next is computed, so the unfitted integrals never exist whole
/// ([`fit_peak_bytes`]).
///
/// # Errors
/// Returns [`QError::Numeric`] if either basis has no functions or the metric
/// has no usable directions, [`QError::Unsupported`] if either basis carries a
/// shell above the native kernel's angular-momentum ceiling, and propagates
/// allocation and cancellation failures.
pub fn fit(ctx: &Ctx, basis: &BasisSet, auxiliary: &BasisSet) -> Result<Fitted> {
    let nbf = basis.n_functions();
    let (naux, naux_offered, b, _) = fit_into(ctx, basis, auxiliary, nbf * nbf, |mu, nu| {
        (mu * nbf + nu, Some(nu * nbf + mu))
    })?;
    Ok(Fitted {
        nbf,
        naux,
        naux_offered,
        b,
    })
}

/// [`fit`] into triangular pair storage: the same integrals, the same metric
/// and the same products, so `fit_packed(..).unpack(..)` is `fit(..)` bit for
/// bit, without the square tensor ever being held.
///
/// # Errors
/// As [`fit`].
pub fn fit_packed(ctx: &Ctx, basis: &BasisSet, auxiliary: &BasisSet) -> Result<PackedFitted> {
    fit_packed_with_root(ctx, basis, auxiliary).map(|factors| factors.fitted)
}

/// The fitted tensor in triangular pair storage with the inverse root of the
/// fitting metric it absorbed: everything the fit's own derivative is
/// assembled from ([`crate::df_gradient`]).
///
/// `B^p_μν = Σ_Q (μν|Q) L_Qp` with `L = J^{-1/2}` over the kept directions,
/// so the fit coefficients `C^Q_μν = Σ_P (J⁻¹)_QP (μν|P)` are `Σ_p L_Qp B^p_μν`
/// and neither the three-centre integrals nor the metric's eigenvectors are
/// needed again.
#[derive(Debug, Clone)]
pub struct FitFactors {
    /// The tensor, as [`fit_packed`] returns it.
    pub fitted: PackedFitted,
    /// `L = J^{-1/2}`, `naux_offered × naux`: the offered auxiliary functions
    /// by the directions the metric's threshold kept.
    pub root: Matrix<f64>,
}

/// [`fit_packed`], keeping the inverse root: the same tensor to the bit.
///
/// # Errors
/// As [`fit`].
pub fn fit_packed_with_root(
    ctx: &Ctx,
    basis: &BasisSet,
    auxiliary: &BasisSet,
) -> Result<FitFactors> {
    let nbf = basis.n_functions();
    let (naux, naux_offered, b, root) =
        fit_into(ctx, basis, auxiliary, pair_count(nbf), |mu, nu| {
            (pair_index(mu, nu), None)
        })?;
    Ok(FitFactors {
        fitted: PackedFitted {
            nbf,
            naux,
            naux_offered,
            b,
        },
        root,
    })
}

/// The fit, with each retained direction's slab `stride` doubles long and the
/// pair `μ ≥ ν` stored where `place` says (once, or at two mirrored places).
fn fit_into(
    ctx: &Ctx,
    basis: &BasisSet,
    auxiliary: &BasisSet,
    stride: usize,
    place: impl Fn(usize, usize) -> (usize, Option<usize>) + Sync,
) -> Result<(usize, usize, Vec<f64>, Matrix<f64>)> {
    let ctx = ctx.child("ints/df");
    let nbf = basis.n_functions();
    let naux = auxiliary.n_functions();
    // Refused before any integral. An orbital basis without functions has no
    // products to expand, and would make the slabs chunked below zero doubles
    // long, which the thread pool answers with a panic; an auxiliary basis
    // without functions has no metric.
    if nbf == 0 {
        return Err(QError::Numeric {
            operation: "df::fit".into(),
            message: "the orbital basis has no functions".into(),
        });
    }
    if naux == 0 {
        return Err(QError::Numeric {
            operation: "df::fit".into(),
            message: "the auxiliary basis has no functions".into(),
        });
    }
    // Both bases go through the native kernel, so both are held to its
    // ceiling here rather than inside a shell-pair task.
    check_ceiling(basis, "orbital")?;
    check_ceiling(auxiliary, "auxiliary")?;
    let aux_offsets = auxiliary.shell_offsets();

    let metric = metric_matrix(&ctx, auxiliary, &aux_offsets)?;
    ctx.check_cancelled()?;
    let inverse_root = linalg::sqrt_inv_sym(&ctx, &metric, METRIC_THRESHOLD * largest(&metric))?;
    let kept = inverse_root.cols();
    let plan = Plan::new(&ctx, basis, auxiliary, &diagonal(&metric), PAIR_NEGLECT)?;
    drop(metric);

    check_budget(&ctx, kept * stride + 2 * slab_doubles(nbf, naux))?;
    let mut b = vec![0.0; kept * stride];
    let mut image: Vec<f64> = Vec::new();
    // `B = (J^{-1/2})ᵀ · (μν|Q)ᵀ`, a slab of pairs at a time, `kept × pairs`.
    //
    // The column-major `naux × kept` inverse root is the row-major view of its
    // transpose, and the slab's `pairs × naux` integrals, read transposed, are
    // the right operand. Each element is one chain `w.mul_add(v, acc)` from
    // `+0.0` over the auxiliary index, ascending (`Order::Fused`): a function
    // of the pair's integrals and the inverse root alone, so neither the slab
    // boundaries nor the schedule nor the thread count can reach it.
    for_each_slab(&ctx, &plan, naux, SLAB_DOUBLES, |rows, values| {
        let pairs = rows.len();
        image.clear();
        image.resize(kept * pairs, 0.0);
        gemm::gemm_par(
            Order::Fused,
            Mode::Overwrite,
            Op::N,
            MatRef::new(inverse_root.as_slice(), kept, naux, naux)?,
            Op::T,
            MatRef::new(values, pairs, naux, naux)?,
            MatMut::new(&mut image, kept, pairs, pairs)?,
        )?;
        b.par_chunks_mut(stride)
            .zip(image.par_chunks(pairs))
            .for_each(|(slab, fitted)| {
                for (&(mu, nu), &value) in rows.iter().zip(fitted) {
                    let (first, mirror) = place(mu, nu);
                    slab[first] = value;
                    if let Some(mirror) = mirror {
                        // B^P_μν = B^P_νμ: the product distribution does not
                        // care which function is written first.
                        slab[mirror] = value;
                    }
                }
            });
        Ok(())
    })?;
    ctx.check_cancelled()?;
    Ok((kept, naux, b, inverse_root))
}

/// Run `sink` over the three-centre integrals a slab at a time: the
/// basis-function pairs `(μ, ν)`, `μ ≥ ν`, of the slab, and their integrals
/// `pairs × naux` with the auxiliary index fastest. Every pair of the basis is
/// handed over exactly once, in a fixed order. A slab is whole tasks of the
/// plan up to `slab_doubles` integrals, and at least one task.
fn for_each_slab(
    ctx: &Ctx,
    plan: &Plan<'_>,
    naux: usize,
    slab_doubles: usize,
    mut sink: impl FnMut(&[(usize, usize)], &[f64]) -> Result<()>,
) -> Result<Neglected> {
    let mut neglected = Neglected::default();
    let mut values: Vec<f64> = Vec::new();
    let mut task = 0;
    while task < plan.tasks() {
        ctx.check_cancelled()?;
        // Whole tasks up to the slab target; at least one.
        let start = task;
        let mut rows: Vec<(usize, usize)> = Vec::new();
        let mut lengths: Vec<usize> = Vec::new();
        while task < plan.tasks() {
            let next = plan.rows(task);
            if !rows.is_empty() && (rows.len() + next.len()) * naux > slab_doubles {
                break;
            }
            lengths.push(next.len());
            rows.extend(next);
            task += 1;
        }
        values.clear();
        values.resize(rows.len() * naux, 0.0);
        // One disjoint piece of the slab per task, so each task owns its rows.
        let mut pieces: Vec<&mut [f64]> = Vec::with_capacity(lengths.len());
        let mut rest: &mut [f64] = &mut values;
        for &length in &lengths {
            let (piece, tail) = rest.split_at_mut(length * naux);
            pieces.push(piece);
            rest = tail;
        }
        let counts = pieces
            .into_par_iter()
            .enumerate()
            .map_init(Scratch::new, |scratch, (offset, piece)| {
                ctx.check_cancelled()?;
                Ok(plan.evaluate(start + offset, piece, scratch))
            })
            .collect::<Result<Vec<Neglected>>>()?;
        for count in counts {
            neglected.blocks += count.blocks;
            neglected.of += count.of;
        }
        sink(&rows, &values)?;
    }
    Ok(neglected)
}

/// The raw ingredients of a fit, for a consumer that fits locally.
///
/// [`fit`] absorbs `J^{-1/2}` of the whole metric into the three-centre
/// integrals. A local fit — the integrals of one region of a molecule fitted
/// over the auxiliary functions of that region alone — inverts a principal
/// submatrix of the metric instead, so it needs the integrals before the
/// absorption, the metric itself, and where each auxiliary function sits.
/// Fitting over every auxiliary function with [`inverse_root`] reproduces
/// [`fit`]'s factors.
#[derive(Debug, Clone)]
pub struct ThreeCentre {
    /// Orbital basis functions.
    pub nbf: usize,
    /// Auxiliary functions, all of them.
    pub naux: usize,
    /// `(μν|P)`, `nbf² × naux` with `P` fastest: `[(μ·nbf + ν)·naux + P]`.
    pub three: Vec<f64>,
    /// The metric `(P|Q)`, `naux × naux`.
    pub metric: Matrix<f64>,
    /// For each auxiliary function, the index of the atom its shell sits on.
    pub auxiliary_atoms: Vec<usize>,
}

/// The three-centre integrals, the metric and the auxiliary atoms, without
/// fitting: what [`fit`] computes before it absorbs `J^{-1/2}`.
///
/// # Errors
/// As [`fit`]: [`QError::Numeric`] if either basis has no functions,
/// [`QError::Unsupported`] for a shell above the native kernel's ceiling, and
/// allocation and cancellation failures.
pub fn three_centre(ctx: &Ctx, basis: &BasisSet, auxiliary: &BasisSet) -> Result<ThreeCentre> {
    let ctx = ctx.child("ints/df/three-centre");
    let nbf = basis.n_functions();
    let naux = auxiliary.n_functions();
    if nbf == 0 || naux == 0 {
        return Err(QError::Numeric {
            operation: "df::three_centre".into(),
            message: format!(
                "the orbital basis has {nbf} and the auxiliary basis {naux} functions; both \
                 need at least one"
            ),
        });
    }
    check_ceiling(basis, "orbital")?;
    check_ceiling(auxiliary, "auxiliary")?;
    let aux_offsets = auxiliary.shell_offsets();
    let metric = metric_matrix(&ctx, auxiliary, &aux_offsets)?;
    let plan = Plan::new(&ctx, basis, auxiliary, &diagonal(&metric), PAIR_NEGLECT)?;
    check_budget(&ctx, nbf * nbf * naux + slab_doubles(nbf, naux))?;
    let mut three = vec![0.0; nbf * nbf * naux];
    for_each_slab(&ctx, &plan, naux, SLAB_DOUBLES, |rows, values| {
        for (&(mu, nu), row) in rows.iter().zip(values.chunks_exact(naux)) {
            three[(mu * nbf + nu) * naux..(mu * nbf + nu + 1) * naux].copy_from_slice(row);
            // (μν|P) = (νμ|P): the product distribution does not care
            // which function is written first.
            three[(nu * nbf + mu) * naux..(nu * nbf + mu + 1) * naux].copy_from_slice(row);
        }
        Ok(())
    })?;
    let mut auxiliary_atoms = Vec::with_capacity(naux);
    for shell in &auxiliary.shells {
        auxiliary_atoms.extend(std::iter::repeat_n(shell.atom, shell.size()));
    }
    Ok(ThreeCentre {
        nbf,
        naux,
        three,
        metric,
        auxiliary_atoms,
    })
}

/// `J^{-1/2}` of a metric, or of a principal submatrix of one, with the
/// eigen-directions at or below [`METRIC_THRESHOLD`] times its largest
/// diagonal element dropped: the inverse root [`fit`] absorbs, `n × kept`.
///
/// # Errors
/// Propagates the eigensolver's failures and cancellation.
pub fn inverse_root(ctx: &Ctx, metric: &Matrix<f64>) -> Result<Matrix<f64>> {
    linalg::sqrt_inv_sym(ctx, metric, METRIC_THRESHOLD * largest(metric))
}

/// The native kernel's angular-momentum ceiling, with the refusal saying which
/// of the two bases carries the shell above it.
///
/// The check and its limit are the kernel's own; only the role is added, since
/// a fit is handed two bases and the caller needs to know which to change.
pub(crate) fn check_ceiling(basis: &BasisSet, role: &str) -> Result<()> {
    check_angular_momentum(basis).map_err(|error| match error {
        QError::Unsupported { what, hint } => QError::Unsupported {
            what: format!("{what} in the {role} basis"),
            hint,
        },
        other => other,
    })
}

/// Ask the memory budget for `doubles` more, above the reporting threshold.
pub(crate) fn check_budget(ctx: &Ctx, doubles: usize) -> Result<()> {
    let bytes = (doubles * size_of::<f64>()) as u64;
    if bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
        ctx.memory().check(bytes)?;
    }
    Ok(())
}

/// Every unique shell pair `(i, j)` with `j ≤ i`, in order.
fn unique_pairs(count: usize) -> Vec<(usize, usize)> {
    (0..count)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .collect()
}

/// The metric `(P|Q)`.
///
/// One task per unique shell pair — each block a pure function of its two
/// shells — scattered afterwards in pair order, so the matrix is the same
/// whatever the schedule.
pub(crate) fn metric_matrix(
    ctx: &Ctx,
    auxiliary: &BasisSet,
    aux_offsets: &[usize],
) -> Result<Matrix<f64>> {
    ctx.check_cancelled()?;
    let naux = auxiliary.n_functions();
    let pairs = unique_pairs(auxiliary.shells.len());
    let blocks: Vec<Vec<f64>> = pairs
        .par_iter()
        .map(|&(i, j)| {
            ctx.check_cancelled()?;
            Ok(two_centre_block(&auxiliary.shells[i], &auxiliary.shells[j]))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut metric = Matrix::zeros(naux, naux);
    for (&(i, j), block) in pairs.iter().zip(&blocks) {
        let (sp, sq) = (&auxiliary.shells[i], &auxiliary.shells[j]);
        for a in 0..sp.size() {
            for b in 0..sq.size() {
                let value = block[a * sq.size() + b];
                metric.set(aux_offsets[i] + a, aux_offsets[j] + b, value);
                metric.set(aux_offsets[j] + b, aux_offsets[i] + a, value);
            }
        }
    }
    Ok(metric)
}

/// The metric's diagonal `(P|P)`.
pub(crate) fn diagonal(metric: &Matrix<f64>) -> Vec<f64> {
    (0..metric.rows()).map(|i| metric.get(i, i)).collect()
}

/// Largest diagonal element, as the scale the metric threshold is relative to.
fn largest(metric: &Matrix<f64>) -> f64 {
    (0..metric.rows())
        .map(|i| metric.get(i, i))
        .fold(0.0_f64, f64::max)
        .max(f64::MIN_POSITIVE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Derivative, IntegralEngine, MdEngine, Screening};
    use qemicore_mol::{Atom, Molecule, Point};

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water")
    }

    /// The raw integrals fitted with [`inverse_root`] over every auxiliary
    /// function are [`fit`]'s factors, bitwise: the same products summed in
    /// the same order.
    #[test]
    fn the_raw_ingredients_fitted_over_everything_are_the_fit() {
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let ctx = Ctx::new();
        let fitted = fit(&ctx, &basis, &auxiliary).expect("fit");
        let raw = three_centre(&ctx, &basis, &auxiliary).expect("three-centre");
        assert_eq!(raw.auxiliary_atoms.len(), raw.naux);
        assert_eq!(raw.naux, fitted.naux_offered);
        let root = inverse_root(&ctx, &raw.metric).expect("root");
        assert_eq!(root.cols(), fitted.naux);
        let n2 = raw.nbf * raw.nbf;
        for q in 0..fitted.naux {
            let column = root.column(q);
            for pair in 0..n2 {
                let mut acc = 0.0_f64;
                for (value, weight) in raw.three[pair * raw.naux..(pair + 1) * raw.naux]
                    .iter()
                    .zip(column)
                {
                    acc = weight.mul_add(*value, acc);
                }
                assert_eq!(acc.to_bits(), fitted.b[q * n2 + pair].to_bits());
            }
        }
    }

    /// **The streamed fit is the reference integrals times the inverse root.**
    ///
    /// The route this replaced: every `(ij|P)` block from the four-centre
    /// contraction (`three_centre_block`), assembled whole, then multiplied by
    /// `J^{-1/2}`. The tensor agrees with it to rounding on generally
    /// contracted spherical shells, and is symmetric in `μν` to the bit.
    #[test]
    fn the_fit_is_the_reference_integrals_times_the_inverse_root() {
        use crate::backend::native::mcmurchie_davidson::three_centre_block;

        let mol = water();
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let ctx = Ctx::new();
        let fitted = fit(&ctx, &basis, &auxiliary).expect("fit");
        let (n, naux) = (basis.n_functions(), auxiliary.n_functions());
        let (offsets, aux_offsets) = (basis.shell_offsets(), auxiliary.shell_offsets());
        let metric = metric_matrix(&ctx, &auxiliary, &aux_offsets).expect("metric");
        let root = inverse_root(&ctx, &metric).expect("root");
        assert_eq!(root.cols(), fitted.naux);

        let mut three = vec![0.0; n * n * naux];
        for (i, si) in basis.shells.iter().enumerate() {
            for (j, sj) in basis.shells.iter().enumerate() {
                for (k, sp) in auxiliary.shells.iter().enumerate() {
                    let block = three_centre_block(si, sj, sp);
                    for a in 0..si.size() {
                        for b in 0..sj.size() {
                            for c in 0..sp.size() {
                                three[((offsets[i] + a) * n + offsets[j] + b) * naux
                                    + aux_offsets[k]
                                    + c] = block[(a * sj.size() + b) * sp.size() + c];
                            }
                        }
                    }
                }
            }
        }
        let (mut worst, mut scale) = (0.0_f64, 0.0_f64);
        for q in 0..fitted.naux {
            let column = root.column(q);
            for pair in 0..n * n {
                let mut acc = 0.0;
                for (value, weight) in three[pair * naux..(pair + 1) * naux].iter().zip(column) {
                    acc += value * weight;
                }
                let got = fitted.b[q * n * n + pair];
                worst = worst.max((got - acc).abs());
                scale = scale.max(acc.abs());
            }
            for mu in 0..n {
                for nu in 0..mu {
                    assert_eq!(
                        fitted.b[q * n * n + mu * n + nu].to_bits(),
                        fitted.b[q * n * n + nu * n + mu].to_bits()
                    );
                }
            }
        }
        assert!(scale > 0.1, "trivial fixture");
        assert!(
            worst < 1e-11,
            "the fit differs from the old route by {worst:.3e}"
        );
    }

    /// **The slab length reaches no number.** The integrals handed over a few
    /// pairs at a time are the integrals handed over whole, pair for pair and
    /// bit for bit, and every function pair arrives exactly once.
    #[test]
    fn the_slab_length_changes_no_bit() {
        let mol = water();
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let ctx = Ctx::new();
        let naux = auxiliary.n_functions();
        let plan = Plan::new(&ctx, &basis, &auxiliary, &vec![1.0; naux], 0.0).expect("plan");
        let collect = |slab_doubles: usize| {
            let mut slabs = 0;
            let mut seen: Vec<((usize, usize), Vec<u64>)> = Vec::new();
            for_each_slab(&ctx, &plan, naux, slab_doubles, |rows, values| {
                slabs += 1;
                for (&pair, row) in rows.iter().zip(values.chunks_exact(naux)) {
                    seen.push((pair, row.iter().map(|v| v.to_bits()).collect()));
                }
                Ok(())
            })
            .expect("slabs");
            (slabs, seen)
        };
        let (one, whole) = collect(usize::MAX);
        let (many, pieces) = collect(7 * naux);
        assert_eq!(one, 1);
        assert!(many > 10, "only {many} slabs");
        assert_eq!(whole.len(), pair_count(basis.n_functions()));
        assert!(whole == pieces, "the slab length changed the integrals");
        let mut pairs: Vec<(usize, usize)> = whole.iter().map(|(pair, _)| *pair).collect();
        pairs.sort_unstable();
        pairs.dedup();
        assert_eq!(pairs.len(), whole.len(), "a function pair arrived twice");
    }

    /// **Triangular pair storage round-trips to the bit**: the packed fit
    /// unpacked is the square fit, the square fit packed is the packed fit,
    /// and both give the same fitted integrals, on one thread and on many.
    #[test]
    fn packed_storage_round_trips_to_the_bit() {
        let mol = water();
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let ctx = Ctx::new();
        let square = fit(&ctx, &basis, &auxiliary).expect("fit");
        let packed = fit_packed(&ctx, &basis, &auxiliary).expect("packed fit");
        let n = basis.n_functions();
        assert_eq!(
            (packed.nbf, packed.naux, packed.naux_offered),
            (square.nbf, square.naux, square.naux_offered)
        );
        assert_eq!(packed.b.len(), packed.naux * pair_count(n));
        assert_eq!(pair_index(3, 2), 8);
        let same = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        };
        assert!(same(&packed.unpack(&ctx).expect("unpack").b, &square.b));
        assert!(same(&square.pack(&ctx).expect("pack").b, &packed.b));
        for (mu, nu, lambda, sigma) in [(0, 0, 0, 0), (5, 2, 7, 7), (2, 5, 23, 11), (23, 23, 1, 0)]
        {
            assert_eq!(
                packed.integral(mu, nu, lambda, sigma).to_bits(),
                square.integral(mu, nu, lambda, sigma).to_bits()
            );
        }
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool")
            .install(|| fit_packed(&Ctx::new(), &basis, &auxiliary).expect("packed fit"));
        assert!(same(&one.b, &packed.b), "thread count changed the bits");

        // Storage of the wrong length is refused by both conversions.
        let mut short = packed.clone();
        short.b.pop();
        assert_eq!(short.unpack(&ctx).expect_err("short").code(), "NUMERIC");
        let mut long = square.clone();
        long.b.push(0.0);
        assert_eq!(long.pack(&ctx).expect_err("long").code(), "NUMERIC");
    }

    /// The peak the fit quotes is the tensor plus bounded scratch: for the
    /// benchmark's 200 functions over 974 auxiliary ones, 312 MB of tensor
    /// and 47 MB of slabs and metric copies, where the tensor, the unfitted
    /// integrals and their per-pair blocks together were 779 MB.
    #[test]
    fn the_quoted_peak_is_the_tensor_and_bounded_scratch() {
        let tensor = 974 * 200 * 200 * 8_u64;
        let scratch = (2 * SLAB_DOUBLES as u64 + 4 * 974 * 974) * 8;
        assert_eq!(fit_peak_bytes(200, 974), tensor + scratch);
        assert_eq!(scratch, 47_134_848);
        assert_eq!(
            fit_packed_peak_bytes(200, 974),
            974 * pair_count(200) as u64 * 8 + scratch
        );
        // The old transient, 2.5 tensors, against the new peak.
        assert_eq!(tensor * 5 / 2, 779_200_000);
        assert!(fit_peak_bytes(200, 974) < 360_000_000);
        // A small fit is charged for the slabs it has, not for the target:
        // 24 functions over 84 are 300 pairs, 25,200 doubles a slab.
        assert_eq!(
            fit_peak_bytes(24, 84),
            (84 * 576 + 2 * 25_200 + 4 * 84 * 84) * 8
        );
    }

    /// **A small fit runs under a small budget.** Water in cc-pVDZ over
    /// def2-universal-JKFIT asks for its tensor and two slabs of its own
    /// size, so it is admitted by a budget a megabyte above the tensor and
    /// refused by one below it.
    #[test]
    fn a_small_fit_is_admitted_by_a_budget_just_above_its_tensor() {
        use qemicore_common::ctx::MemoryBudget;

        let mol = water();
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let auxiliary = BasisSet::build("def2-universal-jkfit", &mol).expect("auxiliary");
        let (n, naux) = (basis.n_functions(), auxiliary.n_functions());
        let asked = ((naux * n * n + 2 * slab_doubles(n, naux)) * 8) as u64;
        assert!(
            asked >= MemoryBudget::THRESHOLD,
            "below the accounting floor"
        );
        assert!(asked < (naux * n * n * 8) as u64 * 3, "slabs dominate");
        let admitted = Ctx::new().with_memory_limit(asked);
        fit(&admitted, &basis, &auxiliary).expect("admitted");
        let refused = Ctx::new().with_memory_limit(asked - 1);
        let err = fit(&refused, &basis, &auxiliary).expect_err("refused");
        assert_eq!(err.code(), "MEM_EXCEEDED");
    }

    /// **The fit reproduces the exact integrals, to the accuracy the auxiliary
    /// basis was designed for.**
    ///
    /// This is the whole claim, and it is the test that the three- and
    /// two-centre kernels are *right* rather than merely self-consistent: the
    /// exact integrals come from the four-centre path, which the golden energies
    /// validate, and the fitted ones come from kernels that share only the
    /// Hermite recursion with it. Agreement means the degenerate-partner
    /// construction produces the integrals it claims to.
    ///
    /// The tolerance is what an RI basis promises, not what an exact
    /// factorization would: cc-pVDZ-RIFIT is fitted for correlation energies and
    /// reproduces individual integrals to the milli-Hartree, which is why the
    /// error term for DF cannot be a bound even in the conditional sense
    /// Cholesky's is.
    #[test]
    fn the_fit_reproduces_the_exact_integrals() {
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let ctx = Ctx::new();
        let nbf = basis.n_functions();

        let exact = MdEngine::new()
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("eri");
        let fitted = fit(&ctx, &basis, &auxiliary).expect("fit");
        assert!(
            fitted.naux > nbf,
            "the auxiliary basis must be larger than the orbital one"
        );

        let mut worst = 0.0_f64;
        for mu in 0..nbf {
            for nu in 0..nbf {
                for lambda in 0..nbf {
                    for sigma in 0..nbf {
                        let want = exact[((mu * nbf + nu) * nbf + lambda) * nbf + sigma];
                        let got = fitted.integral(mu, nu, lambda, sigma);
                        worst = worst.max((got - want).abs());
                    }
                }
            }
        }
        // 5e-3, against a measured 5.1e-4. Loose enough that the auxiliary
        // set's own fitting quality is not on trial here, tight enough that a
        // wrong kernel — which would be wrong by tens of percent, not by a
        // fitting residual — cannot pass. See the module docs for why the same
        // auxiliary set fits cc-pVDZ an order of magnitude worse, and why that
        // is the set behaving as designed.
        assert!(
            worst < 5e-3,
            "worst fitted integral is off by {worst:.3e}; the kernels or the \
             metric inversion are wrong, not the auxiliary basis"
        );
        // ...and the fit is a genuine approximation rather than an accident of
        // everything being tiny.
        let scale = exact.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(
            scale > 0.1,
            "the integrals themselves are too small to test against"
        );
    }

    /// **The tensor is bitwise the same on one thread and on many.**
    ///
    /// Every stage of the fit splits over shell pairs or auxiliary functions
    /// with a fixed reduction order inside each task; this pins that claim.
    #[test]
    fn the_fit_does_not_depend_on_the_thread_count() {
        let mol = water();
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let build = || fit(&Ctx::new(), &basis, &auxiliary).expect("fit");
        let many = build();
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool")
            .install(build);
        assert_eq!((many.naux, many.naux_offered), (one.naux, one.naux_offered));
        assert!(
            many.b
                .iter()
                .zip(&one.b)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "thread count changed the bits"
        );
    }

    /// The fitted integrals keep the permutational symmetry of the exact ones.
    ///
    /// `(μν|λσ) = (νμ|λσ) = (λσ|μν)`. The symmetric `B^P B^P` form gives the
    /// bra-ket exchange for free, so what this really checks is that the
    /// `μ↔ν` fill of the three-centre tensor is right — an easy place to write
    /// one triangle and forget the other.
    #[test]
    fn the_fit_keeps_the_integral_symmetries() {
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let fitted = fit(&Ctx::new(), &basis, &auxiliary).expect("fit");
        let n = basis.n_functions();

        for mu in 0..n {
            for nu in 0..n {
                for lambda in 0..n {
                    for sigma in 0..n {
                        let base = fitted.integral(mu, nu, lambda, sigma);
                        for (a, b, c, d) in [
                            (nu, mu, lambda, sigma),
                            (mu, nu, sigma, lambda),
                            (lambda, sigma, mu, nu),
                        ] {
                            let other = fitted.integral(a, b, c, d);
                            assert!(
                                (base - other).abs() < 1e-12,
                                "({mu}{nu}|{lambda}{sigma}) = {base} but \
                                 ({a}{b}|{c}{d}) = {other}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// A metric with near-null directions loses them, and says how many.
    ///
    /// Reported rather than silently absorbed: the difference between the
    /// auxiliary functions a basis offers and the ones that survive the metric
    /// is a real property of the pairing, and a fit that quietly used fewer
    /// functions than requested would be an unexplained loss of accuracy.
    #[test]
    fn near_null_metric_directions_are_discarded_and_counted() {
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let fitted = fit(&Ctx::new(), &basis, &auxiliary).expect("fit");
        assert_eq!(fitted.naux_offered, auxiliary.n_functions());
        assert!(fitted.naux <= fitted.naux_offered);
        assert!(fitted.compression() > 1.0 || fitted.naux >= fitted.nbf * fitted.nbf);
    }

    fn empty() -> BasisSet {
        BasisSet {
            shells: Vec::new(),
            name: "empty".to_string(),
        }
    }

    /// An orbital basis without functions is refused, not fitted.
    ///
    /// There are no products to expand, and the fitted tensor's slab per
    /// retained direction would be zero doubles long — which the thread pool's
    /// chunking answers with a panic rather than an error.
    #[test]
    fn an_empty_orbital_basis_is_refused() {
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &water()).expect("auxiliary");
        let err = fit(&Ctx::new(), &empty(), &auxiliary).expect_err("refused");
        assert_eq!(err.code(), "NUMERIC");
        assert!(
            err.to_string().contains("orbital basis has no functions"),
            "{err}"
        );
    }

    /// An auxiliary basis without functions has no metric to invert.
    #[test]
    fn an_empty_auxiliary_basis_is_refused() {
        let basis = BasisSet::build("STO-3G", &water()).expect("basis");
        let err = fit(&Ctx::new(), &basis, &empty()).expect_err("refused");
        assert_eq!(err.code(), "NUMERIC");
        assert!(
            err.to_string().contains("auxiliary basis has no functions"),
            "{err}"
        );
    }

    /// A shell above the native kernel's ceiling is refused in the orbital
    /// basis, before any integral is asked of it, and the refusal says which
    /// basis carries it.
    #[test]
    fn a_shell_above_the_ceiling_is_refused_in_the_orbital_basis() {
        use crate::backend::native::mcmurchie_davidson::MAX_ANGULAR_MOMENTUM;

        let mol = water();
        let mut basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        basis.shells[0].l = MAX_ANGULAR_MOMENTUM + 1;
        let err = fit(&Ctx::new(), &basis, &auxiliary).expect_err("refused");
        assert_eq!(err.code(), "UNSUPPORTED");
        assert!(err.to_string().contains("orbital basis"), "{err}");
    }

    /// ...and in the auxiliary basis, which is where a high shell is likelier:
    /// fitting sets reach further in angular momentum than the orbital sets
    /// they are paired with.
    #[test]
    fn a_shell_above_the_ceiling_is_refused_in_the_auxiliary_basis() {
        use crate::backend::native::mcmurchie_davidson::MAX_ANGULAR_MOMENTUM;

        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let mut auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let last = auxiliary.shells.len() - 1;
        auxiliary.shells[last].l = MAX_ANGULAR_MOMENTUM + 1;
        let err = fit(&Ctx::new(), &basis, &auxiliary).expect_err("refused");
        assert_eq!(err.code(), "UNSUPPORTED");
        assert!(err.to_string().contains("auxiliary basis"), "{err}");
    }
}
