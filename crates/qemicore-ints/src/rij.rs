//! Density-fitted Coulomb and exchange builds — RI-J and RI-K.
//!
//! Given the fitted three-index tensor `B^P_μν` of [`crate::df::Fitted`], the
//! four-index integral is `(μν|λσ) ≈ Σ_P B^P_μν B^P_λσ`, and every Fock build
//! becomes a chain of contractions over the auxiliary index `P` instead of a
//! sweep over `n⁴` integrals. The dense builders in [`crate::two_electron`]
//! stay the reference; these are the same matrices from the fitted Hamiltonian,
//! and [`crate::repulsion::Repulsion`] chooses between the two.
//!
//! # The three contractions
//!
//! * **Coulomb.** `γ_P = Σ_λσ B^P_λσ P_λσ`, then `J_μν = Σ_P B^P_μν γ_P`. Two
//!   passes over the tensor, `O(naux · n²)` each — the cheapest Fock build
//!   there is, which is why RI-J is the default in every production DFT code.
//! * **Exchange of a symmetric density.** Write `P = Σ_k p_k u_k u_kᵀ`, form
//!   `X^P_μk = Σ_ν B^P_μν u_νk √|p_k|`, and then
//!   `K_μν = Σ_P Σ_k sign(p_k) X^P_μk X^P_νk`. The cost is `O(naux · n² · m)`
//!   with `m` the rank of the density: the occupied count for an SCF density,
//!   so exchange costs `nocc/n` of what the general form below would. The
//!   signed form is what lets the same kernel serve the Newton step's
//!   response densities, which are symmetric but indefinite.
//! * **Exchange of a general density.** `K = Σ_P B^P D (B^P)ᵀ` directly,
//!   `O(naux · n³)`. Only the complex and spin-flip stability Hessians ask
//!   for this (their response densities are antisymmetric or non-symmetric),
//!   and they ask a handful of times per job; the SCF iteration never does.
//!
//! The eigendecomposition in the symmetric path is `O(n³)` on one thread, and
//! a driver that already holds the occupied orbitals does not need it: its
//! density *is* their outer product, and [`exchange_from_orbitals`] takes the
//! factor directly. The SCF drivers do so from their second iteration on; the
//! eigen-path remains for densities that come from nowhere in particular — the
//! initial guess, and the Newton step's response densities.
//!
//! # Slabs of the auxiliary index
//!
//! The exchange of a symmetric density never holds `X` whole. It walks the
//! auxiliary index in slabs ([`exchange_slab`] functions at a time): one
//! product forms the slab's `X^P = B^P L`, one product per `P` forms the
//! lower triangle of `Σ_k s_k X^P_μk X^P_νk`, and the terms are added into
//! `K` in ascending `P`. The scratch is the slab's `X` and its terms,
//! bounded by constants and not by `naux` ([`exchange_scratch_bytes`]).
//!
//! # Triangular pair storage
//!
//! `B^P_μν = B^P_νμ`, so [`crate::df::PackedFitted`] keeps the `μ ≥ ν` half.
//! [`coulomb_packed`], [`exchange_symmetric_packed`],
//! [`exchange_from_orbitals_packed`] and [`exchange_general_packed`] contract
//! it, each to the square builder's matrix bit for bit: the Coulomb build
//! sums `γ` in the square order and reads half the memory for `J`, and the
//! exchange builds unpack one slab at a time into scratch and are then the
//! square arithmetic. It is what a fitted SCF holds
//! ([`crate::repulsion::Repulsion::FittedPacked`]).
//!
//! # Without the tensor
//!
//! [`split::SplitRij`] builds the same Coulomb matrix from three-centre
//! integrals contracted as they are evaluated, holding a factor of the
//! metric instead of `B`. It is an opt-in route beside [`coulomb`], slower
//! per build and far smaller; no driver selects it by default, and the job
//! layer does for `engine.coulomb = "split"`.
//!
//! # Determinism
//!
//! Every reduction runs in a fixed order — the auxiliary index ascends, the
//! eigen-index ascends, the basis indices ascend — and every parallel split is
//! over the auxiliary index (each task writes its own `P` slice), over rows of
//! the result (each task owns its row), or over the fixed output tiles of
//! [`qemicore_tensor::gemm::gemm_par`]. No slot has two writers, and the
//! exchange build's sum over `P` is serial, so the result is a function of the
//! inputs and not of the thread count. The slab length is a
//! function of the basis size alone and decides only which terms are formed
//! together, never the order they are added in.

use rayon::prelude::*;

use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op, Order};
use qemicore_tensor::linalg;

use crate::df::{Fitted, PackedFitted, pair_count, pair_index, unpack_slab};

pub mod split;
pub mod tasks;

/// Eigenvalues of a density below this fraction of its largest are dropped from
/// the exchange build.
///
/// Dropping `p_k` changes `K` by `p_k · (B u_k)(B u_k)ᵀ`, whose scale is `p_k`
/// times an exchange-like integral of a normalized vector — order `p_k`. At
/// `1e-12` of a density whose entries are order one, that is below the noise
/// the SCF's own convergence leaves in the energy, and it is what turns a
/// converged closed-shell density of rank `nocc` from an `n³` contraction into
/// an `n² · nocc` one.
pub const RANK_THRESHOLD: f64 = 1e-12;

/// Elements of `J` one task of the Coulomb builds owns (rounded to whole rows
/// on square storage): the stretch of each slab a task reads at a time.
const COULOMB_RUN_DOUBLES: usize = 4096;

/// Doubles of exchange terms (`nbf²` each) formed together before they are
/// added, in order, into `K`: a memory bound on the slab, not part of the
/// arithmetic.
const EXCHANGE_TERM_DOUBLES: usize = 1 << 20;

/// Most auxiliary functions in one exchange slab.
const EXCHANGE_SLAB_MAX: usize = 32;

/// Rows of an exchange term formed by one product: row block `r0..r1` is
/// computed against columns `0..r1`, so only the lower triangle (and the part
/// of the upper one inside the diagonal blocks) is ever multiplied out.
const EXCHANGE_ROW_BLOCK: usize = 48;

/// Auxiliary functions per slab of the symmetric exchange build for `nbf`
/// basis functions: as many terms as fit `EXCHANGE_TERM_DOUBLES`, at least
/// one and at most `EXCHANGE_SLAB_MAX`. A function of the basis size alone.
#[must_use]
pub fn exchange_slab(nbf: usize) -> usize {
    (EXCHANGE_TERM_DOUBLES / (nbf * nbf).max(1)).clamp(1, EXCHANGE_SLAB_MAX)
}

/// Scratch bytes of one symmetric exchange build beyond the tensor and the
/// result: the slab's `X` (twice when a direction carries a negative sign),
/// its terms, the running sum, and the unpacked slab when the tensor is in
/// triangular pair storage.
#[must_use]
pub fn exchange_scratch_bytes(nbf: usize, rank: usize, packed: bool) -> u64 {
    let (n, m, slab) = (nbf as u64, rank as u64, exchange_slab(nbf) as u64);
    let square = n.saturating_mul(n);
    let x = slab.saturating_mul(n).saturating_mul(m);
    x.saturating_mul(2)
        .saturating_add(slab.saturating_mul(square))
        .saturating_add(square)
        .saturating_add(if packed {
            slab.saturating_mul(square)
        } else {
            0
        })
        .saturating_mul(size_of::<f64>() as u64)
}

/// Row-major copy of a matrix, so the inner loops index contiguous memory.
fn row_major(m: &Matrix<f64>) -> Vec<f64> {
    let n = m.rows();
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = m.get(i, j);
        }
    }
    out
}

/// A matrix from row-major rows, each row produced by one task.
fn from_rows(rows: &[Vec<f64>], n: usize) -> Matrix<f64> {
    let mut out = Matrix::zeros(n, n);
    for (mu, row) in rows.iter().enumerate() {
        for (nu, value) in row.iter().enumerate() {
            out.set(mu, nu, *value);
        }
    }
    out
}

/// A fitted tensor these contractions can index: at least one basis function,
/// and `naux × nbf²` entries.
///
/// [`crate::df::fit`] returns nothing else, but [`Fitted`] is a plain struct
/// with public fields. With no functions the per-direction slabs the exchange
/// builds chunk their intermediates by are zero doubles long, which the thread
/// pool answers with a panic; with storage of another length the slabs are
/// read out of bounds, or from the wrong place. Every entry point refuses
/// both, the Coulomb build included, so the four agree on what a usable
/// tensor is.
///
/// This is the refusal a direct call, or one of the inherent
/// [`crate::Repulsion`] builders, reports. Through the `TwoElectron` trait of
/// `qemicore_tensor::mean_field` neither case arrives here: that boundary
/// tests the same product first and reports a wrong length as
/// [`QError::InvalidInput`] on `basis.two_electron`, and it refuses a zero
/// dimension, on `basis.operator`, when it sizes the matrices it returns. One
/// malformed tensor therefore has two error codes, by route.
fn require_tensor(fitted: &Fitted, operation: &str) -> Result<()> {
    if fitted.nbf == 0 {
        return Err(QError::Numeric {
            operation: operation.to_string(),
            message: "the fitted tensor has no basis functions".into(),
        });
    }
    let expected = fitted
        .nbf
        .checked_mul(fitted.nbf)
        .and_then(|stride| stride.checked_mul(fitted.naux));
    if expected != Some(fitted.b.len()) {
        return Err(QError::Numeric {
            operation: operation.to_string(),
            message: format!(
                "the fitted tensor holds {} entries, not naux × nbf² for {} retained \
                 directions and {} basis functions",
                fitted.b.len(),
                fitted.naux,
                fitted.nbf
            ),
        });
    }
    Ok(())
}

fn require_shape(fitted: &Fitted, density: &Matrix<f64>, operation: &str) -> Result<()> {
    require_tensor(fitted, operation)?;
    if density.rows() != fitted.nbf || density.cols() != fitted.nbf {
        return Err(QError::Numeric {
            operation: operation.to_string(),
            message: format!(
                "the density is {}×{} but the fitted tensor has {} basis functions",
                density.rows(),
                density.cols(),
                fitted.nbf
            ),
        });
    }
    Ok(())
}

fn check_budget(ctx: &Ctx, doubles: usize) -> Result<()> {
    let bytes = (doubles * size_of::<f64>()) as u64;
    if bytes >= MemoryBudget::THRESHOLD {
        ctx.memory().check(bytes)?;
    }
    Ok(())
}

/// The Coulomb matrix `J_μν = Σ_P B^P_μν γ_P` with `γ_P = Σ_λσ B^P_λσ P_λσ`.
///
/// The density is read as given: `J` of a non-symmetric density is well
/// defined (only the symmetric part contributes), so no symmetry check is made
/// here — the callers that need one make it before choosing a builder.
///
/// # Errors
/// Returns [`QError::Numeric`] on a malformed fitted tensor or a shape
/// mismatch, and propagates cancellation.
pub fn coulomb(ctx: &Ctx, density: &Matrix<f64>, fitted: &Fitted) -> Result<Matrix<f64>> {
    require_shape(fitted, density, "rij::coulomb")?;
    ctx.check_cancelled()?;
    let n = fitted.nbf;
    let stride = n * n;
    let p = row_major(density);

    // γ_P, one task per auxiliary function, collected in P order.
    let gamma: Vec<f64> = (0..fitted.naux)
        .into_par_iter()
        .map(|q| {
            let block = &fitted.b[q * stride..(q + 1) * stride];
            block.iter().zip(&p).map(|(b, d)| b * d).sum::<f64>()
        })
        .collect();

    // J in runs of whole rows, one task per run; P ascends inside each, so
    // every element is the chain `acc + b·γ_P` from `+0.0` whatever the run
    // length. A run reads one contiguous stretch of each slab, which is what
    // keeps this pass at memory speed: a task per row strode `nbf²` doubles
    // between stretches of `nbf`.
    let run = (COULOMB_RUN_DOUBLES / n).max(1) * n;
    let mut flat = vec![0.0; stride];
    flat.par_chunks_mut(run)
        .enumerate()
        .try_for_each(|(chunk, out)| {
            ctx.check_cancelled()?;
            let start = chunk * run;
            for (q, g) in gamma.iter().enumerate() {
                let block = &fitted.b[q * stride + start..q * stride + start + out.len()];
                for (acc, b) in out.iter_mut().zip(block) {
                    *acc += b * g;
                }
            }
            Ok::<(), QError>(())
        })?;
    let mut j = Matrix::zeros(n, n);
    for (mu, row) in flat.chunks_exact(n).enumerate() {
        for (nu, value) in row.iter().enumerate() {
            j.set(mu, nu, *value);
        }
    }
    Ok(j)
}

/// The exchange matrix `K_μν = Σ_λσ (μλ|νσ) P_λσ` of a symmetric density, from
/// its eigendecomposition.
///
/// # Errors
/// Returns [`QError::Numeric`] on a malformed fitted tensor, a shape mismatch
/// or a non-symmetric density, and propagates eigensolver, allocation and
/// cancellation failures.
pub fn exchange_symmetric(
    ctx: &Ctx,
    density: &Matrix<f64>,
    fitted: &Fitted,
) -> Result<Matrix<f64>> {
    require_shape(fitted, density, "rij::exchange_symmetric")?;
    ctx.check_cancelled()?;
    let (factor, sign) = symmetric_factor(ctx, density)?;
    exchange_from_factor(ctx, &factor, &sign, Tensor::square(fitted))
}

/// The signed factor of a symmetric density, `P = Σ_k s_k L_k L_kᵀ`: the
/// row-major `n × m` matrix `L_νk = u_νk √|p_k|` over the eigen-directions
/// that carry weight, and their signs.
pub(crate) fn symmetric_factor(ctx: &Ctx, density: &Matrix<f64>) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = density.rows();
    // P = Σ_k p_k u_k u_kᵀ, keeping the directions that carry weight.
    let (values, vectors) = linalg::eigh(ctx, density)?;
    let largest = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let kept: Vec<usize> = (0..n)
        .filter(|&k| values[k].abs() > RANK_THRESHOLD * largest)
        .collect();
    let m = kept.len();
    // L_νk = u_νk √|p_k|, row-major n × m, and the sign each direction carries.
    let mut factor = vec![0.0; n * m];
    let mut sign = vec![0.0; m];
    for (col, &k) in kept.iter().enumerate() {
        let root = values[k].abs().sqrt();
        sign[col] = values[k].signum();
        let u = vectors.column(k);
        for nu in 0..n {
            factor[nu * m + col] = u[nu] * root;
        }
    }
    Ok((factor, sign))
}

/// The exchange matrix of `P = scale · C_occ C_occᵀ`, straight from the
/// orbitals.
///
/// What [`exchange_symmetric`] recovers by diagonalising the density, an SCF
/// already holds: its density *is* the occupied orbitals' outer product. Given
/// them, the factor is `√scale · C_occ` with every sign positive, and the
/// `O(n³)` eigendecomposition is skipped. The caller asserts that the density
/// it uses elsewhere is that product; nothing here checks it, because the
/// check would cost what the shortcut saves.
///
/// # Errors
/// Returns [`QError::Numeric`] on a malformed fitted tensor or a shape
/// mismatch, and propagates allocation and cancellation failures.
pub fn exchange_from_orbitals(
    ctx: &Ctx,
    coefficients: &Matrix<f64>,
    occupied: usize,
    scale: f64,
    fitted: &Fitted,
) -> Result<Matrix<f64>> {
    require_tensor(fitted, "rij::exchange_from_orbitals")?;
    let n = fitted.nbf;
    if coefficients.rows() != n || occupied > coefficients.cols() {
        return Err(QError::Numeric {
            operation: "rij::exchange_from_orbitals".into(),
            message: format!(
                "{} occupied of {}×{} coefficients against {n} fitted basis functions",
                occupied,
                coefficients.rows(),
                coefficients.cols()
            ),
        });
    }
    ctx.check_cancelled()?;
    let (factor, sign) = orbital_factor(coefficients, occupied, scale);
    exchange_from_factor(ctx, &factor, &sign, Tensor::square(fitted))
}

/// The factor `√scale · C_occ` of `scale · C_occ C_occᵀ`, row-major
/// `n × occupied`, every sign positive.
pub(crate) fn orbital_factor(
    coefficients: &Matrix<f64>,
    occupied: usize,
    scale: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = coefficients.rows();
    let root = scale.sqrt();
    let mut factor = vec![0.0; n * occupied];
    for k in 0..occupied {
        let column = coefficients.column(k);
        for nu in 0..n {
            factor[nu * occupied + k] = column[nu] * root;
        }
    }
    (factor, vec![1.0; occupied])
}

/// The fitted tensor as the exchange build reads it: a slab of `P` at a time,
/// square.
#[derive(Clone, Copy)]
struct Tensor<'a> {
    nbf: usize,
    naux: usize,
    /// Whether `b` is in triangular pair storage.
    packed: bool,
    b: &'a [f64],
}

impl<'a> Tensor<'a> {
    fn square(fitted: &'a Fitted) -> Self {
        Self {
            nbf: fitted.nbf,
            naux: fitted.naux,
            packed: false,
            b: &fitted.b,
        }
    }

    fn packed(fitted: &'a PackedFitted) -> Self {
        Self {
            nbf: fitted.nbf,
            naux: fitted.naux,
            packed: true,
            b: &fitted.b,
        }
    }

    /// The slabs `aux` as `aux.len()·nbf × nbf` row-major: the stored ones, or
    /// `scratch` filled with their unpacked copies.
    fn slabs<'s>(&self, aux: std::ops::Range<usize>, scratch: &'s mut Vec<f64>) -> &'s [f64]
    where
        'a: 's,
    {
        let n = self.nbf;
        if !self.packed {
            return &self.b[aux.start * n * n..aux.end * n * n];
        }
        let pairs = pair_count(n);
        scratch.clear();
        scratch.resize(aux.len() * n * n, 0.0);
        scratch
            .par_chunks_mut(n * n)
            .zip(self.b[aux.start * pairs..aux.end * pairs].par_chunks(pairs))
            .for_each(|(square, packed)| unpack_slab(packed, square, n));
        scratch
    }
}

/// `K_μν = Σ_P Σ_k s_k X^P_μk X^P_νk` with `X^P = B^P L`, for a density
/// `Σ_k s_k L_k L_kᵀ` given as its row-major `n × m` factor and signs.
///
/// The arithmetic of every element, which [`tasks`] reproduces term by term:
///
/// * `X^P_μk` is the chain `b.mul_add(l, acc)` over `ν` ascending from `+0.0`
///   ([`Order::Fused`]);
/// * the term of `P` at `μ ≥ ν` is the chain `(s_k·X^P_μk).mul_add(X^P_νk, acc)`
///   over `k` ascending from `+0.0`;
/// * `K_μν` adds the terms in ascending `P` from `+0.0`, and the upper
///   triangle is the mirror of the lower.
fn exchange_from_factor(
    ctx: &Ctx,
    factor: &[f64],
    sign: &[f64],
    tensor: Tensor<'_>,
) -> Result<Matrix<f64>> {
    exchange_in_slabs(ctx, factor, sign, tensor, exchange_slab(tensor.nbf))
}

/// [`exchange_from_factor`] at a given slab length, which is a memory and
/// scheduling choice and reaches no bit of the result.
fn exchange_in_slabs(
    ctx: &Ctx,
    factor: &[f64],
    sign: &[f64],
    tensor: Tensor<'_>,
    slab: usize,
) -> Result<Matrix<f64>> {
    let (n, naux) = (tensor.nbf, tensor.naux);
    let m = sign.len();
    if m == 0 {
        return Ok(Matrix::zeros(n, n));
    }
    let slab = slab.clamp(1, naux.max(1));
    // A sign of one changes no bit of what it multiplies, so the signed copy
    // of `X` exists only for a density with a negative direction.
    let signed_needed = sign.iter().any(|&s| s.to_bits() != 1.0_f64.to_bits());
    check_budget(
        ctx,
        slab * n * m * (1 + usize::from(signed_needed))
            + slab * n * n * (1 + usize::from(tensor.packed))
            + n * n,
    )?;
    let mut unpacked: Vec<f64> = Vec::new();
    let mut x = vec![0.0; slab * n * m];
    let mut signed = vec![0.0; if signed_needed { slab * n * m } else { 0 }];
    let mut terms = vec![0.0; slab * n * n];
    let mut total = vec![0.0; n * n];
    // One term at a time is a large basis: its products are then split over
    // their own output tiles instead of over the terms of a slab.
    let tiled = slab == 1;

    for start in (0..naux).step_by(slab) {
        ctx.check_cancelled()?;
        let count = slab.min(naux - start);
        // X^P = B^P L for the slab at once: the slabs are `(count·n) × n`
        // row-major, so one product with the `n × m` factor gives `X` as
        // `(count·n) × m`.
        let b = tensor.slabs(start..start + count, &mut unpacked);
        let x = &mut x[..count * n * m];
        gemm::gemm_par(
            Order::Fused,
            Mode::Overwrite,
            Op::N,
            MatRef::new(b, count * n, n, n)?,
            Op::N,
            MatRef::new(factor, n, m, m)?,
            MatMut::new(x, count * n, m, m)?,
        )?;
        let x: &[f64] = x;
        let left: &[f64] = if signed_needed {
            let signed = &mut signed[..count * n * m];
            for (row, source) in signed.chunks_exact_mut(m).zip(x.chunks_exact(m)) {
                for ((value, &raw), &s) in row.iter_mut().zip(source).zip(sign) {
                    *value = raw * s;
                }
            }
            signed
        } else {
            x
        };

        // The term of each P: (X^P S)(X^P)ᵀ on the lower triangle, a row
        // block against the columns up to its own end.
        let term = |q: usize, out: &mut [f64], parallel: bool| -> Result<()> {
            let (lp, xp) = (
                &left[q * n * m..(q + 1) * n * m],
                &x[q * n * m..(q + 1) * n * m],
            );
            for r0 in (0..n).step_by(EXCHANGE_ROW_BLOCK) {
                let r1 = (r0 + EXCHANGE_ROW_BLOCK).min(n);
                let a = MatRef::new(&lp[r0 * m..r1 * m], r1 - r0, m, m)?;
                let b = MatRef::new(&xp[..r1 * m], r1, m, m)?;
                let c = MatMut::new(&mut out[r0 * n..], r1 - r0, r1, n)?;
                if parallel {
                    gemm::gemm_par(Order::Fused, Mode::Overwrite, Op::N, a, Op::T, b, c)?;
                } else {
                    gemm::gemm(Order::Fused, Mode::Overwrite, Op::N, a, Op::T, b, c)?;
                }
            }
            Ok(())
        };
        let terms = &mut terms[..count * n * n];
        if tiled {
            term(0, terms, true)?;
        } else {
            terms
                .par_chunks_mut(n * n)
                .enumerate()
                .try_for_each(|(q, out)| term(q, out, false))?;
        }
        // Added in ascending P, serially: the bits do not depend on the
        // schedule, the slab length or the thread count.
        for out in terms.chunks_exact(n * n) {
            for mu in 0..n {
                for (acc, value) in total[mu * n..=mu * n + mu]
                    .iter_mut()
                    .zip(&out[mu * n..=mu * n + mu])
                {
                    *acc += value;
                }
            }
        }
    }

    let mut k = Matrix::zeros(n, n);
    for mu in 0..n {
        for (nu, value) in total[mu * n..=mu * n + mu].iter().enumerate() {
            k.set(mu, nu, *value);
            k.set(nu, mu, *value);
        }
    }
    Ok(k)
}

/// A packed tensor these contractions can index: at least one basis function
/// and `naux × nbf(nbf+1)/2` entries. The refusals of [`require_tensor`].
fn require_packed(fitted: &PackedFitted, operation: &str) -> Result<()> {
    if fitted.nbf == 0 {
        return Err(QError::Numeric {
            operation: operation.to_string(),
            message: "the fitted tensor has no basis functions".into(),
        });
    }
    let expected = fitted
        .nbf
        .checked_mul(fitted.nbf + 1)
        .map(|twice| twice / 2)
        .and_then(|pairs| pairs.checked_mul(fitted.naux));
    if expected != Some(fitted.b.len()) {
        return Err(QError::Numeric {
            operation: operation.to_string(),
            message: format!(
                "the fitted tensor holds {} entries, not naux × nbf(nbf+1)/2 for {} retained \
                 directions and {} basis functions",
                fitted.b.len(),
                fitted.naux,
                fitted.nbf
            ),
        });
    }
    Ok(())
}

fn require_packed_shape(
    fitted: &PackedFitted,
    density: &Matrix<f64>,
    operation: &str,
) -> Result<()> {
    require_packed(fitted, operation)?;
    if density.rows() != fitted.nbf || density.cols() != fitted.nbf {
        return Err(QError::Numeric {
            operation: operation.to_string(),
            message: format!(
                "the density is {}×{} but the fitted tensor has {} basis functions",
                density.rows(),
                density.cols(),
                fitted.nbf
            ),
        });
    }
    Ok(())
}

/// [`coulomb`] from triangular pair storage, bit for bit.
///
/// `γ_P = Σ_μν B^P_μν P_μν` is summed over the square index in the order the
/// square build sums it, each element read from the `μ ≥ ν` half that holds
/// it, so `γ` is the square build's to the bit; `J_μν = Σ_P B^P_μν γ_P` is
/// then the same chain over `P` on the `μ ≥ ν` half, mirrored. The square
/// build's two triangles are equal to the bit for a tensor whose slabs are
/// symmetric ([`crate::df::fit`] returns nothing else), so the mirror is the
/// square `J`.
///
/// The pass over `J` reads half the memory. The pass over `γ` reads the
/// upper triangle's elements out of the lower one's columns, a stride inside
/// one slab; it is one serial chain of additions per auxiliary function in
/// either storage, and that chain is what it costs.
///
/// # Errors
/// As [`coulomb`].
pub fn coulomb_packed(
    ctx: &Ctx,
    density: &Matrix<f64>,
    fitted: &PackedFitted,
) -> Result<Matrix<f64>> {
    require_packed_shape(fitted, density, "rij::coulomb_packed")?;
    ctx.check_cancelled()?;
    let n = fitted.nbf;
    let pairs = pair_count(n);
    let p = row_major(density);

    // γ_P, one task per auxiliary function, collected in P order: the
    // products `B^P_μν · P_μν` in row-major `μν` order, as `coulomb` adds
    // them. Row `μ` is the stored run `μ0..μμ` and then, for `ν > μ`, the
    // element `νμ` of each later row.
    let gamma: Vec<f64> = fitted
        .b
        .par_chunks(pairs)
        .map(|block| {
            (0..n)
                .flat_map(|mu| {
                    let row = pair_index(mu, 0);
                    let density = &p[mu * n..(mu + 1) * n];
                    let lower = block[row..=row + mu]
                        .iter()
                        .zip(&density[..=mu])
                        .map(|(b, d)| b * d);
                    let upper = (mu + 1..n).map(move |nu| block[pair_index(nu, mu)] * density[nu]);
                    lower.chain(upper)
                })
                .sum::<f64>()
        })
        .collect();

    // J on the pair index, one task per fixed run of pairs; P ascends inside.
    let mut packed = vec![0.0; pairs];
    packed
        .par_chunks_mut(COULOMB_RUN_DOUBLES)
        .enumerate()
        .try_for_each(|(chunk, out)| {
            ctx.check_cancelled()?;
            let start = chunk * COULOMB_RUN_DOUBLES;
            for (q, g) in gamma.iter().enumerate() {
                let block = &fitted.b[q * pairs + start..q * pairs + start + out.len()];
                for (acc, b) in out.iter_mut().zip(block) {
                    *acc += b * g;
                }
            }
            Ok::<(), QError>(())
        })?;
    let mut j = Matrix::zeros(n, n);
    let mut at = 0;
    for mu in 0..n {
        for nu in 0..=mu {
            j.set(mu, nu, packed[at]);
            j.set(nu, mu, packed[at]);
            at += 1;
        }
    }
    Ok(j)
}

/// [`exchange_symmetric`] from triangular pair storage: the same matrix, bit
/// for bit, with each slab unpacked into scratch as it is contracted.
///
/// # Errors
/// As [`exchange_symmetric`].
pub fn exchange_symmetric_packed(
    ctx: &Ctx,
    density: &Matrix<f64>,
    fitted: &PackedFitted,
) -> Result<Matrix<f64>> {
    require_packed_shape(fitted, density, "rij::exchange_symmetric_packed")?;
    ctx.check_cancelled()?;
    let (factor, sign) = symmetric_factor(ctx, density)?;
    exchange_from_factor(ctx, &factor, &sign, Tensor::packed(fitted))
}

/// [`exchange_from_orbitals`] from triangular pair storage: the same matrix,
/// bit for bit.
///
/// # Errors
/// As [`exchange_from_orbitals`].
pub fn exchange_from_orbitals_packed(
    ctx: &Ctx,
    coefficients: &Matrix<f64>,
    occupied: usize,
    scale: f64,
    fitted: &PackedFitted,
) -> Result<Matrix<f64>> {
    require_packed(fitted, "rij::exchange_from_orbitals_packed")?;
    let n = fitted.nbf;
    if coefficients.rows() != n || occupied > coefficients.cols() {
        return Err(QError::Numeric {
            operation: "rij::exchange_from_orbitals_packed".into(),
            message: format!(
                "{} occupied of {}×{} coefficients against {n} fitted basis functions",
                occupied,
                coefficients.rows(),
                coefficients.cols()
            ),
        });
    }
    ctx.check_cancelled()?;
    let (factor, sign) = orbital_factor(coefficients, occupied, scale);
    exchange_from_factor(ctx, &factor, &sign, Tensor::packed(fitted))
}

/// The exchange-like contraction `K_μν = Σ_λσ (μλ|νσ) D_λσ` of an arbitrary
/// density, as `Σ_P B^P D (B^P)ᵀ`.
///
/// No symmetry is assumed or checked: an antisymmetric `D` gives an
/// antisymmetric `K`, a general `D` a general `K`, exactly as the dense
/// [`crate::two_electron::build_exchange_general`] does.
///
/// # Errors
/// Returns [`QError::Numeric`] on a malformed fitted tensor or a shape
/// mismatch, and propagates allocation and cancellation failures.
pub fn exchange_general(ctx: &Ctx, density: &Matrix<f64>, fitted: &Fitted) -> Result<Matrix<f64>> {
    require_shape(fitted, density, "rij::exchange_general")?;
    ctx.check_cancelled()?;
    let n = fitted.nbf;
    let stride = n * n;
    let d = row_major(density);

    // T^P = B^P D, one task per auxiliary function.
    check_budget(ctx, fitted.naux * stride)?;
    let mut t = vec![0.0; fitted.naux * stride];
    t.par_chunks_mut(stride)
        .enumerate()
        .try_for_each(|(q, tp)| {
            ctx.check_cancelled()?;
            let block = &fitted.b[q * stride..(q + 1) * stride];
            for mu in 0..n {
                let out = &mut tp[mu * n..(mu + 1) * n];
                for lambda in 0..n {
                    let b = block[mu * n + lambda];
                    if b == 0.0 {
                        continue;
                    }
                    for (acc, value) in out.iter_mut().zip(&d[lambda * n..(lambda + 1) * n]) {
                        *acc += b * value;
                    }
                }
            }
            Ok::<(), QError>(())
        })?;

    // K_μν = Σ_P Σ_σ T^P_μσ B^P_νσ, one task per row.
    let rows: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|mu| {
            ctx.check_cancelled()?;
            let mut row = vec![0.0; n];
            for q in 0..fitted.naux {
                let trow = &t[q * stride + mu * n..q * stride + (mu + 1) * n];
                let block = &fitted.b[q * stride..(q + 1) * stride];
                for (nu, acc) in row.iter_mut().enumerate() {
                    let brow = &block[nu * n..(nu + 1) * n];
                    let mut sum = 0.0;
                    for (a, b) in trow.iter().zip(brow) {
                        sum += a * b;
                    }
                    *acc += sum;
                }
            }
            Ok(row)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(from_rows(&rows, n))
}

/// Scratch bytes of one [`exchange_general_packed`] build beyond the tensor
/// and the result: a slab unpacked, its `T^P = B^P D`, its terms and the
/// running sum.
#[must_use]
pub fn exchange_general_scratch_bytes(nbf: usize) -> u64 {
    let (n, slab) = (nbf as u64, exchange_slab(nbf) as u64);
    let square = n.saturating_mul(n);
    slab.saturating_mul(square)
        .saturating_mul(3)
        .saturating_add(square)
        .saturating_mul(size_of::<f64>() as u64)
}

/// [`exchange_general`] from triangular pair storage: the same matrix, bit
/// for bit, a slab of the auxiliary index at a time.
///
/// The square build holds `T^P = B^P D` for every `P` at once, a second
/// tensor; this one unpacks a slab ([`exchange_slab`] functions), forms the
/// slab's `T^P` and its terms `T^P (B^P)ᵀ`, and adds the terms into `K` in
/// ascending `P`. Every `T^P` element, every term element and the sum over
/// `P` are the chains of [`exchange_general`], so the slab length reaches no
/// bit and the scratch is bounded by constants
/// ([`exchange_general_scratch_bytes`]).
///
/// # Errors
/// As [`exchange_general`].
pub fn exchange_general_packed(
    ctx: &Ctx,
    density: &Matrix<f64>,
    fitted: &PackedFitted,
) -> Result<Matrix<f64>> {
    require_packed_shape(fitted, density, "rij::exchange_general_packed")?;
    ctx.check_cancelled()?;
    general_in_slabs(ctx, density, fitted, exchange_slab(fitted.nbf))
}

/// [`exchange_general_packed`] at a given slab length, which is a memory and
/// scheduling choice and reaches no bit of the result.
fn general_in_slabs(
    ctx: &Ctx,
    density: &Matrix<f64>,
    fitted: &PackedFitted,
    slab: usize,
) -> Result<Matrix<f64>> {
    let (n, naux) = (fitted.nbf, fitted.naux);
    let stride = n * n;
    let d = row_major(density);
    let slab = slab.clamp(1, naux.max(1));
    check_budget(ctx, 3 * slab * stride + stride)?;
    let tensor = Tensor::packed(fitted);
    let mut unpacked: Vec<f64> = Vec::new();
    let mut t = vec![0.0; slab * stride];
    let mut terms = vec![0.0; slab * stride];
    let mut total = vec![0.0; stride];

    for start in (0..naux).step_by(slab) {
        ctx.check_cancelled()?;
        let count = slab.min(naux - start);
        let b = tensor.slabs(start..start + count, &mut unpacked);
        // One task per row of one auxiliary function: T^P_μ· = Σ_λ B^P_μλ D_λ·
        // with λ ascending from `+0.0`, then the row's term
        // `Σ_σ T^P_μσ B^P_νσ` for every ν, σ ascending from `+0.0`.
        t[..count * stride]
            .par_chunks_mut(n)
            .zip(terms[..count * stride].par_chunks_mut(n))
            .enumerate()
            .try_for_each(|(row, (trow, out))| {
                let (q, mu) = (row / n, row % n);
                if mu == 0 {
                    ctx.check_cancelled()?;
                }
                let block = &b[q * stride..(q + 1) * stride];
                trow.fill(0.0);
                for lambda in 0..n {
                    let weight = block[mu * n + lambda];
                    if weight == 0.0 {
                        continue;
                    }
                    for (acc, value) in trow.iter_mut().zip(&d[lambda * n..(lambda + 1) * n]) {
                        *acc += weight * value;
                    }
                }
                for (nu, slot) in out.iter_mut().enumerate() {
                    let brow = &block[nu * n..(nu + 1) * n];
                    let mut sum = 0.0;
                    for (a, b) in trow.iter().zip(brow) {
                        sum += a * b;
                    }
                    *slot = sum;
                }
                Ok::<(), QError>(())
            })?;
        // Added in ascending P, serially.
        for out in terms[..count * stride].chunks_exact(stride) {
            for (acc, value) in total.iter_mut().zip(out) {
                *acc += value;
            }
        }
    }

    let mut k = Matrix::zeros(n, n);
    for (mu, row) in total.chunks_exact(n).enumerate() {
        for (nu, value) in row.iter().enumerate() {
            k.set(mu, nu, *value);
        }
    }
    Ok(k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::df::fit;
    use crate::two_electron;
    use qemicore_basis::BasisSet;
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

    /// The fitted tensor, and the dense array that *is* the fitted Hamiltonian:
    /// every `(μν|λσ)` reconstructed from `B`. The dense builders on that array
    /// are the oracle these kernels must reproduce — same Hamiltonian, different
    /// contraction order.
    fn fixture() -> (Fitted, Vec<f64>, usize) {
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let fitted = fit(&Ctx::new(), &basis, &auxiliary).expect("fit");
        let n = basis.n_functions();
        let mut dense = vec![0.0; n * n * n * n];
        for mu in 0..n {
            for nu in 0..n {
                for lambda in 0..n {
                    for sigma in 0..n {
                        dense[crate::eri_index(n, mu, nu, lambda, sigma)] =
                            fitted.integral(mu, nu, lambda, sigma);
                    }
                }
            }
        }
        (fitted, dense, n)
    }

    /// A deterministic pseudo-random matrix: a fixed linear congruential stream,
    /// so the test is the same matrix every run.
    fn pseudo_random(n: usize, seed: u64) -> Matrix<f64> {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let mut m = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                m.set(i, j, next());
            }
        }
        m
    }

    fn symmetric(n: usize, seed: u64) -> Matrix<f64> {
        let r = pseudo_random(n, seed);
        r.axpy(1.0, &r.transpose()).expect("axpy")
    }

    fn antisymmetric(n: usize, seed: u64) -> Matrix<f64> {
        let r = pseudo_random(n, seed);
        r.axpy(-1.0, &r.transpose()).expect("axpy")
    }

    fn max_difference(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
        a.axpy(-1.0, b).expect("axpy").max_abs()
    }

    /// **Coulomb and exchange from the fitted tensor equal the dense builders
    /// on the fitted Hamiltonian.**
    ///
    /// Not "close to the exact integrals" — that is the auxiliary basis's
    /// promise and `df.rs` tests it. This is the claim that the contractions
    /// are right: the same numbers as forming `(μν|λσ) = Σ_P B^P B^P` densely
    /// and running the reference builders, to summation-order rounding.
    #[test]
    fn fitted_j_and_k_match_the_dense_builders_on_the_fitted_hamiltonian() {
        let ctx = Ctx::new();
        let (fitted, dense, n) = fixture();
        let density = symmetric(n, 7);
        let (j_ref, k_ref) = two_electron::build_jk(&ctx, &density, &dense).expect("dense");

        let j = coulomb(&ctx, &density, &fitted).expect("J");
        let k = exchange_symmetric(&ctx, &density, &fitted).expect("K");
        assert!(
            j_ref.max_abs() > 0.1 && k_ref.max_abs() > 0.1,
            "trivial fixture"
        );
        let dj = max_difference(&j, &j_ref);
        let dk = max_difference(&k, &k_ref);
        assert!(dj < 1e-11, "J differs from the dense build by {dj:.3e}");
        assert!(dk < 1e-11, "K differs from the dense build by {dk:.3e}");
    }

    /// The signed eigen-path handles an indefinite density — the Newton step's
    /// response densities are symmetric with eigenvalues of both signs — and
    /// its rank truncation drops nothing that matters.
    #[test]
    fn exchange_of_an_indefinite_density_is_exact_and_of_a_rank_one_density_cheap() {
        let ctx = Ctx::new();
        let (fitted, dense, n) = fixture();

        // Rank one: a single column outer product. The eigen-path keeps one
        // direction and every other eigenvalue is a rounding zero.
        let mut c = Matrix::zeros(n, 1);
        for i in 0..n {
            c.set(i, 0, 0.3 + 0.1 * i as f64);
        }
        let rank_one = c.matmul(&c.transpose()).expect("outer");
        let k_ref = two_electron::build_jk(&ctx, &rank_one, &dense)
            .expect("dense")
            .1;
        let k = exchange_symmetric(&ctx, &rank_one, &fitted).expect("K");
        let d = max_difference(&k, &k_ref);
        assert!(d < 1e-11, "rank-one exchange differs by {d:.3e}");

        // Indefinite: the difference of two such products.
        let mut c2 = Matrix::zeros(n, 1);
        for i in 0..n {
            c2.set(i, 0, 0.7 - 0.15 * i as f64);
        }
        let indefinite = rank_one
            .axpy(-1.0, &c2.matmul(&c2.transpose()).expect("outer"))
            .expect("axpy");
        let k_ref = two_electron::build_jk(&ctx, &indefinite, &dense)
            .expect("dense")
            .1;
        let k = exchange_symmetric(&ctx, &indefinite, &fitted).expect("K");
        let d = max_difference(&k, &k_ref);
        assert!(d < 1e-11, "indefinite exchange differs by {d:.3e}");
    }

    /// **Exchange from the orbitals equals exchange from the density they
    /// build**, to rounding — the eigendecomposition and the orbital factor are
    /// two factorizations of one matrix — and it is bitwise stable across
    /// thread counts like the rest.
    #[test]
    fn exchange_from_orbitals_matches_the_eigen_path() {
        let ctx = Ctx::new();
        let (fitted, dense, n) = fixture();
        let c = pseudo_random(n, 31);
        let occupied = 3;
        let scale = 2.0;
        let mut density = Matrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                let mut acc = 0.0;
                for k in 0..occupied {
                    acc += c.get(mu, k) * c.get(nu, k);
                }
                density.set(mu, nu, scale * acc);
            }
        }
        let via_eigen = exchange_symmetric(&ctx, &density, &fitted).expect("eigen");
        let via_orbitals =
            exchange_from_orbitals(&ctx, &c, occupied, scale, &fitted).expect("orbitals");
        let via_dense = two_electron::build_jk(&ctx, &density, &dense)
            .expect("dense")
            .1;
        let d1 = max_difference(&via_orbitals, &via_eigen);
        let d2 = max_difference(&via_orbitals, &via_dense);
        assert!(via_dense.max_abs() > 0.1, "trivial fixture");
        assert!(
            d1 < 1e-11 && d2 < 1e-11,
            "orbital path differs by {d1:.3e} / {d2:.3e}"
        );

        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool")
            .install(|| exchange_from_orbitals(&Ctx::new(), &c, occupied, scale, &fitted))
            .expect("orbitals");
        assert!(
            one.as_slice()
                .iter()
                .zip(via_orbitals.as_slice())
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "thread count changed the bits"
        );
        // Zero occupied orbitals is an empty exchange, not a panic; too many
        // is a refusal.
        let empty = exchange_from_orbitals(&ctx, &c, 0, scale, &fitted).expect("empty");
        assert_eq!(empty.max_abs().to_bits(), 0.0_f64.to_bits());
        assert!(exchange_from_orbitals(&ctx, &c, n + 1, scale, &fitted).is_err());
    }

    /// The general contraction reproduces the dense general and antisymmetric
    /// builders, which is what the stability Hessians rely on.
    #[test]
    fn the_general_exchange_matches_the_dense_general_and_antisymmetric_builders() {
        let ctx = Ctx::new();
        let (fitted, dense, n) = fixture();

        let general = pseudo_random(n, 11);
        let k_ref = two_electron::build_exchange_general(&ctx, &general, &dense).expect("dense");
        let k = exchange_general(&ctx, &general, &fitted).expect("K");
        let d = max_difference(&k, &k_ref);
        assert!(d < 1e-11, "general exchange differs by {d:.3e}");

        let anti = antisymmetric(n, 13);
        let k_ref = two_electron::build_exchange_antisymmetric(&ctx, &anti, &dense).expect("dense");
        let k = exchange_general(&ctx, &anti, &fitted).expect("K");
        let d = max_difference(&k, &k_ref);
        assert!(d < 1e-11, "antisymmetric exchange differs by {d:.3e}");
        // And it is antisymmetric, not a symmetrized shadow of the answer.
        let asym = k.axpy(1.0, &k.transpose()).expect("axpy").max_abs();
        assert!(asym < 1e-12 && k.max_abs() > 1e-3);

        // A symmetric density through the general path agrees with the
        // eigen-path: two contractions, one matrix.
        let sym = symmetric(n, 17);
        let via_general = exchange_general(&ctx, &sym, &fitted).expect("K");
        let via_eigen = exchange_symmetric(&ctx, &sym, &fitted).expect("K");
        let d = max_difference(&via_general, &via_eigen);
        assert!(d < 1e-11, "the two exchange paths differ by {d:.3e}");
    }

    /// A fit large enough for several row blocks of an exchange term and
    /// several slabs: water in cc-pVTZ (58 functions) over cc-pVDZ-RIFIT.
    fn wide_fixture() -> Fitted {
        let mol = water();
        let basis = BasisSet::build("cc-pVTZ", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        fit(&Ctx::new(), &basis, &auxiliary).expect("fit")
    }

    /// **The slab-blocked exchange is the build it replaced**, to rounding:
    /// `X^P = B^P L` for every `P` held at once, then `Σ_P X^P S (X^P)ᵀ`
    /// with plain multiply-then-add loops over the full square. Checked past
    /// one row block (58 > 48 functions) and one slab (84 > 32 auxiliary
    /// functions), for an orbital factor and for an indefinite density.
    #[test]
    fn the_slab_blocked_exchange_matches_the_whole_array_build() {
        let ctx = Ctx::new();
        let fitted = wide_fixture();
        let n = fitted.nbf;
        assert!(n > EXCHANGE_ROW_BLOCK && fitted.naux > exchange_slab(n));
        let old_route = |factor: &[f64], sign: &[f64]| {
            let m = sign.len();
            let mut k = Matrix::zeros(n, n);
            for q in 0..fitted.naux {
                let block = &fitted.b[q * n * n..(q + 1) * n * n];
                let mut x = vec![0.0; n * m];
                for mu in 0..n {
                    for nu in 0..n {
                        for col in 0..m {
                            x[mu * m + col] += block[mu * n + nu] * factor[nu * m + col];
                        }
                    }
                }
                for mu in 0..n {
                    for nu in 0..n {
                        let mut sum = 0.0;
                        for col in 0..m {
                            sum += sign[col] * x[mu * m + col] * x[nu * m + col];
                        }
                        k.set(mu, nu, k.get(mu, nu) + sum);
                    }
                }
            }
            k
        };

        let c = pseudo_random(n, 41);
        let (factor, sign) = orbital_factor(&c, 5, 2.0);
        let k = exchange_from_orbitals(&ctx, &c, 5, 2.0, &fitted).expect("K");
        let k_ref = old_route(&factor, &sign);
        assert!(k_ref.max_abs() > 0.1, "trivial fixture");
        let d = max_difference(&k, &k_ref);
        assert!(d < 1e-11, "orbital exchange differs by {d:.3e}");

        let indefinite = symmetric(n, 43);
        let (factor, sign) = symmetric_factor(&ctx, &indefinite).expect("factor");
        assert!(sign.iter().any(|&s| s < 0.0) && sign.iter().any(|&s| s > 0.0));
        let k = exchange_symmetric(&ctx, &indefinite, &fitted).expect("K");
        let d = max_difference(&k, &old_route(&factor, &sign));
        assert!(d < 1e-11, "indefinite exchange differs by {d:.3e}");
        assert_eq!(
            max_difference(&k, &k.transpose()).to_bits(),
            0.0_f64.to_bits()
        );
    }

    /// **The slab length reaches no bit of the exchange**, including the
    /// length of one, where a term's products split over their own output
    /// tiles instead of over the terms of a slab (the large-basis path).
    #[test]
    fn the_exchange_slab_length_changes_no_bit() {
        let ctx = Ctx::new();
        let fitted = wide_fixture();
        let n = fitted.nbf;
        let (factor, sign) = symmetric_factor(&ctx, &symmetric(n, 47)).expect("factor");
        let reference =
            exchange_from_factor(&ctx, &factor, &sign, Tensor::square(&fitted)).expect("K");
        for slab in [1, 5, fitted.naux, 10 * fitted.naux] {
            let k =
                exchange_in_slabs(&ctx, &factor, &sign, Tensor::square(&fitted), slab).expect("K");
            assert!(
                k.as_slice()
                    .iter()
                    .zip(reference.as_slice())
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "a slab of {slab} changed the bits"
            );
        }
        assert_eq!(exchange_slab(7), EXCHANGE_SLAB_MAX);
        assert_eq!(exchange_slab(200), 26);
        assert_eq!(exchange_slab(2000), 1);
        // 200 functions, 39 occupied: 26·200·39 doubles of X twice, 26 terms
        // and the running sum.
        assert_eq!(
            exchange_scratch_bytes(200, 39, false),
            (2 * 26 * 200 * 39 + 26 * 40_000 + 40_000) * 8
        );
        assert_eq!(
            exchange_scratch_bytes(200, 39, true) - exchange_scratch_bytes(200, 39, false),
            26 * 40_000 * 8
        );
    }

    /// **Triangular pair storage contracts to the same matrices, bit for
    /// bit**: the exchange builders (they unpack a slab and are the square
    /// build), the Coulomb build (it sums `γ` in the square order) and the
    /// general exchange (the square build's chains, a slab at a time, at any
    /// slab length), on one thread and on many; malformed packed tensors are
    /// refused.
    #[test]
    fn packed_storage_contracts_to_the_square_builds() {
        let ctx = Ctx::new();
        let fitted = wide_fixture();
        let packed = fitted.pack(&ctx).expect("pack");
        let n = fitted.nbf;
        let same = |a: &Matrix<f64>, b: &Matrix<f64>| {
            a.as_slice()
                .iter()
                .zip(b.as_slice())
                .all(|(x, y)| x.to_bits() == y.to_bits())
        };

        let density = symmetric(n, 53);
        let j = coulomb(&ctx, &density, &fitted).expect("J");
        let j_packed = coulomb_packed(&ctx, &density, &packed).expect("J packed");
        assert!(j.max_abs() > 0.1, "trivial fixture");
        assert!(same(&j, &j_packed), "packed J is not the square J");
        // A non-symmetric density contributes its symmetric part, as in the
        // square build, and by the same additions.
        let general = pseudo_random(n, 59);
        assert!(
            same(
                &coulomb(&ctx, &general, &fitted).expect("J"),
                &coulomb_packed(&ctx, &general, &packed).expect("J packed"),
            ),
            "packed J of a general density is not the square J"
        );

        // The general exchange, of a general and of an antisymmetric density,
        // past one slab (84 > 32 auxiliary functions) and at other lengths.
        let anti = antisymmetric(n, 67);
        for density in [&general, &anti] {
            let k = exchange_general(&ctx, density, &fitted).expect("K");
            assert!(k.max_abs() > 1e-3, "trivial fixture");
            let k_packed = exchange_general_packed(&ctx, density, &packed).expect("K packed");
            assert!(same(&k, &k_packed), "packed general K is not the square K");
            for slab in [1, 5, fitted.naux, 10 * fitted.naux] {
                let k_slab = general_in_slabs(&ctx, density, &packed, slab).expect("K");
                assert!(same(&k, &k_slab), "a slab of {slab} changed the bits");
            }
        }
        assert_eq!(
            exchange_general_scratch_bytes(200),
            (3 * 26 * 40_000 + 40_000) * 8
        );

        let k = exchange_symmetric(&ctx, &density, &fitted).expect("K");
        let k_packed = exchange_symmetric_packed(&ctx, &density, &packed).expect("K packed");
        assert!(same(&k, &k_packed), "packed K is not the square K");
        let c = pseudo_random(n, 61);
        let k = exchange_from_orbitals(&ctx, &c, 5, 2.0, &fitted).expect("K");
        let k_packed = exchange_from_orbitals_packed(&ctx, &c, 5, 2.0, &packed).expect("K packed");
        assert!(same(&k, &k_packed), "packed orbital K is not the square K");

        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool")
            .install(|| {
                let ctx = Ctx::new();
                (
                    coulomb_packed(&ctx, &density, &packed).expect("J packed"),
                    exchange_from_orbitals_packed(&ctx, &c, 5, 2.0, &packed).expect("K packed"),
                    exchange_general_packed(&ctx, &anti, &packed).expect("K packed"),
                )
            });
        assert!(
            same(&one.0, &j_packed)
                && same(&one.1, &k_packed)
                && same(&one.2, &exchange_general(&ctx, &anti, &fitted).expect("K")),
            "thread count changed the bits"
        );

        let mut short = packed.clone();
        short.b.pop();
        let empty = PackedFitted {
            nbf: 0,
            naux: 1,
            naux_offered: 1,
            b: Vec::new(),
        };
        for (name, result) in [
            ("coulomb", coulomb_packed(&ctx, &density, &short)),
            (
                "symmetric",
                exchange_symmetric_packed(&ctx, &density, &short),
            ),
            (
                "orbitals",
                exchange_from_orbitals_packed(&ctx, &c, 5, 2.0, &short),
            ),
            ("general", exchange_general_packed(&ctx, &density, &short)),
            ("empty", coulomb_packed(&ctx, &Matrix::zeros(0, 0), &empty)),
            (
                "shape",
                coulomb_packed(&ctx, &Matrix::zeros(n + 1, n + 1), &packed),
            ),
            (
                "occupied",
                exchange_from_orbitals_packed(&ctx, &c, n + 1, 2.0, &packed),
            ),
        ] {
            assert_eq!(result.expect_err(name).code(), "NUMERIC", "{name}");
        }
        ctx.cancel_token().cancel();
        assert!(coulomb_packed(&ctx, &density, &packed).is_err());
        assert!(exchange_symmetric_packed(&ctx, &density, &packed).is_err());
        assert!(exchange_general_packed(&ctx, &density, &packed).is_err());
    }

    /// **Bitwise the same on one thread and on many.**
    ///
    /// Every parallel split here writes disjoint slots in a fixed order; this
    /// is the check that the claim survived the code.
    #[test]
    fn the_builds_do_not_depend_on_the_thread_count() {
        let (fitted, _, n) = fixture();
        let sym = symmetric(n, 19);
        let general = pseudo_random(n, 23);
        let build = || {
            let ctx = Ctx::new();
            (
                coulomb(&ctx, &sym, &fitted).expect("J"),
                exchange_symmetric(&ctx, &sym, &fitted).expect("K"),
                exchange_general(&ctx, &general, &fitted).expect("K general"),
            )
        };
        let many = build();
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool")
            .install(build);
        for (a, b) in [(&many.0, &one.0), (&many.1, &one.1), (&many.2, &one.2)] {
            assert!(
                a.as_slice()
                    .iter()
                    .zip(b.as_slice())
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "thread count changed the bits"
            );
        }
    }

    /// A cancelled context is refused before any contraction runs.
    #[test]
    fn a_cancelled_context_is_refused() {
        let (fitted, _, n) = fixture();
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        let sym = symmetric(n, 29);
        assert!(coulomb(&ctx, &sym, &fitted).is_err());
        assert!(exchange_symmetric(&ctx, &sym, &fitted).is_err());
        assert!(exchange_general(&ctx, &sym, &fitted).is_err());
    }

    /// A density of the wrong size is an error, not an out-of-bounds read.
    #[test]
    fn a_mismatched_density_is_refused() {
        let (fitted, _, n) = fixture();
        let ctx = Ctx::new();
        let wrong = Matrix::zeros(n + 1, n + 1);
        assert!(matches!(
            coulomb(&ctx, &wrong, &fitted),
            Err(QError::Numeric { .. })
        ));
    }

    /// A fitted tensor over no basis functions is refused by every entry
    /// point, not contracted.
    ///
    /// [`crate::df::fit`] never returns one, but `Fitted` is a plain struct
    /// with public fields. A zero function count makes the per-direction slab
    /// of the exchange intermediates zero doubles long, and the thread pool's
    /// chunking answers that with a panic rather than an error.
    #[test]
    fn a_fitted_tensor_over_no_functions_is_refused() {
        let empty = Fitted {
            nbf: 0,
            naux: 1,
            naux_offered: 1,
            b: Vec::new(),
        };
        let ctx = Ctx::new();
        let density = Matrix::zeros(0, 0);
        let orbitals = Matrix::zeros(0, 1);
        for (name, result) in [
            ("general", exchange_general(&ctx, &density, &empty)),
            (
                "orbitals",
                exchange_from_orbitals(&ctx, &orbitals, 1, 2.0, &empty),
            ),
            ("symmetric", exchange_symmetric(&ctx, &density, &empty)),
            ("coulomb", coulomb(&ctx, &density, &empty)),
        ] {
            let err = result.expect_err(name);
            assert_eq!(err.code(), "NUMERIC", "{name}");
            assert!(
                err.to_string().contains("no basis functions"),
                "{name}: {err}"
            );
        }
    }

    /// Storage that is not `naux × nbf²` entries is refused by every entry
    /// point: one entry short is an out-of-bounds slab, one entry long is a
    /// tensor laid out some other way, and neither is contracted.
    #[test]
    fn a_fitted_tensor_of_the_wrong_length_is_refused() {
        let ctx = Ctx::new();
        let density = Matrix::identity(2);
        for entries in [7, 9] {
            let malformed = Fitted {
                nbf: 2,
                naux: 2,
                naux_offered: 2,
                b: vec![0.5; entries],
            };
            for (name, result) in [
                ("general", exchange_general(&ctx, &density, &malformed)),
                (
                    "orbitals",
                    exchange_from_orbitals(&ctx, &density, 1, 2.0, &malformed),
                ),
                ("symmetric", exchange_symmetric(&ctx, &density, &malformed)),
                ("coulomb", coulomb(&ctx, &density, &malformed)),
            ] {
                let err = result.expect_err(name);
                assert_eq!(err.code(), "NUMERIC", "{name} at {entries}");
                assert!(
                    err.to_string()
                        .contains(&format!("holds {entries} entries")),
                    "{name}: {err}"
                );
            }
        }
    }

    /// One malformed tensor, two error codes, by route. The inherent
    /// `Repulsion` builders reach this module's refusal; the `TwoElectron`
    /// trait boundary refuses the same tensor first, as an input error, and so
    /// never calls in here.
    #[test]
    fn the_trait_boundary_refuses_a_malformed_tensor_before_this_module() {
        use crate::Repulsion;
        use qemicore_tensor::mean_field::TwoElectron;
        let ctx = Ctx::new();
        let short = Repulsion::Fitted(Fitted {
            nbf: 2,
            naux: 2,
            naux_offered: 2,
            b: vec![0.5; 7],
        });
        let density = Matrix::identity(2);
        assert_eq!(
            Repulsion::build_j(&short, &ctx, &density)
                .expect_err("inherent")
                .code(),
            "NUMERIC"
        );
        let err = TwoElectron::build_j(&short, &ctx, &density).expect_err("trait");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("basis.two_electron"), "{err}");

        let empty = Repulsion::Fitted(Fitted {
            nbf: 0,
            naux: 1,
            naux_offered: 1,
            b: Vec::new(),
        });
        let nothing = Matrix::zeros(0, 0);
        assert_eq!(
            Repulsion::build_j(&empty, &ctx, &nothing)
                .expect_err("inherent")
                .code(),
            "NUMERIC"
        );
        assert_eq!(
            TwoElectron::build_j(&empty, &ctx, &nothing)
                .expect_err("trait")
                .code(),
            "INVALID_INPUT"
        );
    }
}
