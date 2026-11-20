//! The AO-to-MO integral transformation.
//!
//! Every correlated method needs two-electron integrals over molecular
//! orbitals, and the SCF produces them over atomic orbitals. This module is that
//! change of basis. It is written once here because MP2 is only the first
//! consumer: density fitting, Cholesky decomposition, tensor hypercontraction
//! and active-space selection all start from the same contraction.
//!
//! # The staging is the algorithm
//!
//! Done directly, `(pq|rs) = Σ_μνλσ C_μp C_νq C_λr C_σs (μν|λσ)` is an
//! eight-fold loop: `O(N⁸)`. Contracting **one index at a time** through three
//! intermediates makes it four passes of `O(N⁵)`, which is the difference
//! between a method that exists and one that does not.
//!
//! ```text
//! (μν|λσ) --C_p--> (pν|λσ) --C_q--> (pq|λσ) --C_r--> (pq|rσ) --C_s--> (pq|rs)
//! ```
//!
//! Because the first contraction can go straight to the *occupied* subset, the
//! intermediates never reach `N⁴` in the sizes that matter: the largest is
//! `o·N³` rather than `N⁴`, and the final result is `o²v²`. For water in
//! cc-pVDZ that is 553 KB and 72 KB against a 2.5 MB AO array.
//!
//! # Determinism
//!
//! Every contraction sums over one index in ascending order, and each output
//! element is written by exactly one task. The parallelism is over
//! *disjoint output slots*, never a work-stolen reduction, so the arithmetic
//! order is a function of the indices and not of the thread count. This is the
//! same discipline `two_electron::build_g` follows and for the same reason.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op, Order};
use rayon::prelude::*;

use qemicore_ints::df::Fitted;
use qemicore_ints::packed::{PackedEri, pair_index};

pub mod ecp;
pub mod operators;
pub mod symmetry;
pub mod x2c;

/// Molecular-orbital integrals `(ia|jb)`, chemists' notation.
///
/// Indexed `((i·nvir + a)·nocc + j)·nvir + b`, with `i, j` over occupied
/// orbitals and `a, b` over virtuals — the block MP2 needs and nothing more.
#[derive(Debug, Clone)]
pub struct OvOv {
    /// Occupied orbital count of the bra pair `i`.
    pub nocc: usize,
    /// Virtual orbital count of the bra pair `a`.
    pub nvir: usize,
    /// Occupied orbital count of the ket pair `j`; equal to `nocc` unless the
    /// block mixes two orbital sets.
    pub nocc_ket: usize,
    /// Virtual orbital count of the ket pair `b`; equal to `nvir` unless the
    /// block mixes two orbital sets.
    pub nvir_ket: usize,
    /// The integrals, `nocc · nvir · nocc_ket · nvir_ket` of them.
    pub data: Vec<f64>,
}

impl OvOv {
    /// `(ia|jb)`.
    #[must_use]
    pub fn get(&self, i: usize, a: usize, j: usize, b: usize) -> f64 {
        self.data[((i * self.nvir + a) * self.nocc_ket + j) * self.nvir_ket + b]
    }
}

/// One orbital set's occupied and virtual columns, for a transform that may
/// use different sets on its bra and ket pairs — the unrestricted case.
#[derive(Debug, Clone, Copy)]
pub struct OrbitalSet<'a> {
    /// The `nbf × nmo` coefficient matrix, orbitals in columns.
    pub coefficients: &'a Matrix<f64>,
    /// Columns `..occupied` are occupied.
    pub occupied: usize,
    /// Columns `..active` are frozen and do not enter the transform.
    pub active: usize,
}

/// Transform the AO integrals into the `(ia|jb)` block.
///
/// `coefficients` is the `nbf × nmo` MO coefficient matrix, columns in orbital
/// order. `occupied` is the range of columns treated as occupied and `active`
/// the first occupied column that participates — everything below `active` is
/// frozen and never enters the transformation, which is what makes a frozen-core
/// calculation cheaper rather than merely differently summed.
///
/// # Errors
/// Returns [`QError::MemoryExceeded`] if an intermediate exceeds the budget, and
/// [`QError::Cancelled`] on cancellation.
pub fn occupied_virtual(
    ctx: &Ctx,
    eri: &[f64],
    coefficients: &Matrix<f64>,
    occupied: usize,
    active: usize,
) -> Result<OvOv> {
    let set = OrbitalSet {
        coefficients,
        occupied,
        active,
    };
    occupied_virtual_pair(ctx, eri, set, set)
}

/// The `(ia|jb)` block with `i, a` from `bra` and `j, b` from `ket`.
///
/// [`occupied_virtual`] with one set on both sides; this is what the
/// unrestricted case needs, where the α–β block takes α occupied and virtual
/// orbitals on the bra and β ones on the ket.
///
/// # Errors
/// As [`occupied_virtual`], plus [`QError::Numeric`] if the two sets disagree
/// on the basis size.
#[allow(
    clippy::too_many_lines,
    reason = "the four quarter-transforms are one algorithm with one budget per intermediate; \
              splitting them would scatter the checks a reader wants to see in order"
)]
pub fn occupied_virtual_pair(
    ctx: &Ctx,
    eri: &[f64],
    bra: OrbitalSet<'_>,
    ket: OrbitalSet<'_>,
) -> Result<OvOv> {
    let coefficients = bra.coefficients;
    let (occupied, active) = (bra.occupied, bra.active);
    let nbf = coefficients.rows();
    if eri.len() != nbf.pow(4) {
        return Err(QError::Numeric {
            operation: "ao2mo".into(),
            message: format!(
                "the integral array holds {} elements, not nbf^4 = {}",
                eri.len(),
                nbf.pow(4)
            ),
        });
    }
    if ket.coefficients.rows() != nbf {
        return Err(QError::Numeric {
            operation: "ao2mo".into(),
            message: format!(
                "the ket orbitals have {} basis functions, the bra {nbf}",
                ket.coefficients.rows()
            ),
        });
    }
    let nocc = occupied.saturating_sub(active);
    let nvir = coefficients.cols().saturating_sub(occupied);
    let nocc_ket = ket.occupied.saturating_sub(ket.active);
    let nvir_ket = ket.coefficients.cols().saturating_sub(ket.occupied);
    if nocc == 0 || nvir == 0 || nocc_ket == 0 || nvir_ket == 0 {
        return Ok(OvOv {
            nocc,
            nvir,
            nocc_ket,
            nvir_ket,
            data: Vec::new(),
        });
    }

    // Columns gathered once into contiguous row-major buffers. `Matrix::get` is
    // column-major with a bounds assertion, and these are read in the innermost
    // loop of an O(N^5) contraction.
    let occ = gather(coefficients, active..occupied);
    let vir = gather(coefficients, occupied..coefficients.cols());

    let budget = |elements: usize| -> Result<()> {
        let bytes = (elements * size_of::<f64>()) as u64;
        if bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }
        Ok(())
    };

    // Each quarter is a matrix product whose every element is one ascending
    // chain `acc + c·x` from `+0.0` over the contracted index — exactly the
    // loops this function ran until 2026-10-31 — so `gemm`'s serial order
    // (`Order::Serial`, the same chain for an index of at most `reduce::TILE`
    // terms, and a dense array cannot hold a basis that large) reproduces them
    // to the bit, at matrix-product speed instead of a strided scalar loop.

    // ── quarter 1: (μν|λσ) → (iν|λσ), every occupied i in one product ────
    // One pass over the array for all `i`, rather than one per `i`.
    let n2 = nbf * nbf;
    let n3 = n2 * nbf;
    budget(nocc * n3)?;
    ctx.check_cancelled()?;
    let mut step1 = vec![0.0; nocc * n3];
    gemm::gemm_par(
        Order::Serial,
        Mode::Overwrite,
        Op::T,
        MatRef::new(&occ, nbf, nocc, nocc)?,
        Op::N,
        MatRef::new(eri, nbf, n3, n3)?,
        MatMut::new(&mut step1, nocc, n3, n3)?,
    )?;

    // ── quarters 2–4, one occupied orbital per task ──────────────────────
    // (iν|λσ) → (ia|λσ) → (ia|jσ) → (ia|jb). Fused over `i` so the
    // `nocc·nvir·nbf²` array of the second quarter is never whole: each
    // worker holds one orbital's `nvir·nbf²` slab and one `nocc·nbf` half.
    let occ_ket = gather(ket.coefficients, ket.active..ket.occupied);
    let vir_ket = gather(ket.coefficients, ket.occupied..ket.coefficients.cols());
    budget(nocc * nvir * nocc_ket * nvir_ket)?;
    budget(rayon::current_num_threads() * (nvir * n2 + nocc_ket * nbf))?;
    ctx.check_cancelled()?;
    let pair = nocc_ket * nvir_ket;
    let mut data = vec![0.0; nocc * nvir * pair];
    data.par_chunks_mut(nvir * pair)
        .enumerate()
        .try_for_each_init(
            || (vec![0.0; nvir * n2], vec![0.0; nocc_ket * nbf]),
            |(step2, half), (i, slab)| -> Result<()> {
                ctx.check_cancelled()?;
                gemm::gemm(
                    Order::Serial,
                    Mode::Overwrite,
                    Op::T,
                    MatRef::new(&vir, nbf, nvir, nvir)?,
                    Op::N,
                    MatRef::new(&step1[i * n3..(i + 1) * n3], nbf, n2, n2)?,
                    MatMut::new(step2, nvir, n2, n2)?,
                )?;
                for (a, out) in slab.chunks_mut(pair).enumerate() {
                    gemm::gemm(
                        Order::Serial,
                        Mode::Overwrite,
                        Op::T,
                        MatRef::new(&occ_ket, nbf, nocc_ket, nocc_ket)?,
                        Op::N,
                        MatRef::new(&step2[a * n2..(a + 1) * n2], nbf, nbf, nbf)?,
                        MatMut::new(half, nocc_ket, nbf, nbf)?,
                    )?;
                    // `half · vir` where the loop had `vir · half`: each term is
                    // one IEEE product, which commutes exactly.
                    gemm::gemm(
                        Order::Serial,
                        Mode::Overwrite,
                        Op::N,
                        MatRef::new(half, nocc_ket, nbf, nbf)?,
                        Op::N,
                        MatRef::new(&vir_ket, nbf, nvir_ket, nvir_ket)?,
                        MatMut::new(out, nocc_ket, nvir_ket, nvir_ket)?,
                    )?;
                }
                Ok(())
            },
        )?;
    Ok(OvOv {
        nocc,
        nvir,
        nocc_ket,
        nvir_ket,
        data,
    })
}

/// [`occupied_virtual`] from the 8-fold-packed integrals.
///
/// # Errors
/// As [`occupied_virtual_pair_packed`].
pub fn occupied_virtual_packed(
    ctx: &Ctx,
    eri: &PackedEri,
    coefficients: &Matrix<f64>,
    occupied: usize,
    active: usize,
) -> Result<OvOv> {
    let set = OrbitalSet {
        coefficients,
        occupied,
        active,
    };
    occupied_virtual_pair_packed(ctx, eri, set, set)
}

/// [`occupied_virtual_pair`] from the 8-fold-packed integrals, bitwise.
///
/// The same four quarter-transforms over the same values in the same chains,
/// so the block — and an MP2 energy from it — is to the bit what
/// [`occupied_virtual_pair`] computes on the unpacked array (asserted by
/// test). What changes is what is held:
///
/// * quarter 1, `(iν|λσ) = Σ_μ C_μi (μν|λσ)`, runs one basis function `ν` per
///   task: the task unpacks the `n × n(n+1)/2` slab `(μν|λσ)`, `λ ≥ σ`, and
///   multiplies it by `C_occᵀ`. Each element is the ascending-`μ` chain the
///   full-array product forms over the identical values (unpacking reproduces
///   the dense array to the bit), so it is the same number. The `n⁴` array
///   is never formed.
/// * the quarter-1 intermediate keeps `λ ≥ σ` only, `n · o · n(n+1)/2`
///   values instead of `o · n³`: `(iν|λσ)` and `(iν|σλ)` are the same chain
///   over the same values, so the dropped half was a copy. Stored `ν`-major,
///   so each `ν` task writes its own slab; quarter 2 reads one orbital's rows
///   through a strided view, which is the same matrix.
/// * quarter 2 forms `(ia|λσ)` over the `λ ≥ σ` columns only, and quarter 3
///   mirrors one `a`'s row into a square matrix before contracting `λ` —
///   again copies of identical values, so quarters 3 and 4 see exactly the
///   inputs they see on the full-array path.
///
/// # Errors
/// As [`occupied_virtual_pair`], with the packed basis size in place of the
/// array length.
#[allow(
    clippy::too_many_lines,
    reason = "the four quarter-transforms are one algorithm with one budget per intermediate; \
              splitting them would scatter the checks a reader wants to see in order"
)]
pub fn occupied_virtual_pair_packed(
    ctx: &Ctx,
    eri: &PackedEri,
    bra: OrbitalSet<'_>,
    ket: OrbitalSet<'_>,
) -> Result<OvOv> {
    let coefficients = bra.coefficients;
    let (occupied, active) = (bra.occupied, bra.active);
    let nbf = coefficients.rows();
    if eri.n() != nbf {
        return Err(QError::Numeric {
            operation: "ao2mo".into(),
            message: format!(
                "the packed integrals are over {} basis functions, the orbitals {nbf}",
                eri.n()
            ),
        });
    }
    if ket.coefficients.rows() != nbf {
        return Err(QError::Numeric {
            operation: "ao2mo".into(),
            message: format!(
                "the ket orbitals have {} basis functions, the bra {nbf}",
                ket.coefficients.rows()
            ),
        });
    }
    let nocc = occupied.saturating_sub(active);
    let nvir = coefficients.cols().saturating_sub(occupied);
    let nocc_ket = ket.occupied.saturating_sub(ket.active);
    let nvir_ket = ket.coefficients.cols().saturating_sub(ket.occupied);
    if nocc == 0 || nvir == 0 || nocc_ket == 0 || nvir_ket == 0 {
        return Ok(OvOv {
            nocc,
            nvir,
            nocc_ket,
            nvir_ket,
            data: Vec::new(),
        });
    }
    let occ = gather(coefficients, active..occupied);
    let vir = gather(coefficients, occupied..coefficients.cols());
    let budget = |elements: usize| -> Result<()> {
        let bytes = (elements * size_of::<f64>()) as u64;
        if bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }
        Ok(())
    };
    let values = eri.values();
    let npair = nbf * (nbf + 1) / 2;
    let tri = |p: usize| p * (p + 1) / 2;
    let workers = rayon::current_num_threads();

    // ── quarter 1: (μν|λσ) → (iν|λσ), λ ≥ σ, one ν per task ──────────────
    budget(nbf * nocc * npair)?;
    budget(workers * nbf * npair)?;
    ctx.check_cancelled()?;
    let slab = nocc * npair;
    let mut step1 = vec![0.0; nbf * slab];
    step1.par_chunks_mut(slab).enumerate().try_for_each_init(
        || vec![0.0; nbf * npair],
        |unpacked, (nu, out)| -> Result<()> {
            ctx.check_cancelled()?;
            for mu in 0..nbf {
                let pair = pair_index(mu, nu);
                let row = &mut unpacked[mu * npair..(mu + 1) * npair];
                // Ket pairs up to the bra pair are contiguous in storage; the
                // rest are read from their own rows.
                row[..=pair].copy_from_slice(&values[tri(pair)..=tri(pair) + pair]);
                for (ket, slot) in row.iter_mut().enumerate().skip(pair + 1) {
                    *slot = values[tri(ket) + pair];
                }
            }
            gemm::gemm(
                Order::Serial,
                Mode::Overwrite,
                Op::T,
                MatRef::new(&occ, nbf, nocc, nocc)?,
                Op::N,
                MatRef::new(unpacked, nbf, npair, npair)?,
                MatMut::new(out, nocc, npair, npair)?,
            )
        },
    )?;

    // ── quarters 2–4, one occupied orbital per task ──────────────────────
    let occ_ket = gather(ket.coefficients, ket.active..ket.occupied);
    let vir_ket = gather(ket.coefficients, ket.occupied..ket.coefficients.cols());
    let n2 = nbf * nbf;
    budget(nocc * nvir * nocc_ket * nvir_ket)?;
    budget(workers * (nvir * npair + n2 + nocc_ket * nbf))?;
    ctx.check_cancelled()?;
    let pair = nocc_ket * nvir_ket;
    let mut data = vec![0.0; nocc * nvir * pair];
    data.par_chunks_mut(nvir * pair)
        .enumerate()
        .try_for_each_init(
            || {
                (
                    vec![0.0; nvir * npair],
                    vec![0.0; n2],
                    vec![0.0; nocc_ket * nbf],
                )
            },
            |(step2, square, half), (i, slab_i)| -> Result<()> {
                ctx.check_cancelled()?;
                // Orbital i's rows of the ν-major intermediate: row ν at
                // ν·slab + i·npair.
                gemm::gemm(
                    Order::Serial,
                    Mode::Overwrite,
                    Op::T,
                    MatRef::new(&vir, nbf, nvir, nvir)?,
                    Op::N,
                    MatRef::new(&step1[i * npair..], nbf, npair, slab)?,
                    MatMut::new(step2, nvir, npair, npair)?,
                )?;
                for (a, out) in slab_i.chunks_mut(pair).enumerate() {
                    let row = &step2[a * npair..(a + 1) * npair];
                    for lambda in 0..nbf {
                        for sigma in 0..=lambda {
                            let value = row[tri(lambda) + sigma];
                            square[lambda * nbf + sigma] = value;
                            square[sigma * nbf + lambda] = value;
                        }
                    }
                    gemm::gemm(
                        Order::Serial,
                        Mode::Overwrite,
                        Op::T,
                        MatRef::new(&occ_ket, nbf, nocc_ket, nocc_ket)?,
                        Op::N,
                        MatRef::new(square, nbf, nbf, nbf)?,
                        MatMut::new(half, nocc_ket, nbf, nbf)?,
                    )?;
                    gemm::gemm(
                        Order::Serial,
                        Mode::Overwrite,
                        Op::N,
                        MatRef::new(half, nocc_ket, nbf, nbf)?,
                        Op::N,
                        MatRef::new(&vir_ket, nbf, nvir_ket, nvir_ket)?,
                        MatMut::new(out, nocc_ket, nvir_ket, nvir_ket)?,
                    )?;
                }
                Ok(())
            },
        )?;
    Ok(OvOv {
        nocc,
        nvir,
        nocc_ket,
        nvir_ket,
        data,
    })
}

/// The `(ia|jb)` block from a fitted tensor: `(ia|jb) ≈ Σ_P B^P_ia B^P_jb`.
///
/// Two half-transforms take `B^P_μν` to `B^P_ia` — `O(naux · nbf² · nocc)` and
/// then `O(naux · nbf · nocc · nvir)` — and one contraction over the auxiliary
/// index assembles the block at `O(nocc² · nvir² · naux)`. Nothing here touches
/// a four-index array; the largest intermediate is `naux · nocc · nvir`.
///
/// Same layout as [`occupied_virtual`], so the energy loop cannot tell the two
/// apart. That is the point: RI-MP2 is the MP2 energy of a different
/// Hamiltonian, not a different method, and the code says so by sharing the
/// summation.
///
/// # Determinism
/// One task per auxiliary function for the half-transforms and one per `ia`
/// row for the assembly, each writing its own slice; the auxiliary index ascends
/// inside every task. Bitwise independent of the thread count.
///
/// # Errors
/// Returns [`QError::Numeric`] if the tensor and the coefficients disagree on
/// the basis size, [`QError::MemoryExceeded`] if an intermediate exceeds the
/// budget, and [`QError::Cancelled`] on cancellation.
pub fn occupied_virtual_fitted(
    ctx: &Ctx,
    fitted: &Fitted,
    coefficients: &Matrix<f64>,
    occupied: usize,
    active: usize,
) -> Result<OvOv> {
    let set = OrbitalSet {
        coefficients,
        occupied,
        active,
    };
    occupied_virtual_fitted_pair(ctx, fitted, set, set)
}

/// [`occupied_virtual_fitted`] with `i, a` from `bra` and `j, b` from `ket`:
/// `(ia|jb) ≈ Σ_P B^P_ia B^P_jb` with each half-transform over its own set.
///
/// # Errors
/// As [`occupied_virtual_fitted`].
pub fn occupied_virtual_fitted_pair(
    ctx: &Ctx,
    fitted: &Fitted,
    bra: OrbitalSet<'_>,
    ket: OrbitalSet<'_>,
) -> Result<OvOv> {
    let nbf = bra.coefficients.rows();
    if fitted.nbf != nbf || ket.coefficients.rows() != nbf {
        return Err(QError::Numeric {
            operation: "ao2mo".into(),
            message: format!(
                "the fitted tensor has {} basis functions but the orbitals have {nbf} and {}",
                fitted.nbf,
                ket.coefficients.rows()
            ),
        });
    }
    let nocc = bra.occupied.saturating_sub(bra.active);
    let nvir = bra.coefficients.cols().saturating_sub(bra.occupied);
    let nocc_ket = ket.occupied.saturating_sub(ket.active);
    let nvir_ket = ket.coefficients.cols().saturating_sub(ket.occupied);
    if nocc == 0 || nvir == 0 || nocc_ket == 0 || nvir_ket == 0 {
        return Ok(OvOv {
            nocc,
            nvir,
            nocc_ket,
            nvir_ket,
            data: Vec::new(),
        });
    }
    let budget = |elements: usize| -> Result<()> {
        let bytes = (elements * size_of::<f64>()) as u64;
        if bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }
        Ok(())
    };
    budget(fitted.naux * (nocc * nvir + nocc_ket * nvir_ket))?;
    let half_bra = half_transform(ctx, fitted, bra, nocc, nvir)?;
    let half_ket = half_transform(ctx, fitted, ket, nocc_ket, nvir_ket)?;

    // ── (ia|jb) = Σ_P B^P_ia B^P_jb, one task per ia row ──────────────────
    budget(nocc * nvir * nocc_ket * nvir_ket)?;
    ctx.check_cancelled()?;
    // One product, `(ov) × naux` by `naux × (ov)'`: each element the
    // ascending chain `acc + x·y` over P from `+0.0`, which `Order::Serial`
    // reproduces to the bit for up to `reduce::TILE` auxiliary functions (the
    // per-row loop this replaced on 2026-11-01).
    let ket_len = nocc_ket * nvir_ket;
    let bra_len = nocc * nvir;
    let mut data = vec![0.0; bra_len * ket_len];
    gemm::gemm_par(
        Order::Serial,
        Mode::Overwrite,
        Op::T,
        MatRef::new(&half_bra, fitted.naux, bra_len, bra_len)?,
        Op::N,
        MatRef::new(&half_ket, fitted.naux, ket_len, ket_len)?,
        MatMut::new(&mut data, bra_len, ket_len, ket_len)?,
    )?;
    ctx.check_cancelled()?;
    Ok(OvOv {
        nocc,
        nvir,
        nocc_ket,
        nvir_ket,
        data,
    })
}

/// `B^P_ia` for one orbital set: `naux × nocc × nvir`, one task per auxiliary
/// function writing its own slab.
fn half_transform(
    ctx: &Ctx,
    fitted: &Fitted,
    set: OrbitalSet<'_>,
    nocc: usize,
    nvir: usize,
) -> Result<Vec<f64>> {
    let nbf = set.coefficients.rows();
    let occ = gather(set.coefficients, set.active..set.occupied);
    let vir = gather(set.coefficients, set.occupied..set.coefficients.cols());
    let stride = nbf * nbf;
    ctx.check_cancelled()?;
    // Two products per auxiliary function, each element an ascending chain
    // from `+0.0` over the contracted basis index: `Order::Serial` is the
    // loop pair this replaced (2026-11-01) bit for bit.
    let mut half = vec![0.0; fitted.naux * nocc * nvir];
    half.par_chunks_mut(nocc * nvir)
        .enumerate()
        .try_for_each_init(
            || vec![0.0; nocc * nbf],
            |t, (p, slab)| -> Result<()> {
                ctx.check_cancelled()?;
                let block = &fitted.b[p * stride..(p + 1) * stride];
                // t[i][ν] = Σ_μ C_μi B^P_μν
                gemm::gemm(
                    Order::Serial,
                    Mode::Overwrite,
                    Op::T,
                    MatRef::new(&occ, nbf, nocc, nocc)?,
                    Op::N,
                    MatRef::new(block, nbf, nbf, nbf)?,
                    MatMut::new(t, nocc, nbf, nbf)?,
                )?;
                // B^P_ia = Σ_ν t[i][ν] C_νa
                gemm::gemm(
                    Order::Serial,
                    Mode::Overwrite,
                    Op::N,
                    MatRef::new(t, nocc, nbf, nbf)?,
                    Op::N,
                    MatRef::new(&vir, nbf, nvir, nvir)?,
                    MatMut::new(slab, nocc, nvir, nvir)?,
                )?;
                Ok(())
            },
        )?;
    Ok(half)
}

/// Transform the AO integrals into the **full** `(pq|rs)` MO block.
///
/// Where [`occupied_virtual`] keeps the one block MP2 needs, this keeps all of
/// them: an `nmo⁴` array in chemists' notation, the form a second-quantized
/// Hamiltonian is written in.
///
/// # Why the whole array, when the point of `occupied_virtual` is not to
///
/// `λ`, the coefficient one-norm that dominates every qubitization resource
/// estimate, is a sum over *every* index quartet — occupied and virtual alike.
/// There is no sub-block that suffices, because λ is a statement about the
/// Hamiltonian rather than about a correlation energy.
///
/// That makes this `O(N⁵)` in time and `O(N⁴)` in memory with no saving
/// available, which is a real limit rather than an implementation shortcoming:
/// a resource estimate for a system too large to hold `nmo⁴` doubles needs
/// integral-direct or factorized construction, and refusing on the memory
/// budget is the honest failure.
///
/// The four quarter-transformations run on the tensor crate's blocked
/// product (`full_blocked`) in its serial order, which reproduces the
/// scalar loops they replaced on 2026-11-15 bit for bit (asserted by test),
/// on any number of threads.
///
/// Empty targets return an empty tensor after input validation and cancellation
/// checks. A zero-row source returns a budget-checked zero tensor of size `nmo⁴`.
/// Returned storage has admission-only ownership, not a retained budget lease.
///
/// # Errors
/// Returns [`QError::Numeric`] if `eri` is not `nbf⁴` or an empty shape overflows,
/// [`QError::MemoryExceeded`]
/// if an intermediate exceeds the budget, and [`QError::Cancelled`] on
/// cancellation.
pub fn full(ctx: &Ctx, eri: &[f64], coefficients: &Matrix<f64>) -> Result<Vec<f64>> {
    let nbf = coefficients.rows();
    let nmo = coefficients.cols();
    let source_len = nbf.checked_pow(4).ok_or_else(|| QError::Numeric {
        operation: "ao2mo/full".into(),
        message: "source fourth-power shape overflow".into(),
    })?;
    if eri.len() != source_len {
        return Err(QError::Numeric {
            operation: "ao2mo/full".into(),
            message: format!(
                "the integral array holds {} elements, not nbf^4 = {}",
                eri.len(),
                source_len
            ),
        });
    }
    if nbf == 0 || nmo == 0 {
        return empty_full(ctx, nmo);
    }

    let all = gather(coefficients, 0..nmo);
    full_blocked(ctx, eri, nbf, nmo, &all, &all)
}

/// Orbitals transformed per task in the first quarter of [`full_blocked`]:
/// the blocked kernel's register rows, so a task's product has no padding.
const FIRST_QUARTER_ROWS: usize = 4;

/// `(pq|rs)` with `p, q` over the `n` columns of `bra` and `r, s` over those
/// of `ket`, each row-major `nbf × n`: layout `[p, q, r, s]`. [`full`] is
/// this with one orbital set on both sides; the unrestricted coupled-cluster
/// mixed-spin block is it with two.
///
/// Four quarter-transformations, `(μν|λσ) → (pν|λσ) → (pq|λσ) → (pq|rσ) →
/// (pq|rs)`, the last two fused over the pair `(p, q)` so that no
/// `n²·n·nbf` intermediate is written. Each is a product of the tensor
/// crate's blocked kernel in [`Order::Serial`]: every element is one chain
/// `acc + c·x` from `+0.0` over the contracted index, ascending, with a
/// separate multiply and add. That is, element for element, the arithmetic
/// of the scalar loops this function ran until 2026-11-15 (kept as the test
/// reference `tests::scalar`), so the integrals are the same bits at
/// matrix-product speed. The last quarter multiplies `half · C` where the
/// loop had `C · half`; each term is one IEEE product, which commutes
/// exactly. The identity holds while a sum has at most
/// [`qemicore_tensor::reduce::TILE`] terms, and a dense `nbf⁴` array over
/// more basis functions than that (8.8 TB) does not exist.
///
/// # Determinism
/// Each pass writes disjoint slabs and the kernel's blocking never touches
/// an element's chain, so the result does not depend on the thread count.
///
/// # Memory
/// Admitted one by one against the budget, exactly as the scalar loops
/// were: `n·nbf³`, then `n²·nbf²` beside it, then the result `n⁴` beside
/// that. Each worker also holds `n·nbf` doubles for the fused half
/// transform — the scalar loop allocated the same array once per `(p, q)`
/// task — and the kernel's packing buffers, at most
/// `(min(n, 96) + 128)·min(nbf, 256) + min(n, 96)·128` doubles (0.53 MiB)
/// whatever the problem size. Neither reaches the budget's accounting
/// threshold on its own, and neither is admitted, as before.
///
/// # Errors
/// Returns [`QError::Numeric`] if `eri` is not `nbf⁴` or the orbitals are
/// not `nbf × n`, [`QError::MemoryExceeded`] if an intermediate exceeds the
/// budget, and [`QError::Cancelled`] on cancellation.
pub(crate) fn full_blocked(
    ctx: &Ctx,
    eri: &[f64],
    nbf: usize,
    n: usize,
    bra: &[f64],
    ket: &[f64],
) -> Result<Vec<f64>> {
    if nbf.checked_pow(4) != Some(eri.len())
        || nbf.checked_mul(n) != Some(bra.len())
        || ket.len() != bra.len()
    {
        return Err(QError::Numeric {
            operation: "ao2mo/full".into(),
            message: format!(
                "{} integrals and {} + {} coefficients for {nbf} basis functions and {n} \
                 orbitals",
                eri.len(),
                bra.len(),
                ket.len()
            ),
        });
    }
    if nbf == 0 || n == 0 {
        return empty_full(ctx, n);
    }
    let square = nbf * nbf;
    let cube = square * nbf;
    let budget = |elements: usize| -> Result<()> {
        let bytes = (elements * size_of::<f64>()) as u64;
        if bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }
        Ok(())
    };
    let integrals = MatRef::new(eri, nbf, cube, cube)?;

    // (μν|λσ) → (pν|λσ), a few orbitals `p` per task.
    budget(n * cube)?;
    ctx.check_cancelled()?;
    let mut first = vec![0.0; n * cube];
    first
        .par_chunks_mut(FIRST_QUARTER_ROWS * cube)
        .enumerate()
        .try_for_each(|(chunk, slab)| -> Result<()> {
            ctx.check_cancelled()?;
            let count = slab.len() / cube;
            // Columns `p0..p0 + count` of the coefficients: a strided view.
            let orbitals = MatRef::new(&bra[chunk * FIRST_QUARTER_ROWS..], nbf, count, n)?;
            gemm::gemm(
                Order::Serial,
                Mode::Overwrite,
                Op::T,
                orbitals,
                Op::N,
                integrals,
                MatMut::new(slab, count, cube, cube)?,
            )
        })?;

    // (pν|λσ) → (pq|λσ)
    budget(n * n * square)?;
    ctx.check_cancelled()?;
    let orbitals = MatRef::new(bra, nbf, n, n)?;
    let mut second = vec![0.0; n * n * square];
    second
        .par_chunks_mut(n * square)
        .zip(first.par_chunks(cube))
        .try_for_each(|(slab, source)| -> Result<()> {
            ctx.check_cancelled()?;
            gemm::gemm(
                Order::Serial,
                Mode::Overwrite,
                Op::T,
                orbitals,
                Op::N,
                MatRef::new(source, nbf, square, square)?,
                MatMut::new(slab, n, square, square)?,
            )
        })?;
    drop(first);

    // (pq|λσ) → (pq|rσ) → (pq|rs), fused over the pair (p, q).
    budget(n.pow(4))?;
    ctx.check_cancelled()?;
    let orbitals = MatRef::new(ket, nbf, n, n)?;
    let mut out = vec![0.0; n.pow(4)];
    out.par_chunks_mut(n * n)
        .zip(second.par_chunks(square))
        .try_for_each_init(
            || vec![0.0; n * nbf],
            |half, (slab, source)| -> Result<()> {
                ctx.check_cancelled()?;
                gemm::gemm(
                    Order::Serial,
                    Mode::Overwrite,
                    Op::T,
                    orbitals,
                    Op::N,
                    MatRef::new(source, nbf, nbf, nbf)?,
                    MatMut::new(half, n, nbf, nbf)?,
                )?;
                gemm::gemm(
                    Order::Serial,
                    Mode::Overwrite,
                    Op::N,
                    MatRef::new(half, n, nbf, nbf)?,
                    Op::N,
                    orbitals,
                    MatMut::new(slab, n, n, n)?,
                )
            },
        )?;
    Ok(out)
}

// No chunk iterator accepts a zero chunk width. A zero-row linear map still
// has nmo^4 zero entries; zero columns have no entries. Keep admission-only
// output ownership, as on the nonempty path, and refuse impossible allocations.
fn empty_full(ctx: &Ctx, nmo: usize) -> Result<Vec<f64>> {
    ctx.check_cancelled()?;
    let bytes = nmo
        .checked_pow(4)
        .and_then(|len| len.checked_mul(size_of::<f64>()))
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| QError::Numeric {
            operation: "ao2mo/full".into(),
            message: "empty-source output shape exceeds addressable storage".into(),
        })?;
    if bytes as u64 >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
        ctx.memory().check(bytes as u64)?;
    }
    Ok(vec![0.0; bytes / size_of::<f64>()])
}

/// Transform the one-electron matrix into the MO basis: `h_pq = Cᵀ h C`.
///
/// Trivial next to [`full`] and here for the same reason: a second-quantized
/// Hamiltonian needs both halves, and a caller assembling one from an MO
/// two-body array and an *AO* one-body matrix would get a plausible wrong
/// answer rather than a dimension error whenever `nbf == nmo`.
///
/// # Errors
/// Returns [`QError::Numeric`] if the matrices do not conform.
pub fn one_electron(h: &Matrix<f64>, coefficients: &Matrix<f64>) -> Result<Matrix<f64>> {
    let nbf = coefficients.rows();
    let nmo = coefficients.cols();
    if h.rows() != nbf || h.cols() != nbf {
        return Err(QError::Numeric {
            operation: "ao2mo/one_electron".into(),
            message: format!(
                "the one-electron matrix is {}x{}, not {nbf}x{nbf}",
                h.rows(),
                h.cols()
            ),
        });
    }
    let mut out = Matrix::zeros(nmo, nmo);
    for p in 0..nmo {
        for q in 0..nmo {
            // Summed in index order, so the result is a function of the inputs
            // alone rather than of how the work was scheduled.
            let mut acc = 0.0;
            for mu in 0..nbf {
                for nu in 0..nbf {
                    acc += coefficients.get(mu, p) * h.get(mu, nu) * coefficients.get(nu, q);
                }
            }
            out.set(p, q, acc);
        }
    }
    Ok(out)
}

/// A contiguous `nbf × count` row-major copy of a column range.
fn gather(coefficients: &Matrix<f64>, columns: std::ops::Range<usize>) -> Vec<f64> {
    let nbf = coefficients.rows();
    let count = columns.len();
    let mut out = vec![0.0; nbf * count];
    for (slot, column) in columns.enumerate() {
        for mu in 0..nbf {
            out[mu * count + slot] = coefficients.get(mu, column);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A direct `O(N⁸)` transformation, for the staged one to be checked against.
    ///
    /// Unusably slow and obviously correct — which is exactly what an oracle
    /// should be. The staged version's whole reason to exist is that this one is
    /// unaffordable, so nothing but a tiny case can compare them, and a tiny
    /// case is enough: the staging is index bookkeeping, and bookkeeping either
    /// works for every size or for none.
    fn direct(eri: &[f64], c: &Matrix<f64>, occupied: usize, active: usize) -> Vec<f64> {
        let nbf = c.rows();
        let nocc = occupied - active;
        let nvir = c.cols() - occupied;
        let mut out = vec![0.0; nocc * nvir * nocc * nvir];
        for i in 0..nocc {
            for a in 0..nvir {
                for j in 0..nocc {
                    for b in 0..nvir {
                        let mut acc = 0.0;
                        for mu in 0..nbf {
                            for nu in 0..nbf {
                                for lambda in 0..nbf {
                                    for sigma in 0..nbf {
                                        acc += c.get(mu, active + i)
                                            * c.get(nu, occupied + a)
                                            * c.get(lambda, active + j)
                                            * c.get(sigma, occupied + b)
                                            * eri[((mu * nbf + nu) * nbf + lambda) * nbf + sigma];
                                    }
                                }
                            }
                        }
                        out[((i * nvir + a) * nocc + j) * nvir + b] = acc;
                    }
                }
            }
        }
        out
    }

    /// A reproducible pseudo-random AO integral array with the right symmetry.
    ///
    /// Chemists' notation is symmetric under `μ↔ν`, `λ↔σ` and `(μν)↔(λσ)`, and
    /// the transformation must respect that. Random *asymmetric* data would let
    /// an index transposition pass.
    fn fixture(nbf: usize) -> (Vec<f64>, Matrix<f64>) {
        let value = |a: usize, b: usize| ((a * 7 + b * 13) % 11) as f64 / 11.0 - 0.5;
        let mut eri = vec![0.0; nbf.pow(4)];
        for mu in 0..nbf {
            for nu in 0..nbf {
                for lambda in 0..nbf {
                    for sigma in 0..nbf {
                        let (p, q) = (
                            mu.min(nu) * nbf + mu.max(nu),
                            lambda.min(sigma) * nbf + lambda.max(sigma),
                        );
                        eri[((mu * nbf + nu) * nbf + lambda) * nbf + sigma] =
                            value(p.min(q), p.max(q));
                    }
                }
            }
        }
        let mut c = Matrix::zeros(nbf, nbf);
        for mu in 0..nbf {
            for p in 0..nbf {
                c.set(mu, p, ((mu * 5 + p * 3) % 7) as f64 / 7.0 - 0.4);
            }
        }
        (eri, c)
    }

    /// The scalar four-quarter transformation [`full_blocked`] replaced on
    /// 2026-11-15, loop for loop: `(pq|rs)` with `p, q` over the `n` columns
    /// of `bra` and `r, s` over those of `ket`, each row-major `nbf × n`.
    ///
    /// With `bra` and `ket` the same gathered matrix this is the body
    /// [`full`] ran, statement for statement — every sum starts at `0.0`
    /// and adds `c · x` over the contracted index, ascending — and it is
    /// kept as the reference the blocked route must reproduce to the bit.
    fn scalar(eri: &[f64], nbf: usize, n: usize, bra: &[f64], ket: &[f64]) -> Vec<f64> {
        // (μν|λσ) → (pν|λσ)
        let mut step = vec![0.0; n * nbf.pow(3)];
        for (p, slab) in step.chunks_mut(nbf.pow(3)).enumerate() {
            for nu in 0..nbf {
                for lambda in 0..nbf {
                    for sigma in 0..nbf {
                        let mut acc = 0.0;
                        for mu in 0..nbf {
                            acc += bra[mu * n + p]
                                * eri[((mu * nbf + nu) * nbf + lambda) * nbf + sigma];
                        }
                        slab[(nu * nbf + lambda) * nbf + sigma] = acc;
                    }
                }
            }
        }

        // (pν|λσ) → (pq|λσ)
        let mut step2 = vec![0.0; n * n * nbf * nbf];
        for (p, slab) in step2.chunks_mut(n * nbf * nbf).enumerate() {
            let source = &step[p * nbf.pow(3)..(p + 1) * nbf.pow(3)];
            for q in 0..n {
                for lambda in 0..nbf {
                    for sigma in 0..nbf {
                        let mut acc = 0.0;
                        for nu in 0..nbf {
                            acc += bra[nu * n + q] * source[(nu * nbf + lambda) * nbf + sigma];
                        }
                        slab[(q * nbf + lambda) * nbf + sigma] = acc;
                    }
                }
            }
        }

        // (pq|λσ) → (pq|rσ) → (pq|rs)
        let mut out = vec![0.0; n.pow(4)];
        for (pq, slab) in out.chunks_mut(n * n).enumerate() {
            let source = &step2[pq * nbf * nbf..(pq + 1) * nbf * nbf];
            let mut half = vec![0.0; n * nbf];
            for r in 0..n {
                for sigma in 0..nbf {
                    let mut acc = 0.0;
                    for lambda in 0..nbf {
                        acc += ket[lambda * n + r] * source[lambda * nbf + sigma];
                    }
                    half[r * nbf + sigma] = acc;
                }
            }
            for r in 0..n {
                for s in 0..n {
                    let mut acc = 0.0;
                    for sigma in 0..nbf {
                        acc += ket[sigma * n + s] * half[r * nbf + sigma];
                    }
                    slab[r * n + s] = acc;
                }
            }
        }
        out
    }

    /// Numbers in `(−1, 1)`, the same for the same seed, with exact zeros
    /// and negative zeros mixed in so that signed-zero sums are exercised.
    fn noise(seed: u64, count: usize) -> Vec<f64> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                match (state >> 59) & 31 {
                    0 => 0.0,
                    1 => -0.0,
                    _ => ((state >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0,
                }
            })
            .collect()
    }

    fn pooled<R: Send>(threads: usize, work: impl FnOnce() -> R + Send) -> R {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(work)
    }

    /// [`full`] is the scalar loops it replaced, to the bit, on 1, 2 and 8
    /// threads: square and rectangular coefficient blocks (fewer orbitals
    /// than basis functions, as an active window is, and more), orbital
    /// counts on both sides of a whole first-quarter task, one basis
    /// function, and integrals with no permutational symmetry at all, so
    /// that no index of the blocked route can be standing in for another.
    #[test]
    fn the_blocked_full_transform_is_the_scalar_one_to_the_bit() {
        let ctx = Ctx::new();
        for (case, (nbf, n)) in [
            (1_usize, 1_usize),
            (2, 5),
            (5, 4),
            (6, 3),
            (7, 6),
            (9, 9),
            (11, 2),
            (10, 13),
        ]
        .into_iter()
        .enumerate()
        {
            let eri = noise(17 + case as u64, nbf.pow(4));
            let coefficients =
                Matrix::from_col_major(nbf, n, noise(101 + case as u64, nbf * n)).expect("c");
            let rows = gather(&coefficients, 0..n);
            let want = scalar(&eri, nbf, n, &rows, &rows);
            for threads in [1, 2, 8] {
                let got = pooled(threads, || full(&ctx, &eri, &coefficients).expect("full"));
                assert_bits(&got, &want, &format!("nbf={nbf} n={n}, {threads} threads"));
            }
        }
    }

    /// The same on the symmetric fixture and on a sub-block of its columns:
    /// the integrals a real calculation hands over, where a bra-ket
    /// transposition would be invisible to random data's opposite.
    #[test]
    fn the_blocked_full_transform_of_an_orbital_window_is_the_scalar_one_to_the_bit() {
        let ctx = Ctx::new();
        let nbf = 8;
        let (eri, c) = fixture(nbf);
        for window in [0..nbf, 1..nbf, 2..5, 7..8] {
            let n = window.len();
            let rows = gather(&c, window.clone());
            let mut block = Matrix::zeros(nbf, n);
            for mu in 0..nbf {
                for (slot, column) in window.clone().enumerate() {
                    block.set(mu, slot, c.get(mu, column));
                }
            }
            let want = scalar(&eri, nbf, n, &rows, &rows);
            for threads in [1, 2, 8] {
                let got = pooled(threads, || full(&ctx, &eri, &block).expect("full"));
                assert_bits(
                    &got,
                    &want,
                    &format!("window {window:?}, {threads} threads"),
                );
            }
        }
    }

    /// With different orbital sets on the two pairs — the unrestricted
    /// mixed-spin block — the blocked route is still the scalar loops to the
    /// bit, on 1, 2 and 8 threads.
    #[test]
    fn the_blocked_two_set_transform_is_the_scalar_one_to_the_bit() {
        let ctx = Ctx::new();
        for (case, (nbf, n)) in [(1_usize, 1_usize), (4, 6), (6, 3), (7, 7), (9, 5)]
            .into_iter()
            .enumerate()
        {
            let eri = noise(41 + case as u64, nbf.pow(4));
            let bra = noise(211 + case as u64, nbf * n);
            let ket = noise(307 + case as u64, nbf * n);
            let want = scalar(&eri, nbf, n, &bra, &ket);
            for threads in [1, 2, 8] {
                let got = pooled(threads, || {
                    full_blocked(&ctx, &eri, nbf, n, &bra, &ket).expect("blocked")
                });
                assert_bits(&got, &want, &format!("nbf={nbf} n={n}, {threads} threads"));
            }
        }
    }

    /// The blocked route refuses what does not fit together, checks the
    /// budget for each of its three arrays and stops when cancelled.
    #[test]
    fn the_blocked_transform_refuses_misfits_budgets_and_cancellation() {
        let ctx = Ctx::new();
        let c = [0.5; 6];
        for (eri, bra, ket) in [
            (&[0.0; 80][..], &c[..], &c[..]),
            (&[0.0; 81][..], &c[..], &c[..4]),
            (&[0.0; 81][..], &c[..4], &c[..4]),
        ] {
            assert_eq!(
                full_blocked(&ctx, eri, 3, 2, bra, ket)
                    .expect_err("misfit")
                    .code(),
                "NUMERIC"
            );
        }
        assert!(
            full_blocked(&ctx, &[], 0, 0, &[], &[])
                .expect("nothing")
                .is_empty()
        );
        assert_eq!(
            full_blocked(&ctx, &[], 0, 2, &[], &[]).expect("zeros"),
            vec![0.0; 16]
        );

        // 20 functions, 20 orbitals: every array is 1.28 MB, above the
        // accounting threshold, and a 1 MiB budget admits none of them.
        let nbf = 20_usize;
        let eri = noise(5, nbf.pow(4));
        let orbitals = noise(6, nbf * nbf);
        let small = Ctx::new().with_memory_limit(1 << 20);
        assert_eq!(
            full_blocked(&small, &eri, nbf, nbf, &orbitals, &orbitals)
                .expect_err("budget")
                .code(),
            "MEM_EXCEEDED"
        );
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert_eq!(
            full_blocked(&cancelled, &eri, nbf, nbf, &orbitals, &orbitals)
                .expect_err("cancelled")
                .code(),
            "CANCELLED"
        );
    }

    /// The full transform, checked against a direct `O(N^8)` contraction.
    ///
    /// The staged version is four passes of an identity that one pass computes
    /// naively, so the naive one is an independent oracle rather than a
    /// restatement — which is what makes this different from comparing the code
    /// to itself.
    #[test]
    fn the_full_transform_matches_a_direct_contraction() {
        for nbf in [3, 4, 5] {
            let (eri, c) = fixture(nbf);
            let staged = full(&Ctx::new(), &eri, &c).expect("transform");
            let nmo = c.cols();
            assert_eq!(staged.len(), nmo.pow(4));

            for p in 0..nmo {
                for q in 0..nmo {
                    for r in 0..nmo {
                        for s in 0..nmo {
                            let mut want = 0.0;
                            for mu in 0..nbf {
                                for nu in 0..nbf {
                                    for lambda in 0..nbf {
                                        for sigma in 0..nbf {
                                            want += c.get(mu, p)
                                                * c.get(nu, q)
                                                * c.get(lambda, r)
                                                * c.get(sigma, s)
                                                * eri[((mu * nbf + nu) * nbf + lambda) * nbf
                                                    + sigma];
                                        }
                                    }
                                }
                            }
                            let got = staged[((p * nmo + q) * nmo + r) * nmo + s];
                            assert!(
                                (got - want).abs() < 1e-11,
                                "nbf={nbf} ({p}{q}|{r}{s}): {got} vs {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The full transform agrees with `occupied_virtual` on their shared block.
    ///
    /// Two independent routes to the same numbers. This is the test that would
    /// catch an index-ordering mistake in either one: a transposed pair in the
    /// full array is invisible against a direct contraction written with the
    /// same transposition, but it cannot survive agreeing with a differently
    /// staged implementation.
    #[test]
    fn the_full_and_partial_transforms_agree_where_they_overlap() {
        let nbf = 5;
        let occupied = 2;
        let (eri, c) = fixture(nbf);
        let nmo = c.cols();
        let nvir = nmo - occupied;

        let all = full(&Ctx::new(), &eri, &c).expect("full");
        let ovov = occupied_virtual(&Ctx::new(), &eri, &c, occupied, 0).expect("ovov");

        for i in 0..occupied {
            for a in 0..nvir {
                for j in 0..occupied {
                    for b in 0..nvir {
                        let from_full =
                            all[((i * nmo + (occupied + a)) * nmo + j) * nmo + (occupied + b)];
                        let from_ovov = ovov.data[((i * nvir + a) * occupied + j) * nvir + b];
                        assert!(
                            (from_full - from_ovov).abs() < 1e-11,
                            "({i}{a}|{j}{b}): {from_full} vs {from_ovov}"
                        );
                    }
                }
            }
        }
    }

    /// The full transform is bitwise identical across thread counts.
    #[test]
    fn the_full_transform_is_thread_count_independent() {
        let (eri, c) = fixture(5);
        let reference = full(&Ctx::new(), &eri, &c).expect("transform");
        for threads in [1_usize, 2, 3, 7] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool");
            let got = pool.install(|| full(&Ctx::new(), &eri, &c).expect("transform"));
            assert_eq!(
                got, reference,
                "the full transform differed at {threads} threads"
            );
        }
    }

    /// Eightfold permutational symmetry survives the transform.
    ///
    /// `(pq|rs)` equals seven other orderings for real orbitals. It is a
    /// property of the integrals rather than of this code, so it holds only if
    /// every index was contracted with the coefficient column it was supposed
    /// to be — which is exactly the mistake a dimension check cannot see, since
    /// all four extents are `nmo`.
    #[test]
    fn the_transformed_integrals_keep_their_permutational_symmetry() {
        let nbf = 4;
        let (eri, c) = fixture(nbf);
        let nmo = c.cols();
        let all = full(&Ctx::new(), &eri, &c).expect("transform");
        let at = |p: usize, q: usize, r: usize, s: usize| all[((p * nmo + q) * nmo + r) * nmo + s];

        for p in 0..nmo {
            for q in 0..nmo {
                for r in 0..nmo {
                    for s in 0..nmo {
                        let reference = at(p, q, r, s);
                        for (a, b, x, y) in [
                            (q, p, r, s),
                            (p, q, s, r),
                            (q, p, s, r),
                            (r, s, p, q),
                            (s, r, p, q),
                            (r, s, q, p),
                            (s, r, q, p),
                        ] {
                            assert!(
                                (at(a, b, x, y) - reference).abs() < 1e-11,
                                "({p}{q}|{r}{s}) != ({a}{b}|{x}{y})"
                            );
                        }
                    }
                }
            }
        }
    }

    /// `Cᵀ h C` for the one-electron matrix, against a direct evaluation.
    #[test]
    fn the_one_electron_transform_matches_a_direct_one() {
        let nbf = 4;
        let (_, c) = fixture(nbf);
        let mut h = Matrix::zeros(nbf, nbf);
        for mu in 0..nbf {
            for nu in 0..nbf {
                // Symmetric, as a one-electron matrix is.
                let value = ((mu + 1) * (nu + 1)) as f64 / 11.0;
                h.set(mu, nu, value);
                h.set(nu, mu, value);
            }
        }
        let got = one_electron(&h, &c).expect("transform");
        let nmo = c.cols();
        for p in 0..nmo {
            for q in 0..nmo {
                let mut want = 0.0;
                for mu in 0..nbf {
                    for nu in 0..nbf {
                        want += c.get(mu, p) * h.get(mu, nu) * c.get(nu, q);
                    }
                }
                assert!((got.get(p, q) - want).abs() < 1e-12, "({p},{q})");
            }
        }
        // A symmetric matrix stays symmetric under a congruence transform, and
        // that is a property no index mistake preserves.
        for p in 0..nmo {
            for q in 0..nmo {
                assert!((got.get(p, q) - got.get(q, p)).abs() < 1e-12);
            }
        }
    }

    /// A one-electron matrix of the wrong size is refused, not broadcast.
    #[test]
    fn a_mismatched_one_electron_matrix_is_refused() {
        let (_, c) = fixture(4);
        let wrong = Matrix::<f64>::zeros(3, 3);
        assert_eq!(
            one_electron(&wrong, &c).expect_err("must refuse").code(),
            "NUMERIC"
        );
    }

    #[test]
    fn the_staged_transform_matches_the_direct_one() {
        for (nbf, occupied) in [(4, 2), (5, 2), (6, 3)] {
            let (eri, c) = fixture(nbf);
            let staged = occupied_virtual(&Ctx::new(), &eri, &c, occupied, 0).expect("transform");
            let want = direct(&eri, &c, occupied, 0);
            assert_eq!(staged.data.len(), want.len(), "nbf={nbf}");
            for (index, (got, expected)) in staged.data.iter().zip(&want).enumerate() {
                assert!(
                    (got - expected).abs() < 1e-12,
                    "nbf={nbf} element {index}: {got} vs {expected}"
                );
            }
        }
    }

    /// Freezing an orbital removes it, and shifts nothing else.
    ///
    /// The `(ia|jb)` block of a frozen calculation must equal the corresponding
    /// sub-block of the unfrozen one — same integrals, fewer of them. An
    /// off-by-one in the `active` offset would produce a block that is the right
    /// *size* and holds the wrong orbitals, which no dimension check can see.
    #[test]
    fn freezing_a_core_orbital_selects_a_sub_block() {
        let (eri, c) = fixture(6);
        let all = occupied_virtual(&Ctx::new(), &eri, &c, 3, 0).expect("all electron");
        let frozen = occupied_virtual(&Ctx::new(), &eri, &c, 3, 1).expect("frozen core");
        assert_eq!((frozen.nocc, frozen.nvir), (2, 3));

        for i in 0..frozen.nocc {
            for a in 0..frozen.nvir {
                for j in 0..frozen.nocc {
                    for b in 0..frozen.nvir {
                        let want = all.get(i + 1, a, j + 1, b);
                        let got = frozen.get(i, a, j, b);
                        assert!(
                            (got - want).abs() < 1e-12,
                            "({i}{a}|{j}{b}): {got} vs {want}"
                        );
                    }
                }
            }
        }
    }

    /// `(ia|jb) = (jb|ia)`: the transformed block inherits the AO symmetry.
    ///
    /// Free to check and it catches a whole class of index transposition that
    /// the oracle above would only catch if the fixture happened to break it.
    #[test]
    fn the_transformed_block_keeps_the_pair_symmetry() {
        let (eri, c) = fixture(6);
        let g = occupied_virtual(&Ctx::new(), &eri, &c, 3, 0).expect("transform");
        for i in 0..g.nocc {
            for a in 0..g.nvir {
                for j in 0..g.nocc {
                    for b in 0..g.nvir {
                        let (x, y) = (g.get(i, a, j, b), g.get(j, b, i, a));
                        assert!((x - y).abs() < 1e-12, "({i}{a}|{j}{b}) != ({j}{b}|{i}{a})");
                    }
                }
            }
        }
    }

    /// Bitwise identical at one thread and at many.
    #[test]
    fn the_transform_is_thread_count_independent() {
        let (eri, c) = fixture(6);
        let reference = occupied_virtual(&Ctx::new(), &eri, &c, 3, 0).expect("transform");
        for threads in [1_usize, 2, 3, 7] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool");
            let got = pool
                .install(|| occupied_virtual(&Ctx::new(), &eri, &c, 3, 0))
                .expect("transform");
            for (index, (a, b)) in got.data.iter().zip(&reference.data).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{threads} threads, element {index}: {a} vs {b}"
                );
            }
        }
    }

    fn assert_bits(got: &[f64], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: lengths");
        for (index, (a, b)) in got.iter().zip(want).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{what}, element {index}: {a} vs {b}"
            );
        }
    }

    /// The packed transform is the full-array one to the bit: restricted,
    /// frozen-core, and with different orbital sets on the two pairs.
    #[test]
    fn the_packed_transform_is_bitwise_the_full_array_one() {
        let (eri, c) = fixture(7);
        let packed = PackedEri::pack(7, &eri).expect("pack");
        assert_bits(packed.full(), &eri, "fixture round trip");
        let ctx = Ctx::new();
        for (occupied, active) in [(3, 0), (3, 1), (1, 0)] {
            let full = occupied_virtual(&ctx, &eri, &c, occupied, active).expect("full");
            let got = occupied_virtual_packed(&ctx, &packed, &c, occupied, active).expect("packed");
            assert_bits(&got.data, &full.data, "restricted");
        }
        let mut other = c.clone();
        for mu in 0..7 {
            for p in 0..7 {
                other.set(mu, p, c.get(mu, p) * 0.9 + ((mu + 2 * p) % 5) as f64 * 0.03);
            }
        }
        let bra = OrbitalSet {
            coefficients: &c,
            occupied: 3,
            active: 0,
        };
        let ket = OrbitalSet {
            coefficients: &other,
            occupied: 2,
            active: 0,
        };
        let full = occupied_virtual_pair(&ctx, &eri, bra, ket).expect("full");
        let got = occupied_virtual_pair_packed(&ctx, &packed, bra, ket).expect("packed");
        assert_bits(&got.data, &full.data, "mixed sets");
        for threads in [1_usize, 2, 3, 8] {
            let got = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| occupied_virtual_pair_packed(&Ctx::new(), &packed, bra, ket))
                .expect("packed");
            assert_bits(&got.data, &full.data, "thread count");
        }
        let wrong = PackedEri::pack(6, &fixture(6).0).expect("pack");
        assert!(occupied_virtual_packed(&ctx, &wrong, &c, 3, 0).is_err());
    }

    /// The same on real integrals: the native engine's packed values against
    /// its dense array, water in cc-pVDZ.
    #[test]
    fn the_packed_transform_of_native_integrals_is_bitwise_the_dense_one() {
        use qemicore_basis::BasisSet;
        use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
        use qemicore_mol::{Atom, Molecule, Point};
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water");
        let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let ctx = Ctx::new();
        let engine = MdEngine::new();
        let dense = engine
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("dense");
        let packed = engine
            .eri_packed(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("packed")
            .expect("native");
        let n = basis.n_functions();
        let mut c = Matrix::zeros(n, n);
        for mu in 0..n {
            for p in 0..n {
                c.set(mu, p, (((mu * 7 + p * 3) % 13) as f64 / 13.0 - 0.45) * 0.8);
            }
        }
        let full = occupied_virtual(&ctx, &dense, &c, 5, 1).expect("full");
        let got = occupied_virtual_packed(&ctx, &packed, &c, 5, 1).expect("packed");
        assert_bits(&got.data, &full.data, "water cc-pVDZ");
    }
}

#[cfg(test)]
pub(crate) mod fitted_tests {
    use super::*;
    use qemicore_basis::BasisSet;
    use qemicore_ints::df::fit;
    use qemicore_mol::{Atom, Molecule, Point};

    /// Water in STO-3G with the double-zeta RI set; the fitted tensor, the
    /// dense array that *is* the fitted Hamiltonian, and a coefficient matrix
    /// that is nothing special — the transform is linear algebra, and any
    /// coefficients test it.
    pub(crate) fn fixture() -> (Fitted, Vec<f64>, Matrix<f64>, usize) {
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let fitted = fit(&Ctx::new(), &basis, &auxiliary).expect("fit");
        let n = basis.n_functions();
        let mut dense = vec![0.0; n * n * n * n];
        for mu in 0..n {
            for nu in 0..n {
                for lambda in 0..n {
                    for sigma in 0..n {
                        dense[((mu * n + nu) * n + lambda) * n + sigma] =
                            fitted.integral(mu, nu, lambda, sigma);
                    }
                }
            }
        }
        let mut state = 12_345_u64;
        let mut c = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                c.set(i, j, ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5);
            }
        }
        (fitted, dense, c, n)
    }

    /// **The fitted `(ia|jb)` block equals the dense transform of the fitted
    /// Hamiltonian.** Same numbers by a different contraction, to
    /// summation-order rounding; frozen core included.
    #[test]
    fn the_fitted_block_matches_the_dense_transform_of_the_fitted_hamiltonian() {
        let ctx = Ctx::new();
        let (fitted, dense, c, _) = fixture();
        for (occupied, active) in [(5, 0), (5, 1), (3, 0)] {
            let reference = occupied_virtual(&ctx, &dense, &c, occupied, active).expect("dense");
            let got = occupied_virtual_fitted(&ctx, &fitted, &c, occupied, active).expect("fit");
            assert_eq!((got.nocc, got.nvir), (reference.nocc, reference.nvir));
            let scale = reference.data.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!(scale > 1e-3, "trivial block");
            let worst = got
                .data
                .iter()
                .zip(&reference.data)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                worst < 1e-11,
                "({occupied},{active}): blocks differ by {worst:.3e}"
            );
        }
    }

    /// Bitwise the same on one thread and on many.
    #[test]
    fn the_fitted_block_does_not_depend_on_the_thread_count() {
        let (fitted, _, c, _) = fixture();
        let build = || occupied_virtual_fitted(&Ctx::new(), &fitted, &c, 5, 0).expect("fit");
        let many = build();
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool")
            .install(build);
        assert!(
            many.data
                .iter()
                .zip(&one.data)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "thread count changed the bits"
        );
    }

    /// A tensor over a different basis size is refused, not read out of bounds.
    #[test]
    fn a_mismatched_tensor_is_refused() {
        let (fitted, _, _, n) = fixture();
        let c = Matrix::<f64>::identity(n + 1);
        assert!(matches!(
            occupied_virtual_fitted(&Ctx::new(), &fitted, &c, 2, 0),
            Err(QError::Numeric { .. })
        ));
    }
}
