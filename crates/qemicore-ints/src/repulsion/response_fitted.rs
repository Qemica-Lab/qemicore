//! The molecular-orbital blocks `(ai|bj)` and `(ab|ij)` of density-fitted
//! integrals, for a stability or response solve to hold as matrices.
//!
//! # Why
//!
//! [`super::response`] forms these blocks from exact integrals so that a
//! Hessian-vector product costs `O(o²v²)` multiply-adds. Fitted storage
//! declined, and every product of a stability analysis was a fitted exchange
//! build instead: on ethanol in def2-TZVP the analysis of a converged
//! Hartree–Fock reference took 4.6 s after an SCF of 0.3 s.
//!
//! The fitted integrals are `(μν|λσ) = Σ_P B^P_μν B^P_λσ`, so the blocks are
//! products of the factors in the orbital basis:
//!
//! ```text
//! (ai|bj) = Σ_P B^P_ai B^P_bj        (ab|ij) = Σ_P B^P_ab B^P_ij
//! ```
//!
//! # How
//!
//! One task per auxiliary function transforms its square `B^P` to
//! `[C_v C_o]ᵀ B^P [C_v C_o]` (two GEMMs) and keeps the virtual–occupied,
//! occupied–occupied and virtual–virtual blocks. The Coulomb block is then
//! one product of the virtual–occupied factors with themselves, the exchange
//! block one product of the occupied–occupied with the virtual–virtual ones,
//! scattered into the consumer's order.
//!
//! These are the blocks of the same fitted interaction the Fock builders
//! contract, summed in a different order: a solve on them agrees with the
//! density route to rounding, not bit for bit. Both storages of the factors
//! give the same bits as each other.
//!
//! # When it declines
//!
//! When the blocks and their scratch (`3 (ov)²` values) would hold more than
//! [`ADMITTED_VALUES`] and more than the factors themselves, or would not fit
//! the memory budget: the density route then answers, as before. The blocks
//! grow as the fourth power of the system and the factors as the third, so
//! this is a route for small and medium molecules.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op, Order};
use qemicore_tensor::mean_field::ResponseBlocks;
use rayon::prelude::*;

use super::Factors;

/// Values the blocks and their scratch may always take (512 MiB), whatever
/// the factors hold.
pub(super) const ADMITTED_VALUES: usize = 1 << 26;

/// The square `B^P` of auxiliary function `p`, row-major, into `square`.
fn square_of(factors: Factors<'_>, p: usize, square: &mut [f64]) {
    match factors {
        Factors::Square(fitted) => {
            let stride = fitted.nbf * fitted.nbf;
            square.copy_from_slice(&fitted.b[p * stride..(p + 1) * stride]);
        }
        Factors::Packed(fitted) => {
            let n = fitted.nbf;
            let pairs = crate::df::pair_count(n);
            let row = &fitted.b[p * pairs..(p + 1) * pairs];
            for mu in 0..n {
                for nu in 0..=mu {
                    let value = row[crate::df::pair_index(mu, nu)];
                    square[mu * n + nu] = value;
                    square[nu * n + mu] = value;
                }
            }
        }
    }
}

/// The factors in the orbital basis, one row per auxiliary function:
/// `vo[P][a + v·i]`, `oo[P][i·o + j]`, `vv[P][a·v + b]`.
fn transformed(
    ctx: &Ctx,
    factors: Factors<'_>,
    occupied: &Matrix<f64>,
    virtual_: &Matrix<f64>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let (n, naux) = match factors {
        Factors::Square(fitted) => (fitted.nbf, fitted.naux),
        Factors::Packed(fitted) => (fitted.nbf, fitted.naux),
    };
    let (o, v) = (occupied.cols(), virtual_.cols());
    let (ov, nmo) = (o * v, o + v);
    // Every orbital, virtuals first: column `p < v` is virtual `p`, column
    // `v + i` occupied `i`.
    let mut all = vec![0.0; n * nmo];
    for mu in 0..n {
        for a in 0..v {
            all[mu * nmo + a] = virtual_.get(mu, a);
        }
        for i in 0..o {
            all[mu * nmo + v + i] = occupied.get(mu, i);
        }
    }

    let mut vo = vec![0.0; naux * ov];
    let mut oo = vec![0.0; naux * o * o];
    let mut vv = vec![0.0; naux * v * v];
    vo.par_chunks_mut(ov)
        .zip(oo.par_chunks_mut(o * o))
        .zip(vv.par_chunks_mut(v * v))
        .enumerate()
        .try_for_each_init(
            || (vec![0.0; n * n], vec![0.0; n * nmo], vec![0.0; nmo * nmo]),
            |(square, half, image), (p, ((vo, oo), vv))| -> Result<()> {
                ctx.check_cancelled()?;
                square_of(factors, p, square);
                gemm::gemm(
                    Order::Fused,
                    Mode::Overwrite,
                    Op::N,
                    MatRef::new(square, n, n, n)?,
                    Op::N,
                    MatRef::new(&all, n, nmo, nmo)?,
                    MatMut::new(half, n, nmo, nmo)?,
                )?;
                gemm::gemm(
                    Order::Fused,
                    Mode::Overwrite,
                    Op::T,
                    MatRef::new(&all, n, nmo, nmo)?,
                    Op::N,
                    MatRef::new(half, n, nmo, nmo)?,
                    MatMut::new(image, nmo, nmo, nmo)?,
                )?;
                for a in 0..v {
                    for i in 0..o {
                        vo[a + v * i] = image[a * nmo + v + i];
                    }
                    vv[a * v..(a + 1) * v].copy_from_slice(&image[a * nmo..a * nmo + v]);
                }
                for i in 0..o {
                    oo[i * o..(i + 1) * o]
                        .copy_from_slice(&image[(v + i) * nmo + v..(v + i + 1) * nmo]);
                }
                Ok(())
            },
        )?;
    Ok((vo, oo, vv))
}

/// The exchange block in the consumer's order from `pairs[i·o + j][a·v + b]`:
/// `exchange[(b + v·j)·ov + a + v·i] = (ab|ij)`.
fn exchange_block(pairs: &[f64], o: usize, v: usize) -> Vec<f64> {
    let ov = o * v;
    let mut exchange = vec![0.0; ov * ov];
    exchange
        .par_chunks_mut(ov)
        .enumerate()
        .for_each(|(bj, row)| {
            let (b, j) = (bj % v, bj / v);
            for i in 0..o {
                let block = &pairs[(i * o + j) * v * v..(i * o + j + 1) * v * v];
                for a in 0..v {
                    row[a + v * i] = block[a * v + b];
                }
            }
        });
    exchange
}

/// The blocks over `occupied` and `virtual_` (functions by orbitals), or
/// `None` when they are declined (the module documentation says when).
///
/// # Errors
/// Refuses coefficient matrices whose row count is not the basis size;
/// propagates cancellation.
pub(super) fn blocks(
    ctx: &Ctx,
    factors: Factors<'_>,
    occupied: &Matrix<f64>,
    virtual_: &Matrix<f64>,
) -> Result<Option<ResponseBlocks<f64>>> {
    let (n, naux, held) = match factors {
        Factors::Square(fitted) => (fitted.nbf, fitted.naux, fitted.b.len()),
        Factors::Packed(fitted) => (fitted.nbf, fitted.naux, fitted.b.len()),
    };
    if occupied.rows() != n || virtual_.rows() != n {
        return Err(super::response::shape(format!(
            "orbitals over {} and {} functions for integrals over {n}",
            occupied.rows(),
            virtual_.rows()
        )));
    }
    let (o, v) = (occupied.cols(), virtual_.cols());
    let ov = o * v;
    if ov == 0 {
        return Ok(Some(ResponseBlocks {
            nocc: o,
            nvir: v,
            coulomb: Vec::new(),
            exchange: Vec::new(),
        }));
    }
    let nmo = o + v;
    let workers = rayon::current_num_threads();
    let Some(total) = ov
        .checked_mul(ov)
        .and_then(|e| e.checked_mul(3))
        .and_then(|e| e.checked_add(naux * (ov + o * o + v * v)))
        .and_then(|e| e.checked_add(workers * (n * n + n * nmo + nmo * nmo)))
    else {
        return Ok(None);
    };
    if total > ADMITTED_VALUES.max(held) {
        return Ok(None);
    }
    if ctx
        .memory()
        .check((total * size_of::<f64>()) as u64)
        .is_err()
    {
        return Ok(None);
    }
    ctx.check_cancelled()?;

    let (vo, oo, vv) = transformed(ctx, factors, occupied, virtual_)?;
    ctx.check_cancelled()?;

    // coulomb[bj·ov + ai] = Σ_P vo[P][ai] vo[P][bj].
    let mut coulomb = vec![0.0; ov * ov];
    gemm::gemm_par(
        Order::Fused,
        Mode::Overwrite,
        Op::T,
        MatRef::new(&vo, naux, ov, ov)?,
        Op::N,
        MatRef::new(&vo, naux, ov, ov)?,
        MatMut::new(&mut coulomb, ov, ov, ov)?,
    )?;
    drop(vo);
    ctx.check_cancelled()?;

    // pairs[i·o + j][a·v + b] = Σ_P oo[P][ij] vv[P][ab] = (ab|ij).
    let mut pairs = vec![0.0; o * o * v * v];
    gemm::gemm_par(
        Order::Fused,
        Mode::Overwrite,
        Op::T,
        MatRef::new(&oo, naux, o * o, o * o)?,
        Op::N,
        MatRef::new(&vv, naux, v * v, v * v)?,
        MatMut::new(&mut pairs, o * o, v * v, v * v)?,
    )?;
    drop((oo, vv));
    let exchange = exchange_block(&pairs, o, v);
    Ok(Some(ResponseBlocks {
        nocc: o,
        nvir: v,
        coulomb,
        exchange,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::df::{Fitted, PackedFitted, pair_count, pair_index};

    /// Symmetric factors over `n` functions and `naux` auxiliaries, in both
    /// storages.
    fn factors(n: usize, naux: usize) -> (Fitted, PackedFitted) {
        let mut square = vec![0.0; naux * n * n];
        let mut packed = vec![0.0; naux * pair_count(n)];
        for p in 0..naux {
            for mu in 0..n {
                for nu in 0..=mu {
                    #[allow(clippy::cast_precision_loss)]
                    let x = (p * 53 + mu * 17 + nu * 5) as f64;
                    let value = (0.41 * x).sin() / (1.0 + 0.05 * x);
                    square[p * n * n + mu * n + nu] = value;
                    square[p * n * n + nu * n + mu] = value;
                    packed[p * pair_count(n) + pair_index(mu, nu)] = value;
                }
            }
        }
        (
            Fitted {
                nbf: n,
                naux,
                naux_offered: naux,
                b: square,
            },
            PackedFitted {
                nbf: n,
                naux,
                naux_offered: naux,
                b: packed,
            },
        )
    }

    fn coefficients(n: usize, cols: usize, seed: f64) -> Matrix<f64> {
        let mut m = Matrix::zeros(n, cols);
        for r in 0..n {
            for c in 0..cols {
                #[allow(clippy::cast_precision_loss)]
                let x = (r * cols + c) as f64;
                m.set(r, c, (seed * x + 0.3).cos());
            }
        }
        m
    }

    /// `(pq|rs)` over orbital columns by direct sums over the fitted
    /// integrals.
    fn direct(fitted: &Fitted, cs: [&Matrix<f64>; 4], idx: [usize; 4]) -> f64 {
        let n = fitted.nbf;
        let mut acc = 0.0;
        for mu in 0..n {
            for nu in 0..n {
                for lambda in 0..n {
                    for sigma in 0..n {
                        acc += cs[0].get(mu, idx[0])
                            * cs[1].get(nu, idx[1])
                            * cs[2].get(lambda, idx[2])
                            * cs[3].get(sigma, idx[3])
                            * fitted.integral(mu, nu, lambda, sigma);
                    }
                }
            }
        }
        acc
    }

    #[test]
    fn the_blocks_are_the_fitted_integrals_over_the_orbitals() {
        let ctx = Ctx::new();
        let (n, naux, o, v) = (6, 9, 2, 3);
        let (square, packed) = factors(n, naux);
        let (co, cv) = (coefficients(n, o, 0.7), coefficients(n, v, 1.3));
        let held = blocks(&ctx, Factors::Square(&square), &co, &cv)
            .expect("blocks")
            .expect("admitted");
        let ov = o * v;
        assert_eq!((held.nocc, held.nvir), (o, v));
        for j in 0..o {
            for b in 0..v {
                for i in 0..o {
                    for a in 0..v {
                        let at = (b + v * j) * ov + a + v * i;
                        let coulomb = direct(&square, [&cv, &co, &cv, &co], [a, i, b, j]);
                        let exchange = direct(&square, [&cv, &cv, &co, &co], [a, b, i, j]);
                        assert!((held.coulomb[at] - coulomb).abs() < 1e-12);
                        assert!((held.exchange[at] - exchange).abs() < 1e-12);
                    }
                }
            }
        }
        // The packed factors give the same bits.
        let other = blocks(&ctx, Factors::Packed(&packed), &co, &cv)
            .expect("blocks")
            .expect("admitted");
        assert_eq!(held.coulomb, other.coulomb);
        assert_eq!(held.exchange, other.exchange);
        // No orbitals of one kind: empty blocks, not a refusal.
        let none = blocks(&ctx, Factors::Square(&square), &Matrix::zeros(n, 0), &cv)
            .expect("blocks")
            .expect("admitted");
        assert!(none.coulomb.is_empty());
        // Orbitals over the wrong basis are refused.
        assert!(
            blocks(
                &ctx,
                Factors::Square(&square),
                &coefficients(n + 1, o, 0.7),
                &cv
            )
            .is_err()
        );
    }
}
