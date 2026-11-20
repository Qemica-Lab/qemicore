//! Two-electron contraction.
//!
//! The Coulomb and exchange builds live here rather than in the SCF driver so
//! that the *stored* path (a dense ERI array) and the future *integral-direct*
//! path (recompute per shell quartet) share one contraction expression.
//! Writing stored-only and retrofitting direct later is a driver
//! rewrite, and direct is what makes larger systems reachable.

use rayon::prelude::*;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

/// One row of the Coulomb and exchange matrices.
///
/// Factored out so cancellation is checked **inside** the parallel closure
/// rather than only on entry. A single call is `O(n^4/2)` in total; at the
/// hundred-basis-function scale that is a fifth of a second during which an
/// entry-only check leaves the caller unable to stop the job at all. Per-row
/// granularity bounds the response to one row, `O(n^3)` — under a millisecond
/// at that size.
///
/// Being a named function also makes the check directly testable, which a
/// closure buried in a `map` is not: `row_helpers_check_cancellation` calls it
/// with a cancelled context and asserts it refuses before doing any work.
/// Tolerance for the symmetric-density precondition, relative to the largest
/// element.
const SYMMETRY_TOLERANCE: f64 = 1e-10;

/// Reject a density these builders would silently mishandle.
///
/// [`build_jk`] and [`build_g`] compute the lower triangle and mirror it, which
/// is correct only when the density is symmetric. Hand them an antisymmetric
/// density — as a complex-instability analysis naturally does — and they return
/// a symmetric matrix where the true answer is antisymmetric, with no sign that
/// anything went wrong. That happened, and it cost a debugging session; the
/// check is `O(n²)` against an `O(n⁴)` contraction, so it is free.
///
/// # Errors
/// Returns [`QError::Numeric`] when the density is not symmetric.
pub(crate) fn require_symmetric(density: &Matrix<f64>, operation: &str) -> Result<()> {
    let scale = density.max_abs().max(1.0);
    for mu in 0..density.rows() {
        for nu in 0..mu {
            if (density.get(mu, nu) - density.get(nu, mu)).abs() > SYMMETRY_TOLERANCE * scale {
                return Err(QError::Numeric {
                    operation: operation.to_string(),
                    message: format!(
                        "the density is not symmetric at ({mu},{nu}); this builder \
                         mirrors the lower triangle, so it would return a symmetric \
                         matrix for a non-symmetric input. Use \
                         `build_exchange_antisymmetric` for an antisymmetric density."
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Reject a density that is not antisymmetric, the precondition of
/// [`build_exchange_antisymmetric`] and of its fitted counterpart.
///
/// # Errors
/// Returns [`QError::Numeric`] when the density is not antisymmetric.
pub(crate) fn require_antisymmetric(density: &Matrix<f64>, operation: &str) -> Result<()> {
    let scale = density.max_abs().max(1.0);
    for mu in 0..density.rows() {
        for nu in 0..=mu {
            if (density.get(mu, nu) + density.get(nu, mu)).abs() > SYMMETRY_TOLERANCE * scale {
                return Err(QError::Numeric {
                    operation: operation.to_string(),
                    message: format!("the density is not antisymmetric at ({mu},{nu})"),
                });
            }
        }
    }
    Ok(())
}

/// Exchange `K_{μν} = Σ_{λσ} P_{λσ} (μλ|νσ)` for an **antisymmetric** density.
///
/// `K` inherits the density's antisymmetry: swapping `μν` and relabelling the
/// dummy indices flips the sign of `P` and leaves the integral alone. So the
/// same row kernel serves, and only the mirroring changes sign.
///
/// Coulomb is not returned because it is identically zero here: `J` contracts
/// the density against `(μν|λσ)`, which is symmetric in `λσ`, and an
/// antisymmetric density annihilates it exactly. That is not an approximation
/// and the test suite checks it.
///
/// # Errors
/// Returns [`QError::Numeric`] if the density is not antisymmetric, and
/// propagates cancellation.
pub fn build_exchange_antisymmetric(
    ctx: &Ctx,
    density: &Matrix<f64>,
    eri: &[f64],
) -> Result<Matrix<f64>> {
    let n = density.rows();
    ctx.check_cancelled()?;
    require_antisymmetric(density, "build_exchange_antisymmetric")?;

    let mut p = vec![0.0; n * n];
    for lambda in 0..n {
        for sigma in 0..n {
            p[lambda * n + sigma] = density.get(lambda, sigma);
        }
    }

    let rows: Vec<(Vec<f64>, Vec<f64>)> = (0..n)
        .into_par_iter()
        .map(|mu| jk_row(ctx, mu, n, &p, eri))
        .collect::<Result<Vec<_>>>()?;

    let mut k = Matrix::zeros(n, n);
    for (mu, (_, k_row)) in rows.iter().enumerate() {
        // The diagonal stays exactly zero. Analytically it is: for an
        // antisymmetric P, `K_μμ = Σ P_λσ (μλ|μσ)` cancels pairwise under the
        // λσ ↔ σλ symmetry of the integrals. Numerically the row carries the
        // rounding residue of that cancellation, and the old scatter stored
        // its *negation* on the diagonal — feeding noise into the Newton
        // response operator where the mathematics says zero.
        for (nu, value) in k_row.iter().enumerate().take(mu) {
            k.set(mu, nu, *value);
            // The one line that differs from `build_jk`.
            k.set(nu, mu, -value);
        }
    }
    Ok(k)
}

/// Exchange `K_{μν} = Σ_{λσ} P_{λσ} (μλ|νσ)` for a density with no symmetry at
/// all.
///
/// The off-diagonal spin block of a generalized (GHF) density is neither
/// symmetric nor antisymmetric — its row index runs over one spin's basis and
/// its column index over the other's — so neither triangle can be inferred from
/// the other and both must be computed. That doubles the work relative to
/// [`build_jk`], which is the honest price of dropping the assumption.
///
/// Coulomb is absent because this block carries no charge density: the total
/// density that `J` sees is the spin trace, and an off-diagonal spin block
/// contributes nothing to it.
///
/// # Errors
/// Propagates cancellation.
pub fn build_exchange_general(
    ctx: &Ctx,
    density: &Matrix<f64>,
    eri: &[f64],
) -> Result<Matrix<f64>> {
    let n = density.rows();
    ctx.check_cancelled()?;

    let mut p = vec![0.0; n * n];
    for lambda in 0..n {
        for sigma in 0..n {
            p[lambda * n + sigma] = density.get(lambda, sigma);
        }
    }

    let rows: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|mu| exchange_row_full(ctx, mu, n, &p, eri))
        .collect::<Result<Vec<_>>>()?;

    let mut k = Matrix::zeros(n, n);
    for (mu, row) in rows.iter().enumerate() {
        for (nu, value) in row.iter().enumerate() {
            k.set(mu, nu, *value);
        }
    }
    Ok(k)
}

/// One full row of the exchange matrix, with no triangle assumption.
fn exchange_row_full(
    ctx: &Ctx,
    mu: usize,
    n: usize,
    density: &[f64],
    eri: &[f64],
) -> Result<Vec<f64>> {
    ctx.check_cancelled()?;
    let mut row = vec![0.0; n];
    for (nu, slot) in row.iter_mut().enumerate() {
        let mut acc = 0.0;
        for lambda in 0..n {
            let base = ((mu * n + lambda) * n + nu) * n;
            let exchange = &eri[base..base + n];
            let density_row = &density[lambda * n..lambda * n + n];
            for sigma in 0..n {
                acc += density_row[sigma] * exchange[sigma];
            }
        }
        *slot = acc;
    }
    Ok(row)
}

fn jk_row(
    ctx: &Ctx,
    mu: usize,
    n: usize,
    density: &[f64],
    eri: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    ctx.check_cancelled()?;
    let mut j_row = vec![0.0; n];
    let mut k_row = vec![0.0; n];
    for nu in 0..=mu {
        let (mut j_acc, mut k_acc) = (0.0, 0.0);
        for lambda in 0..n {
            let coulomb_base = ((mu * n + nu) * n + lambda) * n;
            let exchange_base = ((mu * n + lambda) * n + nu) * n;
            let coulomb = &eri[coulomb_base..coulomb_base + n];
            let exchange = &eri[exchange_base..exchange_base + n];
            let density_row = &density[lambda * n..lambda * n + n];
            for sigma in 0..n {
                j_acc += density_row[sigma] * coulomb[sigma];
                k_acc += density_row[sigma] * exchange[sigma];
            }
        }
        j_row[nu] = j_acc;
        k_row[nu] = k_acc;
    }
    Ok((j_row, k_row))
}

/// One row of the combined closed-shell `G`.
///
/// Deliberately not expressed as `jk_row` combined afterwards: `Σ d(c − ½e)`
/// and `Σ dc − ½ Σ de` are mathematically equal but round differently, and the
/// RHF path's golden values were validated against this form. The two are held
/// consistent by `g_equals_j_minus_half_k` instead.
fn g_row(ctx: &Ctx, mu: usize, n: usize, density: &[f64], eri: &[f64]) -> Result<Vec<f64>> {
    ctx.check_cancelled()?;
    let mut row = vec![0.0; n];
    for (nu, slot) in row.iter_mut().enumerate().take(mu + 1) {
        let mut acc = 0.0;
        for lambda in 0..n {
            // (mu nu | lambda sigma) and (mu lambda | nu sigma) are both
            // contiguous in sigma, so each row of the inner loop walks two flat
            // slices instead of recomputing a 4-index address.
            let coulomb_base = ((mu * n + nu) * n + lambda) * n;
            let exchange_base = ((mu * n + lambda) * n + nu) * n;
            let coulomb = &eri[coulomb_base..coulomb_base + n];
            let exchange = &eri[exchange_base..exchange_base + n];
            let density_row = &density[lambda * n..lambda * n + n];
            for sigma in 0..n {
                acc += density_row[sigma] * (coulomb[sigma] - 0.5 * exchange[sigma]);
            }
        }
        *slot = acc;
    }
    Ok(row)
}

/// Build the Coulomb and exchange matrices for one density in a single pass.
///
/// ```text
/// J_{μν} = Σ_{λσ} P_{λσ} (μν|λσ)
/// K_{μν} = Σ_{λσ} P_{λσ} (μλ|νσ)
/// ```
///
/// Returned separately because open-shell methods need them separately: UHF's
/// Coulomb term comes from the *total* density while its exchange term is
/// per-spin, so a combined `G` cannot express it. Closed-shell RHF recovers its
/// `G = J - ½K` from these ([`build_g`]).
///
/// Both are symmetric for a symmetric density, so only the lower triangle is
/// computed. One traversal of the ERI array produces both — the array is the
/// largest object in the calculation, so touching it once rather than twice is
/// worth more than the arithmetic saved.
///
/// # Errors
/// Returns an error if the calculation is cancelled.
pub fn build_jk(
    ctx: &Ctx,
    density: &Matrix<f64>,
    eri: &[f64],
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    let n = density.rows();
    ctx.check_cancelled()?;
    require_symmetric(density, "build_jk")?;

    let mut p = vec![0.0; n * n];
    for lambda in 0..n {
        for sigma in 0..n {
            p[lambda * n + sigma] = density.get(lambda, sigma);
        }
    }

    let rows: Vec<(Vec<f64>, Vec<f64>)> = (0..n)
        .into_par_iter()
        .map(|mu| jk_row(ctx, mu, n, &p, eri))
        .collect::<Result<Vec<_>>>()?;

    let mut j = Matrix::zeros(n, n);
    let mut k = Matrix::zeros(n, n);
    for (mu, (j_row, k_row)) in rows.iter().enumerate() {
        for nu in 0..=mu {
            j.set(mu, nu, j_row[nu]);
            j.set(nu, mu, j_row[nu]);
            k.set(mu, nu, k_row[nu]);
            k.set(nu, mu, k_row[nu]);
        }
    }
    Ok((j, k))
}

/// One row of Coulomb alone, with exactly [`jk_row`]'s J accumulation.
///
/// For a pure functional the exchange fraction is zero, and the old path
/// computed the full K row anyway and scaled it by `-0.0` — half of every
/// ERI sweep spent on a matrix that was then multiplied away. The J
/// accumulator here sees the identical addition sequence, so the result is
/// bitwise the J of [`build_jk`], asserted by test rather than assumed.
fn j_row(ctx: &Ctx, mu: usize, n: usize, density: &[f64], eri: &[f64]) -> Result<Vec<f64>> {
    ctx.check_cancelled()?;
    let mut j_row = vec![0.0; n];
    for (nu, slot) in j_row.iter_mut().enumerate().take(mu + 1) {
        let mut j_acc = 0.0;
        for lambda in 0..n {
            let coulomb_base = ((mu * n + nu) * n + lambda) * n;
            let coulomb = &eri[coulomb_base..coulomb_base + n];
            let density_row = &density[lambda * n..lambda * n + n];
            for sigma in 0..n {
                j_acc += density_row[sigma] * coulomb[sigma];
            }
        }
        *slot = j_acc;
    }
    Ok(j_row)
}

/// Coulomb alone: `J_{μν} = Σ_{λσ} P_{λσ} (μν|λσ)`.
///
/// Bitwise identical to [`build_jk`]'s first return — same accumulator, same
/// order — at half the arithmetic per row.
///
/// # Errors
/// Propagates cancellation, and refuses an unsymmetric density as
/// [`build_jk`] does.
pub fn build_j(ctx: &Ctx, density: &Matrix<f64>, eri: &[f64]) -> Result<Matrix<f64>> {
    let n = density.rows();
    ctx.check_cancelled()?;
    require_symmetric(density, "build_j")?;

    let mut p = vec![0.0; n * n];
    for lambda in 0..n {
        for sigma in 0..n {
            p[lambda * n + sigma] = density.get(lambda, sigma);
        }
    }
    let rows: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|mu| j_row(ctx, mu, n, &p, eri))
        .collect::<Result<Vec<_>>>()?;

    let mut j = Matrix::zeros(n, n);
    for (mu, row) in rows.iter().enumerate() {
        for (nu, &value) in row.iter().enumerate().take(mu + 1) {
            j.set(mu, nu, value);
            j.set(nu, mu, value);
        }
    }
    Ok(j)
}

/// One row of J and K for two densities in a single ERI sweep.
///
/// Four independent accumulators over one traversal. Each sees exactly the
/// addition sequence the corresponding [`jk_row`] accumulator saw, so the
/// outputs are bitwise those of two separate calls — the sweep is fused, the
/// arithmetic is not.
#[allow(clippy::type_complexity)]
fn jk_row_pair(
    ctx: &Ctx,
    mu: usize,
    n: usize,
    density_a: &[f64],
    density_b: &[f64],
    eri: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
    ctx.check_cancelled()?;
    let mut ja_row = vec![0.0; n];
    let mut ka_row = vec![0.0; n];
    let mut jb_row = vec![0.0; n];
    let mut kb_row = vec![0.0; n];
    for nu in 0..=mu {
        let (mut ja, mut ka, mut jb, mut kb) = (0.0, 0.0, 0.0, 0.0);
        for lambda in 0..n {
            let coulomb_base = ((mu * n + nu) * n + lambda) * n;
            let exchange_base = ((mu * n + lambda) * n + nu) * n;
            let coulomb = &eri[coulomb_base..coulomb_base + n];
            let exchange = &eri[exchange_base..exchange_base + n];
            let row_a = &density_a[lambda * n..lambda * n + n];
            let row_b = &density_b[lambda * n..lambda * n + n];
            for sigma in 0..n {
                ja += row_a[sigma] * coulomb[sigma];
                ka += row_a[sigma] * exchange[sigma];
                jb += row_b[sigma] * coulomb[sigma];
                kb += row_b[sigma] * exchange[sigma];
            }
        }
        ja_row[nu] = ja;
        ka_row[nu] = ka;
        jb_row[nu] = jb;
        kb_row[nu] = kb;
    }
    Ok((ja_row, ka_row, jb_row, kb_row))
}

/// J and K for two densities in one traversal of the ERI array.
///
/// The unrestricted drivers need `J(P_α)`, `K(P_α)`, `J(P_β)` and `K(P_β)`
/// every iteration, and made two [`build_jk`] calls — two full passes over the
/// `n⁴` array, which is the memory traffic that dominates the Fock build. One
/// pass with four accumulators halves it, and because each accumulator's
/// addition sequence is unchanged, the results are bitwise identical to the
/// two-call form (asserted by test).
///
/// # Errors
/// Propagates cancellation, and refuses an unsymmetric density as
/// [`build_jk`] does.
#[allow(clippy::type_complexity)]
pub fn build_jk_pair(
    ctx: &Ctx,
    density_a: &Matrix<f64>,
    density_b: &Matrix<f64>,
    eri: &[f64],
) -> Result<(Matrix<f64>, Matrix<f64>, Matrix<f64>, Matrix<f64>)> {
    let n = density_a.rows();
    ctx.check_cancelled()?;
    require_symmetric(density_a, "build_jk_pair")?;
    require_symmetric(density_b, "build_jk_pair")?;

    let flat = |m: &Matrix<f64>| {
        let mut p = vec![0.0; n * n];
        for lambda in 0..n {
            for sigma in 0..n {
                p[lambda * n + sigma] = m.get(lambda, sigma);
            }
        }
        p
    };
    let pa = flat(density_a);
    let pb = flat(density_b);

    let rows: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> = (0..n)
        .into_par_iter()
        .map(|mu| jk_row_pair(ctx, mu, n, &pa, &pb, eri))
        .collect::<Result<Vec<_>>>()?;

    let mut ja = Matrix::zeros(n, n);
    let mut ka = Matrix::zeros(n, n);
    let mut jb = Matrix::zeros(n, n);
    let mut kb = Matrix::zeros(n, n);
    for (mu, (ja_row, ka_row, jb_row, kb_row)) in rows.iter().enumerate() {
        for nu in 0..=mu {
            ja.set(mu, nu, ja_row[nu]);
            ja.set(nu, mu, ja_row[nu]);
            ka.set(mu, nu, ka_row[nu]);
            ka.set(nu, mu, ka_row[nu]);
            jb.set(mu, nu, jb_row[nu]);
            jb.set(nu, mu, jb_row[nu]);
            kb.set(mu, nu, kb_row[nu]);
            kb.set(nu, mu, kb_row[nu]);
        }
    }
    Ok((ja, ka, jb, kb))
}

/// Build the closed-shell two-electron matrix
/// `G_{μν} = Σ_{λσ} P_{λσ} [ (μν|λσ) - ½ (μλ|νσ) ]`.
///
/// `density` is the closed-shell density `P = 2 Σ_occ C Cᵀ`.
///
/// # Errors
/// Returns an error if the shapes disagree or the calculation is cancelled.
pub fn build_g(ctx: &Ctx, density: &Matrix<f64>, eri: &[f64]) -> Result<Matrix<f64>> {
    let n = density.rows();
    ctx.check_cancelled()?;
    require_symmetric(density, "build_g")?;

    // Gather the density once into a flat row-major buffer. `Matrix::get` is
    // column-major with a bounds assertion, so reading it in the innermost loop
    // cost an assertion and a stride-`n` access per term.
    let mut p = vec![0.0; n * n];
    for lambda in 0..n {
        for sigma in 0..n {
            p[lambda * n + sigma] = density.get(lambda, sigma);
        }
    }

    // One row per task. Each `(mu, nu)` entry sums over `(lambda, sigma)` in a
    // fixed index order and writes only its own slot, so parallelism here
    // changes *when* work happens and never the arithmetic order — the
    // index-keyed pattern the determinism contract requires. Rows are collected in index
    // order, not completion order.
    //
    // Collecting into `Result` short-circuits on cancellation. Which row reports
    // it is unspecified, but every cancellation error carries the same scope, so
    // the value is identical regardless of who observed it first.
    let rows: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|mu| g_row(ctx, mu, n, &p, eri))
        .collect::<Result<Vec<_>>>()?;

    let mut g = Matrix::zeros(n, n);
    for (mu, row) in rows.iter().enumerate() {
        for (nu, &value) in row.iter().enumerate().take(mu + 1) {
            g.set(mu, nu, value);
            g.set(nu, mu, value);
        }
    }
    Ok(g)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `build_j` is bitwise the J of `build_jk` — the claim its doc makes.
    ///
    /// Bitwise, not close: the whole point of the J-only path is skipping half
    /// the sweep *without* touching the surviving accumulator's arithmetic. A
    /// tolerance here would hide exactly the reordering it must not have.
    #[test]
    fn build_j_is_bitwise_the_j_of_build_jk() {
        let n = 6;
        let eri = model_eri(n);
        let mut density = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let value = 0.1 * ((i + 1) as f64) - 0.03 * (j as f64);
                density.set(i, j, value);
                density.set(j, i, value);
            }
        }
        let ctx = Ctx::new();
        let (j_full, _) = build_jk(&ctx, &density, &eri).expect("jk");
        let j_only = build_j(&ctx, &density, &eri).expect("j");
        for mu in 0..n {
            for nu in 0..n {
                assert_eq!(
                    j_only.get(mu, nu).to_bits(),
                    j_full.get(mu, nu).to_bits(),
                    "J[{mu},{nu}] differs between the fused and J-only sweeps"
                );
            }
        }
    }

    /// The paired sweep is bitwise two separate `build_jk` calls.
    ///
    /// The fusion halves the ERI traffic; it must not touch the numbers. Two
    /// deliberately unequal densities, so a channel wired to the wrong
    /// accumulator cannot cancel out.
    #[test]
    fn the_paired_sweep_is_bitwise_two_separate_ones() {
        let n = 6;
        let eri = model_eri(n);
        let mut da = Matrix::zeros(n, n);
        let mut db = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let a = 0.2 / ((1 + i + j) as f64);
                let b = 0.05 * ((i * j + 1) as f64).ln() + 0.01;
                da.set(i, j, a);
                da.set(j, i, a);
                db.set(i, j, b);
                db.set(j, i, b);
            }
        }
        let ctx = Ctx::new();
        let (ja1, ka1) = build_jk(&ctx, &da, &eri).expect("a");
        let (jb1, kb1) = build_jk(&ctx, &db, &eri).expect("b");
        let (ja2, ka2, jb2, kb2) = build_jk_pair(&ctx, &da, &db, &eri).expect("pair");
        for (label, one, two) in [
            ("Ja", &ja1, &ja2),
            ("Ka", &ka1, &ka2),
            ("Jb", &jb1, &jb2),
            ("Kb", &kb1, &kb2),
        ] {
            for mu in 0..n {
                for nu in 0..n {
                    assert_eq!(
                        one.get(mu, nu).to_bits(),
                        two.get(mu, nu).to_bits(),
                        "{label}[{mu},{nu}] differs between fused and separate sweeps"
                    );
                }
            }
        }
    }

    /// The obvious O(n^4) form, kept as the reference the optimized build is
    /// checked against.
    ///
    /// `build_g` exploits that G is symmetric (half the work) and walks flat
    /// slices instead of recomputing four-index addresses. Both are easy to get
    /// subtly wrong in ways that still produce a plausible matrix, so the naive
    /// version stays as an oracle rather than being deleted.
    fn build_g_reference(density: &Matrix<f64>, eri: &[f64], n: usize) -> Matrix<f64> {
        let mut g = Matrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                let mut acc = 0.0;
                for lambda in 0..n {
                    for sigma in 0..n {
                        let coulomb = eri[crate::engine::eri_index(n, mu, nu, lambda, sigma)];
                        let exchange = eri[crate::engine::eri_index(n, mu, lambda, nu, sigma)];
                        acc += density.get(lambda, sigma) * (coulomb - 0.5 * exchange);
                    }
                }
                g.set(mu, nu, acc);
            }
        }
        g
    }

    /// A permutationally consistent ERI set and a symmetric density, built from
    /// a deterministic pseudo-random sequence so the test exercises real values
    /// rather than a structure that happens to be forgiving.
    fn realistic_inputs(n: usize) -> (Matrix<f64>, Vec<f64>) {
        let value = |a: usize, b: usize, c: usize, d: usize| {
            // Symmetrize the index quadruple so all eight permutations agree.
            let (i, j) = (a.min(b), a.max(b));
            let (k, l) = (c.min(d), c.max(d));
            let (p1, p2) = ((i, j).min((k, l)), (i, j).max((k, l)));
            let key = ((p1.0 * 7 + p1.1) * 7 + p2.0) * 7 + p2.1;
            (f64::from(u32::try_from(key % 97).expect("small")) / 97.0).mul_add(0.4, 0.05)
        };
        let mut eri = vec![0.0; n * n * n * n];
        for a in 0..n {
            for b in 0..n {
                for c in 0..n {
                    for d in 0..n {
                        eri[crate::engine::eri_index(n, a, b, c, d)] = value(a, b, c, d);
                    }
                }
            }
        }
        let mut p = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = f64::from(u32::try_from((i * 13 + j * 7) % 11).expect("small")) / 11.0;
                p.set(i, j, v);
                p.set(j, i, v);
            }
        }
        (p, eri)
    }

    /// Agreement with the naive form, to within rounding.
    ///
    /// **Not bitwise**, and the reason is worth stating because it looks like a
    /// bug at first. The optimized build computes the lower triangle and mirrors
    /// it, so `G(0,1)` is obtained as `G(1,0)` — whose exchange terms are
    /// `(1λ|0σ)` where the naive form uses `(0λ|1σ)`. Those are equal only after
    /// relabeling `λ↔σ`, so the two sum mathematically-identical quantities in a
    /// different order and land one ulp apart.
    ///
    /// That is a legitimate difference between two correct algorithms, not a
    /// defect. The determinism contract promises bitwise
    /// reproducibility for a *fixed version* across thread counts and machines —
    /// which `parallel_build_is_bitwise_stable_across_thread_counts` checks —
    /// and explicitly not that an algorithm change preserves the last bits. The
    /// reproducibility envelope is version-pinned for exactly this reason.
    #[test]
    fn matches_the_naive_reference_to_rounding() {
        for n in [1usize, 2, 3, 5, 7] {
            let (p, eri) = realistic_inputs(n);
            let fast = build_g(&Ctx::new(), &p, &eri).expect("fast");
            let slow = build_g_reference(&p, &eri, n);
            for i in 0..n {
                for j in 0..n {
                    let (a, b) = (fast.get(i, j), slow.get(i, j));
                    assert!(
                        (a - b).abs() <= 1e-13 * a.abs().max(1.0),
                        "n={n} ({i},{j}): {a} vs {b}"
                    );
                }
            }
        }
    }

    /// The symmetry shortcut is only valid because G *is* symmetric. If a future
    /// change (open-shell, a non-symmetric density) breaks that premise, the
    /// mirrored upper triangle would be silently wrong — so the premise is
    /// asserted rather than assumed.
    #[test]
    fn g_is_symmetric_for_a_symmetric_density() {
        let (p, eri) = realistic_inputs(6);
        let g = build_g(&Ctx::new(), &p, &eri).expect("g");
        for i in 0..6 {
            for j in 0..6 {
                assert_eq!(g.get(i, j).to_bits(), g.get(j, i).to_bits(), "({i},{j})");
            }
        }
    }

    #[test]
    fn parallel_build_is_bitwise_stable_across_thread_counts() {
        let (p, eri) = realistic_inputs(7);
        let at = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| build_g(&Ctx::new(), &p, &eri).expect("g"))
        };
        let reference = at(1);
        for threads in [2, 4, 8] {
            let got = at(threads);
            for i in 0..7 {
                for j in 0..7 {
                    assert_eq!(
                        got.get(i, j).to_bits(),
                        reference.get(i, j).to_bits(),
                        "differs at {threads} threads, ({i},{j})"
                    );
                }
            }
        }
    }

    /// `build_g` and `build_jk` must describe the same physics: `G = J - K/2`.
    /// They are separate code paths, so this is the check that keeps them from
    /// drifting apart as either is tuned.
    #[test]
    fn g_equals_j_minus_half_k() {
        for n in [1usize, 2, 4, 6] {
            let (p, eri) = realistic_inputs(n);
            let g = build_g(&Ctx::new(), &p, &eri).expect("g");
            let (j, k) = build_jk(&Ctx::new(), &p, &eri).expect("jk");
            for a in 0..n {
                for b in 0..n {
                    let want = k.get(a, b).mul_add(-0.5, j.get(a, b));
                    assert!(
                        (g.get(a, b) - want).abs() <= 1e-13 * want.abs().max(1.0),
                        "n={n} ({a},{b}): G {} vs J-K/2 {want}",
                        g.get(a, b)
                    );
                }
            }
        }
    }

    #[test]
    fn j_and_k_are_symmetric() {
        let (p, eri) = realistic_inputs(5);
        let (j, k) = build_jk(&Ctx::new(), &p, &eri).expect("jk");
        for a in 0..5 {
            for b in 0..5 {
                assert_eq!(j.get(a, b).to_bits(), j.get(b, a).to_bits(), "J ({a},{b})");
                assert_eq!(k.get(a, b).to_bits(), k.get(b, a).to_bits(), "K ({a},{b})");
            }
        }
    }

    /// Coulomb is linear in the density, which is what lets UHF build
    /// `J(P_alpha + P_beta)` as `J(P_alpha) + J(P_beta)` and so make two passes
    /// over the ERI array instead of three.
    #[test]
    fn coulomb_is_linear_in_the_density() {
        let n = 5;
        let (p, eri) = realistic_inputs(n);
        let half = p.axpy(-0.5, &p).expect("half"); // p - 0.5p = 0.5p
        let (j_full, _) = build_jk(&Ctx::new(), &p, &eri).expect("full");
        let (j_half, _) = build_jk(&Ctx::new(), &half, &eri).expect("half");
        for a in 0..n {
            for b in 0..n {
                let sum = j_half.get(a, b) + j_half.get(a, b);
                assert!(
                    (j_full.get(a, b) - sum).abs() <= 1e-13 * sum.abs().max(1.0),
                    "({a},{b}): J(P) {} vs 2 J(P/2) {sum}",
                    j_full.get(a, b)
                );
            }
        }
    }

    /// The point of factoring the row helpers out: the cancellation check lives
    /// *inside* the per-row work, not only at the entry to `build_jk`.
    ///
    /// Calling the helpers directly is what makes this deterministic. Cancelling
    /// mid-flight and timing the result would be flaky, and cancelling before
    /// `build_jk` would pass even if the only check were the entry one — so
    /// neither would actually test the property.
    #[test]
    fn row_helpers_check_cancellation() {
        let n = 4;
        let (p, eri) = realistic_inputs(n);
        let mut flat = vec![0.0; n * n];
        for lambda in 0..n {
            for sigma in 0..n {
                flat[lambda * n + sigma] = p.get(lambda, sigma);
            }
        }

        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            jk_row(&ctx, n - 1, n, &flat, &eri)
                .expect_err("a cancelled context must stop the row")
                .code(),
            "CANCELLED"
        );
        assert_eq!(
            g_row(&ctx, n - 1, n, &flat, &eri)
                .expect_err("a cancelled context must stop the row")
                .code(),
            "CANCELLED"
        );

        // And they compute normally when not cancelled, so the guard is not
        // simply refusing everything.
        let live = Ctx::new();
        assert!(jk_row(&live, n - 1, n, &flat, &eri).is_ok());
        assert!(g_row(&live, n - 1, n, &flat, &eri).is_ok());
    }

    /// A cancellation raised by any row must surface from the parallel collect
    /// rather than being swallowed — the whole build fails, with the code intact.
    #[test]
    fn cancellation_propagates_out_of_the_parallel_build() {
        let (p, eri) = realistic_inputs(6);
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            build_jk(&ctx, &p, &eri).expect_err("must cancel").code(),
            "CANCELLED"
        );
        assert_eq!(
            build_g(&ctx, &p, &eri).expect_err("must cancel").code(),
            "CANCELLED"
        );
    }

    /// Cancellation raised part-way through must not leave a partial matrix
    /// masquerading as a result: the build returns `Err`, never a half-filled
    /// `Ok`. Cancelling from another thread while the build runs exercises the
    /// path that an entry-only check could not reach.
    #[test]
    fn a_mid_flight_cancellation_yields_no_partial_result() {
        let (p, eri) = realistic_inputs(40);
        let ctx = Ctx::new();
        let token = ctx.clone();
        // Cancel from another thread. Whether it lands before or after the build
        // finishes is a race, so both outcomes are accepted — what is asserted is
        // that neither outcome is a *partial* matrix.
        let handle = std::thread::spawn(move || {
            token.cancel_token().cancel();
        });
        let outcome = build_jk(&ctx, &p, &eri);
        handle.join().expect("join");

        match outcome {
            Err(e) => assert_eq!(e.code(), "CANCELLED"),
            Ok((j, k)) => {
                // If it completed first, the result must be whole and symmetric.
                for i in 0..40 {
                    for l in 0..40 {
                        assert_eq!(j.get(i, l).to_bits(), j.get(l, i).to_bits());
                        assert_eq!(k.get(i, l).to_bits(), k.get(l, i).to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn zero_density_gives_zero_g() {
        let n = 2;
        let eri = vec![0.5; n * n * n * n];
        let g = build_g(&Ctx::new(), &Matrix::zeros(n, n), &eri).expect("g");
        assert!(g.max_abs() < 1e-15);
    }

    /// A small, reproducible ERI array with the full eight-fold symmetry.
    fn model_eri(n: usize) -> Vec<f64> {
        let mut eri = vec![0.0; n * n * n * n];
        for mu in 0..n {
            for nu in 0..n {
                for lambda in 0..n {
                    for sigma in 0..n {
                        // Symmetric in (μν), (λσ) and under pair exchange, which
                        // is what the eight-fold symmetry amounts to.
                        let a = (mu * nu) as f64;
                        let b = (lambda * sigma) as f64;
                        let value = 1.0 / (1.0 + a + b + (a - b).abs());
                        eri[((mu * n + nu) * n + lambda) * n + sigma] = value;
                    }
                }
            }
        }
        eri
    }

    fn antisymmetric(n: usize) -> Matrix<f64> {
        let mut m = Matrix::zeros(n, n);
        let mut seed = 0.31_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                seed = (seed * 7.13 + 0.11) % 1.0;
                m.set(i, j, seed - 0.5);
                m.set(j, i, 0.5 - seed);
            }
        }
        m
    }

    /// Coulomb annihilates an antisymmetric density, exactly.
    ///
    /// `J` contracts against `(μν|λσ)`, which is symmetric in `λσ`. This is the
    /// reason the complex-instability Hessian needs only exchange, so it is
    /// checked rather than assumed.
    #[test]
    fn coulomb_vanishes_for_an_antisymmetric_density() {
        let n = 5;
        let eri = model_eri(n);
        let density = antisymmetric(n);
        let ctx = Ctx::new();

        // Go through the row kernel directly: `build_jk` refuses this input.
        let mut flat = vec![0.0; n * n];
        for lambda in 0..n {
            for sigma in 0..n {
                flat[lambda * n + sigma] = density.get(lambda, sigma);
            }
        }
        for mu in 0..n {
            let (j_row, _) = jk_row(&ctx, mu, n, &flat, &eri).expect("row");
            for value in j_row.iter().take(mu + 1) {
                assert!(value.abs() < 1e-14, "J is {value:e}, not zero");
            }
        }
    }

    /// Exchange of an antisymmetric density is antisymmetric — the property the
    /// dedicated builder exists to preserve.
    #[test]
    fn antisymmetric_exchange_is_antisymmetric() {
        let n = 5;
        let eri = model_eri(n);
        let density = antisymmetric(n);
        let k = build_exchange_antisymmetric(&Ctx::new(), &density, &eri).expect("K");

        for mu in 0..n {
            for nu in 0..n {
                let sum = k.get(mu, nu) + k.get(nu, mu);
                assert!(sum.abs() < 1e-13, "K({mu},{nu}) + K({nu},{mu}) = {sum:e}");
            }
        }
    }

    /// The symmetric builders must refuse a density they would mishandle,
    /// rather than returning a plausible wrong matrix.
    #[test]
    fn the_symmetric_builders_refuse_an_antisymmetric_density() {
        let n = 4;
        let eri = model_eri(n);
        let density = antisymmetric(n);
        let ctx = Ctx::new();

        assert_eq!(
            build_g(&ctx, &density, &eri)
                .expect_err("must refuse")
                .code(),
            "NUMERIC"
        );
        assert_eq!(
            build_jk(&ctx, &density, &eri)
                .expect_err("must refuse")
                .code(),
            "NUMERIC"
        );
    }

    /// And the antisymmetric builder must refuse a symmetric one, so neither
    /// path can be used for the other by accident.
    #[test]
    fn the_antisymmetric_builder_refuses_a_symmetric_density() {
        let n = 4;
        let eri = model_eri(n);
        let mut density = Matrix::zeros(n, n);
        for i in 0..n {
            density.set(i, i, 1.0);
        }
        assert_eq!(
            build_exchange_antisymmetric(&Ctx::new(), &density, &eri)
                .expect_err("must refuse")
                .code(),
            "NUMERIC"
        );
    }
}
