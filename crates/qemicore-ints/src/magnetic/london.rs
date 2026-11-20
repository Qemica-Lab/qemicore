//! Two-electron London-orbital field derivatives: the dense tensor for small
//! bases, and the GIAO Fock derivative contracted on the fly (module docs of
//! [`super`], "Two-electron London derivatives").

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use crate::backend::native::check_angular_momentum;
use crate::backend::native::mcmurchie_davidson::london_eri::london_eri_blocks;

/// The largest basis [`london_repulsion`] stores densely: three `n⁴` arrays
/// are a test oracle, not a production path, which is [`london_fock`].
pub const MAX_DENSE_FUNCTIONS: usize = 32;

/// Relative asymmetry above which a density handed to [`london_fock`] is
/// refused: the contraction drops the second electron's Coulomb phase, which
/// vanishes only for a symmetric density.
pub const DENSITY_SYMMETRY_TOLERANCE: f64 = 1e-10;

/// The two-electron part of the GIAO Fock derivative for one density `D`:
/// `∂G/∂B_k = i (J^B_k − c K^B_k)` for the Fock build `G = J − c K`.
#[derive(Debug, Clone, PartialEq)]
pub struct LondonFock {
    /// `J^B_k[μν] = Σ_λσ Q_k(μν|λσ) D_λσ`, antisymmetric.
    pub coulomb: [Matrix<f64>; 3],
    /// `K^B_k = X_k − X_kᵀ`, `X_k[μσ] = Σ_νλ Q_k(μν|λσ) D_νλ`, antisymmetric.
    pub exchange: [Matrix<f64>; 3],
}

fn overflow() -> QError {
    QError::Numeric {
        operation: "magnetic.london".into(),
        message: "the workspace byte count overflows".into(),
    }
}

/// `Q_k(μν|λσ) = ½ [(A − B) × (μ r ν|λσ)]_k` for `k = x, y, z`, each a dense
/// `n⁴` array at [`crate::eri_index`]; `∂(μν|λσ)/∂B_k = i [Q_k(μν|λσ) +
/// Q_k(λσ|μν)]` over London orbitals.
///
/// # Errors
/// [`QError::Unsupported`] above [`MAX_DENSE_FUNCTIONS`] functions or the
/// engine's angular momentum, [`QError::MemoryExceeded`] over budget,
/// [`QError::Cancelled`].
pub fn london_repulsion(ctx: &Ctx, basis: &BasisSet) -> Result<[Vec<f64>; 3]> {
    ctx.check_cancelled()?;
    check_angular_momentum(basis)?;
    let n = basis.n_functions();
    if n > MAX_DENSE_FUNCTIONS {
        return Err(QError::Unsupported {
            what: format!("a dense London two-electron tensor over {n} functions"),
            hint: Some(format!(
                "the dense form is an oracle for at most {MAX_DENSE_FUNCTIONS} functions; \
                 contract on the fly with magnetic::london_fock"
            )),
        });
    }
    let bytes = n
        .checked_pow(4)
        .and_then(|v| v.checked_mul(3 * 8 * 2))
        .and_then(|v| u64::try_from(v).ok())
        .ok_or_else(overflow)?;
    ctx.memory().check(bytes)?;
    let offsets = basis.shell_offsets();
    let shells = basis.shells.len();
    let mut out: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; n * n * n * n]);
    let rows: Vec<Vec<(usize, usize, usize, [Vec<f64>; 3])>> = (0..shells)
        .into_par_iter()
        .map(|i| -> Result<_> {
            let mut row = Vec::new();
            for j in 0..shells {
                ctx.check_cancelled()?;
                for k in 0..shells {
                    for l in 0..shells {
                        let s = &basis.shells;
                        row.push((j, k, l, london_eri_blocks(&s[i], &s[j], &s[k], &s[l])));
                    }
                }
            }
            Ok(row)
        })
        .collect::<Result<_>>()?;
    for (i, row) in rows.into_iter().enumerate() {
        for (j, k, l, blocks) in row {
            let sizes = [i, j, k, l].map(|s| basis.shells[s].size());
            for (axis, block) in out.iter_mut().zip(&blocks) {
                let mut idx = 0;
                for a in 0..sizes[0] {
                    for b in 0..sizes[1] {
                        for c in 0..sizes[2] {
                            for d in 0..sizes[3] {
                                axis[crate::eri_index(
                                    n,
                                    offsets[i] + a,
                                    offsets[j] + b,
                                    offsets[k] + c,
                                    offsets[l] + d,
                                )] = block[idx];
                                idx += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    if out.iter().any(|a| a.iter().any(|v| !v.is_finite())) {
        return Err(QError::Numeric {
            operation: "magnetic.london".into(),
            message: "nonfinite London two-electron integral".into(),
        });
    }
    Ok(out)
}

/// Bytes [`london_fock`] holds for `densities` densities: the outputs, and
/// per-shell row blocks of the same size before the serial scatter.
///
/// # Errors
/// [`QError::Numeric`] if the count overflows.
pub fn london_fock_workspace_bytes(basis: &BasisSet, densities: usize) -> Result<u64> {
    let n = basis.n_functions();
    n.checked_mul(n)
        .and_then(|v| v.checked_mul(densities))
        .and_then(|v| v.checked_mul(6 * 8 * 2))
        .and_then(|v| u64::try_from(v).ok())
        .ok_or_else(overflow)
}

/// The two-electron London Fock derivative of each density, integral-direct:
/// every ordered shell quartet is evaluated once and contracted into `J^B` and
/// the exchange intermediate `X` on the spot, so nothing four-index is stored.
///
/// The densities must be symmetric (to [`DENSITY_SYMMETRY_TOLERANCE`]
/// relative): the second electron's Coulomb phase `Σ_λσ Q_k(λσ|μν) D_λσ` is
/// then zero and is not evaluated, and its exchange image is the `−Xᵀ` in
/// [`LondonFock::exchange`].
///
/// # Errors
/// [`QError::InvalidInput`] for a density of the wrong shape, non-finite or
/// not symmetric; otherwise as [`london_repulsion`] without the size limit.
pub fn london_fock(
    ctx: &Ctx,
    basis: &BasisSet,
    densities: &[&Matrix<f64>],
) -> Result<Vec<LondonFock>> {
    ctx.check_cancelled()?;
    check_angular_momentum(basis)?;
    let n = basis.n_functions();
    for (index, d) in densities.iter().enumerate() {
        check_density(index, d, n)?;
    }
    ctx.memory()
        .check(london_fock_workspace_bytes(basis, densities.len())?)?;
    let offsets = basis.shell_offsets();
    // One task per first shell `i`: it owns rows `μ ∈ i` of every J^B and X.
    let rows: Vec<Vec<[Vec<f64>; 6]>> = (0..basis.shells.len())
        .into_par_iter()
        .map(|i| shell_rows(ctx, basis, &offsets, i, densities))
        .collect::<Result<_>>()?;
    (0..densities.len())
        .map(|density| scatter(basis, &offsets, &rows, density))
        .collect()
}

fn check_density(index: usize, d: &Matrix<f64>, n: usize) -> Result<()> {
    let invalid = |message: String| QError::InvalidInput {
        field: "magnetic.london.density".into(),
        message: format!("density {index}: {message}"),
    };
    if d.rows() != n || d.cols() != n {
        return Err(invalid(format!(
            "is {}x{}; the basis has {n} functions",
            d.rows(),
            d.cols()
        )));
    }
    if !d.all_finite() {
        return Err(invalid("has a non-finite element".into()));
    }
    let scale = d.max_abs().max(1.0);
    if !d.is_symmetric(DENSITY_SYMMETRY_TOLERANCE * scale) {
        return Err(invalid(
            "is not symmetric; the London Fock derivative contracts symmetric densities".into(),
        ));
    }
    Ok(())
}

/// Rows `μ ∈ i` of `J^B_k` (`[k]`) and `X_k` (`[3 + k]`) for every density,
/// each `size_i × n` row-major, summed over `j, k, l` in shell order.
fn shell_rows(
    ctx: &Ctx,
    basis: &BasisSet,
    offsets: &[usize],
    i: usize,
    densities: &[&Matrix<f64>],
) -> Result<Vec<[Vec<f64>; 6]>> {
    let n = basis.n_functions();
    let shells = &basis.shells;
    let si = &shells[i];
    let ni = si.size();
    let mut acc: Vec<[Vec<f64>; 6]> = densities
        .iter()
        .map(|_| std::array::from_fn(|_| vec![0.0; ni * n]))
        .collect();
    for (j, sj) in shells.iter().enumerate() {
        ctx.check_cancelled()?;
        if si.center == sj.center {
            continue; // Q vanishes identically on a one-centre bra pair.
        }
        for (k, sk) in shells.iter().enumerate() {
            for (l, sl) in shells.iter().enumerate() {
                let blocks = london_eri_blocks(si, sj, sk, sl);
                let (nj, nk, nl) = (sj.size(), sk.size(), sl.size());
                for (dens, out) in densities.iter().zip(acc.iter_mut()) {
                    for (axis, block) in blocks.iter().enumerate() {
                        let mut idx = 0;
                        for a in 0..ni {
                            for b in 0..nj {
                                let nu = offsets[j] + b;
                                for c in 0..nk {
                                    let lambda = offsets[k] + c;
                                    for d in 0..nl {
                                        let sigma = offsets[l] + d;
                                        let q = block[idx];
                                        idx += 1;
                                        out[axis][a * n + nu] += q * dens.get(lambda, sigma);
                                        out[3 + axis][a * n + sigma] += q * dens.get(nu, lambda);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(acc)
}

/// Assemble one density's `J^B` and `K^B = X − Xᵀ` from the shell rows.
fn scatter(
    basis: &BasisSet,
    offsets: &[usize],
    rows: &[Vec<[Vec<f64>; 6]>],
    density: usize,
) -> Result<LondonFock> {
    let n = basis.n_functions();
    let mut coulomb: [Matrix<f64>; 3] = std::array::from_fn(|_| Matrix::zeros(n, n));
    let mut cross: [Matrix<f64>; 3] = std::array::from_fn(|_| Matrix::zeros(n, n));
    for (i, row) in rows.iter().enumerate() {
        for axis in 0..3 {
            for a in 0..basis.shells[i].size() {
                for col in 0..n {
                    coulomb[axis].set(offsets[i] + a, col, row[density][axis][a * n + col]);
                    cross[axis].set(offsets[i] + a, col, row[density][3 + axis][a * n + col]);
                }
            }
        }
    }
    let exchange = std::array::from_fn(|axis| {
        let x = &cross[axis];
        let mut k = Matrix::zeros(n, n);
        for mu in 0..n {
            for sigma in 0..n {
                k.set(mu, sigma, x.get(mu, sigma) - x.get(sigma, mu));
            }
        }
        k
    });
    let fock = LondonFock { coulomb, exchange };
    if fock
        .coulomb
        .iter()
        .chain(&fock.exchange)
        .any(|m| !m.all_finite())
    {
        return Err(QError::Numeric {
            operation: "magnetic.london".into(),
            message: "nonfinite London Fock derivative".into(),
        });
    }
    Ok(fock)
}
