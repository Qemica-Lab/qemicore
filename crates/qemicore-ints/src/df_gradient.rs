//! The two-electron nuclear gradient of a density-fitted energy.
//!
//! [`crate::gradient::two_electron_scaled`] differentiates the exact
//! four-centre integrals. A density-fitted SCF did not minimise that energy:
//! its two-electron energy is
//!
//! ```text
//! E₂ = Σ_μνλσ T_μνλσ [μν|λσ],     [μν|λσ] = Σ_PQ (μν|P) (J⁻¹)_PQ (Q|λσ)
//! T  = ½ D_μν D_λσ − ½ x Σ_s Pˢ_μλ Pˢ_νσ
//! ```
//!
//! with `D = Pᵅ + Pᵝ`, `x` the fraction of exact exchange, `(μν|P)` the
//! three-centre integrals and `J = (P|Q)` the auxiliary metric. Handing the
//! fitted density to the exact gradient gives a number that is not the
//! derivative of the energy the SCF reported; on water in def2-SVP it is off
//! by 2e-5 Eh/bohr (measured 2026-11-22). This module differentiates the
//! fitted expression itself.
//!
//! # The expression
//!
//! Differentiating `A J⁻¹ Aᵀ` (with `A_μν,P = (μν|P)`) gives two terms, a
//! three-centre and a two-centre one:
//!
//! ```text
//! dE₂/dR = 2 Σ_μνP Z^P_μν ∂(μν|P)/∂R  −  Σ_PQ ζ_PQ ∂(P|Q)/∂R
//!
//! C^P_μν = Σ_Q (J⁻¹)_PQ (μν|Q)                 the fit coefficients
//! c_P    = Σ_μν C^P_μν D_μν
//! Z^P    = ½ c_P D − ½ x Σ_s Pˢ C^P Pˢ
//! ζ_PQ   = Σ_μν C^P_μν Z^Q_μν
//! ```
//!
//! No response of the fit coefficients appears beyond these: the fitted
//! energy is stationary in them. `J⁻¹` is the pseudo-inverse [`crate::df::fit`]
//! absorbs — the directions of the metric at or below its threshold dropped —
//! so the gradient is of the same fitted energy, on the assumption that the
//! set of dropped directions does not change under the displacement.
//!
//! # The derivative integrals
//!
//! Both come from the four-centre kernel with a shell standing alone
//! ([`md::Distribution::single`]), as the fit's own integrals do. A
//! three-centre integral has three derivatives: the two on the orbital
//! centres are the kernel on `(μν|P)` and on `(νμ|P)`, and the one on the
//! auxiliary centre is minus their sum, by translational invariance. A
//! two-centre integral has one, and its negative.
//!
//! # Cost
//!
//! The assembly reads the fit, not the integrals: the tensor
//! `B^p_μν = Σ_Q (μν|Q) L_Qp` in triangular pair storage and the inverse root
//! `L = J^{-1/2}` it absorbed ([`df::FitFactors`]), so `C^Q = Σ_p L_Qp B^p`.
//! A fitted SCF that kept its fit hands it over
//! ([`two_electron_from_fit`]) and the gradient evaluates no three-centre
//! integral and diagonalises no metric; [`two_electron`] makes the fit
//! itself. Beside the tensor, three arrays a batch of auxiliary functions
//! wide (`AUX_BATCH`, whole shells): the batch's coefficients, packed; the
//! batch of `Z`, an `nbf × nbf` matrix an auxiliary function; and its fold
//! into the kept directions. `Z` is never held whole: each batch is formed,
//! folded into `ζ` and contracted with its derivative integrals, then
//! overwritten. The exchange is two blocked `nbf³` products a spin and an
//! auxiliary function, written over the densities, not the occupied
//! orbitals, so it does not yet have the `N_occ` saving a production
//! exchange gradient takes. The integral derivatives are `O(nbf² naux)`
//! against the exact gradient's `O(nbf⁴)`.

use crate::backend::native::mcmurchie_davidson as md;
use crate::df;
use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op, Order};
use rayon::prelude::*;

fn check(basis: &BasisSet, density: &Matrix<f64>, which: &str) -> Result<()> {
    let nbf = basis.n_functions();
    if density.rows() != nbf || density.cols() != nbf {
        return Err(QError::Numeric {
            operation: "df_gradient::two_electron".into(),
            message: format!(
                "the {which} density is {}x{} and the basis has {nbf} functions",
                density.rows(),
                density.cols()
            ),
        });
    }
    Ok(())
}

/// Auxiliary functions one batch of `Z` covers: whole shells, closed at the
/// first shell that reaches this many. `Z` is `naux × nbf²` and is never
/// held whole — a batch of it is formed, contracted with its derivative
/// integrals and folded into `ζ`, then overwritten.
const AUX_BATCH: usize = 128;

/// A matrix as a row-major slice, `[μ·n + ν]`.
fn row_major(matrix: &Matrix<f64>) -> Vec<f64> {
    let (rows, cols) = (matrix.rows(), matrix.cols());
    let mut out = vec![0.0; rows * cols];
    for mu in 0..rows {
        for nu in 0..cols {
            out[mu * cols + nu] = matrix.get(mu, nu);
        }
    }
    out
}

/// The auxiliary shells in batches of whole shells: `(first shell, one past
/// the last, first function, functions)`.
fn aux_batches(auxiliary: &BasisSet) -> Vec<(usize, usize, usize, usize)> {
    let offsets = auxiliary.shell_offsets();
    let mut out = Vec::new();
    let (mut first, mut count) = (0, 0);
    for (k, shell) in auxiliary.shells.iter().enumerate() {
        count += shell.size();
        if count >= AUX_BATCH || k + 1 == auxiliary.shells.len() {
            out.push((first, k + 1, offsets[first], count));
            first = k + 1;
            count = 0;
        }
    }
    out
}

/// What the batches of `Z` are formed from, in the layouts the products read.
struct Densities {
    /// The spin densities, row-major: one when the two are the same matrix.
    spins: Vec<Vec<f64>>,
    /// `−½ x`, doubled when one spin stands for both.
    weight: f64,
    /// `D = Pᵅ + Pᵝ`, row-major.
    total: Vec<f64>,
}

/// One batch of `Z`, `nb × nbf²` with each auxiliary function's matrix
/// contiguous: `Z^Q = ½ c_Q D − ½ x Σ_s Pˢ C^Q Pˢ`, from the batch's fit
/// coefficients `packed` (`nb × nbf(nbf+1)/2`).
///
/// One auxiliary function a task: its coefficients unpacked to a square
/// matrix, and the exchange as two blocked products a spin.
fn z_batch(
    ctx: &Ctx,
    nbf: usize,
    packed: &[f64],
    densities: &Densities,
    charges: &[f64],
    z: &mut [f64],
) -> Result<()> {
    let pairs = df::pair_count(nbf);
    let square = nbf * nbf;
    z.par_chunks_mut(square)
        .zip(packed.par_chunks(pairs))
        .zip(charges)
        .try_for_each_init(
            || (vec![0.0; square], vec![0.0; square]),
            |(coefficients, half), ((out, row), charge)| -> Result<()> {
                ctx.check_cancelled()?;
                if densities.weight == 0.0 {
                    out.fill(0.0);
                } else {
                    for mu in 0..nbf {
                        for nu in 0..=mu {
                            let value = row[df::pair_index(mu, nu)];
                            coefficients[mu * nbf + nu] = value;
                            coefficients[nu * nbf + mu] = value;
                        }
                    }
                    for (index, density) in densities.spins.iter().enumerate() {
                        gemm::gemm(
                            Order::Fused,
                            Mode::Overwrite,
                            Op::N,
                            MatRef::new(density, nbf, nbf, nbf)?,
                            Op::N,
                            MatRef::new(coefficients, nbf, nbf, nbf)?,
                            MatMut::new(half, nbf, nbf, nbf)?,
                        )?;
                        let mode = if index == 0 {
                            Mode::Overwrite
                        } else {
                            Mode::Accumulate
                        };
                        gemm::gemm(
                            Order::Fused,
                            mode,
                            Op::N,
                            MatRef::new(half, nbf, nbf, nbf)?,
                            Op::N,
                            MatRef::new(density, nbf, nbf, nbf)?,
                            MatMut::new(out, nbf, nbf, nbf)?,
                        )?;
                    }
                }
                let scale = 0.5 * charge;
                for (value, d) in out.iter_mut().zip(&densities.total) {
                    *value = densities.weight * *value + scale * d;
                }
                Ok(())
            },
        )
}

/// The two-electron contribution to the nuclear gradient of a density-fitted
/// energy, `dE₂/dR` per atom in Hartree per bohr.
///
/// `alpha` and `beta` are the spin densities `Pˢ = Σ_occ C Cᵀ`, as
/// [`crate::gradient::two_electron_scaled`] takes them (a closed shell hands
/// half its total density twice), `auxiliary` is the set the SCF fitted over,
/// and `exact_exchange` is the fraction of Hartree–Fock exchange. The fit is
/// made here; a caller that holds the SCF's own ([`df::FitFactors`]) hands
/// it to [`two_electron_from_fit`] and pays for neither the three-centre
/// integrals nor the metric's eigenvectors again.
///
/// # Errors
/// [`QError::Numeric`] for a density that is not `nbf × nbf`; the fit's own
/// refusals (an empty basis, a shell above the kernel's ceiling); the memory
/// budget's; cancellation.
pub fn two_electron(
    ctx: &Ctx,
    basis: &BasisSet,
    auxiliary: &BasisSet,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
    exact_exchange: f64,
) -> Result<Vec<[f64; 3]>> {
    check(basis, alpha, "alpha")?;
    check(basis, beta, "beta")?;
    let factors = df::fit_packed_with_root(&ctx.child("ints/df/gradient"), basis, auxiliary)?;
    two_electron_from_fit(ctx, basis, auxiliary, &factors, alpha, beta, exact_exchange)
}

/// [`two_electron`] on a fit already made: the tensor a fitted SCF built its
/// Fock matrices from and the inverse root it absorbed.
///
/// `factors` must be the fit of `basis` over `auxiliary` at this geometry
/// ([`df::fit_packed_with_root`]); the shapes are checked, the geometry
/// cannot be and is the caller's.
///
/// # Errors
/// As [`two_electron`], and [`QError::Numeric`] for factors of another shape.
#[allow(
    clippy::too_many_lines,
    reason = "one pipeline in order: the charges, then a batch of Z at a time, then the two-centre term"
)]
pub fn two_electron_from_fit(
    ctx: &Ctx,
    basis: &BasisSet,
    auxiliary: &BasisSet,
    factors: &df::FitFactors,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
    exact_exchange: f64,
) -> Result<Vec<[f64; 3]>> {
    check(basis, alpha, "alpha")?;
    check(basis, beta, "beta")?;
    let ctx = ctx.child("ints/df/gradient");
    let nbf = basis.n_functions();
    let naux = auxiliary.n_functions();
    let (pairs, square) = (df::pair_count(nbf), nbf * nbf);
    let kept = factors.fitted.naux;
    let fitted = factors.fitted.b.as_slice();
    if factors.fitted.nbf != nbf
        || fitted.len() != kept * pairs
        || factors.root.rows() != naux
        || factors.root.cols() != kept
    {
        return Err(QError::Numeric {
            operation: "df_gradient::two_electron_from_fit".into(),
            message: format!(
                "the fit holds {} entries for {} functions and its inverse root is {}x{}; the \
                 basis has {nbf} functions and the auxiliary set {naux}",
                fitted.len(),
                factors.fitted.nbf,
                factors.root.rows(),
                factors.root.cols()
            ),
        });
    }
    let batches = aux_batches(auxiliary);
    let widest = batches.iter().map(|b| b.3).max().unwrap_or(0);
    // The inverse root by rows, and beside it per batch: the coefficients
    // (packed), `Z` (square) and its fold into the kept directions.
    df::check_budget(&ctx, naux * kept + widest * (pairs + square + kept))?;
    // `L`, row-major `naux × kept`: a batch of its rows is contiguous.
    let root = row_major(&factors.root);

    // `D = Pᵅ + Pᵝ` and `c_Q = Σ C^Q_μν D_μν = Σ_p L_Qp (B^p · D)`.
    let (alpha_rows, beta_rows) = (row_major(alpha), row_major(beta));
    let total: Vec<f64> = alpha_rows
        .iter()
        .zip(&beta_rows)
        .map(|(a, b)| a + b)
        .collect();
    let mut weighted = vec![0.0; pairs];
    for mu in 0..nbf {
        for nu in 0..=mu {
            let fold = if mu == nu { 1.0 } else { 2.0 };
            weighted[df::pair_index(mu, nu)] = fold * total[mu * nbf + nu];
        }
    }
    let projected: Vec<f64> = fitted
        .par_chunks(pairs)
        .map(|row| {
            row.iter()
                .zip(&weighted)
                .fold(0.0, |acc, (b, d)| b.mul_add(*d, acc))
        })
        .collect();
    let charges: Vec<f64> = root
        .chunks(kept)
        .map(|row| {
            row.iter()
                .zip(&projected)
                .fold(0.0, |acc, (l, d)| l.mul_add(*d, acc))
        })
        .collect();
    // One spin's `Pˢ C^Q Pˢ` when the two are the same matrix.
    let same = alpha == beta;
    let densities = Densities {
        weight: -0.5 * exact_exchange * if same { 2.0 } else { 1.0 },
        spins: if same {
            vec![alpha_rows]
        } else {
            vec![alpha_rows, beta_rows]
        },
        total,
    };

    let (shells, fitting) = (&basis.shells, &auxiliary.shells);
    let (offsets, aux_offsets) = (basis.shell_offsets(), auxiliary.shell_offsets());
    let n_atoms = shells
        .iter()
        .chain(fitting.iter())
        .map(|s| s.atom)
        .max()
        .unwrap_or(0)
        + 1;
    // The orbital shell pairs and their two distributions, `(μν|` and `(νμ|`,
    // built once for every batch.
    let shell_pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .collect();
    let distributions: Vec<(md::Distribution<'_>, md::Distribution<'_>)> = shell_pairs
        .par_iter()
        .map(|&(i, j)| {
            (
                md::Distribution::pair(&shells[i], &shells[j]),
                md::Distribution::pair(&shells[j], &shells[i]),
            )
        })
        .collect();
    let lone: Vec<md::Distribution<'_>> = fitting.iter().map(md::Distribution::single).collect();

    let mut out = vec![[0.0; 3]; n_atoms];
    // `ζ_PQ = Σ_μν C^P_μν Z^Q_μν`, row-major, a batch of columns at a time.
    let mut zeta = vec![0.0; naux * naux];
    let mut packed = vec![0.0; widest * pairs];
    let mut z = vec![0.0; widest * square];
    let mut folded = vec![0.0; kept * widest];
    for &(first, last, start, nb) in &batches {
        ctx.check_cancelled()?;
        let (packed, z, folded) = (
            &mut packed[..nb * pairs],
            &mut z[..nb * square],
            &mut folded[..kept * nb],
        );
        // The batch's coefficients, `C^Q = Σ_p L_Qp B^p`, packed.
        gemm::gemm_par(
            Order::Fused,
            Mode::Overwrite,
            Op::N,
            MatRef::new(&root[start * kept..], nb, kept, kept)?,
            Op::N,
            MatRef::new(fitted, kept, pairs, pairs)?,
            MatMut::new(packed, nb, pairs, pairs)?,
        )?;
        z_batch(
            &ctx,
            nbf,
            packed,
            &densities,
            &charges[start..start + nb],
            z,
        )?;
        let z = &*z;
        // `ζ[·, batch] = L (B · Zᵀ)`: `Z` packed over its lower triangle, the
        // off-diagonal pairs counted twice, in the coefficients' place.
        packed
            .par_chunks_mut(pairs)
            .zip(z.par_chunks(square))
            .for_each(|(row, matrix)| {
                for mu in 0..nbf {
                    for nu in 0..=mu {
                        let fold = if mu == nu { 1.0 } else { 2.0 };
                        row[df::pair_index(mu, nu)] = fold * matrix[mu * nbf + nu];
                    }
                }
            });
        gemm::gemm_par(
            Order::Fused,
            Mode::Overwrite,
            Op::N,
            MatRef::new(fitted, kept, pairs, pairs)?,
            Op::T,
            MatRef::new(packed, nb, pairs, pairs)?,
            MatMut::new(folded, kept, nb, nb)?,
        )?;
        gemm::gemm_par(
            Order::Fused,
            Mode::Overwrite,
            Op::N,
            MatRef::new(&root, naux, kept, kept)?,
            Op::N,
            MatRef::new(folded, kept, nb, nb)?,
            MatMut::new(&mut zeta[start..], naux, nb, naux)?,
        )?;

        // The three-centre term of this batch, one task per orbital shell
        // pair, summed in pair order so the result does not depend on the
        // schedule.
        let partials: Vec<Result<Vec<[f64; 3]>>> = shell_pairs
            .par_iter()
            .zip(&distributions)
            .map(|(&(i, j), (forward, mirrored))| {
                ctx.check_cancelled()?;
                let mut out = vec![[0.0; 3]; n_atoms];
                let (si, sj) = (&shells[i], &shells[j]);
                let (ni, nj) = (si.size(), sj.size());
                // `Z` is symmetric in its orbital pair: the mirrored pair
                // contributes the same again.
                let degeneracy = if i == j { 1.0 } else { 2.0 };
                for k in first..last {
                    let sk = &fitting[k];
                    let nk = sk.size();
                    let local = aux_offsets[k] - start;
                    let at = |m: usize, n: usize, o: usize| {
                        (local + o) * square + (offsets[i] + m) * nbf + offsets[j] + n
                    };
                    // Nothing to weigh an auxiliary shell's derivatives by.
                    let live =
                        (0..nk).any(|o| (0..ni).any(|m| (0..nj).any(|n| z[at(m, n, o)] != 0.0)));
                    if !live {
                        continue;
                    }
                    let d_a = md::coulomb_derivative_block(forward, &lone[k]);
                    // `(νμ|P)`: the orbital indices come back transposed.
                    let d_b = md::coulomb_derivative_block(mirrored, &lone[k]);
                    for m in 0..ni {
                        for n in 0..nj {
                            for o in 0..nk {
                                let factor = 2.0 * degeneracy * z[at(m, n, o)];
                                if factor == 0.0 {
                                    continue;
                                }
                                let (ia, ib) = ((m * nj + n) * nk + o, (n * ni + m) * nk + o);
                                for axis in 0..3 {
                                    let (a, b) = (d_a[axis][ia], d_b[axis][ib]);
                                    out[si.atom][axis] += factor * a;
                                    out[sj.atom][axis] += factor * b;
                                    // The auxiliary centre, by translational
                                    // invariance.
                                    out[sk.atom][axis] -= factor * (a + b);
                                }
                            }
                        }
                    }
                }
                Ok(out)
            })
            .collect();
        for partial in partials {
            for (acc, contribution) in out.iter_mut().zip(&partial?) {
                for axis in 0..3 {
                    acc[axis] += contribution[axis];
                }
            }
        }
    }
    drop((packed, z, folded));
    // Row-major `ζ_PQ` read column-major is its transpose; the gradient only
    // ever takes `ζ_PQ + ζ_QP`.
    let zeta = Matrix::from_col_major(naux, naux, zeta)?;

    // The two-centre term. Shells on one atom move together and contribute
    // nothing.
    for (k, sk) in fitting.iter().enumerate() {
        for (l, sl) in fitting.iter().enumerate().take(k) {
            if sk.atom == sl.atom {
                continue;
            }
            ctx.check_cancelled()?;
            let derivative = md::coulomb_derivative_block(&lone[k], &lone[l]);
            let (nk, nl) = (sk.size(), sl.size());
            for m in 0..nk {
                for o in 0..nl {
                    let (p, q) = (aux_offsets[k] + m, aux_offsets[l] + o);
                    // Both orders of the pair.
                    let weight = zeta.get(p, q) + zeta.get(q, p);
                    for axis in 0..3 {
                        let d = derivative[axis][m * nl + o];
                        out[sk.atom][axis] -= weight * d;
                        out[sl.atom][axis] += weight * d;
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::io::Format;
    use qemicore_mol::{Atom, Molecule, Point};

    fn water() -> Molecule {
        qemicore_mol::io::parse(
            "3\n\nO 0 0 0.02\nH 0.03 0.757 0.587\nH 0 -0.72 0.61\n",
            Format::Xyz,
            0,
            1,
        )
        .expect("mol")
    }

    /// A symmetric matrix that is nobody's density: the expression is the
    /// derivative at fixed matrices, whatever they are.
    fn matrix(nbf: usize, seed: usize) -> Matrix<f64> {
        let mut out = Matrix::zeros(nbf, nbf);
        for mu in 0..nbf {
            for nu in 0..=mu {
                let value = 0.05 * ((mu * 7 + nu * 3 + seed) % 11) as f64 - 0.2;
                out.set(mu, nu, value);
                out.set(nu, mu, value);
            }
        }
        out
    }

    /// The fitted two-electron energy at fixed matrices, from the integrals
    /// alone.
    fn energy(
        ctx: &Ctx,
        mol: &Molecule,
        names: (&str, &str),
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
        exact_exchange: f64,
    ) -> f64 {
        let basis = BasisSet::build(names.0, mol).expect("basis");
        let auxiliary = BasisSet::build(names.1, mol).expect("auxiliary");
        let (nbf, naux) = (basis.n_functions(), auxiliary.n_functions());
        let found = df::three_centre(ctx, &basis, &auxiliary).expect("integrals");
        let root = df::inverse_root(ctx, &found.metric).expect("root");
        let inverse = root.matmul(&root.transpose()).expect("inverse");
        let at = |mu: usize, nu: usize, p: usize| found.three[(mu * nbf + nu) * naux + p];
        // d_P = Σ D (μν|P), and the Coulomb energy ½ dᵀ J⁻¹ d.
        let mut d = vec![0.0; naux];
        for mu in 0..nbf {
            for nu in 0..nbf {
                let total = alpha.get(mu, nu) + beta.get(mu, nu);
                for (p, value) in d.iter_mut().enumerate() {
                    *value += total * at(mu, nu, p);
                }
            }
        }
        let mut out = 0.0;
        for p in 0..naux {
            for q in 0..naux {
                out += 0.5 * d[p] * inverse.get(p, q) * d[q];
            }
        }
        // Exchange: −½ x Σ_s Σ_PQ J⁻¹_PQ tr[Pˢ A^P Pˢ A^Q].
        for density in [alpha, beta] {
            let dressed: Vec<Matrix<f64>> = (0..naux)
                .map(|p| {
                    let mut a = Matrix::zeros(nbf, nbf);
                    for mu in 0..nbf {
                        for nu in 0..nbf {
                            a.set(mu, nu, at(mu, nu, p));
                        }
                    }
                    density.matmul(&a).expect("product")
                })
                .collect();
            for p in 0..naux {
                for q in 0..naux {
                    let mut trace = 0.0;
                    for mu in 0..nbf {
                        for nu in 0..nbf {
                            trace += dressed[p].get(mu, nu) * dressed[q].get(nu, mu);
                        }
                    }
                    out -= 0.5 * exact_exchange * inverse.get(p, q) * trace;
                }
            }
        }
        out
    }

    fn displaced(mol: &Molecule, atom: usize, axis: usize, step: f64) -> Molecule {
        let atoms = mol
            .atoms
            .iter()
            .enumerate()
            .map(|(index, a)| {
                let mut xyz = [a.position.x, a.position.y, a.position.z];
                if index == atom {
                    xyz[axis] += step;
                }
                Atom {
                    z: a.z,
                    position: Point {
                        x: xyz[0],
                        y: xyz[1],
                        z: xyz[2],
                    },
                }
            })
            .collect();
        Molecule::new(atoms, mol.charge, mol.multiplicity).expect("displaced")
    }

    /// **The gradient is the derivative of the fitted energy.** At fixed
    /// matrices, a central difference of the fitted two-electron energy —
    /// rebuilt from the three-centre integrals and the metric at each
    /// displaced geometry — against the analytic expression, on every atom
    /// and axis: Coulomb alone, half and full exchange, the two spins
    /// different. Spherical `d` functions in the orbital set and up to `g` in
    /// the auxiliary one.
    #[test]
    fn the_fitted_gradient_is_the_derivative_of_the_fitted_energy() {
        let ctx = Ctx::new();
        let mol = water();
        let names = ("cc-pVDZ", "def2-universal-JKFIT");
        let basis = BasisSet::build(names.0, &mol).expect("basis");
        let auxiliary = BasisSet::build(names.1, &mol).expect("auxiliary");
        let nbf = basis.n_functions();
        let (alpha, beta) = (matrix(nbf, 0), matrix(nbf, 4));
        // A central difference at two steps, extrapolated. The test matrices
        // are large, so the energies carry rounding noise of about 1e-9 Eh:
        // steps of a few thousandths of a bohr keep it under the tolerance
        // (measured: at 1e-3 the noise is 1e-5, at 4e-3 it is 3e-6 and of
        // random sign).
        let step = 4e-3;
        for exact_exchange in [0.0, 0.5, 1.0] {
            let found = two_electron(&ctx, &basis, &auxiliary, &alpha, &beta, exact_exchange)
                .expect("gradient");
            let scale = found
                .iter()
                .flatten()
                .fold(0.0_f64, |acc, g| acc.max(g.abs()));
            let central = |atom: usize, axis: usize, h: f64| {
                let at = |shift: f64| {
                    energy(
                        &ctx,
                        &displaced(&mol, atom, axis, shift),
                        names,
                        &alpha,
                        &beta,
                        exact_exchange,
                    )
                };
                (at(h) - at(-h)) / (2.0 * h)
            };
            assert_eq!(found.len(), mol.atoms.len());
            for (atom, components) in found.iter().enumerate() {
                for (axis, analytic) in components.iter().enumerate() {
                    let numerical =
                        (4.0 * central(atom, axis, step) - central(atom, axis, 2.0 * step)) / 3.0;
                    assert!(
                        (analytic - numerical).abs() < 8e-6,
                        "exchange {exact_exchange}, atom {atom}, axis {axis}: analytic \
                         {analytic} against {numerical}"
                    );
                }
            }
            // The whole molecule translated: no force.
            for axis in 0..3 {
                let net: f64 = found.iter().map(|g| g[axis]).sum();
                assert!(net.abs() < 1e-9 * scale.max(1.0), "axis {axis}: net {net}");
            }
        }
    }

    /// A closed shell handed as two equal halves takes the shared-spin path
    /// and gives what the general one does.
    #[test]
    fn equal_spins_take_one_exchange_and_give_the_same_gradient() {
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let auxiliary = BasisSet::build("def2-universal-JKFIT", &mol).expect("auxiliary");
        let half = matrix(basis.n_functions(), 2);
        // The same numbers in a second matrix that is not the same object but
        // compares equal, and one that differs in the last place.
        let twin = half.clone();
        let mut nudged = half.clone();
        nudged.set(0, 0, half.get(0, 0) * (1.0 + 1e-15));
        let shared = two_electron(&ctx, &basis, &auxiliary, &half, &twin, 1.0).expect("shared");
        let general = two_electron(&ctx, &basis, &auxiliary, &half, &nudged, 1.0).expect("general");
        for (a, b) in shared.iter().flatten().zip(general.iter().flatten()) {
            assert!((a - b).abs() < 1e-10, "{a} against {b}");
        }
    }
}
