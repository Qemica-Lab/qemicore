//! Orbital-rotation derivatives of a fixed-density energy, and the
//! trust-region Newton step taken on them.
//!
//! With the orbitals rotated as `C → C·exp(K)`, `K` real antisymmetric with
//! `K[a,p] = x_ap = −K[p,a]`, and the densities `D`, `d` held fixed, the
//! energy `E = Σ h_pq D_pq + ½ Σ (pq|rs) d_pqrs` has
//!
//! ```text
//! F_pq   = Σ_r D_pr h_qr + Σ_rst d_prst (qr|st)             generalised Fock
//! ∂E/∂x_ap = 2 (F_pa − F_ap)                                 gradient
//! ∂²E/∂x_ap ∂x_br = (1 − P_pa)(1 − P_rb) T_parb             Hessian
//! T_pqrs = 2 D_pr h_qs − (F_pr + F_rp) δ_qs + 2 Y_pqrs
//! Y_pqrs = Σ_mn [(d_pmrn + d_pmnr)(qm|ns) + d_prmn (qs|mn)]
//! ```
//!
//! where `P_pa` exchanges the two indices of a pair. These are the standard
//! expressions for a general density (Siegbahn, Almlöf, Heiberg and Roos give
//! them specialised to a complete active space); the transcription is not
//! trusted on that: the unit tests below differentiate a brute-force
//! integral-transformed energy numerically, for random densities, and compare
//! both derivatives element by element.
//!
//! `D` and `d` vanish unless every index is occupied (core or active), so
//! `F` has non-zero rows only for occupied `p`, and `Y` only for occupied
//! `p` and `r`. The second Fock term of `T` does not vanish with them, which
//! is why `F` is stored over all orbitals.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use rayon::prelude::*;

use super::rdm::Occupied;

/// Eigenvalue floor of the level-shifted Hessian a step is solved with.
///
/// A rotation the energy does not depend on — an active orbital the
/// wavefunction leaves exactly full or empty — has zero gradient and zero
/// curvature, and its Newton step is `0/0`. Shifting the spectrum to at least
/// this floor makes that step zero instead, and leaves a Hessian whose
/// eigenvalues are all above it untouched.
pub(super) const CURVATURE_FLOOR: f64 = 1e-6;

/// How the orbital columns are divided, in the internal order: frozen core,
/// rotated core, active, virtual.
#[derive(Debug, Clone, Copy)]
pub(super) struct Layout {
    /// Doubly occupied orbitals that are never rotated.
    pub frozen: usize,
    /// All doubly occupied orbitals, the frozen ones included.
    pub core: usize,
    /// Active orbitals.
    pub active: usize,
    /// All orbitals.
    pub orbitals: usize,
}

impl Layout {
    /// Occupied orbitals: core and active.
    pub(super) fn occupied(&self) -> usize {
        self.core + self.active
    }

    /// The non-redundant rotations `(a, p)`, `a` in a higher class than `p`:
    /// core–active and core–virtual for every rotated core orbital, then
    /// active–virtual. Rotations inside a class leave a complete-active-space
    /// energy unchanged and are not parameters.
    pub(super) fn rotations(&self) -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        for p in self.frozen..self.core {
            for a in self.core..self.orbitals {
                pairs.push((a, p));
            }
        }
        for p in self.core..self.occupied() {
            for a in self.occupied()..self.orbitals {
                pairs.push((a, p));
            }
        }
        pairs
    }
}

/// The generalised Fock matrix, flat `n × n` row-major, zero in the rows of
/// unoccupied orbitals.
pub(super) fn generalized_fock(
    ctx: &Ctx,
    h: &Matrix<f64>,
    g: &[f64],
    density: &Occupied,
) -> Result<Vec<f64>> {
    let n = h.rows();
    let o = density.n;
    generalized_fock_with(ctx, h, density, |q, r, s| {
        &g[((q * n + r) * n + s) * n..][..o]
    })
}

/// [`generalized_fock`] with the integrals read through a function:
/// `integrals(q, r, s)` is `(qr|st)` over the occupied `t`, for any orbital `q` and occupied `r`
/// and `s`. Those are the only integrals the matrix contains, so a caller
/// that holds no `n⁴` array supplies them from the block it does hold.
pub(super) fn generalized_fock_with<'g>(
    ctx: &Ctx,
    h: &Matrix<f64>,
    density: &Occupied,
    integrals: impl Fn(usize, usize, usize) -> &'g [f64] + Sync,
) -> Result<Vec<f64>> {
    let n = h.rows();
    let o = density.n;
    let mut fock = vec![0.0; n * n];
    if o == 0 {
        return Ok(fock);
    }
    fock[..o * n]
        .par_chunks_mut(n)
        .enumerate()
        .try_for_each(|(p, row)| -> Result<()> {
            ctx.check_cancelled()?;
            for (q, out) in row.iter_mut().enumerate() {
                let mut acc = 0.0;
                for r in 0..o {
                    acc += density.one[p * o + r] * h.get(q, r);
                    for s in 0..o {
                        let two = &density.two[((p * o + r) * o + s) * o..][..o];
                        let integrals = integrals(q, r, s);
                        for (x, y) in two.iter().zip(integrals) {
                            acc += x * y;
                        }
                    }
                }
                *out = acc;
            }
            Ok(())
        })?;
    Ok(fock)
}

/// `E = ½ (Σ D_pq h_pq + Σ_p F_pp)`: the energy of the densities, from the
/// Fock matrix already contracted with them.
pub(super) fn density_energy(h: &Matrix<f64>, fock: &[f64], density: &Occupied) -> f64 {
    let n = h.rows();
    let o = density.n;
    let mut energy = 0.0;
    for p in 0..o {
        energy += fock[p * n + p];
        for q in 0..o {
            energy += density.one[p * o + q] * h.get(p, q);
        }
    }
    0.5 * energy
}

/// `2 (F_pa − F_ap)` for each rotation `(a, p)`.
pub(super) fn gradient(fock: &[f64], n: usize, rotations: &[(usize, usize)]) -> Vec<f64> {
    rotations
        .iter()
        .map(|&(a, p)| 2.0 * (fock[p * n + a] - fock[a * n + p]))
        .collect()
}

/// The orbital Hessian over `rotations`, symmetric.
///
/// `O(o⁴n²)` time for `o` occupied and `n` orbitals, `o²n²` doubles for the
/// intermediate `Y` and the square of the rotation count for the result.
pub(super) fn hessian(
    ctx: &Ctx,
    h: &Matrix<f64>,
    g: &[f64],
    density: &Occupied,
    fock: &[f64],
    rotations: &[(usize, usize)],
) -> Result<Matrix<f64>> {
    let n = h.rows();
    let g_at = |p: usize, q: usize, r: usize, s: usize| g[((p * n + q) * n + r) * n + s];
    hessian_with(ctx, h, density, fock, rotations, g_at, g_at)
}

/// [`hessian`] with the integrals read through two functions:
/// `exchange(q, m, k, s)` is `(qm|ks)` and `coulomb(q, s, m, k)` is `(qs|mk)`,
/// each for any orbitals `q`, `s` and occupied `m`, `k`. No other integral
/// enters the Hessian at fixed densities, so two arrays of `o²n²` numbers
/// carry it and the `n⁴` array is not needed.
pub(super) fn hessian_with(
    ctx: &Ctx,
    h: &Matrix<f64>,
    density: &Occupied,
    fock: &[f64],
    rotations: &[(usize, usize)],
    exchange: impl Fn(usize, usize, usize, usize) -> f64 + Sync,
    coulomb: impl Fn(usize, usize, usize, usize) -> f64 + Sync,
) -> Result<Matrix<f64>> {
    let n = h.rows();
    let o = density.n;
    let d_at = |p: usize, q: usize, r: usize, s: usize| density.two[((p * o + q) * o + r) * o + s];

    // Y[p, q, r, s], p and r occupied, q and s any orbital.
    let mut y = vec![0.0; o * n * o * n];
    if o > 0 {
        y.par_chunks_mut(n * o * n)
            .enumerate()
            .try_for_each(|(p, slab)| -> Result<()> {
                ctx.check_cancelled()?;
                let mut exchange_density = vec![0.0; o * o];
                let mut coulomb_density = vec![0.0; o * o];
                for r in 0..o {
                    for m in 0..o {
                        for k in 0..o {
                            exchange_density[m * o + k] = d_at(p, m, r, k) + d_at(p, m, k, r);
                            coulomb_density[m * o + k] = d_at(p, r, m, k);
                        }
                    }
                    for q in 0..n {
                        for s in 0..n {
                            let mut acc = 0.0;
                            for m in 0..o {
                                for k in 0..o {
                                    acc += exchange_density[m * o + k] * exchange(q, m, k, s)
                                        + coulomb_density[m * o + k] * coulomb(q, s, m, k);
                                }
                            }
                            slab[(q * o + r) * n + s] = acc;
                        }
                    }
                }
                Ok(())
            })?;
    }

    let term = |w: usize, x: usize, yy: usize, z: usize| -> f64 {
        let mut value = 0.0;
        if w < o && yy < o {
            value += 2.0 * density.one[w * o + yy] * h.get(x, z)
                + 2.0 * y[((w * n + x) * o + yy) * n + z];
        }
        if x == z {
            value -= fock[w * n + yy] + fock[yy * n + w];
        }
        value
    };
    let count = rotations.len();
    let mut rows = vec![0.0; count * count];
    if count > 0 {
        rows.par_chunks_mut(count)
            .enumerate()
            .try_for_each(|(i, row)| -> Result<()> {
                ctx.check_cancelled()?;
                let (a, p) = rotations[i];
                for (out, &(b, r)) in row.iter_mut().zip(rotations) {
                    *out =
                        term(p, a, r, b) - term(a, p, r, b) - term(p, a, b, r) + term(a, p, b, r);
                }
                Ok(())
            })?;
    }
    let mut out = Matrix::square(count);
    for i in 0..count {
        for j in 0..=i {
            let value = 0.5 * rows[i * count + j] + 0.5 * rows[j * count + i];
            if !value.is_finite() {
                return Err(QError::Numeric {
                    operation: "casscf/hessian".into(),
                    message: "the orbital Hessian is not finite".into(),
                });
            }
            out.set(i, j, value);
            out.set(j, i, value);
        }
    }
    Ok(out)
}

/// The orbital Hessian of [`hessian_with`] applied to `x`, without forming
/// the Hessian or its intermediate `Y`.
///
/// With `K` the antisymmetric generator of `x` (`K[a,p] = x_ap = −K[p,a]`),
/// summing the Hessian's row over the rotations is summing
/// `T_parb − T_aprb` over every ordered pair `(b, r)` against `K[b,r]`, so
/// that `(H·x)_ap = M_pa − M_ap` with
///
/// ```text
/// M_wx = Σ_{y,z} T_wxyz K_zy
///      = 2 Σ_y D_wy (hK)_xy + 2 Σ_{y,z} Y_wxyz K_zy + ((F + Fᵀ) K)_wx
/// ```
///
/// The first two terms vanish unless `w` is occupied, and every rotation's
/// `p` is occupied, so only the occupied rows of `M` and, for a virtual
/// `a`, the Fock term of row `a` are needed. The `Y` term is contracted
/// through one-index-transformed integrals,
/// `A_x[m,k,y] = Σ_z (xm|kz) K_zy` and `B_x[m,k,y] = Σ_z (xz|mk) K_zy`,
/// one orbital `x` at a time:
///
/// ```text
/// Σ_{y,z} Y_wxyz K_zy = Σ_{m,k,y} [(d_wmyk + d_wmky) A_x[m,k,y] + d_wymk B_x[m,k,y]]
/// ```
///
/// `O(n²o³ + n·o⁴ + r·n)` time for `n` orbitals, `o` occupied and `r`
/// rotations; `n² + 3·n·o + 2·o⁴` doubles and `2·o³` per thread
/// ([`super::krylov::applied_doubles`] counts them). Each orbital `x` is one
/// task writing its own slots, summed in a fixed order, so the result does
/// not depend on the thread count. The integrals are read through the
/// functions of [`hessian_with`].
///
/// # Errors
/// [`QError::Cancelled`] on cancellation, [`QError::Numeric`] when the
/// product is not finite, [`QError::Internal`] when `x` does not have one
/// entry per rotation.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the fixed-density quantities, the rotations, the vector and the two integral classes; \
              the three terms of M read together"
)]
pub(super) fn hessian_product_with(
    ctx: &Ctx,
    h: &Matrix<f64>,
    density: &Occupied,
    fock: &[f64],
    rotations: &[(usize, usize)],
    x: &[f64],
    exchange: impl Fn(usize, usize, usize, usize) -> f64 + Sync,
    coulomb: impl Fn(usize, usize, usize, usize) -> f64 + Sync,
) -> Result<Vec<f64>> {
    let n = h.rows();
    let o = density.n;
    if x.len() != rotations.len() {
        return Err(QError::Internal {
            location: "corr/casscf/hessian".into(),
            message: format!(
                "a vector of {} entries applied to a Hessian over {} rotations",
                x.len(),
                rotations.len()
            ),
        });
    }
    if o == 0 || rotations.is_empty() {
        return Ok(vec![0.0; rotations.len()]);
    }
    let mut k = vec![0.0; n * n];
    for (&(a, p), &value) in rotations.iter().zip(x) {
        k[a * n + p] = value;
        k[p * n + a] = -value;
    }
    // The occupied columns of K, row-major over z, and of hK.
    let mut columns = vec![0.0; n * o];
    for z in 0..n {
        columns[z * o..(z + 1) * o].copy_from_slice(&k[z * n..z * n + o]);
    }
    let mut hk = vec![0.0; n * o];
    for (row, out) in hk.chunks_mut(o).enumerate() {
        for z in 0..n {
            let value = h.get(row, z);
            for (acc, kz) in out.iter_mut().zip(&columns[z * o..(z + 1) * o]) {
                *acc += value * kz;
            }
        }
    }
    // The densities in the order the contraction reads them:
    // exchange_density[w][(m·o + k)·o + y] = d_wmyk + d_wmky and
    // coulomb_density[w][(m·o + k)·o + y] = d_wymk.
    let d_at = |p: usize, q: usize, r: usize, s: usize| density.two[((p * o + q) * o + r) * o + s];
    let cube = o * o * o;
    let mut exchange_density = vec![0.0; o * cube];
    let mut coulomb_density = vec![0.0; o * cube];
    for w in 0..o {
        for m in 0..o {
            for kk in 0..o {
                for y in 0..o {
                    let slot = w * cube + (m * o + kk) * o + y;
                    exchange_density[slot] = d_at(w, m, y, kk) + d_at(w, m, kk, y);
                    coulomb_density[slot] = d_at(w, y, m, kk);
                }
            }
        }
    }

    // Σ_{y,z} Y_wxyz K_zy for every occupied w, one orbital x per task.
    let mut two_body = vec![0.0; n * o];
    two_body.par_chunks_mut(o).enumerate().try_for_each_init(
        || (vec![0.0; cube], vec![0.0; cube]),
        |(transformed_exchange, transformed_coulomb), (column, out)| -> Result<()> {
            ctx.check_cancelled()?;
            transformed_exchange.fill(0.0);
            transformed_coulomb.fill(0.0);
            for m in 0..o {
                for kk in 0..o {
                    let base = (m * o + kk) * o;
                    let a_x = &mut transformed_exchange[base..base + o];
                    let b_x = &mut transformed_coulomb[base..base + o];
                    for z in 0..n {
                        let e = exchange(column, m, kk, z);
                        let c = coulomb(column, z, m, kk);
                        for ((a, b), kz) in a_x
                            .iter_mut()
                            .zip(b_x.iter_mut())
                            .zip(&columns[z * o..(z + 1) * o])
                        {
                            *a += e * kz;
                            *b += c * kz;
                        }
                    }
                }
            }
            for (w, slot) in out.iter_mut().enumerate() {
                let ex = &exchange_density[w * cube..(w + 1) * cube];
                let co = &coulomb_density[w * cube..(w + 1) * cube];
                let mut acc = 0.0;
                for (((a, b), dx), dc) in transformed_exchange
                    .iter()
                    .zip(transformed_coulomb.iter())
                    .zip(ex)
                    .zip(co)
                {
                    acc += dx * a + dc * b;
                }
                *slot = 2.0 * acc;
            }
            Ok(())
        },
    )?;

    // ((F + Fᵀ) K)_wx, for any w.
    let fock_term = |w: usize, column: usize| -> f64 {
        let mut acc = 0.0;
        for y in 0..n {
            acc += (fock[w * n + y] + fock[y * n + w]) * k[y * n + column];
        }
        acc
    };
    // M_wx for an occupied w.
    let occupied_row = |w: usize, column: usize| -> f64 {
        let mut one = 0.0;
        for (d, hky) in density.one[w * o..(w + 1) * o]
            .iter()
            .zip(&hk[column * o..(column + 1) * o])
        {
            one += d * hky;
        }
        two_body[column * o + w] + 2.0 * one + fock_term(w, column)
    };
    let out: Vec<f64> = rotations
        .par_iter()
        .map(|&(a, p)| {
            let backward = if a < o {
                occupied_row(a, p)
            } else {
                fock_term(a, p)
            };
            occupied_row(p, a) - backward
        })
        .collect();
    if !out.iter().all(|value| value.is_finite()) {
        return Err(QError::Numeric {
            operation: "casscf/hessian".into(),
            message: "the orbital Hessian applied to a vector is not finite".into(),
        });
    }
    Ok(out)
}

/// The diagonal of the orbital Hessian of [`hessian_with`], each element
/// from the integrals it contains: `O(r·o²)` time and no intermediate.
///
/// # Errors
/// [`QError::Cancelled`] on cancellation, [`QError::Numeric`] when an
/// element is not finite.
pub(super) fn hessian_diagonal_with(
    ctx: &Ctx,
    h: &Matrix<f64>,
    density: &Occupied,
    fock: &[f64],
    rotations: &[(usize, usize)],
    exchange: impl Fn(usize, usize, usize, usize) -> f64 + Sync,
    coulomb: impl Fn(usize, usize, usize, usize) -> f64 + Sync,
) -> Result<Vec<f64>> {
    let n = h.rows();
    let o = density.n;
    let d_at = |p: usize, q: usize, r: usize, s: usize| density.two[((p * o + q) * o + r) * o + s];
    // Y_wxyz in the summation order of hessian_with.
    let y_element = |w: usize, x: usize, yy: usize, z: usize| -> f64 {
        let mut acc = 0.0;
        for m in 0..o {
            for kk in 0..o {
                acc += (d_at(w, m, yy, kk) + d_at(w, m, kk, yy)) * exchange(x, m, kk, z)
                    + d_at(w, yy, m, kk) * coulomb(x, z, m, kk);
            }
        }
        acc
    };
    let term = |w: usize, x: usize, yy: usize, z: usize| -> f64 {
        let mut value = 0.0;
        if w < o && yy < o {
            value += 2.0 * density.one[w * o + yy] * h.get(x, z) + 2.0 * y_element(w, x, yy, z);
        }
        if x == z {
            value -= fock[w * n + yy] + fock[yy * n + w];
        }
        value
    };
    let out = rotations
        .par_iter()
        .map(|&(a, p)| -> Result<f64> {
            ctx.check_cancelled()?;
            let value = term(p, a, p, a) - term(a, p, p, a) - term(p, a, a, p) + term(a, p, a, p);
            if value.is_finite() {
                Ok(value)
            } else {
                Err(QError::Numeric {
                    operation: "casscf/hessian".into(),
                    message: "the orbital Hessian's diagonal is not finite".into(),
                })
            }
        })
        .collect::<Result<Vec<f64>>>()?;
    Ok(out)
}

/// The spectral form of an orbital Hessian, in which every trust-region step
/// at one point is solved.
pub(super) struct Curvature {
    /// Eigenvalues, ascending.
    pub values: Vec<f64>,
    /// Eigenvectors in columns.
    pub vectors: Matrix<f64>,
    /// The gradient in the eigenvector basis.
    pub projected: Vec<f64>,
}

impl Curvature {
    /// Diagonalise `hessian` and project `gradient` on its eigenvectors.
    pub(super) fn new(ctx: &Ctx, hessian: &Matrix<f64>, gradient: &[f64]) -> Result<Self> {
        let (values, vectors) = linalg::eigh(ctx, hessian)?;
        let projected = (0..values.len())
            .map(|k| {
                let mut acc = 0.0;
                for (i, g) in gradient.iter().enumerate() {
                    acc += vectors.get(i, k) * g;
                }
                acc
            })
            .collect();
        Ok(Self {
            values,
            vectors,
            projected,
        })
    }

    /// The smallest eigenvalue.
    pub(super) fn lowest(&self) -> f64 {
        self.values[0]
    }

    /// The step in the eigenvector basis at level shift `shift`.
    fn shifted(&self, shift: f64) -> Vec<f64> {
        self.values
            .iter()
            .zip(&self.projected)
            .map(|(value, g)| -g / (value + shift))
            .collect()
    }

    /// The minimiser of the quadratic model inside a sphere of `radius`.
    ///
    /// The level shift is the smallest one that makes the shifted Hessian's
    /// spectrum start at [`CURVATURE_FLOOR`] — zero when it already does, in
    /// which case this is the Newton step — raised by bisection until the
    /// step fits the sphere. When the Hessian has a negative eigenvalue and
    /// the step at the smallest shift is still inside the sphere (the
    /// gradient has no component along the descending mode, as at a saddle
    /// point), the step is completed along the lowest eigenvector to the
    /// sphere's surface, where the model is lowest.
    ///
    /// Returns the step over the rotations and the model's predicted energy
    /// change, which is never positive.
    pub(super) fn step(&self, radius: f64, negative_curvature: f64) -> (Vec<f64>, f64) {
        self.assemble(self.solve(radius, negative_curvature))
    }

    /// The parts of [`Curvature::step`] before they are added up: the level
    /// shift chosen, the shifted Newton step in the eigenvector basis, and
    /// the length added along the lowest eigenvector in the saddle case.
    ///
    /// The shifted part solves `(H + shift)·x = −g` exactly in this basis;
    /// an iterative solver over a subspace measures its residual on that
    /// part alone, since the addition along a descending mode is not a
    /// solution of any shifted system.
    pub(super) fn solve(&self, radius: f64, negative_curvature: f64) -> Solution {
        let norm = |x: &[f64]| {
            let mut acc = 0.0;
            for value in x {
                acc += value * value;
            }
            acc.sqrt()
        };
        let base = (CURVATURE_FLOOR - self.lowest()).max(0.0);
        let reduced = self.shifted(base);
        if norm(&reduced) > radius {
            // The step norm decreases monotonically in the shift: bracket,
            // then bisect a fixed number of times.
            let mut low = base;
            let mut high = base.max(CURVATURE_FLOOR) * 2.0 + 1.0;
            while norm(&self.shifted(high)) > radius {
                low = high;
                high *= 2.0;
            }
            for _ in 0..200 {
                let middle = 0.5 * (low + high);
                if norm(&self.shifted(middle)) > radius {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            return Solution {
                shift: high,
                reduced: self.shifted(high),
                along: None,
            };
        }
        let along = (self.lowest() < -negative_curvature).then(|| {
            let inside = norm(&reduced);
            let along = (radius * radius - inside * inside).max(0.0).sqrt();
            // Down the gradient where it has a component, and a fixed
            // direction — the eigensolver's phase convention — where not.
            let direction = if self.projected[0] > 0.0 { -1.0 } else { 1.0 };
            direction * along
        });
        Solution {
            shift: base,
            reduced,
            along,
        }
    }

    /// The shifted part of a solution in the basis the Hessian was given
    /// in: `Σ_k vectors[·, k] · reduced[k]`.
    pub(super) fn shifted_part(&self, solution: &Solution) -> Vec<f64> {
        self.to_basis(&solution.reduced)
    }

    /// The whole step of a solution and the model's predicted energy change.
    pub(super) fn assemble(&self, solution: Solution) -> (Vec<f64>, f64) {
        let mut reduced = solution.reduced;
        if let Some(along) = solution.along {
            reduced[0] += along;
        }
        let mut predicted = 0.0;
        for ((x, value), g) in reduced.iter().zip(&self.values).zip(&self.projected) {
            predicted += g * x + 0.5 * value * x * x;
        }
        (self.to_basis(&reduced), predicted)
    }

    /// `Σ_k vectors[·, k] · reduced[k]`.
    fn to_basis(&self, reduced: &[f64]) -> Vec<f64> {
        let count = reduced.len();
        (0..count)
            .map(|i| {
                let mut acc = 0.0;
                for (k, x) in reduced.iter().enumerate() {
                    acc += self.vectors.get(i, k) * x;
                }
                acc
            })
            .collect()
    }
}

/// A trust-region step taken apart: see [`Curvature::solve`].
pub(super) struct Solution {
    /// The level shift of the Hessian the Newton part solves with.
    pub shift: f64,
    /// The shifted Newton step, in the eigenvector basis.
    pub reduced: Vec<f64>,
    /// The signed length added along the lowest eigenvector, when the
    /// Hessian has a descending mode the shifted step leaves inside the
    /// sphere.
    pub along: Option<f64>,
}

/// The antisymmetric generator `K[a,p] = x`, `K[p,a] = −x` of a step.
pub(super) fn generator(n: usize, rotations: &[(usize, usize)], step: &[f64]) -> Matrix<f64> {
    let mut k = Matrix::square(n);
    for (&(a, p), &x) in rotations.iter().zip(step) {
        k.set(a, p, x);
        k.set(p, a, -x);
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    /// A random symmetric matrix and a random tensor with the eightfold
    /// symmetry of real two-electron integrals.
    fn integrals(n: usize, seed: u64) -> (Matrix<f64>, Vec<f64>) {
        let mut next = stream(seed);
        let mut h = Matrix::square(n);
        for p in 0..n {
            for q in 0..=p {
                let value = next();
                h.set(p, q, value);
                h.set(q, p, value);
            }
        }
        let mut g = vec![0.0; n.pow(4)];
        let at = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
        for p in 0..n {
            for q in 0..=p {
                for r in 0..n {
                    for s in 0..=r {
                        if (p, q) < (r, s) {
                            continue;
                        }
                        let value = next();
                        for (a, b, c, e) in [
                            (p, q, r, s),
                            (q, p, r, s),
                            (p, q, s, r),
                            (q, p, s, r),
                            (r, s, p, q),
                            (s, r, p, q),
                            (r, s, q, p),
                            (s, r, q, p),
                        ] {
                            g[at(a, b, c, e)] = value;
                        }
                    }
                }
            }
        }
        (h, g)
    }

    /// Random densities with only the index symmetries the derivation uses:
    /// `D_pq = D_qp`, `d_pqrs = d_rspq = d_qpsr`. Not N-representable, and
    /// they need not be: the formulas are identities in `D` and `d`.
    fn densities(o: usize, seed: u64) -> Occupied {
        let mut next = stream(seed);
        let mut one = vec![0.0; o * o];
        for p in 0..o {
            for q in 0..=p {
                let value = next();
                one[p * o + q] = value;
                one[q * o + p] = value;
            }
        }
        let mut two = vec![0.0; o.pow(4)];
        let at = |p: usize, q: usize, r: usize, s: usize| ((p * o + q) * o + r) * o + s;
        for p in 0..o {
            for q in 0..o {
                for r in 0..o {
                    for s in 0..o {
                        let value = next();
                        for (a, b, c, e) in [(p, q, r, s), (r, s, p, q), (q, p, s, r), (s, r, q, p)]
                        {
                            two[at(a, b, c, e)] = value;
                        }
                    }
                }
            }
        }
        Occupied { n: o, one, two }
    }

    /// The integrals in orbitals rotated by `exp(K)`, every index
    /// transformed by brute force.
    fn rotated(h: &Matrix<f64>, g: &[f64], k: &Matrix<f64>) -> (Matrix<f64>, Vec<f64>) {
        let n = h.rows();
        let u = linalg::expm_skew(k).unwrap();
        let h_rotated = u.transpose().matmul(h).unwrap().matmul(&u).unwrap();
        let mut current = g.to_vec();
        // Four quarter transformations, one index at a time, last index first.
        for _ in 0..4 {
            let mut next = vec![0.0; n.pow(4)];
            for abc in 0..n.pow(3) {
                for s in 0..n {
                    let mut acc = 0.0;
                    for d in 0..n {
                        acc += current[abc * n + d] * u.get(d, s);
                    }
                    // Cycle the transformed index to the front.
                    next[s * n.pow(3) + abc] = acc;
                }
            }
            current = next;
        }
        (h_rotated, current)
    }

    /// The energy of fixed densities in orbitals rotated by `exp(K)`, by
    /// transforming every integral: no derivative formula enters.
    fn rotated_energy(h: &Matrix<f64>, g: &[f64], density: &Occupied, k: &Matrix<f64>) -> f64 {
        let n = h.rows();
        let o = density.n;
        let (h_rotated, current) = rotated(h, g, k);
        let mut energy = 0.0;
        for p in 0..o {
            for q in 0..o {
                energy += density.one[p * o + q] * h_rotated.get(p, q);
                for r in 0..o {
                    for s in 0..o {
                        energy += 0.5
                            * density.two[((p * o + q) * o + r) * o + s]
                            * current[((p * n + q) * n + r) * n + s];
                    }
                }
            }
        }
        energy
    }

    #[test]
    fn gradient_and_hessian_equal_finite_differences_of_the_transformed_energy() {
        let ctx = Ctx::new();
        let layout = Layout {
            frozen: 0,
            core: 1,
            active: 2,
            orbitals: 5,
        };
        let n = layout.orbitals;
        let (h, g) = integrals(n, 5);
        let density = densities(layout.occupied(), 9);
        let rotations = layout.rotations();
        assert_eq!(rotations.len(), 2 + 2 + 4);

        let fock = generalized_fock(&ctx, &h, &g, &density).unwrap();
        let zero = Matrix::square(n);
        let energy = rotated_energy(&h, &g, &density, &zero);
        assert!((density_energy(&h, &fock, &density) - energy).abs() < 1e-12);

        let analytic = gradient(&fock, n, &rotations);
        let hess = hessian(&ctx, &h, &g, &density, &fock, &rotations).unwrap();
        let at =
            |values: &[f64]| rotated_energy(&h, &g, &density, &generator(n, &rotations, values));
        let unit = |i: usize, x: f64, j: usize, y: f64| {
            let mut values = vec![0.0; rotations.len()];
            values[i] += x;
            values[j] += y;
            values
        };
        // Central differences: 1e-4 for the first derivative and 1e-3 for
        // the second balance truncation against rounding for an energy of
        // order ten with derivatives of order a hundred.
        let (small, large) = (1e-4, 1e-3);
        let mut worst_gradient = 0.0_f64;
        let mut worst_hessian = 0.0_f64;
        for (i, &exact) in analytic.iter().enumerate() {
            let numeric =
                (at(&unit(i, small, i, 0.0)) - at(&unit(i, -small, i, 0.0))) / (2.0 * small);
            worst_gradient = worst_gradient.max((numeric - exact).abs());
            for j in 0..=i {
                let numeric = if i == j {
                    (at(&unit(i, large, i, 0.0)) - 2.0 * energy + at(&unit(i, -large, i, 0.0)))
                        / (large * large)
                } else {
                    (at(&unit(i, large, j, large))
                        - at(&unit(i, large, j, -large))
                        - at(&unit(i, -large, j, large))
                        + at(&unit(i, -large, j, -large)))
                        / (4.0 * large * large)
                };
                worst_hessian = worst_hessian.max((numeric - hess.get(i, j)).abs());
            }
        }
        let scale = hess.max_abs();
        assert!(worst_gradient < 1e-6, "{worst_gradient:e}");
        assert!(worst_hessian < 1e-5 * scale, "{worst_hessian:e} of {scale}");
    }

    /// The formulas hold for any pair of orbitals, not only the pairs
    /// between classes: with the rotations among the active orbitals added,
    /// as a selected wavefunction needs them, the gradient and the Hessian
    /// — stored, applied and its diagonal — are still the derivatives of
    /// the transformed energy.
    #[test]
    fn active_active_rotations_have_the_same_derivative_formulas() {
        let ctx = Ctx::new();
        let layout = Layout {
            frozen: 0,
            core: 1,
            active: 3,
            orbitals: 5,
        };
        let n = layout.orbitals;
        let (h, g) = integrals(n, 17);
        let density = densities(layout.occupied(), 23);
        let mut rotations = layout.rotations();
        let between_classes = rotations.len();
        for p in layout.core..layout.occupied() {
            for a in p + 1..layout.occupied() {
                rotations.push((a, p));
            }
        }
        assert_eq!(rotations.len(), between_classes + 3);

        let fock = generalized_fock(&ctx, &h, &g, &density).unwrap();
        let energy = rotated_energy(&h, &g, &density, &Matrix::square(n));
        let analytic = gradient(&fock, n, &rotations);
        let hess = hessian(&ctx, &h, &g, &density, &fock, &rotations).unwrap();
        let at =
            |values: &[f64]| rotated_energy(&h, &g, &density, &generator(n, &rotations, values));
        let unit = |i: usize, x: f64, j: usize, y: f64| {
            let mut values = vec![0.0; rotations.len()];
            values[i] += x;
            values[j] += y;
            values
        };
        let (small, large) = (1e-4, 1e-3);
        let mut worst_gradient = 0.0_f64;
        let mut worst_hessian = 0.0_f64;
        for (i, &exact) in analytic.iter().enumerate() {
            let numeric =
                (at(&unit(i, small, i, 0.0)) - at(&unit(i, -small, i, 0.0))) / (2.0 * small);
            worst_gradient = worst_gradient.max((numeric - exact).abs());
            // Every element with an active–active index.
            for j in 0..=i {
                if i < between_classes {
                    continue;
                }
                let numeric = if i == j {
                    (at(&unit(i, large, i, 0.0)) - 2.0 * energy + at(&unit(i, -large, i, 0.0)))
                        / (large * large)
                } else {
                    (at(&unit(i, large, j, large))
                        - at(&unit(i, large, j, -large))
                        - at(&unit(i, -large, j, large))
                        + at(&unit(i, -large, j, -large)))
                        / (4.0 * large * large)
                };
                worst_hessian = worst_hessian.max((numeric - hess.get(i, j)).abs());
            }
        }
        let scale = hess.max_abs();
        assert!(worst_gradient < 1e-6, "{worst_gradient:e}");
        assert!(worst_hessian < 1e-5 * scale, "{worst_hessian:e} of {scale}");

        // The applied form and the diagonal against the stored Hessian.
        let g_at = |p: usize, q: usize, r: usize, s: usize| g[((p * n + q) * n + r) * n + s];
        let diagonal =
            hessian_diagonal_with(&ctx, &h, &density, &fock, &rotations, g_at, g_at).unwrap();
        let mut worst = 0.0_f64;
        for j in 0..rotations.len() {
            let mut column = vec![0.0; rotations.len()];
            column[j] = 1.0;
            let applied =
                hessian_product_with(&ctx, &h, &density, &fock, &rotations, &column, g_at, g_at)
                    .unwrap();
            for (i, value) in applied.iter().enumerate() {
                worst = worst.max((hess.get(i, j) - value).abs());
            }
            worst = worst.max((hess.get(j, j) - diagonal[j]).abs());
        }
        assert!(worst < 1e-12 * scale, "{worst:e} of {scale}");
    }

    /// `[A, B] = AB − BA`.
    fn commutator(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
        let ab = a.matmul(b).unwrap();
        let ba = b.matmul(a).unwrap();
        ab.axpy(-1.0, &ba).unwrap()
    }

    /// The gradient of `E(exp(K(x)))` with respect to the parameters `x`
    /// themselves at `x = t·v`, from the analytic gradient at the rotated
    /// orbitals: `∂E/∂x_i = ½ Σ G_loc ∘ dexp_{−K}(E_i)` with
    /// `dexp_{−K}(X) = Σ_j (−1)^j ad_K^j(X) / (j + 1)!` and `G_loc` the
    /// antisymmetric matrix `2(F_qp − F_pq)` over every pair, the analytic
    /// gradient of the rotated integrals at fixed densities.
    fn parameter_gradient(
        ctx: &Ctx,
        h: &Matrix<f64>,
        g: &[f64],
        density: &Occupied,
        rotations: &[(usize, usize)],
        x: &[f64],
    ) -> Vec<f64> {
        let n = h.rows();
        let k = generator(n, rotations, x);
        let (h_rotated, g_rotated) = rotated(h, g, &k);
        let fock = generalized_fock(ctx, &h_rotated, &g_rotated, density).unwrap();
        rotations
            .iter()
            .map(|&(a, p)| {
                let mut unit = Matrix::square(n);
                unit.set(a, p, 1.0);
                unit.set(p, a, -1.0);
                // dexp_{−K}(E_i), by its series: ‖K‖ is small here. After
                // step j, `term` is ad_K^j(E_i) and `factorial` is (j + 1)!.
                let mut term = unit.clone();
                let mut total = unit;
                let mut factorial = 1.0;
                for j in 1..16 {
                    factorial *= f64::from(j + 1);
                    term = commutator(&k, &term);
                    let sign = if j % 2 == 1 { -1.0 } else { 1.0 };
                    total = total.axpy(sign / factorial, &term).unwrap();
                }
                // ½ Σ_qs G_loc[q,s] X[q,s] with G_loc[q,s] = 2 (F_sq − F_qs).
                let mut acc = 0.0;
                for q in 0..n {
                    for s in 0..n {
                        acc += (fock[s * n + q] - fock[q * n + s]) * total.get(q, s);
                    }
                }
                acc
            })
            .collect()
    }

    #[test]
    fn the_applied_hessian_is_the_stored_one_and_the_derivative_of_the_gradient() {
        let ctx = Ctx::new();
        let layout = Layout {
            frozen: 0,
            core: 2,
            active: 2,
            orbitals: 6,
        };
        let n = layout.orbitals;
        let (h, g) = integrals(n, 11);
        let density = densities(layout.occupied(), 13);
        let rotations = layout.rotations();
        let fock = generalized_fock(&ctx, &h, &g, &density).unwrap();
        let stored = hessian(&ctx, &h, &g, &density, &fock, &rotations).unwrap();
        let g_at = |p: usize, q: usize, r: usize, s: usize| g[((p * n + q) * n + r) * n + s];
        let mut next = stream(21);
        let v: Vec<f64> = rotations.iter().map(|_| next()).collect();
        let applied =
            hessian_product_with(&ctx, &h, &density, &fock, &rotations, &v, g_at, g_at).unwrap();

        // Against the stored Hessian times the vector, and every column of
        // it against the product with a unit vector.
        let scale = stored.max_abs();
        let mut worst = 0.0_f64;
        for (i, value) in applied.iter().enumerate() {
            let mut acc = 0.0;
            for (j, x) in v.iter().enumerate() {
                acc += stored.get(i, j) * x;
            }
            worst = worst.max((acc - value).abs());
        }
        println!("H·v against the stored Hessian: {worst:.1e} of {scale:.1e}");
        assert!(worst < 1e-12 * scale, "H·v: {worst:e} of {scale}");
        let mut worst = 0.0_f64;
        for j in 0..rotations.len() {
            let mut unit = vec![0.0; rotations.len()];
            unit[j] = 1.0;
            let column =
                hessian_product_with(&ctx, &h, &density, &fock, &rotations, &unit, g_at, g_at)
                    .unwrap();
            for (i, value) in column.iter().enumerate() {
                worst = worst.max((stored.get(i, j) - value).abs());
            }
        }
        assert!(worst < 1e-12 * scale, "columns: {worst:e} of {scale}");
        let diagonal =
            hessian_diagonal_with(&ctx, &h, &density, &fock, &rotations, g_at, g_at).unwrap();
        for (i, value) in diagonal.iter().enumerate() {
            assert!((stored.get(i, i) - value).abs() < 1e-12 * scale);
        }

        // Against central differences of the analytic gradient along v, the
        // gradient taken in the rotated orbitals and carried back to the
        // parameters through the derivative of the exponential.
        let at_zero = parameter_gradient(&ctx, &h, &g, &density, &rotations, &vec![0.0; v.len()]);
        let local = gradient(&fock, n, &rotations);
        for (a, b) in at_zero.iter().zip(&local) {
            assert!((a - b).abs() < 1e-12 * scale);
        }
        // Central differences at two steps, Richardson-extrapolated so the
        // truncation error is fourth order in the step.
        let central = |step: f64| -> Vec<f64> {
            let plus: Vec<f64> = v.iter().map(|x| step * x).collect();
            let minus: Vec<f64> = v.iter().map(|x| -step * x).collect();
            let forward = parameter_gradient(&ctx, &h, &g, &density, &rotations, &plus);
            let backward = parameter_gradient(&ctx, &h, &g, &density, &rotations, &minus);
            forward
                .iter()
                .zip(&backward)
                .map(|(f, b)| (f - b) / (2.0 * step))
                .collect()
        };
        let (coarse, fine) = (central(2e-3), central(1e-3));
        let mut worst = 0.0_f64;
        for ((c, f), exact) in coarse.iter().zip(&fine).zip(&applied) {
            worst = worst.max(((4.0 * f - c) / 3.0 - exact).abs());
        }
        println!("H·v against differences of the gradient: {worst:.1e} of {scale:.1e}");
        assert!(
            worst < 1e-9 * scale,
            "finite differences: {worst:e} of {scale}"
        );
    }

    #[test]
    fn the_applied_hessian_has_the_same_bits_on_one_and_many_threads() {
        let ctx = Ctx::new();
        let layout = Layout {
            frozen: 1,
            core: 3,
            active: 3,
            orbitals: 9,
        };
        let n = layout.orbitals;
        let (h, g) = integrals(n, 31);
        let density = densities(layout.occupied(), 37);
        let rotations = layout.rotations();
        let fock = generalized_fock(&ctx, &h, &g, &density).unwrap();
        let mut next = stream(41);
        let v: Vec<f64> = rotations.iter().map(|_| next()).collect();
        let g_at = |p: usize, q: usize, r: usize, s: usize| g[((p * n + q) * n + r) * n + s];
        let on = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let product =
                        hessian_product_with(&ctx, &h, &density, &fock, &rotations, &v, g_at, g_at)
                            .unwrap();
                    let diagonal =
                        hessian_diagonal_with(&ctx, &h, &density, &fock, &rotations, g_at, g_at)
                            .unwrap();
                    product
                        .iter()
                        .chain(&diagonal)
                        .map(|x| x.to_bits())
                        .collect::<Vec<u64>>()
                })
        };
        let one = on(1);
        assert_eq!(one, on(3));
        assert_eq!(one, on(8));

        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        let error =
            hessian_product_with(&cancelled, &h, &density, &fock, &rotations, &v, g_at, g_at)
                .unwrap_err();
        assert_eq!(error.code(), "CANCELLED");
        let short =
            hessian_product_with(&ctx, &h, &density, &fock, &rotations, &v[1..], g_at, g_at);
        assert_eq!(short.unwrap_err().code(), "INTERNAL");
    }

    #[test]
    fn frozen_orbitals_carry_no_rotation() {
        let layout = Layout {
            frozen: 1,
            core: 2,
            active: 2,
            orbitals: 6,
        };
        let rotations = layout.rotations();
        assert!(rotations.iter().all(|&(a, p)| a != 0 && p != 0));
        // One rotated core orbital against two active and two virtual, and
        // two active against two virtual.
        assert_eq!(rotations.len(), 4 + 4);
        assert!(rotations.iter().all(|&(a, p)| a > p));
    }

    fn curvature(values: &[f64], projected: &[f64]) -> Curvature {
        Curvature {
            values: values.to_vec(),
            vectors: Matrix::identity(values.len()),
            projected: projected.to_vec(),
        }
    }

    #[test]
    fn the_step_is_newton_inside_the_radius_and_on_the_sphere_outside_it() {
        let model = curvature(&[0.5, 2.0], &[0.1, -0.4]);
        let (newton, predicted) = model.step(10.0, 1e-6);
        assert!((newton[0] + 0.2).abs() < 1e-14 && (newton[1] - 0.2).abs() < 1e-14);
        assert!((predicted - (-0.5 * 0.1 * 0.2 - 0.5 * 0.4 * 0.2)).abs() < 1e-14);

        let (short, predicted) = model.step(0.05, 1e-6);
        let length = short[0].hypot(short[1]);
        assert!((length - 0.05).abs() < 1e-10);
        assert!(predicted < 0.0);
    }

    #[test]
    fn a_saddle_point_is_left_along_its_descending_mode() {
        // Zero gradient, one negative eigenvalue: the Newton step is zero and
        // the model is lowest on the sphere along the first eigenvector.
        let model = curvature(&[-0.3, 1.0], &[0.0, 0.0]);
        let (step, predicted) = model.step(0.2, 1e-6);
        assert!((step[0] - 0.2).abs() < 1e-14 && step[1].abs() < 1e-14);
        assert!((predicted + 0.5 * 0.3 * 0.04).abs() < 1e-14);
        // A redundant rotation, zero gradient and zero curvature, stays put.
        let flat = curvature(&[0.0, 1.0], &[0.0, 0.5]);
        let (step, _) = flat.step(1.0, 1e-6);
        assert!(step[0].abs() < f64::MIN_POSITIVE);
        assert!((step[1] + 0.5 / (1.0 + CURVATURE_FLOOR)).abs() < 1e-12);
    }
}
