//! `(T1)`: the triples amplitudes in triple natural orbitals solved with the
//! occupied Fock coupling, then the `(T)` energy functional evaluated on them.
//!
//! In canonical orbitals the closed-shell triples amplitudes are
//! `t_ijk^abc = W_ijk^abc / D_ijk^abc` and the correction is
//!
//! ```text
//! E_(T) = (1/3) Σ_{ijk,abc} Z(t)_ijk^abc (W_ijk^abc + V_ijk^abc)
//! Z(t)^abc = 4 t^abc + t^bca + t^cab − 2 (t^cba + t^acb + t^bac)
//! ```
//!
//! with `W` the connected and `V` the disconnected term of
//! [`super::Local`]. In localised orbitals the occupied Fock block is not
//! diagonal and the amplitudes solve instead
//!
//! ```text
//! (f_ii + f_jj + f_kk − ε_a − ε_b − ε_c) t_ijk^abc
//!   + Σ_{l≠i} f_il t_ljk^abc + Σ_{l≠j} f_jl t_ilk^abc + Σ_{l≠k} f_kl t_ijl^abc = W_ijk^abc
//! ```
//!
//! — `(F_oo − F_vv) t = W` — after which the functional above is the exact
//! `(T)` energy, invariant to rotations among the occupied orbitals. Each
//! triple `ijk` has its own semicanonical virtual space, so the virtual Fock
//! operator is diagonal inside it and the only coupling is through `f_il`,
//! which reads another triple's amplitudes in *that* triple's space: they
//! are carried over by the overlap `S` of the two spaces on each of the three
//! virtual indices, `t_ljk → (S ⊗ S ⊗ S) t_ljk`. Neglecting the coupling is
//! `(T0)`, the first iterate here; solving it is the iterative correction of
//! Guo, Riplinger, Becker, Liakos, Minenkov, Cavallo and Neese, which they
//! call `(T1)`. With complete spaces the projection is exact and the result
//! is canonical `(T)` whatever the occupied orbitals — the test of this
//! module.
//!
//! **Which amplitudes exist.** Only triples `i ≤ j ≤ k`, not all equal, are
//! stored; any other ordering is the stored one with its virtual indices
//! permuted alike (`t_ljk^abc = t_jkl^bca`). A triple `iii` contributes
//! nothing — `t_iii` is symmetric in `abc` and `Z` annihilates it — and the
//! coupling into another triple from it is annihilated by `Z` the same way,
//! so leaving it out changes no energy. A triple the model does not evaluate
//! (one of its pairs weak) has no amplitudes and couples to nothing.
//!
//! **The solver** is the Jacobi iteration `t ← (W − C t) / D`, `C` the
//! off-diagonal coupling: it converges when the coupling is small against
//! the denominators, which it is for localised orbitals of an insulator; a
//! run that does not converge in the allowed updates is refused with its
//! history. Each update writes each triple's new amplitudes from the old
//! ones, one task per triple, and every sum across triples is serial.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use super::super::super::factorized::MAX_WORKSPACE_BYTES;
use super::super::super::system;

/// One triple's fixed quantities, in its own space of `n` vectors.
pub(in crate::cc::pno) struct Fixed {
    /// The occupied orbitals `i ≤ j ≤ k`, not all equal.
    pub(in crate::cc::pno) slots: [usize; 3],
    /// Dimension of the triple's virtual space.
    pub(in crate::cc::pno) n: usize,
    /// The connected term `W`, `[a, b, c]`.
    pub(in crate::cc::pno) connected: Vec<f64>,
    /// The disconnected term `V`, `[a, b, c]`.
    pub(in crate::cc::pno) disconnected: Vec<f64>,
    /// The space's virtual Fock eigenvalues.
    pub(in crate::cc::pno) eps: Vec<f64>,
}

/// A triple whose amplitudes another triple's equation reads, with the
/// overlap of the two spaces and the Fock elements and index orders it
/// enters with.
pub(in crate::cc::pno) struct Neighbour {
    /// Its index in the triple list.
    pub(in crate::cc::pno) sigma: usize,
    /// `S`, reading triple × this triple, `[a][x]`; filled by the caller.
    pub(in crate::cc::pno) overlap: Vec<f64>,
    /// `(f_pl, π)`: the coupling element and the permutation with
    /// `t_{q₀q₁q₂}^{x₀x₁x₂} = t_σ^{x_{π₀} x_{π₁} x_{π₂}}`.
    pub(in crate::cc::pno) terms: Vec<(f64, [usize; 3])>,
}

/// The settings the iteration reads.
#[derive(Debug, Clone, Copy)]
pub(in crate::cc::pno) struct Tolerances {
    /// Largest change of the correction between successive iterates.
    pub(in crate::cc::pno) energy: f64,
    /// Largest Euclidean norm of the residual.
    pub(in crate::cc::pno) residual: f64,
    /// Updates allowed.
    pub(in crate::cc::pno) max_iterations: u32,
    /// Iterates DIIS extrapolates over; `0` or `1` is the plain Jacobi
    /// update.
    pub(in crate::cc::pno) diis_space: usize,
}

/// What the iteration produced.
#[derive(Debug, Clone, Copy)]
pub(in crate::cc::pno) struct Iterated {
    /// The correction at the converged amplitudes.
    pub(in crate::cc::pno) correction: f64,
    /// The correction at `t = W / D`: `(T0)` in the same spaces.
    pub(in crate::cc::pno) semicanonical: f64,
    /// Updates made.
    pub(in crate::cc::pno) iterations: u32,
    /// Multiply-adds of every iterate, the overlaps not included.
    pub(in crate::cc::pno) work: u64,
}

/// The ordering factor of a stored triple: the orderings of `ijk` it stands
/// for.
fn orderings([i, j, k]: [usize; 3]) -> f64 {
    if i == j || j == k { 3.0 } else { 6.0 }
}

/// For each listed triple, the listed triples its equation reads, in list
/// order, each with its terms; overlaps are left empty for the caller.
///
/// `f_oo` is the `o × o` occupied Fock block of the orbitals the slots
/// index. An exactly zero element couples nothing.
pub(in crate::cc::pno) fn neighbours(
    list: &[[usize; 3]],
    f_oo: &[f64],
    o: usize,
) -> Vec<Vec<Neighbour>> {
    let index: BTreeMap<[usize; 3], usize> =
        list.iter().enumerate().map(|(t, &s)| (s, t)).collect();
    list.iter()
        .map(|&slots| {
            let mut grouped: BTreeMap<usize, Vec<(f64, [usize; 3])>> = BTreeMap::new();
            for (p, &occupied) in slots.iter().enumerate() {
                for l in (0..o).filter(|&l| l != occupied) {
                    let f = f_oo[occupied * o + l];
                    if f == 0.0 {
                        continue;
                    }
                    let mut q = slots;
                    q[p] = l;
                    if q[0] == q[1] && q[1] == q[2] {
                        continue;
                    }
                    let mut permutation = [0, 1, 2];
                    permutation.sort_by_key(|&m| q[m]);
                    let sorted = [q[permutation[0]], q[permutation[1]], q[permutation[2]]];
                    if let Some(&sigma) = index.get(&sorted) {
                        grouped.entry(sigma).or_default().push((f, permutation));
                    }
                }
            }
            grouped
                .into_iter()
                .map(|(sigma, terms)| Neighbour {
                    sigma,
                    overlap: Vec::new(),
                    terms,
                })
                .collect()
        })
        .collect()
}

/// Doubles the iteration holds beyond its inputs: the denominators, two
/// amplitude sets, `2 · diis_space` extrapolation vectors (iterates and
/// steps) and each task's scratch (`3 n³` for the largest triple, per
/// thread). `None` on overflow.
pub(in crate::cc::pno) fn iteration_elements(
    dims: &[usize],
    diis_space: usize,
    threads: usize,
) -> Option<u128> {
    let mut total: u128 = 0;
    let mut largest: u128 = 0;
    let copies = (diis_space as u128).checked_mul(2)?.checked_add(3)?;
    for &n in dims {
        let cube = (n as u128).checked_pow(3)?;
        total = total.checked_add(cube.checked_mul(copies)?)?;
        largest = largest.max(cube);
    }
    total.checked_add(largest.checked_mul(3)?.checked_mul(threads as u128)?)
}

/// Doubles the fixed quantities and the overlaps hold: `W`, `V` and `ε` per
/// triple and `n_τ · n_σ` per neighbour. `None` on overflow.
pub(in crate::cc::pno) fn fixed_elements(
    dims: &[usize],
    neighbours: &[Vec<Neighbour>],
) -> Option<u128> {
    let mut total: u128 = 0;
    for (&n, list) in dims.iter().zip(neighbours) {
        let n = n as u128;
        total = total.checked_add(n.checked_pow(3)?.checked_mul(2)?.checked_add(n)?)?;
        for neighbour in list {
            total = total.checked_add(n.checked_mul(dims[neighbour.sigma] as u128)?)?;
        }
    }
    Some(total)
}

/// Refuse storage of `elements` doubles above [`MAX_WORKSPACE_BYTES`]
/// together with the `held` bytes already admitted, then admit it.
///
/// # Errors
/// Returns [`QError::Unsupported`] above the ceiling, [`QError::InvalidInput`]
/// for a count that overflows, and [`QError::MemoryExceeded`] when the
/// budget does not have it.
pub(in crate::cc::pno) fn admit(
    ctx: &Ctx,
    elements: Option<u128>,
    held: u64,
) -> Result<Reservation<'_>> {
    let bytes = elements
        .and_then(system::mebibytes)
        .ok_or_else(|| QError::InvalidInput {
            field: "corr.pno.triples".into(),
            message: "the (T1) storage byte count overflows".into(),
        })?;
    if held.saturating_add(bytes) > MAX_WORKSPACE_BYTES {
        return Err(QError::Unsupported {
            what: format!(
                "(T1) triples holding {bytes} bytes of amplitudes, integrals and overlaps \
                 beside {held} bytes already admitted; the ceiling is {MAX_WORKSPACE_BYTES}"
            ),
            hint: Some(
                "every triple's amplitudes are held at once while the coupling is iterated; \
                 truncate the triple natural orbitals harder (T_CutTNO), or use (T0)"
                    .into(),
            ),
        });
    }
    Reservation::new(ctx, bytes)
}

/// `u = (S ⊗ S ⊗ S) t` for `S` (`m × n`, `[a][x]`) and `t` (`n³`).
fn carry(s: &[f64], t: &[f64], m: usize, n: usize, work: &mut u64) -> Vec<f64> {
    // A[x0][x1][a2] = Σ_x2 t[x0][x1][x2] S[a2][x2]
    let mut first = vec![0.0; n * n * m];
    for (row, out) in t.chunks_exact(n).zip(first.chunks_exact_mut(m)) {
        for (a, slot) in out.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (x, y) in row.iter().zip(&s[a * n..(a + 1) * n]) {
                acc += x * y;
            }
            *slot = acc;
        }
    }
    // B[x0][a1][a2] = Σ_x1 S[a1][x1] A[x0][x1][a2]
    let mut second = vec![0.0; n * m * m];
    for x0 in 0..n {
        for a1 in 0..m {
            let out = &mut second[(x0 * m + a1) * m..(x0 * m + a1 + 1) * m];
            for x1 in 0..n {
                let factor = s[a1 * n + x1];
                for (acc, y) in out
                    .iter_mut()
                    .zip(&first[(x0 * n + x1) * m..(x0 * n + x1 + 1) * m])
                {
                    *acc += factor * y;
                }
            }
        }
    }
    // U[a0][a1 a2] = Σ_x0 S[a0][x0] B[x0][a1 a2]
    let mm = m * m;
    let mut out = vec![0.0; m * mm];
    for a0 in 0..m {
        let row = &mut out[a0 * mm..(a0 + 1) * mm];
        for x0 in 0..n {
            let factor = s[a0 * n + x0];
            for (acc, y) in row.iter_mut().zip(&second[x0 * mm..(x0 + 1) * mm]) {
                *acc += factor * y;
            }
        }
    }
    *work = work.saturating_add((n * n * n * m + n * n * m * m + n * m * m * m) as u64);
    out
}

/// `(1/3) Σ_abc Z(t)^abc (W^abc + V^abc)` for one triple.
fn functional(fixed: &Fixed, t: &[f64]) -> f64 {
    let n = fixed.n;
    let at = |a: usize, b: usize, c: usize| t[(a * n + b) * n + c];
    let mut energy = 0.0;
    for a in 0..n {
        for b in 0..n {
            for c in 0..n {
                let z = 4.0 * at(a, b, c) + at(b, c, a) + at(c, a, b)
                    - 2.0 * (at(c, b, a) + at(a, c, b) + at(b, a, c));
                let x = (a * n + b) * n + c;
                energy += z * (fixed.connected[x] + fixed.disconnected[x]);
            }
        }
    }
    energy / 3.0
}

/// The coupling `C t` for triple `tau`.
fn coupling(
    fixed: &[Fixed],
    neighbours: &[Neighbour],
    amplitudes: &[Vec<f64>],
    tau: usize,
    work: &mut u64,
) -> Vec<f64> {
    let m = fixed[tau].n;
    let mut out = vec![0.0; m * m * m];
    for neighbour in neighbours {
        let n = fixed[neighbour.sigma].n;
        let u = carry(&neighbour.overlap, &amplitudes[neighbour.sigma], m, n, work);
        for &(f, permutation) in &neighbour.terms {
            // Index a_m sits at position inv(m) of u's index.
            let mut stride = [0_usize; 3];
            for (position, &m_index) in permutation.iter().enumerate() {
                stride[m_index] = [m * m, m, 1][position];
            }
            for a0 in 0..m {
                for a1 in 0..m {
                    let base = a0 * stride[0] + a1 * stride[1];
                    let row = &mut out[(a0 * m + a1) * m..(a0 * m + a1 + 1) * m];
                    for (a2, slot) in row.iter_mut().enumerate() {
                        *slot += f * u[base + a2 * stride[2]];
                    }
                }
            }
            *work = work.saturating_add((m * m * m) as u64);
        }
    }
    out
}

/// One iterate of every triple: its share of the energy and of the squared
/// residual norm at `amplitudes`, and its next amplitudes.
struct Step {
    energy: f64,
    residual: f64,
    next: Vec<f64>,
    work: u64,
}

/// Solve the coupled triples equations and evaluate the functional.
///
/// `fixed[τ]` and `neighbours[τ]` describe the listed triples, each
/// neighbour's overlap filled; `f_oo` is the occupied Fock block, `o × o`.
///
/// # Errors
/// Returns [`QError::Numeric`] for a non-finite iterate and for equations
/// that do not converge in `tolerances.max_iterations` updates — the message
/// carries the history — and [`QError::Cancelled`] on cancellation.
pub(in crate::cc::pno) fn solve(
    ctx: &Ctx,
    fixed: &[Fixed],
    neighbours: &[Vec<Neighbour>],
    f_oo: &[f64],
    o: usize,
    tolerances: Tolerances,
) -> Result<Iterated> {
    let denominators: Vec<Vec<f64>> = fixed
        .iter()
        .map(|x| {
            let [i, j, k] = x.slots;
            let occupied = f_oo[i * o + i] + f_oo[j * o + j] + f_oo[k * o + k];
            let n = x.n;
            let mut d = Vec::with_capacity(n * n * n);
            for a in 0..n {
                for b in 0..n {
                    for c in 0..n {
                        d.push(occupied - x.eps[a] - x.eps[b] - x.eps[c]);
                    }
                }
            }
            d
        })
        .collect();
    let mut amplitudes: Vec<Vec<f64>> = fixed
        .iter()
        .zip(&denominators)
        .map(|(x, d)| x.connected.iter().zip(d).map(|(w, d)| w / d).collect())
        .collect();
    let mut history: Vec<(u32, f64, f64, f64)> = Vec::new();
    let mut extrapolation: Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>)> = Vec::new();
    let mut previous = 0.0_f64;
    let mut semicanonical = None;
    let mut work = 0_u64;
    let mut iteration = 0_u32;
    loop {
        ctx.check_cancelled()?;
        let steps = (0..fixed.len())
            .into_par_iter()
            .map(|tau| -> Result<Step> {
                ctx.check_cancelled()?;
                let mut work = 0_u64;
                let c = coupling(fixed, &neighbours[tau], &amplitudes, tau, &mut work);
                let (x, t, d) = (&fixed[tau], &amplitudes[tau], &denominators[tau]);
                let mut residual = 0.0;
                let mut next = Vec::with_capacity(t.len());
                for (((w, c), d), t) in x.connected.iter().zip(&c).zip(d).zip(t) {
                    let r = w - d * t - c;
                    residual += r * r;
                    next.push((w - c) / d);
                }
                Ok(Step {
                    energy: orderings(x.slots) * functional(x, t),
                    residual,
                    next,
                    work,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let (mut energy, mut residual) = (0.0, 0.0);
        for step in &steps {
            energy += step.energy;
            residual += step.residual;
            work = work.saturating_add(step.work);
        }
        let residual = residual.sqrt();
        if !(energy.is_finite() && residual.is_finite()) {
            return Err(QError::Numeric {
                operation: "pno/(T1)".into(),
                message: format!(
                    "the triples iteration produced a non-finite energy or residual at \
                     iteration {iteration}"
                ),
            });
        }
        let change = energy - previous;
        history.push((iteration, energy, change, residual));
        let first = *semicanonical.get_or_insert(energy);
        if change.abs() <= tolerances.energy && residual <= tolerances.residual {
            return Ok(Iterated {
                correction: energy,
                semicanonical: first,
                iterations: iteration,
                work,
            });
        }
        if iteration >= tolerances.max_iterations {
            return Err(not_converged(ctx, tolerances, &history));
        }
        previous = energy;
        let next: Vec<Vec<f64>> = steps.into_iter().map(|step| step.next).collect();
        amplitudes = advance(next, &amplitudes, &mut extrapolation, tolerances.diis_space);
        iteration += 1;
    }
}

/// The refusal of an iteration that ran out of updates, with its history.
fn not_converged(ctx: &Ctx, tolerances: Tolerances, history: &[(u32, f64, f64, f64)]) -> QError {
    let mut message = format!(
        "the (T1) triples equations did not converge in {} updates at {} (energy tolerance \
         {:e} Eh, residual tolerance {:e} Eh); iteration, correction, change, residual norm:",
        tolerances.max_iterations,
        ctx.scope(),
        tolerances.energy,
        tolerances.residual
    );
    for (step, e, de, r) in history {
        // Writing to a String cannot fail.
        let _ = write!(message, " [{step} {e:.12} {de:.3e} {r:.3e}]");
    }
    QError::Numeric {
        operation: "pno/(T1)".into(),
        message,
    }
}

/// The next amplitudes: the Jacobi update `next`, or with `diis_space ≥ 2`
/// its extrapolation over the stored updates and their steps from
/// `current`.
fn advance(
    next: Vec<Vec<f64>>,
    current: &[Vec<f64>],
    stored: &mut Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>)>,
    diis_space: usize,
) -> Vec<Vec<f64>> {
    if diis_space < 2 {
        return next;
    }
    let step: Vec<Vec<f64>> = next
        .iter()
        .zip(current)
        .map(|(n, t)| n.iter().zip(t).map(|(n, t)| n - t).collect())
        .collect();
    stored.push((next, step));
    if stored.len() > diis_space {
        stored.remove(0);
    }
    extrapolate(stored)
}

/// Inner product of two amplitude sets, triple by triple, summed serially.
fn inner(x: &[Vec<f64>], y: &[Vec<f64>]) -> f64 {
    let mut total = 0.0;
    for (a, b) in x.iter().zip(y) {
        let mut acc = 0.0;
        for (p, q) in a.iter().zip(b) {
            acc += p * q;
        }
        total += acc;
    }
    total
}

/// The DIIS combination `Σ c_k t_k` of the stored iterates, the
/// coefficients minimising `‖Σ c_k e_k‖` under `Σ c_k = 1`; the latest
/// iterate alone when there is one, or when the system is singular.
fn extrapolate(stored: &[(Vec<Vec<f64>>, Vec<Vec<f64>>)]) -> Vec<Vec<f64>> {
    let latest = || stored.last().map(|(t, _)| t.clone()).unwrap_or_default();
    let m = stored.len();
    if m < 2 {
        return latest();
    }
    let dim = m + 1;
    let mut a = vec![0.0; dim * dim];
    let mut b = vec![0.0; dim];
    for p in 0..m {
        for q in 0..=p {
            let value = inner(&stored[p].1, &stored[q].1);
            a[p * dim + q] = value;
            a[q * dim + p] = value;
        }
        a[p * dim + m] = -1.0;
        a[m * dim + p] = -1.0;
    }
    b[m] = -1.0;
    let Some(c) = gauss(a, b, dim) else {
        return latest();
    };
    let mut out: Vec<Vec<f64>> = stored[0].0.iter().map(|t| vec![0.0; t.len()]).collect();
    for ((t, _), &weight) in stored.iter().zip(&c) {
        for (acc, block) in out.iter_mut().zip(t) {
            for (x, y) in acc.iter_mut().zip(block) {
                *x += weight * y;
            }
        }
    }
    out
}

/// `A x = b` by Gaussian elimination with partial pivoting; `None` for a
/// singular or non-finite system.
fn gauss(mut a: Vec<f64>, mut b: Vec<f64>, dim: usize) -> Option<Vec<f64>> {
    let scale = a.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    for col in 0..dim {
        let pivot = (col..dim)
            .max_by(|&p, &q| a[p * dim + col].abs().total_cmp(&a[q * dim + col].abs()))?;
        let size = a[pivot * dim + col].abs();
        if size.is_nan() || size <= 1e-14 * scale {
            return None;
        }
        for x in 0..dim {
            a.swap(col * dim + x, pivot * dim + x);
        }
        b.swap(col, pivot);
        for row in col + 1..dim {
            let factor = a[row * dim + col] / a[col * dim + col];
            for x in col..dim {
                a[row * dim + x] -= factor * a[col * dim + x];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; dim];
    for row in (0..dim).rev() {
        let mut acc = b[row];
        for c in row + 1..dim {
            acc -= a[row * dim + c] * x[c];
        }
        x[row] = acc / a[row * dim + row];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The neighbour list of a three-orbital system with every triple
    /// listed: the permutations put the replaced orbital where it sorts, a
    /// zero element and an `iii` triple couple nothing.
    #[test]
    fn neighbours_permute_the_replaced_orbital_into_place() {
        let list = vec![
            [0, 0, 1],
            [0, 0, 2],
            [0, 1, 1],
            [0, 1, 2],
            [0, 2, 2],
            [1, 1, 2],
            [1, 2, 2],
        ];
        // f_01 = 0.1, f_02 = 0, f_12 = 0.2.
        let f = [-1.0, 0.1, 0.0, 0.1, -0.9, 0.2, 0.0, 0.2, -0.8];
        let all = neighbours(&list, &f, 3);
        // Triple (0, 1, 2), slot 0 replaced by 1: (1, 1, 2), identity order.
        let tau = &all[3];
        let to_112 = tau.iter().find(|x| x.sigma == 5).expect("(1,1,2)");
        assert_eq!(to_112.terms, vec![(0.1, [0, 1, 2])]);
        // Slot 1 replaced by 0: (0, 0, 2) — the term f_10 t_{002}.
        let to_002 = tau.iter().find(|x| x.sigma == 1).expect("(0,0,2)");
        assert_eq!(to_002.terms, vec![(0.1, [0, 1, 2])]);
        // Slot 1 replaced by 2: (0, 2, 2); slot 2 replaced by 1: (0, 1, 1).
        assert!(tau.iter().any(|x| x.sigma == 4));
        assert!(tau.iter().any(|x| x.sigma == 2));
        // f_02 = 0: (0, 1, 2) never reads (2, 1, 2) → (1, 2, 2) through slot 0.
        let to_122 = tau.iter().find(|x| x.sigma == 6);
        assert!(to_122.is_none());
        // Triple (0, 0, 1), slot 2 replaced by 0 would be (0, 0, 0): skipped;
        // slot 0 replaced by 1: (1, 0, 1) → (0, 1, 1) with order [1, 0, 2].
        let to_011 = all[0].iter().find(|x| x.sigma == 2).expect("(0,1,1)");
        assert!(to_011.terms.contains(&(0.1, [1, 0, 2])));
        assert!(to_011.terms.contains(&(0.1, [0, 1, 2])));
    }

    /// A deterministic sequence in `[-1, 1)`.
    fn noise(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*seed >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
    }

    /// `x[ijk abc]` averaged over the six simultaneous permutations.
    fn symmetrised(raw: &[f64], o: usize, n: usize) -> Vec<f64> {
        let at = |q: [usize; 3], x: [usize; 3]| {
            ((((q[0] * o + q[1]) * o + q[2]) * n + x[0]) * n + x[1]) * n + x[2]
        };
        let perms = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let mut out = vec![0.0; raw.len()];
        for i in 0..o {
            for j in 0..o {
                for k in 0..o {
                    for a in 0..n {
                        for b in 0..n {
                            for c in 0..n {
                                let (q, x) = ([i, j, k], [a, b, c]);
                                let mut acc = 0.0;
                                for p in perms {
                                    acc += raw[at(
                                        [q[p[0]], q[p[1]], q[p[2]]],
                                        [x[p[0]], x[p[1]], x[p[2]]],
                                    )];
                                }
                                out[at(q, x)] = acc / 6.0;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// `x = A⁻¹ b` by Gaussian elimination with partial pivoting.
    fn dense_solve(mut a: Vec<f64>, mut b: Vec<f64>, dim: usize) -> Vec<f64> {
        for col in 0..dim {
            let pivot = (col..dim)
                .max_by(|&p, &q| a[p * dim + col].abs().total_cmp(&a[q * dim + col].abs()))
                .expect("rows");
            for x in 0..dim {
                a.swap(col * dim + x, pivot * dim + x);
            }
            b.swap(col, pivot);
            for row in col + 1..dim {
                let factor = a[row * dim + col] / a[col * dim + col];
                for x in col..dim {
                    a[row * dim + x] -= factor * a[col * dim + x];
                }
                b[row] -= factor * b[col];
            }
        }
        let mut x = vec![0.0; dim];
        for row in (0..dim).rev() {
            let mut acc = b[row];
            for c in row + 1..dim {
                acc -= a[row * dim + c] * x[c];
            }
            x[row] = acc / a[row * dim + row];
        }
        x
    }

    /// Three occupied orbitals with a full occupied Fock block and one
    /// common two-dimensional virtual space: the coupled equations over
    /// every ordered `ijk`, the `iii` ones included, solved as one dense
    /// linear system and the functional summed over every ordering, equal
    /// the iteration over the seven stored triples. The first iterate is the
    /// functional at `W / D`.
    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "the dense reference solve and the iteration it checks read in order"
    )]
    fn the_iteration_over_stored_triples_is_the_dense_solution_over_all_orderings() {
        let (o, n) = (3, 2);
        let f = [-1.0, 0.1, 0.05, 0.1, -0.8, 0.08, 0.05, 0.08, -0.6];
        let eps = [0.5, 0.9];
        let size = o * o * o * n * n * n;
        let mut seed = 7_u64;
        let w = symmetrised(
            &(0..size).map(|_| noise(&mut seed)).collect::<Vec<_>>(),
            o,
            n,
        );
        let v = symmetrised(
            &(0..size).map(|_| noise(&mut seed)).collect::<Vec<_>>(),
            o,
            n,
        );
        let index = |q: [usize; 3], x: [usize; 3]| {
            ((((q[0] * o + q[1]) * o + q[2]) * n + x[0]) * n + x[1]) * n + x[2]
        };
        // (F_oo − F_vv) on every index.
        let mut a = vec![0.0; size * size];
        let cube = |m: usize| [m / (o * o), m / o % o, m % o];
        for row in 0..size {
            let (q, x) = (cube(row / (n * n * n)), cube_n(row % (n * n * n), n));
            for p in 0..3 {
                for l in 0..o {
                    let mut r = q;
                    r[p] = l;
                    a[row * size + index(r, x)] += f[q[p] * o + l];
                }
                a[row * size + row] -= eps[x[p]];
            }
        }
        let t = dense_solve(a, w.clone(), size);
        let mut want = 0.0;
        let mut first = 0.0;
        for row in 0..size / (n * n * n) {
            let q = cube(row);
            let at = |t: &dyn Fn(usize, usize, usize) -> f64| {
                let mut e = 0.0;
                for a in 0..n {
                    for b in 0..n {
                        for c in 0..n {
                            let z = 4.0 * t(a, b, c) + t(b, c, a) + t(c, a, b)
                                - 2.0 * (t(c, b, a) + t(a, c, b) + t(b, a, c));
                            let x = index(q, [a, b, c]);
                            e += z * (w[x] + v[x]);
                        }
                    }
                }
                e / 3.0
            };
            want += at(&|a, b, c| t[index(q, [a, b, c])]);
            if q[0] != q[1] || q[1] != q[2] {
                let d = |a: usize, b: usize, c: usize| {
                    f[q[0] * o + q[0]] + f[q[1] * o + q[1]] + f[q[2] * o + q[2]]
                        - eps[a]
                        - eps[b]
                        - eps[c]
                };
                first += at(&|a, b, c| w[index(q, [a, b, c])] / d(a, b, c));
            }
        }
        let (list, _) = super::super::strong_triples(o, |_, _| true);
        assert_eq!(list.len(), 7);
        let fixed: Vec<Fixed> = list
            .iter()
            .map(|&slots| {
                let block = |x: &[f64]| {
                    let start = index(slots, [0, 0, 0]);
                    x[start..start + n * n * n].to_vec()
                };
                Fixed {
                    slots,
                    n,
                    connected: block(&w),
                    disconnected: block(&v),
                    eps: eps.to_vec(),
                }
            })
            .collect();
        let mut coupled = neighbours(&list, &f, o);
        for row in &mut coupled {
            for neighbour in row {
                neighbour.overlap = vec![1.0, 0.0, 0.0, 1.0];
            }
        }
        let tolerances = Tolerances {
            energy: 1e-14,
            residual: 1e-13,
            max_iterations: 200,
            diis_space: 0,
        };
        let got = solve(&Ctx::new(), &fixed, &coupled, &f, o, tolerances).expect("converges");
        assert!(
            (got.correction - want).abs() < 1e-12,
            "{} {want}",
            got.correction
        );
        assert!((got.semicanonical - first).abs() < 1e-12);
        assert!((got.correction - got.semicanonical).abs() > 1e-4);
        assert!(got.iterations > 1);
        // DIIS reaches the same solution in fewer updates.
        let extrapolated = Tolerances {
            diis_space: 6,
            ..tolerances
        };
        let fast = solve(&Ctx::new(), &fixed, &coupled, &f, o, extrapolated).expect("converges");
        assert!((fast.correction - want).abs() < 1e-12);
        assert!(
            fast.iterations < got.iterations,
            "{} {}",
            fast.iterations,
            got.iterations
        );
        assert_eq!(fast.semicanonical.to_bits(), got.semicanonical.to_bits());

        // A coupling as large as the denominators: refused, with history.
        let strong = [-1.0, 3.0, 3.0, 3.0, -0.8, 3.0, 3.0, 3.0, -0.6];
        let error = solve(
            &Ctx::new(),
            &fixed,
            &coupled_with(&list, &strong, o),
            &strong,
            o,
            tolerances,
        )
        .expect_err("diverges");
        assert!(matches!(error, QError::Numeric { .. }));
        // Cancellation.
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        let error = solve(&ctx, &fixed, &coupled, &f, o, tolerances).expect_err("cancelled");
        assert!(matches!(error, QError::Cancelled { .. }));
    }

    fn cube_n(m: usize, n: usize) -> [usize; 3] {
        [m / (n * n), m / n % n, m % n]
    }

    fn coupled_with(list: &[[usize; 3]], f: &[f64], o: usize) -> Vec<Vec<Neighbour>> {
        let mut coupled = neighbours(list, f, o);
        for row in &mut coupled {
            for neighbour in row {
                neighbour.overlap = vec![1.0, 0.0, 0.0, 1.0];
            }
        }
        coupled
    }

    /// The admission refuses a count above the ceiling, an overflowing
    /// count, and storage the budget does not have.
    #[test]
    fn admission_refuses_the_ceiling_overflow_and_the_budget() {
        let ctx = Ctx::new();
        let huge = u128::from(MAX_WORKSPACE_BYTES);
        assert!(matches!(
            admit(&ctx, Some(huge), 0),
            Err(QError::Unsupported { .. })
        ));
        assert!(matches!(
            admit(&ctx, None, 0),
            Err(QError::InvalidInput { .. })
        ));
        assert!(matches!(
            admit(&ctx, Some(1), MAX_WORKSPACE_BYTES),
            Err(QError::Unsupported { .. })
        ));
        let small = Ctx::new().with_memory_limit(2 << 20);
        assert!(matches!(
            admit(&small, Some(1 << 20), 0),
            Err(QError::MemoryExceeded { .. })
        ));
        let held = admit(&small, Some(1 << 17), 0).expect("one mebibyte fits");
        assert_eq!(small.memory().used(), 1 << 20);
        drop(held);
        assert_eq!(small.memory().used(), 0);
    }

    /// Carrying by the identity changes nothing; by a permutation matrix it
    /// permutes every index alike.
    #[test]
    fn carrying_by_an_orthogonal_matrix_rotates_all_three_indices() {
        let n = 3;
        let t: Vec<f64> = (0..27).map(|x| f64::from(x) * 0.37 - 2.0).collect();
        let mut identity = vec![0.0; 9];
        for a in 0..3 {
            identity[a * 3 + a] = 1.0;
        }
        let mut work = 0;
        assert_eq!(carry(&identity, &t, n, n, &mut work), t);
        // S[a][x] = 1 when x = (a + 1) mod 3.
        let mut shift = vec![0.0; 9];
        for a in 0..3 {
            shift[a * 3 + (a + 1) % 3] = 1.0;
        }
        let u = carry(&shift, &t, n, n, &mut work);
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    let x = (((a + 1) % 3) * 3 + (b + 1) % 3) * 3 + (c + 1) % 3;
                    assert_eq!(u[(a * 3 + b) * 3 + c].to_bits(), t[x].to_bits());
                }
            }
        }
        assert!(work > 0);
    }

    /// The storage counts are sums of cubes and products, and overflow is
    /// reported.
    #[test]
    fn storage_counts_and_overflow() {
        let list = vec![[0, 0, 1], [0, 1, 1]];
        let f = [-1.0, 0.1, 0.1, -0.9];
        let all = neighbours(&list, &f, 2);
        // Each reads the other.
        assert_eq!(all[0].len(), 1);
        assert_eq!(all[1].len(), 1);
        let dims = [2, 3];
        assert_eq!(
            fixed_elements(&dims, &all),
            Some(2 * 8 + 2 + 2 * 27 + 3 + 2 * 3 + 3 * 2)
        );
        assert_eq!(
            iteration_elements(&dims, 0, 4),
            Some(3 * 8 + 3 * 27 + 3 * 27 * 4)
        );
        assert_eq!(
            iteration_elements(&dims, 8, 1),
            Some(19 * 8 + 19 * 27 + 3 * 27)
        );
        assert_eq!(iteration_elements(&[usize::MAX], 0, 1), None);
    }
}
