//! Disentanglement of Souza, Marzari and Vanderbilt: the smoothest
//! `J`-dimensional subspace inside an energy window of entangled bands.
//!
//! # Windows
//!
//! At every mesh point the states with eigenvalues inside the **outer window**
//! are the candidates, and those inside the **frozen window** are kept
//! exactly: the subspace contains them, so the model reproduces their
//! eigenvalues at the mesh points. The outer window may be open above
//! (`f64::INFINITY`), which takes every band the overlaps were computed for; a
//! finite upper edge above the highest computed band at some mesh point is
//! refused, because states of the window would be missing there.
//!
//! An open outer window is cut by band index, not by energy. Where that cut
//! falls inside a degenerate multiplet, which member is kept is arbitrary and
//! need not be the same at `k` and `−k`: the subspace then loses the symmetry
//! of the crystal and time reversal, and the Wannier functions come out
//! unequal and complex. This was observed for silicon with twelve bands on a
//! `3 × 3 × 3` mesh; a finite upper edge below the highest computed band
//! everywhere removed it. The reality check of [`crate::mlwf`] is what shows
//! it.
//!
//! # Iteration
//!
//! The subspace at `k` is the span of the columns of `Q(k)` (window states by
//! `J`). It starts from the Löwdin-orthonormalised projections of the trial
//! functions; with frozen states, those are taken first and the remaining
//! directions are the leading eigenvectors of the projector onto the trial
//! subspace restricted to the non-frozen states. Each iteration builds, for
//! every mesh point,
//!
//! ```text
//! Z(k) = Σ_b w_b [M^{(k,b)} Q(k+b)] [M^{(k,b)} Q(k+b)]†
//! ```
//!
//! on the non-frozen states from the subspaces of the **previous** iteration,
//! mixes it with the previous input, `Z_in = α Z + (1 − α) Z_in`, and takes
//! its leading `J − N_frozen(k)` eigenvectors. This lowers the
//! gauge-invariant spread `Ω_I = ⟨Σ_b w_b (J − ‖Q(k)† M Q(k+b)‖²)⟩`; the run
//! stops when `Ω_I` changes by less than the tolerance on three consecutive
//! iterations, and otherwise returns `converged == false` with its history.
//!
//! # Result
//!
//! [`Subspace::overlaps`] holds the overlaps and projections inside the
//! optimal subspace, and its `frame` the subspace itself over all bands of the
//! Bloch set: [`crate::mlwf::run`] localises inside it, and its gauge then
//! refers to the original bands.

use std::ops::Range;

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::complex::Complex;

use crate::{
    CMatrix,
    bloch::Bloch,
    linear::{adjoint_mul, eigh, invalid, lowdin, mul, norm_sqr, unitarity_defect},
    mlwf::{CONVERGENCE_WINDOW, PROJECTION_FLOOR},
    overlaps::Overlaps,
};

/// The two energy windows, in Hartree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Windows {
    /// Lower and upper edge of the outer window; the upper edge may be
    /// `f64::INFINITY`.
    pub outer: (f64, f64),
    /// Lower and upper edge of the frozen window, inside the outer one.
    pub frozen: Option<(f64, f64)>,
}

/// Iteration controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    /// Largest number of iterations.
    pub max_iterations: u32,
    /// Convergence threshold on the change of `Ω_I` per iteration, in Bohr².
    pub tolerance: f64,
    /// Mixing fraction `α` of the new `Z` matrices, in `(0, 1]`.
    pub mixing: f64,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            max_iterations: 2000,
            tolerance: 1e-10,
            mixing: 0.5,
        }
    }
}

/// The optimal subspace and how it was reached.
#[derive(Debug, Clone)]
pub struct Subspace {
    /// Whether the convergence criterion was met.
    pub converged: bool,
    /// `Ω_I` in Bohr² at the start and after every iteration.
    pub history: Vec<f64>,
    /// The final `Ω_I` in Bohr².
    pub invariant_spread: f64,
    /// For every mesh point, the states of the overlaps inside the outer window.
    pub window: Vec<Range<usize>>,
    /// For every mesh point, the states inside the frozen window.
    pub frozen: Vec<Range<usize>>,
    /// Largest deviation of any `Q(k)† Q(k)` from the identity.
    pub orthonormality: f64,
    /// Overlaps and projections inside the subspace, with the subspace over
    /// all bands of the Bloch set as their frame.
    pub overlaps: Overlaps,
}

/// The eigenvalues, at mesh point `k`, of the states the overlaps refer to:
/// the bands their frame selects.
#[allow(clippy::float_cmp)] // A selection matrix holds exact zeros and ones.
fn state_energies(bloch: &Bloch, overlaps: &Overlaps, k: usize) -> Result<Vec<f64>> {
    let frame = &overlaps.frame[k];
    (0..frame.cols())
        .map(|state| {
            let mut band = None;
            for row in 0..frame.rows() {
                let z = frame.get(row, state);
                if z.re == 1.0 && z.im == 0.0 && band.is_none() {
                    band = Some(row);
                } else if z.re != 0.0 || z.im != 0.0 {
                    return Err(invalid(
                        "wannier.overlaps",
                        "disentanglement needs overlaps of whole bands, as overlaps::run returns them",
                    ));
                }
            }
            band.map(|b| bloch.eigenvalues(k)[b]).ok_or_else(|| {
                invalid("wannier.overlaps", "a state of the overlaps selects no band")
            })
        })
        .collect()
}

/// `Ω_I` of subspaces `q` (states by `J`, zero outside the window).
fn invariant_spread(overlaps: &Overlaps, q: &[CMatrix]) -> f64 {
    let count = q[0].cols() as f64;
    let mut total = 0.0;
    for (k, row) in overlaps.m.iter().enumerate() {
        for (b, m) in row.iter().enumerate() {
            let inside = adjoint_mul(&q[k], &mul(m, &q[overlaps.neighbours[k][b]]));
            total += overlaps.shells.vectors[b].weight * (count - norm_sqr(&inside));
        }
    }
    total / q.len() as f64
}

/// The leading `count` eigenvectors of a Hermitian matrix, as columns.
fn leading(ctx: &Ctx, matrix: &CMatrix, count: usize) -> Result<CMatrix> {
    let n = matrix.rows();
    let (_, vectors) = eigh(ctx, matrix)?;
    let mut out = CMatrix::zeros(n, count);
    for column in 0..count {
        for row in 0..n {
            out.set(row, column, vectors.get(row, n - 1 - column));
        }
    }
    Ok(out)
}

/// Find the optimal `J`-dimensional subspace of the states of `overlaps`
/// inside `windows`, `J` being the number of trial functions.
///
/// # Errors
/// Refuses overlaps that are not of whole bands of `bloch`, malformed windows
/// or controls, a finite outer edge above the highest computed band at some
/// mesh point, a mesh point with fewer window states than Wannier functions,
/// a frozen window that holds more states than Wannier functions at some mesh
/// point, and trial functions that are linearly dependent inside the window;
/// propagates memory exhaustion and cancellation. Non-convergence is not an
/// error: see [`Subspace::converged`].
#[allow(clippy::too_many_lines)] // Windows, start, iteration and projection, read in order.
pub fn run(
    ctx: &Ctx,
    bloch: &Bloch,
    overlaps: &Overlaps,
    windows: &Windows,
    controls: &Controls,
) -> Result<Subspace> {
    ctx.check_cancelled()?;
    let points = overlaps.a.len();
    let states = overlaps.states();
    let count = overlaps.trials();
    let shaped = points == bloch.kpoints()
        && count > 0
        && overlaps.frame.len() == points
        && overlaps.m.len() == points
        && overlaps.neighbours.len() == points
        && overlaps
            .frame
            .iter()
            .all(|f| f.rows() == bloch.bands() && f.cols() == states)
        && overlaps.m.iter().zip(&overlaps.neighbours).all(|(row, n)| {
            row.len() == overlaps.shells.vectors.len()
                && n.len() == row.len()
                && row.iter().all(|m| m.rows() == states && m.cols() == states)
        });
    if !shaped {
        return Err(invalid(
            "wannier.overlaps",
            "the overlaps were not computed from this Bloch set",
        ));
    }
    let (low, high) = windows.outer;
    let window_fine = low.is_finite() && !high.is_nan() && high > low;
    let frozen_fine = windows
        .frozen
        .is_none_or(|(a, b)| a.is_finite() && b.is_finite() && b >= a && a >= low && b <= high);
    if !window_fine || !frozen_fine {
        return Err(invalid(
            "wannier.windows",
            "the outer window needs a finite lower edge below its upper edge, and the frozen window must be finite and inside it",
        ));
    }
    let controls_fine = controls.tolerance.is_finite()
        && controls.tolerance > 0.0
        && controls.mixing > 0.0
        && controls.mixing <= 1.0;
    if !controls_fine {
        return Err(invalid(
            "wannier.controls",
            "need a positive finite tolerance and a mixing fraction in (0, 1]",
        ));
    }
    let mut window = Vec::with_capacity(points);
    let mut frozen = Vec::with_capacity(points);
    for k in 0..points {
        let energies = state_energies(bloch, overlaps, k)?;
        let inside = |range: (f64, f64)| -> Range<usize> {
            let start = energies.partition_point(|&e| e < range.0);
            let end = energies.partition_point(|&e| e <= range.1);
            start..end.max(start)
        };
        let outer = inside(windows.outer);
        if high.is_finite() && energies.last().is_some_and(|&top| top <= high) {
            return Err(invalid(
                "wannier.windows",
                format!(
                    "the outer window reaches {high} Ha, above the highest computed band at mesh point {k}; compute more bands or lower the window"
                ),
            ));
        }
        if outer.len() < count {
            return Err(invalid(
                "wannier.windows",
                format!(
                    "the outer window holds {} states at mesh point {k}, fewer than the {count} Wannier functions",
                    outer.len()
                ),
            ));
        }
        let inner = windows.frozen.map_or(outer.start..outer.start, inside);
        if inner.len() > count {
            return Err(invalid(
                "wannier.windows",
                format!(
                    "the frozen window holds {} states at mesh point {k}, more than the {count} Wannier functions",
                    inner.len()
                ),
            ));
        }
        window.push(outer);
        frozen.push(inner);
    }
    ctx.memory()
        .check((points * states * (states + count)) as u64 * 32)?;

    // The starting subspace: projections, orthonormalised inside the window.
    let free_states = |k: usize| -> Vec<usize> {
        window[k]
            .clone()
            .filter(|s| !frozen[k].contains(s))
            .collect()
    };
    let assemble = |k: usize, free: &CMatrix| -> CMatrix {
        // Frozen states first as unit columns, then the free directions.
        let mut q = CMatrix::zeros(states, count);
        for (column, state) in frozen[k].clone().enumerate() {
            q.set(state, column, Complex::ONE);
        }
        let offset = frozen[k].len();
        for (row, state) in free_states(k).into_iter().enumerate() {
            for column in 0..free.cols() {
                q.set(state, offset + column, free.get(row, column));
            }
        }
        q
    };
    let mut q: Vec<CMatrix> = Vec::with_capacity(points);
    for k in 0..points {
        ctx.check_cancelled()?;
        let size = window[k].len();
        let mut inside = CMatrix::zeros(size, count);
        for (row, state) in window[k].clone().enumerate() {
            for column in 0..count {
                inside.set(row, column, overlaps.a[k].get(state, column));
            }
        }
        let trial = lowdin(ctx, &inside, PROJECTION_FLOOR, "wannier.trials")?;
        if frozen[k].is_empty() {
            let mut start = CMatrix::zeros(states, count);
            for (row, state) in window[k].clone().enumerate() {
                for column in 0..count {
                    start.set(state, column, trial.get(row, column));
                }
            }
            q.push(start);
            continue;
        }
        // The projector onto the trial subspace, restricted to the free states.
        let free = free_states(k);
        let mut restricted = CMatrix::zeros(free.len(), free.len());
        for (i, &si) in free.iter().enumerate() {
            for (j, &sj) in free.iter().enumerate() {
                let mut total = Complex::ZERO;
                for column in 0..count {
                    total += trial.get(si - window[k].start, column)
                        * trial.get(sj - window[k].start, column).conj();
                }
                restricted.set(i, j, total);
            }
        }
        let directions = leading(ctx, &restricted, count - frozen[k].len())?;
        q.push(assemble(k, &directions));
    }

    let mut history = vec![invariant_spread(overlaps, &q)];
    let mut previous: Vec<Option<CMatrix>> = vec![None; points];
    let mut quiet = 0;
    let mut converged = false;
    for _ in 0..controls.max_iterations {
        ctx.check_cancelled()?;
        let mut next = Vec::with_capacity(points);
        for k in 0..points {
            let free = free_states(k);
            let wanted = count - frozen[k].len();
            if wanted == 0 || free.len() == wanted {
                // Nothing to choose: the subspace is the frozen states, or
                // the whole window.
                next.push(q[k].clone());
                continue;
            }
            let mut z = CMatrix::zeros(free.len(), free.len());
            for (b, m) in overlaps.m[k].iter().enumerate() {
                let image = mul(m, &q[overlaps.neighbours[k][b]]);
                let weight = overlaps.shells.vectors[b].weight;
                for (i, &si) in free.iter().enumerate() {
                    for (j, &sj) in free.iter().enumerate() {
                        let mut total = Complex::ZERO;
                        for column in 0..count {
                            total += image.get(si, column) * image.get(sj, column).conj();
                        }
                        z.set(i, j, z.get(i, j) + total.scale(weight));
                    }
                }
            }
            if let Some(old) = &previous[k] {
                for i in 0..free.len() {
                    for j in 0..free.len() {
                        let mixed = z.get(i, j).scale(controls.mixing)
                            + old.get(i, j).scale(1.0 - controls.mixing);
                        z.set(i, j, mixed);
                    }
                }
            }
            let directions = leading(ctx, &z, wanted)?;
            previous[k] = Some(z);
            next.push(assemble(k, &directions));
        }
        q = next;
        let spread = invariant_spread(overlaps, &q);
        let change = (spread - history[history.len() - 1]).abs();
        history.push(spread);
        quiet = if change < controls.tolerance {
            quiet + 1
        } else {
            0
        };
        if quiet >= CONVERGENCE_WINDOW {
            converged = true;
            break;
        }
    }

    let mut orthonormality: f64 = 0.0;
    for matrix in &q {
        orthonormality = orthonormality.max(unitarity_defect(matrix));
    }
    let projected = Overlaps {
        mesh: overlaps.mesh,
        shells: overlaps.shells.clone(),
        neighbours: overlaps.neighbours.clone(),
        m: overlaps
            .m
            .iter()
            .enumerate()
            .map(|(k, row)| {
                row.iter()
                    .enumerate()
                    .map(|(b, m)| adjoint_mul(&q[k], &mul(m, &q[overlaps.neighbours[k][b]])))
                    .collect()
            })
            .collect(),
        a: (0..points)
            .map(|k| adjoint_mul(&q[k], &overlaps.a[k]))
            .collect(),
        frame: (0..points)
            .map(|k| mul(&overlaps.frame[k], &q[k]))
            .collect(),
        centres: overlaps.centres.clone(),
    };
    Ok(Subspace {
        converged,
        invariant_spread: history[history.len() - 1],
        history,
        window,
        frozen,
        orthonormality,
        overlaps: projected,
    })
}
