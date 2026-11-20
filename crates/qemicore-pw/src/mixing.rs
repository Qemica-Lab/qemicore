//! Pulay density mixing with a Kerker preconditioner.
//!
//! The mixed quantity is the real-space density on the grid: one field for an
//! unpolarised system, and the pair (total, magnetisation) for a polarised one.
//! With inputs `ρ_i` and residuals `R_i = ρ_out[ρ_i] − ρ_i` kept over a short
//! history, the Pulay step takes the coefficients `c_i` that minimise
//! `‖Σ c_i R_i‖` subject to `Σ c_i = 1` and proposes
//!
//! `ρ_next = Σ c_i ρ_i + K Σ c_i R_i`,
//!
//! where `K` multiplies each Fourier component of the residual by
//! `α G²/(G² + q₀²)` (Kerker), and its `G = 0` component by `α`. Kerker
//! damping suppresses the long-wavelength charge sloshing of metals and large
//! cells; `q₀ = 0` turns it off. The same `K` acts on the total density and on
//! the magnetisation, which makes the step identical to mixing the two spin
//! densities separately: a spin channel that is empty in every input and
//! output stays exactly empty, instead of acquiring a small density of either
//! sign that a gradient-corrected functional turns into a rough potential.
//!
//! State that is not a density — the occupation matrices of DFT+U — rides
//! along as an auxiliary vector: it enters the Pulay metric with a caller's
//! weight, is combined with the same coefficients `c_i`, and takes the plain
//! fraction `α` of its residual with no wavevector to damp.
//!
//! If the Pulay equations are singular the history is dropped to the latest
//! entry, which is a plain preconditioned step. Mixing only chooses the next
//! trial density; it never alters a reported quantity.
//!
//! # LDOS preconditioner
//!
//! Off by default, and with the defaults the step is the one described above,
//! to the bit. With [`Preconditioner::Ldos`] (Herbst and Levitt 2022) `K` is
//! replaced by `α P⁻¹` with `P = 1 − χ₀ v`, `v` the Hartree kernel `4π/G²`
//! and the charge-conserving local model `χ₀ δρ = −L δρ + L ∫L δρ / ∫L` of
//! the independent-particle response, `L(r)` the local density of states at
//! the Fermi level (supplied each cycle by the caller from the smeared bands).
//! `P x = R` is solved by restarted GMRES with FFT applications of `v`. In a
//! uniform metal it reduces to Kerker with the Thomas–Fermi wavevector; where
//! `L` vanishes (vacuum, a gapped region, fixed occupations) it is plain
//! mixing, so one operator serves metal, slab and vacuum. Unpolarised
//! densities only: applied to a magnetisation it would break the
//! empty-channel guarantee above. Kinetic-energy-density components keep the
//! Kerker step.
//!
//! # Measured
//!
//! Cycles to convergence with `examples/mixing_bench` (PBE, cold smearing
//! 0.01 Ha, 8–10 Ha, space-group mesh; default α = 0.7, q₀ = 0.8, history 8):
//!
//! | cell | Pulay–Kerker | LDOS |
//! |---|---|---|
//! | Al fcc | 7 | 10 |
//! | Na bcc | 10 | 12 |
//! | Al, 16 layers, no vacuum | 9 | 19 |
//! | Al(100) 7 layers + 12 Å vacuum | 22 | 13 |
//! | Si(100) 8 layers + 10 Å vacuum | 20 | 16 |
//!
//! The LDOS preconditioner pays where there is vacuum (3.0× and 1.6× faster
//! wall time on the two slabs) and costs cycles in bulk metals, where Kerker
//! at q₀ = 0.8 is already near its optimum. Over a warm-started five-point
//! strain series the LDOS slab totals fall from 98 to 52 cycles (Al) and 84
//! to 68 (Si). Periodic Pulay, restarted Pulay and recycled Ritz modes of the
//! converged history were measured on the same cells — a set with no magnetic
//! and no hard-convergence cell — and never took fewer cycles than the
//! default; removed 2026-11-18.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::reduce;

use crate::basis::DenseGrid;

/// What turns a residual into a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Preconditioner {
    /// `α G²/(G² + q₀²)` per Fourier component (`α` alone when `q₀ = 0`).
    #[default]
    Kerker,
    /// `α (1 − χ₀ v)⁻¹` with the local-density-of-states model of `χ₀`.
    Ldos,
}

/// Mixing controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    /// Linear mixing fraction `α`.
    pub alpha: f64,
    /// Kerker wavevector `q₀` in inverse Bohr; zero disables the damping.
    pub kerker: f64,
    /// Number of previous iterations the Pulay step uses.
    pub history: usize,
    /// The preconditioner.
    pub preconditioner: Preconditioner,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            alpha: 0.7,
            kerker: 0.8,
            history: 8,
            preconditioner: Preconditioner::Kerker,
        }
    }
}

/// GMRES controls of the LDOS preconditioner: relative tolerance, Krylov
/// dimension per restart, and restarts.
const GMRES: (f64, usize, usize) = (1e-4, 30, 4);

/// Mixing state: the retained inputs and residuals.
#[derive(Debug, Clone)]
pub struct Mixer {
    controls: Controls,
    inputs: Vec<Vec<Vec<f64>>>,
    residuals: Vec<Vec<Vec<f64>>>,
    extra_inputs: Vec<Vec<f64>>,
    extra_residuals: Vec<Vec<f64>>,
    /// Fermi-level local density of states for the LDOS preconditioner.
    ldos: Option<Vec<f64>>,
    /// Leading mixed components that are densities.
    density_components: Option<usize>,
}

fn inner(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter().zip(b).map(|(x, y)| reduce::dot(x, y)).sum()
}

/// Solve the bordered Pulay system by Gaussian elimination with partial
/// pivoting; `None` when a pivot vanishes.
fn pulay(overlaps: &[Vec<f64>]) -> Option<Vec<f64>> {
    let m = overlaps.len();
    let scale = overlaps
        .iter()
        .enumerate()
        .map(|(i, row)| row[i])
        .fold(0.0_f64, f64::max);
    if scale <= 0.0 || scale.is_nan() {
        return None;
    }
    let size = m + 1;
    let mut a = vec![vec![0.0; size + 1]; size];
    for i in 0..m {
        for j in 0..m {
            a[i][j] = overlaps[i][j] / scale;
        }
        a[i][m] = 1.0;
        a[m][i] = 1.0;
    }
    a[m][size] = 1.0;
    for column in 0..size {
        let pivot =
            (column..size).max_by(|&x, &y| a[x][column].abs().total_cmp(&a[y][column].abs()))?;
        if a[pivot][column].abs() < 1e-13 {
            return None;
        }
        a.swap(column, pivot);
        let pivot_row = a[column].clone();
        for (row, target) in a.iter_mut().enumerate() {
            if row != column {
                let factor = target[column] / pivot_row[column];
                for (x, p) in target[column..].iter_mut().zip(&pivot_row[column..]) {
                    *x -= factor * p;
                }
            }
        }
    }
    let solution: Vec<f64> = (0..m).map(|i| a[i][size] / a[i][i]).collect();
    solution.iter().all(|c| c.is_finite()).then_some(solution)
}

impl Mixer {
    /// A mixer with empty history.
    #[must_use]
    pub fn new(controls: Controls) -> Self {
        Self {
            controls,
            inputs: Vec::new(),
            residuals: Vec::new(),
            extra_inputs: Vec::new(),
            extra_residuals: Vec::new(),
            ldos: None,
            density_components: None,
        }
    }

    /// Supply the Fermi-level local density of states (states per Hartree
    /// per Bohr³, on the grid) for the next step's LDOS preconditioner.
    pub fn set_ldos(&mut self, ldos: Vec<f64>) {
        self.ldos = Some(ldos);
    }

    /// The preconditioner applied to the residual `r` of component
    /// `component`.
    fn precondition(
        &self,
        ctx: &Ctx,
        grid: &DenseGrid,
        component: usize,
        density_components: usize,
        r: &[f64],
    ) -> Result<Vec<f64>> {
        let alpha = self.controls.alpha;
        if self.controls.preconditioner == Preconditioner::Ldos
            && component < density_components
            && let Some(ldos) = &self.ldos
        {
            let x = ldos_solve(ctx, grid, ldos, r)?;
            return Ok(x.into_iter().map(|v| alpha * v).collect());
        }
        let mut coefficients = grid.to_reciprocal(ctx, r)?;
        for (z, &g2) in coefficients.iter_mut().zip(grid.g2()) {
            let factor = if self.controls.kerker > 0.0 && g2 > 0.0 {
                alpha * g2 / (g2 + self.controls.kerker * self.controls.kerker)
            } else {
                alpha
            };
            z[0] *= factor;
            z[1] *= factor;
        }
        grid.to_real(ctx, &coefficients)
    }

    /// The preconditioned step `K r` for every component.
    fn step(
        &self,
        ctx: &Ctx,
        grid: &DenseGrid,
        density_components: usize,
        r: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>> {
        r.iter()
            .enumerate()
            .map(|(c, x)| self.precondition(ctx, grid, c, density_components, x))
            .collect()
    }

    /// Record `(input, output)` and return the next trial density. Component 0
    /// is the total density; component 1, when present, the magnetisation.
    ///
    /// # Errors
    /// Propagates transform memory and cancellation errors.
    pub fn next(
        &mut self,
        ctx: &Ctx,
        grid: &DenseGrid,
        input: &[Vec<f64>],
        output: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>> {
        Ok(self.next_with(ctx, grid, input, output, (&[], &[]), 0.0)?.0)
    }

    /// As [`Self::next`], carrying an auxiliary vector `(input, output)` of
    /// any fixed length along: its residual is added to the Pulay metric
    /// multiplied by `weight`, and its next value is returned beside the
    /// density. An empty auxiliary vector leaves the density step unchanged.
    ///
    /// # Errors
    /// Propagates transform memory and cancellation errors.
    #[allow(clippy::too_many_lines)] // One step: record, solve the Pulay system, combine and precondition.
    pub fn next_with(
        &mut self,
        ctx: &Ctx,
        grid: &DenseGrid,
        input: &[Vec<f64>],
        output: &[Vec<f64>],
        extra: (&[f64], &[f64]),
        weight: f64,
    ) -> Result<(Vec<Vec<f64>>, Vec<f64>)> {
        let carried = !extra.0.is_empty();
        self.extra_inputs.push(extra.0.to_vec());
        self.extra_residuals
            .push(extra.1.iter().zip(extra.0).map(|(o, i)| o - i).collect());
        let residual: Vec<Vec<f64>> = input
            .iter()
            .zip(output)
            .map(|(i, o)| o.iter().zip(i).map(|(a, b)| a - b).collect())
            .collect();
        self.inputs.push(input.to_vec());
        self.residuals.push(residual);
        if self.inputs.len() > self.controls.history.max(1) {
            self.inputs.remove(0);
            self.residuals.remove(0);
            self.extra_inputs.remove(0);
            self.extra_residuals.remove(0);
        }
        let m = self.inputs.len();
        let overlaps: Vec<Vec<f64>> = (0..m)
            .map(|i| {
                (0..m)
                    .map(|j| {
                        let density = inner(&self.residuals[i], &self.residuals[j]);
                        if carried {
                            density
                                + weight
                                    * reduce::dot(
                                        &self.extra_residuals[i],
                                        &self.extra_residuals[j],
                                    )
                        } else {
                            density
                        }
                    })
                    .collect()
            })
            .collect();
        let coefficients = pulay(&overlaps).unwrap_or_else(|| {
            self.inputs.drain(..m - 1);
            self.residuals.drain(..m - 1);
            self.extra_inputs.drain(..m - 1);
            self.extra_residuals.drain(..m - 1);
            vec![1.0]
        });
        let mut carried_next = vec![0.0; extra.0.len()];
        for (c, (inputs, residuals)) in coefficients
            .iter()
            .zip(self.extra_inputs.iter().zip(&self.extra_residuals))
        {
            for (slot, (i, r)) in carried_next.iter_mut().zip(inputs.iter().zip(residuals)) {
                *slot += c * (i + self.controls.alpha * r);
            }
        }
        let components = input.len();
        let n = grid.len();
        let mut next = vec![vec![0.0; n]; components];
        let mut optimal = vec![vec![0.0; n]; components];
        for (c, (inputs, residuals)) in coefficients
            .iter()
            .zip(self.inputs.iter().zip(&self.residuals))
        {
            for component in 0..components {
                for j in 0..n {
                    next[component][j] += c * inputs[component][j];
                    optimal[component][j] += c * residuals[component][j];
                }
            }
        }
        let step = self.step(ctx, grid, self.density_components(components), &optimal)?;
        for (component, s) in step.iter().enumerate() {
            for (x, s) in next[component].iter_mut().zip(s) {
                *x += s;
            }
        }
        Ok((next, carried_next))
    }

    /// Components the LDOS preconditioner acts on: the density, set by
    /// [`Self::set_density_components`] (the kinetic densities that follow
    /// keep the Kerker step).
    fn density_components(&self, components: usize) -> usize {
        self.density_components.unwrap_or(components)
    }

    /// Declare how many of the mixed components are densities (the rest are
    /// kinetic-energy densities, which keep the Kerker step under the LDOS
    /// preconditioner).
    pub fn set_density_components(&mut self, count: usize) {
        self.density_components = Some(count);
    }
}

/// Solve `(1 − χ₀ v) x = r` with `χ₀ δρ = −L δρ + L ∫L δρ / ∫L` and
/// `v = 4π/G²` (zero at `G = 0`) by restarted GMRES; the solution of a zero
/// right-hand side is exactly zero.
fn ldos_solve(ctx: &Ctx, grid: &DenseGrid, ldos: &[f64], r: &[f64]) -> Result<Vec<f64>> {
    let total: f64 = ldos.iter().sum();
    let apply = |x: &[f64]| -> Result<Vec<f64>> {
        let mut coefficients = grid.to_reciprocal(ctx, x)?;
        for (z, &g2) in coefficients.iter_mut().zip(grid.g2()) {
            let factor = if g2 > 0.0 {
                4.0 * std::f64::consts::PI / g2
            } else {
                0.0
            };
            z[0] *= factor;
            z[1] *= factor;
        }
        let potential = grid.to_real(ctx, &coefficients)?;
        let projected = if total.abs() > 0.0 {
            reduce::dot(ldos, &potential) / total
        } else {
            0.0
        };
        Ok(x.iter()
            .zip(ldos.iter().zip(&potential))
            .map(|(xi, (l, v))| xi + l * v - l * projected)
            .collect())
    };
    gmres(ctx, r, apply)
}

/// Restarted GMRES with modified Gram–Schmidt for a real operator, from a
/// zero start; stops at the relative residual of [`GMRES`].
#[allow(clippy::needless_range_loop)] // Hessenberg indices follow the algorithm's notation.
fn gmres(ctx: &Ctx, b: &[f64], apply: impl Fn(&[f64]) -> Result<Vec<f64>>) -> Result<Vec<f64>> {
    let (tolerance, dimension, restarts) = GMRES;
    let n = b.len();
    let mut x = vec![0.0; n];
    let b_norm = reduce::dot(b, b).sqrt();
    if b_norm == 0.0 {
        return Ok(x);
    }
    for _ in 0..restarts {
        ctx.check_cancelled()?;
        let ax = apply(&x)?;
        let r: Vec<f64> = b.iter().zip(&ax).map(|(p, q)| p - q).collect();
        let beta = reduce::dot(&r, &r).sqrt();
        if beta <= tolerance * b_norm {
            break;
        }
        let mut basis: Vec<Vec<f64>> = vec![r.iter().map(|v| v / beta).collect()];
        let mut h = vec![vec![0.0; dimension]; dimension + 1];
        let (mut cs, mut sn) = (vec![0.0; dimension], vec![0.0; dimension]);
        let mut g = vec![0.0; dimension + 1];
        g[0] = beta;
        let mut used = 0;
        for j in 0..dimension {
            let mut w = apply(&basis[j])?;
            for i in 0..=j {
                h[i][j] = reduce::dot(&w, &basis[i]);
                for (a, v) in w.iter_mut().zip(&basis[i]) {
                    *a -= h[i][j] * v;
                }
            }
            h[j + 1][j] = reduce::dot(&w, &w).sqrt();
            for i in 0..j {
                let t = cs[i] * h[i][j] + sn[i] * h[i + 1][j];
                h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j];
                h[i][j] = t;
            }
            let rho = h[j][j].hypot(h[j + 1][j]);
            if rho == 0.0 {
                used = j;
                break;
            }
            cs[j] = h[j][j] / rho;
            sn[j] = h[j + 1][j] / rho;
            h[j][j] = rho;
            h[j + 1][j] = 0.0;
            g[j + 1] = -sn[j] * g[j];
            g[j] *= cs[j];
            used = j + 1;
            let breakdown = h[j + 1][j] == 0.0 && rho == 0.0;
            if g[j + 1].abs() <= tolerance * b_norm || breakdown {
                break;
            }
            let norm = reduce::dot(&w, &w).sqrt();
            if norm == 0.0 {
                break;
            }
            basis.push(w.iter().map(|v| v / norm).collect());
        }
        // Back substitution for the least-squares coefficients.
        let mut coefficient = vec![0.0; used];
        for i in (0..used).rev() {
            let mut v = g[i];
            for l in i + 1..used {
                v -= h[i][l] * coefficient[l];
            }
            coefficient[i] = v / h[i][i];
        }
        for (c, v) in coefficient.iter().zip(&basis) {
            for (a, b) in x.iter_mut().zip(v) {
                *a += c * b;
            }
        }
        if g[used].abs() <= tolerance * b_norm {
            break;
        }
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::needless_range_loop,
        reason = "tests compare exact values and index small fixed tables"
    )]
    use super::*;

    fn cubic_grid(ctx: &Ctx) -> DenseGrid {
        use crate::basis::Cell;
        use qemicore_common::units::Length;
        use qemicore_pbc::Lattice;
        let a = 6.0;
        let cell = Cell::new(
            Lattice::new(
                [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]].map(|v| v.map(Length::bohr)),
            )
            .unwrap(),
        );
        DenseGrid::new(ctx, &cell, &cell, 2.0).unwrap()
    }

    /// `cos(G·r)` for the reciprocal vector of `index` on `grid`.
    fn wave(grid: &DenseGrid, index: [i64; 3]) -> Vec<f64> {
        let dims = grid.dims();
        let mut out = Vec::with_capacity(grid.len());
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let phase = 2.0
                        * std::f64::consts::PI
                        * (index[0] as f64 * i as f64 / dims[0] as f64
                            + index[1] as f64 * j as f64 / dims[1] as f64
                            + index[2] as f64 * k as f64 / dims[2] as f64);
                    out.push(phase.cos());
                }
            }
        }
        out
    }

    /// The LDOS preconditioner is plain mixing where there are no states at
    /// the Fermi level, and Kerker with the Thomas–Fermi wavevector
    /// `q² = 4π L` in a uniform metal: a single plane wave of the residual is
    /// scaled by `α G²/(G² + 4π L)`.
    #[test]
    fn the_ldos_preconditioner_is_plain_mixing_without_states_and_kerker_in_a_uniform_metal() {
        let ctx = Ctx::new();
        let grid = cubic_grid(&ctx);
        let r = wave(&grid, [1, 0, 0]);
        let controls = Controls {
            preconditioner: Preconditioner::Ldos,
            ..Controls::default()
        };
        let mut mixer = Mixer::new(controls);
        mixer.set_ldos(vec![0.0; grid.len()]);
        let plain = mixer.precondition(&ctx, &grid, 0, 1, &r).unwrap();
        for (p, x) in plain.iter().zip(&r) {
            assert!((p - controls.alpha * x).abs() < 1e-14);
        }
        let l0 = 0.05;
        mixer.set_ldos(vec![l0; grid.len()]);
        let metal = mixer.precondition(&ctx, &grid, 0, 1, &r).unwrap();
        let g2 = (2.0 * std::f64::consts::PI / 6.0).powi(2);
        let factor = controls.alpha * g2 / (g2 + 4.0 * std::f64::consts::PI * l0);
        for (p, x) in metal.iter().zip(&r) {
            assert!((p - factor * x).abs() < 1e-6, "{p} vs {}", factor * x);
        }
        // A zero residual stays exactly zero.
        let zero = mixer
            .precondition(&ctx, &grid, 0, 1, &vec![0.0; grid.len()])
            .unwrap();
        assert!(zero.iter().all(|&x| x == 0.0));
    }

    /// A linear fixed point `R(ρ) = M(ρ* − ρ)` with one slow mode (`M` is
    /// one except on a single plane wave, where it is 0.1): the mixer
    /// converges to `ρ*`.
    #[test]
    fn the_mixer_converges_on_a_linear_fixed_point_with_a_slow_mode() {
        let ctx = Ctx::new();
        let grid = cubic_grid(&ctx);
        let n = grid.len();
        let slow = wave(&grid, [0, 1, 0]);
        let norm2 = reduce::dot(&slow, &slow);
        let target: Vec<f64> = (0..n).map(|i| 0.3 + 0.1 * ((i % 7) as f64 - 3.0)).collect();
        let residual = |rho: &[f64]| -> Vec<f64> {
            let d: Vec<f64> = target.iter().zip(rho).map(|(t, x)| t - x).collect();
            let along = reduce::dot(&slow, &d) / norm2;
            d.iter()
                .zip(&slow)
                .map(|(x, s)| x - 0.9 * along * s)
                .collect()
        };
        let mut mixer = Mixer::new(Controls {
            kerker: 0.0,
            history: 3,
            ..Controls::default()
        });
        let mut rho = vec![0.0; n];
        let mut converged = false;
        for _ in 0..200 {
            let r = residual(&rho);
            if reduce::dot(&r, &r).sqrt() < 1e-9 {
                converged = true;
                break;
            }
            let out: Vec<f64> = rho.iter().zip(&r).map(|(x, y)| x + y).collect();
            rho = mixer
                .next(&ctx, &grid, &[rho.clone()], &[out])
                .unwrap()
                .remove(0);
        }
        assert!(converged);
        for (x, t) in rho.iter().zip(&target) {
            assert!((x - t).abs() < 1e-8);
        }
    }

    /// For a linear map `ρ_out = A ρ + b` Pulay mixing is exact once the
    /// history spans the space: a two-dimensional problem converges in three
    /// evaluations whatever the mixing fraction.
    #[test]
    fn pulay_coefficients_solve_a_linear_fixed_point_exactly() {
        let map = |x: [f64; 2]| {
            [
                0.3 * x[0] + 0.5 * x[1] + 1.0,
                -0.2 * x[0] + 0.1 * x[1] + 2.0,
            ]
        };
        // Fixed point of x = A x + b.
        let det = 0.7 * 0.9 + 0.5 * 0.2;
        let fixed = [(0.9 * 1.0 + 0.5 * 2.0) / det, (0.7 * 2.0 - 0.2 * 1.0) / det];
        let mut inputs: Vec<[f64; 2]> = vec![[0.0, 0.0]];
        let mut residuals: Vec<[f64; 2]> = Vec::new();
        for _ in 0..3 {
            let x = *inputs.last().unwrap();
            let out = map(x);
            residuals.push([out[0] - x[0], out[1] - x[1]]);
            let m = residuals.len();
            let overlaps: Vec<Vec<f64>> = (0..m)
                .map(|i| {
                    (0..m)
                        .map(|j| {
                            residuals[i][0] * residuals[j][0] + residuals[i][1] * residuals[j][1]
                        })
                        .collect()
                })
                .collect();
            let c = pulay(&overlaps).unwrap();
            assert!((c.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            let mut next = [0.0; 2];
            for i in 0..m {
                for a in 0..2 {
                    next[a] += c[i] * (inputs[i][a] + 0.4 * residuals[i][a]);
                }
            }
            inputs.push(next);
        }
        let last = inputs.last().unwrap();
        assert!((last[0] - fixed[0]).abs() < 1e-10 && (last[1] - fixed[1]).abs() < 1e-10);
        // A singular history is reported, not solved.
        assert!(pulay(&[vec![0.0]]).is_none());
        assert!(pulay(&[vec![1.0, 1.0], vec![1.0, 1.0]]).is_none());
    }
}
