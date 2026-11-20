//! Reduced-basis interpolation of the Kohn–Sham Hamiltonian in k (Shirley,
//! Phys. Rev. B 54, 16464, 1996; Prendergast and Louie, Phys. Rev. B 80,
//! 235126, 2009).
//!
//! The periodic parts `u_nk = e^{−ik·r} ψ_nk` vary smoothly with k, so the
//! bands of a small closed grid of k points span them anywhere in the zone to
//! good accuracy. Bands are solved at fixed potential (the converged coarse
//! one) on the closed grid `k_i = −½ + j/n`, `j = 0…n`, their plane-wave
//! coefficients gathered on the union of the grid points' plane waves, and
//! orthonormalised by twice-repeated Gram–Schmidt, keeping a vector only while
//! its residual norm exceeds the tolerance. In that basis `b`,
//!
//! `H(k) = T₀ + Σ_α k_α T_α + ½|k|² + V_loc + Σ_pq ⟨b|β_p(k)⟩ D_pq ⟨β_q(k)|b⟩`,
//!
//! with `T₀ = ⟨b|½|G|²|b⟩`, `T_α = ⟨b|G_α|b⟩` and `V_loc = ⟨b|V|b⟩` built once
//! and the projectors expanded at each k. The bands at k are the eigenvalues
//! of that small matrix: a Hamiltonian is interpolated, not a band, so
//! crossings are as sharp as they are and no band order is assumed. `k` is
//! taken in `[−½, ½)` per axis, the range the grid closes over.

use std::collections::HashMap;

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{complex::Complex, dense::Matrix, fft::Direction, hermitian};
use rayon::prelude::*;

use crate::{
    basis::{dot, invalid, unsupported},
    davidson,
    hamiltonian::{self, KBlock, inner, projector_columns},
    scf::Ground,
};

/// Bands solved at each grid point beyond those of the coarse run.
pub const EXTRA_BASIS_BANDS: usize = 4;

/// Spacing of the tabulated projector radial factors, in 1/Bohr. Four-point
/// Lagrange interpolation on it was measured against the exact factors (see
/// the tests).
pub const FORM_STEP: f64 = 0.005;

/// The radial factors of every projector channel of every species on
/// `q = j·FORM_STEP`, `j = 0…`, up to `top`.
#[derive(Debug, Clone)]
pub(crate) struct FormTable {
    values: Vec<Vec<Vec<f64>>>,
}

impl FormTable {
    pub(crate) fn new(species: &[crate::species::Species], top: f64) -> Self {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // A few thousand.
        let count = (top / FORM_STEP).ceil() as usize + 4;
        let values = species
            .iter()
            .map(|s| {
                (0..s.projectors().len())
                    .map(|i| {
                        (0..count)
                            .into_par_iter()
                            .map(|j| s.projector_form(i, j as f64 * FORM_STEP))
                            .collect()
                    })
                    .collect()
            })
            .collect();
        Self { values }
    }

    /// Four-point Lagrange interpolation at `q`.
    pub(crate) fn at(&self, species: usize, channel: usize, q: f64) -> f64 {
        let table = &self.values[species][channel];
        let x = q / FORM_STEP;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        // Nonnegative, inside the table.
        let base = (x.floor() as usize).clamp(1, table.len() - 3) - 1;
        let t = x - base as f64;
        let (y0, y1, y2, y3) = (
            table[base],
            table[base + 1],
            table[base + 2],
            table[base + 3],
        );
        let (a, b, c, d) = (t, t - 1.0, t - 2.0, t - 3.0);
        -y0 * b * c * d / 6.0 + y1 * a * c * d / 2.0 - y2 * a * b * d / 2.0 + y3 * a * b * c / 6.0
    }
}

/// A Hamiltonian reduced to a k-independent basis, per spin.
#[derive(Debug, Clone)]
pub(crate) struct ReducedBasis {
    forms: FormTable,
    modes: Vec<[i32; 3]>,
    /// Cartesian `G` of every mode.
    q: Vec<[f64; 3]>,
    spins: Vec<Reduced>,
    bands: usize,
}

#[derive(Debug, Clone)]
struct Reduced {
    vectors: Vec<Vec<Complex>>,
    /// `T₀ + V_loc`, row-major.
    fixed: Vec<Complex>,
    /// `T_α`, row-major.
    linear: [Vec<Complex>; 3],
}

fn axpy(target: &mut [Complex], factor: Complex, source: &[Complex]) {
    for (t, s) in target.iter_mut().zip(source) {
        *t += *s * factor;
    }
}

/// `⟨b_i|w ∘ b_j⟩` for a diagonal `w`, row-major.
fn diagonal_matrix(vectors: &[Vec<Complex>], weight: &[f64]) -> Vec<Complex> {
    let m = vectors.len();
    let weighted: Vec<Vec<Complex>> = vectors
        .iter()
        .map(|v| v.iter().zip(weight).map(|(z, &w)| z.scale(w)).collect())
        .collect();
    let mut out = vec![Complex::ZERO; m * m];
    let rows: Vec<Vec<Complex>> = (0..m)
        .into_par_iter()
        .map(|i| (0..m).map(|j| inner(&vectors[i], &weighted[j])).collect())
        .collect();
    for (i, row) in rows.into_iter().enumerate() {
        out[i * m..(i + 1) * m].copy_from_slice(&row);
    }
    out
}

impl ReducedBasis {
    /// Solve the bands of `ground`'s potential on the closed grid of `n`
    /// divisions per axis and reduce them to a basis.
    ///
    /// # Errors
    /// Refuses `n` of zero, a functional of the kinetic-energy density or a
    /// Hubbard term (their extra operators are not reduced), a grid point
    /// whose bands do not converge, a union of plane waves the density grid
    /// cannot hold without folding, memory exhaustion and cancellation.
    #[allow(clippy::too_many_lines)] // Grid solves, the union, Gram–Schmidt and the fixed matrices, in order.
    pub(crate) fn build(ctx: &Ctx, ground: &Ground, n: u32, tolerance: f64) -> Result<Self> {
        ctx.check_cancelled()?;
        if n == 0 || !(tolerance > 0.0 && tolerance < 1.0) {
            return Err(invalid(
                "pw.twoscale",
                "the reduced basis needs at least one grid division and a tolerance in (0, 1)",
            ));
        }
        if ground.kinetic_potential().is_some() || ground.hubbard_potential().is_some() {
            return Err(unsupported(
                "a reduced-basis interpolation with a kinetic-energy-density or Hubbard term",
                "only the kinetic, local and nonlocal pseudopotential operators are reduced",
            ));
        }
        let system = ground.system();
        let cutoff = ground.settings().cutoff.as_hartree();
        let bands = ground.kpoints[0].eigenvalues[0].len();
        let solved = bands + EXTRA_BASIS_BANDS;
        let side: Vec<f64> = (0..=n)
            .map(|j| -0.5 + f64::from(j) / f64::from(n))
            .collect();
        let mut points = Vec::new();
        for &a in &side {
            for &b in &side {
                for &c in &side {
                    points.push([a, b, c]);
                }
            }
        }
        let spins = ground.effective_potential().len();
        // A sphere folds its k into [−½, ½), so the +½ faces of the closed grid
        // are the −½ ones: solve each folded point once, and give every grid
        // point its own copy, the plane-wave indices shifted by the integer
        // n = k − k_folded (ψ = Σ c_G e^{i(k_f+G)·r} = Σ c_G e^{i(k+G−n)·r}).
        let fold = |x: f64| {
            let folded = x - x.round();
            if folded >= 0.5 { folded - 1.0 } else { folded }
        };
        let mut unique: Vec<[f64; 3]> = Vec::new();
        let mut copies: Vec<(usize, [i32; 3])> = Vec::with_capacity(points.len());
        for k in &points {
            let folded = k.map(fold);
            #[allow(clippy::cast_possible_truncation)] // Zero or one.
            let shift = std::array::from_fn(|a| (k[a] - folded[a]).round() as i32);
            let at = unique
                .iter()
                .position(|u| u.iter().zip(&folded).all(|(a, b)| (a - b).abs() < 1e-12))
                .unwrap_or_else(|| {
                    unique.push(folded);
                    unique.len() - 1
                });
            copies.push((at, shift));
        }
        let blocks: Vec<KBlock> = unique
            .par_iter()
            .map(|&k| {
                KBlock::new(
                    ctx,
                    &system.cell,
                    &system.reference,
                    &system.grid,
                    k,
                    cutoff,
                    &system.species,
                    &system.sites,
                )
            })
            .collect::<Result<_>>()?;
        let mut index: HashMap<[i32; 3], usize> = HashMap::new();
        let mut modes: Vec<[i32; 3]> = Vec::new();
        for &(at, shift) in &copies {
            for g in blocks[at].sphere().modes() {
                let moved = [g[0] - shift[0], g[1] - shift[1], g[2] - shift[2]];
                index.entry(moved).or_insert_with(|| {
                    modes.push(moved);
                    modes.len() - 1
                });
            }
        }
        let grid = &system.grid;
        let mut seen = vec![false; grid.len()];
        for &g in &modes {
            let at = grid.index_of(g);
            if seen[at] {
                return Err(unsupported(
                    "a reduced basis wider than the density grid",
                    "the union of the grid points' plane waves folds onto itself; raise the density grid factor",
                ));
            }
            seen[at] = true;
        }
        let q: Vec<[f64; 3]> = modes
            .iter()
            .map(|g| system.cell.reciprocal(g.map(f64::from)))
            .collect();
        // |k + G| never exceeds |G| plus the longest k of the half-open cell.
        let corner = system.cell.reciprocal([0.5, 0.5, 0.5]);
        let reach = [
            [1.0, 1.0, 1.0],
            [1.0, 1.0, -1.0],
            [1.0, -1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ]
        .iter()
        .map(|s| {
            let v = system.cell.reciprocal([0.5 * s[0], 0.5 * s[1], 0.5 * s[2]]);
            dot(v, v).sqrt()
        })
        .fold(dot(corner, corner).sqrt(), f64::max);
        let longest = q.iter().map(|g| dot(*g, *g).sqrt()).fold(0.0, f64::max);
        let forms = FormTable::new(&system.species, longest + reach);
        let mut reduced = Vec::with_capacity(spins);
        for s in 0..spins {
            let potential = &ground.effective_potential()[s];
            let states: Vec<Vec<Vec<Complex>>> = blocks
                .par_iter()
                .enumerate()
                .map(|(i, block)| {
                    let start = davidson::start_vectors(
                        ctx.seed(),
                        (s * unique.len() + i) as u64,
                        block.sphere().kinetic(),
                        solved,
                    )?;
                    let solution = davidson::run(
                        ctx,
                        &|v| hamiltonian::run(ctx, grid, block, potential, v),
                        block.sphere().kinetic(),
                        start,
                        davidson::Controls {
                            tolerance: 1e-8,
                            max_iterations: 300,
                            ..davidson::Controls::default()
                        },
                    )?;
                    if !solution.converged {
                        return Err(QError::Numeric {
                            operation: "qemicore_pw::twoscale::basis".into(),
                            message: format!(
                                "the bands at grid point {:?} did not converge",
                                unique[i]
                            ),
                        });
                    }
                    Ok(solution.vectors)
                })
                .collect::<Result<_>>()?;
            let mut vectors: Vec<Vec<Complex>> = Vec::new();
            for &(at, shift) in &copies {
                ctx.check_cancelled()?;
                for band in &states[at] {
                    let mut full = vec![Complex::ZERO; modes.len()];
                    for (c, g) in band.iter().zip(blocks[at].sphere().modes()) {
                        full[index[&[g[0] - shift[0], g[1] - shift[1], g[2] - shift[2]]]] = *c;
                    }
                    let before = full.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
                    for _ in 0..2 {
                        let overlaps: Vec<Complex> =
                            vectors.par_iter().map(|b| inner(b, &full)).collect();
                        for (b, o) in vectors.iter().zip(overlaps) {
                            axpy(&mut full, -o, b);
                        }
                    }
                    let after = full.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
                    if after > tolerance * before {
                        let scale = 1.0 / after;
                        for z in &mut full {
                            *z = z.scale(scale);
                        }
                        vectors.push(full);
                    }
                }
            }
            let half_g2: Vec<f64> = q.iter().map(|g| 0.5 * dot(*g, *g)).collect();
            let mut fixed = diagonal_matrix(&vectors, &half_g2);
            let linear: [Vec<Complex>; 3] = std::array::from_fn(|axis| {
                let component: Vec<f64> = q.iter().map(|g| g[axis]).collect();
                diagonal_matrix(&vectors, &component)
            });
            // ⟨b_i|V b_j⟩ through the grid, as the Hamiltonian applies V.
            let images: Vec<Vec<Complex>> = vectors
                .par_iter()
                .map(|b| {
                    let mut field = vec![[0.0, 0.0]; grid.len()];
                    for (c, g) in b.iter().zip(&modes) {
                        field[grid.index_of(*g)] = c.to_pair();
                    }
                    let mut real = grid.transform(ctx, &field, Direction::Inverse)?;
                    for (z, &v) in real.iter_mut().zip(potential) {
                        z[0] *= v;
                        z[1] *= v;
                    }
                    let back = grid.transform(ctx, &real, Direction::Forward)?;
                    Ok(modes
                        .iter()
                        .map(|g| Complex::from_pair(back[grid.index_of(*g)]))
                        .collect())
                })
                .collect::<Result<_>>()?;
            let m = vectors.len();
            for i in 0..m {
                for j in 0..m {
                    fixed[i * m + j] += inner(&vectors[i], &images[j]);
                }
            }
            reduced.push(Reduced {
                vectors,
                fixed,
                linear,
            });
        }
        Ok(Self {
            forms,
            modes,
            q,
            spins: reduced,
            bands,
        })
    }

    /// Size of the basis of each spin.
    pub(crate) fn sizes(&self) -> Vec<usize> {
        self.spins.iter().map(|r| r.vectors.len()).collect()
    }

    /// The lowest bands at reciprocal fractional `k`, `[spin][band]`, in
    /// Hartree.
    ///
    /// # Errors
    /// Memory exhaustion, cancellation and a failed eigensolve.
    pub(crate) fn eigenvalues(
        &self,
        ctx: &Ctx,
        ground: &Ground,
        k: [f64; 3],
    ) -> Result<Vec<Vec<f64>>> {
        let system = ground.system();
        let k = k.map(|x| x - x.round());
        let kc = system.cell.reciprocal(k);
        let total: Vec<[f64; 3]> = self
            .q
            .iter()
            .map(|g| [g[0] + kc[0], g[1] + kc[1], g[2] + kc[2]])
            .collect();
        let (columns, coupling) = projector_columns(
            ctx,
            &system.cell,
            k,
            &self.modes,
            &total,
            &system.species,
            &system.sites,
            &|s, i, q| self.forms.at(s, i, q),
        )?;
        let shift = 0.5 * dot(kc, kc);
        self.spins
            .iter()
            .map(|r| {
                let m = r.vectors.len();
                // P[p][i] = ⟨β_p|b_i⟩.
                let projections: Vec<Vec<Complex>> = columns
                    .iter()
                    .map(|c| r.vectors.iter().map(|b| inner(&c.values, b)).collect())
                    .collect();
                let mut h = Matrix::<Complex>::zeros(m, m);
                for i in 0..m {
                    for j in i..m {
                        let mut z = r.fixed[i * m + j];
                        for (t, &k) in r.linear.iter().zip(&kc) {
                            z += t[i * m + j].scale(k);
                        }
                        for (p, row) in coupling.iter().enumerate() {
                            for &(other, d) in row {
                                z += (projections[p][i].conj() * projections[other][j]).scale(d);
                            }
                        }
                        if i == j {
                            h.set(i, i, Complex::new(z.re + shift, 0.0));
                        } else {
                            h.set(i, j, z);
                            h.set(j, i, z.conj());
                        }
                    }
                }
                let values = hermitian::eigvalsh(ctx, &h)?;
                Ok(values.into_iter().take(self.bands).collect())
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::ctx::Ctx;

    /// The tabulated radial factors of the bundled aluminium and silicon
    /// projectors match the exact ones to 1e-9 of their largest value over the
    /// range a plane-wave basis reaches.
    #[test]
    fn tabulated_projector_factors_match_the_exact_ones() {
        let ctx = Ctx::new();
        for z in [13, 14] {
            let species = crate::species::Species::bundled(&ctx, z).unwrap();
            let list = vec![species];
            let table = FormTable::new(&list, 12.0);
            for i in 0..list[0].projectors().len() {
                let scale = (0..1200)
                    .map(|j| list[0].projector_form(i, f64::from(j) * 0.01).abs())
                    .fold(0.0, f64::max);
                for j in 0..997 {
                    let q = 0.0123 + f64::from(j) * 0.0119;
                    let exact = list[0].projector_form(i, q);
                    let interpolated = table.at(0, i, q);
                    assert!(
                        (exact - interpolated).abs() < 1e-9 * scale,
                        "Z={z} channel {i} q={q}: {exact} vs {interpolated}"
                    );
                }
            }
        }
    }
}
