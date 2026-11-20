//! The pair vectors of the transition window and the two blocks of the
//! Bethe–Salpeter Hamiltonian built from them.
//!
//! # Pair vectors
//!
//! For a state `(n, k)` and a band `m` at mesh point `k'` of the window, on
//! the kernel sphere of `q = k − k'` (folded) — the vectors `gw/pairs.rs`
//! reads off the transform of `u*_{mk'} u_{nk}`, here summed over plane-wave
//! coefficients, which is cheaper on these small spheres:
//!
//! ```text
//! x[k][n][k'][m]_G = ⟨ψ_{mk'}| exp(−i(q+G)·r) |ψ_{nk}⟩ ,
//! ```
//!
//! which is `M^{mn}_G(k', q)` of [`crate::polarisation`]. Every block of the
//! Hamiltonian is a contraction of two such vectors (see the parent module).
//!
//! # Determinism
//!
//! Pair vectors are computed in parallel into indexed records; every entry
//! of the Hamiltonian is a serial fold over plane waves in sphere order, and
//! the rows are computed in parallel into indexed records.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_pw::basis::DenseGrid;
use qemicore_tensor::complex::Complex;
use rayon::prelude::*;

use crate::{
    bloch::{Bloch, mesh_coordinates},
    gw::screened::Correlation,
    polarisation::Sphere,
};

/// The mesh point `q = k − k'` folded onto the mesh, and the integer vector
/// `G₀ = k − k' − q` in mesh units.
pub(super) fn fold(mesh: [usize; 3], k: usize, other: usize) -> (usize, [i32; 3]) {
    let here = mesh_coordinates(mesh, k);
    let there = mesh_coordinates(mesh, other);
    let mut coordinates = [0_usize; 3];
    let mut shift = [0_i32; 3];
    for a in 0..3 {
        let size = i64::try_from(mesh[a]).unwrap_or(1);
        let difference = i64::try_from(here[a]).unwrap_or(0) - i64::try_from(there[a]).unwrap_or(0);
        let folded = difference.rem_euclid(size);
        coordinates[a] = usize::try_from(folded).unwrap_or(0);
        shift[a] = i32::try_from((difference - folded) / size).unwrap_or(0);
    }
    (
        (coordinates[0] * mesh[1] + coordinates[1]) * mesh[2] + coordinates[2],
        shift,
    )
}

/// The pair vectors of every state of the window with every band of the
/// window at every mesh point.
pub(super) struct Pairs {
    /// Bands of the window.
    pub(super) window: usize,
    /// Mesh points.
    pub(super) count: usize,
    /// `q` of `(k, k')` at `k · count + k'`.
    pub(super) transfer: Vec<usize>,
    /// The vectors at `((k · window + n) · count + k') · window + m`, with
    /// `n` and `m` counted from the first band of the window.
    vectors: Vec<Vec<Complex>>,
}

impl Pairs {
    /// `x[k][n][k'][m]` on the kernel sphere of `q = k − k'`, window-local
    /// band indices.
    pub(super) fn get(&self, k: usize, n: usize, other: usize, m: usize) -> &[Complex] {
        &self.vectors[((k * self.window + n) * self.count + other) * self.window + m]
    }

    /// `q` of `(k, k')`.
    pub(super) fn transfer(&self, k: usize, other: usize) -> usize {
        self.transfer[k * self.count + other]
    }
}

/// Marks a grid slot that holds no plane wave of a mesh point.
const NO_MODE: u32 = u32::MAX;

/// The pair vectors of the bands `first..end` of `bloch` on the kernel
/// spheres `spheres` (one per mesh point), by sums over plane-wave
/// coefficients, `x_G = Σ_{G₁} c_{mk'}(G₁)* c_{nk}(G₁ + G − G₀)`: exact on
/// any grid that holds every `G₁ + G − G₀` without wrapping onto another
/// plane wave of the state, which the ground state's density grid (four
/// times the cutoff) does for a kernel cutoff at most the wavefunction
/// cutoff. Each pair of mesh points builds its gather table once.
pub(super) fn pairs(
    ctx: &Ctx,
    grid: &DenseGrid,
    bloch: &Bloch,
    (first, end): (usize, usize),
    spheres: &[Sphere],
) -> Result<Pairs> {
    let count = bloch.kpoints();
    let mesh = bloch.mesh();
    let window = end - first;
    let largest = spheres.iter().map(|s| s.vectors.len()).max().unwrap_or(0);
    ctx.memory()
        .check((count * count * window * window * largest) as u64 * 16)?;
    // Slot of every grid point in the coefficients of each mesh point.
    let lookup: Vec<Vec<u32>> = (0..count)
        .map(|k| {
            let mut table = vec![NO_MODE; grid.len()];
            for (slot, mode) in bloch.modes(k).iter().enumerate() {
                table[grid.index_of(*mode)] = u32::try_from(slot).unwrap_or(NO_MODE);
            }
            table
        })
        .collect();
    // One record per (k, k'): the vectors of every (n, m), n major.
    let records: Vec<Vec<Vec<Complex>>> = (0..count * count)
        .into_par_iter()
        .map(|index| {
            ctx.check_cancelled()?;
            let (k, other) = (index / count, index % count);
            let (q, shift) = fold(mesh, k, other);
            let sphere = &spheres[q];
            let modes = bloch.modes(other);
            // gather[g · N_pw + i]: the slot at k of G₁ + G − G₀, G₁ the
            // i-th plane wave of k'.
            let mut gather = Vec::with_capacity(sphere.vectors.len() * modes.len());
            for g in &sphere.vectors {
                for mode in modes {
                    let n = std::array::from_fn(|a| mode[a] + g[a] - shift[a]);
                    gather.push(lookup[k][grid.index_of(n)]);
                }
            }
            let mut out = Vec::with_capacity(window * window);
            for n in first..end {
                let right = bloch.coefficients(k, n);
                for m in first..end {
                    let left = bloch.coefficients(other, m);
                    out.push(
                        gather
                            .chunks(modes.len())
                            .map(|row| {
                                let mut total = Complex::ZERO;
                                for (a, &slot) in left.iter().zip(row) {
                                    if slot != NO_MODE {
                                        total += a.conj() * right[slot as usize];
                                    }
                                }
                                total
                            })
                            .collect(),
                    );
                }
            }
            Ok(out)
        })
        .collect::<Result<_>>()?;
    // From [k][k'][n][m] to [k][n][k'][m].
    let mut slots: Vec<Option<Vec<Complex>>> = records.into_iter().flatten().map(Some).collect();
    let mut vectors = Vec::with_capacity(slots.len());
    for k in 0..count {
        for n in 0..window {
            for other in 0..count {
                for m in 0..window {
                    let source = ((k * count + other) * window + n) * window + m;
                    vectors.push(slots[source].take().unwrap_or_default());
                }
            }
        }
    }
    let transfer = (0..count * count)
        .map(|index| fold(mesh, index / count, index % count).0)
        .collect();
    Ok(Pairs {
        window,
        count,
        transfer,
        vectors,
    })
}

/// What the Hamiltonian is built from besides the pair vectors.
pub(super) struct Setup<'a> {
    pub(super) pairs: &'a Pairs,
    pub(super) spheres: &'a [Sphere],
    /// `W^c` on the dielectric spheres; `None` without a direct term.
    pub(super) correlation: Option<&'a Correlation>,
    /// `ξ_ε`: the whole `q = 0` head of `W`, Hartree.
    pub(super) head: f64,
    /// `N_k Ω`, Bohr³.
    pub(super) supercell_volume: f64,
    /// The prefactor of the exchange term: two for singlets, zero without it.
    pub(super) exchange: f64,
    /// Whether the direct term enters.
    pub(super) direct: bool,
    /// Valence and conduction bands of the window.
    pub(super) valence: usize,
    pub(super) conduction: usize,
    /// `E_c − E_v` of every transition, in transition order.
    pub(super) gaps: &'a [f64],
    /// Whether the coupling block is built.
    pub(super) coupling: bool,
}

/// `Σ_G conj(a_G) b_G` over the leading `min` components.
fn dot(a: &[Complex], b: &[Complex]) -> Complex {
    let mut total = Complex::ZERO;
    for (x, y) in a.iter().zip(b) {
        total += x.conj() * *y;
    }
    total
}

/// `(1/Ω_sc)(v b + W^c b)` on the kernel sphere of `q`: the bare kernel
/// `4π/|q+G|²` on every component but `q + G = 0`, the correlation on the
/// leading dielectric block. The `q + G = 0` term is the head, added by the
/// caller.
fn screened_image(setup: &Setup<'_>, q: usize, b: &[Complex]) -> Vec<Complex> {
    let squares = &setup.spheres[q].squares;
    let four_pi = 4.0 * std::f64::consts::PI;
    let mut out: Vec<Complex> = b
        .iter()
        .zip(squares)
        .map(|(z, &square)| {
            if square > 0.0 {
                z.scale(four_pi / square)
            } else {
                Complex::ZERO
            }
        })
        .collect();
    if let Some(correlation) = setup.correlation {
        let (size, values) = &correlation.matrices[q];
        let size = *size;
        for (row, slot) in out.iter_mut().enumerate().take(size) {
            let mut total = Complex::ZERO;
            for column in 0..size {
                total += values[row * size + column] * b[column];
            }
            *slot += total;
        }
    }
    let scale = 1.0 / setup.supercell_volume;
    out.into_iter().map(|z| z.scale(scale)).collect()
}

/// The resonant block `A` and the coupling block `B` (empty unless
/// requested), each as rows of `N` entries in transition order
/// `t = (k · N_v + v) · N_c + c`.
#[allow(clippy::type_complexity)] // Two dense blocks as rows.
pub(super) fn blocks(
    ctx: &Ctx,
    setup: &Setup<'_>,
) -> Result<(Vec<Vec<Complex>>, Vec<Vec<Complex>>)> {
    let pairs = setup.pairs;
    let count = pairs.count;
    let (nv, nc) = (setup.valence, setup.conduction);
    let size = count * nv * nc;
    let factor = if setup.coupling { 2 } else { 1 };
    ctx.memory().check((factor * size * size) as u64 * 16)?;
    let four_pi = 4.0 * std::f64::consts::PI;
    // The exchange vectors e_t = (p/Ω_sc)^{1/2} v_G^{1/2} ρ_t at q = 0 with
    // ρ_t = x[k][c][k][v], and f_t from x[k][v][k][c] for the coupling block.
    let zero_squares = &setup.spheres[0].squares;
    let weight: Vec<f64> = zero_squares
        .iter()
        .map(|&square| {
            if square > 0.0 {
                (setup.exchange * four_pi / (square * setup.supercell_volume)).sqrt()
            } else {
                0.0
            }
        })
        .collect();
    let scaled = |x: &[Complex]| -> Vec<Complex> {
        x.iter().zip(&weight).map(|(z, &w)| z.scale(w)).collect()
    };
    let transitions: Vec<(usize, usize, usize)> = (0..size)
        .map(|t| (t / (nv * nc), (t / nc) % nv, nv + t % nc))
        .collect();
    let exchange_resonant: Vec<Vec<Complex>> = transitions
        .iter()
        .map(|&(k, v, c)| scaled(pairs.get(k, c, k, v)))
        .collect();
    let exchange_coupling: Vec<Vec<Complex>> = if setup.coupling {
        transitions
            .iter()
            .map(|&(k, v, c)| scaled(pairs.get(k, v, k, c)))
            .collect()
    } else {
        Vec::new()
    };
    // Screened images of the valence-side vectors x[k][v][k'][m] for every
    // band m of the window, by (k, v), then (k', m).
    let images: Vec<Vec<Vec<Complex>>> = if setup.direct {
        (0..count * nv)
            .into_par_iter()
            .map(|index| {
                let (k, v) = (index / nv, index % nv);
                (0..count * pairs.window)
                    .map(|inner| {
                        let (other, m) = (inner / pairs.window, inner % pairs.window);
                        screened_image(setup, pairs.transfer(k, other), pairs.get(k, v, other, m))
                    })
                    .collect()
            })
            .collect()
    } else {
        Vec::new()
    };
    let image = |k: usize, v: usize, other: usize, m: usize| -> &[Complex] {
        &images[k * nv + v][other * pairs.window + m]
    };
    let rows: Vec<(Vec<Complex>, Vec<Complex>)> = transitions
        .par_iter()
        .enumerate()
        .map(|(t, &(k, v, c))| {
            ctx.check_cancelled()?;
            let mut resonant = Vec::with_capacity(size);
            let mut coupling = Vec::with_capacity(if setup.coupling { size } else { 0 });
            for (u, &(other, w, d)) in transitions.iter().enumerate() {
                let q = pairs.transfer(k, other);
                let mut a = dot(&exchange_resonant[t], &exchange_resonant[u]);
                if t == u {
                    a += Complex::real(setup.gaps[t]);
                }
                if setup.direct {
                    let left = pairs.get(k, c, other, d);
                    let right = pairs.get(k, v, other, w);
                    let mut direct = dot(left, image(k, v, other, w));
                    if q == 0 {
                        direct += (left[0].conj() * right[0]).scale(setup.head);
                    }
                    a = a - direct;
                }
                resonant.push(a);
                if setup.coupling {
                    let mut b = dot(&exchange_resonant[t], &exchange_coupling[u]);
                    if setup.direct {
                        let left = pairs.get(k, c, other, w);
                        let right = pairs.get(k, v, other, d);
                        let mut direct = dot(left, image(k, v, other, d));
                        if q == 0 {
                            direct += (left[0].conj() * right[0]).scale(setup.head);
                        }
                        b = b - direct;
                    }
                    coupling.push(b);
                }
            }
            Ok((resonant, coupling))
        })
        .collect::<Result<_>>()?;
    Ok(rows.into_iter().unzip())
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::units::Length;
    use qemicore_pbc::Lattice;
    use qemicore_pw::basis::Cell;

    /// Random orthonormal states on a 2 × 2 × 1 mesh of an orthorhombic
    /// cell, every state over the plane waves `|n_a| ≤ 1`.
    fn model(ctx: &Ctx, grid: &DenseGrid, lattice: Lattice) -> Bloch {
        let mut modes = Vec::new();
        for a in -1..=1 {
            for b in -1..=1 {
                for c in -1..=1 {
                    modes.push([a, b, c]);
                }
            }
        }
        let mut seed: u64 = 0xb5e;
        let mut next = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((seed >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5
        };
        let mut coefficients = Vec::new();
        for _ in 0..4 {
            let mut states: Vec<Vec<Complex>> = Vec::new();
            for _ in 0..4 {
                let mut v: Vec<Complex> =
                    modes.iter().map(|_| Complex::new(next(), next())).collect();
                for u in &states {
                    let mut overlap = Complex::ZERO;
                    for (a, b) in u.iter().zip(&v) {
                        overlap += a.conj() * *b;
                    }
                    for (x, a) in v.iter_mut().zip(u) {
                        *x = *x - *a * overlap;
                    }
                }
                let norm: f64 = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
                states.push(v.into_iter().map(|z| z.scale(1.0 / norm)).collect());
            }
            coefficients.push(states);
        }
        Bloch::new(
            ctx,
            lattice,
            [2, 2, 1],
            grid.dims(),
            (0..4).map(|_| vec![-0.5, -0.4, 0.3, 0.6]).collect(),
            (0..4).map(|_| vec![1.0, 1.0, 0.0, 0.0]).collect(),
            vec![modes; 4],
            coefficients,
        )
        .unwrap()
    }

    #[test]
    fn pair_vectors_are_the_polarisation_matrix_elements() {
        let ctx = Ctx::new();
        let lattice = Lattice::new([
            [Length::bohr(5.0), Length::bohr(0.0), Length::bohr(0.0)],
            [Length::bohr(0.0), Length::bohr(5.5), Length::bohr(0.0)],
            [Length::bohr(0.0), Length::bohr(0.0), Length::bohr(6.0)],
        ])
        .unwrap();
        let cell = Cell::new(lattice);
        let grid = DenseGrid::new(&ctx, &cell, &cell, 3.0).unwrap();
        let bloch = model(&ctx, &grid, lattice);
        let spheres: Vec<Sphere> = (0..4)
            .map(|q| crate::polarisation::sphere(&bloch, q, 1.5).unwrap())
            .collect();
        let pairs = pairs(&ctx, &grid, &bloch, (1, 4), &spheres).unwrap();
        let mut worst: f64 = 0.0;
        for k in 0..4 {
            for other in 0..4 {
                let q = pairs.transfer(k, other);
                for n in 0..3 {
                    for m in 0..3 {
                        // x[k][n][k'][m] = M^{mn}_G(k', q), k' + q = k.
                        let expected = crate::polarisation::matrix_elements(
                            &ctx,
                            &bloch,
                            (other, 1 + m),
                            (q, 1 + n),
                            &spheres[q].vectors,
                        )
                        .unwrap();
                        for (a, b) in pairs.get(k, n, other, m).iter().zip(&expected) {
                            worst = worst.max((*a - *b).abs());
                        }
                    }
                }
            }
        }
        assert!(worst < 1e-14, "{worst:e}");
    }
}
