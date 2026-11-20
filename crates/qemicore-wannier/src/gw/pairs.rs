//! Pair densities of the quasiparticle states with every band of the mesh,
//! the exchange self-energy they give, and the diagonal of the
//! exchange–correlation potential.
//!
//! # One transform per pair
//!
//! For a state `(n, k)` and a band `m` at mesh point `k'`, the product of the
//! periodic parts `p(r) = u*_{mk'}(r) u_{nk}(r)` is transformed once on the
//! ground state's grid, `p̃(K) = (1/N_r) Σ_j p(r_j) exp(−iK·r_j)`. Its
//! component `K` belongs to the true wavevector `k − k' + K`, taken at the
//! minimum image exactly as [`qemicore_pw::exchange`] takes it (the grid holds
//! every difference of two sphere vectors, so the image is unique). Two
//! things are read from the same transform:
//!
//! - **every component**, for the exchange self-energy;
//! - **the components on the dielectric sphere** of the mesh point
//!   `q = k − k'` (folded), for the correlation self-energy:
//!   `x_G = ⟨ψ_{mk'}|exp(−i(q+G)·r)|ψ_{nk}⟩ = p̃(G − G₀)` with the integer
//!   vector `G₀ = k − k' − q`. In the notation of [`crate::polarisation`]
//!   this is `M^{mn}_G(k', q)`, the matrix element the polarisation is built
//!   from (tested against [`crate::polarisation::matrix_elements`]).
//!
//! # The exchange self-energy
//!
//! With the occupied bands of the set (occupation one, the closed shell),
//!
//! ```text
//! Σ^x_{nk} = −(1/(N_k Ω)) Σ_{k'} Σ_m^{occ} Σ_K |p̃(K)|² v(|k − k' + K|) ,
//! ```
//!
//! which is `⟨ψ_nk|V_x|ψ_nk⟩` of [`qemicore_pw::exchange`] for the same
//! states and kernel (tested to rounding). Two kernels are evaluated from
//! the same pairs (see [`super::Singularity`]): the Spencer–Alavi truncated
//! kernel of the plane-wave hybrids, and the bare `4π/K²` with its `K = 0`
//! term replaced by the Madelung constant `ξ` of the Born–von Kármán
//! supercell, `−ξ Σ_m^{occ} |p̃_m(0)|²` at `k' = k`, the convention of
//! [`crate::interactions`].

use qemicore_common::{Result, ctx::Ctx};
use qemicore_pw::{
    basis::{Cell, DenseGrid},
    exchange::Kernel,
};
use qemicore_tensor::{complex::Complex, fft::Direction};
use rayon::prelude::*;

use crate::{
    bloch::{Bloch, mesh_coordinates},
    linear::{dot3, invalid},
};

/// The periodic parts `u_{mk}(r)` of the lowest `bands` bands at every mesh
/// point on `grid`, `[k][band][point]`.
pub(crate) fn periodic_parts(
    ctx: &Ctx,
    grid: &DenseGrid,
    bloch: &Bloch,
    bands: usize,
) -> Result<Vec<Vec<Vec<Complex>>>> {
    let bytes = (bloch.kpoints() * bands * grid.len()) as u64 * 16;
    ctx.memory().check(bytes)?;
    let scale = grid.len() as f64;
    (0..bloch.kpoints())
        .into_par_iter()
        .map(|k| {
            (0..bands)
                .map(|band| {
                    ctx.check_cancelled()?;
                    let mut field = vec![[0.0, 0.0]; grid.len()];
                    for (mode, c) in bloch.modes(k).iter().zip(bloch.coefficients(k, band)) {
                        field[grid.index_of(*mode)] = c.to_pair();
                    }
                    Ok(grid
                        .transform(ctx, &field, Direction::Inverse)?
                        .into_iter()
                        .map(|z| Complex::from_pair(z).scale(scale))
                        .collect())
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect()
}

/// `|k − k' + K|²` at the minimum image `K + N m`, `m ∈ {−1, 0, 1}³`, for
/// every grid point, with `d = k − k'` in reciprocal fractional coordinates.
fn squares(grid: &DenseGrid, cell: &Cell, d: [f64; 3]) -> Vec<f64> {
    let dims = grid.dims().map(|n| n as f64);
    grid.frequency()
        .iter()
        .map(|n| {
            let mut best = f64::INFINITY;
            for m0 in -1..=1 {
                for m1 in -1..=1 {
                    for m2 in -1..=1 {
                        let m = [f64::from(m0), f64::from(m1), f64::from(m2)];
                        let shifted: [f64; 3] =
                            std::array::from_fn(|a| f64::from(n[a]) + dims[a] * m[a] + d[a]);
                        let g = cell.reciprocal(shifted);
                        best = best.min(dot3(g, g));
                    }
                }
            }
            best
        })
        .collect()
}

/// The pair densities of one quasiparticle state with every band of the
/// mesh, on the dielectric spheres, and its exchange self-energy.
#[derive(Debug, Clone)]
pub(crate) struct StatePairs {
    /// `x[k'][m][G]` on the sphere of the mesh point `q = k − k'`, in the
    /// order of [`crate::polarisation::sphere`].
    pub(crate) elements: Vec<Vec<Vec<Complex>>>,
    /// `q` of every `k'`.
    pub(crate) transfer: Vec<usize>,
    /// `Σ^x` with the Spencer–Alavi kernel, Hartree.
    pub(crate) exchange_truncated: f64,
    /// `Σ^x` with the bare kernel and the Madelung `K = 0` term, Hartree.
    pub(crate) exchange_madelung: f64,
}

/// What [`state_pairs`] needs besides the state.
pub(crate) struct PairSetup<'a> {
    pub(crate) grid: &'a DenseGrid,
    pub(crate) cell: &'a Cell,
    pub(crate) bloch: &'a Bloch,
    pub(crate) parts: &'a [Vec<Vec<Complex>>],
    /// Bands whose pairs are kept (the polarisation's).
    pub(crate) bands: usize,
    /// Doubly occupied bands, the lowest.
    pub(crate) occupied: usize,
    /// Integer vectors of the dielectric sphere of every mesh point.
    pub(crate) spheres: &'a [Vec<[i32; 3]>],
    pub(crate) truncated: Kernel,
    /// `ξ` of the supercell, Hartree.
    pub(crate) madelung: f64,
}

/// The pair densities and exchange of state `(band, k)`. Mesh points are
/// processed in parallel and summed serially in mesh order.
pub(crate) fn state_pairs(
    ctx: &Ctx,
    setup: &PairSetup<'_>,
    k: usize,
    band: usize,
) -> Result<StatePairs> {
    let bloch = setup.bloch;
    let grid = setup.grid;
    let mesh = bloch.mesh();
    let count = bloch.kpoints();
    let volume = setup.cell.volume();
    let n_r = grid.len() as f64;
    let target = &setup.parts[k][band];
    let here = mesh_coordinates(mesh, k);
    let k_frac = bloch.kpoint(k);
    let four_pi = 4.0 * std::f64::consts::PI;
    #[allow(clippy::type_complexity)] // One record per mesh point, folded below.
    let records: Vec<(usize, Vec<Vec<Complex>>, f64, f64, f64)> = (0..count)
        .into_par_iter()
        .map(|other| {
            ctx.check_cancelled()?;
            let there = mesh_coordinates(mesh, other);
            // q = k − k' folded onto the mesh, and G₀ = k − k' − q.
            let mut q_coordinates = [0_usize; 3];
            let mut shift = [0_i32; 3];
            for a in 0..3 {
                let size = i64::try_from(mesh[a]).unwrap_or(1);
                let difference =
                    i64::try_from(here[a]).unwrap_or(0) - i64::try_from(there[a]).unwrap_or(0);
                let folded = difference.rem_euclid(size);
                q_coordinates[a] = usize::try_from(folded).unwrap_or(0);
                shift[a] = i32::try_from((difference - folded) / size).unwrap_or(0);
            }
            let q = (q_coordinates[0] * mesh[1] + q_coordinates[1]) * mesh[2] + q_coordinates[2];
            let other_frac = bloch.kpoint(other);
            let d: [f64; 3] = std::array::from_fn(|a| k_frac[a] - other_frac[a]);
            let lengths = squares(grid, setup.cell, d);
            let sphere = &setup.spheres[q];
            let mut elements = Vec::with_capacity(setup.bands);
            let (mut truncated, mut bare, mut zero) = (0.0, 0.0, 0.0);
            let mut product = vec![[0.0, 0.0]; grid.len()];
            for m in 0..setup.bands {
                for ((slot, a), b) in product.iter_mut().zip(&setup.parts[other][m]).zip(target) {
                    *slot = (a.conj() * *b).to_pair();
                }
                let transformed = grid.transform(ctx, &product, Direction::Forward)?;
                let element: Vec<Complex> = sphere
                    .iter()
                    .map(|g| {
                        let n = [g[0] - shift[0], g[1] - shift[1], g[2] - shift[2]];
                        Complex::from_pair(transformed[grid.index_of(n)]).scale(1.0 / n_r)
                    })
                    .collect();
                elements.push(element);
                if m < setup.occupied {
                    let mut sum_truncated = 0.0;
                    let mut sum_bare = 0.0;
                    for (z, &square) in transformed.iter().zip(&lengths) {
                        let weight = (z[0] * z[0] + z[1] * z[1]) / (n_r * n_r);
                        sum_truncated += weight * setup.truncated.value(square);
                        if square > 0.0 {
                            sum_bare += weight * four_pi / square;
                        } else {
                            zero += weight;
                        }
                    }
                    truncated += sum_truncated;
                    bare += sum_bare;
                }
            }
            Ok((q, elements, truncated, bare, zero))
        })
        .collect::<Result<_>>()?;
    let prefactor = -1.0 / (count as f64 * volume);
    let (mut truncated, mut bare, mut zero) = (0.0, 0.0, 0.0);
    let mut transfer = Vec::with_capacity(count);
    let mut elements = Vec::with_capacity(count);
    for (q, element, t, b, z) in records {
        transfer.push(q);
        elements.push(element);
        truncated += t;
        bare += b;
        zero += z;
    }
    Ok(StatePairs {
        elements,
        transfer,
        exchange_truncated: prefactor * truncated,
        exchange_madelung: prefactor * bare - setup.madelung * zero,
    })
}

/// `⟨ψ_{nk}|v_xc|ψ_{nk}⟩ = (1/N_r) Σ_j |u_{nk}(r_j)|² v_xc(r_j)` in Hartree.
///
/// # Errors
/// Refuses a potential of the wrong length.
pub(crate) fn potential_diagonal(part: &[Complex], potential: &[f64]) -> Result<f64> {
    if part.len() != potential.len() {
        return Err(invalid(
            "wannier.gw.potential",
            "the exchange–correlation potential needs one value per grid point",
        ));
    }
    let mut total = 0.0;
    for (u, v) in part.iter().zip(potential) {
        total += u.norm_sqr() * v;
    }
    Ok(total / part.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::units::Length;
    use qemicore_pbc::Lattice;

    /// Random orthonormal states on a 2 × 2 × 1 mesh of an orthorhombic
    /// cell, every state over the plane waves `|n_a| ≤ 1`.
    fn model(ctx: &Ctx, grid: &DenseGrid, lattice: Lattice) -> Bloch {
        let mesh = [2, 2, 1];
        let mut modes = Vec::new();
        for a in -1..=1 {
            for b in -1..=1 {
                for c in -1..=1 {
                    modes.push([a, b, c]);
                }
            }
        }
        let mut seed: u64 = 0x5eed;
        let mut next = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((seed >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5
        };
        let bands = 4;
        let mut coefficients = Vec::new();
        for _ in 0..4 {
            let mut states: Vec<Vec<Complex>> = Vec::new();
            for _ in 0..bands {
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
        let energies: Vec<Vec<f64>> = (0..4).map(|_| vec![-0.5, -0.4, 0.3, 0.6]).collect();
        let occupations: Vec<Vec<f64>> = (0..4).map(|_| vec![1.0, 1.0, 0.0, 0.0]).collect();
        Bloch::new(
            ctx,
            lattice,
            mesh,
            grid.dims(),
            energies,
            occupations,
            vec![modes; 4],
            coefficients,
        )
        .unwrap()
    }

    #[test]
    fn pair_densities_are_the_polarisation_matrix_elements() {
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
        let parts = periodic_parts(&ctx, &grid, &bloch, 4).unwrap();
        let spheres: Vec<Vec<[i32; 3]>> = (0..4)
            .map(|q| crate::polarisation::sphere(&bloch, q, 1.5).unwrap().vectors)
            .collect();
        let setup = PairSetup {
            grid: &grid,
            cell: &cell,
            bloch: &bloch,
            parts: &parts,
            bands: 4,
            occupied: 2,
            spheres: &spheres,
            truncated: Kernel::spencer_alavi(&cell, 4).unwrap(),
            madelung: 0.0,
        };
        let mut worst: f64 = 0.0;
        for k in 0..4 {
            for n in [1, 2] {
                let pairs = state_pairs(&ctx, &setup, k, n).unwrap();
                for other in 0..4 {
                    let q = pairs.transfer[other];
                    for m in 0..4 {
                        // x_G = M^{mn}_G(k', q), the band n at k' + q = k.
                        let expected = crate::polarisation::matrix_elements(
                            &ctx,
                            &bloch,
                            (other, m),
                            (q, n),
                            &spheres[q],
                        )
                        .unwrap();
                        for (a, b) in pairs.elements[other][m].iter().zip(&expected) {
                            worst = worst.max((*a - *b).abs());
                        }
                    }
                }
            }
        }
        assert!(worst < 1e-14, "{worst:e}");
    }
}
