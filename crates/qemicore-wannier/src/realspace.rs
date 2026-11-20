//! Wannier functions on the real-space grid of the Born–von Kármán supercell.
//!
//! A mesh of `N₁ × N₂ × N₃` points makes the Bloch states periodic over a
//! supercell of that many cells, and a Wannier function
//! `w_n(r) = (1/N) Σ_k Σ_m V_mn(k) ψ_mk(r)` is a function on it. Every plane
//! wave `k + G` of every mesh point is a reciprocal vector of the supercell,
//! with integer components `m_i + N_i G_i` for mesh coordinates `m`, so the
//! whole sum is one inverse transform on the grid of `N_i n_i` points per
//! axis, `n` being the grid of one cell. The values are normalised so that
//! `Σ_j |w(r_j)|² ΔV = 1` with `ΔV` the volume per grid point.
//!
//! The transform exists only for axis lengths with no prime factor beyond 5,
//! which the cell grid always satisfies and the mesh must. It is done in two
//! passes of smaller transforms, bit for bit the single three-dimensional
//! one, so the grid may pass the 2^24 points of one transform: it is limited
//! to 2^30 points and, below that, by the memory budget (32 bytes per point
//! for each transform besides the fields themselves).

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{complex::Complex, fft::Direction};

use crate::{
    bloch::{Bloch, mesh_coordinates},
    linear::{CMatrix, invalid},
    supergrid::Grid,
};

pub use crate::supergrid::{BYTES_PER_POINT, MAX_POINTS};

/// A function on the supercell grid, third axis fastest.
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    /// Grid points along each supercell axis: mesh divisions times cell grid.
    pub dims: [usize; 3],
    /// Volume per grid point in Bohr³.
    pub volume_element: f64,
    /// Values, in Bohr^{-3/2} for a Wannier function.
    pub values: Vec<Complex>,
}

/// The supercell grid of a Bloch set and its transform.
pub(crate) fn supercell(bloch: &Bloch) -> Result<([usize; 3], Grid)> {
    let (mesh, grid) = (bloch.mesh(), bloch.grid());
    let dims: [usize; 3] = std::array::from_fn(|a| mesh[a] * grid[a]);
    Ok((dims, Grid::new(dims)?))
}

/// Signed frequency of grid index `index` on an axis of `n` points.
pub(crate) fn signed(index: usize, n: usize) -> i64 {
    let (index, n) = (
        i64::try_from(index).unwrap_or(0),
        i64::try_from(n).unwrap_or(1),
    );
    if 2 * index >= n { index - n } else { index }
}

/// Wannier function `n` of the gauge `gauge[k]` (all bands of the Bloch set
/// by Wannier functions) on the supercell grid.
///
/// # Errors
/// Refuses a gauge that does not match the Bloch set, an index beyond its
/// Wannier functions, a mesh whose supercell grid has no transform, and a
/// plane wave on or beyond the Nyquist planes of the cell grid; propagates
/// memory exhaustion and cancellation.
#[allow(clippy::needless_range_loop)] // The mesh index addresses the gauge, the modes and the coefficients.
pub fn wannier_function(ctx: &Ctx, bloch: &Bloch, gauge: &[CMatrix], n: usize) -> Result<Field> {
    ctx.check_cancelled()?;
    let points = bloch.kpoints();
    if gauge.len() != points
        || gauge
            .iter()
            .any(|v| v.rows() != bloch.bands() || v.cols() <= n)
    {
        return Err(invalid(
            "wannier.gauge",
            "the gauge needs one matrix per mesh point, with a row per band of the Bloch set and a column for the requested Wannier function",
        ));
    }
    let (dims, plan) = supercell(bloch)?;
    let mesh = bloch.mesh();
    let count = plan.point_count();
    ctx.memory()
        .check(count as u64 * (48 + crate::supergrid::BYTES_PER_POINT))?;
    let mut field = vec![[0.0, 0.0]; count];
    for k in 0..points {
        ctx.check_cancelled()?;
        let coordinates = mesh_coordinates(mesh, k);
        let v = &gauge[k];
        let active: Vec<(usize, Complex)> = (0..bloch.bands())
            .map(|band| (band, v.get(band, n)))
            .filter(|(_, z)| z.re != 0.0 || z.im != 0.0)
            .collect();
        for (g, mode) in bloch.modes(k).iter().enumerate() {
            let mut index = 0;
            for axis in 0..3 {
                let size = i64::try_from(dims[axis]).unwrap_or(i64::MAX);
                let frequency = i64::try_from(coordinates[axis]).unwrap_or(0)
                    + i64::try_from(mesh[axis]).unwrap_or(1) * i64::from(mode[axis]);
                if 2 * frequency.abs() >= size {
                    return Err(invalid(
                        "wannier.bloch",
                        "a plane wave lies on or beyond the Nyquist planes of the cell grid",
                    ));
                }
                index =
                    index * dims[axis] + usize::try_from(frequency.rem_euclid(size)).unwrap_or(0);
            }
            let mut total = Complex::ZERO;
            for &(band, weight) in &active {
                total += bloch.coefficients(k, band)[g] * weight;
            }
            field[index] = total.to_pair();
        }
    }
    let transformed = plan.transform(ctx, &field, Direction::Inverse)?;
    let volume = bloch.cell().volume();
    // The inverse transform divides by the point count; undo that, then
    // 1/(N √Ω) normalises the sum over mesh points.
    let scale = count as f64 / (points as f64 * volume.sqrt());
    let values = transformed
        .iter()
        .map(|z| Complex::from_pair(*z).scale(scale))
        .collect();
    Ok(Field {
        dims,
        volume_element: volume * points as f64 / count as f64,
        values,
    })
}

/// The largest `|Im w|/|Re w|` of a Wannier function after the global phase
/// that makes its largest-modulus value real and positive, over the grid
/// points with `|Re w|` at least a hundredth of that largest modulus.
#[must_use]
pub fn imaginary_ratio(field: &Field) -> f64 {
    let mut peak = Complex::ZERO;
    let mut largest = 0.0;
    for z in &field.values {
        let modulus = z.norm_sqr();
        if modulus > largest {
            largest = modulus;
            peak = *z;
        }
    }
    if largest == 0.0 {
        return 0.0;
    }
    let modulus = largest.sqrt();
    let phase = peak.conj().scale(1.0 / modulus);
    let mut ratio: f64 = 0.0;
    for z in &field.values {
        let turned = *z * phase;
        if turned.re.abs() >= 0.01 * modulus {
            ratio = ratio.max(turned.im.abs() / turned.re.abs());
        }
    }
    ratio
}
