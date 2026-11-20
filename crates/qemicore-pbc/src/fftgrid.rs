//! Native cutoff-based FFT box planning and access to native transforms.
//!
//! For `G = sum_i n_i b_i` and `|G|²/2 <= E` (Hartree), duality implies
//! `|n_i| <= |a_i| sqrt(2E)/(2π)`, also for skew cells. We conservatively ceil
//! these bounds and choose the smallest 2/3/5-smooth dimensions strictly larger
//! than twice each bound, so opposite cutoff modes never share a Nyquist slot.
//! See <https://docs.abinit.org/theory/wavefunctions/> for FFT-box conventions.
//! The caller supplies the cutoff of the field being sampled: a wavefunction
//! product generally needs a larger cutoff than either wavefunction alone.

use crate::{Lattice, crystal::admit, lattice::invalid};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    hash::{ContentHash, content_hash},
    units::Energy,
};
use serde::Serialize;

const SCHEMA: &str = "fftgrid/0.1";
const MAX_AXIS: u32 = 1_000_000;

/// Immutable FFT-grid geometry. Does not allocate field arrays or certify a
/// physical observable's cutoff convergence. All three cell directions are
/// sampled; this is a periodic Fourier box even when used around a slab or wire.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid {
    lattice: Lattice,
    cutoff: Energy,
    bounds: [u32; 3],
    dimensions: [u32; 3],
    len: usize,
}

#[derive(Serialize)]
struct Document {
    schema: &'static str,
    vectors_bohr: [[f64; 3]; 3],
    cutoff_hartree: f64,
    integer_bounds: [u32; 3],
    dimensions: [u32; 3],
    point_count: usize,
    layout: &'static str,
}

impl Grid {
    /// Native transform plan for this grid's complete box. Planning allocates no
    /// fields; execution is available through the returned plan's `transform`
    /// or derivative-carrying `transform_scalar`. Scalar-sized retained/scratch
    /// quotes come from `work_plan_for`; this grid's f64 storage quote is not a
    /// dual-field allocation allowance. Derivatives hold the discrete box fixed.
    /// Its complex-pair arrays use exactly this grid's fractional/frequency
    /// layout. No cutoff filtering, volume normalization or field units are
    /// implicit. Cell/cutoff identity remains [`Self::content_hash`]; transform
    /// conventions are identified by [`qemicore_tensor::fft::ALGORITHM`].
    ///
    /// # Errors
    /// Refuses grids beyond the native transform's 2^24-point work ceiling.
    ///
    /// ```
    /// use qemicore_common::{ctx::Ctx, units::{Energy, Length}};
    /// use qemicore_pbc::{Lattice, fftgrid::Grid};
    /// use qemicore_tensor::fft::Direction;
    /// # fn main() -> qemicore_common::Result<()> {
    /// let ctx = Ctx::new();
    /// let cell = Lattice::new([[5.,0.,0.], [0.,5.,0.], [0.,0.,5.]]
    ///     .map(|v| v.map(Length::bohr)))?;
    /// let grid = Grid::from_cutoff(&ctx, cell, Energy::hartree(2.))?;
    /// let plan = grid.fft_plan()?;
    /// let input = vec![[1., 0.]; grid.point_count()];
    /// let fourier = plan.transform(&ctx, &input, Direction::Forward)?;
    /// let restored = plan.transform(&ctx, fourier.values(), Direction::Inverse)?;
    /// assert!(restored.values().iter().all(|z| (z[0] - 1.).abs() < 1e-12));
    /// # Ok(())
    /// # }
    /// ```
    pub fn fft_plan(&self) -> Result<qemicore_tensor::fft::Plan> {
        qemicore_tensor::fft::Plan::new(self.dimensions.map(|n| n as usize))
    }

    /// Plan a box containing every reciprocal lattice mode through the supplied
    /// nonnegative kinetic-energy cutoff. Zero gives the constant-only grid.
    /// Work/storage of this planner are bounded independently of the grid size.
    ///
    /// # Errors
    /// Refuses nonfinite/negative cutoffs, dimensions beyond 1,000,000 or counts
    /// that cannot fit the platform. Propagates cancellation. Planning alone
    /// does not reserve field-array memory; use [`Self::complex_storage_bytes`]
    /// for admission before allocating those arrays.
    ///
    /// ```
    /// use qemicore_common::{ctx::Ctx, units::{Energy, Length}};
    /// use qemicore_pbc::{Lattice, fftgrid::Grid};
    /// # fn main() -> qemicore_common::Result<()> {
    /// let cell = Lattice::new([[5.,0.,0.], [0.,5.,0.], [0.,0.,5.]]
    ///     .map(|v| v.map(Length::bohr)))?;
    /// let grid = Grid::from_cutoff(&Ctx::new(), cell, Energy::hartree(10.))?;
    /// assert_eq!(grid.dimensions(), [9; 3]);
    /// assert_eq!(grid.complex_storage_bytes(2)?, 9 * 9 * 9 * 32);
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_cutoff(ctx: &Ctx, lattice: Lattice, cutoff: Energy) -> Result<Self> {
        ctx.check_cancelled()?;
        let e = cutoff.as_hartree();
        if !e.is_finite() || e < 0.0 {
            return Err(invalid(
                "fftgrid.cutoff",
                "expected finite nonnegative energy",
            ));
        }
        // sqrt(E)*sqrt(2) avoids overflowing 2E for a finite caller input.
        let radius = e.sqrt() * std::f64::consts::SQRT_2;
        let mut bounds = [0; 3];
        let mut dimensions = [0; 3];
        for (i, v) in lattice.vectors_bohr().iter().enumerate() {
            let length = v.iter().fold(0.0_f64, |n, x| n.hypot(*x));
            let bound = (length * radius / std::f64::consts::TAU).ceil();
            if !bound.is_finite() || bound > f64::from((MAX_AXIS - 1) / 2) {
                return Err(unsupported(
                    "cutoff requires more than 1000000 points on an axis",
                ));
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            // Finite nonnegative integer bounded by (MAX_AXIS-1)/2.
            {
                bounds[i] = bound as u32;
            }
            dimensions[i] = smooth_dimension(ctx, 2 * bounds[i] + 1)?;
        }
        let len = dimensions
            .iter()
            .try_fold(1_usize, |n, &d| n.checked_mul(d as usize))
            .ok_or_else(|| unsupported("point count does not fit this platform"))?;
        Ok(Self {
            lattice,
            cutoff: Energy::hartree(if e == 0.0 { 0.0 } else { e }),
            bounds,
            dimensions,
            len,
        })
    }

    /// Ordered sample counts along the three direct cell vectors.
    #[must_use]
    pub fn dimensions(&self) -> [u32; 3] {
        self.dimensions
    }

    /// Conservative bounds on absolute reciprocal integer coordinates.
    #[must_use]
    pub fn integer_bounds(&self) -> [u32; 3] {
        self.bounds
    }

    /// Number of points in the complete rectangular grid, not in the G sphere.
    #[must_use]
    pub fn point_count(&self) -> usize {
        self.len
    }

    /// Cutoff of the represented field, not implicitly multiplied for density.
    #[must_use]
    pub fn cutoff(&self) -> Energy {
        self.cutoff
    }

    /// Bytes for `arrays` full complex-f64 fields, excluding FFT engine scratch.
    /// This estimate does not allocate or reserve memory.
    ///
    /// # Errors
    /// Refuses byte-count overflow. Zero arrays requires zero bytes.
    pub fn complex_storage_bytes(&self, arrays: u64) -> Result<u64> {
        (self.len as u64)
            .checked_mul(arrays)
            .and_then(|n| n.checked_mul(16))
            .ok_or_else(|| unsupported("complex field storage byte count overflow"))
    }

    /// Real-space fractional point, ordered with the third axis fastest.
    ///
    /// # Errors
    /// Refuses an out-of-range flat index.
    pub fn fractional(&self, index: usize) -> Result<[f64; 3]> {
        let address = self.address(index)?;
        Ok(std::array::from_fn(|i| {
            f64::from(address[i]) / f64::from(self.dimensions[i])
        }))
    }

    /// Signed reciprocal integer coordinates at an FFT-array index. Odd axes:
    /// `0..N/2, -N/2..-1`; even axes assign Nyquist to `-N/2`, never `+N/2`.
    ///
    /// # Errors
    /// Refuses an out-of-range flat index.
    pub fn frequency(&self, index: usize) -> Result<[i64; 3]> {
        let address = self.address(index)?;
        Ok(std::array::from_fn(|i| {
            let j = i64::from(address[i]);
            let n = i64::from(self.dimensions[i]);
            if j <= (n - 1) / 2 { j } else { j - n }
        }))
    }

    /// Map a canonical signed frequency back to the FFT array. Aliased indices
    /// (including positive even-axis Nyquist) are refused, not silently wrapped.
    ///
    /// # Errors
    /// Refuses any frequency outside `[-N/2, (N-1)/2]`.
    pub fn index_of(&self, frequency: [i64; 3]) -> Result<usize> {
        let mut index = 0;
        for (i, &f) in frequency.iter().enumerate() {
            let n = i64::from(self.dimensions[i]);
            if f < -(n / 2) || f > (n - 1) / 2 {
                return Err(invalid(
                    "fftgrid.frequency",
                    "frequency is outside the canonical FFT box",
                ));
            }
            let j = usize::try_from(f.rem_euclid(n))
                .map_err(|_| unsupported("frequency address does not fit this platform"))?;
            index = index * self.dimensions[i] as usize + j;
        }
        Ok(index)
    }

    /// Kinetic energy `|G|²/2` at an FFT index, in Hartree. Many box corners lie
    /// outside the requested sphere; grid membership is not cutoff membership.
    ///
    /// # Errors
    /// Refuses an out-of-range flat index.
    pub fn kinetic_energy(&self, index: usize) -> Result<Energy> {
        let f = self.frequency(index)?;
        let reciprocal = self.lattice.reciprocal_vectors();
        // Frequencies bounded by 1,000,000.
        let f = f.map(|n| n as f64);
        let g: [f64; 3] = std::array::from_fn(|i| {
            (f[0] * reciprocal[0][i] + f[1] * reciprocal[1][i]) + f[2] * reciprocal[2][i]
        });
        Ok(Energy::hartree(
            0.5 * ((g[0] * g[0] + g[1] * g[1]) + g[2] * g[2]),
        ))
    }

    /// Self-contained `fftgrid/0.1` planning metadata; no field data is embedded.
    /// Fixed-size metadata uses the shared small-allocation accounting exemption.
    ///
    /// # Errors
    /// Propagates memory admission, cancellation and serialization failures.
    pub fn to_json(&self, ctx: &Ctx) -> Result<String> {
        ctx.check_cancelled()?;
        let _memory = admit(ctx, 1, 8192)?;
        serde_json::to_string(&self.document()).map_err(|e| invalid("fftgrid", &e.to_string()))
    }

    /// Canonical identity of the ordered cell, cutoff, grid and layout convention.
    ///
    /// # Errors
    /// Propagates memory admission, cancellation and canonical serialization errors.
    pub fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        ctx.check_cancelled()?;
        let _memory = admit(ctx, 1, 8192)?;
        content_hash(&self.document(), SCHEMA)
    }

    fn document(&self) -> Document {
        Document {
            schema: SCHEMA,
            vectors_bohr: self.lattice.vectors_bohr(),
            cutoff_hartree: self.cutoff.as_hartree(),
            integer_bounds: self.bounds,
            dimensions: self.dimensions,
            point_count: self.len,
            layout: "third_axis_fastest_negative_nyquist",
        }
    }

    fn address(&self, index: usize) -> Result<[u32; 3]> {
        if index >= self.len {
            return Err(invalid("fftgrid.index", "index outside grid"));
        }
        let [_, b, c] = self.dimensions.map(|n| n as usize);
        // Every component is less than a u32 dimension.
        #[allow(clippy::cast_possible_truncation)]
        Ok([
            (index / (b * c)) as u32,
            (index / c % b) as u32,
            (index % c) as u32,
        ])
    }
}

fn smooth_dimension(ctx: &Ctx, minimum: u32) -> Result<u32> {
    let mut best = MAX_AXIS + 1;
    let mut a = 1_u32;
    while a <= MAX_AXIS {
        let mut b = a;
        while b <= MAX_AXIS {
            let mut c = b;
            while c <= MAX_AXIS {
                ctx.check_cancelled()?;
                if c >= minimum {
                    best = best.min(c);
                }
                c *= 5;
            }
            b *= 3;
        }
        a *= 2;
    }
    if best > MAX_AXIS {
        Err(unsupported("no supported smooth FFT dimension"))
    } else {
        Ok(best)
    }
}

fn unsupported(message: &str) -> QError {
    QError::Unsupported {
        what: format!("native FFT grid: {message}"),
        hint: Some("reduce the cutoff/cell size or requested storage".into()),
    }
}
