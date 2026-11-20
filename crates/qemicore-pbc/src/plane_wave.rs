//! Native Gamma-point plane-wave basis representation, not an electronic engine.
//!
//! Functions are `exp(i G.r)/sqrt(volume)`, with `|G|²/2 <= cutoff`, ordered
//! by their indices in the existing full FFT box. Values and Cartesian gradients
//! implement the same sampling trait as molecular Gaussians. The orthonormal
//! plane-wave convention follows <https://docs.abinit.org/theory/wavefunctions/>.
//! No external engine, pseudopotential data or lookup is involved.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    hash::{ContentHash, content_hash},
    units::{Energy, Length},
};
use qemicore_tensor::{basis::Basis, complex::Complex, dual::Real, workspace::Reservation};

use crate::{Lattice, fftgrid::Grid};

pub mod coulomb;
mod direction;
mod operator;
pub use coulomb::Coulomb;
pub use direction::PlaneWaveDirection;
pub use operator::PlaneWaveOperator;

const MAX_CANDIDATES: usize = 1 << 20;
const MAX_MODES: usize = 8192;
const STORAGE_BYTES: u64 = 1 << 20;
const HASH_BYTES: u64 = 4 << 20;
const MAX_PHASE: f64 = 1e8;

/// Validated, cutoff-selected plane waves in one full three-dimensional periodic
/// box. No shifted Bloch k point, spinor, pseudopotential or SCF state is implied.
#[derive(Debug)]
pub struct PlaneWaves<'a> {
    lattice: Lattice,
    grid: Grid,
    modes: Vec<[i64; 3]>,
    vectors: Vec<[f64; 3]>,
    indices: Vec<usize>,
    normalization: f64,
    _memory: Reservation<'a>,
}

impl<'a> PlaneWaves<'a> {
    /// Exact identity metric in this orthonormal basis, through the shared
    /// one-body interface. Construction and application allocate no matrix.
    #[must_use]
    pub fn overlap_operator(&self) -> PlaneWaveOperator<'_, 'a> {
        PlaneWaveOperator::new(self, false)
    }

    /// Free kinetic operator `|G|²/2`, not an electronic Hamiltonian. No nuclear
    /// potential, pseudopotential, field operator or inverse metric is implied.
    #[must_use]
    pub fn kinetic_operator(&self) -> PlaneWaveOperator<'_, 'a> {
        PlaneWaveOperator::new(self, true)
    }

    /// Uniform-background Coulomb model interaction through the shared
    /// two-electron interface: `Q = 0` excluded, with no Madelung constant,
    /// exchange finite-size correction, ion or pseudopotential. This is not a
    /// periodic electronic engine; see [`coulomb`] for the full convention.
    ///
    /// # Errors
    /// As [`coulomb::run`]: more than 512 functions, memory or cancellation.
    pub fn coulomb<'b>(&'b self, ctx: &'b Ctx) -> Result<Coulomb<'b>> {
        coulomb::run(ctx, self)
    }

    /// Select every Gamma-point mode within a nonnegative Hartree cutoff.
    /// The finite cutoff boundary is inclusive, using the grid's kinetic-energy
    /// arithmetic. At zero cutoff the basis contains only the constant mode.
    /// All cell axes are Fourier-periodic; no slab/wire electrostatics is implied.
    ///
    /// # Errors
    /// Refuses more than 2^20 box candidates or 8192 selected modes, invalid
    /// cutoffs, memory exhaustion and cancellation. No partial basis is returned.
    ///
    /// ```
    /// use qemicore_common::{ctx::Ctx, units::{Energy, Length}};
    /// use qemicore_pbc::{Lattice, plane_wave::PlaneWaves};
    /// use qemicore_tensor::basis;
    /// # fn main() -> qemicore_common::Result<()> {
    /// let ctx = Ctx::new();
    /// let cell = Lattice::new([[5.,0.,0.], [0.,5.,0.], [0.,0.,5.]]
    ///     .map(|v| v.map(Length::bohr)))?;
    /// let waves = PlaneWaves::from_cutoff(&ctx, cell, Energy::hartree(2.))?;
    /// let table = basis::evaluate(&ctx, &waves, &[[Length::bohr(0.); 3]], true)?;
    /// assert!((table.row(0)[0].re - 1. / 125_f64.sqrt()).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_cutoff(ctx: &'a Ctx, lattice: Lattice, cutoff: Energy) -> Result<Self> {
        ctx.check_cancelled()?;
        let grid = Grid::from_cutoff(ctx, lattice, cutoff)?;
        if grid.point_count() > MAX_CANDIDATES {
            return Err(unsupported("FFT box exceeds 2^20 candidate modes"));
        }
        let memory = Reservation::new(ctx, STORAGE_BYTES)?;
        let mut modes = Vec::with_capacity(MAX_MODES);
        let mut vectors = Vec::with_capacity(MAX_MODES);
        let mut indices = Vec::with_capacity(MAX_MODES);
        let reciprocal = lattice.reciprocal_vectors();
        for i in 0..grid.point_count() {
            if i.is_multiple_of(1024) {
                ctx.check_cancelled()?;
            }
            if grid.kinetic_energy(i)?.as_hartree() > cutoff.as_hartree() {
                continue;
            }
            if modes.len() == MAX_MODES {
                return Err(unsupported("cutoff selects more than 8192 modes"));
            }
            let f = grid.frequency(i)?;
            vectors.push(std::array::from_fn(|a| {
                (f[0] as f64 * reciprocal[0][a] + f[1] as f64 * reciprocal[1][a])
                    + f[2] as f64 * reciprocal[2][a]
            }));
            modes.push(f);
            indices.push(i);
        }
        let normalization = 1. / lattice.volume_bohr3().sqrt();
        ctx.check_cancelled()?;
        Ok(Self {
            lattice,
            grid,
            modes,
            vectors,
            indices,
            normalization,
            _memory: memory,
        })
    }

    /// Complete FFT box. The basis contains only its cutoff sphere.
    #[must_use]
    pub fn grid(&self) -> Grid {
        self.grid
    }

    /// Signed reciprocal integer modes, in basis-function order.
    #[must_use]
    pub fn modes(&self) -> &[[i64; 3]] {
        &self.modes
    }

    /// Corresponding full-box FFT indices; no Hermitian/real-field packing.
    #[must_use]
    pub fn fft_indices(&self) -> &[usize] {
        &self.indices
    }

    /// Physical cell volume, in cubic Bohr. The sampling amplitude is its
    /// inverse square root, unlike an unnormalized discrete Fourier transform.
    #[must_use]
    pub fn volume_bohr3(&self) -> f64 {
        self.lattice.volume_bohr3()
    }

    /// Kinetic energy of a selected basis function.
    ///
    /// # Errors
    /// Refuses an out-of-range function index.
    pub fn kinetic_energy(&self, function: usize) -> Result<Energy> {
        let i = self
            .indices
            .get(function)
            .ok_or_else(|| invalid("basis function index out of range"))?;
        self.grid.kinetic_energy(*i)
    }
}

impl Basis for PlaneWaves<'_> {
    type Value = Complex;

    fn dimension(&self) -> usize {
        self.modes.len()
    }

    fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        ctx.check_cancelled()?;
        let _memory = Reservation::new(ctx, HASH_BYTES)?;
        content_hash(
            &(
                self.lattice.vectors_bohr(),
                self.grid.cutoff().as_hartree(),
                &self.modes,
                "exp(+iG.r)/sqrt(volume);gamma;fft-index-order",
            ),
            "plane-wave-basis/0.1",
        )
    }

    fn evaluate_point(
        &self,
        ctx: &Ctx,
        point: [Length; 3],
        values: &mut [Complex],
        mut gradients: Option<&mut [Complex]>,
    ) -> Result<()> {
        ctx.check_cancelled()?;
        let n = self.dimension();
        if values.len() != n || gradients.as_ref().is_some_and(|g| g.len() != 3 * n) {
            return Err(invalid(
                "sample buffers must match the representation dimension",
            ));
        }
        let point = point.map(Length::as_bohr);
        if point.iter().any(|x| !x.is_finite()) {
            return Err(invalid("sample position must be finite"));
        }
        for (i, (out, g)) in values.iter_mut().zip(&self.vectors).enumerate() {
            if i.is_multiple_of(256) {
                ctx.check_cancelled()?;
            }
            let phase = (g[0] * point[0] + g[1] * point[1]) + g[2] * point[2];
            if !phase.is_finite() || phase.abs() > MAX_PHASE {
                return Err(unsupported(
                    "sample phase exceeds the 1e8-radian precision domain",
                ));
            }
            let [re, im] = wave(phase, self.normalization);
            *out = Complex::new(re, im);
            if let Some(gradient) = gradients.as_deref_mut() {
                for axis in 0..3 {
                    gradient[i * 3 + axis] = Complex::new(-g[axis] * im, g[axis] * re);
                }
            }
        }
        if values
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
            || gradients
                .as_ref()
                .is_some_and(|g| g.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()))
        {
            return Err(QError::Numeric {
                operation: "plane-wave sampling".into(),
                message: "nonfinite values or gradients".into(),
            });
        }
        Ok(())
    }
}

/// Module-level form of [`PlaneWaves::from_cutoff`], which it calls unchanged:
/// the same Gamma-point modes in the same FFT-box order, under the same
/// ceilings and refusals. The method-card gate finds a method only by a free
/// entry point, and this is the one the basis card names. Unlike
/// [`coulomb::run`], which is the implementation its method delegates to, this
/// is the wrapper: the workflow calls the associated constructor.
///
/// # Errors
/// As [`PlaneWaves::from_cutoff`]. No partial basis is returned.
pub fn from_cutoff(ctx: &Ctx, lattice: Lattice, cutoff: Energy) -> Result<PlaneWaves<'_>> {
    PlaneWaves::from_cutoff(ctx, lattice, cutoff)
}

fn wave<R: Real>(phase: R, normalization: f64) -> [R; 2] {
    let (sin, cos) = phase.sin_cos();
    let norm = R::from_f64(normalization);
    [cos * norm, sin * norm]
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "basis.plane_wave".into(),
        message: message.into(),
    }
}

fn unsupported(message: &str) -> QError {
    QError::Unsupported {
        what: format!("native plane-wave basis: {message}"),
        hint: Some("reduce the cutoff/cell size or sample closer to the coordinate origin".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_tensor::dual::Dual;

    #[test]
    fn generic_wave_has_bit_identical_values_and_analytic_dual_slopes() {
        for phase in [-10., -0.7, 0., 0.9, 20.] {
            let ordinary = wave(phase, 0.37);
            let dual = wave(
                Dual {
                    value: phase,
                    derivative: 1.,
                },
                0.37,
            );
            let expected = [-ordinary[1], ordinary[0]];
            let plus = wave(phase + 1e-5, 0.37);
            let minus = wave(phase - 1e-5, 0.37);
            for i in 0..2 {
                assert_eq!(ordinary[i].to_bits(), dual[i].value.to_bits());
                assert!((dual[i].derivative - expected[i]).abs() < 1e-15);
                assert!((dual[i].derivative - (plus[i] - minus[i]) / 2e-5).abs() < 1e-9);
            }
        }
    }
}
