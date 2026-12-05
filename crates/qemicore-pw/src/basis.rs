//! Cell geometry, the dense FFT grid and the plane-wave sphere at one k point.
//!
//! # Conventions
//!
//! Hartree atomic units throughout. A lattice-periodic field is
//! `f(r) = Σ_G f(G) exp(i G·r)`, so `f(G) = (1/N) Σ_j f(r_j) exp(−i G·r_j)` on
//! the `N`-point grid `r_j = Σ_i (j_i/N_i) a_i`: [`DenseGrid::to_reciprocal`]
//! is the tensor layer's unnormalised forward transform divided by `N`, and
//! [`DenseGrid::to_real`] is its normalised inverse multiplied by `N`. A Bloch
//! state at `k` is `ψ(r) = Ω^{-1/2} Σ_G c_G exp(i (k+G)·r)` with `Σ|c_G|² = 1`.
//!
//! # One grid, sized for the density
//!
//! The grid is sized by `qemicore_pbc::fftgrid::Grid` from **four times** the
//! wavefunction cutoff, so it holds every difference `G − G'` of two sphere
//! vectors (`|G − G'| ≤ 2 k_max`) without aliasing. Wavefunctions, the density
//! and the potentials all live on this one grid: a smaller wavefunction grid is
//! an optimisation this crate does not take. [`DenseGrid::scaled`] sizes it
//! from a multiple of that density cutoff instead, for the one quantity that
//! is not band-limited: the exchange–correlation energy, a grid sum of a
//! nonlinear function of the density.
//!
//! # The reference cell
//!
//! Which integer vectors belong to a sphere, and the grid dimensions, are
//! decided in the metric of a *reference* cell, which is the cell itself unless
//! the caller supplies another. Holding the reference fixed while the cell is
//! strained keeps the basis a fixed set of integer vectors, which is the
//! constant-plane-wave-number convention the stress tensor is derived in.

use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_pbc::{Lattice, fftgrid::Grid};
use qemicore_tensor::fft::{Direction, Keep, Plan};

/// Largest plane-wave count accepted at one k point.
pub const MAX_PLANE_WAVES: usize = 1 << 20;

/// Largest accepted multiple of the density cutoff `4 × cutoff` for the grid.
pub const MAX_DENSITY_GRID_FACTOR: f64 = 16.0;

pub(crate) fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

pub(crate) fn unsupported(what: impl Into<String>, hint: &str) -> QError {
    QError::Unsupported {
        what: what.into(),
        hint: Some(hint.into()),
    }
}

pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

/// A lattice with its reciprocal basis (including `2π`) and volume.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cell {
    lattice: Lattice,
    direct: [[f64; 3]; 3],
    reciprocal: [[f64; 3]; 3],
    volume: f64,
}

impl Cell {
    /// Wrap a validated lattice.
    #[must_use]
    pub fn new(lattice: Lattice) -> Self {
        Self {
            lattice,
            direct: lattice.vectors_bohr(),
            reciprocal: lattice.reciprocal_vectors(),
            volume: lattice.volume_bohr3(),
        }
    }

    /// The lattice this cell was built from.
    #[must_use]
    pub fn lattice(&self) -> Lattice {
        self.lattice
    }

    /// Cell volume in Bohr³.
    #[must_use]
    pub fn volume(&self) -> f64 {
        self.volume
    }

    /// Lattice vectors `[a, b, c]` in Bohr.
    #[must_use]
    pub fn direct(&self) -> [[f64; 3]; 3] {
        self.direct
    }

    /// Cartesian vector `Σ_i n_i b_i` in inverse Bohr, for reciprocal
    /// fractional components `n` (integers for a lattice vector).
    #[must_use]
    pub fn reciprocal(&self, n: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|axis| {
            (n[0] * self.reciprocal[0][axis] + n[1] * self.reciprocal[1][axis])
                + n[2] * self.reciprocal[2][axis]
        })
    }

    /// Cartesian position `Σ_i f_i a_i` in Bohr.
    #[must_use]
    pub fn position(&self, f: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|axis| {
            (f[0] * self.direct[0][axis] + f[1] * self.direct[1][axis])
                + f[2] * self.direct[2][axis]
        })
    }
}

/// The FFT grid shared by wavefunctions, density and potentials.
#[derive(Debug, Clone)]
pub struct DenseGrid {
    dims: [usize; 3],
    plan: Plan,
    frequency: Vec<[i32; 3]>,
    g2: Vec<f64>,
    sphere: Vec<bool>,
}

impl DenseGrid {
    /// Size the grid from `4 × cutoff` in the reference cell and tabulate the
    /// integer frequency, `|G|²` (in `cell`) and density-sphere membership
    /// (`|G|²/2 ≤ 4 × cutoff` in `reference`, Nyquist planes excluded) of every
    /// point.
    ///
    /// # Errors
    /// Refuses a nonfinite or negative cutoff, a grid beyond the native
    /// transform's `2^24` points, memory exhaustion and cancellation.
    pub fn new(ctx: &Ctx, cell: &Cell, reference: &Cell, cutoff: f64) -> Result<Self> {
        Self::scaled(ctx, cell, reference, cutoff, 1.0)
    }

    /// As [`Self::new`], with the density cutoff `4 × cutoff` multiplied by
    /// `factor`: a finer grid and a larger density sphere for the same plane
    /// waves. A factor of one is [`Self::new`] exactly. The wavefunctions and
    /// their density gain nothing from it — they are already represented
    /// without aliasing — but the exchange–correlation energy is a grid sum of
    /// a nonlinear function of the density, and that sum converges with the
    /// grid, not with the basis.
    ///
    /// # Errors
    /// As [`Self::new`]; also refuses a factor outside
    /// `[1, `[`MAX_DENSITY_GRID_FACTOR`]`]`.
    pub fn scaled(
        ctx: &Ctx,
        cell: &Cell,
        reference: &Cell,
        cutoff: f64,
        factor: f64,
    ) -> Result<Self> {
        if !cutoff.is_finite() || cutoff <= 0.0 {
            return Err(invalid(
                "pw.cutoff",
                "the kinetic cutoff must be finite and positive",
            ));
        }
        if !(1.0..=MAX_DENSITY_GRID_FACTOR).contains(&factor) {
            return Err(invalid(
                "pw.density_grid_factor",
                "the density-grid factor must lie between 1 and 16",
            ));
        }
        let density_cutoff = 4.0 * cutoff * factor;
        let planned = Grid::from_cutoff(ctx, reference.lattice, Energy::hartree(density_cutoff))?;
        let dims = planned.dimensions().map(|n| n as usize);
        let plan = Plan::new(dims)?;
        let count = plan.point_count();
        ctx.memory().check(count as u64 * 24)?;
        let mut frequency = Vec::with_capacity(count);
        let mut g2 = Vec::with_capacity(count);
        let mut sphere = Vec::with_capacity(count);
        for i in 0..dims[0] {
            ctx.check_cancelled()?;
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let raw = [i, j, k];
                    let mut nyquist = false;
                    let n: [i32; 3] = std::array::from_fn(|axis| {
                        nyquist |= 2 * raw[axis] == dims[axis];
                        signed(raw[axis], dims[axis])
                    });
                    let real = n.map(f64::from);
                    let g = cell.reciprocal(real);
                    let reference_g = reference.reciprocal(real);
                    frequency.push(n);
                    g2.push(dot(g, g));
                    sphere.push(!nyquist && 0.5 * dot(reference_g, reference_g) <= density_cutoff);
                }
            }
        }
        Ok(Self {
            dims,
            plan,
            frequency,
            g2,
            sphere,
        })
    }

    /// Grid dimensions; the third axis is contiguous.
    #[must_use]
    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// Number of grid points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.g2.len()
    }

    /// Whether the grid has no points (never true for a constructed grid).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.g2.is_empty()
    }

    /// Signed integer frequency of each grid point.
    #[must_use]
    pub fn frequency(&self) -> &[[i32; 3]] {
        &self.frequency
    }

    /// `|G|²` of each grid point in inverse Bohr².
    #[must_use]
    pub fn g2(&self) -> &[f64] {
        &self.g2
    }

    /// Whether each point lies in the density sphere.
    #[must_use]
    pub fn in_sphere(&self) -> &[bool] {
        &self.sphere
    }

    /// Grid index of an integer reciprocal vector, wrapped into the box.
    #[must_use]
    pub fn index_of(&self, n: [i32; 3]) -> usize {
        let wrapped: [usize; 3] = std::array::from_fn(|axis| wrap(n[axis], self.dims[axis]));
        (wrapped[0] * self.dims[1] + wrapped[1]) * self.dims[2] + wrapped[2]
    }

    /// The multiplier of the spectral derivative at grid point `index`: the
    /// Cartesian `G`, with every Nyquist plane set to zero so the derivative of
    /// a real field stays real and the operator stays antisymmetric.
    #[must_use]
    pub fn derivative(&self, cell: &Cell, index: usize) -> [f64; 3] {
        let n = self.frequency[index];
        let masked: [f64; 3] = std::array::from_fn(|axis| {
            if 2 * n[axis].unsigned_abs() as usize == self.dims[axis] {
                0.0
            } else {
                f64::from(n[axis])
            }
        });
        cell.reciprocal(masked)
    }

    /// Raw tensor-layer transform of complex pairs (forward unnormalised,
    /// inverse divided by the point count).
    ///
    /// # Errors
    /// Propagates the transform's length, finiteness, memory and cancellation
    /// refusals.
    pub fn transform(
        &self,
        ctx: &Ctx,
        values: &[[f64; 2]],
        direction: Direction,
    ) -> Result<Vec<[f64; 2]>> {
        Ok(self.plan.transform(ctx, values, direction)?.into_values())
    }

    /// The lines of a transform that the grid points `wanted` need
    /// ([`Self::transform_kept`]).
    ///
    /// # Errors
    /// Refuses a point outside the grid.
    pub fn keep(&self, wanted: &[usize]) -> Result<Keep> {
        Keep::new(&self.plan, wanted)
    }

    /// As [`Self::transform`], completing only the lines `keep` names: the
    /// values at the points `keep` was built from are those of
    /// [`Self::transform`] to the bit, and no other value may be read.
    ///
    /// # Errors
    /// As [`Self::transform`]; also refuses a `keep` of another grid.
    pub fn transform_kept(
        &self,
        ctx: &Ctx,
        values: &[[f64; 2]],
        direction: Direction,
        keep: &Keep,
    ) -> Result<Vec<[f64; 2]>> {
        Ok(self
            .plan
            .transform_kept(ctx, values, direction, keep)?
            .into_values())
    }

    /// Fourier coefficients `f(G) = (1/N) Σ_j f(r_j) exp(−i G·r_j)` of a real field.
    ///
    /// # Errors
    /// As [`Self::transform`].
    pub fn to_reciprocal(&self, ctx: &Ctx, values: &[f64]) -> Result<Vec<[f64; 2]>> {
        let pairs: Vec<[f64; 2]> = values.iter().map(|&v| [v, 0.0]).collect();
        let mut out = self.transform(ctx, &pairs, Direction::Forward)?;
        let scale = 1.0 / self.len() as f64;
        for z in &mut out {
            z[0] *= scale;
            z[1] *= scale;
        }
        Ok(out)
    }

    /// Real part of `Σ_G f(G) exp(i G·r_j)`. The caller supplies coefficients
    /// of a real field (`f(−G) = f(G)*`), for which the discarded imaginary part
    /// is rounding only.
    ///
    /// # Errors
    /// As [`Self::transform`].
    pub fn to_real(&self, ctx: &Ctx, coefficients: &[[f64; 2]]) -> Result<Vec<f64>> {
        let out = self.transform(ctx, coefficients, Direction::Inverse)?;
        let scale = self.len() as f64;
        Ok(out.iter().map(|z| z[0] * scale).collect())
    }
}

fn signed(index: usize, n: usize) -> i32 {
    let value = i64::try_from(index).unwrap_or(i64::MAX);
    let size = i64::try_from(n).unwrap_or(i64::MAX);
    let shifted = if 2 * value >= size {
        value - size
    } else {
        value
    };
    i32::try_from(shifted).unwrap_or(i32::MAX)
}

fn wrap(n: i32, size: usize) -> usize {
    let size = i64::try_from(size).unwrap_or(i64::MAX);
    usize::try_from(i64::from(n).rem_euclid(size)).unwrap_or(0)
}

/// The plane waves `|k+G|²/2 ≤ cutoff` at one k point.
#[derive(Debug, Clone)]
pub struct Sphere {
    k: [f64; 3],
    modes: Vec<[i32; 3]>,
    q: Vec<[f64; 3]>,
    kinetic: Vec<f64>,
    index: Vec<usize>,
    /// The transform lines the sphere's grid points need.
    keep: Keep,
}

impl Sphere {
    /// Enumerate the sphere in lexicographic order of the integer vectors.
    /// `k` is in reciprocal fractional coordinates and is folded into
    /// `[−½, ½)` first; membership uses the reference metric, the Cartesian
    /// `k+G` and kinetic energies use `cell`.
    ///
    /// # Errors
    /// Refuses nonfinite `k`, an empty sphere, more than [`MAX_PLANE_WAVES`]
    /// vectors, a vector the grid cannot index, and cancellation.
    pub fn new(
        ctx: &Ctx,
        cell: &Cell,
        reference: &Cell,
        grid: &DenseGrid,
        k: [f64; 3],
        cutoff: f64,
    ) -> Result<Self> {
        if k.iter().any(|x| !x.is_finite()) {
            return Err(invalid("pw.kpoint", "k-point coordinates must be finite"));
        }
        let k = k.map(|x| {
            let folded = x - x.round();
            if folded >= 0.5 { folded - 1.0 } else { folded }
        });
        let radius = (2.0 * cutoff).sqrt();
        let bounds: [i32; 3] = std::array::from_fn(|axis| {
            let length = dot(reference.direct[axis], reference.direct[axis]).sqrt();
            let bound = (length * radius / std::f64::consts::TAU + 0.5).floor() + 1.0;
            #[allow(clippy::cast_possible_truncation)] // Bounded by the grid ceiling checked below.
            let bound = bound.min(1.0e6) as i32;
            bound
        });
        let mut sphere = Self {
            k,
            modes: Vec::new(),
            q: Vec::new(),
            kinetic: Vec::new(),
            index: Vec::new(),
            keep: grid.keep(&[])?,
        };
        let dims = grid.dims();
        for n0 in -bounds[0]..=bounds[0] {
            ctx.check_cancelled()?;
            for n1 in -bounds[1]..=bounds[1] {
                for n2 in -bounds[2]..=bounds[2] {
                    let n = [n0, n1, n2];
                    let shifted: [f64; 3] =
                        std::array::from_fn(|axis| f64::from(n[axis]) + k[axis]);
                    let reference_q = reference.reciprocal(shifted);
                    if 0.5 * dot(reference_q, reference_q) > cutoff {
                        continue;
                    }
                    if (0..3).any(|axis| 2 * n[axis].unsigned_abs() as usize >= dims[axis]) {
                        return Err(QError::Internal {
                            location: "qemicore_pw::basis::Sphere::new".into(),
                            message: "a sphere vector lies outside the FFT grid".into(),
                        });
                    }
                    if sphere.modes.len() == MAX_PLANE_WAVES {
                        return Err(unsupported(
                            "more than 2^20 plane waves at one k point",
                            "lower the cutoff or use a smaller cell",
                        ));
                    }
                    let q = cell.reciprocal(shifted);
                    sphere.modes.push(n);
                    sphere.q.push(q);
                    sphere.kinetic.push(0.5 * dot(q, q));
                    sphere.index.push(grid.index_of(n));
                }
            }
        }
        if sphere.modes.is_empty() {
            return Err(invalid(
                "pw.cutoff",
                "the cutoff admits no plane wave at this k point",
            ));
        }
        sphere.keep = grid.keep(&sphere.index)?;
        Ok(sphere)
    }

    /// The plane waves `k + G` for the given integer vectors `G`, in their
    /// order, with `k` taken as given (not folded) and no cutoff applied: the
    /// basis of another point carried to `k`. A response at `k + q` expanded
    /// on the plane waves of `k` changes smoothly with `q`, since no plane
    /// wave enters or leaves as `q` moves; the long-wavelength responses
    /// differentiate in `q` at that fixed basis.
    ///
    /// # Errors
    /// Refuses nonfinite `k`, an empty set, and a vector the grid cannot
    /// index.
    pub(crate) fn with_modes(
        cell: &Cell,
        grid: &DenseGrid,
        k: [f64; 3],
        modes: &[[i32; 3]],
    ) -> Result<Self> {
        if k.iter().any(|x| !x.is_finite()) {
            return Err(invalid("pw.kpoint", "k-point coordinates must be finite"));
        }
        if modes.is_empty() {
            return Err(invalid(
                "pw.cutoff",
                "a sphere needs at least one plane wave",
            ));
        }
        let dims = grid.dims();
        let mut sphere = Self {
            k,
            modes: Vec::with_capacity(modes.len()),
            q: Vec::with_capacity(modes.len()),
            kinetic: Vec::with_capacity(modes.len()),
            index: Vec::with_capacity(modes.len()),
            keep: grid.keep(&[])?,
        };
        for &n in modes {
            if (0..3).any(|axis| 2 * n[axis].unsigned_abs() as usize >= dims[axis]) {
                return Err(QError::Internal {
                    location: "qemicore_pw::basis::Sphere::with_modes".into(),
                    message: "a plane wave lies outside the FFT grid".into(),
                });
            }
            let q = cell.reciprocal(std::array::from_fn(|axis| f64::from(n[axis]) + k[axis]));
            sphere.modes.push(n);
            sphere.q.push(q);
            sphere.kinetic.push(0.5 * dot(q, q));
            sphere.index.push(grid.index_of(n));
        }
        sphere.keep = grid.keep(&sphere.index)?;
        Ok(sphere)
    }

    /// The k point, folded into `[−½, ½)` reciprocal fractional coordinates.
    #[must_use]
    pub fn k(&self) -> [f64; 3] {
        self.k
    }

    /// Number of plane waves.
    #[must_use]
    pub fn len(&self) -> usize {
        self.modes.len()
    }

    /// Whether the sphere is empty (never true for a constructed sphere).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.modes.is_empty()
    }

    /// Integer reciprocal vectors `G`, in basis order.
    #[must_use]
    pub fn modes(&self) -> &[[i32; 3]] {
        &self.modes
    }

    /// Cartesian `k+G` in inverse Bohr.
    #[must_use]
    pub fn q(&self) -> &[[f64; 3]] {
        &self.q
    }

    /// Kinetic energies `|k+G|²/2` in Hartree.
    #[must_use]
    pub fn kinetic(&self) -> &[f64] {
        &self.kinetic
    }

    /// Grid index of each plane wave.
    #[must_use]
    pub fn grid_index(&self) -> &[usize] {
        &self.index
    }

    /// The lines of a grid transform whose result is read at the plane waves
    /// alone ([`DenseGrid::transform_kept`]).
    #[must_use]
    pub fn keep(&self) -> &Keep {
        &self.keep
    }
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
    use qemicore_common::units::Length;

    fn cubic(a: f64) -> Cell {
        Cell::new(
            Lattice::new(
                [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]].map(|v| v.map(Length::bohr)),
            )
            .unwrap(),
        )
    }

    #[test]
    fn a_single_plane_wave_round_trips_through_the_grid() {
        let ctx = Ctx::new();
        let cell = cubic(6.0);
        let grid = DenseGrid::new(&ctx, &cell, &cell, 2.0).unwrap();
        // f(r) = 2 cos(G·r) has coefficients 1 at ±G and nothing else.
        let target = [1, -2, 0];
        let g = cell.reciprocal(target.map(f64::from));
        let dims = grid.dims();
        let mut field = Vec::with_capacity(grid.len());
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let r = cell.position([
                        i as f64 / dims[0] as f64,
                        j as f64 / dims[1] as f64,
                        k as f64 / dims[2] as f64,
                    ]);
                    field.push(2.0 * dot(g, r).cos());
                }
            }
        }
        let coefficients = grid.to_reciprocal(&ctx, &field).unwrap();
        for (index, z) in coefficients.iter().enumerate() {
            let n = grid.frequency()[index];
            let expected = if n == target || n == target.map(|x| -x) {
                1.0
            } else {
                0.0
            };
            assert!((z[0] - expected).abs() < 1e-13 && z[1].abs() < 1e-13);
        }
        let back = grid.to_real(&ctx, &coefficients).unwrap();
        for (a, b) in back.iter().zip(&field) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn the_sphere_holds_exactly_the_vectors_inside_the_cutoff_and_differences_fit_the_grid() {
        let ctx = Ctx::new();
        let cell = cubic(7.3);
        let cutoff = 3.0;
        let grid = DenseGrid::new(&ctx, &cell, &cell, cutoff).unwrap();
        let k = [0.25, -0.4, 0.75];
        let sphere = Sphere::new(&ctx, &cell, &cell, &grid, k, cutoff).unwrap();
        for (got, want) in sphere.k().iter().zip([0.25, -0.4, -0.25]) {
            assert!((got - want).abs() < 1e-15);
        }
        // Independent count by brute force over a generous box.
        let mut count = 0;
        for n0 in -12..=12 {
            for n1 in -12..=12 {
                for n2 in -12..=12 {
                    let q = cell.reciprocal([
                        f64::from(n0) + 0.25,
                        f64::from(n1) - 0.4,
                        f64::from(n2) - 0.25,
                    ]);
                    if 0.5 * dot(q, q) <= cutoff {
                        count += 1;
                    }
                }
            }
        }
        assert_eq!(sphere.len(), count);
        let dims = grid.dims();
        for a in sphere.modes() {
            for b in sphere.modes() {
                for axis in 0..3 {
                    assert!(2 * ((a[axis] - b[axis]).unsigned_abs() as usize) < dims[axis]);
                }
                let difference = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                assert!(
                    grid.in_sphere()[grid.index_of(difference)] || {
                        // Rounding on the sphere boundary is the only permitted miss.
                        let g = cell.reciprocal(difference.map(f64::from));
                        (0.5 * dot(g, g) - 4.0 * cutoff).abs() < 1e-9
                    }
                );
            }
        }
    }

    #[test]
    fn malformed_cutoffs_and_k_points_are_refused() {
        let ctx = Ctx::new();
        let cell = cubic(5.0);
        assert!(DenseGrid::new(&ctx, &cell, &cell, -1.0).is_err());
        assert!(DenseGrid::new(&ctx, &cell, &cell, f64::NAN).is_err());
        let grid = DenseGrid::new(&ctx, &cell, &cell, 1.0).unwrap();
        assert!(Sphere::new(&ctx, &cell, &cell, &grid, [f64::NAN, 0.0, 0.0], 1.0).is_err());
    }
}
