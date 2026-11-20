//! The generalised Poisson equation of a density-based continuum on a
//! uniform box with free-space (isolated) boundary conditions, solved for the
//! reaction potential by preconditioned conjugate gradients.
//!
//! # Why not the periodic solver
//!
//! The plane-wave continuum (`qemicore_pw::solvation::poisson`) works on the
//! periodic fields of a cell: the solute charge loses its mean to a uniform
//! background and every potential is periodic. A molecule computed with a
//! Gaussian basis has neither. Its vacuum potential decays as `1/r` (an ion)
//! or `1/r²` (a dipole) and does not fit in any box, and a charged solute in a
//! periodic box carries a Madelung energy of tens of kcal/mol. The fields this
//! module stores are therefore the *sources*, which are localised, and every
//! potential is the free-space convolution of a source: no potential is ever
//! differentiated across the box boundary.
//!
//! # The free-space Coulomb operator on the box
//!
//! `(G t)(r) = ∫ t(r′)/|r − r′| dr′` for a source `t` on the box is
//! evaluated by FFT on a grid twice the box in every direction, with the
//! kernel split at `α`,
//!
//! `1/r = erfc(αr)/r + erf(αr)/r`.
//!
//! The short-range part is applied in reciprocal space with its analytic
//! transform `4π(1 − e^{−G²/4α²})/G²` (`π/α²` at `G = 0`); with
//! `α L ≥ 6` for the shortest box side `L` its periodic images are below
//! `erfc(6) ≈ 2e-17` and the doubled cell sees none of them. The long-range
//! part is smooth and is sampled in real space at the minimum-image
//! displacement of the doubled grid and Fourier-transformed numerically, so
//! for any two points of the box (whose displacement components are shorter
//! than the box) the discrete convolution is the plain sum over the box,
//! with no image at all. This is the Martyna–Tuckerman construction
//! (Martyna and Tuckerman 1999; as described by Andreussi and Marzari 2014:
//! a cell twice the system, the long-range correction computed numerically by
//! FFT). The gradient of `G t` is the convolution with the gradient of the
//! same two kernels, built the same way, so it too is exact in the box.
//!
//! # The equation, in sources
//!
//! For a permittivity `ε ≥ 1` on the box, equal to the bulk `ε₀` near its
//! faces, and the vacuum potential `φ₀` of the solute charge, the reaction
//! potential `ψ` solves `Aψ = b` with
//!
//! `A = −∇·ε∇`, `b = ∇·((ε − 1)∇φ₀) = ∇ε·∇φ₀ − 4π(ε − 1)ρ`,
//!
//! where `ρ` is the solute charge where `ε > 1` (the electron tail). `b` is
//! localised: it lives where `ε` varies or where density reaches the
//! solvent. Following Fisicaro, Genovese, Andreussi, Marzari and Goedecker
//! (2016), write `w = √ε` and `ψ = w⁻¹ u`; with `u = G t`, so that
//! `−∇²u = 4πt`, the identity `∇·ε∇(u/w) = w∇²u − u∇²w` gives
//!
//! `Aψ = 4π w t + u q`, `q = ∇²w`,
//!
//! which needs no derivative of a potential: `q` is computed once (by a
//! spectral Laplacian of `w`, which is constant on the box faces) and every
//! application is a multiplication. Their preconditioner
//! `B⁻¹ = w⁻¹ (−∇²)⁻¹ w⁻¹ = w⁻¹ (G/4π) w⁻¹` maps a residual `r` to
//! `w⁻¹ G (r/4πw)`, a potential whose source is `r/4πw`. The conjugate-
//! gradient iterates, residual and directions are therefore all carried as a
//! source and its convolution, and one convolution per iteration is the whole
//! cost; the convolution of the residual, which the error estimate needs, is
//! packed into the imaginary part of the same transform.
//!
//! # The energy and its estimate
//!
//! The electrostatic solvation energy is the maximum of the concave
//! `E(ψ) = −(1/8π)[c − 2⟨ψ, b⟩ + ⟨ψ, Aψ⟩]` with `c = ∫(ε − 1)|∇φ₀|²`.
//! That integral reaches beyond any box (`ε − 1 = ε₀ − 1` to infinity), but
//! integration by parts gives `c = −⟨b, φ₀⟩` (the surface term at infinity
//! vanishes for any charge), so
//!
//! `E(ψ) = (1/8π)[⟨b, φ₀⟩ + ⟨ψ, b + r⟩]`, `r = b − Aψ`,
//!
//! needs `φ₀` only where `b` is nonzero. The iterate misses
//! `(1/8π)⟨r, A⁻¹ r⟩ ≤ (1/8π)⟨r, (−∇²)⁻¹ r⟩ = (1/32π²)⟨r, G r⟩` (as `ε ≥ 1`)
//! of the converged energy. On the continuum this is a bound; the grid
//! operator is only consistent with it to discretisation error, so it is
//! reported as an estimate ([`Solution::error`]) and the solve stops on it.
//!
//! A medium that is vacuum everywhere has `b = 0` exactly and returns zero
//! energy with no iteration.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::fft::{Direction, Plan};
use qemicore_tensor::reduce;
use qemicore_tensor::special::erfc;

/// `α L` of the kernel split for the shortest box side `L`: the short-range
/// part's periodic images in the doubled cell are below `erfc(6)/L`.
pub const SPLIT_RANGE: f64 = 6.0;

/// Fewest points along any axis. Below this the long-range part of the
/// kernel, `erf(αr)/r` with `α = 6/L`, is no longer resolved by the grid
/// (its Fourier tail at the Nyquist plane is `exp(−π² n²/144)`).
pub const MIN_POINTS: usize = 16;

/// Largest relative spread of `√ε` over the box faces accepted: the
/// permittivity must be flat (bulk solvent) on the boundary for its spectral
/// Laplacian to be the one of the free-space field.
pub const FACE_FLATNESS: f64 = 1e-9;

/// A uniform cubic-voxel box with its free-space Coulomb kernel.
#[derive(Debug, Clone)]
pub struct Grid {
    origin: [f64; 3],
    spacing: f64,
    dims: [usize; 3],
    padded: Plan,
    cell: Plan,
    /// The real transform of `1/r` on the doubled grid.
    kernel: Vec<f64>,
    /// The imaginary transforms of `∇(1/r)`, one per axis.
    gradient_kernel: [Vec<f64>; 3],
    /// `−|G|²` of the box's own periodic grid, for the Laplacian of `w`.
    laplacian_symbol: Vec<f64>,
}

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

fn is_smooth(n: usize) -> bool {
    let mut m = n;
    for radix in [2, 3, 5] {
        while m.is_multiple_of(radix) {
            m /= radix;
        }
    }
    m == 1
}

/// The smallest 2/3/5-smooth integer at least `n`.
#[must_use]
pub fn smooth_at_least(n: usize) -> usize {
    let mut m = n.max(1);
    while !is_smooth(m) {
        m += 1;
    }
    m
}

/// Signed wave number of FFT index `m` on an axis of `n` points, and whether
/// it is the Nyquist plane (`m = n/2` for even `n`).
fn wave_index(m: usize, n: usize) -> (f64, bool) {
    let nyquist = n.is_multiple_of(2) && m == n / 2;
    let signed = if m <= n / 2 {
        m as f64
    } else {
        m as f64 - n as f64
    };
    (signed, nyquist)
}

/// `erf(αr)/r` and its radial derivative, with their `r → 0` limits.
fn long_range(alpha: f64, r: f64) -> (f64, f64) {
    let two_over_sqrt_pi = 2.0 / std::f64::consts::PI.sqrt();
    let x = alpha * r;
    if x < 1e-6 {
        // erf(x)/r = (2α/√π)(1 − x²/3 + …); slope −(4α³/3√π) r.
        let value = two_over_sqrt_pi * alpha * (1.0 - x * x / 3.0);
        let slope = -2.0 * two_over_sqrt_pi * alpha * alpha * alpha * r / 3.0;
        return (value, slope);
    }
    let erf = 1.0 - erfc(x);
    let value = erf / r;
    let slope = two_over_sqrt_pi * alpha * (-x * x).exp() / r - erf / (r * r);
    (value, slope)
}

impl Grid {
    /// The box with `dims` points along each axis spaced by `spacing` Bohr,
    /// its first point at `origin`.
    ///
    /// # Errors
    /// `INVALID_INPUT` for a nonpositive or non-finite spacing or origin, or
    /// an axis with fewer than [`MIN_POINTS`] points or not 2/3/5-smooth;
    /// memory and cancellation errors of the transforms.
    #[allow(
        clippy::too_many_lines,
        reason = "the long-range samples, their transforms and the short-range symbols in sequence"
    )]
    pub fn new(ctx: &Ctx, origin: [f64; 3], spacing: f64, dims: [usize; 3]) -> Result<Self> {
        if !(spacing > 0.0 && spacing.is_finite()) || origin.iter().any(|x| !x.is_finite()) {
            return Err(invalid(
                "solvation.grid",
                "the spacing must be positive and the origin finite",
            ));
        }
        if dims.iter().any(|&n| n < MIN_POINTS || !is_smooth(n)) {
            return Err(invalid(
                "solvation.grid",
                format!(
                    "every axis needs at least {MIN_POINTS} points and only factors 2, 3 and 5, got {dims:?}"
                ),
            ));
        }
        let padded_dims = dims.map(|n| 2 * n);
        let padded = Plan::new(padded_dims)?;
        let cell = Plan::new(dims)?;
        let shortest = dims.iter().copied().min().unwrap_or(MIN_POINTS) as f64 * spacing;
        let alpha = SPLIT_RANGE / shortest;
        let volume = spacing * spacing * spacing;
        let n2 = padded.point_count();

        // Real-space long-range kernel and its gradient at the minimum-image
        // displacement. The Nyquist displacement (exactly half the doubled
        // cell) never connects two points of the box; it is given the even
        // value and a zero gradient so the samples keep their symmetry.
        let mut samples = vec![[0.0; 2]; n2];
        let mut gradient_samples: [Vec<[f64; 2]>; 3] = std::array::from_fn(|_| vec![[0.0; 2]; n2]);
        let [p0, p1, p2] = padded_dims;
        for i in 0..p0 {
            let (s0, y0) = wave_index(i, p0);
            for j in 0..p1 {
                let (s1, y1) = wave_index(j, p1);
                for k in 0..p2 {
                    let (s2, y2) = wave_index(k, p2);
                    let d = [s0 * spacing, s1 * spacing, s2 * spacing];
                    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    let (value, slope) = long_range(alpha, r);
                    let index = (i * p1 + j) * p2 + k;
                    samples[index][0] = value;
                    if r > 0.0 {
                        for (axis, nyquist) in [(0, y0), (1, y1), (2, y2)] {
                            if !nyquist {
                                gradient_samples[axis][index][0] = slope * d[axis] / r;
                            }
                        }
                    }
                }
            }
        }
        ctx.check_cancelled()?;
        let transformed = padded.transform(ctx, &samples, Direction::Forward)?;
        let mut kernel: Vec<f64> = transformed.values().iter().map(|z| volume * z[0]).collect();
        drop(transformed);
        let mut gradient_kernel: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (axis, slot) in gradient_kernel.iter_mut().enumerate() {
            let t = padded.transform(ctx, &gradient_samples[axis], Direction::Forward)?;
            *slot = t.values().iter().map(|z| volume * z[1]).collect();
        }
        drop(gradient_samples);

        // Short-range part in reciprocal space.
        let lengths = padded_dims.map(|n| n as f64 * spacing);
        let tau = std::f64::consts::TAU;
        for i in 0..p0 {
            let (s0, y0) = wave_index(i, p0);
            let g0 = tau * s0 / lengths[0];
            for j in 0..p1 {
                let (s1, y1) = wave_index(j, p1);
                let g1 = tau * s1 / lengths[1];
                for k in 0..p2 {
                    let (s2, y2) = wave_index(k, p2);
                    let g2 = tau * s2 / lengths[2];
                    let g2sum = g0 * g0 + g1 * g1 + g2 * g2;
                    let short = if g2sum == 0.0 {
                        std::f64::consts::PI / (alpha * alpha)
                    } else {
                        4.0 * std::f64::consts::PI * (1.0 - (-g2sum / (4.0 * alpha * alpha)).exp())
                            / g2sum
                    };
                    let index = (i * p1 + j) * p2 + k;
                    kernel[index] += short;
                    for (axis, (g, nyquist)) in
                        [(g0, y0), (g1, y1), (g2, y2)].into_iter().enumerate()
                    {
                        if !nyquist {
                            gradient_kernel[axis][index] += g * short;
                        }
                    }
                }
            }
        }

        let [n0, n1, nn2] = dims;
        let cell_lengths = dims.map(|n| n as f64 * spacing);
        let mut laplacian_symbol = Vec::with_capacity(cell.point_count());
        for i in 0..n0 {
            let g0 = tau * wave_index(i, n0).0 / cell_lengths[0];
            for j in 0..n1 {
                let g1 = tau * wave_index(j, n1).0 / cell_lengths[1];
                for k in 0..nn2 {
                    let g2 = tau * wave_index(k, nn2).0 / cell_lengths[2];
                    laplacian_symbol.push(-(g0 * g0 + g1 * g1 + g2 * g2));
                }
            }
        }
        Ok(Self {
            origin,
            spacing,
            dims,
            padded,
            cell,
            kernel,
            gradient_kernel,
            laplacian_symbol,
        })
    }

    /// The smallest box of spacing `spacing` that holds every point of
    /// `points` with `margin` Bohr to spare on every side, centred on them.
    ///
    /// # Errors
    /// As [`Grid::new`], and `INVALID_INPUT` for no points or a negative or
    /// non-finite margin.
    pub fn around(ctx: &Ctx, points: &[[f64; 3]], margin: f64, spacing: f64) -> Result<Self> {
        if points.is_empty() || !(margin >= 0.0 && margin.is_finite()) {
            return Err(invalid(
                "solvation.grid",
                "need at least one point and a nonnegative margin",
            ));
        }
        if !(spacing > 0.0 && spacing.is_finite()) {
            return Err(invalid("solvation.grid", "the spacing must be positive"));
        }
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for p in points {
            for a in 0..3 {
                low[a] = low[a].min(p[a]);
                high[a] = high[a].max(p[a]);
            }
        }
        let mut origin = [0.0; 3];
        let mut dims = [0; 3];
        for a in 0..3 {
            let extent = high[a] - low[a] + 2.0 * margin;
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a positive, finite count of grid steps"
            )]
            let steps = (extent / spacing).ceil() as usize + 1;
            dims[a] = smooth_at_least(steps.max(MIN_POINTS));
            let span = (dims[a] - 1) as f64 * spacing;
            origin[a] = 0.5 * (low[a] + high[a]) - 0.5 * span;
        }
        Self::new(ctx, origin, spacing, dims)
    }

    /// Number of points of the box.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cell.point_count()
    }

    /// Whether the box is empty (never for a constructed grid).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Points along each axis.
    #[must_use]
    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// Spacing in Bohr.
    #[must_use]
    pub fn spacing(&self) -> f64 {
        self.spacing
    }

    /// Position of the first point, in Bohr.
    #[must_use]
    pub fn origin(&self) -> [f64; 3] {
        self.origin
    }

    /// Volume per point, in Bohr³.
    #[must_use]
    pub fn element(&self) -> f64 {
        self.spacing * self.spacing * self.spacing
    }

    /// Position of point `index` (third axis fastest), in Bohr.
    #[must_use]
    pub fn point(&self, index: usize) -> [f64; 3] {
        let [_, n1, n2] = self.dims;
        let k = index % n2;
        let j = (index / n2) % n1;
        let i = index / (n1 * n2);
        [
            self.origin[0] + i as f64 * self.spacing,
            self.origin[1] + j as f64 * self.spacing,
            self.origin[2] + k as f64 * self.spacing,
        ]
    }

    /// Whether point `index` lies on a face of the box.
    #[must_use]
    pub fn on_face(&self, index: usize) -> bool {
        let [n0, n1, n2] = self.dims;
        let k = index % n2;
        let j = (index / n2) % n1;
        let i = index / (n1 * n2);
        i == 0 || j == 0 || k == 0 || i + 1 == n0 || j + 1 == n1 || k + 1 == n2
    }

    fn check_len(&self, field: &[f64]) -> Result<()> {
        if field.len() == self.len() {
            Ok(())
        } else {
            Err(invalid(
                "solvation.grid",
                format!(
                    "a field of {} values on a grid of {}",
                    field.len(),
                    self.len()
                ),
            ))
        }
    }

    /// The doubled-grid transform of `a + i b`, zero outside the box.
    fn padded_transform(&self, ctx: &Ctx, a: &[f64], b: Option<&[f64]>) -> Result<Vec<[f64; 2]>> {
        let [n0, n1, n2] = self.dims;
        let [_, p1, p2] = self.padded.dimensions();
        let mut input = vec![[0.0; 2]; self.padded.point_count()];
        for i in 0..n0 {
            for j in 0..n1 {
                let from = (i * n1 + j) * n2;
                let to = (i * p1 + j) * p2;
                for k in 0..n2 {
                    input[to + k][0] = a[from + k];
                    if let Some(b) = b {
                        input[to + k][1] = b[from + k];
                    }
                }
            }
        }
        Ok(self
            .padded
            .transform(ctx, &input, Direction::Forward)?
            .values()
            .to_vec())
    }

    /// The box part of an inverse doubled-grid transform, real and imaginary.
    fn restrict(&self, ctx: &Ctx, spectrum: &[[f64; 2]]) -> Result<(Vec<f64>, Vec<f64>)> {
        let out = self.padded.transform(ctx, spectrum, Direction::Inverse)?;
        let values = out.values();
        let [n0, n1, n2] = self.dims;
        let [_, p1, p2] = self.padded.dimensions();
        let mut re = vec![0.0; self.len()];
        let mut im = vec![0.0; self.len()];
        for i in 0..n0 {
            for j in 0..n1 {
                let from = (i * p1 + j) * p2;
                let to = (i * n1 + j) * n2;
                for k in 0..n2 {
                    re[to + k] = values[from + k][0];
                    im[to + k] = values[from + k][1];
                }
            }
        }
        Ok((re, im))
    }

    /// `G a` and `G b` on the box: the free-space potentials of two sources.
    ///
    /// # Errors
    /// `INVALID_INPUT` for fields of the wrong length; memory and
    /// cancellation errors of the transforms.
    pub fn convolve_pair(&self, ctx: &Ctx, a: &[f64], b: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        self.check_len(a)?;
        self.check_len(b)?;
        let mut spectrum = self.padded_transform(ctx, a, Some(b))?;
        for (z, k) in spectrum.iter_mut().zip(&self.kernel) {
            z[0] *= k;
            z[1] *= k;
        }
        self.restrict(ctx, &spectrum)
    }

    /// `G a` on the box: the free-space potential `∫a(r′)/|r − r′|` of the
    /// source `a`.
    ///
    /// # Errors
    /// As [`Grid::convolve_pair`].
    pub fn convolve(&self, ctx: &Ctx, a: &[f64]) -> Result<Vec<f64>> {
        self.check_len(a)?;
        let mut spectrum = self.padded_transform(ctx, a, None)?;
        for (z, k) in spectrum.iter_mut().zip(&self.kernel) {
            z[0] *= k;
            z[1] *= k;
        }
        Ok(self.restrict(ctx, &spectrum)?.0)
    }

    /// `∇(G a)` on the box.
    ///
    /// # Errors
    /// As [`Grid::convolve_pair`].
    pub fn convolve_gradient(&self, ctx: &Ctx, a: &[f64]) -> Result<[Vec<f64>; 3]> {
        self.check_len(a)?;
        let spectrum = self.padded_transform(ctx, a, None)?;
        // Two axes per inverse transform: i k_x Â + i (i k_y Â).
        let mut pair = vec![[0.0; 2]; spectrum.len()];
        for ((p, z), (kx, ky)) in pair
            .iter_mut()
            .zip(&spectrum)
            .zip(self.gradient_kernel[0].iter().zip(&self.gradient_kernel[1]))
        {
            // i kx z = (−kx z₁, kx z₀); i·(i ky z) = −ky z = (−ky z₀, −ky z₁).
            p[0] = -kx * z[1] - ky * z[0];
            p[1] = kx * z[0] - ky * z[1];
        }
        let (gx, gy) = self.restrict(ctx, &pair)?;
        for (p, (z, kz)) in pair
            .iter_mut()
            .zip(spectrum.iter().zip(&self.gradient_kernel[2]))
        {
            p[0] = -kz * z[1];
            p[1] = kz * z[0];
        }
        let (gz, _) = self.restrict(ctx, &pair)?;
        Ok([gx, gy, gz])
    }

    /// The spectral Laplacian of a field that is periodic on the box — in
    /// practice one that is constant on its faces, as `√ε` is when the box
    /// holds the whole dielectric transition.
    ///
    /// # Errors
    /// As [`Grid::convolve_pair`].
    pub fn periodic_laplacian(&self, ctx: &Ctx, field: &[f64]) -> Result<Vec<f64>> {
        self.check_len(field)?;
        let input: Vec<[f64; 2]> = field.iter().map(|&x| [x, 0.0]).collect();
        let mut spectrum = self
            .cell
            .transform(ctx, &input, Direction::Forward)?
            .values()
            .to_vec();
        for (z, s) in spectrum.iter_mut().zip(&self.laplacian_symbol) {
            z[0] *= s;
            z[1] *= s;
        }
        Ok(self
            .cell
            .transform(ctx, &spectrum, Direction::Inverse)?
            .values()
            .iter()
            .map(|z| z[0])
            .collect())
    }
}

/// The medium on the box.
///
/// `q = ∇²√ε` is taken as the spectral Laplacian of `√ε` on the box, not the
/// analytic `w″|∇ρ|² + w′∇²ρ` a caller could supply: the operator applies
/// `−w ∇²u + u q` with `u = G t` spectral, and the two Laplacians cancel the
/// product rule's error near the edge of the switching window only if they
/// are the same discrete operator. Measured on a Gaussian ion in a spherical
/// density cavity (exact energy from Gauss's law): the spectral `q` gives
/// relative errors of 9e-3, 3e-4, 1e-3 and 3e-6 at spacings of 0.4, 0.32,
/// 0.25 and 0.2 Bohr, the analytic one 2e-3, 1.3e-2, 1.3e-2 and 6.4e-2 —
/// diverging, although it is the exact Laplacian to eight digits.
#[derive(Debug, Clone, Copy)]
pub struct Medium<'a> {
    /// `ε(r) ≥ 1` at every point, equal to the bulk value on the faces.
    pub permittivity: &'a [f64],
}

/// Controls of one solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    /// Stop when the estimate of the energy the iterate misses is below
    /// this, in Hartree.
    pub tolerance: f64,
    /// Also stop once the estimate has fallen to this fraction of the
    /// starting iterate's (zero for `tolerance` alone): inside an SCF the
    /// warm start measures how far the density moved.
    pub relative: f64,
    /// Largest number of iterations.
    pub max_iterations: u32,
}

/// The solution of one solve.
#[derive(Debug, Clone)]
pub struct Solution {
    /// The source `t` of the reaction potential, `ψ = (G t)/√ε`.
    pub source: Vec<f64>,
    /// `u = G t` on the box.
    pub potential: Vec<f64>,
    /// The reaction potential `ψ = u/√ε` on the box, in Hartree per unit
    /// charge.
    pub reaction: Vec<f64>,
    /// `E(ψ)` of the returned iterate, in Hartree.
    pub energy: f64,
    /// `(1/32π²)⟨r, G r⟩` of the final residual: an estimate of what
    /// `energy` misses (a bound in the continuum limit).
    pub error: f64,
    /// Iterations taken.
    pub iterations: u32,
    /// Whether `error` reached [`Controls::tolerance`].
    pub converged: bool,
    /// Whether the solve stopped short of the iteration limit.
    pub stopped: bool,
    /// The total polarisation charge, `∫t / √ε₀` with `ε₀` the face value:
    /// the charge whose `1/r` the reaction potential decays as.
    pub polarisation: f64,
}

/// Solve `−∇·ε∇ψ = b` in free space for the reaction potential and evaluate
/// the electrostatic solvation energy.
///
/// `rhs` is `b = ∇ε·∇φ₀ − 4π(ε − 1)ρ` on the box and `vacuum` the vacuum
/// potential `φ₀`, needed only where `b ≠ 0` (any value elsewhere). `start`
/// is the source of a previous solution.
///
/// # Errors
/// `INVALID_INPUT` for fields of the wrong length, a permittivity below one
/// or not flat on the faces of the box, or a nonpositive tolerance; memory
/// and cancellation errors of the transforms.
#[allow(
    clippy::too_many_lines,
    reason = "one preconditioned conjugate-gradient loop with its setup and energy"
)]
pub fn solve(
    ctx: &Ctx,
    grid: &Grid,
    medium: &Medium<'_>,
    rhs: &[f64],
    vacuum: &[f64],
    controls: &Controls,
    start: Option<&[f64]>,
) -> Result<Solution> {
    let n = grid.len();
    let permittivity = medium.permittivity;
    grid.check_len(permittivity)?;
    grid.check_len(rhs)?;
    grid.check_len(vacuum)?;
    if let Some(s) = start {
        grid.check_len(s)?;
    }
    if permittivity.iter().any(|e| !(*e >= 1.0 && e.is_finite()))
        || rhs.iter().any(|b| !b.is_finite())
        || controls.tolerance.is_nan()
        || controls.tolerance <= 0.0
    {
        return Err(invalid(
            "solvation.medium",
            "the permittivity must be finite and at least one, the source finite and the tolerance positive",
        ));
    }
    let dv = grid.element();
    let w: Vec<f64> = permittivity.iter().map(|e| e.sqrt()).collect();
    // The faces must be bulk solvent: their √ε is one number.
    let faces: Vec<f64> = (0..n).filter(|&j| grid.on_face(j)).map(|j| w[j]).collect();
    let (low, high) = faces
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &x| {
            (l.min(x), h.max(x))
        });
    if high - low > FACE_FLATNESS * high {
        return Err(invalid(
            "solvation.grid",
            format!(
                "the permittivity is not flat on the faces of the box (sqrt(eps) from {low} to {high}): the margin around the solute is too small for the dielectric transition"
            ),
        ));
    }
    let face = high;
    let eighth = 1.0 / (8.0 * std::f64::consts::PI);
    let four_pi = 4.0 * std::f64::consts::PI;
    let inner = |a: &[f64], b: &[f64]| dv * reduce::dot(a, b);

    let source_term = inner(rhs, vacuum);
    if start.is_none() && rhs.iter().all(|&b| b == 0.0) {
        return Ok(Solution {
            source: vec![0.0; n],
            potential: vec![0.0; n],
            reaction: vec![0.0; n],
            energy: eighth * source_term,
            error: 0.0,
            iterations: 0,
            converged: true,
            stopped: true,
            polarisation: 0.0,
        });
    }
    let q = grid.periodic_laplacian(ctx, &w)?;
    let apply = |s: &[f64], u: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|j| four_pi * w[j] * s[j] + u[j] * q[j])
            .collect()
    };

    let mut s_x = start.map_or_else(|| vec![0.0; n], <[f64]>::to_vec);
    let mut u_x = if start.is_some() {
        grid.convolve(ctx, &s_x)?
    } else {
        vec![0.0; n]
    };
    let mut r: Vec<f64> = if start.is_some() {
        let ax = apply(&s_x, &u_x);
        rhs.iter().zip(&ax).map(|(b, a)| b - a).collect()
    } else {
        rhs.to_vec()
    };
    let precondition =
        |r: &[f64]| -> Vec<f64> { r.iter().zip(&w).map(|(x, wj)| x / (four_pi * wj)).collect() };
    let mut s_z = precondition(&r);
    let (mut u_z, mut g_r) = grid.convolve_pair(ctx, &s_z, &r)?;
    // (1/8π)⟨r, (−∇²)⁻¹ r⟩ with (−∇²)⁻¹ = G/4π.
    let estimate = |r: &[f64], g_r: &[f64]| (inner(r, g_r) / (four_pi * four_pi * 2.0)).max(0.0);
    let mut error = estimate(&r, &g_r);
    let target = controls.tolerance.max(controls.relative * error);
    let mut iterations = 0;
    if error > target {
        let over_w = |u: &[f64]| -> Vec<f64> { u.iter().zip(&w).map(|(a, b)| a / b).collect() };
        let mut rz = inner(&r, &over_w(&u_z));
        let mut s_p = s_z.clone();
        let mut u_p = u_z.clone();
        while iterations < controls.max_iterations {
            ctx.check_cancelled()?;
            let ap = apply(&s_p, &u_p);
            let curvature = inner(&over_w(&u_p), &ap);
            if curvature.is_nan() || curvature <= 0.0 || rz.is_nan() || rz <= 0.0 {
                break;
            }
            let alpha = rz / curvature;
            for j in 0..n {
                s_x[j] += alpha * s_p[j];
                u_x[j] += alpha * u_p[j];
                r[j] -= alpha * ap[j];
            }
            iterations += 1;
            s_z = precondition(&r);
            (u_z, g_r) = grid.convolve_pair(ctx, &s_z, &r)?;
            error = estimate(&r, &g_r);
            if error <= target {
                break;
            }
            let next = inner(&r, &over_w(&u_z));
            let beta = next / rz;
            rz = next;
            for j in 0..n {
                s_p[j] = s_z[j] + beta * s_p[j];
                u_p[j] = u_z[j] + beta * u_p[j];
            }
        }
    }
    let reaction: Vec<f64> = u_x.iter().zip(&w).map(|(u, wj)| u / wj).collect();
    let b_plus_r: Vec<f64> = rhs.iter().zip(&r).map(|(b, x)| b + x).collect();
    let energy = eighth * (source_term + inner(&reaction, &b_plus_r));
    let polarisation = dv * reduce::sum(&s_x) / face;
    Ok(Solution {
        source: s_x,
        potential: u_x,
        reaction,
        energy,
        error,
        iterations,
        converged: error <= controls.tolerance,
        stopped: error <= target,
        polarisation,
    })
}

#[cfg(test)]
mod tests {
    use super::super::dielectric::Switch;
    use super::*;

    /// A unit normalised Gaussian charge of exponent `zeta` at `centre`, its
    /// potential and the potential's gradient.
    struct Ion {
        centre: [f64; 3],
        zeta: f64,
    }

    impl Ion {
        fn density(&self, p: [f64; 3]) -> f64 {
            let r2: f64 = (0..3).map(|a| (p[a] - self.centre[a]).powi(2)).sum();
            (self.zeta / std::f64::consts::PI).powf(1.5) * (-self.zeta * r2).exp()
        }
        fn potential(&self, p: [f64; 3]) -> (f64, [f64; 3]) {
            let d: [f64; 3] = std::array::from_fn(|a| p[a] - self.centre[a]);
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let s = self.zeta.sqrt();
            let erf = 1.0 - erfc(s * r);
            let value = erf / r;
            let slope =
                2.0 * s / std::f64::consts::PI.sqrt() * (-s * s * r * r).exp() / r - erf / (r * r);
            (value, d.map(|x| slope * x / r))
        }
        /// Charge within radius `r`.
        fn enclosed(&self, r: f64) -> f64 {
            let s = self.zeta.sqrt();
            1.0 - erfc(s * r)
                - 2.0 * s / std::f64::consts::PI.sqrt() * r * (-self.zeta * r * r).exp()
        }
    }

    fn grid(ctx: &Ctx) -> Grid {
        Grid::new(ctx, [-6.2; 3], 0.4, [32, 32, 32]).unwrap()
    }

    fn ion() -> Ion {
        Ion {
            centre: [0.07, -0.05, 0.11],
            zeta: 1.0,
        }
    }

    #[test]
    fn the_convolution_is_the_free_space_potential_everywhere_in_the_box() {
        let ctx = Ctx::new();
        let grid = grid(&ctx);
        let ion = ion();
        let charge: Vec<f64> = (0..grid.len())
            .map(|j| ion.density(grid.point(j)))
            .collect();
        let potential = grid.convolve(&ctx, &charge).unwrap();
        let gradient = grid.convolve_gradient(&ctx, &charge).unwrap();
        let mut worst = (0.0_f64, 0.0_f64);
        for j in 0..grid.len() {
            let (value, field) = ion.potential(grid.point(j));
            worst.0 = worst.0.max((potential[j] - value).abs());
            for a in 0..3 {
                worst.1 = worst.1.max((gradient[a][j] - field[a]).abs());
            }
        }
        // Corners are 10.7 Bohr from the charge: no periodic image is seen.
        assert!(worst.0 < 1e-7 && worst.1 < 1e-7, "{worst:?}");
    }

    fn medium(grid: &Grid, ion: &Ion, switch: &Switch) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        // The cavity density: an exponential of the distance from the ion.
        let model = |p: [f64; 3]| -> (f64, [f64; 3]) {
            let d: [f64; 3] = std::array::from_fn(|a| p[a] - ion.centre[a]);
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let rho = 0.5 * (-2.0 * r).exp();
            (rho, d.map(|x| -2.0 * rho * x / r))
        };
        let mut eps = vec![0.0; grid.len()];
        let mut rhs = vec![0.0; grid.len()];
        let mut vacuum = vec![0.0; grid.len()];
        for j in 0..grid.len() {
            let p = grid.point(j);
            let (rho, grad) = model(p);
            let e = switch.permittivity(rho);
            let (phi, field) = ion.potential(p);
            eps[j] = e.value;
            vacuum[j] = phi;
            let dot: f64 = (0..3).map(|a| e.slope * grad[a] * field[a]).sum();
            rhs[j] = dot - 4.0 * std::f64::consts::PI * (e.value - 1.0) * ion.density(p);
        }
        (eps, rhs, vacuum)
    }

    fn controls() -> Controls {
        Controls {
            tolerance: 1e-11,
            relative: 0.0,
            max_iterations: 200,
        }
    }

    /// `½ ∫ Q(r)²/r² (1/ε(r) − 1) dr` by Simpson's rule: the exact energy of
    /// a spherical charge in a spherical dielectric (Gauss's law gives the
    /// displacement).
    fn radial(ion: &Ion, switch: &Switch) -> f64 {
        let (a, b, m) = (1e-6, 80.0, 400_000);
        let h = (b - a) / f64::from(m);
        let f = |r: f64| {
            let q = ion.enclosed(r);
            let rho = 0.5 * (-2.0 * r).exp();
            0.5 * q * q / (r * r) * (1.0 / switch.permittivity(rho).value - 1.0)
        };
        let mut sum = f(a) + f(b);
        for k in 1..m {
            let weight = if k % 2 == 1 { 4.0 } else { 2.0 };
            sum += weight * f(a + f64::from(k) * h);
        }
        // The tail beyond b, where the charge is whole and ε = ε₀.
        sum * h / 3.0 + 0.5 * (1.0 / switch.permittivity(0.0).value - 1.0) / b
    }

    #[test]
    fn an_ion_in_a_spherical_density_cavity_matches_gauss_law() {
        let ctx = Ctx::new();
        // Spacing 0.32 Bohr: relative error 2.7e-4 (9e-3 at 0.4, 3e-6 at
        // 0.2; see `Medium`).
        let grid = Grid::new(&ctx, [-6.24; 3], 0.32, [40, 40, 40]).unwrap();
        let ion = ion();
        let switch = Switch {
            rho_min: 1e-4,
            rho_max: 5e-3,
            permittivity: 78.3,
        };
        let (eps, rhs, vacuum) = medium(&grid, &ion, &switch);
        let solution = solve(
            &ctx,
            &grid,
            &Medium { permittivity: &eps },
            &rhs,
            &vacuum,
            &controls(),
            None,
        )
        .unwrap();
        let exact = radial(&ion, &switch);
        assert!(solution.converged, "{solution:?}");
        assert!(
            (solution.energy - exact).abs() < 1e-3 * exact.abs(),
            "{} against {exact}, {} iterations",
            solution.energy,
            solution.iterations
        );
        // Gauss: the polarisation charge is −(1 − 1/ε₀) of the ion's.
        let gauss = -(1.0 - 1.0 / 78.3);
        assert!(
            (solution.polarisation - gauss).abs() < 1e-3,
            "{}",
            solution.polarisation
        );
        // A warm start from the solution is already converged.
        let again = solve(
            &ctx,
            &grid,
            &Medium { permittivity: &eps },
            &rhs,
            &vacuum,
            &controls(),
            Some(&solution.source),
        )
        .unwrap();
        assert!(again.iterations <= 1, "{}", again.iterations);
        assert!((again.energy - solution.energy).abs() < 1e-10);
    }

    #[test]
    fn a_uniform_dielectric_scales_the_self_energy_and_vacuum_gives_zero() {
        let ctx = Ctx::new();
        let grid = grid(&ctx);
        let ion = ion();
        let eps0: f64 = 4.0;
        let eps = vec![eps0; grid.len()];
        let rhs: Vec<f64> = (0..grid.len())
            .map(|j| -4.0 * std::f64::consts::PI * (eps0 - 1.0) * ion.density(grid.point(j)))
            .collect();
        let vacuum: Vec<f64> = (0..grid.len())
            .map(|j| ion.potential(grid.point(j)).0)
            .collect();
        let solution = solve(
            &ctx,
            &grid,
            &Medium { permittivity: &eps },
            &rhs,
            &vacuum,
            &controls(),
            None,
        )
        .unwrap();
        let self_energy = 0.5 * (2.0 * ion.zeta / std::f64::consts::PI).sqrt();
        let exact = self_energy * (1.0 / eps0 - 1.0);
        assert!(solution.iterations <= 2, "{}", solution.iterations);
        assert!(
            (solution.energy - exact).abs() < 1e-7,
            "{} {exact}",
            solution.energy
        );

        let unit = Switch {
            rho_min: 1e-4,
            rho_max: 5e-3,
            permittivity: 1.0,
        };
        let (eps, rhs, vacuum) = medium(&grid, &ion, &unit);
        let vacuum_solution = solve(
            &ctx,
            &grid,
            &Medium { permittivity: &eps },
            &rhs,
            &vacuum,
            &controls(),
            None,
        )
        .unwrap();
        assert_eq!(vacuum_solution.iterations, 0);
        assert_eq!(vacuum_solution.energy.to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn a_dielectric_that_reaches_the_faces_is_refused() {
        let ctx = Ctx::new();
        let grid = grid(&ctx);
        let mut eps = vec![78.3; grid.len()];
        eps[0] = 40.0;
        let zero = vec![0.0; grid.len()];
        let error = solve(
            &ctx,
            &grid,
            &Medium { permittivity: &eps },
            &zero,
            &zero,
            &controls(),
            None,
        )
        .unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(Grid::new(&ctx, [0.0; 3], 0.4, [14, 32, 32]).is_err());
        assert!(Grid::new(&ctx, [0.0; 3], 0.4, [33, 32, 32]).is_err());
        assert_eq!(smooth_at_least(31), 32);
        assert_eq!(smooth_at_least(49), 50);
    }
}
