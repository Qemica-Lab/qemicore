//! The Hartree and exchange–correlation response of the potential to a
//! first-order density.
//!
//! The Hartree part is Poisson's equation for the change of the density with
//! its `G = 0` component dropped ([`crate::scf::hartree`]): at `q = Γ` that
//! component is the macroscopic field, which a displacement does not create
//! and an electric-field perturbation prescribes.
//!
//! The exchange–correlation part is the derivative of exactly the potential
//! [`crate::xc`] puts on the grid. For each spin (here the two equal halves
//! of an unpolarised density, core included) that potential is
//! `v = ∂e/∂ρ − ∇·h`, `h = 2 (∂e/∂σ_ss) ∇ρ_s + (∂e/∂σ_ss′) ∇ρ_s′`, with the
//! spectral gradient and divergence of the grid. Its change along a density
//! change `Δρ_s` (with `Δσ_ss′ = ∇ρ_s·∇Δρ_s′ + ∇Δρ_s·∇ρ_s′`) is
//!
//! `Δv = Δ(∂e/∂ρ) − ∇·Δh`,
//! `Δh = 2 Δ(∂e/∂σ_ss) ∇ρ_s + Δ(∂e/∂σ_ss′) ∇ρ_s′ + 2 (∂e/∂σ_ss) ∇Δρ_s + (∂e/∂σ_ss′) ∇Δρ_s′`,
//!
//! where every `Δ` of a derivative of `e` is the functional layer's analytic
//! directional derivative ([`Functional::linearize`], dual numbers, no finite
//! differences) and the reference coefficients are the ones it returns
//! beside it. For a local functional the gradient terms are absent. The
//! density change that enters is the valence one plus the change of the model
//! core density, which moves with an atom; the Hartree part sees the valence
//! change only.
//!
//! Grid points whose total density is below the functional layer's cutoff
//! carry no potential in the ground state and no response here.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_dft::functional::{DENSITY_CUTOFF, Density, Functional};
use rayon::prelude::*;

use crate::{
    basis::{Cell, DenseGrid, invalid},
    scf, xc,
};

/// Which parts of the response potential the cycle feeds back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// Hartree and exchange–correlation: density-functional perturbation
    /// theory proper.
    Full,
    /// Hartree only: the random-phase approximation with local fields.
    Hartree,
    /// Nothing: independent particles, one Sternheimer solve per state and
    /// no self-consistency. A diagnostic; its dielectric tensor is the
    /// sum-over-states one without local fields.
    Independent,
}

/// The ground-state density and what the exchange–correlation response
/// needs from it.
pub(crate) struct Response<'a> {
    functional: &'a dyn Functional,
    kernel: Kernel,
    cell: Cell,
    /// Spin density `ρ_s = (n + ρ_core)/2` of each point.
    spin: Vec<f64>,
    /// Its spectral gradient, for a gradient-corrected functional.
    gradient: Option<[Vec<f64>; 3]>,
}

impl<'a> Response<'a> {
    pub(crate) fn new(
        ctx: &Ctx,
        functional: &'a dyn Functional,
        kernel: Kernel,
        cell: &Cell,
        grid: &DenseGrid,
        density: &[f64],
        core: Option<&[f64]>,
    ) -> Result<Self> {
        if density.len() != grid.len() || core.is_some_and(|c| c.len() != grid.len()) {
            return Err(invalid(
                "pw.dfpt.density",
                "the ground-state density must have one value per grid point",
            ));
        }
        let spin: Vec<f64> = (0..grid.len())
            .map(|j| 0.5 * (density[j] + core.map_or(0.0, |c| c[j])))
            .collect();
        let gradient = if kernel == Kernel::Full && functional.needs_gradient() {
            Some(xc::gradient(ctx, cell, grid, &spin)?)
        } else {
            None
        };
        Ok(Self {
            functional,
            kernel,
            cell: *cell,
            spin,
            gradient,
        })
    }

    /// The kernel this response applies.
    pub(crate) fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// `(ΔV_Hxc, ΔV_xc)` on the grid for a valence density change `valence`
    /// and a core density change `core`.
    pub(crate) fn potential(
        &self,
        ctx: &Ctx,
        grid: &DenseGrid,
        valence: &[f64],
        core: Option<&[f64]>,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let n = grid.len();
        if self.kernel == Kernel::Independent {
            return Ok((vec![0.0; n], vec![0.0; n]));
        }
        let (hartree, _) = scf::hartree(ctx, &self.cell, grid, valence)?;
        if self.kernel == Kernel::Hartree {
            return Ok((hartree, vec![0.0; n]));
        }
        let change = self.exchange_correlation(ctx, grid, valence, core)?;
        let total = hartree.iter().zip(&change).map(|(a, b)| a + b).collect();
        Ok((total, change))
    }

    /// The exchange–correlation part alone.
    pub(crate) fn exchange_correlation(
        &self,
        ctx: &Ctx,
        grid: &DenseGrid,
        valence: &[f64],
        core: Option<&[f64]>,
    ) -> Result<Vec<f64>> {
        ctx.check_cancelled()?;
        let n = grid.len();
        if valence.len() != n || core.is_some_and(|c| c.len() != n) {
            return Err(invalid(
                "pw.dfpt.density",
                "a density change must have one value per grid point",
            ));
        }
        let delta: Vec<f64> = (0..n)
            .map(|j| 0.5 * (valence[j] + core.map_or(0.0, |c| c[j])))
            .collect();
        let delta_gradient = match &self.gradient {
            Some(_) => Some(xc::gradient(ctx, &self.cell, grid, &delta)?),
            None => None,
        };
        let at = |field: &Option<[Vec<f64>; 3]>, j: usize| -> [f64; 3] {
            field
                .as_ref()
                .map_or([0.0; 3], |g| [g[0][j], g[1][j], g[2][j]])
        };
        let dot = |a: [f64; 3], b: [f64; 3]| (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
        // Per point: the change of ∂e/∂ρ_α and the change of h_α.
        let points: Vec<(f64, [f64; 3])> = (0..n)
            .into_par_iter()
            .map(|j| -> Result<(f64, [f64; 3])> {
                let rho = self.spin[j];
                if 2.0 * rho < DENSITY_CUTOFF {
                    return Ok((0.0, [0.0; 3]));
                }
                let g = at(&self.gradient, j);
                let dg = at(&delta_gradient, j);
                let sigma = dot(g, g);
                let dsigma = 2.0 * dot(g, dg);
                let density = Density {
                    rho_alpha: rho,
                    rho_beta: rho,
                    sigma_aa: sigma,
                    sigma_ab: sigma,
                    sigma_bb: sigma,
                };
                let direction = Density {
                    rho_alpha: delta[j],
                    rho_beta: delta[j],
                    sigma_aa: dsigma,
                    sigma_ab: dsigma,
                    sigma_bb: dsigma,
                };
                let action = self.functional.linearize(&density, &direction)?;
                let (v, dv) = (action.potential, action.change);
                let h: [f64; 3] = std::array::from_fn(|a| {
                    (2.0 * dv.v_sigma_aa + dv.v_sigma_ab) * g[a]
                        + (2.0 * v.v_sigma_aa + v.v_sigma_ab) * dg[a]
                });
                Ok((dv.v_rho_alpha, h))
            })
            .collect::<Result<_>>()?;
        let mut out: Vec<f64> = points.iter().map(|p| p.0).collect();
        if self.gradient.is_some() {
            let field: [Vec<f64>; 3] =
                std::array::from_fn(|a| points.iter().map(|p| p.1[a]).collect());
            let div = divergence(ctx, &self.cell, grid, &field)?;
            for (o, d) in out.iter_mut().zip(&div) {
                *o -= d;
            }
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err(qemicore_common::QError::Numeric {
                operation: "qemicore_pw::dfpt::kernel".into(),
                message: format!(
                    "{} returned a nonfinite exchange-correlation response on the grid",
                    self.functional.name()
                ),
            });
        }
        Ok(out)
    }
}

/// Fourier coefficients `f(G) = (1/N) Σ_j f(r_j) e^{−iG·r_j}` of a complex
/// field.
pub(crate) fn forward(ctx: &Ctx, grid: &DenseGrid, field: &[[f64; 2]]) -> Result<Vec<[f64; 2]>> {
    let mut out = grid.transform(ctx, field, qemicore_tensor::fft::Direction::Forward)?;
    let scale = 1.0 / grid.len() as f64;
    for z in &mut out {
        z[0] *= scale;
        z[1] *= scale;
    }
    Ok(out)
}

/// `Σ_G f(G) e^{iG·r_j}` of complex coefficients.
pub(crate) fn inverse(
    ctx: &Ctx,
    grid: &DenseGrid,
    coefficients: &[[f64; 2]],
) -> Result<Vec<[f64; 2]>> {
    let mut out = grid.transform(ctx, coefficients, qemicore_tensor::fft::Direction::Inverse)?;
    let scale = grid.len() as f64;
    for z in &mut out {
        z[0] *= scale;
        z[1] *= scale;
    }
    Ok(out)
}

/// The changes of `∂e/∂ρ_α` and of `h_α` at one grid point, real and
/// imaginary parts.
type ModulatedPoint = ([f64; 2], [[f64; 2]; 3]);

/// The response to a density change modulated by the phonon wave vector:
/// every field here is the lattice-periodic factor `f(r)` of `e^{iq·r} f(r)`,
/// complex, and `wave` is the Cartesian `q`. Gradients and divergences are
/// those of the whole modulated field, `(∇ + iq)`, with the grid's Nyquist
/// planes masked as in [`crate::xc`], and Poisson's equation is solved with
/// `4π/|q+G|²`, keeping `G = 0` unless `q + G` vanishes. At `q = 0` and a
/// real change this is [`Response::potential`] to rounding.
impl Response<'_> {
    /// `(ΔV_Hxc, ΔV_xc)` for a complex valence change and core change.
    pub(crate) fn modulated_potential(
        &self,
        ctx: &Ctx,
        grid: &DenseGrid,
        q: [f64; 3],
        valence: &[[f64; 2]],
        core: Option<&[[f64; 2]]>,
    ) -> Result<(Vec<[f64; 2]>, Vec<[f64; 2]>)> {
        self.modulated_potential_with(ctx, grid, q, valence, core, true)
    }

    /// As [`Self::modulated_potential`], with the Hartree term of `G = 0`
    /// (the component at `q` itself, the macroscopic field) kept only when
    /// `macroscopic` is set. Without it the response is that of
    /// short-circuit electrical boundary conditions, in which the
    /// long-wavelength multipoles of the charge response are defined (Royo
    /// and Stengel 2019).
    pub(crate) fn modulated_potential_with(
        &self,
        ctx: &Ctx,
        grid: &DenseGrid,
        q: [f64; 3],
        valence: &[[f64; 2]],
        core: Option<&[[f64; 2]]>,
        macroscopic: bool,
    ) -> Result<(Vec<[f64; 2]>, Vec<[f64; 2]>)> {
        let n = grid.len();
        if self.kernel == Kernel::Independent {
            return Ok((vec![[0.0; 2]; n], vec![[0.0; 2]; n]));
        }
        let mut coefficients = forward(ctx, grid, valence)?;
        for (index, z) in coefficients.iter_mut().enumerate() {
            let m = grid.frequency()[index];
            let k = self
                .cell
                .reciprocal(std::array::from_fn(|a| f64::from(m[a]) + q[a]));
            let k2 = (k[0] * k[0] + k[1] * k[1]) + k[2] * k[2];
            let factor = if k2 > 0.0 && (macroscopic || m != [0; 3]) {
                4.0 * std::f64::consts::PI / k2
            } else {
                0.0
            };
            z[0] *= factor;
            z[1] *= factor;
        }
        let hartree = inverse(ctx, grid, &coefficients)?;
        if self.kernel == Kernel::Hartree {
            return Ok((hartree, vec![[0.0; 2]; n]));
        }
        let change = self.modulated_exchange_correlation(ctx, grid, q, valence, core)?;
        let total = hartree
            .iter()
            .zip(&change)
            .map(|(a, b)| [a[0] + b[0], a[1] + b[1]])
            .collect();
        Ok((total, change))
    }

    /// `(∇ + iq) f` of a complex periodic factor, per Cartesian axis.
    fn modulated_gradient(
        &self,
        ctx: &Ctx,
        grid: &DenseGrid,
        wave: [f64; 3],
        field: &[[f64; 2]],
    ) -> Result<[Vec<[f64; 2]>; 3]> {
        let coefficients = forward(ctx, grid, field)?;
        let mut out: [Vec<[f64; 2]>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (axis, slot) in out.iter_mut().enumerate() {
            let scaled: Vec<[f64; 2]> = coefficients
                .iter()
                .enumerate()
                .map(|(index, z)| {
                    let g = grid.derivative(&self.cell, index)[axis] + wave[axis];
                    [-g * z[1], g * z[0]]
                })
                .collect();
            *slot = inverse(ctx, grid, &scaled)?;
        }
        Ok(out)
    }

    /// The exchange–correlation part alone, for a complex change: the
    /// kernel is real-linear, so its real and imaginary parts are linearised
    /// separately about the same ground state.
    #[allow(clippy::too_many_lines)] // The pointwise linearisation of both parts and the divergence.
    pub(crate) fn modulated_exchange_correlation(
        &self,
        ctx: &Ctx,
        grid: &DenseGrid,
        q: [f64; 3],
        valence: &[[f64; 2]],
        core: Option<&[[f64; 2]]>,
    ) -> Result<Vec<[f64; 2]>> {
        ctx.check_cancelled()?;
        let n = grid.len();
        if valence.len() != n || core.is_some_and(|c| c.len() != n) {
            return Err(invalid(
                "pw.dfpt.density",
                "a density change must have one value per grid point",
            ));
        }
        let wave = self.cell.reciprocal(q);
        let delta: Vec<[f64; 2]> = (0..n)
            .map(|j| {
                let c = core.map_or([0.0; 2], |c| c[j]);
                [0.5 * (valence[j][0] + c[0]), 0.5 * (valence[j][1] + c[1])]
            })
            .collect();
        let delta_gradient = match &self.gradient {
            Some(_) => Some(self.modulated_gradient(ctx, grid, wave, &delta)?),
            None => None,
        };
        let at = |field: &Option<[Vec<f64>; 3]>, j: usize| -> [f64; 3] {
            field
                .as_ref()
                .map_or([0.0; 3], |g| [g[0][j], g[1][j], g[2][j]])
        };
        let part = |field: &Option<[Vec<[f64; 2]>; 3]>, j: usize, c: usize| -> [f64; 3] {
            field
                .as_ref()
                .map_or([0.0; 3], |g| [g[0][j][c], g[1][j][c], g[2][j][c]])
        };
        let dot = |a: [f64; 3], b: [f64; 3]| (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
        // Per point: the change of ∂e/∂ρ_α and the change of h_α, real and
        // imaginary parts.
        let points: Vec<ModulatedPoint> = (0..n)
            .into_par_iter()
            .map(|j| -> Result<ModulatedPoint> {
                let rho = self.spin[j];
                if 2.0 * rho < DENSITY_CUTOFF {
                    return Ok(([0.0; 2], [[0.0; 2]; 3]));
                }
                let g = at(&self.gradient, j);
                let sigma = dot(g, g);
                let density = Density {
                    rho_alpha: rho,
                    rho_beta: rho,
                    sigma_aa: sigma,
                    sigma_ab: sigma,
                    sigma_bb: sigma,
                };
                let mut potential = [0.0; 2];
                let mut h = [[0.0; 2]; 3];
                for c in 0..2 {
                    let dg = part(&delta_gradient, j, c);
                    let dsigma = 2.0 * dot(g, dg);
                    let direction = Density {
                        rho_alpha: delta[j][c],
                        rho_beta: delta[j][c],
                        sigma_aa: dsigma,
                        sigma_ab: dsigma,
                        sigma_bb: dsigma,
                    };
                    let action = self.functional.linearize(&density, &direction)?;
                    let (v, dv) = (action.potential, action.change);
                    potential[c] = dv.v_rho_alpha;
                    for a in 0..3 {
                        h[a][c] = (2.0 * dv.v_sigma_aa + dv.v_sigma_ab) * g[a]
                            + (2.0 * v.v_sigma_aa + v.v_sigma_ab) * dg[a];
                    }
                }
                Ok((potential, h))
            })
            .collect::<Result<_>>()?;
        let mut out: Vec<[f64; 2]> = points.iter().map(|p| p.0).collect();
        if self.gradient.is_some() {
            let mut total = vec![[0.0, 0.0]; n];
            for (axis, &shift) in wave.iter().enumerate() {
                let component: Vec<[f64; 2]> = points.iter().map(|p| p.1[axis]).collect();
                let coefficients = forward(ctx, grid, &component)?;
                for (index, (t, z)) in total.iter_mut().zip(&coefficients).enumerate() {
                    let g = grid.derivative(&self.cell, index)[axis] + shift;
                    t[0] -= g * z[1];
                    t[1] += g * z[0];
                }
            }
            let divergence = inverse(ctx, grid, &total)?;
            for (o, d) in out.iter_mut().zip(&divergence) {
                o[0] -= d[0];
                o[1] -= d[1];
            }
        }
        if out.iter().flatten().any(|v| !v.is_finite()) {
            return Err(qemicore_common::QError::Numeric {
                operation: "qemicore_pw::dfpt::kernel".into(),
                message: format!(
                    "{} returned a nonfinite exchange-correlation response on the grid",
                    self.functional.name()
                ),
            });
        }
        Ok(out)
    }
}

/// The spectral divergence of [`crate::xc`], Nyquist planes masked.
fn divergence(ctx: &Ctx, cell: &Cell, grid: &DenseGrid, field: &[Vec<f64>; 3]) -> Result<Vec<f64>> {
    let mut total = vec![[0.0, 0.0]; grid.len()];
    for (axis, component) in field.iter().enumerate() {
        let coefficients = grid.to_reciprocal(ctx, component)?;
        for (index, (t, z)) in total.iter_mut().zip(&coefficients).enumerate() {
            let g = grid.derivative(cell, index)[axis];
            t[0] -= g * z[1];
            t[1] += g * z[0];
        }
    }
    grid.to_real(ctx, &total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::units::Length;
    use qemicore_dft::functional::{lda::Svwn, pbe::Pbe};
    use qemicore_pbc::Lattice;

    /// A smooth positive density with a localised "core", and a smooth change.
    fn fields(cell: &Cell, grid: &DenseGrid) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let dims = grid.dims();
        let mut density = Vec::new();
        let mut core = Vec::new();
        let mut change = Vec::new();
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let f = [
                        i as f64 / dims[0] as f64,
                        j as f64 / dims[1] as f64,
                        k as f64 / dims[2] as f64,
                    ];
                    let r = cell.position([f[0], f[1], f[2]]);
                    let t = std::f64::consts::TAU;
                    density.push(
                        0.05 + 0.02 * (t * f[0]).cos() * (t * f[1]).sin() + 0.01 * (t * f[2]).cos(),
                    );
                    let d2 = (r[0] - 2.0).powi(2) + (r[1] - 2.0).powi(2) + (r[2] - 2.0).powi(2);
                    core.push(0.05 * (-d2).exp());
                    change.push(0.004 * (t * (f[0] + f[2])).sin() - 0.002 * (t * f[1]).cos());
                }
            }
        }
        (density, core, change)
    }

    /// At `q = 0` the modulated response of a complex change is the real
    /// response of its two parts; at `q ≠ 0` it is linear over complex
    /// scalars, which the real-linear construction must preserve.
    #[test]
    fn the_modulated_response_reduces_to_the_real_one_and_is_complex_linear() {
        let ctx = Ctx::new();
        let cell = Cell::new(
            Lattice::new(
                [[6.0, 0.0, 0.0], [0.5, 6.5, 0.0], [0.0, 0.3, 7.0]].map(|v| v.map(Length::bohr)),
            )
            .unwrap(),
        );
        let grid = DenseGrid::new(&ctx, &cell, &cell, 2.0).unwrap();
        let (density, core, change) = fields(&cell, &grid);
        let other: Vec<f64> = change.iter().rev().map(|x| 0.7 * x).collect();
        let complex: Vec<[f64; 2]> = change.iter().zip(&other).map(|(&a, &b)| [a, b]).collect();
        let core_change: Vec<[f64; 2]> = complex.iter().map(|z| [0.3 * z[0], 0.3 * z[1]]).collect();
        for functional in [&Svwn as &dyn Functional, &Pbe] {
            let response = Response::new(
                &ctx,
                functional,
                Kernel::Full,
                &cell,
                &grid,
                &density,
                Some(&core),
            )
            .unwrap();
            let (modulated, _) = response
                .modulated_potential(&ctx, &grid, [0.0; 3], &complex, Some(&core_change))
                .unwrap();
            let real_core: Vec<f64> = core_change.iter().map(|z| z[0]).collect();
            let imaginary_core: Vec<f64> = core_change.iter().map(|z| z[1]).collect();
            let (re, _) = response
                .potential(&ctx, &grid, &change, Some(&real_core))
                .unwrap();
            let (im, _) = response
                .potential(&ctx, &grid, &other, Some(&imaginary_core))
                .unwrap();
            let scale = re.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            for j in 0..grid.len() {
                assert!((modulated[j][0] - re[j]).abs() < 1e-11 * scale);
                assert!((modulated[j][1] - im[j]).abs() < 1e-11 * scale);
            }
            // i times the change gives i times the response at q ≠ 0.
            let q = [0.25, -0.5, 0.125];
            let rotated: Vec<[f64; 2]> = complex.iter().map(|z| [-z[1], z[0]]).collect();
            let rotated_core: Vec<[f64; 2]> = core_change.iter().map(|z| [-z[1], z[0]]).collect();
            let (a, _) = response
                .modulated_potential(&ctx, &grid, q, &complex, Some(&core_change))
                .unwrap();
            let (b, _) = response
                .modulated_potential(&ctx, &grid, q, &rotated, Some(&rotated_core))
                .unwrap();
            for j in 0..grid.len() {
                assert!((b[j][0] + a[j][1]).abs() < 1e-11 * scale);
                assert!((b[j][1] - a[j][0]).abs() < 1e-11 * scale);
            }
        }
    }

    #[test]
    fn the_response_is_the_derivative_of_the_grid_potential() {
        let ctx = Ctx::new();
        let cell = Cell::new(
            Lattice::new(
                [[6.0, 0.0, 0.0], [0.5, 6.5, 0.0], [0.0, 0.3, 7.0]].map(|v| v.map(Length::bohr)),
            )
            .unwrap(),
        );
        let grid = DenseGrid::new(&ctx, &cell, &cell, 2.0).unwrap();
        let (density, core, change) = fields(&cell, &grid);
        let core_change: Vec<f64> = change.iter().map(|x| 0.3 * x).collect();
        for functional in [&Svwn as &dyn Functional, &Pbe] {
            let response = Response::new(
                &ctx,
                functional,
                Kernel::Full,
                &cell,
                &grid,
                &density,
                Some(&core),
            )
            .unwrap();
            let analytic = response
                .exchange_correlation(&ctx, &grid, &change, Some(&core_change))
                .unwrap();
            let h = 1e-3;
            let at = |s: f64| {
                let rho: Vec<f64> = density
                    .iter()
                    .zip(&change)
                    .map(|(a, b)| a + s * b)
                    .collect();
                let c: Vec<f64> = core
                    .iter()
                    .zip(&core_change)
                    .map(|(a, b)| a + s * b)
                    .collect();
                xc::evaluate(&ctx, functional, &cell, &grid, &[rho], Some(&c))
                    .unwrap()
                    .potential
                    .remove(0)
            };
            let (p1, m1, p2, m2) = (at(h), at(-h), at(2.0 * h), at(-2.0 * h));
            let mut worst = 0.0_f64;
            let mut scale = 0.0_f64;
            for j in 0..grid.len() {
                let numeric = (8.0 * (p1[j] - m1[j]) - (p2[j] - m2[j])) / (12.0 * h);
                worst = worst.max((numeric - analytic[j]).abs());
                scale = scale.max(analytic[j].abs());
            }
            println!("{}: worst {worst:e} of {scale:e}", functional.name());
            assert!(
                worst < 1e-7 * scale,
                "{}: {worst} vs {scale}",
                functional.name()
            );
        }
    }
}
