//! Two-component spinors on one plane-wave sphere and the Hamiltonian of a
//! spin-dependent local potential, applied by FFT.
//!
//! # Layout
//!
//! A spinor band at one k point is one coefficient vector of length `2 N_pw`:
//! the spin-up components over the sphere of [`KBlock::sphere`], then the
//! spin-down components over the same sphere. Its norm is the sum over both.
//!
//! # The operator
//!
//! Without spin–orbit coupling the kinetic and nonlocal pseudopotential terms
//! do not act on spin, and the local potential is a Hermitian 2×2 matrix at
//! each grid point,
//!
//! `V(r) = v(r) 1 + B(r)·σ = [[v + B_z, B_x − i B_y], [B_x + i B_y, v − B_z]]`,
//!
//! with `v` the scalar potential (ionic local, Hartree, and the spin-averaged
//! exchange–correlation potential) and `B` the exchange–correlation magnetic
//! field, both real fields on the dense grid ([`SpinPotential`]). [`apply`]
//! transforms both components of a band to real space, multiplies by the
//! matrix point by point, transforms back, and adds the kinetic and nonlocal
//! terms of [`crate::hamiltonian`] to each component separately: four
//! transforms per band where a collinear band needs two.
//!
//! [`dense`] builds the same operator as an explicit `2N_pw × 2N_pw` matrix by
//! another route — the two diagonal blocks are the collinear dense matrices of
//! `v ± B_z`, the off-diagonal blocks the Fourier coefficients of
//! `B_x ∓ i B_y` looked up at `G − G'` — so the FFT path has something to be
//! checked against.
//!
//! # Densities
//!
//! The spin-density matrix `n_αβ(r) = Σ w ψ_α(r) ψ_β*(r)` is carried as the
//! charge and the magnetisation vector,
//!
//! `n = |ψ↑|² + |ψ↓|²`, `m_x = 2 Re ψ↑*ψ↓`, `m_y = 2 Im ψ↑*ψ↓`,
//! `m_z = |ψ↑|² − |ψ↓|²` (weighted sums over bands),
//!
//! so that `⟨ψ|B·σ|ψ⟩ = ∫ B·m` and the band energy holds `∫(v n + B·m)`.
//!
//! # Spin–orbit coupling
//!
//! With fully relativistic species the nonlocal term is no longer the same on
//! both components: [`apply_with_orbit`] and [`dense_with_orbit`] add the
//! spin–orbit part of [`super::orbit`], `Σ_a K_a σ_a`, through the same
//! projector columns, after the spin-independent part has acted on each
//! component. [`apply`] and [`dense`] are those with no spin–orbit part.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{complex::Complex, dense::Matrix, fft::Direction};
use rayon::prelude::*;

use super::orbit::SpinOrbit;
use crate::{
    basis::{DenseGrid, Sphere, invalid},
    hamiltonian::{self, KBlock},
};

/// The local potential of a spinor Hamiltonian: the scalar part and the
/// magnetic field `B` that multiplies the Pauli matrices, each a real field
/// on the dense grid in Hartree.
#[derive(Debug, Clone, PartialEq)]
pub struct SpinPotential {
    /// `v(r)`, which acts alike on both components.
    pub scalar: Vec<f64>,
    /// `B_x, B_y, B_z`, Cartesian.
    pub field: [Vec<f64>; 3],
}

impl SpinPotential {
    /// A potential with no magnetic field.
    #[must_use]
    pub fn scalar(scalar: Vec<f64>) -> Self {
        let n = scalar.len();
        Self {
            scalar,
            field: [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
        }
    }

    fn check(&self, grid: &DenseGrid) -> Result<()> {
        let n = grid.len();
        let shaped = self.scalar.len() == n && self.field.iter().all(|f| f.len() == n);
        let finite = self
            .scalar
            .iter()
            .chain(self.field.iter().flatten())
            .all(|v| v.is_finite());
        if shaped && finite {
            Ok(())
        } else {
            Err(invalid(
                "pw.potential",
                "the scalar potential and the three field components must each have one finite value per grid point",
            ))
        }
    }
}

/// One component's coefficients placed on the grid and taken to real space
/// by the normalised inverse transform.
pub(crate) fn to_real(
    ctx: &Ctx,
    grid: &DenseGrid,
    sphere: &Sphere,
    coefficients: &[Complex],
) -> Result<Vec<[f64; 2]>> {
    let mut field = vec![[0.0, 0.0]; grid.len()];
    for (c, &index) in coefficients.iter().zip(sphere.grid_index()) {
        field[index] = c.to_pair();
    }
    grid.transform(ctx, &field, Direction::Inverse)
}

/// `Σ_pq |p⟩ D_pq ⟨q|c⟩` added into `out`, for one spin component.
fn add_nonlocal(block: &KBlock, component: &[Complex], out: &mut [Complex]) {
    let projections = block.project(component);
    for (p, column) in block.projectors().iter().enumerate() {
        let mut weight = Complex::ZERO;
        for &(q, d) in block.coupling(p) {
            weight += projections[q].scale(d);
        }
        if weight.re != 0.0 || weight.im != 0.0 {
            for (o, value) in out.iter_mut().zip(&column.values) {
                *o += *value * weight;
            }
        }
    }
}

/// `V_SO (u, d)` added into the two output components.
fn add_orbit(
    block: &KBlock,
    orbit: &SpinOrbit,
    up: &[Complex],
    down: &[Complex],
    out_up: &mut [Complex],
    out_down: &mut [Complex],
) {
    let weights = orbit.weights(&block.project(up), &block.project(down));
    for (column, [w_up, w_down]) in block.projectors().iter().zip(weights) {
        for (out, w) in [(&mut *out_up, w_up), (&mut *out_down, w_down)] {
            if w.re != 0.0 || w.im != 0.0 {
                for (o, value) in out.iter_mut().zip(&column.values) {
                    *o += *value * w;
                }
            }
        }
    }
}

fn check_orbit(block: &KBlock, orbit: Option<&SpinOrbit>) -> Result<()> {
    match orbit {
        Some(orbit) if !orbit.matches(block) => Err(invalid(
            "pw.spin_orbit",
            "the spin–orbit couplings were built for other atoms than the block's projectors",
        )),
        _ => Ok(()),
    }
}

fn apply_one(
    ctx: &Ctx,
    grid: &DenseGrid,
    block: &KBlock,
    potential: &SpinPotential,
    orbit: Option<&SpinOrbit>,
    band: &[Complex],
) -> Result<Vec<Complex>> {
    let sphere = block.sphere();
    let size = sphere.len();
    if band.len() != 2 * size {
        return Err(invalid(
            "pw.bands",
            "a spinor band must have two coefficients per plane wave, spin up then spin down",
        ));
    }
    let (up, down) = band.split_at(size);
    let mut u = to_real(ctx, grid, sphere, up)?;
    let mut d = to_real(ctx, grid, sphere, down)?;
    let [bx, by, bz] = &potential.field;
    for (j, (a, b)) in u.iter_mut().zip(d.iter_mut()).enumerate() {
        let (v, x, y, z) = (potential.scalar[j], bx[j], by[j], bz[j]);
        let (ar, ai, br, bi) = (a[0], a[1], b[0], b[1]);
        // (v + B_z) u + (B_x − i B_y) d
        let up_image = [
            (v + z) * ar + x * br + y * bi,
            (v + z) * ai + x * bi - y * br,
        ];
        // (B_x + i B_y) u + (v − B_z) d
        let down_image = [
            x * ar - y * ai + (v - z) * br,
            x * ai + y * ar + (v - z) * bi,
        ];
        *a = up_image;
        *b = down_image;
    }
    let back_up = grid.transform(ctx, &u, Direction::Forward)?;
    let back_down = grid.transform(ctx, &d, Direction::Forward)?;
    let mut out = Vec::with_capacity(2 * size);
    for (back, component) in [(&back_up, up), (&back_down, down)] {
        out.extend(
            sphere
                .grid_index()
                .iter()
                .zip(component)
                .zip(sphere.kinetic())
                .map(|((&index, c), &t)| Complex::from_pair(back[index]) + c.scale(t)),
        );
    }
    let (out_up, out_down) = out.split_at_mut(size);
    add_nonlocal(block, up, out_up);
    add_nonlocal(block, down, out_down);
    if let Some(orbit) = orbit {
        add_orbit(block, orbit, up, down, out_up, out_down);
    }
    Ok(out)
}

/// Apply the spinor Hamiltonian `T + V_nl + v + B·σ` at the k point of
/// `block` to a set of spinor bands (layout in the module documentation).
///
/// Bands are processed independently and returned in input order, so the
/// result is bitwise independent of the thread count.
///
/// # Errors
/// Refuses fields or bands of the wrong length or with nonfinite values,
/// memory exhaustion in the transforms, and cancellation.
pub fn apply(
    ctx: &Ctx,
    grid: &DenseGrid,
    block: &KBlock,
    potential: &SpinPotential,
    bands: &[Vec<Complex>],
) -> Result<Vec<Vec<Complex>>> {
    apply_with_orbit(ctx, grid, block, potential, None, bands)
}

/// As [`apply`], with the spin–orbit part of fully relativistic projectors
/// added when `orbit` is given; `None` is [`apply`] exactly.
///
/// # Errors
/// As [`apply`]; also refuses couplings built for other atoms than the
/// block's projectors.
pub fn apply_with_orbit(
    ctx: &Ctx,
    grid: &DenseGrid,
    block: &KBlock,
    potential: &SpinPotential,
    orbit: Option<&SpinOrbit>,
    bands: &[Vec<Complex>],
) -> Result<Vec<Vec<Complex>>> {
    ctx.check_cancelled()?;
    potential.check(grid)?;
    check_orbit(block, orbit)?;
    bands
        .par_iter()
        .map(|band| apply_one(ctx, grid, block, potential, orbit, band))
        .collect()
}

/// The spinor Hamiltonian as an explicit Hermitian `2N_pw × 2N_pw` matrix,
/// spin-up rows and columns first.
///
/// # Errors
/// Refuses more than [`hamiltonian::DENSE_CEILING`] plane waves, malformed
/// fields, memory exhaustion and cancellation.
pub fn dense(
    ctx: &Ctx,
    grid: &DenseGrid,
    block: &KBlock,
    potential: &SpinPotential,
) -> Result<Matrix<Complex>> {
    dense_with_orbit(ctx, grid, block, potential, None)
}

/// As [`dense`], with the matrix elements
/// `Σ_pq ⟨G σ|p⟩ M_{pσ,qσ'} ⟨q|G' σ'⟩` of the spin–orbit part added when
/// `orbit` is given.
///
/// # Errors
/// As [`dense`]; also refuses couplings built for other atoms.
pub fn dense_with_orbit(
    ctx: &Ctx,
    grid: &DenseGrid,
    block: &KBlock,
    potential: &SpinPotential,
    orbit: Option<&SpinOrbit>,
) -> Result<Matrix<Complex>> {
    ctx.check_cancelled()?;
    potential.check(grid)?;
    check_orbit(block, orbit)?;
    let [bx, by, bz] = &potential.field;
    let plus: Vec<f64> = potential
        .scalar
        .iter()
        .zip(bz)
        .map(|(v, z)| v + z)
        .collect();
    let minus: Vec<f64> = potential
        .scalar
        .iter()
        .zip(bz)
        .map(|(v, z)| v - z)
        .collect();
    let upper = hamiltonian::dense(ctx, grid, block, &plus)?;
    let lower = hamiltonian::dense(ctx, grid, block, &minus)?;
    let x = grid.to_reciprocal(ctx, bx)?;
    let y = grid.to_reciprocal(ctx, by)?;
    let sphere = block.sphere();
    let n = sphere.len();
    let mut matrix = Matrix::<Complex>::zeros_budgeted(ctx, 2 * n, 2 * n)?;
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..n {
            matrix.set(i, j, upper.get(i, j));
            matrix.set(n + i, n + j, lower.get(i, j));
            let a = sphere.modes()[i];
            let b = sphere.modes()[j];
            let index = grid.index_of([a[0] - b[0], a[1] - b[1], a[2] - b[2]]);
            let bx = Complex::from_pair(x[index]);
            let iby = Complex::I * Complex::from_pair(y[index]);
            // ⟨G_i↑|B_x − i B_y|G_j↓⟩ and ⟨G_i↓|B_x + i B_y|G_j↑⟩.
            matrix.set(i, n + j, bx - iby);
            matrix.set(n + i, j, bx + iby);
        }
    }
    if let Some(orbit) = orbit {
        let columns = block.projectors();
        for i in 0..n {
            ctx.check_cancelled()?;
            for j in 0..n {
                let mut block_sum = [[Complex::ZERO; 2]; 2];
                for (p, column) in columns.iter().enumerate() {
                    for &(q, a) in orbit.row(p) {
                        let pair = column.values[i] * columns[q].values[j].conj();
                        for (from, row) in block_sum.iter_mut().enumerate() {
                            for (to, sum) in row.iter_mut().enumerate() {
                                *sum += pair * SpinOrbit::element(a, from, to);
                            }
                        }
                    }
                }
                for (from, row) in block_sum.iter().enumerate() {
                    for (to, sum) in row.iter().enumerate() {
                        let (r, c) = (from * n + i, to * n + j);
                        matrix.set(r, c, matrix.get(r, c) + *sum);
                    }
                }
            }
        }
        // Equal in exact arithmetic; made exactly Hermitian for eigensolvers.
        for r in 0..2 * n {
            for c in 0..r {
                let value = (matrix.get(r, c) + matrix.get(c, r).conj()).scale(0.5);
                matrix.set(r, c, value);
                matrix.set(c, r, value.conj());
            }
            matrix.set(r, r, Complex::real(matrix.get(r, r).re));
        }
    }
    Ok(matrix)
}

/// What the spinor bands of one k point add to the state.
pub(crate) struct SpinorSums {
    pub(crate) density: Vec<f64>,
    pub(crate) magnetisation: [Vec<f64>; 3],
    pub(crate) kinetic: f64,
    pub(crate) nonlocal: f64,
}

/// Charge, magnetisation, kinetic and nonlocal energy of the spinor bands of
/// one k point, each band weighted by `weights` (k weight × occupation).
pub(crate) fn band_sums(
    ctx: &Ctx,
    grid: &DenseGrid,
    volume: f64,
    block: &KBlock,
    orbit: Option<&SpinOrbit>,
    bands: &[Vec<Complex>],
    weights: &[f64],
) -> Result<SpinorSums> {
    let sphere = block.sphere();
    let size = sphere.len();
    let n = grid.len();
    let scale = n as f64;
    let mut density = vec![0.0; n];
    let mut magnetisation = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let (mut kinetic, mut nonlocal) = (0.0, 0.0);
    for (band, &weight) in bands.iter().zip(weights) {
        if weight == 0.0 {
            continue;
        }
        ctx.check_cancelled()?;
        let (up, down) = band.split_at(size);
        let u = to_real(ctx, grid, sphere, up)?;
        let d = to_real(ctx, grid, sphere, down)?;
        let factor = weight / volume * scale * scale;
        let [mx, my, mz] = &mut magnetisation;
        for j in 0..n {
            let (a, b) = (u[j], d[j]);
            let uu = a[0] * a[0] + a[1] * a[1];
            let dd = b[0] * b[0] + b[1] * b[1];
            // u* d = (a_r − i a_i)(b_r + i b_i)
            let re = a[0] * b[0] + a[1] * b[1];
            let im = a[0] * b[1] - a[1] * b[0];
            density[j] += factor * (uu + dd);
            mx[j] += factor * 2.0 * re;
            my[j] += factor * 2.0 * im;
            mz[j] += factor * (uu - dd);
        }
        let mut band_kinetic = 0.0;
        for (component, t) in band
            .iter()
            .zip(sphere.kinetic().iter().chain(sphere.kinetic()))
        {
            band_kinetic += component.norm_sqr() * t;
        }
        kinetic += weight * band_kinetic;
        let (p_up, p_down) = (block.project(up), block.project(down));
        let orbit_energy = orbit.map_or(0.0, |o| o.energy(&p_up, &p_down));
        nonlocal +=
            weight * (block.nonlocal_energy(&p_up) + block.nonlocal_energy(&p_down) + orbit_energy);
    }
    Ok(SpinorSums {
        density,
        magnetisation,
        kinetic,
        nonlocal,
    })
}

/// The coefficient with which every projector column enters `V_nl ψ` for
/// each component of the spinor `(up, down)`: `Σ_q D_pq ⟨q|ψ_σ⟩` plus, with
/// spin–orbit coupling, the column's weight in `V_SO ψ`. The nonlocal
/// energy is `Σ_p Σ_σ Re[⟨p|ψ_σ⟩* c_σp]`, and because the couplings are
/// Hermitian its derivative with respect to anything the columns depend on is
/// `Σ_p Σ_σ 2 Re[(∂⟨p|ψ_σ⟩)* c_σp]` (the forces and the stress).
pub(crate) fn nonlocal_coefficients(
    block: &KBlock,
    orbit: Option<&SpinOrbit>,
    up: &[Complex],
    down: &[Complex],
) -> [Vec<Complex>; 2] {
    let (p_up, p_down) = (block.project(up), block.project(down));
    let scalar = |projections: &[Complex]| -> Vec<Complex> {
        (0..block.projectors().len())
            .map(|p| {
                let mut coupled = Complex::ZERO;
                for &(q, d) in block.coupling(p) {
                    coupled += projections[q].scale(d);
                }
                coupled
            })
            .collect()
    };
    let mut out = [scalar(&p_up), scalar(&p_down)];
    if let Some(orbit) = orbit {
        for (p, [w_up, w_down]) in orbit.weights(&p_up, &p_down).into_iter().enumerate() {
            out[0][p] += w_up;
            out[1][p] += w_down;
        }
    }
    out
}
