//! The plane-wave Kohn–Sham Hamiltonian at one k point, applied by FFT.
//!
//! `H = T + V_local + V_nonlocal` acts on coefficient vectors over a
//! [`Sphere`]:
//!
//! - **kinetic**, diagonal: `|k+G|²/2`;
//! - **local**, diagonal on the real-space grid: the coefficients are placed on
//!   the dense grid, transformed to real space, multiplied by the local
//!   potential (ionic local pseudopotential + Hartree + exchange–correlation,
//!   supplied by the caller as one real field) and transformed back; only the
//!   sphere components are kept. The inverse transform is normalised and the
//!   forward one is not, so the pair carries no stray factor;
//! - **nonlocal**, separable: `Σ_{a,ij,m} |β_i^a Y_lm⟩ D_ij ⟨β_j^a Y_lm|` with
//!   `⟨k+G|β_i^a Y_lm⟩ = (4π/√Ω) (−i)^l R_lm(k+G) g_i(|k+G|) exp(−i (k+G)·τ_a)`,
//!   real solid harmonics `R_lm`, and `g_i` the radial transform of
//!   [`crate::species`].
//!
//! With DFT+U ([`crate::hubbard`]) a fourth separable term acts through the
//! atomic-orbital columns of every Hubbard shell,
//! `Σ_{a,mm'} |φ_m^a⟩ V^a_{mm'} ⟨φ_m'^a|`, with the same plane-wave form as a
//! projector and the pseudo-atomic radial function in place of `β`. The
//! matrices `V^a` depend on the electronic state and are supplied per call to
//! [`run_with`]; [`run`] applies the operator without them.
//!
//! For a functional of the kinetic-energy density ([`crate::kinetic`]) a fifth
//! term is not multiplicative: `−½ ∇·(v_τ ∇ψ)` with `v_τ = ∂e/∂τ` a real field
//! on the grid. On the sphere it is
//! `(H_τ c)_G = ½ Σ_α (k+G)_α F[v_τ · F⁻¹[(k+G')_α c_G']]_G`: three transform
//! pairs per band, one for each Cartesian component of the gradient, with the
//! two factors of `i` cancelling against the sign of the divergence. It is
//! Hermitian for the same reason the local term is — a real field between a
//! transform and its adjoint — and its matrix elements are
//! `½ v_τ(G − G') (k+G)·(k+G')`, which is how [`dense_with`] builds it.
//! [`apply`] takes the field per call; [`run`] and [`run_with`] apply the
//! operator without it.
//!
//! The same three pieces are what a first-quantised block encoding needs
//! (kinetic diagonal in reciprocal space, local potential diagonal on the grid,
//! separable projectors), which is why [`KBlock`] exposes them individually.
//!
//! [`dense`] builds the same operator as an explicit matrix by a different
//! route — Fourier coefficients of the potential looked up at `G − G'`, with no
//! real-space product — and exists so the FFT path has something to be checked
//! against.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{complex::Complex, dense::Matrix, fft::Direction};
use rayon::prelude::*;

use crate::{
    basis::{Cell, DenseGrid, Sphere, dot, invalid, unsupported},
    species::{Species, solid_harmonics},
    system::Site,
};

/// Largest plane-wave count for which [`dense`] builds an explicit matrix.
pub const DENSE_CEILING: usize = 400;

/// One projector function `|β_i^a Y_lm⟩` expanded on the sphere.
#[derive(Debug, Clone)]
pub struct ProjectorColumn {
    /// Index of the atom that owns the projector.
    pub site: usize,
    /// Radial channel within the atom's species.
    pub channel: usize,
    /// Angular momentum.
    pub l: usize,
    /// Index `0..2l+1` of the real harmonic.
    pub m: usize,
    /// `⟨k+G|β Y_lm⟩` for every plane wave.
    pub values: Vec<Complex>,
}

/// The plane-wave basis and nonlocal projectors at one k point.
#[derive(Debug, Clone)]
pub struct KBlock {
    sphere: Sphere,
    projectors: Vec<ProjectorColumn>,
    coupling: Vec<Vec<(usize, f64)>>,
    hubbard: Vec<ProjectorColumn>,
    shells: Vec<std::ops::Range<usize>>,
}

/// `(−i)^l`.
fn turn(l: usize) -> Complex {
    match l % 4 {
        0 => Complex::ONE,
        1 => Complex::new(0.0, -1.0),
        2 => Complex::new(-1.0, 0.0),
        _ => Complex::I,
    }
}

/// `exp(−i (k+G)·τ)` for every plane wave.
fn site_phases(modes: &[[i32; 3]], k: [f64; 3], site: &Site) -> Vec<Complex> {
    modes
        .iter()
        .map(|n| {
            let angle = std::f64::consts::TAU
                * (0..3)
                    .map(|a| (f64::from(n[a]) + k[a]) * site.fractional[a])
                    .sum::<f64>();
            Complex::new(angle.cos(), -angle.sin())
        })
        .collect()
}

/// Projector columns and their coupling rows.
pub(crate) type Columns = (Vec<ProjectorColumn>, Vec<Vec<(usize, f64)>>);

/// Expand every projector of every site on the plane waves `k + G` of
/// `modes`, whose Cartesian wavevectors are `q`: the columns of
/// [`KBlock::new`] on any set of plane waves, not only a cutoff sphere.
/// `form(species, channel, |q|)` is the radial factor; [`KBlock::new`] passes
/// [`Species::projector_form`] itself.
///
/// # Errors
/// Memory exhaustion and cancellation.
#[allow(clippy::needless_range_loop)] // `m` selects the harmonic inside every plane wave's list.
#[allow(clippy::too_many_arguments)] // The geometry, the plane waves, the atoms and the radial factor.
pub(crate) fn projector_columns(
    ctx: &Ctx,
    cell: &Cell,
    k: [f64; 3],
    modes: &[[i32; 3]],
    q: &[[f64; 3]],
    species: &[Species],
    sites: &[Site],
    form: &(dyn Fn(usize, usize, f64) -> f64 + Sync),
) -> Result<Columns> {
    let count: usize = sites
        .iter()
        .map(|s| {
            species[s.species]
                .projectors()
                .iter()
                .map(|p| 2 * p.l + 1)
                .sum::<usize>()
        })
        .sum();
    ctx.memory().check((count * modes.len()) as u64 * 16)?;
    let lengths: Vec<f64> = q.iter().map(|&q| dot(q, q).sqrt()).collect();
    // Radial factors once per species channel, then reused by every atom of
    // that species and every m.
    let radial: Vec<Vec<Vec<f64>>> = species
        .iter()
        .enumerate()
        .map(|(index, s)| {
            (0..s.projectors().len())
                .map(|i| lengths.par_iter().map(|&q| form(index, i, q)).collect())
                .collect()
        })
        .collect();
    ctx.check_cancelled()?;
    let prefactor = 4.0 * std::f64::consts::PI / cell.volume().sqrt();
    let mut projectors = Vec::with_capacity(count);
    let mut coupling = Vec::with_capacity(count);
    for (site_index, site) in sites.iter().enumerate() {
        ctx.check_cancelled()?;
        let kind = &species[site.species];
        let phases = site_phases(modes, k, site);
        let first = projectors.len();
        let mut starts = Vec::with_capacity(kind.projectors().len());
        for (channel, projector) in kind.projectors().iter().enumerate() {
            starts.push(projectors.len());
            let l = projector.l;
            let turn = turn(l);
            let harmonics: Vec<Vec<(f64, [f64; 3])>> =
                q.iter().map(|&q| solid_harmonics(l, q)).collect();
            for m in 0..=2 * l {
                let values = (0..modes.len())
                    .map(|g| {
                        (phases[g] * turn)
                            .scale(prefactor * harmonics[g][m].0 * radial[site.species][channel][g])
                    })
                    .collect();
                projectors.push(ProjectorColumn {
                    site: site_index,
                    channel,
                    l,
                    m,
                    values,
                });
            }
        }
        for column in &projectors[first..] {
            let mut row = Vec::new();
            for (other, partner) in kind.projectors().iter().enumerate() {
                let d = kind.coupling(column.channel, other);
                if d != 0.0 && partner.l == column.l {
                    row.push((starts[other] + column.m, d));
                }
            }
            coupling.push(row);
        }
    }
    Ok((projectors, coupling))
}

impl KBlock {
    /// Build the sphere at `k` and expand every projector of every site on it.
    /// `species` and `sites` may be empty, which gives a purely local operator.
    ///
    /// # Errors
    /// As [`Sphere::new`]; also memory exhaustion and cancellation.
    #[allow(clippy::too_many_arguments)] // The geometry, the basis choice and the atoms are all inputs.
    pub fn new(
        ctx: &Ctx,
        cell: &Cell,
        reference: &Cell,
        grid: &DenseGrid,
        k: [f64; 3],
        cutoff: f64,
        species: &[Species],
        sites: &[Site],
    ) -> Result<Self> {
        let sphere = Sphere::new(ctx, cell, reference, grid, k, cutoff)?;
        let (projectors, coupling) = projector_columns(
            ctx,
            cell,
            sphere.k(),
            sphere.modes(),
            sphere.q(),
            species,
            sites,
            &|s, i, q| species[s].projector_form(i, q),
        )?;
        Ok(Self {
            sphere,
            projectors,
            coupling,
            hubbard: Vec::new(),
            shells: Vec::new(),
        })
    }

    /// Expand every projector of every site on an existing set of plane
    /// waves, such as [`Sphere::with_modes`] builds.
    ///
    /// # Errors
    /// Memory exhaustion and cancellation.
    pub(crate) fn from_sphere(
        ctx: &Ctx,
        cell: &Cell,
        sphere: Sphere,
        species: &[Species],
        sites: &[Site],
    ) -> Result<Self> {
        let (projectors, coupling) = projector_columns(
            ctx,
            cell,
            sphere.k(),
            sphere.modes(),
            sphere.q(),
            species,
            sites,
            &|s, i, q| species[s].projector_form(i, q),
        )?;
        Ok(Self {
            sphere,
            projectors,
            coupling,
            hubbard: Vec::new(),
            shells: Vec::new(),
        })
    }

    /// Add the atomic-orbital columns of Hubbard shells: each entry of
    /// `shells` is `(site, orbital)` with `orbital` an index into the
    /// pseudo-atomic orbitals of that site's species. The columns are
    /// `⟨k+G|φ_m⟩ = (4π/√Ω)(−i)^l R_lm(k+G) χ̃(|k+G|) exp(−i(k+G)·τ)`, neither
    /// orthogonalised nor renormalised on the sphere.
    ///
    /// # Errors
    /// Refuses an index outside the sites or the species' orbitals, an orbital
    /// with `l` above [`crate::species::MAX_L`], and memory exhaustion.
    #[allow(clippy::needless_range_loop)] // `m` selects the harmonic inside every plane wave's list.
    pub fn with_hubbard(
        mut self,
        ctx: &Ctx,
        cell: &Cell,
        species: &[Species],
        sites: &[Site],
        shells: &[(usize, usize)],
    ) -> Result<Self> {
        self.hubbard.clear();
        self.shells.clear();
        let sphere = &self.sphere;
        let lengths: Vec<f64> = sphere.q().iter().map(|&q| dot(q, q).sqrt()).collect();
        let prefactor = 4.0 * std::f64::consts::PI / cell.volume().sqrt();
        for &(site_index, orbital) in shells {
            let site = sites.get(site_index).ok_or_else(|| {
                invalid(
                    "pw.hubbard",
                    "a Hubbard shell names a site that does not exist",
                )
            })?;
            let kind = &species[site.species];
            let l = kind
                .orbitals()
                .get(orbital)
                .ok_or_else(|| {
                    invalid(
                        "pw.hubbard",
                        "a Hubbard shell names an orbital the species does not have",
                    )
                })?
                .l;
            if l > crate::species::MAX_L {
                return Err(unsupported(
                    format!("a Hubbard shell with l = {l}"),
                    "atomic orbitals are expanded for l up to 2",
                ));
            }
            ctx.memory()
                .check(((2 * l + 1) * sphere.len()) as u64 * 16)?;
            let radial: Vec<f64> = lengths
                .par_iter()
                .map(|&q| kind.orbital_form(orbital, q))
                .collect();
            let phases = site_phases(sphere.modes(), sphere.k(), site);
            let turn = turn(l);
            let harmonics: Vec<Vec<(f64, [f64; 3])>> =
                sphere.q().iter().map(|&q| solid_harmonics(l, q)).collect();
            let first = self.hubbard.len();
            for m in 0..=2 * l {
                let values = (0..sphere.len())
                    .map(|g| (phases[g] * turn).scale(prefactor * harmonics[g][m].0 * radial[g]))
                    .collect();
                self.hubbard.push(ProjectorColumn {
                    site: site_index,
                    channel: orbital,
                    l,
                    m,
                    values,
                });
            }
            self.shells.push(first..self.hubbard.len());
        }
        Ok(self)
    }

    /// The plane-wave sphere.
    #[must_use]
    pub fn sphere(&self) -> &Sphere {
        &self.sphere
    }

    /// Projector columns, ordered by site, radial channel and `m`.
    #[must_use]
    pub fn projectors(&self) -> &[ProjectorColumn] {
        &self.projectors
    }

    /// For projector `p`, the `(q, D_pq)` pairs it couples to.
    #[must_use]
    pub fn coupling(&self, p: usize) -> &[(usize, f64)] {
        &self.coupling[p]
    }

    /// Atomic-orbital columns of the Hubbard shells, shell after shell, `m`
    /// ascending inside each; empty unless [`Self::with_hubbard`] was called.
    #[must_use]
    pub fn hubbard_columns(&self) -> &[ProjectorColumn] {
        &self.hubbard
    }

    /// The column range of each Hubbard shell, in the order they were added.
    #[must_use]
    pub fn hubbard_shells(&self) -> &[std::ops::Range<usize>] {
        &self.shells
    }

    /// `⟨φ_m|ψ⟩` for every Hubbard column.
    #[must_use]
    pub fn project_hubbard(&self, band: &[Complex]) -> Vec<Complex> {
        self.hubbard
            .iter()
            .map(|p| inner(&p.values, band))
            .collect()
    }

    /// `⟨p|ψ⟩` for every projector.
    #[must_use]
    pub fn project(&self, band: &[Complex]) -> Vec<Complex> {
        self.projectors
            .iter()
            .map(|p| inner(&p.values, band))
            .collect()
    }

    /// `⟨ψ|V_nonlocal|ψ⟩` from precomputed projections.
    #[must_use]
    pub fn nonlocal_energy(&self, projections: &[Complex]) -> f64 {
        let mut total = 0.0;
        for (p, row) in self.coupling.iter().enumerate() {
            for &(q, d) in row {
                total += d * (projections[p].conj() * projections[q]).re;
            }
        }
        total
    }
}

/// `Σ_G a_G* b_G`, accumulated in basis order.
#[must_use]
pub fn inner(a: &[Complex], b: &[Complex]) -> Complex {
    let mut total = Complex::ZERO;
    for (x, y) in a.iter().zip(b) {
        total += x.conj() * *y;
    }
    total
}

fn check_hubbard(block: &KBlock, hubbard: Option<&[Vec<f64>]>) -> Result<()> {
    let Some(matrices) = hubbard else {
        return Ok(());
    };
    let shaped = matrices.len() == block.shells.len()
        && matrices
            .iter()
            .zip(&block.shells)
            .all(|(m, range)| m.len() == range.len() * range.len())
        && matrices.iter().flatten().all(|v| v.is_finite());
    if shaped {
        Ok(())
    } else {
        Err(invalid(
            "pw.hubbard",
            "need one finite square matrix per Hubbard shell of the block",
        ))
    }
}

fn check_kinetic(grid: &DenseGrid, kinetic: Option<&[f64]>) -> Result<()> {
    match kinetic {
        Some(field) if field.len() != grid.len() || field.iter().any(|v| !v.is_finite()) => {
            Err(invalid(
                "pw.kinetic_potential",
                "the kinetic potential must have one finite value per grid point",
            ))
        }
        _ => Ok(()),
    }
}

fn check_inputs(grid: &DenseGrid, block: &KBlock, local: &[f64]) -> Result<()> {
    if local.len() != grid.len() {
        return Err(invalid(
            "pw.potential",
            "the local potential must have one value per grid point",
        ));
    }
    if local.iter().any(|v| !v.is_finite()) {
        return Err(invalid(
            "pw.potential",
            "the local potential must be finite",
        ));
    }
    debug_assert!(block.sphere.grid_index().iter().all(|&i| i < grid.len()));
    Ok(())
}

fn apply_one(
    ctx: &Ctx,
    grid: &DenseGrid,
    block: &KBlock,
    local: &[f64],
    kinetic: Option<&[f64]>,
    hubbard: Option<&[Vec<f64>]>,
    band: &[Complex],
) -> Result<Vec<Complex>> {
    let sphere = &block.sphere;
    if band.len() != sphere.len() {
        return Err(invalid(
            "pw.bands",
            "a band must have one coefficient per plane wave",
        ));
    }
    let mut field = vec![[0.0, 0.0]; grid.len()];
    for (c, &index) in band.iter().zip(sphere.grid_index()) {
        field[index] = c.to_pair();
    }
    let mut real = grid.transform(ctx, &field, Direction::Inverse)?;
    for (z, &v) in real.iter_mut().zip(local) {
        z[0] *= v;
        z[1] *= v;
    }
    // The product is read at the plane waves alone: only their lines of the
    // transform back are completed.
    let back = grid.transform_kept(ctx, &real, Direction::Forward, sphere.keep())?;
    let mut out: Vec<Complex> = sphere
        .grid_index()
        .iter()
        .zip(band)
        .zip(sphere.kinetic())
        .map(|((&index, c), &t)| Complex::from_pair(back[index]) + c.scale(t))
        .collect();
    let projections = block.project(band);
    for (p, row) in block.coupling.iter().enumerate() {
        let mut weight = Complex::ZERO;
        for &(q, d) in row {
            weight += projections[q].scale(d);
        }
        if weight.re != 0.0 || weight.im != 0.0 {
            for (o, value) in out.iter_mut().zip(&block.projectors[p].values) {
                *o += *value * weight;
            }
        }
    }
    if let Some(matrices) = hubbard {
        let projections = block.project_hubbard(band);
        for (range, matrix) in block.shells.iter().zip(matrices) {
            let size = range.len();
            for m in 0..size {
                let mut weight = Complex::ZERO;
                for other in 0..size {
                    weight += projections[range.start + other].scale(matrix[m * size + other]);
                }
                if weight.re != 0.0 || weight.im != 0.0 {
                    for (o, value) in out.iter_mut().zip(&block.hubbard[range.start + m].values) {
                        *o += *value * weight;
                    }
                }
            }
        }
    }
    if let Some(kinetic) = kinetic {
        // ½ Σ_α (k+G)_α F[v_τ F⁻¹[(k+G')_α c]]: the gradient component in real
        // space, times the field, back, and the divergence.
        for axis in 0..3 {
            let mut field = vec![[0.0, 0.0]; grid.len()];
            for ((c, &index), q) in band.iter().zip(sphere.grid_index()).zip(sphere.q()) {
                field[index] = c.scale(q[axis]).to_pair();
            }
            let mut real = grid.transform(ctx, &field, Direction::Inverse)?;
            for (z, &v) in real.iter_mut().zip(kinetic) {
                z[0] *= v;
                z[1] *= v;
            }
            let back = grid.transform_kept(ctx, &real, Direction::Forward, sphere.keep())?;
            for ((o, &index), q) in out.iter_mut().zip(sphere.grid_index()).zip(sphere.q()) {
                *o += Complex::from_pair(back[index]).scale(0.5 * q[axis]);
            }
        }
    }
    Ok(out)
}

/// Apply `H(k)` to a block of trial bands.
///
/// `local` is the total local potential on the dense grid in Hartree. Bands
/// are processed independently and returned in input order, so the result is
/// bitwise independent of the thread count.
///
/// # Errors
/// Refuses a potential or band of the wrong length or with nonfinite values,
/// memory exhaustion in the transforms, and cancellation.
pub fn run(
    ctx: &Ctx,
    grid: &DenseGrid,
    block: &KBlock,
    local: &[f64],
    bands: &[Vec<Complex>],
) -> Result<Vec<Vec<Complex>>> {
    run_with(ctx, grid, block, local, None, bands)
}

/// As [`run`], with the Hubbard term `Σ |φ_m⟩ V_mm' ⟨φ_m'|` added: `hubbard`
/// holds one row-major real symmetric matrix `V` per Hubbard shell of the
/// block, in the order of [`KBlock::hubbard_shells`]. `None` omits the term.
///
/// # Errors
/// As [`run`]; also refuses matrices that do not match the block's shells.
pub fn run_with(
    ctx: &Ctx,
    grid: &DenseGrid,
    block: &KBlock,
    local: &[f64],
    hubbard: Option<&[Vec<f64>]>,
    bands: &[Vec<Complex>],
) -> Result<Vec<Vec<Complex>>> {
    apply(ctx, grid, block, local, None, hubbard, bands)
}

/// As [`run_with`], with the term `−½ ∇·(v_τ ∇ψ)` of a functional of the
/// kinetic-energy density added: `kinetic` is the real field `v_τ = ∂e/∂τ` on
/// the dense grid for the spin the bands belong to. `None` omits the term and
/// is [`run_with`] exactly.
///
/// # Errors
/// As [`run_with`]; also refuses a kinetic field of the wrong length or with
/// nonfinite values.
pub fn apply(
    ctx: &Ctx,
    grid: &DenseGrid,
    block: &KBlock,
    local: &[f64],
    kinetic: Option<&[f64]>,
    hubbard: Option<&[Vec<f64>]>,
    bands: &[Vec<Complex>],
) -> Result<Vec<Vec<Complex>>> {
    ctx.check_cancelled()?;
    check_inputs(grid, block, local)?;
    check_kinetic(grid, kinetic)?;
    check_hubbard(block, hubbard)?;
    bands
        .par_iter()
        .map(|band| apply_one(ctx, grid, block, local, kinetic, hubbard, band))
        .collect()
}

/// Build `H(k)` as an explicit Hermitian matrix from the Fourier coefficients
/// of the local potential and the projector columns.
///
/// # Errors
/// Refuses more than [`DENSE_CEILING`] plane waves, malformed potentials,
/// memory exhaustion and cancellation.
pub fn dense(
    ctx: &Ctx,
    grid: &DenseGrid,
    block: &KBlock,
    local: &[f64],
) -> Result<Matrix<Complex>> {
    dense_with(ctx, grid, block, local, None)
}

/// As [`dense`], with the matrix elements `½ v_τ(G − G') (k+G)·(k+G')` of the
/// kinetic-potential term added from the Fourier coefficients of `kinetic`;
/// `None` is [`dense`] exactly.
///
/// # Errors
/// As [`dense`]; also refuses a kinetic field of the wrong length or with
/// nonfinite values.
pub fn dense_with(
    ctx: &Ctx,
    grid: &DenseGrid,
    block: &KBlock,
    local: &[f64],
    kinetic: Option<&[f64]>,
) -> Result<Matrix<Complex>> {
    ctx.check_cancelled()?;
    check_inputs(grid, block, local)?;
    check_kinetic(grid, kinetic)?;
    let sphere = &block.sphere;
    let n = sphere.len();
    if n > DENSE_CEILING {
        return Err(unsupported(
            format!("an explicit Hamiltonian over {n} plane waves"),
            "the dense reference builder stops at 400 plane waves; use the iterative solver",
        ));
    }
    let coefficients = grid.to_reciprocal(ctx, local)?;
    let kinetic_coefficients = kinetic
        .map(|field| grid.to_reciprocal(ctx, field))
        .transpose()?;
    let mut matrix = Matrix::<Complex>::zeros_budgeted(ctx, n, n)?;
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..=i {
            let a = sphere.modes()[i];
            let b = sphere.modes()[j];
            let difference = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
            let mut value = Complex::from_pair(coefficients[grid.index_of(difference)]);
            if let Some(kinetic) = &kinetic_coefficients {
                value += Complex::from_pair(kinetic[grid.index_of(difference)])
                    .scale(0.5 * dot(sphere.q()[i], sphere.q()[j]));
            }
            for (p, row) in block.coupling.iter().enumerate() {
                for &(q, d) in row {
                    value += (block.projectors[p].values[i] * block.projectors[q].values[j].conj())
                        .scale(d);
                }
            }
            if i == j {
                value = Complex::real(value.re + sphere.kinetic()[i]);
            }
            matrix.set(i, j, value);
            matrix.set(j, i, value.conj());
        }
    }
    Ok(matrix)
}
