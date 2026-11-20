//! Frequencies on a uniform mesh of wave vectors.
//!
//! The mesh is `q = (i/n₁, j/n₂, k/n₃)`, every point of it, Γ included, with
//! equal weights. No symmetry reduces it — not even `ω(−q) = ω(q)` — so a
//! Brillouin-zone average over it is a plain mean and its meaning does not
//! depend on anything this module would have to detect.
//!
//! A mesh equal to the supercell's own dual grid samples only commensurate
//! wave vectors, where the frequencies are exact; a finer one is the Fourier
//! interpolation, and [`Mesh::exact_points`] counts how many points are not.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;

use super::dynamical;
use super::force_constants::ForceConstants;

/// Largest number of mesh points: a `64³` mesh.
pub const MAX_MESH_POINTS: usize = 262_144;

/// The frequencies of every mode on a uniform mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct Mesh {
    /// Divisions along the three reciprocal lattice vectors.
    pub divisions: [usize; 3],
    /// The wave vectors, reduced coordinates, first index slowest.
    pub points: Vec<[f64; 3]>,
    /// Modes at each point, `3 N_prim`.
    pub modes: usize,
    /// How many of the points are commensurate with the supercell, where the
    /// frequencies are exact and not interpolated.
    pub exact_points: usize,
    /// What these frequencies do not contain.
    pub omitted: Vec<String>,
    /// `[point][mode]`, `ħω` in Hartree, ascending at each point, imaginary
    /// frequencies negative.
    frequencies: Vec<f64>,
}

impl Mesh {
    /// The frequencies at one mesh point, `ħω` in Hartree, ascending.
    ///
    /// # Panics
    /// When `point` is out of range.
    #[must_use]
    pub fn at(&self, point: usize) -> &[f64] {
        &self.frequencies[point * self.modes..(point + 1) * self.modes]
    }

    /// Every frequency of the mesh, point by point; each carries the weight
    /// `1 / points` in an average per primitive cell.
    #[must_use]
    pub fn frequencies(&self) -> &[f64] {
        &self.frequencies
    }

    /// The lowest frequency on the mesh, Hartree; negative when a mode is
    /// imaginary.
    #[must_use]
    pub fn lowest(&self) -> f64 {
        self.frequencies
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    }

    /// The highest frequency on the mesh, Hartree.
    #[must_use]
    pub fn highest(&self) -> f64 {
        self.frequencies
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

/// Bytes [`sample`] reserves for a mesh: its points and frequencies.
#[must_use]
pub fn workspace_bytes(points: usize, modes: usize) -> u64 {
    8 * points as u64 * (modes as u64 + 3)
}

/// Diagonalise the dynamical matrix on an `n₁ × n₂ × n₃` mesh.
///
/// # Errors
/// [`QError::InvalidInput`] for a zero division or more than
/// [`MAX_MESH_POINTS`] points; [`QError::MemoryExceeded`];
/// [`QError::Cancelled`]; and whatever [`dynamical::solve`] returns.
pub fn sample(ctx: &Ctx, force_constants: &ForceConstants, divisions: [usize; 3]) -> Result<Mesh> {
    ctx.check_cancelled()?;
    let count = divisions
        .iter()
        .try_fold(1_usize, |n, d| n.checked_mul(*d))
        .filter(|n| (1..=MAX_MESH_POINTS).contains(n))
        .ok_or_else(|| QError::InvalidInput {
            field: "phonons.mesh".into(),
            message: format!(
                "expected a mesh of 1 to {MAX_MESH_POINTS} points, got {} x {} x {}",
                divisions[0], divisions[1], divisions[2]
            ),
        })?;
    let modes = 3 * force_constants.primitive_atoms();
    let _workspace = Reservation::new(ctx, workspace_bytes(count, modes))?;
    let stage = ctx.stage("phonon_mesh");
    let ctx = &*stage;

    let mut points = Vec::with_capacity(count);
    let mut frequencies = Vec::with_capacity(count * modes);
    let mut exact_points = 0;
    for i in 0..divisions[0] {
        for j in 0..divisions[1] {
            for k in 0..divisions[2] {
                ctx.check_cancelled()?;
                let q = [
                    i as f64 / divisions[0] as f64,
                    j as f64 / divisions[1] as f64,
                    k as f64 / divisions[2] as f64,
                ];
                let solved = dynamical::solve(ctx, force_constants, q)?;
                exact_points += usize::from(solved.exact);
                frequencies.extend_from_slice(&solved.frequencies);
                points.push(q);
            }
        }
        ctx.progress(None, None, Some((i + 1) as f64 / divisions[0] as f64));
    }
    Ok(Mesh {
        divisions,
        points,
        modes,
        exact_points,
        omitted: super::omitted(),
        frequencies,
    })
}
