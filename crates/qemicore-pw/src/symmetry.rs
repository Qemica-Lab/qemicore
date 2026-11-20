//! Space-group reduction of the Brillouin-zone mesh, and the symmetrisation
//! of the density, forces, stress and occupation matrices that it requires.
//!
//! # Operations
//!
//! The operations are those `qemicore_pbc::spacegroup::detect` finds for the
//! crystal as given: affine maps `f' = W f + w` of fractional coordinates with
//! an integer matrix `W`. Of these only the ones that map the real-space FFT
//! grid onto itself are used: `W_ij N_i / N_j` must be an integer for every
//! entry and `N_i w_i` an integer for every axis. The rest are dropped and
//! counted. This is not a convenience. The exchange–correlation energy is
//! evaluated on the grid, so the Hamiltonian has exactly the symmetry of the
//! grid and no more; an operation the grid does not have would make the
//! irreducible wedge an approximation to the full mesh, at the level of the
//! grid's aliasing. The operations that remain are closed under composition
//! (both conditions are), so they form a group.
//!
//! # The mesh
//!
//! Two mesh points are equivalent when one is the image of the other under an
//! operation or under an operation followed by `k → −k` (time reversal, which
//! holds for the real, spin-diagonal Hamiltonian here). Reciprocal fractional
//! coordinates transform by `W⁻ᵀ`, and the comparison is in integers, so no
//! tolerance decides membership. Each class keeps its lowest-index point with
//! weight `|class| / N`.
//!
//! A mesh the group does not map onto itself — a shifted even mesh on a
//! face-centred lattice, say — is not refused. Its classes are the
//! intersections of the group's orbits with the mesh, and the symmetrised
//! result is the Brillouin-zone sum over the union of the mesh's images: a
//! quadrature with the full symmetry of the crystal, which the bare mesh does
//! not have.
//!
//! # Symmetrisation
//!
//! With `(gρ)(r) = ρ(g⁻¹r)`, the Fourier coefficients on the integer vector
//! `n` are `(gρ)(n) = ρ(Wᵀn) exp(−2πi n·w)`, and
//!
//! `ρ_sym(n) = (1/|G|) Σ_g ρ(W_gᵀ n) exp(−2πi n·w_g)`.
//!
//! The phase is what a fractional translation — a screw axis or a glide plane
//! — contributes; it is one for a symmorphic operation. Because the operations
//! map the grid onto itself, this sum over the whole FFT box is exactly the
//! transform of the real-space average over the permuted grid points.
//!
//! A force transforms as a Cartesian vector carried from an atom to its image,
//! `F_sym(g a) = (1/|G|) Σ_g R_g F(a)`; a stress as a tensor,
//! `σ_sym = (1/|G|) Σ_g R_g σ R_gᵀ`; the occupation matrix of an s or p shell
//! as `n_sym(g a) = (1/|G|) Σ_g D_g n(a) D_gᵀ` with `D = 1` or `D = R`, the
//! real p harmonics being the Cartesian components.
//!
//! # What is assumed
//!
//! Only the structure decides the group. A collinear magnetic state is
//! symmetrised with it, which is right for the uniform starting moment this
//! crate uses and would be wrong for an antiferromagnetic arrangement that
//! distinguishes atoms the structure does not.

use qemicore_common::{QError, Result, ctx::Ctx, units::Length};
use qemicore_pbc::{
    Crystal,
    kpoints::{self, Centering, MeshSpec},
    spacegroup::{self, SearchLimits},
    symmetry::Operation,
};
use rayon::prelude::*;

use crate::basis::{DenseGrid, invalid};

/// Distance within which the structure must be invariant, in Bohr.
pub const TOLERANCE_BOHR: f64 = 1e-6;

/// Largest departure of `N_i w_i` from an integer for a translation that is
/// accepted as a grid translation.
pub const GRID_TOLERANCE: f64 = 1e-6;

/// Which symmetry reduces the k mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Symmetry {
    /// Time reversal only: `k` and `−k` share a point. Nothing is symmetrised.
    TimeReversal,
    /// The detected space-group operations that the FFT grid shares, with time
    /// reversal; the density, forces and stress are symmetrised.
    SpaceGroup,
}

type Matrix = [[f64; 3]; 3];

/// A symmetry group, its action on the sites, and the reduced mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct Reduction {
    operations: Vec<Operation>,
    detected: usize,
    images: Vec<Vec<usize>>,
    cartesian: Vec<Matrix>,
    points: Vec<([f64; 3], f64)>,
    full: usize,
}

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "qemicore_pw::symmetry".into(),
        message: message.into(),
    }
}

/// Whether `operation` maps the grid of dimensions `dims` onto itself; on
/// success its translation rounded onto the grid.
fn on_grid(operation: &Operation, dims: [usize; 3]) -> Option<[f64; 3]> {
    let n = dims.map(|d| i64::try_from(d).unwrap_or(i64::MAX));
    for i in 0..3 {
        for j in 0..3 {
            if (i64::from(operation.rotation[i][j]) * n[i]) % n[j] != 0 {
                return None;
            }
        }
    }
    let mut translation = [0.0; 3];
    for i in 0..3 {
        let steps = operation.translation[i] * n[i] as f64;
        if (steps - steps.round()).abs() > GRID_TOLERANCE {
            return None;
        }
        translation[i] = steps.round() / n[i] as f64;
    }
    Some(translation)
}

/// `W⁻ᵀ`, the action on reciprocal fractional coordinates: the cofactor
/// matrix over the determinant, which is `±1`.
fn reciprocal_action(w: [[i32; 3]; 3]) -> [[i64; 3]; 3] {
    let r = w.map(|row| row.map(i64::from));
    let cofactor: [[i64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            r[(i + 1) % 3][(j + 1) % 3] * r[(i + 2) % 3][(j + 2) % 3]
                - r[(i + 1) % 3][(j + 2) % 3] * r[(i + 2) % 3][(j + 1) % 3]
        })
    });
    let det = r[0][0] * cofactor[0][0] + r[0][1] * cofactor[0][1] + r[0][2] * cofactor[0][2];
    cofactor.map(|row| row.map(|v| v * det))
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn root(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}

/// Reciprocal fractional coordinates of mesh point `index` in the index order
/// [`classes`] uses, in `[0, 1)`.
pub(crate) fn mesh_point(mesh: MeshSpec, index: usize) -> [f64; 3] {
    let n = mesh.divisions.map(|d| d as usize);
    let address = [index / (n[1] * n[2]), index / n[2] % n[1], index % n[2]];
    std::array::from_fn(|i| {
        let offset = usize::from(
            (mesh.centering == Centering::MonkhorstPack && mesh.divisions[i].is_multiple_of(2))
                ^ mesh.half_shift[i],
        );
        let x = (2 * address[i] + offset) as f64 / (2 * n[i]) as f64;
        x - x.floor()
    })
}

/// Classes of the regular mesh under the operations and time reversal, as
/// `(lowest index, size)` in index order.
pub(crate) fn classes(
    ctx: &Ctx,
    mesh: MeshSpec,
    operations: &[Operation],
) -> Result<Vec<(usize, usize)>> {
    let n = mesh.divisions.map(i128::from);
    let offset: [i128; 3] = std::array::from_fn(|i| {
        i128::from(
            (mesh.centering == Centering::MonkhorstPack && mesh.divisions[i].is_multiple_of(2))
                ^ mesh.half_shift[i],
        )
    });
    let common = n.iter().fold(1_i128, |d, &x| d / gcd(d, x) * x);
    let denominator = 2 * common;
    let count = usize::try_from(n[0] * n[1] * n[2])
        .map_err(|_| invalid("pw.kpoints", "the mesh has too many points"))?;
    let address = |index: usize| -> [i128; 3] {
        let index = index as i128;
        [index / (n[1] * n[2]), index / n[2] % n[1], index % n[2]]
    };
    let actions: Vec<[[i64; 3]; 3]> = operations
        .iter()
        .map(|op| reciprocal_action(op.rotation))
        .collect();
    let mut parents: Vec<usize> = (0..count).collect();
    for index in 0..count {
        ctx.check_cancelled()?;
        let a = address(index);
        let numerator: [i128; 3] =
            std::array::from_fn(|i| (2 * a[i] + offset[i]) * (denominator / (2 * n[i])));
        for action in &actions {
            for sign in [1_i128, -1] {
                let mut target = [0_i128; 3];
                let mut inside = true;
                for i in 0..3 {
                    let image: i128 = (0..3)
                        .map(|j| i128::from(action[i][j]) * numerator[j])
                        .sum();
                    let scaled = (sign * image).rem_euclid(denominator) * 2 * n[i];
                    let steps = scaled / denominator - offset[i];
                    if scaled % denominator != 0 || steps < 0 || steps % 2 != 0 {
                        inside = false;
                        break;
                    }
                    target[i] = steps / 2;
                }
                if !inside {
                    continue;
                }
                let other = usize::try_from((target[0] * n[1] + target[1]) * n[2] + target[2])
                    .map_err(|_| internal("a mesh image has no index"))?;
                let x = root(&mut parents, index);
                let y = root(&mut parents, other);
                parents[x.max(y)] = x.min(y);
            }
        }
    }
    let mut sizes = vec![0_usize; count];
    for index in 0..count {
        let r = root(&mut parents, index);
        sizes[r] += 1;
    }
    Ok(sizes
        .into_iter()
        .enumerate()
        .filter(|&(_, size)| size > 0)
        .collect())
}

/// Detect the crystal's operations, keep those the grid of dimensions `dims`
/// shares, and reduce the regular mesh by them and time reversal.
///
/// # Errors
/// Propagates the refusals of the symmetry search (work limits, coordinates it
/// cannot resolve) and of the mesh builder (invalid divisions, sampling along
/// a nonperiodic direction), memory exhaustion and cancellation.
#[allow(clippy::needless_range_loop)] // Lattice and Cartesian indices of small fixed matrices.
pub fn run(ctx: &Ctx, crystal: &Crystal, dims: [usize; 3], mesh: MeshSpec) -> Result<Reduction> {
    ctx.check_cancelled()?;
    let tolerance = Length::bohr(TOLERANCE_BOHR);
    // The full mesh in index order; this also validates the specification.
    let full = kpoints::build(ctx, crystal, mesh, &[], false, tolerance)?;
    let detection = spacegroup::detect(ctx, crystal, tolerance, SearchLimits::default())?;
    let detected = detection.operations().len();
    let operations: Vec<Operation> = detection
        .operations()
        .iter()
        .filter_map(|op| {
            on_grid(op, dims).map(|translation| Operation {
                rotation: op.rotation,
                translation,
            })
        })
        .collect();
    if operations.is_empty() {
        return Err(internal("the identity is not among the grid operations"));
    }
    let lattice = crystal.lattice();
    let direct = lattice.vectors_bohr();
    let reciprocal = lattice.reciprocal_vectors();
    let cartesian: Vec<Matrix> = operations
        .iter()
        .map(|op| {
            std::array::from_fn(|x| {
                std::array::from_fn(|y| {
                    let mut total = 0.0;
                    for i in 0..3 {
                        for j in 0..3 {
                            total += direct[i][x] * f64::from(op.rotation[i][j]) * reciprocal[j][y];
                        }
                    }
                    total / std::f64::consts::TAU
                })
            })
        })
        .collect();
    let periodic = crystal.periodic();
    let sites = crystal.sites();
    let mut images = Vec::with_capacity(operations.len());
    for op in &operations {
        ctx.check_cancelled()?;
        let mut row = Vec::with_capacity(sites.len());
        for site in sites {
            let moved: [f64; 3] = std::array::from_fn(|i| {
                (0..3)
                    .map(|j| f64::from(op.rotation[i][j]) * site.fractional[j])
                    .sum::<f64>()
                    + op.translation[i]
            });
            let target = sites.iter().position(|other| {
                if other.z != site.z {
                    return false;
                }
                let mut distance = 0.0;
                for x in 0..3 {
                    let mut component = 0.0;
                    for i in 0..3 {
                        let d = moved[i] - other.fractional[i];
                        let d = if periodic[i] { d - d.round() } else { d };
                        component += d * direct[i][x];
                    }
                    distance += component * component;
                }
                distance.sqrt() <= 10.0 * TOLERANCE_BOHR
            });
            row.push(target.ok_or_else(|| internal("an operation maps a site onto no site"))?);
        }
        images.push(row);
    }
    let count = full.points().len();
    let points = classes(ctx, mesh, &operations)?
        .into_iter()
        .map(|(index, size)| (full.points()[index].fractional, size as f64 / count as f64))
        .collect();
    Ok(Reduction {
        operations,
        detected,
        images,
        cartesian,
        points,
        full: count,
    })
}

impl Reduction {
    /// The operations in use: those of the crystal that the grid shares, with
    /// their translations on the grid.
    #[must_use]
    pub fn operations(&self) -> &[Operation] {
        &self.operations
    }

    /// Number of operations the search found, before the grid test.
    #[must_use]
    pub fn detected(&self) -> usize {
        self.detected
    }

    /// The irreducible k points (reciprocal fractional) and their weights.
    #[must_use]
    pub fn points(&self) -> &[([f64; 3], f64)] {
        &self.points
    }

    /// Number of points of the full mesh.
    #[must_use]
    pub fn full_mesh(&self) -> usize {
        self.full
    }

    /// For each operation, the site every site is carried to.
    #[must_use]
    pub fn site_images(&self) -> &[Vec<usize>] {
        &self.images
    }

    /// The Cartesian rotation of each operation.
    #[must_use]
    pub fn cartesian(&self) -> &[[[f64; 3]; 3]] {
        &self.cartesian
    }

    /// Average a real grid field over the group, through its Fourier
    /// coefficients and the translation phases.
    ///
    /// # Errors
    /// Refuses a field of the wrong length; propagates transform memory errors
    /// and cancellation.
    pub fn symmetrise(&self, ctx: &Ctx, grid: &DenseGrid, field: &[f64]) -> Result<Vec<f64>> {
        if field.len() != grid.len() {
            return Err(invalid(
                "pw.density",
                "a symmetrised field must have one value per grid point",
            ));
        }
        let coefficients = grid.to_reciprocal(ctx, field)?;
        ctx.check_cancelled()?;
        let scale = 1.0 / self.operations.len() as f64;
        let averaged: Vec<[f64; 2]> = (0..grid.len())
            .into_par_iter()
            .map(|index| {
                let n = grid.frequency()[index];
                let mut total = [0.0, 0.0];
                for op in &self.operations {
                    // Wᵀ n
                    let source: [i32; 3] = std::array::from_fn(|j| {
                        (op.rotation[0][j] * n[0] + op.rotation[1][j] * n[1])
                            + op.rotation[2][j] * n[2]
                    });
                    let z = coefficients[grid.index_of(source)];
                    let angle = -std::f64::consts::TAU
                        * ((f64::from(n[0]) * op.translation[0]
                            + f64::from(n[1]) * op.translation[1])
                            + f64::from(n[2]) * op.translation[2]);
                    let (s, c) = angle.sin_cos();
                    total[0] += z[0] * c - z[1] * s;
                    total[1] += z[0] * s + z[1] * c;
                }
                [total[0] * scale, total[1] * scale]
            })
            .collect();
        grid.to_real(ctx, &averaged)
    }

    /// Average Cartesian forces over the group, carrying each to its atom's image.
    #[must_use]
    pub fn symmetrise_forces(&self, forces: &[[f64; 3]]) -> Vec<[f64; 3]> {
        let scale = 1.0 / self.operations.len() as f64;
        let mut out = vec![[0.0; 3]; forces.len()];
        for (rotation, images) in self.cartesian.iter().zip(&self.images) {
            for (force, &image) in forces.iter().zip(images) {
                for x in 0..3 {
                    out[image][x] += scale
                        * ((rotation[x][0] * force[0] + rotation[x][1] * force[1])
                            + rotation[x][2] * force[2]);
                }
            }
        }
        out
    }

    /// Average a Cartesian rank-two tensor over the group.
    #[must_use]
    pub fn symmetrise_tensor(&self, tensor: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let scale = 1.0 / self.operations.len() as f64;
        let mut out = [[0.0; 3]; 3];
        for r in &self.cartesian {
            for a in 0..3 {
                for b in 0..3 {
                    let mut total = 0.0;
                    for c in 0..3 {
                        for d in 0..3 {
                            total += r[a][c] * tensor[c][d] * r[b][d];
                        }
                    }
                    out[a][b] += scale * total;
                }
            }
        }
        out
    }

    /// Average the occupation matrices of atomic shells over the group. Shell
    /// `i` sits on site `shells[i].0`, is of kind `shells[i].1` (shells of one
    /// kind are images of each other) and has angular momentum `shells[i].2`;
    /// its matrix is row-major `(2l+1)²`.
    ///
    /// # Errors
    /// Refuses `l > 1` and a shell whose image under an operation is missing.
    pub fn symmetrise_shells(
        &self,
        shells: &[(usize, usize, usize)],
        matrices: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>> {
        let scale = 1.0 / self.operations.len() as f64;
        let mut out: Vec<Vec<f64>> = matrices.iter().map(|m| vec![0.0; m.len()]).collect();
        for (rotation, images) in self.cartesian.iter().zip(&self.images) {
            for (index, &(site, kind, l)) in shells.iter().enumerate() {
                let target = shells
                    .iter()
                    .position(|&(other, k, _)| other == images[site] && k == kind)
                    .ok_or_else(|| internal("a Hubbard shell has no image under an operation"))?;
                let size = 2 * l + 1;
                let matrix = &matrices[index];
                match l {
                    0 => out[target][0] += scale * matrix[0],
                    1 => {
                        for a in 0..size {
                            for b in 0..size {
                                let mut total = 0.0;
                                for c in 0..size {
                                    for d in 0..size {
                                        total +=
                                            rotation[a][c] * matrix[c * size + d] * rotation[b][d];
                                    }
                                }
                                out[target][a * size + b] += scale * total;
                            }
                        }
                    }
                    _ => {
                        return Err(invalid(
                            "pw.hubbard",
                            "occupation matrices are symmetrised for s and p shells only",
                        ));
                    }
                }
            }
        }
        Ok(out)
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

    #[test]
    fn the_reciprocal_action_is_the_inverse_transpose() {
        // A threefold rotation of an fcc primitive basis and a mirror with a shear.
        for w in [
            [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
            [[1, 0, 0], [1, -1, 0], [0, 0, 1]],
            [[-1, -1, -1], [0, 0, 1], [0, 1, 0]],
        ] {
            let m = reciprocal_action(w);
            for i in 0..3 {
                for j in 0..3 {
                    // Mᵀ W = 1.
                    let entry: i64 = (0..3).map(|k| m[k][i] * i64::from(w[k][j])).sum();
                    assert_eq!(entry, i64::from(i == j), "{w:?}");
                }
            }
        }
    }

    #[test]
    fn grid_commensurability_follows_the_two_integer_conditions() {
        let quarter = Operation {
            rotation: [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
            translation: [0.25; 3],
        };
        assert!(on_grid(&quarter, [12, 12, 12]).is_some());
        assert!(on_grid(&quarter, [15, 15, 15]).is_none());
        // Exchanging two axes needs their dimensions to divide each other.
        let swap = Operation {
            rotation: [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
            translation: [0.0; 3],
        };
        assert!(on_grid(&swap, [12, 12, 20]).is_some());
        assert!(on_grid(&swap, [12, 15, 20]).is_none());
        // A translation a rounding error away from the grid is put on it.
        let near = Operation {
            rotation: Operation::IDENTITY.rotation,
            translation: [0.5 + 1e-13, 0.0, 0.0],
        };
        assert_eq!(on_grid(&near, [10, 9, 9]).unwrap(), [0.5, 0.0, 0.0]);
    }
}
