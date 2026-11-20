//! The group average a relaxation applies, on its own.
//!
//! [`super::run`] holds supplied operations by projecting every gradient and
//! step onto the symmetric subspace. [`Symmetrizer`] exposes that projection
//! for one structure: it checks the operations exactly as the relaxation does
//! (integer in the lattice basis, isometries, like atoms onto like to
//! [`super::SYMMETRY_TOLERANCE`], closed under composition) and then averages
//!
//! ```text
//! δ'_b = (1/|G|) Σ_g R_g δ_a        over the pairs a → b = g(a)
//! ε'   = (1/|G|) Σ_g R_g ε R_gᵀ
//! ```
//!
//! with `R_g = A₀ᵀ W_g (A₀ᵀ)⁻¹` the Cartesian rotation of `s → W s + w` in the
//! starting cell. The fractional translation `w` enters through the
//! permutation `g(a)` alone: a screw axis or a glide carries an atom onto
//! another, and the displacement goes with it.
//!
//! # The reduced coordinates, counted
//!
//! The number of free coordinates is the multiplicity of the identity
//! representation in each representation, `(1/|G|) Σ_g χ(g)`, which needs no
//! projector:
//!
//! ```text
//! displacements   χ(g) = (atoms g leaves in place) · tr R_g
//! translations    χ(g) = tr R_g
//! strains         χ(g) = ½ [(tr R_g)² + tr R_g²]
//! ```
//!
//! The internal parameters are the symmetric displacements less the
//! translations the group leaves free (along a polar axis, say), which move
//! the crystal rigidly. A cubic point group leaves one strain, a hexagonal or
//! tetragonal one two, an orthorhombic one three; the tests check these
//! counts against the traces of the relaxation's own projector.

use qemicore_common::Result;

use super::chart::{Chart, Mat3, apply, product, transpose};
use super::constraints::{Operation, symmetrizer};
use super::{Crystal, Settings, invalid};

/// The checked group average of supplied operations on one structure.
#[derive(Debug, Clone, PartialEq)]
pub struct Symmetrizer {
    rotations: Vec<Mat3>,
    images: Vec<Vec<usize>>,
    residual: f64,
    displacements: usize,
    translations: usize,
    strains: usize,
}

/// `(1/|G|) Σ χ`, rounded: an integer for a group, up to round-off.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a multiplicity is a small non-negative integer"
)]
fn multiplicity(characters: impl Iterator<Item = f64>, order: usize) -> usize {
    let total: f64 = characters.sum();
    (total / order as f64).round().max(0.0) as usize
}

fn trace(m: &Mat3) -> f64 {
    m[0][0] + m[1][1] + m[2][2]
}

impl Symmetrizer {
    /// Check `operations` against `crystal` and prepare their average.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for a structure
    /// [`Crystal::validate`] refuses, no operations or more than
    /// [`super::MAX_OPERATIONS`], and operations the relaxation would refuse:
    /// not integer in the lattice basis, not isometries of the lattice, not
    /// mapping every atom onto a distinct atom of its species within
    /// [`super::SYMMETRY_TOLERANCE`], or not closed under composition.
    pub fn new(crystal: &Crystal, operations: &[Operation]) -> Result<Self> {
        if operations.is_empty() || operations.len() > super::MAX_OPERATIONS {
            return Err(invalid(
                "cell.constraints",
                format!(
                    "expected 1 to {} symmetry operations, got {}; the identity alone is the \
                     trivial group",
                    super::MAX_OPERATIONS,
                    operations.len()
                ),
            ));
        }
        let chart = Chart::new(crystal, &Settings::default())?;
        let group = symmetrizer(&chart, crystal, operations)?;
        let order = operations.len();
        let displacements = multiplicity(
            group
                .rotations
                .iter()
                .zip(&group.images)
                .map(|(rotation, images)| {
                    let fixed = images.iter().enumerate().filter(|(a, b)| a == *b).count();
                    fixed as f64 * trace(rotation)
                }),
            order,
        );
        let translations = multiplicity(group.rotations.iter().map(trace), order);
        let strains = multiplicity(
            group.rotations.iter().map(|rotation| {
                let t = trace(rotation);
                0.5 * (t * t + trace(&product(rotation, rotation)))
            }),
            order,
        );
        Ok(Self {
            rotations: group.rotations,
            images: group.images,
            residual: group.residual,
            displacements,
            translations,
            strains,
        })
    }

    /// Number of operations.
    #[must_use]
    pub fn operations(&self) -> usize {
        self.rotations.len()
    }

    /// Largest distance, in Bohr, by which an operation missed an atom of the
    /// structure. Kept as it is: nothing here symmetrises the structure.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.residual
    }

    /// The Cartesian rotation of each operation in the structure's cell.
    #[must_use]
    pub fn rotations(&self) -> &[[[f64; 3]; 3]] {
        &self.rotations
    }

    /// For each operation, the atom each atom is carried onto.
    #[must_use]
    pub fn images(&self) -> &[Vec<usize>] {
        &self.images
    }

    /// Free internal parameters: symmetric displacements that are not a
    /// rigid translation.
    #[must_use]
    pub fn free_internal(&self) -> usize {
        self.displacements.saturating_sub(self.translations)
    }

    /// Rigid translations the group leaves free: three for the identity
    /// alone, one along a polar axis, none with inversion.
    #[must_use]
    pub fn free_translations(&self) -> usize {
        self.translations
    }

    /// Strain components invariant under the point group.
    #[must_use]
    pub fn free_strain(&self) -> usize {
        self.strains
    }

    /// `(1/|G|) Σ R ε Rᵀ` of a Cartesian tensor. The symmetric part is not
    /// taken: an antisymmetric input stays antisymmetric.
    #[must_use]
    pub fn strain(&self, strain: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let weight = 1.0 / self.rotations.len() as f64;
        let mut out = [[0.0; 3]; 3];
        for rotation in &self.rotations {
            let image = product(&product(rotation, strain), &transpose(rotation));
            for (row, values) in out.iter_mut().zip(image) {
                for (x, value) in row.iter_mut().zip(values) {
                    *x += weight * value;
                }
            }
        }
        out
    }

    /// The group average of Cartesian atomic displacements, one triple per
    /// atom in input order.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for a list of the wrong
    /// length or a non-finite entry.
    pub fn displacements(&self, displacements: &[[f64; 3]]) -> Result<Vec<[f64; 3]>> {
        let atoms = self.images.first().map_or(0, Vec::len);
        if displacements.len() != atoms {
            return Err(invalid(
                "cell.displacements",
                format!("{} displacements for {atoms} atoms", displacements.len()),
            ));
        }
        if !displacements.iter().flatten().all(|x| x.is_finite()) {
            return Err(invalid(
                "cell.displacements",
                "non-finite displacement".into(),
            ));
        }
        let weight = 1.0 / self.rotations.len() as f64;
        let mut out = vec![[0.0; 3]; atoms];
        for (rotation, images) in self.rotations.iter().zip(&self.images) {
            for (delta, &b) in displacements.iter().zip(images) {
                let moved = apply(rotation, *delta);
                for (x, m) in out[b].iter_mut().zip(moved) {
                    *x += weight * m;
                }
            }
        }
        Ok(out)
    }
}
