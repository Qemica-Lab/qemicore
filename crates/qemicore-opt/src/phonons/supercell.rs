//! Supercells: the periodic box the displacements are made in.
//!
//! A supercell is given by an integer matrix `M` whose **rows** express the
//! supercell vectors in the primitive ones, `A_s = M A`. It holds `det M`
//! primitive cells. Which lattice translations label those cells is a choice
//! of one representative per coset of the supercell lattice in the primitive
//! one; the choice made here is the translations whose supercell-fractional
//! coordinates lie in `[0, 1)`, found in exact integer arithmetic, with the
//! zero translation — the *home cell* — first. For a diagonal matrix that is
//! `l = (l₁, l₂, l₃)` with `0 ≤ l_i < n_i`, `l₁` slowest.
//!
//! Atom `κ` of cell `c` has index `c · N_prim + κ`. That order is the order of
//! the positions a force engine is given and of the forces it returns, and it
//! is part of the interface.

use std::collections::BTreeMap;

use qemicore_common::{QError, Result};

use super::lattice::{Mat3, row_times};
use crate::cell::Crystal;

/// Largest number of atoms in the supercell.
///
/// The displacement step holds two dense `3N × 3N` matrices of force
/// constants, 144 MiB together at this size; see
/// [`super::force_constants::workspace_bytes`].
pub const MAX_SUPERCELL_ATOMS: usize = 1024;
/// Largest absolute entry of a supercell matrix.
pub const MAX_MATRIX_ENTRY: i32 = 64;
/// How far from an integer `q · T` may be, for every supercell vector `T` in
/// units of `2π`, for `q` to count as commensurate with the supercell.
pub const COMMENSURATE_TOLERANCE: f64 = 1e-9;

/// One atom of the supercell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Image {
    /// Index of the atom of the primitive cell it is a copy of.
    pub primitive: usize,
    /// Index of its cell in [`Supercell::translations`]; zero is the home cell.
    pub cell: usize,
    /// Lattice translation of that cell, in primitive lattice vectors.
    pub translation: [i32; 3],
}

/// A supercell of a primitive crystal.
#[derive(Debug, Clone, PartialEq)]
pub struct Supercell {
    /// Rows are the supercell vectors in primitive lattice vectors.
    pub matrix: [[i32; 3]; 3],
    /// Primitive lattice vectors as rows, Bohr.
    pub primitive_lattice: Mat3,
    /// Supercell lattice vectors as rows, Bohr.
    pub lattice: Mat3,
    /// Atoms in the primitive cell.
    pub primitive_atoms: usize,
    /// Lattice translation of each cell in primitive lattice vectors; the
    /// first is zero.
    pub translations: Vec<[i32; 3]>,
    /// Every atom, cell by cell, primitive order within a cell.
    pub images: Vec<Image>,
    /// Positions in fractional coordinates of the supercell, same order.
    pub fractional: Vec<[f64; 3]>,
    /// Positions in Bohr, same order.
    pub cartesian: Vec<[f64; 3]>,
    determinant: i64,
    adjugate: [[i64; 3]; 3],
    /// Cell index by `l · adj(M)` reduced modulo `det M`.
    index: BTreeMap<[i64; 3], usize>,
}

impl Supercell {
    /// Build the supercell `A_s = M A` of a primitive crystal.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a crystal [`Crystal::validate`] refuses, an
    /// entry above [`MAX_MATRIX_ENTRY`], a singular matrix, a matrix of
    /// negative determinant (a left-handed supercell), or more than
    /// [`MAX_SUPERCELL_ATOMS`] atoms.
    pub fn new(crystal: &Crystal, matrix: [[i32; 3]; 3]) -> Result<Self> {
        crystal.validate()?;
        if matrix.iter().flatten().any(|m| m.abs() > MAX_MATRIX_ENTRY) {
            return Err(invalid(format!(
                "an entry of the supercell matrix exceeds {MAX_MATRIX_ENTRY} in magnitude"
            )));
        }
        let wide = matrix.map(|row| row.map(i64::from));
        let adjugate = adjugate(&wide);
        let determinant: i64 = (0..3).map(|j| wide[0][j] * adjugate[j][0]).sum();
        if determinant == 0 {
            return Err(invalid(
                "singular supercell matrix: its rows are linearly dependent".into(),
            ));
        }
        if determinant < 0 {
            return Err(invalid(
                "the supercell matrix has a negative determinant, a left-handed supercell; \
                 exchange two of its rows"
                    .into(),
            ));
        }
        let primitive_atoms = crystal.fractional.len();
        let cells = usize::try_from(determinant).unwrap_or(usize::MAX);
        let atoms = cells.saturating_mul(primitive_atoms);
        if atoms > MAX_SUPERCELL_ATOMS {
            return Err(invalid(format!(
                "{cells} cells of {primitive_atoms} atoms is {atoms} atoms, above the ceiling of \
                 {MAX_SUPERCELL_ATOMS}"
            )));
        }

        let representatives = cosets(&wide, &adjugate, determinant);
        if representatives.len() != cells {
            return Err(QError::Internal {
                location: "phonons::supercell".into(),
                message: format!(
                    "{} lattice translations found for a supercell of {cells} cells",
                    representatives.len()
                ),
            });
        }
        let mut translations = Vec::with_capacity(cells);
        let mut index = BTreeMap::new();
        for (cell, (translation, reduced)) in representatives.iter().enumerate() {
            translations.push(translation.map(|x| i32::try_from(x).unwrap_or(0)));
            index.insert(*reduced, cell);
        }

        let mut lattice = [[0.0; 3]; 3];
        for (row, integers) in lattice.iter_mut().zip(&matrix) {
            *row = row_times(integers.map(f64::from), &crystal.lattice);
        }
        let scale = determinant as f64;
        let mut images = Vec::with_capacity(atoms);
        let mut fractional = Vec::with_capacity(atoms);
        let mut cartesian = Vec::with_capacity(atoms);
        for (cell, translation) in translations.iter().enumerate() {
            for (primitive, site) in crystal.fractional.iter().enumerate() {
                let shifted = [0, 1, 2].map(|i| site[i] + f64::from(translation[i]));
                images.push(Image {
                    primitive,
                    cell,
                    translation: *translation,
                });
                fractional.push([0, 1, 2].map(|j| {
                    (0..3)
                        .map(|i| shifted[i] * adjugate[i][j] as f64)
                        .sum::<f64>()
                        / scale
                }));
                cartesian.push(row_times(shifted, &crystal.lattice));
            }
        }
        Ok(Self {
            matrix,
            primitive_lattice: crystal.lattice,
            lattice,
            primitive_atoms,
            translations,
            images,
            fractional,
            cartesian,
            determinant,
            adjugate,
            index,
        })
    }

    /// The supercell of `n₁ × n₂ × n₃` primitive cells.
    ///
    /// # Errors
    /// As [`Supercell::new`]; a zero repeat is the singular matrix.
    pub fn diagonal(crystal: &Crystal, repeats: [u32; 3]) -> Result<Self> {
        Self::new(crystal, diagonal_matrix(repeats))
    }

    /// Number of primitive cells, `det M`.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.translations.len()
    }

    /// Number of atoms.
    #[must_use]
    pub fn atoms(&self) -> usize {
        self.images.len()
    }

    /// The cell a lattice translation falls in, modulo the supercell.
    #[must_use]
    pub fn cell_of(&self, translation: [i32; 3]) -> usize {
        let l = translation.map(i64::from);
        let reduced = [0, 1, 2].map(|j| {
            (0..3)
                .map(|i| l[i] * self.adjugate[i][j])
                .sum::<i64>()
                .rem_euclid(self.determinant)
        });
        // Every residue has a representative: the map was filled from all
        // `det M` cosets, and that count was checked.
        self.index.get(&reduced).copied().unwrap_or(0)
    }

    /// Whether a wave vector, in reduced coordinates of the primitive
    /// reciprocal lattice, is commensurate with the supercell: `e^{iq·T} = 1`
    /// for every supercell vector `T`, to [`COMMENSURATE_TOLERANCE`].
    ///
    /// At such a wave vector the dynamical matrix built from the supercell's
    /// force constants is the crystal's, with no interpolation.
    #[must_use]
    pub fn is_commensurate(&self, q: [f64; 3]) -> bool {
        self.matrix.iter().all(|row| {
            let phase: f64 = (0..3).map(|i| f64::from(row[i]) * q[i]).sum();
            (phase - phase.round()).abs() <= COMMENSURATE_TOLERANCE
        })
    }

    /// The `det M` wave vectors commensurate with the supercell, in reduced
    /// coordinates in `[0, 1)`; the first is Γ.
    #[must_use]
    pub fn commensurate_points(&self) -> Vec<[f64; 3]> {
        // `M q` is an integer vector exactly when `q = adj(M) n / det M`, and
        // the distinct ones modulo a reciprocal lattice vector are the cosets
        // of the transposed problem.
        let wide = self.matrix.map(|row| row.map(i64::from));
        let transposed = transpose(&wide);
        let adjugate = transpose(&self.adjugate);
        let scale = self.determinant as f64;
        cosets(&transposed, &adjugate, self.determinant)
            .iter()
            .map(|(_, reduced)| reduced.map(|t| t as f64 / scale))
            .collect()
    }
}

/// The matrix of an `n₁ × n₂ × n₃` supercell.
#[must_use]
pub fn diagonal_matrix(repeats: [u32; 3]) -> [[i32; 3]; 3] {
    let n = repeats.map(|r| i32::try_from(r).unwrap_or(i32::MAX));
    [[n[0], 0, 0], [0, n[1], 0], [0, 0, n[2]]]
}

fn transpose(m: &[[i64; 3]; 3]) -> [[i64; 3]; 3] {
    let mut out = [[0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = m[j][i];
        }
    }
    out
}

/// `adj(M)`, so that `M adj(M) = det(M) · 1`.
fn adjugate(m: &[[i64; 3]; 3]) -> [[i64; 3]; 3] {
    let mut out = [[0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            let (a, b) = ((j + 1) % 3, (j + 2) % 3);
            let (c, e) = ((i + 1) % 3, (i + 2) % 3);
            *value = m[a][c] * m[b][e] - m[a][e] * m[b][c];
        }
    }
    out
}

/// One representative of every coset of `ℤ³ M` in `ℤ³`: the integer row
/// vectors `l` with every component of `l · adj(M)` in `[0, det M)`, each with
/// that product. The zero vector is first; the rest are in lexicographic order.
fn cosets(
    matrix: &[[i64; 3]; 3],
    adjugate: &[[i64; 3]; 3],
    determinant: i64,
) -> Vec<([i64; 3], [i64; 3])> {
    // `l = f M` with `f` in `[0, 1)³` lies in the box spanned by the sums of
    // the negative and of the positive entries of each column.
    let low = [0, 1, 2].map(|i| (0..3).map(|j| matrix[j][i].min(0)).sum::<i64>());
    let high = [0, 1, 2].map(|i| (0..3).map(|j| matrix[j][i].max(0)).sum::<i64>());
    let mut out = Vec::new();
    for l0 in low[0]..=high[0] {
        for l1 in low[1]..=high[1] {
            for l2 in low[2]..=high[2] {
                let l = [l0, l1, l2];
                let reduced = [0, 1, 2].map(|j| (0..3).map(|i| l[i] * adjugate[i][j]).sum::<i64>());
                if reduced.iter().all(|t| (0..determinant).contains(t)) {
                    out.push((l, reduced));
                }
            }
        }
    }
    out.sort_by_key(|(l, _)| *l != [0, 0, 0]);
    out
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "phonons.supercell".into(),
        message,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crystal() -> Crystal {
        Crystal {
            lattice: [[4.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.5, -0.5, 6.0]],
            fractional: vec![[0.1, 0.2, 0.3], [0.6, 0.7, 0.8]],
            species: vec![0, 1],
        }
    }

    /// A diagonal supercell labels its cells `l₁` slowest, the home cell first,
    /// and its atoms cell by cell.
    #[test]
    fn a_diagonal_supercell_is_ordered_as_documented() {
        let supercell = Supercell::diagonal(&crystal(), [2, 1, 3]).expect("supercell");
        assert_eq!(supercell.cells(), 6);
        assert_eq!(supercell.atoms(), 12);
        let expected: Vec<[i32; 3]> = (0..2)
            .flat_map(|a| (0..3).map(move |c| [a, 0, c]))
            .collect();
        assert_eq!(supercell.translations, expected);
        for (index, image) in supercell.images.iter().enumerate() {
            assert_eq!(image.cell, index / 2);
            assert_eq!(image.primitive, index % 2);
            assert_eq!(image.translation, expected[index / 2]);
        }
    }

    /// The two descriptions of every atom agree: its fractional coordinates
    /// in the supercell and its Cartesian position are the same point.
    #[test]
    fn fractional_and_cartesian_positions_are_the_same_points() {
        for matrix in [
            [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
            [[-1, 1, 1], [1, -1, 1], [1, 1, -1]],
            [[2, 1, 0], [0, 3, -1], [1, 0, 2]],
        ] {
            let supercell = Supercell::new(&crystal(), matrix).expect("supercell");
            for (s, r) in supercell.fractional.iter().zip(&supercell.cartesian) {
                let again = row_times(*s, &supercell.lattice);
                for axis in 0..3 {
                    assert!((again[axis] - r[axis]).abs() < 1e-12);
                }
            }
        }
    }

    /// A general integer matrix holds `det M` cells, every translation is
    /// found again by [`Supercell::cell_of`], and a supercell vector is the
    /// home cell.
    #[test]
    fn a_general_matrix_holds_its_determinant_of_cells() {
        let matrix = [[2, 1, 0], [0, 3, -1], [1, 0, 2]];
        let supercell = Supercell::new(&crystal(), matrix).expect("supercell");
        // 2·(3·2 − 0) − 1·(0·2 + 1·1) + 0 = 11.
        assert_eq!(supercell.cells(), 11);
        assert_eq!(supercell.translations[0], [0, 0, 0]);
        for (cell, translation) in supercell.translations.iter().enumerate() {
            assert_eq!(supercell.cell_of(*translation), cell);
            for row in matrix {
                let moved = [0, 1, 2].map(|i| translation[i] - 2 * row[i]);
                assert_eq!(supercell.cell_of(moved), cell);
            }
        }
        // Distinct cells: no two representatives differ by a supercell vector.
        let mut seen: Vec<usize> = supercell
            .translations
            .iter()
            .map(|t| supercell.cell_of(*t))
            .collect();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), 11);
    }

    /// The commensurate wave vectors number `det M`, are distinct, are
    /// commensurate, and for a diagonal supercell are the grid `j / n`.
    #[test]
    fn the_commensurate_points_are_the_dual_grid() {
        let supercell = Supercell::diagonal(&crystal(), [2, 1, 3]).expect("supercell");
        let points = supercell.commensurate_points();
        assert_eq!(points.len(), 6);
        assert!(points[0].iter().all(|x| x.to_bits() == 0.0_f64.to_bits()));
        for q in &points {
            assert!(supercell.is_commensurate(*q));
            assert!((q[0] * 2.0 - (q[0] * 2.0).round()).abs() < 1e-12);
            assert!(q[1].abs() < 1e-12);
            assert!((q[2] * 3.0 - (q[2] * 3.0).round()).abs() < 1e-12);
        }
        assert!(!supercell.is_commensurate([0.25, 0.0, 0.0]));

        let general =
            Supercell::new(&crystal(), [[2, 1, 0], [0, 3, -1], [1, 0, 2]]).expect("supercell");
        let points = general.commensurate_points();
        assert_eq!(points.len(), 11);
        for (i, q) in points.iter().enumerate() {
            assert!(general.is_commensurate(*q));
            for other in &points[..i] {
                let apart = (0..3).any(|k| {
                    let d = q[k] - other[k];
                    (d - d.round()).abs() > 1e-9
                });
                assert!(apart, "two commensurate points coincide");
            }
        }
    }

    #[test]
    fn matrices_that_are_not_supercells_are_refused() {
        let cases = [
            [[1, 0, 0], [0, 1, 0], [1, 1, 0]],
            [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
            [[65, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[8, 0, 0], [0, 8, 0], [0, 0, 9]],
        ];
        for matrix in cases {
            let error = Supercell::new(&crystal(), matrix).expect_err("refused");
            assert_eq!(error.code(), "INVALID_INPUT", "{matrix:?}");
        }
        assert_eq!(
            Supercell::diagonal(&crystal(), [2, 0, 2])
                .expect_err("zero repeat")
                .code(),
            "INVALID_INPUT"
        );
    }
}
