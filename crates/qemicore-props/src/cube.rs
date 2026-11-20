//! Volumetric fields in the Gaussian cube format.
//!
//! A cube file is a scalar field sampled on a regular parallelepiped, plus the
//! molecule it belongs to. Every visualizer reads it, which is the whole reason
//! to write it: an orbital or a density that cannot be looked at is a number
//! nobody trusts.
//!
//! # What this module is, and is not
//!
//! It is the *format*: a grid, and a writer that turns a molecule and a slice of
//! values into the text. It does not evaluate anything. That separation is not
//! tidiness — the writer accepts a scalar field without choosing its numerical
//! representation. [`crate::field`] now evaluates real/complex orbital and
//! density fields through the shared basis trait. A caller must explicitly
//! choose a real component before exporting a complex orbital in this scalar
//! format; imaginary components are never silently discarded by the sampler.
//!
//! # The conventions, written down
//!
//! Cube is an old Fortran format with two live conventions, and both are pinned
//! here rather than left to the reader:
//!
//! * **Units are Bohr.** The format signals Angstrom by a *negative* point
//!   count on the axis lines; every count written here is positive.
//! * **The fastest index is the third axis.** Values are ordered `x` outermost,
//!   `z` innermost, which is what [`CubeGrid::index`] computes and what every
//!   reader assumes.
//!
//! The atom lines carry a nuclear charge as a float beside the atomic number.
//! For an all-electron calculation the two are the same number; they diverge
//! only under an effective core potential, which this build does not have. It is
//! written from the atomic number and will need revisiting when ECPs land — a
//! note here rather than a surprise then.

use std::fmt::Write as _;

use qemicore_common::Result;
use qemicore_common::error::QError;
use qemicore_mol::Molecule;

mod text;
pub use text::workspace_bytes as text_workspace_bytes;
pub use text::workspace_bytes_with_lengths as text_workspace_bytes_with_lengths;

/// Default spacing between grid points, in Bohr.
///
/// Fine enough that a density integrates to its electron count within a few
/// parts in a thousand on the molecules this build runs, which is the accuracy
/// a picture needs; a tighter grid costs cubically and shows nothing new.
pub const DEFAULT_SPACING: f64 = 0.2;

/// Default margin between the outermost atom and the box face, in Bohr.
///
/// Three Bohr is about 1.6 Angstrom — past the van der Waals radius of every
/// element in range, so a valence orbital's outer lobe is inside the box rather
/// than cut off at the face. A truncated lobe is the one cube-file defect that
/// looks like chemistry instead of like a bug.
pub const DEFAULT_PADDING: f64 = 3.0;

/// Shared native storage/work domain limit for one cube field.
pub const MAX_POINTS: usize = 20_000_000;

/// A regular grid over a molecule: where the samples are.
#[derive(Debug, Clone, PartialEq)]
pub struct CubeGrid {
    /// The first point, in Bohr — the corner of the box, not its centre.
    pub origin: [f64; 3],
    /// Step along each axis, in Bohr. Axis-aligned, so the off-diagonal steps
    /// a cube file can express are zero here and written as such.
    pub spacing: [f64; 3],
    /// Points along each axis.
    pub counts: [usize; 3],
}

impl CubeGrid {
    /// A box enclosing the molecule with `padding` Bohr of clearance, sampled
    /// every `spacing` Bohr.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for a non-positive or non-finite
    /// spacing or padding, empty/non-finite geometry, an unrepresentable box,
    /// or if the box would need more points than a visualizer could open.
    pub fn around(mol: &Molecule, spacing: f64, padding: f64) -> Result<Self> {
        for (name, value) in [("spacing", spacing), ("padding", padding)] {
            if !value.is_finite() || value <= 0.0 {
                return Err(QError::InvalidInput {
                    field: format!("cube.{name}"),
                    message: format!("{name} must be finite and positive; got {value}"),
                });
            }
        }

        if mol.atoms.is_empty() {
            return Err(QError::InvalidInput {
                field: "cube.geometry".into(),
                message: "a cube grid requires at least one atom".into(),
            });
        }
        let mut low = [f64::MAX; 3];
        let mut high = [f64::MIN; 3];
        for atom in &mol.atoms {
            for (k, c) in [atom.position.x, atom.position.y, atom.position.z]
                .into_iter()
                .enumerate()
            {
                if !c.is_finite() {
                    return Err(QError::InvalidInput {
                        field: "cube.geometry".into(),
                        message: "cube coordinates must be finite".into(),
                    });
                }
                low[k] = low[k].min(c - padding);
                high[k] = high[k].max(c + padding);
            }
        }

        let mut counts = [0usize; 3];
        for k in 0..3 {
            let span = high[k] - low[k];
            let intervals = (span / spacing).ceil();
            // Bound the float before conversion: saturating casts followed by
            // `+ 1` can overflow before the total-point guard sees the grid.
            if !span.is_finite() || span <= 0.0 || !(1.0..MAX_POINTS as f64).contains(&intervals) {
                return Err(QError::InvalidInput {
                    field: "cube.spacing".into(),
                    message: format!(
                        "axis {k} has an unrepresentable or oversized cube extent; \
                         use a coarser spacing or a smaller padding"
                    ),
                });
            }
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "finite positive intervals are bounded below twenty million before conversion"
            )]
            let count =
                (intervals as usize)
                    .checked_add(1)
                    .ok_or_else(|| QError::InvalidInput {
                        field: "cube.spacing".into(),
                        message: "cube axis point count overflow".into(),
                    })?;
            // Use the same evaluation order as `point`, including a potentially
            // overflowing step product even when cancellation could hide it.
            if !(low[k] + spacing * (count - 1) as f64).is_finite() {
                return Err(QError::InvalidInput {
                    field: "cube.geometry".into(),
                    message: format!("axis {k} has a non-finite final cube point"),
                });
            }
            counts[k] = count;
        }

        let total = counts[0]
            .checked_mul(counts[1])
            .and_then(|n| n.checked_mul(counts[2]));
        // Twenty million points is about 250 MB of text, past what any
        // visualizer opens comfortably and far past what a screenshot shows.
        // Refused with both numbers, because the fix is a coarser spacing and
        // the caller cannot pick one without knowing what the current one cost.
        match total {
            Some(n) if n <= MAX_POINTS => {}
            _ => {
                return Err(QError::InvalidInput {
                    field: "cube.spacing".into(),
                    message: format!(
                        "a {}×{}×{} grid at {spacing} bohr is more points than a cube file \
                         should carry; use a coarser spacing or a smaller padding",
                        counts[0], counts[1], counts[2]
                    ),
                });
            }
        }

        Ok(Self {
            origin: low,
            spacing: [spacing; 3],
            counts,
        })
    }

    /// Total sample count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.counts[0] * self.counts[1] * self.counts[2]
    }

    /// Whether the grid has no points. Never true for a grid built by
    /// [`CubeGrid::around`]; present because clippy asks for it beside `len`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The flat index of `(ix, iy, iz)` — third axis fastest, as the format
    /// requires.
    #[must_use]
    pub fn index(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (ix * self.counts[1] + iy) * self.counts[2] + iz
    }

    /// The position of `(ix, iy, iz)`, in Bohr.
    #[must_use]
    pub fn point(&self, ix: usize, iy: usize, iz: usize) -> [f64; 3] {
        [
            self.origin[0] + self.spacing[0] * ix as f64,
            self.origin[1] + self.spacing[1] * iy as f64,
            self.origin[2] + self.spacing[2] * iz as f64,
        ]
    }

    /// Every point, in the format's order.
    #[must_use]
    pub fn points(&self) -> Vec<[f64; 3]> {
        let mut out = Vec::with_capacity(self.len());
        for ix in 0..self.counts[0] {
            for iy in 0..self.counts[1] {
                for iz in 0..self.counts[2] {
                    out.push(self.point(ix, iy, iz));
                }
            }
        }
        out
    }

    /// The volume one sample stands for, in Bohr³ — the weight of a Riemann sum
    /// over this grid.
    #[must_use]
    pub fn cell_volume(&self) -> f64 {
        self.spacing[0] * self.spacing[1] * self.spacing[2]
    }
}

/// Render a field as a cube file.
///
/// `values` is in [`CubeGrid::index`] order and must have exactly
/// [`CubeGrid::len`] entries. `title` and `subtitle` are the two comment lines
/// the format begins with; they are the only place a reader learns what the
/// field *is*, so they are required rather than optional.
///
/// # Errors
/// Returns [`QError::Numeric`] if the value count does not match the grid.
pub fn write(
    mol: &Molecule,
    grid: &CubeGrid,
    values: &[f64],
    title: &str,
    subtitle: &str,
) -> Result<String> {
    if values.len() != grid.len() {
        return Err(QError::Numeric {
            operation: "props::cube".into(),
            message: format!(
                "the grid holds {} points but {} values were given",
                grid.len(),
                values.len()
            ),
        });
    }

    let mut out = String::new();
    // The two comment lines. Newlines inside them would shift every subsequent
    // line by one and produce a file that parses as a different molecule, so
    // they are flattened rather than trusted.
    let _ = writeln!(out, "{}", one_line(title));
    let _ = writeln!(out, "{}", one_line(subtitle));

    let _ = writeln!(
        out,
        "{:5} {:12.6} {:12.6} {:12.6}",
        mol.atoms.len(),
        grid.origin[0],
        grid.origin[1],
        grid.origin[2]
    );
    // The three axis vectors of a diagonal step matrix, one per line. The
    // format allows a sheared box; this build writes an axis-aligned one, so
    // the off-diagonal entries are explicit zeros rather than absent.
    for (k, count) in grid.counts.iter().enumerate() {
        let step: [f64; 3] = std::array::from_fn(|j| if j == k { grid.spacing[k] } else { 0.0 });
        let _ = writeln!(
            out,
            "{count:5} {:12.6} {:12.6} {:12.6}",
            step[0], step[1], step[2]
        );
    }
    for atom in &mol.atoms {
        let _ = writeln!(
            out,
            "{:5} {:12.6} {:12.6} {:12.6} {:12.6}",
            atom.z,
            f64::from(atom.z),
            atom.position.x,
            atom.position.y,
            atom.position.z
        );
    }

    // Six per line, and a fresh line at every new `z` run — the layout every
    // reader expects and the one a Fortran `write` produces.
    for ix in 0..grid.counts[0] {
        for iy in 0..grid.counts[1] {
            for iz in 0..grid.counts[2] {
                let _ = write!(out, " {:12.5E}", values[grid.index(ix, iy, iz)]);
                if iz % 6 == 5 {
                    out.push('\n');
                }
            }
            if !grid.counts[2].is_multiple_of(6) {
                out.push('\n');
            }
        }
    }
    Ok(out)
}

/// Collapse a comment to one line, since the format counts lines.
fn one_line(text: &str) -> String {
    let flattened: String = text
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    flattened.trim().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, geometry::Point};

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::angstrom(0.0, 0.0, 0.117)).expect("atom"),
                Atom::new("H", Point::angstrom(0.0, 0.757, -0.469)).expect("atom"),
                Atom::new("H", Point::angstrom(0.0, -0.757, -0.469)).expect("atom"),
            ],
            0,
            1,
        )
        .expect("molecule")
    }

    /// The box contains the molecule with the clearance it promised, and the
    /// point ordering is the one the format defines.
    #[test]
    fn the_grid_encloses_the_molecule_and_counts_the_third_axis_fastest() {
        let mol = water();
        let grid = CubeGrid::around(&mol, DEFAULT_SPACING, DEFAULT_PADDING).expect("grid");

        for atom in &mol.atoms {
            for (k, c) in [atom.position.x, atom.position.y, atom.position.z]
                .into_iter()
                .enumerate()
            {
                let far = grid.origin[k] + grid.spacing[k] * (grid.counts[k] - 1) as f64;
                assert!(
                    c - grid.origin[k] >= DEFAULT_PADDING - 1e-9,
                    "axis {k}: an atom is {:.3} from the near face, not {DEFAULT_PADDING}",
                    c - grid.origin[k]
                );
                assert!(
                    far - c >= DEFAULT_PADDING - 1e-9,
                    "axis {k}: an atom is {:.3} from the far face",
                    far - c
                );
            }
        }

        // `points()` and `index()` are two statements of one ordering, and a
        // disagreement between them would put every value in the wrong voxel
        // while leaving the file structurally valid — the failure a picture
        // shows as noise and a test has to catch as arithmetic.
        let points = grid.points();
        assert_eq!(points.len(), grid.len());
        for (ix, iy, iz) in [(0, 0, 1), (1, 0, 0), (0, 1, 0), (3, 4, 5)] {
            let walked = points[grid.index(ix, iy, iz)];
            let computed = grid.point(ix, iy, iz);
            for k in 0..3 {
                assert!(
                    (walked[k] - computed[k]).abs() < 1e-12,
                    "({ix},{iy},{iz}) axis {k}: {} walked against {} computed",
                    walked[k],
                    computed[k]
                );
            }
        }
        assert_eq!(grid.index(0, 0, 1), 1, "the third axis must be fastest");
    }

    /// A written cube has the header the format specifies, and the values come
    /// back in the order they went in.
    ///
    /// Parsed rather than pattern-matched: a test that greps for a substring
    /// passes on a file whose line *count* is wrong, and a line count is
    /// exactly what a cube reader depends on.
    #[test]
    fn a_written_cube_reads_back_as_what_was_written() {
        let mol = water();
        let grid = CubeGrid::around(&mol, 1.0, 3.0).expect("grid");
        let values: Vec<f64> = (0..grid.len()).map(|i| i as f64 * 0.25).collect();
        let text = write(&mol, &grid, &values, "water\ndensity", "field").expect("cube");

        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "water density", "a newline must not add a line");
        let header: Vec<f64> = lines[2]
            .split_whitespace()
            .map(|t| t.parse().expect("number"))
            .collect();
        assert!((header[0] - mol.atoms.len() as f64).abs() < 0.5);
        for k in 0..3 {
            assert!((header[k + 1] - grid.origin[k]).abs() < 1e-6);
        }
        for k in 0..3 {
            let axis: Vec<f64> = lines[3 + k]
                .split_whitespace()
                .map(|t| t.parse().expect("number"))
                .collect();
            assert!((axis[0] - grid.counts[k] as f64).abs() < 0.5);
            assert!((axis[1 + k] - grid.spacing[k]).abs() < 1e-6);
        }
        for (i, atom) in mol.atoms.iter().enumerate() {
            let row: Vec<f64> = lines[6 + i]
                .split_whitespace()
                .map(|t| t.parse().expect("number"))
                .collect();
            assert!((row[0] - f64::from(atom.z)).abs() < 0.5);
            assert!((row[2] - atom.position.x).abs() < 1e-6);
        }

        let read: Vec<f64> = lines[6 + mol.atoms.len()..]
            .iter()
            .flat_map(|l| l.split_whitespace())
            .map(|t| t.parse::<f64>().expect("value"))
            .collect();
        assert_eq!(read.len(), values.len(), "every voxel must be written once");
        for (a, b) in read.iter().zip(&values) {
            assert!((a - b).abs() < 1e-3 * b.abs().max(1.0));
        }
    }

    /// Positive finite input must not overflow before the point-count guard.
    #[test]
    fn tiny_positive_spacing_is_a_typed_refusal_not_integer_overflow() {
        let mol = water();
        for spacing in [f64::from_bits(1), f64::MIN_POSITIVE, 1e-300] {
            let error = CubeGrid::around(&mol, spacing, DEFAULT_PADDING)
                .expect_err("unrepresentable grid must be refused");
            assert_eq!(error.code(), "INVALID_INPUT");
        }
    }

    #[test]
    fn invalid_geometry_and_unrepresentable_extents_are_refused() {
        let mut mol = water();
        mol.atoms.clear();
        assert_eq!(
            CubeGrid::around(&mol, 1.0, 3.0).unwrap_err().code(),
            "INVALID_INPUT"
        );
        for coordinate in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut mol = water();
            mol.atoms[0].position.x = coordinate;
            assert_eq!(
                CubeGrid::around(&mol, 1.0, 3.0).unwrap_err().code(),
                "INVALID_INPUT"
            );
        }
        assert!(CubeGrid::around(&water(), 1.0, f64::MAX).is_err());
        let mut mol = water();
        mol.atoms.truncate(1);
        // A finite span/count still needs a finite last sampled point.
        mol.atoms[0].position.x = f64::MAX * 0.75;
        assert!(CubeGrid::around(&mol, f64::MAX, f64::MAX * 0.125).is_err());
        // Positive padding can disappear at very large coordinate magnitudes.
        mol.atoms[0].position.x = f64::MAX;
        assert!(CubeGrid::around(&mol, 1.0, 1.0).is_err());
    }

    #[test]
    fn twenty_million_point_limit_is_inclusive_without_allocating_points() {
        let mut mol = water();
        mol.atoms.truncate(2);
        mol.atoms[0].position = Point::bohr(0.0, 0.0, 0.0);
        mol.atoms[1].position = Point::bohr(198.0, 198.0, 498.0);
        let grid = CubeGrid::around(&mol, 1.0, 0.5).expect("exact limit");
        assert_eq!(grid.counts, [200, 200, 500]);
        assert_eq!(grid.len(), 20_000_000);
        mol.atoms[1].position.z = 499.0;
        assert_eq!(
            CubeGrid::around(&mol, 1.0, 0.5).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }

    #[test]
    fn ordinary_grid_arithmetic_is_bitwise_unchanged() {
        let mol = water();
        for (spacing, padding) in [(0.2, 3.0), (0.3, 2.7), (1.0, 0.5)] {
            let grid = CubeGrid::around(&mol, spacing, padding).expect("grid");
            for k in 0..3 {
                let coords: Vec<_> = mol
                    .atoms
                    .iter()
                    .map(|atom| [atom.position.x, atom.position.y, atom.position.z][k])
                    .collect();
                let low = coords.iter().fold(f64::MAX, |a, &c| a.min(c - padding));
                let high = coords.iter().fold(f64::MIN, |a, &c| a.max(c + padding));
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "bounded ordinary fixture reproduces the previous grid formula"
                )]
                let count = ((high - low) / spacing).ceil() as usize + 1;
                assert_eq!(grid.origin[k].to_bits(), low.to_bits());
                assert_eq!(grid.counts[k], count);
                let far = grid.point(grid.counts[0] - 1, grid.counts[1] - 1, grid.counts[2] - 1);
                assert_eq!(
                    far[k].to_bits(),
                    (low + spacing * (count - 1) as f64).to_bits()
                );
            }
        }
    }

    /// A mismatched value count is refused rather than written short.
    #[test]
    fn the_value_count_must_match_the_grid() {
        let mol = water();
        let grid = CubeGrid::around(&mol, 1.0, 3.0).expect("grid");
        let error = write(&mol, &grid, &[0.0; 3], "t", "s").expect_err("must refuse");
        assert_eq!(error.code(), "NUMERIC");

        assert!(CubeGrid::around(&mol, 0.0, 3.0).is_err(), "zero spacing");
        assert!(
            CubeGrid::around(&mol, -1.0, 3.0).is_err(),
            "negative spacing"
        );
        assert!(
            CubeGrid::around(&mol, 1e-4, 3.0).is_err(),
            "a grid too fine to open must be refused, not attempted"
        );
    }
}
