//! Checked storage inventory for the existing cube text writer.
use super::CubeGrid;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;

/// Conservative output/growth/comment-buffer bytes for [`super::write`].
///
/// Covers the rendered string and overlapping reallocations, plus flattened and
/// trimmed comment copies. Coordinates use fixed decimals, whose field width is
/// a minimum, not a bound; finite extreme values are included. Caller-owned
/// molecule, grid, scalar values and original comments are additional. Does not
/// allocate text/points, reserve storage or change the writer's admission policy.
/// A caller must retain a quota through rendering and returned-string ownership.
/// This is a logical storage bound, not a process-RSS/allocator-metadata bound.
///
/// # Errors
/// Refuses invalid public grids, nonfinite atom coordinates and size overflow.
pub fn workspace_bytes(
    mol: &Molecule,
    grid: &CubeGrid,
    title: &str,
    subtitle: &str,
) -> Result<u64> {
    workspace_bytes_with_lengths(mol, grid, title.len(), subtitle.len())
}

/// The same quote as [`workspace_bytes`], before allocating comment strings.
///
/// Callers supply upper bounds on the original UTF-8 byte lengths; the quote
/// covers flattening/trimming and output growth as for the string-based form.
/// Original comment storage remains additional.
///
/// # Errors
/// As [`workspace_bytes`], including overflow in either length bound.
pub fn workspace_bytes_with_lengths(
    mol: &Molecule,
    grid: &CubeGrid,
    title_bytes: usize,
    subtitle_bytes: usize,
) -> Result<u64> {
    let points = grid.counts.iter().try_fold(1_usize, |n, &count| {
        n.checked_mul(count)
            .filter(|_| count != 0)
            .ok_or_else(invalid)
    })?;
    if points > super::MAX_POINTS {
        return Err(invalid());
    }
    for k in 0..3 {
        if !grid.origin[k].is_finite()
            || !grid.spacing[k].is_finite()
            || grid.spacing[k] <= 0.
            || !(grid.origin[k] + grid.spacing[k] * (grid.counts[k] - 1) as f64).is_finite()
        {
            return Err(invalid());
        }
    }
    if mol.atoms.iter().any(|a| {
        [a.position.x, a.position.y, a.position.z]
            .iter()
            .any(|c| !c.is_finite())
    }) {
        return Err(invalid());
    }
    layout(
        number(mol.atoms.len())?,
        number(points)?,
        number(title_bytes)?,
        number(subtitle_bytes)?,
    )
}

fn layout(atoms: u64, points: u64, title: u64, subtitle: u64) -> Result<u64> {
    // f64 fixed .6 needs at most 309 integer digits, sign, decimal point and
    // six fractional digits (317 bytes). Scientific .5 plus leading space and
    // at most one newline per value needs at most 15 bytes, including E-324.
    const FIXED: u64 = 320;
    const VALUE: u64 = 16;
    let integer = number(size_of::<usize>().max(size_of::<u32>()) * 3)?;
    let grid_line = integer + 3 * (1 + FIXED) + 1;
    let atom_line = integer + 4 * (1 + FIXED) + 1;
    let comments = title.checked_add(subtitle).ok_or_else(invalid)?;
    let text = atoms
        .checked_mul(atom_line)
        .and_then(|v| v.checked_add(4 * grid_line))
        .and_then(|v| v.checked_add(points.checked_mul(VALUE)?))
        .and_then(|v| v.checked_add(comments))
        .and_then(|v| v.checked_add(2))
        .ok_or_else(invalid)?;
    // Growing output can briefly hold its old and new allocations. Comment
    // flattening can similarly overlap growth and the final trimmed copy.
    let peak = text
        .checked_mul(3)
        .and_then(|v| v.checked_add(comments.checked_mul(3)?))
        .and_then(|v| v.checked_add(4096))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(invalid)?;
    Ok(peak)
}

fn number(value: usize) -> Result<u64> {
    u64::try_from(value).map_err(|_| invalid())
}

fn invalid() -> QError {
    QError::InvalidInput {
        field: "cube.text_workspace".into(),
        message: "invalid grid/geometry or overflowing cube text workspace".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Point};

    fn molecule() -> Molecule {
        Molecule::new(
            vec![Atom::new("He", Point::bohr(0., 0., 0.)).unwrap()],
            0,
            1,
        )
        .unwrap()
    }

    #[test]
    fn ordinary_and_extreme_output_capacities_fit_the_quote() {
        for extreme in [false, true] {
            let mut mol = molecule();
            let mut grid = CubeGrid::around(&mol, 1., 1.).unwrap();
            if extreme {
                mol.atoms[0].position = Point::bohr(f64::MAX, -f64::MAX, f64::MIN_POSITIVE);
                grid.origin = [f64::MAX, -f64::MAX, -0.];
            }
            let title = "\n αβ cube\r line ".repeat(257);
            let subtitle = "\r 雲 \n".repeat(193);
            let values: Vec<_> = (0..grid.len())
                .map(|i| {
                    [
                        f64::MAX,
                        -f64::MAX,
                        f64::from_bits(1),
                        -f64::from_bits(1),
                        -0.,
                        1.,
                    ][i % 6]
                })
                .collect();
            let quote = workspace_bytes(&mol, &grid, &title, &subtitle).unwrap();
            assert_eq!(
                quote,
                workspace_bytes_with_lengths(&mol, &grid, title.len(), subtitle.len()).unwrap()
            );
            let text = super::super::write(&mol, &grid, &values, &title, &subtitle).unwrap();
            assert!(number(text.capacity()).unwrap() <= quote);
            assert!(number(text.len()).unwrap() * 3 <= quote);
            assert!(!text.contains('\r'));
        }
    }

    #[test]
    fn quote_prices_comments_atoms_and_the_point_limit_without_rendering() {
        let mol = molecule();
        let grid = CubeGrid {
            origin: [0.; 3],
            spacing: [1.; 3],
            counts: [200, 200, 500],
        };
        let plain = workspace_bytes(&mol, &grid, "", "").unwrap();
        assert_eq!(
            workspace_bytes(&mol, &grid, "abc", "de").unwrap() - plain,
            30
        );
        assert!(plain >= 3 * 16 * 20_000_000);
        let mut more = mol.clone();
        more.atoms.push(mol.atoms[0].clone());
        assert_eq!(
            workspace_bytes(&more, &grid, "", "").unwrap() - plain,
            3 * (number(size_of::<usize>().max(size_of::<u32>()) * 3).unwrap() + 4 * 321 + 1)
        );
    }

    #[test]
    fn malformed_and_overflowing_quotes_are_typed_without_allocating() {
        let mol = molecule();
        let base = CubeGrid::around(&mol, 1., 1.).unwrap();
        for counts in [[0, 1, 1], [usize::MAX, 2, 2], [20_000_001, 1, 1]] {
            let grid = CubeGrid {
                counts,
                ..base.clone()
            };
            assert_eq!(
                workspace_bytes(&mol, &grid, "", "").unwrap_err().code(),
                "INVALID_INPUT"
            );
        }
        for spacing in [0., -1., f64::NAN, f64::INFINITY, f64::MAX] {
            let grid = CubeGrid {
                spacing: [spacing; 3],
                ..base.clone()
            };
            assert!(workspace_bytes(&mol, &grid, "", "").is_err());
        }
        let mut bad = mol.clone();
        bad.atoms[0].position.x = f64::NAN;
        assert!(workspace_bytes(&bad, &base, "", "").is_err());
        for args in [
            (u64::MAX, 1, 0, 0),
            (1, u64::MAX, 0, 0),
            (1, 1, u64::MAX, 1),
        ] {
            assert!(layout(args.0, args.1, args.2, args.3).is_err());
        }
    }
}
