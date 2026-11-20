//! Independent box/spacing controls for native Bader convergence studies.
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_props::bader::{Grid, Partition};

fn grid() -> Grid {
    Grid::new(
        [-1.0, 0.5, -2.0].map(Length::bohr),
        [0.5, 0.25, 1.0].map(Length::bohr),
        [3, 4, 5],
    )
    .unwrap()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 3e-12, "{a:.17e} != {b:.17e}");
}

fn coordinates(g: &Grid) -> Vec<[u64; 3]> {
    (0..g.len())
        .map(|i| g.point(i).unwrap().map(|v| v.as_bohr().to_bits()))
        .collect()
}

#[test]
fn identity_operations_preserve_all_coordinate_and_volume_bits() {
    let g = Grid::new(
        [0.17, -0.23, 0.39].map(Length::bohr),
        [0.3, 0.7, 0.11].map(Length::bohr),
        [3, 4, 5],
    )
    .unwrap();
    for same in [g.subdivide([1; 3]).unwrap(), g.expanded([0; 3]).unwrap()] {
        assert_eq!(same.counts(), g.counts());
        assert_eq!(same.spacing(), g.spacing());
        assert_eq!(same.cell_bounds(), g.cell_bounds());
        assert_eq!(same.cell_volume().to_bits(), g.cell_volume().to_bits());
        assert_eq!(coordinates(&same), coordinates(&g));
    }
}

#[test]
fn anisotropic_subdivision_preserves_cell_faces_not_sample_endpoints() {
    let g = grid();
    let fine = g.subdivide([2, 3, 4]).unwrap();
    assert_eq!(fine.counts(), [6, 12, 20]);
    assert_eq!(fine.len(), g.len() * 24);
    for face in 0..2 {
        for axis in 0..3 {
            close(
                g.cell_bounds()[face][axis].as_bohr(),
                fine.cell_bounds()[face][axis].as_bohr(),
            );
        }
    }
    close(g.cell_volume(), fine.cell_volume() * 24.0);
    assert_ne!(g.point(0), fine.point(0));
    assert_ne!(g.point(g.len() - 1), fine.point(fine.len() - 1));
    assert!(fine.point(fine.len()).is_none());
}

#[test]
fn whole_cell_expansion_embeds_the_old_dyadic_lattice_exactly() {
    let g = grid();
    let padding = [2, 1, 3];
    let large = g.expanded(padding).unwrap();
    assert_eq!(large.counts(), [7, 6, 11]);
    assert_eq!(large.spacing(), g.spacing());
    assert_eq!(large.cell_volume().to_bits(), g.cell_volume().to_bits());
    for i in 0..g.len() {
        let old = [i / 20, i / 5 % 4, i % 5];
        let j = ((old[0] + 2) * 6 + old[1] + 1) * 11 + old[2] + 3;
        assert_eq!(g.point(i), large.point(j));
    }
    for (a, padding) in padding.into_iter().enumerate() {
        let change = padding as f64 * g.spacing()[a].as_bohr();
        close(
            large.cell_bounds()[0][a].as_bohr(),
            g.cell_bounds()[0][a].as_bohr() - change,
        );
        close(
            large.cell_bounds()[1][a].as_bohr(),
            g.cell_bounds()[1][a].as_bohr() + change,
        );
    }
}

#[test]
fn box_and_spacing_controls_commute_with_scaled_cell_padding() {
    let g = grid();
    let a = g.expanded([1, 2, 3]).unwrap().subdivide([2, 4, 2]).unwrap();
    let b = g.subdivide([2, 4, 2]).unwrap().expanded([2, 8, 6]).unwrap();
    assert_eq!(a.counts(), b.counts());
    assert_eq!(a.cell_bounds(), b.cell_bounds());
    assert_eq!(coordinates(&a), coordinates(&b));
}

fn integrate(g: &Grid, quadratic: bool) -> f64 {
    let ctx = Ctx::new();
    let rho = vec![1.0; g.len()];
    let partition = Partition::new(&ctx, g, &rho).unwrap();
    assert_eq!(partition.basins().len(), 1);
    let values: Vec<_> = (0..g.len())
        .map(|i| {
            if quadratic {
                g.point(i)
                    .unwrap()
                    .into_iter()
                    .map(|p| p.as_bohr().powi(2))
                    .sum()
            } else {
                1.0
            }
        })
        .collect();
    let mut result = [0.0];
    partition
        .integrate_into(&ctx, &values, &mut result)
        .unwrap();
    result[0]
}

#[test]
fn refinement_conserves_volume_and_has_the_independent_midpoint_error() {
    let g = grid();
    let bounds = g.cell_bounds().map(|f| f.map(Length::as_bohr));
    let lengths: [f64; 3] = std::array::from_fn(|a| bounds[1][a] - bounds[0][a]);
    let volume: f64 = lengths.iter().product();
    let exact: f64 = (0..3)
        .map(|a| {
            (bounds[1][a].powi(3) - bounds[0][a].powi(3)) / 3.0
                * lengths[(a + 1) % 3]
                * lengths[(a + 2) % 3]
        })
        .sum();
    for divisions in [1, 2, 4] {
        let fine = g.subdivide([divisions; 3]).unwrap();
        close(integrate(&fine, false), volume);
        let predicted = volume
            * fine
                .spacing()
                .into_iter()
                .map(|h| h.as_bohr().powi(2))
                .sum::<f64>()
            / 12.0;
        close(exact - integrate(&fine, true), predicted);
    }
}

#[test]
fn invalid_divisors_overflow_point_limits_and_unrepresentable_refinements_are_refused() {
    let g = grid();
    for factors in [[0, 1, 1], [1, 0, 2], [1, 1, usize::MAX]] {
        assert!(g.subdivide(factors).is_err());
    }
    assert!(g.expanded([usize::MAX, 0, 0]).is_err());
    let full = Grid::new([Length::bohr(0.0); 3], [Length::bohr(1.0); 3], [128; 3]).unwrap();
    assert!(full.subdivide([2, 1, 1]).is_err());
    assert!(full.expanded([0, 0, 1]).is_err());
    let far = Grid::new(
        [1e16, 0.0, 0.0].map(Length::bohr),
        [8.0, 1.0, 1.0].map(Length::bohr),
        [2; 3],
    )
    .unwrap();
    assert!(far.subdivide([8, 1, 1]).is_err());
    assert_eq!(g.counts(), [3, 4, 5]);
}
