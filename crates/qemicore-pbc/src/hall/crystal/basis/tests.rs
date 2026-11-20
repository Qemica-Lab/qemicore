use super::*;
use std::collections::BTreeSet;

#[test]
fn retained_site_allowance_covers_labels_with_minimal_parameters() {
    assert!(size_of::<crate::Site>() + size_of::<crate::hall::crystal::SiteLabel>() <= 512);
}

fn multiply(a: Matrix, b: Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

#[test]
fn proper_axis_candidates_form_the_complete_ordered_rotation_group() {
    let all = candidates_in_order();
    assert_eq!(all.len(), MAX_BASIS_TRIALS);
    assert_eq!(all[0], Operation::IDENTITY.rotation);
    assert!(all[1..].windows(2).all(|p| p[0] < p[1]));
    let unique: BTreeSet<_> = all.iter().copied().collect();
    assert_eq!(unique.len(), 24);
    for &a in &all {
        let transpose = std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]));
        assert_eq!(multiply(a, transpose), Operation::IDENTITY.rotation);
        let orientation =
            a[0][0] * a[1][1] * a[2][2] + a[0][1] * a[1][2] * a[2][0] + a[0][2] * a[1][0] * a[2][1]
                - a[0][2] * a[1][1] * a[2][0]
                - a[0][1] * a[1][0] * a[2][2]
                - a[0][0] * a[1][2] * a[2][1];
        assert_eq!(orientation, 1);
        for &b in &all {
            assert!(unique.contains(&multiply(a, b)));
        }
    }
}

#[test]
fn signed_axis_transport_preserves_cartesian_positions_and_affine_action() {
    let rows = [[3., 0., 0.], [0.5, 4., 0.], [-0.25, 0.75, 5.]];
    let point = [0.125, -0.375, 1.25];
    let op = Operation {
        rotation: [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        translation: [0.25, -0.5, 0.75],
    };
    let apply = |o: Operation, p: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|i| {
            (0..3)
                .map(|j| f64::from(o.rotation[i][j]) * p[j])
                .sum::<f64>()
                + o.translation[i]
        })
    };
    for m in candidates_in_order() {
        let new = coordinate(m, point);
        let new_rows = lattice(m, rows);
        for i in 0..3 {
            let old: f64 = (0..3).map(|j| rows[j][i] * point[j]).sum();
            let mapped: f64 = (0..3).map(|j| new_rows[j][i] * new[j]).sum();
            assert_eq!(mapped.to_bits(), old.to_bits());
        }
        assert_eq!(
            coordinate(m, apply(op, point)).map(f64::to_bits),
            apply(operation(m, op), new).map(f64::to_bits)
        );
    }
    let special = [-0., 0., -0.5];
    assert_eq!(
        coordinate(Operation::IDENTITY.rotation, special).map(f64::to_bits),
        special.map(f64::to_bits)
    );
}
