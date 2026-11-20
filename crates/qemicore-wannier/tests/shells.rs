//! Finite-difference vectors: the completeness relation of Marzari and
//! Vanderbilt (1997, Appendix B) for the lattices the search must handle, and
//! the textbook shell sizes of the cubic and hexagonal meshes.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    reason = "tests compare exact values and index small fixed tables"
)]

mod common;

use qemicore_pbc::Lattice;
use qemicore_wannier::overlaps::{self, Construction, Shells};

/// `Σ_b w_b b_α b_β − δ_αβ`, recomputed here from the returned vectors.
fn deviation(shells: &Shells) -> f64 {
    let mut worst: f64 = 0.0;
    for alpha in 0..3 {
        for beta in 0..3 {
            let total: f64 = shells
                .vectors
                .iter()
                .map(|b| b.weight * b.cartesian[alpha] * b.cartesian[beta])
                .sum();
            worst = worst.max((total - f64::from(u8::from(alpha == beta))).abs());
        }
    }
    worst
}

fn checked(lattice: &Lattice, mesh: [usize; 3]) -> Shells {
    let shells = overlaps::shells(lattice, mesh).unwrap();
    assert!(
        deviation(&shells) < 1e-12,
        "{mesh:?}: {}",
        deviation(&shells)
    );
    assert!(shells.completeness < 1e-12);
    // Every vector is an integer combination of mesh steps, has a positive
    // weight, and comes with its opposite.
    let reciprocal = lattice.reciprocal_vectors();
    for (index, b) in shells.vectors.iter().enumerate() {
        assert!(b.weight > 0.0);
        for axis in 0..3 {
            let rebuilt: f64 = (0..3)
                .map(|i| f64::from(b.steps[i]) * reciprocal[i][axis] / mesh[i] as f64)
                .sum();
            assert!((rebuilt - b.cartesian[axis]).abs() < 1e-13);
        }
        let opposite = shells.opposite(index);
        assert_ne!(opposite, index);
        assert_eq!(shells.vectors[opposite].steps, b.steps.map(|s| -s));
        assert_eq!(shells.vectors[opposite].weight, b.weight);
    }
    shells
}

#[test]
fn cubic_meshes_take_their_textbook_first_shells() {
    // Simple cubic: six neighbours, w = 1/(2 b²) = 3/(Z b²) with Z = 6.
    let sc = checked(&common::cubic(5.0), [4, 4, 4]);
    assert_eq!(sc.construction, Construction::ShellSearch);
    assert_eq!(sc.vectors.len(), 6);
    let b = std::f64::consts::TAU / 20.0;
    for v in &sc.vectors {
        assert!((v.weight - 0.5 / (b * b)).abs() < 1e-12 / (b * b));
    }
    // A face-centred direct lattice has body-centred reciprocal steps: eight
    // neighbours along (111), w = 3/(8 b²).
    let fcc = checked(&common::fcc(10.2), [4, 4, 4]);
    assert_eq!(fcc.construction, Construction::ShellSearch);
    assert_eq!(fcc.vectors.len(), 8);
    let length2: f64 = fcc.vectors[0].cartesian.iter().map(|x| x * x).sum();
    for v in &fcc.vectors {
        assert!((v.weight * length2 - 0.375).abs() < 1e-12);
    }
    // A body-centred direct lattice has face-centred reciprocal steps: twelve
    // neighbours, w = 3/(12 b²).
    let bcc = checked(&common::bcc(6.0), [3, 3, 3]);
    assert_eq!(bcc.vectors.len(), 12);
    let length2: f64 = bcc.vectors[0].cartesian.iter().map(|x| x * x).sum();
    for v in &bcc.vectors {
        assert!((v.weight * length2 - 0.25).abs() < 1e-12);
    }
}

#[test]
fn hexagonal_anisotropic_and_single_point_meshes_are_complete() {
    // Hexagonal: two vectors along c and six in the plane.
    let hex = checked(&common::hexagonal(4.6, 12.0), [6, 6, 2]);
    assert_eq!(hex.construction, Construction::ShellSearch);
    assert_eq!(hex.vectors.len(), 8);
    // An orthorhombic mesh needs three shells of two vectors, each with its own weight.
    let ortho = checked(
        &common::lattice([[3.0, 0.0, 0.0], [0.0, 4.5, 0.0], [0.0, 0.0, 7.0]]),
        [5, 3, 2],
    );
    assert_eq!(ortho.vectors.len(), 6);
    // A direction with one mesh point steps by the whole reciprocal vector.
    let chain = checked(
        &common::lattice([[2.5, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]),
        [8, 1, 1],
    );
    assert!(chain.vectors.iter().any(|b| b.steps == [0, 1, 0]));
    checked(&common::cubic(6.0), [1, 1, 1]);
}

#[test]
fn a_triclinic_mesh_is_complete_with_positive_weights() {
    let triclinic = common::lattice([[4.1, 0.3, -0.2], [1.2, 5.3, 0.4], [-0.7, 1.9, 6.2]]);
    for mesh in [[3, 3, 3], [4, 2, 5], [1, 6, 2]] {
        let shells = checked(&triclinic, mesh);
        // Six pairs is what a general lattice needs: six independent tensors b bᵀ.
        assert!(shells.vectors.len() >= 12, "{:?}", shells.construction);
    }
    // A strongly sheared cell, where the nearest-shell search cannot succeed
    // with positive weights and the superbase construction must.
    let sheared = common::lattice([[3.0, 0.0, 0.0], [2.6, 3.1, 0.0], [2.2, 1.4, 3.4]]);
    checked(&sheared, [4, 4, 4]);
}

#[test]
fn malformed_meshes_are_refused() {
    let lattice = common::cubic(5.0);
    assert!(overlaps::shells(&lattice, [0, 2, 2]).is_err());
    assert!(overlaps::shells(&lattice, [100, 100, 100]).is_err());
}
