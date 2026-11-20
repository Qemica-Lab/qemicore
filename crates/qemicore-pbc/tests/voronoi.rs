//! Closed polyhedra, basis maps and finite-resource native Voronoi checks.
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::{
    Lattice,
    voronoi::{self, Cell},
};

#[path = "voronoi/images.rs"]
mod images;

fn lattice(v: [[f64; 3]; 3]) -> Lattice {
    Lattice::new(v.map(|v| v.map(Length::bohr))).unwrap()
}
fn cell(v: [[f64; 3]; 3]) -> Cell {
    voronoi::build(&Ctx::new(), &lattice(v)).unwrap()
}
fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() < 2e-11 * (1. + a.abs() + b.abs()),
        "{a} vs {b}"
    );
}

#[test]
fn orthorhombic_faces_have_exact_axis_areas_and_lengths() {
    let c = cell([[2., 0., 0.], [0., 3., 0.], [0., 0., 4.]]);
    assert_eq!(c.faces().len(), 6);
    assert_eq!(c.candidates(), 0);
    for face in c.faces() {
        let axis = face.offset.iter().position(|&x| x != 0).unwrap();
        assert_eq!(face.offset[axis].abs(), 1);
        close(face.distance_bohr, [2., 3., 4.][axis]);
        close(face.area_bohr2, [12., 8., 6.][axis]);
    }
    close(c.volume_residual(), 0.);
    close(c.metric_residual(), 0.);
    // Analytic orthogonal faces do not enumerate millions of irrelevant points.
    let stretched = cell([[1e-5, 0., 0.], [0., 1., 0.], [0., 0., 1e5]]);
    assert_eq!(stretched.faces().len(), 6);
    assert_eq!(stretched.candidates(), 0);
}

#[test]
fn fcc_rhombic_dodecahedron_and_bcc_truncated_octahedron_match_closed_geometry() {
    let fcc = cell([[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]]);
    assert_eq!(fcc.faces().len(), 12);
    assert!(fcc.candidates() > 0);
    for face in fcc.faces() {
        close(face.distance_bohr, 2_f64.sqrt());
        close(face.area_bohr2, 1. / 2_f64.sqrt());
    }
    let bcc = cell([[-1., 1., 1.], [1., -1., 1.], [1., 1., -1.]]);
    assert_eq!(bcc.faces().len(), 14);
    let mut square = 0;
    for face in bcc.faces() {
        if (face.distance_bohr - 2.).abs() < 1e-12 {
            square += 1;
            close(face.area_bohr2, 0.5);
        } else {
            close(face.distance_bohr, 3_f64.sqrt());
            close(face.area_bohr2, 3. * 3_f64.sqrt() / 4.);
        }
    }
    assert_eq!(square, 6);
}

#[test]
fn hexagonal_prism_has_six_rectangles_and_two_hexagons() {
    let c = cell([[1., 0., 0.], [-0.5, 3_f64.sqrt() / 2., 0.], [0., 0., 2.]]);
    assert_eq!(c.faces().len(), 8);
    let mut caps = 0;
    for face in c.faces() {
        if face.offset[2] == 0 {
            close(face.distance_bohr, 1.);
            close(face.area_bohr2, 2. / 3_f64.sqrt());
        } else {
            caps += 1;
            close(face.distance_bohr, 2.);
            close(face.area_bohr2, 3_f64.sqrt() / 2.);
        }
    }
    assert_eq!(caps, 2);
}

#[test]
fn sheared_integer_bases_preserve_physical_faces_in_original_indices() {
    let input = lattice([[1., 0., 0.], [7., 1., 0.], [-3., 2., 1.]]);
    let c = voronoi::build(&Ctx::new(), &input).unwrap();
    assert_eq!(c.lattice(), &input);
    assert_eq!(c.faces().len(), 6);
    for face in c.faces() {
        close(face.distance_bohr, 1.);
        close(face.area_bohr2, 1.);
        let p = input.cartesian(face.offset.map(|n| n as f64)).unwrap();
        close(p.x.abs() + p.y.abs() + p.z.abs(), 1.);
    }
    assert!(
        c.faces()
            .iter()
            .any(|f| f.offset.iter().any(|x| x.abs() > 1))
    );
}

#[test]
fn rotation_reflection_scale_and_generic_skew_preserve_the_same_faces() {
    for v in [
        [[1.2, 0.2, 0.1], [0.3, 1.7, 0.1], [0.1, -0.2, 2.1]],
        [[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]],
    ] {
        let a = cell(v);
        let b = cell(v.map(|p| {
            [
                2. * (0.6 * p[0] - 0.8 * p[1]),
                2. * (0.8 * p[0] + 0.6 * p[1]),
                -2. * p[2],
            ]
        }));
        assert_ne!(a.lattice().is_right_handed(), b.lattice().is_right_handed());
        assert_eq!(a.faces().len(), b.faces().len());
        for (x, y) in a.faces().iter().zip(b.faces()) {
            assert_eq!(x.offset, y.offset);
            close(y.distance_bohr, 2. * x.distance_bohr);
            close(y.area_bohr2, 4. * x.area_bohr2);
        }
        assert!(a.metric_residual() < 1e-12 && b.metric_residual() < 1e-12);
    }
}

#[test]
fn exact_short_occupied_and_cancelled_contexts_return_no_partial_geometry() {
    let input = lattice([[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]]);
    let ctx = Ctx::new().with_memory_limit(voronoi::WORKSPACE_BYTES);
    let geometry = voronoi::build(&ctx, &input).unwrap();
    assert_eq!(geometry.faces().len(), 12);
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        voronoi::build(&ctx, &input).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    let short = Ctx::new().with_memory_limit(voronoi::WORKSPACE_BYTES - 1);
    assert_eq!(
        voronoi::build(&short, &input).unwrap_err().code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        voronoi::build(&ctx, &input).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
