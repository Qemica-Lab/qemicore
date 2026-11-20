//! Independent finite-image oracles, scaling and fail-closed geometry contracts.
use super::{cell, close, lattice};
use qemicore_common::{
    ctx::{Ctx, Progress, ProgressSink},
    units::Length,
};
use qemicore_pbc::{Lattice, voronoi};
use std::sync::Arc;

fn norm(p: [f64; 3]) -> f64 {
    p[0].hypot(p[1]).hypot(p[2])
}

// This independent oracle enumerates original-basis images, without using the
// production reduction, face geometry or descent. Fixtures below are short,
// well-conditioned bases and displacements in the central primitive cell.
fn exhaustive(lattice: &Lattice, point: [f64; 3]) -> f64 {
    let mut best = f64::INFINITY;
    let mut winner = [0; 3];
    for i in -4..=4 {
        for j in -4..=4 {
            for k in -4..=4 {
                let p = lattice
                    .cartesian([f64::from(i), f64::from(j), f64::from(k)])
                    .unwrap();
                let distance = norm([point[0] - p.x, point[1] - p.y, point[2] - p.z]);
                if distance < best {
                    best = distance;
                    winner = [i, j, k];
                }
            }
        }
    }
    assert!(winner.into_iter().all(|n: i32| n.abs() < 4));
    best
}

#[test]
fn closest_images_agree_with_independent_enumeration_and_lattice_translations() {
    let ctx = Ctx::new();
    for v in [
        [[1., 0., 0.], [0.5, 0.8, 0.], [0.2, 0.1, 1.3]],
        [[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]],
        [[-1., 1., 1.], [1., -1., 1.], [1., 1., -1.]],
        [[1.2, 0.2, 0.1], [0.3, 1.7, 0.1], [0.1, -0.2, 2.1]],
    ] {
        let c = cell(v);
        for i in -3..=3 {
            for j in -3..=3 {
                for k in -3..=3 {
                    let p = c
                        .lattice()
                        .cartesian([i, j, k].map(|n| f64::from(n) / 7.))
                        .unwrap();
                    let point = [p.x, p.y, p.z];
                    let expected = exhaustive(c.lattice(), point);
                    let actual = c.minimum_image(&ctx, point.map(Length::bohr)).unwrap();
                    close(norm(actual.map(Length::as_bohr)), expected);
                    // Verify the returned displacement differs by an integer
                    // lattice vector, not merely that its length happens to fit.
                    let delta = std::array::from_fn::<_, 3, _>(|a| point[a] - actual[a].as_bohr());
                    let shift = c
                        .lattice()
                        .fractional(qemicore_mol::Point::bohr(delta[0], delta[1], delta[2]))
                        .unwrap();
                    for x in shift {
                        close(x, x.round());
                    }
                    let t = c.lattice().cartesian([13., -9., 7.]).unwrap();
                    let translated = [p.x + t.x, p.y + t.y, p.z + t.z];
                    let image = c.minimum_image(&ctx, translated.map(Length::bohr)).unwrap();
                    close(norm(image.map(Length::as_bohr)), expected);
                }
            }
        }
    }
}

#[test]
fn fractional_rounding_is_not_mistaken_for_the_closest_cartesian_image() {
    let c = cell([[1., 0., 0.], [0.5, 3_f64.sqrt() / 2., 0.], [0., 0., 1.]]);
    let p = c.lattice().cartesian([0.49, 0.49, 0.]).unwrap();
    let input = [p.x, p.y, p.z];
    let image = c
        .minimum_image(&Ctx::new(), input.map(Length::bohr))
        .unwrap()
        .map(Length::as_bohr);
    assert!(norm(image) < norm(input) - 0.3);
    close(norm(image), exhaustive(c.lattice(), input));
    let sheared = cell([[1., 0., 0.], [7., 1., 0.], [-3., 2., 1.]]);
    let image = sheared
        .minimum_image(&Ctx::new(), [10.2, -7.3, 4.4].map(Length::bohr))
        .unwrap();
    for (a, b) in image.into_iter().zip([0.2, -0.3, 0.4]) {
        close(a.as_bohr(), b);
    }
}

#[test]
fn scaling_matches_fresh_geometry_and_image_covariance() {
    let v = [[1.2, 0.2, 0.1], [0.3, 1.7, 0.1], [0.1, -0.2, 2.1]];
    let c = cell(v);
    let ctx = Ctx::new().with_memory_limit(0);
    for factor in [0.125, 0.7, 1., 2., 10.] {
        let scaled = c.scaled(factor).unwrap();
        let rebuilt = cell(v.map(|p| p.map(|x| x * factor)));
        assert_eq!(scaled.lattice(), rebuilt.lattice());
        assert_eq!(scaled.faces().len(), rebuilt.faces().len());
        for (a, b) in scaled.faces().iter().zip(rebuilt.faces()) {
            assert_eq!(a.offset, b.offset);
            close(a.distance_bohr, b.distance_bohr);
            close(a.area_bohr2, b.area_bohr2);
        }
        let p = [0.73, -0.41, 1.24];
        let a = c.minimum_image(&ctx, p.map(Length::bohr)).unwrap();
        let b = scaled
            .minimum_image(&ctx, p.map(|x| Length::bohr(x * factor)))
            .unwrap();
        for (x, y) in a.into_iter().zip(b) {
            close(y.as_bohr(), factor * x.as_bohr());
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    for factor in [0., -1., f64::NAN, f64::INFINITY, 1e-12, 1e12] {
        assert!(c.scaled(factor).is_err());
    }
}

struct CancelOnFace(Ctx);
impl ProgressSink for CancelOnFace {
    fn emit(&self, progress: &Progress) {
        if progress.stage.ends_with("voronoi") {
            self.0.cancel_token().cancel();
        }
    }
}

#[test]
fn face_and_image_bits_are_identical_at_one_two_and_eight_workers() {
    let calculate = |workers| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let c = cell([[1.2, 0.2, 0.1], [0.3, 1.7, 0.1], [0.1, -0.2, 2.1]]);
                let faces: Vec<_> = c
                    .faces()
                    .iter()
                    .map(|f| (f.offset, f.distance_bohr.to_bits(), f.area_bohr2.to_bits()))
                    .collect();
                let image = c
                    .minimum_image(&Ctx::new(), [7.3, -0.9, 4.1].map(Length::bohr))
                    .unwrap();
                let cube = cell([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
                // All eight corner images tie. A strict descent terminates
                // deterministically without requiring a unique closest vector.
                let tie = cube
                    .minimum_image(&Ctx::new(), [Length::bohr(0.5); 3])
                    .unwrap();
                close(norm(tie.map(Length::as_bohr)), 3_f64.sqrt() / 2.);
                (
                    faces,
                    image.map(|x| x.as_bohr().to_bits()),
                    tie.map(|x| x.as_bohr().to_bits()),
                    c.candidates(),
                    c.volume_residual().to_bits(),
                    c.metric_residual().to_bits(),
                )
            })
    };
    assert_eq!(calculate(1), calculate(2));
    assert_eq!(calculate(1), calculate(8));
    assert!(size_of::<voronoi::Cell>() < 4096);
}

#[test]
fn in_flight_cancellation_invalid_images_and_work_exhaustion_fail_closed() {
    let c = cell([[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]]);
    let ctx = Ctx::new().with_memory_limit(voronoi::WORKSPACE_BYTES);
    let run = ctx
        .child("run")
        .with_progress(Arc::new(CancelOnFace(ctx.child("cancel"))));
    assert_eq!(
        voronoi::build(&run, c.lattice()).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        c.minimum_image(&ctx, [Length::bohr(0.); 3])
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    let ctx = Ctx::new();
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e20] {
        assert!(
            c.minimum_image(&ctx, [value, 0., 0.].map(Length::bohr))
                .is_err()
        );
    }
    // Native lattice admission does not imply the complete face search fits
    // its own work envelope. This skew high-aspect cell must refuse, not truncate.
    let stretched = lattice([[1e-5, 0., 0.], [0., 1., 0.], [0., 0.25, 1e5]]);
    let error = voronoi::build(&ctx, &stretched).unwrap_err();
    assert!(error.to_string().contains("work limit"), "{error}");
    assert_eq!(ctx.memory().used(), 0);
}
