//! A gradient-corrected or hybrid X2C Kohn-Sham Hessian on a coordinate axis.
//!
//! Along an axis the functional's Fock derivative for a transverse
//! displacement vanishes by symmetry, and what the quadrature returns for it is
//! rounding noise of either sign. Until 2026-10-12 that noise was measured
//! against itself and the job was refused under `cphf.open_shell` in any basis
//! larger than STO-3G. It is now resolved against the Fock matrix being
//! differentiated, as on the paired route.
use super::*;

fn on_axis(family: &str, functional: &str, geom: &str) -> JobSpec {
    let open = family == "X2C-UKS";
    let v = json!({"mol":{"geom":geom,"charge":i32::from(open),"mult":if open {2}else{1}},
        "method":{"method":family,"basis":"6-31G","functional":functional},
        "task":{"prop":"frequencies"},
        "engine":{"convergence":1e-11,"max_iterations":256,
            "grid":{"radial":24,"angular_degree":11,"prune":false}}});
    JobSpec::from_json(&v.to_string()).unwrap()
}

fn modes(spec: &JobSpec) -> Vec<f64> {
    let ctx = Ctx::new();
    let r = execute(&ctx, spec).unwrap();
    assert_eq!(
        r.status,
        Status::Warn,
        "{} {}: {:?}",
        spec.method.method,
        spec.method.functional,
        r.error
    );
    assert_eq!(ctx.memory().used(), 0);
    r.x2c.unwrap().frequencies.unwrap().harmonic.wavenumbers
}

/// The stretch is the largest mode; everything else is a translation or a
/// rotation the quadrature does not hold exactly at zero.
fn stretch(wavenumbers: &[f64]) -> f64 {
    wavenumbers.iter().copied().fold(f64::MIN, f64::max)
}

#[test]
fn gradient_corrected_and_hybrid_hessians_along_an_axis_run_and_match_a_turned_molecule() {
    // The same bond, along z and turned to a general direction.
    let r = 0.74_f64;
    let (a, b, c) = (0.36_f64, 0.48_f64, 0.8_f64);
    let axis = format!("H 0 0 0\nH 0 0 {r}");
    let turned = format!("H 0 0 0\nH {} {} {}", a * r, b * r, c * r);
    for (family, functional) in [("X2C-RKS", "PBE"), ("X2C-RKS", "B3LYP"), ("X2C-UKS", "PBE")] {
        let along = stretch(&modes(&on_axis(family, functional, &axis)));
        let general = stretch(&modes(&on_axis(family, functional, &turned)));
        assert!(along > 1000., "{family} {functional}: {along}");
        // Rotation agreement is the quadrature's, not the Hessian's: an
        // unpruned (24, 11) grid is not rotationally invariant.
        assert!(
            (along - general).abs() < 0.02 * general,
            "{family} {functional}: {along} on the axis, {general} turned"
        );
    }
}

#[test]
fn a_bond_in_a_coordinate_plane_runs() {
    for (family, functional) in [("X2C-RKS", "PBE"), ("X2C-UKS", "PBE0")] {
        let w = modes(&on_axis(family, functional, "H 0 0 0\nH 0.3 0 0.72"));
        assert!(stretch(&w) > 1000., "{family} {functional}: {w:?}");
    }
}
