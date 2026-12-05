//! Bare Coulomb integrals: the kernel against closed forms for Gaussian
//! charges, the Madelung constant against its literature value, and the
//! interactions of model Wannier functions against the same closed forms.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values and index small fixed tables"
)]

mod common;

use common::{Model, Orbital};
use qemicore_common::ctx::Ctx;
use qemicore_tensor::{complex::Complex, special::erfc};
use qemicore_wannier::{
    interactions::{self, Controls, Kernel, Kind},
    interpolate, mlwf,
    model::{self, Basis, Inputs, Subspace},
    overlaps::{self, Trial},
};

/// A normalised Gaussian charge `(α/π)^{3/2} exp(−α r²)` at the origin of a
/// cubic box, with its nearest periodic images, on an `n³` grid.
fn gaussian(alpha: f64, side: f64, n: usize) -> Vec<Complex> {
    let norm = (alpha / std::f64::consts::PI).powf(1.5);
    let line: Vec<f64> = (0..n)
        .map(|i| {
            let x = side * i as f64 / n as f64;
            (-2..=2)
                .map(|image| (-alpha * (x + side * f64::from(image)).powi(2)).exp())
                .sum()
        })
        .collect();
    let mut out = Vec::with_capacity(n * n * n);
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                out.push(Complex::real(norm * line[i] * line[j] * line[k]));
            }
        }
    }
    out
}

#[test]
fn the_madelung_constant_of_a_cubic_lattice_is_the_literature_value() {
    let ctx = Ctx::new();
    // ξ L = 2.837297479…: the potential of a simple cubic array of unit
    // charges in a neutralising background (Makov and Payne, Phys. Rev. B 51,
    // 4014 (1995), quote 2.8373; the further digits are the standard value of
    // this lattice sum).
    for side in [5.0, 16.0] {
        let xi = interactions::madelung(&ctx, &common::cubic(side)).unwrap();
        assert!((xi * side - 2.837_297_479_48).abs() < 1e-8, "{}", xi * side);
    }
}

#[test]
fn gaussian_charges_reproduce_their_closed_form_repulsion_with_the_stated_finite_size_error() {
    let ctx = Ctx::new();
    let (alpha, beta) = (1.2_f64, 0.8_f64);
    // Self-repulsion of a Gaussian charge: ∫∫ρρ/|r−r'| = √(2α/π).
    let exact = (2.0 * alpha / std::f64::consts::PI).sqrt();
    let mut errors = Vec::new();
    for (side, n) in [(8.0_f64, 24_usize), (10.0, 30), (12.0, 36)] {
        let kernel = Kernel::new(&ctx, &common::cubic(side), [n; 3]).unwrap();
        let rho = kernel.transform(&ctx, &gaussian(alpha, side, n)).unwrap();
        assert!((rho[0].re - 1.0).abs() < 1e-10);
        let value = kernel.energy(&rho, &rho, [0; 3], [1; 3]);
        assert!(value.im.abs() < 1e-14);
        // The leading excess: (2π/3Ω)(Q_a + Q_b) with Q = 3/(2α).
        let excess = 2.0 * std::f64::consts::PI / (alpha * side.powi(3));
        let error = value.re - exact;
        println!(
            "Gaussian self-repulsion, L = {side}: {:.8} (exact {exact:.8}), error {error:.3e}, leading term {excess:.3e}",
            value.re
        );
        assert!(error > 0.0);
        assert!(
            (error - excess).abs() < 0.05 * excess,
            "{error} vs {excess}"
        );
        errors.push(error);
    }
    assert!(errors[0] > errors[1] && errors[1] > errors[2]);
    // The error falls as L⁻³: (12/8)³ = 3.375 between the first and the last.
    assert!((errors[0] / errors[2] - 3.375).abs() < 0.1);

    // Two different Gaussians a distance d apart: erf(μ d)/d, μ² = αβ/(α+β).
    let (side, n) = (12.0_f64, 36_usize);
    let kernel = Kernel::new(&ctx, &common::cubic(side), [n; 3]).unwrap();
    let a = kernel.transform(&ctx, &gaussian(alpha, side, n)).unwrap();
    let b = kernel.transform(&ctx, &gaussian(beta, side, n)).unwrap();
    let mu = (alpha * beta / (alpha + beta)).sqrt();
    // The shift is in units of the box divided by `divisions`: a quarter box.
    let d = side / 4.0;
    let pair = kernel.energy(&a, &b, [1, 0, 0], [4, 4, 4]);
    let reverse = kernel.energy(&b, &a, [-1, 0, 0], [4, 4, 4]);
    let exact_pair = (1.0 - erfc(mu * d)) / d;
    let excess =
        2.0 * std::f64::consts::PI / (3.0 * side.powi(3)) * (1.5 / alpha + 1.5 / beta + d * d);
    println!(
        "two Gaussians at d = {d}: {:.8} (exact {exact_pair:.8}), error {:.3e}, leading term {excess:.3e}",
        pair.re,
        pair.re - exact_pair
    );
    assert!((pair.re - reverse.re).abs() < 1e-13 && pair.im.abs() < 1e-13);
    assert!(((pair.re - exact_pair) - excess).abs() < 0.15 * excess);
    // Same centre, different widths: 2μ/√π.
    let together = kernel.energy(&a, &b, [0; 3], [1; 3]).re;
    let exact_together = 2.0 * mu / std::f64::consts::PI.sqrt();
    let excess = 2.0 * std::f64::consts::PI / (3.0 * side.powi(3)) * (1.5 / alpha + 1.5 / beta);
    assert!(((together - exact_together) - excess).abs() < 0.05 * excess);
}

/// One wide s orbital per cubic cell; the cell grid is fine enough to hold
/// products of two states.
fn wide(mesh: usize) -> Model {
    Model {
        a: 4.5,
        mesh: [mesh; 3],
        nmax: 4,
        orbitals: vec![Orbital {
            centre: [0.0; 3],
            width: 0.75,
        }],
        hoppings: vec![([0, 0, 0], vec![Complex::real(0.1)])],
        seed: 5,
        grid: Some(20),
    }
}

#[test]
fn model_wannier_functions_have_gaussian_interactions_that_converge_with_the_mesh() {
    let ctx = Ctx::new();
    // The Wannier function is exp(−r²/2σ²) up to an orthogonalisation of
    // order exp(−a²/4σ²) = 1e-4, so its density is a Gaussian charge with
    // α = 1/σ² and U = √(2/π)/σ.
    let sigma = 0.75_f64;
    let exact = (2.0 / std::f64::consts::PI).sqrt() / sigma;
    let mut corrected = Vec::new();
    for mesh in [2, 3] {
        let built = wide(mesh).build(&ctx);
        let trials = [Trial::gaussian([0.0; 3], 0, 0, sigma)];
        let overlaps = overlaps::run(&ctx, &built.bloch, 0..1, &trials).unwrap();
        let wannier = mlwf::run(&ctx, &built.bloch, &overlaps, &mlwf::Controls::default()).unwrap();
        let shells = usize::from(mesh > 2);
        let v = interactions::run(
            &ctx,
            &built.bloch,
            &wannier,
            &Controls {
                shells,
                exchange: true,
            },
        )
        .unwrap();
        assert_eq!(v.kind, Kind::Bare);
        assert!(v.norm_defect < 1e-10 && v.imaginary < 1e-12);
        let u = v.density[0];
        // The exact finite-size excess of a Gaussian of second moment 3σ²/2.
        let leading = 2.0 * std::f64::consts::PI * sigma * sigma / v.supercell_volume;
        println!(
            "model U on a {mesh}³ mesh: {u:.6} Ha (Gaussian {exact:.6}), stated excess {:.3e}, Gaussian excess {leading:.3e}",
            v.density_finite_size[0]
        );
        assert!(u > exact);
        // The stated excess uses the mesh's finite-difference spread, which
        // is below the true second moment on a coarse mesh.
        assert!(v.density_finite_size[0] > 0.0 && v.density_finite_size[0] <= leading * 1.001);
        assert!(((u - exact) - leading).abs() < 0.2 * leading);
        assert_eq!(v.exchange, vec![u]);
        corrected.push((u, u - leading));
        if mesh == 3 {
            // Nearest neighbours: two Gaussian charges a lattice constant
            // apart, erf(d/(σ√2))/d, six of them and all equal.
            assert_eq!(v.intersite.len(), 6);
            let d = 4.5_f64;
            let pair = (1.0 - erfc(d / (sigma * 2.0_f64.sqrt()))) / d;
            for shell in &v.intersite {
                assert!((shell.values[0] - v.intersite[0].values[0]).abs() < 1e-10);
                assert!(shell.values[0] > 0.0 && shell.values[0] < u);
                let error = shell.values[0] - pair;
                assert!(
                    error > 0.0
                        && (error - shell.finite_size[0]).abs() < 0.5 * shell.finite_size[0]
                );
            }
            println!(
                "model V at d = {d}: {:.6} Ha (point-like {pair:.6}), stated excess {:.3e}",
                v.intersite[0].values[0], v.intersite[0].finite_size[0]
            );
            // The model object carries the interaction terms.
            let tb = interpolate::run(&ctx, &built.bloch, &wannier).unwrap();
            let subspace = Subspace::Isolated(0..1);
            let downfolded = model::run(
                &ctx,
                &Inputs {
                    bloch: &built.bloch,
                    wannier: &wannier,
                    tight_binding: &tb,
                    interactions: Some(&v),
                    subspace: &subspace,
                    reference: None,
                    coarser: None,
                },
            )
            .unwrap();
            assert!((downfolded.filling - 2.0).abs() < 1e-12);
            assert_eq!(downfolded.hubbard.u.as_ref().unwrap()[0], u);
            let finite = downfolded.error("interaction.finite_size").unwrap();
            assert_eq!(finite.basis, Basis::Heuristic);
            assert_eq!(finite.value, Some(v.density_finite_size[0]));
            let dropped = downfolded.error("hubbard.dropped_interaction.max").unwrap();
            assert!((dropped.value.unwrap() - v.intersite[0].values[0]).abs() < 1e-10);
            let screening = downfolded.error("screening.model").unwrap();
            assert!(screening.value.is_none());
            assert_eq!(screening.basis, Basis::Heuristic);
            // With an interaction beside the Kohn-Sham one-body part, the mean
            // field left in that part is named, without a number.
            let counted = downfolded.error("one_body.double_counting").unwrap();
            assert!(counted.value.is_none());
            assert_eq!(counted.basis, Basis::Heuristic);
            assert!(counted.detail.contains("not subtracted"));
            assert!(
                downfolded
                    .error("downfolding.total")
                    .unwrap()
                    .value
                    .is_none()
            );
        } else {
            // On a 2³ mesh every neighbour is its own periodic image.
            assert!(interactions::run(&ctx, &built.bloch, &wannier, &Controls::default()).is_err());
        }
    }
    // The raw values converge from above; removing the leading term leaves a
    // much smaller change between the meshes.
    assert!(corrected[0].0 > corrected[1].0);
    assert!((corrected[0].1 - corrected[1].1).abs() < 0.2 * (corrected[0].0 - corrected[1].0));
}
