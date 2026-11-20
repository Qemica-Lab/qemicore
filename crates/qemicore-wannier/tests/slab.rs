//! The slab-truncated Coulomb interaction of an isolated sheet
//! ([`interactions::Coulomb::Slab`]) against closed forms: two modulated
//! Gaussian sheets (with the image sum of the periodic interaction as a
//! second closed form), two uniform sheets (the planar potential `−2π|z|`),
//! Gaussian charges in a sheet with the two-dimensional Madelung constant,
//! and model Wannier functions, with the refusals, cancellation and thread
//! count independence of the assembly.
#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values and index small fixed tables"
)]

mod common;

use common::{Model, Orbital};
use qemicore_common::{QError, ctx::Ctx};
use qemicore_tensor::{complex::Complex, special::erfc};
use qemicore_wannier::{
    interactions::{self, Controls, Coulomb, Kernel, SLAB_LEAK},
    mlwf,
    overlaps::{self, Trial},
};

const PI: f64 = std::f64::consts::PI;

fn erf(x: f64) -> f64 {
    1.0 - erfc(x)
}

/// `∫∫ g_a(z) g_b(z') exp(−q|z − z'|)` for unit Gaussians of variances `va`,
/// `vb` centred `d` apart.
fn overlap(q: f64, va: f64, vb: f64, d: f64) -> f64 {
    let s = (va + vb).sqrt();
    let root = std::f64::consts::SQRT_2 * s;
    0.5 * (0.5 * q * q * s * s).exp()
        * ((-q * d).exp() * erfc((q * s * s - d) / root)
            + (q * d).exp() * erfc((q * s * s + d) / root))
}

/// A unit Gaussian profile of variance `v` at `centre` along the third axis,
/// with its periodic images, on `n` points of a period `length`.
fn profile(v: f64, centre: f64, length: f64, n: usize) -> Vec<f64> {
    let norm = 1.0 / (2.0 * PI * v).sqrt();
    (0..n)
        .map(|l| {
            let z = length * l as f64 / n as f64;
            (-3..=3)
                .map(|image| {
                    let u = z - centre + length * f64::from(image);
                    norm * (-0.5 * u * u / v).exp()
                })
                .sum()
        })
        .collect()
}

/// `ρ(x, y, z) = p(x, y) g(z)` on the grid `dims` of a square box.
fn sheet_density(dims: [usize; 3], plane: impl Fn(usize, usize) -> f64, g: &[f64]) -> Vec<Complex> {
    let mut out = Vec::with_capacity(dims[0] * dims[1] * dims[2]);
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for l in 0..dims[2] {
                out.push(Complex::real(plane(i, j) * g[l]));
            }
        }
    }
    out
}

#[test]
fn modulated_sheets_interact_as_isolated_ones_and_the_periodic_kernel_adds_their_images() {
    let ctx = Ctx::new();
    let (side, height) = (8.0, 24.0);
    let dims = [16, 16, 96];
    let lattice = common::lattice([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, height]]);
    let k = std::f64::consts::TAU / side;
    let cosine = |i: usize, _: usize| (k * side * i as f64 / dims[0] as f64).cos();
    let (va, za, vb, zb) = (0.9, 1.0, 0.5, -1.5);
    let a = sheet_density(dims, cosine, &profile(va, za, height, dims[2]));
    let b = sheet_density(dims, cosine, &profile(vb, zb, height, dims[2]));
    // Per box: (A/2)(2π/K) ∫∫ g_a g_b exp(−K|z − z'|), A = side².
    let isolated = 0.5 * side * side * std::f64::consts::TAU / k * overlap(k, va, vb, za - zb);
    let images: f64 = (-6..=6)
        .map(|n| {
            0.5 * side * side * std::f64::consts::TAU / k
                * overlap(k, va, vb, za - zb + height * f64::from(n))
        })
        .sum();
    for (coulomb, expected) in [(Coulomb::Slab, isolated), (Coulomb::Periodic, images)] {
        let kernel = Kernel::with_coulomb(&ctx, &lattice, dims, coulomb).unwrap();
        assert_eq!(kernel.coulomb(), coulomb);
        let (ta, tb) = (
            kernel.transform(&ctx, &a).unwrap(),
            kernel.transform(&ctx, &b).unwrap(),
        );
        // No charge: the Q = 0 term does not enter.
        assert!(ta[0].abs() < 1e-12);
        let value = kernel.energy(&ta, &tb, [0; 3], [1; 3]);
        println!("{coulomb:?}: {:.12} against {expected:.12}", value.re);
        assert!(
            (value.re - expected).abs() < 1e-10 * expected.abs(),
            "{coulomb:?}"
        );
        assert!(value.im.abs() < 1e-12);
    }
    // The images are not small here: K h = 2π·3.
    assert!((images - isolated).abs() > 1e-9 * isolated);
}

#[test]
fn uniform_sheets_feel_the_planar_potential_of_each_other() {
    // Two uniform sheets of unit areal charge: per box of area A the
    // interaction is −2π A ⟨|z − z'|⟩ plus a constant (the dropped
    // divergence), so differences between separations are closed forms.
    let ctx = Ctx::new();
    let (side, height) = (6.0, 30.0);
    let dims = [6, 6, 120];
    let lattice = common::lattice([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, height]]);
    let kernel = Kernel::with_coulomb(&ctx, &lattice, dims, Coulomb::Slab).unwrap();
    let mean_distance = |d: f64, s2: f64| {
        let s = s2.sqrt();
        s * (2.0 / PI).sqrt() * (-0.5 * d * d / s2).exp() + d * erf(d / (s * 2.0_f64.sqrt()))
    };
    let (va, vb) = (0.6, 0.8);
    let a = kernel
        .transform(
            &ctx,
            &sheet_density(dims, |_, _| 1.0, &profile(va, 0.0, height, dims[2])),
        )
        .unwrap();
    let energy = |d: f64| {
        let b = kernel
            .transform(
                &ctx,
                &sheet_density(dims, |_, _| 1.0, &profile(vb, d, height, dims[2])),
            )
            .unwrap();
        kernel.energy(&a, &b, [0; 3], [1; 3]).re
    };
    let reference = energy(0.5);
    for d in [1.0, 2.5, 4.0] {
        let measured = energy(d) - reference;
        let expected =
            -2.0 * PI * side * side * (mean_distance(d, va + vb) - mean_distance(0.5, va + vb));
        assert!(
            (measured - expected).abs() < 1e-9 * expected.abs(),
            "{d}: {measured} {expected}"
        );
    }
}

/// A normalised 3D Gaussian `exp(−r²/2v)` at `centre` (Cartesian, Bohr) in
/// the box with orthogonal sides `sides`, with its nearest images.
fn gaussian(v: f64, centre: [f64; 3], sides: [f64; 3], dims: [usize; 3]) -> Vec<Complex> {
    let lines: Vec<Vec<f64>> = (0..3)
        .map(|axis| {
            let norm = 1.0 / (2.0 * PI * v).sqrt();
            (0..dims[axis])
                .map(|i| {
                    let x = sides[axis] * i as f64 / dims[axis] as f64;
                    (-2..=2)
                        .map(|image| {
                            let u = x - centre[axis] + sides[axis] * f64::from(image);
                            norm * (-0.5 * u * u / v).exp()
                        })
                        .sum()
                })
                .collect()
        })
        .collect();
    let mut out = Vec::with_capacity(dims.iter().product());
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for l in 0..dims[2] {
                out.push(Complex::real(lines[0][i] * lines[1][j] * lines[2][l]));
            }
        }
    }
    out
}

#[test]
fn gaussian_charges_in_a_sheet_repel_as_isolated_ones_with_the_two_dimensional_madelung_constant() {
    // A square in-plane lattice of side 20 Bohr, 24 Bohr high. The
    // quadrupole term of the in-plane images is M : ⟨u u⟩/2 with
    // M = S₃ diag(½, ½, −1) by symmetry: zero for an isotropic separation
    // (one charge with itself) and for a separation with
    // d_x² + d_y² = 2 d_z²; the higher terms are summed below.
    let ctx = Ctx::new();
    let sides = [20.0, 20.0, 24.0];
    let dims = [60, 60, 72];
    let lattice = common::lattice([
        [sides[0], 0.0, 0.0],
        [0.0, sides[1], 0.0],
        [0.0, 0.0, sides[2]],
    ]);
    let kernel = Kernel::with_coulomb(&ctx, &lattice, dims, Coulomb::Slab).unwrap();
    let v = 0.5;
    let centre = [10.0, 10.0, 12.0];
    let a = kernel
        .transform(&ctx, &gaussian(v, centre, sides, dims))
        .unwrap();
    assert!((a[0].re - 1.0).abs() < 1e-12);
    let own = kernel.energy(&a, &a, [0; 3], [1; 3]).re;
    let exact_own = 1.0 / (PI * v).sqrt();
    println!("self: {own:.10} against {exact_own:.10}");
    assert!((own - exact_own).abs() < 2e-6, "{own} {exact_own}");
    let d = [1.5, 1.5, 1.5];
    let b = kernel
        .transform(
            &ctx,
            &gaussian(v, std::array::from_fn(|i| centre[i] + d[i]), sides, dims),
        )
        .unwrap();
    let pair = kernel.energy(&a, &b, [0; 3], [1; 3]).re;
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    // The isolated pair plus what the in-plane images add beyond those of a
    // charge with itself, Σ_{T≠0} (1/|d + T| − 1/|T|), summed directly (the
    // images are 20 Bohr apart and do not overlap): absolutely convergent,
    // its quadrupole part zero by the choice of d.
    let mut images = 0.0;
    for i in -150_i32..=150 {
        for j in -150_i32..=150 {
            if (i, j) == (0, 0) || i * i + j * j > 150 * 150 {
                continue;
            }
            let t = [sides[0] * f64::from(i), sides[1] * f64::from(j)];
            let near = ((d[0] + t[0]).powi(2) + (d[1] + t[1]).powi(2) + d[2] * d[2]).sqrt();
            images += 1.0 / near - 1.0 / (t[0] * t[0] + t[1] * t[1]).sqrt();
        }
    }
    let exact_pair = erf(r / (2.0 * v.sqrt())) / r + images;
    println!("pair: {pair:.10} against {exact_pair:.10}");
    assert!(
        (pair - exact_pair).abs() < 1e-7,
        "{pair} {exact_pair} ({images:e})"
    );
    // Without the Madelung term the self-repulsion misses ξ_2D, of order
    // 1/L: the term matters.
    assert!(kernel.madelung() > 0.05);
}

#[test]
fn a_kernel_whose_third_vector_leaves_the_normal_is_refused() {
    let ctx = Ctx::new();
    let tilted = common::lattice([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.5, 0.0, 20.0]]);
    assert!(matches!(
        Kernel::with_coulomb(&ctx, &tilted, [6, 6, 20], Coulomb::Slab),
        Err(QError::Unsupported { .. })
    ));
    assert!(Kernel::with_coulomb(&ctx, &tilted, [6, 6, 20], Coulomb::Periodic).is_ok());
}

/// One Gaussian orbital at the origin of a cubic cell of side 10 Bohr on a
/// `3 × 3 × mesh_z` mesh.
fn sheet_model(mesh_z: usize) -> Model {
    Model {
        a: 10.0,
        mesh: [3, 3, mesh_z],
        nmax: 8,
        orbitals: vec![Orbital {
            centre: [0.0; 3],
            width: 0.9,
        }],
        hoppings: vec![([0, 0, 0], vec![Complex::real(0.1)])],
        seed: 7,
        grid: Some(36),
    }
}

#[test]
fn model_wannier_functions_in_a_sheet_have_the_isolated_gaussian_interactions() {
    let ctx = Ctx::new();
    let sigma = 0.9_f64;
    let built = sheet_model(1).build(&ctx);
    let trials = [Trial::gaussian([0.0; 3], 0, 0, sigma)];
    let overlaps = overlaps::run(&ctx, &built.bloch, 0..1, &trials).unwrap();
    let wannier = mlwf::run(&ctx, &built.bloch, &overlaps, &mlwf::Controls::default()).unwrap();
    let controls = Controls {
        shells: 1,
        exchange: false,
    };
    let slab =
        interactions::run_with(&ctx, &built.bloch, &wannier, &controls, Coulomb::Slab).unwrap();
    let periodic = interactions::run(&ctx, &built.bloch, &wannier, &controls).unwrap();
    assert_eq!(slab.coulomb, Coulomb::Slab);
    assert_eq!(periodic.coulomb, Coulomb::Periodic);
    assert!(periodic.confinement.is_none());
    // |w|² is a Gaussian of variance σ²/2 per axis, sampled on 36 points
    // over 10 Bohr: the fraction measured beyond L/4 = 2.5 Bohr along the
    // normal is the grid sum of its profile there, with or without the
    // point that sits on 2.5 Bohr itself (erfc(2.5/σ) = 8.6e-5 in the
    // continuum).
    let leak = slab.confinement.unwrap();
    let h = 10.0 / 36.0;
    let point = |l: i32| {
        let z = h * f64::from(l);
        h * (-z * z / (sigma * sigma)).exp() / (PI.sqrt() * sigma)
    };
    let beyond: f64 = (10..=18).map(|l| 2.0 * point(l)).sum::<f64>() - point(18);
    let (low, high) = (beyond, beyond + 2.0 * point(9));
    assert!(
        leak > 0.99 * low && leak < 1.01 * high,
        "{leak} {low} {high}"
    );
    assert!(leak < SLAB_LEAK);
    // The on-site element: the isolated Gaussian value, the quadrupole
    // estimate of an isotropic density vanishing.
    let exact = (2.0 / PI).sqrt() / sigma;
    let u = slab.density[0];
    println!(
        "slab U {u:.8} (Gaussian {exact:.8}, estimate {:.2e}); periodic U {:.8} (estimate {:.2e})",
        slab.density_finite_size[0], periodic.density[0], periodic.density_finite_size[0]
    );
    assert!((u - exact).abs() < 1e-4 * exact, "{u} {exact}");
    assert!(slab.density_finite_size[0].abs() < 1e-6);
    // The nearest in-plane neighbour, 10 Bohr away: point-like plus the
    // quadrupole term of the images, which the estimate states.
    let shell = &slab.intersite[0];
    let d = 10.0_f64;
    let pair = erf(d / (sigma * 2.0_f64.sqrt())) / d;
    let error = shell.values[0] - pair;
    println!(
        "slab V at {d} Bohr: {:.8} (isolated {pair:.8}), error {error:.3e}, estimate {:.3e}",
        shell.values[0], shell.finite_size[0]
    );
    assert_eq!(shell.vector[2], 0);
    assert!((error - shell.finite_size[0]).abs() < 0.3 * shell.finite_size[0].abs());
    // The same assembly on one thread and on eight, bit for bit.
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                interactions::run_with(&ctx, &built.bloch, &wannier, &controls, Coulomb::Slab)
                    .unwrap()
            })
    };
    assert_eq!(on(1), on(8));
}

#[test]
fn a_sheet_assembly_refuses_a_mesh_across_the_vacuum_and_stops_when_cancelled() {
    let ctx = Ctx::new();
    let sigma = 0.9_f64;
    let built = sheet_model(2).build(&ctx);
    let trials = [Trial::gaussian([0.0; 3], 0, 0, sigma)];
    let overlaps = overlaps::run(&ctx, &built.bloch, 0..1, &trials).unwrap();
    let wannier = mlwf::run(&ctx, &built.bloch, &overlaps, &mlwf::Controls::default()).unwrap();
    let controls = Controls {
        shells: 0,
        exchange: false,
    };
    let error =
        interactions::run_with(&ctx, &built.bloch, &wannier, &controls, Coulomb::Slab).unwrap_err();
    assert!(
        matches!(&error, QError::Unsupported { .. })
            && error.to_string().contains("third lattice vector"),
        "{error}"
    );
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(
        interactions::run_with(&cancelled, &built.bloch, &wannier, &controls, Coulomb::Slab)
            .is_err()
    );
}
