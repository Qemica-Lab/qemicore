//! The continuum solver against closed forms, with no quantum mechanics.
//!
//! Every reference here is an independent piece of electrostatics: Born's
//! ion, the image-charge solution for charges inside a conducting sphere, the
//! Onsager point dipole, the areas and volumes of spheres and lenses, Gauss's
//! law. The solver is conductor-like by definition, so for a finite
//! dielectric constant its exact answer is `f(ε)` times the conductor's; the
//! tests therefore run at realistic `ε` and compare against `f(ε)` times the
//! closed form, for both scaling functions.

use std::f64::consts::PI;

use qemicore_common::ctx::Ctx;
use qemicore_solv::cavity::{self, Cavity, MAX_SURFACE_ELEMENTS, Sphere};
use qemicore_solv::cpcm::{
    self, ClassicalSolvation, ReactionField, Screening, SoluteCharge, classical,
};
use qemicore_tensor::dense::Matrix;

/// Errors as `1.234e-5`, which `{:?}` on a float slice does not offer.
fn sci(values: &[f64]) -> String {
    let parts: Vec<String> = values.iter().map(|v| format!("{v:.3e}")).collect();
    parts.join(" ")
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / norm, v[1] / norm, v[2] / norm]
}

fn scaled(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn sphere_at_origin(radius: f64, frequency: u32) -> Cavity {
    cavity::from_spheres(
        &Ctx::new(),
        &[Sphere {
            centre: [0.0; 3],
            radius,
        }],
        frequency,
    )
    .expect("cavity")
}

fn solve(
    cavity: Cavity,
    epsilon: f64,
    screening: Screening,
    solute: &[SoluteCharge],
) -> ClassicalSolvation {
    let ctx = Ctx::new();
    let field = ReactionField::new(&ctx, cavity, epsilon, screening).expect("field");
    classical(&ctx, &field, solute).expect("classical")
}

/// The reaction-field energy of point charges inside a *conducting* sphere of
/// radius `a` centred on the origin, by the method of images.
///
/// A charge `q` at `s` induces on the grounded sphere the potential, inside,
/// of an image `−q a/|s|` at `s a²/|s|²`; for a charge at the centre that is
/// the constant `−q/a`. The energy is half the sum over every charge of its
/// value times the image potential of every charge (itself included).
fn image_energy(radius: f64, solute: &[SoluteCharge]) -> f64 {
    let mut energy = 0.0;
    for target in solute {
        for source in solute {
            let s = distance(source.position, [0.0; 3]);
            let potential = if s < 1e-14 {
                -source.charge / radius
            } else {
                let image_charge = -source.charge * radius / s;
                let image_position = scaled(source.position, radius * radius / (s * s));
                image_charge / distance(target.position, image_position)
            };
            energy += 0.5 * target.charge * potential;
        }
    }
    energy
}

/// Born (1920): a charge `q` at the centre of a sphere of radius `a` has
/// `ΔG = −f(ε) q²/(2a)`. The Gaussian width is *not* fitted to this — it comes
/// from the planar-lattice condition — so the convergence is a test.
///
/// Measured relative errors (C-PCM, ε = 78.39, a = 3.5 Bohr, q = −1):
///
/// | ν | points | relative error |
/// |---|---|---|
/// | 1 | 12 | −2.15e-3 |
/// | 2 | 42 | −4.89e-4 |
/// | 3 | 92 | −2.36e-4 |
/// | 4 | 162 | −1.44e-4 |
/// | 6 | 362 | −6.36e-5 |
/// | 8 | 642 | −3.47e-5 |
#[test]
fn the_born_ion_converges_at_first_order_in_the_point_count() {
    let (radius, charge, epsilon) = (3.5, -1.0, 78.39);
    let solute = [SoluteCharge {
        position: [0.0; 3],
        charge,
    }];
    for screening in [Screening::Cpcm, Screening::Cosmo] {
        let exact = -screening.factor(epsilon).unwrap() * charge * charge / (2.0 * radius);
        let mut errors = Vec::new();
        for frequency in [1, 2, 3, 4, 6, 8] {
            let result = solve(
                sphere_at_origin(radius, frequency),
                epsilon,
                screening,
                &solute,
            );
            assert!(result.energy < 0.0);
            errors.push((result.energy / exact - 1.0).abs());
        }
        println!(
            "{} Born relative errors: {}",
            screening.name(),
            sci(&errors)
        );
        // Monotone, every level.
        for pair in errors.windows(2) {
            assert!(pair[1] < pair[0], "{errors:?}");
        }
        // Order: from 42 to 642 points (15.3 times as many) the error falls
        // by 14.1, i.e. as N^−0.97. Asserted as an exponent in [0.85, 1.2].
        let order = (errors[1] / errors[5]).ln() / (642.0_f64 / 42.0).ln();
        assert!((0.85..1.2).contains(&order), "order {order}");
        // Tight at the finest level, loose bound at the default (ν = 4).
        assert!(errors[5] < 4e-5, "{errors:?}");
        assert!(errors[3] < 2e-4, "{errors:?}");
    }
}

/// The same law for the radius: `ΔG ∝ 1/a` exactly, because the discretised
/// matrix scales as `1/a` when the sphere is scaled.
#[test]
fn the_born_energy_scales_inversely_with_the_radius() {
    let solute = [SoluteCharge {
        position: [0.0; 3],
        charge: 2.0,
    }];
    let small = solve(sphere_at_origin(1.5, 3), 20.0, Screening::Cpcm, &solute).energy;
    let large = solve(sphere_at_origin(6.0, 3), 20.0, Screening::Cpcm, &solute).energy;
    assert!((small / large - 4.0).abs() < 1e-11, "{small} {large}");
}

/// A charge off the centre, a finite dipole and a general cluster, against
/// the image solution; and the ideal point dipole against Onsager's
/// conductor limit `−μ²/(2a³)`.
#[test]
fn off_centre_charges_and_dipoles_match_the_image_solution() {
    let (radius, epsilon) = (4.0, 78.39);
    let axis = unit([0.3, 0.5, 0.81]);
    let other = unit([-0.6, 0.2, 0.4]);
    let cases: Vec<(&str, Vec<SoluteCharge>, [f64; 2])> = vec![
        (
            "charge at half the radius",
            vec![SoluteCharge {
                position: scaled(axis, 2.0),
                charge: 1.0,
            }],
            // Bounds on the relative error at ν = 4 and ν = 8; measured
            // 5.6e-4 and 9.8e-5.
            [1.2e-3, 2e-4],
        ),
        (
            "dipole of two charges 0.8 Bohr apart",
            vec![
                SoluteCharge {
                    position: scaled(axis, 0.4),
                    charge: 1.0,
                },
                SoluteCharge {
                    position: scaled(axis, -0.4),
                    charge: -1.0,
                },
            ],
            // Measured 1.0e-3 and 1.8e-4.
            [2e-3, 4e-4],
        ),
        (
            "three unequal charges",
            vec![
                SoluteCharge {
                    position: scaled(axis, 1.5),
                    charge: 0.7,
                },
                SoluteCharge {
                    position: scaled(other, 2.2),
                    charge: -1.1,
                },
                SoluteCharge {
                    position: [0.0; 3],
                    charge: 0.9,
                },
            ],
            [2e-3, 4e-4],
        ),
    ];
    for (name, solute, bounds) in &cases {
        let conductor = image_energy(radius, solute);
        for screening in [Screening::Cpcm, Screening::Cosmo] {
            let exact = screening.factor(epsilon).unwrap() * conductor;
            let mut errors = Vec::new();
            for frequency in [4, 8] {
                let result = solve(
                    sphere_at_origin(radius, frequency),
                    epsilon,
                    screening,
                    solute,
                );
                errors.push((result.energy / exact - 1.0).abs());
            }
            println!("{name} ({}): {}", screening.name(), sci(&errors));
            assert!(errors[0] < bounds[0], "{name}: {errors:?}");
            assert!(errors[1] < bounds[1], "{name}: {errors:?}");
            // Refinement by four in the point count buys at least a factor
            // of three: first order with room for the prefactor.
            assert!(errors[1] * 3.0 < errors[0], "{name}: {errors:?}");
        }
    }

    // The point-dipole limit. A pair ±q separated by d has μ = q d; the image
    // energy tends to Onsager's −μ²/(2a³) with a relative correction of
    // order (d/a)², which is the first assertion; the solver then matches
    // the finite pair, which was the test above.
    let (q, d) = (5.0, 0.02);
    let pair = [
        SoluteCharge {
            position: scaled(axis, d / 2.0),
            charge: q,
        },
        SoluteCharge {
            position: scaled(axis, -d / 2.0),
            charge: -q,
        },
    ];
    let onsager = -(q * d).powi(2) / (2.0 * radius.powi(3));
    assert!((image_energy(radius, &pair) / onsager - 1.0).abs() < (d / radius).powi(2));
    let scale = Screening::Cpcm.factor(epsilon).unwrap();
    let result = solve(sphere_at_origin(radius, 8), epsilon, Screening::Cpcm, &pair);
    assert!(
        (result.energy / (scale * onsager) - 1.0).abs() < 4e-4,
        "point dipole: {} against {}",
        result.energy,
        scale * onsager
    );
}

/// The conductor limit itself, and what each scaling function is exact for.
///
/// As ε → ∞ both functions tend to 1 and the solver must give the bare image
/// energy. At finite ε the two differ, and each is the *exact* dielectric
/// answer for one multipole in a sphere: `(ε − 1)/ε` for the monopole (Born),
/// `(ε − 1)/(ε + ½) = 2(ε − 1)/(2ε + 1)` for the dipole (Onsager's reaction
/// field, energy `−(ε − 1)/(2ε + 1) · μ²/a³`). The second identity is checked
/// against Onsager's formula written out, not against the code's own factor.
#[test]
fn the_conductor_limit_is_the_image_solution_and_cosmo_is_exact_for_a_dipole() {
    let radius = 4.0;
    let axis = unit([0.3, 0.5, 0.81]);
    let off_centre = [SoluteCharge {
        position: scaled(axis, 2.0),
        charge: 1.0,
    }];
    let conductor = image_energy(radius, &off_centre);
    // −q² a / (2(a² − s²)) for one charge at distance s: the image formula in
    // closed form, as a check on the helper itself.
    assert!((conductor + radius / (2.0 * (radius * radius - 4.0))).abs() < 1e-15);
    let mut limits = Vec::new();
    for screening in [Screening::Cpcm, Screening::Cosmo] {
        let result = solve(sphere_at_origin(radius, 8), 1e12, screening, &off_centre);
        assert!((result.energy / conductor - 1.0).abs() < 2e-4);
        assert!((result.surface_charge + 1.0).abs() < 5e-5);
        limits.push(result.energy);
    }
    assert!((limits[0] / limits[1] - 1.0).abs() < 1e-11);

    let (q, d, epsilon) = (5.0, 0.02, 20.0);
    let pair = [
        SoluteCharge {
            position: scaled(axis, d / 2.0),
            charge: q,
        },
        SoluteCharge {
            position: scaled(axis, -d / 2.0),
            charge: -q,
        },
    ];
    let onsager = -(epsilon - 1.0) / (2.0 * epsilon + 1.0) * (q * d).powi(2) / radius.powi(3);
    let cosmo = solve(
        sphere_at_origin(radius, 8),
        epsilon,
        Screening::Cosmo,
        &pair,
    );
    assert!(
        (cosmo.energy / onsager - 1.0).abs() < 4e-4,
        "{} against {onsager}",
        cosmo.energy
    );
    // C-PCM's factor is the monopole's, and overshoots the dipole by the
    // known ratio (ε + ½)/ε.
    let cpcm = solve(sphere_at_origin(radius, 8), epsilon, Screening::Cpcm, &pair);
    assert!((cpcm.energy / cosmo.energy - (epsilon + 0.5) / epsilon).abs() < 1e-11);
}

/// Gauss's law: a conductor enclosing charge `Q` carries `−Q`, so the scaled
/// surface charge is `−f(ε) Q` wherever the charges sit inside.
#[test]
fn the_surface_charge_obeys_gausss_law() {
    let (radius, epsilon) = (4.0, 78.39);
    let axis = unit([0.3, 0.5, 0.81]);
    let solute = [
        SoluteCharge {
            position: scaled(axis, 2.0),
            charge: 1.3,
        },
        SoluteCharge {
            position: scaled(axis, -1.0),
            charge: -0.4,
        },
    ];
    for screening in [Screening::Cpcm, Screening::Cosmo] {
        let ideal = -screening.factor(epsilon).unwrap() * 0.9;
        let coarse = solve(sphere_at_origin(radius, 3), epsilon, screening, &solute);
        let fine = solve(sphere_at_origin(radius, 8), epsilon, screening, &solute);
        assert!((coarse.solute_charge - 0.9).abs() < 1e-15);
        let (coarse_error, fine_error) = (
            (coarse.surface_charge / ideal - 1.0).abs(),
            (fine.surface_charge / ideal - 1.0).abs(),
        );
        println!(
            "Gauss ({}): {coarse_error:.3e} {fine_error:.3e}",
            screening.name()
        );
        assert!(coarse_error < 5e-4, "{coarse_error}");
        assert!(fine_error < 5e-5, "{fine_error}");
        assert_eq!(coarse.charges.len(), 92);
    }
    // A neutral solute polarises the surface without charging it.
    let dipole = [
        SoluteCharge {
            position: scaled(axis, 1.0),
            charge: 1.0,
        },
        SoluteCharge {
            position: scaled(axis, -1.0),
            charge: -1.0,
        },
    ];
    let neutral = solve(
        sphere_at_origin(radius, 4),
        epsilon,
        Screening::Cpcm,
        &dipole,
    );
    assert!(
        neutral.surface_charge.abs() < 1e-12,
        "{}",
        neutral.surface_charge
    );
    assert!(neutral.energy < 0.0);
}

/// ε = 1 is vacuum: no charges, no energy, exactly.
#[test]
fn vacuum_induces_nothing() {
    let solute = [SoluteCharge {
        position: [0.5, 0.0, 0.0],
        charge: 1.0,
    }];
    for screening in [Screening::Cpcm, Screening::Cosmo] {
        let result = solve(sphere_at_origin(3.0, 2), 1.0, screening, &solute);
        assert_eq!(result.energy.abs().to_bits(), 0);
        assert!(result.charges.iter().all(|q| *q == 0.0));
    }
}

fn two_spheres(separation: f64, frequency: u32, offset: [f64; 3]) -> Cavity {
    let axis = unit([0.3, 0.5, 0.81]);
    let second = scaled(axis, separation);
    cavity::from_spheres(
        &Ctx::new(),
        &[
            Sphere {
                centre: offset,
                radius: 2.6,
            },
            Sphere {
                centre: [
                    offset[0] + second[0],
                    offset[1] + second[1],
                    offset[2] + second[2],
                ],
                radius: 2.1,
            },
        ],
        frequency,
    )
    .expect("cavity")
}

/// Exposed area and enclosed volume of two overlapping spheres: each sphere
/// keeps the cap beyond the plane of intersection, and the union's volume is
/// the two balls less the lens they share.
fn union_area_and_volume(r1: f64, r2: f64, d: f64) -> (f64, f64) {
    let x1 = (d * d + r1 * r1 - r2 * r2) / (2.0 * d);
    let x2 = d - x1;
    let area = 2.0 * PI * r1 * (r1 + x1) + 2.0 * PI * r2 * (r2 + x2);
    let (h1, h2) = (r1 - x1, r2 - x2);
    let lens = PI * h1 * h1 * (3.0 * r1 - h1) / 3.0 + PI * h2 * h2 * (3.0 * r2 - h2) / 3.0;
    let volume = 4.0 * PI / 3.0 * (r1.powi(3) + r2.powi(3)) - lens;
    (area, volume)
}

/// The smooth seam blurs the intersection circle over about one element, so
/// the area and volume of two overlapping spheres converge to the closed
/// forms as the elements shrink — not monotonically, because the circle cuts
/// the pattern of points differently at each level.
///
/// Measured relative errors (area, volume) at separation 2.9 Bohr:
/// ν = 3: (1.4e-3, 3.9e-4); ν = 6: (1.2e-3, 6.7e-4); ν = 12: (1.1e-4, 9.0e-5).
#[test]
fn two_overlapping_spheres_converge_to_the_lens_formulas() {
    let separation = 2.9;
    let (area, volume) = union_area_and_volume(2.6, 2.1, separation);
    let mut finest = (0.0, 0.0);
    for (frequency, bound) in [(3, 6e-3), (6, 4e-3), (12, 4e-4)] {
        let cavity = two_spheres(separation, frequency, [0.0; 3]);
        let errors = (
            (cavity.area() / area - 1.0).abs(),
            (cavity.volume() / volume - 1.0).abs(),
        );
        println!(
            "ν = {frequency}: {} elements, {}",
            cavity.len(),
            sci(&[errors.0, errors.1])
        );
        assert!(
            errors.0 < bound && errors.1 < bound,
            "ν = {frequency}: {errors:?}"
        );
        assert!(cavity.len() < 2 * (10 * frequency as usize * frequency as usize + 2));
        assert!(cavity.switches().iter().all(|f| *f > 1e-8 && *f <= 1.0));
        finest = errors;
    }
    assert!(finest.0 < 4e-4 && finest.1 < 4e-4);

    // Separated spheres are two spheres.
    let apart = two_spheres(9.0, 3, [0.0; 3]);
    assert!((apart.area() - 4.0 * PI * (2.6_f64.powi(2) + 2.1_f64.powi(2))).abs() < 1e-9);
    // A small sphere deep inside a large one leaves the large one alone. It
    // has to be deep: a point is dimmed within a few Gaussian widths of
    // another sphere's surface on *either* side, so a sphere buried less
    // than that still shades the surface above it (measured: 1.6e-4 of the
    // area for radii 2.1 inside 2.6 at ν = 3), an error that shrinks with
    // the elements like every other one here.
    let swallowed = cavity::from_spheres(
        &Ctx::new(),
        &[
            Sphere {
                centre: [0.0; 3],
                radius: 2.6,
            },
            Sphere {
                centre: [0.1, 0.1, -0.1],
                radius: 0.8,
            },
        ],
        3,
    )
    .unwrap();
    assert!((swallowed.area() - 4.0 * PI * 2.6_f64.powi(2)).abs() < 1e-9);
    assert_eq!(swallowed.len(), 92);
    assert!(swallowed.owners().iter().all(|owner| *owner == 0));
}

/// Translation moves the surface rigidly; rotation moves the atoms under a
/// fixed pattern of points and is invariant only to discretisation error.
#[test]
fn the_cavity_is_translation_invariant_and_rotation_invariant_to_its_resolution() {
    let reference = two_spheres(2.9, 4, [0.0; 3]);
    let moved = two_spheres(2.9, 4, [11.5, -7.25, 3.125]);
    assert_eq!(reference.len(), moved.len());
    assert!((reference.area() - moved.area()).abs() < 1e-11);
    assert!((reference.volume() - moved.volume()).abs() < 1e-10);
    for (a, b) in reference.areas().iter().zip(moved.areas()) {
        assert!((a - b).abs() < 1e-13);
    }

    // The same pair along a different axis, at two resolutions: the change
    // is the discretisation error of the seam and falls with it. Measured
    // (area, volume): 7.3e-3, 4.6e-3 at ν = 4 and 6.8e-4, 4.0e-4 at ν = 12.
    let along_z = |frequency: u32| {
        cavity::from_spheres(
            &Ctx::new(),
            &[
                Sphere {
                    centre: [0.0; 3],
                    radius: 2.6,
                },
                Sphere {
                    centre: [0.0, 0.0, 2.9],
                    radius: 2.1,
                },
            ],
            frequency,
        )
        .unwrap()
    };
    let change = |frequency: u32| {
        let (a, b) = (two_spheres(2.9, frequency, [0.0; 3]), along_z(frequency));
        (
            (b.area() / a.area() - 1.0).abs(),
            (b.volume() / a.volume() - 1.0).abs(),
        )
    };
    let (coarse, fine) = (change(4), change(12));
    println!(
        "rotation: {} at ν = 4, {} at ν = 12",
        sci(&[coarse.0, coarse.1]),
        sci(&[fine.0, fine.1])
    );
    assert!(coarse.0 < 1.5e-2 && coarse.1 < 1.5e-2);
    assert!(fine.0 < 2e-3 && fine.1 < 2e-3);
}

/// What the smoothness buys: as one sphere slides through the other the
/// reaction-field energy has no jumps. Over 400 steps of 0.005 Bohr the
/// number of surface elements changes many times, and every second
/// difference of the energy stays at the size curvature alone accounts for.
#[test]
fn the_energy_is_continuous_as_surface_points_are_switched() {
    let axis = unit([0.3, 0.5, 0.81]);
    let ctx = Ctx::new();
    let mut energies = Vec::new();
    let mut counts = Vec::new();
    let step = 0.005;
    for index in 0..400 {
        let separation = 2.0 + step * f64::from(index);
        let cavity = two_spheres(separation, 2, [0.0; 3]);
        counts.push(cavity.len());
        let field = ReactionField::new(&ctx, cavity, 78.39, Screening::Cpcm).unwrap();
        let solute = [
            SoluteCharge {
                position: [0.0; 3],
                charge: 1.0,
            },
            SoluteCharge {
                position: scaled(axis, separation),
                charge: -1.0,
            },
        ];
        energies.push(classical(&ctx, &field, &solute).unwrap().energy);
    }
    let changes = counts.windows(2).filter(|w| w[0] != w[1]).count();
    assert!(changes >= 5, "only {changes} changes in the element count");
    let largest_step = energies
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0, f64::max);
    let largest_kink = energies
        .windows(3)
        .map(|w| (w[2] - 2.0 * w[1] + w[0]).abs())
        .fold(0.0, f64::max);
    println!("{changes} count changes; step {largest_step:.3e}, kink {largest_kink:.3e}");
    // A deleted point would show as a kink of the size of a step. The
    // measured kink is two orders below the step.
    assert!(
        largest_kink < 0.05 * largest_step,
        "{largest_kink} {largest_step}"
    );
}

/// `S` is symmetric to the bit and positive definite, checked by an
/// eigensolver that shares nothing with the Cholesky factorisation.
#[test]
fn the_surface_matrix_is_symmetric_and_positive_definite() {
    let ctx = Ctx::new();
    let cavity = two_spheres(2.9, 2, [0.0; 3]);
    let n = cavity.len();
    let s = cpcm::coulomb_matrix(&ctx, &cavity).unwrap();
    let mut matrix = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            assert_eq!(s[i * n + j].to_bits(), s[j * n + i].to_bits());
            matrix.set(i, j, s[i * n + j]);
        }
        assert!(s[i * n + i] > 0.0);
    }
    let (eigenvalues, _) = qemicore_tensor::linalg::eigh(&ctx, &matrix).unwrap();
    let smallest = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(smallest > 0.1, "smallest eigenvalue {smallest}");
    // And the solve inverts it: S q = −f V.
    let field = ReactionField::new(&ctx, cavity, 10.0, Screening::Cosmo).unwrap();
    let potential: Vec<f64> = (0..n).map(|k| 0.1 + (k as f64 * 0.37).sin()).collect();
    let charges = field.charges(&potential).unwrap();
    for i in 0..n {
        let image: f64 = (0..n).map(|j| s[i * n + j] * charges[j]).sum();
        assert!((image + field.scale() * potential[i]).abs() < 1e-11);
    }
    assert_eq!(field.screening(), Screening::Cosmo);
    assert!((field.epsilon() - 10.0).abs() < f64::EPSILON);
}

#[test]
fn the_solver_is_bitwise_identical_at_one_two_and_eight_threads() {
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let solute = [SoluteCharge {
                    position: [0.4, -0.2, 0.3],
                    charge: 1.0,
                }];
                let result = solve(
                    two_spheres(2.9, 3, [0.0; 3]),
                    78.39,
                    Screening::Cpcm,
                    &solute,
                );
                let mut bits: Vec<u64> = result.charges.iter().map(|q| q.to_bits()).collect();
                bits.push(result.energy.to_bits());
                bits
            })
    };
    let reference = run(1);
    assert_eq!(reference, run(2));
    assert_eq!(reference, run(8));
}

#[test]
fn oversized_cavities_bad_solutes_memory_and_cancellation_are_refused() {
    let ctx = Ctx::new();
    // 27 well-separated spheres at 162 points each is 4374 elements.
    let mut spheres = Vec::new();
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                spheres.push(Sphere {
                    centre: [
                        f64::from(i) * 10.0,
                        f64::from(j) * 10.0,
                        f64::from(k) * 10.0,
                    ],
                    radius: 2.0,
                });
            }
        }
    }
    const { assert!(27 * 162 > MAX_SURFACE_ELEMENTS) };
    let error = cavity::from_spheres(&ctx, &spheres, 4).unwrap_err();
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("4096"));
    // One level coarser fits.
    assert_eq!(
        cavity::from_spheres(&ctx, &spheres, 3).unwrap().len(),
        27 * 92
    );

    let field = ReactionField::new(&ctx, sphere_at_origin(3.0, 2), 78.39, Screening::Cpcm).unwrap();
    assert_eq!(
        classical(&ctx, &field, &[]).unwrap_err().code(),
        "INVALID_INPUT"
    );
    let on_surface = SoluteCharge {
        position: field.cavity().positions()[5],
        charge: 1.0,
    };
    assert_eq!(
        classical(&ctx, &field, &[on_surface]).unwrap_err().code(),
        "INVALID_INPUT"
    );
    let not_finite = SoluteCharge {
        position: [0.0; 3],
        charge: f64::NAN,
    };
    assert_eq!(
        classical(&ctx, &field, &[not_finite]).unwrap_err().code(),
        "INVALID_INPUT"
    );
    for epsilon in [0.5, f64::NAN, f64::INFINITY, -2.0] {
        let error = ReactionField::new(&ctx, sphere_at_origin(3.0, 1), epsilon, Screening::Cpcm)
            .unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT");
    }

    // The K×K matrix is admitted against the budget and released with the field.
    let big = sphere_at_origin(3.0, 7); // 492 elements: 1.9 MB
    let bytes: u64 = 492 * 492 * 8;
    let short = Ctx::new().with_memory_limit(bytes - 1);
    let error = ReactionField::new(&short, big.clone(), 78.39, Screening::Cpcm).unwrap_err();
    assert_eq!(error.code(), "MEM_EXCEEDED");
    assert_eq!(short.memory().used(), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    let held = ReactionField::new(&exact, big, 78.39, Screening::Cpcm).unwrap();
    assert_eq!(exact.memory().used(), bytes);
    drop(held);
    assert_eq!(exact.memory().used(), 0);

    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert_eq!(
        cavity::from_spheres(&cancelled, &spheres[..1], 2)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        ReactionField::new(&cancelled, sphere_at_origin(3.0, 2), 78.39, Screening::Cpcm)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(
        classical(
            &cancelled,
            &field,
            &[SoluteCharge {
                position: [0.0; 3],
                charge: 1.0
            }]
        )
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
}
