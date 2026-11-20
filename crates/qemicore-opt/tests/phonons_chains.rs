//! Phonons of one-dimensional chains against their closed forms.
//!
//! The chains are spring networks that are exactly quadratic in Cartesian
//! displacements, so the finite difference contributes nothing and every
//! comparison is of the supercell bookkeeping and the Fourier sum: the cell
//! labelling, the folding of long springs, the sharing of boundary pairs, the
//! mass weighting and the sign of an imaginary frequency. The springs are
//! isotropic, so each branch of the closed form appears three times.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod phonons_support;

use phonons_support::{Bond, Springs, chain_frequency, electron_masses, scaled};
use qemicore_common::ctx::Ctx;
use qemicore_opt::cell::Crystal;
use qemicore_opt::phonons::force_constants::{self, Settings};
use qemicore_opt::phonons::{ForceConstants, dispersion, dynamical, mesh, thermo};

const SPACING: f64 = 4.0;
const MASS: f64 = 28.0;
const SPRING: f64 = 0.12;

fn constants(model: &Springs, cells: u32) -> ForceConstants {
    force_constants::compute(
        &Ctx::new(),
        &model.crystal,
        &model.masses,
        &Settings::diagonal([cells, 1, 1]),
        model.engine([cells, 1, 1]),
    )
    .expect("force constants")
}

fn frequencies(constants: &ForceConstants, q: f64) -> Vec<f64> {
    dynamical::solve(&Ctx::new(), constants, [q, 0.0, 0.0])
        .expect("modes")
        .frequencies
}

/// `ω|ω|`: the eigenvalue a signed frequency stands for. Comparisons are made
/// on it because a frequency near zero is the square root of round-off.
fn squared(frequency: f64) -> f64 {
    frequency * frequency.abs()
}

/// The largest deviation of `ω²` of the three branches from the closed form,
/// over a set of wave numbers, relative to the top of the nearest-neighbour
/// band.
fn worst(constants: &ForceConstants, springs: &[f64], points: &[f64]) -> f64 {
    let top = squared(chain_frequency(MASS, &[SPRING], 0.5));
    let mut worst = 0.0_f64;
    for q in points {
        let expected = squared(chain_frequency(MASS, springs, *q));
        for found in frequencies(constants, *q) {
            worst = worst.max((squared(found) - expected).abs() / top);
        }
    }
    worst
}

/// `ω(q) = 2√(K/m)|sin(qa/2)|` at every wave vector commensurate with the
/// supercell, for every supercell size, and those wave vectors are flagged as
/// exact.
#[test]
fn the_monatomic_chain_is_exact_at_commensurate_wave_vectors() {
    let model = Springs::chain(SPACING, MASS, &[SPRING]);
    for cells in 1..=8_u32 {
        let constants = constants(&model, cells);
        assert_eq!(constants.evaluations, 6);
        let commensurate = constants.supercell.commensurate_points();
        assert_eq!(commensurate.len(), cells as usize);
        for q in commensurate {
            let modes = dynamical::solve(&Ctx::new(), &constants, q).expect("modes");
            assert!(modes.exact);
            let top = 2.0 * (SPRING / electron_masses(MASS)).sqrt();
            let expected = top * (std::f64::consts::PI * q[0]).sin().abs();
            for found in &modes.frequencies {
                assert!(
                    (squared(*found) - squared(expected)).abs() < 1e-10 * top * top,
                    "{cells} cells, q = {}: {found:e} against {expected:e}",
                    q[0]
                );
            }
        }
    }
}

/// With nearest-neighbour springs only, a supercell of three cells or more
/// contains the interaction and reproduces the whole branch, not only its
/// commensurate points. Two cells do as well, and only because the single
/// neighbour — as near one way round as the other — is shared equally between
/// its two images.
#[test]
fn nearest_neighbour_springs_are_reproduced_everywhere_from_three_cells() {
    let model = Springs::chain(SPACING, MASS, &[SPRING]);
    let points: Vec<f64> = (0..=40).map(|i| f64::from(i) / 40.0).collect();
    for cells in [2_u32, 3, 4, 5, 8] {
        let constants = constants(&model, cells);
        let error = worst(&constants, &[SPRING], &points);
        assert!(error < 1e-10, "{cells} cells: {error:e}");
        let between = dynamical::solve(&Ctx::new(), &constants, [0.137, 0.0, 0.0]).expect("modes");
        assert!(
            !between.exact,
            "0.137 is commensurate with no small supercell"
        );
    }
    // One cell folds every spring onto the atom itself: nothing is left.
    let folded = constants(&model, 1);
    assert!(frequencies(&folded, 0.3).iter().all(|w| w.abs() < 1e-12));
}

/// Springs reaching six neighbours, each half as stiff as the one before:
/// between the commensurate wave vectors the error falls as the supercell
/// grows, and vanishes once the supercell is twice the range.
#[test]
fn the_interpolation_error_of_long_springs_falls_with_the_supercell() {
    let springs: Vec<f64> = (0..6).map(|n| SPRING * 0.5_f64.powi(n)).collect();
    let model = Springs::chain(SPACING, MASS, &springs);
    let points: Vec<f64> = (1..20).map(|i| 0.0137 + 0.05 * f64::from(i)).collect();
    let mut previous = f64::INFINITY;
    for cells in [3_u32, 5, 7, 9, 11] {
        let constants = constants(&model, cells);
        let error = worst(&constants, &springs, &points);
        assert!(
            error < previous && error > 1e-6,
            "{cells} cells: error {error:e} after {previous:e}"
        );
        previous = error;
        // The commensurate points are exact whatever the range.
        let exact: Vec<f64> = (0..cells)
            .map(|j| f64::from(j) / f64::from(cells))
            .collect();
        assert!(worst(&constants, &springs, &exact) < 1e-10);
    }
    // Twelve cells hold the sixth neighbour on the boundary, shared between
    // its two images; thirteen hold it inside.
    for cells in [12_u32, 13] {
        let error = worst(&constants(&model, cells), &springs, &points);
        assert!(error < 1e-10, "{cells} cells: {error:e}");
    }
}

/// The acoustic and optical branches of the diatomic chain,
/// `ω² = K(1/m₁ + 1/m₂) ± K√((1/m₁ + 1/m₂)² − 4 sin²(qa/2)/(m₁m₂))`, the gap
/// at the zone boundary, and how both depend on the mass ratio.
#[test]
fn the_diatomic_chain_has_its_two_branches_and_its_gap() {
    for ratio in [1.0, 1.5, 3.0, 10.0] {
        let masses = [12.0, 12.0 * ratio];
        let model = Springs::diatomic(SPACING, masses, SPRING);
        let constants = constants(&model, 4);
        assert_eq!(constants.evaluations, 12);
        let [light, heavy] = masses.map(electron_masses);
        let sum = 1.0 / light + 1.0 / heavy;
        for step in 0..=20 {
            let q = f64::from(step) / 20.0;
            let s = (std::f64::consts::PI * q).sin();
            let root = (sum * sum - 4.0 * s * s / (light * heavy)).max(0.0).sqrt();
            let acoustic = (SPRING * (sum - root)).max(0.0).sqrt();
            let optical = (SPRING * (sum + root)).sqrt();
            let found = frequencies(&constants, q);
            for (index, value) in found.iter().enumerate() {
                let expected = if index < 3 { acoustic } else { optical };
                assert!(
                    (squared(*value) - squared(expected)).abs() < 1e-10 * optical * optical,
                    "ratio {ratio}, q = {q}, mode {index}: {value:e} against {expected:e}"
                );
            }
        }
        // A single cell holds each atom's two neighbours as one atom, as near
        // one way as the other; shared equally between its two images, the
        // folded spring still gives both branches everywhere.
        let single = crate::constants(&model, 1);
        for step in 0..=10 {
            let q = f64::from(step) / 10.0;
            let s = (std::f64::consts::PI * q).sin();
            let root = (sum * sum - 4.0 * s * s / (light * heavy)).max(0.0).sqrt();
            let expected = [SPRING * (sum - root), SPRING * (sum + root)];
            let modes = dynamical::solve(&Ctx::new(), &single, [q, 0.0, 0.0]).expect("modes");
            assert!(modes.hermitian_defect < 1e-12 * expected[1]);
            for (index, value) in modes.eigenvalues.iter().enumerate() {
                assert!((value - expected[index / 3]).abs() < 1e-10 * expected[1]);
            }
        }
        // At the zone boundary each branch is one sublattice moving alone.
        let boundary = frequencies(&constants, 0.5);
        let lower = (2.0 * SPRING / heavy).sqrt();
        let upper = (2.0 * SPRING / light).sqrt();
        assert!((boundary[0] - lower).abs() < 1e-10 * upper);
        assert!((boundary[5] - upper).abs() < 1e-10 * upper);
        let gap = boundary[3] - boundary[2];
        assert!((gap - (upper - lower)).abs() < 1e-10 * upper);
        if ratio == 1.0 {
            assert!(gap.abs() < 1e-10 * upper, "equal masses close the gap");
        } else {
            assert!(gap > 0.0);
        }
        // At the zone centre the optical mode is the two sublattices opposed.
        let centre = frequencies(&constants, 0.0);
        assert!((centre[5] - (2.0 * SPRING * sum).sqrt()).abs() < 1e-10 * upper);
        assert!(centre[0].abs() < 1e-6 * upper);
    }
}

/// What the supercell reports about its own adequacy: silence when the force
/// constants it resolves at its inscribed radius vanish, a warning when they
/// do not, and a different warning when it resolves none there.
#[test]
fn the_truncation_report_follows_the_range_of_the_springs() {
    let near = Springs::chain(SPACING, MASS, &[SPRING]);
    let far = Springs::chain(SPACING, MASS, &[SPRING, 0.3 * SPRING]);

    let contained = constants(&near, 4).truncation;
    assert!((contained.inscribed_radius - 2.0 * SPACING).abs() < 1e-12);
    assert!((contained.largest - 2.0 * SPRING).abs() < 1e-12);
    assert!(
        contained
            .boundary
            .expect("the second neighbour is at the radius")
            < 1e-12
    );
    assert_eq!(contained.warning(), None);

    // The second-neighbour spring reaches the radius of four cells: both of
    // its images fold onto one atom there.
    let reaching = constants(&far, 4).truncation;
    let boundary = reaching.boundary.expect("a pair at the radius");
    assert!((boundary - 2.0 * 0.3 * SPRING).abs() < 1e-12);
    assert!(boundary > reaching.threshold * reaching.largest);
    let warning = reaching.warning().expect("a warning");
    assert!(
        warning.contains("not contained in the supercell"),
        "{warning}"
    );

    // Two cells put the nearest neighbour itself on the boundary.
    assert!(constants(&near, 2).truncation.warning().is_some());

    // Three cells hold no pair as far apart as their radius of 1.5 spacings:
    // nothing can be measured, and that is said rather than passed over.
    let blind = constants(&near, 3).truncation;
    assert_eq!(blind.boundary, None);
    let warning = blind.warning().expect("a warning");
    assert!(warning.contains("could not be checked"), "{warning}");
}

/// A chain whose second-neighbour spring is negative and stronger than a
/// quarter of the first is unstable at long wavelength:
/// `ω² = (4K/m) sin²(πq)[1 − 2cos²(πq)]` is negative for `q < 1/4`. Those
/// modes are reported as negative frequencies, counted and excluded from the
/// thermodynamics, and the named refusals fire.
#[test]
fn an_unstable_chain_reports_imaginary_modes_and_the_refusals_fire() {
    let springs = [SPRING, -0.5 * SPRING];
    let model = Springs::chain(SPACING, MASS, &springs);
    let constants = constants(&model, 8);
    for q in [0.05, 0.1, 0.2, 0.3, 0.45] {
        let expected = chain_frequency(MASS, &springs, q);
        assert_eq!(expected < 0.0, q < 0.25);
        for found in frequencies(&constants, q) {
            assert!(
                (found - expected).abs() < 1e-10 * expected.abs(),
                "q = {q}: {found:e} against {expected:e}"
            );
        }
    }

    let ctx = Ctx::new();
    let mesh = mesh::sample(&ctx, &constants, [10, 1, 1]).expect("mesh");
    assert!(mesh.lowest() < 0.0);
    let thermo = thermo::harmonic(&ctx, &mesh, &[0.0, 300.0], thermo::ZERO_WAVENUMBER)
        .expect("thermodynamics");
    // q = 0.1, 0.2, 0.8 and 0.9 are imaginary, three modes each; Γ is zero.
    assert_eq!(thermo.imaginary_modes, 12);
    assert_eq!(thermo.zero_modes, 3);
    assert!((thermo.included_fraction() - 0.5).abs() < 1e-12);
    let lowest = thermo.lowest_imaginary.expect("an imaginary mode");
    assert!(
        (lowest - chain_frequency(MASS, &springs, 0.1).min(chain_frequency(MASS, &springs, 0.2)))
            .abs()
            < 1e-12
    );
    // The sums are over the real modes only.
    let real: f64 = [0.3, 0.4, 0.5, 0.6, 0.7]
        .iter()
        .map(|q| 3.0 * 0.5 * chain_frequency(MASS, &springs, *q))
        .sum::<f64>()
        / 10.0;
    assert!((thermo.zero_point_energy - real).abs() < 1e-12 * real);
    let error = thermo.unstable().expect("the refusal");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("dynamically unstable"));

    let sound = dispersion::sound(&ctx, &constants, [1.0, 0.0, 0.0]).expect_err("no sound");
    assert_eq!(sound.code(), "UNSUPPORTED");
    assert!(sound.to_string().contains("elastically unstable"));

    // The stable chain has no such refusal.
    let stable = constants_of_stable();
    let mesh = mesh::sample(&ctx, &stable, [10, 1, 1]).expect("mesh");
    let thermo = thermo::harmonic(&ctx, &mesh, &[300.0], thermo::ZERO_WAVENUMBER).expect("thermo");
    assert_eq!(thermo.imaginary_modes, 0);
    assert!(thermo.unstable().is_none());
}

fn constants_of_stable() -> ForceConstants {
    constants(&Springs::chain(SPACING, MASS, &[SPRING]), 4)
}

/// The sound velocity of the chain, `a√(K/m)` for nearest-neighbour springs
/// and `a√(Σ n²K_n/m)` in general, from the small-wave-vector slope.
#[test]
fn the_sound_velocity_of_the_chain_is_the_long_wave_slope() {
    let ctx = Ctx::new();
    for springs in [vec![SPRING], vec![SPRING, 0.2 * SPRING]] {
        let model = Springs::chain(SPACING, MASS, &springs);
        let constants = constants(&model, 6);
        let sound = dispersion::sound(&ctx, &constants, [3.0, 0.0, 0.0]).expect("sound");
        assert_eq!(sound.direction, [1.0, 0.0, 0.0]);
        let stiffness: f64 = springs
            .iter()
            .enumerate()
            .map(|(n, k)| ((n + 1) * (n + 1)) as f64 * k)
            .sum();
        let expected = SPACING * (stiffness / electron_masses(MASS)).sqrt();
        for (velocity, change) in sound.velocities.iter().zip(&sound.slope_change) {
            assert!(
                (velocity - expected).abs() < 1e-7 * expected,
                "{velocity:e} against {expected:e}"
            );
            // The two slopes differ by the curvature the extrapolation removes.
            assert!(*change > 1e-6 * expected && *change < 1e-2 * expected);
        }
        // Isotropic springs: one of the three degenerate modes is along the
        // chain and two across, in whatever basis the eigensolver returns.
        let character: f64 = sound.longitudinal.iter().sum();
        assert!((character - 1.0).abs() < 1e-9);
    }
}

/// A simple cubic lattice with isotropic springs along the face and body
/// diagonals, in a 2 × 2 × 2 supercell. There the four face-diagonal
/// neighbours of a plane are one atom, as are all eight body-diagonal ones:
/// each folded force constant must be shared equally among four and among
/// eight images to give `ω² = (2/m) Σ_bonds K (1 − cos q·R)` at every wave
/// vector.
#[test]
fn boundary_pairs_with_four_and_eight_images_are_shared_equally() {
    let (edge, face, body) = (5.0, 0.07, 0.03);
    let bond = |offset: [i32; 3], k: f64| Bond {
        from: 0,
        to: 0,
        offset,
        k: scaled(k),
    };
    let faces = [
        [1, 1, 0],
        [1, -1, 0],
        [1, 0, 1],
        [1, 0, -1],
        [0, 1, 1],
        [0, 1, -1],
    ];
    let bodies = [[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1]];
    let model = Springs {
        crystal: Crystal {
            lattice: [[edge, 0.0, 0.0], [0.0, edge, 0.0], [0.0, 0.0, edge]],
            fractional: vec![[0.3, 0.1, 0.7]],
            species: vec![0],
        },
        masses: vec![MASS],
        bonds: faces
            .iter()
            .map(|l| bond(*l, face))
            .chain(bodies.iter().map(|l| bond(*l, body)))
            .collect(),
        onsite: Vec::new(),
    };
    let ctx = Ctx::new();
    let constants = force_constants::compute(
        &ctx,
        &model.crystal,
        &model.masses,
        &Settings::diagonal([2, 2, 2]),
        model.engine([2, 2, 2]),
    )
    .expect("force constants");
    // The fixture is what the test is about.
    let counts: Vec<usize> = (0..8).map(|atom| constants.images(0, atom).len()).collect();
    assert_eq!(counts.iter().filter(|n| **n == 4).count(), 3);
    assert_eq!(counts.iter().filter(|n| **n == 8).count(), 1);

    let top = 4.0 * (12.0 * face + 8.0 * body) / electron_masses(MASS);
    for q in [
        [0.0; 3],
        [0.5, 0.0, 0.0],
        [0.13, 0.0, 0.0],
        [0.21, -0.37, 0.09],
        [0.4, 0.4, 0.4],
    ] {
        let mut expected = 0.0;
        for (list, k) in [(&faces[..], face), (&bodies[..], body)] {
            for l in list {
                let phase: f64 = (0..3).map(|i| q[i] * f64::from(l[i])).sum();
                expected += 2.0 * k * (1.0 - (std::f64::consts::TAU * phase).cos());
            }
        }
        expected /= electron_masses(MASS);
        let modes = dynamical::solve(&ctx, &constants, q).expect("modes");
        assert!(modes.hermitian_defect < 1e-12 * top);
        for found in &modes.eigenvalues {
            assert!(
                (found - expected).abs() < 1e-10 * top,
                "q = {q:?}: {found:e} against {expected:e}"
            );
        }
    }
}
