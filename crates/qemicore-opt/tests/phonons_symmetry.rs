//! The symmetries of differenced force constants, on a crystal that has none
//! to spare: three atoms at general positions in a triclinic cell, with
//! forces that are not pairwise.
//!
//! The model is translation and rotation invariant and nothing else, it is
//! anharmonic, and it is not at equilibrium. So the index symmetry and the
//! acoustic sum rule are violated by the central difference at `O(step²)`
//! and by nothing else, and the invariances asserted here are properties of
//! the code, not accidents of a symmetric fixture.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod phonons_support;

use phonons_support::{ManyBody, Mat3, rotation, row_times, times, transpose};
use qemicore_common::ctx::Ctx;
use qemicore_opt::cell::Crystal;
use qemicore_opt::phonons::force_constants::{self, Settings};
use qemicore_opt::phonons::{ForceConstants, dynamical, mesh, thermo};

const ATOMS: usize = 3;
const MODES: usize = 3 * ATOMS;
const MASSES: [f64; ATOMS] = [12.0, 16.0, 9.0];
const REPEATS: [u32; 3] = [2, 2, 2];
const GENERAL: [f64; 3] = [0.21, -0.13, 0.37];

fn compute(model: &ManyBody, crystal: &Crystal, settings: &Settings) -> ForceConstants {
    force_constants::compute(&Ctx::new(), crystal, &MASSES, settings, model.engine())
        .expect("force constants")
}

fn with_step(step: f64) -> Settings {
    Settings {
        step,
        ..Settings::diagonal(REPEATS)
    }
}

fn eigenvalues(constants: &ForceConstants, q: [f64; 3]) -> Vec<f64> {
    dynamical::solve(&Ctx::new(), constants, q)
        .expect("modes")
        .eigenvalues
}

fn spread(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// Halving the step quarters both defects: they are the truncation of the
/// central difference. The projection then removes the sum-rule defect
/// entirely, changes no force constant by more than `3 · defect / N`, and
/// leaves the index symmetry exact.
#[test]
fn the_defects_are_truncation_and_fall_as_the_step_squared() {
    let model = ManyBody::standard();
    let crystal = ManyBody::crystal();
    let coarse = compute(&model, &crystal, &with_step(2e-2));
    let fine = compute(&model, &crystal, &with_step(1e-2));
    for (name, a, b) in [
        (
            "index symmetry",
            coarse.index_symmetry_defect,
            fine.index_symmetry_defect,
        ),
        (
            "acoustic sum",
            coarse.acoustic_sum_defect,
            fine.acoustic_sum_defect,
        ),
    ] {
        assert!(
            b > 1e-9 * fine.truncation.largest,
            "{name}: {b:e} is not above noise"
        );
        let ratio = a / b;
        assert!((ratio - 4.0).abs() < 0.2, "{name}: ratio {ratio:.4}");
    }

    assert_eq!(fine.evaluations, 6 * ATOMS);
    let atoms = fine.supercell.atoms() as f64;
    assert!(fine.acoustic_sum_corrected);
    assert!(fine.acoustic_sum_correction > 0.0);
    assert!(fine.acoustic_sum_correction <= 3.0 * fine.acoustic_sum_defect / atoms);
    assert!(fine.acoustic_sum_residual < 1e-13 * fine.truncation.largest);

    // Φ(0κ; lκ′)ᵀ = Φ(0κ′; −lκ), bit for bit.
    for home in 0..ATOMS {
        for (other, image) in fine.supercell.images.iter().enumerate() {
            let back = fine.supercell.cell_of(image.translation.map(|l| -l)) * ATOMS + home;
            let (forward, reverse) = (fine.block(home, other), fine.block(image.primitive, back));
            for a in 0..3 {
                for b in 0..3 {
                    assert_eq!(forward[a][b].to_bits(), reverse[b][a].to_bits());
                }
            }
        }
    }

    // Without the projection the defect stays, and is what is reported.
    let raw = compute(
        &model,
        &crystal,
        &Settings {
            correct_acoustic_sum: false,
            ..with_step(1e-2)
        },
    );
    assert_eq!(raw.acoustic_sum_correction, 0.0);
    assert_eq!(
        raw.index_symmetry_defect.to_bits(),
        fine.index_symmetry_defect.to_bits()
    );
    assert_eq!(
        raw.acoustic_sum_defect.to_bits(),
        fine.acoustic_sum_defect.to_bits()
    );
    assert!(
        (raw.acoustic_sum_residual - raw.acoustic_sum_defect).abs()
            < 1e-9 * raw.acoustic_sum_defect
    );
}

/// Forces that are pairwise obey Newton's third law to round-off, and so does
/// their central difference: without the embedding term the sum-rule defect
/// is noise, while the index-symmetry defect is still truncation.
#[test]
fn pairwise_forces_leave_no_sum_rule_defect() {
    let pairwise = ManyBody {
        embedding: 0.0,
        ..ManyBody::standard()
    };
    let constants = compute(&pairwise, &ManyBody::crystal(), &with_step(1e-2));
    assert!(constants.acoustic_sum_defect < 1e-11 * constants.truncation.largest);
    assert!(constants.index_symmetry_defect > 1e-9 * constants.truncation.largest);
}

/// The mean force of each displaced pair is the force at the undisplaced
/// structure, which this unrelaxed crystal has plenty of.
#[test]
fn the_residual_force_is_the_force_at_the_undisplaced_structure() {
    let model = ManyBody::standard();
    let crystal = ManyBody::crystal();
    let constants = compute(&model, &crystal, &with_step(1e-3));
    let (_, forces) = model.evaluate(&crystal.lattice, &crystal.fractional);
    let expected = forces.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
    assert!(expected > 1e-4, "the fixture is meant to be unrelaxed");
    assert!((constants.residual_force - expected).abs() < 1e-4 * expected);
}

/// Moving the whole crystal, and choosing a different representative of an
/// atom — the same site one or more lattice vectors away — change no
/// frequency, at commensurate and at general wave vectors alike.
#[test]
fn frequencies_do_not_depend_on_the_origin_or_on_the_choice_of_cell() {
    let model = ManyBody::standard();
    let crystal = ManyBody::crystal();
    let settings = with_step(5e-3);
    let reference = compute(&model, &crystal, &settings);

    let mut shifted = crystal.clone();
    for site in &mut shifted.fractional {
        *site = [site[0] + 0.123, site[1] - 0.31, site[2] + 0.77];
    }
    let mut relabelled = crystal.clone();
    relabelled.fractional[2][1] -= 3.0;
    relabelled.fractional[1] = [
        crystal.fractional[1][0] + 1.0,
        crystal.fractional[1][1] - 1.0,
        crystal.fractional[1][2] + 2.0,
    ];

    let moved = [
        ("shifted", compute(&model, &shifted, &settings)),
        ("relabelled", compute(&model, &relabelled, &settings)),
    ];
    for q in [[0.0; 3], [0.5, 0.0, 0.5], GENERAL] {
        let expected = eigenvalues(&reference, q);
        let scale = spread(&expected);
        for (name, constants) in &moved {
            let found = eigenvalues(constants, q);
            for (a, b) in found.iter().zip(&expected) {
                assert!(
                    (a - b).abs() < 1e-9 * scale,
                    "{name} at {q:?}: {a:e} against {b:e}"
                );
            }
        }
    }
}

/// A rotated crystal has the same frequencies and rotated eigenvectors. The
/// displacements are made along the fixed Cartesian axes, so the truncation
/// of the difference is not rotated with the crystal and the agreement is to
/// `O(step²)`, not to round-off.
#[test]
fn a_rotated_crystal_has_the_same_frequencies_and_rotated_eigenvectors() {
    let model = ManyBody::standard();
    let crystal = ManyBody::crystal();
    let turn: Mat3 = rotation(0.83);
    let turned = Crystal {
        // Each lattice vector, a row, is rotated: `a ↦ R a`.
        lattice: crystal.lattice.map(|row| row_times(row, &transpose(&turn))),
        ..crystal.clone()
    };
    let settings = with_step(2e-3);
    let before = compute(&model, &crystal, &settings);
    let after = compute(&model, &turned, &settings);
    let ctx = Ctx::new();
    let first = dynamical::solve(&ctx, &before, GENERAL).expect("modes");
    let second = dynamical::solve(&ctx, &after, GENERAL).expect("modes");
    let scale = spread(&first.eigenvalues);
    for (a, b) in first.eigenvalues.iter().zip(&second.eigenvalues) {
        assert!((a - b).abs() < 1e-4 * scale, "{a:e} against {b:e}");
    }
    // The fixture has no degeneracy at this wave vector, so each eigenvector
    // is defined up to a phase and `|⟨R e | e′⟩|` is one.
    for mode in 0..MODES {
        if mode > 0 {
            let gap = first.eigenvalues[mode] - first.eigenvalues[mode - 1];
            assert!(gap > 1e-3 * scale, "the fixture must not be degenerate");
        }
        let (mut re, mut im) = (0.0, 0.0);
        for atom in 0..ATOMS {
            let original = [0, 1, 2].map(|axis| first.eigenvectors.get(3 * atom + axis, mode));
            let rotated_re = times(&turn, original.map(|c| c.re));
            let rotated_im = times(&turn, original.map(|c| c.im));
            for axis in 0..3 {
                let other = second.eigenvectors.get(3 * atom + axis, mode);
                // ⟨R e | e′⟩ = Σ conj(R e) e′.
                re += rotated_re[axis] * other.re + rotated_im[axis] * other.im;
                im += rotated_re[axis] * other.im - rotated_im[axis] * other.re;
            }
        }
        let overlap = (re * re + im * im).sqrt();
        assert!(
            (overlap - 1.0).abs() < 1e-3,
            "mode {mode}: overlap {overlap}"
        );
    }
}

/// The eigenvectors are orthonormal, and reassemble the dynamical matrix.
#[test]
fn the_eigenvectors_diagonalise_the_dynamical_matrix() {
    let constants = compute(
        &ManyBody::standard(),
        &ManyBody::crystal(),
        &with_step(5e-3),
    );
    let modes = dynamical::solve(&Ctx::new(), &constants, GENERAL).expect("modes");
    let (matrix, _) = dynamical::matrix(&constants, GENERAL).expect("matrix");
    let scale = spread(&modes.eigenvalues);
    for i in 0..MODES {
        for j in 0..MODES {
            // Σ_ν e_iν λ_ν conj(e_jν) = D_ij.
            let (mut re, mut im) = (0.0, 0.0);
            let (mut unit_re, mut unit_im) = (0.0, 0.0);
            for mode in 0..MODES {
                let (a, b) = (
                    modes.eigenvectors.get(i, mode),
                    modes.eigenvectors.get(j, mode),
                );
                let (pr, pi) = (a.re * b.re + a.im * b.im, a.im * b.re - a.re * b.im);
                re += modes.eigenvalues[mode] * pr;
                im += modes.eigenvalues[mode] * pi;
                unit_re += pr;
                unit_im += pi;
            }
            let entry = matrix.get(i, j);
            assert!((re - entry.re).abs() < 1e-12 * scale && (im - entry.im).abs() < 1e-12 * scale);
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((unit_re - expected).abs() < 1e-12 && unit_im.abs() < 1e-12);
        }
    }
    // The reverse wave vector has the same frequencies: D(−q) = D(q)*.
    let reverse = eigenvalues(&constants, GENERAL.map(|x| -x));
    for (a, b) in reverse.iter().zip(&modes.eigenvalues) {
        assert!((a - b).abs() < 1e-12 * scale);
    }
    // And a reciprocal lattice vector changes nothing.
    let periodic = eigenvalues(&constants, [GENERAL[0] + 1.0, GENERAL[1] - 2.0, GENERAL[2]]);
    for (a, b) in periodic.iter().zip(&modes.eigenvalues) {
        assert!((a - b).abs() < 1e-10 * scale);
    }
}

/// The whole calculation is serial and repeats bit for bit: force constants,
/// diagnostics, frequencies and thermodynamic functions.
#[test]
fn a_repeated_calculation_is_bitwise_identical() {
    let model = ManyBody::standard();
    let crystal = ManyBody::crystal();
    let run = || {
        let ctx = Ctx::new();
        let constants = compute(&model, &crystal, &with_step(5e-3));
        let mesh = mesh::sample(&ctx, &constants, [3, 2, 2]).expect("mesh");
        let thermo = thermo::harmonic(&ctx, &mesh, &[150.0], 1e-2).expect("thermo");
        let mut bits: Vec<u64> = Vec::new();
        for home in 0..ATOMS {
            for other in 0..constants.supercell.atoms() {
                bits.extend(
                    constants
                        .block(home, other)
                        .iter()
                        .flatten()
                        .map(|x| x.to_bits()),
                );
            }
        }
        bits.push(constants.index_symmetry_defect.to_bits());
        bits.push(constants.acoustic_sum_defect.to_bits());
        bits.push(constants.acoustic_sum_correction.to_bits());
        bits.extend(mesh.frequencies().iter().map(|x| x.to_bits()));
        bits.push(thermo.states[0].free_energy.to_bits());
        bits.push(thermo.states[0].heat_capacity.to_bits());
        bits
    };
    let first = run();
    assert!(first.len() > 300);
    assert_eq!(first, run());
}
