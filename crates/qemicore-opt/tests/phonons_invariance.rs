//! Rotational invariance and equilibrium on a flat square sheet.
//!
//! The sheet's out-of-plane force constants are those of a bending energy
//! `½ κ Σ_i (Δz)_i²` with `Δ` the discrete Laplacian, written as pair
//! springs — `ω² m = κ L(q)²` with `L = 2(1 − cos q_x a) + 2(1 − cos q_y a)`,
//! quadratic in `q` — plus a spurious nearest-neighbour `zz` spring `ε`, the
//! kind of error a finite-difference calculation of a slightly strained
//! sheet leaves, which adds `ε L(q)` and is imaginary near Γ for `ε < 0`.
//! The invariance conditions must remove it; on a bulk crystal that already
//! obeys them, they must change nothing.

#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    reason = "tests compare exact values and index small fixed tables"
)]

mod phonons_support;

use phonons_support::{Bond, Mat3, Springs};
use qemicore_common::ctx::Ctx;
use qemicore_opt::cell::Crystal;
use qemicore_opt::phonons::force_constants::{self, Settings};
use qemicore_opt::phonons::invariance;
use qemicore_opt::phonons::{ForceConstants, dynamical};

fn diag(x: f64, y: f64, z: f64) -> Mat3 {
    [[x, 0.0, 0.0], [0.0, y, 0.0], [0.0, 0.0, z]]
}

fn central(k: f64, d: [f64; 3], zz: f64) -> Mat3 {
    let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let u = d.map(|x| x / n);
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = k * u[i] * u[j];
        }
    }
    m[2][2] += zz;
    m
}

/// The square sheet: lattice constant 4.5 Bohr, 30 Bohr of vacuum.
fn sheet(bending: f64, spurious: f64) -> Springs {
    let (k1, k2) = (0.06, 0.02);
    let bond = |offset: [i32; 3], k: Mat3| Bond {
        from: 0,
        to: 0,
        offset,
        k,
    };
    Springs {
        crystal: Crystal {
            lattice: [[4.5, 0.0, 0.0], [0.0, 4.5, 0.0], [0.0, 0.0, 30.0]],
            fractional: vec![[0.0, 0.0, 0.5]],
            species: vec![0],
        },
        masses: vec![12.0],
        bonds: vec![
            bond([1, 0, 0], diag(k1, 0.0, 8.0 * bending + spurious)),
            bond([0, 1, 0], diag(0.0, k1, 8.0 * bending + spurious)),
            bond([1, 1, 0], central(k2, [1.0, 1.0, 0.0], -2.0 * bending)),
            bond([1, -1, 0], central(k2, [1.0, -1.0, 0.0], -2.0 * bending)),
            bond([2, 0, 0], diag(0.0, 0.0, -bending)),
            bond([0, 2, 0], diag(0.0, 0.0, -bending)),
        ],
        onsite: Vec::new(),
    }
}

fn constants(model: &Springs, repeats: [u32; 3]) -> ForceConstants {
    force_constants::compute(
        &Ctx::default(),
        &model.crystal,
        &model.masses,
        &Settings::diagonal(repeats),
        model.engine(repeats),
    )
    .expect("force constants")
}

fn lowest(fc: &ForceConstants, q: f64) -> f64 {
    dynamical::solve(&Ctx::default(), fc, [q, 0.0, 0.0])
        .expect("modes")
        .frequencies[0]
}

#[test]
fn the_flexural_branch_becomes_quadratic_and_real() {
    let ctx = Ctx::default();
    let bending = 0.004;
    let repeats = [6, 6, 1];
    let spurious = sheet(bending, -0.002);
    let fc = constants(&spurious, repeats);
    // Imaginary near Γ before.
    assert!(lowest(&fc, 0.03) < 0.0);
    assert!(lowest(&fc, 0.015) < 0.0);

    let fixed = invariance::run(&ctx, &fc, &invariance::Settings::default()).expect("projection");
    let report = &fixed.report;
    println!("{report:?}");
    assert!(report.before.equilibrium > 1e-3);
    assert!(report.after.equilibrium < 1e-12, "{report:?}");
    assert!(report.after.rotational < 1e-12);
    assert!(report.after.acoustic_sum < 1e-12);

    // Real, and quadratic: halving q quarters ω, as for the exact sheet.
    let exact = constants(&sheet(bending, 0.0), repeats);
    for q in [0.04, 0.02, 0.01] {
        let found = lowest(&fixed.force_constants, q);
        let reference = lowest(&exact, q);
        println!("q {q}: corrected {found:.4e}, exact sheet {reference:.4e}");
        assert!(found > 0.0);
    }
    let ratio = lowest(&fixed.force_constants, 0.02) / lowest(&fixed.force_constants, 0.01);
    assert!((ratio - 4.0).abs() < 0.2, "{ratio}");
    let exact_ratio = lowest(&exact, 0.02) / lowest(&exact, 0.01);
    assert!((exact_ratio - 4.0).abs() < 0.05, "{exact_ratio}");

    // The in-plane branches are untouched: they obey the conditions already.
    let before = dynamical::solve(&ctx, &fc, [0.05, 0.0, 0.0]).expect("modes");
    let after = dynamical::solve(&ctx, &fixed.force_constants, [0.05, 0.0, 0.0]).expect("modes");
    for mode in 1..3 {
        assert!(
            (before.frequencies[mode] - after.frequencies[mode]).abs()
                < 1e-9 * before.frequencies[mode]
        );
    }
}

#[test]
fn a_bulk_crystal_that_obeys_the_conditions_is_unchanged() {
    let ctx = Ctx::default();
    let bond = |offset: [i32; 3]| {
        let d = offset.map(f64::from);
        Bond {
            from: 0,
            to: 0,
            offset,
            k: central(
                if offset.iter().filter(|x| **x != 0).count() == 1 {
                    0.05
                } else {
                    0.02
                },
                d,
                0.0,
            ),
        }
    };
    let model = Springs {
        crystal: Crystal {
            lattice: [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
            fractional: vec![[0.0; 3]],
            species: vec![0],
        },
        masses: vec![20.0],
        bonds: vec![
            bond([1, 0, 0]),
            bond([0, 1, 0]),
            bond([0, 0, 1]),
            bond([1, 1, 0]),
            bond([1, -1, 0]),
            bond([1, 0, 1]),
            bond([1, 0, -1]),
            bond([0, 1, 1]),
            bond([0, 1, -1]),
        ],
        onsite: Vec::new(),
    };
    let fc = constants(&model, [4, 4, 4]);
    let fixed = invariance::run(&ctx, &fc, &invariance::Settings::default()).expect("projection");
    println!("{:?}", fixed.report);
    assert!(fixed.report.before.rotational < 1e-12);
    assert!(fixed.report.before.equilibrium < 1e-11);
    assert!(fixed.report.relative_change < 1e-12);
}

#[test]
fn asking_for_nothing_is_refused() {
    let model = sheet(0.004, 0.0);
    let fc = constants(&model, [4, 4, 1]);
    let none = invariance::Settings {
        acoustic_sum: false,
        rotational: false,
        equilibrium: false,
    };
    assert_eq!(
        invariance::run(&Ctx::default(), &fc, &none)
            .expect_err("nothing")
            .code(),
        "INVALID_INPUT"
    );
}
