//! The projector-plus-regression force-constant engine against references
//! that share no code with it.
//!
//! - **The finite-displacement scheme.** With the systematic design and no
//!   space group, the fitted second order must equal
//!   [`force_constants::compute`] on the anharmonic many-body crystal of
//!   `phonons_support` to round-off, sum-rule diagnostics included.
//! - **A polynomial crystal.** [`Polynomial`] is a simple-cubic crystal whose
//!   energy is an exact quartic polynomial in the displacements, so its
//!   force constants of orders two to four are known in closed form; a
//!   random `±u` design must recover them exactly.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod phonons_support;

use std::collections::HashMap;

use phonons_support::{ManyBody, Mat3, inverse, row_times};
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_opt::cell::{Crystal, Operation};
use qemicore_opt::phonons::force_constants::{self, Settings};
use qemicore_opt::phonons::regression::{self, Design, Order};
use qemicore_opt::phonons::{Sample, dynamical};

/// A simple-cubic crystal of lattice constant `a` with nearest-neighbour
/// bonds. With `s = d̂·(u_j − u_i)` the stretch of the bond from `i` to its
/// neighbour `j` along `d̂` and `t² = |u_j − u_i|² − s²`,
///
/// ```text
/// E = Σ_bonds [ ½ k s² + ½ k_t t² + g s³/6 + h s⁴/24 ] + Σ_i ½ k₀ |u_i|²
/// ```
///
/// exactly; `k₀ ≠ 0` ties the atoms to their sites.
struct Polynomial {
    a: f64,
    k: f64,
    kt: f64,
    g: f64,
    h: f64,
    k0: f64,
}

impl Polynomial {
    fn crystal(&self) -> Crystal {
        Crystal {
            lattice: [[self.a, 0.0, 0.0], [0.0, self.a, 0.0], [0.0, 0.0, self.a]],
            fractional: vec![[0.0; 3]],
            species: vec![0],
        }
    }

    /// Energy and forces of a supercell given by its lattice and fractional
    /// positions; atoms are identified by the nearest site.
    fn evaluate(&self, lattice: &Mat3, fractional: &[[f64; 3]]) -> (f64, Vec<[f64; 3]>) {
        let n = [0, 1, 2].map(|i| (lattice[i][i] / self.a).round() as i64);
        let mut index_of = HashMap::new();
        let mut cells = Vec::with_capacity(fractional.len());
        let mut u = Vec::with_capacity(fractional.len());
        for (index, s) in fractional.iter().enumerate() {
            let cell = [0, 1, 2].map(|i| (s[i] * n[i] as f64).round() as i64);
            let site = [0, 1, 2].map(|i| cell[i] as f64 / n[i] as f64);
            u.push(row_times([0, 1, 2].map(|i| s[i] - site[i]), lattice));
            let reduced = [0, 1, 2].map(|i| cell[i].rem_euclid(n[i]));
            index_of.insert(reduced, index);
            cells.push(reduced);
        }
        let mut energy = 0.0;
        let mut forces = vec![[0.0; 3]; fractional.len()];
        for (i, cell) in cells.iter().enumerate() {
            energy += 0.5 * self.k0 * u[i].iter().map(|x| x * x).sum::<f64>();
            for a in 0..3 {
                forces[i][a] -= self.k0 * u[i][a];
            }
            for d in 0..3 {
                let mut neighbour = *cell;
                neighbour[d] += 1;
                neighbour[d] = neighbour[d].rem_euclid(n[d]);
                let j = index_of[&neighbour];
                let delta = [0, 1, 2].map(|a| u[j][a] - u[i][a]);
                let s = delta[d];
                let t2: f64 = (0..3)
                    .filter(|&a| a != d)
                    .map(|a| delta[a] * delta[a])
                    .sum();
                energy += 0.5 * self.k * s * s
                    + 0.5 * self.kt * t2
                    + self.g * s.powi(3) / 6.0
                    + self.h * s.powi(4) / 24.0;
                // dE/dΔ.
                let mut slope = [0.0; 3];
                for a in 0..3 {
                    slope[a] = if a == d {
                        self.k * s + 0.5 * self.g * s * s + self.h * s.powi(3) / 6.0
                    } else {
                        self.kt * delta[a]
                    };
                }
                for a in 0..3 {
                    forces[j][a] -= slope[a];
                    forces[i][a] += slope[a];
                }
            }
        }
        (energy, forces)
    }
}

/// The 48 operations of the cube, in the lattice basis of a simple cubic
/// crystal (which is the Cartesian one).
fn cube_group() -> Vec<Operation> {
    let mut out = Vec::new();
    for perm in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        for signs in 0..8 {
            let mut w = [[0.0; 3]; 3];
            for i in 0..3 {
                w[i][perm[i]] = if signs & (1 << i) == 0 { 1.0 } else { -1.0 };
            }
            out.push(Operation {
                rotation: w,
                translation: [0.0; 3],
            });
        }
    }
    out
}

fn largest_block_difference(
    a: &qemicore_opt::phonons::ForceConstants,
    b: &qemicore_opt::phonons::ForceConstants,
) -> (f64, f64) {
    let mut largest = 0.0_f64;
    let mut difference = 0.0_f64;
    for home in 0..a.primitive_atoms() {
        for other in 0..a.supercell.atoms() {
            let (x, y) = (a.block(home, other), b.block(home, other));
            for i in 0..3 {
                for j in 0..3 {
                    largest = largest.max(x[i][j].abs());
                    difference = difference.max((x[i][j] - y[i][j]).abs());
                }
            }
        }
    }
    (difference, largest)
}

/// The systematic design's observations of the many-body crystal.
fn observations(
    model: &ManyBody,
    crystal: &Crystal,
    supercell: [[i32; 3]; 3],
    step: f64,
) -> Vec<regression::Observation> {
    let cell = qemicore_opt::phonons::Supercell::new(crystal, supercell).expect("supercell");
    let inv = inverse(&cell.lattice);
    regression::displacements(&cell, &Design::Systematic { step })
        .expect("design")
        .into_iter()
        .map(|u| {
            let fractional: Vec<[f64; 3]> = cell
                .fractional
                .iter()
                .zip(&u)
                .map(|(s, d)| {
                    let shift = row_times(*d, &inv);
                    [0, 1, 2].map(|i| s[i] + shift[i])
                })
                .collect();
            let (_, forces) = model.evaluate(&cell.lattice, &fractional);
            regression::Observation {
                displacements: u,
                forces,
            }
        })
        .collect()
}

#[test]
fn the_systematic_design_reproduces_finite_displacement() {
    let ctx = Ctx::default();
    let model = ManyBody::standard();
    let crystal = ManyBody::crystal();
    let masses = [12.0, 16.0, 28.0];
    let supercell = [[2, 0, 0], [0, 2, 0], [0, 0, 2]];
    let step = 0.05;
    let mut fd_settings = Settings::new(supercell);
    fd_settings.step = step;
    let reference = force_constants::compute(&ctx, &crystal, &masses, &fd_settings, model.engine())
        .expect("finite displacement");

    let settings = regression::Settings::harmonic(supercell);
    let fitted = regression::run(
        &ctx,
        &crystal,
        &masses,
        &settings,
        &[],
        &Design::Systematic { step },
        |_: &Ctx, request: &regression::Request<'_>| -> Result<Sample> {
            let (energy, forces) = model.evaluate(&request.lattice, request.fractional);
            Ok(Sample { energy, forces })
        },
    )
    .expect("regression");
    let second = fitted.second.as_ref().expect("second order");
    let (difference, largest) = largest_block_difference(second, &reference);
    println!(
        "systematic fit vs FD: {difference:.3e} of {largest:.3e}; defect {:.3e} vs {:.3e}; \
         correction {:.3e} vs {:.3e}; report {:?}",
        second.acoustic_sum_defect,
        reference.acoustic_sum_defect,
        second.acoustic_sum_correction,
        reference.acoustic_sum_correction,
        fitted.report
    );
    assert!(difference <= 1e-10 * largest, "{difference} of {largest}");
    // The step's truncation shows in the sum rule, as the scheme measures it.
    assert!(reference.acoustic_sum_defect > 1e-8);
    assert!(
        (second.acoustic_sum_defect - reference.acoustic_sum_defect).abs()
            <= 1e-9 * reference.acoustic_sum_defect.max(largest * 1e-6)
    );
    assert!(second.acoustic_sum_residual <= 1e-12 * largest);
    assert_eq!(second.evaluations, 6 * crystal.fractional.len());
    assert_eq!(fitted.report.configurations, 18);
    // This fixture is not relaxed: the residual is the force at the
    // undisplaced structure until order one is fitted with the rest.
    assert!(fitted.report.relative_residual > 0.5);
    let with_force = regression::fit(
        &ctx,
        &crystal,
        &masses,
        &regression::Settings {
            orders: vec![
                Order {
                    order: 1,
                    cutoff: None,
                },
                Order {
                    order: 2,
                    cutoff: None,
                },
            ],
            ..settings.clone()
        },
        &[],
        &observations(&model, &crystal, supercell, step),
    )
    .expect("regression with order one");
    println!("with order one: {:?}", with_force.report);
    let (unchanged, _) = largest_block_difference(
        with_force.second.as_ref().expect("second order"),
        &reference,
    );
    assert!(unchanged <= 1e-10 * largest);
    assert!(with_force.report.relative_residual < 1e-2);
    let (_, exact) = model.evaluate(
        &qemicore_opt::phonons::Supercell::new(&crystal, supercell)
            .expect("supercell")
            .lattice,
        &qemicore_opt::phonons::Supercell::new(&crystal, supercell)
            .expect("supercell")
            .fractional,
    );
    let largest_force = exact.iter().flatten().fold(0.0_f64, |m, f| m.max(f.abs()));
    let fitted_force = with_force.report.reference_force.expect("order one");
    assert!((fitted_force - largest_force).abs() < 1e-3 * largest_force);
    assert!(with_force.report.second_order_sigma.is_some());
    // The modes are the scheme's.
    let q = [0.21, -0.13, 0.37];
    let a = dynamical::solve(&ctx, second, q).expect("modes");
    let b = dynamical::solve(&ctx, &reference, q).expect("modes");
    for (x, y) in a.frequencies.iter().zip(&b.frequencies) {
        assert!((x - y).abs() <= 1e-9 * y.abs().max(1e-6));
    }
}

#[test]
fn random_pairs_recover_the_force_constants_of_a_polynomial_crystal() {
    let ctx = Ctx::default();
    let model = Polynomial {
        a: 5.0,
        k: 0.08,
        kt: 0.02,
        g: -0.15,
        h: 0.4,
        k0: 0.0,
    };
    let crystal = model.crystal();
    let masses = [28.0];
    let supercell = [[3, 0, 0], [0, 3, 0], [0, 0, 3]];
    let engine = |_: &Ctx, request: &regression::Request<'_>| -> Result<Sample> {
        let (energy, forces) = model.evaluate(&request.lattice, request.fractional);
        Ok(Sample { energy, forces })
    };
    let near = Some(1.1 * model.a);
    let settings = regression::Settings {
        orders: vec![
            Order {
                order: 2,
                cutoff: near,
            },
            Order {
                order: 3,
                cutoff: near,
            },
            Order {
                order: 4,
                cutoff: near,
            },
        ],
        ..regression::Settings::harmonic(supercell)
    };
    let design = Design::Random {
        amplitude: 0.08,
        count: 4,
        pairs: true,
        seed: 11,
    };
    let fitted = regression::run(
        &ctx,
        &crystal,
        &masses,
        &settings,
        &cube_group(),
        &design,
        engine,
    )
    .expect("regression");
    println!("{:?}", fitted.report);
    assert!(
        fitted.report.relative_residual < 1e-11,
        "{:?}",
        fitted.report
    );
    assert_eq!(fitted.report.rank, fitted.report.free_parameters);

    // Second order: on-site 2k + 4k_t on the diagonal, the bond −k along it
    // and −k_t across.
    let second = fitted.second.as_ref().expect("second order");
    let onsite = second.block(0, 0);
    for i in 0..3 {
        assert!((onsite[i][i] - (2.0 * model.k + 4.0 * model.kt)).abs() < 1e-11);
    }
    // Atom 9 is the cell (1, 0, 0) of the 3 × 3 × 3 supercell: a neighbour along x.
    let bond = second.block(0, 9);
    assert!((bond[0][0] + model.k).abs() < 1e-11, "{bond:?}");
    assert!((bond[1][1] + model.kt).abs() < 1e-11);
    assert!(bond[0][1].abs() < 1e-11);

    // Third and fourth order along the bond to atom 9: Φ(0,0,9)_xxx = g,
    // Φ(0,9,9)_xxx = −g, Φ(0,0,0)_xxx = 0; Φ(0,0,9,9)_xxxx = h.
    let third = &fitted.higher[0];
    assert_eq!(third.order, 3);
    let component = |order: usize, atoms: &[usize], flat: usize| -> f64 {
        let higher = &fitted.higher[order - 3];
        higher
            .entries()
            .iter()
            .find(|e| e.atoms == atoms)
            .map_or(0.0, |e| e.values[flat])
    };
    assert!((component(3, &[0, 0, 9], 0) - model.g).abs() < 1e-9);
    assert!((component(3, &[0, 9, 9], 0) + model.g).abs() < 1e-9);
    assert!(component(3, &[0, 0, 0], 0).abs() < 1e-9);
    assert!((component(3, &[0, 9, 0], 0) - model.g).abs() < 1e-9);
    assert!(component(3, &[0, 0, 9], 13).abs() < 1e-9); // yyy along an x bond
    assert!((component(4, &[0, 0, 9, 9], 0) - model.h).abs() < 1e-8);
    assert!((component(4, &[0, 0, 0, 0], 0) - 2.0 * model.h).abs() < 1e-8);
    assert!(third.acoustic_sum_residual < 1e-9);
    assert!(fitted.higher[1].acoustic_sum_residual < 1e-8);

    // The finite-displacement second order of the same crystal agrees.
    let mut fd = Settings::new(supercell);
    fd.step = 0.01;
    let reference = force_constants::compute(&ctx, &crystal, &masses, &fd, |_, request| {
        let (energy, forces) = model.evaluate(&request.lattice, request.fractional);
        Ok(Sample { energy, forces })
    })
    .expect("finite displacement");
    // The quartic term leaves O(h²) in the central difference: 2h/2 · 0.01².
    let (difference, largest) = largest_block_difference(second, &reference);
    assert!(difference < 1e-4 * largest, "{difference} of {largest}");
}

#[test]
fn under_determined_data_are_refused_and_a_ridge_accepts_them() {
    let ctx = Ctx::default();
    let model = Polynomial {
        a: 5.0,
        k: 0.08,
        kt: 0.02,
        g: 0.0,
        h: 0.0,
        k0: 0.0,
    };
    let crystal = model.crystal();
    let supercell = [[3, 0, 0], [0, 3, 0], [0, 0, 3]];
    // No symmetry: one displaced atom along x cannot fix the y and z rows.
    let settings = regression::Settings::harmonic(supercell);
    let config = regression::displacements(
        &qemicore_opt::phonons::Supercell::new(&crystal, supercell).expect("supercell"),
        &Design::Systematic { step: 0.01 },
    )
    .expect("design");
    let observations: Vec<regression::Observation> = config[..1]
        .iter()
        .map(|u| {
            let lattice = [[15.0, 0.0, 0.0], [0.0, 15.0, 0.0], [0.0, 0.0, 15.0]];
            let inv = inverse(&lattice);
            let fractional: Vec<[f64; 3]> = (0..27)
                .map(|i| {
                    let cell = [(i / 9) as f64, ((i / 3) % 3) as f64, (i % 3) as f64];
                    let shift = row_times(u[i], &inv);
                    [0, 1, 2].map(|k| cell[k] / 3.0 + shift[k])
                })
                .collect();
            let (_, forces) = model.evaluate(&lattice, &fractional);
            regression::Observation {
                displacements: u.clone(),
                forces,
            }
        })
        .collect();
    let error = regression::fit(&ctx, &crystal, &[28.0], &settings, &[], &observations)
        .expect_err("under-determined");
    assert_eq!(error.code(), "INVALID_INPUT");
    let ridged = regression::Settings {
        ridge: 1e-6,
        ..settings.clone()
    };
    let fitted = regression::fit(&ctx, &crystal, &[28.0], &ridged, &[], &observations)
        .expect("ridge accepts");
    assert!(fitted.report.condition > 1e4, "{:?}", fitted.report);
    // With the cube's operations one displacement is enough.
    let full = regression::fit(
        &ctx,
        &crystal,
        &[28.0],
        &settings,
        &cube_group(),
        &observations,
    )
    .expect("symmetric fit");
    let second = full.second.expect("second order");
    let onsite = second.block(0, 0);
    assert!((onsite[1][1] - (2.0 * model.k + 4.0 * model.kt)).abs() < 1e-9);
}

#[test]
fn the_displacement_amplitude_is_a_measured_rung() {
    use qemicore_common::schema::error_term::TermKind;
    use qemicore_opt::phonons::convergence::{self, Probe};
    let ctx = Ctx::default();
    let model = ManyBody::standard();
    let crystal = ManyBody::crystal();
    let masses = [12.0, 16.0, 28.0];
    let constants = |step: f64| {
        let mut settings = Settings::new([[2, 0, 0], [0, 2, 0], [0, 0, 2]]);
        settings.step = step;
        force_constants::compute(&ctx, &crystal, &masses, &settings, model.engine())
            .expect("finite displacement")
    };
    let (small, large) = (constants(0.01), constants(0.04));
    let probe = Probe {
        points: &[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.2, 0.3, -0.1]],
        mesh: [2, 2, 2],
        temperatures: &[300.0],
        zero_wavenumber: qemicore_opt::phonons::thermo::ZERO_WAVENUMBER,
    };
    let report = convergence::compare_amplitudes(&ctx, &small, &large, &probe).expect("rung");
    println!(
        "amplitude rung: {:.4} cm^-1; {:?}",
        report.frequency_change * qemicore_common::units::WAVENUMBERS_PER_HARTREE,
        report.frequency_term.source
    );
    assert_eq!(report.frequency_term.kind, TermKind::Numeric);
    assert!(report.frequency_change > 0.0);
    // The truncation of a central difference is O(h²): from 0.01 to 0.04
    // Bohr the change is (16 − 1)/(4 − 1) = 5 times that from 0.01 to 0.02.
    let middle = constants(0.02);
    let near = convergence::compare_amplitudes(&ctx, &small, &middle, &probe).expect("rung");
    let ratio = report.frequency_change / near.frequency_change;
    assert!((ratio - 5.0).abs() < 0.1, "{ratio}");
    assert_eq!(
        convergence::compare_amplitudes(&ctx, &large, &small, &probe)
            .expect_err("order")
            .code(),
        "INVALID_INPUT"
    );
}
