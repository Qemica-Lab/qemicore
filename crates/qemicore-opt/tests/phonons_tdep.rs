//! Stochastic TDEP on a φ⁴ crystal whose harmonic phonons are imaginary.
//!
//! Simple cubic, one atom per cell, each atom in an on-site double well and
//! tied to its six neighbours by isotropic springs:
//!
//! ```text
//! E = Σ_i [ −½ a |u_i|² + ¼ b |u_i|⁴ ] + Σ_bonds ½ c |u_j − u_i|²
//! ```
//!
//! At the minimum the on-site curvature is `−a`, so the zone-centre mode is
//! imaginary. With classical Gaussian sampling the TDEP fixed point is the
//! self-consistent harmonic approximation, `⟨∂²V⟩` over the sampled
//! distribution: on-site `k = −a + 5 b s` with `s = ⟨u_x²⟩`, and
//! `s = (k_B T/N) Σ_q 1/(k + 2c Σ_d (1 − cos q_d))` over the supercell's
//! wave vectors. The test solves that scalar equation by bisection — no code
//! shared with the method — and holds the loop's converged on-site force
//! constant to it.

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    reason = "tests compare exact values and index small fixed tables"
)]

mod phonons_support;

use std::collections::HashMap;

use phonons_support::{Mat3, row_times};
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::{BOLTZMANN_HARTREE_PER_KELVIN, WAVENUMBERS_PER_HARTREE};
use qemicore_opt::cell::{Crystal, Operation};
use qemicore_opt::phonons::force_constants::{self, Settings as FdSettings};
use qemicore_opt::phonons::regression::{self, Order};
use qemicore_opt::phonons::tdep::{self, Sampling};
use qemicore_opt::phonons::{ForceConstants, Request, Sample, dynamical};

const A: f64 = 5.0;
const WELL: f64 = 0.01;
const QUARTIC: f64 = 0.4;
const SPRING: f64 = 0.02;
const MASS: f64 = 28.0;
const REPEATS: i64 = 3;

fn crystal() -> Crystal {
    Crystal {
        lattice: [[A, 0.0, 0.0], [0.0, A, 0.0], [0.0, 0.0, A]],
        fractional: vec![[0.0; 3]],
        species: vec![0],
    }
}

fn evaluate(lattice: &Mat3, fractional: &[[f64; 3]]) -> (f64, Vec<[f64; 3]>) {
    let n = REPEATS;
    let mut index_of = HashMap::new();
    let mut cells = Vec::new();
    let mut u = Vec::new();
    for (index, s) in fractional.iter().enumerate() {
        let cell = [0, 1, 2].map(|i| (s[i] * n as f64).round() as i64);
        let site = [0, 1, 2].map(|i| cell[i] as f64 / n as f64);
        u.push(row_times([0, 1, 2].map(|i| s[i] - site[i]), lattice));
        let reduced = cell.map(|c| c.rem_euclid(n));
        index_of.insert(reduced, index);
        cells.push(reduced);
    }
    let mut energy = 0.0;
    let mut forces = vec![[0.0; 3]; fractional.len()];
    for (i, cell) in cells.iter().enumerate() {
        let r2: f64 = u[i].iter().map(|x| x * x).sum();
        energy += -0.5 * WELL * r2 + 0.25 * QUARTIC * r2 * r2;
        for a in 0..3 {
            forces[i][a] += WELL * u[i][a] - QUARTIC * r2 * u[i][a];
        }
        for d in 0..3 {
            let mut neighbour = *cell;
            neighbour[d] = (neighbour[d] + 1).rem_euclid(n);
            let j = index_of[&neighbour];
            for a in 0..3 {
                let delta = u[j][a] - u[i][a];
                energy += 0.5 * SPRING * delta * delta;
                forces[j][a] -= SPRING * delta;
                forces[i][a] += SPRING * delta;
            }
        }
    }
    (energy, forces)
}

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

/// The on-site constant of the classical self-consistent harmonic
/// approximation, by bisection.
fn self_consistent_onsite(temperature: f64) -> f64 {
    let kt = BOLTZMANN_HARTREE_PER_KELVIN * temperature;
    let n = REPEATS as usize;
    let residual = |k: f64| {
        let mut sum = 0.0;
        for i in 0..n {
            for j in 0..n {
                for l in 0..n {
                    let q = [i, j, l].map(|x| std::f64::consts::TAU * x as f64 / n as f64);
                    let stiffness = k + 2.0 * SPRING * q.iter().map(|x| 1.0 - x.cos()).sum::<f64>();
                    sum += 1.0 / stiffness;
                }
            }
        }
        let s = kt * sum / (n * n * n) as f64;
        k - (-WELL + 5.0 * QUARTIC * s)
    };
    let (mut low, mut high) = (1e-8, 1.0);
    for _ in 0..200 {
        let mid = 0.5 * (low + high);
        if residual(mid) > 0.0 {
            high = mid;
        } else {
            low = mid;
        }
    }
    0.5 * (low + high)
}

fn harmonic() -> ForceConstants {
    let mut settings = FdSettings::diagonal([3, 3, 3]);
    settings.correct_acoustic_sum = false;
    force_constants::compute(
        &Ctx::default(),
        &crystal(),
        &[MASS],
        &settings,
        |_: &Ctx, request: &Request<'_>| -> Result<Sample> {
            let (energy, forces) = evaluate(&request.lattice, request.fractional);
            Ok(Sample { energy, forces })
        },
    )
    .expect("harmonic force constants")
}

/// The on-site part of the effective second order: the row sum.
fn onsite(fc: &ForceConstants) -> f64 {
    (0..fc.supercell.atoms())
        .map(|b| fc.block(0, b)[0][0])
        .sum()
}

#[test]
fn self_consistent_sampling_stabilises_the_double_well_crystal() {
    let ctx = Ctx::default();
    let initial = harmonic();
    let gamma = dynamical::solve(&ctx, &initial, [0.0; 3]).expect("modes");
    assert!(
        gamma.frequencies[0] < 0.0,
        "the harmonic crystal is unstable"
    );
    assert!((onsite(&initial) + WELL).abs() < 1e-4);

    let temperature = 300.0;
    let reference = self_consistent_onsite(temperature);
    let near = Some(1.1 * A);
    let settings = tdep::Settings {
        regression: regression::Settings {
            orders: vec![Order {
                order: 2,
                cutoff: near,
            }],
            correct_acoustic_sum: false,
            ..regression::Settings::harmonic([[3, 0, 0], [0, 3, 0], [0, 0, 3]])
        },
        sampling: Sampling {
            quantum: false,
            ..Sampling::new(temperature, 30, 5)
        },
        mixing: 0.6,
        max_iterations: 25,
        tolerance: 4.0 / WAVENUMBERS_PER_HARTREE,
    };
    let effective = tdep::run(
        &ctx,
        &crystal(),
        &[MASS],
        &settings,
        &cube_group(),
        &initial,
        |_: &Ctx, request: &regression::Request<'_>| -> Result<Sample> {
            let (energy, forces) = evaluate(&request.lattice, request.fractional);
            Ok(Sample { energy, forces })
        },
    )
    .expect("tdep");
    for (i, it) in effective.iterations.iter().enumerate() {
        println!(
            "iteration {i}: change {:.3} cm-1, lowest {:.3} cm-1, imaginary {}",
            it.change * WAVENUMBERS_PER_HARTREE,
            it.lowest * WAVENUMBERS_PER_HARTREE,
            it.imaginary_modes
        );
    }
    let fc = effective.fitted.second.as_ref().expect("second order");
    let found = onsite(fc);
    println!(
        "on-site: TDEP {found:.5e}, self-consistent reference {reference:.5e}, harmonic {:.1e}",
        -WELL
    );
    assert!(effective.converged);
    let last = effective.iterations.last().expect("an iteration");
    assert_eq!(last.imaginary_modes, 0);
    assert!(last.lowest > 0.0);
    assert!(
        (found - reference).abs() < 0.08 * reference,
        "{found} vs {reference}"
    );
    // The springs are harmonic, so their effective value is exact on average.
    assert!((fc.block(0, 9)[0][0] + SPRING).abs() < 0.1 * SPRING);
}

#[test]
fn sampling_reproduces_the_classical_variance() {
    let ctx = Ctx::default();
    // A stable crystal: shallow well replaced by the springs alone plus a
    // positive on-site constant, sampled at the harmonic model itself.
    let stable = {
        let mut settings = FdSettings::diagonal([3, 3, 3]);
        settings.correct_acoustic_sum = false;
        force_constants::compute(
            &ctx,
            &crystal(),
            &[MASS],
            &settings,
            |_: &Ctx, request: &Request<'_>| -> Result<Sample> {
                let (energy, mut forces) = evaluate(&request.lattice, request.fractional);
                // Flip the well: on-site +a instead of −a (harmonic part).
                for (f, s) in forces.iter_mut().zip(request.fractional) {
                    let cell = [0, 1, 2].map(|i| (s[i] * 3.0).round() / 3.0);
                    let u = row_times([0, 1, 2].map(|i| s[i] - cell[i]), &request.lattice);
                    for a in 0..3 {
                        f[a] -= 2.0 * WELL * u[a];
                    }
                }
                Ok(Sample { energy, forces })
            },
        )
        .expect("stable force constants")
    };
    let temperature = 200.0;
    let configurations = tdep::sample(
        &ctx,
        &stable,
        &Sampling {
            quantum: false,
            pairs: false,
            ..Sampling::new(temperature, 4000, 3)
        },
    )
    .expect("sample");
    let mean: f64 = configurations
        .iter()
        .flat_map(|u| u.iter().map(|v| v[0] * v[0]))
        .sum::<f64>()
        / (configurations.len() * 27) as f64;
    // Exact: (k_B T/N) Σ_q 1/K(q) with on-site +a.
    let kt = BOLTZMANN_HARTREE_PER_KELVIN * temperature;
    let mut sum = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            for l in 0..3 {
                let q = [i, j, l].map(|x| std::f64::consts::TAU * f64::from(x) / 3.0);
                sum += 1.0 / (WELL + 2.0 * SPRING * q.iter().map(|x| 1.0 - x.cos()).sum::<f64>());
            }
        }
    }
    let exact = kt * sum / 27.0;
    println!("<u_x^2>: sampled {mean:.5e}, exact {exact:.5e}");
    assert!((mean - exact).abs() < 0.03 * exact);
}
