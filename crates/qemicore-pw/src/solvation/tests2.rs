//! The second solvation round against closed forms: the isolated-boundary
//! correction against the radial (Born) solution of a smooth spherical
//! dielectric, and the nonlinear Poisson–Boltzmann solve against the linear
//! one in the weak-potential limit and against the Gouy–Chapman first
//! integral of a planar double layer.

#![allow(
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::cast_precision_loss,
    reason = "exact zeros are compared and small fixed loops index grids"
)]

use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::Lattice;

use super::{
    GridOps, boundary,
    dielectric::Switch,
    nonlinear::{self, Ions},
    poisson::{self, Controls, FieldOps, Medium, Preconditioner},
};
use crate::basis::{Cell, DenseGrid};

fn cell(sides: [f64; 3]) -> Cell {
    Cell::new(
        Lattice::new(
            [
                [sides[0], 0.0, 0.0],
                [0.0, sides[1], 0.0],
                [0.0, 0.0, sides[2]],
            ]
            .map(|v| v.map(Length::bohr)),
        )
        .unwrap(),
    )
}

/// Cartesian position of every grid point of an orthorhombic cell.
fn points(grid: &DenseGrid, sides: [f64; 3]) -> Vec<[f64; 3]> {
    let dims = grid.dims();
    let mut out = Vec::with_capacity(grid.len());
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                let f = [i, j, k];
                out.push(std::array::from_fn(|a| {
                    f[a] as f64 / dims[a] as f64 * sides[a]
                }));
            }
        }
    }
    out
}

fn controls(tolerance: f64) -> Controls {
    Controls {
        tolerance,
        relative: 0.0,
        max_iterations: 2000,
        preconditioner: Preconditioner::Poisson,
    }
}

/// The water switch on a model density `0.5 exp(−r²/1.3²)`: vacuum inside
/// 2.8 Bohr, bulk water beyond 3.8.
const WATER: Switch = Switch {
    rho_min: 1e-4,
    rho_max: 5e-3,
    permittivity: 78.3,
};

fn model_density(r: f64) -> f64 {
    0.5 * (-(r * r) / (1.3 * 1.3)).exp()
}

/// Charge enclosed within `r` of a unit charge spread as `exp(−r²/a²)`.
fn enclosed(r: f64, a: f64) -> f64 {
    let x = r / a;
    libm_erf(x) - 2.0 / std::f64::consts::PI.sqrt() * x * (-x * x).exp()
}

/// `erf` by its series (|x| < 3) and continued fraction (beyond), to 1e-14.
fn libm_erf(x: f64) -> f64 {
    if x.abs() > 3.0 {
        // erfc by Lentz's continued fraction.
        let a = x.abs();
        let mut f = a;
        let mut c = a;
        let mut d = 0.0;
        for k in 1..200 {
            let b = 0.5 * f64::from(k);
            d = a + b * d;
            d = 1.0 / d;
            c = a + b / c;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        let erfc = (-a * a).exp() / (f * std::f64::consts::PI.sqrt());
        return x.signum() * (1.0 - erfc);
    }
    let mut term = x;
    let mut sum = x;
    for k in 1..200 {
        term *= -x * x / f64::from(k);
        let add = term / f64::from(2 * k + 1);
        sum += add;
        if add.abs() < 1e-17 {
            break;
        }
    }
    2.0 / std::f64::consts::PI.sqrt() * sum
}

/// The isolated electrostatic solvation energy of a spherical charge in a
/// radial dielectric: `½∫q(r)²(1/ε(r) − 1)/r² dr`.
fn born(width: f64) -> f64 {
    let (outer, steps) = (12.0, 240_000);
    let h = outer / f64::from(steps);
    let mut sum = 0.0;
    for k in 1..=steps {
        let r = (f64::from(k) - 0.5) * h;
        let q = enclosed(r, width);
        let e = WATER.permittivity(model_density(r)).value;
        sum += q * q * (1.0 / e - 1.0) / (r * r) * h;
    }
    // Beyond `outer` the charge is whole and the medium bulk.
    0.5 * (sum + (1.0 / WATER.permittivity - 1.0) / outer)
}

/// A unit Gaussian charge in a smooth spherical cavity: the periodic energy
/// moves with the cube by the screened Madelung term, the corrected one
/// matches the radial solution at every size.
#[test]
fn the_isolated_correction_recovers_the_born_energy_of_a_smooth_cavity() {
    let ctx = Ctx::new();
    let width: f64 = 0.8;
    let reference = born(width);
    let mut corrected = Vec::new();
    let mut periodic = Vec::new();
    for side in [12.0, 15.0] {
        let sides = [side; 3];
        let cell = cell(sides);
        let grid = DenseGrid::new(&ctx, &cell, &cell, 5.0).unwrap();
        let ops = GridOps::new(&ctx, &cell, &grid);
        let centre = [0.5 * side + 0.13, 0.5 * side - 0.07, 0.5 * side + 0.05];
        let displacement: Vec<[f64; 3]> = points(&grid, sides)
            .iter()
            .map(|p| {
                std::array::from_fn(|a| {
                    let d = p[a] - centre[a];
                    d - side * (d / side).round()
                })
            })
            .collect();
        let radius: Vec<f64> = displacement
            .iter()
            .map(|d| (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt())
            .collect();
        let norm = 1.0 / (std::f64::consts::PI.powf(1.5) * width.powi(3));
        let charge: Vec<f64> = radius
            .iter()
            .map(|r| norm * (-(r * r) / (width * width)).exp())
            .collect();
        let permittivity: Vec<f64> = radius
            .iter()
            .map(|&r| WATER.permittivity(model_density(r)).value)
            .collect();
        let medium = Medium {
            permittivity: &permittivity,
            screening: None,
        };
        let solution = poisson::solve(&ops, &charge, &medium, &controls(1e-13), None).unwrap();
        let frame = boundary::Frame { side, displacement };
        let correction = boundary::correction(
            &ops,
            &frame,
            &charge,
            &permittivity,
            WATER.permittivity,
            solution.energy,
            1e-14,
            2000,
        )
        .unwrap();
        println!(
            "L {side}: grid {:?}, periodic {:.6}, corrected {:.6} (monopole {:.6}), radial {reference:.6}; lost charge {:.1e}, dipole {:?}, {} iterations",
            grid.dims(),
            solution.energy,
            solution.energy + correction.energy,
            correction.monopole,
            correction.lost_charge,
            correction.dipole,
            correction.iterations
        );
        assert!(correction.lost_charge.abs() < 1e-3);
        periodic.push(solution.energy);
        corrected.push(solution.energy + correction.energy);
    }
    // The periodic energies differ by the 1/L term; the corrected ones by
    // the grid's resolution of the transition alone.
    assert!((periodic[0] - periodic[1]).abs() > 0.01);
    assert!((corrected[0] - corrected[1]).abs() < 5e-4, "{corrected:?}");
    for value in corrected {
        assert!((value - reference).abs() < 3e-3, "{value} {reference}");
    }
}

/// The nonlinear models reduce to the linearised one for a weak potential:
/// a tiny charge gives the same energy per charge squared.
#[test]
fn the_nonlinear_electrolyte_reduces_to_the_linear_one_for_a_weak_potential() {
    let ctx = Ctx::new();
    let sides = [10.0; 3];
    let cell = cell(sides);
    let grid = DenseGrid::new(&ctx, &cell, &cell, 4.0).unwrap();
    let ops = GridOps::new(&ctx, &cell, &grid);
    let centre = [5.1, 4.9, 5.05];
    let radius: Vec<f64> = points(&grid, sides)
        .iter()
        .map(|p| {
            (0..3)
                .map(|a| (p[a] - centre[a]).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    let width: f64 = 0.8;
    let norm = 1.0 / (std::f64::consts::PI.powf(1.5) * width.powi(3));
    let permittivity: Vec<f64> = radius
        .iter()
        .map(|&r| WATER.permittivity(model_density(r)).value)
        .collect();
    let admitted: Vec<f64> = radius
        .iter()
        .map(|&r| WATER.switch(model_density(r)).value)
        .collect();
    let kb2 = 2.37;
    let beta_z = 1.0 / (qemicore_common::units::BOLTZMANN_HARTREE_PER_KELVIN * 298.15);
    for (scale, packing) in [(1e-3, 0.0), (1e-3, 0.05), (1.0, 0.0), (1.0, 0.05)] {
        let charge: Vec<f64> = radius
            .iter()
            .map(|r| scale * norm * (-(r * r) / (width * width)).exp())
            .collect();
        let screening: Vec<f64> = admitted.iter().map(|h| kb2 * h).collect();
        let linear = poisson::solve(
            &ops,
            &charge,
            &Medium {
                permittivity: &permittivity,
                screening: Some(&screening),
            },
            &controls(if scale < 0.01 { 1e-21 } else { 1e-12 }),
            None,
        )
        .unwrap();
        let ions = Ions {
            admitted: &admitted,
            bulk_screening: kb2,
            beta_z,
            packing,
        };
        let medium = Medium {
            permittivity: &permittivity,
            screening: None,
        };
        let solution = nonlinear::solve(
            &ops,
            &charge,
            &medium,
            &ions,
            &controls(if scale < 0.01 { 1e-21 } else { 1e-12 }),
            None,
        )
        .unwrap();
        let phi: Vec<f64> = solution
            .vacuum
            .iter()
            .zip(&solution.reaction)
            .map(|(a, b)| a + b)
            .collect();
        let ionic = nonlinear::ionic_charge(&ions, &phi, ops.element());
        let relative = (solution.energy - linear.energy) / linear.energy.abs();
        println!(
            "charge {scale} packing {packing}: linear {:.10e}, nonlinear {:.10e} (relative {relative:.2e}), {} CG iterations, error {:.1e}, ionic charge {ionic:.8}",
            linear.energy, solution.energy, solution.iterations, solution.error
        );
        assert!(solution.converged);
        assert!((ionic + scale).abs() < 1e-4 * scale, "{ionic}");
        if scale < 0.01 {
            assert!(relative.abs() < 1e-5, "{relative}");
        } else {
            // A unit charge: βφ reaches several units at the cavity, where
            // the two models part.
            assert!(relative.abs() > 1e-4, "{relative}");
        }
    }
}

/// A planar Gaussian sheet of charge in a uniform electrolyte: away from
/// the sheet, the first integral of the one-dimensional Poisson–Boltzmann
/// equation, `(ε/8π)(dφ/dz)² = U(φ)`, holds pointwise (Gouy–Chapman).
#[test]
fn a_planar_double_layer_satisfies_the_gouy_chapman_first_integral() {
    let ctx = Ctx::new();
    let sides = [2.0, 2.0, 60.0];
    let cell = cell(sides);
    let grid = DenseGrid::new(&ctx, &cell, &cell, 8.0).unwrap();
    let ops = GridOps::new(&ctx, &cell, &grid);
    let z: Vec<f64> = points(&grid, sides).iter().map(|p| p[2]).collect();
    // Wide enough that its Fourier tail at the grid's edge is below 1e-15:
    // a narrower sheet rings across the cell at a level comparable with the
    // ionic charge far from it, and the first integral fails by that much.
    let (centre, width) = (30.0, 1.5);
    // Surface charge 0.004 e/Bohr² (about 0.23 C/m²): βzφ at the sheet is
    // several units, far from the linear regime.
    let sigma = 0.01;
    let norm = sigma / (std::f64::consts::PI.sqrt() * width);
    let charge: Vec<f64> = z
        .iter()
        .map(|&x| norm * (-((x - centre) / width).powi(2)).exp())
        .collect();
    let epsilon = 78.3;
    let permittivity = vec![epsilon; grid.len()];
    let admitted = vec![1.0; grid.len()];
    // 1 M: Debye length sqrt(ε/k²) ≈ 5.7 Bohr.
    let beta_z = 1.0 / (qemicore_common::units::BOLTZMANN_HARTREE_PER_KELVIN * 298.15);
    let kb2 = 8.0 * std::f64::consts::PI * super::PER_BOHR3_PER_MOLAR * beta_z;
    for packing in [0.0, 0.05] {
        let ions = Ions {
            admitted: &admitted,
            bulk_screening: kb2,
            beta_z,
            packing,
        };
        let solution = nonlinear::solve(
            &ops,
            &charge,
            &Medium {
                permittivity: &permittivity,
                screening: None,
            },
            &ions,
            &controls(1e-14),
            None,
        )
        .unwrap();
        assert!(
            solution.converged,
            "error {:e} after {} iterations",
            solution.error, solution.iterations
        );
        let phi: Vec<f64> = solution
            .vacuum
            .iter()
            .zip(&solution.reaction)
            .map(|(a, b)| a + b)
            .collect();
        let field = ops.gradient(&phi).unwrap();
        // The periodic solution is symmetric about the midplane between the
        // sheet and its image, where the field vanishes: the integration
        // constant is −U(φ_mid), exactly.
        let sheet = beta_z * phi.iter().copied().fold(f64::MIN, f64::max);
        let middle = phi
            .iter()
            .zip(&z)
            .min_by(|a, b| {
                let da = ((a.1 - centre).abs() - 30.0).abs();
                let db = ((b.1 - centre).abs() - 30.0).abs();
                da.total_cmp(&db)
            })
            .map(|(p, _)| ions.free_energy(*p)[0])
            .unwrap();
        let mut worst: f64 = 0.0;
        for j in 0..grid.len() {
            let distance = (z[j] - centre).abs();
            if !(6.0..26.0).contains(&distance) {
                continue;
            }
            let lhs = epsilon / (8.0 * std::f64::consts::PI) * field[2][j] * field[2][j];
            let rhs = ions.free_energy(phi[j])[0] - middle;
            worst = worst.max((lhs - rhs).abs() / ions.free_energy(phi[j])[0]);
        }
        println!(
            "packing {packing}: beta z phi at the sheet {sheet:.3}, worst relative mismatch of the first integral {worst:.2e}, {} CG iterations",
            solution.iterations
        );
        assert!(sheet > 2.0, "{sheet}");
        assert!(worst < 1e-4, "{worst}");
    }
}
