//! The generalised Poisson solve against closed forms on the plane-wave grid.

#![allow(
    clippy::float_cmp,
    clippy::needless_range_loop,
    reason = "exact zeros are compared and small fixed loops index grids"
)]

use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::Lattice;

use super::{
    GridOps,
    poisson::{self, Controls, FieldOps, Medium, Preconditioner},
};
use crate::basis::{Cell, DenseGrid};

const SIDE: f64 = 10.0;

fn setup(ctx: &Ctx) -> (Cell, DenseGrid) {
    let cell = Cell::new(
        Lattice::new(
            [[SIDE, 0.0, 0.0], [0.0, SIDE, 0.0], [0.0, 0.0, SIDE]].map(|v| v.map(Length::bohr)),
        )
        .unwrap(),
    );
    let grid = DenseGrid::new(ctx, &cell, &cell, 4.0).unwrap();
    (cell, grid)
}

/// Fourier coefficients of Gaussian charges `(q, width, fractional centre)`.
fn gaussians(cell: &Cell, grid: &DenseGrid, charges: &[(f64, f64, [f64; 3])]) -> Vec<[f64; 2]> {
    (0..grid.len())
        .map(|index| {
            let n = grid.frequency()[index];
            let g2 = grid.g2()[index];
            let mut z = [0.0, 0.0];
            for &(q, width, f) in charges {
                let amplitude = q / cell.volume() * (-0.25 * g2 * width * width).exp();
                let phase = std::f64::consts::TAU
                    * (f64::from(n[0]) * f[0] + f64::from(n[1]) * f[1] + f64::from(n[2]) * f[2]);
                z[0] += amplitude * phase.cos();
                z[1] -= amplitude * phase.sin();
            }
            z
        })
        .collect()
}

const DIPOLE: [(f64, f64, [f64; 3]); 2] = [
    (1.0, 0.6, [0.45, 0.52, 0.5]),
    (-1.0, 0.9, [0.6, 0.47, 0.55]),
];

fn controls(tolerance: f64, preconditioner: Preconditioner) -> Controls {
    Controls {
        tolerance,
        relative: 0.0,
        max_iterations: 500,
        preconditioner,
    }
}

/// `(1/8π)∫|∇φ₀|²`, the vacuum energy on the grid's masked derivative.
fn vacuum_energy(ops: &GridOps<'_>, solution: &poisson::Solution) -> f64 {
    let g = &solution.vacuum_gradient;
    let squared: Vec<f64> = (0..ops.len())
        .map(|j| g[0][j] * g[0][j] + g[1][j] * g[1][j] + g[2][j] * g[2][j])
        .collect();
    ops.element() * squared.iter().sum::<f64>() / (8.0 * std::f64::consts::PI)
}

#[test]
fn a_uniform_dielectric_scales_the_vacuum_energy_by_its_inverse() {
    let ctx = Ctx::new();
    let (cell, grid) = setup(&ctx);
    let ops = GridOps::new(&ctx, &cell, &grid);
    let charge = grid
        .to_real(&ctx, &gaussians(&cell, &grid, &DIPOLE))
        .unwrap();
    let permittivity = vec![78.3; grid.len()];
    let medium = Medium {
        permittivity: &permittivity,
        screening: None,
    };
    for preconditioner in [Preconditioner::Poisson, Preconditioner::Scaled] {
        let solution = poisson::solve(
            &ops,
            &charge,
            &medium,
            &controls(1e-12, preconditioner),
            None,
        )
        .unwrap();
        let exact = (1.0 / 78.3 - 1.0) * vacuum_energy(&ops, &solution);
        println!(
            "{preconditioner:?}: {} iterations, energy {:.12} exact {exact:.12} bound {:e}",
            solution.iterations, solution.energy, solution.error
        );
        assert!(solution.converged && solution.rigorous);
        assert!(
            exact - solution.energy >= -1e-12,
            "the iterate's energy is a lower bound"
        );
        assert!(exact - solution.energy <= solution.error + 1e-12);
        if preconditioner == Preconditioner::Scaled {
            // ε^{-1/2} L⁻¹ ε^{-1/2} is A⁻¹ itself for a uniform ε.
            assert!(solution.iterations <= 2);
        }
    }
}

#[test]
fn unit_permittivity_gives_exactly_nothing() {
    let ctx = Ctx::new();
    let (cell, grid) = setup(&ctx);
    let ops = GridOps::new(&ctx, &cell, &grid);
    let charge = grid
        .to_real(&ctx, &gaussians(&cell, &grid, &DIPOLE))
        .unwrap();
    let permittivity = vec![1.0; grid.len()];
    let medium = Medium {
        permittivity: &permittivity,
        screening: None,
    };
    let solution = poisson::solve(
        &ops,
        &charge,
        &medium,
        &controls(1e-12, Preconditioner::Poisson),
        None,
    )
    .unwrap();
    assert_eq!(solution.iterations, 0);
    assert_eq!(solution.energy, 0.0);
    assert!(solution.reaction.iter().all(|x| *x == 0.0));
}

/// Linearised Poisson–Boltzmann with uniform `ε` and `k²`: in reciprocal
/// space `φ(G) = 4πρ(G)/(ε|G|² + k²)` at every `G`, the cell's own charge
/// included, and the energy is `½∫ρφ`.
#[test]
fn a_uniform_electrolyte_matches_the_screened_closed_form_neutral_and_charged() {
    let ctx = Ctx::new();
    let (cell, grid) = setup(&ctx);
    let ops = GridOps::new(&ctx, &cell, &grid);
    let (epsilon, k2) = (78.3, 0.05);
    for charges in [DIPOLE.to_vec(), vec![(1.0, 0.6, [0.45, 0.52, 0.5])]] {
        // The coefficients of the real field actually on the grid: on the
        // Nyquist planes the analytic ones are not those of a real field.
        let charge = grid
            .to_real(&ctx, &gaussians(&cell, &grid, &charges))
            .unwrap();
        let coefficients = grid.to_reciprocal(&ctx, &charge).unwrap();
        let mut screened = 0.0;
        let mut vacuum = 0.0;
        for (index, z) in coefficients.iter().enumerate() {
            let g = grid.derivative(&cell, index);
            let m2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            let power = z[0] * z[0] + z[1] * z[1];
            screened +=
                0.5 * cell.volume() * 4.0 * std::f64::consts::PI * power / (epsilon * m2 + k2);
            if m2 > 0.0 {
                vacuum += 0.5 * cell.volume() * 4.0 * std::f64::consts::PI * power / m2;
            }
        }
        let permittivity = vec![epsilon; grid.len()];
        let screening = vec![k2; grid.len()];
        let medium = Medium {
            permittivity: &permittivity,
            screening: Some(&screening),
        };
        for preconditioner in [Preconditioner::Poisson, Preconditioner::Scaled] {
            let solution = poisson::solve(
                &ops,
                &charge,
                &medium,
                &controls(1e-13, preconditioner),
                None,
            )
            .unwrap();
            let exact = screened - vacuum;
            println!(
                "{} charges, {preconditioner:?}: {} iterations, {:.12} against {exact:.12}",
                charges.len(),
                solution.iterations,
                solution.energy
            );
            assert!(!solution.rigorous);
            assert!(
                (solution.energy - exact).abs() < 1e-9,
                "{} {exact}",
                solution.energy
            );
        }
    }
}

/// A smooth spherical cavity: the iterate's energy approaches the converged
/// one from below, and what it misses is within the certificate.
#[test]
fn the_certificate_bounds_what_a_loose_solve_misses() {
    let ctx = Ctx::new();
    let (cell, grid) = setup(&ctx);
    let ops = GridOps::new(&ctx, &cell, &grid);
    let charge = grid
        .to_real(&ctx, &gaussians(&cell, &grid, &DIPOLE))
        .unwrap();
    let dims = grid.dims();
    let mut permittivity = Vec::with_capacity(grid.len());
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                let f = [i, j, k].map(|x| x as f64);
                let r: f64 = (0..3)
                    .map(|a| (f[a] / dims[a] as f64 - 0.52) * SIDE)
                    .map(|x| x * x)
                    .sum::<f64>()
                    .sqrt();
                let s = ((r - 2.0) / 1.5).clamp(0.0, 1.0);
                let smooth = s * s * (3.0 - 2.0 * s);
                permittivity.push(1.0 + 77.3 * smooth);
            }
        }
    }
    let medium = Medium {
        permittivity: &permittivity,
        screening: None,
    };
    for preconditioner in [Preconditioner::Poisson, Preconditioner::Scaled] {
        let reference = poisson::solve(
            &ops,
            &charge,
            &medium,
            &controls(1e-15, preconditioner),
            None,
        )
        .unwrap();
        for tolerance in [1e-4, 1e-6, 1e-8] {
            let loose = poisson::solve(
                &ops,
                &charge,
                &medium,
                &controls(tolerance, preconditioner),
                None,
            )
            .unwrap();
            let missed = reference.energy - loose.energy;
            println!(
                "{preconditioner:?} tolerance {tolerance:e}: {} iterations (reference {}), missed {missed:e}, bound {:e}",
                loose.iterations, reference.iterations, loose.error
            );
            assert!(missed >= -1e-13 && missed <= loose.error + 1e-13);
        }
    }
}

mod derivatives {
    //! The forces and stress of `E_solv` against finite differences at a
    //! fixed density, with no self-consistency in between: an exact check of
    //! the expressions, free of the noise of converged total energies.

    use qemicore_common::{ctx::Ctx, units::Energy, units::Length};
    use qemicore_pbc::{Crystal, Lattice, Site};

    use super::super::{Electrolyte, GridOps, Model, forces_at, prepare, report, state, stress_at};
    use crate::solvation::poisson::FieldOps;
    use crate::system::System;

    const WATER: [(u32, [f64; 3]); 3] = [
        (8, [0.21, -0.35, 0.17]),
        (1, [1.640_9, 0.756_6, 0.17]),
        (1, [-1.220_9, 0.756_6, 0.17]),
    ];

    fn lattice(vectors: [[f64; 3]; 3]) -> Lattice {
        Lattice::new(vectors.map(|v| v.map(Length::bohr))).unwrap()
    }

    /// Water in the cell `vectors`, at Cartesian positions given in the
    /// unstrained 9 Bohr cube and carried as fractional coordinates, with
    /// atom `moved` displaced by `shift` (Cartesian, unstrained).
    fn system(
        ctx: &Ctx,
        vectors: [[f64; 3]; 3],
        moved: usize,
        shift: [f64; 3],
        model: &Model,
    ) -> System {
        system_at(ctx, vectors, moved, shift, model, 4.0)
    }

    fn system_at(
        ctx: &Ctx,
        vectors: [[f64; 3]; 3],
        moved: usize,
        shift: [f64; 3],
        model: &Model,
        cutoff: f64,
    ) -> System {
        let side = 9.0;
        let sites = WATER
            .iter()
            .enumerate()
            .map(|(a, &(z, r))| {
                let mut r = r;
                if a == moved {
                    for x in 0..3 {
                        r[x] += shift[x];
                    }
                }
                Site {
                    z,
                    fractional: r.map(|x| 0.5 + x / side),
                }
            })
            .collect();
        let crystal = Crystal::new(ctx, lattice(vectors), [true; 3], sites).unwrap();
        let cube = lattice([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]]);
        let mut system = System::new(ctx, &crystal, Energy::hartree(cutoff), Some(cube)).unwrap();
        system.solvent = Some(prepare(ctx, &system, model, 1.0).unwrap());
        system
    }

    /// Water at its unstrained positions in the cell `vectors`, at a cutoff.
    pub(super) fn system_for(
        ctx: &Ctx,
        vectors: [[f64; 3]; 3],
        model: &Model,
        cutoff: f64,
    ) -> System {
        system_at(ctx, vectors, 9, [0.0; 3], model, cutoff)
    }

    fn energy(ctx: &Ctx, system: &System, density: &[f64]) -> f64 {
        let ops = GridOps::new(ctx, &system.cell, &system.grid);
        let prepared = system.solvent.as_ref().unwrap();
        let state = state(&ops, system, prepared, density, false).unwrap();
        report(&state, prepared, ops.element()).total
    }

    fn derivative(f: impl Fn(f64) -> f64, h: f64) -> f64 {
        (8.0 * (f(h) - f(-h)) - (f(2.0 * h) - f(-2.0 * h))) / (12.0 * h)
    }

    fn models() -> Vec<(Model, f64)> {
        let tight = Model {
            tolerance: 1e-15,
            max_iterations: 2000,
            ..Model::water()
        };
        let mut out = vec![
            (tight, 1.0),
            // A charged density in an electrolyte: the screening and the
            // uniform-background terms enter too.
            (
                Model {
                    electrolyte: Some(Electrolyte::monovalent(1.0)),
                    ..tight
                },
                0.97,
            ),
        ];
        out.extend(
            second_round(&tight)
                .into_iter()
                .filter(|(m, _)| m.asymmetry.is_none()),
        );
        out
    }

    /// The opt-in models of the second round: a smoothed cavity with a
    /// regularised surface, a size-modified nonlinear electrolyte on a
    /// charged density, and a charge-asymmetric dielectric on a charged
    /// density (no stress).
    pub(super) fn second_round(tight: &Model) -> Vec<(Model, f64)> {
        use super::super::{Asymmetry, Response};
        let mut size_modified = Electrolyte::monovalent(1.0);
        size_modified.response = Response::ions_of_radius(3.0);
        vec![
            (
                Model {
                    smoothing: 0.6,
                    ..*tight
                },
                1.0,
            ),
            (
                Model {
                    surface_floor: 1e-4,
                    ..*tight
                },
                1.0,
            ),
            (
                Model {
                    electrolyte: Some(size_modified),
                    smoothing: 0.4,
                    ..*tight
                },
                0.97,
            ),
            (
                Model {
                    asymmetry: Some(Asymmetry::candle_water()),
                    ..*tight
                },
                1.03,
            ),
        ]
    }

    /// The Kohn–Sham potential of every model is the density derivative of
    /// its grid energy: `⟨v, δn⟩` against a finite difference of `E_solv`
    /// along a smooth perturbation.
    #[test]
    fn the_potential_is_the_density_derivative_of_the_energy() {
        let ctx = Ctx::new();
        let tight = Model {
            tolerance: 1e-15,
            max_iterations: 2000,
            ..Model::water()
        };
        let mut cases = vec![
            (tight, 1.0),
            (
                Model {
                    electrolyte: Some(Electrolyte::monovalent(1.0)),
                    ..tight
                },
                0.97,
            ),
        ];
        cases.extend(second_round(&tight));
        for (model, scale) in cases {
            let system = system(&ctx, CUBE, 9, [0.0; 3], &model);
            let density: Vec<f64> = system.atomic.iter().map(|x| x * scale).collect();
            let ops = GridOps::new(&ctx, &system.cell, &system.grid);
            let prepared = system.solvent.as_ref().unwrap();
            let state = state(&ops, &system, prepared, &density, false).unwrap();
            let (potential, _) = super::super::derivatives(&ops, &state, &model).unwrap();
            let dims = system.grid.dims();
            let mut direction = Vec::with_capacity(density.len());
            for i in 0..dims[0] {
                for j in 0..dims[1] {
                    for k in 0..dims[2] {
                        let x = std::f64::consts::TAU * i as f64 / dims[0] as f64;
                        let y = std::f64::consts::TAU * j as f64 / dims[1] as f64;
                        let z = std::f64::consts::TAU * k as f64 / dims[2] as f64;
                        direction.push(0.3 * x.sin() + 0.2 * (y + 2.0 * z).cos());
                    }
                }
            }
            let direction: Vec<f64> = direction.iter().zip(&density).map(|(d, n)| d * n).collect();
            let analytic = ops.element()
                * potential
                    .iter()
                    .zip(&direction)
                    .map(|(v, d)| v * d)
                    .sum::<f64>();
            let numeric = derivative(
                |h| {
                    let moved: Vec<f64> = density
                        .iter()
                        .zip(&direction)
                        .map(|(n, d)| n + h * d)
                        .collect();
                    energy(&ctx, &system, &moved)
                },
                1e-3,
            );
            println!(
                "smoothing {} floor {:e} asymmetry {} electrolyte {:?}: analytic {analytic:.12} numeric {numeric:.12}",
                model.smoothing,
                model.surface_floor,
                model.asymmetry.is_some(),
                model.electrolyte.map(|e| e.response)
            );
            assert!(analytic.abs() > 1e-5);
            // The finite difference is good to a few 1e-10 Hartree here; the
            // asymmetric shift's tanh(x²) has a jump in its second derivative
            // at x = 0 that the stencil straddles at some grid points.
            let relative = if model.asymmetry.is_some() {
                1e-6
            } else {
                1e-7
            };
            assert!(
                (analytic - numeric).abs() < relative * analytic.abs() + 5e-10,
                "{analytic} {numeric}"
            );
        }
    }

    /// With a charge-asymmetric dielectric the ions also shift the
    /// thresholds; the forces carry that term.
    #[test]
    fn asymmetric_forces_are_the_position_derivative_at_fixed_density() {
        let ctx = Ctx::new();
        let tight = Model {
            tolerance: 1e-15,
            max_iterations: 2000,
            ..Model::water()
        };
        for (model, scale) in second_round(&tight)
            .into_iter()
            .filter(|(m, _)| m.asymmetry.is_some())
        {
            let reference = system(&ctx, CUBE, 9, [0.0; 3], &model);
            let density: Vec<f64> = reference.atomic.iter().map(|x| x * scale).collect();
            let forces = forces_at(&ctx, &reference, &density).unwrap();
            let direction = [0.6, -0.3, 0.5];
            for atom in [0, 1] {
                let numeric = -derivative(
                    |h| {
                        energy(
                            &ctx,
                            &system(&ctx, CUBE, atom, direction.map(|d| d * h), &model),
                            &density,
                        )
                    },
                    1e-3,
                );
                let analytic: f64 = (0..3).map(|x| forces[atom][x] * direction[x]).sum();
                println!("asymmetric atom {atom}: analytic {analytic:.12} numeric {numeric:.12}");
                // f_sat = D tanh(x²) has a jump in its second derivative at
                // x = 0, which the fourth-order difference straddles at
                // some grid points: 1e-5 relative, not 1e-8.
                assert!(
                    (analytic - numeric).abs() < 1e-5 * analytic.abs() + 1e-9,
                    "{analytic} {numeric}"
                );
            }
            assert_eq!(
                stress_at(&ctx, &reference, &density).unwrap_err().code(),
                "UNSUPPORTED"
            );
        }
    }

    pub(super) const CUBE: [[f64; 3]; 3] = [[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]];

    #[test]
    fn forces_are_the_position_derivative_at_fixed_density() {
        let ctx = Ctx::new();
        for (model, scale) in models() {
            let reference = system(&ctx, CUBE, 9, [0.0; 3], &model);
            let density: Vec<f64> = reference.atomic.iter().map(|x| x * scale).collect();
            let forces = forces_at(&ctx, &reference, &density).unwrap();
            let direction = [0.6, -0.3, 0.5];
            for atom in [0, 1] {
                let numeric = -derivative(
                    |h| {
                        energy(
                            &ctx,
                            &system(&ctx, CUBE, atom, direction.map(|d| d * h), &model),
                            &density,
                        )
                    },
                    1e-3,
                );
                let analytic: f64 = (0..3).map(|x| forces[atom][x] * direction[x]).sum();
                println!(
                    "scale {scale} atom {atom}: analytic {analytic:.12} numeric {numeric:.12}"
                );
                assert!(analytic.abs() > 1e-5);
                assert!(
                    (analytic - numeric).abs() < 1e-8 * analytic.abs().max(1.0),
                    "{analytic} {numeric}"
                );
            }
        }
    }

    #[test]
    fn stress_is_the_strain_derivative_at_fixed_coefficients() {
        let ctx = Ctx::new();
        let strain = [[0.7, 0.3, -0.2], [0.3, -0.5, 0.4], [-0.2, 0.4, 0.2]];
        let volume = 729.0;
        for (model, scale) in models() {
            let reference = system(&ctx, CUBE, 9, [0.0; 3], &model);
            let density: Vec<f64> = reference.atomic.iter().map(|x| x * scale).collect();
            let tensor = stress_at(&ctx, &reference, &density).unwrap();
            let strained = |h: f64| {
                let vectors: [[f64; 3]; 3] = std::array::from_fn(|i| {
                    std::array::from_fn(|x| {
                        CUBE[i][x] + h * (0..3).map(|y| strain[x][y] * CUBE[i][y]).sum::<f64>()
                    })
                });
                let system = system(&ctx, vectors, 9, [0.0; 3], &model);
                // Fixed coefficients: the grid values scale as 1/Ω.
                let ratio = volume / system.cell.volume();
                let scaled: Vec<f64> = density.iter().map(|x| x * ratio).collect();
                energy(&ctx, &system, &scaled)
            };
            let numeric = derivative(strained, 1e-4) / volume;
            let analytic: f64 = (0..3)
                .flat_map(|i| (0..3).map(move |j| (i, j)))
                .map(|(i, j)| tensor[i][j] * strain[i][j])
                .sum();
            println!("scale {scale}: analytic {analytic:.14} numeric {numeric:.14}");
            assert!(analytic.abs() > 1e-6);
            assert!(
                (analytic - numeric).abs() < 1e-6 * analytic.abs(),
                "{analytic} {numeric}"
            );
        }
    }
}

mod background {
    //! A charged density in an electrolyte: the electrolyte carries the
    //! opposite charge, and the energy does not depend on the width of the
    //! Gaussian ionic charges once the uniform-background term is included.

    use qemicore_common::ctx::Ctx;

    use super::super::{Electrolyte, GridOps, Model, background, report, state};
    use super::derivatives::{CUBE, system_for};

    #[test]
    fn the_energy_of_a_charged_cell_in_an_electrolyte_does_not_depend_on_the_ionic_width() {
        let ctx = Ctx::new();
        let mut energies = Vec::new();
        let mut terms = Vec::new();
        // At 20 Ha the Gaussians are resolved (exp(−2 E_cut σ²) ≤ 2e-3):
        // at 4 Ha their truncated tails ring far into the solvent.
        for spread in [0.4, 0.5] {
            let model = Model {
                ion_spread: spread,
                tolerance: 1e-14,
                max_iterations: 2000,
                electrolyte: Some(Electrolyte::monovalent(1.0)),
                ..Model::water()
            };
            let system = system_for(&ctx, CUBE, &model, 20.0);
            // 0.97 of the neutral atomic density: a charge of about +0.24.
            let density: Vec<f64> = system.atomic.iter().map(|x| 0.97 * x).collect();
            let ops = GridOps::new(&ctx, &system.cell, &system.grid);
            let prepared = system.solvent.as_ref().unwrap();
            let state = state(&ops, &system, prepared, &density, false).unwrap();
            let report = report(
                &state,
                prepared,
                super::super::poisson::FieldOps::element(&ops),
            );
            let term = background(
                &system,
                prepared,
                &density,
                super::super::poisson::FieldOps::element(&ops),
            )
            .0;
            println!(
                "sigma {spread}: total {:.10}, background term {term:.3e}, electrolyte charge {:?}, ionic charge in the solvent {:.2e}",
                report.total, report.electrolyte_charge, report.ion_overlap
            );
            let element = super::super::poisson::FieldOps::element(&ops);
            let solute: f64 = element
                * prepared
                    .ions
                    .iter()
                    .zip(&density)
                    .map(|(i, n)| i - n)
                    .sum::<f64>();
            assert!((report.electrolyte_charge.unwrap() + solute).abs() < 1e-5);
            energies.push(report.total);
            terms.push(term);
        }
        let change = energies[1] - energies[0];
        let term_change = terms[1] - terms[0];
        println!(
            "width dependence {change:.3e}, of which the background term alone {term_change:.3e}"
        );
        assert!(
            change.abs() < 0.05 * term_change.abs(),
            "{change} {term_change}"
        );
    }
}
