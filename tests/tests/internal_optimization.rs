//! Standalone internal-coordinate optimization on the native electronic surface.
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_opt::{
    internal::{Coordinates, optimizer},
    rfo,
};
use qemicore_scf::{cphf::directional::molecular::Reference, grad::analytic};

fn molecule(water: bool) -> Molecule {
    let atoms = if water {
        vec![
            Atom::new("O", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("H", Point::bohr(0., 1.65, 1.1)).unwrap(),
            Atom::new("H", Point::bohr(0.1, -1.5, 1.)).unwrap(),
        ]
    } else {
        vec![
            Atom::new("H", Point::bohr(0., 0., -0.85)).unwrap(),
            Atom::new("H", Point::bohr(0., 0., 0.85)).unwrap(),
        ]
    };
    Molecule::new(atoms, 0, 1).unwrap()
}
fn surface(ctx: &Ctx, mol: &Molecule) -> Result<(f64, Vec<[f64; 3]>)> {
    let basis = BasisSet::build("STO-3G", mol)?;
    let reference = Reference::new(ctx, mol, &basis)?;
    let gradient = analytic::gradient(ctx, mol, &basis, reference.state())?;
    Ok((reference.state().energy_total, gradient))
}
fn settings() -> rfo::Settings {
    rfo::Settings {
        max_force: 1e-6,
        rms_force: 1e-6,
        max_displacement: 1e-5,
        rms_displacement: 1e-5,
        ..rfo::Settings::default()
    }
}

#[test]
fn recharted_native_water_and_reframed_carbon_dioxide_match_cartesian_minima() {
    use qemicore_opt::{Constraint, Constraints, internal::Primitive};
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    for water in [true, false] {
        for constrained in [false, true] {
            let mol = if water {
                molecule(true)
            } else {
                carbon_dioxide(true)
            };
            let bonds = if water {
                vec![[0, 1], [0, 2]]
            } else {
                vec![[0, 1], [1, 2]]
            };
            let coords = Coordinates::from_bonds_with_linear_bends(&ctx, &mol, &bonds).unwrap();
            let items = if constrained {
                vec![Constraint::Bond {
                    atoms: [0, 1],
                    target: if water { 2.1 } else { 2.4 },
                }]
            } else {
                vec![]
            };
            let held = Constraints::new(items, &mol).unwrap();
            let got = optimizer::reset::run(
                &ctx,
                &mol,
                &coords,
                settings(),
                &held,
                1,
                |ctx, m, old| {
                    if water {
                        let mut graph = bonds.clone();
                        if old.primitives().len() == 3 {
                            graph.push([1, 2]);
                        }
                        Coordinates::from_bonds(ctx, m, &graph)
                    } else {
                        let primitives = old
                            .primitives()
                            .iter()
                            .map(|p| match *p {
                                Primitive::AxialBend {
                                    atoms,
                                    axis,
                                    component,
                                } => Primitive::AxialBend {
                                    atoms,
                                    axis: u8::from(axis == 0),
                                    component,
                                },
                                other => other,
                            })
                            .collect();
                        Coordinates::new(ctx, m, primitives)
                    }
                },
                surface,
            )
            .unwrap();
            let cartesian = rfo::run_constrained(&ctx, &mol, settings(), &held, surface).unwrap();
            assert!(got.optimized.result.converged && cartesian.converged);
            assert!(!got.resets.is_empty());
            assert!((got.optimized.result.energy - cartesian.energy).abs() < 1e-8);
            for atoms in bonds {
                let c = Constraint::Bond { atoms, target: 1. };
                assert!(
                    (c.value(&got.optimized.result.molecule) - c.value(&cartesian.molecule)).abs()
                        < 2e-4
                );
            }
            assert!(
                held.residuals(&got.optimized.result.molecule)
                    .iter()
                    .all(|r| r.abs() <= 1e-10)
            );
            let fresh = surface(&ctx, &got.optimized.result.molecule).unwrap();
            assert_eq!(fresh.0.to_bits(), got.optimized.result.energy.to_bits());
            assert_eq!(fresh.1, got.optimized.result.gradient);
            for r in &got.resets {
                assert!(r.after_cycle < got.optimized.result.cycles.len());
            }
            drop(got);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn constrained_recharted_native_state_and_history_are_bitwise_across_threads() {
    use qemicore_opt::{Constraint, Constraints};
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new().with_memory_limit(64 << 20);
                let mol = molecule(true);
                let coords = Coordinates::from_bonds(&ctx, &mol, &[[0, 1], [0, 2]]).unwrap();
                let held = Constraints::new(
                    vec![Constraint::Bond {
                        atoms: [0, 1],
                        target: 2.1,
                    }],
                    &mol,
                )
                .unwrap();
                let got = optimizer::reset::run(
                    &ctx,
                    &mol,
                    &coords,
                    settings(),
                    &held,
                    1,
                    |ctx, m, old| {
                        let mut bonds = vec![[0, 1], [0, 2]];
                        if old.primitives().len() == 3 {
                            bonds.push([1, 2]);
                        }
                        Coordinates::from_bonds(ctx, m, &bonds)
                    },
                    surface,
                )
                .unwrap();
                assert!(got.optimized.result.converged);
                assert!(!got.resets.is_empty());
                let result = &got.optimized.result;
                let mut bits = vec![
                    result.energy.to_bits(),
                    result.residual_energy.to_bits(),
                    got.optimized.evaluations as u64,
                    got.optimized.accepted_corrections as u64,
                ];
                bits.extend(result.gradient.iter().flatten().map(|v| v.to_bits()));
                for atom in &result.molecule.atoms {
                    bits.extend(
                        [atom.position.x, atom.position.y, atom.position.z].map(f64::to_bits),
                    );
                }
                for c in &result.cycles {
                    bits.extend(
                        [
                            c.energy,
                            c.energy_change,
                            c.max_force,
                            c.rms_force,
                            c.max_displacement,
                            c.rms_displacement,
                            c.trust_radius,
                        ]
                        .map(f64::to_bits),
                    );
                    bits.extend([c.rejected as u64, u64::from(c.hessian_updated)]);
                }
                for r in &got.resets {
                    bits.extend([
                        r.after_cycle as u64,
                        r.from_rank as u64,
                        r.to_rank as u64,
                        r.from_primitives as u64,
                        r.to_primitives as u64,
                    ]);
                }
                drop(got);
                assert_eq!(ctx.memory().used(), 0);
                bits
            })
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
}

#[test]
fn native_constrained_water_and_framed_carbon_dioxide_match_cartesian_minima() {
    use qemicore_opt::{Constraint, Constraints};
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    for water in [true, false] {
        let mol = if water {
            molecule(true)
        } else {
            carbon_dioxide(true)
        };
        let (bonds, atoms, target) = if water {
            (vec![[0, 1], [0, 2]], [0, 1], 2.1)
        } else {
            (vec![[0, 1], [1, 2]], [0, 1], 2.4)
        };
        let coords = Coordinates::from_bonds_with_linear_bends(&ctx, &mol, &bonds).unwrap();
        let held = Constraints::new(vec![Constraint::Bond { atoms, target }], &mol).unwrap();
        let got =
            optimizer::run_constrained(&ctx, &mol, &coords, settings(), &held, surface).unwrap();
        let cartesian = rfo::run_constrained(&ctx, &mol, settings(), &held, surface).unwrap();
        assert!(got.result.converged && cartesian.converged);
        assert!((got.result.energy - cartesian.energy).abs() < 1e-8);
        assert!(held.residuals(&got.result.molecule)[0].abs() <= 1e-10);
        for atoms in bonds {
            let distance = Constraint::Bond { atoms, target: 1. };
            assert!(
                (distance.value(&got.result.molecule) - distance.value(&cartesian.molecule)).abs()
                    < 2e-4
            );
        }
        let fresh = surface(&ctx, &got.result.molecule).unwrap();
        assert_eq!(fresh.0.to_bits(), got.result.energy.to_bits());
        assert_eq!(fresh.1, got.result.gradient);
        assert_eq!(got.constraint_rank, 1);
        drop(got);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn constrained_native_state_and_history_are_bitwise_across_thread_counts() {
    use qemicore_opt::{Constraint, Constraints};
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new().with_memory_limit(64 << 20);
                let mol = molecule(true);
                let coords = Coordinates::from_bonds(&ctx, &mol, &[[0, 1], [0, 2]]).unwrap();
                let held = Constraints::new(
                    vec![Constraint::Bond {
                        atoms: [0, 1],
                        target: 2.1,
                    }],
                    &mol,
                )
                .unwrap();
                let got =
                    optimizer::run_constrained(&ctx, &mol, &coords, settings(), &held, surface)
                        .unwrap();
                assert!(got.result.converged);
                let mut bits = vec![
                    got.result.energy.to_bits(),
                    got.result.residual_energy.to_bits(),
                    got.result.max_force.to_bits(),
                    got.result.rms_force.to_bits(),
                    got.coordinate_rank as u64,
                    got.constraint_rank as u64,
                    got.evaluations as u64,
                    got.accepted_corrections as u64,
                    got.initial_constraint_corrections as u64,
                ];
                bits.extend(got.result.gradient.iter().flatten().map(|v| v.to_bits()));
                for atom in &got.result.molecule.atoms {
                    bits.extend(
                        [atom.position.x, atom.position.y, atom.position.z].map(f64::to_bits),
                    );
                }
                for c in &got.result.cycles {
                    bits.extend(
                        [
                            c.energy,
                            c.energy_change,
                            c.max_force,
                            c.rms_force,
                            c.max_displacement,
                            c.rms_displacement,
                            c.trust_radius,
                        ]
                        .map(f64::to_bits),
                    );
                    bits.extend([c.rejected as u64, u64::from(c.hessian_updated)]);
                }
                drop(got);
                assert_eq!(ctx.memory().used(), 0);
                bits
            })
    };
    let reference = run(1);
    assert_eq!(reference, run(2));
    assert_eq!(reference, run(8));
}

#[test]
fn native_water_and_hydrogen_match_cartesian_minima_and_fresh_gradients() {
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    for water in [false, true] {
        let mol = molecule(water);
        let bonds = if water {
            vec![[0, 1], [0, 2], [1, 2]]
        } else {
            vec![[0, 1]]
        };
        let coordinates = Coordinates::from_bonds(&ctx, &mol, &bonds).unwrap();
        let internal = optimizer::run(&ctx, &mol, &coordinates, settings(), surface).unwrap();
        let cartesian = rfo::run(&ctx, &mol, settings(), surface).unwrap();
        assert!(internal.result.converged && cartesian.converged);
        // Predeclared cross-optimizer gates, not tolerances fitted to output.
        assert!((internal.result.energy - cartesian.energy).abs() < 1e-8);
        let a = coordinates.values(&ctx, &internal.result.molecule).unwrap();
        let b = coordinates.values(&ctx, &cartesian.molecule).unwrap();
        for (a, b) in a.iter().zip(&b) {
            assert!((a - b).abs() < 2e-4, "{a} vs {b}");
        }
        let fresh = surface(&ctx, &internal.result.molecule).unwrap();
        assert_eq!(fresh.0.to_bits(), internal.result.energy.to_bits());
        assert_eq!(fresh.1, internal.result.gradient);
        assert!(internal.result.max_force <= settings().max_force);
        drop(internal);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn native_internal_optimization_is_bitwise_across_thread_counts() {
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new().with_memory_limit(64 << 20);
                let mol = molecule(false);
                let coordinates = Coordinates::from_bonds(&ctx, &mol, &[[0, 1]]).unwrap();
                let got = optimizer::run(&ctx, &mol, &coordinates, settings(), surface).unwrap();
                assert!(got.result.converged);
                let mut bits = vec![
                    got.result.energy.to_bits(),
                    got.result.residual_energy.to_bits(),
                    got.evaluations as u64,
                    got.coordinate_rank as u64,
                    got.accepted_corrections as u64,
                    got.result.max_force.to_bits(),
                    got.result.rms_force.to_bits(),
                ];
                bits.extend(got.result.gradient.iter().flatten().map(|v| v.to_bits()));
                for atom in &got.result.molecule.atoms {
                    bits.extend(
                        [atom.position.x, atom.position.y, atom.position.z].map(f64::to_bits),
                    );
                }
                for cycle in &got.result.cycles {
                    bits.extend(
                        [
                            cycle.energy,
                            cycle.energy_change,
                            cycle.max_force,
                            cycle.rms_force,
                            cycle.max_displacement,
                            cycle.rms_displacement,
                            cycle.trust_radius,
                        ]
                        .map(f64::to_bits),
                    );
                    bits.extend([cycle.rejected as u64, u64::from(cycle.hessian_updated)]);
                }
                drop(got);
                assert_eq!(ctx.memory().used(), 0);
                bits
            })
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
}

fn carbon_dioxide(bent: bool) -> Molecule {
    Molecule::new(
        vec![
            Atom::new("O", Point::bohr(if bent { 0.04 } else { 0. }, 0., -2.35)).unwrap(),
            Atom::new("C", Point::bohr(0., 0., 0.)).unwrap(),
            Atom::new("O", Point::bohr(0., if bent { 0.03 } else { 0. }, 2.2)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap()
}

#[test]
fn linear_and_bent_native_carbon_dioxide_match_cartesian_minima() {
    let ctx = Ctx::new().with_memory_limit(64 << 20);
    for bent in [false, true] {
        let mol = carbon_dioxide(bent);
        let coordinates =
            Coordinates::from_bonds_with_linear_bends(&ctx, &mol, &[[0, 1], [1, 2]]).unwrap();
        let internal = optimizer::run(&ctx, &mol, &coordinates, settings(), surface).unwrap();
        let cartesian = rfo::run(&ctx, &mol, settings(), surface).unwrap();
        assert!(internal.result.converged && cartesian.converged);
        assert!((internal.result.energy - cartesian.energy).abs() < 1e-8);
        for atoms in [[0, 1], [1, 2]] {
            let distance = qemicore_opt::Constraint::Bond { atoms, target: 1. };
            assert!(
                (distance.value(&internal.result.molecule) - distance.value(&cartesian.molecule))
                    .abs()
                    < 2e-4
            );
        }
        let fresh = surface(&ctx, &internal.result.molecule).unwrap();
        assert_eq!(fresh.0.to_bits(), internal.result.energy.to_bits());
        assert_eq!(fresh.1, internal.result.gradient);
        assert_eq!(internal.coordinate_rank, 6);
        let dims = internal.frame_dimensions.unwrap();
        assert_eq!(dims.initial_non_rigid, if bent { 3 } else { 4 });
        assert_eq!(dims.initial_non_rigid + dims.initial_rotational_gauge, 6);
        assert_eq!(dims.final_non_rigid + dims.final_rotational_gauge, 6);
        drop(internal);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn framed_native_optimization_is_bitwise_across_thread_counts() {
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new().with_memory_limit(64 << 20);
                let mol = carbon_dioxide(true);
                let coordinates =
                    Coordinates::from_bonds_with_linear_bends(&ctx, &mol, &[[0, 1], [1, 2]])
                        .unwrap();
                let got = optimizer::run(&ctx, &mol, &coordinates, settings(), surface).unwrap();
                assert!(got.result.converged);
                let mut bits = vec![
                    got.result.energy.to_bits(),
                    got.result.residual_energy.to_bits(),
                    got.evaluations as u64,
                    got.coordinate_rank as u64,
                    got.accepted_corrections as u64,
                ];
                bits.extend(got.result.gradient.iter().flatten().map(|v| v.to_bits()));
                for atom in &got.result.molecule.atoms {
                    bits.extend(
                        [atom.position.x, atom.position.y, atom.position.z].map(f64::to_bits),
                    );
                }
                for cycle in &got.result.cycles {
                    bits.extend(
                        [
                            cycle.energy,
                            cycle.energy_change,
                            cycle.max_force,
                            cycle.rms_force,
                            cycle.max_displacement,
                            cycle.rms_displacement,
                            cycle.trust_radius,
                        ]
                        .map(f64::to_bits),
                    );
                    bits.extend([cycle.rejected as u64, u64::from(cycle.hessian_updated)]);
                }
                let dims = got.frame_dimensions.unwrap();
                bits.extend([
                    dims.initial_non_rigid as u64,
                    dims.final_non_rigid as u64,
                    dims.initial_rotational_gauge as u64,
                    dims.final_rotational_gauge as u64,
                ]);
                bits
            })
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
}
