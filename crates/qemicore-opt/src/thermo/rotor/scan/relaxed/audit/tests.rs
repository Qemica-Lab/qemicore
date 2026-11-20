// These assertions deliberately verify exact reuse/recomputation, not accuracy.
#![allow(clippy::float_cmp)]

use super::super::tests as fixture;
use super::*;
use crate::{
    Constraint,
    internal::{Coordinates, Primitive, second_order},
    project::RigidModes,
};
use std::cell::{Cell, RefCell};

mod joint;
mod model;

fn settings() -> Settings {
    Settings {
        path: path::Settings {
            stationarity_tolerance: 2e-8,
            curvature_floor: 1e-7,
            relative_curvature_floor: 1e-9,
            hessian_tolerance: 1e-6,
        },
        energy_tolerance: Energy::hartree(1e-10),
        gradient_tolerance: 1e-10,
        closure_inertia_tolerance: 1e-5,
        callback_workspace_bytes: 12 << 20,
    }
}
fn scan() -> Scan {
    fixture::scan(&Ctx::new(), fixture::settings(), |_, m| {
        Ok(fixture::coupled(m))
    })
    .unwrap()
}

// Analytic Hessian of the same original coupled bond/torsion surface used by
// the native relaxed-scan tests. No numerical differences or external engine.
fn derivatives(ctx: &Ctx, mol: &Molecule) -> Result<Derivatives> {
    let primitives = vec![
        Primitive::Bond([0, 1]),
        Primitive::Bond([0, 2]),
        Primitive::Bond([1, 3]),
        Primitive::Angle([1, 0, 2]),
        Primitive::Angle([0, 1, 3]),
        Primitive::Dihedral([2, 0, 1, 3]),
    ];
    let constraints = [
        Constraint::Bond {
            atoms: [0, 1],
            target: 2.8,
        },
        Constraint::Bond {
            atoms: [0, 2],
            target: 1.,
        },
        Constraint::Bond {
            atoms: [1, 3],
            target: 1.,
        },
        Constraint::Angle {
            atoms: [1, 0, 2],
            target: 1.,
        },
        Constraint::Angle {
            atoms: [0, 1, 3],
            target: 1.,
        },
        Constraint::Dihedral {
            atoms: [2, 0, 1, 3],
            target: 0.,
        },
    ];
    let (reference, _, _) = fixture::fixture();
    let phi = constraints[5].value(mol);
    let delta = constraints[0].residual(mol);
    let mut g = vec![0.; 6];
    g[0] = 0.7 * delta + 0.03 * phi.cos();
    g[5] = (0.002 - 0.03 * delta) * phi.sin();
    let mut h = Matrix::identity(6);
    h.set(0, 0, 0.7);
    for i in 1..5 {
        g[i] = 0.3 * (constraints[i].value(mol) - constraints[i].value(&reference));
        h.set(i, i, 0.3);
    }
    h.set(0, 5, -0.03 * phi.sin());
    h.set(5, 0, h.get(0, 5));
    h.set(5, 5, (0.002 - 0.03 * delta) * phi.cos());
    let coordinates = Coordinates::new(ctx, mol, primitives)?;
    let result = second_order::to_cartesian(ctx, &coordinates, mol, &g, &h)?;
    let (energy, gradient) = fixture::coupled(mol);
    for (a, b) in result.gradient.iter().zip(gradient.iter().flatten()) {
        assert!((a - b).abs() < 1e-12);
    }
    Ok(Derivatives {
        energy,
        gradient,
        hessian: result.hessian.clone(),
    })
}

#[test]
fn complete_relaxed_surface_matches_independent_local_analyses_and_ignores_flags() {
    let mut source = scan();
    let (_, _, masses) = fixture::fixture();
    source.status = Status::SamplingMismatch;
    source.potential = flat(5).potential;
    source.diagnostics.training_error = Energy::hartree(f64::NAN);
    source.training[0].optimization.max_force = f64::NAN;
    let ctx = Ctx::new().with_memory_limit(workspace_bytes(settings()).unwrap());
    let calls = Cell::new(0);
    let result = run(&ctx, &source, &masses, settings(), |child, m| {
        calls.set(calls.get() + 1);
        derivatives(child, m)
    })
    .unwrap()
    .into_accepted()
    .unwrap();
    assert_eq!(calls.get(), 19);
    assert_eq!(ctx.memory().used(), 0);
    let mut inertias = Vec::new();
    for (got, original) in result
        .training
        .iter()
        .chain(&result.midpoints)
        .chain([&result.closure])
        .zip(
            source
                .training
                .iter()
                .chain(&source.midpoints)
                .chain([&source.closure]),
        )
    {
        let fresh = derivatives(&ctx, &original.molecule).unwrap();
        let direct = path::run(
            &ctx,
            &original.molecule,
            source.torsion,
            &masses,
            &fresh.gradient,
            &fresh.hessian,
            settings().path,
        )
        .unwrap();
        assert_eq!(format!("{:?}", got.analysis), format!("{direct:?}"));
        assert_eq!(got.energy_difference.as_hartree(), 0.);
        assert_eq!(got.gradient_difference, 0.);
        inertias.push(got.analysis.metric.as_ref().unwrap().inertia_au);
    }
    let range = result.diagnostics.inertia.unwrap();
    assert_eq!(range.reference, inertias[0]);
    assert_eq!(
        range.minimum,
        inertias.iter().copied().fold(f64::INFINITY, f64::min)
    );
    assert_eq!(range.maximum, inertias.iter().copied().fold(0., f64::max));
    assert!(range.relative_span > 1e-3);
    assert!(result.diagnostics.closure_inertia_error.unwrap() < 1e-8);
}

// These intentionally supplied local quadratic Hessians test classification,
// not a globally differentiable flat electronic surface.
fn flat(points: usize) -> Scan {
    let mut controls = fixture::settings();
    controls.scan.points = points;
    controls.scan.harmonics = 0;
    fixture::scan(&Ctx::new(), controls, |_, m| {
        Ok((Energy::hartree(0.), vec![[0.; 3]; m.len()]))
    })
    .unwrap()
}
fn quadratic(ctx: &Ctx, mol: &Molecule) -> Result<Derivatives> {
    ctx.check_cancelled()?;
    Ok(Derivatives {
        energy: Energy::hartree(0.),
        gradient: vec![[0.; 3]; mol.len()],
        hessian: RigidModes::of(mol).projector(),
    })
}

#[test]
fn negative_and_unresolved_points_are_retained_without_short_circuit_or_full_metric() {
    let source = flat(5);
    let (_, _, masses) = fixture::fixture();
    let calls = Cell::new(0);
    let result = run(&Ctx::new(), &source, &masses, settings(), |ctx, m| {
        let i = calls.get();
        calls.set(i + 1);
        let mut fresh = quadratic(ctx, m)?;
        if i == 1 || i == 6 {
            let factor = if i == 1 { -1. } else { 0. };
            for row in 0..fresh.hessian.rows() {
                for col in 0..fresh.hessian.cols() {
                    fresh
                        .hessian
                        .set(row, col, factor * fresh.hessian.get(row, col));
                }
            }
        }
        Ok(fresh)
    })
    .unwrap();
    assert_eq!(calls.get(), 11);
    assert_eq!(result.status, Status::SamplingMismatch);
    assert_eq!(result.diagnostics.negative_points, 1);
    assert_eq!(result.diagnostics.unresolved_points, 1);
    assert!(result.diagnostics.inertia.is_none());
    assert!(result.diagnostics.closure_inertia_error.is_some());
    assert!(result.into_accepted().is_err());
}

#[test]
fn source_grid_identity_targets_and_energy_tampering_fail_before_callbacks() {
    let source = flat(5);
    let (_, _, masses) = fixture::fixture();
    let ctx = Ctx::new();
    for case in 0..11 {
        let mut bad = source.clone();
        match case {
            0 => {
                bad.midpoints.pop();
            }
            1 => bad.training[1].molecule.atoms[0].z = 6,
            2 => bad.closure.target = Angle::radians(0.),
            3 => bad.training.swap(1, 2),
            4 => bad.reference_energy = Energy::hartree(1.),
            5 => bad.training[1].relative_energy = Energy::hartree(f64::NAN),
            6 => bad.midpoints[0].gradient[0][0] = f64::NAN,
            7 => bad.torsion[0] = 99,
            8 => bad.training[1] = bad.training[0].clone(),
            9 => bad.closure.displacement = Angle::radians(f64::INFINITY),
            _ => bad.closure.molecule.atoms[2].position = bad.closure.molecule.atoms[0].position,
        }
        assert!(
            run(&ctx, &bad, &masses, settings(), |_, _| panic!(
                "invalid source reached callback {case}"
            ))
            .is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn fresh_derivative_failures_and_last_callback_cancellation_return_no_partial_audit() {
    let source = flat(5);
    let (_, _, masses) = fixture::fixture();
    for case in 0..6 {
        let ctx = Ctx::new();
        let calls = Cell::new(0);
        let result = run(&ctx, &source, &masses, settings(), |child, m| {
            let i = calls.get();
            calls.set(i + 1);
            let mut f = quadratic(child, m)?;
            if i == 10 {
                match case {
                    0 => f.energy = Energy::hartree(1.),
                    1 => f.gradient[0][0] = 1.,
                    2 => f.hessian.set(0, 1, f64::NAN),
                    3 => {
                        f.gradient.pop();
                    }
                    4 => child.cancel_token().cancel(),
                    _ => return Err(invalid("deliberate callback failure")),
                }
            }
            Ok(f)
        });
        assert!(result.is_err());
        assert_eq!(calls.get(), 11);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn whole_peak_quota_and_retained_callback_contexts_are_parent_funded() {
    let source = flat(5);
    let (_, _, masses) = fixture::fixture();
    let settings = settings();
    let bytes = workspace_bytes(settings).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    run(&ctx, &source, &masses, settings, |child, m| {
        let _funded = child.reserve_memory(settings.callback_workspace_bytes)?;
        quadratic(child, m)
    })
    .unwrap();
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert!(run(&ctx, &source, &masses, settings, quadratic).is_err());
    drop(held);
    assert!(
        run(
            &Ctx::new().with_memory_limit(bytes - 1),
            &source,
            &masses,
            settings,
            quadratic
        )
        .is_err()
    );
    assert!(
        run(&ctx, &source, &masses, settings, |child, m| {
            let _too_big = child.reserve_memory(settings.callback_workspace_bytes + 1)?;
            quadratic(child, m)
        })
        .is_err()
    );
    let retained = RefCell::new(None);
    assert!(
        run(&ctx, &source, &masses, settings, |child, m| {
            *retained.borrow_mut() = Some(child.clone());
            quadratic(child, m)
        })
        .is_err()
    );
    assert_eq!(ctx.memory().used(), bytes);
    retained.borrow_mut().take();
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert!(run(&ctx, &source, &masses, settings, |_, _| panic!("cancelled")).is_err());
}

#[test]
fn fresh_fit_and_metric_closure_are_not_adopted_from_source_flags() {
    let source = flat(5);
    let (_, _, masses) = fixture::fixture();
    let mut controls = settings();
    controls.energy_tolerance = Energy::hartree(0.1);
    let calls = Cell::new(0);
    let result = run(&Ctx::new(), &source, &masses, controls, |ctx, m| {
        let i = calls.get();
        calls.set(i + 1);
        let mut f = quadratic(ctx, m)?;
        // Common energy shift must be retained in the fresh reference; a
        // midpoint-only discrepancy must be checked against the fresh fit.
        f.energy = Energy::hartree(if i == 6 { 0.02 } else { 0.01 });
        Ok(f)
    })
    .unwrap();
    assert_eq!(result.reference_energy.as_hartree(), 0.01);
    assert!(result.diagnostics.sampling.midpoint_error.as_hartree() > 0.009);
    assert_eq!(result.status, Status::SamplingMismatch);
    assert!(result.diagnostics.inertia.is_some());

    let mut changed_geometry = source.clone();
    for atom in &mut changed_geometry.closure.molecule.atoms {
        atom.position.x *= 1.01;
        atom.position.y *= 1.01;
        atom.position.z *= 1.01;
    }
    let result = run(
        &Ctx::new(),
        &changed_geometry,
        &masses,
        settings(),
        quadratic,
    )
    .unwrap();
    assert!(
        result.diagnostics.sampling.closure_rmsd.as_bohr()
            > source.settings.closure_rmsd_tolerance.as_bohr()
    );
    assert_eq!(result.status, Status::SamplingMismatch);

    let calls = Cell::new(0);
    let result = run(&Ctx::new(), &source, &masses, settings(), |ctx, m| {
        let i = calls.get();
        calls.set(i + 1);
        let mut f = quadratic(ctx, m)?;
        if i == 10 {
            // Positive, rigid-invariant anisotropic curvature at the identical
            // closure geometry changes the local response, not E or g.
            let row = Constraint::Bond {
                atoms: [0, 2],
                target: 1.,
            }
            .row(m);
            for a in 0..row.len() {
                for b in 0..row.len() {
                    f.hessian
                        .set(a, b, f.hessian.get(a, b) + 10. * row[a] * row[b]);
                }
            }
        }
        Ok(f)
    })
    .unwrap();
    assert!(
        result.diagnostics.closure_inertia_error.unwrap() > settings().closure_inertia_tolerance
    );
    assert_eq!(result.status, Status::SamplingMismatch);
    assert!(result.diagnostics.inertia.is_some());
}

#[test]
fn invalid_controls_and_maximum_grid_are_bounded() {
    let source = flat(5);
    let (_, _, masses) = fixture::fixture();
    for case in 0..6 {
        let mut controls = settings();
        match case {
            0 => controls.path.curvature_floor = 0.,
            1 => controls.gradient_tolerance = f64::NAN,
            2 => controls.energy_tolerance = Energy::hartree(0.),
            3 => controls.closure_inertia_tolerance = 2.,
            4 => controls.callback_workspace_bytes = 0,
            _ => controls.callback_workspace_bytes = u64::MAX,
        }
        assert!(
            run(&Ctx::new(), &source, &masses, controls, |_, _| panic!(
                "invalid controls"
            ))
            .is_err()
        );
    }
    let mut source = flat(513);
    source.settings.scan.harmonics = 64;
    let ctx = Ctx::new().with_memory_limit(workspace_bytes(settings()).unwrap());
    let result = run(&ctx, &source, &masses, settings(), quadratic)
        .unwrap()
        .into_accepted()
        .unwrap();
    assert_eq!(result.training.len() + result.midpoints.len() + 1, 1027);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn maximum_atoms_and_independent_workers_preserve_complete_audit() {
    use qemicore_mol::{
        Atom, Point as Cartesian,
        topology::{Bond, Topology},
    };
    let atoms = (0..32)
        .map(|i| {
            let theta = f64::from(i) * 1.7;
            Atom::new(
                "H",
                Cartesian::bohr(theta.cos(), theta.sin(), 0.7 * f64::from(i)),
            )
            .unwrap()
        })
        .collect();
    let mol = Molecule::new(atoms, 0, 1).unwrap();
    let bonds: Vec<_> = (0..31)
        .map(|i| Bond {
            atoms: [i, i + 1],
            order: 1,
        })
        .collect();
    let topology = Topology::new(&mol, &bonds, &[], &[]).unwrap();
    let mut controls = fixture::settings();
    controls.scan.points = 5;
    controls.scan.harmonics = 0;
    let source = super::super::run(
        &Ctx::new(),
        &mol,
        &topology,
        [14, 15, 16, 17],
        &[1.; 32],
        controls,
        |_, m| Ok((Energy::hartree(0.), vec![[0.; 3]; m.len()])),
    )
    .unwrap();
    let ctx = Ctx::new().with_memory_limit(workspace_bytes(settings()).unwrap());
    let result = run(&ctx, &source, &[1.; 32], settings(), quadratic)
        .unwrap()
        .into_accepted()
        .unwrap();
    assert!(
        result
            .training
            .iter()
            .chain(&result.midpoints)
            .chain([&result.closure])
            .all(|p| p.analysis.curvatures.len() == 89)
    );
    assert_eq!(ctx.memory().used(), 0);
    let source = flat(5);
    let (_, _, masses) = fixture::fixture();
    let once = || {
        format!(
            "{:?}",
            run(&Ctx::new(), &source, &masses, settings(), quadratic).unwrap()
        )
    };
    let expected = once();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(once)).collect();
            for handle in handles {
                assert_eq!(handle.join().unwrap(), expected);
            }
        });
    }
}
