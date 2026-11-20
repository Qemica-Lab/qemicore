use super::*;
use crate::{Constraint, Constraints};
use qemicore_mol::{Atom, Point as Cartesian, topology::Bond};
use std::cell::{Cell, RefCell};

const TORSION: [usize; 4] = [2, 0, 1, 3];
const SPRING: f64 = 0.7;
const COUPLING: f64 = 0.03;
const BARRIER: f64 = 0.002;

pub(super) fn fixture() -> (Molecule, Topology, Vec<f64>) {
    let mol = Molecule::new(
        vec![
            Atom::new("O", Cartesian::bohr(0., 0., -1.4)).unwrap(),
            Atom::new("O", Cartesian::bohr(0., 0., 1.4)).unwrap(),
            Atom::new("H", Cartesian::bohr(1.8, 0., -1.9)).unwrap(),
            Atom::new("H", Cartesian::bohr(0., 1.8, 1.9)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let bonds = [[0, 1], [0, 2], [1, 3]].map(|atoms| Bond { atoms, order: 1 });
    let topology = Topology::new(&mol, &bonds, &[], &[]).unwrap();
    (mol, topology, vec![16., 16., 1., 1.])
}

pub(super) fn settings() -> Settings {
    Settings {
        scan: super::super::Settings {
            points: 9,
            harmonics: 3,
            symmetry: 1,
            tolerance: Energy::hartree(1e-9),
            callback_workspace_bytes: 1 << 20,
        },
        optimization: rfo::Settings {
            max_cycles: 200,
            max_force: 1e-8,
            rms_force: 1e-8,
            max_displacement: 1e-7,
            rms_displacement: 1e-7,
            ..rfo::Settings::default()
        },
        closure_rmsd_tolerance: Length::bohr(1e-5),
    }
}

fn held() -> Constraint {
    Constraint::Dihedral {
        atoms: TORSION,
        target: 0.,
    }
}
fn zero(_: &Ctx, mol: &Molecule) -> (Energy, Vec<[f64; 3]>) {
    (Energy::hartree(0.), vec![[0.; 3]; mol.len()])
}
pub(super) fn scan<F>(ctx: &Ctx, controls: Settings, f: F) -> Result<Scan>
where
    F: Fn(&Ctx, &Molecule) -> Result<(Energy, Vec<[f64; 3]>)>,
{
    let (mol, topology, masses) = fixture();
    run(ctx, &mol, &topology, TORSION, &masses, controls, f)
}
fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a} != {b}, tolerance {tolerance}"
    );
}
fn add_row(gradient: &mut [[f64; 3]], row: &[f64], scale: f64) {
    for (i, atom) in gradient.iter_mut().enumerate() {
        for k in 0..3 {
            atom[k] += scale * row[3 * i + k];
        }
    }
}

// Original coupled bond/torsion surface. Its relaxed bond and energy follow
// by completing the square, independently of the optimizer's equations.
pub(super) fn coupled(mol: &Molecule) -> (Energy, Vec<[f64; 3]>) {
    let (reference, _, _) = fixture();
    let phi = held().value(mol);
    let bond = Constraint::Bond {
        atoms: [0, 1],
        target: 2.8,
    };
    let delta = bond.residual(mol);
    let mut energy = -40.
        + 0.5 * SPRING * delta * delta
        + COUPLING * delta * phi.cos()
        + BARRIER * (1. - phi.cos());
    let mut gradient = vec![[0.; 3]; mol.len()];
    add_row(
        &mut gradient,
        &bond.row(mol),
        SPRING * delta + COUPLING * phi.cos(),
    );
    add_row(
        &mut gradient,
        &held().row(mol),
        (BARRIER - COUPLING * delta) * phi.sin(),
    );
    for coordinate in [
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
    ] {
        let difference = coordinate.value(mol) - coordinate.value(&reference);
        energy += 0.15 * difference * difference;
        add_row(&mut gradient, &coordinate.row(mol), 0.3 * difference);
    }
    (Energy::hartree(energy), gradient)
}

fn exact(phi: f64) -> f64 {
    -40. + BARRIER * (1. - phi.cos()) - COUPLING * COUPLING / (2. * SPRING) * phi.cos().powi(2)
}

#[test]
fn explicit_resolution_scan_retains_policy_and_fresh_projected_force_evidence() {
    let (mol, topology, masses) = fixture();
    let controls = ResolvedSettings {
        relaxation: settings(),
        resolution: resolution::Settings {
            energy_tolerance: Energy::hartree(1e-12),
            force_ratio: 0.5,
            maximum_steps: 8,
        },
    };
    let ctx = Ctx::new().with_memory_limit(workspace_bytes(controls.relaxation).unwrap());
    let result = run_with_resolution(&ctx, &mol, &topology, TORSION, &masses, controls, |_, m| {
        Ok(coupled(m))
    })
    .unwrap()
    .into_accepted()
    .unwrap();
    assert_eq!(result.resolution, Some(controls.resolution));
    for p in result
        .training
        .iter()
        .chain(&result.midpoints)
        .chain([&result.closure])
    {
        let evidence = p.optimization.resolution.unwrap();
        assert_eq!(evidence.settings, controls.resolution);
        assert!(evidence.steps <= controls.resolution.maximum_steps);
        assert!(p.optimization.max_force <= controls.relaxation.optimization.max_force);
        assert!(p.optimization.rms_force <= controls.relaxation.optimization.rms_force);
        assert!(p.optimization.constraint_error.as_radians() <= 1e-10);
        let fresh = coupled(&p.molecule);
        assert_eq!(p.energy, fresh.0);
        assert_eq!(p.gradient, fresh.1);
        close(p.energy.as_hartree(), exact(p.target.as_radians()), 1e-10);
    }
    assert_eq!(ctx.memory().used(), 0);
    let invalid = ResolvedSettings {
        resolution: resolution::Settings {
            maximum_steps: 0,
            ..controls.resolution
        },
        ..controls
    };
    assert!(
        run_with_resolution(
            &ctx,
            &mol,
            &topology,
            TORSION,
            &masses,
            invalid,
            |_, _| panic!("invalid policy")
        )
        .is_err()
    );
    let short = Ctx::new().with_memory_limit(workspace_bytes(controls.relaxation).unwrap() - 1);
    assert!(
        run_with_resolution(
            &short,
            &mol,
            &topology,
            TORSION,
            &masses,
            controls,
            |_, _| panic!("short memory")
        )
        .is_err()
    );
    assert_eq!(short.memory().used(), 0);
}

#[test]
fn coupled_surface_relaxes_to_independent_minima_and_fits_off_grid() {
    let controls = settings();
    let result = scan(&Ctx::new(), controls, |_, mol| Ok(coupled(mol)))
        .unwrap()
        .into_accepted()
        .unwrap();
    let (original, topology, masses) = fixture();
    assert!(result.resolution.is_none());
    close(
        result.reference_energy.as_hartree(),
        exact(held().value(&original)),
        1e-10,
    );
    let mut relaxed = false;
    for p in result
        .training
        .iter()
        .chain(&result.midpoints)
        .chain([&result.closure])
    {
        assert!(p.optimization.resolution.is_none());
        let phi = p.target.as_radians();
        let bond = Constraint::Bond {
            atoms: [0, 1],
            target: 2.8,
        };
        close(
            bond.value(&p.molecule),
            2.8 - COUPLING / SPRING * phi.cos(),
            2e-6,
        );
        close(p.energy.as_hartree(), exact(phi), 1e-10);
        close(
            p.relative_energy.as_hartree(),
            p.energy.as_hartree() - result.reference_energy.as_hartree(),
            1e-14,
        );
        assert!(p.optimization.constraint_error.as_radians() <= 1e-10);
        assert!(p.optimization.max_force <= controls.optimization.max_force);
        assert!(p.optimization.rms_force <= controls.optimization.rms_force);
        assert!(p.optimization.evaluations >= 2);
        assert!(p.energy.as_hartree() <= p.optimization.initial_energy.as_hartree() + 1e-12);
        relaxed |= p.optimization.cycles > 0
            && p.energy.as_hartree() < p.optimization.initial_energy.as_hartree() - 1e-5;
        let (energy, gradient) = coupled(&p.molecule);
        assert_eq!(energy, p.energy);
        assert_eq!(gradient, p.gradient);
    }
    assert!(relaxed);
    assert!(
        result
            .training
            .iter()
            .any(|p| p.gradient.iter().flatten().any(|g| g.abs() > 1e-5))
    );
    for theta in [0.125, 0.345, 2.31, 5.71] {
        let moved = geometry::run(
            &Ctx::new(),
            &original,
            &topology,
            [0, 1],
            &masses,
            Angle::radians(theta),
        )
        .unwrap();
        close(
            result
                .potential
                .evaluate(Angle::radians(theta))
                .unwrap()
                .as_hartree(),
            exact(held().value(&moved.molecule)) - result.reference_energy.as_hartree(),
            1e-9,
        );
    }
    assert!(result.diagnostics.closure_rmsd.as_bohr() < 1e-7);
}

#[test]
fn midpoint_alias_and_symmetry_mismatch_do_not_become_accepted_fits() {
    let energy = |_: &Ctx, mol: &Molecule| {
        let theta = held().value(mol);
        let mut gradient = vec![[0.; 3]; mol.len()];
        add_row(&mut gradient, &held().row(mol), -0.1 * (10. * theta).sin());
        Ok((Energy::hartree(0.01 * (10. * theta).cos()), gradient))
    };
    let result = scan(&Ctx::new(), settings(), energy).unwrap();
    assert!(result.diagnostics.training_error.as_hartree() < 1e-9);
    assert!(result.diagnostics.midpoint_error.as_hartree() > 0.01);
    assert_eq!(result.status, Status::SamplingMismatch);
    assert_eq!(
        result.into_accepted().unwrap_err().code(),
        "TARGET_UNREACHABLE"
    );
    let mut controls = settings();
    controls.scan.symmetry = 3;
    let result = scan(&Ctx::new(), controls, |_, mol| Ok(coupled(mol))).unwrap();
    assert_eq!(result.status, Status::SamplingMismatch);
}

#[test]
fn independent_geometry_closure_detects_equal_energy_different_structure() {
    let calls = Cell::new(0);
    let controls = settings();
    let result = scan(&Ctx::new(), controls, |_, mol| {
        let closure = calls.get() >= 4 * controls.scan.points;
        calls.set(calls.get() + 1);
        if !closure {
            return Ok(zero(&Ctx::new(), mol));
        }
        let bond = Constraint::Bond {
            atoms: [0, 1],
            target: 2.9,
        };
        let delta = bond.residual(mol);
        let mut gradient = vec![[0.; 3]; mol.len()];
        add_row(&mut gradient, &bond.row(mol), SPRING * delta);
        Ok((Energy::hartree(0.5 * SPRING * delta * delta), gradient))
    })
    .unwrap();
    assert!(
        result.diagnostics.closure_energy_error.as_hartree() < controls.scan.tolerance.as_hartree()
    );
    assert!(result.diagnostics.closure_rmsd.as_bohr() > 1e-3);
    assert_eq!(result.status, Status::SamplingMismatch);
}

#[test]
fn fresh_audits_refuse_changed_energy_and_free_force_and_cycle_exhaustion() {
    for changed_energy in [true, false] {
        let calls = Cell::new(0);
        let ctx = Ctx::new();
        let error = scan(&ctx, settings(), |_, mol| {
            calls.set(calls.get() + 1);
            let (mut energy, mut gradient) = zero(&ctx, mol);
            if calls.get() == 2 {
                if changed_energy {
                    energy = Energy::hartree(0.1);
                } else {
                    add_row(
                        &mut gradient,
                        &Constraint::Bond {
                            atoms: [0, 1],
                            target: 1.,
                        }
                        .row(mol),
                        1.,
                    );
                }
            }
            Ok((energy, gradient))
        })
        .unwrap_err();
        assert_eq!(error.code(), "TARGET_UNREACHABLE");
        assert_eq!(ctx.memory().used(), 0);
    }
    let mut controls = settings();
    controls.optimization.max_cycles = 1;
    assert_eq!(
        scan(&Ctx::new(), controls, |_, mol| Ok(coupled(mol)))
            .unwrap_err()
            .code(),
        "OPT_NO_CONV"
    );
}

#[test]
fn malformed_controls_torsions_callbacks_and_cancellation_refuse_partial_output() {
    let calls = Cell::new(0);
    let energy = |ctx: &Ctx, mol: &Molecule| {
        calls.set(calls.get() + 1);
        Ok(zero(ctx, mol))
    };
    for value in [0., -1., f64::NAN, f64::INFINITY] {
        let mut controls = settings();
        controls.closure_rmsd_tolerance = Length::bohr(value);
        assert!(scan(&Ctx::new(), controls, energy).is_err());
    }
    for cycles in [0, 10001] {
        let mut controls = settings();
        controls.optimization.max_cycles = cycles;
        assert!(scan(&Ctx::new(), controls, energy).is_err());
    }
    for quota in [0, u64::MAX, u64::MAX - (8 << 20)] {
        let mut controls = settings();
        controls.scan.callback_workspace_bytes = quota;
        assert!(scan(&Ctx::new(), controls, energy).is_err());
    }
    let (mol, topology, masses) = fixture();
    for torsion in [[0, 0, 1, 3], [2, 0, 1, 4], [0, 2, 1, 3]] {
        assert!(
            run(
                &Ctx::new(),
                &mol,
                &topology,
                torsion,
                &masses,
                settings(),
                energy
            )
            .is_err()
        );
    }
    assert_eq!(calls.get(), 0);
    for value in [f64::NAN, f64::INFINITY] {
        assert_eq!(
            scan(&Ctx::new(), settings(), |_, mol| Ok((
                Energy::hartree(value),
                vec![[0.; 3]; mol.len()]
            )))
            .unwrap_err()
            .code(),
            "NUMERIC"
        );
    }
    assert_eq!(
        scan(&Ctx::new(), settings(), |_, _| Ok((
            Energy::hartree(0.),
            vec![]
        )))
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    assert_eq!(
        scan(&Ctx::new(), settings(), |_, _| Err(invalid(
            "callback failure"
        )))
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    let ctx = Ctx::new();
    assert_eq!(
        scan(&ctx, settings(), |child, mol| {
            calls.set(calls.get() + 1);
            if calls.get() == 2 * (2 * settings().scan.points + 1) {
                child.cancel_token().cancel();
            }
            Ok(zero(child, mol))
        })
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(calls.get(), 38);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        scan(&ctx, settings(), |_, _| panic!("pre-cancelled callback"))
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn exact_short_occupied_and_capped_memory_and_retained_callback_ownership() {
    let controls = settings();
    let bytes = workspace_bytes(controls).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let calls = Cell::new(0);
    let energy = |child: &Ctx, mol: &Molecule| {
        calls.set(calls.get() + 1);
        let _allocation = child.reserve_memory(controls.scan.callback_workspace_bytes)?;
        Ok(zero(child, mol))
    };
    scan(&ctx, controls, energy)
        .unwrap()
        .into_accepted()
        .unwrap();
    assert_eq!(ctx.memory().used(), 0);
    calls.set(0);
    let held = ctx.reserve_memory(1).unwrap();
    assert!(scan(&ctx, controls, energy).is_err());
    assert_eq!(ctx.memory().used(), 1);
    drop(held);
    assert!(scan(&Ctx::new().with_memory_limit(bytes - 1), controls, energy).is_err());
    assert_eq!(calls.get(), 0);
    assert!(
        scan(&ctx, controls, |child, mol| {
            let _too_big = child.reserve_memory(controls.scan.callback_workspace_bytes + 1)?;
            Ok(zero(child, mol))
        })
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    let retained = RefCell::new(None);
    assert!(
        scan(&ctx, controls, |child, mol| {
            *retained.borrow_mut() = Some(child.clone());
            Ok(zero(child, mol))
        })
        .is_err()
    );
    assert_eq!(ctx.memory().used(), bytes);
    retained.borrow_mut().take();
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn maximum_grids_harmonics_cycles_atoms_and_worker_identity() {
    let mut controls = settings();
    controls.scan.points = super::super::MAX_POINTS;
    controls.scan.harmonics = 64;
    controls.optimization.max_cycles = internal::optimizer::MAX_CYCLES;
    let result = scan(
        &Ctx::new().with_memory_limit(workspace_bytes(controls).unwrap()),
        controls,
        |ctx, mol| Ok(zero(ctx, mol)),
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    assert_eq!(result.training.len(), 513);
    assert_eq!(result.midpoints.len(), 513);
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
    controls = settings();
    controls.scan.points = 5;
    controls.scan.harmonics = 0;
    run(
        &Ctx::new().with_memory_limit(workspace_bytes(controls).unwrap()),
        &mol,
        &topology,
        [14, 15, 16, 17],
        &[1.; 32],
        controls,
        |ctx, mol| Ok(zero(ctx, mol)),
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    let once = || {
        format!(
            "{:?}",
            scan(&Ctx::new(), controls, |ctx, mol| Ok(zero(ctx, mol))).unwrap()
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

#[test]
fn seeds_are_independent_and_dihedral_branch_cut_is_canonical() {
    let (mol, topology, masses) = fixture();
    // A seed at the signed-pi boundary is valid even when atan2 returns -pi.
    let rotated = geometry::run(
        &Ctx::new(),
        &mol,
        &topology,
        [0, 1],
        &masses,
        Angle::radians(std::f64::consts::FRAC_PI_2),
    )
    .unwrap()
    .molecule;
    let mut controls = settings();
    controls.scan.points = 5;
    controls.scan.harmonics = 0;
    let calls = Cell::new(0);
    let result = run(
        &Ctx::new(),
        &rotated,
        &topology,
        TORSION,
        &masses,
        controls,
        |ctx, moved| {
            calls.set(calls.get() + 1);
            Ok(zero(ctx, moved))
        },
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    assert_eq!(calls.get(), 22);
    for point in result
        .training
        .iter()
        .chain(&result.midpoints)
        .chain([&result.closure])
    {
        let seed = geometry::run(
            &Ctx::new(),
            &rotated,
            &topology,
            [0, 1],
            &masses,
            point.displacement,
        )
        .unwrap()
        .molecule;
        assert_eq!(format!("{seed:?}"), format!("{:?}", point.molecule));
        assert_eq!(point.optimization.cycles, 0);
        assert!(point.target.as_radians() > -std::f64::consts::PI);
        let constraint = Constraints::new(
            vec![Constraint::Dihedral {
                atoms: TORSION,
                target: point.target.as_radians(),
            }],
            &point.molecule,
        )
        .unwrap();
        assert!(constraint.residuals(&point.molecule)[0].abs() < 1e-10);
    }
}
