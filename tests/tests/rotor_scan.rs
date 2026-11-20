//! Native electronic-surface composition, not a calibrated physical rotor model.
use qemicore_common::{
    Result,
    ctx::Ctx,
    units::{Angle, Energy},
};
use qemicore_mol::{
    Atom, Molecule, Point,
    topology::{Bond, Topology},
};
use qemicore_opt::thermo::rotor::{geometry, scan};
use std::cell::Cell;

fn peroxide() -> (Molecule, Topology, [f64; 4]) {
    // Original approximate HOOH geometry, not an imported experimental fixture.
    let molecule = Molecule::new(
        vec![
            Atom::new("O", Point::bohr(0., 0., -1.4)).unwrap(),
            Atom::new("O", Point::bohr(0., 0., 1.4)).unwrap(),
            Atom::new("H", Point::bohr(1.8, 0., -1.9)).unwrap(),
            Atom::new("H", Point::bohr(0., 1.8, 1.9)).unwrap(),
        ],
        0,
        1,
    )
    .unwrap();
    let bonds = [[0, 1], [0, 2], [1, 3]].map(|atoms| Bond { atoms, order: 1 });
    let topology = Topology::new(&molecule, &bonds, &[], &[]).unwrap();
    (molecule, topology, [16., 16., 1., 1.])
}

fn native_energy(ctx: &Ctx, mol: &Molecule) -> Result<Energy> {
    let basis = qemicore_basis::BasisSet::build("STO-3G", mol)?;
    let engine = qemicore_ints::MdEngine::new();
    let settings = qemicore_scf::ScfSettings {
        convergence: 1e-11,
        max_iterations: 200,
        ..Default::default()
    };
    let result = qemicore_scf::rhf::run(ctx, mol, &basis, &engine, settings)?;
    Ok(Energy::hartree(result.energy_total))
}

#[test]
fn native_rhf_variable_model_matches_fresh_off_grid_geometry_and_energy() {
    use qemicore_opt::thermo::rotor::{scan::model, variable};
    let (molecule, topology, masses) = peroxide();
    let scan = scan::Settings {
        points: 25,
        harmonics: 8,
        symmetry: 1,
        tolerance: Energy::hartree(1e-4),
        callback_workspace_bytes: 32 << 20,
    };
    let settings = model::Settings {
        harmonics: 8,
        relative_tolerance: 1e-5,
    };
    let ctx = Ctx::new().with_memory_limit(model::workspace_bytes(scan, settings).unwrap());
    let calls = Cell::new(0);
    let construction = model::run(
        &ctx,
        &molecule,
        &topology,
        [0, 1],
        &masses,
        scan,
        settings,
        |child, moved| {
            calls.set(calls.get() + 1);
            native_energy(child, moved)
        },
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    assert_eq!(calls.get(), 51);
    let fitted = construction.model.unwrap();
    let reference = native_energy(&ctx, &molecule).unwrap().as_hartree();
    assert!((fitted.reference_energy.as_hartree() - reference).abs() < 1e-10);
    assert!(construction.source.diagnostics.relative_inertia_span > 1e-4);
    for theta in [0.173, 1.347, 3.731, 5.279] {
        let angle = Angle::radians(theta);
        let direct = geometry::run(&ctx, &molecule, &topology, [0, 1], &masses, angle).unwrap();
        let inertia = fitted.evaluate_inertia(angle).unwrap();
        assert!(
            (inertia - direct.inertia_au).abs() / fitted.diagnostics.reference_inertia_au
                <= settings.relative_tolerance
        );
        let energy = native_energy(&ctx, &direct.molecule).unwrap().as_hartree() - reference;
        assert!(
            (energy - fitted.potential.evaluate(angle).unwrap().as_hartree()).abs()
                <= scan.tolerance.as_hartree()
        );
    }
    let quantized = variable::run(
        &ctx,
        fitted.inertia(),
        fitted.potential.fourier(),
        variable::Settings {
            cutoff: 24,
            symmetry: fitted.symmetry,
            points: 257,
            energy_tolerance: Energy::hartree(1e-8),
            overlap_tolerance: 1e-10,
        },
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    let thermal = quantized.spectrum.thermal(&ctx, 300.).unwrap();
    assert!(thermal.energy.is_finite());
    assert!(thermal.heat_capacity > 0.);
    assert_eq!(ctx.memory().used(), 0);
}

fn joint_rhf_settings() -> (scan::Settings, scan::model::refinement::Settings<'static>) {
    use qemicore_opt::thermo::rotor::{refinement, scan::model, variable};
    let source = scan::Settings {
        points: 25,
        harmonics: 8,
        symmetry: 1,
        tolerance: Energy::hartree(1e-4),
        callback_workspace_bytes: 32 << 20,
    };
    let settings = model::refinement::Settings {
        grids: &[25, 33, 41],
        inertia: model::Settings {
            harmonics: 8,
            relative_tolerance: 1e-5,
        },
        spectral: variable::refinement::Settings {
            quantization: variable::Settings {
                cutoff: 24,
                symmetry: 1,
                points: 257,
                energy_tolerance: Energy::hartree(1e-8),
                overlap_tolerance: 1e-10,
            },
            cutoffs: &[24, 32, 48],
            temperatures: &[100., 300.],
            tolerances: refinement::Tolerances {
                energy: 1e-6,
                entropy: 1e-8,
                heat_capacity: 1e-8,
                log_partition: 1e-3,
                tail_ratio: 1e-8,
            },
        },
        potential_tolerance: Energy::hartree(1e-5),
        inertia_tolerance: 1e-5,
    };
    (source, settings)
}

#[test]
fn native_rhf_joint_grid_and_spectrum_refinement_matches_independent_final_models() {
    use qemicore_opt::thermo::rotor::{scan::model, variable};
    let (molecule, topology, masses) = peroxide();
    let (source, settings) = joint_rhf_settings();
    let ctx =
        Ctx::new().with_memory_limit(model::refinement::workspace_bytes(source, settings).unwrap());
    let calls = Cell::new(0);
    let result = model::refinement::run(
        &ctx,
        &molecule,
        &topology,
        [0, 1],
        &masses,
        source,
        settings,
        |child, moved| {
            calls.set(calls.get() + 1);
            native_energy(child, moved)
        },
    )
    .unwrap();
    assert_eq!(
        result.status,
        model::refinement::Status::ObservedConvergence,
        "{:?}",
        result.history
    );
    assert_eq!(calls.get(), 201);
    assert_eq!(
        result
            .history
            .iter()
            .map(|s| s.stable_intervals)
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
    let independent = model::run(
        &ctx,
        &molecule,
        &topology,
        [0, 1],
        &masses,
        scan::Settings {
            points: 41,
            ..source
        },
        settings.inertia,
        native_energy,
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    assert_eq!(
        format!("{independent:?}"),
        format!("{:?}", result.construction)
    );
    let fitted = independent.model.unwrap();
    let direct = variable::refinement::run(
        &ctx,
        fitted.inertia(),
        fitted.potential.fourier(),
        settings.spectral,
    )
    .unwrap()
    .into_converged()
    .unwrap();
    let final_result = result.history.last().unwrap().spectral.as_ref().unwrap();
    assert_eq!(format!("{direct:?}"), format!("{final_result:?}"));
    let larger = variable::run(
        &ctx,
        fitted.inertia(),
        fitted.potential.fourier(),
        variable::Settings {
            cutoff: 64,
            ..settings.spectral.quantization
        },
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    for (&temperature, actual) in settings
        .spectral
        .temperatures
        .iter()
        .zip(&final_result.thermal)
    {
        let reference = larger.spectrum.thermal(&ctx, temperature).unwrap();
        assert!((actual.energy - reference.energy).abs() < settings.spectral.tolerances.energy);
        assert!(
            (actual.log_partition - reference.log_partition).abs()
                < settings.spectral.tolerances.log_partition
        );
        assert!((actual.entropy - reference.entropy).abs() < settings.spectral.tolerances.entropy);
        assert!(
            (actual.heat_capacity - reference.heat_capacity).abs()
                < settings.spectral.tolerances.heat_capacity
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_rhf_scan_matches_independent_rebuilt_energies_and_off_grid_values() {
    let (molecule, topology, masses) = peroxide();
    let settings = scan::Settings {
        points: 17,
        harmonics: 6,
        symmetry: 1,
        tolerance: Energy::hartree(1e-4),
        callback_workspace_bytes: 32 << 20,
    };
    let ctx = Ctx::new().with_memory_limit(scan::workspace_bytes(settings).unwrap());
    let calls = Cell::new(0);
    let result = scan::run(
        &ctx,
        &molecule,
        &topology,
        [0, 1],
        &masses,
        settings,
        |child, moved| {
            calls.set(calls.get() + 1);
            native_energy(child, moved)
        },
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    assert_eq!(calls.get(), 35);
    assert_eq!(ctx.memory().used(), 0);
    assert!(result.diagnostics.closure_error.as_hartree() < 1e-8);
    let range = result
        .training
        .iter()
        .map(|s| s.relative_energy.as_hartree())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), e| {
            (lo.min(e), hi.max(e))
        });
    assert!(range.1 - range.0 > 1e-5);
    let reference = native_energy(&ctx, &molecule).unwrap().as_hartree();
    assert!((reference - result.reference_energy.as_hartree()).abs() < 1e-10);
    for sample in [&result.training[3], &result.midpoints[5]] {
        let moved =
            geometry::run(&ctx, &molecule, &topology, [0, 1], &masses, sample.angle).unwrap();
        let energy = native_energy(&ctx, &moved.molecule).unwrap().as_hartree() - reference;
        assert!((energy - sample.relative_energy.as_hartree()).abs() < 1e-10);
    }
    let theta = Angle::radians(0.345);
    let moved = geometry::run(&ctx, &molecule, &topology, [0, 1], &masses, theta).unwrap();
    let observed = native_energy(&ctx, &moved.molecule).unwrap().as_hartree() - reference;
    let predicted = result.potential.evaluate(theta).unwrap().as_hartree();
    assert!((observed - predicted).abs() < settings.tolerance.as_hartree());
    assert_eq!(ctx.memory().used(), 0);
}

fn native_energy_gradient(ctx: &Ctx, mol: &Molecule) -> Result<(Energy, Vec<[f64; 3]>)> {
    native_energy_gradient_at(ctx, mol, 1e-11)
}

fn native_energy_gradient_at(
    ctx: &Ctx,
    mol: &Molecule,
    convergence: f64,
) -> Result<(Energy, Vec<[f64; 3]>)> {
    let basis = qemicore_basis::BasisSet::build("STO-3G", mol)?;
    let engine = qemicore_ints::MdEngine::new();
    let settings = qemicore_scf::ScfSettings {
        convergence,
        max_iterations: 200,
        ..Default::default()
    };
    let reference = qemicore_scf::rhf::run(ctx, mol, &basis, &engine, settings)?;
    let gradient = qemicore_scf::grad::analytic::gradient(ctx, mol, &basis, &reference)?;
    Ok((Energy::hartree(reference.energy_total), gradient))
}

#[test]
fn native_rhf_relaxed_scan_holds_torsions_and_rebuilds_final_energies_and_forces() {
    let (molecule, topology, masses) = peroxide();
    let torsion = [2, 0, 1, 3];
    let controls = scan::relaxed::Settings {
        scan: scan::Settings {
            points: 9,
            harmonics: 3,
            symmetry: 1,
            tolerance: Energy::hartree(1e-3),
            callback_workspace_bytes: 64 << 20,
        },
        optimization: qemicore_opt::Settings {
            max_cycles: 100,
            max_force: 1e-5,
            rms_force: 1e-5,
            max_displacement: 1e-4,
            rms_displacement: 1e-4,
            ..Default::default()
        },
        closure_rmsd_tolerance: qemicore_common::units::Length::bohr(1e-4),
    };
    let ctx = Ctx::new().with_memory_limit(scan::relaxed::workspace_bytes(controls).unwrap());
    let result = scan::relaxed::run(
        &ctx,
        &molecule,
        &topology,
        torsion,
        &masses,
        controls,
        native_energy_gradient,
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    assert_eq!(ctx.memory().used(), 0);
    assert!(result.training.iter().all(|p| p.optimization.cycles > 0));
    for point in result
        .training
        .iter()
        .chain(&result.midpoints)
        .chain([&result.closure])
    {
        let constraint = qemicore_opt::Constraint::Dihedral {
            atoms: torsion,
            target: point.target.as_radians(),
        };
        assert!(constraint.residual(&point.molecule).abs() <= 1e-10);
        assert!(point.optimization.max_force <= controls.optimization.max_force);
        assert!(point.energy.as_hartree() < point.optimization.initial_energy.as_hartree() - 1e-5);
        assert!(point.optimization.audit_energy_difference.as_hartree() < 1e-9);
    }
    for point in [
        &result.training[0],
        &result.training[3],
        &result.midpoints[5],
        &result.closure,
    ] {
        let (energy, gradient) = native_energy_gradient(&ctx, &point.molecule).unwrap();
        assert!((energy.as_hartree() - point.energy.as_hartree()).abs() < 1e-10);
        for (a, b) in gradient
            .iter()
            .flatten()
            .zip(point.gradient.iter().flatten())
        {
            assert!((a - b).abs() < 1e-10);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// Forces to `1e-8` on HOOH: steps are then about `1e-7` Bohr and change the
/// energy by about `1e-15` Ha, under one unit in the last place of the
/// `-148.75` Ha total (`2.8e-14`). Whether a trial reads as downhill is then
/// decided by rounding, not by the surface, so the strictly downhill policy
/// converges or exhausts its backtracking by accident of the last bits (the
/// integral kernel's rounding changing in 2026-11 flipped four of these
/// tests at once with the gradient unchanged to `1.5e-14`). The tests that
/// need a converged tight point use the bounded resolution policy, which
/// exists for this; the strict policy's refusal is tested on its own.
fn tight_optimization() -> qemicore_opt::Settings {
    qemicore_opt::Settings {
        max_cycles: 200,
        max_force: 1e-8,
        rms_force: 1e-8,
        max_displacement: 1e-7,
        rms_displacement: 1e-7,
        ..Default::default()
    }
}

fn relaxed_rhf_point(ctx: &Ctx, molecule: &Molecule, target: f64) -> Molecule {
    let coordinates =
        qemicore_opt::internal::Coordinates::from_bonds(ctx, molecule, &[[0, 1], [0, 2], [1, 3]])
            .unwrap();
    let held = qemicore_opt::Constraints::new(
        vec![qemicore_opt::Constraint::Dihedral {
            atoms: [2, 0, 1, 3],
            target,
        }],
        molecule,
    )
    .unwrap();
    let controls = tight_optimization();
    let result = qemicore_opt::internal::optimizer::resolution::run(
        ctx,
        molecule,
        &coordinates,
        controls,
        &held,
        resolution_policy(),
        |child, mol| native_energy_gradient(child, mol).map(|(e, g)| (e.as_hartree(), g)),
    )
    .unwrap();
    assert!(result.result.converged);
    check_resolution_history(&result);
    result.result.molecule.clone()
}

#[test]
fn native_rhf_complete_relaxed_scan_has_fresh_curvature_and_path_metrics() {
    use qemicore_opt::thermo::rotor::{path, scan::relaxed::audit};
    let ctx = Ctx::new();
    let (molecule, topology, masses) = peroxide();
    let torsion = [2, 0, 1, 3];
    let controls = scan::relaxed::Settings {
        scan: scan::Settings {
            points: 9,
            harmonics: 3,
            symmetry: 1,
            tolerance: Energy::hartree(1e-3),
            callback_workspace_bytes: 64 << 20,
        },
        optimization: tight_optimization(),
        closure_rmsd_tolerance: qemicore_common::units::Length::bohr(1e-5),
    };
    let source = scan::relaxed::run_with_resolution(
        &ctx,
        &molecule,
        &topology,
        torsion,
        &masses,
        scan::relaxed::ResolvedSettings {
            relaxation: controls,
            resolution: resolution_policy(),
        },
        native_energy_gradient,
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    let audit_controls = audit::Settings {
        path: path::Settings {
            stationarity_tolerance: 2e-8,
            curvature_floor: 1e-6,
            relative_curvature_floor: 1e-8,
            hessian_tolerance: 1e-5,
        },
        energy_tolerance: Energy::hartree(1e-9),
        gradient_tolerance: 1e-8,
        closure_inertia_tolerance: 1e-5,
        callback_workspace_bytes: 64 << 20,
    };
    let rebuild = |child: &Ctx, mol: &Molecule| -> Result<audit::Derivatives> {
        let basis = qemicore_basis::BasisSet::build("STO-3G", mol)?;
        let reference =
            qemicore_scf::cphf::directional::molecular::Reference::new(child, mol, &basis)?;
        let h = reference.hessian()?;
        Ok(audit::Derivatives {
            energy: Energy::hartree(reference.state().energy_total),
            gradient: h.gradient.clone(),
            hessian: h.matrix.clone(),
        })
    };
    let ctx = Ctx::new().with_memory_limit(audit::workspace_bytes(audit_controls).unwrap());
    let calls = Cell::new(0);
    let result = audit::run(&ctx, &source, &masses, audit_controls, |child, m| {
        calls.set(calls.get() + 1);
        rebuild(child, m)
    })
    .unwrap()
    .into_accepted()
    .unwrap();
    assert_eq!(calls.get(), 19);
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(result.diagnostics.negative_points, 0);
    assert_eq!(result.diagnostics.unresolved_points, 0);
    assert!(result.diagnostics.inertia.unwrap().relative_span > 1e-3);
    for (original, audited) in [
        (&source.training[0], &result.training[0]),
        (&source.midpoints[5], &result.midpoints[5]),
        (&source.closure, &result.closure),
    ] {
        let fresh = rebuild(&ctx, &original.molecule).unwrap();
        let direct = path::run(
            &ctx,
            &original.molecule,
            torsion,
            &masses,
            &fresh.gradient,
            &fresh.hessian,
            audit_controls.path,
        )
        .unwrap();
        assert_eq!(format!("{direct:?}"), format!("{:?}", audited.analysis));
        assert!(audited.energy_difference.as_hartree() < 1e-9);
        assert!(audited.gradient_difference < 1e-8);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_rhf_rough_seed_tight_scan_convergence() {
    use qemicore_opt::internal::optimizer;
    let ctx = Ctx::new();
    let (molecule, topology, masses) = peroxide();
    // Which points need an uphill step is the last bits' business; that the
    // policy is exercised at all is the test's.
    let mut resolved = 0;
    for convergence in [1e-11, 1e-12] {
        for i in 0..19 {
            let angle = rough_grid_angle(i);
            let seed = qemicore_opt::thermo::rotor::geometry::run(
                &ctx,
                &molecule,
                &topology,
                [0, 1],
                &masses,
                qemicore_common::units::Angle::radians(angle),
            )
            .unwrap()
            .molecule;
            let coordinates = qemicore_opt::internal::Coordinates::from_bonds(
                &ctx,
                &seed,
                &[[0, 1], [0, 2], [1, 3]],
            )
            .unwrap();
            let target = qemicore_opt::Constraint::Dihedral {
                atoms: [2, 0, 1, 3],
                target: 0.,
            }
            .value(&seed);
            let held = qemicore_opt::Constraints::new(
                vec![qemicore_opt::Constraint::Dihedral {
                    atoms: [2, 0, 1, 3],
                    target,
                }],
                &seed,
            )
            .unwrap();
            let callback = |child: &Ctx, mol: &Molecule| {
                native_energy_gradient_at(child, mol, convergence).map(|(e, g)| (e.as_hartree(), g))
            };
            let result = optimizer::resolution::run(
                &ctx,
                &seed,
                &coordinates,
                tight_optimization(),
                &held,
                resolution_policy(),
                callback,
            )
            .unwrap();
            eprintln!(
                "SCF {convergence:e}, point {i}: converged={}, force={:e}, evaluations={}",
                result.result.converged, result.result.max_force, result.evaluations
            );
            assert!(
                result.result.converged,
                "point {i}: {:?}",
                result.result.cycles
            );
            assert!(result.result.max_force <= 1e-8);
            assert!(result.result.rms_force <= 1e-8);
            check_resolution_history(&result);
            resolved += result.resolution.map_or(0, |e| e.steps);
            assert!(
                held.residuals(&result.result.molecule)
                    .iter()
                    .all(|r| r.abs() <= 1e-10)
            );
            let (fresh_energy, fresh_gradient) =
                native_energy_gradient_at(&ctx, &result.result.molecule, convergence).unwrap();
            assert!((fresh_energy.as_hartree() - result.result.energy).abs() < 1e-10);
            let modes = qemicore_opt::internal::optimizer::constrained_modes(
                &ctx,
                &seed,
                &coordinates,
                &held,
                &result.result.molecule,
            )
            .unwrap();
            let mut force: Vec<_> = fresh_gradient.into_iter().flatten().collect();
            modes.purge(&mut force);
            assert!(force.iter().all(|f| f.abs() <= 1e-8));
            assert!((force.iter().map(|f| f * f).sum::<f64>() / force.len() as f64).sqrt() <= 1e-8);
            drop(result);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
    assert!(resolved > 0, "no point needed the resolution policy");
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_rhf_strict_tight_backtracking_refuses_unresolved_uphill_trials() {
    // Which seed the strict policy fails at is decided by the last bits (see
    // [`tight_optimization`]); that it fails somewhere on this grid, by
    // refusing an uphill trial within rounding that reduced the force below
    // the threshold, is what the test holds. The seeds are tried in order and
    // the first such failure is checked.
    let ctx = Ctx::new();
    let (molecule, topology, masses) = peroxide();
    let mut outcomes = Vec::new();
    for i in 0..19 {
        let seed = geometry::run(
            &ctx,
            &molecule,
            &topology,
            [0, 1],
            &masses,
            Angle::radians(rough_grid_angle(i)),
        )
        .unwrap()
        .molecule;
        let (result, refused) = strict_tight_run(&ctx, &seed);
        let exhausted = matches!(&result, Err(qemicore_common::QError::Numeric { .. }))
            && result
                .as_ref()
                .err()
                .is_some_and(|e| e.to_string().contains("backtracking exhausted"));
        outcomes.push((i, result.is_ok(), exhausted, refused));
        drop(result);
        assert_eq!(ctx.memory().used(), 0);
        if exhausted && refused {
            eprintln!("strict refusal at seed {i}: {outcomes:?}");
            return;
        }
    }
    panic!("no seed showed a refused force-reducing uphill trial: {outcomes:?}");
}

/// One strictly downhill tight optimization at SCF `1e-12`, and whether it
/// refused a trial that rose by at most `1e-12` Ha while taking the largest
/// projected force from above `1e-8` to below it.
fn strict_tight_run<'a>(
    ctx: &'a Ctx,
    seed: &Molecule,
) -> (
    qemicore_common::Result<qemicore_opt::internal::optimizer::Optimized<'a>>,
    bool,
) {
    let coordinates =
        qemicore_opt::internal::Coordinates::from_bonds(ctx, seed, &[[0, 1], [0, 2], [1, 3]])
            .unwrap();
    let target = qemicore_opt::Constraint::Dihedral {
        atoms: [2, 0, 1, 3],
        target: 0.,
    }
    .value(seed);
    let held = qemicore_opt::Constraints::new(
        vec![qemicore_opt::Constraint::Dihedral {
            atoms: [2, 0, 1, 3],
            target,
        }],
        seed,
    )
    .unwrap();
    let previous = Cell::new(None::<(f64, f64)>);
    let refused_force_reduction = Cell::new(false);
    let result = qemicore_opt::internal::optimizer::run_constrained(
        ctx,
        seed,
        &coordinates,
        tight_optimization(),
        &held,
        |child, mol| {
            let (energy, gradient) = native_energy_gradient_at(child, mol, 1e-12)?;
            let energy = energy.as_hartree();
            let mut free: Vec<_> = gradient.iter().flatten().copied().collect();
            qemicore_opt::internal::optimizer::constrained_modes(
                child,
                seed,
                &coordinates,
                &held,
                mol,
            )?
            .purge(&mut free);
            let maximum = free.iter().map(|f| f.abs()).fold(0., f64::max);
            assert!(held.residuals(mol)[0].abs() <= 1e-10);
            let change = previous.get().map_or(0., |(old_energy, old_force)| {
                let change = energy - old_energy;
                if change > 0. && change <= 1e-12 && old_force > 1e-8 && maximum < 1e-8 {
                    refused_force_reduction.set(true);
                }
                change
            });
            if change <= 0. {
                previous.set(Some((energy, maximum)));
            }
            Ok((energy, gradient))
        },
    );
    (result, refused_force_reduction.get())
}

fn rough_grid_angle(i: i32) -> f64 {
    if i < 9 {
        std::f64::consts::TAU * f64::from(i) / 9.
    } else if i < 18 {
        std::f64::consts::TAU * (f64::from(i - 9) + 0.5) / 9.
    } else {
        std::f64::consts::TAU
    }
}

fn resolution_policy() -> qemicore_opt::internal::optimizer::resolution::Settings {
    qemicore_opt::internal::optimizer::resolution::Settings {
        energy_tolerance: Energy::hartree(1e-12),
        force_ratio: 0.5,
        maximum_steps: 8,
    }
}

fn check_resolution_history(result: &qemicore_opt::internal::optimizer::Optimized<'_>) {
    let last = result.result.cycles.last().unwrap();
    assert!(last.max_displacement <= 1e-7 && last.rms_displacement <= 1e-7);
    let uphill: Vec<_> = result
        .result
        .cycles
        .iter()
        .map(|c| c.energy_change)
        .filter(|v| *v > 0.)
        .collect();
    if let Some(evidence) = result.resolution {
        assert_eq!(evidence.settings, resolution_policy());
        assert_eq!(evidence.steps, uphill.len());
        assert!(evidence.steps <= evidence.settings.maximum_steps);
        assert!(
            uphill
                .iter()
                .all(|v| *v <= evidence.settings.energy_tolerance.as_hartree())
        );
        assert_eq!(
            evidence.cumulative_energy_increase,
            Energy::hartree(uphill.iter().sum())
        );
        assert_eq!(
            evidence.maximum_energy_increase,
            Energy::hartree(uphill.into_iter().fold(0., f64::max))
        );
    } else {
        assert!(uphill.is_empty());
    }
}

#[test]
fn native_rhf_path_metric_matches_analytic_numerical_hessians_and_relaxed_neighbors() {
    use qemicore_opt::thermo::rotor::path;
    let ctx = Ctx::new();
    let (seed, _, masses) = peroxide();
    let torsion = [2, 0, 1, 3];
    let angle = qemicore_opt::Constraint::Dihedral {
        atoms: torsion,
        target: 0.,
    }
    .value(&seed);
    let molecule = relaxed_rhf_point(&ctx, &seed, angle);
    let basis = qemicore_basis::BasisSet::build("STO-3G", &molecule).unwrap();
    let reference =
        qemicore_scf::cphf::directional::molecular::Reference::new(&ctx, &molecule, &basis)
            .unwrap();
    let hessian = reference.hessian().unwrap();
    let controls = path::Settings {
        stationarity_tolerance: 2e-8,
        curvature_floor: 1e-6,
        relative_curvature_floor: 1e-8,
        hessian_tolerance: 1e-5,
    };
    let analysis = path::run(
        &ctx,
        &molecule,
        torsion,
        &masses,
        &hessian.gradient,
        &hessian.matrix,
        controls,
    )
    .unwrap();
    assert_eq!(analysis.status, path::Status::ResolvedMinimum);
    let metric = analysis.into_metric().unwrap();
    for step in [1e-3, 5e-4] {
        let numerical = qemicore_opt::hessian::build(&ctx, &molecule, step, |child, mol| {
            native_energy_gradient(child, mol).map(|(e, g)| (e.as_hartree(), g))
        })
        .unwrap();
        let got = path::run(
            &ctx,
            &molecule,
            torsion,
            &masses,
            &hessian.gradient,
            &numerical.matrix,
            controls,
        )
        .unwrap()
        .into_metric()
        .unwrap();
        assert!((got.inertia_au / metric.inertia_au - 1.).abs() < 2e-4);
    }
    drop(hessian);
    drop(reference);
    let step = 1e-3;
    let plus = relaxed_rhf_point(&ctx, &molecule, angle + step);
    let minus = relaxed_rhf_point(&ctx, &molecule, angle - step);
    let mut velocity: Vec<_> = plus
        .atoms
        .iter()
        .zip(&minus.atoms)
        .zip(masses)
        .flat_map(|((a, b), m)| {
            let p = a.position;
            let q = b.position;
            [p.x - q.x, p.y - q.y, p.z - q.z].map(|v| v / (2. * step) * m.sqrt())
        })
        .collect();
    let rigid = qemicore_opt::project::RigidModes::mass_weighted(&molecule, &masses);
    rigid.purge(&mut velocity);
    rigid.purge(&mut velocity);
    let finite_inertia: f64 = velocity
        .iter()
        .map(|v| v * v * qemicore_common::units::ELECTRON_MASSES_PER_U)
        .sum();
    assert!((finite_inertia / metric.inertia_au - 1.).abs() < 2e-3);
    for (i, v) in velocity.iter().enumerate() {
        assert!((v / masses[i / 3].sqrt() - metric.tangent[i / 3][i % 3]).abs() < 2e-3);
    }
    assert_eq!(ctx.memory().used(), 0);
}
