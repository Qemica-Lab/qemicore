use super::super::refinement;
use super::*;
use qemicore_mol::{Atom, Point, topology::Bond};
use std::cell::{Cell, RefCell};

pub(super) fn molecule(symmetric: bool) -> (Molecule, Topology, Vec<f64>) {
    let mut atoms = vec![
        Atom::new("C", Point::bohr(0., 0., -1.)).unwrap(),
        Atom::new("C", Point::bohr(0., 0., 1.)).unwrap(),
    ];
    let mut bonds = vec![Bond {
        atoms: [0, 1],
        order: 1,
    }];
    let mut masses = vec![12., 12.];
    for pivot in 0..2 {
        for j in 0..if symmetric { 3 } else { 1 } {
            let theta = std::f64::consts::TAU * f64::from(j) / 3.;
            bonds.push(Bond {
                atoms: [pivot, atoms.len()],
                order: 1,
            });
            atoms.push(
                Atom::new(
                    "H",
                    Point::bohr(theta.cos(), theta.sin(), atoms[pivot].position.z),
                )
                .unwrap(),
            );
            masses.push(1.);
        }
    }
    if !symmetric {
        atoms[2].position = Point::bohr(0.7, -0.3, -1.2);
        atoms[3].position = Point::bohr(-0.4, 1.3, 1.5);
        masses[3] = 2.;
    }
    let mol = Molecule::new(atoms, 0, 1).unwrap();
    let topology = Topology::new(&mol, &bonds, &[], &[]).unwrap();
    (mol, topology, masses)
}

fn settings() -> Settings {
    Settings {
        points: 17,
        harmonics: 4,
        symmetry: 1,
        tolerance: Energy::hartree(1e-10),
        callback_workspace_bytes: 1 << 20,
    }
}

fn angle(mol: &Molecule) -> f64 {
    let i = if mol.len() == 8 { 5 } else { 3 };
    mol.atoms[i].position.y.atan2(mol.atoms[i].position.x)
}

fn surface(theta: f64) -> f64 {
    0.003 * (1. - (3. * theta).cos()) + 0.002 * (2. * theta).sin()
}

fn scan<F>(ctx: &Ctx, controls: Settings, symmetric: bool, energy: F) -> Result<Scan>
where
    F: Fn(&Ctx, &Molecule) -> Result<Energy>,
{
    let (mol, graph, masses) = molecule(symmetric);
    run(ctx, &mol, &graph, [0, 1], &masses, controls, energy)
}

fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() < 1e-11 * a.abs().max(b.abs()).max(1.),
        "{a} != {b}"
    );
}

#[test]
fn recovers_cosine_sine_reference_and_composes_with_native_spectrum() {
    let result = scan(&Ctx::new(), settings(), true, |_, mol| {
        Ok(Energy::hartree(-40. + surface(angle(mol))))
    })
    .unwrap()
    .into_accepted()
    .unwrap();
    close(result.reference_energy.as_hartree(), -40.);
    close(result.potential.offset.as_hartree(), 0.003);
    close(result.potential.coefficients[2][0].as_hartree(), -0.003);
    close(result.potential.coefficients[1][1].as_hartree(), 0.002);
    for theta in [0.12, 0.93, 2.78, 5.6] {
        close(
            result
                .potential
                .evaluate(Angle::radians(theta))
                .unwrap()
                .as_hartree(),
            surface(theta),
        );
    }
    assert!(result.diagnostics.relative_inertia_span < 1e-12);
    let refined = refinement::run(
        &Ctx::new(),
        result.diagnostics.reference_inertia_au,
        result.potential.fourier(),
        1,
        refinement::Settings {
            cutoffs: &[24, 32, 48],
            temperatures: &[300.],
            tolerances: refinement::Tolerances {
                energy: 1e-8,
                entropy: 1e-10,
                heat_capacity: 1e-10,
                log_partition: 1e-5,
                tail_ratio: 1e-8,
            },
        },
    )
    .unwrap()
    .into_converged()
    .unwrap();
    let coefficients = [
        [Energy::hartree(0.); 2],
        [Energy::hartree(0.), Energy::hartree(0.002)],
        [Energy::hartree(-0.003), Energy::hartree(0.)],
    ];
    let exact = super::super::run(
        &Ctx::new(),
        result.diagnostics.reference_inertia_au,
        Fourier {
            offset: Energy::hartree(0.003),
            coefficients: &coefficients,
        },
        32,
        1,
    )
    .unwrap();
    close(
        refined.spectrum.thermal(&Ctx::new(), 300.).unwrap().energy,
        exact.thermal(&Ctx::new(), 300.).unwrap().energy,
    );
}

#[test]
fn midpoint_grid_rejects_training_alias_but_does_not_certify_unseen_harmonics() {
    let controls = Settings {
        points: 9,
        harmonics: 3,
        ..settings()
    };
    let alias = scan(&Ctx::new(), controls, true, |_, mol| {
        Ok(Energy::hartree(0.01 * (10. * angle(mol)).cos()))
    })
    .unwrap();
    assert!(alias.diagnostics.training_error.as_hartree() < 1e-12);
    assert!(alias.diagnostics.midpoint_error.as_hartree() > 0.01);
    assert_eq!(alias.status, Status::SamplingMismatch);
    assert_eq!(
        alias.into_accepted().unwrap_err().code(),
        "TARGET_UNREACHABLE"
    );
    // 2N aliases on both grids: document a real limitation, not a false certificate.
    let aliased = |theta: f64| 0.01 * ((18. * theta).cos() - 1.);
    let invisible = scan(&Ctx::new(), controls, true, |_, mol| {
        Ok(Energy::hartree(aliased(angle(mol))))
    })
    .unwrap()
    .into_accepted()
    .unwrap();
    let quarter = std::f64::consts::PI / 18.;
    let fitted = invisible
        .potential
        .evaluate(Angle::radians(quarter))
        .unwrap()
        .as_hartree();
    assert!(fitted.abs() < 1e-12);
    // The scanned surface is -0.02 where the accepted fit says zero.
    assert!((aliased(quarter) - fitted).abs() > 0.019);
}

#[test]
fn requested_symmetry_underfit_and_closure_fail_explicitly() {
    let controls = Settings {
        symmetry: 3,
        ..settings()
    };
    let wrong = scan(&Ctx::new(), controls, true, |_, mol| {
        Ok(Energy::hartree(surface(angle(mol))))
    })
    .unwrap();
    assert_eq!(wrong.status, Status::SamplingMismatch);
    assert_eq!(
        wrong.potential.coefficients[1][1].as_hartree().to_bits(),
        0_f64.to_bits()
    );
    let correct = scan(&Ctx::new(), controls, true, |_, mol| {
        Ok(Energy::hartree(0.01 * (1. - (3. * angle(mol)).cos())))
    })
    .unwrap()
    .into_accepted()
    .unwrap();
    close(correct.potential.offset.as_hartree(), 0.01);
    let underfit = scan(
        &Ctx::new(),
        Settings {
            harmonics: 0,
            ..settings()
        },
        true,
        |_, mol| Ok(Energy::hartree(surface(angle(mol)))),
    )
    .unwrap();
    assert_eq!(underfit.status, Status::SamplingMismatch);
    let count = Cell::new(0);
    let closure = scan(&Ctx::new(), settings(), true, |_, _| {
        count.set(count.get() + 1);
        Ok(Energy::hartree(
            if count.get() == 2 * settings().points + 1 {
                0.01
            } else {
                0.
            },
        ))
    })
    .unwrap();
    assert_eq!(closure.status, Status::SamplingMismatch);
    close(closure.diagnostics.closure_error.as_hartree(), 0.01);
}

#[test]
fn rebuilds_each_point_in_order_and_reports_inertia_variation_without_approximating() {
    let (mol, graph, masses) = molecule(false);
    let input = mol.clone();
    let seen = RefCell::new(Vec::new());
    let result = run(
        &Ctx::new(),
        &mol,
        &graph,
        [0, 1],
        &masses,
        settings(),
        |_, moved| {
            assert_eq!(moved.atoms[..3], mol.atoms[..3]);
            seen.borrow_mut().push(moved.clone());
            Ok(Energy::hartree(surface(angle(moved))))
        },
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    assert_eq!(mol, input);
    assert!(result.diagnostics.relative_inertia_span > 0.01);
    let all: Vec<_> = result
        .training
        .iter()
        .chain(&result.midpoints)
        .chain(std::iter::once(&result.closure))
        .collect();
    for (sample, geometry) in all.iter().zip(seen.borrow().iter()) {
        let expected =
            super::super::geometry::run(&Ctx::new(), &mol, &graph, [0, 1], &masses, sample.angle)
                .unwrap();
        assert_eq!(geometry, &expected.molecule);
        close(sample.inertia_au, expected.inertia_au);
    }
    assert_eq!(all.len(), 2 * settings().points + 1);
}

#[test]
fn controls_geometry_callback_errors_and_last_point_cancellation_refuse_partial_output() {
    let count = Cell::new(0);
    let energy = |_: &Ctx, _: &Molecule| {
        count.set(count.get() + 1);
        Ok(Energy::hartree(0.))
    };
    let mut invalids = Vec::new();
    for points in [0, 4, 8, 515, 7] {
        invalids.push(Settings {
            points,
            ..settings()
        });
    }
    invalids.extend([
        Settings {
            harmonics: 65,
            ..settings()
        },
        Settings {
            symmetry: 0,
            ..settings()
        },
        Settings {
            symmetry: 65,
            ..settings()
        },
        Settings {
            callback_workspace_bytes: 0,
            ..settings()
        },
        Settings {
            callback_workspace_bytes: u64::MAX,
            ..settings()
        },
    ]);
    for tolerance in [0., -1., f64::INFINITY, f64::NAN] {
        invalids.push(Settings {
            tolerance: Energy::hartree(tolerance),
            ..settings()
        });
    }
    for controls in invalids {
        assert!(scan(&Ctx::new(), controls, true, energy).is_err());
    }
    assert_eq!(count.get(), 0);
    let (mol, graph, masses) = molecule(true);
    assert!(
        run(
            &Ctx::new(),
            &mol,
            &graph,
            [0, 0],
            &masses,
            settings(),
            energy
        )
        .is_err()
    );
    assert_eq!(count.get(), 0);
    for value in [f64::NAN, f64::INFINITY] {
        let ctx = Ctx::new();
        assert_eq!(
            scan(&ctx, settings(), true, |_, _| Ok(Energy::hartree(value)))
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    let failure = scan(&ctx, settings(), true, |_, _| {
        Err(invalid("callback failure"))
    })
    .unwrap_err();
    assert_eq!(failure.code(), "INVALID_INPUT");
    assert_eq!(ctx.memory().used(), 0);
    count.set(0);
    let canceled = scan(&ctx, settings(), true, |child, _| {
        count.set(count.get() + 1);
        if count.get() == 2 * settings().points + 1 {
            child.cancel_token().cancel();
        }
        Ok(Energy::hartree(0.))
    })
    .unwrap_err();
    assert_eq!(canceled.code(), "CANCELLED");
    assert_eq!(count.get(), 2 * settings().points + 1);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_occupied_callback_cap_and_retained_child_accounting() {
    let controls = settings();
    let bytes = workspace_bytes(controls).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let count = Cell::new(0);
    let energy = |child: &Ctx, _: &Molecule| {
        let _held = child.reserve_memory(controls.callback_workspace_bytes)?;
        count.set(count.get() + 1);
        Ok(Energy::hartree(0.))
    };
    scan(&ctx, controls, true, energy)
        .unwrap()
        .into_accepted()
        .unwrap();
    assert_eq!(ctx.memory().used(), 0);
    count.set(0);
    let occupied = ctx.reserve_memory(1).unwrap();
    assert!(scan(&ctx, controls, true, energy).is_err());
    assert_eq!(ctx.memory().used(), 1);
    drop(occupied);
    assert!(
        scan(
            &Ctx::new().with_memory_limit(bytes - 1),
            controls,
            true,
            energy
        )
        .is_err()
    );
    assert_eq!(count.get(), 0);
    assert!(
        scan(&ctx, controls, true, |child, _| {
            let _too_big = child.reserve_memory(controls.callback_workspace_bytes + 1)?;
            Ok(Energy::hartree(0.))
        })
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
    let retained = RefCell::new(None);
    assert!(
        scan(&ctx, controls, true, |child, _| {
            *retained.borrow_mut() = Some(child.clone());
            Ok(Energy::hartree(0.))
        })
        .is_err()
    );
    assert_eq!(ctx.memory().used(), bytes);
    retained.borrow_mut().take();
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn maximum_grids_harmonics_and_independent_workers_preserve_results() {
    let controls = Settings {
        points: MAX_POINTS,
        harmonics: MAX_HARMONICS,
        symmetry: 64,
        ..settings()
    };
    let (mut molecule, topology, mut masses) = molecule(true);
    let mut bonds = topology.bonds().to_vec();
    while molecule.len() < geometry::MAX_ATOMS {
        let i = molecule.len();
        let pivot = i % 2;
        let theta = i as f64 * 1.234;
        bonds.push(Bond {
            atoms: [pivot, i],
            order: 1,
        });
        molecule.atoms.push(
            Atom::new(
                "H",
                Point::bohr(theta.cos(), theta.sin(), molecule.atoms[pivot].position.z),
            )
            .unwrap(),
        );
        masses.push(1.);
    }
    let topology = Topology::new(&molecule, &bonds, &[], &[]).unwrap();
    let result = run(
        &Ctx::new().with_memory_limit(workspace_bytes(controls).unwrap()),
        &molecule,
        &topology,
        [0, 1],
        &masses,
        controls,
        |_, mol| {
            let theta = mol.atoms[5].position.y.atan2(mol.atoms[5].position.x);
            Ok(Energy::hartree(0.002 * (1. - (64. * theta).cos())))
        },
    )
    .unwrap()
    .into_accepted()
    .unwrap();
    close(result.potential.coefficients[63][0].as_hartree(), -0.002);
    assert_eq!(result.training.len(), 513);
    assert_eq!(result.midpoints.len(), 513);
    let once = || {
        format!(
            "{:?}",
            scan(&Ctx::new(), settings(), true, |_, mol| Ok(Energy::hartree(
                surface(angle(mol))
            )))
            .unwrap()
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
fn absolute_reference_rounding_overflow_and_evaluation_domains_are_explicit() {
    let rounded = scan(&Ctx::new(), settings(), true, |_, mol| {
        Ok(Energy::hartree(1e100 + surface(angle(mol))))
    })
    .unwrap()
    .into_accepted()
    .unwrap();
    // Callback rounding destroyed the surface before the scanner saw it.
    // Sampled agreement must never be advertised as a physical-error certificate.
    assert!(
        rounded.training.iter().chain(&rounded.midpoints).all(|s| s
            .relative_energy
            .as_hartree()
            .to_bits()
            == 0_f64.to_bits())
    );
    for theta in [f64::NAN, f64::INFINITY, 7.] {
        assert!(rounded.potential.evaluate(Angle::radians(theta)).is_err());
    }
    let count = Cell::new(0);
    let ctx = Ctx::new();
    let error = scan(&ctx, settings(), true, |_, _| {
        count.set(count.get() + 1);
        Ok(Energy::hartree(if count.get() == 1 {
            -1e308
        } else {
            1e308
        }))
    })
    .unwrap_err();
    assert_eq!(error.code(), "NUMERIC");
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    count.set(0);
    assert_eq!(
        scan(&ctx, settings(), true, |_, _| {
            count.set(count.get() + 1);
            Ok(Energy::hartree(0.))
        })
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(count.get(), 0);
}
