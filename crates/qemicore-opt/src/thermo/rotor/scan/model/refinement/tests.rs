use super::*;
use std::cell::Cell;

fn settings() -> Settings<'static> {
    Settings {
        grids: &[9, 13, 17, 21],
        inertia: super::super::Settings {
            harmonics: 2,
            relative_tolerance: 1e-10,
        },
        spectral: variable::refinement::Settings {
            quantization: variable::Settings {
                cutoff: 4,
                symmetry: 1,
                points: 97,
                energy_tolerance: Energy::hartree(1e-10),
                overlap_tolerance: 1e-10,
            },
            cutoffs: &[4, 6, 8],
            temperatures: &[1., 2.],
            tolerances: thermal::Tolerances {
                energy: 1e-9,
                entropy: 1e-10,
                heat_capacity: 1e-10,
                log_partition: 1e-6,
                tail_ratio: 1e-8,
            },
        },
        potential_tolerance: Energy::hartree(1e-9),
        inertia_tolerance: 1e-9,
    }
}

fn scan_settings() -> scan::Settings {
    scan::Settings {
        points: 9,
        harmonics: 2,
        symmetry: 1,
        tolerance: Energy::hartree(1e-10),
        callback_workspace_bytes: 1 << 20,
    }
}

fn rigid(ctx: &Ctx, settings: Settings<'_>) -> Result<Refinement<scan::Scan>> {
    let (mol, graph, masses) = scan::tests::molecule(true);
    run(
        ctx,
        &mol,
        &graph,
        [0, 1],
        &masses,
        scan_settings(),
        settings,
        |_, _| Ok(Energy::hartree(-40.)),
    )
}

#[test]
fn native_joint_free_rotor_matches_independent_model_and_spectral_refinement() {
    let ctx = Ctx::new();
    let result = rigid(&ctx, settings()).unwrap().into_converged().unwrap();
    assert_eq!(
        result
            .history
            .iter()
            .map(|s| s.stable_intervals)
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert_eq!(result.requested_grids, [9, 13, 17, 21]);
    assert_eq!(result.inertia_reference.unwrap().points, 9);
    assert!(result.relaxation.is_none());
    let (mol, graph, masses) = scan::tests::molecule(true);
    let fresh = super::super::run(
        &ctx,
        &mol,
        &graph,
        [0, 1],
        &masses,
        scan::Settings {
            points: 17,
            ..scan_settings()
        },
        settings().inertia,
        |_, _| Ok(Energy::hartree(-40.)),
    )
    .unwrap();
    assert_eq!(format!("{fresh:?}"), format!("{:?}", result.construction));
    let model = fresh.model.unwrap();
    let independent = variable::refinement::run(
        &ctx,
        model.inertia(),
        model.potential.fourier(),
        settings().spectral,
    )
    .unwrap();
    let final_spectrum = result.history.last().unwrap().spectral.as_ref().unwrap();
    assert_eq!(format!("{independent:?}"), format!("{final_spectrum:?}"));
    let inertia = result.inertia_reference.unwrap().inertia_au;
    for (i, &level) in final_spectrum
        .quantization
        .spectrum
        .levels_relative_to_offset()
        .iter()
        .enumerate()
    {
        let exact = i.div_ceil(2).pow(2) as f64 / (2. * inertia);
        assert!((level - exact).abs() < 1e-11);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn analytic_thermal_sums_origin_and_symmetry_are_preserved() {
    use qemicore_common::units::BOLTZMANN_HARTREE_PER_KELVIN as KB;
    let baseline = rigid(&Ctx::new(), settings()).unwrap();
    let reference = baseline.history.last().unwrap().spectral.as_ref().unwrap();
    let inertia = baseline.inertia_reference.unwrap().inertia_au;
    for (&temperature, actual) in settings()
        .spectral
        .temperatures
        .iter()
        .zip(&reference.thermal)
    {
        let mut z = 0.;
        let mut first = 0.;
        let mut second = 0.;
        let cutoff = i32::try_from(reference.quantization.spectrum.cutoff()).unwrap();
        for m in -cutoff..=cutoff {
            let energy = f64::from(m * m) / (2. * inertia);
            let weight = (-energy / (KB * temperature)).exp();
            z += weight;
            first += weight * energy;
            second += weight * energy * energy;
        }
        let mean = first / z;
        for (observed, expected) in [
            (actual.log_partition, z.ln()),
            (actual.ground_energy, 0.),
            (actual.energy, mean),
            (actual.helmholtz, -KB * temperature * z.ln()),
            (actual.entropy, KB * z.ln() + mean / temperature),
            (
                actual.heat_capacity,
                (second / z - mean * mean) / (KB * temperature * temperature),
            ),
        ] {
            assert!((observed - expected).abs() < 1e-11);
        }
    }
    let (mol, graph, masses) = scan::tests::molecule(true);
    for offset in [0., -1e100] {
        let shifted = run(
            &Ctx::new(),
            &mol,
            &graph,
            [0, 1],
            &masses,
            scan_settings(),
            settings(),
            |_, _| Ok(Energy::hartree(offset)),
        )
        .unwrap();
        assert_eq!(
            format!("{:?}", baseline.history),
            format!("{:?}", shifted.history)
        );
        assert_eq!(
            shifted.initial_reference_energy.as_hartree().to_bits(),
            offset.to_bits()
        );
    }
    let mut controls = settings();
    controls.spectral.quantization.symmetry = 3;
    let symmetric = run(
        &Ctx::new(),
        &mol,
        &graph,
        [0, 1],
        &masses,
        scan::Settings {
            symmetry: 3,
            ..scan_settings()
        },
        controls,
        |_, _| Ok(Energy::hartree(-40.)),
    )
    .unwrap()
    .into_converged()
    .unwrap();
    let divided = &symmetric
        .history
        .last()
        .unwrap()
        .spectral
        .as_ref()
        .unwrap()
        .thermal;
    for (before, after) in reference.thermal.iter().zip(divided) {
        assert!((after.log_partition - before.log_partition + 3_f64.ln()).abs() < 1e-10);
        assert!((after.entropy - before.entropy + KB * 3_f64.ln()).abs() < 1e-12);
    }
}

#[test]
fn source_and_inertia_mismatches_skip_spectra_without_fabricated_convergence() {
    for symmetric in [true, false] {
        let (mol, graph, masses) = scan::tests::molecule(symmetric);
        let mut controls = settings();
        controls.inertia.harmonics = 0;
        let source = scan::Settings {
            harmonics: 0,
            ..scan_settings()
        };
        let result = run(
            &Ctx::new(),
            &mol,
            &graph,
            [0, 1],
            &masses,
            source,
            controls,
            |_, m| {
                Ok(Energy::hartree(if symmetric {
                    m.atoms[5].position.y
                } else {
                    0.
                }))
            },
        )
        .unwrap();
        assert_eq!(result.status, Status::GridExhausted);
        assert_eq!(result.history.len(), controls.grids.len());
        for step in &result.history {
            assert_eq!(
                step.model_status,
                if symmetric {
                    super::super::Status::SourceMismatch
                } else {
                    super::super::Status::InertiaMismatch
                }
            );
            assert!(step.spectral.is_none());
            assert!(step.thermal_changes.is_none());
            assert_eq!(step.stable_intervals, 0);
        }
        assert!(result.into_converged().is_err());
    }
}

#[test]
fn cutoff_and_quadrature_exhaustion_never_become_model_grid_convergence() {
    for quadrature in [false, true] {
        let mut controls = settings();
        if quadrature {
            controls.spectral.quantization.overlap_tolerance = 1e-30;
            controls.spectral.quantization.energy_tolerance = Energy::hartree(1e-30);
        } else {
            controls.spectral.temperatures = &[1e6];
        }
        let result = rigid(&Ctx::new(), controls).unwrap();
        assert_eq!(result.status, Status::GridExhausted);
        for step in &result.history {
            assert_eq!(step.model_status, super::super::Status::ObservedAgreement);
            let spectrum = step.spectral.as_ref().unwrap();
            assert_eq!(spectrum.status, thermal::Status::CutoffExhausted);
            assert_eq!(spectrum.history.len(), 3);
            if quadrature {
                assert_eq!(
                    spectrum.quantization.status,
                    variable::Status::QuadratureMismatch
                );
            }
            assert_eq!(step.stable_intervals, 0);
        }
    }
}

#[test]
fn cumulative_reference_drift_resets_both_endpoints_and_requires_two_new_intervals() {
    let mut controls = settings();
    controls.grids = &[9, 11, 13, 15, 17, 19];
    let (mol, graph, masses) = scan::tests::molecule(true);
    let calls = Cell::new(0);
    let result = run(
        &Ctx::new(),
        &mol,
        &graph,
        [0, 1],
        &masses,
        scan_settings(),
        controls,
        |_, _| {
            let call = calls.get();
            calls.set(call + 1);
            let mut end = 0;
            let grid = controls
                .grids
                .iter()
                .position(|&n| {
                    end += 2 * n + 1;
                    call < end
                })
                .unwrap();
            Ok(Energy::hartree(-40. + if grid == 2 { 1e-6 } else { 0. }))
        },
    )
    .unwrap()
    .into_converged()
    .unwrap();
    assert_eq!(
        result
            .history
            .iter()
            .map(|s| s.stable_intervals)
            .collect::<Vec<_>>(),
        [0, 1, 0, 0, 1, 2]
    );
    assert_eq!(
        calls.get(),
        controls.grids.iter().map(|n| 2 * n + 1).sum::<usize>()
    );
    assert!(result.history[2].reference_energy_drift.as_hartree() > 9e-7);
}

#[test]
fn every_cross_grid_observable_model_and_geometry_gate_is_independent() {
    let mut result = rigid(&Ctx::new(), settings()).unwrap();
    let mut current = result.history.pop().unwrap();
    let previous = result.history.last_mut().unwrap();
    assert!(engine::passes(previous, &current, settings(), None));
    let original = current.thermal_changes.unwrap();
    for index in 0..6 {
        let mut bad = original;
        match index {
            0 => bad.ground_energy = 1.,
            1 => bad.energy = 1.,
            2 => bad.helmholtz = 1.,
            3 => bad.entropy = 1.,
            4 => bad.heat_capacity = 1.,
            _ => bad.log_partition = 1.,
        }
        current.thermal_changes = Some(bad);
        assert!(!engine::passes(previous, &current, settings(), None));
    }
    current.thermal_changes = Some(original);
    let change = current.changes.unwrap();
    current.changes.as_mut().unwrap().relative_inertia_envelope = 1.;
    assert!(!engine::passes(previous, &current, settings(), None));
    current.changes = Some(Changes {
        potential_envelope: Energy::hartree(1.),
        ..change
    });
    assert!(!engine::passes(previous, &current, settings(), None));
    current.changes = Some(change);
    assert!(!engine::passes(
        previous,
        &current,
        settings(),
        Some(Length::bohr(1e-5))
    ));
    let geometry = Geometry {
        reference_rmsd: Length::bohr(0.),
        changes: Some(scan::relaxed::refinement::Changes {
            potential_envelope: Energy::hartree(0.),
            maximum_common_rmsd: Length::bohr(0.),
            compared_geometries: 2,
        }),
    };
    previous.geometry = Some(geometry);
    current.geometry = Some(geometry);
    assert!(engine::passes(
        previous,
        &current,
        settings(),
        Some(Length::bohr(1e-5))
    ));
    current
        .geometry
        .as_mut()
        .unwrap()
        .changes
        .as_mut()
        .unwrap()
        .maximum_common_rmsd = Length::bohr(1.);
    assert!(!engine::passes(
        previous,
        &current,
        settings(),
        Some(Length::bohr(1e-5))
    ));
    current.geometry = Some(geometry);
    previous.geometry.as_mut().unwrap().reference_rmsd = Length::bohr(1.);
    assert!(!engine::passes(
        previous,
        &current,
        settings(),
        Some(Length::bohr(1e-5))
    ));
}

#[test]
fn small_reference_drift_must_pass_cold_common_frame_partition_comparisons() {
    let controls = settings();
    let (mol, graph, masses) = scan::tests::molecule(true);
    let calls = Cell::new(0);
    let result = run(
        &Ctx::new(),
        &mol,
        &graph,
        [0, 1],
        &masses,
        scan_settings(),
        controls,
        |_, _| {
            let call = calls.get();
            calls.set(call + 1);
            let mut end = 0;
            let grid = controls
                .grids
                .iter()
                .position(|&n| {
                    end += 2 * n + 1;
                    call < end
                })
                .unwrap();
            Ok(Energy::hartree(grid as f64 * 2e-10))
        },
    )
    .unwrap();
    assert_eq!(result.status, Status::GridExhausted);
    for step in &result.history[1..] {
        assert!(
            step.reference_energy_drift.as_hartree() < controls.potential_tolerance.as_hartree()
        );
        assert_eq!(
            step.spectral.as_ref().unwrap().status,
            thermal::Status::ObservedConvergence
        );
        let changes = step.thermal_changes.unwrap();
        assert!(changes.energy < controls.spectral.tolerances.energy);
        assert!(changes.log_partition > controls.spectral.tolerances.log_partition);
        assert_eq!(step.stable_intervals, 0);
    }
}

#[test]
fn full_schedule_admission_and_maximum_bounds_precede_callbacks() {
    let source = scan_settings();
    for case in 0..9 {
        let mut bad = settings();
        match case {
            0 => bad.grids = &[9, 13],
            1 => bad.grids = &[9, 13, 13],
            2 => bad.grids = &[11, 13, 17],
            3 => bad.grids = &[9, 13, 514],
            4 => bad.spectral.quantization.symmetry = 2,
            5 => bad.inertia.harmonics = 5,
            6 => bad.inertia_tolerance = f64::NAN,
            7 => bad.potential_tolerance = Energy::hartree(0.),
            _ => bad.spectral.cutoffs = &[4, 6, 128],
        }
        let (mol, graph, masses) = scan::tests::molecule(true);
        assert!(
            run(
                &Ctx::new(),
                &mol,
                &graph,
                [0, 1],
                &masses,
                source,
                bad,
                |_, _| panic!("invalid later schedule reached callback")
            )
            .is_err()
        );
    }
    let grids: Vec<_> = (0..16).map(|i| 483 + 2 * i).collect();
    let mut maximum = settings();
    maximum.grids = &grids;
    maximum.inertia.harmonics = 64;
    maximum.spectral.cutoffs = &[
        64, 68, 72, 76, 80, 84, 88, 92, 96, 100, 104, 108, 112, 116, 120, 128,
    ];
    maximum.spectral.quantization.cutoff = 64;
    maximum.spectral.quantization.points = 321;
    let temperatures: Vec<_> = (1..=32).map(f64::from).collect();
    maximum.spectral.temperatures = &temperatures;
    assert_eq!(
        workspace_bytes(
            scan::Settings {
                points: 483,
                harmonics: 64,
                ..source
            },
            maximum
        )
        .unwrap(),
        49 << 20
    );
}

#[test]
fn exact_short_occupied_and_callback_quotas_leave_no_reservations() {
    let bytes = workspace_bytes(scan_settings(), settings()).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(rigid(&ctx, settings()).unwrap_err().code(), "MEM_EXCEEDED");
    drop(held);
    assert_eq!(
        rigid(&Ctx::new().with_memory_limit(bytes - 1), settings())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    let (mol, graph, masses) = scan::tests::molecule(true);
    let source = scan_settings();
    let good = run(
        &ctx,
        &mol,
        &graph,
        [0, 1],
        &masses,
        source,
        settings(),
        |child, _| {
            assert_eq!(ctx.memory().used(), bytes);
            let _exact = child.reserve_memory(source.callback_workspace_bytes)?;
            Ok(Energy::hartree(0.))
        },
    )
    .unwrap();
    assert_eq!(good.status, Status::ObservedConvergence);
    assert_eq!(ctx.memory().used(), 0);
    for case in 0..3 {
        let error = run(
            &ctx,
            &mol,
            &graph,
            [0, 1],
            &masses,
            source,
            settings(),
            |child, _| match case {
                0 => {
                    let _over = child.reserve_memory(source.callback_workspace_bytes + 1)?;
                    unreachable!()
                }
                1 => Err(invalid("intentional callback failure")),
                _ => Ok(Energy::hartree(f64::NAN)),
            },
        )
        .unwrap_err();
        if case == 0 {
            assert_eq!(error.code(), "MEM_EXCEEDED");
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn between_grid_final_progress_and_entry_cancellation_discard_partial_results() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    use std::sync::Arc;
    struct Cancel {
        ctx: Ctx,
        points: u64,
    }
    impl ProgressSink for Cancel {
        fn emit(&self, p: &Progress) {
            if p.stage.ends_with("joint_rotor_refinement") && p.iteration == Some(self.points) {
                self.ctx.cancel_token().cancel();
            }
        }
    }
    for points in [9, 17] {
        let ctx = Ctx::new();
        let live = ctx.clone().with_progress(Arc::new(Cancel {
            ctx: ctx.clone(),
            points,
        }));
        assert_eq!(rigid(&live, settings()).unwrap_err().code(), "CANCELLED");
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(rigid(&ctx, settings()).unwrap_err().code(), "CANCELLED");
    }
}

#[test]
fn independent_workers_preserve_entire_joint_histories() {
    let once = || format!("{:?}", rigid(&Ctx::new(), settings()).unwrap());
    let expected = once();
    for workers in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(once)).collect();
            for h in handles {
                assert_eq!(h.join().unwrap(), expected);
            }
        });
    }
}
