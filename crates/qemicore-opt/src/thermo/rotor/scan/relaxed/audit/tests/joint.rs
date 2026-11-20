use super::*;
use crate::thermo::rotor::{refinement as thermal, scan::model::refinement as joint, variable};

fn controls() -> joint::Settings<'static> {
    joint::Settings {
        grids: &[33, 41, 49],
        inertia: crate::thermo::rotor::scan::model::Settings {
            harmonics: 8,
            relative_tolerance: 1e-5,
        },
        spectral: variable::refinement::Settings {
            quantization: variable::Settings {
                cutoff: 16,
                symmetry: 1,
                points: 161,
                energy_tolerance: Energy::hartree(1e-10),
                overlap_tolerance: 1e-10,
            },
            cutoffs: &[16, 24, 32],
            temperatures: &[1., 2.],
            tolerances: thermal::Tolerances {
                energy: 1e-8,
                entropy: 1e-9,
                heat_capacity: 1e-9,
                log_partition: 1e-3,
                tail_ratio: 1e-8,
            },
        },
        potential_tolerance: Energy::hartree(1e-8),
        inertia_tolerance: 1e-5,
    }
}

fn source() -> joint::RelaxedSettings {
    let mut relaxation = fixture::settings();
    relaxation.scan.points = 33;
    joint::RelaxedSettings {
        relaxation,
        resolution: None,
        audit: settings(),
        geometry_tolerance: Length::bohr(1e-5),
    }
}

fn check_recovery(scan: &Scan, input: joint::RelaxedSettings) {
    let policy = input.resolution.unwrap();
    assert_eq!(scan.resolution, Some(policy));
    for point in scan
        .training
        .iter()
        .chain(&scan.midpoints)
        .chain([&scan.closure])
    {
        let optimized = point.optimization;
        assert!(optimized.max_force <= input.relaxation.optimization.max_force);
        assert!(optimized.rms_force <= input.relaxation.optimization.rms_force);
        assert!(optimized.max_displacement <= input.relaxation.optimization.max_displacement);
        assert!(optimized.rms_displacement <= input.relaxation.optimization.rms_displacement);
        let evidence = optimized.resolution.unwrap();
        assert_eq!(evidence.settings, policy);
        assert!(evidence.steps <= policy.maximum_steps);
        assert!(
            evidence.maximum_energy_increase.as_hartree() <= policy.energy_tolerance.as_hartree()
        );
        assert!(
            evidence.cumulative_energy_increase.as_hartree()
                <= policy.maximum_steps as f64 * policy.energy_tolerance.as_hartree()
        );
    }
}

#[test]
fn joint_relaxed_refinement_has_fresh_geometry_metrics_and_independent_final_spectrum() {
    let (mol, graph, masses) = fixture::fixture();
    let controls = controls();
    let mut input = source();
    // Keep the strict native force/displacement gates. This original coupled
    // surface reaches a roundoff-limited rejected trial on the denser schedule;
    // its explicit bounded recovery is separately verified below, not defaulted.
    input.resolution = Some(crate::internal::optimizer::resolution::Settings {
        energy_tolerance: Energy::hartree(1e-12),
        force_ratio: 0.5,
        maximum_steps: 8,
    });
    let bytes = joint::relaxed_workspace_bytes(input, controls).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let calls = Cell::new(0);
    let result = joint::run_relaxed(
        &ctx,
        &mol,
        &graph,
        [2, 0, 1, 3],
        &masses,
        input,
        controls,
        |_, m| Ok(fixture::coupled(m)),
        |child, m| {
            calls.set(calls.get() + 1);
            assert_eq!(ctx.memory().used(), bytes);
            derivatives(child, m)
        },
    )
    .unwrap();
    assert_eq!(
        result.status,
        joint::Status::ObservedConvergence,
        "{:?}",
        result.history
    );
    assert_eq!(
        calls.get(),
        controls.grids.iter().map(|n| 2 * n + 1).sum::<usize>()
    );
    assert_eq!(
        result
            .history
            .iter()
            .map(|s| s.stable_intervals)
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
    for step in &result.history[1..] {
        let geometry = step.geometry.unwrap();
        assert!(geometry.reference_rmsd.as_bohr() < 1e-5);
        let shared = geometry.changes.unwrap();
        assert!(shared.compared_geometries >= 3);
        assert!(shared.maximum_common_rmsd.as_bohr() < 1e-5);
    }
    let final_scan = result.relaxation.as_ref().unwrap();
    check_recovery(final_scan, input);
    let independent = crate::thermo::rotor::scan::model::run_relaxed(
        &ctx,
        final_scan,
        &masses,
        source().audit,
        controls.inertia,
        derivatives,
    )
    .unwrap();
    assert_eq!(
        format!("{independent:?}"),
        format!("{:?}", result.construction)
    );
    let model = independent.model.unwrap();
    let spectral = variable::refinement::run(
        &ctx,
        model.inertia(),
        model.potential.fourier(),
        controls.spectral,
    )
    .unwrap();
    assert_eq!(
        format!("{spectral:?}"),
        format!(
            "{:?}",
            result.history.last().unwrap().spectral.as_ref().unwrap()
        )
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn joint_relaxed_strict_scan_refusal_does_not_return_partial_convergence() {
    let (mol, graph, masses) = fixture::fixture();
    let ctx = Ctx::new();
    let error = joint::run_relaxed(
        &ctx,
        &mol,
        &graph,
        [2, 0, 1, 3],
        &masses,
        source(),
        controls(),
        |_, m| Ok(fixture::coupled(m)),
        derivatives,
    )
    .unwrap_err();
    assert!(
        matches!(error, qemicore_common::QError::Numeric { operation, .. }
        if operation == "internal_coordinates")
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn joint_relaxed_unresolved_metrics_retain_every_grid_without_spectra_or_inertia() {
    let (mol, graph, masses) = fixture::fixture();
    let mut source = source();
    source.relaxation.scan.points = 5;
    source.relaxation.scan.harmonics = 0;
    let mut controls = controls();
    controls.grids = &[5, 7, 9];
    controls.inertia.harmonics = 0;
    let calls = Cell::new(0);
    let ctx = Ctx::new();
    let result = joint::run_relaxed(
        &ctx,
        &mol,
        &graph,
        [2, 0, 1, 3],
        &masses,
        source,
        controls,
        |_, m| Ok((Energy::hartree(0.), vec![[0.; 3]; m.len()])),
        |_, m| {
            calls.set(calls.get() + 1);
            Ok(Derivatives {
                energy: Energy::hartree(0.),
                gradient: vec![[0.; 3]; m.len()],
                hessian: Matrix::square(3 * m.len()),
            })
        },
    )
    .unwrap();
    assert_eq!(calls.get(), 45);
    assert_eq!(result.status, joint::Status::GridExhausted);
    assert!(result.inertia_reference.is_none());
    assert!(result.construction.model.is_none());
    for step in &result.history {
        assert!(step.spectral.is_none());
        assert!(step.inertia.is_none());
        assert!(step.changes.is_none());
        let joint::Sampling::Relaxed(d) = step.sampling else {
            panic!("wrong source");
        };
        assert_eq!(d.unresolved_points, 2 * step.points + 1);
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn joint_relaxed_whole_peak_and_policy_are_admitted_before_any_callback() {
    let (mol, graph, masses) = fixture::fixture();
    let controls = controls();
    let bytes = joint::relaxed_workspace_bytes(source(), controls).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        joint::run_relaxed(
            &ctx,
            &mol,
            &graph,
            [2, 0, 1, 3],
            &masses,
            source(),
            controls,
            |_, _| panic!("unfunded scan"),
            |_, _| panic!("unfunded audit")
        )
        .unwrap_err()
        .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    assert_eq!(ctx.memory().used(), 0);
    let mut malformed = source();
    malformed.geometry_tolerance = Length::bohr(f64::NAN);
    assert!(joint::relaxed_workspace_bytes(malformed, controls).is_err());
    malformed = source();
    malformed.resolution = Some(crate::internal::optimizer::resolution::Settings {
        energy_tolerance: Energy::hartree(1e-12),
        force_ratio: 0.5,
        maximum_steps: 0,
    });
    assert!(joint::relaxed_workspace_bytes(malformed, controls).is_err());
    malformed = source();
    malformed.audit.callback_workspace_bytes = u64::MAX;
    assert!(joint::relaxed_workspace_bytes(malformed, controls).is_err());
}
