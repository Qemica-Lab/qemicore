//! Trusted requested controls independently reproduce every native report field.
use super::{CalcResult, Ctx, JobSpec, canonical_spec};
use qemicore_common::schema::{
    factory_optimization as common, heterogeneous_optimization as heterogeneous,
};
use qemicore_resource::{
    Device, SurfaceCode,
    factory::{self, Settings, heterogeneous::optimization as hetero, optimization as opt},
};

fn model(m: common::Model, levels: u32, distance: u32) -> (SurfaceCode, Device, Settings) {
    (
        SurfaceCode {
            threshold: m.threshold.unwrap(),
            prefactor: m.prefactor.unwrap(),
        },
        Device {
            error_rate: m.error_rate.unwrap(),
            cycle_seconds: m.cycle_seconds.unwrap(),
        },
        Settings {
            injection_error: m.injection_error.unwrap(),
            target_failure: m.target_failure.unwrap(),
            max_levels: levels,
            max_distance: distance,
            toffoli_steps: m.toffoli_steps.unwrap(),
        },
    )
}
fn objective(o: common::Objective) -> opt::Objective {
    match o {
        common::Objective::Qubits => opt::Objective::Qubits,
        common::Objective::ExpectedSeconds => opt::Objective::ExpectedSeconds,
    }
}
fn common_request(s: common::Spec, logical_qubits: u64, toffolis: u64) -> opt::Request {
    let (code, device, model) = model(s.model, s.levels[1], s.distances[1]);
    opt::Request {
        code,
        device,
        model,
        logical_qubits,
        toffolis,
        search: opt::Search {
            factories: s.factories,
            levels: s.levels,
            distances: s.distances,
            objective: objective(s.objective),
            max_qubits: s.max_qubits,
            max_expected_seconds: s.max_expected_seconds,
        },
    }
}
fn heterogeneous_request(
    s: heterogeneous::Spec,
    logical_qubits: u64,
    toffolis: u64,
) -> hetero::Request {
    let (code, device, model) = model(
        s.model,
        s.levels[1],
        s.distances[1].max(s.data_distances[1]),
    );
    hetero::Request {
        code,
        device,
        model,
        logical_qubits,
        toffolis,
        search: hetero::Search {
            factories: s.factories,
            levels: s.levels,
            distances: s.distances,
            data_distances: s.data_distances,
            max_candidates: s.max_candidates,
            objective: objective(s.objective),
            max_qubits: s.max_qubits,
            max_expected_seconds: s.max_expected_seconds,
        },
    }
}
pub(super) fn check(s: &JobSpec, r: &CalcResult) {
    let canonical = canonical_spec(s).unwrap();
    let e = canonical.task.encoding.unwrap();
    let p = r.ecp.as_ref().unwrap().plan.resource.as_ref().unwrap();
    assert_eq!(p.parallel_factory, e.parallel_factory);
    assert_eq!(p.factory_optimization, e.factory_optimization);
    assert_eq!(p.heterogeneous_optimization, e.heterogeneous_optimization);
    let ctx = Ctx::new();
    for row in &r.resource.as_ref().unwrap().encodings {
        assert_eq!(row.parallel_factory.is_some(), e.parallel_factory.is_some());
        assert_eq!(
            row.factory_optimization.is_some(),
            e.factory_optimization.is_some()
        );
        assert_eq!(
            row.heterogeneous_optimization.is_some(),
            e.heterogeneous_optimization.is_some()
        );
        if let Some(s) = e.factory_optimization {
            let a = row.factory_optimization.as_ref().unwrap();
            assert_eq!(
                (a.controls.logical_qubits, a.controls.toffolis),
                (row.logical_qubits, row.toffolis)
            );
            assert!(
                opt::record::replay(&ctx, common_request(s, row.logical_qubits, row.toffolis), a)
                    .unwrap()
            );
        }
        if let Some(s) = e.heterogeneous_optimization {
            let a = row.heterogeneous_optimization.as_ref().unwrap();
            assert_eq!(
                (a.controls.logical_qubits, a.controls.toffolis),
                (row.logical_qubits, row.toffolis)
            );
            assert!(
                hetero::record::replay(
                    &ctx,
                    heterogeneous_request(s, row.logical_qubits, row.toffolis),
                    a
                )
                .unwrap()
            );
        }
        if let Some(s) = e.parallel_factory {
            let (code, device, model) = model(
                common::Model {
                    injection_error: s.injection_error,
                    target_failure: s.target_failure,
                    toffoli_steps: s.toffoli_steps,
                    error_rate: s.error_rate,
                    cycle_seconds: s.cycle_seconds,
                    threshold: s.threshold,
                    prefactor: s.prefactor,
                },
                s.max_levels.unwrap(),
                s.max_distance.unwrap(),
            );
            let expected = factory::estimate_parallel(
                &ctx,
                code,
                device,
                row.logical_qubits,
                row.toffolis,
                model,
                s.factories,
            )
            .unwrap();
            assert_eq!(expected, row.parallel_factory.as_ref().unwrap().estimate);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
    assert_eq!(
        serde_json::from_str::<CalcResult>(&r.to_json().unwrap())
            .unwrap()
            .resource,
        r.resource
    );
    let report = qemicore_common::report::markdown::render(r).unwrap();
    // The serial scenario's section is in every report; these three are not.
    let titles = [
        (e.parallel_factory.is_some(), " parallel magic-state"),
        (e.factory_optimization.is_some(), ": optimized magic-state"),
        (
            e.heterogeneous_optimization.is_some(),
            ": heterogeneous optimized",
        ),
    ];
    for row in &r.resource.as_ref().unwrap().encodings {
        for (requested, title) in titles {
            let header = format!("### {}{title} factory scenario", row.encoding);
            assert_eq!(report.contains(&header), requested, "{header}");
        }
    }
}
