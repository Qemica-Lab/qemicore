//! Does the band find the path between two minima?
//!
//! # The step this closes
//!
//! `tests/tests/saddle.rs` refines a transition state and `tests/tests/irc.rs`
//! confirms which minima it connects — but both begin from a structure a person
//! guessed. NEB removes that: two minima in, a transition-state guess out.
//!
//! The sharpest check here compares the band's answer against the **saddle
//! search's**, run separately from the band's own output. Two methods with
//! almost nothing in common — a relaxed chain of images under projected forces,
//! and a partitioned quasi-Newton search from a computed Hessian — arriving at
//! the same structure is evidence neither could give alone.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::{JobSpec, OptSpec};
use qemicore_common::schema::result::{CalcResult, NebBlock, Status};

const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

/// `H2 + H` with the spectator far off, and its mirror image.
///
/// Both are near minima of the UHF/STO-3G surface: the bound pair sits at the
/// optimized `H2` length and the third atom is well away.
const REACTANT: &str = "3\nreactant\nH 0.0 0.0 0.000\nH 0.0 0.0 0.712\nH 0.0 0.0 2.800\n";
const PRODUCT: &str = "3\nproduct\nH 0.0 0.0 0.000\nH 0.0 0.0 2.088\nH 0.0 0.0 2.800\n";

fn run(json: &str) -> CalcResult {
    try_run(json).expect("execution")
}

/// A job whose *request* may be invalid.
///
/// Resolution errors propagate out of `execute` rather than becoming a failed
/// result, and deliberately: before resolution there is no canonical spec and
/// therefore no run id to file the failure under. A missing second endpoint is
/// one of those.
fn try_run(json: &str) -> qemicore_common::Result<CalcResult> {
    let spec = JobSpec::from_json(json).expect("job spec");
    qemicore_workflow::execute(&Ctx::new(), &spec)
}

fn band(extra: &str) -> CalcResult {
    run(&format!(
        r#"{{"mol":{{"geom":{REACTANT:?},"mult":2}},
            "product":{{"geom":{PRODUCT:?},"mult":2}},
            "task":{{"prop":"neb"}},
            "method":{{"method":"UHF","basis":"STO-3G"}}{extra}}}"#
    ))
}

fn block(result: &CalcResult) -> &NebBlock {
    result.neb.as_ref().expect("a band")
}

fn prepared_spec(cycles: u32) -> JobSpec {
    JobSpec::from_json(
        &serde_json::json!({
            "mol":{"geom":REACTANT.replace("0.712", "0.900"),"mult":2},
            "product":{"geom":PRODUCT.replace("2.088", "1.900"),"mult":2},
            "task":{"prop":"neb"},
            "method":{"method":"UHF","basis":"STO-3G"},
            "engine":{"neb":{"images":3,"max_iterations":8,"endpoint_opt":{"max_cycles":cycles}}}
        })
        .to_string(),
    )
    .unwrap()
}

fn endpoint_geometry(points: &[[f64; 3]]) -> String {
    use std::fmt::Write as _;
    let mut geom = String::new();
    for p in points {
        writeln!(
            geom,
            "H {} {} {}",
            p[0] / BOHR_PER_ANGSTROM,
            p[1] / BOHR_PER_ANGSTROM,
            p[2] / BOHR_PER_ANGSTROM
        )
        .unwrap();
    }
    geom
}

#[test]
fn endpoint_optimization_controls_are_canonical_and_refuse_unused_settings() {
    let mut spec = prepared_spec(100);
    spec.engine.neb.as_mut().unwrap().endpoint_opt = None;
    let resolve = |s: &JobSpec| qemicore_workflow::settings::resolve(s).unwrap();
    let base = resolve(&spec).spec.content_hash().unwrap();
    assert!(
        serde_json::to_value(&resolve(&spec).spec).unwrap()["engine"]["neb"]
            .get("endpoint_opt")
            .is_none()
    );
    spec.engine.neb.as_mut().unwrap().endpoint_opt = Some(OptSpec::default());
    let defaults = resolve(&spec);
    let id = defaults.spec.content_hash().unwrap();
    assert_ne!(id, base);
    assert_eq!(resolve(&defaults.spec).spec.content_hash().unwrap(), id);
    assert_eq!(
        qemicore_workflow::plan(&spec, u64::MAX).unwrap().run_id,
        id.short()
    );
    spec.engine.neb.as_mut().unwrap().endpoint_opt = defaults.spec.engine.neb.unwrap().endpoint_opt;
    assert_eq!(resolve(&spec).spec.content_hash().unwrap(), id);
    spec.engine
        .neb
        .as_mut()
        .unwrap()
        .endpoint_opt
        .as_mut()
        .unwrap()
        .max_cycles = Some(1);
    assert_ne!(resolve(&spec).spec.content_hash().unwrap(), id);
    for (field, value) in [
        ("max_cycles", serde_json::json!(0)),
        ("max_force", serde_json::json!(-1.0)),
        ("constraints", serde_json::json!([])),
        ("follow", serde_json::json!(0)),
        ("recompute_hessian", serde_json::json!(2)),
    ] {
        let mut document = serde_json::to_value(prepared_spec(100)).unwrap();
        document["engine"]["neb"]["endpoint_opt"][field] = value;
        let invalid: JobSpec = serde_json::from_value(document).unwrap();
        assert!(
            qemicore_workflow::settings::resolve(&invalid).is_err(),
            "{field}"
        );
    }
    for value in [f64::NAN, f64::INFINITY] {
        let mut invalid = prepared_spec(100);
        invalid
            .engine
            .neb
            .as_mut()
            .unwrap()
            .endpoint_opt
            .as_mut()
            .unwrap()
            .trust_radius = Some(value);
        assert!(qemicore_workflow::settings::resolve(&invalid).is_err());
    }
    for prop in ["energy", "optimize", "frequencies", "saddle", "irc"] {
        spec.task.prop = prop.into();
        spec.product = None;
        assert!(qemicore_workflow::settings::resolve(&spec).is_err());
    }
}

#[test]
fn pruning_controls_preserve_omitted_identity_and_reject_invalid_requests() {
    let mut spec = prepared_spec(1);
    spec.engine.neb.as_mut().unwrap().adaptive =
        Some(qemicore_common::schema::job::NebAdaptiveSpec {
            prune: None,
            max_images: 5,
            max_spacing: 100.0,
            max_energy_gap: None,
        });
    let resolved = qemicore_workflow::settings::resolve(&spec).unwrap();
    let id = resolved.spec.content_hash().unwrap();
    let mut document = serde_json::to_value(&resolved.spec).unwrap();
    assert!(document["engine"]["neb"]["adaptive"].get("prune").is_none());
    document["engine"]["neb"]["adaptive"]["prune"] = serde_json::Value::Null;
    let null = JobSpec::from_json(&document.to_string()).unwrap();
    assert_eq!(
        qemicore_workflow::settings::resolve(&null)
            .unwrap()
            .spec
            .content_hash()
            .unwrap(),
        id
    );
    for prune in [
        serde_json::json!({}),
        serde_json::json!({"min_images":1}),
        serde_json::json!({"min_spacing":1.0}),
        serde_json::json!({"min_images":1,"min_spacing":1.0,"unused":true}),
    ] {
        document["engine"]["neb"]["adaptive"]["prune"] = prune;
        assert!(JobSpec::from_json(&document.to_string()).is_err());
    }
    let mut last = id;
    for (min_images, min_spacing) in [(1, 1.0), (2, 1.0), (2, 2.0)] {
        spec.engine
            .neb
            .as_mut()
            .unwrap()
            .adaptive
            .as_mut()
            .unwrap()
            .prune = Some(qemicore_common::schema::job::NebPruneSpec {
            min_images,
            min_spacing,
        });
        let r = qemicore_workflow::settings::resolve(&spec).unwrap();
        let next = r.spec.content_hash().unwrap();
        assert_ne!(next, id);
        assert_ne!(next, last);
        assert_eq!(
            qemicore_workflow::settings::resolve(&r.spec)
                .unwrap()
                .spec
                .content_hash()
                .unwrap(),
            next
        );
        assert_eq!(
            qemicore_workflow::plan(&spec, u64::MAX).unwrap().run_id,
            next.short()
        );
        last = next;
    }
    for (min_images, min_spacing) in [
        (0, 1.0),
        (4, 1.0),
        (1, 0.0),
        (1, -1.0),
        (1, 50.0),
        (1, f64::NAN),
        (1, f64::INFINITY),
    ] {
        spec.engine
            .neb
            .as_mut()
            .unwrap()
            .adaptive
            .as_mut()
            .unwrap()
            .prune = Some(qemicore_common::schema::job::NebPruneSpec {
            min_images,
            min_spacing,
        });
        assert!(qemicore_workflow::settings::resolve(&spec).is_err());
    }
}

#[test]
fn native_pruning_retains_prepared_endpoints_and_evaluated_survivors_across_threads() {
    let mut spec = prepared_spec(1);
    spec.engine.neb.as_mut().unwrap().images = Some(5);
    spec.engine.neb.as_mut().unwrap().max_iterations = Some(1);
    let baseline = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    assert!(baseline.error.is_none());
    let settings = spec.engine.neb.as_mut().unwrap();
    settings.max_iterations = Some(3);
    settings.adaptive = Some(qemicore_common::schema::job::NebAdaptiveSpec {
        prune: Some(qemicore_common::schema::job::NebPruneSpec {
            min_images: 1,
            min_spacing: 10.0,
        }),
        max_images: 5,
        max_spacing: 100.0,
        max_energy_gap: None,
    });
    let mut reference = None;
    for threads in [1, 2, 4] {
        let ctx = Ctx::new();
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| qemicore_workflow::execute(&ctx, &spec).unwrap());
        assert!(result.error.is_none(), "{:?}", result.error);
        let band = block(&result);
        let a = band.adaptive.as_ref().unwrap();
        let p = a.prune.as_ref().unwrap();
        assert_eq!(p.removals, 2);
        assert_eq!(p.min_images, 1);
        assert_eq!(p.min_spacing.to_bits(), 10.0_f64.to_bits());
        assert_eq!(a.insertions, 0);
        assert_eq!(band.images.len(), 5);
        assert_eq!(band.iterations, 3);
        assert_eq!(band.endpoint_opt, block(&baseline).endpoint_opt);
        assert_eq!(band.images.first(), block(&baseline).images.first());
        assert_eq!(band.images.last(), block(&baseline).images.last());
        for image in &band.images {
            assert!(
                block(&baseline)
                    .images
                    .iter()
                    .any(|i| i.geometry == image.geometry)
            );
            assert!(image.max_force.is_finite());
            if threads == 1 {
                let mut independent = spec.clone();
                independent.task.prop = "energy".into();
                independent.engine.neb = None;
                independent.product = None;
                independent.mol.geom = endpoint_geometry(&image.geometry);
                let energy = qemicore_workflow::execute(&Ctx::new(), &independent).unwrap();
                assert!(energy.error.is_none());
                assert!((energy.energy.total - image.energy).abs() < 1e-10);
            }
        }
        let encoded = serde_json::to_string(band).unwrap();
        if let Some(expected) = &reference {
            assert_eq!(&encoded, expected);
        }
        reference = Some(encoded);
        let restored: CalcResult =
            serde_json::from_value(serde_json::to_value(&result).unwrap()).unwrap();
        assert_eq!(restored.neb, result.neb);
        assert!(
            qemicore_common::report::markdown::render(&result)
                .unwrap()
                .contains("Native image pruning: `2` removed")
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn native_pruning_floor_and_ineligible_spacing_preserve_insertion_only_bands() {
    let mut spec = prepared_spec(1);
    spec.engine.neb.as_mut().unwrap().endpoint_opt = None;
    spec.engine.neb.as_mut().unwrap().max_iterations = Some(2);
    spec.engine.neb.as_mut().unwrap().adaptive =
        Some(qemicore_common::schema::job::NebAdaptiveSpec {
            prune: None,
            max_images: 3,
            max_spacing: 100.0,
            max_energy_gap: Some(100.0),
        });
    let baseline = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    assert!(baseline.error.is_none());
    let old = serde_json::to_value(block(&baseline)).unwrap();
    assert!(old["adaptive"].get("prune").is_none());
    let legacy: NebBlock = serde_json::from_value(old).unwrap();
    assert_eq!(&legacy, block(&baseline));
    for (min_images, min_spacing) in [(3, 10.0), (1, 1e-6)] {
        spec.engine
            .neb
            .as_mut()
            .unwrap()
            .adaptive
            .as_mut()
            .unwrap()
            .prune = Some(qemicore_common::schema::job::NebPruneSpec {
            min_images,
            min_spacing,
        });
        let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
        assert!(result.error.is_none());
        let mut band = block(&result).clone();
        assert_eq!(
            band.adaptive
                .as_mut()
                .unwrap()
                .prune
                .take()
                .unwrap()
                .removals,
            0
        );
        assert_eq!(&band, block(&baseline));
        assert_eq!(result.warnings, baseline.warnings);
    }
}

#[test]
fn energy_gap_controls_preserve_omitted_identity_and_refuse_invalid_values() {
    let mut spec = prepared_spec(1);
    spec.engine.neb.as_mut().unwrap().adaptive =
        Some(qemicore_common::schema::job::NebAdaptiveSpec {
            prune: None,
            max_images: 6,
            max_spacing: 0.5,
            max_energy_gap: None,
        });
    let resolved = qemicore_workflow::settings::resolve(&spec).unwrap();
    let id = resolved.spec.content_hash().unwrap();
    let mut legacy = serde_json::to_value(&resolved.spec).unwrap();
    assert!(
        legacy["engine"]["neb"]["adaptive"]
            .get("max_energy_gap")
            .is_none()
    );
    legacy["engine"]["neb"]["adaptive"]["max_energy_gap"] = serde_json::Value::Null;
    let null_spec = JobSpec::from_json(&legacy.to_string()).unwrap();
    assert_eq!(
        qemicore_workflow::settings::resolve(&null_spec)
            .unwrap()
            .spec
            .content_hash()
            .unwrap(),
        id
    );
    let mut previous = id;
    for gap in [0.01, 0.02] {
        spec.engine
            .neb
            .as_mut()
            .unwrap()
            .adaptive
            .as_mut()
            .unwrap()
            .max_energy_gap = Some(gap);
        let r = qemicore_workflow::settings::resolve(&spec).unwrap();
        let next = r.spec.content_hash().unwrap();
        assert_ne!(next, id);
        assert_ne!(next, previous);
        assert_eq!(
            qemicore_workflow::settings::resolve(&r.spec)
                .unwrap()
                .spec
                .content_hash()
                .unwrap(),
            next
        );
        assert_eq!(
            qemicore_workflow::plan(&spec, u64::MAX).unwrap().run_id,
            next.short()
        );
        previous = next;
    }
    for gap in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        spec.engine
            .neb
            .as_mut()
            .unwrap()
            .adaptive
            .as_mut()
            .unwrap()
            .max_energy_gap = Some(gap);
        assert!(qemicore_workflow::settings::resolve(&spec).is_err());
    }
}

#[test]
fn native_energy_gap_refinement_retains_evaluated_images_across_threads() {
    let mut spec = prepared_spec(1);
    let settings = spec.engine.neb.as_mut().unwrap();
    settings.images = Some(1);
    settings.max_iterations = Some(3);
    settings.adaptive = Some(qemicore_common::schema::job::NebAdaptiveSpec {
        prune: None,
        max_images: 3,
        max_spacing: 100.0,
        max_energy_gap: Some(1e-6),
    });
    let mut reference = None;
    for threads in [1, 2, 4] {
        let ctx = Ctx::new();
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| qemicore_workflow::execute(&ctx, &spec).unwrap());
        assert!(result.error.is_none(), "{:?}", result.error);
        let band = block(&result);
        let a = band.adaptive.as_ref().unwrap();
        assert_eq!(a.insertions, 2);
        assert_eq!(band.images.len(), 5);
        assert!(a.spacing_satisfied);
        assert_eq!(a.energy_gap_satisfied, Some(false));
        let largest = band
            .images
            .windows(2)
            .map(|p| (p[1].energy - p[0].energy).abs())
            .fold(0.0_f64, f64::max);
        assert_eq!(a.largest_energy_gap, Some(largest));
        assert_eq!(a.max_energy_gap, Some(1e-6));
        assert_eq!(
            result
                .warnings
                .iter()
                .filter(|w| w.code == "NEB_ENERGY_GAP_UNRESOLVED")
                .count(),
            1
        );
        assert!(
            !result
                .warnings
                .iter()
                .any(|w| w.code == "NEB_SPACING_UNRESOLVED")
        );
        if threads == 1 {
            for image in &band.images {
                let mut independent = spec.clone();
                independent.task.prop = "energy".into();
                independent.engine.neb = None;
                independent.product = None;
                independent.mol.geom = endpoint_geometry(&image.geometry);
                let energy = qemicore_workflow::execute(&Ctx::new(), &independent).unwrap();
                assert!(energy.error.is_none(), "{:?}", energy.error);
                assert!((energy.energy.total - image.energy).abs() < 1e-10);
            }
        }
        let encoded = serde_json::to_string(band).unwrap();
        if let Some(expected) = &reference {
            assert_eq!(&encoded, expected);
        }
        reference = Some(encoded);
        let restored: CalcResult =
            serde_json::from_value(serde_json::to_value(&result).unwrap()).unwrap();
        assert_eq!(restored.neb, result.neb);
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(report.contains("Energy-aware insertion:"));
        assert!(report.contains("energy gap satisfied `false`"));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn native_energy_gap_caps_and_satisfied_thresholds_preserve_band() {
    let mut spec = prepared_spec(1);
    let settings = spec.engine.neb.as_mut().unwrap();
    settings.endpoint_opt = None;
    settings.images = Some(1);
    settings.max_iterations = Some(2);
    settings.adaptive = Some(qemicore_common::schema::job::NebAdaptiveSpec {
        prune: None,
        max_images: 1,
        max_spacing: 100.0,
        max_energy_gap: None,
    });
    let baseline = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    let old = serde_json::to_value(block(&baseline)).unwrap();
    assert!(old["adaptive"].get("max_energy_gap").is_none());
    assert!(old["adaptive"].get("largest_energy_gap").is_none());
    assert!(old["adaptive"].get("energy_gap_satisfied").is_none());
    let restored: NebBlock = serde_json::from_value(old).unwrap();
    assert_eq!(&restored, block(&baseline));
    for (gap, satisfied) in [(100.0, true), (1e-6, false)] {
        spec.engine
            .neb
            .as_mut()
            .unwrap()
            .adaptive
            .as_mut()
            .unwrap()
            .max_energy_gap = Some(gap);
        let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
        assert!(result.error.is_none());
        let mut band = block(&result).clone();
        let a = band.adaptive.take().unwrap();
        assert_eq!(a.insertions, 0);
        assert_eq!(a.energy_gap_satisfied, Some(satisfied));
        let mut plain = block(&baseline).clone();
        plain.adaptive = None;
        assert_eq!(band, plain);
        assert_eq!(
            result
                .warnings
                .iter()
                .filter(|w| w.code == "NEB_ENERGY_GAP_UNRESOLVED")
                .count(),
            usize::from(!satisfied)
        );
    }
}

#[test]
fn adaptive_controls_are_identity_bearing_and_refuse_invalid_requests() {
    use qemicore_common::schema::job::NebAdaptiveSpec;
    let mut spec = prepared_spec(1);
    let id = qemicore_workflow::settings::resolve(&spec)
        .unwrap()
        .spec
        .content_hash()
        .unwrap();
    let resolved = qemicore_workflow::settings::resolve(&spec).unwrap();
    assert!(
        serde_json::to_value(&resolved.spec).unwrap()["engine"]["neb"]
            .get("adaptive")
            .is_none()
    );
    spec.engine.neb.as_mut().unwrap().adaptive = Some(NebAdaptiveSpec {
        prune: None,
        max_images: 6,
        max_energy_gap: None,
        max_spacing: 0.5,
    });
    let resolved = qemicore_workflow::settings::resolve(&spec).unwrap();
    let adaptive_id = resolved.spec.content_hash().unwrap();
    assert_ne!(id, adaptive_id);
    assert_eq!(
        qemicore_workflow::settings::resolve(&resolved.spec)
            .unwrap()
            .spec
            .content_hash()
            .unwrap(),
        adaptive_id
    );
    assert_eq!(
        qemicore_workflow::plan(&spec, u64::MAX).unwrap().run_id,
        adaptive_id.short()
    );
    for adaptive in [
        serde_json::json!({}),
        serde_json::json!({"max_images":6}),
        serde_json::json!({"max_spacing":0.5}),
        serde_json::json!({"max_images":6,"max_spacing":0.5,"unused":true}),
    ] {
        let mut invalid = serde_json::to_value(&spec).unwrap();
        invalid["engine"]["neb"]["adaptive"] = adaptive;
        assert!(JobSpec::from_json(&invalid.to_string()).is_err());
    }
    for (cap, spacing, valid) in [
        (2, 0.5, false),
        (6, 0.0, false),
        (6, -0.1, false),
        (6, f64::NAN, false),
        (6, f64::INFINITY, false),
        (7, 0.5, true),
        (6, 0.4, true),
    ] {
        spec.engine.neb.as_mut().unwrap().adaptive = Some(NebAdaptiveSpec {
            prune: None,
            max_images: cap,
            max_energy_gap: None,
            max_spacing: spacing,
        });
        let resolved = qemicore_workflow::settings::resolve(&spec);
        assert_eq!(resolved.is_ok(), valid);
        if let Ok(r) = resolved {
            assert_ne!(r.spec.content_hash().unwrap(), adaptive_id);
        }
    }
}

#[test]
fn native_adaptive_bands_retain_evaluated_images_and_endpoint_records() {
    use qemicore_common::schema::job::NebAdaptiveSpec;
    let mut spec = prepared_spec(1);
    spec.engine.neb.as_mut().unwrap().images = Some(1);
    spec.engine.neb.as_mut().unwrap().max_iterations = Some(3);
    let baseline = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    spec.engine.neb.as_mut().unwrap().adaptive = Some(NebAdaptiveSpec {
        prune: None,
        max_images: 3,
        max_energy_gap: None,
        max_spacing: 0.1,
    });
    let mut reference = None;
    for threads in [1, 2, 4] {
        let ctx = Ctx::new();
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| qemicore_workflow::execute(&ctx, &spec).unwrap());
        assert!(result.error.is_none(), "{:?}", result.error);
        let band = block(&result);
        assert_eq!(band.endpoint_opt, block(&baseline).endpoint_opt);
        let a = band.adaptive.as_ref().unwrap();
        assert_eq!(a.initial_images, 1);
        assert_eq!(a.insertions, 2);
        assert_eq!(band.images.len(), 5);
        assert_eq!(band.iterations, 3);
        assert!(!a.spacing_satisfied);
        assert_eq!(
            result
                .warnings
                .iter()
                .filter(|w| w.code == "NEB_SPACING_UNRESOLVED")
                .count(),
            1
        );
        let mut largest = 0.0_f64;
        for pair in band.images.windows(2) {
            let d = pair[0]
                .geometry
                .iter()
                .flatten()
                .zip(pair[1].geometry.iter().flatten())
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>()
                .sqrt();
            largest = largest.max(d);
        }
        assert!((largest - a.largest_spacing).abs() < 1e-12);
        if threads == 1 {
            for image in &band.images {
                let mut independent = spec.clone();
                independent.task.prop = "energy".into();
                independent.engine.neb = None;
                independent.product = None;
                independent.mol.geom = endpoint_geometry(&image.geometry);
                let energy = qemicore_workflow::execute(&Ctx::new(), &independent).unwrap();
                assert!(energy.error.is_none(), "{:?}", energy.error);
                assert!((energy.energy.total - image.energy).abs() < 1e-10);
                assert!(image.max_force.is_finite());
            }
        }
        let encoded = serde_json::to_string(band).unwrap();
        if let Some(expected) = &reference {
            assert_eq!(&encoded, expected);
        }
        reference = Some(encoded);
        let restored: CalcResult =
            serde_json::from_value(serde_json::to_value(&result).unwrap()).unwrap();
        assert_eq!(restored.neb, result.neb);
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(report.contains("Geometric adaptive insertion:"));
        assert!(report.contains("spacing satisfied `false`"));
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn native_adaptive_no_insertion_and_image_caps_are_explicit() {
    use qemicore_common::schema::job::NebAdaptiveSpec;
    let mut spec = prepared_spec(1);
    spec.engine.neb.as_mut().unwrap().endpoint_opt = None;
    spec.engine.neb.as_mut().unwrap().images = Some(1);
    spec.engine.neb.as_mut().unwrap().max_iterations = Some(2);
    let baseline = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    for (max_spacing, satisfied) in [(100.0, true), (1e-6, false)] {
        spec.engine.neb.as_mut().unwrap().adaptive = Some(NebAdaptiveSpec {
            prune: None,
            max_images: 1,
            max_energy_gap: None,
            max_spacing,
        });
        let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
        assert!(result.error.is_none());
        let mut stripped = block(&result).clone();
        let a = stripped.adaptive.take().unwrap();
        assert_eq!(a.insertions, 0);
        assert_eq!(a.spacing_satisfied, satisfied);
        assert_eq!(&stripped, block(&baseline));
        assert_eq!(
            result
                .warnings
                .iter()
                .filter(|w| w.code == "NEB_SPACING_UNRESOLVED")
                .count(),
            usize::from(!satisfied)
        );
    }
    let legacy: CalcResult =
        serde_json::from_value(serde_json::to_value(&baseline).unwrap()).unwrap();
    assert_eq!(legacy.neb, baseline.neb);
}

#[test]
fn endpoint_verification_matches_native_frequencies_without_changing_band() {
    let mut spec = prepared_spec(400);
    let baseline = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    spec.engine
        .neb
        .as_mut()
        .unwrap()
        .endpoint_opt
        .as_mut()
        .unwrap()
        .verify = Some(true);
    spec.engine.hessian_step = Some(0.003);
    let ctx = Ctx::new();
    let result = qemicore_workflow::execute(&ctx, &spec).unwrap();
    assert!(result.error.is_none(), "{:?}", result.error);
    let mut stripped = block(&result).clone();
    let endpoints = stripped.endpoint_opt.as_mut().unwrap();
    assert_eq!(endpoints.settings.verify.take(), Some(true));
    let mut mismatches = 0;
    for endpoint in [&mut endpoints.reactant, &mut endpoints.product] {
        assert!(endpoint.optimization.converged);
        assert_eq!(endpoint.verification_evaluations.take(), Some(18));
        let v = endpoint.optimization.verification.take().unwrap();
        assert_eq!(v.expected, 0);
        assert_eq!(v.step.to_bits(), 0.003_f64.to_bits());
        let mut frequency = spec.clone();
        frequency.task.prop = "frequencies".into();
        frequency.engine.neb = None;
        frequency.product = None;
        frequency.mol.geom = endpoint_geometry(&endpoint.optimization.geometry);
        let independent = qemicore_workflow::execute(&Ctx::new(), &frequency).unwrap();
        assert!(independent.error.is_none(), "{:?}", independent.error);
        let modes = independent.freq.unwrap();
        assert_eq!(v.imaginary, modes.imaginary);
        for (a, b) in v.lowest_wavenumbers.iter().zip(&modes.wavenumbers) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        mismatches += usize::from(v.imaginary != 0);
    }
    assert_eq!(&stripped, block(&baseline));
    assert_eq!(
        result
            .warnings
            .iter()
            .filter(|w| w.code == "NEB_ENDPOINT_CHARACTER")
            .count(),
        mismatches
    );
    let mut document = serde_json::to_value(&result).unwrap();
    document["neb"]["endpoint_opt"]["reactant"]["optimization"]["verification"]["future_field"] =
        serde_json::json!(1);
    let restored: CalcResult = serde_json::from_value(document).unwrap();
    assert_eq!(restored.neb, result.neb);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("Endpoint Hessian character:"));
    assert!(report.contains("imaginary modes (expected `0`)"));
    assert!(!report.contains("Hessian check skipped"));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn endpoint_verification_identity_refusals_and_thread_repeatability() {
    let mut spec = prepared_spec(1);
    let resolve = |s: &JobSpec| qemicore_workflow::settings::resolve(s).unwrap();
    let id = resolve(&spec).spec.content_hash().unwrap();
    spec.engine
        .neb
        .as_mut()
        .unwrap()
        .endpoint_opt
        .as_mut()
        .unwrap()
        .verify = Some(false);
    let disabled = resolve(&spec);
    assert_eq!(disabled.spec.content_hash().unwrap(), id);
    assert!(disabled.spec.engine.hessian_step.is_none());
    assert!(
        disabled
            .spec
            .engine
            .neb
            .unwrap()
            .endpoint_opt
            .unwrap()
            .verify
            .is_none()
    );
    spec.engine.hessian_step = Some(0.003);
    assert!(qemicore_workflow::settings::resolve(&spec).is_err());
    spec.engine
        .neb
        .as_mut()
        .unwrap()
        .endpoint_opt
        .as_mut()
        .unwrap()
        .verify = Some(true);
    let enabled = resolve(&spec);
    let enabled_id = enabled.spec.content_hash().unwrap();
    assert_ne!(enabled_id, id);
    assert_eq!(
        resolve(&enabled.spec).spec.content_hash().unwrap(),
        enabled_id
    );
    assert_eq!(
        qemicore_workflow::plan(&spec, u64::MAX).unwrap().run_id,
        enabled_id.short()
    );
    let mut changed = spec.clone();
    changed.engine.hessian_step = Some(0.004);
    assert_ne!(resolve(&changed).spec.content_hash().unwrap(), enabled_id);
    for invalid in [0.0, -0.01, f64::NAN, f64::INFINITY] {
        changed.engine.hessian_step = Some(invalid);
        assert!(qemicore_workflow::settings::resolve(&changed).is_err());
    }
    changed = spec.clone();
    changed.engine.neb.as_mut().unwrap().endpoint_opt = None;
    assert!(qemicore_workflow::settings::resolve(&changed).is_err());
    // Deliberately loose criteria admit a saddle, exercising the character warning.
    spec.mol.geom = "H 0 0 0.03683\nH 0 0 0.95003\nH 0 0 1.86323".into();
    spec.product = Some(spec.mol.clone());
    let neb = spec.engine.neb.as_mut().unwrap();
    neb.images = Some(1);
    neb.max_iterations = Some(1);
    let opt = neb.endpoint_opt.as_mut().unwrap();
    opt.max_force = Some(1e6);
    opt.rms_force = Some(1e6);
    let mut reference = None;
    for threads in [1, 2, 4] {
        let ctx = Ctx::new();
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| qemicore_workflow::execute(&ctx, &spec).unwrap());
        assert!(result.error.is_none(), "{:?}", result.error);
        let endpoints = block(&result).endpoint_opt.as_ref().unwrap();
        for end in [&endpoints.reactant, &endpoints.product] {
            assert_eq!(end.optimization.cycles, 0);
            assert_eq!(end.verification_evaluations, Some(18));
            assert_eq!(end.optimization.verification.as_ref().unwrap().imaginary, 1);
        }
        assert_eq!(
            result
                .warnings
                .iter()
                .filter(|w| w.code == "NEB_ENDPOINT_CHARACTER")
                .count(),
            2
        );
        let encoded = serde_json::to_string(block(&result)).unwrap();
        if let Some(expected) = &reference {
            assert_eq!(&encoded, expected);
        }
        reference = Some(encoded);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn endpoint_verification_skips_unconverged_native_endpoints() {
    let mut spec = prepared_spec(1);
    spec.engine.neb.as_mut().unwrap().images = Some(1);
    spec.engine.neb.as_mut().unwrap().max_iterations = Some(1);
    let baseline = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    spec.engine
        .neb
        .as_mut()
        .unwrap()
        .endpoint_opt
        .as_mut()
        .unwrap()
        .verify = Some(true);
    let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    assert!(result.error.is_none());
    let mut stripped = block(&result).clone();
    let endpoints = stripped.endpoint_opt.as_mut().unwrap();
    assert_eq!(endpoints.settings.verify.take(), Some(true));
    for endpoint in [&mut endpoints.reactant, &mut endpoints.product] {
        assert!(!endpoint.optimization.converged);
        assert!(endpoint.optimization.verification.is_none());
        assert_eq!(endpoint.verification_evaluations.take(), Some(0));
    }
    assert_eq!(&stripped, block(&baseline));
    assert_eq!(result.warnings, baseline.warnings);
    let legacy: CalcResult =
        serde_json::from_value(serde_json::to_value(&baseline).unwrap()).unwrap();
    assert_eq!(legacy.neb, baseline.neb);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert_eq!(report.matches("Hessian check skipped").count(), 2);
    assert!(!report.contains("imaginary modes (expected"));
}

#[test]
fn native_endpoint_optimization_matches_separate_optimizations_and_band() {
    // The weak H2–H separation relaxes much more slowly than the H–H bond.
    let spec = prepared_spec(400);
    let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    assert!(result.error.is_none(), "{:?}", result.error);
    let endpoints = block(&result).endpoint_opt.as_ref().unwrap();
    assert_ne!(
        endpoints.product.optimization.geometry,
        block(&result).images.last().unwrap().geometry,
        "endpoint records keep the input frame; the product band image is aligned"
    );
    let mut prepared = spec.clone();
    prepared.engine.neb.as_mut().unwrap().endpoint_opt = None;
    for (index, endpoint) in [&endpoints.reactant, &endpoints.product]
        .into_iter()
        .enumerate()
    {
        assert!(
            endpoint.optimization.converged,
            "{index}: {:?}",
            endpoint.optimization
        );
        assert!(endpoint.energy < endpoint.optimization.initial_energy);
        assert!(endpoint.evaluations > endpoint.optimization.cycles);
        assert!(endpoint.optimization.verification.is_none());
        let mut single = spec.clone();
        single.task.prop = "optimize".into();
        single.engine.opt = spec.engine.neb.as_ref().unwrap().endpoint_opt.clone();
        single.engine.neb = None;
        single.mol = if index == 0 {
            spec.mol.clone()
        } else {
            spec.product.clone().unwrap()
        };
        single.product = None;
        let expected = qemicore_workflow::execute(&Ctx::new(), &single).unwrap();
        assert!(expected.error.is_none(), "{:?}", expected.error);
        let optimized = expected.opt.as_ref().unwrap();
        assert!((expected.energy.total - endpoint.energy).abs() < 1e-10);
        for (a, b) in optimized
            .geometry
            .iter()
            .flatten()
            .zip(endpoint.optimization.geometry.iter().flatten())
        {
            assert!((a - b).abs() < 1e-8);
        }
        let geom = endpoint_geometry(&optimized.geometry);
        if index == 0 {
            prepared.mol.geom = geom;
        } else {
            prepared.product.as_mut().unwrap().geom = geom;
        }
    }
    let separate = qemicore_workflow::execute(&Ctx::new(), &prepared).unwrap();
    assert!(separate.error.is_none());
    assert!(block(&separate).endpoint_opt.is_none());
    for (a, b) in block(&result).images.iter().zip(&block(&separate).images) {
        assert!((a.energy - b.energy).abs() < 1e-9);
        for (x, y) in a.geometry.iter().flatten().zip(b.geometry.iter().flatten()) {
            assert!((x - y).abs() < 1e-7);
        }
    }
    assert!((block(&result).barrier - block(&separate).barrier).abs() < 1e-9);
    let restored: CalcResult =
        serde_json::from_value(serde_json::to_value(&result).unwrap()).unwrap();
    assert_eq!(restored.neb, result.neb);
    let legacy: CalcResult =
        serde_json::from_value(serde_json::to_value(&separate).unwrap()).unwrap();
    assert_eq!(legacy.neb, separate.neb);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("Native RFO endpoint optimization"));
    assert!(report.contains("Force convergence does not verify minimum character"));
}

#[test]
fn native_cycle_limited_endpoint_optimization_is_explicit_and_thread_repeatable() {
    let mut spec = prepared_spec(1);
    spec.engine.neb.as_mut().unwrap().images = Some(1);
    spec.engine.neb.as_mut().unwrap().max_iterations = Some(1);
    let mut reference = None;
    for threads in [1, 2, 4] {
        let ctx = Ctx::new();
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| qemicore_workflow::execute(&ctx, &spec).unwrap());
        assert!(result.error.is_none());
        let band = block(&result);
        let endpoints = band.endpoint_opt.as_ref().unwrap();
        assert!(!endpoints.reactant.optimization.converged);
        assert!(!endpoints.product.optimization.converged);
        assert_eq!(endpoints.reactant.optimization.cycles, 1);
        assert_eq!(
            result
                .warnings
                .iter()
                .filter(|w| w.code == "NEB_ENDPOINT_NOT_CONVERGED")
                .count(),
            2
        );
        assert!((band.images[0].energy - endpoints.reactant.energy).abs() < 1e-12);
        assert_eq!(
            band.images[0].geometry,
            endpoints.reactant.optimization.geometry
        );
        let encoded = serde_json::to_string(band).unwrap();
        if let Some(expected) = &reference {
            assert_eq!(&encoded, expected);
        }
        reference = Some(encoded);
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    let cancelled = qemicore_workflow::execute(&ctx, &spec).unwrap();
    assert_eq!(cancelled.error.unwrap().code(), "CANCELLED");
    assert!(cancelled.neb.is_none());
    assert_eq!(ctx.memory().used(), 0);
}

/// Bond lengths along the chain, in Angstrom.
fn bonds(geometry: &[[f64; 3]]) -> (f64, f64) {
    let z: Vec<f64> = geometry.iter().map(|p| p[2] / BOHR_PER_ANGSTROM).collect();
    ((z[1] - z[0]).abs(), (z[2] - z[1]).abs())
}

/// The band converges, peaks in the middle, and the profile is symmetric.
///
/// The symmetry is imposed nowhere: the reactant and product are given as
/// separate structures and the band never sees that one is the other's mirror.
#[test]
fn the_band_finds_a_symmetric_barrier() {
    let result = band("");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    let neb = block(&result);

    assert!(neb.converged, "{} iterations", neb.iterations);
    assert!(
        neb.highest > 0 && neb.highest < neb.images.len() - 1,
        "the peak must be interior, got image {}",
        neb.highest
    );
    assert!(neb.barrier > 0.0);

    // A symmetric reaction has zero reaction energy and a profile that reads the
    // same backwards.
    let kcal = neb.reaction_energy / qemicore_common::units::HARTREE_PER_KCAL_MOL;
    assert!(
        kcal.abs() < 0.05,
        "reactant and product are mirror images: reaction energy {kcal:.4} kcal/mol"
    );
    let last = neb.images.len() - 1;
    for i in 0..=last {
        let mirrored = (neb.images[i].relative_energy - neb.images[last - i].relative_energy).abs();
        assert!(
            mirrored < 1e-4,
            "image {i} and image {} differ by {mirrored:.3e} Ha",
            last - i
        );
    }
}

/// **The sharpest check**: the band's guess agrees with an independent saddle
/// search.
///
/// The two methods share the energy and the gradient and nothing else — one
/// relaxes a chain of images under projected forces, the other takes
/// partitioned quasi-Newton steps from a computed Hessian. Arriving at the same
/// structure is evidence neither gives alone.
#[test]
fn the_bands_guess_agrees_with_a_saddle_search() {
    let neb = band("");
    let neb = block(&neb);
    let (guess_a, guess_b) = bonds(&neb.images[neb.highest].geometry);
    assert!(
        (guess_a - guess_b).abs() < 5e-3,
        "the climbing image should be near symmetric: {guess_a:.4} against {guess_b:.4}"
    );

    let refined = run(&format!(
        r#"{{"mol":{{"geom":{:?},"mult":2}},
            "task":{{"prop":"saddle"}},
            "method":{{"method":"UHF","basis":"STO-3G"}}}}"#,
        "3\nsaddle guess\nH 0.0 0.0 0.00\nH 0.0 0.0 0.90\nH 0.0 0.0 1.80\n"
    ));
    let saddle = refined.opt.as_ref().expect("a saddle");
    assert!(saddle.converged);
    let (exact_a, _) = bonds(&saddle.geometry);

    assert!(
        (guess_a - exact_a).abs() < 0.02,
        "the band's guess is {guess_a:.4} Angstrom against the saddle search's \
         {exact_a:.4}"
    );
    // And the barrier estimates agree to well under a kcal/mol.
    let band_barrier = neb.barrier / qemicore_common::units::HARTREE_PER_KCAL_MOL;
    let exact_barrier = (refined.energy.total - neb.images[0].energy)
        / qemicore_common::units::HARTREE_PER_KCAL_MOL;
    assert!(
        (band_barrier - exact_barrier).abs() < 0.5,
        "band barrier {band_barrier:.3} kcal/mol against the refined {exact_barrier:.3}"
    );
}

/// Without a climbing image the band **brackets** the saddle, and says so.
///
/// The barrier is then a lower bound rather than an estimate, which is exactly
/// the kind of number that gets quoted as though it were the other thing — so
/// the absence produces a warning rather than only a missing field.
///
/// # Why an even number of images
///
/// This reaction is symmetric, so with an *odd* number of interior images the
/// middle one lands on the saddle by construction and a plain band reaches it —
/// making the comparison vacuous rather than false. The default of seven does
/// exactly that, and the first version of this test measured two identical
/// barriers. Six leaves the saddle strictly between two images.
#[test]
fn a_band_without_a_climbing_image_warns_that_it_brackets() {
    let plain = band(r#","engine":{"neb":{"climbing":false,"images":6}}"#);
    let neb = block(&plain);
    assert!(neb.climbing.is_none());
    assert!(
        plain
            .warnings
            .iter()
            .any(|w| w.code == "NEB_NO_CLIMBING_IMAGE"),
        "{:?}",
        plain.warnings.iter().map(|w| &w.code).collect::<Vec<_>>()
    );

    let climbing = band(r#","engine":{"neb":{"images":6}}"#);
    assert!(
        neb.barrier < block(&climbing).barrier,
        "a bracketing band must under-report the barrier: {:.6} against {:.6}",
        neb.barrier,
        block(&climbing).barrier
    );
}

/// A second endpoint is required for a band and refused for anything else.
///
/// A whole molecule accepted and ignored is the largest instance of the failure
/// the engine block exists to prevent.
#[test]
fn the_second_endpoint_belongs_to_a_band_and_nothing_else() {
    let without = try_run(&format!(
        r#"{{"mol":{{"geom":{REACTANT:?},"mult":2}},
            "task":{{"prop":"neb"}},
            "method":{{"method":"UHF","basis":"STO-3G"}}}}"#
    ))
    .expect_err("a band without a product must be refused");
    assert_eq!(without.code(), "INVALID_INPUT");

    let misplaced = try_run(&format!(
        r#"{{"mol":{{"geom":{REACTANT:?},"mult":2}},
            "product":{{"geom":{PRODUCT:?},"mult":2}},
            "task":{{"prop":"energy"}},
            "method":{{"method":"UHF","basis":"STO-3G"}}}}"#
    ))
    .expect_err("a product on a single-point energy applies to nothing");
    assert_eq!(misplaced.code(), "INVALID_INPUT");
}

/// Endpoints that are not two states of one system are refused.
#[test]
fn mismatched_endpoints_are_refused() {
    let result = run(&format!(
        r#"{{"mol":{{"geom":{REACTANT:?},"mult":2}},
            "product":{{"geom":"2\nH2\nH 0 0 0\nH 0 0 0.74\n"}},
            "task":{{"prop":"neb"}},
            "method":{{"method":"UHF","basis":"STO-3G"}}}}"#
    ));
    assert_eq!(result.status, Status::Fail);
    assert_eq!(
        result.error.as_ref().expect("an error").code(),
        "INVALID_INPUT"
    );
}

/// The band settings are inside the job's identity, because they change where
/// the images end up.
#[test]
fn the_band_settings_are_inside_the_identity() {
    let id = |extra: &str, prop: &str| {
        let json = format!(
            r#"{{"mol":{{"geom":{REACTANT:?},"mult":2}},
                "product":{{"geom":{PRODUCT:?},"mult":2}},
                "task":{{"prop":"{prop}"}},
                "method":{{"method":"UHF","basis":"STO-3G"}}{extra}}}"#
        );
        let spec = JobSpec::from_json(&json).expect("spec");
        qemicore_workflow::settings::resolve(&spec)
            .map(|r| r.spec.content_hash().expect("hash").short())
    };
    let few = id(r#","engine":{"neb":{"images":5}}"#, "neb").expect("resolves");
    let many = id(r#","engine":{"neb":{"images":11}}"#, "neb").expect("resolves");
    assert_ne!(
        few, many,
        "two bands of different length are two calculations"
    );

    let climbing = id(r#","engine":{"neb":{"climbing":true}}"#, "neb").expect("resolves");
    let plain = id(r#","engine":{"neb":{"climbing":false}}"#, "neb").expect("resolves");
    assert_ne!(
        climbing, plain,
        "climbing changes the answer, not the display"
    );
}
