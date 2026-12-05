//! Does the reaction path connect the minima it should?
//!
//! # The question a saddle cannot answer about itself
//!
//! `tests/tests/saddle.rs` establishes that the `H3` structure is a first-order
//! saddle: one imaginary mode, symmetric, above the minimum. None of that says
//! which reaction it is the transition state *for*. A saddle sits between two
//! basins and nothing about its geometry identifies them.
//!
//! So the checks here are about the two ends of the path, and the sharpest of
//! them needs no reference value at all: the short bond at each endpoint must
//! equal the bond length of an independently optimized `H2`. If the path really
//! descended to `H2 + H`, those two numbers come out the same by two routes that
//! share nothing — one walks a reaction path, the other minimizes a diatomic.

use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::{JobSpec, OptSpec};
use qemicore_common::schema::result::{CalcResult, IrcBlock, Status};

const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

/// The `H3` saddle, converged by `task.prop = "saddle"` in a separate test and
/// pasted here so this file does not pay for the search.
const SADDLE: &str = "3\nH3 saddle\n\
     H 0.000000000000 0.000000000000 0.036830000000\n\
     H 0.000000000000 0.000000000000 0.950030000000\n\
     H 0.000000000000 0.000000000000 1.863230000000\n";

fn run(json: &str) -> CalcResult {
    let spec = JobSpec::from_json(json).expect("job spec");
    qemicore_workflow::execute(&Ctx::new(), &spec).expect("execution")
}

fn irc(geometry: &str) -> CalcResult {
    run(&format!(
        r#"{{"mol":{{"geom":{geometry:?},"mult":2}},
            "task":{{"prop":"irc"}},
            "method":{{"method":"UHF","basis":"STO-3G"}}}}"#
    ))
}

fn block(result: &CalcResult) -> &IrcBlock {
    result.irc.as_ref().expect("a reaction path")
}

fn short_path() -> CalcResult {
    run(&serde_json::json!({
        "mol":{"geom":SADDLE,"mult":2},
        "method":{"method":"UHF","basis":"STO-3G"},
        "task":{"prop":"irc"},
        "engine":{"irc":{"max_steps":3,"gradient_threshold":1e-12}}
    })
    .to_string())
}

fn refresh_spec(max_steps: u32, interval: u32) -> JobSpec {
    JobSpec::from_json(&serde_json::json!({
        "mol":{"geom":SADDLE,"mult":2},
        "method":{"method":"UHF","basis":"STO-3G"},
        "task":{"prop":"irc"},
        "engine":{"hessian_step":0.003,"irc":{"max_steps":max_steps,"recompute_hessian":interval}}
    }).to_string()).unwrap()
}

/// Rebuild the native reference directly, without a geometry text/unit round trip.
fn native_gradient(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    settings: qemicore_scf::ScfSettings,
) -> qemicore_common::Result<(f64, Vec<[f64; 3]>)> {
    let basis = qemicore_basis::BasisSet::build("STO-3G", mol)?;
    let engine = qemicore_ints::MdEngine::new();
    let independent = qemicore_scf::uhf::run_with(ctx, mol, &basis, &engine, settings, None)?;
    let gradient =
        qemicore_scf::grad::analytic::gradient_unrestricted(ctx, mol, &basis, &independent)?;
    Ok((independent.energy_total, gradient))
}

fn hydrogen_chain(geometry: &[[f64; 3]]) -> qemicore_mol::Molecule {
    use qemicore_mol::{Atom, Molecule, Point};
    let atoms = geometry
        .iter()
        .map(|p| Atom::new("H", Point::bohr(p[0], p[1], p[2])).unwrap())
        .collect();
    Molecule::new(atoms, 0, 2).unwrap()
}

#[test]
fn retained_hessians_match_independent_native_gradient_differences() {
    let mut spec = refresh_spec(3, 2);
    spec.engine.irc.as_mut().unwrap().retain_hessians = Some(true);
    let settings = qemicore_workflow::settings::resolve(&spec).unwrap().scf;
    let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    let path = block(&result);
    assert_eq!(path.retain_hessians, Some(true));
    for end in [&path.forward, &path.reverse] {
        let points = end.trajectory.as_ref().unwrap();
        for (index, point) in points.iter().enumerate() {
            assert_eq!(point.hessian.is_some(), index == 0 || index == 2);
            let Some(actual) = &point.hessian else {
                continue;
            };
            let mol = hydrogen_chain(&point.geometry);
            let expected = qemicore_opt::hessian::build(&Ctx::new(), &mol, 0.003, |ctx, moved| {
                // Rebuild independently from the exact retained Bohr geometry;
                // no text/unit round trip perturbs an SCF stencil point.
                native_gradient(ctx, moved, settings)
            })
            .unwrap();
            assert_eq!(actual.len(), 9);
            for (i, row) in actual.iter().enumerate() {
                assert_eq!(row.len(), 9);
                for (j, value) in row.iter().enumerate() {
                    assert!(
                        (value - expected.matrix.get(i, j)).abs() < 1e-10,
                        "point {index}, H[{i},{j}]: {value:.16e} vs {:.16e}",
                        expected.matrix.get(i, j)
                    );
                }
            }
        }
    }
    let restored: CalcResult =
        serde_json::from_value(serde_json::to_value(&result).unwrap()).unwrap();
    assert_eq!(restored.irc, result.irc);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("Retained Cartesian Hessians: `2`"));
    assert!(report.contains("Eh/bohr²") && report.contains("not a reaction-path Hamiltonian"));
}

#[test]
fn complete_hessians_cover_native_endpoints_without_changing_paths() {
    let mut spec = refresh_spec(3, 2);
    spec.engine.irc.as_mut().unwrap().retain_hessians = Some(true);
    let baseline = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    let settings = qemicore_workflow::settings::resolve(&spec).unwrap().scf;
    spec.engine.irc.as_mut().unwrap().complete_hessians = Some(true);
    spec.engine.irc.as_mut().unwrap().retain_hessians = Some(false);
    let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    assert_eq!(result.status, baseline.status);
    let path = block(&result);
    assert_eq!(path.complete_hessians, Some(true));
    assert_eq!(path.retain_hessians, Some(true));
    for end in [&path.forward, &path.reverse] {
        assert_eq!(
            end.hessian_completions,
            Some(end.steps - end.hessian_recomputations.unwrap())
        );
        for point in end.trajectory.as_ref().unwrap() {
            let actual = point.hessian.as_ref().unwrap();
            let mol = hydrogen_chain(&point.geometry);
            let expected = qemicore_opt::hessian::build(&Ctx::new(), &mol, 0.003, |ctx, moved| {
                native_gradient(ctx, moved, settings)
            })
            .unwrap();
            assert_eq!(actual.len(), 9);
            for (i, row) in actual.iter().enumerate() {
                assert_eq!(row.len(), 9);
                for (j, value) in row.iter().enumerate() {
                    assert!((value - expected.matrix.get(i, j)).abs() < 1e-10);
                }
            }
        }
    }
    let mut stripped = path.clone();
    stripped.complete_hessians = None;
    for (end, before) in [
        (&mut stripped.forward, &block(&baseline).forward),
        (&mut stripped.reverse, &block(&baseline).reverse),
    ] {
        end.hessian_completions = None;
        for (a, b) in end
            .trajectory
            .as_mut()
            .unwrap()
            .iter_mut()
            .zip(before.trajectory.as_ref().unwrap())
        {
            if b.hessian.is_none() {
                a.hessian = None;
            }
        }
    }
    assert_eq!(&stripped, block(&baseline));
    let restored: CalcResult =
        serde_json::from_value(serde_json::to_value(&result).unwrap()).unwrap();
    assert_eq!(restored.irc, result.irc);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("Complete Hessian coverage:"));
    assert!(report.contains("Hessians added after propagation: `2`"));
    assert!(report.contains("Retained Cartesian Hessians: `4`"));
    assert!(!report.contains("endpoints have no extra Hessian"));
}

#[test]
fn refined_endpoints_match_native_optimization_without_rewriting_paths() {
    let mut spec = refresh_spec(3, 2);
    spec.engine.irc.as_mut().unwrap().complete_hessians = Some(true);
    let baseline = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    // The shallow H + H2 separation needs 177 cycles to meet displacement
    // criteria. Increase the budget, keeping all compiled tolerances unchanged.
    spec.engine.irc.as_mut().unwrap().endpoint_opt = Some(OptSpec {
        max_cycles: Some(200),
        ..OptSpec::default()
    });
    let settings = qemicore_workflow::settings::resolve(&spec).unwrap();
    let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    assert!(result.error.is_none(), "{:?}", result.error);
    let path = block(&result);
    assert!(path.endpoint_opt.is_some());
    let mut stripped = path.clone();
    stripped.endpoint_opt = None;
    stripped.forward.refinement = None;
    stripped.reverse.refinement = None;
    assert_eq!(&stripped, block(&baseline));
    for end in [&path.forward, &path.reverse] {
        let r = end.refinement.as_ref().unwrap();
        assert!(r.converged && r.cycles > 0, "{r:?}");
        assert!(r.energy < end.energy);
        assert!((r.barrier - (path.transition_energy - r.energy)).abs() < 1e-14);
        let expected = qemicore_opt::run(
            &Ctx::new(),
            &hydrogen_chain(&end.geometry),
            settings.irc.unwrap().endpoint_opt.unwrap(),
            |ctx, mol| native_gradient(ctx, mol, settings.scf),
        )
        .unwrap();
        assert_eq!(r.energy.to_bits(), expected.energy.to_bits());
        assert_eq!(r.gradient, expected.gradient);
        assert_eq!(r.cycles, expected.cycles.len());
        let xyz: Vec<_> = expected
            .molecule
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect();
        assert_eq!(r.geometry, xyz);
        let (energy, gradient) =
            native_gradient(&Ctx::new(), &hydrogen_chain(&r.geometry), settings.scf).unwrap();
        assert!((energy - r.energy).abs() < 1e-12);
        for (a, b) in r.gradient.iter().flatten().zip(gradient.iter().flatten()) {
            assert!((a - b).abs() < 1e-12);
        }
    }
    let mut document = serde_json::to_value(&result).unwrap();
    document["irc"]["endpoint_opt"]["future_control"] = serde_json::json!(1);
    document["irc"]["forward"]["refinement"]["future_diagnostic"] = serde_json::json!(1);
    let roundtrip: CalcResult = serde_json::from_value(document).unwrap();
    assert_eq!(roundtrip.irc, result.irc);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("Separate endpoint refinement: converged"));
    assert!(report.contains("No minimum-character verification"));
}

#[test]
fn refinement_verification_matches_independent_native_frequencies() {
    let mut spec = refresh_spec(3, 2);
    let irc = spec.engine.irc.as_mut().unwrap();
    irc.complete_hessians = Some(true);
    irc.endpoint_opt = Some(OptSpec {
        max_cycles: Some(200),
        ..OptSpec::default()
    });
    let baseline = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    spec.engine
        .irc
        .as_mut()
        .unwrap()
        .endpoint_opt
        .as_mut()
        .unwrap()
        .verify = Some(true);
    let settings = qemicore_workflow::settings::resolve(&spec).unwrap();
    let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    assert!(result.error.is_none(), "{:?}", result.error);
    let path = block(&result);
    assert_eq!(path.endpoint_opt.as_ref().unwrap().verify, Some(true));
    let mut stripped = path.clone();
    stripped.endpoint_opt.as_mut().unwrap().verify = None;
    stripped.forward.refinement.as_mut().unwrap().verification = None;
    stripped.reverse.refinement.as_mut().unwrap().verification = None;
    assert_eq!(&stripped, block(&baseline));
    let mut mismatches = 0;
    for end in [&path.forward, &path.reverse] {
        let r = end.refinement.as_ref().unwrap();
        assert!(r.converged && r.cycles > 0);
        let mol = hydrogen_chain(&r.geometry);
        let h = qemicore_opt::hessian::build(&Ctx::new(), &mol, 0.003, |ctx, moved| {
            native_gradient(ctx, moved, settings.scf)
        })
        .unwrap();
        let modes = qemicore_opt::vibrations::run(&Ctx::new(), &mol, &h.matrix).unwrap();
        let v = r.verification.as_ref().unwrap();
        assert_eq!(v.expected, 0);
        assert_eq!(v.imaginary, modes.imaginary);
        assert_eq!(v.step.to_bits(), 0.003_f64.to_bits());
        for (a, b) in v.lowest_wavenumbers.iter().zip(&modes.wavenumbers) {
            assert!((a - b).abs() < 1e-8);
        }
        mismatches += usize::from(v.imaginary != 0);
    }
    assert_eq!(
        result
            .warnings
            .iter()
            .filter(|w| w.code == "IRC_REFINEMENT_CHARACTER")
            .count(),
        mismatches
    );
    let mut document = serde_json::to_value(&result).unwrap();
    document["irc"]["forward"]["refinement"]["verification"]["future_diagnostic"] =
        serde_json::json!(1);
    let roundtrip: CalcResult = serde_json::from_value(document).unwrap();
    assert_eq!(roundtrip.irc, result.irc);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("Refinement Hessian character:"));
    assert!(!report.contains("No minimum-character verification"));
}

#[test]
fn refinement_verification_identity_and_thread_repeatability() {
    let resolve = |s: &JobSpec| qemicore_workflow::settings::resolve(s).unwrap();
    let mut spec = refresh_spec(1, 1);
    spec.engine.irc.as_mut().unwrap().endpoint_opt = Some(OptSpec {
        max_force: Some(1e6),
        rms_force: Some(1e6),
        ..OptSpec::default()
    });
    let old_id = resolve(&spec).spec.content_hash().unwrap();
    spec.engine
        .irc
        .as_mut()
        .unwrap()
        .endpoint_opt
        .as_mut()
        .unwrap()
        .verify = Some(false);
    assert_eq!(resolve(&spec).spec.content_hash().unwrap(), old_id);
    assert!(
        resolve(&spec)
            .spec
            .engine
            .irc
            .unwrap()
            .endpoint_opt
            .unwrap()
            .verify
            .is_none()
    );
    spec.engine
        .irc
        .as_mut()
        .unwrap()
        .endpoint_opt
        .as_mut()
        .unwrap()
        .verify = Some(true);
    let enabled = resolve(&spec);
    let id = enabled.spec.content_hash().unwrap();
    assert_ne!(id, old_id);
    assert_eq!(resolve(&enabled.spec).spec.content_hash().unwrap(), id);
    let mut changed = spec.clone();
    changed.engine.hessian_step = Some(0.004);
    assert_ne!(resolve(&changed).spec.content_hash().unwrap(), id);
    let mut bad = serde_json::to_value(&spec).unwrap();
    bad["engine"]["irc"]["endpoint_opt"]["verify"] = serde_json::json!(1);
    assert!(JobSpec::from_json(&bad.to_string()).is_err());
    let mut reference = None;
    for threads in [1, 2, 4] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| qemicore_workflow::execute(&Ctx::new(), &spec).unwrap());
        assert_eq!(result.status, Status::Warn);
        assert_eq!(
            result
                .warnings
                .iter()
                .filter(|w| w.code == "IRC_REFINEMENT_CHARACTER")
                .count(),
            2
        );
        for end in [&block(&result).forward, &block(&result).reverse] {
            let r = end.refinement.as_ref().unwrap();
            assert!(r.converged && r.cycles == 0);
            let v = r.verification.as_ref().unwrap();
            assert_eq!((v.imaginary, v.expected), (1, 0));
            assert!(v.lowest_wavenumbers[0] < 0.0);
        }
        let actual = serde_json::to_value(block(&result)).unwrap();
        if let Some(expected) = &reference {
            assert_eq!(&actual, expected);
        } else {
            reference = Some(actual);
        }
    }
    let opt = spec
        .engine
        .irc
        .as_mut()
        .unwrap()
        .endpoint_opt
        .as_mut()
        .unwrap();
    opt.max_cycles = Some(1);
    opt.max_force = Some(1e-20);
    opt.rms_force = Some(1e-20);
    let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    for end in [&block(&result).forward, &block(&result).reverse] {
        let r = end.refinement.as_ref().unwrap();
        assert!(!r.converged && r.verification.is_none());
    }
    assert!(
        !result
            .warnings
            .iter()
            .any(|w| w.code == "IRC_REFINEMENT_CHARACTER")
    );
}

#[test]
fn refinement_controls_are_canonical_and_reject_unsupported_options() {
    let resolve = |s: &JobSpec| qemicore_workflow::settings::resolve(s).unwrap();
    let mut spec = refresh_spec(1, 1);
    let default = resolve(&spec).spec.content_hash().unwrap();
    spec.engine.irc.as_mut().unwrap().endpoint_opt = Some(OptSpec::default());
    let enabled = resolve(&spec);
    let id = enabled.spec.content_hash().unwrap();
    assert_ne!(id, default);
    assert_eq!(resolve(&enabled.spec).spec.content_hash().unwrap(), id);
    spec = enabled.spec;
    spec.engine
        .irc
        .as_mut()
        .unwrap()
        .endpoint_opt
        .as_mut()
        .unwrap()
        .max_cycles = Some(1);
    assert_ne!(resolve(&spec).spec.content_hash().unwrap(), id);
    let good = serde_json::to_value(&spec).unwrap();
    for (key, value) in [
        ("max_cycles", serde_json::json!(0)),
        ("max_force", serde_json::json!(0.0)),
        ("trust_radius", serde_json::json!(100.0)),
        ("constraints", serde_json::json!([])),
        ("follow", serde_json::json!(0)),
        ("recompute_hessian", serde_json::json!(1)),
    ] {
        let mut bad = good.clone();
        bad["engine"]["irc"]["endpoint_opt"][key] = value;
        let bad = JobSpec::from_json(&bad.to_string()).unwrap();
        assert!(qemicore_workflow::settings::resolve(&bad).is_err(), "{key}");
    }
    spec.task.prop = "energy".into();
    assert!(qemicore_workflow::settings::resolve(&spec).is_err());
    let legacy = short_path();
    let document = serde_json::to_value(&legacy).unwrap();
    assert!(document["irc"].get("endpoint_opt").is_none());
    assert!(document["irc"]["forward"].get("refinement").is_none());
    let old: CalcResult = serde_json::from_value(document).unwrap();
    assert_eq!(old.irc, legacy.irc);
    assert!(
        !qemicore_common::report::markdown::render(&old)
            .unwrap()
            .contains("Separate endpoint refinement:")
    );
}

#[test]
fn refinement_limits_and_zero_cycle_results_are_explicit_and_repeatable() {
    let mut spec = refresh_spec(1, 1);
    spec.engine.irc.as_mut().unwrap().endpoint_opt = Some(qemicore_common::schema::job::OptSpec {
        max_cycles: Some(1),
        ..Default::default()
    });
    let mut reference = None;
    for threads in [1, 2, 4] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| qemicore_workflow::execute(&Ctx::new(), &spec).unwrap());
        assert_eq!(result.status, Status::Warn);
        assert_eq!(
            result
                .warnings
                .iter()
                .filter(|w| w.code == "IRC_REFINEMENT_INCOMPLETE")
                .count(),
            2
        );
        for end in [&block(&result).forward, &block(&result).reverse] {
            let r = end.refinement.as_ref().unwrap();
            assert!(!r.converged);
            assert_eq!(r.cycles, 1);
        }
        let document = serde_json::to_string(block(&result)).unwrap();
        if let Some(expected) = &reference {
            assert_eq!(&document, expected);
        } else {
            reference = Some(document);
        }
        assert!(
            qemicore_common::report::markdown::render(&result)
                .unwrap()
                .contains("**not converged**")
        );
    }
    let opt = spec
        .engine
        .irc
        .as_mut()
        .unwrap()
        .endpoint_opt
        .as_mut()
        .unwrap();
    opt.max_force = Some(1e6);
    opt.rms_force = Some(1e6);
    let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    assert!(
        !result
            .warnings
            .iter()
            .any(|w| w.code == "IRC_REFINEMENT_INCOMPLETE")
    );
    for end in [&block(&result).forward, &block(&result).reverse] {
        let r = end.refinement.as_ref().unwrap();
        assert!(r.converged);
        assert_eq!(r.cycles, 0);
        assert_eq!(r.geometry, end.geometry);
        assert_eq!(
            [r.max_displacement, r.rms_displacement, r.energy_change].map(f64::to_bits),
            [0.0_f64.to_bits(); 3]
        );
    }
}

#[test]
fn complete_hessian_policy_is_canonical_and_backward_compatible() {
    let resolve = |spec: &JobSpec| qemicore_workflow::settings::resolve(spec).unwrap();
    let mut spec = refresh_spec(1, 1);
    spec.engine.irc.as_mut().unwrap().recompute_hessian = None;
    let default = resolve(&spec).spec.content_hash().unwrap();
    spec.engine.irc.as_mut().unwrap().complete_hessians = Some(false);
    let disabled = resolve(&spec);
    assert_eq!(disabled.spec.content_hash().unwrap(), default);
    assert!(
        disabled
            .spec
            .engine
            .irc
            .as_ref()
            .unwrap()
            .complete_hessians
            .is_none()
    );
    spec.engine.irc.as_mut().unwrap().complete_hessians = Some(true);
    let enabled = resolve(&spec);
    assert_eq!(enabled.irc.unwrap().complete_hessians, Some(0.003));
    assert!(enabled.irc.unwrap().retain_hessians);
    let id = enabled.spec.content_hash().unwrap();
    assert_ne!(id, default);
    assert_eq!(resolve(&enabled.spec).spec.content_hash().unwrap(), id);
    for retain in [None, Some(false), Some(true)] {
        spec.engine.irc.as_mut().unwrap().retain_hessians = retain;
        assert_eq!(resolve(&spec).spec.content_hash().unwrap(), id);
    }
    spec.engine.hessian_step = Some(0.004);
    assert_ne!(resolve(&spec).spec.content_hash().unwrap(), id);
    spec.engine.hessian_step = Some(0.0);
    assert!(qemicore_workflow::settings::resolve(&spec).is_err());
    spec.engine.hessian_step = Some(0.003);
    spec.task.prop = "energy".into();
    assert!(qemicore_workflow::settings::resolve(&spec).is_err());
    let mut bad = serde_json::to_value(&spec).unwrap();
    bad["engine"]["irc"]["complete_hessians"] = serde_json::json!(1);
    assert!(JobSpec::from_json(&bad.to_string()).is_err());
    let old = short_path();
    let document = serde_json::to_value(&old).unwrap();
    assert!(document["irc"].get("complete_hessians").is_none());
    for direction in ["forward", "reverse"] {
        assert!(
            document["irc"][direction]
                .get("hessian_completions")
                .is_none()
        );
    }
    let legacy: CalcResult = serde_json::from_value(document).unwrap();
    assert_eq!(legacy.irc, old.irc);
    assert!(
        !qemicore_common::report::markdown::render(&legacy)
            .unwrap()
            .contains("Complete Hessian coverage:")
    );
}

#[test]
fn hessian_retention_defaults_identity_and_legacy_results_are_explicit() {
    let resolve = |spec: &JobSpec| qemicore_workflow::settings::resolve(spec).unwrap();
    let mut spec = refresh_spec(1, 1);
    spec.engine.irc.as_mut().unwrap().recompute_hessian = None;
    let default = resolve(&spec).spec.content_hash().unwrap();
    spec.engine.irc.as_mut().unwrap().retain_hessians = Some(false);
    let disabled = resolve(&spec);
    assert_eq!(disabled.spec.content_hash().unwrap(), default);
    assert!(
        disabled
            .spec
            .engine
            .irc
            .as_ref()
            .unwrap()
            .retain_hessians
            .is_none()
    );
    spec.engine.irc.as_mut().unwrap().retain_hessians = Some(true);
    let enabled = resolve(&spec);
    let id = enabled.spec.content_hash().unwrap();
    assert_ne!(id, default);
    assert_eq!(resolve(&enabled.spec).spec.content_hash().unwrap(), id);
    let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    let mut document = serde_json::to_value(&result).unwrap();
    document["irc"]
        .as_object_mut()
        .unwrap()
        .remove("retain_hessians");
    for direction in ["forward", "reverse"] {
        let points = document["irc"][direction]["trajectory"]
            .as_array_mut()
            .unwrap();
        assert!(points[0].get("hessian").is_some());
        assert!(points[1].get("hessian").is_none());
        points[0].as_object_mut().unwrap().remove("hessian");
    }
    let legacy: CalcResult = serde_json::from_value(document).unwrap();
    assert!(block(&legacy).retain_hessians.is_none());
    assert!(
        block(&legacy)
            .forward
            .trajectory
            .as_ref()
            .unwrap()
            .iter()
            .all(|p| p.hessian.is_none())
    );
    let rendered = qemicore_common::report::markdown::render(&legacy).unwrap();
    assert!(!rendered.contains("Retained Cartesian Hessians:"));
    spec.task.prop = "energy".into();
    assert!(qemicore_workflow::settings::resolve(&spec).is_err());
    let mut bad = serde_json::to_value(&spec).unwrap();
    bad["engine"]["irc"]["retain_hessians"] = serde_json::json!(1);
    assert!(JobSpec::from_json(&bad.to_string()).is_err());
}

#[test]
fn native_refreshed_paths_reach_mirror_basins_and_report_actual_work() {
    let result = qemicore_workflow::execute(&Ctx::new(), &refresh_spec(100, 2)).unwrap();
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    let path = block(&result);
    assert_eq!(path.recompute_hessian, Some(2));
    assert_eq!(path.step.to_bits(), 0.003_f64.to_bits());
    assert!(path.connects);
    for end in [&path.forward, &path.reverse] {
        assert!(end.reached_basin && end.barrier > 0.0);
        assert_eq!(end.hessian_recomputations, Some((end.steps - 1) / 2));
        assert!(end.hessian_recomputations.unwrap() > 0);
        assert_eq!(end.trajectory.as_ref().unwrap().len(), end.steps + 1);
    }
    let (fa, fb) = bonds(&path.forward.geometry);
    let (ra, rb) = bonds(&path.reverse.geometry);
    assert!((fa - rb).abs() < 5e-3 && (fb - ra).abs() < 5e-3);
    assert!((fa - fb).abs() > 0.5);
    assert!((path.forward.barrier - path.reverse.barrier).abs() < 1e-6);
    let restored: CalcResult =
        serde_json::from_value(serde_json::to_value(&result).unwrap()).unwrap();
    assert_eq!(restored.irc, result.irc);
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("Hessian recomputation every `2`"));
    assert!(report.contains("Fresh Hessians after leaving the saddle:"));
}

#[test]
fn refresh_identity_defaults_and_refusals_are_explicit() {
    let resolve = |spec: &JobSpec| qemicore_workflow::settings::resolve(spec).unwrap();
    let mut spec = refresh_spec(3, 1);
    let enabled = resolve(&spec);
    let id = enabled.spec.content_hash().unwrap();
    assert_eq!(resolve(&enabled.spec).spec.content_hash().unwrap(), id);
    assert_eq!(
        enabled
            .irc
            .unwrap()
            .recompute_hessian
            .unwrap()
            .step
            .to_bits(),
        0.003_f64.to_bits()
    );
    spec.engine.irc.as_mut().unwrap().recompute_hessian = Some(2);
    assert_ne!(resolve(&spec).spec.content_hash().unwrap(), id);
    spec.engine.irc.as_mut().unwrap().recompute_hessian = Some(1);
    spec.engine.hessian_step = Some(0.004);
    assert_ne!(resolve(&spec).spec.content_hash().unwrap(), id);
    spec.engine.irc.as_mut().unwrap().recompute_hessian = Some(0);
    assert!(qemicore_workflow::settings::resolve(&spec).is_err());
    spec.engine.irc.as_mut().unwrap().recompute_hessian = Some(1);
    spec.task.prop = "energy".into();
    assert!(qemicore_workflow::settings::resolve(&spec).is_err());

    let mut old = refresh_spec(3, 1);
    old.engine.irc.as_mut().unwrap().recompute_hessian = None;
    let resolved = resolve(&old);
    assert!(resolved.irc.unwrap().recompute_hessian.is_none());
    let document = serde_json::to_value(&resolved.spec).unwrap();
    assert!(document["engine"]["irc"].get("recompute_hessian").is_none());
    let mut result = serde_json::to_value(short_path()).unwrap();
    assert!(result["irc"].get("recompute_hessian").is_none());
    for direction in ["forward", "reverse"] {
        assert!(
            result["irc"][direction]
                .get("hessian_recomputations")
                .is_none()
        );
        result["irc"][direction]
            .as_object_mut()
            .unwrap()
            .remove("trajectory");
    }
    let legacy: CalcResult = serde_json::from_value(result).unwrap();
    assert!(block(&legacy).recompute_hessian.is_none());
}

#[test]
fn refreshed_trajectories_are_bitwise_repeatable_and_skip_unused_refreshes() {
    let mut reference = None;
    let mut spec = refresh_spec(3, 1);
    spec.engine.irc.as_mut().unwrap().complete_hessians = Some(true);
    for threads in [1, 2, 4] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| qemicore_workflow::execute(&Ctx::new(), &spec).unwrap());
        let path = block(&result);
        for end in [&path.forward, &path.reverse] {
            assert_eq!(end.steps, 3);
            assert_eq!(end.hessian_recomputations, Some(2));
            assert_eq!(end.hessian_completions, Some(1));
            assert_eq!(
                end.trajectory
                    .as_ref()
                    .unwrap()
                    .iter()
                    .filter(|p| p.hessian.is_some())
                    .count(),
                4
            );
        }
        let bits: Vec<_> = [&path.forward, &path.reverse]
            .into_iter()
            .flat_map(|end| end.trajectory.as_ref().unwrap())
            .flat_map(|p| {
                p.geometry
                    .iter()
                    .flatten()
                    .copied()
                    .chain([p.energy, p.arclength, p.gradient_norm])
                    .chain(p.hessian.iter().flatten().flatten().copied())
                    .chain(p.gradient.as_ref().unwrap().iter().flatten().copied())
            })
            .map(f64::to_bits)
            .collect();
        if let Some(expected) = &reference {
            assert_eq!(&bits, expected);
        } else {
            reference = Some(bits);
        }
    }
    for (max_steps, interval) in [(1, 1), (3, 8)] {
        let result =
            qemicore_workflow::execute(&Ctx::new(), &refresh_spec(max_steps, interval)).unwrap();
        for end in [&block(&result).forward, &block(&result).reverse] {
            assert_eq!(end.hessian_recomputations, Some(0));
        }
    }
}

#[test]
fn retained_points_match_independent_native_gradient_jobs() {
    let result = short_path();
    assert_eq!(result.status, Status::Warn, "{:?}", result.error);
    assert!(result.warnings.iter().any(|w| w.code == "IRC_INCOMPLETE"));
    let path = block(&result);
    let mass =
        qemicore_mol::element::mass(1).unwrap() * qemicore_common::units::ELECTRON_MASSES_PER_U;
    for end in [&path.forward, &path.reverse] {
        assert!(!end.reached_basin);
        assert_eq!(end.steps, 3);
        let points = end.trajectory.as_ref().unwrap();
        assert_eq!(points.len(), 4);
        assert_eq!(points[0].arclength.to_bits(), 0.0_f64.to_bits());
        assert_eq!(points[0].energy.to_bits(), path.transition_energy.to_bits());
        let last = points.last().unwrap();
        assert_eq!(last.geometry, end.geometry);
        assert_eq!(last.energy.to_bits(), end.energy.to_bits());
        assert_eq!(last.arclength.to_bits(), end.arclength.to_bits());
        for point in points {
            let mut geometry = String::new();
            for (symbol, p) in end.symbols.iter().zip(&point.geometry) {
                writeln!(
                    geometry,
                    "{symbol} {:.16} {:.16} {:.16}",
                    p[0] / BOHR_PER_ANGSTROM,
                    p[1] / BOHR_PER_ANGSTROM,
                    p[2] / BOHR_PER_ANGSTROM
                )
                .unwrap();
            }
            let independent = run(&serde_json::json!({
                "mol":{"geom":geometry,"mult":2},
                "method":{"method":"UHF","basis":"STO-3G"},
                "task":{"prop":"gradient"}
            })
            .to_string());
            assert!(independent.error.is_none());
            assert!((independent.energy.total - point.energy).abs() < 1e-12);
            // The axial H3 gradient has no rotation component. Remove the
            // common translation explicitly, without the solver's projector.
            let g = &independent.gradient.unwrap().components;
            let retained = point.gradient.as_ref().unwrap();
            assert_eq!(retained.len(), end.symbols.len());
            // Vector-level comparisons use the exact saved geometry. The
            // text/unit round trip above can perturb SCF stopping at the last bits.
            let (_, reference) = native_gradient(
                &Ctx::new(),
                &hydrogen_chain(&point.geometry),
                qemicore_scf::ScfSettings::default(),
            )
            .unwrap();
            for (actual, expected) in retained.iter().flatten().zip(reference.iter().flatten()) {
                assert!((actual - expected).abs() < 1e-12);
            }
            let mean: [f64; 3] =
                std::array::from_fn(|axis| g.iter().map(|v| v[axis]).sum::<f64>() / 3.0);
            let norm = (g
                .iter()
                .flat_map(|v| (0..3).map(move |axis| (v[axis] - mean[axis]).powi(2) / mass))
                .sum::<f64>())
            .sqrt();
            assert!((norm - point.gradient_norm).abs() < 1e-12);
        }
        for pair in points.windows(2) {
            let distance = pair[1]
                .geometry
                .iter()
                .flatten()
                .zip(pair[0].geometry.iter().flatten())
                .map(|(a, b)| mass * (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!((pair[1].arclength - pair[0].arclength - distance).abs() < 1e-12);
        }
    }
    assert_eq!(
        path.forward.trajectory.as_ref().unwrap()[0],
        path.reverse.trajectory.as_ref().unwrap()[0]
    );
}

#[test]
fn gradient_json_is_optional_for_legacy_paths_and_reports_actual_availability() {
    let result = short_path();
    let rendered = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(rendered.contains("Cartesian energy gradients: `4` points in Eh/bohr"));
    assert!(rendered.contains("dE/dx, not forces"));
    let mut document = serde_json::to_value(&result).unwrap();
    for direction in ["forward", "reverse"] {
        for point in document["irc"][direction]["trajectory"]
            .as_array_mut()
            .unwrap()
        {
            assert!(point.as_object_mut().unwrap().remove("gradient").is_some());
        }
    }
    let old: CalcResult = serde_json::from_value(document.clone()).unwrap();
    assert!(
        block(&old)
            .forward
            .trajectory
            .as_ref()
            .unwrap()
            .iter()
            .all(|p| p.gradient.is_none())
    );
    assert_eq!(serde_json::to_value(&old).unwrap(), document);
    assert!(
        !qemicore_common::report::markdown::render(&old)
            .unwrap()
            .contains("Cartesian energy gradients:")
    );
    // Mixed-version data is reported by actual presence, not trajectory length.
    document["irc"]["forward"]["trajectory"][0]["gradient"] = serde_json::json!(vec![[0.0; 3]; 3]);
    let mixed: CalcResult = serde_json::from_value(document).unwrap();
    let rendered = qemicore_common::report::markdown::render(&mixed).unwrap();
    assert!(rendered.contains("Cartesian energy gradients: `1` points"));
    assert!(!rendered.contains("Cartesian energy gradients: `4` points"));
}

#[test]
fn trajectory_json_is_additive_and_reports_are_self_contained() {
    let result = short_path();
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("Retained trajectory: `4` evaluated points"));
    assert!(report.contains("\"gradient_norm\"") && report.contains("\"trajectory\""));
    let mut document = serde_json::to_value(&result).unwrap();
    let restored: CalcResult = serde_json::from_value(document.clone()).unwrap();
    assert_eq!(restored.irc, result.irc);
    for direction in ["forward", "reverse"] {
        document["irc"][direction]
            .as_object_mut()
            .unwrap()
            .remove("trajectory");
    }
    let legacy: CalcResult = serde_json::from_value(document).unwrap();
    let path = block(&legacy);
    assert!(path.forward.trajectory.is_none() && path.reverse.trajectory.is_none());
    let serialized = serde_json::to_value(&legacy).unwrap();
    assert!(serialized["irc"]["forward"].get("trajectory").is_none());
    let rendered = qemicore_common::report::markdown::render(&legacy).unwrap();
    assert!(!rendered.contains("Retained trajectory:"));
}

#[test]
fn retained_paths_are_bitwise_repeatable_across_thread_counts() {
    let mut reference = None;
    for threads in [1, 2, 4] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(short_path);
        let path = block(&result);
        let bits: Vec<_> = [&path.forward, &path.reverse]
            .into_iter()
            .flat_map(|end| end.trajectory.as_ref().unwrap())
            .flat_map(|p| {
                p.geometry
                    .iter()
                    .flatten()
                    .copied()
                    .chain([p.energy, p.arclength, p.gradient_norm])
                    .chain(p.gradient.as_ref().unwrap().iter().flatten().copied())
            })
            .map(f64::to_bits)
            .collect();
        if let Some(expected) = &reference {
            assert_eq!(&bits, expected);
        } else {
            reference = Some(bits);
        }
    }
}

/// Bond lengths along the chain, in Angstrom.
fn bonds(geometry: &[[f64; 3]]) -> (f64, f64) {
    let z: Vec<f64> = geometry.iter().map(|p| p[2] / BOHR_PER_ANGSTROM).collect();
    ((z[1] - z[0]).abs(), (z[2] - z[1]).abs())
}

/// The path connects two distinct structures, and they are mirror images.
///
/// The mirror relation is not imposed anywhere: the integrator follows the
/// gradient and knows nothing about the symmetry of the surface. Forward ending
/// with the first bond long and the second short, and reverse ending the other
/// way round with the *same two lengths*, is a statement about the path.
#[test]
fn the_path_connects_two_mirror_image_structures() {
    let result = irc(SADDLE);
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    let path = block(&result);

    assert!(path.connects, "the two ends must be distinct structures");
    assert!(path.forward.reached_basin && path.reverse.reached_basin);
    assert!(
        path.transition_wavenumber < 0.0,
        "the mode descended must be the unstable one"
    );

    let (fa, fb) = bonds(&path.forward.geometry);
    let (ra, rb) = bonds(&path.reverse.geometry);
    assert!(
        (fa - rb).abs() < 5e-3 && (fb - ra).abs() < 5e-3,
        "forward ({fa:.4}, {fb:.4}) is not the mirror of reverse ({ra:.4}, {rb:.4})"
    );
    // And each end really is a well rather than the saddle it started from.
    assert!(
        (fa - fb).abs() > 0.5,
        "the endpoint is still near the symmetric saddle: {fa:.4} against {fb:.4}"
    );
}

/// **The sharpest check, and it needs no reference value.**
///
/// The short bond at each endpoint must equal the bond length of an
/// independently optimized `H2`. Two routes that share nothing — one walks a
/// mass-weighted reaction path from a saddle, the other minimizes a diatomic —
/// agreeing is evidence the path descended to a real product rather than
/// somewhere plausible.
#[test]
fn the_path_ends_at_a_real_hydrogen_molecule() {
    let path = irc(SADDLE);
    let path = block(&path);
    let (long, short) = bonds(&path.forward.geometry);
    assert!(long > short, "one bond breaks and the other forms");

    let diatomic = run(r#"{"mol":{"geom":"2\nH2\nH 0 0 0\nH 0 0 0.75\n"},
            "task":{"prop":"optimize"},
            "method":{"method":"UHF","basis":"STO-3G"}}"#);
    let optimized = diatomic.opt.as_ref().expect("an optimization");
    let reference = (optimized.geometry[1][2] - optimized.geometry[0][2]).abs() / BOHR_PER_ANGSTROM;

    assert!(
        (short - reference).abs() < 5e-3,
        "the path's product bond is {short:.5} Angstrom against an independently \
         optimized H2 at {reference:.5}"
    );
    // And the atom that left is far away, not merely somewhat longer.
    assert!(
        long > 2.0 * reference,
        "the departing atom is only {long:.4} Angstrom away"
    );
}

/// The barrier is the same from both sides, because the surface is symmetric,
/// and it is positive.
///
/// A barrier is what the whole chain exists to produce, and it is the first
/// number here that a chemist would quote.
#[test]
fn the_barrier_is_positive_and_symmetric() {
    let result = irc(SADDLE);
    let path = block(&result);
    assert!(path.forward.barrier > 0.0, "a saddle lies above its basins");
    assert!(
        (path.forward.barrier - path.reverse.barrier).abs() < 1e-6,
        "a symmetric reaction has one barrier: {:.8} against {:.8}",
        path.forward.barrier,
        path.reverse.barrier
    );
    // Hartree-Fock has no correlation and overestimates this barrier badly, so
    // the band is wide on purpose: what is asserted is that a barrier of a
    // plausible magnitude came out, not that it is accurate.
    let kcal = path.forward.barrier / qemicore_common::units::HARTREE_PER_KCAL_MOL;
    assert!(
        (5.0..60.0).contains(&kcal),
        "the barrier is {kcal:.1} kcal/mol, outside any plausible band"
    );
}

/// A structure that is not a saddle has no reaction path, and is refused rather
/// than descending an arbitrary mode.
#[test]
fn a_minimum_has_no_reaction_path() {
    let result = irc("3\nstretched\nH 0.0 0.0 0.0\nH 0.0 0.0 0.72\nH 0.0 0.0 3.5\n");
    assert_eq!(result.status, Status::Fail);
    assert_eq!(
        result.error.as_ref().expect("an error").code(),
        "NUMERIC",
        "a structure with no unstable mode cannot start a path"
    );
}

/// A path started somewhere that is not stationary warns, because the unstable
/// mode of such a point is not a reaction coordinate.
#[test]
fn a_non_stationary_start_warns() {
    // The saddle with the middle atom shifted well off centre.
    let result = irc("3\noff\nH 0.0 0.0 0.0\nH 0.0 0.0 0.80\nH 0.0 0.0 1.83\n");
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "IRC_NOT_STATIONARY"),
        "{:?}",
        result.warnings.iter().map(|w| &w.code).collect::<Vec<_>>()
    );
}

/// A short step does not end the path beside the saddle.
///
/// One step off a saddle the gradient is small because the saddle is
/// stationary. The follower used to compare it with the basin threshold at
/// once, stop, and report `reached_basin` on both sides: a path of three points
/// a few µEh below the saddle, read as two minima. A direction now arrives only
/// after its gradient has been above the threshold, so the same step walks on
/// until it is in a well or out of steps.
#[test]
fn a_short_step_does_not_stop_beside_the_saddle() {
    let reference = irc(SADDLE);
    let wells = block(&reference);
    let short = run(&serde_json::json!({
        "mol":{"geom":SADDLE,"mult":2},
        "method":{"method":"UHF","basis":"STO-3G"},
        "task":{"prop":"irc"},
        "engine":{"irc":{"arclength":0.5,"max_steps":400}}
    })
    .to_string());
    assert_eq!(short.status, Status::Ok, "{:?}", short.error);
    let path = block(&short);
    for (end, well) in [
        (&path.forward, &wells.forward),
        (&path.reverse, &wells.reverse),
    ] {
        assert!(end.steps > 1, "stopped after one step: {} steps", end.steps);
        assert!(
            end.reached_basin,
            "a tenth of the default step still reaches the well"
        );
        // The same well as the default step finds, not the saddle region. Two
        // step lengths stop at slightly different points of a flat exit valley.
        assert!(
            (end.energy - well.energy).abs() < 1e-3,
            "end {} against the well at {}",
            end.energy,
            well.energy
        );
        assert!(
            path.transition_energy - end.energy > 1e-3,
            "the end is below the saddle"
        );
    }
}

/// The arclength is inside an IRC job's identity, because it decides which path
/// is walked and not merely how finely a fixed one is sampled.
/// For each step after the first of one direction: the fraction of the
/// point's gradient that lies across the radius from the step's pivot (a
/// half-step down the previous point's gradient). Zero is Gonzalez and
/// Schlegel's condition. Collinear `H3` moves along `z` with equal masses, so
/// the mass-weighted vectors are the Cartesian ones up to one factor.
fn across_radius(end: &qemicore_common::schema::result::IrcEndpoint, arclength: f64) -> Vec<f64> {
    let root = (qemicore_mol::element::mass(1).unwrap()
        * qemicore_common::units::ELECTRON_MASSES_PER_U)
        .sqrt();
    let length = |v: [f64; 3]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let points = end.trajectory.as_ref().unwrap();
    points[1..]
        .windows(2)
        .map(|pair| {
            let position = |i: usize| [0, 1, 2].map(|a| root * pair[i].geometry[a][2]);
            let gradient =
                |i: usize| [0, 1, 2].map(|a| pair[i].gradient.as_ref().unwrap()[a][2] / root);
            let (start, downhill) = (position(0), gradient(0));
            let (arrived, there) = (position(1), gradient(1));
            let scale = 0.5 * arclength / length(downhill);
            let radius = [0, 1, 2].map(|a| arrived[a] - (start[a] - scale * downhill[a]));
            assert!(
                (length(radius) - 0.5 * arclength).abs() < 1e-6 * arclength,
                "a step must land on its sphere: {} vs {}",
                length(radius),
                0.5 * arclength
            );
            let along: f64 = (0..3).map(|a| there[a] * radius[a]).sum::<f64>() / length(radius);
            let across = [0, 1, 2].map(|a| there[a] - along * radius[a] / length(radius));
            length(across) / length(there)
        })
        .collect()
}

/// A six-step `H3` path job, with `engine.irc.corrector` when one is given.
fn corrector_spec(corrector: Option<serde_json::Value>) -> JobSpec {
    let mut irc = serde_json::json!({"max_steps": 6, "gradient_threshold": 1e-12});
    if let Some(c) = corrector {
        irc["corrector"] = c;
    }
    JobSpec::from_json(
        &serde_json::json!({
            "mol":{"geom":SADDLE,"mult":2},
            "method":{"method":"UHF","basis":"STO-3G"},
            "task":{"prop":"irc"},
            "engine":{"irc":irc}
        })
        .to_string(),
    )
    .unwrap()
}

/// Gonzalez and Schlegel's corrector is the default: a job without the block
/// and one with an empty block resolve to the same controls and identity,
/// written out; either control is identity-bearing; a zero budget is the
/// predictor alone, a different path with its own identity; and the block is
/// refused where it cannot apply.
#[test]
fn the_corrector_is_the_default_and_identity_bearing() {
    let spec = corrector_spec;
    let resolve = |spec: &JobSpec| qemicore_workflow::settings::resolve(spec).unwrap();

    let plain = resolve(&spec(None));
    assert_eq!(
        plain.irc.unwrap().corrector,
        Some(qemicore_opt::irc::Corrector::default())
    );
    let written = serde_json::to_value(&plain.spec).unwrap()["engine"]["irc"]["corrector"].clone();
    assert_eq!(
        written,
        serde_json::json!({"max_iterations": 8, "tolerance": 1e-3})
    );
    let id = plain.spec.content_hash().unwrap();
    assert_eq!(resolve(&plain.spec).spec.content_hash().unwrap(), id);
    for same in [
        serde_json::json!({}),
        serde_json::json!({"max_iterations": 8, "tolerance": 1e-3}),
    ] {
        assert_eq!(resolve(&spec(Some(same))).spec.content_hash().unwrap(), id);
    }
    for other in [
        serde_json::json!({"max_iterations": 9}),
        serde_json::json!({"tolerance": 1e-4}),
    ] {
        assert_ne!(resolve(&spec(Some(other))).spec.content_hash().unwrap(), id);
    }

    let predictor = resolve(&spec(Some(serde_json::json!({"max_iterations": 0}))));
    assert!(predictor.irc.unwrap().corrector.is_none());
    let written =
        serde_json::to_value(&predictor.spec).unwrap()["engine"]["irc"]["corrector"].clone();
    assert_eq!(written, serde_json::json!({"max_iterations": 0}));
    let predictor_id = predictor.spec.content_hash().unwrap();
    assert_ne!(predictor_id, id);
    assert_eq!(
        resolve(&predictor.spec).spec.content_hash().unwrap(),
        predictor_id
    );

    for bad in [
        serde_json::json!({"tolerance": 0.0}),
        serde_json::json!({"tolerance": 1.0}),
    ] {
        assert!(qemicore_workflow::settings::resolve(&spec(Some(bad))).is_err());
    }
    assert!(
        JobSpec::from_json(
            &serde_json::json!({
                "mol":{"geom":SADDLE,"mult":2},
                "method":{"method":"UHF","basis":"STO-3G"},
                "task":{"prop":"irc"},
                "engine":{"irc":{"corrector":{"iterations": 3}}}
            })
            .to_string()
        )
        .is_err()
    );
    let mut elsewhere = spec(Some(serde_json::json!({})));
    elsewhere.task.prop = "energy".into();
    assert!(qemicore_workflow::settings::resolve(&elsewhere).is_err());
}

/// On the real surface the corrector does what defines it: the gradient at
/// each point lies along the radius from that step's pivot, where the
/// predictor alone leaves it across. The result and the report say what was
/// spent; a predictor-only result carries none of the corrector's fields and
/// reads like one written before there was a corrector; and the default job
/// is a corrected path.
#[test]
fn the_corrector_puts_the_gradient_along_the_radius_and_is_reported() {
    let spec = corrector_spec;
    let predicted = qemicore_workflow::execute(
        &Ctx::new(),
        &spec(Some(serde_json::json!({"max_iterations": 0}))),
    )
    .unwrap();
    let default = qemicore_workflow::execute(&Ctx::new(), &spec(None)).unwrap();
    let controls = block(&default).corrector.as_ref().expect("on by default");
    assert_eq!(controls.max_iterations, 8);
    assert_eq!(controls.tolerance.to_bits(), 1e-3_f64.to_bits());
    assert!(
        !default
            .warnings
            .iter()
            .any(|w| w.code == "IRC_CORRECTOR_UNCONVERGED")
    );
    for end in [&block(&default).forward, &block(&default).reverse] {
        assert_eq!(end.corrector_unconverged, Some(0));
        assert!(end.corrector_evaluations.unwrap() >= 1);
        let across = across_radius(end, block(&default).arclength);
        assert!(across.iter().all(|a| *a < 2e-2), "{across:?}");
    }
    let corrected = qemicore_workflow::execute(
        &Ctx::new(),
        &spec(Some(
            serde_json::json!({"max_iterations": 20, "tolerance": 1e-6}),
        )),
    )
    .unwrap();
    let document = serde_json::to_value(&predicted).unwrap();
    assert!(document["irc"].get("corrector").is_none());
    for direction in ["forward", "reverse"] {
        for field in ["corrector_evaluations", "corrector_unconverged"] {
            assert!(document["irc"][direction].get(field).is_none());
        }
    }
    let legacy: CalcResult = serde_json::from_value(document).unwrap();
    assert_eq!(legacy.irc, predicted.irc);
    assert!(
        qemicore_common::report::markdown::render(&predicted)
            .unwrap()
            .contains("Gonzalez-Schlegel predictor, no corrector iterations")
    );

    let path = block(&corrected);
    let settings = path.corrector.as_ref().expect("resolved corrector");
    assert_eq!(settings.max_iterations, 20);
    assert_eq!(settings.tolerance.to_bits(), 1e-6_f64.to_bits());
    let report = qemicore_common::report::markdown::render(&corrected).unwrap();
    assert!(report.contains(
        "Gonzalez-Schlegel corrector: up to `20` iterations per path step, ending below `1e-6` \
         of the arclength. Corrector gradients beyond the one per step: `28`; steps that did \
         not reach the tolerance: `0`. Corrector geometries are not trajectory points."
    ));
    let restored: CalcResult =
        serde_json::from_value(serde_json::to_value(&corrected).unwrap()).unwrap();
    assert_eq!(restored.irc, corrected.irc);
    let arclength = path.arclength;
    for (plain, fixed) in [
        (&block(&predicted).forward, &path.forward),
        (&block(&predicted).reverse, &path.reverse),
    ] {
        assert_eq!(fixed.steps, 6);
        assert_eq!(fixed.trajectory.as_ref().unwrap().len(), 7);
        assert_eq!(fixed.corrector_unconverged, Some(0));
        let spent = fixed.corrector_evaluations.expect("counted");
        let before = across_radius(plain, arclength);
        let after = across_radius(fixed, arclength);
        // Measured 2026-11-30: 14 corrector gradients a branch; the predictor
        // leaves 0.02 to 0.59 of the gradient across the radius, the
        // corrector at most 3e-6.
        let worst = |v: &[f64]| v.iter().copied().fold(0.0_f64, f64::max);
        assert!(spent >= 1, "a bending path needs corrections");
        assert!(worst(&after) < 1e-4, "{after:?}");
        assert!(
            worst(&before) > 10.0 * worst(&after),
            "{before:?} {after:?}"
        );
    }
}

#[test]
fn the_path_settings_are_inside_the_identity() {
    let id = |extra: &str, prop: &str| {
        let mut geometry = String::new();
        writeln!(geometry, "3\nH3\nH 0 0 0\nH 0 0 0.95\nH 0 0 1.90").expect("format");
        let json = format!(
            r#"{{"mol":{{"geom":{:?},"mult":2}},
                "task":{{"prop":"{prop}"}},
                "method":{{"method":"UHF","basis":"STO-3G"}}{extra}}}"#,
            format!("{geometry}\n")
        );
        let spec = JobSpec::from_json(&json).expect("spec");
        qemicore_workflow::settings::resolve(&spec)
            .map(|r| r.spec.content_hash().expect("hash").short())
    };

    let coarse = id(r#","engine":{"irc":{"arclength":8.0}}"#, "irc").expect("resolves");
    let fine = id(r#","engine":{"irc":{"arclength":2.0}}"#, "irc").expect("resolves");
    assert_ne!(coarse, fine, "two arclengths walk two paths");

    assert!(
        id(r#","engine":{"irc":{"arclength":2.0}}"#, "optimize").is_err(),
        "reaction-path settings on a minimization apply to nothing"
    );
}
