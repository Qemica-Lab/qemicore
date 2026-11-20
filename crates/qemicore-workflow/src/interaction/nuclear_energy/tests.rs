//! Original native composition regressions; no external oracle or fixture.
use super::super::{basis_hash, execute, load};
use super::*;
use qemicore_common::{
    QError,
    schema::{
        job::{FrozenCoreSpec, JobSpec},
        result::Status,
    },
};
use serde_json::{Value, json};
use std::cell::Cell;

fn request(method: &str, open: bool, provider: usize) -> JobSpec {
    let mut model = if provider == 0 {
        json!({"kind":"spectral","cholesky_threshold":1e-12,"spectral_threshold":0.02})
    } else {
        json!({"kind":"thc","cholesky_threshold":1e-12,"rank":if open {6} else {3},"max_iterations":0})
    };
    if provider == 2 {
        model["replacement_target_ha"] = json!(100.0);
    }
    JobSpec::from_json(&json!({
        "mol":{"geom":if open {"H 0 0 0\nH 0 0 0.85\nH 0 0 1.8"} else {"He 0 0 0\nH 0 0 0.77"},"charge":i32::from(!open),"mult":if open {2} else {1}},
        "method":{"method":method,"basis":"STO-3G"},
        "engine":{"interaction":model,"convergence":1e-10,"max_iterations":256,"stability":{"mode":"off"}}
    }).to_string()).unwrap()
}

fn compare_with_job(primary: &JobSpec, displaced: &JobSpec) {
    let ctx = Ctx::new();
    let input = load(&ctx, primary).unwrap();
    let original = input.mol.clone();
    let moved = crate::settings::molecule_of(displaced).unwrap();
    let expected = execute(&Ctx::new(), displaced).unwrap();
    assert_ne!(expected.status, Status::Fail, "{:?}", expected.error);
    let mut source = expected
        .factorization
        .as_ref()
        .unwrap()
        .interaction
        .clone()
        .unwrap();
    let reference = source.properties.take().unwrap();
    with_energy(&ctx, &input, &moved, |sample| {
        assert_eq!(sample.geometry, &moved);
        assert_eq!(sample.energy, &expected.energy);
        assert_eq!(
            sample.energy.total.to_bits(),
            expected.energy.total.to_bits()
        );
        assert_eq!(sample.energy.scf.to_bits(), expected.energy.scf.to_bits());
        assert_eq!(
            sample.energy.nuclear.to_bits(),
            expected.energy.nuclear.to_bits()
        );
        assert_eq!(
            sample.energy.correlation.map(f64::to_bits),
            expected.energy.correlation.map(f64::to_bits)
        );
        assert_eq!(sample.correlation, expected.correlation.as_ref());
        assert_eq!(sample.diagnostics, &expected.diag);
        assert_eq!(sample.warnings, expected.warnings.as_slice());
        assert_eq!(sample.source, &source);
        assert_eq!(sample.reference, reference.reference);
        assert_eq!(sample.density_hash, reference.density_hash);
        assert!(sample.source.properties.is_none());
        assert!(ctx.memory().used() > PARSER_BYTES);
        Ok(())
    })
    .unwrap();
    assert_eq!(input.mol, original);
    assert_eq!(ctx.memory().used(), PARSER_BYTES);
    drop(input);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn displaced_energies_keep_every_native_reference_and_provider_recipe() {
    for provider in 0..3 {
        for (method, open, convention) in [
            ("HF", false, None),
            ("RHF", false, None),
            ("UHF", true, None),
            ("ROHF", true, Some("roothaan")),
            ("ROHF", true, Some("davidson")),
            ("MP2", false, None),
            ("MP2", true, None),
        ] {
            let mut primary = request(method, open, provider);
            primary.engine.rohf_convention = convention.map(str::to_owned);
            let mut displaced = primary.clone();
            displaced.mol.geom = if open {
                "H 0 0 0\nH 0 0 0.85\nH 0.013 0 1.83"
            } else {
                "He 0 0 0\nH 0.017 0 0.79"
            }
            .into();
            compare_with_job(&primary, &displaced);
        }
    }
}

#[test]
fn displaced_mp2_keeps_frozen_core_and_fno_not_just_reference_energy() {
    for provider in 0..2 {
        let mut primary = request("MP2", false, provider);
        primary.mol.geom = "O 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587".into();
        primary.mol.charge = 0;
        primary.method.frozen_core = Some(FrozenCoreSpec::Count(1));
        primary.method.fno_threshold = Some(1e-3);
        if let Some(InteractionSpec::Thc { rank, .. }) = &mut primary.engine.interaction {
            *rank = 28;
        }
        let mut displaced = primary.clone();
        displaced.mol.geom = "O 0 0 0\nH 0 -0.761 0.594\nH 0 0.757 0.587".into();
        compare_with_job(&primary, &displaced);
        let expected = execute(&Ctx::new(), &displaced).unwrap();
        let correlation = expected.correlation.unwrap();
        assert_eq!(correlation.frozen_core, 1);
        assert!(correlation.fno.is_some());
        assert!(expected.energy.correlation.unwrap().abs() > 1e-8);
    }
}

#[test]
fn preparation_preserves_exact_bohr_bits_and_removes_independent_consumers() {
    let ctx = Ctx::new();
    let mut spec = request("RHF", false, 0);
    spec.task.molden = true;
    spec.task.charges = Some("becke".into());
    let input = load(&ctx, &spec).unwrap();
    let mut moved = input.mol.clone();
    moved.atoms[1].position.z = f64::from_bits(moved.atoms[1].position.z.to_bits() + 1);
    let prepared = prepare(&ctx, &input, &moved).unwrap();
    assert_eq!(
        prepared.mol.atoms[1].position.z.to_bits(),
        moved.atoms[1].position.z.to_bits()
    );
    let expected = BasisSet::build(&spec.method.basis, &moved).unwrap();
    assert_eq!(prepared.basis.name, expected.name);
    assert_eq!(prepared.basis.n_functions(), expected.n_functions());
    assert_eq!(prepared.basis.shells.len(), expected.shells.len());
    for (actual, expected) in prepared.basis.shells.iter().zip(&expected.shells) {
        assert_eq!(actual.atom, expected.atom);
        assert_eq!((actual.l, actual.pure), (expected.l, expected.pure));
        assert_eq!(
            actual
                .exponents
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected
                .exponents
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            actual
                .coefficients
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected
                .coefficients
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            [actual.center.x, actual.center.y, actual.center.z].map(f64::to_bits),
            [expected.center.x, expected.center.y, expected.center.z].map(f64::to_bits)
        );
    }
    assert_eq!(prepared.spec.task, TaskSpec::default());
    assert_eq!(prepared.exports.bytes, 0);
    assert_eq!(prepared.hirshfeld_bytes, 0);
    assert_ne!(basis_hash(&prepared).unwrap(), basis_hash(&input).unwrap());
    assert!(input.spec.task.molden);
    drop(prepared);
    drop(input);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_geometry_and_cancelled_context_never_reach_the_consumer() {
    let ctx = Ctx::new();
    let input = load(&ctx, &request("RHF", false, 0)).unwrap();
    let calls = Cell::new(0);
    for kind in 0..5 {
        let mut bad = input.mol.clone();
        match kind {
            0 => bad.atoms[1].position.z = f64::NAN,
            1 => bad.atoms[1].position.z = f64::INFINITY,
            2 => bad.atoms.swap(0, 1),
            3 => bad.charge = -1,
            _ => bad.multiplicity = 3,
        }
        assert_eq!(
            with_energy(&ctx, &input, &bad, |_| {
                calls.set(calls.get() + 1);
                Ok(())
            })
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), PARSER_BYTES);
    }
    ctx.cancel_token().cancel();
    assert_eq!(
        with_energy(&ctx, &input, &input.mol, |_| {
            calls.set(calls.get() + 1);
            Ok(())
        })
        .unwrap_err()
        .code(),
        "CANCELLED"
    );
    assert_eq!(calls.get(), 0);
    drop(input);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn exact_short_and_held_admission_and_callback_failure_release_owners() {
    let spec = request("RHF", false, 0);
    let quote = {
        let ctx = Ctx::new();
        let input = load(&ctx, &spec).unwrap();
        let moved = prepare(&ctx, &input, &input.mol).unwrap();
        moved.bytes + PARSER_BYTES
    };
    for (limit, held_byte, admitted) in [
        (quote, false, true),
        (quote - 1, false, false),
        (quote, true, false),
    ] {
        let ctx = Ctx::new().with_memory_limit(limit);
        let input = load(&ctx, &spec).unwrap();
        let held = held_byte.then(|| ctx.reserve_memory(1).unwrap());
        let calls = Cell::new(0);
        let result = with_energy(&ctx, &input, &input.mol, |_| {
            calls.set(1);
            Ok(())
        });
        assert_eq!(result.is_ok(), admitted, "{result:?}");
        if !admitted {
            assert_eq!(result.unwrap_err().code(), "MEM_EXCEEDED");
        }
        assert_eq!(calls.get(), i32::from(admitted));
        drop(held);
        assert_eq!(ctx.memory().used(), PARSER_BYTES);
        if admitted {
            let error = QError::Unsupported {
                what: "injected consumer refusal".into(),
                hint: None,
            };
            assert_eq!(
                with_energy::<()>(&ctx, &input, &input.mol, |_| Err(error.clone()))
                    .unwrap_err()
                    .to_string(),
                error.to_string()
            );
            assert_eq!(ctx.memory().used(), PARSER_BYTES);
            assert_eq!(
                with_energy(&ctx, &input, &input.mol, |_| {
                    ctx.cancel_token().cancel();
                    Ok(())
                })
                .unwrap_err()
                .code(),
                "CANCELLED"
            );
            assert_eq!(ctx.memory().used(), PARSER_BYTES);
        }
        drop(input);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn automatic_family_is_refused_without_selecting_a_displaced_winner() {
    let ctx = Ctx::new();
    let mut spec = request("RHF", false, 0);
    spec.task.prop = "resource".into();
    spec.engine.interaction = Some(
        serde_json::from_value(json!({
            "kind":"automatic","family":{
                "cholesky_threshold":1e-12,"replacement_target_ha":100.0,
                "objective":"logical_toffolis",
                "candidates":[{"kind":"spectral","spectral_threshold":0.02}]
            }
        }))
        .unwrap(),
    );
    let input = load(&ctx, &spec).unwrap();
    let calls = Cell::new(0);
    let error = with_energy(&ctx, &input, &input.mol, |_| {
        calls.set(1);
        Ok(())
    })
    .unwrap_err();
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("explicit provider recipe"));
    assert_eq!(calls.get(), 0);
    assert_eq!(ctx.memory().used(), PARSER_BYTES);
    drop(input);
    assert_eq!(ctx.memory().used(), 0);
    // Promotion admits explicit numerical gradients, never an independently
    // selected family at every displacement.
    let mut explicit = request("RHF", false, 0);
    explicit.task.prop = "gradient".into();
    assert_eq!(
        super::super::canonical(&explicit).unwrap().task.step,
        Some(0.001)
    );
    spec.task.prop = "gradient".into();
    assert!(super::super::canonical(&spec).is_err());
}

#[test]
fn native_scf_failure_propagates_without_a_partial_sample() {
    let ctx = Ctx::new();
    let mut spec = request("RHF", false, 0);
    spec.engine.max_iterations = Some(1);
    let expected = execute(&Ctx::new(), &spec).unwrap();
    assert_eq!(
        expected.status,
        Status::Fail,
        "one iteration must exercise failure"
    );
    let input = load(&ctx, &spec).unwrap();
    let calls = Cell::new(0);
    let error = with_energy(&ctx, &input, &input.mol, |_| {
        calls.set(1);
        Ok(())
    })
    .unwrap_err();
    assert_eq!(error.code(), expected.error.unwrap().code());
    assert_eq!(calls.get(), 0);
    assert_eq!(ctx.memory().used(), PARSER_BYTES);
    drop(input);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn actual_displaced_samples_are_bitwise_thread_independent() {
    let mut previous: Option<Value> = None;
    for threads in [1, 3] {
        let actual = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
            let ctx = Ctx::new();
            let input = load(&ctx, &request("MP2", false, 2)).unwrap();
            let mut moved = input.mol.clone();
            moved.atoms[1].position.z += 0.001;
            with_energy(&ctx, &input, &moved, |s| Ok(json!({
                "energies":[s.energy.total.to_bits(),s.energy.scf.to_bits(),s.energy.nuclear.to_bits(),s.energy.correlation.map(f64::to_bits)],
                "correlation":s.correlation,"diagnostics":s.diagnostics,"warnings":s.warnings,"source":s.source,
                "reference":s.reference,"density_hash":s.density_hash
            }))).unwrap()
        });
        if let Some(old) = &previous {
            assert_eq!(old, &actual);
        }
        previous = Some(actual);
    }
}
