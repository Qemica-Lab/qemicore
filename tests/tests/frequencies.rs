//! Are the frequencies right, and does the minimum check actually check?
//!
//! # The gap this closes
//!
//! A converged geometry optimization reports small forces. So does a
//! transition state, and so does a higher-order saddle. Nothing in an
//! optimization result distinguishes them — the energy is stationary at all
//! three and the report looks identical. Until frequencies existed, a structure
//! this engine called optimized was not *checked* to be a minimum, and that
//! failure has no symptom at all.
//!
//! # Two kinds of test
//!
//! **Against the literature.** RHF/STO-3G water is the fixture with published
//! harmonic frequencies. A frequency is a far stronger check on the whole chain
//! than an energy or even a geometry: it is a property of the *second*
//! derivative, so it fails for a wrong gradient, a wrong Hessian, a wrong mass,
//! a wrong unit conversion, or a wrong projection — several of which produce
//! perfectly ordinary-looking numbers.
//!
//! **That the check can fail.** A stretched structure must produce an imaginary
//! mode and a non-stationary one must warn. A minimum-detector that says
//! "minimum" for everything passes every literature comparison and is worthless.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, FrequencyBlock, Status, ThermoBlock};

fn run(json: &str) -> CalcResult {
    let spec = JobSpec::from_json(json).expect("job spec");
    qemicore_workflow::execute(&Ctx::new(), &spec).expect("execution")
}

/// The RHF/STO-3G water minimum, converged to a residual gradient of `1e-8`
/// Hartree/Bohr — two hundred times tighter than the optimizer's own default —
/// so the frequencies are measuring a stationary point rather than a
/// half-converged one.
///
/// It is produced by this engine, not transcribed: the first version of this
/// constant had hand-typed digits and sat `5e-3` Hartree/Bohr off the minimum,
/// which the `FREQ_NOT_STATIONARY` warning caught immediately. That the fixture
/// for a frequency test has to *be* a stationary point is the same statement
/// the tests below make about a user's geometry.
const OPTIMIZED_WATER: &str = "3\nrhf/sto-3g minimum\n\
     O 0.000000000000 -0.000000000000 0.009465180117\n\
     H 0.000000000000 0.758080690990 0.645267409942\n\
     H 0.000000000000 -0.758080690990 0.645267409942\n";

fn frequencies(geometry: &str) -> CalcResult {
    run(&format!(
        r#"{{"mol":{{"geom":{geometry:?}}},
            "task":{{"prop":"frequencies"}},
            "method":{{"method":"RHF","basis":"STO-3G"}}}}"#
    ))
}

fn block(result: &CalcResult) -> &FrequencyBlock {
    result.freq.as_ref().expect("a frequency block")
}

/// Linear water with the oxygen `offset` Å off the H–H axis.
fn water_off_its_line(offset: f64) -> String {
    format!("3\n\nO 0.0 {offset:.10} 0.0\nH 0.951 0.0 0.0\nH -0.951 0.0 0.0\n")
}

/// A structure an optimization left a hair off a line gets a linear molecule's
/// frequencies and thermochemistry, the same from `1e-8` Å off it to `1e-4`.
///
/// A saddle search that ends at linear water returns the oxygen `1e-6` Å off
/// the axis, and the frequency job on that geometry used to fail: three places
/// decided "is it linear?" at three tolerances. Off by `1e-8` to `1e-7` the
/// point group said linear and the rigid-body projection counted six
/// (`INVALID_INPUT`, four modes expected and three given); off by `1e-6` to
/// `1e-4` the point group said `C2v` and the moments of inertia said linear
/// (`INTERNAL`). Both are one linear molecule, and the result must be the one
/// the exactly linear structure gets.
#[test]
fn a_nearly_linear_structure_gets_linear_frequencies_and_thermochemistry() {
    let exact = frequencies(&water_off_its_line(0.0));
    assert!(exact.error.is_none(), "{:?}", exact.error);
    let reference = block(&exact);
    assert_eq!(reference.wavenumbers.len(), 4);
    let reference_thermo = exact.thermo.as_ref().expect("thermo");
    assert_eq!(reference_thermo.shape, "linear");
    assert!(
        !exact
            .warnings
            .iter()
            .any(|w| w.code == "GEOMETRY_TREATED_AS_LINEAR"),
        "an exactly linear structure needs no note"
    );

    for offset in [1e-8, 1e-7, 1e-6, 1e-5, 1e-4] {
        let result = frequencies(&water_off_its_line(offset));
        assert!(
            result.error.is_none(),
            "offset {offset:e}: {:?}",
            result.error
        );
        assert_ne!(result.status, Status::Fail, "offset {offset:e}");
        let freq = block(&result);
        assert_eq!(freq.wavenumbers.len(), 4, "offset {offset:e}");
        assert_eq!(freq.rigid.len(), 5, "offset {offset:e}");
        // Both components of the bend, and the stretches where they were.
        assert_eq!(
            freq.imaginary, 2,
            "offset {offset:e}: {:?}",
            freq.wavenumbers
        );
        for (got, want) in freq.wavenumbers.iter().zip(&reference.wavenumbers) {
            assert!(
                (got - want).abs() < 0.05,
                "offset {offset:e}: {got} cm-1 against {want}"
            );
        }
        let thermo = result.thermo.as_ref().expect("thermo");
        assert_eq!(thermo.shape, "linear", "offset {offset:e}");
        assert_eq!(thermo.symmetry_number, Some(2), "offset {offset:e}");
        assert!(
            (thermo.entropy / reference_thermo.entropy - 1.0).abs() < 1e-6,
            "offset {offset:e}: S = {} against {}",
            thermo.entropy,
            reference_thermo.entropy
        );
        // Off by `1e-6` Å and more the strict point group is C2v, and the
        // result says why its numbers are a linear molecule's.
        let noted = result
            .warnings
            .iter()
            .any(|w| w.code == "GEOMETRY_TREATED_AS_LINEAR");
        let group = &result.symmetry.as_ref().expect("symmetry").point_group;
        assert_eq!(
            noted,
            group != "Dinfh",
            "offset {offset:e}: point group {group}"
        );
    }

    // The strict detector calls this one C3h — atoms a tolerance or two off
    // the axis pass any rotation about it — whose rotational symmetry number is
    // three. It is the same linear molecule, counted twice and not three times.
    let spurious =
        frequencies("3\n\nO 0.0 0.0000005 0.0000003\nH 0.951 0.0000006 0.0\nH -0.951 0.0 0.0\n");
    assert!(spurious.error.is_none(), "{:?}", spurious.error);
    assert_eq!(
        spurious.symmetry.as_ref().expect("symmetry").point_group,
        "C3h"
    );
    let thermo = spurious.thermo.as_ref().expect("thermo");
    assert_eq!(thermo.shape, "linear");
    assert_eq!(thermo.symmetry_number, Some(2));
    assert!((thermo.entropy / reference_thermo.entropy - 1.0).abs() < 1e-6);

    // A structure bent on purpose is untouched: three modes, three-axis rotor.
    let bent = frequencies(&water_off_its_line(0.3));
    assert_eq!(block(&bent).wavenumbers.len(), 3);
    assert_eq!(bent.thermo.as_ref().expect("thermo").shape, "nonlinear");
}

fn mass_spec(geometry: &str, masses: Option<&[f64]>) -> JobSpec {
    JobSpec::from_json(
        &serde_json::json!({
            "mol":{"geom":geometry}, "method":{"method":"RHF","basis":"STO-3G"},
            "task":{"prop":"frequencies"}, "engine":{"thermo":{"masses_u":masses}}
        })
        .to_string(),
    )
    .unwrap()
}

#[test]
fn finite_field_raman_controls_are_canonical_and_refuse_unused_or_invalid_inputs() {
    let mut spec = mass_spec("H 0 0 0\nH 0 0 0.74", None);
    spec.engine.raman_step = Some(0.005);
    let resolve = |s: &JobSpec| qemicore_workflow::settings::resolve(s).unwrap();
    let cphf = resolve(&spec).spec.content_hash().unwrap();
    assert!(
        serde_json::to_value(resolve(&spec).spec).unwrap()["engine"]
            .get("raman_field")
            .is_none()
    );
    let mut ids = Vec::new();
    for field in [0.001, 0.002] {
        spec.engine.raman_field = Some(field);
        let resolved = resolve(&spec);
        let id = resolved.spec.content_hash().unwrap();
        assert_ne!(id, cphf);
        assert_eq!(resolve(&resolved.spec).spec.content_hash().unwrap(), id);
        assert_eq!(
            qemicore_workflow::plan(&spec, u64::MAX).unwrap().run_id,
            id.short()
        );
        ids.push(id);
    }
    assert_ne!(ids[0], ids[1]);
    for field in [0.0, -0.001, 1e-6, 0.02, f64::NAN, f64::INFINITY] {
        spec.engine.raman_field = Some(field);
        assert!(matches!(qemicore_workflow::settings::resolve(&spec),
            Err(qemicore_common::QError::InvalidInput { field, .. }) if field == "engine.raman_field"));
    }
    spec.engine.raman_field = Some(0.001);
    let mut bad = spec.clone();
    bad.engine.raman_step = None;
    assert!(qemicore_workflow::settings::resolve(&bad).is_err());
    for prop in ["energy", "polarizability", "hyperpolarizability", "irc"] {
        bad = spec.clone();
        bad.task.prop = prop.into();
        assert!(qemicore_workflow::settings::resolve(&bad).is_err());
    }
    bad = spec.clone();
    bad.method.method = "auto".into();
    assert!(qemicore_workflow::settings::resolve(&bad).is_err());
    // Since eeb6c9e a correlated method's Raman activities are its field
    // polarizabilities along each mode (engine.raman_step, field
    // engine.field); engine.raman_field stays refused by name, at the
    // numerical route's door, which the plan goes through.
    bad = spec.clone();
    bad.method.method = "MP2".into();
    let error = qemicore_workflow::plan(&bad, u64::MAX).unwrap_err();
    assert!(
        matches!(&error, qemicore_common::QError::Unsupported { what, .. } if what.contains("engine.raman_field")),
        "{error:?}"
    );
    bad = spec.clone();
    bad.task.target = Some("25 kcal/mol".into());
    assert!(qemicore_workflow::settings::resolve(&bad).is_err());
    for control in ["field", "response"] {
        let mut value = serde_json::to_value(&spec).unwrap();
        value["engine"][control] = if control == "field" {
            0.001.into()
        } else {
            "finite-field".into()
        };
        assert!(
            qemicore_workflow::settings::resolve(&JobSpec::from_json(&value.to_string()).unwrap())
                .is_err()
        );
    }
}

#[test]
fn finite_field_raman_converges_to_cphf_and_preserves_other_results() {
    let mut spec = mass_spec("H 0 0 0\nH 0 0 0.74", None);
    spec.engine.raman_step = Some(0.005);
    spec.engine.ir_step = Some(0.005);
    spec.engine.convergence = Some(1e-12);
    let base = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    let cphf = block(&base).raman.as_ref().unwrap();
    assert!(cphf.field_au.is_none() && cphf.scf_evaluations.is_none());
    let mut errors = Vec::new();
    for field in [0.002, 0.001] {
        spec.engine.raman_field = Some(field);
        let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
        assert!(result.error.is_none());
        assert_eq!(result.energy, base.energy);
        assert_eq!(result.thermo, base.thermo);
        let mut remaining = block(&result).clone();
        remaining.raman = block(&base).raman.clone();
        assert_eq!(remaining, *block(&base));
        let raman = block(&result).raman.as_ref().unwrap();
        assert_eq!(raman.response, "static-finite-field");
        assert_eq!(raman.polarizability_evaluations, 2);
        assert_eq!(raman.scf_evaluations, Some(12));
        assert_eq!(raman.field_au.map(f64::to_bits), Some(field.to_bits()));
        let derivative = raman.polarizability_derivatives_au[0].unwrap();
        let expected = cphf.polarizability_derivatives_au[0].unwrap();
        let error = derivative
            .iter()
            .flatten()
            .zip(expected.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(error < 8e-5, "field {field}: {error}");
        errors.push(error);
        let restored: CalcResult =
            serde_json::from_value(serde_json::to_value(&result).unwrap()).unwrap();
        assert_eq!(restored.freq, result.freq);
        let report = qemicore_common::report::markdown::render(&result).unwrap();
        assert!(
            report.contains("Finite-field strength")
                && report.contains("`12` additional field-perturbed SCFs")
        );
    }
    assert!(errors[1] < 0.35 * errors[0], "O(F²): {errors:?}");
    let legacy: CalcResult = serde_json::from_value(serde_json::to_value(&base).unwrap()).unwrap();
    assert_eq!(legacy.freq, base.freq);
}

#[test]
fn finite_field_raman_runs_native_dft_and_open_shell_references() {
    for (method, functional, charge, mult) in [
        ("RHF", "PBE", 0, 1),
        ("UHF", "", 1, 2),
        ("ROHF", "", 1, 2),
        ("UHF", "PBE", 1, 2),
    ] {
        let mut spec = mass_spec("H 0 0 0\nH 0 0 0.74", None);
        spec.method.method = method.into();
        spec.method.functional = functional.into();
        spec.mol.charge = charge;
        spec.mol.mult = mult;
        spec.engine.raman_step = Some(0.005);
        spec.engine.raman_field = Some(0.001);
        spec.engine.convergence = Some(1e-11);
        let ctx = Ctx::new();
        let result = qemicore_workflow::execute(&ctx, &spec).unwrap();
        assert!(
            result.error.is_none(),
            "{method}/{functional}: {:?}",
            result.error
        );
        let raman = block(&result).raman.as_ref().unwrap();
        assert_eq!(raman.scf_evaluations, Some(12));
        assert!(raman.activities_angstrom4_u[0].is_some_and(|a| a > 0.0 && a.is_finite()));
        assert!(raman.depolarization_ratios[0].is_some_and(|r| (0.0..=0.75).contains(&r)));
        assert!(raman.max_response_asymmetry_au.is_finite());
        assert_eq!(ctx.memory().used(), 0);
        let activity = raman.activities_angstrom4_u[0].unwrap();
        spec.engine.thermo.as_mut().unwrap().masses_u = Some(
            block(&result)
                .normal_modes
                .as_ref()
                .unwrap()
                .masses_u
                .iter()
                .map(|m| 4.0 * m)
                .collect(),
        );
        let heavy = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
        let heavy_activity =
            block(&heavy).raman.as_ref().unwrap().activities_angstrom4_u[0].unwrap();
        assert!(
            (heavy_activity - activity / 4.0).abs() < 1e-7,
            "{method}/{functional}: isotope scaling"
        );
    }
}

#[test]
fn finite_field_raman_preserves_ionic_rigid_motion_and_thread_repeatability() {
    let mut spec = mass_spec("He 0 0 0\nH 0 0 0.8", None);
    spec.mol.charge = 1;
    spec.engine.raman_step = Some(0.005);
    spec.engine.raman_field = Some(0.001);
    spec.engine.convergence = Some(1e-11);
    let mut reference = None;
    let mut reference_block = None;
    for threads in [1, 2, 4] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| qemicore_workflow::execute(&Ctx::new(), &spec).unwrap());
        let raman = block(&result).raman.as_ref().unwrap();
        let encoded = serde_json::to_string(raman).unwrap();
        if let Some(expected) = &reference {
            assert_eq!(&encoded, expected);
        }
        reference = Some(encoded);
        reference_block = Some(raman.clone());
    }
    spec.mol.geom = "He 2 -3 4\nH 2.8 -3 4".into();
    let moved = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    let a = reference_block.unwrap();
    let b = block(&moved).raman.as_ref().unwrap();
    assert!(
        (a.activities_angstrom4_u[0].unwrap() - b.activities_angstrom4_u[0].unwrap()).abs() < 1e-4
    );
    assert!(
        (a.depolarization_ratios[0].unwrap() - b.depolarization_ratios[0].unwrap()).abs() < 1e-8
    );
    assert!(
        (a.polarizability_derivatives_au[0].unwrap()[2][2].abs()
            - b.polarizability_derivatives_au[0].unwrap()[0][0].abs())
        .abs()
            < 1e-7
    );
}

#[test]
fn finite_field_raman_retains_integral_representations_and_atom_zero_cost() {
    let mut spec = mass_spec("H 0 0 0\nH 0 0 0.74", None);
    spec.engine.raman_step = Some(0.005);
    spec.engine.convergence = Some(1e-11);
    for fock in ["direct", "df"] {
        spec.engine.fock = Some(fock.into());
        spec.engine.raman_field = None;
        let analytic = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
        spec.engine.raman_field = Some(0.001);
        let numerical = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
        let a = block(&analytic)
            .raman
            .as_ref()
            .unwrap()
            .polarizability_derivatives_au[0]
            .unwrap();
        let b = block(&numerical)
            .raman
            .as_ref()
            .unwrap()
            .polarizability_derivatives_au[0]
            .unwrap();
        for (a, b) in a.iter().flatten().zip(b.iter().flatten()) {
            assert!((a - b).abs() < 2e-5, "{fock}: {a} vs {b}");
        }
        assert_eq!(analytic.energy, numerical.energy);
    }
    spec.mol.geom = "He 0 0 0".into();
    spec.engine.fock = None;
    let atom = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    let raman = block(&atom).raman.as_ref().unwrap();
    assert_eq!(raman.scf_evaluations, Some(0));
    assert_eq!(raman.polarizability_evaluations, 0);
    assert!(raman.activities_angstrom4_u.is_empty());
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    let result = qemicore_workflow::execute(&cancelled, &spec).unwrap();
    assert_eq!(result.error.as_ref().unwrap().code(), "CANCELLED");
    assert!(result.freq.is_none());
    assert_eq!(cancelled.memory().used(), 0);
}

#[test]
fn raman_is_opt_in_canonical_and_refuses_unsupported_references() {
    let base = mass_spec("H 0 0 0\nH 0 0 0.74", None);
    let resolve = |s: &JobSpec| qemicore_workflow::settings::resolve(s).unwrap();
    let id = resolve(&base).spec.content_hash().unwrap();
    let legacy = qemicore_workflow::execute(&Ctx::new(), &base).unwrap();
    assert!(block(&legacy).raman.is_none());
    assert!(
        serde_json::to_value(block(&legacy))
            .unwrap()
            .get("raman")
            .is_none()
    );
    let mut spec = base.clone();
    spec.engine.raman_step = Some(0.005);
    let canonical = resolve(&spec);
    let enabled = canonical.spec.content_hash().unwrap();
    assert_ne!(id, enabled);
    assert_eq!(
        resolve(&canonical.spec).spec.content_hash().unwrap(),
        enabled
    );
    let plan = qemicore_workflow::plan(&spec, u64::MAX).unwrap();
    assert_eq!(plan.run_id, enabled.short());
    assert_eq!(plan.spec.engine.raman_step, Some(0.005));
    spec.engine.raman_step = Some(0.0025);
    assert_ne!(resolve(&spec).spec.content_hash().unwrap(), enabled);
    for step in [0.0, -0.01, 1e-6, 0.1, f64::NAN, f64::INFINITY] {
        spec.engine.raman_step = Some(step);
        assert!(qemicore_workflow::settings::resolve(&spec).is_err());
    }
    spec.engine.raman_step = Some(0.005);
    for prop in [
        "energy",
        "gradient",
        "optimize",
        "saddle",
        "irc",
        "polarizability",
    ] {
        let mut bad = spec.clone();
        bad.task.prop = prop.into();
        assert!(
            matches!(qemicore_workflow::settings::resolve(&bad).err().unwrap(),qemicore_common::QError::InvalidInput {field,..} if field=="engine.raman_step")
        );
    }
    {
        // Since eeb6c9e a correlated frequency job's Raman activities are the
        // method's field polarizabilities along each mode: the step is
        // accepted and kept in the canonical document.
        let mut correlated = spec.clone();
        correlated.method.method = "MP2".into();
        let resolved = resolve(&correlated);
        assert_eq!(resolved.spec.engine.raman_step, Some(0.005));
        let plan = qemicore_workflow::plan(&correlated, u64::MAX).unwrap();
        assert_eq!(plan.run_id, resolved.spec.content_hash().unwrap().short());
    }
    let mut bad = spec.clone();
    bad.method.functional = "PBE".into();
    bad.method.method = "ROHF".into();
    assert_eq!(
        qemicore_workflow::settings::resolve(&bad)
            .err()
            .unwrap()
            .code(),
        "UNSUPPORTED"
    );
    bad = spec.clone();
    bad.mol.mult = 3;
    assert_eq!(
        qemicore_workflow::settings::resolve(&bad)
            .err()
            .unwrap()
            .code(),
        "UNSUPPORTED"
    );
    bad = spec;
    bad.task.target = Some("1 kcal/mol".into());
    assert!(qemicore_workflow::settings::resolve(&bad).is_err());
}

#[test]
fn native_raman_agrees_with_independent_finite_field_polarizability_derivatives() {
    let mut spec = mass_spec("H 0 0 0\nH 0 0 0.74", None);
    spec.engine.raman_step = Some(0.005);
    spec.engine.convergence = Some(1e-11);
    let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    let raman = block(&result).raman.as_ref().unwrap();
    assert_eq!(raman.response, "static-rhf-cphf");
    assert_eq!(raman.polarizability_evaluations, 2);
    assert!(raman.max_response_asymmetry_au < 1e-8);
    let normal = block(&result).normal_modes.as_ref().unwrap();
    let mode = &normal.modes[0];
    let at = |step: f64| {
        let mut displaced = spec.clone();
        displaced.task.prop = "polarizability".into();
        displaced.engine.raman_step = None;
        displaced.engine.thermo = None;
        displaced.engine.field = Some(0.001);
        displaced.mol.geom = normal
            .symbols
            .iter()
            .zip(&normal.geometry_bohr)
            .zip(&mode.displacements)
            .fold(String::new(), |mut text, ((symbol, r), d)| {
                use std::fmt::Write as _;
                let p: [f64; 3] = std::array::from_fn(|a| {
                    (r[a] + step * d[a]) / qemicore_common::units::BOHR_PER_ANGSTROM
                });
                writeln!(text, "{symbol} {} {} {}", p[0], p[1], p[2]).unwrap();
                text
            });
        qemicore_workflow::execute(&Ctx::new(), &displaced)
            .unwrap()
            .polarizability
            .unwrap()
            .au
    };
    let plus = at(0.005);
    let minus = at(-0.005);
    let denominator =
        0.01 * (mode.reduced_mass_u * qemicore_common::units::ELECTRON_MASSES_PER_U).sqrt();
    let derivative = raman.polarizability_derivatives_au[0].unwrap();
    for (i, row) in derivative.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let expected = (plus[i][j] - minus[i][j]) / denominator;
            assert!(
                (value - expected).abs() < 2e-5,
                "({i},{j}): {value} vs {expected}"
            );
        }
    }
    // In the minimal collinear s basis only the zz polarizability responds.
    // mean=dzz/3, gamma²=dzz² gives activity=12*dzz² and rho=1/3.
    let expected =
        12.0 * derivative[2][2].powi(2) * qemicore_common::units::ANGSTROM4_U_PER_AU_RAMAN;
    assert!((raman.activities_angstrom4_u[0].unwrap() - expected).abs() < 1e-10);
    assert!((raman.depolarization_ratios[0].unwrap() - 1.0 / 3.0).abs() < 1e-12);
}

#[test]
fn native_water_raman_preserves_ir_and_thermochemistry_and_scales_with_mass() {
    let mut spec = mass_spec(OPTIMIZED_WATER, None);
    spec.engine.ir_step = Some(0.005);
    let baseline = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    spec.engine.raman_step = Some(0.005);
    let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    let mut plain = block(&result).clone();
    plain.raman = None;
    assert_eq!(plain, *block(&baseline));
    assert_eq!(result.energy, baseline.energy);
    assert_eq!(result.thermo, baseline.thermo);
    let raman = block(&result).raman.as_ref().unwrap();
    assert_eq!(raman.polarizability_evaluations, 6);
    assert!(
        raman
            .activities_angstrom4_u
            .iter()
            .all(|a| a.is_some_and(|a| a.is_finite() && a > 0.0))
    );
    assert!(
        raman
            .depolarization_ratios
            .iter()
            .all(|r| r.is_some_and(|r| (0.0..=0.75).contains(&r)))
    );
    let restored: CalcResult =
        serde_json::from_value(serde_json::to_value(&result).unwrap()).unwrap();
    assert_eq!(restored.freq, result.freq);
    assert!(
        qemicore_common::report::markdown::render(&result)
            .unwrap()
            .contains("Static harmonic Raman activities")
    );
    spec.engine.thermo.as_mut().unwrap().masses_u = Some(
        block(&result)
            .normal_modes
            .as_ref()
            .unwrap()
            .masses_u
            .iter()
            .map(|m| m * 4.0)
            .collect(),
    );
    spec.engine.thermo.as_mut().unwrap().frequency_scale = Some(0.8);
    let heavy = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    let scaled = block(&heavy).raman.as_ref().unwrap();
    for (a, b) in scaled
        .activities_angstrom4_u
        .iter()
        .zip(&raman.activities_angstrom4_u)
    {
        assert!((4.0 * a.unwrap() - b.unwrap()).abs() < 1e-6);
    }
    for (a, b) in scaled
        .depolarization_ratios
        .iter()
        .zip(&raman.depolarization_ratios)
    {
        assert!((a.unwrap() - b.unwrap()).abs() < 1e-10);
    }
    spec.engine.thermo.as_mut().unwrap().masses_u = None;
    spec.engine.raman_step = Some(0.0025);
    let fine = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    for (a, b) in block(&fine)
        .raman
        .as_ref()
        .unwrap()
        .activities_angstrom4_u
        .iter()
        .zip(&raman.activities_angstrom4_u)
    {
        assert!(
            (a.unwrap() - b.unwrap()).abs() < 0.02,
            "step convergence: {a:?} vs {b:?}"
        );
    }
}

#[test]
fn native_raman_is_thread_repeatable_and_invariant_under_ionic_rigid_motion() {
    let mut spec = mass_spec("He 0 0 0\nH 0 0 0.8", None);
    spec.mol.charge = 1;
    spec.engine.raman_step = Some(0.005);
    let mut previous = None;
    let mut last = None;
    for threads in [1, 2, 4] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| qemicore_workflow::execute(&Ctx::new(), &spec).unwrap());
        let bytes = serde_json::to_vec(block(&result).raman.as_ref().unwrap()).unwrap();
        if let Some(ref before) = previous {
            assert_eq!(&bytes, before);
        }
        previous = Some(bytes);
        last = Some(result);
    }
    let result = last.unwrap();
    spec.mol.geom = "He 2 -3 4\nH 2.8 -3 4".into();
    let moved = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    let a = block(&result).raman.as_ref().unwrap();
    let b = block(&moved).raman.as_ref().unwrap();
    assert!(a.activities_angstrom4_u[0].unwrap() > 0.0);
    assert!(
        (a.activities_angstrom4_u[0].unwrap() - b.activities_angstrom4_u[0].unwrap()).abs() < 1e-5
    );
    assert!(
        (a.depolarization_ratios[0].unwrap() - b.depolarization_ratios[0].unwrap()).abs() < 1e-10
    );
    assert!(
        (a.polarizability_derivatives_au[0].unwrap()[2][2].abs()
            - b.polarizability_derivatives_au[0].unwrap()[0][0].abs())
        .abs()
            < 1e-8
    );
}

#[test]
fn infrared_is_opt_in_identity_bearing_and_refuses_unused_settings() {
    let spec = mass_spec("H 0 0 0\nH 0 0 0.74", None);
    let resolve = |s: &JobSpec| qemicore_workflow::settings::resolve(s).unwrap();
    let baseline = resolve(&spec).spec.content_hash().unwrap();
    let legacy = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    assert!(block(&legacy).infrared.is_none());
    assert!(
        serde_json::to_value(block(&legacy))
            .unwrap()
            .get("infrared")
            .is_none()
    );
    let mut enabled = spec.clone();
    enabled.engine.ir_step = Some(0.005);
    let canonical = resolve(&enabled);
    let id = canonical.spec.content_hash().unwrap();
    let plan = qemicore_workflow::plan(&enabled, u64::MAX).unwrap();
    assert_eq!(plan.run_id, id.short());
    assert_eq!(plan.spec.engine.ir_step, Some(0.005));
    assert_ne!(id, baseline);
    assert_eq!(resolve(&canonical.spec).spec.content_hash().unwrap(), id);
    enabled.engine.ir_step = Some(0.0025);
    assert_ne!(resolve(&enabled).spec.content_hash().unwrap(), id);
    for value in [0.0, -0.005, 1e-6, 0.1, f64::NAN, f64::INFINITY] {
        enabled.engine.ir_step = Some(value);
        assert!(qemicore_workflow::settings::resolve(&enabled).is_err());
    }
    enabled.engine.ir_step = Some(0.005);
    for prop in [
        "energy",
        "gradient",
        "optimize",
        "saddle",
        "irc",
        "polarizability",
    ] {
        enabled.task.prop = prop.into();
        let error = qemicore_workflow::settings::resolve(&enabled)
            .err()
            .unwrap();
        assert!(
            matches!(error, qemicore_common::QError::InvalidInput {field,..} if field == "engine.ir_step")
        );
    }
}

#[test]
fn native_water_ir_preserves_frequencies_and_obeys_isotope_scaling() {
    let baseline = frequencies(OPTIMIZED_WATER);
    let mut spec = mass_spec(OPTIMIZED_WATER, None);
    spec.engine.ir_step = Some(0.005);
    let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    let ir = block(&result).infrared.as_ref().unwrap();
    assert_eq!(ir.dipole_evaluations, 6);
    assert_eq!(ir.origin_bohr.map(f64::to_bits), [0.0_f64.to_bits(); 3]);
    assert_eq!(ir.intensities_km_mol.len(), 3);
    for (intensity, derivative) in ir.intensities_km_mol.iter().zip(&ir.dipole_derivatives_au) {
        let value = intensity.unwrap();
        assert!(value.is_finite() && value > 0.01);
        let norm: f64 = derivative.unwrap().iter().map(|v| v * v).sum();
        assert!((value - norm * qemicore_common::units::KM_MOL_PER_AU_IR).abs() < 1e-12);
    }
    let mut unadorned = block(&result).clone();
    unadorned.infrared = None;
    assert_eq!(unadorned, *block(&baseline));
    assert_eq!(result.energy, baseline.energy);
    assert_eq!(result.thermo, baseline.thermo);
    let restored: CalcResult =
        serde_json::from_value(serde_json::to_value(&result).unwrap()).unwrap();
    assert_eq!(restored.freq, result.freq);
    assert!(
        qemicore_common::report::markdown::render(&result)
            .unwrap()
            .contains("Harmonic infrared intensities")
    );
    spec.engine.thermo.as_mut().unwrap().masses_u = Some(
        block(&result)
            .normal_modes
            .as_ref()
            .unwrap()
            .masses_u
            .iter()
            .map(|m| m * 4.0)
            .collect(),
    );
    spec.engine.thermo.as_mut().unwrap().frequency_scale = Some(0.8);
    let heavy = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    for (a, b) in block(&heavy)
        .infrared
        .as_ref()
        .unwrap()
        .intensities_km_mol
        .iter()
        .zip(&ir.intensities_km_mol)
    {
        assert!((4.0 * a.unwrap() - b.unwrap()).abs() < 1e-6);
    }
    spec.engine.thermo.as_mut().unwrap().masses_u = None;
    spec.engine.ir_step = Some(0.0025);
    let finer = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    for (a, b) in block(&finer)
        .infrared
        .as_ref()
        .unwrap()
        .intensities_km_mol
        .iter()
        .zip(&ir.intensities_km_mol)
    {
        assert!(
            (a.unwrap() - b.unwrap()).abs() < 0.02,
            "IR step convergence: {a:?} vs {b:?}"
        );
    }
}

#[test]
fn ionic_ir_uses_fixed_origin_and_is_thread_repeatable() {
    let mut spec = mass_spec("He 0 0 0\nH 0 0 0.8", None);
    spec.mol.charge = 1;
    spec.engine.ir_step = Some(0.005);
    let mut previous = None;
    let mut last = None;
    for threads in [1, 2, 4] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| qemicore_workflow::execute(&Ctx::new(), &spec).unwrap());
        let ir = block(&result).infrared.as_ref().unwrap();
        assert!(ir.intensities_km_mol[0].unwrap() > 0.01);
        let bytes = serde_json::to_vec(ir).unwrap();
        if let Some(ref before) = previous {
            assert_eq!(&bytes, before);
        }
        previous = Some(bytes);
        last = Some(result);
    }
    let result = last.unwrap();
    // Rotate the bond from z to x and translate the entire charged molecule.
    // The dipole derivative rotates, while its squared norm must not change.
    let mut moved = spec.clone();
    moved.mol.geom = "He 2 -3 4\nH 2.8 -3 4".into();
    let rotated = qemicore_workflow::execute(&Ctx::new(), &moved).unwrap();
    let reference_ir = block(&result).infrared.as_ref().unwrap();
    let rotated_ir = block(&rotated).infrared.as_ref().unwrap();
    assert!(
        (reference_ir.intensities_km_mol[0].unwrap() - rotated_ir.intensities_km_mol[0].unwrap())
            .abs()
            < 1e-5
    );
    assert!(
        (reference_ir.dipole_derivatives_au[0].unwrap()[2].abs()
            - rotated_ir.dipole_derivatives_au[0].unwrap()[0].abs())
        .abs()
            < 1e-8
    );
    let modes = block(&result).normal_modes.as_ref().unwrap();
    let mode = &modes.modes[0];
    let at = |step: f64| {
        let mut displaced = spec.clone();
        displaced.task.prop = "energy".into();
        displaced.engine.ir_step = None;
        displaced.engine.thermo = None;
        displaced.mol.geom = modes
            .symbols
            .iter()
            .zip(&modes.geometry_bohr)
            .zip(&mode.displacements)
            .fold(String::new(), |mut text, ((s, r), d)| {
                use std::fmt::Write as _;
                let p: [f64; 3] = std::array::from_fn(|a| {
                    (r[a] + step * d[a]) / qemicore_common::units::BOHR_PER_ANGSTROM
                });
                writeln!(text, "{s} {} {} {}", p[0], p[1], p[2]).unwrap();
                text
            });
        qemicore_workflow::execute(&Ctx::new(), &displaced)
            .unwrap()
            .props
            .unwrap()
            .dipole
            .unwrap()
    };
    let plus = at(0.005);
    let minus = at(-0.005);
    let mass = mode.reduced_mass_u * qemicore_common::units::ELECTRON_MASSES_PER_U;
    let derivative = block(&result)
        .infrared
        .as_ref()
        .unwrap()
        .dipole_derivatives_au[0]
        .unwrap();
    let mut moving_origin_error = 0.0_f64;
    for (a, value) in derivative.iter().enumerate() {
        let wrong = (plus.au[a] - minus.au[a]) / (0.01 * mass.sqrt());
        let expected = wrong + (plus.origin_bohr[a] - minus.origin_bohr[a]) / (0.01 * mass.sqrt());
        assert!((value - expected).abs() < 1e-8);
        moving_origin_error = moving_origin_error.max((wrong - expected).abs());
    }
    assert!(
        moving_origin_error > 1e-4,
        "fixture must distinguish a moving origin"
    );
}

#[test]
fn homonuclear_ir_is_dark_for_native_hf_and_dft_references() {
    for (method, functional) in [("RHF", ""), ("UHF", ""), ("ROHF", ""), ("RHF", "SVWN")] {
        let mut spec = mass_spec("H 0 0 0\nH 0 0 0.74", None);
        spec.method.method = method.into();
        spec.method.functional = functional.into();
        spec.engine.ir_step = Some(0.005);
        let result = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
        let ir = block(&result).infrared.as_ref().unwrap();
        assert_eq!(ir.dipole_evaluations, 2);
        assert!(
            ir.intensities_km_mol[0].unwrap() < 1e-8,
            "{method}/{functional}: {ir:?}"
        );
    }
}

#[test]
fn explicit_masses_scale_native_frequencies_without_changing_electronics() {
    let spec = mass_spec(OPTIMIZED_WATER, None);
    let baseline = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    let normal = block(&baseline).normal_modes.as_ref().unwrap();
    let masses: Vec<_> = normal.masses_u.iter().map(|m| 4.0 * m).collect();
    let scaled =
        qemicore_workflow::execute(&Ctx::new(), &mass_spec(OPTIMIZED_WATER, Some(&masses)))
            .unwrap();
    assert_eq!(scaled.energy, baseline.energy);
    assert_eq!(scaled.props, baseline.props);
    assert_eq!(scaled.symmetry, baseline.symmetry);
    assert_eq!(
        block(&scaled).asymmetry.to_bits(),
        block(&baseline).asymmetry.to_bits()
    );
    for (a, b) in block(&scaled)
        .wavenumbers
        .iter()
        .zip(&block(&baseline).wavenumbers)
    {
        assert!((2.0 * a - b).abs() < 1e-8);
    }
    assert!(
        (2.0 * block(&scaled).zero_point_energy - block(&baseline).zero_point_energy).abs() < 1e-14
    );
    let actual = block(&scaled).normal_modes.as_ref().unwrap();
    assert_eq!(actual.masses_u, masses);
    for (a, b) in actual.modes.iter().zip(&normal.modes) {
        assert!((a.reduced_mass_u - 4.0 * b.reduced_mass_u).abs() < 1e-10);
    }
    let before = thermo(&baseline);
    let after = thermo(&scaled);
    let shift = 1.5 * qemicore_common::units::BOLTZMANN_HARTREE_PER_KELVIN * 4.0_f64.ln();
    assert!((after.entropy_translational - before.entropy_translational - shift).abs() < 1e-16);
    assert!((after.entropy_rotational - before.entropy_rotational - shift).abs() < 1e-16);
    assert_eq!(after.symmetry_number, before.symmetry_number);
    assert_eq!(after.masses_u.as_ref(), Some(&masses));
    let restored: CalcResult =
        serde_json::from_value(serde_json::to_value(&scaled).unwrap()).unwrap();
    assert_eq!(restored.freq, scaled.freq);
    assert_eq!(restored.thermo, scaled.thermo);
    assert!(
        qemicore_common::report::markdown::render(&scaled)
            .unwrap()
            .contains("Explicit nuclear masses")
    );
}

#[test]
fn isotope_frequency_jobs_are_canonical_and_refuse_unused_or_invalid_masses() {
    let resolve = |s: &JobSpec| qemicore_workflow::settings::resolve(s).unwrap();
    let spec = mass_spec(OPTIMIZED_WATER, None);
    let id = resolve(&spec).spec.content_hash().unwrap();
    let defaults = vec![
        qemicore_mol::element::mass(8).unwrap(),
        qemicore_mol::element::mass(1).unwrap(),
        qemicore_mol::element::mass(1).unwrap(),
    ];
    let explicit = resolve(&mass_spec(OPTIMIZED_WATER, Some(&defaults)));
    assert_eq!(explicit.spec.content_hash().unwrap(), id);
    assert!(explicit.spec.engine.thermo.unwrap().masses_u.is_none());
    let mut changed = mass_spec(OPTIMIZED_WATER, Some(&[16.0, 1.0, 2.0]));
    let enabled = resolve(&changed);
    let changed_id = enabled.spec.content_hash().unwrap();
    assert_ne!(changed_id, id);
    assert_eq!(
        resolve(&enabled.spec).spec.content_hash().unwrap(),
        changed_id
    );
    changed.engine.thermo.as_mut().unwrap().masses_u = Some(vec![16.0, 2.0, 1.0]);
    assert_ne!(resolve(&changed).spec.content_hash().unwrap(), changed_id);
    for masses in [
        vec![],
        vec![1.0],
        vec![16.0, 0.0, 1.0],
        vec![16.0, -1.0, 1.0],
        vec![16.0, 1e7, 1.0],
    ] {
        assert!(
            qemicore_workflow::settings::resolve(&mass_spec(OPTIMIZED_WATER, Some(&masses)))
                .is_err()
        );
    }
    for prop in ["energy", "gradient", "optimize", "saddle", "irc"] {
        changed.task.prop = prop.into();
        assert!(qemicore_workflow::settings::resolve(&changed).is_err());
    }
    let old = frequencies(OPTIMIZED_WATER);
    assert!(
        serde_json::to_value(thermo(&old))
            .unwrap()
            .get("masses_u")
            .is_none()
    );
}

#[test]
fn isotope_labels_change_rotational_symmetry_and_are_thread_repeatable() {
    let spec = mass_spec("H 0 0 0\nH 0 0 0.74", Some(&[1.0, 2.0]));
    let mut reference = None;
    for threads in [1, 2, 4] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| qemicore_workflow::execute(&Ctx::new(), &spec).unwrap());
        assert!(result.error.is_none(), "{:?}", result.error);
        assert_eq!(thermo(&result).symmetry_number, Some(1));
        assert_eq!(
            block(&result).normal_modes.as_ref().unwrap().symbols,
            ["H", "H"]
        );
        let actual = serde_json::to_value((&result.freq, &result.thermo)).unwrap();
        if let Some(expected) = &reference {
            assert_eq!(&actual, expected);
        } else {
            reference = Some(actual);
        }
    }
    let water = qemicore_workflow::execute(
        &Ctx::new(),
        &mass_spec(OPTIMIZED_WATER, Some(&[16.0, 1.0, 2.0])),
    )
    .unwrap();
    assert_eq!(thermo(&water).symmetry_number, Some(1));
    assert_eq!(block(&water).wavenumbers.len(), 3);
}

/// The published RHF/STO-3G harmonic frequencies of water.
///
/// `2170` bend, `4140` symmetric stretch, `4391` antisymmetric stretch. The
/// tolerance is 5 cm⁻¹ — tight enough that a one-percent error in either
/// physical constant fails, loose enough that the exact geometry the reference
/// used does not have to be reproduced to the last digit.
#[test]
fn water_matches_the_published_rhf_sto3g_frequencies() {
    let result = frequencies(OPTIMIZED_WATER);
    assert_eq!(result.status, Status::Ok, "{:?}", result.warnings);
    let freq = block(&result);

    assert_eq!(freq.wavenumbers.len(), 3, "3N - 6 = 3 for water");
    for (got, published) in freq.wavenumbers.iter().zip([2170.0, 4139.8, 4390.9]) {
        assert!(
            (got - published).abs() < 5.0,
            "{got:.1} cm-1 against the published {published:.1}"
        );
    }
}

/// Zero imaginary modes: the structure is confirmed a minimum, which is the
/// question the calculation exists to answer.
#[test]
fn the_optimized_structure_is_confirmed_a_minimum() {
    let freq = frequencies(OPTIMIZED_WATER);
    let freq = block(&freq);
    assert_eq!(freq.imaginary, 0);
    assert!(freq.wavenumbers.iter().all(|w| *w > 0.0));
}

/// A structure that is *not* a minimum produces an imaginary mode.
///
/// Without this the minimum check could be a constant "yes" — it would pass the
/// literature comparison above and every other test here, and would be worse
/// than no check because it would be believed. Linear water is a saddle: the
/// bend is unstable, so bending away from 180° lowers the energy in both
/// directions.
#[test]
fn a_saddle_point_shows_an_imaginary_mode() {
    // Linear, and stretched to near the O-H distance of the bent minimum so the
    // stretches stay real and only the bend goes soft.
    let result = frequencies("3\nlinear water\nO 0.0 0.0 0.0\nH 0.0 0.0 0.99\nH 0.0 0.0 -0.99\n");
    let freq = block(&result);
    assert!(
        freq.imaginary >= 1,
        "linear water is a saddle; got {:?}",
        freq.wavenumbers
    );
    assert!(
        freq.wavenumbers[0] < 0.0,
        "an imaginary mode sorts first and is reported negative"
    );
    // A linear molecule has 3N - 5 = 4 modes, not 3. The rank being discovered
    // rather than assumed is what makes this come out right.
    assert_eq!(freq.wavenumbers.len(), 4, "{:?}", freq.wavenumbers);
    let modes = &freq.normal_modes.as_ref().unwrap().modes;
    assert_eq!(modes.len(), 4);
    assert!(
        modes[0]
            .displacements
            .iter()
            .flatten()
            .any(|d| d.abs() > 0.1)
    );
}

#[test]
fn normal_mode_vectors_round_trip_and_diagonalize_the_native_hessian() {
    use qemicore_common::units::{ELECTRON_MASSES_PER_U, WAVENUMBERS_PER_HARTREE};
    let result = frequencies(OPTIMIZED_WATER);
    let freq = block(&result);
    let normal = freq.normal_modes.as_ref().unwrap();
    assert_eq!(normal.symbols, ["O", "H", "H"]);
    assert_eq!(normal.modes.len(), freq.wavenumbers.len());
    let mol =
        qemicore_mol::io::parse(OPTIMIZED_WATER, qemicore_mol::io::Format::Xyz, 0, 1).unwrap();
    for (atom, position) in mol.atoms.iter().zip(&normal.geometry_bohr) {
        assert_eq!(
            [
                atom.position.x.to_bits(),
                atom.position.y.to_bits(),
                atom.position.z.to_bits()
            ],
            position.map(f64::to_bits)
        );
    }
    let ctx = Ctx::new();
    let engine = qemicore_ints::MdEngine::new();
    let hessian = qemicore_opt::hessian::build(&ctx, &mol, freq.step, |ctx, mol| {
        let basis = qemicore_basis::BasisSet::build("STO-3G", mol)?;
        let scf = qemicore_scf::rhf::run(
            ctx,
            mol,
            &basis,
            &engine,
            qemicore_scf::ScfSettings::default(),
        )?;
        let gradient = qemicore_scf::grad::analytic::gradient(ctx, mol, &basis, &scf)?;
        Ok((scf.energy_total, gradient))
    })
    .unwrap();
    let masses: Vec<_> = normal
        .masses_u
        .iter()
        .map(|m| m * ELECTRON_MASSES_PER_U)
        .collect();
    let rigid = qemicore_opt::project::RigidModes::mass_weighted(&mol, &masses);
    let p = rigid.projector();
    let mut weighted = hessian.matrix;
    for i in 0..9 {
        for j in 0..9 {
            weighted.set(
                i,
                j,
                weighted.get(i, j) / (masses[i / 3] * masses[j / 3]).sqrt(),
            );
        }
    }
    let projected = p.matmul(&weighted).unwrap().matmul(&p).unwrap();
    let mut qs = Vec::new();
    for (mode, nu) in normal.modes.iter().zip(&freq.wavenumbers) {
        assert_eq!(mode.displacements.len(), 3);
        let d: Vec<_> = mode.displacements.iter().flatten().copied().collect();
        assert!((d.iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 1e-12);
        let mass: f64 = d
            .iter()
            .enumerate()
            .map(|(i, x)| normal.masses_u[i / 3] * x * x)
            .sum();
        assert!((mass - mode.reduced_mass_u).abs() < 1e-12);
        let q: Vec<_> = d
            .iter()
            .enumerate()
            .map(|(i, x)| x * (normal.masses_u[i / 3] / mode.reduced_mass_u).sqrt())
            .collect();
        assert!(rigid.rigid_fraction(&q) < 1e-14);
        let lambda = (nu / WAVENUMBERS_PER_HARTREE).powi(2).copysign(*nu);
        for i in 0..9 {
            let hq: f64 = (0..9).map(|j| projected.get(i, j) * q[j]).sum();
            assert!((hq - lambda * q[i]).abs() < 1e-11);
        }
        qs.push(q);
    }
    for (i, a) in qs.iter().enumerate() {
        for (j, b) in qs.iter().enumerate() {
            let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            assert!((dot - f64::from(u8::from(i == j))).abs() < 1e-12);
        }
    }
    let report = qemicore_common::report::markdown::render(&result).unwrap();
    assert!(report.contains("Normal-mode vectors") && report.contains("effective mass / u"));
    let mut document = serde_json::to_value(&result).unwrap();
    let restored: CalcResult = serde_json::from_value(document.clone()).unwrap();
    assert_eq!(restored.freq, result.freq);
    document["freq"]
        .as_object_mut()
        .unwrap()
        .remove("normal_modes");
    let legacy: CalcResult = serde_json::from_value(document).unwrap();
    assert!(legacy.freq.unwrap().normal_modes.is_none());
}

#[test]
fn normal_modes_are_bitwise_repeatable_and_an_atom_has_no_vibrations() {
    let mut reference = None;
    for threads in [1, 2, 4] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| frequencies(OPTIMIZED_WATER));
        let normal = result.freq.unwrap().normal_modes.unwrap();
        let bits: Vec<_> = normal
            .modes
            .iter()
            .flat_map(|mode| {
                mode.displacements
                    .iter()
                    .flatten()
                    .copied()
                    .chain(std::iter::once(mode.reduced_mass_u))
            })
            .map(f64::to_bits)
            .collect();
        if let Some(expected) = &reference {
            assert_eq!(&bits, expected);
        } else {
            reference = Some(bits);
        }
    }
    let atom = frequencies("He 0 0 0");
    let freq = block(&atom);
    assert!(freq.wavenumbers.is_empty());
    let normal = freq.normal_modes.as_ref().unwrap();
    assert!(normal.modes.is_empty());
    assert_eq!(normal.symbols, ["He"]);
}

/// Frequencies at a geometry that is not stationary are not frequencies of
/// anything, and the job says so rather than printing them silently.
///
/// Both halves are asserted: the warning, and the independent evidence in the
/// rigid-body diagnostic. The second is what makes this a measurement rather
/// than a policy — the warning fires off the gradient, the diagnostic comes
/// from the Hessian, and they agree.
#[test]
fn a_non_stationary_geometry_warns_and_shows_it_in_the_rigid_modes() {
    let result =
        frequencies("3\nnot optimized\nO 0.00 0.00 0.00\nH 0.00 0.85 0.65\nH 0.00 -0.85 0.65\n");
    assert_eq!(result.status, Status::Warn);
    assert!(
        result
            .warnings
            .iter()
            .any(|w| w.code == "FREQ_NOT_STATIONARY"),
        "{:?}",
        result.warnings
    );

    let strained = block(&result);
    let settled = frequencies(OPTIMIZED_WATER);
    let settled = block(&settled);
    let largest = |f: &FrequencyBlock| f.rigid.iter().fold(0.0_f64, |m, w| m.max(w.abs()));
    assert!(
        largest(strained) > 20.0 * largest(settled),
        "rigid-body curvature must expose a non-stationary point: {:.1} against {:.1} cm-1",
        largest(strained),
        largest(settled)
    );
}

/// The rigid-body modes of a converged structure are small compared with the
/// vibrations they sit beside.
///
/// Stated as a ratio rather than an absolute bound, because the residual
/// depends on how tightly the geometry was converged and the point is that it
/// is negligible *relative to the frequencies being reported*.
#[test]
fn the_rigid_modes_are_small_at_a_minimum() {
    let result = frequencies(OPTIMIZED_WATER);
    let freq = block(&result);
    let largest_rigid = freq.rigid.iter().fold(0.0_f64, |m, w| m.max(w.abs()));
    let smallest_real = freq
        .wavenumbers
        .iter()
        .fold(f64::MAX, |m: f64, w| m.min(w.abs()));
    assert!(
        largest_rigid < 0.05 * smallest_real,
        "largest rigid-body mode {largest_rigid:.1} cm-1 against the lowest \
         vibration {smallest_real:.1}"
    );
}

/// The two numerical diagnostics are small enough that the frequencies are
/// resolved, and they are *reported* rather than merely small.
#[test]
fn the_hessian_diagnostics_are_reported_and_small() {
    let result = frequencies(OPTIMIZED_WATER);
    let freq = block(&result);
    assert!(freq.step > 0.0, "the displacement must be recorded");
    // Diagonal force constants for water are near 0.5 Hartree/Bohr^2, so 1e-4
    // is a relative error of 2e-4 — three orders below the level at which a
    // frequency would move by 1 cm^-1.
    assert!(freq.asymmetry < 1e-4, "asymmetry {:.3e}", freq.asymmetry);
    assert!(
        freq.translational_residual < 1e-4,
        "translational residual {:.3e}",
        freq.translational_residual
    );
}

/// The zero-point energy is the sum over real modes, checked against the
/// frequencies reported beside it.
///
/// Independent arithmetic on the same block: if the two disagreed, one of them
/// is describing a different set of modes than the other.
#[test]
fn the_zero_point_energy_matches_the_reported_modes() {
    let result = frequencies(OPTIMIZED_WATER);
    let freq = block(&result);
    let expected = 0.5
        * freq
            .wavenumbers
            .iter()
            .filter(|w| **w > 0.0)
            .map(|w| w / qemicore_common::units::WAVENUMBERS_PER_HARTREE)
            .sum::<f64>();
    assert!(
        (freq.zero_point_energy - expected).abs() < 1e-12,
        "ZPE {} against {expected} from the reported modes",
        freq.zero_point_energy
    );
    // Water's ZPE is about 0.021 Hartree experimentally and Hartree-Fock
    // overshoots; this is a sanity band, not a reference comparison.
    assert!(
        (0.015..0.035).contains(&freq.zero_point_energy),
        "ZPE {} Hartree is outside any plausible band for water",
        freq.zero_point_energy
    );
}

/// The Hessian displacement is inside a frequency job's identity and nothing
/// else's.
#[test]
fn the_hessian_step_is_inside_a_frequency_jobs_identity_and_no_other() {
    let id = |extra: &str, prop: &str| {
        let json = format!(
            r#"{{"mol":{{"geom":"2\n\nH 0 0 0\nH 0 0 0.74\n"}},
                "task":{{"prop":"{prop}"}},
                "method":{{"method":"RHF","basis":"STO-3G"}}{extra}}}"#
        );
        let spec = JobSpec::from_json(&json).expect("spec");
        qemicore_workflow::settings::resolve(&spec).map(|r| {
            (
                r.spec.engine.hessian_step,
                r.spec.content_hash().expect("hash").short(),
            )
        })
    };

    let (step, _) = id("", "energy").expect("an energy job resolves");
    assert!(
        step.is_none(),
        "a single-point energy must carry no Hessian step in its identity"
    );

    let (materialized, coarse) = id("", "frequencies").expect("a frequency job resolves");
    assert!(
        materialized.is_some(),
        "a frequency job must record the step that produced its answer"
    );
    let (_, fine) =
        id(r#","engine":{"hessian_step":0.01}"#, "frequencies").expect("an explicit step resolves");
    assert_ne!(
        coarse, fine,
        "two Hessians at different displacements are different matrices and must \
         not share a run id"
    );

    assert!(
        id(r#","engine":{"hessian_step":0.01}"#, "energy").is_err(),
        "a Hessian step on an energy job applies to nothing and must be refused"
    );
}

// ── thermochemistry ──────────────────────────────────────────────────────

fn thermo(result: &CalcResult) -> &ThermoBlock {
    result.thermo.as_ref().expect("a thermochemistry block")
}

fn scaled_spec(scale: Option<f64>, entropy: &str) -> JobSpec {
    let mut document = serde_json::json!({
        "mol":{"geom":OPTIMIZED_WATER},
        "method":{"method":"RHF","basis":"STO-3G"},
        "task":{"prop":"frequencies"},
        "engine":{"thermo":{"entropy":entropy}}
    });
    if let Some(scale) = scale {
        document["engine"]["thermo"]["frequency_scale"] = scale.into();
    }
    JobSpec::from_json(&document.to_string()).unwrap()
}

#[test]
fn independent_thermal_scale_controls_are_canonical_and_refuse_unused_inputs() {
    let resolve = |s: &JobSpec| qemicore_workflow::settings::resolve(s).unwrap();
    for field in ["thermal_scale", "entropy_scale"] {
        for inherited in [1.0, 0.8] {
            let spec = scaled_spec(Some(inherited), "harmonic");
            let base = resolve(&spec).spec.content_hash().unwrap();
            let mut document = serde_json::to_value(&spec).unwrap();
            document["engine"]["thermo"][field] = inherited.into();
            let redundant: JobSpec = serde_json::from_value(document.clone()).unwrap();
            let resolved = resolve(&redundant);
            assert_eq!(resolved.spec.content_hash().unwrap(), base);
            assert!(
                serde_json::to_value(&resolved.spec).unwrap()["engine"]["thermo"]
                    .get(field)
                    .is_none()
            );
            for scale in [0.6, 1.1] {
                document["engine"]["thermo"][field] = scale.into();
                let changed: JobSpec = serde_json::from_value(document.clone()).unwrap();
                let resolved = resolve(&changed);
                let id = resolved.spec.content_hash().unwrap();
                assert_ne!(id, base);
                assert_eq!(resolve(&resolved.spec).spec.content_hash().unwrap(), id);
                assert_eq!(
                    qemicore_workflow::plan(&changed, u64::MAX).unwrap().run_id,
                    id.short()
                );
            }
        }
        let mut spec = scaled_spec(Some(0.8), "harmonic");
        for value in [0.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let thermo = spec.engine.thermo.as_mut().unwrap();
            if field == "thermal_scale" {
                thermo.thermal_scale = Some(value);
            } else {
                thermo.entropy_scale = Some(value);
            }
            assert!(matches!(qemicore_workflow::settings::resolve(&spec),
                Err(qemicore_common::QError::InvalidInput { field: name, .. }) if name == format!("thermo.{field}")));
        }
        let settings = spec.engine.thermo.as_mut().unwrap();
        settings.thermal_scale = Some(1.0);
        settings.entropy_scale = Some(1.0);
        let resolved = resolve(&spec);
        assert_eq!(resolved.thermo.unwrap().thermal_scale, Some(1.0));
        assert_eq!(resolved.thermo.unwrap().entropy_scale, Some(1.0));
        for prop in [
            "energy",
            "gradient",
            "optimize",
            "saddle",
            "irc",
            "polarizability",
            "resource",
        ] {
            spec.task.prop = prop.into();
            assert!(qemicore_workflow::settings::resolve(&spec).is_err());
        }
    }
}

#[test]
fn independent_thermal_scales_preserve_native_spectra_and_separate_components() {
    for entropy in ["harmonic", "quasi-rrho"] {
        let mut spec = scaled_spec(Some(0.8), entropy);
        spec.mol.geom = "H 0 0 0\nH 0 0 0.74".into();
        spec.engine.ir_step = Some(0.005);
        spec.engine.raman_step = Some(0.005);
        spec.engine.raman_field = Some(0.001);
        spec.engine.thermo.as_mut().unwrap().masses_u = Some(vec![2.0, 2.0]);
        spec.engine.thermo.as_mut().unwrap().zpe_scale = Some(0.9);
        let base = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
        spec.engine.thermo.as_mut().unwrap().thermal_scale = Some(0.1);
        let thermal = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
        spec.engine.thermo.as_mut().unwrap().entropy_scale = Some(0.02);
        let combined = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
        for result in [&base, &thermal, &combined] {
            assert!(result.error.is_none());
        }
        for result in [&thermal, &combined] {
            assert_eq!(result.freq, base.freq);
            assert_eq!(result.energy, base.energy);
            assert_eq!(
                thermo(result).zero_point_energy.to_bits(),
                thermo(&base).zero_point_energy.to_bits()
            );
            assert_eq!(
                thermo(result).entropy_translational.to_bits(),
                thermo(&base).entropy_translational.to_bits()
            );
            assert_eq!(
                thermo(result).entropy_rotational.to_bits(),
                thermo(&base).entropy_rotational.to_bits()
            );
            assert_eq!(
                thermo(result).entropy_electronic.to_bits(),
                thermo(&base).entropy_electronic.to_bits()
            );
            assert_eq!(thermo(result).masses_u, thermo(&base).masses_u);
        }
        let (before, energy, after) = (thermo(&base), thermo(&thermal), thermo(&combined));
        assert_eq!(energy.entropy.to_bits(), before.entropy.to_bits());
        assert_eq!(energy.low_frequencies, before.low_frequencies);
        assert_eq!(thermal.warnings, base.warnings);
        assert!(energy.thermal_energy > before.thermal_energy);
        let shift = energy.thermal_energy - before.thermal_energy;
        assert!((energy.enthalpy - before.enthalpy - shift).abs() < 1e-16);
        assert!((energy.gibbs - before.gibbs - shift).abs() < 1e-16);
        assert_eq!(
            after.thermal_energy.to_bits(),
            energy.thermal_energy.to_bits()
        );
        assert_eq!(after.enthalpy.to_bits(), energy.enthalpy.to_bits());
        assert_ne!(
            after.entropy_vibrational.to_bits(),
            energy.entropy_vibrational.to_bits()
        );
        assert!(
            (after.gibbs - energy.gibbs + after.temperature * (after.entropy - energy.entropy))
                .abs()
                < 1e-16
        );
        assert_eq!(after.low_frequencies.len(), 1);
        assert_eq!(
            combined
                .warnings
                .iter()
                .any(|w| w.code == "THERMO_LOW_FREQUENCY"),
            entropy == "harmonic"
        );
        let restored: CalcResult =
            serde_json::from_value(serde_json::to_value(&combined).unwrap()).unwrap();
        assert_eq!(restored.thermo, combined.thermo);
        let old = serde_json::to_value(&base).unwrap();
        assert!(old["thermo"].get("thermal_scale").is_none());
        assert!(old["thermo"].get("entropy_scale").is_none());
        let legacy: CalcResult = serde_json::from_value(old).unwrap();
        assert_eq!(legacy.thermo, base.thermo);
        let report = qemicore_common::report::markdown::render(&combined).unwrap();
        assert!(report.contains("Independent thermal vibrational frequency scale: `0.1`"));
        assert!(report.contains("Independent vibrational entropy frequency scale: `0.02`"));
        assert!(report.contains("not a single partition function"));
    }
}

#[test]
fn independent_thermal_scales_are_thread_repeatable_and_entropy_controls_warnings() {
    let mut spec = scaled_spec(Some(0.02), "harmonic");
    spec.mol.geom = "H 0 0 0\nH 0 0 0.74".into();
    spec.engine.thermo.as_mut().unwrap().thermal_scale = Some(0.1);
    spec.engine.thermo.as_mut().unwrap().entropy_scale = Some(1.0);
    spec.engine.thermo.as_mut().unwrap().zpe_scale = Some(0.9);
    let mut reference = None;
    for threads in [1, 2, 4] {
        let ctx = Ctx::new();
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| qemicore_workflow::execute(&ctx, &spec).unwrap());
        assert!(result.error.is_none());
        assert!(thermo(&result).low_frequencies.is_empty());
        assert!(
            !result
                .warnings
                .iter()
                .any(|w| w.code == "THERMO_LOW_FREQUENCY")
        );
        let encoded = serde_json::to_string(&(result.freq, result.thermo)).unwrap();
        if let Some(expected) = &reference {
            assert_eq!(&encoded, expected);
        }
        reference = Some(encoded);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn independent_zpe_changes_energy_corrections_without_changing_native_spectra() {
    for entropy in ["harmonic", "quasi-rrho"] {
        let mut spec = scaled_spec(Some(0.8), entropy);
        spec.mol.geom = "H 0 0 0\nH 0 0 0.74".into();
        spec.engine.ir_step = Some(0.005);
        spec.engine.raman_step = Some(0.005);
        spec.engine.thermo.as_mut().unwrap().masses_u = Some(vec![2.0, 2.0]);
        let base = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
        spec.engine.thermo.as_mut().unwrap().zpe_scale = Some(0.9);
        let scaled = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
        assert!(base.error.is_none() && scaled.error.is_none());
        assert_eq!(scaled.freq, base.freq);
        assert_eq!(scaled.energy, base.energy);
        assert_eq!(scaled.warnings, base.warnings);
        let (before, after) = (thermo(&base), thermo(&scaled));
        let expected = 0.9 * block(&base).zero_point_energy;
        assert!((after.zero_point_energy - expected).abs() < 1e-15);
        let shift = after.zero_point_energy - before.zero_point_energy;
        for (a, b) in [
            (after.thermal_energy, before.thermal_energy),
            (after.enthalpy, before.enthalpy),
            (after.gibbs, before.gibbs),
        ] {
            assert!((a - b - shift).abs() < 1e-16);
        }
        let mut remaining = after.clone();
        remaining.zpe_scale = None;
        remaining.zero_point_energy = before.zero_point_energy;
        remaining.thermal_energy = before.thermal_energy;
        remaining.enthalpy = before.enthalpy;
        remaining.gibbs = before.gibbs;
        assert_eq!(
            &remaining, before,
            "every other thermochemical field is unchanged"
        );
        let restored: CalcResult =
            serde_json::from_value(serde_json::to_value(&scaled).unwrap()).unwrap();
        assert_eq!(restored.thermo, scaled.thermo);
        let old = serde_json::to_value(&base).unwrap();
        assert!(old["thermo"].get("zpe_scale").is_none());
        let legacy: CalcResult = serde_json::from_value(old).unwrap();
        assert_eq!(legacy.thermo, base.thermo);
        let report = qemicore_common::report::markdown::render(&scaled).unwrap();
        assert!(report.contains("Independent zero-point-energy scale: `0.9`"));
        assert!(report.contains("not multiplied by the thermal-frequency scale"));
    }
}

#[test]
fn independent_zpe_identity_inherits_or_overrides_and_refuses_unused_settings() {
    let resolve = |s: &JobSpec| qemicore_workflow::settings::resolve(s).unwrap();
    for thermal_scale in [1.0, 0.8] {
        let mut spec = scaled_spec(Some(thermal_scale), "harmonic");
        let base = resolve(&spec);
        let id = base.spec.content_hash().unwrap();
        spec.engine.thermo.as_mut().unwrap().zpe_scale = Some(thermal_scale);
        let redundant = resolve(&spec);
        assert_eq!(redundant.spec.content_hash().unwrap(), id);
        assert!(
            redundant
                .spec
                .engine
                .thermo
                .as_ref()
                .unwrap()
                .zpe_scale
                .is_none()
        );
        assert!(
            serde_json::to_value(&redundant.spec).unwrap()["engine"]["thermo"]
                .get("zpe_scale")
                .is_none()
        );
        for zpe in [0.9, 1.1] {
            spec.engine.thermo.as_mut().unwrap().zpe_scale = Some(zpe);
            let changed = resolve(&spec);
            let changed_id = changed.spec.content_hash().unwrap();
            assert_ne!(changed_id, id);
            assert_eq!(
                resolve(&changed.spec).spec.content_hash().unwrap(),
                changed_id
            );
            assert_eq!(
                qemicore_workflow::plan(&spec, u64::MAX).unwrap().run_id,
                changed_id.short()
            );
        }
    }
    let mut spec = scaled_spec(Some(0.8), "harmonic");
    spec.engine.thermo.as_mut().unwrap().zpe_scale = Some(1.0);
    assert_eq!(
        resolve(&spec)
            .spec
            .engine
            .thermo
            .as_ref()
            .unwrap()
            .zpe_scale
            .map(f64::to_bits),
        Some(1.0_f64.to_bits())
    );
    for value in [0.0, -0.5, f64::NAN, f64::INFINITY] {
        spec.engine.thermo.as_mut().unwrap().zpe_scale = Some(value);
        assert!(matches!(qemicore_workflow::settings::resolve(&spec),
            Err(qemicore_common::QError::InvalidInput { field, .. }) if field == "thermo.zpe_scale"));
    }
    spec.engine.thermo.as_mut().unwrap().zpe_scale = Some(0.9);
    for prop in [
        "energy",
        "gradient",
        "optimize",
        "saddle",
        "irc",
        "polarizability",
    ] {
        spec.task.prop = prop.into();
        assert!(qemicore_workflow::settings::resolve(&spec).is_err());
    }
}

#[test]
fn independent_zpe_is_thread_repeatable_and_does_not_move_soft_mode_warnings() {
    let mut spec = scaled_spec(Some(0.02), "harmonic");
    let base = qemicore_workflow::execute(&Ctx::new(), &spec).unwrap();
    spec.engine.thermo.as_mut().unwrap().zpe_scale = Some(0.9);
    let mut reference = None;
    for threads in [1, 2, 4] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| qemicore_workflow::execute(&Ctx::new(), &spec).unwrap());
        assert!(result.error.is_none());
        assert_eq!(
            thermo(&result).low_frequencies,
            thermo(&base).low_frequencies
        );
        assert_eq!(result.warnings, base.warnings);
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.code == "THERMO_LOW_FREQUENCY")
        );
        let encoded = serde_json::to_string(thermo(&result)).unwrap();
        if let Some(expected) = &reference {
            assert_eq!(&encoded, expected);
        }
        reference = Some(encoded);
    }
}

#[test]
fn scaling_changes_only_thermochemical_vibrations_and_round_trips() {
    for entropy in ["harmonic", "quasi-rrho"] {
        let baseline =
            qemicore_workflow::execute(&Ctx::new(), &scaled_spec(None, entropy)).unwrap();
        let scaled =
            qemicore_workflow::execute(&Ctx::new(), &scaled_spec(Some(0.8), entropy)).unwrap();
        assert!(baseline.error.is_none() && scaled.error.is_none());
        assert_eq!(
            baseline.freq, scaled.freq,
            "raw frequencies and modes must stay unchanged"
        );
        assert_eq!(baseline.energy, scaled.energy);
        let (before, after) = (thermo(&baseline), thermo(&scaled));
        assert_eq!(
            after.frequency_scale.map(f64::to_bits),
            Some(0.8_f64.to_bits())
        );
        assert!((after.zero_point_energy - 0.8 * before.zero_point_energy).abs() < 1e-14);
        assert_ne!(after.gibbs.to_bits(), before.gibbs.to_bits());
        assert_eq!(
            after.entropy_translational.to_bits(),
            before.entropy_translational.to_bits()
        );
        assert_eq!(
            after.entropy_rotational.to_bits(),
            before.entropy_rotational.to_bits()
        );
        assert_eq!(
            after.entropy_electronic.to_bits(),
            before.entropy_electronic.to_bits()
        );
        let document = serde_json::to_value(&scaled).unwrap();
        let restored: CalcResult = serde_json::from_value(document).unwrap();
        assert_eq!(restored.thermo, scaled.thermo);
        let report = qemicore_common::report::markdown::render(&scaled).unwrap();
        assert!(report.contains("User-supplied vibrational frequency scale: `0.8`"));
        assert!(report.contains("normal modes remain unscaled"));
        let mut old = serde_json::to_value(&baseline).unwrap();
        assert!(old["thermo"].get("frequency_scale").is_none());
        old["thermo"]
            .as_object_mut()
            .unwrap()
            .remove("frequency_scale");
        let legacy: CalcResult = serde_json::from_value(old).unwrap();
        assert!(thermo(&legacy).frequency_scale.is_none());
    }
}

#[test]
fn scaling_identity_and_refusals_preserve_the_default_request() {
    let resolve = |spec: &JobSpec| qemicore_workflow::settings::resolve(spec).unwrap();
    let default = resolve(&scaled_spec(None, "harmonic"));
    let unit = resolve(&scaled_spec(Some(1.0), "harmonic"));
    assert_eq!(
        default.spec.content_hash().unwrap(),
        unit.spec.content_hash().unwrap()
    );
    let document = serde_json::to_value(&unit.spec).unwrap();
    assert!(
        document["engine"]["thermo"]
            .get("frequency_scale")
            .is_none()
    );
    let scaled = resolve(&scaled_spec(Some(0.8), "harmonic"));
    assert_ne!(
        default.spec.content_hash().unwrap(),
        scaled.spec.content_hash().unwrap()
    );
    assert_eq!(
        resolve(&scaled.spec).spec.content_hash().unwrap(),
        scaled.spec.content_hash().unwrap()
    );
    assert_ne!(
        resolve(&scaled_spec(Some(0.9), "harmonic"))
            .spec
            .content_hash()
            .unwrap(),
        scaled.spec.content_hash().unwrap()
    );
    for scale in [0.0, -0.5, f64::NAN, f64::INFINITY] {
        let mut spec = scaled_spec(None, "harmonic");
        spec.engine.thermo.as_mut().unwrap().frequency_scale = Some(scale);
        assert!(qemicore_workflow::settings::resolve(&spec).is_err());
    }
    for prop in ["energy", "gradient", "irc", "saddle"] {
        let mut spec = scaled_spec(Some(0.8), "harmonic");
        spec.task.prop = prop.into();
        assert!(qemicore_workflow::settings::resolve(&spec).is_err());
    }
}

#[test]
fn scaled_thermochemistry_is_bitwise_repeatable_and_reports_scaled_soft_modes() {
    let mut reference = None;
    for threads in [1, 2, 4] {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                qemicore_workflow::execute(&Ctx::new(), &scaled_spec(Some(0.02), "harmonic"))
                    .unwrap()
            });
        assert!(result.error.is_none());
        let t = thermo(&result);
        assert_eq!(t.low_frequencies.len(), 3);
        for (raw, scaled) in block_freq(&result)
            .wavenumbers
            .iter()
            .zip(&t.low_frequencies)
        {
            assert_eq!((raw * 0.02).to_bits(), scaled.to_bits());
        }
        assert!(
            result
                .warnings
                .iter()
                .any(|w| w.code == "THERMO_LOW_FREQUENCY")
        );
        let bits: Vec<_> = [
            t.zero_point_energy,
            t.thermal_energy,
            t.enthalpy,
            t.gibbs,
            t.entropy,
            t.entropy_vibrational,
        ]
        .into_iter()
        .chain(t.low_frequencies.iter().copied())
        .map(f64::to_bits)
        .collect();
        if let Some(expected) = &reference {
            assert_eq!(&bits, expected);
        } else {
            reference = Some(bits);
        }
    }
}

/// Entropy in cal/(mol K), the unit the tables quote.
fn molar_entropy(block: &ThermoBlock) -> f64 {
    block.entropy / qemicore_common::units::HARTREE_PER_KJ_MOL * 1000.0 / 4.184
}

/// A frequency job produces thermochemistry, and the free energy is the
/// electronic energy plus the correction.
///
/// The correction is reported separately from the total on purpose: a caller
/// recomputing at another temperature must not have to unpick an electronic
/// energy from a free energy, and a correction added twice is the mistake the
/// separation exists to prevent.
#[test]
fn a_frequency_job_reports_a_free_energy_correction() {
    let result = frequencies(OPTIMIZED_WATER);
    let block = thermo(&result);

    assert_eq!(block.shape, "nonlinear");
    assert_eq!(block.symmetry_number, Some(2), "water is C2v");
    // Compared exactly, and deliberately: these are the defaults echoed back
    // rather than computed values, so anything but the literal constant means
    // the conditions the answer was produced at are not the ones reported with
    // it.
    assert!((block.temperature - 298.15).abs() < f64::EPSILON);
    assert!(
        (block.pressure - 100_000.0).abs() < f64::EPSILON,
        "one bar, the IUPAC standard state, not one atmosphere"
    );

    // The zero-point energy is the same one the frequency block reports.
    let freq = block_freq(&result);
    assert!((block.zero_point_energy - freq.zero_point_energy).abs() < 1e-15);

    // H > U > ZPE, and G is below H because the entropy term is positive.
    assert!(block.thermal_energy > block.zero_point_energy);
    assert!(block.enthalpy > block.thermal_energy);
    assert!(block.gibbs < block.enthalpy);

    // The four entropy terms sum to the total that is reported beside them.
    let sum = block.entropy_translational
        + block.entropy_rotational
        + block.entropy_vibrational
        + block.entropy_electronic;
    assert!((sum - block.entropy).abs() < 1e-18);
}

fn block_freq(result: &CalcResult) -> &FrequencyBlock {
    result.freq.as_ref().expect("a frequency block")
}

/// Water's standard molar entropy through the whole engine, against the
/// published value.
///
/// `188.8 J/(mol K)` is `45.12 cal/(mol K)`. The gap is the RHF/STO-3G geometry
/// — moments of inertia go as `r²` and this bond is 3% long — and it is
/// accounted for to better than a tenth in `qemicore_opt::thermo`'s own tests.
#[test]
fn water_reproduces_its_standard_molar_entropy_end_to_end() {
    let result = frequencies(OPTIMIZED_WATER);
    let entropy = molar_entropy(thermo(&result));
    assert!(
        (entropy - 45.12).abs() < 0.3,
        "water S = {entropy:.3} cal/(mol K), published 45.12"
    );
}

/// Temperature and pressure are inside a frequency job's identity, and inside
/// nothing else's.
///
/// A free energy is a function of both, so two jobs differing in either are
/// different calculations. And a thermochemistry block on a single-point energy
/// applies to nothing, so it is refused rather than accepted and discarded.
#[test]
fn the_conditions_are_inside_a_frequency_jobs_identity_and_no_other() {
    let id = |extra: &str, prop: &str| {
        let json = format!(
            r#"{{"mol":{{"geom":"2\n\nH 0 0 0\nH 0 0 0.74\n"}},
                "task":{{"prop":"{prop}"}},
                "method":{{"method":"RHF","basis":"STO-3G"}}{extra}}}"#
        );
        let spec = JobSpec::from_json(&json).expect("spec");
        qemicore_workflow::settings::resolve(&spec)
            .map(|r| r.spec.content_hash().expect("hash").short())
    };

    let cold = id(
        r#","engine":{"thermo":{"temperature":200.0}}"#,
        "frequencies",
    )
    .expect("resolves");
    let hot = id(
        r#","engine":{"thermo":{"temperature":400.0}}"#,
        "frequencies",
    )
    .expect("resolves");
    assert_ne!(
        cold, hot,
        "two free energies at different temperatures are different numbers"
    );

    assert!(
        id(r#","engine":{"thermo":{"temperature":400.0}}"#, "energy").is_err(),
        "thermochemical conditions on an energy job apply to nothing"
    );
}

/// Raising the temperature lowers the free energy, because the entropy term
/// grows.
///
/// A property of the thermodynamics rather than a reference value, and it is
/// the check that says the temperature reaches the arithmetic at all — a
/// correction that ignored it would pass every comparison above.
#[test]
fn a_higher_temperature_lowers_the_free_energy() {
    let at = |temperature: f64| {
        let json = format!(
            r#"{{"mol":{{"geom":{OPTIMIZED_WATER:?}}},
                "task":{{"prop":"frequencies"}},
                "method":{{"method":"RHF","basis":"STO-3G"}},
                "engine":{{"thermo":{{"temperature":{temperature}}}}}}}"#
        );
        let spec = JobSpec::from_json(&json).expect("spec");
        let result = qemicore_workflow::execute(&Ctx::new(), &spec).expect("execution");
        thermo(&result).gibbs
    };
    assert!(
        at(500.0) < at(200.0),
        "the entropy term grows with temperature: {} at 500 K against {} at 200 K",
        at(500.0),
        at(200.0)
    );
}

/// The entropy model is inside a frequency job's identity, and an unknown name
/// is refused rather than falling back to a default.
///
/// Both halves matter. Quasi-RRHO's damping weight is `0.9999` even at
/// 1000 cm⁻¹, so the two models give different entropies for every molecule —
/// this is not a display option and two jobs differing in it are different
/// calculations. And a misspelled model silently treated as harmonic would give
/// a caller who asked for quasi-RRHO the numbers they were trying to avoid.
#[test]
fn the_entropy_model_is_inside_the_identity_and_a_bad_name_is_refused() {
    let id = |extra: &str| {
        let json = format!(
            r#"{{"mol":{{"geom":"2\n\nH 0 0 0\nH 0 0 0.74\n"}},
                "task":{{"prop":"frequencies"}},
                "method":{{"method":"RHF","basis":"STO-3G"}}{extra}}}"#
        );
        let spec = JobSpec::from_json(&json).expect("spec");
        qemicore_workflow::settings::resolve(&spec)
            .map(|r| r.spec.content_hash().expect("hash").short())
    };

    let harmonic = id(r#","engine":{"thermo":{"entropy":"harmonic"}}"#).expect("resolves");
    let quasi = id(r#","engine":{"thermo":{"entropy":"quasi-rrho"}}"#).expect("resolves");
    assert_ne!(harmonic, quasi, "two entropy models are two calculations");
    assert_eq!(
        harmonic,
        id("").expect("resolves"),
        "harmonic is the default, so naming it explicitly must not fork the id"
    );
    assert!(
        id(r#","engine":{"thermo":{"entropy":"qrrho"}}"#).is_err(),
        "an unknown model name must be refused, not defaulted"
    );
}

/// Under quasi-RRHO the result says so, and the low-frequency warning is not
/// emitted — the model is the answer to it.
#[test]
fn quasi_rrho_is_recorded_and_supersedes_the_warning() {
    let spec = format!(
        r#"{{"mol":{{"geom":{OPTIMIZED_WATER:?}}},
            "task":{{"prop":"frequencies"}},
            "method":{{"method":"RHF","basis":"STO-3G"}},
            "engine":{{"thermo":{{"entropy":"quasi-rrho"}}}}}}"#
    );
    let spec = JobSpec::from_json(&spec).expect("spec");
    let result = qemicore_workflow::execute(&Ctx::new(), &spec).expect("execution");
    let block = thermo(&result);
    assert_eq!(block.entropy_model, "quasi-rrho");
    assert!(
        !result
            .warnings
            .iter()
            .any(|w| w.code == "THERMO_LOW_FREQUENCY"),
        "water has no soft mode, and under quasi-RRHO the warning would be advice \
         to do what was already done"
    );

    // Water is stiff, so the two models agree closely — but not exactly, which
    // is the property that makes the model part of the identity.
    let harmonic = thermo(&frequencies(OPTIMIZED_WATER)).entropy;
    let relative = (block.entropy - harmonic).abs() / harmonic;
    assert!(
        relative < 1e-4,
        "a stiff molecule barely moves: {relative:.2e}"
    );
    assert!(relative > 0.0, "and it does move");
}
