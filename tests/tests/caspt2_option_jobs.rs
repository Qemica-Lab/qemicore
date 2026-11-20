//! The IPEA shift and the regularisers of the CASPT2 diagonal denominators,
//! through the job layer.
//!
//! - **The library, to the bit.** A `CASPT2` job with
//!   `method.multireference.ipea_shift` or `regularizer` is
//!   [`qemicore_corr::mrpt::run`] with the same settings on CASSCF called
//!   directly; each state of a state average is
//!   [`caspt2::run_report_root`] on that state.
//! - **What the result says.** The IPEA shift that ran, the regulariser, and
//!   the second-order energy before its correction for the regulariser
//!   beside the corrected one the job reports.
//! - **Identity.** A job that names neither member has the canonical
//!   document it had before the members existed; a zero IPEA shift is the
//!   member left out; each option is another job.
//! - **Refusals.** NEVPT2, QD-NEVPT2, CASSCF and SCI refuse both members by
//!   name; a regulariser with a level shift is refused; the old
//!   `shift.kind = "ipea"` spelling stays a refusal.
//!
//! Nothing here is a cross-program check: the options were verified against
//! an independent dense implementation in the correlation crate
//! (`crates/qemicore-corr/tests/mrpt_caspt2_options.rs`), and the IPEA
//! convention follows OpenMolcas as read from its source.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::casscf;
use qemicore_corr::mrpt::{self, caspt2};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::dense::Matrix;

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const CAS44: &str = r#""task":{"active_space":{"electrons":4,"orbitals":4}}"#;
/// The NaH of the state-average fixture, on the LANL2DZ pair.
const NAH: &str = "Na 0 0 0\nH 0 0 1.887";

fn job(geom: &str, body: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom}}},{body}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// A water job in STO-3G with four electrons in four orbitals.
fn water(method: &str, block: &str) -> JobSpec {
    let controls = if block.is_empty() {
        String::new()
    } else {
        format!(r#","multireference":{block}"#)
    };
    job(
        WATER,
        &format!(r#""method":{{"method":"{method}","basis":"STO-3G"{controls}}},{CAS44}"#),
    )
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    }
}

/// The refusal a request meets at each entry point.
fn refusals(spec: &JobSpec) -> [QError; 3] {
    [
        refusal(workflow::execute(&Ctx::new(), spec)),
        workflow::plan(spec, u64::MAX).expect_err("plan"),
        workflow::settings::canonical_spec(spec).expect_err("canonical"),
    ]
}

fn id(spec: &JobSpec) -> String {
    workflow::plan(spec, u64::MAX).expect("plan").run_id
}

fn canonical(spec: &JobSpec) -> serde_json::Value {
    serde_json::to_value(workflow::settings::canonical_spec(spec).expect("canonical"))
        .expect("json")
}

/// The closed-shell reference of a job, built here the way the job builds
/// it, with the integrals the SCF kept.
struct Native {
    core: Matrix<f64>,
    overlap: Matrix<f64>,
    eri: Vec<f64>,
    coefficients: Matrix<f64>,
    occupied: usize,
    nuclear: f64,
}

fn native(ctx: &Ctx, spec: &JobSpec) -> Native {
    let resolved = workflow::resolve(spec).expect("resolve");
    let format = qemicore::mol::io::Format::classify(&spec.mol.geom).expect("format");
    let mol = qemicore::mol::io::parse(&spec.mol.geom, format, spec.mol.charge, 1).expect("mol");
    let basis = BasisSet::build(&resolved.spec.method.basis, &mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let kinetic = one(OneElectronOperator::Kinetic);
    let potential = one(OneElectronOperator::NuclearAttraction);
    let overlap = one(OneElectronOperator::Overlap);
    let settings = ScfSettings {
        keep_integrals: true,
        ..resolved.scf
    };
    let mut scf = rhf::run(ctx, &mol, &basis, &engine, settings).expect("scf");
    let eri = scf.eri.take().map_or_else(
        || {
            engine
                .eri_dense(ctx, &basis, Screening::default(), Derivative::Value)
                .expect("two-electron integrals")
        },
        qemicore_ints::EriArray::into_vec,
    );
    Native {
        core: kinetic.axpy(1.0, &potential).expect("core Hamiltonian"),
        overlap,
        eri,
        coefficients: scf.coefficients,
        occupied: scf.n_occupied,
        nuclear: scf.energy_nuclear,
    }
}

impl Native {
    fn reference(&self) -> casscf::Reference<'_> {
        casscf::Reference {
            core_hamiltonian: &self.core,
            overlap: &self.overlap,
            eri: &self.eri,
            coefficients: &self.coefficients,
            electrons: 2 * self.occupied,
            nuclear_repulsion: self.nuclear,
        }
    }

    fn window(&self) -> ActiveSpace {
        active::window(self.occupied, self.coefficients.cols(), 4, 4).expect("window")
    }
}

const PAIRS: Sector = Sector { alpha: 2, beta: 2 };

/// **A job with an IPEA shift or a regulariser is the library called with
/// the same settings, to the bit**, and its result lists the option, the
/// corrected energy and the energy before the correction.
#[test]
fn a_caspt2_job_with_an_option_is_the_library_called_directly_to_the_bit() {
    let ctx = Ctx::new();
    let reference = native(&ctx, &water("CASPT2", ""));
    let optimised = casscf::run(
        &ctx,
        &reference.reference(),
        &reference.window(),
        PAIRS,
        casscf::Settings::default(),
    )
    .expect("casscf");
    let plain = run(&water("CASPT2", ""));
    let plain_block = plain.multireference.as_ref().expect("block");
    let plain_info = plain_block.perturbation.as_ref().expect("perturbation");
    assert_eq!(plain_block.reported, "CASPT2");
    assert_eq!(plain_info.ipea_shift, Some(0.0));
    assert!(plain_info.regularizer.is_none() && plain_info.uncorrected.is_none());

    // Parameters large enough to act on denominators of order one: at the
    // customary 0.1 Eh a sigma-2 regulariser changes nothing here to the
    // last bit.
    for (block, ipea, regulariser, label, kind) in [
        (
            r#"{"ipea_shift":0.25}"#,
            0.25,
            caspt2::Regulariser::None,
            "CASPT2 (IPEA shift 0.25)",
            None,
        ),
        (
            r#"{"regularizer":{"kind":"sigma2","value":1.0}}"#,
            0.0,
            caspt2::Regulariser::SigmaTwo(1.0),
            "CASPT2 (sigma-2 1)",
            Some(("sigma2", 1.0)),
        ),
        (
            r#"{"regularizer":{"kind":"sigma1","value":0.5}}"#,
            0.0,
            caspt2::Regulariser::SigmaOne(0.5),
            "CASPT2 (sigma-1 0.5)",
            Some(("sigma1", 0.5)),
        ),
        (
            r#"{"ipea_shift":0.25,"regularizer":{"kind":"imaginary_diagonal","value":0.3}}"#,
            0.25,
            caspt2::Regulariser::Imaginary(0.3),
            "CASPT2 (IPEA shift 0.25, diagonal imaginary shift 0.3)",
            Some(("imaginary_diagonal", 0.3)),
        ),
    ] {
        let settings = mrpt::Settings {
            nevpt2: None,
            caspt2: Some(caspt2::Settings {
                ipea,
                regulariser,
                ..caspt2::Settings::default()
            }),
        };
        let baseline = mrpt::run(&ctx, &optimised, &settings).expect("baseline");
        let direct = baseline.caspt2.as_ref().expect("caspt2");
        assert_eq!(direct.label(), label);
        let entry = baseline
            .entries
            .iter()
            .find(|entry| entry.method == label)
            .unwrap_or_else(|| panic!("no {label} line"));

        let result = run(&water("CASPT2", block));
        let reported = result.multireference.as_ref().expect("block");
        let info = reported.perturbation.as_ref().expect("perturbation");
        println!(
            "{label}: {:.10} (E2 {:+.8}, uncorrected {:?})",
            result.energy.total, entry.correction, direct.shifted_correction
        );
        assert_eq!(reported.reported, label);
        assert_eq!(
            result.energy.total.to_bits(),
            entry.energy_total.to_bits(),
            "{label}"
        );
        assert_eq!(info.ipea_shift, Some(ipea), "{label}");
        assert_eq!(
            info.regularizer
                .as_ref()
                .map(|r| (r.kind.as_str(), r.value)),
            kind,
            "{label}"
        );
        // The energy before the correction for the regulariser, beside the
        // corrected one; an IPEA shift alone is part of the Hamiltonian and
        // has nothing to correct back.
        match (direct.shifted_correction, info.uncorrected) {
            (None, None) => assert_eq!(regulariser, caspt2::Regulariser::None, "{label}"),
            (Some(correction), Some(listed)) => {
                assert_eq!(listed.correction.to_bits(), correction.to_bits(), "{label}");
                assert_eq!(
                    listed.total.to_bits(),
                    (direct.shifted_total().expect("total") + baseline.energy_nuclear).to_bits(),
                    "{label}"
                );
                assert_ne!(listed.correction, entry.correction, "{label}");
            }
            other => panic!("{label}: {other:?}"),
        }
        // Each option is another number than the unmodified theory's.
        assert_ne!(result.energy.total, plain.energy.total, "{label}");
        let line = reported
            .baseline
            .iter()
            .find(|line| line.method == label)
            .expect("reported line");
        assert_eq!(line.correction.to_bits(), entry.correction.to_bits());
        let report = qemicore::common::report::markdown::render(&result).expect("report");
        assert!(
            report.contains(&format!("IPEA shift `{ipea}` Eh")),
            "{report}"
        );
        if let Some((kind, _)) = kind {
            assert!(report.contains(kind), "{report}");
            assert!(report.contains("before the correction"), "{report}");
        }
    }
    // The IPEA shift raises the denominators of the open-shell-like
    // functions: the correlation energy it leaves is smaller in magnitude.
    let shifted = run(&water("CASPT2", r#"{"ipea_shift":0.25}"#));
    assert!(shifted.energy.total > plain.energy.total);
    assert_eq!(ctx.memory().used(), 0);
}

/// **Each state of a state average is corrected with the same options**, and
/// carries its own uncorrected energy.
#[test]
fn a_state_averaged_job_corrects_each_state_with_the_options() {
    const BLOCK: &str =
        r#"{"states":2,"ipea_shift":0.25,"regularizer":{"kind":"sigma2","value":0.1}}"#;
    let ctx = Ctx::new();
    let spec = water("CASPT2", BLOCK);
    let reference = native(&ctx, &spec);
    let average = casscf::StateAverage::equal(2).expect("average");
    let optimised = casscf::run_state_averaged(
        &ctx,
        &reference.reference(),
        &reference.window(),
        PAIRS,
        &average,
        casscf::Settings::default(),
    )
    .expect("state-averaged casscf");
    let settings = caspt2::Settings {
        ipea: 0.25,
        regulariser: caspt2::Regulariser::SigmaTwo(0.1),
        ..caspt2::Settings::default()
    };
    let result = run(&spec);
    let block = result.multireference.as_ref().expect("block");
    assert_eq!(block.reported, "CASPT2 (IPEA shift 0.25, sigma-2 0.1)");
    let info = block.perturbation.as_ref().expect("perturbation");
    assert_eq!(info.ipea_shift, Some(0.25));
    assert_eq!(
        info.regularizer.as_ref().map(|r| r.kind.as_str()),
        Some("sigma2")
    );
    // On an average each state carries its own.
    assert!(info.uncorrected.is_none());
    assert_eq!(info.states.len(), 2);
    let mut average_total = 0.0;
    for (index, state) in info.states.iter().enumerate() {
        let direct = caspt2::run_report_root(
            &ctx,
            &mrpt::Reference::from_casscf(&optimised),
            casci::Root::OfSpin { index, count: 2 },
            &settings,
        )
        .expect("caspt2")
        .result;
        assert_eq!(
            state.total.to_bits(),
            (direct.total + optimised.energy_nuclear).to_bits(),
            "state {index}"
        );
        let listed = state.uncorrected.expect("uncorrected");
        assert_eq!(
            listed.correction.to_bits(),
            direct.shifted_correction.expect("shifted").to_bits(),
            "state {index}"
        );
        average_total += state.weight * state.total;
    }
    assert!((result.energy.total - average_total).abs() < 1e-12);
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(
        report.contains("Before the correction for the shift or regulariser"),
        "{report}"
    );
    assert_eq!(ctx.memory().used(), 0);
}

/// **The ECP form reads the same members**: `ECP-CASPT2` on the LANL2DZ
/// pair shares the all-electron path.
#[test]
fn the_ecp_form_reads_the_same_options() {
    let nah = |block: &str| {
        job(
            NAH,
            &format!(
                r#""method":{{"method":"ECP-CASPT2","basis":"LANL2DZ+6-31G","frozen_core":"none","multireference":{block}}},"task":{{"active_space":{{"electrons":2,"orbitals":2}}}}"#
            ),
        )
    };
    let plain = run(&nah("{}"));
    let shifted = run(&nah(
        r#"{"ipea_shift":0.25,"regularizer":{"kind":"sigma2","value":0.1}}"#,
    ));
    let block = shifted.multireference.as_ref().expect("block");
    assert_eq!(block.reported, "CASPT2 (IPEA shift 0.25, sigma-2 0.1)");
    let info = block.perturbation.as_ref().expect("perturbation");
    assert_eq!(info.ipea_shift, Some(0.25));
    assert!(info.uncorrected.is_some());
    assert!(shifted.ecp.is_some());
    assert_ne!(shifted.energy.total, plain.energy.total);
    assert!((shifted.energy.total - plain.energy.total).abs() < 1e-2);
    // And the ECP forms of the other methods refuse them by name.
    let error = refusal(workflow::execute(
        &Ctx::new(),
        &job(
            NAH,
            r#""method":{"method":"ECP-NEVPT2","basis":"LANL2DZ+6-31G","frozen_core":"none","multireference":{"ipea_shift":0.25}},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
        ),
    ));
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    assert!(
        error
            .to_string()
            .contains("method.multireference.ipea_shift"),
        "{error}"
    );
}

/// **Identity.** A job that names neither member is the document it was; a
/// zero IPEA shift is the member left out; each option is another job, and
/// what ran is written back.
#[test]
fn an_absent_member_keeps_the_identity_and_each_option_is_another_job() {
    let plain = water("CASPT2", "");
    let document = canonical(&plain);
    let block = &document["method"]["multireference"];
    for absent in ["ipea_shift", "regularizer", "on_top", "pdft_lambda"] {
        assert!(block.get(absent).is_none(), "{absent} written: {block}");
    }
    // Every member the canonical CASPT2 block had before these existed, and
    // no other.
    let mut members: Vec<&str> = block
        .as_object()
        .expect("block")
        .keys()
        .map(String::as_str)
        .collect();
    members.sort_unstable();
    assert_eq!(
        members,
        ["energy_tolerance", "gradient_tolerance", "max_iterations"]
    );
    assert_eq!(id(&plain), id(&water("CASPT2", r#"{"ipea_shift":0}"#)));
    assert_eq!(id(&plain), id(&water("CASPT2", r#"{"ipea_shift":0.0}"#)));

    let ipea = water("CASPT2", r#"{"ipea_shift":0.25}"#);
    let sigma = water("CASPT2", r#"{"regularizer":{"kind":"SIGMA2","value":0.1}}"#);
    let other = water("CASPT2", r#"{"regularizer":{"kind":"sigma2","value":0.2}}"#);
    let kind = water("CASPT2", r#"{"regularizer":{"kind":"sigma1","value":0.1}}"#);
    let ids = [id(&plain), id(&ipea), id(&sigma), id(&other), id(&kind)];
    for (i, a) in ids.iter().enumerate() {
        for b in &ids[i + 1..] {
            assert_ne!(a, b);
        }
    }
    assert_eq!(
        id(&sigma),
        id(&water(
            "CASPT2",
            r#"{"regularizer":{"kind":"sigma2","value":0.1}}"#
        ))
    );
    assert_eq!(
        canonical(&ipea)["method"]["multireference"]["ipea_shift"],
        0.25
    );
    assert_eq!(
        canonical(&sigma)["method"]["multireference"]["regularizer"],
        serde_json::json!({"kind": "sigma2", "value": 0.1})
    );
    // A canonical document resolves to itself.
    let again: JobSpec = serde_json::from_value(canonical(&sigma)).expect("document");
    assert_eq!(id(&again), id(&sigma));
    // The other methods' documents gained no key.
    for method in ["CASSCF", "NEVPT2"] {
        let block = &canonical(&water(method, ""))["method"]["multireference"];
        for absent in ["ipea_shift", "regularizer"] {
            assert!(block.get(absent).is_none(), "{method}: {absent}");
        }
    }
}

/// **Refusals, by name, from every entry point.**
#[test]
fn the_options_are_refused_by_name_where_they_are_not_read() {
    const REGULARIZER: &str = r#"{"regularizer":{"kind":"sigma2","value":0.1}}"#;
    for (method, block, field) in [
        ("NEVPT2", r#"{"ipea_shift":0.25}"#, "ipea_shift"),
        ("NEVPT2", REGULARIZER, "regularizer"),
        (
            "NEVPT2",
            r#"{"states":2,"multistate":"qd","ipea_shift":0.25}"#,
            "ipea_shift",
        ),
        (
            "NEVPT2",
            r#"{"states":2,"multistate":"qd","regularizer":{"kind":"sigma2","value":0.1}}"#,
            "regularizer",
        ),
        ("CASSCF", r#"{"ipea_shift":0.25}"#, "ipea_shift"),
        ("CASSCF", REGULARIZER, "regularizer"),
        ("SCI", r#"{"ipea_shift":0.25}"#, "ipea_shift"),
        ("SCI", REGULARIZER, "regularizer"),
        // With a level shift; out of range; unknown spellings.
        (
            "CASPT2",
            r#"{"shift":{"kind":"imaginary","value":0.2},"regularizer":{"kind":"sigma2","value":0.1}}"#,
            "regularizer",
        ),
        ("CASPT2", r#"{"ipea_shift":-0.25}"#, "ipea_shift"),
        (
            "CASPT2",
            r#"{"regularizer":{"kind":"sigma3","value":0.1}}"#,
            "regularizer.kind",
        ),
        (
            "CASPT2",
            r#"{"regularizer":{"kind":"sigma2","value":-0.1}}"#,
            "regularizer.value",
        ),
        // The spelling that was refused before the member existed stays one.
        (
            "CASPT2",
            r#"{"shift":{"kind":"ipea","value":0.25}}"#,
            "shift.kind",
        ),
    ] {
        for error in refusals(&water(method, block)) {
            assert_eq!(error.code(), "INVALID_INPUT", "{method} {block}: {error}");
            assert!(
                error
                    .to_string()
                    .contains(&format!("method.multireference.{field}")),
                "{method} {block}: {error}"
            );
        }
    }
    // The capabilities document states the options and what was not checked.
    let document = workflow::capabilities_document().expect("capabilities");
    let caspt2 = &document["multireference"]["controls"]["caspt2"];
    assert_eq!(caspt2["ipea_offered"], true);
    assert_eq!(caspt2["ipea_shift"]["default"], 0.0);
    assert_eq!(
        caspt2["regularizer"]["kinds"],
        serde_json::json!(["imaginary_diagonal", "sigma1", "sigma2"])
    );
    assert!(
        caspt2["ipea_shift"]["verification"]
            .as_str()
            .expect("verification")
            .contains("unverified convention")
    );
}
