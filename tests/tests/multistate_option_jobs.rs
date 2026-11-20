//! Multi-state CASPT2, partially contracted QD-NEVPT2 and the contracted
//! NEVPT2 intermediates through the job layer.
//!
//! - **The library, to the bit.** A `CASPT2` job on a state average with
//!   `method.multireference.multistate = "ms"`, `"xms"` or `"xdw"` is
//!   [`qemicore_corr::mrpt::run_multistate`] on the state-averaged CASSCF
//!   called directly; a `NEVPT2` job with `multistate = "qd"` and
//!   `contraction = "pc"` is
//!   [`qemicore_corr::mrpt::run_quasidegenerate_contracted`]; a `NEVPT2` job
//!   with `intermediates = "contracted"` is [`qemicore_corr::mrpt::run`] (or
//!   [`qemicore_corr::mrpt::run_states`]) with
//!   [`nevpt2::Intermediates::Contracted`].
//! - **Identity.** A job that names none of the members has the canonical
//!   document it had before they existed; a default spelled out is the
//!   member left out; each option is another job.
//! - **Refusals**, by field, from the run, the plan and the canonical
//!   document.
//!
//! Nothing here is a cross-program check. Multi-state CASPT2 was verified
//! against an independent dense implementation and the invariances of its
//! variants in the correlation crate (`mrpt_multistate.rs`), the partially
//! contracted QD-NEVPT2 against an independent dense evaluation
//! (`mrpt_quasidegenerate.rs`), and the contracted intermediates against the
//! explicit evaluation (`mrpt_intermediates.rs`). The system is LiH in
//! STO-3G with two electrons in two orbitals.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, PerturbationInfo, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::Sector;
use qemicore_corr::casscf::{self, CasscfResult};
use qemicore_corr::mrpt::{self, caspt2, nevpt2};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::dense::Matrix;

/// LiH at 3.015 bohr.
const LIH: &str = "Li 0 0 0\nH 0 0 1.5955";
const PAIR: Sector = Sector { alpha: 1, beta: 1 };

/// A LiH job in STO-3G with two electrons in two orbitals and no frozen
/// core; `block` is the body of `method.multireference`.
fn lih(method: &str, block: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom}}},
            "method":{{"method":"{method}","basis":"STO-3G","frozen_core":"none",
                       "multireference":{{{block}}}}},
            "task":{{"prop":"energy","active_space":{{"electrons":2,"orbitals":2}}}}}}"#,
        geom = serde_json::to_string(LIH).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn perturbation(result: &CalcResult) -> &PerturbationInfo {
    result
        .multireference
        .as_ref()
        .and_then(|block| block.perturbation.as_ref())
        .expect("perturbation")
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
        active::window(self.occupied, self.coefficients.cols(), 2, 2).expect("window")
    }

    /// The CASSCF of the job's two-singlet average, at the job's defaults.
    fn averaged(&self, ctx: &Ctx) -> CasscfResult {
        casscf::run_state_averaged(
            ctx,
            &self.reference(),
            &self.window(),
            PAIR,
            &casscf::StateAverage::equal(2).expect("average"),
            casscf::Settings::default(),
        )
        .expect("state-averaged casscf")
    }
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn matrix_bits(matrix: &Matrix<f64>) -> Vec<Vec<u64>> {
    (0..matrix.rows())
        .map(|i| {
            (0..matrix.cols())
                .map(|j| matrix.get(i, j).to_bits())
                .collect()
        })
        .collect()
}

fn rows_bits(rows: &[Vec<f64>]) -> Vec<Vec<u64>> {
    rows.iter().map(|row| bits(row)).collect()
}

/// **A multi-state CASPT2 job is `mrpt::run_multistate` on its
/// state-averaged CASSCF, to the bit**, for every variant: the energies,
/// the effective Hamiltonian, the asymmetry, the references and the mixing;
/// `energy.total` is the average of the multi-state energies, or the
/// target's.
#[test]
fn a_multistate_caspt2_job_is_the_library_called_directly_to_the_bit() {
    let ctx = Ctx::new();
    let reference = native(&ctx, &lih("CASPT2", r#""states":2"#));
    let optimised = reference.averaged(&ctx);
    let settings = mrpt::Settings {
        nevpt2: None,
        caspt2: Some(caspt2::Settings {
            evaluation: caspt2::Evaluation::Frame,
            ..caspt2::Settings::default()
        }),
    };
    let specific = run(&lih("CASPT2", r#""states":2,"evaluation":"frame""#));
    let mut totals = Vec::new();
    for (block, variant, name) in [
        (r#""multistate":"ms""#, caspt2::Variant::Ms, "ms"),
        (r#""multistate":"XMS""#, caspt2::Variant::Xms, "xms"),
        (
            r#""multistate":"xdw""#,
            caspt2::Variant::Xdw {
                exponent: caspt2::XDW_EXPONENT,
            },
            "xdw",
        ),
        (
            r#""multistate":"xdw","multistate_exponent":5.0"#,
            caspt2::Variant::Xdw { exponent: 5.0 },
            "xdw",
        ),
    ] {
        let direct = mrpt::run_multistate(&ctx, &optimised, &settings, variant).expect("library");
        let result = run(&lih("CASPT2", &format!(r#""states":2,{block}"#)));
        let reported = result.multireference.as_ref().expect("block");
        let info = perturbation(&result);
        let found = info.multistate.as_ref().expect("the multi-state block");
        println!(
            "{}: E {:?} diagonal {:?} asymmetry {:.3e}",
            found.method, found.energies, found.diagonal, found.asymmetry
        );
        assert_eq!(reported.reported, direct.label(), "{block}");
        assert_eq!(found.method, direct.label(), "{block}");
        assert_eq!(found.variant, name, "{block}");
        assert_eq!(
            found.exponent,
            match variant {
                caspt2::Variant::Xdw { exponent } => Some(exponent),
                _ => None,
            },
            "{block}"
        );
        assert_eq!(bits(&found.energies), bits(&direct.energies), "{block}");
        assert_eq!(bits(&found.cas_energies), bits(&direct.cas_energies));
        assert_eq!(
            rows_bits(&found.effective_hamiltonian),
            matrix_bits(&direct.effective),
            "{block}"
        );
        assert_eq!(found.asymmetry.to_bits(), direct.asymmetry.to_bits());
        assert_eq!(rows_bits(&found.rotation), matrix_bits(&direct.rotation));
        assert_eq!(rows_bits(&found.mixing), matrix_bits(&direct.mixing));
        assert_eq!(
            found.weights.as_deref().map(rows_bits),
            direct.weights.as_ref().map(matrix_bits),
            "{block}"
        );
        assert_eq!(found.weights.is_some(), name == "xdw");
        for (k, state) in direct.states.iter().enumerate() {
            assert_eq!(
                found.diagonal[k].to_bits(),
                (state.total + optimised.energy_nuclear).to_bits(),
                "{block}"
            );
            // The diagonal of the effective Hamiltonian is each reference's
            // CASPT2 total.
            assert!(
                (found.effective_hamiltonian[k][k] - found.diagonal[k]).abs() < 1e-12,
                "{block}"
            );
        }
        // The symmetric part is what was diagonalised.
        let h = &found.effective_hamiltonian;
        assert_eq!(h[0][1].to_bits(), h[1][0].to_bits(), "{block}");
        assert!(found.asymmetry >= 0.0);
        // The frame, said so, and the states' own lines beside the coupling.
        assert_eq!(info.evaluation.as_deref(), Some("frame"), "{block}");
        assert_eq!(info.states.len(), 2);
        let average = found
            .energies
            .iter()
            .zip(info.states.iter().map(|s| s.weight))
            .map(|(e, w)| e * w)
            .sum::<f64>();
        assert_eq!(result.energy.total.to_bits(), average.to_bits(), "{block}");
        // The states' own lines are the state-specific job's.
        for (state, own) in info.states.iter().zip(&perturbation(&specific).states) {
            assert_eq!(state.total.to_bits(), own.total.to_bits(), "{block}");
        }
        if variant == caspt2::Variant::Ms {
            // MS-CASPT2: CAS eigenstates, so the diagonal is the
            // state-specific CASPT2 of each state, and no rotation.
            for (k, state) in info.states.iter().enumerate() {
                assert_eq!(found.diagonal[k].to_bits(), state.total.to_bits());
            }
            assert_eq!(found.rotation, vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
        }
        let report = qemicore::common::report::markdown::render(&result).expect("report");
        assert!(report.contains("Multi-state treatment"), "{report}");
        assert!(report.contains("½(H + Hᵀ)"), "{report}");
        totals.push(result.energy.total);

        // A target reports its multi-state energy.
        let targeted = run(&lih("CASPT2", &format!(r#""states":2,"target":1,{block}"#)));
        assert_eq!(
            targeted.energy.total.to_bits(),
            direct.energies[1].to_bits()
        );
        assert_eq!(
            targeted.multireference.as_ref().unwrap().reported,
            format!("{}, state 1", direct.label())
        );
    }
    // The state-specific job carries no multi-state block, and each variant
    // is a number of its own.
    assert!(perturbation(&specific).multistate.is_none());
    assert_ne!(totals[0], totals[1]);
    assert_ne!(totals[2], totals[3]);
    assert_eq!(ctx.memory().used(), 0);
}

/// **MS-CASPT2 takes the shifts of the single-state theory**, IPEA
/// included, to the bit; three states couple as two do.
#[test]
fn ms_caspt2_reads_the_options_of_the_single_state_theory_and_three_states() {
    let ctx = Ctx::new();
    let reference = native(&ctx, &lih("CASPT2", r#""states":2"#));
    let optimised = reference.averaged(&ctx);
    let settings = mrpt::Settings {
        nevpt2: None,
        caspt2: Some(caspt2::Settings {
            evaluation: caspt2::Evaluation::Frame,
            ipea: 0.25,
            shift: caspt2::Shift::Real(0.2),
            ..caspt2::Settings::default()
        }),
    };
    let direct =
        mrpt::run_multistate(&ctx, &optimised, &settings, caspt2::Variant::Ms).expect("library");
    let result = run(&lih(
        "CASPT2",
        r#""states":2,"multistate":"ms","ipea_shift":0.25,"shift":{"kind":"real","value":0.2}"#,
    ));
    let found = perturbation(&result).multistate.as_ref().expect("block");
    assert_eq!(found.method, direct.label());
    assert!(found.method.starts_with("MS-CASPT2 ("), "{}", found.method);
    assert_eq!(bits(&found.energies), bits(&direct.energies));

    let three = casscf::run_state_averaged(
        &ctx,
        &reference.reference(),
        &reference.window(),
        PAIR,
        &casscf::StateAverage::equal(3).expect("average"),
        casscf::Settings::default(),
    )
    .expect("three states");
    let plain = mrpt::Settings {
        nevpt2: None,
        caspt2: Some(caspt2::Settings {
            evaluation: caspt2::Evaluation::Frame,
            ..caspt2::Settings::default()
        }),
    };
    let direct = mrpt::run_multistate(&ctx, &three, &plain, caspt2::Variant::Ms).expect("library");
    let result = run(&lih("CASPT2", r#""states":3,"multistate":"ms""#));
    let found = perturbation(&result).multistate.as_ref().expect("block");
    assert_eq!(found.energies.len(), 3);
    assert_eq!(bits(&found.energies), bits(&direct.energies));
    assert_eq!(
        rows_bits(&found.effective_hamiltonian),
        matrix_bits(&direct.effective)
    );
    assert_eq!(ctx.memory().used(), 0);
}

/// **QD-NEVPT2 with `contraction = "pc"` is
/// `mrpt::run_quasidegenerate_contracted`, to the bit**, its diagonal each
/// state's PC-NEVPT2 total; without the member the job is the strongly
/// contracted call it always was.
#[test]
fn a_partially_contracted_qd_job_is_the_library_called_directly_to_the_bit() {
    let ctx = Ctx::new();
    let reference = native(&ctx, &lih("NEVPT2", r#""states":2"#));
    let optimised = reference.averaged(&ctx);
    let frame = |partially_contracted| mrpt::Settings {
        nevpt2: Some(nevpt2::Settings {
            evaluation: nevpt2::Evaluation::Frame,
            partially_contracted,
            ..nevpt2::Settings::default()
        }),
        caspt2: None,
    };
    let strong = mrpt::run_quasidegenerate(&ctx, &optimised, &frame(false)).expect("strong");
    let partial = mrpt::run_quasidegenerate_contracted(
        &ctx,
        &optimised,
        &frame(true),
        nevpt2::Contraction::Partial,
    )
    .expect("partial");
    for (block, direct, method, line) in [
        (
            r#""states":2,"multistate":"qd""#,
            &strong,
            "QD-NEVPT2 (strongly contracted, Van Vleck)",
            "SC",
        ),
        (
            r#""states":2,"multistate":"qd","contraction":"pc""#,
            &partial,
            "QD-NEVPT2 (partially contracted, Van Vleck)",
            "PC",
        ),
    ] {
        let result = run(&lih("NEVPT2", block));
        let info = perturbation(&result);
        let qd = info.quasidegenerate.as_ref().expect("qd");
        println!("{method}: {:?} (diagonal {:?})", qd.energies, qd.diagonal);
        assert_eq!(qd.method, method);
        assert_eq!(bits(&qd.energies), bits(&direct.energies), "{line}");
        assert_eq!(bits(&qd.diagonal), bits(&direct.diagonal), "{line}");
        assert_eq!(
            rows_bits(&qd.effective_hamiltonian),
            matrix_bits(&direct.effective),
            "{line}"
        );
        assert_eq!(rows_bits(&qd.mixing), matrix_bits(&direct.mixing), "{line}");
        // The diagonal is each state's own total in the contraction asked
        // for, which the states' lines carry.
        for (k, state) in info.states.iter().enumerate() {
            assert!((qd.diagonal[k] - state.total).abs() < 1e-9, "{line} {k}");
        }
        let average = 0.5 * qd.energies[0] + 0.5 * qd.energies[1];
        assert!((result.energy.total - average).abs() < 1e-12, "{line}");
        assert_eq!(
            result.multireference.as_ref().unwrap().reported,
            "QD-NEVPT2"
        );
    }
    // Two couplings, two numbers.
    assert_ne!(bits(&strong.energies), bits(&partial.energies));
    assert_eq!(ctx.memory().used(), 0);
}

/// **A NEVPT2 job with the contracted intermediates is the library with
/// `Intermediates::Contracted`, to the bit**, state-specific and on each
/// state of an average, and agrees with the explicit evaluation.
#[test]
fn a_contracted_intermediates_job_is_the_library_called_directly_to_the_bit() {
    let ctx = Ctx::new();
    let reference = native(&ctx, &lih("NEVPT2", ""));
    let settings = mrpt::Settings {
        nevpt2: Some(nevpt2::Settings {
            intermediates: nevpt2::Intermediates::Contracted,
            ..nevpt2::Settings::default()
        }),
        caspt2: None,
    };
    let optimised = casscf::run(
        &ctx,
        &reference.reference(),
        &reference.window(),
        PAIR,
        casscf::Settings::default(),
    )
    .expect("casscf");
    let baseline = mrpt::run(&ctx, &optimised, &settings).expect("library");
    let entry = baseline
        .entries
        .iter()
        .find(|entry| entry.method == "SC-NEVPT2")
        .expect("the strongly contracted line");
    let explicit = run(&lih("NEVPT2", ""));
    let result = run(&lih("NEVPT2", r#""intermediates":"contracted""#));
    println!(
        "SC-NEVPT2 contracted {:.12} explicit {:.12}",
        result.energy.total, explicit.energy.total
    );
    assert_eq!(result.energy.total.to_bits(), entry.energy_total.to_bits());
    assert!((result.energy.total - explicit.energy.total).abs() < 1e-9);
    assert_eq!(
        perturbation(&result).intermediates.as_deref(),
        Some("contracted")
    );
    assert!(perturbation(&explicit).intermediates.is_none());
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("Intermediates: `contracted`"), "{report}");
    assert!(
        !qemicore::common::report::markdown::render(&explicit)
            .expect("report")
            .contains("Intermediates"),
    );

    let averaged = reference.averaged(&ctx);
    let states = mrpt::run_states(&ctx, &averaged, &settings).expect("library states");
    let result = run(&lih("NEVPT2", r#""states":2,"intermediates":"contracted""#));
    let info = perturbation(&result);
    assert_eq!(info.intermediates.as_deref(), Some("contracted"));
    for (state, baseline) in info.states.iter().zip(&states) {
        let entry = baseline
            .entries
            .iter()
            .find(|entry| entry.method == "SC-NEVPT2")
            .expect("the strongly contracted line");
        assert_eq!(state.total.to_bits(), entry.energy_total.to_bits());
    }
    assert_eq!(ctx.memory().used(), 0);
}

/// **Identity.** Without the members the canonical document is the one it
/// was; a default spelled out is the member left out; each option is
/// another job, and what ran is written back.
#[test]
fn an_absent_member_keeps_the_identity_and_each_option_is_another_job() {
    for (method, block) in [("CASPT2", r#""states":2"#), ("NEVPT2", r#""states":2"#)] {
        let document = canonical(&lih(method, block));
        let written = &document["method"]["multireference"];
        for member in ["multistate", "multistate_exponent", "intermediates"] {
            assert!(written.get(member).is_none(), "{method}: {member}");
        }
    }
    // The explicit intermediates are the member left out.
    let nevpt2 = lih("NEVPT2", "");
    assert_eq!(
        id(&nevpt2),
        id(&lih("NEVPT2", r#""intermediates":"explicit""#))
    );
    let contracted = lih("NEVPT2", r#""intermediates":"Contracted""#);
    assert_ne!(id(&nevpt2), id(&contracted));
    assert_eq!(
        canonical(&contracted)["method"]["multireference"]["intermediates"],
        "contracted"
    );
    // QD-NEVPT2: the strongly contracted job is the one it was, named or not.
    let qd = lih("NEVPT2", r#""states":2,"multistate":"qd""#);
    assert_eq!(
        id(&qd),
        id(&lih(
            "NEVPT2",
            r#""states":2,"multistate":"qd","contraction":"sc""#
        ))
    );
    assert_ne!(
        id(&qd),
        id(&lih(
            "NEVPT2",
            r#""states":2,"multistate":"qd","contraction":"pc""#
        ))
    );
    // Multi-state CASPT2: the frame and the published exponent are what run
    // when they are left out, and are written back.
    let plain = lih("CASPT2", r#""states":2"#);
    let ms = lih("CASPT2", r#""states":2,"multistate":"ms""#);
    let xms = lih("CASPT2", r#""states":2,"multistate":"xms""#);
    let xdw = lih("CASPT2", r#""states":2,"multistate":"xdw""#);
    let ids = [id(&plain), id(&ms), id(&xms), id(&xdw)];
    for (i, a) in ids.iter().enumerate() {
        for b in &ids[i + 1..] {
            assert_ne!(a, b);
        }
    }
    assert_eq!(
        id(&ms),
        id(&lih(
            "CASPT2",
            r#""states":2,"multistate":"MS","evaluation":"frame""#
        ))
    );
    assert_eq!(
        id(&xdw),
        id(&lih(
            "CASPT2",
            r#""states":2,"multistate":"xdw","multistate_exponent":50.0"#
        ))
    );
    assert_ne!(
        id(&xdw),
        id(&lih(
            "CASPT2",
            r#""states":2,"multistate":"xdw","multistate_exponent":10.0"#
        ))
    );
    let written = &canonical(&xdw)["method"]["multireference"];
    assert_eq!(written["multistate"], "xdw");
    assert_eq!(written["multistate_exponent"], 50.0);
    assert_eq!(written["evaluation"], "frame");
    let written = &canonical(&ms)["method"]["multireference"];
    assert_eq!(written["multistate"], "ms");
    assert!(written.get("multistate_exponent").is_none());
}

/// **Refusals**, each naming its field, from the run, the plan and the
/// canonical document alike.
#[test]
fn what_the_options_cannot_be_combined_with_is_refused_by_field() {
    let fitted = |method: &str, block: &str| {
        let mut spec = lih(method, block);
        spec.engine.fock = Some("df".into());
        spec
    };
    let property = |method: &str, block: &str, prop: &str| {
        let mut spec = lih(method, block);
        spec.task.prop = prop.into();
        spec
    };
    let cases: Vec<(JobSpec, &str, &str)> = vec![
        // Multi-state CASPT2.
        (
            lih("CASPT2", r#""multistate":"xms""#),
            "method.multireference.multistate",
            "state average",
        ),
        (
            lih("CASPT2", r#""states":1,"multistate":"ms""#),
            "method.multireference.states",
            "two or more states",
        ),
        (
            lih("CASPT2", r#""states":2,"multistate":"qd""#),
            "method.multireference.multistate",
            "ms, xms, xdw",
        ),
        (
            lih(
                "CASPT2",
                r#""states":2,"multistate":"xms","ipea_shift":0.25"#,
            ),
            "method.multireference.ipea_shift",
            "IPEA",
        ),
        (
            lih(
                "CASPT2",
                r#""states":2,"multistate":"xdw","ipea_shift":0.25"#,
            ),
            "method.multireference.ipea_shift",
            "IPEA",
        ),
        (
            lih(
                "CASPT2",
                r#""states":2,"multistate":"ms","evaluation":"factored""#,
            ),
            "method.multireference.evaluation",
            "determinant frame",
        ),
        (
            fitted("CASPT2", r#""states":2,"multistate":"ms""#),
            "method.multireference.multistate",
            "dense integrals",
        ),
        (
            lih(
                "CASPT2",
                r#""states":2,"multistate":"xms","multistate_exponent":50.0"#,
            ),
            "method.multireference.multistate_exponent",
            "xdw",
        ),
        (
            lih("CASPT2", r#""states":2,"multistate_exponent":50.0"#),
            "method.multireference.multistate_exponent",
            "xdw",
        ),
        (
            lih(
                "CASPT2",
                r#""states":2,"multistate":"xdw","multistate_exponent":-1.0"#,
            ),
            "method.multireference.multistate_exponent",
            "zero or positive",
        ),
        (
            property(
                "CASPT2",
                r#""states":2,"multistate":"ms","target":1"#,
                "gradient",
            ),
            "task.prop",
            "method.multireference.multistate",
        ),
        (
            property(
                "CASPT2",
                r#""states":2,"multistate":"xms","target":0"#,
                "dipole",
            ),
            "task.prop",
            "method.multireference.multistate",
        ),
        // The members belong to their methods.
        (
            lih("NEVPT2", r#""states":2,"multistate":"xms""#),
            "method.multireference.multistate",
            "\"qd\"",
        ),
        (
            lih("NEVPT2", r#""states":2,"multistate_exponent":50.0"#),
            "method.multireference.multistate_exponent",
            "CASPT2",
        ),
        (
            lih("CASSCF", r#""states":2,"multistate":"ms""#),
            "method.multireference.multistate",
            "CASSCF does not read it",
        ),
        (
            lih("CASPT2", r#""intermediates":"contracted""#),
            "method.multireference.intermediates",
            "NEVPT2",
        ),
        // QD-NEVPT2.
        (
            lih(
                "NEVPT2",
                r#""states":2,"multistate":"qd","contraction":"uc""#,
            ),
            "method.multireference.multistate",
            "strongly contracted or partially contracted",
        ),
        (
            fitted(
                "NEVPT2",
                r#""states":2,"multistate":"qd","contraction":"pc""#,
            ),
            "method.multireference.multistate",
            "dense integrals",
        ),
        // The contracted intermediates.
        (
            lih("NEVPT2", r#""intermediates":"sparse""#),
            "method.multireference.intermediates",
            "explicit, contracted",
        ),
        (
            lih(
                "NEVPT2",
                r#""intermediates":"contracted","contraction":"pc""#,
            ),
            "method.multireference.intermediates",
            "strongly contracted energy only",
        ),
        (
            lih(
                "NEVPT2",
                r#""intermediates":"contracted","contraction":"uc""#,
            ),
            "method.multireference.intermediates",
            "strongly contracted energy only",
        ),
        (
            lih(
                "NEVPT2",
                r#""intermediates":"contracted","evaluation":"frame""#,
            ),
            "method.multireference.intermediates",
            "determinant frame",
        ),
        (
            lih(
                "NEVPT2",
                r#""intermediates":"contracted","states":2,"multistate":"qd""#,
            ),
            "method.multireference.intermediates",
            "QD-NEVPT2",
        ),
        (
            fitted("NEVPT2", r#""intermediates":"contracted""#),
            "method.multireference.intermediates",
            "dense integrals only",
        ),
        (
            property("NEVPT2", r#""intermediates":"contracted""#, "gradient"),
            "method.multireference.intermediates",
            "task.prop",
        ),
    ];
    for (spec, field, words) in &cases {
        let block = serde_json::to_string(&spec.method.multireference).expect("block");
        for error in refusals(spec) {
            let message = error.to_string();
            assert!(
                message.contains(field) && message.contains(words),
                "{} {block}: expected {field} and {words:?} in: {message}",
                spec.method.method
            );
        }
    }
    // The ECP routes are not offered the new couplings and intermediates.
    for (method, block, field) in [
        (
            "ECP-CASPT2",
            r#""states":2,"multistate":"ms""#,
            "method.multireference.multistate",
        ),
        (
            "ECP-NEVPT2",
            r#""states":2,"multistate":"qd","contraction":"pc""#,
            "method.multireference.multistate",
        ),
        (
            "ECP-NEVPT2",
            r#""intermediates":"contracted""#,
            "method.multireference.intermediates",
        ),
    ] {
        let json = format!(
            r#"{{"mol":{{"geom":"Na 0 0 0\nH 0 0 1.887"}},
                "method":{{"method":"{method}","basis":"LANL2DZ+6-31G","frozen_core":"none",
                           "multireference":{{{block}}}}},
                "task":{{"prop":"energy","active_space":{{"electrons":2,"orbitals":2}}}}}}"#
        );
        let spec = JobSpec::from_json(&json).expect("job");
        for error in refusals(&spec) {
            let message = error.to_string();
            assert!(message.contains(field), "{method} {block}: {message}");
        }
    }
}

/// **A degenerate model space is the library's refusal, named by the
/// member.** With both π-type orbitals active, four singlets of LiH hold the
/// two σπ states, one level of the state-averaged Fock operator, for which
/// XMS-CASPT2 has no rotation. Only the run can know: the plan and the
/// canonical document accept the request, and MS-CASPT2, which keeps the
/// CAS eigenstates, runs.
#[test]
fn a_degenerate_model_space_is_refused_by_the_run_naming_the_member() {
    let wide = |block: &str| {
        let mut spec = lih("CASPT2", block);
        let space = spec.task.active_space.as_mut().expect("active space");
        space.orbitals = 4;
        spec
    };
    let xms = wide(r#""states":4,"multistate":"xms""#);
    workflow::plan(&xms, u64::MAX).expect("the plan cannot see the degeneracy");
    let error = refusal(workflow::execute(&Ctx::new(), &xms));
    let message = error.to_string();
    assert!(matches!(error, QError::Unsupported { .. }), "{message}");
    assert!(
        message.contains("method.multireference.multistate = \"xms\"")
            && message.contains("state-averaged Fock operator"),
        "{message}"
    );
    let ms = run(&wide(r#""states":4,"multistate":"ms""#));
    assert_eq!(
        perturbation(&ms)
            .multistate
            .as_ref()
            .expect("block")
            .energies
            .len(),
        4
    );
}
