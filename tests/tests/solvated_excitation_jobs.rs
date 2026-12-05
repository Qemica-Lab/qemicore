//! Vertical excitations in a C-PCM or COSMO continuum through the job layer:
//! an excitation job with `method.solvent` is the direct
//! `qemicore_dft::tddft::solvent::run` call on the solvated reference
//! (`Molecular::with_environment` on the ground-state field) with the
//! nonequilibrium continuum of `qemicore_solv::nonequilibrium`; each state
//! carries its solvent terms and budget; the kernel default spelled out is
//! the job without it; what is not wired is refused by name at the plan and
//! at the run alike. Water in STO-3G.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_dft::tddft::{self, Molecular, solvent};
use qemicore_ints::MdEngine;
use qemicore_mol::Molecule;
use qemicore_scf::rhf;
use qemicore_solv::cavity::CavitySettings;
use qemicore_solv::cpcm::{self, Screening};
use qemicore_solv::{nonequilibrium, solvents};
use serde_json::{Value, json};

/// The field in the continuum as a job converges it: after the gas phase's,
/// from its orbitals, on one preparation of the integrals
/// (`guided::rhf_after_reference`). The gas phase's term is the functional's,
/// or none.
fn after_gas(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    settings: qemicore_scf::ScfSettings,
    gas_term: Option<&dyn qemicore_scf::fock::FockContribution>,
    term: &dyn qemicore_scf::fock::FockContribution,
) -> rhf::RhfResult {
    qemicore_scf::guess::guided::rhf_after_reference(
        ctx,
        &ctx.child("gas-phase"),
        mol,
        basis,
        &MdEngine::new(),
        settings,
        gas_term,
        Some(term),
    )
    .expect("the two fields")
    .1
    .result
}

const WATER: &str =
    "O 0.000000 0.000000 0.117320\nH 0.000000 0.757200 -0.469282\nH 0.000000 -0.757200 -0.469282";

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "every call site builds the value inline"
)]
fn job(method: Value, excitations: Option<Value>) -> Value {
    let mut task = json!({"prop": "excitations"});
    if let Some(block) = excitations {
        task["excitations"] = block;
    }
    json!({"mol": {"geom": WATER}, "method": method, "task": task})
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "every call site builds the value inline"
)]
fn solvated(extra: Value) -> Value {
    let mut method = json!({"method": "RHF", "basis": "STO-3G", "solvent": "cpcm",
        "dielectric": 78.39, "cavity": {"frequency": 2}});
    for (k, v) in extra.as_object().expect("object") {
        method[k] = v.clone();
    }
    method
}

fn run(job: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, job).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    result
}

fn molecule_of(job: &JobSpec) -> Molecule {
    let resolved = workflow::resolve(job).expect("resolved");
    qemicore_mol::io::parse(
        &resolved.spec.mol.geom,
        qemicore_mol::io::Format::classify(&resolved.spec.mol.geom).expect("format"),
        resolved.spec.mol.charge,
        resolved.spec.mol.mult,
    )
    .expect("molecule")
}

fn canonical_id(document: &Value) -> String {
    workflow::settings::canonical_spec(&spec(document))
        .expect("canonical")
        .content_hash()
        .expect("a hash")
        .short()
}

fn refused(document: &Value) -> QError {
    let job = spec(document);
    let ran = match workflow::execute(&Ctx::new(), &job) {
        Err(error) => error,
        Ok(result) => result.error.expect("refused"),
    };
    let planned = workflow::plan(&job, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ran.to_string(), planned.to_string());
    ran
}

/// **A CIS job in C-PCM is `tddft::solvent::run`** on the solvated
/// reference with the nonequilibrium continuum: every state's zeroth-order
/// energy, absorption, emission and matched linear-response energy to the
/// bit, and its budget.
#[test]
fn a_cis_job_in_cpcm_is_the_direct_library_call() {
    let document = job(
        solvated(json!({"optical_dielectric": 1.776})),
        Some(json!({"roots": 3})),
    );
    let job_spec = spec(&document);
    let started = std::time::Instant::now();
    let result = run(&job_spec);
    println!(
        "CIS/C-PCM excitation job: {:.2} s",
        started.elapsed().as_secs_f64()
    );
    let resolved = workflow::resolve(&job_spec).expect("resolved");
    let (ctx, engine) = (Ctx::new(), MdEngine::new());
    let mol = molecule_of(&job_spec);
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let settings = nonequilibrium::Settings {
        static_epsilon: 78.39,
        optical_epsilon: 1.776,
        screening: Screening::Cpcm,
        cavity: CavitySettings {
            radius_scale: 1.2,
            frequency: 2,
        },
    };
    let ground = cpcm::run(&ctx, &mol, &basis, &engine, settings.ground_state()).expect("cpcm");
    let scf = after_gas(&ctx, &mol, &basis, resolved.scf, None, &ground);
    assert_eq!(result.energy.total.to_bits(), scf.energy_total.to_bits());
    let molecular = Molecular::new(&ctx, &mol, &basis, &engine, resolved.scf, &scf, None)
        .expect("molecular")
        .with_environment(&ctx, &ground)
        .expect("environment");
    let interaction = molecular.interaction(&ctx).expect("interaction");
    let reference = molecular
        .reference(&ctx, &scf, &interaction)
        .expect("reference");
    let continuum = nonequilibrium::run(&ctx, &mol, &basis, &engine, settings).expect("continuum");
    let (optical, statics) = (continuum.optical(), continuum.statics());
    let direct = solvent::run(
        &ctx,
        &reference,
        solvent::Continuum {
            optical: &optical,
            statics: &statics,
        },
        solvent::Settings {
            excitations: tddft::Settings {
                roots: 3,
                ..tddft::Settings::default()
            },
            problem: solvent::Problem::TammDancoff,
            kernel: solvent::Kernel::Nonequilibrium,
        },
    )
    .expect("solvated states");
    let block = result.excitations.as_ref().expect("excitations");
    let info = block.solvent.as_ref().expect("solvent block");
    assert_eq!(info.kernel, "nonequilibrium");
    assert_eq!(info.optical_dielectric, 1.776);
    assert_eq!(info.optical_source, "given");
    assert_eq!(block.states.len(), 3);
    for (state, (zeroth, terms)) in block
        .states
        .iter()
        .zip(direct.zeroth_order.states.iter().zip(&direct.states))
    {
        let solvent_terms = state.solvent.as_ref().expect("state terms");
        assert_eq!(state.energy.to_bits(), zeroth.energy.to_bits());
        assert_eq!(
            solvent_terms.absorption.to_bits(),
            terms.absorption.to_bits()
        );
        assert_eq!(solvent_terms.emission.to_bits(), terms.emission.to_bits());
        assert_eq!(
            solvent_terms.linear_response,
            terms.linear_response.map(|m| m.energy)
        );
        assert!(solvent_terms.equilibrium <= solvent_terms.absorption);
        assert!(solvent_terms.reorganisation >= 0.0);
        assert_eq!(state.budget.as_ref(), Some(&terms.budget));
        println!(
            "state {:.4} eV: absorption {:+.4} eV, LR {:?}",
            state.energy_ev,
            (solvent_terms.absorption - state.energy) * 27.211_386,
            solvent_terms.linear_response
        );
    }
}

/// **A named solvent supplies `n²`**, written back resolved; the default
/// kernel spelled out is the job without it; another kernel is another job;
/// a gas-phase excitation job's identity is untouched.
#[test]
fn a_named_solvent_supplies_the_optical_constant_and_identity_holds() {
    let named = job(
        json!({"method": "RHF", "basis": "STO-3G", "solvent": "cosmo",
            "solvent_name": "water", "cavity": {"frequency": 2}}),
        None,
    );
    let canonical = workflow::settings::canonical_spec(&spec(&named)).expect("canonical");
    let (n2, _) = solvents::lookup("water")
        .expect("water")
        .optical_dielectric();
    assert_eq!(canonical.method.optical_dielectric, Some(n2));
    assert_eq!(
        canonical
            .task
            .excitations
            .as_ref()
            .and_then(|e| e.solvent_kernel.as_deref()),
        Some("nonequilibrium")
    );
    let result = run(&spec(&named));
    let info = result
        .excitations
        .as_ref()
        .and_then(|e| e.solvent.as_ref())
        .expect("solvent block");
    assert!(info.optical_source.starts_with("solvent table"));
    assert_eq!(info.model, "cosmo");

    let given = solvated(json!({"optical_dielectric": 1.8}));
    let absent = canonical_id(&job(given.clone(), None));
    assert_eq!(
        canonical_id(&job(
            given.clone(),
            Some(json!({"solvent_kernel": "nonequilibrium"}))
        )),
        absent
    );
    assert_ne!(
        canonical_id(&job(given.clone(), Some(json!({"solvent_kernel": "none"})))),
        absent
    );
    let none = run(&spec(&job(given, Some(json!({"solvent_kernel": "none"})))));
    let states = &none.excitations.as_ref().expect("excitations").states;
    assert!(states.iter().all(|s| {
        s.solvent
            .as_ref()
            .is_some_and(|t| t.linear_response.is_none())
    }));
    let gas = canonical_id(&job(json!({"method": "RHF", "basis": "STO-3G"}), None));
    let gas_canonical = workflow::settings::canonical_spec(&spec(&job(
        json!({"method": "RHF", "basis": "STO-3G"}),
        None,
    )))
    .expect("canonical");
    assert!(
        gas_canonical
            .task
            .excitations
            .as_ref()
            .is_none_or(|e| e.solvent_kernel.is_none())
    );
    assert!(!gas.is_empty());
}

/// **What is not wired is refused by name**: SMD, external charges and
/// EOM-CCSD in a continuum, a continuum excitation without `n²`, the kernel
/// without a continuum, and `n²` on a job that is not an excitation.
#[test]
fn unwired_solvated_excitations_are_refused() {
    let cases = [
        (
            job(
                json!({"method": "RHF", "basis": "STO-3G", "solvent": "smd", "smd_solvent": "water"}),
                None,
            ),
            "SMD",
        ),
        (job(solvated(json!({})), None), "method.optical_dielectric"),
        (
            job(
                json!({"method": "RHF", "basis": "STO-3G"}),
                Some(json!({"solvent_kernel": "none"})),
            ),
            "solvent_kernel",
        ),
        (
            json!({"mol": {"geom": WATER}, "method": solvated(json!({"optical_dielectric": 1.8})),
                "task": {"prop": "energy"}}),
            "method.optical_dielectric",
        ),
        (
            job(
                solvated(json!({"method": "CCSD", "optical_dielectric": 1.8})),
                None,
            ),
            "EOM-CCSD",
        ),
        (
            job(solvated(json!({"optical_dielectric": 100.0})), None),
            "optical dielectric",
        ),
    ];
    for (document, phrase) in cases {
        let error = refused(&document);
        assert!(error.to_string().contains(phrase), "{document}: {error}");
    }
}
