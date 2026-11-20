//! `task.active_space.selection = "uno"`: an active space from the natural
//! orbitals of a symmetry-broken UHF determinant, through a job.
//!
//! The rule is validated where it lives (`qemicore_corr::active::uno`).
//! What is held here is the wiring:
//!
//! - **The library, to the bit.** The job's space is
//!   `uno::by_uno` on the natural orbitals of the UHF determinant the job's
//!   own SCF settings converge with the stability analysis set to follow,
//!   and its energy is `casscf::run` from those orbitals.
//! - **The reference check.** The starting determinant is not the SCF's;
//!   `reference_energy_deviation` is that determinant's energy in the
//!   active-space Hamiltonian against the same determinant's energy formed
//!   here from a Fock-like contraction, and the block states the energy.
//! - **No symmetry breaking, no space.** Near equilibrium the UHF
//!   determinant is the RHF one and the job is refused by the member's name,
//!   never run in a substituted window.
//! - **Identity.** A job that does not name the rule has no `uno` member in
//!   its canonical document or its result; the rule's threshold is written
//!   back.
//! - **Refusals**, by member, from the run, the plan and the canonical
//!   document.
//!
//! The systems are a stretched H4 chain (the rule takes all four electrons
//! in four of eight orbitals), stretched LiH (one core orbital, two
//! electrons in two) and water with both bonds stretched (three core
//! orbitals, four electrons in four), all in 6-31G. Nothing here is larger
//! than four electrons in four orbitals.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, MultireferenceInfo, UnoSelectionInfo};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::active::uno::{self, UNO_OCCUPATION};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::casscf;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_scf::stability::{StabilityMode, StabilitySettings};
use qemicore_scf::{ScfSettings, rhf, uhf};
use serde_json::{Value, json};

/// Four hydrogens on a line, 1.8 Å apart: every bond stretched.
const CHAIN: &str = "H 0 0 0\nH 0 0 1.8\nH 0 0 3.6\nH 0 0 5.4";
const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
/// Lithium hydride at about twice its bond length.
const LIH: &str = "Li 0 0 0\nH 0 0 3.2";
/// Water with both bonds near 1.78 Å.
const STRETCHED_WATER: &str = "O 0 0 0\nH 0 1.4 1.1\nH 0 -1.4 1.1";

/// A CASSCF job on `geometry` in 6-31G with `space` as its active space.
fn job(geometry: &str, space: &Value) -> Value {
    json!({
        "mol": {"geom": geometry},
        "method": {"method": "CASSCF", "basis": "6-31G"},
        "task": {"active_space": space}
    })
}

/// The job on `geometry` by the UNO rule.
fn by_rule(geometry: &str) -> Value {
    job(geometry, &json!({"selection": "uno"}))
}

/// The job on the chain by the UNO rule.
fn chain() -> Value {
    by_rule(CHAIN)
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(document: &Value) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, &spec(document)).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn block(result: &CalcResult) -> &MultireferenceInfo {
    result.multireference.as_ref().expect("the block")
}

fn uno_block(result: &CalcResult) -> &UnoSelectionInfo {
    block(result).uno.as_ref().expect("the uno block")
}

fn total(result: &CalcResult) -> f64 {
    result.energy.total
}

fn run_id(document: &Value) -> String {
    workflow::plan(&spec(document), u64::MAX)
        .expect("plan")
        .run_id
}

fn canonical(document: &Value) -> Value {
    serde_json::to_value(workflow::settings::canonical_spec(&spec(document)).expect("canonical"))
        .expect("json")
}

/// The run, the plan and the canonical document refuse `document` in the
/// same words.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = match workflow::execute(&Ctx::new(), &spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    };
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

/// The chain's job, run once.
fn chain_result() -> &'static CalcResult {
    static RAN: OnceLock<CalcResult> = OnceLock::new();
    RAN.get_or_init(|| run(&chain()))
}

#[test]
fn the_job_is_the_library_rule_and_the_library_casscf_to_the_bit() {
    held_to_the_library("H4", CHAIN, chain_result(), (4, 4, 0));
}

#[test]
fn a_core_is_separated_from_the_broken_pairs() {
    // Li 1s stays doubly occupied; the bond pair is the space.
    held_to_the_library("LiH", LIH, &run(&by_rule(LIH)), (2, 2, 1));
    // O 1s, O 2s and the out-of-plane lone pair stay; the two bonds break.
    held_to_the_library(
        "H2O",
        STRETCHED_WATER,
        &run(&by_rule(STRETCHED_WATER)),
        (4, 4, 3),
    );
}

/// The job's result on `geometry` against the library's steps from that
/// geometry: `expected` is the space's electrons, orbitals and core.
fn held_to_the_library(
    label: &str,
    geometry: &str,
    result: &CalcResult,
    expected: (usize, usize, usize),
) {
    let found = uno_block(result);

    // The same steps from the geometry, by the library.
    let ctx = Ctx::new();
    let spec = spec(&by_rule(geometry));
    let resolved = workflow::resolve(&spec).expect("resolve");
    let format = qemicore::mol::io::Format::classify(&spec.mol.geom).expect("format");
    let mol = qemicore::mol::io::parse(&spec.mol.geom, format, spec.mol.charge, 1).expect("mol");
    let basis = BasisSet::build(&resolved.spec.method.basis, &mol).expect("basis");
    let engine = MdEngine::new();
    let one = |operator| {
        engine
            .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
            .expect("one-electron integrals")
    };
    let overlap = one(OneElectronOperator::Overlap);
    let core = one(OneElectronOperator::Kinetic)
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
        .expect("core Hamiltonian");
    let follow = ScfSettings {
        keep_integrals: false,
        stability: StabilitySettings {
            mode: StabilityMode::Follow,
            ..resolved.scf.stability
        },
        ..resolved.scf
    };
    let broken = uhf::run(&ctx, &mol, &basis, &engine, follow).expect("uhf");
    let natural = uno::uhf_natural_orbitals(
        &ctx,
        &overlap,
        &broken.alpha.coefficients,
        &broken.beta.coefficients,
        broken.alpha.n_occupied,
        broken.beta.n_occupied,
    )
    .expect("natural orbitals");
    let window = uno::by_uno(&natural, UNO_OCCUPATION).expect("the rule");

    // The block is that determinant and that window.
    assert_eq!(found.threshold, UNO_OCCUPATION);
    assert_eq!(found.occupations, natural.occupations);
    assert_eq!(found.uhf_energy, broken.energy_total);
    assert_eq!(found.uhf_spin_squared, natural.spin_squared());
    assert_eq!(found.uhf_iterations, broken.iterations);
    let report = broken.stability.as_ref().expect("stability");
    assert_eq!(found.stability_follows, report.follows);
    assert!(report.follows >= 1, "the determinant left the RHF solution");
    assert!(
        found.uhf_spin_squared > 0.5,
        "{}: spin symmetry is broken",
        found.uhf_spin_squared
    );
    let space = &block(result).space;
    assert_eq!(space.selection, "uno");
    assert_eq!(
        (space.electrons, space.orbitals, space.core_orbitals),
        (
            window.space.electrons,
            window.space.active.len(),
            window.space.core.len()
        )
    );
    assert_eq!((space.alpha, space.beta), (window.alpha, window.beta));
    assert_eq!(
        (space.electrons, space.orbitals, space.core_orbitals),
        expected,
        "the stretched pairs, and nothing else: {:?}",
        found.occupations
    );
    // The selection gate's figures.
    let gate =
        uno::selection_gate(&natural.occupations, &window.space, UNO_OCCUPATION).expect("the gate");
    assert!(gate.passed);
    assert_eq!(found.excluded_electrons, gate.excluded_electrons);
    assert_eq!(
        found.least_active,
        gate.least_active.expect("an active orbital").1
    );
    // No selected-space record is written for this rule.
    assert!(block(result).selected_space.is_none());

    // CASSCF from those orbitals, by the library, on the job's integrals.
    let restricted = rhf::run(&ctx, &mol, &basis, &engine, resolved.scf).expect("rhf");
    let eri = engine
        .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
        .expect("two-electron integrals");
    let reference = casscf::Reference {
        core_hamiltonian: &core,
        overlap: &overlap,
        eri: &eri,
        coefficients: &natural.coefficients,
        electrons: 2 * restricted.n_occupied,
        nuclear_repulsion: restricted.energy_nuclear,
    };
    let sector = Sector {
        alpha: window.alpha,
        beta: window.beta,
    };
    let settings = casscf::Settings {
        ci: casci::Solver::Auto,
        ..casscf::Settings::default()
    };
    let optimised = casscf::run(&ctx, &reference, &window.space, sector, settings).expect("casscf");
    assert_eq!(total(result), optimised.energy_total);
    assert_eq!(
        found.casci_energy,
        optimised.history.first().map(|step| step.energy)
    );
    assert!(block(result).casscf.is_some(), "the CASSCF block");

    // The energies in order: the starting determinant is no better than the
    // restricted one, the broken determinant is below both, and the CASCI
    // and CASSCF energies are below that.
    let scf = result.energy.scf;
    assert_eq!(scf, restricted.energy_total);
    assert!(found.determinant_energy >= scf - 1e-10);
    assert!(found.uhf_energy < scf - 1e-3);
    let casci_energy = found.casci_energy.expect("the first macro-iteration");
    assert!(casci_energy < found.uhf_energy);
    assert!(total(result) <= casci_energy + 1e-12);
    println!(
        "{label}/6-31G uno: E(RHF) {scf:.10}, E(start det) {:.10}, E(UHF) {:.10} <S2> {:.6}, \
         follows {}, CASCI {casci_energy:.10}, CASSCF {:.10}, deviation {:.3e}, occupations {:?}",
        found.determinant_energy,
        found.uhf_energy,
        found.uhf_spin_squared,
        found.stability_follows,
        total(result),
        block(result).reference_energy_deviation,
        found.occupations
    );
}

#[test]
fn the_reference_check_is_made_on_the_starting_determinant() {
    let result = chain_result();
    let found = uno_block(result);
    let deviation = block(result).reference_energy_deviation;
    assert!(deviation < 1e-9, "{deviation:e}");
    // The determinant is not the SCF's: its energy differs from the SCF's by
    // far more than the check's tolerance, which is why the check every
    // other rule passes cannot be made here.
    let scf = result.energy.scf;
    assert!(
        (found.determinant_energy - scf).abs() > 1e-4,
        "{} against {scf}",
        found.determinant_energy
    );
    // The report says which comparison it was.
    let report = qemicore::common::report::markdown::render(result).expect("report");
    assert!(report.contains("The starting determinant is not the SCF's"));
    assert!(report.contains("UNO selection: a UHF determinant"));
    assert!(!report.contains("differs from the SCF's by"));
}

#[test]
fn the_space_stands_beside_the_window_and_natural_rules_of_the_same_size() {
    for (label, geometry, electrons, orbitals) in [
        ("H4", CHAIN, 4, 4),
        ("LiH", LIH, 2, 2),
        ("H2O", STRETCHED_WATER, 4, 4),
    ] {
        let uno = total(&run(&by_rule(geometry)));
        let sized = |selection: &str| {
            run(&job(
                geometry,
                &json!({"electrons": electrons, "orbitals": orbitals, "selection": selection}),
            ))
        };
        let window = sized("window");
        let natural = sized("natural");
        println!(
            "{label}/6-31G CASSCF({electrons},{orbitals}): uno {uno:.12}, window {:.12}, \
             natural {:.12}",
            total(&window),
            total(&natural)
        );
        // The other rules' results are what they were: their blocks carry
        // no uno member and their deviation is against the SCF.
        for other in [&window, &natural] {
            assert!(block(other).uno.is_none());
            assert!(block(other).reference_energy_deviation < 1e-8);
            assert!(total(other) < other.energy.scf);
        }
        // On these systems the three starting points reach one CASSCF
        // solution: the rule supplied the size of the space, not a better
        // energy than a window of that size.
        for other in [&window, &natural] {
            assert!(
                (uno - total(other)).abs() < 1e-7,
                "{label}: uno {uno} against {}",
                total(other)
            );
        }
    }
}

#[test]
fn the_controls_of_the_casscf_are_read_from_the_same_orbitals() {
    let plain = total(chain_result());
    let mut document = chain();
    document["method"]["multireference"] =
        json!({"optimizer": "second-order", "ci_solver": "direct"});
    let other = run(&document);
    assert!(
        (total(&other) - plain).abs() < 1e-7,
        "{} against {plain}",
        total(&other)
    );
    assert_eq!(
        uno_block(&other).occupations,
        uno_block(chain_result()).occupations
    );
}

#[test]
fn a_threshold_is_read_and_written_back() {
    // The default, spelled out, is the same job; another threshold is not.
    let default = run_id(&chain());
    assert_eq!(
        run_id(&job(CHAIN, &json!({"selection": "UNO", "threshold": 0.02}))),
        default
    );
    let document = canonical(&chain());
    assert_eq!(document["task"]["active_space"]["selection"], "uno");
    assert_eq!(document["task"]["active_space"]["threshold"], 0.02);
    let tighter = job(CHAIN, &json!({"selection": "uno", "threshold": 0.01}));
    assert_ne!(run_id(&tighter), default);
    assert_eq!(uno_block(&run(&tighter)).threshold, 0.01);

    // The counts belong to the rule, and the threshold to (0, 1).
    let error = refused(&job(
        CHAIN,
        &json!({"selection": "uno", "electrons": 4, "orbitals": 4}),
    ));
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("task.active_space"), "{error}");
    for threshold in [0.0, 1.0, -0.5] {
        let error = refused(&job(
            CHAIN,
            &json!({"selection": "uno", "threshold": threshold}),
        ));
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(
            error.to_string().contains("task.active_space.threshold"),
            "{error}"
        );
    }
}

#[test]
fn a_job_that_does_not_name_the_rule_is_what_it_was() {
    let window = job(WATER, &json!({"electrons": 4, "orbitals": 4}));
    let document = canonical(&window);
    assert_eq!(document["task"]["active_space"]["selection"], "window");
    assert!(document["task"]["active_space"].get("threshold").is_none());
    let result = run(&window);
    let written = serde_json::to_value(&result).expect("json");
    assert!(written["multireference"].get("uno").is_none());
    assert_ne!(
        run_id(&job(CHAIN, &json!({"electrons": 4, "orbitals": 4}))),
        run_id(&chain())
    );
}

#[test]
fn a_determinant_that_keeps_spin_symmetry_selects_nothing_and_is_refused() {
    // Water at equilibrium: the restricted solution is stable.
    let spec = spec(&job(WATER, &json!({"selection": "uno"})));
    // The plan cannot know: it prices the job and leaves the space to the
    // run.
    workflow::plan(&spec, u64::MAX).expect("a plan");
    let ctx = Ctx::new();
    let error = match workflow::execute(&ctx, &spec) {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    };
    assert_eq!(error.code(), "NUMERIC");
    let message = error.to_string();
    assert!(
        message.contains("task.active_space.selection = \"uno\""),
        "{message}"
    );
    assert!(message.contains("kept spin symmetry"), "{message}");
    assert!(
        message.contains("the restricted solution is stable here"),
        "{message}"
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn every_combination_that_was_not_run_is_refused_by_the_members_name() {
    let with = |edit: &dyn Fn(&mut Value)| {
        let mut document = chain();
        edit(&mut document);
        document
    };
    let cases: Vec<(&str, Value)> = vec![
        ("NEVPT2", with(&|d| d["method"]["method"] = json!("NEVPT2"))),
        ("CASPT2", with(&|d| d["method"]["method"] = json!("CASPT2"))),
        ("SCI", with(&|d| d["method"]["method"] = json!("SCI"))),
        (
            "task.prop",
            with(&|d| d["task"]["prop"] = json!("gradient")),
        ),
        ("task.prop", with(&|d| d["task"]["prop"] = json!("dipole"))),
        (
            "open shell",
            with(&|d| {
                d["mol"]["geom"] = json!("H 0 0 0\nH 0 0 1.8\nH 0 0 3.6");
                d["mol"]["mult"] = json!(2);
            }),
        ),
        (
            "method.multireference.states",
            with(&|d| d["method"]["multireference"] = json!({"states": 2})),
        ),
        (
            "method.multireference.selected",
            with(&|d| d["method"]["multireference"] = json!({"selected": {}})),
        ),
        (
            "factorised route",
            with(&|d| d["engine"] = json!({"fock": "df"})),
        ),
        (
            "factorised route",
            with(&|d| d["engine"] = json!({"cholesky_threshold": 1e-6})),
        ),
        (
            "engine.eri_kernel",
            with(&|d| d["engine"] = json!({"eri_kernel": "matrix"})),
        ),
        (
            "task.fcidump",
            with(&|d| d["task"]["fcidump"] = json!(true)),
        ),
    ];
    for (what, document) in cases {
        let error = refused(&document);
        assert_eq!(error.code(), "UNSUPPORTED", "{what}: {error}");
        assert!(
            error
                .to_string()
                .contains("task.active_space.selection = \"uno\""),
            "{what}: {error}"
        );
        if what.contains('.') {
            assert!(error.to_string().contains(what), "{what}: {error}");
        }
    }

    // A named provider: the run refuses the name at this entry point before
    // the rule is read; the canonical document refuses the pair.
    let provided = spec(&with(&|d| {
        d["task"]["providers"] = json!({"active_space": "external:test.selector@1"});
    }));
    let error = workflow::settings::canonical_spec(&provided).expect_err("refused");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(
        error.to_string().contains("task.providers.active_space"),
        "{error}"
    );

    // A frozen core, and the jobs that are not multireference energies at
    // all: a resource estimate, a Hartree–Fock energy and the ECP route.
    let frozen = refused(&with(&|d| d["method"]["frozen_core"] = json!(1)));
    assert_eq!(frozen.code(), "UNSUPPORTED");
    assert!(frozen.to_string().contains("uno"), "{frozen}");
    let resource = refused(&json!({
        "mol": {"geom": CHAIN},
        "method": {"method": "HF", "basis": "STO-3G"},
        "task": {"prop": "resource", "active_space": {"selection": "uno"}}
    }));
    assert_eq!(resource.code(), "UNSUPPORTED");
    assert!(
        resource
            .to_string()
            .contains("task.active_space.selection = \"uno\""),
        "{resource}"
    );
    let ecp = refused(&json!({
        "mol": {"geom": "Na 0 0 0\nH 0 0 3.2"},
        "method": {"method": "ECP-CASSCF", "basis": "LANL2DZ"},
        "task": {"active_space": {"selection": "uno"}}
    }));
    assert_eq!(ecp.code(), "UNSUPPORTED");
    assert!(
        ecp.to_string()
            .contains("task.active_space.selection = \"uno\""),
        "{ecp}"
    );
}
