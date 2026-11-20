//! `method.multireference.selected`: CASSCF with the orbitals optimised for
//! the variational state of a selected configuration interaction (heat-bath
//! CASSCF), through a job.
//!
//! The method is validated where it lives (`qemicore_corr::casscf`,
//! `crates/qemicore-corr/tests/casscf_selected.rs`). What is held here is
//! the wiring:
//!
//! - **The complete space is the ordinary job.** With `ε₁ = 0` every
//!   determinant is selected and the energy is the CASSCF job's within
//!   `1e-8` Hartree.
//! - **The library, to the bit.** With `ε₁ = 1e-2` the job is
//!   `casscf::run_selected` on the job's own reference, integrals, window
//!   and settings: the total, the correction and every selection cycle.
//! - **What the total is.** `energy.total` is `E_var`, above the exact
//!   CASSCF energy; `E_PT2` and `E_var + E_PT2` are in the block.
//! - **Identity.** A CASSCF job without the block has the run id it had
//!   before the block existed; an empty block is the defaults spelled out.
//! - **The plan** charges `casscf::selected_workspace_bytes`.
//! - **Refusals**, by member, from the run, the plan and the canonical
//!   document.
//!
//! The system is water in 6-31G with four electrons in four orbitals: 36
//! determinants. Nothing here is larger.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, CasscfInfo, SelectedCasscfInfo};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::active::{self, ActiveSpace};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::casscf::{self, Optimizer, Selection};
use qemicore_corr::sci;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_scf::{ScfSettings, rhf};
use qemicore_tensor::dense::Matrix;
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const SECTOR: Sector = Sector { alpha: 2, beta: 2 };

/// The CASSCF job, with `block` as its `method.multireference`.
fn document(block: &Value) -> Value {
    let mut method = json!({"method": "CASSCF", "basis": "6-31G"});
    if !block.is_null() {
        method["multireference"] = block.clone();
    }
    json!({
        "mol": {"geom": WATER},
        "method": method,
        "task": {"active_space": {"electrons": 4, "orbitals": 4}}
    })
}

/// The job on a selected wavefunction with the members `selected` names.
fn selected(selected: &Value) -> Value {
    document(&json!({"selected": selected}))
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

fn casscf_block(result: &CalcResult) -> &CasscfInfo {
    result
        .multireference
        .as_ref()
        .and_then(|block| block.casscf.as_ref())
        .expect("the CASSCF block")
}

fn block(result: &CalcResult) -> &SelectedCasscfInfo {
    casscf_block(result)
        .selected
        .as_ref()
        .expect("the selection")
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

/// What the job hands the library, assembled here from geometry the way the
/// job assembles it: its own resolved SCF settings, with the integrals the
/// SCF kept.
struct Reference {
    core: Matrix<f64>,
    overlap: Matrix<f64>,
    eri: Vec<f64>,
    coefficients: Matrix<f64>,
    electrons: usize,
    nuclear: f64,
    space: ActiveSpace,
    functions: usize,
}

fn reference() -> &'static Reference {
    static BUILT: OnceLock<Reference> = OnceLock::new();
    BUILT.get_or_init(|| {
        let ctx = Ctx::new();
        let spec = spec(&document(&Value::Null));
        let resolved = workflow::resolve(&spec).expect("resolve");
        let format = qemicore::mol::io::Format::classify(&spec.mol.geom).expect("format");
        let mol =
            qemicore::mol::io::parse(&spec.mol.geom, format, spec.mol.charge, 1).expect("mol");
        let basis = BasisSet::build(&resolved.spec.method.basis, &mol).expect("basis");
        let engine = MdEngine::new();
        let one = |operator| {
            engine
                .one_electron(&ctx, &mol, &basis, operator, Derivative::Value)
                .expect("one-electron integrals")
        };
        let core = one(OneElectronOperator::Kinetic)
            .axpy(1.0, &one(OneElectronOperator::NuclearAttraction))
            .expect("core Hamiltonian");
        let settings = ScfSettings {
            keep_integrals: true,
            ..resolved.scf
        };
        let mut scf = rhf::run(&ctx, &mol, &basis, &engine, settings).expect("scf");
        let eri = scf.eri.take().map_or_else(
            || {
                engine
                    .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
                    .expect("two-electron integrals")
            },
            qemicore_ints::EriArray::into_vec,
        );
        let space = active::window(scf.n_occupied, scf.coefficients.cols(), 4, 4).expect("window");
        Reference {
            core,
            overlap: one(OneElectronOperator::Overlap),
            eri,
            electrons: 2 * scf.n_occupied,
            nuclear: scf.energy_nuclear,
            functions: scf.coefficients.rows(),
            coefficients: scf.coefficients,
            space,
        }
    })
}

/// The job's CASSCF settings: the library's, with the job layer's solver
/// default (not read on this route) and the optimiser named.
fn settings(optimizer: Optimizer) -> casscf::Settings {
    casscf::Settings {
        ci: casci::Solver::Auto,
        optimizer,
        ..casscf::Settings::default()
    }
}

fn selection(epsilon1: f64) -> Selection {
    let defaults = Selection::default();
    Selection {
        sci: sci::Settings {
            epsilon_variational: epsilon1,
            ..defaults.sci
        },
        ..defaults
    }
}

fn library(optimizer: Optimizer, selection: &Selection) -> casscf::SelectedCasscf {
    let held = reference();
    casscf::run_selected(
        &Ctx::new(),
        &casscf::Reference {
            core_hamiltonian: &held.core,
            overlap: &held.overlap,
            eri: &held.eri,
            coefficients: &held.coefficients,
            electrons: held.electrons,
            nuclear_repulsion: held.nuclear,
        },
        &held.space,
        SECTOR,
        None,
        &[],
        settings(optimizer),
        selection,
    )
    .expect("the library call")
}

/// **`ε₁ = 0` is the complete active space.** Every determinant of the
/// sector is selected, no active–active rotation is optimised, the
/// correction is zero, and the energy is the ordinary CASSCF job's within
/// `1e-8` Hartree.
#[test]
fn every_determinant_selected_is_the_ordinary_casscf_job() {
    let ordinary = run(&document(&Value::Null));
    assert!(casscf_block(&ordinary).selected.is_none());
    let written = serde_json::to_string(&ordinary).expect("json");
    assert!(!written.contains("\"selected\""), "{written}");

    let whole = run(&selected(&json!({"epsilon1": 0.0})));
    let difference = whole.energy.total - ordinary.energy.total;
    println!("epsilon1 = 0: selected - complete = {difference:+.2e} Eh");
    assert!(difference.abs() < 1e-8, "{difference:e}");
    let detail = block(&whole);
    assert!(detail.complete);
    assert_eq!(detail.dimension, 36);
    assert_eq!(detail.sector_dimension, 36);
    assert_eq!(detail.active_rotations, 0);
    assert_eq!(
        casscf_block(&whole).rotations,
        casscf_block(&ordinary).rotations
    );
    let pt2 = detail.pt2.as_ref().expect("the correction");
    assert_eq!(pt2.energy_pt2, 0.0);
    assert_eq!(pt2.external_determinants, 0);
    assert_eq!(pt2.energy_total.to_bits(), whole.energy.total.to_bits());
}

/// **`ε₁ = 1e-2` is the library call, bit for bit**, and lies above the
/// exact CASSCF energy. The total is `E_var`; the correction is beside it.
#[test]
fn a_selected_space_is_the_library_call_to_the_bit_and_lies_above_casscf() {
    let chosen = selection(1e-2);
    let direct = library(Optimizer::FixedDensity, &chosen);
    let job = run(&selected(&json!({"epsilon1": 1e-2})));
    let exact = run(&document(&Value::Null));

    // The total is the variational energy, the quantity minimised.
    assert_eq!(job.energy.total.to_bits(), direct.energy_total.to_bits());
    let casscf = casscf_block(&job);
    assert_eq!(casscf.energy_total.to_bits(), direct.energy_total.to_bits());
    assert_eq!(casscf.iterations, direct.iterations);
    assert_eq!(casscf.rotations, direct.rotations);
    assert_eq!(
        casscf.gradient_norm.to_bits(),
        direct.gradient_norm.to_bits()
    );
    assert_eq!(casscf.natural_occupations, direct.natural_occupations);
    let reported = &job.multireference.as_ref().expect("block").reported;
    assert_eq!(reported, "CASSCF E_var (selected wavefunction)");

    let above = job.energy.total - exact.energy.total;
    println!(
        "epsilon1 = 1e-2: {} of {} determinants, E_var - E(CASSCF) = {above:+.3e} Eh",
        block(&job).dimension,
        block(&job).sector_dimension
    );
    assert!(above > 0.0, "{above:e}");
    assert!(above < 1e-2, "{above:e}");

    let detail = block(&job);
    assert_eq!(detail.criterion, "heat-bath");
    assert_eq!(detail.epsilon1, 1e-2);
    assert_eq!(detail.epsilon2, chosen.sci.epsilon_perturbative);
    assert!(detail.spin_closure);
    assert!(!detail.complete);
    assert_eq!(detail.dimension, direct.wavefunction.dimension());
    assert!(detail.dimension < 36, "{}", detail.dimension);
    assert_eq!(detail.sector_dimension, 36);
    assert_eq!(detail.reselections, direct.reselections);
    assert_eq!(detail.active_rotations, direct.active_rotations);
    assert!(detail.active_rotations > 0);
    assert_eq!(
        detail.residual_norm.to_bits(),
        direct.wavefunction.residual_norm.to_bits()
    );
    assert_eq!(detail.cycles.len(), direct.selections.len());
    for (cycle, found) in detail.cycles.iter().zip(&direct.selections) {
        assert_eq!(cycle.dimension, found.dimension);
        assert_eq!(cycle.added, found.added);
        assert_eq!(cycle.rotations, found.rotations);
        assert_eq!(cycle.iterations, found.iterations);
        assert_eq!(
            cycle.energy_selected.to_bits(),
            found.energy_selected.to_bits()
        );
        assert_eq!(
            cycle.energy_converged.to_bits(),
            found.energy_converged.to_bits()
        );
        // The orbitals only lower the energy of a frozen list.
        assert!(cycle.energy_converged <= cycle.energy_selected);
    }
    assert_eq!(
        detail.cycles.last().expect("a cycle").dimension,
        detail.dimension
    );

    // The correction: a post-correction, in the block and not in the total.
    let correction = direct.perturbative.expect("the library's correction");
    let pt2 = detail.pt2.as_ref().expect("the correction");
    assert_eq!(pt2.energy_pt2.to_bits(), correction.energy_pt2.to_bits());
    assert_eq!(
        pt2.energy_total.to_bits(),
        correction.energy_total.to_bits()
    );
    assert_eq!(pt2.external_determinants, correction.external_determinants);
    assert!(pt2.energy_pt2 < 0.0, "{}", pt2.energy_pt2);
    assert_ne!(pt2.energy_total.to_bits(), job.energy.total.to_bits());
    println!(
        "  E_PT2 = {:+.3e} Eh over {} external determinants; E_var + E_PT2 - E(CASSCF) = {:+.3e} Eh",
        pt2.energy_pt2,
        pt2.external_determinants,
        pt2.energy_total - exact.energy.total
    );

    let report = qemicore::common::report::markdown::render(&job).expect("report");
    assert!(
        report.contains("Selected wavefunction (heat-bath"),
        "{report}"
    );
    assert!(report.contains("A post-correction"), "{report}");

    // Without the correction: the same orbitals and energy, no block.
    let bare = run(&selected(&json!({"epsilon1": 1e-2, "perturbative": false})));
    assert_eq!(bare.energy.total.to_bits(), job.energy.total.to_bits());
    assert!(block(&bare).pt2.is_none());
}

/// **The quasi-Newton optimiser is admitted** on a selected space, equals
/// the library under it to the bit, and agrees with the default optimiser
/// to the convergence tolerances.
#[test]
fn the_quasi_newton_optimiser_runs_on_a_selected_space() {
    let direct = library(Optimizer::QuasiNewton, &selection(1e-2));
    let job = run(&document(&json!({
        "optimizer": "quasi-newton",
        "selected": {"epsilon1": 1e-2}
    })));
    assert_eq!(job.energy.total.to_bits(), direct.energy_total.to_bits());
    let default = run(&selected(&json!({"epsilon1": 1e-2})));
    let gap = job.energy.total - default.energy.total;
    println!(
        "quasi-newton against default on the selected space: {gap:+.2e} Eh, {} against {} \
         macro-iterations",
        casscf_block(&job).iterations,
        casscf_block(&default).iterations
    );
    assert!(gap.abs() < 1e-7, "{gap:e}");
    assert_eq!(block(&job).dimension, block(&default).dimension);
}

/// **Identity.** The CASSCF job without the block has the id recorded
/// before the block existed; the block is written whole; an empty block is
/// the defaults spelled out.
#[test]
fn the_block_is_in_the_identity_only_when_named() {
    // Recorded by the CLI built before the block existed: water, CASSCF in
    // 6-31G with four electrons in four orbitals.
    let before = document(&Value::Null);
    assert_eq!(run_id(&before), "1f0b7479");
    assert!(
        canonical(&before)["method"]["multireference"]
            .get("selected")
            .is_none()
    );

    let empty = selected(&json!({}));
    assert_ne!(run_id(&empty), "1f0b7479");
    let written = canonical(&empty);
    let defaults = Selection::default();
    assert_eq!(
        written["method"]["multireference"]["selected"],
        json!({
            "epsilon1": defaults.sci.epsilon_variational,
            "epsilon2": defaults.sci.epsilon_perturbative,
            "criterion": "heat-bath",
            "max_determinants": defaults.sci.max_determinants,
            "max_external": defaults.sci.max_external,
            "max_selections": defaults.max_selections,
            "spin_closure": true,
            "perturbative": true
        })
    );
    // The canonical document is a job, and the same one.
    assert_eq!(run_id(&written), run_id(&empty));
    assert_eq!(
        run_id(&selected(
            &json!({"spin_closure": true, "max_selections": 20})
        )),
        run_id(&empty)
    );
    // Each member that changes the calculation changes the id.
    for one in [
        json!({"epsilon1": 1e-2}),
        json!({"epsilon2": 1e-6}),
        json!({"criterion": "perturbative"}),
        json!({"max_selections": 5}),
        json!({"spin_closure": false}),
        json!({"perturbative": false}),
    ] {
        assert_ne!(run_id(&selected(&one)), run_id(&empty), "{one}");
    }
}

/// **The plan** charges the selected route's own workspace: the figure of
/// the job on a selected wavefunction differs from the ordinary job's by
/// `casscf::selected_workspace_bytes` less the complete-space figure.
#[test]
fn the_plan_charges_the_selected_workspace() {
    let held = reference();
    let required = |document: &Value| {
        workflow::plan(&spec(document), u64::MAX)
            .expect("plan")
            .memory
            .required_bytes
    };
    let n = held.functions;
    let (core, active) = (held.space.core.len(), held.space.active.len());
    let chosen = selection(1e-2);
    let selected_bytes = casscf::selected_workspace_bytes(
        n,
        n,
        core,
        active,
        0,
        SECTOR,
        Optimizer::FixedDensity,
        &chosen,
    )
    .expect("bytes");
    let complete_bytes =
        casscf::workspace_bytes_with(n, n, core, active, 0, SECTOR, 1, casci::Solver::Auto)
            .expect("bytes")
            + casscf::optimizer_workspace_bytes(
                n,
                core,
                active,
                0,
                SECTOR,
                Optimizer::FixedDensity,
                casci::Solver::Auto,
            )
            .expect("bytes");
    let (on_selected, ordinary) = (
        required(&selected(&json!({"epsilon1": 1e-2}))),
        required(&document(&Value::Null)),
    );
    println!(
        "plan: {on_selected} bytes on the selected route, {ordinary} on the complete space \
         (workspaces {selected_bytes} and {complete_bytes})"
    );
    assert_eq!(
        i128::from(on_selected) - i128::from(ordinary),
        i128::from(selected_bytes) - i128::from(complete_bytes)
    );
}

/// **Refusals, by member.** What the library refuses and what the route was
/// not run with.
#[test]
fn everything_the_selected_route_is_not_wired_with_is_refused_by_member() {
    let member = "method.multireference.selected";
    let unsupported = |document: &Value, named: &str| {
        let error = refused(document);
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        let stated = error.to_string();
        assert!(stated.contains(member), "{stated}");
        assert!(stated.contains(named), "{named}: {stated}");
    };
    let field = |document: &Value, expected: &str| {
        let error = refused(document);
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        let stated = serde_json::to_value(&error).expect("json");
        assert_eq!(stated["field"], expected, "{error}");
    };
    let on = json!({"epsilon1": 1e-2});

    // The library's own refusals, made at the door.
    unsupported(
        &document(&json!({"states": 2, "selected": on})),
        "method.multireference.states",
    );
    unsupported(
        &document(&json!({"optimizer": "second-order", "selected": on})),
        "second-order",
    );
    // The sampled tail is a member of SCI jobs: refused on CASSCF, with or
    // without the block.
    field(
        &document(&json!({
            "pt2_tail": {"epsilon_deterministic": 1e-3, "draws": 8, "samples": 4},
            "selected": on
        })),
        "method.multireference.pt2_tail",
    );
    // A perturbation theory needs the complete space's reference: the block
    // is a control of CASSCF alone.
    for method in ["NEVPT2", "CASPT2", "SCI"] {
        let mut other = selected(&on);
        other["method"]["method"] = json!(method);
        field(&other, member);
    }
    let mut pdft = document(&json!({"on_top": "tPBE", "selected": on}));
    pdft["method"]["method"] = json!("MC-PDFT");
    field(&pdft, member);
    // Dense integrals only.
    for engine in [json!({"fock": "df"}), json!({"cholesky_threshold": 1e-6})] {
        let mut factorised = selected(&on);
        factorised["engine"] = engine;
        unsupported(&factorised, "factorised route");
    }
    // The energy only.
    for prop in ["gradient", "optimize", "frequencies", "dipole"] {
        let mut other = selected(&on);
        other["task"]["prop"] = json!(prop);
        unsupported(&other, "task.prop");
    }
    let mut dumped = selected(&on);
    dumped["task"]["fcidump"] = json!(true);
    unsupported(&dumped, "task.fcidump");
    // Closed shells from the window only.
    let mut natural = selected(&on);
    natural["task"]["active_space"]["selection"] = json!("natural");
    unsupported(&natural, "task.active_space.selection");
    let mut radical = selected(&on);
    radical["mol"] = json!({"geom": "O 0 0 0\nH 0 0 0.97", "mult": 2});
    radical["task"]["active_space"] = json!({"electrons": 3, "orbitals": 3});
    unsupported(&radical, "open shell");
    // Values out of range, under their own names.
    field(
        &selected(&json!({"epsilon1": -1e-3})),
        "method.multireference.selected.epsilon1",
    );
    field(
        &selected(&json!({"criterion": "cipsi"})),
        "method.multireference.selected.criterion",
    );
    field(
        &selected(&json!({"max_selections": 0})),
        "method.multireference.selected.max_selections",
    );
    field(
        &selected(&json!({"max_determinants": 0})),
        "method.multireference.selected.max_determinants",
    );

    let capabilities = workflow::capabilities_document().expect("capabilities");
    let stated = capabilities.to_string();
    for said in [
        "selected_casscf",
        "four electrons in four orbitals only",
        "nested",
        "no multi-start",
        "no external reference",
    ] {
        assert!(stated.contains(said), "{said}");
    }
}
