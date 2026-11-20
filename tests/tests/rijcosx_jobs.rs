//! `engine.cosx` beside `engine.exchange = "seminumerical"`: the RI-J + COSX
//! route with a kernel and a grid schedule, through a job.
//!
//! The route is validated where it lives (`qemicore_scf::provider::rijcosx`
//! over `qemicore_ints::seminumerical_k`; the native-level error table is
//! held by `crates/qemicore-dft/tests/rijcosx_levels.rs`). What is held here
//! is the wiring:
//!
//! - **Kernels.** The batched and the per-point kernel give one energy
//!   within `1e-10` Hartree, for Hartree–Fock and B3LYP on water and
//!   ammonia in 6-31G (on level 1, which a debug build affords for the
//!   per-point kernel). The four jobs ran in cc-pVDZ until a debug build's
//!   forty seconds over this file were cut; the library's own tests hold
//!   the kernels in cc-pVDZ.
//! - **The schedule.** Iterations on level 2 and the reported energy on
//!   level 4 stand within 20 microhartree per atom of the dense route, in
//!   the same number of iterations give or take two; the result carries
//!   both point counts, both energies, both exchange energies and the step.
//! - **The library, to the bit.** A job is `provider::rijcosx::run_rhf` on
//!   the fit, the grids and the basis values the card names.
//! - **Both Coulomb halves** and **an unrestricted radical**.
//! - **Thread independence.** The same bits on one thread and on four.
//! - **Identity.** A seminumerical job without the block has the run id it
//!   had before the block existed, and gains no key.
//! - **Refusals**, by member, from the run, the plan and the canonical
//!   document.
//!
//! The Hartree–Fock jobs here switch the stability analysis off: on this
//! route it runs tens of general exchange builds, which a debug build takes
//! half a minute over. That it runs is held by the library's own test.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::common::units::Energy;
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_dft::cosx::GridLevel;
use qemicore_dft::grid::MolecularGrid;
use qemicore_ints::rij::split;
use qemicore_ints::seminumerical_k::PairScreening;
use qemicore_ints::seminumerical_k::batched::{Options, Quadrature};
use qemicore_ints::seminumerical_k::exchange::{self, Exchange};
use qemicore_ints::seminumerical_k::route::Coulomb;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, df};
use qemicore_scf::driver::FockBuild;
use qemicore_scf::{finite_basis, provider};
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const AMMONIA: &str =
    "N 0 0 0.1173\nH 0 0.9377 -0.2737\nH 0.8121 -0.4689 -0.2737\nH -0.8121 -0.4689 -0.2737";
const JKFIT: &str = "def2-universal-JKFIT";
/// What the scheduled energy may stand from the dense one, per atom.
const PER_ATOM: f64 = 20e-6;

/// A restricted job; an empty `functional` is Hartree–Fock, which runs with
/// the stability analysis off (module docs).
fn document(geom: &str, functional: &str, basis: &str, engine: &Value) -> Value {
    let mut engine = engine.clone();
    if functional.is_empty() {
        engine["stability"] = json!({"mode": "off"});
    }
    json!({
        "mol": {"geom": geom},
        "method": {"method": "RHF", "functional": functional, "basis": basis},
        "engine": engine
    })
}

/// The route with `block` as `engine.cosx`.
fn route(block: &Value) -> Value {
    json!({"exchange": "seminumerical", "cosx": block})
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(document: &Value) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, &spec(document)).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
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

fn atoms(geom: &str) -> f64 {
    geom.lines().count() as f64
}

/// One molecule and method in `basis`: the two kernels on level 1, and the
/// default schedule 2→4 against the dense route.
fn kernels_and_schedule(name: &str, geom: &str, functional: &str, basis: &str) {
    let method = if functional.is_empty() {
        "HF"
    } else {
        functional
    };
    let job = |engine: &Value| {
        let mut engine = engine.clone();
        if !functional.is_empty() {
            // The functional's own quadrature is the same on every route
            // compared here; the coarse level keeps a debug build's time
            // down.
            engine["grid"] = json!({"preset": "coarse"});
        }
        document(geom, functional, basis, &engine)
    };
    let batched = run(&job(&route(&json!({"iterations": 1}))));
    let per_point = run(&job(&route(
        &json!({"iterations": 1, "kernel": "per_point"}),
    )));
    let apart = (batched.energy.total - per_point.energy.total).abs();
    println!(
        "{name} {method}/{basis}, level 1: batched - per-point = {apart:.1e} Eh, {} and {} \
         iterations",
        batched.diag.iterations, per_point.diag.iterations
    );
    assert!(apart < 1e-10, "{name} {method}: {apart:e}");
    assert_eq!(batched.diag.iterations, per_point.diag.iterations);
    let kernel = |result: &CalcResult| {
        result
            .diag
            .mean_field
            .as_ref()
            .and_then(|record| record.rijcosx.as_ref())
            .expect("the route's record")
            .kernel
            .clone()
    };
    assert_eq!(kernel(&batched), "batched");
    assert_eq!(kernel(&per_point), "per_point");

    // The default of an empty block: the batched kernel on 2→4.
    let scheduled = run(&job(&route(&json!({}))));
    let dense = run(&job(&json!({})));
    let per_atom = (scheduled.energy.total - dense.energy.total) / atoms(geom);
    println!(
        "{name} {method}/{basis}, schedule 2->4 over stored RI-J: E - dense = {:+.2} microhartree \
         per atom, {} iterations against {}",
        per_atom * 1e6,
        scheduled.diag.iterations,
        dense.diag.iterations
    );
    assert!(per_atom.abs() < PER_ATOM, "{name} {method}: {per_atom:e}");
    assert!(
        scheduled.diag.iterations.abs_diff(dense.diag.iterations) <= 2,
        "{name} {method}: {} against {}",
        scheduled.diag.iterations,
        dense.diag.iterations
    );
    assert!(scheduled.diag.converged);

    // The record: both point counts, both energies, both exchange energies
    // and the step, nested in the mean-field block.
    let record = scheduled
        .diag
        .mean_field
        .as_ref()
        .expect("the mean-field record");
    let found = record.rijcosx.as_ref().expect("the route's record");
    assert_eq!(found.kernel, "batched");
    assert_eq!(found.coulomb, "stored RI-J");
    assert_eq!(found.auxiliary, JKFIT);
    assert_eq!((found.iterations_level, found.final_level), (2, Some(4)));
    let fraction = if functional.is_empty() { 1.0 } else { 0.2 };
    assert_eq!(found.exact_exchange, fraction);
    let step = found.schedule.as_ref().expect("the schedule");
    assert_eq!(step.points_iterations, found.iterations_points);
    assert!(step.points_final > step.points_iterations);
    assert_eq!(
        step.energy_final.to_bits(),
        scheduled.energy.total.to_bits()
    );
    assert!((step.change - (step.energy_final - step.energy_iterations)).abs() < 1e-12);
    assert!(
        (step.change - fraction * (step.exchange_final - step.exchange_iterations)).abs() < 1e-12
    );
    assert!(step.exchange_final < 0.0 && step.exchange_iterations < 0.0);
    assert!(found.statement.contains("Not a speed route"));
    assert!(record.exchange.is_none(), "the existing route's block");
    // The budget carries the provider's terms and the fit's.
    let stepped = scheduled
        .unc
        .terms
        .iter()
        .find(|term| {
            term.source
                .as_deref()
                .is_some_and(|source| source.starts_with("RI-J + COSX grid schedule"))
        })
        .expect("the schedule's term");
    assert_eq!(stepped.kind, TermKind::Numeric);
    assert_eq!(stepped.basis, ConfidenceBasis::Heuristic);
    assert_eq!(stepped.plus, step.change.abs());
    assert!(
        scheduled
            .unc
            .omitted
            .iter()
            .any(|omitted| omitted.contains("seminumerical-exchange quadrature error")),
        "{:?}",
        scheduled.unc.omitted
    );
    let fit = scheduled.fitting.as_ref().expect("the fit's record");
    assert_eq!(fit.auxiliary, JKFIT);
    assert_eq!(scheduled.unc.terms.len(), dense.unc.terms.len() + 2);
}

#[test]
fn water_hartree_fock_kernels_and_schedule() {
    kernels_and_schedule("water", WATER, "", "6-31G");
}

#[test]
fn water_b3lyp_kernels_and_schedule() {
    kernels_and_schedule("water", WATER, "B3LYP", "6-31G");
}

#[test]
fn ammonia_hartree_fock_kernels_and_schedule() {
    kernels_and_schedule("ammonia", AMMONIA, "", "6-31G");
}

#[test]
fn ammonia_b3lyp_kernels_and_schedule() {
    kernels_and_schedule("ammonia", AMMONIA, "B3LYP", "6-31G");
}

/// The exchange of one native level as the method's card wires it.
fn exchange_on(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &BasisSet,
    overlap: &qemicore_tensor::dense::Matrix<f64>,
    level: u8,
) -> Exchange {
    let level = GridLevel::new(level).expect("level");
    let grid = MolecularGrid::build(ctx, mol, level.settings()).expect("grid");
    let values = qemicore_dft::basis_eval::evaluate(ctx, basis, &grid.points, false)
        .expect("values")
        .values;
    let points: Vec<[f64; 3]> = grid.points.iter().map(|p| [p.x, p.y, p.z]).collect();
    Exchange::new(
        ctx,
        basis,
        Quadrature {
            points: &points,
            weights: &grid.weights,
            values: &values,
        },
        overlap,
        exchange::Settings {
            fitting: exchange::Fitting::Overlap,
            screening: PairScreening::default(),
            kernel: exchange::Kernel::Batched(Options::default()),
        },
        &format!("grid level {}", level.number()),
    )
    .expect("exchange")
}

/// **A job is the library call, to the bit**: `provider::rijcosx::run_rhf`
/// on the stored fit over the default auxiliary set, the exchange of levels
/// 2 and 4 with the batched kernel, and the job's resolved SCF controls.
#[test]
fn a_job_is_the_library_call_to_the_bit() {
    let asked = document(WATER, "", "6-31G", &route(&json!({})));
    let result = run(&asked);

    let job = spec(&asked);
    let ctx = Ctx::new();
    let resolved = workflow::resolve(&job).expect("resolve");
    assert_eq!(
        resolved.scf.fock,
        FockBuild::DensityFitted { auxiliary: JKFIT }
    );
    let mol = qemicore::mol::io::parse(&job.mol.geom, qemicore::mol::io::Format::Xyz, 0, 1)
        .or_else(|_| {
            let format = qemicore::mol::io::Format::classify(&job.mol.geom)?;
            qemicore::mol::io::parse(&job.mol.geom, format, 0, 1)
        })
        .expect("mol");
    let basis = BasisSet::build("6-31G", &mol).expect("basis");
    let auxiliary = BasisSet::build(JKFIT, &mol).expect("auxiliary");
    let engine = MdEngine::new();
    let stored = Repulsion::FittedPacked(df::fit_packed(&ctx, &basis, &auxiliary).expect("fit"));
    let overlap = engine
        .one_electron(
            &ctx,
            &mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )
        .expect("overlap");
    let (coarse, fine) = (
        exchange_on(&ctx, &mol, &basis, &overlap, 2),
        exchange_on(&ctx, &mol, &basis, &overlap, 4),
    );
    let scf = resolved.scf;
    let settings = provider::molecular_settings(
        finite_basis::Settings {
            convergence: scf.convergence,
            max_iterations: scf.max_iterations,
            linear_dependency_threshold: scf.linear_dependency_threshold,
            diis_space: scf.diis_space,
            level_shift: Energy::hartree(scf.level_shift),
            second_order: scf.second_order,
            stability: scf.stability,
            ..finite_basis::Settings::default()
        },
        scf.guess,
    );
    let library = provider::rijcosx::run_rhf(
        &ctx,
        &mol,
        &basis,
        &engine,
        settings,
        provider::rijcosx::Route {
            coulomb: Coulomb::Stored(&stored),
            coulomb_label: JKFIT,
            iterations: &coarse,
            last: Some(&fine),
        },
        None,
    )
    .expect("the library call");
    let expected = library.schedule.expect("the schedule");
    assert_eq!(
        result.energy.total.to_bits(),
        library.outcome.scf.energy_total.to_bits(),
        "{} against {}",
        result.energy.total,
        library.outcome.scf.energy_total
    );
    assert_eq!(result.diag.iterations, library.outcome.scf.iterations);
    let record = result.diag.mean_field.as_ref().expect("the record");
    assert_eq!(
        record.interaction.as_deref(),
        Some(library.outcome.provider.identity.as_str())
    );
    let found = record
        .rijcosx
        .as_ref()
        .and_then(|route| route.schedule.as_ref())
        .expect("the schedule");
    assert_eq!(
        (found.points_iterations, found.points_final),
        (expected.points_iterations, expected.points_final)
    );
    for (ours, theirs) in [
        (found.energy_iterations, expected.energy_iterations),
        (found.energy_final, expected.energy_final),
        (found.exchange_iterations, expected.exchange_iterations),
        (found.exchange_final, expected.exchange_final),
        (found.change, expected.change),
        (found.matrix_change, expected.matrix_change),
    ] {
        assert_eq!(ours.to_bits(), theirs.to_bits());
    }
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(
        report.contains("RI-J + COSX route: `batched` kernel"),
        "{report}"
    );
    assert!(
        report.contains("not a bound on the final grid's"),
        "{report}"
    );
}

/// **Both Coulomb halves.** The split build composes with the route: the
/// same energy as the stored tensor within `1e-9` Hartree, on DIIS alone,
/// with the plan charging the handle in place of the tensor; and a single
/// level runs without a final step.
#[test]
fn the_split_coulomb_half_and_a_single_level() {
    let stored = document(
        WATER,
        "B3LYP",
        "6-31G",
        &json!({"exchange": "seminumerical", "cosx": {"schedule": "1-3"}, "fock": "df"}),
    );
    let split_half = document(
        WATER,
        "B3LYP",
        "6-31G",
        &json!({
            "exchange": "seminumerical", "cosx": {"schedule": "1-3"}, "fock": "df",
            "coulomb": "split"
        }),
    );
    let (on_stored, on_split) = (run(&stored), run(&split_half));
    let apart = (on_split.energy.total - on_stored.energy.total).abs();
    println!(
        "water B3LYP/6-31G, schedule 1->3: split - stored Coulomb half = {apart:.1e} Eh, {} and \
         {} iterations",
        on_split.diag.iterations, on_stored.diag.iterations
    );
    assert!(apart < 1e-9, "{apart:e}");
    assert!(on_split.diag.iterations.abs_diff(on_stored.diag.iterations) <= 2);
    let record = |result: &CalcResult| {
        result
            .diag
            .mean_field
            .clone()
            .expect("the mean-field record")
    };
    assert_eq!(
        record(&on_split).rijcosx.expect("route").coulomb,
        "split RI-J"
    );
    assert_eq!(record(&on_split).second_order.as_deref(), Some("off"));
    assert_eq!(record(&on_stored).second_order.as_deref(), Some("on-stall"));
    let written = canonical(&split_half);
    assert_eq!(written["engine"]["coulomb"], "split");
    assert_eq!(written["engine"]["second_order"]["mode"], "off");
    assert!(canonical(&stored)["engine"].get("coulomb").is_none());
    assert_ne!(run_id(&split_half), run_id(&stored));
    // The plan holds the handle, not the tensor.
    let plan = |document: &Value| workflow::plan(&spec(document), u64::MAX).expect("plan");
    let naux = plan(&stored).basis.auxiliary_functions.expect("fitted");
    let functions = plan(&stored).basis.functions;
    assert_eq!(
        plan(&split_half).memory.fitted_bytes,
        Some(split::held_bytes(naux))
    );
    assert_eq!(
        plan(&stored).memory.fitted_bytes,
        Some(df::packed_bytes(functions, naux))
    );
    match &plan(&stored).cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("about ten times slower"), "{not_yet}");
        }
        other @ CostEstimate::Predicted { .. } => panic!("the route quotes no time: {other:?}"),
    }

    // One level and no final step: the iteration grid's energy, no
    // schedule in the record and no schedule term in the budget.
    let single = run(&document(
        WATER,
        "B3LYP",
        "6-31G",
        &route(&json!({"iterations": 3})),
    ));
    let found = record(&single).rijcosx.expect("route");
    assert_eq!((found.iterations_level, found.final_level), (3, None));
    assert!(found.schedule.is_none());
    assert!(!single.unc.terms.iter().any(|term| {
        term.source
            .as_deref()
            .is_some_and(|source| source.contains("grid schedule"))
    }));
}

/// **An unrestricted radical.** The water cation with unrestricted
/// Hartree–Fock in 6-31G on the default schedule stands within 20
/// microhartree per atom of the dense unrestricted run, in the same number
/// of iterations give or take two; the split half is refused for it.
#[test]
fn an_unrestricted_radical_runs_on_the_stored_half() {
    let cation = |engine: &Value| {
        let mut job = document(WATER, "", "6-31G", engine);
        job["mol"]["charge"] = json!(1);
        job["mol"]["mult"] = json!(2);
        job["method"]["method"] = json!("UHF");
        job
    };
    let scheduled = run(&cation(&route(&json!({}))));
    let dense = run(&cation(&json!({})));
    let per_atom = (scheduled.energy.total - dense.energy.total) / 3.0;
    println!(
        "water cation UHF/6-31G, schedule 2->4 over stored RI-J: E - dense = {:+.2} microhartree \
         per atom, {} iterations against {}; <S^2> {:.4} against {:.4}",
        per_atom * 1e6,
        scheduled.diag.iterations,
        dense.diag.iterations,
        scheduled.diag.s_squared.expect("<S^2>"),
        dense.diag.s_squared.expect("<S^2>")
    );
    assert!(per_atom.abs() < PER_ATOM, "{per_atom:e}");
    assert!(scheduled.diag.iterations.abs_diff(dense.diag.iterations) <= 2);
    assert!(
        (scheduled.diag.s_squared.expect("<S^2>") - dense.diag.s_squared.expect("<S^2>")).abs()
            < 1e-3
    );
    let found = scheduled
        .diag
        .mean_field
        .as_ref()
        .and_then(|record| record.rijcosx.as_ref())
        .expect("the route's record");
    assert_eq!(found.coulomb, "stored RI-J");
    assert!(found.schedule.is_some());

    let error = refused(&cation(&json!({
        "exchange": "seminumerical", "cosx": {}, "fock": "df", "coulomb": "split"
    })));
    assert_eq!(error.code(), "INVALID_INPUT", "{error}");
    let stated = serde_json::to_value(&error).expect("json");
    assert_eq!(stated["field"], "engine.coulomb", "{error}");
    assert!(error.to_string().contains("unrestricted"), "{error}");
}

/// **The same bits on one thread and on four.**
#[test]
fn the_route_does_not_depend_on_the_thread_count() {
    // The functional's quadrature on its coarse level: the bits compared
    // are the route's, and the one-thread run is what a debug build waits
    // for.
    let mut engine = route(&json!({"schedule": "1-3"}));
    engine["grid"] = json!({"preset": "coarse"});
    let job = document(WATER, "B3LYP", "6-31G", &engine);
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| run(&job))
    };
    let (one, four) = (on(1), on(4));
    assert_eq!(one.energy.total.to_bits(), four.energy.total.to_bits());
    assert_eq!(one.diag.iterations, four.diag.iterations);
    assert_eq!(one.diag.residual.to_bits(), four.diag.residual.to_bits());
    let step = |result: &CalcResult| {
        result
            .diag
            .mean_field
            .as_ref()
            .and_then(|record| record.rijcosx.as_ref())
            .and_then(|route| route.schedule.clone())
            .expect("the schedule")
    };
    assert_eq!(step(&one), step(&four));
}

/// **Identity and refusals.** A seminumerical job without the block keeps
/// the id recorded before the block existed; the block is written resolved;
/// and everything the route does not serve is refused, by the member
/// wherever the refusal is this route's own.
#[test]
fn the_block_is_in_the_identity_only_when_set_and_refused_by_member() {
    // Recorded by the CLI built before the block existed.
    let plain = json!({
        "mol": {"geom": WATER},
        "method": {"method": "RHF", "basis": "STO-3G"},
        "engine": {"exchange": "seminumerical"}
    });
    assert_eq!(run_id(&plain), "b93b88eb");
    let fitted = json!({
        "mol": {"geom": WATER},
        "method": {"method": "RHF", "functional": "B3LYP", "basis": "STO-3G"},
        "engine": {"fock": "df", "exchange": "seminumerical"}
    });
    assert_eq!(run_id(&fitted), "6d90221c");
    for job in [&plain, &fitted] {
        let written = canonical(job);
        assert!(written["engine"].get("cosx").is_none());
        assert_eq!(written["engine"]["exchange_grid"], 2);
    }

    let asked = document(WATER, "B3LYP", "STO-3G", &route(&json!({})));
    assert_ne!(run_id(&asked), "6d90221c");
    let written = canonical(&asked);
    assert_eq!(written["engine"]["exchange"], "seminumerical");
    assert_eq!(
        written["engine"]["cosx"],
        json!({"kernel": "batched", "iterations": 2, "final": 4})
    );
    // The block resolves the Coulomb half to the fit, and says so.
    assert_eq!(written["engine"]["fock"], "df");
    assert_eq!(written["engine"]["auxiliary"], JKFIT);
    for absent in [
        "exchange_grid",
        "exchange_fitting",
        "exchange_grid_check",
        "coulomb",
    ] {
        assert!(written["engine"].get(absent).is_none(), "{absent}");
    }
    assert_eq!(run_id(&written), run_id(&asked));
    assert_eq!(canonical(&written), written);
    // A named schedule and the two levels it stands for are one job, with
    // the fit stated or resolved.
    for block in [
        json!({"schedule": "2-4"}),
        json!({"iterations": 2, "final": 4}),
        json!({"kernel": "batched", "iterations": 2, "final": 4}),
    ] {
        let mut engine = route(&block);
        assert_eq!(
            run_id(&document(WATER, "B3LYP", "STO-3G", &engine)),
            run_id(&asked)
        );
        engine["fock"] = json!("df");
        assert_eq!(
            run_id(&document(WATER, "B3LYP", "STO-3G", &engine)),
            run_id(&asked)
        );
    }
    let other = document(
        WATER,
        "B3LYP",
        "STO-3G",
        &route(&json!({"schedule": "1-3"})),
    );
    assert_eq!(
        canonical(&other)["engine"]["cosx"],
        json!({"kernel": "batched", "iterations": 1, "final": 3})
    );
    let single = document(WATER, "B3LYP", "STO-3G", &route(&json!({"iterations": 2})));
    assert_eq!(
        canonical(&single)["engine"]["cosx"],
        json!({"kernel": "batched", "iterations": 2})
    );
    assert_ne!(run_id(&single), run_id(&asked));

    let with = |change: &dyn Fn(&mut Value)| {
        let mut job = document(WATER, "B3LYP", "STO-3G", &route(&json!({})));
        change(&mut job);
        job
    };
    let field = |job: &Value, expected: &str| {
        let error = refused(job);
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        let stated = serde_json::to_value(&error).expect("json");
        assert_eq!(stated["field"], expected, "{error}");
    };
    // The block without the exchange it runs beside.
    field(
        &with(&|job| {
            job["engine"]
                .as_object_mut()
                .expect("engine")
                .remove("exchange");
        }),
        "engine.cosx",
    );
    // Spellings and levels.
    field(
        &with(&|job| job["engine"]["cosx"] = json!({"kernel": "Batched"})),
        "engine.cosx.kernel",
    );
    field(
        &with(&|job| job["engine"]["cosx"] = json!({"schedule": "3-5"})),
        "engine.cosx.schedule",
    );
    field(
        &with(&|job| job["engine"]["cosx"] = json!({"schedule": "2-4", "iterations": 2})),
        "engine.cosx.schedule",
    );
    field(
        &with(&|job| job["engine"]["cosx"] = json!({"final": 4})),
        "engine.cosx.iterations",
    );
    field(
        &with(&|job| job["engine"]["cosx"] = json!({"iterations": 9})),
        "engine.cosx.iterations",
    );
    for last in [2, 1] {
        field(
            &with(&|job| job["engine"]["cosx"] = json!({"iterations": 2, "final": last})),
            "engine.cosx.final",
        );
    }
    // Another Coulomb build, the old route's controls, a split half spelled
    // otherwise.
    for fock in ["dense", "direct"] {
        field(
            &with(&|job| job["engine"]["fock"] = json!(fock)),
            "engine.cosx",
        );
    }
    for (member, value) in [
        ("exchange_grid", json!(3)),
        ("exchange_fitting", json!("none")),
        ("exchange_grid_check", json!(4)),
    ] {
        field(
            &with(&|job| job["engine"][member] = value.clone()),
            &format!("engine.{member}"),
        );
    }
    field(
        &with(&|job| {
            job["engine"]["fock"] = json!("df");
            job["engine"]["coulomb"] = json!("stored");
        }),
        "engine.coulomb",
    );

    // What the route does not compute, naming the block.
    let unsupported = |job: &Value, named: &str| {
        let error = refused(job);
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        let stated = error.to_string();
        assert!(stated.contains(named), "{named}: {stated}");
        stated
    };
    for prop in ["gradient", "optimize", "frequencies", "polarizability"] {
        let stated = unsupported(
            &with(&|job| job["task"] = json!({"prop": prop})),
            &format!("task.prop = \"{prop}\""),
        );
        assert!(stated.contains("engine.cosx"), "{stated}");
    }
    for (member, change) in [
        (
            "task.charges",
            json!({"prop": "energy", "charges": "hirshfeld"}),
        ),
        (
            "task.target",
            json!({"prop": "energy", "target": "1 kcal/mol"}),
        ),
    ] {
        let stated = unsupported(&with(&|job| job["task"] = change.clone()), member);
        assert!(stated.contains("engine.cosx"), "{stated}");
    }
    let stated = unsupported(
        &with(&|job| job["engine"]["screening"] = json!("density")),
        "engine.screening",
    );
    assert!(stated.contains("engine.cosx"), "{stated}");
    let stated = unsupported(
        &with(&|job| job["method"]["solvent"] = json!("water")),
        "method.solvent",
    );
    assert!(stated.contains("engine.cosx"), "{stated}");
    // Functionals with no exchange for it, or with routes of their own.
    unsupported(
        &with(&|job| job["method"]["functional"] = json!("PBE")),
        "pure functional",
    );
    unsupported(
        &with(&|job| job["method"]["functional"] = json!("r2SCAN0")),
        "meta-GGA",
    );
    for functional in ["wB97X-V", "wB97M-V", "B97M-V"] {
        let stated = unsupported(
            &with(&|job| job["method"]["functional"] = json!(functional)),
            functional,
        );
        assert!(stated.contains("engine.cosx"), "{stated}");
    }
    // Other references and Hamiltonians, in the supplied-interaction door's
    // words, which name the route.
    let mut open = with(&|job| {
        job["mol"]["mult"] = json!(3);
        job["method"]["method"] = json!("ROHF");
        job["method"]["functional"] = json!("");
    });
    open["engine"]["stability"] = json!({"mode": "off"});
    let stated = unsupported(&open, "ROHF");
    assert!(stated.contains("engine.cosx"), "{stated}");
    let stated = unsupported(
        &with(&|job| {
            job["method"]["method"] = json!("MP2");
            job["method"]["functional"] = json!("");
        }),
        "MP2",
    );
    assert!(stated.contains("engine.cosx"), "{stated}");
    for method in ["X2C-RHF", "ECP-RHF"] {
        let error = refused(&with(&|job| {
            job["method"]["method"] = json!(method);
            job["method"]["functional"] = json!("");
        }));
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    }
    // The grid scheme and the route are not combined: refused by the
    // scheme's door, which names the route's member.
    let stated = unsupported(
        &with(&|job| job["engine"]["grid_scheme"] = json!("lebedev")),
        "engine.cosx",
    );
    assert!(stated.contains("engine.grid_scheme"), "{stated}");

    let capabilities = workflow::capabilities_document().expect("capabilities");
    let stated = capabilities.to_string();
    assert!(stated.contains("rijcosx"), "{stated}");
    assert!(stated.contains("about ten times slower"), "{stated}");
    assert!(
        stated.contains("not monotone in the grid level"),
        "{stated}"
    );
}
