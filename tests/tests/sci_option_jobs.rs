//! The opt-in controls of a selected-CI job: `pt2_batch`, `pt2_tail`,
//! `spin_closure` and `extrapolate` of
//! `method.multireference`.
//!
//! The method is validated where it lives (`qemicore_corr::sci`,
//! `crates/qemicore-corr/tests/sci_upgrades.rs`). What is held here is the
//! wiring:
//!
//! - **The library, to the bit.** Each control reaches `sci::run_with` (or
//!   `sci::extrapolated`) with the Hamiltonian, the sector, the settings and
//!   the options the job describes, and the block carries what it returned.
//! - **What does not move.** Batches give the default job's energy to the
//!   bit; a ladder leaves `energy.total` alone.
//! - **The seed.** A sampled tail takes the job's `rng_seed` unless the
//!   block names its own, the seed that ran is in the canonical document,
//!   and the same seed is the same bits.
//! - **Identity.** A job that names none of the controls has the run id it
//!   had before they existed; a default spelled out is the default left out.
//! - **Refusals**, by member, from the run, the plan and the canonical
//!   document.
//!
//! The system is water in STO-3G in its eight-in-six window: 225
//! determinants.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use std::sync::OnceLock;

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, SelectedCiInfo};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::active::{self, ActiveHamiltonian};
use qemicore_corr::casci::Sector;
use qemicore_corr::sci::{self, Options, Semistochastic, Settings};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore_scf::{ScfSettings, rhf};
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const SECTOR: Sector = Sector { alpha: 4, beta: 4 };

fn document(block: &Value) -> Value {
    json!({
        "mol": {"geom": WATER},
        "method": {"method": "SCI", "basis": "STO-3G", "multireference": block},
        "task": {"active_space": {"electrons": 8, "orbitals": 6}}
    })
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

fn block(result: &CalcResult) -> &SelectedCiInfo {
    result
        .multireference
        .as_ref()
        .and_then(|block| block.selected_ci.as_ref())
        .expect("selected CI")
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

/// The active Hamiltonian of the job's window and the nuclear repulsion,
/// assembled here from geometry the way the job assembles them: its own
/// resolved SCF settings, with the integrals the SCF kept.
fn hamiltonian() -> &'static (ActiveHamiltonian, f64) {
    static BUILT: OnceLock<(ActiveHamiltonian, f64)> = OnceLock::new();
    BUILT.get_or_init(|| {
        let ctx = Ctx::new();
        let spec = spec(&document(&json!({})));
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
        let space = active::window(scf.n_occupied, scf.coefficients.cols(), 8, 6).expect("window");
        let h = active::hamiltonian(&ctx, &core, &eri, &scf.coefficients, &space)
            .expect("active Hamiltonian");
        (h, scf.energy_nuclear)
    })
}

fn settings(epsilon1: f64) -> Settings {
    Settings {
        epsilon_variational: epsilon1,
        ..Settings::default()
    }
}

/// **Batches and the pairwise search change no number.** Each job is
/// `sci::run_with` under its option to the bit, and the default job's
/// energy to the bit; the block states the batches the library took, and
/// the plan prices the batch with the library's own count.
#[test]
fn batches_and_the_pairwise_search_are_the_default_energy_to_the_bit() {
    let ctx = Ctx::new();
    let (h, nuclear) = hamiltonian();
    let coarse = settings(3e-2);
    let plain = run(&document(&json!({"epsilon1": 3e-2})));
    let direct = sci::run(&ctx, h, SECTOR, &[], &coarse).expect("sci");
    assert_eq!(
        plain.energy.total.to_bits(),
        (direct.energy_total + nuclear).to_bits()
    );
    let detail = block(&plain);
    assert!(detail.pt2.is_none() && detail.spin_closure.is_none());
    assert!(detail.extrapolation.is_none());
    let written = serde_json::to_string(&plain).expect("json");
    for absent in ["\"pt2\"", "spin_closure", "extrapolation"] {
        assert!(!written.contains(absent), "{absent}");
    }

    let batched_options = Options {
        pt2_batch: Some(5),
        ..Options::default()
    };
    let batched_direct =
        sci::run_with(&ctx, h, SECTOR, &[], &coarse, &batched_options).expect("sci");
    let batched = run(&document(&json!({"epsilon1": 3e-2, "pt2_batch": 5})));
    assert_eq!(batched.energy.total.to_bits(), plain.energy.total.to_bits());
    assert_eq!(
        block(&batched).energy_pt2.to_bits(),
        batched_direct.energy_pt2.to_bits()
    );
    let pt2 = block(&batched).pt2.as_ref().expect("the pt2 block");
    assert_eq!(pt2.batch, Some(5));
    assert_eq!(pt2.batches, batched_direct.pt2_batches);
    assert_eq!(pt2.passes, batched_direct.pt2_passes);
    assert!(pt2.batches > 1, "{}", pt2.batches);
    assert!(pt2.tail.is_none());
    assert_eq!(
        block(&batched).external_determinants,
        block(&plain).external_determinants
    );
    println!(
        "pt2_batch = 5: {} external determinants in {} batches, {} expansions",
        block(&batched).external_determinants,
        pt2.batches,
        pt2.passes
    );
    let report = qemicore::common::report::markdown::render(&batched).expect("report");
    assert!(
        report.contains("Perturbative stage in batches of at most `5`"),
        "{report}"
    );

    // The plan charges the batch where it charged max_external: the
    // difference of the two plans is the difference of the library's counts.
    let plan = |block: Value| {
        workflow::plan(&spec(&document(&block)), u64::MAX)
            .expect("plan")
            .memory
            .required_bytes
    };
    let whole = sci::workspace_bytes(6, SECTOR, &coarse).expect("bytes");
    let windowed = sci::workspace_bytes_with(6, SECTOR, &coarse, &batched_options).expect("bytes");
    assert!(windowed <= whole);
    assert_eq!(
        plan(json!({"epsilon1": 3e-2})) - whole,
        plan(json!({"epsilon1": 3e-2, "pt2_batch": 5})) - windowed
    );
}

/// **The sampled tail** is the library's under the job's seed: never run
/// unless asked for, a function of the seed bit for bit, reported with its
/// seed, sample count and standard error, and in the budget.
#[test]
fn a_sampled_tail_is_seeded_reported_and_never_default() {
    let ctx = Ctx::new();
    let (h, nuclear) = hamiltonian();
    let coarse = settings(3e-2);
    let plan = |seed: u64| Options {
        pt2_tail: Some(Semistochastic {
            epsilon_deterministic: 1e-3,
            draws: 8,
            samples: 40,
            seed,
        }),
        ..Options::default()
    };
    let direct = sci::run_with(&ctx, h, SECTOR, &[], &coarse, &plan(11)).expect("sci");
    let expected = direct.pt2_tail.expect("a sampled tail");

    let tail = json!({"epsilon_deterministic": 1e-3, "draws": 8, "samples": 40});
    let mut seeded = document(&json!({"epsilon1": 3e-2, "pt2_tail": tail}));
    seeded["rng_seed"] = json!(11);
    let result = run(&seeded);
    assert_eq!(
        result.energy.total.to_bits(),
        (direct.energy_total + nuclear).to_bits()
    );
    let detail = block(&result);
    assert_eq!(detail.energy_pt2.to_bits(), direct.energy_pt2.to_bits());
    let reported = detail
        .pt2
        .as_ref()
        .and_then(|pt2| pt2.tail.as_ref())
        .expect("the tail");
    assert_eq!(reported.seed, 11);
    assert_eq!((reported.samples, reported.draws), (40, 8));
    assert_eq!(reported.epsilon_deterministic, 1e-3);
    assert_eq!(
        reported.deterministic.to_bits(),
        expected.deterministic.to_bits()
    );
    assert_eq!(reported.correction.to_bits(), expected.correction.to_bits());
    assert_eq!(
        reported.standard_error.to_bits(),
        expected.standard_error.to_bits()
    );
    assert_eq!(reported.largest_sample, expected.largest_sample);
    assert!(reported.standard_error > 0.0);
    assert_eq!(
        detail.energy_pt2.to_bits(),
        (reported.deterministic + reported.correction).to_bits()
    );
    println!(
        "sampled tail, seed 11: deterministic {:.6e}, correction {:.3e} +- {:.1e} Eh over {} \
         samples of {}",
        reported.deterministic,
        reported.correction,
        reported.standard_error,
        reported.samples,
        reported.draws
    );
    // The standard error is a term of the budget, with the seed.
    let budget = serde_json::to_string(&result.unc).expect("json");
    assert!(budget.contains("semistochastic"), "{budget}");
    assert!(budget.contains("seed 11"), "{budget}");
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(report.contains("**Semistochastic E(PT2)**"), "{report}");
    assert!(report.contains("seed `11`"), "{report}");

    // The seed that ran is written back; the block's own seed overrides the
    // job's and gives the same bits; another seed gives other bits.
    let written = canonical(&seeded);
    assert_eq!(
        written["method"]["multireference"]["pt2_tail"]["seed"],
        json!(11)
    );
    assert_eq!(run_id(&written), run_id(&seeded));
    let mut named = tail.clone();
    named["seed"] = json!(11);
    let explicit = run(&document(&json!({"epsilon1": 3e-2, "pt2_tail": named})));
    assert_eq!(
        explicit.energy.total.to_bits(),
        result.energy.total.to_bits()
    );
    assert_eq!(
        run(&seeded).energy.total.to_bits(),
        result.energy.total.to_bits()
    );
    let unseeded = document(&json!({"epsilon1": 3e-2, "pt2_tail": tail}));
    assert_eq!(
        canonical(&unseeded)["method"]["multireference"]["pt2_tail"]["seed"],
        json!(0)
    );
    let other = run(&unseeded);
    assert_ne!(other.energy.total.to_bits(), result.energy.total.to_bits());
    assert_ne!(run_id(&unseeded), run_id(&seeded));

    // The deterministic job is not the sampled one, and samples nothing.
    let plain = run(&document(&json!({"epsilon1": 3e-2})));
    assert_ne!(plain.energy.total.to_bits(), result.energy.total.to_bits());
    assert!(
        !serde_json::to_string(&plain.unc)
            .expect("json")
            .contains("semistochastic")
    );
    // Both lie within a few standard errors of each other.
    let difference = (plain.energy.total - result.energy.total).abs();
    assert!(
        difference < 5.0 * reported.standard_error,
        "{difference:e} vs {:e}",
        reported.standard_error
    );
}

/// **The spin closure** is the library's: partners of selected determinants
/// enter, are counted, and the state becomes a spin eigenfunction.
#[test]
fn a_spin_closure_is_the_library_and_purifies_the_state() {
    let ctx = Ctx::new();
    let (h, nuclear) = hamiltonian();
    let fine = settings(5e-3);
    let direct = sci::run_with(
        &ctx,
        h,
        SECTOR,
        &[],
        &fine,
        &Options {
            spin_closure: true,
            ..Options::default()
        },
    )
    .expect("sci");
    let closed = run(&document(&json!({"epsilon1": 5e-3, "spin_closure": true})));
    assert_eq!(
        closed.energy.total.to_bits(),
        (direct.energy_total + nuclear).to_bits()
    );
    let detail = block(&closed);
    let closure = detail.spin_closure.as_ref().expect("the closure block");
    assert_eq!(closure.closure_determinants, direct.closure_determinants);
    assert!(closure.closure_determinants > 0);
    assert_eq!(detail.spin_squared.to_bits(), direct.spin_squared.to_bits());
    let open = run(&document(&json!({"epsilon1": 5e-3})));
    println!(
        "spin closure at eps1 = 5e-3: {} -> {} determinants ({} partners), <S^2> {:.2e} -> {:.2e}",
        block(&open).dimensions.last().expect("a space"),
        detail.dimensions.last().expect("a space"),
        closure.closure_determinants,
        block(&open).spin_squared,
        detail.spin_squared
    );
    assert!(block(&open).spin_squared.abs() > 1e-7);
    assert!(detail.spin_squared.abs() < 1e-12);
    assert!(detail.dimensions.last() > block(&open).dimensions.last());
    let report = qemicore::common::report::markdown::render(&closed).expect("report");
    assert!(
        report.contains("Selected space closed under spin flips"),
        "{report}"
    );
}

/// **An extrapolation ladder** is `sci::extrapolated` beside the job's own
/// calculation: the intercept, the rungs and the residuals are the
/// library's, and `energy.total` is what it was without the ladder.
#[test]
fn a_ladder_is_the_library_and_leaves_the_energy_alone() {
    let ctx = Ctx::new();
    let (h, nuclear) = hamiltonian();
    let thresholds = [3e-2, 1e-2, 3e-3, 1e-3];
    let own = settings(1e-3);
    let ladder = sci::extrapolated(&ctx, h, SECTOR, &[], &own, &Options::default(), &thresholds)
        .expect("a ladder");
    let result = run(&document(
        &json!({"epsilon1": 1e-3, "extrapolate": thresholds}),
    ));
    let plain = run(&document(&json!({"epsilon1": 1e-3})));
    assert_eq!(result.energy.total.to_bits(), plain.energy.total.to_bits());
    let found = block(&result)
        .extrapolation
        .as_ref()
        .expect("the extrapolation");
    let line = &ladder.extrapolation;
    assert_eq!(found.energy.to_bits(), (line.energy + nuclear).to_bits());
    assert_eq!(found.slope.to_bits(), line.slope.to_bits());
    assert_eq!(found.corrections, line.corrections);
    assert_eq!(found.residuals, line.residuals);
    assert_eq!(found.residual_rms.to_bits(), line.residual_rms.to_bits());
    assert_eq!(found.residual_max.to_bits(), line.residual_max.to_bits());
    assert_eq!(found.distance.to_bits(), line.distance.to_bits());
    assert_eq!(found.rungs.len(), 4);
    for ((rung, expected), epsilon1) in found.rungs.iter().zip(&ladder.rungs).zip(thresholds) {
        assert_eq!(rung.epsilon1, epsilon1);
        assert_eq!(rung.dimension, expected.determinants.len());
        assert_eq!(
            rung.energy_total.to_bits(),
            (expected.energy_total + nuclear).to_bits()
        );
        assert_eq!(rung.energy_pt2.to_bits(), expected.energy_pt2.to_bits());
    }
    // The last rung is the job's own calculation.
    assert_eq!(
        found.rungs[3].energy_total.to_bits(),
        result.energy.total.to_bits()
    );
    assert!(
        found.note.contains("no closer to full CI"),
        "{}",
        found.note
    );
    println!(
        "ladder {thresholds:?}: intercept {:.10}, best rung {:.10}, residual rms {:.2e}, \
         distance {:+.2e} Eh",
        found.energy, found.rungs[3].energy_total, found.residual_rms, found.distance
    );
    let report = qemicore::common::report::markdown::render(&result).expect("report");
    assert!(
        report.contains("**Extrapolation** of E(var) + E(PT2)"),
        "{report}"
    );
    assert!(
        report.contains("a fit, not a bound, and not **E**"),
        "{report}"
    );
}

/// **Identity and refusals.** A job that names none of the controls has the
/// id recorded before they existed; a default spelled out is the default
/// left out; each control named is in the canonical document; and what is
/// not offered is refused by the member's name.
#[test]
fn the_controls_are_in_the_identity_only_when_named_and_refused_by_member() {
    // Recorded by the CLI built before the members existed: water STO-3G,
    // four-in-four window, selected CI at its defaults and at eps1 = 1e-3.
    let earlier = |block: Value| {
        json!({
            "mol": {"geom": WATER},
            "method": {"method": "SCI", "basis": "STO-3G", "multireference": block},
            "task": {"active_space": {"electrons": 4, "orbitals": 4}}
        })
    };
    assert_eq!(run_id(&earlier(json!({}))), "de1305c3");
    assert_eq!(run_id(&earlier(json!({"epsilon1": 1e-3}))), "72435b6e");
    assert_eq!(run_id(&earlier(json!({"spin_closure": false}))), "de1305c3");
    let plain = canonical(&earlier(json!({})));
    for member in ["pt2_batch", "pt2_tail", "spin_closure", "extrapolate"] {
        assert!(
            plain["method"]["multireference"].get(member).is_none(),
            "{member}"
        );
    }
    let base = run_id(&document(&json!({})));
    let named = document(&json!({
        "pt2_batch": 64, "spin_closure": true,
        "extrapolate": [1e-2, 1e-3]
    }));
    assert_ne!(run_id(&named), base);
    let written = canonical(&named);
    let members = &written["method"]["multireference"];
    assert_eq!(members["pt2_batch"], 64);
    assert_eq!(members["spin_closure"], true);
    assert_eq!(members["extrapolate"], json!([1e-2, 1e-3]));
    assert_eq!(run_id(&written), run_id(&named));
    for one in [
        json!({"pt2_batch": 64}),
        json!({"spin_closure": true}),
        json!({"extrapolate": [1e-2, 1e-3]}),
    ] {
        assert_ne!(run_id(&document(&one)), base, "{one}");
    }
    // `connections` (the pairwise search of the Hamiltonian's elements) was
    // removed on 2026-11-18 and is an unknown field: such a job does not parse.
    assert!(
        qemicore::common::schema::job::JobSpec::from_json(
            &document(&json!({"connections": "pairs"})).to_string()
        )
        .is_err()
    );

    let field = |document: &Value, expected: &str| {
        let error = refused(document);
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        let stated = serde_json::to_value(&error).expect("json");
        assert_eq!(stated["field"], expected, "{error}");
    };
    let member = |block: Value, expected: &str| field(&document(&block), expected);
    let tail = |extra: Value| {
        let mut tail = json!({"epsilon_deterministic": 1e-3, "draws": 8, "samples": 40});
        for (key, value) in extra.as_object().expect("an object") {
            tail[key] = value.clone();
        }
        tail
    };
    member(json!({"pt2_batch": 0}), "method.multireference.pt2_batch");
    member(
        json!({"pt2_tail": tail(json!({"epsilon_deterministic": 1e-9}))}),
        "method.multireference.pt2_tail.epsilon_deterministic",
    );
    member(
        json!({"pt2_tail": tail(json!({"draws": 1}))}),
        "method.multireference.pt2_tail.draws",
    );
    member(
        json!({"pt2_tail": tail(json!({"samples": 1}))}),
        "method.multireference.pt2_tail.samples",
    );
    member(
        json!({"extrapolate": [1e-3]}),
        "method.multireference.extrapolate",
    );
    member(
        json!({"extrapolate": [1e-3, 1e-3]}),
        "method.multireference.extrapolate",
    );
    member(
        json!({"extrapolate": [1e-3, -1e-3]}),
        "method.multireference.extrapolate",
    );
    // A ladder of sampled energies, as the library refuses it.
    member(
        json!({"pt2_tail": tail(json!({})), "extrapolate": [1e-2, 1e-3]}),
        "method.multireference.extrapolate",
    );
    // The factorised entry point takes no options.
    for engine in [json!({"fock": "df"}), json!({"cholesky_threshold": 1e-6})] {
        for (block, name) in [
            (json!({"pt2_batch": 8}), "pt2_batch"),
            (json!({"pt2_tail": tail(json!({}))}), "pt2_tail"),
            (json!({"spin_closure": true}), "spin_closure"),
            (json!({"extrapolate": [1e-2, 1e-3]}), "extrapolate"),
        ] {
            let mut factorised = document(&block);
            factorised["engine"] = engine.clone();
            field(&factorised, &format!("method.multireference.{name}"));
        }
    }
    // The Cholesky job without them is admitted as before. (The fitted one
    // is refused at this size for its own reason: more fitting functions
    // than products.)
    let mut factorised = document(&json!({}));
    factorised["engine"] = json!({"cholesky_threshold": 1e-6});
    workflow::plan(&spec(&factorised), u64::MAX).expect("a factorised plan");
    // The other methods read none of them.
    for method in ["CASSCF", "NEVPT2", "CASPT2"] {
        for (block, name) in [
            (json!({"pt2_batch": 8}), "pt2_batch"),
            (json!({"spin_closure": true}), "spin_closure"),
            (json!({"extrapolate": [1e-2, 1e-3]}), "extrapolate"),
        ] {
            let mut other = document(&block);
            other["method"]["method"] = json!(method);
            field(&other, &format!("method.multireference.{name}"));
        }
    }
    // A derivative of a selected-CI energy is refused whatever the
    // controls, as it was.
    let mut gradient = document(&json!({"pt2_tail": tail(json!({}))}));
    gradient["task"]["prop"] = json!("gradient");
    let gradient = spec(&gradient);
    let ran = match workflow::execute(&Ctx::new(), &gradient) {
        Err(error) => error,
        Ok(result) => result.error.expect("the job was refused"),
    };
    assert_eq!(ran.code(), "UNSUPPORTED", "{ran}");
    let planned = workflow::plan(&gradient, u64::MAX).expect_err("no plan");
    assert_eq!(ran.to_string(), planned.to_string());

    let capabilities = workflow::capabilities_document().expect("capabilities");
    let stated = capabilities.to_string();
    assert!(stated.contains("selected_ci_options"), "{stated}");
    assert!(stated.contains("heat_bath_casscf"), "{stated}");
}
