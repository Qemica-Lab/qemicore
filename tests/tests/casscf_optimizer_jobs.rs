//! The CASSCF optimiser through the job layer
//! (`method.multireference.optimizer`).
//!
//! The optimisers are validated where they live, in `qemicore-corr`
//! (`casscf_optimizer.rs`): against the default iteration's energy and
//! state, and the coupled Hessian against differences of the exact
//! gradient. What is held here is the wiring: that the member reaches CASSCF
//! on every route — one state, an open shell, a state average, a perturbed
//! job, MC-PDFT, factorised integrals, the direct configuration solver —
//! that a job naming `"quasi-newton"` or `"second-order"` returns the
//! default job's energy in no more macro-iterations, that the member is in
//! the identity only when it names one of the two, that the plan prices what
//! they hold, and that the capabilities document states the choice. Every
//! calculation run is at most four electrons in four orbitals.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_corr::casci::{Sector, Solver};
use qemicore_corr::casscf::{self, Optimizer};

/// Water at the geometry the multireference job tests use.
const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const CAS44: &str = r#","task":{"active_space":{"electrons":4,"orbitals":4}}"#;
const NAMES: [&str; 2] = ["quasi-newton", "second-order"];

fn job_with(mult: u32, method: &str, block: &str, engine: &str) -> JobSpec {
    let extra = if block.is_empty() {
        String::new()
    } else {
        format!(r#","multireference":{{{block}}}"#)
    };
    let json = format!(
        r#"{{"mol":{{"geom":{geom},"mult":{mult}}},"method":{{"method":"{method}","basis":"STO-3G"{extra}}}{engine}{CAS44}}}"#,
        geom = serde_json::to_string(WATER).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

fn job(method: &str, block: &str) -> JobSpec {
    job_with(1, method, block, "")
}

/// `block` with the optimiser named.
fn named(block: &str, optimizer: &str) -> String {
    if block.is_empty() {
        format!(r#""optimizer":"{optimizer}""#)
    } else {
        format!(r#"{block},"optimizer":"{optimizer}""#)
    }
}

fn run(spec: &JobSpec) -> CalcResult {
    let ctx = Ctx::new();
    let result = workflow::execute(&ctx, spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    assert_eq!(ctx.memory().used(), 0, "every reservation was returned");
    result
}

fn id(spec: &JobSpec) -> String {
    workflow::plan(spec, u64::MAX).expect("plan").run_id
}

fn canonical(spec: &JobSpec) -> serde_json::Value {
    let json = workflow::settings::canonical_spec(spec)
        .expect("canonical")
        .to_json()
        .expect("json");
    serde_json::from_str(&json).expect("json")
}

fn iterations(result: &CalcResult) -> u32 {
    result
        .multireference
        .as_ref()
        .expect("block")
        .casscf
        .as_ref()
        .expect("casscf")
        .iterations
}

/// **The energy and the iteration count.** On every route a job that names
/// an optimiser returns the energy of the job that names none, in no more
/// macro-iterations, under its own id; `"default"` named is the default's
/// bits.
#[test]
fn a_job_on_either_optimiser_returns_the_default_jobs_energy() {
    println!("| job | optimiser | macro-iterations | wall s (debug) | E - E(default) |");
    println!("|---|---|---|---|---|");
    // The tolerance: the CASSCF energy is stationary in the orbitals and
    // agrees to the convergence threshold; a perturbed or on-top energy is
    // not, and agrees as closely as the orbitals do.
    for (name, mult, method, block, tolerance) in [
        ("CASSCF", 1, "CASSCF", "", 1e-9),
        ("CASSCF triplet", 3, "CASSCF", "", 1e-9),
        ("CASSCF two singlets", 1, "CASSCF", r#""states":2"#, 1e-9),
        ("NEVPT2", 1, "NEVPT2", "", 1e-6),
        ("MC-PDFT tPBE", 1, "MC-PDFT", r#""on_top":"tPBE""#, 1e-6),
    ] {
        let started = std::time::Instant::now();
        let default = run(&job_with(mult, method, block, ""));
        println!(
            "| {name} | default | {} | {:.2} | 0 |",
            iterations(&default),
            started.elapsed().as_secs_f64()
        );
        for optimizer in NAMES {
            let started = std::time::Instant::now();
            let result = run(&job_with(mult, method, &named(block, optimizer), ""));
            let gap = result.energy.total - default.energy.total;
            println!(
                "| {name} | {optimizer} | {} | {:.2} | {gap:+.1e} |",
                iterations(&result),
                started.elapsed().as_secs_f64()
            );
            assert!(gap.abs() < tolerance, "{name} {optimizer}: {gap:e}");
            assert!(
                iterations(&result) <= iterations(&default),
                "{name} {optimizer}"
            );
            assert_ne!(result.run.id, default.run.id, "the optimiser is in the id");
            let (a, b) = (
                result.multireference.as_ref().expect("block"),
                default.multireference.as_ref().expect("block"),
            );
            assert_eq!(a.space, b.space);
            let (a, b) = (
                a.casscf.as_ref().expect("casscf"),
                b.casscf.as_ref().expect("casscf"),
            );
            assert!((a.energy_total - b.energy_total).abs() < 1e-9, "{name}");
            assert!((a.spin_squared - b.spin_squared).abs() < 1e-6, "{name}");
            assert_eq!(a.states.len(), b.states.len());
            for (x, y) in a.states.iter().zip(&b.states) {
                assert!((x.energy_total - y.energy_total).abs() < 1e-6, "{name}");
            }
            // An average carries its relaxed curvature on every optimiser,
            // positive at the returned point.
            assert_eq!(a.relaxed_curvature.is_some(), b.relaxed_curvature.is_some());
            assert!(a.relaxed_curvature.is_none_or(|lowest| lowest > 0.0));
        }
        let spelled = run(&job_with(mult, method, &named(block, "default"), ""));
        assert_eq!(
            spelled.energy.total.to_bits(),
            default.energy.total.to_bits()
        );
        assert_eq!(spelled.run.id, default.run.id, "{name}");
        assert_eq!(iterations(&spelled), iterations(&default));
    }
}

/// **The slow cases.** An open shell and a state average, where the default
/// iteration's left-out coupling is large, take at most half its
/// macro-iterations on either optimiser.
#[test]
fn the_slow_cases_take_at_most_half_the_default_iterations() {
    for (name, mult, block) in [
        ("triplet", 3, r#""max_iterations":200"#),
        ("two singlets", 1, r#""states":2,"max_iterations":200"#),
    ] {
        let default = iterations(&run(&job_with(mult, "CASSCF", block, "")));
        for optimizer in NAMES {
            let count = iterations(&run(&job_with(
                mult,
                "CASSCF",
                &named(block, optimizer),
                "",
            )));
            println!("{name}: default {default}, {optimizer} {count}");
            assert!(
                2 * count <= default,
                "{name} {optimizer}: {count}/{default}"
            );
        }
    }
}

/// **Factorised integrals and the direct solver.** The factorised CASSCF
/// runs the dense module's loop and the direct solver its states, so the
/// member reaches both.
#[test]
fn factorised_and_direct_jobs_take_both_optimisers() {
    let cholesky = r#","engine":{"cholesky_threshold":1e-8}"#;
    for (mult, block) in [(3, ""), (1, r#""states":2,"#)] {
        let base = format!(r#"{block}"max_iterations":200"#);
        let default = run(&job_with(mult, "CASSCF", &base, cholesky));
        assert!(
            default
                .multireference
                .as_ref()
                .expect("block")
                .factorization
                .is_some(),
            "the factorised route ran"
        );
        for optimizer in NAMES {
            let result = run(&job_with(
                mult,
                "CASSCF",
                &named(&base, optimizer),
                cholesky,
            ));
            let gap = (result.energy.total - default.energy.total).abs();
            println!(
                "factorised, mult {mult} {block}: default {} iterations, {optimizer} {}, \
                 |difference| {gap:.2e}",
                iterations(&default),
                iterations(&result)
            );
            assert!(gap < 1e-9, "{optimizer}: {gap:e}");
            assert!(2 * iterations(&result) <= iterations(&default));
        }
    }
    let dense = run(&job_with(3, "CASSCF", "", ""));
    for optimizer in NAMES {
        let direct = run(&job_with(
            3,
            "CASSCF",
            &named(r#""ci_solver":"direct""#, optimizer),
            "",
        ));
        let gap = (direct.energy.total - dense.energy.total).abs();
        assert!(gap < 1e-9, "direct {optimizer}: {gap:e}");
    }
}

/// **The identity.** The member is written into the canonical document only
/// when it names one of the two optimisers: a job that names none has the
/// document and the id it had before the member existed, and `"default"`
/// is that job.
#[test]
fn the_member_is_in_the_identity_only_when_it_names_an_optimiser() {
    for method in ["CASSCF", "NEVPT2", "CASPT2"] {
        let plain = job(method, "");
        let document = canonical(&plain);
        assert!(
            document["method"]["multireference"]
                .get("optimizer")
                .is_none(),
            "{method}: {document}"
        );
        let spelled = job(method, r#""optimizer":"Default""#);
        assert_eq!(id(&spelled), id(&plain), "{method}");
        assert_eq!(canonical(&spelled), document, "{method}");
        let mut seen = vec![id(&plain)];
        for name in NAMES {
            let spec = job(method, &format!(r#""optimizer":"{}""#, name.to_uppercase()));
            assert_eq!(
                canonical(&spec)["method"]["multireference"]["optimizer"],
                name
            );
            let another = id(&spec);
            assert!(!seen.contains(&another), "{method} {name}");
            seen.push(another);
        }
    }
    // Refused by field: an unknown optimiser, and the member on a method
    // that optimises no orbitals.
    let unknown = job("CASSCF", r#""optimizer":"newton""#);
    let error = workflow::plan(&unknown, u64::MAX).expect_err("unknown optimiser");
    assert_eq!(error.code(), "INVALID_INPUT");
    let text = error.to_string();
    assert!(text.contains("method.multireference.optimizer"), "{text}");
    assert!(text.contains("quasi-newton"), "{text}");
    let selected = job("SCI", r#""optimizer":"quasi-newton""#);
    let error = workflow::plan(&selected, u64::MAX).expect_err("no orbitals optimised");
    assert_eq!(error.code(), "INVALID_INPUT");
    assert!(error.to_string().contains("optimizer"), "{error}");
}

/// **The plan** prices what an optimiser holds beside the default
/// iteration's arrays, by the formula the run admits.
#[test]
fn the_plan_prices_the_optimisers_workspace() {
    let plain = workflow::plan(&job("CASSCF", ""), u64::MAX).expect("plan");
    // Water in STO-3G: seven orbitals, five doubly occupied; (4,4) leaves
    // three core orbitals.
    let sector = Sector { alpha: 2, beta: 2 };
    for (name, optimizer) in [
        ("quasi-newton", Optimizer::QuasiNewton),
        ("second-order", Optimizer::SecondOrder),
    ] {
        let spec = job("CASSCF", &named("", name));
        let plan = workflow::plan(&spec, u64::MAX).expect("plan");
        let extra = casscf::optimizer_workspace_bytes(7, 3, 4, 0, sector, optimizer, Solver::Auto)
            .expect("bytes");
        assert!(extra > 0, "{name}");
        assert_eq!(
            plan.memory.required_bytes - plain.memory.required_bytes,
            extra,
            "{name}"
        );
    }
    assert_eq!(
        casscf::optimizer_workspace_bytes(
            7,
            3,
            4,
            0,
            sector,
            Optimizer::FixedDensity,
            Solver::Auto
        )
        .expect("bytes"),
        0
    );
}

/// **The capabilities document** names the member, its values and its
/// default.
#[test]
fn the_capabilities_document_states_the_optimiser_choice() {
    let document = workflow::capabilities_document().expect("capabilities");
    let block = &document["multireference"]["controls"]["optimizer"];
    assert_eq!(block["member"], "method.multireference.optimizer");
    assert_eq!(
        block["values"],
        serde_json::json!(["default", "quasi-newton", "second-order"])
    );
    assert_eq!(block["default"], "default");
    for name in ["default", "quasi-newton", "second-order"] {
        assert_eq!(
            Optimizer::parse(name).map(Optimizer::name),
            Some(name),
            "{name}"
        );
    }
    assert!(
        block["identity"]
            .as_str()
            .expect("identity")
            .contains("only when")
    );
}
