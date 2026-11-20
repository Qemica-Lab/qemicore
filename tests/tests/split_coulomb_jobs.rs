//! `engine.coulomb = "split"`: the fitted Coulomb matrix built without the
//! three-index tensor (Split-RI-J), through a job.
//!
//! The build is validated where it lives (`qemicore_ints::rij::split`).
//! What is held here is the wiring:
//!
//! - **The same fitted Hamiltonian.** A closed-shell PBE energy on the split
//!   build is the energy of the stored-tensor route (`engine.fock = "df"`)
//!   within `1e-9` Hartree, in the same number of iterations give or take
//!   one.
//! - **Thread independence.** The same bits on one thread and on four.
//! - **Memory.** The plan charges the handle in place of the fitted tensor,
//!   and the result states what was held.
//! - **Identity.** The stored-tensor job has the run id it had before the
//!   member existed; the split job writes the member and the iteration it
//!   runs (`second_order.mode = "off"`).
//! - **Refusals**, by member: Hartree–Fock and hybrids (no exchange exists
//!   on the route), open shells, other Fock builds, other properties and
//!   Hamiltonians.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::CalcResult;
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_ints::df;
use qemicore_ints::rij::split::{self, MetricSolve, SplitRij};
use serde_json::{Value, json};

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const LIH: &str = "Li 0 0 0\nH 0 0 1.5957";
const JKFIT: &str = "def2-universal-JKFIT";

fn document(geom: &str, functional: &str, engine: &Value) -> Value {
    json!({
        "mol": {"geom": geom},
        "method": {"method": "RHF", "functional": functional, "basis": "cc-pVDZ"},
        "engine": engine
    })
}

fn stored() -> Value {
    json!({"fock": "df", "auxiliary": JKFIT})
}

fn split_build() -> Value {
    json!({"fock": "df", "auxiliary": JKFIT, "coulomb": "split"})
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn run(document: &Value) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), &spec(document)).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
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

/// The split handle of a molecule, built here as the job builds it.
fn handle(geom: &str) -> SplitRij {
    let mol = qemicore::mol::io::parse(geom, qemicore::mol::io::Format::Xyz, 0, 1)
        .or_else(|_| {
            let format = qemicore::mol::io::Format::classify(geom)?;
            qemicore::mol::io::parse(geom, format, 0, 1)
        })
        .expect("mol");
    let basis = BasisSet::build("cc-pVDZ", &mol).expect("basis");
    let auxiliary = BasisSet::build(JKFIT, &mol).expect("auxiliary");
    SplitRij::new(&Ctx::new(), &basis, &auxiliary).expect("handle")
}

/// **Water and LiH, PBE/cc-pVDZ over def2-universal-JKFIT.** The split
/// build converges to the stored tensor's energy within `1e-9` Hartree in
/// the same number of iterations give or take one, and the result states
/// the fit, the iteration and what the handle held.
#[test]
fn a_pure_functional_on_the_split_build_is_the_stored_tensors_energy() {
    for (name, geom) in [("H2O", WATER), ("LiH", LIH)] {
        let fitted = run(&document(geom, "PBE", &stored()));
        let direct = run(&document(geom, "PBE", &split_build()));
        let difference = direct.energy.total - fitted.energy.total;
        println!(
            "{name} PBE/cc-pVDZ: split - stored = {difference:+.2e} Eh, iterations {} against {}",
            direct.diag.iterations, fitted.diag.iterations
        );
        assert!(difference.abs() < 1e-9, "{name}: {difference:e}");
        assert!(
            direct.diag.iterations.abs_diff(fitted.diag.iterations) <= 1,
            "{name}: {} against {}",
            direct.diag.iterations,
            fitted.diag.iterations
        );
        assert!(direct.diag.converged);

        let built = handle(geom);
        let route = direct.diag.mean_field.as_ref().expect("the route's record");
        assert_eq!(route.second_order.as_deref(), Some("off"));
        assert_eq!(
            route.interaction.as_deref(),
            Some("split RI-J, def2-universal-JKFIT; no exchange")
        );
        let coulomb = route.coulomb.as_ref().expect("the split block");
        assert_eq!(coulomb.build, "split");
        assert_eq!(coulomb.auxiliary, JKFIT);
        assert_eq!(coulomb.auxiliary_functions, built.naux());
        assert_eq!(coulomb.auxiliary_offered, built.naux_offered());
        assert_eq!(built.metric_solve(), MetricSolve::Cholesky);
        assert_eq!(coulomb.metric_solve, "cholesky");
        assert_eq!(coulomb.held_bytes, built.bytes());
        assert_eq!(
            coulomb.stored_tensor_bytes,
            df::packed_bytes(built.nbf(), built.naux())
        );
        assert!(coulomb.held_bytes < coulomb.stored_tensor_bytes);
        // The fit is reported as the stored route reports it.
        let fit = direct.fitting.as_ref().expect("the fit's record");
        let reference = fitted.fitting.as_ref().expect("the fit's record");
        assert_eq!(fit, reference);
        // The stored-tensor job carries none of this.
        let written = serde_json::to_string(&fitted).expect("json");
        assert!(!written.contains("\"coulomb\""), "{written}");

        // The plan charges the handle in place of the tensor.
        let plan = |engine: &Value| {
            workflow::plan(&spec(&document(geom, "PBE", engine)), u64::MAX).expect("plan")
        };
        let (split_plan, stored_plan) = (plan(&split_build()), plan(&stored()));
        assert_eq!(
            split_plan.memory.fitted_bytes,
            Some(split::held_bytes(built.naux_offered()))
        );
        assert_eq!(
            stored_plan.memory.fitted_bytes,
            Some(df::packed_bytes(built.nbf(), built.naux_offered()))
        );
        assert!(split_plan.memory.fitted_bytes < stored_plan.memory.fitted_bytes);
        println!(
            "{name}: plan holds {} bytes (split) against {} (stored tensor); required {} against \
             {}",
            split_plan.memory.fitted_bytes.unwrap_or(0),
            stored_plan.memory.fitted_bytes.unwrap_or(0),
            split_plan.memory.required_bytes,
            stored_plan.memory.required_bytes
        );
        match &split_plan.cost {
            CostEstimate::NotYet { not_yet } => {
                assert!(
                    not_yet.contains("a memory route, not a speed route"),
                    "{not_yet}"
                );
            }
            other @ CostEstimate::Predicted { .. } => {
                panic!("a split job quotes no time: {other:?}")
            }
        }
    }
    let report =
        qemicore::common::report::markdown::render(&run(&document(LIH, "PBE", &split_build())))
            .expect("report");
    assert!(report.contains("Coulomb build: `split`"), "{report}");
}

/// **The same bits on one thread and on four.**
#[test]
fn the_split_build_does_not_depend_on_the_thread_count() {
    let energy = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| run(&document(WATER, "PBE", &split_build())))
    };
    let (one, four) = (energy(1), energy(4));
    assert_eq!(one.energy.total.to_bits(), four.energy.total.to_bits());
    assert_eq!(one.diag.iterations, four.diag.iterations);
    assert_eq!(one.diag.residual.to_bits(), four.diag.residual.to_bits());
}

/// **Identity and refusals.** The stored-tensor job keeps the id recorded
/// before the member existed; the split job writes the member and the
/// iteration it runs; and everything the route does not serve is refused,
/// by the member wherever the refusal is this route's own.
#[test]
fn the_member_is_in_the_identity_only_when_named_and_refused_by_member() {
    // Recorded by the CLI built before the member existed: water,
    // PBE/cc-pVDZ, engine.fock = "df" and nothing else.
    let before = document(WATER, "PBE", &json!({"fock": "df"}));
    assert_eq!(run_id(&before), "ae9f215a");
    assert!(canonical(&before)["engine"].get("coulomb").is_none());
    assert_eq!(
        canonical(&before)["engine"]["second_order"]["mode"],
        "on-stall"
    );

    let asked = document(WATER, "PBE", &split_build());
    assert_ne!(run_id(&asked), "ae9f215a");
    let written = canonical(&asked);
    assert_eq!(written["engine"]["coulomb"], "split");
    assert_eq!(written["engine"]["fock"], "df");
    assert_eq!(written["engine"]["second_order"]["mode"], "off");
    assert_eq!(run_id(&written), run_id(&asked));
    // The mode spelled out is the mode it resolves to.
    let mut spelled = split_build();
    spelled["second_order"] = json!({"mode": "off"});
    assert_eq!(run_id(&document(WATER, "PBE", &spelled)), run_id(&asked));

    let field = |document: &Value, expected: &str| {
        let error = refused(document);
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        let stated = serde_json::to_value(&error).expect("json");
        assert_eq!(stated["field"], expected, "{error}");
        error.to_string()
    };
    let with = |extra: Value| {
        let mut engine = split_build();
        for (key, value) in extra.as_object().expect("an object") {
            engine[key] = value.clone();
        }
        engine
    };
    // No exchange exists on the route.
    let hartree_fock = field(&document(WATER, "", &split_build()), "engine.coulomb");
    assert!(hartree_fock.contains("Hartree-Fock"), "{hartree_fock}");
    for hybrid in ["B3LYP", "PBE0"] {
        let stated = field(&document(WATER, hybrid, &split_build()), "engine.coulomb");
        assert!(stated.contains("exact exchange"), "{stated}");
    }
    field(&document(WATER, "SCAN", &split_build()), "engine.coulomb");
    field(
        &document(WATER, "PBE", &with(json!({"exchange": "seminumerical"}))),
        "engine.coulomb",
    );
    field(
        &document(WATER, "PBE", &with(json!({"screening": "density"}))),
        "engine.coulomb",
    );
    // The spelling, the build it replaces the tensor of, the set, the
    // iteration.
    field(
        &document(WATER, "PBE", &with(json!({"coulomb": "direct"}))),
        "engine.coulomb",
    );
    for fock in [json!("dense"), json!("direct"), Value::Null] {
        let mut engine = json!({"coulomb": "split"});
        if !fock.is_null() {
            engine["fock"] = fock;
        }
        field(&document(WATER, "PBE", &engine), "engine.coulomb");
    }
    // A generated set is refused by its own door, which names the member.
    let generated = refused(&document(WATER, "PBE", &with(json!({"auxiliary": "auto"}))));
    assert_eq!(generated.code(), "UNSUPPORTED", "{generated}");
    assert!(
        generated.to_string().contains("engine.coulomb"),
        "{generated}"
    );
    for mode in ["always", "on-stall"] {
        field(
            &document(WATER, "PBE", &with(json!({"second_order": {"mode": mode}}))),
            "engine.second_order.mode",
        );
    }
    // Open shells.
    let mut radical = document("O 0 0 0\nH 0 0 0.97", "PBE", &split_build());
    radical["mol"]["mult"] = json!(2);
    radical["method"]["method"] = json!("UHF");
    let stated = field(&radical, "engine.coulomb");
    assert!(stated.contains("unrestricted"), "{stated}");

    // What every supplied-interaction route refuses, in that door's words.
    let unsupported = |document: &Value, named: &str| {
        let error = refused(document);
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        let stated = error.to_string();
        assert!(stated.contains(named), "{stated}");
        assert!(stated.contains("engine.coulomb = \"split\""), "{stated}");
    };
    let mut gradient = document(WATER, "PBE", &split_build());
    gradient["task"] = json!({"prop": "gradient"});
    unsupported(&gradient, "task.prop = \"gradient\"");
    let mut solvated = document(WATER, "PBE", &split_build());
    solvated["method"]["solvent"] = json!("water");
    unsupported(&solvated, "solvent");
    let mut correlated = document(WATER, "PBE", &split_build());
    correlated["method"]["method"] = json!("MP2");
    correlated["method"]["functional"] = json!("");
    let error = refused(&correlated);
    assert!(error.to_string().contains("engine.coulomb"), "{error}");

    let capabilities = workflow::capabilities_document().expect("capabilities");
    let stated = capabilities.to_string();
    assert!(stated.contains("split_coulomb"), "{stated}");
    assert!(
        stated.contains("a memory route, not a speed route"),
        "{stated}"
    );
}
