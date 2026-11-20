//! `cell.gaussian.pair_storage`: one fitted tensor for each set of k-pairs
//! related by transposition and time reversal, through a job.
//!
//! The storage is validated where it lives (`qemicore_gbloch::fitting`,
//! `crates/qemicore-gbloch/tests/pair_storage.rs`). What is held here is the
//! wiring:
//!
//! - **The library, to the bit.** A job that names `"unique"` is the library
//!   cycle with `PairStorage::Unique`: Hartree–Fock, an unrestricted state
//!   and MP2.
//! - **The same energy to rounding.** The `"unique"` energy is the `"every"`
//!   energy within `1e-12` Hartree for all three, which is the statement the
//!   library tests did not make for the unrestricted cycle and for MP2
//!   through a job.
//! - **Identity.** `"every"` spelled out is the member left out, and the run
//!   ids recorded before the member existed are unchanged.
//! - **What is reported.** The tensors kept and their bytes are the
//!   engine's own counts, and the plan's memory figure counts the kept ones.
//!
//! The system is the triclinic H₂ + He cell of `gaussian_cell_jobs.rs` in
//! STO-3G, on two- and three-point meshes.

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "tests compare method output to the bit and keep one scenario per function"
)]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::CalcResult;
use qemicore::workflow;
use qemicore_gbloch::uhf::{self, Spin};
use qemicore_gbloch::{Cell, KPoints, PairStorage, Settings, fitting, mp2, overlap, rhf};
use qemicore_pbc::kpoints::{Centering, MeshSpec};
use qemicore_pbc::{Crystal, poscar};
use serde_json::{Value, json};

const SCALE: &str = "0.529177210903";
const JKFIT: &str = "def2-universal-JKFIT";

fn skew() -> String {
    format!(
        "H2 He\n{SCALE}\n4.5 0 0\n0.5 5.0 0\n0 0.7 5.5\nH He\n2 1\nDirect\n\
         0.062505050505051 0.037454545454545 0.018181818181818\n\
         0.270585858585859 0.164727272727273 0.109090909090909\n\
         0.584888888888889 0.536000000000000 0.600000000000000\n"
    )
}

fn unique_settings() -> Settings {
    Settings {
        pair_threshold: 1e-6,
        short_range_threshold: 1e-6,
        reciprocal_threshold: 1e-8,
        convergence: 1e-8,
        pair_storage: PairStorage::Unique,
        ..Settings::default()
    }
}

fn document(method: &str, kmesh: [u32; 3], extra: &Value) -> Value {
    let mut block = json!({
        "pair_threshold": 1e-6,
        "short_range_threshold": 1e-6,
        "reciprocal_threshold": 1e-8,
        "convergence": 1e-8,
        "kmesh": kmesh
    });
    if let Value::Object(more) = extra {
        for (key, value) in more {
            block[key] = value.clone();
        }
    }
    json!({
        "mol": {"geom": skew(), "format": "poscar"},
        "method": {"method": method, "basis": "STO-3G"},
        "cell": {"periodic": [true, true, true], "gaussian": block}
    })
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

fn crystal(ctx: &Ctx, text: &str) -> Crystal {
    poscar::parse(ctx, text, [true; 3]).expect("a crystal")
}

fn mesh(divisions: [u32; 3]) -> MeshSpec {
    MeshSpec {
        divisions,
        centering: Centering::Gamma,
        half_shift: [false; 3],
    }
}

/// The run, the plan and the canonical document refuse `document` in the
/// same words.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = workflow::execute(&Ctx::new(), &spec).expect_err("refused");
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = workflow::settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

fn unique() -> Value {
    json!({"pair_storage": "unique"})
}

/// **Hartree–Fock and MP2 on a three-point mesh**, whose points `±1/3` are
/// each other's inverses: the job is the library cycle on the lean storage
/// to the bit, its energies are the default storage's within `1e-12`
/// Hartree, and the block states what the fit kept from the engine's own
/// counts.
#[test]
fn hartree_fock_and_mp2_are_the_library_on_the_lean_storage() {
    let ctx = Ctx::new();
    let text = skew();
    let crystal = crystal(&ctx, &text);
    let cell = Cell::new(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([3, 1, 1])).expect("mesh");
    let settings = unique_settings();
    let one = overlap::run(&ctx, &cell, &kpoints, &settings).expect("overlap");
    let fitted = fitting::run(&ctx, &cell, &kpoints, &one, &settings).expect("fit");
    let state = rhf::solve(&ctx, &cell, &kpoints, &one, &fitted, &settings).expect("RHF");
    let correlated = mp2::run(&ctx, &kpoints, &fitted, &state).expect("MP2");

    let hf = run(&document("GTO-HF", [3, 1, 1], &unique()));
    assert_eq!(hf.energy.total.to_bits(), state.energy_total.to_bits());
    let hf_every = run(&document("GTO-HF", [3, 1, 1], &json!({})));
    let difference = hf.energy.total - hf_every.energy.total;
    println!("GTO-HF 3x1x1: unique - every = {difference:+.2e} Eh per cell");
    assert!(difference.abs() < 1e-12, "{difference:e}");

    let lean = run(&document("GTO-MP2", [3, 1, 1], &unique()));
    assert_eq!(
        lean.energy.total.to_bits(),
        correlated.energy_total.to_bits()
    );
    let every = run(&document("GTO-MP2", [3, 1, 1], &json!({})));
    let difference = lean.energy.total - every.energy.total;
    let correlation = |r: &CalcResult| {
        r.gaussian_bloch
            .as_ref()
            .and_then(|b| b.mp2.as_ref())
            .expect("mp2 block")
            .correlation_ha
    };
    let correlation_difference = correlation(&lean) - correlation(&every);
    println!(
        "GTO-MP2 3x1x1: unique - every = {difference:+.2e} Eh per cell, correlation \
         {correlation_difference:+.2e}"
    );
    assert!(difference.abs() < 1e-12, "{difference:e}");
    assert!(
        correlation_difference.abs() < 1e-12,
        "{correlation_difference:e}"
    );
    assert_eq!(
        correlation(&lean).to_bits(),
        correlated.energy_correlation.to_bits()
    );

    // What was kept, from the engine's counts: 9 pairs read, fewer stored.
    let kept = hf
        .gaussian_bloch
        .as_ref()
        .and_then(|b| b.pair_storage.as_ref())
        .expect("the storage block");
    let (naux, nbf) = (cell.auxiliary().n_functions(), cell.basis().n_functions());
    assert_eq!(kept.storage, "unique");
    assert_eq!(kept.pairs, "every pair");
    assert_eq!(kept.pairs_held, 9);
    assert_eq!(kept.stored_pairs, fitted.stored_pairs());
    assert!(kept.stored_pairs < 9);
    assert_eq!(kept.tensor_bytes, fitted.tensor_bytes);
    assert_eq!(
        kept.tensor_bytes,
        fitting::stored_bytes(
            &kpoints,
            fitting::Pairs::All,
            PairStorage::Unique,
            naux,
            nbf
        )
        .expect("bytes")
    );
    assert_eq!(
        kept.every_pair_bytes,
        fitting::formal_bytes_for(fitting::Pairs::All, 3, naux, nbf).expect("bytes")
    );
    assert!(
        hf_every
            .gaussian_bloch
            .as_ref()
            .expect("block")
            .pair_storage
            .is_none()
    );
    let written = serde_json::to_string(&hf_every).expect("json");
    assert!(!written.contains("pair_storage"), "{written}");
    let report = qemicore::common::report::markdown::render(&hf).expect("report");
    assert!(
        report.contains("fitted k-pair tensors kept (`unique` storage"),
        "{report}"
    );

    // The plan counts the kept tensors and says so.
    let lean_plan =
        workflow::plan(&spec(&document("GTO-HF", [3, 1, 1], &unique())), u64::MAX).expect("plan");
    let every_plan =
        workflow::plan(&spec(&document("GTO-HF", [3, 1, 1], &json!({}))), u64::MAX).expect("plan");
    assert_eq!(lean_plan.memory.fitted_bytes, Some(kept.tensor_bytes));
    assert_eq!(every_plan.memory.fitted_bytes, Some(kept.every_pair_bytes));
    assert!(lean_plan.memory.required_bytes < every_plan.memory.required_bytes);
    assert!(
        lean_plan
            .plan
            .rationale
            .contains("one fitted tensor per set of related k-pairs"),
        "{}",
        lean_plan.plan.rationale
    );
    assert!(!every_plan.plan.rationale.contains("related k-pairs"));
}

/// **An unrestricted state** on the same three-point mesh: the job is `uhf::run`
/// on the lean storage to the bit and the default storage's energy within
/// `1e-12` Hartree.
#[test]
fn an_unrestricted_state_agrees_between_the_storages() {
    let ctx = Ctx::new();
    let text = skew();
    let crystal = crystal(&ctx, &text);
    let cell = Cell::open(&ctx, &crystal, 0, "STO-3G", JKFIT).expect("cell");
    let kpoints = KPoints::new(&ctx, &cell, mesh([3, 1, 1])).expect("mesh");
    let direct = uhf::run(&ctx, &cell, &kpoints, &unique_settings(), Spin::fixed(2)).expect("UHF");

    let mut extra = unique();
    extra["spin"] = json!({"unpaired": 2});
    let lean = run(&document("GTO-HF", [3, 1, 1], &extra));
    assert_eq!(lean.energy.total.to_bits(), direct.energy_total.to_bits());
    let every = run(&document(
        "GTO-HF",
        [3, 1, 1],
        &json!({"spin": {"unpaired": 2}}),
    ));
    let difference = lean.energy.total - every.energy.total;
    println!("GTO-HF (unrestricted) 3x1x1: unique - every = {difference:+.2e} Eh per cell");
    assert!(difference.abs() < 1e-12, "{difference:e}");
    let kept = lean
        .gaussian_bloch
        .as_ref()
        .and_then(|b| b.pair_storage.as_ref())
        .expect("the storage block");
    assert_eq!(kept.pairs_held, 9);
    assert!(kept.stored_pairs < 9, "{}", kept.stored_pairs);
    let moment = |r: &CalcResult| {
        r.gaussian_bloch
            .as_ref()
            .and_then(|b| b.spin.as_ref())
            .expect("spin")
            .moment
    };
    assert!((moment(&lean) - moment(&every)).abs() < 1e-10);
}

/// **Identity and refusals.** `"every"` spelled out is the member left out;
/// the ids recorded with a build that predates the member are unchanged; the
/// canonical document carries the key only for `"unique"`, in one spelling;
/// an unknown spelling and a gradient job are refused by the member's name
/// from the run, the plan and the canonical document.
#[test]
fn the_member_is_in_the_identity_only_when_it_names_unique() {
    // Recorded by the CLI built before the member existed.
    let hf = document("GTO-HF", [2, 1, 1], &json!({}));
    let mp2 = document("GTO-MP2", [2, 1, 1], &json!({}));
    assert_eq!(run_id(&hf), "fc8260c0");
    assert_eq!(run_id(&mp2), "72cb3a1f");
    for same in ["every", "Every", "EVERY"] {
        let spelled = document("GTO-HF", [2, 1, 1], &json!({"pair_storage": same}));
        assert_eq!(run_id(&spelled), "fc8260c0", "{same}");
        assert!(
            canonical(&spelled)["cell"]["gaussian"]
                .get("pair_storage")
                .is_none()
        );
    }
    assert!(
        canonical(&hf)["cell"]["gaussian"]
            .get("pair_storage")
            .is_none()
    );
    let lean = document("GTO-HF", [2, 1, 1], &json!({"pair_storage": "Unique"}));
    assert_ne!(run_id(&lean), "fc8260c0");
    assert_eq!(
        run_id(&lean),
        run_id(&document("GTO-HF", [2, 1, 1], &unique()))
    );
    assert_eq!(
        canonical(&lean)["cell"]["gaussian"]["pair_storage"],
        "unique"
    );
    assert_ne!(
        run_id(&document("GTO-MP2", [2, 1, 1], &unique())),
        "72cb3a1f"
    );

    let unknown = refused(&document(
        "GTO-HF",
        [2, 1, 1],
        &json!({"pair_storage": "half"}),
    ));
    assert_eq!(unknown.code(), "INVALID_INPUT", "{unknown}");
    assert!(
        unknown.to_string().contains("cell.gaussian.pair_storage"),
        "{unknown}"
    );
    let mut gradient = document("GTO-HF", [1, 1, 1], &unique());
    gradient["task"] = json!({"prop": "gradient"});
    let unmeasured = refused(&gradient);
    assert_eq!(unmeasured.code(), "INVALID_INPUT", "{unmeasured}");
    let text = unmeasured.to_string();
    assert!(text.contains("cell.gaussian.pair_storage"), "{text}");
    assert!(text.contains("gradient"), "{text}");
    // The default storage on a gradient job is admitted as before.
    let mut plain = document("GTO-HF", [1, 1, 1], &json!({"pair_storage": "every"}));
    plain["task"] = json!({"prop": "gradient"});
    workflow::plan(&spec(&plain), u64::MAX).expect("the default storage plans a gradient");

    let capabilities = workflow::capabilities_document().expect("capabilities");
    let stated = capabilities.to_string();
    assert!(stated.contains("cell.gaussian.pair_storage"), "{stated}");
}
