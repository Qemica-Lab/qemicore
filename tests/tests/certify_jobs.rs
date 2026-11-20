//! Certify mode through the job layer (`engine.certify`): a plain UHF energy
//! that asked for it is the direct `qemicore_scf::certify::unrestricted`
//! call, reported as `diag.mean_field.certify` with the linearized SCF error
//! in the budget; absence keeps the ordinary job and its identity; every
//! other job is refused by name, at the plan and at the run alike. STO-3G
//! diatomics only.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::TermKind;
use qemicore::common::schema::job::JobSpec;
use qemicore::workflow;
use serde_json::{Value, json};

/// Triplet O₂ at 2.28 bohr: DIIS from the default guess stops on a saddle
/// that certify mode follows to the minimum 1.2e-3 Eh lower
/// (`qemicore-scf/src/certify/tests.rs`).
const OXYGEN: &str = "O 0 0 0\nO 0 0 1.206524040\n";

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

fn job(certify: Option<Value>) -> Value {
    let mut document = json!({
        "mol": {"geom": OXYGEN, "charge": 0, "mult": 3},
        "method": {"method": "UHF", "basis": "STO-3G"},
        "task": {"prop": "energy"}
    });
    if let Some(certify) = certify {
        document["engine"] = json!({"certify": certify});
    }
    document
}

fn canonical_id(document: &Value) -> String {
    workflow::settings::canonical_spec(&spec(document))
        .expect("canonical")
        .content_hash()
        .expect("a hash")
        .short()
}

fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = workflow::execute(&Ctx::new(), &spec).expect_err("refused");
    let planned = workflow::plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ran.to_string(), planned.to_string());
    ran
}

/// **The certified job leaves the saddle the ordinary job stops on**, and
/// reports what it found: the follow, the solutions with their `⟨S²⟩`, a
/// converged minimum, and the linearized error as a heuristic numeric term.
#[test]
fn a_certified_job_follows_the_oxygen_saddle_to_the_minimum() {
    let ctx = Ctx::new();
    let certified = workflow::execute(&ctx, &spec(&job(Some(json!({}))))).expect("a result");
    assert!(certified.error.is_none(), "{:?}", certified.error);
    assert!((certified.energy.total - -147.635_098_808).abs() < 1e-6);
    let info = certified
        .diag
        .mean_field
        .as_ref()
        .and_then(|m| m.certify.as_ref())
        .expect("the certify block");
    assert!(info.minimum && info.converged);
    assert_eq!(info.follows, 1);
    assert!(info.solutions[0].energy > certified.energy.total + 1e-3);
    assert!(info.solutions.iter().all(|s| s.s_squared > 1.9));
    assert!(info.linearized_error.is_some());
    let term = certified
        .unc
        .terms
        .iter()
        .find(|t| t.source.as_deref() == Some(workflow::certify::LINEARIZED_TERM_SOURCE))
        .expect("the linearized term");
    assert_eq!(term.kind, TermKind::Numeric);

    let plain = workflow::execute(&ctx, &spec(&job(None))).expect("a result");
    assert!(
        plain
            .diag
            .mean_field
            .as_ref()
            .is_none_or(|m| m.certify.is_none())
    );
    assert!(plain.energy.total > certified.energy.total - 1e-9);
}

/// **Absent is the ordinary job**; present, the controls are written back in
/// full, so the defaults spelled out are the empty block.
#[test]
fn certify_enters_the_identity_only_when_present() {
    let plain = canonical_id(&job(None));
    let empty = canonical_id(&job(Some(json!({}))));
    assert_ne!(plain, empty);
    assert_eq!(
        empty,
        canonical_id(&job(Some(json!({
            "multi_start": "when-soft", "starts": 4, "perturbation": 0.05,
            "seed": 0x5eed_c0de_u64, "soft_threshold": 1e-2
        }))))
    );
    assert_ne!(empty, canonical_id(&job(Some(json!({"starts": 2})))));
}

/// **Refused by name** on a restricted reference, on another task, beside a
/// member the route does not read, on a functional without a kernel, and on
/// an out-of-range control.
#[test]
fn certify_is_refused_where_it_does_not_run() {
    let mut restricted = job(Some(json!({})));
    restricted["mol"]["mult"] = json!(1);
    restricted["method"]["method"] = json!("HF");
    assert!(matches!(refused(&restricted), QError::Unsupported { .. }));

    let mut gradient = job(Some(json!({})));
    gradient["task"]["prop"] = json!("gradient");
    assert!(matches!(refused(&gradient), QError::Unsupported { .. }));

    let mut exported = job(Some(json!({})));
    exported["task"]["molden"] = json!(true);
    let error = refused(&exported);
    assert!(error.to_string().contains("task.molden"), "{error}");

    let mut meta = job(Some(json!({})));
    meta["method"]["functional"] = json!("SCAN");
    let error = refused(&meta);
    assert!(error.to_string().contains("SCAN"), "{error}");

    let zero = refused(&job(Some(json!({"starts": 0}))));
    assert!(matches!(zero, QError::InvalidInput { .. }));
}

/// **UKS too**: a functional with a density kernel certifies through the
/// same door, with the certificate on the Kohn–Sham Hessian.
#[test]
fn a_certified_kohn_sham_job_reports_its_certificate() {
    let mut document = job(Some(json!({"multi_start": "never"})));
    document["method"]["functional"] = json!("PBE");
    let result = workflow::execute(&Ctx::new(), &spec(&document)).expect("a result");
    assert!(result.error.is_none(), "{:?}", result.error);
    let info = result
        .diag
        .mean_field
        .as_ref()
        .and_then(|m| m.certify.as_ref())
        .expect("the certify block");
    assert!(!info.multi_start);
    assert!(info.converged, "{info:?}");
    assert!((info.solutions.last().expect("a solution").energy - result.energy.total).abs() < 1e-9);
}
