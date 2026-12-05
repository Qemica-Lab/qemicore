//! `method.reference = "uhf"`: MP2, CCSD and CCSD(T) on the UHF determinant
//! of a closed shell, through the job layer.
//!
//! The methods are the open-shell ones — unrestricted MP2, UCCSD and
//! UCCSD(T) — validated where they live. What is held here is the wiring:
//! that a singlet job reaches them with the determinant its UHF converged,
//! that the result and the plan say which determinant that was, and that
//! everything written for the restricted reference is refused by name.
//!
//! # The references
//!
//! - **The closed-shell method.** On a molecule whose RHF solution is
//!   stable the UHF determinant is the RHF one, and the unrestricted
//!   equations give the closed-shell energies: dense, from Cholesky vectors,
//!   from a fitted basis, and with a frozen core.
//! - **Exact.** Two electrons are described exactly by singles and doubles
//!   on any determinant, so UCCSD on the broken-symmetry UHF of stretched H₂
//!   is the closed-shell CCSD energy on the (unstable) RHF one.
//! - **PySCF 2.13.1.** `scf.UHF` followed through its internal instability,
//!   then `mp.UMP2`, `cc.UCCSD` and `ccsd_t`, on stretched H₂, stretched
//!   water and stretched LiH in 6-31G. The two programs' basis tables and
//!   convergence leave differences of a few 1e-9 Eh; the gate is 5e-8.

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const STRETCHED_H2: &str = "H 0 0 0\nH 0 0 2.5";
const STRETCHED_WATER: &str = "O 0 0 0\nH 0 1.5 1.16\nH 0 -1.5 1.16";
const STRETCHED_LIH: &str = "Li 0 0 0\nH 0 0 3.6";

/// Agreement of the unrestricted and closed-shell equations on one
/// determinant: the amplitude equations' convergence, measured at 4e-10.
const SAME_DETERMINANT: f64 = 1e-8;
/// Agreement with PySCF: see the module documentation.
const PYSCF: f64 = 5e-8;

const FOLLOW: &str = r#","stability":{"mode":"follow"}"#;

/// A singlet job; `members` extend `method` and `engine` extends `engine`.
fn singlet(geom: &str, method: &str, basis: &str, members: &str, engine: &str) -> JobSpec {
    let json = format!(
        r#"{{"mol":{{"geom":{geom},"mult":1}},"method":{{"method":"{method}","basis":"{basis}"{members}}},"engine":{{"convergence":1e-10{engine}}}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    JobSpec::from_json(&json).expect("job document")
}

/// The same job on the UHF determinant.
fn unrestricted(geom: &str, method: &str, basis: &str, members: &str, engine: &str) -> JobSpec {
    singlet(
        geom,
        method,
        basis,
        &format!(r#","reference":"uhf"{members}"#),
        engine,
    )
}

fn run(spec: &JobSpec) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), spec).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    result
}

fn refusal(outcome: qemicore::common::Result<CalcResult>) -> QError {
    match outcome {
        Err(error) => error,
        Ok(result) => result.error.expect("a refusal"),
    }
}

fn warned(result: &CalcResult, code: &str) -> bool {
    result.warnings.iter().any(|w| w.code == code)
}

fn s_squared(result: &CalcResult) -> f64 {
    serde_json::to_value(result).expect("json")["diag"]["s_squared"]
        .as_f64()
        .expect("<S^2> of an unrestricted reference")
}

/// **On a stable closed shell the energies are the closed-shell method's.**
/// Water: the UHF determinant is the RHF one, uncontaminated, and each of
/// the three methods gives the energy it gives on RHF — from dense
/// integrals, from Cholesky vectors, and with the oxygen core frozen.
#[test]
fn on_a_stable_closed_shell_the_energies_are_the_closed_shell_methods() {
    for (method, members, engine) in [
        ("MP2", "", ""),
        ("CCSD", "", ""),
        ("CCSD(T)", "", ""),
        ("MP2", r#","frozen_core":1"#, ""),
        ("CCSD(T)", r#","frozen_core":1"#, ""),
        ("CCSD(T)", "", r#","cholesky_threshold":1e-10"#),
    ] {
        let restricted = run(&singlet(WATER, method, "6-31G", members, engine));
        let found = run(&unrestricted(WATER, method, "6-31G", members, engine));
        let name = format!("{method} {members} {engine}");
        assert!(
            (found.energy.scf - restricted.energy.scf).abs() < 1e-9,
            "{name}: UHF {} against RHF {}",
            found.energy.scf,
            restricted.energy.scf
        );
        assert!(
            (found.energy.total - restricted.energy.total).abs() < SAME_DETERMINANT,
            "{name}: {} against {} ({:e})",
            found.energy.total,
            restricted.energy.total,
            found.energy.total - restricted.energy.total
        );
        assert!(s_squared(&found).abs() < 1e-8, "{name}");
        assert_eq!(found.status, restricted.status, "{name}");
        assert!(!warned(&found, "SPIN_CONTAMINATION"), "{name}");
    }
}

/// The same identity from a fitted basis, where the open-shell methods run
/// from three-index factors.
#[test]
fn the_fitted_routes_agree_on_a_stable_closed_shell() {
    for method in ["MP2", "CCSD(T)"] {
        let engine = r#","fock":"df""#;
        let restricted = run(&singlet(WATER, method, "cc-pVDZ", "", engine));
        let found = run(&unrestricted(WATER, method, "cc-pVDZ", "", engine));
        assert!(
            (found.energy.total - restricted.energy.total).abs() < SAME_DETERMINANT,
            "{method}: {} against {}",
            found.energy.total,
            restricted.energy.total
        );
    }
}

/// **Two electrons are exact on either determinant.** Stretched H₂: the
/// restricted solution is unstable, the stability analysis follows it to the
/// broken-symmetry UHF 0.14 Eh below, and UCCSD on that determinant is the
/// closed-shell CCSD on the restricted one — both are full configuration
/// interaction. The triples vanish. The reference is the UHF job's own, and
/// second order on it is PySCF's UMP2.
#[test]
fn two_electrons_on_the_broken_symmetry_determinant_are_exact() {
    let restricted = run(&singlet(STRETCHED_H2, "CCSD", "6-31G", "", ""));
    assert!(warned(&restricted, "SCF_UNSTABLE"));
    let reference = run(&singlet(STRETCHED_H2, "UHF", "6-31G", "", FOLLOW));
    let doubles = run(&unrestricted(STRETCHED_H2, "CCSD", "6-31G", "", FOLLOW));
    let triples = run(&unrestricted(STRETCHED_H2, "CCSD(T)", "6-31G", "", FOLLOW));
    let second = run(&unrestricted(STRETCHED_H2, "MP2", "6-31G", "", FOLLOW));

    // The determinant is the broken-symmetry one, and the job says so.
    assert!(doubles.energy.scf < restricted.energy.scf - 0.1);
    assert!((doubles.energy.scf - reference.energy.total).abs() < 1e-10);
    assert!((s_squared(&doubles) - 0.978_622_6).abs() < 1e-5);
    for code in ["SCF_FOLLOWED_INSTABILITY", "SPIN_CONTAMINATION"] {
        assert!(warned(&doubles, code), "{code}");
    }
    assert_eq!(doubles.status, Status::Warn);

    assert!(
        (doubles.energy.total - restricted.energy.total).abs() < 1e-9,
        "UCCSD {} against CCSD {}",
        doubles.energy.total,
        restricted.energy.total
    );
    assert!((triples.energy.total - doubles.energy.total).abs() < 1e-10);

    // PySCF: UHF −0.9974078725, UMP2 −0.9974936245, UCCSD −1.0008131526.
    for (name, found, pyscf) in [
        ("UHF", second.energy.scf, -0.997_407_872_5),
        ("UMP2", second.energy.total, -0.997_493_624_5),
        ("UCCSD", doubles.energy.total, -1.000_813_152_6),
    ] {
        assert!(
            (found - pyscf).abs() < PYSCF,
            "{name}: {found} against {pyscf}"
        );
    }
    // Second order on the restricted determinant is another number entirely.
    let closed = run(&singlet(STRETCHED_H2, "MP2", "6-31G", "", ""));
    assert!((closed.energy.total - second.energy.total).abs() > 0.05);
}

/// **Many electrons, against PySCF.** Stretched water (both bonds, ⟨S²⟩
/// 1.76) and stretched LiH (0.96): the broken-symmetry UHF and unrestricted
/// MP2, CCSD and CCSD(T) on it. The energies are not the restricted ones:
/// RHF-CCSD(T) on stretched water lies 13 mEh below, on a determinant
/// perturbative triples are not valid for.
#[test]
fn broken_symmetry_energies_match_pyscf() {
    let cases: [(&str, &str, f64, f64, [(&str, f64); 3]); 2] = [
        (
            "water",
            STRETCHED_WATER,
            -75.781_255_065_5,
            1.761_659_88,
            [
                ("MP2", -75.839_896_246_9),
                ("CCSD", -75.869_869_631_6),
                ("CCSD(T)", -75.874_482_579_0),
            ],
        ),
        (
            "LiH",
            STRETCHED_LIH,
            -7.931_195_002_2,
            0.955_683_32,
            [
                ("MP2", -7.931_842_904_1),
                ("CCSD", -7.936_583_226_8),
                ("CCSD(T)", -7.936_689_441_0),
            ],
        ),
    ];
    for (name, geometry, uhf, spin, methods) in cases {
        for (method, pyscf) in methods {
            let found = run(&unrestricted(geometry, method, "6-31G", "", FOLLOW));
            assert!(
                (found.energy.scf - uhf).abs() < PYSCF,
                "{name} UHF: {} against {uhf}",
                found.energy.scf
            );
            assert!((s_squared(&found) - spin).abs() < 1e-5, "{name}");
            assert!(
                (found.energy.total - pyscf).abs() < PYSCF,
                "{name} {method}: {} against {pyscf} ({:e})",
                found.energy.total,
                found.energy.total - pyscf
            );
        }
    }
    let restricted = run(&singlet(STRETCHED_WATER, "CCSD(T)", "6-31G", "", ""));
    let found = run(&unrestricted(
        STRETCHED_WATER,
        "CCSD(T)",
        "6-31G",
        "",
        FOLLOW,
    ));
    assert!(found.energy.total - restricted.energy.total > 5e-3);
}

/// **The engine does not break symmetry unasked.** Without
/// `engine.stability.mode = "follow"` the UHF of stretched H₂ stays on the
/// restricted determinant, the job says the solution is unstable, and the
/// energy is the closed-shell one.
#[test]
fn without_following_the_determinant_is_the_restricted_one_and_says_so() {
    let restricted = run(&singlet(STRETCHED_H2, "MP2", "6-31G", "", ""));
    let found = run(&unrestricted(STRETCHED_H2, "MP2", "6-31G", "", ""));
    assert!(warned(&found, "SCF_UNSTABLE"));
    assert!(!warned(&found, "SCF_FOLLOWED_INSTABILITY"));
    assert!(s_squared(&found).abs() < 1e-8);
    assert!((found.energy.total - restricted.energy.total).abs() < 1e-9);
}

/// **The result, the plan and the canonical document state the reference.**
/// The member is written back in lower case whatever its spelling, is part
/// of the job's identity, and is absent from a job that does not name it;
/// the plan's rationale and the coupled-cluster block name the determinant;
/// the plan prices the unrestricted method.
#[test]
fn the_reference_is_stated_and_is_part_of_the_identity() {
    let spec = unrestricted(WATER, "CCSD(T)", "6-31G", "", "");
    let result = run(&spec);
    let value = serde_json::to_value(&result).expect("json");
    assert_eq!(value["coupled_cluster"]["open_shell"]["reference"], "UHF");
    assert_eq!(value["plan"]["level"], "CCSD(T)/6-31G");
    let rationale = value["plan"]["rationale"].as_str().expect("rationale");
    assert!(rationale.contains("method.reference = uhf"), "{rationale}");

    let canonical = workflow::resolve(&spec).expect("resolved").spec;
    assert_eq!(canonical.method.reference.as_deref(), Some("uhf"));
    let shouted = singlet(WATER, "CCSD(T)", "6-31G", r#","reference":"UHF""#, "");
    let plan = workflow::plan(&spec, u64::MAX).expect("plan");
    assert_eq!(plan.run_id, result.run.id);
    assert_eq!(
        workflow::plan(&shouted, u64::MAX).expect("plan").run_id,
        plan.run_id
    );
    assert!(plan.plan.rationale.contains("method.reference = uhf"));

    let plain = singlet(WATER, "CCSD(T)", "6-31G", "", "");
    let closed = workflow::plan(&plain, u64::MAX).expect("plan");
    assert_ne!(closed.run_id, plan.run_id);
    assert_eq!(closed.plan.rationale, "pinned");
    let document =
        serde_json::to_value(workflow::resolve(&plain).expect("resolved").spec).expect("json");
    assert!(document["method"].get("reference").is_none());
    // The unrestricted amplitudes are held in three spin blocks.
    assert!(plan.memory.required_bytes > closed.memory.required_bytes);
    match &plan.cost {
        CostEstimate::NotYet { not_yet } => {
            assert!(not_yet.contains("UCCSD on the UHF reference"), "{not_yet}");
        }
        CostEstimate::Predicted { .. } => panic!("coupled cluster has no timing model"),
    }
}

/// The run and the plan refuse `spec` in the same words, naming `names`,
/// with nothing reserved.
fn assert_refused(spec: &JobSpec, code: &str, names: &str) {
    let ctx = Ctx::new();
    let ran = refusal(workflow::execute(&ctx, spec));
    let planned = workflow::plan(spec, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ctx.memory().used(), 0);
    for error in [&ran, &planned] {
        assert_eq!(error.code(), code, "{names}: {error}");
        let text = error.to_string();
        assert!(text.contains(names), "{names}: {text}");
    }
    assert_eq!(ran.to_string(), planned.to_string(), "{names}");
}

/// A water job at multiplicity `mult` with `rest` as its other sections.
fn water(mult: u32, rest: &str) -> JobSpec {
    JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587","mult":{mult}}},{rest}}}"#
    ))
    .expect("job document")
}

/// **Where the member is not read it is refused by name**, by the run and
/// the plan alike: another spelling, another method, an open shell.
#[test]
fn another_value_method_or_multiplicity_is_refused_by_name() {
    assert_refused(
        &water(1, r#""method":{"method":"CCSD","reference":"rohf"}"#),
        "INVALID_INPUT",
        "method.reference",
    );
    let cases = [
        (
            1,
            r#""method":{"method":"UHF","reference":"uhf"}"#,
            "method.method = \"UHF\"",
        ),
        (
            1,
            r#""method":{"method":"HF","functional":"PBE","reference":"uhf"}"#,
            "method.method",
        ),
        (
            1,
            r#""method":{"method":"ROHF-CCSD(T)","reference":"uhf"}"#,
            "ROHF reference",
        ),
        (
            1,
            r#""method":{"method":"PNO-CCSD(T)","basis":"cc-pVDZ","reference":"uhf"},"engine":{"fock":"df"}"#,
            "method.method",
        ),
        (
            1,
            r#""method":{"method":"SCS-MP2","reference":"uhf"}"#,
            "SCS-MP2 on a job with method.reference",
        ),
        (
            3,
            r#""method":{"method":"CCSD","reference":"uhf"}"#,
            "open shell (multiplicity 3)",
        ),
    ];
    for (mult, rest, names) in cases {
        assert_refused(&water(mult, rest), "UNSUPPORTED", names);
    }
}

/// **What the route is not wired with is refused by name**: every
/// derivative, truncation, composite, environment and analysis of a
/// closed-shell correlated job, and an integral-direct reference with no
/// decomposition, which the unrestricted equations cannot read.
#[test]
fn every_member_the_route_lacks_is_refused_by_name() {
    let cases = [
        (
            r#""method":{"method":"MP2","reference":"uhf"},"task":{"prop":"gradient"}"#,
            "task.prop = \"gradient\"",
        ),
        (
            r#""method":{"method":"CCSD","reference":"uhf"},"task":{"prop":"optimize"}"#,
            "task.prop = \"optimize\"",
        ),
        (
            r#""method":{"method":"CCSD","reference":"uhf"},"task":{"prop":"frequencies"}"#,
            "task.prop",
        ),
        (
            r#""method":{"method":"CCSD","reference":"uhf"},"task":{"prop":"excitations"}"#,
            "task.prop = \"excitations\"",
        ),
        (
            r#""method":{"method":"CCSD","reference":"uhf","fno_threshold":1e-4}"#,
            "method.fno_threshold",
        ),
        (
            r#""method":{"method":"CCSD(T)","reference":"uhf","focal_point":{"basis":"cc-pV[DT]Z"}}"#,
            "method.focal_point",
        ),
        (
            r#""method":{"method":"MP2","reference":"uhf","basis":"cc-pV[DT]Z"}"#,
            "basis-set ladder",
        ),
        (
            r#""method":{"method":"CCSD","reference":"uhf","solvent":"cpcm"}"#,
            "method.solvent",
        ),
        (
            r#""method":{"method":"MP2","reference":"uhf","dispersion":"d3bj"}"#,
            "method.dispersion",
        ),
        (
            r#""method":{"method":"MP2","reference":"uhf"},"task":{"bond_orders":true}"#,
            "task.bond_orders",
        ),
        (
            r#""method":{"method":"MP2","reference":"uhf"},"task":{"counterpoise":{"fragments":[{"atoms":[0],"charge":0,"multiplicity":1},{"atoms":[1,2],"charge":0,"multiplicity":1}]}}"#,
            "task.counterpoise",
        ),
        (
            r#""method":{"method":"CCSD","reference":"uhf"},"engine":{"fock":"direct"}"#,
            "(CCSD with method.reference = \"uhf\") with engine.fock = \"direct\"",
        ),
    ];
    for (rest, names) in cases {
        assert_refused(&water(1, rest), "UNSUPPORTED", names);
    }
}

/// **The capabilities document says it**, and the coupled-cluster block no
/// longer says the form is inexpressible.
#[test]
fn the_capabilities_document_states_the_member() {
    let document = workflow::capabilities_document().expect("document");
    let block = &document["correlated_reference"];
    assert!(
        block["request"]
            .as_str()
            .expect("request")
            .contains("method.reference = \"uhf\"")
    );
    assert_eq!(
        block["methods"],
        serde_json::json!(["MP2", "CCSD", "CCSD(T)"])
    );
    let form = document["coupled_cluster"]["closed_shell_in_unrestricted_form"]
        .as_str()
        .or_else(|| {
            document["coupled_cluster"]["open_shell"]["closed_shell_in_unrestricted_form"].as_str()
        })
        .expect("the statement");
    assert!(form.contains("method.reference"), "{form}");
    assert!(!form.contains("not expressible"), "{form}");
}
