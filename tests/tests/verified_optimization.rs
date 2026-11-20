//! A converged structure checked to be what was sought: the
//! gap worth naming loudest, because it has no
//! symptom. An optimizer stops where the forces are small, and they are
//! small at a saddle too.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, Status};

const WATER: &str = "O 0 0 0.1173\\nH 0 0.7572 -0.4692\\nH 0 -0.7572 -0.4692\\n";
/// Planar ammonia: the inversion transition state. Every force lies in the
/// plane, so an optimizer that projects rigid motion and nothing else stays
/// planar by symmetry and converges there.
const PLANAR_AMMONIA: &str = "N 0 0 0\\nH 1.01 0 0\\nH -0.505 0.8747 0\\nH -0.505 -0.8747 0\\n";
/// The H₃ saddle guess the saddle tests use.
const H3: &str = "H 0.00 0.00 0.00\\nH 0.00 0.00 0.90\\nH 0.00 0.00 1.95\\n";

fn job(geom: &str, prop: &str, opt: &str, extra_mol: &str) -> String {
    let method = if extra_mol.contains("mult") {
        "UHF"
    } else {
        "RHF"
    };
    format!(
        r#"{{"mol":{{"geom":"{geom}"{extra_mol}}},"method":{{"method":"{method}","basis":"STO-3G"}},
            "task":{{"prop":"{prop}"}},"engine":{{"opt":{opt}}}}}"#
    )
}

fn run(json: &str) -> Result<CalcResult, qemicore_common::QError> {
    let spec = JobSpec::from_json(json).expect("spec");
    qemicore::workflow::execute(&Ctx::new(), &spec)
}

/// **A minimum verifies as a minimum, and a planar start that converges to
/// the inversion saddle is caught.** Water: no imaginary mode, no warning,
/// the id differs from the unverified job's. Planar ammonia: the forces
/// converge — the optimizer cannot tell — and the Hessian finds one
/// imaginary mode near `−1100 cm⁻¹`, so the job warns `OPT_CHARACTER`.
#[test]
fn a_saddle_reached_as_a_minimum_is_caught() {
    let water = run(&job(WATER, "optimize", r#"{"verify":true}"#, "")).expect("water");
    assert_eq!(water.status, Status::Ok, "{:?}", water.warnings);
    let v = water
        .opt
        .as_ref()
        .expect("opt")
        .verification
        .as_ref()
        .expect("verification");
    assert_eq!((v.imaginary, v.expected), (0, 0));
    assert_eq!(v.lowest_wavenumbers.len(), 3);
    assert!(
        v.lowest_wavenumbers[0] > 1000.0,
        "{:?}",
        v.lowest_wavenumbers
    );
    let unverified = run(&job(WATER, "optimize", "{}", "")).expect("plain");
    assert!(unverified.opt.as_ref().expect("opt").verification.is_none());
    assert_ne!(
        water.run.id, unverified.run.id,
        "verification is part of the identity"
    );

    let ammonia = run(&job(PLANAR_AMMONIA, "optimize", r#"{"verify":true}"#, "")).expect("nh3");
    let block = ammonia.opt.as_ref().expect("opt");
    assert!(
        block.converged,
        "the forces converge at the saddle: that is the point"
    );
    let v = block.verification.as_ref().expect("verification");
    assert_eq!((v.imaginary, v.expected), (1, 0), "{v:?}");
    assert!(
        v.lowest_wavenumbers[0] < -500.0,
        "{:?}",
        v.lowest_wavenumbers
    );
    assert_eq!(ammonia.status, Status::Warn);
    let warning = ammonia
        .warnings
        .iter()
        .find(|w| w.code == "OPT_CHARACTER")
        .expect("the character warning");
    assert!(
        warning.message.contains("1 imaginary mode"),
        "{}",
        warning.message
    );
    assert!(warning.message.contains("minimum"), "{}", warning.message);
}

/// A saddle search verifies against one imaginary mode, and passes.
#[test]
fn a_saddle_search_verifies_against_one_imaginary_mode() {
    let h3 = run(&job(H3, "saddle", r#"{"verify":true}"#, r#","mult":2"#)).expect("h3");
    assert_eq!(h3.status, Status::Ok, "{:?}", h3.warnings);
    let v = h3
        .opt
        .as_ref()
        .expect("opt")
        .verification
        .as_ref()
        .expect("verification");
    assert_eq!((v.imaginary, v.expected), (1, 1), "{v:?}");
    assert!(v.lowest_wavenumbers[0] < 0.0);
}

/// Verification belongs to a search; on a single point it is refused.
#[test]
fn verification_on_a_single_point_is_refused() {
    let err = run(&job(WATER, "energy", r#"{"verify":true}"#, "")).expect_err("refused");
    assert_eq!(err.code(), "INVALID_INPUT");
}
