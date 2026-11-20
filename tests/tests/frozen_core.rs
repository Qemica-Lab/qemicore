//! `method.frozen_core`, end to end.
//!
//! The crate-level option existed and was tested (`golden_mp2.rs`); what is
//! tested here is the setting: that it reaches both MP2 paths, that the count
//! that ran is on the result, that it is part of the identity in the way the
//! rules require, and that it is refused where nothing would use it.

use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";
const AMMONIA: &str =
    "4\nammonia\nN 0.0 0.0 0.0\nH 0.0 -0.94 -0.38\nH 0.81 0.47 -0.38\nH -0.81 0.47 -0.38\n";

fn job(geom: &str, method: &str, basis: &str, extra: &str, engine: &str) -> String {
    format!(
        r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},
             "task":{{"prop":"energy"}},
             "method":{{"method":"{method}","basis":"{basis}"{extra}}}{engine}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    )
}

fn run(geom: &str, method: &str, basis: &str, extra: &str, engine: &str) -> CalcResult {
    let spec = JobSpec::from_json(&job(geom, method, basis, extra, engine)).expect("job document");
    workflow::execute(&Ctx::new(), &spec).expect("execute")
}

fn try_run(
    geom: &str,
    method: &str,
    basis: &str,
    extra: &str,
) -> qemicore::common::Result<CalcResult> {
    let spec = JobSpec::from_json(&job(geom, method, basis, extra, "")).expect("job document");
    workflow::execute(&Ctx::new(), &spec)
}

/// **The conventional core is counted per atom and reported**, the frozen
/// correlation energy lies above the all-electron one by millihartree, and the
/// all-electron job still reports what it froze: nothing.
#[test]
fn the_conventional_core_is_counted_reported_and_frozen() {
    let all = run(WATER, "MP2", "cc-pVDZ", "", "");
    let frozen = run(
        WATER,
        "MP2",
        "cc-pVDZ",
        r#","frozen_core":"conventional""#,
        "",
    );
    assert_eq!(frozen.status, Status::Ok);
    let (a, f) = (
        all.correlation.as_ref().expect("all-electron block"),
        frozen.correlation.as_ref().expect("frozen block"),
    );
    assert_eq!(a.frozen_core, 0);
    assert_eq!(f.frozen_core, 1, "water freezes oxygen's 1s");
    let (ea, ef) = (
        all.energy.correlation.expect("corr"),
        frozen.energy.correlation.expect("corr"),
    );
    assert!(
        ef > ea,
        "frozen {ef:.9} must lie above all-electron {ea:.9}"
    );
    assert!(
        ef - ea > 1e-3 && ef - ea < 1e-1,
        "1s correlation is millihartree: {:.3e}",
        ef - ea
    );
    assert!(f.same_spin < 0.0 && f.opposite_spin < 0.0 && f.smallest_denominator > 0.0);

    // Ammonia: nitrogen's 1s, and the hydrogens nothing.
    let ammonia = run(
        AMMONIA,
        "MP2",
        "cc-pVDZ",
        r#","frozen_core":"conventional""#,
        "",
    );
    assert_eq!(ammonia.correlation.as_ref().expect("block").frozen_core, 1);

    // The report says so.
    let report = qemicore::common::report::markdown::render(&frozen).expect("report");
    assert!(report.contains("1 frozen core orbital;"), "{report}");
}

/// The setting reaches the fitted path too, and the two paths freeze alike.
#[test]
fn the_fitted_path_freezes_the_same_core() {
    let exact = run(
        WATER,
        "MP2",
        "cc-pVDZ",
        r#","frozen_core":"conventional""#,
        "",
    );
    let fitted = run(
        WATER,
        "MP2",
        "cc-pVDZ",
        r#","frozen_core":"conventional""#,
        r#","engine":{"fock":"df"}"#,
    );
    assert_eq!(fitted.correlation.as_ref().expect("block").frozen_core, 1);
    let delta =
        (fitted.energy.correlation.expect("c") - exact.energy.correlation.expect("c")).abs();
    assert!(delta > 1e-9 && delta < 1e-4, "|Δcorr| = {delta:.3e}");
}

/// **Identity.** The name resolves to the count it means, so `"conventional"`
/// and `1` are one job on water; `"none"` and absence are one job; and the
/// all-electron identity is unchanged by the field existing.
#[test]
fn the_frozen_count_is_the_identity_not_the_spelling() {
    let absent = run(WATER, "MP2", "STO-3G", "", "");
    let none = run(WATER, "MP2", "STO-3G", r#","frozen_core":"none""#, "");
    let zero = run(WATER, "MP2", "STO-3G", r#","frozen_core":0"#, "");
    let conventional = run(
        WATER,
        "MP2",
        "STO-3G",
        r#","frozen_core":"conventional""#,
        "",
    );
    let one = run(WATER, "MP2", "STO-3G", r#","frozen_core":1"#, "");
    assert_eq!(absent.run.id, none.run.id);
    assert_eq!(absent.run.id, zero.run.id);
    assert_eq!(conventional.run.id, one.run.id, "the count is what ran");
    assert_ne!(
        absent.run.id, one.run.id,
        "freezing is a different calculation"
    );
    assert_eq!(
        conventional.energy.total.to_bits(),
        one.energy.total.to_bits()
    );
}

/// **Refusals.** A frozen core on a method with no correlation treatment, an
/// unknown spelling, and more frozen orbitals than there are occupied — each
/// named, none silently accepted.
#[test]
fn the_setting_is_refused_where_nothing_would_use_it() {
    for (method, extra) in [
        ("RHF", r#","frozen_core":"conventional""#),
        ("RHF", r#","frozen_core":0"#),
        ("MP2", r#","frozen_core":"core""#),
    ] {
        match try_run(WATER, method, "STO-3G", extra) {
            Err(QError::InvalidInput { field, .. }) => {
                assert_eq!(field, "method.frozen_core", "{extra}");
            }
            other => panic!("{method} {extra}: expected InvalidInput, got {other:?}"),
        }
    }
    // Water has five occupied orbitals; freezing six is a refusal, whichever
    // layer catches it, not a number.
    match try_run(WATER, "MP2", "STO-3G", r#","frozen_core":6"#) {
        Err(QError::InvalidInput { .. }) => {}
        Ok(result) => assert_eq!(result.status, Status::Fail, "six frozen of five occupied"),
        other => panic!("expected a refusal, got {other:?}"),
    }
}
