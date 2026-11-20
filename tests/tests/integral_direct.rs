//! Integral-direct Fock builds, end to end: `engine.fock = "direct"`.
//!
//! The kernel-level claim — that the digestion equals the dense builders for
//! every density symmetry — lives in `qemicore-ints`. Tested here: that every
//! SCF flavour lands on the dense answer to the screening threshold, that the
//! path is part of the identity, that a correlated method after it still gets
//! its integrals, and that it is bitwise reproducible.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";
const HYDROXYL: &str = "2\nOH\nO 0.0 0.0 0.0\nH 0.0 0.0 0.97\n";
const DIRECT: &str = r#","engine":{"fock":"direct"}"#;

fn run(geom: &str, charge: i32, mult: u32, method: &str, basis: &str, engine: &str) -> CalcResult {
    let json = format!(
        r#"{{"mol":{{"charge":{charge},"mult":{mult},"geom":{geom}}},
             "task":{{"prop":"energy"}},
             "method":{{"method":"{method}","basis":"{basis}"}}{engine}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    let spec = JobSpec::from_json(&json).expect("job document");
    workflow::execute(&Ctx::new(), &spec).expect("execute")
}

/// **Every flavour agrees with the dense path to the screening threshold.**
/// Not bitwise — the summation order differs — but far inside the SCF's own
/// convergence, and the iteration count is the same, so the path was the same.
///
/// STO-3G here, so the check runs in every debug test pass; the same sweep in
/// cc-pVDZ, with `d` functions and coincident-shell images, is
/// [`every_scf_flavour_agrees_with_the_dense_path_in_cc_pvdz`], `#[ignore]`d
/// and run by hand in release with `--ignored`; no workflow selects it.
#[test]
fn every_scf_flavour_agrees_with_the_dense_path() {
    flavours_agree("STO-3G");
}

/// The cc-pVDZ sweep: `d` functions, contracted shells, and a direct build
/// that costs seconds in debug per Fock matrix.
#[test]
#[ignore = "cc-pVDZ direct builds; run by hand in release with --ignored"]
fn every_scf_flavour_agrees_with_the_dense_path_in_cc_pvdz() {
    flavours_agree("cc-pVDZ");
}

fn flavours_agree(basis: &str) {
    for (name, geom, charge, mult, method) in [
        ("water RHF", WATER, 0, 1, "RHF"),
        ("OH UHF", HYDROXYL, 0, 2, "UHF"),
        ("OH ROHF", HYDROXYL, 0, 2, "ROHF"),
    ] {
        let dense = run(geom, charge, mult, method, basis, "");
        let direct = run(geom, charge, mult, method, basis, DIRECT);
        assert_ne!(direct.status, Status::Fail, "{name}");
        let delta = (direct.energy.total - dense.energy.total).abs();
        eprintln!(
            "{name}/cc-pVDZ: dense {:.12}  direct {:.12}  |Δ| {delta:.3e}",
            dense.energy.total, direct.energy.total
        );
        assert!(delta < 1e-9, "{name}: |Δ| = {delta:.3e}");
        assert_eq!(
            direct.diag.iterations, dense.diag.iterations,
            "{name}: the path differed"
        );
        assert!(direct.fitting.is_none(), "{name}: nothing was fitted");
        assert_ne!(
            direct.run.id, dense.run.id,
            "{name}: the representation is part of the identity"
        );
    }
}

/// A correlated method after a direct SCF builds the array it needs, and
/// lands on the all-dense answer.
#[test]
fn a_correlated_method_after_a_direct_scf_still_gets_its_integrals() {
    let dense = run(WATER, 0, 1, "MP2", "6-31G", "");
    let direct = run(WATER, 0, 1, "MP2", "6-31G", DIRECT);
    assert_eq!(direct.status, Status::Ok);
    let delta = (direct.energy.total - dense.energy.total).abs();
    assert!(delta < 1e-9, "|Δ| = {delta:.3e}");
    assert!(direct.energy.correlation.is_some());
}

/// The same direct job twice is the same number to the bit.
#[test]
fn a_direct_scf_is_reproducible() {
    let a = run(WATER, 0, 1, "RHF", "6-31G*", DIRECT);
    let b = run(WATER, 0, 1, "RHF", "6-31G*", DIRECT);
    assert_eq!(a.energy.total.to_bits(), b.energy.total.to_bits());
}
