//! Unrestricted MP2: an open-shell `method = "MP2"` runs on a UHF reference.
//!
//! The formula's consistency is pinned in the correlation crate (the
//! unrestricted energy on a closed-shell reference is the closed-shell one).
//! Tested here: that the workflow dispatches it, that the numbers sit where
//! perturbation theory puts them against UHF and against full CI, and that
//! the fitted path and the ladder follow.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore_basis::BasisSet;
use qemicore_corr::ao2mo;
use qemicore_ints::MdEngine;
use qemicore_mol::io;
use qemicore_ops::fock::ground_state_in_sector;
use qemicore_ops::jordan_wigner;
use qemicore_scf::driver::{ScfSettings, prepare};

const HYDROXYL: &str = "2\nOH\nO 0.0 0.0 0.0\nH 0.0 0.0 0.97\n";
const LITHIUM: &str = "1\nLi\nLi 0 0 0\n";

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

/// **An open-shell MP2 runs**, on a UHF reference, and the correlation
/// energy is negative with both spin components carrying weight.
#[test]
fn an_open_shell_mp2_runs_on_a_uhf_reference() {
    let uhf = run(HYDROXYL, 0, 2, "UHF", "cc-pVDZ", "");
    let ump2 = run(HYDROXYL, 0, 2, "MP2", "cc-pVDZ", "");
    assert_ne!(ump2.status, Status::Fail, "{:?}", ump2.error);
    assert_eq!(ump2.plan.level, "MP2/cc-pVDZ");
    assert_eq!(
        ump2.energy.scf.to_bits(),
        uhf.energy.total.to_bits(),
        "the reference is the UHF energy"
    );
    let corr = ump2.energy.correlation.expect("correlation");
    eprintln!(
        "OH UMP2/cc-pVDZ: UHF {:.8}  E(2) {corr:.8}",
        uhf.energy.total
    );
    assert!(corr < -0.05 && corr > -0.4, "OH correlation {corr:.4}");
    let block = ump2.correlation.as_ref().expect("correlation block");
    assert!(block.same_spin < 0.0 && block.opposite_spin < 0.0);
    assert!(
        block.opposite_spin.abs() > block.same_spin.abs(),
        "opposite spin dominates"
    );
    assert!((ump2.energy.total - uhf.energy.total - corr).abs() < 1e-12);
    assert!(
        ump2.diag.s_squared.is_some(),
        "an unrestricted reference reports ⟨S²⟩"
    );
}

/// **Against full CI**: lithium in STO-3G, three electrons, one unpaired.
/// UHF lies above full CI, UMP2 recovers part of the gap and does not
/// overshoot it.
#[test]
fn lithium_sits_between_uhf_and_full_ci() {
    let ctx = Ctx::new();
    let mol = io::parse(LITHIUM, io::Format::Xyz, 0, 2).expect("molecule");
    let basis = BasisSet::build("STO-3G", &mol).expect("basis");
    let engine = MdEngine::new();
    // Any orthonormal spatial set spans the same space; the canonical
    // orthogonalizer is one, and needs no SCF.
    let prep = prepare(&ctx, &mol, &basis, &engine, ScfSettings::default(), 2).expect("prepare");
    let eri = prep.eri.as_dense().expect("dense");
    let two_body = ao2mo::full(&ctx, eri, &prep.x).expect("ao2mo");
    let one_body = ao2mo::one_electron(&prep.h_core, &prep.x).expect("h1");
    let h = jordan_wigner::hamiltonian(&one_body, &two_body).expect("hamiltonian");
    let (e0, _) = ground_state_in_sector(&ctx, &h, 3, 1).expect("ground state");
    let fci = e0 + prep.e_nuclear;

    let uhf = run(LITHIUM, 0, 2, "UHF", "STO-3G", "").energy.total;
    let ump2 = run(LITHIUM, 0, 2, "MP2", "STO-3G", "").energy.total;
    eprintln!("Li/STO-3G: UHF {uhf:.8}  UMP2 {ump2:.8}  FCI {fci:.8}");
    assert!(
        fci < ump2 && ump2 < uhf,
        "UHF {uhf:.6} > UMP2 {ump2:.6} > FCI {fci:.6} expected"
    );
    assert!(
        uhf - fci > 1e-4,
        "the fixture correlates: {:.2e}",
        uhf - fci
    );
}

/// The fitted path and the frozen core follow, and a ladder runs a
/// correlated open-shell rung.
#[test]
fn the_fitted_path_and_the_ladder_follow() {
    let exact = run(HYDROXYL, 0, 2, "MP2", "cc-pVDZ", "");
    let fitted = run(
        HYDROXYL,
        0,
        2,
        "MP2",
        "cc-pVDZ",
        r#","engine":{"fock":"df"}"#,
    );
    assert_ne!(fitted.status, Status::Fail);
    let delta =
        (fitted.energy.correlation.expect("c") - exact.energy.correlation.expect("c")).abs();
    assert!(delta > 1e-9 && delta < 2e-4, "|Δcorr| = {delta:.3e}");
    assert!(
        fitted
            .fitting
            .as_ref()
            .and_then(|f| f.correlation.as_ref())
            .is_some()
    );

    let json = format!(
        r#"{{"mol":{{"charge":0,"mult":2,"geom":{geom}}},"task":{{"prop":"energy"}},"method":{{"method":"MP2","basis":"cc-pVDZ","frozen_core":"conventional"}}}}"#,
        geom = serde_json::to_string(HYDROXYL).expect("geometry"),
    );
    let frozen =
        workflow::execute(&Ctx::new(), &JobSpec::from_json(&json).expect("spec")).expect("execute");
    assert_eq!(frozen.correlation.as_ref().expect("block").frozen_core, 1);
    assert!(frozen.energy.correlation.expect("c") > exact.energy.correlation.expect("c"));

    let ladder = run(HYDROXYL, 0, 2, "MP2", "cc-pV[DT]Z", "");
    assert_ne!(ladder.status, Status::Fail, "{:?}", ladder.error);
    assert!(ladder.energy.correlation.is_some());
    assert!(
        ladder.energy.total < exact.energy.total,
        "the extrapolation lies below the double-zeta rung"
    );
}
