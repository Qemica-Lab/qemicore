//! Density-fitted Fock builds, end to end: `engine.fock = "df"`.
//!
//! The kernel-level claim — that the fitted contractions equal the dense
//! builders on the fitted Hamiltonian — lives in `qemicore-ints`. What is
//! tested here is the layer above: that a fitted SCF lands where the exact one
//! does to the accuracy the auxiliary basis promises, on every SCF flavour;
//! that the fit is *reported* and *budgeted* rather than silent; that it is
//! part of the job's identity; and that the settings refuse what they cannot
//! honour.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n";
const METHANE: &str = "5\nmethane\nC 0.0 0.0 0.0\nH 0.629 0.629 0.629\nH -0.629 -0.629 0.629\n\
                       H -0.629 0.629 -0.629\nH 0.629 -0.629 -0.629\n";
const HYDROXYL: &str = "2\nOH\nO 0.0 0.0 0.0\nH 0.0 0.0 0.97\n";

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

fn try_run(
    geom: &str,
    method: &str,
    basis: &str,
    engine: &str,
) -> qemicore::common::Result<CalcResult> {
    let json = format!(
        r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},
             "task":{{"prop":"energy"}},
             "method":{{"method":"{method}","basis":"{basis}"}}{engine}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    let spec = JobSpec::from_json(&json).expect("job document");
    workflow::execute(&Ctx::new(), &spec)
}

const DF: &str = r#","engine":{"fock":"df"}"#;

/// **A fitted RHF lands on the exact one to the auxiliary basis's accuracy,
/// and is a genuinely different number.**
///
/// The lower bound matters as much as the upper: a fit that reproduced the
/// dense energy to the bit would mean the fitted path was never taken.
#[test]
fn a_fitted_rhf_matches_the_dense_one_to_the_fitting_accuracy() {
    for (name, geom, basis, atoms) in [
        ("water/cc-pVDZ", WATER, "cc-pVDZ", 3.0),
        ("methane/cc-pVDZ", METHANE, "cc-pVDZ", 5.0),
    ] {
        let dense = run(geom, 0, 1, "RHF", basis, "");
        let fitted = run(geom, 0, 1, "RHF", basis, DF);
        assert_eq!(fitted.status, Status::Ok, "{name}");
        let delta = (fitted.energy.total - dense.energy.total).abs();
        eprintln!(
            "{name}: dense {:.10}  fitted {:.10}  |Δ| {delta:.3e}",
            dense.energy.total, fitted.energy.total
        );
        assert!(
            delta > 1e-9,
            "{name}: the fitted energy is the dense one; was the fit used?"
        );
        assert!(
            delta < 1e-4 * atoms,
            "{name}: fitted energy off by {delta:.3e} Ha, beyond what a JKFIT set promises"
        );
        // The budget says what happened, and that its term is a heuristic.
        let term = fitted
            .unc
            .terms
            .iter()
            .find(|t| t.kind == TermKind::Factorization)
            .unwrap_or_else(|| panic!("{name}: no factorization term in the budget"));
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
        assert!(
            term.plus >= delta,
            "{name}: the budgeted {:.1e} does not cover the measured {delta:.1e}",
            term.plus
        );
        assert!(
            dense
                .unc
                .terms
                .iter()
                .all(|t| t.kind != TermKind::Factorization)
        );
    }
}

/// The open-shell drivers take the same fitted path.
#[test]
fn a_fitted_open_shell_scf_matches_the_dense_one() {
    for method in ["UHF", "ROHF"] {
        let dense = run(HYDROXYL, 0, 2, method, "cc-pVDZ", "");
        let fitted = run(HYDROXYL, 0, 2, method, "cc-pVDZ", DF);
        // The ROHF solution of the OH radical is unstable towards UHF, which
        // both runs report as a warning; what must not differ is *what* they
        // warn about.
        assert_ne!(fitted.status, Status::Fail, "{method}");
        let codes = |r: &CalcResult| {
            r.warnings
                .iter()
                .map(|w| w.code.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            codes(&fitted),
            codes(&dense),
            "{method}: the fit changed the warnings"
        );
        let delta = (fitted.energy.total - dense.energy.total).abs();
        eprintln!(
            "OH {method}/cc-pVDZ: dense {:.10}  fitted {:.10}  |Δ| {delta:.3e}",
            dense.energy.total, fitted.energy.total
        );
        assert!(delta > 1e-9 && delta < 2e-4, "{method}: |Δ| = {delta:.3e}");
        assert!(
            fitted
                .unc
                .terms
                .iter()
                .any(|t| t.kind == TermKind::Factorization)
        );
    }
}

/// The fit is reported: which auxiliary set, how much of it survived the
/// metric, and what it saved.
#[test]
fn the_fit_is_reported_on_the_result() {
    let fitted = run(WATER, 0, 1, "RHF", "cc-pVDZ", DF);
    let info = fitted.fitting.as_ref().expect("fitting info");
    assert_eq!(info.auxiliary, "def2-universal-JKFIT");
    assert!(info.retained > 0 && info.retained <= info.offered);
    assert!(info.compression > 1.0, "compression {}", info.compression);
    assert!(info.error_estimate > 0.0);
    let dense = run(WATER, 0, 1, "RHF", "cc-pVDZ", "");
    assert!(dense.fitting.is_none());

    // And it reaches the human-readable report.
    let report = qemicore::common::report::markdown::render(&fitted).expect("report");
    assert!(
        report.contains("def2-universal-JKFIT"),
        "report does not mention the fit:\n{report}"
    );
}

/// **Fitted and exact are two Hamiltonians, so two run ids** — and a spelling
/// of the auxiliary set is not.
#[test]
fn the_fock_build_is_part_of_the_identity_and_the_spelling_is_not() {
    let dense = run(WATER, 0, 1, "RHF", "STO-3G", "");
    let explicit_dense = run(
        WATER,
        0,
        1,
        "RHF",
        "STO-3G",
        r#","engine":{"fock":"dense"}"#,
    );
    let fitted = run(WATER, 0, 1, "RHF", "STO-3G", DF);
    let spelled = run(
        WATER,
        0,
        1,
        "RHF",
        "STO-3G",
        r#","engine":{"fock":"df","auxiliary":"jkfit"}"#,
    );
    let named = run(
        WATER,
        0,
        1,
        "RHF",
        "STO-3G",
        r#","engine":{"fock":"df","auxiliary":"def2-universal-JKFIT"}"#,
    );
    assert_eq!(dense.run.id, explicit_dense.run.id, "dense is the default");
    assert_ne!(
        dense.run.id, fitted.run.id,
        "fitting is a different calculation"
    );
    assert_eq!(
        fitted.run.id, spelled.run.id,
        "the default auxiliary, spelled"
    );
    assert_eq!(fitted.run.id, named.run.id, "the default auxiliary, named");
    assert_eq!(
        fitted.energy.total.to_bits(),
        spelled.energy.total.to_bits()
    );
}

/// The same fitted job twice is the same number to the bit.
#[test]
fn a_fitted_scf_is_reproducible() {
    let a = run(METHANE, 0, 1, "RHF", "cc-pVDZ", DF);
    let b = run(METHANE, 0, 1, "RHF", "cc-pVDZ", DF);
    assert_eq!(a.energy.total.to_bits(), b.energy.total.to_bits());
}

/// **A fitted job's correlation energy is fitted too — RI-MP2 over the RI set
/// matched to the orbital basis** — and lands on the exact one to the fitting
/// accuracy, component by component.
#[test]
fn a_fitted_job_runs_ri_mp2_over_the_matched_auxiliary() {
    for (name, geom, atoms) in [("water", WATER, 3.0), ("methane", METHANE, 5.0)] {
        let dense = run(geom, 0, 1, "MP2", "cc-pVDZ", "");
        let fitted = run(geom, 0, 1, "MP2", "cc-pVDZ", DF);
        assert_eq!(fitted.status, Status::Ok, "{name}");
        let (dc, fc) = (
            dense.energy.correlation.expect("dense correlation"),
            fitted.energy.correlation.expect("fitted correlation"),
        );
        let delta_total = (fitted.energy.total - dense.energy.total).abs();
        let delta_corr = (fc - dc).abs();
        eprintln!(
            "{name} MP2/cc-pVDZ: dense {:.10} (corr {dc:.8})  fitted {:.10} (corr {fc:.8})  \
             |Δtotal| {delta_total:.3e}  |Δcorr| {delta_corr:.3e}",
            dense.energy.total, fitted.energy.total
        );
        assert!(
            delta_corr > 1e-9,
            "{name}: the correlation energy is the exact one; was RI used?"
        );
        assert!(
            delta_corr < 1e-4 * atoms,
            "{name}: RI-MP2 off by {delta_corr:.3e} Ha"
        );
        assert!(
            delta_total < 2e-4 * atoms,
            "{name}: total off by {delta_total:.3e} Ha"
        );

        // The correlation fit is reported beside the Fock-build fit, and each
        // contributes its own heuristic term.
        let info = fitted.fitting.as_ref().expect("fitting info");
        let corr = info.correlation.as_ref().expect("correlation fit reported");
        assert_eq!(corr.auxiliary, "cc-pVDZ-RIFIT");
        assert!(corr.retained > 0 && corr.retained <= corr.offered);
        assert!(
            corr.error_estimate >= delta_corr,
            "{name}: budgeted {:.1e} < measured",
            corr.error_estimate
        );
        let factorization = fitted
            .unc
            .terms
            .iter()
            .filter(|t| t.kind == TermKind::Factorization)
            .count();
        assert_eq!(factorization, 2, "{name}: one term per fit");
        let report = qemicore::common::report::markdown::render(&fitted).expect("report");
        assert!(report.contains("cc-pVDZ-RIFIT"), "{report}");
    }
}

/// A basis-set ladder under a fitted job: every rung fitted over its own
/// matched RI set, and the extrapolated answer still within the fit of the
/// exact ladder.
#[test]
fn a_fitted_ladder_fits_each_rung_over_its_own_auxiliary() {
    let dense = run(WATER, 0, 1, "MP2", "cc-pV[DT]Z", "");
    let fitted = run(WATER, 0, 1, "MP2", "cc-pV[DT]Z", DF);
    assert_eq!(fitted.status, Status::Ok);
    let delta = (fitted.energy.total - dense.energy.total).abs();
    eprintln!(
        "water MP2/cc-pV[DT]Z: dense {:.10}  fitted {:.10}  |Δ| {delta:.3e}",
        dense.energy.total, fitted.energy.total
    );
    assert!(delta > 1e-9 && delta < 1e-3, "|Δ| = {delta:.3e}");
    // The largest rung's set is what the identity records.
    let corr = fitted
        .fitting
        .as_ref()
        .and_then(|f| f.correlation.as_ref())
        .expect("fit");
    assert_eq!(corr.auxiliary, "cc-pVTZ-RIFIT");
}

/// **The correlation auxiliary is part of the identity only where it applies.**
/// Naming the matched set changes nothing, and a fitted RHF job carries none.
#[test]
fn the_correlation_auxiliary_enters_the_identity_only_where_it_applies() {
    let fitted = run(WATER, 0, 1, "MP2", "cc-pVDZ", DF);
    let named = run(
        WATER,
        0,
        1,
        "MP2",
        "cc-pVDZ",
        r#","engine":{"fock":"df","auxiliary_correlation":"ccpvdz-ri"}"#,
    );
    assert_eq!(fitted.run.id, named.run.id, "the matched set, named");
    assert_eq!(fitted.energy.total.to_bits(), named.energy.total.to_bits());
    let scf_only = run(WATER, 0, 1, "RHF", "cc-pVDZ", DF);
    assert!(
        scf_only
            .fitting
            .as_ref()
            .is_some_and(|f| f.correlation.is_none())
    );
    assert!(scf_only.energy.correlation.is_none());
}

/// **What the settings refuse.** An auxiliary without a fit to use it, an
/// unknown auxiliary, an auxiliary that is not the kind of fitting set the
/// slot needs, a correlation auxiliary with no fitted correlation energy to
/// use it — each named by field, none silently accepted.
#[test]
fn the_settings_refuse_what_they_cannot_honour() {
    let cases = [
        (
            "RHF",
            r#","engine":{"auxiliary":"jkfit"}"#,
            "engine.auxiliary",
        ),
        (
            "RHF",
            r#","engine":{"fock":"df","auxiliary":"no-such-set"}"#,
            "engine.auxiliary",
        ),
        (
            "RHF",
            r#","engine":{"fock":"df","auxiliary":"cc-pVDZ-RIFIT"}"#,
            "engine.auxiliary",
        ),
        ("RHF", r#","engine":{"fock":"magic"}"#, "engine.fock"),
        (
            "MP2",
            r#","engine":{"auxiliary_correlation":"cc-pVDZ-RIFIT"}"#,
            "engine.auxiliary_correlation",
        ),
        (
            "RHF",
            r#","engine":{"fock":"df","auxiliary_correlation":"cc-pVDZ-RIFIT"}"#,
            "engine.auxiliary_correlation",
        ),
        (
            "MP2",
            r#","engine":{"fock":"df","auxiliary_correlation":"jkfit"}"#,
            "engine.auxiliary_correlation",
        ),
        (
            "MP2",
            r#","engine":{"fock":"df","auxiliary_correlation":"no-such-set"}"#,
            "engine.auxiliary_correlation",
        ),
    ];
    for (method, engine, field) in cases {
        match try_run(WATER, method, "cc-pVDZ", engine) {
            Err(qemicore::common::QError::InvalidInput { field: f, .. }) => {
                assert_eq!(f, field, "{engine}");
            }
            other => panic!("{method} {engine}: expected InvalidInput on {field}, got {other:?}"),
        }
    }

    // A basis with no vendored RI set cannot have a fitted correlation energy,
    // and the refusal names the basis and the ways out rather than borrowing
    // a set fitted for a different one.
    match try_run(WATER, "MP2", "6-31G", DF) {
        Err(qemicore::common::QError::Unsupported { what, hint }) => {
            assert!(what.contains("6-31G"), "{what}");
            assert!(
                hint.as_deref()
                    .is_some_and(|h| h.contains("auxiliary_correlation")),
                "{hint:?}"
            );
        }
        other => panic!("expected Unsupported for 6-31G, got {other:?}"),
    }
}

/// **The default follows the size of the job.** Below the threshold an
/// absent `engine.fock` is the dense array, so every golden value stays
/// bit-for-bit; above it the job is fitted, with the default auxiliary
/// written into the identity — unless a correlated job's basis has no
/// matched RI set, where a default must not refuse and stays dense. The
/// planner answers without an integral.
#[test]
fn the_default_fock_build_follows_the_size_of_the_job() {
    const NAPHTHALENE: &str = "18\nnaphthalene\nC 0.000 0.712 0.000\nC 0.000 -0.712 0.000\nC 1.225 1.400 0.000\nC 1.225 -1.400 0.000\nC -1.225 1.400 0.000\nC -1.225 -1.400 0.000\nC 2.430 0.700 0.000\nC 2.430 -0.700 0.000\nC -2.430 0.700 0.000\nC -2.430 -0.700 0.000\nH 1.230 2.485 0.000\nH 1.230 -2.485 0.000\nH -1.230 2.485 0.000\nH -1.230 -2.485 0.000\nH 3.370 1.240 0.000\nH 3.370 -1.240 0.000\nH -3.370 1.240 0.000\nH -3.370 -1.240 0.000\n";
    let plan = |geom: &str, method: &str, basis: &str| {
        let json = format!(
            r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},"task":{{"prop":"energy"}},"method":{{"method":"{method}","basis":"{basis}"}}}}"#,
            geom = serde_json::to_string(geom).expect("geometry"),
        );
        workflow::plan(&JobSpec::from_json(&json).expect("spec"), 4 << 30).expect("plan")
    };
    let small = plan(WATER, "RHF", "cc-pVQZ");
    assert!(small.basis.functions <= qemicore::workflow::settings::FITTED_ABOVE);
    assert_eq!(small.memory.fock, "dense");
    assert_eq!(small.spec.engine.fock.as_deref(), Some("dense"));

    let large = plan(NAPHTHALENE, "RHF", "cc-pVDZ");
    assert!(large.basis.functions > qemicore::workflow::settings::FITTED_ABOVE);
    assert_eq!(large.memory.fock, "df");
    assert_eq!(large.spec.engine.fock.as_deref(), Some("df"));
    assert_eq!(
        large.spec.engine.auxiliary.as_deref(),
        Some("def2-universal-JKFIT")
    );
    assert!(large.memory.fits && !large.memory.dense_fits);

    let correlated = plan(NAPHTHALENE, "MP2", "cc-pVDZ");
    assert_eq!(correlated.memory.fock, "df");
    assert_eq!(
        correlated.spec.engine.auxiliary_correlation.as_deref(),
        Some("cc-pVDZ-RIFIT")
    );

    // 6-31G* naphthalene is past the threshold with no RI set to match:
    // a correlated default stays dense rather than refusing.
    let unmatched = plan(NAPHTHALENE, "MP2", "6-31G*");
    assert!(unmatched.basis.functions > qemicore::workflow::settings::FITTED_ABOVE);
    assert_eq!(unmatched.memory.fock, "dense");
    assert!(unmatched.spec.engine.auxiliary_correlation.is_none());
    let unmatched_scf = plan(NAPHTHALENE, "RHF", "6-31G*");
    assert_eq!(unmatched_scf.memory.fock, "df", "the SCF alone is fitted");
}
