//! Complete-basis-set extrapolation, end to end.
//!
//! The formula itself is validated where it lives, in
//! `qemicore_basis::auto::ladder`, against data constructed to obey the model
//! exactly — an `X⁻³` sequence must extrapolate to its own limit with no
//! residual, which is an identity rather than a fit. These tests cover what that
//! cannot: that the workflow runs the right rungs, combines them the right way,
//! and reports an error term that means what it says.
//!
//! # What the basis term is, and is not
//!
//! It is the first entry in the error budget that describes a *physical*
//! approximation rather than a convergence threshold. It is also, deliberately,
//! not a bound. Two rungs give one extrapolation and nothing to check it
//! against, so the residual reported is the whole extrapolation correction —
//! knowingly an overestimate, because a budget that understates the one term it
//! can estimate would be worse than having no term. Three rungs give two
//! independent extrapolations, and their disagreement is *measured*.
//!
//! That difference is the substance of `three_rungs_tighten_the_estimate`
//! below, and the reason a third rung is worth its cost.

use qemicore::workflow;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, Status};

fn job(geom: &str, method: &str, basis: &str) -> CalcResult {
    let json = format!(
        r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},
             "task":{{"prop":"energy"}},
             "method":{{"method":"{method}","basis":"{basis}"}}}}"#,
        geom = serde_json::to_string(geom).expect("geometry"),
    );
    let spec = JobSpec::from_json(&json).expect("job document");
    workflow::execute(&Ctx::new(), &spec).expect("execute")
}

const H2: &str = "2\nH2\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n";
const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 -0.757 0.587\nH 0.0 0.757 0.587\n";

fn basis_term(result: &CalcResult) -> &qemicore_common::schema::error_term::ErrorTerm {
    result
        .unc
        .terms
        .iter()
        .find(|t| t.kind == TermKind::Basis)
        .expect("an extrapolated result must carry a basis-incompleteness term")
}

/// **The extrapolation is the Helgaker formula on the rungs that were run.**
///
/// Checked against the two single-point calculations it is built from, so this
/// is arithmetic over numbers the suite validates elsewhere — water/cc-pVDZ MP2
/// is anchored against pyscf in `golden_mp2.rs` — rather than a value taken on
/// trust from this same code.
///
/// Water rather than H2 precisely for that anchoring, and `#[ignore]`d for the
/// cost it implies: cc-pVTZ water is 58 basis functions against a dense `n⁴`
/// array, which is a minute unoptimized and a second optimized. It runs in the
/// `golden` workflow, which builds release.
#[test]
#[ignore = "cc-pVTZ water; run in release via the golden workflow"]
fn the_ladder_extrapolates_the_rungs_it_ran() {
    let dz = job(WATER, "MP2", "cc-pVDZ");
    let tz = job(WATER, "MP2", "cc-pVTZ");
    let cbs = job(WATER, "MP2", "cc-pV[DT]Z");

    let (e2, e3) = (
        dz.energy.correlation.expect("DZ correlation"),
        tz.energy.correlation.expect("TZ correlation"),
    );
    // E_inf = (Y^3 E_Y - X^3 E_X) / (Y^3 - X^3), X = 2, Y = 3.
    let want = (27.0f64.mul_add(e3, -(8.0 * e2))) / 19.0;
    let got = cbs.energy.correlation.expect("CBS correlation");
    assert!(
        (got - want).abs() < 1e-12,
        "extrapolated correlation {got:.12}, Helgaker over the two rungs {want:.12}"
    );

    // The reference is the largest rung, not an extrapolation of its own.
    assert!(
        (cbs.energy.scf - tz.energy.scf).abs() < 1e-12,
        "the reference should be the cc-pVTZ value {:.12}, got {:.12}",
        tz.energy.scf,
        cbs.energy.scf
    );
    // ...and the limit lies beyond the largest rung, because correlation
    // energy keeps growing in magnitude with basis size.
    assert!(
        got < e3,
        "the limit {got:.9} must be below the TZ value {e3:.9}"
    );
}

/// **A third rung tightens the estimate by an order of magnitude.**
///
/// With two rungs the residual is the whole extrapolation correction — an
/// admitted overestimate, because nothing checks the single extrapolation. With
/// three there are two independent extrapolations and their disagreement is a
/// measurement. This is the entire argument for the extra calculation, so it is
/// asserted rather than described.
#[test]
fn three_rungs_tighten_the_estimate() {
    let two = job(H2, "MP2", "cc-pV[DT]Z");
    let three = job(H2, "MP2", "cc-pV[DTQ]Z");

    let (loose, tight) = (basis_term(&two), basis_term(&three));
    let (loose, tight) = (loose.plus.max(loose.minus), tight.plus.max(tight.minus));
    assert!(
        tight < loose / 5.0,
        "three rungs gave {tight:.3e} against two rungs' {loose:.3e}; the third \
         rung is supposed to replace an assumed residual with a measured one"
    );

    // And the extrapolated values agree far better than the loose estimate
    // suggests, which is what makes it an overestimate rather than a wrong one.
    let gap = (three.energy.total - two.energy.total).abs();
    assert!(
        gap < loose,
        "the two ladders differ by {gap:.3e}, which the two-rung residual \
         {loose:.3e} was supposed to cover"
    );
}

/// The budget gains a basis term and keeps everything it already had.
///
/// A budget that dropped the convergence residue when a basis term arrived
/// would be reporting a different uncertainty, not a better one.
#[test]
fn the_budget_accumulates_rather_than_replaces() {
    let plain = job(H2, "MP2", "cc-pVDZ");
    let cbs = job(H2, "MP2", "cc-pV[DT]Z");

    let kinds = |r: &CalcResult| {
        let mut k: Vec<TermKind> = r.unc.terms.iter().map(|t| t.kind).collect();
        k.sort_by_key(|k| format!("{k:?}"));
        k
    };
    assert_eq!(kinds(&plain), vec![TermKind::Method, TermKind::Numeric]);
    assert_eq!(
        kinds(&cbs),
        vec![TermKind::Basis, TermKind::Method, TermKind::Numeric],
        "the basis term must be added to the existing ones, not replace them"
    );

    // The term says where it came from, and does not overstate its own standing.
    let term = basis_term(&cbs);
    assert_eq!(
        term.basis,
        ConfidenceBasis::Heuristic,
        "an extrapolation is not a bound"
    );
    let source = term
        .source
        .as_deref()
        .expect("a basis term states its origin");
    assert!(source.contains("Helgaker"), "{source}");
    assert!(
        source.contains("2 correlation-consistent rungs"),
        "{source}"
    );
}

/// A Hartree–Fock ladder extrapolates the reference and reports no correlation.
#[test]
fn a_reference_only_ladder_reports_no_correlation() {
    let cbs = job(H2, "RHF", "cc-pV[DT]Z");
    assert_eq!(cbs.status, Status::Ok);
    assert!(
        cbs.energy.correlation.is_none(),
        "Hartree-Fock has no correlation energy to report"
    );
    assert!(
        (cbs.energy.total - cbs.energy.scf).abs() < 1e-15,
        "with no correlation the total is the reference"
    );
    assert!(
        basis_term(&cbs).plus > 0.0,
        "the reference is still incomplete"
    );
}

/// Combinations that have no meaning are refused rather than approximated.
#[test]
fn meaningless_extrapolations_are_refused() {
    // A density functional has no separable correlation energy for the X^-3
    // form to act on, and converges with basis size differently anyway.
    let json = format!(
        r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},
             "task":{{"prop":"energy"}},
             "method":{{"method":"RHF","functional":"B3LYP","basis":"cc-pV[DT]Z"}}}}"#,
        geom = serde_json::to_string(H2).expect("geometry"),
    );
    let spec = JobSpec::from_json(&json).expect("job");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    let error = result.error.expect("refused");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("density functional"), "{error}");

    // A gradient would need the whole ladder at every displacement.
    let json = format!(
        r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},
             "task":{{"prop":"gradient"}},
             "method":{{"method":"RHF","basis":"cc-pV[DT]Z"}}}}"#,
        geom = serde_json::to_string(H2).expect("geometry"),
    );
    let spec = JobSpec::from_json(&json).expect("job");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    let error = result.error.expect("refused");
    assert_eq!(error.code(), "UNSUPPORTED");
    assert!(error.to_string().contains("extrapolated energy"), "{error}");
}

/// A ladder naming a basis set this build does not vendor fails before any
/// calculation runs, not after the first two.
#[test]
fn a_missing_rung_fails_before_the_first_calculation() {
    let json = format!(
        r#"{{"mol":{{"charge":0,"mult":1,"geom":{geom}}},
             "task":{{"prop":"energy"}},
             "method":{{"method":"RHF","basis":"cc-pV[D5]Z"}}}}"#,
        geom = serde_json::to_string(H2).expect("geometry"),
    );
    let spec = JobSpec::from_json(&json).expect("job");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    let error = result.error.expect("refused");
    assert_eq!(error.code(), "UNSUPPORTED");
}
