//! Frozen natural orbitals: the virtual space truncated by the unrelaxed
//! MP2 density's occupations, with the cost measured exactly.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;

const WATER: &str = "O 0 0 0\\nH 0 0.757 0.587\\nH 0 -0.757 0.587\\n";

fn run(json: &str) -> CalcResult {
    let spec = JobSpec::from_json(json).expect("spec");
    let result = workflow::execute(&Ctx::new(), &spec).expect("execute");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    result
}

fn mp2(basis: &str, extra: &str) -> String {
    format!(
        r#"{{"mol":{{"geom":"{WATER}"}},"method":{{"method":"MP2","basis":"{basis}"{extra}}}}}"#
    )
}

fn truncation_term(result: &CalcResult) -> Option<f64> {
    result
        .unc
        .terms
        .iter()
        .find(|t| matches!(t.kind, TermKind::ActiveSpace))
        .map(|t| {
            assert_eq!(t.basis, ConfidenceBasis::Bound);
            t.plus
        })
}

/// **A vanishing threshold keeps everything and is MP2.** The correction is
/// zero to round-off, the counts say so, and the budget's bound term is the
/// same zero.
#[test]
fn everything_kept_is_mp2() {
    let plain = run(&mp2("6-31G", ""));
    let kept = run(&mp2("6-31G", r#","fno_threshold":1e-12"#));
    let fno = kept
        .correlation
        .as_ref()
        .and_then(|c| c.fno.as_ref())
        .expect("fno block");
    assert_eq!(fno.discarded, 0);
    assert!(fno.kept > 0);
    let plain_corr = plain.energy.correlation.expect("mp2");
    let kept_corr = kept.energy.correlation.expect("mp2");
    assert!(
        (plain_corr - kept_corr).abs() < 1e-10,
        "{plain_corr} vs {kept_corr}"
    );
    assert!(fno.correction.abs() < 1e-10);
    assert!((fno.full_correlation - plain_corr).abs() < 1e-12);
    assert!(truncation_term(&kept).expect("a bound term") < 1e-10);
    assert!(plain.correlation.expect("info").fno.is_none());
    assert_ne!(
        plain.run.id, kept.run.id,
        "the threshold is part of the identity"
    );
}

/// **A real threshold drops virtuals and accounts for it.** Less correlation
/// the larger the threshold, the correction exactly the difference to the
/// full MP2, and the bound term equal to it.
#[test]
fn truncation_loses_correlation_monotonically_and_exactly() {
    let plain = run(&mp2("6-31G", ""));
    let plain_corr = plain.energy.correlation.expect("mp2");
    let mut previous_kept = usize::MAX;
    let mut previous_loss = 0.0;
    for threshold in ["1e-5", "1e-4", "1e-3", "1e-2"] {
        let result = run(&mp2("6-31G", &format!(r#","fno_threshold":{threshold}"#)));
        let info = result.correlation.as_ref().expect("info");
        let fno = info.fno.as_ref().expect("fno block");
        let truncated = result.energy.correlation.expect("mp2");
        assert!(fno.kept <= previous_kept, "{threshold}: kept {}", fno.kept);
        assert!(
            (fno.full_correlation - plain_corr).abs() < 1e-12,
            "{threshold}: the full MP2 is the reference"
        );
        assert!(
            (fno.correction - (plain_corr - truncated)).abs() < 1e-12,
            "{threshold}: the correction is the difference"
        );
        // The truncated space recovers less, so the correction that restores
        // the full value is negative and grows with the threshold.
        assert!(fno.correction <= 1e-12, "{threshold}: {}", fno.correction);
        assert!(
            -fno.correction >= previous_loss - 1e-12,
            "{threshold}: lost {} after {previous_loss}",
            -fno.correction
        );
        assert!(
            (truncation_term(&result).expect("a bound term") - fno.correction.abs()).abs() < 1e-14
        );
        assert!(
            (result.energy.total - (result.energy.scf + truncated)).abs() < 1e-12,
            "the total is the reference plus the truncated correlation"
        );
        eprintln!(
            "water/6-31G fno {threshold}: kept {} of {}, discarded occupation {:.2e}, \
             correction {:.6} Eh",
            fno.kept,
            fno.kept + fno.discarded,
            fno.discarded_occupation,
            fno.correction
        );
        previous_kept = fno.kept;
        previous_loss = -fno.correction;
    }
    let aggressive = run(&mp2("6-31G", r#","fno_threshold":1e-2"#));
    let fno = aggressive
        .correlation
        .as_ref()
        .and_then(|c| c.fno.as_ref())
        .expect("fno");
    assert!(fno.discarded > 0, "1e-2 drops something in 6-31G");
    assert!(fno.correction < 0.0, "the truncated space recovers less");
    let report = qemicore::common::report::markdown::render(&aggressive).expect("report");
    assert!(report.contains("Frozen natural orbitals"), "{report}");
}

/// **The fitted path truncates the same space.** RI-MP2 with the same
/// threshold keeps the same number of virtuals and lands within the fitting
/// error of the dense truncation.
#[test]
fn the_fitted_path_agrees_with_the_dense_one() {
    let dense = run(&mp2("cc-pVDZ", r#","fno_threshold":1e-4"#));
    let fitted = run(&format!(
        r#"{{"mol":{{"geom":"{WATER}"}},"method":{{"method":"MP2","basis":"cc-pVDZ","fno_threshold":1e-4}},"engine":{{"fock":"df"}}}}"#
    ));
    let d = dense
        .correlation
        .as_ref()
        .and_then(|c| c.fno.as_ref())
        .expect("dense fno");
    let f = fitted
        .correlation
        .as_ref()
        .and_then(|c| c.fno.as_ref())
        .expect("fitted fno");
    assert_eq!(d.kept, f.kept, "the same virtuals survive");
    let gap = (dense.energy.correlation.expect("d") - fitted.energy.correlation.expect("f")).abs();
    assert!(
        gap < 5e-4,
        "dense and fitted truncations differ by {gap:.2e}"
    );
    assert!((d.correction - f.correction).abs() < 5e-4);
}

/// **Refused where it does not apply**: without MP2, on an open shell, and
/// outside `(0, 1)`.
#[test]
fn refusals() {
    for (name, json) in [
        (
            "without MP2",
            format!(r#"{{"mol":{{"geom":"{WATER}"}},"method":{{"method":"RHF","basis":"6-31G","fno_threshold":1e-4}}}}"#),
        ),
        (
            "open shell",
            r#"{"mol":{"geom":"O 0 0 0\nH 0 0 0.97\n","mult":2},"method":{"method":"MP2","basis":"6-31G","fno_threshold":1e-4}}"#.to_string(),
        ),
        (
            "outside (0, 1)",
            mp2("6-31G", r#","fno_threshold":2.0"#),
        ),
    ] {
        let spec = JobSpec::from_json(&json).expect("spec");
        let error = workflow::execute(&Ctx::new(), &spec).expect_err(name);
        assert_eq!(error.code(), "INVALID_INPUT", "{name}: {error}");
        assert!(error.to_string().contains("fno_threshold"), "{name}: {error}");
    }
}
