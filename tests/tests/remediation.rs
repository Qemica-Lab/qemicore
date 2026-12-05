//! Every remediation closes: applying the patch a
//! refusal or a warning offers to the job that triggered it yields success or
//! a different code, never the same code again. This file applies every patch
//! the engine emits for a table of triggering jobs and holds it to that.

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::remediation::{Action, Remediation, apply};
use qemicore::common::schema::result::Status;
use qemicore::workflow;

const H2: &str = "H 0 0 0\\nH 0 0 0.74\\n";
const WATER: &str = "O 0 0 0\\nH 0 0.757 0.587\\nH 0 -0.757 0.587\\n";

/// Run a job and report the code it ended in, if any, and its remediations —
/// from the result when there is one, from the refusal when there is not.
fn outcome(ctx: &Ctx, json: &str) -> (Option<String>, Vec<Remediation>, Vec<String>) {
    let spec = JobSpec::from_json(json).expect("spec");
    match workflow::execute(ctx, &spec) {
        Err(error) => (
            Some(error.code().to_string()),
            workflow::remediation::for_error(&error, &spec),
            Vec::new(),
        ),
        Ok(result) => (
            result.error.as_ref().map(|e| e.code().to_string()),
            result.remediation.clone(),
            result.warnings.iter().map(|w| w.code.clone()).collect(),
        ),
    }
}

fn patched(json: &str, remediation: &Remediation) -> Option<String> {
    let Action::Patch { patch } = &remediation.action else {
        return None;
    };
    let mut document: serde_json::Value = serde_json::from_str(json).expect("json");
    apply(&mut document, patch).expect("the patch applies");
    Some(document.to_string())
}

/// **Every refusal's remediation closes.** For each triggering job: the
/// expected code, at least one remediation keyed to it, and every patch
/// applied leads to success or to a different code.
#[test]
fn every_refusal_remediation_closes() {
    let ctx = Ctx::new();
    let cases: &[(&str, String, &str)] = &[
        (
            "a pinned level with a target",
            format!(r#"{{"mol":{{"geom":"{H2}"}},"task":{{"target":"25 kcal/mol"}},"method":{{"method":"RHF","basis":"cc-pVDZ"}}}}"#),
            "INVALID_INPUT",
        ),
        (
            "a budget without a target",
            format!(r#"{{"mol":{{"geom":"{H2}"}},"task":{{"budget":"60 s"}}}}"#),
            "INVALID_INPUT",
        ),
        (
            "an unreadable target",
            format!(r#"{{"mol":{{"geom":"{H2}"}},"task":{{"target":"fast"}}}}"#),
            "INVALID_INPUT",
        ),
        (
            "an unreadable budget",
            format!(r#"{{"mol":{{"geom":"{H2}"}},"task":{{"target":"25 kcal/mol","budget":"soon"}}}}"#),
            "INVALID_INPUT",
        ),
        (
            "a target no level meets",
            format!(r#"{{"mol":{{"geom":"{H2}"}},"task":{{"target":"1 kcal/mol"}}}}"#),
            "TARGET_UNREACHABLE",
        ),
        (
            "a target the budget excludes",
            format!(r#"{{"mol":{{"geom":"{H2}"}},"task":{{"target":"25 kcal/mol","budget":"0.0001 s"}}}}"#),
            "TARGET_UNREACHABLE",
        ),
        (
            "a restricted open shell",
            r#"{"mol":{"geom":"H 0 0 0\n","charge":0,"mult":2},"method":{"method":"RHF","basis":"STO-3G"}}"#.to_string(),
            "INVALID_INPUT",
        ),
        (
            "an unsupported property",
            format!(r#"{{"mol":{{"geom":"{H2}"}},"task":{{"prop":"colour"}}}}"#),
            "UNSUPPORTED",
        ),
        (
            // A mean-field dipole is on every energy job; task.prop =
            // "dipole" is the finite-field dipole of a correlated level.
            "a dipole request at a mean-field level",
            format!(r#"{{"mol":{{"geom":"{H2}"}},"task":{{"prop":"dipole"}}}}"#),
            "UNSUPPORTED",
        ),
        (
            "an unknown functional",
            format!(r#"{{"mol":{{"geom":"{H2}"}},"method":{{"method":"RHF","functional":"XYZ"}}}}"#),
            "UNSUPPORTED",
        ),
        (
            // C-PCM, COSMO and SMD in any tabulated solvent run; a name the
            // Minnesota table does not know is refused by name.
            "an unknown solvent",
            format!(r#"{{"mol":{{"geom":"{H2}"}},"method":{{"solvent":"smd","smd_solvent":"unobtainium"}}}}"#),
            "UNSUPPORTED",
        ),
        (
            // An MP2 gradient now runs numerically; an elastic band on that
            // surface is refused as a cost, and the energy closes it.
            "an MP2 elastic band",
            format!(r#"{{"mol":{{"geom":"{H2}"}},"task":{{"prop":"neb"}},"method":{{"method":"MP2","basis":"cc-pVDZ"}}}}"#),
            "UNSUPPORTED",
        ),
        (
            "a fitted MP2 energy without an RI set",
            format!(r#"{{"mol":{{"geom":"{H2}"}},"method":{{"method":"MP2","basis":"6-31G*"}},"engine":{{"fock":"df"}}}}"#),
            "UNSUPPORTED",
        ),
        (
            "a gradient of an extrapolated energy",
            format!(r#"{{"mol":{{"geom":"{H2}"}},"task":{{"prop":"gradient"}},"method":{{"basis":"cc-pV[DT]Z"}}}}"#),
            "UNSUPPORTED",
        ),
        (
            "a resource estimate under a memory-only code",
            format!(r#"{{"mol":{{"geom":"{H2}"}},"method":{{"method":"RHF","basis":"STO-3G"}},"task":{{"prop":"resource","precision":0.001}},"resource":{{"qec_scheme":"bb_144_12_12"}}}}"#),
            "UNSUPPORTED",
        ),
    ];
    assert_closes(&ctx, cases);
}

/// **So does every refusal that names an environment model.** A malformed
/// solvent or embedding block has no number to compute a fix from, so the
/// patch it offers takes the environment out; an unsupported combination
/// offers that and, where one exists, the change that keeps the environment.
#[test]
fn every_environment_refusal_remediation_closes() {
    let ctx = Ctx::new();
    let cases: &[(&str, String, &str)] = &[
        (
            "a solvent model without its dielectric constant",
            format!(r#"{{"mol":{{"geom":"{H2}"}},"method":{{"solvent":"cpcm"}}}}"#),
            "INVALID_INPUT",
        ),
        (
            "a solvent named where the model belongs",
            format!(
                r#"{{"mol":{{"geom":"{H2}"}},"method":{{"solvent":"water","dielectric":78.39}}}}"#
            ),
            "INVALID_INPUT",
        ),
        (
            // Hartree-Fock and Kohn-Sham gradients in a continuum run; a
            // polarizability, which differentiates no environment term, is
            // the boundary.
            "a polarizability in implicit solvent",
            format!(
                r#"{{"mol":{{"geom":"{H2}"}},"task":{{"prop":"polarizability"}},"method":{{"solvent":"cpcm","dielectric":78.39}}}}"#
            ),
            "UNSUPPORTED",
        ),
        (
            "a stability analysis in implicit solvent",
            format!(
                r#"{{"mol":{{"geom":"{H2}"}},"method":{{"solvent":"cosmo","dielectric":78.39}},"engine":{{"stability":{{"mode":"check"}}}}}}"#
            ),
            "UNSUPPORTED",
        ),
        (
            "a solvent and external charges together",
            format!(
                r#"{{"mol":{{"geom":"{H2}"}},"method":{{"solvent":"cpcm","dielectric":78.39}},"embedding":{{"unit":"bohr","charges":[{{"position":[0,0,9],"charge":0.5}}]}}}}"#
            ),
            "UNSUPPORTED",
        ),
        (
            "an embedding with no unit it knows",
            format!(
                r#"{{"mol":{{"geom":"{H2}"}},"embedding":{{"unit":"nm","charges":[{{"position":[0,0,9],"charge":0.5}}]}}}}"#
            ),
            "INVALID_INPUT",
        ),
    ];
    assert_closes(&ctx, cases);
}

/// For each triggering job: the expected code, at least one remediation keyed
/// to it, and every patch applied leads to success or to a different code.
fn assert_closes(ctx: &Ctx, cases: &[(&str, String, &str)]) {
    for (name, json, expected) in cases {
        let (code, remediations, _) = outcome(ctx, json);
        assert_eq!(code.as_deref(), Some(*expected), "{name}: code");
        assert!(!remediations.is_empty(), "{name}: no remediation offered");
        let mut patches = 0;
        for remediation in &remediations {
            assert_eq!(remediation.trigger, *expected, "{name}: trigger");
            assert!(!remediation.effect.is_empty(), "{name}: effect");
            let Some(after) = patched(json, remediation) else {
                continue;
            };
            patches += 1;
            let (code_after, _, _) = outcome(ctx, &after);
            assert_ne!(
                code_after.as_deref(),
                Some(*expected),
                "{name}: the remediation {:?} leads back to {expected}: {after}",
                remediation.action
            );
            if remediation.closes == "success" {
                assert_eq!(
                    code_after, None,
                    "{name}: {:?} promised success and gave {code_after:?}: {after}",
                    remediation.action
                );
            }
        }
        assert!(patches > 0, "{name}: no patch among the remediations");
    }
}

/// **A missed target and a memory ceiling close too.** These arise only from
/// a run: the warning the contract raises when a run's own terms push the top
/// of the ladder past the target, and the refusal a dense array meets under a
/// ceiling the fitted tensor fits. For H2, a closed shell, the top is the
/// coupled-cluster composite, and the remedy that pins it pins the whole job
/// the rung writes: its focal-point correction, frozen core and fit.
#[test]
fn a_missed_target_and_a_memory_ceiling_close_too() {
    use qemicore::common::schema::error_term::TermKind;
    use qemicore::workflow::contract::{COMPOSITE, JobClass, Row, SpinClass, effective_error_in};
    let ctx = Ctx::new();
    let top = &COMPOSITE;
    let pinned = format!(
        r#"{{"mol":{{"geom":"{H2}"}},"method":{{"method":"CCSD(T)","basis":"cc-pVDZ","focal_point":{{"basis":"cc-pV[TQ]Z"}},"frozen_core":"conventional"}},"engine":{{"fock":"df"}}}}"#
    );
    let spec = JobSpec::from_json(&pinned).expect("spec");
    let result = workflow::execute(&ctx, &spec).expect("execute");
    // The composite was measured fitted: its factorisation terms are inside
    // its interval and are not a run's own.
    let own: f64 = result
        .unc
        .terms
        .iter()
        .filter(|t| {
            !matches!(
                t.kind,
                TermKind::Method | TermKind::Basis | TermKind::Factorization
            )
        })
        .map(|t| t.minus.max(t.plus))
        .sum();
    // The claim the contract selects on is the job's class's: H2 is a
    // singlet of the first row.
    let class = JobClass {
        spin: Some(SpinClass::ClosedShell),
        row: Some(Row::FirstRow),
    };
    let target = effective_error_in(top, class) + 0.5 * own;
    let missed = format!(r#"{{"mol":{{"geom":"{H2}"}},"task":{{"target":"{target:.12} Ha"}}}}"#);
    let (code, remediations, warnings) = outcome(&ctx, &missed);
    assert_eq!(code, None);
    assert!(
        warnings.iter().any(|w| w == "TARGET_MISSED"),
        "{warnings:?}"
    );
    let missed_remediations: Vec<_> = remediations
        .iter()
        .filter(|r| r.trigger == "TARGET_MISSED")
        .collect();
    assert!(!missed_remediations.is_empty());
    for remediation in missed_remediations {
        let after = patched(&missed, remediation).expect("a patch");
        let (code_after, _, warnings_after) = outcome(&ctx, &after);
        assert_eq!(code_after, None, "{after}");
        assert!(
            !warnings_after.iter().any(|w| w == "TARGET_MISSED"),
            "{:?} leads back to TARGET_MISSED: {after}",
            remediation.action
        );
    }

    // Water in cc-pVTZ: the dense build's packed array is 11.7 MB and its
    // plan 16.0 MB; the fitted build plans 7.3 MB.
    let tight = Ctx::new().with_memory_limit(10 << 20);
    let dense = format!(
        r#"{{"mol":{{"geom":"{WATER}"}},"method":{{"basis":"cc-pVTZ"}},"engine":{{"fock":"dense"}}}}"#
    );
    let (code, remediations, _) = outcome(&tight, &dense);
    assert_eq!(code.as_deref(), Some("MEM_EXCEEDED"));
    let fitted = remediations
        .iter()
        .find(|r| {
            matches!(&r.action, Action::Patch { patch } if patch.iter().any(|op| op.value.as_ref().is_some_and(|v| v == "df")))
        })
        .expect("density fitting is offered");
    let after = patched(&dense, fitted).expect("a patch");
    let (code_after, _, _) = outcome(&tight, &after);
    assert_eq!(
        code_after, None,
        "the fitted build fits under the ceiling: {after}"
    );
}

/// The result carries the remediation as data, and the report renders it.
#[test]
fn the_result_and_the_report_carry_the_remediation() {
    let json = format!(r#"{{"mol":{{"geom":"{H2}"}},"task":{{"target":"1 kcal/mol"}}}}"#);
    let spec = JobSpec::from_json(&json).expect("spec");
    let error = workflow::execute(&Ctx::new(), &spec).expect_err("refused");
    let remediation = workflow::remediation::for_error(&error, &spec);
    let mut failed = qemicore::common::schema::result::CalcResult::failed(
        workflow::run_info(&Ctx::new(), "unknown", 0.0),
        String::new(),
        error,
    );
    failed.remediation = remediation;
    assert_eq!(failed.status, Status::Fail);
    let value = serde_json::to_value(&failed).expect("json");
    let first = &value["remediation"][0];
    assert_eq!(first["trigger"], "TARGET_UNREACHABLE");
    assert_eq!(first["action"]["kind"], "patch");
    assert_eq!(first["action"]["patch"][0]["path"], "/task/target");
    assert!(
        value["remediation"]
            .as_array()
            .expect("array")
            .iter()
            .any(|r| r["action"]["kind"] == "alternative"),
        "the higher level is named as an alternative"
    );
    let report = qemicore::common::report::markdown::render(&failed).expect("report");
    assert!(report.contains("## Remediation"), "{report}");
    assert!(report.contains("/task/target"), "{report}");
}
