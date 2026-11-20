//! Cluster–continuum species of a pKa through the job layer
//! (`answer.computed[i].explicit_shell`): explicit waters placed around the
//! solute (`qemicore_opt::cluster_continuum::placement`), every species
//! optimised, its frequencies computed and its single point run in the
//! continuum, and the cycles of `qemicore_opt::cluster_continuum::cycle`
//! giving the species' solvation free energy. Water and its clusters are
//! computed once per job and level. A block of defaults spelled out is the
//! empty block; what does not belong is refused by name at the plan and at
//! the run alike. F⁻ and HF in STO-3G with one explicit water; the two-water
//! run is `#[ignore]`d and prints its timing.

#![allow(clippy::float_cmp, reason = "tests compare engine output to the bit")]

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use serde_json::{Value, json};

const HF: &str = "F 0 0 0\nH 0 0 0.92";
const FLUORIDE: &str = "F 0 0 0";

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job document")
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "every call site builds the value inline"
)]
fn pka(acid_shell: Option<Value>, base_shell: Option<Value>, extra: Value) -> Value {
    let method = json!({"method": "RHF", "basis": "STO-3G"});
    let mut acid = json!({"label": "HF", "role": "acid", "mol": {"geom": HF}, "method": method});
    let mut base = json!({"label": "F-", "role": "base",
        "mol": {"geom": FLUORIDE, "charge": -1}, "method": method});
    if let Some(shell) = acid_shell {
        acid["explicit_shell"] = shell;
    }
    if let Some(shell) = base_shell {
        base["explicit_shell"] = shell;
    }
    let mut answer = json!({"computed": [acid, base],
        "solvation_model": {"solvent": "cpcm", "dielectric": 78.39, "cavity": {"frequency": 2}},
        "proton_reference": "tissandier1998"});
    for (k, v) in extra.as_object().expect("object") {
        answer[k] = v.clone();
    }
    json!({"mol": {"geom": ""}, "task": {"prop": "pka"}, "answer": answer})
}

fn run(job: &JobSpec) -> CalcResult {
    let result = workflow::execute(&Ctx::new(), job).expect("the job runs");
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_ne!(result.status, Status::Fail);
    result
}

fn canonical_id(document: &Value) -> String {
    workflow::settings::canonical_spec(&spec(document))
        .expect("canonical")
        .content_hash()
        .expect("a hash")
        .short()
}

fn refusal(document: &Value) -> String {
    let job = spec(document);
    let ran = match workflow::execute(&Ctx::new(), &job) {
        Err(error) => error,
        Ok(result) => result.error.expect("refused"),
    };
    let planned = workflow::plan(&job, u64::MAX).expect_err("the plan refuses it too");
    assert_eq!(ran.to_string(), planned.to_string());
    ran.to_string()
}

fn check_shells(result: &CalcResult, waters: u32) {
    let answer = result.answer.as_ref().expect("answer");
    let mut water_runs = Vec::new();
    for species in &answer.species {
        let record = species.computed.as_ref().expect("computed");
        let shell = record.cluster_continuum.as_ref().expect("cluster block");
        assert_eq!(shell.steps.len(), waters as usize + 1);
        assert_eq!(shell.steps[0].n, 0);
        // n = 0 is the continuum alone: the solute's own single point, up to
        // the rounding of the cycle's standard-state bookkeeping.
        let solute = &shell.runs[0];
        assert!((shell.steps[0].reported - solute.solvation_free_energy).abs() < 1e-12);
        // One water: the two cycles are one formula.
        let cluster = shell.steps[1].cluster.expect("the cluster cycle at n = 1");
        assert!((cluster - shell.steps[1].monomer).abs() < 1e-12);
        for (pair, increment) in shell.steps.windows(2).zip(&shell.increments) {
            assert_eq!(
                increment.to_bits(),
                (pair[1].reported - pair[0].reported).to_bits()
            );
        }
        assert_eq!(record.solvation_free_energy, Some(shell.estimate));
        let water = shell.runs.iter().find(|r| r.label == "W").expect("water");
        water_runs.push(water.runs.clone());
        println!(
            "{}: dG*_solv by n = {:?} (kcal/mol), estimate {:.2} (+{:?}/-{:?} Eh), warnings {:?}",
            species.label,
            shell
                .steps
                .iter()
                .map(|s| format!("{:.2}", s.reported * 627.509_474))
                .collect::<Vec<_>>(),
            shell.estimate * 627.509_474,
            shell.estimate_plus,
            shell.estimate_minus,
            shell.warnings
        );
    }
    // Water is computed once per job and level, and shared.
    assert!(water_runs.windows(2).all(|w| w[0] == w[1]));
    println!("pKa {:.2}", answer.answer.value);
}

/// **One explicit water on acid and base**: each species' record carries
/// the cycles' estimate as its solvation free energy, its `n = 0` point is
/// its own continuum single point, the two cycles agree at `n = 1`, and the
/// water is computed once.
#[test]
fn one_explicit_water_drives_the_cycles_and_shares_the_water() {
    let shell = json!({"max_waters": 1});
    let started = std::time::Instant::now();
    let result = run(&spec(&pka(Some(shell.clone()), Some(shell), json!({}))));
    println!(
        "one-water pKa job: {:.1} s",
        started.elapsed().as_secs_f64()
    );
    check_shells(&result, 1);
}

/// **Two explicit waters** on fluoride, with the water-cluster cycle: heavier
/// (a seven-atom cluster's continuum Hessian), so ignored by default.
#[test]
#[ignore = "two explicit waters: a continuum Hessian of seven atoms, about a minute in debug"]
fn two_explicit_waters_on_fluoride() {
    // The monomer cycle: a bare water dimer in a minimal basis may stop on
    // a saddle and be dropped, which the cluster cycle cannot do without.
    let shell = json!({"max_waters": 2, "cycle": "monomer"});
    let started = std::time::Instant::now();
    let result = run(&spec(&pka(
        Some(json!({"max_waters": 1})),
        Some(shell),
        json!({}),
    )));
    println!(
        "two-water pKa job: {:.1} s",
        started.elapsed().as_secs_f64()
    );
    let answer = result.answer.as_ref().expect("answer");
    let base = answer
        .species
        .iter()
        .find(|s| s.label == "F-")
        .and_then(|s| s.computed.as_ref())
        .and_then(|c| c.cluster_continuum.as_ref())
        .expect("fluoride's shell");
    assert_eq!(base.steps.len(), 3);
    println!("F- steps {:?}", base.steps);
}

/// **Identity and refusals**: an empty shell and its defaults spelled out
/// are one job; a shell on an equilibrium, too many waters, an unknown
/// cycle and a climb are refused by name.
#[test]
fn explicit_shell_identity_and_refusals() {
    let empty = canonical_id(&pka(None, Some(json!({})), json!({})));
    assert_eq!(
        canonical_id(&pka(
            None,
            Some(
                json!({"max_waters": 2, "candidates": 1, "seed": 0, "cycle": "midpoint",
                "extrapolation": "last_increment", "ensemble": "lowest",
                "solvent_molarity": 55.34})
            ),
            json!({})
        )),
        empty
    );
    assert_ne!(canonical_id(&pka(None, None, json!({}))), empty);
    for (document, phrase) in [
        (
            pka(None, Some(json!({"max_waters": 5})), json!({})),
            "max_waters",
        ),
        (
            pka(None, Some(json!({"cycle": "dimer"})), json!({})),
            "explicit_shell.cycle",
        ),
        (
            pka(None, Some(json!({})), json!({"climb": true})),
            "answer.climb",
        ),
    ] {
        let text = refusal(&document);
        assert!(text.contains(phrase), "{text}");
    }
    let equilibrium = json!({"mol": {"geom": ""}, "task": {"prop": "equilibrium"}, "answer": {
        "computed": [
            {"label": "A", "coefficient": -1, "mol": {"geom": HF},
             "method": {"method": "RHF", "basis": "STO-3G"}, "explicit_shell": {}},
            {"label": "B", "coefficient": 1, "mol": {"geom": HF},
             "method": {"method": "RHF", "basis": "STO-3G"}}]}});
    assert!(refusal(&equilibrium).contains("explicit_shell"));
}
