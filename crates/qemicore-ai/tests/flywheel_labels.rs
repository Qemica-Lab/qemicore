//! The flywheel's two other providers on stores built here: Hubbard prepare
//! documents and laddered jobs run into a temporary file, scanned for their
//! labels, retrained into weights that are the same bytes whatever order the
//! store was filled in, and accepted by their site's never-worse boundary on
//! an in-distribution case.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use qemicore_ai::flywheel::{self, Provider, Retraining};
use qemicore_ai::overlap::{self, LearnedOverlap};
use qemicore_ai::planner::LearnedPlanner;
use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::record::Outcome;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::Status;
use qemicore_stateprep::overlap::estimator::OverlapEstimator;
use qemicore_stateprep::overlap::{Options, Trial};
use qemicore_workflow::container::sqlite::Campaign;
use qemicore_workflow::planner::WorkflowPlanner;
use qemicore_workflow::store::SqliteStore;
use serde_json::{Value, json};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("qemicore-ai-flywheel-labels");
    std::fs::create_dir_all(&dir).expect("dir");
    let path = dir.join(name);
    let _ = std::fs::remove_file(&path);
    path
}

/// Run `jobs[order]` into a campaign at `path`.
fn campaign(path: &Path, jobs: &[JobSpec], order: &[usize]) {
    let ctx = Ctx::new();
    let mut campaign = Campaign::open(path).expect("campaign");
    for &i in order {
        let id = campaign.add(&jobs[i]).expect("add");
        let result = qemicore_workflow::execute(&ctx, &jobs[i]).expect("run");
        assert_ne!(result.status, Status::Fail, "{:?}", result.error);
        campaign.finish(id, &result).expect("finish");
    }
}

fn job(value: &Value) -> JobSpec {
    JobSpec::from_json(&value.to_string()).expect("spec")
}

fn trained(training: &Retraining, provider: Provider) -> &flywheel::Trained {
    training
        .trained
        .iter()
        .find(|t| t.provider == provider)
        .unwrap_or_else(|| panic!("{provider:?} not retrained: {:?}", training.skipped))
}

/// A half-filled open Hubbard chain of `n` sites as an FCIDUMP, `t = 1`.
fn hubbard_dump(n: usize, u: f64) -> String {
    let mut text = format!(" &FCI NORB={n},NELEC={n},MS2=0,\n  ISYM=1,\n &END\n");
    for p in 1..=n {
        let _ = writeln!(text, " {u:.6} {p} {p} {p} {p}");
    }
    for p in 2..=n {
        let _ = writeln!(text, " -1.0 {p} {} 0 0", p - 1);
    }
    text.push_str(" 0.0 0 0 0 0\n");
    text
}

/// A prepare document of a Néel trial (or the two-determinant state
/// `terms`) on the chain of `n` sites at `u`, as the store records it.
fn prepare(ctx: &Ctx, n: usize, u: f64, terms: Option<Value>) -> Value {
    let neel = overlap::neel(n).expect("neel");
    let bits: String = (0..2 * n)
        .map(|j| {
            if neel.determinants()[0] >> j & 1 == 1 {
                '1'
            } else {
                '0'
            }
        })
        .collect();
    let terms = terms.unwrap_or_else(|| json!([{"bits": bits, "coefficient": 1.0}]));
    let request = json!({
        "schema": qemicore_workflow::quantum::REQUEST_SCHEMA,
        "task": {
            "verb": "prepare",
            "hamiltonian": {"format": "fcidump", "text": hubbard_dump(n, u)},
            "state": {"kind": "determinants", "terms": terms},
            "overlap": {},
        },
    });
    let parsed = qemicore_workflow::quantum::parse(&request.to_string()).expect("request");
    let response = qemicore_workflow::quantum::execute(ctx, &parsed).expect("prepare");
    let document = serde_json::to_value(&response).expect("json");
    assert_eq!(document["status"], "ok", "{document}");
    document
}

#[test]
fn stored_prepare_documents_retrain_the_overlap_estimate() {
    let ctx = Ctx::new();
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let mut documents = vec![
        prepare(&ctx, 4, 2.5, None),
        prepare(&ctx, 4, 3.5, None),
        prepare(&ctx, 4, 4.5, None),
        // Two determinants: outside what the estimator is trained on.
        prepare(
            &ctx,
            4,
            2.5,
            Some(json!([
                {"bits": "10011001", "coefficient": half},
                {"bits": "01100110", "coefficient": half},
            ])),
        ),
    ];
    let descriptors = &documents[0]["data"]["state"]["overlap"]["descriptors"];
    assert_eq!(
        descriptors["one_body_levels"].as_array().map(Vec::len),
        Some(4)
    );
    assert!(documents[3]["data"]["state"]["overlap"]["descriptors"].is_null());
    let record = |path: &Path, documents: &[Value]| {
        let store = SqliteStore::open(path).expect("store");
        for document in documents {
            qemicore_workflow::quantum::store::record(&store, document).expect("record");
        }
    };
    let forward = scratch("overlap-forward.qdb");
    record(&forward, &documents);
    let training = flywheel::train(&ctx, &forward, &[Provider::Overlap], None).expect("train");
    let scan = &training.scan;
    assert_eq!(scan.documents, 4);
    let entry = scan.provider(Provider::Overlap).expect("scanned");
    assert_eq!((entry.candidates, entry.examples), (4, 3), "{entry:?}");
    assert!(entry.skipped[0].reason.contains("2 determinants"));
    // The target is −ln p₀ of the stored exact overlap, as stored.
    let first = &documents[0]["data"]["state"]["overlap"]["exact"]["overlap"]["value"];
    let stored = scan
        .overlap
        .iter()
        .find(|e| e.id == documents[0]["content_hash"].as_str().unwrap())
        .expect("example");
    assert_eq!(
        stored.target.to_bits(),
        (-first.as_f64().unwrap().ln()).to_bits()
    );

    let done = trained(&training, Provider::Overlap);
    let estimator = LearnedOverlap::from_json(&ctx, &done.text).expect("load");
    assert_eq!(estimator.identity().version, "v1-local");
    assert!(estimator.card().training_data.contains(&scan.store_hash));
    assert!(estimator.card().out_of_distribution.contains("no probes"));

    documents.reverse();
    let backward = scratch("overlap-backward.qdb");
    record(&backward, &documents);
    let again = flywheel::train(&ctx, &backward, &[Provider::Overlap], None).expect("again");
    assert!(
        trained(&again, Provider::Overlap).text == done.text,
        "the submission order changed the weights"
    );

    let system = overlap::hubbard(6, 2.5, false);
    let trial = overlap::neel(6).expect("neel");
    let options = Options {
        exact: false,
        ..Options::default()
    };
    let out = estimator
        .recorded(&ctx, &system, &Trial::Determinants(&trial), &options)
        .expect("recorded");
    assert_eq!(
        out.record().outcome,
        Outcome::Accepted,
        "{:?}",
        out.record()
    );
    assert!(out.value().estimate.is_some());
    let _ = std::fs::remove_file(&forward);
    let _ = std::fs::remove_file(&backward);
}

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const H2: &str = "H 0 0 0\nH 0 0 0.74";
const H4: &str = "H 0 0 0\nH 0 0 0.75\nH 0 0 1.80\nH 0 0 2.55";

fn pinned(geom: &str, method: &str, basis: &str) -> JobSpec {
    job(&json!({
        "mol": {"geom": geom},
        "method": {"method": method, "basis": basis},
        "engine": {"stability": {"mode": "off"}},
    }))
}

#[test]
fn laddered_jobs_retrain_the_planner() {
    let ctx = Ctx::new();
    let jobs = vec![
        pinned(H4, "RHF", "6-31G"),
        pinned(H2, "RHF", "6-31G"),
        pinned(H4, "MP2", "cc-pV[DT]Z"),
        pinned(H2, "MP2", "cc-pV[DT]Z"),
        // Its own hydride: a species, never a reaction.
        pinned(WATER, "RHF", "6-31G"),
    ];
    let forward = scratch("planner-forward.qdb");
    campaign(&forward, &jobs, &[0, 1, 2, 3, 4]);
    let training = flywheel::train(&ctx, &forward, &[Provider::Planner], None).expect("train");
    let scan = &training.scan;
    let entry = scan.provider(Provider::Planner).expect("scanned");
    assert_eq!(entry.candidates, 5, "{entry:?}");
    assert_eq!(entry.used, 4);
    let examples = &scan.planner["RHF/6-31G"];
    assert_eq!(examples.len(), 1, "{:?}", scan.planner);
    assert_eq!(examples[0].id, "H4 -> 2 H2");
    assert_eq!(examples[0].features, vec![2.0, 0.0, 0.0]);
    // |ΔE(rung) − ΔE(reference)| of H4 -> 2 H2 from the stored totals.
    let campaign = Campaign::open(&forward).expect("open");
    let mut energies = Vec::new();
    for done in campaign
        .with_status(qemicore_workflow::container::sqlite::JobStatus::Done)
        .expect("done")
    {
        energies.push(
            campaign
                .result(done.id)
                .expect("r")
                .expect("result")
                .energy
                .total,
        );
    }
    drop(campaign);
    let residual = ((2.0 * energies[1] - energies[0]) - (2.0 * energies[3] - energies[2])).abs();
    assert_eq!(examples[0].target.to_bits(), residual.to_bits());

    let done = trained(&training, Provider::Planner);
    let planner = LearnedPlanner::from_json(&ctx, &done.text).expect("load");
    assert_eq!(planner.identity().version, "v1-local");
    assert!(planner.card().training_data.contains(&scan.store_hash));
    let rung = planner
        .model()
        .rungs
        .iter()
        .find(|r| r.level == "RHF/6-31G")
        .expect("rung");
    assert!(rung.examples.iter().any(|e| e.id == "H4 -> 2 H2"));

    let backward = scratch("planner-backward.qdb");
    campaign_reversed(&backward, &jobs);
    let again = flywheel::train(&ctx, &backward, &[Provider::Planner], None).expect("again");
    assert!(
        trained(&again, Provider::Planner).text == done.text,
        "the submission order changed the weights"
    );

    let n2 = job(&json!({
        "mol": {"geom": "N 0.0 0.0 0.0\nN 0.0 0.0 1.0977", "charge": 0, "mult": 1},
        "task": {"target": "20 kcal/mol"},
    }));
    let out = planner.recorded(&ctx, &n2).expect("recorded");
    assert_eq!(
        out.record().outcome,
        Outcome::Accepted,
        "{:?}",
        out.record()
    );
    let _ = std::fs::remove_file(&forward);
    let _ = std::fs::remove_file(&backward);
}

fn campaign_reversed(path: &Path, jobs: &[JobSpec]) {
    let order: Vec<usize> = (0..jobs.len()).rev().collect();
    campaign(path, jobs, &order);
}

#[test]
fn a_store_with_nothing_new_skips_every_provider_by_name() {
    let ctx = Ctx::new();
    let path = scratch("empty.qdb");
    campaign(&path, &[pinned(H2, "RHF", "6-31G")], &[0]);
    let training =
        flywheel::train(&ctx, &path, &[Provider::Overlap, Provider::Planner], None).expect("train");
    assert!(training.trained.is_empty());
    let skipped: Vec<Provider> = training.skipped.iter().map(|(p, _)| *p).collect();
    assert_eq!(skipped, vec![Provider::Overlap, Provider::Planner]);
    assert!(flywheel::train(&ctx, &path, &[Provider::Planner], Some("v1")).is_err());
    let _ = std::fs::remove_file(&path);
}
