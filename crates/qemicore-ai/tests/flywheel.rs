//! The local-first flywheel on a store built here: tiny jobs run into a
//! temporary campaign file and the store beside it, read back, deduplicated
//! by run id, retrained into a versioned weights file that is the same
//! bytes twice and names the store on its card.

use std::path::{Path, PathBuf};

use qemicore_ai::flywheel::{self, Provider};
use qemicore_ai::pair_density::{self, PairDensityGuess};
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::Status;
use qemicore_workflow::container::sqlite::Campaign;
use qemicore_workflow::store::{SqliteStore, execute_cached};
use serde_json::json;

fn spec(geom: &str, method: &str, basis: &str, charge: i32) -> JobSpec {
    let value = json!({
        "mol": {"geom": geom, "charge": charge},
        "method": {"method": method, "basis": basis},
        "engine": {"stability": {"mode": "off"}},
    });
    JobSpec::from_json(&value.to_string()).expect("spec")
}

const WATER: &str = "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587";
const WATER_BENT: &str = "O 0 0 0\nH 0 0.79 0.55\nH 0 -0.77 0.60";

/// The campaign's jobs, in submission order: what each is for is in the
/// comment beside it.
fn jobs() -> Vec<JobSpec> {
    vec![
        spec(WATER, "RHF", "STO-3G", 0),                    // a record
        spec(WATER_BENT, "RHF", "STO-3G", 0),               // a record
        spec("H 0 0 0\nH 0 0 0.74", "RHF", "6-31G", 0),     // a record
        spec("Li 0 0 0\nH 0 0 1.60", "RHF", "STO-3G", 0),   // a record
        spec(WATER, "MP2", "STO-3G", 0), // a record (another run, the same reference)
        spec(WATER, "RHF", "STO-3G", 0), // the first job again: deduplicated
        spec("He 0 0 0\nH 0 0 0.77", "RHF", "STO-3G", 1), // a cation: skipped
        spec("H 0 0 0\nH 0 0 0.74", "RHF", "def2-TZVP", 0), // no model for the basis: skipped
    ]
}

fn build(path: &Path, order: &[usize]) {
    let _ = std::fs::remove_file(path);
    let ctx = Ctx::new();
    let all = jobs();
    let mut campaign = Campaign::open(path).expect("campaign");
    for &i in order {
        let id = campaign.add(&all[i]).expect("add");
        let result = qemicore_workflow::execute(&ctx, &all[i]).expect("run");
        assert_ne!(result.status, Status::Fail, "{:?}", result.error);
        campaign.finish(id, &result).expect("finish");
    }
    drop(campaign);
    // A run only the store holds (`run --store`); the store keeps its
    // resolved specification, so it is read like a campaign job.
    let mut store = SqliteStore::open(path).expect("store");
    execute_cached(
        &ctx,
        &spec("H 0 0 0\nH 0 0 0.80", "RHF", "STO-3G", 0),
        Some(&mut store),
    )
    .expect("cached");
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("qemicore-ai-flywheel");
    std::fs::create_dir_all(&dir).expect("dir");
    dir.join(name)
}

#[test]
fn a_tiny_store_retrains_into_the_same_bytes_and_the_card_names_it() {
    let ctx = Ctx::new();
    let forward = scratch("forward.qdb");
    build(&forward, &[0, 1, 2, 3, 4, 5, 6, 7]);

    let (text, model, scan) =
        flywheel::train_from_store(&ctx, &forward, flywheel::DEFAULT_VERSION).expect("train");
    // Nine rows: eight campaign jobs (one a repeat) and one store row.
    assert_eq!(scan.runs, 8, "{:?}", scan.skipped);
    assert_eq!(scan.duplicates, 1);
    assert_eq!(scan.records.len(), 6, "{:?}", scan.skipped);
    assert_eq!(scan.skipped.len(), 2, "{:?}", scan.skipped);
    assert!(
        !scan
            .skipped
            .iter()
            .any(|s| s.reason.contains("no specification")),
        "the store row keeps its specification: {:?}",
        scan.skipped
    );
    assert!(scan.skipped.iter().any(|s| s.reason.contains("neutral")));
    assert!(scan.skipped.iter().any(|s| s.reason.contains("no model")));
    // Records are in run-id order and carry the run id.
    let ids: Vec<&str> = scan.records.iter().map(|r| r.id.as_str()).collect();
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    assert_eq!(ids, sorted);
    assert_eq!(scan.providers.len(), Provider::ALL.len());
    assert_eq!(scan.providers[0].examples, 6);
    assert!(
        scan.providers[1..]
            .iter()
            .all(|p| p.examples == 0 && !p.note.is_empty())
    );

    // The model: engine records plus the store's, the provenance on the card.
    let provenance = model.provenance.as_ref().expect("provenance");
    assert_eq!(provenance.store_hash, scan.store_hash);
    assert_eq!((provenance.runs, provenance.used), (8, 6));
    let local = PairDensityGuess::from_json(&ctx, &text).expect("load");
    let card = local.card();
    assert!(
        card.training_data.contains(&scan.store_hash),
        "{}",
        card.training_data
    );
    assert!(card.training_data.contains("6 of the 8 finished runs"));
    assert_eq!(card.model_id, pair_density::model_id("v3-local"));
    assert_eq!(local.model().version, "v3-local");

    // Bitwise reproducible: again from the same file, and from a store with
    // the same jobs submitted in another order.
    let (again, _, _) =
        flywheel::train_from_store(&ctx, &forward, flywheel::DEFAULT_VERSION).expect("again");
    assert!(
        again == text,
        "retraining the same store changed the weights"
    );
    let backward = scratch("backward.qdb");
    build(&backward, &[7, 6, 5, 4, 3, 2, 1, 0]);
    let (reordered, _, scan_b) =
        flywheel::train_from_store(&ctx, &backward, flywheel::DEFAULT_VERSION).expect("b");
    assert_eq!(scan_b.store_hash, scan.store_hash);
    assert!(
        reordered == text,
        "the submission order changed the weights"
    );

    // The facade's local registry serves it by name; versions this build
    // ships are refused.
    assert!(flywheel::check_version("v2").is_err());
    assert!(flywheel::check_version("v1").is_err());
    assert!(flywheel::check_version("Mine").is_err());
    assert!(flywheel::train_from_store(&ctx, &scratch("absent.qdb"), "v3").is_err());
    let _ = std::fs::remove_file(&forward);
    let _ = std::fs::remove_file(&backward);
}
