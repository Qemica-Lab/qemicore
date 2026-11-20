//! The queryable half of the content-hashed store.
//!
//! The store's own motivating sentence is a query — *every result in this campaign
//! with error below 1 kcal/mol* — and until the error terms became columns the
//! only way to answer it was to parse a directory of documents, which is the
//! interface nobody wants. These are the properties that make the
//! flag a real answer rather than a convenience over the same parse.

use std::path::{Path, PathBuf};
use std::process::Command;

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::error_term::{ConfidenceBasis, TermKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::workflow::container::sqlite::Campaign;
use qemicore::workflow::query::{Query, query};
use qemicore::workflow::store::{SqliteStore, execute_cached};

fn spec(basis: &str) -> JobSpec {
    JobSpec::from_json(&format!(
        r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74\n"}},
            "method":{{"method":"RHF","basis":"{basis}"}}}}"#
    ))
    .expect("spec")
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("qemicore-query-test");
    std::fs::create_dir_all(&dir).expect("dir");
    let path = dir.join(name);
    let _ = std::fs::remove_file(&path);
    path
}

/// **The query the store exists for.**
///
/// Two calculations of the same molecule at different bases have different
/// error budgets, and a ceiling on the budget must return the one that meets it
/// and not the one that does not. Filtering on a column the writer derived from
/// the payload is the whole feature; if this needed a document parsed, nothing
/// was gained over the parsing script.
#[test]
fn a_ceiling_on_the_error_returns_only_what_meets_it() {
    let path = scratch("ceiling.qdb");
    let mut store = SqliteStore::open(&path).expect("store");
    // Two levels whose budgets genuinely differ: an SCF energy carries only its
    // convergence residue, while a correlated one carries a method term three
    // orders of magnitude larger. Two basis sets at the same level would not
    // separate here — they compose the same terms.
    execute_cached(&Ctx::new(), &spec("STO-3G"), Some(&mut store)).expect("run");
    let correlated = JobSpec::from_json(
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
            "method":{"method":"MP2","basis":"STO-3G"}}"#,
    )
    .expect("spec");
    execute_cached(&Ctx::new(), &correlated, Some(&mut store)).expect("run");
    drop(store);

    let all = query(&path, &Query::default()).expect("query");
    assert_eq!(all.len(), 2, "both results are in the file");
    // Sorted by the number the query is about, so the tighter one leads.
    assert!(all[0].unc_total < all[1].unc_total);

    let ceiling = 0.5 * (all[0].unc_total + all[1].unc_total);
    let tight = query(
        &path,
        &Query {
            max_uncertainty: Some(ceiling),
            ..Query::default()
        },
    )
    .expect("query");
    assert_eq!(tight.len(), 1, "only the result under the ceiling");
    assert_eq!(tight[0].spec_hash, all[0].spec_hash);
    let _ = std::fs::remove_file(&path);
}

/// **A row carries the budget it was selected on.**
///
/// A bare interval is not actionable: the question that makes the error budget usable at
/// campaign scale is *which approximation dominates this number*, and an answer
/// that forced the caller back to the payload to find out would have moved the
/// parsing script rather than removed it. The terms must also be the result's
/// own, in its own order, because the columns are a cache of the payload and
/// never a second definition of it.
#[test]
fn the_terms_come_back_with_the_row_they_belong_to() {
    let path = scratch("terms.qdb");
    let mut store = SqliteStore::open(&path).expect("store");
    let result = execute_cached(&Ctx::new(), &spec("6-31G"), Some(&mut store)).expect("run");
    drop(store);

    let rows = query(&path, &Query::default()).expect("query");
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].terms, result.unc.terms,
        "the stored terms are the result's terms, in order"
    );
    let (minus, plus) = result.unc.total();
    assert!(
        (rows[0].unc_total - minus.max(plus)).abs() < 1e-15,
        "the indexed total is the worse side of the reported interval"
    );
    assert_eq!(rows[0].run_id, result.run.id);
    assert_eq!(rows[0].level, result.plan.level);
    assert_eq!(rows[0].formula, result.formula);
    assert_eq!(rows[0].origin, "store");
    let _ = std::fs::remove_file(&path);
}

/// Every filter narrows, and a filter that matches nothing returns nothing
/// rather than everything.
///
/// The failure this catches is a `WHERE` clause built without its bound value,
/// which in SQL is not an error — it is a query that quietly answers a
/// different question.
#[test]
fn each_filter_narrows_the_answer() {
    let path = scratch("filters.qdb");
    let mut store = SqliteStore::open(&path).expect("store");
    let result = execute_cached(&Ctx::new(), &spec("STO-3G"), Some(&mut store)).expect("run");
    drop(store);

    let (method, basis) = result.plan.level.rsplit_once('/').expect("a level");
    let matching = [
        Query {
            level: Some(result.plan.level.clone()),
            ..Query::default()
        },
        Query {
            method: Some(method.to_owned()),
            basis: Some(basis.to_owned()),
            ..Query::default()
        },
        Query {
            formula: Some(result.formula.clone()),
            ..Query::default()
        },
        Query {
            status: Some("ok".into()),
            ..Query::default()
        },
        Query {
            confidence: Some(ConfidenceBasis::Heuristic),
            ..Query::default()
        },
    ];
    for request in matching {
        assert_eq!(
            query(&path, &request).expect("query").len(),
            1,
            "{request:?} must match the one result in the file"
        );
    }

    let missing = [
        Query {
            method: Some("CCSD(T)".into()),
            ..Query::default()
        },
        Query {
            formula: Some("C60".into()),
            ..Query::default()
        },
        Query {
            experiment: Some("nothing-was-tagged-this".into()),
            ..Query::default()
        },
        Query {
            max_uncertainty: Some(0.0),
            ..Query::default()
        },
        Query {
            dominant: Some(TermKind::QpePrecision),
            ..Query::default()
        },
    ];
    for request in missing {
        assert!(
            query(&path, &request).expect("query").is_empty(),
            "{request:?} must match nothing"
        );
    }
    let _ = std::fs::remove_file(&path);
}

/// The `task.experiment` grouping key is what a sweep is asked about later, so
/// it is a column.
#[test]
fn an_experiment_key_groups_the_runs_that_carry_it() {
    let path = scratch("experiment.qdb");
    let mut store = SqliteStore::open(&path).expect("store");
    let tagged = JobSpec::from_json(
        r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74\n"},
            "method":{"method":"RHF","basis":"STO-3G"},
            "task":{"experiment":"bond-scan"}}"#,
    )
    .expect("spec");
    execute_cached(&Ctx::new(), &tagged, Some(&mut store)).expect("run");
    execute_cached(&Ctx::new(), &spec("6-31G"), Some(&mut store)).expect("run");
    drop(store);

    let rows = query(
        &path,
        &Query {
            experiment: Some("bond-scan".into()),
            ..Query::default()
        },
    )
    .expect("query");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].experiment.as_deref(), Some("bond-scan"));
    let _ = std::fs::remove_file(&path);
}

/// **A campaign's results are queryable, and one calculation is one row.**
///
/// The store and the queue share a file by design, so a user
/// asking about their results is asking about both. A calculation held by both
/// is the same numbers by construction — same resolved hash, same engine
/// version — and returning it twice would inflate every count made from the
/// answer.
#[test]
fn the_campaign_and_the_store_are_one_population() {
    let path = scratch("both.qdb");
    let job = spec("STO-3G");
    {
        let mut campaign = Campaign::open(&path).expect("campaign");
        let id = campaign.add(&job).expect("add");
        let result = qemicore::workflow::execute(&Ctx::new(), &job).expect("run");
        campaign.finish(id, &result).expect("finish");
    }
    let from_campaign = query(&path, &Query::default()).expect("query");
    assert_eq!(from_campaign.len(), 1, "a campaign result is queryable");
    assert_eq!(from_campaign[0].origin, "campaign");
    assert!(!from_campaign[0].terms.is_empty());

    {
        let mut store = SqliteStore::open(&path).expect("store");
        execute_cached(&Ctx::new(), &job, Some(&mut store)).expect("run");
        assert_eq!(store.len().expect("len"), 1);
    }
    let both = query(&path, &Query::default()).expect("query");
    assert_eq!(
        both.len(),
        1,
        "the same calculation on both sides is one result"
    );
    assert_eq!(
        both[0].origin, "campaign",
        "the row with a job behind it is the one kept"
    );
    let _ = std::fs::remove_file(&path);
}

/// A limit stops the answer without changing which rows lead it.
#[test]
fn a_limit_takes_the_front_of_the_order() {
    let path = scratch("limit.qdb");
    let mut store = SqliteStore::open(&path).expect("store");
    for basis in ["STO-3G", "6-31G"] {
        execute_cached(&Ctx::new(), &spec(basis), Some(&mut store)).expect("run");
    }
    drop(store);

    let all = query(&path, &Query::default()).expect("query");
    let one = query(
        &path,
        &Query {
            limit: Some(1),
            ..Query::default()
        },
    )
    .expect("query");
    assert_eq!(one.len(), 1);
    assert_eq!(one[0].spec_hash, all[0].spec_hash);
    let _ = std::fs::remove_file(&path);
}

/// A query over a file with nothing in it is a success with no rows.
///
/// Failing would be indistinguishable from a query that could not run, and the
/// difference is the whole answer.
#[test]
fn an_empty_container_answers_nothing_rather_than_failing() {
    let path = scratch("empty.qdb");
    drop(Campaign::open(&path).expect("create"));
    assert!(query(&path, &Query::default()).expect("query").is_empty());
    let _ = std::fs::remove_file(&path);
}

fn binary() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?;
    dir.pop();
    dir.pop();
    let path = dir.join(format!("qemicore{}", std::env::consts::EXE_SUFFIX));
    path.is_file().then_some(path)
}

fn write_request(path: &Path, basis: &str) {
    std::fs::write(
        path,
        format!(
            "[mol]\ngeom = \"H 0 0 0\\nH 0 0 0.74\\n\"\n\n[method]\nmethod = \"RHF\"\nbasis = \"{basis}\"\n"
        ),
    )
    .expect("write");
}

/// **Reachable from the command line**, which is what shipped means.
///
/// A store written by `qemicore run --store` is queried by `qemicore query`
/// over the same file, in the units a job spec writes, and the JSON form is
/// what an agent consumes.
#[test]
fn the_command_line_reaches_it() {
    let Some(bin) = binary() else { return };
    let db = scratch("cli.qdb");
    let request = scratch("cli-request.toml");
    let output = scratch("cli-result.json");
    write_request(&request, "STO-3G");

    let run = Command::new(&bin)
        .args(["run", "--request"])
        .arg(&request)
        .arg("--output")
        .arg(&output)
        .arg("--store")
        .arg(&db)
        .output()
        .expect("run");
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );

    let listed = Command::new(&bin)
        .arg("query")
        .arg("--db")
        .arg(&db)
        .args(["--max-error", "1 Ha", "--json"])
        .output()
        .expect("query");
    assert!(
        listed.status.success(),
        "{}",
        String::from_utf8_lossy(&listed.stderr)
    );
    let rows: serde_json::Value =
        serde_json::from_slice(&listed.stdout).expect("the --json form is JSON");
    let rows = rows.as_array().expect("an array");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["level"], "RHF/STO-3G");
    assert!(rows[0]["terms"].is_array());

    // The human form is a table, and zero matches is still a success.
    let none = Command::new(&bin)
        .arg("query")
        .arg("--db")
        .arg(&db)
        .args(["--method", "CCSD(T)"])
        .output()
        .expect("query");
    assert!(none.status.success());
    assert!(String::from_utf8_lossy(&none.stdout).contains("no results match"));

    // A misspelled enum is a refusal that says what it takes, not a filter
    // that silently matched everything.
    let bad = Command::new(&bin)
        .arg("query")
        .arg("--db")
        .arg(&db)
        .args(["--dominant", "not-a-kind"])
        .output()
        .expect("query");
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("--dominant"));

    for path in [&db, &request, &output] {
        let _ = std::fs::remove_file(path);
    }
}

/// **A run is explained by its id.** The row a query would list and the
/// document behind it, from the store, by the short id or the full hash;
/// an id the file does not hold is `None` rather than an error.
#[test]
fn a_run_is_explained_by_its_id() {
    let path = scratch("explain.qdb");
    let mut store = SqliteStore::open(&path).expect("store");
    let result = execute_cached(&Ctx::new(), &spec("STO-3G"), Some(&mut store)).expect("run");
    drop(store);

    let explained = qemicore::workflow::query::explain(&path, &result.run.id)
        .expect("lookup")
        .expect("the run this test just stored");
    assert_eq!(explained.row.run_id, result.run.id);
    assert_eq!(explained.row.origin, "store");
    assert_eq!(explained.result.run.id, result.run.id);
    // Bitwise, which is what a store promises: the document read back is the
    // document written, not a number near it.
    assert_eq!(
        explained.result.energy.total.to_bits(),
        result.energy.total.to_bits()
    );
    assert!(
        !explained.row.terms.is_empty(),
        "the row carries the budget the query half indexes"
    );
    assert_eq!(
        explained.result.unc.terms.len(),
        explained.row.terms.len(),
        "the row's terms are the document's"
    );

    let by_hash = qemicore::workflow::query::explain(&path, &explained.row.spec_hash)
        .expect("lookup")
        .expect("by the full hash");
    assert_eq!(by_hash.row.run_id, result.run.id);

    assert!(
        qemicore::workflow::query::explain(&path, "deadbeef")
            .expect("lookup")
            .is_none(),
        "an id the file does not hold is a None, not an error"
    );

    let Some(bin) = binary() else { return };
    let out = Command::new(&bin)
        .args(["explain", "--db"])
        .arg(&path)
        .args(["--run", &result.run.id])
        .output()
        .expect("spawn");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).expect("utf-8");
    assert!(text.contains(&result.run.id), "{text}");
    assert!(text.contains("e_total"), "{text}");
    let missing = Command::new(&bin)
        .args(["explain", "--db"])
        .arg(&path)
        .args(["--run", "deadbeef"])
        .output()
        .expect("spawn");
    assert!(!missing.status.success());
    assert!(
        String::from_utf8_lossy(&missing.stderr).contains("INVALID_INPUT"),
        "{}",
        String::from_utf8_lossy(&missing.stderr)
    );
}
