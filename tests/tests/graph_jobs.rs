//! Workflow graphs, end to end.
//!
//! # What is held here, and against what
//!
//! A graph adds no numerics: every step is an ordinary job. So the reference
//! for a graph is **the same jobs run by hand** — each written out as its
//! own document, with the structure a later one needs copied from the result
//! of an earlier one in the documented text form — and the claim is that
//! nothing differs: not a run id, not a bit of an energy. A graph that
//! perturbed either would have acquired an opinion about the calculation.
//!
//! The rest are the mechanics a graph promises: a second run is all cache
//! hits, a failed step blocks exactly the steps that read it, the identity
//! does not see the order steps are written in, the result does not see the
//! thread count, and a recorded graph is found again by its id.

use std::fmt::Write as _;

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::graph::{GraphResult, GraphSpec, StepStatus};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::CostEstimate;
use qemicore::common::schema::result::{CalcResult, Status};
use qemicore::workflow;
use qemicore::workflow::graph;
use qemicore::workflow::store::SqliteStore;

/// Bohr per Angstrom, as `qemicore_common::units` has it.
const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

const START: &str = "H 0 0 0\nH 0 0 0.80\n";

/// Optimise, then frequencies and a single point at the optimised structure.
fn chain() -> GraphSpec {
    GraphSpec::from_json(&format!(
        r#"{{"defaults":{{"method":{{"method":"RHF","basis":"STO-3G"}}}},
            "step":[
              {{"name":"sp","geometry_from":"opt","task":{{"prop":"energy"}},
                "method":{{"method":"RHF","basis":"6-31G"}}}},
              {{"name":"opt","mol":{{"geom":{START:?}}},"task":{{"prop":"optimize"}}}},
              {{"name":"freq","geometry_from":"opt","task":{{"prop":"frequencies"}}}}
            ]}}"#
    ))
    .expect("graph")
}

fn job(json: &str) -> JobSpec {
    JobSpec::from_json(json).expect("job")
}

/// The documented text of a structure a step hands to the next: the atom
/// count, an empty line, then symbol and Angstrom coordinates, each the
/// shortest decimal that reads back. Written here independently of the
/// library's own writer.
fn structure_text(result: &CalcResult) -> String {
    let block = result.opt.as_ref().expect("an optimised structure");
    let mut text = format!("{}\n\n", block.symbols.len());
    for (symbol, position) in block.symbols.iter().zip(&block.geometry) {
        let [x, y, z] = position.map(|bohr| bohr / BOHR_PER_ANGSTROM);
        let _ = writeln!(text, "{symbol} {x} {y} {z}");
    }
    text
}

/// A result with what varies between runs of identical input removed.
fn comparable(result: &CalcResult) -> String {
    let mut copy = result.clone();
    copy.run.wall_seconds = 0.0;
    copy.run.cached = false;
    copy.to_json().expect("serializes")
}

fn step<'a>(
    result: &'a GraphResult,
    name: &str,
) -> &'a qemicore::common::schema::graph::StepRecord {
    result
        .step(name)
        .unwrap_or_else(|| panic!("no step {name}"))
}

#[test]
fn a_three_step_graph_is_the_three_jobs_run_by_hand_bit_for_bit() {
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().expect("store");
    let result = graph::execute(&ctx, &chain(), Some(&mut store)).expect("runs");
    assert_eq!(result.status, Status::Ok, "{result:?}");
    assert_eq!(result.order, ["opt", "freq", "sp"]);
    assert_eq!((result.executed, result.cache_hits), (3, 0));
    assert_eq!(store.len().expect("len"), 3);

    // By hand: the optimisation, then two jobs at the structure it reports.
    let optimize = job(&format!(
        r#"{{"mol":{{"geom":{START:?}}},"task":{{"prop":"optimize"}},
            "method":{{"method":"RHF","basis":"STO-3G"}}}}"#
    ));
    let optimized = workflow::execute(&ctx, &optimize).expect("optimize");
    let text = structure_text(&optimized);
    let frequencies = job(&format!(
        r#"{{"mol":{{"geom":{text:?},"format":"xyz"}},"task":{{"prop":"frequencies"}},
            "method":{{"method":"RHF","basis":"STO-3G"}}}}"#
    ));
    let single = job(&format!(
        r#"{{"mol":{{"geom":{text:?},"format":"xyz"}},"task":{{"prop":"energy"}},
            "method":{{"method":"RHF","basis":"6-31G"}}}}"#
    ));
    for (name, by_hand) in [("opt", &optimize), ("freq", &frequencies), ("sp", &single)] {
        let record = step(&result, name);
        assert_eq!(record.status, StepStatus::Ok);
        assert!(!record.cached);
        // The step's job is the hand-written one, field for field.
        assert_eq!(record.job.as_ref(), Some(by_hand), "{name}");
        let direct = workflow::execute(&ctx, by_hand).expect("direct run");
        assert_eq!(
            record.run_id.as_deref(),
            Some(direct.run.id.as_str()),
            "{name}: a step has the run id of the same job run alone"
        );
        assert_eq!(
            record.energy.map(f64::to_bits),
            Some(direct.energy.total.to_bits()),
            "{name}"
        );
        // And the store holds, under that job's key, the document the job
        // produces alone.
        let stored =
            workflow::store::execute_cached(&ctx, by_hand, Some(&mut store)).expect("a lookup");
        assert!(stored.run.cached, "{name}: the hand-written job is a hit");
        assert_eq!(comparable(&stored), comparable(&direct), "{name}");
    }
    // The single point really is at the optimised structure, not the start.
    let bond = optimized.opt.as_ref().expect("opt").geometry[1][2]
        - optimized.opt.as_ref().expect("opt").geometry[0][2];
    assert!((bond / BOHR_PER_ANGSTROM - 0.80).abs() > 0.05, "{bond}");
}

#[test]
fn a_second_run_is_all_cache_hits_and_the_same_graph() {
    let ctx = Ctx::new();
    let mut store = SqliteStore::in_memory().expect("store");
    let first = graph::execute(&ctx, &chain(), Some(&mut store)).expect("runs");
    let second = graph::execute(&ctx, &chain(), Some(&mut store)).expect("runs again");
    assert_eq!((second.executed, second.cache_hits), (0, 3));
    assert_eq!(second.graph_hash, first.graph_hash);
    for (before, after) in first.steps.iter().zip(&second.steps) {
        assert!(after.cached, "{}", after.name);
        assert_eq!(before.run_id, after.run_id);
        assert_eq!(before.spec_hash, after.spec_hash);
        assert_eq!(
            before.energy.map(f64::to_bits),
            after.energy.map(f64::to_bits)
        );
        assert_eq!(before.job, after.job);
    }
    // Without a store the graph is the same graph, computed.
    let bare = graph::execute(&ctx, &chain(), None).expect("runs");
    assert_eq!((bare.executed, bare.cache_hits), (3, 0));
    assert_eq!(bare.graph_id, first.graph_id);
    for (stored, computed) in first.steps.iter().zip(&bare.steps) {
        assert_eq!(stored.run_id, computed.run_id);
        assert_eq!(
            stored.energy.map(f64::to_bits),
            computed.energy.map(f64::to_bits)
        );
    }
}

#[test]
fn a_failed_step_blocks_what_reads_it_and_nothing_else() {
    // One SCF iteration cannot converge: the optimisation fails as a job.
    let spec = GraphSpec::from_json(&format!(
        r#"{{"defaults":{{"method":{{"method":"RHF","basis":"STO-3G"}}}},
            "step":[
              {{"name":"bad","mol":{{"geom":"O 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469"}},
                "task":{{"prop":"optimize"}},
                "engine":{{"max_iterations":1,"guess":"core"}}}},
              {{"name":"freq","geometry_from":"bad","task":{{"prop":"frequencies"}}}},
              {{"name":"k","task":{{"prop":"equilibrium"}},
                "species":[{{"label":"A","from":"freq","coefficient":-1}},
                           {{"label":"B","from":"good.freq","coefficient":1}}]}},
              {{"name":"good","mol":{{"geom":{START:?}}},"task":{{"prop":"optimize"}}}},
              {{"name":"good.freq","geometry_from":"good","task":{{"prop":"frequencies"}}}},
              {{"name":"nobasis","mol":{{"geom":{START:?}}},"task":{{"prop":"optimize"}},
                "method":{{"method":"RHF","basis":"NOT-A-BASIS"}}}},
              {{"name":"nobasis.freq","geometry_from":"nobasis","task":{{"prop":"frequencies"}}}}
            ]}}"#
    ))
    .expect("graph");
    let mut store = SqliteStore::in_memory().expect("store");
    let result = graph::execute(&Ctx::new(), &spec, Some(&mut store)).expect("runs");
    assert_eq!(result.status, Status::Fail);

    let bad = step(&result, "bad");
    assert_eq!(bad.status, StepStatus::Fail);
    assert_eq!(
        bad.error.as_ref().map(qemicore::common::QError::code),
        Some("SCF_NO_CONV"),
        "{:?}",
        bad.error
    );
    assert!(bad.run_id.is_some(), "a failed job still has its identity");

    // Blocked, with the step that failed named — directly and through a
    // step that was itself blocked — and no error of their own.
    for name in ["freq", "k"] {
        let blocked = step(&result, name);
        assert_eq!(blocked.status, StepStatus::Blocked, "{name}");
        assert_eq!(blocked.blocked_by, ["bad"], "{name}");
        assert!(blocked.error.is_none() && blocked.run_id.is_none() && blocked.job.is_none());
    }
    // The independent branch ran.
    for name in ["good", "good.freq"] {
        assert_eq!(step(&result, name).status, StepStatus::Ok, "{name}");
    }
    // A job the engine refuses only once it runs fails the same way, with
    // the engine's own error and no run id, and blocks what reads it.
    let unsupported = step(&result, "nobasis");
    assert_eq!(unsupported.status, StepStatus::Fail);
    assert_eq!(
        unsupported
            .error
            .as_ref()
            .map(qemicore::common::QError::code),
        Some("UNSUPPORTED")
    );
    assert!(unsupported.run_id.is_none());
    assert_eq!(step(&result, "nobasis.freq").blocked_by, ["nobasis"]);
    // A failure is not cached: only the two good results are stored.
    assert_eq!(store.len().expect("len"), 2);
}

#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| graph::execute(&Ctx::new(), &chain(), None).expect("runs"))
    };
    let reference = run(1);
    for threads in [2, 5] {
        let other = run(threads);
        assert_eq!(other.graph_hash, reference.graph_hash);
        assert_eq!(other.order, reference.order);
        for (a, b) in reference.steps.iter().zip(&other.steps) {
            assert_eq!(a.run_id, b.run_id, "{} at {threads} threads", a.name);
            assert_eq!(
                a.energy.map(f64::to_bits),
                b.energy.map(f64::to_bits),
                "{} at {threads} threads",
                a.name
            );
            assert_eq!(a.job, b.job, "{} at {threads} threads", a.name);
        }
    }
}

#[test]
fn the_identity_ignores_step_order_and_follows_every_resolved_field() {
    let id = |spec: &GraphSpec| graph::check(spec).expect("checks").hash();
    let written = chain();
    let mut reordered = written.clone();
    reordered.steps.reverse();
    assert_eq!(id(&written), id(&reordered));
    assert_eq!(
        graph::check(&reordered).expect("checks").order(),
        ["opt", "freq", "sp"]
    );

    // A setting spelled out at the value it resolves to is the same graph.
    let resolved = workflow::settings::resolve(&job(&format!(
        r#"{{"mol":{{"geom":{START:?}}},"method":{{"method":"RHF","basis":"6-31G"}}}}"#
    )))
    .expect("resolves")
    .spec;
    let mut spelled = written.clone();
    spelled.steps[0].engine = Some(resolved.engine.clone());
    assert_eq!(id(&written), id(&spelled));

    // Any resolved field changes it.
    let mut tighter = written.clone();
    let mut engine = resolved.engine.clone();
    engine.convergence = Some(resolved.engine.convergence.expect("resolved") * 0.1);
    tighter.steps[0].engine = Some(engine);
    assert_ne!(id(&written), id(&tighter), "an engine setting");

    let mut moved = written.clone();
    moved.steps[1].mol.as_mut().expect("mol").geom = Some("H 0 0 0\nH 0 0 0.81\n".into());
    assert_ne!(id(&written), id(&moved), "a structure");

    let mut rewired = written.clone();
    rewired.steps[0].geometry_from = None;
    rewired.steps[0].mol = written.steps[1].mol.clone();
    assert_ne!(id(&written), id(&rewired), "a dependency");

    let mut renamed = written.clone();
    renamed.steps[0].name = "single".into();
    assert_ne!(id(&written), id(&renamed), "a name");

    let mut basis = written.clone();
    basis
        .defaults
        .as_mut()
        .expect("defaults")
        .method
        .as_mut()
        .expect("method")
        .basis = "6-31G".into();
    assert_ne!(id(&written), id(&basis), "the default level");
}

#[test]
fn bad_graphs_are_refused_by_name_before_anything_runs() {
    let refusal = |steps: &str| {
        let spec = GraphSpec::from_json(&format!(
            r#"{{"defaults":{{"method":{{"method":"RHF","basis":"STO-3G"}}}},"step":[{steps}]}}"#
        ))
        .expect("parses");
        let mut store = SqliteStore::in_memory().expect("store");
        let error = graph::execute(&Ctx::new(), &spec, Some(&mut store)).expect_err("refused");
        assert_eq!(error.code(), "INVALID_INPUT", "{error}");
        assert!(store.is_empty().expect("len"), "nothing ran");
        error.to_string()
    };
    let unknown =
        refusal(r#"{"name":"freq","geometry_from":"nowhere","task":{"prop":"frequencies"}}"#);
    assert!(
        unknown.contains("\"freq\"") && unknown.contains("\"nowhere\""),
        "{unknown}"
    );
    let mismatch = refusal(&format!(
        r#"{{"name":"e","mol":{{"geom":{START:?}}},"task":{{"prop":"energy"}}}},
           {{"name":"freq","geometry_from":"e","task":{{"prop":"frequencies"}}}}"#
    ));
    assert!(
        mismatch.contains("\"freq\"")
            && mismatch.contains("\"e\"")
            && mismatch.contains("\"energy\""),
        "{mismatch}"
    );
    let cycle = refusal(
        r#"{"name":"a","geometry_from":"b","task":{"prop":"optimize"}},
           {"name":"b","geometry_from":"c","task":{"prop":"optimize"}},
           {"name":"c","geometry_from":"a","task":{"prop":"optimize"}}"#,
    );
    assert!(
        cycle.contains("a, b, c") && cycle.contains("cycle"),
        "{cycle}"
    );
    let species = refusal(&format!(
        r#"{{"name":"opt","mol":{{"geom":{START:?}}},"task":{{"prop":"optimize"}}}},
           {{"name":"k","task":{{"prop":"equilibrium"}},
             "species":[{{"label":"A","from":"opt","coefficient":-1}}]}}"#
    ));
    assert!(
        species.contains("frequencies") && species.contains("\"optimize\""),
        "{species}"
    );
    let end = refusal(&format!(
        r#"{{"name":"opt","mol":{{"geom":{START:?}}},"task":{{"prop":"optimize"}}}},
           {{"name":"freq","geometry_from":"opt:forward","task":{{"prop":"frequencies"}}}}"#
    ));
    assert!(end.contains("one structure"), "{end}");
    let space = refusal(&format!(
        r#"{{"name":"e","mol":{{"geom":{START:?}}},"task":{{"prop":"energy"}}}},
           {{"name":"q","mol":{{"geom":{START:?}}},"active_space_from":"e",
             "task":{{"prop":"resource"}}}}"#
    ));
    assert!(
        space.contains("active space") && space.contains("\"e\""),
        "{space}"
    );
    // What the engine refuses when it resolves a job is refused here too,
    // with the step named, at the structure the step would start from.
    let engine = refusal(&format!(
        r#"{{"name":"opt","mol":{{"geom":{START:?}}},"task":{{"prop":"optimize"}}}},
           {{"name":"a","geometry_from":"opt",
             "task":{{"prop":"energy","force_cost":{{"tolerance":1e-4}}}}}}"#
    ));
    assert!(
        engine.contains("\"a\"")
            && engine.contains("refused before it runs")
            && engine.contains("task.prop = \"resource\""),
        "{engine}"
    );
    let twice = refusal(&format!(
        r#"{{"name":"a","mol":{{"geom":{START:?}}}}},{{"name":"a","mol":{{"geom":{START:?}}}}}"#
    ));
    assert!(twice.contains("used twice"), "{twice}");
    // A key the step does not have is a parse failure, not an ignored request.
    assert!(GraphSpec::from_json(r#"{"step":[{"name":"a","geometry":"x"}]}"#).is_err());
}

#[test]
fn a_plan_prices_the_steps_without_running_them() {
    let ctx = Ctx::new();
    let plan = graph::plan(&ctx, &chain()).expect("plans");
    let checked = graph::check(&chain()).expect("checks");
    assert_eq!(plan.graph_id, checked.id());
    assert_eq!(plan.order, ["opt", "freq", "sp"]);
    let mut sum = 0.0;
    for planned in &plan.steps {
        assert_eq!(planned.stand_in, planned.name != "opt", "{}", planned.name);
        // Only a step whose structure is its own has its run id yet.
        assert_eq!(planned.run_id.is_some(), planned.name == "opt");
        assert!(planned.memory_bytes.is_some_and(|bytes| bytes > 0));
        if let Some(CostEstimate::Predicted { seconds, .. }) = &planned.cost {
            sum += seconds;
        }
    }
    assert!((plan.predicted_seconds - sum).abs() <= 1e-12 * sum.max(1.0));
    assert_eq!(
        plan.peak_memory_bytes,
        plan.steps
            .iter()
            .filter_map(|s| s.memory_bytes)
            .max()
            .expect("a step")
    );
    // The first step's planned id is the id it runs under.
    let result = graph::execute(&ctx, &chain(), None).expect("runs");
    assert_eq!(plan.steps[0].run_id, step(&result, "opt").run_id);
    assert_eq!(plan.graph_id, result.graph_id);
    // The functions of the single point are those of its own basis.
    let single = plan.steps.iter().find(|s| s.name == "sp").expect("sp");
    assert_eq!(single.functions, Some(4));
}

#[test]
fn a_recorded_graph_is_found_again_by_its_id() {
    let dir = std::env::temp_dir().join(format!("qemicore-graph-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch");
    let path = dir.join("store.qdb");
    let _ = std::fs::remove_file(&path);
    assert!(graph::store::list(&path).expect("lists").is_empty());
    let result = {
        let mut store = SqliteStore::open(&path).expect("store");
        graph::execute_stored(&Ctx::new(), &chain(), &mut store).expect("runs")
    };
    let found = graph::store::find(&path, &result.graph_id)
        .expect("reads")
        .expect("recorded");
    assert_eq!(found, result);
    assert_eq!(
        graph::store::find(&path, &result.graph_hash).expect("reads"),
        Some(result.clone())
    );
    assert!(
        graph::store::find(&path, "00000000")
            .expect("reads")
            .is_none()
    );
    let rows = graph::store::list(&path).expect("lists");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].graph_id, result.graph_id);
    assert_eq!((rows[0].status.as_str(), rows[0].steps), ("ok", 3));
    // Every step is a finished calculation `explain` finds by its run id.
    for record in &result.steps {
        let run = record.run_id.as_deref().expect("a run id");
        let explained = workflow::query::explain(&path, run)
            .expect("reads")
            .expect("stored");
        assert_eq!(explained.result.run.id, run);
    }
    // Recording the same graph again replaces the document.
    {
        let mut store = SqliteStore::open(&path).expect("store");
        let again = graph::execute_stored(&Ctx::new(), &chain(), &mut store).expect("runs");
        assert_eq!(again.cache_hits, 3);
    }
    assert_eq!(graph::store::list(&path).expect("lists").len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A graph result with the wall times, the only fields that vary between
/// runs of one graph through one store, set to zero.
fn steady(result: &GraphResult) -> GraphResult {
    let mut copy = result.clone();
    copy.wall_seconds = 0.0;
    for step in &mut copy.steps {
        step.wall_seconds = 0.0;
    }
    copy
}

/// **A recorded graph runs again from the store alone.** The document is
/// kept beside the result; read back by its id or full hash it is the
/// document that ran, and running it from the store gives exactly what
/// running the original document through the same store again gives —
/// every step a cache hit under the same run id, every energy to the bit.
/// An id the store holds no document for, a store that kept only the
/// result, and a document whose identity has moved are refused by name.
#[test]
fn a_recorded_graph_runs_again_from_the_store_alone() {
    let dir = std::env::temp_dir().join(format!("qemicore-graph-replay-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch");
    let path = dir.join("store.qdb");
    let _ = std::fs::remove_file(&path);
    let ctx = Ctx::new();
    let mut store = SqliteStore::open(&path).expect("store");
    let first = graph::execute_stored(&ctx, &chain(), &mut store).expect("runs");
    assert_eq!(first.executed, 3);

    let stored = graph::store::find_spec(&path, &first.graph_id)
        .expect("reads")
        .expect("the document is kept");
    assert_eq!(stored.spec, chain());
    assert_eq!(stored.graph_hash, first.graph_hash);
    assert_eq!(
        graph::recorded(&store, &first.graph_hash).expect("by hash"),
        chain()
    );

    let replayed = graph::execute_recorded(&ctx, &first.graph_id, &mut store).expect("replays");
    let again = graph::execute_stored(&ctx, &chain(), &mut store).expect("runs again");
    assert_eq!(steady(&replayed), steady(&again));
    assert_eq!((replayed.executed, replayed.cache_hits), (0, 3));
    assert_eq!(replayed.graph_hash, first.graph_hash);
    for (before, after) in first.steps.iter().zip(&replayed.steps) {
        assert_eq!(before.run_id, after.run_id);
        assert_eq!(before.job, after.job);
        assert_eq!(
            before.energy.map(f64::to_bits),
            after.energy.map(f64::to_bits)
        );
    }

    let refused = |id: &str, store: &SqliteStore| match graph::recorded(store, id) {
        Err(qemicore::common::QError::InvalidInput { field, message }) => {
            assert_eq!(field, "graph");
            message
        }
        other => panic!("{id}: {other:?}"),
    };
    assert!(refused("00000000", &store).contains("no graph document"));
    // A document recorded under an identity it no longer resolves to.
    let mut moved = first.clone();
    moved.graph_hash = "f".repeat(64);
    moved.graph_id = "ffffffffffffffff".into();
    graph::store::record_spec(&store, &moved, &chain()).expect("records");
    assert!(refused("ffffffffffffffff", &store).contains("resolves under this build"));
    // A store that kept the result and not the document.
    let legacy = SqliteStore::in_memory().expect("store");
    graph::store::record(&legacy, &first).expect("records");
    assert!(refused(&first.graph_id, &legacy).contains("kept only graph results"));
    drop(store);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_cancelled_graph_still_leaves_its_document() {
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    let mut store = SqliteStore::in_memory().expect("store");
    let result = graph::execute(&ctx, &chain(), Some(&mut store)).expect("a document");
    assert_eq!(result.status, Status::Fail);
    assert_eq!(result.steps.len(), 3);
    for record in &result.steps {
        assert_eq!(record.status, StepStatus::Blocked, "{}", record.name);
        assert_eq!(record.blocked_by, ["[cancelled]"]);
        assert!(record.run_id.is_none());
    }
    assert!(store.is_empty().expect("len"), "nothing ran");
    // The planner stops as well, and has no document to leave.
    assert_eq!(
        graph::plan(&ctx, &chain()).expect_err("cancelled").code(),
        "CANCELLED"
    );
}
