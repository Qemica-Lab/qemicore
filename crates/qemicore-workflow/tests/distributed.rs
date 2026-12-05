//! Hartree–Fock energy jobs with their Fock builds on worker threads
//! (`engine.workers`), through `qemicore_workflow::execute`: closed-shell
//! and unrestricted, integral-direct and density-fitted.
//!
//! The workers are real TCP peers on loopback speaking the full protocol of
//! `qemicore_dist`, served on threads of this process; the CLI tests start
//! `qemicore worker` processes. Every equality here is on bit patterns: the
//! worker list changes when the energy arrives, never the energy, and is
//! not in the run id.

#![allow(clippy::float_cmp, reason = "the energies are compared to the bit")]

use std::net::{SocketAddr, TcpListener};
use std::sync::OnceLock;
use std::thread::JoinHandle;

use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, Status};
use qemicore_dist::{SessionToken, WorkerOptions, serve};
use qemicore_workflow::{execute, plan, settings};
use serde_json::{Value, json};

/// The token of every worker in this binary, set once for the coordinator.
fn token() -> &'static SessionToken {
    static TOKEN: OnceLock<SessionToken> = OnceLock::new();
    TOKEN.get_or_init(|| {
        let token = SessionToken::generate().expect("token");
        qemicore_workflow::distributed::set_session_token(Some(token.clone()));
        token
    })
}

/// Workers serving on threads, cancelled and joined on drop.
struct Workers {
    addresses: Vec<SocketAddr>,
    ctx: Ctx,
    handles: Vec<JoinHandle<()>>,
}

impl Workers {
    fn start(count: usize) -> Self {
        let ctx = Ctx::new();
        let mut addresses = Vec::new();
        let mut handles = Vec::new();
        for _ in 0..count {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
            addresses.push(listener.local_addr().expect("address"));
            let options = WorkerOptions {
                token: token().clone(),
                fault: None,
            };
            let ctx = ctx.clone();
            handles.push(std::thread::spawn(move || {
                let _ = serve(&listener, &options, &ctx);
            }));
        }
        Self {
            addresses,
            ctx,
            handles,
        }
    }

    fn names(&self) -> Vec<String> {
        self.addresses.iter().map(ToString::to_string).collect()
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.ctx.cancel_token().cancel();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn water() -> Value {
    json!({
        "mol": {"geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
        "method": {"method": "RHF", "basis": "STO-3G"},
        "engine": {"fock": "direct"}
    })
}

fn spec(document: &Value) -> JobSpec {
    JobSpec::from_json(&document.to_string()).expect("a job")
}

fn run(document: &Value) -> CalcResult {
    let result = execute(&Ctx::new(), &spec(document)).expect("a result");
    assert_eq!(result.status, Status::Ok, "{:?}", result.error);
    result
}

/// The in-process direct job, run once.
fn in_process() -> &'static CalcResult {
    static RESULT: OnceLock<CalcResult> = OnceLock::new();
    RESULT.get_or_init(|| run(&water()))
}

#[test]
fn two_workers_give_the_in_process_energy_and_run_id_to_the_bit() {
    token();
    let workers = Workers::start(2);
    let mut document = water();
    document["engine"]["workers"] = json!(workers.names());
    let distributed = run(&document);
    let native = in_process();
    assert_eq!(
        distributed.energy.total.to_bits(),
        native.energy.total.to_bits(),
        "{} vs {}",
        distributed.energy.total,
        native.energy.total
    );
    assert_eq!(distributed.run.id, native.run.id);
    assert_eq!(distributed.diag.iterations, native.diag.iterations);
    assert_eq!(distributed.diag.homo, native.diag.homo);
    assert_eq!(distributed.props, native.props);
    // The plan and the canonical document carry the same identity.
    let canonical = settings::canonical_spec(&spec(&document)).expect("canonical");
    assert!(canonical.engine.workers.is_empty());
    assert_eq!(canonical.engine.tile_tasks, None);
    assert_eq!(
        plan(&spec(&document), u64::MAX).expect("plan").run_id,
        native.run.id
    );
    // Who computed what is provenance under `run`.
    let record = distributed.run.distributed.as_ref().expect("a record");
    assert_eq!(record.workers, workers.names());
    assert_eq!(record.tile_tasks, 1);
    assert!(record.builds > 0);
    assert_eq!(
        record.tiles_local, 0,
        "the workers did the work: {record:?}"
    );
    assert_eq!(record.tiles_remote.len(), 2);
    assert!(
        record.tiles_remote.iter().all(|w| w.tiles > 0),
        "{record:?}"
    );
    assert!(native.run.distributed.is_none());
    // Absent from every other document, key and all.
    let text = serde_json::to_string(native).expect("json");
    assert!(!text.contains("distributed"), "{text}");
}

#[test]
fn a_longer_tile_enters_the_identity_and_one_task_per_tile_does_not() {
    token();
    let mut one = water();
    one["engine"]["tile_tasks"] = json!(1);
    assert_eq!(run(&one).run.id, in_process().run.id);
    let mut longer = water();
    longer["engine"]["tile_tasks"] = json!(4);
    let alone = run(&longer);
    assert_ne!(alone.run.id, in_process().run.id);
    assert!((alone.energy.total - in_process().energy.total).abs() < 1e-10);
    let canonical = settings::canonical_spec(&spec(&longer)).expect("canonical");
    assert_eq!(canonical.engine.tile_tasks, Some(4));
    // The same bits with workers as without, at the same tile.
    let workers = Workers::start(2);
    longer["engine"]["workers"] = json!(workers.names());
    let shared = run(&longer);
    assert_eq!(shared.energy.total.to_bits(), alone.energy.total.to_bits());
    assert_eq!(shared.run.id, alone.run.id);
}

/// One refusal from the run, the plan and the canonical document.
fn refused(document: &Value) -> QError {
    let spec = spec(document);
    let ran = execute(&Ctx::new(), &spec).expect_err("refused");
    let planned = plan(&spec, u64::MAX).expect_err("the plan refuses it too");
    let canonical = settings::canonical_spec(&spec).expect_err("no canonical document");
    assert_eq!(ran.to_string(), planned.to_string());
    assert_eq!(ran.to_string(), canonical.to_string());
    ran
}

#[test]
fn every_other_job_with_workers_is_refused_by_name() {
    let with = |patch: &dyn Fn(&mut Value)| {
        let mut document = water();
        document["engine"]["workers"] = json!(["127.0.0.1:7001"]);
        patch(&mut document);
        document
    };
    let cases: Vec<(&str, Value)> = vec![
        (
            "no ROHF entry point",
            with(&|d| {
                d["method"]["method"] = json!("ROHF");
                d["mol"]["mult"] = json!(3);
            }),
        ),
        (
            "with method.method = \"MP2\"",
            with(&|d| d["method"]["method"] = json!("MP2")),
        ),
        (
            "with a functional (PBE0)",
            with(&|d| d["method"]["functional"] = json!("PBE0")),
        ),
        (
            "engine.fock = \"dense\"",
            with(&|d| d["engine"]["fock"] = json!("dense")),
        ),
        (
            "engine.fock unset",
            with(&|d| d["engine"] = json!({"workers": ["127.0.0.1:7001"]})),
        ),
        (
            "task.prop = \"gradient\"",
            with(&|d| d["task"] = json!({"prop": "gradient"})),
        ),
        (
            "task.molden",
            with(&|d| d["task"] = json!({"molden": true})),
        ),
    ];
    for (needle, document) in cases {
        let error = refused(&document);
        assert_eq!(error.code(), "UNSUPPORTED", "{needle}: {error}");
        assert!(error.to_string().contains(needle), "{needle}: {error}");
        assert!(
            error.to_string().contains("distributed Fock builds"),
            "{error}"
        );
    }
    for (field, patch) in [
        (
            "engine.workers",
            json!({"fock": "direct", "workers": ["nowhere"]}),
        ),
        (
            "engine.workers",
            json!({"fock": "direct", "workers": ["127.0.0.1:7001", "127.0.0.1:7001"]}),
        ),
        (
            "engine.tile_tasks",
            json!({"fock": "direct", "tile_tasks": 0}),
        ),
        (
            "engine.worker_timeouts",
            json!({"fock": "direct", "worker_timeouts": {"connect_seconds": 1.0}}),
        ),
    ] {
        let mut document = water();
        document["engine"] = patch;
        let error = refused(&document);
        assert!(
            matches!(&error, QError::InvalidInput { field: f, .. } if f == field),
            "{field}: {error}"
        );
    }
}

/// Everything a result says but who computed it and when: the document
/// with `run` reduced to its id.
fn comparable(result: &CalcResult) -> Value {
    let mut value = serde_json::to_value(result).expect("json");
    let id = value["run"]["id"].clone();
    value["run"] = json!({"id": id});
    value
}

fn settled(document: &Value) -> CalcResult {
    let result = execute(&Ctx::new(), &spec(document)).expect("a result");
    assert_ne!(result.status, Status::Fail, "{:?}", result.error);
    result
}

/// The same job with two workers and in process: the whole result, bit for
/// bit, run id included; the record names the workers.
fn distributed_is_native(document: &Value) -> CalcResult {
    distributed_matches_native(document, false)
}

/// As [`distributed_is_native`]; with `eigenvalue_to_rounding` the lowest
/// stability eigenvalue is held to `1e-12` instead of to the bit. A native
/// closed-shell fitted analysis works on orbital blocks formed from the
/// fitted factors, the workers' on fitted Fock builds: the same operator
/// summed in another order.
fn distributed_matches_native(document: &Value, eigenvalue_to_rounding: bool) -> CalcResult {
    token();
    let native = settled(document);
    let workers = Workers::start(2);
    let mut shared = document.clone();
    shared["engine"]["workers"] = json!(workers.names());
    let distributed = settled(&shared);
    assert_eq!(
        distributed.energy.total.to_bits(),
        native.energy.total.to_bits(),
        "{} vs {}",
        distributed.energy.total,
        native.energy.total
    );
    let (mut ours, mut theirs) = (comparable(&distributed), comparable(&native));
    if eigenvalue_to_rounding {
        let lowest = |value: &Value| {
            value["diag"]["stability"]["lowest_eigenvalue"]
                .as_f64()
                .expect("an eigenvalue")
        };
        let (a, b) = (lowest(&ours), lowest(&theirs));
        assert!((a - b).abs() < 1e-12, "{a} on workers, {b} native");
        ours["diag"]["stability"]["lowest_eigenvalue"] = json!(0.0);
        theirs["diag"]["stability"]["lowest_eigenvalue"] = json!(0.0);
    }
    assert_eq!(ours, theirs);
    let record = distributed.run.distributed.as_ref().expect("a record");
    assert_eq!(record.workers, workers.names());
    assert!(
        record.tiles_remote.iter().all(|w| w.tiles > 0),
        "{record:?}"
    );
    distributed
}

/// UHF on the water cation over the integral-direct build: the α and β
/// builds of each iteration on the workers, the native UHF to the bit.
#[test]
fn an_unrestricted_job_on_workers_is_the_native_one() {
    let mut cation = water();
    cation["mol"]["charge"] = json!(1);
    cation["mol"]["mult"] = json!(2);
    cation["method"]["method"] = json!("UHF");
    let result = distributed_is_native(&cation);
    assert!(result.diag.s_squared.is_some());
}

/// Density-fitted RHF and UHF over workers tiled by auxiliary function: the
/// native fitted jobs to the bit, the fit's record and budget term included;
/// the closed shell's stability eigenvalue to rounding.
#[test]
fn density_fitted_jobs_on_workers_are_the_native_ones() {
    let mut fitted = water();
    fitted["engine"]["fock"] = json!("df");
    let closed = distributed_matches_native(&fitted, true);
    let record = closed.fitting.as_ref().expect("the fit's record");
    assert!(record.retained > 0 && record.retained <= record.offered);
    fitted["mol"]["charge"] = json!(1);
    fitted["mol"]["mult"] = json!(2);
    fitted["method"]["method"] = json!("UHF");
    let open = distributed_is_native(&fitted);
    assert!(open.fitting.is_some());
    assert!(
        !open
            .unc
            .omitted
            .iter()
            .any(|o| o.contains("supplied two-electron interaction")),
        "{:?}",
        open.unc.omitted
    );
}
