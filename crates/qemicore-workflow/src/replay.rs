//! Replay: run a recorded calculation again and say, bit for bit, whether the
//! answer is the one on record ("the time capsule").
//!
//! "Same input, same answer, ten years later" is the reproducibility claim,
//! and until something replays a record it is a sentence. The
//! pieces that make it a test live here:
//!
//! - [`release`] — the **release identity** of a build and its platform;
//! - [`record`] — the **replay record**: resolved request, result, release;
//! - this module — **replay** of a record, of a result file with its request,
//!   or of a stored run, and the typed [`Report`] of where it differs;
//! - [`capsule`] — the **time capsule**: an archive of records by release
//!   and platform, its index, its refresh and its gate;
//! - [`sbom`] — the software bill of materials of the build, generated from
//!   the lock file compiled into it.
//!
//! # What is compared, and with what
//!
//! Replay does not have a comparator of its own for the verdict. A recorded
//! result and its replay are put through the cache audit's projection
//! ([`crate::store::audit`]): every typed top-level field of the result,
//! canonical JSON bytes against canonical JSON bytes, with the same five
//! invocation-only members left out. A cache hit and a replayed record are
//! the same question — *is the stored document what this build computes?* —
//! and two answers to it would eventually disagree.
//!
//! What replay adds is the address. [`compare`] walks the recorded document
//! and the replayed one and lists each differing leaf by JSON pointer with
//! both values and, for floats, the distance in representable doubles. The
//! walk reads the record *as written*, so a member this build's result type
//! does not model — a record from a later release, or an edited file — is
//! reported as a difference instead of being dropped by the parser. A replay
//! is identical only when the audit and the walk both find nothing.
//!
//! # What is not compared
//!
//! [`Report::excluded`] lists it with reasons, in every report: wall time,
//! the cache-hit flag, the caller's `intent` and `experiment` annotations and
//! the invocation's own cache-audit record. Across releases the result's
//! `run.version` and `run.numerical_convention` are excluded too — they name
//! the release, and the report states both releases itself. A request that
//! asks for files (cubes, molden, checkpoint, FCIDUMP, operators, downfolded
//! models) replays its result document; the files are not part of a record.
//!
//! # What drives the replay
//!
//! The record, not the caller. The run happens under the **memory ceiling the
//! record names**, because the result reports its ceiling and that member is
//! compared; under the strong determinism tier, the only one results are
//! recorded under; and with the seed in the request. The thread count is the
//! caller's and is not recorded: the determinism contract makes results independent of it,
//! and a replay at a different count is that contract being exercised.
//!
//! # Refusals
//!
//! A record that cannot be replayed is refused by name, before anything
//! runs: a result with no request to run (a `result.json` names its request
//! by id only); a result or record schema this build does not read; a
//! determinism tier other than strong; a record whose parts contradict each
//! other; a request that does not resolve to the recorded id; a ceiling above
//! the caller's. A record from a **different release** is refused with both
//! identities unless [`Options::across_releases`] is set — comparing across
//! releases is the time-capsule question, and it should be asked on purpose.
//!
//! # Limits, stated
//!
//! The release identity is not a source hash (see [`release`]), so "same
//! release" means same version, numerical convention, toolchain and
//! third-party closure — not same commit. And replay proves what this build
//! computes today; replaying release `N−k` *with that release's binary* needs
//! that binary, which exists only once a release has been cut and archived.
//! [`capsule`] says exactly what that step must keep.

pub mod capsule;
pub mod compare;
pub mod lock;
pub mod record;
pub mod release;
pub mod sbom;

use std::path::Path;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::CalcResult;
use qemicore_common::schema::version::RESULT_SCHEMA;
use qemicore_common::{QError, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use compare::{Difference, Exclusion};
pub use record::{Kind, RECORD_SCHEMA, Record};
pub use release::Release;

/// The schema of a replay report.
pub const REPORT_SCHEMA: &str = "qemicore.replay-report/1";

/// The comparison a report was made with: the cache audit's projection for
/// the verdict, and this module's pointer walk for the addresses.
pub const COMPARISON: &str = "native-cache-scientific-json-bits/1+json-pointer-bits/1";

/// The determinism tier results are recorded and replayed under.
const STRONG: &str = "strong/fp64";

/// How a replay is to be run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Options {
    /// Replay a record from a different release and report what differs,
    /// instead of refusing it.
    pub across_releases: bool,
}

/// Whether the replay reproduced the record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Every compared member is bitwise identical.
    Identical,
    /// At least one compared member differs, or the replay produced no
    /// result to compare.
    Different,
}

/// How the recorded release relates to the running one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReleaseMatch {
    /// The record names a full release identity and it is this build's.
    Identity,
    /// The record is a bare result: it names a version and a numerical
    /// convention, both this build's, and no toolchain or dependency closure
    /// to compare.
    Version,
    /// A different release.
    Different,
}

/// The two releases of a replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReleaseComparison {
    /// The full identity of the build that produced the record; absent for a
    /// bare result, which does not carry one.
    pub recorded: Option<Release>,
    /// The version the recorded result reports (`run.version`).
    pub recorded_version: String,
    /// The numerical convention the recorded result reports.
    pub recorded_numerical_convention: Option<String>,
    /// The build doing the replay.
    pub running: Release,
    /// How the two relate.
    pub matches: ReleaseMatch,
    /// The components that differ, by name; empty unless `matches` is
    /// `different`.
    pub differs_in: Vec<String>,
    /// Whether the replay was asked to cross releases.
    pub across_releases: bool,
}

/// The identity of the request on each side.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RequestIdentity {
    /// What the record names: the full content hash from a replay record, or
    /// the eight-character run id of a bare result.
    pub recorded: String,
    /// The full content hash of the request as this build resolves it.
    pub replayed: String,
}

/// The outcome of a replay.
///
/// Carries nothing that varies between two replays of one record by one
/// build: no clock, no path, no host. Two reports of the same replay are the
/// same bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Report {
    /// [`REPORT_SCHEMA`].
    pub schema: String,
    /// Whether the replay reproduced the record.
    pub verdict: Verdict,
    /// Which door the request went through.
    pub kind: Kind,
    /// The request on each side.
    pub request: RequestIdentity,
    /// The release on each side.
    pub release: ReleaseComparison,
    /// The platform class the record was made on; absent for a bare result.
    pub recorded_platform: Option<String>,
    /// The platform class of the build doing the replay.
    pub running_platform: String,
    /// The memory ceiling the replay ran under: the recorded one.
    pub memory_limit_bytes: u64,
    /// [`COMPARISON`].
    pub comparison: String,
    /// How many top-level members of the result were compared.
    pub compared_fields: usize,
    /// The audit digest of the recorded result; absent for a quantum result,
    /// which the typed projection does not cover.
    pub recorded_digest: Option<String>,
    /// The audit digest of the replayed result, likewise.
    pub replayed_digest: Option<String>,
    /// Where the two differ, in document order, at most
    /// [`compare::MAX_LISTED`] entries.
    pub differences: Vec<Difference>,
    /// How many differences there are, listed or not.
    pub differences_total: usize,
    /// What was left out of the comparison, and why.
    pub excluded: Vec<Exclusion>,
    /// Things a reader of the verdict should know that are not differences:
    /// that the request exports files a record does not hold, or that it
    /// resolves to another identity under this release.
    pub notes: Vec<String>,
    /// Why the replay produced no result to compare, when it did not: the
    /// request was refused or failed before it had a result. The verdict is
    /// then `different` with no differences listed.
    pub replay_error: Option<QError>,
}

impl Report {
    /// Whether the replay reproduced the record.
    #[must_use]
    pub fn is_identical(&self) -> bool {
        self.verdict == Verdict::Identical
    }

    /// Render the report: pretty-printed, with a trailing newline.
    ///
    /// # Errors
    /// [`QError::Internal`] if serialization fails.
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .map(|text| format!("{text}\n"))
            .map_err(|e| QError::Internal {
                location: "replay::Report::to_json".into(),
                message: e.to_string(),
            })
    }

    /// One line for a person: the verdict, the id, and the first difference.
    #[must_use]
    pub fn summary(&self) -> String {
        let id = &self.request.recorded[..self.request.recorded.len().min(8)];
        let release = match self.release.matches {
            ReleaseMatch::Identity => "same release".to_string(),
            ReleaseMatch::Version => "same version".to_string(),
            ReleaseMatch::Different => format!(
                "replaying under a different release: {} vs {}",
                self.release
                    .recorded
                    .as_ref()
                    .map_or(self.release.recorded_version.as_str(), |r| r
                        .identity
                        .as_str()),
                self.release.running.identity
            ),
        };
        if self.is_identical() {
            return format!(
                "replay of {id} is bitwise identical ({} fields compared, {release})",
                self.compared_fields
            );
        }
        if let Some(error) = &self.replay_error {
            return format!("replay of {id} produced no result ({release}): {error}");
        }
        let first = self.differences.first().map_or_else(String::new, |d| {
            let distance = d.ulps.map_or_else(String::new, |n| format!(", {n} ulp"));
            format!(
                "; first at {}: recorded {} vs replayed {}{distance}",
                if d.pointer.is_empty() {
                    "/"
                } else {
                    &d.pointer
                },
                d.recorded
                    .as_ref()
                    .map_or_else(|| "absent".into(), Value::to_string),
                d.replayed
                    .as_ref()
                    .map_or_else(|| "absent".into(), Value::to_string),
            )
        });
        format!(
            "replay of {id} differs in {} place(s) ({release}){first}",
            self.differences_total
        )
    }
}

/// What replay, the time capsule and the SBOM offer, for the capability
/// document: the commands, the schemas, what is compared and excluded, the
/// identity of this build — and the two things that are not established.
///
/// # Errors
/// As [`release::running`].
pub fn capabilities() -> Result<Value> {
    let running = release::running()?;
    let pointers = |exclusions: &[Exclusion]| -> Vec<String> {
        exclusions.iter().map(|e| e.pointer.clone()).collect()
    };
    Ok(serde_json::json!({
        "commands": ["record", "replay", "capsule refresh", "capsule verify", "sbom"],
        "schemas": {
            "record": RECORD_SCHEMA,
            "report": REPORT_SCHEMA,
            "capsule_index": capsule::INDEX_SCHEMA,
            "capsule_report": capsule::REPORT_SCHEMA,
        },
        "kinds": ["job", "quantum"],
        "inputs": {
            "record": "embeds the resolved request; nothing else needed",
            "result": "names its request by run id only; --request required",
            "store": "--db with --run; a campaign container supplies the request, a result store does not",
        },
        "comparison": COMPARISON,
        "bitwise": true,
        "tolerance": Value::Null,
        "difference_report": "JSON pointer, recorded and replayed value, ulp distance for floats",
        "max_listed_differences": compare::MAX_LISTED,
        "excluded": pointers(&invocation_exclusions()),
        "excluded_across_releases": ["/run/version", "/run/numerical_convention"],
        "driven_by_record": ["memory ceiling", "seed", "determinism tier"],
        "thread_count_recorded": false,
        "exit_codes": {"identical": 0, "different": 20, "refused": 2},
        "refusals": ["replay.request", "replay.schema", "replay.release", "replay.record",
                     "replay.result", "replay.determinism", "replay.memory", "replay.run"],
        "across_releases": "refused naming both releases unless --across-releases",
        "release": running,
        "platform": release::platform(),
        "release_identity": {
            "components": ["version", "numerical_convention", "toolchain", "dependencies"],
            "dependencies": "BLAKE3 over the registry packages of Cargo.lock: name, version, checksum",
            "source_hash": false,
            "in_result_documents": false,
            "carried_by": ["replay record", "capsule index", "replay report", "sbom", "about"],
        },
        "capsule": {
            "layout": "<archive>/<release identity>/<platform>/index.json and one record per entry",
            "same_build_entries": "must replay bitwise",
            "other_entries": "replayed and reported; binding only when marked must_stay_bitwise",
            "refresh": "never overwrites; --replace-unsealed regenerates a development sample; a sealed sample is never rewritten",
        },
        "sbom": {
            "format": "CycloneDX",
            "spec_version": sbom::SPEC_VERSION,
            "scopes": [sbom::Scope::Binary.as_str(), sbom::Scope::Workspace.as_str()],
            "source": "the Cargo.lock compiled into the binary",
            "timestamp": "only from --timestamp or SOURCE_DATE_EPOCH; never the clock",
            "third_party_licences": "NOASSERTION",
            "data_sets": sbom::DATA_SETS.iter().map(|set| set.name).collect::<Vec<_>>(),
            "schema_validated": false,
            "signed": false,
        },
        "earlier_release_binary_replay": false,
        "earlier_release_binary_replay_note": "no release has been cut; the pipeline that archives a release's binary, SBOM and sealed sample is written and has not run",
        "cross_platform_bitwise_established": false,
    }))
}

fn refuse(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("replay.{field}"),
        message: message.into(),
    }
}

fn exclusion(pointer: &str, reason: &str) -> Exclusion {
    Exclusion {
        pointer: pointer.into(),
        reason: reason.into(),
    }
}

/// The members of a job result that describe an invocation and not a
/// calculation: the cache audit's exclusions, by pointer.
fn invocation_exclusions() -> Vec<Exclusion> {
    vec![
        exclusion("/run/wall_seconds", "wall-clock time of one invocation"),
        exclusion(
            "/run/cached",
            "whether one invocation was served from a store",
        ),
        exclusion(
            "/run/intent",
            "the caller's annotation; not part of the request's identity",
        ),
        exclusion(
            "/run/experiment",
            "the caller's annotation; not part of the request's identity",
        ),
        exclusion("/cache_audit", "one invocation's own cache-audit record"),
    ]
}

const NAMES_THE_RELEASE: &str =
    "names the release; across releases the report states both under `release`";

/// A recorded job, taken apart: what [`replay_job`] needs whatever the
/// record came in.
struct JobParts<'a> {
    /// The result document as written.
    recorded: &'a Value,
    /// The request to run.
    request: &'a JobSpec,
    /// The release, platform, request hash and ceiling of a replay record.
    record: Option<&'a Record>,
}

/// How a full release identity relates to the running one.
fn match_identity(
    recorded: &Release,
    running: &Release,
    version: &str,
    numerical_convention: Option<&str>,
) -> Result<(ReleaseMatch, Vec<&'static str>)> {
    recorded.check_consistent()?;
    if recorded.version != version
        || numerical_convention.is_some_and(|c| c != recorded.numerical_convention)
    {
        return Err(refuse(
            "record",
            format!(
                "the record's release block names version {:?} and convention {:?}, but its \
                 result reports {version:?} and {numerical_convention:?}; the record contradicts \
                 itself",
                recorded.version, recorded.numerical_convention
            ),
        ));
    }
    Ok(if recorded == running {
        (ReleaseMatch::Identity, Vec::new())
    } else {
        (ReleaseMatch::Different, running.differs_in(recorded))
    })
}

/// How the version and convention of a bare result relate to the running
/// build's: all a result document says about its release.
fn match_version(
    running: &Release,
    version: &str,
    numerical_convention: Option<&str>,
) -> (ReleaseMatch, Vec<&'static str>) {
    let mut differs = Vec::new();
    if version != running.version {
        differs.push("version");
    }
    if numerical_convention != Some(running.numerical_convention.as_str()) {
        differs.push("numerical_convention");
    }
    if differs.is_empty() {
        (ReleaseMatch::Version, differs)
    } else {
        (ReleaseMatch::Different, differs)
    }
}

/// Compare the recorded release with the running one, refusing a different
/// one unless the caller asked to cross releases.
fn compare_releases(
    recorded: Option<&Release>,
    version: &str,
    numerical_convention: Option<&str>,
    options: Options,
) -> Result<ReleaseComparison> {
    let running = release::running()?;
    let (matches, differs_in) = if let Some(recorded) = recorded {
        match_identity(recorded, &running, version, numerical_convention)?
    } else {
        match_version(&running, version, numerical_convention)
    };
    if matches == ReleaseMatch::Different && !options.across_releases {
        let named = recorded.map_or_else(
            || {
                format!(
                    "qemicore {version} (numerical convention {})",
                    numerical_convention.unwrap_or("not recorded")
                )
            },
            |r| r.identity.clone(),
        );
        return Err(refuse(
            "release",
            format!(
                "replaying under a different release: {named} vs {} (differs in {}). Pass \
                 --across-releases to replay it under this build and report what differs",
                running.identity,
                differs_in.join(", ")
            ),
        ));
    }
    Ok(ReleaseComparison {
        recorded: recorded.cloned(),
        recorded_version: version.to_string(),
        recorded_numerical_convention: numerical_convention.map(str::to_owned),
        running,
        matches,
        differs_in: differs_in.into_iter().map(str::to_owned).collect(),
        across_releases: options.across_releases,
    })
}

/// The context a replay runs under: the caller's cancellation and progress,
/// and the recorded ceiling.
fn recorded_ctx(ctx: &Ctx, limit: u64) -> Result<Ctx> {
    if limit > ctx.memory().limit() {
        return Err(refuse(
            "memory",
            format!(
                "the record ran under a ceiling of {limit} bytes, above this context's {}; a \
                 replay runs under the recorded ceiling, which the result reports and the \
                 comparison includes",
                ctx.memory().limit()
            ),
        ));
    }
    Ok(ctx.clone().with_memory_limit(limit))
}

/// Read a recorded job result as this build's result type, refusing what
/// cannot be replayed whatever its request.
fn read_recorded(recorded: &Value) -> Result<CalcResult> {
    let schema = recorded.get("schema").and_then(Value::as_str);
    if schema != Some(RESULT_SCHEMA) {
        return Err(refuse(
            "schema",
            format!(
                "the recorded result is schema {}; this build reads and writes {RESULT_SCHEMA:?}",
                schema.map_or_else(|| "absent".into(), |s| format!("{s:?}"))
            ),
        ));
    }
    let typed: CalcResult = serde_json::from_value(recorded.clone()).map_err(|e| {
        refuse(
            "result",
            format!("the recorded result does not read as {RESULT_SCHEMA}: {e}"),
        )
    })?;
    if typed.run.id.is_empty() || typed.run.id == "unknown" {
        return Err(refuse(
            "result",
            "the recorded result has no run id: it failed before its request was resolved, so \
             there is no calculation to replay",
        ));
    }
    if typed.run.determinism != STRONG {
        return Err(refuse(
            "determinism",
            format!(
                "the result was recorded under determinism tier {:?}; this build replays \
                 {STRONG:?} only",
                typed.run.determinism
            ),
        ));
    }
    Ok(typed)
}

/// A replay record's own statements about its result, against the result.
fn check_record(record: &Record, typed: &CalcResult) -> Result<()> {
    if !record.request_hash.starts_with(&typed.run.id) {
        return Err(refuse(
            "record",
            format!(
                "the record names request {} but its result reports run id {}; the record \
                 contradicts itself",
                record.request_hash, typed.run.id
            ),
        ));
    }
    if record.memory_limit_bytes != typed.run.memory_limit_bytes {
        return Err(refuse(
            "record",
            format!(
                "the record names a ceiling of {} bytes but its result reports {}; the record \
                 contradicts itself",
                record.memory_limit_bytes, typed.run.memory_limit_bytes
            ),
        ));
    }
    Ok(())
}

/// A report with everything known before the replay runs: the verdict is
/// `different` until a comparison says otherwise.
fn pending(
    kind: Kind,
    request: RequestIdentity,
    release: ReleaseComparison,
    recorded_platform: Option<String>,
    memory_limit_bytes: u64,
) -> Report {
    Report {
        schema: REPORT_SCHEMA.into(),
        verdict: Verdict::Different,
        kind,
        request,
        release,
        recorded_platform,
        running_platform: release::platform(),
        memory_limit_bytes,
        comparison: COMPARISON.into(),
        compared_fields: 0,
        recorded_digest: None,
        replayed_digest: None,
        differences: Vec::new(),
        differences_total: 0,
        excluded: Vec::new(),
        notes: Vec::new(),
        replay_error: None,
    }
}

/// Close a report over what the walk found.
fn conclude(mut report: Report, found: compare::Differences) -> Report {
    report.differences_total = found.total;
    report.differences = found.listed;
    if report.differences_total == 0 {
        report.verdict = Verdict::Identical;
    }
    report
}

/// Whether a request asks for files beside its result.
fn exports_files(spec: &JobSpec) -> bool {
    !spec.task.cubes.is_empty()
        || spec.task.molden
        || spec.task.fchk
        || spec.task.fcidump
        || spec.task.operators.is_some()
        || spec
            .cell
            .as_ref()
            .and_then(|cell| cell.downfold.as_ref())
            .and_then(|downfold| downfold.export.as_ref())
            .is_some_and(|export| !export.is_empty())
}

/// Everything about a job replay that is settled before it runs: the typed
/// record, the resolved request, and the report so far.
struct Prepared {
    typed: CalcResult,
    canonical: JobSpec,
    report: Report,
}

fn prepare_job(parts: &JobParts<'_>, options: Options) -> Result<Prepared> {
    let typed = read_recorded(parts.recorded)?;
    let release = compare_releases(
        parts.record.map(|r| &r.release),
        &typed.run.version,
        typed.run.numerical_convention.as_deref(),
        options,
    )?;
    if let Some(record) = parts.record {
        check_record(record, &typed)?;
    }
    let canonical = crate::settings::canonical_spec(parts.request)?;
    let replayed_hash = canonical.content_hash()?.to_string();
    let recorded_hash = parts
        .record
        .map_or_else(|| typed.run.id.clone(), |r| r.request_hash.clone());
    let same_request = replayed_hash.starts_with(&recorded_hash);
    if !same_request && release.matches != ReleaseMatch::Different {
        return Err(refuse(
            "request",
            format!(
                "the request resolves to {replayed_hash} under this build, and the record names \
                 {recorded_hash}: this is not the request that produced the result. A request \
                 run with --stability, --grid or an export flag is the document those flags \
                 wrote, which `qemicore plan` prints and `qemicore record` embeds"
            ),
        ));
    }
    let across = release.matches == ReleaseMatch::Different;
    let mut report = pending(
        Kind::Job,
        RequestIdentity {
            recorded: recorded_hash.clone(),
            replayed: replayed_hash.clone(),
        },
        release,
        parts.record.map(|r| r.platform.clone()),
        typed.run.memory_limit_bytes,
    );
    report.excluded = invocation_exclusions();
    if across {
        report
            .excluded
            .push(exclusion("/run/version", NAMES_THE_RELEASE));
        report
            .excluded
            .push(exclusion("/run/numerical_convention", NAMES_THE_RELEASE));
    }
    if exports_files(&canonical) {
        report.notes.push(
            "the request exports files; a record does not hold them, and only the result \
             document is compared"
                .to_string(),
        );
    }
    if !same_request {
        report.notes.push(format!(
            "the recorded request resolves to {replayed_hash} under this release, not to the \
             recorded {recorded_hash}: a default or a control changed between the two"
        ));
    }
    Ok(Prepared {
        typed,
        canonical,
        report,
    })
}

fn replay_job(ctx: &Ctx, parts: &JobParts<'_>, options: Options) -> Result<Report> {
    let Prepared {
        typed,
        canonical,
        mut report,
    } = prepare_job(parts, options)?;
    let run_ctx = recorded_ctx(ctx, typed.run.memory_limit_bytes)?;
    let mut replayed = match crate::execute(&run_ctx, &canonical) {
        Ok(result) => result,
        Err(error @ QError::Cancelled { .. }) => return Err(error),
        Err(error) => {
            report.replay_error = Some(error);
            return Ok(report);
        }
    };
    ctx.check_cancelled()?;
    record::clear_invocation(&mut replayed);
    if report.release.matches == ReleaseMatch::Different {
        replayed.run.version.clone_from(&typed.run.version);
        replayed
            .run
            .numerical_convention
            .clone_from(&typed.run.numerical_convention);
    }

    // The verdict's comparator is the cache audit's; see the module docs.
    let audit = crate::store::audit::compare(ctx, &typed, &replayed)?;
    let replayed_value = serde_json::to_value(&replayed).map_err(|e| QError::Internal {
        location: "replay::replay_job".into(),
        message: e.to_string(),
    })?;
    let mut found = compare::Differences::default();
    compare::walk(
        "",
        parts.recorded,
        &replayed_value,
        &report.excluded,
        &mut found,
    );
    for pointer in &audit.differing_fields {
        let name = pointer.trim_start_matches('/');
        found.note(pointer, parts.recorded.get(name), replayed_value.get(name));
    }
    report.compared_fields = audit.compared_fields;
    report.recorded_digest = Some(audit.recorded_digest);
    report.replayed_digest = Some(audit.replayed_digest);
    Ok(conclude(report, found))
}

/// What is settled about a quantum replay before it runs.
fn prepare_quantum(record: &Record, options: Options) -> Result<(crate::quantum::Request, Report)> {
    let schema = record.result.get("schema").and_then(Value::as_str);
    if schema != Some(crate::quantum::RESULT_SCHEMA) {
        return Err(refuse(
            "schema",
            format!(
                "the recorded quantum result is schema {}; this build writes {:?}",
                schema.map_or_else(|| "absent".into(), |s| format!("{s:?}")),
                crate::quantum::RESULT_SCHEMA
            ),
        ));
    }
    let version = record
        .result
        .get("version")
        .and_then(Value::as_str)
        .ok_or_else(|| refuse("result", "the recorded quantum result names no version"))?;
    let release = compare_releases(Some(&record.release), version, None, options)?;
    let recorded_hash = record.result.get("content_hash").and_then(Value::as_str);
    if recorded_hash != Some(record.request_hash.as_str()) {
        return Err(refuse(
            "record",
            format!(
                "the record names request {} but its result reports content hash {}; the record \
                 contradicts itself",
                record.request_hash,
                recorded_hash.unwrap_or("none")
            ),
        ));
    }
    let request: crate::quantum::Request =
        serde_json::from_value(record.request.clone()).map_err(|e| {
            refuse(
                "request",
                format!(
                    "the recorded request does not read as {}: {e}",
                    crate::quantum::REQUEST_SCHEMA
                ),
            )
        })?;
    let across = release.matches == ReleaseMatch::Different;
    let mut report = pending(
        Kind::Quantum,
        RequestIdentity {
            recorded: record.request_hash.clone(),
            replayed: String::new(),
        },
        release,
        Some(record.platform.clone()),
        record.memory_limit_bytes,
    );
    if across {
        report
            .excluded
            .push(exclusion("/version", NAMES_THE_RELEASE));
    }
    Ok((request, report))
}

fn replay_quantum(ctx: &Ctx, record: &Record, options: Options) -> Result<Report> {
    let (request, mut report) = prepare_quantum(record, options)?;
    let run_ctx = recorded_ctx(ctx, record.memory_limit_bytes)?;
    let response = match crate::quantum::execute(&run_ctx, &request) {
        Ok(response) => response,
        Err(error @ QError::Cancelled { .. }) => return Err(error),
        Err(error) => {
            report.replay_error = Some(error);
            return Ok(report);
        }
    };
    ctx.check_cancelled()?;
    report.request.replayed.clone_from(&response.content_hash);
    if response.content_hash != record.request_hash
        && report.release.matches != ReleaseMatch::Different
    {
        return Err(refuse(
            "request",
            format!(
                "the recorded request resolves to {} under this build, and the record names {}: \
                 this is not the request that produced the result",
                response.content_hash, record.request_hash
            ),
        ));
    }
    let replayed = serde_json::to_value(&response).map_err(|e| QError::Internal {
        location: "replay::replay_quantum".into(),
        message: e.to_string(),
    })?;
    let mut found = compare::Differences::default();
    compare::walk("", &record.result, &replayed, &report.excluded, &mut found);
    let members = |value: &Value| value.as_object().map_or(0, serde_json::Map::len);
    report.compared_fields = members(&record.result)
        .max(members(&replayed))
        .saturating_sub(report.excluded.len());
    Ok(conclude(report, found))
}

/// Replay a record.
///
/// # Errors
/// [`QError::InvalidInput`] under `replay.*` for each refusal the module
/// documentation lists, with the reason; [`QError::Cancelled`] if the
/// context is cancelled; what request resolution refuses under this build.
/// A replay that runs and differs is `Ok` with a `different` verdict — a
/// difference is a finding, not a failure to replay.
pub fn of_record(ctx: &Ctx, record: &Record, options: Options) -> Result<Report> {
    ctx.check_cancelled()?;
    if record.schema != RECORD_SCHEMA {
        return Err(refuse(
            "record",
            format!(
                "record schema {:?}; this build reads {RECORD_SCHEMA:?}",
                record.schema
            ),
        ));
    }
    match record.kind {
        Kind::Quantum => replay_quantum(ctx, record, options),
        Kind::Job => {
            let request: JobSpec = serde_json::from_value(record.request.clone()).map_err(|e| {
                refuse(
                    "request",
                    format!("the recorded request does not read as a job under this build: {e}"),
                )
            })?;
            replay_job(
                ctx,
                &JobParts {
                    recorded: &record.result,
                    request: &request,
                    record: Some(record),
                },
                options,
            )
        }
    }
}

/// Replay a bare result document with the request that produced it.
///
/// A `result.json` does not embed its request — it names it by run id — so
/// `request` is required, and its absence is the refusal a user of `replay`
/// meets first. The request is checked against the result's run id before
/// anything runs. A bare result names its release by version and numerical
/// convention only; see [`ReleaseMatch::Version`].
///
/// # Errors
/// As [`of_record`]; `replay.request` when no request is given.
pub fn of_result(
    ctx: &Ctx,
    result_text: &str,
    request: Option<&JobSpec>,
    options: Options,
) -> Result<Report> {
    ctx.check_cancelled()?;
    let recorded: Value = serde_json::from_str(result_text)
        .map_err(|e| refuse("result", format!("the recorded result is not JSON: {e}")))?;
    of_result_value(ctx, &recorded, request, options)
}

fn of_result_value(
    ctx: &Ctx,
    recorded: &Value,
    request: Option<&JobSpec>,
    options: Options,
) -> Result<Report> {
    let Some(request) = request else {
        let id = recorded
            .pointer("/run/id")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        return Err(refuse(
            "request",
            format!(
                "no embedded request: a result document names its request by run id ({id}) and \
                 does not contain it. Give the request (--request), name a campaign container \
                 that holds it (--db with --run), or record runs as replay records with \
                 `qemicore record`"
            ),
        ));
    };
    replay_job(
        ctx,
        &JobParts {
            recorded,
            request,
            record: None,
        },
        options,
    )
}

/// Replay a document of either shape: a replay record, or a bare result with
/// `request`.
///
/// # Errors
/// As [`of_record`] and [`of_result`]; `replay.record` for a document whose
/// `schema` is neither a record's nor a result's.
pub fn of_document(
    ctx: &Ctx,
    text: &str,
    request: Option<&JobSpec>,
    options: Options,
) -> Result<Report> {
    ctx.check_cancelled()?;
    let value: Value = serde_json::from_str(text)
        .map_err(|e| refuse("record", format!("the document is not JSON: {e}")))?;
    match value.get("schema").and_then(Value::as_str) {
        Some(RECORD_SCHEMA) => {
            if request.is_some() {
                return Err(refuse(
                    "request",
                    "a replay record embeds its request; a second one beside it is refused, \
                     since nothing could say which was meant",
                ));
            }
            of_record(ctx, &Record::from_json(text)?, options)
        }
        Some(schema) if schema == crate::quantum::RESULT_SCHEMA => Err(refuse(
            "request",
            "no embedded request: a quantum result carries the identity of its request, with \
             each source text replaced by its digest, and not the request. Record the request \
             with `qemicore record` to replay it",
        )),
        Some(schema) if schema.starts_with("result/") => {
            of_result_value(ctx, &value, request, options)
        }
        other => Err(refuse(
            "record",
            format!(
                "document schema {}; replay reads a replay record ({RECORD_SCHEMA:?}) or a \
                 result ({RESULT_SCHEMA:?})",
                other.map_or_else(|| "absent".into(), |s| format!("{s:?}"))
            ),
        )),
    }
}

/// Replay a finished calculation held in a store or campaign container, by
/// its run id.
///
/// The result is the stored document. The request is `request` when given;
/// otherwise the container's own job table is asked for it, which a campaign
/// has and a plain result store — keyed by request hash, holding results —
/// does not.
///
/// # Errors
/// As [`of_result`]; `replay.run` when the container holds no finished
/// calculation of that id; what opening the container refuses.
pub fn of_stored(
    ctx: &Ctx,
    container: &Path,
    run_id: &str,
    request: Option<&JobSpec>,
    options: Options,
) -> Result<Report> {
    ctx.check_cancelled()?;
    let Some(explained) = crate::query::explain(container, run_id)? else {
        return Err(refuse(
            "run",
            format!(
                "no finished calculation with run id {run_id:?} in {}; `qemicore query --db` \
                 lists them",
                container.display()
            ),
        ));
    };
    let recorded = serde_json::to_value(&explained.result).map_err(|e| QError::Internal {
        location: "replay::of_stored".into(),
        message: e.to_string(),
    })?;
    let held;
    let request = if let Some(request) = request {
        request
    } else {
        held = stored_request(container, &explained.result.run.id)?.ok_or_else(|| {
            refuse(
                "request",
                format!(
                    "no embedded request: {} holds the result of run {} and not its request. A \
                     result store is keyed by the request's hash; only a campaign container \
                     keeps the requests it ran. Give the request (--request)",
                    container.display(),
                    explained.result.run.id
                ),
            )
        })?;
        &held
    };
    replay_job(
        ctx,
        &JobParts {
            recorded: &recorded,
            request,
            record: None,
        },
        options,
    )
}

/// The request a campaign container holds for a run id, if it holds one.
fn stored_request(container: &Path, run_id: &str) -> Result<Option<JobSpec>> {
    use rusqlite::OptionalExtension;
    let campaign = crate::container::sqlite::Campaign::open(container)?;
    let payload: Option<String> = campaign
        .connection()
        .query_row(
            "SELECT payload FROM job
             WHERE spec_hash = ?1 OR substr(spec_hash, 1, 8) = ?1
             ORDER BY id LIMIT 1",
            rusqlite::params![run_id],
            |row| row.get(0),
        )
        .optional()
        .map_err(|e| QError::Io {
            path: container.display().to_string(),
            message: format!("look a request up: {e}"),
        })?;
    payload.map(|text| JobSpec::from_json(&text)).transpose()
}

#[cfg(test)]
mod tests;
