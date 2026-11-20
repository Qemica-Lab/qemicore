//! The time capsule: an archive of replay records by release and platform,
//! and the gate that replays it.
//!
//! # Layout
//!
//! ```text
//! <archive>/<release identity>/<platform>/index.json
//!                                         <entry>.json   one replay record each
//! ```
//!
//! One directory per release identity ([`super::release`]) and, beneath it,
//! one per platform class, because one release has several artifacts and
//! their transcendental functions come from different maths libraries. Each
//! holds a *sample*: a small set of records and an [`Index`] naming the
//! release, the platform and, per entry, the request hash, the result hash
//! and the hash of the record file.
//!
//! # The gate
//!
//! [`verify`] replays every entry of every sample under the running build:
//!
//! - an entry whose sample is **this build's** — same release identity, same
//!   platform — must replay bitwise. A difference is a failure;
//! - any other entry is replayed across releases (or across platforms) and
//!   its differences are **findings**: reported, and a failure only if the
//!   index marks the entry `must_stay_bitwise`.
//!
//! # What this proves today, and what it does not
//!
//! With a single release identity in the archive, the gate proves that the
//! running build reproduces the sample it was recorded with — the same build
//! against itself, later, at any thread count. The determinism gates cover
//! part of that already; what this adds is the archive format, records that
//! outlive the process that made them, and a failure when the numbers move
//! under an unchanged identity.
//!
//! The other half of the time capsule — "CI replays a sample of results from release
//! `N−k` **with that release's binary**" — needs a second thing to exist: an
//! archived binary of an earlier release. There is none, because there has
//! been no release (`release.yml` has never run). When one is cut, the pipeline must keep, per target: the **binary**,
//! its **SBOM** (`qemicore sbom`), and the **sample that binary recorded**
//! (`qemicore capsule refresh --seal`), all under the release tag. A later
//! gate then downloads binary `N−k` and runs `capsule verify` on sample
//! `N−k` *with it*, which is this module's same-build comparison performed
//! by the old executable; and runs the current build over the same sample,
//! which is the cross-release comparison below. Both code paths exist now.
//! Only the first has had anything to run on.
//!
//! # Refresh, and why a sample is sealed
//!
//! [`refresh`] records the sample for the running build into a new directory
//! and refuses to write over one that exists: the archive grows, it is not
//! rewritten. One exception is needed, because the release identity is not a
//! source hash: during development the numbers of an unreleased build can
//! change, deliberately, under an identity that has not moved. A sample that
//! is not `sealed` may therefore be regenerated on request
//! ([`Refresh::replace_unsealed`]), and the change to the committed records
//! is the review. A sealed sample is a release's, and is never rewritten —
//! a build that computes something else is, by that fact, another release,
//! and needs another version or numerical convention to say so.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use serde::{Deserialize, Serialize};

use super::record::{self, Kind, Record};
use super::release::{self, Release};
use super::{Options, Report};

/// The schema of a capsule index.
pub const INDEX_SCHEMA: &str = "qemicore.capsule-index/1";
/// The schema of a capsule report.
pub const REPORT_SCHEMA: &str = "qemicore.capsule-report/1";
/// The file name of a sample's index.
pub const INDEX_FILE: &str = "index.json";

/// One archived record, as its sample's index lists it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// The entry's name: the stem of the request file it was recorded from.
    pub name: String,
    /// The record's file name, beside the index.
    pub file: String,
    /// Which door the request goes through.
    pub kind: Kind,
    /// Full content hash of the resolved request.
    pub request_hash: String,
    /// BLAKE3 of the result document ([`Record::result_hash`]).
    pub result_hash: String,
    /// BLAKE3 of the record file's bytes, line endings normalized.
    pub record_hash: String,
    /// Whether a later release must still reproduce this entry bit for bit.
    /// False when recorded; set by hand, for an entry whose numbers a later
    /// release has promised not to move.
    pub must_stay_bitwise: bool,
}

/// The index of one sample.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Index {
    /// [`INDEX_SCHEMA`].
    pub schema: String,
    /// The build that recorded every entry.
    pub release: Release,
    /// Its platform class.
    pub platform: String,
    /// Whether this is a release's sample, never to be rewritten. See the
    /// module documentation.
    pub sealed: bool,
    /// The entries, by name.
    pub entries: Vec<Entry>,
}

/// A sample read back and checked against its index.
#[derive(Debug, Clone)]
pub struct Sample {
    /// Where it is.
    pub directory: PathBuf,
    /// Its index.
    pub index: Index,
    /// Its records, in the order of [`Index::entries`].
    pub records: Vec<Record>,
}

/// How [`refresh`] treats a sample directory that already exists.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Refresh {
    /// Mark the sample as a release's.
    pub seal: bool,
    /// Regenerate an existing sample that is not sealed.
    pub replace_unsealed: bool,
}

fn refuse(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "capsule".into(),
        message: message.into(),
    }
}

fn io(path: &Path, error: &std::io::Error) -> QError {
    QError::io(path.display().to_string(), error)
}

/// BLAKE3, in hex, of `bytes`: the digest an index lists for a record file
/// and for a result document. Plain bytes in, with no canonicalization — the
/// two zeros of a result are different bytes and so different digests.
#[must_use]
pub fn bytes_hash(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

/// The digest of a record file: [`bytes_hash`] with line endings normalized,
/// so a checkout that converts them does not invalidate an archive.
fn file_hash(text: &str) -> String {
    bytes_hash(text.replace("\r\n", "\n").as_bytes())
}

fn render_index(index: &Index) -> Result<String> {
    serde_json::to_string_pretty(index)
        .map(|text| format!("{text}\n"))
        .map_err(|e| QError::Internal {
            location: "replay::capsule::render_index".into(),
            message: e.to_string(),
        })
}

/// The request files of a directory: every `.json` and `.toml`, by name.
fn request_files(requests: &Path) -> Result<Vec<(String, PathBuf)>> {
    let mut found = Vec::new();
    let mut stems = BTreeSet::new();
    for entry in std::fs::read_dir(requests).map_err(|e| io(requests, &e))? {
        let path = entry.map_err(|e| io(requests, &e))?.path();
        let extension = path.extension().and_then(|e| e.to_str());
        if !matches!(extension, Some("json" | "toml")) || !path.is_file() {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| refuse(format!("{} has no usable name", path.display())))?
            .to_string();
        let plain = stem
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
        if !plain || stem == "index" {
            return Err(refuse(format!(
                "request file {} would name an entry {stem:?}; entry names are lower-case \
                 letters, digits and hyphens, and `index` is taken",
                path.display()
            )));
        }
        if !stems.insert(stem.clone()) {
            return Err(refuse(format!(
                "two request files in {} are named {stem:?}",
                requests.display()
            )));
        }
        found.push((stem, path));
    }
    if found.is_empty() {
        return Err(refuse(format!(
            "{} holds no .json or .toml request to record",
            requests.display()
        )));
    }
    found.sort();
    Ok(found)
}

/// Record every request of `requests` under the running build and write the
/// sample to `<archive>/<release identity>/<platform>/`, returning that
/// directory.
///
/// Everything is computed before anything is written, and the index is
/// written last: a directory with an index is a complete sample.
///
/// # Errors
/// [`QError::InvalidInput`] under `capsule` when the requests directory
/// holds nothing to record or a name that cannot be an entry; when the
/// sample directory exists and is sealed, or exists and
/// [`Refresh::replace_unsealed`] is not set, or exists without a readable
/// index. What recording a request refuses ([`record::document`]), naming
/// the file. [`QError::Io`] for the file system.
pub fn refresh(ctx: &Ctx, requests: &Path, archive: &Path, options: Refresh) -> Result<PathBuf> {
    let running = release::running()?;
    let platform = release::platform();
    let directory = archive.join(&running.identity).join(&platform);
    let mut stale: Vec<PathBuf> = Vec::new();
    if directory.exists() {
        let existing = read_index(&directory)?;
        if existing.sealed {
            return Err(refuse(format!(
                "{} is sealed: it is a release's sample and is never rewritten. A build that \
                 computes different results is a different release — give it a new version or \
                 numerical convention, and its sample a new directory",
                directory.display()
            )));
        }
        if !options.replace_unsealed {
            return Err(refuse(format!(
                "{} already holds this build's sample. Pass --replace-unsealed to regenerate a \
                 development sample; the change to the committed records is the review",
                directory.display()
            )));
        }
        stale = existing
            .entries
            .iter()
            .map(|entry| directory.join(&entry.file))
            .collect();
    }

    let mut records = Vec::new();
    for (name, path) in request_files(requests)? {
        ctx.check_cancelled()?;
        let text = std::fs::read_to_string(&path).map_err(|e| io(&path, &e))?;
        let record = record::document(ctx, &path, &text).map_err(|error| match error {
            cancelled @ QError::Cancelled { .. } => cancelled,
            other => refuse(format!("{} cannot be recorded: {other}", path.display())),
        })?;
        records.push((name, record));
    }
    let (index, files) = render_sample(&running, &platform, options.seal, &records)?;
    write_sample(&directory, &index, &files, &stale)?;
    Ok(directory)
}

/// A sample as the bytes of its index and of each record file, by file name.
pub(super) fn render_sample(
    release: &Release,
    platform: &str,
    sealed: bool,
    records: &[(String, Record)],
) -> Result<(String, Vec<(String, String)>)> {
    let mut entries = Vec::new();
    let mut files = Vec::new();
    for (name, record) in records {
        let rendered = record.to_json()?;
        let file = format!("{name}.json");
        entries.push(Entry {
            name: name.clone(),
            file: file.clone(),
            kind: record.kind,
            request_hash: record.request_hash.clone(),
            result_hash: record.result_hash()?,
            record_hash: file_hash(&rendered),
            must_stay_bitwise: false,
        });
        files.push((file, rendered));
    }
    let index = render_index(&Index {
        schema: INDEX_SCHEMA.into(),
        release: release.clone(),
        platform: platform.to_string(),
        sealed,
        entries,
    })?;
    Ok((index, files))
}

/// Write a rendered sample into `directory`, removing `stale` records of the
/// sample it replaces.
pub(super) fn write_sample(
    directory: &Path,
    index: &str,
    files: &[(String, String)],
    stale: &[PathBuf],
) -> Result<()> {
    std::fs::create_dir_all(directory).map_err(|e| io(directory, &e))?;
    // The old index goes first, so a crash part-way leaves a directory that
    // does not claim to be a sample.
    let index_path = directory.join(INDEX_FILE);
    if index_path.exists() {
        std::fs::remove_file(&index_path).map_err(|e| io(&index_path, &e))?;
    }
    for path in stale {
        if path.exists() {
            std::fs::remove_file(path).map_err(|e| io(path, &e))?;
        }
    }
    for (file, rendered) in files {
        let path = directory.join(file);
        std::fs::write(&path, rendered).map_err(|e| io(&path, &e))?;
    }
    std::fs::write(&index_path, index).map_err(|e| io(&index_path, &e))
}

fn read_index(directory: &Path) -> Result<Index> {
    let path = directory.join(INDEX_FILE);
    let text = std::fs::read_to_string(&path).map_err(|e| {
        refuse(format!(
            "{} is not a capsule sample: its {INDEX_FILE} cannot be read ({e})",
            directory.display()
        ))
    })?;
    let index: Index = serde_json::from_str(&text)
        .map_err(|e| refuse(format!("{} is not a capsule index: {e}", path.display())))?;
    if index.schema != INDEX_SCHEMA {
        return Err(refuse(format!(
            "{} is schema {:?}; this build reads {INDEX_SCHEMA:?}",
            path.display(),
            index.schema
        )));
    }
    Ok(index)
}

/// Read one sample directory and check it against its index: the directory
/// is named for the release and platform the index states, every listed
/// record is present with the bytes, request hash and result hash listed,
/// was made by that release on that platform, and no record is unlisted.
///
/// # Errors
/// [`QError::InvalidInput`] under `capsule`, naming the file and what
/// disagrees.
pub fn load_sample(directory: &Path) -> Result<Sample> {
    let index = read_index(directory)?;
    index.release.check_consistent()?;
    let named = |path: Option<&Path>| {
        path.and_then(Path::file_name)
            .and_then(|n| n.to_str())
            .map(str::to_owned)
    };
    let platform_dir = named(Some(directory));
    let release_dir = named(directory.parent());
    if platform_dir.as_deref() != Some(index.platform.as_str())
        || release_dir.as_deref() != Some(index.release.identity.as_str())
    {
        return Err(refuse(format!(
            "{} is indexed as {}/{}; a sample lives in the directory its index names",
            directory.display(),
            index.release.identity,
            index.platform
        )));
    }
    let mut records = Vec::new();
    let mut listed = BTreeSet::from([INDEX_FILE.to_string()]);
    let mut names = BTreeSet::new();
    for entry in &index.entries {
        let path = directory.join(&entry.file);
        let disagrees = |what: &str| {
            refuse(format!(
                "{}: {what} is not what {INDEX_FILE} lists",
                path.display()
            ))
        };
        if !names.insert(&entry.name) || !listed.insert(entry.file.clone()) {
            return Err(refuse(format!(
                "{} lists {:?} twice",
                directory.join(INDEX_FILE).display(),
                entry.name
            )));
        }
        let text = std::fs::read_to_string(&path).map_err(|e| {
            refuse(format!(
                "{} is listed and cannot be read: {e}",
                path.display()
            ))
        })?;
        if file_hash(&text) != entry.record_hash {
            return Err(disagrees("the record's hash"));
        }
        let record = Record::from_json(&text)?;
        if record.kind != entry.kind {
            return Err(disagrees("the record's kind"));
        }
        if record.request_hash != entry.request_hash {
            return Err(disagrees("the request hash"));
        }
        if record.result_hash()? != entry.result_hash {
            return Err(disagrees("the result hash"));
        }
        if record.release != index.release || record.platform != index.platform {
            return Err(disagrees("the release or platform that made the record"));
        }
        records.push(record);
    }
    for entry in std::fs::read_dir(directory).map_err(|e| io(directory, &e))? {
        let name = entry
            .map_err(|e| io(directory, &e))?
            .file_name()
            .to_string_lossy()
            .into_owned();
        // Dot-files are the file system's own (a desktop's metadata), not the
        // archive's.
        if !name.starts_with('.') && !listed.contains(&name) {
            return Err(refuse(format!(
                "{} holds {name:?}, which its index does not list",
                directory.display()
            )));
        }
    }
    Ok(Sample {
        directory: directory.to_path_buf(),
        index,
        records,
    })
}

fn subdirectories(path: &Path) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(path).map_err(|e| io(path, &e))? {
        let entry = entry.map_err(|e| io(path, &e))?.path();
        if entry.is_dir() {
            found.push(entry);
        }
    }
    found.sort();
    Ok(found)
}

/// Read every sample of an archive, by release identity and then platform.
///
/// # Errors
/// As [`load_sample`]; `capsule` when the archive holds no sample at all, or
/// a release directory holds none.
pub fn load(archive: &Path) -> Result<Vec<Sample>> {
    let mut samples = Vec::new();
    for release_dir in subdirectories(archive)? {
        let platforms = subdirectories(&release_dir)?;
        if platforms.is_empty() {
            return Err(refuse(format!(
                "{} holds no platform sample",
                release_dir.display()
            )));
        }
        for platform_dir in platforms {
            samples.push(load_sample(&platform_dir)?);
        }
    }
    if samples.is_empty() {
        return Err(refuse(format!("{} holds no sample", archive.display())));
    }
    Ok(samples)
}

/// What one entry did when replayed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Outcome {
    /// The release identity of the entry's sample.
    pub release: String,
    /// The platform class of the entry's sample.
    pub platform: String,
    /// The entry's name.
    pub name: String,
    /// Whether the sample is the running build's: same release identity,
    /// same platform. Such an entry must replay bitwise.
    pub same_build: bool,
    /// The index's mark.
    pub must_stay_bitwise: bool,
    /// The replay report; absent when the replay was refused.
    pub report: Option<Report>,
    /// Why the replay was refused, when it was: across releases, a record
    /// this build cannot run is itself a finding.
    pub refusal: Option<QError>,
}

impl Outcome {
    /// Whether the entry replayed bitwise.
    #[must_use]
    pub fn is_identical(&self) -> bool {
        self.report.as_ref().is_some_and(Report::is_identical)
    }

    /// Whether a difference here fails the gate, as opposed to being
    /// reported.
    #[must_use]
    pub fn is_binding(&self) -> bool {
        self.same_build || self.must_stay_bitwise
    }

    /// `<release>/<platform>/<name>`.
    #[must_use]
    pub fn path(&self) -> String {
        format!("{}/{}/{}", self.release, self.platform, self.name)
    }

    /// One line saying what happened.
    #[must_use]
    pub fn summary(&self) -> String {
        match (&self.report, &self.refusal) {
            (Some(report), _) => format!("{}: {}", self.path(), report.summary()),
            (None, Some(refusal)) => format!("{}: not replayable: {refusal}", self.path()),
            (None, None) => format!("{}: not replayed", self.path()),
        }
    }
}

/// The outcome of replaying an archive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CapsuleReport {
    /// [`REPORT_SCHEMA`].
    pub schema: String,
    /// The build that replayed.
    pub running: Release,
    /// Its platform class.
    pub platform: String,
    /// Whether the archive holds a sample of the running release, on any
    /// platform. An archive without one has fallen behind the build.
    pub release_sampled: bool,
    /// Whether the archive holds the running build's own sample, so that at
    /// least one entry was bound to replay bitwise.
    pub build_sampled: bool,
    /// Every entry, by sample and name.
    pub outcomes: Vec<Outcome>,
}

impl CapsuleReport {
    /// The entries that had to replay bitwise and did not.
    #[must_use]
    pub fn failures(&self) -> Vec<&Outcome> {
        self.outcomes
            .iter()
            .filter(|o| o.is_binding() && !o.is_identical())
            .collect()
    }

    /// The entries of other releases or platforms that differ: the
    /// time-capsule findings.
    #[must_use]
    pub fn findings(&self) -> Vec<&Outcome> {
        self.outcomes
            .iter()
            .filter(|o| !o.is_binding() && !o.is_identical())
            .collect()
    }

    /// Whether the gate passes: no entry that had to replay bitwise differs.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.failures().is_empty()
    }

    /// Render the report: pretty-printed, with a trailing newline.
    ///
    /// # Errors
    /// [`QError::Internal`] if serialization fails.
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .map(|text| format!("{text}\n"))
            .map_err(|e| QError::Internal {
                location: "replay::capsule::CapsuleReport::to_json".into(),
                message: e.to_string(),
            })
    }
}

/// Replay every entry of every sample in `archive` under the running build.
///
/// A sample of this build is replayed as-is and must be bitwise identical; a
/// sample of another release is replayed across releases, and of another
/// platform as-is, and what differs is reported. See the module
/// documentation for the rule and for what it proves.
///
/// # Errors
/// As [`load`]: an archive that does not agree with its own indexes is
/// refused before anything is replayed. [`QError::Cancelled`] if the context
/// is cancelled. A replay that is *refused* is an outcome, not an error.
pub fn verify(ctx: &Ctx, archive: &Path) -> Result<CapsuleReport> {
    let samples = load(archive)?;
    let running = release::running()?;
    let platform = release::platform();
    let mut outcomes = Vec::new();
    let mut release_sampled = false;
    let mut build_sampled = false;
    for sample in &samples {
        let same_release = sample.index.release == running;
        let same_build = same_release && sample.index.platform == platform;
        release_sampled |= same_release;
        build_sampled |= same_build && !sample.index.entries.is_empty();
        for (entry, record) in sample.index.entries.iter().zip(&sample.records) {
            ctx.check_cancelled()?;
            let options = Options {
                across_releases: !same_release,
            };
            let (report, refusal) = match super::of_record(ctx, record, options) {
                Ok(report) => (Some(report), None),
                Err(cancelled @ QError::Cancelled { .. }) => return Err(cancelled),
                Err(refusal) => (None, Some(refusal)),
            };
            outcomes.push(Outcome {
                release: sample.index.release.identity.clone(),
                platform: sample.index.platform.clone(),
                name: entry.name.clone(),
                same_build,
                must_stay_bitwise: entry.must_stay_bitwise,
                report,
                refusal,
            });
        }
    }
    Ok(CapsuleReport {
        schema: REPORT_SCHEMA.into(),
        running,
        platform,
        release_sampled,
        build_sampled,
        outcomes,
    })
}
