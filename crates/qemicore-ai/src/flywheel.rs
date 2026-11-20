//! The provenance flywheel, local-first: retrain a learned
//! provider on the runs a user's own store already holds, on the user's own
//! machine, into a new versioned weights file.
//!
//! # What it reads
//!
//! A qemicore SQLite file, through the workflow's public API only:
//!
//! * the campaign's finished jobs, `Campaign::with_status(Done)` with
//!   `Campaign::result` — the job's specification (and so its geometry) and
//!   its result document;
//! * the store's cached results, `query::query` with `origin = "store"` and
//!   `query::explain`, with the resolved specification the store keeps
//!   beside each result (`query::stored_spec`);
//! * the quantum documents the store records (`quantum::store::list` and
//!   `quantum::store::find_recorded`): the overlap estimate's labels are in
//!   `prepare` documents, which are not jobs.
//!
//! Rows are **deduplicated by run id** (the content hash of the resolved
//! specification): a calculation that is both in the campaign and in the
//! store, or was submitted twice, is one run. Quantum documents are
//! deduplicated by their content hash, the latest engine version kept.
//! Failed runs and documents are not read. Everything is then taken in id
//! order, so the result does not depend on the order the store was filled
//! in.
//!
//! The store's identity on every card is [`store_hash`]: the content hash of
//! the sorted list of `(run id, engine version, outcome, total energy bits)`
//! over every finished run, used or not, and `(content hash, engine version,
//! "ok", verb)` over every recorded quantum document (none in a store
//! without one, whose hash is then what it was before documents were read).
//!
//! # What each provider gets from a store
//!
//! **Initial guess** ([`crate::pair_density`]). Read: the job's
//! `mol.{geom, format, charge, mult}`, `method.{method, basis, ecp, nuclei,
//! solvent, smd, xc, functional}`, the absence of `cell`, `product`,
//! `embedding`, `fragmentation`, `answer` and `model`; the result's
//! `plan.level` (what actually ran), `diag.converged`, `energy.scf`, and the
//! absence of `opt`, `irc`, `neb` and `md` (blocks after which the geometry
//! is no longer the input's). A run qualifies when it is a neutral singlet,
//! gas phase, all-electron, nonrelativistic, with an RHF reference
//! (`RHF`, `HF`, `MP2`, `CCSD`, `CCSD(T)`), in a basis the model has. **The
//! store does not hold densities** — no result document carries one — so
//! the converged RHF density is recomputed from the stored geometry by
//! [`crate::pair_density::record`], and kept only when its energy agrees
//! with the stored `energy.scf` within [`ENERGY_AGREEMENT`]: the stored
//! energy is the check that the recomputation is the same calculation. The
//! record keeps `P − P_SAD` as the model's components, its id is the run
//! id. The model's ions and open shells are trained on the engine's own
//! set only: a stored cation, anion or radical is skipped by name.
//!
//! **Overlap** ([`crate::overlap`]). The label is a single-determinant
//! trial's exact ground-state overlap. Read, from each `prepare` document:
//! `data.state.overlap.{determinants, variance, exact.overlap,
//! descriptors.{one_body_levels, two_body_norm}}` and `data.state.{alpha,
//! beta}`. The features are [`crate::overlap::features_from`] of those —
//! the same operations the estimator runs on the Hamiltonian — and the
//! target `−ln p₀`, both read as stored: nothing is recomputed. A document
//! without `descriptors` (written before they were recorded, or of a trial
//! of several determinants) gives none.
//!
//! **Planner** ([`crate::planner`]). The label is a rung's absolute error on
//! a *reaction* energy against the reference rung (`MP2/cc-pV[DT]Z`); one
//! job holds one molecule at one rung, so **no single job carries it**, and
//! no result field is added for it. What a job does carry is enough to form
//! it across jobs: `plan.level` (the rung that ran, whether the contract or
//! the job chose it), `energy.total`, the geometry. For each stored closed-
//! shell neutral molecule `X` the flywheel writes `X`'s hydrogenation to
//! the elements' hydrides — `X + n H₂ → hydrides`, the reaction the planner
//! describes a molecule by ([`crate::planner::molecule_features`]) — and, at
//! every rung with an error model, forms its residual
//! `|ΔE_rung − ΔE_reference|` when every species of it is stored at the
//! rung and at the reference **on one geometry** (the geometry error then
//! cancels, as in the vendored calibration). Of several such geometries of
//! a species the one of lowest geometry hash is taken. The example's id and
//! group are the reaction as written (`H4 -> 2 H2`), so a reaction the
//! calibration already has keeps the calibration's residual. A molecule
//! that is its own hydride (H₂O, CH₄, H₂) gives no reaction.
//!
//! # Retraining
//!
//! [`retrain`] fits the pair-density model on the committed engine records
//! plus the store's, per basis, deduplicated by id, into a model named by a
//! user-chosen version (`v3-local` by default) whose card names the store's
//! hash and run counts. The base's ridges, its fit rule and the classes its
//! benchmark admitted are kept: a store of a few runs is too small to choose
//! or to measure on, and `qemicore train --benchmark` measures the retrained
//! weights' own admissions. A weights file of the version-2 guess
//! (`qemicore.ai.pair-density/1`) is refused by name wherever it is read;
//! there is no loader for it. [`retrain_provider`] does the same for every site:
//! the overlap estimate and each planner rung refit on the committed
//! examples plus the store's (a store example never replaces a
//! committed one), as `v1-local` by default, with
//! [`crate::model::Retrained`] on the weights and the card. Every fit is a
//! fixed sequence of serial solves, so the same store gives the same
//! weights file byte for byte. A provider the store gave no new example is
//! skipped by name ([`train`]). Nothing is sent anywhere; the file is
//! written where the caller says.
//!
//! # What is not here
//!
//! - **Federated sharing** (the optional upstream path: weight updates,
//!   never structures, opt-in aggregation). Out of scope: nothing here opens
//!   a socket, and no update format is defined.
//! - **Export of anonymised examples.** A record carries a geometry, which is
//!   the structure that must not leave the machine; there is no export.
//! - **Benchmarks of retrained weights.** The overlap's probes are not rerun
//!   (empty on the file, and the card says so); `qemicore train --benchmark`
//!   reruns the guess's only.
//! - **Active-space cases.** The learned active-space selector, which was
//!   retrained here from stored natural spaces, was measured not to beat the
//!   natural-orbital rule and was removed on 2026-11-18.
//! - **A planner residual from one job.** See above: the hydrogenation is
//!   formed across stored jobs or not at all.
//! - **`run --store` rows from older stores.** The store keeps the resolved
//!   specification beside each result since 2026-10-19 and those rows are
//!   read like campaign jobs; a row written before then has no geometry and
//!   is skipped by name. A run in the store and in the campaign is read
//!   through the campaign.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use qemicore_common::ctx::Ctx;
use qemicore_common::hash::content_hash;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{CalcResult, Status};
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_workflow::container::sqlite::{Campaign, JobStatus};
use qemicore_workflow::query::{self, Query};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model::{self, Example, Retrained};
use crate::pair_density::{self, PairDensityModel, Provenance, Record};
use crate::{overlap, planner};

/// Schema of the store's content hash.
pub const STORE_HASH_SCHEMA: &str = "qemicore.ai.flywheel.store/1";
/// The version a retrained guess gets when none is named.
pub const DEFAULT_VERSION: &str = "v3-local";
/// The version a retrained overlap estimate or planner gets when none is
/// named: each retrains the site's version 1.
pub const DEFAULT_VERSION_V1: &str = "v1-local";
/// How far a recomputed energy may differ from the stored one, Hartree.
pub const ENERGY_AGREEMENT: f64 = 1e-6;
/// Methods whose `energy.scf` is a closed-shell RHF energy.
pub const RHF_REFERENCE_METHODS: [&str; 5] = ["RHF", "HF", "MP2", "CCSD", "CCSD(T)"];

/// The providers a store can be read for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Provider {
    /// `initial_guess`.
    Guess,
    /// `overlap`.
    Overlap,
    /// `planner`.
    Planner,
}

impl Provider {
    /// Every provider, in site order.
    pub const ALL: [Self; 3] = [Self::Guess, Self::Overlap, Self::Planner];

    /// The site name a job uses (`task.providers.<site>`).
    #[must_use]
    pub fn site(self) -> &'static str {
        match self {
            Self::Guess => "initial_guess",
            Self::Overlap => "overlap",
            Self::Planner => "planner",
        }
    }

    /// The version a retrain is named when the caller names none.
    #[must_use]
    pub fn default_version(self) -> &'static str {
        match self {
            Self::Guess => DEFAULT_VERSION,
            _ => DEFAULT_VERSION_V1,
        }
    }

    /// The weights schema of the site's retrainable model.
    #[must_use]
    pub fn schema(self) -> &'static str {
        match self {
            Self::Guess => pair_density::SCHEMA,
            Self::Overlap => overlap::SCHEMA,
            Self::Planner => planner::SCHEMA,
        }
    }

    /// Parse a site name or its short form (`guess`).
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for any other word.
    pub fn parse(text: &str) -> Result<Self> {
        match text {
            "guess" | "initial_guess" => Ok(Self::Guess),
            "overlap" => Ok(Self::Overlap),
            "planner" => Ok(Self::Planner),
            other => Err(model::invalid(
                "flywheel.provider",
                format!("{other:?} is not a provider: guess, overlap, planner or all"),
            )),
        }
    }

    /// [`Provider::parse`], or every provider for `all`.
    ///
    /// # Errors
    /// As [`Provider::parse`].
    pub fn parse_many(text: &str) -> Result<Vec<Self>> {
        if text == "all" {
            return Ok(Self::ALL.to_vec());
        }
        Ok(vec![Self::parse(text)?])
    }
}

/// One finished run, as the store holds it.
#[derive(Debug, Clone)]
pub struct StoredRun {
    /// The run id.
    pub run_id: String,
    /// `campaign` or `store`: where it was read (the campaign when both).
    pub origin: String,
    /// The job, when the file keeps it (campaign rows only).
    pub spec: Option<JobSpec>,
    /// The result document.
    pub result: CalcResult,
}

/// One quantum document the store records.
#[derive(Debug, Clone)]
pub struct StoredDocument {
    /// The content hash of its resolved request.
    pub id: String,
    /// The engine version that produced it.
    pub version: String,
    /// The verb.
    pub verb: String,
    /// The document; read only for `prepare`.
    pub document: Option<Value>,
}

/// A run or document a provider did not take, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Skip {
    /// The run id (a document's content hash).
    pub run_id: String,
    /// Why it gave no record.
    pub reason: String,
}

/// What one provider's scan found.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderScan {
    /// The site name.
    pub provider: String,
    /// The stored fields read, as paths into the job and result documents.
    pub fields: Vec<String>,
    /// Runs that carry those fields.
    pub candidates: usize,
    /// Training examples formed.
    pub examples: usize,
    /// Runs and documents the examples came from.
    #[serde(default)]
    pub used: usize,
    /// What the examples are, or why none is formed.
    pub note: String,
    /// Candidates that gave no example, and why. The guess's are in
    /// [`Scan::skipped`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped: Vec<Skip>,
}

/// Everything the flywheel read from one store.
#[derive(Debug, Clone)]
pub struct Scan {
    /// [`store_hash`] of the store.
    pub store_hash: String,
    /// Finished runs after deduplication by run id.
    pub runs: usize,
    /// Rows that repeated a run id already read.
    pub duplicates: usize,
    /// Quantum documents after deduplication by content hash.
    pub documents: usize,
    /// The guess records, in run-id order.
    pub records: Vec<Record>,
    /// Runs the guess did not take.
    pub skipped: Vec<Skip>,
    /// The overlap estimate's examples, in document-id order.
    pub overlap: Vec<Example>,
    /// The planner's examples by rung level, each in reaction order.
    pub planner: BTreeMap<String, Vec<Example>>,
    /// One entry per provider scanned, in site order.
    pub providers: Vec<ProviderScan>,
}

impl Scan {
    /// The entry of `provider`, when it was scanned.
    #[must_use]
    pub fn provider(&self, provider: Provider) -> Option<&ProviderScan> {
        self.providers
            .iter()
            .find(|p| p.provider == provider.site())
    }
}

fn io(path: &Path, message: impl Into<String>) -> QError {
    QError::Io {
        path: path.display().to_string(),
        message: message.into(),
    }
}

/// Every finished run in the file at `path`, deduplicated by run id, in
/// run-id order, and how many rows repeated one.
///
/// # Errors
/// [`QError::Io`] when there is no file at `path`; whatever opening the
/// container refuses (a foreign file, a newer schema); a payload this build
/// cannot read.
pub fn read(path: &Path) -> Result<(Vec<StoredRun>, usize)> {
    if !path.is_file() {
        // Opening would create an empty container; reading a store that is
        // not there is a mistake to report, not an empty result.
        return Err(io(path, "no store at this path"));
    }
    let mut runs: BTreeMap<String, StoredRun> = BTreeMap::new();
    let mut duplicates = 0;
    let campaign = Campaign::open(path)?;
    for job in campaign.with_status(JobStatus::Done)? {
        let Some(result) = campaign.result(job.id)? else {
            continue;
        };
        if result.status == Status::Fail {
            continue;
        }
        let run_id = result.run.id.clone();
        if runs.contains_key(&run_id) {
            duplicates += 1;
            continue;
        }
        runs.insert(
            run_id.clone(),
            StoredRun {
                run_id,
                origin: "campaign".into(),
                spec: Some(job.spec),
                result,
            },
        );
    }
    drop(campaign);
    let rows = query::query(
        path,
        &Query {
            origin: Some("store".into()),
            ..Query::default()
        },
    )?;
    for row in rows {
        if row.status == "fail" {
            continue;
        }
        if runs.contains_key(&row.run_id) {
            duplicates += 1;
            continue;
        }
        let Some(found) = query::explain(path, &row.spec_hash)? else {
            continue;
        };
        if found.result.status == Status::Fail {
            continue;
        }
        let run_id = found.result.run.id.clone();
        if runs.contains_key(&run_id) {
            duplicates += 1;
            continue;
        }
        runs.insert(
            run_id.clone(),
            StoredRun {
                run_id,
                origin: "store".into(),
                // Stores written since 2026-10-19 keep the resolved
                // specification beside the result; older rows have none.
                spec: query::stored_spec(path, &row.spec_hash, &row.engine_version)?,
                result: found.result,
            },
        );
    }
    Ok((runs.into_values().collect(), duplicates))
}

/// Every quantum document the file at `path` records with status `ok`, one
/// per content hash (the latest engine version, by its string), in
/// content-hash order; `prepare` documents read whole.
///
/// # Errors
/// As [`read`]; a payload that is not JSON.
pub fn read_documents(path: &Path) -> Result<Vec<StoredDocument>> {
    if !path.is_file() {
        return Err(io(path, "no store at this path"));
    }
    let mut latest: BTreeMap<String, (String, String)> = BTreeMap::new();
    for row in qemicore_workflow::quantum::store::list(path, None)? {
        if row.status != "ok" {
            continue;
        }
        let entry = latest
            .entry(row.spec_hash.clone())
            .or_insert_with(|| (row.engine_version.clone(), row.verb.clone()));
        if row.engine_version > entry.0 {
            *entry = (row.engine_version, row.verb);
        }
    }
    let mut out = Vec::with_capacity(latest.len());
    for (id, (version, verb)) in latest {
        let document = if verb == "prepare" {
            qemicore_workflow::quantum::store::find_recorded(path, &id, &version)?
        } else {
            None
        };
        out.push(StoredDocument {
            id,
            version,
            verb,
            document,
        });
    }
    Ok(out)
}

/// The content hash of a store's finished runs: the sorted list of
/// `(run id, engine version, outcome, total-energy bits)`.
///
/// # Errors
/// As [`content_hash`].
pub fn store_hash(runs: &[StoredRun]) -> Result<String> {
    store_hash_with(runs, &[])
}

/// [`store_hash`] with the store's quantum documents: `(content hash,
/// engine version, "ok", verb)` each, in the same sorted list.
///
/// # Errors
/// As [`content_hash`].
pub fn store_hash_with(runs: &[StoredRun], documents: &[StoredDocument]) -> Result<String> {
    let mut rows: Vec<(String, String, String, String)> = runs
        .iter()
        .map(|run| {
            let outcome = match run.result.status {
                Status::Ok => "ok",
                Status::Warn => "warn",
                Status::Fail => "fail",
            };
            (
                run.run_id.clone(),
                run.result.run.version.clone(),
                outcome.to_owned(),
                format!("{:016x}", run.result.energy.total.to_bits()),
            )
        })
        .collect();
    rows.extend(documents.iter().map(|d| {
        (
            d.id.clone(),
            d.version.clone(),
            "ok".to_owned(),
            d.verb.clone(),
        )
    }));
    rows.sort();
    Ok(content_hash(&rows, STORE_HASH_SCHEMA)?.to_hex())
}

fn molecule_of(spec: &JobSpec) -> Result<Molecule> {
    let format = match spec.mol.format.as_deref() {
        Some(name) => qemicore_mol::io::Format::from_name(name)?,
        None => qemicore_mol::io::Format::classify(&spec.mol.geom)?,
    };
    qemicore_mol::io::parse(&spec.mol.geom, format, spec.mol.charge, spec.mol.mult)
}

const NO_SPEC: &str = "the store keeps no specification for this run (a `run --store` row \
                       written before specifications were stored); no geometry to recompute from";

/// Why `spec` and `result` are not one gas-phase molecule at the geometry
/// the job gave, all-electron and nonrelativistic.
fn single_molecule(spec: &JobSpec, result: &CalcResult) -> std::result::Result<(), String> {
    if spec.cell.is_some()
        || spec.product.is_some()
        || spec.embedding.is_some()
        || spec.fragmentation.is_some()
        || spec.answer.is_some()
        || spec.model.is_some()
    {
        return Err("not a single gas-phase molecule".into());
    }
    if result.opt.is_some() || result.irc.is_some() || result.neb.is_some() || result.md.is_some() {
        return Err("the geometry moved during the run".into());
    }
    let m = &spec.method;
    let solvent = !(m.solvent.is_empty() || m.solvent.eq_ignore_ascii_case("none"));
    if m.ecp.is_some()
        || m.nuclei.is_some()
        || solvent
        || m.smd.is_some()
        || m.smd_solvent.is_some()
    {
        return Err("not an all-electron, gas-phase, nonrelativistic calculation".into());
    }
    Ok(())
}

/// Why `run` cannot give a guess record for a model over `bases`, or the
/// molecule and basis it gives one in.
fn qualifies<'a>(
    run: &StoredRun,
    bases: &'a [String],
) -> std::result::Result<(Molecule, &'a str), String> {
    let Some(spec) = run.spec.as_ref() else {
        return Err(NO_SPEC.into());
    };
    let result = &run.result;
    if spec.cell.is_some()
        || spec.product.is_some()
        || spec.embedding.is_some()
        || spec.fragmentation.is_some()
        || spec.answer.is_some()
        || spec.model.is_some()
    {
        return Err("not a single gas-phase molecule".into());
    }
    let m = &spec.method;
    let solvent = !(m.solvent.is_empty() || m.solvent.eq_ignore_ascii_case("none"));
    if m.ecp.is_some()
        || m.nuclei.is_some()
        || solvent
        || m.smd.is_some()
        || m.smd_solvent.is_some()
        || m.xc.is_some()
        || !m.functional.is_empty()
    {
        return Err("not an all-electron, gas-phase, nonrelativistic RHF reference".into());
    }
    if spec.mol.charge != 0 || spec.mol.mult != 1 {
        return Err("not a neutral singlet".into());
    }
    if result.opt.is_some() || result.irc.is_some() || result.neb.is_some() || result.md.is_some() {
        return Err("the geometry moved during the run".into());
    }
    let mut level = result.plan.level.splitn(2, '/');
    let method = level.next().unwrap_or_default();
    let basis = level.next().unwrap_or_default();
    if !RHF_REFERENCE_METHODS
        .iter()
        .any(|r| r.eq_ignore_ascii_case(method))
    {
        return Err(format!("{method} has no closed-shell RHF reference"));
    }
    let Some(basis) = bases.iter().find(|b| b.eq_ignore_ascii_case(basis)) else {
        return Err(format!("no model for the basis {basis:?}"));
    };
    if !result.diag.converged || !result.energy.scf.is_finite() {
        return Err("the stored SCF did not converge".into());
    }
    let mol = molecule_of(spec).map_err(|e| format!("the stored geometry does not parse: {e}"))?;
    Ok((mol, basis.as_str()))
}

fn scan_guess(ctx: &Ctx, runs: &[StoredRun], bases: &[String]) -> Result<(Vec<Record>, Vec<Skip>)> {
    let mut records = Vec::new();
    let mut skipped = Vec::new();
    for run in runs {
        ctx.check_cancelled()?;
        let (mol, basis) = match qualifies(run, bases) {
            Ok(found) => found,
            Err(reason) => {
                skipped.push(Skip {
                    run_id: run.run_id.clone(),
                    reason,
                });
                continue;
            }
        };
        let record = match pair_density::record(ctx, &run.run_id, "store", &mol, basis) {
            Ok(record) => record,
            Err(QError::ScfNoConvergence { .. }) => {
                skipped.push(Skip {
                    run_id: run.run_id.clone(),
                    reason: "the recomputed SCF did not converge".into(),
                });
                continue;
            }
            Err(other) => return Err(other),
        };
        let stored = run.result.energy.scf;
        if (record.energy - stored).abs() > ENERGY_AGREEMENT {
            skipped.push(Skip {
                run_id: run.run_id.clone(),
                reason: format!(
                    "the recomputed RHF energy {:.10} differs from the stored {stored:.10} \
                     (another Fock build, guess branch or engine)",
                    record.energy
                ),
            });
            continue;
        }
        records.push(record);
    }
    Ok((records, skipped))
}

fn guess_entry(runs: &[StoredRun], records: usize) -> ProviderScan {
    ProviderScan {
        provider: Provider::Guess.site().into(),
        fields: vec![
            "job.mol.{geom, format, charge, mult}".into(),
            "job.method.{method, basis, ecp, nuclei, solvent, smd, smd_solvent, xc, functional}"
                .into(),
            "job.{cell, product, embedding, fragmentation, answer, model} (absent)".into(),
            "result.plan.level".into(),
            "result.diag.converged".into(),
            "result.energy.scf".into(),
            "result.{opt, irc, neb, md} (absent)".into(),
        ],
        candidates: runs.iter().filter(|r| r.spec.is_some()).count(),
        examples: records,
        used: records,
        note: "one record per run: the converged RHF density less SAD, recomputed from the \
               stored geometry and kept when its energy matches the stored energy.scf"
            .into(),
        skipped: Vec::new(),
    }
}

/// The overlap example of one `prepare` document, or why it gives none.
fn overlap_example(document: &Value, id: &str) -> std::result::Result<Example, String> {
    let state = &document["data"]["state"];
    let report = &state["overlap"];
    let Some(p0) = report["exact"]["overlap"]["value"].as_f64() else {
        return Err("no exact overlap: the sector was not diagonalised".into());
    };
    let determinants = report["determinants"].as_u64().unwrap_or(0);
    if determinants != 1 {
        return Err(format!(
            "a trial of {determinants} determinants; the estimator is trained on single \
             determinants"
        ));
    }
    let descriptors = &report["descriptors"];
    let levels: Option<Vec<f64>> = descriptors["one_body_levels"]
        .as_array()
        .and_then(|a| a.iter().map(Value::as_f64).collect());
    let (Some(levels), Some(norm)) = (levels, descriptors["two_body_norm"].as_f64()) else {
        return Err("the document records no descriptors (written before they were)".into());
    };
    let (Some(alpha), Some(beta), Some(variance)) = (
        state["alpha"].as_u64(),
        state["beta"].as_u64(),
        report["variance"]["value"].as_f64(),
    ) else {
        return Err("the document has no sector or variance".into());
    };
    let sector = (
        usize::try_from(alpha).map_err(|e| e.to_string())?,
        usize::try_from(beta).map_err(|e| e.to_string())?,
    );
    let features =
        overlap::features_from(&levels, norm, sector, variance).map_err(|e| e.to_string())?;
    if !(p0.is_finite() && (0.0..=1.0).contains(&p0)) {
        return Err(format!("the stored overlap {p0} is not a probability"));
    }
    let short: String = id.chars().take(8).collect();
    Ok(overlap::store_example(
        id,
        &format!("store:{short}"),
        features,
        p0,
    ))
}

fn scan_overlap(documents: &[StoredDocument]) -> (Vec<Example>, ProviderScan) {
    let mut examples = Vec::new();
    let mut skipped = Vec::new();
    let mut candidates = 0;
    for stored in documents {
        let Some(document) = stored.document.as_ref() else {
            continue;
        };
        if document["data"]["state"]["overlap"].is_null() {
            continue;
        }
        candidates += 1;
        match overlap_example(document, &stored.id) {
            Ok(example) => examples.push(example),
            Err(reason) => skipped.push(Skip {
                run_id: stored.id.clone(),
                reason,
            }),
        }
    }
    let entry = ProviderScan {
        provider: Provider::Overlap.site().into(),
        fields: vec![
            "prepare: data.state.overlap.{determinants, variance, exact.overlap}".into(),
            "prepare: data.state.overlap.descriptors.{one_body_levels, two_body_norm}".into(),
            "prepare: data.state.{alpha, beta}".into(),
        ],
        candidates,
        examples: examples.len(),
        used: examples.len(),
        note: "one example per stored prepare document with an exact overlap of a \
               single-determinant state: the features from the recorded invariants, the \
               target -ln p0, both as stored"
            .into(),
        skipped,
    };
    (examples, entry)
}

/// `counts` written as [`Molecule::formula`] writes a molecule: C, then H,
/// then the rest alphabetically.
fn formula(counts: &BTreeMap<u32, usize>) -> String {
    let symbol = |z: u32| qemicore_mol::element::symbol(z).unwrap_or("X");
    let term = |z: u32, n: usize| {
        if n == 1 {
            symbol(z).to_owned()
        } else {
            format!("{}{n}", symbol(z))
        }
    };
    let mut parts = Vec::new();
    for lead in [6, 1] {
        if let Some(&n) = counts.get(&lead) {
            parts.push(term(lead, n));
        }
    }
    let mut rest: Vec<(&str, usize)> = counts
        .iter()
        .filter(|(z, _)| **z != 6 && **z != 1)
        .map(|(&z, &n)| (symbol(z), n))
        .collect();
    rest.sort_unstable();
    for (sym, n) in rest {
        parts.push(if n == 1 {
            sym.to_owned()
        } else {
            format!("{sym}{n}")
        });
    }
    parts.concat()
}

/// The hydrogenation of the composition `counts`: the reaction as written,
/// the H₂ it consumes (negative: releases), and the hydrides with their
/// coefficients; `None` when it is no reaction or cannot be balanced.
#[allow(
    clippy::type_complexity,
    reason = "one private tuple, named at its only use"
)]
fn hydrogenation(
    counts: &BTreeMap<u32, usize>,
) -> std::result::Result<(String, i64, Vec<(String, usize)>), String> {
    let hydrogens = i64::try_from(counts.get(&1).copied().unwrap_or(0)).unwrap_or(i64::MAX);
    let mut wanted = 0_i64;
    let mut hydrides = Vec::new();
    for (&z, &n) in counts.iter().filter(|(z, _)| **z != 1) {
        let valence = planner::hydride_valence(z)
            .ok_or_else(|| "an element without a hydride valence here".to_owned())?;
        wanted += i64::from(valence) * i64::try_from(n).unwrap_or(i64::MAX);
        let hydride = BTreeMap::from([(z, 1), (1, valence as usize)]);
        hydrides.push((formula(&hydride), n));
    }
    if (wanted - hydrogens) % 2 != 0 {
        return Err("an odd hydrogen count: H2 does not balance the hydrogenation".into());
    }
    let h2 = (wanted - hydrogens) / 2;
    let own = formula(counts);
    if hydrides.len() == 1 && hydrides[0].1 == 1 && h2 == 0 {
        return Err("its own hydride: no reaction".into());
    }
    if hydrides.is_empty() && hydrogens == 2 {
        return Err("H2: no reaction".into());
    }
    let coefficient = |n: i64, what: &str| {
        if n == 1 {
            what.to_owned()
        } else {
            format!("{n} {what}")
        }
    };
    let mut left = vec![own];
    let mut right: Vec<String> = hydrides
        .iter()
        .map(|(f, n)| coefficient(i64::try_from(*n).unwrap_or(i64::MAX), f))
        .collect();
    match h2.cmp(&0) {
        std::cmp::Ordering::Greater => left.push(coefficient(h2, "H2")),
        std::cmp::Ordering::Less => right.push(coefficient(-h2, "H2")),
        std::cmp::Ordering::Equal => {}
    }
    Ok((
        format!("{} -> {}", left.join(" + "), right.join(" + ")),
        h2,
        hydrides,
    ))
}

/// A stored energy of one species: by formula, geometry hash and level.
type Energies = BTreeMap<String, BTreeMap<String, BTreeMap<String, (f64, String)>>>;

/// Why `run` is not a species the planner's reactions can use, or its
/// formula, composition, geometry hash and level.
#[allow(
    clippy::type_complexity,
    reason = "one private tuple, named at its only use"
)]
fn species(
    run: &StoredRun,
    levels: &BTreeSet<String>,
) -> std::result::Result<(String, BTreeMap<u32, usize>, String, String), String> {
    let Some(spec) = run.spec.as_ref() else {
        return Err(NO_SPEC.into());
    };
    let level = &run.result.plan.level;
    if !levels.contains(level) {
        return Err(format!("{level} is not a rung with an error model"));
    }
    single_molecule(spec, &run.result)?;
    if spec.mol.charge != 0 || spec.mol.mult != 1 {
        return Err("not a closed-shell neutral molecule".into());
    }
    if !run.result.energy.total.is_finite() {
        return Err("no finite total energy".into());
    }
    let mol = molecule_of(spec).map_err(|e| format!("the stored geometry does not parse: {e}"))?;
    let mut counts = BTreeMap::new();
    let mut atoms = Vec::with_capacity(mol.atoms.len());
    for atom in &mol.atoms {
        *counts.entry(atom.z).or_insert(0) += 1;
        let p = atom.position;
        atoms.push((atom.z, [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]));
    }
    let geometry = content_hash(&atoms, "qemicore.ai.flywheel.geometry/1")
        .map_err(|e| e.to_string())?
        .to_hex();
    Ok((formula(&counts), counts, geometry, level.clone()))
}

/// `Σ c·E` of `terms` at `level` and at `reference`, each species on the
/// geometry of lowest hash that has both; the runs read; the first species
/// with no such geometry, when one has none.
fn reaction_energies<'a>(
    energies: &Energies,
    terms: &[(f64, &'a str)],
    level: &str,
    reference: &str,
) -> ((f64, f64), Vec<String>, Option<&'a str>) {
    let mut delta = (0.0, 0.0);
    let mut ids = Vec::new();
    for &(c, species) in terms {
        let found = energies.get(species).and_then(|geometries| {
            geometries
                .values()
                .find_map(|by_level| Some((by_level.get(level)?, by_level.get(reference)?)))
        });
        let Some(((at_rung, a), (at_reference, b))) = found else {
            return (delta, ids, Some(species));
        };
        delta.0 += c * at_rung;
        delta.1 += c * at_reference;
        ids.push(a.clone());
        ids.push(b.clone());
    }
    (delta, ids, None)
}

fn scan_planner(
    runs: &[StoredRun],
    base: &planner::PlannerModel,
) -> Result<(BTreeMap<String, Vec<Example>>, ProviderScan)> {
    let reference = planner::reference_level();
    let rungs: Vec<String> = base.rungs.iter().map(|r| r.level.clone()).collect();
    let mut levels: BTreeSet<String> = rungs.iter().cloned().collect();
    levels.insert(reference.clone());
    // Every usable species, by formula, geometry and level; of two runs of
    // one, the lower run id (runs come in run-id order, so the first).
    let mut energies: Energies = BTreeMap::new();
    let mut compositions: BTreeMap<String, BTreeMap<u32, usize>> = BTreeMap::new();
    let mut targets: BTreeMap<(String, String), String> = BTreeMap::new();
    let mut candidates = 0;
    for run in runs {
        let Ok((formula, counts, geometry, level)) = species(run, &levels) else {
            continue;
        };
        candidates += 1;
        energies
            .entry(formula.clone())
            .or_default()
            .entry(geometry)
            .or_default()
            .entry(level.clone())
            .or_insert_with(|| (run.result.energy.total, run.run_id.clone()));
        if level != reference {
            targets
                .entry((formula.clone(), level))
                .or_insert_with(|| run.run_id.clone());
        }
        compositions.insert(formula, counts);
    }
    let mut examples: BTreeMap<String, Vec<Example>> = BTreeMap::new();
    let mut skipped = Vec::new();
    let mut used: BTreeSet<String> = BTreeSet::new();
    for ((formula, level), run_id) in &targets {
        let Some(counts) = compositions.get(formula) else {
            continue;
        };
        let Ok((reaction, h2, hydrides)) = hydrogenation(counts) else {
            continue;
        };
        let mut terms: Vec<(f64, &str)> = vec![(-1.0, formula.as_str())];
        if h2 != 0 {
            terms.push((-(h2 as f64), "H2"));
        }
        for (hydride, n) in &hydrides {
            terms.push((*n as f64, hydride.as_str()));
        }
        let (delta, ids, missing) = reaction_energies(&energies, &terms, level, &reference);
        if let Some(species) = missing {
            skipped.push(Skip {
                run_id: run_id.clone(),
                reason: format!(
                    "the hydrogenation {reaction} at {level}: {species} is not stored at \
                     {level} and at {reference} on one geometry"
                ),
            });
            continue;
        }
        let features = planner::reaction_features(&reaction)?;
        used.extend(ids);
        examples.entry(level.clone()).or_default().push(Example {
            id: reaction.clone(),
            group: reaction,
            features,
            target: (delta.0 - delta.1).abs(),
        });
    }
    let count = examples.values().map(Vec::len).sum();
    let entry = ProviderScan {
        provider: Provider::Planner.site().into(),
        fields: vec![
            "result.plan.level".into(),
            "result.energy.total".into(),
            "job.mol.{geom, format, charge, mult}".into(),
            "job.{cell, product, embedding, fragmentation, answer, model} (absent)".into(),
            "result.{opt, irc, neb, md} (absent)".into(),
        ],
        candidates,
        examples: count,
        used: used.len(),
        note: format!(
            "one example per stored molecule and rung: the absolute residual of its \
             hydrogenation to the elements' hydrides against {reference}, every species stored \
             at both levels on one geometry; no single job carries a reaction residual"
        ),
        skipped,
    };
    Ok((examples, entry))
}

/// Read a store and extract every provider's examples. The guess's
/// recomputes each qualifying run's density (see the module documentation);
/// the cost is one RHF per qualifying run.
///
/// # Errors
/// As [`read`]; SCF and integral failures of a recomputation; cancellation.
pub fn scan(ctx: &Ctx, path: &Path, bases: &[String]) -> Result<Scan> {
    scan_providers(ctx, path, &Provider::ALL, bases)
}

/// [`scan`] for the providers in `which` only: the others are not read and
/// have no entry.
///
/// # Errors
/// As [`scan`]; the committed planner weights failing to load.
pub fn scan_providers(
    ctx: &Ctx,
    path: &Path,
    which: &[Provider],
    bases: &[String],
) -> Result<Scan> {
    let (runs, duplicates) = read(path)?;
    let documents = read_documents(path)?;
    let store_hash = store_hash_with(&runs, &documents)?;
    let mut scan = Scan {
        store_hash,
        runs: runs.len(),
        duplicates,
        documents: documents.len(),
        records: Vec::new(),
        skipped: Vec::new(),
        overlap: Vec::new(),
        planner: BTreeMap::new(),
        providers: Vec::new(),
    };
    for provider in Provider::ALL.into_iter().filter(|p| which.contains(p)) {
        let entry = match provider {
            Provider::Guess => {
                let (records, skipped) = scan_guess(ctx, &runs, bases)?;
                let entry = guess_entry(&runs, records.len());
                scan.records = records;
                scan.skipped = skipped;
                entry
            }
            Provider::Overlap => {
                let (examples, entry) = scan_overlap(&documents);
                scan.overlap = examples;
                entry
            }
            Provider::Planner => {
                let base = planner::LearnedPlanner::committed(ctx)?;
                let (examples, entry) = scan_planner(&runs, base.model())?;
                scan.planner = examples;
                entry
            }
        };
        scan.providers.push(entry);
    }
    Ok(scan)
}

/// Whether `version` may name a retrained model: lower-case letters,
/// digits, `.` and `-`, at most 64 bytes, starting with a letter, and not a
/// version this build ships (`v1`, `v3`) or shipped and dropped (`v2`, the
/// guess before version 3: a file under that name would answer to a name
/// jobs are refused for).
///
/// # Errors
/// [`QError::InvalidInput`] otherwise.
pub fn check_version(version: &str) -> Result<()> {
    let plain = !version.is_empty()
        && version.len() <= 64
        && version.starts_with(|c: char| c.is_ascii_lowercase())
        && version
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '.' || c == '-');
    if !plain {
        return Err(model::invalid(
            "flywheel.version",
            format!(
                "{version:?} is not a version: lower-case letters, digits, '.' and '-', \
                 starting with a letter, at most 64 bytes"
            ),
        ));
    }
    if version == "v1" || version == "v2" || version == pair_density::VERSION {
        return Err(model::invalid(
            "flywheel.version",
            format!("{version:?} names weights a build ships or shipped; choose another"),
        ));
    }
    Ok(())
}

/// Fit the pair-density model on `base`'s engine records plus the scan's,
/// per basis, deduplicated by record id, as `version`
/// ([`pair_density::retrained`]: the base's ridges, rule and admissions are
/// kept, and a basis the store gave no record is not refitted).
///
/// # Errors
/// [`QError::InvalidInput`] for a version [`check_version`] refuses or a
/// scan with no record; fit failures.
pub fn retrain(
    ctx: &Ctx,
    base: &PairDensityModel,
    scan: &Scan,
    version: &str,
) -> Result<PairDensityModel> {
    check_version(version)?;
    if scan.records.is_empty() {
        return Err(model::invalid(
            "flywheel.store",
            format!(
                "none of the store's {} runs gave a guess record; nothing to retrain on",
                scan.runs
            ),
        ));
    }
    pair_density::retrained(
        ctx,
        base,
        version,
        &scan.records,
        Some(Provenance {
            store_hash: scan.store_hash.clone(),
            runs: scan.runs,
            used: scan.records.len(),
        }),
    )
}

/// Read the store at `path`, retrain the guess on the committed engine
/// records plus its runs, and seal the result: the weights file's text, the
/// model and the scan.
///
/// # Errors
/// As [`scan`] and [`retrain`]; the committed weights failing to load.
pub fn train_from_store(
    ctx: &Ctx,
    path: &Path,
    version: &str,
) -> Result<(String, PairDensityModel, Scan)> {
    check_version(version)?;
    let base = pair_density::PairDensityGuess::committed(ctx)?;
    let bases: Vec<String> = base.model().bases.iter().map(|b| b.basis.clone()).collect();
    let scan = scan(ctx, path, &bases)?;
    let model = retrain(ctx, base.model(), &scan, version)?;
    let text = model::seal(&model, pair_density::SCHEMA)?;
    Ok((text, model, scan))
}

/// One provider's retrained weights.
#[derive(Debug, Clone)]
pub struct Trained {
    /// The site.
    pub provider: Provider,
    /// The version, `learned:<version>` to a job.
    pub version: String,
    /// The sealed weights file's text.
    pub text: String,
    /// The weights' content hash, as the card states it.
    pub weights_hash: String,
    /// Examples (guess: records) the store added.
    pub examples: usize,
    /// Runs and documents they came from.
    pub used: usize,
}

impl Trained {
    /// The name a job gives it.
    #[must_use]
    pub fn name(&self) -> String {
        format!("learned:{}", self.version)
    }
}

fn retrained(scan: &Scan, provider: Provider, version: &str, examples: usize) -> Retrained {
    let total = match provider {
        Provider::Overlap => scan.documents,
        _ => scan.runs,
    };
    Retrained {
        version: version.to_owned(),
        store_hash: scan.store_hash.clone(),
        runs: total,
        used: scan.provider(provider).map_or(0, |p| p.used),
        examples,
    }
}

/// Retrain `provider` on what `scan` found, as `version`: the committed
/// weights' own data plus the store's, sealed.
///
/// # Errors
/// [`QError::InvalidInput`] for a version [`check_version`] refuses, a
/// provider the scan did not read, or no example the committed set lacks;
/// the committed weights failing to load; fit failures.
pub fn retrain_provider(
    ctx: &Ctx,
    provider: Provider,
    scan: &Scan,
    version: &str,
) -> Result<Trained> {
    check_version(version)?;
    if scan.provider(provider).is_none() {
        return Err(model::invalid(
            "flywheel.provider",
            format!("the scan did not read {}", provider.site()),
        ));
    }
    let none = |what: &str| {
        model::invalid(
            "flywheel.store",
            format!(
                "the store's {} runs and {} documents gave no {what} example; nothing to \
                 retrain on",
                scan.runs, scan.documents
            ),
        )
    };
    let (text, examples) = match provider {
        Provider::Guess => {
            let base = pair_density::PairDensityGuess::committed(ctx)?;
            let model = retrain(ctx, base.model(), scan, version)?;
            (
                model::seal(&model, pair_density::SCHEMA)?,
                scan.records.len(),
            )
        }
        Provider::Overlap => {
            if scan.overlap.is_empty() {
                return Err(none("overlap"));
            }
            let base = overlap::LearnedOverlap::committed(ctx)?;
            let info = retrained(scan, provider, version, scan.overlap.len());
            let model = overlap::retrain(ctx, base.model(), &scan.overlap, info)?;
            (model::seal(&model, overlap::SCHEMA)?, scan.overlap.len())
        }
        Provider::Planner => {
            let count = scan.planner.values().map(Vec::len).sum();
            if count == 0 {
                return Err(none("planner"));
            }
            let base = planner::LearnedPlanner::committed(ctx)?;
            let info = retrained(scan, provider, version, count);
            let model = planner::retrain(ctx, base.model(), &scan.planner, info)?;
            (model::seal(&model, planner::SCHEMA)?, count)
        }
    };
    let weights_hash = sealed_hash(&text)?;
    Ok(Trained {
        provider,
        version: version.to_owned(),
        weights_hash,
        examples,
        used: scan.provider(provider).map_or(0, |p| p.used),
        text,
    })
}

/// The `hash` a sealed file records, which [`model::open`] checks.
fn sealed_hash(text: &str) -> Result<String> {
    let value: Value = serde_json::from_str(text).map_err(|e| QError::Internal {
        location: "ai::flywheel".into(),
        message: e.to_string(),
    })?;
    value["hash"]
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| QError::Internal {
            location: "ai::flywheel".into(),
            message: "a sealed file without its hash".into(),
        })
}

/// What [`train`] did for each provider asked for.
#[derive(Debug, Clone)]
pub struct Retraining {
    /// What the store gave.
    pub scan: Scan,
    /// The providers retrained, in site order.
    pub trained: Vec<Trained>,
    /// The providers not retrained, with the refusal: no example the
    /// committed set lacks, or a fit the examples do not support.
    pub skipped: Vec<(Provider, String)>,
}

/// Read the store at `path` for `which` and retrain each, as `version` or
/// each provider's [`Provider::default_version`]. A provider the store gave
/// too little for is skipped by name; the others are retrained.
///
/// # Errors
/// As [`scan_providers`]; a version [`check_version`] refuses; a failure of
/// a retrain that is not a refusal of the data.
pub fn train(
    ctx: &Ctx,
    path: &Path,
    which: &[Provider],
    version: Option<&str>,
) -> Result<Retraining> {
    if let Some(version) = version {
        check_version(version)?;
    }
    let bases: Vec<String> = if which.contains(&Provider::Guess) {
        let base = pair_density::PairDensityGuess::committed(ctx)?;
        base.model().bases.iter().map(|b| b.basis.clone()).collect()
    } else {
        Vec::new()
    };
    let scan = scan_providers(ctx, path, which, &bases)?;
    let mut trained = Vec::new();
    let mut skipped = Vec::new();
    for provider in Provider::ALL.into_iter().filter(|p| which.contains(p)) {
        let version = version.unwrap_or(provider.default_version());
        match retrain_provider(ctx, provider, &scan, version) {
            Ok(done) => trained.push(done),
            Err(QError::InvalidInput { message, .. }) => skipped.push((provider, message)),
            Err(other) => return Err(other),
        }
    }
    Ok(Retraining {
        scan,
        trained,
        skipped,
    })
}
