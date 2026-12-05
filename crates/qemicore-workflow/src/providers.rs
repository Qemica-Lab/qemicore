//! Who decides a job's adaptive steps: providers injected into a run.
//!
//! Four steps sit behind traits a model may implement, each with a
//! deterministic default every job takes unless it names another provider in
//! `task.providers`: the SCF's starting density
//! (`qemicore_scf::guess::provider::InitialGuessProvider`), the orbitals of an
//! active space (`qemicore_corr::active::selector::ActiveSpaceSelector`), the
//! overlap of a trial state with the ground state
//! (`qemicore_stateprep::overlap::estimator::OverlapEstimator`) and the level
//! a job runs at ([`crate::planner::WorkflowPlanner`]). [`Providers`] is one
//! of each, by name; [`crate::execute_with`] runs a job with them, and each
//! decision goes through its site's `recorded` function — the never-worse
//! check with the deterministic fallback — and lands, recorded, in the
//! result's `decisions` block.
//!
//! # Names, and why this crate holds none
//!
//! A job names its providers (`"learned:v1"`); this crate takes them as trait
//! objects and never resolves a name. The learned providers live in
//! `qemicore-ai`, which sits above this crate, so the name → provider table
//! is a [`Registry`] that an entry point above both supplies — the `qemicore`
//! facade's, which the CLI and the served interface install. A provider
//! injected directly (a Python object, an agent's proposal on the served
//! interface) is named `external:<id>@<version>` from its identity, and the
//! entry point writes that name into the job before it is hashed: whoever
//! decided is part of the job, so a job that names a provider and one that
//! does not are two jobs with two run ids, and a cache never serves one for
//! the other.
//!
//! A job that names a provider its entry point did not inject is refused by
//! name, never run on the default: a decision the caller asked to delegate
//! and the engine took itself would be a result that misstates its own
//! provenance.
//!
//! # Where each site is decided
//!
//! - **initial_guess**: the reference SCF of a fixed-geometry molecular job
//!   (`task.prop` = `energy` or `resource`) on the ordinary route —
//!   RHF, UHF and ROHF, with or without a functional — through
//!   `qemicore_scf::guess::guided`, which reruns from the deterministic start
//!   when an accepted proposal's SCF does not converge. Every other SCF a job
//!   would run (displaced geometries, ladder rungs, a gas-phase reference)
//!   would start from the default unseen, so those jobs are refused.
//! - **active_space**: the closed-shell active space a resource estimate or
//!   a multireference energy selects (`task.active_space`).
//! - **planner**: the job's level, for a job on the ordinary route, before
//!   anything is resolved: an accepted proposal's spec is what runs, under
//!   the job's provider names.
//! - **overlap**: no job analyses a trial state's overlap; the quantum
//!   `prepare` document does, by `overlap.provider`, through
//!   [`crate::quantum::execute_with`]. A job naming it is refused.
//!
//! A named site the run never consulted is an error, not a quiet default.
//!
//! # How the providers reach the sites
//!
//! On the running thread, for the duration of one entry call: a scope
//! installed by [`crate::execute_with`] and its siblings and read at each
//! site. The execution context is not the carrier because its size is part
//! of memory pricing and pinned; an argument through every route of the
//! executor would touch every route to serve the few that consult a
//! provider. Every site that reads the scope runs on the thread that
//! installed it — the routes that would run a job's SCFs elsewhere are the
//! ones refused above — and the scope is restored on exit, panics included.
//!
//! # What is not here
//!
//! - **Graphs and campaigns.** A step or a queued job naming a provider is
//!   refused: neither runner installs providers.
//! - **A cache-audit replay of a planner decision.** A planner decides
//!   before the job is resolved; the audit recomputes the resolved job, so
//!   `--verify-cache` refuses a job naming a planner.

use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::record::{DecisionRecord, DecisionSite, ProviderIdentity};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::providers::{
    DEFAULT_PROVIDER, EXTERNAL_PREFIX, ProvidersSpec, SITES, well_formed,
};
use qemicore_common::schema::result::CalcResult;
use qemicore_common::{QError, Result};
use qemicore_corr::active::selector::ActiveSpaceSelector;
use qemicore_scf::guess::provider::InitialGuessProvider;
use qemicore_stateprep::overlap::estimator::OverlapEstimator;
use serde_json::{Value, json};

use crate::planner::WorkflowPlanner;

/// A provider and the name a job knows it by.
pub struct Named<T: ?Sized> {
    name: String,
    provider: Arc<T>,
    /// The hash of weights read from a file at run time, which the name
    /// alone does not identify; folded into the cache key.
    weights_hash: Option<String>,
}

impl<T: ?Sized> Clone for Named<T> {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            provider: Arc::clone(&self.provider),
            weights_hash: self.weights_hash.clone(),
        }
    }
}

impl<T: ?Sized> std::fmt::Debug for Named<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Named")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl<T: ?Sized> Named<T> {
    /// `provider` under `name`: `learned:<version>` or
    /// `external:<id>`, as a registry or an entry point spells it.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a name that is not well formed, or that
    /// is the default's: the default is no provider at all.
    pub fn new(name: impl Into<String>, provider: Arc<T>) -> Result<Self> {
        let name = name.into();
        if !well_formed(&name) || name == DEFAULT_PROVIDER {
            return Err(QError::InvalidInput {
                field: "providers".into(),
                message: format!(
                    "{name:?} is not a provider name: `learned:<version>` or \
                     `external:<id>@<version>`, printable and at most 256 bytes"
                ),
            });
        }
        Ok(Self {
            name,
            provider,
            weights_hash: None,
        })
    }

    /// The same provider, its weights named by `hash`: weights an entry
    /// point read from a file (a locally retrained model), which two files
    /// of one version do not share. A job run under it is cached under a
    /// key that folds the hash in ([`crate::store::CacheKey::of`]); the run
    /// id, which is the job's, does not change.
    #[must_use]
    pub fn with_weights_hash(mut self, hash: impl Into<String>) -> Self {
        self.weights_hash = Some(hash.into());
        self
    }

    /// The weights' hash, when the provider was built from a file.
    #[must_use]
    pub fn weights_hash(&self) -> Option<&str> {
        self.weights_hash.as_deref()
    }

    /// The name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The provider.
    #[must_use]
    pub fn provider(&self) -> &Arc<T> {
        &self.provider
    }
}

/// The name an injected provider is written into a job under:
/// `external:<id>@<version>`.
#[must_use]
pub fn external_name(identity: &ProviderIdentity) -> String {
    format!("{EXTERNAL_PREFIX}{}@{}", identity.id, identity.version)
}

/// One provider per decision site; `None` is the deterministic default.
#[derive(Clone, Default)]
pub struct Providers {
    /// The SCF's starting density.
    pub initial_guess: Option<Named<dyn InitialGuessProvider>>,
    /// The orbitals of an active space.
    pub active_space: Option<Named<dyn ActiveSpaceSelector>>,
    /// The overlap of a trial state with the ground state.
    pub overlap: Option<Named<dyn OverlapEstimator>>,
    /// The level a job runs at.
    pub planner: Option<Named<dyn WorkflowPlanner>>,
}

impl std::fmt::Debug for Providers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Providers")
            .field("names", &self.names())
            .finish()
    }
}

impl Providers {
    /// Every site on its deterministic default.
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// Whether no site has a provider.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.names().is_default()
    }

    /// The names of the providers held, as a job spells them.
    #[must_use]
    pub fn names(&self) -> ProvidersSpec {
        ProvidersSpec {
            initial_guess: self.initial_guess.as_ref().map(|n| n.name.clone()),
            active_space: self.active_space.as_ref().map(|n| n.name.clone()),
            overlap: self.overlap.as_ref().map(|n| n.name.clone()),
            planner: self.planner.as_ref().map(|n| n.name.clone()),
        }
    }

    /// These providers, with `other`'s in every site `other` fills.
    #[must_use]
    pub fn merged(mut self, other: Self) -> Self {
        if other.initial_guess.is_some() {
            self.initial_guess = other.initial_guess;
        }
        if other.active_space.is_some() {
            self.active_space = other.active_space;
        }
        if other.overlap.is_some() {
            self.overlap = other.overlap;
        }
        if other.planner.is_some() {
            self.planner = other.planner;
        }
        self
    }
}

/// Names to providers: the table an entry point above this crate supplies
/// (the `qemicore` facade's holds the learned providers of `qemicore-ai`).
pub trait Registry: Send + Sync {
    /// The providers `names` names, each under its name; the default and
    /// absent sites stay `None`.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for a name this registry does not hold; a
    /// provider's own failure to load.
    fn resolve(&self, ctx: &Ctx, names: &ProvidersSpec) -> Result<Providers>;

    /// What it holds, per site, for the capability document.
    fn catalogue(&self) -> Value;
}

/// A registry that resolves the default and nothing else.
#[derive(Debug, Clone, Copy, Default)]
pub struct DefaultsOnly;

impl Registry for DefaultsOnly {
    fn resolve(&self, _ctx: &Ctx, names: &ProvidersSpec) -> Result<Providers> {
        match names.named().first() {
            None => Ok(Providers::none()),
            Some((site, name)) => Err(unregistered(site, name)),
        }
    }

    fn catalogue(&self) -> Value {
        json!(
            SITES
                .iter()
                .map(|s| (s.to_string(), json!([DEFAULT_PROVIDER])))
                .collect::<serde_json::Map<_, _>>()
        )
    }
}

fn unregistered(site: &str, name: &str) -> QError {
    QError::Unsupported {
        what: format!("task.providers.{site} = {name:?}: no such provider at this entry point"),
        hint: Some(
            "`qemicore run --provider`, the served interface and the `qemicore` facade resolve \
             the learned providers of the build; a library caller injects a provider with \
             qemicore_workflow::execute_with; `capabilities` lists the providers per site"
                .into(),
        ),
    }
}

// ───────────────────────────── the scope ─────────────────────────────

/// The providers of one entry call and the decisions taken under them.
struct Active {
    providers: Providers,
    records: Mutex<Vec<DecisionRecord>>,
}

thread_local! {
    static CURRENT: RefCell<Option<Arc<Active>>> = const { RefCell::new(None) };
}

/// The providers installed on this thread until dropped; the previous
/// scope, if any, is restored then.
struct Scope {
    previous: Option<Arc<Active>>,
}

impl Scope {
    fn install(providers: Providers) -> Self {
        let active = Arc::new(Active {
            providers,
            records: Mutex::new(Vec::new()),
        });
        let previous = CURRENT.with(|slot| slot.replace(Some(active)));
        Self { previous }
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let previous = self.previous.take();
        CURRENT.with(|slot| {
            slot.replace(previous);
        });
    }
}

fn current() -> Option<Arc<Active>> {
    CURRENT.with(|slot| slot.borrow().clone())
}

/// The installed providers built from weight files, as `(site, name,
/// weights hash)` in site order: what the cache key folds in. Empty without
/// a scope or with built-in providers only.
pub(crate) fn cache_salt() -> Vec<(&'static str, String, String)> {
    let Some(active) = current() else {
        return Vec::new();
    };
    let p = &active.providers;
    let mut out = Vec::new();
    let mut add = |site: &'static str, name: Option<&str>, hash: Option<&str>| {
        if let (Some(name), Some(hash)) = (name, hash) {
            out.push((site, name.to_owned(), hash.to_owned()));
        }
    };
    add(
        "initial_guess",
        p.initial_guess.as_ref().map(Named::name),
        p.initial_guess.as_ref().and_then(Named::weights_hash),
    );
    add(
        "active_space",
        p.active_space.as_ref().map(Named::name),
        p.active_space.as_ref().and_then(Named::weights_hash),
    );
    add(
        "overlap",
        p.overlap.as_ref().map(Named::name),
        p.overlap.as_ref().and_then(Named::weights_hash),
    );
    add(
        "planner",
        p.planner.as_ref().map(Named::name),
        p.planner.as_ref().and_then(Named::weights_hash),
    );
    out
}

/// Keep a decision for the result.
pub(crate) fn record(record: DecisionRecord) {
    if let Some(active) = current()
        && let Ok(mut records) = active.records.lock()
    {
        records.push(record);
    }
}

/// The installed initial-guess provider.
pub(crate) fn initial_guess() -> Option<Arc<dyn InitialGuessProvider>> {
    current().and_then(|a| {
        a.providers
            .initial_guess
            .as_ref()
            .map(|n| Arc::clone(&n.provider))
    })
}

/// The installed active-space selector.
pub(crate) fn active_space() -> Option<Arc<dyn ActiveSpaceSelector>> {
    current().and_then(|a| {
        a.providers
            .active_space
            .as_ref()
            .map(|n| Arc::clone(&n.provider))
    })
}

/// The installed overlap estimator, when it carries `name`.
pub(crate) fn overlap(name: &str) -> Option<Arc<dyn OverlapEstimator>> {
    current().and_then(|a| {
        a.providers
            .overlap
            .as_ref()
            .filter(|n| n.name == name)
            .map(|n| Arc::clone(&n.provider))
    })
}

/// The decisions taken so far under the installed scope, taken out of it.
pub(crate) fn take_records() -> Vec<DecisionRecord> {
    current()
        .and_then(|a| a.records.lock().ok().map(|mut r| std::mem::take(&mut *r)))
        .unwrap_or_default()
}

// ───────────────────────────── entry ─────────────────────────────

/// Run `body` on `spec` with `providers` installed: their names written into
/// the job first, the planner consulted before anything is resolved.
///
/// # Errors
/// [`QError::InvalidInput`] when the job names another provider for a site
/// than the one injected; the planner's own refusal; `body`'s.
pub(crate) fn run<T>(
    ctx: &Ctx,
    spec: &JobSpec,
    providers: &Providers,
    body: impl FnOnce(&Ctx, &JobSpec) -> Result<T>,
) -> Result<T> {
    if providers.is_empty() {
        return body(ctx, spec);
    }
    let mut spec = spec.clone();
    name_into(&mut spec, providers)?;
    scoped(providers, || {
        let spec = decide_plan(ctx, &spec, providers)?;
        body(ctx, &spec)
    })
}

/// Run `body` with `providers` installed on this thread, the previous
/// scope restored after.
pub(crate) fn scoped<T>(providers: &Providers, body: impl FnOnce() -> T) -> T {
    if providers.is_empty() {
        return body();
    }
    let _scope = Scope::install(providers.clone());
    body()
}

/// Write the injected providers' names into the job, refusing a job that
/// names another provider for the same site.
///
/// # Errors
/// [`QError::InvalidInput`] naming the site.
pub fn name_into(spec: &mut JobSpec, providers: &Providers) -> Result<()> {
    let given = providers.names();
    if given.is_default() {
        return Ok(());
    }
    let names = spec
        .task
        .providers
        .get_or_insert_with(ProvidersSpec::default);
    for site in SITES {
        let Some(injected) = given.get(site) else {
            continue;
        };
        let Some(slot) = names.slot(site) else {
            continue;
        };
        match slot.as_deref() {
            None | Some(DEFAULT_PROVIDER) => *slot = Some(injected.to_owned()),
            Some(named) if named == injected => {}
            Some(named) => {
                return Err(QError::InvalidInput {
                    field: format!("task.providers.{site}"),
                    message: format!(
                        "the job names {named:?} and the provider injected for it is \
                         {injected:?}"
                    ),
                });
            }
        }
    }
    Ok(())
}

/// The planner's decision on `spec`, when one is installed: the spec an
/// accepted proposal runs, or `spec` itself, with the record kept.
fn decide_plan(ctx: &Ctx, spec: &JobSpec, providers: &Providers) -> Result<JobSpec> {
    let (decided, decision) = decided(ctx, spec, providers)?;
    if let Some(decision) = decision {
        record(decision);
    }
    Ok(decided)
}

/// What a job will run under `providers`, without running it: the injected
/// names written into the job, the planner (when there is one) consulted
/// through [`crate::planner::recorded`], and the spec that will run — an
/// accepted proposal's, pinned at its level, or the job itself — with the
/// decision record. What [`crate::execute_with`] runs, for a caller that
/// plans or prices first.
///
/// # Errors
/// As [`name_into`] and [`crate::planner::recorded`].
pub fn decide(
    ctx: &Ctx,
    spec: &JobSpec,
    providers: &Providers,
) -> Result<(JobSpec, Option<DecisionRecord>)> {
    let mut named = spec.clone();
    name_into(&mut named, providers)?;
    decided(ctx, &named, providers)
}

fn decided(
    ctx: &Ctx,
    spec: &JobSpec,
    providers: &Providers,
) -> Result<(JobSpec, Option<DecisionRecord>)> {
    let Some(planner) = providers.planner.as_ref() else {
        return Ok((spec.clone(), None));
    };
    validate_request(spec)?;
    let (plan, decision) = crate::planner::recorded(ctx, &*planner.provider, spec)?.into_parts();
    let accepted = matches!(
        decision.outcome,
        qemicore_common::provenance::record::Outcome::Accepted
    ) && decision.deterministic.as_ref() != Some(&decision.decision);
    if !accepted {
        return Ok((spec.clone(), Some(decision)));
    }
    // The proposal's canonical spec, pinned at the level chosen, under the
    // job's own provider names and caller annotations.
    let mut decided = plan.spec;
    decided.task.providers.clone_from(&spec.task.providers);
    decided.task.intent.clone_from(&spec.task.intent);
    decided.task.experiment.clone_from(&spec.task.experiment);
    Ok((decided, Some(decision)))
}

// ───────────────────────────── the sites ─────────────────────────────

/// The reference RHF of a job: `rhf::run_with`, or the guided driver when an
/// initial-guess provider is installed, its records kept.
pub(crate) fn rhf(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &qemicore_basis::BasisSet,
    engine: &dyn qemicore_ints::IntegralEngine,
    settings: qemicore_scf::ScfSettings,
    term: Option<&dyn qemicore_scf::fock::FockContribution>,
) -> Result<qemicore_scf::rhf::RhfResult> {
    match initial_guess() {
        None => qemicore_scf::rhf::run_with(ctx, mol, basis, engine, settings, term),
        Some(provider) => Ok(kept(qemicore_scf::guess::guided::rhf(
            ctx, mol, basis, engine, settings, term, &*provider,
        )?)),
    }
}

/// The reference UHF of a job; see [`rhf`].
pub(crate) fn uhf(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &qemicore_basis::BasisSet,
    engine: &dyn qemicore_ints::IntegralEngine,
    settings: qemicore_scf::ScfSettings,
    term: Option<&dyn qemicore_scf::fock::FockContribution>,
) -> Result<qemicore_scf::uhf::UhfResult> {
    match initial_guess() {
        None => qemicore_scf::uhf::run_with(ctx, mol, basis, engine, settings, term),
        Some(provider) => Ok(kept(qemicore_scf::guess::guided::uhf(
            ctx, mol, basis, engine, settings, term, &*provider,
        )?)),
    }
}

/// The reference of a restricted open-shell Kohn–Sham job (ROKS): the ROHF
/// driver with the exchange–correlation term in its two spin operators.
///
/// # Errors
/// [`QError::Unsupported`] with an initial-guess provider, whose guided ROHF
/// start takes no term; and the driver's failures.
pub(crate) fn roks(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &qemicore_basis::BasisSet,
    engine: &dyn qemicore_ints::IntegralEngine,
    settings: qemicore_scf::ScfSettings,
    term: &dyn qemicore_scf::fock::FockContribution,
) -> Result<qemicore_scf::rohf::RohfResult> {
    if initial_guess().is_some() {
        return Err(qemicore_common::QError::Unsupported {
            what: "an initial-guess provider with restricted open-shell Kohn-Sham".into(),
            hint: Some(
                "the guided restricted open-shell start is a Hartree-Fock one and takes no \
                 functional; run without the provider, or the open shell as UHF"
                    .into(),
            ),
        });
    }
    qemicore_scf::rohf::run_with_contribution(
        ctx,
        mol,
        basis,
        engine,
        settings,
        qemicore_scf::rohf::Convention::default(),
        Some(term),
    )
}

/// The reference ROHF of a job; see [`rhf`].
pub(crate) fn rohf(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &qemicore_basis::BasisSet,
    engine: &dyn qemicore_ints::IntegralEngine,
    settings: qemicore_scf::ScfSettings,
) -> Result<qemicore_scf::rohf::RohfResult> {
    match initial_guess() {
        None => qemicore_scf::rohf::run(ctx, mol, basis, engine, settings),
        Some(provider) => Ok(kept(qemicore_scf::guess::guided::rohf(
            ctx, mol, basis, engine, settings, &*provider,
        )?)),
    }
}

fn kept<T>(guided: qemicore_scf::guess::guided::Guided<T>) -> T {
    for decision in guided.records {
        record(decision);
    }
    guided.result
}

// ───────────────────────────── the doors ─────────────────────────────

fn refuse(site: &str, name: &str, why: &str) -> QError {
    QError::Unsupported {
        what: format!("task.providers.{site} = {name:?} on {why}"),
        hint: Some(format!(
            "remove task.providers.{site}, or name \"default\"; {}",
            hint(site)
        )),
    }
}

fn hint(site: &str) -> &'static str {
    match site {
        "initial_guess" => {
            "the SCF's starting density is decided by a provider for a fixed-geometry molecular \
             energy or resource job (task.prop = \"energy\" or \"resource\") on a single basis, \
             without an environment"
        }
        "active_space" => {
            "an active space is selected by a provider for a closed-shell job with \
             task.active_space, task.prop = \"energy\" or \"resource\""
        }
        "overlap" => {
            "no job analyses a trial state's overlap; the quantum prepare document does, by \
             overlap.provider"
        }
        _ => "a planner decides the level of a molecular job on the ordinary route",
    }
}

/// The route-level refusals: a named provider on a job whose route does not
/// consult it. Pure in the spec, so `plan` and `run` refuse alike.
///
/// # Errors
/// [`QError::InvalidInput`] for a name that is not well formed;
/// [`QError::Unsupported`] naming the site and the route.
pub fn validate_request(spec: &JobSpec) -> Result<()> {
    let Some(names) = spec.task.providers.as_ref() else {
        return Ok(());
    };
    for site in SITES {
        if let Some(name) = names.get(site)
            && !well_formed(name)
        {
            return Err(QError::InvalidInput {
                field: format!("task.providers.{site}"),
                message: format!(
                    "{name:?} is not a provider name: \"default\", \"learned:<version>\" or \
                     \"external:<id>@<version>\""
                ),
            });
        }
    }
    let named = names.named();
    let Some((site, name)) = named.first().copied() else {
        return Ok(());
    };
    let route = [
        (
            crate::spectroscopy::requested(spec).is_some(),
            "a magnetic-resonance or spin-orbit job",
        ),
        (
            crate::post_reference::route(spec).is_some(),
            "an MP2-F12, G0W0 or molecular-dynamics job",
        ),
        (
            crate::fragmentation::requested(spec),
            "a quantum-embedding job",
        ),
        (crate::learned_rung::requested(spec), "a learned-rung job"),
        (crate::periodic::requested(spec), "a periodic cell"),
        (crate::x2c::requested(spec), "an X2C job"),
        (crate::ecp::requested(spec), "an ECP job"),
        (crate::interaction::requested(spec), "an interaction job"),
        (crate::answers::requested(spec).is_some(), "an answer job"),
        (
            crate::lattice_model::requested(spec).is_some(),
            "a model-Hamiltonian job",
        ),
        (
            crate::resource_joint::requested(spec)
                || crate::resource_factory_optimization::any_requested(spec),
            "a joint or factory-optimised resource job",
        ),
        (crate::distributed::named(spec), "a distributed job"),
        (
            crate::split_calibration::requested(spec),
            "a split-calibration job",
        ),
        (spec.task.counterpoise.is_some(), "a counterpoise job"),
    ];
    if let Some((_, why)) = route.iter().find(|(hit, _)| *hit) {
        return Err(refuse(site, name, why));
    }
    for (site, name) in named {
        match site {
            "overlap" => return Err(refuse(site, name, "a job")),
            "initial_guess" => door_guess(spec, name)?,
            "active_space" => door_active(spec, name)?,
            _ => {}
        }
    }
    Ok(())
}

fn fixed_geometry(spec: &JobSpec) -> bool {
    matches!(spec.task.prop.as_str(), "energy" | "resource")
}

fn door_guess(spec: &JobSpec, name: &str) -> Result<()> {
    let site = "initial_guess";
    if !fixed_geometry(spec) {
        return Err(refuse(
            site,
            name,
            &format!("task.prop = {:?}", spec.task.prop),
        ));
    }
    if crate::environment::requested(spec) {
        return Err(refuse(site, name, "a job in an environment"));
    }
    if qemicore_basis::auto::ladder::parse(&spec.method.basis)?.is_some() {
        return Err(refuse(site, name, "a basis-set ladder"));
    }
    Ok(())
}

fn door_active(spec: &JobSpec, name: &str) -> Result<()> {
    let site = "active_space";
    if !fixed_geometry(spec) {
        return Err(refuse(
            site,
            name,
            &format!("task.prop = {:?}", spec.task.prop),
        ));
    }
    if spec.task.active_space.is_none() {
        return Err(refuse(site, name, "a job with no task.active_space"));
    }
    if spec.mol.mult != 1 {
        return Err(refuse(site, name, "an open shell"));
    }
    Ok(())
}

/// The run's admission: every named provider spelled well, consulted by
/// the job's route, and installed under its name.
///
/// # Errors
/// As [`validate_request`]; [`QError::Unsupported`] for a named provider
/// with none installed under that name.
pub(crate) fn admit(spec: &JobSpec) -> Result<()> {
    validate_request(spec)?;
    let Some(names) = spec.task.providers.as_ref() else {
        return Ok(());
    };
    let installed = current().map(|a| a.providers.names()).unwrap_or_default();
    for (site, name) in names.named() {
        if installed.get(site) != Some(name) {
            return Err(unregistered(site, name));
        }
    }
    Ok(())
}

/// The decisions of a finished run, onto its result; a named site the run
/// never consulted is an error.
///
/// # Errors
/// [`QError::Internal`] for a named site with no decision on a run that
/// did not fail.
pub(crate) fn attach(spec: &JobSpec, result: &mut CalcResult) -> Result<()> {
    let Some(names) = spec.task.providers.as_ref() else {
        return Ok(());
    };
    let named = names.named();
    if named.is_empty() {
        return Ok(());
    }
    result.decisions = take_records();
    if result.error.is_some() {
        return Ok(());
    }
    for (site, name) in named {
        let wanted = match site {
            "initial_guess" => DecisionSite::InitialGuess,
            "active_space" => DecisionSite::ActiveSpace,
            "overlap" => DecisionSite::Overlap,
            _ => DecisionSite::WorkflowPlan,
        };
        if !result.decisions.iter().any(|d| d.site == wanted) {
            return Err(QError::Internal {
                location: "providers::attach".into(),
                message: format!(
                    "task.providers.{site} = {name:?} was admitted and the route the job took \
                     never consulted it"
                ),
            });
        }
    }
    Ok(())
}

/// `spec` with a `task.providers` block that names only defaults removed,
/// so every route — not only those that canonicalize through [`canonical`] —
/// sees and hashes the job a block of defaults means.
#[must_use]
pub(crate) fn normalized(spec: &JobSpec) -> std::borrow::Cow<'_, JobSpec> {
    match spec.task.providers.as_ref() {
        Some(names) if names.is_default() => {
            let mut owned = spec.clone();
            owned.task.providers = None;
            std::borrow::Cow::Owned(owned)
        }
        _ => std::borrow::Cow::Borrowed(spec),
    }
}

/// Canonicalize `task.providers` for the identity: the default spelled out
/// is written back as absence, and an empty block disappears.
pub(crate) fn canonical(spec: &mut JobSpec) {
    if let Some(names) = spec.task.providers.as_mut() {
        for site in SITES {
            if let Some(slot) = names.slot(site)
                && slot.as_deref() == Some(DEFAULT_PROVIDER)
            {
                *slot = None;
            }
        }
        if *names == ProvidersSpec::default() {
            spec.task.providers = None;
        }
    }
}

/// The ways through a refusal of a provider the job names: the site's
/// member dropped, which runs the deterministic default, and for a provider
/// no entry point installed, the entry points that resolve one.
pub(crate) fn remediation(
    error: &QError,
    spec: &JobSpec,
) -> Option<Vec<qemicore_common::schema::remediation::Remediation>> {
    use qemicore_common::schema::remediation::{PatchOp, Remediation};
    let QError::Unsupported { what, .. } = error else {
        return None;
    };
    let site = what.strip_prefix("task.providers.")?.split(' ').next()?;
    spec.task.providers.as_ref()?.get(site)?;
    let mut ways = vec![Remediation::patch(
        "UNSUPPORTED",
        vec![PatchOp::remove(&format!("/task/providers/{site}"))],
        &format!("the {site} decided by the deterministic default, with no decision record"),
    )];
    if what.contains("no such provider at this entry point") {
        ways.push(Remediation::alternative(
            "UNSUPPORTED",
            "`qemicore run --provider`, the served interface or the `qemicore` facade, which \
             resolve the learned providers of the build",
            "the same job with the named provider consulted and its decisions recorded",
        ));
    }
    Some(ways)
}

/// The capability document's account of the four sites.
#[must_use]
pub fn capabilities(registry: Option<&dyn Registry>) -> Value {
    json!({
        "field": "task.providers",
        "sites": SITES,
        "names": "\"default\" (the deterministic rule, also when absent), \"learned:<version>\" \
                  (resolved by the entry point's registry), \"external:<id>@<version>\" (written \
                  by an entry point that injected a provider); in the identity, the default \
                  written back as absence",
        "doors": SITES.iter().map(|s| (s.to_string(), json!(hint(s)))).collect::<serde_json::Map<_, _>>(),
        "never_worse": "each decision goes through its site's recorded() boundary: a provider \
                        without a model card is not consulted, a refused or failed proposal \
                        falls back to the deterministic default, and an accepted SCF start \
                        that does not converge is run again from the default",
        "result": "decisions: one qemicore.decision/1 record per decision taken, in order",
        "registry": registry.map_or_else(|| DefaultsOnly.catalogue(), Registry::catalogue),
    })
}

#[cfg(test)]
mod tests;
