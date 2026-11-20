//! The provider registry: names a job gives in `task.providers` resolved to
//! the providers that answer to them.
//!
//! `qemicore_workflow` takes providers as trait objects and never resolves a
//! name, because the learned providers live in `qemicore_ai`, which sits
//! above it. This is the one table that maps a name to a provider, in the
//! one crate that sees both — the facade every entry point (the CLI, the
//! served interface, the bindings) already depends on:
//!
//! | site | `"default"` | `"learned:v1"` | `"learned:v3"` |
//! |---|---|---|---|
//! | `initial_guess` | `engine.guess` | — | [`qemicore_ai::pair_density::PairDensityGuess`] |
//! | `active_space` | the job's selection rule | — | — |
//! | `overlap` | `qemicore_stateprep::overlap` | [`qemicore_ai::overlap::LearnedOverlap`] | — |
//! | `planner` | the deterministic planner | [`qemicore_ai::planner::LearnedPlanner`] | — |
//!
//! The first learned guess (`"learned:v1"` at `initial_guess`) and the
//! learned active-space selector were removed on 2026-11-18: the pair-density
//! guess and the deterministic selection rules dominated them. The
//! pair-density guess was regenerated as version 3 (general angular
//! momentum, H–Cl, five bases) and its version 2 dropped with no
//! compatibility loader. `"learned:v1"` and `"learned:v2"` at
//! `initial_guess`, and any learned name at `active_space`, are now the
//! ordinary unknown-provider refusal; the `active_space` site stays for
//! providers an entry point injects.
//!
//! [`Local`] adds the providers a user retrained on their own store
//! ([`qemicore_ai::flywheel`]), at the three sites with a learned model,
//! under the names their weights carry (`"learned:v3-local"` for a guess,
//! `"learned:v1-local"` for the other two by default, or whatever version
//! was chosen), and resolves every other name as [`Learned`] does.
//!
//! Each learned provider is loaded once per process from the weights this
//! build carries (hash checked, calibration replayed; the guess's file
//! holds records, and a basis's weights are refitted from them and checked
//! on the first proposal in that basis) and shared after.
//! Every decision still goes through its site's never-worse boundary: a
//! learned provider that is refused, fails, or is out of its domain leaves
//! the deterministic default in place, and the result's `decisions` block
//! says so.
//!
//! # What is not here
//!
//! - **Weights from a path, by name alone.** [`Learned`] resolves a name to
//!   the weights compiled into this build. Locally retrained weights are
//!   read only by an entry point that was handed the file and builds a
//!   [`Local`] from it; the job then names the version (its run id holds the
//!   name only), its decision record carries the card, and its cache key
//!   folds the weights' hash in
//!   (`qemicore_workflow::providers::Named::with_weights_hash`), so two files
//!   of one version never share a cached result.
//! - **Logic.** Beyond this table the facade still re-exports only.

use std::sync::{Arc, OnceLock};

use qemicore_ai::overlap::LearnedOverlap;
use qemicore_ai::pair_density::PairDensityGuess;
use qemicore_ai::planner::LearnedPlanner;
use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::record::{Value, json};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::providers::{DEFAULT_PROVIDER, ProvidersSpec};
use qemicore_common::schema::result::CalcResult;
use qemicore_common::{QError, Result};
use qemicore_workflow::providers::{Named, Providers, Registry};

/// The name of the learned overlap estimator and the learned planner of
/// this build.
pub const LEARNED_V1: &str = "learned:v1";
/// The name of the learned initial guess, the atom-pair density model in
/// its third version. No other site has a version 3.
pub const LEARNED_V3: &str = "learned:v3";

/// The registry of this build: the deterministic defaults and the learned
/// providers of `qemicore-ai`, `"learned:v1"` at `overlap` and `planner` and
/// `"learned:v3"` at `initial_guess`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Learned;

static OVERLAP: OnceLock<Arc<LearnedOverlap>> = OnceLock::new();
static PLANNER: OnceLock<Arc<LearnedPlanner>> = OnceLock::new();
static PAIR_DENSITY: OnceLock<Arc<PairDensityGuess>> = OnceLock::new();

/// The provider in `slot`, loaded by `load` the first time.
fn loaded<T>(slot: &OnceLock<Arc<T>>, load: impl FnOnce() -> Result<T>) -> Result<Arc<T>> {
    if let Some(held) = slot.get() {
        return Ok(Arc::clone(held));
    }
    let fresh = Arc::new(load()?);
    Ok(Arc::clone(slot.get_or_init(|| fresh)))
}

fn unknown(site: &str, name: &str) -> QError {
    QError::Unsupported {
        what: format!("task.providers.{site} = {name:?}: no such provider in this build"),
        hint: Some(format!(
            "this build resolves {DEFAULT_PROVIDER:?} at every site, {LEARNED_V1:?} at overlap \
             and planner, and {LEARNED_V3:?} at initial_guess; `capabilities` lists them under \
             providers.registry"
        )),
    }
}

impl Registry for Learned {
    fn resolve(&self, ctx: &Ctx, names: &ProvidersSpec) -> Result<Providers> {
        let mut providers = Providers::none();
        for (site, name) in names.named() {
            if site == "initial_guess" && name == LEARNED_V3 {
                let provider: Arc<dyn qemicore_scf::guess::provider::InitialGuessProvider> =
                    loaded(&PAIR_DENSITY, || PairDensityGuess::committed(ctx))?;
                providers.initial_guess = Some(Named::new(name, provider)?);
                continue;
            }
            if name != LEARNED_V1 {
                // An injected provider's name is written by the entry point
                // that injected it; a registry has nothing under it.
                return Err(unknown(site, name));
            }
            match site {
                "overlap" => {
                    let provider: Arc<
                        dyn qemicore_stateprep::overlap::estimator::OverlapEstimator,
                    > = loaded(&OVERLAP, || LearnedOverlap::committed(ctx))?;
                    providers.overlap = Some(Named::new(name, provider)?);
                }
                "planner" => {
                    let provider: Arc<dyn qemicore_workflow::planner::WorkflowPlanner> =
                        loaded(&PLANNER, || LearnedPlanner::committed(ctx))?;
                    providers.planner = Some(Named::new(name, provider)?);
                }
                // No learned model answers to this name at the guess or the
                // active-space site.
                _ => return Err(unknown(site, name)),
            }
        }
        Ok(providers)
    }

    fn catalogue(&self) -> Value {
        let ids = [
            (
                "overlap",
                qemicore_ai::overlap::PROVIDER_ID,
                qemicore_ai::overlap::MODEL_ID,
            ),
            (
                "planner",
                qemicore_ai::planner::PROVIDER_ID,
                qemicore_ai::planner::MODEL_ID,
            ),
        ];
        let mut sites = json!({});
        for site in qemicore_common::schema::providers::SITES {
            sites[site] = json!({DEFAULT_PROVIDER: "the deterministic rule"});
        }
        for (site, provider, model) in ids {
            sites[site][LEARNED_V1] = json!({"provider_id": provider, "model_id": model});
        }
        sites["initial_guess"][LEARNED_V3] = json!({
            "provider_id": qemicore_ai::pair_density::PROVIDER_ID,
            "model_id": qemicore_ai::pair_density::model_id(qemicore_ai::pair_density::VERSION),
        });
        sites
    }
}

/// One provider retrained locally, as [`Local`] holds it.
#[derive(Debug, Clone)]
enum Held {
    Guess(Arc<PairDensityGuess>),
    Overlap(Arc<LearnedOverlap>),
    Planner(Arc<LearnedPlanner>),
}

impl Held {
    fn identity(&self) -> &qemicore_common::provenance::record::ProviderIdentity {
        use qemicore_scf::guess::provider::InitialGuessProvider as _;
        use qemicore_stateprep::overlap::estimator::OverlapEstimator as _;
        use qemicore_workflow::planner::WorkflowPlanner as _;
        match self {
            Self::Guess(p) => p.identity(),
            Self::Overlap(p) => p.identity(),
            Self::Planner(p) => p.identity(),
        }
    }

    fn card(&self) -> &qemicore_common::provenance::model_card::ModelCard {
        match self {
            Self::Guess(p) => p.card(),
            Self::Overlap(p) => p.card(),
            Self::Planner(p) => p.card(),
        }
    }
}

/// A locally retrained provider: its site, its name and its weights.
#[derive(Debug, Clone)]
struct Entry {
    site: &'static str,
    name: String,
    held: Held,
}

/// [`Learned`] plus providers retrained locally ([`qemicore_ai::flywheel`])
/// at the sites with a learned model (`initial_guess`, `overlap`,
/// `planner`), each under `learned:<its version>`.
#[derive(Debug, Clone, Default)]
pub struct Local {
    held: Vec<Entry>,
}

/// The site whose retrainable model a weights file of `schema` holds.
fn site_of_schema(schema: &str) -> Option<&'static str> {
    qemicore_ai::flywheel::Provider::ALL
        .into_iter()
        .find(|p| p.schema() == schema)
        .map(qemicore_ai::flywheel::Provider::site)
}

impl Local {
    /// No local providers: resolves as [`Learned`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a retrained guess from its weights file's text (hash checked;
    /// each basis's groups are refitted from its records, and held to the
    /// hash the file keeps of them, on the first proposal in that basis),
    /// named `learned:<version>`.
    ///
    /// # Errors
    /// What [`PairDensityGuess::from_json`] refuses; a version that
    /// [`qemicore_ai::flywheel::check_version`] refuses, which includes the
    /// versions this build ships; a name already held.
    pub fn with_guess(self, ctx: &Ctx, weights: &str) -> Result<Self> {
        self.with_site(ctx, "initial_guess", weights)
    }

    /// Add a retrained provider of `site` from its weights file's text (hash
    /// checked, calibration replayed), named `learned:<version>`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a site that is not one of the three, a
    /// file of another site's model, the weights this build ships (they
    /// carry no local version), a version that
    /// [`qemicore_ai::flywheel::check_version`] refuses, or a name the site
    /// already holds; what the provider's `from_json` refuses.
    pub fn with_site(mut self, ctx: &Ctx, site: &str, weights: &str) -> Result<Self> {
        let invalid = |message: String| QError::InvalidInput {
            field: "providers".into(),
            message,
        };
        let (site, held, version) = match site {
            "initial_guess" => {
                let p = PairDensityGuess::from_json(ctx, weights)?;
                let version = p.model().version.clone();
                ("initial_guess", Held::Guess(Arc::new(p)), Some(version))
            }
            "overlap" => {
                let p = LearnedOverlap::from_json(ctx, weights)?;
                let version = p.model().retrained.as_ref().map(|r| r.version.clone());
                ("overlap", Held::Overlap(Arc::new(p)), version)
            }
            "planner" => {
                let p = LearnedPlanner::from_json(ctx, weights)?;
                let version = p.model().retrained.as_ref().map(|r| r.version.clone());
                ("planner", Held::Planner(Arc::new(p)), version)
            }
            other => {
                return Err(invalid(format!(
                    "{other:?} is not a site with a retrainable provider: initial_guess, overlap \
                     or planner"
                )));
            }
        };
        let version = version.ok_or_else(|| {
            invalid(format!(
                "the {site} file holds the weights this build ships, not a retrained version"
            ))
        })?;
        qemicore_ai::flywheel::check_version(&version)?;
        let name = format!("learned:{version}");
        if self.held.iter().any(|e| e.site == site && e.name == name) {
            return Err(invalid(format!("{name:?} is already held at {site}")));
        }
        self.held.push(Entry { site, name, held });
        Ok(self)
    }

    /// Add a retrained provider from its weights file's text, at the site
    /// its schema names.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for text that is not a weights file of a
    /// retrainable model; as [`Local::with_site`].
    pub fn with_weights(self, ctx: &Ctx, weights: &str) -> Result<Self> {
        let schema =
            qemicore_ai::model::schema_of(weights).ok_or_else(|| QError::InvalidInput {
                field: "providers".into(),
                message: "not a weights file: no `schema`".into(),
            })?;
        let site = site_of_schema(&schema).ok_or_else(|| QError::InvalidInput {
            field: "providers".into(),
            message: format!("{schema:?} is not the schema of a retrainable provider"),
        })?;
        self.with_site(ctx, site, weights)
    }

    /// The names held, in the order added.
    #[must_use]
    pub fn names(&self) -> Vec<&str> {
        self.held.iter().map(|e| e.name.as_str()).collect()
    }

    /// The `(site, name)` of every provider held, in the order added.
    #[must_use]
    pub fn entries(&self) -> Vec<(&'static str, &str)> {
        self.held
            .iter()
            .map(|e| (e.site, e.name.as_str()))
            .collect()
    }
}

impl Registry for Local {
    fn resolve(&self, ctx: &Ctx, names: &ProvidersSpec) -> Result<Providers> {
        let mut rest = names.clone();
        let mut local = Providers::none();
        for (site, name) in names.named() {
            let Some(entry) = self.held.iter().find(|e| e.site == site && e.name == name) else {
                continue;
            };
            if let Some(slot) = rest.slot(site) {
                *slot = None;
            }
            let hash = entry.held.card().weights_hash.clone();
            match &entry.held {
                Held::Guess(p) => {
                    let provider: Arc<dyn qemicore_scf::guess::provider::InitialGuessProvider> =
                        Arc::clone(p) as _;
                    local.initial_guess = Some(Named::new(name, provider)?.with_weights_hash(hash));
                }
                Held::Overlap(p) => {
                    let provider: Arc<
                        dyn qemicore_stateprep::overlap::estimator::OverlapEstimator,
                    > = Arc::clone(p) as _;
                    local.overlap = Some(Named::new(name, provider)?.with_weights_hash(hash));
                }
                Held::Planner(p) => {
                    let provider: Arc<dyn qemicore_workflow::planner::WorkflowPlanner> =
                        Arc::clone(p) as _;
                    local.planner = Some(Named::new(name, provider)?.with_weights_hash(hash));
                }
            }
        }
        Ok(Learned.resolve(ctx, &rest)?.merged(local))
    }

    fn catalogue(&self) -> Value {
        let mut sites = Learned.catalogue();
        for entry in &self.held {
            let card = entry.held.card();
            sites[entry.site][entry.name.as_str()] = json!({
                "provider_id": entry.held.identity().id,
                "model_id": card.model_id,
                "weights_hash": card.weights_hash,
            });
        }
        sites
    }
}

/// [`resolve`] through `registry` instead of [`Learned`].
///
/// # Errors
/// As [`Registry::resolve`].
pub fn resolve_with(ctx: &Ctx, spec: &JobSpec, registry: &dyn Registry) -> Result<Providers> {
    match spec.task.providers.as_ref() {
        Some(names) => registry.resolve(ctx, names),
        None => Ok(Providers::none()),
    }
}

/// Run `spec` with the providers it names resolved through [`Learned`]:
/// `qemicore_workflow::execute_with` for a job with `task.providers`.
///
/// # Errors
/// As [`Registry::resolve`] and `qemicore_workflow::execute_with`.
pub fn execute(ctx: &Ctx, spec: &JobSpec) -> Result<CalcResult> {
    let providers = resolve(ctx, spec)?;
    qemicore_workflow::execute_with(ctx, spec, &providers)
}

/// The providers `spec` names, resolved through [`Learned`].
///
/// # Errors
/// As [`Registry::resolve`].
pub fn resolve(ctx: &Ctx, spec: &JobSpec) -> Result<Providers> {
    match spec.task.providers.as_ref() {
        Some(names) => Learned.resolve(ctx, names),
        None => Ok(Providers::none()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_resolve_to_the_learned_providers_and_others_are_refused() {
        let ctx = Ctx::new();
        let names = ProvidersSpec {
            overlap: Some(LEARNED_V1.into()),
            planner: Some(DEFAULT_PROVIDER.into()),
            ..ProvidersSpec::default()
        };
        let providers = Learned.resolve(&ctx, &names).expect("resolved");
        assert_eq!(providers.names().overlap.as_deref(), Some(LEARNED_V1));
        assert!(providers.planner.is_none());
        // The first two versions of the learned guess and the learned
        // selector are gone: their names are unknown providers like any
        // other.
        for names in [
            ProvidersSpec {
                initial_guess: Some(LEARNED_V1.into()),
                ..ProvidersSpec::default()
            },
            ProvidersSpec {
                initial_guess: Some("learned:v2".into()),
                ..ProvidersSpec::default()
            },
            ProvidersSpec {
                active_space: Some(LEARNED_V1.into()),
                ..ProvidersSpec::default()
            },
        ] {
            let error = Learned.resolve(&ctx, &names).expect_err("removed");
            assert_eq!(error.code(), "UNSUPPORTED");
            assert!(error.to_string().contains("no such provider"), "{error}");
        }
        for name in [LEARNED_V3, "external:someone@1"] {
            let error = Learned
                .resolve(
                    &ctx,
                    &ProvidersSpec {
                        overlap: Some(name.into()),
                        ..ProvidersSpec::default()
                    },
                )
                .expect_err(name);
            assert_eq!(error.code(), "UNSUPPORTED");
        }
        let catalogue = Learned.catalogue();
        for site in qemicore_common::schema::providers::SITES {
            assert!(catalogue[site][DEFAULT_PROVIDER].is_string(), "{site}");
            assert_eq!(
                catalogue[site][LEARNED_V1]["model_id"].is_string(),
                matches!(site, "overlap" | "planner"),
                "{site}"
            );
        }
        assert!(catalogue["initial_guess"][LEARNED_V3]["model_id"].is_string());
    }

    #[test]
    fn version_three_is_a_guess_only_and_local_names_resolve_beside_the_build() {
        let ctx = Ctx::new();
        let names = ProvidersSpec {
            initial_guess: Some(LEARNED_V3.into()),
            ..ProvidersSpec::default()
        };
        let providers = Learned.resolve(&ctx, &names).expect("resolved");
        let guess = providers.initial_guess.as_ref().expect("guess");
        assert_eq!(guess.name(), LEARNED_V3);
        assert_eq!(
            guess.provider().identity().id,
            qemicore_ai::pair_density::PROVIDER_ID
        );
        for site in ["active_space", "planner"] {
            let mut names = ProvidersSpec::default();
            match site {
                "active_space" => names.active_space = Some(LEARNED_V3.into()),
                _ => names.planner = Some(LEARNED_V3.into()),
            }
            assert_eq!(
                Learned.resolve(&ctx, &names).expect_err(site).code(),
                "UNSUPPORTED"
            );
        }
        // A local registry with nothing added resolves as the build does, and
        // refuses the committed weights under a local name.
        let local = Local::new();
        assert!(local.resolve(&ctx, &names).is_ok());
        assert!(
            Local::new()
                .with_guess(&ctx, qemicore_ai::pair_density::COMMITTED)
                .is_err()
        );
        let local_name = ProvidersSpec {
            initial_guess: Some("learned:v3-local".into()),
            ..ProvidersSpec::default()
        };
        assert_eq!(
            local.resolve(&ctx, &local_name).expect_err("unheld").code(),
            "UNSUPPORTED"
        );
        // A retrained file (here the committed records under a local
        // version) resolves by its version, beside the build's names.
        let committed = qemicore_ai::pair_density::PairDensityGuess::committed(&ctx).unwrap();
        let retrained =
            qemicore_ai::pair_density::retrained(&ctx, committed.model(), "v3-local", &[], None)
                .unwrap();
        let text = qemicore_ai::model::seal(&retrained, qemicore_ai::pair_density::SCHEMA).unwrap();
        let local = Local::new().with_guess(&ctx, &text).expect("local");
        assert_eq!(local.names(), vec!["learned:v3-local"]);
        assert!(local.clone().with_guess(&ctx, &text).is_err());
        let both = ProvidersSpec {
            initial_guess: Some("learned:v3-local".into()),
            overlap: Some(LEARNED_V1.into()),
            ..ProvidersSpec::default()
        };
        let providers = local.resolve(&ctx, &both).expect("resolved");
        assert_eq!(
            providers.names().initial_guess.as_deref(),
            Some("learned:v3-local")
        );
        assert_eq!(providers.names().overlap.as_deref(), Some(LEARNED_V1));
        // The weights' hash travels with the provider, for the cache key.
        assert_eq!(
            providers.initial_guess.as_ref().unwrap().weights_hash(),
            Some(local.held[0].held.card().weights_hash.as_str())
        );
        assert!(local.catalogue()["initial_guess"]["learned:v3-local"]["weights_hash"].is_string());
    }

    #[test]
    fn a_retrained_provider_resolves_at_its_own_site_by_its_version() {
        let ctx = Ctx::new();
        let base = LearnedOverlap::committed(&ctx).unwrap();
        // One more example than the committed set: a retrained file.
        let mut extra = base.model().examples[0].clone();
        extra.id = "store:test".into();
        extra.group = "store:test".into();
        extra.target += 0.01;
        let model = qemicore_ai::overlap::retrain(
            &ctx,
            base.model(),
            &[extra],
            qemicore_ai::model::Retrained {
                version: "v1-local".into(),
                store_hash: "0".repeat(64),
                runs: 1,
                used: 1,
                examples: 1,
            },
        )
        .unwrap();
        let text = qemicore_ai::model::seal(&model, qemicore_ai::overlap::SCHEMA).unwrap();
        // The schema names the site; another site's door refuses the file,
        // and the committed weights carry no local version.
        let local = Local::new().with_weights(&ctx, &text).expect("local");
        assert_eq!(local.entries(), vec![("overlap", "learned:v1-local")]);
        assert!(Local::new().with_site(&ctx, "planner", &text).is_err());
        assert!(Local::new().with_site(&ctx, "active_space", &text).is_err());
        assert!(
            Local::new()
                .with_site(&ctx, "overlap", qemicore_ai::overlap::COMMITTED)
                .is_err()
        );
        assert!(local.clone().with_weights(&ctx, &text).is_err());
        let names = ProvidersSpec {
            overlap: Some("learned:v1-local".into()),
            planner: Some(LEARNED_V1.into()),
            ..ProvidersSpec::default()
        };
        let providers = local.resolve(&ctx, &names).expect("resolved");
        let overlap = providers.overlap.as_ref().expect("overlap");
        assert_eq!(overlap.name(), "learned:v1-local");
        assert_eq!(overlap.provider().identity().version, "v1-local");
        assert!(overlap.weights_hash().is_some());
        assert_eq!(providers.names().planner.as_deref(), Some(LEARNED_V1));
        assert!(local.catalogue()["overlap"]["learned:v1-local"]["weights_hash"].is_string());
    }
}
