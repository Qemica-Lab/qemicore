//! Who decides the adaptive steps of a job (`task.providers`).
//!
//! Four steps of a calculation sit behind traits a model may implement — the
//! SCF's starting density, the orbitals of an active space, the overlap of a
//! trial state with the ground state, and the level a job runs at — and each
//! has a deterministic default every job takes unless it names another
//! provider here. A provider is named, never loaded from a path: `"default"`
//! is the deterministic rule, `"learned:<version>"` a learned provider whose
//! weights this build carries, and `"external:<id>@<version>"` a provider
//! the caller injected through the library, the bindings or the served
//! interface, written here by that entry point so that the name is part of
//! the job.
//!
//! The names are in the identity: a provider other than the default can
//! change what a job computes, so two jobs that differ in who decided are two
//! jobs. `"default"` spelled out is written back as absence, so it and a job
//! that names no provider share a run id. What each provider decided is in
//! the result's `decisions` block, one record per decision.

use serde::{Deserialize, Serialize};

/// The name of every site's deterministic default.
pub const DEFAULT_PROVIDER: &str = "default";

/// The prefix of a learned provider's name: `learned:<version>`.
pub const LEARNED_PREFIX: &str = "learned:";

/// The prefix of an injected provider's name: `external:<id>@<version>`.
pub const EXTERNAL_PREFIX: &str = "external:";

/// Longest provider name accepted, in bytes.
pub const MAX_NAME_BYTES: usize = 256;

/// The provider of each decision site a job names (`task.providers`).
/// Every member is optional; absent and `"default"` are the deterministic
/// default.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ProvidersSpec {
    /// The SCF's starting density (`InitialGuessProvider`), e.g.
    /// `"learned:v3"`. The deterministic fallback is `engine.guess`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_guess: Option<String>,
    /// The orbitals of an active space (`ActiveSpaceSelector`). The
    /// deterministic fallback is the rule `task.active_space.selection` names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_space: Option<String>,
    /// The overlap of a trial state with the ground state
    /// (`OverlapEstimator`). No job analyses one: the quantum `prepare`
    /// document's `overlap.provider` is where this site is decided, and a
    /// job naming it is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlap: Option<String>,
    /// The level a job runs at (`WorkflowPlanner`). Consulted only for a job
    /// whose level the accuracy contract chooses (`task.target`); an
    /// accepted proposal is run in place of the contract's level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planner: Option<String>,
}

/// The four sites, by their spelling in [`ProvidersSpec`].
pub const SITES: [&str; 4] = ["initial_guess", "active_space", "overlap", "planner"];

impl ProvidersSpec {
    /// The name given for `site`, by its spelling in [`SITES`].
    #[must_use]
    pub fn get(&self, site: &str) -> Option<&str> {
        match site {
            "initial_guess" => self.initial_guess.as_deref(),
            "active_space" => self.active_space.as_deref(),
            "overlap" => self.overlap.as_deref(),
            "planner" => self.planner.as_deref(),
            _ => None,
        }
    }

    /// The slot for `site`, by its spelling in [`SITES`].
    pub fn slot(&mut self, site: &str) -> Option<&mut Option<String>> {
        match site {
            "initial_guess" => Some(&mut self.initial_guess),
            "active_space" => Some(&mut self.active_space),
            "overlap" => Some(&mut self.overlap),
            "planner" => Some(&mut self.planner),
            _ => None,
        }
    }

    /// The sites naming a provider other than the default, with the name.
    #[must_use]
    pub fn named(&self) -> Vec<(&'static str, &str)> {
        SITES
            .iter()
            .filter_map(|&site| {
                self.get(site)
                    .filter(|name| *name != DEFAULT_PROVIDER)
                    .map(|name| (site, name))
            })
            .collect()
    }

    /// Whether every site is absent or the default.
    #[must_use]
    pub fn is_default(&self) -> bool {
        self.named().is_empty()
    }
}

/// Whether `name` is a well-formed provider name: `"default"`,
/// `"learned:<version>"` or `"external:<id>"`, short and printable.
#[must_use]
pub fn well_formed(name: &str) -> bool {
    let printable = !name.is_empty()
        && name.len() <= MAX_NAME_BYTES
        && name.chars().all(|c| c.is_ascii_graphic());
    let tail = |prefix: &str| name.strip_prefix(prefix).is_some_and(|t| !t.is_empty());
    printable && (name == DEFAULT_PROVIDER || tail(LEARNED_PREFIX) || tail(EXTERNAL_PREFIX))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_spelled_one_of_three_ways() {
        for good in ["default", "learned:v1", "external:agent.planner@2"] {
            assert!(well_formed(good), "{good}");
        }
        for bad in [
            "",
            "learned:",
            "external:",
            "learned v1",
            "sad",
            "./weights.json",
        ] {
            assert!(!well_formed(bad), "{bad}");
        }
    }

    #[test]
    fn the_default_spelled_out_names_nothing() {
        let spec = ProvidersSpec {
            initial_guess: Some("default".into()),
            planner: Some("learned:v1".into()),
            ..ProvidersSpec::default()
        };
        assert_eq!(spec.named(), vec![("planner", "learned:v1")]);
        assert!(!spec.is_default());
        assert!(ProvidersSpec::default().is_default());
    }
}
