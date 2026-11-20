//! CI gate: method-card completeness and doc/code drift.
//!
//! Three checks, all blocking:
//!
//! 1. Every method module discovered in the workspace has a card, and every card
//!    describes a module that is still a method.
//! 2. Every required field of every card is present and carries an answer —
//!    including an explicit "not yet" where there is no honest answer, which is a
//!    statement the reader can act on and an omission is not.
//! 3. Documented defaults and thresholds are *read from the code* rather than
//!    restated, so drift is a gate failure rather than a stale sentence.
//!
//! # The card format
//!
//! A card is JSON at `<module>.card.json`, next to `<module>.rs`
//! (a card in a separate `docs/` tree drifts from its
//! implementation, which is the failure this gate exists to prevent — here, moving or
//! deleting a method moves or deletes its card, and `git mv` without the card is
//! a build failure).
//!
//! `.card.toml` was the alternative. This uses JSON instead, for one
//! reason: `serde_json` is already a workspace dependency and no TOML parser is,
//! and every added dependency is a decision that must be argued.
//! Prettier syntax is not that argument. The field set is identical either way,
//! so switching later is a re-serialization, not a redesign.
//!
//! The schema is the `Card` struct below. It is `deny_unknown_fields`
//! throughout, so a misspelled field is a failure rather than a silently ignored
//! section — a card that *looks* complete is the specific outcome this gate is
//! built to prevent.
//!
//! # How methods are discovered
//!
//! By walking the workspace, never from a list in this file — a list would have
//! to be edited by the same person who forgot to write the card. A `.rs` file
//! under a member's `src/` is a **method module** when, at column zero, it
//!
//! - implements one of [`METHOD_TRAITS`] (`impl Functional for Svwn`), or
//! - defines one of [`METHOD_FUNCTIONS`] (`pub fn run`), the shape the SCF
//!   flavours use, or
//! - sits at a module path named in [`MODULE_METHOD_FUNCTIONS`] and defines one
//!   of the functions listed for it (`pub fn fit` in `qemicore_ints::df`). That
//!   is for a method whose entry point is an ordinary English word: matched
//!   everywhere, `fit` would also demand a card from every unrelated module
//!   that fits something.
//!
//! Column zero matters: `contribution.rs` implements `FockContribution` for a
//! throwaway `Null` type *inside a test function*, and a test fixture is not a
//! method. Indentation is the available signal, and it is the correct one — a
//! real method is never declared inside a function body.
//!
//! This trades one risk for another, deliberately. A method family that arrives
//! with a new trait (coupled cluster, say) is not detected until its
//! trait is added to [`METHOD_TRAITS`], so that list is what review has to watch.
//! The alternative — requiring an opt-in marker in each method module — puts the
//! same burden on the author who already forgot the card, and so gates nothing.
//! Adding a functional, an integral backend, or an SCF flavour, which is the
//! common case, breaks the build today without touching this
//! file.
//!
//! # The drift checks
//!
//! Four:
//!
//! - `identity.module_path` is recomputed from the file's location.
//! - `identity.entry_points` must equal the set discovered in the source, so
//!   adding a fifth functional to `pbe.rs` fails until the card describes it.
//! - Every `parameters[].code` names a file and an exact snippet of its text,
//!   and that snippet must contain the card's stated `default`. A card claiming
//!   the SCF convergence default is `1e-8` therefore fails the moment
//!   `crates/qemicore-scf/src/driver.rs` says anything else — the value is read
//!   from the code, not restated beside it.
//! - Every equation names a citation key that the card defines ("every
//!   equation reference must resolve to a citation").
//!
//! The snippet check is textual, which has a known cost: reformatting the line
//! breaks the binding and fails the gate. That is the intended direction of
//! failure — a false alarm costs a one-line card edit, while the alternative
//! (parsing Rust to evaluate a constant) is a compiler this repository does not
//! need.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use qemicore_common::{QError, Result};
use serde::Deserialize;

/// Schema identifier every card must carry.
///
/// Bumped when a required field is added, so that half-migrated cards fail
/// loudly instead of parsing as "complete" under the old shape.
pub const SCHEMA_ID: &str = "qemicore.method-card/1";

/// Traits whose implementation marks a file as a method module.
pub const METHOD_TRAITS: [&str; 6] = [
    "BlockEncoding",
    "Functional",
    "FockContribution",
    "IntegralEngine",
    "QecScheme",
    "ErrorEstimator",
];

/// Free functions whose presence at column zero marks a method module: SCF,
/// response, distillation and encoding entry-point conventions (`run`, `raman`, ...).
pub const METHOD_FUNCTIONS: [&str; 41] = [
    "moments",
    "run",
    "run_report",
    "run_with",
    "run_relaxed",
    "run_observed",
    "attempt",
    "attempt_observed",
    "run_model",
    "run_rhf",
    "run_uhf",
    "run_rohf",
    "run_rohf_with_guess",
    "run_rhf_with_nuclei",
    "run_uhf_with_nuclei",
    "run_rohf_with_nuclei",
    "run_with_nuclei",
    "work_plan_with_nuclei",
    "run_with_masses",
    "run_with_common_scalar",
    "run_prefix",
    "run_nested",
    "run_transformed",
    "infrared",
    "infrared_response",
    "raman",
    "fifteen_to_one",
    "estimate_parallel",
    "energy_offsets",
    "fit_thc",
    "fit_resp",
    "decouple",
    "partition_grid",
    "mayer_into",
    "wiberg_into",
    "analyze_sparsity",
    "solve_roots",
    "solve_rks",
    "solve_uks",
    "classify",
    "from_detection",
];

/// Free functions that mark a method module only at the module path named.
///
/// [`METHOD_FUNCTIONS`] is matched in every file, which is right for a name
/// that is a convention (`run`, `fit_thc`) and wrong for one that is merely a
/// word. The density fit's entry point is `qemicore_ints::df::fit`, and
/// `qemicore_props::esp::owned` has a `pub fn fit` of its own — an owned
/// wrapper around the RESP fit that `esp/resp.card.json` already describes.
/// Registering the bare name would have demanded a second card for that
/// wrapper, and for whatever fits something next; `decompose` and `coulomb`
/// are the same accident waiting for a second module.
///
/// The scope is the module path the gate recomputes from the file location, so
/// it moves with nothing: renaming `df.rs` drops the module out of discovery,
/// its card becomes an orphan, and the gate fails until this entry follows.
/// `scoped_registrations_still_name_real_entry_points` pins the other
/// direction — an entry here whose function is gone.
///
/// Like the two lists above, this is not a list of cards. It says which names
/// are methods; the card is still found, or found missing, by the walk.
pub const MODULE_METHOD_FUNCTIONS: [(&str, &[&str]); 9] = [
    ("qemicore_ints::autoaux", &["generate"]),
    (
        "qemicore_ints::cholesky",
        &["decompose", "decompose_direct", "decompose_vectors"],
    ),
    ("qemicore_ints::df", &["fit"]),
    (
        "qemicore_ints::magnetic",
        &[
            "nabla",
            "angular_momentum",
            "fermi_contact",
            "spin_dipolar",
            "paramagnetic_spin_orbit",
            "paramagnetic_spin_orbit_sum",
            "london_overlap",
            "london_core_hamiltonian",
            "diamagnetic_shielding",
        ],
    ),
    (
        "qemicore_ints::rij",
        &[
            "coulomb",
            "exchange_from_orbitals",
            "exchange_general",
            "exchange_symmetric",
        ],
    ),
    ("qemicore_pbc::ewald", &["compute"]),
    ("qemicore_pbc::kpoints", &["build", "build_detected"]),
    ("qemicore_pbc::plane_wave", &["from_cutoff"]),
    ("qemicore_resource::counts", &["analyze"]),
];

/// Minimum length of a field that exists to carry an explanation.
///
/// A one-word `effect` or a `not_yet` reading "TODO" satisfies a non-empty check
/// and tells a reader nothing, which is the "looks like coverage" failure this
/// gate exists to prevent. Twenty-four characters is roughly four words: short
/// enough that no honest sentence trips it, long enough that a placeholder does.
pub const MIN_PROSE_CHARS: usize = 24;

// ─────────────────────────────────────────────────────────────────────────
// The card schema
// ─────────────────────────────────────────────────────────────────────────

/// A required field that may have no honest answer yet.
///
/// The point of the type: "we have not measured this" is *content*, and it is
/// what a reviewer needs. Allowing the field to be omitted instead would make an
/// unmeasured card indistinguishable from a card whose author forgot the field.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum Stated<T> {
    /// No answer yet, with the reason.
    Pending(Pending),
    /// An answer.
    Known(T),
}

/// The "no honest answer yet" arm of [`Stated`].
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pending {
    /// Why the answer does not exist, and what would produce it.
    pub not_yet: String,
}

/// A method card.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Card {
    /// Schema identifier; must equal [`SCHEMA_ID`].
    pub schema: String,
    /// Name, aliases, module path, entry points, version, phase.
    pub identity: Identity,
    /// Algorithm summary, equations, and where they come from.
    pub theory: Theory,
    /// Literature this method rests on.
    pub citations: Vec<Citation>,
    /// Approximations, thresholds and defaults.
    pub parameters: Vec<Parameter>,
    /// Units, signs, orbital phase and ordering, normalization, frozen core.
    pub conventions: Conventions,
    /// Which error-budget terms this method emits, and how they are estimated.
    pub error_term: ErrorTerm,
    /// Where the method applies, where it does not, and how it fails.
    pub validity: Validity,
    /// Formal cost, and measured cost where it has been measured.
    pub scaling: Scaling,
    /// Tests, benchmark sets, and known deviations.
    pub validation: Validation,
    /// Where behaviour differs from PySCF/ORCA/Gaussian, and why.
    pub reference_deviations: Stated<Vec<String>>,
    /// Prose claims bound to predicates over the source (the drift rule,
    /// extended past numeric defaults). See [`Claim`].
    pub claims: Vec<Claim>,
}

/// A sentence from this card, tied to something checkable in the code.
///
/// # Why prose needs binding at all
///
/// The numeric drift check already stops a card from stating a default the code
/// does not have. It does nothing for the sentences around it, and those are
/// where this project's documentation actually went wrong: nine disagreements
/// between a card or doc comment and the code beside it, every one of which
/// passed the compiler, clippy, the whole test suite and this gate. Each was a
/// true statement that stopped being true when the code moved underneath it.
///
/// A claim names the field it is drawn from, restates it in one line, and lists
/// predicates over the source that must hold for it to remain true. When someone
/// deletes the call the claim depends on, the build fails and points at the
/// sentence to rewrite.
///
/// # What this cannot do
///
/// The predicates are textual. They establish that a pattern is *present* or
/// *absent*, not that the claim is true — a claim can be wrong in a way no
/// substring reveals, and a rename can break a predicate whose claim is still
/// perfectly true. So this catches exactly one failure mode: the code moved and
/// the prose did not. That is the mode all nine known failures belonged to, and
/// it is worth saying that it is the only one bought here rather than implying
/// the prose is now verified.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Claim {
    /// Which card field this sentence is drawn from, e.g.
    /// `conventions.orbital_phase_and_ordering`. Recorded so a failure names the
    /// prose to fix rather than only the predicate that broke.
    pub field: String,
    /// The claim itself, in one line.
    pub statement: String,
    /// Predicates that must all hold. An empty list is refused: a claim with no
    /// evidence is the thing this section exists to stop.
    pub evidence: Vec<Predicate>,
}

/// A checkable statement about the source.
#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Predicate {
    /// `literal` must occur in `file`.
    Present {
        /// File to search.
        file: String,
        /// Text that must occur in it.
        literal: String,
    },
    /// `literal` must NOT occur in `file`.
    ///
    /// The counterpart that catches a claim which is true only because something
    /// was removed — "phases are canonicalized" stays true only while nothing
    /// reintroduces a raw eigenvector path.
    Absent {
        /// File to search.
        file: String,
        /// Text that must *not* occur in it.
        literal: String,
    },
    /// `literal` must occur inside the body of `function` in `file`.
    ///
    /// Stronger than [`Predicate::Present`] and the one that matters most: "the
    /// phase fix is applied by the eigensolver" is a claim about where a call
    /// sits, not merely that the file mentions it somewhere.
    Within {
        /// File to search.
        file: String,
        /// Function whose body must contain `literal`.
        function: String,
        /// Text that must occur inside that body.
        literal: String,
    },
}

/// Identity — name, aliases, module path, version introduced, phase.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Identity {
    /// Name, as it appears in the manual.
    pub name: String,
    /// Other names this method is known by.
    pub aliases: Vec<String>,
    /// Rust path of the module; recomputed from the file location by the gate.
    pub module_path: String,
    /// Types and functions this module exposes as methods; checked against the
    /// source so a new one cannot be added silently.
    pub entry_points: Vec<String>,
    /// Release in which the method first shipped.
    pub version_introduced: String,
    /// The phase the method is filed under, 0-3.
    pub phase: u8,
}

/// Theory — the working equations as implemented, and where they come from.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Theory {
    /// The specific algorithm and variant.
    pub algorithm: String,
    /// The equations implemented, in LaTeX.
    pub equations: Vec<Equation>,
    /// Where the working equations were taken from, in the form used here.
    pub equation_source: String,
}

/// One working equation, as implemented rather than as idealized.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Equation {
    /// LaTeX.
    pub latex: String,
    /// Citation key defined in this card's `citations`.
    pub cites: String,
}

/// One reference, keyed for use by equations and implementation choices.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Citation {
    /// Short citation key.
    pub key: String,
    /// Full reference.
    pub reference: String,
    /// Which claim or implementation choice this reference backs.
    pub covers: String,
}

/// One threshold, cutoff, or default, bound to the code that defines it.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parameter {
    /// Name, as it appears in the manual.
    pub name: String,
    /// The algorithm in prose.
    pub summary: String,
    /// The default value, as it is written in the source.
    pub default: String,
    /// Unit system.
    pub units: String,
    /// Values the parameter accepts.
    pub allowed_range: String,
    /// Which direction raising it moves accuracy and cost.
    pub effect: String,
    /// Where the default lives, so the gate can read it rather than trust the card.
    pub code: CodeRef,
}

/// Where a documented value actually lives.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodeRef {
    /// Workspace-relative path.
    pub file: String,
    /// Exact snippet of that file which defines the value. Must contain
    /// `default`, so the card cannot state a number the code does not.
    pub literal: String,
}

/// Conventions — the things that silently break cross-code comparison.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Conventions {
    /// Unit system.
    pub units: String,
    /// Sign conventions.
    pub signs: String,
    /// How orbital phase and ordering are fixed.
    pub orbital_phase_and_ordering: String,
    /// Normalization convention.
    pub normalization: String,
    /// Frozen-core treatment, if any.
    pub frozen_core: String,
}

/// Which term of the error budget this method contributes, and how it is
/// estimated.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ErrorTerm {
    /// Error-budget terms this method contributes.
    pub budget_terms: Vec<String>,
    /// Why there are none, for a method that genuinely contributes no term.
    ///
    /// Required exactly when [`ErrorTerm::budget_terms`] is empty, and refused
    /// otherwise. The gate used to reject an empty list outright, on the
    /// reasoning that "this method contributes nothing to the error budget" is
    /// a claim that should be hard to make. It is — but it is also sometimes
    /// *true*: a harmonic vibrational analysis reports frequencies and a
    /// zero-point energy, neither of which enters the total energy the budget
    /// describes intervals about.
    ///
    /// Forcing such a card to name a term anyway would have it invent one,
    /// which is the failure the whole gate exists to prevent, one level up. So
    /// the claim stays hard to make and becomes possible to make: it has to be
    /// written down in its own field and argued, and the mutual exclusivity
    /// means it cannot be left as silence.
    #[serde(default)]
    pub no_budget_term: Option<String>,
    /// How those terms are estimated.
    pub estimation: String,
}

/// Validity domain and known limitations.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Validity {
    /// Systems the method is valid for.
    pub domain: Vec<String>,
    /// Known limitations.
    pub limitations: Vec<String>,
    /// How it fails, and what the failure looks like.
    pub failure_modes: Vec<String>,
}

/// Formal complexity alongside measured scaling.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scaling {
    /// Asymptotic time cost.
    pub formal_time: String,
    /// Asymptotic memory cost.
    pub formal_memory: String,
    /// Measured cost, or why it has not been measured.
    pub measured: Stated<Vec<String>>,
}

/// Which tests and benchmark sets cover this method, and current deviations.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Validation {
    /// Tests that exercise this method.
    pub tests: Vec<String>,
    /// Benchmark sets run, or why none are.
    pub benchmark_sets: Stated<Vec<String>>,
    /// Deviations from reference implementations, or why none are recorded.
    pub deviations: Stated<Vec<String>>,
}

// ─────────────────────────────────────────────────────────────────────────
// Discovery
// ─────────────────────────────────────────────────────────────────────────

/// A method module found by walking the workspace.
#[derive(Debug)]
pub struct Method {
    /// Absolute path of the card it must have.
    pub card: PathBuf,
    /// Workspace-relative source path, for messages.
    pub relative: String,
    /// Module path recomputed from the file location.
    pub module_path: String,
    /// Method entry points found in the source.
    pub entry_points: BTreeSet<String>,
}

/// Read a file, naming it in the error rather than leaving an `io::Error`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the file cannot be read.
pub fn read(path: &Path) -> Result<String> {
    // Line endings are normalized at the one seam every check reads through.
    // The Windows CI leg checks out with `core.autocrlf=true`, so a card
    // literal that spans lines — five parameters' `code.literal` values do —
    // could never match the `\r\n` the source arrived with, and the gate
    // failed on that platform for a reason unrelated to any card.
    std::fs::read_to_string(path)
        .map(|text| text.replace("\r\n", "\n"))
        .map_err(|e| QError::io(path.display().to_string(), &e))
}

/// Workspace members, read from the root manifest.
///
/// Hand-parsed rather than via `cargo metadata`: the gate must run offline, in
/// milliseconds, and without a `cargo` in `PATH`. `tests/layering.rs` reads the
/// manifests the same way for the same reason.
fn workspace_members(root: &Path) -> Result<Vec<String>> {
    let manifest = root.join("Cargo.toml");
    let text = read(&manifest)?;
    let list = text
        .split_once("members = [")
        .and_then(|(_, rest)| rest.split_once(']'))
        .map(|(list, _)| list)
        .ok_or_else(|| QError::InvalidInput {
            field: "Cargo.toml".into(),
            message: format!(
                "{} has no `members = [...]` array, so the gate cannot discover \
                 anything and would pass vacuously",
                manifest.display()
            ),
        })?;

    let members: Vec<String> = list
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            let quoted = line.strip_prefix('"')?;
            quoted.split('"').next().map(str::to_owned)
        })
        .collect();

    if members.is_empty() {
        return Err(QError::InvalidInput {
            field: "Cargo.toml".into(),
            message: "the workspace member list parsed as empty".into(),
        });
    }
    Ok(members)
}

/// Collect `.rs` sources and `.card.json` cards under `dir`, in a fixed order.
fn walk(dir: &Path, sources: &mut Vec<PathBuf>, cards: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| QError::io(dir.display().to_string(), &e))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .collect();
    entries.sort();

    for path in entries {
        if path.is_dir() {
            walk(&path, sources, cards)?;
        } else if path.to_string_lossy().ends_with(".card.json") {
            cards.push(path);
        } else if path.extension().is_some_and(|e| e == "rs") {
            sources.push(path);
        }
    }
    Ok(())
}

/// Method entry points declared at column zero in `source`.
///
/// Column zero is the whole discrimination: `impl FockContribution for Null`
/// inside a `#[cfg(test)]` function body is a fixture, not a method.
///
/// This is the scan every file gets, whatever its path: the traits and the
/// workspace-wide function names. Discovery itself calls [`entry_points_in`],
/// which adds the names registered for one module.
#[cfg(test)]
fn entry_points(source: &str) -> BTreeSet<String> {
    entry_points_in("", source)
}

/// [`entry_points`], plus the functions [`MODULE_METHOD_FUNCTIONS`] registers
/// for the module at `module_path`.
///
/// The path is the one recomputed from the file's location, never one a card
/// states, so a card cannot widen what counts as its own method.
fn entry_points_in(module_path: &str, source: &str) -> BTreeSet<String> {
    let scoped: &[&str] = MODULE_METHOD_FUNCTIONS
        .iter()
        .find(|(module, _)| *module == module_path)
        .map_or(&[], |(_, names)| names);
    let mut found = BTreeSet::new();
    // Impl headers are matched on the whole source rather than line by line:
    // rustfmt breaks a long `impl … for …` across lines, and the line-based
    // scan silently missed those — a method module whose impl header merely
    // got long enough dropped out of discovery, card and all. Generic
    // parameters and path qualification are stripped for the same reason:
    // `impl<T> crate::functional::Functional for Foo<T>` names the same trait.
    let mask = code_mask(source);
    let mut from = 0;
    while let Some(offset) = mask[from..].find("impl") {
        let start = from + offset;
        from = start + 4;
        // Top level only: the keyword must sit at column zero. An indented
        // impl is a test fixture or a nested item, and counting those was
        // always excluded — `indented_implementations_are_not_methods` pins
        // it. This also supplies the word boundary on the left.
        let at_line_start = start == 0 || mask.as_bytes()[start - 1] == b'\n';
        let after = &mask[start + 4..];
        if !at_line_start || !after.starts_with(['<', ' ', '\n']) {
            continue;
        }
        // The header runs to the opening brace (or a `;`, which is not an impl).
        let Some(header_end) = mask[start..].find(['{', ';']) else {
            continue;
        };
        if mask.as_bytes()[start + header_end] == b';' {
            continue;
        }
        let header: String = source[start + 4..start + header_end]
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        // Skip the `impl<…>` generics block, respecting nesting.
        let header = strip_leading_generics(&header);
        let Some((trait_part, tail)) = header.split_once(" for ") else {
            continue;
        };
        // `crate::functional::Functional<'a>` → `Functional`. Generics are cut
        // before the path, because an argument can carry a path of its own:
        // `FockContribution<a::Complex>` split at its last `::` is `Complex>`.
        let trait_name = trait_part
            .split('<')
            .next()
            .unwrap_or("")
            .rsplit("::")
            .next()
            .unwrap_or("")
            .trim();
        if !METHOD_TRAITS.contains(&trait_name) {
            continue;
        }
        if let Some(type_name) = tail.split_whitespace().next() {
            let type_name = type_name.split('<').next().unwrap_or(type_name);
            found.insert(
                type_name
                    .rsplit("::")
                    .next()
                    .unwrap_or(type_name)
                    .to_owned(),
            );
        }
    }
    for line in source.lines() {
        if let Some(rest) = line.strip_prefix("pub fn ")
            && let Some((name, _)) = rest.split_once('(')
            // `run<F>` names the same entry point as `run`. Generics are
            // stripped for the same reason the impl-header scan above strips
            // them, and the failure was the same shape: an entry point that
            // took a type parameter split at the `(` as `run<F>`, matched
            // nothing in `METHOD_FUNCTIONS`, and dropped out of discovery
            // silently — card and all. Found when the first generic entry
            // point in the workspace (`qemicore_opt::rfo::run`) needed a card
            // and the gate reported everything complete without it.
            && let name = name.split('<').next().unwrap_or(name).trim()
            && (METHOD_FUNCTIONS.contains(&name) || scoped.contains(&name))
        {
            found.insert(format!("{name}()"));
        }
    }
    found
}

/// `<T: Bound<X>> rest` → `rest`, with nesting respected.
fn strip_leading_generics(header: &str) -> &str {
    let header = header.trim_start();
    if !header.starts_with('<') {
        return header;
    }
    let mut depth = 0_i32;
    for (index, c) in header.char_indices() {
        match c {
            '<' => depth += 1,
            '>' => {
                depth -= 1;
                if depth == 0 {
                    return header[index + 1..].trim_start();
                }
            }
            _ => {}
        }
    }
    header
}

/// The Rust module path a file at this location must have.
///
/// `crates/qemicore-ints/src/backend/native/rys.rs` →
/// `qemicore_ints::backend::native::rys`.
fn module_path(relative: &str) -> Option<String> {
    let (crate_dir, inside) = relative.split_once("/src/")?;
    let crate_name = crate_dir.rsplit('/').next()?.replace('-', "_");
    let mut segments = vec![crate_name];
    let stem = inside.strip_suffix(".rs")?;
    for part in stem.split('/') {
        if part == "mod" || part == "lib" || part == "main" {
            continue;
        }
        segments.push(part.to_owned());
    }
    Some(segments.join("::"))
}

/// Path of the card a method module must ship.
fn card_path(source: &Path) -> PathBuf {
    let mut card = source.to_path_buf();
    card.set_extension("card.json");
    card
}

/// Walk the workspace: every method module, plus every card that describes
/// something which is no longer one.
///
/// # Errors
/// Propagates read failures from the workspace manifest or the source tree.
pub fn discover(root: &Path) -> Result<(Vec<Method>, Vec<String>)> {
    let mut methods = Vec::new();
    let mut expected_cards = BTreeSet::new();
    let mut present_cards = Vec::new();

    for member in workspace_members(root)? {
        let src = root.join(&member).join("src");
        if !src.is_dir() {
            continue;
        }
        let (mut sources, mut cards) = (Vec::new(), Vec::new());
        walk(&src, &mut sources, &mut cards)?;
        present_cards.extend(cards);

        for source in sources {
            let text = read(&source)?;
            let relative = relative_to(root, &source);
            let module_path = module_path(&relative).unwrap_or_default();
            let points = entry_points_in(&module_path, &text);
            if points.is_empty() {
                continue;
            }
            let card = card_path(&source);
            expected_cards.insert(card.clone());
            methods.push(Method {
                module_path,
                relative,
                card,
                entry_points: points,
            });
        }
    }

    let orphans = present_cards
        .into_iter()
        .filter(|card| !expected_cards.contains(card))
        .map(|card| {
            format!(
                "{}: card without a method — the module it names is gone or no \
                 longer exposes a method entry point, so the card describes \
                 nothing and must be deleted with it",
                relative_to(root, &card)
            )
        })
        .collect();

    Ok((methods, orphans))
}

/// Workspace-relative path with forward slashes, for messages that a reader
/// should be able to paste into `git`.
pub fn relative_to(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

// ─────────────────────────────────────────────────────────────────────────
// Validation
// ─────────────────────────────────────────────────────────────────────────

/// Require a field to carry at least `minimum` characters.
fn require_text(problems: &mut Vec<String>, at: &str, field: &str, value: &str, minimum: usize) {
    let length = value.trim().chars().count();
    if length < minimum {
        problems.push(format!(
            "{at}: `{field}` has {length} characters, needs at least {minimum} — \
             a field that is present but empty is the incomplete card this gate exists to fail"
        ));
    }
}

/// Require a list to be non-empty, and each entry to carry prose.
fn require_prose_list(problems: &mut Vec<String>, at: &str, field: &str, values: &[String]) {
    if values.is_empty() {
        problems.push(format!("{at}: `{field}` is empty"));
    }
    for (index, value) in values.iter().enumerate() {
        require_text(
            problems,
            at,
            &format!("{field}[{index}]"),
            value,
            MIN_PROSE_CHARS,
        );
    }
}

/// Validate a field that may legitimately have no answer yet.
fn require_stated(problems: &mut Vec<String>, at: &str, field: &str, value: &Stated<Vec<String>>) {
    match value {
        Stated::Pending(pending) => require_text(
            problems,
            at,
            &format!("{field}.not_yet"),
            &pending.not_yet,
            MIN_PROSE_CHARS,
        ),
        Stated::Known(values) => require_prose_list(problems, at, field, values),
    }
}

/// Everything checkable about one card.
///
/// Most of it needs only the card. The claim predicates need the tree as well,
/// which is the point of them.
fn check_contents(root: &Path, card: &Card, at: &str, problems: &mut Vec<String>) {
    if card.schema != SCHEMA_ID {
        problems.push(format!(
            "{at}: `schema` is {:?}, expected {SCHEMA_ID:?}",
            card.schema
        ));
    }
    check_identity(&card.identity, at, problems);
    check_theory(card, at, problems);
    check_parameters(&card.parameters, at, problems);
    check_claims(root, &card.claims, at, problems);
    check_status(card, at, problems);
}

/// Identity: name, aliases, module path, version introduced, phase.
fn check_identity(identity: &Identity, at: &str, problems: &mut Vec<String>) {
    require_text(problems, at, "identity.name", &identity.name, 1);
    require_text(
        problems,
        at,
        "identity.module_path",
        &identity.module_path,
        1,
    );
    require_text(
        problems,
        at,
        "identity.version_introduced",
        &identity.version_introduced,
        1,
    );
    for (index, alias) in identity.aliases.iter().enumerate() {
        require_text(
            problems,
            at,
            &format!("identity.aliases[{index}]"),
            alias,
            1,
        );
    }
    if identity.entry_points.is_empty() {
        problems.push(format!("{at}: `identity.entry_points` is empty"));
    }
    // There are four phases; anything else is a typo, and a
    // card that claims phase 7 would sort into a manual section that does not
    // exist.
    if identity.phase > 3 {
        problems.push(format!(
            "{at}: `identity.phase` is {}, and phases are 0-3",
            identity.phase
        ));
    }
}

/// Theory and citations, including the rule that every equation reference
/// resolves to a citation this card defines.
fn check_theory(card: &Card, at: &str, problems: &mut Vec<String>) {
    require_text(
        problems,
        at,
        "theory.algorithm",
        &card.theory.algorithm,
        MIN_PROSE_CHARS,
    );
    require_text(
        problems,
        at,
        "theory.equation_source",
        &card.theory.equation_source,
        MIN_PROSE_CHARS,
    );
    if card.theory.equations.is_empty() {
        problems.push(format!("{at}: `theory.equations` is empty"));
    }

    // Every equation reference resolves to a citation.
    let mut keys = BTreeSet::new();
    if card.citations.is_empty() {
        problems.push(format!("{at}: `citations` is empty"));
    }
    for (index, citation) in card.citations.iter().enumerate() {
        let field = format!("citations[{index}]");
        require_text(problems, at, &format!("{field}.key"), &citation.key, 1);
        require_text(
            problems,
            at,
            &format!("{field}.reference"),
            &citation.reference,
            MIN_PROSE_CHARS,
        );
        require_text(
            problems,
            at,
            &format!("{field}.covers"),
            &citation.covers,
            MIN_PROSE_CHARS,
        );
        if !keys.insert(citation.key.as_str()) {
            problems.push(format!("{at}: duplicate citation key {:?}", citation.key));
        }
    }
    for (index, equation) in card.theory.equations.iter().enumerate() {
        let field = format!("theory.equations[{index}]");
        require_text(problems, at, &format!("{field}.latex"), &equation.latex, 1);
        if !keys.contains(equation.cites.as_str()) {
            problems.push(format!(
                "{at}: {field} cites {:?}, which is not a key in this card's `citations` — \
                 every equation reference must resolve to a citation",
                equation.cites
            ));
        }
    }
}

/// Approximations, thresholds and defaults. The binding to code is checked
/// separately, in [`check_against_code`].
/// Every body of `fn name` in `source`, braces balanced.
///
/// A list, not one body: Rust trait impls share method names, and
/// `functional/pbe.rs` alone has six `fn evaluate`. Taking the first would bind a
/// claim about PBE correlation to whichever impl happened to appear earliest,
/// which is worse than not binding it — the check would pass or fail for reasons
/// unrelated to the claim.
///
/// The source with every string, character literal and comment blanked out.
///
/// Same length as the input, so an index into the mask is an index into the
/// original. Structural scanning — finding signatures, matching braces,
/// spotting the `;` of a bodiless declaration — runs on the mask; content
/// checks (a predicate's literal) still run on the original text, because a
/// legitimate literal may quote a string.
///
/// This exists because plain brace counting was fooled in both directions, and
/// one of them is the dangerous one. A `"{"` in a string extended a function's
/// body over the function that follows it, so a `within` predicate matched a
/// literal that lives in the *neighbour* — a claim passing on evidence that is
/// not there. The old doc comment asserted the failure could only be spurious
/// refusal; that was wrong, demonstrated, and the reason this is now a lexer.
///
/// Handled: line comments, nested block comments, strings with escapes, raw
/// strings up to `r###"…"###` (and byte-string forms), character literals
/// including `'\u{41}'` (whose braces would otherwise count), and lifetimes,
/// which look like unterminated character literals and are not.
fn code_mask(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut mask = source.as_bytes().to_vec();
    let blank = |mask: &mut Vec<u8>, from: usize, to: usize| {
        for slot in &mut mask[from..to] {
            if *slot != b'\n' {
                *slot = b' ';
            }
        }
    };

    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'/' if bytes.get(i + 1) == Some(&b'/') => {
                let end = source[i..].find('\n').map_or(bytes.len(), |n| i + n);
                blank(&mut mask, i, end);
                i = end;
            }
            b'/' if bytes.get(i + 1) == Some(&b'*') => {
                // Rust block comments nest.
                let mut depth = 1_u32;
                let mut j = i + 2;
                while j < bytes.len() && depth > 0 {
                    if bytes[j] == b'/' && bytes.get(j + 1) == Some(&b'*') {
                        depth += 1;
                        j += 2;
                    } else if bytes[j] == b'*' && bytes.get(j + 1) == Some(&b'/') {
                        depth -= 1;
                        j += 2;
                    } else {
                        j += 1;
                    }
                }
                blank(&mut mask, i, j.min(bytes.len()));
                i = j;
            }
            b'r' | b'b' if is_raw_string_start(bytes, i) => {
                // (`b` reaches here only as `br…`; a plain byte string falls
                // through to the escape-aware `"` arm below.)
                let (hash_from, hashes) = raw_string_hashes(bytes, i);
                let open = hash_from + hashes; // index of the opening quote
                let closer = format!("\"{}", "#".repeat(hashes));
                let end = source[open + 1..]
                    .find(&closer)
                    .map_or(bytes.len(), |n| open + 1 + n + closer.len());
                blank(&mut mask, i, end);
                i = end;
            }
            b'"' => {
                let mut j = i + 1;
                while j < bytes.len() {
                    match bytes[j] {
                        b'\\' => j += 2,
                        b'"' => {
                            j += 1;
                            break;
                        }
                        _ => j += 1,
                    }
                }
                blank(&mut mask, i, j.min(bytes.len()));
                i = j;
            }
            b'\'' => {
                // A character literal or a lifetime. `'\...'` is always a char
                // (escapes can carry braces: `'\u{41}'`); `'X'` is a char when
                // the quote closes right after one character; anything else —
                // `'a`, `'static`, a loop label — is a lifetime, and blanking
                // it would eat real code.
                if bytes.get(i + 1) == Some(&b'\\') {
                    let end = source[i + 1..]
                        .find('\'')
                        .map_or(bytes.len(), |n| i + 2 + n);
                    blank(&mut mask, i, end.min(bytes.len()));
                    i = end;
                } else if let Some(width) = source[i + 1..].chars().next().map(char::len_utf8) {
                    if bytes.get(i + 1 + width) == Some(&b'\'') {
                        blank(&mut mask, i, i + width + 2);
                        i += width + 2;
                    } else {
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }
    // The mask only ever blanks ASCII-delimited regions byte-wise, which can
    // split a multi-byte character only if it sat inside a blanked region —
    // where every byte became a space. Outside blanked regions bytes are
    // untouched, so the result is valid UTF-8.
    String::from_utf8(mask).expect("blanking preserves UTF-8")
}

/// Whether `r` (or `br`) at `i` opens a *raw* string rather than an identifier.
///
/// Only raw forms belong here: a plain `b"…"` byte string carries escapes and
/// must go through the escape-aware arm, or `b"\""` would end at the wrong
/// quote. Raw strings are exactly the forms with an `r` — `r"…"`, `r#"…"#`,
/// `br"…"`, `br##"…"##`.
fn is_raw_string_start(bytes: &[u8], i: usize) -> bool {
    let after_prefix = match &bytes[i..] {
        [b'b', b'r', ..] => 2,
        [b'r', ..] => 1,
        _ => return false,
    };
    // An identifier character before means this is the tail of a name, and a
    // `stir"` must not be read as a raw string.
    if i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') {
        return false;
    }
    let mut j = i + after_prefix;
    while bytes.get(j) == Some(&b'#') {
        j += 1;
    }
    bytes.get(j) == Some(&b'"')
}

/// Where a raw string's hashes begin, and how many there are.
fn raw_string_hashes(bytes: &[u8], i: usize) -> (usize, usize) {
    let mut j = i;
    while matches!(bytes.get(j), Some(b'r' | b'b')) {
        j += 1;
    }
    let from = j;
    while bytes.get(j) == Some(&b'#') {
        j += 1;
    }
    (from, j - from)
}

/// Every body of a function named `name`, by lexing rather than plain counting.
///
/// Trait *declarations* — `fn evaluate(&self) -> Value;` — have no body, and
/// the old scanner bound them to the next `{` in the file, which belongs to
/// whatever item follows. A `;` reached before the opening brace now means "no
/// body here", so a claim aimed at a declaration fails as missing rather than
/// passing against a stranger's code.
fn function_bodies<'a>(source: &'a str, name: &str) -> Vec<&'a str> {
    let mask = code_mask(source);
    let signature = format!("fn {name}");
    let mut bodies = Vec::new();
    let mut from = 0;
    while let Some(offset) = mask[from..].find(&signature) {
        let start = from + offset;
        let after = start + signature.len();
        // Word boundary, so `fn eigh` does not match `fn eigh_inner`.
        let boundary = mask[after..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric() && c != '_');
        from = after;
        if !boundary {
            continue;
        }
        // First `{` or `;` **at bracket depth zero** decides whether there is a
        // body at all. The depth is what makes this correct: an array type in
        // the signature — `Vec<[f64; 3]>`, which this workspace writes
        // everywhere — carries a `;` inside brackets, and a scan that took the
        // first `;` anywhere concluded the function was a declaration and
        // skipped it. Every claim aimed at such a function then failed with "no
        // function", which reads as a claim that has gone stale rather than as
        // a parser that cannot see it.
        let mut depth = 0_i32;
        let mut decisive = None;
        for (index, byte) in mask[start..].bytes().enumerate() {
            match byte {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth -= 1,
                b'{' | b';' if depth == 0 => {
                    decisive = Some((index, byte));
                    break;
                }
                _ => {}
            }
        }
        let Some((decisive, byte)) = decisive else {
            continue;
        };
        if byte == b';' {
            continue;
        }
        let open = start + decisive;
        let mut depth = 0_i32;
        for (index, byte) in mask[open..].bytes().enumerate() {
            match byte {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        bodies.push(&source[open..=open + index]);
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    bodies
}

/// Evaluate every claim's predicates against the source they name.
fn check_claims(root: &Path, claims: &[Claim], at: &str, problems: &mut Vec<String>) {
    if claims.is_empty() {
        problems.push(format!(
            "{at}: `claims` is empty — every method card makes prose assertions \
             about what the code does, and a card that binds none of them to the \
             code is the exact artefact that drifted nine times already"
        ));
    }
    for (index, claim) in claims.iter().enumerate() {
        let field = format!("claims[{index}]");
        require_text(problems, at, &format!("{field}.field"), &claim.field, 3);
        require_text(
            problems,
            at,
            &format!("{field}.statement"),
            &claim.statement,
            20,
        );
        if claim.evidence.is_empty() {
            problems.push(format!(
                "{at}: {field} ({}) has no evidence — a claim with nothing to \
                 check is prose wearing a gate's clothes",
                claim.field
            ));
            continue;
        }
        for (number, predicate) in claim.evidence.iter().enumerate() {
            // An empty literal is contained in every text, so `present` and
            // `within` would hold against any file: refused, as a parameter's
            // snippet is, rather than evaluated.
            let literal = match predicate {
                Predicate::Present { literal, .. }
                | Predicate::Absent { literal, .. }
                | Predicate::Within { literal, .. } => literal,
            };
            if literal.trim().is_empty() {
                require_text(
                    problems,
                    at,
                    &format!("{field}.evidence[{number}].literal"),
                    literal,
                    1,
                );
                continue;
            }
            let (file, outcome) = match predicate {
                Predicate::Present { file, literal } => (
                    file,
                    read(&root.join(file)).map(|source| {
                        if source.contains(literal) {
                            None
                        } else {
                            Some(format!("expected to find `{literal}` in {file}"))
                        }
                    }),
                ),
                Predicate::Absent { file, literal } => (
                    file,
                    read(&root.join(file)).map(|source| {
                        if source.contains(literal) {
                            Some(format!("expected NOT to find `{literal}` in {file}"))
                        } else {
                            None
                        }
                    }),
                ),
                Predicate::Within {
                    file,
                    function,
                    literal,
                } => (
                    file,
                    read(&root.join(file)).map(|source| {
                        let bodies = function_bodies(&source, function);
                        if bodies.is_empty() {
                            Some(format!("no function `{function}` in {file}"))
                        } else if bodies.iter().any(|body| body.contains(literal)) {
                            None
                        } else {
                            Some(format!(
                                "expected `{literal}` inside one of the {} `fn {function}` \
                                 in {file}",
                                bodies.len()
                            ))
                        }
                    }),
                ),
            };
            match outcome {
                Err(error) => problems.push(format!(
                    "{at}: {field} names {file}, which could not be read: {error}"
                )),
                Ok(Some(detail)) => problems.push(format!(
                    "{at}: {field} is no longer supported by the code — {detail}. \
                     The card says: \"{}\" (from `{}`). Either the claim is now \
                     false and the prose must change, or the code moved and the \
                     predicate must be re-aimed.",
                    claim.statement, claim.field
                )),
                Ok(None) => {}
            }
        }
    }
}

fn check_parameters(parameters: &[Parameter], at: &str, problems: &mut Vec<String>) {
    if parameters.is_empty() {
        problems.push(format!(
            "{at}: `parameters` is empty — every method here has at least one \
             threshold, cutoff or default, and a card claiming none is a card \
             nobody filled in"
        ));
    }
    for (index, parameter) in parameters.iter().enumerate() {
        let field = format!("parameters[{index}]");
        require_text(problems, at, &format!("{field}.name"), &parameter.name, 1);
        require_text(
            problems,
            at,
            &format!("{field}.summary"),
            &parameter.summary,
            MIN_PROSE_CHARS,
        );
        require_text(
            problems,
            at,
            &format!("{field}.default"),
            &parameter.default,
            1,
        );
        require_text(problems, at, &format!("{field}.units"), &parameter.units, 1);
        require_text(
            problems,
            at,
            &format!("{field}.allowed_range"),
            &parameter.allowed_range,
            1,
        );
        require_text(
            problems,
            at,
            &format!("{field}.effect"),
            &parameter.effect,
            MIN_PROSE_CHARS,
        );
        require_text(
            problems,
            at,
            &format!("{field}.code.file"),
            &parameter.code.file,
            1,
        );
        require_text(
            problems,
            at,
            &format!("{field}.code.literal"),
            &parameter.code.literal,
            1,
        );
    }
}

/// Conventions, error budget, validity, scaling and validation status — the
/// half of the card that describes what the method is and is not good for.
/// Which error-budget terms a method contributes, or a written argument that it
/// contributes none.
///
/// Exactly one of the two, and neither may be silence. The list being empty
/// used to be refused outright, on the reasoning that "this method contributes
/// nothing to the budget" is a claim that should be hard to make. It is — and
/// it is also sometimes true, for a method that produces no energy the budget
/// describes an interval about. Forcing such a card to name a term anyway would
/// have it invent one, which is the failure this whole gate exists to prevent,
/// one level up.
fn check_budget_terms(term: &ErrorTerm, at: &str, problems: &mut Vec<String>) {
    match (term.budget_terms.is_empty(), term.no_budget_term.as_deref()) {
        (true, None) => problems.push(format!(
            "{at}: `error_term.budget_terms` is empty and `no_budget_term` does not \
             say why. A method that contributes no term to the budget must argue it \
             in that field; a method that contributes one must list it here"
        )),
        (true, Some(reason)) => require_text(
            problems,
            at,
            "error_term.no_budget_term",
            reason,
            MIN_PROSE_CHARS,
        ),
        (false, Some(_)) => problems.push(format!(
            "{at}: `error_term.budget_terms` names terms and `no_budget_term` also \
             explains their absence; exactly one of the two applies"
        )),
        (false, None) => {}
    }
    for (index, term) in term.budget_terms.iter().enumerate() {
        require_text(
            problems,
            at,
            &format!("error_term.budget_terms[{index}]"),
            term,
            1,
        );
    }
}

fn check_status(card: &Card, at: &str, problems: &mut Vec<String>) {
    let conventions = &card.conventions;
    for (name, value) in [
        ("units", &conventions.units),
        ("signs", &conventions.signs),
        (
            "orbital_phase_and_ordering",
            &conventions.orbital_phase_and_ordering,
        ),
        ("normalization", &conventions.normalization),
        ("frozen_core", &conventions.frozen_core),
    ] {
        require_text(
            problems,
            at,
            &format!("conventions.{name}"),
            value,
            MIN_PROSE_CHARS,
        );
    }

    check_budget_terms(&card.error_term, at, problems);

    require_text(
        problems,
        at,
        "error_term.estimation",
        &card.error_term.estimation,
        MIN_PROSE_CHARS,
    );

    require_prose_list(problems, at, "validity.domain", &card.validity.domain);
    require_prose_list(
        problems,
        at,
        "validity.limitations",
        &card.validity.limitations,
    );
    require_prose_list(
        problems,
        at,
        "validity.failure_modes",
        &card.validity.failure_modes,
    );

    require_text(
        problems,
        at,
        "scaling.formal_time",
        &card.scaling.formal_time,
        1,
    );
    require_text(
        problems,
        at,
        "scaling.formal_memory",
        &card.scaling.formal_memory,
        1,
    );
    require_stated(problems, at, "scaling.measured", &card.scaling.measured);

    require_prose_list(problems, at, "validation.tests", &card.validation.tests);
    require_stated(
        problems,
        at,
        "validation.benchmark_sets",
        &card.validation.benchmark_sets,
    );
    require_stated(
        problems,
        at,
        "validation.deviations",
        &card.validation.deviations,
    );
    require_stated(
        problems,
        at,
        "reference_deviations",
        &card.reference_deviations,
    );
}

/// Substring containment with word boundaries where the literal has them.
///
/// A plain `contains` let a card pin the default `"1"` and pass against a line
/// containing `1e-7` — a gate satisfied by a digit that appears anywhere. When
/// the literal starts or ends in an identifier character, the match must not
/// extend an identifier or number on that side; punctuation-delimited literals
/// (`convergence: 1e-8,`) behave exactly as before.
fn contains_bounded(text: &str, literal: &str) -> bool {
    if literal.is_empty() {
        return false;
    }
    let is_word = |c: char| c.is_alphanumeric() || c == '_' || c == '.';
    let head_bound = literal.chars().next().is_some_and(is_word);
    let tail_bound = literal.chars().next_back().is_some_and(is_word);
    let mut from = 0;
    while let Some(offset) = text[from..].find(literal) {
        let start = from + offset;
        let end = start + literal.len();
        let ok_before = !head_bound || !text[..start].chars().next_back().is_some_and(is_word);
        let ok_after = !tail_bound || !text[end..].chars().next().is_some_and(is_word);
        if ok_before && ok_after {
            return true;
        }
        // One character on, not one byte: `start` is where a match began, and
        // the next byte is inside that character when it is not ASCII.
        from = start + text[start..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// Check the card against the code it describes.
fn check_against_code(card: &Card, method: &Method, root: &Path, problems: &mut Vec<String>) {
    let at = &method.relative;

    if card.identity.module_path != method.module_path {
        problems.push(format!(
            "{at}: `identity.module_path` says {:?} but the file sits at {:?}",
            card.identity.module_path, method.module_path
        ));
    }

    let documented: BTreeSet<&str> = card
        .identity
        .entry_points
        .iter()
        .map(String::as_str)
        .collect();
    let implemented: BTreeSet<&str> = method.entry_points.iter().map(String::as_str).collect();
    for missing in implemented.difference(&documented) {
        problems.push(format!(
            "{at}: `{missing}` is a method entry point in the source but is not in \
             `identity.entry_points` — a method added to an existing module is still \
             a method that needs documenting"
        ));
    }
    for extra in documented.difference(&implemented) {
        problems.push(format!(
            "{at}: `identity.entry_points` lists `{extra}`, which the source no longer defines"
        ));
    }

    for (index, parameter) in card.parameters.iter().enumerate() {
        let field = format!("parameters[{index}] ({})", parameter.name);
        if !parameter.code.literal.contains(parameter.default.trim()) {
            problems.push(format!(
                "{at}: {field} documents the default {:?}, which does not appear in the \
                 code snippet it points at ({:?}) — the documented value must be the \
                 one the code carries, not one written beside it",
                parameter.default, parameter.code.literal
            ));
            continue;
        }
        let path = root.join(&parameter.code.file);
        match read(&path) {
            Err(err) => problems.push(format!(
                "{at}: {field} points at {}, which cannot be read ({err})",
                parameter.code.file
            )),
            Ok(text) => {
                if !contains_bounded(&text, &parameter.code.literal) {
                    problems.push(format!(
                        "{at}: {field} claims {} contains {:?}, and it does not. Either the \
                         default changed and the card did not, or the line was reformatted; \
                         documented defaults are read from the code, so this is a failure \
                         either way",
                        parameter.code.file, parameter.code.literal
                    ));
                }
            }
        }
    }
}

/// Run the gate. Returns the number of method modules checked.
///
/// # Errors
/// Returns [`QError::InvalidInput`] listing every problem found, or an
/// [`QError::Io`] if the workspace cannot be read.
pub fn check(root: &Path) -> Result<usize> {
    let (methods, mut problems) = discover(root)?;
    if methods.is_empty() {
        return Err(QError::InvalidInput {
            field: "workspace".into(),
            message: format!(
                "no method modules found under {} — a gate that checks nothing \
                 passes vacuously, which is worse than no gate",
                root.display()
            ),
        });
    }

    for method in &methods {
        if !method.card.is_file() {
            problems.push(format!(
                "{}: no method card. Every public method ships one at {} \
                 (so that no method ever merges without it)",
                method.relative,
                card_path(Path::new(&method.relative)).display()
            ));
            continue;
        }
        let text = read(&method.card)?;
        match serde_json::from_str::<Card>(&text) {
            Err(err) => problems.push(format!(
                "{}: card does not parse: {err}",
                method.card.display()
            )),
            Ok(card) => {
                check_contents(root, &card, &method.relative, &mut problems);
                check_against_code(&card, method, root, &mut problems);
            }
        }
    }

    if problems.is_empty() {
        Ok(methods.len())
    } else {
        Err(QError::InvalidInput {
            field: "method-card".into(),
            message: format!(
                "{} problem(s):\n  - {}",
                problems.len(),
                problems.join("\n  - ")
            ),
        })
    }
}

/// Workspace root, from the compile-time manifest location.
pub fn default_root() -> PathBuf {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.pop(); // tools/
    path.pop(); // workspace root
    path
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> PathBuf {
        default_root()
    }

    /// A scratch workspace, removed when the test ends.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("card-check-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("scratch dir");
            Self(path)
        }

        fn write(&self, relative: &str, contents: &str) {
            let path = self.0.join(relative);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).expect("parent dir");
            }
            std::fs::write(path, contents).expect("write");
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// The gate as CI runs it. This is the check itself, not a check of it.
    #[test]
    fn the_workspace_passes_the_gate() {
        match check(&root()) {
            Ok(count) => assert!(count >= 9, "only {count} method modules discovered"),
            Err(err) => panic!("{err}"),
        }
    }

    #[test]
    fn electric_moment_entry_point_requires_publication() {
        assert_eq!(
            entry_points("pub fn moments(ctx: &Ctx) -> Result<Moments> {\n}\n"),
            BTreeSet::from(["moments()".to_string()])
        );
        assert!(
            entry_points("pub(super) fn moments(ctx: &Ctx) -> Result<Moments> {\n}\n").is_empty()
        );
    }

    /// Discovery has to actually find things, or every other test here is
    /// asserting properties of the empty set.
    #[test]
    fn discovery_finds_the_phase_zero_methods() {
        let (methods, orphans) = discover(&root()).expect("discover");
        let found: BTreeSet<&str> = methods.iter().map(|m| m.module_path.as_str()).collect();
        for expected in [
            "qemicore_scf::rhf",
            "qemicore_scf::uhf",
            "qemicore_scf::rohf",
            "qemicore_ints::backend::native::mcmurchie_davidson",
            "qemicore_ints::backend::native::s_only",
            "qemicore_dft::functional::lda",
            "qemicore_dft::functional::pbe",
            "qemicore_dft::functional::b3lyp",
            "qemicore_dft::functional::mixture",
            "qemicore_dft::contribution",
        ] {
            assert!(found.contains(expected), "{expected} was not discovered");
        }
        assert!(orphans.is_empty(), "{orphans:?}");
    }

    /// The failure path the whole gate exists for: a method with no card must
    /// break the build. Exercised end to end, through discovery, on a workspace
    /// that contains nothing else.
    #[test]
    fn a_method_without_a_card_fails_the_gate() {
        let scratch = Scratch::new("uncarded");
        scratch.write(
            "Cargo.toml",
            "[workspace]\nmembers = [\n    \"crates/thing\",\n]\n",
        );
        scratch.write(
            "crates/thing/src/newmethod.rs",
            "//! A method someone added.\nimpl Functional for Newcomer {\n}\n",
        );

        let err = check(&scratch.0).expect_err("an uncarded method must fail the gate");
        assert_eq!(err.code(), "INVALID_INPUT");
        assert_eq!(err.exit_code(), 2);
        let message = err.to_string();
        assert!(
            message.contains("newmethod.rs") && message.contains("no method card"),
            "{message}"
        );
    }

    /// The same workspace passes once the card is there — otherwise the test
    /// above would also pass for a gate that rejects everything.
    #[test]
    fn the_same_method_passes_once_carded() {
        let scratch = Scratch::new("carded");
        scratch.write(
            "Cargo.toml",
            "[workspace]\nmembers = [\n    \"crates/thing\",\n]\n",
        );
        scratch.write(
            "crates/thing/src/newmethod.rs",
            "//! A method someone added.\nconst LIMIT: f64 = 1e-7;\nimpl Functional for Newcomer {\n}\n",
        );
        let card = minimal_card();
        scratch.write("crates/thing/src/newmethod.card.json", &card);

        let count = check(&scratch.0).expect("a carded method passes");
        assert_eq!(count, 1);
    }

    #[test]
    fn the_parameter_drift_gate_normalizes_crlf_too() {
        let scratch = Scratch::new("carded-crlf");
        scratch.write(
            "Cargo.toml",
            "[workspace]\nmembers = [\n    \"crates/thing\",\n]\n",
        );
        scratch.write(
            "crates/thing/src/newmethod.rs",
            "const LIMIT: f64 =\r\n    1e-7;\r\nimpl Functional for Newcomer {\r\n}\r\n",
        );
        let mut card: serde_json::Value = serde_json::from_str(&minimal_card()).expect("card");
        card["parameters"][0]["code"]["literal"] = "const LIMIT: f64 =\n    1e-7;".into();
        scratch.write("crates/thing/src/newmethod.card.json", &card.to_string());
        assert_eq!(check(&scratch.0).expect("multiline default on CRLF"), 1);
        // Normalization must not hide a real default-value drift.
        scratch.write(
            "crates/thing/src/newmethod.rs",
            "const LIMIT: f64 =\r\n    1e-6;\r\nimpl Functional for Newcomer {\r\n}\r\n",
        );
        assert!(check(&scratch.0).is_err());
    }

    /// A card whose module has been renamed or deleted describes nothing, and a
    /// card describing nothing is how a manual acquires a section for a method
    /// that no longer exists.
    #[test]
    fn a_card_without_a_method_fails_the_gate() {
        let scratch = Scratch::new("orphan");
        scratch.write(
            "Cargo.toml",
            "[workspace]\nmembers = [\n    \"crates/thing\",\n]\n",
        );
        scratch.write(
            "crates/thing/src/renamed.rs",
            "//! A method someone renamed.\nconst LIMIT: f64 = 1e-7;\nimpl Functional for Newcomer {\n}\n",
        );
        scratch.write("crates/thing/src/newmethod.card.json", &minimal_card());

        let message = check(&scratch.0)
            .expect_err("an orphaned card must fail")
            .to_string();
        assert!(message.contains("card without a method"), "{message}");
    }

    /// A card for the scratch method above: complete, and bound to its own code.
    fn minimal_card() -> String {
        serde_json::json!({
            "schema": SCHEMA_ID,
            "identity": {
                "name": "Newcomer",
                "aliases": [],
                "module_path": "thing::newmethod",
                "entry_points": ["Newcomer"],
                "version_introduced": "0.0.0",
                "phase": 0
            },
            "theory": {
                "algorithm": "A fixture used by the gate's own tests.",
                "equations": [{"latex": "E = 0", "cites": "fixture"}],
                "equation_source": "None; this module exists only inside a test."
            },
            "citations": [{
                "key": "fixture",
                "reference": "No reference: this is a fixture, not a method.",
                "covers": "The equation above, which is a placeholder."
            }],
            "parameters": [{
                "name": "limit",
                "summary": "A threshold, present so the drift check has something to bind to.",
                "default": "1e-7",
                "units": "Hartree",
                "allowed_range": "(0, 1)",
                "effect": "Lowering it tightens the fixture and costs nothing.",
                "code": {"file": "crates/thing/src/newmethod.rs", "literal": "const LIMIT: f64 = 1e-7;"}
            }],
            "conventions": {
                "units": "Atomic units throughout, as everywhere in this workspace.",
                "signs": "No sign convention: the fixture computes nothing.",
                "orbital_phase_and_ordering": "Not applicable to a test fixture.",
                "normalization": "Not applicable to a test fixture.",
                "frozen_core": "Not applicable: there are no electrons here."
            },
            "error_term": {
                "budget_terms": ["numeric"],
                "estimation": "Not estimated; the fixture returns nothing."
            },
            "validity": {
                "domain": ["The gate's own test suite, and nothing else."],
                "limitations": ["It is not a method; it is a fixture."],
                "failure_modes": ["None: it never runs outside these tests."]
            },
            "scaling": {
                "formal_time": "O(1)",
                "formal_memory": "O(1)",
                "measured": {"not_yet": "Never measured; there is nothing to measure."}
            },
            "validation": {
                "tests": ["card-check: the_same_method_passes_once_carded"],
                "benchmark_sets": {"not_yet": "None; a fixture is not benchmarked."},
                "deviations": {"not_yet": "None; there is no reference to deviate from."}
            },
            "reference_deviations": {"not_yet": "No reference implementation exists."},
            "claims": [{
                "field": "theory.summary",
                "statement": "The fixture method is reached through the Functional trait rather than a free function.",
                "evidence": [{
                    "kind": "present",
                    "file": "crates/thing/src/newmethod.rs",
                    "literal": "impl Functional for Newcomer"
                }]
            }]
        })
        .to_string()
    }

    /// Mutate one field of the fixture card and re-run the gate against the
    /// scratch workspace.
    fn gate_with_mutated_card(name: &str, mutate: impl FnOnce(&mut serde_json::Value)) -> String {
        let scratch = Scratch::new(name);
        scratch.write(
            "Cargo.toml",
            "[workspace]\nmembers = [\n    \"crates/thing\",\n]\n",
        );
        scratch.write(
            "crates/thing/src/newmethod.rs",
            "//! A method someone added.\nconst LIMIT: f64 = 1e-7;\nimpl Functional for Newcomer {\n}\n",
        );
        let mut card: serde_json::Value =
            serde_json::from_str(&minimal_card()).expect("fixture card parses");
        mutate(&mut card);
        scratch.write("crates/thing/src/newmethod.card.json", &card.to_string());

        check(&scratch.0)
            .expect_err("the mutated card must fail")
            .to_string()
    }

    /// An emptied field is the "looks complete" card, and must fail.
    #[test]
    fn an_empty_field_is_rejected() {
        let message = gate_with_mutated_card("empty-field", |card| {
            card["conventions"]["frozen_core"] = serde_json::json!("");
        });
        assert!(message.contains("conventions.frozen_core"), "{message}");
    }

    /// A field filled with a placeholder is the same failure wearing a hat.
    #[test]
    fn a_placeholder_field_is_rejected() {
        let message = gate_with_mutated_card("placeholder", |card| {
            card["error_term"]["estimation"] = serde_json::json!("TODO");
        });
        assert!(message.contains("error_term.estimation"), "{message}");
    }

    /// A missing section must fail rather than default to "unspecified".
    #[test]
    fn a_missing_section_is_rejected() {
        let message = gate_with_mutated_card("missing-section", |card| {
            card.as_object_mut().expect("object").remove("scaling");
        });
        assert!(message.contains("scaling"), "{message}");
    }

    /// A misspelled field would otherwise be silently ignored, leaving the real
    /// field missing and the card looking full.
    #[test]
    fn an_unknown_field_is_rejected() {
        let message = gate_with_mutated_card("unknown-field", |card| {
            card["scalingg"] = serde_json::json!({});
        });
        assert!(message.contains("scalingg"), "{message}");
    }

    /// An equation that cites a key the card does not define.
    #[test]
    fn an_unresolved_equation_citation_is_rejected() {
        let message = gate_with_mutated_card("dangling-citation", |card| {
            card["theory"]["equations"][0]["cites"] = serde_json::json!("szabo1996");
        });
        assert!(message.contains("resolve to a citation"), "{message}");
    }

    /// A new implementation in an existing module, undocumented.
    #[test]
    fn an_undocumented_entry_point_is_rejected() {
        let message = gate_with_mutated_card("entry-points", |card| {
            card["identity"]["entry_points"] = serde_json::json!(["Somethingelse"]);
        });
        assert!(message.contains("Newcomer"), "{message}");
    }

    /// The drift check, from the card side: a default that is not in the snippet
    /// it points at.
    #[test]
    fn a_default_the_snippet_does_not_contain_is_rejected() {
        let message = gate_with_mutated_card("default-mismatch", |card| {
            card["parameters"][0]["default"] = serde_json::json!("1e-9");
        });
        assert!(
            message.contains("does not appear in the code snippet"),
            "{message}"
        );
    }

    /// A claim whose `present` predicate no longer holds.
    ///
    /// The prose-binding counterpart of the numeric drift check, and the failure
    /// that would have caught four of this project's nine documented
    /// disagreements between a card and the code beside it.
    #[test]
    fn a_claim_the_code_no_longer_supports_is_rejected() {
        let message = gate_with_mutated_card("claim-present", |card| {
            card["claims"][0]["evidence"] = serde_json::json!([{
                "kind": "present",
                "file": "crates/thing/src/newmethod.rs",
                "literal": "fn a_function_that_does_not_exist"
            }]);
        });
        assert!(
            message.contains("no longer supported by the code"),
            "{message}"
        );
        // The message must name the sentence to rewrite, not only the predicate.
        assert!(message.contains("The card says"), "{message}");
    }

    /// An `absent` predicate that has become false.
    ///
    /// This is the direction that guards a claim which is true only while
    /// something stays deleted — a wrong label reintroduced, for instance.
    #[test]
    fn a_claim_whose_absent_predicate_fires_is_rejected() {
        let message = gate_with_mutated_card("claim-absent", |card| {
            card["claims"][0]["evidence"] = serde_json::json!([{
                "kind": "absent",
                "file": "crates/thing/src/newmethod.rs",
                "literal": "const LIMIT"
            }]);
        });
        assert!(message.contains("expected NOT to find"), "{message}");
    }

    /// A `within` predicate pointing at a function that is not there.
    #[test]
    fn a_claim_naming_a_missing_function_is_rejected() {
        let message = gate_with_mutated_card("claim-within", |card| {
            card["claims"][0]["evidence"] = serde_json::json!([{
                "kind": "within",
                "file": "crates/thing/src/newmethod.rs",
                "function": "no_such_function",
                "literal": "anything"
            }]);
        });
        assert!(
            message.contains("no function `no_such_function`"),
            "{message}"
        );
    }

    /// A predicate whose literal is blank, which every file contains.
    #[test]
    fn a_claim_with_a_blank_literal_is_rejected() {
        let message = gate_with_mutated_card("claim-blank-literal", |card| {
            card["claims"][0]["evidence"] = serde_json::json!([{
                "kind": "present",
                "file": "crates/thing/src/newmethod.rs",
                "literal": " "
            }]);
        });
        assert!(
            message.contains("claims[0].evidence[0].literal"),
            "{message}"
        );
    }

    /// An empty budget-term list needs an argument, not silence.
    #[test]
    fn an_empty_budget_term_list_needs_a_reason() {
        let message = gate_with_mutated_card("no-terms", |card| {
            card["error_term"]["budget_terms"] = serde_json::json!([]);
        });
        assert!(
            message.contains("does not \nsay why") || message.contains("say why"),
            "{message}"
        );
    }

    /// Naming terms *and* explaining their absence is incoherent, and the two
    /// fields being mutually exclusive is what stops a card carrying a stale
    /// justification after it grew a real term.
    #[test]
    fn a_card_cannot_both_name_terms_and_excuse_having_none() {
        let message = gate_with_mutated_card("both", |card| {
            card["error_term"]["no_budget_term"] =
                serde_json::json!("this method contributes nothing to the budget at all");
        });
        assert!(message.contains("exactly one of the two"), "{message}");
    }

    /// A claim with no evidence at all, which is the artefact this section
    /// exists to stop.
    #[test]
    fn a_claim_without_evidence_is_rejected() {
        let message = gate_with_mutated_card("claim-bare", |card| {
            card["claims"][0]["evidence"] = serde_json::json!([]);
        });
        assert!(
            message.contains("prose wearing a gate's clothes"),
            "{message}"
        );
    }

    /// And a card that binds nothing at all.
    #[test]
    fn a_card_with_no_claims_is_rejected() {
        let message = gate_with_mutated_card("claim-none", |card| {
            card["claims"] = serde_json::json!([]);
        });
        assert!(message.contains("`claims` is empty"), "{message}");
    }

    /// A `{` inside a string must not extend a body over its neighbour.
    ///
    /// The audit's demonstrated spurious PASS: with plain brace counting, the
    /// unbalanced brace in `a`'s string swallowed `b` into `a`'s body, so a
    /// `within(a, …)` matched a literal that lives in `b` — a claim passing on
    /// evidence that is not there. The old doc comment asserted this scanner
    /// could only fail spuriously, never pass spuriously; this is the
    /// counterexample, kept as a permanent control.
    #[test]
    fn a_brace_in_a_string_does_not_leak_the_next_function_into_the_body() {
        let source = r#"
fn a() {
    let trap = "{";
    let x = 1;
}
fn b() {
    let marker_in_b = 2;
}
"#;
        let a = function_bodies(source, "a");
        assert_eq!(a.len(), 1, "one body for a");
        assert!(
            !a[0].contains("marker_in_b"),
            "a's body swallowed b's: {:?}",
            a[0]
        );
        assert!(a[0].contains("let x = 1"), "a's own body survives");
        let b = function_bodies(source, "b");
        assert_eq!(b.len(), 1);
        assert!(b[0].contains("marker_in_b"));
    }

    /// A `}` inside a string must not truncate the body early.
    #[test]
    fn a_closing_brace_in_a_string_does_not_truncate_the_body() {
        let source = "fn a() {\n    let trap = \"}\";\n    let after_the_trap = 1;\n}\n";
        let bodies = function_bodies(source, "a");
        assert_eq!(bodies.len(), 1);
        assert!(
            bodies[0].contains("after_the_trap"),
            "the body ended at the string's brace: {:?}",
            bodies[0]
        );
    }

    /// Braces in comments — line, block, and *nested* block — are not counted.
    #[test]
    fn braces_in_comments_are_not_counted() {
        let source = r"
fn a() {
    // }
    /* { /* { */ } */
    let survives = 1;
}
fn b() { let other = 2; }
";
        let bodies = function_bodies(source, "a");
        assert_eq!(bodies.len(), 1);
        assert!(bodies[0].contains("survives"));
        assert!(!bodies[0].contains("other"));
    }

    /// A bodiless trait declaration binds to nothing, not to its neighbour.
    ///
    /// The audit's second spurious-pass route: `fn evaluate(&self) -> f64;` has
    /// no body, and the old scanner bound it to the next `{` in the file —
    /// whatever item that belonged to.
    #[test]
    fn a_trait_declaration_does_not_borrow_the_next_body() {
        let source = r"
trait T {
    fn evaluate(&self) -> f64;
}
impl S {
    fn helper(&self) {
        let stolen_marker = 1;
    }
}
";
        let bodies = function_bodies(source, "evaluate");
        assert!(
            bodies.is_empty(),
            "a declaration with no body matched: {bodies:?}"
        );
    }

    /// A char escape carrying braces — `'\u{41}'` — is not structure.
    #[test]
    fn char_escapes_and_lifetimes_are_lexed_correctly() {
        let source = r"
fn a<'x>(v: &'x str) -> char {
    let c = '\u{41}';
    let d: &'static str = v;
    let survives = d.len();
    '{'
}
fn b() { let other = 1; }
";
        let bodies = function_bodies(source, "a");
        assert_eq!(bodies.len(), 1, "lifetimes must not eat the body");
        assert!(bodies[0].contains("survives"));
        assert!(!bodies[0].contains("other"), "char braces leaked structure");
    }

    /// A signature mentioned in a comment or string is not a function.
    #[test]
    fn a_signature_in_prose_is_not_a_body() {
        let source = r#"
/// Calls `fn target` twice.
fn other() {
    let s = "fn target";
    let real = 1;
}
"#;
        assert!(
            function_bodies(source, "target").is_empty(),
            "a mention in prose was bound to a body"
        );
    }

    /// CRLF sources match multiline literals after the read seam normalizes.
    #[test]
    fn a_crlf_source_matches_a_multiline_literal() {
        let dir = std::env::temp_dir().join(format!("card-check-crlf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("crlf.rs");
        std::fs::write(&path, "fn a() {\r\n    one();\r\n    two();\r\n}\r\n").expect("write");
        let text = read(&path).expect("read");
        std::fs::remove_dir_all(&dir).ok();
        assert!(
            text.contains("one();\n    two();"),
            "the \\r survived the read seam and multiline literals cannot match"
        );
    }

    /// Discovery survives the impl spellings rustfmt and generics produce.
    ///
    /// The line-based scanner required `impl Trait for Type` on one line with
    /// no generics and no path — so a formatting change or a `<T>` silently
    /// dropped a method module out of discovery, card and all.
    #[test]
    fn discovery_handles_generic_multiline_and_path_qualified_impls() {
        let source = r"
impl<T: Clone> Functional for Generic<T> {
    fn evaluate(&self) {}
}
impl crate::fock::FockContribution
    for Multiline
{
    fn go(&self) {}
}
impl FockContribution<crate::complex::Complex> for PathInGenerics {
    fn go(&self) {}
}
";
        let found = entry_points(source);
        assert!(found.contains("Generic"), "generic impl missed: {found:?}");
        assert!(
            found.contains("Multiline"),
            "multiline impl missed: {found:?}"
        );
        assert!(
            found.contains("PathInGenerics"),
            "impl with a path in the trait's generics missed: {found:?}"
        );
    }

    /// A trait merely *mentioned* is still not an implementation.
    #[test]
    fn discovery_ignores_impl_in_prose_and_unrelated_traits() {
        let source = r"
/// This type does not impl Functional for anyone.
impl Debug for Thing {}
";
        assert!(entry_points(source).is_empty());
    }

    /// A one-character default cannot pass against a longer number.
    ///
    /// `contains("1")` matched the `1` inside `1e-7`, so a sloppy card's
    /// default was checked against nothing.
    #[test]
    fn the_default_check_respects_boundaries() {
        assert!(!contains_bounded("threshold: 1e-7,", "1"));
        assert!(contains_bounded("depth: 1,", "1"));
        assert!(contains_bounded("convergence: 1e-8,", "convergence: 1e-8,"));
        assert!(!contains_bounded(
            "stall_iterations_x: 8,",
            "stall_iterations: 8"
        ));
        // A rejected match that starts with a multi-byte character: the scan
        // resumes after the character, not inside it.
        assert!(!contains_bounded("α: 10", "α: 1"));
        assert!(contains_bounded("α: 10, α: 1,", "α: 1"));
    }

    /// `within` must consider every function of that name, because trait impls
    /// share method names — `functional/pbe.rs` has six `fn evaluate`.
    ///
    /// Taking the first match would bind a claim to whichever impl came earliest
    /// in the file, which passes or fails for reasons unrelated to the claim.
    #[test]
    fn within_searches_every_function_of_that_name() {
        let source = "impl A { fn evaluate(&self) { first_marker(); } }\n\
                      impl B { fn evaluate(&self) { second_marker(); } }";
        let bodies = function_bodies(source, "evaluate");
        assert_eq!(bodies.len(), 2, "found {} bodies", bodies.len());
        assert!(bodies.iter().any(|b| b.contains("second_marker")));
    }

    /// The word-boundary rule, so a claim about `eigh` is not satisfied by
    /// something inside `eigh_inner`.
    #[test]
    fn within_does_not_match_a_longer_function_name() {
        let source = "fn eigh_inner() { marker(); }";
        assert!(function_bodies(source, "eigh").is_empty());
    }

    /// The drift check, from the code side: the card and its snippet agree with
    /// each other and disagree with the source. This is the failure that fires
    /// when someone edits a default and forgets the card.
    #[test]
    fn a_snippet_the_code_does_not_contain_is_rejected() {
        let message = gate_with_mutated_card("code-drift", |card| {
            card["parameters"][0]["default"] = serde_json::json!("1e-9");
            card["parameters"][0]["code"]["literal"] =
                serde_json::json!("const LIMIT: f64 = 1e-9;");
        });
        assert!(message.contains("and it does not"), "{message}");
    }

    /// The live instance of that check: the RHF card's convergence default is
    /// the one `driver.rs` compiles in. Changing either side breaks this.
    #[test]
    fn the_rhf_card_tracks_the_scf_convergence_default() {
        let card_text = read(&root().join("crates/qemicore-scf/src/rhf.card.json")).expect("card");
        let card: Card = serde_json::from_str(&card_text).expect("parse");
        let convergence = card
            .parameters
            .iter()
            .find(|p| p.name == "convergence")
            .expect("the RHF card documents the convergence threshold");
        assert_eq!(convergence.code.file, "crates/qemicore-scf/src/driver.rs");

        let driver = read(&root().join(&convergence.code.file)).expect("driver.rs");
        assert!(driver.contains(&convergence.code.literal));
        assert!(
            convergence
                .code
                .literal
                .contains(convergence.default.trim())
        );

        // Negative control: the same check against a value the code does not
        // carry must fail, or the assertions above would pass for anything.
        assert!(!driver.contains("convergence: 1e-7,"));
    }

    /// Column zero is the rule that keeps test fixtures out of the method set.
    #[test]
    fn indented_implementations_are_not_methods() {
        let source = "fn t() {\n        impl FockContribution for Null {\n        }\n}\n\
                      impl Functional for Real {\n}\n";
        let found = entry_points(source);
        assert!(found.contains("Real"));
        assert!(!found.contains("Null"), "{found:?}");
    }

    /// A `;` inside an array type in the signature is not the end of a
    /// declaration.
    ///
    /// `fn f(...) -> Result<(f64, Vec<[f64; 3]>)> { ... }` was read as a
    /// declaration with no body, because the first `;` in the text sits inside
    /// `[f64; 3]`. Every `within` claim aimed at such a function failed with
    /// "no function", which points the reader at the prose instead of at the
    /// parser. Found when the first claims against `qemicore_opt::rfo` were
    /// written.
    #[test]
    fn an_array_type_in_the_signature_does_not_hide_the_body() {
        let source = "fn take(v: Vec<[f64; 3]>) -> [u8; 4] {\n    let marker = 1;\n}\n";
        let bodies = function_bodies(source, "take");
        assert_eq!(bodies.len(), 1, "{bodies:?}");
        assert!(bodies[0].contains("let marker = 1;"), "{bodies:?}");
    }

    /// A real declaration still has no body.
    #[test]
    fn a_declaration_without_a_body_is_not_a_function_body() {
        assert!(function_bodies("fn declared(v: [u8; 2]) -> u8;\n", "declared").is_empty());
    }

    /// A generic entry point is still an entry point.
    ///
    /// `pub fn run<F>(...)` split at the `(` as `run<F>`, matched nothing, and
    /// dropped out of discovery with its card — the free-function twin of the
    /// long-impl-header bug the scan above already carries a comment about.
    /// It was found by the first generic entry point in the workspace,
    /// `qemicore_opt::rfo::run`, for which the gate cheerfully reported
    /// "every card complete" while no card existed.
    #[test]
    fn a_generic_entry_point_is_still_one() {
        let found = entry_points("pub fn run<F>(ctx: &Ctx, f: F) -> Result<()> {\n}\n");
        assert!(found.contains("run()"), "{found:?}");
        let bounded = entry_points("pub fn run_with<F: Fn(u8)>(f: F) {\n}\n");
        assert!(bounded.contains("run_with()"), "{bounded:?}");
    }

    #[test]
    fn observation_fitting_entry_point_requires_card_coverage() {
        let source = "pub fn run_observed<'ctx>(ctx: &'ctx Ctx) -> Result<Fitted<'ctx>> {\n}\n";
        assert_eq!(
            entry_points(source),
            BTreeSet::from(["run_observed()".into()])
        );
        assert!(entry_points(&source.replace("run_observed", "observation_helper")).is_empty());
    }

    #[test]
    fn owned_report_orchestration_requires_card_coverage() {
        let source = "pub fn run_report<'ctx>(ctx: &'ctx Ctx) -> Result<Report<'ctx>> {\n}\n";
        assert_eq!(
            entry_points(source),
            BTreeSet::from(["run_report()".into()])
        );
        assert!(entry_points(&source.replace("pub fn", "pub(super) fn")).is_empty());
    }

    #[test]
    fn typed_fitting_attempt_entry_points_require_card_coverage() {
        for name in ["attempt", "attempt_observed"] {
            let source =
                format!("pub fn {name}<'ctx>(ctx: &'ctx Ctx) -> Result<Attempt<'ctx>> {{\n}}\n");
            assert_eq!(entry_points(&source), BTreeSet::from([format!("{name}()")]));
            assert!(entry_points(&source.replace("pub fn", "pub(super) fn")).is_empty());
        }
    }

    #[test]
    fn static_and_directional_ks_entry_points_require_card_coverage() {
        for name in ["solve_rks", "solve_uks"] {
            for suffix in ["", "<'ctx>"] {
                let source =
                    format!("pub fn {name}{suffix}(ctx: &Ctx) -> Result<Response> {{\n}}\n");
                assert_eq!(entry_points(&source), BTreeSet::from([format!("{name}()")]));
                assert!(entry_points(&source.replace("pub fn", "pub(super) fn")).is_empty());
            }
        }
    }

    #[test]
    fn analytic_ir_entry_point_is_discovered_with_lifetime_and_callback_parameters() {
        let source = "pub fn infrared_response<'a, F>(\n    ctx: &'a Ctx, f: F,\n) -> Result<InfraredResponse<'a>>\nwhere F: FnMut(&Ctx, &[[f64; 3]]) -> Result<[f64; 3]>,\n{\n}\n";
        assert_eq!(
            entry_points(source),
            BTreeSet::from(["infrared_response()".into()])
        );
        assert!(
            entry_points(&source.replace("pub fn infrared_response", "pub fn infrared_helper"))
                .is_empty()
        );
    }

    /// A trait outside the method set is not a method, or every `impl Debug`
    /// would demand a card.
    #[test]
    fn unrelated_implementations_are_not_methods() {
        assert!(entry_points("impl Debug for Thing {\n}\n").is_empty());
        assert!(entry_points("pub fn build(a: u8) {}\n").is_empty());
    }

    /// The factorization entry points are methods in their own modules and
    /// nowhere else.
    ///
    /// `fit`, `decompose` and `coulomb` are words before they are method names.
    /// Pivoted Cholesky and density fitting went uncarded because no
    /// registration could name them without also naming strangers; the scoped
    /// list is what lets `pub fn fit` mean the density fit in
    /// `qemicore_ints::df` and nothing at all in `qemicore_props::esp::owned`.
    #[test]
    fn scoped_entry_points_are_methods_only_in_their_module() {
        let direct = "pub fn decompose_direct(\n    ctx: &Ctx,\n    basis: &BasisSet,\n    \
                      threshold: f64,\n) -> Result<Cholesky> {\n}\n";
        let fit = "pub fn fit(ctx: &Ctx, basis: &BasisSet, auxiliary: &BasisSet) \
                   -> Result<Fitted> {\n}\n";
        assert_eq!(
            entry_points_in("qemicore_ints::cholesky", direct),
            BTreeSet::from(["decompose_direct()".to_string()])
        );
        assert_eq!(
            entry_points_in("qemicore_ints::df", fit),
            BTreeSet::from(["fit()".to_string()])
        );

        // The same text anywhere else is not a method: in the module whose
        // unrelated `fit` prompted the scoping, in a sibling that is itself
        // scoped for other names, under a path that merely shares a prefix,
        // and in the path-blind scan.
        for elsewhere in [
            "qemicore_props::esp::owned",
            "qemicore_ints::rij",
            "qemicore_ints::df::helper",
            "qemicore_ints::dfx",
            "",
        ] {
            assert!(entry_points_in(elsewhere, fit).is_empty(), "{elsewhere}");
            assert!(entry_points_in(elsewhere, direct).is_empty(), "{elsewhere}");
        }
        assert!(entry_points(fit).is_empty());

        // Column zero and `pub` still decide, as they do for every other name:
        // a fixture, a private helper and a crate-internal function are not
        // entry points, and neither is a neighbour that shares a prefix.
        for not_public in [
            "    pub fn fit(ctx: &Ctx) {}\n",
            "fn fit(ctx: &Ctx) {}\n",
            "pub(crate) fn fit(ctx: &Ctx) {}\n",
            "pub fn fit_metric(ctx: &Ctx) {}\n",
        ] {
            assert!(
                entry_points_in("qemicore_ints::df", not_public).is_empty(),
                "{not_public}"
            );
        }
        assert!(
            entry_points_in(
                "qemicore_ints::cholesky",
                "fn decompose_pairs(ctx: &Ctx) {}\n"
            )
            .is_empty()
        );

        // A scoped module still answers to the workspace-wide names.
        assert_eq!(
            entry_points_in(
                "qemicore_ints::df",
                &format!("{fit}pub fn run(ctx: &Ctx) {{}}\n")
            ),
            BTreeSet::from(["fit()".to_string(), "run()".to_string()])
        );
    }

    /// The point-charge Ewald sum is a dispatched job method whose entry point
    /// is `compute`, a word many numerical modules use. It is a method in
    /// `qemicore_pbc::ewald` and nowhere else, including the private slab
    /// kernel beneath it, whose own `compute` is crate-internal.
    #[test]
    fn ewald_compute_is_a_method_only_in_the_ewald_module() {
        let compute = "pub fn compute(\n    ctx: &Ctx,\n    crystal: &Crystal,\n    \
                       charges: &[Charge],\n    settings: Settings,\n) -> Result<Calculation> {\n}\n";
        assert_eq!(
            entry_points_in("qemicore_pbc::ewald", compute),
            BTreeSet::from(["compute()".to_string()])
        );
        for elsewhere in [
            "qemicore_pbc::ewald::slab",
            "qemicore_pbc::kpoints",
            "qemicore_pbc",
            "qemicore_ints::df",
            "",
        ] {
            assert!(
                entry_points_in(elsewhere, compute).is_empty(),
                "{elsewhere}"
            );
        }
        assert!(entry_points(compute).is_empty());
        // Planning and boundary selection are not methods of their own, and a
        // crate-internal kernel is not an entry point even under this path.
        for not_a_method in [
            "pub fn work_plan(ctx: &Ctx, c: &Crystal) -> Result<Work> {\n}\n",
            "pub fn boundary(periodic: [bool; 3]) -> Result<Boundary> {\n}\n",
            "pub(super) fn compute(ctx: &Ctx) -> Result<Calculation> {\n}\n",
            "    pub fn compute(ctx: &Ctx) {}\n",
            "pub fn compute_all(ctx: &Ctx) {}\n",
        ] {
            assert!(
                entry_points_in("qemicore_pbc::ewald", not_a_method).is_empty(),
                "{not_a_method}"
            );
        }
    }

    /// The regular reciprocal mesh and its symmetry reduction are a method in
    /// `qemicore_pbc::kpoints` and nowhere else. `build` is the commonest
    /// constructor name in the workspace: the Voronoi cell, the SAD guess and
    /// the finite-difference Hessian each define a `pub fn build` of their
    /// own, and none of them is a k mesh.
    #[test]
    fn kpoint_mesh_builders_are_methods_only_in_the_kpoints_module() {
        let build = "pub fn build(\n    ctx: &Ctx,\n    crystal: &Crystal,\n    spec: MeshSpec,\n    \
                     operations: &[Operation],\n    time_reversal: bool,\n    tolerance: Length,\n) \
                     -> Result<Mesh> {\n}\n";
        let detected = "pub fn build_detected(\n    ctx: &Ctx,\n    crystal: &Crystal,\n    \
                        spec: MeshSpec,\n) -> Result<Mesh> {\n}\n";
        assert_eq!(
            entry_points_in("qemicore_pbc::kpoints", &format!("{build}{detected}")),
            BTreeSet::from(["build()".to_string(), "build_detected()".to_string()])
        );
        for elsewhere in [
            "qemicore_pbc::voronoi",
            "qemicore_scf::guess::sad",
            "qemicore_opt::hessian",
            "qemicore_pbc::kpoints::path",
            "qemicore_pbc::ewald",
            "qemicore_pbc",
            "",
        ] {
            assert!(entry_points_in(elsewhere, build).is_empty(), "{elsewhere}");
            assert!(
                entry_points_in(elsewhere, detected).is_empty(),
                "{elsewhere}"
            );
        }
        assert!(entry_points(build).is_empty());
        // The orbit helpers are private, and a neighbour that only shares the
        // prefix, a crate-internal builder and a fixture are not entry points.
        for not_a_method in [
            "fn mapped(index: usize, n: [u32; 3]) -> Result<usize> {\n}\n",
            "fn root(parents: &mut [usize], mut i: usize) -> usize {\n}\n",
            "pub fn build_path(ctx: &Ctx) -> Result<Mesh> {\n}\n",
            "pub(crate) fn build(ctx: &Ctx) -> Result<Mesh> {\n}\n",
            "    pub fn build(ctx: &Ctx) {}\n",
        ] {
            assert!(
                entry_points_in("qemicore_pbc::kpoints", not_a_method).is_empty(),
                "{not_a_method}"
            );
        }
    }

    /// The plane-wave basis is a method in `qemicore_pbc::plane_wave` through
    /// its free constructor. The associated `PlaneWaves::from_cutoff` and the
    /// FFT planner's `Grid::from_cutoff` are indented inside `impl` blocks and
    /// were never visible to the scan, which is why the module went uncarded;
    /// the registration must not turn the FFT grid, or the Coulomb provider
    /// one module below, into the same method.
    #[test]
    fn plane_wave_basis_constructor_is_a_method_only_in_the_plane_wave_module() {
        let free = "pub fn from_cutoff(ctx: &Ctx, lattice: Lattice, cutoff: Energy) \
                    -> Result<PlaneWaves<'_>> {\n}\n";
        assert_eq!(
            entry_points_in("qemicore_pbc::plane_wave", free),
            BTreeSet::from(["from_cutoff()".to_string()])
        );
        for elsewhere in [
            "qemicore_pbc::fftgrid",
            "qemicore_pbc::plane_wave::coulomb",
            "qemicore_pbc::plane_wave::operator",
            "qemicore_pbc::plane_waves",
            "qemicore_pbc",
            "",
        ] {
            assert!(entry_points_in(elsewhere, free).is_empty(), "{elsewhere}");
        }
        assert!(entry_points(free).is_empty());
        // An associated constructor is not a free entry point under any path,
        // and the views a basis hands out are not methods of their own.
        for not_a_method in [
            "impl<'a> PlaneWaves<'a> {\n    pub fn from_cutoff(ctx: &'a Ctx) -> Result<Self> {\n    }\n}\n",
            "pub fn from_cutoff_grid(ctx: &Ctx) -> Result<Grid> {\n}\n",
            "pub(crate) fn from_cutoff(ctx: &Ctx) -> Result<Grid> {\n}\n",
            "fn wave<R: Real>(phase: R, normalization: f64) -> [R; 2] {\n}\n",
        ] {
            assert!(
                entry_points_in("qemicore_pbc::plane_wave", not_a_method).is_empty(),
                "{not_a_method}"
            );
        }
        // The Coulomb provider below it still answers to the workspace-wide name.
        assert_eq!(
            entry_points_in(
                "qemicore_pbc::plane_wave::coulomb",
                "pub fn run<'a>(ctx: &'a Ctx, basis: &'a PlaneWaves<'_>) -> Result<Coulomb<'a>> {\n}\n"
            ),
            BTreeSet::from(["run()".to_string()])
        );
    }

    /// Every scoped registration names a function the workspace still has.
    ///
    /// The failure this guards is the quiet one. A module that loses its entry
    /// point while keeping its card fails as an orphan; a module deleted
    /// *with* its card leaves an entry in [`MODULE_METHOD_FUNCTIONS`] that
    /// matches nothing and says so to nobody.
    ///
    /// The second half is the accident the scoping exists to avoid, checked on
    /// the real tree rather than on a fixture: a file that defines one of the
    /// scoped names at column zero, outside the module it is scoped to, must
    /// not have been drawn into discovery by that name.
    #[test]
    fn scoped_registrations_still_name_real_entry_points() {
        let root = root();
        let (methods, _) = discover(&root).expect("discover");
        for (module, names) in MODULE_METHOD_FUNCTIONS {
            let method = methods
                .iter()
                .find(|m| m.module_path == module)
                .unwrap_or_else(|| panic!("{module} is registered but was not discovered"));
            for name in names {
                assert!(
                    method.entry_points.contains(&format!("{name}()")),
                    "{module} no longer defines `pub fn {name}`: {:?}",
                    method.entry_points
                );
            }
            assert!(method.card.is_file(), "{module} has no card");
        }

        let mut strangers = 0;
        for member in workspace_members(&root).expect("members") {
            let src = root.join(&member).join("src");
            if !src.is_dir() {
                continue;
            }
            let (mut sources, mut cards) = (Vec::new(), Vec::new());
            walk(&src, &mut sources, &mut cards).expect("walk");
            for source in sources {
                let relative = relative_to(&root, &source);
                let path = module_path(&relative).unwrap_or_default();
                let text = read(&source).expect("source");
                for (module, names) in MODULE_METHOD_FUNCTIONS {
                    if path == module {
                        continue;
                    }
                    for name in names {
                        if !text
                            .lines()
                            .any(|line| line.starts_with(&format!("pub fn {name}(")))
                        {
                            continue;
                        }
                        strangers += 1;
                        let captured = methods
                            .iter()
                            .find(|m| m.relative == relative)
                            .is_some_and(|m| m.entry_points.contains(&format!("{name}()")));
                        assert!(
                            !captured,
                            "{relative} defines an unrelated `pub fn {name}` and was \
                             discovered as a method because of it"
                        );
                    }
                }
            }
        }
        // `qemicore_props::esp::owned::fit` is the stranger known today. Were
        // there none, the loop above would have asserted nothing.
        assert!(
            strangers >= 1,
            "no unrelated namesake left to check against"
        );
    }

    #[test]
    fn bounded_model_entry_points_require_method_card_coverage() {
        for name in [
            "mayer_into",
            "wiberg_into",
            "analyze_sparsity",
            "solve_roots",
            "classify",
            "from_detection",
            "run_with_common_scalar",
            "run_prefix",
            "run_nested",
            "run_transformed",
        ] {
            assert!(
                entry_points(&format!("pub fn {name}<T: Real>(ctx: &Ctx) {{}}\n"))
                    .contains(&format!("{name}()"))
            );
        }
        let estimator = entry_points("impl ErrorEstimator for NativeModel {\n}\n");
        assert_eq!(estimator, BTreeSet::from(["NativeModel".to_string()]));
        let found = entry_points("pub fn run_model(ctx: &Ctx) -> Result<()> {\n}\n");
        assert_eq!(found, BTreeSet::from(["run_model()".to_string()]));
        let found =
            entry_points("pub fn run_with_masses(ctx: &Ctx, masses: &[f64]) -> Result<()> {\n}\n");
        assert_eq!(found, BTreeSet::from(["run_with_masses()".to_string()]));
        let found =
            entry_points("pub fn infrared<F>(ctx: &Ctx, dipole: F) -> Result<Infrared> {\n}\n");
        assert_eq!(found, BTreeSet::from(["infrared()".to_string()]));
        let found = entry_points("pub fn raman<F>(ctx: &Ctx, response: F) -> Result<Raman> {\n}\n");
        assert_eq!(found, BTreeSet::from(["raman()".to_string()]));
        let found =
            entry_points("pub fn fifteen_to_one(ctx: &Ctx, p: f64) -> Result<Distillation> {\n}\n");
        assert_eq!(found, BTreeSet::from(["fifteen_to_one()".to_string()]));
        let found = entry_points("pub fn estimate_parallel(ctx: &Ctx) -> Result<Estimate> {\n}\n");
        assert_eq!(found, BTreeSet::from(["estimate_parallel()".to_string()]));
        let found = entry_points("pub fn energy_offsets(ctx: &Ctx) -> Result<Offsets> {\n}\n");
        assert_eq!(found, BTreeSet::from(["energy_offsets()".to_string()]));
        let found = entry_points("pub fn fit_thc(ctx: &Ctx) -> Result<Factors> {\n}\n");
        assert!(
            entry_points("pub fn fit_resp(ctx: &Ctx) -> Result<Charges> {\n}\n")
                .contains("fit_resp()")
        );
        assert_eq!(found, BTreeSet::from(["fit_thc()".to_string()]));
        assert!(
            entry_points("pub fn partition_grid<'ctx, 'rho>(ctx: &'ctx Ctx) {}\n")
                .contains("partition_grid()")
        );
        assert!(
            entry_points(
                "pub fn decouple<'ctx>(ctx: &'ctx Ctx) -> Result<Hamiltonian<'ctx>> {\n}\n"
            )
            .contains("decouple()")
        );
        assert!(
            entry_points("pub fn run_rhf<'ctx>(ctx: &'ctx Ctx) -> Result<Rhf<'ctx>> {\n}\n")
                .contains("run_rhf()")
        );
        assert!(
            entry_points("pub fn run_uhf<'ctx>(ctx: &'ctx Ctx) -> Result<Uhf<'ctx>> {\n}\n")
                .contains("run_uhf()")
        );
        assert!(
            entry_points("pub fn run_rohf<'ctx>(ctx: &'ctx Ctx) -> Result<Rohf<'ctx>> {\n}\n")
                .contains("run_rohf()")
        );
        for name in [
            "run_relaxed",
            "run_rohf_with_guess",
            "run_rhf_with_nuclei",
            "run_uhf_with_nuclei",
            "run_rohf_with_nuclei",
            "run_with_nuclei",
            "work_plan_with_nuclei",
        ] {
            assert!(
                entry_points(&format!(
                    "pub fn {name}<'ctx>(ctx: &'ctx Ctx) -> Result<()> {{\n}}\n"
                ))
                .contains(&format!("{name}()"))
            );
        }
    }

    #[test]
    fn module_paths_follow_the_file_layout() {
        assert_eq!(
            module_path("crates/qemicore-ints/src/backend/native/rys.rs").as_deref(),
            Some("qemicore_ints::backend::native::rys")
        );
        assert_eq!(
            module_path("crates/qemicore-dft/src/functional/mod.rs").as_deref(),
            Some("qemicore_dft::functional")
        );
        assert_eq!(module_path("crates/x/lib.rs"), None);
    }

    #[test]
    fn workspace_members_are_read_from_the_manifest() {
        let members = workspace_members(&root()).expect("members");
        assert!(members.contains(&"crates/qemicore-scf".to_owned()));
        assert!(members.contains(&"tools/card-check".to_owned()));
        // The excluded Python binding must not appear: it is not a member.
        assert!(!members.iter().any(|m| m.contains("qemicore-py")));
    }
}
