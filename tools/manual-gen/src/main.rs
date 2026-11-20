//! Generates the method reference and the citation registry from the method
//! cards.
//!
//! # What this is, and what it is not
//!
//! The documentation is four artifacts from one source: a theory manual, a user
//! manual, a validation report, and result-to-manual traceability. This produces
//! **one section of the first** — a per-method reference covering the algorithm,
//! equations, conventions, parameters, cost, and validation status of every
//! module that carries a card.
//!
//! The gap is not laziness, it is what the cards contain. A card holds the
//! theory manual's raw material almost completely, and it holds very little of
//! the other three:
//!
//! - the **user manual** needs the job schema and the error taxonomy, and
//!   neither is machine-readable today;
//! - the **validation report** needs a CI feed that does not exist — every
//!   `benchmark_sets` and `deviations` field in the tree is currently
//!   `not_yet`, and rendering ten rows of "not yet" under a heading called
//!   *validation report* would read as coverage rather than its absence;
//! - **traceability** needs the provenance record, of which only the citation
//!   registry — this tool's second output — now exists; the recording wrapper
//!   the module doc describes waits on traits that have no implementors yet.
//!
//! Generating those now would mean inventing the content, which is the failure
//! the whole card apparatus exists to prevent. So this generates what the cards
//! actually support, and says so in the document it emits.
//!
//! # Why the output is committed
//!
//! The generated file is checked into the tree and CI re-renders it and compares
//! byte for byte. That makes the reference reviewable in a pull request — a
//! reviewer sees the prose change, not just the card change — and it makes drift
//! a build failure rather than something discovered when a reader complains.
//!
//! Nothing volatile may enter the output, or `--check` fails on the second run
//! and the gate is switched off within a week: no timestamp, no git hash, no
//! absolute path.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use card_check::{Card, Method, Stated, default_root, discover, read};
use qemicore_common::{QError, Result};
use std::collections::{BTreeMap, BTreeSet};

/// Where the generated reference is written, relative to the workspace root.
const OUTPUT: &str = "doc/method-reference.md";

/// Where the generated citation registry is written.
///
/// A `.rs` file rather than data read at run time, because a shipped binary has
/// no repository to read cards from. Generated-and-committed rather than a
/// `build.rs`, because that is the discipline already in place for [`OUTPUT`]
/// and it keeps the build hermetic: no tool in this workspace reads the tree at
/// compile time, and the one `build.rs` present does nothing.
const CITATIONS: &str = "crates/qemicore-common/src/provenance/citations.rs";

/// The machine-readable method capabilities, compiled into the engine and
/// served by `qemicore capabilities`. The same cards, the same
/// gate: a card change that regenerated the reference and not this would be
/// an agent reading yesterday's engine.
const METHODS: &str = "crates/qemicore-common/src/provenance/methods.rs";

/// Render a card's `Stated` field: the values, or the reason there are none.
///
/// The `Stated` type exists so a card cannot quietly omit a section it has
/// nothing to say about, and that distinction has to survive into the document.
/// A blank cell reads as "nothing to report"; `not yet: <reason>` reads as what
/// it is.
fn stated(value: &Stated<Vec<String>>) -> String {
    match value {
        Stated::Known(items) if items.is_empty() => "—".to_string(),
        Stated::Known(items) => items.join("; "),
        Stated::Pending(pending) => format!("*not yet* — {}", pending.not_yet),
    }
}

/// Escape a string for use inside a Markdown table cell.
///
/// Card prose contains pipes — `(\mu\nu|\lambda\sigma)` and
/// `needs_gradient |= ...` both appear — and several `code.literal` values
/// contain newlines. Unescaped, either silently produces a broken table that
/// still passes a byte comparison, because the committed file is broken in
/// exactly the same way.
fn cell(text: &str) -> String {
    text.replace('|', "\\|")
        .replace('\n', " ")
        .replace('\r', "")
}

/// One method's section.
///
/// Split in two only because of a line-count lint; the seam is the natural one,
/// between what the method *is* and how well it is known to work.
fn render_method(card: &Card, source: &str, out: &mut String) {
    let id = &card.identity;
    let _ = writeln!(out, "\n## {}\n", id.name);
    if !id.aliases.is_empty() {
        let _ = writeln!(out, "*Also known as:* {}\n", id.aliases.join(", "));
    }
    let _ = writeln!(
        out,
        "| | |\n|---|---|\n| Module | `{}` |\n| Source | `{source}` |\n| \
         Entry points | {} |\n| Introduced | {} |\n",
        cell(&id.module_path),
        id.entry_points
            .iter()
            .map(|e| format!("`{}`", cell(e)))
            .collect::<Vec<_>>()
            .join(", "),
        cell(&id.version_introduced)
    );

    let _ = writeln!(out, "### Algorithm\n\n{}\n", card.theory.algorithm);

    if !card.theory.equations.is_empty() {
        let _ = writeln!(out, "### Equations\n");
        for equation in &card.theory.equations {
            let _ = writeln!(out, "$$\n{}\n$$\n", equation.latex.trim());
            if !equation.cites.is_empty() {
                let _ = writeln!(out, "*{}*\n", equation.cites);
            }
        }
        let _ = writeln!(
            out,
            "Source of the forms above: {}\n",
            card.theory.equation_source
        );
    }

    let _ = writeln!(
        out,
        "### Conventions\n\n| | |\n|---|---|\n| Units | {} |\n| Signs | {} |\n\
         | Orbital phase and ordering | {} |\n| Normalization | {} |\n\
         | Frozen core | {} |\n",
        cell(&card.conventions.units),
        cell(&card.conventions.signs),
        cell(&card.conventions.orbital_phase_and_ordering),
        cell(&card.conventions.normalization),
        cell(&card.conventions.frozen_core)
    );

    if !card.parameters.is_empty() {
        let _ = writeln!(
            out,
            "### Parameters\n\n| Name | Default | Units | Range | Effect |\n\
             |---|---|---|---|---|"
        );
        for p in &card.parameters {
            let _ = writeln!(
                out,
                "| `{}` | `{}` | {} | {} | {} |",
                cell(&p.name),
                cell(&p.default),
                cell(&p.units),
                cell(&p.allowed_range),
                cell(&p.effect)
            );
        }
        let _ = writeln!(
            out,
            "\nEach default above is checked against the code it names; the gate \
             fails if they disagree.\n"
        );
    }

    if !card.claims.is_empty() {
        let _ = writeln!(
            out,
            "### Claims bound to the code\n\nEach statement below is tied to a \
             predicate over the source, and the build fails when one stops \
             holding.\n"
        );
        for claim in &card.claims {
            let _ = writeln!(
                out,
                "- {} <br/> <sub>from `{}`, {} predicate(s)</sub>",
                claim.statement,
                cell(&claim.field),
                claim.evidence.len()
            );
        }
        let _ = writeln!(out);
    }

    render_assessment(card, out);
}

/// The half of a method's section that is about how well it works.
fn render_assessment(card: &Card, out: &mut String) {
    let _ = writeln!(
        out,
        "### Validity\n\n**Applies to:** {}\n\n**Limitations:** {}\n\n\
         **Failure modes:** {}\n",
        card.validity.domain.join("; "),
        card.validity.limitations.join("; "),
        card.validity.failure_modes.join("; ")
    );

    let _ = writeln!(
        out,
        "### Cost and validation\n\n| | |\n|---|---|\n| Formal time | {} |\n\
         | Formal memory | {} |\n| Measured | {} |\n| Tests | {} |\n\
         | Benchmark sets | {} |\n| Validation deviations | {} |\n\
         | Deviations from reference codes | {} |\n\
         | Error-budget terms | {} |\n| Error estimation | {} |\n",
        cell(&card.scaling.formal_time),
        cell(&card.scaling.formal_memory),
        cell(&stated(&card.scaling.measured)),
        card.validation
            .tests
            .iter()
            .map(|t| format!("`{}`", cell(t)))
            .collect::<Vec<_>>()
            .join(", "),
        cell(&stated(&card.validation.benchmark_sets)),
        cell(&stated(&card.validation.deviations)),
        cell(&stated(&card.reference_deviations)),
        cell(&card.error_term.budget_terms.join("; ")),
        cell(&card.error_term.estimation)
    );

    if !card.citations.is_empty() {
        let _ = writeln!(out, "### References\n");
        for citation in &card.citations {
            let _ = writeln!(
                out,
                "- **{}** — {} <br/> <sub>covers: {}</sub>",
                citation.key, citation.reference, citation.covers
            );
        }
        let _ = writeln!(out);
    }
}

/// The whole document.
fn render(root: &Path) -> Result<String> {
    let (methods, _) = discover(root)?;
    let mut cards: Vec<(Method, Card)> = Vec::new();
    for method in methods {
        let text = read(&method.card)?;
        let card: Card = serde_json::from_str(&text).map_err(|e| QError::InvalidInput {
            field: method.relative.clone(),
            message: format!("card is not valid JSON: {e}"),
        })?;
        cards.push((method, card));
    }
    // Sorted by phase then module path: stable across filesystems, and it groups
    // the document by phase.
    cards.sort_by(|a, b| {
        (a.1.identity.phase, &a.1.identity.module_path)
            .cmp(&(b.1.identity.phase, &b.1.identity.module_path))
    });

    let mut out = String::new();
    let _ = writeln!(
        out,
        "<!-- Generated by `cargo run -p manual-gen`. Do not edit: edit the \
         `*.card.json` file beside the method instead. -->\n\n\
         # Qemicore method reference\n"
    );
    let _ = writeln!(
        out,
        "Every method module in the workspace, rendered from the card that sits \
         beside its source. Cards are checked by `cargo run -p card-check`, \
         which fails the build on an incomplete card, on a documented default \
         that disagrees with the code, and on a bound claim the code no longer \
         supports — so what follows has been checked against the code rather \
         than merely written down near it.\n"
    );
    let _ = writeln!(
        out,
        "**Scope.** This is the per-method reference, not the manual. A \
         generated user manual, a validation report and result-to-manual \
         traceability would need the job schema, a benchmark feed and the \
         provenance record respectively in machine-readable form, which they \
         are not yet. The hand-written manual is `doc/qemicore-manual.md`.\n"
    );
    let _ = writeln!(
        out,
        "**Coverage.** A module appears here only if `card-check` discovers it, \
         which means implementing one of the method traits it recognizes. A new \
         kind of method is invisible to both the gate and this document until \
         that list is extended — the one gap the apparatus does not close for \
         itself.\n"
    );

    let _ = writeln!(out, "## Contents\n");
    let _ = writeln!(out, "| Method | Module |\n|---|---|");
    for (_, card) in &cards {
        let _ = writeln!(
            out,
            "| {} | `{}` |",
            cell(&card.identity.name),
            cell(&card.identity.module_path)
        );
    }

    for (method, card) in &cards {
        render_method(card, &method.relative, &mut out);
    }
    Ok(out)
}

/// Compare ignoring line-ending style.
///
/// The Windows CI leg checks out with `core.autocrlf=true` and there is no
/// `.gitattributes`, so a file committed with `\n` arrives as `\r\n` and a naive
/// byte comparison fails on that platform alone.
fn same(a: &str, b: &str) -> bool {
    a.replace("\r\n", "\n") == b.replace("\r\n", "\n")
}

/// Do not invalidate Cargo's source timestamps when generated content is current.
/// Preserve checkout line endings under the same equivalence as `--check`.
/// Missing or non-UTF-8 artifacts can be regenerated; other read failures are
/// reported rather than overwriting a file whose contents could not be read.
fn write_if_changed(target: &Path, text: &str) -> std::io::Result<bool> {
    match std::fs::read(target) {
        Ok(bytes) if std::str::from_utf8(&bytes).is_ok_and(|old| same(old, text)) => {
            return Ok(false);
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    std::fs::write(target, text)?;
    Ok(true)
}

/// Render the citation registry as a Rust source file.
///
/// # Why generate this at all
///
/// Every method card already carries its references, checked by `card-check`
/// against the equations that cite them. That data was reachable only by a tool
/// walking the repository, so the engine itself could not answer "what should I
/// cite for this calculation?" — which is the citation registry, and the
/// input to an auto-generated methods paragraph.
///
/// Restating the references by hand in a Rust file would create exactly the
/// drift the card gate exists to prevent: two copies of a reference, one of
/// which is checked. So this is the only copy that is not the card, and
/// `--check` fails the build when it disagrees.
fn render_citations(root: &Path) -> Result<String> {
    let (methods, _) = discover(root)?;

    // Keyed by citation key so one reference shared by several methods appears
    // once, and sorted so the output is a function of the cards alone.
    let mut entries: BTreeMap<String, (String, BTreeSet<String>)> = BTreeMap::new();
    let mut by_module: BTreeMap<String, (String, BTreeSet<String>)> = BTreeMap::new();

    for method in &methods {
        let text = read(&method.card)?;
        let card: Card = serde_json::from_str(&text).map_err(|e| QError::InvalidInput {
            field: method.relative.clone(),
            message: format!("card is not valid JSON: {e}"),
        })?;
        let module = card.identity.module_path.clone();
        let name = card.identity.name.clone();
        let keys = by_module
            .entry(module)
            .or_insert_with(|| (name, BTreeSet::new()));
        for citation in &card.citations {
            keys.1.insert(citation.key.clone());
            let entry = entries
                .entry(citation.key.clone())
                .or_insert_with(|| (citation.reference.clone(), BTreeSet::new()));
            // A key defined twice with different text is a real conflict: the
            // registry would silently keep whichever card was walked first.
            if entry.0 != citation.reference {
                return Err(QError::InvalidInput {
                    field: "citations".into(),
                    message: format!(
                        "citation key {:?} has two different references:\n  {}\n  {}\n\
                         Give them distinct keys, or make the text identical.",
                        citation.key, entry.0, citation.reference
                    ),
                });
            }
            entry.1.insert(card.identity.module_path.clone());
        }
    }

    let mut out = String::new();
    out.push_str(
        "//! The citation registry, generated from the method cards.\n\
         //!\n\
         //! **Do not edit.** `cargo run -p manual-gen` regenerates this file and\n\
         //! `manual-gen --check` fails the build when it disagrees with the cards.\n\
         //! The cards are the source; this is a compiled-in copy, because a shipped\n\
         //! binary has no repository to read them from.\n\
         //!\n\
         //! Every reference here is one `card-check` already binds to the equations\n\
         //! that cite it, so a methods paragraph built from this cannot cite a paper\n\
         //! for something the code stopped doing.\n\n",
    );
    out.push_str("use super::{Citation, MethodCitations};\n\n");

    let _ = write!(
        out,
        "/// Every reference named by a method card, by citation key.\n\
         // rustfmt would rewrap these arrays, and then `cargo fmt --check` and\n\
         // `manual-gen --check` could not both pass: two gates, one file, no\n\
         // agreement. Formatting a generated file is the generator's job.\n\
         #[rustfmt::skip]\npub static CITATIONS: [Citation; {}] = [\n",
        entries.len()
    );
    for (key, (reference, modules)) in &entries {
        let _ = write!(
            out,
            "    Citation {{\n        key: {},\n        reference: {},\n        modules: &[{}],\n    }},\n",
            quote(key),
            quote(reference),
            modules
                .iter()
                .map(|m| quote(m))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    out.push_str("];\n\n");

    let _ = write!(
        out,
        "/// Which citation keys each method module claims.\n\
         #[rustfmt::skip]\npub const BY_MODULE: [MethodCitations; {}] = [\n",
        by_module.len()
    );
    for (module, (name, keys)) in &by_module {
        let _ = write!(
            out,
            "    MethodCitations {{\n        module_path: {},\n        name: {},\n        keys: &[{}],\n    }},\n",
            quote(module),
            quote(name),
            keys.iter().map(|k| quote(k)).collect::<Vec<_>>().join(", ")
        );
    }
    out.push_str("];\n");
    Ok(out)
}

/// Quote a string as a Rust literal.
///
/// References contain quotes — every one of them wraps a paper title — and some
/// contain backslashes from LaTeX. Unescaped, either produces a file that does
/// not compile, which is at least loud; the reason to be careful is the case
/// that does compile and says something else.
/// The method capabilities as a JSON array inside a Rust source file.
///
/// One record per card, sorted by module path so the output is a function of
/// the cards alone. Everything an agent needs to choose and configure a method
/// without reading prose: the name and its spellings, the parameters with their
/// defaults and ranges, which budget terms the method emits, its validity
/// domain and limitations, its scaling, and the citations it rests on. The
/// claims and code references stay in the cards; they are for the gate, not
/// for a caller.
fn render_methods(root: &Path) -> Result<String> {
    let (methods, _) = discover(root)?;
    let mut cards: Vec<Card> = Vec::new();
    for method in &methods {
        let text = read(&method.card)?;
        let card: Card = serde_json::from_str(&text).map_err(|e| QError::InvalidInput {
            field: method.relative.clone(),
            message: format!("card is not valid JSON: {e}"),
        })?;
        cards.push(card);
    }
    cards.sort_by(|a, b| a.identity.module_path.cmp(&b.identity.module_path));

    let stated = |value: &Stated<Vec<String>>| -> serde_json::Value {
        match value {
            Stated::Known(items) => serde_json::Value::Array(
                items
                    .iter()
                    .map(|s| serde_json::Value::String(s.clone()))
                    .collect(),
            ),
            Stated::Pending(pending) => serde_json::json!({ "not_yet": pending.not_yet }),
        }
    };
    let list: Vec<serde_json::Value> = cards
        .iter()
        .map(|card| {
            serde_json::json!({
                "name": card.identity.name,
                "aliases": card.identity.aliases,
                "module": card.identity.module_path,
                "entry_points": card.identity.entry_points,
                "phase": card.identity.phase,
                "algorithm": card.theory.algorithm,
                "parameters": card
                    .parameters
                    .iter()
                    .map(|p| serde_json::json!({
                        "name": p.name,
                        "summary": p.summary,
                        "default": p.default,
                        "units": p.units,
                        "allowed_range": p.allowed_range,
                        "effect": p.effect,
                    }))
                    .collect::<Vec<_>>(),
                "budget_terms": card.error_term.budget_terms,
                "no_budget_term": card.error_term.no_budget_term,
                "validity": {
                    "domain": card.validity.domain,
                    "limitations": card.validity.limitations,
                    "failure_modes": card.validity.failure_modes,
                },
                "scaling": {
                    "time": card.scaling.formal_time,
                    "memory": card.scaling.formal_memory,
                },
                "citations": card.citations.iter().map(|c| c.key.clone()).collect::<Vec<_>>(),
                "benchmark_sets": stated(&card.validation.benchmark_sets),
            })
        })
        .collect();
    let json = serde_json::to_string_pretty(&serde_json::Value::Array(list)).map_err(|e| {
        QError::Internal {
            location: "manual-gen::render_methods".into(),
            message: e.to_string(),
        }
    })?;
    if json.contains("\"#") {
        return Err(QError::InvalidInput {
            field: "cards".into(),
            message: "a card contains the sequence `\"#`, which ends the raw string this \
                      file embeds the JSON in; reword it"
                .into(),
        });
    }
    let mut out = String::new();
    out.push_str(
        "//! The method capabilities, generated from the method cards.\n\
         //!\n\
         //! One JSON record per card — name, spellings, parameters with defaults and\n\
         //! ranges, budget terms, validity, scaling, citations — so an agent can\n\
         //! choose and configure a method without consuming prose. Served by\n\
         //! `qemicore capabilities`.\n\
         //!\n\
         //! Generated by `cargo run -p manual-gen`; do not edit by hand.\n\
         //! `manual-gen --check` fails the build when it disagrees with the cards.\n\n\
         /// The method records, as a JSON array.\n\
         pub const METHODS_JSON: &str = r#\"",
    );
    out.push_str(&json);
    out.push_str("\"#;\n");
    Ok(out)
}

fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let mut check = false;
    let mut root: Option<PathBuf> = None;
    for arg in &mut args {
        match arg.as_str() {
            "--check" => check = true,
            other => root = Some(PathBuf::from(other)),
        }
    }
    let root = root.unwrap_or_else(default_root);

    // Three artifacts from one card set: the human-readable reference, the
    // compiled-in citation registry, and the compiled-in method capabilities.
    // All under one gate, because a card change that regenerated one and not
    // the others is the drift this exists to stop.
    let outputs: [(&str, Result<String>); 3] = [
        (OUTPUT, render(&root)),
        (CITATIONS, render_citations(&root)),
        (METHODS, render_methods(&root)),
    ];

    let mut rendered = Vec::new();
    for (path, result) in outputs {
        match result {
            Ok(text) => rendered.push((path, text)),
            Err(err) => {
                eprintln!("manual-gen: {}: {err}", err.code());
                return ExitCode::from(u8::try_from(err.exit_code()).unwrap_or(1));
            }
        }
    }

    if check {
        let mut stale = Vec::new();
        for (path, text) in &rendered {
            let committed = std::fs::read_to_string(root.join(path)).unwrap_or_default();
            if !same(&committed, text) {
                stale.push(*path);
            }
        }
        if stale.is_empty() {
            for (path, _) in &rendered {
                println!("manual-gen: {path} is up to date");
            }
            return ExitCode::SUCCESS;
        }
        eprintln!(
            "manual-gen: stale, and a card changed without regenerating: {}\n  \
             Run `cargo run -p manual-gen` and commit the result.",
            stale.join(", ")
        );
        return ExitCode::from(2);
    }

    for (path, text) in &rendered {
        let target = root.join(path);
        match write_if_changed(&target, text) {
            Ok(true) => println!("manual-gen: wrote {path}"),
            Ok(false) => println!("manual-gen: {path} is up to date"),
            Err(err) => {
                eprintln!("manual-gen: cannot update {}: {err}", target.display());
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("qemicore-manual-gen-{}-{name}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        path
    }

    #[test]
    fn unchanged_generation_preserves_bytes_and_source_timestamps() {
        use std::{
            fs::FileTimes,
            time::{Duration, UNIX_EPOCH},
        };
        let root = scratch("unchanged");
        let path = root.join("artifact.rs");
        for original in ["first\nsecond\n", "first\r\nsecond\r\n"] {
            std::fs::write(&path, original).unwrap();
            // A distant timestamp proves that a no-op did not rewrite the file
            // even on filesystems whose clock resolution would hide a fast write.
            std::fs::OpenOptions::new()
                .write(true)
                .open(&path)
                .unwrap()
                .set_times(
                    FileTimes::new().set_modified(UNIX_EPOCH + Duration::from_hours(262_968)),
                )
                .unwrap();
            let before = std::fs::metadata(&path).unwrap().modified().unwrap();
            assert!(!write_if_changed(&path, "first\nsecond\n").unwrap());
            assert_eq!(std::fs::read(&path).unwrap(), original.as_bytes());
            assert_eq!(
                std::fs::metadata(&path).unwrap().modified().unwrap(),
                before
            );
        }
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn missing_changed_and_invalid_utf8_outputs_are_regenerated() {
        let root = scratch("changed");
        let path = root.join("artifact.rs");
        assert!(write_if_changed(&path, "first\n").unwrap());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "first\n");
        assert!(write_if_changed(&path, "second\n").unwrap());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "second\n");
        std::fs::write(&path, [0xff, 0xfe]).unwrap();
        assert!(write_if_changed(&path, "repaired\n").unwrap());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "repaired\n");
        assert!(!write_if_changed(&path, "repaired\n").unwrap());
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn output_read_and_write_errors_are_not_hidden_as_noops() {
        let root = scratch("errors");
        assert!(write_if_changed(&root, "not a file").is_err());
        assert!(root.is_dir());
        let missing_parent = root.join("missing").join("artifact.rs");
        assert!(write_if_changed(&missing_parent, "cannot create parent").is_err());
        assert!(!missing_parent.exists());
        std::fs::remove_dir(root).unwrap();
    }

    /// The committed reference must match what the cards render to.
    ///
    /// The same check CI runs, kept as a test so `cargo test` catches a stale
    /// file too. Editing a card and forgetting to regenerate is the whole
    /// failure mode this tool exists to make impossible.
    #[test]
    fn the_committed_reference_is_up_to_date() {
        let root = default_root();
        let rendered = render(&root).expect("render");
        let committed = std::fs::read_to_string(root.join(OUTPUT)).unwrap_or_default();
        assert!(
            same(&committed, &rendered),
            "{OUTPUT} is stale; run `cargo run -p manual-gen` and commit the result"
        );
    }

    /// Rendering twice must give the same bytes.
    ///
    /// A timestamp, a git hash or a hash-map iteration order in the output would
    /// make `--check` fail on the second run, and a gate that fails for no
    /// reason is a gate somebody switches off.
    #[test]
    fn rendering_is_deterministic() {
        let root = default_root();
        assert_eq!(
            render(&root).expect("first"),
            render(&root).expect("second"),
            "the generated reference is not reproducible"
        );
    }

    /// Table cells must not be able to break the table.
    #[test]
    fn cells_are_escaped() {
        assert_eq!(cell("a | b"), "a \\| b");
        assert_eq!(cell("#[default]\n    Sad,"), "#[default]     Sad,");
        assert_eq!(cell("x\r\ny"), "x y");
    }

    /// Every table in the generated document must be well formed.
    ///
    /// Checks the property rather than the escaping function: a cell containing
    /// an unescaped pipe produces a row with the wrong number of columns, which
    /// renders as a broken table and would otherwise pass the byte comparison
    /// happily, because the committed file is broken identically.
    #[test]
    fn every_generated_table_is_well_formed() {
        let text = render(&default_root()).expect("render");
        let lines: Vec<&str> = text.lines().collect();
        let columns = |row: &str| row.split('|').count() - row.matches("\\|").count() - 2;

        let mut checked = 0;
        for (index, line) in lines.iter().enumerate() {
            let Some(next) = lines.get(index + 1) else {
                continue;
            };
            let is_rule =
                next.starts_with('|') && next.chars().all(|c| "|- ".contains(c)) && next.len() > 2;
            if !line.starts_with('|') || !is_rule {
                continue;
            }
            let want = columns(line);
            for body in lines
                .iter()
                .skip(index + 2)
                .take_while(|l| l.starts_with('|'))
            {
                assert_eq!(
                    columns(body),
                    want,
                    "a generated table row has {} cells where the header has {want}:\n  {body}",
                    columns(body)
                );
                checked += 1;
            }
        }
        assert!(checked > 50, "only {checked} table rows checked");
    }

    /// A `not_yet` field must render as an absence, not as a blank.
    #[test]
    fn a_pending_field_says_so() {
        let pending: Stated<Vec<String>> = Stated::Pending(card_check::Pending {
            not_yet: "no benchmark feed exists".into(),
        });
        let rendered = stated(&pending);
        assert!(rendered.contains("not yet"), "{rendered}");
        assert!(rendered.contains("no benchmark feed"), "{rendered}");
    }
}
