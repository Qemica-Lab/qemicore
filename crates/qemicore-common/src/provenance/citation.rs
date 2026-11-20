//! The citation registry, and the methods paragraph built from it.
//!
//! # The problem this solves
//!
//! A paper's methods section is written by hand, from memory, weeks after the
//! calculations ran. It is where the wrong basis set gets reported, where a
//! functional acquires a citation it does not deserve, and where "geometries
//! were optimized at B3LYP/6-31G*" survives three revisions after the geometries
//! stopped being optimized at all. Nobody checks it, because checking it means
//! rereading the inputs.
//!
//! The engine knows what actually ran. It also — uniquely, because of the method
//! cards — knows which references back each piece of it, bound to code
//! predicates by `card-check` so a card that describes something the code
//! stopped doing fails the build. Turning that into a paragraph is a small
//! feature standing on a large amount of existing discipline.
//!
//! # What makes this trustworthy rather than convenient
//!
//! [`citations`] is generated from the cards by `manual-gen`, and
//! `manual-gen --check` fails CI when the generated file disagrees with them. So
//! there is exactly one hand-written copy of every reference in this workspace —
//! the card — and it is the copy the equation checker already validates. A
//! methods paragraph from here cannot cite a paper for something the code no
//! longer does, which is the failure mode of every hand-written one.
//!
//! # What it deliberately will not do
//!
//! It will not write the sentences a methods section actually needs — why this
//! system, why this level of theory, what was being tested. It emits what was
//! run and what to cite for it, and stops. A generator that produced fluent
//! prose would be inviting its output to be pasted unread, and the value here is
//! precisely that every claim in it is checkable.

pub use super::citations::{BY_MODULE, CITATIONS};
use std::fmt::Write as _;

/// One reference, and the method modules that claim it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Citation {
    /// Short key, as written in the card, e.g. `pople1976`.
    pub key: &'static str,
    /// The full reference.
    pub reference: &'static str,
    /// Module paths of the methods citing it, e.g. `qemicore_corr::mp2`.
    pub modules: &'static [&'static str],
}

/// The citation keys one method module claims.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MethodCitations {
    /// Module path, e.g. `qemicore_corr::mp2`.
    pub module_path: &'static str,
    /// Human-readable method name from the card, e.g. `MP2`.
    pub name: &'static str,
    /// Citation keys, sorted.
    pub keys: &'static [&'static str],
}

/// Every reference in the registry.
#[must_use]
pub fn citations() -> &'static [Citation] {
    &CITATIONS
}

/// Look up one reference by key.
#[must_use]
pub fn by_key(key: &str) -> Option<&'static Citation> {
    CITATIONS.iter().find(|c| c.key == key)
}

/// Every method module that carries a card, with its citation keys.
#[must_use]
pub fn methods() -> &'static [MethodCitations] {
    &BY_MODULE
}

/// The references for one method module path.
///
/// Returns an empty slice for an unknown module rather than `None`, because
/// every caller wants to concatenate the result and an unknown module and a
/// module with no citations mean the same thing here: nothing to add.
#[must_use]
pub fn for_module(module_path: &str) -> Vec<&'static Citation> {
    BY_MODULE
        .iter()
        .find(|m| m.module_path == module_path)
        .map(|m| m.keys.iter().filter_map(|k| by_key(k)).collect())
        .unwrap_or_default()
}

/// A methods paragraph for a calculation that used `modules`.
///
/// `level` is the level of theory as the result records it (`RHF/STO-3G`), and
/// `modules` are the module paths of the methods that actually ran. Unknown
/// module paths are ignored rather than refused: a caller naming a module with
/// no card is describing a piece of the calculation this registry cannot speak
/// for, and silently omitting a citation is better than failing a report over
/// one — but see the note about what is *not* claimed, which is rendered into
/// the output so a reader is told rather than left to assume.
#[must_use]
pub fn methods_paragraph(level: &str, modules: &[&str]) -> String {
    let mut keys: Vec<&'static str> = Vec::new();
    let mut named: Vec<&'static str> = Vec::new();
    for module in modules {
        if let Some(entry) = BY_MODULE.iter().find(|m| m.module_path == *module) {
            named.push(entry.name);
            for key in entry.keys {
                if !keys.contains(key) {
                    keys.push(key);
                }
            }
        }
    }

    let mut out = String::new();
    out.push_str("## Methods\n\n");
    if named.is_empty() {
        let _ = writeln!(
            out,
            "Calculations were performed at the {level} level with Qemicore. No \
             method module in this calculation carries a citation record."
        );
        return out;
    }

    let _ = writeln!(
        out,
        "Calculations were performed with Qemicore at the {level} level, using {}.",
        join(&named)
    );
    out.push_str(
        "\nThis paragraph lists what ran and what to cite for it. It does not \
         state why this system, this level of theory, or this basis set was \
         chosen, and a methods section needs all three.\n\n### References\n\n",
    );
    for (index, key) in keys.iter().enumerate() {
        if let Some(citation) = by_key(key) {
            let _ = writeln!(out, "{}. {}", index + 1, citation.reference);
        }
    }
    out
}

/// `a`, `a and b`, `a, b and c`.
fn join(items: &[&str]) -> String {
    match items {
        [] => String::new(),
        [one] => (*one).to_string(),
        [head @ .., last] => format!("{} and {last}", head.join(", ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The registry is not empty, which is the check that the generator ran.
    ///
    /// A generated table that silently rendered zero entries would compile,
    /// pass `--check` against its own empty output, and produce a methods
    /// paragraph citing nothing — failing in the one direction that looks like
    /// success.
    #[test]
    fn the_registry_is_populated() {
        assert!(
            CITATIONS.len() >= 5,
            "only {} citations; did the generator find the cards?",
            CITATIONS.len()
        );
        assert!(
            BY_MODULE.len() >= 5,
            "only {} method modules",
            BY_MODULE.len()
        );
    }

    /// Every key a method claims resolves to a reference.
    ///
    /// The registry has two tables and they are generated from one walk, so a
    /// dangling key would mean the generator itself is inconsistent — worth one
    /// assertion, because the failure would surface as a citation quietly
    /// missing from a paragraph.
    #[test]
    fn every_claimed_key_resolves() {
        for method in &BY_MODULE {
            for key in method.keys {
                assert!(
                    by_key(key).is_some(),
                    "{} claims {key:?}, which is in no citation",
                    method.module_path
                );
            }
        }
    }

    /// The back-reference agrees with the forward one.
    #[test]
    fn the_module_lists_are_symmetric() {
        for citation in &CITATIONS {
            for module in citation.modules {
                let claimed = BY_MODULE
                    .iter()
                    .find(|m| m.module_path == *module)
                    .is_some_and(|m| m.keys.contains(&citation.key));
                assert!(
                    claimed,
                    "{} lists module {module}, which does not claim it",
                    citation.key
                );
            }
        }
    }

    /// Keys are unique, and no reference text is duplicated under two keys.
    ///
    /// The second half is the one that matters: two keys for one paper produce
    /// a numbered reference list with the same entry twice, which is the tell
    /// that a methods section was assembled mechanically and not read.
    #[test]
    fn no_reference_appears_twice() {
        let mut keys: Vec<&str> = CITATIONS.iter().map(|c| c.key).collect();
        keys.sort_unstable();
        let before = keys.len();
        keys.dedup();
        assert_eq!(before, keys.len(), "duplicate citation key");

        let mut references: Vec<&str> = CITATIONS.iter().map(|c| c.reference).collect();
        references.sort_unstable();
        let before = references.len();
        references.dedup();
        assert_eq!(
            before,
            references.len(),
            "one reference under two keys would print twice in a reference list"
        );
    }

    /// A paragraph names the methods and lists their references.
    #[test]
    fn a_paragraph_cites_what_ran() {
        let paragraph = methods_paragraph("RHF/STO-3G", &["qemicore_scf::rhf"]);
        assert!(paragraph.contains("RHF/STO-3G"), "{paragraph}");
        assert!(paragraph.contains("### References"), "{paragraph}");
        assert!(paragraph.contains("1. "), "{paragraph}");
    }

    /// **The paragraph states what it does not claim.**
    ///
    /// A generated methods section that reads as complete invites being pasted
    /// unread, and the reasons for a choice — why this system, why this level —
    /// are exactly what no engine can supply. Saying so in the output is the
    /// difference between a tool and a trap.
    #[test]
    fn the_paragraph_says_what_it_cannot_say() {
        let paragraph = methods_paragraph("RHF/STO-3G", &["qemicore_scf::rhf"]);
        assert!(
            paragraph.contains("does not state why"),
            "the output must disclaim the reasoning it cannot supply: {paragraph}"
        );
    }

    /// An unknown module is ignored rather than fabricated.
    #[test]
    fn an_unknown_module_contributes_nothing() {
        assert!(for_module("qemicore_nowhere::nothing").is_empty());
        let paragraph = methods_paragraph("X/Y", &["qemicore_nowhere::nothing"]);
        assert!(paragraph.contains("No method module"), "{paragraph}");
        assert!(!paragraph.contains("### References"), "{paragraph}");
    }

    #[test]
    fn joining_reads_as_english() {
        assert_eq!(join(&["a"]), "a");
        assert_eq!(join(&["a", "b"]), "a and b");
        assert_eq!(join(&["a", "b", "c"]), "a, b and c");
    }
}
