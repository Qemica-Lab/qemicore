//! Complete reference-setting search at fixed fractional basis, allowing origins.
use super::{Catalogue, ENTRY_COUNT};
use crate::{crystal::admit, origin, symmetry::Operation};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;

/// Versioned convention for all-setting, fixed-basis origin searches.
pub const METHOD: &str = "native-hall-origin-search/1";

/// One origin-compatible reference setting, not an automatic crystal assignment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SettingMatch {
    /// Source-specific Hall index; recover labels with `Catalogue::entry`.
    pub hall_index: u16,
    /// Subtract this origin from input fractional sites to reach the reference.
    /// The basis is unchanged. Only one deterministic origin is retained per
    /// setting; equivalent origins and continuous free directions are not listed.
    pub transformation: origin::Match,
}

/// Completed all-settings search, retaining every matched Hall index in order.
#[derive(Debug)]
pub struct Matches<'ctx> {
    entries: Vec<SettingMatch>,
    origin_searches: usize,
    candidates: u64,
    pair_tests: u64,
    _storage: Reservation<'ctx>,
}

impl Matches<'_> {
    /// All matching settings, sorted by increasing Hall index; possibly empty.
    /// Never selects a preferred origin choice or international symbol for you.
    pub fn entries(&self) -> &[SettingMatch] {
        &self.entries
    }
    /// Number of reference settings tested by full origin matching after the
    /// rotation-multiset filter; excludes the input self-validation search.
    pub fn origin_searches(&self) -> usize {
        self.origin_searches
    }
    /// Total origin candidates, including the input self-validation candidate.
    pub fn candidates(&self) -> u64 {
        self.candidates
    }
    /// Total operation-pair comparisons, including input self-validation and
    /// repeated per-reference separation checks performed by the origin API.
    pub fn pair_tests(&self) -> u64 {
        self.pair_tests
    }
}

/// Match supplied operations to every bundled setting in the same basis.
///
/// The caller first loads a validated catalogue with [`super::run`]. This API
/// validates the supplied operations and settings through an origin self-match,
/// then visits all 530 entries in Hall-index order. Entries with a different
/// rotation multiset (including centering multiplicity) cannot match and are
/// skipped. Each remaining entry is compared with the native origin matcher.
/// All successful settings are retained, not just the first one.
///
/// Both work ceilings in `settings` apply to the entire search, including input
/// validation, rather than resetting for each setting. Exhaustion is an error,
/// never an empty or partial list. Progress is emitted once per visited setting
/// in the `hall-matching` context; cancellation is checked before return too.
/// Scratch/output are bounded below the shared 1 MiB tracking threshold and
/// follow its uncharged-small-allocation policy. The output reservation is held
/// until drop; the caller-owned catalogue is borrowed, not copied or reloaded.
///
/// For each match, `f_reference = f_input - transformation.origin`. This is
/// algebraic operation matching: no metric/site/group-completeness validation,
/// basis change, standard-setting selection or Wyckoff assignment is performed.
/// An empty list means no match passed in this basis and tolerance, not that an
/// input crystal lacks a space group. Approximate absence is not a certificate.
///
/// # Errors
/// Propagates invalid/ambiguous operation or tolerance errors from the origin
/// API. Refuses exhausted aggregate work, admission failure and cancellation
/// without exposing any partially accumulated matches.
pub fn run<'ctx>(
    ctx: &'ctx Ctx,
    catalogue: &Catalogue<'_>,
    operations: &[Operation],
    settings: origin::Settings,
) -> Result<Matches<'ctx>> {
    let validation = origin::run(ctx, operations, operations, settings)?;
    let storage = admit(ctx, ENTRY_COUNT + operations.len() * 3, 128)?;
    let mut result = Matches {
        entries: Vec::with_capacity(ENTRY_COUNT),
        origin_searches: 0,
        candidates: validation.candidates,
        pair_tests: validation.pair_tests,
        _storage: storage,
    };
    let mut rotations: Vec<_> = operations.iter().map(|o| o.rotation).collect();
    rotations.sort_unstable();
    let mut reference_rotations = Vec::with_capacity(192);
    let mut reference = Vec::with_capacity(192);
    let child = ctx.child("hall-matching");
    for (index, entry) in catalogue.entries().iter().enumerate() {
        child.check_cancelled()?;
        reference_rotations.clear();
        reference_rotations.extend(entry.operations().iter().map(|o| o.rotation));
        reference_rotations.sort_unstable();
        if rotations == reference_rotations {
            let remaining = origin::Settings {
                max_candidates: settings.max_candidates - result.candidates,
                max_pair_tests: settings.max_pair_tests - result.pair_tests,
                ..settings
            };
            if remaining.max_candidates == 0 || remaining.max_pair_tests == 0 {
                return Err(QError::Unsupported {
                    what: "native Hall matching: aggregate origin work ceiling reached".into(),
                    hint: None,
                });
            }
            reference.clear();
            reference.extend(entry.operations().iter().map(|o| o.fractional()));
            let search = origin::run(&child, operations, &reference, remaining)?;
            result.origin_searches += 1;
            result.candidates += search.candidates;
            result.pair_tests += search.pair_tests;
            if let Some(transformation) = search.matched {
                result.entries.push(SettingMatch {
                    hall_index: entry.metadata().hall_index,
                    transformation,
                });
            }
        }
        child.progress(
            Some(index as u64 + 1),
            None,
            Some((index + 1) as f64 / ENTRY_COUNT as f64),
        );
    }
    child.check_cancelled()?;
    Ok(result)
}
