//! Native origin matching of supplied affine operation sets in the same basis.
//!
//! The convention is `f_target = f_source - origin`, hence
//! `t_target = t_source + (R - I) origin` modulo integer translations. This is
//! algebraic matching on a three-dimensional fractional torus, not a crystal
//! validator: callers establish metric/site symmetry and group closure separately.
//! No basis search, Hall catalogue, space-group type or Wyckoff label is supplied.
//!
//! At most three independent integer rows of `R-I` select candidate origins.
//! All same-rotation target translations and integer images of those rows are
//! enumerated, then every operation must match bijectively. Free coordinates
//! are zero before wrapping. These are floating-point candidate tests, not a
//! noisy-set least-squares fit or an outward-rounded nonexistence certificate.

/// Checked rational matching with exact completed non-equivalence semantics.
pub mod exact;
mod linear;

use crate::{crystal::admit, lattice::invalid, symmetry::Operation};
use linear::{Constraint, System};
use qemicore_common::{QError, Result, ctx::Ctx};

/// Explicit fractional residual tolerance and deterministic work ceilings.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Componentwise fractional tolerance, between 1e-12 and 1e-6 inclusive.
    /// This is dimensionless, not a Cartesian site-displacement tolerance.
    pub fractional_tolerance: f64,
    /// Maximum complete candidate origins tested, including the zero origin.
    pub max_candidates: u64,
    /// Maximum operation-pair comparisons, including input separation checks.
    pub max_pair_tests: u64,
}

/// One verified origin and the largest componentwise modulo-integer residual.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Match {
    /// New origin in source fractional coordinates, canonically in [0,1).
    /// Subtract this vector from source sites; the lattice basis is unchanged.
    pub origin: [f64; 3],
    /// Maximum translation-component residual over the matched operation pairs.
    pub max_fractional_residual: f64,
}

/// Completed candidate search. Exhausting a work ceiling returns an error instead.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Search {
    /// First bijective match in deterministic search order, if one passed.
    /// Absence is not a certified exclusion under arbitrary input noise/roundoff.
    pub matched: Option<Match>,
    /// Rank of all integer `R-I` rows; 3-rank origin directions remain free.
    pub constraint_rank: usize,
    /// Complete candidates tested, including the zero-origin fast path.
    pub candidates: u64,
    /// Pair comparisons consumed by validation and candidate matching.
    pub pair_tests: u64,
}

/// Find an origin relating two finite affine operation sets in the same basis.
///
/// Input order does not matter. Each set has 1–384 operations with unimodular
/// integer rotations bounded by 1024 and finite translation magnitudes below
/// 2^52. Translations are wrapped; same-rotation entries must be separated by
/// more than twice the supplied tolerance, making accepted matches unambiguous.
/// Pure translations cannot be changed by an origin shift. Nonperiodic axes are
/// not supported: all three fractional directions are treated modulo integers.
///
/// Scratch is O(n), bounded below the shared 1 MiB tracking threshold, with no
/// retained dynamic output. Candidate origins are streamed, never accumulated.
/// In exact arithmetic the independent-row construction includes a representative
/// of every solution; floating-point verification is deliberately reported only
/// as a measured residual. No physical symmetry or unique origin is certified.
///
/// # Errors
/// Invalid settings, unresolved/duplicate operations or nonunimodular rotations
/// are refused. Work exhaustion returns `UNSUPPORTED`, never a partial result;
/// cancellation and workspace admission errors propagate.
pub fn run(
    ctx: &Ctx,
    source: &[Operation],
    target: &[Operation],
    settings: Settings,
) -> Result<Search> {
    ctx.check_cancelled()?;
    if !settings.fractional_tolerance.is_finite()
        || !(1e-12..=1e-6).contains(&settings.fractional_tolerance)
        || settings.max_candidates == 0
        || settings.max_pair_tests == 0
    {
        return Err(invalid(
            "origin.settings",
            "invalid tolerance or zero work ceiling",
        ));
    }
    if source.is_empty() || target.is_empty() || source.len() > 384 || target.len() > 384 {
        return Err(invalid(
            "origin.operations",
            "expected 1 through 384 operations per set",
        ));
    }
    let _storage = admit(ctx, source.len() + target.len(), 128)?;
    let mut work = Work {
        ctx,
        settings,
        candidates: 0,
        pair_tests: 0,
    };
    let source = canonical(source, &mut work)?;
    let target = canonical(target, &mut work)?;
    let system = System::select(&source);
    let mut result = Search {
        matched: None,
        constraint_rank: system.rank(),
        candidates: 0,
        pair_tests: work.pair_tests,
    };
    // Sorted rotation multisets must agree, including centering multiplicities.
    if source.len() != target.len()
        || source
            .iter()
            .zip(&target)
            .any(|(a, b)| a.rotation != b.rotation)
    {
        return Ok(result);
    }
    result.matched = work.test(&source, &target, [0.; 3])?;
    if result.matched.is_none() && system.rank() != 0 {
        result.matched = enumerate(&mut work, &source, &target, &system, &mut [0.; 3], 0)?;
    }
    ctx.check_cancelled()?;
    result.candidates = work.candidates;
    result.pair_tests = work.pair_tests;
    Ok(result)
}

fn canonical(input: &[Operation], work: &mut Work<'_>) -> Result<Vec<Operation>> {
    let mut out = Vec::with_capacity(input.len());
    for op in input {
        work.ctx.check_cancelled()?;
        if op
            .rotation
            .iter()
            .flatten()
            .any(|v| v.unsigned_abs() > 1024)
            || linear::determinant(op.rotation.map(|r| r.map(i64::from))).abs() != 1
            || op
                .translation
                .iter()
                .any(|v| !v.is_finite() || v.abs() >= 4_503_599_627_370_496.)
        {
            return Err(invalid(
                "origin.operations",
                "invalid rotation or unresolved translation",
            ));
        }
        let op = Operation {
            rotation: op.rotation,
            translation: op.translation.map(wrap),
        };
        for old in &out {
            work.pair()?;
            if residual(*old, op).is_some_and(|r| r <= 2. * work.settings.fractional_tolerance) {
                return Err(invalid(
                    "origin.operations",
                    "duplicate or tolerance-ambiguous operations",
                ));
            }
        }
        out.push(op);
    }
    out.sort_by(|a, b| {
        a.rotation.cmp(&b.rotation).then_with(|| {
            (0..3)
                .map(|i| a.translation[i].total_cmp(&b.translation[i]))
                .find(|o| !o.is_eq())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });
    Ok(out)
}

fn wrap(x: f64) -> f64 {
    let x = x.rem_euclid(1.);
    // Tiny negative values can round to exactly one under rem_euclid.
    if x == 0. || x >= 1. { 0. } else { x }
}

fn residual(a: Operation, b: Operation) -> Option<f64> {
    if a.rotation != b.rotation {
        return None;
    }
    Some((0..3).fold(0_f64, |r, i| {
        let d = a.translation[i] - b.translation[i];
        r.max((d - d.round()).abs())
    }))
}

struct Work<'a> {
    ctx: &'a Ctx,
    settings: Settings,
    candidates: u64,
    pair_tests: u64,
}

impl Work<'_> {
    fn pair(&mut self) -> Result<()> {
        self.ctx.check_cancelled()?;
        if self.pair_tests == self.settings.max_pair_tests {
            return Err(exhausted("operation-pair comparison ceiling reached"));
        }
        self.pair_tests += 1;
        Ok(())
    }

    fn test(
        &mut self,
        source: &[Operation],
        target: &[Operation],
        origin: [f64; 3],
    ) -> Result<Option<Match>> {
        self.ctx.check_cancelled()?;
        if self.candidates == self.settings.max_candidates {
            return Err(exhausted("candidate-origin ceiling reached"));
        }
        self.candidates += 1;
        let origin = origin.map(wrap);
        let mut used = [false; 384];
        let mut maximum = 0_f64;
        for op in source {
            let mut shifted = *op;
            for (i, t) in shifted.translation.iter_mut().enumerate() {
                *t += (0..3)
                    .map(|j| f64::from(op.rotation[i][j]) * origin[j])
                    .sum::<f64>()
                    - origin[i];
            }
            let mut found = false;
            for (j, reference) in target.iter().enumerate() {
                self.pair()?;
                if !used[j]
                    && let Some(r) = residual(shifted, *reference)
                    && r <= self.settings.fractional_tolerance
                {
                    maximum = maximum.max(r);
                    used[j] = true;
                    found = true;
                    break;
                }
            }
            if !found {
                return Ok(None);
            }
        }
        Ok(Some(Match {
            origin,
            max_fractional_residual: maximum,
        }))
    }
}

fn enumerate(
    work: &mut Work<'_>,
    source: &[Operation],
    target: &[Operation],
    system: &System,
    rhs: &mut [f64; 3],
    depth: usize,
) -> Result<Option<Match>> {
    if depth == system.rank() {
        return work.test(source, target, system.solve(*rhs));
    }
    let Constraint {
        row,
        operation,
        axis,
    } = system.constraints[depth];
    let low = row.iter().filter(|&&x| x < 0).sum::<i64>() - 1;
    let high = row.iter().filter(|&&x| x > 0).sum::<i64>() + 1;
    // For p in [0,1)^3, row.p lies between the negative and positive row sums.
    // Translation differences lie in (-1,1); one extra integer on both ends
    // includes all boundary images without relying on rounded ceil/floor.
    for reference in target {
        work.ctx.check_cancelled()?;
        if reference.rotation != source[operation].rotation {
            continue;
        }
        let delta = reference.translation[axis] - source[operation].translation[axis];
        for image in low..=high {
            rhs[depth] = delta + image as f64;
            if let Some(found) = enumerate(work, source, target, system, rhs, depth + 1)? {
                return Ok(Some(found));
            }
        }
    }
    Ok(None)
}

fn exhausted(message: &str) -> QError {
    QError::Unsupported {
        what: format!("native origin matching: {message}"),
        hint: None,
    }
}
