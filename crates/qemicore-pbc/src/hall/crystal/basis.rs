//! Proper signed-axis changes only; no reflection, rescaling or arbitrary shear.
use super::{Catalogue, MAX_BASIS_TRIALS, Settings, exhausted, matching, select};
use crate::{origin, symmetry::Operation};
use qemicore_common::{Result, ctx::Ctx};

type Matrix = [[i32; 3]; 3];

pub(super) struct Search<'ctx> {
    pub matches: matching::Matches<'ctx>,
    pub selected: matching::SettingMatch,
    pub number: u16,
    pub transform: Matrix,
    pub trials: usize,
    pub origin_searches: usize,
    pub candidates: u64,
    pub pair_tests: u64,
}

pub(super) fn run<'ctx>(
    ctx: &'ctx Ctx,
    hall: &Catalogue<'_>,
    operations: &[Operation],
    settings: Settings,
) -> Result<Search<'ctx>> {
    let child = ctx.child("hall-basis");
    let mut candidates = 0;
    let mut pair_tests = 0;
    let mut origin_searches = 0;
    for (i, transform) in candidates_in_order().into_iter().enumerate() {
        ctx.check_cancelled()?;
        // Preserve invalid-setting diagnostics on the first attempt. Later zero
        // remaining work is aggregate exhaustion, not a new invalid request.
        let remaining = origin::Settings {
            max_candidates: settings.origin.max_candidates - candidates,
            max_pair_tests: settings.origin.max_pair_tests - pair_tests,
            ..settings.origin
        };
        if i != 0 && (remaining.max_candidates == 0 || remaining.max_pair_tests == 0) {
            return Err(exhausted("aggregate basis/origin work ceiling reached"));
        }
        let mapped;
        let source = if i == 0 {
            operations
        } else {
            mapped = operations
                .iter()
                .map(|&op| operation(transform, op))
                .collect::<Vec<_>>();
            &mapped
        };
        let matches = matching::run(ctx, hall, source, remaining)?;
        candidates += matches.candidates();
        pair_tests += matches.pair_tests();
        origin_searches += matches.origin_searches();
        child.progress(
            Some(i as u64 + 1),
            None,
            Some((i + 1) as f64 / MAX_BASIS_TRIALS as f64),
        );
        child.check_cancelled()?;
        if matches.entries().is_empty() {
            continue;
        }
        let (first, number) = select(hall, &matches)?;
        let selected = if let Some(index) = settings.preferred_hall_index {
            if hall.entry(index)?.metadata().international_number != number {
                return Err(exhausted(
                    "requested setting belongs to a different international type",
                ));
            }
            let Some(found) = matches.entries().iter().find(|m| m.hall_index == index) else {
                continue;
            };
            *found
        } else {
            first
        };
        return Ok(Search {
            matches,
            selected,
            number,
            transform,
            trials: i + 1,
            origin_searches,
            candidates,
            pair_tests,
        });
    }
    Err(exhausted(
        "no compatible requested reference within proper signed-axis bases",
    ))
}

/// Identity first, then lexicographic matrix order. Exactly 24 proper rotations.
fn candidates_in_order() -> Vec<Matrix> {
    let mut result = Vec::with_capacity(MAX_BASIS_TRIALS);
    for axes in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        for bits in 0..8 {
            let m: Matrix = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    if axes[i] == j {
                        if bits & (1 << i) == 0 { 1 } else { -1 }
                    } else {
                        0
                    }
                })
            });
            let determinant = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
            if determinant == 1 && m != Operation::IDENTITY.rotation {
                result.push(m);
            }
        }
    }
    result.sort_unstable();
    result.insert(0, Operation::IDENTITY.rotation);
    result
}

fn axes(m: Matrix) -> [(usize, i32); 3] {
    m.map(|row| {
        let axis = row
            .iter()
            .position(|&x| x != 0)
            .expect("signed permutation row");
        (axis, row[axis])
    })
}

pub(super) fn coordinate(m: Matrix, f: [f64; 3]) -> [f64; 3] {
    axes(m).map(|(axis, sign)| f64::from(sign) * f[axis])
}

pub(super) fn lattice(m: Matrix, rows: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    axes(m).map(|(axis, sign)| rows[axis].map(|v| f64::from(sign) * v))
}

fn operation(m: Matrix, op: Operation) -> Operation {
    let a = axes(m);
    Operation {
        rotation: std::array::from_fn(|i| {
            std::array::from_fn(|j| a[i].1 * a[j].1 * op.rotation[a[i].0][a[j].0])
        }),
        translation: coordinate(m, op.translation),
    }
}

#[cfg(test)]
mod tests;
