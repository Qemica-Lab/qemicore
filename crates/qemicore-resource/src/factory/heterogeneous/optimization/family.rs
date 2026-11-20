use super::{MAX_CANDIDATES, QecScheme, Request, distances, invalid};
use qemicore_common::Result;

fn validate<S: QecScheme + Copy>(r: Request<S>) -> Result<()> {
    crate::factory::validate(r.code, r.device, r.logical_qubits, r.model)?;
    let s = r.search;
    let window = |w: [u32; 2], min, max| w[0] >= min && w[0] <= w[1] && w[1] <= max;
    // Both endpoints are distances the walk will visit, so both must exist.
    let admitted = |w: [u32; 2]| {
        window(w, 0, r.model.max_distance) && w.iter().all(|&d| r.code.admissible_distance(d))
    };
    if !window(s.factories, 1, 4)
        || !window(s.levels, 1, r.model.max_levels)
        || !admitted(s.distances)
        || !admitted(s.data_distances)
        || !(1..=MAX_CANDIDATES).contains(&s.max_candidates)
        || s.max_expected_seconds
            .is_some_and(|x| !x.is_finite() || x < 0.)
    {
        return Err(invalid(
            "heterogeneous_optimization",
            "invalid complete-family windows, limits or caps",
        ));
    }
    Ok(())
}

// Lane options in `search::enumerate` order: the scheme's distances in the
// lane window, each at every level, each with one to four states.
pub(super) fn options_count<S: QecScheme + Copy>(r: Request<S>) -> usize {
    distances(r.code, r.search.distances[0], r.search.distances[1]).count()
        * (r.search.levels[1] - r.search.levels[0] + 1) as usize
        * 4
}

pub(super) fn count<S: QecScheme + Copy>(r: Request<S>) -> Result<usize> {
    validate(r)?;
    let cap = r.search.max_candidates + 1;
    // Unbounded-multiset generating function, coefficients indexed by lane
    // count and total assigned states. Ascending dimensions allow repeat lanes;
    // outer option order removes permutations, without identifying distinct
    // distances, levels or assignments. Saturation only reports over-limit.
    let mut ways = [[0_usize; 5]; 5];
    ways[0][0] = 1;
    for option in 0..options_count(r) {
        let assigned = option % 4 + 1;
        for lanes in 1..=4 {
            for states in assigned..=4 {
                ways[lanes][states] =
                    (ways[lanes][states] + ways[lanes - 1][states - assigned]).min(cap);
            }
        }
    }
    let layouts: usize = (r.search.factories[0]..=r.search.factories[1])
        .map(|k| ways[k as usize][4])
        .sum();
    let data = distances(
        r.code,
        r.search.data_distances[0],
        r.search.data_distances[1],
    )
    .count();
    let count = layouts * data;
    if count > r.search.max_candidates {
        return Err(invalid(
            "heterogeneous_optimization",
            "complete family exceeds max_candidates; narrow explicit windows, never truncate history",
        ));
    }
    Ok(count)
}
