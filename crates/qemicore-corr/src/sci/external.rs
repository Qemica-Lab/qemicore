//! The determinants outside a selected space that its wavefunction couples
//! to, with the coupling `⟨a|H|Ψ⟩ = Σ_i H_ai c_i` of each.
//!
//! Both uses of that sum — choosing which determinants to add, and the
//! second-order energy of the ones left out — want it accumulated over every
//! selected determinant that reaches `a`. It is gathered into a hash map
//! keyed by the determinant, so the memory is one entry per distinct external
//! determinant and not one per connection.
//!
//! The order of every floating-point sum is fixed. Selected determinants are
//! expanded in blocks of [`BLOCK`], in parallel inside a block, each into its
//! own list; the lists are folded into the map serially, in selection order,
//! so the contributions to one external determinant are always added in the
//! same sequence whatever the thread count. The map is then read out sorted
//! by determinant.

use std::collections::HashMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use super::slater::{HeatBath, Integrals};

/// Selected determinants expanded between two serial folds. Independent of
/// the thread count.
const BLOCK: usize = 256;

/// Bytes admitted per distinct external determinant: the map's entry with
/// its load factor and growth, and the sorted list it is read out into.
const EXTERNAL_BYTES: u64 = 64;

/// The selected space as the expansion sees it.
pub(super) struct Selected<'a> {
    /// Determinants in selection order.
    pub states: &'a [u64],
    /// The same determinants ascending, for membership tests.
    pub sorted: &'a [u64],
    /// Amplitudes, parallel to `states`.
    pub coefficients: &'a [f64],
}

/// Single and double excitations of one determinant of the sector, at most.
pub(super) fn connections_bound(orbitals: usize, alpha: usize, beta: usize) -> u128 {
    let pairs = |k: usize| (k * k.saturating_sub(1) / 2) as u128;
    let (n, a, b) = (orbitals, alpha, beta);
    let (va, vb) = (n - a, n - b);
    (a * va + b * vb) as u128
        + pairs(a) * pairs(va)
        + pairs(b) * pairs(vb)
        + (a * b) as u128 * (va * vb) as u128
}

/// Bytes [`couplings`] leases for an expansion allowed `ceiling` distinct
/// external determinants in a sector that can hold `bound` of them: what it
/// reserves, and what [`super::workspace_bytes`] bounds.
pub(super) fn lease_bytes(ceiling: usize, bound: u128) -> Option<u64> {
    u64::try_from((ceiling as u128).min(bound))
        .ok()?
        .checked_mul(EXTERNAL_BYTES)
}

/// `Σ_i H_ai c_i` for every determinant `a` outside the selected space that
/// some selected `i` reaches with `H_ai ≠ 0` and `|H_ai c_i| ≥ threshold`,
/// sorted by determinant. Only the contributions that pass the screen enter
/// a sum.
///
/// `ceiling` is the number of distinct external determinants allowed and
/// `setting` the name of the setting it came from; `bound` is what the sector
/// can hold at most, so a small problem is not admitted for the ceiling.
///
/// # Errors
/// [`QError::Unsupported`] when more than `ceiling` distinct external
/// determinants are reached — nothing is truncated;
/// [`QError::MemoryExceeded`] for the map; [`QError::Cancelled`].
#[allow(
    clippy::too_many_arguments,
    reason = "the Hamiltonian, the space and the two limits of one expansion"
)]
pub(super) fn couplings(
    ctx: &Ctx,
    integrals: &Integrals<'_>,
    bath: &HeatBath,
    selected: &Selected<'_>,
    threshold: f64,
    ceiling: usize,
    setting: &str,
    bound: u128,
) -> Result<Vec<(u64, f64)>> {
    match couplings_within(
        ctx,
        integrals,
        bath,
        selected,
        threshold,
        ceiling,
        bound,
        (0, u64::MAX),
    )? {
        Reach::Within(couplings) => Ok(couplings),
        Reach::Beyond { .. } => Err(QError::Unsupported {
            what: format!(
                "a selected-CI expansion reaching more than {ceiling} determinants outside the \
                 selected space"
            ),
            hint: Some(format!(
                "raise the screening threshold or {setting}; nothing was truncated"
            )),
        }),
    }
}

/// What an expansion confined to a window of determinants found.
pub(super) enum Reach {
    /// The couplings of every external determinant of the window, sorted by
    /// determinant.
    Within(Vec<(u64, f64)>),
    /// More distinct determinants than the ceiling. `pivot` is the median
    /// of those met before the expansion stopped: above the window's lower
    /// end, with at least one of them on either side of it.
    Beyond { pivot: u64 },
}

/// [`couplings`] restricted to the external determinants `a` with
/// `window.0 ≤ a ≤ window.1`, as numbers: [`Reach::Beyond`] when more than
/// `ceiling` distinct ones lie in the window, so the caller can narrow it.
///
/// The sum of each determinant is accumulated from the same contributions
/// in the same order whatever the window, so a coupling is the same to the
/// bit in every window that contains its determinant.
///
/// # Errors
/// [`QError::MemoryExceeded`] for the map; [`QError::Cancelled`].
#[allow(
    clippy::too_many_arguments,
    reason = "the Hamiltonian, the space, the two limits and the window of one expansion"
)]
pub(super) fn couplings_within(
    ctx: &Ctx,
    integrals: &Integrals<'_>,
    bath: &HeatBath,
    selected: &Selected<'_>,
    threshold: f64,
    ceiling: usize,
    bound: u128,
    window: (u64, u64),
) -> Result<Reach> {
    let _lease = Reservation::new(
        ctx,
        lease_bytes(ceiling, bound).ok_or_else(|| QError::InvalidInput {
            field: "corr.sci.max_external".into(),
            message: "external workspace byte count overflow".into(),
        })?,
    )?;
    let mut sums: HashMap<u64, f64> = HashMap::new();
    for block in (0..selected.states.len()).step_by(BLOCK) {
        ctx.check_cancelled()?;
        let end = (block + BLOCK).min(selected.states.len());
        let lists: Vec<Vec<(u64, f64)>> = (block..end)
            .into_par_iter()
            .map(|i| {
                let weight = selected.coefficients[i];
                let mut list = Vec::new();
                bath.connections(
                    integrals,
                    selected.states[i],
                    weight,
                    threshold,
                    |state, element| {
                        if state >= window.0
                            && state <= window.1
                            && selected.sorted.binary_search(&state).is_err()
                        {
                            list.push((state, element * weight));
                        }
                    },
                );
                list
            })
            .collect();
        for list in lists {
            for (state, value) in list {
                *sums.entry(state).or_insert(0.0) += value;
            }
        }
        if sums.len() > ceiling {
            // The determinants met so far are a function of the window and
            // the ceiling alone, so the pivot is too.
            let mut met: Vec<u64> = sums.into_keys().collect();
            met.sort_unstable();
            return Ok(Reach::Beyond {
                pivot: met[met.len() / 2],
            });
        }
    }
    let mut out: Vec<(u64, f64)> = sums.into_iter().collect();
    out.sort_unstable_by_key(|&(state, _)| state);
    Ok(Reach::Within(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_connection_bound_counts_singles_and_doubles() {
        // Two electrons in two orbitals, one of each spin: two singles and
        // the one opposite-spin double.
        assert_eq!(connections_bound(2, 1, 1), 3);
        // Nothing to excite into.
        assert_eq!(connections_bound(3, 3, 3), 0);
        // 2α, 1β in four orbitals: 4 + 3 singles, 1·1 same-spin α doubles,
        // none for β, and 2·1·2·3 opposite-spin ones.
        assert_eq!(connections_bound(4, 2, 1), 7 + 1 + 12);
    }
}
