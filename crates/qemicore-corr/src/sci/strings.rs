//! The determinants of a selected space that one of them is connected to,
//! found through its α and β occupation strings instead of by testing every
//! pair.
//!
//! Two determinants of one sector have a non-zero Hamiltonian element only
//! if they differ in at most four spin orbitals, and the differing bits come
//! in pairs of one spin. So a determinant `(α, β)` is connected to exactly
//! three kinds of partner:
//!
//! - the same β string and an α string one or two excitations away;
//! - the same α string and a β string one or two excitations away;
//! - an α string one excitation away **and** a β string one excitation away.
//!
//! The index holds the determinants grouped by α string and grouped by β
//! string — two permutations of the selection order, four bytes a determinant
//! each. The first two kinds are read off the group of the determinant's own
//! β or α string. The third is found by generating the `N_α (n − N_α)`
//! single excitations of the α string, looking each up among the α strings
//! present, and testing the β strings of that group. No list of string pairs
//! is stored, so the memory is linear in the space whatever its shape.
//!
//! This is the organisation of Li, Otten, Holmes, Sharma and Umrigar,
//! J. Chem. Phys. 149, 214110 (2018), without their stored
//! string-to-string connection lists: the partners found are the same set a
//! comparison of every pair finds, so the matrix built from them is the same
//! matrix to the bit.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;

/// The α bits of a determinant, in place.
const ALPHA: u64 = 0x5555_5555_5555_5555;

/// Bytes [`Index::new`] leases for a space of `d` determinants: the two
/// permutations.
pub(super) fn index_bytes(d: u128) -> Option<u128> {
    d.checked_mul(2 * size_of::<u32>() as u128)
}

/// The determinants of a space grouped by α string and by β string.
pub(super) struct Index<'a> {
    /// Positions in the space, ordered by α string and then by position.
    by_alpha: Vec<u32>,
    /// Positions in the space, ordered by β string and then by position.
    by_beta: Vec<u32>,
    _lease: Reservation<'a>,
}

impl<'a> Index<'a> {
    /// Group `states`, a space in selection order.
    ///
    /// # Errors
    /// [`QError::MemoryExceeded`] when the two permutations do not fit the
    /// budget.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a position is below the selected-space ceiling of 2^18"
    )]
    pub(super) fn new(ctx: &'a Ctx, states: &[u64]) -> Result<Self> {
        let lease = Reservation::new(
            ctx,
            index_bytes(states.len() as u128)
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or_else(|| QError::InvalidInput {
                    field: "corr.sci".into(),
                    message: "string index byte count overflow".into(),
                })?,
        )?;
        let mut by_alpha: Vec<u32> = (0..states.len() as u32).collect();
        let mut by_beta = by_alpha.clone();
        by_alpha.sort_unstable_by_key(|&i| (states[i as usize] & ALPHA, i));
        by_beta.sort_unstable_by_key(|&i| (states[i as usize] & !ALPHA, i));
        Ok(Self {
            by_alpha,
            by_beta,
            _lease: lease,
        })
    }

    /// The positions before `limit` of the determinants whose bits under
    /// `mask` are `key`, ascending.
    fn group<'s>(
        order: &'s [u32],
        states: &'s [u64],
        mask: u64,
        key: u64,
        limit: usize,
    ) -> impl Iterator<Item = usize> + 's {
        let start = order.partition_point(|&i| states[i as usize] & mask < key);
        order[start..]
            .iter()
            .map(|&i| i as usize)
            .take_while(move |&i| i < limit && states[i] & mask == key)
    }

    /// Every position `j < i` whose determinant differs from `states[i]` in
    /// at most four spin orbitals, each exactly once, in no particular order.
    ///
    /// `states` is the space the index was built over and `orbitals` its
    /// number of spatial orbitals.
    pub(super) fn earlier(
        &self,
        states: &[u64],
        orbitals: usize,
        i: usize,
        mut visit: impl FnMut(usize),
    ) {
        let state = states[i];
        let (alpha, beta) = (state & ALPHA, state & !ALPHA);
        // Same β string: the α strings differ, by one or two excitations
        // when the whole determinant differs in at most four bits.
        for j in Self::group(&self.by_beta, states, !ALPHA, beta, i) {
            if (state ^ states[j]).count_ones() <= 4 {
                visit(j);
            }
        }
        // Same α string.
        for j in Self::group(&self.by_alpha, states, ALPHA, alpha, i) {
            if (state ^ states[j]).count_ones() <= 4 {
                visit(j);
            }
        }
        // One α excitation and one β excitation: exactly four bits, two of
        // them α by construction. A partner with the same β string differs
        // in two bits only and was met in the first loop.
        let mut occupied = alpha;
        while occupied != 0 {
            let hole = occupied & occupied.wrapping_neg();
            occupied ^= hole;
            for p in 0..orbitals {
                let particle = 1_u64 << (2 * p);
                if alpha & particle != 0 {
                    continue;
                }
                let excited = alpha ^ hole ^ particle;
                for j in Self::group(&self.by_alpha, states, ALPHA, excited, i) {
                    if (state ^ states[j]).count_ones() == 4 {
                        visit(j);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scrambled, incomplete space of three α and two β electrons in five
    /// orbitals.
    fn space() -> Vec<u64> {
        let mut states: Vec<u64> = (0..1_u64 << 10)
            .filter(|state| (state & ALPHA).count_ones() == 3 && (state & !ALPHA).count_ones() == 2)
            .collect();
        assert_eq!(states.len(), 100);
        // A fixed shuffle, then every third determinant dropped.
        let mut seed = 99_u64;
        for i in (1..states.len()).rev() {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            states.swap(i, usize::try_from(seed >> 33).unwrap() % (i + 1));
        }
        states
            .into_iter()
            .enumerate()
            .filter(|(i, _)| i % 3 != 0)
            .map(|(_, state)| state)
            .collect()
    }

    #[test]
    fn the_index_finds_exactly_the_pairs_a_scan_of_every_pair_finds() {
        let ctx = Ctx::new();
        let states = space();
        let index = Index::new(&ctx, &states).unwrap();
        let mut pairs = 0;
        for i in 0..states.len() {
            let mut found = Vec::new();
            index.earlier(&states, 5, i, |j| found.push(j));
            found.sort_unstable();
            let scanned: Vec<usize> = (0..i)
                .filter(|&j| (states[i] ^ states[j]).count_ones() <= 4)
                .collect();
            // Equal as lists: nothing missed, nothing extra, nothing twice.
            assert_eq!(found, scanned, "row {i}");
            pairs += found.len();
        }
        // Not vacuous, and not everything: some pairs are further apart.
        assert!(pairs > 500 && pairs < states.len() * (states.len() - 1) / 2);
    }

    #[test]
    fn the_index_costs_eight_bytes_a_determinant() {
        assert_eq!(index_bytes(1000), Some(8000));
        assert_eq!(index_bytes(u128::MAX), None);
    }
}
