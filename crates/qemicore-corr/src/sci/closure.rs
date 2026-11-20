//! Closing a determinant space under spin flips.
//!
//! `S²` moves spins among the singly occupied orbitals of a determinant and
//! touches nothing else, so it maps a determinant onto the determinants of
//! the same *spatial configuration* — the same doubly occupied orbitals and
//! the same singly occupied ones — with the same number of α electrons. A
//! space that holds, with each of its determinants, every determinant of
//! that configuration is mapped into itself by `S²`. The Hamiltonian
//! projected on such a space commutes with `S²`, and its non-degenerate
//! eigenstates are spin eigenfunctions: `⟨S²⟩` is `S(S + 1)` to the accuracy
//! of the diagonalisation, where a space selected determinant by
//! determinant only approaches that as the threshold falls.
//!
//! The price is the determinants added: a configuration with `o` singly
//! occupied orbitals of which `k` hold α electrons has `C(o, k)`
//! determinants, all of which enter when one does.

/// The α bits of a determinant, in place.
const ALPHA: u64 = 0x5555_5555_5555_5555;

/// The spatial configuration of a determinant: its doubly occupied and its
/// singly occupied orbitals, each as a mask over the α bit positions.
pub(super) fn configuration(state: u64) -> (u64, u64) {
    let (alpha, beta) = (state & ALPHA, (state >> 1) & ALPHA);
    (alpha & beta, alpha ^ beta)
}

fn binomial(n: u32, k: u32) -> u128 {
    let k = k.min(n - k);
    (1..=k).fold(1_u128, |count, i| {
        count * u128::from(n - k + i) / u128::from(i)
    })
}

/// The determinants that close `states` under spin flips: every determinant
/// sharing the spatial configuration and the α count of one of them,
/// ascending and without repeats, `states` themselves included.
///
/// `None` when there would be more than `limit` of them; nothing is
/// generated then.
pub(super) fn closed(states: &[u64], limit: usize) -> Option<Vec<u64>> {
    // One representative per configuration: (doubly, singly, α among the
    // singly occupied).
    let mut configurations: Vec<(u64, u64, u32)> = states
        .iter()
        .map(|&state| {
            let (doubly, singly) = configuration(state);
            (doubly, singly, (state & singly).count_ones())
        })
        .collect();
    configurations.sort_unstable();
    configurations.dedup();
    let mut total = 0_u128;
    for &(_, singly, up) in &configurations {
        total += binomial(singly.count_ones(), up);
        if total > limit as u128 {
            return None;
        }
    }

    let mut out = Vec::new();
    for &(doubly, singly, up) in &configurations {
        // The singly occupied orbitals, lowest first.
        let mut open = [0_u64; 32];
        let mut count = 0;
        let mut bits = singly;
        while bits != 0 {
            open[count] = bits & bits.wrapping_neg();
            bits &= bits - 1;
            count += 1;
        }
        // Every way of giving `up` of them an α electron: the masks of
        // `count` bits with `up` set, in ascending order.
        let last = 1_u64 << count;
        let mut choice = (1_u64 << up) - 1;
        while choice < last {
            let mut alpha = doubly;
            for (position, orbital) in open[..count].iter().enumerate() {
                if choice & (1 << position) != 0 {
                    alpha |= orbital;
                }
            }
            let beta = doubly | (singly ^ (alpha & singly));
            out.push(alpha | (beta << 1));
            if choice == 0 {
                break;
            }
            // The next mask with as many bits set.
            let lowest = choice & choice.wrapping_neg();
            let ripple = choice + lowest;
            choice = (((choice ^ ripple) >> 2) / lowest) | ripple;
        }
    }
    out.sort_unstable();
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every determinant of the configuration and α count of `state` among
    /// all bit strings over `orbitals`, by testing each.
    fn by_search(state: u64, orbitals: usize) -> Vec<u64> {
        (0..1_u64 << (2 * orbitals))
            .filter(|other| {
                configuration(*other) == configuration(state)
                    && (other & ALPHA).count_ones() == (state & ALPHA).count_ones()
            })
            .collect()
    }

    #[test]
    fn closing_adds_exactly_the_determinants_of_each_configuration() {
        // A closed shell is alone.
        assert_eq!(closed(&[0b0011], 10), Some(vec![0b0011]));
        // 0α1β and its flip.
        assert_eq!(closed(&[0b1001], 10), Some(vec![0b0110, 0b1001]));
        // High spin has no partner.
        assert_eq!(closed(&[0b0101], 10), Some(vec![0b0101]));
        // Bits: orbital p is 2p (α) and 2p + 1 (β). Orbital 0 doubly
        // occupied, orbitals 1 and 4 with α, 2 and 5 with β: four open
        // shells, two of them α, six determinants; and a second
        // configuration with two open shells above two closed ones.
        let four_open = 0b1001_0010_0111_u64;
        let two_open = 0b1001_1111_u64;
        let space = closed(&[four_open, two_open], 100).unwrap();
        let mut expected = by_search(four_open, 6);
        assert_eq!(expected.len(), 6);
        expected.extend(by_search(two_open, 6));
        expected.sort_unstable();
        assert_eq!(space, expected);
        assert_eq!(space.len(), 8);
        // Closing is idempotent, and determinants of one configuration
        // given together are not repeated.
        assert_eq!(closed(&space, 100), Some(space.clone()));
        // The limit is on the closed list, and exact.
        assert!(closed(&[four_open, two_open], 7).is_none());
        assert!(closed(&[four_open, two_open], 8).is_some());
        assert_eq!(closed(&[], 0), Some(Vec::new()));
        // Unequal counts: three open shells, one α.
        let doublet = 0b10_1001_u64;
        assert_eq!(closed(&[doublet], 10).unwrap(), by_search(doublet, 3));
        assert_eq!(by_search(doublet, 3).len(), 3);
    }
}
