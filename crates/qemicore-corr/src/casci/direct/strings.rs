//! Occupation strings of one spin, their addresses and single excitations,
//! and the map between the string-pair layout and the determinant order of
//! the dense solver.
//!
//! A string is the set of orbitals one spin occupies, held as a bit mask.
//! The strings of `k` electrons in `m` orbitals are listed by ascending mask
//! value, and a string's position in that list is its address: the sum of
//! `C(p_i, i + 1)` over its occupied orbitals `p_0 < p_1 < …`. A determinant
//! is a pair of strings; a vector over the sector is stored row-major with
//! the alpha address as the row.
//!
//! The dense solver orders the creation operators of a determinant by
//! ascending spin orbital, `2p` alpha and `2p + 1` beta, and lists the
//! determinants by ascending interleaved word. Here the alpha operators
//! stand before the beta ones, which lets an excitation of one spin act on
//! its own string alone. The two orderings of one determinant differ by the
//! sign of the permutation that carries every alpha operator in front of the
//! beta operators that precede it — one transposition for every pair of an
//! alpha orbital `a` and a beta orbital `b < a` — and a vector changes
//! layout by that sign and by the position of each interleaved word among
//! the words of its sector, which is counted, not searched.

use qemicore_common::Result;

use super::super::{Sector, invalid};

/// `C(n, k)`, zero for `k > n`.
pub(super) fn binomial(n: usize, k: usize) -> u128 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    (1..=k).fold(1_u128, |count, i| count * (n - k + i) as u128 / i as u128)
}

/// The strings of one spin and, when asked for, every single excitation of
/// each.
#[derive(Debug)]
pub(super) struct Strings {
    /// Orbitals a string ranges over.
    pub(super) orbitals: usize,
    /// Electrons in every string.
    pub(super) electrons: usize,
    /// The occupation masks, ascending; the index is the address.
    pub(super) masks: Vec<u32>,
    /// Excitations listed per string: `k (m − k + 1)`, the `k` diagonal ones
    /// among them. Zero when the lists were not built.
    pub(super) per: usize,
    /// Address of the string `E_pq` carries string `I` to, `per` per string.
    pub(super) target: Vec<u32>,
    /// `q·m + p` of that excitation: with `E_pq |I⟩ = ±|J⟩` the entry of `I`
    /// is the matrix element `⟨I| E_qp |J⟩`, and this is its operator.
    pub(super) transposed: Vec<u16>,
    /// The sign.
    pub(super) sign: Vec<f64>,
}

impl Strings {
    /// The strings of `electrons` in `orbitals`, with their excitation lists
    /// when `excitations` is set.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a string of at most 32 orbitals is a 32-bit word"
    )]
    fn new(orbitals: usize, electrons: usize, excitations: bool) -> Self {
        let count = usize::try_from(binomial(orbitals, electrons)).unwrap_or(usize::MAX);
        let mut masks = Vec::with_capacity(count);
        if electrons == 0 {
            masks.push(0);
        } else {
            // Gosper's successor: the next larger word with as many bits.
            let limit = 1_u64 << orbitals;
            let mut word = (1_u64 << electrons) - 1;
            while word < limit {
                masks.push(word as u32);
                let lowest = word & word.wrapping_neg();
                let ripple = word + lowest;
                word = (((ripple ^ word) >> 2) / lowest) | ripple;
            }
        }
        let mut strings = Self {
            orbitals,
            electrons,
            masks,
            per: 0,
            target: Vec::new(),
            transposed: Vec::new(),
            sign: Vec::new(),
        };
        if excitations {
            strings.excite();
        }
        strings
    }

    /// How many strings there are.
    pub(super) fn len(&self) -> usize {
        self.masks.len()
    }

    /// The address of `mask`.
    pub(super) fn address(mask: u32) -> usize {
        let mut bits = mask;
        let mut rank = 0_u128;
        let mut index = 1;
        while bits != 0 {
            let orbital = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            rank += binomial(orbital, index);
            index += 1;
        }
        rank as usize
    }

    /// Fill the excitation lists: for every string, every `E_pq` with `q`
    /// occupied and `p` empty or `q` itself, `q` ascending then `p`.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "addresses are below the 32-bit sector ceiling and an operator index is below 32²"
    )]
    fn excite(&mut self) {
        let (m, k) = (self.orbitals, self.electrons);
        self.per = k * (m - k + 1);
        let total = self.per * self.masks.len();
        self.target = Vec::with_capacity(total);
        self.transposed = Vec::with_capacity(total);
        self.sign = Vec::with_capacity(total);
        let parity = |mask: u32, orbital: usize| -> f64 {
            if (mask & ((1_u32 << orbital) - 1))
                .count_ones()
                .is_multiple_of(2)
            {
                1.0
            } else {
                -1.0
            }
        };
        for index in 0..self.masks.len() {
            let mask = self.masks[index];
            for q in 0..m {
                if mask & (1 << q) == 0 {
                    continue;
                }
                let removed = mask ^ (1 << q);
                let sign_q = parity(mask, q);
                for p in 0..m {
                    if removed & (1 << p) != 0 {
                        continue;
                    }
                    let created = removed | (1 << p);
                    self.target.push(Self::address(created) as u32);
                    self.transposed.push((q * m + p) as u16);
                    self.sign.push(sign_q * parity(removed, p));
                }
            }
        }
    }

    /// The excitations of string `index`: targets, operators and signs.
    pub(super) fn excitations(&self, index: usize) -> (&[u32], &[u16], &[f64]) {
        let range = index * self.per..(index + 1) * self.per;
        (
            &self.target[range.clone()],
            &self.transposed[range.clone()],
            &self.sign[range],
        )
    }
}

/// Bit `p` of `mask` moved to bit `2p`.
fn spread(mask: u32) -> u64 {
    let mut x = u64::from(mask);
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    (x | (x << 1)) & 0x5555_5555_5555_5555
}

/// The sign between the interleaved and the alpha-first ordering of the
/// determinant of strings `alpha` and `beta`.
pub(super) fn phase(alpha: u32, beta: u32) -> f64 {
    let mut bits = alpha;
    let mut crossings = 0;
    while bits != 0 {
        let orbital = bits.trailing_zeros();
        bits &= bits - 1;
        crossings += (beta & ((1_u32 << orbital) - 1)).count_ones();
    }
    if crossings.is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

/// One determinant sector as pairs of strings.
#[derive(Debug)]
pub(super) struct Space {
    /// Spatial orbitals.
    pub(super) orbitals: usize,
    /// The particle numbers.
    pub(super) sector: Sector,
    alpha: Strings,
    /// `None` when the beta strings are the alpha ones.
    beta: Option<Strings>,
    /// `C(n, k)` for `n, k ≤ 32`, at `n·33 + k`.
    choose: Vec<u64>,
}

impl Space {
    /// The strings of `sector` over `orbitals`, with excitation lists when
    /// `excitations` is set.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] above 32 orbitals, for
    /// impossible particle counts, and for a sector of more than
    /// [`super::MAX_DETERMINANTS`] determinants.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "C(n, k) for n ≤ 32 is below 2³⁰"
    )]
    pub(super) fn new(orbitals: usize, sector: Sector, excitations: bool) -> Result<Self> {
        let dimension = super::super::sector_dimension(orbitals, sector)?;
        if dimension > super::MAX_DETERMINANTS as u128 {
            return Err(invalid(
                "sector exceeds the direct solver's determinant ceiling",
            ));
        }
        let alpha = Strings::new(orbitals, sector.alpha, excitations);
        let beta =
            (sector.beta != sector.alpha).then(|| Strings::new(orbitals, sector.beta, excitations));
        let mut choose = vec![0_u64; 33 * 33];
        for n in 0..33 {
            for k in 0..=n {
                choose[n * 33 + k] = binomial(n, k) as u64;
            }
        }
        Ok(Self {
            orbitals,
            sector,
            alpha,
            beta,
            choose,
        })
    }

    /// The alpha strings.
    pub(super) fn alpha(&self) -> &Strings {
        &self.alpha
    }

    /// The beta strings.
    pub(super) fn beta(&self) -> &Strings {
        self.beta.as_ref().unwrap_or(&self.alpha)
    }

    /// Whether both spins share one list of strings.
    pub(super) fn shared(&self) -> bool {
        self.beta.is_none()
    }

    /// Determinants in the sector.
    pub(super) fn dimension(&self) -> usize {
        self.alpha.len() * self.beta().len()
    }

    /// The position of the interleaved word `determinant` among the words
    /// of the sector, ascending: how many of them are smaller.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a position is below the sector's dimension, at most 2³² − 1"
    )]
    fn position(&self, determinant: u64) -> usize {
        let (mut alpha, mut beta) = (self.sector.alpha, self.sector.beta);
        let mut bits = determinant;
        let mut rank = 0_u64;
        while bits != 0 {
            let top = 63 - bits.leading_zeros() as usize;
            bits ^= 1 << top;
            // Words equal above `top` and empty there place what is left of
            // both spins among the spin orbitals below it.
            rank += self.choose[top.div_ceil(2) * 33 + alpha] * self.choose[(top / 2) * 33 + beta];
            if top.is_multiple_of(2) {
                alpha -= 1;
            } else {
                beta -= 1;
            }
        }
        rank as usize
    }

    /// Visit every determinant: its string-pair index, its position in the
    /// dense solver's order, its interleaved word and its sign.
    pub(super) fn each(&self, mut visit: impl FnMut(usize, usize, u64, f64)) {
        let beta = self.beta();
        let nb = beta.len();
        for (ia, &a) in self.alpha.masks.iter().enumerate() {
            let wide = spread(a);
            for (ib, &b) in beta.masks.iter().enumerate() {
                let word = wide | (spread(b) << 1);
                visit(ia * nb + ib, self.position(word), word, phase(a, b));
            }
        }
    }

    /// The sector's determinants as the dense solver lists them.
    pub(super) fn determinants(&self) -> Vec<u64> {
        let mut out = vec![0_u64; self.dimension()];
        self.each(|_, position, word, _| out[position] = word);
        out
    }

    /// Whether `determinants` is that list.
    pub(super) fn lists(&self, determinants: &[u64]) -> bool {
        if determinants.len() != self.dimension() {
            return false;
        }
        let mut same = true;
        self.each(|_, position, word, _| same &= determinants[position] == word);
        same
    }

    /// A vector in the dense solver's order, in the string-pair layout.
    pub(super) fn paired(&self, ordered: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.dimension()];
        self.each(|index, position, _, sign| out[index] = sign * ordered[position]);
        out
    }

    /// A vector in the string-pair layout, in the dense solver's order.
    pub(super) fn ordered(&self, paired: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.dimension()];
        self.each(|index, position, _, sign| out[position] = sign * paired[index]);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_count_the_strings_and_excitations_stay_in_the_list() {
        for (m, k) in [(1, 0), (1, 1), (4, 2), (5, 3), (6, 1), (6, 6), (7, 4)] {
            let strings = Strings::new(m, k, true);
            assert_eq!(strings.len() as u128, binomial(m, k));
            assert!(strings.masks.windows(2).all(|pair| pair[0] < pair[1]));
            for (index, &mask) in strings.masks.iter().enumerate() {
                assert_eq!(mask.count_ones() as usize, k);
                assert_eq!(Strings::address(mask), index);
                let (targets, operators, signs) = strings.excitations(index);
                assert_eq!(targets.len(), k * (m - k + 1));
                let mut seen = std::collections::BTreeSet::new();
                for ((&target, &operator), &sign) in targets.iter().zip(operators).zip(signs) {
                    assert!((target as usize) < strings.len());
                    assert_eq!(sign.abs().to_bits(), 1.0_f64.to_bits());
                    assert!(seen.insert(operator), "an operator listed twice");
                    let (q, p) = (operator as usize / m, operator as usize % m);
                    let expected = (mask ^ (1 << q)) | (1 << p);
                    assert_eq!(strings.masks[target as usize], expected);
                    if p == q {
                        assert_eq!(sign.to_bits(), 1.0_f64.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn the_layouts_are_one_list_of_determinants_with_the_ladder_sign() {
        for (m, alpha, beta) in [(3, 2, 1), (4, 2, 2), (4, 1, 3), (5, 0, 2), (5, 3, 0)] {
            let sector = Sector { alpha, beta };
            let space = Space::new(m, sector, false).unwrap();
            let d = super::super::super::dimension(m, sector).unwrap();
            let dense = super::super::super::determinants(m, sector, d);
            assert_eq!(space.determinants(), dense);
            assert!(space.lists(&dense));
            let mut wrong = dense.clone();
            wrong.swap(0, d - 1);
            assert!(d == 1 || !space.lists(&wrong));
            // The sign is the dense solver's own: creating the alpha string
            // and then the beta string on the vacuum with its ladder.
            let nb = space.beta().len();
            for (ia, &a) in space.alpha().masks.iter().enumerate() {
                for (ib, &b) in space.beta().masks.iter().enumerate() {
                    let mut state = 0_u64;
                    let mut sign = 1.0;
                    let mut create = |orbital: usize, state: &mut u64| {
                        let (next, s) = super::super::super::ladder(*state, orbital, true).unwrap();
                        *state = next;
                        sign *= s;
                    };
                    // Operators act right to left: beta highest first, then
                    // alpha highest first, leaves alpha ascending in front.
                    for p in (0..m).rev().filter(|p| b & (1 << p) != 0) {
                        create(2 * p + 1, &mut state);
                    }
                    for p in (0..m).rev().filter(|p| a & (1 << p) != 0) {
                        create(2 * p, &mut state);
                    }
                    let mut unit = vec![0.0; d];
                    unit[ia * nb + ib] = 1.0;
                    let ordered = space.ordered(&unit);
                    let position = dense.binary_search(&state).unwrap();
                    assert_eq!(
                        ordered[position].to_bits(),
                        f64::to_bits(sign),
                        "{m} {sector:?} {a:b} {b:b}"
                    );
                    assert_eq!(space.paired(&ordered), unit);
                }
            }
        }
    }
}
