//! Hamiltonian matrix elements between determinants, by the Slater–Condon
//! rules, and the excitations that connect them.
//!
//! Determinants are occupation bit strings in the convention of
//! [`crate::casci`]: bit `2p` is spatial orbital `p` with α spin, bit
//! `2p + 1` with β spin, and a determinant is the product of creation
//! operators in ascending bit order. For the Hamiltonian
//! `H = Σ h_pq a†_pσ a_qσ + ½ Σ (pq|rs) a†_pσ a†_rτ a_sτ a_qσ`, with
//! `i, j, k` occupied and `a, b` empty spin orbitals of the ket `|J⟩`:
//!
//! ```text
//! ⟨J|H|J⟩            = Σ_k h_kk + ½ Σ_kl [(kk|ll) − δ_σ (kl|lk)]
//! ⟨a†_a a_i J|H|J⟩   = h_ai + Σ_k [(ai|kk) − δ_σ (ak|ki)]
//! ⟨a†_a a†_b a_j a_i J|H|J⟩ = (ai|bj) δ_σ(a,i) δ_σ(b,j) − (aj|bi) δ_σ(a,j) δ_σ(b,i)
//! ```
//!
//! where `δ_σ` requires equal spins and the bra on the left is the operator
//! string applied to the ket *with the sign that application produces* — the
//! parity of the occupied bits each operator passes. That sign is taken from
//! the same [`ladder`] the dense solver builds its matrix with, so the two
//! agree on phases by construction; the tests check the rules themselves
//! against a matrix assembled from operator strings with no rule in it.
//!
//! The magnitude of a double-excitation element depends only on the four
//! orbitals, not on the rest of the determinant. That is what makes the
//! heat-bath tables of [`HeatBath`] possible: for each pair of occupied spin
//! orbitals the candidate pairs of empty ones are listed once, sorted by the
//! magnitude of the element, and a screen `|H| ≥ cutoff` reads a prefix of
//! the list instead of testing every double excitation (Holmes, Tubman and
//! Umrigar).

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;

use crate::active::ActiveHamiltonian;
use crate::casci::ladder;

/// The integrals with the diagonal combinations precomputed.
pub(super) struct Integrals<'a> {
    /// Spatial orbitals.
    pub n: usize,
    h: &'a ActiveHamiltonian,
    /// `(pp|qq)`, flat `n²`.
    coulomb: Vec<f64>,
    /// `(pq|qp)`, flat `n²`.
    exchange: Vec<f64>,
}

impl<'a> Integrals<'a> {
    pub(super) fn new(h: &'a ActiveHamiltonian) -> Self {
        let n = h.one_body.rows();
        let mut coulomb = vec![0.0; n * n];
        let mut exchange = vec![0.0; n * n];
        for p in 0..n {
            for q in 0..n {
                coulomb[p * n + q] = h.two_body[((p * n + p) * n + q) * n + q];
                exchange[p * n + q] = h.two_body[((p * n + q) * n + q) * n + p];
            }
        }
        Self {
            n,
            h,
            coulomb,
            exchange,
        }
    }

    /// `(pq|rs)` over spatial orbitals.
    fn g(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let n = self.n;
        self.h.two_body[((p * n + q) * n + r) * n + s]
    }

    /// `⟨J|H|J⟩`.
    pub(super) fn diagonal(&self, state: u64) -> f64 {
        let n = self.n;
        let mut energy = 0.0;
        let mut outer = state;
        while outer != 0 {
            let k = outer.trailing_zeros() as usize;
            outer &= outer - 1;
            energy += self.h.one_body.get(k / 2, k / 2);
            // Each unordered pair once: the remaining higher bits.
            let mut inner = outer;
            while inner != 0 {
                let l = inner.trailing_zeros() as usize;
                inner &= inner - 1;
                energy += self.coulomb[(k / 2) * n + l / 2];
                if k % 2 == l % 2 {
                    energy -= self.exchange[(k / 2) * n + l / 2];
                }
            }
        }
        energy
    }

    /// `⟨a†_a a_i J|H|J⟩` without the sign of the operator string, for spin
    /// orbitals `i` occupied and `a` empty in `state`, of equal spin.
    fn single_unsigned(&self, state: u64, i: usize, a: usize) -> f64 {
        let (pi, pa) = (i / 2, a / 2);
        let mut value = self.h.one_body.get(pa, pi);
        let mut rest = state & !(1_u64 << i);
        while rest != 0 {
            let k = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            value += self.g(pa, pi, k / 2, k / 2);
            if k % 2 == i % 2 {
                value -= self.g(pa, k / 2, k / 2, pi);
            }
        }
        value
    }

    /// `(ai|bj) δδ − (aj|bi) δδ` for spin orbitals `i < j` and `a < b`.
    fn double_unsigned(&self, i: usize, j: usize, a: usize, b: usize) -> f64 {
        let mut value = 0.0;
        if a % 2 == i % 2 && b % 2 == j % 2 {
            value += self.g(a / 2, i / 2, b / 2, j / 2);
        }
        if a % 2 == j % 2 && b % 2 == i % 2 {
            value -= self.g(a / 2, j / 2, b / 2, i / 2);
        }
        value
    }

    /// `⟨bra|H|ket⟩` for any two determinants of one sector.
    pub(super) fn element(&self, bra: u64, ket: u64) -> f64 {
        let difference = bra ^ ket;
        match difference.count_ones() {
            0 => self.diagonal(ket),
            2 => {
                let i = (difference & ket).trailing_zeros() as usize;
                let a = (difference & bra).trailing_zeros() as usize;
                if i % 2 != a % 2 {
                    return 0.0;
                }
                single_sign(ket, i, a) * self.single_unsigned(ket, i, a)
            }
            4 => {
                let holes = difference & ket;
                let particles = difference & bra;
                if holes.count_ones() != 2 {
                    return 0.0;
                }
                let i = holes.trailing_zeros() as usize;
                let j = 63 - holes.leading_zeros() as usize;
                let a = particles.trailing_zeros() as usize;
                let b = 63 - particles.leading_zeros() as usize;
                let value = self.double_unsigned(i, j, a, b);
                if value == 0.0 {
                    0.0
                } else {
                    double_sign(ket, i, j, a, b) * value
                }
            }
            _ => 0.0,
        }
    }
}

/// The sign of `a†_a a_i |state⟩`, or zero when the string annihilates it.
fn single_sign(state: u64, i: usize, a: usize) -> f64 {
    let Some((after, first)) = ladder(state, i, false) else {
        return 0.0;
    };
    let Some((_, second)) = ladder(after, a, true) else {
        return 0.0;
    };
    first * second
}

/// The sign of `a†_a a†_b a_j a_i |state⟩`, or zero when the string
/// annihilates it.
fn double_sign(state: u64, i: usize, j: usize, a: usize, b: usize) -> f64 {
    let mut current = state;
    let mut sign = 1.0;
    for (orbital, create) in [(i, false), (j, false), (b, true), (a, true)] {
        let Some((next, factor)) = ladder(current, orbital, create) else {
            return 0.0;
        };
        current = next;
        sign *= factor;
    }
    sign
}

/// One candidate of a heat-bath list: the empty pair and its element.
#[derive(Clone, Copy)]
struct Candidate {
    a: u8,
    b: u8,
    value: f64,
}

/// For every pair of spin orbitals `i < j`, the pairs `a < b` a double
/// excitation can reach with a non-zero element, by descending magnitude.
pub(super) struct HeatBath {
    /// Spin orbitals, `2n`.
    spin_orbitals: usize,
    /// Lists indexed `i · 2n + j`.
    lists: Vec<Vec<Candidate>>,
}

impl HeatBath {
    /// Bytes the tables occupy at most: every spin-conserving quadruple.
    pub(super) fn bytes_bound(orbitals: usize) -> u64 {
        let m = 2 * orbitals as u64;
        let pairs = m * m.saturating_sub(1) / 2;
        pairs * pairs * size_of::<Candidate>() as u64
    }

    /// Build the tables: `O(n⁴ log n)`.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a spin-orbital index is below 64"
    )]
    pub(super) fn new(ctx: &Ctx, integrals: &Integrals<'_>) -> Result<Self> {
        let m = 2 * integrals.n;
        let mut lists = vec![Vec::new(); m * m];
        for i in 0..m {
            ctx.check_cancelled()?;
            for j in i + 1..m {
                let list = &mut lists[i * m + j];
                for a in 0..m {
                    if a == i || a == j {
                        continue;
                    }
                    for b in a + 1..m {
                        if b == i || b == j {
                            continue;
                        }
                        let value = integrals.double_unsigned(i, j, a, b);
                        if value != 0.0 {
                            list.push(Candidate {
                                a: a as u8,
                                b: b as u8,
                                value,
                            });
                        }
                    }
                }
                // Stable, so equal magnitudes keep ascending (a, b).
                list.sort_by(|x, y| y.value.abs().total_cmp(&x.value.abs()));
            }
        }
        Ok(Self {
            spin_orbitals: m,
            lists,
        })
    }

    /// Every determinant connected to `state` by a single or double
    /// excitation whose element satisfies `H ≠ 0` and `|H · weight| ≥
    /// threshold`, with that element: `visit(determinant, ⟨determinant|H|state⟩)`.
    ///
    /// Singles are each evaluated and tested; doubles read the sorted lists
    /// and stop at the first element below the threshold. The order of the
    /// visits is fixed: singles by `(i, a)`, then doubles by `(i, j)` and
    /// list position.
    pub(super) fn connections(
        &self,
        integrals: &Integrals<'_>,
        state: u64,
        weight: f64,
        threshold: f64,
        mut visit: impl FnMut(u64, f64),
    ) {
        let m = self.spin_orbitals;
        let weight = weight.abs();
        let mut occupied = [0_usize; 64];
        let mut count = 0;
        let mut bits = state;
        while bits != 0 {
            occupied[count] = bits.trailing_zeros() as usize;
            count += 1;
            bits &= bits - 1;
        }
        let occupied = &occupied[..count];

        for &i in occupied {
            for a in (i % 2..m).step_by(2) {
                if state & (1_u64 << a) != 0 {
                    continue;
                }
                let value = integrals.single_unsigned(state, i, a);
                if value != 0.0 && value.abs() * weight >= threshold {
                    let target = state ^ (1_u64 << i) ^ (1_u64 << a);
                    visit(target, single_sign(state, i, a) * value);
                }
            }
        }
        for (position, &i) in occupied.iter().enumerate() {
            for &j in &occupied[position + 1..] {
                for candidate in &self.lists[i * m + j] {
                    if candidate.value.abs() * weight < threshold {
                        break;
                    }
                    let (a, b) = (candidate.a as usize, candidate.b as usize);
                    let pair = (1_u64 << a) | (1_u64 << b);
                    if state & pair != 0 {
                        continue;
                    }
                    let target = state ^ (1_u64 << i) ^ (1_u64 << j) ^ pair;
                    visit(target, double_sign(state, i, j, a, b) * candidate.value);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_tensor::dense::Matrix;

    /// Two orbitals, with integrals chosen so every rule has a distinct
    /// closed-form answer.
    fn two_orbitals() -> ActiveHamiltonian {
        let one_body = Matrix::from_col_major(2, 2, vec![-1.0, 0.1, 0.1, -0.4]).unwrap();
        let mut two_body = vec![0.0; 16];
        let mut set = |p: usize, q: usize, r: usize, s: usize, value: f64| {
            for (a, b, c, d) in [
                (p, q, r, s),
                (q, p, r, s),
                (p, q, s, r),
                (q, p, s, r),
                (r, s, p, q),
                (s, r, p, q),
                (r, s, q, p),
                (s, r, q, p),
            ] {
                two_body[((a * 2 + b) * 2 + c) * 2 + d] = value;
            }
        };
        set(0, 0, 0, 0, 0.7);
        set(1, 1, 1, 1, 0.6);
        set(0, 0, 1, 1, 0.5);
        set(0, 1, 0, 1, 0.2);
        set(0, 0, 0, 1, 0.03);
        set(1, 1, 0, 1, 0.05);
        ActiveHamiltonian {
            one_body,
            two_body,
            core_energy: 0.0,
        }
    }

    #[test]
    fn the_rules_have_their_closed_forms_for_two_electrons_in_two_orbitals() {
        let h = two_orbitals();
        let integrals = Integrals::new(&h);
        // Bits: 0 = 0α, 1 = 0β, 2 = 1α, 3 = 1β.
        let ground = 0b0011;
        let doubly = 0b1100;
        let open = 0b1001; // 0α 1β
        let triplet = 0b0101; // 0α 1α
        // Closed shells: 2h + J. Open shells: h + h + J, less K for equal spins.
        assert!((integrals.diagonal(ground) - (-2.0 + 0.7)).abs() < 1e-15);
        assert!((integrals.diagonal(doubly) - (-0.8 + 0.6)).abs() < 1e-15);
        assert!((integrals.diagonal(open) - (-1.4 + 0.5)).abs() < 1e-15);
        assert!((integrals.diagonal(triplet) - (-1.4 + 0.5 - 0.2)).abs() < 1e-15);
        // The pair excitation (0α0β → 1α1β) is the exchange integral.
        assert!((integrals.element(doubly, ground) - 0.2).abs() < 1e-15);
        assert!((integrals.element(ground, doubly) - 0.2).abs() < 1e-15);
        // 0β → 1β from the closed shell: h_10 + (10|00), with no sign,
        // because no occupied bit lies between bits 1 and 3 once 1 is empty
        // and bit 0 is passed by both operators.
        assert!((integrals.element(open, ground) - (0.1 + 0.03)).abs() < 1e-15);
        // 0α → 1α: the operator passes the occupied 0β, once.
        assert!((integrals.element(0b0110, ground) + (0.1 + 0.03)).abs() < 1e-15);
        // Different spin projections never connect.
        assert!(integrals.element(triplet, ground).abs() < f64::MIN_POSITIVE);
    }

    #[test]
    fn connections_visit_exactly_the_non_zero_elements_above_the_threshold() {
        let ctx = Ctx::new();
        let h = two_orbitals();
        let integrals = Integrals::new(&h);
        let bath = HeatBath::new(&ctx, &integrals).unwrap();
        let ground = 0b0011;
        let collect = |threshold: f64| {
            let mut seen = Vec::new();
            bath.connections(&integrals, ground, 1.0, threshold, |state, value| {
                seen.push((state, value));
            });
            seen
        };
        let all = collect(0.0);
        assert_eq!(all.len(), 3);
        for &(state, value) in &all {
            assert_eq!(value.to_bits(), integrals.element(state, ground).to_bits());
        }
        // Singles are 0.13 in magnitude, the double 0.2.
        assert_eq!(collect(0.15), vec![(0b1100, 0.2)]);
        assert!(collect(0.25).is_empty());
        // The weight scales the test, not the element.
        let mut scaled = Vec::new();
        bath.connections(&integrals, ground, -0.5, 0.09, |state, value| {
            scaled.push((state, value));
        });
        assert_eq!(scaled, vec![(0b1100, 0.2)]);
    }
}
