//! The algebra of one spatial orbital taken as a four-state site.
//!
//! A site holds the two spin orbitals `2k` (α) and `2k + 1` (β) of orbital
//! `k`, and its local state is `s = n_α + 2·n_β`: `0` empty, `1` α, `2` β,
//! `3` doubly occupied. Read as two qubits, least significant first, that is
//! exactly the pair of bits the Jordan–Wigner register of `qemicore_ops`
//! gives the orbital, so a product of site states *is* a computational basis
//! state and no relabelling stands between a matrix-product state here and a
//! statevector there.
//!
//! Fermionic signs are carried the Jordan–Wigner way, mode by mode:
//!
//! ```text
//! a†_j = Z_0 ⋯ Z_{j−1} · σ⁺_j        a_j = Z_0 ⋯ Z_{j−1} · σ⁻_j
//! ```
//!
//! A product of ladder operators is therefore a tensor product over modes of
//! products of `Z`, `σ⁺` and `σ⁻`, and every such product is, up to a sign,
//! one of six one-mode operators ([`Kind`]). [`string_of`] forms that tensor
//! product with its sign. Nothing about a sign is derived by hand anywhere
//! else in the crate: the matrix-product operator, the density matrices and
//! the orbital entropies all go through this one function.

/// A one-mode operator, as a 2×2 matrix indexed `[out][in]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Kind {
    /// Identity.
    I,
    /// `Z = 1 − 2n`.
    Z,
    /// `σ⁺ = |1⟩⟨0|`.
    Raise,
    /// `σ⁻ = |0⟩⟨1|`.
    Lower,
    /// `n = |1⟩⟨1|`.
    Occupied,
    /// `1 − n = |0⟩⟨0|`.
    Empty,
}

const KINDS: [Kind; 6] = [
    Kind::I,
    Kind::Z,
    Kind::Raise,
    Kind::Lower,
    Kind::Occupied,
    Kind::Empty,
];

impl Kind {
    const fn matrix(self) -> [[f64; 2]; 2] {
        match self {
            Self::I => [[1.0, 0.0], [0.0, 1.0]],
            Self::Z => [[1.0, 0.0], [0.0, -1.0]],
            Self::Raise => [[0.0, 0.0], [1.0, 0.0]],
            Self::Lower => [[0.0, 1.0], [0.0, 0.0]],
            Self::Occupied => [[0.0, 0.0], [0.0, 1.0]],
            Self::Empty => [[1.0, 0.0], [0.0, 0.0]],
        }
    }

    const fn index(self) -> u8 {
        self as u8
    }

    /// The operator `|out⟩⟨in|` of one mode.
    pub(crate) const fn transition(out: bool, input: bool) -> Self {
        match (out, input) {
            (false, false) => Self::Empty,
            (true, true) => Self::Occupied,
            (true, false) => Self::Raise,
            (false, true) => Self::Lower,
        }
    }
}

/// `left · right` as a signed [`Kind`], or `None` when the product vanishes.
fn product(left: Kind, right: Kind) -> Option<(f64, Kind)> {
    let (a, b) = (left.matrix(), right.matrix());
    let mut c = [[0.0_f64; 2]; 2];
    for (i, row) in c.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            *entry = a[i][0] * b[0][j] + a[i][1] * b[1][j];
        }
    }
    for sign in [1.0, -1.0] {
        for kind in KINDS {
            let m = kind.matrix();
            let same = (0..2).all(|i| (0..2).all(|j| (c[i][j] - sign * m[i][j]).abs() < 0.5));
            if same {
                return Some((sign, kind));
            }
        }
    }
    None
}

/// Number of distinct site operators: a [`Kind`] on each of the two modes.
pub(crate) const SITE_OPERATORS: usize = 36;

/// Identifier of the site operator `alpha ⊗ beta`.
pub(crate) const fn site_operator(alpha: Kind, beta: Kind) -> u8 {
    alpha.index() + 6 * beta.index()
}

/// The identity on a site.
pub(crate) const SITE_IDENTITY: u8 = site_operator(Kind::I, Kind::I);

/// The fermion parity `Z ⊗ Z` of a site.
pub(crate) const SITE_PARITY: u8 = site_operator(Kind::Z, Kind::Z);

/// The site operator `|out⟩⟨in|` for local states `out` and `in`.
pub(crate) const fn site_transition(out: usize, input: usize) -> u8 {
    site_operator(
        Kind::transition(out & 1 == 1, input & 1 == 1),
        Kind::transition(out & 2 == 2, input & 2 == 2),
    )
}

/// Non-zero entries `(out, in, value)` of every site operator, in a fixed
/// order.
#[derive(Debug, Clone)]
pub(crate) struct SiteTable {
    entries: Vec<Vec<(usize, usize, f64)>>,
}

impl SiteTable {
    pub(crate) fn new() -> Self {
        let mut entries = Vec::with_capacity(SITE_OPERATORS);
        for beta in KINDS {
            for alpha in KINDS {
                let (ma, mb) = (alpha.matrix(), beta.matrix());
                let mut list = Vec::new();
                for out in 0..4_usize {
                    for input in 0..4_usize {
                        let value = ma[out & 1][input & 1] * mb[out >> 1][input >> 1];
                        if value != 0.0 {
                            list.push((out, input, value));
                        }
                    }
                }
                entries.push(list);
            }
        }
        Self { entries }
    }

    /// Non-zero entries `(out, in, value)` of site operator `id`.
    pub(crate) fn entries(&self, id: u8) -> &[(usize, usize, f64)] {
        &self.entries[usize::from(id)]
    }
}

/// The product of ladder operators `ops[0] · ops[1] ⋯`, each `(mode, creation)`,
/// as a sign and one site operator per site of an `n`-site chain.
///
/// The leftmost operator is applied last, as written. `None` when the product
/// is identically zero (the same mode created twice, say).
pub(crate) fn string_of(ops: &[(usize, bool)], sites: usize) -> Option<(f64, Vec<u8>)> {
    let mut modes = vec![Kind::I; 2 * sites];
    let mut sign = 1.0;
    for &(mode, creation) in ops {
        let ladder = if creation { Kind::Raise } else { Kind::Lower };
        for (j, slot) in modes.iter_mut().enumerate().take(mode + 1) {
            let factor = if j == mode { ladder } else { Kind::Z };
            let (s, kind) = product(*slot, factor)?;
            sign *= s;
            *slot = kind;
        }
    }
    let string = modes
        .chunks_exact(2)
        .map(|pair| site_operator(pair[0], pair[1]))
        .collect();
    Some((sign, string))
}

/// Number of α and β electrons in local state `s`.
pub(crate) fn occupation(s: usize) -> (u8, u8) {
    (u8::from(s & 1 == 1), u8::from(s & 2 == 2))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 4×4 matrix of a string on one site, for the checks below.
    fn dense(table: &SiteTable, id: u8) -> [[f64; 4]; 4] {
        let mut m = [[0.0; 4]; 4];
        for &(out, input, value) in table.entries(id) {
            m[out][input] = value;
        }
        m
    }

    #[test]
    fn products_of_one_mode_operators_close_with_the_right_signs() {
        assert_eq!(product(Kind::Z, Kind::Raise), Some((-1.0, Kind::Raise)));
        assert_eq!(product(Kind::Raise, Kind::Z), Some((1.0, Kind::Raise)));
        assert_eq!(
            product(Kind::Raise, Kind::Lower),
            Some((1.0, Kind::Occupied))
        );
        assert_eq!(product(Kind::Lower, Kind::Raise), Some((1.0, Kind::Empty)));
        assert_eq!(product(Kind::Raise, Kind::Raise), None);
        assert_eq!(product(Kind::Z, Kind::Z), Some((1.0, Kind::I)));
    }

    /// On one site `a†_β a_α` moves the electron from α to β, and the
    /// Jordan–Wigner `Z` on the α mode gives the sign: `a†_β a_α |α⟩ = |β⟩`
    /// because `a_α` acts first and leaves the α mode empty for the `Z`.
    #[test]
    fn a_spin_flip_on_one_site_has_the_jordan_wigner_sign() {
        let table = SiteTable::new();
        let (sign, string) = string_of(&[(1, true), (0, false)], 1).unwrap();
        let m = dense(&table, string[0]);
        assert!((sign * m[2][1] - 1.0).abs() < 1e-15);
        // And the reverse order, a_α a†_β, anticommutes.
        let (sign, string) = string_of(&[(0, false), (1, true)], 1).unwrap();
        let m = dense(&table, string[0]);
        assert!((sign * m[2][1] + 1.0).abs() < 1e-15);
    }

    #[test]
    fn a_hop_between_sites_carries_the_parity_of_the_modes_between() {
        // a†_{0α} a_{1α}: modes 0 and 2, with mode 1 (β of site 0) between.
        let (sign, string) = string_of(&[(0, true), (2, false)], 2).unwrap();
        assert!((sign - 1.0).abs() < 1e-15);
        assert_eq!(string[0], site_operator(Kind::Raise, Kind::Z));
        assert_eq!(string[1], site_operator(Kind::Lower, Kind::I));
    }

    #[test]
    fn transitions_are_single_matrix_units() {
        let table = SiteTable::new();
        for out in 0..4 {
            for input in 0..4 {
                let m = dense(&table, site_transition(out, input));
                for (i, row) in m.iter().enumerate() {
                    for (j, value) in row.iter().enumerate() {
                        let expected = f64::from(u8::from(i == out && j == input));
                        assert!((value - expected).abs() < 1e-15);
                    }
                }
            }
        }
    }
}
