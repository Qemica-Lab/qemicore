//! Qubitization of a materials Hamiltonian in Bloch orbitals: what the
//! symmetry-adapted block encodings share.
//!
//! With `N_k` crystal momenta and `N` spin orbitals in the primitive cell the
//! two-electron integrals `V_{pk, q(k⊖Q), r(k′⊖Q), sk′}` carry three momentum
//! labels instead of four, and a block encoding that outputs only the
//! symmetry-unique data pays roughly `√N_k` less QROM than the same circuit
//! run on the supercell. The submodules hold the three representations whose
//! cost the source prints completely: [`sparse`], [`single_factorization`]
//! and [`double_factorization`].
//!
//! # The source
//!
//! Rubin, Berry, Malone, White, Khattar, `DePrince`, Sicolo, Kühn, Kaicher,
//! Lee and Babbush, "Fault-tolerant quantum simulation of materials using
//! Bloch orbitals", PRX Quantum 4, 040303 (2023), read as arXiv:2302.05531v1
//! (the only arXiv version) on 2026-10-14, Appendices A–D. Equation numbers
//! below are that version's.
//!
//! - Eq. (15): `⌈πλ/(2ε_PEA)⌉` steps of the walk, each one block encoding.
//! - Eq. (16): the advanced QROM over `L` items of `m` bits costs
//!   `⌈L/k⌉ + m(k − 1)` Toffolis "where `k` is a power of 2", and its erasure
//!   `⌈L/k⌉ + k` (Eqs. (A17)–(A18)). Both are minimised here over every power
//!   of two, `k = 1` included; a tie goes to the smaller `k`, which holds fewer
//!   qubits. The two-register forms of Eqs. (B12)–(B13) likewise.
//! - Eq. (A12): `n_k = ⌈log N_x⌉ + ⌈log N_y⌉ + ⌈log N_z⌉` bits for a crystal
//!   momentum on an `N_x × N_y × N_z` mesh.
//!
//! # `λ` and `ε` are the caller's, and must be the same kind
//!
//! Every `λ` of the paper is a sum over *all* `N_k` momenta, and "when
//! computing intensive quantities, such as the energy per cell, the `λ` factor
//! is scaled by `1/N_k`" (below Eq. (15)). The encodings here take `λ` and the
//! precision as numbers and form `⌈πλ/(2ε)⌉`; whether both are for the whole
//! simulation cell or both per cell is the caller's statement, and the only
//! thing that matters is that they match.
//!
//! # An inconsistency between Eq. (A12) and Table VI, found and not adopted
//!
//! Table VI (`LiNiO₂`) prints `λ`, `N`, the mesh, the Toffoli count and the
//! logical qubits. Its single-factorization rows are reproduced from those
//! printed inputs — see [`single_factorization`] — on the four rows whose mesh
//! has `N_x = N_y = N_z`. On the four rows with an unequal mesh (`[2,2,1]`,
//! `[4,4,2]`, `[1,2,1]`, `[2,4,2]`) Eq. (A12) gives Toffoli counts 2–5% and
//! qubit counts 4–8% *below* the table, and the whole difference is the width
//! of the momentum registers: with `n_k = 3 max_i ⌈log N_i⌉` in place of
//! Eq. (A12)'s sum, all eight rows agree to the three printed figures and
//! within eight qubits. The sparse rows are consistent with a third width,
//! `Σ_i max(1, ⌈log N_i⌉)`. Neither rule is printed in the paper, so neither
//! is this module's: [`Cell::momentum_bits`] is Eq. (A12) unless the caller
//! declares a wider register in [`Cell::momentum_register`], which is how the
//! tests state each reading and hold its result.
//!
//! # Tensor hypercontraction is refused
//!
//! Appendix D costs the k-point THC block encoding as fifteen itemised
//! Toffoli costs and sixteen qubit items joined by a rule of maxima; it prints
//! no total. Three multiplicities are not stated (the `2n_k` sign flip of item
//! 7, the Toffoli of item 9 and the `N_k − 1` unary iteration of item 14), the
//! one sub-total that can be checked does not add up (Eq. (D9) prints
//! `N_x + N_y + N_z` where the three listed parts give twice that), Eq. (D11)
//! and Eq. (D20) give the same QROM output two different widths
//! (`n_k + ℵ` and `n_k + ℶ`), and Table III's two THC rows print neither `λ`
//! nor the widths, so no reading could be checked. A total assembled from that
//! would be a guess with a citation; [`tensor_hypercontraction_refusal`] is
//! the error a caller gets instead.

pub mod double_factorization;
pub mod single_factorization;
pub mod sparse;

use qemicore_common::{QError, Result};

use crate::encoding::Inputs;

/// The source, as every model string of these modules cites it.
pub const SOURCE: &str = "Rubin et al., PRX Quantum 4, 040303 (2023), arXiv:2302.05531v1";

/// Bits `b_r` for the ancilla rotation of an equal-superposition preparation.
///
/// The paper leaves `b_r` a symbol. Seven is the value Lee *et al.* say "can
/// typically be taken", and with it Table VI's single-factorization rows are
/// reproduced; it is a field of every encoding, printed in the model string.
pub const DEFAULT_ROTATION_BITS: u32 = 7;

/// Most k-points per axis accepted.
pub const MAX_MESH: u64 = 1 << 10;

/// Most spin orbitals in the primitive cell accepted.
pub const MAX_CELL_SPIN_ORBITALS: u64 = 1 << 16;

/// Widest crystal-momentum register a caller may declare.
pub const MAX_MOMENTUM_BITS: u64 = 64;

/// Most items any QROM of these encodings may be asked to hold. The products
/// behind it are formed in 128-bit integers and refused above this.
pub const MAX_ITEMS: u128 = 1 << 62;

/// Largest power of two tried for one QROM register, `2^40`.
const SPLIT_SEARCH: u32 = 40;

/// Largest power of two tried for each register of a two-register QROM.
const SPLIT_SEARCH_TWO: u32 = 24;

/// The primitive cell and its k-point mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cell {
    /// Spin orbitals in the primitive cell, `N`; twice the number of bands.
    pub spin_orbitals: u64,
    /// The k-point mesh `[N_x, N_y, N_z]`; `N_k` is their product.
    pub mesh: [u64; 3],
    /// Bits of one crystal-momentum register, or `None` for Eq. (A12). A
    /// declared width may be wider than Eq. (A12)'s, never narrower.
    pub momentum_register: Option<u64>,
}

impl Cell {
    /// A cell with the momentum register of Eq. (A12).
    #[must_use]
    pub fn new(spin_orbitals: u64, mesh: [u64; 3]) -> Self {
        Self {
            spin_orbitals,
            mesh,
            momentum_register: None,
        }
    }

    /// `N_k = N_x N_y N_z`.
    #[must_use]
    pub fn k_points(&self) -> u64 {
        self.mesh.iter().fold(1_u64, |n, &m| n.saturating_mul(m))
    }

    /// The system register, `N N_k` qubits.
    #[must_use]
    pub fn system_qubits(&self) -> u64 {
        self.spin_orbitals.saturating_mul(self.k_points())
    }

    /// `n_N = ⌈log₂(N/2)⌉`: bits of one band index.
    #[must_use]
    pub fn band_bits(&self) -> u64 {
        ceil_log2(u128::from(self.spin_orbitals / 2))
    }

    /// Eq. (A12): `⌈log N_x⌉ + ⌈log N_y⌉ + ⌈log N_z⌉`.
    #[must_use]
    pub fn summed_momentum_bits(&self) -> u64 {
        self.mesh.iter().map(|&m| ceil_log2(u128::from(m))).sum()
    }

    /// `n_k`: the declared register width, or Eq. (A12).
    ///
    /// # Errors
    /// As [`Cell::validate`].
    pub fn momentum_bits(&self) -> Result<u64> {
        self.validate()?;
        Ok(self
            .momentum_register
            .unwrap_or_else(|| self.summed_momentum_bits()))
    }

    /// Refuse a cell outside the domain the formulas are stated for.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for an odd spin-orbital count or one below
    /// four, a mesh with a zero or more than [`MAX_MESH`] points on an axis,
    /// or a declared momentum register narrower than Eq. (A12) or wider than
    /// [`MAX_MOMENTUM_BITS`].
    pub fn validate(&self) -> Result<()> {
        let n = self.spin_orbitals;
        if n < 4 || !n.is_multiple_of(2) || n > MAX_CELL_SPIN_ORBITALS {
            return Err(invalid(
                "spin_orbitals",
                format!(
                    "{n} spin orbitals in the primitive cell; the band registers hold \
                     ceil(log2(N/2)) qubits, so N must be even, at least four and at most \
                     {MAX_CELL_SPIN_ORBITALS}"
                ),
            ));
        }
        if self.mesh.iter().any(|&m| m == 0 || m > MAX_MESH) {
            return Err(invalid(
                "mesh",
                format!(
                    "k-point mesh {:?}; each axis needs 1..={MAX_MESH} points",
                    self.mesh
                ),
            ));
        }
        if let Some(bits) = self.momentum_register {
            let least = self.summed_momentum_bits();
            if bits < least || bits > MAX_MOMENTUM_BITS {
                return Err(invalid(
                    "momentum_register",
                    format!(
                        "a {bits}-bit crystal-momentum register for mesh {:?}; Eq. (A12) of Rubin \
                         et al. needs {least} bits and this build holds at most \
                         {MAX_MOMENTUM_BITS}",
                        self.mesh
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// The error every request for a k-point THC cost gets: the reasons, by
/// equation, that Appendix D of the source is not turned into a total here.
#[must_use]
pub fn tensor_hypercontraction_refusal() -> QError {
    QError::Unsupported {
        what: "a Bloch-orbital tensor-hypercontraction cost".into(),
        hint: Some(
            "Appendix D of Rubin et al. (arXiv:2302.05531v1) itemises the k-point THC block \
             encoding but prints no total: the multiplicities of items 7, 9 and 14 are not \
             stated, Eq. (D9) prints N_x + N_y + N_z where its listed parts give twice that, \
             Eqs. (D11) and (D20) disagree about one QROM's output width, and Table III prints \
             neither lambda nor the register widths of its two THC rows, so no assembled total \
             could be checked. The sparse, single-factorization and double-factorization \
             costs of the same paper are available"
                .into(),
        ),
    }
}

pub(crate) fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("bloch.{field}"),
        message,
    }
}

pub(crate) fn overflow(what: &str) -> QError {
    QError::Numeric {
        operation: "bloch-orbital encoding cost".into(),
        message: format!(
            "{what} exceeds the range this build holds; no saturated count is reported"
        ),
    }
}

/// `⌈log₂ x⌉` for a positive integer; zero for `x ≤ 1`.
pub(crate) fn ceil_log2(x: u128) -> u64 {
    if x <= 1 {
        0
    } else {
        u64::from(u128::BITS - (x - 1).leading_zeros())
    }
}

/// `⌈log₂(x/k)⌉` for `k` a power of two, floored at zero: a register cannot
/// have a negative width, which the raw expression gives when the split
/// exceeds the count.
pub(crate) fn address_bits(items: u128, split: u64) -> u64 {
    ceil_log2(items).saturating_sub(u64::from(split.trailing_zeros()))
}

/// The largest `η` with `2^η` a factor of `x`.
pub(crate) fn power_of_two_factor(x: u128) -> u64 {
    if x == 0 {
        0
    } else {
        u64::from(x.trailing_zeros())
    }
}

/// One QROM: the power of two it splits its items by, and its Toffolis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qrom {
    /// `k`, a power of two.
    pub split: u64,
    /// Toffolis at that `k`.
    pub toffolis: u128,
}

/// A QROM over two registers: both splits and the Toffolis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QromTwo {
    /// `k₁`, for the first register.
    pub first: u64,
    /// `k₂`, for the second.
    pub second: u64,
    /// Toffolis at those splits.
    pub toffolis: u128,
}

/// `min_k Σ_i ⌈items_i/k⌉ + overhead(k)` over powers of two, the smaller `k`
/// on a tie. Several item counts share one `k` where the source writes one
/// `k` for several QROMs (Eqs. (C25)–(C27)).
fn best_split(items: &[u128], overhead: impl Fn(u128) -> u128) -> Qrom {
    let mut best = Qrom {
        split: 1,
        toffolis: u128::MAX,
    };
    for j in 0..=SPLIT_SEARCH {
        let k = 1_u128 << j;
        let toffolis = items
            .iter()
            .fold(overhead(k), |sum, &d| sum.saturating_add(d.div_ceil(k)));
        if toffolis < best.toffolis {
            best = Qrom {
                split: 1 << j,
                toffolis,
            };
        }
    }
    best
}

/// Eqs. (16), (A17): `Σ_i ⌈items_i/k⌉ + copies · width · (k − 1)` at the best
/// common `k`.
pub(crate) fn qrom(items: &[u128], width: u64, copies: u128) -> Qrom {
    best_split(items, |k| {
        copies
            .saturating_mul(u128::from(width))
            .saturating_mul(k - 1)
    })
}

/// Eq. (A18): the erasure, `Σ_i ⌈items_i/k⌉ + copies · k`.
pub(crate) fn qrom_erasure(items: &[u128], copies: u128) -> Qrom {
    best_split(items, |k| copies.saturating_mul(k))
}

fn best_split_two(first: u128, second: u128, overhead: impl Fn(u128) -> u128) -> QromTwo {
    let mut best = QromTwo {
        first: 1,
        second: 1,
        toffolis: u128::MAX,
    };
    for j1 in 0..=SPLIT_SEARCH_TWO {
        for j2 in 0..=SPLIT_SEARCH_TWO {
            let (k1, k2) = (1_u128 << j1, 1_u128 << j2);
            let toffolis = first
                .div_ceil(k1)
                .saturating_mul(second.div_ceil(k2))
                .saturating_add(overhead(k1 * k2));
            if toffolis < best.toffolis {
                best = QromTwo {
                    first: 1 << j1,
                    second: 1 << j2,
                    toffolis,
                };
            }
        }
    }
    best
}

/// Eq. (B12): `⌈a/k₁⌉⌈b/k₂⌉ + width (k₁k₂ − 1)`.
pub(crate) fn qrom_two(first: u128, second: u128, width: u64) -> QromTwo {
    best_split_two(first, second, |k| u128::from(width).saturating_mul(k - 1))
}

/// Eq. (B13): `⌈a/k₁⌉⌈b/k₂⌉ + k₁k₂`.
pub(crate) fn qrom_two_erasure(first: u128, second: u128) -> QromTwo {
    best_split_two(first, second, |k| k)
}

/// What every encoding checks of its [`Inputs`] and returns: `ℵ` and the
/// steps of Eq. (15).
pub(crate) struct Checked {
    pub(crate) coefficient_bits: u64,
    pub(crate) rotation_bits: u64,
    pub(crate) steps: u64,
}

pub(crate) fn check(cell: &Cell, inputs: &Inputs, rotation_bits: u32) -> Result<Checked> {
    cell.validate()?;
    if inputs.spin_orbitals as u64 != cell.system_qubits() {
        return Err(QError::InvalidInput {
            field: "encoding.spin_orbitals".into(),
            message: format!(
                "{} spin orbitals; a cell of N = {} on a {:?} mesh has N N_k = {}",
                inputs.spin_orbitals,
                cell.spin_orbitals,
                cell.mesh,
                cell.system_qubits()
            ),
        });
    }
    if !(inputs.lambda.is_finite() && inputs.lambda > 0.0) {
        return Err(QError::InvalidInput {
            field: "encoding.lambda".into(),
            message: format!("one-norm {} must be positive and finite", inputs.lambda),
        });
    }
    if !(inputs.precision.is_finite() && inputs.precision > 0.0) {
        return Err(QError::InvalidInput {
            field: "encoding.precision".into(),
            message: format!("precision {} must be positive and finite", inputs.precision),
        });
    }
    for (name, bits) in [
        ("encoding.coefficient_bits", inputs.coefficient_bits),
        ("bloch.rotation_bits", rotation_bits),
    ] {
        if !(1..=crate::encoding::MAX_PRECISION_BITS).contains(&bits) {
            return Err(QError::InvalidInput {
                field: name.into(),
                message: format!(
                    "{bits} bits; expected 1..={}",
                    crate::encoding::MAX_PRECISION_BITS
                ),
            });
        }
    }
    // Eq. (15): ⌈πλ/(2ε)⌉.
    let raw = (std::f64::consts::PI * inputs.lambda / (2.0 * inputs.precision)).ceil();
    if !raw.is_finite() || raw >= 2f64.powi(62) {
        return Err(overflow("the number of walk steps"));
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "finite, positive and below 2^62 on the lines above"
    )]
    let steps = raw.max(1.0) as u64;
    Ok(Checked {
        coefficient_bits: u64::from(inputs.coefficient_bits),
        rotation_bits: u64::from(rotation_bits),
        steps,
    })
}

/// A signed sum of step costs as a count, or the error naming it.
pub(crate) fn count(total: i128, what: &str) -> Result<u64> {
    u64::try_from(total).map_err(|_| QError::Numeric {
        operation: "bloch-orbital encoding cost".into(),
        message: format!("{what} came out as {total}, which is not a count this build holds"),
    })
}

/// An item count, refused above [`MAX_ITEMS`].
pub(crate) fn items(value: u128, what: &str) -> Result<u128> {
    if value == 0 || value > MAX_ITEMS {
        Err(overflow(what))
    } else {
        Ok(value)
    }
}

/// A QROM cost as a signed term of a step total. Costs above `2^126` come only
/// from saturated arithmetic and are refused.
pub(crate) fn signed(toffolis: u128, what: &str) -> Result<i128> {
    i128::try_from(toffolis)
        .ok()
        .filter(|t| *t < 1 << 126)
        .ok_or_else(|| overflow(what))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logarithms_and_factors_are_exact_in_integers() {
        assert_eq!(ceil_log2(1), 0);
        assert_eq!(ceil_log2(2), 1);
        assert_eq!(ceil_log2(3), 2);
        assert_eq!(ceil_log2(1 << 40), 40);
        assert_eq!(ceil_log2((1 << 40) + 1), 41);
        assert_eq!(power_of_two_factor(53824), 6);
        assert_eq!(power_of_two_factor(7), 0);
        // ⌈log₂(3713/16)⌉ = ⌈7.86⌉ = 8 = 12 − 4.
        assert_eq!(address_bits(3713, 16), 8);
        assert_eq!(address_bits(5, 64), 0);
    }

    #[test]
    fn the_qrom_minimum_is_the_brute_force_minimum_over_powers_of_two() {
        for (d, m) in [(1_u128, 7_u64), (100, 3), (3713, 43), (610_700_000, 81)] {
            let got = qrom(&[d], m, 1);
            let brute = (0..50)
                .map(|j| d.div_ceil(1 << j) + u128::from(m) * ((1 << j) - 1))
                .min()
                .unwrap();
            assert_eq!(got.toffolis, brute, "d = {d}, m = {m}");
            assert!(got.split.is_power_of_two());
            let erased = qrom_erasure(&[d], 1);
            let brute = (0..50)
                .map(|j| d.div_ceil(1 << j) + (1 << j))
                .min()
                .unwrap();
            assert_eq!(erased.toffolis, brute);
        }
        // Fewer items than output bits: k = 1, one Toffoli per item.
        assert_eq!(
            qrom(&[5], 100, 1),
            Qrom {
                split: 1,
                toffolis: 5
            }
        );
        // Two registers: ⌈3713/16⌉⌈53824/128⌉ + 43·2047 = 233·421 + 88021.
        let two = qrom_two(3713, 53824, 43);
        assert_eq!((two.first, two.second, two.toffolis), (16, 128, 186_114));
    }

    #[test]
    fn cells_outside_the_stated_domain_are_refused() {
        let ok = Cell::new(52, [2, 2, 2]);
        assert_eq!((ok.k_points(), ok.system_qubits()), (8, 416));
        assert_eq!((ok.band_bits(), ok.momentum_bits().unwrap()), (5, 3));
        assert_eq!(Cell::new(52, [3, 3, 3]).momentum_bits().unwrap(), 6);
        assert_eq!(Cell::new(52, [1, 2, 1]).momentum_bits().unwrap(), 1);
        for bad in [
            Cell::new(2, [1, 1, 1]),
            Cell::new(53, [1, 1, 1]),
            Cell::new(52, [0, 1, 1]),
            Cell::new(52, [1, MAX_MESH + 1, 1]),
            Cell {
                momentum_register: Some(2),
                ..ok
            },
            Cell {
                momentum_register: Some(MAX_MOMENTUM_BITS + 1),
                ..ok
            },
        ] {
            assert_eq!(bad.validate().unwrap_err().code(), "INVALID_INPUT");
        }
        let padded = Cell {
            momentum_register: Some(6),
            ..Cell::new(52, [2, 4, 2])
        };
        assert_eq!(padded.momentum_bits().unwrap(), 6);
        assert_eq!(padded.summed_momentum_bits(), 4);
    }

    #[test]
    fn thc_is_refused_by_name_with_its_reasons() {
        let err = tensor_hypercontraction_refusal();
        assert_eq!(err.code(), "UNSUPPORTED");
        let text = err.to_string();
        assert!(text.contains("tensor-hypercontraction"), "{text}");
    }
}
