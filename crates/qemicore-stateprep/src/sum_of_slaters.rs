//! Preparation of a sum of Slater determinants `Σ_I c_I |D_I⟩`.
//!
//! The Hartree–Fock state, an MP2-inspired state, a selected-CI vector and a
//! CAS vector are all [`Expansion`]s, and this turns one into a logical
//! circuit on the `2n` Jordan–Wigner qubits. A single determinant is its `X`
//! gates and nothing else.
//!
//! # The construction
//!
//! For `L ≥ 2` determinants, with `k = ⌈log₂ L⌉` index qubits, one flag qubit
//! and clean scratch qubits for the multiply controlled gates:
//!
//! 1. Prepare `Σ_I c_I |I⟩` on the index register by the rotation tree of
//!    `qemicore_qir::state_prep`. The coefficients are real and keep their
//!    signs.
//! 2. For each `I` in turn: raise the flag when the index register reads
//!    `I`; controlled on the flag, write `D_I` into the system register and
//!    clear the bits of `I` from the index register; then lower the flag
//!    when the system register reads `D_I`.
//!
//! After step 2 for `I`, the branch that carried index `I` holds `|D_I⟩` on
//! the system, zero on the index register and a lowered flag. Lowering the
//! flag must recognise `D_I` among everything the system register can hold
//! at that moment: the determinants already written and the all-zero string
//! of the branches still waiting. It does not need all `2n` qubits for that.
//! A set of *discriminating qubits* on which the determinants and the zero
//! string are pairwise different is chosen greedily, and only those control
//! the flag. This is the idea of the sum-of-Slaters scheme of Fomichev *et
//! al.* (2024) — identify a determinant from a few of its bits and use that
//! to disentangle the index — in a deliberately plain form: one multiply
//! controlled gate per determinant in each direction, where the published
//! scheme uses table lookups to reach a far lower Toffoli count. The counts
//! reported in [`Prepared::counts`] are those of this construction.
//!
//! A vacuum determinant, should the expansion hold one, is written last,
//! when no branch is still waiting with a zero system register.
//!
//! Every ancilla returns to `|0⟩` exactly, and the system register holds the
//! expansion with its amplitudes, signs and global phase included.
//!
//! # Cost
//!
//! `2^k − 1` rotations and `2^k − 2` CX gates for the index state, and for
//! each determinant two multiply controlled `X` gates — on `k` and on `d`
//! controls, `d` the number of discriminating qubits, each `2c − 3` Toffolis
//! by the clean ladder of `qemicore_qir::multi_control` — plus one CX for
//! every occupied spin orbital and every set bit of the index. That is
//! `O(L (log L + d))` Toffolis with `log₂(L+1) ≤ d ≤ L`, and
//! `k + 1 + max(k, d) − 2` ancillas.

use std::ops::Range;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_qir::multi_control::{self, Kind};
use qemicore_qir::program::admit;
use qemicore_qir::state_prep::{self, Prepare};

use crate::expansion::Expansion;
use crate::gates::GateCounts;
use crate::system::invalid;

/// Most determinants an expansion may have.
pub const MAX_DETERMINANTS: usize = 1 << 12;

/// How far the squared norm of the expansion may sit from one. The index
/// state is prepared by `qemicore_qir::state_prep`, which refuses anything
/// looser and rescales nothing.
pub const NORM_TOLERANCE: f64 = state_prep::NORM_TOLERANCE;

/// Where the registers of a preparation sit in its circuit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Registers {
    /// The `2n` system qubits; qubit `j` is spin orbital `j`.
    pub system: Range<usize>,
    /// The index register, returned to `|0⟩`. Empty for one determinant.
    pub index: Range<usize>,
    /// The flag qubit, returned to `|0⟩`; `None` for one determinant.
    pub flag: Option<usize>,
    /// Clean scratch qubits of the multiply controlled gates, returned to
    /// `|0⟩`.
    pub scratch: Range<usize>,
}

/// A preparation circuit and what it is made of.
#[derive(Debug, Clone, PartialEq)]
pub struct Prepared {
    /// The circuit, to be run from `|0…0⟩`.
    pub circuit: Circuit,
    /// The registers of the circuit.
    pub registers: Registers,
    /// Gate counts of the circuit as emitted.
    pub counts: GateCounts,
    /// The determinant carried by each index value, in the order written.
    pub order: Vec<u64>,
    /// The system qubits that identify a determinant among the others.
    pub discriminating_qubits: Vec<usize>,
}

/// A small set of qubits on which `strings` are pairwise different.
///
/// Greedy: each step takes the qubit that splits the most groups of strings
/// not yet told apart, the lowest such qubit on a tie.
fn discriminating(strings: &[u64], qubits: usize) -> Vec<usize> {
    let mut groups: Vec<Vec<u64>> = vec![strings.to_vec()];
    let mut chosen = Vec::new();
    while groups.iter().any(|g| g.len() > 1) {
        let splits = |q: usize| {
            groups
                .iter()
                .filter(|g| {
                    let ones = g.iter().filter(|&&s| s >> q & 1 == 1).count();
                    ones > 0 && ones < g.len()
                })
                .count()
        };
        let Some(best) = (0..qubits)
            .filter(|q| !chosen.contains(q))
            .max_by_key(|&q| (splits(q), std::cmp::Reverse(q)))
        else {
            break;
        };
        if splits(best) == 0 {
            break;
        }
        chosen.push(best);
        groups = groups
            .into_iter()
            .flat_map(|g| {
                let (ones, zeros): (Vec<u64>, Vec<u64>) =
                    g.into_iter().partition(|&s| s >> best & 1 == 1);
                [ones, zeros]
            })
            .filter(|g| !g.is_empty())
            .collect();
    }
    chosen.sort_unstable();
    chosen
}

/// Append a multiply controlled `X` on `target`, each control acting on the
/// value its bit of `pattern` names.
fn controlled_on_pattern(
    circuit: &mut Circuit,
    controls: &[usize],
    pattern: impl Fn(usize) -> bool,
    target: usize,
    scratch: &[usize],
) -> Result<()> {
    let zeros: Vec<usize> = controls
        .iter()
        .enumerate()
        .filter(|&(position, _)| !pattern(position))
        .map(|(_, &qubit)| qubit)
        .collect();
    for &q in &zeros {
        circuit.gate(Gate::X, &[q])?;
    }
    multi_control::emit(circuit, controls, target, Kind::X, scratch)?;
    for &q in &zeros {
        circuit.gate(Gate::X, &[q])?;
    }
    Ok(())
}

fn single(expansion: &Expansion, qubits: usize) -> Result<Prepared> {
    let bits = expansion.determinants()[0];
    let mut circuit = Circuit::new(qubits, 0)?;
    for q in (0..qubits).filter(|q| bits >> q & 1 == 1) {
        circuit.gate(Gate::X, &[q])?;
    }
    if expansion.coefficients()[0] < 0.0 {
        circuit.add_global_phase(std::f64::consts::PI)?;
    }
    Ok(Prepared {
        counts: GateCounts::of(&circuit),
        circuit,
        registers: Registers {
            system: 0..qubits,
            index: qubits..qubits,
            flag: None,
            scratch: qubits..qubits,
        },
        order: vec![bits],
        discriminating_qubits: Vec::new(),
    })
}

/// The order in which the determinants take index values: descending
/// weight, the smaller determinant first on a tie, a vacuum last.
fn write_order(expansion: &Expansion) -> Vec<usize> {
    let (dets, coefficients) = (expansion.determinants(), expansion.coefficients());
    let mut order: Vec<usize> = (0..dets.len()).collect();
    order.sort_by(|&x, &y| {
        (dets[x] == 0)
            .cmp(&(dets[y] == 0))
            .then(coefficients[y].abs().total_cmp(&coefficients[x].abs()))
            .then(dets[x].cmp(&dets[y]))
    });
    order
}

/// Lower the preparation of `expansion` from `|0…0⟩`.
///
/// The expansion must be normalised to [`NORM_TOLERANCE`]; one that is not is
/// refused and never rescaled ([`Expansion::truncated`] is the explicit
/// route, and reports what it dropped). Coefficients are real; a sign is
/// prepared exactly, and for a single determinant with coefficient `−1` it is
/// the circuit's global phase.
///
/// # Errors
/// [`QError::InvalidInput`] for an expansion that is not normalised;
/// [`QError::Unsupported`] above [`MAX_DETERMINANTS`] or for a circuit past
/// the instruction ceiling of `qemicore_qir`; [`QError::MemoryExceeded`];
/// [`QError::Cancelled`].
pub fn run(ctx: &Ctx, expansion: &Expansion) -> Result<Prepared> {
    ctx.check_cancelled()?;
    let count = expansion.len();
    if count > MAX_DETERMINANTS {
        return Err(QError::Unsupported {
            what: format!("a sum of {count} Slater determinants"),
            hint: Some(format!(
                "this construction stops at {MAX_DETERMINANTS} determinants; truncate the \
                 expansion or prepare a matrix-product state"
            )),
        });
    }
    let norm = expansion.norm_squared();
    if (norm - 1.0).abs() > NORM_TOLERANCE {
        return Err(invalid(
            "sum_of_slaters.expansion",
            format!(
                "the squared norm is {norm}, further than {NORM_TOLERANCE:e} from one; \
                 Expansion::truncated normalises and reports what it dropped"
            ),
        ));
    }
    let system = 2 * expansion.orbitals();
    if count == 1 {
        return single(expansion, system);
    }
    let order = write_order(expansion);
    let dets: Vec<u64> = order.iter().map(|&i| expansion.determinants()[i]).collect();
    let index_bits = count.next_power_of_two().trailing_zeros() as usize;
    let mut amplitudes = vec![0.0; 1 << index_bits];
    for (slot, &i) in amplitudes.iter_mut().zip(&order) {
        *slot = expansion.coefficients()[i];
    }
    let mut strings = dets.clone();
    if !strings.contains(&0) {
        strings.push(0);
    }
    let discriminators = discriminating(&strings, system);
    let scratch_count = multi_control::scratch(index_bits.max(discriminators.len()));
    let per_determinant = 4 * (index_bits + discriminators.len()) + system + index_bits + 8;
    admit(
        ctx,
        (2_u64 << index_bits).saturating_add((count as u64).saturating_mul(per_determinant as u64)),
    )?;

    let index: Vec<usize> = (system..system + index_bits).collect();
    let flag = system + index_bits;
    let scratch: Vec<usize> = (flag + 1..flag + 1 + scratch_count).collect();
    let mut circuit = Circuit::new(flag + 1 + scratch_count, 0)?;
    Prepare::new(&amplitudes)?.emit(ctx, &mut circuit, &index, false)?;
    for (value, &bits) in dets.iter().enumerate() {
        ctx.check_cancelled()?;
        controlled_on_pattern(
            &mut circuit,
            &index,
            |j| value >> j & 1 == 1,
            flag,
            &scratch,
        )?;
        for q in (0..system).filter(|q| bits >> q & 1 == 1) {
            circuit.gate(Gate::Cx, &[flag, q])?;
        }
        for (j, &q) in index.iter().enumerate() {
            if value >> j & 1 == 1 {
                circuit.gate(Gate::Cx, &[flag, q])?;
            }
        }
        controlled_on_pattern(
            &mut circuit,
            &discriminators,
            |position| bits >> discriminators[position] & 1 == 1,
            flag,
            &scratch,
        )?;
    }
    Ok(Prepared {
        counts: GateCounts::of(&circuit),
        circuit,
        registers: Registers {
            system: 0..system,
            index: system..system + index_bits,
            flag: Some(flag),
            scratch: flag + 1..flag + 1 + scratch_count,
        },
        order: dets,
        discriminating_qubits: discriminators,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discriminating_qubits_tell_every_string_apart() {
        let strings = [0b0011_u64, 0b1100, 0b0110, 0b1001, 0];
        let chosen = discriminating(&strings, 4);
        let restricted: Vec<u64> = strings
            .iter()
            .map(|s| chosen.iter().fold(0, |acc, &q| acc << 1 | (s >> q & 1)))
            .collect();
        for (a, x) in restricted.iter().enumerate() {
            for y in &restricted[a + 1..] {
                assert_ne!(x, y, "{chosen:?} does not separate the strings");
            }
        }
        assert!(chosen.len() <= 4);
        // Two strings that differ in one place need one qubit.
        assert_eq!(discriminating(&[0b01, 0b00], 2), vec![0]);
    }

    #[test]
    fn a_vacuum_is_written_last_and_the_heaviest_determinant_first() {
        let e = Expansion::new(1, vec![(0b00, 0.6), (0b01, -0.8)]).unwrap();
        assert_eq!(write_order(&e), vec![1, 0]);
        let e = Expansion::new(2, vec![(0b0011, 0.6), (0b1100, -0.8)]).unwrap();
        assert_eq!(write_order(&e), vec![1, 0]);
    }

    #[test]
    fn unnormalised_and_oversized_expansions_are_refused() {
        let ctx = Ctx::new();
        let loose = Expansion::new(2, vec![(0b0011, 0.9), (0b1100, 0.5)]).unwrap();
        assert!(matches!(
            run(&ctx, &loose),
            Err(QError::InvalidInput { .. })
        ));
        let scale = (MAX_DETERMINANTS as f64 + 1.0).sqrt();
        let terms = (0..=MAX_DETERMINANTS as u64)
            .map(|b| (b, 1.0 / scale))
            .collect();
        let big = Expansion::new(7, terms).unwrap();
        assert!(matches!(run(&ctx, &big), Err(QError::Unsupported { .. })));
    }
}
