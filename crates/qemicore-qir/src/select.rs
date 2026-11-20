//! SELECT over signed Pauli strings: `Σ_l |l⟩⟨l| ⊗ s_l P_l`.
//!
//! The selection register holds the index `l` in `m = ⌈log₂ L⌉` qubits, least
//! significant bit first, and the operator applies `s_l P_l = ±P_l` to the
//! system when it reads `l`. On an index past the last term it is the
//! identity. Each `s_l P_l` is Hermitian and squares to one, so SELECT is its
//! own inverse — the property a qubitization walk is built on.
//!
//! # The lowering: a walk over the index tree
//!
//! Unary iteration (Babbush *et al.* 2018), in its unitary form.
//! The indices are the leaves of a binary tree read from the most significant
//! selection bit down. A *flag* qubit says "the selection register is inside
//! this subtree" (and, when SELECT is controlled, "the control is on"). At a
//! node with flag `f` and selection bit `b`, one scratch qubit `a` carries the
//! flag of the child being visited:
//!
//! ```text
//! X b, CCX(f, b, a), X b     a = f ∧ ¬b      enter the left child
//! … the left subtree, under a …
//! CX(f, a)                   a = f ∧ b       cross to the right child
//! … the right subtree, under a …
//! CCX(f, b, a)               a = 0           leave
//! ```
//!
//! The crossing is one CX and not an uncompute and a compute, because
//! `f∧¬b ⊕ f = f∧b`; that is what makes the count linear in the number of
//! terms and not `L·log L`. A leaf applies its string from its flag with one
//! `CX`, `CY` or `CZ` per non-identity factor, and `Z` on the flag for a
//! negative sign. Subtrees past the last term are not visited.
//!
//! Uncontrolled, the root needs no flag: its two children are flagged by the
//! top selection bit itself and its negation. So the scratch register is
//! `m - 1` qubits, or `m` when SELECT is controlled, and the Toffoli count is
//! two per internal node that has a flag — `2(L - 2)` for a full tree of
//! `L = 2^m` terms, `2(L - 1)` controlled. [`Select::toffolis`] counts it for
//! any `L` by the same walk, without emitting a gate. The measurement-based
//! uncomputation that halves this on a fault-tolerant machine is not used:
//! the circuit here is one unitary.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{Pauli, PauliString};

use crate::circuit::{Circuit, Gate};
use crate::program::{Counts, Layout, Role, admit};

/// SELECT over a list of signed Pauli strings, as a node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Select {
    qubits: usize,
    terms: Vec<(PauliString, bool)>,
    selection: usize,
}

/// Where the lowering writes, apart from the system qubits.
struct Wires<'a> {
    selection: &'a [usize],
    scratch: &'a [usize],
}

impl Select {
    /// SELECT over `terms` on a system of `qubits`; a term is a string and
    /// whether it carries a minus sign. Term `l` answers to index `l`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for no terms, a system above 64 qubits, or a
    /// string that acts outside the system.
    pub fn new(qubits: usize, terms: Vec<(PauliString, bool)>) -> Result<Self> {
        let outside = |s: &PauliString| qubits < 64 && (s.x | s.z) >> qubits != 0;
        if terms.is_empty() || qubits > 64 || terms.iter().any(|(s, _)| outside(s)) {
            return Err(QError::InvalidInput {
                field: "select.terms".into(),
                message: format!(
                    "SELECT takes at least one term, each acting inside a system of at most \
                     64 qubits; {} terms on {qubits} qubits given",
                    terms.len()
                ),
            });
        }
        let selection = terms.len().next_power_of_two().trailing_zeros() as usize;
        Ok(Self {
            qubits,
            terms,
            selection,
        })
    }

    /// The strings and whether each is negated, in index order.
    #[must_use]
    pub fn terms(&self) -> &[(PauliString, bool)] {
        &self.terms
    }

    /// Size of the system register.
    #[must_use]
    pub const fn qubits(&self) -> usize {
        self.qubits
    }

    /// Size of the selection register, `⌈log₂ L⌉`.
    #[must_use]
    pub const fn selection(&self) -> usize {
        self.selection
    }

    /// Clean scratch qubits the tree walk takes.
    #[must_use]
    pub const fn scratch(&self, controlled: bool) -> usize {
        if controlled {
            self.selection
        } else {
            self.selection.saturating_sub(1)
        }
    }

    /// Toffoli gates the tree walk emits: two for every visited internal node
    /// that has a flag.
    #[must_use]
    pub fn toffolis(&self, controlled: bool) -> u64 {
        self.count(controlled, self.selection, 0)
    }

    fn count(&self, flagged: bool, level: usize, base: usize) -> u64 {
        if base >= self.terms.len() || level == 0 {
            return 0;
        }
        let right = base + (1usize << (level - 1));
        2 * u64::from(flagged)
            + self.count(true, level - 1, base)
            + self.count(true, level - 1, right)
    }

    fn leaf(&self, circuit: &mut Circuit, flag: Option<usize>, index: usize) -> Result<()> {
        let (string, negative) = self.terms[index];
        let Some(f) = flag else {
            // No selection register and no control: the term itself.
            for q in 0..self.qubits {
                let gate = match string.at(q) {
                    Pauli::I => continue,
                    Pauli::X => Gate::X,
                    Pauli::Y => Gate::Y,
                    Pauli::Z => Gate::Z,
                };
                circuit.gate(gate, &[q])?;
            }
            if negative {
                circuit.add_global_phase(std::f64::consts::PI)?;
            }
            return Ok(());
        };
        for q in 0..self.qubits {
            let gate = match string.at(q) {
                Pauli::I => continue,
                Pauli::X => Gate::Cx,
                Pauli::Y => Gate::Cy,
                Pauli::Z => Gate::Cz,
            };
            circuit.gate(gate, &[f, q])?;
        }
        if negative {
            circuit.gate(Gate::Z, &[f])?;
        }
        Ok(())
    }

    fn descend(
        &self,
        ctx: &Ctx,
        circuit: &mut Circuit,
        wires: &Wires<'_>,
        flag: Option<usize>,
        level: usize,
        base: usize,
    ) -> Result<()> {
        if base >= self.terms.len() {
            return Ok(());
        }
        if level == 0 {
            admit(ctx, circuit.len() as u64)?;
            return self.leaf(circuit, flag, base);
        }
        let below = level - 1;
        let bit = wires.selection[below];
        let right = base + (1usize << below);
        let has_right = right < self.terms.len();
        let Some(f) = flag else {
            circuit.gate(Gate::X, &[bit])?;
            self.descend(ctx, circuit, wires, Some(bit), below, base)?;
            circuit.gate(Gate::X, &[bit])?;
            return self.descend(ctx, circuit, wires, Some(bit), below, right);
        };
        let a = wires.scratch[below];
        circuit.gate(Gate::X, &[bit])?;
        circuit.gate(Gate::Ccx, &[f, bit, a])?;
        circuit.gate(Gate::X, &[bit])?;
        self.descend(ctx, circuit, wires, Some(a), below, base)?;
        if has_right {
            circuit.gate(Gate::Cx, &[f, a])?;
            self.descend(ctx, circuit, wires, Some(a), below, right)?;
            circuit.gate(Gate::Ccx, &[f, bit, a])?;
        } else {
            circuit.gate(Gate::X, &[bit])?;
            circuit.gate(Gate::Ccx, &[f, bit, a])?;
            circuit.gate(Gate::X, &[bit])?;
        }
        Ok(())
    }

    /// Append SELECT. The system is qubits `0..qubits` of the circuit;
    /// `selection` lists the index register least significant bit first, and
    /// `scratch` at least [`Self::scratch`] clean qubits.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the selection or scratch register is the
    /// wrong size or overlaps another; [`QError::Unsupported`],
    /// [`QError::MemoryExceeded`] or [`QError::Cancelled`] as [`admit`]
    /// refuses.
    pub fn emit(
        &self,
        ctx: &Ctx,
        circuit: &mut Circuit,
        selection: &[usize],
        control: Option<usize>,
        scratch: &[usize],
    ) -> Result<()> {
        if selection.len() != self.selection || scratch.len() < self.scratch(control.is_some()) {
            return Err(QError::InvalidInput {
                field: "select.registers".into(),
                message: format!(
                    "SELECT over {} terms takes {} selection and {} scratch qubits; {} and \
                     {} given",
                    self.terms.len(),
                    self.selection,
                    self.scratch(control.is_some()),
                    selection.len(),
                    scratch.len()
                ),
            });
        }
        let wires = Wires { selection, scratch };
        self.descend(ctx, circuit, &wires, control, self.selection, 0)
    }

    /// The registers: system, selection, the control if any, scratch.
    #[must_use]
    pub fn layout(&self, controlled: bool) -> Layout {
        Layout::new(
            self.qubits,
            self.selection,
            controlled,
            0,
            self.scratch(controlled),
        )
    }

    /// The structural counts: one SELECT and its Toffolis.
    #[must_use]
    pub fn counts(&self, controlled: bool) -> Counts {
        Counts {
            select: 1,
            toffoli: self.toffolis(controlled),
            ..Counts::default()
        }
    }

    /// Lower to a circuit on the qubits of [`Self::layout`].
    ///
    /// # Errors
    /// As [`Self::emit`].
    pub fn lower(&self, ctx: &Ctx, controlled: bool) -> Result<Circuit> {
        let layout = self.layout(controlled);
        let mut circuit = Circuit::new(layout.qubits(), 0)?;
        self.emit(
            ctx,
            &mut circuit,
            &layout.qubits_of(Role::Selection),
            layout.control(),
            &layout.qubits_of(Role::Scratch),
        )?;
        Ok(circuit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn terms(count: usize) -> Vec<(PauliString, bool)> {
        (0..count)
            .map(|l| (PauliString::single(l % 2, Pauli::X), l % 3 == 0))
            .collect()
    }

    #[test]
    fn the_toffoli_count_is_two_per_flagged_internal_node() {
        let ctx = Ctx::new();
        for (count, plain, controlled) in [
            (1, 0, 0),
            (2, 0, 2),
            (4, 4, 6),
            (8, 12, 14),
            // Five terms: the right half of the tree holds one leaf, reached
            // through two flagged nodes; the left half is a full tree of four.
            (5, 10, 12),
        ] {
            let select = Select::new(2, terms(count)).unwrap();
            assert_eq!(select.toffolis(false), plain, "{count} terms");
            assert_eq!(select.toffolis(true), controlled, "{count} terms");
            for flag in [false, true] {
                let circuit = select.lower(&ctx, flag).unwrap();
                assert_eq!(
                    circuit.count(|g| g == Gate::Ccx) as u64,
                    select.toffolis(flag)
                );
                assert_eq!(circuit.qubits(), select.layout(flag).qubits());
            }
        }
    }

    #[test]
    fn registers_have_the_stated_sizes() {
        let select = Select::new(3, terms(5)).unwrap();
        assert_eq!(select.selection(), 3);
        assert_eq!(select.scratch(false), 2);
        assert_eq!(select.scratch(true), 3);
        let one = Select::new(3, terms(1)).unwrap();
        assert_eq!(one.selection(), 0);
        assert_eq!(one.scratch(false), 0);
        assert_eq!(one.scratch(true), 0);
        assert_eq!(one.layout(true).qubits(), 4);
    }

    #[test]
    fn malformed_selects_are_refused() {
        assert!(Select::new(2, Vec::new()).is_err());
        assert!(Select::new(2, vec![(PauliString::single(2, Pauli::Z), false)]).is_err());
        assert!(Select::new(65, terms(2)).is_err());
        let select = Select::new(2, terms(4)).unwrap();
        let ctx = Ctx::new();
        let mut circuit = Circuit::new(6, 0).unwrap();
        assert!(select.emit(&ctx, &mut circuit, &[2], None, &[4]).is_err());
        assert!(
            select
                .emit(&ctx, &mut circuit, &[2, 3], Some(4), &[5])
                .is_err()
        );
        assert!(select.emit(&ctx, &mut circuit, &[2, 3], None, &[4]).is_ok());
        ctx.cancel_token().cancel();
        assert!(matches!(
            select.emit(&ctx, &mut circuit, &[2, 3], None, &[4]),
            Err(QError::Cancelled { .. })
        ));
    }
}
