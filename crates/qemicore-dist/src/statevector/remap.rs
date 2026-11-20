//! Qubit remapping: a sharded qubit swapped with a local one so that a run
//! of gates on it moves no amplitude.
//!
//! A swap of the sharded qubit at rank bit `k` with the local qubit `l` is
//! the SWAP gate between those two bit positions carried out as a move:
//! partner shards `r` and `r ⊕ 2^k` trade the halves whose `l` bit differs
//! from their own `k` bit (the lower partner sends its `l = 1` half, the upper
//! its `l = 0` half, each into the other's same slots). No amplitude is
//! computed, so the state after the swap is the state before with two bit
//! positions exchanged, bit for bit.
//!
//! [`Map`] records which logical qubit sits at which position and translates
//! every later step — target and controls — into positions. A translated
//! step is the same kernel on the same pair of amplitudes, stored elsewhere,
//! so the per-amplitude argument of the module docs holds unchanged. Swaps
//! are undone, in reverse order, before anything is summed.
//!
//! # The policy
//!
//! When a mixing step lands on a sharded position, look ahead `window`
//! instructions, stopping at the first measurement or reset (which undo every
//! swap): if another mixing step acts on the same logical qubit, remap
//! ([`worth`]). The local position given up is the one whose logical qubit
//! the window mixes least, the highest such position on a tie ([`choose`]).
//! A swap and its undoing move one whole register between partners; an
//! exchange moves one register each way per step, so two steps already pay
//! for it.

use qemicore_qir::circuit::Instruction;
use qemicore_sim::statevector::shard::{self, Step};

use super::{Exec, Expect, Pass};
use crate::wire::Message;

/// Where each logical qubit sits, and the swaps that put it there.
#[derive(Debug, Clone)]
pub(super) struct Map {
    /// Logical qubit → position.
    position: Vec<usize>,
    /// Position → logical qubit.
    logical: Vec<usize>,
    /// The swaps made, as `(sharded position, local position)`, oldest first.
    swaps: Vec<(usize, usize)>,
}

impl Map {
    pub(super) fn identity(qubits: usize) -> Self {
        Self {
            position: (0..qubits).collect(),
            logical: (0..qubits).collect(),
            swaps: Vec::new(),
        }
    }

    /// Whether any swap is outstanding.
    pub(super) fn is_identity(&self) -> bool {
        self.swaps.is_empty()
    }

    /// `step` in positions.
    pub(super) fn physical(&self, step: &Step) -> Step {
        let mut controls = 0usize;
        let mut rest = step.controls();
        while rest != 0 {
            let q = rest.trailing_zeros() as usize;
            controls |= 1 << self.position[q];
            rest &= rest - 1;
        }
        step.with_operands(self.position[step.target()], controls)
    }

    /// Exchange what sits at positions `a` and `b`.
    fn transpose(&mut self, a: usize, b: usize) {
        let (qa, qb) = (self.logical[a], self.logical[b]);
        self.logical.swap(a, b);
        self.position[qa] = b;
        self.position[qb] = a;
    }
}

/// The mixing steps of `instructions` on each logical qubit, up to the first
/// measurement or reset.
fn mixing(ahead: &[Instruction], qubits: usize) -> Vec<usize> {
    let mut count = vec![0usize; qubits];
    for instruction in ahead {
        match instruction {
            Instruction::Gate { gate, qubits, .. } => {
                for step in shard::lower(*gate, qubits, count.len()).unwrap_or_default() {
                    if step.mixes() {
                        count[step.target()] += 1;
                    }
                }
            }
            Instruction::Measure { .. } | Instruction::Reset { .. } => break,
        }
    }
    count
}

/// Whether another mixing step on logical qubit `qubit` follows within
/// `ahead`, before the next measurement or reset.
pub(super) fn worth(qubit: usize, ahead: &[Instruction], qubits: usize) -> bool {
    mixing(ahead, qubits)[qubit] > 0
}

/// The local position to give up: the one whose logical qubit `ahead` mixes
/// least, the highest on a tie.
pub(super) fn choose(map: &Map, local: usize, ahead: &[Instruction], qubits: usize) -> usize {
    let count = mixing(ahead, qubits);
    (0..local)
        .rev()
        .min_by_key(|&position| count[map.logical[position]])
        .unwrap_or(0)
}

impl Exec<'_> {
    /// Bring the qubit at sharded position `global` to local position
    /// `local`.
    pub(super) fn remap(&mut self, global: usize, local: usize) -> Pass<()> {
        self.flush()?;
        self.swap(global, local)?;
        self.map.swaps.push((global, local));
        self.traffic.remaps += 1;
        Ok(())
    }

    /// Undo every swap, newest first: the in-process layout again.
    pub(super) fn unmap(&mut self) -> Pass<()> {
        if self.map.is_identity() {
            return Ok(());
        }
        self.flush()?;
        while let Some((global, local)) = self.map.swaps.pop() {
            self.swap(global, local)?;
            self.traffic.unmaps += 1;
        }
        Ok(())
    }

    /// Exchange the qubits at sharded position `global` and local position
    /// `local` by trading half shards, and record it in the map.
    fn swap(&mut self, global: usize, local: usize) -> Pass<()> {
        let k = global - self.layout.local();
        let bit = 1usize << k;
        let run = self.run;
        let (global_bit, local_bit) = (k as u64, local as u64);
        let half = self.layout.shard_len() / 2;
        if self.linked {
            let ranks: Vec<usize> = (0..self.layout.shards()).collect();
            self.some(&ranks, Expect::Done, |rank| {
                (
                    Message::ShardPeerSwap {
                        run,
                        global: global_bit,
                        local: local_bit,
                        partner: (rank ^ bit) as u64,
                    },
                    Vec::new(),
                )
            })?;
            self.traffic.amplitudes_peer += (ranks.len() * half) as u64;
        } else {
            for lower in (0..self.layout.shards()).filter(|r| r & bit == 0) {
                let upper = lower | bit;
                // The lower partner's half is the one with the local bit set.
                let theirs = self.fetch(lower, 1 << local)?;
                let swap = |give_back: bool| Message::ShardSwap {
                    run,
                    global: global_bit,
                    local: local_bit,
                    give_back,
                };
                let before = self.call(upper, &swap(true), &theirs, Expect::Data)?;
                self.traffic.amplitudes_out += theirs.len() as u64 / 2;
                self.traffic.amplitudes_in += before.payload.len() as u64 / 2;
                self.call(lower, &swap(false), &before.payload, Expect::Done)?;
                self.traffic.amplitudes_out += before.payload.len() as u64 / 2;
            }
        }
        self.map.transpose(global, local);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_qir::circuit::{Circuit, Gate};

    #[test]
    fn a_map_translates_targets_and_controls_and_undoes_cleanly() {
        let mut map = Map::identity(5);
        let step = shard::lower(Gate::Cx, &[4, 1], 5).expect("cx")[0];
        assert_eq!(map.physical(&step), step);
        map.transpose(4, 0);
        let moved = map.physical(&step);
        assert_eq!((moved.target(), moved.controls()), (1, 1));
        map.transpose(4, 0);
        assert_eq!(map.position, [0, 1, 2, 3, 4]);
    }

    #[test]
    fn the_policy_remaps_a_qubit_mixed_again_before_a_measurement() {
        let mut c = Circuit::new(4, 1).expect("circuit");
        c.gate(Gate::H, &[3])
            .expect("h")
            .gate(Gate::Rz(0.2), &[0])
            .expect("rz")
            .gate(Gate::H, &[3])
            .expect("h")
            .measure(3, 0)
            .expect("m")
            .gate(Gate::H, &[2])
            .expect("h");
        let ahead = &c.instructions()[1..];
        assert!(worth(3, ahead, 4));
        assert!(!worth(2, ahead, 4), "the measurement ends the window");
        let map = Map::identity(4);
        // Qubit 0 sees only a diagonal step: no position is mixed, the
        // highest local one is given up.
        assert_eq!(choose(&map, 3, ahead, 4), 2);
    }
}
