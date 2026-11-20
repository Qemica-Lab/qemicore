//! Tensors over spin orbitals, held one spin block at a time.
//!
//! The unrestricted equations are written over spin orbitals, where a
//! four-index quantity has sixteen spin blocks and ten of them vanish because
//! they do not conserve `S_z`. A [`Blocked`] tensor stores the blocks that are
//! there — each a dense [`Tensor`] over the α or β orbitals of its axes — and
//! [`contract`] evaluates a labelled spin-orbital contraction by pairing the
//! blocks whose summed indices carry the same spins. So an equation is typed
//! once, in the spin-orbital form it is published and checked in, and its spin
//! cases are generated here rather than derived by hand: the αα, ββ and αβ
//! equations cannot disagree with one another about a sign.
//!
//! # What that costs
//!
//! Every spin-conserving block is stored and multiplied, including the ones
//! related to another by antisymmetry: `t[αβ,αβ]`, `t[αβ,βα]`, `t[βα,αβ]` and
//! `t[βα,βα]` are four arrays holding one set of numbers. Against a
//! hand-derived three-block implementation that is twice the storage of every
//! mixed-spin quantity and about twice its arithmetic. The one place where it
//! would be the leading cost, the `v⁴` particle ladder, is evaluated from the
//! three canonical blocks only (see `ccsd::particle_ladder`).
//!
//! # Labels
//!
//! As in `cc::tensor`: `i j k l m n` are occupied, `a b c d e f` virtual, and
//! a contraction sums the labels its operands share.
//!
//! # Determinism
//!
//! Blocks are visited in the order of their keys, the first operand's outer,
//! and each pair is one dense contraction of `cc::tensor`, which is itself
//! independent of the thread count. Every element is therefore the same
//! sequence of additions on any number of threads.

use std::collections::BTreeMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use crate::cc::tensor::{self, Tensor};

/// Index of the α spin in every per-spin pair.
pub(super) const ALPHA: usize = 0;
/// Index of the β spin in every per-spin pair.
pub(super) const BETA: usize = 1;

/// Correlated orbital counts per spin, `[α, β]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Spaces {
    /// Correlated occupied orbitals.
    pub(super) o: [usize; 2],
    /// Virtual orbitals.
    pub(super) v: [usize; 2],
}

/// The spins of a block's axes: bit `d` is the spin of axis `d`.
pub(super) type Key = u8;

/// The key of a block whose axes carry `spins`, in order.
pub(super) fn key_of(spins: &[usize]) -> Key {
    let mut key = 0;
    for (axis, spin) in spins.iter().enumerate() {
        if *spin == BETA {
            key |= 1 << axis;
        }
    }
    key
}

/// The spin of `axis` in a block keyed `key`.
pub(super) fn spin_at(key: Key, axis: usize) -> usize {
    usize::from((key >> axis) & 1)
}

/// The six spin patterns of a four-index quantity `⟨pq‖rs⟩` (or an amplitude
/// `t_ij^ab`) that conserve `S_z`: as many β among the first two axes as
/// among the last two. Ascending by key.
pub(super) fn conserving() -> Vec<Key> {
    (0..16)
        .filter(|&key| spin_at(key, 0) + spin_at(key, 1) == spin_at(key, 2) + spin_at(key, 3))
        .collect()
}

/// `[i, j, a, b]` with all four axes α.
pub(super) const AAAA: Key = 0b0000;
/// `[i, j, a, b]` with all four axes β.
pub(super) const BBBB: Key = 0b1111;
/// `[i, j, a, b]` with `i`, `a` α and `j`, `b` β: the canonical mixed block.
pub(super) const ABAB: Key = 0b1010;
/// `[p, q]` with both axes α.
pub(super) const AA: Key = 0b00;
/// `[p, q]` with both axes β.
pub(super) const BB: Key = 0b11;

fn bug(message: String) -> QError {
    QError::Internal {
        location: "corr/cc/unrestricted/blocks".into(),
        message,
    }
}

/// A tensor over spin orbitals as its non-vanishing spin blocks.
///
/// A block that is absent is zero. A block with no elements — a spin with no
/// correlated occupied orbital, say — is never stored, so nothing downstream
/// meets an empty array.
#[derive(Debug, Clone, Default)]
pub(super) struct Blocked {
    blocks: BTreeMap<Key, Tensor>,
}

impl Blocked {
    /// The zero tensor.
    pub(super) fn new() -> Self {
        Self::default()
    }

    /// Store `tensor` as the block `key`, unless it has no elements.
    pub(super) fn insert(&mut self, key: Key, tensor: Tensor) {
        if !tensor.data().is_empty() {
            self.blocks.insert(key, tensor);
        }
    }

    /// The block `key`, or `None` where the tensor vanishes.
    pub(super) fn get(&self, key: Key) -> Option<&Tensor> {
        self.blocks.get(&key)
    }

    /// The stored blocks, ascending by key.
    pub(super) fn iter(&self) -> impl Iterator<Item = (Key, &Tensor)> {
        self.blocks.iter().map(|(key, tensor)| (*key, tensor))
    }

    /// `self[key] += factor · tensor`.
    fn accumulate(&mut self, key: Key, factor: f64, tensor: &Tensor) -> Result<()> {
        if tensor.data().is_empty() {
            return Ok(());
        }
        if let Some(held) = self.blocks.get_mut(&key) {
            return held.add(factor, tensor);
        }
        let mut fresh = tensor.clone();
        if factor.to_bits() != 1.0_f64.to_bits() {
            for x in fresh.data_mut() {
                *x *= factor;
            }
        }
        self.blocks.insert(key, fresh);
        Ok(())
    }

    /// `self += factor · other`, block by block.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if two blocks of one key differ in shape.
    pub(super) fn add(&mut self, factor: f64, other: &Self) -> Result<()> {
        for (key, tensor) in other.iter() {
            self.accumulate(key, factor, tensor)?;
        }
        Ok(())
    }

    /// `factor · self`.
    pub(super) fn scaled(&self, factor: f64) -> Self {
        let mut out = self.clone();
        for tensor in out.blocks.values_mut() {
            for x in tensor.data_mut() {
                *x *= factor;
            }
        }
        out
    }

    /// The same tensor with its axes reordered, as `Tensor::permuted`: `from`
    /// names the axes as stored and `to` the order wanted. The spins travel
    /// with their axes.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if the labels are not a permutation of
    /// one another.
    pub(super) fn permuted(&self, from: &str, to: &str) -> Result<Self> {
        let (source, target) = (from.as_bytes(), to.as_bytes());
        let mut axes = Vec::with_capacity(target.len());
        for label in target {
            let Some(axis) = source.iter().position(|l| l == label) else {
                return Err(bug(format!("labels {from:?} -> {to:?}")));
            };
            axes.push(axis);
        }
        let mut out = Self::new();
        for (key, tensor) in self.iter() {
            let spins: Vec<usize> = axes.iter().map(|&axis| spin_at(key, axis)).collect();
            out.blocks
                .insert(key_of(&spins), tensor.permuted(from, to)?);
        }
        Ok(out)
    }

    /// `x − x` with the axes named `first` and `second` exchanged: the
    /// antisymmetriser `P(pq) x = x − x[p ↔ q]` for the layout `labels`.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if a label is missing.
    pub(super) fn antisymmetrised(&self, labels: &str, first: char, second: char) -> Result<Self> {
        let swapped: String = labels
            .chars()
            .map(|label| {
                if label == first {
                    second
                } else if label == second {
                    first
                } else {
                    label
                }
            })
            .collect();
        let mut out = self.clone();
        out.add(-1.0, &self.permuted(&swapped, labels)?)?;
        Ok(out)
    }
}

/// `out[labels_out] = Σ a[labels_a] · b[labels_b]` over spin orbitals: the
/// contraction of `cc::tensor::contract` for every pair of blocks whose
/// summed labels carry the same spins, accumulated into the block the free
/// labels' spins name.
///
/// # Errors
/// Returns [`QError::Internal`] for labels that do not describe a
/// contraction, and [`QError::Cancelled`] on cancellation.
pub(super) fn contract(
    ctx: &Ctx,
    a: &Blocked,
    labels_a: &str,
    b: &Blocked,
    labels_b: &str,
    labels_out: &str,
) -> Result<Blocked> {
    let (la, lb, lo) = (
        labels_a.as_bytes(),
        labels_b.as_bytes(),
        labels_out.as_bytes(),
    );
    // Where each summed label sits in the two operands.
    let shared: Vec<(usize, usize)> = la
        .iter()
        .enumerate()
        .filter_map(|(in_a, label)| lb.iter().position(|l| l == label).map(|in_b| (in_a, in_b)))
        .collect();
    // Which operand, and which of its axes, each output label comes from.
    let mut sources = Vec::with_capacity(lo.len());
    for label in lo {
        let source = match (
            la.iter().position(|l| l == label),
            lb.iter().position(|l| l == label),
        ) {
            (Some(axis), None) => (true, axis),
            (None, Some(axis)) => (false, axis),
            _ => {
                return Err(bug(format!(
                    "contraction {labels_a},{labels_b}->{labels_out}"
                )));
            }
        };
        sources.push(source);
    }

    let mut out = Blocked::new();
    for (key_a, block_a) in a.iter() {
        for (key_b, block_b) in b.iter() {
            if shared
                .iter()
                .any(|&(in_a, in_b)| spin_at(key_a, in_a) != spin_at(key_b, in_b))
            {
                continue;
            }
            let spins: Vec<usize> = sources
                .iter()
                .map(|&(first, axis)| spin_at(if first { key_a } else { key_b }, axis))
                .collect();
            let product = tensor::contract(ctx, block_a, labels_a, block_b, labels_b, labels_out)?;
            out.accumulate(key_of(&spins), 1.0, &product)?;
        }
    }
    Ok(out)
}

/// An antisymmetric doubles quantity `x_ij^ab`, layout `[i, j, a, b]`, in all
/// six spin blocks from its three canonical ones: αα and ββ as they are, and
/// the mixed block `[i_α, j_β, a_α, b_β]` with its three images
///
/// ```text
/// x[j_β, i_α, a_α, b_β] = −x[i_α, j_β, a_α, b_β]
/// x[i_α, j_β, b_β, a_α] = −x[i_α, j_β, a_α, b_β]
/// x[j_β, i_α, b_β, a_α] = +x[i_α, j_β, a_α, b_β]
/// ```
///
/// # Errors
/// Returns [`QError::Internal`] if a block is not four-index.
pub(super) fn completed(
    alpha_alpha: &Tensor,
    beta_beta: &Tensor,
    alpha_beta: &Tensor,
) -> Result<Blocked> {
    let mut out = Blocked::new();
    out.insert(AAAA, alpha_alpha.clone());
    out.insert(BBBB, beta_beta.clone());
    if alpha_beta.data().is_empty() {
        return Ok(out);
    }
    out.insert(ABAB, alpha_beta.clone());
    let negated = |tensor: Tensor| -> Tensor {
        let mut tensor = tensor;
        for x in tensor.data_mut() {
            *x = -*x;
        }
        tensor
    };
    out.insert(
        key_of(&[BETA, ALPHA, ALPHA, BETA]),
        negated(alpha_beta.permuted("jiab", "ijab")?),
    );
    out.insert(
        key_of(&[ALPHA, BETA, BETA, ALPHA]),
        negated(alpha_beta.permuted("ijba", "ijab")?),
    );
    out.insert(
        key_of(&[BETA, ALPHA, BETA, ALPHA]),
        alpha_beta.permuted("jiba", "ijab")?,
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPACES: Spaces = Spaces {
        o: [3, 2],
        v: [2, 4],
    };

    fn extent(label: u8, spin: usize) -> usize {
        if (b'i'..=b'n').contains(&label) {
            SPACES.o[spin]
        } else {
            SPACES.v[spin]
        }
    }

    /// Every spin-conserving block of the layout `labels`, filled with
    /// distinct numbers.
    fn filled(labels: &str, seed: f64) -> Blocked {
        let labels = labels.as_bytes();
        let keys: Vec<Key> = if labels.len() == 2 {
            vec![AA, BB]
        } else {
            conserving()
        };
        let mut out = Blocked::new();
        for key in keys {
            let dims: Vec<usize> = labels
                .iter()
                .enumerate()
                .map(|(axis, label)| extent(*label, spin_at(key, axis)))
                .collect();
            let mut tensor = Tensor::zeros(&dims);
            for (n, x) in tensor.data_mut().iter_mut().enumerate() {
                *x = (seed + f64::from(key) + 0.37 * n as f64).sin();
            }
            out.insert(key, tensor);
        }
        out
    }

    /// The tensor over all spin orbitals of each axis, α first then β, with
    /// zeros where no block is stored.
    fn dense(blocked: &Blocked, labels: &str) -> Tensor {
        let labels = labels.as_bytes();
        let rank = labels.len();
        let full: Vec<usize> = labels
            .iter()
            .map(|label| extent(*label, ALPHA) + extent(*label, BETA))
            .collect();
        let mut out = Tensor::zeros(&full);
        for (key, tensor) in blocked.iter() {
            let dims: Vec<usize> = (0..rank)
                .map(|axis| extent(labels[axis], spin_at(key, axis)))
                .collect();
            let offsets: Vec<usize> = (0..rank)
                .map(|axis| {
                    if spin_at(key, axis) == BETA {
                        extent(labels[axis], ALPHA)
                    } else {
                        0
                    }
                })
                .collect();
            for (flat, value) in tensor.data().iter().enumerate() {
                let mut remaining = flat;
                let mut target = 0;
                let mut stride = 1;
                for axis in (0..rank).rev() {
                    let index = remaining % dims[axis];
                    remaining /= dims[axis];
                    target += (index + offsets[axis]) * stride;
                    stride *= full[axis];
                }
                out.data_mut()[target] = *value;
            }
        }
        out
    }

    /// The blocked contraction against the dense one over all spin orbitals,
    /// for contractions of every shape the amplitude equations use.
    #[test]
    fn a_blocked_contraction_is_the_spin_orbital_one() {
        let ctx = Ctx::new();
        for (la, lb, out) in [
            ("mnef", "ijef", "mnij"),
            ("mnef", "nf", "me"),
            ("imae", "mbej", "ijab"),
            ("ijae", "be", "ijab"),
            ("imef", "maef", "ia"),
            ("mnae", "mnie", "ia"),
            ("ia", "jb", "ijab"),
            ("mb", "maij", "ijab"),
            ("mafe", "mf", "ae"),
            ("mnef", "jnfb", "mbej"),
            ("ie", "jeab", "ijab"),
        ] {
            let a = filled(la, 0.3);
            let b = filled(lb, 1.7);
            let got = contract(&ctx, &a, la, &b, lb, out).expect("blocked");
            let want =
                tensor::contract(&ctx, &dense(&a, la), la, &dense(&b, lb), lb, out).expect("dense");
            let got = dense(&got, out);
            assert!(want.max_abs() > 1e-3, "{la},{lb}->{out}: a trivial case");
            for (x, y) in got.data().iter().zip(want.data()) {
                assert!((x - y).abs() < 1e-13, "{la},{lb}->{out}: {x} vs {y}");
            }
        }
    }

    #[test]
    fn a_permutation_carries_the_spins_with_the_axes() {
        let t = filled("ijab", 0.9);
        let p = t.permuted("ijab", "jiba").expect("permutation");
        let want = dense(&t, "ijab").permuted("ijab", "jiba").expect("dense");
        assert_eq!(dense(&p, "jiba").data(), want.data());
        assert_eq!(
            t.permuted("ijab", "ijax")
                .expect_err("no such label")
                .code(),
            "INTERNAL"
        );

        // P(ij) x = x − x[i ↔ j], against the same thing done densely.
        let anti = t
            .antisymmetrised("ijab", 'i', 'j')
            .expect("antisymmetriser");
        let mut want = dense(&t, "ijab");
        let swapped = want.permuted("jiab", "ijab").expect("dense");
        want.add(-1.0, &swapped).expect("same shape");
        for (x, y) in dense(&anti, "ijab").data().iter().zip(want.data()) {
            assert!((x - y).abs() < 1e-15);
        }
    }

    /// The six blocks built from three are antisymmetric in each index pair
    /// as a spin-orbital tensor.
    #[test]
    fn the_completed_doubles_are_antisymmetric_over_spin_orbitals() {
        let source = filled("ijab", 0.4);
        // Same-spin blocks antisymmetrised by hand so the input is a valid
        // amplitude; the mixed block is free.
        let same = |key: Key| -> Tensor {
            let block = source.get(key).expect("block");
            let mut out = block.clone();
            out.add(-1.0, &block.permuted("jiab", "ijab").expect("p"))
                .expect("add");
            let half = out.clone();
            out.add(-1.0, &half.permuted("ijba", "ijab").expect("p"))
                .expect("add");
            out
        };
        let full = completed(&same(AAAA), &same(BBBB), source.get(ABAB).expect("mixed"))
            .expect("completed");
        assert_eq!(full.iter().count(), 6);
        let whole = dense(&full, "ijab");
        for (from, name) in [("jiab", "occupied"), ("ijba", "virtual")] {
            let swapped = whole.permuted(from, "ijab").expect("dense");
            for (x, y) in whole.data().iter().zip(swapped.data()) {
                assert!((x + y).abs() < 1e-15, "{name} pair");
            }
        }
        assert!(whole.max_abs() > 0.1);
    }

    #[test]
    fn sums_and_scalings_act_block_by_block() {
        let a = filled("ia", 0.2);
        let b = filled("ia", 1.1);
        let mut sum = a.clone();
        sum.add(-2.0, &b).expect("add");
        let mut want = dense(&a, "ia");
        want.add(-2.0, &dense(&b, "ia")).expect("add");
        assert_eq!(dense(&sum, "ia").data(), want.data());
        assert_eq!(
            dense(&a.scaled(0.5), "ia").data()[0].to_bits(),
            (0.5 * dense(&a, "ia").data()[0]).to_bits()
        );

        // Adding into an empty tensor creates the blocks, scaled.
        let mut empty = Blocked::new();
        empty.add(3.0, &a).expect("add");
        assert_eq!(
            dense(&empty, "ia").data()[1].to_bits(),
            (3.0 * dense(&a, "ia").data()[1]).to_bits()
        );
        // An empty block is not stored.
        empty.insert(0b01, Tensor::zeros(&[0, 4]));
        assert!(empty.get(0b01).is_none());
    }

    #[test]
    fn keys_name_the_spin_of_each_axis() {
        assert_eq!(key_of(&[ALPHA, BETA, ALPHA, BETA]), ABAB);
        assert_eq!(key_of(&[BETA; 4]), BBBB);
        assert_eq!((spin_at(ABAB, 0), spin_at(ABAB, 1)), (ALPHA, BETA));
        assert_eq!(
            conserving(),
            vec![0b0000, 0b0101, 0b0110, 0b1001, 0b1010, 0b1111]
        );
    }
}
