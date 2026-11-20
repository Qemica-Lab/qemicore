//! The exact two-electron integrals stored once per symmetry class.
//!
//! Real `(μν|λσ)` over real orbitals is unchanged by `μ ↔ ν`, by `λ ↔ σ` and
//! by exchanging the two pairs, so of the `n⁴` elements the dense array holds
//! only about `n⁴/8` are distinct. For ethanol in cc-pVDZ (`n = 72`) that is
//! 27.6 MB against 215 MB — the difference between a single point that fits
//! beside everything else in a laptop's memory and one that does not, and,
//! because a Fock build streams the integrals once per iteration, an eighth
//! of the memory traffic of every build.
//!
//! # Layout
//!
//! A pair `(i, j)` with `i ≥ j` has the index `P(i, j) = i(i+1)/2 + j`, and
//! a canonical quartet — bra pair `I`, ket pair `J`, `I ≥ J` — is stored at
//! `I(I+1)/2 + J`. So the bra pair is the outer index, and for a fixed bra
//! pair the ket pairs `J ≤ I` are contiguous, `(k, l)` for one `k` most of
//! all: that contiguity is what the contraction kernels ([`contract`]) and the
//! MP2 transform vectorise over.
//!
//! # The bits are the dense array's
//!
//! [`crate::IntegralEngine::eri_packed`] writes, for every class, the value
//! the dense build ([`crate::IntegralEngine::eri_dense`]) leaves in all eight
//! of that class's slots. Where a shell quartet has coincident shells, two
//! elements of one computed block can be images of each other, and the dense
//! scatter writes both into the same eight slots — the later element in block
//! order wins. The packed writer walks each block in the same order and also
//! keeps the last. So [`PackedEri::full`] reproduces the dense array to the
//! bit, which is what lets every consumer that still needs `&[f64]` read the
//! unpacked view with no change in any result, and is asserted by test
//! against the dense build.

use std::ops::Deref;
use std::sync::OnceLock;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use rayon::prelude::*;

use crate::repulsion::Repulsion;

pub mod contract;

/// The index of the pair `(i, j)`, in either order: `P = i(i+1)/2 + j` for
/// `i ≥ j`.
#[must_use]
pub const fn pair_index(i: usize, j: usize) -> usize {
    if i >= j {
        i * (i + 1) / 2 + j
    } else {
        j * (j + 1) / 2 + i
    }
}

/// The storage index of `(ij|kl)`, any of its eight images.
#[must_use]
pub const fn packed_index(i: usize, j: usize, k: usize, l: usize) -> usize {
    pair_index(pair_index(i, j), pair_index(k, l))
}

/// How many distinct pairs, and how many distinct quartets, `n` functions
/// have; `None` if the count does not fit in `usize`.
#[must_use]
pub fn packed_len(n: usize) -> Option<usize> {
    let pairs = n.checked_mul(n.checked_add(1)?)? / 2;
    pairs.checked_mul(pairs.checked_add(1)?).map(|x| x / 2)
}

/// The 8-fold-symmetric two-electron integrals of `n` functions.
///
/// Holds the `packed_len(n)` canonical values (see the module documentation
/// for the layout) and, only once a consumer asks for it, the full `n⁴` array
/// unpacked from them. The unpacked view exists for the many consumers —
/// coupled cluster, CASSCF, the active-space builders — that index the dense
/// array directly; a run whose consumers all read the packed form (the SCF
/// itself, MP2) never allocates it.
#[derive(Debug)]
pub struct PackedEri {
    n: usize,
    values: Vec<f64>,
    full: OnceLock<Vec<f64>>,
}

/// A clone carries the packed values only: copying an unpacked view along
/// would copy the `8n⁴` bytes the packed form exists to avoid, and the clone
/// can unpack again, bitwise the same, if it is ever asked to.
impl Clone for PackedEri {
    fn clone(&self) -> Self {
        Self {
            n: self.n,
            values: self.values.clone(),
            full: OnceLock::new(),
        }
    }
}

impl PackedEri {
    /// Wrap `packed_len(n)` canonical values.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] when the length is not `packed_len(n)`.
    pub fn from_values(n: usize, values: Vec<f64>) -> Result<Self> {
        if packed_len(n) != Some(values.len()) {
            return Err(QError::Numeric {
                operation: "PackedEri::from_values".into(),
                message: format!(
                    "{} values cannot be the packed integrals of {n} functions",
                    values.len()
                ),
            });
        }
        Ok(Self {
            n,
            values,
            full: OnceLock::new(),
        })
    }

    /// Pack a dense `n⁴` array, keeping `(ij|kl)` at `i ≥ j`, `k ≥ l`,
    /// `P(i, j) ≥ P(k, l)` for each class.
    ///
    /// For an array with the full 8-fold symmetry, which every exact array
    /// this crate builds has to the bit, unpacking the result returns the
    /// input. This is the route for a dense array another engine produced,
    /// and for tests that compare the packed kernels with the dense ones.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] when the array does not hold `n⁴` elements.
    pub fn pack(n: usize, full: &[f64]) -> Result<Self> {
        if n.checked_pow(4) != Some(full.len()) {
            return Err(QError::Numeric {
                operation: "PackedEri::pack".into(),
                message: format!("{} elements are not n^4 for n = {n}", full.len()),
            });
        }
        let len = packed_len(n).ok_or_else(|| QError::Numeric {
            operation: "PackedEri::pack".into(),
            message: format!("the packed length overflows for n = {n}"),
        })?;
        let mut values = Vec::with_capacity(len);
        for i in 0..n {
            for j in 0..=i {
                let bra = pair_index(i, j);
                for k in 0..=i {
                    for l in 0..=k {
                        if pair_index(k, l) > bra {
                            break;
                        }
                        values.push(full[((i * n + j) * n + k) * n + l]);
                    }
                }
            }
        }
        Self::from_values(n, values)
    }

    /// The basis dimension `n`.
    #[must_use]
    pub fn n(&self) -> usize {
        self.n
    }

    /// The canonical values in storage order.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// `(ij|kl)`.
    ///
    /// # Panics
    /// If an index is not below `n`.
    #[must_use]
    pub fn get(&self, i: usize, j: usize, k: usize, l: usize) -> f64 {
        assert!(i.max(j).max(k).max(l) < self.n, "index out of range");
        self.values[packed_index(i, j, k, l)]
    }

    /// Bytes of the packed values, the figure a memory budget is charged.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        (self.values.len() * size_of::<f64>()) as u64
    }

    /// The full `n⁴` array, `(μν|λσ)` at [`crate::eri_index`], unpacked on
    /// first use and kept.
    ///
    /// Bitwise the array the dense build would have returned. Allocates
    /// `8n⁴` bytes the first time, with no budget check because there is no
    /// context to check it against: a caller that can should call
    /// [`Self::unpack`] instead, or price the array before reading this.
    #[must_use]
    pub fn full(&self) -> &[f64] {
        self.full.get_or_init(|| self.expand())
    }

    /// The full array as an owned value, reusing the unpacked view when one
    /// exists.
    #[must_use]
    pub fn into_full(self) -> Vec<f64> {
        let Self { n, values, full } = self;
        match full.into_inner() {
            Some(full) => full,
            None => Self {
                n,
                values,
                full: OnceLock::new(),
            }
            .expand(),
        }
    }

    /// The full array as a fresh allocation, checked against the job's
    /// memory budget.
    ///
    /// # Errors
    /// Returns [`QError::MemoryExceeded`] when `8n⁴` bytes do not fit, and
    /// [`QError::Numeric`] when they cannot be represented.
    pub fn unpack(&self, ctx: &Ctx) -> Result<Vec<f64>> {
        let bytes = self
            .n
            .checked_pow(4)
            .and_then(|e| e.checked_mul(size_of::<f64>()))
            .and_then(|b| u64::try_from(b).ok())
            .ok_or_else(|| QError::Numeric {
                operation: "PackedEri::unpack".into(),
                message: format!("n^4 * 8 overflows for n = {}", self.n),
            })?;
        if bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }
        ctx.check_cancelled()?;
        Ok(self.full().to_vec())
    }

    /// Unpack every slot from its class. One task per leading index, each
    /// writing its own `n³` rows and only copying, so the result is the same
    /// for any thread count.
    fn expand(&self) -> Vec<f64> {
        let n = self.n;
        let n3 = n * n * n;
        let mut full = vec![0.0; n3 * n];
        if n == 0 {
            return full;
        }
        full.par_chunks_mut(n3).enumerate().for_each(|(p, rows)| {
            for q in 0..n {
                let bra = pair_index(p, q);
                let slab = &mut rows[q * n * n..(q + 1) * n * n];
                for r in 0..n {
                    for t in 0..n {
                        let ket = pair_index(r, t);
                        slab[r * n + t] = self.values[pair_index(bra, ket)];
                    }
                }
            }
        });
        full
    }
}

/// The exact two-electron integrals a calculation keeps for later consumers,
/// in whichever storage the SCF built them.
///
/// It reads as the full `n⁴` slice through [`Deref`], so every consumer
/// written against `&[f64]` keeps working unchanged — for packed storage the
/// slice is unpacked on first read, bitwise the dense array. A consumer that
/// can use the packed form ([`Self::as_packed`]) avoids that allocation
/// altogether, which is the point of carrying the storage this far.
#[derive(Debug, Clone)]
pub enum EriArray {
    /// The full array, as an engine without packed storage returned it.
    Full(Vec<f64>),
    /// The 8-fold-packed values, unpacked only on demand.
    Packed(PackedEri),
}

impl EriArray {
    /// The packed storage, when that is what is held.
    #[must_use]
    pub fn as_packed(&self) -> Option<&PackedEri> {
        match self {
            Self::Full(_) => None,
            Self::Packed(packed) => Some(packed),
        }
    }

    /// The full array as an owned value.
    #[must_use]
    pub fn into_vec(self) -> Vec<f64> {
        match self {
            Self::Full(full) => full,
            Self::Packed(packed) => packed.into_full(),
        }
    }
}

impl Deref for EriArray {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        match self {
            Self::Full(full) => full,
            Self::Packed(packed) => packed.full(),
        }
    }
}

impl From<Vec<f64>> for EriArray {
    fn from(full: Vec<f64>) -> Self {
        Self::Full(full)
    }
}

impl From<PackedEri> for EriArray {
    fn from(packed: PackedEri) -> Self {
        Self::Packed(packed)
    }
}

impl From<EriArray> for Repulsion {
    fn from(eri: EriArray) -> Self {
        match eri {
            EriArray::Full(full) => Self::Dense(full),
            EriArray::Packed(packed) => Self::Packed(packed),
        }
    }
}

#[cfg(test)]
mod tests;
