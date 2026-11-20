//! The direct build taken apart into its tasks, for a caller that runs them
//! somewhere else and folds them itself.
//!
//! [`Direct::coulomb_exchange`] owns its whole build: the task list, the
//! digestion of each task into accumulators of its own, and the fold of those
//! accumulators in task order (module docs of [`crate::direct`]). A build
//! spread over several processes needs the same three pieces with the middle
//! one run elsewhere, and this module hands them out:
//!
//! - [`Direct::task_count`] — the length of the task list, which the basis
//!   alone fixes;
//! - [`Direct::task_partials`] — the accumulators of a contiguous run of that
//!   list, each task's exactly as the in-process build computes it;
//! - [`Partial`] — one task's accumulators, or a fold of several, with the
//!   fold itself ([`Partial::add`]) being the in-process build's.
//!
//! A caller that folds every task's [`Partial`] into [`Partial::zeros`] in
//! task order gets the in-process build's matrices **bit for bit**: the same
//! accumulators, added in the same order by the same loop. A caller that
//! first folds runs of tasks (tiles) and then folds the tiles in order gets
//! matrices that depend on the tile length — a different association of the
//! same additions — but on nothing else, which is the distributed contract.
//!
//! # What is not here
//!
//! The density-weighted screening with a recorded bound
//! ([`Direct::with_density_screening`]) keeps a ledger across builds that a
//! split build would have to merge; a handle with it selected is refused by
//! name. Range-separated handles never reach this module: they are built
//! inside the crate and not handed out.

use std::ops::Range;

use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

use super::{Direct, Want, density_bound, fold, from_row_major, row_major};

/// Which matrices a pass accumulates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Parts {
    /// Accumulate the Coulomb matrix `J`.
    pub coulomb: bool,
    /// Accumulate the exchange matrix `K`.
    pub exchange: bool,
}

impl Parts {
    /// Both `J` and `K`.
    pub const BOTH: Self = Self {
        coulomb: true,
        exchange: true,
    };

    fn want(self) -> Want {
        Want {
            coulomb: self.coulomb,
            exchange: self.exchange,
        }
    }

    /// Whether slot `slot` of a partial (`2d` for `J`, `2d + 1` for `K`) is
    /// accumulated.
    fn holds(self, slot: usize) -> bool {
        if slot.is_multiple_of(2) {
            self.coulomb
        } else {
            self.exchange
        }
    }
}

/// The accumulators of one task, or the fold of several, in row-major order:
/// `J` and `K` of density `d` at slots `2d` and `2d + 1`, a slot that is not
/// accumulated empty.
#[derive(Debug, Clone, PartialEq)]
pub struct Partial {
    nbf: usize,
    parts: Parts,
    slots: Vec<Vec<f64>>,
}

impl Partial {
    /// The fold's starting point: every accumulated slot `+0.0`.
    #[must_use]
    pub fn zeros(nbf: usize, densities: usize, parts: Parts) -> Self {
        let slots = (0..2 * densities)
            .map(|slot| {
                if parts.holds(slot) {
                    vec![0.0; nbf * nbf]
                } else {
                    Vec::new()
                }
            })
            .collect();
        Self { nbf, parts, slots }
    }

    /// A partial from its slot values concatenated in slot order, as
    /// [`Self::values`] writes them.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the length is not the accumulated slots'.
    pub fn from_values(nbf: usize, densities: usize, parts: Parts, values: &[f64]) -> Result<Self> {
        let square = nbf * nbf;
        let held = (0..2 * densities).filter(|&s| parts.holds(s)).count();
        if values.len() != held * square {
            return Err(QError::InvalidInput {
                field: "direct.partial".into(),
                message: format!(
                    "{} values for {held} accumulated {nbf}×{nbf} slots",
                    values.len()
                ),
            });
        }
        let mut at = 0;
        let slots = (0..2 * densities)
            .map(|slot| {
                if parts.holds(slot) {
                    at += square;
                    values[at - square..at].to_vec()
                } else {
                    Vec::new()
                }
            })
            .collect();
        Ok(Self { nbf, parts, slots })
    }

    /// Every accumulated value, slot by slot in slot order, row-major within
    /// a slot.
    pub fn values(&self) -> impl Iterator<Item = f64> + '_ {
        self.slots.iter().flatten().copied()
    }

    /// Number of densities.
    #[must_use]
    pub fn densities(&self) -> usize {
        self.slots.len() / 2
    }

    /// Which matrices are accumulated.
    #[must_use]
    pub fn parts(&self) -> Parts {
        self.parts
    }

    /// Add `other` into `self` by the in-process build's fold.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the two describe different passes.
    pub fn add(&mut self, other: &Self) -> Result<()> {
        if self.nbf != other.nbf
            || self.parts != other.parts
            || self.slots.len() != other.slots.len()
        {
            return Err(QError::InvalidInput {
                field: "direct.partial".into(),
                message: "the partials belong to different passes".into(),
            });
        }
        fold(&mut self.slots, &other.slots, self.parts.want());
        Ok(())
    }

    /// `(J, K)` per density, as [`Direct::coulomb_exchange`] returns them; a
    /// matrix that was not accumulated is zero.
    #[must_use]
    pub fn into_matrices(self) -> Vec<(Matrix<f64>, Matrix<f64>)> {
        let n = self.nbf;
        let zero = vec![0.0; n * n];
        let matrix = |slot: &Vec<f64>| {
            if slot.is_empty() {
                from_row_major(&zero, n)
            } else {
                from_row_major(slot, n)
            }
        };
        self.slots
            .chunks(2)
            .map(|jk| (matrix(&jk[0]), matrix(&jk[1])))
            .collect()
    }
}

/// The symmetry a builder requires of its density, checked as the in-process
/// builders check it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Symmetry {
    /// Symmetric, as `J`, `K` and `G` of an SCF density.
    Symmetric,
    /// Antisymmetric, as the exchange of a complex-instability direction.
    Antisymmetric,
    /// No requirement: the general exchange.
    General,
}

impl Symmetry {
    /// Refuse a density without this symmetry.
    ///
    /// # Errors
    /// [`QError::Numeric`], the in-process builders' refusal, naming
    /// `operation`.
    pub fn require(self, density: &Matrix<f64>, operation: &str) -> Result<()> {
        match self {
            Self::Symmetric => crate::two_electron::require_symmetric(density, operation),
            Self::Antisymmetric => crate::two_electron::require_antisymmetric(density, operation),
            Self::General => Ok(()),
        }
    }
}

impl Direct {
    /// Length of the task list: one task per canonical shell pair.
    #[must_use]
    pub fn task_count(&self) -> usize {
        let ns = self.basis.shells.len();
        ns * (ns + 1) / 2
    }

    /// A digest of everything a task's partial depends on besides the
    /// density: the threshold, the function count, the task order and every
    /// Schwarz factor, by bits (FNV-1a).
    ///
    /// Two handles that agree here digest a task to the same bits when they
    /// run the same integral kernel; two that disagree are not the same build.
    /// The integral kernel itself is not in the digest — its bits are only
    /// reached through the bounds, which it computed.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        const PRIME: u64 = 0x0100_0000_01b3;
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |word: u64| {
            for byte in word.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(PRIME);
            }
        };
        eat(self.threshold.to_bits());
        eat(self.nbf as u64);
        for (i, j) in self.bra_tasks() {
            eat(i as u64);
            eat(j as u64);
        }
        for bound in &self.bounds {
            eat(bound.to_bits());
        }
        hash
    }

    /// The accumulators of tasks `tasks` of the fold order, one per task,
    /// `None` for a task whose bra pair keeps no quartet. Each is the
    /// in-process build's accumulator for that task, bit for bit, whatever
    /// the range and the thread count.
    ///
    /// The density factor of the screening is the largest element of
    /// `densities`, as in the in-process build: a caller that splits one
    /// build must hand every range the whole densities.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for a handle with density-weighted screening
    /// selected; [`QError::InvalidInput`] for a range past the task list;
    /// [`QError::Numeric`] for a density of the wrong shape; memory admission
    /// for the range's accumulators and cancellation.
    pub fn task_partials(
        &self,
        ctx: &Ctx,
        densities: &[&Matrix<f64>],
        parts: Parts,
        tasks: Range<usize>,
    ) -> Result<Vec<Option<Partial>>> {
        if self.weighted.is_some() {
            return Err(QError::Unsupported {
                what: "a task-partitioned build on a handle with density-weighted screening".into(),
                hint: Some(
                    "the recorded screening keeps a ledger of what every build neglected; a \
                     split build would have to merge it. Use the default Schwarz screening"
                        .into(),
                ),
            });
        }
        let count = self.task_count();
        if tasks.start > tasks.end || tasks.end > count {
            return Err(QError::InvalidInput {
                field: "direct.tasks".into(),
                message: format!(
                    "task range {}..{} is outside the {count} tasks of this basis",
                    tasks.start, tasks.end
                ),
            });
        }
        self.check_shapes(densities)?;
        ctx.check_cancelled()?;
        let n = self.nbf;
        let flat: Vec<Vec<f64>> = densities.iter().map(|&d| row_major(d)).collect();
        let dmax = density_bound(&flat);
        let held = (0..2 * densities.len()).filter(|&s| parts.holds(s)).count();
        let bytes = (tasks.len() * held * n * n * size_of::<f64>()) as u64;
        if bytes >= MemoryBudget::THRESHOLD {
            ctx.memory().check(bytes)?;
        }
        let want = parts.want();
        let threshold = self.threshold;
        let order = self.bra_tasks();
        // The run's tasks bundled by bra family pair and evaluated together
        // (`Direct::partials`): each task's accumulators are the ones it
        // would have alone, whatever else the run holds.
        Ok(self
            .partials(ctx, &order[tasks], &flat, want, dmax, threshold)?
            .into_iter()
            .map(|partial| {
                partial.map(|slots| {
                    let slots = slots
                        .into_iter()
                        .enumerate()
                        .map(|(s, v)| if parts.holds(s) { v } else { Vec::new() })
                        .collect();
                    Partial {
                        nbf: n,
                        parts,
                        slots,
                    }
                })
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Screening;
    use qemicore_basis::BasisSet;
    use qemicore_mol::{Atom, Molecule, Point};

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::angstrom(0.0, 0.757, 0.587)).expect("H"),
                Atom::new("H", Point::angstrom(0.0, -0.757, 0.587)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water")
    }

    fn density(n: usize) -> Matrix<f64> {
        let mut d = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = 0.3 / (1.0 + (i + 2 * j) as f64) - 0.01 * j as f64;
                d.set(i, j, v);
                d.set(j, i, v);
            }
        }
        d
    }

    /// Folding every task's partial in order is the in-process build, to the
    /// bit, however the list is cut into ranges.
    #[test]
    fn folding_the_tasks_in_order_is_the_in_process_build() {
        let ctx = Ctx::new();
        let basis = BasisSet::build("6-31G", &water()).expect("basis");
        let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
        let n = direct.nbf();
        let d = density(n);
        let (j, k) = direct.coulomb_exchange(&ctx, &d).expect("in process");
        let count = direct.task_count();
        for cut in [1, 4, count] {
            let mut total = Partial::zeros(n, 1, Parts::BOTH);
            let mut start = 0;
            while start < count {
                let end = (start + cut).min(count);
                for partial in direct
                    .task_partials(&ctx, &[&d], Parts::BOTH, start..end)
                    .expect("partials")
                    .iter()
                    .flatten()
                {
                    total.add(partial).expect("fold");
                }
                start = end;
            }
            let (jt, kt) = total.into_matrices().pop().expect("one density");
            for (a, b) in jt.as_slice().iter().zip(j.as_slice()) {
                assert_eq!(a.to_bits(), b.to_bits(), "J, ranges of {cut}");
            }
            for (a, b) in kt.as_slice().iter().zip(k.as_slice()) {
                assert_eq!(a.to_bits(), b.to_bits(), "K, ranges of {cut}");
            }
        }
    }

    #[test]
    fn a_partial_survives_its_value_list() {
        let ctx = Ctx::new();
        let basis = BasisSet::build("STO-3G", &water()).expect("basis");
        let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
        let n = direct.nbf();
        let d = density(n);
        let parts = Parts {
            coulomb: false,
            exchange: true,
        };
        let partial = direct
            .task_partials(&ctx, &[&d, &d], parts, 0..1)
            .expect("partials")
            .pop()
            .flatten()
            .expect("the heaviest task keeps quartets");
        let values: Vec<f64> = partial.values().collect();
        assert_eq!(values.len(), 2 * n * n);
        let back = Partial::from_values(n, 2, parts, &values).expect("back");
        assert_eq!(back, partial);
        assert!(Partial::from_values(n, 2, Parts::BOTH, &values).is_err());
    }

    #[test]
    fn a_range_past_the_list_is_refused() {
        let ctx = Ctx::new();
        let basis = BasisSet::build("STO-3G", &water()).expect("basis");
        let direct = Direct::new(&ctx, &basis, Screening::default()).expect("direct");
        let d = density(direct.nbf());
        let count = direct.task_count();
        let err = direct
            .task_partials(&ctx, &[&d], Parts::BOTH, 0..count + 1)
            .expect_err("past the end");
        assert!(matches!(err, QError::InvalidInput { .. }), "{err}");
        assert_eq!(direct.fingerprint(), direct.clone().fingerprint());
    }
}
