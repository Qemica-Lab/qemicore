//! Mode-partitioned force fields: anharmonic constants only where the target
//! modes need them.
//!
//! # The partition
//!
//! Barone, Lazzari and Mendolicchio (2026) divide the modes of a large
//! molecule into **primary** modes (the spectroscopic targets), **auxiliary**
//! modes (the perturbers that carry their coupling network) and
//! **spectator** modes (kept harmonic). Their engine differentiates
//! analytic Hessians along primary modes and gradients along auxiliary ones.
//! This engine differences gradients only, so the same idea maps onto the
//! stencil of [`super::displacements`] as:
//!
//! - every primary mode `p`: its single (`φ_ppk`, `φ_pppk` for all `k`) and
//!   its pair with every other mode `j` (`φ_pjk` for all `k`, `φ_jjpk`) —
//!   the gradient analogue of a Hessian displaced along `p`, which delivers
//!   every cubic constant with a primary index;
//! - every auxiliary mode `a`: its single only (`φ_aak`, `φ_aaak`), the
//!   one-dimensional displacements their scheme uses for auxiliaries;
//! - spectators: nothing.
//!
//! The cost is `1 + 4(N_P + N_A) + 4·#{pairs with a primary}` gradients
//! against `2M² + 2M + 1` for the full field ([`Partition::plan`] says which
//! geometries, [`super::displacements::Plan::evaluations`] how many).
//! Constants with no route are absent and counted
//! ([`super::displacements::Assembled`]); [`fundamentals`] reports spectators
//! at their harmonic frequency, as the scheme prescribes.
//!
//! # Choosing auxiliaries
//!
//! Their screening parameter is `|α_τ| = |φ_iiτ/ω_τ|`, the size of the
//! first-order shift a primary's motion induces in mode `τ`. The primary
//! stencil already delivers `φ_ppτ` for every `τ`, so [`run`] evaluates the
//! primary plan first, ranks the other modes by `max_p |φ_ppτ|/ω_τ`, adds
//! those at or above [`Auxiliary::Automatic`]'s threshold as auxiliaries,
//! and evaluates only their singles. The paper gives no numerical
//! threshold; [`DEFAULT_AUXILIARY_THRESHOLD`] is this engine's choice, a
//! setting, and the strength of every candidate is reported so it can be
//! judged.
//!
//! # What is not here
//!
//! Their augmented (RD-aug) correction for the dominant neglected couplings,
//! and the similarity measure that promotes spectators overlapping a primary.

use std::collections::BTreeMap;

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_mol::Molecule;

use super::displacements::{self, Assembled, Plan, Point};
use super::force_field::{self, QuarticForceField};
use super::invalid;
use super::resonance::Resonances;
use crate::vibrations::Vibrations;

/// Default `max_p |φ_ppτ|/ω_τ` at which a mode becomes auxiliary.
pub const DEFAULT_AUXILIARY_THRESHOLD: f64 = 0.02;

/// A primary/auxiliary/spectator division of the modes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Partition {
    modes: usize,
    primary: Vec<usize>,
    auxiliary: Vec<usize>,
}

impl Partition {
    /// A partition over `modes` modes; every mode in neither list is a
    /// spectator.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for no primary mode, an
    /// index out of range, or a mode listed twice.
    pub fn new(modes: usize, primary: &[usize], auxiliary: &[usize]) -> Result<Self> {
        let mut seen = vec![false; modes];
        for m in primary.iter().chain(auxiliary) {
            if *m >= modes || seen[*m] {
                return Err(invalid(
                    "partition",
                    "primary and auxiliary modes must be distinct and in range",
                ));
            }
            seen[*m] = true;
        }
        if primary.is_empty() {
            return Err(invalid(
                "partition.primary",
                "expected at least one primary mode",
            ));
        }
        let mut primary = primary.to_vec();
        primary.sort_unstable();
        let mut auxiliary = auxiliary.to_vec();
        auxiliary.sort_unstable();
        Ok(Self {
            modes,
            primary,
            auxiliary,
        })
    }

    /// Primary modes, ascending.
    #[must_use]
    pub fn primary(&self) -> &[usize] {
        &self.primary
    }

    /// Auxiliary modes, ascending.
    #[must_use]
    pub fn auxiliary(&self) -> &[usize] {
        &self.auxiliary
    }

    /// Spectator modes, ascending.
    #[must_use]
    pub fn spectators(&self) -> Vec<usize> {
        (0..self.modes)
            .filter(|m| !self.primary.contains(m) && !self.auxiliary.contains(m))
            .collect()
    }

    /// The displaced geometries this partition needs: singles of primary and
    /// auxiliary modes, pairs of each primary with every other mode.
    ///
    /// # Errors
    /// As [`Plan::new`].
    pub fn plan(&self, step: f64) -> Result<Plan> {
        let mut singles: Vec<usize> = self
            .primary
            .iter()
            .chain(&self.auxiliary)
            .copied()
            .collect();
        singles.sort_unstable();
        let mut pairs = Vec::new();
        for p in &self.primary {
            for j in 0..self.modes {
                if j == *p || (self.primary.contains(&j) && j < *p) {
                    continue;
                }
                pairs.push([(*p).min(j), (*p).max(j)]);
            }
        }
        Plan::new(self.modes, step, &singles, &pairs, &[])
    }
}

/// How auxiliary modes are chosen.
#[derive(Debug, Clone, PartialEq)]
pub enum Auxiliary {
    /// These modes.
    Given(Vec<usize>),
    /// Every mode whose `max_p |φ_ppτ|/ω_τ` from the primary stencil reaches
    /// the threshold.
    Automatic(f64),
}

/// The strength `max_p |φ_ppτ|/ω_τ` of each non-primary mode, from a field
/// that contains the primaries' semi-diagonal cubic constants, strongest
/// first.
#[must_use]
pub fn coupling_strengths(field: &QuarticForceField, primary: &[usize]) -> Vec<(usize, f64)> {
    let w = field.harmonic();
    let mut out: Vec<(usize, f64)> = (0..field.modes())
        .filter(|t| !primary.contains(t))
        .map(|t| {
            let strength = primary
                .iter()
                .map(|p| field.cubic(*p, *p, t).abs() / w[t])
                .fold(0.0_f64, f64::max);
            (t, strength)
        })
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    out
}

/// A partitioned force field.
#[derive(Debug, Clone, PartialEq)]
pub struct Partitioned {
    /// The partition used.
    pub partition: Partition,
    /// The assembled field, dipoles and undetermined-constant counts.
    pub assembled: Assembled,
    /// `max_p |φ_ppτ|/ω_τ` of every non-primary mode, strongest first.
    pub strengths: Vec<(usize, f64)>,
    /// Gradient evaluations the full quartic force field would have cost.
    pub full_evaluations: usize,
}

/// GVPT2 fundamentals on a partitioned field: the level energy for primary
/// and auxiliary modes, the harmonic frequency for spectators.
///
/// Only the primary fundamentals have every constant second order needs.
/// An auxiliary mode `a` has no pair with another non-primary mode `j`, so
/// `φ_aajj` and the `φ_ajk` with `j, k` both non-primary are absent (zero)
/// in its `x_aj`: its level is a rough value for the perturber, not a
/// result of the primaries' accuracy.
#[must_use]
pub fn fundamentals(partition: &Partition, levels: &Resonances) -> Vec<f64> {
    let spectators = partition.spectators();
    (0..levels.harmonic.len())
        .map(|m| {
            if spectators.contains(&m) {
                levels.harmonic[m]
            } else {
                levels.fundamentals[m].energy
            }
        })
        .collect()
}

/// Evaluate a partitioned force field: the primary stencil first, then the
/// singles of the auxiliary modes (given, or chosen from the primary
/// stencil's constants), and assemble everything.
///
/// # Errors
/// As [`displacements::run`], and
/// [`qemicore_common::QError::InvalidInput`] for an invalid partition or a
/// non-finite or negative automatic threshold.
pub fn run<F>(
    ctx: &Ctx,
    mol: &Molecule,
    vibrations: &Vibrations,
    settings: &force_field::Settings,
    primary: &[usize],
    auxiliary: &Auxiliary,
    evaluate: F,
) -> Result<Partitioned>
where
    F: Fn(&Ctx, &Molecule) -> Result<Point> + Sync,
{
    ctx.check_cancelled()?;
    let modes = vibrations.normal_modes.len();
    let stage = ctx.stage("anharmonic_partition");
    let ctx = &*stage;
    let first = Partition::new(modes, primary, &[])?;
    let first_plan = first.plan(settings.step)?;
    let first_geometries = displacements::geometries(mol, vibrations, &first_plan)?;
    let reference = evaluate(ctx, mol)?;
    let first_points =
        displacements::evaluate_all(ctx, &first_geometries, settings.parallel, &evaluate)?;
    let stage1 = displacements::assemble(
        mol,
        vibrations,
        settings,
        &first_plan,
        &reference,
        &first_points,
    )?;
    let strengths = coupling_strengths(&stage1.field.constants, primary);
    let chosen: Vec<usize> = match auxiliary {
        Auxiliary::Given(list) => list.clone(),
        Auxiliary::Automatic(threshold) => {
            if !threshold.is_finite() || *threshold < 0.0 {
                return Err(invalid(
                    "partition.auxiliary",
                    "expected a non-negative finite threshold",
                ));
            }
            strengths
                .iter()
                .filter(|(_, s)| s >= threshold)
                .map(|(m, _)| *m)
                .collect()
        }
    };
    let partition = Partition::new(modes, primary, &chosen)?;
    let full_evaluations = force_field::gradient_evaluations(modes).unwrap_or(usize::MAX);
    if chosen.is_empty() {
        return Ok(Partitioned {
            partition,
            assembled: stage1,
            strengths,
            full_evaluations,
        });
    }
    // Stage 2: only the geometries stage 1 did not visit (the auxiliary
    // singles); the rest are reused by displacement.
    let plan = partition.plan(settings.step)?;
    let geometries = displacements::geometries(mol, vibrations, &plan)?;
    let key = |task: &[(usize, f64)]| -> Vec<(usize, u64)> {
        task.iter().map(|(m, a)| (*m, a.to_bits())).collect()
    };
    let mut known: BTreeMap<Vec<(usize, u64)>, usize> = BTreeMap::new();
    for (index, task) in first_plan.displacements().iter().enumerate() {
        known.insert(key(task), index);
    }
    let tasks = plan.displacements();
    let missing: Vec<usize> = (0..tasks.len())
        .filter(|i| !known.contains_key(&key(&tasks[*i])))
        .collect();
    let new_geometries: Vec<Molecule> = missing.iter().map(|i| geometries[*i].clone()).collect();
    let new_points =
        displacements::evaluate_all(ctx, &new_geometries, settings.parallel, &evaluate)?;
    let mut fresh: BTreeMap<usize, Point> = missing.into_iter().zip(new_points).collect();
    let mut points = Vec::with_capacity(tasks.len());
    for (index, task) in tasks.iter().enumerate() {
        if let Some(old) = known.get(&key(task)) {
            points.push(first_points[*old].clone());
        } else if let Some(point) = fresh.remove(&index) {
            points.push(point);
        }
    }
    let assembled = displacements::assemble(mol, vibrations, settings, &plan, &reference, &points)?;
    Ok(Partitioned {
        partition,
        assembled,
        strengths,
        full_evaluations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two primaries of six modes and one auxiliary: four singles' worth of
    /// geometries each for the three, and the nine pairs touching a primary.
    #[test]
    fn the_plan_holds_exactly_the_partition_s_displacements() {
        let partition = Partition::new(6, &[5, 4], &[0]).unwrap();
        assert_eq!(partition.spectators(), vec![1, 2, 3]);
        let plan = partition.plan(0.05).unwrap();
        assert_eq!(plan.singles(), &[0, 4, 5]);
        assert_eq!(plan.pairs().len(), 9);
        assert!(
            plan.pairs()
                .iter()
                .all(|[i, j]| *i == 4 || *i == 5 || *j == 4 || *j == 5)
        );
        assert_eq!(plan.evaluations(), 1 + 4 * 3 + 4 * 9);
        assert!(plan.evaluations() < force_field::gradient_evaluations(6).unwrap());
        assert!(Partition::new(6, &[], &[0]).is_err());
        assert!(Partition::new(6, &[1], &[1]).is_err());
        assert!(Partition::new(6, &[6], &[]).is_err());
    }

    #[test]
    fn coupling_strengths_rank_by_the_screening_parameter() {
        let field = QuarticForceField::new(
            &[1000.0, 2000.0, 500.0],
            &[([0, 0, 1], 100.0), ([0, 0, 2], 20.0)],
            &[],
        )
        .unwrap();
        let ranked = coupling_strengths(&field, &[0]);
        assert_eq!(ranked[0].0, 1);
        assert!((ranked[0].1 - 0.05).abs() < 1e-15);
        assert!((ranked[1].1 - 0.04).abs() < 1e-15);
    }
}
