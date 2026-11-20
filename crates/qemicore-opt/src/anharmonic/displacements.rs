//! Which displaced geometries a force field needs, and the constants and
//! dipole derivatives assembled from whichever of them were evaluated.
//!
//! # Why the stencil is split from its evaluation
//!
//! [`super::force_field::run`] owns the whole loop: it displaces, calls the
//! closure, and differences. Two newer uses need the loop opened up:
//!
//! - **Dipoles at the same points.** The stencil already visits every
//!   geometry the dipole's second and third derivatives need; returning the
//!   SCF dipole beside the gradient turns the same evaluations into the
//!   dipole surface of [`super::dipole`], which anharmonic intensities
//!   consume ([`super::intensity`]).
//! - **Fewer points.** A mode-partitioned force field
//!   ([`super::partition`]) displaces only some modes and pairs. The workflow
//!   layer schedules electronic-structure work itself, so it needs the list
//!   of geometries before anything is computed: [`Plan`] is that list,
//!   [`geometries`] turns it into molecules, and [`assemble`] takes back what
//!   was computed.
//!
//! [`run`] does both halves for a caller with a closure.
//!
//! # The stencil
//!
//! A [`Plan`] names three kinds of displacement in dimensionless normal
//! coordinates with step `δ`, exactly those of [`super::force_field`]:
//! **singles** (mode `i` at `±δ`, `±2δ`), **pairs** (`i < j` at `(±δ, ±δ)`)
//! and **triples** (`i < j < k` at the eight corners `(±δ, ±δ, ±δ)`). With
//! every single and pair, and with the triples when asked for, the plan is
//! the full stencil and [`assemble`] returns the constants of
//! [`super::force_field::run`] bit for bit: the same formulas, routes pushed in
//! the same order, averaged by the same function.
//!
//! With fewer, a constant is assembled from whichever of its routes exist:
//!
//! - `φ_iik` and `φ_iiik` (all `k`) from the single of `i`;
//! - `φ_ijk` (all `k`) from the pair `(i, j)`;
//! - `φ_iijk` from the pair `(i, j)` **and** the single of `j`, whose
//!   first difference the formula subtracts;
//! - `φ_ijkl` (four distinct) from the triple `(i, j, k)`.
//!
//! A constant with no route is left out (zero downstream) and counted in
//! [`Assembled::undetermined_cubic`] and [`Assembled::undetermined_quartic`].
//! The harmonic check of [`super::force_field`] runs on every mode that has a
//! single.
//!
//! # The dipole
//!
//! When every point carries a dipole, the same differences of `μ` (each
//! Cartesian component a scalar property like `g_k`) give
//!
//! - `μ_i = [8(μ(δ) − μ(−δ)) − (μ(2δ) − μ(−2δ))]/12δ` from a single, or
//!   `[μ(++) − μ(+−) + μ(−+) − μ(−−)]/4δ` from a pair (`O(δ²)`) for a mode
//!   with no single;
//! - `μ_ii = [μ(δ) + μ(−δ) − 2μ₀]/δ²`, `μ_iii = [μ(2δ) − 2μ(δ) + 2μ(−δ) −
//!   μ(−2δ)]/2δ³`;
//! - `μ_ij = [μ(++) − μ(+−) − μ(−+) + μ(−−)]/4δ²`;
//! - `μ_iij = [μ(++) − μ(+−) + μ(−+) − μ(−−) − 2(μ(δ_j) − μ(−δ_j))]/2δ³`;
//! - `μ_ijk = Σ_s s_i s_j s_k μ(s)/8δ³` from a triple.
//!
//! The reference dipole itself is not part of the surface: a transition
//! moment between orthogonal states does not see it.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use rayon::prelude::*;

use super::dipole::{DipoleSurface, choose3};
use super::force_field::{
    self, ForceField, Frame, MAX_FOUR_MODE_MODES, QuarticForceField, average, four_distinct,
};
use super::{OmittedTerm, invalid, numeric};
use crate::vibrations::Vibrations;

/// The displaced geometries a force field is assembled from.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    modes: usize,
    step: f64,
    singles: Vec<usize>,
    pairs: Vec<[usize; 2]>,
    triples: Vec<[usize; 3]>,
}

/// The four multiples of `δ` of a single, in slot order.
const SINGLE: [f64; 4] = [1.0, -1.0, 2.0, -2.0];
/// The four sign pairs of a pair, in slot order.
const PAIR: [(f64, f64); 4] = [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)];
/// The eight sign corners of a triple, in slot order.
const CORNERS: [[f64; 3]; 8] = [
    [1.0, 1.0, 1.0],
    [1.0, 1.0, -1.0],
    [1.0, -1.0, 1.0],
    [1.0, -1.0, -1.0],
    [-1.0, 1.0, 1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [-1.0, -1.0, -1.0],
];

impl Plan {
    /// The full stencil of [`super::force_field::run`]: every single and pair,
    /// and every triple when `four_mode_quartic` is set and `M ≥ 4`.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn full(modes: usize, step: f64, four_mode_quartic: bool) -> Result<Self> {
        let singles: Vec<usize> = (0..modes).collect();
        let mut pairs = Vec::new();
        let mut triples = Vec::new();
        for i in 0..modes {
            for j in (i + 1)..modes {
                pairs.push([i, j]);
                if four_mode_quartic && modes >= 4 {
                    for k in (j + 1)..modes {
                        triples.push([i, j, k]);
                    }
                }
            }
        }
        Self::new(modes, step, &singles, &pairs, &triples)
    }

    /// A plan from explicit singles, pairs (`i < j`) and triples
    /// (`i < j < k`), each listed once in any order; they are stored sorted.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for a step outside
    /// [`force_field::MIN_STEP`]`..=`[`force_field::MAX_STEP`], no modes or
    /// more than [`super::MAX_MODES`], an index out of range, a pair or triple
    /// not strictly ascending, a duplicate, or triples over more than
    /// [`MAX_FOUR_MODE_MODES`] modes.
    pub fn new(
        modes: usize,
        step: f64,
        singles: &[usize],
        pairs: &[[usize; 2]],
        triples: &[[usize; 3]],
    ) -> Result<Self> {
        if modes == 0 || modes > super::MAX_MODES {
            return Err(invalid(
                "displacements.modes",
                format!("expected 1..={} modes, got {modes}", super::MAX_MODES),
            ));
        }
        if !step.is_finite() || !(force_field::MIN_STEP..=force_field::MAX_STEP).contains(&step) {
            return Err(invalid(
                "displacements.step",
                format!(
                    "expected a step in {}..={}, got {step}",
                    force_field::MIN_STEP,
                    force_field::MAX_STEP
                ),
            ));
        }
        let mut singles = singles.to_vec();
        singles.sort_unstable();
        let mut pairs = pairs.to_vec();
        pairs.sort_unstable();
        let mut triples = triples.to_vec();
        triples.sort_unstable();
        let ascending = pairs.iter().all(|[i, j]| i < j && *j < modes)
            && triples.iter().all(|[i, j, k]| i < j && j < k && *k < modes)
            && singles.iter().all(|i| *i < modes);
        let distinct = singles.windows(2).all(|w| w[0] != w[1])
            && pairs.windows(2).all(|w| w[0] != w[1])
            && triples.windows(2).all(|w| w[0] != w[1]);
        if !ascending || !distinct {
            return Err(invalid(
                "displacements.plan",
                "singles, pairs and triples must name distinct modes in range, pairs and triples \
                 strictly ascending, each listed once",
            ));
        }
        if !triples.is_empty() && modes > MAX_FOUR_MODE_MODES {
            return Err(invalid(
                "displacements.triples",
                format!("three-mode corners are accepted up to {MAX_FOUR_MODE_MODES} modes"),
            ));
        }
        Ok(Self {
            modes,
            step,
            singles,
            pairs,
            triples,
        })
    }

    /// Number of modes.
    #[must_use]
    pub fn modes(&self) -> usize {
        self.modes
    }

    /// The step, in dimensionless normal coordinates.
    #[must_use]
    pub fn step(&self) -> f64 {
        self.step
    }

    /// Displaced singles, ascending.
    #[must_use]
    pub fn singles(&self) -> &[usize] {
        &self.singles
    }

    /// Displaced pairs, lexicographic.
    #[must_use]
    pub fn pairs(&self) -> &[[usize; 2]] {
        &self.pairs
    }

    /// Displaced triples, lexicographic.
    #[must_use]
    pub fn triples(&self) -> &[[usize; 3]] {
        &self.triples
    }

    /// Every displaced geometry as `(mode, amplitude)` lists in dimensionless
    /// normal coordinates, in slot order: four per single, four per pair,
    /// eight per triple. The reference is not here.
    #[must_use]
    pub fn displacements(&self) -> Vec<Vec<(usize, f64)>> {
        let d = self.step;
        let mut tasks = Vec::with_capacity(self.evaluations() - 1);
        for i in &self.singles {
            for multiple in SINGLE {
                tasks.push(vec![(*i, multiple * d)]);
            }
        }
        for [i, j] in &self.pairs {
            for (si, sj) in PAIR {
                tasks.push(vec![(*i, si * d), (*j, sj * d)]);
            }
        }
        for [i, j, k] in &self.triples {
            for [si, sj, sk] in CORNERS {
                tasks.push(vec![(*i, si * d), (*j, sj * d), (*k, sk * d)]);
            }
        }
        tasks
    }

    /// Electronic-structure evaluations, the reference included.
    #[must_use]
    pub fn evaluations(&self) -> usize {
        1 + 4 * self.singles.len() + 4 * self.pairs.len() + 8 * self.triples.len()
    }

    fn single_slot(&self, i: usize) -> Option<usize> {
        self.singles.binary_search(&i).ok().map(|p| 4 * p)
    }

    fn pair_slot(&self, i: usize, j: usize) -> Option<usize> {
        self.pairs
            .binary_search(&[i, j])
            .ok()
            .map(|p| 4 * self.singles.len() + 4 * p)
    }

    fn triple_slot(&self, index: usize) -> usize {
        4 * self.singles.len() + 4 * self.pairs.len() + 8 * index
    }
}

/// What one electronic-structure evaluation returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    /// Energy, Hartree.
    pub energy: f64,
    /// Cartesian gradient, Hartree/bohr, one triple per atom.
    pub gradient: Vec<[f64; 3]>,
    /// Dipole moment about one fixed origin, e·bohr; `None` when not
    /// computed. Either every point of a plan carries one or none does.
    pub dipole: Option<[f64; 3]>,
}

/// A force field assembled from a plan's evaluations.
#[derive(Debug, Clone, PartialEq)]
pub struct Assembled {
    /// The constants and their finite-difference measures; for a partial plan
    /// the measures cover the routes that exist.
    pub field: ForceField,
    /// The dipole surface, when every point carried a dipole.
    pub dipole: Option<DipoleSurface>,
    /// Cubic constants (unique index multisets) with no route in the plan.
    pub undetermined_cubic: usize,
    /// Quartic constants with at most three distinct indices with no route,
    /// plus the four-distinct ones when the plan has no triples (those are
    /// also in [`QuarticForceField::omitted_four_mode_quartic`]).
    pub undetermined_quartic: usize,
    /// Largest spread between routes to one dipole derivative, e·bohr.
    pub dipole_asymmetry: f64,
}

/// The displaced molecules of `plan`, in the order of
/// [`Plan::displacements`]. The reference geometry is `mol` itself.
///
/// # Errors
/// As [`super::force_field::run`] for modes that do not belong to `mol`, and
/// [`qemicore_common::QError::InvalidInput`] for a plan of another size.
pub fn geometries(mol: &Molecule, vibrations: &Vibrations, plan: &Plan) -> Result<Vec<Molecule>> {
    let settings = force_field::Settings {
        step: plan.step,
        ..force_field::Settings::default()
    };
    let frame = Frame::new(mol, vibrations, &settings)?;
    if frame.modes() != plan.modes {
        return Err(invalid(
            "displacements.plan",
            format!(
                "a plan over {} modes for a molecule with {}",
                plan.modes,
                frame.modes()
            ),
        ));
    }
    plan.displacements()
        .iter()
        .map(|task| frame.displaced(task))
        .collect()
}

/// Assemble constants and, when present, dipole derivatives from evaluations
/// at the reference and at every geometry of `plan`.
///
/// `settings` supplies the reference-gradient and harmonic-residual
/// ceilings; its step must equal the plan's.
///
/// # Errors
/// - [`qemicore_common::QError::InvalidInput`] as
///   [`super::force_field::run`], for a point count or gradient length that
///   does not match, a step that differs from the plan's, or dipoles on some
///   points and not others.
/// - [`qemicore_common::QError::Numeric`] for a non-finite value.
#[allow(
    clippy::too_many_lines,
    reason = "validation, the harmonic check and the result's assembly follow force_field::run step for step"
)]
pub fn assemble(
    mol: &Molecule,
    vibrations: &Vibrations,
    settings: &force_field::Settings,
    plan: &Plan,
    reference: &Point,
    points: &[Point],
) -> Result<Assembled> {
    if settings.step.to_bits() != plan.step.to_bits() {
        return Err(invalid(
            "displacements.step",
            "the settings' step differs from the plan's",
        ));
    }
    let frame = Frame::new(mol, vibrations, settings)?;
    if frame.modes() != plan.modes || points.len() + 1 != plan.evaluations() {
        return Err(invalid(
            "displacements.points",
            format!(
                "expected {} evaluated points beside the reference for {} modes, got {} for {}",
                plan.evaluations() - 1,
                plan.modes,
                points.len(),
                frame.modes()
            ),
        ));
    }
    let check = |point: &Point| -> Result<()> {
        if point.gradient.len() != mol.len() {
            return Err(invalid(
                "gradient",
                format!(
                    "a point carries {} gradient triples for {} atoms",
                    point.gradient.len(),
                    mol.len()
                ),
            ));
        }
        if !point.energy.is_finite()
            || point.gradient.iter().flatten().any(|g| !g.is_finite())
            || point
                .dipole
                .is_some_and(|d| d.iter().any(|v| !v.is_finite()))
        {
            return Err(numeric(
                "anharmonic force field",
                "a point carries a non-finite energy, gradient or dipole",
            ));
        }
        Ok(())
    };
    check(reference)?;
    for point in points {
        check(point)?;
    }
    let with_dipole = points.iter().filter(|p| p.dipole.is_some()).count()
        + usize::from(reference.dipole.is_some());
    if with_dipole != 0 && with_dipole != points.len() + 1 {
        return Err(invalid(
            "displacements.dipole",
            "either every point carries a dipole or none does",
        ));
    }
    let max_cartesian = reference
        .gradient
        .iter()
        .flatten()
        .fold(0.0_f64, |largest, g| largest.max(g.abs()));
    if max_cartesian > settings.max_gradient {
        return Err(invalid(
            "force_field.geometry",
            format!(
                "the largest gradient component at the reference geometry is {max_cartesian:.3e} \
                 Ha/bohr, above the {:.1e} allowed: a force-constant expansion is defined at a \
                 stationary point; optimize first",
                settings.max_gradient
            ),
        ));
    }
    let reference_projected = frame.project(&reference.gradient);
    let projected: Vec<Vec<f64>> = points.iter().map(|p| frame.project(&p.gradient)).collect();
    let constants = Constants::new(plan, &reference_projected, &projected)?;

    let mut harmonic_residual = 0.0_f64;
    for (i, row) in &constants.harmonic {
        for (k, value) in row.iter().enumerate() {
            let expected = if *i == k { frame.wavenumbers[*i] } else { 0.0 };
            harmonic_residual = harmonic_residual.max((value - expected).abs());
        }
    }
    if harmonic_residual > settings.max_harmonic_residual {
        return Err(invalid(
            "force_field.vibrations",
            format!(
                "differencing the supplied gradient along the supplied modes gives harmonic \
                 constants {harmonic_residual:.3} cm⁻¹ away from the supplied frequencies, above \
                 the {:.3} allowed: the normal modes are not the normal modes of this surface \
                 (different method, basis or geometry?)",
                settings.max_harmonic_residual
            ),
        ));
    }

    let modes = plan.modes;
    let triples = !plan.triples.is_empty();
    // Four-distinct constants reached by no triple of the plan: all of them
    // without triples, none for the full stencil, the rest for a partial one.
    let reached_four_distinct = constants
        .quartic
        .keys()
        .filter(|[i, j, k, l]| i != j && j != k && k != l)
        .count();
    let omitted_four_mode_quartic = four_distinct(modes) - reached_four_distinct;
    let (undetermined_cubic, undetermined_quartic) =
        undetermined(modes, &constants.cubic, &constants.quartic, triples);
    let mut omitted = vec![
        OmittedTerm::BeyondQuartic,
        OmittedTerm::VibrationalAngularMomentum,
        OmittedTerm::WatsonPseudopotential,
    ];
    if omitted_four_mode_quartic > 0 {
        omitted.push(OmittedTerm::FourModeQuartic);
    }
    omitted.sort_unstable();
    let field = ForceField {
        constants: QuarticForceField::from_parts(
            frame.wavenumbers.clone(),
            constants.cubic,
            constants.quartic,
            omitted_four_mode_quartic,
        ),
        step: plan.step,
        evaluations: plan.evaluations(),
        reference_gradient: reference_projected,
        max_cartesian_gradient: max_cartesian,
        harmonic_residual,
        cubic_asymmetry: constants.cubic_asymmetry,
        quartic_asymmetry: constants.quartic_asymmetry,
        step_sensitivity: constants.step_sensitivity,
        omitted,
    };
    let (dipole, dipole_asymmetry) = if with_dipole == 0 {
        (None, 0.0)
    } else {
        let mu0 = reference.dipole.unwrap_or([0.0; 3]);
        let dipoles: Vec<[f64; 3]> = points
            .iter()
            .map(|p| p.dipole.unwrap_or([0.0; 3]))
            .collect();
        let (surface, spread) = dipole_surface(plan, mu0, &dipoles)?;
        (Some(surface), spread)
    };
    Ok(Assembled {
        field,
        dipole,
        undetermined_cubic,
        undetermined_quartic,
        dipole_asymmetry,
    })
}

/// Evaluate every geometry of `plan` with `evaluate` and [`assemble`] the
/// result.
///
/// The closure returns the energy, gradient and (optionally) dipole at a
/// geometry, rebuilding everything that depends on it; it must be `Sync`,
/// because points are evaluated on the rayon pool unless
/// [`force_field::Settings::parallel`] is off. Each point writes its own
/// slot, so the result is bitwise the same for any thread count.
///
/// # Errors
/// As [`assemble`], plus [`qemicore_common::QError::Cancelled`] and whatever
/// the closure returns; with several failing points the lowest-indexed one
/// that ran is reported.
pub fn run<F>(
    ctx: &Ctx,
    mol: &Molecule,
    vibrations: &Vibrations,
    settings: &force_field::Settings,
    plan: &Plan,
    evaluate: F,
) -> Result<Assembled>
where
    F: Fn(&Ctx, &Molecule) -> Result<Point> + Sync,
{
    ctx.check_cancelled()?;
    let geometries = geometries(mol, vibrations, plan)?;
    let stage = ctx.stage("anharmonic_displacements");
    let ctx = &*stage;
    let reference = evaluate(ctx, mol)?;
    let points = evaluate_all(ctx, &geometries, settings.parallel, &evaluate)?;
    assemble(mol, vibrations, settings, plan, &reference, &points)
}

/// Evaluate `geometries` in order, on the rayon pool when `parallel`. Each
/// point writes its own slot; after a failure the points not yet started are
/// skipped and the lowest-indexed failure among those that ran is returned.
///
/// # Errors
/// Whatever `evaluate` returns, and [`qemicore_common::QError::Cancelled`].
pub(crate) fn evaluate_all<F>(
    ctx: &Ctx,
    geometries: &[Molecule],
    parallel: bool,
    evaluate: &F,
) -> Result<Vec<Point>>
where
    F: Fn(&Ctx, &Molecule) -> Result<Point> + Sync,
{
    let failed = AtomicBool::new(false);
    let one = |geometry: &Molecule| -> Option<Result<Point>> {
        if failed.load(Ordering::Relaxed) {
            return None;
        }
        let outcome = ctx.check_cancelled().and_then(|()| evaluate(ctx, geometry));
        if outcome.is_err() {
            failed.store(true, Ordering::Relaxed);
        }
        Some(outcome)
    };
    let outcomes: Vec<Option<Result<Point>>> = if parallel {
        geometries.par_iter().map(one).collect()
    } else {
        geometries.iter().map(one).collect()
    };
    let mut points = Vec::with_capacity(outcomes.len());
    let mut skipped = false;
    for outcome in outcomes {
        match outcome {
            Some(Ok(point)) => points.push(point),
            Some(Err(error)) => return Err(error),
            None => skipped = true,
        }
    }
    ctx.check_cancelled()?;
    if skipped {
        return Err(QError::Internal {
            location: "anharmonic::displacements".into(),
            message: "a displacement was skipped without a recorded failure".into(),
        });
    }
    Ok(points)
}

/// The routes of a plan, assembled.
struct Constants {
    /// Fourth-order harmonic rows `φ_ik`, for modes with a single.
    harmonic: Vec<(usize, Vec<f64>)>,
    cubic: BTreeMap<[usize; 3], f64>,
    quartic: BTreeMap<[usize; 4], f64>,
    cubic_asymmetry: f64,
    quartic_asymmetry: f64,
    step_sensitivity: f64,
}

impl Constants {
    /// The formulas of [`super::force_field`], in its push order, on the
    /// routes the plan has.
    fn new(plan: &Plan, reference: &[f64], gradients: &[Vec<f64>]) -> Result<Self> {
        let (m, d) = (plan.modes, plan.step);
        let mut cubic: BTreeMap<[usize; 3], Vec<f64>> = BTreeMap::new();
        let mut quartic: BTreeMap<[usize; 4], Vec<f64>> = BTreeMap::new();
        let mut harmonic = Vec::with_capacity(plan.singles.len());
        let mut step_sensitivity = 0.0_f64;
        for i in &plan.singles {
            let i = *i;
            let slot = plan.single_slot(i).unwrap_or(0);
            let (plus, minus, plus2, minus2) = (
                &gradients[slot],
                &gradients[slot + 1],
                &gradients[slot + 2],
                &gradients[slot + 3],
            );
            let mut row = vec![0.0; m];
            for k in 0..m {
                row[k] = (8.0 * (plus[k] - minus[k]) - (plus2[k] - minus2[k])) / (12.0 * d);
                let near = (plus[k] + minus[k] - 2.0 * reference[k]) / (d * d);
                let far = (plus2[k] + minus2[k] - 2.0 * reference[k]) / (4.0 * d * d);
                step_sensitivity = step_sensitivity.max((far - near).abs());
                cubic.entry(sorted3([i, i, k])).or_default().push(near);
                let third =
                    (plus2[k] - 2.0 * plus[k] + 2.0 * minus[k] - minus2[k]) / (2.0 * d * d * d);
                quartic
                    .entry(sorted4([i, i, i, k]))
                    .or_default()
                    .push(third);
            }
            harmonic.push((i, row));
        }
        for [i, j] in &plan.pairs {
            let (i, j) = (*i, *j);
            let slot = plan.pair_slot(i, j).unwrap_or(0);
            let (pp, pm, mp, mm) = (
                &gradients[slot],
                &gradients[slot + 1],
                &gradients[slot + 2],
                &gradients[slot + 3],
            );
            let single_i = plan.single_slot(i);
            let single_j = plan.single_slot(j);
            for k in 0..m {
                let mixed = (pp[k] - pm[k] - mp[k] + mm[k]) / (4.0 * d * d);
                cubic.entry(sorted3([i, j, k])).or_default().push(mixed);
                if let Some(sj) = single_j {
                    let (j_plus, j_minus) = (&gradients[sj], &gradients[sj + 1]);
                    let iij = ((pp[k] - pm[k] + mp[k] - mm[k]) - 2.0 * (j_plus[k] - j_minus[k]))
                        / (2.0 * d * d * d);
                    quartic.entry(sorted4([i, i, j, k])).or_default().push(iij);
                }
                if let Some(si) = single_i {
                    let (i_plus, i_minus) = (&gradients[si], &gradients[si + 1]);
                    let jji = ((pp[k] + pm[k] - mp[k] - mm[k]) - 2.0 * (i_plus[k] - i_minus[k]))
                        / (2.0 * d * d * d);
                    quartic.entry(sorted4([j, j, i, k])).or_default().push(jji);
                }
            }
        }
        for (index, [i, j, k]) in plan.triples.iter().enumerate() {
            let first = plan.triple_slot(index);
            for l in (0..m).filter(|l| ![*i, *j, *k].contains(l)) {
                let mut sum = 0.0;
                for (corner, [si, sj, sk]) in CORNERS.iter().enumerate() {
                    sum += si * sj * sk * gradients[first + corner][l];
                }
                quartic
                    .entry(sorted4([*i, *j, *k, l]))
                    .or_default()
                    .push(sum / (8.0 * d * d * d));
            }
        }
        let (cubic, cubic_asymmetry) = average(cubic)?;
        let (quartic, quartic_asymmetry) = average(quartic)?;
        if harmonic.iter().flat_map(|(_, r)| r).any(|v| !v.is_finite())
            || !step_sensitivity.is_finite()
        {
            return Err(numeric(
                "anharmonic force field",
                "non-finite differenced harmonic constant",
            ));
        }
        Ok(Self {
            harmonic,
            cubic,
            quartic,
            cubic_asymmetry,
            quartic_asymmetry,
            step_sensitivity,
        })
    }
}

/// The dipole surface from the plan's points, and the largest route spread.
#[allow(
    clippy::too_many_lines,
    reason = "one formula per derivative kind, in the order of the module documentation"
)]
fn dipole_surface(
    plan: &Plan,
    mu0: [f64; 3],
    dipoles: &[[f64; 3]],
) -> Result<(DipoleSurface, f64)> {
    let (m, d) = (plan.modes, plan.step);
    let mut first: BTreeMap<usize, Vec<[f64; 3]>> = BTreeMap::new();
    let mut fallback: BTreeMap<usize, Vec<[f64; 3]>> = BTreeMap::new();
    let mut second: BTreeMap<[usize; 2], Vec<[f64; 3]>> = BTreeMap::new();
    let mut third: BTreeMap<[usize; 3], Vec<[f64; 3]>> = BTreeMap::new();
    let combine = |terms: &[(f64, &[f64; 3])], scale: f64| -> [f64; 3] {
        std::array::from_fn(|a| {
            let mut sum = 0.0;
            for (c, v) in terms {
                sum += c * v[a];
            }
            sum / scale
        })
    };
    for i in &plan.singles {
        let i = *i;
        let slot = plan.single_slot(i).unwrap_or(0);
        let (p, mn, p2, m2) = (
            &dipoles[slot],
            &dipoles[slot + 1],
            &dipoles[slot + 2],
            &dipoles[slot + 3],
        );
        first.entry(i).or_default().push(combine(
            &[(8.0, p), (-8.0, mn), (-1.0, p2), (1.0, m2)],
            12.0 * d,
        ));
        second
            .entry([i, i])
            .or_default()
            .push(combine(&[(1.0, p), (1.0, mn), (-2.0, &mu0)], d * d));
        third.entry([i, i, i]).or_default().push(combine(
            &[(1.0, p2), (-2.0, p), (2.0, mn), (-1.0, m2)],
            2.0 * d * d * d,
        ));
    }
    for [i, j] in &plan.pairs {
        let (i, j) = (*i, *j);
        let slot = plan.pair_slot(i, j).unwrap_or(0);
        let (pp, pm, mp, mm) = (
            &dipoles[slot],
            &dipoles[slot + 1],
            &dipoles[slot + 2],
            &dipoles[slot + 3],
        );
        second.entry([i, j]).or_default().push(combine(
            &[(1.0, pp), (-1.0, pm), (-1.0, mp), (1.0, mm)],
            4.0 * d * d,
        ));
        // Odd in j: 4δ μ_j + O(δ³); odd in i: 4δ μ_i + O(δ³).
        fallback.entry(j).or_default().push(combine(
            &[(1.0, pp), (-1.0, pm), (1.0, mp), (-1.0, mm)],
            4.0 * d,
        ));
        fallback.entry(i).or_default().push(combine(
            &[(1.0, pp), (1.0, pm), (-1.0, mp), (-1.0, mm)],
            4.0 * d,
        ));
        if let Some(sj) = plan.single_slot(j) {
            let (jp, jm) = (&dipoles[sj], &dipoles[sj + 1]);
            third.entry(sorted3([i, i, j])).or_default().push(combine(
                &[
                    (1.0, pp),
                    (-1.0, pm),
                    (1.0, mp),
                    (-1.0, mm),
                    (-2.0, jp),
                    (2.0, jm),
                ],
                2.0 * d * d * d,
            ));
        }
        if let Some(si) = plan.single_slot(i) {
            let (ip, im) = (&dipoles[si], &dipoles[si + 1]);
            third.entry(sorted3([j, j, i])).or_default().push(combine(
                &[
                    (1.0, pp),
                    (1.0, pm),
                    (-1.0, mp),
                    (-1.0, mm),
                    (-2.0, ip),
                    (2.0, im),
                ],
                2.0 * d * d * d,
            ));
        }
    }
    for (index, [i, j, k]) in plan.triples.iter().enumerate() {
        let start = plan.triple_slot(index);
        let terms: Vec<(f64, &[f64; 3])> = CORNERS
            .iter()
            .enumerate()
            .map(|(corner, [si, sj, sk])| (si * sj * sk, &dipoles[start + corner]))
            .collect();
        third
            .entry([*i, *j, *k])
            .or_default()
            .push(combine(&terms, 8.0 * d * d * d));
    }
    let mut spread = 0.0_f64;
    let mut mean = |routes: &[[f64; 3]]| -> [f64; 3] {
        std::array::from_fn(|a| {
            let (mut sum, mut low, mut high) = (0.0, f64::INFINITY, f64::NEG_INFINITY);
            for r in routes {
                sum += r[a];
                low = low.min(r[a]);
                high = high.max(r[a]);
            }
            spread = spread.max(high - low);
            sum / routes.len() as f64
        })
    };
    let mut first_out = vec![[0.0; 3]; m];
    for (mode, slot) in first_out.iter_mut().enumerate() {
        if let Some(routes) = first.get(&mode) {
            *slot = mean(routes);
        } else if let Some(routes) = fallback.get(&mode) {
            *slot = mean(routes);
        }
    }
    let second_out: BTreeMap<[usize; 2], [f64; 3]> =
        second.iter().map(|(k, r)| (*k, mean(r))).collect();
    let third_out: BTreeMap<[usize; 3], [f64; 3]> =
        third.iter().map(|(k, r)| (*k, mean(r))).collect();
    let all_finite = first_out.iter().flatten().all(|v| v.is_finite())
        && second_out.values().flatten().all(|v| v.is_finite())
        && third_out.values().flatten().all(|v| v.is_finite());
    if !all_finite {
        return Err(numeric(
            "anharmonic dipole surface",
            "non-finite differenced dipole derivative",
        ));
    }
    // Every triple of the plan determines its μ_ijk; the others are not.
    let omitted = choose3(m) - plan.triples.len();
    Ok((
        DipoleSurface::from_parts(first_out, second_out, third_out, omitted),
        spread,
    ))
}

/// Unique constants with no route: cubic multisets, and quartic multisets
/// with at most three distinct indices (plus four-distinct without triples).
fn undetermined(
    modes: usize,
    cubic: &BTreeMap<[usize; 3], f64>,
    quartic: &BTreeMap<[usize; 4], f64>,
    triples: bool,
) -> (usize, usize) {
    let mut missing_cubic = 0;
    let mut missing_quartic = 0;
    for i in 0..modes {
        for j in i..modes {
            for k in j..modes {
                if !cubic.contains_key(&[i, j, k]) {
                    missing_cubic += 1;
                }
                for l in k..modes {
                    let distinct =
                        1 + usize::from(j != i) + usize::from(k != j) + usize::from(l != k);
                    if (distinct == 4 && !triples) || !quartic.contains_key(&[i, j, k, l]) {
                        missing_quartic += 1;
                    }
                }
            }
        }
    }
    (missing_cubic, missing_quartic)
}

fn sorted3(mut key: [usize; 3]) -> [usize; 3] {
    key.sort_unstable();
    key
}

fn sorted4(mut key: [usize; 4]) -> [usize; 4] {
    key.sort_unstable();
    key
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_full_plan_numbers_its_slots_as_the_force_field_stencil_does() {
        for (modes, four) in [(3, false), (4, true), (6, false)] {
            let plan = Plan::full(modes, 0.05, four).unwrap();
            let expected = force_field::gradient_evaluations(modes).unwrap()
                + if four {
                    force_field::four_mode_evaluations(modes).unwrap()
                } else {
                    0
                };
            assert_eq!(plan.evaluations(), expected);
            assert_eq!(plan.displacements().len() + 1, expected);
        }
        let partial = Plan::new(5, 0.05, &[0, 2], &[[0, 4], [0, 1]], &[]).unwrap();
        assert_eq!(partial.pairs(), &[[0, 1], [0, 4]]);
        assert_eq!(partial.evaluations(), 1 + 8 + 8);
        assert_eq!(partial.displacements()[8], vec![(0, 0.05), (1, 0.05)]);
        assert!(Plan::new(3, 0.05, &[0, 0], &[], &[]).is_err());
        assert!(Plan::new(3, 0.05, &[], &[[1, 0]], &[]).is_err());
        assert!(Plan::new(3, 0.05, &[], &[], &[[0, 1, 3]]).is_err());
        assert!(Plan::new(3, 10.0, &[], &[], &[]).is_err());
    }
}
