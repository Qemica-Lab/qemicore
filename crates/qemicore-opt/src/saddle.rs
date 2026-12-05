//! Transition-state search by partitioned rational function optimization.
//!
//! # What a saddle search is, and why it is not a minimization
//!
//! A transition state is a first-order saddle: the energy is stationary, and
//! the Hessian has exactly one negative eigenvalue. Finding one means going
//! **uphill along one mode and downhill along every other**, simultaneously,
//! which is what "partitioned" means here — the RFO step is solved twice, once
//! for the followed mode with the sign that maximizes and once for the rest with
//! the sign that minimizes.
//!
//! Three things change from [`crate::rfo`], and each is a place a minimizer's
//! habits are actively wrong:
//!
//! - **The Hessian must be computed, not modelled.** A minimizer can start from
//!   the pairwise-stretch guess in [`crate::model`] because any positive-definite
//!   matrix eventually finds a minimum. A saddle search has to *identify the
//!   reaction coordinate*, and a model Hessian built from bond stretches has no
//!   negative eigenvalue and no idea which mode that is. So this begins with
//!   [`crate::hessian::build`] — `6N` gradient evaluations before the first step.
//! - **BFGS is the wrong update.** It is constructed to preserve positive
//!   definiteness, which is exactly the property a saddle's Hessian must not
//!   have. Bofill's update is used instead: a mix of symmetric-rank-one and
//!   Powell that places no definiteness constraint on the result.
//! - **A step that raises the energy is not a failure.** It is usually the
//!   point. The trust region here judges a step by how well the quadratic model
//!   predicted the change, not by its sign — a minimizer's "reject if the energy
//!   rose" would reject the correct step on almost every cycle.
//!
//! # What it does not do
//!
//! It converges to the saddle whose basin it starts in, and says nothing about
//! whether that saddle connects the two minima anyone cared about. A chain-of-
//! states method (NEB, growing string) is what produces a starting guess from a
//! reactant and a product, and an IRC is what confirms the answer connects them.
//! Neither exists here, so a structure this returns is *a* transition state and
//! not yet *the* transition state for a named reaction.

use qemicore_common::ctx::{Ctx, Detail};
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

use crate::project::RigidModes;
use crate::rfo::{
    Cycle, MAX_REJECTIONS, MIN_TRUST, Optimized, PREDICTION_FLOOR, RIGID_STIFFNESS, Settings,
    check_length, displace, dot, exhausted, flatten, measure, norm, positions, quadratic,
};

/// Fraction of an eigenvector that must lie in the rigid-body subspace for it to
/// be excluded from the search. See [`crate::vibrations`], which classifies the
/// same way and for the same reason.
const RIGID_OVERLAP: f64 = 0.5;

/// Curvature below which a mode is too flat to be followed uphill, in Hartree
/// per Bohr².
///
/// The partitioned step divides by `b_k − λ_p`, and for a mode with no curvature
/// and no gradient component both go to zero together. Rather than divide, such
/// a mode is passed over when choosing which to follow — it carries no
/// information about a reaction coordinate.
const FLAT_MODE: f64 = 1e-8;

/// Which mode to follow uphill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Follow {
    /// The mode of lowest curvature at every cycle. The default.
    ///
    /// The right choice when the starting structure is already near the saddle,
    /// which is what a transition-state guess is supposed to be: the reaction
    /// coordinate is the softest direction there, and usually the only negative
    /// one.
    ///
    /// It is the wrong choice when the guess is poor and some *other* mode is
    /// softer — the search then walks up the wrong coordinate and converges to a
    /// saddle nobody wanted. Mode following by overlap with the previously
    /// followed eigenvector is the standard remedy and is not implemented; a
    /// caller who knows the coordinate can name it with [`Follow::Mode`].
    #[default]
    Lowest,
    /// A fixed mode index, counting the non-rigid modes from lowest curvature.
    Mode(usize),
}

/// Search for a first-order saddle point.
///
/// The Hessian is computed at the starting geometry with a displacement of
/// `hessian_step` and refined by Bofill updates from there. That first Hessian
/// dominates the cost: `6N` gradient evaluations against one per cycle
/// afterwards.
///
/// # Errors
/// Propagates the closure and the Hessian construction, plus
/// [`QError::InvalidInput`] for settings or a mode index that cannot describe a
/// search, [`QError::Numeric`] if no mode is available to follow, and
/// [`QError::Cancelled`].
pub fn run<F>(
    ctx: &Ctx,
    start: &Molecule,
    settings: Settings,
    hessian_step: f64,
    follow: Follow,
    recompute: Option<usize>,
    energy_gradient: F,
) -> Result<Optimized>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    settings.validate()?;
    let atoms = start.atoms.len();
    if atoms < 2 {
        return Err(QError::InvalidInput {
            field: "mol.geom".into(),
            message: "a single atom has no internal coordinate and therefore no \
                      transition state"
                .into(),
        });
    }

    let stage = ctx.stage("saddle");
    let ctx = &*stage;

    // Computed, not modelled. The model Hessian has no negative eigenvalue, so
    // it cannot say which mode is the reaction coordinate — which is the whole
    // question a saddle search asks on its first step.
    let mut hessian = crate::hessian::build(ctx, start, hessian_step, &energy_gradient)?.matrix;

    let mut molecule = start.clone();
    let (mut energy, mut gradient) = energy_gradient(ctx, &molecule)?;
    check_length(&gradient, atoms)?;
    let mut flat_gradient = flatten(&gradient);
    let mut trust = settings.trust_radius;
    let mut cycles: Vec<Cycle> = Vec::new();
    let mut path = vec![positions(&molecule)];
    // The mode followed last cycle, so the next cycle follows it by overlap.
    let mut previous_mode: Option<Vec<f64>> = None;

    for cycle in 0..settings.max_cycles {
        ctx.check_cancelled()?;
        let modes = RigidModes::of(&molecule);
        let (direction, followed_mode) = partitioned_step(
            ctx,
            &hessian,
            &flat_gradient,
            &modes,
            follow,
            previous_mode.as_deref(),
        )?;
        previous_mode = Some(followed_mode);

        let Accepted {
            step,
            molecule: trial,
            energy: trial_energy,
            gradient: trial_gradient,
            change,
            rejected,
            evaluations,
        } = backtrack(
            ctx,
            &molecule,
            &direction,
            &hessian,
            &flat_gradient,
            energy,
            &mut trust,
            &settings,
            &energy_gradient,
        )?;

        let next_gradient = flatten(&trial_gradient);
        let difference: Vec<f64> = next_gradient
            .iter()
            .zip(&flat_gradient)
            .map(|(a, b)| a - b)
            .collect();
        let hessian_updated = bofill(&mut hessian, &step, &difference);

        let record = measure(
            &modes,
            &next_gradient,
            &step,
            trial_energy,
            change,
            trust,
            rejected,
            evaluations,
            hessian_updated,
        );

        molecule = trial;
        energy = trial_energy;
        gradient = trial_gradient;
        flat_gradient = next_gradient;
        cycles.push(record);
        path.push(positions(&molecule));

        report(ctx, cycle, energy, &record);

        if record.is_converged(&settings) {
            return Ok(finished(
                molecule, energy, gradient, true, record, cycles, path,
            ));
        }
        // A fresh Hessian every `recompute` cycles, at the structure reached.
        // Bofill's update carries curvature along the path it has walked and
        // nothing about the modes it has not; on a long search the followed
        // mode can drift from the true one, and a recomputation is the only
        // thing that puts it back. Not after the last cycle: no step is left
        // to read it, and its `6N` gradients would be spent on nothing.
        if let Some(every) = recompute
            && (cycle + 1).is_multiple_of(every)
            && cycle + 1 < settings.max_cycles
        {
            hessian = crate::hessian::build(ctx, &molecule, hessian_step, &energy_gradient)?.matrix;
        }
    }

    Ok(exhausted(molecule, energy, gradient, cycles, path))
}

/// One accepted step of a saddle search.
/// One cycle's progress event, as the optimizer reports its own.
fn report(ctx: &Ctx, cycle: usize, energy: f64, record: &Cycle) {
    ctx.partial(
        Some(u64::try_from(cycle + 1).unwrap_or(u64::MAX)),
        Some(energy),
        None,
        Detail::OptCycle {
            energy,
            max_force: record.max_force,
            max_displacement: record.max_displacement,
        },
    );
}

struct Accepted {
    step: Vec<f64>,
    molecule: Molecule,
    energy: f64,
    gradient: Vec<[f64; 3]>,
    change: f64,
    rejected: usize,
    evaluations: usize,
}

/// Backtrack along the partitioned direction until the quadratic model is
/// trustworthy, updating the trust radius from how well it predicted.
///
/// # Judged by the ratio, never by the sign
///
/// A saddle search goes **uphill** along the followed mode on almost every
/// cycle, so a minimizer's "reject if the energy rose" would reject the correct
/// step nearly always. What is tested instead is whether the change matched the
/// model's prediction: a ratio near one is a step the quadratic model
/// understood, whichever way the energy went, and a ratio outside `[0, 4)` is a
/// step it did not.
#[allow(clippy::too_many_arguments)]
fn backtrack<F>(
    ctx: &Ctx,
    molecule: &Molecule,
    direction: &[f64],
    hessian: &Matrix<f64>,
    gradient: &[f64],
    energy: f64,
    trust: &mut f64,
    settings: &Settings,
    energy_gradient: &F,
) -> Result<Accepted>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let atoms = molecule.atoms.len();
    let full_length = norm(direction);
    let mut rejected = 0_usize;
    let mut evaluations = 0_usize;
    // The trial at the whole direction, once evaluated: while the trust
    // radius is above the direction's length a halving does not shorten the
    // step, the retry is the same geometry, and its energy and gradient are
    // the ones in hand (as the minimizer's backtrack, `rfo`).
    let mut whole: Option<(Vec<f64>, Molecule, f64, Vec<[f64; 3]>)> = None;
    loop {
        let scaled = full_length > *trust;
        let (step, trial, trial_energy, trial_gradient) =
            if let (Some(kept), false) = (&whole, scaled) {
                kept.clone()
            } else {
                let mut step = direction.to_vec();
                if scaled {
                    let scale = *trust / full_length;
                    for s in &mut step {
                        *s *= scale;
                    }
                }
                let trial = displace(molecule, &step)?;
                let (trial_energy, trial_gradient) = energy_gradient(ctx, &trial)?;
                check_length(&trial_gradient, atoms)?;
                evaluations += 1;
                let taken = (step, trial, trial_energy, trial_gradient);
                if !scaled {
                    whole = Some(taken.clone());
                }
                taken
            };
        let predicted = dot(gradient, &step) + 0.5 * quadratic(hessian, &step);
        let change = trial_energy - energy;

        let ratio = if predicted.abs() > PREDICTION_FLOOR {
            change / predicted
        } else {
            1.0
        };
        if !(0.0..4.0).contains(&ratio) && rejected < MAX_REJECTIONS && *trust > MIN_TRUST {
            *trust = (0.5 * *trust).max(MIN_TRUST);
            rejected += 1;
            continue;
        }
        if (0.75..1.25).contains(&ratio) && norm(&step) > 0.8 * *trust {
            *trust = (2.0 * *trust).min(settings.max_trust);
        } else if !(0.5..2.0).contains(&ratio) {
            *trust = (0.5 * *trust).max(MIN_TRUST);
        }
        return Ok(Accepted {
            step,
            molecule: trial,
            energy: trial_energy,
            gradient: trial_gradient,
            change,
            rejected,
            evaluations,
        });
    }
}

/// Assemble the result of a converged search.
///
/// `residual_energy` is `NaN` and not a number, and that is the honest answer
/// rather than a gap. The minimizer reports `½ gᵀH⁻¹g` — how far the reported
/// energy sits *above* the minimum — and that quantity is meaningful only
/// because the quadratic form is positive there. At a saddle it is indefinite:
/// the energy is above along some directions and below along others, and there
/// is no interval for the residual to be.
fn finished(
    molecule: Molecule,
    energy: f64,
    gradient: Vec<[f64; 3]>,
    converged: bool,
    record: Cycle,
    cycles: Vec<Cycle>,
    path: Vec<Vec<[f64; 3]>>,
) -> Optimized {
    Optimized {
        molecule,
        energy,
        gradient,
        converged,
        max_force: record.max_force,
        rms_force: record.rms_force,
        residual_energy: f64::NAN,
        cycles,
        path,
    }
}

/// The partitioned RFO step: uphill along one mode, downhill along the rest.
///
/// # The two halves
///
/// Working in the eigenbasis of the projected Hessian, with curvatures `b_i` and
/// gradient components `F_i`:
///
/// - The followed mode takes the **larger** root of its own two-by-two RFO,
///   `λ_p = ½(b_k + √(b_k² + 4F_k²))`, which is at least `b_k` — so
///   `b_k − λ_p ≤ 0` and the step `−F_k/(b_k − λ_p)` runs *along* the gradient,
///   uphill.
/// - Every other mode takes the **lowest** root of the augmented problem over
///   the remaining modes, which is at most zero and below every remaining `b_i`
///   — so those steps run downhill exactly as a minimization's do.
///
/// The second half is solved by handing the reduced augmented matrix to the same
/// eigensolver the minimizer uses, rather than by iterating the secular equation
/// by hand. That is not laziness: the secular iteration has a pole between every
/// pair of eigenvalues and needs bracketing to stay in the right interval, and
/// an eigendecomposition of a matrix this small has neither problem nor
/// noticeable cost.
/// Smallest overlap with last cycle's followed mode that keeps a search on
/// the same mode. Below it the eigenvectors have reorganized past
/// recognition and the curvature-order rule decides again.
const FOLLOW_OVERLAP: f64 = 0.5;

/// The partitioned RFO step, and the eigenvector it went uphill along.
///
/// Which mode to follow is decided by `follow` on the first cycle and by
/// **overlap** afterwards: the eigenvector with the largest projection on
/// the one followed last cycle. Eigenvalues cross as a search moves, and
/// a rule that re-reads "the lowest mode" every cycle jumps to whichever
/// mode has dipped lowest, then back — the oscillation Baker's method is
/// known for when it is written without this.
fn partitioned_step(
    ctx: &Ctx,
    hessian: &Matrix<f64>,
    gradient: &[f64],
    modes: &RigidModes,
    follow: Follow,
    previous: Option<&[f64]>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = gradient.len();
    let projector = modes.projector();
    // Rigid modes are given a stiff, positive curvature so they sort above every
    // real one and are never chosen to follow; their gradient component is zero
    // after projection, so they contribute no step either way.
    let mut conditioned = projector.matmul(hessian)?.matmul(&projector)?;
    for i in 0..n {
        for j in 0..n {
            let identity = f64::from(u8::from(i == j));
            let value = conditioned.get(i, j) + RIGID_STIFFNESS * (identity - projector.get(i, j));
            conditioned.set(i, j, value);
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let mean = 0.5 * (conditioned.get(i, j) + conditioned.get(j, i));
            conditioned.set(i, j, mean);
            conditioned.set(j, i, mean);
        }
    }

    let (curvature, vectors) = eigh(ctx, &conditioned)?;
    let mut internal = gradient.to_vec();
    modes.purge(&mut internal);

    // The modes a search may move along, lowest curvature first — which `eigh`
    // already guarantees.
    let usable: Vec<usize> = (0..n)
        .filter(|k| modes.rigid_fraction(vectors.column(*k)) <= RIGID_OVERLAP)
        .collect();
    let by_rule = || match follow {
        Follow::Lowest => usable.iter().copied().find(|k| {
            curvature[*k].abs() > FLAT_MODE || component(&vectors, *k, &internal).abs() > FLAT_MODE
        }),
        Follow::Mode(index) => usable.get(index).copied(),
    };
    let by_overlap = previous.and_then(|last| {
        usable
            .iter()
            .copied()
            .map(|k| {
                let overlap: f64 = vectors.column(k).iter().zip(last).map(|(a, b)| a * b).sum();
                (k, overlap.abs())
            })
            .filter(|(_, overlap)| *overlap >= FOLLOW_OVERLAP)
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(k, _)| k)
    });
    let followed = by_overlap.or_else(by_rule);
    let followed = followed.ok_or_else(|| QError::Numeric {
        operation: "partitioned rfo".into(),
        message: format!(
            "no mode is available to follow uphill: {} non-rigid modes, requested {follow:?}",
            usable.len()
        ),
    })?;

    let mut amplitude = vec![0.0; n];
    let f_k = component(&vectors, followed, &internal);
    let b_k = curvature[followed];
    // The larger root of the two-by-two RFO, which is the maximizing one.
    let lambda_p = 0.5 * (b_k + (b_k * b_k + 4.0 * f_k * f_k).sqrt());
    amplitude[followed] = if (b_k - lambda_p).abs() > FLAT_MODE {
        -f_k / (b_k - lambda_p)
    } else {
        0.0
    };

    // The minimizing half, over every usable mode except the followed one.
    let rest: Vec<usize> = usable.iter().copied().filter(|k| *k != followed).collect();
    if !rest.is_empty() {
        let m = rest.len();
        let mut augmented = Matrix::zeros(m + 1, m + 1);
        for (row, &k) in rest.iter().enumerate() {
            let f = component(&vectors, k, &internal);
            augmented.set(row, row, curvature[k]);
            augmented.set(row, m, f);
            augmented.set(m, row, f);
        }
        let (_, reduced) = eigh(ctx, &augmented)?;
        // Column zero is the lowest, which is the minimizing root.
        let column = reduced.column(0);
        let last = column[m];
        if last.abs() > PREDICTION_FLOOR {
            for (row, &k) in rest.iter().enumerate() {
                amplitude[k] = column[row] / last;
            }
        }
    }

    // Back to Cartesians: the step is the amplitudes times their eigenvectors.
    let mut step = vec![0.0; n];
    for (k, a) in amplitude.iter().enumerate() {
        if *a == 0.0 {
            continue;
        }
        let vector = vectors.column(k);
        for (s, v) in step.iter_mut().zip(vector) {
            *s += a * v;
        }
    }
    modes.purge(&mut step);
    Ok((step, vectors.column(followed).to_vec()))
}

/// The gradient's component along eigenvector `k`.
fn component(vectors: &Matrix<f64>, k: usize, gradient: &[f64]) -> f64 {
    vectors
        .column(k)
        .iter()
        .zip(gradient)
        .map(|(v, g)| v * g)
        .sum()
}

/// Bofill's Hessian update. Returns whether it was applied.
///
/// # Why not BFGS
///
/// BFGS is built to keep the Hessian positive definite, which is precisely the
/// property a saddle's Hessian must not have — using it here would drive the
/// negative eigenvalue out of existence and the search into a minimum.
///
/// Bofill interpolates between the symmetric-rank-one update and Powell's, with
/// a weight `φ = (Eᵀs)² / ((EᵀE)(sᵀs))` that is one when the error vector is
/// parallel to the step. SR1 is the more accurate of the two and the one that
/// can blow up when `Eᵀs` is small; Powell is stable and slower. The weight is
/// exactly the quantity that is small when SR1 is dangerous, which is what makes
/// the combination the standard choice for a saddle search.
pub(crate) fn bofill(hessian: &mut Matrix<f64>, step: &[f64], difference: &[f64]) -> bool {
    let n = step.len();
    let ss = dot(step, step);
    if ss <= f64::MIN_POSITIVE {
        return false;
    }
    // E = y − H s, the error the current Hessian makes about this step.
    let mut error = vec![0.0; n];
    for (i, e) in error.iter_mut().enumerate() {
        let hs: f64 = (0..n).map(|j| hessian.get(i, j) * step[j]).sum();
        *e = difference[i] - hs;
    }
    let es = dot(&error, step);
    let ee = dot(&error, &error);
    if ee <= f64::MIN_POSITIVE {
        // The Hessian already predicts this step exactly; there is nothing to
        // learn and the SR1 denominator would be zero.
        return false;
    }
    let phi = (es * es) / (ee * ss);

    for i in 0..n {
        for j in 0..n {
            let sr1 = error[i] * error[j] / es;
            let psb =
                (error[i] * step[j] + step[i] * error[j]) / ss - es * step[i] * step[j] / (ss * ss);
            let mixed = if es.abs() > f64::MIN_POSITIVE {
                phi * sr1 + (1.0 - phi) * psb
            } else {
                psb
            };
            hessian.set(i, j, hessian.get(i, j) + mixed);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Point};

    /// A double well with a known saddle between it, in Cartesian coordinates.
    ///
    /// Three atoms on a line, in the two bond deviations `x = r₁₂ − r₀` and
    /// `y = r₂₃ − r₀`:
    ///
    /// ```text
    /// E = ½k(x² + y²) − ½c q² + ¼d q⁴,   q = x − y
    /// ```
    ///
    /// In the symmetric and antisymmetric combinations this separates: the
    /// symmetric stretch stays harmonic with curvature `k`, and the
    /// antisymmetric one has curvature `k − 2c` at the origin and a quartic
    /// floor. So for `c > k/2` the origin is a **first-order saddle** with two
    /// minima either side of it, and every number about it is known in advance.
    ///
    /// # The first version had no saddle at all
    ///
    /// It omitted the quartic and used `c = 0.2` against `k = 0.5`, giving
    /// curvatures `{k, k − 2c} = {0.5, 0.1}` — both positive, so the "saddle"
    /// was a minimum. P-RFO did exactly what it should on such a surface:
    /// followed the softest mode uphill along a paraboloid that never turns
    /// over, and ran away to an energy of 375. The failure was the fixture's,
    /// and the quartic is what makes the surface bounded as well as correct.
    struct Transfer {
        k: f64,
        coupling: f64,
        quartic: f64,
        natural: f64,
    }

    impl Transfer {
        fn evaluate(&self, mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
            let z: Vec<f64> = mol.atoms.iter().map(|a| a.position.z).collect();
            let (x, y) = (z[1] - z[0] - self.natural, z[2] - z[1] - self.natural);
            let q = x - y;
            let energy = 0.5 * self.k * (x * x + y * y) - 0.5 * self.coupling * q * q
                + 0.25 * self.quartic * q * q * q * q;
            let shared = self.coupling * q - self.quartic * q * q * q;
            let (gx, gy) = (self.k * x - shared, self.k * y + shared);
            let mut gradient = vec![[0.0; 3]; 3];
            gradient[0][2] = -gx;
            gradient[1][2] = gx - gy;
            gradient[2][2] = gy;
            (energy, gradient)
        }
    }

    fn chain(offsets: [f64; 3]) -> Molecule {
        Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, offsets[0])).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, offsets[1])).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, offsets[2])).expect("H"),
            ],
            0,
            // A doublet, because three hydrogens carry three electrons. That is
            // not a detail bolted on to satisfy the validator: H + H2 -> H2 + H
            // is the textbook atom transfer, and its transition state is the
            // symmetric H3 this surface caricatures.
            2,
        )
        .expect("chain")
    }

    /// `k − 2c = −0.3`, so the origin is a genuine first-order saddle, and the
    /// quartic puts the two minima at `q = ±1.73`.
    fn surface() -> Transfer {
        Transfer {
            k: 0.5,
            coupling: 0.4,
            quartic: 0.05,
            natural: 1.8,
        }
    }

    /// The search finds the symmetric arrangement, which is where the saddle is.
    ///
    /// Started asymmetric, so the answer cannot be the starting point.
    #[test]
    fn a_saddle_is_found_at_the_symmetric_arrangement() {
        let ctx = Ctx::new();
        let s = surface();
        let result = run(
            &ctx,
            &chain([0.0, 1.55, 3.7]),
            Settings::default(),
            1e-3,
            Follow::Lowest,
            None,
            |_, m| Ok(s.evaluate(m)),
        )
        .expect("saddle search");

        assert!(result.converged, "{:?}", result.cycles.last());
        let z: Vec<f64> = result.molecule.atoms.iter().map(|a| a.position.z).collect();
        let (first, second) = (z[1] - z[0], z[2] - z[1]);
        assert!(
            (first - second).abs() < 1e-3,
            "the saddle is symmetric: {first:.6} against {second:.6}"
        );
        assert!(
            (first - s.natural).abs() < 1e-3,
            "and each bond sits at its natural length: {first:.6}"
        );
    }

    /// The structure found is a first-order saddle, not a minimum: the Hessian
    /// there has exactly one negative eigenvalue.
    ///
    /// The check that says the search did its job rather than merely
    /// converging. A minimizer started from the same guess reaches a different
    /// structure with no negative curvature at all, and the two are otherwise
    /// indistinguishable from their convergence records.
    #[test]
    fn the_structure_found_has_exactly_one_negative_curvature() {
        let ctx = Ctx::new();
        let s = surface();
        let result = run(
            &ctx,
            &chain([0.0, 1.55, 3.7]),
            Settings::default(),
            1e-3,
            Follow::Lowest,
            None,
            |_, m| Ok(s.evaluate(m)),
        )
        .expect("saddle search");

        let hessian = crate::hessian::build(&ctx, &result.molecule, 1e-3, |_, m| Ok(s.evaluate(m)))
            .expect("hessian");
        let modes =
            crate::vibrations::run(&ctx, &result.molecule, &hessian.matrix).expect("vibrations");
        assert_eq!(
            modes.imaginary, 1,
            "a transition state has exactly one imaginary mode, got {:?}",
            modes.wavenumbers
        );
    }

    /// The saddle is *higher* in energy than the minimum the same surface has,
    /// which is what makes it a barrier.
    #[test]
    fn the_saddle_lies_above_the_minimum() {
        let ctx = Ctx::new();
        let s = surface();
        let start = chain([0.0, 1.55, 3.7]);
        let saddle = run(
            &ctx,
            &start,
            Settings::default(),
            1e-3,
            Follow::Lowest,
            None,
            |_, m| Ok(s.evaluate(m)),
        )
        .expect("saddle")
        .energy;
        let minimum = crate::rfo::run(&ctx, &start, Settings::default(), |_, m| Ok(s.evaluate(m)))
            .expect("minimum")
            .energy;
        assert!(
            saddle > minimum,
            "the saddle {saddle:.6} must lie above the minimum {minimum:.6}"
        );
    }

    /// Bofill does not force the Hessian positive definite, which is the whole
    /// reason it is used instead of BFGS.
    ///
    /// Applied to a matrix with a negative eigenvalue and a step-and-difference
    /// pair consistent with it, the update must leave the negative eigenvalue
    /// negative. BFGS cannot: its update is constructed so that the result stays
    /// positive definite whenever `sᵀy > 0`, so it would drive the reaction
    /// coordinate out of existence.
    #[test]
    fn bofill_preserves_a_negative_eigenvalue() {
        let ctx = Ctx::new();
        let mut hessian = Matrix::zeros(3, 3);
        hessian.set(0, 0, -0.4);
        hessian.set(1, 1, 0.5);
        hessian.set(2, 2, 0.6);
        // A step along the negative direction, with the gradient change the
        // true Hessian would produce for a slightly more negative curvature.
        let step = [0.05, 0.0, 0.0];
        let difference = [-0.5 * 0.05, 0.0, 0.0];
        assert!(bofill(&mut hessian, &step, &difference));

        let (values, _) = eigh(&ctx, &hessian).expect("eigh");
        assert!(
            values[0] < 0.0,
            "the negative curvature must survive the update, got {values:?}"
        );
        assert!(
            (values[0] + 0.5).abs() < 1e-9,
            "and be corrected toward the value the difference implies: {}",
            values[0]
        );
    }

    /// An update that has nothing to learn is skipped rather than dividing by
    /// zero.
    #[test]
    fn an_exact_hessian_is_not_updated() {
        let mut hessian = Matrix::zeros(2, 2);
        hessian.set(0, 0, 0.5);
        hessian.set(1, 1, 0.5);
        // The difference the current Hessian predicts exactly.
        assert!(!bofill(&mut hessian, &[0.1, 0.0], &[0.05, 0.0]));
        assert!(!bofill(&mut hessian, &[0.0, 0.0], &[0.0, 0.0]));
    }

    /// A single atom has no internal coordinate and so no transition state.
    #[test]
    fn a_lone_atom_is_refused() {
        let ctx = Ctx::new();
        let atom = Molecule::new(
            vec![Atom::new("Ne", Point::bohr(0.0, 0.0, 0.0)).expect("Ne")],
            0,
            1,
        )
        .expect("atom");
        let error = run(
            &ctx,
            &atom,
            Settings::default(),
            1e-3,
            Follow::Lowest,
            None,
            |_, m| Ok((0.0, vec![[0.0; 3]; m.atoms.len()])),
        )
        .expect_err("a lone atom has no saddle");
        assert_eq!(error.code(), "INVALID_INPUT");
    }

    /// A mode index past the end is refused rather than silently falling back to
    /// the lowest.
    #[test]
    fn a_mode_index_out_of_range_is_refused() {
        let ctx = Ctx::new();
        let s = surface();
        let error = run(
            &ctx,
            &chain([0.0, 1.55, 3.7]),
            Settings::default(),
            1e-3,
            Follow::Mode(99),
            None,
            |_, m| Ok(s.evaluate(m)),
        )
        .expect_err("mode 99 does not exist");
        assert_eq!(error.code(), "NUMERIC");
    }
}

#[cfg(test)]
mod following_tests {
    use super::*;
    use qemicore_mol::{Atom, Molecule, Point};

    /// Three orthonormal directions in the non-rigid subspace of a bent
    /// triatomic, and a Hessian with a chosen curvature along each.
    fn synthetic() -> (Molecule, RigidModes, Vec<Vec<f64>>, Matrix<f64>) {
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(1.5, 1.1, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(-1.5, 1.1, 0.0)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water");
        let modes = RigidModes::of(&mol);
        let seeds: [[f64; 9]; 3] = [
            [1.0, 0.3, 0.0, -0.2, 0.7, 0.0, 0.4, -0.5, 0.0],
            [0.1, -0.9, 0.0, 0.8, 0.2, 0.0, -0.3, 0.6, 0.0],
            [0.5, 0.5, 0.0, -0.6, -0.1, 0.0, 0.2, 0.9, 0.0],
        ];
        let mut basis: Vec<Vec<f64>> = Vec::new();
        for seed in seeds {
            let mut v = seed.to_vec();
            modes.purge(&mut v);
            for b in &basis {
                let overlap: f64 = b.iter().zip(&v).map(|(a, c)| a * c).sum();
                for (x, y) in v.iter_mut().zip(b) {
                    *x -= overlap * y;
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            assert!(norm > 1e-3, "seed inside the rigid subspace");
            for x in &mut v {
                *x /= norm;
            }
            basis.push(v);
        }
        let curvatures = [-0.4, 0.3, 1.2];
        let mut hessian = Matrix::zeros(9, 9);
        for (v, lambda) in basis.iter().zip(curvatures) {
            for i in 0..9 {
                for j in 0..9 {
                    hessian.set(i, j, hessian.get(i, j) + lambda * v[i] * v[j]);
                }
            }
        }
        (mol, modes, basis, hessian)
    }

    fn overlap(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>().abs()
    }

    /// Without a history the lowest mode is followed; with one, the mode
    /// followed last time is followed again even though it is not the
    /// lowest; and a history nothing overlaps hands the choice back to the
    /// rule.
    #[test]
    fn the_followed_mode_is_tracked_by_overlap() {
        let (_, modes, basis, hessian) = synthetic();
        let gradient = vec![0.01; 9];
        let ctx = Ctx::new();
        let (_, first) = partitioned_step(&ctx, &hessian, &gradient, &modes, Follow::Lowest, None)
            .expect("step");
        assert!(overlap(&first, &basis[0]) > 0.99, "the lowest mode first");

        let (_, tracked) = partitioned_step(
            &ctx,
            &hessian,
            &gradient,
            &modes,
            Follow::Lowest,
            Some(&basis[1]),
        )
        .expect("step");
        assert!(
            overlap(&tracked, &basis[1]) > 0.99,
            "the mode followed last cycle is followed again, lowest or not"
        );

        // A "previous" mode that lives in the rigid subspace overlaps no
        // usable eigenvector, so the rule decides.
        let mut rigid = vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let norm = 3f64.sqrt();
        for x in &mut rigid {
            *x /= norm;
        }
        let (_, fallback) = partitioned_step(
            &ctx,
            &hessian,
            &gradient,
            &modes,
            Follow::Lowest,
            Some(&rigid),
        )
        .expect("step");
        assert!(
            overlap(&fallback, &basis[0]) > 0.99,
            "no overlap: back to the rule"
        );
    }
}
