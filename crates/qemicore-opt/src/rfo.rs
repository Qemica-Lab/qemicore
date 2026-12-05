//! The optimizer: rational-function steps with a BFGS-updated Hessian.
//!
//! # Why RFO rather than Newton
//!
//! A Newton step `−H⁻¹g` is a step to the stationary point of the local
//! quadratic model. When `H` has a negative eigenvalue that stationary point is
//! a saddle or a maximum, and the step runs *toward* it — the failure is not a
//! slow optimization but an optimization that walks uphill and reports a
//! converged structure that is not a minimum.
//!
//! Rational function optimization replaces the quadratic model with
//!
//! ```text
//! ΔE(s) = (gᵀs + ½ sᵀHs) / (1 + sᵀs)
//! ```
//!
//! whose stationary condition is the augmented eigenvalue problem
//!
//! ```text
//! ⎡ H  g ⎤ ⎡ s ⎤       ⎡ s ⎤
//! ⎢      ⎥ ⎢   ⎥ = λ   ⎢   ⎥
//! ⎣ gᵀ 0 ⎦ ⎣ 1 ⎦       ⎣ 1 ⎦
//! ```
//!
//! Taking the *lowest* eigenvector gives a step that is downhill even when `H`
//! is indefinite, because the denominator damps the step in exactly the
//! directions where the quadratic model is untrustworthy. That matters here
//! specifically: `H` starts as a model ([`crate::model`]) and is then refined by
//! BFGS updates from real gradient differences, and an update on a rough
//! surface can and does make it indefinite.
//!
//! # The trust region is a backtrack, not a re-solve
//!
//! Shrinking the trust radius rescales the RFO step rather than recomputing it.
//! That is not a shortcut: the RFO direction is fixed by the augmented
//! eigenproblem and does not depend on the radius, so re-solving would produce
//! the same direction and the same wasted eigendecomposition. Only a shift
//! applied to `H` would change the direction, and this driver does not apply
//! one. So a rejected step is a backtracking line search along a fixed
//! direction, which is what the code does and what it says.
//!
//! # Convergence
//!
//! All four of the standard criteria must hold at once — maximum and RMS force,
//! maximum and RMS displacement. Requiring all four is deliberate. A tight
//! force with a large step means the surface is flat and the position is not
//! yet settled; a tight step with a large force means the trust radius has
//! collapsed and the optimizer is stuck, not converged. Either one alone
//! declares victory in a case the other catches.
//!
//! The force is measured **after** rigid-body projection, and that is a
//! correctness point rather than a convenience. A residual translational or
//! rotational component of the gradient is numerical noise that no step can
//! reduce — including it in the test would let a genuinely converged
//! optimization run to its cycle limit and report failure.

use qemicore_common::ctx::{Ctx, Detail};
use qemicore_common::{QError, Result};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

use crate::constraints::Constraints;
use crate::model;
use crate::project::RigidModes;

/// Cycle ceiling.
pub const MAX_CYCLES: usize = 100;
/// Largest gradient component that counts as converged, Hartree per Bohr.
pub const MAX_FORCE: f64 = 4.5e-4;
/// Root-mean-square gradient that counts as converged, Hartree per Bohr.
pub const RMS_FORCE: f64 = 3.0e-4;
/// Largest Cartesian displacement that counts as converged, Bohr.
pub const MAX_DISPLACEMENT: f64 = 1.8e-3;
/// Root-mean-square displacement that counts as converged, Bohr.
pub const RMS_DISPLACEMENT: f64 = 1.2e-3;
/// Initial trust radius, Bohr.
pub const TRUST_RADIUS: f64 = 0.3;
/// Ceiling the trust radius may grow to, Bohr.
pub const MAX_TRUST: f64 = 0.5;

/// Floor the trust radius may shrink to, Bohr.
///
/// Below the displacement convergence threshold on purpose: a trust radius that
/// bottomed out *above* it would force every step to be larger than the
/// criterion it is tested against, and the optimization could never converge no
/// matter how good the geometry was.
pub(crate) const MIN_TRUST: f64 = 1e-4;

/// Curvature added inside the non-rigid subspace, Hartree per Bohr².
///
/// [`crate::model`] models bond stretches and not bends, so angular directions
/// arrive with zero curvature and a quasi-Newton step along them is unbounded —
/// bounded in practice only by the trust radius, which throws away the step's
/// information and leaves the trust-region machinery doing the optimizing.
/// This floor gives those directions a physically sensible stiffness instead:
/// a bend force constant of roughly 0.15 Hartree per radian² over a bond of
/// about 1.8 Bohr is near 0.05 in Cartesian units.
///
/// Applied here rather than inside the model because a constant on the model's
/// diagonal would give the *rigid-body* modes curvature too, and destroy the
/// invariance property the model is tested on.
///
/// # Measured, and what the measurement does and does not settle
///
/// Cycles to convergence, RHF/STO-3G from distorted starting structures:
///
/// ```text
/// floor   water   CH4   H2O2
///  0.00       5    14     11
///  0.01       5    11      5
///  0.02       5    10      5
///  0.05       5    10      4
///  0.10       6    11      3
///  0.20       7     6      3
/// ```
///
/// What that settles is that the floor *matters*: at zero the angular modes
/// have no curvature at all and the two floppiest molecules take two to three
/// times as many cycles. What it does not settle is the value. The row totals
/// are flat between `0.01` and `0.10`, and `0.20` happens to win on this sample
/// by being much better on one molecule and worse on another — which is what
/// three data points look like when they are noise.
///
/// So the value comes from the physical argument above and the table is
/// evidence that the floor earns its place, not a fit. Tuning a constant to
/// three molecules would produce a number that looks measured and generalizes
/// to nothing.
const CURVATURE_FLOOR: f64 = 0.05;

/// Curvature assigned to the rigid-body modes.
///
/// **Any positive value gives the same step**, and the reason is worth knowing
/// before someone "tunes" it: the gradient handed to the RFO solve has already
/// had its rigid component projected out, and the conditioned Hessian is block
/// diagonal across the rigid/non-rigid split, so the step's rigid component is
/// exactly zero for any stiffness. The value is chosen for the *solver*, not
/// the physics — [`eigh`] is a Jacobi sweep with an absolute off-diagonal
/// tolerance justified for `O(1)` entries, so a large stiffness would push the
/// matrix scale up and the effective relative tolerance below machine epsilon.
pub(crate) const RIGID_STIFFNESS: f64 = 1.0;

/// Predicted energy change below which the trust-region ratio is meaningless.
///
/// Near a minimum both the predicted and actual changes approach zero and their
/// ratio is noise. Treating that as a perfect step is right: there is nothing
/// left to be wrong about, and shrinking the trust radius on a rounding
/// artefact is how an otherwise converged optimization stalls.
pub(crate) const PREDICTION_FLOOR: f64 = 1e-10;

/// Consecutive uphill steps tolerated before the step is taken anyway.
pub(crate) const MAX_REJECTIONS: usize = 5;

/// Smallest last component of an augmented eigenvector that yields a step.
const LAST_COMPONENT_FLOOR: f64 = 1e-10;

/// Relative curvature required of a BFGS update.
const CURVATURE_GUARD: f64 = 1e-8;

/// Convergence thresholds and step control.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Cycle ceiling. Reaching it returns the geometry reached, not an error.
    pub max_cycles: usize,
    /// Largest gradient component that counts as converged.
    pub max_force: f64,
    /// Root-mean-square gradient that counts as converged.
    pub rms_force: f64,
    /// Largest displacement that counts as converged.
    pub max_displacement: f64,
    /// Root-mean-square displacement that counts as converged.
    pub rms_displacement: f64,
    /// Initial trust radius.
    pub trust_radius: f64,
    /// Ceiling the trust radius may grow to.
    pub max_trust: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            max_cycles: MAX_CYCLES,
            max_force: MAX_FORCE,
            rms_force: RMS_FORCE,
            max_displacement: MAX_DISPLACEMENT,
            rms_displacement: RMS_DISPLACEMENT,
            trust_radius: TRUST_RADIUS,
            max_trust: MAX_TRUST,
        }
    }
}

impl Settings {
    /// Upper bound on complete energy/gradient callbacks in a Cartesian RFO
    /// run: one initial evaluation plus every allowed trial in each cycle.
    ///
    /// Includes rejected trials, but not evaluations inside a gradient callback
    /// or a caller's independent final verification. This is not a bound for
    /// saddle, internal-coordinate or reaction-path drivers.
    ///
    /// # Errors
    /// Refuses invalid settings and arithmetic overflow before allocation.
    pub fn maximum_energy_gradient_evaluations(&self) -> Result<usize> {
        self.validate()?;
        self.max_cycles
            .checked_mul(MAX_REJECTIONS + 1)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| QError::InvalidInput {
                field: "opt.max_cycles".into(),
                message: "Cartesian RFO evaluation-count overflow".into(),
            })
    }

    /// Reject a settings block that cannot describe an optimization.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for a non-positive threshold, a zero
    /// cycle budget, or a trust ceiling below the starting radius.
    pub fn validate(&self) -> Result<()> {
        let positive = [
            ("max_force", self.max_force),
            ("rms_force", self.rms_force),
            ("max_displacement", self.max_displacement),
            ("rms_displacement", self.rms_displacement),
            ("trust_radius", self.trust_radius),
            ("max_trust", self.max_trust),
        ];
        for (field, value) in positive {
            if !(value.is_finite() && value > 0.0) {
                return Err(QError::InvalidInput {
                    field: format!("opt.{field}"),
                    message: format!("expected a positive finite value, got {value}"),
                });
            }
        }
        if self.max_cycles == 0 {
            return Err(QError::InvalidInput {
                field: "opt.max_cycles".into(),
                message: "an optimization needs at least one cycle".into(),
            });
        }
        if self.max_trust < self.trust_radius {
            return Err(QError::InvalidInput {
                field: "opt.max_trust".into(),
                message: format!(
                    "the trust ceiling {} is below the starting radius {}",
                    self.max_trust, self.trust_radius
                ),
            });
        }
        Ok(())
    }
}

/// What one accepted cycle did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cycle {
    /// Total energy after the step, Hartree.
    pub energy: f64,
    /// Change from the previous cycle, Hartree. Negative when the step went
    /// downhill, which is the normal case.
    pub energy_change: f64,
    /// Largest projected gradient component after the step.
    pub max_force: f64,
    /// Root-mean-square projected gradient after the step.
    pub rms_force: f64,
    /// Largest Cartesian displacement taken.
    pub max_displacement: f64,
    /// Root-mean-square displacement taken.
    pub rms_displacement: f64,
    /// Trust radius in force at the end of the cycle.
    pub trust_radius: f64,
    /// Uphill steps discarded before this one was accepted.
    pub rejected: usize,
    /// Energy-and-gradient evaluations the cycle made: the accepted trial and
    /// every discarded one that was a geometry of its own. A discarded step
    /// shorter than the trust radius is retried at the same geometry without
    /// another evaluation, so this is at most `rejected + 1` and can be less.
    /// A caller that journals its surface finds the accepted evaluation by
    /// this count.
    pub evaluations: usize,
    /// Whether the BFGS update was applied, or skipped for want of curvature.
    pub hessian_updated: bool,
}

impl Cycle {
    /// Do all four criteria hold?
    #[must_use]
    pub fn is_converged(&self, settings: &Settings) -> bool {
        self.max_force <= settings.max_force
            && self.rms_force <= settings.rms_force
            && self.max_displacement <= settings.max_displacement
            && self.rms_displacement <= settings.rms_displacement
    }
}

/// The result of an optimization.
#[derive(Debug, Clone)]
pub struct Optimized {
    /// Geometry reached. Converged or not — see [`Optimized::converged`].
    pub molecule: Molecule,
    /// Energy at that geometry, Hartree.
    pub energy: f64,
    /// Gradient at that geometry, Hartree per Bohr, in input atom order.
    pub gradient: Vec<[f64; 3]>,
    /// Whether every convergence criterion was met.
    pub converged: bool,
    /// Largest projected gradient component at the final geometry.
    ///
    /// Carried here rather than left to `cycles.last()`, because the two cases
    /// where an optimization takes **no** cycles — a lone atom, and a structure
    /// handed in already converged — have no last cycle, and a caller reading
    /// the headline convergence measure should not have to special-case them
    /// or, worse, read a zero that means "no record" as one that means "no
    /// force".
    pub max_force: f64,
    /// Root-mean-square projected gradient at the final geometry.
    pub rms_force: f64,
    /// How far the reported energy sits **above** the minimum being converged
    /// on, in Hartree.
    ///
    /// A converged optimization stops where the gradient is small, not where it
    /// vanishes, so the energy it reports is not quite the minimum energy. To
    /// second order the gap is `½ gᵀ H⁻¹ g` over the non-rigid subspace, which
    /// is what this is: the gradient resolved onto the eigenvectors of the
    /// conditioned Hessian, each component divided by its curvature.
    ///
    /// **One-sided by construction.** The quadratic form is positive on a
    /// positive-definite Hessian, so the reported energy can only be *above* the
    /// minimum. Reporting this as a symmetric interval would claim the true
    /// value might be higher, which it cannot be.
    ///
    /// It is an estimate rather than a bound, and a weak one: `H` here is a
    /// BFGS approximation refined from however many steps this run happened to
    /// take, floored in the soft directions, and it is a local quadratic model
    /// of a surface that is not quadratic. It is the right *size*, which is what
    /// an error term in a budget is for.
    pub residual_energy: f64,
    /// One record per accepted cycle, in order.
    pub cycles: Vec<Cycle>,
    /// The starting geometry, then the geometry each accepted cycle reached,
    /// Bohr, in input atom order: `cycles.len() + 1` entries, so entry `i`
    /// is where cycle `i` started and entry `i + 1` where it ended.
    ///
    /// Empty from a driver that does not record its path, which is not a path
    /// with no points: the internal-coordinate driver bounds its retained
    /// output and keeps only the final structure.
    pub path: Vec<Vec<[f64; 3]>>,
}

/// Optimize to a minimum, starting from the model Hessian.
///
/// The closure is called once per energy evaluation with the *displaced*
/// molecule and must rebuild everything that depends on the geometry — the
/// basis, and for a density functional the integration grid. See the crate
/// documentation for why that responsibility sits with the caller.
///
/// # Errors
/// Propagates whatever the closure returns, plus [`QError::Numeric`] if a step
/// produces a non-finite coordinate or the augmented eigenproblem yields no
/// usable step, [`QError::InvalidInput`] for settings that cannot describe an
/// optimization or a gradient of the wrong length, and [`QError::Cancelled`].
pub fn run<F>(
    ctx: &Ctx,
    start: &Molecule,
    settings: Settings,
    energy_gradient: F,
) -> Result<Optimized>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let hessian = model::hessian(start);
    run_from(ctx, start, settings, hessian, energy_gradient)
}

/// Optimize with coordinates held: see [`crate::constraints`].
///
/// # Errors
/// As [`run`], plus a start the constraints cannot be enforced on.
pub fn run_constrained<F>(
    ctx: &Ctx,
    start: &Molecule,
    settings: Settings,
    constraints: &Constraints,
    energy_gradient: F,
) -> Result<Optimized>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let hessian = model::hessian(start);
    run_from_constrained(ctx, start, settings, hessian, constraints, energy_gradient)
}

/// Optimize starting from a Hessian the caller supplies.
///
/// The entry point for a Hessian that is better than a model: one carried over
/// from a previous optimization of a nearby structure, one computed
/// analytically, or the learned surrogate claimed as the larger AI
/// win. Nothing about the algorithm changes — a better starting Hessian buys
/// cycles, which is the whole of that claim.
///
/// # Errors
/// As [`run`], plus [`QError::InvalidInput`] if the Hessian is not `3N × 3N`.
pub fn run_from<F>(
    ctx: &Ctx,
    start: &Molecule,
    settings: Settings,
    initial_hessian: Matrix<f64>,
    energy_gradient: F,
) -> Result<Optimized>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    run_from_constrained(
        ctx,
        start,
        settings,
        initial_hessian,
        &Constraints::default(),
        energy_gradient,
    )
}

/// [`run_from`] with coordinates held. The start is pulled onto the
/// constraint surface before the first energy, so a target the caller's
/// geometry does not satisfy is reached before the optimization begins
/// rather than approached through it.
///
/// # Errors
/// As [`run_from`], plus a start the constraints cannot be enforced on.
pub fn run_from_constrained<F>(
    ctx: &Ctx,
    start: &Molecule,
    settings: Settings,
    initial_hessian: Matrix<f64>,
    constraints: &Constraints,
    energy_gradient: F,
) -> Result<Optimized>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    settings.validate()?;
    let atoms = start.atoms.len();
    let dimension = 3 * atoms;
    if initial_hessian.rows() != dimension || initial_hessian.cols() != dimension {
        return Err(QError::InvalidInput {
            field: "initial_hessian".into(),
            message: format!(
                "expected {dimension}x{dimension} for {atoms} atoms, got {}x{}",
                initial_hessian.rows(),
                initial_hessian.cols()
            ),
        });
    }

    let stage = ctx.stage("optimize");
    let ctx = &*stage;

    let molecule = constraints.enforce(start)?;
    let (energy, gradient) = energy_gradient(ctx, &molecule)?;
    check_length(&gradient, atoms)?;

    // A lone nucleus has no internal degree of freedom: its energy does not
    // depend on where it sits. Returning before the projector is built is not
    // an optimization of the code but of the arithmetic — the rigid-body
    // subspace is the whole space, so there is no direction to step in and
    // every measure below would be zero over zero.
    if atoms < 2 {
        let path = vec![positions(&molecule)];
        return Ok(Optimized {
            molecule,
            energy,
            gradient,
            converged: true,
            // Zero because the rigid-body subspace is the whole space: whatever
            // the closure returned, its projection onto the coordinates an
            // optimization can change is empty.
            max_force: 0.0,
            rms_force: 0.0,
            residual_energy: 0.0,
            cycles: Vec::new(),
            path,
        });
    }

    // A structure handed in already converged costs one energy evaluation and
    // no cycles. Checking forces alone is right here and only here: there is no
    // step yet, so the displacement criteria have nothing to measure and
    // demanding them would force a pointless cycle on every restart.
    let modes = RigidModes::of(&molecule).with_rows(&constraints.rows(&molecule));
    let mut internal = flatten(&gradient);
    modes.purge(&mut internal);
    if max_abs(&internal) <= settings.max_force && rms(&internal) <= settings.rms_force {
        let residual = residual_energy(ctx, &modes, &initial_hessian, &internal)?;
        let path = vec![positions(&molecule)];
        return Ok(Optimized {
            molecule,
            energy,
            gradient,
            converged: true,
            max_force: max_abs(&internal),
            rms_force: rms(&internal),
            residual_energy: residual,
            cycles: Vec::new(),
            path,
        });
    }

    iterate(
        ctx,
        Walk {
            molecule,
            energy,
            gradient,
            hessian: initial_hessian,
        },
        settings,
        constraints,
        &energy_gradient,
    )
}

/// The state carried from one cycle to the next.
struct Walk {
    molecule: Molecule,
    energy: f64,
    gradient: Vec<[f64; 3]>,
    hessian: Matrix<f64>,
}

/// The cycle loop, entered once the trivial cases are out of the way.
fn iterate<F>(
    ctx: &Ctx,
    walk: Walk,
    settings: Settings,
    constraints: &Constraints,
    energy_gradient: &F,
) -> Result<Optimized>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let Walk {
        mut molecule,
        mut energy,
        mut gradient,
        mut hessian,
    } = walk;
    let mut flat_gradient = flatten(&gradient);
    let mut trust = settings.trust_radius;
    let mut cycles: Vec<Cycle> = Vec::new();
    let mut path = vec![positions(&molecule)];

    for cycle in 0..settings.max_cycles {
        ctx.check_cancelled()?;

        // The held coordinates' rows join the rigid modes, so the step has no
        // component along them and the convergence test does not see the
        // force the constraint is holding against.
        let modes = RigidModes::of(&molecule).with_rows(&constraints.rows(&molecule));
        let conditioned = condition(&modes.projector(), &hessian)?;
        let mut internal = flat_gradient.clone();
        modes.purge(&mut internal);

        let mut direction = rfo_step(ctx, &conditioned, &internal)?;
        modes.purge(&mut direction);

        let model = Model {
            conditioned: &conditioned,
            internal: &internal,
            direction: &direction,
        };
        let accepted = backtrack(
            ctx,
            &molecule,
            &model,
            energy,
            &mut trust,
            &settings,
            constraints,
            energy_gradient,
        )?;
        let Accepted {
            step,
            molecule: trial,
            energy: trial_energy,
            gradient: trial_gradient,
            change,
            rejected,
            evaluations,
        } = accepted;

        let next_gradient = flatten(&trial_gradient);
        // The gradient *difference* carries the curvature the update learns.
        // It is purged for the same reason the step is: a rigid-body component
        // here is numerical noise, and feeding it to BFGS teaches the Hessian
        // curvature along a direction the energy is flat in — which is exactly
        // where a quasi-Newton step becomes enormous.
        let mut difference: Vec<f64> = next_gradient
            .iter()
            .zip(&flat_gradient)
            .map(|(a, b)| a - b)
            .collect();
        modes.purge(&mut difference);
        let hessian_updated = bfgs(&mut hessian, &step, &difference);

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

        if record.is_converged(&settings) {
            return Ok(Optimized {
                molecule,
                energy,
                gradient,
                converged: true,
                max_force: record.max_force,
                rms_force: record.rms_force,
                residual_energy: residual_energy(ctx, &modes, &hessian, &flat_gradient)?,
                cycles,
                path,
            });
        }
    }

    Ok(exhausted(molecule, energy, gradient, cycles, path))
}

/// The result of a search that ran out of cycles: the structure reached, its
/// forces as the last cycle measured them, and no residual.
pub(crate) fn exhausted(
    molecule: Molecule,
    energy: f64,
    gradient: Vec<[f64; 3]>,
    cycles: Vec<Cycle>,
    path: Vec<Vec<[f64; 3]>>,
) -> Optimized {
    let last = cycles.last().copied();
    Optimized {
        molecule,
        energy,
        gradient,
        converged: false,
        max_force: last.map_or(0.0, |c| c.max_force),
        rms_force: last.map_or(0.0, |c| c.rms_force),
        // The estimate assumes a converged point and this one is not, so the
        // quadratic model has no standing here. Reporting a number anyway would
        // be the plausible-wrong-value failure in miniature.
        residual_energy: f64::NAN,
        cycles,
        path,
    }
}

/// A structure's Cartesian coordinates, Bohr, in atom order: one point of an
/// optimization's [`Optimized::path`].
pub(crate) fn positions(molecule: &Molecule) -> Vec<[f64; 3]> {
    molecule
        .atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect()
}

/// What one accepted step achieved, in the four measures convergence is tested
/// on plus the bookkeeping a caller reads.
///
/// The forces are projected before they are measured. A residual rigid-body
/// component of the gradient is noise no step can reduce, and testing against
/// it would let a converged optimization run to its cycle limit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn measure(
    modes: &RigidModes,
    gradient: &[f64],
    step: &[f64],
    energy: f64,
    energy_change: f64,
    trust_radius: f64,
    rejected: usize,
    evaluations: usize,
    hessian_updated: bool,
) -> Cycle {
    let mut settled = gradient.to_vec();
    modes.purge(&mut settled);
    Cycle {
        energy,
        energy_change,
        max_force: max_abs(&settled),
        rms_force: rms(&settled),
        max_displacement: max_abs(step),
        rms_displacement: rms(step),
        trust_radius,
        rejected,
        evaluations,
        hessian_updated,
    }
}

/// The local quadratic model at one geometry, and the direction it implies.
///
/// Bundled rather than passed as three arguments because they are one thing:
/// the direction *is* the RFO solution of the other two, and a caller that
/// could mix a direction from one geometry with a Hessian from another would
/// get a step that is downhill for neither.
struct Model<'a> {
    conditioned: &'a Matrix<f64>,
    internal: &'a [f64],
    direction: &'a [f64],
}

/// One accepted step.
struct Accepted {
    step: Vec<f64>,
    molecule: Molecule,
    energy: f64,
    gradient: Vec<[f64; 3]>,
    change: f64,
    rejected: usize,
    evaluations: usize,
}

/// Backtrack along the RFO direction until the energy falls, updating the trust
/// radius from how well the quadratic model predicted what happened.
///
/// The step is *rescaled*, never re-solved: the RFO direction is fixed by the
/// augmented eigenproblem and does not depend on the trust radius, so a
/// re-solve would return the same vector and a wasted eigendecomposition.
#[allow(clippy::too_many_arguments)]
fn backtrack<F>(
    ctx: &Ctx,
    molecule: &Molecule,
    model: &Model<'_>,
    energy: f64,
    trust: &mut f64,
    settings: &Settings,
    constraints: &Constraints,
    energy_gradient: &F,
) -> Result<Accepted>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let atoms = molecule.atoms.len();
    let full_length = norm(model.direction);
    let mut rejected = 0_usize;
    let mut evaluations = 0_usize;
    // The trial at the whole direction, once evaluated. While the trust radius
    // is still above the direction's length, halving it does not shorten the
    // step: the retry is the same geometry, and the surface is a function of
    // the geometry, so its energy and gradient are the ones already in hand.
    // Evaluating it again bought the same rejection for the price of an SCF
    // and a gradient, once per halving until the radius came under the step.
    let mut whole: Option<Trial> = None;
    loop {
        let scaled = full_length > *trust;
        let trial = if let (Some(kept), false) = (&whole, scaled) {
            kept.clone()
        } else {
            let taken = take_trial(
                ctx,
                molecule,
                model,
                scaled.then_some(*trust / full_length),
                constraints,
                energy_gradient,
            )?;
            check_length(&taken.gradient, atoms)?;
            evaluations += 1;
            if !scaled {
                whole = Some(taken.clone());
            }
            taken
        };
        let change = trial.energy - energy;
        let ratio = if trial.predicted < -PREDICTION_FLOOR {
            change / trial.predicted
        } else {
            1.0
        };

        if ratio < 0.0 && rejected < MAX_REJECTIONS && *trust > MIN_TRUST {
            *trust = (0.5 * *trust).max(MIN_TRUST);
            rejected += 1;
            continue;
        }
        if ratio < 0.25 {
            *trust = (0.5 * *trust).max(MIN_TRUST);
        } else if ratio > 0.75 && norm(&trial.step) > 0.8 * *trust {
            *trust = (2.0 * *trust).min(settings.max_trust);
        }
        return Ok(Accepted {
            step: trial.step,
            molecule: trial.molecule,
            energy: trial.energy,
            gradient: trial.gradient,
            change,
            rejected,
            evaluations,
        });
    }
}

/// One trial of [`backtrack`]: the step taken, where it led and what the
/// surface is there.
#[derive(Clone)]
struct Trial {
    step: Vec<f64>,
    molecule: Molecule,
    energy: f64,
    gradient: Vec<[f64; 3]>,
    /// The quadratic model's energy change for the step before any
    /// constraint correction.
    predicted: f64,
}

/// Displace along the model's direction, scaled by `scale` when the trust
/// radius is under its length, and evaluate the surface there.
fn take_trial<F>(
    ctx: &Ctx,
    molecule: &Molecule,
    model: &Model<'_>,
    scale: Option<f64>,
    constraints: &Constraints,
    energy_gradient: &F,
) -> Result<Trial>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let mut step = model.direction.to_vec();
    if let Some(scale) = scale {
        for s in &mut step {
            *s *= scale;
        }
    }
    let predicted = dot(model.internal, &step) + 0.5 * quadratic(model.conditioned, &step);
    // Back onto the constraint surface, and the step recorded is the
    // displacement actually taken, correction included: that is what BFGS
    // must pair with the gradient change it sees.
    let trial = constraints.enforce(&displace(molecule, &step)?)?;
    if !constraints.is_empty() {
        for (atom, (before, after)) in molecule.atoms.iter().zip(&trial.atoms).enumerate() {
            step[3 * atom] = after.position.x - before.position.x;
            step[3 * atom + 1] = after.position.y - before.position.y;
            step[3 * atom + 2] = after.position.z - before.position.z;
        }
    }
    let (energy, gradient) = energy_gradient(ctx, &trial)?;
    Ok(Trial {
        step,
        molecule: trial,
        energy,
        gradient,
        predicted,
    })
}

/// How far the energy at a converged point sits above the minimum.
///
/// `½ gᵀ H⁻¹ g`, evaluated by resolving the projected gradient onto the
/// eigenvectors of the conditioned Hessian rather than by inverting anything:
/// the sum is `Σ_k ½ c_k² / λ_k` with `c_k` the gradient's component along mode
/// `k`. That is the same decomposition the RFO step already needs, and it
/// avoids a solve against a matrix that BFGS may have made indefinite.
///
/// Modes with non-positive curvature are **skipped rather than included**. A
/// negative eigenvalue means the quadratic model says the energy decreases
/// without bound along that direction, which contributes a negative — and
/// arbitrarily large — amount to a quantity that is supposed to be a small
/// positive residue. The honest reading of a negative curvature at a converged
/// point is that the BFGS estimate is wrong there, not that the structure is a
/// saddle: a computed Hessian would be needed to claim the latter, and this
/// crate does not compute one.
fn residual_energy(
    ctx: &Ctx,
    modes: &RigidModes,
    hessian: &Matrix<f64>,
    gradient: &[f64],
) -> Result<f64> {
    let mut internal = gradient.to_vec();
    modes.purge(&mut internal);
    let conditioned = condition(&modes.projector(), hessian)?;
    let (values, vectors) = eigh(ctx, &conditioned)?;
    let mut total = 0.0;
    for (k, curvature) in values.iter().enumerate() {
        if *curvature <= 0.0 {
            continue;
        }
        let component: f64 = vectors
            .column(k)
            .iter()
            .zip(&internal)
            .map(|(v, g)| v * g)
            .sum();
        total += 0.5 * component * component / curvature;
    }
    Ok(total)
}

/// `P H P + floor·P + stiffness·(I − P)`.
///
/// Symmetrized explicitly at the end. The triple product is symmetric in exact
/// arithmetic and asymmetric by a few ulp in floating point, and [`eigh`]
/// refuses a matrix that is not symmetric to `1e-9` — a refusal that would be
/// correct about the input and useless about the cause.
fn condition(projector: &Matrix<f64>, hessian: &Matrix<f64>) -> Result<Matrix<f64>> {
    let n = projector.rows();
    let mut out = projector.matmul(hessian)?.matmul(projector)?;
    for i in 0..n {
        for j in 0..n {
            let p = projector.get(i, j);
            let identity = f64::from(u8::from(i == j));
            let value = out.get(i, j) + CURVATURE_FLOOR * p + RIGID_STIFFNESS * (identity - p);
            out.set(i, j, value);
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let mean = 0.5 * (out.get(i, j) + out.get(j, i));
            out.set(i, j, mean);
            out.set(j, i, mean);
        }
    }
    Ok(out)
}

/// The RFO step: lowest eigenvector of the augmented matrix, scaled so its last
/// component is one.
pub(crate) fn rfo_step(ctx: &Ctx, hessian: &Matrix<f64>, gradient: &[f64]) -> Result<Vec<f64>> {
    let n = gradient.len();
    let mut augmented = Matrix::zeros(n + 1, n + 1);
    for (i, component) in gradient.iter().enumerate() {
        for j in 0..n {
            augmented.set(i, j, hessian.get(i, j));
        }
        augmented.set(i, n, *component);
        augmented.set(n, i, *component);
    }
    let (_, vectors) = eigh(ctx, &augmented)?;
    // Ascending eigenvalues, so column zero is the lowest and the one RFO wants.
    // An eigenvector whose last component vanishes is an eigenvector of `H`
    // alone and describes no step; falling through to the next is the standard
    // handling and is reached when the gradient is orthogonal to the lowest
    // mode.
    for k in 0..=n {
        let column = vectors.column(k);
        let last = column[n];
        if last.abs() > LAST_COMPONENT_FLOOR {
            return Ok(column[..n].iter().map(|c| c / last).collect());
        }
    }
    Err(QError::Numeric {
        operation: "rfo step".into(),
        message: "no augmented eigenvector has a non-zero last component, so the \
                  rational-function model yields no step"
            .into(),
    })
}

/// BFGS update. Returns whether it was applied.
///
/// Skipped rather than damped when the step and the gradient change disagree
/// about curvature (`sᵀy ≤ 0`). Applying it there would make the Hessian
/// indefinite in a direction the surface says is not — RFO tolerates a genuinely
/// indefinite Hessian, which is the point of it, but an update that manufactures
/// one from noise is a different thing and there is nothing to be gained from
/// keeping it.
pub(crate) fn bfgs(hessian: &mut Matrix<f64>, step: &[f64], difference: &[f64]) -> bool {
    let n = step.len();
    let sy = dot(step, difference);
    if sy <= CURVATURE_GUARD * norm(step) * norm(difference) {
        return false;
    }
    let mut hs = vec![0.0; n];
    for (i, h) in hs.iter_mut().enumerate() {
        *h = (0..n).map(|j| hessian.get(i, j) * step[j]).sum();
    }
    let shs = dot(step, &hs);
    if shs <= 0.0 {
        return false;
    }
    for i in 0..n {
        for j in 0..n {
            let value =
                hessian.get(i, j) + difference[i] * difference[j] / sy - hs[i] * hs[j] / shs;
            hessian.set(i, j, value);
        }
    }
    true
}

/// A copy of the molecule displaced by a Cartesian step.
pub(crate) fn displace(molecule: &Molecule, step: &[f64]) -> Result<Molecule> {
    let mut atoms = Vec::with_capacity(molecule.atoms.len());
    for (i, atom) in molecule.atoms.iter().enumerate() {
        let position = Point::bohr(
            atom.position.x + step[3 * i],
            atom.position.y + step[3 * i + 1],
            atom.position.z + step[3 * i + 2],
        );
        // Checked here rather than left to the integrals. A non-finite
        // coordinate passes every comparison on its way down and returns as a
        // NaN energy, or worse a finite one; `Atom::new` makes the same check
        // for the readers and this is the path that does not go through one.
        if !(position.x.is_finite() && position.y.is_finite() && position.z.is_finite()) {
            return Err(QError::Numeric {
                operation: "optimization step".into(),
                message: format!("atom {i} was displaced to a non-finite position"),
            });
        }
        atoms.push(Atom {
            z: atom.z,
            position,
        });
    }
    Molecule::new(atoms, molecule.charge, molecule.multiplicity)
}

pub(crate) fn check_length(gradient: &[[f64; 3]], atoms: usize) -> Result<()> {
    if gradient.len() == atoms {
        return Ok(());
    }
    Err(QError::InvalidInput {
        field: "gradient".into(),
        message: format!(
            "the energy-and-gradient closure returned {} triples for {atoms} atoms",
            gradient.len()
        ),
    })
}

pub(crate) fn flatten(gradient: &[[f64; 3]]) -> Vec<f64> {
    gradient.iter().flat_map(|t| t.iter().copied()).collect()
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(crate) fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

pub(crate) fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

pub(crate) fn rms(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    (dot(v, v) / v.len() as f64).sqrt()
}

/// `sᵀ H s`.
pub(crate) fn quadratic(hessian: &Matrix<f64>, step: &[f64]) -> f64 {
    let n = step.len();
    (0..n)
        .map(|i| step[i] * (0..n).map(|j| hessian.get(i, j) * step[j]).sum::<f64>())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::Point;

    #[test]
    fn evaluation_bound_checks_settings_and_overflow() {
        let s = Settings::default();
        assert_eq!(
            s.maximum_energy_gradient_evaluations().unwrap(),
            1 + s.max_cycles * (MAX_REJECTIONS + 1)
        );
        for cycles in [0, usize::MAX] {
            assert!(
                Settings {
                    max_cycles: cycles,
                    ..s
                }
                .maximum_energy_gradient_evaluations()
                .is_err()
            );
        }
        assert!(
            Settings {
                max_force: f64::NAN,
                ..s
            }
            .maximum_energy_gradient_evaluations()
            .is_err()
        );
    }

    #[test]
    fn evaluation_bound_includes_every_rejected_trial_and_initial_state() {
        use std::cell::Cell;
        let start = molecule(&[("H", [0.0, 0.0, -1.0]), ("H", [0.0, 0.0, 1.0])]);
        // A trust radius under the step, and far enough above its floor that
        // five halvings stay above it: every retry is a shorter step, a new
        // geometry, and so an evaluation.
        let settings = Settings {
            max_cycles: 1,
            max_force: 1e-12,
            rms_force: 1e-12,
            trust_radius: 0.05,
            max_trust: 0.05,
            ..Default::default()
        };
        let calls = Cell::new(0usize);
        // Deliberately inconsistent synthetic callback: every proposed energy
        // rises while the supplied gradient predicts downhill motion. This
        // exercises the retry ceiling, not a physical potential surface.
        let result = run(&Ctx::new(), &start, settings, |_, _| {
            let index = calls.get();
            calls.set(index + 1);
            Ok((index as f64, vec![[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]))
        })
        .unwrap();
        assert!(!result.converged);
        assert_eq!(result.cycles.len(), settings.max_cycles);
        assert!(result.cycles.iter().all(|c| c.rejected == MAX_REJECTIONS));
        assert!(
            result
                .cycles
                .iter()
                .all(|c| c.evaluations == c.rejected + 1)
        );
        assert_eq!(
            calls.get(),
            settings.maximum_energy_gradient_evaluations().unwrap()
        );
    }

    /// A rejected step shorter than the trust radius is not shortened by
    /// halving the radius: the retry is the geometry already evaluated, and
    /// it is not evaluated again. The trajectory is the one the repeated
    /// evaluations gave — the same rejections, the same radius, the same
    /// accepted steps — for one callback a cycle instead of six.
    #[test]
    fn a_retry_at_the_same_geometry_is_not_evaluated_again() {
        use std::cell::RefCell;
        let start = molecule(&[("H", [0.0, 0.0, -1.0]), ("H", [0.0, 0.0, 1.0])]);
        let settings = Settings {
            max_cycles: 2,
            max_force: 1e-12,
            rms_force: 1e-12,
            trust_radius: 1e12,
            max_trust: 1e12,
            ..Default::default()
        };
        // Uphill wherever it is asked, by an amount fixed by the geometry: a
        // surface, unlike a counter, answers the same question the same way.
        let seen: RefCell<Vec<[f64; 2]>> = RefCell::new(Vec::new());
        let surface = |_: &Ctx, mol: &Molecule| {
            let z = [mol.atoms[0].position.z, mol.atoms[1].position.z];
            seen.borrow_mut().push(z);
            let stretch = z[1] - z[0] - 2.0;
            Ok((stretch.abs(), vec![[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]))
        };
        let result = run(&Ctx::new(), &start, settings, surface).unwrap();
        assert!(!result.converged);
        assert_eq!(result.cycles.len(), settings.max_cycles);
        assert!(result.cycles.iter().all(|c| c.rejected == MAX_REJECTIONS));
        // Each cycle says how many evaluations it made, which is what a
        // caller journalling its surface finds the accepted one by.
        assert!(result.cycles.iter().all(|c| c.evaluations == 1));
        let seen = seen.into_inner();
        // The start and one trial a cycle; no geometry asked twice.
        assert_eq!(seen.len(), 1 + settings.max_cycles);
        assert_eq!(
            seen.len(),
            1 + result.cycles.iter().map(|c| c.evaluations).sum::<usize>()
        );
        for (i, a) in seen.iter().enumerate() {
            for b in &seen[..i] {
                assert_ne!(
                    a.map(f64::to_bits),
                    b.map(f64::to_bits),
                    "a geometry was evaluated twice"
                );
            }
        }
        assert!(seen.len() < settings.maximum_energy_gradient_evaluations().unwrap());
    }

    /// A harmonic spring network: an energy surface whose minimum is known
    /// exactly and costs nothing to evaluate.
    ///
    /// This is the oracle the chemistry tests cannot be. On a real surface the
    /// only check available is "the gradient got small", which a subtly wrong
    /// step rule also satisfies — at a different structure. Here the answer is
    /// written down in advance: at the minimum every spring sits at its natural
    /// length, so the *geometry* can be asserted rather than a property of it.
    struct Springs {
        /// `(i, j, k, r0)`.
        bonds: Vec<(usize, usize, f64, f64)>,
    }

    impl Springs {
        fn evaluate(&self, mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
            let mut energy = 0.0;
            let mut gradient = vec![[0.0; 3]; mol.atoms.len()];
            for &(i, j, k, natural) in &self.bonds {
                let a = mol.atoms[i].position;
                let b = mol.atoms[j].position;
                let d = [b.x - a.x, b.y - a.y, b.z - a.z];
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                energy += 0.5 * k * (r - natural).powi(2);
                let scale = k * (r - natural) / r;
                for (axis, component) in d.iter().enumerate() {
                    gradient[j][axis] += scale * component;
                    gradient[i][axis] -= scale * component;
                }
            }
            (energy, gradient)
        }
    }

    fn molecule(atoms: &[(&str, [f64; 3])]) -> Molecule {
        Molecule::new(
            atoms
                .iter()
                .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
                .collect(),
            0,
            1,
        )
        .expect("molecule")
    }

    fn distance(mol: &Molecule, i: usize, j: usize) -> f64 {
        let a = mol.atoms[i].position;
        let b = mol.atoms[j].position;
        ((b.x - a.x).powi(2) + (b.y - a.y).powi(2) + (b.z - a.z).powi(2)).sqrt()
    }

    /// Two stiff bonds and one soft cross-term, which stands in for a bend.
    ///
    /// The spread matters more than the values. An earlier version used `0.3`
    /// for the cross-term, putting all three constants within a factor of two
    /// of unity — on which a unit Hessian is already a good guess, and
    /// `the_model_hessian_beats_a_unit_one` tied at six cycles and told nobody
    /// anything. Real molecules span two orders of magnitude between a bond
    /// stretch and a torsion, and an optimizer's starting Hessian earns its
    /// place across that spread or not at all.
    fn triangle() -> Springs {
        Springs {
            bonds: vec![(0, 1, 0.5, 1.8), (0, 2, 0.5, 1.8), (1, 2, 0.02, 2.9)],
        }
    }

    /// How far a bond may sit from its natural length at convergence.
    ///
    /// Derived rather than picked: the gradient contributed by a spring is
    /// `k(r − r₀)`, so a converged geometry with a largest force of
    /// `settings.max_force` has bonds within `max_force / k` of natural, and a
    /// soft spring is *entitled* to be looser than a stiff one. A single
    /// hard-coded tolerance would either fail the soft bond or be so loose it
    /// stopped testing the stiff ones.
    fn tolerance(force: f64, k: f64) -> f64 {
        2.0 * force / k
    }

    fn start() -> Molecule {
        molecule(&[
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 1.2, 1.0]),
            ("H", [0.0, -1.2, 1.0]),
        ])
    }

    /// The optimizer reaches the geometry the surface was built to have, not
    /// merely a geometry where the gradient is small.
    #[test]
    fn a_spring_network_converges_to_its_natural_lengths() {
        let ctx = Ctx::new();
        let springs = triangle();
        let result = run(&ctx, &start(), Settings::default(), |_, mol| {
            Ok(springs.evaluate(mol))
        })
        .expect("optimization");

        assert!(
            result.converged,
            "must converge: {:?}",
            result.cycles.last()
        );
        let allowed = Settings::default().max_force;
        for &(i, j, k, natural) in &springs.bonds {
            let reached = distance(&result.molecule, i, j);
            let bound = tolerance(allowed, k);
            assert!(
                (reached - natural).abs() < bound,
                "bond {i}-{j} reached {reached:.6}, natural length {natural},                  allowed {bound:.3e} for a spring of {k}"
            );
        }
    }

    /// Nothing in the answer may depend on where the molecule sits or how it is
    /// turned. This is the invariance test, and it is also what
    /// says the rigid-body projection is doing its job: without it the
    /// displacement criteria measure a step that is partly rotation, and two
    /// runs of the same problem take different numbers of cycles.
    #[test]
    fn a_translated_and_rotated_start_reaches_the_same_structure() {
        let ctx = Ctx::new();
        let springs = triangle();
        let settings = Settings::default();

        let plain = run(&ctx, &start(), settings, |_, mol| Ok(springs.evaluate(mol)))
            .expect("plain optimization");

        // 45 degrees about z, then a translation far from the origin.
        let (c, s) = (0.5_f64.sqrt(), 0.5_f64.sqrt());
        let moved: Vec<(&str, [f64; 3])> = start()
            .atoms
            .iter()
            .map(|a| {
                let p = a.position;
                (
                    "X",
                    [c * p.x - s * p.y + 7.0, s * p.x + c * p.y - 3.0, p.z + 11.0],
                )
            })
            .collect();
        let displaced = Molecule::new(
            moved
                .iter()
                .zip(start().atoms.iter())
                .map(|((_, p), original)| Atom {
                    z: original.z,
                    position: Point::bohr(p[0], p[1], p[2]),
                })
                .collect(),
            0,
            1,
        )
        .expect("displaced molecule");

        let shifted = run(&ctx, &displaced, settings, |_, mol| {
            Ok(springs.evaluate(mol))
        })
        .expect("shifted optimization");

        assert!(shifted.converged);
        for &(i, j, _, _) in &springs.bonds {
            let a = distance(&plain.molecule, i, j);
            let b = distance(&shifted.molecule, i, j);
            assert!(
                (a - b).abs() < 1e-6,
                "bond {i}-{j}: {a:.9} from the origin, {b:.9} after moving the start"
            );
        }
        assert_eq!(
            plain.cycles.len(),
            shifted.cycles.len(),
            "the same problem in a different frame must take the same number of cycles"
        );
    }

    /// The molecule must not drift while it optimizes. A step with a
    /// rigid-body component is not wrong in energy, which is exactly why it
    /// goes unnoticed — it shows up as a centroid that has wandered.
    #[test]
    fn the_centroid_does_not_move() {
        let ctx = Ctx::new();
        let springs = triangle();
        let before = start();
        let after = run(&ctx, &before, Settings::default(), |_, mol| {
            Ok(springs.evaluate(mol))
        })
        .expect("optimization")
        .molecule;

        let centroid = |m: &Molecule| {
            let n = m.atoms.len() as f64;
            [
                m.atoms.iter().map(|a| a.position.x).sum::<f64>() / n,
                m.atoms.iter().map(|a| a.position.y).sum::<f64>() / n,
                m.atoms.iter().map(|a| a.position.z).sum::<f64>() / n,
            ]
        };
        let (a, b) = (centroid(&before), centroid(&after));
        for axis in 0..3 {
            assert!(
                (a[axis] - b[axis]).abs() < 1e-9,
                "the centroid moved on axis {axis}: {:.3e}",
                (a[axis] - b[axis]).abs()
            );
        }
    }

    /// The path is the walk itself: the start, then the structure every
    /// accepted cycle reached, ending at the structure reported — and each
    /// point is the structure whose energy its cycle recorded, so a viewer
    /// animating the path and a plot of the cycle energies describe the same
    /// optimization.
    #[test]
    fn the_path_records_the_start_and_every_accepted_cycle() {
        let ctx = Ctx::new();
        let springs = triangle();
        let before = start();
        let optimized = run(&ctx, &before, Settings::default(), |_, mol| {
            Ok(springs.evaluate(mol))
        })
        .expect("optimization");
        assert!(
            !optimized.cycles.is_empty(),
            "the start must need cycles for the path to show anything"
        );
        assert_eq!(optimized.path.len(), optimized.cycles.len() + 1);
        assert_eq!(optimized.path[0], positions(&before));
        assert_eq!(optimized.path.last(), Some(&positions(&optimized.molecule)));
        for (point, cycle) in optimized.path[1..].iter().zip(&optimized.cycles) {
            let mut mol = before.clone();
            for (atom, p) in mol.atoms.iter_mut().zip(point) {
                atom.position.x = p[0];
                atom.position.y = p[1];
                atom.position.z = p[2];
            }
            let (energy, _) = springs.evaluate(&mol);
            assert_eq!(
                energy.to_bits(),
                cycle.energy.to_bits(),
                "a path point must be the structure its cycle's energy was taken at"
            );
        }
    }

    /// A structure handed in already converged costs one energy evaluation and
    /// no cycles at all.
    #[test]
    fn a_converged_structure_takes_no_cycles() {
        let ctx = Ctx::new();
        let springs = triangle();
        let optimized = run(&ctx, &start(), Settings::default(), |_, mol| {
            Ok(springs.evaluate(mol))
        })
        .expect("first pass")
        .molecule;

        let again = run(&ctx, &optimized, Settings::default(), |_, mol| {
            Ok(springs.evaluate(mol))
        })
        .expect("second pass");
        assert!(again.converged);
        assert!(
            again.cycles.is_empty(),
            "a converged start needs no cycles, took {}",
            again.cycles.len()
        );
    }

    /// The model Hessian is not decoration: it is worth measuring against the
    /// alternative, because "we guessed some force constants" is a claim and
    /// the step count is the evidence for it.
    ///
    /// Measured on this spring network: the model reaches the minimum in
    /// materially fewer cycles than a unit Hessian, which is what pays for the
    /// module.
    #[test]
    fn the_model_hessian_beats_a_unit_one() {
        let ctx = Ctx::new();
        let springs = triangle();
        let settings = Settings::default();

        let with_model = run(&ctx, &start(), settings, |_, mol| Ok(springs.evaluate(mol)))
            .expect("model")
            .cycles
            .len();
        let unit = Matrix::identity(3 * start().atoms.len());
        let with_unit = run_from(&ctx, &start(), settings, unit, |_, mol| {
            Ok(springs.evaluate(mol))
        })
        .expect("unit")
        .cycles
        .len();

        assert!(
            with_model < with_unit,
            "the model Hessian took {with_model} cycles and a unit one {with_unit}; \
             if this ever reverses the parameters in `model` are wrong, since that \
             measurement is the only evidence for them"
        );
    }

    /// Running out of cycles returns the geometry reached rather than an error.
    /// The trajectory is what a caller needs to decide whether to restart, and
    /// discarding it to raise an error throws away the only useful thing about
    /// a failed optimization. Saying so is the caller's job.
    #[test]
    fn exhausting_the_cycle_budget_is_reported_not_raised() {
        let ctx = Ctx::new();
        let springs = triangle();
        let settings = Settings {
            max_cycles: 1,
            ..Settings::default()
        };
        let result = run(&ctx, &start(), settings, |_, mol| Ok(springs.evaluate(mol)))
            .expect("a cycle limit is not an error");
        assert!(!result.converged);
        assert_eq!(result.cycles.len(), 1);
    }

    /// A single atom has no internal coordinate. It converges trivially rather
    /// than dividing by an empty subspace.
    #[test]
    fn a_lone_atom_is_already_converged() {
        let ctx = Ctx::new();
        let atom = molecule(&[("Ne", [1.0, 2.0, 3.0])]);
        let result = run(&ctx, &atom, Settings::default(), |_, mol| {
            Ok((0.0, vec![[0.0; 3]; mol.atoms.len()]))
        })
        .expect("optimization");
        assert!(result.converged);
        assert!(result.cycles.is_empty());
        assert_eq!(
            result.path,
            vec![vec![[1.0, 2.0, 3.0]]],
            "no cycle means a path of the start alone"
        );
    }

    /// A closure that returns the wrong number of triples is a programming
    /// error in the caller, and it is caught before the number reaches the
    /// arithmetic — where it would index out of bounds or, worse, not.
    #[test]
    fn a_mismatched_gradient_is_refused() {
        let ctx = Ctx::new();
        let error = run(&ctx, &start(), Settings::default(), |_, _| {
            Ok((0.0, vec![[0.0; 3]; 2]))
        })
        .expect_err("a two-atom gradient for a three-atom molecule must be refused");
        assert_eq!(error.code(), "INVALID_INPUT");
    }

    #[test]
    fn settings_that_cannot_describe_an_optimization_are_refused() {
        let bad = [
            Settings {
                max_cycles: 0,
                ..Settings::default()
            },
            Settings {
                max_force: 0.0,
                ..Settings::default()
            },
            Settings {
                trust_radius: 0.9,
                max_trust: 0.5,
                ..Settings::default()
            },
        ];
        for settings in bad {
            assert!(
                settings.validate().is_err(),
                "these settings must be refused: {settings:?}"
            );
        }
    }
}
