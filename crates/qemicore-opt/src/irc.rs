//! The intrinsic reaction coordinate: which minima does this saddle connect?
//!
//! # The question a transition state cannot answer about itself
//!
//! [`crate::saddle`] finds a first-order saddle, and [`crate::vibrations`]
//! confirms it is one. Neither says anything about *which reaction* it is the
//! transition state for. A saddle sits between two basins; nothing about its
//! geometry, its energy or its imaginary mode identifies them, and a barrier
//! height is only a barrier for a reaction somebody has verified.
//!
//! The IRC is that verification. It is the steepest-descent path in
//! mass-weighted coordinates, followed downhill from the saddle in both
//! directions along the transition vector — so the two structures it ends at are
//! the two minima the saddle connects.
//!
//! # Mass weighting is what makes it intrinsic
//!
//! In plain Cartesian coordinates "steepest descent" depends on the units of
//! each coordinate, and a path defined that way is an artefact of the axes. In
//! mass-weighted coordinates `q = √m·x` it is the classical trajectory of a
//! particle released at rest at the saddle with all kinetic energy removed at
//! every instant — a physically meaningful path, and the one every code and
//! every paper means by "IRC".
//!
//! # Gonzalez–Schlegel, not Euler
//!
//! Explicit steepest-descent stepping is the obvious integrator and it is bad:
//! it overshoots the valley floor and oscillates across it, so the path is only
//! as good as the step is small, and a small step means many gradients.
//!
//! Gonzalez and Schlegel's method takes a half-step of `s/2` along the gradient
//! to a **pivot**, then finds the point on the sphere of radius `s/2` about that
//! pivot which minimizes the energy. The constrained minimum is what keeps the
//! path on the valley floor rather than skidding across it.
//!
//! On a quadratic model of the surface that constrained minimization is one
//! scalar equation. In the eigenbasis of the Hessian, with curvatures `b_i`,
//! gradient components `F_i` and offsets `P_i` of the model's expansion point
//! from the pivot, the Lagrange condition `(H + λ)Δ = −(g + λP)` gives
//!
//! ```text
//! (P + Δ)_i = (b_i P_i − F_i) / (b_i + λ)
//! ```
//!
//! so the constraint is a single scalar equation in `λ`, whose left side is
//! monotone decreasing from infinity to zero over `λ > −b_min`: one
//! eigendecomposition and a bisection.
//!
//! # The predictor and the corrector
//!
//! That solve is exact for the model, not for the surface. Gonzalez and
//! Schlegel therefore iterate it: evaluate the gradient at the point found,
//! update the Hessian, expand about that point and solve again, until the
//! correction vanishes — which is when the *true* gradient there is parallel
//! to the radius from the pivot, the condition that makes the arc through the
//! pivot tangent to the path at both of its ends.
//!
//! This module does that by default. The first solve, from the model at the
//! step's start with the carried Hessian, is the **predictor**; then, up to
//! [`Corrector::max_iterations`] times, the solve is repeated about the last
//! point with its own evaluated gradient and a Bofill-updated Hessian, at one
//! gradient each, ending when a correction is shorter than
//! [`Corrector::tolerance`] times the arclength. A step whose corrections did
//! not get that short within the budget is counted in
//! [`Endpoint::corrector_unconverged`], and the point kept is the last one
//! evaluated.
//!
//! With [`Settings::corrector`] absent the step is the predictor alone: one
//! gradient, a point on the sphere, and Gonzalez and Schlegel's point exactly
//! where the surface is quadratic and the Hessian exact; elsewhere it is the
//! model's constrained minimum, not the surface's, and the path's accuracy
//! rests on the step length and on the Bofill Hessian. That was this
//! module's only step, and its default, until 2026-11-30, under the method's
//! name: on `H₃` at UHF/STO-3G it leaves 0.02 to 0.59 of the gradient across
//! the radius over the first five steps, where the corrector leaves `3e-6`.
//!
//! # Cost
//!
//! One Hessian at the saddle — `6N` gradient evaluations — plus one gradient per
//! step in each direction, and one more for every corrector iteration taken
//! ([`Endpoint::corrector_evaluations`] counts them; typically two or three a
//! step on a bending path, none on a straight one). The
//! Hessian is carried along the path by Bofill
//! updates rather than recomputed, for the same reason [`crate::saddle`] does:
//! recomputing would multiply the cost of every step by `6N`.
//! Optional periodic recomputation replaces that approximation with a fresh
//! finite-difference Hessian at the current point, for `6N` extra gradients.
//! Optional complete coverage fills missing samples after both paths finish,
//! including endpoints, at `6N` gradients per sample without changing either path.

use qemicore_common::ctx::{Ctx, Detail};
use qemicore_common::units::ELECTRON_MASSES_PER_U;
use qemicore_common::{QError, Result};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;
use qemicore_tensor::workspace::Reservation;

use crate::project::RigidModes;

/// Fraction of an eigenvector that must lie in the rigid-body subspace for the
/// mode to be excluded. See [`crate::vibrations`], which classifies the same way.
const RIGID_OVERLAP: f64 = 0.5;

/// Default arclength per step, in `√mₑ·a₀`.
///
/// The literature quotes IRC steps in `amu^½·bohr`, of which this is about
/// `0.12`. Qemicore uses electron masses, not atomic mass units, in its path
/// coordinates and reported accumulated lengths.
pub const ARCLENGTH: f64 = 5.0;

/// Default gradient norm at which the path is taken to have reached a basin, in
/// mass-weighted atomic units.
///
/// The endpoint is **near** a minimum, not at one: a steepest-descent path
/// approaches its limit asymptotically and never arrives. This is where
/// following it stops paying, not where the minimum is.
pub const GRADIENT_THRESHOLD: f64 = 1e-4;

/// Step ceiling per direction.
pub const MAX_STEPS: usize = 100;

/// How far below `−b_min` the bisection may not go, as a fraction of the
/// spread of curvatures.
const LAMBDA_MARGIN: f64 = 1e-9;

/// Bisection iterations for the constraint. Halving fifty times takes any
/// bracket below `1e-15` of its width.
const BISECTIONS: usize = 50;

/// Default length of a corrector displacement, as a fraction of the step's
/// arclength, below which the constrained minimum is taken as found.
pub const CORRECTOR_TOLERANCE: f64 = 1e-3;

/// Default ceiling on corrector iterations per path step.
pub const CORRECTOR_ITERATIONS: usize = 8;

/// Gonzalez and Schlegel's constrained optimization on the sphere about the
/// pivot, continued from the predictor (module documentation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Corrector {
    /// Corrector solves allowed per path step, each costing one gradient when
    /// its displacement is taken; at least one.
    pub max_iterations: usize,
    /// A corrector displacement shorter than this fraction of the arclength
    /// ends the step's iterations; in `(0, 1)`.
    pub tolerance: f64,
}

impl Default for Corrector {
    fn default() -> Self {
        Self {
            max_iterations: CORRECTOR_ITERATIONS,
            tolerance: CORRECTOR_TOLERANCE,
        }
    }
}

/// Where to follow the path from a saddle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// Along the transition vector as the eigensolver returns it.
    Forward,
    /// Against it.
    Reverse,
}

impl Direction {
    fn sign(self) -> f64 {
        match self {
            Self::Forward => 1.0,
            Self::Reverse => -1.0,
        }
    }
}

/// Periodic finite-difference Hessian rebuilding along a path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Recompute {
    /// Rebuild after this many path steps per branch, only if another step is needed.
    pub interval: usize,
    /// Cartesian finite-difference displacement, Bohr.
    pub step: f64,
}

/// Convergence and step control for a path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Step ceiling per direction.
    pub max_steps: usize,
    /// Arclength per step, in `√mₑ·a₀`.
    pub arclength: f64,
    /// Mass-weighted gradient norm at which to stop.
    pub gradient_threshold: f64,
    /// Gonzalez–Schlegel corrector iterations on each step's sphere, on by
    /// default; absent takes the predictor step on the local quadratic model
    /// alone.
    pub corrector: Option<Corrector>,
    /// Periodic native Hessian rebuilding; absent keeps Bofill updates only.
    pub recompute_hessian: Option<Recompute>,
    /// Retain the supplied Cartesian Hessian and actual periodic rebuilds.
    /// Does not add evaluations; without recomputation only the saddle is sampled.
    pub retain_hessians: bool,
    /// Fill missing Cartesian Hessians after both paths finish, at this Bohr
    /// displacement. Implies retention, adds 6N gradients per missing point,
    /// and never changes propagation. Existing samples are reused.
    pub complete_hessians: Option<f64>,
    /// Optional unconstrained RFO refinement after paths and Hessian completion.
    /// Refined structures are separate results, never trajectory replacements.
    pub endpoint_opt: Option<crate::rfo::Settings>,
    /// Verify converged refinements with a fresh Cartesian Hessian at this Bohr
    /// displacement. Requires endpoint_opt; adds 6N gradients per verified branch.
    pub endpoint_verify: Option<f64>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            max_steps: MAX_STEPS,
            arclength: ARCLENGTH,
            gradient_threshold: GRADIENT_THRESHOLD,
            corrector: Some(Corrector::default()),
            recompute_hessian: None,
            retain_hessians: false,
            complete_hessians: None,
            endpoint_opt: None,
            endpoint_verify: None,
        }
    }
}

impl Settings {
    /// Reject settings that cannot describe a path.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for a non-positive arclength or
    /// threshold, or a zero step budget.
    pub fn validate(&self) -> Result<()> {
        if let Some(step) = self.endpoint_verify
            && (self.endpoint_opt.is_none() || !step.is_finite() || step <= 0.0)
        {
            return Err(QError::InvalidInput {
                field: "irc.endpoint_verify".into(),
                message:
                    "endpoint refinement and a finite positive Hessian displacement are required"
                        .into(),
            });
        }
        if let Some(opt) = self.endpoint_opt {
            opt.validate()?;
        }
        if let Some(step) = self.complete_hessians
            && (!step.is_finite() || step <= 0.0)
        {
            return Err(QError::InvalidInput {
                field: "irc.complete_hessians".into(),
                message: "a finite positive Hessian displacement is required".into(),
            });
        }
        if let Some(c) = self.corrector
            && (c.max_iterations == 0 || !(c.tolerance > 0.0 && c.tolerance < 1.0))
        {
            return Err(QError::InvalidInput {
                field: "irc.corrector".into(),
                message: "at least one iteration and a tolerance in (0, 1) are required".into(),
            });
        }
        if let Some(r) = self.recompute_hessian
            && (r.interval == 0 || !r.step.is_finite() || r.step <= 0.0)
        {
            return Err(QError::InvalidInput {
                field: "irc.recompute_hessian".into(),
                message:
                    "a positive interval and finite positive Hessian displacement are required"
                        .into(),
            });
        }
        for (field, value) in [
            ("arclength", self.arclength),
            ("gradient_threshold", self.gradient_threshold),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(QError::InvalidInput {
                    field: format!("irc.{field}"),
                    message: format!("expected a positive finite value, got {value}"),
                });
            }
        }
        if self.max_steps == 0 {
            return Err(QError::InvalidInput {
                field: "irc.max_steps".into(),
                message: "a path needs at least one step".into(),
            });
        }
        Ok(())
    }
}

/// An evaluated point on one outward branch, in input atom order.
#[derive(Debug, Clone)]
pub struct PathPoint {
    /// Cartesian coordinates, Bohr.
    pub geometry: Vec<[f64; 3]>,
    /// Total energy, Hartree.
    pub energy: f64,
    /// Accumulated mass-weighted step length from the saddle, `√mₑ·a₀`.
    pub arclength: f64,
    /// Norm of the rigid-projected mass-weighted gradient, `Eh/(√mₑ·a₀)`.
    pub gradient_norm: f64,
    /// Cartesian energy gradient, Hartree/Bohr, in input atom/axis order.
    /// This is `dE/dx`, not force: neither mass-weighted nor rigid-projected.
    pub gradient: Vec<[f64; 3]>,
    /// Actual Cartesian Hessian at this geometry, Hartree/Bohr², when retained.
    /// Index `3 * atom + axis`, input order; neither mass-weighted nor projected.
    /// Only the supplied saddle Hessian and scheduled rebuilds are retained,
    /// never Bofill estimates. Completion can fill missing points and endpoints.
    pub hessian: Option<Matrix<f64>>,
}

/// Where one direction of the path ended.
#[derive(Debug, Clone)]
pub struct Endpoint {
    /// Fresh Hessian character at a converged refinement, when requested.
    pub refinement_verification: Option<RefinementVerification>,
    /// Optional separate RFO result. Convergence does not verify minimum character.
    pub refinement: Option<crate::rfo::Optimized>,
    /// Structure the path reached.
    pub molecule: Molecule,
    /// Energy there, Hartree.
    pub energy: f64,
    /// Steps taken.
    pub steps: usize,
    /// Path length travelled, in `√mₑ·a₀`.
    pub arclength: f64,
    /// Whether the gradient threshold was reached, after the path had left the
    /// saddle, rather than the step ceiling.
    ///
    /// `false` means the path was still descending when it ran out of budget, so
    /// the endpoint is somewhere on the way to a basin rather than in one — and
    /// the connectivity it appears to show is a guess.
    ///
    /// The gradient is small in a basin and small beside the saddle alike. A
    /// direction therefore counts as arrived only once its gradient has been
    /// above the threshold and has fallen back under it: a short first step lands
    /// where the gradient is still below the threshold, and that is the saddle
    /// region, not a minimum.
    pub reached_basin: bool,
    /// Starting saddle followed by every evaluated iterate, including this end.
    /// Length is `steps + 1`, even when the step ceiling prevents convergence.
    pub trajectory: Vec<PathPoint>,
    /// Fresh Hessians built after leaving the saddle; excludes the starting Hessian.
    pub hessian_recomputations: usize,
    /// Additional Hessians built after propagation to fill missing samples.
    /// Excludes the supplied saddle and in-path recomputations.
    pub hessian_completions: usize,
    /// Gradients spent on corrector iterations, beyond the one per step; zero
    /// without [`Settings::corrector`]. Their geometries are not path points.
    pub corrector_evaluations: usize,
    /// Steps whose corrector displacement was still above the tolerance when
    /// the iteration budget ran out; zero without [`Settings::corrector`].
    pub corrector_unconverged: usize,
}

/// Local curvature of a converged refinement, not a global-minimum guarantee.
#[derive(Debug, Clone, PartialEq)]
pub struct RefinementVerification {
    /// Negative non-rigid vibrational modes; zero is expected for a minimum.
    pub imaginary: usize,
    /// Up to three lowest non-rigid wavenumbers, cm^-1; imaginary ones negative.
    pub lowest_wavenumbers: Vec<f64>,
    /// Fresh finite-difference Hessian displacement, Bohr.
    pub step: f64,
}

/// Both directions of a reaction path.
#[derive(Debug, Clone)]
pub struct Irc {
    /// Downhill along the transition vector.
    pub forward: Endpoint,
    /// Downhill against it.
    pub reverse: Endpoint,
    /// Energy at the saddle the path started from, Hartree.
    pub transition_energy: f64,
    /// Wavenumber of the transition vector followed, cm⁻¹, reported negative.
    ///
    /// Carried because it identifies which mode the path descends. A structure
    /// with more than one imaginary mode is not a transition state, and the
    /// path from it descends only the softest — this is what says which.
    pub transition_wavenumber: f64,
}

impl Irc {
    /// Do the two directions end at distinguishable structures?
    ///
    /// The question the whole calculation exists to answer. A path whose two
    /// ends coincide has not connected two minima — it has slid off one side of
    /// the saddle and back, which happens when the starting structure was not a
    /// saddle at all or the transition vector was misidentified.
    #[must_use]
    pub fn endpoints_differ(&self, tolerance: f64) -> bool {
        self.forward
            .molecule
            .atoms
            .iter()
            .zip(&self.reverse.molecule.atoms)
            .any(|(a, b)| {
                let d = [
                    a.position.x - b.position.x,
                    a.position.y - b.position.y,
                    a.position.z - b.position.z,
                ];
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() > tolerance
            })
    }
}

/// Follow the reaction path downhill from a saddle, in both directions.
///
/// `hessian` is the Cartesian Hessian at `saddle`, as [`crate::hessian::build`]
/// returns it. The transition vector is taken from its lowest mass-weighted
/// eigenvalue, which is the mode a first-order saddle is unstable along.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for invalid settings, geometry or Hessian,
/// [`QError::Numeric`] for no unstable mode or invalid callback/numerical values,
/// and [`QError::MemoryExceeded`] when the retained paths and workspace exceed
/// the budget. Cancellation, callback, mass lookup and eigensolver errors
/// propagate. Failed runs return no partially successful trajectory.
pub fn run<F>(
    ctx: &Ctx,
    saddle: &Molecule,
    hessian: &Matrix<f64>,
    settings: Settings,
    energy_gradient: F,
) -> Result<Irc>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    settings.validate()?;
    let settings = Settings {
        retain_hessians: settings.retain_hessians || settings.complete_hessians.is_some(),
        ..settings
    };
    let _workspace = admit(ctx, saddle, hessian, settings)?;
    let atoms = saddle.atoms.len();
    let n = 3 * atoms;

    let stage = ctx.stage("irc");
    let ctx = &*stage;

    let mut roots = Vec::with_capacity(atoms);
    for atom in &saddle.atoms {
        roots.push((qemicore_mol::element::mass(atom.z)? * ELECTRON_MASSES_PER_U).sqrt());
    }
    let masses: Vec<f64> = roots.iter().map(|r| r * r).collect();
    let modes = RigidModes::mass_weighted(saddle, &masses);

    let weighted = mass_weight(hessian, &roots);
    let (curvature, vectors) = eigh(ctx, &project(&weighted, &modes)?)?;
    // The lowest non-rigid mode. A first-order saddle has exactly one negative
    // curvature and this is it; the caller is responsible for having checked
    // that, and `transition_wavenumber` is what lets them see it here.
    let unstable = (0..n)
        .find(|k| modes.rigid_fraction(vectors.column(*k)) <= RIGID_OVERLAP)
        .ok_or_else(|| QError::Numeric {
            operation: "irc".into(),
            message: "no non-rigid mode: there is no direction to descend".into(),
        })?;
    if curvature[unstable] >= 0.0 {
        return Err(QError::Numeric {
            operation: "irc".into(),
            message: format!(
                "the lowest curvature here is {:.3e} and not negative, so this is not a \
                 saddle and there is no reaction path to follow",
                curvature[unstable]
            ),
        });
    }
    let transition_wavenumber =
        -(-curvature[unstable]).sqrt() * qemicore_common::units::WAVENUMBERS_PER_HARTREE;
    let transition: Vec<f64> = vectors.column(unstable).to_vec();

    let (transition_energy, gradient) = evaluate(ctx, saddle, &energy_gradient)?;
    let mut start = point(
        saddle,
        transition_energy,
        0.0,
        &weight_gradient(&gradient, &roots, &modes),
        &gradient,
    )?;
    start.hessian = settings.retain_hessians.then(|| hessian.clone());
    let forward = descend(
        ctx,
        saddle,
        &weighted,
        &transition,
        &roots,
        &modes,
        settings,
        Direction::Forward,
        &start,
        &energy_gradient,
    )?;
    let reverse = descend(
        ctx,
        saddle,
        &weighted,
        &transition,
        &roots,
        &modes,
        settings,
        Direction::Reverse,
        &start,
        &energy_gradient,
    )?;

    complete(
        ctx,
        saddle,
        settings,
        Irc {
            forward,
            reverse,
            transition_energy,
            transition_wavenumber,
        },
        &energy_gradient,
    )
}

/// Complete samples, then refine endpoints separately after both paths finish.
fn complete<F>(
    ctx: &Ctx,
    saddle: &Molecule,
    settings: Settings,
    mut path: Irc,
    energy_gradient: &F,
) -> Result<Irc>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    if let Some(step) = settings.complete_hessians {
        for (name, end) in [
            ("hessian-completion-forward", &mut path.forward),
            ("hessian-completion-reverse", &mut path.reverse),
        ] {
            let stage = ctx.stage(name);
            let mut mol = saddle.clone();
            for point in &mut end.trajectory {
                stage.check_cancelled()?;
                if point.hessian.is_some() {
                    continue;
                }
                for (atom, xyz) in mol.atoms.iter_mut().zip(&point.geometry) {
                    atom.position = Point::bohr(xyz[0], xyz[1], xyz[2]);
                }
                point.hessian = Some(rebuild(&stage, &mol, step, energy_gradient)?);
                end.hessian_completions += 1;
            }
        }
    }
    if let Some(opt) = settings.endpoint_opt {
        for (name, end) in [
            ("refine-forward", &mut path.forward),
            ("refine-reverse", &mut path.reverse),
        ] {
            let stage = ctx.stage(name);
            stage.check_cancelled()?;
            end.refinement = Some(crate::rfo::run(&stage, &end.molecule, opt, |ctx, mol| {
                evaluate(ctx, mol, energy_gradient)
            })?);
        }
    }
    verify_refinements(ctx, &mut path, settings.endpoint_verify, energy_gradient)?;
    Ok(path)
}

/// Do not reuse path Hessians: refinements generally have different geometries.
fn verify_refinements<F>(
    ctx: &Ctx,
    path: &mut Irc,
    step: Option<f64>,
    energy_gradient: &F,
) -> Result<()>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let Some(step) = step else {
        return Ok(());
    };
    for (name, end) in [
        ("verify-forward", &mut path.forward),
        ("verify-reverse", &mut path.reverse),
    ] {
        ctx.check_cancelled()?;
        let Some(refined) = end.refinement.as_ref().filter(|r| r.converged) else {
            continue;
        };
        let stage = ctx.stage(name);
        let hessian = rebuild(&stage, &refined.molecule, step, energy_gradient)?;
        let modes = crate::vibrations::run(&stage, &refined.molecule, &hessian)?;
        end.refinement_verification = Some(RefinementVerification {
            imaginary: modes.imaginary,
            lowest_wavenumbers: modes.wavenumbers.into_iter().take(3).collect(),
            step,
        });
    }
    Ok(())
}

/// Extra dense optimizer workspace and both retained cycle histories.
fn refinement_bytes(atoms: usize, settings: Settings) -> Result<u64> {
    let Some(opt) = settings.endpoint_opt else {
        return Ok(0);
    };
    // Include minimum Vec capacity as well as geometric growth on both branches.
    (opt.max_cycles.max(4) as u64)
        .checked_mul(4 * size_of::<crate::rfo::Cycle>() as u64)
        .and_then(|v| {
            (atoms as u64)
                .checked_mul(atoms as u64)
                .and_then(|n| {
                    n.checked_mul(if settings.endpoint_verify.is_some() {
                        24 * 9 * 8
                    } else {
                        12 * 9 * 8
                    })
                })
                .and_then(|n| n.checked_add(v))
        })
        .and_then(|v| v.checked_add((atoms as u64).saturating_mul(288)))
        .ok_or_else(|| QError::InvalidInput {
            field: "irc.endpoint_opt.max_cycles".into(),
            message: "refinement workspace size overflow".into(),
        })
}

/// Admit both retained branches and conservative dense numerical workspace.
fn admit<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    hessian: &Matrix<f64>,
    settings: Settings,
) -> Result<Reservation<'a>> {
    ctx.check_cancelled()?;
    let atoms = mol.atoms.len();
    let n = 3 * atoms;
    if hessian.rows() != n || hessian.cols() != n {
        return Err(QError::InvalidInput {
            field: "hessian".into(),
            message: format!("expected {n}x{n} for {atoms} atoms"),
        });
    }
    if atoms == 0
        || mol.atoms.iter().any(|atom| {
            [atom.position.x, atom.position.y, atom.position.z]
                .iter()
                .any(|x| !x.is_finite())
        })
        || !hessian.all_finite()
        || !hessian.is_symmetric(1e-9)
    {
        return Err(QError::InvalidInput {
            field: "irc".into(),
            message: "a nonempty finite geometry and finite symmetric Hessian are required".into(),
        });
    }
    let overflow = || QError::InvalidInput {
        field: "irc.max_steps".into(),
        message: "trajectory/workspace size overflow".into(),
    };
    let points = settings.max_steps.checked_add(1).ok_or_else(overflow)?;
    let point_bytes = (atoms as u64)
        .checked_mul(48) // coordinates and Cartesian gradients
        .and_then(|v| v.checked_add(std::mem::size_of::<PathPoint>() as u64))
        .ok_or_else(overflow)?;
    let trajectory_bytes = (points as u64)
        .checked_mul(2)
        .and_then(|v| v.checked_add(1)) // shared starting point
        .and_then(|v| v.checked_mul(point_bytes))
        .ok_or_else(overflow)?;
    let retained_bytes = if settings.retain_hessians || settings.complete_hessians.is_some() {
        let rebuilds = settings
            .recompute_hessian
            .map_or(0, |r| (settings.max_steps - 1) / r.interval);
        let samples_after_start = if settings.complete_hessians.is_some() {
            settings.max_steps
        } else {
            rebuilds
        };
        // Both starts plus the shared start, and both branches' sampled points.
        // Include row metadata for the workflow's JSON matrix representation.
        let matrix_bytes = (n as u64)
            .checked_mul(n as u64)
            .and_then(|v| v.checked_mul(8))
            .and_then(|v| v.checked_add((n as u64) * size_of::<Vec<f64>>() as u64))
            .ok_or_else(overflow)?;
        (samples_after_start as u64)
            .checked_mul(2)
            .and_then(|v| v.checked_add(3))
            .and_then(|v| v.checked_mul(matrix_bytes))
            .ok_or_else(overflow)?
    } else {
        0
    };
    let refinement_bytes = refinement_bytes(atoms, settings)?;
    let bytes = (n as u64)
        .checked_mul(n as u64)
        .and_then(|v| v.checked_mul(12 * 8))
        .and_then(|v| v.checked_add((n as u64).saturating_mul(48 * 8)))
        .and_then(|v| v.checked_add(trajectory_bytes))
        .and_then(|v| v.checked_add(retained_bytes))
        .and_then(|v| v.checked_add(refinement_bytes))
        .ok_or_else(overflow)?;
    Reservation::new(ctx, bytes)
}

/// Validate a callback before weighting or retaining its values.
fn evaluate<F>(ctx: &Ctx, mol: &Molecule, energy_gradient: &F) -> Result<(f64, Vec<[f64; 3]>)>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    ctx.check_cancelled()?;
    let (energy, gradient) = energy_gradient(ctx, mol)?;
    ctx.check_cancelled()?;
    if !energy.is_finite()
        || gradient.len() != mol.atoms.len()
        || gradient.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(QError::Numeric {
            operation: "irc".into(),
            message: "expected a finite energy and one finite Cartesian gradient per atom".into(),
        });
    }
    Ok((energy, gradient))
}

fn point(
    mol: &Molecule,
    energy: f64,
    arclength: f64,
    weighted_gradient: &[f64],
    gradient: &[[f64; 3]],
) -> Result<PathPoint> {
    let gradient_norm = norm(weighted_gradient);
    if !arclength.is_finite() || !gradient_norm.is_finite() {
        return Err(QError::Numeric {
            operation: "irc".into(),
            message: "non-finite accumulated length or projected gradient norm".into(),
        });
    }
    Ok(PathPoint {
        geometry: mol
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect(),
        energy,
        arclength,
        gradient_norm,
        gradient: gradient.to_vec(),
        hessian: None,
    })
}

/// Rebuild at an actual path point; displaced stencil evaluations are not path points.
fn refresh<F>(
    ctx: &Ctx,
    mol: &Molecule,
    step: f64,
    roots: &[f64],
    energy_gradient: &F,
) -> Result<(Matrix<f64>, Matrix<f64>)>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let cartesian = rebuild(ctx, mol, step, energy_gradient)?;
    let weighted = mass_weight(&cartesian, roots);
    if !weighted.all_finite() {
        return Err(QError::Numeric {
            operation: "irc".into(),
            message: "non-finite recomputed Hessian".into(),
        });
    }
    Ok((weighted, cartesian))
}

/// Fresh, finite Cartesian curvature; shared by propagation and output sampling.
fn rebuild<F>(ctx: &Ctx, mol: &Molecule, step: f64, energy_gradient: &F) -> Result<Matrix<f64>>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let hessian = crate::hessian::build(ctx, mol, step, |ctx, moved| {
        evaluate(ctx, moved, energy_gradient)
    })?;
    if !hessian.matrix.all_finite() {
        return Err(QError::Numeric {
            operation: "irc".into(),
            message: "non-finite Cartesian Hessian".into(),
        });
    }
    Ok(hessian.matrix)
}

/// Follow the path in one direction.
#[allow(clippy::too_many_arguments)]
fn descend<F>(
    ctx: &Ctx,
    saddle: &Molecule,
    hessian: &Matrix<f64>,
    transition: &[f64],
    roots: &[f64],
    modes: &RigidModes,
    settings: Settings,
    direction: Direction,
    start: &PathPoint,
    energy_gradient: &F,
) -> Result<Endpoint>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    // The first step cannot be a steepest descent: the gradient at a saddle is
    // zero and names no direction. It is a displacement along the transition
    // vector instead, which is the only direction that leaves the saddle
    // downhill.
    let mut weighted_hessian = hessian.clone();
    let mut step: Vec<f64> = transition
        .iter()
        .map(|t| direction.sign() * settings.arclength * t)
        .collect();

    let mut molecule = unweight(saddle, &step, roots)?;
    let (mut energy, mut gradient) = evaluate(ctx, &molecule, energy_gradient)?;
    let mut weighted_gradient = weight_gradient(&gradient, roots, modes);
    let mut travelled = settings.arclength;
    let mut steps = 1;
    // Below the threshold right after the first step is still the saddle region,
    // where the gradient grows from zero; a basin is where it has fallen back.
    let mut left_saddle = norm(&weighted_gradient) > settings.gradient_threshold;
    let mut reached_basin = false;
    let mut trajectory = Vec::with_capacity(settings.max_steps + 1);
    let mut hessian_recomputations = 0;
    let mut corrector_evaluations = 0;
    let mut corrector_unconverged = 0;
    trajectory.push(start.clone());
    trajectory.push(point(
        &molecule,
        energy,
        travelled,
        &weighted_gradient,
        &gradient,
    )?);

    while !reached_basin && steps < settings.max_steps {
        ctx.check_cancelled()?;
        if let Some(r) = settings.recompute_hessian
            && steps % r.interval == 0
        {
            let (weighted, cartesian) = refresh(ctx, &molecule, r.step, roots, energy_gradient)?;
            weighted_hessian = weighted;
            if settings.retain_hessians {
                trajectory.last_mut().expect("current path point").hessian = Some(cartesian);
            }
            hessian_recomputations += 1;
        }
        let (trial, spent, unconverged) = advance(
            ctx,
            &molecule,
            &weighted_gradient,
            &mut weighted_hessian,
            roots,
            modes,
            settings,
            energy_gradient,
        )?;
        corrector_evaluations += spent;
        corrector_unconverged += usize::from(unconverged);

        step = trial.displacement;
        molecule = trial.molecule;
        energy = trial.energy;
        gradient = trial.gradient;
        weighted_gradient = trial.weighted;
        travelled += norm(&step);
        steps += 1;
        let below = norm(&weighted_gradient) <= settings.gradient_threshold;
        left_saddle |= !below;
        reached_basin = left_saddle && below;
        trajectory.push(point(
            &molecule,
            energy,
            travelled,
            &weighted_gradient,
            &gradient,
        )?);

        ctx.partial(
            Some(u64::try_from(steps).unwrap_or(u64::MAX)),
            Some(energy),
            None,
            Detail::OptCycle {
                energy,
                max_force: gradient
                    .iter()
                    .flat_map(|t| t.iter())
                    .fold(0.0_f64, |m, c| m.max(c.abs())),
                max_displacement: norm(&step),
            },
        );
    }

    Ok(Endpoint {
        refinement_verification: None,
        refinement: None,
        molecule,
        energy,
        steps,
        arclength: travelled,
        reached_basin,
        trajectory,
        hessian_recomputations,
        hessian_completions: 0,
        corrector_evaluations,
        corrector_unconverged,
    })
}

/// One path step from a point with mass-weighted gradient `gradient`: the
/// predictor, its evaluation and Hessian update, and the corrector when asked
/// for. Returns the point reached, the corrector gradients spent, and whether
/// a requested corrector ran out of iterations above its tolerance.
#[allow(clippy::too_many_arguments)]
fn advance<F>(
    ctx: &Ctx,
    start: &Molecule,
    gradient: &[f64],
    hessian: &mut Matrix<f64>,
    roots: &[f64],
    modes: &RigidModes,
    settings: Settings,
    energy_gradient: &F,
) -> Result<(Trial, usize, bool)>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let predicted = gonzalez_schlegel(ctx, hessian, gradient, modes, settings.arclength)?;
    let mut trial = Trial::evaluate(ctx, start, predicted, roots, modes, energy_gradient)?;

    // Bofill rather than BFGS, for the reason `saddle` records: the Hessian
    // along a reaction path is indefinite near the saddle it started from,
    // and an update that forces definiteness would misdescribe it.
    let difference: Vec<f64> = trial
        .weighted
        .iter()
        .zip(gradient)
        .map(|(a, b)| a - b)
        .collect();
    crate::saddle::bofill(hessian, &trial.displacement, &difference);

    // Gonzalez and Schlegel's iterations, unless the settings ask for the
    // predictor alone.
    if let Some(corrector) = settings.corrector
        && norm(gradient) > f64::MIN_POSITIVE
    {
        let (spent, converged) = correct(
            ctx,
            start,
            gradient,
            hessian,
            &mut trial,
            roots,
            modes,
            settings.arclength,
            corrector,
            energy_gradient,
        )?;
        return Ok((trial, spent, !converged));
    }
    Ok((trial, 0, false))
}

/// A point evaluated within one path step.
struct Trial {
    /// Mass-weighted displacement from the step's start.
    displacement: Vec<f64>,
    /// The structure there.
    molecule: Molecule,
    /// Its energy, Hartree.
    energy: f64,
    /// Its Cartesian gradient.
    gradient: Vec<[f64; 3]>,
    /// Its mass-weighted gradient with rigid-body motion projected out.
    weighted: Vec<f64>,
}

impl Trial {
    /// Displace `start` and evaluate there: one gradient.
    fn evaluate<F>(
        ctx: &Ctx,
        start: &Molecule,
        displacement: Vec<f64>,
        roots: &[f64],
        modes: &RigidModes,
        energy_gradient: &F,
    ) -> Result<Self>
    where
        F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
    {
        let molecule = unweight(start, &displacement, roots)?;
        let (energy, gradient) = evaluate(ctx, &molecule, energy_gradient)?;
        let weighted = weight_gradient(&gradient, roots, modes);
        Ok(Self {
            displacement,
            molecule,
            energy,
            gradient,
            weighted,
        })
    }
}

/// Gonzalez and Schlegel's iterations on one step's sphere: the constrained
/// solve about the point last evaluated, with its own gradient and a
/// Bofill-updated Hessian, until a solve moves that point by less than the
/// tolerance — the true gradient is then along the radius from the pivot.
///
/// `trial` enters as the predictor's point and leaves as the last point
/// evaluated. Returns the gradients spent and whether a solve fell below the
/// tolerance within the budget.
#[allow(clippy::too_many_arguments)]
fn correct<F>(
    ctx: &Ctx,
    start: &Molecule,
    start_gradient: &[f64],
    hessian: &mut Matrix<f64>,
    trial: &mut Trial,
    roots: &[f64],
    modes: &RigidModes,
    arclength: f64,
    corrector: Corrector,
    energy_gradient: &F,
) -> Result<(usize, bool)>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    // The pivot sits a half-step downhill of the step's start; this is the
    // vector from it back to that start.
    let radius = 0.5 * arclength;
    let magnitude = norm(start_gradient);
    let pivot_offset: Vec<f64> = start_gradient
        .iter()
        .map(|g| radius * g / magnitude)
        .collect();
    let mut spent = 0;
    for _ in 0..corrector.max_iterations {
        ctx.check_cancelled()?;
        let offset: Vec<f64> = pivot_offset
            .iter()
            .zip(&trial.displacement)
            .map(|(p, d)| p + d)
            .collect();
        let correction =
            constrained_minimum(ctx, hessian, &trial.weighted, &offset, modes, radius)?;
        if norm(&correction) <= corrector.tolerance * arclength {
            return Ok((spent, true));
        }
        let displacement: Vec<f64> = trial
            .displacement
            .iter()
            .zip(&correction)
            .map(|(d, c)| d + c)
            .collect();
        let next = Trial::evaluate(ctx, start, displacement, roots, modes, energy_gradient)?;
        spent += 1;
        let difference: Vec<f64> = next
            .weighted
            .iter()
            .zip(&trial.weighted)
            .map(|(a, b)| a - b)
            .collect();
        crate::saddle::bofill(hessian, &correction, &difference);
        *trial = next;
    }
    Ok((spent, false))
}

/// The predictor of a Gonzalez–Schlegel step: half-step to a pivot, then the
/// constrained minimum, on the sphere about it, of the quadratic model at the
/// step's start.
fn gonzalez_schlegel(
    ctx: &Ctx,
    hessian: &Matrix<f64>,
    gradient: &[f64],
    modes: &RigidModes,
    arclength: f64,
) -> Result<Vec<f64>> {
    let radius = 0.5 * arclength;
    let magnitude = norm(gradient);
    if magnitude <= f64::MIN_POSITIVE {
        return Ok(vec![0.0; gradient.len()]);
    }
    // The pivot sits a half-step downhill; `P` is the vector from it back to
    // here, which is what the constraint is written about.
    let pivot_offset: Vec<f64> = gradient.iter().map(|g| radius * g / magnitude).collect();
    constrained_minimum(ctx, hessian, gradient, &pivot_offset, modes, radius)
}

/// The displacement from a point at `pivot_offset` from the pivot, with
/// gradient `gradient` there, to the minimum of the quadratic model about
/// that point on the sphere of `radius` about the pivot.
fn constrained_minimum(
    ctx: &Ctx,
    hessian: &Matrix<f64>,
    gradient: &[f64],
    pivot_offset: &[f64],
    modes: &RigidModes,
    radius: f64,
) -> Result<Vec<f64>> {
    let n = gradient.len();
    let (curvature, vectors) = eigh(ctx, &project(hessian, modes)?)?;
    let usable: Vec<usize> = (0..n)
        .filter(|k| modes.rigid_fraction(vectors.column(*k)) <= RIGID_OVERLAP)
        .collect();

    // `(P + Δ)_i = (b_i P_i − F_i)/(b_i + λ)`, so the constraint is a scalar
    // equation whose left side falls monotonically from infinity to zero as λ
    // rises above `−b_min`. Bisection on a monotone function needs no
    // safeguards.
    let numerator: Vec<f64> = usable
        .iter()
        .map(|&k| {
            let column = vectors.column(k);
            let f: f64 = column.iter().zip(gradient).map(|(v, g)| v * g).sum();
            let p: f64 = column.iter().zip(pivot_offset).map(|(v, o)| v * o).sum();
            curvature[k] * p - f
        })
        .collect();
    let curvatures: Vec<f64> = usable.iter().map(|&k| curvature[k]).collect();

    let distance = |lambda: f64| -> f64 {
        numerator
            .iter()
            .zip(&curvatures)
            .map(|(num, b)| {
                let denominator = b + lambda;
                (num / denominator).powi(2)
            })
            .sum::<f64>()
            .sqrt()
    };

    let lowest = curvatures.iter().copied().fold(f64::INFINITY, f64::min);
    let spread = curvatures
        .iter()
        .copied()
        .fold(0.0_f64, |m, b| m.max(b.abs()))
        .max(1.0);
    let mut low = -lowest + LAMBDA_MARGIN * spread;
    let mut high = low.max(0.0) + spread;
    while distance(high) > radius {
        high = 2.0 * high + spread;
    }
    for _ in 0..BISECTIONS {
        let middle = 0.5 * (low + high);
        if distance(middle) > radius {
            low = middle;
        } else {
            high = middle;
        }
    }
    let lambda = 0.5 * (low + high);

    // Back to Cartesians: Δ = (P + Δ) − P, assembled from the eigenvectors.
    let mut step = vec![0.0; n];
    for ((&k, num), b) in usable.iter().zip(&numerator).zip(&curvatures) {
        let amplitude = num / (b + lambda);
        if amplitude == 0.0 {
            continue;
        }
        let column = vectors.column(k);
        for (s, v) in step.iter_mut().zip(column) {
            *s += amplitude * v;
        }
    }
    for (s, p) in step.iter_mut().zip(pivot_offset) {
        *s -= p;
    }
    modes.purge(&mut step);
    Ok(step)
}

/// `P H P`, symmetrized, with the rigid-body modes annihilated.
fn project(hessian: &Matrix<f64>, modes: &RigidModes) -> Result<Matrix<f64>> {
    let projector = modes.projector();
    let mut out = projector.matmul(hessian)?.matmul(&projector)?;
    for i in 0..out.rows() {
        for j in (i + 1)..out.cols() {
            let mean = 0.5 * (out.get(i, j) + out.get(j, i));
            out.set(i, j, mean);
            out.set(j, i, mean);
        }
    }
    Ok(out)
}

/// `H̃_ij = H_ij / √(m_i m_j)`.
fn mass_weight(hessian: &Matrix<f64>, roots: &[f64]) -> Matrix<f64> {
    let n = hessian.rows();
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out.set(i, j, hessian.get(i, j) / (roots[i / 3] * roots[j / 3]));
        }
    }
    out
}

/// `g̃_i = g_i / √m_i`, with rigid-body motion projected out.
fn weight_gradient(gradient: &[[f64; 3]], roots: &[f64], modes: &RigidModes) -> Vec<f64> {
    let mut out: Vec<f64> = gradient
        .iter()
        .enumerate()
        .flat_map(|(atom, triple)| triple.iter().map(move |g| g / roots[atom]))
        .collect();
    modes.purge(&mut out);
    out
}

/// Apply a mass-weighted displacement to a structure, in Cartesians.
fn unweight(molecule: &Molecule, step: &[f64], roots: &[f64]) -> Result<Molecule> {
    let mut atoms = Vec::with_capacity(molecule.atoms.len());
    for (i, source) in molecule.atoms.iter().enumerate() {
        let position = Point::bohr(
            source.position.x + step[3 * i] / roots[i],
            source.position.y + step[3 * i + 1] / roots[i],
            source.position.z + step[3 * i + 2] / roots[i],
        );
        if !(position.x.is_finite() && position.y.is_finite() && position.z.is_finite()) {
            return Err(QError::Numeric {
                operation: "irc step".into(),
                message: format!("atom {i} was displaced to a non-finite position"),
            });
        }
        atoms.push(Atom {
            z: source.z,
            position,
        });
    }
    Molecule::new(atoms, molecule.charge, molecule.multiplicity)
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same double well the saddle search is tested on: three atoms in a
    /// line with a symmetric transition state and a minimum either side.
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

    fn surface() -> Transfer {
        Transfer {
            k: 0.5,
            coupling: 0.4,
            quartic: 0.05,
            natural: 1.8,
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
            2,
        )
        .expect("chain")
    }

    /// The exact saddle of the surface above: both bonds at their natural
    /// length.
    fn exact_saddle() -> Molecule {
        chain([0.0, 1.8, 3.6])
    }

    fn path(settings: Settings) -> Irc {
        let ctx = Ctx::new();
        let s = surface();
        let saddle = exact_saddle();
        let hessian = crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(s.evaluate(m)))
            .expect("hessian")
            .matrix;
        run(&ctx, &saddle, &hessian, settings, |_, m| Ok(s.evaluate(m))).expect("irc")
    }

    #[test]
    fn refresh_schedule_uses_current_geometry_and_excludes_stencils_from_trajectory() {
        let ctx = Ctx::new();
        let saddle = exact_saddle();
        let s = surface();
        let h = crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(s.evaluate(m))).unwrap();
        for interval in [1, 2, 8] {
            for max_steps in [1, 5] {
                let settings = Settings {
                    max_steps,
                    gradient_threshold: 1e-20,
                    recompute_hessian: Some(Recompute {
                        interval,
                        step: 0.002,
                    }),
                    ..Settings::default()
                };
                let calls = std::cell::RefCell::new(Vec::new());
                let result = run(&ctx, &saddle, &h.matrix, settings, |_, mol| {
                    calls.borrow_mut().push(
                        mol.atoms
                            .iter()
                            .map(|a| [a.position.x, a.position.y, a.position.z])
                            .collect::<Vec<_>>(),
                    );
                    Ok(s.evaluate(mol))
                })
                .unwrap();
                let calls = calls.into_inner();
                let mut cursor = 1; // The saddle is evaluated once, not once per branch.
                for end in [&result.forward, &result.reverse] {
                    assert_eq!(end.steps, max_steps);
                    assert_eq!(end.hessian_recomputations, (max_steps - 1) / interval);
                    assert_eq!(end.trajectory.len(), max_steps + 1);
                    assert_eq!(calls[0], end.trajectory[0].geometry);
                    assert_eq!(calls[cursor], end.trajectory[1].geometry);
                    cursor += 1;
                    for step in 1..max_steps {
                        if step % interval == 0 {
                            for coordinate in 0..9 {
                                for sign in [1.0, -1.0] {
                                    let mut expected = end.trajectory[step].geometry.clone();
                                    expected[coordinate / 3][coordinate % 3] += sign * 0.002;
                                    assert_eq!(calls[cursor], expected);
                                    cursor += 1;
                                }
                            }
                        }
                        assert_eq!(calls[cursor], end.trajectory[step + 1].geometry);
                        cursor += 1;
                    }
                }
                assert_eq!(cursor, calls.len());
            }
        }
    }

    #[test]
    fn refreshed_paths_converge_without_rebuilding_after_convergence() {
        let original = path(Settings::default());
        let refreshed = path(Settings {
            recompute_hessian: Some(Recompute {
                interval: 1,
                step: 1e-3,
            }),
            ..Settings::default()
        });
        for (before, after) in [
            (original.forward, refreshed.forward),
            (original.reverse, refreshed.reverse),
        ] {
            assert!(after.reached_basin);
            assert_ne!(
                after.trajectory[2].geometry, before.trajectory[2].geometry,
                "a fresh Hessian must actually replace the Bofill estimate"
            );
            assert_eq!(after.hessian_recomputations, after.steps - 1);
            assert!((after.energy - before.energy).abs() < 1e-4);
            assert!(after.trajectory.last().unwrap().gradient_norm <= GRADIENT_THRESHOLD);
        }
    }

    #[test]
    fn refresh_refusals_and_stencil_failures_are_propagated() {
        let ctx = Ctx::new();
        let saddle = exact_saddle();
        let s = surface();
        let h = crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(s.evaluate(m))).unwrap();
        for (interval, step) in [
            (0, 0.002),
            (1, 0.0),
            (1, -0.1),
            (1, f64::NAN),
            (1, f64::INFINITY),
        ] {
            let settings = Settings {
                recompute_hessian: Some(Recompute { interval, step }),
                ..Settings::default()
            };
            assert_eq!(
                run(&ctx, &saddle, &h.matrix, settings, |_, _| panic!(
                    "invalid settings"
                ))
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
        }
        for kind in 0..3 {
            let ctx = Ctx::new();
            let calls = std::cell::Cell::new(0);
            let settings = Settings {
                max_steps: 10_000,
                recompute_hessian: Some(Recompute {
                    interval: 1,
                    step: 0.002,
                }),
                ..Settings::default()
            };
            let error = run(&ctx, &saddle, &h.matrix, settings, |ctx, mol| {
                calls.set(calls.get() + 1);
                let (energy, mut gradient) = s.evaluate(mol);
                if calls.get() == 3 {
                    // First displaced geometry of the first refresh.
                    match kind {
                        0 => gradient[0][0] = f64::NAN,
                        1 => {
                            gradient.pop();
                        }
                        _ => ctx.cancel_token().cancel(),
                    }
                }
                Ok((energy, gradient))
            })
            .unwrap_err();
            assert_eq!(
                error.code(),
                if kind == 2 { "CANCELLED" } else { "NUMERIC" }
            );
            assert_eq!(calls.get(), 3);
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn retained_hessians_are_exact_cartesian_samples_without_extra_work() {
        let ctx = Ctx::new();
        let mut saddle = exact_saddle();
        // Unequal masses expose accidental weighting in the retained matrix.
        saddle.atoms[1].z = 2;
        saddle.multiplicity = 1;
        let s = surface();
        let h = crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(s.evaluate(m))).unwrap();
        for (interval, max_steps) in [(None, 5), (Some(1), 1), (Some(2), 5), (Some(1), 100)] {
            let settings = Settings {
                max_steps,
                recompute_hessian: interval.map(|interval| Recompute {
                    interval,
                    step: 0.002,
                }),
                ..Settings::default()
            };
            let calls = std::cell::Cell::new(0);
            let evaluate = |_: &Ctx, mol: &Molecule| {
                calls.set(calls.get() + 1);
                Ok(s.evaluate(mol))
            };
            let plain = run(&ctx, &saddle, &h.matrix, settings, evaluate).unwrap();
            let expected_calls = calls.replace(0);
            let retained = run(
                &ctx,
                &saddle,
                &h.matrix,
                Settings {
                    retain_hessians: true,
                    ..settings
                },
                evaluate,
            )
            .unwrap();
            assert_eq!(calls.get(), expected_calls);
            for (before, after) in [
                (&plain.forward, &retained.forward),
                (&plain.reverse, &retained.reverse),
            ] {
                assert_eq!(before.steps, after.steps);
                assert_eq!(before.reached_basin, after.reached_basin);
                assert_eq!(before.hessian_recomputations, after.hessian_recomputations);
                let count = after
                    .trajectory
                    .iter()
                    .filter(|p| p.hessian.is_some())
                    .count();
                assert_eq!(count, 1 + after.hessian_recomputations);
                for (index, (a, b)) in before.trajectory.iter().zip(&after.trajectory).enumerate() {
                    assert!(a.hessian.is_none());
                    assert_eq!(a.geometry, b.geometry);
                    assert_eq!(a.gradient, b.gradient);
                    assert_eq!(
                        [a.energy, a.arclength, a.gradient_norm].map(f64::to_bits),
                        [b.energy, b.arclength, b.gradient_norm].map(f64::to_bits)
                    );
                    let sampled = index == 0
                        || (index < after.steps && interval.is_some_and(|n| index % n == 0));
                    assert_eq!(b.hessian.is_some(), sampled);
                    if let Some(actual) = &b.hessian {
                        if index == 0 {
                            assert_eq!(actual, &h.matrix);
                        } else {
                            let mut moved = saddle.clone();
                            for (atom, xyz) in moved.atoms.iter_mut().zip(&b.geometry) {
                                atom.position = Point::bohr(xyz[0], xyz[1], xyz[2]);
                            }
                            let expected =
                                crate::hessian::build(
                                    &ctx,
                                    &moved,
                                    0.002,
                                    |_, m| Ok(s.evaluate(m)),
                                )
                                .unwrap();
                            assert_eq!(actual, &expected.matrix);
                        }
                    }
                }
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn complete_hessians_preserve_paths_and_reuse_existing_samples() {
        let ctx = Ctx::new();
        let mut saddle = exact_saddle();
        saddle.atoms[1].z = 2;
        saddle.multiplicity = 1;
        let s = surface();
        let h = crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(s.evaluate(m))).unwrap();
        for (interval, max_steps) in [(None, 5), (Some(1), 1), (Some(2), 5), (Some(1), 100)] {
            let settings = Settings {
                max_steps,
                retain_hessians: true,
                recompute_hessian: interval.map(|interval| Recompute {
                    interval,
                    step: 0.002,
                }),
                ..Settings::default()
            };
            let calls = std::cell::RefCell::new(Vec::new());
            let evaluate = |_: &Ctx, mol: &Molecule| {
                calls.borrow_mut().push(
                    mol.atoms
                        .iter()
                        .map(|a| [a.position.x, a.position.y, a.position.z])
                        .collect::<Vec<_>>(),
                );
                Ok(s.evaluate(mol))
            };
            let plain = run(&ctx, &saddle, &h.matrix, settings, evaluate).unwrap();
            let propagation = calls.replace(Vec::new());
            let filled = run(
                &ctx,
                &saddle,
                &h.matrix,
                Settings {
                    retain_hessians: false, // Completion implies retention for Rust callers too.
                    complete_hessians: Some(0.002),
                    ..settings
                },
                evaluate,
            )
            .unwrap();
            let calls = calls.into_inner();
            assert_eq!(&calls[..propagation.len()], propagation);
            let extra = filled.forward.hessian_completions + filled.reverse.hessian_completions;
            assert_eq!(calls.len(), propagation.len() + 18 * extra);
            let mut stencil = propagation.len();
            assert_eq!(
                [plain.transition_energy, plain.transition_wavenumber].map(f64::to_bits),
                [filled.transition_energy, filled.transition_wavenumber].map(f64::to_bits)
            );
            for (before, after) in [
                (&plain.forward, &filled.forward),
                (&plain.reverse, &filled.reverse),
            ] {
                assert_eq!(before.steps, after.steps);
                assert_eq!(before.reached_basin, after.reached_basin);
                assert_eq!(before.hessian_recomputations, after.hessian_recomputations);
                assert_eq!(
                    after.hessian_completions,
                    after.steps - after.hessian_recomputations
                );
                for (a, b) in before.trajectory.iter().zip(&after.trajectory) {
                    assert_eq!(a.geometry, b.geometry);
                    assert_eq!(a.gradient, b.gradient);
                    assert_eq!(
                        [a.energy, a.arclength, a.gradient_norm].map(f64::to_bits),
                        [b.energy, b.arclength, b.gradient_norm].map(f64::to_bits)
                    );
                    let actual = b.hessian.as_ref().unwrap();
                    if let Some(existing) = &a.hessian {
                        assert_eq!(actual, existing);
                    } else {
                        let mut moved = saddle.clone();
                        for (atom, xyz) in moved.atoms.iter_mut().zip(&b.geometry) {
                            atom.position = Point::bohr(xyz[0], xyz[1], xyz[2]);
                        }
                        let next = std::cell::Cell::new(stencil);
                        let expected = crate::hessian::build(&ctx, &moved, 0.002, |_, m| {
                            let xyz: Vec<_> = m
                                .atoms
                                .iter()
                                .map(|a| [a.position.x, a.position.y, a.position.z])
                                .collect();
                            assert_eq!(calls[next.get()], xyz);
                            next.set(next.get() + 1);
                            Ok(s.evaluate(m))
                        });
                        assert_eq!(actual, &expected.unwrap().matrix);
                        stencil += 18;
                        assert_eq!(next.get(), stencil);
                    }
                }
            }
            assert_eq!(stencil, calls.len());
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn endpoint_refinement_preserves_paths_and_matches_separate_optimization() {
        let ctx = Ctx::new();
        let saddle = exact_saddle();
        let s = surface();
        let h = crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(s.evaluate(m))).unwrap();
        for complete_hessians in [None, Some(0.002)] {
            let settings = Settings {
                max_steps: 3,
                complete_hessians,
                ..Settings::default()
            };
            let calls = std::cell::RefCell::new(Vec::new());
            let evaluate = |_: &Ctx, m: &Molecule| {
                calls.borrow_mut().push(
                    m.atoms
                        .iter()
                        .map(|a| [a.position.x, a.position.y, a.position.z])
                        .collect::<Vec<_>>(),
                );
                Ok(s.evaluate(m))
            };
            let plain = run(&ctx, &saddle, &h.matrix, settings, evaluate).unwrap();
            let prefix = calls.replace(Vec::new());
            let opt = crate::rfo::Settings::default();
            let refined = run(
                &ctx,
                &saddle,
                &h.matrix,
                Settings {
                    endpoint_opt: Some(opt),
                    ..settings
                },
                evaluate,
            )
            .unwrap();
            let actual_calls = calls.replace(Vec::new());
            assert_eq!(&actual_calls[..prefix.len()], prefix);
            assert_eq!(
                [plain.transition_energy, plain.transition_wavenumber].map(f64::to_bits),
                [refined.transition_energy, refined.transition_wavenumber].map(f64::to_bits)
            );
            for (before, after) in [
                (&plain.forward, &refined.forward),
                (&plain.reverse, &refined.reverse),
            ] {
                assert_eq!(before.steps, after.steps);
                assert_eq!(before.reached_basin, after.reached_basin);
                assert_eq!(before.hessian_completions, after.hessian_completions);
                assert_eq!(before.hessian_recomputations, after.hessian_recomputations);
                for (a, b) in before.trajectory.iter().zip(&after.trajectory) {
                    assert_eq!(a.geometry, b.geometry);
                    assert_eq!(a.gradient, b.gradient);
                    assert_eq!(a.hessian, b.hessian);
                    assert_eq!(
                        [a.energy, a.arclength, a.gradient_norm].map(f64::to_bits),
                        [b.energy, b.arclength, b.gradient_norm].map(f64::to_bits)
                    );
                }
                assert!(before.refinement.is_none());
                let r = after.refinement.as_ref().unwrap();
                let expected = crate::rfo::run(&ctx, &before.molecule, opt, evaluate).unwrap();
                assert!(r.converged);
                assert!(r.energy < before.energy);
                assert_eq!(r.energy.to_bits(), expected.energy.to_bits());
                assert_eq!(r.gradient, expected.gradient);
                assert_eq!(r.cycles, expected.cycles);
                assert_eq!(r.molecule, expected.molecule);
            }
            assert_eq!(&actual_calls[prefix.len()..], calls.into_inner());
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    fn bending_surface(mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
        let (mut energy, mut gradient) = surface().evaluate(mol);
        for axis in 0..2 {
            let coordinates: Vec<_> = mol
                .atoms
                .iter()
                .map(|a| [a.position.x, a.position.y][axis])
                .collect();
            let bend = coordinates[0] - 2.0 * coordinates[1] + coordinates[2];
            energy += 0.05 * bend * bend;
            for (g, weight) in gradient.iter_mut().zip([1.0, -2.0, 1.0]) {
                g[axis] += 0.1 * bend * weight;
            }
        }
        (energy, gradient)
    }

    #[test]
    fn refinement_verification_uses_fresh_final_geometries_and_preserves_results() {
        let ctx = Ctx::new();
        let saddle = exact_saddle();
        let h = crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(bending_surface(m))).unwrap();
        let settings = Settings {
            max_steps: 3,
            complete_hessians: Some(0.002),
            endpoint_opt: Some(crate::rfo::Settings::default()),
            ..Settings::default()
        };
        let calls = std::cell::RefCell::new(Vec::new());
        let evaluate = |_: &Ctx, m: &Molecule| {
            calls.borrow_mut().push(m.clone());
            Ok(bending_surface(m))
        };
        let plain = run(&ctx, &saddle, &h.matrix, settings, evaluate).unwrap();
        let prefix = calls.replace(Vec::new());
        let verified = run(
            &ctx,
            &saddle,
            &h.matrix,
            Settings {
                endpoint_verify: Some(0.003),
                ..settings
            },
            evaluate,
        )
        .unwrap();
        let actual = calls.into_inner();
        assert_eq!(&actual[..prefix.len()], prefix);
        assert_eq!(actual.len(), prefix.len() + 36);
        let cursor = std::cell::Cell::new(prefix.len());
        for (before, after) in [
            (&plain.forward, &verified.forward),
            (&plain.reverse, &verified.reverse),
        ] {
            assert_eq!(before.hessian_completions, after.hessian_completions);
            assert_eq!(before.hessian_recomputations, after.hessian_recomputations);
            assert_eq!(
                format!("{:?}", before.trajectory),
                format!("{:?}", after.trajectory)
            );
            assert_eq!(
                format!("{:?}", before.refinement),
                format!("{:?}", after.refinement)
            );
            let refined = after.refinement.as_ref().unwrap();
            assert!(refined.converged);
            let h = crate::hessian::build(&ctx, &refined.molecule, 0.003, |_, m| {
                assert_eq!(&actual[cursor.get()], m);
                cursor.set(cursor.get() + 1);
                Ok(bending_surface(m))
            })
            .unwrap();
            let modes = crate::vibrations::run(&ctx, &refined.molecule, &h.matrix).unwrap();
            let check = after.refinement_verification.as_ref().unwrap();
            assert_eq!(check.imaginary, 0);
            assert_eq!(check.imaginary, modes.imaginary);
            assert_eq!(check.lowest_wavenumbers, modes.wavenumbers[..3]);
            assert_eq!(check.step.to_bits(), 0.003_f64.to_bits());
        }
        assert_eq!(cursor.get(), actual.len());
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn verification_skips_unconverged_refinements_and_reports_negative_curvature() {
        let ctx = Ctx::new();
        let saddle = exact_saddle();
        let h = crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(bending_surface(m))).unwrap();
        for threshold in [1e-20, 1e6] {
            let settings = Settings {
                max_steps: 1,
                endpoint_opt: Some(crate::rfo::Settings {
                    max_cycles: 1,
                    max_force: threshold,
                    rms_force: threshold,
                    ..crate::rfo::Settings::default()
                }),
                ..Settings::default()
            };
            let calls = std::cell::Cell::new(0);
            let evaluate = |_: &Ctx, m: &Molecule| {
                calls.set(calls.get() + 1);
                Ok(bending_surface(m))
            };
            run(&ctx, &saddle, &h.matrix, settings, evaluate).unwrap();
            let baseline = calls.replace(0);
            let checked = run(
                &ctx,
                &saddle,
                &h.matrix,
                Settings {
                    endpoint_verify: Some(0.003),
                    ..settings
                },
                evaluate,
            )
            .unwrap();
            let converged = threshold > 1.0;
            assert_eq!(calls.get(), baseline + if converged { 36 } else { 0 });
            for end in [&checked.forward, &checked.reverse] {
                assert_eq!(end.refinement.as_ref().unwrap().converged, converged);
                if converged {
                    let check = end.refinement_verification.as_ref().unwrap();
                    assert_eq!(check.imaginary, 1);
                    assert!(check.lowest_wavenumbers[0] < 0.0);
                    assert!(end.refinement.as_ref().unwrap().cycles.is_empty());
                } else {
                    assert!(end.refinement_verification.is_none());
                }
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn verification_validates_and_admits_before_callbacks() {
        let ctx = Ctx::new();
        let saddle = exact_saddle();
        let h = crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(bending_surface(m))).unwrap();
        for (opt, step) in [
            (None, 0.003),
            (Some(crate::rfo::Settings::default()), 0.0),
            (Some(crate::rfo::Settings::default()), -0.1),
            (Some(crate::rfo::Settings::default()), f64::NAN),
            (Some(crate::rfo::Settings::default()), f64::INFINITY),
        ] {
            let error = run(
                &ctx,
                &saddle,
                &h.matrix,
                Settings {
                    endpoint_opt: opt,
                    endpoint_verify: Some(step),
                    ..Settings::default()
                },
                |_, _| panic!("validate before callbacks"),
            )
            .unwrap_err();
            assert_eq!(error.code(), "INVALID_INPUT");
        }
        let settings = Settings {
            endpoint_opt: Some(crate::rfo::Settings::default()),
            ..Settings::default()
        };
        assert!(
            refinement_bytes(
                40,
                Settings {
                    endpoint_verify: Some(0.003),
                    ..settings
                }
            )
            .unwrap()
                > refinement_bytes(40, settings).unwrap() + 1_048_576
        );
        let small = Ctx::new().with_memory_limit(1_048_576);
        let error = run(
            &small,
            &saddle,
            &h.matrix,
            Settings {
                endpoint_verify: Some(0.003),
                endpoint_opt: Some(crate::rfo::Settings {
                    max_cycles: 10_000,
                    ..crate::rfo::Settings::default()
                }),
                ..Settings::default()
            },
            |_, _| panic!("admit before callbacks"),
        )
        .unwrap_err();
        assert_eq!(error.code(), "MEM_EXCEEDED");
        assert_eq!(small.memory().used(), 0);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn verification_failure_releases_completed_forward_check() {
        let saddle = exact_saddle();
        let h = crate::hessian::build(&Ctx::new(), &saddle, 1e-3, |_, m| Ok(bending_surface(m)))
            .unwrap();
        for kind in 0..4 {
            let ctx = Ctx::new();
            let calls = std::cell::Cell::new(0);
            let error = run(
                &ctx,
                &saddle,
                &h.matrix,
                Settings {
                    max_steps: 1,
                    endpoint_verify: Some(0.003),
                    endpoint_opt: Some(crate::rfo::Settings {
                        max_cycles: 10_000,
                        max_force: 1e6,
                        rms_force: 1e6,
                        ..crate::rfo::Settings::default()
                    }),
                    ..Settings::default()
                },
                |ctx, m| {
                    assert!(ctx.memory().used() > 1_048_576);
                    calls.set(calls.get() + 1);
                    let (mut energy, mut gradient) = bending_surface(m);
                    if calls.get() == 24 {
                        // Both paths, both zero-cycle refinements, forward verification.
                        match kind {
                            0 => energy = f64::NAN,
                            1 => {
                                gradient.pop();
                            }
                            2 => gradient[0][0] = f64::INFINITY,
                            _ => ctx.cancel_token().cancel(),
                        }
                    }
                    Ok((energy, gradient))
                },
            )
            .unwrap_err();
            assert_eq!(calls.get(), 24);
            assert_eq!(
                error.code(),
                if kind == 3 { "CANCELLED" } else { "NUMERIC" }
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn refinement_admission_refuses_invalid_settings_before_callbacks() {
        let ctx = Ctx::new().with_memory_limit(1_048_576);
        let saddle = exact_saddle();
        let h =
            crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(surface().evaluate(m))).unwrap();
        let base = Settings {
            max_steps: 1,
            ..Settings::default()
        };
        let tiny = Settings {
            endpoint_opt: Some(crate::rfo::Settings {
                max_cycles: 1,
                ..crate::rfo::Settings::default()
            }),
            ..base
        };
        assert!(refinement_bytes(0, tiny).unwrap() >= 8 * size_of::<crate::rfo::Cycle>() as u64);
        drop(admit(&ctx, &saddle, &h.matrix, base).unwrap());
        for (max_cycles, code) in [
            (0, "INVALID_INPUT"),
            (10_000, "MEM_EXCEEDED"),
            (usize::MAX, "INVALID_INPUT"),
        ] {
            let error = run(
                &ctx,
                &saddle,
                &h.matrix,
                Settings {
                    endpoint_opt: Some(crate::rfo::Settings {
                        max_cycles,
                        ..crate::rfo::Settings::default()
                    }),
                    ..base
                },
                |_, _| panic!("validate/admit first"),
            )
            .unwrap_err();
            assert_eq!(error.code(), code);
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn refinement_failure_releases_a_completed_forward_result() {
        let saddle = exact_saddle();
        let h = crate::hessian::build(&Ctx::new(), &saddle, 1e-3, |_, m| Ok(surface().evaluate(m)))
            .unwrap();
        for kind in 0..4 {
            let ctx = Ctx::new();
            let calls = std::cell::Cell::new(0);
            let error = run(
                &ctx,
                &saddle,
                &h.matrix,
                Settings {
                    max_steps: 1,
                    endpoint_opt: Some(crate::rfo::Settings {
                        max_cycles: 10_000,
                        max_force: 1e6,
                        rms_force: 1e6,
                        ..crate::rfo::Settings::default()
                    }),
                    ..Settings::default()
                },
                |ctx, m| {
                    assert!(ctx.memory().used() > 1_048_576);
                    calls.set(calls.get() + 1);
                    let (mut energy, mut gradient) = surface().evaluate(m);
                    if calls.get() == 5 {
                        // Three path calls, zero-cycle forward, reverse start.
                        match kind {
                            0 => energy = f64::NAN,
                            1 => {
                                gradient.pop();
                            }
                            2 => gradient[0][0] = f64::INFINITY,
                            _ => ctx.cancel_token().cancel(),
                        }
                    }
                    Ok((energy, gradient))
                },
            )
            .unwrap_err();
            assert_eq!(calls.get(), 5);
            assert_eq!(
                error.code(),
                if kind == 3 { "CANCELLED" } else { "NUMERIC" }
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn completion_admission_and_displacement_are_checked_before_callbacks() {
        let saddle = exact_saddle();
        let s = surface();
        let h =
            crate::hessian::build(&Ctx::new(), &saddle, 1e-3, |_, m| Ok(s.evaluate(m))).unwrap();
        let ctx = Ctx::new().with_memory_limit(1_048_576);
        let settings = Settings {
            max_steps: 1000,
            retain_hessians: true,
            ..Settings::default()
        };
        drop(admit(&ctx, &saddle, &h.matrix, settings).unwrap());
        for (step, max_steps, code) in [
            (0.002, 1000, "MEM_EXCEEDED"),
            (0.002, usize::MAX, "INVALID_INPUT"),
            (0.0, 1, "INVALID_INPUT"),
            (-0.002, 1, "INVALID_INPUT"),
            (f64::NAN, 1, "INVALID_INPUT"),
            (f64::INFINITY, 1, "INVALID_INPUT"),
        ] {
            let error = run(
                &ctx,
                &saddle,
                &h.matrix,
                Settings {
                    max_steps,
                    complete_hessians: Some(step),
                    ..settings
                },
                |_, _| panic!("validate/admit before callbacks"),
            )
            .unwrap_err();
            assert_eq!(error.code(), code);
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn completion_failures_release_already_completed_samples() {
        let saddle = exact_saddle();
        let s = surface();
        let h =
            crate::hessian::build(&Ctx::new(), &saddle, 1e-3, |_, m| Ok(s.evaluate(m))).unwrap();
        for kind in 0..4 {
            let ctx = Ctx::new();
            let calls = std::cell::Cell::new(0);
            let error = run(
                &ctx,
                &saddle,
                &h.matrix,
                Settings {
                    max_steps: 1000,
                    gradient_threshold: 1.0, // Each branch stops after its first step.
                    complete_hessians: Some(0.002),
                    ..Settings::default()
                },
                |ctx, mol| {
                    assert!(ctx.memory().used() > 1_048_576);
                    calls.set(calls.get() + 1);
                    let (mut energy, mut gradient) = s.evaluate(mol);
                    if calls.get() == 22 {
                        // Both paths + one completed 18-gradient sample.
                        match kind {
                            0 => energy = f64::NAN,
                            1 => {
                                gradient.pop();
                            }
                            2 => gradient[0][0] = f64::INFINITY,
                            _ => ctx.cancel_token().cancel(),
                        }
                    }
                    Ok((energy, gradient))
                },
            )
            .unwrap_err();
            assert_eq!(
                error.code(),
                if kind == 3 { "CANCELLED" } else { "NUMERIC" }
            );
            assert_eq!(calls.get(), 22);
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn retained_hessian_admission_counts_matrices_before_callbacks() {
        let saddle = exact_saddle();
        let s = surface();
        let h =
            crate::hessian::build(&Ctx::new(), &saddle, 1e-3, |_, m| Ok(s.evaluate(m))).unwrap();
        let ctx = Ctx::new().with_memory_limit(1_048_576);
        let settings = Settings {
            max_steps: 1000,
            recompute_hessian: Some(Recompute {
                interval: 1,
                step: 0.002,
            }),
            ..Settings::default()
        };
        drop(admit(&ctx, &saddle, &h.matrix, settings).unwrap());
        let settings = Settings {
            retain_hessians: true,
            ..settings
        };
        let error = run(&ctx, &saddle, &h.matrix, settings, |_, _| {
            panic!("admission first")
        })
        .unwrap_err();
        assert_eq!(error.code(), "MEM_EXCEEDED");
        assert_eq!(ctx.memory().used(), 0);
        let error = run(
            &ctx,
            &saddle,
            &h.matrix,
            Settings {
                max_steps: usize::MAX - 1,
                ..settings
            },
            |_, _| panic!("overflow first"),
        )
        .unwrap_err();
        assert_eq!(error.code(), "INVALID_INPUT");
    }

    #[test]
    fn cancellation_releases_already_retained_hessians() {
        let ctx = Ctx::new();
        let saddle = exact_saddle();
        let s = surface();
        let h = crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(s.evaluate(m))).unwrap();
        let calls = std::cell::Cell::new(0);
        let settings = Settings {
            max_steps: 1000,
            retain_hessians: true,
            recompute_hessian: Some(Recompute {
                interval: 1,
                step: 0.002,
            }),
            ..Settings::default()
        };
        let error = run(&ctx, &saddle, &h.matrix, settings, |ctx, mol| {
            assert!(ctx.memory().used() > 1_048_576);
            calls.set(calls.get() + 1);
            if calls.get() == 22 {
                ctx.cancel_token().cancel();
            }
            Ok(s.evaluate(mol))
        })
        .unwrap_err();
        assert_eq!(error.code(), "CANCELLED");
        assert_eq!(calls.get(), 22);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn retained_gradients_preserve_cartesian_sign_and_rigid_components() {
        let ctx = Ctx::new();
        let saddle = exact_saddle();
        let s = surface();
        let h = crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(s.evaluate(m))).unwrap();
        let evaluate = |mol: &Molecule| {
            let (mut energy, mut gradient) = s.evaluate(mol);
            // Deliberately translation-dependent toy energy: the solver removes
            // this component from its step, but must retain the actual dE/dx.
            for (atom, g) in mol.atoms.iter().zip(&mut gradient) {
                energy += 0.25 * atom.position.x;
                g[0] += 0.25;
            }
            (energy, gradient)
        };
        let calls = std::cell::Cell::new(0);
        let settings = Settings {
            max_steps: 3,
            gradient_threshold: 1e-20,
            ..Settings::default()
        };
        let result = run(&ctx, &saddle, &h.matrix, settings, |_, mol| {
            calls.set(calls.get() + 1);
            Ok(evaluate(mol))
        })
        .unwrap();
        assert_eq!(calls.get(), 7);
        for end in [&result.forward, &result.reverse] {
            assert!(!end.reached_basin);
            for point in &end.trajectory {
                let mut mol = saddle.clone();
                for (atom, xyz) in mol.atoms.iter_mut().zip(&point.geometry) {
                    atom.position = Point::bohr(xyz[0], xyz[1], xyz[2]);
                }
                let (_, expected) = evaluate(&mol);
                for (actual, expected) in point.gradient.iter().zip(expected) {
                    assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
                    assert_eq!(actual[0].to_bits(), 0.25_f64.to_bits());
                }
            }
            // At the saddle all the force is rigid. The retained Cartesian
            // gradient is nonzero while the convergence norm is effectively zero.
            assert!(end.trajectory[0].gradient_norm < 1e-15);
        }
    }

    #[test]
    fn gradient_storage_is_included_in_trajectory_admission() {
        let saddle = exact_saddle();
        let s = surface();
        let h =
            crate::hessian::build(&Ctx::new(), &saddle, 1e-3, |_, m| Ok(s.evaluate(m))).unwrap();
        // Coordinate-only storage would be below the 1 MiB accounting threshold;
        // retaining the 3N Cartesian gradient at each point takes it above it.
        let ctx = Ctx::new().with_memory_limit(1_048_576);
        let settings = Settings {
            max_steps: 2200,
            ..Settings::default()
        };
        let error = run(&ctx, &saddle, &h.matrix, settings, |_, _| {
            panic!("admission before evaluation")
        })
        .unwrap_err();
        assert_eq!(error.code(), "MEM_EXCEEDED");
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn trajectories_retain_exact_evaluations_without_extra_callbacks() {
        let ctx = Ctx::new();
        let saddle = exact_saddle();
        let s = surface();
        let h = crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(s.evaluate(m))).unwrap();
        let recorded = std::cell::RefCell::new(Vec::new());
        // The predictor alone: every evaluation is a path point. A corrector
        // iteration evaluates a point that is not one, which
        // `corrector_evaluations_are_counted_and_an_unmet_tolerance_is_reported`
        // counts.
        let predictor = Settings {
            corrector: None,
            ..Settings::default()
        };
        let path = run(&ctx, &saddle, &h.matrix, predictor, |_, mol| {
            let values = s.evaluate(mol);
            recorded.borrow_mut().push((
                mol.atoms
                    .iter()
                    .map(|a| [a.position.x, a.position.y, a.position.z])
                    .collect::<Vec<_>>(),
                values.clone(),
            ));
            Ok(values)
        })
        .unwrap();
        let recorded = recorded.into_inner();
        assert_eq!(recorded.len(), 1 + path.forward.steps + path.reverse.steps);
        let mass = qemicore_mol::element::mass(1).unwrap() * ELECTRON_MASSES_PER_U;
        let mut offset = 1;
        for end in [&path.forward, &path.reverse] {
            assert_eq!(end.trajectory.len(), end.steps + 1);
            assert!(end.reached_basin);
            for (i, point) in end.trajectory.iter().enumerate() {
                let (geometry, (energy, gradient)) =
                    &recorded[if i == 0 { 0 } else { offset + i - 1 }];
                assert_eq!(&point.geometry, geometry);
                assert_eq!(&point.gradient, gradient);
                assert_eq!(point.energy.to_bits(), energy.to_bits());
                // This collinear translation-invariant surface has no rigid force.
                let expected =
                    (gradient.iter().flatten().map(|g| g * g / mass).sum::<f64>()).sqrt();
                assert!((point.gradient_norm - expected).abs() < 1e-14);
                if i == 0 {
                    assert_eq!(point.arclength.to_bits(), 0.0_f64.to_bits());
                } else {
                    let previous = &end.trajectory[i - 1];
                    let distance = point
                        .geometry
                        .iter()
                        .flatten()
                        .zip(previous.geometry.iter().flatten())
                        .map(|(a, b)| mass * (a - b).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    assert!((point.arclength - previous.arclength - distance).abs() < 1e-12);
                }
            }
            let last = end.trajectory.last().unwrap();
            assert_eq!(last.energy.to_bits(), end.energy.to_bits());
            assert_eq!(last.arclength.to_bits(), end.arclength.to_bits());
            assert!(last.gradient_norm <= GRADIENT_THRESHOLD);
            for (position, atom) in last.geometry.iter().zip(&end.molecule.atoms) {
                assert_eq!(
                    position.map(f64::to_bits),
                    [atom.position.x, atom.position.y, atom.position.z].map(f64::to_bits)
                );
            }
            offset += end.steps;
        }
    }

    #[test]
    fn step_limited_paths_keep_the_last_evaluated_point() {
        for max_steps in [1, 2, 4] {
            let path = path(Settings {
                max_steps,
                gradient_threshold: 1e-20,
                ..Settings::default()
            });
            for end in [path.forward, path.reverse] {
                assert!(!end.reached_basin);
                assert_eq!(end.steps, max_steps);
                assert_eq!(end.trajectory.len(), max_steps + 1);
                assert_eq!(
                    end.trajectory.last().unwrap().energy.to_bits(),
                    end.energy.to_bits()
                );
            }
        }
    }

    #[test]
    fn trajectory_admission_refuses_invalid_inputs_before_evaluation() {
        let ctx = Ctx::new();
        let saddle = exact_saddle();
        let s = surface();
        let h = crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(s.evaluate(m))).unwrap();
        let never = |_: &Ctx, _: &Molecule| panic!("refuse before evaluation");
        for value in [f64::NAN, f64::INFINITY] {
            let mut bad = saddle.clone();
            bad.atoms[0].position.x = value;
            assert_eq!(
                run(&ctx, &bad, &h.matrix, Settings::default(), never)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
            let mut bad = h.matrix.clone();
            bad.set(0, 0, value);
            assert_eq!(
                run(&ctx, &saddle, &bad, Settings::default(), never)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let mut bad = h.matrix.clone();
        bad.set(0, 1, 1.0);
        assert_eq!(
            run(&ctx, &saddle, &bad, Settings::default(), never)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        let settings = Settings {
            max_steps: usize::MAX,
            ..Settings::default()
        };
        assert_eq!(
            run(&ctx, &saddle, &h.matrix, settings, never)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        let settings = Settings {
            max_steps: 10_000,
            ..Settings::default()
        };
        let tiny = Ctx::new().with_memory_limit(1);
        assert_eq!(
            run(&tiny, &saddle, &h.matrix, settings, never)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(tiny.memory().used(), 0);
        ctx.cancel_token().cancel();
        assert_eq!(
            run(&ctx, &saddle, &h.matrix, settings, never)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
    }

    #[test]
    fn malformed_callbacks_and_cancellation_release_trajectory_workspace() {
        let ctx = Ctx::new();
        let saddle = exact_saddle();
        let s = surface();
        let h = crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(s.evaluate(m))).unwrap();
        let settings = Settings {
            max_steps: 10_000,
            ..Settings::default()
        };
        for fail_at in [1, 2, 4] {
            for kind in 0..5 {
                let ctx = Ctx::new();
                let calls = std::cell::Cell::new(0);
                let error = run(&ctx, &saddle, &h.matrix, settings, |ctx, mol| {
                    assert!(ctx.memory().used() > 1_000_000);
                    calls.set(calls.get() + 1);
                    let (mut energy, mut gradient) = s.evaluate(mol);
                    if calls.get() == fail_at {
                        match kind {
                            0 => energy = f64::NAN,
                            1 => {
                                gradient.pop();
                            }
                            2 => gradient[0][0] = f64::INFINITY,
                            3 => gradient[0][2] = f64::MAX,
                            _ => ctx.cancel_token().cancel(),
                        }
                    }
                    Ok((energy, gradient))
                })
                .unwrap_err();
                assert_eq!(
                    error.code(),
                    if kind == 4 { "CANCELLED" } else { "NUMERIC" }
                );
                assert_eq!(ctx.memory().used(), 0);
            }
        }
        let path = run(&ctx, &saddle, &h.matrix, settings, |_, mol| {
            Ok(s.evaluate(mol))
        })
        .unwrap();
        assert!(path.forward.reached_basin && path.reverse.reached_basin);
        assert_eq!(ctx.memory().used(), 0);
    }

    /// The two directions end at **different** structures, which is the whole
    /// question.
    ///
    /// A path whose ends coincide has slid off one side of the saddle and back,
    /// and would report a connectivity that is not there.
    #[test]
    fn the_two_directions_reach_different_structures() {
        let irc = path(Settings::default());
        assert!(
            irc.endpoints_differ(0.1),
            "forward and reverse must not coincide"
        );
        assert!(irc.forward.reached_basin, "forward ran out of budget");
        assert!(irc.reverse.reached_basin, "reverse ran out of budget");
    }

    /// A direction has not arrived while it is still beside the saddle.
    ///
    /// One step off the saddle the gradient is small because the saddle is a
    /// stationary point, not because a minimum is near. With a threshold above
    /// that first gradient the follower used to stop after one step and report
    /// the end as a reached basin (HCN ⇌ HNC with a step of 0.05 amu^½·bohr:
    /// three points, 70 µEh below the saddle, both ends "reached").
    #[test]
    fn a_small_gradient_beside_the_saddle_is_not_a_basin() {
        let reference = path(Settings::default());
        let first = reference.forward.trajectory[1].gradient_norm;
        let peak = reference
            .forward
            .trajectory
            .iter()
            .map(|p| p.gradient_norm)
            .fold(0.0_f64, f64::max);
        // A threshold the first step is under and the path later exceeds.
        let threshold = 2.0 * first;
        assert!(threshold < peak, "the path must rise above the threshold");
        let irc = path(Settings {
            gradient_threshold: threshold,
            ..Settings::default()
        });
        for end in [&irc.forward, &irc.reverse] {
            assert!(end.steps > 1, "stopped beside the saddle after one step");
            assert!(
                end.reached_basin,
                "the path does come back under the threshold"
            );
            assert!(
                end.trajectory.iter().any(|p| p.gradient_norm > threshold),
                "arrival needs the gradient to have been above the threshold"
            );
            let last = end.trajectory.last().expect("a path has points");
            assert!(last.gradient_norm <= threshold);
            assert!(
                end.energy < reference.forward.trajectory[1].energy,
                "the end lies below the first step, not on it"
            );
        }
    }

    /// A path whose gradient never rises above the threshold has not arrived
    /// anywhere: it runs to the step ceiling and says so.
    #[test]
    fn a_path_that_never_leaves_the_saddle_region_is_incomplete() {
        let reference = path(Settings::default());
        let peak = reference
            .forward
            .trajectory
            .iter()
            .chain(reference.reverse.trajectory.iter())
            .map(|p| p.gradient_norm)
            .fold(0.0_f64, f64::max);
        let irc = path(Settings {
            gradient_threshold: 10.0 * peak,
            max_steps: 4,
            ..Settings::default()
        });
        for end in [&irc.forward, &irc.reverse] {
            assert_eq!(end.steps, 4, "the step ceiling ends it");
            assert!(
                !end.reached_basin,
                "a gradient under the threshold throughout is no basin"
            );
        }
    }

    /// Both ends lie **below** the saddle, and by construction of a
    /// steepest-descent path every step lowers the energy.
    #[test]
    fn both_directions_descend() {
        let irc = path(Settings::default());
        assert!(irc.forward.energy < irc.transition_energy);
        assert!(irc.reverse.energy < irc.transition_energy);
    }

    /// The two ends are mirror images, because the surface is symmetric.
    ///
    /// Nothing in the integrator knows that. The forward path ends with the
    /// first bond short and the second long; the reverse ends the other way
    /// round, with the same two lengths swapped — which is a statement about
    /// the path following the gradient rather than about the code agreeing with
    /// itself.
    #[test]
    fn a_symmetric_surface_gives_mirror_image_endpoints() {
        let irc = path(Settings::default());
        let bonds = |end: &Endpoint| {
            let z: Vec<f64> = end.molecule.atoms.iter().map(|a| a.position.z).collect();
            (z[1] - z[0], z[2] - z[1])
        };
        let (fa, fb) = bonds(&irc.forward);
        let (ra, rb) = bonds(&irc.reverse);
        assert!(
            (fa - rb).abs() < 1e-2 && (fb - ra).abs() < 1e-2,
            "forward ({fa:.4}, {fb:.4}) is not the mirror of reverse ({ra:.4}, {rb:.4})"
        );
        // And each end really is asymmetric, or the mirror relation is vacuous.
        assert!(
            (fa - fb).abs() > 1.0,
            "the endpoint is a well, not the saddle"
        );
    }

    /// The endpoints approach the same limit as the step shrinks.
    ///
    /// The convergence property that makes an integrator an integrator: halving
    /// the arclength must not move the answer much, or the path is an artefact
    /// of the step. Gonzalez–Schlegel is what buys this at a step size an
    /// explicit method could not use.
    #[test]
    fn the_path_converges_as_the_step_shrinks() {
        let coarse = path(Settings {
            arclength: 8.0,
            ..Settings::default()
        });
        let fine = path(Settings {
            arclength: 2.0,
            max_steps: 400,
            ..Settings::default()
        });
        let bond = |irc: &Irc| {
            let z: Vec<f64> = irc
                .forward
                .molecule
                .atoms
                .iter()
                .map(|a| a.position.z)
                .collect();
            z[1] - z[0]
        };
        assert!(
            (bond(&coarse) - bond(&fine)).abs() < 5e-2,
            "a four-fold change of step moved the endpoint from {:.5} to {:.5}",
            bond(&coarse),
            bond(&fine)
        );
    }

    /// The transition vector is reported as a negative wavenumber, and it is the
    /// unstable mode's.
    #[test]
    fn the_transition_wavenumber_is_imaginary() {
        let irc = path(Settings::default());
        assert!(
            irc.transition_wavenumber < 0.0,
            "the mode descended must be the unstable one, got {}",
            irc.transition_wavenumber
        );
    }

    /// A structure with no negative curvature is not a saddle, and there is no
    /// path to follow from it. Refused rather than descending an arbitrary mode.
    #[test]
    fn a_minimum_has_no_reaction_path() {
        let ctx = Ctx::new();
        let s = surface();
        // A minimum of the same surface: one bond short, the other long.
        let minimum = crate::rfo::run(
            &ctx,
            &chain([0.0, 1.55, 3.7]),
            crate::Settings::default(),
            |_, m| Ok(s.evaluate(m)),
        )
        .expect("minimum")
        .molecule;
        let hessian = crate::hessian::build(&ctx, &minimum, 1e-3, |_, m| Ok(s.evaluate(m)))
            .expect("hessian")
            .matrix;
        let error = run(&ctx, &minimum, &hessian, Settings::default(), |_, m| {
            Ok(s.evaluate(m))
        })
        .expect_err("a minimum has no reaction path");
        assert_eq!(error.code(), "NUMERIC");
    }

    #[test]
    fn settings_that_cannot_describe_a_path_are_refused() {
        for settings in [
            Settings {
                arclength: 0.0,
                ..Settings::default()
            },
            Settings {
                gradient_threshold: -1.0,
                ..Settings::default()
            },
            Settings {
                max_steps: 0,
                ..Settings::default()
            },
            Settings {
                corrector: Some(Corrector {
                    max_iterations: 0,
                    tolerance: CORRECTOR_TOLERANCE,
                }),
                ..Settings::default()
            },
            Settings {
                corrector: Some(Corrector {
                    max_iterations: 4,
                    tolerance: 0.0,
                }),
                ..Settings::default()
            },
            Settings {
                corrector: Some(Corrector {
                    max_iterations: 4,
                    tolerance: f64::NAN,
                }),
                ..Settings::default()
            },
        ] {
            assert!(settings.validate().is_err(), "{settings:?} must be refused");
        }
    }

    /// The double well with its two coordinates coupled, `γ q² p` in the
    /// antisymmetric `q` and symmetric `p` stretches: the saddle and its
    /// Hessian are those of [`surface`], and the valley floor bends away from
    /// the transition vector as it leaves, so a step's constrained minimum on
    /// the model is not the surface's.
    fn curved(mol: &Molecule) -> (f64, Vec<[f64; 3]>) {
        const K: f64 = 0.5;
        const COUPLING: f64 = 0.4;
        const QUARTIC: f64 = 0.05;
        const BEND: f64 = 0.15;
        let z: Vec<f64> = mol.atoms.iter().map(|a| a.position.z).collect();
        let (x, y) = (z[1] - z[0] - 1.8, z[2] - z[1] - 1.8);
        let (p, q) = (x + y, x - y);
        let energy = 0.25 * K * p * p
            + (0.25 * K - 0.5 * COUPLING) * q * q
            + 0.25 * QUARTIC * q * q * q * q
            + BEND * q * q * p;
        let dp = 0.5 * K * p + BEND * q * q;
        let dq = 2.0 * (0.25 * K - 0.5 * COUPLING) * q + QUARTIC * q * q * q + 2.0 * BEND * q * p;
        let (gx, gy) = (dp + dq, dp - dq);
        let mut gradient = vec![[0.0; 3]; 3];
        gradient[0][2] = -gx;
        gradient[1][2] = gx - gy;
        gradient[2][2] = gy;
        (energy, gradient)
    }

    fn curved_path(settings: Settings) -> Irc {
        let ctx = Ctx::new();
        let saddle = exact_saddle();
        let hessian = crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(curved(m)))
            .expect("hessian")
            .matrix;
        run(&ctx, &saddle, &hessian, settings, |_, m| Ok(curved(m))).expect("irc")
    }

    /// For every step after the first of one branch: how far the point is from
    /// the sphere of half the arclength about the pivot (relative to the
    /// radius), and how much of its gradient lies across the radius (relative
    /// to the gradient). Gonzalez and Schlegel's point has both zero. Motion is
    /// along `z` with equal masses and no net force, so the rigid projection
    /// leaves these mass-weighted vectors as they are.
    fn sphere_defects(end: &Endpoint, arclength: f64) -> Vec<(f64, f64)> {
        let root = (qemicore_mol::element::mass(1).unwrap() * ELECTRON_MASSES_PER_U).sqrt();
        let radius = 0.5 * arclength;
        let weighted = |point: &PathPoint| -> ([f64; 3], [f64; 3]) {
            (
                [0, 1, 2].map(|a| root * point.geometry[a][2]),
                [0, 1, 2].map(|a| point.gradient[a][2] / root),
            )
        };
        let length = |v: [f64; 3]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        end.trajectory[1..]
            .windows(2)
            .map(|pair| {
                let (start, gradient) = weighted(&pair[0]);
                let (arrived, arrived_gradient) = weighted(&pair[1]);
                let scale = radius / length(gradient);
                let from_pivot = [0, 1, 2].map(|a| arrived[a] - (start[a] - scale * gradient[a]));
                let along: f64 = (0..3)
                    .map(|a| arrived_gradient[a] * from_pivot[a])
                    .sum::<f64>()
                    / length(from_pivot);
                let across = [0, 1, 2]
                    .map(|a| arrived_gradient[a] - along * from_pivot[a] / length(from_pivot));
                (
                    (length(from_pivot) - radius).abs() / radius,
                    length(across) / length(arrived_gradient),
                )
            })
            .collect()
    }

    /// The corrector makes every step Gonzalez and Schlegel's — on the sphere
    /// about its pivot with the true gradient along the radius — where the
    /// predictor alone, on a path that bends, leaves the gradient across it.
    #[test]
    fn the_corrector_puts_the_gradient_along_the_radius() {
        let limited = Settings {
            max_steps: 5,
            gradient_threshold: 1e-12,
            corrector: None,
            ..Settings::default()
        };
        let predicted = curved_path(limited);
        let corrected = curved_path(Settings {
            corrector: Some(Corrector {
                max_iterations: 30,
                tolerance: 1e-7,
            }),
            ..limited
        });
        for (name, branch) in [
            ("forward", &predicted.forward),
            ("reverse", &predicted.reverse),
        ] {
            let defects = sphere_defects(branch, limited.arclength);
            assert_eq!(defects.len(), 4);
            assert!(
                defects.iter().all(|(sphere, _)| *sphere < 1e-9),
                "{name}: a predictor step must still land on its sphere, {defects:?}"
            );
            assert!(
                defects.iter().any(|(_, across)| *across > 1e-2),
                "{name}: the bent path must leave the predictor a tangential gradient, {defects:?}"
            );
            assert_eq!(branch.corrector_evaluations, 0);
            assert_eq!(branch.corrector_unconverged, 0);
        }
        for (name, branch) in [
            ("forward", &corrected.forward),
            ("reverse", &corrected.reverse),
        ] {
            let defects = sphere_defects(branch, limited.arclength);
            assert_eq!(defects.len(), 4);
            for (sphere, across) in &defects {
                assert!(*sphere < 1e-9, "{name}: off the sphere, {defects:?}");
                assert!(
                    *across < 1e-5,
                    "{name}: gradient across the radius, {defects:?}"
                );
            }
            assert!(branch.corrector_evaluations >= 4, "{name}: {branch:?}");
            assert_eq!(branch.corrector_unconverged, 0, "{name}");
            assert_eq!(branch.steps, 5);
            assert_eq!(branch.trajectory.len(), 6);
        }
    }

    /// The budget is a count of gradients: one iteration a step spends exactly
    /// one more gradient on each step after the first, none of them a path
    /// point, and a tolerance it cannot meet in one is reported, not hidden.
    #[test]
    fn corrector_evaluations_are_counted_and_an_unmet_tolerance_is_reported() {
        let ctx = Ctx::new();
        let saddle = exact_saddle();
        let hessian = crate::hessian::build(&ctx, &saddle, 1e-3, |_, m| Ok(curved(m)))
            .unwrap()
            .matrix;
        let calls = std::cell::Cell::new(0_usize);
        let settings = Settings {
            max_steps: 5,
            gradient_threshold: 1e-12,
            corrector: Some(Corrector {
                max_iterations: 1,
                tolerance: 1e-12,
            }),
            ..Settings::default()
        };
        let result = run(&ctx, &saddle, &hessian, settings, |_, m| {
            calls.set(calls.get() + 1);
            Ok(curved(m))
        })
        .unwrap();
        for end in [&result.forward, &result.reverse] {
            assert_eq!(end.steps, 5);
            assert_eq!(end.trajectory.len(), 6);
            assert_eq!(end.corrector_evaluations, 4);
            assert_eq!(end.corrector_unconverged, 4);
        }
        // The saddle once, then five steps and four corrections a branch.
        assert_eq!(calls.get(), 1 + 2 * (5 + 4));
    }

    /// On the separable double well the path is straight, the predictor is
    /// already Gonzalez and Schlegel's point, and the corrector finds nothing
    /// to move: the same path, at no extra gradient.
    #[test]
    fn a_straight_path_needs_no_correction() {
        // Four steps: short of the basin, where a step would overshoot the
        // minimum and the sphere's lowest point leaves the line.
        let short = Settings {
            max_steps: 4,
            gradient_threshold: 1e-12,
            corrector: None,
            ..Settings::default()
        };
        let plain = path(short);
        let corrected = path(Settings {
            corrector: Some(Corrector {
                max_iterations: 4,
                tolerance: CORRECTOR_TOLERANCE,
            }),
            ..short
        });
        for (a, b) in [
            (&plain.forward, &corrected.forward),
            (&plain.reverse, &corrected.reverse),
        ] {
            assert_eq!(b.corrector_evaluations, 0);
            assert_eq!(b.corrector_unconverged, 0);
            assert_eq!(a.steps, b.steps);
            assert_eq!(a.energy.to_bits(), b.energy.to_bits());
        }
    }

    #[test]
    fn a_mismatched_hessian_is_refused() {
        let ctx = Ctx::new();
        let s = surface();
        let error = run(
            &ctx,
            &exact_saddle(),
            &Matrix::identity(6),
            Settings::default(),
            |_, m| Ok(s.evaluate(m)),
        )
        .expect_err("a 6x6 Hessian for a three-atom molecule must be refused");
        assert_eq!(error.code(), "INVALID_INPUT");
    }
}
