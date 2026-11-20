//! The nudged elastic band: from two minima to the barrier between them.
//!
//! # The step that was still manual
//!
//! [`crate::saddle`] refines a transition state and [`crate::irc`] confirms
//! which minima it connects, but both start from a structure a person had to
//! guess. NEB is what removes that: given a reactant and a product, it relaxes a
//! chain of images between them onto the minimum-energy path, and the highest
//! image is the transition-state guess the saddle search needs.
//!
//! # What "nudged" means, and why the projection is the whole method
//!
//! A chain of images connected by springs and relaxed under the true forces does
//! two wrong things at once. The springs pull images off the path where it
//! curves — *corner-cutting* — and the true forces slide images along the path
//! toward the endpoints, leaving nothing near the barrier — *sliding-down*.
//!
//! The nudge is a projection that cures both. Only the **perpendicular** part of
//! the true force acts, so nothing pushes an image along the path; only the
//! **parallel** part of the spring force acts, so nothing pulls it sideways:
//!
//! ```text
//! F = −∇E + (∇E·τ̂)τ̂  +  k(|R_{i+1} − R_i| − |R_i − R_{i−1}|) τ̂
//! ```
//!
//! # The climbing image
//!
//! A converged band brackets the saddle and, in general, contains no image at
//! it. The climbing-image variant inverts the parallel force on the highest
//! image and removes its springs, so that one image climbs to the saddle while
//! the rest hold the path:
//!
//! ```text
//! F_climb = −∇E + 2(∇E·τ̂)τ̂
//! ```
//!
//! It is switched on only once the band has settled ([`Settings::climb_threshold`]).
//! Engaging it immediately makes the highest image climb a path that is not yet
//! the reaction path, and it arrives somewhere else.
//!
//! # The force is not a gradient
//!
//! Nothing is being minimized: the NEB force is a projection and no function has
//! it as a gradient. A quasi-Newton optimizer is therefore not merely
//! unnecessary here but unjustified — BFGS builds a model of a function that
//! does not exist. FIRE is used instead: damped dynamics, which needs only a
//! force field and not a potential.
//!
//! # Cost
//!
//! One gradient per interior image per iteration. A nine-image band converging
//! in forty iterations is roughly three hundred gradient evaluations — by a wide
//! margin the most expensive thing in this crate, and the reason the band is
//! coarse and the saddle search finishes the job.

use qemicore_common::ctx::{Ctx, Detail};
use qemicore_common::{QError, Result};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::workspace::Reservation;

use crate::project::RigidModes;

/// Interior images by default, excluding the two fixed endpoints.
pub const IMAGES: usize = 7;

/// Spring constant by default, Hartree per Bohr².
///
/// Stiff enough to keep the images spaced and soft enough that the parallel
/// spring force does not dominate the perpendicular true force near the saddle.
/// The band's *shape* is insensitive to it — that is what the nudging buys —
/// so this decides the spacing of images along the path and little else.
pub const SPRING: f64 = 0.1;

/// Convergence: largest perpendicular force component, Hartree per Bohr.
///
/// Looser than a geometry optimization's, deliberately. The band is a guess
/// generator: its highest image is handed to a saddle search that will converge
/// it properly, and tightening this spends many gradients refining a structure
/// that is about to be refined again.
pub const MAX_FORCE: f64 = 5e-3;

/// Force at which the climbing image is engaged.
pub const CLIMB_THRESHOLD: f64 = 5e-2;

/// Iteration ceiling.
pub const MAX_ITERATIONS: usize = 200;

/// Largest displacement of any image in one step, Bohr.
pub const MAX_STEP: f64 = 0.2;

/// FIRE: initial time step.
const FIRE_DT: f64 = 0.1;
/// FIRE: ceiling on the time step.
const FIRE_DT_MAX: f64 = 1.0;
/// FIRE: growth factor after a run of downhill steps.
const FIRE_GROW: f64 = 1.1;
/// FIRE: shrink factor when the power goes negative.
const FIRE_SHRINK: f64 = 0.5;
/// FIRE: initial mixing between velocity and force direction.
const FIRE_MIX: f64 = 0.1;
/// FIRE: decay of the mixing during a downhill run.
const FIRE_MIX_DECAY: f64 = 0.99;
/// FIRE: downhill steps required before the time step may grow.
const FIRE_DELAY: usize = 5;

/// Band relaxation settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Optional deterministic energy-gap/geometric insertion and crowded-image pruning.
    pub adaptive: Option<Adaptive>,
    /// Fresh Hessian character checks at converged optimized endpoints, before
    /// alignment. Positive displacement in Bohr; requires endpoint_opt.
    pub endpoint_verify: Option<f64>,
    /// Independently relax both endpoints with native RFO before alignment and
    /// interpolation. None preserves the supplied endpoints. Cycle-limited
    /// refinements are retained with their convergence flags, not certified minima.
    pub endpoint_opt: Option<crate::Settings>,
    /// Interior images, excluding the endpoints.
    pub images: usize,
    /// Spring constant, Hartree per Bohr².
    pub spring: f64,
    /// Iteration ceiling.
    pub max_iterations: usize,
    /// Largest perpendicular force component that counts as converged.
    pub max_force: f64,
    /// Whether to engage a climbing image once the band settles.
    pub climbing: bool,
    /// Force below which the climbing image is engaged.
    pub climb_threshold: f64,
    /// Largest displacement of any image in one step, Bohr.
    pub max_step: f64,
    /// How the initial path between the endpoints is drawn.
    pub interpolation: Interpolation,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            adaptive: None,
            endpoint_verify: None,
            endpoint_opt: None,
            images: IMAGES,
            spring: SPRING,
            max_iterations: MAX_ITERATIONS,
            max_force: MAX_FORCE,
            climbing: true,
            climb_threshold: CLIMB_THRESHOLD,
            max_step: MAX_STEP,
            interpolation: Interpolation::Linear,
        }
    }
}

/// Sampling refinement controls, not a path-energy error estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Adaptive {
    /// Optional conservative removal of crowded interior images.
    pub prune: Option<Prune>,
    /// Maximum interior images, including those initially requested.
    pub max_images: usize,
    /// Largest desired adjacent-image distance in the full 3N Cartesian vector,
    /// Bohr; neither atom RMSD nor a separately aligned pair distance.
    pub max_spacing: f64,
    /// Optional positive finite adjacent-image absolute energy gap, Hartree.
    /// Violating energy gaps take priority over geometric spacing; the largest
    /// gap wins, with the lowest segment index breaking exact ties.
    pub max_energy_gap: Option<f64>,
}

/// Crowded-image removal controls; neither a requested final size nor accuracy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prune {
    /// Minimum interior images to retain, between one and the initial count.
    pub min_images: usize,
    /// Both adjacent Cartesian distances must be at most this value, Bohr.
    /// Must be positive finite and strictly below half the insertion spacing.
    pub min_spacing: f64,
}

/// How the initial path is drawn between the endpoints.
///
/// Linear interpolation of Cartesians is adequate for bond making and
/// breaking and fails on a large internal rotation, where it passes atoms
/// through one another: every image on the way has a geometry no
/// electronic structure wants to describe, and the band starts from there.
/// The image-dependent pair potential of Smidstrup, Pedersen, Stokbro and
/// Jónsson (J. Chem. Phys. 140, 214106 (2014)) interpolates the *pairwise
/// distances* instead and finds, for each image, the geometry closest to
/// having them: `S_k = Σ_{i<j} w(d^k_ij) (d_ij − d^k_ij)²` with
/// `d^k_ij = d^R_ij + t_k (d^P_ij − d^R_ij)` and `w(d) = d⁻⁴`, so the short
/// distances that decide whether atoms collide are weighted most. Each
/// image is minimized on that surface from the linear guess by the RFO
/// optimizer, which is a few hundred evaluations of a function that costs
/// nothing, before the first SCF.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Interpolation {
    /// Straight lines between corresponding Cartesians.
    #[default]
    Linear,
    /// The image-dependent pair potential.
    Idpp,
}

impl Interpolation {
    /// `linear` or `idpp`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Idpp => "idpp",
        }
    }

    /// Parse a name; case-insensitive.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] naming both spellings.
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "linear" => Ok(Self::Linear),
            "idpp" => Ok(Self::Idpp),
            other => Err(QError::InvalidInput {
                field: "engine.neb.interpolation".into(),
                message: format!("unknown interpolation {other:?}; \"linear\" or \"idpp\""),
            }),
        }
    }
}

impl Settings {
    /// Reject settings that cannot describe a band.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for a band with no interior images, a
    /// zero iteration budget, or a non-positive constant.
    pub fn validate(&self) -> Result<()> {
        if let Some(a) = self.adaptive
            && (a.max_images < self.images
                || a.max_images.checked_add(2).is_none()
                || !a.max_spacing.is_finite()
                || a.max_spacing <= 0.0
                || a.max_energy_gap
                    .is_some_and(|gap| !gap.is_finite() || gap <= 0.0))
        {
            return Err(QError::InvalidInput {
                field: "neb.adaptive".into(),
                message: "adaptive insertion requires finite positive spacing and optional energy gap, and an interior-image cap at least as large as the initial count, with room for both endpoints".into(),
            });
        }
        if let Some(a) = self.adaptive
            && let Some(p) = a.prune
            && (p.min_images == 0
                || p.min_images > self.images
                || !p.min_spacing.is_finite()
                || p.min_spacing <= 0.0
                || p.min_spacing >= 0.5 * a.max_spacing)
        {
            return Err(QError::InvalidInput {
                field: "neb.adaptive.prune".into(),
                message: "pruning requires a minimum interior count between one and the initial count, and positive finite min_spacing strictly below half max_spacing".into(),
            });
        }
        if let Some(step) = self.endpoint_verify
            && (self.endpoint_opt.is_none() || !step.is_finite() || step <= 0.0)
        {
            return Err(QError::InvalidInput {
                field: "neb.endpoint_verify".into(),
                message: "verification requires endpoint optimization and a positive finite Hessian displacement".into(),
            });
        }
        if let Some(opt) = self.endpoint_opt {
            opt.validate()?;
        }
        if self.images == 0 {
            return Err(QError::InvalidInput {
                field: "neb.images".into(),
                message: "a band needs at least one interior image; with none it is the \
                          two endpoints and no path between them"
                    .into(),
            });
        }
        if self.max_iterations == 0 {
            return Err(QError::InvalidInput {
                field: "neb.max_iterations".into(),
                message: "a band needs at least one iteration".into(),
            });
        }
        for (field, value) in [
            ("spring", self.spring),
            ("max_force", self.max_force),
            ("climb_threshold", self.climb_threshold),
            ("max_step", self.max_step),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return Err(QError::InvalidInput {
                    field: format!("neb.{field}"),
                    message: format!("expected a positive finite value, got {value}"),
                });
            }
        }
        Ok(())
    }
}

/// One image of a relaxed band.
#[derive(Debug, Clone)]
pub struct Image {
    /// Structure.
    pub molecule: Molecule,
    /// Energy there, Hartree.
    pub energy: f64,
    /// Largest perpendicular force component, Hartree per Bohr. Zero at the
    /// fixed endpoints, which never move.
    pub max_force: f64,
}

/// A relaxed band.
#[derive(Debug, Clone)]
pub struct Band {
    /// Optional final sampling diagnostics, independent of force convergence.
    pub adaptive: Option<Adaptation>,
    /// Optional reactant/product refinements in their original input frames.
    /// The product is subsequently aligned for the band. No Hessian character
    /// check or distinct-basin certification is implied by optimizer convergence.
    pub endpoint_optimizations: Option<[EndpointOptimization; 2]>,
    /// Every image, endpoints included, from reactant to product.
    pub images: Vec<Image>,
    /// Index of the climbing image, when one was engaged.
    ///
    /// `None` means the band converged before the climbing threshold was met,
    /// or climbing was switched off — and then the highest image is a *bracket*
    /// on the saddle rather than an approximation to it.
    pub climbing: Option<usize>,
    /// Whether every interior image met the force criterion.
    pub converged: bool,
    /// Iterations taken.
    pub iterations: usize,
}

/// Actual sampling refinement outcome. Unresolved energy gaps or spacing are
/// not hidden by interior-force convergence; neither criterion certifies the path.
#[derive(Debug, Clone, PartialEq)]
pub struct Adaptation {
    /// Requested sampling thresholds and maximum interior-image count.
    pub settings: Adaptive,
    /// Midpoints inserted; endpoints are never removed.
    pub insertions: usize,
    /// Interior images removed under the optional pruning policy.
    pub removals: usize,
    /// Largest final adjacent-image Cartesian distance, Bohr.
    pub largest_spacing: f64,
    /// Whether the final evaluated band meets the requested geometric spacing.
    pub spacing_satisfied: bool,
    /// Largest absolute adjacent-image energy gap in Hartree, only when requested.
    pub largest_energy_gap: Option<f64>,
    /// Whether the final evaluated energies meet the requested gap; independent
    /// of geometric spacing and force convergence, and not a barrier error bound.
    pub energy_gap_satisfied: Option<bool>,
}

/// A separately evaluated endpoint optimization, before band alignment.
#[derive(Debug, Clone)]
pub struct EndpointOptimization {
    /// Fresh local curvature at the final geometry, when requested and converged.
    /// Absence is not a successful check; no distinct-basin claim is made.
    pub verification: Option<EndpointVerification>,
    /// Energy at the supplied endpoint, Hartree, captured from its first callback.
    pub initial_energy: f64,
    /// Actual energy/gradient callback count, including rejected trial steps.
    pub evaluations: usize,
    /// Final RFO geometry, energy, gradient, convergence and accepted cycles.
    pub optimized: crate::Optimized,
}

/// Native Hessian character, not a global-minimum or distinct-basin certificate.
#[derive(Debug, Clone, PartialEq)]
pub struct EndpointVerification {
    /// Negative non-rigid vibrational modes; a minimum should have none.
    pub imaginary: usize,
    /// Up to three lowest non-rigid wavenumbers, cm^-1.
    pub lowest_wavenumbers: Vec<f64>,
    /// Central-difference displacement, Bohr.
    pub step: f64,
    /// Actual additional energy/gradient callbacks, separate from RFO counts.
    pub evaluations: usize,
}

impl Band {
    /// Index of the highest-energy image.
    #[must_use]
    pub fn highest(&self) -> usize {
        self.images
            .iter()
            .enumerate()
            .fold((0, f64::NEG_INFINITY), |(best, top), (i, image)| {
                if image.energy > top {
                    (i, image.energy)
                } else {
                    (best, top)
                }
            })
            .0
    }

    /// `E(highest) − E(reactant)`, Hartree.
    ///
    /// An **estimate** of the barrier and not a barrier: the highest image sits
    /// at the saddle only when a climbing image converged there, and even then
    /// to the band's own tolerance rather than a saddle search's. It is the
    /// number to look at before deciding whether the path is the one intended,
    /// not the number to publish.
    #[must_use]
    pub fn barrier(&self) -> f64 {
        self.images[self.highest()].energy - self.images[0].energy
    }
}

/// Relax a band between two minima.
///
/// The product is superposed onto the reactant before interpolation — see
/// [`crate::align`] for why a band between misaligned structures is nonsense.
/// With `settings.endpoint_opt`, each endpoint first runs unconstrained RFO.
/// Cycle-limited refinements are retained and used, with explicit convergence
/// flags; they are not certified minima. Default endpoints remain unchanged.
/// Optional `endpoint_verify` checks fresh Hessian character only at converged
/// refinements. A mismatch is retained, not used to change either endpoint.
/// Optional `adaptive` inserts geometric midpoints under the image cap and shared
/// iteration budget. Insertion resets dynamics; final images are always evaluated.
/// When an energy-gap limit is supplied, the largest violating absolute energy
/// gap takes priority; otherwise the longest violating Cartesian segment wins.
/// Optional pruning may remove one crowded interior image if no insertion occurs;
/// endpoints, the current climbing image, first highest interior image and strict
/// sampled energy extrema are protected. Removal also resets dynamics and is
/// followed by a fresh evaluation, under the same global iteration budget.
/// Satisfied sampling thresholds are not reaction-path or energy-error certificates.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for invalid settings or endpoints whose
/// atoms do not correspond or workspace sizes overflow, and propagates closure,
/// memory-admission, cancellation and eigensolver errors. The optional endpoint
/// path and adaptive mode reserve conservative optimizer/trace/band scratch
/// (including the requested image cap) before callbacks; returned data
/// is caller-owned. No partial band is returned after a callback failure.
pub fn run<F>(
    ctx: &Ctx,
    reactant: &Molecule,
    product: &Molecule,
    settings: Settings,
    energy_gradient: F,
) -> Result<Band>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    ctx.check_cancelled()?;
    settings.validate()?;
    check_correspondence(reactant, product)?;
    let _adaptive_workspace = if settings.adaptive.is_some() && settings.endpoint_opt.is_none() {
        Some(admit_endpoints(
            ctx,
            reactant,
            settings,
            crate::Settings::default(),
        )?)
    } else {
        None
    };
    if let Some(opt) = settings.endpoint_opt {
        let _workspace = admit_endpoints(ctx, reactant, settings, opt)?;
        let mut first = refine_endpoint(ctx, "neb/reactant-opt", reactant, opt, &energy_gradient)?;
        let mut last = refine_endpoint(ctx, "neb/product-opt", product, opt, &energy_gradient)?;
        if let Some(step) = settings.endpoint_verify {
            for (name, endpoint) in [
                ("neb/reactant-verify", &mut first),
                ("neb/product-verify", &mut last),
            ] {
                verify_endpoint(&ctx.stage(name), endpoint, step, &energy_gradient)?;
            }
        }
        let mut band = run_band(
            ctx,
            &first.optimized.molecule,
            &last.optimized.molecule,
            settings,
            &energy_gradient,
        )?;
        band.endpoint_optimizations = Some([first, last]);
        return Ok(band);
    }
    run_band(ctx, reactant, product, settings, &energy_gradient)
}

/// Admit optimizer scratch, retained traces and the band before any callback.
fn admit_endpoints<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    band: Settings,
    opt: crate::Settings,
) -> Result<Reservation<'a>> {
    let overflow = || QError::InvalidInput {
        field: if band.endpoint_opt.is_some() {
            "neb.endpoint_opt"
        } else {
            "neb.adaptive"
        }
        .into(),
        message: "endpoint/band workspace size overflow".into(),
    };
    let n = (mol.atoms.len() as u64)
        .checked_mul(3)
        .ok_or_else(overflow)?;
    // Conservative dense RFO/eigensolver scratch, linear band workspaces and
    // both geometrically growing accepted-cycle traces. Evaluator memory is
    // admitted independently by its chemistry kernels.
    let matrices = n
        .checked_mul(n)
        .and_then(|v| {
            v.checked_mul(if band.endpoint_verify.is_some() {
                64 * 8
            } else {
                32 * 8
            })
        })
        .ok_or_else(overflow)?;
    let images = (band.adaptive.map_or(band.images, |a| a.max_images) as u64)
        .checked_add(2)
        .ok_or_else(overflow)?;
    let linear = n
        .checked_mul(images)
        .and_then(|v| v.checked_mul(if band.adaptive.is_some() { 256 } else { 128 }))
        .ok_or_else(overflow)?;
    let trace_cycles = if band.adaptive.is_some() && band.interpolation == Interpolation::Idpp {
        opt.max_cycles.max(IDPP_CYCLES)
    } else {
        opt.max_cycles
    };
    let traces = (trace_cycles as u64)
        .checked_mul(4 * size_of::<crate::Cycle>() as u64)
        .ok_or_else(overflow)?;
    let bytes = matrices
        .checked_add(linear)
        .and_then(|v| v.checked_add(traces))
        .and_then(|v| v.checked_add(4096))
        .ok_or_else(overflow)?;
    Reservation::new(ctx, bytes)
}

fn refine_endpoint<F>(
    ctx: &Ctx,
    name: &str,
    mol: &Molecule,
    settings: crate::Settings,
    evaluate: &F,
) -> Result<EndpointOptimization>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let stage = ctx.stage(name);
    let initial = std::cell::Cell::new(None);
    let evaluations = std::cell::Cell::new(0_usize);
    let optimized = crate::run(&stage, mol, settings, |c, m| {
        c.check_cancelled()?;
        let value = evaluate(c, m)?;
        c.check_cancelled()?;
        if initial.get().is_none() {
            initial.set(Some(value.0));
        }
        evaluations.set(evaluations.get() + 1);
        Ok(value)
    })?;
    Ok(EndpointOptimization {
        verification: None,
        initial_energy: initial.get().ok_or_else(|| QError::Internal {
            location: "neb endpoint optimization".into(),
            message: "optimizer returned without an energy evaluation".into(),
        })?,
        evaluations: evaluations.get(),
        optimized,
    })
}

fn verify_endpoint<F>(
    ctx: &Ctx,
    endpoint: &mut EndpointOptimization,
    step: f64,
    evaluate: &F,
) -> Result<()>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    ctx.check_cancelled()?;
    if !endpoint.optimized.converged {
        return Ok(());
    }
    let mol = &endpoint.optimized.molecule;
    let calls = std::cell::Cell::new(0);
    let hessian = crate::hessian::build(ctx, mol, step, |c, moved| {
        c.check_cancelled()?;
        let (energy, gradient) = evaluate(c, moved)?;
        c.check_cancelled()?;
        if !energy.is_finite()
            || gradient.len() != moved.atoms.len()
            || gradient.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(QError::Numeric {
                operation: "neb endpoint verification".into(),
                message: "expected a finite energy and one finite Cartesian gradient per atom"
                    .into(),
            });
        }
        calls.set(calls.get() + 1);
        Ok((energy, gradient))
    })?;
    if !hessian.matrix.all_finite() {
        return Err(QError::Numeric {
            operation: "neb endpoint verification".into(),
            message: "non-finite Cartesian Hessian".into(),
        });
    }
    let modes = crate::vibrations::run(ctx, mol, &hessian.matrix)?;
    endpoint.verification = Some(EndpointVerification {
        imaginary: modes.imaginary,
        lowest_wavenumbers: modes.wavenumbers.into_iter().take(3).collect(),
        step,
        evaluations: calls.get(),
    });
    Ok(())
}

fn run_band<F>(
    ctx: &Ctx,
    reactant: &Molecule,
    product: &Molecule,
    settings: Settings,
    energy_gradient: &F,
) -> Result<Band>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let stage = ctx.stage("neb");
    let ctx = &*stage;

    let aligned = crate::align::superpose(ctx, reactant, product)?;
    let mut coordinates = initial_path(ctx, reactant, &aligned, &settings)?;
    let mut count = coordinates.len();
    let dimension = coordinates[0].len();

    // Endpoints stay fixed during the band, so each is evaluated once here.
    let (first_energy, _) = checked_evaluation(ctx, reactant, energy_gradient)?;
    let (last_energy, _) = checked_evaluation(ctx, &aligned, energy_gradient)?;

    let mut velocity = vec![vec![0.0; dimension]; count];
    let mut dt = FIRE_DT;
    let mut mix = FIRE_MIX;
    let mut downhill = 0_usize;
    let mut climbing: Option<usize> = None;
    let mut energies = vec![0.0; count];
    let mut forces = vec![vec![0.0; dimension]; count];
    let mut perpendicular = vec![0.0; count];
    let mut converged = false;
    let mut iterations = 0;
    let mut insertions = 0;
    let mut removals = 0;

    for iteration in 0..settings.max_iterations {
        ctx.check_cancelled()?;
        iterations = iteration + 1;
        energies[0] = first_energy;
        energies[count - 1] = last_energy;
        let gradients =
            evaluate_interior(ctx, reactant, &coordinates, &mut energies, &energy_gradient)?;

        for i in 1..count - 1 {
            let tangent = tangent(&coordinates, &energies, i);
            let modes = RigidModes::of(&rebuild(reactant, &coordinates[i])?);
            forces[i] = nudged(
                &coordinates,
                &gradients[i],
                &tangent,
                i,
                settings.spring,
                climbing == Some(i),
            );
            // The band must not drift or turn as a whole; a translating image
            // moves relative to its neighbours and corrupts every tangent that
            // touches it.
            modes.purge(&mut forces[i]);
            perpendicular[i] = max_abs(&forces[i]);
        }

        let largest = (1..count - 1)
            .map(|i| perpendicular[i])
            .fold(0.0_f64, f64::max);
        record_iteration(ctx, iterations, &energies, largest);
        let changes = if iteration + 1 < settings.max_iterations {
            adapt_images(&mut coordinates, &energies, climbing, settings.adaptive)?
        } else {
            (0, 0)
        };
        if changes != (0, 0) {
            // The topology changed. Do not apply forces from the old neighbours
            // or carry momentum/climbing indices into the new band.
            count = coordinates.len();
            velocity = vec![vec![0.0; dimension]; count];
            forces = vec![vec![0.0; dimension]; count];
            energies = vec![0.0; count];
            perpendicular = vec![0.0; count];
            (dt, mix, downhill, climbing) = (FIRE_DT, FIRE_MIX, 0, None);
            insertions += changes.0;
            removals += changes.1;
            continue;
        }
        // Two phases, and the ordering is the whole of it. A band is relaxed
        // onto the path first; only then does one image climb it. Engaging the
        // climbing image before the band has settled sends it up a path that is
        // not yet the reaction path, and it arrives somewhere else.
        //
        // Which means convergence must NOT be declared while climbing is
        // enabled and has not yet engaged: the band would stop having merely
        // *bracketed* the saddle, and report that bracket as a barrier. That is
        // what happened here before this restructuring — the band converged on
        // its second iteration and the climbing image never engaged at all.
        let settled = largest <= settings.max_force || largest < settings.climb_threshold;
        if settings.climbing && climbing.is_none() && settled {
            climbing = Some(highest_interior(&energies));
        } else if largest <= settings.max_force {
            converged = true;
            break;
        }

        // Do not return a newly stepped geometry with the previous point's
        // energy and force when the iteration budget is exhausted.
        if iteration + 1 == settings.max_iterations {
            break;
        }
        fire(
            &mut coordinates,
            &mut velocity,
            &forces,
            &mut dt,
            &mut mix,
            &mut downhill,
            settings.max_step,
        );
    }

    let images = collect_images(reactant, &coordinates, &energies, &perpendicular)?;
    Ok(Band {
        adaptive: adaptation(
            &coordinates,
            &energies,
            settings.adaptive,
            insertions,
            removals,
        )?,
        endpoint_optimizations: None,
        images,
        climbing,
        converged,
        iterations,
    })
}

fn record_iteration(ctx: &Ctx, iterations: usize, energies: &[f64], largest: f64) {
    ctx.partial(
        Some(u64::try_from(iterations).unwrap_or(u64::MAX)),
        Some(
            energies[1..energies.len() - 1]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max),
        ),
        None,
        Detail::OptCycle {
            energy: energies.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            max_force: largest,
            max_displacement: 0.0,
        },
    );
}

fn cartesian_spacing(a: &[f64], b: &[f64]) -> Result<f64> {
    let spacing = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |length, (a, b)| length.hypot(a - b));
    if !spacing.is_finite() {
        return Err(QError::Numeric {
            operation: "neb adaptive spacing".into(),
            message: "non-finite adjacent-image Cartesian distance".into(),
        });
    }
    Ok(spacing)
}

/// Lowest segment index wins exact ties; all arithmetic is in fixed atom order.
fn longest_segment(coordinates: &[Vec<f64>]) -> Result<(usize, f64)> {
    let mut longest = (0, 0.0);
    for (i, pair) in coordinates.windows(2).enumerate() {
        let spacing = cartesian_spacing(&pair[0], &pair[1])?;
        if spacing > longest.1 {
            longest = (i, spacing);
        }
    }
    Ok(longest)
}

/// Fixed-order absolute differences, independent of the sign of the energy slope.
fn largest_energy_gap(energies: &[f64]) -> Result<(usize, f64)> {
    let mut largest = (0, 0.0);
    for (i, pair) in energies.windows(2).enumerate() {
        let gap = (pair[1] - pair[0]).abs();
        if !gap.is_finite() {
            return Err(QError::Numeric {
                operation: "neb adaptive energy gap".into(),
                message: "non-finite adjacent-image energy difference".into(),
            });
        }
        if gap > largest.1 {
            largest = (i, gap);
        }
    }
    Ok(largest)
}

fn insert_midpoint(
    coordinates: &mut Vec<Vec<f64>>,
    energies: &[f64],
    adaptive: Option<Adaptive>,
) -> Result<bool> {
    let Some(a) = adaptive else {
        return Ok(false);
    };
    let (geometric_index, spacing) = longest_segment(coordinates)?;
    let energy_candidate = a
        .max_energy_gap
        .map(|limit| largest_energy_gap(energies).map(|(i, gap)| (gap > limit).then_some(i)))
        .transpose()?
        .flatten();
    if coordinates.len() - 2 >= a.max_images
        || (energy_candidate.is_none() && spacing <= a.max_spacing)
    {
        return Ok(false);
    }
    let index = energy_candidate.unwrap_or(geometric_index);
    let midpoint = coordinates[index]
        .iter()
        .zip(&coordinates[index + 1])
        .map(|(a, b)| 0.5 * a + 0.5 * b)
        .collect();
    coordinates.insert(index + 1, midpoint);
    Ok(true)
}

/// Insert first when permitted; otherwise remove at most one crowded image.
fn adapt_images(
    coordinates: &mut Vec<Vec<f64>>,
    energies: &[f64],
    climbing: Option<usize>,
    adaptive: Option<Adaptive>,
) -> Result<(usize, usize)> {
    if insert_midpoint(coordinates, energies, adaptive)? {
        return Ok((1, 0));
    }
    Ok((
        0,
        usize::from(remove_image(coordinates, energies, climbing, adaptive)?),
    ))
}

/// First highest interior image in the fixed band order; endpoints excluded.
fn highest_interior(energies: &[f64]) -> usize {
    (1..energies.len() - 1).fold(1, |best, i| {
        if energies[i] > energies[best] {
            i
        } else {
            best
        }
    })
}

fn remove_image(
    coordinates: &mut Vec<Vec<f64>>,
    energies: &[f64],
    climbing: Option<usize>,
    adaptive: Option<Adaptive>,
) -> Result<bool> {
    let Some(a) = adaptive else {
        return Ok(false);
    };
    let Some(p) = a.prune else {
        return Ok(false);
    };
    let count = coordinates.len();
    if count - 2 <= p.min_images {
        return Ok(false);
    }
    // Preserve the first highest interior image even before climbing engages.
    let highest = highest_interior(energies);
    let mut best = None;
    let mut shortest = f64::INFINITY;
    for i in 1..count - 1 {
        if i == highest
            || climbing == Some(i)
            || energies[i] < energies[i - 1].min(energies[i + 1])
            || energies[i] > energies[i - 1].max(energies[i + 1])
        {
            continue;
        }
        let left = cartesian_spacing(&coordinates[i - 1], &coordinates[i])?;
        let right = cartesian_spacing(&coordinates[i], &coordinates[i + 1])?;
        if left > p.min_spacing
            || right > p.min_spacing
            || cartesian_spacing(&coordinates[i - 1], &coordinates[i + 1])? > a.max_spacing
        {
            continue;
        }
        if let Some(limit) = a.max_energy_gap {
            let merged = largest_energy_gap(&[energies[i - 1], energies[i + 1]])?.1;
            if merged > limit {
                continue;
            }
        }
        let spacing = left + right;
        if spacing < shortest {
            best = Some(i);
            shortest = spacing;
        }
    }
    if let Some(i) = best {
        coordinates.remove(i);
        Ok(true)
    } else {
        Ok(false)
    }
}

fn adaptation(
    coordinates: &[Vec<f64>],
    energies: &[f64],
    adaptive: Option<Adaptive>,
    insertions: usize,
    removals: usize,
) -> Result<Option<Adaptation>> {
    adaptive
        .map(|settings| {
            let largest_spacing = longest_segment(coordinates)?.1;
            let energy_gap = settings
                .max_energy_gap
                .map(|limit| largest_energy_gap(energies).map(|(_, gap)| (gap, gap <= limit)))
                .transpose()?;
            Ok(Adaptation {
                settings,
                insertions,
                removals,
                largest_spacing,
                spacing_satisfied: largest_spacing <= settings.max_spacing,
                largest_energy_gap: energy_gap.map(|(gap, _)| gap),
                energy_gap_satisfied: energy_gap.map(|(_, satisfied)| satisfied),
            })
        })
        .transpose()
}

/// Retain one consistent evaluated geometry/energy/force snapshot per image.
fn collect_images(
    template: &Molecule,
    coordinates: &[Vec<f64>],
    energies: &[f64],
    forces: &[f64],
) -> Result<Vec<Image>> {
    coordinates
        .iter()
        .enumerate()
        .map(|(i, coordinate)| {
            Ok(Image {
                molecule: rebuild(template, coordinate)?,
                energy: energies[i],
                max_force: forces[i],
            })
        })
        .collect()
}

/// Energy and gradient at every interior image.
///
/// The endpoints are minima that never move, so they are evaluated once before
/// the loop and their energies passed in rather than recomputed — which is `2`
/// gradients saved per iteration out of `N`, and more importantly keeps the
/// endpoints exactly fixed rather than merely nearly so.
fn evaluate_interior<F>(
    ctx: &Ctx,
    template: &Molecule,
    coordinates: &[Vec<f64>],
    energies: &mut [f64],
    energy_gradient: &F,
) -> Result<Vec<Vec<f64>>>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let count = coordinates.len();
    let mut gradients = vec![Vec::new(); count];
    for i in 1..count - 1 {
        let image = rebuild(template, &coordinates[i])?;
        let (energy, gradient) = checked_evaluation(ctx, &image, energy_gradient)?;
        energies[i] = energy;
        gradients[i] = flatten(&gradient);
    }
    Ok(gradients)
}

fn checked_evaluation<F>(ctx: &Ctx, mol: &Molecule, evaluate: &F) -> Result<(f64, Vec<[f64; 3]>)>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    ctx.check_cancelled()?;
    let (energy, gradient) = evaluate(ctx, mol)?;
    ctx.check_cancelled()?;
    if !energy.is_finite()
        || gradient.len() != mol.atoms.len()
        || gradient.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(QError::Numeric {
            operation: "neb image evaluation".into(),
            message: "expected a finite energy and one finite Cartesian gradient per atom".into(),
        });
    }
    Ok((energy, gradient))
}

/// The improved tangent of Henkelman and Jónsson.
///
/// The obvious tangent — the normalized difference of the neighbours — makes the
/// band develop kinks wherever the energy along it is steep, because it mixes
/// the two segments equally regardless of which one the path is actually
/// following. The improved form takes the segment that leads *uphill* where the
/// image sits on a slope, and a weighted mix only at a local extremum.
fn tangent(coordinates: &[Vec<f64>], energies: &[f64], i: usize) -> Vec<f64> {
    let forward: Vec<f64> = coordinates[i + 1]
        .iter()
        .zip(&coordinates[i])
        .map(|(a, b)| a - b)
        .collect();
    let backward: Vec<f64> = coordinates[i]
        .iter()
        .zip(&coordinates[i - 1])
        .map(|(a, b)| a - b)
        .collect();

    let (previous, here, next) = (energies[i - 1], energies[i], energies[i + 1]);
    let mut tangent = if next > here && here > previous {
        forward
    } else if next < here && here < previous {
        backward
    } else {
        let high = (next - here).abs().max((previous - here).abs());
        let low = (next - here).abs().min((previous - here).abs());
        let (a, b) = if next > previous {
            (high, low)
        } else {
            (low, high)
        };
        forward
            .iter()
            .zip(&backward)
            .map(|(f, r)| a * f + b * r)
            .collect()
    };
    let magnitude = norm(&tangent);
    if magnitude > f64::MIN_POSITIVE {
        for t in &mut tangent {
            *t /= magnitude;
        }
    }
    tangent
}

/// The nudged force on one image.
fn nudged(
    coordinates: &[Vec<f64>],
    gradient: &[f64],
    tangent: &[f64],
    i: usize,
    spring: f64,
    climbing: bool,
) -> Vec<f64> {
    let along = dot(gradient, tangent);
    if climbing {
        // The parallel component is *inverted* rather than removed, so this
        // image climbs the path while the others hold it. No spring acts on it:
        // a spring would pull it back toward its neighbours, which is exactly
        // the motion that must not happen.
        return gradient
            .iter()
            .zip(tangent)
            .map(|(g, t)| -g + 2.0 * along * t)
            .collect();
    }
    let ahead = distance(&coordinates[i + 1], &coordinates[i]);
    let behind = distance(&coordinates[i], &coordinates[i - 1]);
    let stretch = spring * (ahead - behind);
    gradient
        .iter()
        .zip(tangent)
        .map(|(g, t)| -g + along * t + stretch * t)
        .collect()
}

/// One FIRE step over the whole band.
///
/// Damped dynamics rather than a quasi-Newton step, because the NEB force is a
/// projection and no function has it as a gradient — a Hessian model would be a
/// model of something that does not exist. FIRE needs only a force.
fn fire(
    coordinates: &mut [Vec<f64>],
    velocity: &mut [Vec<f64>],
    forces: &[Vec<f64>],
    dt: &mut f64,
    mix: &mut f64,
    downhill: &mut usize,
    max_step: f64,
) {
    let interior = 1..coordinates.len() - 1;
    let power: f64 = interior
        .clone()
        .map(|i| dot(&forces[i], &velocity[i]))
        .sum();

    if power > 0.0 {
        for i in interior.clone() {
            let (speed, magnitude) = (norm(&velocity[i]), norm(&forces[i]));
            if magnitude > f64::MIN_POSITIVE {
                for (v, f) in velocity[i].iter_mut().zip(&forces[i]) {
                    *v = (1.0 - *mix) * *v + *mix * speed * f / magnitude;
                }
            }
        }
        *downhill += 1;
        if *downhill > FIRE_DELAY {
            *dt = (*dt * FIRE_GROW).min(FIRE_DT_MAX);
            *mix *= FIRE_MIX_DECAY;
        }
    } else {
        // Uphill: throw the velocity away rather than damping it. Keeping any of
        // it carries the band past the point it just overshot.
        for i in interior.clone() {
            for v in &mut velocity[i] {
                *v = 0.0;
            }
        }
        *dt *= FIRE_SHRINK;
        *mix = FIRE_MIX;
        *downhill = 0;
    }

    for i in interior {
        for (v, f) in velocity[i].iter_mut().zip(&forces[i]) {
            *v += *dt * f;
        }
        let mut step: Vec<f64> = velocity[i].iter().map(|v| *dt * v).collect();
        let length = norm(&step);
        if length > max_step {
            let scale = max_step / length;
            for component in &mut step {
                *component *= scale;
            }
        }
        for (x, s) in coordinates[i].iter_mut().zip(&step) {
            *x += s;
        }
    }
}

/// A straight-line band between two aligned structures.
///
/// Linear interpolation, which is what every implementation starts with and is
/// adequate whenever the two structures are not related by a large rotation of
/// part of the molecule. Image-dependent pair potential (IDPP) interpolation is
/// the standard improvement and is not implemented; the failure it fixes is a
/// starting band with atoms passing through one another, which shows up as an
/// enormous energy on an interior image.
fn interpolate(reactant: &Molecule, product: &Molecule, interior: usize) -> Vec<Vec<f64>> {
    let start = coordinates(reactant);
    let end = coordinates(product);
    let count = interior + 2;
    (0..count)
        .map(|i| {
            let t = i as f64 / (count - 1) as f64;
            start
                .iter()
                .zip(&end)
                .map(|(a, b)| a + t * (b - a))
                .collect()
        })
        .collect()
}

/// The initial path, drawn as the settings ask.
fn initial_path(
    ctx: &Ctx,
    reactant: &Molecule,
    product: &Molecule,
    settings: &Settings,
) -> Result<Vec<Vec<f64>>> {
    match settings.interpolation {
        Interpolation::Linear => Ok(interpolate(reactant, product, settings.images)),
        Interpolation::Idpp => idpp(ctx, reactant, product, settings.images),
    }
}

/// Cycles the pair-potential minimization of one image may take.
const IDPP_CYCLES: usize = 200;

/// The image-dependent pair potential path: the linear path, each interior
/// image then relaxed on its own pair potential. See [`Interpolation`].
///
/// The endpoints are the endpoints. An image that does not converge in
/// [`IDPP_CYCLES`] is used as it stands: it is a starting path, and where
/// it got to is closer to the pairwise targets than where it started.
fn idpp(
    ctx: &Ctx,
    reactant: &Molecule,
    product: &Molecule,
    interior: usize,
) -> Result<Vec<Vec<f64>>> {
    let mut path = interpolate(reactant, product, interior);
    let count = path.len();
    let start = pair_distances(reactant);
    let end = pair_distances(product);
    // The optimizer reports every cycle as progress; a few hundred cycles of
    // a pair potential are not something a caller's stream should carry.
    let quiet = ctx
        .child("idpp")
        .with_progress(std::sync::Arc::new(qemicore_common::ctx::NullProgress));
    for (k, image) in path.iter_mut().enumerate().take(count - 1).skip(1) {
        let t = k as f64 / (count - 1) as f64;
        let targets: Vec<f64> = start
            .iter()
            .zip(&end)
            .map(|(a, b)| a + t * (b - a))
            .collect();
        let guess = rebuild(reactant, image)?;
        let settings = crate::rfo::Settings {
            max_cycles: IDPP_CYCLES,
            ..crate::rfo::Settings::default()
        };
        let relaxed = crate::rfo::run(&quiet, &guess, settings, |_, mol| {
            Ok(pair_potential(mol, &targets))
        })?;
        *image = coordinates(&relaxed.molecule);
    }
    Ok(path)
}

/// Every pair's distance, `i < j` in row order.
fn pair_distances(mol: &Molecule) -> Vec<f64> {
    let n = mol.atoms.len();
    let mut out = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            out.push(mol.atoms[i].position.distance(&mol.atoms[j].position));
        }
    }
    out
}

/// `S = Σ_{i<j} w(t_ij)(d_ij − t_ij)²` with `w = t⁻⁴`, and its gradient.
fn pair_potential(mol: &Molecule, targets: &[f64]) -> (f64, Vec<[f64; 3]>) {
    let n = mol.atoms.len();
    let mut energy = 0.0;
    let mut gradient = vec![[0.0; 3]; n];
    let mut pair = 0;
    for i in 0..n {
        for j in (i + 1)..n {
            let target = targets[pair];
            pair += 1;
            let (a, b) = (&mol.atoms[i].position, &mol.atoms[j].position);
            let d = [a.x - b.x, a.y - b.y, a.z - b.z];
            let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let weight = target.powi(-4);
            let miss = distance - target;
            energy += weight * miss * miss;
            if distance > 0.0 {
                let factor = 2.0 * weight * miss / distance;
                for k in 0..3 {
                    gradient[i][k] += factor * d[k];
                    gradient[j][k] -= factor * d[k];
                }
            }
        }
    }
    (energy, gradient)
}

fn check_correspondence(reactant: &Molecule, product: &Molecule) -> Result<()> {
    if reactant.atoms.len() != product.atoms.len() {
        return Err(QError::InvalidInput {
            field: "product".into(),
            message: format!(
                "the two endpoints have {} and {} atoms; a band interpolates between \
                 corresponding atoms and there is no correspondence to use",
                reactant.atoms.len(),
                product.atoms.len()
            ),
        });
    }
    for (i, (a, b)) in reactant.atoms.iter().zip(&product.atoms).enumerate() {
        if a.z != b.z {
            return Err(QError::InvalidInput {
                field: "product".into(),
                message: format!(
                    "atom {i} is element {} in the reactant and {} in the product; the \
                     two endpoints must list the same atoms in the same order, because \
                     an image is an interpolation between atom i and atom i",
                    a.z, b.z
                ),
            });
        }
    }
    if reactant.charge != product.charge || reactant.multiplicity != product.multiplicity {
        return Err(QError::InvalidInput {
            field: "product".into(),
            message: "the two endpoints differ in charge or multiplicity, so they are not \
                      two states of one system and no path connects them"
                .into(),
        });
    }
    Ok(())
}

fn coordinates(mol: &Molecule) -> Vec<f64> {
    mol.atoms
        .iter()
        .flat_map(|a| [a.position.x, a.position.y, a.position.z])
        .collect()
}

fn rebuild(template: &Molecule, coordinates: &[f64]) -> Result<Molecule> {
    let mut atoms = Vec::with_capacity(template.atoms.len());
    for (i, source) in template.atoms.iter().enumerate() {
        let position = Point::bohr(
            coordinates[3 * i],
            coordinates[3 * i + 1],
            coordinates[3 * i + 2],
        );
        if !(position.x.is_finite() && position.y.is_finite() && position.z.is_finite()) {
            return Err(QError::Numeric {
                operation: "neb image".into(),
                message: format!("image atom {i} is at a non-finite position"),
            });
        }
        atoms.push(Atom {
            z: source.z,
            position,
        });
    }
    Molecule::new(atoms, template.charge, template.multiplicity)
}

fn flatten(gradient: &[[f64; 3]]) -> Vec<f64> {
    gradient.iter().flat_map(|t| t.iter().copied()).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The double well the saddle and IRC modules are tested on.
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

    /// The two minima of the surface, found rather than typed.
    fn endpoints() -> (Molecule, Molecule) {
        let ctx = Ctx::new();
        let s = surface();
        let relax = |start| {
            crate::rfo::run(&ctx, &start, crate::Settings::default(), |_, m| {
                Ok(s.evaluate(m))
            })
            .expect("minimum")
            .molecule
        };
        (relax(chain([0.0, 1.0, 3.6])), relax(chain([0.0, 2.6, 3.6])))
    }

    fn band(settings: Settings) -> Band {
        let ctx = Ctx::new();
        let s = surface();
        let (reactant, product) = endpoints();
        run(
            &ctx,
            &reactant,
            &product,
            settings,
            |_, m| Ok(s.evaluate(m)),
        )
        .expect("band")
    }

    #[test]
    fn pruning_protects_endpoints_climbing_and_sampled_extrema_with_stable_ties() {
        let a = Some(Adaptive {
            prune: Some(Prune {
                min_images: 1,
                min_spacing: 1.0,
            }),
            max_images: 6,
            max_spacing: 3.0,
            max_energy_gap: None,
        });
        let points: Vec<_> = (0..6).map(|i| vec![f64::from(i)]).collect();
        for (climbing, removed) in [(None, 2.0), (Some(2), 3.0)] {
            let mut pruned = points.clone();
            assert!(remove_image(&mut pruned, &[0.0; 6], climbing, a).unwrap());
            assert!(!pruned.contains(&vec![removed]));
            assert_eq!(pruned.first(), points.first());
            assert_eq!(pruned.last(), points.last());
            assert!(pruned.contains(&points[1])); // First highest interior image.
        }
        let mut extrema = points[..5].to_vec();
        let mut crowded: Vec<_> = [0.0, 1.0, 2.0, 2.2, 2.4, 3.4].map(|x| vec![x]).into();
        assert!(remove_image(&mut crowded, &[0.0; 6], None, a).unwrap());
        assert!(!crowded.contains(&vec![2.2])); // Shortest two-segment sum, not first eligible.
        assert!(!remove_image(&mut extrema, &[0.0, 2.0, 1.0, 2.0, 0.0], None, a).unwrap());
        let mut floor = points[..3].to_vec();
        assert!(!remove_image(&mut floor, &[0.0; 3], None, a).unwrap());
        let mut sparse = vec![vec![0.0], vec![2.0], vec![4.0], vec![6.0]];
        assert!(!remove_image(&mut sparse, &[0.0; 4], None, a).unwrap());
    }

    #[test]
    fn pruning_respects_merged_energy_gaps_and_insertion_priority() {
        let points: Vec<_> = (0..6).map(|i| vec![f64::from(i)]).collect();
        let energies = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let mut a = Adaptive {
            prune: Some(Prune {
                min_images: 1,
                min_spacing: 1.0,
            }),
            max_images: 6,
            max_spacing: 3.0,
            max_energy_gap: Some(1.5),
        };
        assert!(!remove_image(&mut points.clone(), &energies, None, Some(a)).unwrap());
        a.max_energy_gap = Some(2.0);
        let mut pruned = points.clone();
        assert!(remove_image(&mut pruned, &energies, None, Some(a)).unwrap());
        assert!(!pruned.contains(&points[1]));
        // Pruning must not immediately trigger geometric or energetic reinsertion.
        assert!(!insert_midpoint(&mut pruned, &[0.0, 2.0, 3.0, 4.0, 5.0], Some(a)).unwrap());
        a.max_energy_gap = Some(0.5);
        assert_eq!(
            adapt_images(&mut points.clone(), &energies, None, Some(a)).unwrap(),
            (1, 0)
        );
        // At capacity, safe pruning elsewhere can free one slot for a later iteration.
        a.max_images = 4;
        a.max_energy_gap = Some(1.0);
        let mut band = points;
        assert_eq!(
            adapt_images(&mut band, &[0.0, 5.0, 5.1, 5.2, 5.3, 5.4], None, Some(a)).unwrap(),
            (0, 1)
        );
        assert_eq!(
            adapt_images(&mut band, &[0.0, 5.0, 5.2, 5.3, 5.4], None, Some(a)).unwrap(),
            (1, 0)
        );
    }

    #[test]
    fn pruning_iteration_budgets_return_reevaluated_survivors_and_obey_floor() {
        let (reactant, product) = (chain([0.0, 1.0, 3.6]), chain([0.0, 2.6, 3.6]));
        for (iterations, removals, evaluations) in [(1, 0, 7), (2, 1, 11), (3, 2, 14), (6, 4, 17)] {
            let ctx = Ctx::new();
            let calls = std::cell::RefCell::new(Vec::new());
            let band = run(
                &ctx,
                &reactant,
                &product,
                Settings {
                    images: 5,
                    max_iterations: iterations,
                    climbing: false,
                    max_force: 1e6,
                    adaptive: Some(Adaptive {
                        prune: Some(Prune {
                            min_images: 1,
                            min_spacing: 10.0,
                        }),
                        max_images: 5,
                        max_spacing: 100.0,
                        max_energy_gap: Some(0.1),
                    }),
                    ..Settings::default()
                },
                |_, m| {
                    calls.borrow_mut().push(coordinates(m));
                    Ok((1.0, vec![[0.0; 3]; 3]))
                },
            )
            .unwrap();
            let a = band.adaptive.as_ref().unwrap();
            assert_eq!((a.insertions, a.removals), (0, removals));
            assert_eq!(band.images.len(), 7 - removals);
            assert_eq!(calls.borrow().len(), evaluations);
            assert_eq!(band.iterations, iterations.min(5));
            assert!(band.converged);
            for image in &band.images {
                assert_eq!(image.energy.to_bits(), 1.0_f64.to_bits());
                assert!(calls.borrow().contains(&coordinates(&image.molecule)));
                assert!(image.max_force.is_finite());
            }
            let interiors: Vec<_> = band.images[1..band.images.len() - 1]
                .iter()
                .map(|image| coordinates(&image.molecule))
                .collect();
            assert_eq!(
                &calls.borrow()[evaluations - interiors.len()..],
                interiors.as_slice()
            );
            assert_eq!(band.images.first().unwrap().molecule, reactant);
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn pruning_validates_before_callbacks_and_releases_workspace_after_removal_failures() {
        let mol = chain([0.0, 1.0, 3.6]);
        let settings = Settings {
            images: 3,
            max_iterations: 2,
            adaptive: Some(Adaptive {
                prune: Some(Prune {
                    min_images: 1,
                    min_spacing: 10.0,
                }),
                max_images: 1000,
                max_spacing: 100.0,
                max_energy_gap: None,
            }),
            ..Settings::default()
        };
        for (min_images, min_spacing) in [
            (0, 1.0),
            (4, 1.0),
            (1, 0.0),
            (1, -1.0),
            (1, 50.0),
            (1, f64::NAN),
            (1, f64::INFINITY),
        ] {
            let mut invalid = settings;
            invalid.adaptive.as_mut().unwrap().prune = Some(Prune {
                min_images,
                min_spacing,
            });
            assert_eq!(
                run(&Ctx::new(), &mol, &mol, invalid, |_, _| panic!(
                    "validate first"
                ))
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
        }
        for kind in 0..4 {
            let ctx = Ctx::new();
            let calls = std::cell::Cell::new(0);
            let error = run(&ctx, &mol, &mol, settings, |c, _| {
                assert!(c.memory().used() > 1_048_576);
                calls.set(calls.get() + 1);
                if calls.get() == 6 {
                    match kind {
                        0 => c.cancel_token().cancel(),
                        1 => return Ok((f64::NAN, vec![[0.0; 3]; 3])),
                        2 => return Ok((1.0, vec![[0.0; 3]; 2])),
                        _ => {
                            return Err(QError::Numeric {
                                operation: "pruned image".into(),
                                message: "test".into(),
                            });
                        }
                    }
                }
                Ok((1.0, vec![[0.0; 3]; 3]))
            })
            .unwrap_err();
            assert_eq!(calls.get(), 6);
            assert_eq!(
                error.code(),
                if kind == 0 { "CANCELLED" } else { "NUMERIC" }
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn energy_gap_insertion_prioritizes_energy_then_geometry_with_stable_ties() {
        let points = vec![vec![0.0], vec![4.0], vec![5.0]];
        let adaptive = Some(Adaptive {
            prune: None,
            max_images: 4,
            max_spacing: 2.0,
            max_energy_gap: Some(1.0),
        });
        for (energies, midpoint) in [
            ([0.0, 1.0, 4.0], 4.5),       // Energy outranks the longer first segment.
            ([4.0, 3.0, 0.0], 4.5),       // Descending energies use absolute differences.
            ([100.0, 101.0, 104.0], 4.5), // Constant offsets do not set the scale.
            ([0.0, 2.0, 0.0], 2.0),       // Equal energy gaps choose the first segment.
            ([0.0, 1.0, 2.0], 2.0),       // Satisfied energy threshold falls back to geometry.
        ] {
            let mut refined = points.clone();
            assert!(insert_midpoint(&mut refined, &energies, adaptive).unwrap());
            assert!(refined.contains(&vec![midpoint]));
            for original in &points {
                assert!(refined.contains(original));
            }
        }
        let mut short = vec![vec![0.0], vec![1.0], vec![2.0]];
        assert!(!insert_midpoint(&mut short, &[0.0, 1.0, 2.0], adaptive).unwrap());
        assert_eq!(largest_energy_gap(&[0.0, 0.0, 0.0]).unwrap(), (0, 0.0));
        for energies in [[-f64::MAX, f64::MAX], [0.0, f64::NAN]] {
            assert!(largest_energy_gap(&energies).is_err());
        }
    }

    #[test]
    fn energy_gap_iteration_limits_retain_evaluated_snapshots() {
        let (reactant, product) = (chain([0.0, 1.0, 3.6]), chain([0.0, 2.6, 3.6]));
        let evaluate = |m: &Molecule| {
            let gap = m.atoms[1].position.z - m.atoms[0].position.z;
            (gap, vec![[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [0.0; 3]])
        };
        for (iterations, cap, insertions, evaluations) in
            [(1, 3, 0, 3), (2, 3, 1, 5), (3, 3, 2, 8), (3, 1, 0, 3)]
        {
            let ctx = Ctx::new();
            let calls = std::cell::Cell::new(0);
            let band = run(
                &ctx,
                &reactant,
                &product,
                Settings {
                    images: 1,
                    max_iterations: iterations,
                    max_force: 1e6,
                    climbing: false,
                    adaptive: Some(Adaptive {
                        prune: None,
                        max_images: cap,
                        max_spacing: 100.0,
                        max_energy_gap: Some(0.1),
                    }),
                    ..Settings::default()
                },
                |_, m| {
                    calls.set(calls.get() + 1);
                    Ok(evaluate(m))
                },
            )
            .unwrap();
            let a = band.adaptive.as_ref().unwrap();
            assert_eq!(a.insertions, insertions);
            assert_eq!(calls.get(), evaluations);
            assert!(a.spacing_satisfied);
            assert_eq!(a.energy_gap_satisfied, Some(false));
            assert!(band.converged); // Force and energy-gap criteria are independent.
            let gaps = band
                .images
                .windows(2)
                .map(|p| (p[1].energy - p[0].energy).abs())
                .fold(0.0_f64, f64::max);
            assert_eq!(a.largest_energy_gap, Some(gaps));
            for image in &band.images {
                assert_eq!(
                    image.energy.to_bits(),
                    evaluate(&image.molecule).0.to_bits()
                );
            }
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn energy_gap_invalid_controls_precede_callbacks_and_overflow_releases_memory() {
        let mol = chain([0.0, 1.0, 3.6]);
        for gap in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let settings = Settings {
                adaptive: Some(Adaptive {
                    prune: None,
                    max_images: 7,
                    max_spacing: 1.0,
                    max_energy_gap: Some(gap),
                }),
                ..Settings::default()
            };
            assert_eq!(
                run(&Ctx::new(), &mol, &mol, settings, |_, _| panic!(
                    "validate first"
                ))
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
        }
        let ctx = Ctx::new();
        let calls = std::cell::Cell::new(0);
        let error = run(
            &ctx,
            &mol,
            &mol,
            Settings {
                images: 1,
                max_iterations: 1,
                adaptive: Some(Adaptive {
                    prune: None,
                    max_images: 1000,
                    max_spacing: 1.0,
                    max_energy_gap: Some(0.1),
                }),
                ..Settings::default()
            },
            |_, _| {
                calls.set(calls.get() + 1);
                Ok((
                    if calls.get() == 3 {
                        f64::MAX
                    } else {
                        -f64::MAX
                    },
                    vec![[0.0; 3]; 3],
                ))
            },
        )
        .unwrap_err();
        assert_eq!(error.code(), "NUMERIC");
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn adaptive_midpoints_use_longest_segments_and_stable_ties() {
        let mut points = vec![vec![0.0, 0.0], vec![2.0, 0.0], vec![4.0, 0.0]];
        let adaptive = Some(Adaptive {
            prune: None,
            max_images: 3,
            max_energy_gap: None,
            max_spacing: 1.5,
        });
        assert!(insert_midpoint(&mut points, &[], adaptive).unwrap());
        assert_eq!(
            points,
            vec![
                vec![0.0, 0.0],
                vec![1.0, 0.0],
                vec![2.0, 0.0],
                vec![4.0, 0.0]
            ]
        );
        assert!(insert_midpoint(&mut points, &[], adaptive).unwrap());
        assert_eq!(points[3], vec![3.0, 0.0]);
        assert!(!insert_midpoint(&mut points, &[], adaptive).unwrap());
        assert!(
            !insert_midpoint(
                &mut points,
                &[],
                Some(Adaptive {
                    prune: None,
                    max_images: 3,
                    max_energy_gap: None,
                    max_spacing: 0.1
                })
            )
            .unwrap()
        );
        assert_eq!(
            longest_segment(&[vec![0.0, 0.0], vec![3.0, 4.0]]).unwrap(),
            (0, 5.0)
        );
        assert!(longest_segment(&[vec![-f64::MAX], vec![f64::MAX]]).is_err());
    }

    #[test]
    fn adaptive_iteration_budgets_never_return_unevaluated_midpoints() {
        let ctx = Ctx::new();
        let (reactant, product) = (chain([0.0, 1.0, 3.6]), chain([0.0, 2.6, 3.6]));
        let settings = Settings {
            images: 1,
            max_iterations: 1,
            climbing: false,
            ..Settings::default()
        };
        let plain = run(&ctx, &reactant, &product, settings, |_, _| {
            Ok((1.0, vec![[0.0; 3]; 3]))
        })
        .unwrap();
        let coords: Vec<_> = plain
            .images
            .iter()
            .map(|i| coordinates(&i.molecule))
            .collect();
        let spacing = longest_segment(&coords).unwrap().1;
        for (iterations, insertions, evaluations) in [(1, 0, 3), (2, 1, 5), (3, 2, 8)] {
            let calls = std::cell::RefCell::new(Vec::new());
            let band = run(
                &ctx,
                &reactant,
                &product,
                Settings {
                    max_iterations: iterations,
                    adaptive: Some(Adaptive {
                        prune: None,
                        max_images: 3,
                        max_energy_gap: None,
                        max_spacing: spacing / 1.5,
                    }),
                    ..settings
                },
                |_, m| {
                    calls.borrow_mut().push(coordinates(m));
                    Ok((1.0, vec![[0.0; 3]; 3]))
                },
            )
            .unwrap();
            let a = band.adaptive.as_ref().unwrap();
            assert_eq!(a.insertions, insertions);
            assert_eq!(band.images.len(), 3 + insertions);
            assert_eq!(band.iterations, iterations);
            assert_eq!(calls.borrow().len(), evaluations);
            assert_eq!(a.spacing_satisfied, iterations == 3);
            for image in &band.images {
                assert_eq!(image.energy.to_bits(), 1.0_f64.to_bits());
                assert!(calls.borrow().contains(&coordinates(&image.molecule)));
            }
            assert_eq!(
                band.images.first().unwrap().molecule,
                plain.images.first().unwrap().molecule
            );
            assert_eq!(
                band.images.last().unwrap().molecule,
                plain.images.last().unwrap().molecule
            );
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn adaptive_without_insertions_preserves_preparation_and_band() {
        let ctx = Ctx::new();
        let (reactant, product) = (chain([0.0, 1.0, 3.6]), chain([0.0, 2.6, 3.6]));
        let s = surface();
        for (interpolation, max_energy_gap) in [
            (Interpolation::Linear, None),
            (Interpolation::Idpp, None),
            (Interpolation::Linear, Some(100.0)),
            (Interpolation::Idpp, Some(100.0)),
        ] {
            let settings = Settings {
                images: 4,
                max_iterations: 5,
                interpolation,
                endpoint_opt: Some(crate::Settings::default()),
                endpoint_verify: Some(0.003),
                ..Settings::default()
            };
            let plain = run(
                &ctx,
                &reactant,
                &product,
                settings,
                |_, m| Ok(s.evaluate(m)),
            )
            .unwrap();
            let mut adaptive = run(
                &ctx,
                &reactant,
                &product,
                Settings {
                    adaptive: Some(Adaptive {
                        prune: None,
                        max_images: 8,
                        max_energy_gap,
                        max_spacing: 100.0,
                    }),
                    ..settings
                },
                |_, m| Ok(s.evaluate(m)),
            )
            .unwrap();
            assert_eq!(adaptive.adaptive.take().unwrap().insertions, 0);
            assert_eq!(format!("{adaptive:?}"), format!("{plain:?}"));
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn adaptive_validation_and_cap_admission_precede_callbacks() {
        let mol = chain([0.0, 1.0, 3.6]);
        for a in [
            Adaptive {
                prune: None,
                max_images: 0,
                max_energy_gap: None,
                max_spacing: 0.1,
            },
            Adaptive {
                prune: None,
                max_images: usize::MAX,
                max_energy_gap: None,
                max_spacing: 0.1,
            },
            Adaptive {
                prune: None,
                max_images: 8,
                max_energy_gap: None,
                max_spacing: 0.0,
            },
            Adaptive {
                prune: None,
                max_images: 8,
                max_energy_gap: None,
                max_spacing: -0.1,
            },
            Adaptive {
                prune: None,
                max_images: 8,
                max_energy_gap: None,
                max_spacing: f64::NAN,
            },
            Adaptive {
                prune: None,
                max_images: 8,
                max_energy_gap: None,
                max_spacing: f64::INFINITY,
            },
        ] {
            let error = run(
                &Ctx::new(),
                &mol,
                &mol,
                Settings {
                    adaptive: Some(a),
                    ..Settings::default()
                },
                |_, _| panic!("validate first"),
            )
            .unwrap_err();
            assert_eq!(error.code(), "INVALID_INPUT");
        }
        let settings = Settings {
            adaptive: Some(Adaptive {
                prune: None,
                max_images: 20_000,
                max_energy_gap: None,
                max_spacing: 0.1,
            }),
            ..Settings::default()
        };
        let tiny = Ctx::new().with_memory_limit(1_048_576);
        assert_eq!(
            run(&tiny, &mol, &mol, settings, |_, _| panic!(
                "admit cap before callbacks"
            ))
            .unwrap_err()
            .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(tiny.memory().used(), 0);
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            run(&ctx, &mol, &mol, settings, |_, _| panic!("cancel first"))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
    }

    #[test]
    fn adaptive_callback_failures_release_inserted_band_workspace() {
        let (reactant, product) = (chain([0.0, 1.0, 3.6]), chain([0.0, 2.6, 3.6]));
        for kind in 0..5 {
            let ctx = Ctx::new();
            let calls = std::cell::Cell::new(0);
            let error = run(
                &ctx,
                &reactant,
                &product,
                Settings {
                    images: 1,
                    max_iterations: 2,
                    adaptive: Some(Adaptive {
                        prune: None,
                        max_images: 1000,
                        max_energy_gap: None,
                        max_spacing: 0.1,
                    }),
                    ..Settings::default()
                },
                |c, _| {
                    assert!(c.memory().used() > 1_048_576);
                    calls.set(calls.get() + 1);
                    let (mut energy, mut gradient) = (1.0, vec![[0.0; 3]; 3]);
                    if calls.get() == 5 {
                        match kind {
                            0 => energy = f64::NAN,
                            1 => {
                                gradient.pop();
                            }
                            2 => gradient[0][0] = f64::INFINITY,
                            3 => c.cancel_token().cancel(),
                            _ => {
                                return Err(QError::Numeric {
                                    operation: "test".into(),
                                    message: "midpoint failure".into(),
                                });
                            }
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
    fn verification_uses_fresh_final_geometries_and_preserves_band() {
        let ctx = Ctx::new();
        let s = surface();
        let (reactant, product) = (chain([0.0, 1.0, 3.6]), chain([0.0, 2.6, 3.6]));
        let settings = Settings {
            endpoint_opt: Some(crate::Settings::default()),
            images: 4,
            max_iterations: 4,
            ..Settings::default()
        };
        let calls = std::cell::RefCell::new(Vec::new());
        let evaluate = |_: &Ctx, m: &Molecule| {
            calls.borrow_mut().push(m.clone());
            Ok(s.evaluate(m))
        };
        let baseline = run(&ctx, &reactant, &product, settings, evaluate).unwrap();
        let prefix = calls.replace(Vec::new());
        let verified = run(
            &ctx,
            &reactant,
            &product,
            Settings {
                endpoint_verify: Some(0.003),
                ..settings
            },
            evaluate,
        )
        .unwrap();
        let actual = calls.into_inner();
        let before = baseline.endpoint_optimizations.as_ref().unwrap();
        let after = verified.endpoint_optimizations.as_ref().unwrap();
        let offset = before.iter().map(|e| e.evaluations).sum::<usize>();
        assert_eq!(actual.len(), prefix.len() + 36);
        assert_eq!(actual[..offset], prefix[..offset]);
        assert_eq!(actual[offset + 36..], prefix[offset..]);
        assert_eq!(
            format!("{:?}", baseline.images),
            format!("{:?}", verified.images)
        );
        assert_eq!(baseline.converged, verified.converged);
        assert_eq!(baseline.iterations, verified.iterations);
        assert_eq!(baseline.climbing, verified.climbing);
        let cursor = std::cell::Cell::new(offset);
        for (old, new) in before.iter().zip(after) {
            assert_eq!(
                format!("{:?}", old.optimized),
                format!("{:?}", new.optimized)
            );
            assert_eq!(old.initial_energy.to_bits(), new.initial_energy.to_bits());
            assert_eq!(old.evaluations, new.evaluations);
            assert!(old.verification.is_none());
            assert!(new.optimized.converged);
            let check = new.verification.as_ref().unwrap();
            let h = crate::hessian::build(&ctx, &new.optimized.molecule, 0.003, |_, moved| {
                assert_eq!(&actual[cursor.get()], moved);
                cursor.set(cursor.get() + 1);
                Ok(s.evaluate(moved))
            })
            .unwrap();
            let modes = crate::vibrations::run(&ctx, &new.optimized.molecule, &h.matrix).unwrap();
            assert_eq!(check.imaginary, 0);
            assert_eq!(check.imaginary, modes.imaginary);
            assert_eq!(check.lowest_wavenumbers, modes.wavenumbers[..3]);
            assert_eq!(check.step.to_bits(), 0.003_f64.to_bits());
            assert_eq!(check.evaluations, 18);
        }
        assert_eq!(cursor.get(), offset + 36);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn verification_skips_cycle_limits_and_detects_stationary_saddles() {
        let ctx = Ctx::new();
        let s = surface();
        for start in [chain([0.0, 1.0, 3.6]), chain([0.0, 1.8, 3.6])] {
            let settings = Settings {
                endpoint_opt: Some(crate::Settings {
                    max_cycles: 1,
                    ..crate::Settings::default()
                }),
                images: 1,
                max_iterations: 1,
                ..Settings::default()
            };
            let calls = std::cell::Cell::new(0);
            let evaluate = |_: &Ctx, m: &Molecule| {
                calls.set(calls.get() + 1);
                Ok(s.evaluate(m))
            };
            let plain = run(&ctx, &start, &start, settings, evaluate).unwrap();
            let baseline = calls.replace(0);
            let checked = run(
                &ctx,
                &start,
                &start,
                Settings {
                    endpoint_verify: Some(0.003),
                    ..settings
                },
                evaluate,
            )
            .unwrap();
            let converged = plain.endpoint_optimizations.as_ref().unwrap()[0]
                .optimized
                .converged;
            assert_eq!(calls.get(), baseline + if converged { 36 } else { 0 });
            for endpoint in checked.endpoint_optimizations.unwrap() {
                if converged {
                    let v = endpoint.verification.unwrap();
                    assert_eq!(v.imaginary, 1);
                    assert!(v.lowest_wavenumbers[0] < 0.0);
                } else {
                    assert!(endpoint.verification.is_none());
                }
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn verification_validates_and_admits_before_callbacks() {
        let mol = chain([0.0, 1.8, 3.6]);
        for (endpoint_opt, step) in [
            (None, 0.003),
            (Some(crate::Settings::default()), 0.0),
            (Some(crate::Settings::default()), -0.1),
            (Some(crate::Settings::default()), f64::NAN),
            (Some(crate::Settings::default()), f64::INFINITY),
        ] {
            let error = run(
                &Ctx::new(),
                &mol,
                &mol,
                Settings {
                    endpoint_opt,
                    endpoint_verify: Some(step),
                    ..Settings::default()
                },
                |_, _| panic!("validation before callbacks"),
            )
            .unwrap_err();
            assert_eq!(error.code(), "INVALID_INPUT");
        }
        let opt = crate::Settings {
            max_cycles: 20_000,
            ..crate::Settings::default()
        };
        let settings = Settings {
            endpoint_opt: Some(opt),
            endpoint_verify: Some(0.003),
            ..Settings::default()
        };
        let tiny = Ctx::new().with_memory_limit(1_048_576);
        let error = run(&tiny, &mol, &mol, settings, |_, _| {
            panic!("admission before callbacks")
        })
        .unwrap_err();
        assert_eq!(error.code(), "MEM_EXCEEDED");
        assert_eq!(tiny.memory().used(), 0);
        let ctx = Ctx::new();
        let large = Molecule::new(
            (0..40)
                .map(|i| Atom::new("H", Point::bohr(0.0, 0.0, f64::from(i))).unwrap())
                .collect(),
            0,
            1,
        )
        .unwrap();
        let plain = admit_endpoints(&ctx, &large, Settings::default(), opt).unwrap();
        let baseline = ctx.memory().used();
        drop(plain);
        let checked = admit_endpoints(&ctx, &large, settings, opt).unwrap();
        assert!(ctx.memory().used() > baseline + 1_048_576);
        drop(checked);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn verification_failures_release_completed_endpoint_checks() {
        let mol = chain([0.0, 1.8, 3.6]);
        let s = surface();
        for kind in 0..6 {
            let ctx = Ctx::new();
            let calls = std::cell::Cell::new(0);
            // Two zero-cycle RFO calls, 18 reactant stencil calls, then product.
            let failure = if kind == 4 { 38 } else { 21 };
            let error = run(
                &ctx,
                &mol,
                &mol,
                Settings {
                    endpoint_opt: Some(crate::Settings {
                        max_cycles: 20_000,
                        ..crate::Settings::default()
                    }),
                    endpoint_verify: Some(0.003),
                    ..Settings::default()
                },
                |c, moved| {
                    assert!(c.memory().used() > 1_048_576);
                    calls.set(calls.get() + 1);
                    let (mut energy, mut gradient) = s.evaluate(moved);
                    if calls.get() == failure {
                        match kind {
                            0 => energy = f64::NAN,
                            1 => {
                                gradient.pop();
                            }
                            2 => gradient[0][0] = f64::INFINITY,
                            3 | 4 => c.cancel_token().cancel(),
                            _ => {
                                return Err(QError::Numeric {
                                    operation: "test".into(),
                                    message: "callback failure".into(),
                                });
                            }
                        }
                    }
                    Ok((energy, gradient))
                },
            )
            .unwrap_err();
            assert_eq!(calls.get(), failure);
            assert_eq!(
                error.code(),
                if matches!(kind, 3 | 4) {
                    "CANCELLED"
                } else {
                    "NUMERIC"
                }
            );
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn endpoint_optimization_matches_separate_rfo_then_band() {
        let ctx = Ctx::new();
        let s = surface();
        let (reactant, product) = (chain([0.0, 1.0, 3.6]), chain([0.0, 2.6, 3.6]));
        let opt = crate::Settings::default();
        let first = crate::run(&ctx, &reactant, opt, |_, m| Ok(s.evaluate(m))).unwrap();
        let last = crate::run(&ctx, &product, opt, |_, m| Ok(s.evaluate(m))).unwrap();
        for interpolation in [Interpolation::Linear, Interpolation::Idpp] {
            let settings = Settings {
                images: 4,
                interpolation,
                ..Settings::default()
            };
            let expected = run(&ctx, &first.molecule, &last.molecule, settings, |_, m| {
                Ok(s.evaluate(m))
            })
            .unwrap();
            assert!(expected.endpoint_optimizations.is_none());
            let prepared = run(
                &ctx,
                &reactant,
                &product,
                Settings {
                    endpoint_opt: Some(opt),
                    ..settings
                },
                |_, m| Ok(s.evaluate(m)),
            )
            .unwrap();
            let endpoints = prepared.endpoint_optimizations.as_ref().unwrap();
            for (endpoint, reference, start) in [
                (&endpoints[0], &first, &reactant),
                (&endpoints[1], &last, &product),
            ] {
                assert!(endpoint.optimized.converged);
                assert_eq!(
                    endpoint.optimized.energy.to_bits(),
                    reference.energy.to_bits()
                );
                assert_eq!(endpoint.optimized.gradient, reference.gradient);
                assert_eq!(
                    endpoint.initial_energy.to_bits(),
                    s.evaluate(start).0.to_bits()
                );
                assert!(endpoint.evaluations > endpoint.optimized.cycles.len());
            }
            assert_eq!(prepared.converged, expected.converged);
            assert_eq!(prepared.climbing, expected.climbing);
            assert_eq!(prepared.iterations, expected.iterations);
            for (a, b) in prepared.images.iter().zip(&expected.images) {
                assert_eq!(
                    flatten(
                        &a.molecule
                            .atoms
                            .iter()
                            .map(|a| [a.position.x, a.position.y, a.position.z])
                            .collect::<Vec<_>>()
                    ),
                    flatten(
                        &b.molecule
                            .atoms
                            .iter()
                            .map(|a| [a.position.x, a.position.y, a.position.z])
                            .collect::<Vec<_>>()
                    )
                );
                assert_eq!(a.energy.to_bits(), b.energy.to_bits());
                assert_eq!(a.max_force.to_bits(), b.max_force.to_bits());
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn endpoint_cycle_limits_and_band_iteration_limits_retain_evaluated_points() {
        let ctx = Ctx::new();
        let s = surface();
        let (reactant, product) = (chain([0.0, 1.0, 3.6]), chain([0.0, 2.6, 3.6]));
        for endpoint_opt in [
            None,
            Some(crate::Settings {
                max_cycles: 1,
                ..crate::Settings::default()
            }),
        ] {
            let band = run(
                &ctx,
                &reactant,
                &product,
                Settings {
                    endpoint_opt,
                    images: 4,
                    max_iterations: 2,
                    max_force: 1e-12,
                    // This straight symmetric path has zero perpendicular
                    // force. An even image count leaves the climbing image
                    // away from the saddle, so its force exhausts the budget.
                    climbing: true,
                    ..Settings::default()
                },
                |_, m| Ok(s.evaluate(m)),
            )
            .unwrap();
            assert!(!band.converged);
            if let Some(endpoints) = &band.endpoint_optimizations {
                for endpoint in endpoints {
                    assert!(!endpoint.optimized.converged);
                    assert_eq!(endpoint.optimized.cycles.len(), 1);
                    let (energy, gradient) = s.evaluate(&endpoint.optimized.molecule);
                    assert_eq!(endpoint.optimized.energy.to_bits(), energy.to_bits());
                    assert_eq!(endpoint.optimized.gradient, gradient);
                }
            }
            for image in &band.images {
                assert_eq!(
                    image.energy.to_bits(),
                    s.evaluate(&image.molecule).0.to_bits(),
                    "geometry and energy must describe the same evaluated point"
                );
            }
        }
    }

    #[test]
    fn endpoint_optimization_admits_and_validates_before_callbacks() {
        let (reactant, product) = (chain([0.0, 1.0, 3.6]), chain([0.0, 2.6, 3.6]));
        for settings in [
            Settings {
                endpoint_opt: Some(crate::Settings {
                    max_cycles: 0,
                    ..crate::Settings::default()
                }),
                ..Settings::default()
            },
            Settings {
                endpoint_opt: Some(crate::Settings::default()),
                images: usize::MAX,
                ..Settings::default()
            },
        ] {
            assert_eq!(
                run(&Ctx::new(), &reactant, &product, settings, |_, _| panic!(
                    "validate/admit before callbacks"
                ))
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
        }
        let settings = Settings {
            endpoint_opt: Some(crate::Settings {
                max_cycles: 20_000,
                ..crate::Settings::default()
            }),
            ..Settings::default()
        };
        let tiny = Ctx::new().with_memory_limit(1_048_576);
        assert_eq!(
            run(&tiny, &reactant, &product, settings, |_, _| panic!(
                "admit before callbacks"
            ))
            .unwrap_err()
            .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(tiny.memory().used(), 0);
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            run(&ctx, &reactant, &product, settings, |_, _| panic!(
                "cancel before callbacks"
            ))
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
    }

    #[test]
    fn endpoint_callback_failure_and_cancellation_release_workspace() {
        let (reactant, product) = (chain([0.0, 1.0, 3.6]), chain([0.0, 2.6, 3.6]));
        let s = surface();
        let settings = Settings {
            endpoint_opt: Some(crate::Settings {
                max_cycles: 20_000,
                ..crate::Settings::default()
            }),
            ..Settings::default()
        };
        let reference = run(&Ctx::new(), &reactant, &product, settings, |_, m| {
            Ok(s.evaluate(m))
        })
        .unwrap();
        let first_calls = reference.endpoint_optimizations.unwrap()[0].evaluations;
        for cancel in [false, true] {
            let ctx = Ctx::new();
            let calls = std::cell::Cell::new(0);
            let error = run(&ctx, &reactant, &product, settings, |c, m| {
                assert!(c.memory().used() > 1_048_576);
                calls.set(calls.get() + 1);
                if calls.get() == first_calls + 1 {
                    if cancel {
                        c.cancel_token().cancel();
                    } else {
                        return Err(QError::Numeric {
                            operation: "endpoint test".into(),
                            message: "second endpoint failure".into(),
                        });
                    }
                }
                Ok(s.evaluate(m))
            })
            .unwrap_err();
            assert_eq!(error.code(), if cancel { "CANCELLED" } else { "NUMERIC" });
            assert_eq!(calls.get(), first_calls + 1);
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn endpoint_zero_cycle_atoms_record_actual_evaluation_counts() {
        let mol = Molecule::new(
            vec![Atom::new("He", Point::bohr(0.0, 0.0, 0.0)).unwrap()],
            0,
            1,
        )
        .unwrap();
        let band = run(
            &Ctx::new(),
            &mol,
            &mol,
            Settings {
                endpoint_opt: Some(crate::Settings::default()),
                images: 1,
                ..Settings::default()
            },
            |_, _| Ok((0.25, vec![[0.0; 3]])),
        )
        .unwrap();
        for endpoint in band.endpoint_optimizations.unwrap() {
            assert!(endpoint.optimized.converged);
            assert_eq!(endpoint.optimized.cycles.len(), 0);
            assert_eq!(endpoint.evaluations, 1);
            assert_eq!(endpoint.initial_energy.to_bits(), 0.25_f64.to_bits());
        }
    }

    /// The band converges and its highest image is a barrier above both ends.
    #[test]
    fn the_band_finds_a_barrier_between_the_two_minima() {
        let relaxed = band(Settings::default());
        assert!(relaxed.converged, "{} iterations", relaxed.iterations);
        let top = relaxed.highest();
        assert!(
            top > 0 && top < relaxed.images.len() - 1,
            "the peak is interior"
        );
        assert!(relaxed.barrier() > 0.0);
        // And above the *product* too, or it is not a barrier between them.
        let last = relaxed.images.len() - 1;
        assert!(relaxed.images[top].energy > relaxed.images[last].energy);
    }

    /// The climbing image reaches the saddle.
    ///
    /// The check that says climbing did something: the highest image's energy
    /// must agree with the saddle the surface actually has, which is the
    /// symmetric arrangement with both bonds at their natural length. Without
    /// the climbing image the band brackets that energy and does not reach it.
    #[test]
    fn the_climbing_image_reaches_the_saddle() {
        let s = surface();
        let exact = s.evaluate(&chain([0.0, 1.8, 3.6])).0;
        let climbing = band(Settings::default());
        let index = climbing.climbing.expect("the climbing image engaged");
        assert!(
            (climbing.images[index].energy - exact).abs() < 1e-3,
            "the climbing image is at {:.6} against the exact saddle {exact:.6}",
            climbing.images[index].energy
        );

        // Without climbing the band brackets the saddle and falls short of it,
        // which is what the climbing image exists to fix.
        //
        // # Why an even number of interior images
        //
        // With an odd number the middle image sits exactly on a *symmetric*
        // saddle by construction, so a plain band reaches it and the comparison
        // says nothing. That is a property of this fixture rather than of NEB,
        // and it is what the first version of this test measured: every energy
        // came out at exactly zero, which is the saddle energy of this surface.
        // An even count leaves the saddle strictly between two images.
        let even = Settings {
            images: 6,
            climbing: false,
            ..Settings::default()
        };
        let plain = band(even);
        assert!(plain.climbing.is_none());
        assert!(
            plain.images[plain.highest()].energy < exact - 1e-4,
            "a plain band brackets the saddle: highest image at {:.8} against the \
             exact {exact:.8}",
            plain.images[plain.highest()].energy
        );
        // And with climbing on, the same even band does reach it.
        let climbed = band(Settings {
            climbing: true,
            ..even
        });
        let reached = climbed.images[climbed.climbing.expect("engaged")].energy;
        assert!(
            (reached - exact).abs() < 1e-3,
            "the climbing image on an even band reaches {reached:.8} against {exact:.8}"
        );
    }

    /// The endpoints never move: they are the minima the path connects, and a
    /// band that relaxed them would be answering a different question.
    #[test]
    fn the_endpoints_are_fixed() {
        let (reactant, product) = endpoints();
        let relaxed = band(Settings::default());
        let last = relaxed.images.len() - 1;
        assert!(crate::align::rmsd(&relaxed.images[0].molecule, &reactant) < 1e-12);
        // The product is superposed onto the reactant first, so it is compared
        // by shape rather than by position.
        let z = |m: &Molecule| {
            let v: Vec<f64> = m.atoms.iter().map(|a| a.position.z).collect();
            (v[1] - v[0], v[2] - v[1])
        };
        let (pa, pb) = z(&product);
        let (ea, eb) = z(&relaxed.images[last].molecule);
        assert!((pa - ea).abs() < 1e-9 && (pb - eb).abs() < 1e-9);
    }

    /// The images stay spread along the path rather than piling up at the ends.
    ///
    /// That is what the spring force is for, and its absence is the
    /// "sliding-down" failure: without it the true forces carry every image into
    /// one basin or the other and nothing is left near the barrier.
    #[test]
    fn the_images_stay_spread_along_the_path() {
        let relaxed = band(Settings::default());
        let spacing: Vec<f64> = relaxed
            .images
            .windows(2)
            .map(|pair| crate::align::rmsd(&pair[0].molecule, &pair[1].molecule))
            .collect();
        let (shortest, longest) = spacing
            .iter()
            .fold((f64::MAX, 0.0_f64), |(lo, hi), s| (lo.min(*s), hi.max(*s)));
        assert!(shortest > 0.0, "two images collapsed onto one another");
        // The climbing image is released from its springs and moves off the even
        // spacing, so the tolerance allows for one uneven pair.
        assert!(
            longest < 6.0 * shortest,
            "spacing ranges from {shortest:.4} to {longest:.4}: the images have piled up"
        );
    }

    /// Endpoints that are not two states of one system are refused.
    #[test]
    fn mismatched_endpoints_are_refused() {
        let ctx = Ctx::new();
        let s = surface();
        let three = chain([0.0, 1.8, 3.6]);
        let two = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
                Atom::new("H", Point::bohr(0.0, 0.0, 1.4)).expect("H"),
            ],
            0,
            1,
        )
        .expect("H2");
        let error = run(&ctx, &three, &two, Settings::default(), |_, m| {
            Ok(s.evaluate(m))
        })
        .expect_err("a two-atom product for a three-atom reactant");
        assert_eq!(error.code(), "INVALID_INPUT");

        // Same count, different elements.
        // Lithium and not helium: H-He-H carries four electrons and cannot be a
        // doublet, so the molecule would be refused before this check was
        // reached and the test would pass for the wrong reason.
        let swapped = Molecule::new(
            vec![
                Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H"),
                Atom::new("Li", Point::bohr(0.0, 0.0, 1.8)).expect("Li"),
                Atom::new("H", Point::bohr(0.0, 0.0, 3.6)).expect("H"),
            ],
            0,
            2,
        )
        .expect("mixed");
        assert!(
            run(&ctx, &three, &swapped, Settings::default(), |_, m| Ok(
                s.evaluate(m)
            ))
            .is_err()
        );
    }

    #[test]
    fn settings_that_cannot_describe_a_band_are_refused() {
        for settings in [
            Settings {
                images: 0,
                ..Settings::default()
            },
            Settings {
                max_iterations: 0,
                ..Settings::default()
            },
            Settings {
                spring: 0.0,
                ..Settings::default()
            },
        ] {
            assert!(settings.validate().is_err(), "{settings:?} must be refused");
        }
    }
}

#[cfg(test)]
mod idpp_tests {
    use super::*;

    fn peroxide(sign: f64) -> Molecule {
        // H-O-O-H with the hydrogens' dihedral at ±90°: the two endpoints of
        // a 180° internal rotation about the O–O axis.
        Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 1.35)).expect("O"),
                Atom::new("O", Point::bohr(0.0, 0.0, -1.35)).expect("O"),
                Atom::new("H", Point::bohr(1.7, 0.0, 1.9)).expect("H"),
                Atom::new("H", Point::bohr(0.0, sign * 1.7, -1.9)).expect("H"),
            ],
            0,
            1,
        )
        .expect("peroxide")
    }

    /// Linear interpolation of an internal rotation drags the moving
    /// hydrogen through the O–O axis; the pair potential keeps its O–H bond
    /// at length and its distance to the other atoms away from zero.
    #[test]
    fn the_pair_potential_keeps_bonds_a_rotation_would_collapse() {
        let (reactant, product) = (peroxide(1.0), peroxide(-1.0));
        let interior = 5;
        let linear = interpolate(&reactant, &product, interior);
        let curved = idpp(&Ctx::new(), &reactant, &product, interior).expect("idpp");
        assert_eq!(curved.len(), linear.len());
        assert_eq!(curved[0], linear[0], "the reactant is the reactant");
        assert_eq!(
            curved[interior + 1],
            linear[interior + 1],
            "and the product the product"
        );

        let oh = |image: &[f64]| {
            let (o, h) = (&image[3..6], &image[9..12]);
            ((o[0] - h[0]).powi(2) + (o[1] - h[1]).powi(2) + (o[2] - h[2]).powi(2)).sqrt()
        };
        let bond = oh(&linear[0]);
        let worst_linear = linear[1..=interior]
            .iter()
            .map(|image| (oh(image) - bond).abs())
            .fold(0.0_f64, f64::max);
        let worst_idpp = curved[1..=interior]
            .iter()
            .map(|image| (oh(image) - bond).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            worst_linear > 0.5,
            "the linear path should collapse the bond by more than half a bohr: {worst_linear}"
        );
        assert!(
            worst_idpp < 0.1 * worst_linear,
            "the pair potential should hold the bond: {worst_idpp} against {worst_linear}"
        );
    }

    #[test]
    fn interpolation_names_round_trip() {
        for name in ["linear", "IDPP"] {
            let parsed = Interpolation::parse(name).expect("parse");
            assert_eq!(parsed.name(), name.to_ascii_lowercase());
        }
        assert_eq!(
            Interpolation::parse("spline").expect_err("refused").code(),
            "INVALID_INPUT"
        );
    }
}
