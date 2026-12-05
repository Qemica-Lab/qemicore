//! A basis set re-contracted for the molecule, by minimising the Hartree–Fock
//! energy over the contraction coefficients.
//!
//! The published contraction of a basis set fixes how its primitive Gaussians
//! are mixed into functions; the mixture was optimised for free atoms. Here it
//! is optimised again for one molecule: the primitives and the number of
//! functions stay those of the published set
//! (`qemicore_basis::auto::adapt` holds the parametrisation), and the
//! coefficients move down the gradient of the closed-shell Hartree–Fock
//! energy until it stops falling.
//!
//! # The gradient
//!
//! Write the contracted functions over the primitive ones as `φ = χ T`. With
//! the converged density `D = 2 Σ_occ c cᵀ` and energy-weighted density
//! `W = 2 Σ_occ ε c cᵀ` of the contracted calculation, and the Fock matrix
//! `F_p = h_p + J[D_p] − ½K[D_p]` built in the primitive basis from
//! `D_p = T D Tᵀ`,
//!
//! `∂E/∂T = 2 F_p T D − 2 S_p T W`.
//!
//! This is the Pulay force of a basis that moves, with the coefficients in the
//! place of the nuclear coordinates: the orbitals are variational, so no
//! response term appears. One step costs one SCF in the contracted basis and
//! one integral-direct Fock build in the primitive basis; the four-index
//! integrals of the primitive basis are never stored.
//!
//! # The descent
//!
//! Nonlinear conjugate gradients (Polak–Ribière, restarted whenever the
//! combined direction is not a descent direction) on the space each block
//! spans, preconditioned by an approximate Newton step: with the density
//! frozen, the curvature of the energy along a change of one block's
//! functions is the Fock energy of the direction outside the block's span
//! minus that of the function it is mixed into, both read from the Fock
//! matrix the gradient already needed
//! (`qemicore_basis::auto::adapt::Plan::newton_like`). The line search
//! backtracks (Armijo, on the energy of a converged SCF). It starts at the
//! published contraction and accepts a step only when the energy falls, so
//! the adapted energy is never above the published one; it is never below the
//! primitive-basis energy, because the adapted functions lie in that basis.
//! [`Outcome::energy_primitive`] is that bound, from one SCF in the
//! primitives, when it is asked for.
//!
//! # The exponents
//!
//! With [`Options::exponents`] the exponents of the primitives move too. The
//! objective is then the energy minimised over the coefficients, as a
//! function of the logarithms of the exponents. The coefficients being
//! variationally optimal, its gradient is the partial derivative at fixed
//! coefficients — and, the orbitals being optimal too, at fixed density: the
//! central difference of `tr[D h] + ½ tr[D G(D)] − tr[W S]` with the
//! converged `D` and `W`, one Fock build a point and no SCF, the points of a
//! gradient taken in parallel. The moves are BFGS steps, capped at a
//! factor of `e^0.3` an exponent. Two exponents of one block are kept a
//! ratio of 1.05 apart, or as far as the published set has them: a step
//! stops short of a contact, and a pair in contact that is still closing
//! moves on together. A trial set carries the functions over to the new
//! primitives by projection (`Plan::refit`), so its energy is that of the
//! exponents and not of coefficients fitted to other ones; after an accepted
//! move the coefficients are minimised again from there. Every block's
//! exponents move, those of the blocks whose coefficients are not adapted
//! included. The primitive-basis bound is then that of the moved primitives.
//!
//! # Limits
//!
//! Closed-shell Hartree–Fock only. The energy criterion is met long before
//! the coefficients have converged to many digits, and two machines agree to
//! the bit only because every step is deterministic. The adapted set is optimal for this molecule at this
//! geometry and this level; it is not a better set for anything else.

use qemicore_basis::BasisSet;
use qemicore_basis::auto::adapt::{BlockReport, Coefficients, Direction, Plan};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::direct::Direct;
use qemicore_ints::engine::{Derivative, IntegralEngine, OneElectronOperator, Screening};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use crate::driver::ScfSettings;
use crate::rhf;
use crate::stability::StabilityMode;

/// Energy change, in Hartree, below which the descent stops.
pub const DEFAULT_TOLERANCE: f64 = 1e-6;

/// Most accepted steps.
pub const DEFAULT_MAX_ITERATIONS: usize = 100;

/// Most accepted moves of the exponents.
pub const DEFAULT_MAX_EXPONENT_ITERATIONS: usize = 100;

/// Half-width of the central difference in the logarithm of an exponent.
const LOG_DIFFERENCE: f64 = 1e-3;

/// Largest change of the logarithm of any exponent in one move: a factor of
/// `e^0.3 ≈ 1.35`.
const LARGEST_LOG_MOVE: f64 = 0.3;

/// Largest change of the logarithm of any exponent in the first move, before
/// any curvature is known.
const FIRST_LOG_MOVE: f64 = 0.05;

/// Smallest ratio two exponents of one block may come to: closer, and the
/// primitives are dependent to the precision the integrals are worth.
const CLOSEST_RATIO: f64 = 1.05;

/// Most trial steps of one line search.
const MAX_BACKTRACKS: usize = 20;

/// Consecutive steps gaining less than the tolerance that end the descent.
const SMALL_GAINS: usize = 3;

/// Largest change of any coefficient a trial step may make.
const LARGEST_MOVE: f64 = 0.5;

/// Fraction of the first-order decrease a step must deliver (Armijo).
const SUFFICIENT_DECREASE: f64 = 1e-4;

/// Largest disagreement tolerated between the contracted overlap and
/// `Tᵀ S_p T`, which holds when `T` is the map it is taken to be.
const MAP_TOLERANCE: f64 = 1e-9;

/// How an adaptation is run.
#[derive(Debug, Clone)]
pub struct Options {
    /// See [`DEFAULT_TOLERANCE`]; positive.
    pub tolerance: f64,
    /// See [`DEFAULT_MAX_ITERATIONS`]; at least one.
    pub max_iterations: usize,
    /// Also converge the primitive basis, for [`Outcome::energy_primitive`].
    pub primitive_bound: bool,
    /// Also move the exponents of the primitives (see the module
    /// documentation), re-optimising the coefficients after every move.
    pub exponents: bool,
    /// See [`DEFAULT_MAX_EXPONENT_ITERATIONS`]; read with `exponents`.
    pub max_exponent_iterations: usize,
    /// Settings of every SCF. The stability analysis is switched off: the
    /// descent compares energies of one solution, and the job that uses the
    /// adapted set runs its own.
    pub scf: ScfSettings,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            tolerance: DEFAULT_TOLERANCE,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            primitive_bound: true,
            exponents: false,
            max_exponent_iterations: DEFAULT_MAX_EXPONENT_ITERATIONS,
            scf: ScfSettings::default(),
        }
    }
}

/// What an adaptation produced.
#[derive(Debug, Clone)]
pub struct Outcome {
    /// The adapted set as `.qbas` text.
    pub text: String,
    /// The name the adapted set is registered under.
    pub name: String,
    /// Canonical name of the published set.
    pub base: String,
    /// One entry per block.
    pub blocks: Vec<BlockReport>,
    /// Functions of the published and of the adapted set on the molecule.
    pub functions: usize,
    /// Functions of the primitive basis.
    pub primitive_functions: usize,
    /// RHF energy in the published contraction.
    pub energy_published: f64,
    /// RHF energy in the adapted set.
    pub energy_adapted: f64,
    /// RHF energy in the primitive basis, a lower bound on
    /// [`Outcome::energy_adapted`]; `None` when it was not asked for.
    pub energy_primitive: Option<f64>,
    /// RHF energy after the coefficients alone were adapted, at the
    /// published exponents: [`Outcome::energy_adapted`] unless the exponents
    /// moved too.
    pub energy_coefficients: f64,
    /// Accepted moves of the exponents; zero when they were not adapted.
    pub exponent_steps: usize,
    /// Energy after every accepted step, the published energy first.
    pub history: Vec<f64>,
    /// Whether the energy criterion was met within the iteration limit.
    pub converged: bool,
    /// The name the primitive basis of the adapted set is registered under.
    pub primitive_name: String,
    /// SCF calculations run, the primitive one included.
    pub scf_runs: usize,
    /// Fock builds at a frozen density that the exponent gradients took;
    /// zero when the exponents were not adapted.
    pub fock_builds: usize,
}

fn invalid(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "basis_adapt".into(),
        message: message.into(),
    }
}

/// `2 Σ_occ ε c cᵀ`.
fn energy_weighted(scf: &rhf::RhfResult) -> Matrix<f64> {
    let n = scf.coefficients.rows();
    let mut w = Matrix::zeros(n, n);
    for (orbital, &energy) in scf.orbital_energies.iter().take(scf.n_occupied).enumerate() {
        let c = scf.coefficients.column(orbital);
        for (j, &cj) in c.iter().enumerate() {
            let scaled = 2.0 * energy * cj;
            for (i, &ci) in c.iter().enumerate() {
                w.set(i, j, w.get(i, j) + ci * scaled);
            }
        }
    }
    w
}

/// `a + beta · b`, element by element.
fn combine(a: &Direction, beta: f64, b: &Direction) -> Direction {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            x.iter()
                .zip(y)
                .map(|(p, q)| p.iter().zip(q).map(|(u, v)| u + beta * v).collect())
                .collect()
        })
        .collect()
}

/// Everything the descent holds fixed.
struct Problem<'a> {
    ctx: &'a Ctx,
    mol: &'a Molecule,
    engine: &'a dyn IntegralEngine,
    plan: Plan,
    metrics: Vec<Vec<Vec<f64>>>,
    overlap: Matrix<f64>,
    core: Matrix<f64>,
    direct: Direct,
    scf: ScfSettings,
    note: String,
    runs: usize,
    /// Fock builds at a frozen density, outside any SCF.
    builds: usize,
}

impl<'a> Problem<'a> {
    /// The fixed quantities of a descent in `plan`'s primitives.
    fn new(
        ctx: &'a Ctx,
        mol: &'a Molecule,
        engine: &'a dyn IntegralEngine,
        plan: Plan,
        scf: ScfSettings,
        note: String,
    ) -> Result<Self> {
        let primitive = plan.primitive().clone();
        let one = |operator| engine.one_electron(ctx, mol, &primitive, operator, Derivative::Value);
        let overlap = one(OneElectronOperator::Overlap)?;
        let core = one(OneElectronOperator::Kinetic)?
            .axpy(1.0, &one(OneElectronOperator::NuclearAttraction)?)?;
        let metrics = plan.metrics(&overlap)?;
        Ok(Self {
            ctx,
            mol,
            engine,
            direct: Direct::new(ctx, &primitive, Screening::default())?,
            note,
            plan,
            metrics,
            overlap,
            core,
            scf,
            runs: 0,
            builds: 0,
        })
    }

    /// Register the set with `coefficients` and converge RHF in it.
    fn converge(
        &mut self,
        coefficients: &Coefficients,
    ) -> Result<(String, String, rhf::RhfResult)> {
        let adapted = self.plan.file(coefficients, &self.note)?;
        let name = qemicore_basis::library::register_derived(&adapted.text)?;
        let basis = BasisSet::build(&name, self.mol)?;
        let scf = rhf::run(self.ctx, self.mol, &basis, self.engine, self.scf)?;
        self.runs += 1;
        Ok((name, adapted.text, scf))
    }

    /// The block gradient of the energy at `coefficients`, and the
    /// approximate Newton direction from the same Fock build.
    fn gradient(
        &self,
        coefficients: &Coefficients,
        scf: &rhf::RhfResult,
    ) -> Result<(Direction, Direction)> {
        let t = self.plan.transformation(coefficients)?;
        let td = t.matmul(&scf.density)?;
        let density_primitive = td.matmul(&t.transpose())?;
        let (j, k) = self.direct.coulomb_exchange(self.ctx, &density_primitive)?;
        let fock = self.core.axpy(1.0, &j)?.axpy(-0.5, &k)?;
        let weighted = energy_weighted(scf);
        let tw = t.matmul(&weighted)?;
        let g = fock.matmul(&td)?.axpy(-1.0, &self.overlap.matmul(&tw)?)?;
        // ∂E/∂T = 2 (F_p T D − S_p T W).
        let doubled = g.axpy(1.0, &g)?;
        let gradient = self.plan.block_gradient(&doubled)?;
        let newton = self.plan.newton_like(
            self.ctx,
            coefficients,
            &gradient,
            &self.metrics,
            &self.plan.primitive_average(&fock)?,
            &self.plan.contracted_average(&scf.density)?,
            &self.plan.contracted_average(&weighted)?,
        )?;
        Ok((gradient, newton))
    }

    /// `T` is the map from primitives to the functions the engine built: the
    /// contracted overlap is `Tᵀ S_p T`.
    fn check_map(&self, coefficients: &Coefficients, name: &str) -> Result<()> {
        let t = self.plan.transformation(coefficients)?;
        let basis = BasisSet::build(name, self.mol)?;
        let contracted = self.engine.one_electron(
            self.ctx,
            self.mol,
            &basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )?;
        let mapped = t.transpose().matmul(&self.overlap)?.matmul(&t)?;
        let worst = mapped.axpy(-1.0, &contracted)?.max_abs();
        if worst > MAP_TOLERANCE {
            return Err(QError::Internal {
                location: "qemicore_scf::basis_adapt".into(),
                message: format!(
                    "the contracted overlap differs from the mapped primitive overlap by {worst:e}"
                ),
            });
        }
        Ok(())
    }
}

/// The search direction: the steepest-descent one, or Polak–Ribière's
/// combination of it with the previous search direction —
/// `β = g·(s − s_old) / (g_old·s_old)` with `s` minus the steepest-descent
/// direction, never negative — when that combination descends.
fn search_direction(
    gradient: &Direction,
    steepest: &Direction,
    previous: Option<&(Direction, Direction, Direction)>,
) -> Direction {
    let Some((old_gradient, old_steepest, old_direction)) = previous else {
        return steepest.clone();
    };
    let denominator = -Plan::slope(old_gradient, old_steepest);
    let numerator = -Plan::slope(gradient, steepest) + Plan::slope(gradient, old_steepest);
    let beta = if denominator > 0.0 {
        (numerator / denominator).max(0.0)
    } else {
        0.0
    };
    let combined = combine(steepest, beta, old_direction);
    if Plan::slope(gradient, &combined) < 0.0 {
        combined
    } else {
        steepest.clone()
    }
}

/// Where the descent ended.
struct Minimised {
    name: String,
    text: String,
    energy: f64,
    history: Vec<f64>,
    converged: bool,
    coefficients: Coefficients,
    /// The converged calculation in the set with `coefficients`.
    scf: rhf::RhfResult,
}

/// The descent from the published contraction.
fn minimise(
    ctx: &Ctx,
    problem: &mut Problem<'_>,
    options: &Options,
    start: Option<&Coefficients>,
    patience: usize,
) -> Result<Minimised> {
    // The published contractions unless the caller has a better start,
    // orthonormalised within each block: the same spaces, the same energy.
    let published = problem.plan.published(&problem.metrics)?;
    let mut coefficients = problem
        .plan
        .orthonormalised(start.unwrap_or(&published), &problem.metrics)?;
    let (mut name, mut text, mut current) = problem.converge(&coefficients)?;
    problem.check_map(&coefficients, &name)?;
    let mut history = vec![current.energy_total];
    let mut converged = false;
    let mut last_step: Option<f64> = None;
    let mut small_gains = 0usize;
    // The previous gradient, steepest-descent direction and search direction.
    let mut previous: Option<(Direction, Direction, Direction)> = None;
    for _ in 0..options.max_iterations {
        ctx.check_cancelled()?;
        let (gradient, newton) = problem.gradient(&coefficients, &current)?;
        // The approximate Newton direction, or plain preconditioned descent
        // if it is not downhill (it always is unless a curvature estimate
        // has gone wrong).
        let steepest = if Plan::slope(&gradient, &newton) < 0.0 {
            newton
        } else {
            problem
                .plan
                .descent(ctx, &coefficients, &gradient, &problem.metrics)?
        };
        let downhill = Plan::slope(&gradient, &steepest);
        if downhill.is_nan() || downhill >= 0.0 {
            converged = true;
            break;
        }
        let direction = search_direction(&gradient, &steepest, previous.as_ref());
        let slope = Plan::slope(&gradient, &direction);
        let largest = direction
            .iter()
            .flatten()
            .flatten()
            .fold(0.0f64, |m, x| m.max(x.abs()));
        // The direction is scaled like a Newton step, so the full step is
        // tried first — short of moving any coefficient by more than
        // LARGEST_MOVE, and no longer than twice the step last accepted.
        let mut step = if largest > 0.0 {
            (LARGEST_MOVE / largest).min(1.0)
        } else {
            1.0
        };
        if let Some(accepted) = last_step {
            step = step.min(2.0 * accepted).max(f64::MIN_POSITIVE);
        }
        let mut accepted = None;
        for _ in 0..MAX_BACKTRACKS {
            let trial = problem
                .plan
                .step(&coefficients, &direction, step, &problem.metrics)?;
            let (trial_name, trial_text, trial_scf) = problem.converge(&trial)?;
            if trial_scf.energy_total <= current.energy_total + SUFFICIENT_DECREASE * step * slope {
                accepted = Some((trial, trial_name, trial_text, trial_scf));
                break;
            }
            step *= 0.4;
        }
        let Some((trial, trial_name, trial_text, trial_scf)) = accepted else {
            // No step along the gradient lowers the energy: at the resolution
            // of the SCF this is a minimum.
            converged = true;
            break;
        };
        let gain = current.energy_total - trial_scf.energy_total;
        coefficients = trial;
        name = trial_name;
        text = trial_text;
        current = trial_scf;
        history.push(current.energy_total);
        previous = Some((gradient, steepest, direction));
        last_step = Some(step);
        // One small gain can be a short step; several in a row is the end.
        small_gains = if gain < options.tolerance {
            small_gains + 1
        } else {
            0
        };
        if small_gains >= patience {
            converged = true;
            break;
        }
    }

    let energy = current.energy_total;
    Ok(Minimised {
        name,
        text,
        energy,
        history,
        converged,
        coefficients,
        scf: current,
    })
}

/// Re-contract the vendored set `base` for `mol` by minimising its
/// closed-shell Hartree–Fock energy.
///
/// # Errors
/// [`QError::InvalidInput`] for an open shell or malformed options;
/// [`QError::Unsupported`] for a set with no block to adapt on this molecule
/// (every block already uncontracted, or Cartesian above `p`); what the SCF,
/// the integrals and `qemicore_basis::auto::adapt` raise;
/// [`QError::Cancelled`].
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    base: &str,
    engine: &dyn IntegralEngine,
    options: &Options,
) -> Result<Outcome> {
    if mol.multiplicity != 1 {
        return Err(invalid(
            "the adaptation minimises a closed-shell Hartree–Fock energy; an open-shell \
             molecule is not adapted",
        ));
    }
    if !(options.tolerance > 0.0 && options.tolerance.is_finite()) || options.max_iterations == 0 {
        return Err(invalid(
            "the tolerance must be positive and the iteration limit at least one",
        ));
    }
    let plan = Plan::new(base, mol)?;
    if plan.adaptable_blocks() == 0 && !options.exponents {
        return Err(QError::Unsupported {
            what: format!("adapting {base} on this molecule"),
            hint: Some(
                "no block of the set has more primitives than functions in an \
                 angular-momentum-pure shell, so there is nothing to re-contract"
                    .into(),
            ),
        });
    }
    let mut scf = options.scf;
    scf.stability.mode = StabilityMode::Off;
    let base_name = qemicore_basis::library::canonical_name(base)?.to_string();
    let note = format!(
        "closed-shell Hartree-Fock energy minimised over the contraction coefficients{} \
         to {:e} Eh",
        if options.exponents {
            " and the exponents"
        } else {
            ""
        },
        options.tolerance
    );
    let mut runs = 0usize;
    let mut builds = 0usize;
    let mut problem = Problem::new(ctx, mol, engine, plan, scf, note.clone())?;
    let mut minimised = minimise(ctx, &mut problem, options, None, SMALL_GAINS)?;
    let energy_published = minimised.history[0];
    let energy_coefficients = minimised.energy;
    let mut history = std::mem::take(&mut minimised.history);
    let mut converged = minimised.converged;
    let mut exponent_steps = 0usize;
    if options.exponents {
        let refined = refine_exponents(
            ctx,
            problem,
            minimised,
            options,
            &mut history,
            &mut runs,
            &mut builds,
        )?;
        problem = refined.problem;
        minimised = refined.minimised;
        converged = refined.converged;
        exponent_steps = refined.steps;
    }
    runs += problem.runs;
    builds += problem.builds;

    let primitive = problem.plan.primitive().clone();
    let energy_primitive = if options.primitive_bound {
        runs += 1;
        Some(rhf::run(ctx, mol, &primitive, engine, problem.scf)?.energy_total)
    } else {
        None
    };
    Ok(Outcome {
        text: minimised.text,
        name: minimised.name,
        base: base_name,
        blocks: problem.plan.blocks(),
        functions: problem.plan.contracted_functions(),
        primitive_functions: primitive.n_functions(),
        energy_published,
        energy_adapted: minimised.energy,
        energy_primitive,
        energy_coefficients,
        exponent_steps,
        history,
        converged,
        primitive_name: problem.plan.primitive_name().to_string(),
        scf_runs: runs,
        fock_builds: builds,
    })
}

/// Distance, in Bohr, between the centres of neighbouring species when
/// several are adapted together ([`run_shared`]). At this distance two
/// neutral molecules interact by less than `1e-9` Eh.
pub const SHARED_SEPARATION: f64 = 1000.0;

/// One species of a shared adaptation, run alone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Species {
    /// Functions of the set on this species.
    pub functions: usize,
    /// Functions of the set's primitives on this species.
    pub primitive_functions: usize,
    /// RHF energy in the published contraction, in Hartree.
    pub energy_published: f64,
    /// RHF energy in the shared adapted set. The adaptation lowers the sum
    /// over the species; one species alone may be above its published value.
    pub energy_adapted: f64,
    /// RHF energy in the primitives of the shared set, when
    /// [`Options::primitive_bound`] asks for it: a lower bound on
    /// `energy_adapted`.
    pub energy_primitive: Option<f64>,
}

/// One set adapted for several molecules together.
#[derive(Debug, Clone)]
pub struct Shared {
    /// The adaptation of the species taken as one molecule: its energies are
    /// sums over the species, its blocks those of every element present.
    pub together: Outcome,
    /// Each species alone, in the order given.
    pub species: Vec<Species>,
}

/// The species as one molecule: each moved rigidly so that its centre sits
/// on the x axis, [`SHARED_SEPARATION`] from its neighbours.
fn placed_apart(molecules: &[Molecule]) -> Result<Molecule> {
    let mut atoms = Vec::new();
    let mut charge = 0i32;
    for (k, mol) in molecules.iter().enumerate() {
        let n = mol.atoms.len().max(1) as f64;
        let centre = mol.atoms.iter().fold([0.0f64; 3], |c, a| {
            [
                c[0] + a.position.x / n,
                c[1] + a.position.y / n,
                c[2] + a.position.z / n,
            ]
        });
        let shift = k as f64 * SHARED_SEPARATION;
        for atom in &mol.atoms {
            let mut moved = atom.clone();
            moved.position.x += shift - centre[0];
            moved.position.y -= centre[1];
            moved.position.z -= centre[2];
            atoms.push(moved);
        }
        charge += mol.charge;
    }
    Molecule::new(atoms, charge, 1)
}

/// Adapt the vendored set `base` for several molecules together: one set,
/// minimising the sum of their closed-shell Hartree–Fock energies.
///
/// The species are adapted as one molecule in which they are
/// [`SHARED_SEPARATION`] apart, where their energy is the sum of the
/// separate ones; every block of the set is then shared by all atoms of its
/// element in all species. Each species is afterwards run alone in the
/// published and in the shared set. Sharing keeps the cancellation of
/// basis-set error between the species of a reaction that separately adapted
/// sets lose.
///
/// # Errors
/// [`QError::InvalidInput`] for fewer than two species or an open-shell one;
/// otherwise as [`run`].
pub fn run_shared(
    ctx: &Ctx,
    molecules: &[Molecule],
    base: &str,
    engine: &dyn IntegralEngine,
    options: &Options,
) -> Result<Shared> {
    if molecules.len() < 2 {
        return Err(invalid("a shared adaptation takes at least two molecules"));
    }
    if let Some(index) = molecules.iter().position(|mol| mol.multiplicity != 1) {
        return Err(invalid(format!(
            "the adaptation minimises closed-shell Hartree–Fock energies; species {index} is \
             an open-shell molecule"
        )));
    }
    let together = run(
        ctx,
        &placed_apart(molecules)?,
        base,
        engine,
        &Options {
            primitive_bound: false,
            ..options.clone()
        },
    )?;
    let mut scf = options.scf;
    scf.stability.mode = StabilityMode::Off;
    let mut species = Vec::with_capacity(molecules.len());
    for mol in molecules {
        ctx.check_cancelled()?;
        let energy = |name: &str| -> Result<(f64, usize)> {
            let basis = BasisSet::build(name, mol)?;
            let functions = basis.n_functions();
            Ok((
                rhf::run(ctx, mol, &basis, engine, scf)?.energy_total,
                functions,
            ))
        };
        let (energy_published, functions) = energy(&together.base)?;
        let (energy_adapted, _) = energy(&together.name)?;
        let primitive = BasisSet::build(&together.primitive_name, mol)?;
        let energy_primitive = if options.primitive_bound {
            Some(rhf::run(ctx, mol, &primitive, engine, scf)?.energy_total)
        } else {
            None
        };
        species.push(Species {
            functions,
            primitive_functions: primitive.n_functions(),
            energy_published,
            energy_adapted,
            energy_primitive,
        });
    }
    Ok(Shared { together, species })
}

/// Where the exponent stage ended.
struct Refined<'a> {
    problem: Problem<'a>,
    minimised: Minimised,
    converged: bool,
    steps: usize,
}

/// `ln` of every exponent, block after block.
fn logarithms(exponents: &[Vec<f64>]) -> Vec<f64> {
    exponents.iter().flatten().map(|a| a.ln()).collect()
}

/// The exponents of logarithms `x`, in the shape of `like`.
fn exponents_of(x: &[f64], like: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut values = x.iter().map(|v| v.exp());
    like.iter()
        .map(|block| block.iter().map(|_| values.next().unwrap_or(1.0)).collect())
        .collect()
}

/// The smallest ratio between two exponents of one block.
fn closest_ratio(exponents: &[Vec<f64>]) -> f64 {
    let mut closest = f64::INFINITY;
    for block in exponents {
        for (i, &a) in block.iter().enumerate() {
            for &b in &block[..i] {
                closest = closest.min(a.max(b) / a.min(b));
            }
        }
    }
    closest
}

/// The RHF energy of the set with `coefficients` over primitives of
/// `exponents`; `None` when the set cannot be run (dependent primitives, an
/// SCF that does not converge), which a search treats as a refused step.
fn energy_at(
    problem: &mut Problem<'_>,
    coefficients: &Coefficients,
    exponents: &[Vec<f64>],
    closest: f64,
) -> Result<Option<f64>> {
    if closest_ratio(exponents) < closest {
        return Ok(None);
    }
    let attempt = (|| {
        let adapted = problem
            .plan
            .file_at(coefficients, exponents, &problem.note)?;
        let name = qemicore_basis::library::register_derived(&adapted.text)?;
        let basis = BasisSet::build(&name, problem.mol)?;
        rhf::run(
            problem.ctx,
            problem.mol,
            &basis,
            problem.engine,
            problem.scf,
        )
    })();
    problem.runs += 1;
    match attempt {
        Ok(scf) => Ok(Some(scf.energy_total)),
        Err(error @ QError::Cancelled { .. }) => Err(error),
        Err(_) => Ok(None),
    }
}

/// `Σ A_ij B_ij`: the trace of a product of two symmetric matrices.
fn contract(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(x, y)| x * y)
        .sum()
}

/// The part of the energy that depends on the basis functions with the
/// density matrix `D` and energy-weighted density `W` held fixed:
/// `tr[D h] + ½ tr[D G(D)] − tr[W S]`, in the set with `coefficients` over
/// primitives of `exponents`. Its derivative with respect to a parameter of
/// the basis functions is the derivative of the converged energy (the Pulay
/// force), so differencing it costs one Fock build a point where
/// differencing the energy costs a converged SCF. `None` when the set cannot
/// be built.
fn frozen_energy(
    problem: &Problem<'_>,
    coefficients: &Coefficients,
    exponents: &[Vec<f64>],
    closest: f64,
    density: &Matrix<f64>,
    weighted: &Matrix<f64>,
) -> Result<Option<f64>> {
    if closest_ratio(exponents) < closest {
        return Ok(None);
    }
    let (ctx, mol, engine) = (problem.ctx, problem.mol, problem.engine);
    let attempt = (|| {
        let adapted = problem
            .plan
            .file_at(coefficients, exponents, &problem.note)?;
        let name = qemicore_basis::library::register_derived(&adapted.text)?;
        let basis = BasisSet::build(&name, mol)?;
        let one = |operator| engine.one_electron(ctx, mol, &basis, operator, Derivative::Value);
        let overlap = one(OneElectronOperator::Overlap)?;
        let core = one(OneElectronOperator::Kinetic)?
            .axpy(1.0, &one(OneElectronOperator::NuclearAttraction)?)?;
        let (j, k) =
            Direct::new(ctx, &basis, Screening::default())?.coulomb_exchange(ctx, density)?;
        let two = j.axpy(-0.5, &k)?;
        Ok(contract(density, &core) + 0.5 * contract(density, &two) - contract(weighted, &overlap))
    })();
    match attempt {
        Ok(value) => Ok(Some(value)),
        Err(error @ QError::Cancelled { .. }) => Err(error),
        Err(_) => Ok(None),
    }
}

/// `∂E/∂ln α` for every exponent: the central difference of
/// [`frozen_energy`] at the converged density of `minimised`. The orbitals
/// and the coefficients are both variationally optimal, so this partial
/// derivative at fixed density and fixed coefficients is the total one.
fn exponent_gradient(
    problem: &mut Problem<'_>,
    minimised: &Minimised,
    x: &[f64],
    like: &[Vec<f64>],
    closest: f64,
) -> Result<Vec<f64>> {
    let weighted = energy_weighted(&minimised.scf);
    let density = &minimised.scf.density;
    let coefficients = &minimised.coefficients;
    // The 2N points are independent: taken together, each a small Fock
    // build, they fill the threads that one such build alone cannot.
    problem.ctx.check_cancelled()?;
    let shared: &Problem<'_> = problem;
    let points: Vec<Option<f64>> = (0..2 * x.len())
        .into_par_iter()
        .map(|point| {
            let sign = if point % 2 == 0 { 1.0 } else { -1.0 };
            let mut shifted = x.to_vec();
            shifted[point / 2] += sign * LOG_DIFFERENCE;
            frozen_energy(
                shared,
                coefficients,
                &exponents_of(&shifted, like),
                closest,
                density,
                &weighted,
            )
        })
        .collect::<Result<_>>()?;
    problem.builds += points.len();
    // A difference that cannot be taken leaves that exponent where it is.
    let gradient = points
        .chunks_exact(2)
        .map(|pair| match (pair[0], pair[1]) {
            (Some(up), Some(down)) => (up - down) / (2.0 * LOG_DIFFERENCE),
            _ => 0.0,
        })
        .collect();
    Ok(gradient)
}

/// Slack, in the logarithm of a ratio, within which a pair of exponents
/// counts as being at the closest ratio allowed.
const CONTACT: f64 = 1e-3;

/// Make `direction` respect the closest ratio two exponents of a block may
/// have, and return the largest step along it that keeps every pair apart.
///
/// A pair already in contact and still closing is given the mean of its two
/// components, so it moves on together; this is repeated until no such pair
/// is left (each pass joins at least one). The step returned stops a little
/// short of the first new contact, and is at most one.
fn feasible(x: &[f64], direction: &mut [f64], like: &[Vec<f64>], closest: f64) -> f64 {
    let limit = closest.ln();
    // The pairs of one block, as indices into the flattened vectors.
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut offset = 0;
    for block in like {
        for i in 0..block.len() {
            for j in 0..i {
                pairs.push((offset + i, offset + j));
            }
        }
        offset += block.len();
    }
    // How fast the gap of a pair closes: positive when the two approach.
    let closing = |d: &[f64], i: usize, j: usize| -> f64 {
        if x[i] >= x[j] {
            d[j] - d[i]
        } else {
            d[i] - d[j]
        }
    };
    for _ in 0..pairs.len() {
        let mut joined = false;
        for &(i, j) in &pairs {
            if (x[i] - x[j]).abs() - limit <= CONTACT && closing(direction, i, j) > 0.0 {
                let mean = 0.5 * (direction[i] + direction[j]);
                direction[i] = mean;
                direction[j] = mean;
                joined = true;
            }
        }
        if !joined {
            break;
        }
    }
    let mut step = 1.0f64;
    for &(i, j) in &pairs {
        let speed = closing(direction, i, j);
        let room = (x[i] - x[j]).abs() - limit;
        if speed > 0.0 && room > CONTACT {
            step = step.min(0.9 * room / speed);
        }
    }
    step
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// BFGS update of the inverse Hessian `h` with step `s` and gradient change
/// `y`; skipped when the curvature along the step is not positive.
fn bfgs_update(h: &mut [Vec<f64>], s: &[f64], y: &[f64]) {
    let sy = dot(s, y);
    if sy <= 1e-12 {
        return;
    }
    let n = s.len();
    let hy: Vec<f64> = h.iter().map(|row| dot(row, y)).collect();
    let yhy = dot(y, &hy);
    for i in 0..n {
        for j in 0..n {
            h[i][j] += (1.0 + yhy / sy) * s[i] * s[j] / sy - (hy[i] * s[j] + s[i] * hy[j]) / sy;
        }
    }
}

/// The BFGS direction in the logarithms of the exponents, capped at
/// [`LARGEST_LOG_MOVE`]; `None` when the gradient is zero.
///
/// The first inverse Hessian is a multiple of the identity that makes the
/// first move [`FIRST_LOG_MOVE`]; afterwards it is updated from the change of
/// the gradient over the last move, and forgotten whenever the direction it
/// gives is not downhill.
fn bfgs_direction(
    inverse_hessian: &mut Option<Vec<Vec<f64>>>,
    previous: Option<&(Vec<f64>, Vec<f64>)>,
    x: &[f64],
    gradient: &[f64],
) -> Option<Vec<f64>> {
    let n = x.len();
    let identity = |scale: f64| -> Vec<Vec<f64>> {
        (0..n)
            .map(|i| (0..n).map(|j| if i == j { scale } else { 0.0 }).collect())
            .collect()
    };
    let steepest = gradient.iter().fold(0.0f64, |m, g| m.max(g.abs()));
    if steepest == 0.0 {
        return None;
    }
    let h = inverse_hessian.get_or_insert_with(|| identity(FIRST_LOG_MOVE / steepest));
    if let Some((old_x, old_gradient)) = previous {
        let s: Vec<f64> = x.iter().zip(old_x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = gradient
            .iter()
            .zip(old_gradient)
            .map(|(a, b)| a - b)
            .collect();
        bfgs_update(h, &s, &y);
    }
    let mut direction: Vec<f64> = h.iter().map(|row| -dot(row, gradient)).collect();
    if dot(gradient, &direction) >= 0.0 {
        // Not downhill: forget the curvature and take the gradient.
        *h = identity(FIRST_LOG_MOVE / steepest);
        direction = gradient
            .iter()
            .map(|g| -g * FIRST_LOG_MOVE / steepest)
            .collect();
    }
    let largest = direction.iter().fold(0.0f64, |m, d| m.max(d.abs()));
    if largest > LARGEST_LOG_MOVE {
        for d in &mut direction {
            *d *= LARGEST_LOG_MOVE / largest;
        }
    }
    Some(direction)
}

/// The logarithms, the exponents and the carried-over coefficients of an
/// accepted move.
type Move = (Vec<f64>, Vec<Vec<f64>>, Coefficients);

/// Backtrack along `direction` from `step` until the energy of the set
/// carried over to the trial exponents falls by the Armijo amount; `None`
/// when no step does.
#[allow(
    clippy::too_many_arguments,
    reason = "the state of one line search, each part named"
)]
fn search_exponents(
    problem: &mut Problem<'_>,
    minimised: &Minimised,
    x: &[f64],
    direction: &[f64],
    mut step: f64,
    slope: f64,
    exponents: &[Vec<f64>],
    closest: f64,
) -> Result<Option<Move>> {
    for _ in 0..MAX_BACKTRACKS {
        let trial: Vec<f64> = x.iter().zip(direction).map(|(a, d)| a + step * d).collect();
        let trial_exponents = exponents_of(&trial, exponents);
        // The functions carried over to the new primitives as closely as
        // those allow; a set that cannot be carried over is a refused step.
        let carried =
            match problem
                .plan
                .refit(problem.ctx, &minimised.coefficients, &trial_exponents)
            {
                Ok(carried) => Some(carried),
                Err(error @ QError::Cancelled { .. }) => return Err(error),
                Err(_) => None,
            };
        if let Some(carried) = carried
            && let Some(energy) = energy_at(problem, &carried, &trial_exponents, closest)?
            && energy <= minimised.energy + SUFFICIENT_DECREASE * step * slope
        {
            return Ok(Some((trial, trial_exponents, carried)));
        }
        step *= 0.5;
    }
    Ok(None)
}

/// Move the exponents down the energy: BFGS on their logarithms, the
/// coefficients re-optimised after every accepted move.
fn refine_exponents<'a>(
    ctx: &'a Ctx,
    mut problem: Problem<'a>,
    mut minimised: Minimised,
    options: &Options,
    history: &mut Vec<f64>,
    runs: &mut usize,
    builds: &mut usize,
) -> Result<Refined<'a>> {
    let mut exponents = problem.plan.exponents();
    // No two exponents of a block may come closer than CLOSEST_RATIO — or
    // than the published set already has them, where that is closer still.
    let closest = CLOSEST_RATIO.min(closest_ratio(&exponents) * (1.0 - 4.0 * LOG_DIFFERENCE));
    let mut x = logarithms(&exponents);
    let mut inverse_hessian: Option<Vec<Vec<f64>>> = None;
    let mut previous: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut small_gains = 0usize;
    let mut steps = 0usize;
    let mut converged = false;
    for _ in 0..options.max_exponent_iterations {
        ctx.check_cancelled()?;
        let gradient = exponent_gradient(&mut problem, &minimised, &x, &exponents, closest)?;
        let Some(mut direction) =
            bfgs_direction(&mut inverse_hessian, previous.as_ref(), &x, &gradient)
        else {
            converged = true;
            break;
        };
        // Keep the exponents of a block apart: pairs in contact move
        // together, and the step stops short of a new contact.
        let step = feasible(&x, &mut direction, &exponents, closest);
        let slope = dot(&gradient, &direction);
        if slope >= 0.0 {
            converged = true;
            break;
        }
        let accepted = search_exponents(
            &mut problem,
            &minimised,
            &x,
            &direction,
            step,
            slope,
            &exponents,
            closest,
        )?;
        let Some((trial, trial_exponents, carried)) = accepted else {
            converged = true;
            break;
        };
        // The set at the new exponents, its coefficients re-optimised from
        // where they were.
        let plan = problem.plan.with_exponents(problem.mol, &trial_exponents)?;
        *runs += problem.runs;
        *builds += problem.builds;
        let mut moved = Problem::new(
            ctx,
            problem.mol,
            problem.engine,
            plan,
            problem.scf,
            problem.note.clone(),
        )?;
        // One small gain ends it: the coefficients were optimal a move ago and
        // the next move re-optimises them again.
        let relaxed = minimise(ctx, &mut moved, options, Some(&carried), 1)?;
        let gain = minimised.energy - relaxed.energy;
        previous = Some((x, gradient));
        x = trial;
        exponents = trial_exponents;
        problem = moved;
        minimised = relaxed;
        history.push(minimised.energy);
        steps += 1;
        small_gains = if gain < options.tolerance {
            small_gains + 1
        } else {
            0
        };
        if small_gains >= SMALL_GAINS {
            converged = true;
            break;
        }
    }
    Ok(Refined {
        problem,
        minimised,
        converged,
        steps,
    })
}
