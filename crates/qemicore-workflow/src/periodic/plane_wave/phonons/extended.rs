//! The opt-in members of a finite-displacement phonon job beyond the
//! harmonic force constants: `regression`, `invariance`, `convergence`,
//! `tdep` and `conductivity` of `cell.phonons` (`qha` is [`super::qha`]).
//!
//! # Regression
//!
//! With `cell.phonons.regression` the force constants are fitted by
//! `qemicore_opt::phonons::regression` to the forces of a displacement
//! design instead of differenced one displaced atom at a time. The
//! systematic design is the finite-displacement set, which the fit
//! reproduces to round-off; the random design displaces every supercell atom
//! at once, `count` configurations with their negatives by default. Orders
//! above two are fitted with the second when asked for, and the third feeds
//! `conductivity`. With `cell.phonons.symmetry = "detect"` the operations
//! shrink the space of parameters the fit has to determine; they do not
//! reduce the configurations, which the design fixes.
//!
//! Every configuration is a structure of lower symmetry than the crystal,
//! often of none: the supercell's ground states are reduced by time reversal
//! alone ([`super::DISPLACED_SYMMETRY`]), never by the space group of the
//! undisplaced cell, whatever the primitive job asked for.
//!
//! # The other members
//!
//! - `invariance`: `qemicore_opt::phonons::invariance` on the force
//!   constants before anything is evaluated from them — for a sheet (a slab,
//!   exactly one open direction), whose flexural branch needs the rotational
//!   and zero-stress conditions. It is the one member that admits a slab to a
//!   phonon job.
//! - `convergence`: the force constants again at a second amplitude, by the
//!   same method, and `compare_amplitudes` at the supercell's commensurate
//!   wave vectors and on the job's mesh. Its `numeric` terms go into the
//!   budget and stay in the record.
//! - `tdep`: the self-consistent sampling loop of
//!   `qemicore_opt::phonons::tdep`, started from the job's harmonic force
//!   constants (second order, the job's sum rule and operations).
//! - `conductivity`: `qemicore_opt::phonons::conductivity` from the job's
//!   second-order force constants and the third order of the same fit.
//!
//! Each stage that computes forces starts its own chain of ground states
//! cold, so that a stage's numbers do not depend on which stages ran before
//! it.

use std::cell::RefCell;

use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        cell::CellPhononSpec,
        error_term::ErrorTerm,
        phonon_fit::{
            CellPhononConductivitySpec, CellPhononConvergenceSpec, CellPhononInvarianceSpec,
            CellPhononOrderSpec, CellPhononRegressionSpec, CellPhononTdepSpec,
            PhononAmplitudeConvergence, PhononConductivityResult, PhononFreeEnergyChange,
            PhononInvarianceDefects, PhononInvarianceResult, PhononRegressionOrder,
            PhononRegressionReport, PhononTdepIteration, PhononTdepResult,
        },
    },
    units::WAVENUMBERS_PER_HARTREE,
};
use qemicore_dft::functional::Functional;
use qemicore_opt::cell::Operation;
use qemicore_opt::phonons::{
    self, ForceConstants, Probe, Sample, conductivity, convergence, dynamical, force_constants,
    invariance, projector, regression, symmetric, tdep,
};
use qemicore_pbc::Crystal;
use qemicore_pw::{
    forces,
    scf::{self, Ground},
};

use super::super::{invalid, not_converged};

/// The written spelling of the systematic design, the default.
pub(crate) const SYSTEMATIC: &str = "systematic";
/// The written spelling of the random design.
pub(crate) const RANDOM: &str = "random";
/// The design label of a TDEP fit's report.
pub(crate) const SAMPLED: &str = "sampled";
/// Default seed of a random design and of the TDEP loop.
pub(crate) const DEFAULT_SEED: u64 = 1;
/// Warning code of a TDEP loop that stopped at its iteration limit.
pub(crate) const TDEP_WARNING: &str = "PHONON_TDEP_NOT_CONVERGED";
/// Warning code of invariance conditions that changed the force constants
/// by more than [`INVARIANCE_CHANGE`].
pub(crate) const INVARIANCE_WARNING: &str = "PHONON_INVARIANCE_LARGE_CHANGE";
/// Relative (Frobenius) change of the force constants above which the
/// invariance conditions are said to have reshaped them rather than
/// corrected them: ten per cent is far above the noise of a converged
/// finite difference, and a supercell too small to hold the conditions —
/// a 1×1 sheet, whose few force constants the conditions can annihilate —
/// lands far above it.
pub(crate) const INVARIANCE_CHANGE: f64 = 0.1;
/// Largest number of TDEP iterations a job may ask for.
pub(crate) const MAX_TDEP_ITERATIONS: u32 = 200;

/// The canonical spelling of the opt-in members a finite-displacement job
/// carries, checked against the rest of the block.
pub(super) struct Canonical {
    pub(super) regression: Option<CellPhononRegressionSpec>,
    pub(super) invariance: Option<CellPhononInvarianceSpec>,
    pub(super) convergence: Option<CellPhononConvergenceSpec>,
    pub(super) tdep: Option<CellPhononTdepSpec>,
    pub(super) conductivity: Option<CellPhononConductivitySpec>,
}

/// Validate and resolve `regression`, `invariance`, `convergence`, `tdep`
/// and `conductivity` of a finite-displacement block whose step and
/// temperatures are already resolved. `sheet` says whether the cell is a
/// slab with exactly one open direction.
///
/// # Errors
/// `INVALID_INPUT` naming the member.
#[allow(clippy::too_many_lines)] // One paragraph per member.
pub(super) fn resolve(
    block: &CellPhononSpec,
    step: f64,
    temperatures: &[f64],
    sheet: bool,
) -> Result<Canonical> {
    let regression = block
        .regression
        .as_ref()
        .map(|r| resolve_regression(r, step))
        .transpose()?;
    let invariance = match &block.invariance {
        None => None,
        Some(_) if !sheet => {
            return Err(invalid(
                "cell.phonons.invariance",
                "the rotational-invariance and zero-stress conditions are those of a two-dimensional crystal (a slab: cell.periodic with exactly one open direction); a bulk cell at equilibrium obeys them to the accuracy of its force constants and one away from it is under stress, where the zero-stress conditions are wrong",
            ));
        }
        Some(conditions) => {
            let written = CellPhononInvarianceSpec {
                acoustic_sum: Some(conditions.acoustic_sum.unwrap_or(true)),
                rotational: Some(conditions.rotational.unwrap_or(true)),
                equilibrium: Some(conditions.equilibrium.unwrap_or(true)),
            };
            if written.acoustic_sum == Some(false)
                && written.rotational == Some(false)
                && written.equilibrium == Some(false)
            {
                return Err(invalid(
                    "cell.phonons.invariance",
                    "every condition is off, so the block would impose nothing; leave it out, or keep at least one of acoustic_sum, rotational and equilibrium",
                ));
            }
            Some(written)
        }
    };
    let convergence = match &block.convergence {
        None => None,
        Some(rung) => {
            let own = regression
                .as_ref()
                .and_then(|r| r.amplitude_bohr)
                .unwrap_or(step);
            let other = rung.amplitude_bohr;
            if !(other.is_finite() && other > 0.0 && other <= super::MAX_STEP_BOHR) {
                return Err(invalid(
                    "cell.phonons.convergence.amplitude_bohr",
                    &format!(
                        "a positive displacement of at most {} Bohr; none is assumed",
                        super::MAX_STEP_BOHR
                    ),
                ));
            }
            if other.to_bits() == own.to_bits() {
                return Err(invalid(
                    "cell.phonons.convergence.amplitude_bohr",
                    &format!(
                        "{other} Bohr is the job's own amplitude; the rung compares two different displacements"
                    ),
                ));
            }
            Some(rung.clone())
        }
    };
    let tdep = block.tdep.as_ref().map(resolve_tdep).transpose()?;
    let conductivity = match &block.conductivity {
        None => None,
        Some(asked) => {
            let third = regression
                .as_ref()
                .and_then(|r| r.orders.as_ref())
                .is_some_and(|orders| orders.iter().any(|o| o.order == 3));
            if !third {
                return Err(invalid(
                    "cell.phonons.conductivity",
                    "the three-phonon scattering rates need third-order force constants: give cell.phonons.regression with orders including {\"order\": 3} (and the second)",
                ));
            }
            let points = asked
                .mesh
                .iter()
                .try_fold(1_usize, |n, d| n.checked_mul(*d as usize));
            if asked.mesh.contains(&0) || points.is_none_or(|n| n > conductivity::MAX_POINTS) {
                return Err(invalid(
                    "cell.phonons.conductivity.mesh",
                    &format!(
                        "every division at least 1 and at most {} wave vectors in all (the triplet sum costs their square)",
                        conductivity::MAX_POINTS
                    ),
                ));
            }
            if !(asked.smearing_ha.is_finite() && asked.smearing_ha > 0.0) {
                return Err(invalid(
                    "cell.phonons.conductivity.smearing_ha",
                    "a finite, positive Gaussian width in Hartree; none is assumed, because it must shrink with the mesh spacing",
                ));
            }
            let temperatures = asked
                .temperatures_k
                .clone()
                .unwrap_or_else(|| temperatures.iter().copied().filter(|t| *t > 0.0).collect());
            if temperatures.is_empty()
                || temperatures.len() > phonons::thermo::MAX_TEMPERATURES
                || temperatures.iter().any(|t| !(t.is_finite() && *t > 0.0))
            {
                return Err(invalid(
                    "cell.phonons.conductivity.temperatures_k",
                    "at least one finite, positive temperature in Kelvin (absent, the positive members of cell.phonons.temperatures_k, of which there are none)",
                ));
            }
            Some(CellPhononConductivitySpec {
                mesh: asked.mesh,
                smearing_ha: asked.smearing_ha,
                temperatures_k: Some(temperatures),
                wigner: Some(asked.wigner.unwrap_or(false)),
            })
        }
    };
    Ok(Canonical {
        regression,
        invariance,
        convergence,
        tdep,
        conductivity,
    })
}

#[allow(clippy::too_many_lines)] // One paragraph per member.
fn resolve_regression(
    block: &CellPhononRegressionSpec,
    step: f64,
) -> Result<CellPhononRegressionSpec> {
    let field = |member: &str| format!("cell.phonons.regression.{member}");
    let random = match block.design.as_deref().map(str::trim) {
        None => false,
        Some(name) if name.eq_ignore_ascii_case(SYSTEMATIC) => false,
        Some(name) if name.eq_ignore_ascii_case(RANDOM) => true,
        Some(name) => {
            return Err(invalid(
                &field("design"),
                &format!(
                    "expected \"{SYSTEMATIC}\" (each home-cell atom by ±step_bohr along each axis, the default) or \"{RANDOM}\" (every supercell atom by amplitude_bohr in a random direction); got {name:?}"
                ),
            ));
        }
    };
    let mut orders: Vec<CellPhononOrderSpec> = block.orders.clone().unwrap_or_else(|| {
        vec![CellPhononOrderSpec {
            order: 2,
            cutoff_bohr: None,
        }]
    });
    if orders.is_empty()
        || orders
            .iter()
            .any(|o| o.order == 0 || o.order as usize > projector::MAX_ORDER)
    {
        return Err(invalid(
            &field("orders"),
            &format!(
                "between one and {} orders, each from 1 to {}",
                projector::MAX_ORDER,
                projector::MAX_ORDER
            ),
        ));
    }
    let mut seen: Vec<u32> = orders.iter().map(|o| o.order).collect();
    seen.sort_unstable();
    seen.dedup();
    if seen.len() != orders.len() {
        return Err(invalid(&field("orders"), "each order at most once"));
    }
    if !seen.contains(&2) {
        return Err(invalid(
            &field("orders"),
            "a phonon job needs the second order; give {\"order\": 2} among the orders",
        ));
    }
    if orders
        .iter()
        .any(|o| o.cutoff_bohr.is_some_and(|c| !(c.is_finite() && c > 0.0)))
    {
        return Err(invalid(
            &field("orders"),
            "a cluster cutoff_bohr must be finite and positive; absent keeps every cluster of the supercell",
        ));
    }
    orders.sort_by_key(|o| o.order);
    let ridge = block.ridge.unwrap_or(0.0);
    if !(ridge.is_finite() && ridge >= 0.0) {
        return Err(invalid(
            &field("ridge"),
            "a finite, non-negative fraction of each parameter's curvature",
        ));
    }
    if !random {
        for (member, present) in [
            ("amplitude_bohr", block.amplitude_bohr.is_some()),
            ("count", block.count.is_some()),
            ("pairs", block.pairs.is_some()),
            ("seed", block.seed.is_some()),
        ] {
            if present {
                return Err(invalid(
                    &field(member),
                    "read by design = \"random\" only; the systematic design displaces by cell.phonons.step_bohr, and a member accepted and discarded is not offered",
                ));
            }
        }
        return Ok(CellPhononRegressionSpec {
            design: Some(SYSTEMATIC.into()),
            amplitude_bohr: None,
            count: None,
            pairs: None,
            seed: None,
            orders: Some(orders),
            ridge: Some(ridge),
        });
    }
    let amplitude = block.amplitude_bohr.unwrap_or(step);
    if !(amplitude.is_finite() && amplitude > 0.0 && amplitude <= super::MAX_STEP_BOHR) {
        return Err(invalid(
            &field("amplitude_bohr"),
            &format!(
                "a positive displacement of at most {} Bohr",
                super::MAX_STEP_BOHR
            ),
        ));
    }
    let Some(count) = block.count else {
        return Err(invalid(
            &field("count"),
            "the random design needs the number of configurations; none is assumed, because it sets the cost and whether the data determine the fit",
        ));
    };
    let pairs = block.pairs.unwrap_or(true);
    let total = (count as usize).saturating_mul(1 + usize::from(pairs));
    if count == 0 || total > regression::MAX_CONFIGURATIONS {
        return Err(invalid(
            &field("count"),
            &format!(
                "between 1 and {} configurations in all, pairs counted",
                regression::MAX_CONFIGURATIONS
            ),
        ));
    }
    Ok(CellPhononRegressionSpec {
        design: Some(RANDOM.into()),
        amplitude_bohr: Some(amplitude),
        count: Some(count),
        pairs: Some(pairs),
        seed: Some(block.seed.unwrap_or(DEFAULT_SEED)),
        orders: Some(orders),
        ridge: Some(ridge),
    })
}

fn resolve_tdep(block: &CellPhononTdepSpec) -> Result<CellPhononTdepSpec> {
    let field = |member: &str| format!("cell.phonons.tdep.{member}");
    let quantum = block.quantum.unwrap_or(true);
    let t = block.temperature_k;
    if !(t.is_finite() && t >= 0.0) || (t == 0.0 && !quantum) {
        return Err(invalid(
            &field("temperature_k"),
            "a finite, non-negative temperature in Kelvin, positive with classical amplitudes (quantum = false)",
        ));
    }
    let pairs = block.pairs.unwrap_or(true);
    let total = (block.count as usize).saturating_mul(1 + usize::from(pairs));
    if block.count == 0 || total > regression::MAX_CONFIGURATIONS {
        return Err(invalid(
            &field("count"),
            &format!(
                "between 1 and {} configurations per iteration, pairs counted",
                regression::MAX_CONFIGURATIONS
            ),
        ));
    }
    let iterations = block
        .max_iterations
        .unwrap_or(u32::try_from(tdep::DEFAULT_MAX_ITERATIONS).unwrap_or(u32::MAX));
    if iterations == 0 || iterations > MAX_TDEP_ITERATIONS {
        return Err(invalid(
            &field("max_iterations"),
            &format!("between 1 and {MAX_TDEP_ITERATIONS}"),
        ));
    }
    let mixing = block.mixing.unwrap_or(tdep::DEFAULT_MIXING);
    if !(mixing.is_finite() && mixing > 0.0 && mixing <= 1.0) {
        return Err(invalid(&field("mixing"), "a fraction in (0, 1]"));
    }
    let tolerance = block
        .tolerance_cm1
        .unwrap_or(tdep::DEFAULT_TOLERANCE_WAVENUMBER);
    if !(tolerance.is_finite() && tolerance > 0.0) {
        return Err(invalid(
            &field("tolerance_cm1"),
            "a finite, positive frequency change in cm⁻¹",
        ));
    }
    let floor = block.floor_cm1.unwrap_or(tdep::DEFAULT_FLOOR_WAVENUMBER);
    if !(floor.is_finite() && floor > 0.0) {
        return Err(invalid(
            &field("floor_cm1"),
            "a finite, positive frequency in cm⁻¹",
        ));
    }
    Ok(CellPhononTdepSpec {
        temperature_k: t,
        count: block.count,
        max_iterations: Some(iterations),
        mixing: Some(mixing),
        tolerance_cm1: Some(tolerance),
        pairs: Some(pairs),
        quantum: Some(quantum),
        floor_cm1: Some(floor),
        seed: Some(block.seed.unwrap_or(DEFAULT_SEED)),
    })
}

/// The ground states of displaced supercells: the plane-wave closure every
/// method of `qemicore_opt::phonons` drives, warm-started from the previous
/// structure of the same chain.
pub(crate) struct Engine<'a> {
    species: Vec<u32>,
    periodic: [bool; 3],
    functional: &'a dyn Functional,
    settings: scf::Settings,
    previous: RefCell<Option<Ground>>,
}

impl<'a> Engine<'a> {
    /// A cold chain for the supercells of `crystal`, with the supercell's
    /// engine settings.
    pub(crate) fn new(
        crystal: &Crystal,
        functional: &'a dyn Functional,
        settings: &scf::Settings,
    ) -> Self {
        Self {
            species: crystal.sites().iter().map(|s| s.z).collect(),
            periodic: crystal.periodic(),
            functional,
            settings: *settings,
            previous: RefCell::new(None),
        }
    }

    /// The free energy and forces of one displaced supercell.
    ///
    /// # Errors
    /// The crystal's refusals, the engine's, a ground state that does not
    /// converge, and cancellation.
    pub(crate) fn sample(
        &self,
        ctx: &Ctx,
        lattice: &[[f64; 3]; 3],
        fractional: &[[f64; 3]],
    ) -> Result<Sample> {
        let displaced = super::build(ctx, lattice, fractional, &self.species, self.periodic)?;
        let earlier = self.previous.borrow_mut().take();
        let ground = match &earlier {
            Some(state) => scf::run_from(ctx, &displaced, self.functional, &self.settings, state)?,
            None => scf::run(ctx, &displaced, self.functional, &self.settings)?,
        };
        if !ground.converged {
            return Err(not_converged(&ground, "plane_wave/phonons/scf"));
        }
        let forces = forces::run(ctx, &ground)?;
        let sample = Sample {
            energy: ground.energies.free,
            forces: forces.total,
        };
        *self.previous.borrow_mut() = Some(ground);
        Ok(sample)
    }
}

/// The regression settings a canonical block stands for.
pub(crate) fn regression_settings(
    block: &CellPhononSpec,
    asked: &CellPhononRegressionSpec,
) -> regression::Settings {
    regression::Settings {
        supercell: phonons::supercell::diagonal_matrix(block.supercell),
        orders: asked
            .orders
            .iter()
            .flatten()
            .map(|o| regression::Order {
                order: o.order as usize,
                cutoff: o.cutoff_bohr,
            })
            .collect(),
        correct_acoustic_sum: block.acoustic_sum_rule.unwrap_or(true),
        ridge: asked.ridge.unwrap_or(0.0),
    }
}

/// The design a canonical block stands for, at `amplitude` Bohr (the step of
/// the systematic design, the length of the random one).
pub(crate) fn design(asked: &CellPhononRegressionSpec, amplitude: f64) -> regression::Design {
    if asked.design.as_deref() == Some(RANDOM) {
        regression::Design::Random {
            amplitude,
            count: asked.count.unwrap_or(1) as usize,
            pairs: asked.pairs.unwrap_or(true),
            seed: asked.seed.unwrap_or(DEFAULT_SEED),
        }
    } else {
        regression::Design::Systematic { step: amplitude }
    }
}

/// The amplitude a canonical block displaces by.
pub(crate) fn amplitude(block: &CellPhononSpec) -> f64 {
    block
        .regression
        .as_ref()
        .and_then(|r| r.amplitude_bohr)
        .or(block.step_bohr)
        .unwrap_or(force_constants::DEFAULT_STEP)
}

/// Engine calls of one set of force constants of a canonical block:
/// `planned` is the finite-displacement count (reduced by the space group
/// when asked); a regression's is its design's.
pub(crate) fn evaluations(block: &CellPhononSpec, primitive_atoms: usize, planned: usize) -> usize {
    match &block.regression {
        None => planned,
        Some(asked) if asked.design.as_deref() == Some(RANDOM) => {
            asked.count.unwrap_or(1) as usize * (1 + usize::from(asked.pairs.unwrap_or(true)))
        }
        Some(_) => 6 * primitive_atoms,
    }
}

/// One set of harmonic force constants by the method the block names, at
/// `amplitude` Bohr: differenced (all displacements, or the inequivalent
/// ones with `operations`), or fitted by regression with `operations`
/// shrinking the space of parameters.
///
/// # Errors
/// The method's refusals and the engine's.
pub(crate) fn harmonic(
    ctx: &Ctx,
    primitive: &qemicore_opt::cell::Crystal,
    masses: &[f64],
    block: &CellPhononSpec,
    settings: &phonons::Settings,
    operations: &[Operation],
    amplitude: f64,
    engine: &Engine<'_>,
) -> Result<Harmonic> {
    match &block.regression {
        None => {
            let mut displacement = settings.displacement.clone();
            displacement.step = amplitude;
            let evaluate = |ctx: &Ctx, request: &phonons::Request<'_>| {
                engine.sample(ctx, &request.lattice, request.fractional)
            };
            if operations.is_empty() {
                let constants =
                    force_constants::compute(ctx, primitive, masses, &displacement, evaluate)?;
                Ok(Harmonic {
                    force_constants: constants,
                    plan: None,
                    fit: None,
                })
            } else {
                let reduced =
                    symmetric::run(ctx, primitive, masses, &displacement, operations, evaluate)?;
                Ok(Harmonic {
                    force_constants: reduced.force_constants,
                    plan: Some(reduced.plan),
                    fit: None,
                })
            }
        }
        Some(asked) => {
            let fitted = regression::run(
                ctx,
                primitive,
                masses,
                &regression_settings(block, asked),
                operations,
                &design(asked, amplitude),
                |ctx: &Ctx, request: &regression::Request<'_>| {
                    engine.sample(ctx, &request.lattice, request.fractional)
                },
            )?;
            let constants =
                fitted
                    .second
                    .clone()
                    .ok_or_else(|| qemicore_common::QError::Internal {
                        location: "plane_wave::phonons::extended".into(),
                        message: "a resolved regression fits the second order".into(),
                    })?;
            Ok(Harmonic {
                force_constants: constants,
                plan: None,
                fit: Some(fitted),
            })
        }
    }
}

/// One set of harmonic force constants and how they were obtained.
pub(crate) struct Harmonic {
    /// The second-order force constants, before the invariance conditions.
    pub(crate) force_constants: ForceConstants,
    /// The reduced displacements, when the space group reduced them.
    pub(crate) plan: Option<symmetric::Plan>,
    /// The fit, with `regression`.
    pub(crate) fit: Option<regression::Regression>,
}

/// What the opt-in members computed beside the phonons.
#[derive(Default)]
pub(crate) struct Extras {
    /// The fit of the job's force constants.
    pub(crate) fit: Option<regression::Regression>,
    /// The amplitude rung and the engine calls it added.
    pub(crate) amplitude: Option<(convergence::AmplitudeConvergence, usize)>,
    /// The TDEP loop and its effective modes at the zone centre.
    pub(crate) tdep: Option<(tdep::Effective, phonons::Modes)>,
    /// The thermal conductivity.
    pub(crate) conductivity: Option<conductivity::Conductivity>,
}

/// The amplitude rung, TDEP and the conductivity of a job whose phonons are
/// `computed` from `harmonic`.
///
/// # Errors
/// The methods' refusals, the engine's, and cancellation.
#[allow(clippy::too_many_arguments)] // The job's pieces, each needed by one stage.
pub(crate) fn extras<'a>(
    ctx: &Ctx,
    crystal: &Crystal,
    masses: &[f64],
    block: &CellPhononSpec,
    settings: &phonons::Settings,
    operations: &[Operation],
    computed: &phonons::Phonons,
    fit: Option<regression::Regression>,
    fresh: &dyn Fn() -> Engine<'a>,
) -> Result<Extras> {
    let primitive = super::primitive(crystal);
    let mut extras = Extras {
        fit,
        ..Extras::default()
    };
    if let Some(rung) = &block.convergence {
        let engine = fresh();
        let other = harmonic(
            ctx,
            &primitive,
            masses,
            block,
            settings,
            operations,
            rung.amplitude_bohr,
            &engine,
        )?;
        let calls = other
            .fit
            .as_ref()
            .map_or(other.force_constants.evaluations, |f| {
                f.report.configurations
            });
        let other = match &settings.invariance {
            Some(conditions) => {
                invariance::run(ctx, &other.force_constants, conditions)?.force_constants
            }
            None => other.force_constants,
        };
        let own = &computed.force_constants;
        let points = own.supercell.commensurate_points();
        let probe = Probe {
            points: &points,
            mesh: settings.mesh,
            temperatures: &settings.temperatures,
            zero_wavenumber: settings.zero_wavenumber,
        };
        let (smaller, larger) = if other.step < own.step {
            (&other, own)
        } else {
            (own, &other)
        };
        let measured = convergence::compare_amplitudes(ctx, smaller, larger, &probe)?;
        extras.amplitude = Some((measured, calls));
    }
    if let Some(asked) = &block.tdep {
        let engine = fresh();
        let settings = tdep_settings(block, asked);
        let effective = tdep::run(
            ctx,
            &primitive,
            masses,
            &settings,
            operations,
            &computed.force_constants,
            |ctx: &Ctx, request: &regression::Request<'_>| {
                engine.sample(ctx, &request.lattice, request.fractional)
            },
        )?;
        let second =
            effective
                .fitted
                .second
                .as_ref()
                .ok_or_else(|| qemicore_common::QError::Internal {
                    location: "plane_wave::phonons::extended".into(),
                    message: "a TDEP fit carries the second order".into(),
                })?;
        let gamma = dynamical::solve(ctx, second, [0.0; 3])?;
        extras.tdep = Some((effective, gamma));
    }
    if let Some(asked) = &block.conductivity {
        let third = extras
            .fit
            .as_ref()
            .and_then(|f| f.higher.iter().find(|h| h.order == 3))
            .ok_or_else(|| qemicore_common::QError::Internal {
                location: "plane_wave::phonons::extended".into(),
                message: "a resolved conductivity request fits the third order".into(),
            })?;
        let mut settings = conductivity::Settings::new(
            asked.mesh.map(|n| n as usize),
            asked.temperatures_k.clone().unwrap_or_default(),
            asked.smearing_ha,
        );
        settings.wigner = asked.wigner.unwrap_or(false);
        extras.conductivity = Some(conductivity::run(
            ctx,
            &computed.force_constants,
            third,
            &settings,
        )?);
    }
    Ok(extras)
}

/// The TDEP settings a canonical block stands for: a harmonic fit with the
/// job's sum rule.
pub(crate) fn tdep_settings(block: &CellPhononSpec, asked: &CellPhononTdepSpec) -> tdep::Settings {
    let mut settings = tdep::Settings::new(
        phonons::supercell::diagonal_matrix(block.supercell),
        asked.temperature_k,
        asked.count as usize,
    );
    settings.regression.correct_acoustic_sum = block.acoustic_sum_rule.unwrap_or(true);
    settings.sampling.pairs = asked.pairs.unwrap_or(true);
    settings.sampling.quantum = asked.quantum.unwrap_or(true);
    settings.sampling.floor =
        asked.floor_cm1.unwrap_or(tdep::DEFAULT_FLOOR_WAVENUMBER) / WAVENUMBERS_PER_HARTREE;
    settings.sampling.seed = asked.seed.unwrap_or(DEFAULT_SEED);
    settings.mixing = asked.mixing.unwrap_or(tdep::DEFAULT_MIXING);
    settings.max_iterations = asked
        .max_iterations
        .map_or(tdep::DEFAULT_MAX_ITERATIONS, |n| n as usize);
    settings.tolerance = asked
        .tolerance_cm1
        .unwrap_or(tdep::DEFAULT_TOLERANCE_WAVENUMBER)
        / WAVENUMBERS_PER_HARTREE;
    settings
}

/// A fit's report, as a result carries it.
pub(crate) fn regression_record(
    fitted: &regression::Regression,
    design: &str,
) -> PhononRegressionReport {
    let report = &fitted.report;
    PhononRegressionReport {
        design: design.into(),
        configurations: report.configurations,
        equations: report.equations,
        orders: report
            .orders
            .iter()
            .map(|o| {
                let higher = fitted.higher.iter().find(|h| h.order == o.order);
                PhononRegressionOrder {
                    order: o.order,
                    cutoff_bohr: o.cutoff,
                    clusters: o.clusters,
                    orbits: o.orbits,
                    symmetry_parameters: o.symmetry_parameters,
                    free_parameters: o.free_parameters,
                    entries: higher.map(|h| h.entries().len()),
                    acoustic_sum_residual: higher.map(|h| h.acoustic_sum_residual),
                }
            })
            .collect(),
        free_parameters: report.free_parameters,
        rank: report.rank,
        condition: report.condition,
        ridge: report.ridge,
        force_rms_ha_per_bohr: report.force_rms,
        residual_rms_ha_per_bohr: report.residual_rms,
        relative_residual: report.relative_residual,
        largest_residual_ha_per_bohr: report.largest_residual,
        second_order_sigma_ha_per_bohr2: report.second_order_sigma,
        largest_displacement_bohr: report.largest_displacement,
        reference_force_ha_per_bohr: report.reference_force,
        residual_force_ha_per_bohr: report.residual_force,
        operations: report.operations,
        symmetry_residual_bohr: report.symmetry_residual,
    }
}

/// What the invariance conditions changed, as a result carries it.
pub(crate) fn invariance_record(report: &invariance::Report) -> PhononInvarianceResult {
    let defects = |d: &invariance::Defects| PhononInvarianceDefects {
        acoustic_sum: d.acoustic_sum,
        rotational: d.rotational,
        equilibrium: d.equilibrium,
    };
    PhononInvarianceResult {
        acoustic_sum: report.settings.acoustic_sum,
        rotational: report.settings.rotational,
        equilibrium: report.settings.equilibrium,
        before: defects(&report.before),
        after: defects(&report.after),
        largest_change: report.largest_change,
        relative_change: report.relative_change,
        conditions: report.conditions,
        rank: report.rank,
    }
}

/// The amplitude rung, as a result carries it.
pub(crate) fn amplitude_record(
    measured: &convergence::AmplitudeConvergence,
    evaluations: usize,
    probe_points: usize,
) -> PhononAmplitudeConvergence {
    PhononAmplitudeConvergence {
        smaller_bohr: measured.smaller_step,
        larger_bohr: measured.larger_step,
        evaluations,
        probe_points,
        frequency_change_ha: measured.frequency_change,
        frequency_change_q: measured.frequency_change_at.0,
        frequency_change_mode: measured.frequency_change_at.1,
        frequency_change_rms_ha: measured.frequency_change_rms,
        free_energy: measured
            .free_energy
            .iter()
            .map(|f| PhononFreeEnergyChange {
                temperature_k: f.temperature,
                change_ha: f.change,
            })
            .collect(),
        free_energy_refused: measured.free_energy_refused.clone(),
        terms: amplitude_terms(measured),
    }
}

/// The measured terms of the amplitude rung, in the order the budget takes
/// them: the frequency term, then one free-energy term per temperature.
pub(crate) fn amplitude_terms(measured: &convergence::AmplitudeConvergence) -> Vec<ErrorTerm> {
    std::iter::once(measured.frequency_term.clone())
        .chain(measured.free_energy.iter().map(|f| f.term.clone()))
        .collect()
}

/// The TDEP loop, as a result carries it.
pub(crate) fn tdep_record(effective: &tdep::Effective, gamma: &phonons::Modes) -> PhononTdepResult {
    PhononTdepResult {
        temperature_k: effective.temperature,
        converged: effective.converged,
        evaluations: effective
            .iterations
            .iter()
            .map(|i| i.report.configurations)
            .sum(),
        iterations: effective
            .iterations
            .iter()
            .map(|i| PhononTdepIteration {
                change_ha: i.change,
                lowest_ha: i.lowest,
                imaginary_modes: i.imaginary_modes,
                configurations: i.report.configurations,
                relative_residual: i.report.relative_residual,
                second_order_sigma_ha_per_bohr2: i.report.second_order_sigma,
            })
            .collect(),
        gamma: super::modes(gamma),
        report: regression_record(&effective.fitted, SAMPLED),
    }
}

/// The conductivity, as a result carries it.
#[allow(clippy::cast_possible_truncation)] // Divisions the door bounded far below 2^32.
pub(crate) fn conductivity_record(
    computed: &conductivity::Conductivity,
    asked: &CellPhononConductivitySpec,
) -> PhononConductivityResult {
    PhononConductivityResult {
        mesh: computed.mesh.map(|n| n as u32),
        smearing_ha: asked.smearing_ha,
        temperatures_k: computed.temperatures.clone(),
        kappa_w_per_m_k: computed.kappa.clone(),
        coherence_w_per_m_k: computed.coherence.clone(),
        excluded_modes: computed.excluded_modes,
        unscattered_modes: computed.unscattered_modes,
        omitted: computed.omitted.clone(),
    }
}
