//! `task.prop = "optimize"`: the cell and the atoms in it relaxed by
//! `qemicore_opt::cell`, with the plane-wave engine as the closure it drives.
//!
//! # The closure
//!
//! For every trial structure the driver asks for, the closure builds the
//! crystal, holds the plane-wave set of the driver's *reference* lattice
//! (`scf::Settings::reference_lattice`), runs the ground state — cold the
//! first time, from the previous trial's state afterwards — and returns the
//! free energy, the forces and the stress. A non-collinear job
//! (`cell.spin = "noncollinear"`, [`Spinor`]) runs `noncollinear::run` cold
//! at every trial, the engine having no warm start for spinors, with
//! `forces::run_noncollinear` and `stress::run_noncollinear`. The stress is the engine's own
//! `(1/Ω) dE/dε` at fixed fractional coordinates, tensile positive, which is
//! the driver's convention unchanged. A trial whose self-consistency does not
//! converge is an error of the job, never a sample.
//!
//! # What the result is
//!
//! A plane-wave energy is smooth in the cell only at a fixed set of plane
//! waves, so the driver relaxes at one reference lattice, re-references and
//! relaxes again until the lattice stops moving between references
//! (macro-cycles). What that converges to is the zero of the engine's
//! uncorrected stress at a basis consistent with the cell: no Pulay stress is
//! corrected or estimated, here or in the engine, so at an unconverged cutoff
//! the cell reached is not the cell of the converged basis. The mismatch left
//! and the jump seen at the last re-reference are reported.
//!
//! # Symmetry
//!
//! With `cell.relax.symmetry = "detect"` the operations of the starting
//! structure (`qemicore_pbc::spacegroup::detect`, the engine's own site
//! tolerance) are handed to the driver as constraints: displacements and
//! strain are projected onto what the group leaves invariant, the reduced
//! variable count is recorded, and the driver stops with an error if a
//! structure drifts off the group. With `cell.plane_wave.symmetry =
//! "space_group"` as well, the engine reduces its mesh by the group it finds
//! at *each* trial structure, never by the start's, and a trial at which it
//! finds fewer operations than are held is an error: a mesh is never used for
//! a geometry whose symmetry it does not have. The start is not symmetrised.
//!
//! # What is refused
//!
//! A variable cell on a slab or with a Hubbard term, for which the engine has
//! no stress; the atoms alone in a held cell (`strain_mask` all six) run on
//! the forces, which the engine has for both, and the record says why no
//! stress was evaluated. `cell.plane_wave.symmetry = "space_group"` without
//! `cell.relax.symmetry = "detect"`, because the engine would symmetrise
//! forces and stress with operations the driver had not been told to hold.

use std::cell::RefCell;

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::cell::{CellRelaxSpec, CellRelaxation, CellRelaxationStep, CellRelaxationSymmetry},
    units::Length,
};
use qemicore_dft::functional::Functional;
use qemicore_opt::cell::{self, Constraints, Operation, Sample, StepKind, Stop};
use qemicore_pbc::{
    Crystal, Lattice, Site, point_group,
    spacegroup::{self, SearchLimits},
};
use qemicore_pw::{
    forces::{self, Forces},
    noncollinear,
    scf::{self, Ground},
    stress::{self, Stress},
};

use super::{Resolved, not_converged};

/// What a relaxation asks of the engine at one trial structure.
pub(super) trait Engine {
    /// The ground state the engine converges.
    type Ground;
    /// Converge the ground state of `trial`, from `previous` when the engine
    /// can start from one.
    fn solve(
        &self,
        ctx: &Ctx,
        trial: &Crystal,
        settings: &scf::Settings,
        previous: Option<&Self::Ground>,
    ) -> Result<Self::Ground>;
    /// The error of a trial whose cycle did not converge; `None` when it did.
    fn unconverged(ground: &Self::Ground, stage: &str) -> Option<QError>;
    /// The symmetry operations the engine reduced the mesh by, if it did.
    fn detected(ground: &Self::Ground) -> Option<usize>;
    /// The energy the cycle minimised (the free energy under smearing).
    fn free_energy(ground: &Self::Ground) -> f64;
    /// The forces of a converged state.
    fn forces(&self, ctx: &Ctx, ground: &Self::Ground) -> Result<Forces>;
    /// The stress of a converged state.
    fn stress(&self, ctx: &Ctx, ground: &Self::Ground) -> Result<Stress>;
}

/// The collinear engine (`qemicore_pw::scf`), warm-started from the
/// previous trial.
pub(super) struct Collinear<'a> {
    pub functional: &'a dyn Functional,
}

impl Engine for Collinear<'_> {
    type Ground = Ground;

    fn solve(
        &self,
        ctx: &Ctx,
        trial: &Crystal,
        settings: &scf::Settings,
        previous: Option<&Ground>,
    ) -> Result<Ground> {
        match previous {
            Some(earlier) => scf::run_from(ctx, trial, self.functional, settings, earlier),
            None => scf::run(ctx, trial, self.functional, settings),
        }
    }

    fn unconverged(ground: &Ground, stage: &str) -> Option<QError> {
        (!ground.converged).then(|| not_converged(ground, stage))
    }

    fn detected(ground: &Ground) -> Option<usize> {
        ground
            .reduction()
            .map(qemicore_pw::symmetry::Reduction::detected)
    }

    fn free_energy(ground: &Ground) -> f64 {
        ground.energies.free
    }

    fn forces(&self, ctx: &Ctx, ground: &Ground) -> Result<Forces> {
        forces::run(ctx, ground)
    }

    fn stress(&self, ctx: &Ctx, ground: &Ground) -> Result<Stress> {
        stress::run(ctx, self.functional, ground)
    }
}

/// The non-collinear engine (`qemicore_pw::noncollinear`), cold at every
/// trial, with the job's starting moments and spin-orbit choice.
pub(super) struct Spinor<'a> {
    pub functional: &'a dyn Functional,
    pub options: noncollinear::Options,
}

impl Engine for Spinor<'_> {
    type Ground = noncollinear::Ground;

    fn solve(
        &self,
        ctx: &Ctx,
        trial: &Crystal,
        settings: &scf::Settings,
        _previous: Option<&noncollinear::Ground>,
    ) -> Result<noncollinear::Ground> {
        noncollinear::run(ctx, trial, self.functional, settings, &self.options)
    }

    fn unconverged(ground: &noncollinear::Ground, stage: &str) -> Option<QError> {
        (!ground.converged).then(|| super::spinor_not_converged(ground, stage))
    }

    fn detected(_ground: &noncollinear::Ground) -> Option<usize> {
        // A spinor run uses the full mesh.
        None
    }

    fn free_energy(ground: &noncollinear::Ground) -> f64 {
        ground.energies.free
    }

    fn forces(&self, ctx: &Ctx, ground: &noncollinear::Ground) -> Result<Forces> {
        forces::run_noncollinear(ctx, ground)
    }

    fn stress(&self, ctx: &Ctx, ground: &noncollinear::Ground) -> Result<Stress> {
        stress::run_noncollinear(ctx, self.functional, ground)
    }
}

/// A relaxation and the ground state of the structure it reached.
pub(super) struct Outcome<G = Ground> {
    /// The ground state at the final structure.
    pub ground: G,
    /// Its forces.
    pub forces: Forces,
    /// Its stress; `None` for the atoms of a held cell relaxed where the
    /// engine has no stress, whose refusal is on the record.
    pub stress: Option<Stress>,
    /// The record of the walk.
    pub record: CellRelaxation,
    /// The error to fail with when the walk did not converge.
    pub failure: Option<QError>,
}

/// The spellings of `cell.relax.symmetry`: whether the starting structure's
/// operations are held.
pub(super) const SYMMETRY: [(&str, bool); 2] = [("none", false), ("detect", true)];

/// Whether `cell.relax.symmetry` asks for the operations to be held.
///
/// # Errors
/// [`QError::InvalidInput`] for a spelling not in [`SYMMETRY`].
pub(super) fn holds_symmetry(block: Option<&CellRelaxSpec>) -> Result<bool> {
    match block.and_then(|b| b.symmetry.as_deref()) {
        None => Ok(false),
        Some(name) => SYMMETRY
            .iter()
            .find(|(spelling, _)| *spelling == name)
            .map(|(_, held)| *held)
            .ok_or_else(|| QError::InvalidInput {
                field: "cell.relax.symmetry".into(),
                message: format!(
                    "unknown value {name:?}: \"detect\" holds the operations of the starting structure, \"none\" holds none"
                ),
            }),
    }
}

/// The canonical relaxation block: every default of the driver written out,
/// except the symmetry, which is written only when held so that the identity
/// of a job that does not ask for it is the identity it had before.
pub(super) fn canonical(block: Option<&CellRelaxSpec>) -> CellRelaxSpec {
    let defaults = cell::Settings::default();
    let take = |f: fn(&CellRelaxSpec) -> Option<f64>, default: f64| {
        Some(block.and_then(f).unwrap_or(default))
    };
    #[allow(clippy::cast_possible_truncation)] // The driver's defaults are small counts.
    CellRelaxSpec {
        pressure_gpa: take(|b| b.pressure_gpa, 0.0),
        max_force_ha_per_bohr: take(|b| b.max_force_ha_per_bohr, defaults.max_force),
        max_stress_gpa: take(
            |b| b.max_stress_gpa,
            defaults.max_stress * cell::GPA_PER_ATOMIC_PRESSURE,
        ),
        max_cycles: Some(
            block
                .and_then(|b| b.max_cycles)
                .unwrap_or(defaults.max_cycles as u32),
        ),
        max_macro_cycles: Some(
            block
                .and_then(|b| b.max_macro_cycles)
                .unwrap_or(defaults.max_macro_cycles as u32),
        ),
        reference_tolerance: take(|b| b.reference_tolerance, defaults.reference_tolerance),
        fixed_volume: Some(block.and_then(|b| b.fixed_volume).unwrap_or(false)),
        fixed_shape: Some(block.and_then(|b| b.fixed_shape).unwrap_or(false)),
        strain_mask: Some(block.and_then(|b| b.strain_mask).unwrap_or([false; 6])),
        fixed_ratios: Some(
            block
                .and_then(|b| b.fixed_ratios.clone())
                .unwrap_or_default(),
        ),
        fixed_angles: Some(block.and_then(|b| b.fixed_angles).unwrap_or([false; 3])),
        fixed_atoms: Some(
            block
                .and_then(|b| b.fixed_atoms.clone())
                .unwrap_or_default(),
        ),
        symmetry: holds_symmetry(block)
            .unwrap_or(false)
            .then(|| "detect".to_owned()),
    }
}

/// The driver settings a canonical block stands for. Pressures are converted
/// from GPa with the driver's own constant.
pub(super) fn settings(block: &CellRelaxSpec) -> cell::Settings {
    let defaults = cell::Settings::default();
    cell::Settings {
        max_cycles: block.max_cycles.map_or(defaults.max_cycles, |n| n as usize),
        max_macro_cycles: block
            .max_macro_cycles
            .map_or(defaults.max_macro_cycles, |n| n as usize),
        max_force: block.max_force_ha_per_bohr.unwrap_or(defaults.max_force),
        max_stress: block.max_stress_gpa.map_or(defaults.max_stress, |gpa| {
            gpa / cell::GPA_PER_ATOMIC_PRESSURE
        }),
        pressure: block.pressure_gpa.unwrap_or(0.0) / cell::GPA_PER_ATOMIC_PRESSURE,
        reference_tolerance: block
            .reference_tolerance
            .unwrap_or(defaults.reference_tolerance),
        constraints: Constraints {
            fixed_volume: block.fixed_volume.unwrap_or(false),
            fixed_shape: block.fixed_shape.unwrap_or(false),
            strain_mask: block.strain_mask.unwrap_or([false; 6]),
            fixed_ratios: block
                .fixed_ratios
                .iter()
                .flatten()
                .map(|pair| pair.map(|i| i as usize))
                .collect(),
            fixed_angles: block.fixed_angles.unwrap_or([false; 3]),
            fixed_atoms: block
                .fixed_atoms
                .iter()
                .flatten()
                .map(|i| *i as usize)
                .collect(),
            ..Constraints::default()
        },
        ..defaults
    }
}

fn lattice(rows: [[f64; 3]; 3]) -> Result<Lattice> {
    Lattice::new(rows.map(|v| v.map(Length::bohr)))
}

/// The operations of the starting structure, found at the engine's site
/// tolerance, as the driver takes them, and their record before the walk.
pub(super) fn detected(
    ctx: &Ctx,
    crystal: &Crystal,
) -> Result<(Vec<Operation>, CellRelaxationSymmetry)> {
    let tolerance = qemicore_pw::symmetry::TOLERANCE_BOHR;
    let detection = spacegroup::detect(
        ctx,
        crystal,
        Length::bohr(tolerance),
        SearchLimits::default(),
    )?;
    let class = point_group::from_detection(ctx, &detection)?;
    let operations: Vec<Operation> = detection
        .operations()
        .iter()
        .map(|op| Operation {
            rotation: op.rotation.map(|row| row.map(f64::from)),
            translation: op.translation,
        })
        .collect();
    let crystal_system = serde_json::to_value(class.crystal_system)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_default();
    let record = CellRelaxationSymmetry {
        operations: operations.len(),
        point_group: class.symbol.into(),
        crystal_system,
        detection_tolerance_bohr: tolerance,
        start_residual_bohr: 0.0,
        max_drift_bohr: 0.0,
        drift_tolerance_bohr: cell::SYMMETRY_TOLERANCE,
        free_internal: 0,
        free_strain: 0,
        unconstrained_dimension: 0,
        engine_operations: None,
    };
    Ok((operations, record))
}

/// One evaluated structure, kept so that the next trial starts from it and
/// the last one is reported.
struct Evaluated<G> {
    lattice: [[f64; 3]; 3],
    fractional: Vec<[f64; 3]>,
    ground: G,
    forces: Forces,
    stress: Option<Stress>,
}

/// Relax `crystal` with the controls of `resolved`.
///
/// # Errors
/// Everything the driver and the engine refuse, a trial whose
/// self-consistency does not converge, and cancellation. A walk that stops at
/// a limit is returned with [`Outcome::failure`] set.
pub(super) fn relax(ctx: &Ctx, crystal: &Crystal, resolved: &Resolved) -> Result<Outcome> {
    relax_with(
        ctx,
        crystal,
        resolved,
        &Collinear {
            functional: resolved.functional.as_ref(),
        },
    )
}

/// Relax `crystal` with the controls of `resolved` on `engine`.
///
/// # Errors
/// As [`relax`].
#[allow(clippy::too_many_lines)] // The closure, the walk, then one line per member of the record.
pub(super) fn relax_with<E: Engine>(
    ctx: &Ctx,
    crystal: &Crystal,
    resolved: &Resolved,
    engine_of: &E,
) -> Result<Outcome<E::Ground>> {
    let block = resolved
        .cell()
        .relax
        .as_ref()
        .expect("resolution writes cell.relax for task.prop = optimize");
    let mut settings = settings(block);
    let numbers: Vec<u32> = crystal.sites().iter().map(|s| s.z).collect();
    let periodic = crystal.periodic();
    let start = cell::Crystal {
        lattice: crystal.lattice().vectors_bohr(),
        fractional: crystal.sites().iter().map(|s| s.fractional).collect(),
        species: numbers.clone(),
    };
    let mut symmetry = None;
    if holds_symmetry(Some(block))? {
        let (operations, mut record) = detected(ctx, crystal)?;
        let free = cell::free_coordinates(ctx, &start, &settings)?;
        record.unconstrained_dimension = free.iter().sum();
        settings.constraints.symmetry = operations;
        symmetry = Some(record);
    }
    let held_operations = settings.constraints.symmetry.len();
    let cell_held = settings.constraints.strain_mask == [true; 6];
    // The engine's refusal of a stress, kept when the cell is held and the
    // walk can do without one.
    let stressless: RefCell<Option<String>> = RefCell::new(None);
    let engine_operations: RefCell<Option<usize>> = RefCell::new(None);
    let last: RefCell<Option<Evaluated<E::Ground>>> = RefCell::new(None);
    let evaluate = |ctx: &Ctx,
                    rows: [[f64; 3]; 3],
                    fractional: &[[f64; 3]],
                    reference: [[f64; 3]; 3]|
     -> Result<Sample> {
        let trial = Crystal::new(
            ctx,
            lattice(rows)?,
            periodic,
            numbers
                .iter()
                .zip(fractional)
                .map(|(&z, &fractional)| Site { z, fractional })
                .collect(),
        )?;
        let mut engine = resolved.settings;
        engine.reference_lattice = Some(lattice(reference)?);
        let previous = last.borrow_mut().take();
        let ground = engine_of.solve(ctx, &trial, &engine, previous.as_ref().map(|e| &e.ground))?;
        if let Some(error) = E::unconverged(&ground, "plane_wave/optimize/scf") {
            return Err(error);
        }
        if let Some(detected) = E::detected(&ground) {
            if detected < held_operations {
                return Err(QError::Numeric {
                    operation: "cell relaxation".into(),
                    message: format!(
                        "the engine found {detected} symmetry operations at a trial structure, \
                         fewer than the {held_operations} the relaxation holds: the structure \
                         lost its symmetry, and its reduced mesh would not be valid for it"
                    ),
                });
            }
            *engine_operations.borrow_mut() = Some(detected);
        }
        let forces = engine_of.forces(ctx, &ground)?;
        let stress = if stressless.borrow().is_some() {
            None
        } else {
            match engine_of.stress(ctx, &ground) {
                Ok(stress) => Some(stress),
                Err(refusal @ QError::Unsupported { .. }) if cell_held => {
                    *stressless.borrow_mut() = Some(refusal.to_string());
                    None
                }
                Err(error) => return Err(error),
            }
        };
        let sample = Sample {
            energy: E::free_energy(&ground),
            forces: forces.total.clone(),
            // A held cell needs no stress: the whole strain is held, so it
            // enters only what the constraints report holding.
            stress: stress.as_ref().map_or([[0.0; 3]; 3], |s| s.total),
            fixed_reference: true,
        };
        *last.borrow_mut() = Some(Evaluated {
            lattice: rows,
            fractional: fractional.to_vec(),
            ground,
            forces,
            stress,
        });
        Ok(sample)
    };
    let relaxed = cell::run(ctx, &start, &settings, |ctx, request| {
        evaluate(ctx, request.lattice, request.fractional, request.reference)
    })?;
    // The walk ends on the structure it reports; were its last call a
    // discarded trial, the reported structure is evaluated once more.
    let at_end = |e: &Evaluated<E::Ground>| {
        e.lattice == relaxed.lattice && e.fractional == relaxed.fractional
    };
    if !last.borrow().as_ref().is_some_and(at_end) {
        evaluate(ctx, relaxed.lattice, &relaxed.fractional, relaxed.reference)?;
    }
    let evaluated = last
        .into_inner()
        .expect("the walk evaluated its starting structure");
    let failure = relaxed.no_convergence(&settings);
    let report = &relaxed.constraints;
    let symmetry = symmetry.map(|record| CellRelaxationSymmetry {
        start_residual_bohr: report.symmetry_residual,
        max_drift_bohr: report.symmetry_drift,
        free_internal: report.free_internal,
        free_strain: report.free_strain,
        engine_operations: *engine_operations.borrow(),
        ..record
    });
    let record = CellRelaxation {
        lattice_bohr: relaxed.lattice,
        lengths_bohr: relaxed.parameters.lengths,
        angles_deg: relaxed.parameters.angles.map(f64::to_degrees),
        fractional: relaxed.fractional.clone(),
        volume_bohr3: relaxed.volume,
        energy_ha: relaxed.energy,
        enthalpy_ha: relaxed.enthalpy,
        pressure_gpa: block.pressure_gpa.unwrap_or(0.0),
        max_force_ha_per_bohr: relaxed.max_force,
        max_stress_ha_per_bohr3: relaxed.max_stress,
        max_stress_gpa: relaxed.max_stress_gpa(),
        converged: relaxed.converged,
        stop: match relaxed.stop {
            Stop::Converged => "converged",
            Stop::CycleLimit => "cycle_limit",
            Stop::MacroCycleLimit => "macro_cycle_limit",
        }
        .into(),
        evaluations: relaxed.evaluations,
        macro_cycles: relaxed.macro_cycles,
        reference_mismatch: relaxed.reference_mismatch,
        reference_jump: relaxed
            .reference_jump
            .map(|jump| [jump.energy, jump.max_force, jump.max_stress]),
        optimizer_cell_curvature_ha_per_bohr3: relaxed.cell_curvature,
        held: relaxed.constraints.held.clone(),
        free_dimension: relaxed.constraints.free_dimension,
        volume_drift: relaxed.constraints.volume_drift,
        max_violation: relaxed.constraints.max_violation,
        held_force_ha_per_bohr: relaxed.constraints.held_force,
        held_stress_ha_per_bohr3: relaxed.constraints.held_stress,
        history: relaxed
            .history
            .iter()
            .map(|step| CellRelaxationStep {
                kind: match step.kind {
                    StepKind::Start => "start",
                    StepKind::Accepted => "accepted",
                    StepKind::Rereference => "rereference",
                }
                .into(),
                macro_cycle: step.macro_cycle,
                energy_ha: step.energy,
                enthalpy_ha: step.enthalpy,
                lattice_bohr: step.lattice,
                volume_bohr3: step.volume,
                max_force_ha_per_bohr: step.max_force,
                max_stress_ha_per_bohr3: step.max_stress,
                max_displacement_bohr: step.max_displacement,
                rejected: step.rejected,
            })
            .collect(),
        symmetry,
        stress_unavailable: stressless.into_inner(),
    };
    Ok(Outcome {
        ground: evaluated.ground,
        forces: evaluated.forces,
        stress: evaluated.stress,
        record,
        failure,
    })
}
