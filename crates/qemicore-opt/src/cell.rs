//! Cell relaxation: the lattice as six more coordinates of the optimizer.
//!
//! A crystal has `3N` atomic coordinates
//! and a cell; relaxing both is one optimization, with the same
//! rational-function steps and BFGS update as [`crate::rfo`], not a second
//! optimizer inside each periodic engine. This module supplies what the
//! molecular driver lacks: coordinates for the cell, the gradient assembled
//! from forces and stress, a scaling that puts the two kinds of coordinate on
//! one footing, the constraints of a cell, and the restart protocol a
//! fixed-basis engine needs.
//!
//! # It takes a closure, as the molecular driver does
//!
//! [`run`] is given `Fn(&Ctx, &Request) -> Result<Sample>` and knows nothing
//! about plane waves, k points or pseudopotentials. The lattice is a plain
//! `3 × 3` array whose **rows** are the vectors `a`, `b`, `c` in Bohr, the
//! positions are fractional, and this crate depends on neither periodic crate.
//!
//! # Coordinates
//!
//! With `A₀` the starting lattice (rows) and `s_a` the fractional positions,
//! the generalised coordinates are
//!
//! ```text
//! u_a = A₀ᵀ s_a            the positions in the starting cell, Bohr (3N)
//! ε   = F − 1              a symmetric strain of the starting cell (6)
//! ```
//!
//! and the structure they describe is `a_i = F a₀,i`, `r_a = F u_a`: the
//! lattice is `A = A₀ F` and the fractional positions are `(A₀ᵀ)⁻¹ u_a`
//! whatever `F` is. `u` is the fractional position in fixed units of length,
//! so "fixed `u`" means "fixed fractional coordinates", and a different choice
//! of lattice vectors for the same crystal gives the same `u`.
//!
//! `F` is held symmetric, which is what excludes rigid rotation: any
//! deformation is a symmetric stretch followed by a rotation, and the energy
//! does not depend on the rotation. `F` is always measured from the *starting*
//! cell, also across the re-referencing described below, so a held strain
//! component means one thing for the whole run. The six components are stored
//! in the orthonormal (Mandel) order `xx, yy, zz, √2·yz, √2·xz, √2·xy`, in
//! which the Euclidean length of the six-vector is the Frobenius norm of `ε`
//! and a rotation of the crystal acts orthogonally.
//!
//! The linear strain was chosen over the logarithmic one because its gradient
//! is closed-form for any `F`; the price is that fixed volume is a curved
//! constraint, handled by [`Constraints`].
//!
//! # The gradient, and the sign of the stress
//!
//! The closure returns forces `f_a = −∂E/∂r_a` and the stress
//!
//! ```text
//! σ = (1/Ω) dE/dη      for r → (1 + η) r at fixed fractional coordinates
//! ```
//!
//! Tensile stress is positive: a cell that would lower its energy by
//! shrinking has `σ > 0`, and the pressure is `−tr σ / 3`. It is `+σ` in that
//! convention that must be returned, not the "external pressure" tensor `−σ`
//! some codes print. This is `qemicore_pw::stress::Stress::total` unchanged.
//!
//! A change `dF` of the deformation is the incremental strain `η = dF F⁻¹` of
//! the current cell, so `dE = Ω σ : dF F⁻¹`, and with `r_a = F u_a`:
//!
//! ```text
//! ∂E/∂u_a = −F f_a                         (∂E/∂s_a = −A f_a)
//! ∂E/∂ε   = Ω · sym(σ F⁻¹)
//! ```
//!
//! No atomic term appears in the cell block **because the stress is taken at
//! fixed fractional coordinates**, which is also what holding `u` fixed means.
//! A stress differentiated at fixed Cartesian positions `σ_c` must be
//! converted before it is returned: `Ω σ = Ω σ_c − Σ_a sym(f_a ⊗ r_a)`.
//! [`Chart::gradient`] is the assembly, and the tests difference a model
//! energy against it in a triclinic cell at a finite strain.
//!
//! An external pressure `p` enters as the enthalpy `H = E + pΩ`: since
//! `dΩ = Ω tr η`, the stress in the formulas above becomes `σ + p·1`, and what
//! is minimised, tested for descent and reported as [`Relaxed::enthalpy`] is
//! `H`.
//!
//! # Scaling
//!
//! An atomic coordinate is a length with a curvature near a bond's, while a
//! strain is dimensionless with a curvature near `Ω` times an elastic
//! constant — hundreds of times larger, and growing with the cell. A joint
//! step in the raw coordinates is governed by that ratio. The cell block is
//! therefore stepped in `L ε`, with the cell length
//!
//! ```text
//! L² = 3 Ω₀ B / k
//! ```
//!
//! where `k` is [`Settings::atomic_curvature`] and `B` is
//! [`Settings::bulk_modulus`]. The derivation: for an isotropic strain
//! `ε = (δ/3)·1` the energy is `½ Ω B δ²`, and `ε : ε = δ²/3`, so a diagonal
//! model `½ c ε : ε` has `c = 3 Ω B`; requiring `c / L² = k` gives `L`. `L²`
//! is a length squared per atom times the number of atoms, the same extensive
//! scaling as the usual "cell factor". In the scaled coordinates **the initial
//! Hessian is `k` times the identity** on both blocks, the trust radius is one
//! number in Bohr, and a wrong `B` costs cycles, never the answer.
//!
//! # Fixed reference lattices, and what the macro-cycles converge to
//!
//! A plane-wave engine keeps its energy smooth in the cell by holding the
//! integer plane-wave set of a *reference* lattice. Its stress is then the
//! exact derivative of that fixed-basis energy, and the minimum of that energy
//! is not the minimum at fixed cutoff. Such a closure sets
//! [`Sample::fixed_reference`], and [`run`] then works in macro-cycles: relax
//! with [`Request::reference`] held, set the reference to the lattice reached,
//! evaluate again, and repeat until the lattice of a relaxed macro-cycle
//! differs from its reference by less than [`Settings::reference_tolerance`].
//! There is no second callback: the reference is a field of every request, so
//! the closure builds its basis for it and notices a change by comparing.
//!
//! The fixed point of that protocol is the structure where **the
//! fixed-reference stress, evaluated with the reference equal to the lattice,
//! vanishes**. If the reference dependence has no first-order term there (the
//! model in the tests), that is the true minimum. A real plane-wave energy
//! does have one, the Pulay stress, which the engine does not correct, so the
//! result is the zero of the uncorrected stress at a cutoff-consistent basis;
//! this driver cannot see the difference and does not estimate it. What it
//! does report is the mismatch left at the end and the jump in energy, forces
//! and stress seen at the last re-reference.
//!
//! # Driving a plane-wave engine
//!
//! The closure a workflow builds around `qemicore_pw`, in outline; the
//! previous ground state lives in a `RefCell` beside it:
//!
//! ```text
//! |ctx, request| {
//!     let crystal  = Crystal::new(ctx, lattice(request.lattice), [true; 3], sites(request.fractional))?;
//!     let settings = scf::Settings { reference_lattice: Some(lattice(request.reference)), .. };
//!     let ground   = match previous.take() {
//!         Some(p) => scf::run_from(ctx, &crystal, functional, &settings, &p)?,
//!         None    => scf::run(ctx, &crystal, functional, &settings)?,
//!     };
//!     let sample = Sample {
//!         energy: ground.energies.free,   // what forces and stress differentiate
//!         forces: forces::run(ctx, &ground)?.total,
//!         stress: stress::run(ctx, functional, &ground)?.total,
//!         fixed_reference: true,
//!     };
//!     previous.replace(Some(ground));
//!     Ok(sample)
//! }
//! ```
//!
//! `scf::run_from` carries the density across a change of reference, so the
//! closure needs no special case for the first call of a macro-cycle.
//!
//! # Symmetry
//!
//! Operations supplied in [`Constraints::symmetry`] are held by projecting
//! the gradient and every step onto the subspace their average leaves
//! invariant: the displacements `(1/|G|) Σ R δ` carried along each atom's
//! orbit, and the strains `(1/|G|) Σ R ε Rᵀ`. The free internal parameters and
//! free strain components are reported ([`ConstraintReport::free_internal`],
//! [`ConstraintReport::free_strain`]); [`Symmetrizer`] gives the same average
//! and counts for one structure without a walk. Before every evaluation the
//! walk checks that the structure has not drifted off the group by more than
//! [`SYMMETRY_TOLERANCE`], and stops with an error if it has.
//!
//! The projection is the same walk in fewer variables, not a different one:
//! with the model Hessian a multiple of the identity and BFGS updates built
//! from symmetric steps and gradient changes, a walk started from a
//! symmetric structure on a symmetric energy takes the same steps with or
//! without the operations, to round-off. What the operations buy is
//! robustness: an engine whose forces or stress carry components the
//! symmetry forbids (a k mesh without the point symmetry, numerical noise)
//! is not followed off the group, and the reported free dimension is the
//! true number of variables.
//!
//! # What is not here
//!
//! Atoms are never wrapped into the cell, the start is not symmetrised, no
//! symmetry is detected (operations are supplied by the caller), the Hessian
//! is a diagonal model with no knowledge of bonds, and nothing in this crate
//! calls an electronic-structure engine: the validation here is on analytic
//! model crystals.

mod chart;
mod constraints;
mod symmetry;
mod walk;

#[cfg(test)]
mod tests;

use qemicore_common::ctx::Ctx;
use qemicore_common::units::{JOULES_PER_HARTREE, METRES_PER_BOHR};
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;

pub use chart::{Chart, Configuration, Parameters};
pub use constraints::{
    ConstraintReport, Constraints, FixedFractional, Operation, RESTORE_TOLERANCE,
    SYMMETRY_TOLERANCE,
};
pub use symmetry::Symmetrizer;

use chart::Mat3;
use constraints::Subspace;

/// Largest number of atoms in the cell.
///
/// The Hessian is dense in all `3N + 6` coordinates and is diagonalised once
/// per cycle, so the cost is cubic; 200 atoms is a 606-dimensional problem.
pub const MAX_ATOMS: usize = 200;
/// Largest number of symmetry operations accepted.
pub const MAX_OPERATIONS: usize = 1024;
/// Ceiling on [`Settings::max_cycles`].
pub const CYCLE_CEILING: usize = 10_000;
/// Ceiling on [`Settings::max_macro_cycles`].
pub const MACRO_CYCLE_CEILING: usize = 100;

/// Accepted steps allowed over all macro-cycles.
pub const MAX_CYCLES: usize = 200;
/// Reference lattices allowed, the first included.
pub const MAX_MACRO_CYCLES: usize = 10;
/// Largest force component that counts as converged, Hartree per Bohr.
pub const MAX_FORCE: f64 = 4.5e-4;
/// Largest stress component that counts as converged, Hartree per Bohr³
/// (0.05 GPa, half a kilobar).
pub const MAX_STRESS: f64 = 1.7e-6;
/// Largest enthalpy change of the last step that counts as converged, Hartree
/// per cell.
pub const ENERGY_CHANGE: f64 = 1e-6;
/// Largest displacement of the last step that counts as converged, Bohr: of
/// an atom at fixed strain, or of a component of a lattice vector.
pub const MAX_DISPLACEMENT: f64 = 1.8e-3;
/// Initial trust radius in the scaled coordinates, Bohr.
pub const TRUST_RADIUS: f64 = 0.3;
/// Ceiling the trust radius may grow to, Bohr.
pub const MAX_TRUST: f64 = 0.5;
/// Largest change of a strain component in one step.
///
/// A second limit beside the trust radius because the trust radius is in the
/// scaled coordinates: for a small stiff cell `L` is a few Bohr and a step of
/// the full radius would be a strain above ten per cent, more than a warm
/// start or a fixed plane-wave set should be asked to follow.
pub const MAX_STRAIN_STEP: f64 = 0.05;
/// Curvature of the atomic block of the initial Hessian, Hartree per Bohr².
/// The stretch constant of [`crate::model`], used as a diagonal.
pub const ATOMIC_CURVATURE: f64 = 0.45;
/// Bulk modulus behind the cell block of the initial Hessian, Hartree per
/// Bohr³ (100 GPa).
pub const BULK_MODULUS: f64 = 3.4e-3;
/// Largest component of `R⁻¹A − 1` between a relaxed lattice `A` and the
/// reference `R` it was relaxed at that ends the macro-cycles.
pub const REFERENCE_TOLERANCE: f64 = 1e-4;

/// Gigapascals per Hartree per Bohr³, from the two base constants.
pub const GPA_PER_ATOMIC_PRESSURE: f64 =
    JOULES_PER_HARTREE / (METRES_PER_BOHR * METRES_PER_BOHR * METRES_PER_BOHR) * 1e-9;

/// The starting structure.
#[derive(Debug, Clone, PartialEq)]
pub struct Crystal {
    /// Lattice vectors `a`, `b`, `c` as rows, in Bohr, right-handed.
    pub lattice: [[f64; 3]; 3],
    /// Fractional positions, one per atom. Not wrapped, here or on return.
    pub fractional: Vec<[f64; 3]>,
    /// One label per atom; equal labels mean the same species. Read only to
    /// check that a symmetry operation maps like onto like.
    pub species: Vec<u32>,
}

impl Crystal {
    /// Check that the structure can be relaxed.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a non-finite, singular or left-handed
    /// lattice, no atoms or more than [`MAX_ATOMS`], a species list of the
    /// wrong length, a non-finite position, or two atoms at one site.
    pub fn validate(&self) -> Result<()> {
        chart::check_lattice(&self.lattice)?;
        let atoms = self.fractional.len();
        if atoms == 0 || atoms > MAX_ATOMS {
            return Err(invalid(
                "cell.fractional",
                format!("expected 1 to {MAX_ATOMS} atoms, got {atoms}"),
            ));
        }
        if self.species.len() != atoms {
            return Err(invalid(
                "cell.species",
                format!("{} labels for {atoms} atoms", self.species.len()),
            ));
        }
        if !self.fractional.iter().flatten().all(|x| x.is_finite()) {
            return Err(invalid(
                "cell.fractional",
                "non-finite fractional coordinate".into(),
            ));
        }
        chart::check_distinct(&self.lattice, &self.fractional)
    }
}

/// What the closure is asked to evaluate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Request<'a> {
    /// Lattice vectors as rows, in Bohr.
    pub lattice: [[f64; 3]; 3],
    /// Fractional positions, in input atom order.
    pub fractional: &'a [[f64; 3]],
    /// The lattice a fixed-basis engine must build its basis for. Constant
    /// within a macro-cycle and equal to [`Request::lattice`] on the first
    /// evaluation of each; an engine whose stress is the derivative of the
    /// energy it returns for any cell ignores it.
    pub reference: [[f64; 3]; 3],
    /// Index of the macro-cycle, from zero.
    pub macro_cycle: usize,
}

/// What the closure returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    /// Energy per cell, Hartree. With smearing, the free energy the forces
    /// and stress are derivatives of.
    pub energy: f64,
    /// Forces on the atoms, Cartesian, Hartree per Bohr, in input order.
    pub forces: Vec<[f64; 3]>,
    /// Stress `(1/Ω) dE/dη` at fixed fractional coordinates, Hartree per
    /// Bohr³, tensile positive.
    pub stress: [[f64; 3]; 3],
    /// Whether energy and stress are consistent only while
    /// [`Request::reference`] is held, as for a fixed plane-wave set. Must be
    /// the same for every sample of a run.
    pub fixed_reference: bool,
}

/// Thresholds, step control, the model Hessian and the constraints.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Accepted steps allowed over all macro-cycles.
    pub max_cycles: usize,
    /// Reference lattices allowed, the first included.
    pub max_macro_cycles: usize,
    /// Largest force component that counts as converged, Hartree per Bohr.
    pub max_force: f64,
    /// Largest stress component that counts as converged, Hartree per Bohr³.
    pub max_stress: f64,
    /// Largest enthalpy change of the last step that counts as converged.
    pub energy_change: f64,
    /// Largest displacement of the last step that counts as converged, Bohr.
    pub max_displacement: f64,
    /// Initial trust radius in the scaled coordinates, Bohr.
    pub trust_radius: f64,
    /// Ceiling the trust radius may grow to, Bohr.
    pub max_trust: f64,
    /// Largest change of a strain component in one step.
    pub max_strain_step: f64,
    /// External pressure, Hartree per Bohr³; the enthalpy `E + pΩ` is
    /// minimised.
    pub pressure: f64,
    /// Curvature of the atomic block of the initial Hessian, Hartree per Bohr².
    pub atomic_curvature: f64,
    /// Bulk modulus behind the cell block of the initial Hessian and the cell
    /// length, Hartree per Bohr³.
    pub bulk_modulus: f64,
    /// Lattice mismatch with the reference that ends the macro-cycles.
    pub reference_tolerance: f64,
    /// What is held.
    pub constraints: Constraints,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            max_cycles: MAX_CYCLES,
            max_macro_cycles: MAX_MACRO_CYCLES,
            max_force: MAX_FORCE,
            max_stress: MAX_STRESS,
            energy_change: ENERGY_CHANGE,
            max_displacement: MAX_DISPLACEMENT,
            trust_radius: TRUST_RADIUS,
            max_trust: MAX_TRUST,
            max_strain_step: MAX_STRAIN_STEP,
            pressure: 0.0,
            atomic_curvature: ATOMIC_CURVATURE,
            bulk_modulus: BULK_MODULUS,
            reference_tolerance: REFERENCE_TOLERANCE,
            constraints: Constraints::default(),
        }
    }
}

impl Settings {
    /// Reject a settings block that cannot describe a relaxation.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a non-positive or non-finite threshold,
    /// radius or curvature, a strain step above one half, a non-finite
    /// pressure, a cycle or macro-cycle budget of zero or above its ceiling,
    /// or a trust ceiling below the starting radius. The constraints are
    /// checked against the structure by [`run`].
    pub fn validate(&self) -> Result<()> {
        let positive = [
            ("max_force", self.max_force),
            ("max_stress", self.max_stress),
            ("energy_change", self.energy_change),
            ("max_displacement", self.max_displacement),
            ("trust_radius", self.trust_radius),
            ("max_trust", self.max_trust),
            ("max_strain_step", self.max_strain_step),
            ("atomic_curvature", self.atomic_curvature),
            ("bulk_modulus", self.bulk_modulus),
            ("reference_tolerance", self.reference_tolerance),
        ];
        for (field, value) in positive {
            if !(value.is_finite() && value > 0.0) {
                return Err(invalid(
                    &format!("cell.{field}"),
                    format!("expected a positive finite value, got {value}"),
                ));
            }
        }
        if self.max_strain_step > 0.5 {
            return Err(invalid(
                "cell.max_strain_step",
                format!("a strain step of {} exceeds 0.5", self.max_strain_step),
            ));
        }
        if !self.pressure.is_finite() {
            return Err(invalid("cell.pressure", "non-finite pressure".into()));
        }
        if self.max_cycles == 0 || self.max_cycles > CYCLE_CEILING {
            return Err(invalid(
                "cell.max_cycles",
                format!("expected 1 to {CYCLE_CEILING}, got {}", self.max_cycles),
            ));
        }
        if self.max_macro_cycles == 0 || self.max_macro_cycles > MACRO_CYCLE_CEILING {
            return Err(invalid(
                "cell.max_macro_cycles",
                format!(
                    "expected 1 to {MACRO_CYCLE_CEILING}, got {}",
                    self.max_macro_cycles
                ),
            ));
        }
        if self.max_trust < self.trust_radius {
            return Err(invalid(
                "cell.max_trust",
                format!(
                    "the trust ceiling {} is below the starting radius {}",
                    self.max_trust, self.trust_radius
                ),
            ));
        }
        Ok(())
    }
}

/// What a record of the history describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepKind {
    /// The starting structure, before any step.
    Start,
    /// An accepted step.
    Accepted,
    /// The same structure evaluated again at a new reference lattice.
    Rereference,
}

/// One record of the history: every evaluation the walk moved to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    /// What this record describes.
    pub kind: StepKind,
    /// Macro-cycle it belongs to, from zero.
    pub macro_cycle: usize,
    /// Energy per cell, Hartree.
    pub energy: f64,
    /// `E + pΩ`, Hartree; the energy when the pressure is zero.
    pub enthalpy: f64,
    /// Change of the enthalpy from the previous record.
    pub enthalpy_change: f64,
    /// Lattice vectors as rows, Bohr.
    pub lattice: [[f64; 3]; 3],
    /// Cell volume, Bohr³.
    pub volume: f64,
    /// Largest force component in the free subspace, Hartree per Bohr.
    pub max_force: f64,
    /// Largest stress component in the free subspace, Hartree per Bohr³.
    pub max_stress: f64,
    /// Largest displacement taken, Bohr; zero for a record that is not a step.
    pub max_displacement: f64,
    /// Trust radius after the record.
    pub trust_radius: f64,
    /// Uphill trials discarded before the step was accepted.
    pub rejected: usize,
    /// Whether the BFGS update was applied.
    pub hessian_updated: bool,
}

/// Why the walk stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// Every criterion met, and the reference within tolerance of the lattice.
    Converged,
    /// [`Settings::max_cycles`] accepted steps were taken.
    CycleLimit,
    /// Each macro-cycle converged, and the lattice was still moving between
    /// references after [`Settings::max_macro_cycles`].
    MacroCycleLimit,
}

/// What changed when the same structure was evaluated at a new reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceJump {
    /// Energy at the new reference minus energy at the old, Hartree.
    pub energy: f64,
    /// Largest change of a force component, Hartree per Bohr.
    pub max_force: f64,
    /// Largest change of a stress component, Hartree per Bohr³.
    pub max_stress: f64,
}

/// The result of a relaxation. Converged or not: see [`Relaxed::converged`].
#[derive(Debug, Clone, PartialEq)]
pub struct Relaxed {
    /// Lattice reached, rows in Bohr.
    pub lattice: [[f64; 3]; 3],
    /// Its lengths and angles.
    pub parameters: Parameters,
    /// Fractional positions reached, unwrapped.
    pub fractional: Vec<[f64; 3]>,
    /// Cell volume, Bohr³.
    pub volume: f64,
    /// Energy per cell at that structure, Hartree.
    pub energy: f64,
    /// `E + pΩ` at that structure, Hartree.
    pub enthalpy: f64,
    /// Forces as the closure returned them, Hartree per Bohr.
    pub forces: Vec<[f64; 3]>,
    /// Stress as the closure returned it, Hartree per Bohr³.
    pub stress: [[f64; 3]; 3],
    /// Largest force component in the free subspace, Hartree per Bohr.
    pub max_force: f64,
    /// Largest stress component in the free subspace, Hartree per Bohr³, with
    /// the external pressure included: the quantity convergence is tested on.
    /// It is the cell block of the projected gradient `G` mapped back as
    /// `sym(G F)/Ω`, which is `σ + p` exactly when the stress or the
    /// deformation is isotropic and to second order in the strain otherwise.
    pub max_stress: f64,
    /// Whether every criterion was met.
    pub converged: bool,
    /// Why the walk stopped.
    pub stop: Stop,
    /// Every evaluation the walk moved to, the start included.
    pub history: Vec<Step>,
    /// Calls of the closure, rejected trials included.
    pub evaluations: usize,
    /// Reference lattices used.
    pub macro_cycles: usize,
    /// Reference lattice of the final sample, rows in Bohr.
    pub reference: [[f64; 3]; 3],
    /// Largest component of `R⁻¹A − 1` between the final lattice and that
    /// reference: the inconsistency left in the final sample. `None` when the
    /// closure does not depend on the reference.
    pub reference_mismatch: Option<f64>,
    /// What the last change of reference did to the sample; `None` when the
    /// reference never changed.
    pub reference_jump: Option<ReferenceJump>,
    /// Curvature of the final BFGS Hessian along a uniform dilation, per unit
    /// volume, Hartree per Bohr³. A by-product of the optimizer and **not** a
    /// bulk modulus: it is the starting guess wherever the walk did not probe
    /// the volume, it holds the atoms at fixed fractional positions, and it
    /// includes the `pΩ` term under pressure.
    pub cell_curvature: f64,
    /// What was held and how well.
    pub constraints: ConstraintReport,
}

impl Relaxed {
    /// [`Relaxed::max_stress`] in gigapascals.
    #[must_use]
    pub fn max_stress_gpa(&self) -> f64 {
        self.max_stress * GPA_PER_ATOMIC_PRESSURE
    }

    /// The error a caller should fail with when the walk did not converge;
    /// `None` when it did. The history stays on this result.
    ///
    /// A cycle limit is [`QError::OptNoConvergence`], the shape the molecular
    /// driver's callers use. That variant has no stress field, so a walk
    /// whose forces and displacement are within tolerance while the stress is
    /// not still reports through it. A macro-cycle limit is not a failure of
    /// the search — every inner relaxation converged — and is reported as
    /// [`QError::Numeric`] naming the reference mismatch.
    #[must_use]
    pub fn no_convergence(&self, settings: &Settings) -> Option<QError> {
        match self.stop {
            Stop::Converged => None,
            Stop::CycleLimit => {
                let steps = self
                    .history
                    .iter()
                    .filter(|s| s.kind == StepKind::Accepted)
                    .count();
                Some(QError::OptNoConvergence {
                    cycles: u32::try_from(steps).unwrap_or(u32::MAX),
                    max_force: self.max_force,
                    force_threshold: settings.max_force,
                    max_displacement: self.history.last().map_or(0.0, |s| s.max_displacement),
                    displacement_threshold: settings.max_displacement,
                })
            }
            Stop::MacroCycleLimit => Some(numeric(&format!(
                "the lattice was still moving between reference lattices after {} macro-cycles \
                 (mismatch {:e} > {:e})",
                self.macro_cycles,
                self.reference_mismatch.unwrap_or(f64::NAN),
                settings.reference_tolerance
            ))),
        }
    }
}

/// Bytes [`run`] reserves for a cell of `atoms` atoms: ten dense matrices of
/// the augmented dimension `3N + 7`.
#[must_use]
pub fn workspace_bytes(atoms: usize) -> u64 {
    let n = 3 * atoms as u64 + 7;
    10 * 8 * n * n
}

/// Relax the atoms and the cell to a minimum of the enthalpy.
///
/// The closure is called once per trial structure and must rebuild everything
/// that depends on the geometry; a warm start from the previous call is its
/// own business. See the module documentation for the conventions it must
/// follow and for the macro-cycles a fixed-reference engine is driven through.
///
/// A walk that reaches a cycle limit returns the structure reached with
/// [`Relaxed::converged`] false and the whole history;
/// [`Relaxed::no_convergence`] turns that into the error to fail with.
///
/// # Errors
/// [`QError::InvalidInput`] for settings, a structure or constraints that
/// cannot be relaxed, including contradictory constraints, and for a sample of
/// the wrong length or one whose `fixed_reference` flag changed;
/// [`QError::Numeric`] for a non-finite sample, a stress whose antisymmetric
/// part exceeds the stress threshold, a step with no admissible trial or a
/// constraint that cannot be restored; [`QError::MemoryExceeded`];
/// [`QError::Cancelled`]; and whatever the closure returns.
pub fn run<F>(
    ctx: &Ctx,
    crystal: &Crystal,
    settings: &Settings,
    energy_forces_stress: F,
) -> Result<Relaxed>
where
    F: Fn(&Ctx, &Request<'_>) -> Result<Sample>,
{
    ctx.check_cancelled()?;
    settings.validate()?;
    crystal.validate()?;
    let _workspace = Reservation::new(ctx, workspace_bytes(crystal.fractional.len()))?;
    let stage = ctx.stage("optimize_cell");
    let ctx = &*stage;
    let chart = Chart::new(crystal, settings)?;
    let space = Subspace::new(ctx, &chart, crystal, settings)?;
    walk::relax(ctx, &chart, &space, settings, &energy_forces_stress)
}

/// The free atomic coordinates and free strain components a relaxation of
/// `crystal` under `settings` would have, without calling any closure: the
/// [`ConstraintReport::free_internal`] and [`ConstraintReport::free_strain`]
/// [`run`] would report.
///
/// # Errors
/// As [`run`] before its first evaluation: settings, structure or constraints
/// that cannot be relaxed, [`QError::MemoryExceeded`] and [`QError::Cancelled`].
pub fn free_coordinates(ctx: &Ctx, crystal: &Crystal, settings: &Settings) -> Result<[usize; 2]> {
    ctx.check_cancelled()?;
    settings.validate()?;
    crystal.validate()?;
    let _workspace = Reservation::new(ctx, workspace_bytes(crystal.fractional.len()))?;
    let chart = Chart::new(crystal, settings)?;
    let space = Subspace::new(ctx, &chart, crystal, settings)?;
    let report = space.report(&chart, &chart.origin(), None, 0.0, 0.0, 0.0);
    Ok([report.free_internal, report.free_strain])
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "cell relaxation".into(),
        message: message.into(),
    }
}

/// Largest absolute component of the difference of two tensors.
fn max_difference(a: &Mat3, b: &Mat3) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}
