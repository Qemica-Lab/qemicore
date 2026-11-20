//! Complete-active-space self-consistent field: a full configuration
//! interaction among the active orbitals, with every orbital optimised for it.
//!
//! The wavefunction is a closed core of doubly occupied orbitals times the
//! lowest state of one `(N_α, N_β)` determinant sector in the active
//! orbitals. Its energy depends on the orbitals only through three subspaces
//! — core, active, virtual — and CASSCF is the minimum over the rotations
//! between them. [`run`] optimises for one state of one sector;
//! [`run_state_averaged`] for a weighted average of several (below).
//!
//! "Lowest state of the sector" is meant literally. The sector fixes the
//! spin projection, not the total spin, and the configuration solver returns
//! the lowest eigenvector whatever its multiplicity: with equal α and β
//! counts that is a singlet for most molecules near equilibrium and need not
//! be for a stretched bond or a metal centre. The result reports `⟨S²⟩`, so
//! the caller sees which state the orbitals were optimised for; nothing here
//! selects or holds a multiplicity, and if the lowest state changes
//! character between macro-iterations the optimisation follows the energy.
//!
//! # The iteration
//!
//! Two-step, second order in the orbitals. Each macro-iteration, at the
//! current orbitals:
//!
//! 1. transform the integrals ([`crate::ao2mo::full`], all `nmo⁴` of them);
//! 2. fold the core into the active Hamiltonian and solve it exactly
//!    ([`crate::casci::run`]);
//! 3. contract the one- and two-particle densities of that state, and from
//!    them the generalised Fock matrix `F` and the orbital gradient
//!    `∂E/∂x_ap = 2 (F_pa − F_ap)` over the non-redundant rotations —
//!    core–active, core–virtual, active–virtual;
//! 4. take the minimiser of the quadratic model with the exact orbital
//!    Hessian at fixed densities inside a trust sphere — the Hessian stored
//!    and diagonalised, or applied to vectors in a Krylov subspace
//!    ([`OrbitalHessian`]; the two take the same step to a stated residual);
//! 5. rotate, `C ← C·exp(K)`, with the matrix exponential of the
//!    antisymmetric step so the orbitals stay orthonormal to rounding, and
//!    re-evaluate. A step that raises the energy is discarded and retaken at
//!    a quarter of its length; the sphere grows when the model was good.
//!
//! The derivative formulas are in `orbital.rs` with the test that
//! establishes them. The gradient is exact for the state-specific CASSCF
//! energy — the configuration coefficients are variational, so their response
//! does not enter it — and the tests check it against finite differences of
//! the CASCI energy under orbital rotation.
//!
//! The Hessian is not the whole second derivative: the coupling between
//! orbital rotations and configuration coefficients is left out, so each step
//! is a Newton step for densities that then relax. Convergence is therefore
//! linear, not quadratic, at a rate set by the size of that coupling; the
//! contraction per iteration observed in the tests is recorded on the card.
//! What the omission cannot do is corrupt the answer: every accepted step
//! lowers the energy actually computed, and the stopping test is on the true
//! gradient.
//!
//! That iteration is [`Optimizer::FixedDensity`], the default of
//! [`Settings::optimizer`], and nothing about it has changed. Two others
//! take the same steps on a better model, and are chosen by name:
//! [`Optimizer::QuasiNewton`] adds a secant estimate of the left-out
//! coupling, learnt from the exact gradients of the steps already taken
//! (the `secant` submodule), and [`Optimizer::SecondOrder`] adds the
//! coupling itself, applied to vectors (the `coupled` submodule). Both keep
//! the acceptance test on the computed energy and the stopping test on the
//! true gradient; they change the path and the number of macro-iterations,
//! and so the last digits of a converged energy, not what it converges to.
//!
//! # Convergence, and what it certifies
//!
//! Three conditions hold together at a returned point: the energy changed by
//! no more than [`Settings::energy_tolerance`] in the last step, the norm of
//! the orbital gradient is within [`Settings::gradient_tolerance`], and the
//! orbital Hessian has no eigenvalue below `−`[`NEGATIVE_CURVATURE`]. The
//! third is why a start that is stationary by symmetry — a gradient that
//! vanishes at a saddle point — is not returned as converged: the step is
//! taken along the descending mode instead. The result is a stationary point
//! with no descending *orbital* direction at fixed densities. That is
//! necessary for a minimum and not sufficient: an instability that needs the
//! configuration coefficients to move with the orbitals is not detected, and
//! nothing here searches for a lower solution elsewhere. With
//! [`Optimizer::SecondOrder`] the Hessian tested is the coupled one, so that
//! instability is detected and left, and the returned point is a minimum of
//! the energy with the states re-solved, to the same floor.
//!
//! Failing to converge within the iteration limit is an error carrying the
//! history. An energy from unconverged orbitals is never returned.
//!
//! # Storage, stated plainly
//!
//! Dense throughout: the caller's `nbf⁴` atomic-orbital integrals, two
//! `nmo⁴` molecular-orbital arrays (the current point and the trial one), the
//! determinant-space matrix of [`crate::casci`] and, by default here, a
//! Hessian over every rotation. [`MAX_ORBITALS`], [`MAX_ROTATIONS`] and
//! [`crate::casci::MAX_DETERMINANTS`] bound the three; density fitting, a
//! Hessian applied instead of stored and a direct configuration solver are
//! what lift them. The first is in [`factorized`], which runs this same
//! iteration from three-index factors and holds neither four-index array;
//! the second is [`OrbitalHessian::Applied`], the default of [`factorized`]
//! and a choice here, with memory linear in the rotation count and no
//! rotation ceiling; the third is [`crate::casci::direct`], chosen by
//! [`Settings::ci`]: [`casci::Solver::Auto`] is the dense solver up to its
//! ceiling, so that every result it gave is the same bits, and the direct
//! one above, where the states, their densities and `⟨S²⟩` all come from
//! string tables and the determinant count is bounded by memory alone. The
//! default of this module is [`casci::Solver::Dense`], and every entry
//! point without a solver argument ([`orbital_gradient`],
//! [`workspace_bytes`]) is the dense solver's, ceiling included, as they
//! were before the direct solver existed; a job's default is `Auto`
//! (`method.multireference.ci_solver`). The stored Hessian
//! stays the default of this module because its `nmo⁴` arrays outweigh it,
//! and because this module is the validation reference: its results are
//! the bits they were before the applied form existed.
//!
//! # Integral symmetry
//!
//! The configuration solver requires the eight permutation images of an
//! integral to agree to [`symmetry::TOLERANCE`]; the transformation leaves
//! them equal only to its rounding, which in a basis with diffuse functions
//! is larger ([`crate::ao2mo::symmetry`] derives the bound). At each
//! evaluation the active block is measured. If the solver would take it,
//! nothing is touched and every number is what it was before this check
//! existed. If it would not, all `nmo⁴` integrals are replaced by the mean of
//! their images — provided the atomic-orbital integrals are symmetric and
//! every difference is within the rounding bound — and the gradient, the
//! Hessian and the solver all use that one array; otherwise the solver
//! refuses, as it always has. The all-orbital integrals of the result are
//! settled the same way once more at the end, so that
//! [`CasscfResult::orbital_hamiltonian`] is an array the perturbation
//! theories accept; [`CasscfResult::integral_symmetry`] records what was
//! found and done.
//!
//! # State averaging
//!
//! [`run_state_averaged`] minimises `E_SA = Σ_I w_I E_I` over the same
//! rotations, `E_I` the `I`-th lowest state of the sector whose total spin is
//! the one the sector is high-spin for ([`casci::lowest_of_spin`]: a singlet
//! sector averages singlets, not the `M_S = 0` triplets between them), and
//! `w_I` the weights of a [`StateAverage`], positive and normalised. The
//! energy is linear in the densities, so the gradient and the orbital Hessian
//! at fixed densities are the state-specific formulas evaluated with the
//! weighted one- and two-particle densities; the iteration, its acceptance
//! test, its convergence test and its error term are unchanged, and apply to
//! `E_SA`. The coupling left out of the Hessian is now the response of every
//! state's coefficients, which is what keeps convergence linear.
//!
//! That coupling also hides descents. Re-solving the states lowers the
//! energy along a rotation, so the model Hessian bounds the relaxed one from
//! above, and for an average — whose states couple to the ones just outside
//! it, close in energy — a point the model calls a minimum was measured to be
//! a saddle of the relaxed energy (water 6-31G, three singlets: model
//! curvature +0.016, relaxed −0.020). [`run_state_averaged`] therefore
//! checks every point the model accepts: the lowest eigenpair of the relaxed
//! Hessian by a Davidson iteration on central differences of the exact
//! gradient (the `relaxed` submodule), and, below
//! `−`[`RELAXED_NEGATIVE_CURVATURE`], a step down that mode before the
//! iteration resumes. [`CasscfResult::relaxed`] records the final curvature,
//! the saddles left and the evaluations spent. [`run`] does not make the
//! check; for one state the omission stands as described below.
//!
//! The result's energies, densities and natural orbitals are the averaged
//! ones; its wavefunction, leading determinants and `⟨S²⟩` are the lowest
//! state's, and [`CasscfResult::state_average`] lists every state with its
//! weight, energy, `⟨S²⟩` and vector in the common orbitals. A state average
//! that would cut a degenerate level is refused at the evaluation where it
//! happens, not resolved by the eigensolver's choice. With one weight it is
//! the lowest state *of that spin*, which [`run`] (the lowest state of the
//! sector, whatever its spin) need not be.
//!
//! # A selected active space
//!
//! [`run_selected`] optimises the orbitals for the variational state of a
//! selected configuration interaction ([`crate::sci`]) instead of the
//! complete sector's: the determinant space is re-selected only between
//! optimisations and held fixed inside one, the rotations among the active
//! orbitals become parameters, and the second-order correction is reported
//! on the converged orbitals without entering the function minimised. It
//! is a separate entry point with its own result type
//! ([`SelectedCasscf`], whose wavefunction is a [`SparseWavefunction`]);
//! nothing of [`run`] reads it, and the `selected` submodule documents it.
//!
//! Siegbahn, Almlöf, Heiberg and Roos, J. Chem. Phys. 74, 2384 (1981) is the
//! second-order CASSCF formulation this follows in outline; no external code
//! or table is incorporated.

use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;

use crate::active::{ActiveHamiltonian, ActiveSpace};
use crate::ao2mo;
use crate::ao2mo::symmetry::{self, IntegralSymmetry, Symmetry};
use crate::casci::{self, OneParticleDensity, Sector};

mod coupled;
pub mod factorized;
mod krylov;
mod orbital;
mod rdm;
mod relaxed;
mod secant;
mod selected;

pub use rdm::{two_particle_density, two_particle_density_with};
pub use relaxed::RELAXED_NEGATIVE_CURVATURE;
pub use selected::{
    PerturbativeCorrection, SelectedCasscf, Selection, SelectionCycle, SparseWavefunction,
    run_selected, selected_orbital_gradient, selected_workspace_bytes,
};

use coupled::Coupling;
use krylov::Krylov;
use orbital::{Curvature, Layout};
use rdm::Occupied;
use secant::Secant;

/// Largest number of molecular orbitals the dense form accepts.
///
/// A ceiling on the algorithm, not the machine: at 128 orbitals one `nmo⁴`
/// array is 2.1 GiB and two are held. Memory admission will usually refuse
/// first; this names the limit so it is not discovered as an allocation.
pub const MAX_ORBITALS: usize = 128;

/// Largest number of orbital rotations the stored Hessian accepts.
///
/// The Hessian is a dense square matrix over the rotations, diagonalised
/// once per macro-iteration by a Jacobi eigensolver whose cost is cubic in
/// this number. [`OrbitalHessian::Applied`] has no rotation ceiling of its
/// own: its memory is linear in the count and the workspace bounds it.
pub const MAX_ROTATIONS: usize = 2048;

/// Largest deviation of `CᵀSC` from the identity that still counts as an
/// orthonormal orbital set, for the supplied orbitals and after every step.
pub const ORTHONORMALITY_TOLERANCE: f64 = 1e-8;

/// An orbital-Hessian eigenvalue below the negative of this, in Hartree, is a
/// descending direction: such a point is not accepted as converged.
pub const NEGATIVE_CURVATURE: f64 = 1e-6;

/// Largest disagreement, relative to `max(1, |E|)`, tolerated between the
/// energy recomputed from the densities and the eigenvalue the configuration
/// solver returned. They are the same number by two routes; a larger gap
/// means the densities do not belong to the Hamiltonian and is an error.
pub const DENSITY_ENERGY_TOLERANCE: f64 = 1e-9;

/// An energy rise up to this, relative to `max(1, |E|)`, is taken as rounding
/// in the eigensolver and not as a failed step.
const ACCEPTANCE_NOISE: f64 = 1e-11;

/// Trust radius below which a step that still raises the energy means the
/// gradient and the energy disagree, and the iteration stops with an error.
const MINIMUM_RADIUS: f64 = 1e-7;

/// A step shorter than this fraction of the trust radius is inside the
/// sphere: the quasi-Newton optimiser learns from those steps only, and only
/// where the model it left had no descending mode.
const SECANT_INTERIOR: f64 = 0.99;

/// How many determinants of largest weight the result lists.
pub const LEADING_DETERMINANTS: usize = 10;

/// The Hamiltonian, the starting orbitals and the electron count.
///
/// Everything is in the atomic-orbital basis except the orbitals themselves.
/// The one-electron matrix is whatever the caller's reference was converged
/// with — kinetic plus nuclear attraction, with any field, effective core
/// potential or scalar-relativistic correction already in it.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// One-electron Hamiltonian, `nbf × nbf`, symmetric.
    pub core_hamiltonian: &'a Matrix<f64>,
    /// Overlap matrix, `nbf × nbf`, symmetric.
    pub overlap: &'a Matrix<f64>,
    /// Two-electron integrals `(μν|λσ)`, chemists' notation, flat `nbf⁴`,
    /// indexed `((μ·n + ν)·n + λ)·n + σ`.
    pub eri: &'a [f64],
    /// Starting orbitals, `nbf × nmo`, in columns: canonical Hartree–Fock
    /// ones, or any set orthonormal in `overlap`.
    pub coefficients: &'a Matrix<f64>,
    /// Electrons in the molecule. Must equal twice the core orbitals plus the
    /// active electrons; stated so a partition that silently drops or adds
    /// electrons is refused.
    pub electrons: usize,
    /// Nuclear repulsion, or whatever constant completes the total energy.
    /// Added once to the electronic energy and otherwise unused.
    pub nuclear_repulsion: f64,
}

/// Settings for a CASSCF calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// How many of the core orbitals, lowest column first, are kept exactly
    /// as supplied: doubly occupied, in the mean field, never rotated.
    pub frozen_core: usize,
    /// Largest change of the energy in the last step at convergence, in
    /// Hartree.
    pub energy_tolerance: f64,
    /// Largest Euclidean norm of the orbital gradient at convergence, in
    /// Hartree per radian.
    pub gradient_tolerance: f64,
    /// Macro-iterations — evaluations at accepted orbitals — allowed before
    /// the calculation is declared unconverged.
    pub max_iterations: u32,
    /// Radius of the first trust sphere, as the Euclidean norm of the
    /// rotation angles in radians.
    pub trust_radius: f64,
    /// Largest radius the sphere may grow to.
    pub max_trust_radius: f64,
    /// Whether the orbital Hessian is stored and diagonalised or applied to
    /// vectors; see [`OrbitalHessian`].
    pub hessian: OrbitalHessian,
    /// The configuration solver. [`casci::Solver::Dense`] by default, with
    /// its ceiling of [`casci::MAX_DETERMINANTS`]; [`casci::Solver::Auto`]
    /// is the dense one up to that ceiling and the direct one above, and
    /// [`casci::Solver::Direct`] the direct one whatever the size.
    pub ci: casci::Solver,
    /// How the orbital step is chosen; see [`Optimizer`]. The default is the
    /// iteration this module always ran, to the bit.
    pub optimizer: Optimizer,
}

/// How a macro-iteration chooses its orbital step.
///
/// All three evaluate the same energy and the same exact gradient at every
/// point, accept a step only if the energy actually computed does not rise,
/// and stop on the same tolerances, so they converge to a stationary point
/// of the same function and agree there to the convergence thresholds. They
/// differ in the quadratic model the trust-region step is taken on, and so
/// in the path and in the number of macro-iterations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Optimizer {
    /// The orbital Hessian at fixed densities ([module docs](self)): linear
    /// convergence, at the rate the left-out orbital–configuration coupling
    /// sets. What this module always did; its results are the same bits.
    #[default]
    FixedDensity,
    /// The fixed-density Hessian plus a secant estimate of the coupling,
    /// built from the exact gradients of the accepted steps (the `secant`
    /// submodule documents it): no new derivative is computed, one extra
    /// Hessian-vector product per accepted step. A step it proposes that
    /// raises the energy discards the estimate and is retaken on the
    /// fixed-density model. The convergence test — the gradient, the energy
    /// change and the lowest curvature — is the fixed-density Hessian's, as
    /// for [`Optimizer::FixedDensity`]; between stationary candidates
    /// [`Iteration::lowest_curvature`] is the corrected model's.
    QuasiNewton,
    /// The exact Hessian of the energy with the states re-solved: the
    /// fixed-density Hessian plus the orbital–configuration coupling applied
    /// to vectors (the `coupled` submodule), each product solving one
    /// first-order response equation per state by conjugate gradients on
    /// products of the active Hamiltonian with vectors. Second-order
    /// convergence. The Hessian is applied, never stored
    /// ([`OrbitalHessian::Stored`] is refused with it), and the lowest
    /// curvature tested and reported is that of the relaxed energy, so a
    /// point the fixed-density model calls a minimum and the relaxed energy
    /// does not is left, for one state as for an average.
    SecondOrder,
}

impl Optimizer {
    /// The optimiser a name spells, case-insensitively: `"default"`,
    /// `"quasi-newton"` or `"second-order"`.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        [Self::FixedDensity, Self::QuasiNewton, Self::SecondOrder]
            .into_iter()
            .find(|optimizer| optimizer.name().eq_ignore_ascii_case(name))
    }

    /// The spelling [`Optimizer::parse`] reads.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::FixedDensity => "default",
            Self::QuasiNewton => "quasi-newton",
            Self::SecondOrder => "second-order",
        }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            frozen_core: 0, // every core orbital is optimised
            energy_tolerance: 1e-9,
            gradient_tolerance: 1e-6,
            max_iterations: 60,
            trust_radius: 0.3,
            max_trust_radius: 1.0,
            hessian: OrbitalHessian::Automatic, // stored in run, applied in factorized::run
            ci: casci::Solver::Dense,           // the reference solver, with its ceiling
            optimizer: Optimizer::FixedDensity, // the iteration this module always ran
        }
    }
}

/// The states a [`run_state_averaged`] optimises for, and their weights.
///
/// State `I` is the `I`-th lowest state of the sector with the spin the
/// sector is high-spin for. The weights are relative: they are stored
/// divided by their sum, so `[1, 1]` and `[0.5, 0.5]` are one average.
#[derive(Debug, Clone, PartialEq)]
pub struct StateAverage {
    weights: Vec<f64>,
}

/// Largest number of states a [`StateAverage`] holds.
pub const MAX_STATES: usize = 64;

impl StateAverage {
    /// An average over as many states as `weights` has entries, with those
    /// relative weights.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for no weights, more than [`MAX_STATES`], or
    /// a weight that is not positive and finite.
    pub fn new(weights: &[f64]) -> Result<Self> {
        let field = "corr.casscf.weights";
        if weights.is_empty() || weights.len() > MAX_STATES {
            return Err(invalid(
                field,
                format!(
                    "a state average holds between 1 and {MAX_STATES} states; got {}",
                    weights.len()
                ),
            ));
        }
        if let Some(bad) = weights.iter().find(|w| !(w.is_finite() && **w > 0.0)) {
            return Err(invalid(
                field,
                format!("every weight must be positive and finite; got {bad:e}"),
            ));
        }
        let sum: f64 = weights.iter().sum();
        if !(sum.is_finite() && sum > 0.0) {
            return Err(invalid(
                field,
                "the weights do not have a finite sum".into(),
            ));
        }
        Ok(Self {
            weights: weights.iter().map(|w| w / sum).collect(),
        })
    }

    /// Equal weights over the `states` lowest states.
    ///
    /// # Errors
    /// As [`StateAverage::new`].
    pub fn equal(states: usize) -> Result<Self> {
        Self::new(&vec![1.0; states])
    }

    /// The normalised weights, lowest state first.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The number of states.
    #[must_use]
    pub fn states(&self) -> usize {
        self.weights.len()
    }
}

/// One state of a state-averaged result, in the optimised orbitals.
#[derive(Debug, Clone)]
pub struct AveragedState {
    /// Its normalised weight.
    pub weight: f64,
    /// Its total energy, nuclear repulsion included.
    pub energy_total: f64,
    /// Its eigenvalue of the active Hamiltonian, core mean field included.
    pub energy_active: f64,
    /// `⟨S²⟩` of its vector.
    pub spin_squared: f64,
    /// Its vector over the sector's determinants.
    pub wavefunction: casci::Reference,
    /// Its determinants of largest weight, largest first.
    pub leading_determinants: Vec<LeadingDeterminant>,
}

/// How the orbital Hessian at fixed densities enters the trust-region step.
///
/// Both forms solve the same subproblem by the same rules and converge to
/// the same orbitals; they differ in what they hold. The stored form builds
/// the `r × r` Hessian over the `r` rotations with its `o²n²` intermediate
/// and diagonalises it, `O(r²)` memory and `O(r³)` time per
/// macro-iteration, and is refused above [`MAX_ROTATIONS`]. The applied
/// form never forms either: it solves the step over a Krylov subspace from
/// Hessian-vector products (the `krylov` submodule documents the solver and
/// its tolerances), with memory linear in `r`. With it the lowest
/// curvature reported is the lowest Ritz value of that subspace, converged
/// to a residual of `1e-8 · max(1, max |diag H|)`, and each
/// [`Iteration`] counts the products made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OrbitalHessian {
    /// The entry point's own default: [`OrbitalHessian::Stored`] in
    /// [`run`], whose two `nmo⁴` integral arrays outweigh the Hessian and
    /// which is the validation reference, and [`OrbitalHessian::Applied`]
    /// in [`factorized::run`], where the stored Hessian is what binds.
    #[default]
    Automatic,
    /// Built over every rotation and diagonalised once per
    /// macro-iteration.
    Stored,
    /// Applied to vectors; never formed.
    Applied,
}

impl OrbitalHessian {
    /// Whether this setting stores the Hessian, given the entry point's
    /// default.
    fn stores(self, by_default: bool) -> bool {
        match self {
            Self::Automatic => by_default,
            Self::Stored => true,
            Self::Applied => false,
        }
    }
}

/// One macro-iteration: the state of the calculation at accepted orbitals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Iteration {
    /// `1` for the supplied orbitals, then one per accepted step.
    pub iteration: u32,
    /// Total energy at these orbitals, nuclear repulsion included.
    pub energy: f64,
    /// Change from the previous iteration's energy; zero for the first.
    pub energy_change: f64,
    /// Euclidean norm of the orbital gradient.
    pub gradient_norm: f64,
    /// Smallest eigenvalue of the orbital Hessian, or `None` when there is
    /// no rotation to optimise.
    pub lowest_curvature: Option<f64>,
    /// Norm of the accepted step that led here; zero for the first.
    pub step_norm: f64,
    /// Steps tried and discarded on the way here because they raised the
    /// energy.
    pub rejected_steps: u32,
    /// Products of the orbital Hessian with a vector since the previous
    /// record: those that solved the trust-region steps leading here,
    /// accepted or rejected, and those that found the lowest curvature
    /// here. Zero when the Hessian is stored, except that
    /// [`Optimizer::QuasiNewton`] makes one per accepted step in either
    /// form, to measure what the model missed along it.
    pub hessian_products: u32,
    /// Products of an active Hamiltonian with a configuration vector made
    /// by [`Optimizer::SecondOrder`] since the previous record, for the
    /// response equations of the coupled Hessian. Zero for the other
    /// optimisers, whose only configuration work is the solve at each
    /// evaluation.
    pub ci_products: u32,
}

/// A determinant of the active space and its weight in the wavefunction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeadingDeterminant {
    /// Occupation bits in the convention of [`crate::casci`]: bit `2t` is
    /// active orbital `t` with α spin, bit `2t + 1` with β spin.
    pub determinant: u64,
    /// Its amplitude in the normalised wavefunction.
    pub coefficient: f64,
}

/// What a CASSCF calculation produced.
#[derive(Debug, Clone)]
pub struct CasscfResult {
    /// Total energy: electronic plus the caller's nuclear repulsion.
    pub energy_total: f64,
    /// Electronic energy, core and active together.
    pub energy_electronic: f64,
    /// Energy of the closed core alone, [`ActiveHamiltonian::core_energy`].
    pub energy_core: f64,
    /// Eigenvalue of the active Hamiltonian, the core's mean field included
    /// in its one-body term.
    pub energy_active: f64,
    /// The nuclear repulsion as supplied.
    pub energy_nuclear: f64,
    /// Optimised orbitals, `nbf × nmo`. Each column keeps the role its
    /// position had in the input: `space` names the same columns.
    pub coefficients: Matrix<f64>,
    /// The partition, as supplied.
    pub space: ActiveSpace,
    /// The active sector, as supplied.
    pub sector: Sector,
    /// Core orbitals that were not rotated.
    pub frozen_core: usize,
    /// The active Hamiltonian in the optimised orbitals, core folded in:
    /// what a state preparation or a resource estimate consumes.
    pub active_hamiltonian: ActiveHamiltonian,
    /// One- and two-electron integrals over *all* optimised orbitals, in the
    /// column order of `coefficients`, with a zero constant: what
    /// [`crate::dyall::run`] and the perturbation theories built on it take,
    /// together with `space`.
    pub orbital_hamiltonian: ActiveHamiltonian,
    /// The active wavefunction: every determinant of the sector and its
    /// amplitude, in the optimised active orbitals.
    pub wavefunction: casci::Reference,
    /// The determinants of largest weight, largest first.
    pub leading_determinants: Vec<LeadingDeterminant>,
    /// `⟨S²⟩` of the active wavefunction. The sector fixes the spin
    /// projection only; this says which multiplicity its lowest state — the
    /// one the orbitals were optimised for — turned out to have.
    pub spin_squared: f64,
    /// Active one-particle density by spin.
    pub density: OneParticleDensity,
    /// Spin-summed active two-particle density, flat `m⁴`, in the convention
    /// of [`two_particle_density`].
    pub two_particle_density: Vec<f64>,
    /// Natural orbitals of the active space, `nbf × m`, by descending
    /// occupation. They span the active orbitals of `coefficients` and are
    /// not the basis the wavefunction and the densities are expressed in.
    pub natural_orbitals: Matrix<f64>,
    /// Their occupations, between 0 and 2, descending.
    pub natural_occupations: Vec<f64>,
    /// Norm of the orbital gradient at the returned orbitals.
    pub gradient_norm: f64,
    /// Smallest eigenvalue of the orbital Hessian there, or `None` when no
    /// rotation exists.
    pub lowest_curvature: Option<f64>,
    /// Non-redundant orbital rotations optimised.
    pub rotations: usize,
    /// Largest deviation of `CᵀSC` from the identity over the whole run.
    pub orthonormality_error: f64,
    /// Macro-iterations performed.
    pub iterations: u32,
    /// Every macro-iteration, in order.
    pub history: Vec<Iteration>,
    /// Permutational symmetry of the integrals of `orbital_hamiltonian` as
    /// the transformation to the returned orbitals left them, and whether
    /// either array was replaced by the mean of its images
    /// ([`crate::ao2mo::symmetry`]). The defects are relative to each
    /// array's largest element, over all orbitals.
    pub integral_symmetry: IntegralSymmetry,
    /// Whether the configuration solver itself was given symmetrised
    /// integrals at the returned orbitals. `false` with
    /// `integral_symmetry.two_body.symmetrised` set means only the returned
    /// all-orbital array needed it: the energies, densities and orbitals
    /// are then the bits a run without the check produces.
    pub solver_integrals_symmetrised: bool,
    /// The states of a [`run_state_averaged`], lowest first; `None` for
    /// [`run`]. When present the energies, densities and natural orbitals
    /// above are the weighted averages, and the wavefunction, leading
    /// determinants and `⟨S²⟩` the lowest state's.
    pub state_average: Option<Vec<AveragedState>>,
    /// The relaxed-curvature check of a [`run_state_averaged`] (module
    /// docs): the lowest curvature of the energy with the states re-solved,
    /// and the saddles left on the way; `None` for [`run`], which does not
    /// make it.
    pub relaxed: Option<RelaxedCheck>,
    /// Error budget contribution.
    pub budget: Budget,
}

/// The orbital gradient of the CASCI energy at given orbitals.
#[derive(Debug, Clone)]
pub struct OrbitalGradient {
    /// Total energy at these orbitals, nuclear repulsion included.
    pub energy: f64,
    /// The rotations `(a, p)` as columns of the supplied coefficient matrix:
    /// rotating by `x` replaces column `p` by `cos x·p + sin x·a` and column
    /// `a` by `cos x·a − sin x·p`.
    pub rotations: Vec<(usize, usize)>,
    /// `∂E/∂x` for each rotation, in Hartree per radian.
    pub values: Vec<f64>,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "casscf".into(),
        message,
    }
}

fn check_settings(settings: Settings) -> Result<()> {
    for (field, value) in [
        ("corr.casscf.energy_tolerance", settings.energy_tolerance),
        (
            "corr.casscf.gradient_tolerance",
            settings.gradient_tolerance,
        ),
        ("corr.casscf.trust_radius", settings.trust_radius),
        ("corr.casscf.max_trust_radius", settings.max_trust_radius),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(invalid(
                field,
                format!("must be a positive finite number; got {value:e}"),
            ));
        }
    }
    if settings.trust_radius > settings.max_trust_radius {
        return Err(invalid(
            "corr.casscf.trust_radius",
            format!(
                "the first radius {} exceeds the largest allowed, {}",
                settings.trust_radius, settings.max_trust_radius
            ),
        ));
    }
    if settings.max_iterations == 0 {
        return Err(invalid(
            "corr.casscf.max_iterations",
            "at least one macro-iteration is needed".into(),
        ));
    }
    Ok(())
}

/// The problem with its shapes checked: the layout and the column order that
/// brings the orbitals into it.
struct Problem {
    layout: Layout,
    /// `order[k]` is the input column that sits at internal position `k`.
    order: Vec<usize>,
    rotations: Vec<(usize, usize)>,
    /// The configuration solver every evaluation uses.
    ci: casci::Solver,
    /// The active sector.
    sector: Sector,
}

fn binomial(n: usize, k: usize) -> u128 {
    let k = k.min(n - k);
    (1..=k).fold(1_u128, |count, i| count * (n - k + i) as u128 / i as u128)
}

/// The arrays of a reference agree in shape, are finite and symmetric, and
/// fit the dense form. Returns the orbital count.
fn check_reference(reference: &Reference<'_>) -> Result<usize> {
    let nbf = reference.coefficients.rows();
    let nmo = reference.coefficients.cols();
    let square = |m: &Matrix<f64>| m.rows() == nbf && m.cols() == nbf;
    if nbf == 0 || nmo == 0 || nmo > nbf {
        return Err(invalid(
            "corr.casscf.coefficients",
            format!("{nmo} orbitals over {nbf} basis functions is not an orbital set"),
        ));
    }
    if !square(reference.core_hamiltonian) || !square(reference.overlap) {
        return Err(invalid(
            "corr.casscf",
            format!("the one-electron matrices are not {nbf}x{nbf}"),
        ));
    }
    if nbf
        .checked_pow(4)
        .is_none_or(|len| len != reference.eri.len())
    {
        return Err(invalid(
            "corr.casscf.eri",
            format!(
                "the integral array holds {} elements, not nbf^4",
                reference.eri.len()
            ),
        ));
    }
    if nmo > MAX_ORBITALS {
        return Err(QError::Unsupported {
            what: format!(
                "CASSCF over {nmo} orbitals; the dense form accepts at most {MAX_ORBITALS}"
            ),
            hint: Some("a density-fitted implementation is needed above this".into()),
        });
    }
    if !(reference.core_hamiltonian.all_finite()
        && reference.overlap.all_finite()
        && reference.coefficients.all_finite()
        && reference.eri.iter().all(|value| value.is_finite())
        && reference.nuclear_repulsion.is_finite())
    {
        return Err(invalid(
            "corr.casscf",
            "a matrix, an integral or the nuclear repulsion is not finite".into(),
        ));
    }
    let symmetric = |m: &Matrix<f64>| m.is_symmetric(1e-10 * m.max_abs().max(1.0));
    if !symmetric(reference.core_hamiltonian) || !symmetric(reference.overlap) {
        return Err(invalid(
            "corr.casscf",
            "the core Hamiltonian or the overlap is not symmetric".into(),
        ));
    }
    Ok(nmo)
}

/// Refuse an active space the configuration solver `ci` cannot hold: the
/// dense one above its determinant ceiling, the direct one above its
/// addressing.
fn check_solver_ceiling(m: usize, sector: Sector, ci: casci::Solver) -> Result<()> {
    let determinants = if m > 32 {
        u128::MAX
    } else {
        binomial(m, sector.alpha) * binomial(m, sector.beta)
    };
    if m > 32 || (ci == casci::Solver::Dense && determinants > casci::MAX_DETERMINANTS as u128) {
        return Err(QError::Unsupported {
            what: format!(
                "an active space of ({}, {}) electrons in {m} orbitals; the configuration \
                 solver is dense and accepts at most {} determinants",
                sector.alpha,
                sector.beta,
                casci::MAX_DETERMINANTS
            ),
            hint: Some(
                if m > 32 {
                    "a smaller active space, or selected CI in fixed orbitals"
                } else {
                    "the direct configuration solver (Settings::ci), a smaller active space, \
                     or selected CI in fixed orbitals"
                }
                .into(),
            ),
        });
    }
    if determinants > casci::direct::MAX_DETERMINANTS as u128 {
        return Err(QError::Unsupported {
            what: format!(
                "an active space of ({}, {}) electrons in {m} orbitals: {determinants} \
                 determinants; the direct configuration solver addresses at most {}",
                sector.alpha,
                sector.beta,
                casci::direct::MAX_DETERMINANTS
            ),
            hint: Some("a smaller active space, or selected CI in fixed orbitals".into()),
        });
    }
    Ok(())
}

fn check_problem(
    reference: &Reference<'_>,
    space: &ActiveSpace,
    sector: Sector,
    frozen: usize,
    ci: casci::Solver,
) -> Result<Problem> {
    let nmo = check_reference(reference)?;
    check_partition(nmo, reference.electrons, space, sector, frozen, ci)
}

/// The partition, the sector and the frozen count against `nmo` orbitals
/// holding `electrons` electrons: everything about a problem that does not
/// depend on how its integrals are held.
fn check_partition(
    nmo: usize,
    electrons: usize,
    space: &ActiveSpace,
    sector: Sector,
    frozen: usize,
    ci: casci::Solver,
) -> Result<Problem> {
    let problem = partition(nmo, electrons, space, sector, frozen, ci)?;
    check_solver_ceiling(problem.layout.active, sector, ci)?;
    Ok(problem)
}

/// [`check_partition`] without the configuration solver's ceiling: the
/// checks of the partition itself, for a solver that has its own.
fn partition(
    nmo: usize,
    electrons: usize,
    space: &ActiveSpace,
    sector: Sector,
    frozen: usize,
    ci: casci::Solver,
) -> Result<Problem> {
    let field = "task.active_space";
    let ascending = |list: &[usize]| list.windows(2).all(|pair| pair[0] < pair[1]);
    if !ascending(&space.core) || !ascending(&space.active) {
        return Err(invalid(
            field,
            "core and active orbitals must each be listed once, ascending".into(),
        ));
    }
    let mut role = vec![0_u8; nmo];
    for &k in space.core.iter().chain(&space.active) {
        if k >= nmo {
            return Err(invalid(
                field,
                format!("the space names orbital {k}; there are {nmo}"),
            ));
        }
        role[k] += 1;
    }
    if role.iter().any(|&count| count > 1) {
        return Err(invalid(field, "an orbital is both core and active".into()));
    }
    let m = space.active.len();
    if m == 0 {
        return Err(invalid(field, "the active space has no orbitals".into()));
    }
    if sector.alpha > m || sector.beta > m {
        return Err(invalid(
            field,
            format!(
                "({}, {}) electrons do not fit {m} active orbitals",
                sector.alpha, sector.beta
            ),
        ));
    }
    if sector.alpha + sector.beta != space.electrons {
        return Err(invalid(
            field,
            format!(
                "the sector holds {} electrons and the space declares {}",
                sector.alpha + sector.beta,
                space.electrons
            ),
        ));
    }
    let held = 2 * space.core.len() + space.electrons;
    if held != electrons {
        return Err(invalid(
            field,
            format!(
                "{} core orbitals and {} active electrons hold {held} electrons; the molecule \
                 has {}",
                space.core.len(),
                space.electrons,
                electrons
            ),
        ));
    }
    if frozen > space.core.len() {
        return Err(invalid(
            "corr.casscf.frozen_core",
            format!(
                "{frozen} frozen orbitals requested of {} core orbitals",
                space.core.len()
            ),
        ));
    }
    let layout = Layout {
        frozen,
        core: space.core.len(),
        active: m,
        orbitals: nmo,
    };
    let rotations = layout.rotations();
    let mut order: Vec<usize> = space.core.iter().chain(&space.active).copied().collect();
    order.extend((0..nmo).filter(|&k| role[k] == 0));
    Ok(Problem {
        layout,
        order,
        rotations,
        ci,
        sector,
    })
}

/// Refuse more rotations than the stored Hessian accepts.
fn check_stored_rotations(rotations: usize) -> Result<()> {
    if rotations > MAX_ROTATIONS {
        return Err(QError::Unsupported {
            what: format!(
                "CASSCF with {rotations} orbital rotations; the stored Hessian accepts at most \
                 {MAX_ROTATIONS}"
            ),
            hint: Some(
                "freeze core orbitals, use a smaller basis, or apply the Hessian instead of \
                 storing it (OrbitalHessian::Applied)"
                    .into(),
            ),
        });
    }
    Ok(())
}

/// The form of the Hessian a workspace is counted for.
#[derive(Debug, Clone, Copy)]
enum Form {
    Stored,
    /// Applied, with the products spread over this many threads.
    Applied(usize),
}

/// Doubles the Hessian holds in `form` for `n` orbitals, `o` occupied and
/// `r` rotations.
fn hessian_doubles(form: Form, n: u128, o: u128, r: u128) -> Option<u128> {
    match form {
        Form::Stored => krylov::stored_doubles(n, o, r),
        Form::Applied(threads) => krylov::applied_doubles(n, o, r, threads as u128),
    }
}

/// Bytes of the arrays this module holds at its peak, without the nested
/// configuration solver and without the integral transformation's own
/// intermediates.
fn retained_bytes(nbf: usize, layout: Layout, rotations: usize, form: Form) -> Option<u64> {
    let (n, o, m, r) = (
        layout.orbitals as u128,
        layout.occupied() as u128,
        layout.active as u128,
        rotations as u128,
    );
    let nbf = nbf as u128;
    let n4 = n.checked_pow(4)?;
    let o4 = o.checked_pow(4)?;
    let doubles = n4
        .checked_mul(2)?
        .checked_add(o4.checked_mul(2)?)?
        .checked_add(hessian_doubles(form, n, o, r)?)?
        .checked_add(m.checked_pow(4)?.checked_mul(4)?)?
        .checked_add(nbf.checked_mul(n)?.checked_mul(4)?)?;
    let bytes = doubles.checked_mul(8)?.checked_add((1 << 20) - 1)?;
    u64::try_from((bytes >> 20) << 20).ok()
}

/// Peak storage a CASSCF calculation with the stored Hessian — the default
/// of [`run`] — is admitted for, in bytes.
///
/// In doubles, for `n` orbitals of which `o` are occupied (core plus active),
/// `m` active, `r` rotations and `nbf` basis functions: two `n⁴` integral
/// arrays (the current point and the trial one; the returned
/// all-orbital Hamiltonian replaces the second), two `o⁴` densities, the
/// Hessian intermediate `o²n²`, four `r²` for the Hessian, its eigenvectors
/// and the eigensolver, four `m⁴` and four `nbf·n`; then the transformation's
/// intermediates `n·nbf³ + n²·nbf²` and the larger of the configuration
/// solver's and the density contraction's own workspaces. Rounded up to a
/// mebibyte. The caller's `nbf⁴` integrals are additional.
///
/// With [`OrbitalHessian::Applied`] the run is admitted for the same figure
/// with `o²n² + 4·r²` replaced by the applied form's, which is linear in `r`
/// (the `krylov` submodule states it).
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an impossible sector or an overflowing
/// count, and propagates the determinant ceiling of [`casci::dimension`].
pub fn workspace_bytes(
    basis_functions: usize,
    orbitals: usize,
    core: usize,
    active: usize,
    frozen_core: usize,
    sector: Sector,
) -> Result<u64> {
    let layout = Layout {
        frozen: frozen_core,
        core,
        active,
        orbitals,
    };
    workspace(
        basis_functions,
        layout,
        sector,
        Form::Stored,
        1,
        casci::Solver::Dense,
    )
}

/// [`workspace_bytes`] for a [`run_state_averaged`] over `states` states:
/// beside the single-state figure, each state's vector, its densities and
/// their weighted sums.
///
/// # Errors
/// As [`workspace_bytes`].
pub fn state_averaged_workspace_bytes(
    basis_functions: usize,
    orbitals: usize,
    core: usize,
    active: usize,
    frozen_core: usize,
    sector: Sector,
    states: usize,
) -> Result<u64> {
    let layout = Layout {
        frozen: frozen_core,
        core,
        active,
        orbitals,
    };
    workspace(
        basis_functions,
        layout,
        sector,
        Form::Stored,
        states,
        casci::Solver::Dense,
    )
}

/// [`state_averaged_workspace_bytes`] for the configuration solver `ci`
/// names: with the direct solver the determinant matrix's term is replaced
/// by [`casci::direct::workspace_bytes`] and
/// [`casci::direct::density_workspace_bytes`], and no determinant ceiling
/// applies below the direct solver's addressing.
///
/// # Errors
/// As [`workspace_bytes`]; with [`casci::Solver::Dense`] the determinant
/// ceiling of [`casci::dimension`].
#[allow(
    clippy::too_many_arguments,
    reason = "the counts of one calculation, each a plain number"
)]
pub fn workspace_bytes_with(
    basis_functions: usize,
    orbitals: usize,
    core: usize,
    active: usize,
    frozen_core: usize,
    sector: Sector,
    states: usize,
    ci: casci::Solver,
) -> Result<u64> {
    let layout = Layout {
        frozen: frozen_core,
        core,
        active,
        orbitals,
    };
    workspace(basis_functions, layout, sector, Form::Stored, states, ci)
}

/// Bytes a calculation with `optimizer` is admitted for beside
/// [`workspace_bytes_with`] (or the factorised module's figure): zero for
/// [`Optimizer::FixedDensity`]; for [`Optimizer::QuasiNewton`] the secant
/// history, `3·8 + 3` vectors over the rotations, and one Hessian-vector
/// product's scratch, `n² + 4·n·o + 2·o⁴ + 2·t·o³` doubles on `t` threads
/// (the current pool's); for [`Optimizer::SecondOrder`] eleven vectors over
/// the determinants, six `m⁴ + m²`, three `o⁴` and `n²` doubles, and the
/// larger of [`casci::direct::workspace_bytes`] for one root — the product
/// of the Hamiltonian with a vector, which serves both configuration
/// solvers — and the density contraction's workspace.
///
/// # Errors
/// As [`workspace_bytes`].
pub fn optimizer_workspace_bytes(
    orbitals: usize,
    core: usize,
    active: usize,
    frozen_core: usize,
    sector: Sector,
    optimizer: Optimizer,
    ci: casci::Solver,
) -> Result<u64> {
    if core + active > orbitals || frozen_core > core {
        return Err(invalid(
            "corr.casscf",
            "the partition does not fit the orbital count".into(),
        ));
    }
    let layout = Layout {
        frozen: frozen_core,
        core,
        active,
        orbitals,
    };
    let rotations = (core - frozen_core) * (orbitals - core) + active * (orbitals - core - active);
    let [own, nested] = optimizer_bytes(optimizer, layout, rotations, sector, ci)?;
    own.checked_add(nested)
        .ok_or_else(|| invalid("corr.casscf", "workspace byte count overflow".into()))
}

/// Bytes the states of an average hold beside one state's: every vector
/// twice (the eigensolver's and the record's), and each state's one- and
/// two-particle densities with their sums.
fn states_bytes(active: usize, sector: Sector, states: usize, ci: casci::Solver) -> Result<u64> {
    if states <= 1 {
        return Ok(0);
    }
    let d = if ci.is_direct(active, sector)? {
        casci::sector_dimension(active, sector)?
    } else {
        casci::dimension(active, sector)? as u128
    };
    let m = active as u128;
    let per_state = 2 * d + m.pow(4) + 2 * m * m;
    u64::try_from((states as u128 + 1) * per_state * 8)
        .map_err(|_| invalid("corr.casscf", "workspace byte count overflow".into()))
}

/// The larger of the configuration solver's and the density contraction's
/// own workspaces: the dense figures, or on the direct route
/// [`casci::direct::workspace_bytes`] — for one root, or for an average one
/// more root than it has states — and
/// [`casci::direct::density_workspace_bytes`].
fn solver_bytes(active: usize, sector: Sector, states: usize, ci: casci::Solver) -> Result<u64> {
    let roots = if states <= 1 { 1 } else { states + 1 };
    Ok(casci::workspace_bytes_with(active, sector, ci, roots)?
        .max(casci::density_workspace_bytes_with(active, sector, ci)?))
}

/// Bytes of the integral transformation's own intermediates,
/// `n·nbf³ + n²·nbf²` doubles.
fn transform_bytes(basis_functions: usize, orbitals: usize) -> Option<u64> {
    let (n, nbf) = (orbitals as u128, basis_functions as u128);
    n.checked_mul(nbf.checked_pow(3)?)
        .and_then(|x| x.checked_add(n.checked_mul(n)?.checked_mul(nbf.checked_mul(nbf)?)?))
        .and_then(|x| x.checked_mul(8))
        .and_then(|x| u64::try_from(x).ok())
}

/// [`workspace_bytes`] for a form of the Hessian, a number of states and a
/// configuration solver.
fn workspace(
    basis_functions: usize,
    layout: Layout,
    sector: Sector,
    form: Form,
    states: usize,
    ci: casci::Solver,
) -> Result<u64> {
    let Layout {
        frozen: frozen_core,
        core,
        active,
        orbitals,
    } = layout;
    let overflow = || invalid("corr.casscf", "workspace byte count overflow".into());
    if core + active > orbitals || frozen_core > core {
        return Err(invalid(
            "corr.casscf",
            "the partition does not fit the orbital count".into(),
        ));
    }
    let rotations = (core - frozen_core) * (orbitals - core) + active * (orbitals - core - active);
    let retained = retained_bytes(basis_functions, layout, rotations, form).ok_or_else(overflow)?;
    let transform = transform_bytes(basis_functions, orbitals).ok_or_else(overflow)?;
    let solver = solver_bytes(active, sector, states, ci)?;
    retained
        .checked_add(transform)
        .and_then(|x| x.checked_add(solver))
        .and_then(|x| x.checked_add(states_bytes(active, sector, states, ci).ok()?))
        .ok_or_else(overflow)
}

/// Everything known at one set of orbitals.
struct Point {
    /// Orbitals in the internal column order.
    coefficients: Matrix<f64>,
    /// One-electron integrals over them.
    h: Matrix<f64>,
    /// Two-electron integrals over them, flat `nmo⁴`.
    g: Vec<f64>,
    active: ActiveHamiltonian,
    /// The record of `g`, when the active block needed it symmetrised.
    symmetry: Option<Symmetry>,
    /// The state, or the lowest state of an average.
    state: casci::Reference,
    /// Every state of an average with its weight; `None` for one state.
    roots: Option<Vec<(f64, casci::SpinRoot)>>,
    /// The state's densities, or the weighted sums of an average's.
    spin_density: OneParticleDensity,
    gamma: Vec<f64>,
    density: Occupied,
    fock: Vec<f64>,
    gradient: Vec<f64>,
    gradient_norm: f64,
    /// Electronic energy.
    electronic: f64,
    /// Largest deviation of `CᵀSC` from the identity.
    orthonormality: f64,
}

/// What the macro-iteration reads at one set of orbitals, whatever form the
/// integrals behind it are held in.
trait Evaluated {
    /// Orbitals in the internal column order.
    fn coefficients(&self) -> &Matrix<f64>;
    /// Electronic energy.
    fn electronic(&self) -> f64;
    /// Orbital gradient over the problem's rotations.
    fn gradient(&self) -> &[f64];
    /// Its Euclidean norm.
    fn gradient_norm(&self) -> f64;
    /// Largest deviation of `CᵀSC` from the identity.
    fn orthonormality(&self) -> f64;
    /// The orbital Hessian over `rotations`, stored.
    fn hessian(&self, ctx: &Ctx, rotations: &[(usize, usize)]) -> Result<Matrix<f64>>;
    /// The orbital Hessian over `rotations` applied to `x`.
    fn hessian_product(
        &self,
        ctx: &Ctx,
        rotations: &[(usize, usize)],
        x: &[f64],
    ) -> Result<Vec<f64>>;
    /// The diagonal of the orbital Hessian over `rotations`.
    fn hessian_diagonal(&self, ctx: &Ctx, rotations: &[(usize, usize)]) -> Result<Vec<f64>>;
    /// The active Hamiltonian at these orbitals.
    fn active(&self) -> &ActiveHamiltonian;
    /// The optimised states with their weights: one of weight one, or an
    /// average's.
    fn states(&self) -> Vec<(f64, &casci::Reference)>;
    /// Whether the states were chosen by spin ([`casci::lowest_of_spin`]),
    /// so that states of another spin may lie below them.
    fn spin_selected(&self) -> bool;
    /// The first-order change of the active Hamiltonian under the rotation
    /// `generator` (the `coupled` submodule).
    fn active_derivative(&self, layout: Layout, generator: &Matrix<f64>) -> ActiveHamiltonian;
    /// The orbital gradient formula over `rotations` evaluated with
    /// `density` in place of the state's.
    fn response_gradient(
        &self,
        ctx: &Ctx,
        rotations: &[(usize, usize)],
        density: &Occupied,
    ) -> Result<Vec<f64>>;
}

/// The states of a point as [`Evaluated::states`] returns them.
fn weighted_states<'a>(
    state: &'a casci::Reference,
    roots: Option<&'a Vec<(f64, casci::SpinRoot)>>,
) -> Vec<(f64, &'a casci::Reference)> {
    match roots {
        Some(roots) => roots
            .iter()
            .map(|(weight, root)| (*weight, &root.reference))
            .collect(),
        None => vec![(1.0, state)],
    }
}

impl Evaluated for Point {
    fn coefficients(&self) -> &Matrix<f64> {
        &self.coefficients
    }

    fn electronic(&self) -> f64 {
        self.electronic
    }

    fn gradient(&self) -> &[f64] {
        &self.gradient
    }

    fn gradient_norm(&self) -> f64 {
        self.gradient_norm
    }

    fn orthonormality(&self) -> f64 {
        self.orthonormality
    }

    fn hessian(&self, ctx: &Ctx, rotations: &[(usize, usize)]) -> Result<Matrix<f64>> {
        orbital::hessian(ctx, &self.h, &self.g, &self.density, &self.fock, rotations)
    }

    fn hessian_product(
        &self,
        ctx: &Ctx,
        rotations: &[(usize, usize)],
        x: &[f64],
    ) -> Result<Vec<f64>> {
        let n = self.h.rows();
        let g_at = |p: usize, q: usize, r: usize, s: usize| self.g[((p * n + q) * n + r) * n + s];
        orbital::hessian_product_with(
            ctx,
            &self.h,
            &self.density,
            &self.fock,
            rotations,
            x,
            g_at,
            g_at,
        )
    }

    fn hessian_diagonal(&self, ctx: &Ctx, rotations: &[(usize, usize)]) -> Result<Vec<f64>> {
        let n = self.h.rows();
        let g_at = |p: usize, q: usize, r: usize, s: usize| self.g[((p * n + q) * n + r) * n + s];
        orbital::hessian_diagonal_with(
            ctx,
            &self.h,
            &self.density,
            &self.fock,
            rotations,
            g_at,
            g_at,
        )
    }

    fn active(&self) -> &ActiveHamiltonian {
        &self.active
    }

    fn states(&self) -> Vec<(f64, &casci::Reference)> {
        weighted_states(&self.state, self.roots.as_ref())
    }

    fn spin_selected(&self) -> bool {
        self.roots.is_some()
    }

    fn active_derivative(&self, layout: Layout, generator: &Matrix<f64>) -> ActiveHamiltonian {
        let n = self.h.rows();
        let (one, two) = coupled::occupied_derivative(&self.h, layout, generator, |t, q, r, s| {
            self.g[((t * n + q) * n + r) * n + s]
        });
        fold_core(
            &one,
            &two,
            Layout {
                orbitals: layout.occupied(),
                ..layout
            },
        )
    }

    fn response_gradient(
        &self,
        ctx: &Ctx,
        rotations: &[(usize, usize)],
        density: &Occupied,
    ) -> Result<Vec<f64>> {
        let fock = orbital::generalized_fock(ctx, &self.h, &self.g, density)?;
        Ok(orbital::gradient(&fock, self.h.rows(), rotations))
    }
}

/// A converged point and how it was reached.
struct Converged<P> {
    point: P,
    history: Vec<Iteration>,
    /// Largest deviation of `CᵀSC` from the identity over the whole run.
    orthonormality_error: f64,
    /// The relaxed check at the returned point, when it was made.
    relaxed: Option<RelaxedCheck>,
}

/// What the relaxed-curvature check (`relaxed`) found over a run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxedCheck {
    /// Lowest eigenvalue of the relaxed orbital Hessian at the returned
    /// orbitals, Hartree per radian squared, from central differences of the
    /// exact gradient — or, with [`Optimizer::SecondOrder`], from the
    /// coupled Hessian the iteration itself converged on, with no escape
    /// and no evaluation counted: a descending mode of the relaxed energy
    /// is then an ordinary step.
    pub lowest_curvature: f64,
    /// Saddle points of the relaxed energy the iteration stopped at and
    /// left along the descending mode.
    pub escapes: u32,
    /// Energy evaluations the checks cost, all of them.
    pub evaluations: u32,
}

/// `max |CᵀSC − 1|`.
fn orthonormality(overlap: &Matrix<f64>, coefficients: &Matrix<f64>) -> Result<f64> {
    let metric = coefficients
        .transpose()
        .matmul(overlap)?
        .matmul(coefficients)?;
    let mut worst = 0.0_f64;
    for p in 0..metric.rows() {
        for q in 0..metric.cols() {
            let target = if p == q { 1.0 } else { 0.0 };
            worst = worst.max((metric.get(p, q) - target).abs());
        }
    }
    Ok(worst)
}

/// The active Hamiltonian from integrals over all orbitals in the internal
/// order: the formulas of [`crate::active::hamiltonian`], on arrays already
/// transformed.
fn fold_core(h: &Matrix<f64>, g: &[f64], layout: Layout) -> ActiveHamiltonian {
    let n = layout.orbitals;
    let (nc, m) = (layout.core, layout.active);
    let at = |p: usize, q: usize, r: usize, s: usize| g[((p * n + q) * n + r) * n + s];
    let mut core_energy = 0.0;
    for c in 0..nc {
        core_energy += 2.0 * h.get(c, c);
        for d in 0..nc {
            core_energy += 2.0 * at(c, c, d, d) - at(c, d, d, c);
        }
    }
    let mut one_body = Matrix::zeros(m, m);
    let mut two_body = vec![0.0; m * m * m * m];
    for p in 0..m {
        for q in 0..m {
            let (pp, qq) = (nc + p, nc + q);
            let mut value = h.get(pp, qq);
            for c in 0..nc {
                value += 2.0 * at(pp, qq, c, c) - at(pp, c, c, qq);
            }
            one_body.set(p, q, value);
            for r in 0..m {
                for s in 0..m {
                    two_body[((p * m + q) * m + r) * m + s] = at(pp, qq, nc + r, nc + s);
                }
            }
        }
    }
    // The transformation leaves the two triangles of a symmetric array equal
    // only to rounding; the configuration solver wants them equal.
    for p in 0..m {
        for q in 0..p {
            let average = 0.5 * one_body.get(p, q) + 0.5 * one_body.get(q, p);
            one_body.set(p, q, average);
            one_body.set(q, p, average);
        }
    }
    ActiveHamiltonian {
        one_body,
        two_body,
        core_energy,
    }
}

/// The configuration solution at one set of orbitals: the state and its
/// densities, or an average's states and their weighted densities.
struct Solved {
    state: casci::Reference,
    roots: Option<Vec<(f64, casci::SpinRoot)>>,
    spin_density: OneParticleDensity,
    gamma: Vec<f64>,
    /// The state's electronic energy, or the weighted sum.
    electronic: f64,
}

/// Solve the active Hamiltonian for the lowest state of `sector`, or for the
/// states of `average` ([module docs](self)).
fn solve(
    ctx: &Ctx,
    active: &ActiveHamiltonian,
    sector: Sector,
    average: Option<&StateAverage>,
    ci: casci::Solver,
) -> Result<Solved> {
    let m = active.one_body.rows();
    let Some(average) = average else {
        let state = casci::lowest_with(ctx, active, sector, ci)?;
        let spin_density = casci::one_particle_density_with(ctx, m, sector, &state, ci)?;
        let gamma = two_particle_density_with(ctx, m, sector, &state, ci)?;
        let electronic = state.energy;
        return Ok(Solved {
            state,
            roots: None,
            spin_density,
            gamma,
            electronic,
        });
    };
    let roots = casci::lowest_of_spin_with(ctx, active, sector, average.states(), ci)?;
    let mut alpha = Matrix::zeros(m, m);
    let mut beta = Matrix::zeros(m, m);
    let mut gamma = vec![0.0; m * m * m * m];
    let mut electronic = 0.0;
    for (&weight, root) in average.weights().iter().zip(&roots) {
        ctx.check_cancelled()?;
        let one = casci::one_particle_density_with(ctx, m, sector, &root.reference, ci)?;
        let two = two_particle_density_with(ctx, m, sector, &root.reference, ci)?;
        alpha = alpha.axpy(weight, &one.alpha)?;
        beta = beta.axpy(weight, &one.beta)?;
        for (sum, value) in gamma.iter_mut().zip(&two) {
            *sum += weight * value;
        }
        electronic += weight * root.reference.energy;
    }
    let weighted: Vec<(f64, casci::SpinRoot)> =
        average.weights().iter().copied().zip(roots).collect();
    Ok(Solved {
        state: weighted[0].1.reference.clone(),
        roots: Some(weighted),
        spin_density: OneParticleDensity { alpha, beta },
        gamma,
        electronic,
    })
}

/// The integrals at one set of orbitals, before any state is solved for.
struct Transformed {
    /// Orbitals in the internal column order.
    coefficients: Matrix<f64>,
    /// One-electron integrals over them.
    h: Matrix<f64>,
    /// Two-electron integrals over them, flat `nmo⁴`.
    g: Vec<f64>,
    active: ActiveHamiltonian,
    /// The record of `g`, when the active block needed it symmetrised.
    symmetry: Option<Symmetry>,
    /// Largest deviation of `CᵀSC` from the identity.
    orthonormality: f64,
}

impl Point {
    /// The integrals of this point, its state and densities dropped: what
    /// another state at the same orbitals is assembled on.
    fn into_transformed(self) -> Transformed {
        Transformed {
            coefficients: self.coefficients,
            h: self.h,
            g: self.g,
            active: self.active,
            symmetry: self.symmetry,
            orthonormality: self.orthonormality,
        }
    }
}

fn evaluate(
    ctx: &Ctx,
    reference: &Reference<'_>,
    problem: &Problem,
    sector: Sector,
    average: Option<&StateAverage>,
    coefficients: Matrix<f64>,
) -> Result<Point> {
    let transformed = transform(ctx, reference, problem.layout, coefficients)?;
    let solved = solve(ctx, &transformed.active, sector, average, problem.ci)?;
    assemble(ctx, problem, transformed, solved)
}

/// Transform the integrals to `coefficients` and fold the core into the
/// active Hamiltonian.
fn transform(
    ctx: &Ctx,
    reference: &Reference<'_>,
    layout: Layout,
    coefficients: Matrix<f64>,
) -> Result<Transformed> {
    ctx.check_cancelled()?;
    let n = layout.orbitals;
    let m = layout.active;
    let orthonormality = orthonormality(reference.overlap, &coefficients)?;
    if orthonormality.is_nan() || orthonormality > ORTHONORMALITY_TOLERANCE {
        return Err(numeric(format!(
            "the rotated orbitals are not orthonormal: max |CᵀSC − 1| = {orthonormality:e}"
        )));
    }
    let mut g = ao2mo::full(ctx, reference.eri, &coefficients)?;
    let h = ao2mo::one_electron(reference.core_hamiltonian, &coefficients)?;
    // What the solver will test is the active block. When it would refuse
    // it, the whole array is symmetrised if the asymmetry is the
    // transformation's rounding; one array then serves the solver, the
    // gradient and the Hessian.
    let block = symmetry::defect(ctx, &g, n, layout.core..layout.core + m)?;
    let symmetry = if block.accepted() {
        None
    } else {
        let all = symmetry::defect(ctx, &g, n, 0..n)?;
        let outcome = symmetry::symmetrise(ctx, reference.eri, &coefficients, &mut g)?;
        Some(Symmetry::of(all, outcome))
    };
    let active = fold_core(&h, &g, layout);
    Ok(Transformed {
        coefficients,
        h,
        g,
        active,
        symmetry,
        orthonormality,
    })
}

/// The point of a configuration solution on its integrals: the densities
/// over the occupied orbitals, the generalised Fock matrix and the gradient
/// over the problem's rotations, with the densities' energy checked against
/// the solver's.
fn assemble(
    ctx: &Ctx,
    problem: &Problem,
    transformed: Transformed,
    solved: Solved,
) -> Result<Point> {
    let layout = problem.layout;
    let n = layout.orbitals;
    let Transformed {
        coefficients,
        h,
        g,
        active,
        symmetry,
        orthonormality,
    } = transformed;
    let Solved {
        state,
        roots,
        spin_density,
        gamma,
        electronic,
    } = solved;
    let summed = spin_density.alpha.axpy(1.0, &spin_density.beta)?;
    let density = Occupied::assemble(layout.core, &summed, &gamma);
    let fock = orbital::generalized_fock(ctx, &h, &g, &density)?;
    let from_densities = orbital::density_energy(&h, &fock, &density);
    let scale = electronic.abs().max(1.0);
    let gap = (from_densities - electronic).abs();
    if gap.is_nan() || gap > DENSITY_ENERGY_TOLERANCE * scale {
        return Err(numeric(format!(
            "the energy of the densities, {from_densities:.12}, is not the eigenvalue of the \
             configuration solver, {electronic:.12}"
        )));
    }
    let gradient = orbital::gradient(&fock, n, &problem.rotations);
    let mut squared = 0.0;
    for value in &gradient {
        squared += value * value;
    }
    let gradient_norm = squared.sqrt();
    if !gradient_norm.is_finite() {
        return Err(numeric("the orbital gradient is not finite".into()));
    }
    Ok(Point {
        coefficients,
        h,
        g,
        active,
        symmetry,
        state,
        roots,
        spin_density,
        gamma,
        density,
        fock,
        gradient,
        gradient_norm,
        electronic,
        orthonormality,
    })
}

/// The supplied orbitals with their columns in the internal order, after the
/// orthonormality the whole method rests on has been checked.
fn starting_orbitals(
    overlap: &Matrix<f64>,
    coefficients: &Matrix<f64>,
    problem: &Problem,
) -> Result<Matrix<f64>> {
    let error = orthonormality(overlap, coefficients)?;
    if error.is_nan() || error > ORTHONORMALITY_TOLERANCE {
        return Err(invalid(
            "corr.casscf.coefficients",
            format!(
                "the starting orbitals are not orthonormal in the supplied overlap: \
                 max |CᵀSC − 1| = {error:e}, above {ORTHONORMALITY_TOLERANCE:e}"
            ),
        ));
    }
    let nbf = coefficients.rows();
    let mut out = Matrix::zeros(nbf, problem.order.len());
    for (slot, &k) in problem.order.iter().enumerate() {
        for mu in 0..nbf {
            out.set(mu, slot, coefficients.get(mu, k));
        }
    }
    Ok(out)
}

/// The orbital gradient of the CASCI energy at the supplied orbitals, without
/// optimising anything.
///
/// This is the quantity [`run`] drives to zero, exposed so that it can be
/// compared with a numerical derivative of the CASCI energy and so a caller
/// can ask how far a set of orbitals is from a CASSCF solution.
///
/// # Errors
/// The refusals of [`run`] for the reference, the partition and the sector;
/// memory admission and cancellation.
pub fn orbital_gradient(
    ctx: &Ctx,
    reference: &Reference<'_>,
    space: &ActiveSpace,
    sector: Sector,
    frozen_core: usize,
) -> Result<OrbitalGradient> {
    gradient_of(ctx, reference, space, sector, frozen_core, None)
}

/// The orbital gradient of the state-averaged CASCI energy `Σ_I w_I E_I` at
/// the supplied orbitals: what [`run_state_averaged`] drives to zero.
///
/// # Errors
/// As [`orbital_gradient`], and the refusals of [`casci::lowest_of_spin`].
pub fn state_averaged_orbital_gradient(
    ctx: &Ctx,
    reference: &Reference<'_>,
    space: &ActiveSpace,
    sector: Sector,
    average: &StateAverage,
    frozen_core: usize,
) -> Result<OrbitalGradient> {
    gradient_of(ctx, reference, space, sector, frozen_core, Some(average))
}

fn gradient_of(
    ctx: &Ctx,
    reference: &Reference<'_>,
    space: &ActiveSpace,
    sector: Sector,
    frozen_core: usize,
    average: Option<&StateAverage>,
) -> Result<OrbitalGradient> {
    let ctx = ctx.child("corr/casscf");
    ctx.check_cancelled()?;
    let problem = check_problem(reference, space, sector, frozen_core, casci::Solver::Dense)?;
    let nbf = reference.coefficients.rows();
    let layout = problem.layout;
    ctx.memory().check(workspace(
        nbf,
        layout,
        sector,
        Form::Stored,
        average.map_or(1, StateAverage::states),
        problem.ci,
    )?)?;
    let start = starting_orbitals(reference.overlap, reference.coefficients, &problem)?;
    let point = evaluate(&ctx, reference, &problem, sector, average, start)?;
    Ok(OrbitalGradient {
        energy: point.electronic + reference.nuclear_repulsion,
        rotations: problem
            .rotations
            .iter()
            .map(|&(a, p)| (problem.order[a], problem.order[p]))
            .collect(),
        values: point.gradient,
    })
}

/// State-specific CASSCF for the lowest state of `sector` in the active
/// orbitals of `space`, starting from the orbitals of `reference`.
///
/// `space` names columns of the coefficient matrix: its core orbitals are
/// doubly occupied, its active orbitals hold the sector's electrons, and
/// every other column is virtual. The returned orbitals keep those positions.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for arrays that disagree in shape,
/// non-finite or asymmetric matrices, starting orbitals that are not
/// orthonormal, a partition that repeats or misnames an orbital, a sector
/// that does not match the declared active electrons, an electron count the
/// partition does not reproduce, and settings out of range;
/// [`QError::Unsupported`] above [`MAX_ORBITALS`], [`MAX_ROTATIONS`] with the
/// stored Hessian, the determinant ceiling of [`crate::casci`] when
/// [`Settings::ci`] names the dense solver, or the direct solver's
/// addressing; [`QError::MemoryExceeded`] when [`workspace_bytes_with`] (or,
/// with the applied Hessian, its applied counterpart) does not fit the
/// budget; [`QError::Numeric`] when the iteration does not converge within
/// `max_iterations` or no step lowers the energy — the message then carries
/// the history — when the direct configuration solver does not converge, and
/// when the densities fail their consistency check; and
/// [`QError::Cancelled`] on cancellation.
pub fn run(
    ctx: &Ctx,
    reference: &Reference<'_>,
    space: &ActiveSpace,
    sector: Sector,
    settings: Settings,
) -> Result<CasscfResult> {
    run_with(ctx, reference, space, sector, settings, None)
}

/// State-averaged CASSCF: the orbitals that minimise `Σ_I w_I E_I` over the
/// states of `average`, the lowest states of `sector` with the spin it is
/// high-spin for ([module docs](self)), starting from the orbitals of
/// `reference`.
///
/// # Errors
/// Everything [`run`] returns, and the refusals of
/// [`casci::lowest_of_spin`] at any evaluation: fewer states of that spin
/// than `average` holds, or a last state inside a degenerate level.
pub fn run_state_averaged(
    ctx: &Ctx,
    reference: &Reference<'_>,
    space: &ActiveSpace,
    sector: Sector,
    average: &StateAverage,
    settings: Settings,
) -> Result<CasscfResult> {
    run_with(ctx, reference, space, sector, settings, Some(average))
}

fn run_with(
    ctx: &Ctx,
    reference: &Reference<'_>,
    space: &ActiveSpace,
    sector: Sector,
    settings: Settings,
    average: Option<&StateAverage>,
) -> Result<CasscfResult> {
    let ctx = ctx.child("corr/casscf");
    ctx.check_cancelled()?;
    check_settings(settings)?;
    let problem = check_problem(reference, space, sector, settings.frozen_core, settings.ci)?;
    let stored = stores(settings, true)?;
    let form = if stored {
        check_stored_rotations(problem.rotations.len())?;
        Form::Stored
    } else {
        Form::Applied(rayon::current_num_threads())
    };
    let nbf = reference.coefficients.rows();
    let layout = problem.layout;
    let overflow = || invalid("corr.casscf", "workspace byte count overflow".into());
    // What the optimiser holds beside the default iteration's arrays: its
    // own, and the nested workspaces that reserve themselves.
    let [own, nested] = optimizer_bytes(
        settings.optimizer,
        layout,
        problem.rotations.len(),
        sector,
        problem.ci,
    )?;
    ctx.memory().check(
        workspace(
            nbf,
            layout,
            sector,
            form,
            average.map_or(1, StateAverage::states),
            problem.ci,
        )?
        .checked_add(own)
        .and_then(|bytes| bytes.checked_add(nested))
        .ok_or_else(overflow)?,
    )?;
    let _workspace = Reservation::new(
        &ctx,
        retained_bytes(nbf, layout, problem.rotations.len(), form)
            .and_then(|bytes| bytes.checked_add(own))
            .ok_or_else(overflow)?,
    )?;
    let start = starting_orbitals(reference.overlap, reference.coefficients, &problem)?;
    let point = evaluate(&ctx, reference, &problem, sector, average, start)?;
    let converged = iterate(
        &ctx,
        &problem,
        settings,
        stored,
        average.is_some(),
        reference.nuclear_repulsion,
        point,
        &|coefficients| evaluate(&ctx, reference, &problem, sector, average, coefficients),
    )?;
    finish(
        &ctx,
        reference,
        &problem,
        space,
        sector,
        settings,
        converged.point,
        converged.history,
        converged.orthonormality_error,
        converged.relaxed,
    )
}

/// Whether the Hessian is stored, for the settings and the entry point's
/// default. [`Optimizer::SecondOrder`] applies its Hessian whatever the
/// default is.
///
/// # Errors
/// [`QError::Unsupported`] for [`OrbitalHessian::Stored`] with
/// [`Optimizer::SecondOrder`].
fn stores(settings: Settings, by_default: bool) -> Result<bool> {
    if settings.optimizer != Optimizer::SecondOrder {
        return Ok(settings.hessian.stores(by_default));
    }
    if settings.hessian == OrbitalHessian::Stored {
        return Err(QError::Unsupported {
            what: "the second-order CASSCF optimiser with a stored orbital Hessian: the coupled \
                   orbital-configuration Hessian is applied to vectors and never formed"
                .into(),
            hint: Some(
                "OrbitalHessian::Applied or Automatic with Optimizer::SecondOrder, or the \
                 quasi-newton optimiser, which takes either form"
                    .into(),
            ),
        });
    }
    Ok(false)
}

/// Bytes an optimiser holds beside the default iteration's arrays, as
/// `[own, nested]`: what this module allocates, and the larger of the
/// workspaces the configuration solver's products and contractions reserve
/// for themselves while it runs. Both zero for
/// [`Optimizer::FixedDensity`]; for [`Optimizer::QuasiNewton`] the secant
/// history (the `secant` submodule) and one Hessian-vector product's
/// scratch, `n² + 4·n·o + 2·o⁴ + 2·t·o³` doubles for `t` threads; for
/// [`Optimizer::SecondOrder`] the figures of the `coupled` submodule.
fn optimizer_bytes(
    optimizer: Optimizer,
    layout: Layout,
    rotations: usize,
    sector: Sector,
    ci: casci::Solver,
) -> Result<[u64; 2]> {
    let overflow = || invalid("corr.casscf", "workspace byte count overflow".into());
    match optimizer {
        Optimizer::FixedDensity => Ok([0, 0]),
        Optimizer::QuasiNewton => {
            let (n, o, t) = (
                layout.orbitals as u128,
                layout.occupied() as u128,
                rayon::current_num_threads() as u128,
            );
            let doubles = secant::doubles(rotations as u128)
                .and_then(|x| x.checked_add(n.checked_mul(n)?))
                .and_then(|x| x.checked_add(n.checked_mul(o)?.checked_mul(4)?))
                .and_then(|x| x.checked_add(o.checked_pow(4)?.checked_mul(2)?))
                .and_then(|x| x.checked_add(t.checked_mul(o.checked_pow(3)?)?.checked_mul(2)?))
                .and_then(|x| x.checked_mul(8))
                .and_then(|x| u64::try_from(x).ok())
                .ok_or_else(overflow)?;
            Ok([doubles, 0])
        }
        Optimizer::SecondOrder => coupled::workspace_bytes(layout, sector, ci),
    }
}

/// `H₀·x` plus what the optimiser adds to the fixed-density Hessian: the
/// secant correction, the orbital–configuration coupling, or nothing.
fn model_product<P: Evaluated>(
    ctx: &Ctx,
    point: &P,
    problem: &Problem,
    secant: Option<&Secant>,
    coupling: Option<&Coupling>,
    x: &[f64],
) -> Result<Vec<f64>> {
    let mut out = point.hessian_product(ctx, &problem.rotations, x)?;
    if let Some(secant) = secant {
        secant.apply(x, &mut out);
    }
    if let Some(coupling) = coupling {
        let extra = coupling.product(ctx, point, problem.layout, &problem.rotations, x)?;
        for (value, added) in out.iter_mut().zip(&extra) {
            *value += added;
        }
    }
    Ok(out)
}

/// The quadratic model of the energy at one point, in either form of the
/// Hessian.
enum Model {
    Stored(Curvature),
    Applied(Krylov),
}

impl Model {
    /// Build the model at `point`: the stored Hessian diagonalised, or the
    /// Krylov subspace with its lowest eigenpair converged.
    ///
    /// `secant` and `coupling` are what the optimiser adds to the
    /// fixed-density Hessian; with neither this is the default model. The
    /// coupling is applied, so it is never given with `stored`.
    fn at<P: Evaluated>(
        ctx: &Ctx,
        point: &P,
        problem: &Problem,
        stored: bool,
        secant: Option<&Secant>,
        coupling: Option<&Coupling>,
    ) -> Result<Self> {
        let rotations = &problem.rotations;
        if stored {
            let mut hessian = point.hessian(ctx, rotations)?;
            if let Some(secant) = secant {
                secant.add_to(&mut hessian);
            }
            return Ok(Self::Stored(Curvature::new(
                ctx,
                &hessian,
                point.gradient(),
            )?));
        }
        let mut diagonal = point.hessian_diagonal(ctx, rotations)?;
        if let Some(secant) = secant {
            secant.add_diagonal(&mut diagonal);
        }
        let apply = |x: &[f64]| model_product(ctx, point, problem, secant, coupling, x);
        Ok(Self::Applied(Krylov::new(
            ctx,
            point.gradient(),
            diagonal,
            &apply,
        )?))
    }

    fn lowest(&self) -> f64 {
        match self {
            Self::Stored(curvature) => curvature.lowest(),
            Self::Applied(krylov) => krylov.lowest(),
        }
    }

    fn products(&self) -> u32 {
        match self {
            Self::Stored(_) => 0,
            Self::Applied(krylov) => krylov.products(),
        }
    }

    /// The trust-region step of `radius` and its predicted energy change.
    /// `secant` and `coupling` are the ones the model was built with.
    fn step<P: Evaluated>(
        &mut self,
        ctx: &Ctx,
        point: &P,
        problem: &Problem,
        radius: f64,
        secant: Option<&Secant>,
        coupling: Option<&Coupling>,
    ) -> Result<(Vec<f64>, f64)> {
        match self {
            Self::Stored(curvature) => Ok(curvature.step(radius, NEGATIVE_CURVATURE)),
            Self::Applied(krylov) => {
                let apply = |x: &[f64]| model_product(ctx, point, problem, secant, coupling, x);
                krylov.step(ctx, radius, NEGATIVE_CURVATURE, &apply)
            }
        }
    }
}

/// The macro-iterations from a first evaluated point to a converged one.
///
/// `evaluate` is everything at a set of orbitals, and the point supplies its
/// own Hessian, stored or applied as `stored` says; the loop does not know
/// what integrals either reads.
#[allow(
    clippy::too_many_lines,
    reason = "one macro-iteration loop: the convergence test, the step and its acceptance read together"
)]
fn iterate<P: Evaluated>(
    ctx: &Ctx,
    problem: &Problem,
    settings: Settings,
    stored: bool,
    check_relaxed: bool,
    nuclear: f64,
    mut point: P,
    evaluate: &dyn Fn(Matrix<f64>) -> Result<P>,
) -> Result<Converged<P>> {
    let n = problem.layout.orbitals;
    let rotations = &problem.rotations;
    let mut history: Vec<Iteration> = Vec::new();
    let mut radius = settings.trust_radius;
    let mut worst_orthonormality = point.orthonormality();
    let mut energy_change = None;
    let mut step_norm = 0.0;
    let mut rejected_steps = 0;
    // Products spent on the steps since the last record.
    let mut pending_products = 0;
    let mut escapes = 0;
    let mut probe_evaluations = 0;
    let accelerate = settings.optimizer == Optimizer::QuasiNewton;
    let second_order = settings.optimizer == Optimizer::SecondOrder;
    // The secant pairs of the accepted steps; empty unless accelerating.
    let mut secant = Secant::new();
    // Configuration products spent on the steps since the last record.
    let mut pending_sigma = 0;

    for iteration in 1..=settings.max_iterations {
        ctx.check_cancelled()?;
        let stationary = point.gradient_norm() <= settings.gradient_tolerance
            && energy_change.is_none_or(|change: f64| change.abs() <= settings.energy_tolerance);
        let coupling = if second_order && !rotations.is_empty() {
            Some(Coupling::new(ctx, &point, problem.sector, problem.ci)?)
        } else {
            None
        };
        // The corrected model away from a stationary candidate; there the
        // curvature tested is the fixed-density Hessian's, as the default's.
        let mut corrected = accelerate && !stationary && !secant.is_empty();
        let mut model = if rotations.is_empty() {
            None
        } else {
            Some(Model::at(
                ctx,
                &point,
                problem,
                stored,
                corrected.then_some(&secant),
                coupling.as_ref(),
            )?)
        };
        let lowest_curvature = model.as_ref().map(Model::lowest);
        let mut recorded_products = model.as_ref().map_or(0, Model::products);
        let recorded_sigma = coupling.as_ref().map_or(0, Coupling::products);
        history.push(Iteration {
            iteration,
            energy: point.electronic() + nuclear,
            energy_change: energy_change.unwrap_or(0.0),
            gradient_norm: point.gradient_norm(),
            lowest_curvature,
            step_norm,
            rejected_steps,
            hessian_products: pending_products + recorded_products,
            ci_products: pending_sigma + recorded_sigma,
        });
        ctx.progress(
            Some(u64::from(iteration)),
            Some(point.electronic() + nuclear),
            None,
        );

        let descending = lowest_curvature.is_some_and(|lowest| lowest < -NEGATIVE_CURVATURE);
        if stationary && !descending {
            if !check_relaxed || rotations.is_empty() {
                return Ok(Converged {
                    point,
                    history,
                    orthonormality_error: worst_orthonormality,
                    relaxed: None,
                });
            }
            if let (true, Some(lowest)) = (second_order, lowest_curvature) {
                // The curvature just tested is the relaxed energy's own,
                // from the coupled Hessian: there is nothing left for a
                // difference of gradients to find, and a descending mode
                // was a step of the iteration, not an escape.
                return Ok(Converged {
                    point,
                    history,
                    orthonormality_error: worst_orthonormality,
                    relaxed: Some(RelaxedCheck {
                        lowest_curvature: lowest,
                        escapes: 0,
                        evaluations: 0,
                    }),
                });
            }
            let probe = relaxed::lowest(ctx, &point, n, rotations, evaluate)?;
            probe_evaluations += probe.evaluations;
            let check = RelaxedCheck {
                lowest_curvature: probe.value,
                escapes,
                evaluations: probe_evaluations,
            };
            if probe.value >= -RELAXED_NEGATIVE_CURVATURE {
                return Ok(Converged {
                    point,
                    history,
                    orthonormality_error: worst_orthonormality,
                    relaxed: Some(check),
                });
            }
            if iteration == settings.max_iterations {
                break;
            }
            // A saddle of the relaxed energy: step down its mode, either
            // way, by the length a quadratic with that curvature calls for
            // the energy to fall by, halving until the energy falls.
            let noise = ACCEPTANCE_NOISE * point.electronic().abs().max(1.0);
            let mut length = settings.trust_radius;
            let mut escaped = None;
            while escaped.is_none() && length >= 1e-3 {
                for sign in [1.0, -1.0] {
                    let step: Vec<f64> = probe.vector.iter().map(|x| sign * length * x).collect();
                    let rotation = linalg::expm_skew(&orbital::generator(n, rotations, &step))?;
                    let trial = evaluate(point.coefficients().matmul(&rotation)?)?;
                    let actual = trial.electronic() - point.electronic();
                    if actual < -noise {
                        escaped = Some((trial, actual));
                        break;
                    }
                }
                length *= 0.5;
            }
            let Some((trial, actual)) = escaped else {
                // The difference said descend and no step does: the
                // curvature is within the difference's error.
                return Ok(Converged {
                    point,
                    history,
                    orthonormality_error: worst_orthonormality,
                    relaxed: Some(check),
                });
            };
            escapes += 1;
            worst_orthonormality = worst_orthonormality.max(trial.orthonormality());
            energy_change = Some(actual);
            step_norm = 2.0 * length;
            rejected_steps = 0;
            pending_products = 0;
            pending_sigma = 0;
            secant.clear();
            radius = settings.trust_radius;
            point = trial;
            continue;
        }
        let Some(model) = model.as_mut() else {
            // No rotation exists, so the first evaluation is the answer and
            // was returned above: the gradient of nothing is zero.
            return Err(QError::Internal {
                location: "corr/casscf".into(),
                message: "a calculation without rotations did not converge at once".into(),
            });
        };
        if iteration == settings.max_iterations {
            break;
        }

        rejected_steps = 0;
        // Products of a model discarded at this point.
        let mut carried_products = 0;
        let noise = ACCEPTANCE_NOISE * point.electronic().abs().max(1.0);
        loop {
            ctx.check_cancelled()?;
            let (step, predicted) = model.step(
                ctx,
                &point,
                problem,
                radius,
                corrected.then_some(&secant),
                coupling.as_ref(),
            )?;
            let mut squared = 0.0;
            for x in &step {
                squared += x * x;
            }
            let length = squared.sqrt();
            let rotation = linalg::expm_skew(&orbital::generator(n, rotations, &step))?;
            let trial = evaluate(point.coefficients().matmul(&rotation)?)?;
            worst_orthonormality = worst_orthonormality.max(trial.orthonormality());
            let actual = trial.electronic() - point.electronic();
            if actual <= noise {
                // The model was good and the step reached the sphere: allow
                // a longer one. The model was poor: allow less.
                if predicted < 0.0 {
                    let ratio = actual / predicted;
                    if ratio >= 0.75 && length >= 0.9 * radius {
                        radius = (2.0 * radius).min(settings.max_trust_radius);
                    } else if ratio < 0.25 {
                        radius = (0.5 * radius).max(MINIMUM_RADIUS);
                    }
                }
                energy_change = Some(actual);
                step_norm = length;
                pending_products = carried_products + model.products() - recorded_products;
                let newton = lowest_curvature.is_some_and(|lowest| lowest > 0.0)
                    && length < SECANT_INTERIOR * radius;
                if accelerate && !newton {
                    // A step on the sphere, or on a model with a descending
                    // mode: the energy is not yet quadratic along it, and
                    // what was learnt before it was learnt somewhere else.
                    secant.clear();
                } else if accelerate {
                    // What the fixed-density model missed along the step:
                    // the change of the exact gradient less its own image.
                    let image = point.hessian_product(ctx, rotations, &step)?;
                    pending_products += 1;
                    let defect: Vec<f64> = trial
                        .gradient()
                        .iter()
                        .zip(point.gradient())
                        .zip(&image)
                        .map(|((after, before), model)| after - before - model)
                        .collect();
                    secant.push(step, defect);
                }
                pending_sigma = coupling.as_ref().map_or(0, Coupling::products) - recorded_sigma;
                point = trial;
                break;
            }
            rejected_steps += 1;
            if corrected {
                // The corrected model proposed a step that raised the
                // energy: its estimate is discarded and the step retaken,
                // at the same radius, on the fixed-density model.
                secant.clear();
                corrected = false;
                carried_products += model.products() - recorded_products;
                *model = Model::at(ctx, &point, problem, stored, None, None)?;
                recorded_products = 0;
                continue;
            }
            radius = 0.25 * length.min(radius);
            if radius < MINIMUM_RADIUS {
                return Err(numeric(format!(
                    "no orbital step lowers the energy at macro-iteration {iteration} of {}: \
                     a step of norm {length:e} raised it by {actual:e} Eh against a predicted \
                     {predicted:e};{}",
                    ctx.scope(),
                    render(&history)
                )));
            }
        }
    }
    Err(numeric(format!(
        "CASSCF did not converge in {} macro-iterations at {} (energy tolerance {:e} Eh, \
         gradient tolerance {:e});{}",
        settings.max_iterations,
        ctx.scope(),
        settings.energy_tolerance,
        settings.gradient_tolerance,
        render(&history)
    )))
}

/// The history as it is written into an error message.
fn render(history: &[Iteration]) -> String {
    let mut out = String::from(
        " iteration, total energy, energy change, gradient norm, lowest curvature, rejected steps:",
    );
    for step in history {
        // Writing to a String cannot fail.
        let _ = write!(
            out,
            " [{} {:.12} {:.3e} {:.3e} {:.3e} {}]",
            step.iteration,
            step.energy,
            step.energy_change,
            step.gradient_norm,
            step.lowest_curvature.unwrap_or(f64::NAN),
            step.rejected_steps
        );
    }
    out
}

/// Assemble the result at converged orbitals.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the converged point and every input the result restates, field by field"
)]
fn finish(
    ctx: &Ctx,
    reference: &Reference<'_>,
    problem: &Problem,
    space: &ActiveSpace,
    sector: Sector,
    settings: Settings,
    mut point: Point,
    history: Vec<Iteration>,
    orthonormality_error: f64,
    relaxed: Option<RelaxedCheck>,
) -> Result<CasscfResult> {
    let layout = problem.layout;
    let (n, nc) = (layout.orbitals, layout.core);
    let nbf = point.coefficients.rows();
    let order = &problem.order;
    let last = history[history.len() - 1];

    let Description {
        natural_orbitals,
        natural_occupations,
        leading_determinants,
        spin_squared,
    } = describe(
        ctx,
        nc,
        &point.coefficients,
        &point.spin_density,
        &point.state,
        sector,
        problem.ci,
    )?;

    // The all-orbital integrals as a consumer that checks their symmetry
    // can take them: untouched when it would, symmetrised when the
    // difference is rounding.
    let solver_integrals_symmetrised = point.symmetry.is_some_and(|record| record.symmetrised);
    let two_body_symmetry = match point.symmetry {
        Some(record) if record.symmetrised => record,
        _ => symmetry::settle(ctx, reference.eri, &point.coefficients, &mut point.g, 0..n)?,
    };
    let one_body_symmetry = symmetry::settle_one(
        reference.core_hamiltonian,
        &point.coefficients,
        &mut point.h,
    )?;

    // Back to the caller's column positions.
    let mut coefficients = Matrix::zeros(nbf, n);
    let mut one_body = Matrix::square(n);
    for p in 0..n {
        for mu in 0..nbf {
            coefficients.set(mu, order[p], point.coefficients.get(mu, p));
        }
        for q in 0..n {
            one_body.set(order[p], order[q], point.h.get(p, q));
        }
    }
    ctx.check_cancelled()?;
    let mut two_body = vec![0.0; n * n * n * n];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                let source = &point.g[((p * n + q) * n + r) * n..][..n];
                let target = ((order[p] * n + order[q]) * n + order[r]) * n;
                for (s, value) in source.iter().enumerate() {
                    two_body[target + order[s]] = *value;
                }
            }
        }
    }

    let mut budget = convergence_budget(&last, settings);
    let mut energy_active = point.state.active_energy;
    let state_average = averaged_states(
        point.roots.take(),
        reference.nuclear_repulsion,
        &mut budget,
        &mut energy_active,
    );

    Ok(CasscfResult {
        energy_total: point.electronic + reference.nuclear_repulsion,
        energy_electronic: point.electronic,
        energy_core: point.active.core_energy,
        energy_active,
        energy_nuclear: reference.nuclear_repulsion,
        coefficients,
        space: space.clone(),
        sector,
        frozen_core: settings.frozen_core,
        active_hamiltonian: point.active,
        orbital_hamiltonian: ActiveHamiltonian {
            one_body,
            two_body,
            core_energy: 0.0,
        },
        wavefunction: point.state,
        leading_determinants,
        spin_squared,
        density: point.spin_density,
        two_particle_density: point.gamma,
        natural_orbitals,
        natural_occupations,
        gradient_norm: last.gradient_norm,
        lowest_curvature: last.lowest_curvature,
        rotations: problem.rotations.len(),
        orthonormality_error,
        iterations: last.iteration,
        history,
        integral_symmetry: IntegralSymmetry {
            one_body: one_body_symmetry,
            two_body: two_body_symmetry,
        },
        solver_integrals_symmetrised,
        state_average,
        relaxed,
        budget,
    })
}

/// What a converged wavefunction is described by beside its energy.
struct Description {
    natural_orbitals: Matrix<f64>,
    natural_occupations: Vec<f64>,
    leading_determinants: Vec<LeadingDeterminant>,
    spin_squared: f64,
}

/// Natural orbitals, leading determinants and `⟨S²⟩` of the active state at
/// `coefficients`, whose active columns start at `nc`.
fn describe(
    ctx: &Ctx,
    nc: usize,
    coefficients: &Matrix<f64>,
    spin_density: &OneParticleDensity,
    state: &casci::Reference,
    sector: Sector,
    ci: casci::Solver,
) -> Result<Description> {
    let nbf = coefficients.rows();
    let m = spin_density.alpha.rows();
    // Natural orbitals: eigenvectors of the spin-summed active density, by
    // descending occupation, with the workspace's one phase convention.
    let summed = spin_density.alpha.axpy(1.0, &spin_density.beta)?;
    let mut symmetric = Matrix::square(m);
    for p in 0..m {
        for q in 0..m {
            symmetric.set(p, q, 0.5 * summed.get(p, q) + 0.5 * summed.get(q, p));
        }
    }
    let (occupations, vectors) = linalg::eigh(ctx, &symmetric)?;
    let mut descending = Matrix::square(m);
    for k in 0..m {
        for p in 0..m {
            descending.set(p, k, vectors.get(p, m - 1 - k));
        }
    }
    linalg::fix_phase(&mut descending);
    let natural_occupations: Vec<f64> = occupations.iter().rev().copied().collect();
    let mut natural_orbitals = Matrix::zeros(nbf, m);
    for k in 0..m {
        for mu in 0..nbf {
            let mut acc = 0.0;
            for p in 0..m {
                acc += coefficients.get(mu, nc + p) * descending.get(p, k);
            }
            natural_orbitals.set(mu, k, acc);
        }
    }

    let leading_determinants = leading(state);
    let spin_squared = casci::spin_squared(ctx, m, sector, state, ci)?;
    Ok(Description {
        natural_orbitals,
        natural_occupations,
        leading_determinants,
        spin_squared,
    })
}

/// The [`LEADING_DETERMINANTS`] determinants of largest weight in `state`,
/// largest first, ties by position.
/// The records of an average's states, the omission the budget then
/// carries and, in `energy_active`, the weighted active energy; `None`, with
/// nothing changed, for one state. Shared by both forms of the integrals.
fn averaged_states(
    roots: Option<Vec<(f64, casci::SpinRoot)>>,
    nuclear_repulsion: f64,
    budget: &mut Budget,
    energy_active: &mut f64,
) -> Option<Vec<AveragedState>> {
    let roots = roots?;
    budget.omitted.push(
        "state averaging: the orbitals minimise the weighted average, so no single state's \
         energy is variational in them, and the convergence term bounds the average, not each \
         state"
            .into(),
    );
    *energy_active = roots
        .iter()
        .map(|(weight, root)| weight * root.reference.active_energy)
        .sum();
    Some(
        roots
            .into_iter()
            .map(|(weight, root)| AveragedState {
                weight,
                energy_total: root.reference.energy + nuclear_repulsion,
                energy_active: root.reference.active_energy,
                spin_squared: root.spin_squared,
                leading_determinants: leading(&root.reference),
                wavefunction: root.reference,
            })
            .collect(),
    )
}

fn leading(state: &casci::Reference) -> Vec<LeadingDeterminant> {
    let mut ranked: Vec<usize> = (0..state.coefficients.len()).collect();
    ranked.sort_by(|&i, &j| {
        state.coefficients[j]
            .abs()
            .total_cmp(&state.coefficients[i].abs())
            .then(i.cmp(&j))
    });
    ranked
        .iter()
        .take(LEADING_DETERMINANTS)
        .map(|&i| LeadingDeterminant {
            determinant: state.determinants[i],
            coefficient: state.coefficients[i],
        })
        .collect()
}

/// The budget of converged orbitals: the convergence term, and what CASSCF
/// leaves out named as omitted.
fn convergence_budget(last: &Iteration, settings: Settings) -> Budget {
    let mut budget = Budget::new();
    // To second order the energy error of a point with gradient g and
    // curvature at least λ is ½|g|²/λ; with no usable curvature the linear
    // bound of one tolerance-sized step stands in.
    let convergence = match last.lowest_curvature {
        Some(lowest) if lowest > NEGATIVE_CURVATURE => {
            0.5 * last.gradient_norm * last.gradient_norm / lowest
        }
        Some(_) => last.gradient_norm,
        None => 0.0,
    };
    budget.push(ErrorTerm {
        kind: TermKind::Numeric,
        minus: convergence + settings.energy_tolerance,
        plus: convergence + settings.energy_tolerance,
        basis: ConfidenceBasis::Heuristic,
        coverage: None,
        calibration: None,
        source: Some(
            "CASSCF orbital convergence: the energy tolerance plus half the squared gradient \
             norm over the lowest orbital curvature"
                .into(),
        ),
    });
    budget.omitted.push(
        "correlation outside the active space: CASSCF does not estimate it; a perturbative \
         correction or an active-space probe must supply this term"
            .into(),
    );
    budget
}
