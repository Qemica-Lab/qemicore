//! Internally contracted second-order perturbation theory on a
//! complete-active-space reference (CASPT2).
//!
//! The zeroth-order Hamiltonian is built from the spin-averaged generalised
//! Fock operator `F = Σ_pq f_pq E_pq` of the reference, projected so that the
//! reference is its eigenfunction:
//!
//! `H_0 = P_0 F P_0 + P_K F P_K + P_SD F P_SD + P_TQ… F P_TQ…`,
//!
//! with `P_0` the reference, `P_K` the rest of the active space, and `P_SD`
//! the first-order interacting space: the span of all `E_pq E_rs|0⟩` outside
//! the active space. The first-order function lives in `P_SD` and solves
//!
//! `P_SD (F − E_0) P_SD Ψ₁ = −P_SD H|0⟩`, `E_0 = ⟨0|F|0⟩`, `E_2 = ⟨0|H|Ψ₁⟩`.
//!
//! `F` is the full operator: its core–active and active–external elements
//! couple functions of different classes and are kept, so this is the theory
//! with the non-diagonal zeroth-order Hamiltonian, not its diagonal
//! approximation.
//!
//! # Two evaluations of one definition
//!
//! [`Evaluation::Factored`], the default, holds an internally contracted
//! function as its active part alone, takes the core and external labels
//! from the integrals and solves the first-order equations iteratively
//! (`mrpt/factored/caspt2.rs`): the total number of orbitals is bounded by
//! memory ([`orbital_ceiling`]), the active space by the determinant
//! ceiling of [`crate::casci`]. [`Evaluation::Frame`] holds every function
//! as a vector over determinants of all orbitals and diagonalises the
//! zeroth-order operator among them: at most [`super::FRAME_ORBITALS`]
//! orbitals, [`super::MAX_SUPPORT`] amplitudes and [`MAX_FUNCTIONS`]
//! functions. It is kept as the reference implementation; the two agree to
//! the convergence of the iteration wherever both run
//! (`tests/mrpt_caspt2_factored_agree.rs`).
//!
//! # The frame
//!
//! With explicit vectors. The internally contracted functions are built in
//! the determinant space and orthonormalised group by group
//! (`mrpt/contracted.rs`); functions of different groups are orthogonal
//! already. `F − E_0` is applied to each orthonormal function determinant by
//! determinant and projected back, giving the dense symmetric matrix `A` of
//! the zeroth-order operator on the first-order space, and `b` is the
//! projection of `H|0⟩`. `A` is diagonalised; with eigenvalues `Δ_k` and
//! `β = Qᵀb` the amplitudes are `c_k = −β_k g(Δ_k)` and the energy is the
//! Hylleraas functional of the *unshifted* operator,
//!
//! `E_2 = Σ_k 2 β_k c_k + Δ_k c_k²`,
//!
//! where `g(Δ) = 1/Δ` without a shift, giving `−Σ β_k²/Δ_k`;
//! `g(Δ) = 1/(Δ + ε)` with a real level shift, which makes the functional
//! the shifted energy with its first-order back-correction,
//! `Ẽ_2 − ε⟨Ψ̃₁|Ψ̃₁⟩`; and `g(Δ) = Δ/(Δ² + ε²)` with an imaginary shift, the
//! real part of the amplitudes of `(H_0 − E_0 + iε)Ψ₁ = −H|0⟩`.
//!
//! The eigenvalues `Δ_k` are the true denominators of the theory, so an
//! intruder state is visible directly: every coupled eigenvalue under
//! [`super::SMALL_DENOMINATOR`] is listed with what it contributes.
//!
//! # The factored evaluation
//!
//! The same `A`, `b` and functional, with `A` never formed. In semicanonical
//! orbitals `F` splits into a part that keeps every core hole and external
//! electron where it is — the diagonal core and external blocks and the
//! active block — and a part that moves one: the core–active,
//! active–external and core–external blocks. The first is the same matrix
//! for every set of labels of a class up to an orbital-energy shift, so it
//! is diagonalised once per class; the second connects each label set to
//! those with one label more or fewer through small tables built from
//! operator strings applied to the reference in the active space. `A` is
//! then a diagonal plus those tables, applied to a vector over all label
//! sets, and `A c = −b` is solved by preconditioned conjugate gradients.
//!
//! The second part cannot be left out. A converged CASSCF reference removes
//! only the core–external block — `f_ia` is a quarter of the orbital
//! gradient of that rotation — while `f_it` and `f_ta` are not gradients
//! and stay of the order of the active Fock elements. Measured on CASSCF
//! references converged to a gradient of `1e-8`: `|f_it|`, `|f_ta|` of
//! `0.31` and `0.34` Eh for H₂O/6-31G CAS(4,4), and leaving the two blocks
//! out moves the second-order energy by `−1.382e-3` Eh there, `+3.6e-5`
//! for LiH/6-31G CAS(2,2) and `+4.03e-4` for N₂/STO-3G CAS(6,6) — by both
//! evaluations alike — and the smallest denominator of the first from
//! `1.05` to `1.34` Eh.
//!
//! The shifts keep the frame's definitions. A real shift is added to the
//! operator solved and the functional of the unshifted operator is
//! evaluated at the amplitudes found. The imaginary shift is the real part
//! of the solution of the complex-shifted *coupled* equations,
//! `c = −A (A² + ε²)⁻¹ b`, obtained from `(A² + ε²) c = −A b`, whose
//! operator is positive whatever the spectrum of `A` — not the shift of the
//! diagonal denominators alone that block-diagonalising programs apply,
//! which is a different number.
//!
//! The spectrum of `A` is not available, so what the frame reads off it is
//! found otherwise. The smallest denominator the perturbation couples to —
//! the lowest eigenvalue of `A` whose eigenvector has a component on
//! `H|0⟩` above [`super::COUPLING_FLOOR`] — is computed by the Lanczos
//! iteration started from `H|0⟩`, which gives each Ritz value together
//! with its coupling, so that the frame's own criterion decides which
//! eigenvalues count and the lower eigenvalues of other symmetries, which
//! `A` has and roundoff would otherwise bring in, do not. A real-shifted
//! or unshifted calculation is refused on that denominator when it is not
//! positive, as in the frame, and a search direction of negative curvature
//! in the linear solve is the same refusal. Only that one denominator is
//! found, so the list of small denominators has at most one entry where
//! the frame lists up to [`LISTED_DENOMINATORS`]; and a state that couples
//! so weakly that it has not emerged when the lowest resolved one has
//! converged is not seen. [`run_report`] returns the iteration counts, the
//! residuals and the smallest *diagonal* denominator of each class beside
//! the result.
//!
//! # The IPEA shift
//!
//! [`Settings::ipea`], zero unless asked for, is the shift of Ghigo,
//! Malmqvist and Roos: a modification of the zeroth-order Hamiltonian
//! itself, added to the label-preserving part of `H_0 − E_0` before
//! anything else is done, by both evaluations alike (`mrpt/ipea.rs`, where
//! the definition is written out). Every denominator reported is then one
//! of the modified operator, and so is the Hylleraas functional: there is
//! nothing to correct back. The definition is tied to a set of generating
//! functions and to the quasi-canonical active orbitals, so — unlike
//! everything else here — the shifted energy is not invariant to a rotation
//! among active orbitals with degenerate Fock eigenvalues. No value is a
//! default: the published one is `0.25` Eh.
//!
//! # Regularisers of the diagonal denominators
//!
//! The diagonal denominators are the eigenvalues of the label-preserving
//! part of `H_0 − E_0` — the part that keeps every core hole and external
//! electron where it is — among the functions of one label set. A
//! [`Regulariser`] replaces each of them, `Δ`, in the equations solved:
//!
//! - [`Regulariser::Imaginary`], the imaginary shift of Forsberg and
//!   Malmqvist in the form block-diagonalising programs apply it,
//!   `Δ → Δ + ε²/Δ`;
//! - [`Regulariser::SigmaOne`] and [`Regulariser::SigmaTwo`], the `σ^p`
//!   regularisation of Battaglia, Fransén, Fdez. Galván and Lindh,
//!   `Δ → Δ / (1 − exp(−(|Δ|/ε)^p))`.
//!
//! The part of `H_0` that moves a label is left as it is, and the energy
//! reported is the Hylleraas functional of the operator without the
//! regulariser at the amplitudes found — the second-order energy with its
//! correction for the regulariser — with the uncorrected `⟨0|H|Ψ̃₁⟩` beside
//! it ([`Caspt2Result::shifted_correction`]). This is another number than
//! [`Shift::Imaginary`], which shifts the eigenvalues of the whole coupled
//! operator; the two coincide where the label-moving part vanishes. A
//! regulariser and a [`Shift`] are not combined. The regularised operator
//! need not be positive: the equations are solved whenever it is not
//! singular on what the perturbation couples to.
//!
//! # Several states
//!
//! [`run_multistate`] couples the lowest states of one spin through an
//! effective Hamiltonian: MS-, XMS- and XDW-CASPT2
//! (`mrpt/caspt2/multistate.rs`).
//!
//! # What is not here
//!
//! The energy is not exactly size-consistent — a property of the projected
//! `H_0`, not of either evaluation.
//!
//! # Invariance
//!
//! The first-order space and `F` do not depend on the choice of orbitals
//! within the core, active and external spaces, and neither does the energy,
//! up to the directions the overlap threshold discards. Both evaluations
//! rotate the correlated core and the external orbitals to semicanonical
//! form themselves; the orbitals supplied need not be.
//!
//! # Cost
//!
//! Factored, with `c` correlated core, `m` active and `v` external
//! orbitals: the integrals and active-space vectors of the factored
//! NEVPT2; per class the orthonormalisation of up to `m³` functions and
//! `O(m⁴)` operator strings per coupling table; per iteration `O(c²v²)`
//! label sets with a constant number of neighbours each; eight vectors of
//! the number of unknowns.
//!
//! In the frame, with `M` orthonormal functions: applying `F` to them,
//! `O(M L N n)` determinant operations for functions of `L` determinants; a
//! dense `M × M` eigendecomposition, `O(M³)`; and `32 M²` bytes.
//! [`MAX_FUNCTIONS`] bounds `M`.

use std::collections::BTreeMap;

use qemicore_common::schema::error_term::Budget;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg, workspace::Reservation};
use rayon::prelude::*;

use super::contracted::{self, Basis, Primitives};
use super::factored::caspt2 as factored;
use super::frame::{self, Frame, dot, internal, invalid, numeric, occupied, unsupported};
use super::ipea;
use super::{COUPLING_FLOOR, Class, OVERLAP_THRESHOLD, Reference, SMALL_DENOMINATOR, method_term};
use crate::{
    active::ActiveSpace,
    casci::{self, Sector, ladder},
};

mod multistate;

pub use multistate::{
    FOCK_DEGENERACY, MultiState, Variant, XDW_EXPONENT, run_multistate, run_multistate_from,
};

/// Ceiling on the internally contracted functions, counted before linear
/// dependence is removed: the dimension of the dense zeroth-order matrix.
pub const MAX_FUNCTIONS: usize = 4096;

/// Small denominators listed on a result, smallest first.
pub const LISTED_DENOMINATORS: usize = 10;

/// Largest asymmetry of the assembled zeroth-order matrix, relative to its
/// largest element, before the assembly is distrusted.
const SYMMETRY_TOLERANCE: f64 = 1e-9;

/// A level shift of the zeroth-order Hamiltonian, in Hartree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shift {
    /// No shift: the theory as defined.
    None,
    /// A real shift `ε` added to every denominator, with the energy
    /// back-corrected to first order in `ε`.
    Real(f64),
    /// An imaginary shift `iε`: denominators `Δ` become `Δ + ε²/Δ`, and the
    /// energy is the Hylleraas functional of the unshifted operator.
    Imaginary(f64),
}

/// A regulariser of the diagonal denominators: the eigenvalues `Δ` of the
/// label-preserving part of `H_0 − E_0` among the functions of one set of
/// core and external labels. Parameters in Hartree.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Regulariser {
    /// None: the theory as defined.
    #[default]
    None,
    /// The imaginary shift `iε` applied to the diagonal denominators,
    /// `Δ → Δ + ε²/Δ`: the form of block-diagonalising programs, and
    /// another number than [`Shift::Imaginary`].
    Imaginary(f64),
    /// `σ¹` regularisation with parameter `ε`:
    /// `Δ → Δ / (1 − exp(−|Δ|/ε))`.
    SigmaOne(f64),
    /// `σ²` regularisation with parameter `ε`:
    /// `Δ → Δ / (1 − exp(−Δ²/ε²))`.
    SigmaTwo(f64),
}

/// How the energy is evaluated. Both ways evaluate the same theory and
/// agree to the convergence of the factored iteration where both run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Evaluation {
    /// Determinant algebra in the active space only, the core and external
    /// labels carried by the integrals, and the first-order equations
    /// solved iteratively (`mrpt/factored/caspt2.rs`). The total number of
    /// orbitals is bounded by memory alone.
    #[default]
    Factored,
    /// Explicit vectors over determinants of all orbitals and one dense
    /// diagonalisation: the reference implementation, bounded by
    /// [`super::FRAME_ORBITALS`] orbitals, [`super::MAX_SUPPORT`] and
    /// [`MAX_FUNCTIONS`].
    Frame,
}

/// Default relative residual the factored evaluation converges the
/// first-order equations to.
pub const TOLERANCE: f64 = 1e-10;

/// Default ceiling on the conjugate-gradient iterations of the factored
/// evaluation's first-order equations.
pub const MAX_ITERATIONS: usize = 400;

/// Settings for a CASPT2 calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Core orbitals kept doubly occupied in the first-order space: the
    /// first this many of the partition's core list.
    pub frozen_core: usize,
    /// The level shift. Off unless asked for.
    pub shift: Shift,
    /// The IPEA shift of the zeroth-order Hamiltonian, in Hartree. Zero,
    /// the default, is the unmodified `H_0`.
    pub ipea: f64,
    /// The regulariser of the diagonal denominators. Off unless asked for,
    /// and not combined with a level shift.
    pub regulariser: Regulariser,
    /// Eigenvalue of the unit-diagonal overlap of a group's internally
    /// contracted functions below which a direction is discarded.
    pub overlap_threshold: f64,
    /// How the energy is evaluated.
    pub evaluation: Evaluation,
    /// Residual norm of the first-order equations, relative to the norm of
    /// their right-hand side, at which the factored evaluation stops. The
    /// energy's error is of second order in it; the split by class, the
    /// first-order norm and the reference weight are of first order. Not
    /// used by the frame, which solves by diagonalisation.
    pub tolerance: f64,
    /// Conjugate-gradient iterations after which the factored evaluation
    /// gives up on the first-order equations and returns the residual
    /// history in its error. Not used by the frame.
    pub max_iterations: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            frozen_core: 0,
            shift: Shift::None,
            ipea: 0.0,
            regulariser: Regulariser::None,
            overlap_threshold: OVERLAP_THRESHOLD,
            evaluation: Evaluation::Factored,
            tolerance: TOLERANCE,
            max_iterations: MAX_ITERATIONS,
        }
    }
}

/// One small eigenvalue of the zeroth-order operator on the first-order space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Denominator {
    /// The unshifted eigenvalue `Δ_k`, in Hartree.
    pub value: f64,
    /// What this eigenvector contributes to the reported energy.
    pub contribution: f64,
    /// The class holding most of the eigenvector.
    pub class: Class,
}

/// CASPT2 on one reference.
#[derive(Debug, Clone)]
pub struct Caspt2Result {
    /// Energy of the reference: electronic, the Hamiltonian's constant
    /// included once.
    pub reference_energy: f64,
    /// `E_0 = ⟨0|F|0⟩` over the correlated core and the active orbitals.
    pub zeroth_order_energy: f64,
    /// Second-order energy: the Hylleraas functional of the zeroth-order
    /// Hamiltonian without level shift or regulariser — the IPEA shift,
    /// which is part of `H_0`, included — at the amplitudes found. With a
    /// shift or a regulariser this is the corrected energy.
    pub correction: f64,
    /// `⟨0|H|Ψ̃₁⟩` at the amplitudes found: the second-order energy of the
    /// shifted or regularised equations before its correction. `None`
    /// without a shift and without a regulariser, where it is
    /// [`Self::correction`].
    pub shifted_correction: Option<f64>,
    /// Reference energy plus the correction; electronic.
    pub total: f64,
    /// The correction by class, in [`Class::ALL`] order. A function's
    /// class is that of its core and external indices; the coupling between
    /// classes is shared between them by the Hylleraas functional.
    pub classes: [f64; 8],
    /// The level shift used.
    pub shift: Shift,
    /// The regulariser of the diagonal denominators used.
    pub regulariser: Regulariser,
    /// IPEA shift of the zeroth-order Hamiltonian, in Hartree; zero for the
    /// unmodified one.
    pub ipea_shift: f64,
    /// Smallest eigenvalue of `H_0 − E_0` the perturbation couples to,
    /// without level shift or regulariser and with the IPEA shift, or
    /// `None` when the first-order space is empty.
    pub smallest_denominator: Option<f64>,
    /// Coupled eigenvalues under [`SMALL_DENOMINATOR`], smallest first, at
    /// most [`LISTED_DENOMINATORS`] of them. The factored evaluation finds
    /// the smallest coupled eigenvalue only, so there the list holds that
    /// one or nothing.
    pub small_denominators: Vec<Denominator>,
    /// `⟨Ψ₁|Ψ₁⟩` of the first-order function actually used.
    pub first_order_norm: f64,
    /// Weight of the reference in the normalised first-order wavefunction,
    /// `1 / (1 + ⟨Ψ₁|Ψ₁⟩)`.
    pub reference_weight: f64,
    /// Internally contracted functions listed.
    pub functions: usize,
    /// Orthonormal functions kept: the dimension of the equations.
    pub retained: usize,
    /// Functions discarded for negligible norm or linear dependence.
    pub discarded: usize,
    /// The overlap threshold used.
    pub overlap_threshold: f64,
    /// Core orbitals kept doubly occupied.
    pub frozen_core: usize,
    /// Determinant amplitudes in the first-order space; counted, not
    /// stored, by the factored evaluation.
    pub support: usize,
    /// `‖P_CAS H|0⟩ − E|0⟩‖` after the semicanonical rotation.
    pub reference_residual_norm: f64,
    /// Error budget.
    pub budget: Budget,
}

impl Caspt2Result {
    /// The method with the options that define its number.
    #[must_use]
    pub fn label(&self) -> String {
        let mut options = Vec::new();
        if self.ipea_shift != 0.0 {
            options.push(format!("IPEA shift {}", self.ipea_shift));
        }
        match self.shift {
            Shift::None => {}
            Shift::Real(shift) => options.push(format!("real shift {shift}")),
            Shift::Imaginary(shift) => options.push(format!("imaginary shift {shift}")),
        }
        match self.regulariser {
            Regulariser::None => {}
            Regulariser::Imaginary(shift) => {
                options.push(format!("diagonal imaginary shift {shift}"));
            }
            Regulariser::SigmaOne(parameter) => options.push(format!("sigma-1 {parameter}")),
            Regulariser::SigmaTwo(parameter) => options.push(format!("sigma-2 {parameter}")),
        }
        if options.is_empty() {
            "CASPT2".into()
        } else {
            format!("CASPT2 ({})", options.join(", "))
        }
    }

    /// Reference energy plus [`Self::shifted_correction`]: the total before
    /// the correction for the shift or regulariser, or `None` without
    /// either.
    #[must_use]
    pub fn shifted_total(&self) -> Option<f64> {
        self.shifted_correction
            .map(|correction| self.reference_energy + correction)
    }

    /// The smallest coupled denominator when it is under
    /// [`SMALL_DENOMINATOR`] — an intruder state, or close to one — and
    /// `None` otherwise.
    #[must_use]
    pub fn intruder(&self) -> Option<f64> {
        self.smallest_denominator
            .filter(|&value| value < SMALL_DENOMINATOR)
    }
}

/// What the two iterations of the factored evaluation did.
#[derive(Debug, Clone, PartialEq)]
pub struct Solve {
    /// Unknowns of the first-order equations: the functions kept, over
    /// every set of core and external labels.
    pub unknowns: usize,
    /// Conjugate-gradient iterations of the first-order equations.
    pub iterations: usize,
    /// Residual norm of the equations at the amplitudes used, relative to
    /// the norm of the right-hand side, recomputed from the amplitudes.
    pub residual: f64,
    /// The tolerance it was converged to.
    pub tolerance: f64,
    /// The relative residual after each iteration, the starting one first.
    pub history: Vec<f64>,
    /// Lanczos steps of the search for the smallest denominator; zero when
    /// the perturbation couples to nothing.
    pub denominator_iterations: usize,
    /// `‖(H_0 − E_0)v − Δv‖` of the Ritz vector the smallest denominator
    /// belongs to.
    pub denominator_residual: f64,
    /// By class, in [`Class::ALL`] order: the smallest *diagonal*
    /// denominator — an eigenvalue of the label-preserving part of
    /// `H_0 − E_0` within one set of labels, the quantity
    /// block-diagonalising programs print — among the functions `H|0⟩` has
    /// a component on, or `None` when the class has none. It is another
    /// quantity than the coupled denominator of
    /// [`Caspt2Result::smallest_denominator`], and may lie on either side
    /// of it.
    pub diagonal_denominators: [Option<f64>; 8],
}

/// A CASPT2 result with how it was obtained.
#[derive(Debug, Clone)]
pub struct Report {
    /// The energy and everything reported with it.
    pub result: Caspt2Result,
    /// The evaluation that produced it.
    pub evaluation: Evaluation,
    /// The iterations, for the factored evaluation; `None` for the frame,
    /// which iterates nothing.
    pub solve: Option<Solve>,
}

pub(super) fn check_settings(settings: &Settings) -> Result<()> {
    if !(settings.overlap_threshold > 0.0 && settings.overlap_threshold < 1.0) {
        return Err(invalid(
            "corr.mrpt.caspt2.overlap_threshold",
            format!(
                "the overlap threshold must lie strictly between 0 and 1, not {}",
                settings.overlap_threshold
            ),
        ));
    }
    if let Shift::Real(shift) | Shift::Imaginary(shift) = settings.shift
        && !(shift.is_finite() && shift > 0.0)
    {
        return Err(invalid(
            "corr.mrpt.caspt2.shift",
            format!("a level shift must be positive and finite, not {shift}; use Shift::None"),
        ));
    }
    if !(settings.ipea.is_finite() && settings.ipea >= 0.0) {
        return Err(invalid(
            "corr.mrpt.caspt2.ipea",
            format!(
                "the IPEA shift must be finite and not negative, not {}; zero is the unmodified \
                 zeroth-order Hamiltonian",
                settings.ipea
            ),
        ));
    }
    if let Regulariser::Imaginary(value)
    | Regulariser::SigmaOne(value)
    | Regulariser::SigmaTwo(value) = settings.regulariser
    {
        if !(value.is_finite() && value > 0.0) {
            return Err(invalid(
                "corr.mrpt.caspt2.regulariser",
                format!(
                    "a regulariser's parameter must be positive and finite, not {value}; use \
                     Regulariser::None"
                ),
            ));
        }
        if settings.shift != Shift::None {
            return Err(invalid(
                "corr.mrpt.caspt2.regulariser",
                "a regulariser of the diagonal denominators is not combined with a level shift: \
                 ask for one of them"
                    .into(),
            ));
        }
    }
    if settings.evaluation == Evaluation::Factored {
        if !(settings.tolerance > 0.0 && settings.tolerance < 1.0) {
            return Err(invalid(
                "corr.mrpt.caspt2.tolerance",
                format!(
                    "the residual tolerance must lie strictly between 0 and 1, not {}",
                    settings.tolerance
                ),
            ));
        }
        if settings.max_iterations == 0 {
            return Err(invalid(
                "corr.mrpt.caspt2.max_iterations",
                "at least one iteration must be allowed".into(),
            ));
        }
    }
    Ok(())
}

fn checked_shape(
    orbitals: usize,
    space: &ActiveSpace,
    sector: Sector,
    settings: &Settings,
) -> Result<frame::Shape> {
    check_settings(settings)?;
    let shape = frame::shape(orbitals, space, sector, settings.frozen_core)?;
    if shape.functions > MAX_FUNCTIONS {
        return Err(unsupported(format!(
            "CASPT2 over {} internally contracted functions; the dense zeroth-order matrix \
             holds at most {MAX_FUNCTIONS}",
            shape.functions
        )));
    }
    Ok(shape)
}

fn extra_bytes(shape: &frame::Shape, settings: &Settings) -> u64 {
    let functions = shape.functions as u64;
    let d = shape.largest_sector() as u64;
    let n = shape.layout.orbitals as u64;
    let length = 6 * d;
    // Four square matrices; every group's functions twice over (as listed
    // and orthonormal); the single excitations of the reference; and per
    // worker the image of one function under F.
    let mut bytes = 32 * functions * functions
        + 24 * functions * length
        + 32 * n * n * d
        + rayon::current_num_threads() as u64 * 8 * 2 * n * length;
    if settings.ipea != 0.0 {
        // Per worker, one group's functions as listed and as generating
        // functions, the generators' coefficients and four matrices among
        // them; and every group's shift matrix.
        bytes += rayon::current_num_threads() as u64
            * (16 * functions * length + 40 * functions * functions)
            + 8 * functions * functions;
    }
    if settings.regulariser != Regulariser::None {
        // The operator kept beside its regularised copy, and the latter's
        // eigenvectors with the solver's own copy.
        bytes += 32 * functions * functions;
    }
    bytes
}

/// Peak memory admission of [`run`], in bytes.
///
/// For the factored evaluation: the retained integrals, `8(m+v)²(c+m)²`
/// bytes for `c` correlated core, `m` active and `v` external orbitals and
/// as much again while they are rotated; every reached sector's dense
/// active Hamiltonian; the active-space vectors, kept functions and
/// coupling tables of each class; and ten vectors of the number of
/// unknowns, which grows as `c²v²`. The caller's full integral array is
/// not counted.
///
/// For the frame: what the frame keeps, the larger nested workspace, four
/// dense matrices of the [`MAX_FUNCTIONS`]-bounded dimension, the
/// contracted functions, and one function's image per worker thread.
///
/// Either figure depends on the size of the thread pool it is called in.
///
/// # Errors
/// The refusals of [`run`] that depend on the shape alone.
pub fn workspace_bytes(
    orbitals: usize,
    space: &ActiveSpace,
    sector: Sector,
    settings: &Settings,
) -> Result<u64> {
    if settings.evaluation == Evaluation::Factored {
        check_settings(settings)?;
        return factored::workspace_bytes(orbitals, space, sector, settings);
    }
    let shape = checked_shape(orbitals, space, sector, settings)?;
    Ok(shape.frame_bytes(space, sector)? + extra_bytes(&shape, settings))
}

/// The largest total number of orbitals [`run`] admits within
/// `memory_bytes` for this partition, sector and settings: the largest
/// `orbitals` for which [`workspace_bytes`] succeeds and fits.
///
/// For the factored evaluation this is where the ceiling on the total
/// number of orbitals comes from — the memory of the retained integrals
/// and of the amplitude vectors — and not from the width of a determinant;
/// for the frame it cannot exceed [`super::FRAME_ORBITALS`]. The caller's
/// own full integral array, `8n⁴` bytes, is not part of the figure and is
/// usually the tighter limit.
///
/// # Errors
/// The refusals of [`workspace_bytes`] for the smallest problem the
/// partition allows, with every orbital it names and no other;
/// [`qemicore_common::QError::MemoryExceeded`] when that problem already
/// exceeds `memory_bytes`.
pub fn orbital_ceiling(
    memory_bytes: u64,
    space: &ActiveSpace,
    sector: Sector,
    settings: &Settings,
) -> Result<usize> {
    let named = |list: &[usize]| list.iter().map(|&p| p + 1).max().unwrap_or(0);
    let smallest = named(&space.core)
        .max(named(&space.active))
        .max(space.core.len() + space.active.len());
    let need = workspace_bytes(smallest, space, sector, settings)?;
    if need > memory_bytes {
        return Err(qemicore_common::QError::MemoryExceeded {
            requested_bytes: need,
            available_bytes: memory_bytes,
        });
    }
    let fits = |orbitals: usize| {
        workspace_bytes(orbitals, space, sector, settings).is_ok_and(|bytes| bytes <= memory_bytes)
    };
    // The admission never falls as orbitals are added, so the ceiling is
    // bracketed by doubling and found by bisection.
    let (mut inside, mut outside) = (smallest, smallest.max(1));
    while fits(outside) {
        inside = outside;
        let Some(next) = outside.checked_mul(2) else {
            return Ok(inside);
        };
        outside = next;
    }
    while outside - inside > 1 {
        let middle = inside + (outside - inside) / 2;
        if fits(middle) {
            inside = middle;
        } else {
            outside = middle;
        }
    }
    Ok(inside)
}

/// The first-order space: every group's orthonormal functions and where
/// each sits in the equations.
struct Space<'f, 'c> {
    frame: &'f Frame<'c>,
    bases: Vec<Basis>,
    /// First row of each group.
    starts: Vec<usize>,
    /// `(group, function)` of each row.
    rows: Vec<(usize, usize)>,
    /// For each orbital, the others `F` connects it to.
    partners: Vec<Vec<usize>>,
    /// `Σ_tu f_tu γ_tu`.
    active_expectation: f64,
}

impl Space<'_, '_> {
    /// Column `row` of `⟨Ω_μ|F − E_0|Ω_ν⟩`.
    fn column(&self, row: usize, out: &mut [f64]) {
        let frame = self.frame;
        let layout = frame.layout;
        let fock = &frame.fock;
        let (own, function) = self.rows[row];
        let group = &frame.groups[own];
        let x = self.bases[own].vector(function);
        let mut images: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        images.insert(own, vec![0.0; group.span.len()]);
        for block in &frame.blocks[group.blocks.clone()] {
            let local = block.offset - group.span.start;
            for (at, state) in frame.states(block).enumerate() {
                let amplitude = x[local + at];
                if amplitude == 0.0 {
                    continue;
                }
                let mut diagonal = group.shift - self.active_expectation;
                for q in occupied(state & layout.active_mask()) {
                    diagonal += fock.get(q / 2, q / 2);
                }
                images.get_mut(&own).expect("inserted")[local + at] += diagonal * amplitude;
                for q in occupied(state) {
                    let from = q / 2;
                    if from < layout.frozen {
                        continue;
                    }
                    let (without, first) = ladder(state, q, false).expect("occupied");
                    for &to in &self.partners[from] {
                        let Some((target, second)) = ladder(without, 2 * to + q % 2, true) else {
                            continue;
                        };
                        // Outside the first-order space: projected away.
                        let Some((reached, position)) = frame.locate(target) else {
                            continue;
                        };
                        let other = frame.block_group[reached];
                        let span = &frame.groups[other].span;
                        images.entry(other).or_insert_with(|| vec![0.0; span.len()])
                            [position - span.start] +=
                            first * second * fock.get(to, from) * amplitude;
                    }
                }
            }
        }
        for (other, image) in images {
            let basis = &self.bases[other];
            for k in 0..basis.kept {
                out[self.starts[other] + k] = dot(basis.vector(k), &image);
            }
        }
    }
}

/// CASPT2 second-order energy of a reference.
///
/// The reference is the lowest state of `reference.sector` in the supplied
/// orbitals, solved here from the supplied integrals; for the orbitals of a
/// converged CASSCF ([`Reference::from_casscf`]) it is the CASSCF state.
/// Orbitals that are not optimised are accepted too — the single
/// excitations are part of the first-order space.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for a malformed Hamiltonian,
/// partition or sector, more frozen orbitals than core orbitals, an overlap
/// threshold outside `(0, 1)`, a shift or a regulariser's parameter that is
/// not positive and finite, a regulariser together with a shift, an IPEA
/// shift that is negative or not finite and, for the factored evaluation,
/// a tolerance outside `(0, 1)` or no iteration allowed;
/// [`qemicore_common::QError::Unsupported`] above the determinant ceiling of
/// [`crate::casci`] for the reference or any sector with up to two electrons
/// added or removed;
/// [`qemicore_common::QError::MemoryExceeded`] when [`workspace_bytes`] does
/// not fit the budget; [`qemicore_common::QError::Numeric`] when the rotated
/// reference fails [`super::REFERENCE_TOLERANCE`], when — without an
/// imaginary shift and without a regulariser — a state the perturbation
/// couples to has a denominator that is not positive after the real shift,
/// which is an intruder state no finite energy can be assigned to, and —
/// with a regulariser — when a diagonal denominator is zero or the
/// regularised operator is singular on a state the perturbation couples
/// to; and
/// [`qemicore_common::QError::Cancelled`] on cancellation.
///
/// The frame also refuses more than [`super::FRAME_ORBITALS`] orbitals
/// (`InvalidInput`), more than [`MAX_FUNCTIONS`] internally contracted
/// functions and more than [`super::MAX_SUPPORT`] amplitudes
/// (`Unsupported`). The factored evaluation also returns
/// [`qemicore_common::QError::Numeric`] when the first-order equations have
/// not reached [`Settings::tolerance`] after [`Settings::max_iterations`]
/// iterations, with the residual history in the message, and when the
/// Lanczos search for the smallest denominator does not converge.
pub fn run(ctx: &Ctx, reference: &Reference<'_>, settings: &Settings) -> Result<Caspt2Result> {
    run_report(ctx, reference, settings).map(|report| report.result)
}

/// [`run`], with the evaluation used and, for the factored one, what its
/// iterations did.
///
/// # Errors
/// As [`run`].
pub fn run_report(ctx: &Ctx, reference: &Reference<'_>, settings: &Settings) -> Result<Report> {
    run_report_root(ctx, reference, casci::Root::Lowest, settings)
}

/// [`run_report`] on the state `root` names instead of the lowest state of
/// the sector: state-specific CASPT2 on an excited state, the generalised
/// Fock operator and the semicanonical orbitals built from that state's own
/// density — what each state of a state-averaged CASSCF is corrected by
/// ([`super::run_states`]).
///
/// # Errors
/// As [`run`], and the refusals of [`casci::solve`] for `root`.
pub fn run_report_root(
    ctx: &Ctx,
    reference: &Reference<'_>,
    root: casci::Root,
    settings: &Settings,
) -> Result<Report> {
    let ctx = ctx.child("corr/mrpt/caspt2");
    ctx.check_cancelled()?;
    match settings.evaluation {
        Evaluation::Factored => {
            check_settings(settings)?;
            let (result, solve) = factored::evaluate(&ctx, reference, settings, true, root)?;
            Ok(Report {
                result,
                evaluation: Evaluation::Factored,
                solve: Some(solve),
            })
        }
        Evaluation::Frame => Ok(Report {
            result: in_frame(&ctx, reference, settings, true, root)?,
            evaluation: Evaluation::Frame,
            solve: None,
        }),
    }
}

/// What [`block_diagonal`] returns: deliberately not a [`Caspt2Result`].
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq)]
pub struct BlockDiagonal {
    /// Second-order energy of the truncated zeroth-order Hamiltonian.
    pub correction: f64,
    /// The same by class, in [`Class::ALL`] order.
    pub classes: [f64; 8],
    /// `⟨Ψ₁|Ψ₁⟩`.
    pub first_order_norm: f64,
    /// Smallest denominator the perturbation couples to.
    pub smallest_denominator: Option<f64>,
}

/// The second-order energy with the core–active, active–external and
/// core–external blocks of the Fock operator left out of the zeroth-order
/// Hamiltonian, by either evaluation.
///
/// This is not CASPT2 and not a method of this crate: without those blocks
/// the equations separate by set of core and external labels, and the
/// energy moves by up to a millihartree. It exists so that the tests can
/// compare the two evaluations with the coupling between label sets
/// switched off in both, and so measure what that coupling contributes in
/// each separately.
///
/// # Errors
/// As [`run`].
#[doc(hidden)]
pub fn block_diagonal(
    ctx: &Ctx,
    reference: &Reference<'_>,
    settings: &Settings,
) -> Result<BlockDiagonal> {
    let ctx = ctx.child("corr/mrpt/caspt2");
    ctx.check_cancelled()?;
    let result = match settings.evaluation {
        Evaluation::Factored => {
            check_settings(settings)?;
            factored::evaluate(&ctx, reference, settings, false, casci::Root::Lowest)?.0
        }
        Evaluation::Frame => in_frame(&ctx, reference, settings, false, casci::Root::Lowest)?,
    };
    Ok(BlockDiagonal {
        correction: result.correction,
        classes: result.classes,
        first_order_norm: result.first_order_norm,
        smallest_denominator: result.smallest_denominator,
    })
}

/// The amplitudes of the regularised equations among the orthonormal
/// functions: `matrix` with each group's diagonal block — the
/// label-preserving part of the operator, whose eigenvalues are the
/// diagonal denominators — replaced by its regularised function, solved by
/// diagonalisation. `starts` is the first row of each group.
fn regularised_amplitudes(
    ctx: &Ctx,
    matrix: &Matrix<f64>,
    starts: &[usize],
    coupling: &[f64],
    regulariser: Regulariser,
    floor: f64,
) -> Result<Vec<f64>> {
    let size = matrix.rows();
    let mut operator = matrix.clone();
    for (group, &start) in starts.iter().enumerate() {
        ctx.check_cancelled()?;
        let end = starts.get(group + 1).copied().unwrap_or(size);
        let kept = end - start;
        if kept == 0 {
            continue;
        }
        let mut block = Matrix::square(kept);
        for j in 0..kept {
            for k in 0..kept {
                block.set(j, k, matrix.get(start + j, start + k));
            }
        }
        let (denominators, rotation) = linalg::eigh(ctx, &block)?;
        let changes: Vec<f64> = denominators
            .iter()
            .map(|&value| Ok(ipea::regularised(regulariser, value)? - value))
            .collect::<Result<_>>()?;
        for j in 0..kept {
            for k in 0..=j {
                let mut value = 0.0;
                for (l, &change) in changes.iter().enumerate() {
                    value += rotation.get(j, l) * change * rotation.get(k, l);
                }
                let (row, column) = (start + j, start + k);
                operator.set(row, column, operator.get(row, column) + value);
                if j != k {
                    operator.set(column, row, operator.get(column, row) + value);
                }
            }
        }
    }
    let (values, vectors) = linalg::eigh(ctx, &operator)?;
    drop(operator);
    let mut amplitudes = vec![0.0; size];
    for (k, &value) in values.iter().enumerate() {
        let beta = dot(vectors.column(k), coupling);
        if value == 0.0 {
            if beta * beta > floor {
                return Err(numeric(
                    "corr/mrpt/caspt2",
                    "the regularised zeroth-order operator is singular on a state the \
                     perturbation couples to"
                        .into(),
                ));
            }
            continue;
        }
        let factor = -beta / value;
        for (amplitude, &component) in amplitudes.iter_mut().zip(vectors.column(k)) {
            *amplitude += factor * component;
        }
    }
    Ok(amplitudes)
}

/// The frame evaluation. Without `coupled` only the active–active block of
/// the Fock operator connects determinants; see [`block_diagonal`].
fn in_frame(
    ctx: &Ctx,
    reference: &Reference<'_>,
    settings: &Settings,
    coupled: bool,
    root: casci::Root,
) -> Result<Caspt2Result> {
    let orbitals = reference.hamiltonian.one_body.rows();
    let shape = checked_shape(orbitals, reference.space, reference.sector, settings)?;
    let extra = extra_bytes(&shape, settings);
    ctx.memory()
        .check(shape.frame_bytes(reference.space, reference.sector)? + extra)?;
    let _extra = Reservation::new(ctx, extra)?;
    let frame = frame::build(ctx, reference, settings.frozen_core, root)?;
    on_frame(ctx, &frame, shape.functions, settings, coupled, &[]).map(|(result, _)| result)
}

/// CASPT2 on an assembled frame, whose shape lists `listed` functions, and
/// `⟨I|H|Ψ₁⟩` for each vector `P H|I⟩` of `actions`
/// ([`frame::Built::action`]) at the amplitudes found — what a multi-state
/// treatment couples the frame's reference to another through.
#[allow(
    clippy::too_many_lines,
    reason = "assembly, solution and the report of one linear problem read in order"
)]
fn on_frame(
    ctx: &Ctx,
    frame: &Frame<'_>,
    listed: usize,
    settings: &Settings,
    coupled: bool,
    actions: &[Vec<f64>],
) -> Result<(Caspt2Result, Vec<f64>)> {
    let layout = frame.layout;

    let active = layout.active_range();
    let canonical = if settings.ipea == 0.0 {
        None
    } else {
        let mut block = Matrix::square(layout.active);
        for (t, p) in active.clone().enumerate() {
            for (u, q) in active.clone().enumerate() {
                block.set(t, u, frame.fock.get(p, q));
            }
        }
        Some(ipea::Canonical::new(
            ctx,
            &block,
            &frame.density,
            settings.ipea,
        )?)
    };
    let primitives = Primitives::new(ctx, frame)?;
    let bases: Vec<Basis> = frame
        .groups
        .par_iter()
        .map(|group| {
            contracted::basis(
                ctx,
                frame,
                &primitives,
                group,
                settings.overlap_threshold,
                canonical.as_ref(),
            )
        })
        .collect::<Result<_>>()?;
    drop(primitives);
    let functions: usize = bases.iter().map(|basis| basis.generated).sum();
    // Groups with no reachable determinant list nothing, so the table can
    // only fall short of the count the ceiling was checked against.
    if functions > listed {
        return Err(internal("the function table exceeds its count"));
    }
    let mut starts = Vec::with_capacity(bases.len());
    let mut rows = Vec::new();
    for (group, basis) in bases.iter().enumerate() {
        starts.push(rows.len());
        rows.extend((0..basis.kept).map(|k| (group, k)));
    }
    let size = rows.len();

    let mut active_expectation = 0.0;
    for (t, p) in active.clone().enumerate() {
        for (u, q) in active.clone().enumerate() {
            active_expectation += frame.fock.get(p, q) * frame.density.get(t, u);
        }
    }
    let mut zeroth_order_energy = active_expectation;
    for i in layout.frozen..layout.core {
        zeroth_order_energy += 2.0 * frame.fock.get(i, i);
    }
    let partners: Vec<Vec<usize>> = (0..layout.orbitals)
        .map(|from| {
            (layout.frozen..layout.orbitals)
                .filter(|&to| to != from && frame.fock.get(to, from) != 0.0)
                .filter(|to| coupled || (active.contains(to) && active.contains(&from)))
                .collect()
        })
        .collect();
    let space = Space {
        frame,
        bases,
        starts,
        rows,
        partners,
        active_expectation,
    };

    // One column per function, each written by one worker into its own
    // stretch of the matrix.
    let mut elements = vec![0.0; size * size];
    if size > 0 {
        elements
            .par_chunks_mut(size)
            .enumerate()
            .try_for_each(|(row, column)| -> Result<()> {
                ctx.check_cancelled()?;
                space.column(row, column);
                Ok(())
            })?;
    }
    let mut matrix = Matrix::from_col_major(size, size, elements)?;
    let scale = matrix.max_abs();
    for j in 0..size {
        for k in 0..j {
            let (upper, lower) = (matrix.get(k, j), matrix.get(j, k));
            if (upper - lower).abs() > SYMMETRY_TOLERANCE * scale {
                return Err(internal("the zeroth-order matrix is not symmetric"));
            }
            let mean = 0.5 * (upper + lower);
            matrix.set(j, k, mean);
            matrix.set(k, j, mean);
        }
    }
    // The IPEA shift: part of the zeroth-order operator from here on.
    for (basis, &start) in space.bases.iter().zip(&space.starts) {
        if let Some(shift) = &basis.ipea {
            for j in 0..basis.kept {
                for k in 0..basis.kept {
                    let (row, column) = (start + j, start + k);
                    matrix.set(row, column, matrix.get(row, column) + shift.get(j, k));
                }
            }
        }
    }
    let coupling: Vec<f64> = space
        .rows
        .iter()
        .map(|&(group, k)| {
            dot(
                space.bases[group].vector(k),
                &frame.interaction[frame.groups[group].span.clone()],
            )
        })
        .collect();

    let (values, vectors) = if size > 0 {
        linalg::eigh(ctx, &matrix)?
    } else {
        (Vec::new(), Matrix::square(0))
    };
    let floor = COUPLING_FLOOR * frame.interaction_norm;
    // With a regulariser: the amplitudes of the regularised equations, in
    // the eigenvectors of the operator without it.
    let regularised = if settings.regulariser == Regulariser::None || size == 0 {
        None
    } else {
        let found = regularised_amplitudes(
            ctx,
            &matrix,
            &space.starts,
            &coupling,
            settings.regulariser,
            floor,
        )?;
        Some(
            (0..size)
                .map(|k| dot(vectors.column(k), &found))
                .collect::<Vec<f64>>(),
        )
    };
    drop(matrix);
    let mut amplitudes = vec![0.0; size];
    let mut correction = 0.0;
    let mut shifted_correction = 0.0;
    let mut first_order_norm = 0.0;
    let mut smallest = f64::INFINITY;
    let mut small = Vec::new();
    for k in 0..size {
        let value = values[k];
        let beta = dot(vectors.column(k), &coupling);
        let coupled = beta * beta > floor;
        let response = match settings.shift {
            _ if regularised.is_some() => 0.0,
            Shift::Imaginary(shift) => value / (value * value + shift * shift),
            Shift::None | Shift::Real(_) => {
                let shifted = match settings.shift {
                    Shift::Real(shift) => value + shift,
                    _ => value,
                };
                if shifted > 0.0 {
                    shifted.recip()
                } else if coupled {
                    return Err(numeric(
                        "corr/mrpt/caspt2",
                        format!(
                            "intruder state: a state of the first-order space the perturbation \
                             couples to has denominator {value:.3e} Eh, not positive after the \
                             shift; use a larger real shift or an imaginary one"
                        ),
                    ));
                } else {
                    0.0
                }
            }
        };
        let amplitude = match &regularised {
            Some(found) => found[k],
            None => -beta * response,
        };
        let contribution = 2.0 * beta * amplitude + value * amplitude * amplitude;
        amplitudes[k] = amplitude;
        correction += contribution;
        shifted_correction += beta * amplitude;
        first_order_norm += amplitude * amplitude;
        if coupled {
            smallest = smallest.min(value);
            if value < SMALL_DENOMINATOR {
                small.push((k, value, contribution));
            }
        }
    }

    // Back in the function basis, where each row has a class.
    let mut classes = [0.0; 8];
    let mut function_amplitudes = vec![0.0; size];
    let mut function_images = vec![0.0; size];
    for k in 0..size {
        ctx.check_cancelled()?;
        let (amplitude, image) = (amplitudes[k], values[k] * amplitudes[k]);
        for (row, &component) in vectors.column(k).iter().enumerate() {
            function_amplitudes[row] += component * amplitude;
            function_images[row] += component * image;
        }
    }
    let class_of = |row: usize| frame.groups[space.rows[row].0].class;
    for row in 0..size {
        classes[class_of(row).index()] += 2.0 * coupling[row] * function_amplitudes[row]
            + function_amplitudes[row] * function_images[row];
    }
    let couplings: Vec<f64> = actions
        .iter()
        .map(|action| {
            space.rows.iter().zip(&function_amplitudes).fold(
                0.0,
                |sum, (&(group, k), &amplitude)| {
                    sum + amplitude
                        * dot(
                            space.bases[group].vector(k),
                            &action[frame.groups[group].span.clone()],
                        )
                },
            )
        })
        .collect();
    small.sort_by(|a, b| a.1.total_cmp(&b.1));
    small.truncate(LISTED_DENOMINATORS);
    let small_denominators = small
        .into_iter()
        .map(|(k, value, contribution)| {
            let mut weights = [0.0; 8];
            for (row, &component) in vectors.column(k).iter().enumerate() {
                weights[class_of(row).index()] += component * component;
            }
            let heaviest = (0..8)
                .max_by(|&a, &b| weights[a].total_cmp(&weights[b]))
                .unwrap_or(0);
            Denominator {
                value,
                contribution,
                class: Class::ALL[heaviest],
            }
        })
        .collect();

    let total = frame.reference_energy + correction;
    if !total.is_finite() || !first_order_norm.is_finite() {
        return Err(numeric(
            "corr/mrpt/caspt2",
            "nonfinite second-order energy".into(),
        ));
    }
    let mut budget = Budget::new();
    budget.push(method_term("CASPT2", correction));
    ctx.check_cancelled()?;
    let result = Caspt2Result {
        reference_energy: frame.reference_energy,
        zeroth_order_energy,
        correction,
        total,
        classes,
        shifted_correction: (settings.shift != Shift::None
            || settings.regulariser != Regulariser::None)
            .then_some(shifted_correction),
        shift: settings.shift,
        regulariser: settings.regulariser,
        ipea_shift: settings.ipea,
        smallest_denominator: smallest.is_finite().then_some(smallest),
        small_denominators,
        first_order_norm,
        reference_weight: 1.0 / (1.0 + first_order_norm),
        functions,
        retained: size,
        discarded: functions - size,
        overlap_threshold: settings.overlap_threshold,
        frozen_core: settings.frozen_core,
        support: frame.support(),
        reference_residual_norm: frame.residual,
        budget,
    };
    Ok((result, couplings))
}
