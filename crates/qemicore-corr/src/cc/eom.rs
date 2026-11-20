//! Equation-of-motion coupled cluster for excitation energies: EOM-EE-CCSD
//! on a closed-shell CCSD ground state, singlets and triplets, with
//! oscillator strengths for the singlets.
//!
//! # The model
//!
//! With converged ground-state amplitudes `T = T₁ + T₂`, the excited states
//! are the eigenvectors of the similarity-transformed Hamiltonian
//! `H̄ = e^{−T} H e^{T}` in the space of the reference determinant and its
//! single and double excitations (Stanton and Bartlett):
//!
//! ```text
//! H̄ R_n = E_n R_n,    R_n = r₀ + R₁ + R₂,    ω_n = E_n − E_CCSD
//! ```
//!
//! `H̄` is not Hermitian. Its eigenvalues are real for almost every molecule
//! and geometry but need not be, and it has separate left eigenvectors,
//! `L_n H̄ = E_n L_n`, which are what a transition property needs. The
//! reference column of `H̄` is the amplitude equations and vanishes below
//! its first element, so the excited-state problem is solved in the singles
//! and doubles alone — `⟨μ|[H̄, R]|Φ⟩ = ω r_μ` — and `r₀` follows from the
//! solution: `r₀ = ⟨Φ|[H̄, R]|Φ⟩ / ω`.
//!
//! For two correlated electrons singles and doubles are every excitation
//! there is, and the excitation energies are those of full configuration
//! interaction. For more electrons the model is accurate for states
//! dominated by single excitations and poor for states of double-excitation
//! character, whose correlation needs the triples it does not have; each
//! state reports its singles weight so that the second kind can be seen.
//!
//! # How it is solved
//!
//! The product `H̄ R` is evaluated over spin orbitals as the Jacobian of the
//! amplitude equations (`hbar`), restricted to one spin at a time through a
//! spin-adapted parametrisation over spatial orbitals (`sector`), and the
//! lowest roots of each spin are found by a non-symmetric Davidson
//! iteration (`davidson`): guess vectors from configuration interaction
//! singles, computed here, completed by unit doubles when more are asked
//! for; a preconditioner of orbital-energy differences — the Fock diagonals
//! `ε_a − ε_i` and `ε_a + ε_b − ε_i − ε_j` standing in for the diagonal of
//! `H̄`; and convergence on the residual norm together with the change of
//! the eigenvalue. The roots returned are the lowest of the subspace the
//! iteration built, without overlap following: a state the guesses and
//! their corrections never reach — one of another spatial symmetry than
//! every guess, say — is not found, and asking for more roots is how it is.
//!
//! The amplitudes are not taken on trust. Their correlation energy is
//! recomputed on the supplied reference, and the residual of the amplitude
//! equations is re-evaluated with the same code that builds `H̄`; amplitudes
//! that are not converged, or belong to another calculation, are refused.
//!
//! # Transition properties
//!
//! When the dipole integrals are supplied, each singlet also gets its left
//! eigenvector, biorthonormalised to `⟨L_m|R_n⟩ = δ_mn`, and the ground
//! state its left vector `⟨Φ|(1 + Λ)` from the Λ equations `Λ·H̄ = −η`. The
//! oscillator strength is the coupled-cluster one (Stanton and Bartlett),
//!
//! ```text
//! f_n = (2/3) ω_n Σ_k ⟨Φ|(1+Λ) μ̄_k R_n|Φ⟩ ⟨Φ|L_n μ̄_k|Φ⟩
//! ```
//!
//! with `μ̄ = e^{−T} μ e^{T}`. The two factors are not complex conjugates of
//! one another — only their product is a physical quantity — and both are
//! reported. Triplets are not given one: without spin–orbit coupling the
//! transition from a singlet ground state is forbidden and nothing is
//! computed for it.
//!
//! # Limits, stated plainly
//!
//! Everything is dense and over spin orbitals. For a closed shell that
//! stores and multiplies zeros a spin-adapted implementation would not —
//! up to 16× its storage and 64× its arithmetic — which is why the ceiling
//! here, [`MAX_CORRELATED_ORBITALS`], is half the ground-state one. It
//! buys equations that are identical for singlets and triplets and are
//! verified term by term against the operator definition. The singlet
//! excitation energies without that ceiling, from three-index factors and
//! in the closed-shell coordinates, are [`factorized`].
//!
//! The oscillator strengths are those of EOM-CC, not of coupled-cluster
//! linear response: the excitation energies of the two theories are the
//! same and size-intensive, but an EOM-CC transition moment is not
//! strictly size-intensive, and the response theory's extra term that
//! makes it so is not evaluated here.
//!
//! Ionised and electron-attached states (EOM-IP, EOM-EA), open-shell
//! references, excited-state gradients and properties other than the dipole
//! transition moment are not here.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::units::HARTREE_PER_EV;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;

use super::Reference;
use super::ccsd::CcsdResult;
use super::system::{self, Shape, System};
use super::tensor::Tensor;
use super::triples::AMPLITUDE_CONSISTENCY;
use crate::ao2mo;

mod davidson;
pub mod factorized;
mod hbar;
mod schur;
mod sector;
mod sparse;

use hbar::{Hbar, Spatial, dot};
use sector::{Block, Sector};

/// Largest number of correlated spatial orbitals (active occupied plus
/// virtual) accepted.
///
/// Half the ground-state ceiling, because this first form works over spin
/// orbitals without using the spin structure of a closed shell: at 64
/// spatial orbitals the particle block alone is `(2v)⁴` numbers, about a
/// gibibyte, and one product with `H̄` costs `(2o)²(2v)⁴` operations. A
/// larger problem needs the spin-adapted equations, not a larger constant.
pub const MAX_CORRELATED_ORBITALS: usize = 64;

/// Largest Davidson subspace accepted, per spin.
///
/// The projected matrix is dense and diagonalised every iteration.
pub const MAX_SUBSPACE: usize = 1024;

/// Largest Euclidean norm, in Hartree, of the residual of the CCSD
/// amplitude equations at the supplied amplitudes — re-evaluated here, in
/// the closed-shell coordinates `(t_i^a, t_ij^ab)` — for which excited
/// states are built on them.
///
/// The excitation energies inherit the amplitudes' error to first order, so
/// amplitudes converged more loosely than this would put their own
/// convergence, not the model, into the fourth decimal of an excitation
/// energy in electron-volts.
pub const AMPLITUDE_RESIDUAL_TOLERANCE: f64 = 1e-6;

/// Singles weight below which a state is reported as having
/// double-excitation character ([`ExcitedState::double_excitation_character`]).
///
/// A rule of thumb, not a bound: EOM-CCSD describes a state well when the
/// excitation is mostly one electron and badly when it is mostly two, and
/// the weight of `R₁` in the eigenvector is the available measure of which.
pub const SINGLES_WEIGHT_THRESHOLD: f64 = 0.85;

/// Method error budgeted for a state dominated by single excitations, in
/// electron-volts.
///
/// A heuristic, labelled as one on the term: the scale of the error
/// EOM-CCSD is usually found to make for valence states of closed-shell
/// molecules, uncalibrated and not a bound.
pub const METHOD_ERROR_EV: f64 = 0.3;

/// Method error budgeted for a state below [`SINGLES_WEIGHT_THRESHOLD`], in
/// electron-volts.
///
/// A heuristic, labelled as one on the term, and a floor rather than an
/// estimate: for such states the model's error is of this size or larger
/// and nothing computed here bounds it.
pub const DOUBLE_EXCITATION_ERROR_EV: f64 = 1.0;

/// Largest difference between a left eigenvalue and the right eigenvalue it
/// is paired with, as a multiple of the residual tolerance, for which
/// transition properties are computed from the pair.
///
/// The two eigenvalues are found by separate iterations and agree to the
/// convergence of both. A larger difference means the left iteration
/// settled on another state, and a transition moment built from that pair
/// would be a number about nothing.
pub const LEFT_RIGHT_FACTOR: f64 = 100.0;

/// How many of the largest amplitudes of each rank a state lists.
pub const LARGEST_AMPLITUDES: usize = 5;

/// Total spin of an excited state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spin {
    /// `S = 0`.
    Singlet,
    /// `S = 1`; the `M_S = 0` component is the one computed.
    Triplet,
}

impl Spin {
    /// `"singlet"` or `"triplet"`.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Singlet => "singlet",
            Self::Triplet => "triplet",
        }
    }
}

/// Settings for an EOM-EE-CCSD calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EomSettings {
    /// Singlet excited states wanted, lowest first.
    pub singlets: usize,
    /// Triplet excited states wanted, lowest first.
    pub triplets: usize,
    /// Largest Euclidean norm of an eigenvector's residual
    /// `H̄R − ωR` at convergence, in Hartree, in the sector's coordinates
    /// with the vector at unit length.
    pub residual_tolerance: f64,
    /// Largest change of an excitation energy between successive iterations
    /// at convergence, in Hartree.
    pub energy_tolerance: f64,
    /// Davidson iterations allowed per spin (and per left-hand problem)
    /// before the calculation is declared unconverged.
    pub max_iterations: u32,
    /// Guess vectors per spin, or `None` for `max(2n, n + 4)` with `n` the
    /// roots wanted. Never more than the sector holds.
    pub guess_vectors: Option<usize>,
    /// Subspace size at which the Davidson basis is collapsed, per spin, or
    /// `None` for the guess vectors plus four per root. Also the length at
    /// which the Λ equations' solver restarts.
    pub max_subspace: Option<usize>,
}

impl Default for EomSettings {
    fn default() -> Self {
        Self {
            singlets: 3,
            triplets: 0,
            residual_tolerance: 1e-6,
            energy_tolerance: 1e-8,
            max_iterations: 100,
            guess_vectors: None,
            max_subspace: None,
        }
    }
}

/// One Davidson iteration of one spin.
#[derive(Debug, Clone, PartialEq)]
pub struct Iteration {
    /// `0` for the guess space, then one per expansion.
    pub iteration: u32,
    /// Vectors in the subspace when the roots were evaluated.
    pub subspace: usize,
    /// The excitation energies of the target roots, ascending, in Hartree.
    pub energies: Vec<f64>,
    /// The residual norm of each.
    pub residuals: Vec<f64>,
}

/// How the roots of one spin converged.
#[derive(Debug, Clone, PartialEq)]
pub struct Convergence {
    /// The spin of the block.
    pub spin: Spin,
    /// Davidson expansions performed.
    pub iterations: u32,
    /// Products `H̄R` evaluated.
    pub products: usize,
    /// Every iteration, in order.
    pub history: Vec<Iteration>,
}

/// A singles amplitude of an excited state and the orbitals it connects.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SingleAmplitude {
    /// The occupied orbital, as a column of the coefficient matrix.
    pub occupied: usize,
    /// The virtual orbital, as a column of the coefficient matrix.
    pub virtual_orbital: usize,
    /// `r_i^a`: the amplitude of `iα → aα`.
    pub amplitude: f64,
}

/// A doubles amplitude of an excited state and the orbitals it connects.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DoubleAmplitude {
    /// The occupied orbitals `i, j`, as columns of the coefficient matrix.
    pub occupied: [usize; 2],
    /// The virtual orbitals `a, b`, as columns of the coefficient matrix.
    pub virtual_orbitals: [usize; 2],
    /// `false` for `iα jβ → aα bβ`; `true` for `iα jα → aα bα`, which only
    /// a triplet lists (a singlet's same-spin amplitudes follow from its
    /// opposite-spin ones).
    pub same_spin: bool,
    /// The amplitude.
    pub amplitude: f64,
}

/// The dipole transition between the ground state and one excited state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transition {
    /// `f = (2/3) ω Σ_k M⁰ⁿ_k Mⁿ⁰_k`, dimensionless.
    pub oscillator_strength: f64,
    /// `M⁰ⁿ = ⟨Φ|(1+Λ) μ̄ R_n|Φ⟩` for the electronic dipole `μ = −r`, `x, y,
    /// z`, atomic units.
    pub ground_to_excited: [f64; 3],
    /// `Mⁿ⁰ = ⟨Φ|L_n μ̄|Φ⟩`, likewise. Not the conjugate of the other
    /// moment: only the product of the two is observable.
    pub excited_to_ground: [f64; 3],
    /// `|ω_left − ω_right|`: how well the left eigenvalue, found by its own
    /// iteration, agrees with the right one, in Hartree.
    pub left_energy_difference: f64,
    /// `r₀ + Λ·R`: the overlap of the ground state's left vector with this
    /// state, zero when both are converged.
    pub ground_overlap: f64,
}

/// One excited state.
#[derive(Debug, Clone)]
pub struct ExcitedState {
    /// Total spin.
    pub spin: Spin,
    /// Excitation energy `ω`, in Hartree.
    pub excitation_energy: f64,
    /// Excitation energy in electron-volts.
    pub excitation_energy_ev: f64,
    /// Electronic energy of the state: reference energy plus CCSD
    /// correlation plus `ω`, without nuclear repulsion.
    pub total_energy: f64,
    /// The weight of the reference determinant in the right eigenvector,
    /// `r₀ = ⟨Φ|[H̄, R]|Φ⟩ / ω`, for the normalisation below. Zero by
    /// symmetry for a triplet and for a singlet of another spatial symmetry
    /// than the ground state.
    pub r0: f64,
    /// `‖R₁‖² / (‖R₁‖² + ‖R₂‖²)`, the norms taken over distinct spin-orbital
    /// excitations: the fraction of the excitation that is one-electron.
    pub singles_weight: f64,
    /// The singles amplitudes of largest magnitude, largest first.
    pub largest_singles: Vec<SingleAmplitude>,
    /// The doubles amplitudes of largest magnitude, largest first, each
    /// symmetry-equivalent set listed once.
    pub largest_doubles: Vec<DoubleAmplitude>,
    /// `r_i^a`, `[i·v + a]`: the amplitude of `iα → aα`. `iβ → aβ` carries
    /// the same amplitude for a singlet and the opposite one for a triplet.
    ///
    /// The eigenvector is normalised to `‖R₁‖² + ‖R₂‖² = 1` over distinct
    /// spin-orbital excitations — `r₀` is not part of the norm — with the
    /// sign that makes its largest singles amplitude positive.
    pub singles: Vec<f64>,
    /// The opposite-spin doubles `r_ij^ab`, `[((i·o + j)·v + a)·v + b]`:
    /// the amplitude of `iα jβ → aα bβ`. Symmetric under exchanging the
    /// pairs `(i, a)` and `(j, b)` for a singlet, antisymmetric for a
    /// triplet.
    pub doubles: Vec<f64>,
    /// The same-spin doubles of a triplet, same layout: the amplitude of
    /// `iα jα → aα bα`, with `iβ jβ → aβ bβ` carrying its negative. Empty
    /// for a singlet, whose same-spin amplitudes are `r_ij^ab − r_ij^ba`.
    pub same_spin_doubles: Vec<f64>,
    /// Residual norm `‖H̄R − ωR‖` of the right eigenvector as the iteration
    /// measured it.
    pub residual_norm: f64,
    /// Davidson expansions of the block this state was converged in.
    pub iterations: u32,
    /// The dipole transition from the ground state: `None` for a triplet,
    /// and for every state when no dipole integrals were supplied.
    pub transition: Option<Transition>,
    /// Error budget contribution for the excitation energy.
    pub budget: Budget,
}

impl ExcitedState {
    /// The singles weight when it is low enough that the state has
    /// double-excitation character and EOM-CCSD's energy for it should not
    /// be trusted: below [`SINGLES_WEIGHT_THRESHOLD`].
    #[must_use]
    pub fn double_excitation_character(&self) -> Option<f64> {
        (self.singles_weight < SINGLES_WEIGHT_THRESHOLD).then_some(self.singles_weight)
    }
}

/// The ground state's left vector, when it was solved for.
#[derive(Debug, Clone, PartialEq)]
pub struct Lambda {
    /// Iterations of the linear solver.
    pub iterations: u32,
    /// Norm of the residual `η + Λ·H̄` at the returned solution.
    pub residual_norm: f64,
}

/// What an EOM-EE-CCSD calculation produced.
#[derive(Debug, Clone)]
pub struct EomResult {
    /// The excited states, ascending in energy across both spins.
    pub states: Vec<ExcitedState>,
    /// Electronic energy of the CCSD ground state the excitations are
    /// measured from, without nuclear repulsion.
    pub ground_state_energy: f64,
    /// Norm of the residual of the CCSD amplitude equations at the supplied
    /// amplitudes, re-evaluated here.
    pub amplitude_residual: f64,
    /// Correlated occupied orbitals, `o`.
    pub active_occupied: usize,
    /// Virtual orbitals, `v`.
    pub virtuals: usize,
    /// Occupied orbitals excluded from the correlation treatment, taken
    /// from the CCSD calculation.
    pub frozen_core: usize,
    /// How each spin's roots converged; one entry per spin asked for.
    pub convergence: Vec<Convergence>,
    /// The Λ equations, when transition properties were computed.
    pub lambda: Option<Lambda>,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn check_settings(settings: &EomSettings) -> Result<()> {
    for (field, value) in [
        ("corr.eom.energy_tolerance", settings.energy_tolerance),
        ("corr.eom.residual_tolerance", settings.residual_tolerance),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(invalid(
                field,
                format!("a convergence tolerance is a positive finite number; got {value:e}"),
            ));
        }
    }
    if settings.max_iterations == 0 {
        return Err(invalid(
            "corr.eom.max_iterations",
            "at least one iteration is needed".into(),
        ));
    }
    if settings.singlets == 0 && settings.triplets == 0 {
        return Err(invalid(
            "corr.eom.singlets",
            "no excited state was asked for: both root counts are zero".into(),
        ));
    }
    Ok(())
}

/// The sizes one spin's iteration runs with.
#[derive(Debug, Clone, Copy)]
struct Plan {
    sector: Sector,
    roots: usize,
    guesses: usize,
    subspace: usize,
}

/// Decide the guess and subspace sizes for `roots` states of one spin, or
/// refuse them.
fn plan(spin: Spin, o: usize, v: usize, roots: usize, settings: &EomSettings) -> Result<Plan> {
    let sector = Sector { spin, o, v };
    let dimension = sector.dimension();
    let field = match spin {
        Spin::Singlet => "corr.eom.singlets",
        Spin::Triplet => "corr.eom.triplets",
    };
    if roots > dimension {
        return Err(invalid(
            field,
            format!(
                "{roots} {} states requested, but single and double excitations of {o} \
                 occupied into {v} virtual orbitals span only {dimension}",
                spin.label()
            ),
        ));
    }
    let guesses = match settings.guess_vectors {
        Some(count) if count < roots => {
            return Err(invalid(
                "corr.eom.guess_vectors",
                format!("{count} guess vectors cannot start {roots} roots"),
            ));
        }
        Some(count) => count,
        None => (2 * roots).max(roots + 4),
    }
    .min(dimension);
    let subspace = match settings.max_subspace {
        Some(size) if size < guesses || (size < 2 * roots + 2 && size < dimension) => {
            return Err(invalid(
                "corr.eom.max_subspace",
                format!(
                    "a subspace of {size} cannot hold {guesses} guess vectors and expand \
                     {roots} roots; it needs at least {}",
                    guesses.max((2 * roots + 2).min(dimension))
                ),
            ));
        }
        Some(size) => size,
        None => (guesses + 4 * roots).max(2 * roots + 2),
    }
    .min(dimension);
    if subspace > MAX_SUBSPACE {
        return Err(QError::Unsupported {
            what: format!(
                "a Davidson subspace of {subspace} vectors for {roots} {} states; the ceiling \
                 is {MAX_SUBSPACE}",
                spin.label()
            ),
            hint: Some(
                "the projected matrix is dense and diagonalised every iteration; ask for fewer \
                 roots or set a smaller max_subspace"
                    .into(),
            ),
        });
    }
    Ok(Plan {
        sector,
        roots,
        guesses,
        subspace,
    })
}

/// The plans of the spins that were asked for.
fn plans(o: usize, v: usize, settings: &EomSettings) -> Result<Vec<Plan>> {
    let mut out = Vec::new();
    for (spin, roots) in [
        (Spin::Singlet, settings.singlets),
        (Spin::Triplet, settings.triplets),
    ] {
        if roots > 0 {
            out.push(plan(spin, o, v, roots, settings)?);
        }
    }
    Ok(out)
}

/// Peak storage an EOM-EE-CCSD calculation is admitted for, in bytes.
///
/// For `o` correlated occupied and `v` virtual spatial orbitals, `O = 2o`,
/// `V = 2v`, in doubles: the `(o+v)⁴` spatial integrals and the blocks the
/// reference is measured with (`o²v² + o³v + ov³`); the spin-orbital blocks
/// of the transformed Hamiltonian, `O⁴ + 2O³V + 3O²V² + 2OV³ + V⁴`; a second
/// `V⁴` for the index of the particle block's non-zero elements that a
/// product from the left builds; the amplitudes and their intermediates
/// (`2O²V² + O³V + O⁴`); one product's temporaries
/// (`16O²V² + 2O⁴ + 3O³V + 3OV³`); and five vectors of the larger sector,
/// `ov + 2o²v²` numbers each, per subspace vector. Rounded up to a
/// mebibyte. The caller's atomic-orbital integrals are additional, and the
/// integral transformation admits its own intermediates on top.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for settings [`run`] would refuse at
/// this size and [`QError::Unsupported`] above
/// [`MAX_CORRELATED_ORBITALS`].
pub fn workspace_bytes(
    active_occupied: usize,
    virtuals: usize,
    settings: &EomSettings,
) -> Result<u64> {
    check_settings(settings)?;
    if active_occupied == 0 || virtuals == 0 {
        return Err(invalid(
            "corr.eom",
            "an excitation needs an occupied and a virtual orbital".into(),
        ));
    }
    if active_occupied.saturating_add(virtuals) > MAX_CORRELATED_ORBITALS {
        return Err(too_large(active_occupied, virtuals));
    }
    let subspace = plans(active_occupied, virtuals, settings)?
        .iter()
        .fold(0, |m, p| m.max(p.subspace));
    // Nothing below can overflow at or under the ceiling.
    let (o, v, m) = (active_occupied as u128, virtuals as u128, subspace as u128);
    let (so, sv) = (2 * o, 2 * v);
    let spatial = (o + v).pow(4) + o * o * v * v + o * o * o * v + o * v * v * v;
    let hamiltonian = 4 * so.pow(4)
        + 6 * so.pow(3) * sv
        + 21 * so * so * sv * sv
        + 5 * so * sv.pow(3)
        + 2 * sv.pow(4);
    let vectors = 5 * m * (o * v + 2 * o * o * v * v);
    system::mebibytes(spatial + hamiltonian + vectors)
        .ok_or_else(|| invalid("corr.eom", "workspace byte count overflow".into()))
}

/// The refusal of a problem above [`MAX_CORRELATED_ORBITALS`].
fn too_large(o: usize, v: usize) -> QError {
    QError::Unsupported {
        what: format!(
            "spin-orbital EOM-CCSD over {} correlated orbitals ({o} occupied, {v} virtual); \
             the ceiling is {MAX_CORRELATED_ORBITALS}",
            o.saturating_add(v)
        ),
        hint: Some(
            "the transformed Hamiltonian is stored dense over spin orbitals; a larger problem \
             needs the spin-adapted equations, which this implementation does not have"
                .into(),
        ),
    }
}

/// The amplitudes have the reference's shape and are finite.
fn check_amplitudes(ccsd: &CcsdResult, o: usize, v: usize) -> Result<()> {
    if ccsd.active_occupied != o
        || ccsd.virtuals != v
        || ccsd.t1.len() != o * v
        || ccsd.t2.len() != o * o * v * v
    {
        return Err(invalid(
            "corr.eom",
            format!(
                "the CCSD amplitudes are for {} correlated occupied and {} virtual orbitals \
                 ({} singles, {} doubles); the reference has {o} and {v}",
                ccsd.active_occupied,
                ccsd.virtuals,
                ccsd.t1.len(),
                ccsd.t2.len()
            ),
        ));
    }
    if !(ccsd.correlation.is_finite() && ccsd.t1.iter().chain(&ccsd.t2).all(|t| t.is_finite())) {
        return Err(invalid(
            "corr.eom",
            "the CCSD amplitudes or their energy are not finite".into(),
        ));
    }
    Ok(())
}

/// The position integrals conform to the basis, are finite and symmetric.
fn check_dipole(dipole: Option<&[Matrix<f64>; 3]>, nbf: usize) -> Result<()> {
    for (axis, matrix) in dipole.into_iter().flatten().enumerate() {
        if matrix.rows() != nbf || matrix.cols() != nbf {
            return Err(invalid(
                "corr.eom.dipole",
                format!(
                    "position matrix {axis} is {}x{}, not {nbf}x{nbf}",
                    matrix.rows(),
                    matrix.cols()
                ),
            ));
        }
        if !matrix.all_finite() || !matrix.is_symmetric(1e-10 * matrix.max_abs().max(1.0)) {
            return Err(invalid(
                "corr.eom.dipole",
                format!("position matrix {axis} is not finite and symmetric"),
            ));
        }
    }
    Ok(())
}

/// The Fock matrix over the correlated orbitals, row-major, from its blocks.
fn fock_matrix(sys: &System) -> Vec<f64> {
    let (o, v) = (sys.shape.o, sys.shape.v);
    let n = o + v;
    let mut fock = vec![0.0; n * n];
    for i in 0..o {
        for j in 0..o {
            fock[i * n + j] = sys.f_oo.data()[i * o + j];
        }
        for a in 0..v {
            let value = sys.f_ov.data()[i * v + a];
            fock[i * n + o + a] = value;
            fock[(o + a) * n + i] = value;
        }
    }
    for a in 0..v {
        for b in 0..v {
            fock[(o + a) * n + o + b] = sys.f_vv.data()[a * v + b];
        }
    }
    fock
}

/// The correlated orbitals as a coefficient matrix of their own.
fn active_orbitals(reference: &Reference<'_>, sys: &System) -> Result<Matrix<f64>> {
    let shape = &sys.shape;
    let n = shape.o + shape.v;
    let mut columns = Vec::with_capacity(shape.nbf * n);
    for p in shape.frozen..shape.nmo {
        columns.extend_from_slice(reference.coefficients.column(p));
    }
    Matrix::from_col_major(shape.nbf, n, columns)
}

/// Eigenvectors of configuration interaction singles for one spin, lowest
/// first, as singles vectors `[i·v + a]`:
/// `A_ia,jb = δ_ij f_ab − δ_ab f_ij + 2(ia|jb) − (ij|ab)` for singlets,
/// without the `2(ia|jb)` for triplets.
fn cis(
    ctx: &Ctx,
    spin: Spin,
    fock: &[f64],
    g: &[f64],
    o: usize,
    v: usize,
) -> Result<Vec<Vec<f64>>> {
    let n = o + v;
    let at = |p: usize, q: usize, r: usize, s: usize| g[((p * n + q) * n + r) * n + s];
    cis_with(
        ctx,
        spin,
        fock,
        o,
        v,
        |i, a, j, b| at(i, o + a, j, o + b),
        |i, j, a, b| at(i, j, o + a, o + b),
    )
}

/// [`cis`] with the two integral classes it reads supplied as functions:
/// `ovov(i, a, j, b) = (ia|jb)` and `oovv(i, j, a, b) = (ij|ab)`, virtual
/// indices counted from zero. The factorised form reads them from its
/// stored blocks; the arithmetic is the same either way.
fn cis_with(
    ctx: &Ctx,
    spin: Spin,
    fock: &[f64],
    o: usize,
    v: usize,
    ovov: impl Fn(usize, usize, usize, usize) -> f64,
    oovv: impl Fn(usize, usize, usize, usize) -> f64,
) -> Result<Vec<Vec<f64>>> {
    let n = o + v;
    let ov = o * v;
    let exchange = match spin {
        Spin::Singlet => 2.0,
        Spin::Triplet => 0.0,
    };
    let mut matrix = Matrix::zeros(ov, ov);
    for i in 0..o {
        for a in 0..v {
            for j in 0..o {
                for b in 0..v {
                    let mut value = exchange * ovov(i, a, j, b) - oovv(i, j, a, b);
                    if i == j {
                        value += fock[(o + a) * n + o + b];
                    }
                    if a == b {
                        value -= fock[i * n + j];
                    }
                    matrix.set(i * v + a, j * v + b, value);
                }
            }
        }
    }
    // Symmetric by construction up to rounding; make it so to the bit.
    for p in 0..ov {
        for q in 0..p {
            let mean = 0.5 * (matrix.get(p, q) + matrix.get(q, p));
            matrix.set(p, q, mean);
            matrix.set(q, p, mean);
        }
    }
    let (_, vectors) = linalg::eigh(ctx, &matrix)?;
    Ok((0..ov).map(|k| vectors.column(k).to_vec()).collect())
}

/// The guess vectors of a plan: CIS eigenvectors, then unit doubles in
/// order of their orbital-energy difference.
fn guesses(plan: &Plan, singles: &[Vec<f64>], diagonal: &[f64]) -> Vec<Vec<f64>> {
    let sector = &plan.sector;
    let mut out: Vec<Vec<f64>> = singles
        .iter()
        .take(plan.guesses)
        .map(|vector| {
            let mut x = vec![0.0; sector.len()];
            x[..vector.len()].copy_from_slice(vector);
            x
        })
        .collect();
    let doubles = sector.doubles_guesses(diagonal);
    for &index in doubles.iter().take(plan.guesses - out.len()) {
        out.push(sector.unit(index));
    }
    out
}

/// The spin-orbital inner product of two sector vectors,
/// `l₁·r₁ + ¼ l₂·r₂`: a sum over distinct excitations.
fn overlap(left: &(Tensor, Tensor), right: &(Tensor, Tensor)) -> f64 {
    dot(&left.0, &right.0) + 0.25 * dot(&left.1, &right.1)
}

/// One spin's converged right eigenvectors, normalised and phased.
struct Roots {
    plan: Plan,
    /// Excitation energies, ascending.
    energies: Vec<f64>,
    /// Sector coordinates of each eigenvector.
    vectors: Vec<Vec<f64>>,
    residuals: Vec<f64>,
    convergence: Convergence,
}

/// The iteration settings of a plan: the caller's tolerances with the
/// plan's root count and subspace size.
fn davidson_settings(plan: &Plan, settings: &EomSettings) -> davidson::Settings {
    davidson::Settings {
        roots: plan.roots,
        residual_tolerance: settings.residual_tolerance,
        energy_tolerance: settings.energy_tolerance,
        max_iterations: settings.max_iterations,
        max_subspace: plan.subspace,
    }
}

/// Solve one spin's right-hand eigenproblem.
fn solve(
    ctx: &Ctx,
    hbar: &Hbar,
    plan: Plan,
    diagonal: &[f64],
    start: Vec<Vec<f64>>,
    settings: &EomSettings,
) -> Result<Roots> {
    let sector = plan.sector;
    let ctx = ctx.child(sector.spin.label());
    let mut apply = |x: &[f64]| -> Result<Vec<f64>> {
        let (r1, r2) = sector.expand(x)?;
        let (_, s1, s2) = hbar.sigma(&ctx, &r1, &r2)?;
        Ok(sector.extract(&s1, &s2))
    };
    solve_with(&ctx, &mut apply, plan, diagonal, start, settings)
}

/// [`solve`] for any product `x ↦ H̄x` in the sector's coordinates; `ctx` is
/// the spin's own scope, the one the product runs in.
fn solve_with(
    ctx: &Ctx,
    apply: &mut dyn FnMut(&[f64]) -> Result<Vec<f64>>,
    plan: Plan,
    diagonal: &[f64],
    start: Vec<Vec<f64>>,
    settings: &EomSettings,
) -> Result<Roots> {
    let sector = plan.sector;
    let solution = davidson::eigenpairs(
        ctx,
        apply,
        &|x| sector.project(x),
        diagonal,
        start,
        sector.dimension(),
        &davidson_settings(&plan, settings),
    )?;

    let mut vectors = Vec::with_capacity(plan.roots);
    for mut x in solution.vectors {
        sector.project(&mut x);
        let (singles, doubles) = sector.weights(&x)?;
        let size = (singles + doubles).sqrt();
        if !(size.is_finite() && size > 0.0) {
            return Err(QError::Numeric {
                operation: "eom-ccsd".into(),
                message: "an eigenvector has no norm".into(),
            });
        }
        // The largest singles amplitude positive; for a pure double, the
        // largest amplitude of all.
        let ov = sector.o * sector.v;
        let leading = |part: &[f64]| {
            part.iter()
                .fold(0.0_f64, |m, x| if x.abs() > m.abs() { *x } else { m })
        };
        let mut lead = leading(&x[..ov]);
        if lead.abs() < 1e-8 * size {
            lead = leading(&x);
        }
        let scale = if lead < 0.0 { -1.0 / size } else { 1.0 / size };
        for value in &mut x {
            *value *= scale;
        }
        vectors.push(x);
    }
    let history: Vec<Iteration> = solution
        .history
        .into_iter()
        .map(|step| Iteration {
            iteration: step.iteration,
            subspace: step.subspace,
            energies: step.values,
            residuals: step.residuals,
        })
        .collect();
    Ok(Roots {
        plan,
        energies: solution.values,
        vectors,
        residuals: solution.residuals,
        convergence: Convergence {
            spin: sector.spin,
            iterations: history.last().map_or(0, |step| step.iteration),
            products: solution.products,
            history,
        },
    })
}

/// The ground state's left vector and the left eigenvectors of the singlet
/// roots, the latter biorthonormal to the right ones.
struct Left {
    lambda: (Tensor, Tensor),
    info: Lambda,
    vectors: Vec<(Tensor, Tensor)>,
    energies: Vec<f64>,
}

/// `L′ = M⁻¹ L` with `M_kl = ⟨L_k|R_l⟩`, so that `⟨L′_k|R_l⟩ = δ_kl`.
fn biorthonormalised(
    left: &[(Tensor, Tensor)],
    right: &[(Tensor, Tensor)],
) -> Result<Vec<(Tensor, Tensor)>> {
    let n = left.len();
    // Row k of M⁻¹ solves Mᵀ c = e_k.
    let mut transposed = vec![0.0; n * n];
    for p in 0..n {
        for q in 0..n {
            transposed[p * n + q] = overlap(&left[q], &right[p]);
        }
    }
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let mut unit = vec![0.0; n];
        unit[k] = 1.0;
        let Some(row) = davidson::solve_dense(&mut transposed.clone(), &mut unit, n) else {
            return Err(QError::Numeric {
                operation: "eom-ccsd".into(),
                message: format!(
                    "the left and right eigenvectors of the {n} singlet roots cannot be made \
                     biorthonormal: their overlap matrix is singular. This happens when the \
                     root count cuts through a set of degenerate states; ask for one root \
                     more or fewer"
                ),
            });
        };
        let mut l1 = left[0].0.clone();
        l1.data_mut().fill(0.0);
        let mut l2 = left[0].1.clone();
        l2.data_mut().fill(0.0);
        for (c, (p1, p2)) in row.iter().zip(left) {
            l1.add(*c, p1)?;
            l2.add(*c, p2)?;
        }
        out.push((l1, l2));
    }
    Ok(out)
}

/// Solve the Λ equations and the left-hand eigenproblem of the singlet
/// roots, and pair each left eigenvector with its right one.
fn solve_left(
    ctx: &Ctx,
    hbar: &Hbar,
    roots: &Roots,
    diagonal: &[f64],
    settings: &EomSettings,
) -> Result<Left> {
    let sector = roots.plan.sector;
    let ctx = ctx.child("left");
    let mut apply = |x: &[f64]| -> Result<Vec<f64>> {
        let (l1, l2) = sector.expand(x)?;
        let (t1, t2) = hbar.left_sigma(&ctx, 0.0, &l1, &l2)?;
        Ok(sector.extract(&t1, &t2))
    };

    // Λ·H̄ = −η, with η = ⟨Φ|H̄|μ⟩ the reference row.
    let nothing = sector.expand(&vec![0.0; sector.len()])?;
    let (eta1, eta2) = hbar.left_sigma(&ctx, 1.0, &nothing.0, &nothing.1)?;
    let rhs: Vec<f64> = sector
        .extract(&eta1, &eta2)
        .into_iter()
        .map(|x| -x)
        .collect();
    let solved = davidson::linear(
        &ctx,
        &mut apply,
        &|x| sector.project(x),
        diagonal,
        &rhs,
        &davidson::LinearSettings {
            residual_tolerance: settings.residual_tolerance,
            max_iterations: settings.max_iterations,
            max_subspace: roots.plan.subspace.max(2),
        },
    )?;
    let info = Lambda {
        iterations: u32::try_from(solved.history.len().saturating_sub(1)).unwrap_or(u32::MAX),
        residual_norm: solved.history.last().copied().unwrap_or(0.0),
    };
    let lambda = sector.expand(&solved.vector)?;

    // The left eigenvectors, started from the right ones: H̄ is close to
    // symmetric, so each right vector is close to its own left partner.
    let solution = davidson::eigenpairs(
        &ctx,
        &mut apply,
        &|x| sector.project(x),
        diagonal,
        roots.vectors.clone(),
        sector.dimension(),
        &davidson_settings(&roots.plan, settings),
    )?;
    for (left, right) in solution.values.iter().zip(&roots.energies) {
        let difference = (left - right).abs();
        if difference.is_nan() || difference > LEFT_RIGHT_FACTOR * settings.residual_tolerance {
            return Err(QError::Numeric {
                operation: "eom-ccsd".into(),
                message: format!(
                    "the left eigenvalue {left:.10} Eh does not match the right eigenvalue \
                     {right:.10} Eh it should pair with (difference {difference:.3e}, above \
                     {LEFT_RIGHT_FACTOR} residual tolerances): the left-hand iteration found \
                     another state, and no transition property is computed from the pair"
                ),
            });
        }
    }
    let right: Vec<(Tensor, Tensor)> = roots
        .vectors
        .iter()
        .map(|x| sector.expand(x))
        .collect::<Result<_>>()?;
    let raw: Vec<(Tensor, Tensor)> = solution
        .vectors
        .iter()
        .map(|x| sector.expand(x))
        .collect::<Result<_>>()?;
    let vectors = biorthonormalised(&raw, &right)?;
    Ok(Left {
        lambda,
        info,
        vectors,
        energies: solution.values,
    })
}

/// The `count` entries of largest magnitude, largest first; among equal
/// magnitudes the earlier index wins.
fn largest(values: impl Iterator<Item = (usize, f64)>, count: usize) -> Vec<(usize, f64)> {
    let mut kept: Vec<(usize, f64)> = Vec::with_capacity(count + 1);
    for (index, value) in values {
        let position = kept.partition_point(|(_, held)| held.abs() >= value.abs());
        if position < count {
            kept.insert(position, (index, value));
            kept.truncate(count);
        }
    }
    kept
}

/// The budget of one excitation energy.
fn budget_for(
    two_electrons: bool,
    singles_weight: f64,
    residual_norm: f64,
    ccsd: &CcsdResult,
) -> Budget {
    let mut budget = Budget::new();
    let (method, source) = if two_electrons {
        (
            0.0,
            "EOM-CCSD is exact for two correlated electrons".to_string(),
        )
    } else if singles_weight < SINGLES_WEIGHT_THRESHOLD {
        (
            DOUBLE_EXCITATION_ERROR_EV * HARTREE_PER_EV,
            format!(
                "a state of double-excitation character (singles weight {singles_weight:.2}), \
                 which EOM-CCSD lacks the triples to describe; {DOUBLE_EXCITATION_ERROR_EV} eV \
                 is a floor, uncalibrated"
            ),
        )
    } else {
        (
            METHOD_ERROR_EV * HARTREE_PER_EV,
            format!(
                "EOM-CCSD omits connected triples; {METHOD_ERROR_EV} eV for a state dominated \
                 by single excitations, uncalibrated"
            ),
        )
    };
    budget.push(ErrorTerm {
        kind: TermKind::Method,
        minus: method,
        plus: method,
        basis: ConfidenceBasis::Heuristic,
        coverage: None,
        calibration: None,
        source: Some(source),
    });
    let mut numeric = residual_norm;
    for term in &ccsd.budget.terms {
        if term.kind == TermKind::Numeric {
            numeric = numeric.max(term.plus).max(term.minus);
        }
    }
    budget.push(ErrorTerm {
        kind: TermKind::Numeric,
        minus: numeric,
        plus: numeric,
        basis: ConfidenceBasis::Heuristic,
        coverage: None,
        calibration: None,
        source: Some(
            "the larger of the eigenvector's residual norm and the CCSD amplitude convergence \
             residue"
                .into(),
        ),
    });
    budget
}

/// The dipole operators over the correlated orbitals, row-major.
fn dipole_operators(dipole: &[Matrix<f64>; 3], active: &Matrix<f64>) -> Result<Vec<Vec<f64>>> {
    let n = active.cols();
    dipole
        .iter()
        .map(|matrix| {
            let mo = ao2mo::one_electron(matrix, active)?;
            let mut out = Vec::with_capacity(n * n);
            for p in 0..n {
                for q in 0..n {
                    out.push(mo.get(p, q));
                }
            }
            Ok(out)
        })
        .collect()
}

/// Transition moments and oscillator strengths of the singlet roots.
fn transitions(
    ctx: &Ctx,
    hbar: &Hbar,
    roots: &Roots,
    left: &Left,
    r0: &[f64],
    operators: &[Vec<f64>],
    t1: &[f64],
) -> Result<Vec<Transition>> {
    let sector = roots.plan.sector;
    let n = roots.plan.roots;
    let right: Vec<(Tensor, Tensor)> = roots
        .vectors
        .iter()
        .map(|x| sector.expand(x))
        .collect::<Result<_>>()?;
    let mut ground_to_excited = vec![[0.0; 3]; n];
    let mut excited_to_ground = vec![[0.0; 3]; n];
    for (axis, matrix) in operators.iter().enumerate() {
        ctx.check_cancelled()?;
        let property = hbar.property(matrix, t1);
        let xi = hbar.property_excitation(ctx, &property)?;
        let lambda_xi = overlap(&left.lambda, &xi);
        // Λ₂ contracted with ξ₁: what the disconnected product R₁ξ₁ meets.
        let lambda_through_xi = hbar.through(ctx, &left.lambda.1, &xi.0)?;
        for k in 0..n {
            let (s0, s1, s2) = hbar.property_product(ctx, &property, &right[k].0, &right[k].1)?;
            // The electronic dipole is −r.
            ground_to_excited[k][axis] = -(r0[k] * lambda_xi
                + s0
                + overlap(&left.lambda, &(s1, s2))
                + dot(&lambda_through_xi, &right[k].0));
            excited_to_ground[k][axis] = -overlap(&left.vectors[k], &xi);
        }
    }
    Ok((0..n)
        .map(|k| {
            let mut strength = 0.0;
            for axis in 0..3 {
                strength += ground_to_excited[k][axis] * excited_to_ground[k][axis];
            }
            Transition {
                oscillator_strength: 2.0 / 3.0 * roots.energies[k] * strength,
                ground_to_excited: ground_to_excited[k],
                excited_to_ground: excited_to_ground[k],
                left_energy_difference: (left.energies[k] - roots.energies[k]).abs(),
                ground_overlap: r0[k] + overlap(&left.lambda, &right[k]),
            }
        })
        .collect())
}

/// Assemble the public states of one spin.
fn states(
    sys: &System,
    roots: &Roots,
    r0: &[f64],
    transitions: Option<&[Transition]>,
    ccsd: &CcsdResult,
) -> Result<Vec<ExcitedState>> {
    let sector = roots.plan.sector;
    let (o, v) = (sector.o, sector.v);
    let (frozen, occupied) = (sys.shape.frozen, sys.shape.occupied);
    let ov = o * v;
    let mut out = Vec::with_capacity(roots.plan.roots);
    for (k, x) in roots.vectors.iter().enumerate() {
        let (singles_norm, doubles_norm) = sector.weights(x)?;
        let singles_weight = singles_norm / (singles_norm + doubles_norm);
        let largest_singles = largest(x[..ov].iter().copied().enumerate(), LARGEST_AMPLITUDES)
            .into_iter()
            .map(|(ia, amplitude)| SingleAmplitude {
                occupied: frozen + ia / v,
                virtual_orbital: occupied + ia % v,
                amplitude,
            })
            .collect();
        // One member of each symmetry-equivalent set.
        let unique = x.iter().copied().enumerate().skip(ov).filter(|(index, _)| {
            let (block, [i, j, a, b]) = sector.locate(*index);
            let (ia, jb) = (i * v + a, j * v + b);
            match (sector.spin, block) {
                (Spin::Singlet, _) => ia <= jb,
                (Spin::Triplet, Block::Same) => i < j && a < b,
                (Spin::Triplet, _) => ia < jb,
            }
        });
        let largest_doubles = largest(unique, LARGEST_AMPLITUDES)
            .into_iter()
            .map(|(index, amplitude)| {
                let (block, [i, j, a, b]) = sector.locate(index);
                DoubleAmplitude {
                    occupied: [frozen + i, frozen + j],
                    virtual_orbitals: [occupied + a, occupied + b],
                    same_spin: block == Block::Same,
                    amplitude,
                }
            })
            .collect();
        let energy = roots.energies[k];
        let (doubles, same_spin_doubles) = match sector.spin {
            Spin::Singlet => (x[ov..].to_vec(), Vec::new()),
            Spin::Triplet => (x[ov..ov + ov * ov].to_vec(), x[ov + ov * ov..].to_vec()),
        };
        out.push(ExcitedState {
            spin: sector.spin,
            excitation_energy: energy,
            excitation_energy_ev: energy / HARTREE_PER_EV,
            total_energy: sys.reference_energy + ccsd.correlation + energy,
            r0: r0[k],
            singles_weight,
            largest_singles,
            largest_doubles,
            singles: x[..ov].to_vec(),
            doubles,
            same_spin_doubles,
            residual_norm: roots.residuals[k],
            iterations: roots.convergence.iterations,
            transition: transitions.map(|list| list[k]),
            budget: budget_for(o == 1, singles_weight, roots.residuals[k], ccsd),
        });
    }
    Ok(out)
}

/// EOM-EE-CCSD excited states of the closed-shell CCSD ground state `ccsd`
/// on `reference`.
///
/// `ccsd` must be the result of [`super::ccsd::run`] on this same
/// reference; its frozen-core count is used, and its amplitudes are checked
/// against the reference — energy and residual — before anything is built
/// on them. The reference need not be canonical or satisfy the Brillouin
/// condition. `dipole` is the position integrals `⟨μ|x|ν⟩`, `⟨μ|y|ν⟩`,
/// `⟨μ|z|ν⟩` in the atomic-orbital basis; with it the singlets get
/// oscillator strengths, without it none is reported.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an open-shell reference, more than
/// [`MAX_CORRELATED_ORBITALS`] correlated orbitals, or a subspace above
/// [`MAX_SUBSPACE`]; [`QError::InvalidInput`] for settings out of range,
/// more roots than the excitation space holds, a reference with nothing to
/// excite, inconsistent arrays, and amplitudes that do not match the
/// reference in shape or energy or do not solve its amplitude equations
/// within [`AMPLITUDE_RESIDUAL_TOLERANCE`]; [`QError::MemoryExceeded`]
/// when [`workspace_bytes`] does not fit the budget; [`QError::Numeric`]
/// — carrying the iteration history — for roots that do not converge
/// within `max_iterations` and for a complex pair of eigenvalues among the
/// requested roots, and for left eigenvectors that cannot be paired with
/// the right ones; and [`QError::Cancelled`] on cancellation.
pub fn run(
    ctx: &Ctx,
    reference: &Reference<'_>,
    ccsd: &CcsdResult,
    dipole: Option<&[Matrix<f64>; 3]>,
    settings: &EomSettings,
) -> Result<EomResult> {
    let ctx = ctx.child("corr/eom-ccsd");
    ctx.check_cancelled()?;
    check_settings(settings)?;
    let shape = admitted(reference, ccsd, dipole)?;
    let (o, v) = (shape.o, shape.v);
    let plans = plans(o, v, settings)?;
    let _workspace = Reservation::new(&ctx, workspace_bytes(o, v, settings)?)?;
    let ground = Ground::prepare(&ctx, reference, ccsd, shape, &plans)?;
    let hbar = &ground.hbar;

    let mut all = Vec::new();
    let mut convergence = Vec::with_capacity(plans.len());
    let mut lambda = None;
    for ((plan, start), diagonal) in plans.into_iter().zip(ground.starts).zip(&ground.diagonals) {
        let roots = solve(&ctx, hbar, plan, diagonal, start, settings)?;
        let r0 = reference_weights(hbar, &roots)?;
        let properties = match (dipole, roots.plan.sector.spin) {
            (Some(dipole), Spin::Singlet) => {
                let left = solve_left(&ctx, hbar, &roots, diagonal, settings)?;
                let operators = dipole_operators(dipole, &ground.active)?;
                let list = transitions(&ctx, hbar, &roots, &left, &r0, &operators, &ccsd.t1)?;
                lambda = Some(left.info);
                Some(list)
            }
            _ => None,
        };
        all.extend(states(
            &ground.sys,
            &roots,
            &r0,
            properties.as_deref(),
            ccsd,
        )?);
        convergence.push(roots.convergence);
    }
    // Ascending in energy; the sort is stable, so singlets precede triplets
    // of the same energy.
    all.sort_by(|p, q| p.excitation_energy.total_cmp(&q.excitation_energy));
    if all.iter().any(|state| !state.excitation_energy.is_finite()) {
        return Err(QError::Numeric {
            operation: "eom-ccsd".into(),
            message: "an excitation energy is not finite".into(),
        });
    }
    Ok(EomResult {
        states: all,
        ground_state_energy: ground.sys.reference_energy + ccsd.correlation,
        amplitude_residual: ground.amplitude_residual,
        active_occupied: o,
        virtuals: v,
        frozen_core: ground.sys.shape.frozen,
        convergence,
        lambda,
    })
}

/// Everything that can be refused from sizes and shapes alone.
fn admitted(
    reference: &Reference<'_>,
    ccsd: &CcsdResult,
    dipole: Option<&[Matrix<f64>; 3]>,
) -> Result<Shape> {
    // The ceiling is decided from the orbital counts, before any array is
    // looked at.
    let correlated = reference
        .coefficients
        .cols()
        .saturating_sub(ccsd.frozen_core);
    if reference.alpha == reference.beta && correlated > MAX_CORRELATED_ORBITALS {
        let occupied = reference.alpha.saturating_sub(ccsd.frozen_core);
        return Err(too_large(occupied, correlated.saturating_sub(occupied)));
    }
    let shape = system::shape(reference, Some(ccsd.frozen_core))?;
    if shape.o == 0 {
        return Err(invalid(
            "corr.eom",
            "every occupied orbital is frozen: there is no electron to excite".into(),
        ));
    }
    check_amplitudes(ccsd, shape.o, shape.v)?;
    check_dipole(dipole, shape.nbf)?;
    Ok(shape)
}

/// The ground state the excitations start from: the measured reference, the
/// transformed Hamiltonian built on the supplied amplitudes, and — because
/// the bare integrals are consumed by the transformation — the guess
/// vectors made from them.
struct Ground {
    sys: System,
    /// The correlated orbitals, as coefficients.
    active: Matrix<f64>,
    hbar: Hbar,
    /// Guess vectors, one list per plan.
    starts: Vec<Vec<Vec<f64>>>,
    /// Preconditioner diagonals, one per plan.
    diagonals: Vec<Vec<f64>>,
    /// Residual norm of the amplitude equations at the supplied amplitudes.
    amplitude_residual: f64,
}

impl Ground {
    /// Build it, and refuse amplitudes that are not this reference's
    /// converged CCSD amplitudes.
    fn prepare(
        ctx: &Ctx,
        reference: &Reference<'_>,
        ccsd: &CcsdResult,
        shape: Shape,
        plans: &[Plan],
    ) -> Result<Self> {
        let (o, v) = (shape.o, shape.v);
        let sys = system::prepare(ctx, reference, shape, false)?;
        let recomputed = system::correlation_energy(&sys, &ccsd.t1, &ccsd.t2);
        let mismatch = (recomputed - ccsd.correlation).abs();
        if mismatch.is_nan() || mismatch > AMPLITUDE_CONSISTENCY {
            return Err(invalid(
                "corr.eom",
                format!(
                    "the amplitudes give a CCSD correlation energy of {recomputed:.12} Eh on \
                     this reference, not the {:.12} Eh recorded with them; they belong to \
                     another calculation",
                    ccsd.correlation
                ),
            ));
        }

        let active = active_orbitals(reference, &sys)?;
        let integrals = ao2mo::full(ctx, reference.eri, &active)?;
        let fock = fock_matrix(&sys);
        let mut starts = Vec::with_capacity(plans.len());
        let mut diagonals = Vec::with_capacity(plans.len());
        for plan in plans {
            let singles = cis(ctx, plan.sector.spin, &fock, &integrals, o, v)?;
            let diagonal = plan.sector.diagonal(&sys.eo, &sys.ev);
            starts.push(guesses(plan, &singles, &diagonal));
            diagonals.push(diagonal);
        }
        let hbar = Hbar::build(
            ctx,
            Spatial {
                o,
                v,
                fock: &fock,
                eri: integrals,
                reference_energy: sys.reference_energy,
                t1: &ccsd.t1,
                t2: &ccsd.t2,
            },
        )?;

        // The amplitude equations, re-evaluated with the code the excited
        // states are about to be built with.
        let closed_shell = Sector {
            spin: Spin::Singlet,
            o,
            v,
        };
        let (omega1, omega2) = hbar.ground_residual(ctx)?;
        let mut squared = 0.0;
        for value in closed_shell.extract(&omega1, &omega2) {
            squared += value * value;
        }
        let amplitude_residual = squared.sqrt();
        if amplitude_residual.is_nan() || amplitude_residual > AMPLITUDE_RESIDUAL_TOLERANCE {
            return Err(invalid(
                "corr.eom",
                format!(
                    "the supplied amplitudes do not solve the CCSD equations of this \
                     reference: the residual norm is {amplitude_residual:.3e} Eh, above \
                     {AMPLITUDE_RESIDUAL_TOLERANCE:e}. Converge the CCSD calculation further \
                     before building excited states on it"
                ),
            ));
        }
        let ground_state_energy = sys.reference_energy + ccsd.correlation;
        if (hbar.energy - ground_state_energy).abs() > AMPLITUDE_CONSISTENCY.max(1e-9) {
            return Err(QError::Internal {
                location: "corr/cc/eom".into(),
                message: format!(
                    "the transformed Hamiltonian's ground-state energy {:.12} differs from \
                     the CCSD energy {ground_state_energy:.12}",
                    hbar.energy
                ),
            });
        }
        Ok(Self {
            sys,
            active,
            hbar,
            starts,
            diagonals,
            amplitude_residual,
        })
    }
}

/// `r₀ = ⟨Φ|[H̄, R]|Φ⟩ / ω` of each root.
fn reference_weights(hbar: &Hbar, roots: &Roots) -> Result<Vec<f64>> {
    let sector = roots.plan.sector;
    let mut r0 = Vec::with_capacity(roots.plan.roots);
    for (x, energy) in roots.vectors.iter().zip(&roots.energies) {
        let (r1, r2) = sector.expand(x)?;
        let weight = hbar.reference_product(&r1, &r2) / energy;
        if !weight.is_finite() {
            return Err(QError::Numeric {
                operation: "eom-ccsd".into(),
                message: format!(
                    "a {} root has excitation energy {energy:e} Eh, for which the reference \
                     weight r0 is not defined",
                    sector.spin.label()
                ),
            });
        }
        r0.push(weight);
    }
    Ok(r0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_out_of_range_are_refused_by_field() {
        let field = |settings: EomSettings| match check_settings(&settings) {
            Err(QError::InvalidInput { field, .. }) => field,
            other => panic!("expected a refusal, got {other:?}"),
        };
        let base = EomSettings::default();
        assert!(check_settings(&base).is_ok());
        assert_eq!(
            field(EomSettings {
                energy_tolerance: 0.0,
                ..base
            }),
            "corr.eom.energy_tolerance"
        );
        assert_eq!(
            field(EomSettings {
                residual_tolerance: f64::NAN,
                ..base
            }),
            "corr.eom.residual_tolerance"
        );
        assert_eq!(
            field(EomSettings {
                max_iterations: 0,
                ..base
            }),
            "corr.eom.max_iterations"
        );
        assert_eq!(
            field(EomSettings {
                singlets: 0,
                triplets: 0,
                ..base
            }),
            "corr.eom.singlets"
        );
    }

    #[test]
    fn a_plan_never_exceeds_the_sector_and_refuses_what_cannot_fit() {
        let base = EomSettings::default();
        // One occupied, one virtual: one single and one double for a
        // singlet, one single for a triplet.
        let singlet = plan(Spin::Singlet, 1, 1, 2, &base).expect("plan");
        assert_eq!((singlet.guesses, singlet.subspace), (2, 2));
        assert_eq!(
            plan(Spin::Triplet, 1, 1, 1, &base).expect("plan").subspace,
            1
        );
        for (spin, roots, field) in [
            (Spin::Singlet, 3, "corr.eom.singlets"),
            (Spin::Triplet, 2, "corr.eom.triplets"),
        ] {
            let error = plan(spin, 1, 1, roots, &base).expect_err("too many");
            assert!(matches!(&error, QError::InvalidInput { field: f, .. } if f == field));
        }
        // A larger sector: defaults, then explicit sizes that cannot work.
        let roomy = plan(Spin::Singlet, 4, 8, 3, &base).expect("plan");
        assert_eq!((roomy.guesses, roomy.subspace), (7, 19));
        for (settings, field) in [
            (
                EomSettings {
                    guess_vectors: Some(2),
                    ..base
                },
                "corr.eom.guess_vectors",
            ),
            (
                EomSettings {
                    max_subspace: Some(6),
                    ..base
                },
                "corr.eom.max_subspace",
            ),
            (
                EomSettings {
                    guess_vectors: Some(3),
                    max_subspace: Some(7),
                    ..base
                },
                "corr.eom.max_subspace",
            ),
        ] {
            let error = plan(Spin::Singlet, 4, 8, 3, &settings).expect_err("refused");
            assert!(
                matches!(&error, QError::InvalidInput { field: f, .. } if f == field),
                "{error:?}"
            );
        }
        assert_eq!(
            plan(
                Spin::Singlet,
                5,
                10,
                3,
                &EomSettings {
                    max_subspace: Some(MAX_SUBSPACE + 1),
                    ..base
                }
            )
            .expect_err("ceiling")
            .code(),
            "UNSUPPORTED"
        );
    }

    #[test]
    fn the_workspace_is_a_whole_number_of_mebibytes_and_grows_with_the_problem() {
        let base = EomSettings::default();
        let small = workspace_bytes(1, 3, &base).expect("small");
        assert_eq!(small, 1 << 20);
        let water = workspace_bytes(5, 19, &base).expect("water");
        // The spin-orbital particle block alone is (2·19)⁴ doubles.
        assert!(water >= 8 * 38_u64.pow(4));
        assert_eq!(water % (1 << 20), 0);
        assert!(workspace_bytes(10, 50, &base).expect("larger") > water);
        assert!(workspace_bytes(10, 54, &base).is_ok());
        let more_roots = EomSettings {
            singlets: 12,
            triplets: 12,
            ..base
        };
        assert!(workspace_bytes(5, 19, &more_roots).expect("roots") > water);
        for (o, v, code) in [
            (0, 4, "INVALID_INPUT"),
            (4, 0, "INVALID_INPUT"),
            (10, 55, "UNSUPPORTED"),
            (usize::MAX, usize::MAX, "UNSUPPORTED"),
        ] {
            assert_eq!(
                workspace_bytes(o, v, &base).expect_err("refused").code(),
                code
            );
        }
    }

    #[test]
    fn the_largest_entries_come_out_in_order_with_ties_by_index() {
        let values = [0.1, -0.5, 0.5, 0.3, -0.05];
        let kept = largest(values.iter().copied().enumerate(), 3);
        assert_eq!(kept, vec![(1, -0.5), (2, 0.5), (3, 0.3)]);
    }

    #[test]
    fn the_budget_is_exact_for_two_electrons_and_wider_for_a_double_excitation() {
        let ccsd_budget = {
            let mut budget = Budget::new();
            budget.push(ErrorTerm::symmetric(
                TermKind::Numeric,
                3e-9,
                ConfidenceBasis::Heuristic,
            ));
            budget
        };
        let method = |two: bool, weight: f64| -> ErrorTerm {
            let mut ccsd = empty_ccsd();
            ccsd.budget = ccsd_budget.clone();
            budget_for(two, weight, 1e-10, &ccsd).terms[0].clone()
        };
        assert_eq!(method(true, 0.1).plus.to_bits(), 0.0_f64.to_bits());
        let single = method(false, 0.95);
        let double = method(false, 0.40);
        assert!((single.plus - 0.3 * HARTREE_PER_EV).abs() < 1e-15);
        assert!((double.plus - 1.0 * HARTREE_PER_EV).abs() < 1e-15);
        for term in [&single, &double] {
            assert_eq!(term.basis, ConfidenceBasis::Heuristic);
            assert!(
                term.source
                    .as_deref()
                    .is_some_and(|s| s.contains("uncalibrated"))
            );
        }
        // The numeric term is the looser of the two convergences.
        let mut ccsd = empty_ccsd();
        ccsd.budget = ccsd_budget;
        let numeric = budget_for(false, 0.9, 1e-10, &ccsd).terms[1].clone();
        assert_eq!(
            (numeric.kind, numeric.plus.to_bits()),
            (TermKind::Numeric, 3e-9_f64.to_bits())
        );
        assert_eq!(
            budget_for(false, 0.9, 1e-7, &ccsd).terms[1].plus.to_bits(),
            1e-7_f64.to_bits()
        );
    }

    fn empty_ccsd() -> CcsdResult {
        CcsdResult {
            correlation: 0.0,
            reference_energy: 0.0,
            mp2_correlation: None,
            t1_diagnostic: 0.0,
            largest_singles: Vec::new(),
            largest_doubles: Vec::new(),
            t1: Vec::new(),
            t2: Vec::new(),
            active_occupied: 0,
            virtuals: 0,
            frozen_core: 0,
            iterations: 0,
            residual_norm: 0.0,
            history: Vec::new(),
            brillouin_violation: 0.0,
            off_diagonal_fock: 0.0,
            canonical: true,
            budget: Budget::new(),
        }
    }
}
