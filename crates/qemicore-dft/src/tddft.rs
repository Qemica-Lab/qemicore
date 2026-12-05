//! Linear-response excited states of a closed-shell reference.
//!
//! Two methods, each its own carded module:
//!
//! | Module | Problem | Solver |
//! |---|---|---|
//! | [`tda`] | `A X = ω X` | block Davidson |
//! | [`casida`] | `(A−B)(A+B)\|X+Y⟩ = ω²\|X+Y⟩` | Hermitian-form Davidson (pure functionals), paired-vector Davidson (hybrids, TDHF) |
//!
//! [`solvent`] runs either in a dielectric continuum: nonequilibrium
//! linear-response and perturbative state-specific (ptSS/cLR) solvation of
//! vertical excitations.
//!
//! With full exact exchange and no functional these are CIS and TDHF (RPA);
//! [`tda::cis`] and [`casida::tdhf`] expose them by name and refuse a
//! Kohn–Sham reference.
//!
//! # The matrices
//!
//! For real canonical orbitals `i, j` occupied and `a, b` virtual, with
//! chemists' integrals `(pq|rs)` and exact-exchange fraction `c_x`:
//!
//! ```text
//! singlet  A = δδ(ε_a − ε_i) + 2(ia|jb) − c_x (ij|ab) + (ia|f_αα + f_αβ|jb)
//!          B =                 2(ia|jb) − c_x (ib|ja) + (ia|f_αα + f_αβ|jb)
//! triplet  A = δδ(ε_a − ε_i)            − c_x (ij|ab) + (ia|f_αα − f_αβ|jb)
//!          B =                          − c_x (ib|ja) + (ia|f_αα − f_αβ|jb)
//! ```
//!
//! `f_στ` is the semilocal kernel `∂²E_xc/∂ρ_σ∂ρ_τ` with its gradient terms.
//! `A + B` is the real orbital Hessian (the one [`qemicore_scf::soscf::Rhf`]
//! and [`qemicore_scf::soscf::RhfTriplet`] apply, up to their factors of four
//! and two) plus the kernel, and `A − B` is the imaginary-rotation Hessian
//! ([`qemicore_scf::soscf::RhfComplex`]), which a semilocal kernel does not
//! enter. Neither is ever formed on the production path: [`operator`] applies
//! them to trial vectors through the caller's
//! [`qemicore_tensor::mean_field::TwoElectron`] provider and
//! [`qemicore_scf::fock::FockResponse`] kernel.
//!
//! # Vectors
//!
//! Every amplitude vector is flat, indexed `i * n_virtual + a` — the
//! column-major storage of the `n_virtual × n_occupied` rotation block the SCF
//! crate uses. Orbital indices are those of [`Reference::coefficients`], which
//! are the caller's orbitals made canonical within the occupied and the
//! virtual block.
//!
//! # What is not here
//!
//! Open-shell references, spin-flip excitations, excited-state gradients,
//! range-separated and meta-GGA kernels: [`OutOfScope`] names each and is what
//! a caller returns for them. A velocity-gauge transition dipole needs
//! `⟨μ|∇|ν⟩`, which the integral engine does not provide, so only the length
//! gauge is reported.

use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::units::HARTREE_PER_EV;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;

pub mod casida;
pub mod davidson;
pub mod dense;
pub mod operator;
pub mod properties;
pub mod reference;
pub mod solvent;
pub mod spectrum;
pub mod tda;

pub use reference::{Determinant, Input, Molecular, Reference};

/// `h c` in electronvolt nanometres, from the exact SI values of `h`, `c` and
/// `e`: a wavelength is this over the excitation energy in eV.
pub const EV_NANOMETRES: f64 = 1_239.841_984_332;

/// Residual at which a guard root counts as resolved, in Hartree: the looser
/// of this and the requested tolerance. Guards exist so that a lower root has
/// time to surface, and are not reported.
pub const GUARD_TOLERANCE: f64 = 1e-3;

/// Smallest automatic subspace. A space of at most this many occupied–virtual
/// pairs is diagonalized outright: every pair is a starting vector.
pub const AUTOMATIC_SUBSPACE: usize = 48;

/// Largest subspace any solve may hold. The projected eigenproblem is dense in
/// the subspace, so this is also the ceiling on a full-spectrum solve.
pub const SUBSPACE_CEILING: usize = 1024;

/// Spin symmetry of the excited states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spin {
    /// Spin-conserving singlet excitations: dipole-allowed from the ground state.
    Singlet,
    /// The `M_S = 0` component of triplet excitations: spin-forbidden.
    Triplet,
}

impl Spin {
    /// Lower-case name for messages.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Singlet => "singlet",
            Self::Triplet => "triplet",
        }
    }
}

/// Which approximation produced a set of states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Configuration interaction singles: TDA on a Hartree–Fock reference.
    Cis,
    /// Tamm–Dancoff approximation on a Kohn–Sham reference.
    Tda,
    /// Time-dependent Hartree–Fock (RPA with exchange).
    Tdhf,
    /// Full linear-response TDDFT (Casida's equation).
    Tddft,
}

impl Method {
    /// Display name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Cis => "CIS",
            Self::Tda => "TDA",
            Self::Tdhf => "TDHF",
            Self::Tddft => "TDDFT",
        }
    }
}

/// What to solve for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Number of lowest states wanted.
    pub roots: usize,
    /// Their spin symmetry.
    pub spin: Spin,
    /// Residual norm, in Hartree, at which a state is converged.
    pub tolerance: f64,
    /// Davidson iterations allowed.
    pub max_iterations: u32,
    /// Largest subspace before a restart; `0` chooses
    /// `max(AUTOMATIC_SUBSPACE, 16 * (roots + guard_roots))`, capped at the
    /// excitation space and at [`SUBSPACE_CEILING`]. Sixteen per followed
    /// root because the paired solve of [`casida`] adds two vectors per root
    /// and iteration, and restarts are what its convergence is most
    /// sensitive to: on a 240-pair model, 86 iterations with room for four
    /// vectors per root, 26 with ten, 19 with no restart at all. (Measured
    /// with a probe while this was written; the probe is not in the tree.)
    /// Thirty-two per root was tried on caffeine in def2-SVP (9945 pairs,
    /// five roots, 2026-12-02): no restart and 270 products where sixteen
    /// restarts once and takes 284, a twentieth, while every space between
    /// the two sizes would be diagonalized outright, a product a pair.
    pub max_subspace: usize,
    /// Extra roots followed above the requested ones and resolved only to
    /// [`GUARD_TOLERANCE`], so that a root the starting vectors did not span
    /// can surface before the solve is called converged.
    pub guard_roots: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            roots: 3,
            spin: Spin::Singlet,
            tolerance: 1e-6,
            max_iterations: 100,
            max_subspace: 0,
            guard_roots: 2,
        }
    }
}

impl Settings {
    /// Roots the solve follows over `dimension` excitations: requested and guards.
    pub(crate) fn followed(&self, dimension: usize) -> usize {
        self.roots.saturating_add(self.guard_roots).min(dimension)
    }

    /// Check the request against an excitation space of `dimension` pairs and
    /// return the subspace capacity the solve will use.
    ///
    /// # Errors
    /// Refuses zero roots, more roots than the space holds, a non-positive or
    /// nonfinite tolerance, zero iterations, and a subspace that is above
    /// [`SUBSPACE_CEILING`] or too small to hold the followed roots and their
    /// corrections.
    pub fn capacity(&self, dimension: usize) -> Result<usize> {
        let invalid = |field: &str, message: String| QError::InvalidInput {
            field: format!("tddft.{field}"),
            message,
        };
        if self.roots == 0 {
            return Err(invalid("roots", "at least one root is required".into()));
        }
        if self.roots > dimension {
            return Err(invalid(
                "roots",
                format!(
                    "{} roots requested but the excitation space holds {dimension} \
                     occupied-virtual pairs",
                    self.roots
                ),
            ));
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(invalid(
                "tolerance",
                "the residual tolerance must be finite and positive".into(),
            ));
        }
        if self.max_iterations == 0 {
            return Err(invalid(
                "max_iterations",
                "at least one iteration is required".into(),
            ));
        }
        let followed = self.followed(dimension);
        // Enough for a restart: the Ritz vectors kept (two per root in the
        // paired solve) and a correction for each of them.
        let needed = followed.saturating_mul(4);
        let wanted = if self.max_subspace == 0 {
            AUTOMATIC_SUBSPACE.max(followed.saturating_mul(16))
        } else {
            self.max_subspace
        };
        if wanted >= dimension {
            if dimension > SUBSPACE_CEILING {
                return Err(invalid(
                    "max_subspace",
                    format!(
                        "a subspace of all {dimension} excitations is above the ceiling of \
                         {SUBSPACE_CEILING}"
                    ),
                ));
            }
            return Ok(dimension);
        }
        if wanted > SUBSPACE_CEILING {
            return Err(invalid(
                "max_subspace",
                format!(
                    "{followed} followed roots need a subspace of {wanted}, above the ceiling of \
                     {SUBSPACE_CEILING}; ask for fewer roots"
                ),
            ));
        }
        if wanted < needed {
            return Err(invalid(
                "max_subspace",
                format!(
                    "a subspace of {wanted} cannot hold {followed} followed roots and their \
                     corrections; at least {needed} is required"
                ),
            ));
        }
        Ok(wanted)
    }
}

/// One orbital pair's share of a state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Contribution {
    /// Occupied orbital, as a column of [`Reference::coefficients`].
    pub occupied: usize,
    /// Virtual orbital, as a column of [`Reference::coefficients`].
    pub virtual_orbital: usize,
    /// Excitation amplitude `X_ia`.
    pub excitation: f64,
    /// De-excitation amplitude `Y_ia`; zero in the Tamm–Dancoff approximation.
    pub deexcitation: f64,
    /// `X_ia² − Y_ia²`. The weights of a state sum to one over all pairs.
    pub weight: f64,
}

/// One excited state.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    /// Excitation energy `ω`, in Hartree.
    pub energy: f64,
    /// Residual norm the solve ended with, in Hartree.
    pub residual: f64,
    /// Excitation amplitudes `X`, indexed `i * n_virtual + a`.
    pub x: Vec<f64>,
    /// De-excitation amplitudes `Y`; `None` in the Tamm–Dancoff approximation.
    pub y: Option<Vec<f64>>,
    /// `⟨X|X⟩`.
    pub x_norm: f64,
    /// `⟨Y|Y⟩`; `⟨X|X⟩ − ⟨Y|Y⟩ = 1` is the normalisation.
    pub y_norm: f64,
    /// Length-gauge transition dipole `⟨0|μ|n⟩`, in atomic units (`e a₀`).
    /// Exactly zero for a triplet.
    pub transition_dipole: [f64; 3],
    /// `f = (2/3) ω |μ|²`. Exactly zero for a triplet.
    pub oscillator_strength: f64,
    /// Whether the transition is spin-forbidden from the singlet ground state.
    pub spin_forbidden: bool,
    /// The orbital pairs carrying most of the state, heaviest first.
    pub contributions: Vec<Contribution>,
}

impl State {
    /// Excitation energy in electronvolts.
    #[must_use]
    pub fn energy_ev(&self) -> f64 {
        self.energy / HARTREE_PER_EV
    }

    /// Vacuum wavelength of the transition in nanometres; infinite or
    /// negative for a state at or below the reference.
    #[must_use]
    pub fn wavelength_nm(&self) -> f64 {
        EV_NANOMETRES / self.energy_ev()
    }
}

/// The Thomas–Reiche–Kuhn sum of a singlet spectrum, length gauge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SumRule {
    /// `Σ_n f_n` over the **complete** spectrum of this problem in this basis,
    /// from its closed form: `(4/3) Σ_k d_kᵀ (A−B) d_k` for the full problem
    /// and `(4/3) Σ_k d_kᵀ A d_k` in the Tamm–Dancoff approximation, with
    /// `d_k` the occupied–virtual block of the position operator. It equals
    /// the electron count only in a complete basis.
    pub total: f64,
    /// `Σ_n f_n` over the states actually returned.
    pub recovered: f64,
    /// Electrons of the reference, for comparison.
    pub electrons: usize,
}

/// A set of excited states and how they were obtained.
#[derive(Debug, Clone)]
pub struct Excitations {
    /// The approximation.
    pub method: Method,
    /// Spin symmetry of the states.
    pub spin: Spin,
    /// States in ascending energy.
    pub states: Vec<State>,
    /// Occupied orbitals of the reference.
    pub occupied: usize,
    /// Virtual orbitals of the reference.
    pub virtuals: usize,
    /// The eigensolver, by name.
    pub algorithm: &'static str,
    /// What the solve did, iteration by iteration.
    pub history: Vec<davidson::Step>,
    /// Operator applications the eigensolver made: of `A` for [`tda`], of
    /// the Hermitian form for a pure functional, and of `A + B` and `A − B`
    /// counted separately for the paired solve. The three applications the
    /// sum rule costs are not included.
    pub products: usize,
    /// Subspace restarts.
    pub restarts: usize,
    /// Whether the subspace spanned the whole excitation space, so that the
    /// states are eigenpairs of the matrix to rounding and none can be missing.
    pub exhaustive: bool,
    /// Conditions a reader must know about: a non-positive root of a
    /// Tamm–Dancoff solve, a reference that is not Aufbau.
    pub warnings: Vec<String>,
    /// The sum rule; `None` for triplets.
    pub sum_rule: Option<SumRule>,
    /// Numerical terms only — see [`METHOD_ERROR`].
    pub budget: Budget,
    /// Why the budget has no method term.
    pub method_error: &'static str,
}

/// The statement attached to every result in place of a method-error term.
///
/// Linear-response errors depend on the functional and on the character of
/// the state (valence, Rydberg, charge transfer, double excitation) by more
/// than any single figure covers, and this engine holds no calibration set
/// for them. An omitted entry is the honest one.
pub const METHOD_ERROR: &str = "not estimated: the error of a TDA/TDDFT/CIS/TDHF excitation \
    energy against the exact one depends on the functional and the state's character and no \
    calibration for it exists here; the budget carries the eigensolver residual only";

/// Bytes a solve holds at its peak, excluding the provider's and the kernel's
/// own scratch: the subspace and its images under both operators
/// (`3 * capacity` vectors), the Ritz vectors, residuals and corrections of
/// the followed roots, the projected matrices, and a dozen AO-square matrices
/// of one operator application. `None` when that does not fit a `u64`.
#[must_use]
pub fn workspace_bytes(
    dimension: usize,
    functions: usize,
    capacity: usize,
    followed: usize,
) -> Option<u64> {
    let (dimension, functions) = (dimension as u64, functions as u64);
    let (capacity, followed) = (capacity as u64, followed as u64);
    let vectors = capacity
        .checked_mul(3)?
        .checked_add(followed.checked_mul(8)?)?
        .checked_add(8)?;
    vectors
        .checked_mul(dimension)?
        .checked_add(capacity.checked_mul(capacity)?.checked_mul(8)?)?
        .checked_add(functions.checked_mul(functions)?.checked_mul(12)?)?
        .checked_mul(8)
}

/// Admit a solve against the context's budget and hold its own share.
///
/// The combined peak — [`workspace_bytes`] and one kernel response — is
/// checked first, so a solve the budget cannot hold is refused before its
/// first product; the solver's share is then reserved until the solve ends.
pub(crate) fn admit<'c>(
    ctx: &'c Ctx,
    reference: &Reference<'_>,
    capacity: usize,
    followed: usize,
) -> Result<Reservation<'c>> {
    let overflow = || QError::InvalidInput {
        field: "tddft.workspace".into(),
        message: "excitation workspace size overflow".into(),
    };
    let own = workspace_bytes(
        reference.dimension(),
        reference.functions(),
        capacity,
        followed,
    )
    .ok_or_else(overflow)?;
    let kernel = match reference.kernel() {
        Some(kernel) => kernel.response_workspace_bytes()?,
        None => 0,
    };
    let environment = match reference.environment() {
        Some(environment) => environment.response_workspace_bytes()?,
        None => 0,
    };
    let responses = kernel.checked_add(environment).ok_or_else(overflow)?;
    ctx.memory()
        .check(own.checked_add(responses).ok_or_else(overflow)?)?;
    Reservation::new(ctx, own)
}

/// The budget of a set of states: the eigensolver residual and nothing else.
pub(crate) fn budget(states: &[State]) -> Budget {
    let mut budget = Budget::new();
    let residual = states.iter().fold(0.0_f64, |a, s| a.max(s.residual));
    budget.push(ErrorTerm {
        kind: TermKind::Numeric,
        minus: residual,
        plus: residual,
        basis: ConfidenceBasis::Heuristic,
        coverage: None,
        calibration: None,
        source: Some(
            "largest eigensolver residual norm among the returned states; the error of an \
             excitation energy is second order in it"
                .into(),
        ),
    });
    budget
}

/// Capabilities outside this module, each refused by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutOfScope {
    /// A UHF/UKS/ROHF reference.
    OpenShell,
    /// Spin-flip excitations.
    SpinFlip,
    /// Analytic excited-state nuclear gradients.
    StateGradient,
    /// A range-separated hybrid kernel (no such functional exists here).
    RangeSeparatedKernel,
    /// A meta-GGA kernel (no such functional exists here).
    MetaGgaKernel,
    /// The velocity-gauge transition dipole.
    VelocityGauge,
}

impl OutOfScope {
    /// The refusal a caller returns for this capability.
    #[must_use]
    pub fn refusal(self) -> QError {
        let (what, hint) = match self {
            Self::OpenShell => (
                "TDA/TDDFT on an open-shell (UHF/UKS/ROHF) reference",
                "only closed-shell RHF/RKS references are implemented",
            ),
            Self::SpinFlip => (
                "spin-flip TDA/TDDFT",
                "only spin-conserving singlet and triplet excitations of a closed shell are \
                 implemented",
            ),
            Self::StateGradient => (
                "excited-state nuclear gradients",
                "the Z-vector equations of TDA/TDDFT are not implemented; excitation energies \
                 are single-point only",
            ),
            Self::RangeSeparatedKernel => (
                "a range-separated exchange kernel in TDA/TDDFT",
                "no range-separated functional exists in the functional layer",
            ),
            Self::MetaGgaKernel => (
                "a meta-GGA exchange-correlation kernel in TDA/TDDFT",
                "the functional layer and its kernel are LDA and GGA only",
            ),
            Self::VelocityGauge => (
                "velocity-gauge transition dipoles",
                "the integral engine has no momentum integrals; the length gauge is reported",
            ),
        };
        QError::Unsupported {
            what: what.into(),
            hint: Some(hint.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_automatic_subspace_spans_a_small_space() {
        let settings = Settings::default();
        assert_eq!(settings.capacity(10).expect("capacity"), 10);
        assert_eq!(settings.capacity(5000).expect("capacity"), 16 * 5);
        let one = Settings {
            roots: 1,
            guard_roots: 0,
            ..settings
        };
        assert_eq!(one.capacity(5000).expect("capacity"), AUTOMATIC_SUBSPACE);
        let many = Settings {
            roots: 20,
            ..settings
        };
        assert_eq!(many.capacity(5000).expect("capacity"), 16 * 22);
    }

    #[test]
    fn malformed_requests_are_refused() {
        let base = Settings::default();
        let refused = |settings: Settings, dimension: usize| {
            matches!(
                settings.capacity(dimension),
                Err(QError::InvalidInput { .. })
            )
        };
        assert!(refused(Settings { roots: 0, ..base }, 10));
        assert!(refused(Settings { roots: 11, ..base }, 10));
        assert!(refused(
            Settings {
                tolerance: 0.0,
                ..base
            },
            10
        ));
        assert!(refused(
            Settings {
                tolerance: f64::NAN,
                ..base
            },
            10
        ));
        assert!(refused(
            Settings {
                max_iterations: 0,
                ..base
            },
            10
        ));
        // Too small to restart in, and too large to hold.
        assert!(refused(
            Settings {
                max_subspace: 8,
                ..base
            },
            500
        ));
        assert!(refused(
            Settings {
                max_subspace: SUBSPACE_CEILING + 1,
                ..base
            },
            5000
        ));
        assert!(refused(
            Settings {
                roots: 2000,
                ..base
            },
            5000
        ));
    }

    #[test]
    fn energies_convert_to_electronvolts_and_nanometres() {
        let state = State {
            energy: 0.25,
            residual: 0.0,
            x: vec![1.0],
            y: None,
            x_norm: 1.0,
            y_norm: 0.0,
            transition_dipole: [0.0; 3],
            oscillator_strength: 0.0,
            spin_forbidden: false,
            contributions: Vec::new(),
        };
        // 0.25 Eh = 6.802846561497 eV; 1239.841984332 / 6.802846561497 nm.
        assert!((state.energy_ev() - 6.802_846_561_497).abs() < 1e-9);
        assert!((state.wavelength_nm() - 182.253_410_116).abs() < 1e-6);
    }

    #[test]
    fn every_out_of_scope_capability_is_refused_by_name() {
        for (scope, word) in [
            (OutOfScope::OpenShell, "open-shell"),
            (OutOfScope::SpinFlip, "spin-flip"),
            (OutOfScope::StateGradient, "gradients"),
            (OutOfScope::RangeSeparatedKernel, "range-separated"),
            (OutOfScope::MetaGgaKernel, "meta-GGA"),
            (OutOfScope::VelocityGauge, "velocity-gauge"),
        ] {
            let QError::Unsupported { what, hint } = scope.refusal() else {
                panic!("{scope:?} is not refused as unsupported");
            };
            assert!(what.contains(word), "{what}");
            assert!(hint.is_some());
        }
    }
}
