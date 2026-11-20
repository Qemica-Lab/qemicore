//! Multireference second-order perturbation theory on a CASSCF reference:
//! the classical baseline a quantum estimate of a strongly correlated system
//! has to be set beside.
//!
//! Two methods, each its own module with its own card:
//!
//! - [`nevpt2`] — n-electron valence state perturbation theory with Dyall's
//!   zeroth-order Hamiltonian: strongly contracted, and on request partially
//!   contracted and uncontracted.
//! - [`caspt2`] — internally contracted CASPT2 with the generalised Fock
//!   operator as zeroth-order Hamiltonian, with optional real or imaginary
//!   level shift, IPEA shift and regularisers of the diagonal denominators.
//!
//! and [`run`], which evaluates the requested ones on one converged
//! [`CasscfResult`] and lays the energies out side by side.
//! [`factorized`] evaluates the same theories from three-index integral
//! factors, with no four-index array over the orbitals.
//!
//! # How they are evaluated
//!
//! By explicit determinant algebra, not by reduced-density-matrix formulas.
//! Perturber and internally contracted functions are vectors built by
//! applying excitation operators to the reference; norms, overlaps and
//! zeroth-order matrix elements are taken directly. No three- or
//! four-particle density matrix is formed, so none of their contractions
//! can be wrong. There are two ways of holding those vectors:
//!
//! - **Factored** (`mrpt/factored.rs`; the default of both theories). A
//!   function is held as its active part alone — a vector over one sector
//!   of the active orbitals — with the core and external labels carried by
//!   the integrals. For NEVPT2 that is the whole story, because the Dyall
//!   Hamiltonian is diagonal outside the active space. The generalised
//!   Fock operator of CASPT2 is not: it couples functions with different
//!   labels, and there the coupling is carried by small tables between
//!   label sets and the first-order equations are solved iteratively
//!   (`mrpt/factored/caspt2.rs`). The cost is that of the active sectors
//!   times the number of label sets, and the total number of orbitals is
//!   bounded by memory ([`nevpt2::orbital_ceiling`],
//!   [`caspt2::orbital_ceiling`]), not by a bit string.
//! - **The determinant frame** (`mrpt/frame.rs`; either theory on request,
//!   as the reference implementation). `H|0⟩` is formed by applying the
//!   Hamiltonian to the reference in the determinant space of *all*
//!   orbitals. It is a small-system method: [`FRAME_ORBITALS`] orbitals
//!   and [`MAX_SUPPORT`] amplitudes, and for CASPT2
//!   [`caspt2::MAX_FUNCTIONS`].
//!
//! Both are bounded in the active space by the dense determinant ceiling of
//! [`crate::casci`] for every active sector with up to two electrons added
//! or removed.
//!
//! # History
//!
//! An earlier bounded strongly contracted correction over a tree of
//! determinants (32 orbitals, a first-order support of 131072) gave the
//! strongly contracted energy of [`nevpt2`] to roundoff wherever it ran and
//! nothing more; removed 2026-11-18.
//!
//! # Conventions
//!
//! Real orthonormal spatial orbitals; chemists' integrals `(pq|rs)` flat as
//! `((p·n+q)·n+r)·n+s`; determinants as bit strings with alpha and beta
//! interleaved, as in [`crate::casci`]. Energies are electronic, in Hartree,
//! with the Hamiltonian's constant included once; [`run`] adds the nuclear
//! repulsion of the CASSCF result. The reference is the lowest state of the
//! `(N_α, N_β)` sector in the supplied orbitals, solved here from the
//! supplied integrals: for CASSCF orbitals that is the CASSCF state, and
//! [`run`] refuses when its energy is not the CASSCF energy.
//! [`nevpt2::run_root`] and [`caspt2::run_report_root`] take another state
//! instead — state `k` of the lowest states of the sector's own spin
//! ([`casci::Root`]) — and [`run_states`] corrects each state of a
//! state-averaged CASSCF that way, state-specifically, in the averaged
//! orbitals. [`run_multistate`] couples those states instead, through the
//! effective Hamiltonian of MS-, XMS- or XDW-CASPT2, as
//! [`run_quasidegenerate`] does for NEVPT2.

use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::dense::Matrix;

use crate::{
    active::{ActiveHamiltonian, ActiveSpace},
    casci::{self, Sector},
    casscf::CasscfResult,
};

pub mod caspt2;
mod contracted;
mod factored;
pub mod factorized;
mod frame;
mod ipea;
pub mod nevpt2;

pub use caspt2::Caspt2Result;
pub use nevpt2::Nevpt2Result;

/// Ceiling on the determinant amplitudes of the first-order space, summed
/// over its blocks. Not a screening threshold: a larger space is refused.
pub const MAX_SUPPORT: usize = 1 << 24;

/// Ceiling on the total number of orbitals of the determinant frame, which
/// writes core, active and external orbitals as bits of one string: either
/// theory when its `Evaluation::Frame` is asked for.
pub const FRAME_ORBITALS: usize = 32;

// The frame solves its reference through the Dyall operator, whose own
// ceiling is the same word.
const _: () = assert!(FRAME_ORBITALS == crate::dyall::MAX_ORBITALS);

/// Largest residual `‖P_CAS H|0⟩ − E|0⟩‖`, relative to the larger of one
/// Hartree and the reference's energy scale, of a reference accepted after
/// the semicanonical rotation.
pub const REFERENCE_TOLERANCE: f64 = 1e-9;

/// Denominator below which a perturbation expansion is reported as
/// suspect, in Hartree. Not a refusal; the same figure as
/// [`crate::mp2::SMALL_GAP`].
pub const SMALL_DENOMINATOR: f64 = 0.1;

/// Squared coupling `|⟨k|H|0⟩|²` to a zeroth-order state, relative to the
/// squared norm of `H|0⟩` outside the active space, at or below which the
/// coupling is roundoff — a state of another symmetry. Such a state does
/// not count towards the smallest denominator, and when it lies at or under
/// the reference it is left out of the sum; a larger coupling to a state
/// at or under the reference is refused.
pub const COUPLING_FLOOR: f64 = 1e-20;

/// Fraction of the second-order energy budgeted as the method error of a
/// multireference second-order theory.
///
/// A heuristic, labelled as one on the term, and uncalibrated: second-order
/// theories on an adequate active space usually leave less than this of the
/// correlation they treat, and on an inadequate one can leave more.
pub const METHOD_ERROR_FRACTION: f64 = 0.25;

/// Squared norm below which an internally contracted function is discarded
/// before the overlap matrix is formed.
pub const NORM_THRESHOLD: f64 = 1e-10;

/// Default eigenvalue of the unit-diagonal overlap matrix of a block of
/// internally contracted functions below which a direction is discarded as
/// linearly dependent.
pub const OVERLAP_THRESHOLD: f64 = 1e-8;

/// The eight classes of the first-order interacting space, by how many
/// electrons leave the core and how many reach the external orbitals.
///
/// The superscript of `V` is the change in the number of active electrons;
/// `i, j` are core, `a, b` external orbitals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Class {
    /// `V(0)_{ij,ab}`: two core electrons to two external orbitals.
    TwoCoreTwoExternal,
    /// `V(−1)_{i,ab}`: one core and one active electron to two external orbitals.
    CoreTwoExternal,
    /// `V(+1)_{ij,a}`: two core electrons to one external and one active orbital.
    TwoCoreExternal,
    /// `V(−2)_{ab}`: two active electrons to two external orbitals.
    TwoExternal,
    /// `V(+2)_{ij}`: two core electrons to the active orbitals.
    TwoCore,
    /// `V(0)_{i,a}`: one core electron out and one external electron in,
    /// with any rearrangement of the active electrons.
    CoreExternal,
    /// `V(−1)_{a}`: one active electron to an external orbital.
    External,
    /// `V(+1)_{i}`: one core electron to the active orbitals.
    Core,
}

impl Class {
    /// Every class, in the order per-class energies are reported.
    pub const ALL: [Self; 8] = [
        Self::TwoCoreTwoExternal,
        Self::CoreTwoExternal,
        Self::TwoCoreExternal,
        Self::TwoExternal,
        Self::TwoCore,
        Self::CoreExternal,
        Self::External,
        Self::Core,
    ];

    /// Position in [`Self::ALL`].
    #[must_use]
    pub fn index(self) -> usize {
        self as usize
    }

    /// The conventional name.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::TwoCoreTwoExternal => "V(0)_ij,ab",
            Self::CoreTwoExternal => "V(-1)_i,ab",
            Self::TwoCoreExternal => "V(+1)_ij,a",
            Self::TwoExternal => "V(-2)_ab",
            Self::TwoCore => "V(+2)_ij",
            Self::CoreExternal => "V(0)_i,a",
            Self::External => "V(-1)_a",
            Self::Core => "V(+1)_i",
        }
    }

    /// Electrons removed from the core.
    #[must_use]
    pub fn core_holes(self) -> usize {
        match self {
            Self::TwoCoreTwoExternal | Self::TwoCoreExternal | Self::TwoCore => 2,
            Self::CoreTwoExternal | Self::CoreExternal | Self::Core => 1,
            Self::TwoExternal | Self::External => 0,
        }
    }

    /// Electrons placed in external orbitals.
    #[must_use]
    pub fn external_electrons(self) -> usize {
        match self {
            Self::TwoCoreTwoExternal | Self::CoreTwoExternal | Self::TwoExternal => 2,
            Self::TwoCoreExternal | Self::CoreExternal | Self::External => 1,
            Self::TwoCore | Self::Core => 0,
        }
    }

    /// The class with these counts, when there is one.
    #[must_use]
    pub fn from_counts(core_holes: usize, external_electrons: usize) -> Option<Self> {
        Self::ALL.into_iter().find(|class| {
            class.core_holes() == core_holes && class.external_electrons() == external_electrons
        })
    }
}

/// What a multireference perturbation theory is evaluated on.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// One- and two-electron integrals over *all* orbitals, with the constant
    /// to carry into the energies: [`CasscfResult::orbital_hamiltonian`].
    pub hamiltonian: &'a ActiveHamiltonian,
    /// The core/active partition of those orbitals; the rest are external.
    pub space: &'a ActiveSpace,
    /// Active electrons by spin.
    pub sector: Sector,
}

impl<'a> Reference<'a> {
    /// The reference a converged CASSCF defines.
    #[must_use]
    pub fn from_casscf(result: &'a CasscfResult) -> Self {
        Self {
            hamiltonian: &result.orbital_hamiltonian,
            space: &result.space,
            sector: result.sector,
        }
    }
}

/// The all-orbital Hamiltonian a [`Reference`] reads, rebuilt from
/// orbital-pair factors in the same orbitals:
/// `(pq|rs) = Σ_L W^L_pq W^L_rs`, summed in the order the factors are given.
///
/// For a caller that holds its integrals as such factors and wants the dense
/// evaluation of a small orbital frame; `one_body` is not core-folded and
/// `constant` is carried as given. This allocates the `n⁴` array, checked
/// against the memory budget and not reserved: the result is the caller's.
/// [`factorized`] is the route that never forms it, for factors over the
/// basis functions with a stated origin.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for a one-body matrix or a
/// factor that is not `n × n` and finite, or a constant that is not finite;
/// [`qemicore_common::QError::MemoryExceeded`] when the array does not fit;
/// [`qemicore_common::QError::Cancelled`] on cancellation.
pub fn hamiltonian_from_pair_factors(
    ctx: &Ctx,
    one_body: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    constant: f64,
) -> Result<ActiveHamiltonian> {
    ctx.check_cancelled()?;
    let n = one_body.rows();
    if one_body.cols() != n || !one_body.all_finite() || !constant.is_finite() {
        return Err(frame::invalid(
            "corr.mrpt.factors",
            "the one-body matrix must be square and finite, and the constant finite".into(),
        ));
    }
    if vectors
        .iter()
        .any(|vector| vector.rows() != n || vector.cols() != n || !vector.all_finite())
    {
        return Err(frame::invalid(
            "corr.mrpt.factors",
            format!("every orbital-pair factor must be {n} x {n} and finite"),
        ));
    }
    let pairs = n * n;
    let bytes = (pairs as u64)
        .checked_mul(pairs as u64)
        .and_then(|count| count.checked_mul(8))
        .ok_or_else(|| {
            frame::invalid(
                "corr.mrpt.factors",
                format!("the integral array over {n} orbitals overflows a byte count"),
            )
        })?;
    ctx.memory().check(bytes)?;
    let mut two_body = vec![0.0; pairs * pairs];
    let mut flat = vec![0.0; pairs];
    for vector in vectors {
        ctx.check_cancelled()?;
        for p in 0..n {
            for q in 0..n {
                flat[p * n + q] = vector.get(p, q);
            }
        }
        for (row, &left) in two_body.chunks_exact_mut(pairs).zip(&flat) {
            for (value, &right) in row.iter_mut().zip(&flat) {
                *value += left * right;
            }
        }
    }
    Ok(ActiveHamiltonian {
        one_body: one_body.clone(),
        two_body,
        core_energy: constant,
    })
}

/// Which theories [`run`] evaluates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// NEVPT2 with these settings, or `None` to skip it.
    pub nevpt2: Option<nevpt2::Settings>,
    /// CASPT2 with these settings, or `None` to skip it.
    pub caspt2: Option<caspt2::Settings>,
}

impl Default for Settings {
    /// Strongly contracted NEVPT2 only: it has no parameter to choose.
    fn default() -> Self {
        Self {
            nevpt2: Some(nevpt2::Settings::default()),
            caspt2: None,
        }
    }
}

/// One line of the baseline.
#[derive(Debug, Clone)]
pub struct Entry {
    /// The method, with the options that define its number: `"CASSCF"`,
    /// `"SC-NEVPT2"`, `"CASPT2 (real shift 0.3)"`.
    pub method: String,
    /// Total energy, nuclear repulsion included.
    pub energy_total: f64,
    /// Second-order energy; zero for the CASSCF line.
    pub correction: f64,
    /// Error budget of this line.
    pub budget: Budget,
}

/// The multireference baseline of one CASSCF state.
#[derive(Debug, Clone)]
pub struct Baseline {
    /// Nuclear repulsion carried over from the CASSCF result.
    pub energy_nuclear: f64,
    /// CASSCF first, then each evaluated theory.
    pub entries: Vec<Entry>,
    /// The NEVPT2 result in full, when it was requested.
    pub nevpt2: Option<Nevpt2Result>,
    /// The CASPT2 result in full, when it was requested.
    pub caspt2: Option<Caspt2Result>,
}

/// Largest difference between the CASSCF energy and the energy of the
/// reference re-solved in the CASSCF orbitals that [`run`] accepts, relative
/// to the larger of one Hartree and the energy.
pub const CASSCF_ENERGY_TOLERANCE: f64 = 1e-8;

/// The heuristic method-error term of a second-order energy.
pub(crate) fn method_term(name: &str, correction: f64) -> ErrorTerm {
    ErrorTerm {
        kind: TermKind::Method,
        minus: METHOD_ERROR_FRACTION * correction.abs(),
        plus: METHOD_ERROR_FRACTION * correction.abs(),
        basis: ConfidenceBasis::Heuristic,
        coverage: None,
        calibration: None,
        source: Some(format!(
            "{name} omits third and higher orders and correlation the active space misses at \
             second order; {METHOD_ERROR_FRACTION} of the second-order energy, uncalibrated"
        )),
    }
}

fn entry(
    casscf: &CasscfResult,
    method: String,
    electronic: f64,
    correction: f64,
    own: &Budget,
) -> Entry {
    let mut budget = Budget::new();
    budget.terms.extend(own.terms.iter().cloned());
    budget.terms.extend(casscf.budget.terms.iter().cloned());
    Entry {
        method,
        energy_total: electronic + casscf.energy_nuclear,
        correction,
        budget,
    }
}

/// Evaluate the requested multireference perturbation theories on a
/// converged CASSCF state and return them beside the CASSCF energy.
///
/// Each theory re-solves the reference from
/// [`CasscfResult::orbital_hamiltonian`]; the energy it finds must be the
/// CASSCF energy to [`CASSCF_ENERGY_TOLERANCE`]. The entries are in a fixed
/// order — CASSCF, SC-NEVPT2, PC-NEVPT2, uncontracted NEVPT2, CASPT2 — and
/// carry each theory's own budget terms followed by the CASSCF convergence
/// term. The budgets hold heuristics only; no entry is a bound.
///
/// # Errors
/// Everything [`nevpt2::run`] and [`caspt2::run`] return,
/// [`qemicore_common::QError::Numeric`] when a theory's reference is not the
/// CASSCF state, and [`qemicore_common::QError::Unsupported`] for a
/// state-averaged CASSCF, which [`run_states`] evaluates.
pub fn run(ctx: &Ctx, casscf: &CasscfResult, settings: &Settings) -> Result<Baseline> {
    let ctx = ctx.child("corr/mrpt");
    ctx.check_cancelled()?;
    if casscf.state_average.is_some() {
        return Err(qemicore_common::QError::Unsupported {
            what: "one multireference baseline of a state-averaged CASSCF: the energy of the \
                   average is a weighted sum of states, and each state is corrected on its own"
                .into(),
            hint: Some("evaluate each state of the average with mrpt::run_states".into()),
        });
    }
    baseline(
        &ctx,
        casscf,
        settings,
        casci::Root::Lowest,
        casscf.energy_total,
        casscf.energy_electronic,
    )
}

/// Evaluate the requested theories on each state of a state-averaged
/// CASSCF, in the averaged orbitals: one [`Baseline`] per state, in the
/// order of [`CasscfResult::state_average`].
///
/// Each state is corrected state-specifically — the theory's zeroth-order
/// Hamiltonian and semicanonical orbitals built from that state's own
/// density, as for a state-specific CASSCF — on the reference
/// [`casci::Root::OfSpin`] names: state `k` of the `N` lowest states of the
/// sector's spin, re-solved in [`CasscfResult::orbital_hamiltonian`] and
/// held to that state's CASSCF energy to [`CASSCF_ENERGY_TOLERANCE`]. Each
/// baseline's CASSCF line is the state's own energy, and its budget the
/// CASSCF one, which carries the state-average omission. No state is
/// coupled to another: this is not a multi-state theory.
///
/// Within a degenerate level the averaged states are one orthonormal basis
/// of it among many, and a state-specific correction is not invariant to
/// that choice unless the level's states are images of one another under a
/// symmetry of the Hamiltonian, as the components of a spatial multiplet
/// are.
///
/// # Errors
/// As [`run`], with [`qemicore_common::QError::InvalidInput`] for a CASSCF
/// that is not state-averaged.
pub fn run_states(ctx: &Ctx, casscf: &CasscfResult, settings: &Settings) -> Result<Vec<Baseline>> {
    let ctx = ctx.child("corr/mrpt");
    ctx.check_cancelled()?;
    let Some(states) = casscf.state_average.as_ref() else {
        return Err(qemicore_common::QError::InvalidInput {
            field: "casscf.state_average".into(),
            message: "a state-specific CASSCF has one state: evaluate it with mrpt::run".into(),
        });
    };
    let count = states.len();
    states
        .iter()
        .enumerate()
        .map(|(index, state)| {
            baseline(
                &ctx,
                casscf,
                settings,
                casci::Root::OfSpin { index, count },
                state.energy_total,
                state.energy_total - casscf.energy_nuclear,
            )
        })
        .collect()
}

/// Quasi-degenerate SC-NEVPT2 over the states of a state-averaged CASSCF
/// ([`nevpt2::run_quasidegenerate`]): the effective Hamiltonian over the
/// averaged states, its diagonal each state's own SC-NEVPT2 total (as
/// [`run_states`] gives it) and its eigenvalues the QD-NEVPT2 energies, all
/// total energies with the nuclear repulsion.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for a state-specific CASSCF or
/// settings without NEVPT2, and the refusals of
/// [`nevpt2::run_quasidegenerate`].
pub fn run_quasidegenerate(
    ctx: &Ctx,
    casscf: &CasscfResult,
    settings: &Settings,
) -> Result<nevpt2::QuasiDegenerate> {
    let ctx = ctx.child("corr/mrpt");
    ctx.check_cancelled()?;
    let (Some(states), Some(own)) = (casscf.state_average.as_ref(), settings.nevpt2.as_ref())
    else {
        return Err(qemicore_common::QError::InvalidInput {
            field: "casscf.state_average".into(),
            message: "QD-NEVPT2 couples the states of a state-averaged CASSCF with NEVPT2 \
                      settings"
                .into(),
        });
    };
    let reference = Reference::from_casscf(casscf);
    let mut found = nevpt2::run_quasidegenerate(&ctx, &reference, states.len(), own)?;
    let nuclear = casscf.energy_nuclear;
    for value in found.diagonal.iter_mut().chain(found.energies.iter_mut()) {
        *value += nuclear;
    }
    for i in 0..states.len() {
        found
            .effective
            .set(i, i, found.effective.get(i, i) + nuclear);
    }
    Ok(found)
}

/// [`run_quasidegenerate`] with the states coupled through their first-order
/// functions of the contraction asked for
/// ([`nevpt2::run_quasidegenerate_contracted`]): QD-NEVPT2 with the
/// partially contracted functions, its diagonal each state's PC-NEVPT2
/// total, or — with [`nevpt2::Contraction::Strong`] — [`run_quasidegenerate`]
/// itself.
///
/// # Errors
/// As [`run_quasidegenerate`].
pub fn run_quasidegenerate_contracted(
    ctx: &Ctx,
    casscf: &CasscfResult,
    settings: &Settings,
    contraction: nevpt2::Contraction,
) -> Result<nevpt2::QuasiDegenerate> {
    let ctx = ctx.child("corr/mrpt");
    ctx.check_cancelled()?;
    let (Some(states), Some(own)) = (casscf.state_average.as_ref(), settings.nevpt2.as_ref())
    else {
        return Err(qemicore_common::QError::InvalidInput {
            field: "casscf.state_average".into(),
            message: "QD-NEVPT2 couples the states of a state-averaged CASSCF with NEVPT2 \
                      settings"
                .into(),
        });
    };
    let reference = Reference::from_casscf(casscf);
    let mut found =
        nevpt2::run_quasidegenerate_contracted(&ctx, &reference, states.len(), contraction, own)?;
    let nuclear = casscf.energy_nuclear;
    for value in found.diagonal.iter_mut().chain(found.energies.iter_mut()) {
        *value += nuclear;
    }
    for i in 0..states.len() {
        found
            .effective
            .set(i, i, found.effective.get(i, i) + nuclear);
    }
    Ok(found)
}

/// Multi-state CASPT2 over the states of a state-averaged CASSCF
/// ([`caspt2::run_multistate`]): the effective Hamiltonian over the averaged
/// states — or, for XMS and XDW, over their rotation — with its eigenvalues
/// the multi-state energies. The CAS energies, the diagonal of the
/// effective Hamiltonian and its eigenvalues are total energies with the
/// nuclear repulsion; each state's [`Caspt2Result`] stays electronic, as in
/// a [`Baseline`].
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for a state-specific CASSCF or
/// settings without CASPT2; [`qemicore_common::QError::Numeric`] when a
/// state of the model space re-solved in the CASSCF orbitals does not have
/// its CASSCF energy to [`CASSCF_ENERGY_TOLERANCE`]; and the refusals of
/// [`caspt2::run_multistate`].
pub fn run_multistate(
    ctx: &Ctx,
    casscf: &CasscfResult,
    settings: &Settings,
    variant: caspt2::Variant,
) -> Result<caspt2::MultiState> {
    let ctx = ctx.child("corr/mrpt");
    ctx.check_cancelled()?;
    let (Some(states), Some(own)) = (casscf.state_average.as_ref(), settings.caspt2.as_ref())
    else {
        return Err(qemicore_common::QError::InvalidInput {
            field: "casscf.state_average".into(),
            message: "multi-state CASPT2 couples the states of a state-averaged CASSCF with \
                      CASPT2 settings"
                .into(),
        });
    };
    let reference = Reference::from_casscf(casscf);
    let mut found = caspt2::run_multistate(&ctx, &reference, states.len(), variant, own)?;
    let nuclear = casscf.energy_nuclear;
    for (state, &energy) in states.iter().zip(&found.cas_energies) {
        let electronic = state.energy_total - nuclear;
        if (energy - electronic).abs() > CASSCF_ENERGY_TOLERANCE * electronic.abs().max(1.0) {
            return Err(frame::numeric(
                "corr/mrpt",
                format!(
                    "a state of the model space re-solved in the CASSCF orbitals has energy \
                     {energy}, not the CASSCF energy {electronic}"
                ),
            ));
        }
    }
    for value in found
        .cas_energies
        .iter_mut()
        .chain(found.energies.iter_mut())
    {
        *value += nuclear;
    }
    for i in 0..states.len() {
        found
            .effective
            .set(i, i, found.effective.get(i, i) + nuclear);
    }
    Ok(found)
}

/// The baseline of the state `root` names, whose CASSCF energies are
/// `energy_total` and `electronic`.
fn baseline(
    ctx: &Ctx,
    casscf: &CasscfResult,
    settings: &Settings,
    root: casci::Root,
    energy_total: f64,
    electronic: f64,
) -> Result<Baseline> {
    let reference = Reference::from_casscf(casscf);
    let same_state = |energy: f64| -> Result<()> {
        let scale = electronic.abs().max(1.0);
        if (energy - electronic).abs() > CASSCF_ENERGY_TOLERANCE * scale {
            return Err(frame::numeric(
                "corr/mrpt",
                format!(
                    "the reference state re-solved in the CASSCF orbitals has energy {energy}, \
                     not the CASSCF energy {electronic}"
                ),
            ));
        }
        Ok(())
    };
    let mut entries = vec![Entry {
        method: "CASSCF".into(),
        energy_total,
        correction: 0.0,
        budget: casscf.budget.clone(),
    }];
    let nevpt2 = match &settings.nevpt2 {
        Some(own) => {
            let result = nevpt2::run_root(ctx, &reference, root, own)?;
            same_state(result.reference_energy)?;
            let variants = [
                ("SC-NEVPT2", Some(&result.strongly_contracted)),
                ("PC-NEVPT2", result.partially_contracted.as_ref()),
                ("uncontracted NEVPT2", result.uncontracted.as_ref()),
            ];
            for (name, variant) in variants {
                if let Some(variant) = variant {
                    let mut budget = Budget::new();
                    budget.push(method_term(name, variant.correction));
                    entries.push(entry(
                        casscf,
                        name.into(),
                        variant.total,
                        variant.correction,
                        &budget,
                    ));
                }
            }
            Some(result)
        }
        None => None,
    };
    let caspt2 = match &settings.caspt2 {
        Some(own) => {
            let result = caspt2::run_report_root(ctx, &reference, root, own)?.result;
            same_state(result.reference_energy)?;
            entries.push(entry(
                casscf,
                result.label(),
                result.total,
                result.correction,
                &result.budget,
            ));
            Some(result)
        }
        None => None,
    };
    Ok(Baseline {
        energy_nuclear: casscf.energy_nuclear,
        entries,
        nevpt2,
        caspt2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three orbitals, two symmetric factors and a symmetric one-body
    /// matrix with well separated levels.
    fn model() -> (Matrix<f64>, Vec<Matrix<f64>>) {
        let symmetric = |values: [f64; 6]| {
            let mut out = Matrix::square(3);
            let mut next = values.into_iter();
            for p in 0..3 {
                for q in 0..=p {
                    let value = next.next().expect("six values");
                    out.set(p, q, value);
                    out.set(q, p, value);
                }
            }
            out
        };
        (
            symmetric([-1.2, 0.05, -0.4, 0.02, -0.03, 0.9]),
            vec![
                symmetric([0.7, 0.11, 0.6, -0.07, 0.09, 0.5]),
                symmetric([0.2, -0.13, -0.1, 0.17, 0.05, 0.3]),
            ],
        )
    }

    #[test]
    fn pair_factors_rebuild_the_integrals_a_reference_reads() {
        let ctx = Ctx::new();
        let (one, vectors) = model();
        let h = hamiltonian_from_pair_factors(&ctx, &one, &vectors, 0.25).expect("rebuilt");
        assert_eq!(h.one_body.as_slice(), one.as_slice());
        assert_eq!(h.core_energy.to_bits(), 0.25_f64.to_bits());
        for p in 0..3 {
            for q in 0..3 {
                for r in 0..3 {
                    for s in 0..3 {
                        let expected = vectors[0].get(p, q) * vectors[0].get(r, s)
                            + vectors[1].get(p, q) * vectors[1].get(r, s);
                        let found = h.two_body[((p * 3 + q) * 3 + r) * 3 + s];
                        assert_eq!(found.to_bits(), expected.to_bits(), "({p}{q}|{r}{s})");
                    }
                }
            }
        }

        // Two electrons in the lower two orbitals, the third external: the
        // strongly contracted energy of the rebuilt Hamiltonian lowers the
        // fixed-orbital CASCI energy and carries the constant once.
        let space = ActiveSpace {
            core: vec![],
            active: vec![0, 1],
            electrons: 2,
        };
        let reference = Reference {
            hamiltonian: &h,
            space: &space,
            sector: Sector { alpha: 1, beta: 1 },
        };
        let found = nevpt2::run(&ctx, &reference, &nevpt2::Settings::default()).expect("nevpt2");
        let correction = found.strongly_contracted.correction;
        assert!(correction < -1e-6 && correction > -0.1, "{correction}");
        assert!(found.perturbers > 0);
        assert!(found.strongly_contracted.smallest_denominator.expect("gap") > 0.0);
        let unshifted = hamiltonian_from_pair_factors(&ctx, &one, &vectors, 0.0).expect("rebuilt");
        let other = nevpt2::run(
            &ctx,
            &Reference {
                hamiltonian: &unshifted,
                ..reference
            },
            &nevpt2::Settings::default(),
        )
        .expect("nevpt2");
        assert!((found.reference_energy - other.reference_energy - 0.25).abs() < 1e-13);
        assert!((correction - other.strongly_contracted.correction).abs() < 1e-13);
    }

    #[test]
    fn malformed_pair_factors_are_refused() {
        let ctx = Ctx::new();
        let (one, vectors) = model();
        let code = |result: Result<ActiveHamiltonian>| result.expect_err("refused").code();
        let narrow = vec![Matrix::square(2)];
        assert_eq!(
            code(hamiltonian_from_pair_factors(&ctx, &one, &narrow, 0.0)),
            "INVALID_INPUT"
        );
        let mut poisoned = vectors.clone();
        poisoned[1].set(0, 2, f64::NAN);
        assert_eq!(
            code(hamiltonian_from_pair_factors(&ctx, &one, &poisoned, 0.0)),
            "INVALID_INPUT"
        );
        assert_eq!(
            code(hamiltonian_from_pair_factors(
                &ctx,
                &one,
                &vectors,
                f64::INFINITY
            )),
            "INVALID_INPUT"
        );
        let starved = Ctx::new().with_memory_limit(8 * 81 - 1);
        assert_eq!(
            code(hamiltonian_from_pair_factors(&starved, &one, &vectors, 0.0)),
            "MEM_EXCEEDED"
        );
    }
}
