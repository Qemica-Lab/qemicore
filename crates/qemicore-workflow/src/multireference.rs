//! Multireference jobs: `method.method = "CASSCF"`, `"NEVPT2"`, `"CASPT2"`
//! and `"SCI"`.
//!
//! The methods themselves live in [`qemicore_corr::casscf`],
//! [`qemicore_corr::mrpt`] and [`qemicore_corr::sci`], each with its own card.
//! This module is the job layer's side of them, in the shape
//! [`crate::coupled_cluster`] gives the single-reference family: which
//! requests name one of the four, which of those this build runs, and how a
//! converged reference and an active space become the block a result carries.
//!
//! # What runs
//!
//! A single-point energy (`task.prop = "energy"`) of an isolated molecule,
//! over the dense exact two-electron integrals or over three-index factors
//! of them (`Route`), in an active space taken from `task.active_space` — the
//! block resource estimates already read, resolved by the same rules
//! (`window`, `natural`, `avas`, `entropy`).
//!
//! - `CASSCF`, `NEVPT2` and `CASPT2` require the block. The orbitals are
//!   optimised for the lowest state of the active sector; the two
//!   perturbation theories are then evaluated on that state, by determinant
//!   algebra in the active space alone with the core and external labels on
//!   the integrals — bounded by memory and by CASSCF's own orbital ceiling,
//!   not by the width of a determinant. `method.multireference.evaluation =
//!   "frame"` asks for the reference implementation over determinants of
//!   every orbital instead, which is held to
//!   [`qemicore_corr::mrpt::FRAME_ORBITALS`].
//! - `SCI` accepts the block or, without it, takes every orbital above the
//!   frozen core. It keeps the reference's orbitals.
//!
//! # The factorised routes
//!
//! All four methods also run from three-index factors
//! ([`qemicore_corr::casscf::factorized`], [`qemicore_corr::mrpt::factorized`],
//! [`qemicore_corr::sci::factorized`]), which form neither the `nbf⁴` array
//! nor any `nmo⁴` one:
//!
//! - `engine.fock = "df"`: a density-fitted SCF over `engine.auxiliary` (a
//!   Coulomb-and-exchange fitting set), then CASSCF in the Hamiltonian fitted
//!   over the same set. `engine.auxiliary_correlation`, when given, names a
//!   second, correlation-fitting set the perturbation theory reads its
//!   labelled integrals from; absent, the one set serves both, which the
//!   methods measured to be as accurate.
//! - `engine.cholesky_threshold`: the exact SCF the job would otherwise run,
//!   dense or integral-direct, then pivoted Cholesky vectors at that
//!   threshold for everything.
//!
//! Unlike factorised coupled cluster, whose mean field is the SCF's own,
//! every two-electron term here is built from the factors: the orbitals are
//! optimised for the Hamiltonian the factors describe. The reference check is
//! therefore made in that Hamiltonian, with a tolerance that says so
//! (`reference_tolerance`).
//!
//! A correlation-fitting set must never serve as the mean-field set: the
//! methods measured a millihartree error from that, above the heuristic the
//! budget carries, and cannot detect it. `validate_request` refuses an
//! `engine.auxiliary` that names one, by name — the vendored basis metadata
//! records no role, so the rule is the list of vendored correlation-fitting
//! sets (`crate::settings::RI_FITTING_SETS`).
//!
//! # The configuration solver
//!
//! CASSCF solves its active sector with the dense determinant solver up to
//! [`casci::MAX_DETERMINANTS`] and with the direct one
//! ([`qemicore_corr::casci::direct`]: Davidson iteration on string-driven
//! products, densities from the same string tables) above;
//! `method.multireference.ci_solver` names one or the other. The member is
//! written into the canonical document only when it names a solver, so a
//! job without it has the identity it always had, and below the ceiling the
//! bits. The direct solver is bounded by the memory its formula asks for,
//! which the plan prices and the run admits. `method.multireference.optimizer`
//! names how CASSCF chooses its orbital step ([`casscf::Optimizer`]):
//! `default`, `quasi-newton` or `second-order`; it too is written into the
//! canonical document only when it names one of the last two, and what
//! those hold beside the default iteration
//! ([`casscf::optimizer_workspace_bytes`]) is priced and admitted with it.
//! NEVPT2 and CASPT2 read the
//! member for their CASSCF only: their perturbers are explicit vectors over
//! active sectors under the dense ceiling, and `admit_determinants` refuses
//! a larger reference space for them before the SCF.
//!
//! The ceiling of a factorised job is the methods' own `workspace_bytes`
//! against [`qemicore_corr::casscf::factorized::MAX_WORKSPACE_BYTES`], not
//! the dense form's orbital count or the stored orbital Hessian's
//! [`casscf::MAX_ROTATIONS`]: the factorised CASSCF applies its Hessian to
//! vectors and stores no rotation-by-rotation array. The `natural` and `entropy` selections read the dense array
//! here and are refused on these routes; `window` and `avas` read none.
//! The determinant-frame evaluation reads the dense array and refuses both
//! routes by name.
//!
//! Selected CI on these routes keeps the reference's orbitals, as on the
//! dense one: the core's mean field and the active Hamiltonian are assembled
//! from the factors ([`qemicore_corr::sci::factorized`]) and the selection is
//! the dense route's on that Hamiltonian. Its ceiling is the determinant
//! word's [`sci::MAX_ORBITALS`] active orbitals, enforced before the SCF; its
//! storage — [`sci::factorized::hamiltonian_workspace_bytes`] for the
//! assembly, then the selection's own — is admitted against the memory
//! budget. It reads one set of factors: the method cannot tell a
//! correlation-fitting set from a Coulomb-and-exchange one, so the rule above
//! is what keeps the former out, and `engine.auxiliary_correlation`, which
//! it would not read, is refused.
//!
//! # The reference, and the sector
//!
//! The starting orbitals are the job's own converged Hartree–Fock ones:
//! restricted for a closed shell, restricted open-shell (ROHF) for
//! `mol.mult > 1`. The sector is the high-spin one of the requested
//! multiplicity: with `N` active electrons and `mol.mult = 2S + 1`,
//! `N_α − N_β = 2S` and `N_α + N_β = N`, every singly occupied reference
//! orbital active. A count the multiplicity cannot make — an odd number of
//! electrons left beside the singly occupied orbitals, fewer active electrons
//! than those orbitals hold — is refused by the window rule that would have
//! to split a pair.
//!
//! The methods solve for the *lowest state of that sector*, and the sector
//! fixes the spin projection, not the total spin. A singlet job on a molecule
//! whose triplet lies lower returns the triplet's `M_S = 0` component, and
//! says so: `⟨S²⟩` is on the result beside the value the multiplicity implies,
//! and a difference above [`SPIN_TOLERANCE`] is a warning.
//!
//! # The UNO selection
//!
//! `task.active_space.selection = "uno"` on a closed-shell `CASSCF` energy
//! (`admit_uno` is the positive list) converges a UHF determinant with the
//! job's SCF settings and the stability analysis set to follow, and takes
//! [`qemicore_corr::active::uno::by_uno`] on the natural orbitals of its
//! charge density. Those orbitals do not contain the SCF's determinant, so
//! the reference check above cannot be made: the determinant CASSCF starts
//! from is held instead to its own energy contracted from the
//! atomic-orbital integrals, and the result's `multireference.uno` block
//! says so. A determinant that kept spin symmetry selects nothing and is a
//! numerical failure naming the member, never a substituted window.
//!
//! # State averaging
//!
//! `method.multireference.states` on `CASSCF`, `NEVPT2` and `CASPT2` (and
//! their `ECP-` forms) optimises the orbitals for the weighted average of
//! that many states
//! ([`qemicore_corr::casscf::run_state_averaged`]): the lowest states of the
//! sector *with the job's multiplicity*, so a singlet average holds singlets
//! and not the `M_S = 0` triplets between them, and `states = 1` is the
//! lowest state of that multiplicity. `weights` are relative, one per state,
//! equal when absent, and the canonical document carries them normalised.
//! `energy.total` is the average; `multireference.casscf.states` lists each
//! state. NEVPT2 and CASPT2 then correct each state of the average on its
//! own, in the averaged orbitals ([`qemicore_corr::mrpt::run_states`]):
//! the theory's zeroth-order Hamiltonian and semicanonical orbitals built
//! from that state's density, as for a state-specific CASSCF, and no state
//! coupled to another — unless `method.multireference.multistate = "qd"`
//! on NEVPT2 couples them by quasi-degenerate SC-NEVPT2
//! ([`qemicore_corr::mrpt::run_quasidegenerate`], the dense frame evaluation,
//! validated against ORCA; `multireference.perturbation.quasidegenerate`
//! carries the effective Hamiltonian, energies and mixing); with
//! `contraction = "pc"` the states are coupled through their partially
//! contracted first-order functions
//! ([`qemicore_corr::mrpt::run_quasidegenerate_contracted`]). On CASPT2,
//! `multistate = "ms"`, `"xms"` or `"xdw"` couples them by multi-state
//! CASPT2 ([`qemicore_corr::mrpt::run_multistate`]; the determinant frame,
//! the dense route, the energy only; no cross-program reference —
//! `multireference.perturbation.multistate` carries the references, the
//! effective Hamiltonian, its asymmetry before the `½(H + Hᵀ)`
//! symmetrisation, the energies and the mixing). None of the three is
//! offered on the ECP routes.
//! `multireference.perturbation.states` lists each state's baseline, and
//! `energy.total` and the baseline table are the weighted averages. The
//! factorised routes run the same average from their factors
//! ([`qemicore_corr::casscf::factorized::run_state_averaged`],
//! [`qemicore_corr::mrpt::factorized::run_states`]). A request for more states than the
//! active space holds of that multiplicity is refused before the SCF; one
//! whose last state would cut a degenerate level is refused when the level
//! is met.
//!
//! An open shell is offered with the `window` selection only. The other three
//! rules read MP2 natural orbitals or project the occupied space of a
//! closed-shell reference, and are not defined on a restricted open-shell
//! one.
//!
//! # CASPT2 options, and the pair-density energy
//!
//! `method.multireference.ipea_shift` and `method.multireference.regularizer`
//! are CASPT2's ([`caspt2::Settings::ipea`], [`caspt2::Regulariser`]): absent
//! they change nothing and are not written, so a job that names neither is
//! the document it was; with a level shift or a regulariser the result lists
//! the energy before its correction (`perturbation.uncorrected`). They were
//! checked against an independent implementation in the correlation crate
//! and against no other program.
//!
//! `method.method = "MC-PDFT"` ([`crate::mcpdft`]) is CASSCF followed by the
//! pair-density functional energy of each state; it reads this module's
//! CASSCF controls and `on_top`/`pdft_lambda`, and is admitted by its own
//! positive list as a single-point energy over the dense integrals.
//!
//! # Nuclear derivatives
//!
//! `task.prop = "gradient"`, `"optimize"`, `"saddle"`, `"irc"` and
//! `"frequencies"` on `CASSCF`, `NEVPT2` and `CASPT2` (since 2026-11-07) are
//! numerical, through `crate::numerical_derivatives`: central differences
//! of the method's total energy, the restricted reference, the active space
//! (by the job's rule) and the method re-run on the dense integrals at every
//! displaced geometry, and a Hessian by central differences of that
//! gradient. One state: the lowest, or the state a state average names with
//! `method.multireference.target` (counted from 0), whose energy in the
//! averaged orbitals — re-optimised at every displaced geometry — is the
//! state-averaged CASSCF state's surface (its NEVPT2/CASPT2 total for those
//! methods); `energy.total` and `multireference.reported` then name that
//! state, and the average stays in `casscf.states`. An untargeted average,
//! selected CI, the factorised routes and the threshold selections (`avas`,
//! `entropy`, whose space can change between displacements) are refused by
//! that door. Validated against PySCF's analytic CASSCF and state-averaged
//! CASSCF gradients and its central differences of SC-NEVPT2
//! (`tests/fixtures/mr-derivatives`, `tests/fixtures/sa-derivatives`).
//!
//! `task.prop = "dipole"` (since 2026-11-07) is the method's own dipole by
//! finite field (`crate::field_dipole`).
//!
//! # What is refused, and where
//!
//! Everything else, by name, in `validate_request`, which every entry point
//! of the crate calls before it routes the job — a cell, a retained
//! interaction, an effective core potential, an X2C Hamiltonian, a
//! functional, a solvent, embedding charges, a property other than the
//! energy, an accuracy target, an integral-direct reference with no
//! factorisation behind it, a fit and a decomposition together, a
//! correlation-fitting set as the mean-field set, a second fitting set for a
//! method with no perturbation theory, either factorised route for the
//! determinant frame, frozen natural orbitals, a basis-set ladder, counterpoise
//! and every analysis of the reference density. The same door refuses the
//! `method.multireference` block on a method that is not one of the four, a
//! member of it the named method does not read, and an FCIDUMP export
//! (`task.fcidump`) on a job with no active-space Hamiltonian to write.
//!
//! The ECP routes run CASSCF, NEVPT2 and CASPT2 — and a CASCI, which the
//! all-electron route does not offer as a job — through this module on their
//! own valence Hamiltonian (`evaluate_supplied`, `evaluate_casci`); their
//! names are `ECP-CASCI`, `ECP-CASSCF`, `ECP-NEVPT2` and `ECP-CASPT2`
//! (`crate::ecp::multireference`), and the refusal of `method.ecp` here points
//! to them.
//!
//! # What the result carries
//!
//! [`Energies::total`](qemicore_common::schema::result::Energies) is the total
//! energy of the method requested, and
//! [`CalcResult::multireference`](qemicore_common::schema::result::CalcResult)
//! the breakdown. `Energies::correlation` is that total less the job's own
//! Hartree–Fock energy. The second-order block `CalcResult::correlation` is
//! absent: its members are MP2 quantities.
//!
//! For selected CI the total is `E_var + E_PT2`, which is what the method's
//! own error term brackets; the variational energy is in the block, and the
//! block says which of the two the total is.
//!
//! The error budget is the SCF's own terms followed by the method's, as the
//! method emitted them: heuristics, labelled so, and for CASSCF an omission
//! naming the correlation outside the active space. Nothing is added here.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::error::{Severity, Warning};
use qemicore_common::schema::error_term::Budget;
use qemicore_common::schema::job::{
    FrozenCoreSpec, JobSpec, LevelShiftSpec, MultireferenceSpec, RegularizerSpec, SciTailSpec,
    SelectedCasscfSpec,
};
use qemicore_common::schema::result::UnoSelectionInfo;
use qemicore_common::schema::result::{
    ArraySymmetryInfo, BaselineEntry, CasscfInfo, CasscfState, ClassEnergy, FactorSet,
    HamiltonianSymmetryInfo, IntegralSymmetryInfo, LeadingDeterminant, LevelShiftInfo,
    MultiStateInfo, MultireferenceFactorization, MultireferenceInfo, MultireferenceSpace,
    PerturbationInfo, PerturbationSolve, PerturbedState, QuasiDegenerateInfo, RegularizerInfo,
    SelectedCasscfInfo, SelectedCasscfPt2, SelectedCiClosure, SelectedCiExtrapolation,
    SelectedCiInfo, SelectedCiPt2, SelectedCiRung, SelectedCiTail, SelectedSpaceInfo,
    SelectionCycleInfo, SmallDenominator, UncorrectedEnergy,
};
use qemicore_common::{QError, Result};
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::ao2mo::symmetry::{self as integral_symmetry, IntegralSymmetry};
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::casscf::factorized::{self as casscf_factorized, FactorizedCasscf};
use qemicore_corr::casscf::{self, CasscfResult};
use qemicore_corr::cc::factorized::{
    self as cc_factorized, Factorization, FactorizationKind, Factors,
};
use qemicore_corr::mrpt::{self, caspt2, factorized as mrpt_factorized, nevpt2};
use qemicore_corr::sci::{self, SciResult};
use qemicore_ints::{IntegralEngine, MdEngine};
use qemicore_mol::{Molecule, Occupation};
use qemicore_scf::rhf::RhfResult;
use qemicore_scf::rohf::RohfResult;
use qemicore_tensor::dense::Matrix;

use crate::settings::ActiveSpaceSettings;

pub(crate) mod orbitals;

/// The method names this module answers to, as a result's level spells them.
pub const METHODS: [&str; 4] = ["CASSCF", "NEVPT2", "CASPT2", "SCI"];

/// The warning raised when the optimised active space no longer holds an
/// orbital the job started from (`multireference.casscf.start_retained`).
pub const MOVED_WARNING: &str = "ACTIVE_SPACE_MOVED";
/// The warning raised when a CASPT2 denominator is under
/// [`mrpt::SMALL_DENOMINATOR`].
pub const INTRUDER_WARNING: &str = "CASPT2_INTRUDER";
/// The warning raised when a NEVPT2 denominator is under
/// [`mrpt::SMALL_DENOMINATOR`].
pub const SMALL_DENOMINATOR_WARNING: &str = "NEVPT2_SMALL_DENOMINATOR";
/// The warning raised when a selected CI met states below the one it
/// returned.
pub const STATES_BELOW_WARNING: &str = "SCI_STATES_BELOW";
/// The warning raised when the state found does not have the spin the job's
/// multiplicity asks for.
pub const SPIN_WARNING: &str = "MULTIREFERENCE_SPIN_STATE";

/// The warning raised when the rounding of an integral transformation was
/// averaged out of an array's permutational symmetry.
pub const SYMMETRISED_WARNING: &str = "MULTIREFERENCE_INTEGRALS_SYMMETRISED";

/// Largest `|⟨S²⟩ − S(S + 1)|` that passes without [`SPIN_WARNING`].
///
/// The figure the executor already applies to an unrestricted determinant's
/// spin contamination. A complete active space gives spin eigenfunctions, so
/// for CASSCF the difference is either rounding or at least 2 — the gap to
/// the next multiplicity — and any tolerance between separates them; a
/// selected space is not closed under spin flips, and there this is how much
/// mixing passes unremarked.
pub const SPIN_TOLERANCE: f64 = 0.1;

/// How many determinants of largest weight a result lists.
pub const LISTED_DETERMINANTS: usize = 5;

/// Which multireference method a job names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Method {
    /// Complete-active-space SCF.
    Casscf,
    /// NEVPT2 on a CASSCF state.
    Nevpt2,
    /// CASPT2 on a CASSCF state.
    Caspt2,
    /// Selected configuration interaction in the reference's orbitals.
    Sci,
    /// Multiconfiguration pair-density functional theory on a CASSCF state
    /// ([`crate::mcpdft`]).
    Pdft,
}

impl Method {
    /// The method a name spells, case-insensitively, or `None` for every
    /// other method.
    pub(crate) fn parse(method: &str) -> Option<Self> {
        [
            Self::Casscf,
            Self::Nevpt2,
            Self::Caspt2,
            Self::Sci,
            Self::Pdft,
        ]
        .into_iter()
        .find(|candidate| method.eq_ignore_ascii_case(candidate.label()))
    }

    /// The canonical spelling: what the run id is taken over and what the
    /// result's level reports.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Casscf => METHODS[0],
            Self::Nevpt2 => METHODS[1],
            Self::Caspt2 => METHODS[2],
            Self::Sci => METHODS[3],
            Self::Pdft => crate::mcpdft::METHOD,
        }
    }

    /// Whether the method optimises orbitals: all but selected CI.
    pub(crate) const fn optimises_orbitals(self) -> bool {
        !matches!(self, Self::Sci)
    }
}

/// The multireference method a job names, if it names one.
pub(crate) fn requested(spec: &JobSpec) -> Option<Method> {
    Method::parse(&spec.method.method)
}

/// Whether a job names one of the four methods; for the routes that only
/// need to know.
pub(crate) fn is_requested(spec: &JobSpec) -> bool {
    requested(spec).is_some()
}

/// How a multireference job reads the two-electron integrals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Route {
    /// The dense exact four-index array.
    Dense,
    /// Three-index factors fitted over the Coulomb-and-exchange set of a
    /// density-fitted SCF (`engine.fock = "df"`), with a second set for the
    /// perturbation theory's labelled integrals when one is named.
    Fitted,
    /// Pivoted Cholesky vectors at this threshold, in Hartree
    /// (`engine.cholesky_threshold`).
    Cholesky(f64),
}

/// The route a multireference job takes. Read after [`validate_request`],
/// which refuses the two factorisations together.
pub(crate) fn route(spec: &JobSpec) -> Route {
    if spec.engine.fock.as_deref() == Some("df") {
        Route::Fitted
    } else if let Some(threshold) = spec.engine.cholesky_threshold {
        Route::Cholesky(threshold)
    } else {
        Route::Dense
    }
}

/// What the factors of a factorised selected CI stand for, as its result
/// states it.
pub const FACTORISED_SCI_HAMILTONIAN: &str = "the core's mean field and the active Hamiltonian \
    are built from the factors, in the reference's own orbitals; the selection and its \
    second-order correction are the dense route's on that Hamiltonian, and the reference \
    determinant is checked against the SCF's energy in the factorised Hamiltonian";

/// What the factors of a factorised orbital-optimising job stand for, as its
/// result states it.
pub const FACTORISED_HAMILTONIAN: &str = "every two-electron term is built from the factors: the \
    core's mean field, the active Hamiltonian, the orbital gradient and Hessian, and the labelled \
    integrals of the perturbation theory unless a second set is named for them. The orbitals are \
    stationary for the Hamiltonian the factors describe, and the reference determinant is \
    checked against the SCF's energy in that Hamiltonian";

/// The vector counts a factorised job is admitted and planned with: the
/// mean-field set first, then the set the perturbation theory's labelled
/// integrals are read from (the same count when one set serves both).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Vectors {
    /// Counts the job has no fewer than: what the refusal before the SCF is
    /// decided from.
    pub(crate) admitted: Counts,
    /// The counts a plan's memory figure is priced at.
    pub(crate) planned: Counts,
}

/// The vectors of the one or two sets of factors a job holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Vectors of the set every mean-field quantity is built from.
    pub(crate) mean_field: usize,
    /// Vectors of the second set, when the perturbation theory reads its
    /// labelled integrals from one.
    pub(crate) correlation: Option<usize>,
}

/// The vector counts of a job's route over `functions` basis functions, or
/// `None` for the dense route.
///
/// A fit keeps no more vectors than its auxiliary basis has functions, which
/// is known before anything runs. The rank of a decomposition is known only
/// when it has run: it is planned at
/// [`crate::coupled_cluster::PLANNED_CHOLESKY_VECTORS_PER_FUNCTION`] vectors
/// a function — a planning figure, labelled as one — and refused before the
/// SCF only for what no rank could fit.
///
/// # Errors
/// An auxiliary basis that cannot be built on the molecule.
pub(crate) fn job_vectors(
    spec: &JobSpec,
    mol: &Molecule,
    functions: usize,
) -> Result<Option<Vectors>> {
    match route(spec) {
        Route::Dense => Ok(None),
        Route::Fitted => {
            let count =
                |name: &str| -> Result<usize> { Ok(BasisSet::build(name, mol)?.n_functions()) };
            let mean_field = count(
                spec.engine
                    .auxiliary
                    .as_deref()
                    .unwrap_or(qemicore_scf::driver::DEFAULT_AUXILIARY),
            )?;
            let correlation = spec
                .engine
                .auxiliary_correlation
                .as_deref()
                .map(count)
                .transpose()?;
            let counts = Counts {
                mean_field,
                correlation,
            };
            Ok(Some(Vectors {
                admitted: counts,
                planned: counts,
            }))
        }
        Route::Cholesky(_) => {
            let pairs = functions.saturating_mul(functions.saturating_add(1)) / 2;
            let planned = functions
                .saturating_mul(crate::coupled_cluster::PLANNED_CHOLESKY_VECTORS_PER_FUNCTION)
                .min(pairs)
                .max(1);
            Ok(Some(Vectors {
                admitted: Counts {
                    mean_field: 1,
                    correlation: None,
                },
                planned: Counts {
                    mean_field: planned,
                    correlation: None,
                },
            }))
        }
    }
}

/// Whether `name` is one of the vendored correlation-fitting sets.
///
/// By name: the vendored basis files and their manifest record no role, so
/// the list of correlation-fitting sets this build vendors
/// ([`crate::settings::RI_FITTING_SETS`]) is the whole of the rule. A name
/// the library does not know is left to the resolver, which refuses it.
fn is_correlation_fitting_set(name: &str) -> bool {
    qemicore_basis::library::canonical_name(name)
        .is_ok_and(|canonical| crate::settings::RI_FITTING_SETS.contains(&canonical))
}

/// Which contraction of the NEVPT2 first-order space a job reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Contraction {
    /// Strongly contracted.
    Strong,
    /// Partially contracted.
    Partial,
    /// Uncontracted.
    Uncontracted,
}

/// The spellings of [`Contraction`], with the label the baseline gives each.
const CONTRACTIONS: [(&str, Contraction, &str); 3] = [
    ("sc", Contraction::Strong, "SC-NEVPT2"),
    ("pc", Contraction::Partial, "PC-NEVPT2"),
    ("uc", Contraction::Uncontracted, "uncontracted NEVPT2"),
];

impl Contraction {
    fn name(self) -> &'static str {
        CONTRACTIONS
            .iter()
            .find(|(_, contraction, _)| *contraction == self)
            .map_or("sc", |(name, _, _)| name)
    }

    fn baseline_label(self) -> &'static str {
        CONTRACTIONS
            .iter()
            .find(|(_, contraction, _)| *contraction == self)
            .map_or("SC-NEVPT2", |(_, _, label)| label)
    }
}

/// The spellings of [`caspt2::Regulariser`], each with its constructor.
const REGULARISERS: [(&str, fn(f64) -> caspt2::Regulariser); 3] = [
    ("imaginary_diagonal", caspt2::Regulariser::Imaginary),
    ("sigma1", caspt2::Regulariser::SigmaOne),
    ("sigma2", caspt2::Regulariser::SigmaTwo),
];

/// The spelling and parameter of a regulariser; `None` for none.
fn regulariser_name(regulariser: caspt2::Regulariser) -> Option<(&'static str, f64)> {
    match regulariser {
        caspt2::Regulariser::None => None,
        caspt2::Regulariser::Imaginary(value) => Some((REGULARISERS[0].0, value)),
        caspt2::Regulariser::SigmaOne(value) => Some((REGULARISERS[1].0, value)),
        caspt2::Regulariser::SigmaTwo(value) => Some((REGULARISERS[2].0, value)),
    }
}

/// The spellings of [`sci::Criterion`].
const CRITERIA: [(&str, sci::Criterion); 2] = [
    ("heat-bath", sci::Criterion::HeatBath),
    ("perturbative", sci::Criterion::Perturbative),
];

fn criterion_name(criterion: sci::Criterion) -> &'static str {
    CRITERIA
        .iter()
        .find(|(_, candidate)| *candidate == criterion)
        .map_or("heat-bath", |(name, _)| name)
}

/// How a job asks for the second-order energy to be evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Evaluation {
    /// Determinant algebra in the active space only: bounded by memory.
    Factored,
    /// Explicit vectors over determinants of every orbital: the reference
    /// implementation, bounded by [`mrpt::FRAME_ORBITALS`].
    Frame,
}

/// The spellings of [`Evaluation`].
const EVALUATIONS: [(&str, Evaluation); 2] = [
    ("factored", Evaluation::Factored),
    ("frame", Evaluation::Frame),
];

impl Evaluation {
    /// The evaluation a spelling names, case-insensitively.
    fn parse(name: &str) -> Result<Self> {
        EVALUATIONS
            .iter()
            .find(|(spelling, _)| spelling.eq_ignore_ascii_case(name))
            .map(|(_, evaluation)| *evaluation)
            .ok_or_else(|| {
                invalid(
                    "method.multireference.evaluation",
                    format!("expected one of factored, frame; got {name:?}"),
                )
            })
    }

    fn name(self) -> &'static str {
        EVALUATIONS
            .iter()
            .find(|(_, evaluation)| *evaluation == self)
            .map_or("factored", |(name, _)| name)
    }
}

/// The controls a job's multireference calculation runs with: the methods'
/// own defaults with whatever `method.multireference` set written over them.
///
/// The frozen core is not here. It is `method.frozen_core`, resolved by the
/// settings resolver as for every correlated method, and joins these when
/// the calculation is dispatched.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Controls {
    /// CASSCF convergence; the trust radii are the method's defaults.
    pub(crate) casscf: casscf::Settings,
    /// The NEVPT2 contraction reported.
    pub(crate) contraction: Contraction,
    /// The CASPT2 level shift.
    pub(crate) shift: caspt2::Shift,
    /// The CASPT2 IPEA shift of the zeroth-order Hamiltonian, in Hartree;
    /// zero is the unmodified one.
    pub(crate) ipea: f64,
    /// The CASPT2 regulariser of the diagonal denominators.
    pub(crate) regulariser: caspt2::Regulariser,
    /// Selected-CI thresholds and ceilings; the eigensolver's own tolerance
    /// and iteration limit are the method's defaults.
    pub(crate) sci: sci::Settings,
    /// What the selected CI is asked for beyond its settings: batches and a
    /// sampled tail of the perturbative stage, the spin closure and the
    /// search of the Hamiltonian's elements. The library's defaults unless
    /// the job names one.
    pub(crate) sci_options: sci::Options,
    /// The selection thresholds of an extrapolation ladder
    /// (`method.multireference.extrapolate`), when the job names one.
    pub(crate) ladder: Option<Vec<f64>>,
    /// How NEVPT2 or CASPT2 is evaluated, when the job says; `None` runs the
    /// methods' own default, the factored evaluation, and leaves the
    /// document as it was.
    pub(crate) evaluation: Option<Evaluation>,
    /// The states a CASSCF averages over, when the job names
    /// `method.multireference.states`; `None` is the lowest state of the
    /// sector.
    pub(crate) states: Option<casscf::StateAverage>,
    /// The state of the average whose energy the job reports, when the job
    /// names `method.multireference.target`.
    pub(crate) target: Option<usize>,
    /// Whether NEVPT2 couples the averaged states (`multistate = "qd"`).
    pub(crate) quasidegenerate: bool,
    /// The multi-state CASPT2 that couples the averaged states
    /// (`multistate = "ms"`, `"xms"` or `"xdw"`), when the job asks for one.
    pub(crate) multistate: Option<caspt2::Variant>,
    /// How the factored NEVPT2 holds its two largest families
    /// (`intermediates`).
    pub(crate) intermediates: nevpt2::Intermediates,
    /// The on-top functional, the wavefunction fraction and the quadrature
    /// of an MC-PDFT job; `None` for every other method.
    pub(crate) pdft: Option<crate::mcpdft::Controls>,
    /// The determinant selection of a CASSCF on a selected wavefunction
    /// (`method.multireference.selected`); `None` is the complete active
    /// space, the calculation every CASSCF job ran before the block
    /// existed.
    pub(crate) selected: Option<casscf::Selection>,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

/// The members of `method.multireference` and the methods that read each.
fn members(block: &MultireferenceSpec) -> [(&'static str, bool, &'static [Method]); 28] {
    const ORBITALS: &[Method] = &[Method::Casscf, Method::Nevpt2, Method::Caspt2, Method::Pdft];
    const ALL: &[Method] = &[
        Method::Casscf,
        Method::Nevpt2,
        Method::Caspt2,
        Method::Sci,
        Method::Pdft,
    ];
    const SELECTED: &[Method] = &[Method::Sci];
    [
        (
            "energy_tolerance",
            block.energy_tolerance.is_some(),
            ORBITALS,
        ),
        (
            "gradient_tolerance",
            block.gradient_tolerance.is_some(),
            ORBITALS,
        ),
        ("max_iterations", block.max_iterations.is_some(), ALL),
        (
            "contraction",
            block.contraction.is_some(),
            &[Method::Nevpt2],
        ),
        ("shift", block.shift.is_some(), &[Method::Caspt2]),
        ("ipea_shift", block.ipea_shift.is_some(), &[Method::Caspt2]),
        (
            "regularizer",
            block.regularizer.is_some(),
            &[Method::Caspt2],
        ),
        ("on_top", block.on_top.is_some(), &[Method::Pdft]),
        ("pdft_lambda", block.pdft_lambda.is_some(), &[Method::Pdft]),
        ("epsilon1", block.epsilon1.is_some(), SELECTED),
        ("epsilon2", block.epsilon2.is_some(), SELECTED),
        ("criterion", block.criterion.is_some(), SELECTED),
        (
            "max_determinants",
            block.max_determinants.is_some(),
            SELECTED,
        ),
        ("max_external", block.max_external.is_some(), SELECTED),
        ("pt2_batch", block.pt2_batch.is_some(), SELECTED),
        ("pt2_tail", block.pt2_tail.is_some(), SELECTED),
        ("spin_closure", block.spin_closure.is_some(), SELECTED),
        ("extrapolate", block.extrapolate.is_some(), SELECTED),
        (
            "evaluation",
            block.evaluation.is_some(),
            &[Method::Nevpt2, Method::Caspt2],
        ),
        ("states", block.states.is_some(), ORBITALS),
        ("weights", block.weights.is_some(), ORBITALS),
        ("target", block.target.is_some(), ORBITALS),
        (
            "multistate",
            block.multistate.is_some(),
            &[Method::Nevpt2, Method::Caspt2],
        ),
        (
            "multistate_exponent",
            block.multistate_exponent.is_some(),
            &[Method::Caspt2],
        ),
        (
            "intermediates",
            block.intermediates.is_some(),
            &[Method::Nevpt2],
        ),
        ("ci_solver", block.ci_solver.is_some(), ORBITALS),
        ("optimizer", block.optimizer.is_some(), ORBITALS),
        ("selected", block.selected.is_some(), &[Method::Casscf]),
    ]
}

fn positive(member: &str, value: f64) -> Result<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(invalid(
            &format!("method.multireference.{member}"),
            format!("expected a positive finite number; got {value:e}"),
        ))
    }
}

fn threshold(member: &str, value: f64) -> Result<f64> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(invalid(
            &format!("method.multireference.{member}"),
            format!("expected a finite number, zero or positive, in Hartree; got {value:e}"),
        ))
    }
}

fn count(member: &str, value: u64, ceiling: usize) -> Result<usize> {
    usize::try_from(value)
        .ok()
        .filter(|&n| n >= 1 && n <= ceiling)
        .ok_or_else(|| {
            invalid(
                &format!("method.multireference.{member}"),
                format!("expected a count between 1 and {ceiling}; got {value}"),
            )
        })
}

/// The methods' own defaults, before a job's block is read.
fn default_controls() -> Controls {
    Controls {
        // A job's configuration solver is `auto` unless it names one: the
        // dense solver up to its ceiling, the direct one above. The
        // library's own default stays the dense solver.
        casscf: casscf::Settings {
            ci: casci::Solver::Auto,
            ..casscf::Settings::default()
        },
        contraction: Contraction::Strong,
        shift: caspt2::Shift::None,
        ipea: 0.0,
        regulariser: caspt2::Regulariser::None,
        sci: sci::Settings::default(),
        sci_options: sci::Options::default(),
        ladder: None,
        evaluation: None,
        states: None,
        target: None,
        quasidegenerate: false,
        multistate: None,
        intermediates: nevpt2::Intermediates::Explicit,
        pdft: None,
        selected: None,
    }
}

/// `method.multireference.ci_solver` as the solver it names.
fn configuration_solver(name: &str) -> Result<casci::Solver> {
    casci::Solver::parse(name).ok_or_else(|| {
        invalid(
            "method.multireference.ci_solver",
            format!("expected one of auto, dense, direct; got {name:?}"),
        )
    })
}

/// `method.multireference.optimizer` as the CASSCF optimiser it names.
fn orbital_optimizer(name: &str) -> Result<casscf::Optimizer> {
    casscf::Optimizer::parse(name).ok_or_else(|| {
        invalid(
            "method.multireference.optimizer",
            format!("expected one of default, quasi-newton, second-order; got {name:?}"),
        )
    })
}

/// `method.multireference.ci_solver` and `optimizer`: the configuration
/// solver and the orbital optimiser CASSCF runs with.
fn casscf_choices(block: &MultireferenceSpec, resolved: &mut Controls) -> Result<()> {
    if let Some(name) = block.ci_solver.as_deref() {
        resolved.casscf.ci = configuration_solver(name)?;
    }
    if let Some(name) = block.optimizer.as_deref() {
        resolved.casscf.optimizer = orbital_optimizer(name)?;
    }
    Ok(())
}

/// `method.multireference.ipea_shift` and `regularizer`: CASPT2's IPEA
/// shift and regulariser of the diagonal denominators, the latter refused
/// together with a level shift.
fn caspt2_options(block: &MultireferenceSpec, resolved: &mut Controls) -> Result<()> {
    if let Some(value) = block.ipea_shift {
        if !(value.is_finite() && value >= 0.0) {
            return Err(invalid(
                "method.multireference.ipea_shift",
                format!(
                    "expected a finite number, zero or positive, in Hartree; got {value:e}. Zero \
                     (or the member left out) is the unmodified zeroth-order Hamiltonian; the \
                     published value is 0.25 and is no default here"
                ),
            ));
        }
        resolved.ipea = value;
    }
    if let Some(regularizer) = block.regularizer.as_ref() {
        let value = positive("regularizer.value", regularizer.value)?;
        resolved.regulariser = REGULARISERS
            .iter()
            .find(|(spelling, _)| spelling.eq_ignore_ascii_case(&regularizer.kind))
            .map(|(_, build)| build(value))
            .ok_or_else(|| {
                invalid(
                    "method.multireference.regularizer.kind",
                    format!(
                        "expected one of imaginary_diagonal, sigma1, sigma2; got {:?}. The \
                         imaginary shift of the whole coupled operator is \
                         method.multireference.shift = {{kind: \"imaginary\"}}",
                        regularizer.kind
                    ),
                )
            })?;
        if resolved.shift != caspt2::Shift::None {
            return Err(invalid(
                "method.multireference.regularizer",
                "a regulariser of the diagonal denominators is not combined with a level shift: \
                 name method.multireference.shift or method.multireference.regularizer, not both"
                    .into(),
            ));
        }
    }
    Ok(())
}

/// Resolve `method.multireference` for `method`: every member the method
/// reads against its default, and a refusal for one it does not.
///
/// # Errors
/// Returns [`QError::InvalidInput`] naming the member: one that belongs to
/// another method, an unknown spelling, or a value out of range.
pub(crate) fn controls(method: Method, spec: &JobSpec) -> Result<Controls> {
    let mut resolved = default_controls();
    if method == Method::Pdft {
        // Its functional has no default, so the block is required.
        resolved.pdft = Some(crate::mcpdft::controls(spec)?);
    }
    let Some(block) = spec.method.multireference.as_ref() else {
        return Ok(resolved);
    };
    for (member, set, readers) in members(block) {
        if set && !readers.contains(&method) {
            let owners: Vec<&str> = readers.iter().map(|reader| reader.label()).collect();
            return Err(invalid(
                &format!("method.multireference.{member}"),
                format!(
                    "`{member}` is a control of {}; {} does not read it, and a setting accepted \
                     and discarded is not offered. Drop it",
                    owners.join(", "),
                    method.label()
                ),
            ));
        }
    }
    if let Some(value) = block.energy_tolerance {
        resolved.casscf.energy_tolerance = positive("energy_tolerance", value)?;
    }
    if let Some(value) = block.gradient_tolerance {
        resolved.casscf.gradient_tolerance = positive("gradient_tolerance", value)?;
    }
    if let Some(value) = block.max_iterations {
        if value == 0 {
            return Err(invalid(
                "method.multireference.max_iterations",
                "at least one iteration is needed; got 0".into(),
            ));
        }
        resolved.casscf.max_iterations = value;
        resolved.sci.max_iterations = value;
    }
    if let Some(name) = block.contraction.as_deref() {
        resolved.contraction = CONTRACTIONS
            .iter()
            .find(|(spelling, _, _)| spelling.eq_ignore_ascii_case(name))
            .map(|(_, contraction, _)| *contraction)
            .ok_or_else(|| {
                invalid(
                    "method.multireference.contraction",
                    format!("expected one of sc, pc, uc; got {name:?}"),
                )
            })?;
    }
    if let Some(shift) = block.shift.as_ref() {
        let value = positive("shift.value", shift.value)?;
        resolved.shift = match shift.kind.to_ascii_lowercase().as_str() {
            "real" => caspt2::Shift::Real(value),
            "imaginary" => caspt2::Shift::Imaginary(value),
            other => {
                return Err(invalid(
                    "method.multireference.shift.kind",
                    format!(
                        "expected \"real\" or \"imaginary\"; got {other:?}. No shift is the \
                         absence of the block; the IPEA shift is \
                         method.multireference.ipea_shift and the regularisers of the diagonal \
                         denominators are method.multireference.regularizer"
                    ),
                ));
            }
        };
    }
    caspt2_options(block, &mut resolved)?;
    if let Some(value) = block.epsilon1 {
        resolved.sci.epsilon_variational = threshold("epsilon1", value)?;
    }
    if let Some(value) = block.epsilon2 {
        resolved.sci.epsilon_perturbative = threshold("epsilon2", value)?;
    }
    if let Some(name) = block.criterion.as_deref() {
        resolved.sci.criterion = CRITERIA
            .iter()
            .find(|(spelling, _)| spelling.eq_ignore_ascii_case(name))
            .map(|(_, criterion)| *criterion)
            .ok_or_else(|| {
                invalid(
                    "method.multireference.criterion",
                    format!("expected one of heat-bath, perturbative; got {name:?}"),
                )
            })?;
    }
    if let Some(value) = block.max_determinants {
        resolved.sci.max_determinants = count("max_determinants", value, sci::MAX_SELECTED)?;
    }
    if let Some(value) = block.max_external {
        resolved.sci.max_external = count("max_external", value, usize::MAX)?;
    }
    selected_options(spec, block, &mut resolved)?;
    if let Some(name) = block.evaluation.as_deref() {
        resolved.evaluation = Some(Evaluation::parse(name)?);
    }
    casscf_choices(block, &mut resolved)?;
    averaging(method, spec, block, &mut resolved)?;
    selected_choice(spec, block, &mut resolved)?;
    Ok(resolved)
}

/// `method.multireference.selected`, when the job names the block: the
/// combinations it is refused with, then the selection it resolves to.
fn selected_choice(
    spec: &JobSpec,
    block: &MultireferenceSpec,
    resolved: &mut Controls,
) -> Result<()> {
    if let Some(selected) = block.selected.as_ref() {
        refuse_selected_combinations(spec, resolved)?;
        resolved.selected = Some(selected_casscf(selected)?);
    }
    Ok(())
}

/// The member of a CASSCF on a selected wavefunction.
const SELECTED: &str = "method.multireference.selected";

/// What the selected route of CASSCF is and is not validated for, as every
/// refusal under [`SELECTED`] ends.
const SELECTED_HINT: &str = "CASSCF on a selected wavefunction is wired on a single-point energy \
    (task.prop = \"energy\") of a closed-shell molecule over the dense exact integrals, one \
    state, the window selection, the default or the quasi-newton optimiser. Drop the named \
    member, or drop method.multireference.selected for the complete active space";

/// What `method.multireference.selected` is refused with, under the member:
/// a state average and the second-order optimiser (the library refuses
/// both), a factorised route (the selected iteration is dense-integral
/// only), an ECP or X2C route, an open shell and a selection rule other
/// than the window (not run), every property but the energy, and the
/// exports.
fn refuse_selected_combinations(spec: &JobSpec, resolved: &Controls) -> Result<()> {
    let refusal = |what: String| refuse(format!("{SELECTED} {what}"), SELECTED_HINT);
    if resolved.states.is_some() {
        return Err(refusal(
            "with method.multireference.states: selected CI finds one state, the lowest its \
             starting determinants overlap, so there is nothing to average"
                .into(),
        ));
    }
    if resolved.casscf.optimizer == casscf::Optimizer::SecondOrder {
        return Err(refusal(
            "with method.multireference.optimizer = \"second-order\": its response equations \
             are solved over the complete determinant sector"
                .into(),
        ));
    }
    if spec.engine.fock.as_deref() == Some("df") || spec.engine.cholesky_threshold.is_some() {
        return Err(refusal(
            "on a factorised route (engine.fock = \"df\" or engine.cholesky_threshold): the \
             selected iteration reads the dense exact integrals and has no factorised form"
                .into(),
        ));
    }
    if on_ecp_route(spec) || crate::ecp::requested(spec) || crate::x2c::requested(spec) {
        return Err(refusal(format!(
            "on an ECP or X2C route (method.method = {:?}): the selected iteration was not run \
             in a model Hamiltonian",
            spec.method.method
        )));
    }
    if spec.task.prop != "energy" {
        return Err(refusal(format!(
            "with task.prop = {:?}: only the energy is computed on a selected wavefunction; \
             its derivatives would differentiate through a determinant list that changes \
             with the geometry",
            spec.task.prop
        )));
    }
    if spec.task.fcidump || spec.task.operators.is_some() {
        return Err(refusal(
            "with task.fcidump or task.operators: the exports were not run on this route".into(),
        ));
    }
    if spec.mol.mult != 1 {
        return Err(refusal(format!(
            "on an open shell (mol.mult = {}): the route was run on closed-shell references \
             only",
            spec.mol.mult
        )));
    }
    if let Some(rule) = spec
        .task
        .active_space
        .as_ref()
        .and_then(|space| space.selection.as_deref())
        && !rule.eq_ignore_ascii_case("window")
    {
        return Err(refusal(format!(
            "with task.active_space.selection = {rule:?}: the route was run from the window \
             of the reference's own orbitals only"
        )));
    }
    Ok(())
}

/// `method.multireference.selected`: the determinant selection of a CASSCF
/// on a selected wavefunction, the library's defaults
/// ([`casscf::Selection::default`]) with the block's members written over
/// them.
fn selected_casscf(block: &SelectedCasscfSpec) -> Result<casscf::Selection> {
    let member = |name: &str| format!("selected.{name}");
    let mut selection = casscf::Selection::default();
    if let Some(value) = block.epsilon1 {
        selection.sci.epsilon_variational = threshold(&member("epsilon1"), value)?;
    }
    if let Some(value) = block.epsilon2 {
        selection.sci.epsilon_perturbative = threshold(&member("epsilon2"), value)?;
    }
    if let Some(name) = block.criterion.as_deref() {
        selection.sci.criterion = CRITERIA
            .iter()
            .find(|(spelling, _)| spelling.eq_ignore_ascii_case(name))
            .map(|(_, criterion)| *criterion)
            .ok_or_else(|| {
                invalid(
                    "method.multireference.selected.criterion",
                    format!("expected one of heat-bath, perturbative; got {name:?}"),
                )
            })?;
    }
    if let Some(value) = block.max_determinants {
        selection.sci.max_determinants =
            count(&member("max_determinants"), value, sci::MAX_SELECTED)?;
    }
    if let Some(value) = block.max_external {
        selection.sci.max_external = count(&member("max_external"), value, usize::MAX)?;
    }
    if let Some(value) = block.max_selections {
        if value == 0 {
            return Err(invalid(
                "method.multireference.selected.max_selections",
                "at least one determinant space is needed; got 0".into(),
            ));
        }
        selection.max_selections = value;
    }
    if let Some(value) = block.spin_closure {
        selection.options.spin_closure = value;
    }
    if let Some(value) = block.perturbative {
        selection.perturbative = value;
    }
    Ok(selection)
}

/// The block a resolved selection is written back as: every member, with
/// the value that ran, so that a default spelled out is the default left
/// out.
fn selected_block(selection: &casscf::Selection) -> SelectedCasscfSpec {
    SelectedCasscfSpec {
        epsilon1: Some(selection.sci.epsilon_variational),
        epsilon2: Some(selection.sci.epsilon_perturbative),
        criterion: Some(criterion_name(selection.sci.criterion).to_owned()),
        max_determinants: u64::try_from(selection.sci.max_determinants).ok(),
        max_external: u64::try_from(selection.sci.max_external).ok(),
        max_selections: Some(selection.max_selections),
        spin_closure: Some(selection.options.spin_closure),
        perturbative: Some(selection.perturbative),
    }
}

/// The opt-in controls of a selected CI: `pt2_batch`, `pt2_tail`,
/// `spin_closure` and `extrapolate`. A job that names none
/// keeps the library's defaults, which are the calculation it always ran.
///
/// Refused, by member: any of them on a factorised route, whose library
/// entry point takes no options, and the sampled tail together with the
/// ladder. A selected CI computes the energy alone — its derivatives are
/// refused by the derivative door — so no control meets another property.
fn selected_options(
    spec: &JobSpec,
    block: &MultireferenceSpec,
    resolved: &mut Controls,
) -> Result<()> {
    let asked = [
        ("pt2_batch", block.pt2_batch.is_some()),
        ("pt2_tail", block.pt2_tail.is_some()),
        ("spin_closure", block.spin_closure.is_some()),
        ("extrapolate", block.extrapolate.is_some()),
    ];
    let factorised =
        spec.engine.fock.as_deref() == Some("df") || spec.engine.cholesky_threshold.is_some();
    if let Some((member, _)) = asked.iter().find(|(_, set)| *set && factorised) {
        return Err(invalid(
            &format!("method.multireference.{member}"),
            format!(
                "`{member}` on a factorised selected CI (engine.fock = \"df\" or \
                 engine.cholesky_threshold): the factorised entry point runs the method's \
                 default calculation and takes no options. Drop the member, or run on the dense \
                 integrals"
            ),
        ));
    }
    if let Some(value) = block.pt2_batch {
        resolved.sci_options.pt2_batch = Some(count("pt2_batch", value, usize::MAX)?);
    }
    if let Some(value) = block.spin_closure {
        resolved.sci_options.spin_closure = value;
    }
    if let Some(tail) = block.pt2_tail.as_ref() {
        let screen = tail.epsilon_deterministic;
        if !(screen.is_finite() && screen >= resolved.sci.epsilon_perturbative) {
            return Err(invalid(
                "method.multireference.pt2_tail.epsilon_deterministic",
                format!(
                    "the deterministic part is screened at {screen:e} Eh, which must be finite \
                     and not below epsilon2 = {:e} Eh, the screen of the whole sum",
                    resolved.sci.epsilon_perturbative
                ),
            ));
        }
        let within = |member: &str, value: u64, ceiling: usize| {
            usize::try_from(value)
                .ok()
                .filter(|&n| (2..=ceiling).contains(&n))
                .ok_or_else(|| {
                    invalid(
                        &format!("method.multireference.pt2_tail.{member}"),
                        format!("expected a count between 2 and {ceiling}; got {value}"),
                    )
                })
        };
        resolved.sci_options.pt2_tail = Some(sci::Semistochastic {
            epsilon_deterministic: screen,
            draws: within("draws", tail.draws, sci::MAX_DRAWS)?,
            samples: within("samples", tail.samples, sci::MAX_SAMPLES)?,
            // The job's seed unless the block names its own; written back.
            seed: tail.seed.unwrap_or(spec.rng_seed),
        });
    }
    if let Some(thresholds) = block.extrapolate.as_ref() {
        resolved.ladder = Some(ladder(block, thresholds)?);
    }
    Ok(())
}

/// The thresholds of an extrapolation ladder
/// (`method.multireference.extrapolate`): two to [`sci::MAX_RUNGS`] distinct
/// selection thresholds, and no sampled tail beside them.
fn ladder(block: &MultireferenceSpec, thresholds: &[f64]) -> Result<Vec<f64>> {
    if block.pt2_tail.is_some() {
        return Err(invalid(
            "method.multireference.extrapolate",
            "a ladder of sampled second-order energies: the statistical error of each rung \
             would not be propagated to the limit. Drop pt2_tail (pt2_batch bounds the \
             memory of a deterministic sum) or the ladder"
                .into(),
        ));
    }
    if thresholds.len() < 2 || thresholds.len() > sci::MAX_RUNGS {
        return Err(invalid(
            "method.multireference.extrapolate",
            format!(
                "{} thresholds; a line needs at least 2 and at most {} are accepted",
                thresholds.len(),
                sci::MAX_RUNGS
            ),
        ));
    }
    for &value in thresholds {
        threshold("extrapolate", value)?;
    }
    let mut sorted = thresholds.to_vec();
    sorted.sort_by(f64::total_cmp);
    if sorted
        .windows(2)
        .any(|pair| pair[0].total_cmp(&pair[1]).is_eq())
    {
        return Err(invalid(
            "method.multireference.extrapolate",
            "a threshold is named twice: each rung of the ladder is one calculation".into(),
        ));
    }
    Ok(thresholds.to_vec())
}

/// The state average a job names, its target and its coupling.
fn averaging(
    method: Method,
    spec: &JobSpec,
    block: &MultireferenceSpec,
    resolved: &mut Controls,
) -> Result<()> {
    resolved.states = state_average(block)?;
    resolved.target = target(block.target, resolved.states.as_ref())?;
    if method == Method::Caspt2 {
        resolved.multistate = multistate(spec, block, resolved)?;
        if resolved.multistate.is_some() {
            // The library couples the states in the determinant frame
            // whatever the settings say; the states' own lines are evaluated
            // there too, so the diagonal of MS-CASPT2 is theirs to the bit.
            resolved.evaluation = Some(Evaluation::Frame);
        }
    } else {
        resolved.quasidegenerate = quasidegenerate(spec, block, resolved)?;
    }
    resolved.intermediates = intermediates(spec, block, resolved)?;
    Ok(())
}

/// The spellings of `method.multireference.multistate` on CASPT2. The
/// exponent of `"xdw"` is the job's, or the published one.
const MULTISTATE_VARIANTS: [&str; 3] = ["ms", "xms", "xdw"];

/// The spelling of a multi-state CASPT2 variant.
pub(crate) fn multistate_name(variant: caspt2::Variant) -> &'static str {
    match variant {
        caspt2::Variant::Ms => "ms",
        caspt2::Variant::Xms => "xms",
        caspt2::Variant::Xdw { .. } => "xdw",
    }
}

/// Whether the job is one of the ECP routes' (`ECP-NEVPT2`, `ECP-CASPT2`),
/// which share this block and are not offered the couplings and
/// intermediates added after them.
fn on_ecp_route(spec: &JobSpec) -> bool {
    crate::ecp::multireference::requested(spec)
}

/// `method.multireference.multistate` on CASPT2: `"ms"`, `"xms"` or `"xdw"`
/// (with `multistate_exponent`) on a state average of two or more states,
/// over the dense integrals, in the determinant frame, for the energy.
#[allow(
    clippy::too_many_lines,
    reason = "one refusal per combination, each naming its field"
)]
fn multistate(
    spec: &JobSpec,
    block: &MultireferenceSpec,
    resolved: &Controls,
) -> Result<Option<caspt2::Variant>> {
    let Some(name) = block.multistate.as_deref() else {
        if block.multistate_exponent.is_some() {
            return Err(invalid(
                "method.multireference.multistate_exponent",
                "the exponent belongs to XDW-CASPT2: name method.multireference.multistate = \
                 \"xdw\" beside it, or drop it"
                    .into(),
            ));
        }
        return Ok(None);
    };
    let variant = match name.to_ascii_lowercase().as_str() {
        "ms" => caspt2::Variant::Ms,
        "xms" => caspt2::Variant::Xms,
        "xdw" => caspt2::Variant::Xdw {
            exponent: block.multistate_exponent.unwrap_or(caspt2::XDW_EXPONENT),
        },
        _ => {
            return Err(invalid(
                "method.multireference.multistate",
                format!(
                    "expected one of {} on CASPT2 (multi-state, extended multi-state and \
                     extended dynamically weighted CASPT2; \"qd\" is QD-NEVPT2, on NEVPT2); got \
                     {name:?}",
                    MULTISTATE_VARIANTS.join(", ")
                ),
            ));
        }
    };
    match variant {
        caspt2::Variant::Xdw { exponent } => {
            if !(exponent.is_finite() && exponent >= 0.0) {
                return Err(invalid(
                    "method.multireference.multistate_exponent",
                    format!(
                        "the exponent of the dynamical weights is finite and zero or positive, \
                         in Eh^-2; got {exponent:e}. The published value, {}, is what runs when \
                         the member is left out",
                        caspt2::XDW_EXPONENT
                    ),
                ));
            }
        }
        _ => {
            if block.multistate_exponent.is_some() {
                return Err(invalid(
                    "method.multireference.multistate_exponent",
                    format!(
                        "the exponent is read by multistate = \"xdw\" only; {name:?} has no \
                         weights, and a setting accepted and discarded is not offered. Drop it"
                    ),
                ));
            }
        }
    }
    if on_ecp_route(spec) {
        return Err(invalid(
            "method.multireference.multistate",
            "multi-state CASPT2 is wired on the all-electron dense route only and has not been \
             run on an ECP Hamiltonian: drop the member for state-specific ECP-CASPT2 on each \
             state of the average"
                .into(),
        ));
    }
    let Some(average) = resolved.states.as_ref() else {
        return Err(invalid(
            "method.multireference.multistate",
            "a multi-state treatment couples the states of a state average: name \
             method.multireference.states (two or more) beside it"
                .into(),
        ));
    };
    if average.states() < 2 {
        return Err(invalid(
            "method.multireference.states",
            format!(
                "multi-state CASPT2 (method.multireference.multistate = {name:?}) couples two or \
                 more states; got {}",
                average.states()
            ),
        ));
    }
    if route(spec) != Route::Dense {
        return Err(invalid(
            "method.multireference.multistate",
            "multi-state CASPT2 is evaluated over the dense integrals in the determinant frame, \
             which a factorised job never forms; drop engine.fock = \"df\" and \
             engine.cholesky_threshold"
                .into(),
        ));
    }
    if resolved.evaluation == Some(Evaluation::Factored) {
        return Err(invalid(
            "method.multireference.evaluation",
            "multi-state CASPT2 couples the states through their first-order functions, which \
             only the determinant frame holds: the factored evaluation has none to couple \
             through. Drop the member or name \"frame\" (at most 32 orbitals in all)"
                .into(),
        ));
    }
    if resolved.ipea != 0.0 && variant != caspt2::Variant::Ms {
        return Err(invalid(
            "method.multireference.ipea_shift",
            format!(
                "an IPEA shift with multistate = {name:?}: the shift is defined on the \
                 quasi-canonical orbitals and occupations of a reference's own Fock operator, \
                 and XMS- and XDW-CASPT2 use another. Use multistate = \"ms\" with the IPEA \
                 shift, or drop the shift"
            ),
        ));
    }
    if spec.task.prop != "energy" {
        return Err(refuse(
            format!(
                "task.prop = {:?} with multi-state CASPT2 (method.multireference.multistate = \
                 {name:?})",
                spec.task.prop
            ),
            "the multi-state energies are offered as energies only: no derivative, dipole or \
             polarizability of a multi-state function has been validated, with or without \
             method.multireference.target. Use task.prop = \"energy\", or drop \
             method.multireference.multistate for the state-specific treatment",
        ));
    }
    Ok(Some(variant))
}

/// `method.multireference.intermediates`: `"contracted"` on a strongly
/// contracted NEVPT2 in the factored evaluation over the dense integrals,
/// for the energy.
fn intermediates(
    spec: &JobSpec,
    block: &MultireferenceSpec,
    resolved: &Controls,
) -> Result<nevpt2::Intermediates> {
    const FIELD: &str = "method.multireference.intermediates";
    let Some(name) = block.intermediates.as_deref() else {
        return Ok(nevpt2::Intermediates::Explicit);
    };
    let chosen = match name.to_ascii_lowercase().as_str() {
        "explicit" => return Ok(nevpt2::Intermediates::Explicit),
        "contracted" => nevpt2::Intermediates::Contracted,
        _ => {
            return Err(invalid(
                FIELD,
                format!("expected one of explicit, contracted; got {name:?}"),
            ));
        }
    };
    let why = if on_ecp_route(spec) {
        Some(
            "the contracted intermediates are wired on the all-electron dense route only and \
             have not been run on an ECP Hamiltonian",
        )
    } else if resolved.contraction != Contraction::Strong {
        Some(
            "the contracted intermediates give the strongly contracted energy only: the \
             partially contracted and uncontracted energies need the vectors of the families \
             the contraction does not form. Drop method.multireference.contraction or name \
             \"sc\"",
        )
    } else if resolved.evaluation == Some(Evaluation::Frame) {
        Some(
            "the contracted intermediates are a way of holding the factored evaluation's \
             families; the determinant frame has none. Drop method.multireference.evaluation",
        )
    } else if resolved.quasidegenerate {
        Some(
            "QD-NEVPT2 couples the states in the determinant frame, which holds no contracted \
             intermediates. Drop method.multireference.multistate",
        )
    } else if route(spec) != Route::Dense {
        Some(
            "the contracted intermediates have been validated over the dense integrals only, \
             not from fitted or Cholesky factors. Drop engine.fock = \"df\" and \
             engine.cholesky_threshold",
        )
    } else if spec.task.prop != "energy" {
        Some(
            "the contracted intermediates leave out directions under a rank threshold, and no \
             derivative or field response of that energy has been validated: they are offered \
             with task.prop = \"energy\" only",
        )
    } else {
        None
    };
    match why {
        Some(why) => Err(invalid(
            FIELD,
            format!("\"contracted\" is refused here: {why}"),
        )),
        None => Ok(chosen),
    }
}

/// `method.multireference.multistate`: `"qd"` on a strongly contracted
/// NEVPT2 state average over the dense integrals.
fn quasidegenerate(
    spec: &JobSpec,
    block: &MultireferenceSpec,
    resolved: &Controls,
) -> Result<bool> {
    let Some(name) = block.multistate.as_deref() else {
        return Ok(false);
    };
    if !name.eq_ignore_ascii_case("qd") {
        return Err(invalid(
            "method.multireference.multistate",
            format!(
                "expected \"qd\" (quasi-degenerate NEVPT2) on NEVPT2; got {name:?}. The \
                 multi-state treatments ms, xms and xdw are CASPT2's"
            ),
        ));
    }
    if resolved.states.is_none() {
        return Err(invalid(
            "method.multireference.multistate",
            "a quasi-degenerate treatment couples the states of a state average: name \
             method.multireference.states (two or more) beside it"
                .into(),
        ));
    }
    // The ECP routes keep the treatment they were validated with.
    if resolved.contraction == Contraction::Uncontracted
        || (resolved.contraction == Contraction::Partial && on_ecp_route(spec))
    {
        return Err(invalid(
            "method.multireference.multistate",
            if on_ecp_route(spec) {
                "QD-NEVPT2 on an ECP Hamiltonian is the strongly contracted theory: drop \
                 method.multireference.contraction or name \"sc\""
            } else {
                "QD-NEVPT2 couples the states through their strongly contracted or partially \
                 contracted first-order functions, not the uncontracted ones: drop \
                 method.multireference.contraction or name \"sc\" or \"pc\""
            }
            .into(),
        ));
    }
    if route(spec) != Route::Dense {
        return Err(invalid(
            "method.multireference.multistate",
            "QD-NEVPT2 is evaluated over the dense integrals in the frame of every state; drop \
             engine.fock = \"df\" and engine.cholesky_threshold"
                .into(),
        ));
    }
    Ok(true)
}

/// `method.multireference.target` against the average it names a state of.
fn target(target: Option<u32>, states: Option<&casscf::StateAverage>) -> Result<Option<usize>> {
    Ok(match (target, states) {
        (None, _) => None,
        (Some(_), None) => {
            return Err(invalid(
                "method.multireference.target",
                "a target names one state of a state average: name method.multireference.states \
                 beside it"
                    .into(),
            ));
        }
        (Some(target), Some(average)) => Some(
            usize::try_from(target)
                .ok()
                .filter(|&k| k < average.states())
                .ok_or_else(|| {
                    invalid(
                        "method.multireference.target",
                        format!(
                            "states are counted from 0, the lowest: {} states hold targets 0 to \
                             {}; got {target}",
                            average.states(),
                            average.states() - 1
                        ),
                    )
                })?,
        ),
    })
}

/// More states than the active space holds of the job's multiplicity,
/// refused before the SCF: the sector's dimension less that of the next
/// spin projection, in which every higher multiplet has a component.
fn admit_states(name: &str, resolved: &Controls, shape: &Shape) -> Result<()> {
    let Some(average) = resolved.states.as_ref() else {
        return Ok(());
    };
    let active = shape.space.active.len();
    let (alpha, beta) = (
        shape.sector.alpha.max(shape.sector.beta),
        shape.sector.alpha.min(shape.sector.beta),
    );
    let higher = if beta == 0 || alpha + 1 > active {
        0
    } else {
        binomial(active, alpha + 1) * binomial(active, beta - 1)
    };
    let available = binomial(active, alpha) * binomial(active, beta) - higher;
    if average.states() as u128 > available {
        return Err(refuse(
            format!(
                "{name} averaged over {} states in ({}, {}) electrons in {active} orbitals",
                average.states(),
                shape.sector.alpha,
                shape.sector.beta
            ),
            &format!(
                "the active space holds {available} states of the job's multiplicity; average \
                 over at most that many, or widen the space"
            ),
        ));
    }
    Ok(())
}

/// `method.multireference.states` and `weights` as the average they name.
fn state_average(block: &MultireferenceSpec) -> Result<Option<casscf::StateAverage>> {
    let Some(states) = block.states else {
        if block.weights.is_some() {
            return Err(invalid(
                "method.multireference.weights",
                "weights belong to a state average: name method.multireference.states, the \
                 number of states, beside them"
                    .into(),
            ));
        }
        return Ok(None);
    };
    let states = count("states", u64::from(states), casscf::MAX_STATES)?;
    let weights = match block.weights.as_deref() {
        None => vec![1.0; states],
        Some(weights) if weights.len() == states => weights.to_vec(),
        Some(weights) => {
            return Err(invalid(
                "method.multireference.weights",
                format!(
                    "one weight per state: states = {states}, but {} weights",
                    weights.len()
                ),
            ));
        }
    };
    casscf::StateAverage::new(&weights)
        .map(Some)
        .map_err(|error| match error {
            QError::InvalidInput { message, .. } => {
                invalid("method.multireference.weights", message)
            }
            other => other,
        })
}

/// The block the canonical document carries for `method`: every member the
/// method reads, resolved, and no other — so a default spelled out and a
/// default left out are one job, and the run id records what ran.
pub(crate) fn canonical_block(method: Method, resolved: &Controls) -> MultireferenceSpec {
    let mut block = MultireferenceSpec::default();
    if method.optimises_orbitals() {
        block.energy_tolerance = Some(resolved.casscf.energy_tolerance);
        block.gradient_tolerance = Some(resolved.casscf.gradient_tolerance);
        block.max_iterations = Some(resolved.casscf.max_iterations);
    }
    if method.optimises_orbitals() {
        // Written only when given, and then with every weight normalised:
        // `states = 2` and `weights = [1, 1]` are one job.
        if let Some(average) = resolved.states.as_ref() {
            block.states = u32::try_from(average.states()).ok();
            block.weights = Some(average.weights().to_vec());
            block.target = resolved.target.and_then(|k| u32::try_from(k).ok());
            block.multistate = match resolved.multistate {
                Some(variant) => Some(multistate_name(variant).to_owned()),
                None => resolved.quasidegenerate.then(|| "qd".to_owned()),
            };
            // The exponent that ran, on XDW-CASPT2 alone.
            block.multistate_exponent = match resolved.multistate {
                Some(caspt2::Variant::Xdw { exponent }) => Some(exponent),
                _ => None,
            };
        }
        // Written only when it names a solver: `auto` and the member left
        // out are one job, with the identity it had before the member
        // existed.
        block.ci_solver = (resolved.casscf.ci != casci::Solver::Auto)
            .then(|| resolved.casscf.ci.name().to_owned());
        // Likewise the optimiser: `default` and the member left out are
        // one job, with the identity and the bits it always had.
        block.optimizer = (resolved.casscf.optimizer != casscf::Optimizer::FixedDensity)
            .then(|| resolved.casscf.optimizer.name().to_owned());
    }
    match method {
        Method::Casscf => {
            // Written only for the job that asks for a selected
            // wavefunction, and then whole: every other CASSCF job keeps
            // the identity it had before the block existed.
            block.selected = resolved.selected.as_ref().map(selected_block);
        }
        Method::Pdft => {
            // The functional under its own name and the fraction that ran:
            // `tPBE0` and `tPBE` at a quarter are one job.
            if let Some(pdft) = resolved.pdft.as_ref() {
                block.on_top = Some(pdft.functional.to_owned());
                block.pdft_lambda = Some(pdft.lambda);
            }
        }
        Method::Nevpt2 => {
            block.contraction = Some(resolved.contraction.name().to_owned());
            // Written only when given: a job that names no evaluation runs
            // the methods' default and keeps the identity it had.
            block.evaluation = resolved.evaluation.map(|e| e.name().to_owned());
            // Written only when it names the contracted intermediates:
            // `explicit` and the member left out are one job, with the
            // identity it had before the member existed.
            block.intermediates = (resolved.intermediates == nevpt2::Intermediates::Contracted)
                .then(|| "contracted".to_owned());
        }
        Method::Caspt2 => {
            block.evaluation = resolved.evaluation.map(|e| e.name().to_owned());
            block.shift = match resolved.shift {
                caspt2::Shift::None => None,
                caspt2::Shift::Real(value) => Some(LevelShiftSpec {
                    kind: "real".into(),
                    value,
                }),
                caspt2::Shift::Imaginary(value) => Some(LevelShiftSpec {
                    kind: "imaginary".into(),
                    value,
                }),
            };
            // Written only when they change the number: a zero IPEA shift
            // and the member left out are one job, with the identity it had
            // before the member existed.
            block.ipea_shift = (resolved.ipea != 0.0).then_some(resolved.ipea);
            block.regularizer =
                regulariser_name(resolved.regulariser).map(|(kind, value)| RegularizerSpec {
                    kind: kind.to_owned(),
                    value,
                });
        }
        Method::Sci => {
            block.epsilon1 = Some(resolved.sci.epsilon_variational);
            block.epsilon2 = Some(resolved.sci.epsilon_perturbative);
            block.criterion = Some(criterion_name(resolved.sci.criterion).to_owned());
            block.max_determinants = u64::try_from(resolved.sci.max_determinants).ok();
            block.max_external = u64::try_from(resolved.sci.max_external).ok();
            block.max_iterations = Some(resolved.sci.max_iterations);
            // Each written only when the job asked for it, so that a job
            // that names none keeps the identity it had before they
            // existed; the tail with the seed that ran.
            let options = &resolved.sci_options;
            block.pt2_batch = options.pt2_batch.and_then(|n| u64::try_from(n).ok());
            block.pt2_tail = options.pt2_tail.map(|plan| SciTailSpec {
                epsilon_deterministic: plan.epsilon_deterministic,
                draws: plan.draws as u64,
                samples: plan.samples as u64,
                seed: Some(plan.seed),
            });
            block.spin_closure = options.spin_closure.then_some(true);
            block.extrapolate.clone_from(&resolved.ladder);
        }
    }
    block
}

/// The door every request goes through before it is routed.
///
/// A job that names one of the four methods is refused here for everything
/// this build does not compute with it, so the refusal names the method
/// whichever route the rest of the request would otherwise have taken. A job
/// that names none passes untouched unless it carries what only those jobs
/// may: the `method.multireference` block, or an FCIDUMP export of a
/// Hamiltonian it does not have.
///
/// # Errors
/// Returns [`QError::Unsupported`] naming the method and the part of the
/// request that cannot be combined with it, and [`QError::InvalidInput`]
/// naming the field for a missing active space, a control that belongs to
/// another method and a value out of range.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    validate_operators(spec)?;
    let Some(method) = requested(spec) else {
        // The ECP route's multireference methods read the same block and
        // judge it in their own door (`ecp::multireference::validate`).
        if spec.method.multireference.is_some() && !crate::ecp::multireference::requested(spec) {
            return Err(invalid(
                "method.multireference",
                format!(
                    "the multireference controls belong to {}; method.method is {:?}, which \
                     reads none of them. Drop the block",
                    METHODS.join(", "),
                    spec.method.method
                ),
            ));
        }
        return validate_export(spec);
    };
    let name = method.label();
    if method == Method::Pdft {
        // The positive list of the pair-density energy, before the doors
        // the orbital-optimising methods share.
        crate::mcpdft::validate_request(spec)?;
    }
    refuse_other_hamiltonians(spec, name)?;
    refuse_other_properties(spec, name)?;
    refuse_contract(spec, name)?;
    refuse_other_integrals(spec, method)?;
    refuse_other_spaces(spec, name)?;
    refuse_reference_analyses(spec, name)?;
    admit_active_space(spec, method, name)?;
    let resolved = controls(method, spec)?;
    orbitals::validate(spec, method, &resolved)
}

/// The property families `task.operators.families` names, in the order the
/// file holds them.
pub(crate) const OPERATOR_FAMILIES: [&str; 6] = [
    "electrons",
    "spin_z",
    "dipole",
    "quadrupole",
    "mulliken",
    "lowdin",
];

/// The families `run --operators` asks for when the document names none:
/// those of [`qemicore_props::operators::Request::default`].
#[must_use]
pub fn default_operator_families() -> Vec<String> {
    let request = qemicore_props::operators::Request::default();
    OPERATOR_FAMILIES
        .iter()
        .zip([
            request.electrons,
            request.spin_z,
            request.dipole,
            request.quadrupole,
            request.mulliken,
            request.lowdin,
        ])
        .filter(|(_, wanted)| *wanted)
        .map(|(name, _)| (*name).to_owned())
        .collect()
}

/// `task.operators` as the request [`qemicore_props::operators::run`] takes,
/// or `None` for a job that does not ask for the file.
///
/// # Errors
/// [`QError::InvalidInput`] naming the member: an empty list of families, a
/// family that does not exist or is named twice, units other than `atomic`
/// and `debye`, and an origin that is not finite.
pub(crate) fn operators_request(
    spec: &JobSpec,
) -> Result<Option<qemicore_props::operators::Request>> {
    use qemicore_props::operators::{MomentUnits, Origin, Request};
    let Some(block) = spec.task.operators.as_ref() else {
        return Ok(None);
    };
    if block.families.is_empty() {
        return Err(invalid(
            "task.operators.families",
            format!(
                "no property family is named, so there is nothing to export; name any of {}",
                OPERATOR_FAMILIES.join(", ")
            ),
        ));
    }
    let mut wanted = [false; 6];
    for family in &block.families {
        let Some(at) = OPERATOR_FAMILIES.iter().position(|known| known == family) else {
            return Err(invalid(
                "task.operators.families",
                format!(
                    "{family:?} is not a property family; the families are {}",
                    OPERATOR_FAMILIES.join(", ")
                ),
            ));
        };
        if wanted[at] {
            return Err(invalid(
                "task.operators.families",
                format!("{family:?} is named twice"),
            ));
        }
        wanted[at] = true;
    }
    let units = match block.units.as_str() {
        "atomic" => MomentUnits::Atomic,
        "debye" => MomentUnits::Debye,
        other => {
            return Err(invalid(
                "task.operators.units",
                format!("{other:?} is not a unit of the moments; give \"atomic\" or \"debye\""),
            ));
        }
    };
    let origin = match block.origin {
        None => Origin::NuclearCharge,
        Some(point) if point.iter().all(|c| c.is_finite()) => Origin::Point(point),
        Some(_) => {
            return Err(invalid(
                "task.operators.origin",
                "the origin is not finite".into(),
            ));
        }
    };
    let [electrons, spin_z, dipole, quadrupole, mulliken, lowdin] = wanted;
    Ok(Some(Request {
        electrons,
        spin_z,
        dipole,
        quadrupole,
        mulliken,
        lowdin,
        origin,
        units,
    }))
}

/// A property-operator export (`task.operators`): its members, the FCIDUMP
/// it is paired with, and the jobs whose orbitals it cannot be written in.
///
/// The file records the hash of the FCIDUMP text of the same job, and
/// `estimate --properties` refuses a file that records none, so the export
/// is offered only together with `task.fcidump`: a file that could not be
/// paired with its Hamiltonian is never written.
fn validate_operators(spec: &JobSpec) -> Result<()> {
    const HINT: &str = "the property operators are written in the one set of restricted \
        spatial orbitals of an all-electron, non-relativistic, isolated-molecule active space: \
        a CASSCF, NEVPT2, CASPT2 or SCI energy, or a dense closed-shell \
        task.prop = \"resource\" estimate with task.active_space. Drop task.operators \
        (--operators), or request it on one of those";
    if operators_request(spec)?.is_none() {
        return Ok(());
    }
    let refusal = |why: String| refuse(format!("task.operators on {why}"), HINT);
    if crate::periodic::requested(spec) {
        return Err(refusal("a periodic job".into()));
    }
    if crate::interaction::requested(spec) {
        return Err(refusal(
            "a retained-interaction job (engine.interaction)".into(),
        ));
    }
    if crate::ecp::requested(spec) || spec.method.ecp.is_some() {
        return Err(refusal(format!(
            "an ECP job (method.method = {:?}): the operators would count the core electrons \
             the potential replaces",
            spec.method.method
        )));
    }
    if crate::x2c::requested(spec) || spec.method.nuclei.is_some() {
        return Err(refusal(format!(
            "an X2C job (method.method = {:?}): the property operators are not picture-changed",
            spec.method.method
        )));
    }
    if !spec.method.solvent.is_empty()
        || spec.method.dielectric.is_some()
        || spec.method.cavity.is_some()
        || spec.embedding.is_some()
    {
        return Err(refusal(
            "an environment job (method.solvent or embedding): the operators hold no term of \
             the environment"
                .into(),
        ));
    }
    if matches!(
        spec.method.method.to_ascii_uppercase().as_str(),
        "UHF" | "UKS"
    ) {
        return Err(refusal(format!(
            "an unrestricted reference (method.method = {:?}), which has two sets of spatial \
             orbitals",
            spec.method.method
        )));
    }
    if !spec.task.fcidump {
        return Err(refuse(
            "task.operators without task.fcidump".into(),
            "the operator file records the hash of the FCIDUMP written by the same job, and a \
             reader refuses a file it cannot pair with its Hamiltonian; request both \
             (--fcidump <file> beside --operators <file>)",
        ));
    }
    Ok(())
}

/// An FCIDUMP export on a job that names no multireference method: offered
/// for a dense closed-shell resource estimate in an active space, and refused
/// by name for everything else.
fn validate_export(spec: &JobSpec) -> Result<()> {
    const HINT: &str = "an FCIDUMP is the active-space Hamiltonian a job used, and is written \
        for a CASSCF, NEVPT2, CASPT2 or SCI energy and for a dense closed-shell \
        task.prop = \"resource\" estimate with task.active_space, on the all-electron \
        molecular route. Drop task.fcidump (--fcidump), or request it on one of those";
    if !spec.task.fcidump {
        return Ok(());
    }
    // A job that asks for the operators asks for the dump with them, and it
    // is the operators its refusal names: they are what the caller typed last.
    let field = if spec.task.operators.is_some() {
        "task.operators"
    } else {
        "task.fcidump"
    };
    let refusal = |why: String| refuse(format!("{field} on {why}"), HINT);
    if crate::periodic::requested(spec) {
        return Err(refusal("a periodic job".into()));
    }
    if crate::interaction::requested(spec) {
        return Err(refusal(
            "a retained-interaction job (engine.interaction)".into(),
        ));
    }
    if crate::ecp::requested(spec) || crate::x2c::requested(spec) {
        return Err(refusal(format!(
            "an ECP or X2C job (method.method = {:?})",
            spec.method.method
        )));
    }
    if spec.task.prop != "resource" {
        return Err(refusal(format!(
            "a {} job with task.prop = {:?}, which has no active-space Hamiltonian",
            spec.method.method, spec.task.prop
        )));
    }
    if spec.task.active_space.is_none() {
        return Err(refusal(
            "a resource estimate with no task.active_space: its Hamiltonian is over every \
             orbital, not an active space"
                .into(),
        ));
    }
    if let Some(cutoff) = spec.engine.cholesky_threshold {
        return Err(refusal(format!(
            "a factorized resource estimate (engine.cholesky_threshold = {cutoff:e}), whose \
             Hamiltonian is held as factors"
        )));
    }
    if spec.mol.mult != 1 {
        return Err(refusal(format!(
            "an open-shell resource estimate (multiplicity {})",
            spec.mol.mult
        )));
    }
    Ok(())
}

/// A cell, a retained interaction, an effective core potential, an explicit
/// nuclear model, a functional or an environment: each is another
/// Hamiltonian or another reference than the all-electron molecular
/// Hartree–Fock one.
fn refuse_other_hamiltonians(spec: &JobSpec, name: &str) -> Result<()> {
    if crate::periodic::requested(spec) {
        return Err(refuse(
            format!(
                "a periodic multireference calculation ({name} with a cell or a crystal format)"
            ),
            "the multireference methods run on an isolated molecule only; the periodic route \
             has no multireference method: its electronic engines are plane-wave Kohn–Sham DFT \
             (method.method = \"PW-DFT\") and the Gaussian Bloch Hartree–Fock, DFT and \
             single-reference MP2 methods (\"GTO-HF\", \"GTO-DFT\", \"GTO-MP2\")",
        ));
    }
    if crate::interaction::requested(spec) {
        return Err(refuse(
            format!(
                "a multireference calculation ({name}) with a retained interaction \
                 (engine.interaction)"
            ),
            "the retained-interaction route runs HF, RHF, UHF, ROHF and MP2 only; drop \
             engine.interaction, or name one of those methods",
        ));
    }
    if spec.method.ecp.is_some() {
        return Err(refuse(
            format!(
                "a multireference calculation ({name}) with an effective core potential \
                 (method.ecp)"
            ),
            "an ECP is selected by its basis on the ECP routes, which answer the multireference \
             methods by their own names: method.method = \"ECP-CASCI\", \"ECP-CASSCF\", \
             \"ECP-NEVPT2\" or \"ECP-CASPT2\" with a def2-SVP/TZVP or LANL2DZ basis",
        ));
    }
    if spec.method.nuclei.is_some() {
        return Err(refuse(
            format!(
                "a multireference calculation ({name}) with an explicit nuclear model or an \
                 X2C Hamiltonian (method.nuclei)"
            ),
            "the X2C route runs its own mean-field methods and has no multireference step; \
             the multireference methods use the non-relativistic point-nucleus Hamiltonian \
             only in this build",
        ));
    }
    if !spec.method.functional.is_empty() || spec.method.xc.is_some() {
        return Err(refuse(
            format!("a multireference calculation ({name}) on a Kohn-Sham reference"),
            "the starting orbitals are the job's Hartree-Fock ones and the energy is a \
             wavefunction energy; this build does not combine it with a functional. Drop \
             method.functional and method.xc",
        ));
    }
    if !spec.method.solvent.is_empty() {
        return Err(refuse(
            format!(
                "a multireference calculation ({name}) with a solvent model ({:?})",
                spec.method.solvent
            ),
            "implicit solvation is implemented for HF and Kohn-Sham energies only: no reaction \
             field of a multireference density is built. Drop method.solvent, \
             method.dielectric and method.cavity",
        ));
    }
    if spec.method.dielectric.is_some() || spec.method.cavity.is_some() {
        return Err(refuse(
            format!(
                "a multireference calculation ({name}) with solvent controls \
                 (method.dielectric or method.cavity)"
            ),
            "implicit solvation is implemented for HF and Kohn-Sham energies only. Drop \
             method.dielectric and method.cavity",
        ));
    }
    if spec.embedding.is_some() {
        return Err(refuse(
            format!("a multireference calculation ({name}) in external point charges (embedding)"),
            "point-charge embedding is implemented for HF and Kohn-Sham energies only: the \
             charges' potential is not in the Hamiltonian the multireference methods are \
             given. Drop the embedding block",
        ));
    }
    Ok(())
}

/// Anything but the energy.
fn refuse_other_properties(spec: &JobSpec, name: &str) -> Result<()> {
    // The nuclear derivatives are numerical, central differences of the
    // method's total energy; that route's own door
    // (`numerical_derivatives::validate_request`) refuses what it does not
    // run — selected CI, a state average, a factorised route, a threshold
    // selection of the space — in its own words.
    if spec.task.prop == "energy"
        || crate::numerical_derivatives::PROPERTIES.contains(&spec.task.prop.as_str())
        || crate::field_dipole::property_requested(spec)
    {
        return Ok(());
    }
    Err(refuse(
        format!(
            "task.prop = {:?} with a multireference method ({name})",
            spec.task.prop
        ),
        "task.prop = \"energy\", the numerical derivatives (\"gradient\", \"optimize\", \
         \"saddle\", \"irc\", \"frequencies\": central differences of the total energy) and \
         the finite-field dipole and polarizability (\"dipole\", \"polarizability\") are \
         implemented for CASSCF, NEVPT2 and CASPT2. No multireference response or relaxed \
         density exists in this build, so a hyperpolarizability, an anharmonic analysis or an \
         elastic band is refused. A resource or dynamics \
         estimate is made for a Hamiltonian, not for an energy: request it on an RHF job \
         with the same task.active_space, or export this job's Hamiltonian with task.fcidump",
    ))
}

/// An accuracy target or its budget: the contract's ladder has no
/// multireference rung, and a pinned method is not the contract's to change.
fn refuse_contract(spec: &JobSpec, name: &str) -> Result<()> {
    for (field, value) in [
        ("task.target", spec.task.target.as_deref()),
        ("task.budget", spec.task.budget.as_deref()),
    ] {
        if let Some(value) = value {
            return Err(refuse(
                format!("{field} = {value:?} on a multireference job ({name})"),
                "the accuracy contract chooses among HF and MP2 levels it has an error model \
                 for; it has none for a multireference method and never selects one. Drop \
                 task.target and task.budget to run the method as pinned",
            ));
        }
    }
    Ok(())
}

/// The integral representations a method does not read. An unknown
/// `engine.fock` spelling, and an `engine.auxiliary` with no fitted build to
/// use it, are left to the resolver, which refuses both by field.
///
/// Selected CI reads the dense array and nothing else. The three
/// orbital-optimising methods also run from fitted or Cholesky factors
/// ([`Route`]), and are refused only what neither route is: an
/// integral-direct reference with no decomposition behind it, both
/// factorisations at once, a correlation auxiliary basis with no fit or no
/// perturbation theory to use it, a correlation-fitting set as the
/// mean-field set, and — on either factorised route — the determinant frame
/// and the two selections that read the dense array.
#[allow(
    clippy::too_many_lines,
    reason = "one refusal per combination, each in its own words"
)]
fn refuse_other_integrals(spec: &JobSpec, method: Method) -> Result<()> {
    let name = method.label();
    let fock = spec.engine.fock.as_deref();
    let cholesky = spec.engine.cholesky_threshold;
    match (fock, cholesky) {
        (Some("direct"), None) => {
            return Err(refuse(
                format!("a multireference calculation ({name}) with engine.fock = \"direct\""),
                "an integral-direct reference holds no four-index array for the dense route \
                 to read, and none is built behind it. Add \
                 engine.cholesky_threshold: the Cholesky vectors are then decomposed \
                 integral-directly and the factorised methods run from them. Or set \
                 engine.fock to \"df\" for the density-fitted route, or leave it unset for \
                 the dense one",
            ));
        }
        (Some("df"), Some(threshold)) => {
            return Err(refuse(
                format!(
                    "a multireference calculation ({name}) with engine.fock = \"df\" and a \
                     Cholesky factorization (engine.cholesky_threshold = {threshold:e})"
                ),
                "two factorisations of the same integrals: the density-fitted route reads them \
                 from the fitting sets (engine.auxiliary, engine.auxiliary_correlation) and the \
                 Cholesky route from the decomposition. Drop engine.cholesky_threshold for the \
                 fitted route, or engine.fock for the Cholesky one",
            ));
        }
        _ => {}
    }
    if let Some(threshold) = cholesky
        && threshold > cc_factorized::MAX_CHOLESKY_THRESHOLD
    {
        return Err(invalid(
            "engine.cholesky_threshold",
            format!(
                "a multireference calculation ({name}) from Cholesky vectors accepts a threshold \
                 of at most {:e} Eh: above it the factors describe some other molecule; got \
                 {threshold:e}",
                cc_factorized::MAX_CHOLESKY_THRESHOLD
            ),
        ));
    }
    if let Some(value) = spec.engine.auxiliary_correlation.as_deref() {
        if fock != Some("df") {
            return Err(refuse(
                format!(
                    "a multireference calculation ({name}) with engine.auxiliary_correlation = \
                     {value:?}"
                ),
                "a correlation auxiliary basis is read by the density-fitted route only. Set \
                 engine.fock to \"df\", or drop it",
            ));
        }
        if matches!(method, Method::Casscf | Method::Sci) {
            return Err(invalid(
                "engine.auxiliary_correlation",
                format!(
                    "{value:?} would be read by a perturbation theory's labelled integrals, and \
                     {name} runs none: every term of it is built from the mean-field set \
                     (engine.auxiliary). A setting accepted and discarded is not offered. Drop \
                     it, or name NEVPT2 or CASPT2"
                ),
            ));
        }
    }
    if fock == Some("df")
        && let Some(value) = spec.engine.auxiliary.as_deref()
        && is_correlation_fitting_set(value)
    {
        return Err(refuse(
            format!(
                "a multireference calculation ({name}) with the correlation-fitting set {value:?} \
                 as its mean-field set (engine.auxiliary)"
            ),
            &format!(
                "engine.auxiliary is the set the SCF, the core's mean field, the active \
                 Hamiltonian and the orbital optimisation are fitted over, and a set made for \
                 correlation integrals misses that by a millihartree — measured, above the \
                 heuristic the error budget carries, and not detectable by the method. Drop \
                 engine.auxiliary for the Coulomb-and-exchange set ({}), and name {value:?} \
                 as engine.auxiliary_correlation if the perturbation theory should read it. \
                 The rule is by name: the vendored basis metadata records no role, so the \
                 correlation-fitting sets are the list {}",
                crate::settings::JK_FITTING_SETS.join(", "),
                crate::settings::RI_FITTING_SETS.join(", ")
            ),
        ));
    }
    if route(spec) == Route::Dense {
        return Ok(());
    }
    let factors = if fock == Some("df") {
        "engine.fock = \"df\""
    } else {
        "engine.cholesky_threshold"
    };
    if spec
        .method
        .multireference
        .as_ref()
        .and_then(|block| block.evaluation.as_deref())
        .is_some_and(|evaluation| evaluation.eq_ignore_ascii_case("frame"))
    {
        return Err(refuse(
            format!(
                "{name} with method.multireference.evaluation = \"frame\" from factorised \
                 integrals ({factors})"
            ),
            "the determinant frame applies the Hamiltonian over determinants of every orbital \
             and reads the n^4 array, which a factorised job never forms. Drop \
             method.multireference.evaluation for the factored evaluation, or drop the \
             factorisation for the dense route",
        ));
    }
    if let Some(selection) = spec
        .task
        .active_space
        .as_ref()
        .and_then(|space| space.selection.as_deref())
        .filter(|selection| {
            selection.eq_ignore_ascii_case("natural") || selection.eq_ignore_ascii_case("entropy")
        })
    {
        return Err(refuse(
            format!(
                "a factorised multireference calculation ({name}, {factors}) with \
                 task.active_space.selection = {selection:?}"
            ),
            "the natural and entropy selections read MP2 natural orbitals this route builds \
             from the dense four-index array, which a factorised job never forms. Use the \
             window or the avas selection, which read no integrals, or drop the factorisation \
             for the dense route",
        ));
    }
    Ok(())
}

/// Frozen natural orbitals and basis-set ladders: truncations and
/// extrapolations of the orbital space that exist for MP2 only.
fn refuse_other_spaces(spec: &JobSpec, name: &str) -> Result<()> {
    if let Some(cutoff) = spec.method.fno_threshold {
        return Err(refuse(
            format!(
                "frozen natural orbitals with a multireference method ({name}, \
                 method.fno_threshold = {cutoff:e})"
            ),
            "the frozen-natural-orbital truncation is implemented for MP2 only. Drop \
             method.fno_threshold; the orbital space of a multireference job is set by \
             task.active_space and method.frozen_core",
        ));
    }
    if spec.method.basis.contains('[') {
        return Err(refuse(
            format!(
                "complete-basis-set extrapolation of a multireference energy ({name}/{})",
                spec.method.basis
            ),
            "the ladder's lower rungs run Hartree-Fock and MP2 only, so no multireference \
             energy exists to extrapolate; name one basis set",
        ));
    }
    Ok(())
}

/// Everything a job can ask for that is computed from the reference: its
/// density, its orbitals, or fragments of it.
fn refuse_reference_analyses(spec: &JobSpec, name: &str) -> Result<()> {
    let task = &spec.task;
    let asked = [
        ("task.counterpoise", task.counterpoise.is_some()),
        ("task.split_calibration", task.split_calibration.is_some()),
        ("task.encoding", task.encoding.is_some()),
        ("task.spectral", task.spectral.is_some()),
        ("task.sparsity", task.sparsity.is_some()),
        ("task.dynamics", task.dynamics.is_some()),
        ("task.localize", task.localize.is_some()),
        ("task.irreps", task.irreps),
        ("task.bond_orders", task.bond_orders),
        ("task.charges", task.charges.is_some()),
        ("task.resp", task.resp.is_some()),
        ("task.resp_topology", task.resp_topology.is_some()),
        ("task.resp_import", task.resp_import.is_some()),
        ("task.resp_ensemble", task.resp_ensemble.is_some()),
        ("task.charge_grid", task.charge_grid.is_some()),
        ("task.bader", task.bader.is_some()),
        ("task.bader_convergence", task.bader_convergence.is_some()),
        ("task.hirshfeld_i", task.hirshfeld_i.is_some()),
        ("task.multipoles", task.multipoles.is_some()),
    ];
    match asked.iter().find(|(_, set)| *set) {
        None => Ok(()),
        Some((field, _)) => Err(refuse(
            format!("{field} on a multireference job ({name})"),
            "a multireference job computes the energy and, on request, the FCIDUMP of its \
             active-space Hamiltonian (task.fcidump) and its own orbitals and density \
             (task.molden, task.cubes), and nothing else in this build. Fragment and resource \
             machinery runs HF and MP2 only, and a population or localisation analysis here \
             would describe the Hartree-Fock reference under a multireference level. Request \
             it on an RHF job",
        )),
    }
}

/// Whether `method.frozen_core` asks for a frozen core at all: `"none"` and
/// a count of zero do not.
fn freezes_core(spec: &JobSpec) -> bool {
    match spec.method.frozen_core.as_ref() {
        None | Some(FrozenCoreSpec::Count(0)) => false,
        Some(FrozenCoreSpec::Named(name)) => !name.eq_ignore_ascii_case("none"),
        Some(FrozenCoreSpec::Count(_)) => true,
    }
}

/// The active space a method needs, and the parts of the block that belong
/// to a resource estimate. `name` is the method as the job spelled it: the
/// ECP route's `ECP-CASSCF`, `ECP-NEVPT2` and `ECP-CASPT2` are judged here as
/// the all-electron methods they run, and its `ECP-CASCI` as CASSCF, whose
/// space it is.
pub(crate) fn admit_active_space(spec: &JobSpec, method: Method, name: &str) -> Result<()> {
    let Some(space) = spec.task.active_space.as_ref() else {
        if method.optimises_orbitals() {
            return Err(invalid(
                "task.active_space",
                format!(
                    "{name} needs an active space and the job names none: set \
                     task.active_space to {{\"electrons\": N, \"orbitals\": M}}, with a \
                     \"selection\" of window (the default), natural, avas or entropy. Only \
                     SCI runs without one, over every orbital above the frozen core"
                ),
            ));
        }
        return Ok(());
    };
    for (field, value) in [
        ("task.active_space.diagnostic", space.diagnostic.as_deref()),
        (
            "task.active_space.construction",
            space.construction.as_deref(),
        ),
    ] {
        if let Some(value) = value {
            return Err(invalid(
                field,
                format!(
                    "{value:?} is a control of a resource estimate's active-space error term; \
                     a {name} job computes the energy in the space and reads neither. Drop it"
                ),
            ));
        }
    }
    let rule = space.selection.as_deref().unwrap_or("window");
    let windowed = rule.eq_ignore_ascii_case("window");
    admit_rule(spec, rule)?;
    // The run sizes an AVAS, entropy or UNO space; a pick's list sizes its own.
    let sized_by_the_run = ["avas", "entropy", "uno", "picked"]
        .iter()
        .any(|sized| rule.eq_ignore_ascii_case(sized));
    if !sized_by_the_run && (space.electrons == 0 || space.orbitals == 0) {
        return Err(invalid(
            "task.active_space",
            format!(
                "{name} in an active space of {} electrons in {} orbitals: a multireference \
                 method needs at least one active electron and one active orbital. With \
                 nothing active CASSCF is Hartree-Fock and the perturbation theories are \
                 second-order theory on its determinant; request RHF or MP2 by name",
                space.electrons, space.orbitals
            ),
        ));
    }
    if spec.mol.mult != 1 && !windowed {
        return Err(refuse(
            format!(
                "an open-shell multireference calculation ({name} at multiplicity {}) with \
                 task.active_space.selection = {:?}",
                spec.mol.mult,
                space.selection.as_deref().unwrap_or("window")
            ),
            OPEN_SHELL_HINT,
        ));
    }
    if freezes_core(spec) {
        if method == Method::Sci {
            return Err(invalid(
                "method.frozen_core",
                "a selected CI in task.active_space already holds every orbital below the \
                 space doubly occupied; a frozen core adds nothing to it and is not accepted \
                 and discarded. Drop method.frozen_core, or drop task.active_space to select \
                 over every orbital above the frozen core"
                    .into(),
            ));
        }
        if !windowed {
            return Err(refuse(
                format!(
                    "method.frozen_core on a multireference job ({name}) with \
                     task.active_space.selection = {:?}",
                    space.selection.as_deref().unwrap_or("window")
                ),
                "the frozen orbitals are the lowest canonical Hartree-Fock ones, which is a \
                 statement about the window selection's orbitals only: natural, AVAS and \
                 entropy spaces are chosen in rotated orbitals whose lowest columns are not \
                 the core. Drop method.frozen_core, or use the window selection",
            ));
        }
    }
    Ok(())
}

/// The rules read by a few kinds of job only, each refused everywhere else
/// under its own name: [`admit_uno`] and [`admit_picked`].
pub(crate) fn admit_rule(spec: &JobSpec, rule: &str) -> Result<()> {
    if rule.eq_ignore_ascii_case("uno") {
        admit_uno(spec)?;
    }
    if rule.eq_ignore_ascii_case("picked") {
        admit_picked(spec)?;
    }
    Ok(())
}

/// The jobs that read AVAS labels with a principal quantum number (`"N 2p"`),
/// which project on the minimal set instead of on the working basis: the
/// all-electron molecular routes. The supplied-Hamiltonian routes (ECP pairs,
/// X2C, retained interaction) and periodic cells resolve their labels against
/// their own basis and were not run against a second one.
pub(crate) fn admit_minimal_avas(spec: &JobSpec) -> Result<()> {
    if crate::periodic::requested(spec)
        || crate::interaction::requested(spec)
        || crate::ecp::requested(spec)
        || crate::x2c::requested(spec)
    {
        return Err(refuse(
            "task.active_space.atomic_orbitals with a principal quantum number on a periodic, \
             retained-interaction, ECP or X2C route"
                .into(),
            "a label such as \"N 2p\" names a shell of the STO-3G minimal set and was run in \
             the all-electron molecular Hamiltonian only. Name the shells by letter alone \
             (\"N p\") to project on this route's own basis",
        ));
    }
    Ok(())
}

/// The UNO rule as its refusals name it.
const UNO: &str = "task.active_space.selection = \"uno\"";

/// What the UNO rule is and where it is offered; the hint of its refusals.
pub(crate) const UNO_HINT: &str = "the uno rule converges a UHF determinant with the job's SCF \
    settings, following its instabilities, and takes the natural orbitals of its charge \
    density that are fractionally occupied. It was run on an all-electron closed-shell CASSCF \
    energy over the dense integrals and is offered there only. Use the window, natural, avas \
    or entropy selection";

/// The one kind of job that reads `task.active_space.selection = "uno"`: an
/// all-electron closed-shell CASSCF energy on the dense route, state
/// specific, on the complete determinant sector, with no export, no frozen
/// core and the deterministic providers. Everything else is refused under
/// the member's name: no other consumer of an active space has the rule,
/// and none of the combinations was run.
///
/// # Errors
/// [`QError::Unsupported`] naming the member and what it met.
pub(crate) fn admit_uno(spec: &JobSpec) -> Result<()> {
    let refusal = |what: String| refuse(format!("{UNO} {what}"), UNO_HINT);
    if requested(spec) != Some(Method::Casscf) {
        return Err(refusal(format!(
            "with method.method = {:?}: the rule is read by a CASSCF job only; no \
             perturbation theory, pair-density functional, selected CI, ECP or X2C route and \
             no resource or dynamics estimate was run from its orbitals",
            spec.method.method
        )));
    }
    if spec.task.prop != "energy" {
        return Err(refusal(format!(
            "with task.prop = {:?}: only the energy is computed; a derivative would select \
             the space again at every displaced geometry, where an occupation can cross the \
             threshold",
            spec.task.prop
        )));
    }
    if spec.mol.mult != 1 {
        return Err(refusal(format!(
            "on an open shell (mol.mult = {}): the rule was run on closed-shell references \
             only",
            spec.mol.mult
        )));
    }
    if crate::periodic::requested(spec)
        || crate::interaction::requested(spec)
        || crate::ecp::requested(spec)
        || crate::x2c::requested(spec)
    {
        return Err(refusal(
            "on a periodic, retained-interaction, ECP or X2C route: the UHF determinant was \
             converged in the all-electron molecular Hamiltonian only"
                .into(),
        ));
    }
    if let Some(block) = spec.method.multireference.as_ref() {
        for (member, set) in [
            ("states", block.states.is_some()),
            ("target", block.target.is_some()),
            ("selected", block.selected.is_some()),
        ] {
            if set {
                return Err(refusal(format!(
                    "with method.multireference.{member}: the rule was run for the lowest \
                     state of the complete singlet sector only"
                )));
            }
        }
    }
    if route(spec) != Route::Dense {
        return Err(refusal(
            "on a factorised route (engine.fock = \"df\" or engine.cholesky_threshold): the \
             starting determinant is checked on the dense exact integrals"
                .into(),
        ));
    }
    if spec.engine.eri_kernel.is_some() {
        return Err(refusal(
            "with engine.eri_kernel: the UHF determinant is converged on the default \
             integral kernel and the mix was not run"
                .into(),
        ));
    }
    if spec.task.fcidump || spec.task.operators.is_some() {
        return Err(refusal(
            "with task.fcidump or task.operators: the exports were not run from these orbitals"
                .into(),
        ));
    }
    if freezes_core(spec) {
        return Err(refusal(
            "with method.frozen_core: natural orbitals of a UHF density mix the core with \
             the valence orbitals, so their lowest columns are not the canonical core"
                .into(),
        ));
    }
    if let Some(providers) = spec.task.providers.as_ref() {
        for (site, named) in [
            ("active_space", providers.active_space.as_deref()),
            ("initial_guess", providers.initial_guess.as_deref()),
        ] {
            if named.is_some_and(|name| !name.eq_ignore_ascii_case("default")) {
                return Err(refusal(format!(
                    "with task.providers.{site}: the rule is deterministic and reads no \
                     learned or injected provider"
                )));
            }
        }
    }
    Ok(())
}

/// The picked rule as its refusals name it.
const PICKED: &str = "task.active_space.selection = \"picked\"";

/// What the picked rule is and where it is offered; the hint of its refusals.
pub(crate) const PICKED_HINT: &str = "the picked rule takes the canonical orbitals a job names, \
    with every other occupied orbital as core, by moving columns of the reference's own \
    orbitals. It was run on all-electron closed-shell CASSCF, NEVPT2, CASPT2 and SCI energies \
    of the lowest state over the dense integrals, and is offered there only. Use the window \
    selection, or avas to build the space around chosen atomic orbitals";

/// The jobs that read `task.active_space.selection = "picked"`: an
/// all-electron closed-shell CASSCF, NEVPT2, CASPT2 or SCI energy of the
/// lowest state on the dense route, with no frozen core, no export and the
/// deterministic selector. SCI is the one that keeps the picked orbitals as
/// they are: the other three optimise them, and can leave the pick. Everything else is refused under the member's
/// name: the rule is a permutation any consumer of an active space could
/// take, and none of the other combinations was run.
///
/// The numbering is the reason for the two that are not about testing. A pick
/// names orbitals by their place in the energy order at one geometry, and two
/// orbitals can change places when the nuclei move, so a derivative, which
/// selects again at every displaced geometry, would not differentiate one
/// space. And the frozen core is the lowest canonical orbitals, which a pick
/// may have taken.
///
/// # Errors
/// [`QError::Unsupported`] naming the member and what it met.
pub(crate) fn admit_picked(spec: &JobSpec) -> Result<()> {
    let refusal = |what: String| refuse(format!("{PICKED} {what}"), PICKED_HINT);
    if !matches!(
        requested(spec),
        Some(Method::Casscf | Method::Nevpt2 | Method::Caspt2 | Method::Sci)
    ) {
        return Err(refusal(format!(
            "with method.method = {:?}: the rule is read by CASSCF, NEVPT2, CASPT2 and SCI \
             jobs only; no pair-density functional, ECP or X2C route and no resource or \
             dynamics estimate was run from a pick",
            spec.method.method
        )));
    }
    if spec.task.prop != "energy" {
        return Err(refusal(format!(
            "with task.prop = {:?}: only the energy is computed; a derivative selects the \
             space again at every displaced geometry, and a pick names orbitals by their \
             place in the energy order, which two orbitals can exchange when the nuclei move",
            spec.task.prop
        )));
    }
    if spec.mol.mult != 1 {
        return Err(refusal(format!(
            "on an open shell (mol.mult = {}): an open shell starts from ROHF orbitals with \
             every singly occupied orbital active, and the rule was run on closed-shell \
             references only",
            spec.mol.mult
        )));
    }
    if crate::periodic::requested(spec)
        || crate::interaction::requested(spec)
        || crate::ecp::requested(spec)
        || crate::x2c::requested(spec)
    {
        return Err(refusal(
            "on a periodic, retained-interaction, ECP or X2C route: the rule was run in the \
             all-electron molecular Hamiltonian only"
                .into(),
        ));
    }
    if let Some(block) = spec.method.multireference.as_ref() {
        for (member, set) in [
            ("states", block.states.is_some()),
            ("target", block.target.is_some()),
            ("selected", block.selected.is_some()),
        ] {
            if set {
                return Err(refusal(format!(
                    "with method.multireference.{member}: the rule was run for the lowest \
                     state of the complete singlet sector only"
                )));
            }
        }
    }
    if route(spec) != Route::Dense {
        return Err(refusal(
            "on a factorised route (engine.fock = \"df\" or engine.cholesky_threshold): the \
             rule was run on the dense exact integrals only"
                .into(),
        ));
    }
    if spec.task.fcidump || spec.task.operators.is_some() {
        return Err(refusal(
            "with task.fcidump or task.operators: the exports were not run from a pick".into(),
        ));
    }
    if freezes_core(spec) {
        return Err(refusal(
            "with method.frozen_core: the frozen orbitals are the lowest canonical ones, \
             which a pick may have taken into the active space"
                .into(),
        ));
    }
    if let Some(providers) = spec.task.providers.as_ref()
        && providers
            .active_space
            .as_deref()
            .is_some_and(|name| !name.eq_ignore_ascii_case("default"))
    {
        return Err(refusal(
            "with task.providers.active_space: a pick is the job's own choice of orbitals, \
             and an injected selector would replace it"
                .into(),
        ));
    }
    Ok(())
}

/// Why an open shell is offered with the window selection only; shared with
/// the capabilities document.
pub(crate) const OPEN_SHELL_HINT: &str = "an open shell starts from the job's ROHF orbitals with \
    every singly occupied orbital active, and is offered with the window selection only: the \
    natural, AVAS and entropy rules read MP2 natural orbitals or project the occupied space of \
    a closed-shell reference. Use task.active_space.selection = \"window\"";

/// The partition and the sector a calculation runs in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Shape {
    /// Core and active orbitals as columns of the coefficient matrix.
    pub(crate) space: ActiveSpace,
    /// Active electrons by spin.
    pub(crate) sector: Sector,
}

/// The window of a reference with `doubly` doubly and `singly` singly
/// occupied orbitals: [`active::window`] for a closed shell, so the refusals
/// are the ones a resource estimate gives, and [`active::window_open`]
/// otherwise.
fn window(
    doubly: usize,
    singly: usize,
    orbitals: usize,
    active_electrons: usize,
    active_orbitals: usize,
) -> Result<Shape> {
    if singly == 0 {
        let space = active::window(doubly, orbitals, active_electrons, active_orbitals)?;
        let pairs = space.electrons / 2;
        return Ok(Shape {
            space,
            sector: Sector {
                alpha: pairs,
                beta: pairs,
            },
        });
    }
    let open = active::window_open(doubly, singly, orbitals, active_electrons, active_orbitals)?;
    Ok(Shape {
        space: open.space,
        sector: Sector {
            alpha: open.alpha,
            beta: open.beta,
        },
    })
}

/// Every orbital above the frozen core, with every electron above it: the
/// space of a selected CI that names none.
fn full_space(occupation: Occupation, orbitals: usize, frozen_core: usize) -> Result<Shape> {
    if frozen_core > occupation.beta || frozen_core > orbitals {
        return Err(invalid(
            "method.frozen_core",
            format!(
                "{frozen_core} frozen orbitals, but the reference has {} doubly occupied \
                 orbitals among {orbitals}",
                occupation.beta
            ),
        ));
    }
    Ok(Shape {
        space: ActiveSpace {
            core: (0..frozen_core).collect(),
            active: (frozen_core..orbitals).collect(),
            electrons: occupation.total() - 2 * frozen_core,
        },
        sector: Sector {
            alpha: occupation.alpha - frozen_core,
            beta: occupation.beta - frozen_core,
        },
    })
}

/// The shape a job will run in, from the counts alone, when the request
/// fixes them: `None` for the AVAS and entropy selections, whose size is
/// decided by the converged reference.
///
/// The orbital count is taken as the basis functions, which no overlap rank
/// exceeds; for the natural selection the columns differ from the window's
/// and the counts do not.
///
/// # Errors
/// The refusals of the window rule, and [`QError::InvalidInput`] for a frozen
/// core the partition cannot hold.
pub(crate) fn planned_shape(
    active: Option<&ActiveSpaceSettings>,
    functions: usize,
    occupation: Occupation,
    frozen_core: usize,
) -> Result<Option<Shape>> {
    let Some(active) = active else {
        return full_space(occupation, functions, frozen_core).map(Some);
    };
    if matches!(active.selection, "avas" | "entropy" | "uno") {
        return Ok(None);
    }
    // A pick runs in the window of its own counts, once its columns are moved
    // there; what the counts cannot say is whether the list fits the basis.
    if let Some(&beyond) = active
        .picked
        .as_ref()
        .and_then(|columns| columns.iter().find(|&&k| k >= functions))
    {
        return Err(invalid(
            "task.active_space.picked_orbitals",
            format!(
                "orbital {} is past the {functions} orbitals the basis has",
                beyond + 1
            ),
        ));
    }
    let shape = window(
        occupation.beta,
        occupation.alpha - occupation.beta,
        functions,
        active.electrons,
        active.orbitals,
    )?;
    admit_frozen_core(frozen_core, &shape.space)?;
    Ok(Some(shape))
}

fn admit_frozen_core(frozen_core: usize, space: &ActiveSpace) -> Result<()> {
    if frozen_core <= space.core.len() {
        return Ok(());
    }
    Err(invalid(
        "method.frozen_core",
        format!(
            "{frozen_core} frozen orbitals, but the active space leaves {} core orbitals \
             below it; freeze at most that many or choose a smaller space",
            space.core.len()
        ),
    ))
}

fn binomial(n: usize, k: usize) -> u128 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    (1..=k).fold(1_u128, |count, i| count * (n - k + i) as u128 / i as u128)
}

/// The one ceiling of a selected CI that the shape decides: the width of a
/// determinant word.
fn admit_selected(name: &str, shape: &Shape, functions: usize) -> Result<()> {
    let active = shape.space.active.len();
    if active <= sci::MAX_ORBITALS {
        return Ok(());
    }
    Err(refuse(
        format!(
            "selected CI ({name}) over {active} orbitals ({functions} basis functions with {} \
             held in the core)",
            shape.space.core.len()
        ),
        &format!(
            "a determinant is one 64-bit word, two bits per orbital, and holds at most {} \
             orbitals. Name a task.active_space of at most that many orbitals, freeze more of \
             the core, or use a smaller basis",
            sci::MAX_ORBITALS
        ),
    ))
}

/// A fit with more vectors than the basis has symmetric products stores more
/// than the integrals it stands for, and the factorised methods refuse such
/// factors as linearly dependent: turned away here, from the counts, before
/// the SCF. A decomposition's rank never exceeds the products, and is
/// admitted at one vector.
fn refuse_oversized_fit(name: &str, counts: Counts, functions: usize) -> Result<()> {
    let products = functions.saturating_mul(functions.saturating_add(1)) / 2;
    let Some(offered) = [Some(counts.mean_field), counts.correlation]
        .into_iter()
        .flatten()
        .find(|&count| count > products)
    else {
        return Ok(());
    };
    Err(refuse(
        format!(
            "a multireference calculation ({name}) with engine.fock = \"df\": a fitting set of \
             {offered} functions over {functions} basis functions, which have only {products} \
             symmetric products"
        ),
        "such factors store more than the integrals they stand for, and the factorised methods \
         refuse them as linearly dependent. Leave engine.fock unset for the dense route, which \
         is the smaller calculation at this size, or use a larger orbital basis",
    ))
}

/// The factorised CASSCF's own storage against its ceiling, at the vector
/// counts given.
fn admit_factorised(
    method: Method,
    resolved: &Controls,
    shape: &Shape,
    functions: usize,
    frozen_core: usize,
    counts: Counts,
) -> Result<()> {
    let name = method.label();
    let (optimisation, _) =
        factorised_bytes(method, resolved, shape, functions, frozen_core, counts)?;
    if optimisation <= casscf_factorized::MAX_WORKSPACE_BYTES {
        return Ok(());
    }
    Err(refuse(
        format!(
            "a factorised multireference calculation ({name}) over {functions} orbitals, {} of \
             them occupied, and at least {} vectors: its CASSCF workspace is {optimisation} bytes",
            shape.space.core.len() + shape.space.active.len(),
            counts.mean_field
        ),
        &format!(
            "the factorised CASSCF stores no n^4 array but does store the integral classes \
             with two occupied indices and the orbital Hessian, and is admitted for at most {} \
             bytes. Freeze core orbitals (method.frozen_core), choose a smaller active space \
             or use a smaller basis",
            casscf_factorized::MAX_WORKSPACE_BYTES
        ),
    ))
}

/// The refusals that follow from the function count and the shape alone, so
/// that a job is turned away before its SCF and a plan is not returned for a
/// job the run refuses.
///
/// # Errors
/// Returns [`QError::Unsupported`] naming the method and the ceiling:
/// [`casscf::MAX_ORBITALS`], [`casscf::MAX_ROTATIONS`], the determinant
/// count against what solves it (`admit_determinants`: the dense ceiling
/// [`casci::MAX_DETERMINANTS`] for NEVPT2, CASPT2 and a CASSCF that names
/// the dense solver; the direct solver's addressing otherwise), the
/// 32-orbital word of
/// selected CI and of the determinant frame ([`mrpt::FRAME_ORBITALS`]) when
/// a job asks for that evaluation by name, and whatever the perturbation
/// theories' own shape checks refuse. Neither NEVPT2 nor CASPT2 has an
/// orbital ceiling of its own below CASSCF's in the factored evaluation,
/// which is what runs by default: their storage is admitted against the
/// memory budget.
///
/// A factorised job (`vectors` given) is not held to
/// [`casscf::MAX_ORBITALS`], which is the dense arrays' ceiling: its CASSCF
/// is held to its own `workspace_bytes` against
/// [`casscf_factorized::MAX_WORKSPACE_BYTES`] at the vector counts given,
/// and to the same determinant rule; the rotation ceiling is the stored
/// Hessian's and binds only the dense route.
pub(crate) fn admit_size(
    method: Method,
    resolved: &Controls,
    shape: Option<&Shape>,
    functions: usize,
    frozen_core: usize,
    vectors: Option<Counts>,
) -> Result<()> {
    let name = method.label();
    if method == Method::Sci {
        // The word's ceiling first, on either route, then a fit no larger
        // than the integrals it stands for: both before the SCF. A factorised
        // selected CI has no ceiling of its own beyond these; its storage is
        // admitted against the memory budget.
        shape.map_or(Ok(()), |shape| admit_selected(name, shape, functions))?;
        return vectors.map_or(Ok(()), |counts| {
            refuse_oversized_fit(name, counts, functions)
        });
    }
    vectors.map_or(Ok(()), |counts| {
        refuse_oversized_fit(name, counts, functions)
    })?;
    if vectors.is_none() && functions > casscf::MAX_ORBITALS {
        return Err(refuse(
            format!("a multireference calculation ({name}) over {functions} orbitals"),
            &format!(
                "the dense form holds the molecular-orbital integrals of every orbital as \
                 four-index arrays and accepts at most {} orbitals. CASSCF, NEVPT2 and CASPT2 \
                 also run from three-index factors, which form no such array and are bounded \
                 by their own storage instead: set engine.fock to \"df\", or \
                 engine.cholesky_threshold with engine.fock = \"direct\". Otherwise use a \
                 smaller basis",
                casscf::MAX_ORBITALS
            ),
        ));
    }
    // The perturbation theories carry the core and external labels on the
    // integrals and are bounded by `casscf::MAX_ORBITALS` above and by the
    // memory their own `workspace_bytes` admits. The determinant frame's
    // word binds only a job that asks for the frame by name.
    if matches!(method, Method::Nevpt2 | Method::Caspt2)
        && resolved.evaluation == Some(Evaluation::Frame)
        && functions > mrpt::FRAME_ORBITALS
    {
        return Err(refuse(
            format!(
                "{name} over {functions} orbitals with method.multireference.evaluation = \
                 \"frame\""
            ),
            &format!(
                "the determinant frame writes core, active and external orbitals as bits of \
                 one 64-bit word: at most {} orbitals in all. Drop \
                 method.multireference.evaluation for the factored evaluation, which \
                 evaluates the same theory and is bounded by memory, or use a smaller basis",
                mrpt::FRAME_ORBITALS
            ),
        ));
    }
    let Some(shape) = shape else {
        return Ok(());
    };
    let (core, active) = (shape.space.core.len(), shape.space.active.len());
    admit_determinants(method, resolved, shape)?;
    admit_states(name, resolved, shape)?;
    let rotations = core.saturating_sub(frozen_core) * (functions - core)
        + active * (functions - core - active);
    if vectors.is_none() && rotations > casscf::MAX_ROTATIONS {
        return Err(refuse(
            format!("a multireference calculation ({name}) with {rotations} orbital rotations"),
            &format!(
                "the dense CASSCF stores and diagonalises its orbital Hessian, and accepts at \
                 most {} rotations. Freeze core orbitals (method.frozen_core), use a smaller \
                 basis, or factorise the integrals (engine.fock = \"df\" or \
                 engine.cholesky_threshold), whose CASSCF applies the Hessian to vectors",
                casscf::MAX_ROTATIONS
            ),
        ));
    }
    if let Some(counts) = vectors {
        return admit_factorised(method, resolved, shape, functions, frozen_core, counts);
    }
    perturbation_bytes(method, resolved, shape, functions, frozen_core)
        .map(|_| ())
        .map_err(|error| match error {
            QError::Unsupported { what, hint } => QError::Unsupported {
                what: format!("{name}: {what}"),
                hint,
            },
            other => other,
        })
}

/// The determinant count of the active sector against what solves it.
///
/// CASSCF runs on the dense configuration solver up to
/// [`casci::MAX_DETERMINANTS`] and on the direct one
/// ([`casci::direct`]) above, unless `method.multireference.ci_solver`
/// names one; the direct solver's own bound is the memory budget, which the
/// plan and the run admit [`casscf::workspace_bytes_with`] against, and
/// its 32-bit addressing. NEVPT2 and CASPT2 hold their perturbers as
/// explicit vectors over the active sectors with up to two electrons added
/// or removed, each under the dense ceiling, so their reference sector is
/// held to it whatever solves the CASSCF.
fn admit_determinants(method: Method, resolved: &Controls, shape: &Shape) -> Result<()> {
    let name = method.label();
    let active = shape.space.active.len();
    let space = format!(
        "a multireference calculation ({name}) in an active space of ({}, {}) electrons in \
         {active} orbitals",
        shape.sector.alpha, shape.sector.beta
    );
    if active > 32 {
        return Err(refuse(
            space,
            "a determinant is one 64-bit word of spin orbitals: at most 32 active orbitals. \
             Choose a smaller active space",
        ));
    }
    let determinants = binomial(active, shape.sector.alpha) * binomial(active, shape.sector.beta);
    let dense = determinants <= casci::MAX_DETERMINANTS as u128;
    if matches!(method, Method::Nevpt2 | Method::Caspt2) && !dense {
        return Err(refuse(
            format!("{space}: {determinants} determinants"),
            &format!(
                "{name} holds its perturber functions as explicit vectors over the active \
                 determinant sectors, each bounded by the dense ceiling of {} determinants; \
                 only CASSCF runs on the direct configuration solver above it. Choose a \
                 smaller active space, method CASSCF for the reference alone, or method SCI, \
                 which selects its determinants in fixed orbitals",
                casci::MAX_DETERMINANTS
            ),
        ));
    }
    if resolved.casscf.ci == casci::Solver::Dense && !dense {
        return Err(refuse(
            format!("{space}: {determinants} determinants"),
            &format!(
                "method.multireference.ci_solver = \"dense\" builds the sector matrix and \
                 accepts at most {} determinants. Drop the member (or name \"direct\") for \
                 the direct configuration solver, which is bounded by memory; or choose a \
                 smaller active space, or method SCI",
                casci::MAX_DETERMINANTS
            ),
        ));
    }
    if determinants > casci::direct::MAX_DETERMINANTS as u128 {
        return Err(refuse(
            format!("{space}: {determinants} determinants"),
            &format!(
                "the direct configuration solver addresses at most {} determinants, and its \
                 vectors would not fit any memory budget long before that. Choose a smaller \
                 active space, or method SCI, which selects its determinants in fixed orbitals",
                casci::direct::MAX_DETERMINANTS
            ),
        ));
    }
    Ok(())
}

fn nevpt2_settings(resolved: &Controls, frozen_core: usize) -> nevpt2::Settings {
    let defaults = nevpt2::Settings::default();
    nevpt2::Settings {
        frozen_core,
        partially_contracted: resolved.contraction == Contraction::Partial,
        uncontracted: resolved.contraction == Contraction::Uncontracted,
        evaluation: match resolved.evaluation {
            None => defaults.evaluation,
            Some(Evaluation::Factored) => nevpt2::Evaluation::Factored,
            Some(Evaluation::Frame) => nevpt2::Evaluation::Frame,
        },
        intermediates: resolved.intermediates,
        ..defaults
    }
}

fn caspt2_settings(resolved: &Controls, frozen_core: usize) -> caspt2::Settings {
    let defaults = caspt2::Settings::default();
    caspt2::Settings {
        frozen_core,
        shift: resolved.shift,
        ipea: resolved.ipea,
        regulariser: resolved.regulariser,
        evaluation: match resolved.evaluation {
            None => defaults.evaluation,
            Some(Evaluation::Factored) => caspt2::Evaluation::Factored,
            Some(Evaluation::Frame) => caspt2::Evaluation::Frame,
        },
        ..defaults
    }
}

/// The perturbation theory's own admission for a shape, with its shape
/// refusals; zero for the two methods that run none.
fn perturbation_bytes(
    method: Method,
    resolved: &Controls,
    shape: &Shape,
    orbitals: usize,
    frozen_core: usize,
) -> Result<u64> {
    match method {
        // The pair-density quadrature is admitted by its own driver once the
        // grid exists (`mcpdft::run`).
        Method::Casscf | Method::Sci | Method::Pdft => Ok(0),
        Method::Nevpt2 => nevpt2::workspace_bytes(
            orbitals,
            &shape.space,
            shape.sector,
            &nevpt2_settings(resolved, frozen_core),
        ),
        Method::Caspt2 => caspt2::workspace_bytes(
            orbitals,
            &shape.space,
            shape.sector,
            &caspt2_settings(resolved, frozen_core),
        ),
    }
}

/// The factorised methods' own reservations for a shape at the vector
/// counts given: CASSCF's, and the perturbation theory's (zero for CASSCF).
fn factorised_bytes(
    method: Method,
    resolved: &Controls,
    shape: &Shape,
    functions: usize,
    frozen_core: usize,
    counts: Counts,
) -> Result<(u64, u64)> {
    let optimisation = casscf_factorized::state_averaged_workspace_bytes_with(
        casscf_factorized::Dimensions {
            basis_functions: functions,
            orbitals: functions,
            core: shape.space.core.len(),
            active: shape.space.active.len(),
            frozen_core,
            vectors: counts.mean_field,
        },
        shape.sector,
        rayon::current_num_threads(),
        casscf::OrbitalHessian::Applied,
        resolved
            .states
            .as_ref()
            .map_or(1, casscf::StateAverage::states),
        resolved.casscf.ci,
    )?
    .checked_add(casscf::optimizer_workspace_bytes(
        functions,
        shape.space.core.len(),
        shape.space.active.len(),
        frozen_core,
        shape.sector,
        resolved.casscf.optimizer,
        resolved.casscf.ci,
    )?)
    .ok_or_else(|| invalid("plan.memory", "CASSCF workspace overflow".into()))?;
    let dimensions = mrpt_factorized::Dimensions {
        basis_functions: functions,
        orbitals: functions,
        mean_field_vectors: counts.mean_field,
        correlation_vectors: counts.correlation.unwrap_or(counts.mean_field),
    };
    let perturbation = match method {
        Method::Casscf | Method::Sci | Method::Pdft => 0,
        Method::Nevpt2 => mrpt_factorized::nevpt2_workspace_bytes(
            dimensions,
            &shape.space,
            shape.sector,
            &nevpt2_settings(resolved, frozen_core),
        )?,
        Method::Caspt2 => mrpt_factorized::caspt2_workspace_bytes(
            dimensions,
            &shape.space,
            shape.sector,
            &caspt2_settings(resolved, frozen_core),
        )?,
    };
    Ok((optimisation, perturbation))
}

/// Bytes the multireference stage is admitted for beyond the reference's own
/// storage, for `functions` basis functions, or zero when the shape is the
/// run's to decide.
///
/// For the orbital-optimising methods, the larger of
/// [`casscf::workspace_bytes`] and the perturbation theory's own
/// `workspace_bytes`, which run one after the other. For selected CI, the
/// active Hamiltonian it is given — the `(c + m)⁴` transformed integrals over
/// the core and active orbitals and the `m⁴` active block — and
/// [`sci::workspace_bytes`] for the selection: a worst-case bound, the
/// storage of a calculation that selects its whole `max_determinants` with
/// every connected pair coupled. The selection reserves what it grows to and
/// most stay far inside the bound; a plan that fits is one the selection
/// cannot outgrow.
///
/// For a factorised job (`vectors` given), the larger of the factorised
/// CASSCF's and the factorised perturbation theory's own reservations at
/// those counts, plus the factors themselves — `8·N·nbf²` bytes a set —
/// which the methods' counts leave to the caller. For a factorised selected
/// CI, the larger of the assembly of its active Hamiltonian from the factors
/// ([`sci::factorized::hamiltonian_workspace_bytes`]) and the selection's
/// worst case beside the `m⁴` Hamiltonian it is given, plus the factors.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if a count overflows, and the methods'
/// own shape refusals.
pub(crate) fn workspace_bytes(
    method: Method,
    resolved: &Controls,
    shape: Option<&Shape>,
    functions: usize,
    frozen_core: usize,
    vectors: Option<Counts>,
) -> Result<u64> {
    let Some(shape) = shape else {
        return Ok(0);
    };
    let (core, active) = (shape.space.core.len(), shape.space.active.len());
    if let Some(counts) = vectors {
        let overflow = || {
            invalid(
                "plan.memory",
                "factorised multireference workspace overflow".into(),
            )
        };
        let held = u64::try_from(
            (counts.mean_field as u128 + counts.correlation.unwrap_or(0) as u128)
                * (functions as u128).pow(2)
                * 8,
        )
        .map_err(|_| overflow())?;
        if method == Method::Sci {
            // The factorised assembly of the active Hamiltonian, which holds
            // nothing quartic but the m⁴ active block, then the selection's
            // own worst case beside the Hamiltonian it is given.
            let assembly = sci::factorized::hamiltonian_workspace_bytes(
                sci::factorized::Dimensions {
                    basis_functions: functions,
                    core,
                    active,
                    vectors: counts.mean_field,
                },
                rayon::current_num_threads(),
            )?;
            let given = u64::try_from(((active as u128).pow(4) + (active as u128).pow(2)) * 8)
                .map_err(|_| overflow())?;
            let selection = sci::workspace_bytes(active, shape.sector, &resolved.sci)?
                .checked_add(given)
                .ok_or_else(overflow)?;
            return assembly
                .max(selection)
                .checked_add(held)
                .ok_or_else(overflow);
        }
        let (optimisation, perturbation) =
            factorised_bytes(method, resolved, shape, functions, frozen_core, counts)?;
        return optimisation
            .max(perturbation)
            .checked_add(held)
            .ok_or_else(overflow);
    }
    if method == Method::Sci {
        let held = ((core + active) as u128).pow(4) + (active as u128).pow(4);
        let hamiltonian = u64::try_from(held * 8).map_err(|_| {
            invalid(
                "plan.memory",
                "selected-CI active Hamiltonian byte count overflow".into(),
            )
        })?;
        // The method's own worst case for the selection: every determinant
        // its ceiling allows, each coupled to every one it can reach.
        return hamiltonian
            .checked_add(sci::workspace_bytes_with(
                active,
                shape.sector,
                &resolved.sci,
                &resolved.sci_options,
            )?)
            .ok_or_else(|| invalid("plan.memory", "selected-CI workspace overflow".into()));
    }
    if let (Method::Casscf, Some(selection)) = (method, resolved.selected.as_ref()) {
        return selected_casscf_bytes(resolved, selection, shape, functions, frozen_core);
    }
    let optimisation = casscf::workspace_bytes_with(
        functions,
        functions,
        core,
        active,
        frozen_core,
        shape.sector,
        resolved
            .states
            .as_ref()
            .map_or(1, casscf::StateAverage::states),
        resolved.casscf.ci,
    )?
    .checked_add(casscf::optimizer_workspace_bytes(
        functions,
        core,
        active,
        frozen_core,
        shape.sector,
        resolved.casscf.optimizer,
        resolved.casscf.ci,
    )?)
    .ok_or_else(|| invalid("plan.memory", "CASSCF workspace overflow".into()))?;
    Ok(optimisation.max(perturbation_bytes(
        method,
        resolved,
        shape,
        functions,
        frozen_core,
    )?))
}

/// The figure of a CASSCF on a selected wavefunction, the route's own: the
/// optimiser's arrays with the active–active rotations, and the selected
/// CI's workspace at its ceilings in place of the sector's determinant
/// matrix ([`casscf::selected_workspace_bytes`]).
fn selected_casscf_bytes(
    resolved: &Controls,
    selection: &casscf::Selection,
    shape: &Shape,
    functions: usize,
    frozen_core: usize,
) -> Result<u64> {
    casscf::selected_workspace_bytes(
        functions,
        functions,
        shape.space.core.len(),
        shape.space.active.len(),
        frozen_core,
        shape.sector,
        resolved.casscf.optimizer,
        selection,
    )
}

/// The cost statement of a factorised selected CI, with the job's counts
/// and the vector count the plan assumes.
fn selected_factorised_cost(name: &str, counts: &str, count: &str) -> String {
    format!(
        "no timing model covers the multireference methods: for factorised {name}, the active \
         Hamiltonian is assembled once from the N vectors (N·nbf²·k + N·k² for the k core and \
         active orbitals, and N·m⁴ for the active integrals), after which the selected CI \
         compares every pair of its D_sel selected determinants to build the sparse \
         Hamiltonian, D_sel²/2 tests, once per selection iteration, and sums a second-order \
         correction over every external determinant they reach, with D_sel known only when the \
         selection closes; {counts}; {count}; and no seconds-per-operation constant has been \
         measured on the reference machine. The Hartree-Fock single-point model does not apply \
         and is not quoted"
    )
}

/// What the configuration solver costs, in the words of a plan. The dense
/// solver's are the ones every plan carried before the direct solver
/// existed; a job that runs the direct one says so.
fn solver_cost(shape: Option<&Shape>, ci: casci::Solver) -> &'static str {
    let direct = shape.is_some_and(|shape| {
        ci.is_direct(shape.space.active.len(), shape.sector)
            .unwrap_or(false)
    });
    if direct {
        "solves the active space by Davidson iteration on string-driven products of the \
         Hamiltonian with vectors (D·k_α·k_β operations a product for the k single \
         excitations of a string, for a product count known only when the residual converges)"
    } else {
        "solves the active space densely (D³)"
    }
}

/// Why a plan carries no time for a multireference job: the scaling, with
/// this job's counts in it where the request fixes them, and the statement
/// that no constant was measured.
pub(crate) fn cost_unknown(
    method: Method,
    shape: Option<&Shape>,
    functions: usize,
    factorised: Option<(Route, Vectors)>,
    ci: casci::Solver,
) -> String {
    let name = method.label();
    let solves = solver_cost(shape, ci);
    let counts = match shape {
        Some(shape) => {
            let active = shape.space.active.len();
            let determinants =
                binomial(active, shape.sector.alpha) * binomial(active, shape.sector.beta);
            format!(
                "here with n = {functions} orbitals, m = {active} active and D = \
                 {determinants} determinants in the sector"
            )
        }
        None => format!(
            "here with n = {functions} orbitals and an active space the converged reference \
             decides (its storage is likewise not in the plan's memory figure)"
        ),
    };
    if let Some((route, vectors)) = factorised {
        let selected = method == Method::Sci;
        let count = match route {
            Route::Cholesky(threshold) => format!(
                "N = {} Cholesky vectors assumed for the memory figure ({} a basis function, a \
                 planning figure and not a bound: the rank at threshold {threshold:e} Eh is \
                 known only when the decomposition has run, and the method admits or refuses \
                 the rank it finds)",
                vectors.planned.mean_field,
                crate::coupled_cluster::PLANNED_CHOLESKY_VECTORS_PER_FUNCTION
            ),
            _ => match vectors.planned.correlation {
                Some(second) => format!(
                    "N = {} fitted vectors at most for the mean field and {second} for the \
                     perturbation theory's labelled integrals (the two auxiliary bases, less \
                     any near-null direction of their metrics)",
                    vectors.planned.mean_field
                ),
                None => format!(
                    "N = {} fitted vectors at most (the auxiliary basis, less any near-null \
                     direction of its metric)",
                    vectors.planned.mean_field
                ),
            },
        };
        if selected {
            return selected_factorised_cost(name, &counts, &count);
        }
        let perturbation = match method {
            Method::Nevpt2 | Method::Caspt2 => {
                "; the perturbation theory then reads each labelled integral as a dot product \
                 over the vectors, O(N(m+v)²(c+m)²) in all, and CASPT2 solves its first-order \
                 equations by conjugate gradients for an iteration count known only when they \
                 converge"
            }
            _ => "",
        };
        return format!(
            "no timing model covers the multireference methods: for factorised {name}, each \
             CASSCF macro-iteration transforms the N vectors (N·nbf²·o + N·nbf·n·o), assembles \
             the two integral classes with two occupied indices (N·n²o² + N·o²·nbf²), \
             {solves} and diagonalises the stored orbital Hessian over its \
             r rotations (r³), for an iteration count known only when the orbitals \
             converge{perturbation}; {counts}; {count}; and no seconds-per-operation constant \
             has been measured on the reference machine. The Hartree-Fock single-point model \
             does not apply and is not quoted"
        );
    }
    let scaling = if method == Method::Sci {
        "a selected CI compares every pair of its D_sel selected determinants to build the \
         sparse Hamiltonian, D_sel²/2 tests, once per selection iteration, and sums a \
         second-order correction over every external determinant they reach, with D_sel \
         known only when the selection closes"
            .to_owned()
    } else {
        let perturbation = match method {
            Method::Nevpt2 => {
                "; NEVPT2 then keeps the (m+v)²(c+m)² integrals with at most two external \
                 labels, O((m+v)²(c+m)²n) to transform, and evaluates each class by determinant \
                 algebra in the active space alone"
            }
            Method::Caspt2 => {
                "; CASPT2 then keeps the same (m+v)²(c+m)² integrals and solves its \
                 first-order equations over the internally contracted functions by conjugate \
                 gradients, for an iteration count known only when they converge (the frame \
                 evaluation instead diagonalises the dense zeroth-order matrix over its M \
                 functions, M³)"
            }
            _ => "",
        };
        format!(
            "each CASSCF macro-iteration transforms all n⁴ integrals (n⁵ operations), \
             {solves} and diagonalises the stored orbital Hessian over \
             its r rotations (r³), for an iteration count known only when the orbitals \
             converge{perturbation}"
        )
    };
    format!(
        "no timing model covers the multireference methods: for {name}, {scaling}; {counts}; \
         and no seconds-per-operation constant has been measured on the reference machine. \
         The Hartree-Fock single-point model does not apply and is not quoted"
    )
}

/// What the capabilities document says a caller can request of the
/// multireference methods, assembled from the constants this module and the
/// methods themselves enforce.
#[allow(
    clippy::too_many_lines,
    reason = "one document, written out member by member from the constants it states"
)]
pub(crate) fn capabilities() -> serde_json::Value {
    let orbitals = casscf::Settings::default();
    let selected = sci::Settings::default();
    // Built apart from the document below, which is at the depth the macro
    // expands to.
    let selected_options = serde_json::json!({
    "members": ["pt2_batch", "pt2_tail", "spin_closure", "extrapolate"],
    "default": "none: a job that names none runs sci::run, with the identity and the bits it always had",
    "pt2_batch": "the perturbative stage in batches of at most that many external determinants, one expansion of the selected space per batch; the energy is the unbatched one to the bit, max_external then does not limit that stage, and the plan's memory counts the batch (sci::workspace_bytes_with)",
    "pt2_tail": {
        "members": ["epsilon_deterministic", "draws", "samples", "seed"],
        "what": "semistochastic second-order energy (Sharma, Holmes, Jeanmairet, Alavi and Umrigar): the sum screened at epsilon_deterministic evaluated deterministically, the remainder down to epsilon2 estimated from seeded samples of the variational wavefunction",
        "never_default": true,
        "seed": "the job's rng_seed unless the block names one; the seed that ran is written into the canonical document",
        "draws_range": [2, sci::MAX_DRAWS],
        "samples_range": [2, sci::MAX_SAMPLES],
        "reported": "multireference.selected_ci.pt2.tail: deterministic part, sampled correction, one standard error, seed, samples, draws; the standard error is a term of the budget",
        "efficiency": "not measured"
    },
    "spin_closure": "the selected space closed under spin flips, so that the state is a spin eigenfunction to the accuracy of the diagonalisation; the partners count towards max_determinants and are reported",
    "extrapolate": {
        "what": "a ladder of selection thresholds: one calculation at each beside the job's own, E_var + E_PT2 fitted linearly in E_PT2 and read at zero (sci::extrapolated)",
        "rungs": [2, sci::MAX_RUNGS],
        "reported": "multireference.selected_ci.extrapolation: the intercept, slope, rungs, residuals and the distance extrapolated; energy.total stays the job's own E_var + E_PT2",
        "weak_on_small_sectors": "on H2O and N2 in STO-3G the intercept was no closer to full CI than the best rung's own corrected energy"
    },
    "refused": "any of them on a factorised route (the factorised entry point takes no options) and on CASSCF, NEVPT2, CASPT2 and MC-PDFT; pt2_tail together with extrapolate; a selected CI computes the energy alone, so none of them meets another property",
    "measured": "the string search builds the selected-space Hamiltonian 2 to 3 times faster than the pairwise one, which is under 10 percent of a whole run at small sizes; no memory is saved by it",
    "heat_bath_casscf": "opt-in on a CASSCF job, not on SCI: method.multireference.selected optimises the orbitals for the variational state of a selected CI (qemicore_corr::casscf::run_selected); see selected_casscf in this document. Validated up to four electrons in four orbitals only"
    });
    let mut document = serde_json::json!({
        "request": "method.method = CASSCF, NEVPT2, CASPT2 or SCI, case-insensitive; task.prop = energy, or one of the numerical derivatives and finite-field properties of derived_properties",
        "methods": METHODS,
        "properties": ["energy", "gradient", "optimize", "saddle", "irc", "frequencies", "dipole", "polarizability"],
        "derived_properties": "CASSCF, NEVPT2 and CASPT2 on the dense route, one state (the lowest, or method.multireference.target of a state average): gradient, optimize, saddle, irc and frequencies are central differences of the method's total energy (the numerical_derivatives block); dipole and polarizability are finite-field derivatives of it (the field_dipole block). No multireference response or relaxed density exists. SCI, an untargeted state average, the factorised routes, the avas and entropy selections, the multi-state treatments, method.multireference.selected and the uno selection compute the energy only",
        "reference": "the job's own Hartree-Fock orbitals: RHF for mol.mult = 1, ROHF otherwise; all-electron, non-relativistic, point nuclei",
        "integrals": "dense exact four-index array (engine.fock unset or \"dense\"), or three-index factors: see factorised",
        "factorised": factorised_capabilities(),
        "active_space": {
            "field": "task.active_space",
            "required": ["CASSCF", "NEVPT2", "CASPT2"],
            "optional": {"SCI": "without it, every orbital above the frozen core"},
            "selections": {"closed_shell": ["window", "natural", "avas", "entropy", "uno", "picked"], "open_shell": ["window"]},
            "picked": {
                "what": "the canonical orbitals the job names in task.active_space.picked_orbitals (1-based numbers in the reference's energy order, the numbering of a mo:<n> cube; any order; need not be adjacent), with every other occupied orbital as core. The reference's columns are moved into the window's pattern and nothing is rotated: the determinant is the reference's",
                "sized_by": "the list: two electrons for each listed orbital that is occupied. electrons and orbitals may be left out and are refused when they disagree",
                "methods": ["CASSCF", "NEVPT2", "CASPT2", "SCI"],
                "which_keeps_the_pick": "SCI computes in the picked orbitals as they are; CASSCF and the perturbation theories on it optimise the orbitals, so a pick is their starting point",
                "properties": ["energy"],
                "refused": "every other method, every property but the energy (a derivative selects again at each displaced geometry, and a pick names orbitals by their place in the energy order), open shells, method.multireference.states, target and selected, factorised routes, the ECP, X2C, periodic and retained-interaction routes, task.fcidump and task.operators, method.frozen_core, a named active-space provider, and every resource or dynamics estimate",
                "validation": "tests/tests/picked_space.rs: a pick that is the window is the window job bit for bit; every orbital picked is full CI; no pick is below full CI; symmetry-equivalent picks of N2's pi and pi* pairs agree; CASSCF from a pick is at or below its CI. No external reference program"
            },
            "uno": {
                "what": "the fractionally occupied natural orbitals of a UHF determinant (Pulay and Hamilton 1988; Keller, Boguslawski, Janowski, Reiher and Pulay 2015): the job's SCF settings with the stability analysis set to follow, both spins from one guess, then qemicore_corr::active::uno",
                "threshold": {"field": "task.active_space.threshold", "default": active::uno::UNO_OCCUPATION, "range": "(0, 1)", "meaning": "distance of a natural occupation from 0 or 2 at or above which an orbital is active"},
                "sized_by": "the run: electrons and orbitals are refused, and the ceilings are applied to the space found",
                "methods": ["CASSCF"],
                "properties": ["energy"],
                "reference_check": "the starting determinant (core and the most occupied half of the active natural orbitals) is not the SCF's; multireference.reference_energy_deviation is its energy in the active-space Hamiltonian against the same determinant contracted from the atomic-orbital integrals, and multireference.uno.determinant_energy is that energy",
                "reported": "multireference.uno: threshold, occupations, the UHF energy, <S^2>, iterations, follows and lowest stability eigenvalue, the determinant energy, the electrons left out, the least active occupation and the CASCI energy in the natural orbitals",
                "no_symmetry_breaking": "NUMERIC error naming the member when the UHF determinant keeps spin symmetry: the rule selects nothing and no window is substituted",
                "refused": "every method but CASSCF (NEVPT2, CASPT2, MC-PDFT, SCI, the ECP routes), every property but the energy, open shells, method.multireference.states, target and selected, factorised routes, engine.eri_kernel, task.fcidump and task.operators, method.frozen_core, a named provider, and every resource or dynamics estimate",
                "not_in_plan": "the UHF and its stability analyses are not in the plan's memory or time figures",
                "validated": "an H4 chain, LiH and water with both bonds stretched, in 6-31G, up to four electrons in four orbitals; the window and natural rules at the size found reach the same CASSCF energy on all three; no external reference"
            },
            "refused_members": ["diagnostic", "construction"]
        },
        "sector": "high spin for mol.mult: N_alpha - N_beta = mult - 1 over the active electrons, every singly occupied reference orbital active; the methods return the lowest state of that sector, whatever its total spin, unless method.multireference.states names a state average",
        "frozen_core": "method.frozen_core: the lowest canonical orbitals, never rotated by CASSCF and never excited from by NEVPT2 or CASPT2; with the window selection only. For SCI without task.active_space it sets the core; with one it is refused",
        "controls": {
            "block": "method.multireference",
            "written_back": "the members the method reads, resolved; a member of another method is refused",
            "casscf": {
                "methods": ["CASSCF", "NEVPT2", "CASPT2"],
                "energy_tolerance_hartree": orbitals.energy_tolerance,
                "gradient_tolerance": orbitals.gradient_tolerance,
                "max_iterations": orbitals.max_iterations,
                "unconverged": "NUMERIC error carrying the iteration history; never a number"
            },
            "state_average": {
                "members": ["method.multireference.states", "method.multireference.weights"],
                "methods": ["CASSCF", "NEVPT2", "CASPT2", "ECP-CASSCF", "ECP-NEVPT2", "ECP-CASPT2"],
                "states": format!("1 to {}: the lowest states of the active sector with the job's multiplicity (mol.mult), not the M_S components of higher multiplicities", casscf::MAX_STATES),
                "weights": "relative, positive, one per state; default equal; written back divided by their sum",
                "target": "with states: the state (0 = lowest) whose energy energy.total reports (its CASSCF energy in the averaged orbitals, or its NEVPT2/CASPT2 total) and a derivative or dipole job differentiates; multireference.reported names it",
                "energy_total": "the weighted average, which the orbitals minimise; multireference.casscf.states lists each state's weight, energy, excitation energy and <S^2>",
                "degenerate_level": "UNSUPPORTED when the last state falls inside a level (eigenvalues within 1e-8 Eh) holding more states of that spin",
                "convergence": "linear, as for one state; an average's coefficient response is larger, so more macro-iterations than the default may be needed (max_iterations)",
                "perturbation": "NEVPT2 and CASPT2 correct each state of the average state-specifically in the averaged orbitals (zeroth-order Hamiltonian and semicanonical orbitals from that state's own density; no state coupled to another); multireference.perturbation.states lists each state's weight, total, excitation energy and baseline; energy.total and multireference.baseline are the weighted averages, warnings carry the state they belong to",
                "multistate": "qd on NEVPT2 (and ECP-NEVPT2): quasi-degenerate strongly contracted NEVPT2, the Van Vleck effective Hamiltonian over the averaged states diagonalised; energy.total the target's QD energy or the weighted average; multireference.perturbation.quasidegenerate; dense route, frame evaluation (at most 32 orbitals). With method.multireference.contraction = pc (all-electron only) the states are coupled through their partially contracted first-order functions and the diagonal is each state's PC-NEVPT2 total",
                "multistate_caspt2": {
                    "member": "method.multireference.multistate",
                    "variants": MULTISTATE_VARIANTS,
                    "exponent": {"member": "method.multireference.multistate_exponent", "read_by": "xdw", "default": caspt2::XDW_EXPONENT, "unit": "Eh^-2", "written_back": true},
                    "meaning": "ms: CAS eigenstates with state-specific Fock operators; xms: the state-averaged Fock operator and the references that diagonalise it in the model space; xdw: those references with Fock operators of dynamically weighted densities. The effective Hamiltonian H_ab = <a|H|b> + <a|H|Psi1_b> is symmetrised as (H + H^T)/2 and diagonalised",
                    "evaluation": "the determinant frame, always (at most 32 orbitals in all and 4096 internally contracted functions); written back as evaluation = frame; the states' own lines are evaluated there too",
                    "energy_total": "the target state's multi-state energy, or the weighted average of the multi-state energies",
                    "reported": "multireference.perturbation.multistate = {method, variant, exponent, cas_energies, rotation, weights, diagonal, effective_hamiltonian, asymmetry, energies, mixing}",
                    "verification": "against an independent dense implementation in this workspace and the invariances of the variants only; no cross-program reference number has been compared. The symmetrisation is this implementation's choice; the asymmetry before it is reported",
                    "refused": ["fewer than two states (method.multireference.states)", "an IPEA shift with xms or xdw (method.multireference.ipea_shift)", "evaluation = factored", "the factorised routes", "task.prop other than energy", "the ECP routes", "two eigenvalues of the state-averaged Fock operator in the model space within 1e-8 Eh (xms, xdw; at run time)", "multistate_exponent without xdw"]
                },
                "refused": ["QD-NEVPT2 with the uc contraction, on the factorised routes, or with pc on the ECP routes"]
            },
            "nevpt2": {
                "contraction": ["sc", "pc", "uc"],
                "default": "sc",
                "why": "the strongly contracted energy has no threshold of its own, is evaluated in every case and is the cheapest; pc discards near-dependent functions below an overlap threshold and uc diagonalises every perturber sector",
                "intermediates": {
                    "member": "method.multireference.intermediates",
                    "choices": ["explicit", "contracted"],
                    "default": "explicit",
                    "written_back": "only when contracted",
                    "meaning": "contracted holds the families of the classes V(-1) and V(+1) as their overlap and Hamiltonian matrices, contracted from the reference's own sector; two of the eight classes, the other six as without it",
                    "rank_threshold": nevpt2::INTERMEDIATE_RANK,
                    "limits": "the active-space ceiling is not lifted; slower than explicit at small active spaces; the working equations are this build's own derivation, held to the explicit evaluation",
                    "refused": ["contraction pc or uc", "evaluation = frame", "multistate = qd", "the factorised routes", "task.prop other than energy", "the ECP routes"]
                }
            },
            "caspt2": {
                "shift": {"kinds": ["real", "imaginary"], "value": "positive Hartree", "default": "none", "meaning": "a shift of the whole coupled zeroth-order operator, the energy corrected back to first order"},
                "ipea_shift": {"member": "method.multireference.ipea_shift", "default": 0.0, "value": "zero or positive Hartree; absent or zero is the unmodified zeroth-order Hamiltonian", "published": 0.25, "named_default": false, "written_back": "only when not zero", "verification": "against an independent dense implementation in this workspace only; the OpenMolcas conventions were read from its source and no cross-program reference number has been compared: an unverified convention"},
                "ipea_offered": true,
                "regularizer": {"member": "method.multireference.regularizer", "kinds": REGULARISERS.map(|(name, _)| name), "value": "positive Hartree", "default": "none", "meaning": "each diagonal denominator D replaced in the equations solved: imaginary_diagonal D + e^2/D, sigma1 D/(1 - exp(-|D|/e)), sigma2 D/(1 - exp(-D^2/e^2)); the energy reported is corrected for the regulariser and the uncorrected one is listed beside it", "with_shift": "refused: a regulariser is not combined with a level shift", "verification": "as ipea_shift: no cross-program reference"},
                "uncorrected": "multireference.perturbation.uncorrected = {correction, total} with a shift or a regulariser: the second-order energy of the modified equations before its correction (per state on a state average)",
                "multi_state": "method.multireference.multistate = ms, xms or xdw on a state average (state_average.multistate_caspt2)",
                "residual_tolerance": caspt2::TOLERANCE,
                "max_iterations": caspt2::MAX_ITERATIONS,
                "unconverged": "NUMERIC error carrying the residual history; never a number",
                "small_denominators": "the factored evaluation finds only the smallest coupled denominator, so at most one is listed; the frame lists every one under the threshold"
            },
            "ci_solver": {
                "member": "method.multireference.ci_solver",
                "methods": ["CASSCF", "NEVPT2", "CASPT2", "ECP-CASSCF", "ECP-NEVPT2", "ECP-CASPT2"],
                "values": ["auto", "dense", "direct"],
                "default": "auto",
                "auto": format!("the dense solver up to {} determinants, the direct one above", casci::MAX_DETERMINANTS),
                "dense": format!("the sector matrix diagonalised completely; at most {} determinants", casci::MAX_DETERMINANTS),
                "direct": "block Davidson on string-driven products of the Hamiltonian with vectors, the densities and <S^2> from the same string tables; bounded by the memory budget",
                "direct_memory_bytes": format!("8*D*(2*{}*roots + 2) + string tables + 24*m^4 + 4096, rounded up to a MiB (casci::direct::workspace_bytes); roots is 1, or states + 1 for a state average", casci::direct::SUBSPACE_PER_ROOT),
                "direct_residual_tolerance": casci::direct::RESIDUAL_TOLERANCE,
                "direct_max_iterations": casci::direct::MAX_ITERATIONS,
                "direct_unconverged": "NUMERIC error carrying the residual norms; never a number",
                "identity": "written into the canonical document only when it names dense or direct; auto and the member left out are one job",
                "perturbation": format!("NEVPT2 and CASPT2 read the member for their CASSCF only; their perturbers are explicit vectors over active sectors, so their reference sector is held to {} determinants whatever the member says", casci::MAX_DETERMINANTS)
            },
            "optimizer": {
                "member": "method.multireference.optimizer",
                "methods": ["CASSCF", "NEVPT2", "CASPT2", "MC-PDFT", "ECP-CASSCF", "ECP-NEVPT2", "ECP-CASPT2"],
                "values": ["default", "quasi-newton", "second-order"],
                "default": "default",
                "default_meaning": "the trust-region Newton step on the orbital Hessian at fixed densities; linear convergence at the rate the left-out orbital-configuration coupling sets (measured tail contraction per macro-iteration: 0.35 closed-shell, 0.77 to 0.84 for an open shell or a state average)",
                "quasi-newton": "the fixed-density Hessian plus a symmetric rank-one secant estimate of the coupling from the exact gradients of the last 8 interior steps on a convex model; one extra Hessian-vector product per accepted step; a step that raises the energy discards the estimate and is retaken on the default model; the convergence test is the default's",
                "second-order": "the fixed-density Hessian plus the orbital-configuration coupling applied to vectors: one first-order response equation per state per product, by conjugate gradients on products of the active Hamiltonian with vectors (both configuration solvers); the Hessian is applied, never stored; the curvature tested and reported is the relaxed energy's, and for a state average it replaces the finite-difference relaxed check",
                "agreement": "the three converge to the same stationary point of the same energy, to the convergence tolerances; the iteration count and the last digits differ",
                "second_order_response_tolerance": "1e-11 of each right-hand side; NUMERIC error if a response equation is singular or does not converge, never a step on an unsolved product",
                "memory_bytes": "beside the default iteration's: casscf::optimizer_workspace_bytes (quasi-newton: 27 vectors over the rotations and one Hessian-vector product's scratch; second-order: 11 vectors over the determinants, 6(m^4 + m^2) + 3 o^4 + n^2 doubles and one direct product's workspace)",
                "identity": "written into the canonical document only when it names quasi-newton or second-order; default and the member left out are one job"
            },
            "evaluation": {
                "member": "method.multireference.evaluation",
                "methods": ["NEVPT2", "CASPT2"],
                "values": EVALUATIONS.map(|(name, _)| name),
                "default": "factored",
                "identity": "written into the canonical document only when given; the two evaluate one theory and agree to roundoff (NEVPT2) or to the convergence of the first-order equations (CASPT2)",
                "reported": "multireference.perturbation.evaluation on every CASPT2 result, with its solver record for the factored evaluation; on a NEVPT2 result when the job named one"
            },
            "sci": {
                "epsilon1_hartree": selected.epsilon_variational,
                "epsilon2_hartree": selected.epsilon_perturbative,
                "criterion": ["heat-bath", "perturbative"],
                "default_criterion": criterion_name(selected.criterion),
                "max_determinants": selected.max_determinants,
                "max_determinants_ceiling": sci::MAX_SELECTED,
                "max_external": selected.max_external,
                "max_iterations": selected.max_iterations,
                "truncation": "never: a ceiling reached is a refusal"
            }
        },
        "ceilings": {
            "casscf_orbitals": casscf::MAX_ORBITALS,
            "casscf_rotations": casscf::MAX_ROTATIONS,
            "active_determinants": casci::MAX_DETERMINANTS,
            "active_determinants_applies_to": "the dense configuration solver, and NEVPT2 and CASPT2 on either solver; CASSCF above it runs the direct solver, admitted against the memory budget",
            "active_determinants_direct": casci::direct::MAX_DETERMINANTS,
            "perturbation_orbitals_total": casscf::MAX_ORBITALS,
            "perturbation": "NEVPT2 and CASPT2 in the factored evaluation, which runs unless a job asks otherwise: no orbital ceiling of their own below CASSCF's. The core and external labels are carried by the integrals and the storage (nevpt2::workspace_bytes, caspt2::workspace_bytes) is admitted against the memory budget",
            "frame_only": {
                "applies_to": "method.multireference.evaluation = \"frame\", the reference implementation over determinants of every orbital",
                "orbitals_total": mrpt::FRAME_ORBITALS,
                "support": mrpt::MAX_SUPPORT,
                "caspt2_functions": caspt2::MAX_FUNCTIONS
            },
            "sci_orbitals": sci::MAX_ORBITALS,
            "refused": "before the SCF where the request fixes the shape; by the method otherwise"
        },
        "result": {
            "block": "multireference",
            "energy.total": "the method requested; for SCI, E_var + E_PT2 (multireference.reported says which)",
            "energy.correlation": "energy.total less energy.scf, the job's own Hartree-Fock energy",
            "second_order_block": "absent: `correlation` holds MP2 quantities only",
            "listed_determinants": LISTED_DETERMINANTS
        },
        "warnings": {
            INTRUDER_WARNING: {"threshold_hartree": mrpt::SMALL_DENOMINATOR, "refuses": false},
            SMALL_DENOMINATOR_WARNING: {"threshold_hartree": mrpt::SMALL_DENOMINATOR, "refuses": false},
            STATES_BELOW_WARNING: {"refuses": false},
            SPIN_WARNING: {"tolerance": SPIN_TOLERANCE, "refuses": false},
            SYMMETRISED_WARNING: {
                "tolerance": integral_symmetry::TOLERANCE,
                "refuses": false,
                "record": "multireference.integral_symmetry, written only when an array was replaced by the mean of its permutation images",
                "when": "the transformation's rounding breaks the permutational symmetry by more than the solver's tolerance and within the transformation's derived rounding bound; an asymmetry beyond that bound is refused by the solver, by name"
            },
            "natural_occupations": "reported, not judged: no rule for a space that is too small or too large is applied"
        },
        "reference_energy_tolerance_hartree": crate::coupled_cluster::REFERENCE_ENERGY_TOLERANCE,
        "error_budget": {
            "basis": "heuristic",
            "calibrated": false,
            "casscf": "orbital-convergence term; correlation outside the active space is an omitted entry, so the budget has no total",
            "perturbation_method_fraction_of_correction": mrpt::METHOD_ERROR_FRACTION,
            "sci": "the magnitude of E_PT2",
            "basis_set_term": false
        },
        "fcidump": {
            "request": "task.fcidump = true; `run --fcidump <file>` sets it and names the file",
            "contents": "the active-space Hamiltonian the job used: CASSCF orbitals for CASSCF, NEVPT2 and CASPT2; the reference's orbitals for SCI and for a resource estimate",
            "header": "NORB = active orbitals, NELEC = active electrons, MS2 = N_alpha - N_beta, ISYM = 1, no ORBSYM",
            "core_energy": "folded core's electronic energy plus nuclear repulsion",
            "also": "dense closed-shell task.prop = resource with task.active_space",
            "identity": "part of the run id, as task.molden is; an export job bypasses the result store"
        },
        "orbitals": {
            "request": "task.molden = true (`run --molden <file>`), task.cubes = [\"density\", \"spin-density\", \"esp\", \"mo:<n>\"] (`run --cube-dir <dir>`)",
            "contents": "the job's own orbitals in one set: core orbitals as optimised (occupation 2), the natural orbitals of the active space by descending occupation with their occupation numbers, external orbitals (occupation 0); mo:<n> is the n-th of that list",
            "energies": "expectation values of h + J[D] - K[D]/2 for the job's one-particle density D; the Hartree-Fock orbital energies when the electrons fill the space, not eigenvalues otherwise",
            "density": "the density of those orbitals and occupations; spin-density the alpha-minus-beta density of the active wavefunction; esp of that density",
            "state_average": "the natural orbitals and occupations of the weighted average density",
            "perturbation_theory": "NEVPT2 and CASPT2 export the CASSCF's orbitals; they are not relaxed",
            "result": "orbitals.reference = \"natural\"; homo is the last orbital holding one electron or more",
            "offered_on": ["CASSCF", "NEVPT2", "CASPT2"],
            "refused_on": ["SCI", "MC-PDFT", "method.multireference.selected", "task.prop other than energy", "engine.fock = df", "engine.cholesky_threshold", "the cube names homo, lumo, alpha-* and beta-*"],
            "identity": "part of the run id; an export job bypasses the result store"
        },
        "operators": {
            "request": "task.operators = {families, origin, units}; `run --operators <file>` names the file and, when the document has no block, asks for the default families",
            "families": OPERATOR_FAMILIES,
            "default_families": default_operator_families(),
            "units": ["atomic", "debye"],
            "origin": "a point in bohr, or absent for the centre of nuclear charge",
            "schema": qemicore_props::operators::SCHEMA,
            "contents": "each property as one observable over the active orbitals of the FCIDUMP of the same job, the frozen core and the nuclear term in its constant; the orbital hash and the hash of that FCIDUMP text",
            "requires": "task.fcidump on the same job: the file is paired with its Hamiltonian by hash",
            "offered_on": "the jobs that write an FCIDUMP",
            "refused_on": ["a periodic job", "a retained-interaction job", "an ECP job", "an X2C job", "an environment job (solvent or point charges)", "an unrestricted (UHF or UKS) reference"],
            "read_by": "qemicore estimate --properties",
            "max_active_orbitals": qemicore_props::operators::MAX_ACTIVE_ORBITALS,
            "max_operators": qemicore_props::operators::MAX_OPERATORS,
            "identity": "part of the run id, as task.fcidump is; an export job bypasses the result store"
        },
        "plan": {
            "memory": "the methods' own reservations beside the dense integrals; for SCI the active Hamiltonian plus sci::workspace_bytes, a worst-case bound for a selection that reaches max_determinants with every connected pair coupled, and on a factorised route the larger of sci::factorized::hamiltonian_workspace_bytes and that, beside the factors; an AVAS or entropy space is not priced",
            "sci_memory_is": "worst_case_bound",
            "cost": "explicit unknown with the scaling stated, no measured constant"
        },
        "accuracy_contract": "never selected by task.target; task.target and task.budget are refused",
        "unsupported": [
            "task.prop other than energy, the numerical derivatives (gradient, optimize, saddle, irc, frequencies) and the finite-field dipole and polarizability of CASSCF, NEVPT2 and CASPT2", "task.target, task.budget",
            "engine.fock = direct without engine.cholesky_threshold",
            "engine.fock = df together with engine.cholesky_threshold",
            "engine.auxiliary_correlation without engine.fock = df, or with CASSCF or SCI",
            "a correlation-fitting set as engine.auxiliary",
            "a factorised route with method.multireference.evaluation = frame, or with the \
             natural or entropy selection",
            "method.fno_threshold", "basis-set ladder",
            "method.functional or method.xc",
            "method.ecp (the ECP routes run ECP-CASCI, ECP-CASSCF, ECP-NEVPT2 and ECP-CASPT2: \
             ecp.def2.multireference)",
            "method.nuclei", "cell",
            "method.solvent, dielectric, cavity", "embedding", "engine.interaction",
            "task.counterpoise", "task.split_calibration",
            "density analyses (task.charges, localize, irreps, bond_orders, multipoles, resp, \
             bader, hirshfeld_i)",
            "task.molden and task.cubes on SCI, on a selected wavefunction, on a factorised \
             route and with task.prop other than energy",
            "task.encoding, spectral, sparsity, dynamics",
            "open shell with a natural, avas or entropy selection",
            "excited states of a single-state job, analytic gradients"
        ],
        "external_runtime_required": false,
        "certified_error_bound": false
    });
    document["selected_ci_options"] = selected_options;
    let selection = casscf::Selection::default();
    document["selected_casscf"] = serde_json::json!({
        "member": SELECTED,
        "members": ["epsilon1", "epsilon2", "criterion", "max_determinants", "max_external", "max_selections", "spin_closure", "perturbative"],
        "library": "qemicore_corr::casscf::run_selected",
        "what": "CASSCF with the orbitals optimised for the variational state of a selected configuration interaction in the active space (heat-bath CASSCF) instead of the complete active space's: select at the current orbitals, converge the orbitals on the frozen determinant list, select again, until the selection adds nothing. Rotations between active orbitals are optimised while the list is not the whole sector",
        "defaults": {
            "epsilon1": selection.sci.epsilon_variational,
            "epsilon2": selection.sci.epsilon_perturbative,
            "criterion": criterion_name(selection.sci.criterion),
            "max_determinants": selection.sci.max_determinants,
            "max_external": selection.sci.max_external,
            "max_selections": selection.max_selections,
            "spin_closure": selection.options.spin_closure,
            "perturbative": selection.perturbative
        },
        "energy": "energy.total is E_var, the variational energy of the selected space with the nuclear repulsion: the quantity minimised and the one the budget is of. E_PT2 and E_var + E_PT2 on the converged orbitals are in multireference.casscf.selected.pt2, a post-correction the orbitals are not stationary for. An SCI job, by contrast, reports E_var + E_PT2",
        "reported": "multireference.casscf.selected: the final space against the sector, each determinant space the orbitals were optimised on (determinants, added, rotations, energies at selection and at convergence, macro-iterations), reselections, active-active rotations, the residual norm, the second-order block; multireference.reported names the total",
        "validated": "active spaces up to four electrons in four orbitals only, against this build's own complete-active-space CASSCF and selected CI; no external reference. Behaviour at the sizes the method is for is untested",
        "limits": "the determinant spaces are nested, so the final space may hold determinants a fresh selection at the final orbitals would not; no multi-start and no relaxed-curvature check on this route; dense integrals only; one state",
        "plan": "the memory figure is casscf::selected_workspace_bytes at the selection's ceilings",
        "written_back": "the whole block with every member that ran, only on a job that names it",
        "refused": "method.multireference.states, optimizer = second-order, pt2_tail (an SCI member); NEVPT2, CASPT2, MC-PDFT and SCI with the block; engine.fock = df and engine.cholesky_threshold; ECP and X2C routes; open shells; a selection rule other than the window; every task.prop but energy; task.fcidump and task.operators"
    });
    document
}

/// What the capabilities document says of the factorised routes.
fn factorised_capabilities() -> serde_json::Value {
    serde_json::json!({
        "methods": ["CASSCF", "NEVPT2", "CASPT2", "SCI"],
        "state_average": "method.multireference.states and weights on CASSCF, NEVPT2 and CASPT2 as on the dense route: the factorised CASSCF averages the same states with the same relaxed-Hessian check, and the perturbation theories correct each state from the factors",
        "not_offered_for": ["method.multireference.evaluation = \"frame\"", "task.active_space.selection = natural or entropy"],
        "selections": ["window", "avas"],
        "routes": {
            "density_fitting": {
                "request": "engine.fock = \"df\"",
                "scf": "density-fitted over engine.auxiliary",
                "mean_field_set": "engine.auxiliary: a Coulomb-and-exchange fitting set; absent, the default one. The SCF, the core's mean field, the active Hamiltonian and the orbital optimisation are fitted over it",
                "mean_field_sets": crate::settings::JK_FITTING_SETS,
                "correlation_set": "engine.auxiliary_correlation, for NEVPT2 and CASPT2: the set the labelled integrals of the perturbation theory are read from. Absent, the mean-field set serves both, which the methods measured to be as accurate; it is not defaulted to a matched RI set, so a basis with none vendored still runs. Refused for CASSCF and SCI, which read none",
                "correlation_sets": crate::settings::RI_FITTING_SETS,
                "correlation_set_as_mean_field": {
                    "refused": true,
                    "rule": "by name: the vendored basis metadata records no role, so an engine.auxiliary that is one of correlation_sets is refused",
                    "why": "the methods measured a millihartree error in the mean field from a correlation-fitting set, above the heuristic the budget carries, and cannot detect it"
                },
                "vectors": "the auxiliary functions the fits keep: known before the SCF"
            },
            "cholesky": {
                "request": "engine.cholesky_threshold, with engine.fock unset, \"dense\" or \"direct\"",
                "scf": "exact: the dense array, or the integral-direct build with engine.fock = \"direct\", which holds no nbf^4 array at any point",
                "factors": "pivoted Cholesky vectors at the threshold, one set for everything, decomposed from the array when the SCF kept one and integral-directly otherwise",
                "max_threshold_hartree": cc_factorized::MAX_CHOLESKY_THRESHOLD,
                "vectors": "the rank the decomposition reaches: known only when it has run",
                "planned_vectors_per_function": crate::coupled_cluster::PLANNED_CHOLESKY_VECTORS_PER_FUNCTION,
                "planned_vectors_are": "a planning figure for the memory estimate, not a bound"
            }
        },
        "hamiltonian": FACTORISED_HAMILTONIAN,
        "reference_check": {
            "density_fitting_tolerance_hartree": crate::coupled_cluster::REFERENCE_ENERGY_TOLERANCE,
            "cholesky": "that tolerance plus the largest remaining diagonal for each occupied (core and active) orbital: the SCF ran on the exact integrals, so the two energies differ by the factorisation error itself",
            "cholesky_error_per_occupied": cc_factorized::CHOLESKY_ERROR_PER_OCCUPIED,
            "reported": "multireference.reference_energy_deviation beside multireference.factorization.reference_energy_tolerance"
        },
        "ceiling": {
            "max_workspace_bytes": casscf_factorized::MAX_WORKSPACE_BYTES,
            "active_determinants": casci::MAX_DETERMINANTS,
            "active_determinants_applies_to": "the dense configuration solver, and NEVPT2 and CASPT2; a factorised CASSCF above it runs the direct solver, whose storage is part of the workspace held to max_workspace_bytes",
            "rule": "the factorised CASSCF's own workspace_bytes, which depends on the occupied orbitals and the vector count and charges the Hessian-vector products' workspace; the orbital Hessian is applied to vectors and not stored, so neither the dense ceiling on orbitals nor the stored Hessian's rotation ceiling applies",
            "stored_hessian_rotations_not_applied": casscf::MAX_ROTATIONS,
            "dense_orbitals_not_applied": casscf::MAX_ORBITALS,
            "refused": "before the SCF from the counts for a fit, and for what no rank could fit for a decomposition; by the method at the rank found otherwise"
        },
        "result": {
            "block": "multireference.factorization",
            "error_estimate": "a heuristic, labelled so, and one term of the error budget for each set of factors: the per-atom figure RI-MP2 budgets for a fit; for Cholesky the largest remaining diagonal per occupied orbital",
            "integral_symmetry": "absent: the factors are symmetric by construction, so no array is symmetrised"
        },
        "selected_ci": {
            "hamiltonian": FACTORISED_SCI_HAMILTONIAN,
            "orbitals": "the reference's own, as on the dense route; no orbital is optimised",
            "max_active_orbitals": sci::MAX_ORBITALS,
            "ceiling": "the determinant word's active-orbital ceiling, refused before the SCF; no workspace ceiling of its own: the assembly (sci::factorized::hamiltonian_workspace_bytes) and the selection (sci::workspace_bytes) are admitted against the memory budget",
            "fitting_set": "the mean-field set only. The method cannot tell a correlation-fitting set from a Coulomb-and-exchange one, so the job refuses one named as engine.auxiliary, by name, and refuses engine.auxiliary_correlation",
            "reference_check": "the reference determinant's energy in the factorised Hamiltonian against the SCF's, to reference_check's tolerance counted over the occupied orbitals",
            "budget": "the selection's own term and the factors' heuristic term"
        },
        "exports": "task.fcidump and task.operators write the active Hamiltonian of the factorised CASSCF, or the factorised active Hamiltonian of a selected CI in the reference's orbitals",
        "certified_error_bound": false
    })
}

/// The converged reference a multireference calculation starts from.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Orbitals<'a> {
    /// A closed-shell restricted reference.
    Closed(&'a RhfResult),
    /// A restricted open-shell reference.
    Open(&'a RohfResult),
}

impl Orbitals<'_> {
    fn coefficients(&self) -> &Matrix<f64> {
        match self {
            Self::Closed(reference) => &reference.coefficients,
            Self::Open(reference) => &reference.coefficients,
        }
    }

    fn occupation(&self) -> Occupation {
        match self {
            Self::Closed(reference) => Occupation {
                alpha: reference.n_occupied,
                beta: reference.n_occupied,
            },
            Self::Open(reference) => reference.occupation,
        }
    }

    fn energy_electronic(&self) -> f64 {
        match self {
            Self::Closed(reference) => reference.energy_electronic,
            Self::Open(reference) => reference.energy_electronic,
        }
    }

    fn energy_nuclear(&self) -> f64 {
        match self {
            Self::Closed(reference) => reference.energy_nuclear,
            Self::Open(reference) => reference.energy_nuclear,
        }
    }
}

/// What a job's multireference stage produced, in the shapes the result
/// assembly reads.
pub(crate) struct Outcome {
    /// Total energy of the method requested, nuclear repulsion included.
    pub(crate) total: f64,
    /// The breakdown the result carries.
    pub(crate) info: MultireferenceInfo,
    /// The method's own error terms and omissions, unchanged.
    pub(crate) budget: Budget,
    /// The active-space Hamiltonian as an FCIDUMP, when the job asked for it.
    pub(crate) fcidump: Option<String>,
    /// The property operators over the same orbitals, as the document
    /// `qemicore.active-operators/1`, when the job asked for them.
    pub(crate) operators: Option<String>,
    /// The job's own orbitals for a molden file or a cube, when it asked for
    /// either ([`orbitals`]).
    pub(crate) orbitals: Option<orbitals::Exported>,
    /// The orbitals the dump was written in, kept until the operators are.
    frame: Option<Frame>,
}

/// The orbitals an active-space Hamiltonian is written in: what a property
/// operator over the same space has to be transformed with.
pub(crate) struct Frame {
    /// Every orbital, as columns.
    pub(crate) coefficients: Matrix<f64>,
    /// The core and active columns.
    pub(crate) space: ActiveSpace,
    /// Active electrons by spin.
    pub(crate) sector: Sector,
}

/// The property operators `request` names over the active space of `frame`,
/// as the document `qemicore.active-operators/1`, carrying the hash of
/// `dump`: the FCIDUMP text the same job wrote from the same orbitals.
///
/// # Errors
/// Everything [`qemicore_props::operators::run`] refuses — orbitals that are
/// not orthonormal to its tolerance, a partition that disagrees with the
/// molecule's electron count, its ceilings — and the failures of the writer.
pub(crate) fn operators(
    ctx: &Ctx,
    engine: MdEngine,
    mol: &Molecule,
    basis: &BasisSet,
    frame: &Frame,
    request: &qemicore_props::operators::Request,
    dump: &str,
) -> Result<String> {
    let set = qemicore_props::operators::run(
        ctx,
        &engine,
        mol,
        basis,
        &qemicore_props::operators::Orbitals {
            coefficients: &frame.coefficients,
            core: &frame.space.core,
            active: &frame.space.active,
            sector: qemicore_props::operators::Sector {
                alpha: frame.sector.alpha,
                beta: frame.sector.beta,
            },
        },
        request,
    )?;
    set.with_fcidump(dump)?.to_json()
}

/// An active-space Hamiltonian as FCIDUMP text.
///
/// `NORB` is the active orbital count, `NELEC` and `MS2` are the sector's
/// `N_α + N_β` and `N_α − N_β`, and the core-energy record is the folded
/// core's electronic energy plus `nuclear`, so the lowest eigenvalue of the
/// dump in that sector is a total energy. No orbital symmetries are written
/// and the state symmetry is 1: this engine labels neither.
///
/// # Errors
/// Memory admission for the copy and the text, and everything
/// [`qemicore_interop::fcidump::write`] refuses — an array that is not
/// symmetric to its tolerance among them.
pub(crate) fn fcidump(
    ctx: &Ctx,
    one_body: &Matrix<f64>,
    two_body: &[f64],
    core_energy: f64,
    nuclear: f64,
    sector: Sector,
) -> Result<String> {
    // The copy of the two-electron array, and a text that is no larger: one
    // 45-byte record for each class of eight equal entries.
    let bytes = u64::try_from(two_body.len())
        .ok()
        .and_then(|len| len.checked_mul(16))
        .ok_or_else(|| invalid("task.fcidump", "FCIDUMP byte count overflow".into()))?;
    ctx.memory().check(bytes)?;
    let ms2 = i32::try_from(sector.alpha)
        .ok()
        .zip(i32::try_from(sector.beta).ok())
        .map(|(alpha, beta)| alpha - beta)
        .ok_or_else(|| invalid("task.fcidump", "sector too large for MS2".into()))?;
    qemicore_interop::fcidump::write(&qemicore_interop::fcidump::Fcidump {
        orbitals: one_body.rows(),
        electrons: sector.alpha + sector.beta,
        ms2,
        orbital_symmetry: Vec::new(),
        state_symmetry: 1,
        one_body: one_body.clone(),
        two_body: two_body.to_vec(),
        core_energy: core_energy + nuclear,
        orbital_energies: None,
        other_keys: Vec::new(),
    })
}

/// Electronic energy of the determinant with the lowest `sector.alpha` and
/// `sector.beta` active orbitals filled, the core's energy included: the
/// reference determinant, when the active orbitals list the occupied ones
/// first.
fn determinant_energy(h: &ActiveHamiltonian, sector: Sector) -> f64 {
    let m = h.one_body.rows();
    let at = |p: usize, q: usize, r: usize, s: usize| h.two_body[((p * m + q) * m + r) * m + s];
    let spins = [sector.alpha, sector.beta];
    let mut energy = h.core_energy;
    for occupied in spins {
        for p in 0..occupied {
            energy += h.one_body.get(p, p);
        }
    }
    for first in spins {
        for second in spins {
            for p in 0..first {
                for q in 0..second {
                    energy += 0.5 * at(p, p, q, q);
                }
            }
        }
        for p in 0..first {
            for q in 0..first {
                energy -= 0.5 * at(p, q, q, p);
            }
        }
    }
    energy
}

/// A determinant as one character per active orbital.
fn occupation_string(determinant: u64, orbitals: usize) -> String {
    (0..orbitals)
        .map(|t| {
            match (
                determinant >> (2 * t) & 1 == 1,
                determinant >> (2 * t + 1) & 1 == 1,
            ) {
                (true, true) => '2',
                (true, false) => 'a',
                (false, true) => 'b',
                (false, false) => '0',
            }
        })
        .collect()
}

fn class_energies(classes: &[f64; 8]) -> Vec<ClassEnergy> {
    mrpt::Class::ALL
        .iter()
        .zip(classes)
        .map(|(class, energy)| ClassEnergy {
            class: class.label().to_owned(),
            energy: *energy,
        })
        .collect()
}

fn casscf_info(result: &CasscfResult) -> CasscfInfo {
    let orbitals = result.space.active.len();
    CasscfInfo {
        energy_total: result.energy_total,
        energy_core: result.energy_core,
        energy_active: result.energy_active,
        energy_nuclear: result.energy_nuclear,
        iterations: result.iterations,
        gradient_norm: result.gradient_norm,
        lowest_curvature: result.lowest_curvature,
        rotations: result.rotations,
        natural_occupations: result.natural_occupations.clone(),
        spin_squared: result.spin_squared,
        leading_determinants: listed(&result.leading_determinants, orbitals),
        states: states_info(result.state_average.as_deref(), orbitals),
        relaxed_curvature: result.relaxed.map(|check| check.lowest_curvature),
        saddle_escapes: result.relaxed.map(|check| check.escapes),
        selected: None,
        start_retained: Vec::new(),
    }
}

/// The states of an average as the result lists them; empty for one state.
fn states_info(states: Option<&[casscf::AveragedState]>, orbitals: usize) -> Vec<CasscfState> {
    states.map_or(Vec::new(), |states| {
        let lowest = states.first().map_or(0.0, |state| state.energy_total);
        states
            .iter()
            .map(|state| CasscfState {
                weight: state.weight,
                energy_total: state.energy_total,
                excitation_energy: state.energy_total - lowest,
                spin_squared: state.spin_squared,
                leading_determinants: listed(&state.leading_determinants, orbitals),
            })
            .collect()
    })
}

/// The first [`LISTED_DETERMINANTS`] of `leading`, as the result writes them.
fn listed(leading: &[casscf::LeadingDeterminant], orbitals: usize) -> Vec<LeadingDeterminant> {
    leading
        .iter()
        .take(LISTED_DETERMINANTS)
        .map(|leading| LeadingDeterminant {
            occupation: occupation_string(leading.determinant, orbitals),
            coefficient: leading.coefficient,
        })
        .collect()
}

/// The baseline table: each entry of [`mrpt::Baseline`] with the detail of
/// the theory behind it, in the order [`mrpt::run`] fixes.
fn baseline_entries(baseline: &mrpt::Baseline) -> Result<Vec<BaselineEntry>> {
    let mut details: Vec<(Vec<ClassEnergy>, Option<f64>, Option<f64>)> =
        vec![(Vec::new(), None, None)];
    if let Some(result) = baseline.nevpt2.as_ref() {
        let variants = [
            Some(&result.strongly_contracted),
            result.partially_contracted.as_ref(),
            result.uncontracted.as_ref(),
        ];
        for variant in variants.into_iter().flatten() {
            details.push((
                class_energies(&variant.classes),
                variant.smallest_denominator,
                Some(variant.reference_weight),
            ));
        }
    }
    if let Some(result) = baseline.caspt2.as_ref() {
        details.push((
            class_energies(&result.classes),
            result.smallest_denominator,
            Some(result.reference_weight),
        ));
    }
    if details.len() != baseline.entries.len() {
        return Err(QError::Internal {
            location: "multireference::baseline".into(),
            message: format!(
                "the baseline lists {} methods and carries the detail of {}",
                baseline.entries.len(),
                details.len()
            ),
        });
    }
    Ok(baseline
        .entries
        .iter()
        .zip(details)
        .map(
            |(entry, (classes, smallest_denominator, reference_weight))| BaselineEntry {
                method: entry.method.clone(),
                total: entry.energy_total,
                correction: entry.correction,
                classes,
                smallest_denominator,
                reference_weight,
            },
        )
        .collect())
}

fn warn(warnings: &mut Vec<Warning>, code: &str, message: String) {
    warnings.push(Warning {
        code: code.into(),
        severity: Severity::Warning,
        stage: "corr".into(),
        message,
    });
}

/// Say when the optimised active space no longer holds an orbital the job
/// started from ([`orbitals::retained`]).
///
/// The orbitals are named by their place in the starting active space, the
/// order of `start_retained`: a pick is moved into one block before the
/// optimisation, so a column number would not be the number the caller gave.
fn warn_moved(warnings: &mut Vec<Warning>, retained: &[f64]) {
    let lost: Vec<String> = retained
        .iter()
        .enumerate()
        .filter(|(_, fraction)| **fraction < orbitals::MOVED)
        .map(|(place, fraction)| format!("{} ({:.0}%)", place + 1, 100.0 * fraction))
        .collect();
    if lost.is_empty() {
        return;
    }
    warn(
        warnings,
        MOVED_WARNING,
        format!(
            "the optimised active space no longer holds starting active orbital{} {} of {} \
             (counted in the order of the starting active space; the fraction still inside \
             is given). The orbital optimisation converged to another space and the energy \
             is that space's; multireference.casscf.start_retained lists every starting \
             orbital, and task.molden or task.cubes show the orbitals it ended in",
            if lost.len() == 1 { "" } else { "s" },
            lost.join(", "),
            retained.len(),
        ),
    );
}

fn warn_spin(warnings: &mut Vec<Warning>, name: &str, found: f64, expected: f64, mult: u32) {
    let difference = (found - expected).abs();
    if difference.is_nan() || difference > SPIN_TOLERANCE {
        warn(
            warnings,
            SPIN_WARNING,
            format!(
                "the {name} state has <S^2> = {found:.4} against {expected:.4} for \
                 multiplicity {mult} (a difference above {SPIN_TOLERANCE}): the lowest state \
                 of the sector is not the multiplicity requested, and the energy reported is \
                 that state's. The sector fixes the spin projection only; request the \
                 multiplicity the state has, or a space in which the one wanted lies lowest"
            ),
        );
    }
}

/// A selected CI that met states below the one it returned says so.
fn warn_states_below(warnings: &mut Vec<Warning>, states_below: &[f64]) {
    if states_below.is_empty() {
        return;
    }
    warn(
        warnings,
        STATES_BELOW_WARNING,
        format!(
            "the selected CI met {} state{} below the one it returned, the lowest at {:.10} \
             Eh: the reference determinant does not overlap them, so they are of another spin \
             or spatial symmetry, and the energy reported is the lowest state the reference \
             does overlap, not the lowest of the sector",
            states_below.len(),
            if states_below.len() == 1 { "" } else { "s" },
            states_below
                .iter()
                .fold(f64::INFINITY, |least, &value| least.min(value))
        ),
    );
}

fn symmetry_info(record: &IntegralSymmetry) -> HamiltonianSymmetryInfo {
    let array = |array: &integral_symmetry::Symmetry| ArraySymmetryInfo {
        defect: array.defect,
        symmetrised: array.symmetrised,
        bound_fraction: array.bound_fraction,
    };
    HamiltonianSymmetryInfo {
        one_body: array(&record.one_body),
        two_body: array(&record.two_body),
    }
}

/// The record a result carries of the roundoff removed from its integrals'
/// permutational symmetry, and the warning that says so: `None`, and no
/// warning, unless an array was replaced by the mean of its images — so a job
/// in which none was reports what it always did.
fn symmetrisation(
    start: &IntegralSymmetry,
    optimised: Option<&CasscfResult>,
    warnings: &mut Vec<Warning>,
) -> Option<IntegralSymmetryInfo> {
    symmetrisation_of(
        start,
        optimised.map(|result| {
            (
                &result.integral_symmetry,
                result.solver_integrals_symmetrised,
            )
        }),
        warnings,
    )
}

/// [`symmetrisation`] from the two records of an optimisation themselves:
/// the all-orbital integrals' and whether the solver was given symmetrised
/// ones.
fn symmetrisation_of(
    start: &IntegralSymmetry,
    optimised: Option<(&IntegralSymmetry, bool)>,
    warnings: &mut Vec<Warning>,
) -> Option<IntegralSymmetryInfo> {
    let casscf = optimised.map(|(record, _)| record);
    let solver = optimised.is_some_and(|(_, solver)| solver);
    if !(start.symmetrised() || casscf.is_some_and(IntegralSymmetry::symmetrised) || solver) {
        return None;
    }
    let largest = [Some(start), casscf]
        .into_iter()
        .flatten()
        .flat_map(|record| [record.one_body, record.two_body])
        .filter(|array| array.symmetrised)
        .fold(0.0_f64, |largest, array| largest.max(array.defect));
    warn(
        warnings,
        SYMMETRISED_WARNING,
        format!(
            "the integral transformation's rounding left permutation images of an integral \
             unequal by up to {largest:.2e} of the largest element, above the {:e} the \
             configuration solver accepts, and every difference was within the derived rounding \
             bound of the transformation: the array was replaced by the mean of its images \
             before it was solved in. This is what a basis with diffuse functions and large \
             orbital coefficients does; the energy is that of the symmetrised integrals, \
             within that bound of the unsymmetrised ones, and the result's \
             multireference.integral_symmetry block records each array",
            integral_symmetry::TOLERANCE
        ),
    );
    Some(IntegralSymmetryInfo {
        tolerance: integral_symmetry::TOLERANCE,
        start: symmetry_info(start),
        casscf: casscf.map(symmetry_info),
        solver_integrals_symmetrised: optimised.map(|_| solver),
    })
}

/// The settings a job's CASSCF runs with: the resolved controls and the
/// resolved frozen core.
fn casscf_settings(resolved: &Controls, frozen_core: usize) -> casscf::Settings {
    casscf::Settings {
        frozen_core,
        ..resolved.casscf
    }
}

/// What a dispatched multireference calculation is given beyond the
/// integrals.
pub(crate) struct Request<'a> {
    /// The method named.
    pub(crate) method: Method,
    /// Its resolved controls.
    pub(crate) controls: &'a Controls,
    /// The resolved frozen core.
    pub(crate) frozen_core: usize,
    /// The resolved active space, when the job names one.
    pub(crate) active: Option<&'a ActiveSpaceSettings>,
    /// `mol.mult`.
    pub(crate) multiplicity: u32,
    /// Whether the active-space Hamiltonian is to be written as an FCIDUMP.
    pub(crate) fcidump: bool,
    /// The property operators to write over the same orbitals, when the job
    /// asked for them (`task.operators`).
    pub(crate) operators: Option<&'a qemicore_props::operators::Request>,
    /// Whether the job's orbitals are to be kept for a molden file or a cube
    /// ([`orbitals`]).
    pub(crate) orbitals: bool,
    /// The job's resolved SCF settings: what the `uno` selection converges
    /// its UHF determinant with. `None` on the routes that refuse the rule.
    pub(crate) scf: Option<qemicore_scf::ScfSettings>,
}

/// What the `uno` selection read off its UHF determinant, before the
/// starting determinant is checked.
struct UnoFound {
    threshold: f64,
    occupations: Vec<f64>,
    uhf_energy: f64,
    uhf_spin_squared: f64,
    uhf_iterations: u32,
    follows: u32,
    lowest_eigenvalue: f64,
    excluded_electrons: f64,
    least_active: f64,
}

/// The UNO rule on a closed-shell job: a UHF determinant converged with the
/// job's own SCF settings and the stability analysis set to follow — both
/// spins start from one guess, so the determinant leaves the restricted
/// solution only along an instability — then the natural orbitals of its
/// charge density ([`active::uno::uhf_natural_orbitals`]) and the window
/// [`active::uno::by_uno`] takes from their occupations.
///
/// # Errors
/// The UHF's and the library's; [`QError::Numeric`] naming the member when
/// the determinant kept spin symmetry and no orbital is fractionally
/// occupied.
fn select_uno(
    ctx: &Ctx,
    engine: MdEngine,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &RhfResult,
    active: &ActiveSpaceSettings,
    request: &Request<'_>,
) -> Result<(Matrix<f64>, Shape, UnoFound)> {
    let unresolved = |what: &str| QError::Internal {
        location: "multireference::select_uno".into(),
        message: format!("a uno selection reached the run without {what}"),
    };
    let threshold = active.uno.ok_or_else(|| unresolved("its threshold"))?;
    let settings = request
        .scf
        .ok_or_else(|| unresolved("the job's SCF settings; `admit_uno` refuses this route"))?;
    let settings = qemicore_scf::ScfSettings {
        keep_integrals: false,
        stability: qemicore_scf::stability::StabilitySettings {
            mode: qemicore_scf::stability::StabilityMode::Follow,
            ..settings.stability
        },
        ..settings
    };
    let uhf = qemicore_scf::uhf::run(ctx, mol, basis, &engine, settings)?;
    let overlap = engine.one_electron(
        ctx,
        mol,
        basis,
        qemicore_ints::OneElectronOperator::Overlap,
        qemicore_ints::Derivative::Value,
    )?;
    let natural = active::uno::uhf_natural_orbitals(
        ctx,
        &overlap,
        &uhf.alpha.coefficients,
        &uhf.beta.coefficients,
        uhf.alpha.n_occupied,
        uhf.beta.n_occupied,
    )?;
    let report = uhf
        .stability
        .as_ref()
        .ok_or_else(|| unresolved("the stability analysis of its UHF determinant"))?;
    let (class, lowest_eigenvalue) = report.worst();
    if natural
        .occupations
        .iter()
        .all(|&n| n < threshold || n > 2.0 - threshold)
    {
        let escaped = if report.is_unstable(settings.stability.threshold) {
            format!(
                "the analysis still finds an instability it did not escape in {} follows \
                 (engine.stability.max_follows, follow_step)",
                report.follows
            )
        } else {
            "the restricted solution is stable here".to_owned()
        };
        return Err(QError::Numeric {
            operation: UNO.into(),
            message: format!(
                "the UHF determinant kept spin symmetry — ⟨S²⟩ = {:.3e}, E(UHF) − E(RHF) = \
                 {:.3e} Eh, lowest stability eigenvalue {lowest_eigenvalue:.3e} ({class}) after \
                 {} follows; {escaped} — so no natural orbital is occupied between \
                 {threshold} and {}, and the rule selects nothing. Choose the window, \
                 natural, avas or entropy selection",
                natural.spin_squared(),
                uhf.energy_total - reference.energy_total,
                report.follows,
                2.0 - threshold
            ),
        });
    }
    let window = active::uno::by_uno(&natural, threshold)?;
    let gate = active::uno::selection_gate(&natural.occupations, &window.space, threshold)?;
    let found = UnoFound {
        threshold,
        uhf_energy: uhf.energy_total,
        uhf_spin_squared: natural.spin_squared(),
        uhf_iterations: uhf.iterations,
        follows: report.follows,
        lowest_eigenvalue,
        excluded_electrons: gate.excluded_electrons,
        least_active: gate.least_active.map_or(0.0, |(_, distance)| distance),
        occupations: natural.occupations,
    };
    Ok((
        natural.coefficients,
        Shape {
            space: window.space,
            sector: Sector {
                alpha: window.alpha,
                beta: window.beta,
            },
        },
        found,
    ))
}

/// Electronic energy of the closed-shell determinant that doubly occupies
/// the core and the first `sector.alpha` active orbitals of `shape`,
/// contracted from the atomic-orbital integrals:
/// `Σ D (h + ½ J[D] − ¼ K[D])` with `D` its density. It shares no step with
/// the active-space Hamiltonian — no transformation and no core folding —
/// which is what makes it a check of one.
fn closed_determinant_energy(
    core_hamiltonian: &Matrix<f64>,
    eri: &[f64],
    coefficients: &Matrix<f64>,
    shape: &Shape,
) -> Result<f64> {
    let n = coefficients.rows();
    if shape.sector.alpha != shape.sector.beta
        || eri.len() != n * n * n * n
        || core_hamiltonian.rows() != n
    {
        return Err(QError::Internal {
            location: "multireference::closed_determinant_energy".into(),
            message: format!(
                "a sector of ({}, {}) electrons over {n} functions with {} integrals",
                shape.sector.alpha,
                shape.sector.beta,
                eri.len()
            ),
        });
    }
    let mut density = vec![0.0; n * n];
    let occupied = shape
        .space
        .core
        .iter()
        .chain(shape.space.active.iter().take(shape.sector.alpha));
    for &column in occupied {
        for mu in 0..n {
            let left = 2.0 * coefficients.get(mu, column);
            for nu in 0..n {
                density[mu * n + nu] += left * coefficients.get(nu, column);
            }
        }
    }
    let mut energy = 0.0;
    for mu in 0..n {
        for nu in 0..n {
            let weight = density[mu * n + nu];
            let mut coulomb = 0.0;
            let mut exchange = 0.0;
            for lambda in 0..n {
                for sigma in 0..n {
                    let other = density[lambda * n + sigma];
                    coulomb += other * eri[((mu * n + nu) * n + lambda) * n + sigma];
                    exchange += other * eri[((mu * n + lambda) * n + nu) * n + sigma];
                }
            }
            energy += weight * (core_hamiltonian.get(mu, nu) + 0.5 * coulomb - 0.25 * exchange);
        }
    }
    Ok(energy)
}

/// The orbitals and the shape a calculation runs in: the reference's own
/// columns for a window, a full space or an open shell, and the rotated ones
/// of the selection rule otherwise.
fn select(
    ctx: &Ctx,
    engine: MdEngine,
    mol: &Molecule,
    basis: &BasisSet,
    orbitals: Orbitals<'_>,
    eri: Option<&[f64]>,
    request: &Request<'_>,
) -> Result<(Matrix<f64>, Shape, String, Option<UnoFound>)> {
    let occupation = orbitals.occupation();
    let columns = orbitals.coefficients().cols();
    let Some(active) = request.active else {
        let shape = full_space(occupation, columns, request.frozen_core)?;
        return Ok((orbitals.coefficients().clone(), shape, "full".into(), None));
    };
    let (coefficients, shape) = match orbitals {
        Orbitals::Closed(reference) if active.selection == "uno" => {
            if eri.is_none() {
                return Err(QError::Internal {
                    location: "multireference::select".into(),
                    message: "a factorised job reached the selection with rule \"uno\"; \
                              `multireference::admit_uno` refuses it"
                        .into(),
                });
            }
            let (coefficients, shape, found) =
                select_uno(ctx, engine, mol, basis, reference, active, request)?;
            admit_frozen_core(request.frozen_core, &shape.space)?;
            return Ok((
                coefficients,
                shape,
                active.selection.to_owned(),
                Some(found),
            ));
        }
        Orbitals::Closed(reference) => {
            // The window and AVAS rules read no integrals; the other two
            // read the dense array, and a job without one was refused them
            // at the door.
            if eri.is_none() && matches!(active.selection, "natural" | "entropy") {
                return Err(QError::Internal {
                    location: "multireference::select".into(),
                    message: format!(
                        "a factorised job reached the selection with rule {:?}; \
                         `multireference::validate_request` refuses it",
                        active.selection
                    ),
                });
            }
            let (coefficients, space, _, _, _) = crate::execute::select_active_orbitals(
                ctx,
                engine,
                mol,
                basis,
                crate::execute::ActiveIntegrals::Dense(eri.unwrap_or(&[])),
                reference,
                active,
            )?;
            if !space.electrons.is_multiple_of(2) {
                return Err(QError::Internal {
                    location: "multireference::select".into(),
                    message: format!(
                        "the {} selection returned {} active electrons on a closed-shell \
                         reference",
                        active.selection, space.electrons
                    ),
                });
            }
            let pairs = space.electrons / 2;
            (
                coefficients,
                Shape {
                    space,
                    sector: Sector {
                        alpha: pairs,
                        beta: pairs,
                    },
                },
            )
        }
        Orbitals::Open(reference) => {
            if active.selection != "window" {
                return Err(QError::Internal {
                    location: "multireference::select".into(),
                    message: format!(
                        "an open-shell job reached the selection with rule {:?}; \
                         `multireference::validate_request` refuses every rule but the window",
                        active.selection
                    ),
                });
            }
            let shape = window(
                occupation.beta,
                occupation.alpha - occupation.beta,
                columns,
                active.electrons,
                active.orbitals,
            )?;
            (reference.coefficients.clone(), shape)
        }
    };
    admit_frozen_core(request.frozen_core, &shape.space)?;
    Ok((coefficients, shape, active.selection.to_owned(), None))
}

/// The selected CI of a job, and the block it becomes.
fn selected_ci(
    ctx: &Ctx,
    start: &ActiveHamiltonian,
    shape: &Shape,
    resolved: &Controls,
    nuclear: f64,
) -> Result<(SciResult, SelectedCiInfo)> {
    let options = &resolved.sci_options;
    let found = sci::run_with(ctx, start, shape.sector, &[], &resolved.sci, options)?;
    let mut info = selected_ci_info(&found, shape, resolved, nuclear);
    if options.pt2_batch.is_some() || options.pt2_tail.is_some() {
        info.pt2 = Some(SelectedCiPt2 {
            batch: options.pt2_batch.and_then(|n| u64::try_from(n).ok()),
            batches: found.pt2_batches,
            passes: found.pt2_passes,
            tail: found.pt2_tail.map(|tail| SelectedCiTail {
                deterministic: tail.deterministic,
                correction: tail.correction,
                standard_error: tail.standard_error,
                seed: tail.seed,
                samples: tail.samples,
                draws: tail.draws,
                epsilon_deterministic: tail.epsilon_deterministic,
                largest_sample: tail.largest_sample,
            }),
        });
    }
    info.spin_closure = options.spin_closure.then_some(SelectedCiClosure {
        closure_determinants: found.closure_determinants,
    });
    if let Some(thresholds) = resolved.ladder.as_deref() {
        // One calculation at each threshold, beside the job's own, from the
        // same start and with every other setting and option of the job.
        let ladder = sci::extrapolated(
            ctx,
            start,
            shape.sector,
            &[],
            &resolved.sci,
            options,
            thresholds,
        )?;
        info.extrapolation = Some(extrapolation_info(&ladder, nuclear));
    }
    Ok((found, info))
}

/// What the extrapolation block says of the line, on every job.
pub(crate) const EXTRAPOLATION_NOTE: &str = "The unweighted least-squares line of E_var + E_PT2 against E_PT2, read at E_PT2 = 0 (Holmes, Umrigar and Sharma). It assumes the total is linear in the correction, which holds over the last part of the approach to full CI on large sectors. On small sectors the correction overshoots and the intercept was measured to be no closer to full CI than the best rung's own corrected energy; with two rungs the residuals are zero by construction and say nothing.";

/// The `extrapolation` member of the selected-CI block, from the ladder the
/// library ran: its energies with the nuclear repulsion added.
fn extrapolation_info(ladder: &sci::Ladder, nuclear: f64) -> SelectedCiExtrapolation {
    let line = &ladder.extrapolation;
    SelectedCiExtrapolation {
        energy: line.energy + nuclear,
        slope: line.slope,
        rungs: ladder
            .thresholds
            .iter()
            .zip(&ladder.rungs)
            .map(|(&epsilon1, rung)| SelectedCiRung {
                epsilon1,
                dimension: rung.determinants.len(),
                energy_variational: rung.energy_variational + nuclear,
                energy_pt2: rung.energy_pt2,
                energy_total: rung.energy_total + nuclear,
            })
            .collect(),
        corrections: line.corrections.clone(),
        residuals: line.residuals.clone(),
        residual_rms: line.residual_rms,
        residual_max: line.residual_max,
        distance: line.distance,
        note: EXTRAPOLATION_NOTE.to_owned(),
    }
}

/// The block a selected CI becomes, from either route.
fn selected_ci_info(
    found: &SciResult,
    shape: &Shape,
    resolved: &Controls,
    nuclear: f64,
) -> SelectedCiInfo {
    let orbitals = shape.space.active.len();
    let mut ranked: Vec<usize> = (0..found.coefficients.len()).collect();
    ranked.sort_by(|&i, &j| {
        found.coefficients[j]
            .abs()
            .total_cmp(&found.coefficients[i].abs())
            .then(i.cmp(&j))
    });
    SelectedCiInfo {
        criterion: criterion_name(resolved.sci.criterion).to_owned(),
        epsilon1: resolved.sci.epsilon_variational,
        epsilon2: resolved.sci.epsilon_perturbative,
        energy_variational: found.energy_variational + nuclear,
        energy_pt2: found.energy_pt2,
        energy_total: found.energy_total + nuclear,
        dimensions: found.history.iter().map(|step| step.dimension).collect(),
        sector_dimension: u64::try_from(found.sector_dimension).unwrap_or(u64::MAX),
        complete: found.complete,
        external_determinants: found.external_determinants,
        smallest_denominator: found.smallest_denominator,
        spin_squared: found.spin_squared,
        natural_occupations: found.natural_occupations.clone(),
        residual_norm: found.residual_norm,
        states_below: found.states_below.iter().map(|e| e + nuclear).collect(),
        leading_determinants: ranked
            .iter()
            .take(LISTED_DETERMINANTS)
            .map(|&i| LeadingDeterminant {
                occupation: occupation_string(found.determinants[i], orbitals),
                coefficient: found.coefficients[i],
            })
            .collect(),
        // Filled by the dense route, which alone takes the options.
        pt2: None,
        spin_closure: None,
        extrapolation: None,
    }
}

/// What the perturbation theory of a job produced: the energy reported, its
/// label and budget, the table, and how it was run.
struct Perturbed {
    total: f64,
    reported: String,
    budget: Budget,
    baseline: Vec<BaselineEntry>,
    info: PerturbationInfo,
}

/// The CASPT2 baseline of a CASSCF state, with how it was obtained.
///
/// What [`mrpt::run`] assembles for a CASPT2 request, line for line — the
/// CASSCF entry, the same-state check, the theory's own budget terms
/// followed by the CASSCF convergence term — from [`caspt2::run_report`]
/// instead of [`caspt2::run`], which is the same calculation and also
/// returns the evaluation used and what its iterations did.
///
/// `root` is the state corrected and `energy_total` its CASSCF energy: the
/// CASSCF state itself, or one state of a state average.
fn caspt2_baseline(
    ctx: &Ctx,
    optimised: &CasscfResult,
    settings: &caspt2::Settings,
    root: casci::Root,
    energy_total: f64,
) -> Result<(mrpt::Baseline, caspt2::Report)> {
    let report = caspt2::run_report_root(
        ctx,
        &mrpt::Reference::from_casscf(optimised),
        root,
        settings,
    )?;
    let result = &report.result;
    let electronic = match root {
        casci::Root::Lowest => optimised.energy_electronic,
        casci::Root::OfSpin { .. } => energy_total - optimised.energy_nuclear,
    };
    let scale = electronic.abs().max(1.0);
    if (result.reference_energy - electronic).abs() > mrpt::CASSCF_ENERGY_TOLERANCE * scale {
        return Err(QError::Numeric {
            operation: "corr/mrpt".into(),
            message: format!(
                "the reference state re-solved in the CASSCF orbitals has energy {}, not the \
                 CASSCF energy {electronic}",
                result.reference_energy
            ),
        });
    }
    let mut budget = Budget::new();
    budget.terms.extend(result.budget.terms.iter().cloned());
    budget.terms.extend(optimised.budget.terms.iter().cloned());
    let entries = vec![
        mrpt::Entry {
            method: "CASSCF".into(),
            energy_total,
            correction: 0.0,
            budget: optimised.budget.clone(),
        },
        mrpt::Entry {
            method: result.label(),
            energy_total: result.total + optimised.energy_nuclear,
            correction: result.correction,
            budget,
        },
    ];
    let baseline = mrpt::Baseline {
        energy_nuclear: optimised.energy_nuclear,
        entries,
        nevpt2: None,
        caspt2: Some(report.result.clone()),
    };
    Ok((baseline, report))
}

/// NEVPT2 or CASPT2 on a converged CASSCF state, with their warnings.
fn perturb(
    ctx: &Ctx,
    method: Method,
    resolved: &Controls,
    frozen_core: usize,
    optimised: &CasscfResult,
    warnings: &mut Vec<Warning>,
) -> Result<Perturbed> {
    if optimised.state_average.is_some() {
        return perturb_states(ctx, method, resolved, frozen_core, optimised, warnings);
    }
    if method == Method::Nevpt2 {
        let settings = mrpt::Settings {
            nevpt2: Some(nevpt2_settings(resolved, frozen_core)),
            caspt2: None,
        };
        let baseline = mrpt::run(ctx, optimised, &settings)?;
        let mut found = perturbed(method, resolved, &baseline, warnings)?;
        // Reported when the job named one, and only then: a NEVPT2 result
        // of a job that names none is the document it was.
        found.info.evaluation = resolved.evaluation.map(|e| e.name().to_owned());
        found.info.intermediates = intermediates_name(resolved);
        return Ok(found);
    }
    let (baseline, report) = caspt2_baseline(
        ctx,
        optimised,
        &caspt2_settings(resolved, frozen_core),
        casci::Root::Lowest,
        optimised.energy_total,
    )?;
    let mut found = perturbed(method, resolved, &baseline, warnings)?;
    found.info.evaluation = Some(caspt2_evaluation(&report));
    found.info.solver = report.solve.as_ref().map(solve_info);
    Ok(found)
}

fn caspt2_evaluation(report: &caspt2::Report) -> String {
    match report.evaluation {
        caspt2::Evaluation::Factored => Evaluation::Factored,
        caspt2::Evaluation::Frame => Evaluation::Frame,
    }
    .name()
    .to_owned()
}

/// NEVPT2 or CASPT2 on each state of a state-averaged CASSCF, in the
/// averaged orbitals ([`mrpt::run_states`]), and their weighted average.
///
/// Each state is evaluated as a state-specific job's would be, warnings
/// included (each prefixed with the state it belongs to). The average takes
/// every line of the table as the weighted sum of the states' lines — the
/// classes too — with the smallest denominator of any state and no
/// reference weight; its budget is each state's own terms scaled by its
/// weight, then the CASSCF terms once, with the CASSCF budget's omissions.
fn perturb_states(
    ctx: &Ctx,
    method: Method,
    resolved: &Controls,
    frozen_core: usize,
    optimised: &CasscfResult,
    warnings: &mut Vec<Warning>,
) -> Result<Perturbed> {
    let states = optimised
        .state_average
        .as_ref()
        .ok_or_else(|| QError::Internal {
            location: "multireference::perturb_states".into(),
            message: "a state-specific CASSCF has no states to correct".into(),
        })?;
    let count = states.len();
    let mut found: Vec<Perturbed> = Vec::with_capacity(count);
    if method == Method::Nevpt2 {
        let settings = mrpt::Settings {
            nevpt2: Some(nevpt2_settings(resolved, frozen_core)),
            caspt2: None,
        };
        for (index, baseline) in mrpt::run_states(ctx, optimised, &settings)?
            .iter()
            .enumerate()
        {
            let mut own = Vec::new();
            let mut state = perturbed(method, resolved, baseline, &mut own)?;
            state.info.evaluation = resolved.evaluation.map(|e| e.name().to_owned());
            state.info.intermediates = intermediates_name(resolved);
            for warning in own {
                warn(
                    warnings,
                    &warning.code,
                    format!("state {index}: {}", warning.message),
                );
            }
            found.push(state);
        }
    } else {
        let settings = caspt2_settings(resolved, frozen_core);
        for (index, state) in states.iter().enumerate() {
            let (baseline, report) = caspt2_baseline(
                ctx,
                optimised,
                &settings,
                casci::Root::OfSpin { index, count },
                state.energy_total,
            )?;
            let mut own = Vec::new();
            let mut corrected = perturbed(method, resolved, &baseline, &mut own)?;
            corrected.info.evaluation = Some(caspt2_evaluation(&report));
            corrected.info.solver = report.solve.as_ref().map(solve_info);
            for warning in own {
                warn(
                    warnings,
                    &warning.code,
                    format!("state {index}: {}", warning.message),
                );
            }
            found.push(corrected);
        }
    }
    let mut perturbed = averaged(states, &optimised.budget, found, resolved.target)?;
    if method == Method::Nevpt2 && resolved.quasidegenerate {
        quasidegenerate_states(ctx, resolved, frozen_core, optimised, &mut perturbed)?;
    }
    if let (Method::Caspt2, Some(variant)) = (method, resolved.multistate) {
        multistate_states(
            ctx,
            resolved,
            frozen_core,
            optimised,
            variant,
            &mut perturbed,
        )?;
    }
    Ok(perturbed)
}

/// `"contracted"` when the job asked for the contracted intermediates.
fn intermediates_name(resolved: &Controls) -> Option<String> {
    (resolved.intermediates == nevpt2::Intermediates::Contracted).then(|| "contracted".to_owned())
}

/// A matrix as rows.
fn matrix_rows(m: &Matrix<f64>) -> Vec<Vec<f64>> {
    (0..m.rows())
        .map(|i| (0..m.cols()).map(|j| m.get(i, j)).collect())
        .collect()
}

/// Couple the averaged states by multi-state CASPT2
/// ([`mrpt::run_multistate`]): the effective Hamiltonian over the
/// references, and the reported energy its eigenvalue for the target state,
/// or the eigenvalues' weighted average. For MS-CASPT2 the diagonal is
/// checked against each state's own CASPT2 total, evaluated in the same
/// frame.
fn multistate_states(
    ctx: &Ctx,
    resolved: &Controls,
    frozen_core: usize,
    optimised: &CasscfResult,
    variant: caspt2::Variant,
    perturbed: &mut Perturbed,
) -> Result<()> {
    let name = multistate_name(variant);
    let settings = mrpt::Settings {
        nevpt2: None,
        caspt2: Some(caspt2::Settings {
            evaluation: caspt2::Evaluation::Frame,
            ..caspt2_settings(resolved, frozen_core)
        }),
    };
    // The library's refusals of a model space — two eigenvalues of the
    // state-averaged Fock operator too close for the rotated references to
    // be defined, above all — named by the member that asked.
    let found =
        mrpt::run_multistate(ctx, optimised, &settings, variant).map_err(|error| match error {
            QError::Unsupported { what, hint } => QError::Unsupported {
                what: format!("method.multireference.multistate = {name:?}: {what}"),
                hint,
            },
            QError::InvalidInput { message, .. } => {
                invalid("method.multireference.multistate", message)
            }
            other => other,
        })?;
    let nuclear = optimised.energy_nuclear;
    let diagonal: Vec<f64> = found.states.iter().map(|s| s.total + nuclear).collect();
    if variant == caspt2::Variant::Ms {
        for (state, own) in perturbed.info.states.iter().zip(&diagonal) {
            if (state.total - own).abs() > 1e-8 * own.abs().max(1.0) {
                return Err(QError::Internal {
                    location: "multireference::multistate".into(),
                    message: format!(
                        "the MS-CASPT2 diagonal {own} differs from the state's own CASPT2 total \
                         {}",
                        state.total
                    ),
                });
            }
        }
    }
    let weights: Vec<f64> = perturbed.info.states.iter().map(|s| s.weight).collect();
    let label = found.label();
    perturbed.total = match resolved.target {
        Some(k) => found.energies[k],
        None => found
            .energies
            .iter()
            .zip(&weights)
            .map(|(e, w)| e * w)
            .sum(),
    };
    perturbed.reported = match resolved.target {
        Some(k) => format!("{label}, state {k}"),
        None => label.clone(),
    };
    perturbed.info.multistate = Some(MultiStateInfo {
        method: label,
        variant: name.to_owned(),
        exponent: match variant {
            caspt2::Variant::Xdw { exponent } => Some(exponent),
            _ => None,
        },
        cas_energies: found.cas_energies.clone(),
        rotation: matrix_rows(&found.rotation),
        weights: found.weights.as_ref().map(matrix_rows),
        diagonal,
        effective_hamiltonian: matrix_rows(&found.effective),
        asymmetry: found.asymmetry,
        energies: found.energies.clone(),
        mixing: matrix_rows(&found.mixing),
    });
    Ok(())
}

/// Couple the averaged states by QD-NEVPT2: the effective Hamiltonian over
/// them, its diagonal checked against each state's own SC-NEVPT2 total, and
/// the reported energy its eigenvalue for the target state, or their
/// weighted average.
fn quasidegenerate_states(
    ctx: &Ctx,
    resolved: &Controls,
    frozen_core: usize,
    optimised: &CasscfResult,
    perturbed: &mut Perturbed,
) -> Result<()> {
    let settings = mrpt::Settings {
        nevpt2: Some(nevpt2::Settings {
            evaluation: nevpt2::Evaluation::Frame,
            ..nevpt2_settings(resolved, frozen_core)
        }),
        caspt2: None,
    };
    // The strongly contracted call is the one that always ran, to the bit;
    // the partially contracted one couples through the other functions.
    let partial = resolved.contraction == Contraction::Partial;
    let found = if partial {
        mrpt::run_quasidegenerate_contracted(
            ctx,
            optimised,
            &settings,
            nevpt2::Contraction::Partial,
        )?
    } else {
        mrpt::run_quasidegenerate(ctx, optimised, &settings)?
    };
    for (state, diagonal) in perturbed.info.states.iter().zip(&found.diagonal) {
        if (state.total - diagonal).abs() > 1e-8 * diagonal.abs().max(1.0) {
            return Err(QError::Internal {
                location: "multireference::quasidegenerate".into(),
                message: format!(
                    "the QD-NEVPT2 diagonal {diagonal} differs from the state's own {}-NEVPT2 \
                     total {}",
                    if partial { "PC" } else { "SC" },
                    state.total
                ),
            });
        }
    }
    let count = found.energies.len();
    let weights: Vec<f64> = perturbed.info.states.iter().map(|s| s.weight).collect();
    perturbed.total = match resolved.target {
        Some(k) => found.energies[k],
        None => found
            .energies
            .iter()
            .zip(&weights)
            .map(|(e, w)| e * w)
            .sum(),
    };
    perturbed.reported = match resolved.target {
        Some(k) => format!("QD-NEVPT2, state {k}"),
        None => "QD-NEVPT2".to_owned(),
    };
    let rows = |m: &Matrix<f64>| -> Vec<Vec<f64>> {
        (0..count)
            .map(|i| (0..count).map(|j| m.get(i, j)).collect())
            .collect()
    };
    perturbed.info.quasidegenerate = Some(QuasiDegenerateInfo {
        method: if partial {
            "QD-NEVPT2 (partially contracted, Van Vleck)"
        } else {
            "QD-NEVPT2 (strongly contracted, Van Vleck)"
        }
        .into(),
        diagonal: found.diagonal.clone(),
        effective_hamiltonian: rows(&found.effective),
        energies: found.energies.clone(),
        mixing: rows(&found.mixing),
    });
    Ok(())
}

/// The budget of an average: each state's own terms scaled by its weight,
/// then the CASSCF terms once, with the CASSCF budget's omissions and any
/// state's.
fn averaged_budget(found: &[Perturbed], weights: &[f64], casscf_budget: &Budget) -> Budget {
    let mut budget = Budget::new();
    for (index, (state, &weight)) in found.iter().zip(weights).enumerate() {
        let own = state
            .budget
            .terms
            .len()
            .saturating_sub(casscf_budget.terms.len());
        for term in &state.budget.terms[..own] {
            let mut scaled = term.clone();
            scaled.minus *= weight;
            scaled.plus *= weight;
            scaled.source = Some(format!(
                "state {index} (weight {weight}): {}",
                term.source.as_deref().unwrap_or("")
            ));
            budget.push(scaled);
        }
    }
    budget.terms.extend(casscf_budget.terms.iter().cloned());
    // What the CASSCF budget leaves out — the state average among it — and
    // what any state's own does.
    for omission in casscf_budget
        .omitted
        .iter()
        .chain(found.iter().flat_map(|state| &state.budget.omitted))
    {
        if !budget.omitted.contains(omission) {
            budget.omitted.push(omission.clone());
        }
    }
    budget
}

/// The weighted average of the states' perturbation results.
fn averaged(
    states: &[casscf::AveragedState],
    casscf_budget: &Budget,
    found: Vec<Perturbed>,
    target: Option<usize>,
) -> Result<Perturbed> {
    let first = found.first().ok_or_else(|| QError::Internal {
        location: "multireference::averaged".into(),
        message: "an average of no states".into(),
    })?;
    let reported = first.reported.clone();
    let lines = first.baseline.len();
    if found
        .iter()
        .any(|state| state.reported != reported || state.baseline.len() != lines)
    {
        return Err(QError::Internal {
            location: "multireference::averaged".into(),
            message: "the states' baselines differ in their lines".into(),
        });
    }
    let weights: Vec<f64> = states.iter().map(|state| state.weight).collect();
    let mut baseline = Vec::with_capacity(lines);
    for line in 0..lines {
        let mut classes: Vec<ClassEnergy> = first.baseline[line]
            .classes
            .iter()
            .map(|class| ClassEnergy {
                class: class.class.clone(),
                energy: 0.0,
            })
            .collect();
        let (mut total, mut correction) = (0.0, 0.0);
        let mut smallest: Option<f64> = None;
        for (state, &weight) in found.iter().zip(&weights) {
            let entry = &state.baseline[line];
            total += weight * entry.total;
            correction += weight * entry.correction;
            for (sum, class) in classes.iter_mut().zip(&entry.classes) {
                sum.energy += weight * class.energy;
            }
            if let Some(value) = entry.smallest_denominator {
                smallest = Some(smallest.map_or(value, |least| least.min(value)));
            }
        }
        baseline.push(BaselineEntry {
            method: first.baseline[line].method.clone(),
            total,
            correction,
            classes,
            smallest_denominator: smallest,
            reference_weight: None,
        });
    }
    let total: f64 = found
        .iter()
        .zip(&weights)
        .map(|(state, weight)| weight * state.total)
        .sum();
    let (total, budget, reported) =
        reported_line(&found, &weights, casscf_budget, total, reported, target)?;
    let mut info = first.info.clone();
    info.solver = None;
    // Each state carries its own.
    info.uncorrected = None;
    info.small_denominators = found
        .iter()
        .flat_map(|state| state.info.small_denominators.iter().cloned())
        .collect();
    info.small_denominators
        .sort_by(|a, b| a.value.total_cmp(&b.value));
    let lowest = first.total;
    info.states = found
        .into_iter()
        .zip(&weights)
        .map(|(state, &weight)| PerturbedState {
            weight,
            total: state.total,
            excitation_energy: state.total - lowest,
            baseline: state.baseline,
            small_denominators: state.info.small_denominators,
            solver: state.info.solver,
            uncorrected: state.info.uncorrected,
        })
        .collect();
    Ok(Perturbed {
        total,
        reported,
        budget,
        baseline,
        info,
    })
}

/// What an average reports: its weighted total and budget, or — with a
/// target — one state's own total, and its own terms beside the CASSCF's
/// (the average's budget with that state's weight one and the others' zero).
fn reported_line(
    found: &[Perturbed],
    weights: &[f64],
    casscf_budget: &Budget,
    total: f64,
    reported: String,
    target: Option<usize>,
) -> Result<(f64, Budget, String)> {
    // A target reports one state of the average: its own total, and its own
    // terms beside the CASSCF's (the average's budget with that state's
    // weight one and the others' zero).
    Ok(match target {
        Some(k) => {
            let state = found.get(k).ok_or_else(|| QError::Internal {
                location: "multireference::averaged".into(),
                message: format!("target state {k} of an average of {}", found.len()),
            })?;
            let one: Vec<f64> = (0..found.len())
                .map(|i| f64::from(u8::from(i == k)))
                .collect();
            (
                state.total,
                averaged_budget(found, &one, casscf_budget),
                format!("{reported}, state {k}"),
            )
        }
        None => (
            total,
            averaged_budget(found, weights, casscf_budget),
            reported,
        ),
    })
}

/// The energy a CASSCF job reports and what it is called: the state
/// average's (or the single state's) energy, or the target state's own in
/// the averaged orbitals.
fn targeted(
    energy_total: f64,
    states: Option<&[casscf::AveragedState]>,
    target: Option<usize>,
    name: &str,
) -> Result<(f64, String)> {
    match target {
        None => Ok((energy_total, name.to_owned())),
        Some(k) => states
            .and_then(|states| states.get(k))
            .map(|state| (state.energy_total, format!("{name}, state {k}")))
            .ok_or_else(|| QError::Internal {
                location: "multireference::targeted".into(),
                message: format!("target state {k} with no such state in the average"),
            }),
    }
}

/// What the factored CASPT2 iterations did, as a result records it.
fn solve_info(solve: &caspt2::Solve) -> PerturbationSolve {
    PerturbationSolve {
        unknowns: solve.unknowns,
        iterations: solve.iterations,
        residual: solve.residual,
        tolerance: solve.tolerance,
        denominator_iterations: solve.denominator_iterations,
        denominator_residual: solve.denominator_residual,
    }
}

/// The intruder warning of a CASPT2 result whose smallest coupled
/// denominator is under [`mrpt::SMALL_DENOMINATOR`], naming the shift or
/// regulariser it was found with.
fn warn_intruder(warnings: &mut Vec<Warning>, result: &mrpt::Caspt2Result) {
    if let Some(value) = result.intruder() {
        warn(
            warnings,
            INTRUDER_WARNING,
            format!(
                "the smallest CASPT2 denominator is {value:.4e} Eh, under {}: an intruder \
                 state, or close to one, and the second-order energy is unreliable with \
                 {}. A level shift (method.multireference.shift, real or imaginary) or \
                 a regulariser of the diagonal denominators \
                 (method.multireference.regularizer) removes the singularity and a larger \
                 active space removes its cause; the IPEA shift is {} Eh",
                mrpt::SMALL_DENOMINATOR,
                match (result.shift, regulariser_name(result.regulariser)) {
                    (caspt2::Shift::Real(shift), _) => format!("the real shift of {shift} Eh"),
                    (caspt2::Shift::Imaginary(shift), _) =>
                        format!("the imaginary shift of {shift} Eh"),
                    (caspt2::Shift::None, Some((kind, value))) =>
                        format!("the {kind} regulariser of {value} Eh"),
                    (caspt2::Shift::None, None) => "no level shift".to_owned(),
                },
                result.ipea_shift
            ),
        );
    }
}

/// What a baseline becomes on a result: the line reported, the table, how
/// the theory was run, and a warning for a denominator under
/// [`mrpt::SMALL_DENOMINATOR`].
fn perturbed(
    method: Method,
    resolved: &Controls,
    baseline: &mrpt::Baseline,
    warnings: &mut Vec<Warning>,
) -> Result<Perturbed> {
    let reported = match (method, baseline.caspt2.as_ref()) {
        (Method::Caspt2, Some(result)) => result.label(),
        _ => resolved.contraction.baseline_label().to_owned(),
    };
    let entry = baseline
        .entries
        .iter()
        .find(|entry| entry.method == reported)
        .ok_or_else(|| QError::Internal {
            location: "multireference::perturb".into(),
            message: format!("the baseline carries no line for {reported}"),
        })?;
    let table = baseline_entries(baseline)?;
    let mut info = PerturbationInfo {
        contraction: None,
        shift: None,
        ipea_shift: None,
        regularizer: None,
        uncorrected: None,
        small_denominator_threshold: mrpt::SMALL_DENOMINATOR,
        small_denominators: Vec::new(),
        evaluation: None,
        solver: None,
        states: Vec::new(),
        quasidegenerate: None,
        multistate: None,
        intermediates: None,
    };
    if baseline.nevpt2.is_some() {
        info.contraction = Some(resolved.contraction.name().to_owned());
        // Over every contraction evaluated: the strongly contracted one is
        // always among them, and the one reported may be another.
        let smallest = table
            .iter()
            .filter_map(|line| line.smallest_denominator)
            .fold(None, |least: Option<f64>, value| {
                Some(least.map_or(value, |least| least.min(value)))
            });
        if let Some(value) = smallest.filter(|&value| value < mrpt::SMALL_DENOMINATOR) {
            warn(
                warnings,
                SMALL_DENOMINATOR_WARNING,
                format!(
                    "the smallest NEVPT2 denominator is {value:.4e} Eh, under {}: a perturber \
                     lies close to the reference in zeroth order, and second-order theory \
                     overshoots when it does. The active space is missing an orbital that \
                     belongs in it",
                    mrpt::SMALL_DENOMINATOR
                ),
            );
        }
    }
    if let Some(result) = baseline.caspt2.as_ref() {
        info.shift = Some(match result.shift {
            caspt2::Shift::None => LevelShiftInfo {
                kind: "none".into(),
                value: 0.0,
            },
            caspt2::Shift::Real(value) => LevelShiftInfo {
                kind: "real".into(),
                value,
            },
            caspt2::Shift::Imaginary(value) => LevelShiftInfo {
                kind: "imaginary".into(),
                value,
            },
        });
        info.ipea_shift = Some(result.ipea_shift);
        info.regularizer =
            regulariser_name(result.regulariser).map(|(kind, value)| RegularizerInfo {
                kind: kind.to_owned(),
                value,
            });
        // The energy of the shifted or regularised equations before its
        // correction, beside the corrected one the job reports.
        info.uncorrected =
            result
                .shifted_correction
                .zip(result.shifted_total())
                .map(|(correction, total)| UncorrectedEnergy {
                    correction,
                    total: total + baseline.energy_nuclear,
                });
        info.small_denominators = result
            .small_denominators
            .iter()
            .map(|small| SmallDenominator {
                value: small.value,
                contribution: small.contribution,
                class: small.class.label().to_owned(),
            })
            .collect();
        warn_intruder(warnings, result);
    }
    Ok(Perturbed {
        total: entry.energy_total,
        reported,
        budget: entry.budget.clone(),
        baseline: table,
        info,
    })
}

/// What a calculation starts from, once its space is chosen and checked.
struct Start {
    /// The orbitals the space is chosen in.
    coefficients: Matrix<f64>,
    /// The partition and the sector.
    shape: Shape,
    /// The active Hamiltonian in those orbitals, core folded in.
    hamiltonian: ActiveHamiltonian,
    /// What its symmetry check found and did.
    symmetry: IntegralSymmetry,
    /// The space as the result states it.
    space: MultireferenceSpace,
    /// The active orbitals of a `natural` or `entropy` selection on a
    /// closed shell, ascending: the selector's label.
    chosen: Option<Vec<usize>>,
    /// `|E_det − E_SCF|` of the reference determinant, electronic.
    deviation: f64,
    /// `S(S + 1)` of the multiplicity asked for.
    spin_squared_expected: f64,
    /// What a `uno` selection found, the CASCI energy still to come.
    uno: Option<UnoSelectionInfo>,
}

/// Choose the space, build the Hamiltonian the method starts in, and hold
/// its reference determinant to the SCF's energy.
fn start(
    ctx: &Ctx,
    engine: MdEngine,
    mol: &Molecule,
    basis: &BasisSet,
    orbitals: Orbitals<'_>,
    eri: &[f64],
    core_hamiltonian: &Matrix<f64>,
    request: &Request<'_>,
) -> Result<Start> {
    let name = request.method.label();
    let (coefficients, shape, selection, uno) =
        select(ctx, engine, mol, basis, orbitals, Some(eri), request)?;
    admit_size(
        request.method,
        request.controls,
        Some(&shape),
        coefficients.cols(),
        request.frozen_core,
        None,
    )?;
    // The projection a configuration solver accepts: the plain one, bit for
    // bit, unless its rounding breaks the permutational symmetry by more
    // than the solver's tolerance and within the transformation's own bound.
    let (hamiltonian, symmetry) =
        active::hamiltonian_symmetric(ctx, core_hamiltonian, eri, &coefficients, &shape.space)?;
    // Natural orbitals of a symmetry-broken UHF density do not contain the
    // SCF's determinant, so the uno rule's starting determinant is held to
    // its own energy contracted from the atomic-orbital integrals: the same
    // statement about the Hamiltonian, on the determinant that exists.
    let expected = match uno.as_ref() {
        None => orbitals.energy_electronic(),
        Some(_) => closed_determinant_energy(core_hamiltonian, eri, &coefficients, &shape)?,
    };
    let deviation = (determinant_energy(&hamiltonian, shape.sector) - expected).abs();
    if deviation.is_nan() || deviation > crate::coupled_cluster::REFERENCE_ENERGY_TOLERANCE {
        return Err(QError::Internal {
            location: "multireference::evaluate".into(),
            message: if uno.is_some() {
                format!(
                    "the starting determinant's electronic energy recomputed from the \
                     active-space Hamiltonian differs from its {expected:.12} Eh in the \
                     atomic-orbital integrals by {deviation:.3e} Eh, above {:e}, so the \
                     {name} calculation would not start in the Hamiltonian of the job",
                    crate::coupled_cluster::REFERENCE_ENERGY_TOLERANCE
                )
            } else {
                format!(
                    "the reference determinant's electronic energy recomputed from the \
                     active-space Hamiltonian differs from the SCF's {:.12} Eh by \
                     {deviation:.3e} Eh, above {:e}, so the {name} calculation would not \
                     start in the Hamiltonian the reference was converged in",
                    orbitals.energy_electronic(),
                    crate::coupled_cluster::REFERENCE_ENERGY_TOLERANCE
                )
            },
        });
    }
    let uno = uno.map(|found| UnoSelectionInfo {
        threshold: found.threshold,
        occupations: found.occupations,
        uhf_energy: found.uhf_energy,
        uhf_spin_squared: found.uhf_spin_squared,
        uhf_iterations: found.uhf_iterations,
        stability_follows: found.follows,
        stability_lowest_eigenvalue: found.lowest_eigenvalue,
        determinant_energy: expected + orbitals.energy_nuclear(),
        excluded_electrons: found.excluded_electrons,
        least_active: found.least_active,
        casci_energy: None,
    });
    let spin = 0.5 * f64::from(request.multiplicity.saturating_sub(1));
    // Which natural orbitals the rule took is recorded for these two rules
    // (the record a learned selector was once retrained on); the window's
    // are the reference's frontier, and an open shell has the window only.
    let chosen = (matches!(orbitals, Orbitals::Closed(_))
        && matches!(selection.as_str(), "natural" | "entropy"))
    .then(|| {
        let mut active = shape.space.active.clone();
        active.sort_unstable();
        active
    });
    let space = MultireferenceSpace {
        electrons: shape.space.electrons,
        orbitals: shape.space.active.len(),
        core_orbitals: shape.space.core.len(),
        frozen_core: request.frozen_core,
        selection,
        alpha: shape.sector.alpha,
        beta: shape.sector.beta,
    };
    Ok(Start {
        coefficients,
        shape,
        hamiltonian,
        symmetry,
        space,
        chosen,
        deviation,
        spin_squared_expected: spin * (spin + 1.0),
        uno,
    })
}

/// A selected CI in the Hamiltonian a job starts in: the reference's own
/// orbitals, which is also what it exports.
fn evaluate_selected(
    ctx: &Ctx,
    begun: Start,
    nuclear: f64,
    request: &Request<'_>,
    warnings: &mut Vec<Warning>,
) -> Result<Outcome> {
    let name = request.method.label();
    let (found, info) = selected_ci(
        ctx,
        &begun.hamiltonian,
        &begun.shape,
        request.controls,
        nuclear,
    )?;
    warn_states_below(warnings, &info.states_below);
    warn_spin(
        warnings,
        name,
        info.spin_squared,
        begun.spin_squared_expected,
        request.multiplicity,
    );
    let dump = request
        .fcidump
        .then(|| {
            fcidump(
                ctx,
                &begun.hamiltonian.one_body,
                &begun.hamiltonian.two_body,
                begun.hamiltonian.core_energy,
                nuclear,
                begun.shape.sector,
            )
        })
        .transpose()?;
    let integral_symmetry = symmetrisation(&begun.symmetry, None, warnings);
    let frame = request.operators.is_some().then_some(Frame {
        coefficients: begun.coefficients,
        space: begun.shape.space,
        sector: begun.shape.sector,
    });
    Ok(Outcome {
        total: info.energy_total,
        info: MultireferenceInfo {
            pdft: None,
            uno: None,
            method: name.to_owned(),
            reported: "SCI E_var + E_PT2".into(),
            space: begun.space,
            spin_squared_expected: begun.spin_squared_expected,
            reference_energy_deviation: begun.deviation,
            casscf: None,
            baseline: Vec::new(),
            perturbation: None,
            selected_ci: Some(info),
            integral_symmetry,
            factorization: None,
            selected_space: begun.chosen.map(|orbitals| SelectedSpaceInfo {
                orbitals,
                casci_energy: None,
            }),
        },
        budget: found.budget,
        fcidump: dump,
        operators: None,
        orbitals: None,
        frame,
    })
}

/// CASSCF from the orbitals a job starts in, and the perturbation theory on
/// the state it converges to when the method is one. The export is the
/// active Hamiltonian in the optimised orbitals.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the Hamiltonian in its three arrays, the reference, and the request, read in order"
)]
fn evaluate_optimised(
    ctx: &Ctx,
    core_hamiltonian: &Matrix<f64>,
    overlap: &Matrix<f64>,
    eri: &[f64],
    orbitals: Orbitals<'_>,
    begun: Start,
    request: &Request<'_>,
    site: Option<(&Molecule, &BasisSet)>,
    warnings: &mut Vec<Warning>,
) -> Result<Outcome> {
    let method = request.method;
    let name = method.label();
    let nuclear = orbitals.energy_nuclear();
    // The starting Hamiltonian has done its work — the reference check — and
    // CASSCF builds its own at every point.
    let Start {
        coefficients,
        shape,
        hamiltonian,
        symmetry,
        space,
        chosen,
        deviation,
        spin_squared_expected,
        uno,
    } = begun;
    drop(hamiltonian);
    let reference = casscf::Reference {
        core_hamiltonian,
        overlap,
        eri,
        coefficients: &coefficients,
        electrons: orbitals.occupation().total(),
        nuclear_repulsion: nuclear,
    };
    let settings = casscf_settings(request.controls, request.frozen_core);
    if let (Method::Casscf, Some(selection)) = (method, request.controls.selected.as_ref()) {
        let found = casscf::run_selected(
            ctx,
            &reference,
            &shape.space,
            shape.sector,
            None,
            &[],
            settings,
            selection,
        )?;
        warn_spin(
            warnings,
            "CASSCF",
            found.spin_squared,
            spin_squared_expected,
            request.multiplicity,
        );
        let integral_symmetry = symmetrisation_of(
            &symmetry,
            Some((&found.integral_symmetry, found.solver_integrals_symmetrised)),
            warnings,
        );
        return Ok(selected_outcome(
            found,
            selection,
            space,
            integral_symmetry,
            spin_squared_expected,
            deviation,
        ));
    }
    let optimised = match request.controls.states.as_ref() {
        None => casscf::run(ctx, &reference, &shape.space, shape.sector, settings)?,
        Some(average) => casscf::run_state_averaged(
            ctx,
            &reference,
            &shape.space,
            shape.sector,
            average,
            settings,
        )?,
    };
    warn_spin(
        warnings,
        "CASSCF",
        optimised.spin_squared,
        spin_squared_expected,
        request.multiplicity,
    );
    let perturbed = match method {
        Method::Nevpt2 | Method::Caspt2 => Some(perturb(
            ctx,
            method,
            request.controls,
            request.frozen_core,
            &optimised,
            warnings,
        )?),
        _ => None,
    };
    // The pair-density functional energy of every state of the CASSCF, on
    // the molecule's quadrature: the all-electron dense route only.
    let pair_density = if method == Method::Pdft {
        let unresolved = |what: &str| QError::Internal {
            location: "multireference::pair_density".into(),
            message: format!("an MC-PDFT job reached its stage without {what}"),
        };
        let controls = request
            .controls
            .pdft
            .as_ref()
            .ok_or_else(|| unresolved("its resolved functional"))?;
        let (mol, basis) = site.ok_or_else(|| unresolved("the molecule and its basis"))?;
        Some((
            controls,
            crate::mcpdft::run(
                ctx,
                mol,
                basis,
                core_hamiltonian,
                eri,
                &optimised,
                request.controls.casscf.ci,
                controls.functional,
                controls.lambda,
                controls.grid,
            )?,
        ))
    } else {
        None
    };
    let dump = request
        .fcidump
        .then(|| {
            fcidump(
                ctx,
                &optimised.active_hamiltonian.one_body,
                &optimised.active_hamiltonian.two_body,
                optimised.active_hamiltonian.core_energy,
                nuclear,
                shape.sector,
            )
        })
        .transpose()?;
    let exported = request
        .orbitals
        .then(|| orbitals::assemble(ctx, core_hamiltonian, eri, &optimised))
        .transpose()?;
    let mut casscf_block = casscf_info(&optimised);
    // How much of the space the job started in is still in the one it
    // converged to: an optimisation can leave the starting orbitals behind.
    casscf_block.start_retained =
        orbitals::retained(&coefficients, &shape.space.active, overlap, &optimised);
    warn_moved(warnings, &casscf_block.start_retained);
    let integral_symmetry = symmetrisation(&symmetry, Some(&optimised), warnings);
    // The dump is the active Hamiltonian in the optimised orbitals, so the
    // operators are written in those and not in the ones the job started in.
    let frame = request.operators.is_some().then(|| Frame {
        coefficients: optimised.coefficients.clone(),
        space: optimised.space.clone(),
        sector: shape.sector,
    });
    let mut pdft_block = None;
    let (total, reported, budget, baseline, perturbation) = if let Some(perturbed) = perturbed {
        (
            perturbed.total,
            perturbed.reported,
            perturbed.budget,
            perturbed.baseline,
            Some(perturbed.info),
        )
    } else if let Some((controls, found)) = pair_density {
        let label = format!("{} ({})", crate::mcpdft::METHOD, controls.name());
        // One state's own energy — the state-specific one, or the target of
        // an average — or the weighted average of the states'.
        let (total, reported) = match (request.controls.target, found.energies.as_slice()) {
            (None, [only]) => (*only, label),
            (None, energies) => (
                energies
                    .iter()
                    .zip(&found.info.states)
                    .map(|(energy, state)| state.weight * energy)
                    .sum(),
                label,
            ),
            (Some(k), energies) => (
                *energies.get(k).ok_or_else(|| QError::Internal {
                    location: "multireference::pair_density".into(),
                    message: format!("target state {k} of {} states", energies.len()),
                })?,
                format!("{label}, state {k}"),
            ),
        };
        let mut budget = optimised.budget;
        budget.omitted.push(crate::mcpdft::NOT_ESTIMATED.into());
        pdft_block = Some(found.info);
        (total, reported, budget, Vec::new(), None)
    } else {
        let (total, reported) = targeted(
            optimised.energy_total,
            optimised.state_average.as_deref(),
            request.controls.target,
            name,
        )?;
        (total, reported, optimised.budget, Vec::new(), None)
    };
    Ok(Outcome {
        total,
        info: MultireferenceInfo {
            method: name.to_owned(),
            reported,
            space,
            spin_squared_expected,
            reference_energy_deviation: deviation,
            casscf: Some(casscf_block),
            baseline,
            perturbation,
            selected_ci: None,
            integral_symmetry,
            factorization: None,
            // The first macro-iteration is at the selected orbitals: the
            // CASCI energy of the space the rule chose.
            selected_space: chosen.map(|orbitals| SelectedSpaceInfo {
                orbitals,
                casci_energy: optimised.history.first().map(|step| step.energy),
            }),
            pdft: pdft_block,
            uno: uno.map(|block| UnoSelectionInfo {
                casci_energy: optimised.history.first().map(|step| step.energy),
                ..block
            }),
        },
        budget,
        fcidump: dump,
        operators: None,
        orbitals: exported,
        frame,
    })
}

/// What `reported` says of a CASSCF on a selected wavefunction: the total is
/// the variational energy, never the corrected one.
pub const SELECTED_REPORTED: &str = "CASSCF E_var (selected wavefunction)";

/// The outcome of a CASSCF on a selected wavefunction: `energy.total` is
/// `E_var`, the quantity the orbitals minimise and the one the method's
/// budget is of; the second-order correction is in the block, beside it.
fn selected_outcome(
    found: casscf::SelectedCasscf,
    selection: &casscf::Selection,
    space: MultireferenceSpace,
    integral_symmetry: Option<IntegralSymmetryInfo>,
    spin_squared_expected: f64,
    deviation: f64,
) -> Outcome {
    let orbitals = found.space.active.len();
    let wavefunction = &found.wavefunction;
    let selected = SelectedCasscfInfo {
        criterion: criterion_name(selection.sci.criterion).to_owned(),
        epsilon1: selection.sci.epsilon_variational,
        epsilon2: selection.sci.epsilon_perturbative,
        spin_closure: selection.options.spin_closure,
        dimension: wavefunction.dimension(),
        sector_dimension: u64::try_from(wavefunction.sector_dimension).unwrap_or(u64::MAX),
        complete: wavefunction.complete(),
        reselections: found.reselections,
        active_rotations: found.active_rotations,
        residual_norm: wavefunction.residual_norm,
        cycles: found
            .selections
            .iter()
            .map(|cycle| SelectionCycleInfo {
                dimension: cycle.dimension,
                added: cycle.added,
                rotations: cycle.rotations,
                energy_selected: cycle.energy_selected,
                energy_converged: cycle.energy_converged,
                iterations: cycle.iterations,
            })
            .collect(),
        pt2: found.perturbative.map(|correction| SelectedCasscfPt2 {
            energy_pt2: correction.energy_pt2,
            energy_total: correction.energy_total,
            external_determinants: correction.external_determinants,
            smallest_denominator: correction.smallest_denominator,
        }),
    };
    let block = CasscfInfo {
        energy_total: found.energy_total,
        energy_core: found.energy_core,
        energy_active: found.energy_active,
        energy_nuclear: found.energy_nuclear,
        iterations: found.iterations,
        gradient_norm: found.gradient_norm,
        lowest_curvature: found.lowest_curvature,
        rotations: found.rotations,
        natural_occupations: found.natural_occupations.clone(),
        spin_squared: found.spin_squared,
        leading_determinants: listed(&found.leading_determinants, orbitals),
        states: Vec::new(),
        relaxed_curvature: None,
        saddle_escapes: None,
        selected: Some(selected),
        start_retained: Vec::new(),
    };
    Outcome {
        total: found.energy_total,
        info: MultireferenceInfo {
            pdft: None,
            uno: None,
            method: Method::Casscf.label().to_owned(),
            reported: SELECTED_REPORTED.to_owned(),
            space,
            spin_squared_expected,
            reference_energy_deviation: deviation,
            casscf: Some(block),
            baseline: Vec::new(),
            perturbation: None,
            selected_ci: None,
            integral_symmetry,
            factorization: None,
            selected_space: None,
        },
        budget: found.budget,
        fcidump: None,
        operators: None,
        orbitals: None,
        frame: None,
    }
}

/// The two-electron integrals a job's multireference stage is given.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Integrals<'a> {
    /// The dense exact array, `nbf⁴`.
    Dense(&'a [f64]),
    /// To be fitted over the SCF's own Coulomb-and-exchange set, and over a
    /// second set for the perturbation theory's labelled integrals when the
    /// job named one.
    Fitted {
        /// The mean-field auxiliary basis, by its canonical name.
        auxiliary: &'static str,
        /// The correlation auxiliary basis, when the job named one.
        correlation: Option<&'static str>,
    },
    /// The Cholesky vectors the job decomposed, and the threshold it asked
    /// for.
    Cholesky {
        /// The decomposition.
        decomposition: &'a qemicore_ints::cholesky::Cholesky,
        /// The threshold it was made at, in Hartree.
        threshold: f64,
    },
}

/// Largest `|E_det − E_SCF|`, in Hartree, a factorised job accepts between
/// the reference determinant's electronic energy in the Hamiltonian its
/// factors describe and the SCF's.
///
/// A fitted job's SCF ran on the same fit, so the two are one determinant in
/// one Hamiltonian and the dense route's tolerance
/// ([`crate::coupled_cluster::REFERENCE_ENERGY_TOLERANCE`]) applies as it
/// stands. A Cholesky job's SCF ran on the exact integrals, so the two differ
/// by the factorisation error itself; the tolerance then adds the methods'
/// own heuristic for that error — the largest remaining diagonal for each of
/// the `occupied` (core and active) orbitals,
/// [`cc_factorized::CHOLESKY_ERROR_PER_OCCUPIED`] — which is a scale and not
/// a bound. The check still separates a wrong one-electron matrix or a
/// reordered orbital set, which differ by far more at any threshold a
/// calculation would use, from the factorisation doing what it was asked.
pub(crate) fn reference_tolerance(factors: &Factors<'_>, occupied: usize) -> f64 {
    let base = crate::coupled_cluster::REFERENCE_ENERGY_TOLERANCE;
    match factors.origin {
        cc_factorized::Origin::DensityFitting { .. } => base,
        cc_factorized::Origin::Cholesky {
            remaining_diagonal, ..
        } => {
            let residual = remaining_diagonal
                .iter()
                .fold(0.0_f64, |largest, &value| largest.max(value));
            base + cc_factorized::CHOLESKY_ERROR_PER_OCCUPIED * residual * occupied as f64
        }
    }
}

/// Electronic energy of the reference determinant — the lowest
/// `occupation.beta` columns of `coefficients` doubly occupied, the next
/// `occupation.alpha − occupation.beta` singly — in the Hamiltonian the
/// factors describe:
///
/// ```text
/// E = Σ_k n_k h_kk + ½ Σ_Q (Σ_k n_k X^Q_kk)² − ½ Σ_σ Σ_Q Σ_{ij∈σ} (X^Q_ij)²,   X^Q = Cᵀ B^Q C
/// ```
///
/// One vector at a time, in vector order: `nbf·o` numbers of scratch for
/// `o` occupied orbitals, and `O(N·nbf²·o)` time.
fn factor_determinant_energy(
    ctx: &Ctx,
    core_hamiltonian: &Matrix<f64>,
    factors: &Factors<'_>,
    coefficients: &Matrix<f64>,
    occupation: Occupation,
) -> Result<f64> {
    let nbf = factors.nbf;
    let (alpha, beta) = (occupation.alpha, occupation.beta);
    if coefficients.rows() != nbf
        || core_hamiltonian.rows() != nbf
        || alpha > coefficients.cols()
        || beta > alpha
        || Some(factors.data.len())
            != nbf
                .checked_mul(nbf)
                .and_then(|n| n.checked_mul(factors.vectors))
    {
        return Err(QError::Internal {
            location: "multireference::factor_determinant_energy".into(),
            message: "the factors, the orbitals and the occupation disagree in shape".into(),
        });
    }
    let mut energy = 0.0;
    for k in 0..alpha {
        let mut diagonal = 0.0;
        for mu in 0..nbf {
            let left = coefficients.get(mu, k);
            for nu in 0..nbf {
                diagonal += left * core_hamiltonian.get(mu, nu) * coefficients.get(nu, k);
            }
        }
        energy += if k < beta { 2.0 } else { 1.0 } * diagonal;
    }
    let mut half = vec![0.0; nbf * alpha];
    let mut pairs = vec![0.0; alpha * alpha];
    for q in 0..factors.vectors {
        if q.is_multiple_of(64) {
            ctx.check_cancelled()?;
        }
        let vector = &factors.data[q * nbf * nbf..(q + 1) * nbf * nbf];
        for mu in 0..nbf {
            let row = &vector[mu * nbf..(mu + 1) * nbf];
            for k in 0..alpha {
                let mut sum = 0.0;
                for (nu, value) in row.iter().enumerate() {
                    sum += value * coefficients.get(nu, k);
                }
                half[mu * alpha + k] = sum;
            }
        }
        for i in 0..alpha {
            for k in 0..alpha {
                let mut sum = 0.0;
                for mu in 0..nbf {
                    sum += coefficients.get(mu, i) * half[mu * alpha + k];
                }
                pairs[i * alpha + k] = sum;
            }
        }
        let mut coulomb = 0.0;
        let mut exchange = 0.0;
        for i in 0..alpha {
            coulomb += if i < beta { 2.0 } else { 1.0 } * pairs[i * alpha + i];
            for k in 0..alpha {
                let both = if i < beta && k < beta { 2.0 } else { 1.0 };
                exchange += both * pairs[i * alpha + k] * pairs[i * alpha + k];
            }
        }
        energy += 0.5 * coulomb * coulomb - 0.5 * exchange;
    }
    Ok(energy)
}

/// A fitted tensor as factors, with the name and the atom count its error
/// heuristic is reported by.
fn fitted_factors<'a>(
    (tensor, auxiliary): &'a (qemicore_ints::df::Fitted, &'static str),
    n_atoms: usize,
) -> Factors<'a> {
    Factors::from_fitted(tensor, qemicore_corr::Fitting { auxiliary, n_atoms })
}

/// What a result states about one set of factors; shared with the
/// factorised EOM-CCSD block of [`crate::excitations`].
pub(crate) fn factor_set(measured: &Factorization) -> FactorSet {
    let term = measured.error_term();
    let (kind, threshold, residual, auxiliary, offered) = match &measured.kind {
        FactorizationKind::Cholesky {
            threshold,
            residual,
        } => ("cholesky", Some(*threshold), Some(*residual), None, None),
        FactorizationKind::DensityFitting { auxiliary, offered } => (
            "density_fitting",
            None,
            None,
            Some(auxiliary.clone()),
            Some(*offered),
        ),
    };
    FactorSet {
        kind: kind.to_owned(),
        vectors: measured.vectors,
        threshold,
        residual,
        auxiliary,
        auxiliary_offered: offered,
        integral_bound: measured.integral_bound,
        error_estimate: measured.error_estimate,
        error_basis: term.basis,
        error_label: term.source.unwrap_or_default(),
    }
}

/// The block a factorised CASSCF becomes: the dense one's, member for
/// member.
fn factorised_casscf_info(result: &FactorizedCasscf) -> CasscfInfo {
    let orbitals = result.space.active.len();
    CasscfInfo {
        energy_total: result.energy_total,
        energy_core: result.energy_core,
        energy_active: result.energy_active,
        energy_nuclear: result.energy_nuclear,
        iterations: result.iterations,
        gradient_norm: result.gradient_norm,
        lowest_curvature: result.lowest_curvature,
        rotations: result.rotations,
        natural_occupations: result.natural_occupations.clone(),
        spin_squared: result.spin_squared,
        leading_determinants: result
            .leading_determinants
            .iter()
            .take(LISTED_DETERMINANTS)
            .map(|leading| LeadingDeterminant {
                occupation: occupation_string(leading.determinant, orbitals),
                coefficient: leading.coefficient,
            })
            .collect(),
        states: states_info(result.state_average.as_deref(), orbitals),
        relaxed_curvature: result.relaxed.map(|check| check.lowest_curvature),
        saddle_escapes: result.relaxed.map(|check| check.escapes),
        selected: None,
        start_retained: Vec::new(),
    }
}

/// The one-electron matrices and the factors a factorised selected CI
/// assembles its active Hamiltonian from.
#[derive(Clone, Copy)]
struct Assembly<'a> {
    core_hamiltonian: &'a Matrix<f64>,
    overlap: &'a Matrix<f64>,
    factors: Factors<'a>,
}

/// A selected CI from three-index factors ([`sci::factorized`]): the core's
/// mean field and the active Hamiltonian assembled from the factors, in the
/// reference's own orbitals, and the dense route's selection on it.
///
/// The reference determinant is held to the SCF's energy in the factorised
/// Hamiltonian first, before anything is assembled, to
/// [`reference_tolerance`] counted over the occupied orbitals: the
/// determinant's energy involves no other. The factors' own error term is in
/// the budget the method returns, and on the result's
/// `multireference.factorization` block.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "one job's reference, factors and request, each read once, in the order they are used"
)]
fn evaluate_selected_factorised(
    ctx: &Ctx,
    engine: MdEngine,
    mol: &Molecule,
    basis: &BasisSet,
    orbitals: Orbitals<'_>,
    assembly: Assembly<'_>,
    request: &Request<'_>,
    warnings: &mut Vec<Warning>,
) -> Result<Outcome> {
    let method = request.method;
    let name = method.label();
    let nuclear = orbitals.energy_nuclear();
    let Assembly {
        core_hamiltonian,
        overlap,
        factors,
    } = assembly;
    let (coefficients, shape, selection, _) =
        select(ctx, engine, mol, basis, orbitals, None, request)?;
    admit_size(
        method,
        request.controls,
        Some(&shape),
        coefficients.cols(),
        request.frozen_core,
        Some(Counts {
            mean_field: factors.vectors,
            correlation: None,
        }),
    )?;
    let tolerance = reference_tolerance(&factors, orbitals.occupation().alpha);
    let deviation = (factor_determinant_energy(
        ctx,
        core_hamiltonian,
        &factors,
        orbitals.coefficients(),
        orbitals.occupation(),
    )? - orbitals.energy_electronic())
    .abs();
    if deviation.is_nan() || deviation > tolerance {
        return Err(QError::Internal {
            location: "multireference::evaluate_selected_factorised".into(),
            message: format!(
                "the reference determinant's electronic energy in the factorised Hamiltonian \
                 differs from the SCF's {:.12} Eh by {deviation:.3e} Eh, above {tolerance:e}, so \
                 the {name} calculation would not start in the Hamiltonian the reference was \
                 converged in",
                orbitals.energy_electronic()
            ),
        });
    }
    let spin = 0.5 * f64::from(request.multiplicity.saturating_sub(1));
    let spin_squared_expected = spin * (spin + 1.0);
    let space = MultireferenceSpace {
        electrons: shape.space.electrons,
        orbitals: shape.space.active.len(),
        core_orbitals: shape.space.core.len(),
        frozen_core: request.frozen_core,
        selection,
        alpha: shape.sector.alpha,
        beta: shape.sector.beta,
    };
    let found = sci::factorized::run(
        ctx,
        &sci::factorized::Reference {
            core_hamiltonian,
            overlap,
            factors,
            coefficients: &coefficients,
        },
        &shape.space,
        shape.sector,
        &[],
        &request.controls.sci,
    )?;
    let info = selected_ci_info(&found.sci, &shape, request.controls, nuclear);
    warn_states_below(warnings, &info.states_below);
    warn_spin(
        warnings,
        name,
        info.spin_squared,
        spin_squared_expected,
        request.multiplicity,
    );
    let dump = request
        .fcidump
        .then(|| {
            fcidump(
                ctx,
                &found.hamiltonian.one_body,
                &found.hamiltonian.two_body,
                found.hamiltonian.core_energy,
                nuclear,
                shape.sector,
            )
        })
        .transpose()?;
    let factorization = MultireferenceFactorization {
        hamiltonian: FACTORISED_SCI_HAMILTONIAN.to_owned(),
        mean_field: factor_set(&found.factorization),
        correlation: None,
        reference_energy_tolerance: tolerance,
    };
    let frame = request.operators.is_some().then_some(Frame {
        coefficients,
        space: shape.space,
        sector: shape.sector,
    });
    Ok(Outcome {
        total: info.energy_total,
        info: MultireferenceInfo {
            pdft: None,
            uno: None,
            method: name.to_owned(),
            reported: "SCI E_var + E_PT2".into(),
            space,
            spin_squared_expected,
            reference_energy_deviation: deviation,
            casscf: None,
            baseline: Vec::new(),
            perturbation: None,
            selected_ci: Some(info),
            // Nothing to measure: the factors are made symmetric in their
            // pair index and summed in one order, so the eight images of an
            // integral are one floating-point number.
            integral_symmetry: None,
            factorization: Some(factorization),
            // The factorised routes refuse the natural and entropy rules.
            selected_space: None,
        },
        budget: found.sci.budget,
        fcidump: dump,
        operators: None,
        orbitals: None,
        frame,
    })
}

/// CASSCF, and NEVPT2 or CASPT2 on its state, from three-index factors: no
/// `nbf⁴` array and no `nmo⁴` one at any point.
///
/// Every two-electron term is built from the factors, so the orbitals are
/// optimised for the Hamiltonian they describe and the reference check is
/// made in it ([`reference_tolerance`]). The factors' own error terms are in
/// the budget the methods return, labelled the heuristics they are, and on
/// the result's `multireference.factorization` block.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "one job's reference, factors and request, each read once, in the order they are used"
)]
fn evaluate_factorised(
    ctx: &Ctx,
    engine: MdEngine,
    mol: &Molecule,
    basis: &BasisSet,
    orbitals: Orbitals<'_>,
    integrals: Integrals<'_>,
    request: &Request<'_>,
    warnings: &mut Vec<Warning>,
) -> Result<Outcome> {
    let method = request.method;
    let name = method.label();
    let misrouted = |what: &str| QError::Internal {
        location: "multireference::evaluate_factorised".into(),
        message: format!("{what}; `multireference::validate_request` refuses it"),
    };
    let nuclear = orbitals.energy_nuclear();
    let core_hamiltonian = crate::execute::core_hamiltonian(ctx, engine, basis, mol)?;
    let overlap = engine.one_electron(
        ctx,
        mol,
        basis,
        qemicore_ints::OneElectronOperator::Overlap,
        qemicore_ints::Derivative::Value,
    )?;
    let fit = |auxiliary: &'static str| -> Result<(qemicore_ints::df::Fitted, &'static str)> {
        let aux = BasisSet::build(auxiliary, mol)?;
        let stage = ctx.stage("integrals/ri");
        Ok((qemicore_ints::df::fit(stage.ctx(), basis, &aux)?, auxiliary))
    };
    let (mean_fit, correlation_fit) = match integrals {
        Integrals::Fitted {
            auxiliary,
            correlation,
        } => (Some(fit(auxiliary)?), correlation.map(fit).transpose()?),
        _ => (None, None),
    };
    let atoms = mol.atoms.len();
    let factors = match (integrals, mean_fit.as_ref()) {
        (
            Integrals::Cholesky {
                decomposition,
                threshold,
            },
            _,
        ) => Factors::from_cholesky(decomposition, threshold),
        (_, Some(set)) => fitted_factors(set, atoms),
        _ => {
            return Err(misrouted(
                "the factorised path was entered with the dense array",
            ));
        }
    };
    let correlation = correlation_fit
        .as_ref()
        .map(|set| fitted_factors(set, atoms));
    if correlation.is_some() && matches!(method, Method::Casscf | Method::Sci) {
        return Err(misrouted(&format!(
            "a {name} job was dispatched with a correlation auxiliary basis"
        )));
    }
    if !method.optimises_orbitals() {
        return evaluate_selected_factorised(
            ctx,
            engine,
            mol,
            basis,
            orbitals,
            Assembly {
                core_hamiltonian: &core_hamiltonian,
                overlap: &overlap,
                factors,
            },
            request,
            warnings,
        );
    }

    let (coefficients, shape, selection, _) =
        select(ctx, engine, mol, basis, orbitals, None, request)?;
    admit_size(
        method,
        request.controls,
        Some(&shape),
        coefficients.cols(),
        request.frozen_core,
        Some(Counts {
            mean_field: factors.vectors,
            correlation: correlation.map(|set| set.vectors),
        }),
    )?;
    let occupied = shape.space.core.len() + shape.space.active.len();
    let tolerance = reference_tolerance(&factors, occupied);
    let deviation = (factor_determinant_energy(
        ctx,
        &core_hamiltonian,
        &factors,
        orbitals.coefficients(),
        orbitals.occupation(),
    )? - orbitals.energy_electronic())
    .abs();
    if deviation.is_nan() || deviation > tolerance {
        return Err(QError::Internal {
            location: "multireference::evaluate_factorised".into(),
            message: format!(
                "the reference determinant's electronic energy in the factorised Hamiltonian \
                 differs from the SCF's {:.12} Eh by {deviation:.3e} Eh, above {tolerance:e}, so \
                 the {name} calculation would not start in the Hamiltonian the reference was \
                 converged in",
                orbitals.energy_electronic()
            ),
        });
    }
    let spin = 0.5 * f64::from(request.multiplicity.saturating_sub(1));
    let spin_squared_expected = spin * (spin + 1.0);
    let space = MultireferenceSpace {
        electrons: shape.space.electrons,
        orbitals: shape.space.active.len(),
        core_orbitals: shape.space.core.len(),
        frozen_core: request.frozen_core,
        selection,
        alpha: shape.sector.alpha,
        beta: shape.sector.beta,
    };

    let reference = casscf_factorized::Reference {
        core_hamiltonian: &core_hamiltonian,
        overlap: &overlap,
        factors,
        coefficients: &coefficients,
        electrons: orbitals.occupation().total(),
        nuclear_repulsion: nuclear,
    };
    let settings = casscf_settings(request.controls, request.frozen_core);
    let optimised = match request.controls.states.as_ref() {
        None => casscf_factorized::run(ctx, &reference, &shape.space, shape.sector, settings)?,
        Some(average) => casscf_factorized::run_state_averaged(
            ctx,
            &reference,
            &shape.space,
            shape.sector,
            average,
            settings,
        )?,
    };
    warn_spin(
        warnings,
        "CASSCF",
        optimised.spin_squared,
        spin_squared_expected,
        request.multiplicity,
    );
    let (line, second) = match method {
        Method::Nevpt2 | Method::Caspt2 => {
            let settings = mrpt::Settings {
                nevpt2: (method == Method::Nevpt2)
                    .then(|| nevpt2_settings(request.controls, request.frozen_core)),
                caspt2: (method == Method::Caspt2)
                    .then(|| caspt2_settings(request.controls, request.frozen_core)),
            };
            let perturbation_reference = mrpt_factorized::Reference {
                correlation,
                ..mrpt_factorized::Reference::from_casscf(&optimised, &reference)
            };
            // As on the dense route: always for CASPT2, whose solver record
            // goes with it, and for NEVPT2 when the job named one.
            let evaluation = match method {
                Method::Caspt2 => Some(Evaluation::Factored.name().to_owned()),
                _ => request.controls.evaluation.map(|e| e.name().to_owned()),
            };
            match optimised.state_average.as_ref() {
                None => {
                    let found =
                        mrpt_factorized::run(ctx, &optimised, &perturbation_reference, &settings)?;
                    let mut line = perturbed(method, request.controls, &found.baseline, warnings)?;
                    line.info.evaluation = evaluation;
                    line.info.solver = found.solve.as_ref().map(solve_info);
                    (Some(line), found.factorizations.correlation)
                }
                Some(states) => {
                    let found = mrpt_factorized::run_states(
                        ctx,
                        &optimised,
                        &perturbation_reference,
                        &settings,
                    )?;
                    let mut lines = Vec::with_capacity(found.len());
                    for (index, state) in found.iter().enumerate() {
                        let mut own = Vec::new();
                        let mut line =
                            perturbed(method, request.controls, &state.baseline, &mut own)?;
                        line.info.evaluation.clone_from(&evaluation);
                        line.info.solver = state.solve.as_ref().map(solve_info);
                        for warning in own {
                            warn(
                                warnings,
                                &warning.code,
                                format!("state {index}: {}", warning.message),
                            );
                        }
                        lines.push(line);
                    }
                    let correlation = found
                        .into_iter()
                        .next()
                        .and_then(|state| state.factorizations.correlation);
                    (
                        Some(averaged(
                            states,
                            &optimised.budget,
                            lines,
                            request.controls.target,
                        )?),
                        correlation,
                    )
                }
            }
        }
        _ => (None, None),
    };
    let dump = request
        .fcidump
        .then(|| {
            fcidump(
                ctx,
                &optimised.active_hamiltonian.one_body,
                &optimised.active_hamiltonian.two_body,
                optimised.active_hamiltonian.core_energy,
                nuclear,
                shape.sector,
            )
        })
        .transpose()?;
    let frame = request.operators.is_some().then(|| Frame {
        coefficients: optimised.coefficients.clone(),
        space: optimised.space.clone(),
        sector: shape.sector,
    });
    let factorization = MultireferenceFactorization {
        hamiltonian: FACTORISED_HAMILTONIAN.to_owned(),
        mean_field: factor_set(&optimised.factorization),
        correlation: second.as_ref().map(factor_set),
        reference_energy_tolerance: tolerance,
    };
    let casscf_block = factorised_casscf_info(&optimised);
    let (total, reported, budget, baseline, perturbation) = if let Some(line) = line {
        (
            line.total,
            line.reported,
            line.budget,
            line.baseline,
            Some(line.info),
        )
    } else {
        let (total, reported) = targeted(
            optimised.energy_total,
            optimised.state_average.as_deref(),
            request.controls.target,
            name,
        )?;
        (total, reported, optimised.budget, Vec::new(), None)
    };
    Ok(Outcome {
        total,
        info: MultireferenceInfo {
            pdft: None,
            uno: None,
            method: name.to_owned(),
            reported,
            space,
            spin_squared_expected,
            reference_energy_deviation: deviation,
            casscf: Some(casscf_block),
            baseline,
            perturbation,
            selected_ci: None,
            // Nothing to measure: the factors are symmetric in their pair
            // index and summed in one order, so the eight images of an
            // integral are one floating-point number.
            integral_symmetry: None,
            factorization: Some(factorization),
            // The factorised routes refuse the natural and entropy rules.
            selected_space: None,
        },
        budget,
        fcidump: dump,
        operators: None,
        orbitals: None,
        frame,
    })
}

/// The multireference calculation of a job, on its converged reference.
///
/// The one-electron Hamiltonian and the overlap are rebuilt from the
/// molecule and the basis, as the coupled-cluster path rebuilds them, so the
/// calculation is given the Hamiltonian the SCF was converged in and nothing
/// kept from an earlier stage. That is then checked: the reference
/// determinant's energy is recomputed from the active-space Hamiltonian the
/// method starts in, and a disagreement with the SCF's above
/// [`crate::coupled_cluster::REFERENCE_ENERGY_TOLERANCE`] is an internal
/// error, not a result.
///
/// # Errors
/// Everything the selection rule, [`casscf::run`], [`mrpt::run`] and
/// [`sci::run`] return, unchanged — an optimisation or a selection that does
/// not converge is a numerical failure carrying its history, never a number
/// — [`QError::InvalidInput`] for a frozen core the partition cannot hold,
/// and [`QError::Internal`] for a reference energy that is not the SCF's.
#[allow(
    clippy::too_many_arguments,
    reason = "one job's reference, integrals and request, each read once"
)]
pub(crate) fn evaluate(
    ctx: &Ctx,
    engine: MdEngine,
    mol: &Molecule,
    basis: &BasisSet,
    orbitals: Orbitals<'_>,
    integrals: Integrals<'_>,
    request: &Request<'_>,
    warnings: &mut Vec<Warning>,
) -> Result<Outcome> {
    let mut outcome = match integrals {
        Integrals::Dense(eri) => {
            evaluate_dense(ctx, engine, mol, basis, orbitals, eri, request, warnings)?
        }
        Integrals::Fitted { .. } | Integrals::Cholesky { .. } => evaluate_factorised(
            ctx, engine, mol, basis, orbitals, integrals, request, warnings,
        )?,
    };
    if let Some(wanted) = request.operators {
        let missing = |what: &str| QError::Internal {
            location: "multireference::operators".into(),
            message: format!(
                "the job asked for property operators (task.operators) and its {what} was not \
                 kept; `validate_request` requires task.fcidump with them"
            ),
        };
        let frame = outcome
            .frame
            .take()
            .ok_or_else(|| missing("orbital frame"))?;
        let dump = outcome
            .fcidump
            .as_deref()
            .ok_or_else(|| missing("FCIDUMP"))?;
        outcome.operators = Some(operators(ctx, engine, mol, basis, &frame, wanted, dump)?);
    }
    Ok(outcome)
}

/// The dense route of [`evaluate`]: the method on the exact four-index
/// array.
#[allow(
    clippy::too_many_arguments,
    reason = "one job's reference, integrals and request, each read once"
)]
fn evaluate_dense(
    ctx: &Ctx,
    engine: MdEngine,
    mol: &Molecule,
    basis: &BasisSet,
    orbitals: Orbitals<'_>,
    eri: &[f64],
    request: &Request<'_>,
    warnings: &mut Vec<Warning>,
) -> Result<Outcome> {
    let nuclear = orbitals.energy_nuclear();
    let core_hamiltonian = crate::execute::core_hamiltonian(ctx, engine, basis, mol)?;
    let begun = start(
        ctx,
        engine,
        mol,
        basis,
        orbitals,
        eri,
        &core_hamiltonian,
        request,
    )?;
    if request.method == Method::Sci {
        evaluate_selected(ctx, begun, nuclear, request, warnings)
    } else {
        let overlap = engine.one_electron(
            ctx,
            mol,
            basis,
            qemicore_ints::OneElectronOperator::Overlap,
            qemicore_ints::Derivative::Value,
        )?;
        evaluate_optimised(
            ctx,
            &core_hamiltonian,
            &overlap,
            eri,
            orbitals,
            begun,
            request,
            Some((mol, basis)),
            warnings,
        )
    }
}

/// A Hamiltonian the executor does not rebuild from the molecule: the ECP
/// routes' valence model, whose one-electron operator is the kinetic matrix
/// plus the model attraction the reference was converged in, over the
/// valence basis, with the effective-ion repulsion as the reference's
/// nuclear energy.
pub(crate) struct Supplied<'a> {
    /// The one-electron operator, AO basis.
    pub(crate) core_hamiltonian: &'a Matrix<f64>,
    /// The overlap, AO basis.
    pub(crate) overlap: &'a Matrix<f64>,
    /// The dense two-electron integrals, `nbf⁴`.
    pub(crate) eri: &'a [f64],
}

/// What a CASCI publishes among its budget's omissions: a fixed-orbital CI
/// estimates neither the correlation outside its space nor the relaxation of
/// its orbitals.
pub const CASCI_OMISSION: &str = "correlation outside the active space and the relaxation of \
    the orbitals: a CASCI in the reference's (or the selection rule's) fixed orbitals estimates \
    neither; CASSCF supplies the second, a perturbative correction the first";

/// CASSCF, NEVPT2 or CASPT2 in a supplied Hamiltonian: the dense route of
/// [`evaluate`] with the one-electron operator and the overlap given rather
/// than rebuilt, everything else — the selection, the reference check, the
/// optimisation, the perturbation theory and the blocks — shared.
///
/// The ECP routes call this; an all-electron job never does. FCIDUMP and
/// property-operator exports are not written (their doors refuse an ECP job).
///
/// # Errors
/// As [`evaluate`].
#[allow(
    clippy::too_many_arguments,
    reason = "one job's reference, Hamiltonian and request, each read once"
)]
pub(crate) fn evaluate_supplied(
    ctx: &Ctx,
    engine: MdEngine,
    mol: &Molecule,
    basis: &BasisSet,
    orbitals: Orbitals<'_>,
    hamiltonian: &Supplied<'_>,
    request: &Request<'_>,
    warnings: &mut Vec<Warning>,
) -> Result<Outcome> {
    supplied_only(request)?;
    if request.method == Method::Sci {
        return Err(QError::Internal {
            location: "multireference::evaluate_supplied".into(),
            message: "a selected CI was dispatched on a supplied Hamiltonian; the ECP routes \
                      do not offer it"
                .into(),
        });
    }
    let begun = start(
        ctx,
        engine,
        mol,
        basis,
        orbitals,
        hamiltonian.eri,
        hamiltonian.core_hamiltonian,
        request,
    )?;
    evaluate_optimised(
        ctx,
        hamiltonian.core_hamiltonian,
        hamiltonian.overlap,
        hamiltonian.eri,
        orbitals,
        begun,
        request,
        None,
        warnings,
    )
}

/// A complete-active-space CI in fixed orbitals — the reference's for a
/// window, the rule's for the other selections — in a supplied Hamiltonian:
/// the lowest state of the sector, by the dense solver CASSCF iterates
/// ([`casci::run`]). The space, the reference check and the selection are
/// [`evaluate_supplied`]'s; `request.method` is [`Method::Casscf`], whose
/// space and ceilings a CASCI shares.
///
/// The block is the multireference one with `method` and `reported` both
/// `"CASCI"`, no CASSCF record and no baseline; `⟨S²⟩` of the state is
/// checked against the multiplicity as for CASSCF ([`SPIN_WARNING`]). The
/// budget is [`CASCI_OMISSION`] alone: no numerical term is claimed for a
/// dense diagonalisation.
///
/// # Errors
/// As [`evaluate_supplied`], and [`casci::run`]'s.
#[allow(
    clippy::too_many_arguments,
    reason = "one job's reference, Hamiltonian and request, each read once"
)]
pub(crate) fn evaluate_casci(
    ctx: &Ctx,
    engine: MdEngine,
    mol: &Molecule,
    basis: &BasisSet,
    orbitals: Orbitals<'_>,
    hamiltonian: &Supplied<'_>,
    request: &Request<'_>,
    warnings: &mut Vec<Warning>,
) -> Result<Outcome> {
    supplied_only(request)?;
    if request.method != Method::Casscf {
        return Err(QError::Internal {
            location: "multireference::evaluate_casci".into(),
            message: format!(
                "a CASCI was dispatched as {}; it is sized and admitted as CASSCF",
                request.method.label()
            ),
        });
    }
    let nuclear = orbitals.energy_nuclear();
    let begun = start(
        ctx,
        engine,
        mol,
        basis,
        orbitals,
        hamiltonian.eri,
        hamiltonian.core_hamiltonian,
        request,
    )?;
    // The dense solver up to its ceiling — the bits a CASCI always had —
    // and the direct one above: a CASCI names no solver.
    let solver = request.controls.casscf.ci;
    let state = casci::lowest_with(ctx, &begun.hamiltonian, begun.shape.sector, solver)?;
    let total = state.energy + nuclear;
    let spin_squared = casci::spin_squared(
        ctx,
        begun.shape.space.active.len(),
        begun.shape.sector,
        &state,
        solver,
    )?;
    warn_spin(
        warnings,
        "CASCI",
        spin_squared,
        begun.spin_squared_expected,
        request.multiplicity,
    );
    let integral_symmetry = symmetrisation(&begun.symmetry, None, warnings);
    let mut budget = Budget::new();
    budget.omitted.push(CASCI_OMISSION.into());
    Ok(Outcome {
        total,
        info: MultireferenceInfo {
            pdft: None,
            uno: None,
            method: "CASCI".into(),
            reported: "CASCI".into(),
            space: begun.space,
            spin_squared_expected: begun.spin_squared_expected,
            reference_energy_deviation: begun.deviation,
            casscf: None,
            baseline: Vec::new(),
            perturbation: None,
            selected_ci: None,
            integral_symmetry,
            factorization: None,
            selected_space: begun.chosen.map(|orbitals| SelectedSpaceInfo {
                orbitals,
                casci_energy: Some(total),
            }),
        },
        budget,
        fcidump: None,
        operators: None,
        orbitals: None,
        frame: None,
    })
}

/// A supplied Hamiltonian writes no export: the FCIDUMP and operator doors
/// refuse an ECP job before it is routed.
fn supplied_only(request: &Request<'_>) -> Result<()> {
    if request.fcidump || request.operators.is_some() {
        return Err(QError::Internal {
            location: "multireference::evaluate_supplied".into(),
            message: "an export was requested on a supplied Hamiltonian; \
                      `validate_request` refuses task.fcidump and task.operators on an ECP job"
                .into(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(body: &str) -> JobSpec {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},{body}}}"#
        ))
        .expect("spec")
    }

    const SPACE: &str = r#""task":{"active_space":{"electrons":2,"orbitals":2}}"#;

    #[test]
    fn the_four_method_names_are_read_case_insensitively_and_nothing_else_is() {
        for (name, method) in [
            ("CASSCF", Method::Casscf),
            ("casscf", Method::Casscf),
            ("Nevpt2", Method::Nevpt2),
            ("NEVPT2", Method::Nevpt2),
            ("caspt2", Method::Caspt2),
            ("SCI", Method::Sci),
            ("sci", Method::Sci),
        ] {
            assert_eq!(Method::parse(name), Some(method), "{name}");
            assert_eq!(Method::parse(method.label()), Some(method));
        }
        for name in [
            "",
            "CAS",
            "CASCI",
            "CASSCF(2,2)",
            "SC-NEVPT2",
            "NEVPT",
            "CASPT3",
            "HCI",
            "CIPSI",
            "FCI",
            " SCI",
            "MP2",
            "RHF",
            "CCSD",
            "MRCI",
        ] {
            assert_eq!(Method::parse(name), None, "{name:?}");
        }
        assert_eq!(METHODS, ["CASSCF", "NEVPT2", "CASPT2", "SCI"]);
    }

    #[test]
    fn the_orbital_export_has_its_own_door() {
        // The orbital-optimising methods write their own orbitals on the
        // dense route; selected CI, a factorised route, a derivative and a
        // frontier name are refused by the member asked for.
        let space = r#""active_space":{"electrons":2,"orbitals":2}"#;
        for method in ["CASSCF", "NEVPT2", "CASPT2"] {
            for export in [r#""molden":true"#, r#""cubes":["density","mo:1"]"#] {
                validate_request(&spec(&format!(
                    r#""method":{{"method":"{method}"}},"task":{{{export},{space}}}"#
                )))
                .expect(method);
            }
        }
        for (body, names) in [
            (
                format!(r#""method":{{"method":"SCI"}},"task":{{"molden":true,{space}}}"#),
                "task.molden on a SCI job",
            ),
            (
                format!(
                    r#""method":{{"method":"CASSCF"}},"engine":{{"fock":"df"}},"task":{{"cubes":["density"],{space}}}"#
                ),
                "task.cubes on a factorised CASSCF job",
            ),
            (
                format!(
                    r#""method":{{"method":"NEVPT2"}},"task":{{"prop":"gradient","molden":true,{space}}}"#
                ),
                "task.molden on a NEVPT2 job with task.prop = \"gradient\"",
            ),
            (
                format!(r#""method":{{"method":"CASSCF"}},"task":{{"cubes":["lumo"],{space}}}"#),
                "the cube \"lumo\" on a CASSCF job",
            ),
        ] {
            let error = validate_request(&spec(&body)).expect_err(&body);
            assert_eq!(error.code(), "UNSUPPORTED", "{body}: {error}");
            assert!(error.to_string().contains(names), "{body}: {error}");
        }
    }

    #[test]
    fn a_job_that_names_another_method_passes_the_door_untouched() {
        // Each of these is something the door refuses beside a multireference
        // method.
        for body in [
            r#""method":{"method":"MP2","fno_threshold":1e-4}"#,
            r#""method":{"method":"RHF","functional":"PBE"},"task":{"prop":"gradient"}"#,
            r#""method":{"method":"MP2"},"engine":{"fock":"df"},"task":{"molden":true}"#,
            r#""method":{"method":"RHF"},"task":{"prop":"resource","active_space":{"electrons":2,"orbitals":2,"diagnostic":"nevpt2"}}"#,
            r#""method":{"method":"CCSD"},"task":{"target":"1 kcal/mol"}"#,
        ] {
            validate_request(&spec(body)).expect("not a multireference job");
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)] // One case per refusal at the door.
    fn every_refusal_at_the_door_is_unsupported_and_names_the_method() {
        let cases = [
            (
                r#""task":{"prop":"anharmonic","active_space":{"electrons":2,"orbitals":2}}"#,
                "task.prop = \"anharmonic\"",
            ),
            (
                r#""task":{"prop":"neb","active_space":{"electrons":2,"orbitals":2}}"#,
                "task.prop = \"neb\"",
            ),
            (
                r#""task":{"prop":"resource","active_space":{"electrons":2,"orbitals":2}}"#,
                "task.prop = \"resource\"",
            ),
            (
                r#""task":{"prop":"hyperpolarizability","active_space":{"electrons":2,"orbitals":2}}"#,
                "task.prop = \"hyperpolarizability\"",
            ),
            (
                r#""task":{"target":"5 kcal/mol","active_space":{"electrons":2,"orbitals":2}}"#,
                "task.target",
            ),
            (
                r#""task":{"charges":"hirshfeld","active_space":{"electrons":2,"orbitals":2}}"#,
                "task.charges",
            ),
            (
                r#""task":{"localize":"boys","active_space":{"electrons":2,"orbitals":2}}"#,
                "task.localize",
            ),
            (
                r#""task":{"irreps":true,"active_space":{"electrons":2,"orbitals":2}}"#,
                "task.irreps",
            ),
            (
                r#""engine":{"fock":"direct"},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
                "engine.fock = \"direct\"",
            ),
            (
                r#""engine":{"fock":"df","cholesky_threshold":1e-6},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
                "engine.fock = \"df\"",
            ),
            (
                r#""engine":{"fock":"df","auxiliary":"cc-pVDZ-RIFIT"},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
                "engine.",
            ),
            (
                r#""embedding":{"unit":"bohr","charges":[{"position":[0,0,9],"charge":1.0}]},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
                "embedding",
            ),
        ];
        // Every method runs from the factorised representations, selected CI
        // with one set of factors: a second, correlation set is refused it as
        // it is CASSCF, by field.
        for rest in [
            r#""engine":{"fock":"df"},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
            r#""engine":{"auxiliary":"def2-universal-JKFIT"},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
            r#""engine":{"cholesky_threshold":1e-6},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
            r#""engine":{"fock":"direct","cholesky_threshold":1e-6}"#,
        ] {
            for method in ["CASSCF", "NEVPT2", "CASPT2", "SCI"] {
                if method != "SCI" && !rest.contains("active_space") {
                    continue;
                }
                validate_request(&spec(&format!(
                    r#""method":{{"method":"{method}"}},{rest}"#
                )))
                .expect(rest);
            }
        }
        for method in ["CASSCF", "SCI"] {
            let error = validate_request(&spec(&format!(
                r#""method":{{"method":"{method}"}},"engine":{{"fock":"df","auxiliary_correlation":"cc-pVDZ-RIFIT"}},"task":{{"active_space":{{"electrons":2,"orbitals":2}}}}"#
            )))
            .expect_err(method);
            assert_eq!(error.code(), "INVALID_INPUT", "{method}: {error}");
            assert!(error.to_string().contains(method), "{error}");
        }
        // On either factorised route, the determinant frame and the two
        // selections that read the dense array.
        for (method, rest, names) in [
            (
                r#""method":"CASPT2","multireference":{"evaluation":"frame"}"#,
                r#""engine":{"cholesky_threshold":1e-6},"task":{"active_space":{"electrons":2,"orbitals":2}}"#,
                "frame",
            ),
            (
                r#""method":"CASSCF""#,
                r#""engine":{"fock":"df"},"task":{"active_space":{"electrons":2,"orbitals":2,"selection":"natural"}}"#,
                "natural",
            ),
            (
                r#""method":"CASSCF""#,
                r#""engine":{"cholesky_threshold":1e-6},"task":{"active_space":{"electrons":2,"orbitals":2,"selection":"entropy"}}"#,
                "entropy",
            ),
        ] {
            let error = validate_request(&spec(&format!(r#""method":{{{method}}},{rest}"#)))
                .expect_err(rest);
            assert_eq!(error.code(), "UNSUPPORTED", "{rest}: {error}");
            assert!(error.to_string().contains(names), "{rest}: {error}");
        }
        assert_eq!(
            route(&spec(
                r#""method":{"method":"CASSCF"},"engine":{"fock":"direct","cholesky_threshold":1e-6}"#
            )),
            Route::Cholesky(1e-6)
        );
        for method in ["CASSCF", "nevpt2", "CasPT2", "sci"] {
            let label = Method::parse(method).expect("method").label();
            for (rest, names) in cases {
                let error = validate_request(&spec(&format!(
                    r#""method":{{"method":"{method}"}},{rest}"#
                )))
                .expect_err(rest);
                assert_eq!(error.code(), "UNSUPPORTED", "{rest}: {error}");
                let text = error.to_string();
                assert!(text.contains("multireference"), "{text}");
                assert!(text.contains(names), "{rest}: {text}");
                assert!(text.contains(label), "{text}");
            }
            // The method block's own combinations.
            for (extra, names) in [
                (r#","functional":"PBE""#, "Kohn-Sham"),
                (r#","fno_threshold":1e-4"#, "frozen natural orbitals"),
                (r#","basis":"cc-pV[DT]Z""#, "extrapolation"),
                (r#","solvent":"cpcm","dielectric":78.4"#, "solvent"),
            ] {
                let error = validate_request(&spec(&format!(
                    r#""method":{{"method":"{method}"{extra}}},{SPACE}"#
                )))
                .expect_err(extra);
                assert_eq!(error.code(), "UNSUPPORTED", "{error}");
                let text = error.to_string();
                assert!(text.contains(names), "{text}");
                assert!(text.contains(label), "{text}");
            }
        }
    }

    #[test]
    fn the_three_orbital_methods_need_an_active_space_and_selected_ci_does_not() {
        for method in ["CASSCF", "NEVPT2", "CASPT2"] {
            let error = validate_request(&spec(&format!(r#""method":{{"method":"{method}"}}"#)))
                .expect_err("no active space");
            assert_eq!(error.code(), "INVALID_INPUT", "{error}");
            let text = error.to_string();
            assert!(text.contains("task.active_space"), "{text}");
            assert!(text.contains(method), "{text}");
        }
        validate_request(&spec(r#""method":{"method":"SCI"}"#)).expect("the full space");
        validate_request(&spec(&format!(r#""method":{{"method":"SCI"}},{SPACE}"#)))
            .expect("an active space");

        // The resource estimate's controls of the block are not read here.
        for (member, value) in [("diagnostic", "nevpt2"), ("construction", "legacy")] {
            let error = validate_request(&spec(&format!(
                r#""method":{{"method":"CASSCF"}},"task":{{"active_space":{{"electrons":2,"orbitals":2,"{member}":"{value}"}}}}"#
            )))
            .expect_err(member);
            assert_eq!(error.code(), "INVALID_INPUT", "{error}");
            assert!(
                error
                    .to_string()
                    .contains(&format!("task.active_space.{member}")),
                "{error}"
            );
        }
    }

    #[test]
    fn an_open_shell_runs_with_the_window_selection_only() {
        let open = |selection: &str| {
            JobSpec::from_json(&format!(
                r#"{{"mol":{{"geom":"O 0 0 0\nH 0 0 0.97","mult":2}},"method":{{"method":"CASSCF"}},"task":{{"active_space":{{"electrons":3,"orbitals":3{selection}}}}}}}"#
            ))
            .expect("spec")
        };
        validate_request(&open("")).expect("the default selection is the window");
        validate_request(&open(r#","selection":"Window""#)).expect("the window");
        let error = validate_request(&open(r#","selection":"natural""#)).expect_err("natural");
        assert_eq!(error.code(), "UNSUPPORTED");
        let text = error.to_string();
        assert!(
            text.contains("open-shell multireference calculation"),
            "{text}"
        );
        assert!(text.contains("CASSCF at multiplicity 2"), "{text}");
        assert!(text.contains("ROHF orbitals"), "{text}");
    }

    #[test]
    fn a_frozen_core_belongs_to_the_window_and_to_a_full_space_selection() {
        let frozen = |method: &str, task: &str| {
            spec(&format!(
                r#""method":{{"method":"{method}","frozen_core":1}}{task}"#
            ))
        };
        validate_request(&frozen("CASSCF", &format!(",{SPACE}"))).expect("a window");
        validate_request(&frozen("SCI", "")).expect("the full space");
        let error = validate_request(&frozen("SCI", &format!(",{SPACE}"))).expect_err("both");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains("method.frozen_core"), "{error}");
        let error = validate_request(&frozen(
            "NEVPT2",
            r#","task":{"active_space":{"electrons":2,"orbitals":2,"selection":"natural"}}"#,
        ))
        .expect_err("natural orbitals");
        assert_eq!(error.code(), "UNSUPPORTED");
        assert!(error.to_string().contains("NEVPT2"), "{error}");
        // "none" and zero freeze nothing and are refused nowhere.
        for none in [r#""none""#, "0"] {
            validate_request(&spec(&format!(
                r#""method":{{"method":"SCI","frozen_core":{none}}},{SPACE}"#
            )))
            .expect("nothing frozen");
        }
    }

    /// The canonical block of a job with these controls, through the door.
    fn resolve(method: &str, block: &str) -> Result<MultireferenceSpec> {
        let job = spec(&format!(
            r#""method":{{"method":"{method}","multireference":{block}}},{SPACE}"#
        ));
        validate_request(&job)?;
        let method = requested(&job).expect("method");
        controls(method, &job).map(|resolved| canonical_block(method, &resolved))
    }

    #[test]
    fn the_controls_resolve_against_the_methods_defaults_and_are_written_back() {
        let orbitals = casscf::Settings::default();
        let selected = sci::Settings::default();

        let plain = resolve("CASSCF", "{}").expect("defaults");
        assert_eq!(plain.energy_tolerance, Some(orbitals.energy_tolerance));
        assert_eq!(plain.gradient_tolerance, Some(orbitals.gradient_tolerance));
        assert_eq!(plain.max_iterations, Some(orbitals.max_iterations));
        assert_eq!((plain.contraction.as_ref(), plain.epsilon1), (None, None));

        let strong = resolve("NEVPT2", "{}").expect("defaults");
        assert_eq!(strong.contraction.as_deref(), Some("sc"));
        let partial = resolve("nevpt2", r#"{"contraction":"PC","max_iterations":9}"#)
            .expect("partially contracted");
        assert_eq!(partial.contraction.as_deref(), Some("pc"));
        assert_eq!(partial.max_iterations, Some(9));

        let unshifted = resolve("CASPT2", "{}").expect("defaults");
        assert!(unshifted.shift.is_none());
        let shifted =
            resolve("CASPT2", r#"{"shift":{"kind":"Imaginary","value":0.2}}"#).expect("a shift");
        assert_eq!(
            shifted.shift,
            Some(LevelShiftSpec {
                kind: "imaginary".into(),
                value: 0.2
            })
        );

        let heat_bath = resolve("SCI", "{}").expect("defaults");
        assert_eq!(heat_bath.epsilon1, Some(selected.epsilon_variational));
        assert_eq!(heat_bath.epsilon2, Some(selected.epsilon_perturbative));
        assert_eq!(heat_bath.criterion.as_deref(), Some("heat-bath"));
        assert_eq!(
            heat_bath.max_determinants,
            Some(selected.max_determinants as u64)
        );
        assert_eq!(heat_bath.max_external, Some(selected.max_external as u64));
        assert_eq!(heat_bath.max_iterations, Some(selected.max_iterations));
        assert!(heat_bath.energy_tolerance.is_none());
        let cipsi = resolve("SCI", r#"{"criterion":"perturbative","epsilon1":0}"#).expect("cipsi");
        assert_eq!(cipsi.criterion.as_deref(), Some("perturbative"));
        assert_eq!(cipsi.epsilon1, Some(0.0));
    }

    /// The IPEA shift and the regularisers of the diagonal denominators are
    /// CASPT2's: read against no default, written back only when they change
    /// the number, and refused by name on every other method and together
    /// with a level shift.
    #[test]
    fn the_ipea_shift_and_the_regularisers_are_caspt2s_and_written_back_only_when_set() {
        let plain = resolve("CASPT2", "{}").expect("defaults");
        assert!(plain.ipea_shift.is_none() && plain.regularizer.is_none());
        // Zero is the unmodified Hamiltonian: the member left out.
        let zero = resolve("CASPT2", r#"{"ipea_shift":0}"#).expect("zero");
        assert_eq!(zero, plain);
        let ipea = resolve("CASPT2", r#"{"ipea_shift":0.25}"#).expect("ipea");
        assert_eq!(ipea.ipea_shift, Some(0.25));
        for (kind, expected) in [
            ("imaginary_diagonal", caspt2::Regulariser::Imaginary(0.1)),
            ("Sigma1", caspt2::Regulariser::SigmaOne(0.1)),
            ("SIGMA2", caspt2::Regulariser::SigmaTwo(0.1)),
        ] {
            let block =
                format!(r#"{{"ipea_shift":0.25,"regularizer":{{"kind":"{kind}","value":0.1}}}}"#);
            let (method, resolved) = controls_of("CASPT2", &block);
            assert_eq!(resolved.regulariser, expected, "{kind}");
            assert_eq!(resolved.ipea.to_bits(), 0.25_f64.to_bits());
            let settings = caspt2_settings(&resolved, 0);
            assert_eq!(settings.regulariser, expected);
            assert_eq!(settings.ipea.to_bits(), 0.25_f64.to_bits());
            let written = canonical_block(method, &resolved);
            assert_eq!(
                written.regularizer,
                Some(RegularizerSpec {
                    kind: kind.to_ascii_lowercase(),
                    value: 0.1
                })
            );
            assert_eq!(written.ipea_shift, Some(0.25));
        }
        for (method, block, field) in [
            ("NEVPT2", r#"{"ipea_shift":0.25}"#, "ipea_shift"),
            ("CASSCF", r#"{"ipea_shift":0.25}"#, "ipea_shift"),
            ("SCI", r#"{"ipea_shift":0.25}"#, "ipea_shift"),
            (
                "NEVPT2",
                r#"{"regularizer":{"kind":"sigma2","value":0.1}}"#,
                "regularizer",
            ),
            (
                "NEVPT2",
                r#"{"multistate":"qd","states":2,"regularizer":{"kind":"sigma2","value":0.1}}"#,
                "regularizer",
            ),
            (
                "CASSCF",
                r#"{"regularizer":{"kind":"sigma1","value":0.1}}"#,
                "regularizer",
            ),
            (
                "SCI",
                r#"{"regularizer":{"kind":"sigma1","value":0.1}}"#,
                "regularizer",
            ),
            ("CASPT2", r#"{"ipea_shift":-0.1}"#, "ipea_shift"),
            (
                "CASPT2",
                r#"{"regularizer":{"kind":"imaginary","value":0.1}}"#,
                "regularizer.kind",
            ),
            (
                "CASPT2",
                r#"{"regularizer":{"kind":"sigma2","value":0}}"#,
                "regularizer.value",
            ),
            (
                "CASPT2",
                r#"{"shift":{"kind":"real","value":0.2},"regularizer":{"kind":"sigma2","value":0.1}}"#,
                "regularizer",
            ),
            ("CASPT2", r#"{"on_top":"tPBE"}"#, "on_top"),
            ("CASSCF", r#"{"pdft_lambda":0.25}"#, "pdft_lambda"),
        ] {
            let error = resolve(method, block).expect_err(block);
            assert_eq!(error.code(), "INVALID_INPUT", "{method} {block}: {error}");
            assert!(
                error
                    .to_string()
                    .contains(&format!("method.multireference.{field}")),
                "{method} {block}: {error}"
            );
        }
    }

    /// The result block states the IPEA shift and the regulariser that ran
    /// and, with a shift or a regulariser, the energy before its correction.
    #[test]
    fn a_shifted_or_regularised_result_lists_its_uncorrected_energy() {
        let (method, resolved) = controls_of(
            "CASPT2",
            r#"{"ipea_shift":0.25,"regularizer":{"kind":"sigma2","value":0.1}}"#,
        );
        let mut result = caspt2_result(caspt2::Shift::None, 0.8);
        result.ipea_shift = 0.25;
        result.regulariser = caspt2::Regulariser::SigmaTwo(0.1);
        result.shifted_correction = Some(-0.019);
        let label = result.label();
        assert_eq!(label, "CASPT2 (IPEA shift 0.25, sigma-2 0.1)");
        let baseline = baseline_of(None, Some(result));
        let mut warnings = Vec::new();
        let out = perturbed(method, &resolved, &baseline, &mut warnings).expect("block");
        assert_eq!(out.reported, label);
        assert_eq!(out.info.ipea_shift, Some(0.25));
        assert_eq!(
            out.info.regularizer,
            Some(RegularizerInfo {
                kind: "sigma2".into(),
                value: 0.1
            })
        );
        let uncorrected = out.info.uncorrected.expect("uncorrected");
        assert_eq!(uncorrected.correction.to_bits(), (-0.019_f64).to_bits());
        assert_eq!(
            uncorrected.total.to_bits(),
            (-1.0_f64 + -0.019 + baseline.energy_nuclear).to_bits()
        );
        // Without either there is nothing uncorrected to list.
        let (method, resolved) = controls_of("CASPT2", "{}");
        let clean = baseline_of(None, Some(caspt2_result(caspt2::Shift::None, 0.8)));
        let out = perturbed(method, &resolved, &clean, &mut warnings).expect("block");
        assert!(out.info.uncorrected.is_none() && out.info.regularizer.is_none());
    }

    /// A member another method reads, an unknown spelling and a value out of
    /// range are each refused by the member's name.
    #[test]
    fn a_control_that_is_not_the_methods_or_is_out_of_range_is_refused_by_name() {
        for (method, block, field) in [
            ("CASSCF", r#"{"contraction":"sc"}"#, "contraction"),
            ("CASSCF", r#"{"epsilon1":1e-4}"#, "epsilon1"),
            (
                "NEVPT2",
                r#"{"shift":{"kind":"real","value":0.3}}"#,
                "shift",
            ),
            ("CASPT2", r#"{"contraction":"pc"}"#, "contraction"),
            ("SCI", r#"{"energy_tolerance":1e-8}"#, "energy_tolerance"),
            ("SCI", r#"{"shift":{"kind":"real","value":0.3}}"#, "shift"),
            ("NEVPT2", r#"{"contraction":"ic"}"#, "contraction"),
            (
                "CASPT2",
                r#"{"shift":{"kind":"ipea","value":0.25}}"#,
                "shift.kind",
            ),
            (
                "CASPT2",
                r#"{"shift":{"kind":"real","value":0}}"#,
                "shift.value",
            ),
            (
                "CASPT2",
                r#"{"shift":{"kind":"real","value":-0.3}}"#,
                "shift.value",
            ),
            ("CASSCF", r#"{"energy_tolerance":0}"#, "energy_tolerance"),
            (
                "CASSCF",
                r#"{"gradient_tolerance":-1e-6}"#,
                "gradient_tolerance",
            ),
            ("CASSCF", r#"{"max_iterations":0}"#, "max_iterations"),
            ("SCI", r#"{"epsilon1":-1e-4}"#, "epsilon1"),
            ("SCI", r#"{"criterion":"cipsi"}"#, "criterion"),
            ("SCI", r#"{"max_determinants":0}"#, "max_determinants"),
            ("SCI", r#"{"max_determinants":1000000}"#, "max_determinants"),
            ("SCI", r#"{"max_external":0}"#, "max_external"),
        ] {
            let error = resolve(method, block).expect_err(block);
            assert_eq!(error.code(), "INVALID_INPUT", "{block}: {error}");
            assert!(
                error
                    .to_string()
                    .contains(&format!("method.multireference.{field}")),
                "{block}: {error}"
            );
        }
        // And the block itself on a method that is none of the four.
        let error = validate_request(&spec(
            r#""method":{"method":"MP2","multireference":{"contraction":"pc"}}"#,
        ))
        .expect_err("MP2 reads none of it");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(
            error.to_string().contains("method.multireference"),
            "{error}"
        );
        assert!(error.to_string().contains("MP2"), "{error}");
    }

    #[test]
    fn an_fcidump_is_refused_by_name_on_a_job_with_no_active_space_hamiltonian() {
        for body in [
            r#""task":{"fcidump":true}"#,
            r#""method":{"method":"MP2"},"task":{"fcidump":true}"#,
            r#""method":{"method":"CCSD"},"task":{"fcidump":true}"#,
            r#""task":{"fcidump":true,"prop":"resource"}"#,
            r#""task":{"fcidump":true,"prop":"gradient"}"#,
            r#""task":{"fcidump":true,"prop":"dynamics","active_space":{"electrons":2,"orbitals":2}}"#,
            r#""task":{"fcidump":true,"prop":"resource","active_space":{"electrons":2,"orbitals":2}},"engine":{"cholesky_threshold":1e-6}"#,
            r#""method":{"method":"X2C-RHF"},"task":{"fcidump":true,"prop":"resource","active_space":{"electrons":2,"orbitals":2}}"#,
        ] {
            let error = validate_request(&spec(body)).expect_err(body);
            assert_eq!(error.code(), "UNSUPPORTED", "{body}: {error}");
            assert!(
                error.to_string().contains("task.fcidump"),
                "{body}: {error}"
            );
        }
        for body in [
            r#""task":{"fcidump":true,"prop":"resource","active_space":{"electrons":2,"orbitals":2}}"#,
            r#""method":{"method":"CASSCF"},"task":{"fcidump":true,"active_space":{"electrons":2,"orbitals":2}}"#,
            r#""method":{"method":"SCI"},"task":{"fcidump":true}"#,
        ] {
            validate_request(&spec(body)).expect(body);
        }
    }

    fn closed(pairs: usize) -> Occupation {
        Occupation {
            alpha: pairs,
            beta: pairs,
        }
    }

    fn settings(selection: &'static str, electrons: usize, orbitals: usize) -> ActiveSpaceSettings {
        ActiveSpaceSettings {
            hermitian: false,
            enclosed: false,
            correlated: false,
            electrons,
            orbitals,
            selection,
            avas: None,
            entropy: None,
            uno: None,
            picked: None,
        }
    }

    #[test]
    fn the_planned_shape_is_the_window_the_full_space_or_the_runs_to_decide() {
        // Water in a 13-function basis: five pairs.
        let window = settings("window", 4, 4);
        let shape = planned_shape(Some(&window), 13, closed(5), 1)
            .expect("shape")
            .expect("fixed by the request");
        assert_eq!(shape.space.core, [0, 1, 2]);
        assert_eq!(shape.space.active, [3, 4, 5, 6]);
        assert_eq!(shape.sector, Sector { alpha: 2, beta: 2 });
        let natural = settings("natural", 4, 4);
        assert_eq!(
            planned_shape(Some(&natural), 13, closed(5), 0).expect("shape"),
            Some(Shape {
                space: shape.space.clone(),
                sector: shape.sector
            })
        );
        for decided_by_the_run in ["avas", "entropy"] {
            let rule = settings(decided_by_the_run, 0, 0);
            assert_eq!(
                planned_shape(Some(&rule), 13, closed(5), 0).expect("shape"),
                None
            );
        }
        // A triplet: two singly occupied orbitals, both active.
        let triplet = Occupation { alpha: 6, beta: 4 };
        let shape = planned_shape(Some(&settings("window", 4, 4)), 13, triplet, 0)
            .expect("shape")
            .expect("fixed");
        assert_eq!(shape.space.core, [0, 1, 2]);
        assert_eq!(shape.sector, Sector { alpha: 3, beta: 1 });
        let error = planned_shape(Some(&settings("window", 3, 4)), 13, triplet, 0)
            .expect_err("an odd remainder");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains("task.active_space"), "{error}");
        // The full space of a selected CI, above a frozen core.
        let full = planned_shape(None, 13, closed(5), 1)
            .expect("shape")
            .expect("fixed");
        assert_eq!(full.space.core, [0]);
        assert_eq!(full.space.active.len(), 12);
        assert_eq!(full.space.electrons, 8);
        assert_eq!(full.sector, Sector { alpha: 4, beta: 4 });
        // More frozen orbitals than the partition has core.
        for (active, frozen) in [(Some(&window), 4), (None, 6)] {
            let error = planned_shape(active, 13, closed(5), frozen).expect_err("too many");
            assert_eq!(error.code(), "INVALID_INPUT");
            assert!(error.to_string().contains("method.frozen_core"), "{error}");
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one ceiling after another, each with the shape that meets it"
    )]
    fn every_ceiling_is_the_methods_own_and_is_refused_by_name() {
        let defaults =
            controls(Method::Casscf, &spec(r#""method":{"method":"CASSCF"}"#)).expect("controls");
        let shape = |electrons: usize, orbitals: usize, functions: usize, pairs: usize| {
            planned_shape(
                Some(&settings("window", electrons, orbitals)),
                functions,
                closed(pairs),
                0,
            )
            .expect("shape")
            .expect("fixed")
        };
        // Within every ceiling.
        let small = shape(4, 4, 13, 5);
        for method in [Method::Casscf, Method::Nevpt2, Method::Caspt2, Method::Sci] {
            admit_size(method, &defaults, Some(&small), 13, 0, None).expect("fits");
            assert!(
                workspace_bytes(method, &defaults, Some(&small), 13, 0, None).expect("bytes") > 0
            );
            assert_eq!(
                workspace_bytes(method, &defaults, None, 13, 0, None).expect("bytes"),
                0
            );
        }
        // The dense determinant ceiling: CAS(10,10) is 63504 determinants.
        // CASSCF passes it to the direct solver unless the job names the
        // dense one; the perturbation theories are held to it.
        let wide = shape(10, 10, 24, 5);
        admit_size(Method::Casscf, &defaults, Some(&wide), 24, 0, None).expect("direct");
        let direct = workspace_bytes(Method::Casscf, &defaults, Some(&wide), 24, 0, None)
            .expect("direct bytes");
        assert_eq!(
            direct,
            casscf::workspace_bytes_with(24, 24, 0, 10, 0, wide.sector, 1, casci::Solver::Auto)
                .expect("bytes")
        );
        // Ten vectors of 63504 determinants, not a 63504² matrix.
        assert!(direct < 1 << 30, "{direct}");
        let dense = controls(
            Method::Casscf,
            &spec(r#""method":{"method":"CASSCF","multireference":{"ci_solver":"dense"}}"#),
        )
        .expect("controls");
        for (method, resolved, named) in [
            (Method::Casscf, &dense, "ci_solver = \"dense\""),
            (Method::Nevpt2, &defaults, "explicit vectors"),
            (Method::Caspt2, &defaults, "explicit vectors"),
        ] {
            let error = admit_size(method, resolved, Some(&wide), 24, 0, None).expect_err("dense");
            assert_eq!(error.code(), "UNSUPPORTED");
            let text = error.to_string();
            assert!(text.contains(method.label()), "{text}");
            assert!(text.contains("63504 determinants"), "{text}");
            assert!(text.contains(named), "{text}");
            assert!(
                text.contains(&format!("{} determinants", casci::MAX_DETERMINANTS)),
                "{text}"
            );
        }
        // Selected CI is not bound by it, and is bound by its word.
        admit_size(Method::Sci, &defaults, Some(&wide), 24, 0, None).expect("selected");
        let full = planned_shape(None, 40, closed(5), 1)
            .expect("shape")
            .expect("fixed");
        let error = admit_size(Method::Sci, &defaults, Some(&full), 40, 1, None).expect_err("39");
        assert_eq!(error.code(), "UNSUPPORTED");
        let text = error.to_string();
        assert!(
            text.contains("selected CI (SCI) over 39 orbitals"),
            "{text}"
        );
        assert!(
            text.contains(&format!("at most {}", sci::MAX_ORBITALS)),
            "{text}"
        );
        // Neither perturbation theory is bound by the determinant frame's
        // word: both are bounded by memory, and by CASSCF's ceiling above.
        let over = mrpt::FRAME_ORBITALS + 1;
        let large = shape(4, 4, 60, 5);
        for method in [Method::Nevpt2, Method::Caspt2, Method::Casscf] {
            admit_size(method, &defaults, None, over, 0, None).expect("33 orbitals");
            admit_size(method, &defaults, Some(&large), 60, 0, None).expect("60 orbitals");
            assert!(
                workspace_bytes(method, &defaults, Some(&large), 60, 0, None).expect("bytes") > 0
            );
            let error = admit_size(method, &defaults, None, casscf::MAX_ORBITALS + 1, 0, None)
                .expect_err("129 orbitals");
            assert_eq!(error.code(), "UNSUPPORTED");
            assert!(error.to_string().contains(method.label()), "{error}");
        }
        // The frame, asked for by name, keeps its word.
        let framed = Controls {
            evaluation: Some(Evaluation::Frame),
            ..defaults.clone()
        };
        for method in [Method::Nevpt2, Method::Caspt2] {
            let error = admit_size(method, &framed, None, over, 0, None).expect_err("33 orbitals");
            assert_eq!(error.code(), "UNSUPPORTED");
            let text = error.to_string();
            assert!(text.contains(method.label()), "{text}");
            assert!(
                text.contains(&format!(
                    "over {over} orbitals with method.multireference.evaluation = \"frame\""
                )),
                "{text}"
            );
            assert!(
                text.contains(&format!("at most {}", mrpt::FRAME_ORBITALS)),
                "{text}"
            );
            admit_size(method, &framed, None, mrpt::FRAME_ORBITALS, 0, None).expect("at the word");
        }
        admit_size(Method::Casscf, &framed, None, over, 0, None)
            .expect("CASSCF reads no evaluation");
        // CASSCF's own orbital and rotation ceilings.
        let error = admit_size(
            Method::Casscf,
            &defaults,
            None,
            casscf::MAX_ORBITALS + 1,
            0,
            None,
        )
        .expect_err("129 orbitals");
        assert_eq!(error.code(), "UNSUPPORTED");
        assert!(error.to_string().contains("CASSCF"), "{error}");
        let many = shape(2, 2, 120, 30);
        let error =
            admit_size(Method::Casscf, &defaults, Some(&many), 120, 0, None).expect_err("r");
        assert_eq!(error.code(), "UNSUPPORTED");
        let text = error.to_string();
        assert!(text.contains("orbital rotations"), "{text}");
        assert!(
            text.contains(&format!("at most {}", casscf::MAX_ROTATIONS)),
            "{text}"
        );
        // The factorised CASSCF applies its Hessian to vectors: the same
        // shape is admitted on its own workspace.
        admit_size(
            Method::Casscf,
            &defaults,
            Some(&many),
            120,
            0,
            Some(Counts {
                mean_field: 480,
                correlation: None,
            }),
        )
        .expect("factorised: no rotation ceiling");
    }

    #[test]
    fn the_planned_workspace_is_the_methods_own_reservation() {
        let defaults =
            controls(Method::Nevpt2, &spec(r#""method":{"method":"NEVPT2"}"#)).expect("controls");
        let shape = planned_shape(Some(&settings("window", 4, 4)), 13, closed(5), 1)
            .expect("shape")
            .expect("fixed");
        let optimisation = casscf::workspace_bytes(13, 13, 3, 4, 1, shape.sector).expect("bytes");
        assert_eq!(
            workspace_bytes(Method::Casscf, &defaults, Some(&shape), 13, 1, None).expect("bytes"),
            optimisation
        );
        let second_order = nevpt2::workspace_bytes(
            13,
            &shape.space,
            shape.sector,
            &nevpt2::Settings {
                frozen_core: 1,
                ..nevpt2::Settings::default()
            },
        )
        .expect("bytes");
        assert_eq!(
            workspace_bytes(Method::Nevpt2, &defaults, Some(&shape), 13, 1, None).expect("bytes"),
            optimisation.max(second_order)
        );
        // Selected CI: the Hamiltonian it is given and the method's own
        // worst case for the selection.
        assert_eq!(
            workspace_bytes(Method::Sci, &defaults, Some(&shape), 13, 1, None).expect("bytes"),
            8 * (7_u64.pow(4) + 4_u64.pow(4))
                + sci::workspace_bytes(4, shape.sector, &defaults.sci).expect("bound")
        );
    }

    #[test]
    fn the_cost_statement_names_the_scaling_and_quotes_no_number_of_seconds() {
        let shape = planned_shape(Some(&settings("window", 4, 4)), 13, closed(5), 0)
            .expect("shape")
            .expect("fixed");
        let text = cost_unknown(Method::Caspt2, Some(&shape), 13, None, casci::Solver::Auto);
        assert!(
            text.contains("no timing model covers the multireference methods"),
            "{text}"
        );
        assert!(text.contains("for CASPT2"), "{text}");
        assert!(text.contains("n⁴ integrals (n⁵ operations)"), "{text}");
        assert!(text.contains("M³"), "{text}");
        assert!(
            text.contains("n = 13 orbitals, m = 4 active and D = 36 determinants"),
            "{text}"
        );
        let selected = cost_unknown(Method::Sci, None, 13, None, casci::Solver::Auto);
        assert!(selected.contains("D_sel²/2"), "{selected}");
        assert!(
            selected.contains("the converged reference decides"),
            "{selected}"
        );
        assert!(!selected.contains("n⁵"), "{selected}");
    }

    /// A baseline as [`mrpt::run`] lays it out, with the numbers a test
    /// chooses: a CASSCF line and one theory on it.
    fn baseline_of(
        nevpt2: Option<mrpt::Nevpt2Result>,
        caspt2: Option<mrpt::Caspt2Result>,
    ) -> mrpt::Baseline {
        let mut entries = vec![mrpt::Entry {
            method: "CASSCF".into(),
            energy_total: -1.0,
            correction: 0.0,
            budget: Budget::new(),
        }];
        if let Some(result) = nevpt2.as_ref() {
            let variants = [
                ("SC-NEVPT2", Some(&result.strongly_contracted)),
                ("PC-NEVPT2", result.partially_contracted.as_ref()),
                ("uncontracted NEVPT2", result.uncontracted.as_ref()),
            ];
            for (label, variant) in variants {
                if let Some(variant) = variant {
                    entries.push(mrpt::Entry {
                        method: label.into(),
                        energy_total: variant.total,
                        correction: variant.correction,
                        budget: Budget::new(),
                    });
                }
            }
        }
        if let Some(result) = caspt2.as_ref() {
            entries.push(mrpt::Entry {
                method: result.label(),
                energy_total: result.total,
                correction: result.correction,
                budget: result.budget.clone(),
            });
        }
        mrpt::Baseline {
            energy_nuclear: 0.0,
            entries,
            nevpt2,
            caspt2,
        }
    }

    fn variant(correction: f64, smallest_denominator: f64) -> nevpt2::Variant {
        let mut classes = [0.0; 8];
        classes[mrpt::Class::External.index()] = correction;
        nevpt2::Variant {
            correction,
            total: -1.0 + correction,
            classes,
            smallest_denominator: Some(smallest_denominator),
            first_order_norm: 0.02,
            reference_weight: 1.0 / 1.02,
        }
    }

    fn nevpt2_result(strong: f64, partial: Option<f64>) -> mrpt::Nevpt2Result {
        mrpt::Nevpt2Result {
            reference_energy: -1.0,
            strongly_contracted: variant(-0.010, strong),
            partially_contracted: partial.map(|gap| variant(-0.011, gap)),
            uncontracted: None,
            frozen_core: 0,
            perturbers: 3,
            contracted_functions: 0,
            discarded_functions: 0,
            support: 12,
            reference_residual_norm: 1e-12,
            rotation: Matrix::zeros(1, 1),
            budget: Budget::new(),
        }
    }

    fn caspt2_result(shift: caspt2::Shift, smallest: f64) -> mrpt::Caspt2Result {
        let mut classes = [0.0; 8];
        classes[mrpt::Class::External.index()] = -0.02;
        mrpt::Caspt2Result {
            reference_energy: -1.0,
            zeroth_order_energy: -0.7,
            correction: -0.02,
            total: -1.02,
            classes,
            shift,
            shifted_correction: None,
            regulariser: caspt2::Regulariser::None,
            ipea_shift: 0.0,
            smallest_denominator: Some(smallest),
            small_denominators: if smallest < mrpt::SMALL_DENOMINATOR {
                vec![caspt2::Denominator {
                    value: smallest,
                    contribution: -0.015,
                    class: mrpt::Class::External,
                }]
            } else {
                Vec::new()
            },
            first_order_norm: 0.3,
            reference_weight: 1.0 / 1.3,
            functions: 4,
            retained: 4,
            discarded: 0,
            overlap_threshold: mrpt::OVERLAP_THRESHOLD,
            frozen_core: 0,
            support: 12,
            reference_residual_norm: 1e-12,
            budget: Budget::new(),
        }
    }

    fn controls_of(method: &str, block: &str) -> (Method, Controls) {
        let job = spec(&format!(
            r#""method":{{"method":"{method}","multireference":{block}}},{SPACE}"#
        ));
        let method = requested(&job).expect("method");
        (method, controls(method, &job).expect("controls"))
    }

    #[test]
    fn a_caspt2_denominator_under_the_threshold_is_an_intruder_warning_with_its_list() {
        // A healthy calculation: no warning, the shift and the IPEA shift
        // stated, the line reported under the method's own label.
        let (method, resolved) = controls_of("CASPT2", "{}");
        let mut warnings = Vec::new();
        let clean = baseline_of(None, Some(caspt2_result(caspt2::Shift::None, 0.8)));
        let out = perturbed(method, &resolved, &clean, &mut warnings).expect("block");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(out.reported, "CASPT2");
        assert_eq!(out.total.to_bits(), (-1.02_f64).to_bits());
        assert_eq!(out.info.ipea_shift, Some(0.0));
        assert_eq!(
            out.info.shift,
            Some(LevelShiftInfo {
                kind: "none".into(),
                value: 0.0
            })
        );
        assert!(out.info.contraction.is_none());
        assert!(out.info.small_denominators.is_empty());
        assert_eq!(out.baseline.len(), 2);
        assert_eq!(out.baseline[1].smallest_denominator, Some(0.8));
        assert_eq!(out.baseline[1].classes.len(), 8);
        assert_eq!(out.baseline[1].classes[6].class, "V(-1)_a");
        assert_eq!(
            out.baseline[1].classes[6].energy.to_bits(),
            (-0.02_f64).to_bits()
        );

        // An intruder, with and without a shift: warned about either way,
        // because the denominators reported are the unshifted ones.
        for (block, shift, said) in [
            ("{}", caspt2::Shift::None, "no level shift"),
            (
                r#"{"shift":{"kind":"real","value":0.3}}"#,
                caspt2::Shift::Real(0.3),
                "the real shift of 0.3 Eh",
            ),
            (
                r#"{"shift":{"kind":"imaginary","value":0.2}}"#,
                caspt2::Shift::Imaginary(0.2),
                "the imaginary shift of 0.2 Eh",
            ),
        ] {
            let (method, resolved) = controls_of("CASPT2", block);
            let mut warnings = Vec::new();
            let intruded = baseline_of(None, Some(caspt2_result(shift, 0.04)));
            let out = perturbed(method, &resolved, &intruded, &mut warnings).expect("block");
            assert_eq!(warnings.len(), 1, "{warnings:?}");
            assert_eq!(warnings[0].code, INTRUDER_WARNING);
            assert_eq!(warnings[0].code, "CASPT2_INTRUDER");
            assert_eq!(warnings[0].stage, "corr");
            assert_eq!(warnings[0].severity, Severity::Warning);
            assert!(
                warnings[0].message.contains("4.0000e-2"),
                "{}",
                warnings[0].message
            );
            assert!(
                warnings[0].message.contains(said),
                "{}",
                warnings[0].message
            );
            assert!(
                warnings[0].message.contains("IPEA"),
                "{}",
                warnings[0].message
            );
            assert_eq!(out.info.small_denominators.len(), 1);
            assert_eq!(out.info.small_denominators[0].class, "V(-1)_a");
            assert_eq!(
                out.info.small_denominator_threshold.to_bits(),
                mrpt::SMALL_DENOMINATOR.to_bits()
            );
            assert_eq!(out.reported, intruded.entries[1].method);
        }
    }

    #[test]
    fn a_nevpt2_denominator_under_the_threshold_is_warned_about_in_any_contraction() {
        let (method, strong) = controls_of("NEVPT2", "{}");
        let mut warnings = Vec::new();
        let clean = baseline_of(Some(nevpt2_result(0.6, None)), None);
        let out = perturbed(method, &strong, &clean, &mut warnings).expect("block");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(out.reported, "SC-NEVPT2");
        assert_eq!(out.info.contraction.as_deref(), Some("sc"));
        assert!(out.info.shift.is_none() && out.info.ipea_shift.is_none());

        let small = baseline_of(Some(nevpt2_result(0.07, None)), None);
        perturbed(method, &strong, &small, &mut warnings).expect("block");
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].code, "NEVPT2_SMALL_DENOMINATOR");
        assert!(
            warnings[0].message.contains("7.0000e-2"),
            "{}",
            warnings[0].message
        );

        // The partially contracted line is the one reported, and a small
        // denominator in it is seen although the strongly contracted one is
        // not small.
        let (method, partial) = controls_of("NEVPT2", r#"{"contraction":"pc"}"#);
        let mut warnings = Vec::new();
        let mixed = baseline_of(Some(nevpt2_result(0.6, Some(0.05))), None);
        let out = perturbed(method, &partial, &mixed, &mut warnings).expect("block");
        assert_eq!(out.reported, "PC-NEVPT2");
        assert_eq!(out.total.to_bits(), (-1.011_f64).to_bits());
        assert_eq!(out.baseline.len(), 3);
        assert_eq!(warnings.len(), 1);
        assert!(
            warnings[0].message.contains("5.0000e-2"),
            "{}",
            warnings[0].message
        );
        // A contraction the baseline does not carry is an internal error,
        // not a silently different line.
        let error = perturbed(method, &partial, &clean, &mut warnings)
            .err()
            .expect("no PC line");
        assert_eq!(error.code(), "INTERNAL");
    }

    #[test]
    fn states_below_and_a_spin_other_than_the_one_asked_for_are_warned_about() {
        let mut warnings = Vec::new();
        warn_states_below(&mut warnings, &[]);
        assert!(warnings.is_empty());
        warn_states_below(&mut warnings, &[-75.1, -75.3]);
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].code, "SCI_STATES_BELOW");
        assert!(
            warnings[0].message.contains("2 states"),
            "{}",
            warnings[0].message
        );
        assert!(
            warnings[0].message.contains("-75.3000000000"),
            "{}",
            warnings[0].message
        );

        let mut warnings = Vec::new();
        // Within the tolerance, at it, and beyond it.
        warn_spin(&mut warnings, "SCI", 0.05, 0.0, 1);
        warn_spin(&mut warnings, "SCI", SPIN_TOLERANCE, 0.0, 1);
        warn_spin(&mut warnings, "CASSCF", 0.75, 0.75, 2);
        assert!(warnings.is_empty(), "{warnings:?}");
        warn_spin(&mut warnings, "CASSCF", 2.0, 0.0, 1);
        warn_spin(&mut warnings, "SCI", f64::NAN, 0.0, 1);
        assert_eq!(warnings.len(), 2);
        assert!(
            warnings
                .iter()
                .all(|w| w.code == "MULTIREFERENCE_SPIN_STATE")
        );
        assert!(
            warnings[0]
                .message
                .contains("<S^2> = 2.0000 against 0.0000")
        );
        assert!(warnings[0].message.contains("multiplicity 1"));
    }

    #[test]
    fn a_determinant_is_spelled_one_character_per_orbital_and_its_energy_is_slaters() {
        // Bits 2t (alpha) and 2t + 1 (beta) of orbital t.
        assert_eq!(occupation_string(0b00_10_01_11, 4), "2ab0");
        assert_eq!(occupation_string(0b11, 2), "20");
        // Two orbitals, h = diag(-1, -0.5), (00|00) = 0.6, (00|11) = 0.4,
        // (01|10) = 0.1, and a core energy of 2.
        let mut one_body = Matrix::zeros(2, 2);
        one_body.set(0, 0, -1.0);
        one_body.set(1, 1, -0.5);
        let mut two_body = vec![0.0; 16];
        let mut set = |p: usize, q: usize, r: usize, s: usize, value: f64| {
            two_body[((p * 2 + q) * 2 + r) * 2 + s] = value;
        };
        set(0, 0, 0, 0, 0.6);
        set(1, 1, 1, 1, 0.5);
        for (p, q, r, s) in [(0, 0, 1, 1), (1, 1, 0, 0)] {
            set(p, q, r, s, 0.4);
        }
        for (p, q, r, s) in [(0, 1, 1, 0), (1, 0, 0, 1), (0, 1, 0, 1), (1, 0, 1, 0)] {
            set(p, q, r, s, 0.1);
        }
        let h = ActiveHamiltonian {
            one_body,
            two_body,
            core_energy: 2.0,
        };
        // Closed shell in orbital 0: 2h + J.
        let closed = determinant_energy(&h, Sector { alpha: 1, beta: 1 });
        assert!((closed - (2.0 - 2.0 + 0.6)).abs() < 1e-15, "{closed}");
        // High-spin pair: h_0 + h_1 + J_01 - K_01.
        let triplet = determinant_energy(&h, Sector { alpha: 2, beta: 0 });
        assert!(
            (triplet - (2.0 - 1.5 + 0.4 - 0.1)).abs() < 1e-15,
            "{triplet}"
        );
        // One electron: no two-electron energy at all.
        let single = determinant_energy(&h, Sector { alpha: 1, beta: 0 });
        assert!((single - 1.0).abs() < 1e-15, "{single}");
    }
}
