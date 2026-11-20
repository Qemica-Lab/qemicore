//! PNO-LCCSD(T) in projected-atomic-orbital domains, with dipole pair
//! screening, sparse maps, domain-local density fitting and `(T0)` in triple
//! natural orbitals: the pair-natural-orbital model of [`super`] with the
//! machinery that makes its cost a function of the domains.
//!
//! # What this adds to the model
//!
//! Solved through the common virtual basis, the local equations cost per
//! iteration what the canonical ones cost. Here:
//!
//! 1. **PAO domains**. Each localised orbital gets the atoms on which its
//!    Mulliken population is at least `T_CutMKN` — or, through
//!    [`run_with_criterion`] and [`run_local_fit_with_criterion`], the atoms
//!    carrying a PAO whose differential overlap with it, integrated on a DFT
//!    grid, is at least `T_CutDO` ([`DomainCriterion`]); a pair gets the
//!    union. The pair's semicanonical first-order amplitudes are built in the
//!    orthonormalised PAOs of its domain, and its natural orbitals from them —
//!    never in the full virtual space.
//! 2. **Dipole pair screening**. A pair whose orbital domains share no atom
//!    and whose dipole estimate is below `T_CutDistant` gets no domain, no
//!    amplitudes and no integrals: it enters with the estimate, and the
//!    estimates of all such pairs are an entry of the truncation account.
//! 3. **Sparse maps**. Which orbitals touch which pair space, which orbitals
//!    are neighbours and which spaces couple are decided by shared atoms; the
//!    projected CCSD residual reads only what the maps admit, so one
//!    evaluation is a sum over pairs of products of matrices of the
//!    pair-space and domain sizes.
//! 4. **Domain-local density fitting** ([`run_local_fit`]). From the raw
//!    three-centre integrals `(μν|P)` and the metric, every residual, pair
//!    construction and triple is fitted over the auxiliary functions on its
//!    own *fitting domain* — for a residual, the atoms of its own space and
//!    of the domains of the orbitals touching it; for a pair's construction,
//!    its probe domain; for a triple, its domain and those of the orbitals
//!    paired with it — with the orbitals and PAOs truncated to the basis
//!    functions there. No global factor array exists on this path;
//!    a pair costs what its fitting domain costs.
//! 5. **`(T0)` or `(T1)` in triple natural orbitals** built in the union of
//!    the three pair domains, each triple in its own fitting context; `(T1)`
//!    then solves the occupied Fock coupling between triples, carried between
//!    their spaces by overlaps in the PAO metric.
//!
//! [`run`] takes global factors ([`crate::cc::factorized`]): items 1–3 and 5
//! with every product over all `N` vectors, and canonical triples besides.
//! With every threshold zero — every atom in every domain and every fitting
//! domain, no pair screened, every pair strong, no natural orbital dropped —
//! every map admits everything and the calculation is the projected
//! equations of the model exactly: [`run`] equals canonical factorised
//! CCSD(T) on the same factors, and [`run_local_fit`] equals [`run`] on the
//! global fit of the same integrals. Both are tested.
//!
//! # What it still lacks
//!
//! - The Coulomb potential of distant singles, the exchange between orbitals
//!   whose domains share no atom, and the parts of orbitals outside a fitting
//!   domain are neglected (the sparse-map rules); exact only in the
//!   complete-domain limit, and not separately accounted.
//! - The raw three-centre integrals are an input of `nbf²·N_aux` doubles,
//!   computed by the caller at `O(nbf²·N_aux)`; nothing here screens them.
//! - `(T0)` neglects the occupied Fock coupling between triples; `(T1)`
//!   solves it, holding every triple's amplitudes at once (admitted against
//!   the budget). Neither has ORCA's thresholds or triple selection, and
//!   neither is claimed equal to ORCA's; `tests/pno_orca_comparison.rs`
//!   measures the gap against reference energies supplied from outside the
//!   repository.
//! - The domain error is reported, not corrected: by default as the change
//!   on enlarging every pair domain to the atoms at `DOMAIN_PROBE_FACTOR`
//!   times the criterion's threshold (a local probe, not a bound), on request
//!   as the semicanonical energy missed against the whole virtual space
//!   (`O(N·v²)` per pair).
//! - Under the differential-overlap criterion the domains are whole atoms
//!   (an atom joins when any of its PAOs passes), and the fitting domains
//!   follow the PAO domains as they always do here: there is no separate
//!   Mulliken-selected fitting domain of the kind ORCA's `TCutMKN` controls.
//!
//! # The energy
//!
//! ```text
//! E_corr = E_CCSD[strong, PNO] + E_LMP2[weak, domain] + E_dip[distant] + ΔE_PNO + E_(T)
//! ΔE_PNO = E_LMP2[all unscreened pairs in their domains]
//!        − E_LMP2[strong pairs in their natural orbitals, weak in their domains]
//! ```
//!
//! Local MP2 is solved twice in pair spaces, coupled through the occupied
//! Fock block, so `ΔE_PNO` is the exact second-order natural-orbital
//! correction *relative to the domains*: with complete domains and no
//! screening it is the correction relative to the whole virtual space.
//! `T_CutPairs` is compared with each pair's
//! semicanonical MP2 energy in its domain, computed before any equation is
//! solved.
//!
//! # Determinism
//!
//! Orbitals, pairs, triples, spaces and contexts are processed one per task
//! and collected in index order; every sum across tasks is serial.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;

use super::super::ccsd::{self, Iteration};
use super::super::factorized::{
    self as factorised, Dimensions, Factorization, FactorizationKind, Reference,
};
use super::super::system::{self, Shape};
use super::super::{CANONICAL_TOLERANCE, ORTHONORMALITY_TOLERANCE};
use super::{
    Evidence, Localization, LocalizationReport, PNO_RESIDUAL_FRACTION, PnoSettings, Preset,
    TRIPLES_TRUNCATION_FACTOR, Triples, TriplesReport, WEAK_PAIR_FRACTION, check_settings,
    localised_orbitals,
};
use crate::mp2::RI_ERROR_PER_ATOM;

mod differential;
mod fit;
mod integrals;
mod linear;
mod lmp2;
mod paos;
mod pipeline;
mod residual;
mod screening;
mod triples;

pub use differential::{
    DomainCriterion, DomainCriterionKind, DomainCriterionReport, GRID_NORM_TOLERANCE, POINT_CHUNK,
    QuadratureGrid, differential_overlap,
};
pub use paos::PAO_NORM_FLOOR;

use fit::{GlobalFit, LocalFit};
use linear::Flops;

/// Default `T_CutMKN`: the smallest Mulliken population of a localised
/// orbital on an atom for the atom to be in the orbital's domain. A native
/// choice.
pub const DEFAULT_CUT_MULLIKEN: f64 = 1e-3;

/// `T_CutDO` of the named threshold sets, for [`DomainCriterion::DifferentialOverlap`]:
/// the values Liakos, Sparta, Kesharwani, Martin and Neese published for the
/// settings of the same names. Only the number is taken; the atom
/// granularity and the grid quadrature here are native, so the domains are
/// not claimed equal to that paper's.
#[must_use]
pub const fn default_cut_differential_overlap(preset: Preset) -> f64 {
    match preset {
        Preset::Loose => 2e-2,
        Preset::Normal => 1e-2,
        Preset::Tight => 5e-3,
    }
}

/// Default `T_CutOrth`: eigenvalues of a domain's normalised PAO metric at or
/// below it are dropped. A native choice, far below the smallest overlap
/// eigenvalue of the basis sets the tests use.
pub const DEFAULT_CUT_ORTHOGONAL: f64 = 1e-7;

/// Default `T_CutDistant`, in Hartree: a pair whose orbital domains share no
/// atom and whose dipole estimate is smaller in magnitude enters with the
/// estimate alone. A native choice.
pub const DEFAULT_CUT_DISTANT: f64 = 1e-6;

/// Fraction of the distant pairs' summed dipole estimate budgeted as its
/// error. A heuristic, labelled as one: the estimate is the leading term of
/// a multipole expansion of the semicanonical energy, which itself leaves out
/// the coupling of pairs.
pub const DISTANT_PAIR_FRACTION: f64 = 1.0;

/// The domain probe's Mulliken threshold, as a fraction of `T_CutMKN`: each
/// unscreened pair's semicanonical energy is also computed in the domain of
/// the atoms at `DOMAIN_PROBE_FACTOR · T_CutMKN`, and the change is the
/// account's domain entry unless the full-space measurement is asked for. A
/// native choice.
pub const DOMAIN_PROBE_FACTOR: f64 = 0.1;

/// What localisation already needs, and what the domains and the screening
/// need besides.
#[derive(Debug, Clone, Copy)]
pub struct LocalData<'a> {
    /// For each basis function, the index of the atom it sits on.
    pub atom_of_function: &'a [usize],
    /// The dipole integrals `⟨μ|x|ν⟩`, `⟨μ|y|ν⟩`, `⟨μ|z|ν⟩`, each
    /// `nbf × nbf` and symmetric; the origin does not matter.
    pub dipole: [&'a Matrix<f64>; 3],
}

/// A closed-shell reference with its two-electron integrals as raw
/// three-centre integrals and a metric, for domain-local fitting
/// ([`run_local_fit`]).
///
/// The mean field is asserted canonical with `orbital_energies`, as
/// [`crate::cc::factorized::MeanField::Canonical`] asserts it: the occupied
/// block of the Fock matrix is rotated with the localisation, the
/// occupied–virtual block is zero and the virtual block diagonal.
/// `qemicore_ints::df::three_centre` produces `three_centre`, `metric` and
/// `auxiliary_atoms`.
#[derive(Debug, Clone, Copy)]
pub struct FittedReference<'a> {
    /// One-electron Hamiltonian, `nbf × nbf`, symmetric.
    pub core_hamiltonian: &'a Matrix<f64>,
    /// Overlap matrix, `nbf × nbf`, symmetric.
    pub overlap: &'a Matrix<f64>,
    /// Canonical orbital coefficients, `nbf × nmo`, occupied columns first.
    pub coefficients: &'a Matrix<f64>,
    /// Their orbital energies, one per column.
    pub orbital_energies: &'a [f64],
    /// Occupied α orbitals.
    pub alpha: usize,
    /// Occupied β orbitals; equal to `alpha`, or the reference is refused.
    pub beta: usize,
    /// `(μν|P)`, `nbf² × naux`, `[(μ·nbf + ν)·naux + P]`.
    pub three_centre: &'a [f64],
    /// The metric `(P|Q)`, `naux × naux`, symmetric.
    pub metric: &'a Matrix<f64>,
    /// The atom of each auxiliary function.
    pub auxiliary_atoms: &'a [usize],
    /// Display name of the auxiliary basis.
    pub auxiliary: &'a str,
}

/// Settings for a domain-based calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DomainSettings {
    /// The pair-natural-orbital settings of [`super`]: `T_CutPNO`,
    /// `T_CutPairs` (compared with the semicanonical energy *in the pair's
    /// domain*), `T_CutTNO` for [`Triples::SemicanonicalTno`] and
    /// [`Triples::IterativeTno`], the singles scale, the triples and the
    /// convergence (which `(T1)` shares).
    pub pno: PnoSettings,
    /// `T_CutMKN`; zero puts every atom in every domain.
    pub cut_mulliken: f64,
    /// `T_CutOrth`, in `(0, 1e-2]`.
    pub cut_orthogonal: f64,
    /// `T_CutDistant`, in Hartree, at most `T_CutPairs`; zero screens no
    /// pair.
    pub cut_distant: f64,
    /// Measure the domain error against the whole virtual space, `O(N·v²)`
    /// per pair, instead of by the local probe. Off by default.
    pub measure_full_space: bool,
}

impl DomainSettings {
    /// The named threshold set of [`super`] with the domain thresholds at
    /// their defaults.
    #[must_use]
    pub fn preset(preset: Preset) -> Self {
        Self {
            pno: PnoSettings::preset(preset),
            cut_mulliken: DEFAULT_CUT_MULLIKEN,
            cut_orthogonal: DEFAULT_CUT_ORTHOGONAL,
            cut_distant: DEFAULT_CUT_DISTANT,
            measure_full_space: false,
        }
    }

    /// Every threshold zero: complete domains, no screening, every pair
    /// strong, no natural orbital dropped — the limit in which the result is
    /// canonical CCSD(T).
    #[must_use]
    pub fn untruncated() -> Self {
        Self {
            pno: PnoSettings::untruncated(),
            cut_mulliken: 0.0,
            cut_orthogonal: DEFAULT_CUT_ORTHOGONAL,
            cut_distant: 0.0,
            measure_full_space: false,
        }
    }
}

impl Default for DomainSettings {
    fn default() -> Self {
        Self::preset(Preset::Normal)
    }
}

/// How a pair was treated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairClass {
    /// Coupled-cluster amplitudes in its natural orbitals.
    Strong,
    /// Its local MP2 energy in its domain.
    Weak,
    /// Its dipole estimate; no domain was built.
    Distant,
}

/// One unordered pair of correlated occupied orbitals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DomainPair {
    /// The orbitals `i ≤ j`, as columns of
    /// [`DomainResult::localized_coefficients`].
    pub orbitals: [usize; 2],
    /// How the pair was treated.
    pub class: PairClass,
    /// The dipole estimate, for a pair whose orbital domains share no atom.
    pub dipole_estimate: Option<f64>,
    /// Atoms in the pair domain; zero for a distant pair.
    pub domain_atoms: usize,
    /// Orthonormal vectors of the pair domain; zero for a distant pair.
    pub domain_rank: usize,
    /// Semicanonical MP2 pair energy in the domain.
    pub semicanonical: Option<f64>,
    /// Semicanonical MP2 pair energy in the probe domain.
    pub probe_semicanonical: Option<f64>,
    /// Semicanonical MP2 pair energy in the whole virtual space, when
    /// measured.
    pub full_semicanonical: Option<f64>,
    /// Converged local MP2 pair energy with every unscreened pair in its
    /// domain.
    pub mp2: Option<f64>,
    /// Converged local MP2 pair energy with the strong pairs in their
    /// natural orbitals: `mp2 − pno_mp2` is the pair's share of `ΔE_PNO`.
    pub pno_mp2: Option<f64>,
    /// Pair natural orbitals kept; zero unless strong.
    pub pnos: usize,
    /// Occupation of the natural orbitals dropped.
    pub discarded_occupation: f64,
    /// Coupled-cluster pair energy, singles products included.
    pub ccsd: Option<f64>,
}

/// Which approximation a [`DomainTruncationTerm`] is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DomainTruncationSource {
    /// Pair natural orbitals at second order: what `ΔE_PNO` corrects exactly
    /// for local MP2 in the domains. Its `applied` is the same `ΔE_PNO` the
    /// [`Self::PairNaturalOrbitals`] entry reports, not a second correction.
    SecondOrderPairNaturalOrbitals,
    /// Pairs replaced by their dipole estimate.
    DistantPairs,
    /// Pairs treated by local MP2 in their domain.
    WeakPairs,
    /// The pair-natural-orbital truncation of the strong pairs.
    PairNaturalOrbitals,
    /// The domains: the local probe, or on request the measurement against
    /// the whole virtual space, at semicanonical second order.
    Domains,
    /// The triples.
    Triples,
}

/// One line of the truncation account.
#[derive(Debug, Clone, PartialEq)]
pub struct DomainTruncationTerm {
    /// The approximation.
    pub source: DomainTruncationSource,
    /// The correction already part of the energy, in Hartree.
    pub applied: f64,
    /// The magnitude of the error that may remain, in Hartree.
    pub uncertainty: f64,
    /// How `uncertainty` was obtained.
    pub evidence: Evidence,
    /// What was done, in words.
    pub note: String,
}

/// The work a calculation did, in multiply-adds counted by its kernels, and
/// the sizes that set it.
///
/// Counted, not timed: the totals are a function of the problem and the
/// thresholds and are identical on any machine and number of threads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorkCounters {
    /// The preparation: on the factorised path the factors to the localised
    /// orbitals and the PAOs, `O(N·nbf²·nmo)`; on the local-fit path the PAO
    /// metric, Fock matrix and coefficients alone, `O(nbf³)`.
    pub transformation: u64,
    /// Building the fitting contexts: each context's metric inverse root and
    /// fitted three-centre block, and its occupied half-transforms. Zero on
    /// the factorised path, where there is one context and nothing to build.
    pub fitting: u64,
    /// Domain bases, dipole estimates, semicanonical pair amplitudes and
    /// probes, natural orbitals, overlaps, and the projection of the factors
    /// into the pair spaces: once.
    pub domains: u64,
    /// The full-space semicanonical energies, when measured: once,
    /// `O(N·v²)` per pair.
    pub measurement: u64,
    /// Both local MP2 solutions, overlaps included.
    pub local_mp2: u64,
    /// One evaluation of the projected CCSD equations (the last).
    pub per_iteration: u64,
    /// Every evaluation of the projected CCSD equations.
    pub iterations_total: u64,
    /// `(T0)` or `(T1)` in triple natural orbitals, every triple and, for
    /// `(T1)`, every iterate and the overlaps between coupled triples; zero
    /// otherwise (canonical triples are not counted).
    pub triples: u64,
    /// `o²v⁴`: the particle-ladder contraction alone of one canonical CCSD
    /// iteration on the same orbitals, for comparison.
    pub canonical_ladder: u64,
    /// Mean and largest number of PAOs in a strong pair's domain.
    pub mean_domain_paos: f64,
    /// See `mean_domain_paos`.
    pub largest_domain_paos: usize,
    /// Mean and largest number of natural orbitals of a strong pair.
    pub mean_pnos: f64,
    /// See `mean_pnos`.
    pub largest_pnos: usize,
    /// Mean and largest number of orbitals touching a space (rule 1 of the
    /// sparse maps).
    pub mean_touching: f64,
    /// See `mean_touching`.
    pub largest_touching: usize,
    /// Ordered pairs of spaces that couple (rule 3), singles spaces included.
    pub coupled_spaces: usize,
    /// Fitting contexts of the residual: one on the factorised path, one per
    /// strong pair and per orbital with a local fit.
    pub contexts: usize,
    /// Mean and largest number of atoms in a residual's fitting domain.
    pub mean_fitting_atoms: f64,
    /// See `mean_fitting_atoms`.
    pub largest_fitting_atoms: usize,
}

/// Local MP2 in the domains, where the natural-orbital truncation is
/// accounted for exactly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DomainMp2 {
    /// Every unscreened pair in its domain.
    pub domain: f64,
    /// The strong pairs in their natural orbitals, the weak ones in their
    /// domains.
    pub truncated: f64,
    /// `domain − truncated`: `ΔE_PNO`. Not positive.
    pub correction: f64,
    /// The weak pairs' share of `truncated`.
    pub weak_pairs: f64,
    /// Iterations of the domain calculation.
    pub domain_iterations: u32,
    /// Iterations of the truncated calculation.
    pub truncated_iterations: u32,
}

/// What a domain-based PNO-LCCSD(T) calculation produced.
#[derive(Debug, Clone)]
pub struct DomainResult {
    /// The correlation energy: `ccsd_correlation` plus the triples.
    pub correlation: f64,
    /// `strong_pair_correlation + weak_pair_correlation +
    /// distant_pair_correlation + pno_correction`.
    pub ccsd_correlation: f64,
    /// The CCSD energy functional at the projected amplitudes.
    pub strong_pair_correlation: f64,
    /// Local MP2 energies of the weak pairs in their domains.
    pub weak_pair_correlation: f64,
    /// Dipole estimates of the distant pairs.
    pub distant_pair_correlation: f64,
    /// `ΔE_PNO`. Not positive.
    pub pno_correction: f64,
    /// The triples, unless [`Triples::None`] was asked for.
    pub triples: Option<TriplesReport>,
    /// Electronic energy of the reference determinant.
    pub reference_energy: f64,
    /// Local MP2 in the domains.
    pub mp2: DomainMp2,
    /// Every unordered pair, `(0,0), (0,1), …`.
    pub pairs: Vec<DomainPair>,
    /// Strong pairs, diagonal ones included.
    pub strong_pairs: usize,
    /// Weak pairs.
    pub weak_pairs: usize,
    /// Distant pairs.
    pub distant_pairs: usize,
    /// Each orbital's singles space dimension.
    pub singles_spaces: Vec<usize>,
    /// Each orbital's domain, as atom indices.
    pub orbital_domains: Vec<Vec<usize>>,
    /// How the domains were chosen, and how close the threshold came to a
    /// decision.
    pub criterion: DomainCriterionReport,
    /// What the localisation did.
    pub localization: LocalizationReport,
    /// The orbitals the calculation ran in.
    pub localized_coefficients: Matrix<f64>,
    /// The settings, as used.
    pub settings: DomainSettings,
    /// Correlated occupied orbitals.
    pub active_occupied: usize,
    /// Virtual orbitals.
    pub virtuals: usize,
    /// Frozen occupied orbitals.
    pub frozen_core: usize,
    /// `‖t₁‖ / √(2o)` of the projected singles.
    pub t1_diagnostic: f64,
    /// Every evaluation of the projected CCSD equations.
    pub history: Vec<Iteration>,
    /// The truncation account for `correlation`.
    pub truncation: Vec<DomainTruncationTerm>,
    /// The work done.
    pub work: WorkCounters,
    /// What the factors or the fit say about their own error.
    pub factorization: Factorization,
    /// Error budget contribution.
    pub budget: Budget,
}

impl DomainResult {
    /// The sum of the account's uncertainties that are not exact: how far,
    /// by the account's own statement, `correlation` may be from canonical
    /// CCSD(T) on the same integrals.
    #[must_use]
    pub fn truncation_uncertainty(&self) -> f64 {
        let mut total = 0.0;
        for term in &self.truncation {
            if term.evidence != Evidence::Exact {
                total += term.uncertainty;
            }
        }
        total
    }
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn check_domain_settings(settings: &DomainSettings) -> Result<()> {
    check_settings(&settings.pno)?;
    if !(settings.cut_mulliken.is_finite() && (0.0..1.0).contains(&settings.cut_mulliken)) {
        return Err(invalid(
            "corr.pno.domain.cut_mulliken",
            format!("T_CutMKN lies in [0, 1); got {:e}", settings.cut_mulliken),
        ));
    }
    if !(settings.cut_orthogonal > 0.0 && settings.cut_orthogonal <= 1e-2) {
        return Err(invalid(
            "corr.pno.domain.cut_orthogonal",
            format!(
                "T_CutOrth lies in (0, 1e-2]: zero would keep rounding as directions, and \
                 above a hundredth the orthogonalisation removes real ones; got {:e}",
                settings.cut_orthogonal
            ),
        ));
    }
    if !(settings.cut_distant.is_finite()
        && settings.cut_distant >= 0.0
        && settings.cut_distant <= settings.pno.cut_pairs)
    {
        return Err(invalid(
            "corr.pno.domain.cut_distant",
            format!(
                "T_CutDistant lies in [0, T_CutPairs = {:e}]: a pair estimated below it would \
                 be weak anyway; got {:e}",
                settings.pno.cut_pairs, settings.cut_distant
            ),
        ));
    }
    Ok(())
}

fn check_criterion(criterion: &DomainCriterion<'_>) -> Result<()> {
    match criterion {
        DomainCriterion::Mulliken => Ok(()),
        DomainCriterion::DifferentialOverlap { cut, .. } => differential::check_cut(*cut),
    }
}

fn check_local(local: &LocalData<'_>, nbf: usize) -> Result<()> {
    if local.atom_of_function.len() != nbf {
        return Err(invalid(
            "corr.pno.domain.atoms",
            format!(
                "{} atom labels for {nbf} basis functions",
                local.atom_of_function.len()
            ),
        ));
    }
    for (axis, d) in local.dipole.iter().enumerate() {
        if d.rows() != nbf || d.cols() != nbf || !d.all_finite() {
            return Err(invalid(
                "corr.pno.domain.dipole",
                format!(
                    "dipole component {axis} is {}x{} or not finite; {nbf}x{nbf} finite \
                     values are needed",
                    d.rows(),
                    d.cols()
                ),
            ));
        }
        if !d.is_symmetric(1e-10 * d.max_abs().max(1.0)) {
            return Err(invalid(
                "corr.pno.domain.dipole",
                format!("dipole component {axis} is not symmetric"),
            ));
        }
    }
    Ok(())
}

/// Peak storage the factorised preparation is admitted for, in bytes,
/// before anything about the pairs is known: the factors over every orbital
/// while they are transformed, their virtual block, the factors kept on the
/// PAOs (`N·(o² + o·nbf + nbf² + o·v)`), and the PAO quantities. Rounded up to
/// a mebibyte. What the pair spaces need is admitted once they are built,
/// and canonical triples admit their own workspace.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(dimensions: Dimensions) -> Result<u64> {
    integrals::elements(&shape_of(dimensions), dimensions.vectors)
        .and_then(system::mebibytes)
        .ok_or_else(|| invalid("corr.pno.domain", "workspace byte count overflow".into()))
}

/// Peak storage the local-fit preparation is admitted for, in bytes: the PAO
/// quantities alone (`X`, `P̃`, `S̄`, `F̄`, the occupied coefficients and Fock
/// blocks), rounded up to a mebibyte. `dimensions.vectors` is not read: no
/// global factor is formed, and the caller's raw integrals are additional.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the count overflows.
pub fn local_fit_workspace_bytes(dimensions: Dimensions) -> Result<u64> {
    integrals::one_electron_elements(&shape_of(dimensions))
        .and_then(system::mebibytes)
        .ok_or_else(|| invalid("corr.pno.domain", "workspace byte count overflow".into()))
}

fn shape_of(dimensions: Dimensions) -> Shape {
    let occupied = dimensions.orbitals.saturating_sub(dimensions.virtuals);
    Shape {
        nbf: dimensions.basis_functions,
        nmo: dimensions.orbitals,
        occupied,
        frozen: occupied.saturating_sub(dimensions.active_occupied),
        o: dimensions.active_occupied,
        v: dimensions.virtuals,
    }
}

/// Domain-based PNO-LCCSD(T) on the closed-shell Hartree–Fock determinant
/// `reference` describes, from its global three-index factors.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an open-shell reference, factors that
/// are linearly dependent by count, a preparation or pair storage above
/// [`crate::cc::factorized::MAX_WORKSPACE_BYTES`], a reference that is not
/// Hartree–Fock with canonical virtual orbitals in the factorised Hamiltonian
/// (and, for [`Triples::Canonical`], canonical occupied ones);
/// [`QError::InvalidInput`] for inconsistent arrays, orbitals that are not
/// orthonormal, factors that do not match the basis or their origin,
/// localisation, atom or dipole data that does not match the basis, a domain
/// threshold that leaves an orbital without atoms or removes part of the
/// virtual space from a complete domain, and settings out of range;
/// [`QError::MemoryExceeded`] when the preparation ([`workspace_bytes`]) or,
/// once the pair spaces are known, their storage does not fit the budget;
/// [`QError::Numeric`] for a localisation or amplitude equations that do not
/// converge — the message then carries the iteration history — and for a
/// non-aufbau reference; and [`QError::Cancelled`] on cancellation.
pub fn run(
    ctx: &Ctx,
    reference: &Reference<'_>,
    localization: &Localization<'_>,
    local: &LocalData<'_>,
    settings: &DomainSettings,
) -> Result<DomainResult> {
    run_with_criterion(
        ctx,
        reference,
        localization,
        local,
        settings,
        &DomainCriterion::Mulliken,
    )
}

/// [`run`] with the orbital domains chosen by `criterion`. With
/// [`DomainCriterion::Mulliken`] it is [`run`].
///
/// # Errors
/// As [`run`], and [`QError::InvalidInput`] for a differential-overlap
/// threshold that is negative or not finite, a grid that does not match the
/// basis, has a negative or non-finite weight or value, or integrates a
/// normalised localised orbital or PAO to more than
/// [`GRID_NORM_TOLERANCE`] from one, and a threshold that leaves an orbital
/// on no atom.
pub fn run_with_criterion(
    ctx: &Ctx,
    reference: &Reference<'_>,
    localization: &Localization<'_>,
    local: &LocalData<'_>,
    settings: &DomainSettings,
    criterion: &DomainCriterion<'_>,
) -> Result<DomainResult> {
    let ctx = ctx.child("corr/pno/domain");
    ctx.check_cancelled()?;
    check_domain_settings(settings)?;
    check_criterion(criterion)?;
    let shape = factorised::shape(reference, settings.pno.frozen_core)?;
    check_local(local, shape.nbf)?;
    let vectors = reference.factors.vectors;
    let preparation = workspace_bytes(Dimensions::of(&shape, &reference.factors))?;
    factorised::check_ceiling("domain PNO-LCCSD(T)", &shape, vectors, preparation)?;
    let _preparation = Reservation::new(&ctx, preparation)?;
    let (coefficients, report) = localised_orbitals(
        &ctx,
        reference.coefficients,
        reference.overlap,
        localization,
        &shape,
    )?;
    let localised = Reference {
        coefficients: &coefficients,
        ..*reference
    };
    let mut transformation = Flops::default();
    let (ints, global) = integrals::prepare_factored(
        &ctx,
        &localised,
        &shape,
        &report.rotation,
        &mut transformation,
    )?;
    if shape.o > 0
        && (ints.brillouin > CANONICAL_TOLERANCE || ints.virtual_off_diagonal > CANONICAL_TOLERANCE)
    {
        return Err(QError::Unsupported {
            what: format!(
                "pair natural orbitals on a reference that is not Hartree-Fock with canonical \
                 virtual orbitals: largest |f_ia| is {:.3e} Eh and the largest off-diagonal \
                 virtual Fock element {:.3e} Eh, against a tolerance of {CANONICAL_TOLERANCE:e}",
                ints.brillouin, ints.virtual_off_diagonal
            ),
            hint: Some(
                "supply converged canonical RHF orbitals of the factorised Hamiltonian, or \
                 assert the SCF's canonical orbital energies as the mean field"
                    .into(),
            ),
        });
    }
    let fit = GlobalFit {
        factors: &global,
        o: shape.o,
        nbf: shape.nbf,
    };
    let localised_copy = Reference {
        coefficients: &coefficients,
        ..*reference
    };
    let inputs = pipeline::Inputs {
        shape,
        ints: &ints,
        coefficients: coefficients.clone(),
        report,
        overlap: reference.overlap,
        local,
        transformation,
        preparation,
        naux: vectors,
        vectors,
        criterion,
    };
    let path = pipeline::Path::Factored {
        reference,
        localised: localised_copy,
        global: &global,
    };
    pipeline::solve(&ctx, inputs, &fit, settings, &path)
}

/// Check a fitted reference and decide its shape.
fn fitted_shape(reference: &FittedReference<'_>, frozen_core: Option<usize>) -> Result<Shape> {
    if reference.alpha != reference.beta {
        return Err(QError::Unsupported {
            what: format!(
                "open-shell coupled cluster from fitted integrals: the reference has {} alpha \
                 and {} beta occupied orbitals",
                reference.alpha, reference.beta
            ),
            hint: Some("only the closed-shell spin-adapted equations are implemented".into()),
        });
    }
    let view = super::super::Reference {
        core_hamiltonian: reference.core_hamiltonian,
        overlap: reference.overlap,
        eri: &[],
        coefficients: reference.coefficients,
        alpha: reference.alpha,
        beta: reference.beta,
    };
    let shape = system::sizes(&view, frozen_core)?;
    let deviation = system::orthonormality_error(&view)?;
    if deviation.is_nan() || deviation > ORTHONORMALITY_TOLERANCE {
        return Err(invalid(
            "corr.reference",
            format!(
                "the orbitals are not orthonormal in the supplied overlap: CᵀSC differs from \
                 the identity by {deviation:.3e}, above {ORTHONORMALITY_TOLERANCE:e}"
            ),
        ));
    }
    let naux = reference.auxiliary_atoms.len();
    let nbf = shape.nbf;
    if naux == 0
        || reference.metric.rows() != naux
        || reference.metric.cols() != naux
        || nbf.checked_mul(nbf).and_then(|n| n.checked_mul(naux))
            != Some(reference.three_centre.len())
    {
        return Err(invalid(
            "corr.fit",
            format!(
                "{naux} auxiliary atom labels, a {}x{} metric and {} three-centre integrals \
                 over {nbf} basis functions do not agree; nbf^2 x naux integrals, a naux x \
                 naux metric and at least one auxiliary function are needed",
                reference.metric.rows(),
                reference.metric.cols(),
                reference.three_centre.len()
            ),
        ));
    }
    if !reference.metric.all_finite()
        || !reference
            .metric
            .is_symmetric(1e-10 * reference.metric.max_abs().max(1.0))
        || reference.three_centre.iter().any(|x| !x.is_finite())
        || reference.auxiliary.is_empty()
    {
        return Err(invalid(
            "corr.fit",
            "the metric is not finite and symmetric, a three-centre integral is not finite, \
             or the auxiliary basis has no name"
                .into(),
        ));
    }
    if reference.orbital_energies.len() != shape.nmo
        || reference.orbital_energies.iter().any(|e| !e.is_finite())
    {
        return Err(invalid(
            "corr.reference",
            format!(
                "{} orbital energies for {} molecular orbitals, or one of them is not finite",
                reference.orbital_energies.len(),
                shape.nmo
            ),
        ));
    }
    Ok(shape)
}

/// Domain-based PNO-LCCSD(T) with domain-local density fitting, from raw
/// three-centre integrals: no global factor array is formed, and every
/// residual, pair construction and triple is fitted over the auxiliary
/// functions on its own fitting domain.
///
/// # Errors
/// As [`run`], with [`QError::Unsupported`] for [`Triples::Canonical`],
/// which needs global factors, and [`QError::InvalidInput`] for raw
/// integrals, a metric, auxiliary labels or orbital energies that do not
/// match the basis.
pub fn run_local_fit(
    ctx: &Ctx,
    reference: &FittedReference<'_>,
    localization: &Localization<'_>,
    local: &LocalData<'_>,
    settings: &DomainSettings,
) -> Result<DomainResult> {
    run_local_fit_with_criterion(
        ctx,
        reference,
        localization,
        local,
        settings,
        &DomainCriterion::Mulliken,
    )
}

/// [`run_local_fit`] with the orbital domains chosen by `criterion`. With
/// [`DomainCriterion::Mulliken`] it is [`run_local_fit`].
///
/// # Errors
/// As [`run_local_fit`], and the criterion's refusals of
/// [`run_with_criterion`].
pub fn run_local_fit_with_criterion(
    ctx: &Ctx,
    reference: &FittedReference<'_>,
    localization: &Localization<'_>,
    local: &LocalData<'_>,
    settings: &DomainSettings,
    criterion: &DomainCriterion<'_>,
) -> Result<DomainResult> {
    let ctx = ctx.child("corr/pno/domain/local-fit");
    ctx.check_cancelled()?;
    check_domain_settings(settings)?;
    check_criterion(criterion)?;
    if settings.pno.triples == Triples::Canonical {
        return Err(QError::Unsupported {
            what: "canonical (T) with domain-local fitting".into(),
            hint: Some(
                "canonical (T) needs global factors; use Triples::SemicanonicalTno, or \
                 cc::pno::domain::run on the global fit"
                    .into(),
            ),
        });
    }
    let shape = fitted_shape(reference, settings.pno.frozen_core)?;
    check_local(local, shape.nbf)?;
    let naux = reference.auxiliary_atoms.len();
    let preparation = local_fit_workspace_bytes(Dimensions {
        basis_functions: shape.nbf,
        orbitals: shape.nmo,
        active_occupied: shape.o,
        virtuals: shape.v,
        vectors: naux,
    })?;
    factorised::check_ceiling("domain PNO-LCCSD(T)", &shape, naux, preparation)?;
    let _preparation = Reservation::new(&ctx, preparation)?;
    let (coefficients, report) = localised_orbitals(
        &ctx,
        reference.coefficients,
        reference.overlap,
        localization,
        &shape,
    )?;
    let mut transformation = Flops::default();
    let ints = integrals::prepare_asserted(
        &coefficients,
        reference.coefficients,
        reference.overlap,
        reference.core_hamiltonian,
        reference.orbital_energies,
        &shape,
        &report.rotation,
        &mut transformation,
    )?;
    let fit = LocalFit {
        three: reference.three_centre,
        metric: reference.metric,
        auxiliary_atoms: reference.auxiliary_atoms,
        atom_of_function: local.atom_of_function,
        ints: &ints,
    };
    let n_atoms = local.atom_of_function.iter().max().map_or(0, |a| a + 1);
    let factorization = Factorization {
        kind: FactorizationKind::DensityFitting {
            auxiliary: reference.auxiliary.to_string(),
            offered: naux,
        },
        vectors: naux,
        integral_bound: None,
        fixed_amplitude_bound: None,
        error_estimate: RI_ERROR_PER_ATOM * n_atoms as f64,
    };
    let inputs = pipeline::Inputs {
        shape,
        ints: &ints,
        coefficients: coefficients.clone(),
        report,
        overlap: reference.overlap,
        local,
        transformation,
        preparation,
        naux,
        vectors: naux,
        criterion,
    };
    pipeline::solve(
        &ctx,
        inputs,
        &fit,
        settings,
        &pipeline::Path::Fitted { factorization },
    )
}

/// The energies the account is written from.
struct Energies<'a> {
    strong: f64,
    weak: f64,
    distant: f64,
    pno: f64,
    domains: f64,
    /// Whether `domains` is the full-space measurement rather than the probe.
    measured_full: bool,
    triples: Option<&'a TriplesReport>,
    /// The second-order correlation energy the relative truncation of the
    /// triples is measured against.
    mp2_scale: f64,
}

/// What the account says about the domains.
fn domain_note(criterion: &DomainCriterionReport, energies: &Energies<'_>) -> String {
    let name = match criterion.kind {
        DomainCriterionKind::Mulliken => "T_CutMKN",
        DomainCriterionKind::DifferentialOverlap => "T_CutDO",
    };
    if energies.measured_full {
        format!(
            "the semicanonical MP2 energy the unscreened pairs' domains miss against the whole \
             virtual space is {:.3e} Eh at {name} = {:e}; not applied, and a second-order \
             measurement, not the coupled-cluster error",
            energies.domains, criterion.cut
        )
    } else {
        format!(
            "the semicanonical MP2 energy of the unscreened pairs changes by {:.3e} Eh on \
             enlarging their domains to {name} = {:e}; a local probe of the domain error at \
             second order, not a bound, and not applied",
            energies.domains,
            criterion.cut * DOMAIN_PROBE_FACTOR
        )
    }
}

/// The truncation account.
fn truncation_terms(
    settings: &DomainSettings,
    criterion: &DomainCriterionReport,
    energies: &Energies<'_>,
) -> Vec<DomainTruncationTerm> {
    let mut terms = vec![
        DomainTruncationTerm {
            source: DomainTruncationSource::SecondOrderPairNaturalOrbitals,
            applied: energies.pno,
            uncertainty: 0.0,
            evidence: Evidence::Exact,
            note: "local MP2 with every unscreened pair in its domain minus local MP2 with the \
                   strong pairs in their natural orbitals, both converged; adding it restores \
                   local MP2 in the domains"
                .into(),
        },
        DomainTruncationTerm {
            source: DomainTruncationSource::DistantPairs,
            applied: energies.distant,
            uncertainty: DISTANT_PAIR_FRACTION * energies.distant.abs(),
            evidence: Evidence::Heuristic,
            note: format!(
                "pairs with disjoint orbital domains and a dipole estimate below T_CutDistant = \
                 {:e} Eh enter with the estimate; {DISTANT_PAIR_FRACTION} of it is kept as \
                 the uncertainty, uncalibrated",
                settings.cut_distant
            ),
        },
        DomainTruncationTerm {
            source: DomainTruncationSource::WeakPairs,
            applied: energies.weak,
            uncertainty: WEAK_PAIR_FRACTION * energies.weak.abs(),
            evidence: Evidence::Heuristic,
            note: format!(
                "pairs whose semicanonical MP2 energy in their domain is below T_CutPairs = {:e} \
                 Eh enter with their local MP2 energy in their domain; {WEAK_PAIR_FRACTION} of \
                 it is kept as the uncertainty, uncalibrated",
                settings.pno.cut_pairs
            ),
        },
        DomainTruncationTerm {
            source: DomainTruncationSource::PairNaturalOrbitals,
            applied: energies.pno,
            uncertainty: PNO_RESIDUAL_FRACTION * energies.pno.abs(),
            evidence: Evidence::Heuristic,
            note: format!(
                "the second-order correction is added to the coupled-cluster energy; \
                 {PNO_RESIDUAL_FRACTION} of its magnitude is kept as the uncertainty of doing \
                 so, uncalibrated"
            ),
        },
        DomainTruncationTerm {
            source: DomainTruncationSource::Domains,
            applied: 0.0,
            uncertainty: energies.domains.abs(),
            evidence: Evidence::Measured,
            note: domain_note(criterion, energies),
        },
    ];
    if let Some(t) = energies.triples {
        let relative = if energies.mp2_scale == 0.0 {
            0.0
        } else {
            (energies.pno.abs()
                + energies.weak.abs()
                + energies.distant.abs()
                + energies.domains.abs())
                / energies.mp2_scale.abs()
        };
        let mut uncertainty = TRIPLES_TRUNCATION_FACTOR * relative * t.correction.abs();
        let mut note = format!(
            "{TRIPLES_TRUNCATION_FACTOR} times the relative second-order truncation of the \
             doubles, applied to the triples correction, uncalibrated"
        );
        uncertainty += super::triples_mode_uncertainty(t, settings.pno.cut_tno, &mut note);
        terms.push(DomainTruncationTerm {
            source: DomainTruncationSource::Triples,
            applied: 0.0,
            uncertainty,
            evidence: Evidence::Heuristic,
            note,
        });
    }
    terms
}

/// The truncation account and the budget.
fn account(
    settings: &DomainSettings,
    criterion: &DomainCriterionReport,
    energies: &Energies<'_>,
    o: usize,
    solution: Option<&residual::Solution>,
) -> (Vec<DomainTruncationTerm>, Budget) {
    let terms = truncation_terms(settings, criterion, energies);
    let mut budget = Budget::new();
    let mut push = |kind: TermKind, magnitude: f64, source: String| {
        let mut term = ErrorTerm::symmetric(kind, magnitude, ConfidenceBasis::Heuristic);
        term.source = Some(source);
        budget.push(term);
    };
    let method = match energies.triples {
        Some(t) => super::super::triples::METHOD_ERROR_FRACTION * t.correction.abs(),
        None if o <= 1 => 0.0,
        None => ccsd::METHOD_ERROR_FRACTION * energies.strong.abs(),
    };
    push(
        TermKind::Method,
        method,
        "excitations beyond the model: the canonical methods' own heuristic fractions, \
         uncalibrated"
            .into(),
    );
    for term in &terms[1..] {
        push(
            TermKind::ActiveSpace,
            term.uncertainty,
            format!("{:?}: {}", term.source, term.note),
        );
    }
    let numeric = solution
        .and_then(|s| s.history.last())
        .map_or(0.0, |it| it.energy_change.abs().max(it.residual_norm));
    push(
        TermKind::Numeric,
        numeric,
        "amplitude convergence residue of the projected CCSD equations".into(),
    );
    (terms, budget)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ceiling is decided by the sizes alone: a preparation above
    /// `MAX_WORKSPACE_BYTES` is refused by the shared check before any factor
    /// exists, and a count that overflows is refused as invalid.
    #[test]
    fn the_ceiling_and_overflow_are_decided_by_size_alone() {
        let small = Dimensions {
            basis_functions: 24,
            orbitals: 24,
            active_occupied: 6,
            virtuals: 18,
            vectors: 200,
        };
        let bytes = workspace_bytes(small).expect("count");
        // N·(nmo² + v² + o² + o·nbf + nbf² + o·v) + v·nbf + 3·nbf² + 2·o·nbf + o².
        let elements = 200 * (576 + 324 + 36 + 144 + 576 + 108) + 18 * 24 + 3 * 576 + 2 * 144 + 36;
        assert_eq!(bytes, system::mebibytes(elements).expect("bytes"));
        let local = local_fit_workspace_bytes(small).expect("count");
        assert_eq!(
            local,
            system::mebibytes(18 * 24 + 3 * 576 + 2 * 144 + 36).expect("bytes")
        );
        let large = Dimensions {
            basis_functions: 3000,
            orbitals: 3000,
            active_occupied: 300,
            virtuals: 2700,
            vectors: 12_000,
        };
        let bytes = workspace_bytes(large).expect("count");
        let error =
            factorised::check_ceiling("domain PNO-LCCSD(T)", &shape_of(large), 12_000, bytes)
                .expect_err("above the ceiling");
        assert!(matches!(error, QError::Unsupported { .. }));
        let huge = Dimensions {
            basis_functions: usize::MAX / 2,
            orbitals: usize::MAX / 2,
            active_occupied: 1,
            virtuals: usize::MAX / 2 - 1,
            vectors: usize::MAX / 2,
        };
        assert!(matches!(
            workspace_bytes(huge),
            Err(QError::InvalidInput { .. })
        ));
        assert!(pipeline::pair_elements(&[usize::MAX / 2], (2, usize::MAX / 2), 8).is_none());
    }
}
