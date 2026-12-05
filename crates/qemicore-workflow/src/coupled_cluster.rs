//! Coupled-cluster jobs: `method.method = "CCSD"` and `"CCSD(T)"`, and
//! their pair-natural-orbital siblings `"PNO-CCSD"` and `"PNO-CCSD(T)"`.
//!
//! The methods themselves live in [`qemicore_corr::cc`], each with its own
//! card. This module is the job layer's side of them: which requests name
//! coupled cluster, which of those this build runs, and how a converged
//! restricted reference becomes the block a result carries.
//!
//! # What runs
//!
//! A single-point energy (`task.prop = "energy"`) of an isolated molecule on
//! a closed-shell restricted Hartree–Fock reference, over the dense exact
//! two-electron integrals, with every electron correlated or a frozen core
//! (`method.frozen_core`, resolved exactly as for MP2). The correlated
//! orbitals — basis functions less the frozen core — may number at most
//! [`qemicore_corr::cc::MAX_ACTIVE_ORBITALS`].
//!
//! # Open shells
//!
//! `CCSD` and `CCSD(T)` at a multiplicity above one run unrestricted
//! ([`qemicore_corr::cc::unrestricted`]: UCCSD and UCCSD(T)) on the UHF
//! determinant the executor converges for an open shell, the one unrestricted
//! MP2 runs on. Nothing selects it but the multiplicity: `mol.mult = 1` is
//! the closed-shell method on RHF, anything else the unrestricted one on UHF,
//! and no control asks for the unrestricted equations on a closed shell. The
//! reference energy the method recomputes is held against the UHF electronic
//! energy exactly as the closed-shell one is against RHF's.
//!
//! Over the dense array at most [`unrestricted::MAX_ACTIVE_ORBITALS`]
//! correlated orbitals of each spin. One frozen-core count applies to both
//! spins and may not exceed the β occupation.
//!
//! Since 2026-11-17 the open-shell energies also run from three-index
//! factors ([`unrestricted::factorized`]) on the two routes the closed shell
//! has — `engine.fock = "df"` and `engine.cholesky_threshold` — admitted by
//! the factorised methods' own `workspace_bytes` against
//! [`factorized::MAX_WORKSPACE_BYTES`] instead of the dense orbital ceiling.
//! The mean field is the SCF's own, as on the closed shell: the UHF
//! orbitals asserted canonical with the UHF orbital energies
//! ([`unrestricted::factorized::MeanField::Canonical`]). Measured in the
//! method's own tests: factorised UCCSD is about 1.6 times slower per
//! iteration than the dense form and takes about 8 times less memory, and
//! its `(T)` is about 3 times faster.
//!
//! # ROHF references
//!
//! `method.method = "ROHF-CCSD"` or `"ROHF-CCSD(T)"` ([`ROHF_METHODS`]) runs
//! the unrestricted equations on the restricted open-shell determinant, in
//! semicanonical orbitals: each spin's occupied and virtual orbitals rotated
//! until that spin's Fock matrix is diagonal in both blocks
//! ([`unrestricted::semicanonical`]), the amplitudes solved in them, and
//! `(T)` with the term the remaining occupied–virtual Fock block calls for
//! ([`unrestricted::triples::run_semicanonical`]; Watts, Gauss and Bartlett
//! 1993). This is **not** PySCF's default ROHF-based `(T)`, which does not
//! semicanonicalise: the two differ by up to 3e-6 Eh on the method's test
//! molecules ([`ROHF_SCHEME`]). On the fitted route the Fock matrices are
//! the SCF's own, rebuilt from the ROHF spin densities over the SCF's fit
//! ([`unrestricted::factorized::MeanField::Fock`]); on the Cholesky route
//! they are built from the vectors
//! ([`unrestricted::factorized::MeanField::Factors`]) — coupled cluster of
//! the factorised Hamiltonian, whose reference energy differs from the
//! exact SCF's by the decomposition's error, reported as
//! `reference_energy_deviation` and held to [`reference_energy_bound`].
//! Asserting canonical orbital energies would be wrong for ROHF, whose
//! orbital energies depend on a convention.
//!
//! Refused for an open shell, by name (`refuse_open_shell`): the excited
//! states (EOM-CCSD), the pair-natural-orbital methods, an integral-direct
//! reference with no decomposition behind it, frozen natural orbitals on
//! factors, natural auxiliary functions, and every property but the energy
//! on factors or on an ROHF reference. `engine.rohf_convention` stays
//! refused: it is a control of the X2C and retained-interaction ROHF
//! spectra, and the semicanonical energies do not depend on it.
//!
//! The result's block gains `open_shell`: the reference kind, both spins'
//! counts, `⟨S²⟩` of the determinant, of a spin-pure state and projected from
//! the coupled-cluster wavefunction — each under its own name, the last with
//! what it is and is not — and `(T)` by spin case. A determinant whose
//! `⟨S²⟩` exceeds the spin-pure value by more than
//! [`SPIN_CONTAMINATION_THRESHOLD`] raises [`SPIN_WARNING`].
//!
//! # The factorised routes
//!
//! Canonical `CCSD` and `CCSD(T)` also run from three-index factors
//! ([`qemicore_corr::cc::factorized`]), which form neither the `nbf⁴` array
//! nor the `v⁴` block (`Route`):
//!
//! - `engine.fock = "df"`: a density-fitted SCF, then the correlation
//!   integrals fitted over the RI set of `engine.auxiliary_correlation` (the
//!   one matched to the orbital basis when absent), as RI-MP2 fits them;
//! - `engine.cholesky_threshold`: the SCF the job would otherwise run — the
//!   exact one, dense or integral-direct — then pivoted Cholesky vectors of
//!   the integrals at that threshold.
//!
//! On both the mean field is the SCF's own: the orbitals are its canonical
//! ones with its orbital energies, and only the fluctuation potential comes
//! from the factors. That is conventional density-fitted coupled cluster, and
//! it is what lets `(T)` run on orbitals a coarse factorisation would not
//! call canonical. The statement is checked where it can be: the reference
//! energy the method returns, `Σ_k (h_kk + ε_k)`, is held against the SCF's
//! electronic energy to [`REFERENCE_ENERGY_TOLERANCE`].
//!
//! Their size ceiling is not the dense one. It is the methods' own
//! `workspace_bytes` against
//! [`qemicore_corr::cc::factorized::MAX_WORKSPACE_BYTES`], which depends on
//! the occupied–virtual split and on the number of vectors. A fit's vector
//! count is known from the auxiliary basis before anything runs; a
//! decomposition's rank is known only when it has run, so a Cholesky job is
//! refused before its SCF only for what no rank could fit, planned at
//! [`PLANNED_CHOLESKY_VECTORS_PER_FUNCTION`] vectors a function — a planning
//! figure, labelled as one — and admitted by the method at the rank found.
//!
//! The pair-natural-orbital methods run from the same factors, with the same
//! mean field, through [`qemicore_corr::cc::pno::domain`], its preparation
//! admitted against the same ceiling; they have no dense-integral form and
//! are refused on the dense route, by name. EOM-CCSD runs
//! on both routes, from the factorised CCSD converged here, for singlet
//! energies ([`crate::excitations`]).
//!
//! `CCSD` alone also carries `task.prop = "excitations"`: the EOM-CCSD
//! states of [`crate::excitations`] are built on the amplitudes converged
//! here, on the reference assembled here.
//!
//! # The pair-natural-orbital methods
//!
//! `PNO-CCSD` and `PNO-CCSD(T)` are [`qemicore_corr::cc::pno::domain`], on
//! the factorised routes only: coupled cluster with the doubles in truncated
//! pair natural orbitals built in projected-atomic-orbital domains, weak
//! pairs at second order, distant pairs by their dipole estimate
//! and sparse maps. Their thresholds are `method.pno` and
//! `method.pno.domains`, resolved and written back as numbers whether the
//! job names them or not; at zero thresholds the energy is the canonical one.
//! The dense-integral model these names ran before 2026-11-18 (pair natural
//! orbitals in the whole virtual space, at the canonical method's cost) was
//! removed as dominated by this one, and with it the dense route of these
//! methods and the convergence series it alone offered.
//!
//! The model runs on the route's factors ([`domain::run`]) or, with
//! `fit = "local"` on the fitted route, from raw three-centre integrals over
//! the correlation auxiliary basis fitted in each fitting domain
//! ([`domain::run_local_fit`], `(T0)` or `(T1)` triples). The job supplies the
//! atom of every basis function and the dipole integrals; the result's
//! `coupled_cluster.pno.domains` carries the thresholds, the distant pairs,
//! every orbital's domain and the counted work, and the truncation account
//! gains its distant-pair and domain entries.
//!
//! The orbital domains are chosen by Mulliken populations (`T_CutMKN`, the
//! default) or, with `method.pno.domains.criterion = "differential_overlap"`,
//! by the differential overlap of each localised orbital with the normalised
//! PAOs (`T_CutDO`), integrated on the molecular DFT grid at
//! [`GridSettings::medium`] with the basis values on it, through
//! [`domain::run_with_criterion`] and [`domain::run_local_fit_with_criterion`].
//! The grid and its basis values are built by the job, reserved while the
//! method runs and priced in the plan (`criterion_grid_bytes`); the grid's
//! atomic data cover H–Kr, so the criterion is refused, before the SCF, for a
//! heavier element. The named sets `method.pno.preset = "LoosePNO"`,
//! `"NormalPNO"`, `"TightPNO"` (or `loose`, `normal`, `tight`) give
//! `T_CutPNO`, `T_CutPairs` and `T_CutDO`
//! ([`domain::default_cut_differential_overlap`]); `T_CutMKN` keeps its one
//! native default and is read by the Mulliken criterion only. Each control
//! is read by one criterion and refused, by name, under the other; the
//! resolved thresholds are written back as numbers, and a job under the
//! default criterion writes back exactly what it wrote before the criterion
//! existed, so its run id has not moved.
//!
//! The names `DLPNO-CCSD(T)` and `DLPNO-CCSD` are refused, with a hint that
//! names these. They are not aliases: the domains (Mulliken or differential
//! overlap), local fitting and the iterative `(T1)` (`method.pno.triples =
//! "t1"`) exist, but the PNO correction, the fitting domains and the
//! weak-pair triples follow native rules, so an energy under that name would
//! be read as ORCA's at thresholds of the same name and differ from it by
//! about ORCA's own truncation error. `PNO-LMP2` is refused too: the method computes local MP2
//! on the way and every PNO result reports it, but it has no entry point that
//! stops there, and a job that ran the coupled-cluster iterations to report a
//! second-order energy would be misnamed.
//!
//! # Frozen natural orbitals
//!
//! `method.fno_threshold` on canonical `CCSD` or `CCSD(T)` runs
//! [`qemicore_corr::cc::frozen_natural`]: the virtual space truncated to the
//! MP2 natural orbitals at or above that occupation, semicanonicalised, the
//! amplitude equations and `(T)` in the kept space, and the second-order
//! difference `E_MP2(full) − E_MP2(kept)` added to the correlation energy.
//! Until 2026-11-15 this was refused because "its second-order correction
//! does not carry over to a coupled-cluster energy". That is still true as a
//! statement about exactness, and the job says so rather than hiding it: the
//! correction is itemised (`coupled_cluster.frozen_natural`), the uncorrected
//! energy is beside it, and the budget carries one `ActiveSpace` term
//! labelled a **heuristic** — a stated share of the correction, a scale
//! observed on test molecules — where MP2's own truncation carries a bound.
//!
//! It runs on a closed shell over the dense array and both factorised
//! routes, and on an open shell over the dense array (`fno_controls` is
//! the positive list). `method.naf_threshold` adds natural auxiliary
//! functions on the fitted route only. Refused with it, by name: the
//! pair-natural-orbital methods, every property but the energy, a basis-set
//! ladder and a focal-point composite.
//!
//! The retained count is known only when the MP2 density has been
//! diagonalised, as a Cholesky rank is known only when the decomposition
//! has run. A factorised job is therefore refused before its SCF only for
//! what no retained count could fit — the preparation in the full virtual
//! space, and the methods with one virtual kept — and the methods admit
//! their own reservations at the count found; a plan prices the full
//! virtual count and says that it is an upper bound.
//!
//! # Basis-set ladders
//!
//! A bracketed basis (`cc-pV[DT]Z`) on canonical `CCSD` or `CCSD(T)` runs
//! the method in every rung and extrapolates as an MP2 ladder does: the
//! correlation energy by the `X⁻³` two-point form, the Hartree–Fock energy
//! from the largest rung with its last increment as residual
//! ([`qemicore_basis::auto::ladder`]). Until 2026-11-15 this was refused
//! because "the ladder's lower rungs run Hartree-Fock and MP2 only, so no
//! coupled-cluster correlation energy exists to extrapolate"; the lower
//! rungs now run the coupled-cluster method itself
//! (`execute::cluster_rung`), through `evaluate` and
//! `evaluate_unrestricted`, so each rung is the single-basis job's
//! energy. On a closed shell over the dense array or the fitted route (each
//! rung over its own matched RI set), on an open shell over the dense
//! array; refused with a Cholesky route, the pair-natural-orbital methods,
//! frozen natural orbitals and every property but the energy.
//!
//! The focal-point composite (`method.focal_point`) is
//! [`crate::focal_point`].
//!
//! # What is refused, and where
//!
//! Everything else, by name, in `validate_request`, which every entry point
//! of the crate calls before it routes the job: a functional,
//! a property other than the energy, what an open shell cannot be combined
//! with, an integral-direct reference with no
//! factorisation behind it, a fit and a decomposition together, the
//! combinations of frozen natural orbitals, natural auxiliary functions, a
//! basis-set ladder and a focal point that are not listed above, an
//! effective core potential, an explicit nuclear model, a periodic cell, a
//! retained interaction, counterpoise, and every density analysis or export
//! a job can ask for. The last group is refused rather than answered because
//! the answer would be computed from the Hartree–Fock reference density and
//! reported under a coupled-cluster level; no coupled-cluster density is
//! built here. The door is one function so that no route can reach its own
//! method table with a coupled-cluster name and refuse it by accident, in
//! words that do not say what was asked.
//!
//! An accuracy target is not refused here. It already is, by the resolver,
//! for any pinned method; and the accuracy contract's ladder contains no
//! coupled-cluster rung, so a target never selects one.
//!
//! # What the result carries
//!
//! [`Energies::correlation`](qemicore_common::schema::result::Energies) is the
//! total correlation energy of the method requested, and
//! [`CalcResult::coupled_cluster`](qemicore_common::schema::result::CalcResult)
//! the breakdown. The second-order block `CalcResult::correlation` is absent:
//! its members are MP2 quantities.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::error::{Severity, Warning};
use qemicore_common::schema::error_term::Budget;
use qemicore_common::schema::job::{JobSpec, PnoDomainsSpec, PnoExtrapolationSpec, PnoSpec};
use qemicore_common::schema::result::{
    CoupledClusterDouble, CoupledClusterFactorization, CoupledClusterFrozenNatural,
    CoupledClusterInfo, CoupledClusterNaturalAuxiliary, CoupledClusterOpenShell,
    CoupledClusterSemicanonical, CoupledClusterSingle, CoupledClusterSpinCase, ExcitationsInfo,
    PnoDomainCriterionInfo, PnoDomainWork, PnoDomainsInfo, PnoExtrapolationInfo,
    PnoExtrapolationPoint, PnoInfo, PnoTriplesInfo, PnoTruncationTerm,
};
use qemicore_common::{QError, Result};
use qemicore_corr::cc::factorized::{self, Dimensions, Factorization, FactorizationKind, Factors};
use qemicore_corr::cc::frozen_natural::{self, FnoSettings, Truncation};
use qemicore_corr::cc::pno::domain::{
    self, DomainCriterion, DomainCriterionKind, DomainResult, DomainSettings, QuadratureGrid,
};
use qemicore_corr::cc::pno::extrapolation::{self, Extrapolation, ExtrapolationSettings};
use qemicore_corr::cc::pno::{self, PnoSettings};
use qemicore_corr::cc::{self, CcsdSettings, ccsd, triples, unrestricted};
use qemicore_dft::basis_eval;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_ints::{IntegralEngine, MdEngine};
use qemicore_mol::Molecule;
use qemicore_scf::rhf::RhfResult;
use qemicore_scf::rohf::RohfResult;
use qemicore_scf::uhf::UhfResult;
use qemicore_tensor::basis::BasisValues;
use qemicore_tensor::workspace::Reservation;

/// The canonical method names this module answers to, as a result's level
/// spells them.
pub const METHODS: [&str; 2] = ["CCSD", "CCSD(T)"];

/// The pair-natural-orbital method names this module answers to.
pub const PNO_METHODS: [&str; 2] = ["PNO-CCSD", "PNO-CCSD(T)"];

/// What `(T0)` is, as every result that used it states it.
pub const T0_STATEMENT: &str = "(T0) is an approximation to (T): semicanonical triples in     triple natural orbitals of the localised orbitals, neglecting the off-diagonal occupied     Fock elements. It differs from (T) even at zero thresholds unless the occupied orbitals     are canonical.";

/// What `(T1)` is, as the capabilities state it. A `(T1)` result carries no
/// approximation statement: at zero thresholds it is canonical `(T)` whatever
/// the localisation, and its truncation is in the account.
pub const T1_STATEMENT: &str = "(T1) solves the triples amplitudes in the triple natural \
    orbitals of (T0) with the off-diagonal occupied Fock coupling between triples, then \
    evaluates the (T) energy functional on them: equal to canonical (T) at zero thresholds \
    whatever the localisation. The result reports the (T0) first iterate and the number of \
    updates; every triple's amplitudes are held at once.";

/// What the pair-natural-orbital model is and is not, as every PNO result
/// states it.
pub const PNO_DOMAIN_MODEL: &str = "PNO-LCCSD(T) in projected-atomic-orbital domains, from \
    three-index factors: pair natural orbitals built in each pair's PAO domain, distant pairs \
    entered by their dipole estimate, sparse maps between the pair spaces, and with a local \
    fit every residual, pair and triple fitted in its own fitting domain. The Coulomb potential \
    of distant singles, the exchange between orbitals whose domains share no atom and the parts \
    of orbitals outside a fitting domain are neglected; the domain error is probed at second \
    order, not corrected. The domains and thresholds are native ones, not ORCA's, so it is not \
    DLPNO-CCSD(T) and its energies are not those of a DLPNO program at thresholds of the same \
    name.";

/// The warning raised when the `T₁` diagnostic exceeds
/// [`ccsd::T1_DIAGNOSTIC_THRESHOLD`].
pub const T1_WARNING: &str = "CC_T1_DIAGNOSTIC";

/// The warning raised when the unrestricted reference of an open-shell job
/// is spin-contaminated beyond [`SPIN_CONTAMINATION_THRESHOLD`].
pub const SPIN_WARNING: &str = "CC_SPIN_CONTAMINATION";

/// `⟨S²⟩ − S(S + 1)` of the reference determinant above which an open-shell
/// coupled-cluster job warns. The figure the executor's own
/// `SPIN_CONTAMINATION` warning applies to a UHF energy: one determinant,
/// one number, one threshold.
pub const SPIN_CONTAMINATION_THRESHOLD: f64 = 0.1;

/// The reference an open-shell coupled-cluster job runs on, as its result
/// names it.
pub const OPEN_SHELL_REFERENCE: &str = "UHF";

/// The reference of an `ROHF-CCSD` or `ROHF-CCSD(T)` job, as its result
/// names it.
pub const ROHF_REFERENCE: &str = "ROHF";

/// The method names that select the restricted open-shell reference, as the
/// canonical document and the result's level spell them.
pub const ROHF_METHODS: [&str; 2] = ["ROHF-CCSD", "ROHF-CCSD(T)"];

/// What ROHF-referenced coupled cluster is here, as its result states it.
pub const ROHF_SCHEME: &str = "unrestricted spin-orbital CCSD on the ROHF determinant in semicanonical orbitals (each spin's occupied and virtual blocks of its own Fock matrix diagonalised), with (T) in the formulation of Watts, Gauss and Bartlett (J. Chem. Phys. 98, 8718 (1993)), which keeps the term in the occupied-virtual Fock block. It is not PySCF's default ROHF-based (T), which does not semicanonicalise: the two differed by up to 3e-6 Eh on the method's test molecules, and agree to 1e-10 Eh when PySCF's kernel is given the semicanonical orbitals. It is not a spin-restricted or spin-adapted open-shell coupled-cluster variant";

/// What was measured of the factorised open-shell route, as the
/// capabilities document states it.
pub const OPEN_SHELL_FACTORISED_FINDING: &str = "within 3e-16 Eh of the dense unrestricted methods on factors that reproduce the integrals, and within 5e-11 Eh of PySCF; on NH2/cc-pVTZ the admitted CCSD memory fell from 457 to 58 MiB, CCSD took 1.94 s dense and 3.08 s factorised (about 1.6 times slower per iteration), and (T) 1.09 s dense and 0.35 s factorised (about 3 times faster)";

/// The mean field of an ROHF job on each factorised route, as its result
/// states it.
pub const ROHF_FITTED_MEAN_FIELD: &str = "the SCF's own: both spin Fock matrices rebuilt from the ROHF spin densities over the SCF's density fit and transformed to the semicanonical orbitals, with only the fluctuation potential built from the correlation factors; the reference energy is half the trace of P(h + F) over both spins, checked against the SCF's electronic energy";

/// See [`ROHF_FITTED_MEAN_FIELD`].
pub const ROHF_CHOLESKY_MEAN_FIELD: &str = "the factors' own: both spin Fock matrices and the reference energy are built from the Cholesky vectors, so the calculation is coupled cluster of the factorised Hamiltonian on the exact SCF's ROHF determinant; the reference energy differs from the SCF's by the decomposition's error, reported as reference_energy_deviation";

/// What the projected `⟨S²⟩` of an open-shell result is and is not.
pub const PROJECTED_SPIN_MEANING: &str = "the projected value <Phi|S^2 e^T|Phi>, the spin of \
    the coupled-cluster wavefunction as seen from the reference: exactly S(S+1) when that \
    wavefunction is a spin eigenfunction, linear in its contamination, and able to fall below \
    S(S+1). It is not the expectation value <Psi|S^2|Psi>/<Psi|Psi>, nor the response value from \
    a coupled-cluster density, neither of which is computed.";

/// The spins of the four cases of an unrestricted `(T)`, in the order the
/// method reports them.
const SPIN_CASES: [&str; 4] = ["aaa", "aab", "abb", "bbb"];

/// Largest difference, in Hartree, between the reference determinant's
/// electronic energy as the coupled-cluster code recomputes it from the
/// orbitals and integrals and as the SCF reported it.
///
/// Not a convergence tolerance. The two numbers are one determinant's energy
/// in one Hamiltonian and differ by the SCF's own residue, orders of magnitude
/// below this; a wrong one-electron matrix, a reordered orbital set or
/// integrals from another geometry differ by millihartree or more. The value
/// separates those two cases and is the same size as
/// [`cc::CANONICAL_TOLERANCE`], the other statement this path makes about how
/// converged a reference must be.
pub const REFERENCE_ENERGY_TOLERANCE: f64 = 1e-6;

/// Cholesky vectors per basis function a plan prices a Cholesky
/// coupled-cluster job at.
///
/// A planning figure and not a bound: the rank of a decomposition is known
/// only when it has run, and depends on the threshold and the molecule. The
/// factorised methods state their own ceilings at four vectors an orbital;
/// twice that leaves room for a tight threshold. The run does not use it: it
/// refuses before the SCF only what no rank could fit, and the method admits
/// the rank the decomposition reached.
pub const PLANNED_CHOLESKY_VECTORS_PER_FUNCTION: usize = 8;

/// What the mean field of a factorised job is, as its result states it.
pub const FACTORISED_MEAN_FIELD: &str = "the SCF's own: its canonical orbitals and orbital \
    energies, with only the fluctuation potential built from the factors; the reference energy \
    is the sum of h_kk + e_k over the occupied orbitals, checked against the SCF's electronic \
    energy";

/// How a canonical coupled-cluster job reads the two-electron integrals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Route {
    /// The dense exact four-index array.
    Dense,
    /// Three-index factors fitted over the correlation auxiliary basis, on a
    /// density-fitted SCF (`engine.fock = "df"`).
    Fitted,
    /// Pivoted Cholesky vectors at this threshold, in Hartree
    /// (`engine.cholesky_threshold`).
    Cholesky(f64),
}

/// The route a coupled-cluster job takes. Read after [`validate_request`],
/// which refuses the two factorisations together, and a pair-natural-orbital
/// job on the dense route.
pub(crate) fn route(spec: &JobSpec) -> Route {
    if spec.engine.fock.as_deref() == Some("df") {
        Route::Fitted
    } else if let Some(threshold) = spec.engine.cholesky_threshold {
        Route::Cholesky(threshold)
    } else {
        Route::Dense
    }
}

/// The vector counts a factorised job is admitted and planned with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Vectors {
    /// A count the job has no fewer than: what the refusal before the SCF
    /// is decided from.
    pub(crate) admitted: usize,
    /// The count a plan's memory figure is priced at.
    pub(crate) planned: usize,
}

/// The vector counts of a route over `functions` basis functions, or `None`
/// for the dense route. `auxiliary_functions` is the size of the correlation
/// auxiliary basis of a fitted job, which keeps no more vectors than that.
///
/// # Errors
/// Returns [`QError::Internal`] for a fitted route with no auxiliary count.
pub(crate) fn vectors(
    route: Route,
    functions: usize,
    auxiliary_functions: Option<usize>,
) -> Result<Option<Vectors>> {
    match route {
        Route::Dense => Ok(None),
        Route::Fitted => {
            let count = auxiliary_functions.ok_or_else(|| QError::Internal {
                location: "coupled_cluster::vectors".into(),
                message: "a fitted coupled-cluster job reached its admission with no \
                          correlation auxiliary basis resolved"
                    .into(),
            })?;
            Ok(Some(Vectors {
                admitted: count,
                planned: count,
            }))
        }
        Route::Cholesky(_) => {
            let pairs = functions.saturating_mul(functions.saturating_add(1)) / 2;
            Ok(Some(Vectors {
                admitted: 1,
                planned: functions
                    .saturating_mul(PLANNED_CHOLESKY_VECTORS_PER_FUNCTION)
                    .min(pairs)
                    .max(1),
            }))
        }
    }
}

/// [`vectors`] for a resolved job: the route its document names, with the
/// size of the correlation auxiliary basis the resolver settled for a fit.
///
/// # Errors
/// As [`vectors`], and a basis that cannot be built on the molecule.
pub(crate) fn job_vectors(
    spec: &JobSpec,
    correlation_auxiliary: Option<&'static str>,
    mol: &Molecule,
    functions: usize,
) -> Result<Option<Vectors>> {
    let route = route(spec);
    let auxiliary_functions = match (route, correlation_auxiliary) {
        (Route::Fitted, Some(name)) => Some(BasisSet::build(name, mol)?.n_functions()),
        _ => None,
    };
    vectors(route, functions, auxiliary_functions)
}

/// Which coupled-cluster method a job names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Level {
    /// Singles and doubles.
    Ccsd,
    /// Singles and doubles with the perturbative triples correction.
    CcsdT,
    /// Singles and doubles in pair natural orbitals.
    PnoCcsd,
    /// The same with a perturbative triples correction.
    PnoCcsdT,
}

impl Level {
    /// The level a method name spells, case-insensitively, or `None` for
    /// every other method.
    pub(crate) fn parse(method: &str) -> Option<Self> {
        // The ROHF-referenced names are the canonical methods on another
        // determinant ([`rohf_named`] says which a job asked for).
        if method.eq_ignore_ascii_case(ROHF_METHODS[0]) {
            return Some(Self::Ccsd);
        }
        if method.eq_ignore_ascii_case(ROHF_METHODS[1]) {
            return Some(Self::CcsdT);
        }
        [Self::Ccsd, Self::CcsdT, Self::PnoCcsd, Self::PnoCcsdT]
            .into_iter()
            .find(|level| method.eq_ignore_ascii_case(level.label()))
    }

    /// The canonical spelling: what the run id is taken over and what the
    /// result's level reports.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Ccsd => METHODS[0],
            Self::CcsdT => METHODS[1],
            Self::PnoCcsd => PNO_METHODS[0],
            Self::PnoCcsdT => PNO_METHODS[1],
        }
    }

    /// Whether the level is one of the pair-natural-orbital methods.
    pub(crate) const fn is_pno(self) -> bool {
        matches!(self, Self::PnoCcsd | Self::PnoCcsdT)
    }

    /// Whether the level carries a perturbative triples correction.
    pub(crate) const fn has_triples(self) -> bool {
        matches!(self, Self::CcsdT | Self::PnoCcsdT)
    }
}

/// The method names a caller is likely to try for local coupled cluster
/// that this build does not answer to, each with why and what to name
/// instead. `None` for every other name.
pub(crate) fn refused_name(method: &str) -> Option<(&'static str, &'static str)> {
    const DLPNO: &str = "this build's local coupled cluster is PNO-CCSD(T) with \
        method.pno.domains, on engine.fock = \"df\" or engine.cholesky_threshold: domains \
        (Mulliken or differential overlap), local fitting and (T1) exist; the PNO correction, \
        fitting domains and weak-pair triples follow native rules, so numbers differ from \
        ORCA's by about its own truncation error. It is therefore not offered under that name";
    const LMP2: &str = "local MP2 is computed inside every PNO-CCSD and PNO-CCSD(T) job and         reported in its coupled_cluster.pno block (the full-space and the truncated energy and         the correction between them), but the method has no entry point that stops there, and         a job that ran the coupled-cluster iterations to report a second-order energy would         be misnamed";
    let is = |name: &str| method.eq_ignore_ascii_case(name);
    if is("DLPNO-CCSD(T)") || is("DLPNO-CCSD(T0)") || is("DLPNO-CCSD(T1)") {
        Some((DLPNO, PNO_METHODS[1]))
    } else if is("DLPNO-CCSD") {
        Some((DLPNO, PNO_METHODS[0]))
    } else if is("PNO-LMP2") || is("PNO-MP2") || is("DLPNO-MP2") || is("LMP2") {
        Some((LMP2, PNO_METHODS[0]))
    } else {
        None
    }
}

/// The coupled-cluster level a job names, if it names one.
pub(crate) fn requested(spec: &JobSpec) -> Option<Level> {
    Level::parse(&spec.method.method)
}

/// Whether a method name asks for the restricted open-shell reference:
/// `ROHF-CCSD` or `ROHF-CCSD(T)`, case-insensitively.
pub(crate) fn rohf_method(method: &str) -> bool {
    ROHF_METHODS
        .iter()
        .any(|name| method.eq_ignore_ascii_case(name))
}

/// Whether a job asks for coupled cluster on the ROHF determinant.
pub(crate) fn rohf_named(spec: &JobSpec) -> bool {
    rohf_method(&spec.method.method)
}

/// The canonical spelling of a coupled-cluster job's method: what its run
/// id is taken over and what its level reports. The level's own label, or
/// the ROHF-referenced name. `None` for every other job.
pub(crate) fn method_label(spec: &JobSpec) -> Option<&'static str> {
    let level = requested(spec)?;
    Some(if rohf_named(spec) {
        match level {
            Level::CcsdT => ROHF_METHODS[1],
            _ => ROHF_METHODS[0],
        }
    } else {
        level.label()
    })
}

/// Largest difference, in Hartree, a Cholesky job's reference energy built
/// from its vectors may have from the exact SCF's electronic energy before
/// the two are taken for different determinants.
///
/// A decomposition at threshold `δ` reproduces every integral to `δ`
/// (Cauchy–Schwarz on the residual's diagonal), so the two-electron part of
/// a determinant's energy, a sum over pairs of the `N` electrons, is off by
/// at most about `N² δ`. This is that bound beside
/// [`REFERENCE_ENERGY_TOLERANCE`]; like it, it separates a decomposition's
/// error from a wrong determinant and is not a convergence tolerance.
#[must_use]
pub fn reference_energy_bound(threshold: f64, electrons: usize) -> f64 {
    let n = electrons as f64;
    REFERENCE_ENERGY_TOLERANCE + n * n * threshold
}

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

/// The refusal of a pair-natural-orbital job on the dense route, in one
/// wording wherever it is met.
fn refuse_dense_pno(level: Level) -> QError {
    refuse(
        format!(
            "pair-natural-orbital coupled cluster ({}) on the dense-integral route (neither \
             engine.fock = \"df\" nor engine.cholesky_threshold)",
            level.label()
        ),
        "the pair-natural-orbital methods run in projected-atomic-orbital domains from \
         three-index factors, which the dense route does not build: set engine.fock = \"df\" \
         or engine.cholesky_threshold. For the dense array name CCSD or CCSD(T), the \
         canonical methods",
    )
}

/// The door every coupled-cluster request goes through before it is routed.
///
/// A job that names no coupled-cluster method passes untouched. One that does
/// is refused here for everything this build does not compute with it, so the
/// refusal names coupled cluster whichever route the rest of the request
/// would otherwise have taken.
///
/// # Errors
/// Returns [`QError::Unsupported`] naming coupled cluster and the part of the
/// request that cannot be combined with it, and [`QError::InvalidInput`]
/// naming the field for a misplaced `method.pno` block and for a Cholesky
/// threshold above what the factorised methods accept.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    let Some(level) = requested(spec) else {
        if let Some((why, instead)) = refused_name(&spec.method.method) {
            return Err(refuse(
                format!("method.method = {:?}", spec.method.method),
                &format!("{why}. Name {instead}"),
            ));
        }
        if spec.method.pno.is_some() {
            return Err(QError::InvalidInput {
                field: "method.pno".into(),
                message: format!(
                    "the pair-natural-orbital controls belong to {}; method.method is {:?}, \
                     which reads none of them. Drop the block",
                    PNO_METHODS.join(" and "),
                    spec.method.method
                ),
            });
        }
        for (field, given) in [
            ("method.naf_threshold", spec.method.naf_threshold.is_some()),
            ("method.focal_point", spec.method.focal_point.is_some()),
        ] {
            if given {
                return Err(QError::InvalidInput {
                    field: field.into(),
                    message: format!(
                        "{field} belongs to canonical {}; method.method is {:?}, which does \
                         not read it. Drop it",
                        METHODS.join(" and "),
                        spec.method.method
                    ),
                });
            }
        }
        return Ok(());
    };
    let name = level.label();
    refuse_other_hamiltonians(spec, name)?;
    refuse_other_properties(spec, level)?;
    refuse_open_shell(spec, level)?;
    refuse_other_integrals(spec, level)?;
    refuse_other_spaces(spec, level)?;
    refuse_reference_analyses(spec, name)?;
    if level.is_pno() {
        // Last, so that everything refused of every level keeps its own
        // wording on a PNO job that also names no factorisation.
        if route(spec) == Route::Dense {
            return Err(refuse_dense_pno(level));
        }
        pno_controls(level, spec).map(|_| ())
    } else if spec.method.pno.is_some() {
        Err(QError::InvalidInput {
            field: "method.pno".into(),
            message: format!(
                "the pair-natural-orbital controls belong to {}; {name} is the canonical \
                 method and reads none of them. Drop the block, or name PNO-{name}",
                PNO_METHODS.join(" and ")
            ),
        })
    } else {
        Ok(())
    }
}

/// A cell, a retained interaction, an effective core potential, an explicit
/// nuclear model or a functional: each is another Hamiltonian or another
/// reference than the all-electron molecular Hartree–Fock one.
fn refuse_other_hamiltonians(spec: &JobSpec, name: &str) -> Result<()> {
    if crate::periodic::requested(spec) {
        return Err(refuse(
            format!("periodic coupled cluster ({name} with a cell or a crystal format)"),
            "coupled cluster runs on an isolated molecule only; the periodic engines are \
             plane-wave Kohn–Sham DFT (method.method = \"PW-DFT\") and Gaussian Bloch HF, DFT \
             and MP2 (\"GTO-HF\", \"GTO-DFT\", \"GTO-MP2\"), with no coupled-cluster step",
        ));
    }
    if crate::interaction::requested(spec) {
        return Err(refuse(
            format!("coupled cluster ({name}) with a retained interaction (engine.interaction)"),
            "the retained-interaction route runs HF, RHF, UHF, ROHF and MP2 only; \
             drop engine.interaction, or name one of those methods",
        ));
    }
    if spec.method.ecp.is_some() {
        return Err(refuse(
            format!("coupled cluster ({name}) with an effective core potential (method.ecp)"),
            "an ECP is selected by its basis on the ECP routes, which answer coupled cluster \
             by its own names: method.method = \"ECP-CCSD\" or \"ECP-CCSD(T)\" with a \
             def2-SVP/TZVP or LANL2DZ basis",
        ));
    }
    if spec.method.nuclei.is_some() {
        return Err(refuse(
            format!(
                "coupled cluster ({name}) with an explicit nuclear model or an X2C \
                 Hamiltonian (method.nuclei)"
            ),
            "the X2C route runs its own mean-field methods and has no coupled-cluster \
             step; coupled cluster uses the non-relativistic point-nucleus Hamiltonian \
             only in this build",
        ));
    }
    if !spec.method.functional.is_empty() || spec.method.xc.is_some() {
        return Err(refuse(
            format!("coupled cluster ({name}) on a Kohn-Sham reference"),
            "a functional and a coupled-cluster method are two different answers to \
             the correlation problem and this build does not combine them; drop \
             method.functional and method.xc to run on Hartree-Fock orbitals",
        ));
    }
    if !spec.method.solvent.is_empty() {
        admit_environment(
            spec,
            &format!("a solvent model ({:?})", spec.method.solvent),
        )?;
    }
    Ok(())
}

/// Coupled cluster in an environment — a solvent, or external charges — in
/// the PTE scheme: the amplitudes are solved in the Hamiltonian the
/// reference converged in, its reaction field held fixed
/// ([`ReferenceField`]). A single-point energy on every route: each builds
/// its mean field from the one-electron Hamiltonian it is handed (the dense
/// routes, the Cholesky and fitted ROHF ones) or takes the SCF's own orbital
/// energies (the factorised closed-shell and UHF routes and the
/// pair-natural-orbital methods), and both are the solvated reference's.
/// Frozen natural orbitals and the focal-point composite, which re-run
/// stages of their own, are not offered in a field.
///
/// # Errors
/// [`QError::Unsupported`] naming `environment` and what the job asks for
/// beside it.
pub(crate) fn admit_environment(spec: &JobSpec, environment: &str) -> Result<()> {
    const HINT: &str = "coupled cluster in an environment is a single-point energy: the \
        amplitudes are solved with the reference's reaction field (or the charges' potential) \
        in the one-electron Hamiltonian, held fixed (the PTE scheme). It runs for CCSD and \
        CCSD(T) on a closed shell, on the UHF determinant of an open shell and on the ROHF one \
        (ROHF-CCSD, ROHF-CCSD(T)), over the dense integrals or from factors, and for the \
        pair-natural-orbital methods. Run that job, run the other one in the gas phase, or \
        MP2, HF or Kohn-Sham in the environment";
    let name = spec.method.method.trim().to_ascii_uppercase();
    let refusal = |why: String| {
        refuse(
            format!("coupled cluster ({name}) with {environment} {why}"),
            HINT,
        )
    };
    if spec.task.prop != "energy" {
        return Err(refusal(format!("and task.prop = {:?}", spec.task.prop)));
    }
    if spec.method.fno_threshold.is_some() {
        return Err(refusal("and method.fno_threshold".into()));
    }
    if spec.method.focal_point.is_some() {
        return Err(refusal("and method.focal_point".into()));
    }
    Ok(())
}

/// The field a coupled-cluster job's reference converged in, for solving
/// the amplitudes in the same Hamiltonian (the PTE scheme).
///
/// The method builds its Fock operator from a one-electron Hamiltonian and
/// the integrals. With `potential` — the environment's Fock term at the
/// converged density — added to that Hamiltonian, the operator is the one
/// the reference's orbitals diagonalise, so the Brillouin condition holds
/// and `(T)` sees a canonical reference. The field is then **held fixed**:
/// the correlated density does not polarise the environment.
///
/// The method also recomputes the reference energy and holds it against the
/// SCF's. With the potential in the Hamiltonian it finds `Tr(P V)` where the
/// SCF holds the term's own energy (half the charges' interaction, for a
/// reaction field): `energy_offset` is the difference, added to the SCF's
/// electronic energy before the comparison.
#[derive(Debug, Clone)]
pub(crate) struct ReferenceField {
    /// The environment's Fock contribution at the converged density.
    pub(crate) potential: qemicore_tensor::dense::Matrix<f64>,
    /// `Tr(P V)` less the energy the term contributed to the SCF.
    pub(crate) energy_offset: f64,
}

impl ReferenceField {
    /// The field of `term` at the reference's density: the spin-summed
    /// density of a closed shell, or the two spin densities of an open one.
    ///
    /// A reaction field and a set of charges act on the total density and on
    /// both spins alike, so one potential enters the one-electron
    /// Hamiltonian the two spins share. A term whose two spin potentials
    /// differ is not an environment in that sense and is refused.
    ///
    /// # Errors
    /// The term's own failures, and [`QError::Internal`] for a term with a
    /// spin-dependent potential.
    pub(crate) fn of(
        ctx: &Ctx,
        term: &dyn qemicore_scf::fock::FockContribution,
        density: &qemicore_scf::fock::Density<'_>,
    ) -> Result<Self> {
        let evaluated = term.evaluate(ctx, density)?;
        let total = density.total()?;
        let potential = match evaluated.fock {
            Some(fock) => {
                let (alpha, beta) = (fock.alpha(), fock.beta());
                let apart = alpha
                    .as_slice()
                    .iter()
                    .zip(beta.as_slice())
                    .fold(0.0_f64, |worst, (a, b)| worst.max((a - b).abs()));
                if apart.is_nan() || apart > SPIN_FIELD_TOLERANCE {
                    return Err(QError::Internal {
                        location: "coupled_cluster::ReferenceField::of".into(),
                        message: format!(
                            "the environment term {:?} gives the two spins potentials that                              differ by {apart:.3e} Eh; a coupled-cluster reference field is                              one potential in the one-electron Hamiltonian both spins share",
                            term.name()
                        ),
                    });
                }
                alpha.clone()
            }
            None => qemicore_tensor::dense::Matrix::zeros(total.rows(), total.cols()),
        };
        let energy_offset =
            qemicore_scf::driver::trace_product(&total, &potential) - evaluated.energy;
        Ok(Self {
            potential,
            energy_offset,
        })
    }

    /// The one-electron Hamiltonian and the SCF electronic energy a
    /// coupled-cluster stage is given: the gas-phase ones, or — in a field —
    /// the Hamiltonian with the potential in it and the energy the method
    /// then recomputes for the reference determinant.
    ///
    /// # Errors
    /// A potential of another shape than the Hamiltonian.
    fn apply(
        field: Option<&Self>,
        gas_phase: qemicore_tensor::dense::Matrix<f64>,
        electronic: f64,
    ) -> Result<(qemicore_tensor::dense::Matrix<f64>, f64)> {
        Ok(match field {
            None => (gas_phase, electronic),
            Some(field) => (
                gas_phase.axpy(1.0, &field.potential)?,
                electronic + field.energy_offset,
            ),
        })
    }
}

/// Largest difference, in Hartree, between the two spin potentials of a term
/// taken for one field ([`ReferenceField::of`]).
const SPIN_FIELD_TOLERANCE: f64 = 1e-10;

/// Anything but the energy — and, for canonical CCSD alone, the excited
/// states built on its amplitudes, which [`crate::excitations`] has already
/// admitted or refused in its own words.
fn refuse_other_properties(spec: &JobSpec, level: Level) -> Result<()> {
    if spec.task.prop == "energy"
        || (level == Level::Ccsd && crate::excitations::requested(spec))
        || crate::field_dipole::property_requested(spec)
    {
        return Ok(());
    }
    // Canonical CCSD and CCSD(T) are differentiated numerically, as total
    // energies; that route's own door refuses what it does not run (a
    // factorised route, IR or Raman intensities) in its own words.
    if !level.is_pno()
        && crate::numerical_derivatives::PROPERTIES.contains(&spec.task.prop.as_str())
    {
        return Ok(());
    }
    Err(refuse(
        format!(
            "task.prop = {:?} with coupled cluster ({})",
            spec.task.prop,
            level.label()
        ),
        "for canonical CCSD and CCSD(T) task.prop = \"energy\" and the numerical \
         derivatives (\"gradient\", \"optimize\", \"saddle\", \"irc\", \"frequencies\": \
         central differences of the coupled-cluster total energy), the finite-field \
         \"dipole\" and \"polarizability\" are implemented, and for CCSD \"excitations\" \
         (EOM-CCSD); PNO-CCSD and PNO-CCSD(T) compute the energy only, since their \
         truncation thresholds make the surface non-differentiable. No analytic \
         coupled-cluster gradient, response or relaxed density exists in this build, so a \
         hyperpolarizability, an anharmonic analysis or an elastic band is refused, \
         and a resource or dynamics estimate is made for the Hamiltonian, not for a \
         coupled-cluster energy",
    ))
}

/// The subject of an open-shell route's refusal: the open shell, or the
/// closed shell run on the UHF determinant by `method.reference`.
fn open_shell_subject(spec: &JobSpec, name: &str, on_uhf: bool) -> String {
    if on_uhf {
        format!(
            "coupled cluster on the UHF determinant of a closed shell ({name} with \
             method.reference = \"uhf\")"
        )
    } else {
        format!(
            "open-shell coupled cluster ({name} at multiplicity {})",
            spec.mol.mult
        )
    }
}

/// What an open shell cannot be combined with.
///
/// A multiplicity above one is not itself refused: canonical `CCSD` and
/// `CCSD(T)` then run unrestricted on a UHF reference, and the
/// ROHF-referenced names on the restricted open-shell one, over the dense
/// integrals or from fitted or Cholesky factors. Refused here, by name, is
/// everything those routes do not have: the pair-natural-orbital methods,
/// the EOM-CCSD states, an integral-direct reference with no decomposition
/// behind it, frozen natural orbitals on factors, every property but the
/// energy on factors or on an ROHF reference, and the ROHF names on a
/// closed shell.
fn refuse_open_shell(spec: &JobSpec, level: Level) -> Result<()> {
    let rohf = rohf_named(spec);
    let name = method_label(spec).unwrap_or(level.label());
    // A closed shell on the UHF determinant (`method.reference = "uhf"`)
    // runs the unrestricted methods: what they do not combine with applies.
    // Only canonical CCSD and CCSD(T) read the member; on any other name
    // `crate::reference` refuses it in its own words.
    let on_uhf = !rohf && !level.is_pno() && crate::reference::unrestricted(spec)?;
    if spec.mol.mult == 1 && !on_uhf {
        if rohf {
            return Err(refuse(
                format!("coupled cluster on an ROHF reference ({name}) at multiplicity 1"),
                "a closed shell has no restricted open-shell determinant: its ROHF solution \
                 is the RHF one, and the job would be the closed-shell method under another \
                 name. Name CCSD or CCSD(T)",
            ));
        }
        return Ok(());
    }
    let subject = open_shell_subject(spec, name, on_uhf);
    if level.is_pno() {
        return Err(refuse(subject, OPEN_SHELL_HINT));
    }
    if crate::excitations::requested(spec) {
        return Err(refuse(
            format!("{subject} with task.prop = \"excitations\" (EOM-CCSD)"),
            "the EOM-CCSD equations are implemented on a closed-shell CCSD ground state only; \
             an open-shell job computes the UCCSD or UCCSD(T) energy (task.prop = \"energy\")",
        ));
    }
    let fock = spec.engine.fock.as_deref();
    let cholesky = spec.engine.cholesky_threshold;
    if fock == Some("direct") && cholesky.is_none() {
        return Err(refuse(
            format!("{subject} with engine.fock = \"direct\""),
            OPEN_SHELL_DIRECT_HINT,
        ));
    }
    let factorised = fock == Some("df") || cholesky.is_some();
    let on = if rohf {
        "on an ROHF reference"
    } else {
        "from three-index factors (engine.fock = \"df\" or engine.cholesky_threshold)"
    };
    if (factorised || rohf) && spec.task.prop != "energy" {
        return Err(refuse(
            format!("{subject} {on} with task.prop = {:?}", spec.task.prop),
            "the factorised open-shell routes and the ROHF-referenced methods compute the \
             energy and nothing else: the numerical derivatives and the finite-field \
             properties re-run the dense UHF-referenced method at every displacement, and \
             neither was validated on these. Request task.prop = \"energy\", or run the \
             property with CCSD or CCSD(T) over the dense array",
        ));
    }
    if factorised && let Some(threshold) = spec.method.fno_threshold {
        return Err(refuse(
            format!(
                "{subject} {on} with frozen natural orbitals (method.fno_threshold = \
                 {threshold:e})"
            ),
            "the open-shell truncation is implemented over the dense array only \
             (cc::frozen_natural::run_unrestricted); no factorised open-shell form exists. \
             Drop method.fno_threshold, or engine.fock and engine.cholesky_threshold",
        ));
    }
    if factorised || rohf {
        for (field, given) in [
            ("method.fno_threshold", spec.method.fno_threshold.is_some()),
            ("method.naf_threshold", spec.method.naf_threshold.is_some()),
            ("method.focal_point", spec.method.focal_point.is_some()),
            (
                "a basis-set ladder (method.basis)",
                spec.method.basis.contains('['),
            ),
        ] {
            if given {
                return Err(refuse(
                    format!("{subject} {on} with {field}"),
                    "the truncations, ladders and composites of an open-shell coupled-cluster \
                     energy run the UHF-referenced method over the dense array at every step, \
                     which is what they were validated with; on factors and on the \
                     semicanonical ROHF route only the single-basis energy in the full \
                     virtual space is offered. Drop it, or run CCSD or CCSD(T) over the dense \
                     array",
                ));
            }
        }
    }
    if let Some(convention) = spec.engine.rohf_convention.as_deref() {
        return Err(refuse(
            format!("{subject} with engine.rohf_convention = {convention:?}"),
            "the convention is a control of the X2C and retained-interaction ROHF orbital \
             spectra and selects no reference here. Open-shell CCSD and CCSD(T) run on the \
             UHF determinant; the ROHF one is selected by the method's name, ROHF-CCSD or \
             ROHF-CCSD(T), whose semicanonical energies do not depend on a convention. Drop \
             engine.rohf_convention",
        ));
    }
    Ok(())
}

/// Why a pair-natural-orbital method is refused an open shell; shared with
/// the executor's own flavour decision so the two cannot word it differently.
pub(crate) const OPEN_SHELL_HINT: &str = "the pair-natural-orbital methods run on a closed-shell \
    RHF reference only. Canonical CCSD and CCSD(T) run unrestricted on an open shell (UCCSD and \
    UCCSD(T) on the UHF reference): name CCSD or CCSD(T)";

/// Why an open shell on an integral-direct reference needs a decomposition.
const OPEN_SHELL_DIRECT_HINT: &str = "an integral-direct reference holds no four-index array \
    for the dense unrestricted equations to read, and none is built behind it. Add \
    engine.cholesky_threshold: the vectors are then decomposed integral-directly and the \
    factorised unrestricted equations (cc::unrestricted::factorized) run from them. Or set \
    engine.fock to \"df\" for the density-fitted route, or leave it unset for the dense one";

/// The integral representations a level does not read. An unknown
/// `engine.fock` spelling, and an `engine.auxiliary` with no fitted build to
/// use it, are left to the resolver, which refuses both by field.
///
/// Every level also runs from fitted or Cholesky factors ([`Route`]), and is
/// refused only what neither route is: an integral-direct reference with no
/// decomposition behind it, both factorisations at once, and a correlation
/// auxiliary basis with no fit to use it. A pair-natural-orbital level is
/// further refused the dense route, which its model has no form for, by
/// [`validate_request`] itself.
fn refuse_other_integrals(spec: &JobSpec, level: Level) -> Result<()> {
    let name = level.label();
    let fock = spec.engine.fock.as_deref();
    let cholesky = spec.engine.cholesky_threshold;
    match (fock, cholesky) {
        (Some("direct"), None) => {
            return Err(refuse(
                format!("coupled cluster ({name}) with engine.fock = \"direct\""),
                "an integral-direct reference holds no four-index array for the dense amplitude \
                 equations to read, and none is built behind it. Add \
                 engine.cholesky_threshold: the Cholesky vectors are then decomposed \
                 integral-directly and the factorised equations run from them. Or set \
                 engine.fock to \"df\" for the density-fitted route, or leave it unset for \
                 the dense one",
            ));
        }
        (Some("df"), Some(threshold)) => {
            return Err(refuse(
                format!(
                    "coupled cluster ({name}) with engine.fock = \"df\" and a Cholesky \
                     factorization (engine.cholesky_threshold = {threshold:e})"
                ),
                "two factorisations of the same correlation integrals: the density-fitted \
                 route reads them from the RI set (engine.auxiliary_correlation) and the \
                 Cholesky route from the decomposition. Drop engine.cholesky_threshold for the \
                 fitted route, or engine.fock for the Cholesky one",
            ));
        }
        _ => {}
    }
    if let Some(threshold) = cholesky
        && threshold > factorized::MAX_CHOLESKY_THRESHOLD
    {
        return Err(QError::InvalidInput {
            field: "engine.cholesky_threshold".into(),
            message: format!(
                "coupled cluster ({name}) from Cholesky vectors accepts a threshold of at most \
                 {:e} Eh: above it an integral's error is the size of a pair correlation \
                 energy, and the factors describe some other molecule; got {threshold:e}",
                factorized::MAX_CHOLESKY_THRESHOLD
            ),
        });
    }
    if fock != Some("df")
        && let Some(value) = spec.engine.auxiliary_correlation.as_deref()
    {
        return Err(refuse(
            format!("coupled cluster ({name}) with engine.auxiliary_correlation = {value:?}"),
            "a correlation auxiliary basis is read by the density-fitted route only. Set \
             engine.fock to \"df\", or drop it",
        ));
    }
    Ok(())
}

/// The thresholds of a frozen-natural-orbital coupled-cluster job.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FnoControls {
    /// `method.fno_threshold`.
    pub(crate) threshold: f64,
    /// `method.naf_threshold`.
    pub(crate) auxiliary_threshold: Option<f64>,
}

impl FnoControls {
    fn settings(self, level: Level) -> FnoSettings {
        FnoSettings {
            threshold: self.threshold,
            auxiliary_threshold: self.auxiliary_threshold,
            triples: level.has_triples(),
        }
    }
}

/// The frozen-natural-orbital controls of a coupled-cluster job, when it
/// asks for the truncation: the positive list of what it runs with.
///
/// Canonical `CCSD` and `CCSD(T)`, the energy only, in one basis set; on a
/// closed shell over any of the three integral routes, on a UHF-referenced
/// open shell over the dense array, which [`refuse_open_shell`] has already
/// held it to.
/// Natural auxiliary functions further need the truncation itself, a closed
/// shell and the fitted route.
///
/// # Errors
/// [`QError::Unsupported`] naming the combination, and
/// [`QError::InvalidInput`] naming the field for a threshold out of range.
pub(crate) fn fno_controls(spec: &JobSpec) -> Result<Option<FnoControls>> {
    let Some(level) = requested(spec) else {
        return Ok(None);
    };
    let name = level.label();
    let auxiliary_threshold = spec.method.naf_threshold;
    let Some(threshold) = spec.method.fno_threshold else {
        if let Some(value) = auxiliary_threshold {
            return Err(refuse(
                format!(
                    "natural auxiliary functions with coupled cluster ({name}, \
                     method.naf_threshold = {value:e}) without frozen natural orbitals"
                ),
                "the auxiliary functions are chosen in the retained orbital space of a \
                 frozen-natural-orbital job, and the second-order correction that covers \
                 them is that job's; no entry point runs them alone. Add \
                 method.fno_threshold, or drop method.naf_threshold",
            ));
        }
        return Ok(None);
    };
    let subject = format!(
        "frozen natural orbitals with coupled cluster ({name}, method.fno_threshold = \
         {threshold:e})"
    );
    if level.is_pno() {
        return Err(refuse(
            format!("{subject}: a pair-natural-orbital method"),
            "the pair-natural-orbital methods truncate the virtual space pair by pair \
             with their own thresholds (method.pno) and their own second-order correction; \
             a second truncation under them is not implemented. Drop method.fno_threshold, \
             or name CCSD or CCSD(T)",
        ));
    }
    if spec.task.prop != "energy" {
        return Err(refuse(
            format!("{subject} with task.prop = {:?}", spec.task.prop),
            "the truncated space is chosen by a threshold on the MP2 density of each \
             calculation, so the energy is not a smooth function of the geometry or of a \
             field, and the EOM-CCSD states are not built in it. Only task.prop = \
             \"energy\" runs with method.fno_threshold",
        ));
    }
    if spec.method.basis.contains('[') {
        return Err(refuse(
            format!("{subject} on a basis-set ladder ({})", spec.method.basis),
            "each rung would be truncated at its own retained count and the X^-3 form \
             would extrapolate two truncation errors with the basis-set one; the \
             combination is not validated. Name one basis set, or drop \
             method.fno_threshold",
        ));
    }
    if spec.method.focal_point.is_some() {
        return Err(refuse(
            format!("{subject} in a focal-point composite (method.focal_point)"),
            "the composite's increment is the coupled-cluster correlation energy less the \
             MP2 one in the same space, and with a truncation the two are no longer in \
             the same space; the combination is not validated. Drop one of the two",
        ));
    }
    if !(threshold > 0.0 && threshold < 1.0) {
        return Err(QError::InvalidInput {
            field: "method.fno_threshold".into(),
            message: format!(
                "a frozen-natural-orbital threshold is an occupation strictly between 0 and \
                 1, typically 1e-4 to 1e-5; got {threshold:e}"
            ),
        });
    }
    if let Some(value) = auxiliary_threshold {
        admit_auxiliary(spec, name, value)?;
    }
    Ok(Some(FnoControls {
        threshold,
        auxiliary_threshold,
    }))
}

/// What natural auxiliary functions run with, beside the truncation itself:
/// a closed shell on the fitted route, and a positive threshold.
fn admit_auxiliary(spec: &JobSpec, name: &str, value: f64) -> Result<()> {
    let subject = format!(
        "natural auxiliary functions with coupled cluster ({name}, method.naf_threshold = \
         {value:e})"
    );
    if spec.mol.mult != 1 {
        return Err(refuse(
            format!(
                "{subject} on an open shell (multiplicity {})",
                spec.mol.mult
            ),
            "the functions are chosen in the retained space of a frozen-natural-orbital \
             job on a density fit, and the open-shell truncation runs over the dense array \
             only; no open-shell form of them exists. Drop method.naf_threshold",
        ));
    }
    if spec.engine.fock.as_deref() != Some("df") {
        return Err(refuse(
            format!("{subject} without engine.fock = \"df\""),
            "the functions truncate a density fit: the dense route holds no factors, and a \
             Cholesky decomposition is already as short as its threshold allows — lower its \
             rank with engine.cholesky_threshold instead. Set engine.fock to \"df\", or drop \
             method.naf_threshold",
        ));
    }
    if !(value.is_finite() && value > 0.0) {
        return Err(QError::InvalidInput {
            field: "method.naf_threshold".into(),
            message: format!(
                "a natural-auxiliary-function threshold is a positive eigenvalue in Hartree, \
                 typically 1e-2 to 5e-2; got {value:e}"
            ),
        });
    }
    Ok(())
}

/// Truncations and extrapolations of the orbital space: frozen natural
/// orbitals and natural auxiliary functions ([`fno_controls`]), a basis-set
/// ladder, and a focal-point composite ([`crate::focal_point`]), each
/// admitted for the combinations it was validated with and refused, by
/// name, for the rest.
fn refuse_other_spaces(spec: &JobSpec, level: Level) -> Result<()> {
    let name = level.label();
    fno_controls(spec)?;
    if spec.method.basis.contains('[') {
        let subject = format!(
            "complete-basis-set extrapolation of a coupled-cluster energy ({name}/{})",
            spec.method.basis
        );
        if level.is_pno() {
            return Err(refuse(
                format!("{subject}: a pair-natural-orbital method"),
                "the ladder's lower rungs run canonical CCSD and CCSD(T) only: a \
                 pair-natural-orbital rung would bring its own truncation error to the \
                 extrapolation, which is not validated. Name one basis set, or CCSD or \
                 CCSD(T)",
            ));
        }
        if spec.task.prop != "energy" {
            return Err(refuse(
                format!("{subject} with task.prop = {:?}", spec.task.prop),
                "every rung would have to be re-run for each state, displacement or field; \
                 only task.prop = \"energy\" is extrapolated. Name one basis set",
            ));
        }
        if let Some(threshold) = spec.engine.cholesky_threshold {
            return Err(refuse(
                format!(
                    "{subject} from Cholesky vectors (engine.cholesky_threshold = \
                     {threshold:e})"
                ),
                "the ladder's rungs run over the dense array or, with engine.fock = \
                 \"df\", each over its own matched RI set; a decomposition per rung is not \
                 wired. Drop engine.cholesky_threshold, or name one basis set",
            ));
        }
        if spec.method.focal_point.is_some() {
            return Err(refuse(
                format!("{subject} in a focal-point composite (method.focal_point)"),
                "the composite takes its coupled-cluster increment from one basis set, \
                 method.basis, and its ladder is method.focal_point.basis. Name one basis \
                 set in method.basis",
            ));
        }
    }
    crate::focal_point::validate_request(spec, level)
}

/// Everything a job can ask for that is computed from the reference: its
/// density, its orbitals, or fragments of it.
fn refuse_reference_analyses(spec: &JobSpec, name: &str) -> Result<()> {
    let task = &spec.task;
    let asked = [
        ("task.counterpoise", task.counterpoise.is_some()),
        ("task.split_calibration", task.split_calibration.is_some()),
        ("task.active_space", task.active_space.is_some()),
        ("task.encoding", task.encoding.is_some()),
        ("task.spectral", task.spectral.is_some()),
        ("task.sparsity", task.sparsity.is_some()),
        ("task.dynamics", task.dynamics.is_some()),
        ("task.localize", task.localize.is_some()),
        // On an EOM-CCSD job the member labels the excited states
        // (`excitations::StateSymmetry`), which is the method's own result.
        (
            "task.irreps",
            task.irreps && !crate::excitations::requested(spec),
        ),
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
        ("task.cubes", !task.cubes.is_empty()),
        ("task.molden", task.molden),
    ];
    match asked.iter().find(|(_, set)| *set) {
        None => Ok(()),
        Some((field, _)) => Err(refuse(
            format!("{field} on a coupled-cluster job ({name})"),
            "a coupled-cluster job computes the energy and nothing else in this build. \
             Fragment, active-space and resource machinery runs HF and MP2 only, and a \
             density analysis or an orbital export here would describe the \
             Hartree-Fock reference under a coupled-cluster level. Request it on an \
             RHF job",
        )),
    }
}

/// The sizes a factorised workspace is counted from, taking every basis
/// function as a molecular orbital.
fn dimensions(functions: usize, occupied: usize, frozen_core: usize, vectors: usize) -> Dimensions {
    Dimensions {
        basis_functions: functions,
        orbitals: functions,
        active_occupied: occupied.saturating_sub(frozen_core),
        virtuals: functions.saturating_sub(occupied),
        vectors,
    }
}

/// The factorised methods' own reservations for a shape: CCSD's, and
/// `(T)`'s when the level has one.
fn factorised_bytes(level: Level, shape: Dimensions) -> Result<(u64, Option<u64>)> {
    let threads = rayon::current_num_threads();
    let singles_doubles =
        factorized::ccsd::workspace_bytes(shape, CcsdSettings::default().diis_space, threads)?;
    let perturbative = level
        .has_triples()
        .then(|| factorized::triples::workspace_bytes(shape, threads))
        .transpose()?;
    Ok((singles_doubles, perturbative))
}

/// The settings a PNO job runs with, at the triples mode its level implies.
fn pno_settings(level: Level, pno: Option<&PnoControls>) -> PnoSettings {
    let settings = pno.map_or_else(PnoSettings::default, |controls| controls.settings);
    let triples = match (level.has_triples(), settings.triples) {
        (false, _) => pno::Triples::None,
        (true, pno::Triples::None) => pno::Triples::Canonical,
        (true, mode) => mode,
    };
    PnoSettings {
        triples,
        ..settings
    }
}

/// The preparation a domain-based PNO job's method admits before anything
/// about its pairs is known — [`domain::workspace_bytes`] for a global fit,
/// [`domain::local_fit_workspace_bytes`] for a local one — and what the
/// method holds against [`factorized::MAX_WORKSPACE_BYTES`] first.
fn domain_preparation_bytes(domains: &DomainControls, shape: Dimensions) -> Result<u64> {
    match domains.fit {
        Fit::Global => domain::workspace_bytes(shape),
        Fit::Local => domain::local_fit_workspace_bytes(shape),
    }
}

/// The domains a PNO job runs with: the resolved ones, or the method's
/// defaults where a caller holds no resolved controls.
fn domains_of(pno: Option<&PnoControls>) -> DomainControls {
    pno.map_or_else(DomainControls::default, |controls| controls.domains)
}

/// Bytes a domain-based PNO stage is planned at, beside the reference:
/// the method's preparation; for a global fit the factors the caller holds
/// and, for canonical `(T)`, the dense amplitudes it back-rotates with the
/// factorised triples' own workspace; for a local fit the raw three-centre
/// integrals, the metric and the auxiliary atom labels the caller holds.
///
/// The pair spaces' storage is admitted by the method once the domains are
/// built and is not in this figure: it is not known from the counts.
fn domain_stage_bytes(
    level: Level,
    pno: Option<&PnoControls>,
    domains: &DomainControls,
    shape: Dimensions,
) -> Result<u64> {
    let overflow = || QError::InvalidInput {
        field: "plan.memory".into(),
        message: "domain PNO workspace overflow".into(),
    };
    let preparation = domain_preparation_bytes(domains, shape)?;
    let (n, nbf) = (shape.vectors as u128, shape.basis_functions as u128);
    let held = match domains.fit {
        Fit::Global => {
            let factors = n * nbf * nbf * 8;
            let triples = if pno_settings(level, pno).triples == pno::Triples::Canonical {
                let (o, v) = (shape.active_occupied as u128, shape.virtuals as u128);
                // Rounded up to a mebibyte, as the method admits it.
                let dense = (2 * (o * o * v * v + o * v) * 8).div_ceil(1 << 20) << 20;
                dense
                    + u128::from(factorized::triples::workspace_bytes(
                        shape,
                        rayon::current_num_threads(),
                    )?)
            } else {
                0
            };
            factors + triples
        }
        Fit::Local => n * nbf * nbf * 8 + n * n * 8 + n * 8,
    };
    u64::try_from(held)
        .ok()
        .and_then(|held| held.checked_add(preparation))
        .ok_or_else(overflow)
}

/// The grid the differential-overlap criterion integrates on: the molecular
/// DFT grid at its default settings, which integrates an atom-centred
/// Gaussian on water to `2e-8`, far inside the method's
/// [`domain::GRID_NORM_TOLERANCE`].
#[must_use]
pub fn criterion_grid_settings() -> GridSettings {
    GridSettings::medium()
}

/// Bytes a point of the criterion's grid holds beside its basis values: the
/// point (three doubles), its weight, its owning atom and its weight before
/// the Becke partition.
pub const GRID_BYTES_PER_POINT: u64 = 48;

/// Bytes the differential-overlap criterion's grid and the basis values on
/// it are planned at, held for the whole of the method's call: at most
/// [`GridSettings::pruned_points`] points of [`criterion_grid_settings`] for
/// `mol`, each [`GRID_BYTES_PER_POINT`] plus `8·nbf` bytes of values. Zero
/// for every other job. The criterion's own pass over the grid (the
/// coefficients and one chunk's values) is admitted by the method and is not
/// in this figure, as the pair spaces are not.
///
/// It is also the criterion's refusal, given from the plan and before the
/// SCF alike: the grid's atomic data cover H–La and Hf–Rn.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an element outside H–La, Hf–Rn under the
/// differential-overlap criterion, and [`QError::InvalidInput`] if a count
/// overflows.
pub(crate) fn criterion_grid_bytes(
    level: Level,
    pno: Option<&PnoControls>,
    mol: &Molecule,
    functions: usize,
) -> Result<u64> {
    let overlap = level.is_pno()
        && pno.is_some_and(|controls| controls.domains.criterion == Criterion::DifferentialOverlap);
    if !overlap {
        return Ok(0);
    }
    if let Some(atom) = mol
        .atoms
        .iter()
        .find(|atom| !qemicore_dft::grid::has_reviewed_atomic_data(atom.z))
    {
        return Err(refuse(
            format!(
                "differential-overlap domains (method.pno.domains.criterion = \
                 \"differential_overlap\") on a molecule with an atom of Z = {} ({})",
                atom.z,
                level.label()
            ),
            "the criterion integrates on the molecular DFT grid, whose reviewed atomic data \
             cover H-La and Hf-Rn; use criterion = \"mulliken\" (the default) for this molecule",
        ));
    }
    let points = criterion_grid_settings().pruned_points(mol)?;
    u64::try_from(points)
        .ok()
        .zip(u64::try_from(functions).ok())
        .and_then(|(points, nbf)| {
            nbf.checked_mul(8)?
                .checked_add(GRID_BYTES_PER_POINT)?
                .checked_mul(points)
        })
        .ok_or_else(|| QError::InvalidInput {
            field: "plan.memory".into(),
            message: "differential-overlap grid byte count overflow".into(),
        })
}

/// The refusal for a problem too large for the form the job runs in, from
/// the counts alone, so that a job is turned away before its SCF rather than
/// after.
///
/// For the dense route the ceiling is on correlated orbitals,
/// [`cc::MAX_ACTIVE_ORBITALS`]. For a factorised one (`vectors` given) it is
/// each method's own `workspace_bytes` against
/// [`factorized::MAX_WORKSPACE_BYTES`], at the vector count the job is
/// admitted with ([`Vectors::admitted`]).
///
/// The count is of basis functions; the method's own ceiling is on molecular
/// orbitals, of which there are no more than functions. A basis whose overlap
/// loses functions to near-linear dependence could therefore pass the method
/// and not this check; it is refused all the same, so that a plan made from
/// the count and the run it describes agree.
///
/// `occupied` is `[α, β]`. Unequal counts are an open shell, which runs the
/// unrestricted dense form: its ceiling is
/// [`unrestricted::MAX_ACTIVE_ORBITALS`] correlated orbitals of each spin,
/// and a frozen core above the β occupation — which the one count applied to
/// both spins cannot freeze — is refused here too.
///
/// # Errors
/// Returns [`QError::Unsupported`] naming the ceiling.
pub(crate) fn admit_size(
    level: Level,
    pno: Option<&PnoControls>,
    fno: Option<FnoControls>,
    functions: usize,
    occupied: impl Into<Occupied>,
    frozen_core: usize,
    vectors: Option<usize>,
) -> Result<()> {
    let correlated = functions.saturating_sub(frozen_core);
    let occupied = occupied.into();
    if occupied.open() {
        return admit_open_shell(level, functions, occupied.counts, frozen_core, vectors);
    }
    let occupied = occupied.counts[0];
    let Some(vectors) = vectors else {
        if correlated <= cc::MAX_ACTIVE_ORBITALS {
            return Ok(());
        }
        return Err(refuse(
            format!(
                "coupled cluster ({}) over {correlated} correlated orbitals ({functions} basis \
                 functions less {frozen_core} frozen core)",
                level.label()
            ),
            &format!(
                "the dense form holds the molecular-orbital integrals as four-index arrays \
                 and accepts at most {} correlated orbitals. Canonical CCSD and CCSD(T) also \
                 run from three-index factors, which form no such array and are bounded by \
                 their own storage instead: set engine.fock to \"df\", or \
                 engine.cholesky_threshold. Otherwise use a smaller basis or a frozen core",
                cc::MAX_ACTIVE_ORBITALS
            ),
        ));
    };
    let shape = dimensions(functions, occupied, frozen_core, vectors);
    // With frozen natural orbitals the retained count is not known yet: the
    // preparation is held to the ceiling at the full count, and the methods
    // at the smallest space a truncation can leave, one virtual. They admit
    // their own reservations at the count found.
    let preparation = fno
        .map(|fno| fno_preparation_bytes(fno, shape))
        .transpose()?;
    let admitted = if fno.is_some() {
        Dimensions {
            orbitals: occupied + 1,
            virtuals: 1,
            ..shape
        }
    } else {
        shape
    };
    let (singles_doubles, perturbative) = if level.is_pno() {
        (domain_preparation_bytes(&domains_of(pno), shape)?, None)
    } else {
        factorised_bytes(level, admitted)?
    };
    for (method, bytes) in [
        ("frozen-natural-orbital preparation", preparation),
        (
            if level.is_pno() { "PNO" } else { "CCSD" },
            Some(singles_doubles),
        ),
        ("(T)", perturbative),
    ] {
        let Some(bytes) = bytes else { continue };
        if bytes > factorized::MAX_WORKSPACE_BYTES {
            return Err(refuse(
                format!(
                    "factorised coupled cluster ({}) over {} correlated occupied and {} virtual \
                     orbitals and at least {vectors} vectors: its {method} workspace is {bytes} \
                     bytes",
                    level.label(),
                    shape.active_occupied,
                    shape.virtuals
                ),
                &format!(
                    "the factorised form stores no v^4 or nbf^4 array but does store the \
                     integral blocks with three virtual indices, and is admitted for at most \
                     {} bytes. Use a smaller basis or a frozen core; a larger problem needs a \
                     reduced-scaling local method this build does not have",
                    factorized::MAX_WORKSPACE_BYTES
                ),
            ));
        }
    }
    Ok(())
}

/// Bytes a factorised frozen-natural-orbital job holds before its
/// coupled-cluster methods run: the MP2 preparation in the full virtual
/// space and, with natural auxiliary functions, their step, counted at the
/// shape given.
fn fno_preparation_bytes(fno: FnoControls, shape: Dimensions) -> Result<u64> {
    let threads = rayon::current_num_threads();
    let preparation = frozen_natural::preparation_bytes(shape, threads)?;
    let auxiliary = fno
        .auxiliary_threshold
        .map(|_| frozen_natural::auxiliary_bytes(shape, threads))
        .transpose()?
        .unwrap_or(0);
    preparation
        .checked_add(auxiliary)
        .ok_or_else(|| QError::InvalidInput {
            field: "plan.memory".into(),
            message: "frozen-natural-orbital workspace overflow".into(),
        })
}

/// The electrons of each spin, and whether the job runs the unrestricted
/// form whatever their counts. An open shell always does; a closed shell
/// does under `method.reference = "uhf"` ([`crate::reference`]), where the
/// two counts are equal and the sizes are still the unrestricted method's.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Occupied {
    counts: [usize; 2],
    unrestricted: bool,
}

impl From<[usize; 2]> for Occupied {
    /// The form the counts alone select: unrestricted for unequal ones.
    fn from(counts: [usize; 2]) -> Self {
        Self {
            counts,
            unrestricted: false,
        }
    }
}

impl Occupied {
    /// The occupation of `spec`'s job, in the form it runs in.
    ///
    /// # Errors
    /// As [`crate::reference::unrestricted`].
    pub(crate) fn of(spec: &JobSpec, counts: [usize; 2]) -> Result<Self> {
        Ok(Self {
            counts,
            unrestricted: crate::reference::unrestricted(spec)?,
        })
    }

    /// Whether the job runs the unrestricted form.
    const fn open(self) -> bool {
        self.unrestricted || self.counts[0] != self.counts[1]
    }
}

/// The size refusals of an open-shell job, from the counts alone.
fn admit_open_shell(
    level: Level,
    functions: usize,
    occupied: [usize; 2],
    frozen_core: usize,
    vectors: Option<usize>,
) -> Result<()> {
    let name = level.label();
    let beta = occupied[0].min(occupied[1]);
    if frozen_core > beta {
        return Err(refuse(
            format!(
                "open-shell coupled cluster ({name}) with {frozen_core} frozen core orbitals \
                 and {beta} beta electrons"
            ),
            "one frozen-core count applies to both spins: the lowest orbitals of each stay in \
             the determinant, so the count may not exceed the beta occupation. Lower \
             method.frozen_core",
        ));
    }
    // From factors the ceiling is the factorised methods' own storage, not
    // the dense orbital count.
    if let Some(vectors) = vectors {
        let shape = open_dimensions(functions, occupied, frozen_core, vectors);
        let (singles_doubles, perturbative) = open_factorised_bytes(level, shape)?;
        for (method, bytes) in [("CCSD", Some(singles_doubles)), ("(T)", perturbative)] {
            let Some(bytes) = bytes else { continue };
            if bytes > factorized::MAX_WORKSPACE_BYTES {
                return Err(refuse(
                    format!(
                        "factorised open-shell coupled cluster ({name}) over {} α and {} β \
                         correlated occupied and {} α and {} β virtual orbitals and at least \
                         {vectors} vectors: its {method} workspace is {bytes} bytes",
                        shape.active_occupied[0],
                        shape.active_occupied[1],
                        shape.virtuals[0],
                        shape.virtuals[1]
                    ),
                    &format!(
                        "the factorised unrestricted form stores no v^4, o v^3 or nbf^4 array \
                         but does store the integral blocks with two virtual indices in six \
                         spin blocks, and is admitted for at most {} bytes. Use a smaller \
                         basis or a frozen core",
                        factorized::MAX_WORKSPACE_BYTES
                    ),
                ));
            }
        }
        return Ok(());
    }
    let correlated = functions.saturating_sub(frozen_core);
    if correlated > unrestricted::MAX_ACTIVE_ORBITALS {
        return Err(refuse(
            format!(
                "open-shell coupled cluster ({name}) over {correlated} correlated orbitals of \
                 each spin ({functions} basis functions less {frozen_core} frozen core)"
            ),
            &format!(
                "the unrestricted dense form holds three n^4 molecular-orbital arrays and \
                 accepts at most {} correlated orbitals of each spin. The open-shell \
                 energies also run from three-index factors, which form no such array and \
                 are bounded by their own storage instead: set engine.fock to \"df\", or \
                 engine.cholesky_threshold. Otherwise use a smaller basis or a frozen core",
                unrestricted::MAX_ACTIVE_ORBITALS
            ),
        ));
    }
    Ok(())
}

/// The sizes an open-shell factorised workspace is counted from, taking
/// every basis function as a molecular orbital.
fn open_dimensions(
    functions: usize,
    occupied: [usize; 2],
    frozen_core: usize,
    vectors: usize,
) -> unrestricted::factorized::Dimensions {
    let (active_occupied, virtuals) = spin_spaces(functions, occupied, frozen_core);
    unrestricted::factorized::Dimensions {
        basis_functions: functions,
        orbitals: functions,
        active_occupied,
        virtuals,
        vectors,
    }
}

/// The factorised unrestricted methods' own reservations for a shape:
/// UCCSD's, and `(T)`'s when the level has one.
fn open_factorised_bytes(
    level: Level,
    shape: unrestricted::factorized::Dimensions,
) -> Result<(u64, Option<u64>)> {
    let threads = rayon::current_num_threads();
    let singles_doubles = unrestricted::factorized::ccsd::workspace_bytes(
        shape,
        CcsdSettings::default().diis_space,
        threads,
    )?;
    let perturbative = level
        .has_triples()
        .then(|| unrestricted::factorized::triples::workspace_bytes(shape, threads))
        .transpose()?;
    Ok((singles_doubles, perturbative))
}

/// The correlated occupied and virtual counts per spin of an open shell.
fn spin_spaces(
    functions: usize,
    occupied: [usize; 2],
    frozen_core: usize,
) -> ([usize; 2], [usize; 2]) {
    (
        occupied.map(|n| n.saturating_sub(frozen_core)),
        occupied.map(|n| functions.saturating_sub(n)),
    )
}

/// Bytes an open-shell job's coupled-cluster stage is admitted for: the
/// unrestricted methods' own reservations, composed as the closed-shell
/// ones are — UCCSD's, or the larger of that and `(T)`'s beside the
/// converged amplitudes it reads.
fn open_shell_bytes(
    level: Level,
    functions: usize,
    occupied: [usize; 2],
    frozen_core: usize,
    vectors: Option<usize>,
) -> Result<u64> {
    let overflow = || QError::InvalidInput {
        field: "plan.memory".into(),
        message: "unrestricted coupled-cluster workspace overflow".into(),
    };
    let (o, v) = spin_spaces(functions, occupied, frozen_core);
    if let Some(vectors) = vectors {
        // The factorised methods' own counts, the amplitudes (T) reads
        // beside its own, and the factors, which those counts leave to the
        // caller.
        let shape = open_dimensions(functions, occupied, frozen_core, vectors);
        let (singles_doubles, perturbative) = open_factorised_bytes(level, shape)?;
        let (oa, ob, va, vb) = (o[0] as u128, o[1] as u128, v[0] as u128, v[1] as u128);
        let amplitudes =
            oa * va + ob * vb + oa * oa * va * va + ob * ob * vb * vb + oa * ob * va * vb;
        let amplitudes = u64::try_from(amplitudes * 8).map_err(|_| overflow())?;
        let held = u64::try_from(vectors as u128 * functions as u128 * functions as u128 * 8)
            .map_err(|_| overflow())?;
        let stage = match perturbative {
            Some(bytes) => singles_doubles.max(bytes.checked_add(amplitudes).ok_or_else(overflow)?),
            None => singles_doubles,
        };
        return stage.checked_add(held).ok_or_else(overflow);
    }
    let singles_doubles =
        unrestricted::ccsd::workspace_bytes(o, v, CcsdSettings::default().diis_space)?;
    if !level.has_triples() {
        return Ok(singles_doubles);
    }
    let (oa, ob, va, vb) = (o[0] as u128, o[1] as u128, v[0] as u128, v[1] as u128);
    // The five stored blocks: two singles, two same-spin doubles held whole,
    // and the opposite-spin doubles.
    let amplitudes = oa * va + ob * vb + oa * oa * va * va + ob * ob * vb * vb + oa * ob * va * vb;
    let amplitudes = u64::try_from(amplitudes * 8).map_err(|_| overflow())?;
    let perturbative = unrestricted::triples::workspace_bytes(o, v, rayon::current_num_threads())?
        .checked_add(amplitudes)
        .ok_or_else(overflow)?;
    Ok(singles_doubles.max(perturbative))
}

/// The settings a job's coupled-cluster calculation runs with: the method's
/// own defaults and the resolved frozen core.
pub(crate) fn settings(frozen_core: usize) -> CcsdSettings {
    CcsdSettings {
        frozen_core: (frozen_core > 0).then_some(frozen_core),
        ..CcsdSettings::default()
    }
}

/// How a PNO job localises its correlated occupied orbitals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Localizer {
    /// Foster–Boys, from the dipole integrals.
    Boys,
    /// Pipek–Mezey with Löwdin charges, from the function-to-atom map.
    PipekMezey,
    /// The canonical orbitals as the SCF left them.
    None,
}

/// The spellings of [`Localizer`].
const LOCALIZERS: [(&str, Localizer); 3] = [
    ("boys", Localizer::Boys),
    ("pipek-mezey", Localizer::PipekMezey),
    ("none", Localizer::None),
];

/// The spellings of [`pno::Preset`]: the short names, then the names of the
/// published sets the thresholds are taken from.
const PRESETS: [(&str, pno::Preset); 6] = [
    ("loose", pno::Preset::Loose),
    ("normal", pno::Preset::Normal),
    ("tight", pno::Preset::Tight),
    ("LoosePNO", pno::Preset::Loose),
    ("NormalPNO", pno::Preset::Normal),
    ("TightPNO", pno::Preset::Tight),
];

/// The spellings of the triples modes a `PNO-CCSD(T)` job chooses between.
const TRIPLES: [(&str, pno::Triples); 3] = [
    ("canonical", pno::Triples::Canonical),
    ("t0", pno::Triples::SemicanonicalTno),
    ("t1", pno::Triples::IterativeTno),
];

/// Whether a triples mode works in triple natural orbitals and so reads
/// `T_CutTNO`.
const fn reads_cut_tno(mode: pno::Triples) -> bool {
    matches!(
        mode,
        pno::Triples::SemicanonicalTno | pno::Triples::IterativeTno
    )
}

fn name_of<T: Copy + PartialEq>(table: &[(&'static str, T)], value: T) -> Option<&'static str> {
    table
        .iter()
        .find(|(_, candidate)| *candidate == value)
        .map(|(name, _)| *name)
}

fn invalid_pno(member: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("method.pno.{member}"),
        message,
    }
}

fn spelled_pno<T: Copy>(member: &str, given: &str, table: &[(&'static str, T)]) -> Result<T> {
    table
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(given))
        .map(|(_, value)| *value)
        .ok_or_else(|| {
            invalid_pno(
                member,
                format!(
                    "expected one of {}; got {given:?}",
                    table
                        .iter()
                        .map(|(name, _)| *name)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )
        })
}

/// A truncation threshold in the range the method accepts.
fn pno_threshold(member: &str, value: f64) -> Result<f64> {
    if value.is_finite() && (0.0..1.0).contains(&value) {
        Ok(value)
    } else {
        Err(invalid_pno(
            member,
            format!("a truncation threshold lies in [0, 1); got {value:e}"),
        ))
    }
}

/// The controls a PNO job runs with: the method's own preset with whatever
/// `method.pno` set written over it.
///
/// The frozen core is not here. It is `method.frozen_core`, resolved by the
/// settings resolver as for every correlated method, and joins these when
/// the calculation is dispatched.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PnoControls {
    /// Thresholds, triples mode and convergence; the convergence settings
    /// and the singles scale are the method's defaults.
    pub(crate) settings: PnoSettings,
    /// The localisation.
    pub(crate) localizer: Localizer,
    /// The resolved `method.pno.domains`: the method's defaults where the
    /// job names none.
    pub(crate) domains: DomainControls,
    /// The resolved `method.pno.extrapolation`; `None` for one calculation
    /// at `settings.cut_pno`. With it `settings.cut_pno` holds the tighter
    /// threshold, which is what the admission prices.
    pub(crate) extrapolation: Option<ExtrapolationSettings>,
}

/// Which integrals a domain-based job fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fit {
    /// The route's own three-index factors: [`domain::run`].
    Global,
    /// Raw three-centre integrals fitted in each fitting domain:
    /// [`domain::run_local_fit`].
    Local,
}

/// The spellings of [`Fit`].
const FITS: [(&str, Fit); 2] = [("global", Fit::Global), ("local", Fit::Local)];

/// How the orbital domains of a domain-based job are chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Criterion {
    /// Mulliken populations against `T_CutMKN`: [`domain::run`] and
    /// [`domain::run_local_fit`].
    Mulliken,
    /// Differential overlaps with the PAOs against `T_CutDO`, on the
    /// molecular grid: [`DomainCriterion::DifferentialOverlap`].
    DifferentialOverlap,
}

/// The spellings of [`Criterion`].
const CRITERIA: [(&str, Criterion); 2] = [
    ("mulliken", Criterion::Mulliken),
    ("differential_overlap", Criterion::DifferentialOverlap),
];

/// The resolved `method.pno.domains`: the method's defaults with whatever
/// the block set written over them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DomainControls {
    /// The domain criterion.
    pub(crate) criterion: Criterion,
    /// `T_CutMKN`; read by [`Criterion::Mulliken`] only, and the method's
    /// default under the other criterion, which does not read it.
    pub(crate) cut_mulliken: f64,
    /// `T_CutDO`; read by [`Criterion::DifferentialOverlap`] only.
    pub(crate) cut_differential_overlap: f64,
    /// `T_CutOrth`.
    pub(crate) cut_orthogonal: f64,
    /// `T_CutDistant`, in Hartree.
    pub(crate) cut_distant: f64,
    /// Whether the domain error is measured against the whole virtual space.
    pub(crate) measure_full_space: bool,
    /// Which integrals are fitted.
    pub(crate) fit: Fit,
}

impl Default for DomainControls {
    /// [`DomainSettings::default`] under the Mulliken criterion, on the
    /// route's own factors.
    fn default() -> Self {
        let settings = DomainSettings::default();
        Self {
            criterion: Criterion::Mulliken,
            cut_mulliken: settings.cut_mulliken,
            cut_differential_overlap: domain::default_cut_differential_overlap(pno::Preset::Normal),
            cut_orthogonal: settings.cut_orthogonal,
            cut_distant: settings.cut_distant,
            measure_full_space: settings.measure_full_space,
            fit: Fit::Global,
        }
    }
}

/// Resolve `method.pno.domains` for `level` on the route the job names,
/// with `cut_pairs` the resolved `T_CutPairs` that bounds `T_CutDistant`
/// and `preset` the named set that gives `T_CutDO` its default.
///
/// # Errors
/// [`QError::Unsupported`] on the dense route and for a local
/// fit on a Cholesky factorisation, which has no auxiliary basis;
/// [`QError::InvalidInput`] naming the member for a threshold out of the
/// method's range, an unknown fit or criterion, and a threshold of the
/// criterion the job does not use.
#[allow(
    clippy::too_many_lines,
    reason = "one member of the block after another, each with its refusal"
)]
fn domain_controls(
    level: Level,
    spec: &JobSpec,
    block: &PnoDomainsSpec,
    cut_pairs: f64,
    preset: pno::Preset,
) -> Result<DomainControls> {
    let name = level.label();
    let route = route(spec);
    if route == Route::Dense {
        return Err(refuse_dense_pno(level));
    }
    let fit = match block.fit.as_deref() {
        Some(given) => spelled_pno("domains.fit", given, &FITS)?,
        None => Fit::Global,
    };
    if let (Fit::Local, Route::Cholesky(threshold)) = (fit, route) {
        return Err(refuse(
            format!(
                "domain-local fitting (method.pno.domains.fit = \"local\") on a Cholesky \
                 factorization ({name} with engine.cholesky_threshold = {threshold:e})"
            ),
            "a local fit is taken over an auxiliary basis, and the Cholesky route has none: set \
             engine.fock = \"df\" (the basis is engine.auxiliary_correlation, or the RI set \
             matched to the orbital basis), or fit = \"global\" to run from the Cholesky \
             vectors",
        ));
    }
    let criterion = match block.criterion.as_deref() {
        Some(given) => spelled_pno("domains.criterion", given, &CRITERIA)?,
        None => Criterion::Mulliken,
    };
    let not_read = |member: &str, value: f64, reader: &str| {
        invalid_pno(
            member,
            format!(
                "`{member}` is read by criterion = \"{reader}\" only; this job's domains are \
                 chosen by {} and do not read it (got {value:e}). A setting accepted and \
                 discarded is not offered: drop it, or name criterion = \"{reader}\"",
                name_of(&CRITERIA, criterion).unwrap_or("mulliken")
            ),
        )
    };
    match (
        criterion,
        block.cut_mulliken,
        block.cut_differential_overlap,
    ) {
        (Criterion::DifferentialOverlap, Some(value), _) => {
            return Err(not_read("domains.cut_mulliken", value, "mulliken"));
        }
        (Criterion::Mulliken, _, Some(value)) => {
            return Err(not_read(
                "domains.cut_differential_overlap",
                value,
                "differential_overlap",
            ));
        }
        _ => {}
    }
    let cut_mulliken = block.cut_mulliken.unwrap_or(domain::DEFAULT_CUT_MULLIKEN);
    if !(cut_mulliken.is_finite() && (0.0..1.0).contains(&cut_mulliken)) {
        return Err(invalid_pno(
            "domains.cut_mulliken",
            format!("T_CutMKN, a Mulliken population, lies in [0, 1); got {cut_mulliken:e}"),
        ));
    }
    let cut_differential_overlap = block
        .cut_differential_overlap
        .unwrap_or_else(|| domain::default_cut_differential_overlap(preset));
    if !(cut_differential_overlap.is_finite() && cut_differential_overlap >= 0.0) {
        return Err(invalid_pno(
            "domains.cut_differential_overlap",
            format!(
                "T_CutDO, a differential overlap, is finite and not negative; got \
                 {cut_differential_overlap:e}"
            ),
        ));
    }
    let cut_orthogonal = block
        .cut_orthogonal
        .unwrap_or(domain::DEFAULT_CUT_ORTHOGONAL);
    if !(cut_orthogonal > 0.0 && cut_orthogonal <= 1e-2) {
        return Err(invalid_pno(
            "domains.cut_orthogonal",
            format!(
                "T_CutOrth lies in (0, 1e-2]: zero would keep rounding as directions, and above \
                 a hundredth the orthogonalisation removes real ones; got {cut_orthogonal:e}"
            ),
        ));
    }
    // Unnamed, the default follows a tighter T_CutPairs down: every PNO job
    // runs on domains, and one that names only `cut_pairs` below the default
    // is not refused over a threshold it did not set.
    let cut_distant = block
        .cut_distant
        .unwrap_or_else(|| domain::DEFAULT_CUT_DISTANT.min(cut_pairs));
    if !(cut_distant.is_finite() && cut_distant >= 0.0 && cut_distant <= cut_pairs) {
        return Err(invalid_pno(
            "domains.cut_distant",
            format!(
                "T_CutDistant lies in [0, cut_pairs = {cut_pairs:e}] Hartree: a pair estimated \
                 below it would be weak anyway; got {cut_distant:e}"
            ),
        ));
    }
    Ok(DomainControls {
        criterion,
        cut_mulliken,
        cut_differential_overlap,
        cut_orthogonal,
        cut_distant,
        measure_full_space: block.measure_full_space.unwrap_or(false),
        fit,
    })
}

/// Resolve `method.pno` for `level`: every member against the method's
/// default, and a refusal for one the level does not read.
///
/// # Errors
/// Returns [`QError::InvalidInput`] naming the member: an unknown spelling,
/// a threshold out of range, a triples mode on `PNO-CCSD`, `cut_tno` without
/// `(T0)` triples.
#[allow(
    clippy::too_many_lines,
    reason = "one member of the block after another, each with its refusal"
)]
pub(crate) fn pno_controls(level: Level, spec: &JobSpec) -> Result<PnoControls> {
    let empty = PnoSpec::default();
    let block = spec.method.pno.as_ref().unwrap_or(&empty);
    let preset = match block.preset.as_deref() {
        Some(name) => spelled_pno("preset", name, &PRESETS)?,
        None => pno::Preset::Normal,
    };
    let mut settings = PnoSettings::preset(preset);
    if let Some(value) = block.cut_pno {
        settings.cut_pno = pno_threshold("cut_pno", value)?;
    }
    if let Some(value) = block.cut_pairs {
        settings.cut_pairs = pno_threshold("cut_pairs", value)?;
    }
    let no_domains = PnoDomainsSpec::default();
    let domains = domain_controls(
        level,
        spec,
        block.domains.as_ref().unwrap_or(&no_domains),
        settings.cut_pairs,
        preset,
    )?;
    let local_fit = domains.fit == Fit::Local;
    settings.triples = match (level.has_triples(), block.triples.as_deref()) {
        (false, None) => pno::Triples::None,
        (false, Some(name)) => {
            return Err(invalid_pno(
                "triples",
                format!(
                    "{} computes no triples and does not read `triples` (got {name:?}); a \
                     setting accepted and discarded is not offered. Drop it, or name {} for a \
                     triples correction",
                    level.label(),
                    PNO_METHODS[1]
                ),
            ));
        }
        // A local fit forms no global factor for canonical (T) to read.
        (true, None) if local_fit => pno::Triples::SemicanonicalTno,
        (true, None) => pno::Triples::Canonical,
        (true, Some(name)) if name.eq_ignore_ascii_case("none") => {
            return Err(invalid_pno(
                "triples",
                format!(
                    "{} is the method with a triples correction; without one the method is \
                     {}. Name that, or choose canonical, t0 or t1",
                    level.label(),
                    PNO_METHODS[0]
                ),
            ));
        }
        (true, Some(name)) => spelled_pno("triples", name, &TRIPLES)?,
    };
    if local_fit && settings.triples == pno::Triples::Canonical {
        return Err(refuse(
            format!(
                "canonical (T) with domain-local fitting ({} with method.pno.triples = \
                 \"canonical\" and method.pno.domains.fit = \"local\")",
                level.label()
            ),
            "canonical (T) reads the global factors, which a local fit never forms: name \
             triples = \"t0\" (the default with a local fit), or fit = \"global\"",
        ));
    }
    if let Some(value) = block.cut_tno {
        if !reads_cut_tno(settings.triples) {
            return Err(invalid_pno(
                "cut_tno",
                format!(
                    "`cut_tno` truncates the triple natural orbitals of (T0) and (T1) triples \
                     (triples = \"t0\" or \"t1\"); this job's triples are {} and do not read \
                     it. Drop it (got {value:e})",
                    name_of(&TRIPLES, settings.triples).unwrap_or("none")
                ),
            ));
        }
        settings.cut_tno = pno_threshold("cut_tno", value)?;
    }
    let localizer = match block.localization.as_deref() {
        Some(name) => spelled_pno("localization", name, &LOCALIZERS)?,
        None => Localizer::Boys,
    };
    let extrapolation = block
        .extrapolation
        .map(|given| pno_extrapolation(block, given))
        .transpose()?;
    if let Some(points) = extrapolation.as_ref() {
        settings.cut_pno = points.cut_pno_tight;
    }
    Ok(PnoControls {
        settings,
        localizer,
        domains,
        extrapolation,
    })
}

/// `method.pno.extrapolation` against the published defaults: two
/// thresholds in `(0, 1)`, the tighter strictly below the looser, and a
/// factor in `[0, MAX_FACTOR]`. `cut_pno` beside it is refused: the block
/// names both of its points itself.
fn pno_extrapolation(
    block: &PnoSpec,
    given: PnoExtrapolationSpec,
) -> Result<ExtrapolationSettings> {
    if block.cut_pno.is_some() {
        return Err(invalid_pno(
            "cut_pno",
            "`cut_pno` is not read with method.pno.extrapolation, which runs the calculation \
             at its own two thresholds (cut_pno_loose and cut_pno_tight); a setting accepted \
             and discarded is not offered. Drop `cut_pno`, or drop the extrapolation"
                .into(),
        ));
    }
    let defaults = ExtrapolationSettings::default();
    let points = ExtrapolationSettings {
        cut_pno_loose: given.cut_pno_loose.unwrap_or(defaults.cut_pno_loose),
        cut_pno_tight: given.cut_pno_tight.unwrap_or(defaults.cut_pno_tight),
        factor: given.factor.unwrap_or(defaults.factor),
    };
    for (member, value) in [
        ("extrapolation.cut_pno_loose", points.cut_pno_loose),
        ("extrapolation.cut_pno_tight", points.cut_pno_tight),
    ] {
        if !(value.is_finite() && value > 0.0 && value < 1.0) {
            return Err(invalid_pno(
                member,
                format!(
                    "an extrapolation point is a T_CutPNO in (0, 1); got {value:e}. A threshold \
                     of zero keeps the complete space and leaves nothing to extrapolate"
                ),
            ));
        }
    }
    if points.cut_pno_tight >= points.cut_pno_loose {
        return Err(invalid_pno(
            "extrapolation.cut_pno_tight",
            format!(
                "the tighter threshold lies strictly below the looser one; got loose {:e} and \
                 tight {:e}",
                points.cut_pno_loose, points.cut_pno_tight
            ),
        ));
    }
    if !(points.factor.is_finite() && (0.0..=extrapolation::MAX_FACTOR).contains(&points.factor)) {
        return Err(invalid_pno(
            "extrapolation.factor",
            format!(
                "the extrapolation factor lies in [0, {}] (published value {}); got {:e}",
                extrapolation::MAX_FACTOR,
                extrapolation::DEFAULT_FACTOR,
                points.factor
            ),
        ));
    }
    Ok(points)
}

/// The block the canonical document carries for a PNO job: the thresholds
/// that ran as numbers and no preset name — so a preset and the values it
/// stands for are one job — with every other member the level reads.
pub(crate) fn pno_canonical_block(level: Level, resolved: &PnoControls) -> PnoSpec {
    let tno = reads_cut_tno(resolved.settings.triples);
    PnoSpec {
        preset: None,
        // With an extrapolation the block's two points are the thresholds
        // that ran, and no single one is written beside them.
        extrapolation: resolved.extrapolation.map(|points| PnoExtrapolationSpec {
            cut_pno_loose: Some(points.cut_pno_loose),
            cut_pno_tight: Some(points.cut_pno_tight),
            factor: Some(points.factor),
        }),
        cut_pno: resolved
            .extrapolation
            .is_none()
            .then_some(resolved.settings.cut_pno),
        cut_pairs: Some(resolved.settings.cut_pairs),
        cut_tno: tno.then_some(resolved.settings.cut_tno),
        localization: name_of(&LOCALIZERS, resolved.localizer).map(str::to_owned),
        triples: level
            .has_triples()
            .then(|| name_of(&TRIPLES, resolved.settings.triples).map(str::to_owned))
            .flatten(),
        // Always written: the domains are the model every PNO job runs, so
        // their thresholds are part of what ran whether the job named them
        // or not. The default criterion is not named, so a job under it is
        // the job it was before the criterion existed.
        domains: Some({
            let domains = resolved.domains;
            let overlap = domains.criterion == Criterion::DifferentialOverlap;
            PnoDomainsSpec {
                criterion: overlap
                    .then(|| name_of(&CRITERIA, domains.criterion).map(str::to_owned))
                    .flatten(),
                cut_mulliken: (!overlap).then_some(domains.cut_mulliken),
                cut_differential_overlap: overlap.then_some(domains.cut_differential_overlap),
                cut_orthogonal: Some(domains.cut_orthogonal),
                cut_distant: Some(domains.cut_distant),
                measure_full_space: Some(domains.measure_full_space),
                fit: name_of(&FITS, domains.fit).map(str::to_owned),
            }
        }),
    }
}

/// Bytes the coupled-cluster stage is admitted for beyond the reference's own
/// storage, for `functions` basis functions, `occupied` doubly occupied
/// orbitals and `frozen_core` of them frozen.
///
/// The larger of the two method reservations —
/// [`ccsd::workspace_bytes`], and for CCSD(T) [`triples::workspace_bytes`]
/// beside the converged amplitudes it reads — taking every basis function as
/// a molecular orbital, which no overlap rank exceeds. A PNO level has no
/// dense form and is refused. The integral
/// transformation's own intermediates are admitted by the transformation when
/// it runs and are not priced here.
///
/// For a factorised route (`vectors` given) it is the factorised methods' own
/// reservations at that vector count, composed the same way, plus the
/// factors themselves, `8·N·nbf²` bytes, which those counts leave to the
/// caller.
///
/// `occupied` is `[α, β]`; for an open shell the figure is the unrestricted
/// methods' own, [`unrestricted::ccsd::workspace_bytes`] and
/// [`unrestricted::triples::workspace_bytes`], composed the same way.
///
/// With frozen natural orbitals (`fno`) every figure is at the full virtual
/// count, an upper bound: the retained count is known only when the MP2
/// density has been diagonalised, and the methods then reserve at it. A
/// factorised job's figure is the larger of that and the preparation's
/// ([`frozen_natural::preparation_bytes`], with
/// [`frozen_natural::auxiliary_bytes`] for natural auxiliary functions).
///
/// # Errors
/// Returns [`QError::InvalidInput`] if a count overflows.
pub(crate) fn workspace_bytes(
    level: Level,
    pno: Option<&PnoControls>,
    fno: Option<FnoControls>,
    functions: usize,
    occupied: impl Into<Occupied>,
    frozen_core: usize,
    vectors: Option<usize>,
) -> Result<u64> {
    let occupied = occupied.into();
    if occupied.open() {
        return open_shell_bytes(level, functions, occupied.counts, frozen_core, vectors);
    }
    let occupied = occupied.counts[0];
    let active = occupied.saturating_sub(frozen_core);
    let virtuals = functions.saturating_sub(occupied);
    if let Some(vectors) = vectors {
        let overflow = || QError::InvalidInput {
            field: "plan.memory".into(),
            message: "factorised coupled-cluster workspace overflow".into(),
        };
        let shape = dimensions(functions, occupied, frozen_core, vectors);
        let held = u64::try_from(vectors as u128 * functions as u128 * functions as u128 * 8)
            .map_err(|_| overflow())?;
        if level.is_pno() {
            return domain_stage_bytes(level, pno, &domains_of(pno), shape);
        }
        let (singles_doubles, perturbative) = factorised_bytes(level, shape)?;
        let (o, v) = (active as u128, virtuals as u128);
        // The converged amplitudes (T) reads beside its own; the factors
        // themselves, which the methods' counts leave to the caller, are
        // `held` above.
        let amplitudes = u64::try_from((o * v + o * o * v * v) * 8).map_err(|_| overflow())?;
        let stage = match perturbative {
            Some(bytes) => singles_doubles.max(bytes.checked_add(amplitudes).ok_or_else(overflow)?),
            None => singles_doubles,
        };
        // Frozen natural orbitals: the preparation and the methods are not
        // alive together, and the methods are priced at the full virtual
        // count because the retained one is not known before the run — an
        // upper bound, said so in the plan's cost statement.
        let stage = match fno {
            Some(fno) => stage.max(fno_preparation_bytes(fno, shape)?),
            None => stage,
        };
        return stage.checked_add(held).ok_or_else(overflow);
    }
    if level.is_pno() {
        return Err(refuse_dense_pno(level));
    }
    let singles_doubles =
        ccsd::workspace_bytes(active, virtuals, CcsdSettings::default().diis_space)?;
    if level == Level::Ccsd {
        return Ok(singles_doubles);
    }
    let (o, v) = (active as u128, virtuals as u128);
    let amplitudes =
        u64::try_from((o * v + o * o * v * v) * 8).map_err(|_| QError::InvalidInput {
            field: "plan.memory".into(),
            message: "coupled-cluster amplitude byte count overflow".into(),
        })?;
    let perturbative = triples::workspace_bytes(active, virtuals, rayon::current_num_threads())?
        .checked_add(amplitudes)
        .ok_or_else(|| QError::InvalidInput {
            field: "plan.memory".into(),
            message: "coupled-cluster workspace overflow".into(),
        })?;
    Ok(singles_doubles.max(perturbative))
}

/// Why a plan carries no time for a coupled-cluster job: the scaling, with
/// this job's counts in it, and the statement that no constant was measured.
pub(crate) fn cost_unknown(
    level: Level,
    route: Route,
    pno: Option<&PnoControls>,
    fno: Option<FnoControls>,
    functions: usize,
    occupied: impl Into<Occupied>,
    frozen_core: usize,
    vectors: Option<Vectors>,
) -> String {
    let statement = cost_statement(
        level,
        route,
        pno,
        functions,
        occupied.into(),
        frozen_core,
        vectors,
    );
    match fno {
        None => statement,
        Some(fno) => format!(
            "{statement}. With frozen natural orbitals (method.fno_threshold = {:e}) the \
             virtual count above is the full one and an upper bound: MP2 in the full space \
             (o²v³ for its density) precedes the amplitude equations, which then run in the \
             natural orbitals retained, a count known only when that density has been \
             diagonalised, and the memory figure is priced at the full count for the same \
             reason",
            fno.threshold
        ),
    }
}

/// A plan's cost statement with the reference an ROHF-named job runs on:
/// the unrestricted equations are the same, on the semicanonical ROHF
/// determinant, with the semicanonicalisation before them.
pub(crate) fn cost_on_reference(spec: &JobSpec, statement: String) -> String {
    if rohf_named(spec) {
        statement.replace(
            "UCCSD on the UHF reference",
            "UCCSD on the ROHF determinant in semicanonical orbitals, one Fock build and \
             two block diagonalisations per spin before them",
        )
    } else {
        statement
    }
}

/// [`cost_unknown`] without the frozen-natural-orbital statement.
fn cost_statement(
    level: Level,
    route: Route,
    pno: Option<&PnoControls>,
    functions: usize,
    occupied: Occupied,
    frozen_core: usize,
    vectors: Option<Vectors>,
) -> String {
    if occupied.open() {
        let occupied = occupied.counts;
        let (o, v) = spin_spaces(functions, occupied, frozen_core);
        let triples = if level.has_triples() {
            ", and the (T) correction as v⁴ per surviving term over the C(o_α + o_β, 3) \
             occupied triples, once"
        } else {
            ""
        };
        let factors = match (route, vectors) {
            (Route::Dense, _) | (_, None) => String::new(),
            (_, Some(count)) => format!(
                ", from three-index factors ({} vectors{}): the particle ladder is built a \
                 slice at a time and no v⁴ or o·v³ block is stored",
                count.planned,
                if matches!(route, Route::Cholesky(_)) {
                    ", a planning figure — the rank is known only when the decomposition \
                     has run"
                } else {
                    ""
                }
            ),
        };
        return format!(
            "no timing model covers coupled cluster: the unrestricted {} amplitude equations \
             (UCCSD on the UHF reference) scale as o²v⁴ per iteration in each of three spin \
             blocks, about three times the closed-shell particle ladder at equal \
             counts{triples}{factors}; \
             here with {} α and {} β correlated occupied and {} α and {} β virtual \
             orbitals and an iteration count known only when they converge, and no \
             seconds-per-operation constant has been measured on the reference machine. The \
             Hartree-Fock single-point model does not apply and is not quoted",
            level.label(),
            o[0],
            o[1],
            v[0],
            v[1]
        );
    }
    let occupied = occupied.counts[0];
    let o = occupied.saturating_sub(frozen_core);
    let v = functions.saturating_sub(occupied);
    if let Some(vectors) = vectors
        && level.is_pno()
    {
        return domain_cost(level, &domains_of(pno), functions, o, v, vectors);
    }
    if let Some(vectors) = vectors {
        let triples = if level.has_triples() {
            ", and the (T) correction is o³v⁴ once with a ½Nv³ slab of (ia|bc) rebuilt as the \
             triples need it"
        } else {
            ""
        };
        let count = match route {
            Route::Cholesky(threshold) => format!(
                "N = {} Cholesky vectors assumed for the memory figure ({} a basis function, a \
                 planning figure and not a bound: the rank at threshold {threshold:e} Eh is \
                 known only when the decomposition has run, and the method admits or refuses \
                 the rank it finds)",
                vectors.planned, PLANNED_CHOLESKY_VECTORS_PER_FUNCTION
            ),
            _ => format!(
                "N = {} fitted vectors at most (the correlation auxiliary basis, less any \
                 near-null direction of its metric)",
                vectors.planned
            ),
        };
        return format!(
            "no timing model covers coupled cluster: the factorised {} amplitude equations \
             scale as ½Nv⁴ + ½o²v⁴ for the particle-particle ladder and o³v³ for the rest, per \
             iteration, after one O(N·o·v³) assembly of the integral blocks{triples}; here \
             with o = {o} correlated occupied and v = {v} virtual orbitals, {count}, and an \
             iteration count known only when the amplitudes converge. No \
             seconds-per-operation constant has been measured on the reference machine. The \
             Hartree-Fock single-point model does not apply and is not quoted",
            level.label()
        );
    }
    let triples = if level.has_triples() {
        " and the (T) correction as o³v⁴ once"
    } else {
        ""
    };
    format!(
        "no timing model covers coupled cluster: the {} amplitude equations scale as \
         o²v⁴ per iteration{triples}, here with o = {o} correlated occupied and v = {v} \
         virtual orbitals and an iteration count known only when they converge, and no \
         seconds-per-operation constant has been measured on the reference machine. The \
         Hartree-Fock single-point model does not apply and is not quoted",
        level.label()
    )
}

/// Why a plan carries no time for a domain-based PNO job.
fn domain_cost(
    level: Level,
    domains: &DomainControls,
    functions: usize,
    o: usize,
    v: usize,
    vectors: Vectors,
) -> String {
    let fit = match domains.fit {
        Fit::Global => format!(
            "from N = {} global factors (the transformation to the localised orbitals and \
             the PAOs is O(N·nbf²·nmo), once)",
            vectors.planned
        ),
        Fit::Local => format!(
            "with domain-local fitting over N = {} auxiliary functions (the raw three-centre \
             integrals are O(nbf²·N) and the PAO preparation O(nbf³), once)",
            vectors.planned
        ),
    };
    format!(
        "no timing model covers coupled cluster: the domain-based {} equations cost what \
         their pair domains, natural orbitals and fitting contexts cost, which are known \
         only once the localised orbitals and their domains are built; here o = {o} \
         correlated occupied and v = {v} virtual orbitals over {functions} basis functions, \
         {fit}. The work is counted by the kernels and reported after the run in \
         coupled_cluster.pno.domains.work, in multiply-adds and not seconds, and no \
         seconds-per-operation constant has been measured on the reference machine. The \
         Hartree-Fock single-point model does not apply and is not quoted",
        level.label()
    )
}

/// What the capabilities document says a caller can request of coupled
/// cluster, assembled from the constants this module and the methods
/// themselves enforce.
pub(crate) fn capabilities() -> serde_json::Value {
    let defaults = CcsdSettings::default();
    serde_json::json!({
        "request": "method.method = CCSD or CCSD(T), case-insensitive; task.prop = energy, or one of the numerical derivatives and finite-field properties of derived_properties",
        "methods": METHODS,
        "rohf_methods": ROHF_METHODS,
        "properties": ["energy", "gradient", "optimize", "saddle", "irc", "frequencies", "dipole", "polarizability"],
        "derived_properties": "canonical CCSD and CCSD(T) on the dense route, RHF or UHF reference: gradient, optimize, saddle, irc and frequencies are central differences of the coupled-cluster total energy (the numerical_derivatives block); dipole and polarizability are finite-field derivatives of it (the field_dipole block). No analytic coupled-cluster gradient, response or relaxed density exists. The factorised routes, the ROHF methods, the PNO methods, frozen natural orbitals, the focal-point composite and basis-set ladders compute the energy only",
        "excitations": "CCSD alone also runs task.prop = excitations (EOM-CCSD); see the excitations block",
        "pno": pno_capabilities(),
        "reference": "closed-shell RHF at mol.mult = 1; UHF at any other multiplicity, or ROHF under the names ROHF-CCSD and ROHF-CCSD(T) (canonical CCSD and CCSD(T) only: see open_shell); all-electron, non-relativistic, point nuclei",
        "open_shell": open_shell_capabilities(),
        "integrals": "dense exact four-index array (engine.fock unset or \"dense\"), or three-index factors: see factorised",
        "max_correlated_orbitals": cc::MAX_ACTIVE_ORBITALS,
        "size_rule": "dense route: basis functions less frozen core, refused above the ceiling before the SCF; factorised routes: see factorised.ceiling",
        "factorised": factorised_capabilities(),
        "frozen_core": "method.frozen_core: \"none\", \"conventional\" or a count, as for MP2",
        "frozen_natural_orbitals": frozen_natural_capabilities(),
        "basis_ladder": {
            "request": "a bracketed correlation-consistent basis, e.g. cc-pV[DT]Z, with CCSD or CCSD(T) and task.prop = energy",
            "rungs": "every rung runs the coupled-cluster method itself and is the single-basis job's energy",
            "extrapolation": "correlation by the X^-3 two-point form over the two largest rungs; Hartree-Fock from the largest rung with its last increment as residual; a third rung supplies a measured disagreement",
            "runs_on": [
                "closed shell (RHF), dense integrals",
                "closed shell (RHF), engine.fock = df, each rung over its own matched RI set",
                "open shell (UHF), dense integrals"
            ],
            "result": "energy.total, energy.scf and energy.correlation are the extrapolated values; the coupled_cluster block describes the largest rung; the budget gains a Basis term, heuristic",
            "refused": [
                "engine.cholesky_threshold", "PNO-CCSD and PNO-CCSD(T)", "method.fno_threshold",
                "method.focal_point", "task.prop other than energy"
            ]
        },
        "focal_point": crate::focal_point::capabilities(),
        "convergence": {
            "energy_tolerance_hartree": defaults.energy_tolerance,
            "residual_tolerance_hartree": defaults.residual_tolerance,
            "max_iterations": defaults.max_iterations,
            "diis_space": defaults.diis_space,
            "settable": false,
            "unconverged": "NUMERIC error carrying the iteration history; never a number"
        },
        "result": {
            "energy.correlation": "total correlation energy of the method requested",
            "block": "coupled_cluster",
            "second_order_block": "absent: `correlation` holds MP2 quantities only"
        },
        "t1_diagnostic": {
            "threshold": ccsd::T1_DIAGNOSTIC_THRESHOLD,
            "warning": T1_WARNING,
            "refuses": false
        },
        "reference_energy_tolerance_hartree": REFERENCE_ENERGY_TOLERANCE,
        "error_budget": {
            "basis": "heuristic",
            "calibrated": false,
            "ccsd_method_fraction_of_correlation": ccsd::METHOD_ERROR_FRACTION,
            "triples_method_fraction_of_correction": triples::METHOD_ERROR_FRACTION,
            "basis_set_term": false
        },
        "plan": {
            "memory": "the methods' own reservations beside the dense integrals",
            "cost": "explicit unknown: o^2 v^4 per iteration and o^3 v^4 for (T), no measured constant"
        },
        "accuracy_contract": "task.target selects one coupled-cluster level, for closed-shell jobs: CCSD(T)/cc-pVDZ with the MP2 focal-point correction to cc-pV[TQ]Z, conventional frozen core, density-fitted, under its own held-out error model (error_estimators.spin_class_models.composite); no other coupled-cluster job is selected, and a pinned method with a target is refused",
        "unsupported": [
            "open shell with PNO-CCSD, PNO-CCSD(T), EOM-CCSD, engine.fock = direct without \
             engine.cholesky_threshold, or engine.rohf_convention",
            "open shell from factors (engine.fock = df or engine.cholesky_threshold) or on an \
             ROHF reference with a property other than the energy, method.fno_threshold, \
             method.naf_threshold, method.focal_point or a basis-set ladder",
            "ROHF-CCSD or ROHF-CCSD(T) at mol.mult = 1",
            "task.prop other than energy, the numerical derivatives (gradient, optimize, saddle, \
             irc, frequencies) and the finite-field dipole and polarizability of canonical CCSD \
             and CCSD(T) on the dense route, and excitations on CCSD: no hyperpolarizability, \
             anharmonic analysis, elastic band, molecular dynamics, resource or dynamics estimate",
            "engine.fock = direct without engine.cholesky_threshold",
            "engine.fock = df together with engine.cholesky_threshold",
            "engine.auxiliary_correlation without engine.fock = df",
            "PNO-CCSD or PNO-CCSD(T) on the dense route: they run from three-index factors \
             (engine.fock = df or engine.cholesky_threshold)",
            "method.fno_threshold with PNO-CCSD or PNO-CCSD(T), a property other than the \
             energy, a basis-set ladder or method.focal_point",
            "method.naf_threshold without method.fno_threshold, without engine.fock = df, or \
             on an open shell",
            "a basis-set ladder with engine.cholesky_threshold, PNO-CCSD or PNO-CCSD(T), or a \
             property other than the energy",
            "method.functional or method.xc",
            "method.ecp (the ECP routes run ECP-MP2, ECP-CCSD and ECP-CCSD(T): \
             ecp.def2.correlation)",
            "method.nuclei", "cell",
            "engine.interaction", "task.counterpoise", "task.split_calibration",
            "density analyses and orbital exports (task.charges, localize, irreps, \
             bond_orders, multipoles, cubes, molden, resp, bader, hirshfeld_i)",
            "task.active_space, encoding, spectral, sparsity, dynamics"
        ],
        "external_runtime_required": false,
        "certified_error_bound": false
    })
}

/// What the capabilities document says of open-shell coupled cluster.
fn open_shell_capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "method.method = CCSD or CCSD(T) with mol.mult above 1 runs on the UHF determinant; ROHF-CCSD or ROHF-CCSD(T) with mol.mult above 1 on the ROHF one. Nothing else selects either",
        "methods": {"CCSD": "UCCSD", "CCSD(T)": "UCCSD(T)", "ROHF-CCSD": "UCCSD on the ROHF determinant in semicanonical orbitals", "ROHF-CCSD(T)": "the same with the semicanonical (T)"},
        "reference": OPEN_SHELL_REFERENCE,
        "reference_is": "the UHF determinant the executor converges for an open shell, the one unrestricted MP2 runs on; its energy as the method recomputes it is checked against the SCF's",
        "closed_shell_in_unrestricted_form": "method.reference = \"uhf\" with mol.mult = 1: UCCSD or UCCSD(T) on the UHF determinant of the closed shell, as a single-point energy (see correlated_reference); without the member mol.mult = 1 runs the closed-shell method on RHF, and the ROHF names are refused there",
        "integrals": "the dense exact four-index array, or three-index factors for the energy: see factorised",
        "max_correlated_orbitals_per_spin": unrestricted::MAX_ACTIVE_ORBITALS,
        "max_correlated_orbitals_applies_to": "the dense route only",
        "frozen_core": "one count for both spins, at most the beta occupation",
        "factorised": {
            "request": "engine.fock = \"df\", or engine.cholesky_threshold (with engine.fock unset, \"dense\" or \"direct\"), with task.prop = energy",
            "library": "qemicore_corr::cc::unrestricted::factorized::{ccsd, triples}",
            "mean_field": OPEN_SHELL_FACTORISED_MEAN_FIELD,
            "ceiling": {
                "max_workspace_bytes": factorized::MAX_WORKSPACE_BYTES,
                "rule": "the factorised unrestricted methods' own workspace_bytes, in place of the dense ceiling of correlated orbitals per spin"
            },
            "measured": OPEN_SHELL_FACTORISED_FINDING,
            "result": "coupled_cluster.factorization, as on the closed shell, beside coupled_cluster.open_shell",
            "refused": "every property but the energy, method.fno_threshold, method.naf_threshold, method.focal_point, a basis-set ladder, EOM-CCSD and the pair-natural-orbital methods"
        },
        "rohf": {
            "request": "method.method = ROHF-CCSD or ROHF-CCSD(T), case-insensitive, with mol.mult above 1 and task.prop = energy",
            "methods": ROHF_METHODS,
            "library": "qemicore_corr::cc::unrestricted::{semicanonical::orbitals, ccsd::run, triples::run_semicanonical}; from factors, factorized::{semicanonical, ccsd::run, triples::run_semicanonical}",
            "scheme": ROHF_SCHEME,
            "reference": ROHF_REFERENCE,
            "scf": "the native ROHF driver; its orbital-energy convention does not enter, since the semicanonical orbitals are defined by the determinant's own Fock matrices",
            "mean_field": {
                "dense": "both spin Fock matrices from the determinant's densities and the dense integrals",
                "density_fitting": ROHF_FITTED_MEAN_FIELD,
                "cholesky": ROHF_CHOLESKY_MEAN_FIELD,
                "cholesky_reference_energy_bound": "REFERENCE_ENERGY_TOLERANCE + N^2 threshold for N electrons: a decomposition's error, not a wrong determinant"
            },
            "result": "coupled_cluster.method is the ROHF name; coupled_cluster.open_shell.reference = ROHF and open_shell.semicanonical = {off_diagonal_before, mean_field, statement}; the spin of the reference is the spin-pure value",
            "validation": "the dense route within 1e-10 Eh of PySCF's (T) kernel on semicanonical orbitals; PySCF's default ROHF-based (T) differs by up to 3e-6 Eh on the same molecules",
            "refused": "mol.mult = 1, every property but the energy, method.fno_threshold, method.naf_threshold, method.focal_point, a basis-set ladder, EOM-CCSD, engine.fock = direct without engine.cholesky_threshold, engine.rohf_convention"
        },
        "result": {
            "block": "coupled_cluster.open_shell",
            "s_squared_reference": "<S^2> of the reference determinant",
            "s_squared_exact": "S(S+1) of a spin-pure state of the multiplicity",
            "s_squared_projected": PROJECTED_SPIN_MEANING,
            "triples_by_spin_case": SPIN_CASES,
            "counts": "coupled_cluster.active_occupied and virtuals are the alpha counts; both spins are in the open_shell block",
            "amplitude_lists": "absent: the unrestricted amplitudes are not listed"
        },
        "spin_contamination": {
            "threshold": SPIN_CONTAMINATION_THRESHOLD,
            "warning": SPIN_WARNING,
            "refuses": false
        },
        "refused": [
            "PNO-CCSD and PNO-CCSD(T)",
            "task.prop = excitations (EOM-CCSD)",
            "engine.fock = direct without engine.cholesky_threshold",
            "from factors or on an ROHF reference: every property but the energy, method.fno_threshold, method.focal_point and a basis-set ladder",
            "method.naf_threshold (natural auxiliary functions belong to the closed-shell frozen-natural-orbital job on a fit)",
            "engine.rohf_convention (a control of the X2C and retained-interaction ROHF spectra; the ROHF reference is selected by the method's name)",
            "method.frozen_core above the beta occupation",
            "over the dense array, more correlated orbitals of one spin than the ceiling; from factors, a workspace above factorised.ceiling"
        ],
        "plan": {
            "memory": "the unrestricted methods' own workspace_bytes beside the dense integrals, or the factorised ones' beside the factors",
            "cost": "explicit unknown"
        }
    })
}

/// What the capabilities document says of frozen natural orbitals with
/// coupled cluster.
fn frozen_natural_capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "method.fno_threshold with CCSD or CCSD(T), task.prop = energy; an occupation in (0, 1) of the spin-summed MP2 virtual density",
        "library": "qemicore_corr::cc::frozen_natural::{run, run_factorized, run_unrestricted}",
        "runs_on": [
            "closed shell (RHF), dense integrals",
            "closed shell (RHF), engine.fock = df",
            "closed shell (RHF), engine.cholesky_threshold",
            "open shell (UHF), dense integrals: each spin's own natural orbitals, one orbital count for both spins"
        ],
        "correction": "E_MP2(full) - E_MP2(kept) is added to the coupled-cluster correlation energy: exact for MP2, an estimate for coupled cluster, and (T) is not corrected",
        "natural_auxiliary_functions": {
            "request": "method.naf_threshold, together with method.fno_threshold and engine.fock = df, closed shell",
            "threshold": "an eigenvalue in Hartree of W = sum over correlated orbital pairs p >= q of B^P_pq B^Q_pq, in the retained space",
            "error_per_occupied": frozen_natural::NAF_ERROR_PER_OCCUPIED,
            "error_is": "a heuristic of its own: the largest dropped eigenvalue per correlated occupied orbital; the second-order correction does not track this error"
        },
        "result": {
            "block": "coupled_cluster.frozen_natural",
            "energy.correlation": "the coupled-cluster correlation energy in the kept space plus the correction",
            "itemised": ["threshold", "virtuals", "kept", "discarded_occupation", "mp2_full", "mp2_truncated", "correction", "uncorrected_correlation", "error_estimate", "auxiliary"],
            "enclosing_block": "coupled_cluster.virtuals, mp2_correlation, ccsd_correlation, triples_correction and the amplitude lists are those of the kept space"
        },
        "error_budget": {
            "kind": "active_space",
            "basis": "heuristic",
            "fraction_of_correction": frozen_natural::ERROR_FRACTION,
            "is": "a scale observed on test molecules, not a bound; MP2's own truncation carries a bound because its correction is exact"
        },
        "limit": "a threshold below every occupation keeps every virtual and gives the canonical energy to the amplitude convergence, not to the bit: the kept orbitals are the canonical ones rotated and rotated back",
        "admission": "dense and open shell: the canonical ceilings at the full orbital count. Factorised: before the SCF, the preparation at the full virtual count and the methods at one retained virtual; the methods admit their own reservations at the count found",
        "plan": "memory priced at the full virtual count, an upper bound, and said to be one",
        "refused": [
            "PNO-CCSD and PNO-CCSD(T)",
            "task.prop other than energy (EOM-CCSD, numerical derivatives, finite-field properties)",
            "a basis-set ladder", "method.focal_point",
            "the ECP routes (ECP-CCSD, ECP-CCSD(T))",
            "method.naf_threshold without method.fno_threshold, on engine.cholesky_threshold or the dense route, or on an open shell"
        ],
        "certified_error_bound": false
    })
}

/// What the capabilities document says of the factorised routes.
fn factorised_capabilities() -> serde_json::Value {
    serde_json::json!({
        "methods": METHODS,
        "pno_methods": {
            "methods": PNO_METHODS,
            "statement": "PNO-CCSD and PNO-CCSD(T) run on these routes only, through pno::domain; see pno.factorised and pno.domains"
        },
        "excitations": "CCSD with task.prop = excitations runs EOM-CCSD on these routes, singlet energies only: see excitations.eom_factorised",
        "routes": {
            "density_fitting": {
                "request": "engine.fock = \"df\"",
                "scf": "density-fitted over engine.auxiliary (the JK set)",
                "correlation_integrals": "fitted over engine.auxiliary_correlation; absent, the RI set matched to the orbital basis, and a basis with none vendored is refused by name",
                "vectors": "the auxiliary functions the fit keeps: known before the SCF"
            },
            "cholesky": {
                "request": "engine.cholesky_threshold, with engine.fock unset, \"dense\" or \"direct\"",
                "scf": "exact: the dense array, or the integral-direct build with engine.fock = \"direct\", which holds no nbf^4 array at any point",
                "correlation_integrals": "pivoted Cholesky vectors at the threshold, decomposed from the array when the SCF kept one and integral-directly otherwise",
                "max_threshold_hartree": factorized::MAX_CHOLESKY_THRESHOLD,
                "vectors": "the rank the decomposition reaches: known only when it has run",
                "planned_vectors_per_function": PLANNED_CHOLESKY_VECTORS_PER_FUNCTION,
                "planned_vectors_are": "a planning figure for the memory estimate, not a bound"
            }
        },
        "mean_field": FACTORISED_MEAN_FIELD,
        "ceiling": {
            "max_workspace_bytes": factorized::MAX_WORKSPACE_BYTES,
            "rule": "each method's own workspace_bytes, which depends on the occupied-virtual split and the vector count, not on an orbital count; the dense ceiling of 128 correlated orbitals does not apply",
            "refused": "before the SCF from the counts for a fit, and for what no rank could fit for a decomposition; by the method at the rank found otherwise"
        },
        "result": {
            "block": "coupled_cluster.factorization",
            "error_estimate": "a heuristic, labelled so, and one term of the error budget: the per-atom figure RI-MP2 budgets for a fit; for Cholesky the largest remaining diagonal per correlated occupied orbital, enlarged for (T)",
            "cholesky_error_per_occupied": factorized::CHOLESKY_ERROR_PER_OCCUPIED,
            "bounds": "integral_bound and fixed_amplitude_bound for Cholesky: bounds on integrals and on the energy functional at fixed amplitudes, not on the converged energy"
        },
        "certified_error_bound": false
    })
}

/// What the capabilities document says of the pair-natural-orbital methods.
fn pno_capabilities() -> serde_json::Value {
    let preset = |preset| {
        let settings = PnoSettings::preset(preset);
        serde_json::json!({
            "cut_pno": settings.cut_pno,
            "cut_pairs": settings.cut_pairs,
            "cut_differential_overlap": domain::default_cut_differential_overlap(preset)
        })
    };
    let defaults = PnoSettings::default();
    serde_json::json!({
        "request": "method.method = PNO-CCSD or PNO-CCSD(T), case-insensitive; task.prop = energy",
        "methods": PNO_METHODS,
        "model": PNO_DOMAIN_MODEL,
        "reduced_scaling": "counted, not timed: see domains.reduced_scaling",
        "comparable_with_dlpno_programs": false,
        "refused_names": {
            "DLPNO-CCSD(T)": format!("refused; name {} (with method.pno.domains for the domain thresholds and local fitting, method.pno.triples = \"t1\" for the iterative (T1)): domains (Mulliken or differential overlap), local fitting and (T1) exist; the PNO correction, fitting domains and weak-pair triples follow native rules, so numbers differ from ORCA's by about its own truncation error", PNO_METHODS[1]),
            "DLPNO-CCSD": format!("refused; name {}", PNO_METHODS[0]),
            "PNO-LMP2": "refused; the method has no entry point that stops at local MP2, which every PNO result reports"
        },
        "everything_else": "as the canonical methods on the factorised routes: closed-shell RHF, frozen core, refusals and reference check",
        "dense_route": "refused: the dense-integral model (pair natural orbitals in the whole virtual space at canonical cost) was removed on 2026-11-18 as dominated by the domain model; name CCSD or CCSD(T) for the dense array",
        "factorised": {
            "request": "engine.fock = \"df\" or engine.cholesky_threshold, as for canonical CCSD(T)",
            "method": "qemicore_corr::cc::pno::domain on the factors and mean field the factorised CCSD route builds (the SCF's canonical orbitals and orbital energies), or with domains.fit = local on raw three-centre integrals; see domains",
            "ceiling": "the preparation (domain::workspace_bytes or local_fit_workspace_bytes) against factorized::MAX_WORKSPACE_BYTES, before the SCF from the counts",
            "budget": "the factorisation term, labelled heuristic, beside the method, truncation and numeric terms; coupled_cluster.factorization carries the factors' measure"
        },
        "domains": domain_capabilities(),
        "controls": {
            "block": "method.pno",
            "preset": {
                "loose": preset(pno::Preset::Loose),
                "normal": preset(pno::Preset::Normal),
                "tight": preset(pno::Preset::Tight),
                "spellings": PRESETS.map(|(name, _)| name),
                "aliases": {"LoosePNO": "loose", "NormalPNO": "normal", "TightPNO": "tight"},
                "default": "normal",
                "source": "T_CutPNO, T_CutPairs and T_CutDO (method.pno.domains.cut_differential_overlap, read by the differential-overlap criterion) of the published settings of the same names; T_CutMKN keeps its one native default under every set and is read by the Mulliken criterion only; nothing else of those settings is reproduced"
            },
            "cut_pno": "overrides the preset; [0, 1); 0 keeps the whole virtual space",
            "cut_pairs": "overrides the preset; [0, 1) Hartree; 0 makes every pair strong",
            "cut_tno": {"default": defaults.cut_tno, "read_by": "triples = t0 or t1; refused otherwise"},
            "localization": LOCALIZERS.map(|(name, _)| name),
            "localization_default": name_of(&LOCALIZERS, Localizer::Boys),
            "triples": TRIPLES.map(|(name, _)| name),
            "triples_default": "canonical",
            "triples_on_pno_ccsd": "refused by field",
            "t0": T0_STATEMENT,
            "t1": T1_STATEMENT,
            "extrapolation": {
                "member": "method.pno.extrapolation",
                "library": "qemicore_corr::cc::pno::extrapolation::{run, run_local_fit}",
                "formula": "E = E_loose + factor * (E_tight - E_loose), for the CCSD part and the triples correction separately",
                "defaults": {
                    "cut_pno_loose": extrapolation::DEFAULT_CUT_PNO_LOOSE,
                    "cut_pno_tight": extrapolation::DEFAULT_CUT_PNO_TIGHT,
                    "factor": extrapolation::DEFAULT_FACTOR
                },
                "factor_range": [0.0, extrapolation::MAX_FACTOR],
                "enabled_by": "the block's presence; its three members are written back, and no cut_pno is written beside them",
                "refused_with": ["method.pno.cut_pno"],
                "preset": "a preset's cut_pairs (and domain thresholds) apply to both points; its cut_pno is not read",
                "routes": "the factorised routes, with either domain fit",
                "result": "coupled_cluster.pno.extrapolation = {cut_pno_loose, cut_pno_tight, factor, loose, tight, correlation, ccsd_correlation, triples, ccsd_step, triples_step, uncertainty, evidence, note}; coupled_cluster.ccsd_correlation, triples_correction and energy.correlation are the extrapolated ones, the rest of the pno block the tighter calculation's",
                "budget": "the tighter calculation's own, with one heuristic term for the step beyond it and one numeric term for the convergence residue the combination amplifies (Extrapolation::budget)",
                "cost": "about two tight calculations: the two points share nothing",
                "measured": "measured with the dense-integral model of the same thresholds (removed 2026-11-18) and not re-measured on the domain model: on the small molecules with a canonical answer (water, ammonia, hydrogen fluoride in double-zeta bases) the published factor 1.5 overshoots, the extrapolated energy closer to canonical CCSD(T) than the tighter calculation on 4 of 16 points. On small systems prefer the tighter calculation alone; the regime the factor was fitted for was not reached by any test"
            },
            "identity": "the thresholds that ran are written back as numbers, the domain thresholds included whether or not the job names method.pno.domains, with the localization and the triples mode; a preset and its values are one job"
        },
        "not_settable": {
            "singles_scale": defaults.singles_scale,
            "energy_tolerance_hartree": defaults.energy_tolerance,
            "residual_tolerance_hartree": defaults.residual_tolerance,
            "max_iterations": defaults.max_iterations,
            "diis_space": defaults.diis_space
        },
        "zero_threshold_limit": "cut_pno = cut_pairs = 0 with canonical triples is canonical CCSD(T)",
        "result": {
            "block": "coupled_cluster.pno",
            "ccsd_correlation": "strong pairs + weak pairs (MP2) + the second-order correction + the distant pairs' dipole estimates",
            "mp2_correlation": "absent: no full-space MP2 is computed; the local MP2 in the domains is coupled_cluster.pno.domains.domain_mp2_correlation",
            "truncation": "one entry per approximation with its evidence: exact, measured or heuristic",
            "amplitude_lists": "absent: the projected amplitudes are not listed"
        },
        "error_budget": {
            "basis": "heuristic",
            "calibrated": false,
            "pno_residual_fraction_of_correction": pno::PNO_RESIDUAL_FRACTION,
            "weak_pair_fraction": pno::WEAK_PAIR_FRACTION,
            "triples_truncation_factor": pno::TRIPLES_TRUNCATION_FACTOR,
            "t0_fraction_of_correction": pno::T0_ERROR_FRACTION
        }
    })
}

/// What the capabilities document says of the domains of the PNO model,
/// `method.pno.domains`.
fn domain_capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "every PNO-CCSD or PNO-CCSD(T) job, with engine.fock = \"df\" or engine.cholesky_threshold; method.pno.domains sets the thresholds and the fit and is optional",
        "model": PNO_DOMAIN_MODEL,
        "methods": {
            "global": "qemicore_corr::cc::pno::domain::run on the route's factors (density-fitted or Cholesky), the SCF's own mean field",
            "local": "qemicore_corr::cc::pno::domain::run_local_fit on raw three-centre integrals over engine.auxiliary_correlation (qemicore_ints::df::three_centre); the fitted route only"
        },
        "controls": {
            "criterion": CRITERIA.map(|(name, _)| name),
            "criterion_default": "mulliken",
            "cut_mulliken": {"default": domain::DEFAULT_CUT_MULLIKEN, "range": "[0, 1)", "read_by": "criterion = mulliken; refused by field otherwise", "preset": "not changed by method.pno.preset"},
            "cut_differential_overlap": {
                "default_by_preset": {
                    "loose": domain::default_cut_differential_overlap(pno::Preset::Loose),
                    "normal": domain::default_cut_differential_overlap(pno::Preset::Normal),
                    "tight": domain::default_cut_differential_overlap(pno::Preset::Tight)
                },
                "range": "finite, not negative; 0 puts every atom in every domain",
                "read_by": "criterion = differential_overlap; refused by field otherwise"
            },
            "cut_orthogonal": {"default": domain::DEFAULT_CUT_ORTHOGONAL, "range": "(0, 1e-2]"},
            "cut_distant": {"default": domain::DEFAULT_CUT_DISTANT, "default_rule": "the smaller of the default and cut_pairs", "range": "[0, cut_pairs] Hartree"},
            "measure_full_space": {"default": false, "cost": "O(N v^2) per pair"},
            "fit": FITS.map(|(name, _)| name),
            "fit_default": "global",
            "triples_default_with_local_fit": "t0",
            "identity": "every control that ran is written back, the defaults as numbers"
        },
        "localisation_data": "the atom of every basis function and the dipole integrals, built by the job",
        "differential_overlap": {
            "methods": "qemicore_corr::cc::pno::domain::run_with_criterion and run_local_fit_with_criterion with DomainCriterion::DifferentialOverlap; the Mulliken criterion calls run and run_local_fit",
            "grid": {
                "builder": "qemicore_dft::grid::MolecularGrid::build at GridSettings::medium(), basis values by qemicore_dft::basis_eval::evaluate",
                "radial": criterion_grid_settings().radial,
                "angular_degree": criterion_grid_settings().angular_degree,
                "prune": criterion_grid_settings().prune,
                "elements": "H-La and Hf-Rn (the grid's reviewed atomic data); refused before the SCF otherwise",
                "norm_tolerance": domain::GRID_NORM_TOLERANCE
            },
            "granularity": "whole atoms: an atom joins a domain when any of its PAOs passes T_CutDO",
            "comparable_with_orca": "no: the atom granularity, the grid quadrature, the PNO correction, the fitting domains and the weak-pair triples are native, so the domains and energies differ from ORCA's at the same T_CutDO"
        },
        "result": {
            "block": "coupled_cluster.pno.domains",
            "members": ["thresholds as used (cut_mulliken under the Mulliken criterion only)", "criterion (kind, cut, smallest_included, largest_excluded, grid_points, norm_deviation)", "fit", "auxiliary (local fit)", "distant_pairs", "distant_pair_correlation", "domain_mp2_correlation", "orbital_domains", "work"],
            "truncation": "the account gains distant pairs and domains entries; the domain entry is a local probe at second order, or with measure_full_space the semicanonical energy missed against the whole virtual space, never applied",
            "mp2_correlation": "absent: no full-space MP2 is computed",
            "work": "multiply-adds counted by the kernels, identical on any machine and thread count; not timings"
        },
        "plan": {
            "memory": "the method's preparation (domain::workspace_bytes or local_fit_workspace_bytes) beside the factors or the raw three-centre integrals and metric, for canonical (T) the dense amplitudes and the factorised triples' workspace, and for the differential-overlap criterion the grid and the basis values on it (GridSettings::pruned_points times (48 + 8 nbf) bytes); the pair-space storage and the criterion's own pass over the grid are admitted by the method and are not in the plan",
            "cost": "explicit unknown"
        },
        "reduced_scaling": "counted, not timed: work counters grow sub-quadratically for CCSD evaluations on hydrogen chains in the library's tests; the one-time preparation is cubic and the raw three-centre input unscreened",
        "refused": [
            "the dense route (the model needs engine.fock = df or engine.cholesky_threshold)",
            "fit = local on a Cholesky factorization (no auxiliary basis)",
            "triples = canonical with fit = local (no global factors)",
            "cut_mulliken under criterion = differential_overlap, and cut_differential_overlap under criterion = mulliken (each is read by one criterion only)",
            "criterion = differential_overlap on a molecule with an element outside H-La and Hf-Rn (the grid's data)"
        ],
        "not_offered": ["ORCA's DLPNO thresholds beyond T_CutPNO, T_CutPairs and T_CutDO", "a Mulliken-selected fitting domain beside the differential-overlap PAO domain", "single-PAO (rather than whole-atom) domains", "an open shell"]
    })
}

/// What a job asks of its coupled-cluster stage.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Request<'a> {
    /// The method.
    pub(crate) level: Level,
    /// Core orbitals excluded from the correlation treatment.
    pub(crate) frozen_core: usize,
    /// The resolved `method.pno`, for a PNO level.
    pub(crate) pno: Option<&'a PnoControls>,
    /// The resolved `task.excitations`, when the job asks for the EOM-CCSD
    /// states of its CCSD ground state.
    pub(crate) excitations: Option<&'a crate::excitations::Controls>,
    /// The frozen-natural-orbital thresholds, when the job asks for the
    /// truncation ([`fno_controls`]).
    pub(crate) fno: Option<FnoControls>,
    /// The environment's field the reference converged in, when the job runs
    /// in one ([`ReferenceField`]).
    pub(crate) field: Option<&'a ReferenceField>,
    /// The grid the orbitals' irreps are found on, when the job asks for the
    /// symmetry of its EOM-CCSD states (`task.irreps`).
    pub(crate) irreps: Option<qemicore_dft::grid::GridSettings>,
}

/// The two-electron integrals a job's coupled-cluster stage is given.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Integrals<'a> {
    /// The dense exact array, `nbf⁴`.
    Dense(&'a [f64]),
    /// To be fitted over this correlation auxiliary basis.
    Fitted {
        /// The auxiliary basis, by its canonical name.
        auxiliary: &'static str,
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

/// What a job's coupled-cluster stage produced, in the shapes the result
/// assembly reads.
pub(crate) struct Outcome {
    /// Total correlation energy of the method requested, in Hartree.
    pub(crate) correlation: f64,
    /// The breakdown the result carries.
    pub(crate) info: CoupledClusterInfo,
    /// The method's own error terms, heuristic and labelled so.
    pub(crate) budget: Budget,
    /// The EOM-CCSD states, when the job asked for them.
    pub(crate) excitations: Option<ExcitationsInfo>,
}

/// The refusal of a reference energy that is not the SCF's.
fn check_reference_energy(recomputed: f64, electronic: f64) -> Result<f64> {
    check_reference_energy_within(recomputed, electronic, REFERENCE_ENERGY_TOLERANCE)
}

/// [`check_reference_energy`] at a stated tolerance: the one a Cholesky
/// mean field is held to is [`reference_energy_bound`].
fn check_reference_energy_within(recomputed: f64, electronic: f64, tolerance: f64) -> Result<f64> {
    let deviation = (recomputed - electronic).abs();
    if deviation.is_nan() || deviation > tolerance {
        return Err(QError::Internal {
            location: "coupled_cluster::evaluate".into(),
            message: format!(
                "the reference determinant's electronic energy recomputed from the orbitals \
                 and integrals is {recomputed:.12} Eh and the SCF reported {electronic:.12} Eh; they \
                 differ by {deviation:.3e} Eh, above {tolerance:e}, so the \
                 coupled-cluster equations were not solved in the Hamiltonian the reference \
                 was converged in",
            ),
        });
    }
    Ok(deviation)
}

/// The `T₁` warning, for a diagnostic above its threshold.
fn warn_t1(diagnostic: f64, warnings: &mut Vec<Warning>) {
    if diagnostic > ccsd::T1_DIAGNOSTIC_THRESHOLD {
        warnings.push(Warning {
            code: T1_WARNING.into(),
            severity: Severity::Warning,
            stage: "corr".into(),
            message: format!(
                "the T1 diagnostic is {diagnostic:.4}, above {}; the singles amplitudes \
                 are large enough that one determinant is a doubtful reference for this \
                 molecule, and a single-reference coupled-cluster energy, the (T) \
                 correction above all, is less reliable than its error term says",
                ccsd::T1_DIAGNOSTIC_THRESHOLD
            ),
        });
    }
}

/// CCSD, and `(T)` when asked, on a converged restricted reference — or
/// their pair-natural-orbital siblings, or CCSD followed by the EOM-CCSD
/// states built on it.
///
/// The one-electron Hamiltonian and the overlap are rebuilt from the molecule
/// and the basis, as the resource path rebuilds them, so the reference handed
/// to the method is the Hamiltonian the SCF was converged in and nothing kept
/// from an earlier stage. That is then checked rather than assumed: the
/// method recomputes the determinant's energy from the orbitals and
/// integrals, and a disagreement with the SCF's above
/// [`REFERENCE_ENERGY_TOLERANCE`] is an internal error, not a result.
///
/// A `T₁` diagnostic above its threshold is pushed onto `warnings` under
/// [`T1_WARNING`]; it is a statement about the molecule and does not stop the
/// job.
///
/// # Errors
/// Everything [`ccsd::run`], [`triples::run`] and
/// [`crate::excitations::eom`] return, unchanged — a non-converged amplitude
/// iteration is a numerical failure carrying its history, never a number —
/// and [`QError::Internal`] for a reference energy that is not the SCF's.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn evaluate(
    ctx: &Ctx,
    engine: MdEngine,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &RhfResult,
    integrals: Integrals<'_>,
    request: &Request<'_>,
    warnings: &mut Vec<Warning>,
) -> Result<Outcome> {
    let level = request.level;
    let gas_phase = crate::execute::core_hamiltonian(ctx, engine, basis, mol)?;
    // In an environment the amplitudes are solved in the Hamiltonian the
    // reference converged in ([`ReferenceField`]).
    let in_field = |what: &str| QError::Internal {
        location: "coupled_cluster::evaluate".into(),
        message: format!(
            "a coupled-cluster job in an environment reached {what}, which carries no field; \
             `admit_environment` refuses it"
        ),
    };
    let (core_hamiltonian, electronic) =
        ReferenceField::apply(request.field, gas_phase, reference.energy_electronic)?;
    let overlap = engine.one_electron(
        ctx,
        mol,
        basis,
        qemicore_ints::OneElectronOperator::Overlap,
        qemicore_ints::Derivative::Value,
    )?;
    let eri = match integrals {
        Integrals::Dense(eri) => eri,
        Integrals::Fitted { .. } | Integrals::Cholesky { .. } => {
            return evaluate_factorised(
                ctx,
                engine,
                mol,
                basis,
                &core_hamiltonian,
                &overlap,
                reference,
                electronic,
                integrals,
                request,
                warnings,
            );
        }
    };
    let determinant = cc::Reference {
        core_hamiltonian: &core_hamiltonian,
        overlap: &overlap,
        eri,
        coefficients: &reference.coefficients,
        alpha: reference.n_occupied,
        beta: reference.n_occupied,
    };
    if level.is_pno() {
        // `validate_request` refuses it first; the dense array has no
        // pair-natural-orbital method to hand it to.
        return Err(refuse_dense_pno(level));
    }
    if let Some(fno) = request.fno {
        if request.field.is_some() {
            return Err(in_field("the frozen-natural-orbital truncation"));
        }
        let result = frozen_natural::run(
            ctx,
            &determinant,
            &reference.orbital_energies,
            settings(request.frozen_core),
            fno.settings(level),
        )?;
        let deviation = check_reference_energy(result.ccsd.reference_energy, electronic)?;
        warn_t1(result.ccsd.t1_diagnostic, warnings);
        let info = canonical_info(
            level,
            &result.ccsd,
            result.triples.as_ref().map(|t| t.correction),
            deviation,
        );
        let (uncorrected, budget) = match result.triples {
            Some(triples) => (triples.correlation, triples.budget),
            None => (result.ccsd.correlation, result.ccsd.budget),
        };
        return Ok(truncated_outcome(
            info_with_truncation(info, &result.truncation, uncorrected),
            result.correlation,
            budget,
            &result.truncation,
        ));
    }
    let mut excitations = None;
    let outcome = solve_dense(
        ctx,
        &determinant,
        electronic,
        level,
        request.frozen_core,
        warnings,
        |singles_doubles, warnings| {
            excitations = request
                .excitations
                .map(|controls| {
                    crate::excitations::eom(
                        ctx,
                        &engine,
                        mol,
                        basis,
                        &determinant,
                        singles_doubles,
                        controls,
                        request.irreps,
                        warnings,
                    )
                })
                .transpose()?;
            Ok(())
        },
    )?;
    Ok(Outcome {
        excitations,
        ..outcome
    })
}

/// Canonical CCSD, and `(T)` for [`Level::CcsdT`], on a closed-shell
/// determinant over dense integrals, whatever one-electron Hamiltonian it
/// carries: the all-electron route's, or an ECP route's with the model
/// attraction in it. The determinant's energy as the method recomputes it is
/// held against `electronic` (the SCF's electronic energy, ion repulsion
/// excluded) to [`REFERENCE_ENERGY_TOLERANCE`]; `after_ccsd` sees the
/// converged amplitudes before `(T)` runs. No excitations are returned.
///
/// # Errors
/// As [`ccsd::run`] and [`triples::run`], and [`QError::Internal`] for a
/// reference energy that is not the SCF's.
pub(crate) fn solve_dense(
    ctx: &Ctx,
    determinant: &cc::Reference<'_>,
    electronic: f64,
    level: Level,
    frozen_core: usize,
    warnings: &mut Vec<Warning>,
    after_ccsd: impl FnOnce(&cc::CcsdResult, &mut Vec<Warning>) -> Result<()>,
) -> Result<Outcome> {
    let singles_doubles = ccsd::run(ctx, determinant, settings(frozen_core))?;
    let deviation = check_reference_energy(singles_doubles.reference_energy, electronic)?;
    let perturbative = match level {
        Level::CcsdT => Some(triples::run(ctx, determinant, &singles_doubles)?),
        _ => None,
    };
    warn_t1(singles_doubles.t1_diagnostic, warnings);
    after_ccsd(&singles_doubles, warnings)?;
    let info = canonical_info(
        level,
        &singles_doubles,
        perturbative.as_ref().map(|t| t.correction),
        deviation,
    );
    Ok(match perturbative {
        Some(triples) => Outcome {
            correlation: triples.correlation,
            info,
            budget: triples.budget,
            excitations: None,
        },
        None => Outcome {
            correlation: singles_doubles.correlation,
            info,
            budget: singles_doubles.budget,
            excitations: None,
        },
    })
}

/// The spin warning, for a reference contaminated beyond
/// [`SPIN_CONTAMINATION_THRESHOLD`].
fn warn_spin(result: &unrestricted::UccsdResult, warnings: &mut Vec<Warning>) {
    let contamination = result.spin_contamination();
    if contamination > SPIN_CONTAMINATION_THRESHOLD {
        warnings.push(Warning {
            code: SPIN_WARNING.into(),
            severity: Severity::Warning,
            stage: "corr".into(),
            message: format!(
                "the UHF reference of this coupled-cluster energy has <S^2> = {:.4} against \
                 {:.4} for a pure state (excess {contamination:.4}, above \
                 {SPIN_CONTAMINATION_THRESHOLD}); the projected value from the coupled-cluster \
                 wavefunction is {:.4}. Coupled cluster removes much of a reference's \
                 contamination but not all of it, and the (T) correction is the least \
                 reliable part on a contaminated reference: treat the energy with caution",
                result.s_squared_reference, result.s_squared_exact, result.s_squared_projected
            ),
        });
    }
}

/// UCCSD, and `(T)` when asked, on a converged UHF reference: the open-shell
/// form of [`evaluate`], over the dense exact integrals or, for the energy,
/// from fitted or Cholesky factors ([`evaluate_open_factorised`]).
///
/// As there, the one-electron Hamiltonian and the overlap are rebuilt from
/// the molecule and the basis, and the determinant's energy as the method
/// recomputes it is held against the UHF electronic energy to
/// [`REFERENCE_ENERGY_TOLERANCE`]. The orbitals are the two spin channels of
/// the UHF result, the ones unrestricted MP2 is given.
///
/// # Errors
/// Everything [`unrestricted::ccsd::run`] and [`unrestricted::triples::run`]
/// return, unchanged; [`QError::Internal`] for a reference energy that is not
/// the SCF's and for a request the door refuses of an open shell.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn evaluate_unrestricted(
    ctx: &Ctx,
    engine: MdEngine,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &UhfResult,
    integrals: Integrals<'_>,
    request: &Request<'_>,
    warnings: &mut Vec<Warning>,
) -> Result<Outcome> {
    let level = request.level;
    if level.is_pno() || request.excitations.is_some() {
        return Err(QError::Internal {
            location: "coupled_cluster::evaluate_unrestricted".into(),
            message: "a pair-natural-orbital or EOM-CCSD job was dispatched on an open shell; \
                      `validate_request` refuses both"
                .into(),
        });
    }
    // In an environment, the Hamiltonian the reference converged in
    // ([`ReferenceField`]): one potential, shared by the two spins.
    let (core_hamiltonian, electronic) = ReferenceField::apply(
        request.field,
        crate::execute::core_hamiltonian(ctx, engine, basis, mol)?,
        reference.energy_electronic,
    )?;
    let overlap = engine.one_electron(
        ctx,
        mol,
        basis,
        qemicore_ints::OneElectronOperator::Overlap,
        qemicore_ints::Derivative::Value,
    )?;
    let eri = match integrals {
        Integrals::Dense(eri) => eri,
        Integrals::Fitted { .. } | Integrals::Cholesky { .. } => {
            return evaluate_open_factorised(
                ctx,
                mol,
                basis,
                &core_hamiltonian,
                &overlap,
                OpenReference::Uhf(reference),
                electronic,
                integrals,
                request,
                warnings,
            );
        }
    };
    let determinant = unrestricted::Reference {
        core_hamiltonian: &core_hamiltonian,
        overlap: &overlap,
        eri,
        alpha: unrestricted::SpinOrbitals {
            coefficients: &reference.alpha.coefficients,
            occupied: reference.alpha.n_occupied,
        },
        beta: unrestricted::SpinOrbitals {
            coefficients: &reference.beta.coefficients,
            occupied: reference.beta.n_occupied,
        },
    };
    if let Some(fno) = request.fno {
        let result = frozen_natural::run_unrestricted(
            ctx,
            &determinant,
            [
                &reference.alpha.orbital_energies,
                &reference.beta.orbital_energies,
            ],
            settings(request.frozen_core),
            fno.settings(level),
        )?;
        let deviation = check_reference_energy(result.ccsd.reference_energy, electronic)?;
        warn_t1(result.ccsd.t1_diagnostic, warnings);
        warn_spin(&result.ccsd, warnings);
        let info = unrestricted_info(level, &result.ccsd, result.triples.as_ref(), deviation);
        let (uncorrected, budget) = match result.triples {
            Some(triples) => (triples.correlation, triples.budget),
            None => (result.ccsd.correlation, result.ccsd.budget),
        };
        return Ok(truncated_outcome(
            info_with_truncation(info, &result.truncation, uncorrected),
            result.correlation,
            budget,
            &result.truncation,
        ));
    }
    solve_unrestricted(
        ctx,
        &determinant,
        electronic,
        level,
        request.frozen_core,
        warnings,
    )
}

/// The open-shell determinant a factorised job runs on.
#[derive(Clone, Copy)]
enum OpenReference<'a> {
    /// The UHF determinant: canonical orbitals and orbital energies.
    Uhf(&'a UhfResult),
    /// The ROHF determinant, with the auxiliary basis of the SCF's own fit
    /// when its Fock build was a fitted one.
    Rohf(&'a RohfResult, Option<&'static str>),
}

/// The ROHF block of a result: the reference kind, the method's own name
/// and the semicanonical rotation's record.
fn rohf_info(
    mut info: CoupledClusterInfo,
    level: Level,
    off_diagonal_before: f64,
    mean_field: &str,
) -> CoupledClusterInfo {
    match level {
        Level::CcsdT => ROHF_METHODS[1],
        _ => ROHF_METHODS[0],
    }
    .clone_into(&mut info.method);
    if let Some(open) = info.open_shell.as_mut() {
        ROHF_REFERENCE.clone_into(&mut open.reference);
        open.semicanonical = Some(CoupledClusterSemicanonical {
            off_diagonal_before,
            mean_field: mean_field.to_owned(),
            statement: ROHF_SCHEME.to_owned(),
        });
    }
    info
}

/// ROHF-CCSD, and `(T)` when asked, on a converged restricted open-shell
/// reference: the unrestricted equations in semicanonical orbitals, with
/// the semicanonical `(T)` of Watts, Gauss and Bartlett ([`ROHF_SCHEME`]).
///
/// Over the dense exact integrals the three steps are
/// [`unrestricted::semicanonical::orbitals`], [`unrestricted::ccsd::run`] at
/// the same frozen-core count, and
/// [`unrestricted::triples::run_semicanonical`]; from factors,
/// [`evaluate_open_factorised`]. `scf_auxiliary` is the auxiliary basis of
/// the SCF's own fit on the fitted route, whose Fock matrices are the mean
/// field.
///
/// # Errors
/// Everything the three steps return, unchanged; [`QError::Internal`] for a
/// reference energy that is not the SCF's and for a request the door
/// refuses of an ROHF reference.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_restricted_open(
    ctx: &Ctx,
    engine: MdEngine,
    mol: &Molecule,
    basis: &BasisSet,
    reference: &RohfResult,
    integrals: Integrals<'_>,
    scf_auxiliary: Option<&'static str>,
    request: &Request<'_>,
    warnings: &mut Vec<Warning>,
) -> Result<Outcome> {
    let level = request.level;
    if level.is_pno() || request.excitations.is_some() || request.fno.is_some() {
        return Err(QError::Internal {
            location: "coupled_cluster::evaluate_restricted_open".into(),
            message: "a pair-natural-orbital, EOM-CCSD or frozen-natural-orbital job was \
                      dispatched on an ROHF reference; `validate_request` refuses each"
                .into(),
        });
    }
    // In an environment, the Hamiltonian the reference converged in
    // ([`ReferenceField`]): the semicanonical rotation then diagonalises the
    // spin operators of that Hamiltonian.
    let (core_hamiltonian, electronic) = ReferenceField::apply(
        request.field,
        crate::execute::core_hamiltonian(ctx, engine, basis, mol)?,
        reference.energy_electronic,
    )?;
    let overlap = engine.one_electron(
        ctx,
        mol,
        basis,
        qemicore_ints::OneElectronOperator::Overlap,
        qemicore_ints::Derivative::Value,
    )?;
    let eri = match integrals {
        Integrals::Dense(eri) => eri,
        Integrals::Fitted { .. } | Integrals::Cholesky { .. } => {
            return evaluate_open_factorised(
                ctx,
                mol,
                basis,
                &core_hamiltonian,
                &overlap,
                OpenReference::Rohf(reference, scf_auxiliary),
                electronic,
                integrals,
                request,
                warnings,
            );
        }
    };
    let restricted = cc::Reference {
        core_hamiltonian: &core_hamiltonian,
        overlap: &overlap,
        eri,
        coefficients: &reference.coefficients,
        alpha: reference.occupation.alpha,
        beta: reference.occupation.beta,
    };
    let determinant = unrestricted::Reference::from_restricted(&restricted);
    let controls = settings(request.frozen_core);
    let rotated = unrestricted::semicanonical::orbitals(ctx, &determinant, controls.frozen_core)?;
    let semicanonical = rotated.reference(&determinant);
    let singles_doubles = unrestricted::ccsd::run(ctx, &semicanonical, controls)?;
    let deviation = check_reference_energy(singles_doubles.reference_energy, electronic)?;
    let perturbative = match level {
        Level::CcsdT => Some(unrestricted::triples::run_semicanonical(
            ctx,
            &semicanonical,
            &singles_doubles,
        )?),
        _ => None,
    };
    warn_t1(singles_doubles.t1_diagnostic, warnings);
    warn_spin(&singles_doubles, warnings);
    let info = rohf_info(
        unrestricted_info(level, &singles_doubles, perturbative.as_ref(), deviation),
        level,
        rotated.off_diagonal_before,
        "dense integrals",
    );
    Ok(match perturbative {
        Some(triples) => Outcome {
            correlation: triples.correlation,
            info,
            budget: triples.budget,
            excitations: None,
        },
        None => Outcome {
            correlation: singles_doubles.correlation,
            info,
            budget: singles_doubles.budget,
            excitations: None,
        },
    })
}

/// Both spin Fock matrices of an ROHF determinant in the atomic orbitals,
/// `F_σ = h + J[P_α + P_β] − K[P_σ]`, over the density fit the SCF ran on:
/// the mean field of a fitted ROHF coupled-cluster job.
///
/// # Errors
/// As the fit and its Coulomb and exchange builds.
pub(crate) fn rohf_fitted_fock(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    core_hamiltonian: &qemicore_tensor::dense::Matrix<f64>,
    reference: &RohfResult,
    auxiliary: &str,
) -> Result<[qemicore_tensor::dense::Matrix<f64>; 2]> {
    let aux = BasisSet::build(auxiliary, mol)?;
    let stage = ctx.stage("integrals/jk");
    let fitted = qemicore_ints::Repulsion::FittedPacked(qemicore_ints::df::fit_packed(
        stage.ctx(),
        basis,
        &aux,
    )?);
    let (j_alpha, k_alpha) = fitted.build_jk(ctx, &reference.density_alpha)?;
    let (j_beta, k_beta) = fitted.build_jk(ctx, &reference.density_beta)?;
    let coulomb = core_hamiltonian.axpy(1.0, &j_alpha)?.axpy(1.0, &j_beta)?;
    Ok([coulomb.axpy(-1.0, &k_alpha)?, coulomb.axpy(-1.0, &k_beta)?])
}

/// Open-shell CCSD, and `(T)` when asked, from three-index factors: the
/// unrestricted factorised methods on a UHF determinant, or on an ROHF one
/// in semicanonical orbitals.
///
/// On a UHF reference the mean field is the SCF's own, as on the closed
/// shell: the orbitals asserted canonical with the UHF orbital energies, on
/// both routes. On an ROHF reference it is the SCF's Fock matrices rebuilt
/// over its own fit (the fitted route) or the Cholesky vectors' own (the
/// Cholesky route, whose SCF was exact); asserting canonical orbital
/// energies would be wrong there.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn evaluate_open_factorised(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    core_hamiltonian: &qemicore_tensor::dense::Matrix<f64>,
    overlap: &qemicore_tensor::dense::Matrix<f64>,
    reference: OpenReference<'_>,
    electronic: f64,
    integrals: Integrals<'_>,
    request: &Request<'_>,
    warnings: &mut Vec<Warning>,
) -> Result<Outcome> {
    use unrestricted::factorized as open;
    let level = request.level;
    if request.fno.is_some() {
        return Err(QError::Internal {
            location: "coupled_cluster::evaluate_open_factorised".into(),
            message: "a frozen-natural-orbital job was dispatched on open-shell factors; \
                      `validate_request` refuses it"
                .into(),
        });
    }
    let fitted = match integrals {
        Integrals::Fitted { auxiliary } => {
            let aux = BasisSet::build(auxiliary, mol)?;
            let stage = ctx.stage("integrals/ri");
            Some((qemicore_ints::df::fit(stage.ctx(), basis, &aux)?, auxiliary))
        }
        _ => None,
    };
    let (factors, cholesky_threshold) = match (integrals, fitted.as_ref()) {
        (
            Integrals::Cholesky {
                decomposition,
                threshold,
            },
            _,
        ) => (
            Factors::from_cholesky(decomposition, threshold),
            Some(threshold),
        ),
        (_, Some((tensor, auxiliary))) => (
            Factors::from_fitted(
                tensor,
                qemicore_corr::Fitting {
                    auxiliary,
                    n_atoms: mol.atoms.len(),
                },
            ),
            None,
        ),
        _ => {
            return Err(QError::Internal {
                location: "coupled_cluster::evaluate_open_factorised".into(),
                message: "the factorised path was entered with the dense array".into(),
            });
        }
    };
    let controls = settings(request.frozen_core);
    match reference {
        OpenReference::Uhf(scf) => {
            let determinant = open::Reference {
                core_hamiltonian,
                overlap,
                factors,
                mean_field: open::MeanField::Canonical {
                    orbital_energies: [&scf.alpha.orbital_energies, &scf.beta.orbital_energies],
                },
                alpha: unrestricted::SpinOrbitals {
                    coefficients: &scf.alpha.coefficients,
                    occupied: scf.alpha.n_occupied,
                },
                beta: unrestricted::SpinOrbitals {
                    coefficients: &scf.beta.coefficients,
                    occupied: scf.beta.n_occupied,
                },
            };
            let singles_doubles = open::ccsd::run(ctx, &determinant, controls)?;
            let deviation =
                check_reference_energy(singles_doubles.ccsd.reference_energy, electronic)?;
            let perturbative = match level {
                Level::CcsdT => Some(open::triples::run(
                    ctx,
                    &determinant,
                    &singles_doubles.ccsd,
                )?),
                _ => None,
            };
            warn_t1(singles_doubles.ccsd.t1_diagnostic, warnings);
            warn_spin(&singles_doubles.ccsd, warnings);
            let info = unrestricted_info(
                level,
                &singles_doubles.ccsd,
                perturbative.as_ref().map(|t| &t.triples),
                deviation,
            );
            Ok(open_factorised_outcome(
                info,
                singles_doubles,
                perturbative,
                OPEN_SHELL_FACTORISED_MEAN_FIELD,
            ))
        }
        OpenReference::Rohf(scf, scf_auxiliary) => {
            let fock = match (cholesky_threshold, scf_auxiliary) {
                (None, Some(auxiliary)) => Some(rohf_fitted_fock(
                    ctx,
                    mol,
                    basis,
                    core_hamiltonian,
                    scf,
                    auxiliary,
                )?),
                (Some(_), _) => None,
                (None, None) => {
                    return Err(QError::Internal {
                        location: "coupled_cluster::evaluate_open_factorised".into(),
                        message: "a fitted ROHF coupled-cluster job reached its stage on an \
                                  SCF that was not density-fitted"
                            .into(),
                    });
                }
            };
            let (mean_field, statement, label, tolerance) = match fock.as_ref() {
                Some([alpha, beta]) => (
                    open::MeanField::Fock { alpha, beta },
                    ROHF_FITTED_MEAN_FIELD,
                    "SCF Fock matrices",
                    REFERENCE_ENERGY_TOLERANCE,
                ),
                None => (
                    open::MeanField::Factors,
                    ROHF_CHOLESKY_MEAN_FIELD,
                    "factors",
                    reference_energy_bound(
                        cholesky_threshold.unwrap_or_default(),
                        scf.occupation.alpha + scf.occupation.beta,
                    ),
                ),
            };
            let given = open::Reference {
                core_hamiltonian,
                overlap,
                factors,
                mean_field,
                alpha: unrestricted::SpinOrbitals {
                    coefficients: &scf.coefficients,
                    occupied: scf.occupation.alpha,
                },
                beta: unrestricted::SpinOrbitals {
                    coefficients: &scf.coefficients,
                    occupied: scf.occupation.beta,
                },
            };
            let rotated = open::semicanonical(ctx, &given, controls.frozen_core)?;
            let determinant = given.with_orbitals(&rotated.alpha, &rotated.beta);
            let singles_doubles = open::ccsd::run(ctx, &determinant, controls)?;
            let deviation = check_reference_energy_within(
                singles_doubles.ccsd.reference_energy,
                electronic,
                tolerance,
            )?;
            let perturbative = match level {
                Level::CcsdT => Some(open::triples::run_semicanonical(
                    ctx,
                    &determinant,
                    &singles_doubles.ccsd,
                )?),
                _ => None,
            };
            warn_t1(singles_doubles.ccsd.t1_diagnostic, warnings);
            warn_spin(&singles_doubles.ccsd, warnings);
            let info = rohf_info(
                unrestricted_info(
                    level,
                    &singles_doubles.ccsd,
                    perturbative.as_ref().map(|t| &t.triples),
                    deviation,
                ),
                level,
                rotated.off_diagonal_before,
                label,
            );
            Ok(open_factorised_outcome(
                info,
                singles_doubles,
                perturbative,
                statement,
            ))
        }
    }
}

/// What the mean field of a factorised UHF-referenced job is, as its result
/// states it.
pub const OPEN_SHELL_FACTORISED_MEAN_FIELD: &str = "the SCF's own: the UHF orbitals asserted \
    canonical with the UHF orbital energies of each spin, with only the fluctuation potential \
    built from the factors; the reference energy is half the sum of h_kk + e_k over the \
    occupied orbitals of both spins, checked against the SCF's electronic energy";

/// The outcome of a factorised open-shell job: the method's energy and
/// budget, with the factors' own record under the mean field's statement.
fn open_factorised_outcome(
    mut info: CoupledClusterInfo,
    singles_doubles: unrestricted::factorized::FactorizedUccsd,
    perturbative: Option<unrestricted::factorized::FactorizedUtriples>,
    mean_field: &str,
) -> Outcome {
    let record = |measured: &Factorization| {
        let mut block = factorization_info(measured);
        mean_field.clone_into(&mut block.mean_field);
        block
    };
    if let Some(result) = perturbative {
        info.factorization = Some(record(&result.factorization));
        return Outcome {
            correlation: result.triples.correlation,
            info,
            budget: result.triples.budget,
            excitations: None,
        };
    }
    info.factorization = Some(record(&singles_doubles.factorization));
    Outcome {
        correlation: singles_doubles.ccsd.correlation,
        info,
        budget: singles_doubles.ccsd.budget,
        excitations: None,
    }
}

/// The block a frozen-natural-orbital result carries about its truncation.
fn frozen_natural_info(truncation: &Truncation, uncorrected: f64) -> CoupledClusterFrozenNatural {
    let term = truncation.error_term();
    let open = truncation.virtuals[0] != truncation.virtuals[1]
        || truncation.kept[0] != truncation.kept[1];
    CoupledClusterFrozenNatural {
        threshold: truncation.threshold,
        virtuals: truncation.virtuals[0],
        kept: truncation.kept[0],
        virtuals_beta: open.then_some(truncation.virtuals[1]),
        kept_beta: open.then_some(truncation.kept[1]),
        discarded_occupation: truncation.discarded_occupation,
        mp2_full: truncation.mp2_full,
        mp2_truncated: truncation.mp2_truncated,
        correction: truncation.correction,
        uncorrected_correlation: uncorrected,
        error_estimate: truncation.error_estimate,
        error_basis: term.basis,
        error_label: term.source.unwrap_or_default(),
        auxiliary: truncation
            .auxiliary
            .map(|naf| CoupledClusterNaturalAuxiliary {
                threshold: naf.threshold,
                vectors: naf.vectors,
                kept: naf.kept,
                largest_discarded: naf.largest_discarded,
                mp2_all_vectors: naf.mp2_all_vectors,
                correction: naf.correction,
                error_estimate: naf.error_estimate,
            }),
    }
}

/// `info` with the truncation's block in it.
fn info_with_truncation(
    mut info: CoupledClusterInfo,
    truncation: &Truncation,
    uncorrected: f64,
) -> CoupledClusterInfo {
    info.frozen_natural = Some(frozen_natural_info(truncation, uncorrected));
    info
}

/// The outcome of a frozen-natural-orbital job: the corrected correlation
/// energy, and the method's budget with the truncation's heuristic term.
fn truncated_outcome(
    info: CoupledClusterInfo,
    correlation: f64,
    mut budget: Budget,
    truncation: &Truncation,
) -> Outcome {
    budget.push(truncation.error_term());
    Outcome {
        correlation,
        info,
        budget,
        excitations: None,
    }
}

/// UCCSD, and `(T)` for [`Level::CcsdT`], on an unrestricted determinant
/// over dense integrals, whatever one-electron Hamiltonian it carries (see
/// [`solve_dense`]); the reference energy is checked the same way.
///
/// # Errors
/// As [`unrestricted::ccsd::run`] and [`unrestricted::triples::run`], and
/// [`QError::Internal`] for a reference energy that is not the SCF's or a
/// pair-natural-orbital level.
pub(crate) fn solve_unrestricted(
    ctx: &Ctx,
    determinant: &unrestricted::Reference<'_>,
    electronic: f64,
    level: Level,
    frozen_core: usize,
    warnings: &mut Vec<Warning>,
) -> Result<Outcome> {
    if level.is_pno() {
        return Err(QError::Internal {
            location: "coupled_cluster::solve_unrestricted".into(),
            message: "a pair-natural-orbital level reached the unrestricted solver".into(),
        });
    }
    let singles_doubles = unrestricted::ccsd::run(ctx, determinant, settings(frozen_core))?;
    let deviation = check_reference_energy(singles_doubles.reference_energy, electronic)?;
    let perturbative = match level {
        Level::CcsdT => Some(unrestricted::triples::run(
            ctx,
            determinant,
            &singles_doubles,
        )?),
        _ => None,
    };
    warn_t1(singles_doubles.t1_diagnostic, warnings);
    warn_spin(&singles_doubles, warnings);
    let info = unrestricted_info(level, &singles_doubles, perturbative.as_ref(), deviation);
    Ok(match perturbative {
        Some(triples) => Outcome {
            correlation: triples.correlation,
            info,
            budget: triples.budget,
            excitations: None,
        },
        None => Outcome {
            correlation: singles_doubles.correlation,
            info,
            budget: singles_doubles.budget,
            excitations: None,
        },
    })
}

/// The block an unrestricted coupled-cluster result carries.
fn unrestricted_info(
    level: Level,
    singles_doubles: &unrestricted::UccsdResult,
    perturbative: Option<&unrestricted::UtriplesResult>,
    deviation: f64,
) -> CoupledClusterInfo {
    CoupledClusterInfo {
        method: level.label().to_owned(),
        frozen_core: singles_doubles.frozen_core,
        active_occupied: singles_doubles.active_occupied[0],
        virtuals: singles_doubles.virtuals[0],
        mp2_correlation: singles_doubles.mp2_correlation,
        ccsd_correlation: singles_doubles.correlation,
        triples_correction: perturbative.map(|t| t.correction),
        t1_diagnostic: singles_doubles.t1_diagnostic,
        t1_threshold: ccsd::T1_DIAGNOSTIC_THRESHOLD,
        iterations: singles_doubles.iterations,
        residual_norm: singles_doubles.residual_norm,
        reference_energy_deviation: deviation,
        largest_singles: Vec::new(),
        largest_doubles: Vec::new(),
        pno: None,
        factorization: None,
        frozen_natural: None,
        focal_point: None,
        open_shell: Some(CoupledClusterOpenShell {
            reference: OPEN_SHELL_REFERENCE.to_owned(),
            active_occupied: singles_doubles.active_occupied,
            virtuals: singles_doubles.virtuals,
            s_squared_reference: singles_doubles.s_squared_reference,
            s_squared_exact: singles_doubles.s_squared_exact,
            s_squared_projected: singles_doubles.s_squared_projected,
            s_squared_projected_meaning: PROJECTED_SPIN_MEANING.to_owned(),
            spin_contamination_threshold: SPIN_CONTAMINATION_THRESHOLD,
            brillouin_violation: singles_doubles.brillouin_violation,
            off_diagonal_fock: singles_doubles.off_diagonal_fock,
            triples_by_spin_case: perturbative.map_or_else(Vec::new, |t| {
                SPIN_CASES
                    .iter()
                    .zip(t.by_spin_case)
                    .zip(t.triples)
                    .map(|((spins, correction), triples)| CoupledClusterSpinCase {
                        spins: (*spins).to_owned(),
                        correction,
                        triples,
                    })
                    .collect()
            }),
            semicanonical: None,
        }),
    }
}

/// What a result states about the factors it was computed from.
fn factorization_info(measured: &Factorization) -> CoupledClusterFactorization {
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
    CoupledClusterFactorization {
        kind: kind.to_owned(),
        vectors: measured.vectors,
        threshold,
        residual,
        auxiliary,
        auxiliary_offered: offered,
        mean_field: FACTORISED_MEAN_FIELD.to_owned(),
        integral_bound: measured.integral_bound,
        fixed_amplitude_bound: measured.fixed_amplitude_bound,
        error_estimate: measured.error_estimate,
        error_basis: term.basis,
        error_label: term.source.unwrap_or_default(),
    }
}

/// CCSD, and `(T)` when asked, from three-index factors: fitted over the
/// correlation auxiliary basis, or the Cholesky vectors the job decomposed.
///
/// The mean field is the SCF's own — its canonical orbitals and orbital
/// energies — so the reference energy the method returns is
/// `Σ_k (h_kk + ε_k)`, and it is held against the SCF's electronic energy as
/// the dense path holds its recomputed determinant energy. The factors'
/// own error term is in the budget the method returns, labelled the
/// heuristic it is. A job that asks for excited states gets the singlet
/// EOM-CCSD states of [`crate::excitations::eom_factorised`] on the same
/// reference and amplitudes. A pair-natural-orbital level runs
/// [`domain::run_with_criterion`] on the same factors and mean field, or
/// with a local fit [`domain::run_local_fit_with_criterion`] on the raw
/// three-centre integrals.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn evaluate_factorised(
    ctx: &Ctx,
    engine: MdEngine,
    mol: &Molecule,
    basis: &BasisSet,
    core_hamiltonian: &qemicore_tensor::dense::Matrix<f64>,
    overlap: &qemicore_tensor::dense::Matrix<f64>,
    reference: &RhfResult,
    electronic: f64,
    integrals: Integrals<'_>,
    request: &Request<'_>,
    warnings: &mut Vec<Warning>,
) -> Result<Outcome> {
    let level = request.level;
    // A local fit forms no global factor: the raw three-centre integrals
    // over the correlation auxiliary basis go to the method instead.
    if let Some(controls) = request.pno.filter(|_| level.is_pno())
        && controls.domains.fit == Fit::Local
    {
        let domains = controls.domains;
        let Integrals::Fitted { auxiliary } = integrals else {
            return Err(QError::Internal {
                location: "coupled_cluster::evaluate_factorised".into(),
                message: "a locally fitted PNO job reached a route without an auxiliary \
                          basis; `validate_request` refuses it"
                    .into(),
            });
        };
        let aux = BasisSet::build(auxiliary, mol)?;
        let raw = {
            let stage = ctx.stage("integrals/ri");
            qemicore_ints::df::three_centre(stage.ctx(), basis, &aux)?
        };
        let fitted = domain::FittedReference {
            core_hamiltonian,
            overlap,
            coefficients: &reference.coefficients,
            orbital_energies: &reference.orbital_energies,
            alpha: reference.n_occupied,
            beta: reference.n_occupied,
            three_centre: &raw.three,
            metric: &raw.metric,
            auxiliary_atoms: &raw.auxiliary_atoms,
            auxiliary,
        };
        return evaluate_domains(
            ctx,
            engine,
            mol,
            basis,
            DomainReference::Local(&fitted),
            electronic,
            request,
            controls,
            &domains,
            warnings,
        );
    }
    let fitted = match integrals {
        Integrals::Fitted { auxiliary } => {
            let aux = BasisSet::build(auxiliary, mol)?;
            let stage = ctx.stage("integrals/ri");
            Some((qemicore_ints::df::fit(stage.ctx(), basis, &aux)?, auxiliary))
        }
        _ => None,
    };
    let factors = match (integrals, fitted.as_ref()) {
        (
            Integrals::Cholesky {
                decomposition,
                threshold,
            },
            _,
        ) => Factors::from_cholesky(decomposition, threshold),
        (_, Some((tensor, auxiliary))) => Factors::from_fitted(
            tensor,
            qemicore_corr::Fitting {
                auxiliary,
                n_atoms: mol.atoms.len(),
            },
        ),
        _ => {
            return Err(QError::Internal {
                location: "coupled_cluster::evaluate_factorised".into(),
                message: "the factorised path was entered with the dense array".into(),
            });
        }
    };
    let determinant = factorized::Reference {
        core_hamiltonian,
        overlap,
        factors,
        mean_field: factorized::MeanField::Canonical {
            orbital_energies: &reference.orbital_energies,
        },
        coefficients: &reference.coefficients,
        alpha: reference.n_occupied,
        beta: reference.n_occupied,
    };
    if level.is_pno() {
        let controls = request.pno.ok_or_else(|| QError::Internal {
            location: "coupled_cluster::evaluate_factorised".into(),
            message: "a pair-natural-orbital job was dispatched with no resolved controls".into(),
        })?;
        return evaluate_domains(
            ctx,
            engine,
            mol,
            basis,
            DomainReference::Global(&determinant),
            electronic,
            request,
            controls,
            &controls.domains,
            warnings,
        );
    }
    if let Some(fno) = request.fno {
        let result = frozen_natural::run_factorized(
            ctx,
            &determinant,
            settings(request.frozen_core),
            fno.settings(level),
        )?;
        let deviation = check_reference_energy(result.ccsd.ccsd.reference_energy, electronic)?;
        warn_t1(result.ccsd.ccsd.t1_diagnostic, warnings);
        let mut info = canonical_info(
            level,
            &result.ccsd.ccsd,
            result.triples.as_ref().map(|t| t.triples.correction),
            deviation,
        );
        let (uncorrected, budget, factorization) = match result.triples {
            Some(triples) => (
                triples.triples.correlation,
                triples.triples.budget,
                triples.factorization,
            ),
            None => (
                result.ccsd.ccsd.correlation,
                result.ccsd.ccsd.budget,
                result.ccsd.factorization,
            ),
        };
        info.factorization = Some(factorization_info(&factorization));
        return Ok(truncated_outcome(
            info_with_truncation(info, &result.truncation, uncorrected),
            result.correlation,
            budget,
            &result.truncation,
        ));
    }
    let singles_doubles = factorized::ccsd::run(ctx, &determinant, settings(request.frozen_core))?;
    let deviation = check_reference_energy(singles_doubles.ccsd.reference_energy, electronic)?;
    let perturbative = match level {
        Level::CcsdT => Some(factorized::triples::run(
            ctx,
            &determinant,
            &singles_doubles.ccsd,
        )?),
        _ => None,
    };
    warn_t1(singles_doubles.ccsd.t1_diagnostic, warnings);
    // The singlet EOM-CCSD states, on the same reference and amplitudes.
    let excitations = request
        .excitations
        .map(|controls| {
            crate::excitations::eom_factorised(
                ctx,
                mol,
                basis,
                &determinant,
                &singles_doubles.ccsd,
                controls,
                request.irreps,
                warnings,
            )
        })
        .transpose()?;
    let mut info = canonical_info(
        level,
        &singles_doubles.ccsd,
        perturbative.as_ref().map(|t| t.triples.correction),
        deviation,
    );
    if let Some(result) = perturbative {
        info.factorization = Some(factorization_info(&result.factorization));
        return Ok(Outcome {
            correlation: result.triples.correlation,
            info,
            budget: result.triples.budget,
            excitations,
        });
    }
    info.factorization = Some(factorization_info(&singles_doubles.factorization));
    Ok(Outcome {
        correlation: singles_doubles.ccsd.correlation,
        info,
        budget: singles_doubles.ccsd.budget,
        excitations,
    })
}

/// The block a canonical coupled-cluster result carries.
fn canonical_info(
    level: Level,
    singles_doubles: &cc::CcsdResult,
    triples_correction: Option<f64>,
    reference_energy_deviation: f64,
) -> CoupledClusterInfo {
    CoupledClusterInfo {
        method: level.label().to_owned(),
        frozen_core: singles_doubles.frozen_core,
        active_occupied: singles_doubles.active_occupied,
        virtuals: singles_doubles.virtuals,
        mp2_correlation: singles_doubles.mp2_correlation,
        ccsd_correlation: singles_doubles.correlation,
        triples_correction,
        t1_diagnostic: singles_doubles.t1_diagnostic,
        t1_threshold: ccsd::T1_DIAGNOSTIC_THRESHOLD,
        iterations: singles_doubles.iterations,
        residual_norm: singles_doubles.residual_norm,
        reference_energy_deviation,
        largest_singles: singles_doubles
            .largest_singles
            .iter()
            .map(|single| CoupledClusterSingle {
                occupied: single.occupied,
                virtual_orbital: single.virtual_orbital,
                amplitude: single.amplitude,
            })
            .collect(),
        largest_doubles: singles_doubles
            .largest_doubles
            .iter()
            .map(|double| CoupledClusterDouble {
                occupied: double.occupied,
                virtual_orbitals: double.virtual_orbitals,
                amplitude: double.amplitude,
            })
            .collect(),
        pno: None,
        factorization: None,
        open_shell: None,
        frozen_natural: None,
        focal_point: None,
    }
}

/// The atom each basis function sits on, in function order: what
/// Pipek–Mezey charges are taken over.
fn function_atoms(basis: &BasisSet) -> Vec<usize> {
    let mut atoms = Vec::with_capacity(basis.n_functions());
    for shell in &basis.shells {
        for _ in 0..shell.size() {
            atoms.push(shell.atom);
        }
    }
    atoms
}

/// The energies and the budget a PNO job reports: the calculation's own,
/// or — with an extrapolation — the extrapolated energies and the
/// extrapolation's budget, with its member written into `block`, the rest of
/// which stays the tighter calculation's.
fn reported_energies(
    block: &mut PnoInfo,
    own: PnoExtrapolationPoint,
    budget: Budget,
    extrapolated: Option<(PnoExtrapolationPoint, Extrapolation)>,
) -> (f64, f64, Option<f64>, Budget) {
    match extrapolated {
        None => (own.correlation, own.ccsd_correlation, own.triples, budget),
        Some((loose, found)) => {
            block.extrapolation = Some(extrapolation_info(&found, loose, own));
            (
                found.correlation,
                found.ccsd_correlation,
                found.triples,
                found.budget,
            )
        }
    }
}

/// The extrapolation member of a PNO block.
fn extrapolation_info(
    found: &Extrapolation,
    loose: PnoExtrapolationPoint,
    tight: PnoExtrapolationPoint,
) -> PnoExtrapolationInfo {
    PnoExtrapolationInfo {
        cut_pno_loose: found.cut_pno[0],
        cut_pno_tight: found.cut_pno[1],
        factor: found.factor,
        loose,
        tight,
        correlation: found.correlation,
        ccsd_correlation: found.ccsd_correlation,
        triples: found.triples,
        ccsd_step: found.ccsd_step,
        triples_step: found.triples_step,
        uncertainty: found.uncertainty,
        evidence: evidence_name(found.evidence).to_owned(),
        note: found.note.clone(),
    }
}

/// The localisation a PNO job asked for, over the position integrals (read
/// by Foster–Boys) and the function-to-atom map (read by Pipek–Mezey).
fn localization<'a>(
    localizer: Localizer,
    position: Option<&'a [qemicore_tensor::dense::Matrix<f64>; 3]>,
    atoms: &'a [usize],
) -> pno::Localization<'a> {
    match (localizer, position) {
        (Localizer::Boys, Some([x, y, z])) => pno::Localization::FosterBoys { dipole: [x, y, z] },
        (Localizer::PipekMezey, _) => pno::Localization::PipekMezey {
            atom_of_function: atoms,
        },
        (Localizer::None | Localizer::Boys, _) => pno::Localization::AsSupplied,
    }
}

/// The integrals a domain-based PNO job reads.
#[derive(Clone, Copy)]
enum DomainReference<'a> {
    /// The route's three-index factors, with the SCF's own mean field.
    Global(&'a factorized::Reference<'a>),
    /// Raw three-centre integrals and their metric, the same mean field
    /// asserted.
    Local(&'a domain::FittedReference<'a>),
}

/// The differential-overlap criterion's grid and the basis values on it,
/// held with their reservations for the method's call.
struct CriterionGrid<'a> {
    /// The molecular grid.
    grid: MolecularGrid,
    /// `χ_μ(r_g)` at its points.
    values: BasisValues,
    /// The grid's and the values' storage, admitted against the budget.
    _held: [Reservation<'a>; 2],
}

impl CriterionGrid<'_> {
    /// The quadrature the method reads.
    fn quadrature(&self) -> QuadratureGrid<'_> {
        QuadratureGrid {
            weights: &self.grid.weights,
            values: &self.values,
        }
    }
}

/// Build [`criterion_grid_settings`]'s grid for `mol` and the values of
/// `basis` on it, each admitted as soon as its size is known (the
/// evaluation checks its own table against what is still free).
fn criterion_grid<'a>(ctx: &'a Ctx, mol: &Molecule, basis: &BasisSet) -> Result<CriterionGrid<'a>> {
    let bytes = |count: usize, each: u64| {
        u64::try_from(count)
            .ok()
            .and_then(|count| count.checked_mul(each))
            .ok_or_else(|| QError::InvalidInput {
                field: "method.pno.domains".into(),
                message: "differential-overlap grid byte count overflow".into(),
            })
    };
    let grid = MolecularGrid::build(ctx, mol, criterion_grid_settings())?;
    let points = Reservation::new(ctx, bytes(grid.len(), GRID_BYTES_PER_POINT)?)?;
    let values = basis_eval::evaluate(ctx, basis, &grid.points, false)?;
    let table = Reservation::new(ctx, bytes(values.values.len(), 8)?)?;
    Ok(CriterionGrid {
        grid,
        values,
        _held: [points, table],
    })
}

/// The energies of one domain-based calculation of an extrapolation.
fn domain_point(result: &DomainResult) -> PnoExtrapolationPoint {
    PnoExtrapolationPoint {
        correlation: result.correlation,
        ccsd_correlation: result.ccsd_correlation,
        triples: result.triples.map(|report| report.correction),
    }
}

/// The library call of a domain-based PNO job: one threshold, or the two
/// points of an extrapolation, with the global or the local fit. Returns
/// the reported calculation (the tighter one of an extrapolation), the
/// auxiliary basis of a local fit, and the looser point with the
/// extrapolation when the job asked for one.
#[allow(clippy::type_complexity)] // One calculation, its fit and its optional extrapolation.
fn solve_domains(
    ctx: &Ctx,
    determinant: DomainReference<'_>,
    localization: &pno::Localization<'_>,
    local: &domain::LocalData<'_>,
    settings: &DomainSettings,
    criterion: &DomainCriterion<'_>,
    points: Option<&ExtrapolationSettings>,
) -> Result<(
    DomainResult,
    Option<String>,
    Option<(PnoExtrapolationPoint, Extrapolation)>,
)> {
    let mut extrapolated = None;
    let (result, auxiliary) = match (determinant, points) {
        (DomainReference::Global(determinant), None) => (
            domain::run_with_criterion(ctx, determinant, localization, local, settings, criterion)?,
            None,
        ),
        (DomainReference::Local(fitted), None) => (
            domain::run_local_fit_with_criterion(
                ctx,
                fitted,
                localization,
                local,
                settings,
                criterion,
            )?,
            Some(fitted.auxiliary.to_owned()),
        ),
        (DomainReference::Global(determinant), Some(points)) => {
            let found = extrapolation::run(
                ctx,
                determinant,
                localization,
                local,
                settings,
                criterion,
                points,
            )?;
            extrapolated = Some((domain_point(&found.loose), found.extrapolation));
            (found.tight, None)
        }
        (DomainReference::Local(fitted), Some(points)) => {
            let found = extrapolation::run_local_fit(
                ctx,
                fitted,
                localization,
                local,
                settings,
                criterion,
                points,
            )?;
            extrapolated = Some((domain_point(&found.loose), found.extrapolation));
            (found.tight, Some(fitted.auxiliary.to_owned()))
        }
    };
    Ok((result, auxiliary, extrapolated))
}

/// The domain-based PNO calculation of a job:
/// [`domain::run_with_criterion`] on the route's factors, or
/// [`domain::run_local_fit_with_criterion`] on the raw three-centre
/// integrals, with the atom of every basis function and the dipole
/// integrals the domains, the screening and Foster–Boys read, and for the
/// differential-overlap criterion the grid and the basis values on it. With
/// the Mulliken criterion these are [`domain::run`] and
/// [`domain::run_local_fit`].
///
/// # Errors
/// Everything the grid and the method return, unchanged, and
/// [`QError::Internal`] for a reference energy that is not the SCF's.
#[allow(clippy::too_many_arguments)]
fn evaluate_domains(
    ctx: &Ctx,
    engine: MdEngine,
    mol: &Molecule,
    basis: &BasisSet,
    determinant: DomainReference<'_>,
    electronic: f64,
    request: &Request<'_>,
    controls: &PnoControls,
    domains: &DomainControls,
    warnings: &mut Vec<Warning>,
) -> Result<Outcome> {
    let settings = DomainSettings {
        pno: PnoSettings {
            frozen_core: (request.frozen_core > 0).then_some(request.frozen_core),
            ..controls.settings
        },
        cut_mulliken: domains.cut_mulliken,
        cut_orthogonal: domains.cut_orthogonal,
        cut_distant: domains.cut_distant,
        measure_full_space: domains.measure_full_space,
    };
    let position = crate::excitations::position_integrals(ctx, &engine, mol, basis)?;
    let atoms = function_atoms(basis);
    let local = domain::LocalData {
        atom_of_function: &atoms,
        dipole: [&position[0], &position[1], &position[2]],
    };
    let localization = localization(controls.localizer, Some(&position), &atoms);
    let grid = (domains.criterion == Criterion::DifferentialOverlap)
        .then(|| criterion_grid(ctx, mol, basis))
        .transpose()?;
    let criterion = match &grid {
        Some(held) => DomainCriterion::DifferentialOverlap {
            grid: held.quadrature(),
            cut: domains.cut_differential_overlap,
        },
        None => DomainCriterion::Mulliken,
    };
    let (result, auxiliary, extrapolated) = solve_domains(
        ctx,
        determinant,
        &localization,
        &local,
        &settings,
        &criterion,
        controls.extrapolation.as_ref(),
    )?;
    drop(grid);
    let deviation = check_reference_energy(result.reference_energy, electronic)?;
    warn_t1(result.t1_diagnostic, warnings);
    let last = result.history.last().copied();
    let mut block = domain_info(&result, domains, auxiliary);
    let (correlation, ccsd_correlation, triples_correction, budget) = reported_energies(
        &mut block,
        domain_point(&result),
        result.budget,
        extrapolated,
    );
    let info = CoupledClusterInfo {
        method: request.level.label().to_owned(),
        frozen_core: result.frozen_core,
        active_occupied: result.active_occupied,
        virtuals: result.virtuals,
        mp2_correlation: None,
        ccsd_correlation,
        triples_correction,
        t1_diagnostic: result.t1_diagnostic,
        t1_threshold: ccsd::T1_DIAGNOSTIC_THRESHOLD,
        iterations: last.map_or(0, |record| record.iteration),
        residual_norm: last.map_or(f64::NAN, |record| record.residual_norm),
        reference_energy_deviation: deviation,
        largest_singles: Vec::new(),
        largest_doubles: Vec::new(),
        pno: Some(block),
        factorization: Some(factorization_info(&result.factorization)),
        open_shell: None,
        frozen_natural: None,
        focal_point: None,
    };
    Ok(Outcome {
        correlation,
        info,
        budget,
        excitations: None,
    })
}

/// The name of an evidence label, as a result spells it.
const fn evidence_name(evidence: pno::Evidence) -> &'static str {
    match evidence {
        pno::Evidence::Exact => "exact",
        pno::Evidence::Measured => "measured",
        pno::Evidence::Heuristic => "heuristic",
    }
}

/// The triples member of a PNO block.
fn triples_info(report: pno::TriplesReport) -> PnoTriplesInfo {
    let t0 = report.mode == pno::Triples::SemicanonicalTno;
    PnoTriplesInfo {
        mode: name_of(&TRIPLES, report.mode).unwrap_or("none").to_owned(),
        evaluated: report.evaluated,
        skipped: report.skipped,
        neglected_fock: report.neglected_fock,
        approximation: t0.then(|| T0_STATEMENT.to_owned()),
        semicanonical: report.semicanonical,
        iterations: (report.mode == pno::Triples::IterativeTno).then_some(report.iterations),
    }
}

/// The pair-natural-orbital member of a result's coupled-cluster block,
/// with its `domains` member.
fn domain_info(
    result: &DomainResult,
    domains: &DomainControls,
    auxiliary: Option<String>,
) -> PnoInfo {
    let source = |source| match source {
        domain::DomainTruncationSource::SecondOrderPairNaturalOrbitals => {
            "second-order pair natural orbitals"
        }
        domain::DomainTruncationSource::DistantPairs => "distant pairs",
        domain::DomainTruncationSource::WeakPairs => "weak pairs",
        domain::DomainTruncationSource::PairNaturalOrbitals => "pair natural orbitals",
        domain::DomainTruncationSource::Domains => "domains",
        domain::DomainTruncationSource::Triples => "triples",
    };
    let settings = &result.settings.pno;
    let work = &result.work;
    let report = &result.criterion;
    PnoInfo {
        extrapolation: None,
        model: PNO_DOMAIN_MODEL.to_owned(),
        cut_pno: settings.cut_pno,
        cut_pairs: settings.cut_pairs,
        cut_tno: reads_cut_tno(settings.triples).then_some(settings.cut_tno),
        singles_scale: settings.singles_scale,
        localization: result.localization.scheme.to_owned(),
        localization_sweeps: result.localization.sweeps,
        strong_pairs: result.strong_pairs,
        weak_pairs: result.weak_pairs,
        pair_natural_orbitals: result
            .pairs
            .iter()
            .filter(|pair| pair.class == domain::PairClass::Strong)
            .map(|pair| pair.pnos)
            .collect(),
        singles_spaces: result.singles_spaces.clone(),
        strong_pair_correlation: result.strong_pair_correlation,
        weak_pair_correlation: result.weak_pair_correlation,
        pno_correction: result.pno_correction,
        truncated_mp2_correlation: result.mp2.truncated,
        triples: result.triples.map(triples_info),
        truncation: result
            .truncation
            .iter()
            .map(|term| PnoTruncationTerm {
                source: source(term.source).to_owned(),
                applied: term.applied,
                uncertainty: term.uncertainty,
                evidence: evidence_name(term.evidence).to_owned(),
                note: term.note.clone(),
            })
            .collect(),
        truncation_uncertainty: result.truncation_uncertainty(),
        domains: Some(PnoDomainsInfo {
            cut_mulliken: (report.kind == DomainCriterionKind::Mulliken)
                .then_some(result.settings.cut_mulliken),
            criterion: Some(PnoDomainCriterionInfo {
                kind: match report.kind {
                    DomainCriterionKind::Mulliken => "mulliken",
                    DomainCriterionKind::DifferentialOverlap => "differential_overlap",
                }
                .to_owned(),
                cut: report.cut,
                smallest_included: report
                    .smallest_included
                    .is_finite()
                    .then_some(report.smallest_included),
                largest_excluded: report.largest_excluded,
                grid_points: report.grid_points,
                norm_deviation: report.norm_deviation,
            }),
            cut_orthogonal: result.settings.cut_orthogonal,
            cut_distant: result.settings.cut_distant,
            measure_full_space: result.settings.measure_full_space,
            fit: name_of(&FITS, domains.fit).unwrap_or("global").to_owned(),
            auxiliary,
            distant_pairs: result.distant_pairs,
            distant_pair_correlation: result.distant_pair_correlation,
            domain_mp2_correlation: result.mp2.domain,
            orbital_domains: result.orbital_domains.clone(),
            work: PnoDomainWork {
                transformation: work.transformation,
                fitting: work.fitting,
                domains: work.domains,
                measurement: work.measurement,
                local_mp2: work.local_mp2,
                per_iteration: work.per_iteration,
                iterations_total: work.iterations_total,
                triples: work.triples,
                canonical_ladder: work.canonical_ladder,
                mean_domain_paos: work.mean_domain_paos,
                largest_domain_paos: work.largest_domain_paos,
                mean_pnos: work.mean_pnos,
                largest_pnos: work.largest_pnos,
                mean_touching: work.mean_touching,
                largest_touching: work.largest_touching,
                coupled_spaces: work.coupled_spaces,
                contexts: work.contexts,
                mean_fitting_atoms: work.mean_fitting_atoms,
                largest_fitting_atoms: work.largest_fitting_atoms,
            },
        }),
    }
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

    #[test]
    fn the_method_names_are_read_case_insensitively_and_nothing_else_is() {
        for (name, level) in [
            ("CCSD", Level::Ccsd),
            ("ccsd", Level::Ccsd),
            ("Ccsd", Level::Ccsd),
            ("CCSD(T)", Level::CcsdT),
            ("ccsd(t)", Level::CcsdT),
            ("CCSD(t)", Level::CcsdT),
            ("PNO-CCSD", Level::PnoCcsd),
            ("pno-ccsd", Level::PnoCcsd),
            ("PNO-CCSD(T)", Level::PnoCcsdT),
            ("pno-ccsd(t)", Level::PnoCcsdT),
        ] {
            assert_eq!(Level::parse(name), Some(level), "{name}");
        }
        for name in [
            "",
            "CC",
            "CCSD(T",
            "CCSDT",
            "CCSD-T",
            "CCSD (T)",
            " CCSD",
            "MP2",
            "RHF",
            "CC2",
            "CCSD[T]",
            "QCISD",
            "DLPNO-CCSD(T)",
            "DLPNO-CCSD",
            "PNO-LMP2",
            "PNOCCSD",
            "LCCSD",
            "EOM-CCSD",
        ] {
            assert_eq!(Level::parse(name), None, "{name:?}");
        }
        assert_eq!(Level::Ccsd.label(), "CCSD");
        assert_eq!(Level::CcsdT.label(), "CCSD(T)");
        assert_eq!(Level::PnoCcsd.label(), "PNO-CCSD");
        assert_eq!(Level::PnoCcsdT.label(), "PNO-CCSD(T)");
        assert!(Level::PnoCcsdT.is_pno() && Level::PnoCcsdT.has_triples());
        assert!(Level::PnoCcsd.is_pno() && !Level::PnoCcsd.has_triples());
        assert!(!Level::CcsdT.is_pno() && Level::CcsdT.has_triples());
    }

    #[test]
    fn the_dlpno_names_are_refused_with_the_name_to_use_and_never_aliased() {
        for (name, instead) in [
            ("DLPNO-CCSD(T)", "PNO-CCSD(T)"),
            ("dlpno-ccsd(t)", "PNO-CCSD(T)"),
            ("DLPNO-CCSD", "PNO-CCSD"),
            ("PNO-LMP2", "PNO-CCSD"),
        ] {
            assert_eq!(
                requested(&spec(&format!(r#""method":{{"method":"{name}"}}"#))),
                None
            );
            let error = validate_request(&spec(&format!(r#""method":{{"method":"{name}"}}"#)))
                .expect_err(name);
            assert_eq!(error.code(), "UNSUPPORTED", "{error}");
            let text = error.to_string();
            assert!(
                text.contains(&format!("method.method = {name:?}")),
                "{text}"
            );
            assert!(text.contains(&format!("Name {instead}")), "{text}");
        }
        let text = validate_request(&spec(r#""method":{"method":"DLPNO-CCSD(T)"}"#))
            .expect_err("dlpno")
            .to_string();
        assert!(
            text.contains(
                "domains (Mulliken or differential overlap), local fitting and (T1) exist; the \
                 PNO correction, fitting domains and weak-pair triples follow native rules, so \
                 numbers differ from ORCA's by about its own truncation error"
            ),
            "{text}"
        );
        assert!(text.contains("method.pno.domains"), "{text}");
    }

    fn domains(engine: &str, block: &str) -> Result<PnoControls> {
        let spec = spec(&format!(
            r#""method":{{"method":"PNO-CCSD(T)","pno":{block}}},"engine":{{{engine}}}"#
        ));
        validate_request(&spec)?;
        pno_controls(Level::PnoCcsdT, &spec)
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "the resolutions, then one table of refusals"
    )]
    fn domain_controls_resolve_on_the_factorised_routes_and_refuse_the_rest_by_name() {
        let df = r#""fock":"df""#;
        let cholesky = r#""cholesky_threshold":1e-6"#;
        // The defaults are the method's, the triples canonical with a global
        // fit and (T0) with a local one.
        let global = domains(df, r#"{"domains":{}}"#).expect("global");
        let resolved = global.domains;
        assert_eq!(resolved, DomainControls::default());
        assert_eq!(resolved.fit, Fit::Global);
        assert_eq!(
            resolved.cut_mulliken.to_bits(),
            domain::DEFAULT_CUT_MULLIKEN.to_bits()
        );
        assert_eq!(
            resolved.cut_orthogonal.to_bits(),
            domain::DEFAULT_CUT_ORTHOGONAL.to_bits()
        );
        assert_eq!(
            resolved.cut_distant.to_bits(),
            domain::DEFAULT_CUT_DISTANT.to_bits()
        );
        assert!(!resolved.measure_full_space);
        assert_eq!(global.settings.triples, pno::Triples::Canonical);
        domains(cholesky, r#"{"domains":{"cut_mulliken":0}}"#).expect("cholesky, global");
        let local = domains(df, r#"{"domains":{"fit":"Local"}}"#).expect("local");
        assert_eq!(local.domains.fit, Fit::Local);
        assert_eq!(local.settings.triples, pno::Triples::SemicanonicalTno);
        // Written back as numbers, the fit by name and the triples spelled.
        let block = pno_canonical_block(Level::PnoCcsdT, &local);
        let written = block.domains.expect("the block");
        assert_eq!(written.fit.as_deref(), Some("local"));
        assert_eq!(written.cut_mulliken, Some(domain::DEFAULT_CUT_MULLIKEN));
        assert_eq!(written.measure_full_space, Some(false));
        assert_eq!(block.triples.as_deref(), Some("t0"));
        assert_eq!(
            pno_canonical_block(Level::PnoCcsdT, &global)
                .domains
                .map(|d| d.fit),
            Some(Some("global".to_owned()))
        );
        // A job that names no domains runs the same model at the same
        // defaults, and its block says so: it is the job that names them.
        let plain = pno("PNO-CCSD(T)", "{}").expect("plain");
        assert_eq!(plain, global);
        assert_eq!(
            pno_canonical_block(Level::PnoCcsdT, &plain),
            pno_canonical_block(Level::PnoCcsdT, &global)
        );
        // The default criterion is Mulliken, and naming it is the same job:
        // the block written back does not name it.
        assert_eq!(resolved.criterion, Criterion::Mulliken);
        let named = domains(df, r#"{"domains":{"criterion":"Mulliken"}}"#).expect("named");
        assert_eq!(named, global);
        let written = pno_canonical_block(Level::PnoCcsdT, &named)
            .domains
            .expect("the block");
        assert_eq!(
            (written.criterion, written.cut_differential_overlap),
            (None, None)
        );

        // The differential overlap: T_CutDO from the named set, T_CutMKN
        // unread and not written back.
        for (block, expected) in [
            (
                r#"{"domains":{"criterion":"differential_overlap"}}"#,
                domain::default_cut_differential_overlap(pno::Preset::Normal),
            ),
            (
                r#"{"preset":"LoosePNO","domains":{"criterion":"differential_overlap"}}"#,
                domain::default_cut_differential_overlap(pno::Preset::Loose),
            ),
            (
                r#"{"preset":"tightpno","domains":{"criterion":"differential_overlap"}}"#,
                domain::default_cut_differential_overlap(pno::Preset::Tight),
            ),
            (
                r#"{"preset":"TightPNO","domains":{"criterion":"differential_overlap","cut_differential_overlap":3e-2}}"#,
                3e-2,
            ),
        ] {
            let resolved = domains(df, block).expect(block);
            let controls = resolved.domains;
            assert_eq!(controls.criterion, Criterion::DifferentialOverlap);
            assert_eq!(
                controls.cut_differential_overlap.to_bits(),
                expected.to_bits(),
                "{block}"
            );
            let written = pno_canonical_block(Level::PnoCcsdT, &resolved)
                .domains
                .expect("the block");
            assert_eq!(written.criterion.as_deref(), Some("differential_overlap"));
            assert_eq!(written.cut_differential_overlap, Some(expected));
            assert_eq!(written.cut_mulliken, None);
        }
        // The named sets: the published names are the short ones.
        for (long, short) in [
            ("LoosePNO", pno::Preset::Loose),
            ("NormalPNO", pno::Preset::Normal),
            ("TightPNO", pno::Preset::Tight),
        ] {
            let resolved = pno("PNO-CCSD(T)", &format!(r#"{{"preset":"{long}"}}"#)).expect(long);
            assert_eq!(resolved.settings, PnoSettings::preset(short));
        }

        for (engine, block, code, names) in [
            (
                "",
                r#"{"domains":{}}"#,
                "UNSUPPORTED",
                "coupled cluster (PNO-CCSD(T)) on the dense-integral route",
            ),
            (
                cholesky,
                r#"{"domains":{"fit":"local"}}"#,
                "UNSUPPORTED",
                "domain-local fitting (method.pno.domains.fit = \"local\") on a Cholesky",
            ),
            (
                df,
                r#"{"triples":"canonical","domains":{"fit":"local"}}"#,
                "UNSUPPORTED",
                "canonical (T) with domain-local fitting",
            ),
            (
                df,
                r#"{"domains":{"fit":"partial"}}"#,
                "INVALID_INPUT",
                "method.pno.domains.fit",
            ),
            (
                df,
                r#"{"domains":{"cut_mulliken":1.0}}"#,
                "INVALID_INPUT",
                "method.pno.domains.cut_mulliken",
            ),
            (
                df,
                r#"{"domains":{"cut_orthogonal":0}}"#,
                "INVALID_INPUT",
                "method.pno.domains.cut_orthogonal",
            ),
            (
                df,
                r#"{"domains":{"cut_orthogonal":0.1}}"#,
                "INVALID_INPUT",
                "method.pno.domains.cut_orthogonal",
            ),
            (
                df,
                r#"{"cut_pairs":1e-5,"domains":{"cut_distant":1e-4}}"#,
                "INVALID_INPUT",
                "method.pno.domains.cut_distant",
            ),
            (
                df,
                r#"{"domains":{"cut_distant":-1e-9}}"#,
                "INVALID_INPUT",
                "method.pno.domains.cut_distant",
            ),
            (
                df,
                r#"{"domains":{"criterion":"overlap"}}"#,
                "INVALID_INPUT",
                "method.pno.domains.criterion",
            ),
            (
                df,
                r#"{"domains":{"criterion":"differential_overlap","cut_mulliken":1e-3}}"#,
                "INVALID_INPUT",
                "method.pno.domains.cut_mulliken",
            ),
            (
                df,
                r#"{"domains":{"cut_differential_overlap":1e-2}}"#,
                "INVALID_INPUT",
                "method.pno.domains.cut_differential_overlap",
            ),
            (
                df,
                r#"{"domains":{"criterion":"differential_overlap","cut_differential_overlap":-1e-3}}"#,
                "INVALID_INPUT",
                "method.pno.domains.cut_differential_overlap",
            ),
            (
                df,
                r#"{"preset":"VeryTightPNO","domains":{}}"#,
                "INVALID_INPUT",
                "method.pno.preset",
            ),
        ] {
            let error = domains(engine, block).expect_err(block);
            assert_eq!(error.code(), code, "{block}: {error}");
            assert!(error.to_string().contains(names), "{block}: {error}");
        }
    }

    #[test]
    fn a_domain_job_is_priced_by_the_methods_preparation_and_states_its_work_is_counted() {
        let local = domains(r#""fock":"df""#, r#"{"domains":{"fit":"local"}}"#).expect("local");
        let global = domains(r#""fock":"df""#, r#"{"domains":{}}"#).expect("global");
        // Water in cc-pVDZ over cc-pVDZ-RIFIT: 24 functions, 84 auxiliary.
        let shape = dimensions(24, 5, 1, 84);
        let held = 84 * 24 * 24 * 8;
        assert_eq!(
            workspace_bytes(Level::PnoCcsdT, Some(&local), None, 24, [5, 5], 1, Some(84))
                .expect("local"),
            domain::local_fit_workspace_bytes(shape).expect("bytes") + held + 84 * 84 * 8 + 84 * 8
        );
        let canonical = workspace_bytes(
            Level::PnoCcsdT,
            Some(&global),
            None,
            24,
            [5, 5],
            1,
            Some(84),
        )
        .expect("global");
        assert!(canonical > domain::workspace_bytes(shape).expect("bytes") + held);
        let doubles = domains(r#""fock":"df""#, r#"{"domains":{}}"#)
            .map(|controls| PnoControls {
                settings: PnoSettings {
                    triples: pno::Triples::SemicanonicalTno,
                    ..controls.settings
                },
                ..controls
            })
            .expect("t0");
        assert_eq!(
            workspace_bytes(
                Level::PnoCcsdT,
                Some(&doubles),
                None,
                24,
                [5, 5],
                1,
                Some(84)
            )
            .expect("t0"),
            domain::workspace_bytes(shape).expect("bytes") + held
        );
        let text = cost_unknown(
            Level::PnoCcsdT,
            Route::Fitted,
            Some(&local),
            None,
            24,
            [5, 5],
            1,
            Some(Vectors {
                admitted: 84,
                planned: 84,
            }),
        );
        assert!(text.contains("domain-based PNO-CCSD(T)"), "{text}");
        assert!(text.contains("coupled_cluster.pno.domains.work"), "{text}");
        assert!(text.contains("domain-local fitting over N = 84"), "{text}");
        assert!(text.ends_with("is not quoted"), "{text}");
        admit_size(Level::PnoCcsdT, Some(&local), None, 24, [5, 5], 1, Some(84)).expect("admitted");
    }

    fn pno(method: &str, block: &str) -> Result<PnoControls> {
        let spec = spec(&format!(
            r#""method":{{"method":"{method}","pno":{block}}},"engine":{{"fock":"df"}}"#
        ));
        validate_request(&spec)?;
        pno_controls(Level::parse(method).expect("level"), &spec)
    }

    /// The extrapolation block resolves against the published defaults, is
    /// written back whole with no single threshold beside it, and refuses
    /// the members it does not read and points that do not tighten.
    #[test]
    fn a_pno_extrapolation_resolves_its_two_points_and_refuses_a_single_threshold() {
        let defaults = ExtrapolationSettings::default();
        let bare = pno("PNO-CCSD(T)", r#"{"extrapolation":{}}"#).expect("defaults");
        assert_eq!(bare.extrapolation, Some(defaults));
        // The admission prices the tighter point.
        assert_eq!(
            bare.settings.cut_pno.to_bits(),
            defaults.cut_pno_tight.to_bits()
        );
        let block = pno_canonical_block(Level::PnoCcsdT, &bare);
        assert_eq!(block.cut_pno, None);
        assert_eq!(
            block.extrapolation,
            Some(PnoExtrapolationSpec {
                cut_pno_loose: Some(1e-6),
                cut_pno_tight: Some(1e-7),
                factor: Some(1.5),
            })
        );
        // A canonical block resolves to itself.
        let again = pno(
            "PNO-CCSD(T)",
            &serde_json::to_string(&block).expect("block"),
        )
        .expect("the canonical block");
        assert_eq!(pno_canonical_block(Level::PnoCcsdT, &again), block);
        let given = pno(
            "PNO-CCSD",
            r#"{"preset":"tight","extrapolation":{"cut_pno_loose":1e-5,"cut_pno_tight":1e-6,"factor":1.2}}"#,
        )
        .expect("given");
        assert_eq!(
            given.extrapolation,
            Some(ExtrapolationSettings {
                cut_pno_loose: 1e-5,
                cut_pno_tight: 1e-6,
                factor: 1.2
            })
        );
        // The preset's pair threshold stands; its T_CutPNO is not read.
        assert_eq!(
            given.settings.cut_pairs.to_bits(),
            PnoSettings::preset(pno::Preset::Tight).cut_pairs.to_bits()
        );
        // No extrapolation: the block is the one it was.
        let plain = pno_canonical_block(Level::PnoCcsd, &pno("PNO-CCSD", "{}").expect("plain"));
        assert!(plain.extrapolation.is_none() && plain.cut_pno.is_some());

        for (block, field) in [
            (
                r#"{"cut_pno":1e-7,"extrapolation":{}}"#,
                "method.pno.cut_pno",
            ),
            (
                r#"{"extrapolation":{"cut_pno_loose":0}}"#,
                "method.pno.extrapolation.cut_pno_loose",
            ),
            (
                r#"{"extrapolation":{"cut_pno_tight":1.0}}"#,
                "method.pno.extrapolation.cut_pno_tight",
            ),
            (
                r#"{"extrapolation":{"cut_pno_loose":1e-7,"cut_pno_tight":1e-6}}"#,
                "method.pno.extrapolation.cut_pno_tight",
            ),
            (
                r#"{"extrapolation":{"cut_pno_loose":1e-7,"cut_pno_tight":1e-7}}"#,
                "method.pno.extrapolation.cut_pno_tight",
            ),
            (
                r#"{"extrapolation":{"factor":2.5}}"#,
                "method.pno.extrapolation.factor",
            ),
            (
                r#"{"extrapolation":{"factor":-0.1}}"#,
                "method.pno.extrapolation.factor",
            ),
        ] {
            let error = pno("PNO-CCSD(T)", block).expect_err(block);
            assert_eq!(error.code(), "INVALID_INPUT", "{block}: {error}");
            assert!(error.to_string().contains(field), "{block}: {error}");
        }
    }

    #[test]
    fn pno_controls_resolve_against_the_methods_presets_and_refuse_what_is_not_read() {
        let default = pno("PNO-CCSD(T)", "{}").expect("default");
        assert_eq!(default.settings, PnoSettings::preset(pno::Preset::Normal));
        assert_eq!(default.localizer, Localizer::Boys);
        assert_eq!(default.domains, DomainControls::default());
        let tight = pno("PNO-CCSD(T)", r#"{"preset":"tight"}"#).expect("tight");
        assert_eq!(tight.settings, PnoSettings::preset(pno::Preset::Tight));
        // An explicit threshold is written over the preset's.
        let mixed = pno("PNO-CCSD(T)", r#"{"preset":"loose","cut_pno":0}"#).expect("mixed");
        assert_eq!(mixed.settings.cut_pno.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            mixed.settings.cut_pairs.to_bits(),
            PnoSettings::preset(pno::Preset::Loose).cut_pairs.to_bits()
        );
        let doubles = pno("PNO-CCSD", "{}").expect("no triples");
        assert_eq!(doubles.settings.triples, pno::Triples::None);
        let t0 = pno("PNO-CCSD(T)", r#"{"triples":"t0","cut_tno":1e-8}"#).expect("t0");
        assert_eq!(t0.settings.triples, pno::Triples::SemicanonicalTno);
        assert_eq!(t0.settings.cut_tno.to_bits(), 1e-8_f64.to_bits());
        let t1 = pno("PNO-CCSD(T)", r#"{"triples":"t1","cut_tno":1e-8}"#).expect("t1");
        assert_eq!(t1.settings.triples, pno::Triples::IterativeTno);
        assert_eq!(t1.settings.cut_tno.to_bits(), 1e-8_f64.to_bits());
        let block = pno_canonical_block(Level::PnoCcsdT, &t1);
        assert_eq!(block.triples.as_deref(), Some("t1"));
        assert_eq!(block.cut_tno, Some(1e-8));

        for (method, block, field) in [
            (
                "PNO-CCSD",
                r#"{"triples":"canonical"}"#,
                "method.pno.triples",
            ),
            ("PNO-CCSD(T)", r#"{"triples":"none"}"#, "method.pno.triples"),
            ("PNO-CCSD(T)", r#"{"triples":"full"}"#, "method.pno.triples"),
            ("PNO-CCSD(T)", r#"{"cut_tno":1e-8}"#, "method.pno.cut_tno"),
            ("PNO-CCSD", r#"{"cut_tno":1e-8}"#, "method.pno.cut_tno"),
            ("PNO-CCSD", r#"{"preset":"verytight"}"#, "method.pno.preset"),
            ("PNO-CCSD", r#"{"cut_pno":-1e-7}"#, "method.pno.cut_pno"),
            ("PNO-CCSD", r#"{"cut_pairs":1.0}"#, "method.pno.cut_pairs"),
            (
                "PNO-CCSD",
                r#"{"localization":"edmiston"}"#,
                "method.pno.localization",
            ),
        ] {
            let error = pno(method, block).expect_err(block);
            assert_eq!(error.code(), "INVALID_INPUT", "{block}: {error}");
            assert!(error.to_string().contains(field), "{block}: {error}");
        }
        // The block on a method that reads none of it.
        for method in ["CCSD", "CCSD(T)", "RHF", "MP2"] {
            let error = validate_request(&spec(&format!(
                r#""method":{{"method":"{method}","pno":{{"preset":"tight"}}}}"#
            )))
            .expect_err(method);
            assert_eq!(error.code(), "INVALID_INPUT", "{error}");
            assert!(error.to_string().contains("method.pno"), "{error}");
        }
    }

    #[test]
    fn the_canonical_pno_block_carries_numbers_and_only_what_the_level_reads() {
        let tight = pno("PNO-CCSD(T)", r#"{"preset":"tight"}"#).expect("tight");
        let block = pno_canonical_block(Level::PnoCcsdT, &tight);
        assert_eq!(block.preset, None);
        assert_eq!(block.cut_pno, Some(1e-7));
        assert_eq!(block.cut_pairs, Some(1e-5));
        assert_eq!(block.cut_tno, None);
        assert_eq!(block.localization.as_deref(), Some("boys"));
        assert_eq!(block.triples.as_deref(), Some("canonical"));
        assert_eq!(
            block.domains.as_ref().and_then(|d| d.cut_mulliken),
            Some(domain::DEFAULT_CUT_MULLIKEN)
        );
        let doubles = pno("PNO-CCSD", r#"{"localization":"Pipek-Mezey"}"#).expect("doubles");
        let block = pno_canonical_block(Level::PnoCcsd, &doubles);
        assert_eq!(block.triples, None);
        assert_eq!(block.localization.as_deref(), Some("pipek-mezey"));
        let t0 = pno("PNO-CCSD(T)", r#"{"triples":"T0"}"#).expect("t0");
        let block = pno_canonical_block(Level::PnoCcsdT, &t0);
        assert_eq!(block.triples.as_deref(), Some("t0"));
        assert_eq!(block.cut_tno, Some(pno::DEFAULT_CUT_TNO));
    }

    #[test]
    fn a_job_that_names_another_method_passes_the_door_untouched() {
        // Each of these is something the door refuses beside coupled cluster.
        for body in [
            r#""method":{"method":"MP2","fno_threshold":1e-4}"#,
            r#""method":{"method":"RHF","functional":"PBE"},"task":{"prop":"gradient"}"#,
            r#""method":{"method":"MP2"},"engine":{"fock":"df"},"task":{"molden":true}"#,
            r#""method":{"method":"UHF"},"task":{"charges":"hirshfeld"}"#,
        ] {
            validate_request(&spec(body)).expect("not a coupled-cluster job");
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one table of refusals and one of admissions, each read row by row"
    )]
    fn every_refusal_at_the_door_is_unsupported_and_names_coupled_cluster() {
        // The numerical derivatives are admitted for canonical CCSD and
        // CCSD(T) (their own door, `numerical_derivatives`, refuses what it
        // does not run) and refused here for the PNO levels.
        for prop in ["gradient", "optimize", "saddle", "irc", "frequencies"] {
            for method in ["CCSD", "ccsd(t)"] {
                validate_request(&spec(&format!(
                    r#""method":{{"method":"{method}"}},"task":{{"prop":"{prop}"}}"#
                )))
                .expect(prop);
            }
            for method in ["PNO-CCSD", "pno-ccsd(t)"] {
                let error = validate_request(&spec(&format!(
                    r#""method":{{"method":"{method}"}},"task":{{"prop":"{prop}"}}"#
                )))
                .expect_err(prop);
                assert_eq!(error.code(), "UNSUPPORTED", "{prop}: {error}");
                let text = error.to_string();
                assert!(text.contains(&format!("task.prop = \"{prop}\"")), "{text}");
                assert!(text.contains("non-differentiable"), "{text}");
            }
        }
        let cases = [
            (
                r#""task":{"prop":"anharmonic"}"#,
                "task.prop = \"anharmonic\"",
            ),
            (r#""task":{"prop":"resource"}"#, "task.prop = \"resource\""),
            (
                r#""task":{"prop":"hyperpolarizability"}"#,
                "task.prop = \"hyperpolarizability\"",
            ),
            // An integral-direct reference with no factorisation behind it,
            // and a correlation auxiliary basis with no fit to use it: what
            // neither factorised route is, on any level.
            (r#""engine":{"fock":"direct"}"#, "engine.fock = \"direct\""),
            (
                r#""engine":{"auxiliary_correlation":"cc-pVDZ-RIFIT"}"#,
                "engine.auxiliary_correlation",
            ),
            (
                r#""engine":{"fock":"df","cholesky_threshold":1e-6}"#,
                "engine.fock = \"df\"",
            ),
            (r#""task":{"molden":true}"#, "task.molden"),
            (r#""task":{"cubes":["density"]}"#, "task.cubes"),
            (r#""task":{"charges":"hirshfeld"}"#, "task.charges"),
            (r#""task":{"localize":"boys"}"#, "task.localize"),
            (r#""task":{"irreps":true}"#, "task.irreps"),
            (r#""task":{"bond_orders":true}"#, "task.bond_orders"),
        ];
        for method in ["CCSD", "ccsd(t)", "PNO-CCSD", "pno-ccsd(t)"] {
            for (rest, names) in cases {
                let error = validate_request(&spec(&format!(
                    r#""method":{{"method":"{method}"}},{rest}"#
                )))
                .expect_err(rest);
                assert_eq!(error.code(), "UNSUPPORTED", "{rest}: {error}");
                let text = error.to_string();
                assert!(
                    text.contains("coupled cluster") || text.contains("coupled-cluster"),
                    "{text}"
                );
                assert!(text.contains(names), "{rest}: {text}");
                assert!(
                    text.contains(Level::parse(method).expect("level").label()),
                    "{text}"
                );
            }
        }
        // Every level runs from factors; a pair-natural-orbital level runs
        // from them only, and is refused the dense route by name.
        for method in ["PNO-CCSD", "PNO-CCSD(T)"] {
            for rest in [
                r#""engine":{"fock":"df"}"#,
                r#""engine":{"cholesky_threshold":1e-6}"#,
            ] {
                validate_request(&spec(&format!(
                    r#""method":{{"method":"{method}"}},{rest}"#
                )))
                .expect(rest);
            }
            let error = validate_request(&spec(&format!(r#""method":{{"method":"{method}"}}"#)))
                .expect_err(method);
            assert_eq!(error.code(), "UNSUPPORTED", "{error}");
            let text = error.to_string();
            assert!(
                text.contains("on the dense-integral route")
                    && text.contains(method)
                    && text.contains("engine.cholesky_threshold"),
                "{text}"
            );
        }
        for (rest, expected) in [
            (r#""engine":{"fock":"df"}"#, Route::Fitted),
            (
                r#""engine":{"fock":"df","auxiliary_correlation":"cc-pVDZ-RIFIT"}"#,
                Route::Fitted,
            ),
            (
                r#""engine":{"cholesky_threshold":1e-6}"#,
                Route::Cholesky(1e-6),
            ),
            (
                r#""engine":{"fock":"direct","cholesky_threshold":1e-6}"#,
                Route::Cholesky(1e-6),
            ),
            (r#""engine":{"fock":"dense"}"#, Route::Dense),
        ] {
            for method in ["CCSD", "CCSD(T)"] {
                let job = spec(&format!(r#""method":{{"method":"{method}"}},{rest}"#));
                validate_request(&job).expect(rest);
                assert_eq!(route(&job), expected, "{rest}");
            }
        }
        let error = validate_request(&spec(
            r#""method":{"method":"CCSD"},"engine":{"cholesky_threshold":0.5}"#,
        ))
        .expect_err("a threshold above the factorised methods' own ceiling");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(
            error.to_string().contains("engine.cholesky_threshold"),
            "{error}"
        );
        // The method block's own combinations.
        for (method_block, names) in [
            (r#""method":"CCSD","functional":"PBE""#, "Kohn-Sham"),
            // Frozen natural orbitals and a ladder run since 2026-11-15;
            // what stays refused of each is still refused by name.
            (
                r#""method":"PNO-CCSD","fno_threshold":1e-4"#,
                "frozen natural orbitals",
            ),
            (
                r#""method":"CCSD","fno_threshold":1e-4,"basis":"cc-pV[DT]Z""#,
                "frozen natural orbitals",
            ),
            (
                r#""method":"PNO-CCSD(T)","basis":"cc-pV[DT]Z""#,
                "extrapolation",
            ),
            // Canonical CCSD(T) runs in a solvent; with a truncation it does
            // not.
            (
                r#""method":"CCSD(T)","solvent":"water","fno_threshold":1e-4"#,
                "solvent",
            ),
        ] {
            let error = validate_request(&spec(&format!(r#""method":{{{method_block}}}"#)))
                .expect_err(method_block);
            assert_eq!(error.code(), "UNSUPPORTED", "{error}");
            let text = error.to_string();
            assert!(
                text.contains("coupled cluster") || text.contains("coupled-cluster"),
                "{text}"
            );
            assert!(text.contains(names), "{text}");
        }
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one table of what an open shell runs and is refused, read row by row"
    )]
    fn an_open_shell_passes_the_door_on_the_canonical_methods_and_is_refused_the_rest_by_name() {
        let open = |rest: &str| {
            JobSpec::from_json(&format!(
                r#"{{"mol":{{"geom":"O 0 0 0\nH 0 0 0.97","mult":2}},{rest}}}"#
            ))
            .expect("spec")
        };
        for method in ["CCSD", "ccsd(t)"] {
            validate_request(&open(&format!(r#""method":{{"method":"{method}"}}"#)))
                .expect("UCCSD and UCCSD(T) run on an open shell");
            validate_request(&open(&format!(
                r#""method":{{"method":"{method}","frozen_core":1}},"engine":{{"fock":"dense"}}"#
            )))
            .expect("with a frozen core, over the dense array");
            // From factors, on both routes, and on an integral-direct
            // reference with a decomposition behind it.
            for engine in [
                r#""fock":"df""#,
                r#""cholesky_threshold":1e-6"#,
                r#""fock":"direct","cholesky_threshold":1e-6"#,
            ] {
                validate_request(&open(&format!(
                    r#""method":{{"method":"{method}"}},"engine":{{{engine}}}"#
                )))
                .expect("the factorised open-shell energies run");
                validate_request(&open(&format!(
                    r#""method":{{"method":"rohf-{method}"}},"engine":{{{engine}}}"#
                )))
                .expect("on an ROHF reference too");
            }
            validate_request(&open(&format!(
                r#""method":{{"method":"ROHF-{method}","frozen_core":1}}"#
            )))
            .expect("ROHF-referenced, over the dense array");
        }
        // The ROHF names are the canonical levels on another determinant,
        // and are refused a closed shell.
        assert_eq!(Level::parse("rohf-ccsd"), Some(Level::Ccsd));
        assert_eq!(Level::parse("ROHF-CCSD(T)"), Some(Level::CcsdT));
        assert_eq!(Level::parse("ROHF-PNO-CCSD"), None);
        let closed = JobSpec::from_json(
            r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"ROHF-CCSD(T)"}}"#,
        )
        .expect("spec");
        assert!(rohf_named(&closed));
        assert_eq!(method_label(&closed), Some("ROHF-CCSD(T)"));
        let error = validate_request(&closed).expect_err("a closed shell");
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        assert!(error.to_string().contains("multiplicity 1"), "{error}");
        for (rest, names) in [
            (r#""method":{"method":"PNO-CCSD"}"#, "PNO-CCSD"),
            (r#""method":{"method":"PNO-CCSD(T)"}"#, "PNO-CCSD(T)"),
            // The factorised energies run since 2026-11-17; what stays
            // refused on factors is everything but the plain energy.
            (
                r#""method":{"method":"CCSD(T)"},"engine":{"fock":"df"},"task":{"prop":"gradient"}"#,
                "task.prop = \"gradient\"",
            ),
            (
                r#""method":{"method":"CCSD","fno_threshold":1e-4},"engine":{"fock":"df"}"#,
                "method.fno_threshold",
            ),
            (
                r#""method":{"method":"CCSD","basis":"cc-pV[DT]Z"},"engine":{"fock":"df"}"#,
                "basis-set ladder",
            ),
            (
                r#""method":{"method":"CCSD"},"engine":{"fock":"direct"}"#,
                "engine.fock = \"direct\"",
            ),
            (
                r#""method":{"method":"CCSD","fno_threshold":1e-4},"engine":{"cholesky_threshold":1e-6}"#,
                "method.fno_threshold",
            ),
            (
                r#""method":{"method":"CCSD(T)"},"engine":{"rohf_convention":"davidson"}"#,
                "engine.rohf_convention",
            ),
            // The ROHF-referenced names: the energy only.
            (
                r#""method":{"method":"ROHF-CCSD(T)"},"task":{"prop":"gradient"}"#,
                "ROHF reference",
            ),
            (
                r#""method":{"method":"ROHF-CCSD","fno_threshold":1e-4}"#,
                "ROHF reference",
            ),
            (
                r#""method":{"method":"ROHF-CCSD"},"engine":{"fock":"direct"}"#,
                "engine.fock = \"direct\"",
            ),
        ] {
            let error = validate_request(&open(rest)).expect_err(rest);
            assert_eq!(error.code(), "UNSUPPORTED", "{rest}: {error}");
            let text = error.to_string();
            assert!(
                text.contains("coupled cluster") && text.contains(names),
                "{rest}: {text}"
            );
        }
        let text = validate_request(&open(r#""method":{"method":"PNO-CCSD"}"#))
            .expect_err("open-shell PNO")
            .to_string();
        assert!(text.contains("open-shell coupled cluster"), "{text}");
        assert!(text.contains("multiplicity 2"), "{text}");
        assert!(text.contains("name CCSD or CCSD(T)"), "{text}");
        // The excited states of an open shell: refused by the excitation
        // door or by this one, in either case naming what was asked.
        let error = crate::excitations::validate_request(&open(
            r#""method":{"method":"CCSD"},"task":{"prop":"excitations"}"#,
        ))
        .and_then(|()| {
            validate_request(&open(
                r#""method":{"method":"CCSD"},"task":{"prop":"excitations"}"#,
            ))
        })
        .expect_err("open-shell EOM-CCSD");
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
    }

    #[test]
    fn an_open_shell_is_sized_by_the_unrestricted_methods_and_their_ceiling() {
        let ceiling = unrestricted::MAX_ACTIVE_ORBITALS;
        admit_size(Level::CcsdT, None, None, ceiling, [5, 4], 0, None).expect("at the ceiling");
        admit_size(Level::Ccsd, None, None, ceiling + 2, [5, 4], 2, None).expect("two frozen");
        let error = admit_size(Level::Ccsd, None, None, ceiling + 1, [5, 4], 0, None)
            .expect_err("one over");
        assert_eq!(error.code(), "UNSUPPORTED");
        let text = error.to_string();
        assert!(text.contains("open-shell coupled cluster (CCSD)"), "{text}");
        assert!(text.contains(&format!("at most {ceiling}")), "{text}");
        // A count that would freeze an orbital the beta spin does not occupy.
        let error =
            admit_size(Level::CcsdT, None, None, 20, [5, 3], 4, None).expect_err("above n_beta");
        assert_eq!(error.code(), "UNSUPPORTED");
        let text = error.to_string();
        assert!(
            text.contains("4 frozen core orbitals and 3 beta electrons"),
            "{text}"
        );
        // Triplet water in 6-31G: 13 functions, 6 alpha and 4 beta electrons.
        let diis = CcsdSettings::default().diis_space;
        let bytes = workspace_bytes(Level::Ccsd, None, None, 13, [6, 4], 0, None).expect("bytes");
        assert_eq!(
            bytes,
            unrestricted::ccsd::workspace_bytes([6, 4], [7, 9], diis).expect("bytes")
        );
        let frozen = workspace_bytes(Level::Ccsd, None, None, 13, [6, 4], 2, None).expect("bytes");
        assert_eq!(
            frozen,
            unrestricted::ccsd::workspace_bytes([4, 2], [7, 9], diis).expect("bytes")
        );
        assert!(
            workspace_bytes(Level::CcsdT, None, None, 13, [6, 4], 0, None).expect("bytes") >= bytes
        );
        let text = cost_unknown(Level::CcsdT, Route::Dense, None, None, 13, [6, 4], 2, None);
        assert!(text.contains("UCCSD on the UHF reference"), "{text}");
        assert!(
            text.contains("4 α and 2 β correlated occupied and 7 α and 9 β virtual"),
            "{text}"
        );
        assert!(text.contains("(T) correction"), "{text}");
        assert!(text.ends_with("is not quoted"), "{text}");
        let singles_doubles =
            cost_unknown(Level::Ccsd, Route::Dense, None, None, 13, [6, 4], 0, None);
        assert!(
            !singles_doubles.contains("(T) correction"),
            "{singles_doubles}"
        );
        // From factors the ceiling and the reservation are the factorised
        // unrestricted methods' own: the dense orbital ceiling does not apply.
        let threads = rayon::current_num_threads();
        admit_size(Level::CcsdT, None, None, ceiling + 40, [5, 4], 0, Some(400))
            .expect("above the dense ceiling, from factors");
        let shape = unrestricted::factorized::Dimensions {
            basis_functions: 13,
            orbitals: 13,
            active_occupied: [4, 2],
            virtuals: [7, 9],
            vectors: 60,
        };
        let factored =
            workspace_bytes(Level::Ccsd, None, None, 13, [6, 4], 2, Some(60)).expect("bytes");
        assert_eq!(
            factored,
            unrestricted::factorized::ccsd::workspace_bytes(shape, diis, threads).expect("bytes")
                + 60 * 13 * 13 * 8
        );
        let error = admit_size(Level::CcsdT, None, None, 1200, [60, 59], 0, Some(6000))
            .expect_err("over the factorised ceiling");
        assert_eq!(error.code(), "UNSUPPORTED");
        let text = error.to_string();
        assert!(
            text.contains("factorised open-shell coupled cluster (CCSD(T))"),
            "{text}"
        );
        let text = cost_unknown(
            Level::Ccsd,
            Route::Fitted,
            None,
            None,
            13,
            [6, 4],
            0,
            Some(Vectors {
                admitted: 60,
                planned: 60,
            }),
        );
        assert!(
            text.contains("from three-index factors (60 vectors)"),
            "{text}"
        );
    }

    #[test]
    fn the_size_ceiling_is_the_methods_own_and_counts_the_frozen_core() {
        let ceiling = cc::MAX_ACTIVE_ORBITALS;
        admit_size(Level::Ccsd, None, None, ceiling, [5, 5], 0, None).expect("at the ceiling");
        admit_size(Level::CcsdT, None, None, ceiling + 3, [5, 5], 3, None)
            .expect("at the ceiling, three frozen");
        let error = admit_size(Level::CcsdT, None, None, ceiling + 1, [5, 5], 0, None)
            .expect_err("one over");
        assert_eq!(error.code(), "UNSUPPORTED");
        let text = error.to_string();
        assert!(text.contains("coupled cluster (CCSD(T))"), "{text}");
        assert!(
            text.contains(&format!("{} correlated orbitals", ceiling + 1)),
            "{text}"
        );
        assert!(text.contains(&format!("at most {ceiling}")), "{text}");
        assert!(admit_size(Level::Ccsd, None, None, ceiling + 4, [5, 5], 3, None).is_err());
    }

    #[test]
    fn the_planned_workspace_is_the_methods_own_reservation() {
        // Water in cc-pVDZ: 24 functions, 5 occupied.
        let diis = CcsdSettings::default().diis_space;
        let all_electron =
            workspace_bytes(Level::Ccsd, None, None, 24, [5, 5], 0, None).expect("bytes");
        assert_eq!(
            all_electron,
            ccsd::workspace_bytes(5, 19, diis).expect("bytes")
        );
        let frozen = workspace_bytes(Level::Ccsd, None, None, 24, [5, 5], 1, None).expect("bytes");
        assert_eq!(frozen, ccsd::workspace_bytes(4, 19, diis).expect("bytes"));
        // (T) never needs less than the singles and doubles it follows.
        assert!(
            workspace_bytes(Level::CcsdT, None, None, 24, [5, 5], 0, None).expect("bytes")
                >= all_electron
        );
        // Nothing to correlate still prices the integral sort, never nothing.
        assert!(workspace_bytes(Level::CcsdT, None, None, 2, [1, 1], 1, None).expect("bytes") > 0);
        // A pair-natural-orbital job has no dense form to price.
        for level in [Level::PnoCcsd, Level::PnoCcsdT] {
            let error = workspace_bytes(level, None, None, 24, [5, 5], 0, None).expect_err("dense");
            assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        }
    }

    #[test]
    fn the_differential_overlap_grid_is_priced_and_refused_outside_its_elements() {
        let df = r#""fock":"df""#;
        let overlap =
            domains(df, r#"{"domains":{"criterion":"differential_overlap"}}"#).expect("overlap");
        let mulliken = domains(df, r#"{"domains":{}}"#).expect("mulliken");
        let parse = |geom: &str| {
            let format = qemicore_mol::io::Format::classify(geom).expect("format");
            qemicore_mol::io::parse(geom, format, 0, 1).expect("molecule")
        };
        let water = parse("O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587");
        let points = u64::try_from(
            criterion_grid_settings()
                .pruned_points(&water)
                .expect("points"),
        )
        .expect("count");
        // Water in cc-pVDZ: 24 functions, each point holding its own 48
        // bytes and 24 values.
        assert_eq!(
            criterion_grid_bytes(Level::PnoCcsdT, Some(&overlap), &water, 24).expect("bytes"),
            points * (48 + 8 * 24)
        );
        assert_eq!(GRID_BYTES_PER_POINT, 48);
        for (level, controls) in [
            (Level::PnoCcsdT, Some(&mulliken)),
            (Level::PnoCcsdT, None),
            (Level::CcsdT, None),
        ] {
            assert_eq!(
                criterion_grid_bytes(level, controls, &water, 24).expect("nothing"),
                0
            );
        }
        // The grid's atomic data cover H-La and Hf-Rn: iron is priced like
        // any other atom, and a lanthanide (built directly) is refused, by
        // name, and only under the criterion that reads the grid.
        let iron = parse("Fe 0 0 0");
        assert!(
            criterion_grid_bytes(Level::PnoCcsdT, Some(&overlap), &iron, 30).expect("iron") > 0
        );
        let mut cerium = iron.clone();
        cerium.atoms[0].z = 58;
        let error =
            criterion_grid_bytes(Level::PnoCcsdT, Some(&overlap), &cerium, 30).expect_err("cerium");
        assert_eq!(error.code(), "UNSUPPORTED", "{error}");
        let text = error.to_string();
        assert!(
            text.contains("differential-overlap domains") && text.contains("Z = 58"),
            "{text}"
        );
        assert_eq!(
            criterion_grid_bytes(Level::PnoCcsdT, Some(&mulliken), &cerium, 30).expect("mulliken"),
            0
        );
    }

    #[test]
    fn the_cost_statement_names_the_scaling_and_quotes_no_number_of_seconds() {
        let text = cost_unknown(Level::CcsdT, Route::Dense, None, None, 24, [5, 5], 1, None);
        assert!(text.contains("o²v⁴ per iteration"), "{text}");
        assert!(text.contains("o³v⁴"), "{text}");
        assert!(text.contains("o = 4") && text.contains("v = 19"), "{text}");
        assert!(
            text.contains("no timing model covers coupled cluster"),
            "{text}"
        );
        let singles_doubles =
            cost_unknown(Level::Ccsd, Route::Dense, None, None, 24, [5, 5], 0, None);
        assert!(!singles_doubles.contains("o³v⁴"), "{singles_doubles}");
        assert!(singles_doubles.contains("o = 5"), "{singles_doubles}");
        assert!(
            singles_doubles.ends_with("is not quoted"),
            "{singles_doubles}"
        );
        assert!(!text.contains("pair-natural-orbital"), "{text}");
    }
}
