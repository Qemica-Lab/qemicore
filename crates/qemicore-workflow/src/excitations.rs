//! Excited-state jobs: `task.prop = "excitations"`.
//!
//! The methods themselves live in [`qemicore_dft::tddft`] and
//! [`qemicore_corr::cc::eom`], each with its own card. This module is the job
//! layer's side of them, in the shape [`crate::coupled_cluster`] and
//! [`crate::multireference`] give the ground-state families: which requests
//! ask for excited states, which of those this build runs, and how a
//! converged reference becomes the block a result carries.
//!
//! # What runs
//!
//! The lowest singlet and triplet excitation energies of an isolated
//! closed-shell molecule at its one geometry. The level of theory is the
//! job's `method`, not a method name of its own:
//!
//! | `method` | `task.excitations.approximation` | states |
//! |---|---|---|
//! | `HF`, `RHF` | `tda` (default) | CIS |
//! | `HF`, `RHF` | `full` | TDHF |
//! | `HF`, `RHF` with a functional | `tda` (default) | TDA |
//! | `HF`, `RHF` with a functional | `full` | TDDFT |
//! | `CCSD` (or `EOM-CCSD`) | — | EOM-CCSD |
//!
//! `EOM-CCSD` as a method name is accepted on an excitation job and is the
//! same job as `CCSD`: the canonical document, and so the run id, spell it
//! `CCSD`. On any other property the name is refused, because the energy of
//! an EOM-CCSD job's ground state is the CCSD energy and has that name.
//!
//! The linear-response states are evaluated over the dense or the
//! integral-direct two-electron representation — the two agree to rounding —
//! and the EOM-CCSD ones over whatever its ground state reads: the dense
//! array, or the three-index factors of the coupled-cluster module's
//! factorised routes. A frozen core reaches EOM-CCSD through its CCSD ground
//! state.
//!
//! # EOM-CCSD from factors
//!
//! With `engine.fock = "df"` or `engine.cholesky_threshold` an EOM-CCSD job
//! runs the factorised CCSD of [`crate::coupled_cluster`] — the same
//! reference, factors and mean field a CCSD energy job on that route gets —
//! and then [`eom::factorized`] on its amplitudes. That route forms no
//! four-index array of any kind and is admitted by its own
//! [`eom::factorized::workspace_bytes`] against
//! [`qemicore_corr::cc::factorized::MAX_WORKSPACE_BYTES`], not by the dense
//! equations' [`eom::MAX_CORRELATED_ORBITALS`]. It computes singlet
//! excitation energies, eigenvectors and reference weights and nothing else:
//! triplets, and the oscillator strengths and transition moments that need
//! the left eigenvectors, are refused on it by name (`refuse_factorised`),
//! with the two ways through — singlet energies only, or the dense route.
//! Every state's budget carries the factors' heuristic term, and the block
//! records the factors ([`ExcitationFactorization`]).
//!
//! # What is refused, and where
//!
//! Everything else, by name, in `validate_request`, which every entry
//! point of the crate calls before it routes the job and before the other
//! doors: an open shell, every correlated method but CCSD, a cell, a retained
//! interaction, an effective core potential, an X2C Hamiltonian, SMD or
//! EOM-CCSD in a continuum, embedding charges, an accuracy target, a density-fitted or factorized
//! integral representation on a linear-response job, triplets or a spectrum
//! from factors, a frozen core on a linear-response job, a basis-set ladder,
//! counterpoise and every analysis or export of the reference. The same door refuses the `task.excitations` block on a job
//! that does not ask for excited states.
//!
//! A density-fitted linear response is refused rather than labelled. The states it
//! gives differ from the exact-integral ones by the fitting error of the
//! response integrals, which the method does not estimate per state; until
//! it does, the two representations offered are the two that agree.
//!
//! # In a continuum
//!
//! A linear-response job with `method.solvent = "cpcm"` or `"cosmo"`
//! converges its ground state in the static continuum and runs
//! [`tddft::solvent::run`] on that reference
//! ([`tddft::Molecular::with_environment`]) with the optical and static
//! responses of [`qemicore_solv::nonequilibrium`]: the zeroth-order states
//! (frozen ground-state field), the linear-response states with
//! `task.excitations.solvent_kernel` (nonequilibrium by default), and each
//! state's state-specific terms (ptSS/cLR absorption, equilibrium, emission,
//! reorganisation) on the unrelaxed difference density. The optical
//! dielectric constant is `method.optical_dielectric` or the named solvent's
//! `n²`; each state's budget carries its residuals and the ptSS–LR spread.
//!
//! # What the result carries
//!
//! [`Energies::total`](qemicore_common::schema::result::Energies) stays the
//! ground state's energy at the job's level — Hartree–Fock, Kohn–Sham, or
//! CCSD with its `coupled_cluster` block — and the result's budget brackets
//! that energy and nothing else.
//! [`CalcResult::excitations`](qemicore_common::schema::result::CalcResult)
//! carries the states. What each method says about its own error is passed
//! through as it said it: "not estimated" for the linear-response methods,
//! whose budget holds the eigensolver residual only, and for EOM-CCSD a
//! heuristic term per state, labelled a heuristic.
//!
//! A full-response job on a reference that is not a minimum of its own
//! energy has no real excitation spectrum and fails, as `SCF_UNSTABLE`, with
//! the unstable Hessian named. A Tamm–Dancoff job on the same reference runs
//! and warns.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::error::{Severity, Warning};
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, TermKind};
use qemicore_common::schema::job::{ExcitationsSpec, FrozenCoreSpec, JobSpec, SpectrumSpec};
use qemicore_common::schema::result::{
    EomGroundInfo, ExcitationContribution, ExcitationDouble, ExcitationFactorization,
    ExcitationSolve, ExcitationsInfo, ExcitedStateInfo, SpectrumInfo, SumRuleInfo,
    TransitionMoments,
};
use qemicore_common::{QError, Result};
use qemicore_corr::cc::eom::{self, EomSettings};
use qemicore_corr::cc::factorized::{self as cc_factorized, Dimensions, Origin};
use qemicore_corr::cc::{self, CcsdResult};
use qemicore_dft::contribution::XcContribution;
use qemicore_dft::grid::GridSettings;
use qemicore_dft::tddft::spectrum::{self, Broadening, LineShape};
use qemicore_dft::tddft::{self, casida, tda};
use qemicore_ints::{Axis, Derivative, IntegralEngine, OneElectronOperator};
use qemicore_mol::Molecule;
use qemicore_scf::ScfSettings;
use qemicore_scf::rhf::RhfResult;
use qemicore_tensor::dense::Matrix;

use crate::coupled_cluster::Route;

/// The value of `task.prop` this module answers to.
pub const PROPERTY: &str = "excitations";

/// The method name accepted on an excitation job as another spelling of
/// `CCSD`.
pub const EOM_ALIAS: &str = "EOM-CCSD";

/// The method labels a result's block can carry.
pub const METHODS: [&str; 5] = ["CIS", "TDA", "TDHF", "TDDFT", "EOM-CCSD"];

/// The warning raised when the lowest Tamm–Dancoff root is not positive: the
/// reference is not the ground state of its own method.
pub const TDA_ROOT_WARNING: &str = "TDA_NONPOSITIVE_ROOT";
/// The warning raised when an occupied orbital of the reference lies at or
/// above a virtual one.
pub const NOT_AUFBAU_WARNING: &str = "EXCITATION_REFERENCE_NOT_AUFBAU";
/// The warning raised for an EOM-CCSD state whose singles weight is under
/// [`eom::SINGLES_WEIGHT_THRESHOLD`].
pub const DOUBLE_EXCITATION_WARNING: &str = "EOM_DOUBLE_EXCITATION";
/// The code of a condition a method reported that this module has no more
/// specific code for.
pub const METHOD_WARNING: &str = "EXCITATION_METHOD_WARNING";

/// The eigensolver of [`qemicore_corr::cc::eom`], which reports none by name.
const EOM_ALGORITHM: &str = "non-symmetric Davidson on the similarity-transformed Hamiltonian";

/// Whether a job asks for excited states.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task.prop == PROPERTY
}

/// Whether an excitation job names a solvent model or any of its controls.
fn solvated(spec: &JobSpec) -> bool {
    !spec.method.solvent.is_empty()
        || spec.method.dielectric.is_some()
        || spec.method.cavity.is_some()
        || spec.method.solvent_name.is_some()
        || spec.method.optical_dielectric.is_some()
        || spec.method.continuum.is_some()
}

/// The spellings of the solvent kernel.
const KERNELS: [(&str, tddft::solvent::Kernel); 3] = [
    ("nonequilibrium", tddft::solvent::Kernel::Nonequilibrium),
    ("equilibrium", tddft::solvent::Kernel::Equilibrium),
    ("none", tddft::solvent::Kernel::None),
];

/// Which kind of excited-state method a job's level selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Family {
    /// Linear response of a Hartree–Fock or Kohn–Sham determinant: CIS,
    /// TDHF, TDA, TDDFT.
    Response,
    /// Equation-of-motion coupled cluster on a CCSD ground state.
    Eom,
}

/// The spin symmetries a job asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Spins {
    /// Singlets only.
    Singlet,
    /// Triplets only.
    Triplet,
    /// Both, each with the full number of roots.
    Both,
}

/// The spellings of [`Spins`].
const SPINS: [(&str, Spins); 3] = [
    ("singlet", Spins::Singlet),
    ("triplet", Spins::Triplet),
    ("both", Spins::Both),
];

impl Spins {
    fn name(self) -> &'static str {
        SPINS
            .iter()
            .find(|(_, spins)| *spins == self)
            .map_or("singlet", |(name, _)| name)
    }

    /// Whether singlets are among them.
    pub(crate) const fn singlets(self) -> bool {
        !matches!(self, Self::Triplet)
    }

    /// Whether triplets are among them.
    pub(crate) const fn triplets(self) -> bool {
        !matches!(self, Self::Singlet)
    }
}

/// Whether the de-excitation block of the response problem is kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Approximation {
    /// Tamm–Dancoff: CIS on Hartree–Fock, TDA with a functional.
    Tda,
    /// The full problem: TDHF and TDDFT.
    Full,
}

/// The spellings of [`Approximation`].
const APPROXIMATIONS: [(&str, Approximation); 2] =
    [("tda", Approximation::Tda), ("full", Approximation::Full)];

impl Approximation {
    fn name(self) -> &'static str {
        APPROXIMATIONS
            .iter()
            .find(|(_, approximation)| *approximation == self)
            .map_or("tda", |(name, _)| name)
    }
}

/// The spellings of [`LineShape`].
const SHAPES: [(&str, LineShape); 2] = [
    ("gaussian", LineShape::Gaussian),
    ("lorentzian", LineShape::Lorentzian),
];

fn shape_name(shape: LineShape) -> &'static str {
    SHAPES
        .iter()
        .find(|(_, candidate)| *candidate == shape)
        .map_or("gaussian", |(name, _)| name)
}

/// The controls an excitation job runs with: the methods' own defaults with
/// whatever `task.excitations` set written over them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Controls {
    /// Which kind of method the job's level selects.
    pub(crate) family: Family,
    /// States wanted of each spin asked for.
    pub(crate) roots: usize,
    /// The spins asked for.
    pub(crate) spins: Spins,
    /// Tamm–Dancoff or full response; read by [`Family::Response`] only.
    pub(crate) approximation: Approximation,
    /// Residual norm at which a state is converged, in Hartree.
    pub(crate) tolerance: f64,
    /// Eigensolver iterations allowed per spin.
    pub(crate) max_iterations: u32,
    /// The broadening of the singlet spectrum, when one was asked for.
    pub(crate) spectrum: Option<Broadening>,
    /// How EOM-CCSD reads the integrals — the route of its CCSD ground state
    /// — and [`Route::Dense`] for linear response, which no factorised route
    /// serves. Not part of the canonical block: the engine block it is read
    /// from already is.
    pub(crate) route: Route,
    /// The solvent kernel of a job in a C-PCM or COSMO continuum; `None`
    /// in the gas phase.
    pub(crate) kernel: Option<tddft::solvent::Kernel>,
}

impl Controls {
    /// The settings one linear-response solve of `spin` runs with.
    fn response_settings(&self, spin: tddft::Spin) -> tddft::Settings {
        tddft::Settings {
            roots: self.roots,
            spin,
            tolerance: self.tolerance,
            max_iterations: self.max_iterations,
            ..tddft::Settings::default()
        }
    }

    /// The settings the EOM-CCSD calculation runs with.
    fn eom_settings(&self) -> EomSettings {
        EomSettings {
            singlets: if self.spins.singlets() { self.roots } else { 0 },
            triplets: if self.spins.triplets() { self.roots } else { 0 },
            residual_tolerance: self.tolerance,
            max_iterations: self.max_iterations,
            ..EomSettings::default()
        }
    }

    /// The linear-response spins, in the order they are solved.
    fn response_spins(&self) -> Vec<tddft::Spin> {
        let mut spins = Vec::with_capacity(2);
        if self.spins.singlets() {
            spins.push(tddft::Spin::Singlet);
        }
        if self.spins.triplets() {
            spins.push(tddft::Spin::Triplet);
        }
        spins
    }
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

/// How every refusal of this door begins, so that it names what was asked
/// whichever part of the request it turns on.
const SUBJECT: &str = "excited states (task.prop = \"excitations\")";

/// Whether a job's method is the EOM-CCSD spelling of `CCSD`.
fn names_alias(spec: &JobSpec) -> bool {
    spec.method.method.eq_ignore_ascii_case(EOM_ALIAS)
}

/// Write `CCSD` over the `EOM-CCSD` spelling on an excitation job, so that
/// the two are one document and everything downstream reads one method
/// table. Nothing for any other job.
pub(crate) fn canonicalize_method(spec: &mut JobSpec) {
    if requested(spec) && names_alias(spec) {
        crate::coupled_cluster::METHODS[0].clone_into(&mut spec.method.method);
    }
}

/// The family a job's method selects, or the refusal of a method no excited
/// state is built on.
fn family(spec: &JobSpec) -> Result<Family> {
    let method = spec.method.method.as_str();
    let is = |name: &str| method.eq_ignore_ascii_case(name);
    if is("HF") || is("RHF") {
        return Ok(Family::Response);
    }
    if is(crate::coupled_cluster::METHODS[0]) || is(EOM_ALIAS) {
        return Ok(Family::Eom);
    }
    let on = format!("{SUBJECT} with method.method = {method:?}");
    if is("UHF") || is("ROHF") {
        return Err(refuse(
            on,
            "only closed-shell RHF and RKS references are implemented: no unrestricted or \
             restricted open-shell response, and no spin-flip excitations. Name HF or RHF on a \
             closed-shell molecule",
        ));
    }
    if is("MP2") {
        return Err(refuse(
            on,
            "no excited-state method is built on an MP2 ground state in this build (no CIS(D), \
             no ADC(2)). HF or RHF gives CIS and TDHF, a functional gives TDA and TDDFT, and \
             CCSD gives EOM-CCSD",
        ));
    }
    if is(crate::coupled_cluster::METHODS[1]) {
        return Err(refuse(
            on,
            "the perturbative triples of CCSD(T) are a ground-state coupled-cluster \
             correction and no triples-corrected excited-state method exists in this build. \
             Name CCSD for EOM-CCSD",
        ));
    }
    if crate::multireference::requested(spec).is_some() {
        return Err(refuse(
            on,
            "the multireference methods are single-point energies, not an excitation job: \
             a state-averaged CASSCF, NEVPT2 or CASPT2 (task.prop = \"energy\", \
             method.multireference.states) lists the energy of each state it averages, \
             method.multireference.multistate couples them, and no excited selected-CI roots \
             exist in this build. HF, a functional or CCSD \
             give CIS/TDHF, TDA/TDDFT and EOM-CCSD",
        ));
    }
    if crate::coupled_cluster::requested(spec).is_some()
        || crate::coupled_cluster::refused_name(method).is_some()
    {
        return Err(refuse(
            on,
            "no equation-of-motion method is built on a pair-natural-orbital ground state in \
             this build. Name CCSD for EOM-CCSD on the canonical amplitudes",
        ));
    }
    Err(refuse(
        on,
        "excited states are computed on a closed-shell HF or RHF reference (CIS, TDHF), on the \
         same with method.functional or method.xc (TDA, TDDFT), and on a CCSD ground state \
         (EOM-CCSD). No other method has an excited-state counterpart in this build",
    ))
}

/// The door every request goes through before it is routed, ahead of the
/// other doors.
///
/// A job that asks for excited states is refused here for everything this
/// build does not compute with them, so the refusal names the excited
/// states whichever route the rest of the request would otherwise have
/// taken. A job that does not passes untouched unless it carries what only
/// those jobs may: the `task.excitations` block, or the `EOM-CCSD` method
/// name.
///
/// # Errors
/// Returns [`QError::Unsupported`] naming the excited states and the part of
/// the request that cannot be combined with them, and
/// [`QError::InvalidInput`] naming the field for a misplaced block, a control
/// the level does not read and a value out of range.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if !requested(spec) {
        if spec.task.excitations.is_some() {
            return Err(invalid(
                "task.excitations",
                format!(
                    "the excitation controls belong to task.prop = \"{PROPERTY}\"; task.prop is \
                     {:?}, which reads none of them. Set task.prop to \"{PROPERTY}\", or drop \
                     the block",
                    spec.task.prop
                ),
            ));
        }
        if names_alias(spec) {
            return Err(refuse(
                format!(
                    "method.method = {:?} with task.prop = {:?}",
                    spec.method.method, spec.task.prop
                ),
                "EOM-CCSD is the excited-state method of a CCSD ground state and is a method \
                 name on an excitation job only. Set task.prop to \"excitations\" for the \
                 excited states, or name CCSD for the ground-state energy",
            ));
        }
        return Ok(());
    }
    refuse_other_hamiltonians(spec)?;
    let family = family(spec)?;
    refuse_open_shell(spec)?;
    refuse_contract(spec)?;
    refuse_other_integrals(spec, family)?;
    refuse_other_spaces(spec, family)?;
    refuse_other_kernels(spec)?;
    refuse_reference_analyses(spec, family)?;
    refuse_factorised(&controls(family, spec)?)
}

/// A cell, a retained interaction, an effective core potential, an X2C
/// Hamiltonian or an environment: each is another Hamiltonian than the
/// all-electron molecular one the response is implemented in.
fn refuse_other_hamiltonians(spec: &JobSpec) -> Result<()> {
    if crate::periodic::requested(spec) {
        return Err(refuse(
            format!("{SUBJECT} of a periodic system (a cell or a crystal format)"),
            "excited states are computed for an isolated molecule only; the periodic route has \
             no response solver: its electronic engines are plane-wave Kohn–Sham DFT \
             (method.method = \"PW-DFT\") and the Gaussian Bloch Hartree–Fock, DFT and MP2 \
             methods (\"GTO-HF\", \"GTO-DFT\", \"GTO-MP2\"), which compute ground states",
        ));
    }
    if crate::interaction::requested(spec) {
        return Err(refuse(
            format!("{SUBJECT} with a retained interaction (engine.interaction)"),
            "the retained-interaction route has no excited-state solver; drop \
             engine.interaction",
        ));
    }
    if spec.method.ecp.is_some() || crate::ecp::requested(spec) {
        return Err(refuse(
            format!(
                "{SUBJECT} with an effective core potential (method.method = {:?}, method.ecp)",
                spec.method.method
            ),
            "the paired-ECP route runs its own mean-field methods and has no response solver; \
             excited states are all-electron only in this build",
        ));
    }
    if spec.method.nuclei.is_some() || crate::x2c::requested(spec) {
        return Err(refuse(
            format!(
                "{SUBJECT} with an X2C Hamiltonian or an explicit nuclear model \
                 (method.method = {:?}, method.nuclei)",
                spec.method.method
            ),
            "the X2C route runs its own mean-field methods and has no response solver; excited \
             states use the non-relativistic point-nucleus Hamiltonian only in this build",
        ));
    }
    if solvated(spec) {
        let model = spec.method.solvent.trim().to_ascii_lowercase();
        if model == crate::environment::SMD_MODEL {
            return Err(refuse(
                format!("{SUBJECT} in the SMD solvation model (method.solvent = \"smd\")"),
                "excited states in a continuum are computed with C-PCM or COSMO, whose optical \
                 and static responses the nonequilibrium kernel is built from \
                 (qemicore_solv::nonequilibrium); SMD's IEF-PCM response has none here. Set \
                 method.solvent = \"cpcm\" or \"cosmo\"",
            ));
        }
        if family(spec)? == Family::Eom {
            return Err(refuse(
                format!("{SUBJECT} of EOM-CCSD in a solvent model"),
                "the nonequilibrium continuum is wired into the linear-response methods (CIS, \
                 TDA, TDHF, TDDFT) only; a coupled-cluster ground state in a continuum is not \
                 offered. Use a Hartree-Fock or Kohn-Sham reference",
            ));
        }
    }
    if spec.embedding.is_some() {
        return Err(refuse(
            format!("{SUBJECT} in external point charges (embedding)"),
            "point-charge embedding is implemented for ground-state HF and Kohn-Sham energies \
             only: the response is evaluated in the bare molecular Hamiltonian, which the \
             embedded orbitals are not stationary for. Drop the embedding block",
        ));
    }
    Ok(())
}

/// A multiplicity other than one.
fn refuse_open_shell(spec: &JobSpec) -> Result<()> {
    if spec.mol.mult == 1 {
        return Ok(());
    }
    Err(refuse(
        format!(
            "{SUBJECT} of an open shell (multiplicity {})",
            spec.mol.mult
        ),
        "only closed-shell references are implemented: no unrestricted or restricted \
         open-shell response, no spin-flip excitations and no open-shell EOM-CCSD. The triplet \
         states of a closed-shell molecule are task.excitations.spin = \"triplet\" on the \
         singlet job",
    ))
}

/// An accuracy target or its budget.
fn refuse_contract(spec: &JobSpec) -> Result<()> {
    for (field, value) in [
        ("task.target", spec.task.target.as_deref()),
        ("task.budget", spec.task.budget.as_deref()),
    ] {
        if let Some(value) = value {
            return Err(refuse(
                format!("{SUBJECT} with {field} = {value:?}"),
                "the accuracy contract chooses a level for a ground-state relative energy it \
                 has an error model for; it has none for an excitation energy. Drop task.target \
                 and task.budget and pin the method",
            ));
        }
    }
    Ok(())
}

/// A density-fitted Fock build, an auxiliary basis or a Cholesky
/// factorization on a linear-response job, and an integral-direct build with
/// no factorization behind it on an EOM-CCSD one. The factorised routes of
/// EOM-CCSD are its CCSD ground state's, whose door
/// ([`crate::coupled_cluster::validate_request`]) refuses what neither of
/// them is — both at once, a threshold above the methods' own, a correlation
/// set with no fit to use it — and what they do not compute is refused by
/// [`refuse_factorised`]. An unknown `engine.fock` spelling is left to the
/// resolver, which lists the spellings.
fn refuse_other_integrals(spec: &JobSpec, family: Family) -> Result<()> {
    const FITTED: &str = "a fitted response differs from the exact-integral one by the fitting \
        error of the response integrals, which is not estimated per state, so it is refused \
        rather than reported unlabelled. Set engine.fock to \"dense\" or \"direct\" (a \
        linear-response job) or leave it unset";
    const EOM_DIRECT: &str = "an integral-direct reference holds no four-index array for the \
        dense EOM-CCSD equations to read, and none is built behind it. Add \
        engine.cholesky_threshold: the Cholesky vectors are then decomposed integral-directly \
        and the factorised CCSD and EOM-CCSD (singlet energies) run from them. Or set \
        engine.fock to \"df\" for the density-fitted route, or leave it unset for the dense \
        one";
    if family == Family::Eom {
        if spec.engine.fock.as_deref() == Some("direct") && spec.engine.cholesky_threshold.is_none()
        {
            return Err(refuse(
                format!("{SUBJECT} by EOM-CCSD with engine.fock = \"direct\""),
                EOM_DIRECT,
            ));
        }
        return Ok(());
    }
    if spec.engine.fock.as_deref() == Some("df") {
        return Err(refuse(
            format!("{SUBJECT} with engine.fock = \"df\""),
            FITTED,
        ));
    }
    for (field, value) in [
        ("engine.auxiliary", spec.engine.auxiliary.as_deref()),
        (
            "engine.auxiliary_correlation",
            spec.engine.auxiliary_correlation.as_deref(),
        ),
    ] {
        if let Some(value) = value {
            return Err(refuse(
                format!("{SUBJECT} with {field} = {value:?}"),
                FITTED,
            ));
        }
    }
    if let Some(threshold) = spec.engine.cholesky_threshold {
        return Err(refuse(
            format!(
                "{SUBJECT} with a Cholesky factorization (engine.cholesky_threshold = \
                 {threshold:e})"
            ),
            "no linear-response method reads factorized integrals in this build. Drop \
             engine.cholesky_threshold; EOM-CCSD (method.method = \"CCSD\") runs from Cholesky \
             vectors, for singlet excitation energies",
        ));
    }
    Ok(())
}

/// How a factorised route was asked for, as a refusal names it.
fn route_request(route: Route) -> String {
    match route {
        Route::Fitted => "engine.fock = \"df\"".to_owned(),
        Route::Cholesky(threshold) => format!("engine.cholesky_threshold = {threshold:e}"),
        Route::Dense => "the dense array".to_owned(),
    }
}

/// What factorised EOM-CCSD does not compute, asked of it: triplet states,
/// and the spectrum, which is drawn from oscillator strengths it has no left
/// eigenvectors for. Nothing for any other job.
///
/// # Errors
/// Returns [`QError::Unsupported`] naming the excited states, what was asked
/// and the route, with the two ways through.
fn refuse_factorised(resolved: &Controls) -> Result<()> {
    if resolved.family != Family::Eom || resolved.route == Route::Dense {
        return Ok(());
    }
    let factors = route_request(resolved.route);
    if resolved.spins.triplets() {
        return Err(refuse(
            format!(
                "{SUBJECT} by EOM-CCSD with triplet states (task.excitations.spin = {:?}) from \
                 factorised integrals ({factors})",
                resolved.spins.name()
            ),
            &format!(
                "factorised EOM-CCSD computes singlet excitation energies only: its product is \
                 the derivative of the closed-shell amplitude equations, which a triplet vector \
                 leaves. Set task.excitations.spin to \"singlet\" for the singlet energies on \
                 this route, or drop the factorisation (engine.fock, engine.cholesky_threshold) \
                 for the dense route, which computes triplets up to {} correlated orbitals",
                eom::MAX_CORRELATED_ORBITALS
            ),
        ));
    }
    if resolved.spectrum.is_some() {
        return Err(refuse(
            format!(
                "{SUBJECT} by EOM-CCSD with a spectrum (task.excitations.spectrum) from \
                 factorised integrals ({factors})"
            ),
            &format!(
                "a spectrum is drawn from oscillator strengths, which need the left \
                 eigenvectors and the Lambda equations; factorised EOM-CCSD evaluates no \
                 left-hand product and computes no transition property. Drop \
                 task.excitations.spectrum for the singlet energies on this route, or drop the \
                 factorisation (engine.fock, engine.cholesky_threshold) for the dense route, \
                 which computes them up to {} correlated orbitals",
                eom::MAX_CORRELATED_ORBITALS
            ),
        ));
    }
    Ok(())
}

/// Whether `method.frozen_core` asks for a frozen core at all.
fn freezes_core(spec: &JobSpec) -> bool {
    match spec.method.frozen_core.as_ref() {
        None | Some(FrozenCoreSpec::Count(0)) => false,
        Some(FrozenCoreSpec::Named(name)) => !name.eq_ignore_ascii_case("none"),
        Some(FrozenCoreSpec::Count(_)) => true,
    }
}

/// Functional names of the two families whose response kernel does not
/// exist here, as a caller is likely to spell them. The functional layer has
/// neither family, so a ground-state job with one of these names is refused
/// by that layer as an unknown functional; an excitation job is refused
/// here, first, in the words of the method that would have needed the
/// kernel.
const RANGE_SEPARATED: [&str; 12] = [
    "CAM-B3LYP",
    "WB97",
    "WB97X",
    "WB97X-D",
    "WB97X-D3",
    "WB97X-V",
    "WB97M-V",
    "LC-WPBE",
    "LC-BLYP",
    "LRC-WPBEH",
    "HSE06",
    "HSE03",
];
/// See [`RANGE_SEPARATED`].
const META_GGA: [&str; 15] = [
    "SCAN", "R2SCAN", "R2SCANH", "R2SCAN0", "R2SCAN50", "RSCAN", "TPSS", "TPSSH", "REVTPSS", "M06",
    "M06-L", "M06-2X", "MN15", "B97M-V", "PW6B95",
];

/// A functional whose kernel the linear-response methods do not have.
fn refuse_other_kernels(spec: &JobSpec) -> Result<()> {
    let name = spec.method.functional.to_ascii_uppercase();
    let scope = if RANGE_SEPARATED.contains(&name.as_str()) {
        tddft::OutOfScope::RangeSeparatedKernel
    } else if META_GGA.contains(&name.as_str()) {
        tddft::OutOfScope::MetaGgaKernel
    } else {
        return Ok(());
    };
    // The method's own refusal, under this door's subject.
    let (what, hint) = match scope.refusal() {
        QError::Unsupported { what, hint } => (what, hint.unwrap_or_default()),
        other => (other.to_string(), String::new()),
    };
    Err(refuse(
        format!(
            "{SUBJECT} with method.functional = {:?}: {what}",
            spec.method.functional
        ),
        &format!(
            "{hint}. TDA and TDDFT run with the LDA, GGA and global-hybrid functionals this \
             build has (SVWN, PBE, PBE0, B3LYP, BLYP) or one composed with method.xc"
        ),
    ))
}

/// A functional under EOM-CCSD, a frozen core under linear response, frozen
/// natural orbitals and basis-set ladders.
fn refuse_other_spaces(spec: &JobSpec, family: Family) -> Result<()> {
    let kohn_sham = !spec.method.functional.is_empty() || spec.method.xc.is_some();
    match family {
        Family::Eom if kohn_sham => {
            return Err(refuse(
                format!("{SUBJECT} by EOM-CCSD on a Kohn-Sham reference"),
                "a functional and a coupled-cluster method are two different answers to the \
                 correlation problem and this build does not combine them. Drop \
                 method.functional and method.xc for EOM-CCSD, or name RHF with the functional \
                 for TDA and TDDFT",
            ));
        }
        Family::Response if freezes_core(spec) => {
            return Err(refuse(
                format!("{SUBJECT} by linear response with a frozen core (method.frozen_core)"),
                "CIS, TDHF, TDA and TDDFT excite from every occupied orbital of the reference; \
                 a frozen core is a statement about a correlated method and is not accepted \
                 and discarded. Drop method.frozen_core; it reaches EOM-CCSD through its CCSD \
                 ground state",
            ));
        }
        _ => {}
    }
    if let Some(threshold) = spec.method.fno_threshold {
        return Err(refuse(
            format!(
                "{SUBJECT} with frozen natural orbitals (method.fno_threshold = {threshold:e})"
            ),
            "the frozen-natural-orbital truncation is implemented for MP2 ground states only. \
             Drop method.fno_threshold",
        ));
    }
    if spec.method.basis.contains('[') {
        return Err(refuse(
            format!(
                "{SUBJECT} with a basis-set extrapolation ({})",
                spec.method.basis
            ),
            "the ladder extrapolates ground-state Hartree-Fock and MP2 energies; no \
             extrapolation of an excitation energy is implemented. Name one basis set",
        ));
    }
    Ok(())
}

/// Everything a job can ask for that is computed from the ground-state
/// reference: its density, its orbitals, fragments of it, or an active
/// space in it.
fn refuse_reference_analyses(spec: &JobSpec, family: Family) -> Result<()> {
    let task = &spec.task;
    // On an excitation job task.irreps labels the excited states
    // ([`StateSymmetry`]), of either family.
    let _ = family;
    let asked = [
        ("task.counterpoise", task.counterpoise.is_some()),
        ("task.split_calibration", task.split_calibration.is_some()),
        ("task.active_space", task.active_space.is_some()),
        ("task.encoding", task.encoding.is_some()),
        ("task.spectral", task.spectral.is_some()),
        ("task.sparsity", task.sparsity.is_some()),
        ("task.dynamics", task.dynamics.is_some()),
        ("task.localize", task.localize.is_some()),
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
        ("task.fcidump", task.fcidump),
    ];
    match asked.iter().find(|(_, set)| *set) {
        None => Ok(()),
        Some((field, _)) => Err(refuse(
            format!("{SUBJECT} with {field}"),
            "an excitation job computes the excited states and the ground-state energy they \
             are measured from, and nothing else in this build: no excited-state density, \
             natural transition orbital or difference-density export exists, and an analysis \
             here would describe the ground state under an excited-state job. Request it on \
             an energy job at the same level",
        )),
    }
}

fn spelled<T: Copy>(member: &str, given: &str, table: &[(&'static str, T)]) -> Result<T> {
    table
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(given))
        .map(|(_, value)| *value)
        .ok_or_else(|| {
            invalid(
                &format!("task.excitations.{member}"),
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

/// The broadening a `spectrum` block asks for, checked as the method checks
/// it so that a malformed one is refused before the SCF.
fn broadening(block: &SpectrumSpec, spins: Spins) -> Result<Broadening> {
    if !spins.singlets() {
        return Err(invalid(
            "task.excitations.spectrum",
            "a spectrum is drawn from oscillator strengths, and every triplet's is zero by \
             spin symmetry: with spin = \"triplet\" it would be empty. Ask for \"singlet\" or \
             \"both\", or drop the spectrum"
                .into(),
        ));
    }
    let shape = spelled("spectrum.shape", &block.shape, &SHAPES)?;
    if !(block.fwhm_ev.is_finite() && block.fwhm_ev > 0.0) {
        return Err(invalid(
            "task.excitations.spectrum.fwhm_ev",
            format!(
                "expected a positive finite full width at half maximum in eV; got {:e}",
                block.fwhm_ev
            ),
        ));
    }
    if !(block.start_ev.is_finite() && block.end_ev.is_finite() && block.end_ev > block.start_ev) {
        return Err(invalid(
            "task.excitations.spectrum.end_ev",
            format!(
                "expected a finite energy range with end_ev above start_ev; got {:e} to {:e} eV",
                block.start_ev, block.end_ev
            ),
        ));
    }
    let points = usize::try_from(block.points)
        .ok()
        .filter(|points| (2..=spectrum::MAX_POINTS).contains(points))
        .ok_or_else(|| {
            invalid(
                "task.excitations.spectrum.points",
                format!(
                    "expected between 2 and {} sample points; got {}",
                    spectrum::MAX_POINTS,
                    block.points
                ),
            )
        })?;
    Ok(Broadening {
        shape,
        fwhm_ev: block.fwhm_ev,
        start_ev: block.start_ev,
        end_ev: block.end_ev,
        points,
    })
}

/// Resolve `task.excitations` for `family`: every member against the
/// methods' own defaults, and a refusal for one the family does not read.
///
/// # Errors
/// Returns [`QError::InvalidInput`] naming the member: an unknown spelling, a
/// value out of range, or `approximation` on an EOM-CCSD job.
pub(crate) fn controls(family: Family, spec: &JobSpec) -> Result<Controls> {
    // The two methods' own defaults; they agree, and neither is restated.
    let (roots, tolerance, max_iterations) = match family {
        Family::Response => {
            let defaults = tddft::Settings::default();
            (defaults.roots, defaults.tolerance, defaults.max_iterations)
        }
        Family::Eom => {
            let defaults = EomSettings::default();
            (
                defaults.singlets,
                defaults.residual_tolerance,
                defaults.max_iterations,
            )
        }
    };
    let mut resolved = Controls {
        family,
        roots,
        spins: Spins::Singlet,
        approximation: Approximation::Tda,
        tolerance,
        max_iterations,
        spectrum: None,
        route: match family {
            Family::Response => Route::Dense,
            Family::Eom => crate::coupled_cluster::route(spec),
        },
        kernel: solvated(spec).then_some(tddft::solvent::Kernel::Nonequilibrium),
    };
    let Some(block) = spec.task.excitations.as_ref() else {
        return Ok(resolved);
    };
    if let Some(name) = block.solvent_kernel.as_deref() {
        if resolved.kernel.is_none() {
            return Err(invalid(
                "task.excitations.solvent_kernel",
                format!(
                    "the solvent kernel ({name:?}) is read by an excitation job in a C-PCM or \
                     COSMO continuum only; set method.solvent, or drop it"
                ),
            ));
        }
        resolved.kernel = Some(spelled("solvent_kernel", name, &KERNELS)?);
    }
    if let Some(value) = block.roots {
        resolved.roots = usize::try_from(value)
            .ok()
            .filter(|&roots| roots >= 1)
            .ok_or_else(|| {
                invalid(
                    "task.excitations.roots",
                    format!("at least one state per spin is needed; got {value}"),
                )
            })?;
    }
    if let Some(name) = block.spin.as_deref() {
        resolved.spins = spelled("spin", name, &SPINS)?;
    }
    if let Some(name) = block.approximation.as_deref() {
        if family == Family::Eom {
            return Err(invalid(
                "task.excitations.approximation",
                format!(
                    "`approximation` chooses between the Tamm-Dancoff and the full response \
                     problem of a Hartree-Fock or Kohn-Sham reference; EOM-CCSD has no such \
                     choice and does not read it, and a setting accepted and discarded is not \
                     offered. Drop it (got {name:?})"
                ),
            ));
        }
        resolved.approximation = spelled("approximation", name, &APPROXIMATIONS)?;
    }
    if let Some(value) = block.tolerance {
        if !(value.is_finite() && value > 0.0) {
            return Err(invalid(
                "task.excitations.tolerance",
                format!("expected a positive finite residual norm in Hartree; got {value:e}"),
            ));
        }
        resolved.tolerance = value;
    }
    if let Some(value) = block.max_iterations {
        if value == 0 {
            return Err(invalid(
                "task.excitations.max_iterations",
                "at least one iteration is needed; got 0".into(),
            ));
        }
        resolved.max_iterations = value;
    }
    if let Some(block) = block.spectrum.as_ref() {
        resolved.spectrum = Some(broadening(block, resolved.spins)?);
    }
    Ok(resolved)
}

/// The block the canonical document carries: every member the family reads,
/// resolved, and no other — so a default spelled out and a default left out
/// are one job, and the run id records what ran.
pub(crate) fn canonical_block(resolved: &Controls) -> ExcitationsSpec {
    ExcitationsSpec {
        roots: u32::try_from(resolved.roots).ok(),
        spin: Some(resolved.spins.name().to_owned()),
        approximation: (resolved.family == Family::Response)
            .then(|| resolved.approximation.name().to_owned()),
        tolerance: Some(resolved.tolerance),
        max_iterations: Some(resolved.max_iterations),
        spectrum: resolved.spectrum.map(|broadening| SpectrumSpec {
            shape: shape_name(broadening.shape).to_owned(),
            fwhm_ev: broadening.fwhm_ev,
            start_ev: broadening.start_ev,
            end_ev: broadening.end_ev,
            points: u32::try_from(broadening.points).unwrap_or(u32::MAX),
        }),
        solvent_kernel: resolved.kernel.map(|kernel| kernel.name().to_owned()),
    }
}

/// Resolve an excitation job's controls and write them back into the
/// canonical document. Nothing for any other job.
///
/// # Errors
/// As [`controls`].
pub(crate) fn canonicalize(canonical: &mut JobSpec) -> Result<Option<Controls>> {
    if !requested(canonical) {
        return Ok(None);
    }
    let resolved = controls(family(canonical)?, canonical)?;
    canonical.task.excitations = Some(canonical_block(&resolved));
    Ok(Some(resolved))
}

/// Whether an excitation job's response is evaluated by linear response
/// rather than through a coupled-cluster ground state; for the Fock-build
/// default, which the two do not share.
pub(crate) fn is_response(spec: &JobSpec) -> bool {
    requested(spec) && matches!(family(spec), Ok(Family::Response))
}

/// The linear-response dimension of a closed shell with `occupied` doubly
/// occupied orbitals in `functions` functions.
fn response_dimension(functions: usize, occupied: usize) -> usize {
    occupied.saturating_mul(functions.saturating_sub(occupied))
}

/// The refusals that follow from the function count alone, so that a job is
/// turned away before its SCF rather than after and a plan gives the same
/// answer the run does.
///
/// The count is of basis functions, which no overlap rank exceeds; see
/// [`crate::coupled_cluster::admit_size`] for what that means for a basis
/// with near-linear dependence.
///
/// EOM-CCSD on a factorised route is held to its own
/// [`eom::factorized::workspace_bytes`] against
/// [`cc_factorized::MAX_WORKSPACE_BYTES`] instead, at one vector: the count
/// no factorisation has fewer than, as for the CCSD ground state's Cholesky
/// route. The method admits the vectors the factors have when it runs.
///
/// # Errors
/// Returns [`QError::Unsupported`] above [`eom::MAX_CORRELATED_ORBITALS`] on
/// the dense route and above the factorised ceiling on the others, and
/// [`QError::InvalidInput`] for more roots than there are occupied–virtual
/// pairs, a molecule with no virtual orbital, and a subspace the
/// linear-response solver cannot hold.
pub(crate) fn admit_size(
    resolved: &Controls,
    functions: usize,
    occupied: usize,
    frozen_core: usize,
) -> Result<()> {
    match resolved.family {
        Family::Eom if resolved.route != Route::Dense => {
            let shape = dimensions(functions, occupied, frozen_core, 1);
            let bytes = factorised_bytes(resolved, shape)?;
            if bytes > cc_factorized::MAX_WORKSPACE_BYTES {
                return Err(refuse(
                    format!(
                        "{SUBJECT} by factorised EOM-CCSD over {} correlated occupied and {} \
                         virtual orbitals and at least one vector: its workspace is {bytes} \
                         bytes",
                        shape.active_occupied, shape.virtuals
                    ),
                    &format!(
                        "the factorised form stores no v^4 or nbf^4 array but does store the \
                         integral blocks with three virtual indices and the Davidson subspace, \
                         and is admitted for at most {} bytes. Use a smaller basis, a frozen \
                         core or fewer roots",
                        cc_factorized::MAX_WORKSPACE_BYTES
                    ),
                ));
            }
            Ok(())
        }
        Family::Eom => {
            let correlated = functions.saturating_sub(frozen_core);
            if correlated > eom::MAX_CORRELATED_ORBITALS {
                return Err(refuse(
                    format!(
                        "{SUBJECT} by EOM-CCSD over {correlated} correlated orbitals \
                         ({functions} basis functions less {frozen_core} frozen core)"
                    ),
                    &format!(
                        "the excited-state equations are dense over spin orbitals and accept \
                         at most {} correlated orbitals — half the ground-state ceiling of {}. \
                         Singlet excitation energies also run from three-index factors, which \
                         form no such array and are bounded by their own storage instead: set \
                         engine.fock to \"df\", or engine.cholesky_threshold, with \
                         task.excitations.spin = \"singlet\" and no spectrum. Otherwise use a \
                         smaller basis or a frozen core",
                        eom::MAX_CORRELATED_ORBITALS,
                        cc::MAX_ACTIVE_ORBITALS
                    ),
                ));
            }
            Ok(())
        }
        Family::Response => {
            let dimension = response_dimension(functions, occupied);
            if dimension == 0 {
                return Err(invalid(
                    "task.excitations",
                    format!(
                        "{occupied} occupied of {functions} orbitals leaves no \
                         occupied-virtual pair to excite"
                    ),
                ));
            }
            if resolved.roots > dimension {
                return Err(invalid(
                    "task.excitations.roots",
                    format!(
                        "{} states per spin requested, but the excitation space holds \
                         {dimension} occupied-virtual pairs ({occupied} occupied, {} virtual)",
                        resolved.roots,
                        functions - occupied
                    ),
                ));
            }
            resolved
                .response_settings(tddft::Spin::Singlet)
                .capacity(dimension)
                .map(|_| ())
        }
    }
}

/// The sizes a factorised EOM-CCSD workspace is counted from, taking every
/// basis function as a molecular orbital.
fn dimensions(functions: usize, occupied: usize, frozen_core: usize, vectors: usize) -> Dimensions {
    Dimensions {
        basis_functions: functions,
        orbitals: functions,
        active_occupied: occupied.saturating_sub(frozen_core),
        virtuals: functions.saturating_sub(occupied),
        vectors,
    }
}

/// [`eom::factorized::workspace_bytes`] for the settings a job runs with.
fn factorised_bytes(resolved: &Controls, shape: Dimensions) -> Result<u64> {
    eom::factorized::workspace_bytes(
        shape,
        &resolved.eom_settings(),
        rayon::current_num_threads(),
    )
}

/// Bytes the excited-state stage is admitted for beyond what the ground
/// state is already priced at.
///
/// Linear response: [`tddft::workspace_bytes`] for one solve — the spins run
/// one after the other — at the subspace the method will choose, taking
/// every basis function as an orbital. The functional kernel's own scratch
/// is admitted by the method when it runs and is not priced here.
///
/// EOM-CCSD: [`eom::workspace_bytes`] less the CCSD reservation
/// `ground_state_bytes` the plan already carries, since the ground-state
/// iteration has returned its storage before the excited states are built;
/// zero when the ground state's is the larger. On a factorised route,
/// [`eom::factorized::workspace_bytes`] at the `vectors` the plan prices the
/// ground state at, plus the factors themselves (`8·N·nbf²`), which are held
/// throughout and which `ground_state_bytes` already includes.
///
/// # Errors
/// The refusals of [`admit_size`], and [`QError::InvalidInput`] if a count
/// overflows or a factorised route has no vector count.
pub(crate) fn workspace_bytes(
    resolved: &Controls,
    functions: usize,
    occupied: usize,
    frozen_core: usize,
    ground_state_bytes: u64,
    vectors: Option<usize>,
) -> Result<u64> {
    admit_size(resolved, functions, occupied, frozen_core)?;
    match resolved.family {
        Family::Eom if resolved.route != Route::Dense => {
            let overflow = || {
                invalid(
                    "plan.memory",
                    "factorised excitation workspace byte count overflow".into(),
                )
            };
            let vectors = vectors.ok_or_else(|| QError::Internal {
                location: "excitations::workspace_bytes".into(),
                message: "a factorised EOM-CCSD job was planned with no vector count".into(),
            })?;
            let stage = factorised_bytes(
                resolved,
                dimensions(functions, occupied, frozen_core, vectors),
            )?;
            let held = u64::try_from((vectors as u128) * (functions as u128).pow(2) * 8)
                .map_err(|_| overflow())?;
            Ok(stage
                .checked_add(held)
                .ok_or_else(overflow)?
                .saturating_sub(ground_state_bytes))
        }
        Family::Eom => {
            let active = occupied.saturating_sub(frozen_core);
            let virtuals = functions.saturating_sub(occupied);
            Ok(
                eom::workspace_bytes(active, virtuals, &resolved.eom_settings())?
                    .saturating_sub(ground_state_bytes),
            )
        }
        Family::Response => {
            let dimension = response_dimension(functions, occupied);
            let settings = resolved.response_settings(tddft::Spin::Singlet);
            let capacity = settings.capacity(dimension)?;
            let followed = settings
                .roots
                .saturating_add(settings.guard_roots)
                .min(dimension);
            tddft::workspace_bytes(dimension, functions, capacity, followed).ok_or_else(|| {
                invalid(
                    "plan.memory",
                    "excitation workspace byte count overflow".into(),
                )
            })
        }
    }
}

/// Why a plan carries no time for an excitation job: the scaling, with this
/// job's counts in it, and the statement that no constant was measured.
pub(crate) fn cost_unknown(
    resolved: &Controls,
    functions: usize,
    occupied: usize,
    frozen_core: usize,
) -> String {
    let v = functions.saturating_sub(occupied);
    match resolved.family {
        Family::Eom if resolved.route != Route::Dense => {
            let o = occupied.saturating_sub(frozen_core);
            format!(
                "no timing model covers excited states: factorised EOM-CCSD follows a \
                 factorised CCSD ground state (½Nv⁴ + ½o²v⁴ per iteration, see the \
                 coupled-cluster statement) with products that are each four evaluations of \
                 those amplitude equations, here with o = {o} correlated occupied and v = {v} \
                 virtual orbitals and N vectors ({}), and an iteration count known only when \
                 the singlet roots converge; no left vectors are solved for. No \
                 seconds-per-operation constant has been measured on the reference machine, and \
                 the Hartree-Fock single-point model does not apply and is not quoted",
                route_request(resolved.route)
            )
        }
        Family::Eom => {
            let o = occupied.saturating_sub(frozen_core);
            format!(
                "no timing model covers excited states: EOM-CCSD follows a CCSD ground state \
                 (o²v⁴ per iteration) with products of the similarity-transformed Hamiltonian \
                 that cost (2o)²(2v)⁴ each over spin orbitals, here with o = {o} correlated \
                 occupied and v = {v} virtual orbitals, an iteration count known only when the \
                 roots converge, and a second solve from the left and the Λ equations for the \
                 singlets' oscillator strengths. No seconds-per-operation constant has been \
                 measured on the reference machine, and the Hartree-Fock single-point model \
                 does not apply and is not quoted"
            )
        }
        Family::Response => format!(
            "no timing model covers excited states: each Davidson iteration of a \
             linear-response solve costs one Fock-like build per trial vector over {} \
             occupied-virtual pairs (o = {occupied}, v = {v}), {} root{} per spin, with an \
             iteration count known only when the roots converge, and no seconds-per-build \
             constant has been measured on the reference machine. The single-point model \
             prices the ground-state SCF alone and is not quoted for the job",
            response_dimension(functions, occupied),
            resolved.roots,
            if resolved.roots == 1 { "" } else { "s" }
        ),
    }
}

/// What the capabilities document says of `task.excitations`.
fn controls_capabilities() -> serde_json::Value {
    let response = tddft::Settings::default();
    let eom_defaults = EomSettings::default();
    serde_json::json!({
        "block": "task.excitations",
        "roots": {"per": "spin", "default": response.roots, "eom_default": eom_defaults.singlets},
        "spin": SPINS.map(|(name, _)| name),
        "spin_default": Spins::Singlet.name(),
        "approximation": APPROXIMATIONS.map(|(name, _)| name),
        "approximation_default": Approximation::Tda.name(),
        "approximation_on_eom_ccsd": "refused by field",
        "tolerance_hartree": {"default": response.tolerance, "eom_default": eom_defaults.residual_tolerance, "meaning": "residual norm of a converged state"},
        "max_iterations": {"default": response.max_iterations, "eom_default": eom_defaults.max_iterations},
        "spectrum": {
            "members": ["shape", "fwhm_ev", "start_ev", "end_ev", "points"],
            "every_member_required": true,
            "shape": SHAPES.map(|(name, _)| name),
            "max_points": spectrum::MAX_POINTS,
            "singlets_only": true
        },
        "not_settable": {
            "guard_roots": response.guard_roots,
            "eom_energy_tolerance_hartree": eom_defaults.energy_tolerance
        },
        "identity": "every member the level reads is resolved and written back, so it is in the run id"
    })
}

/// What the capabilities document says a caller can request of excited
/// states, assembled from the constants this module and the methods
/// themselves enforce.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "task.prop = excitations; the level of theory is method",
        "levels": [
            {"method": "HF or RHF", "approximation": "tda", "states": METHODS[0]},
            {"method": "HF or RHF", "approximation": "full", "states": METHODS[2]},
            {"method": "HF or RHF with method.functional or method.xc", "approximation": "tda", "states": METHODS[1]},
            {"method": "HF or RHF with method.functional or method.xc", "approximation": "full", "states": METHODS[3]},
            {"method": "CCSD, or EOM-CCSD as another spelling of it", "approximation": null, "states": METHODS[4]}
        ],
        "eom_factorised": eom_factorised_capabilities(),
        "method_alias": {
            "name": EOM_ALIAS,
            "canonical": crate::coupled_cluster::METHODS[0],
            "accepted_on": "task.prop = excitations only; refused on every other property"
        },
        "reference": "closed shell (mol.mult = 1); all-electron, non-relativistic, point nuclei, isolated molecule",
        "functionals": "every functional the Kohn-Sham route offers: LDA, GGA and global hybrids, named or composed; no meta-GGA or range-separated functional exists in this build",
        "integrals": {
            "linear_response": ["dense", "direct"],
            "linear_response_default": format!("dense up to {} basis functions, direct above", crate::settings::FITTED_ABOVE),
            "eom_ccsd": ["dense", "df", "cholesky"],
            "eom_ccsd_factorised": "engine.fock = \"df\" or engine.cholesky_threshold: the CCSD ground state's factorised routes, singlet energies only; see eom_factorised",
            "density_fitted": "refused for linear response: the fitting error of the response is not estimated per state"
        },
        "controls": controls_capabilities(),
        "solvent": "C-PCM or COSMO (method.solvent) on a linear-response job: nonequilibrium excitations, method.optical_dielectric (or a named solvent's n^2) required, task.excitations.solvent_kernel = nonequilibrium (default), equilibrium or none; see environment.excitations",
        "frozen_core": "EOM-CCSD: method.frozen_core, through its CCSD ground state, on every route; linear response: refused",
        "limits": {
            "eom_max_correlated_orbitals": eom::MAX_CORRELATED_ORBITALS,
            "eom_factorised_max_workspace_bytes": cc_factorized::MAX_WORKSPACE_BYTES,
            "response_subspace_ceiling": tddft::SUBSPACE_CEILING,
            "size_rule": "refused from the basis-function count before the SCF"
        },
        "result": {
            "block": "excitations",
            "energy.total": "the ground state's energy at the job's level; every energy in the block is an excitation energy from it",
            "per_state": ["spin", "energy (Eh)", "energy_ev", "wavelength_nm", "spin_forbidden", "oscillator_strength", "transition_dipole or transition_moments", "x_norm and y_norm, or r0 and singles_weight", "residual", "contributions"],
            "gauge": "length; no velocity-gauge moment (the integral engine has no momentum integrals)",
            "sum_rule": "linear response, singlets",
            "spin_forbidden_states": "carry no oscillator strength and no transition moment",
            "eom_ground_state_block": "coupled_cluster"
        },
        "method_error": {
            "linear_response": tddft::METHOD_ERROR,
            "eom_ccsd": eom_method_error(),
            "calibrated": false
        },
        "warnings": {
            TDA_ROOT_WARNING: "the lowest Tamm-Dancoff root is not positive: the reference is unstable",
            NOT_AUFBAU_WARNING: "an occupied orbital lies at or above a virtual one",
            DOUBLE_EXCITATION_WARNING: format!("an EOM-CCSD state with a singles weight under {}", eom::SINGLES_WEIGHT_THRESHOLD),
            METHOD_WARNING: "any other condition a method reports"
        },
        "failures": {
            "SCF_UNSTABLE": "a full-response (TDHF, TDDFT) job on a reference whose response problem has no real root; the unstable Hessian is named",
            "NUMERIC": "roots that do not converge, carrying the residual history; never unconverged states"
        },
        "plan": {
            "memory": "the methods' own reservations beside the ground state's; factorised EOM-CCSD at the vector count the ground state is priced at",
            "cost": "explicit unknown: no measured constant"
        },
        "unsupported": [
            "open shell (UHF, ROHF, mol.mult > 1), spin-flip excitations",
            "MP2, CCSD(T), PNO-CCSD, PNO-CCSD(T), CASSCF, NEVPT2, CASPT2, SCI",
            "range-separated and meta-GGA functionals (no such kernel, and no such \
             functional, exists in this build)",
            "method.functional or method.xc with CCSD",
            "method.frozen_core on a linear-response job", "method.fno_threshold",
            "basis-set ladder", "method.ecp", "method.nuclei and X2C methods", "cell",
            "SMD (method.solvent = smd), and EOM-CCSD in any continuum", "embedding",
            "engine.interaction",
            "engine.fock = df, engine.auxiliary, engine.auxiliary_correlation and \
             engine.cholesky_threshold on a linear-response job",
            "engine.fock = direct with CCSD, without engine.cholesky_threshold",
            "triplets (task.excitations.spin = triplet or both) and task.excitations.spectrum \
             with CCSD on a factorised route",
            "task.target and task.budget", "task.counterpoise", "task.split_calibration",
            "task.active_space, encoding, spectral, sparsity, dynamics",
            "density analyses and orbital exports (task.charges, localize, irreps, \
             bond_orders, multipoles, cubes, molden, fcidump, resp, bader, hirshfeld_i)",
            "excited-state gradients, densities, natural transition orbitals",
            "EOM-IP, EOM-EA, triples corrections to EOM-CCSD"
        ],
        "external_runtime_required": false,
        "certified_error_bound": false
    })
}

/// What the capabilities document says of EOM-CCSD from factors.
fn eom_factorised_capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "method.method = CCSD (or EOM-CCSD) with engine.fock = \"df\" or engine.cholesky_threshold, task.excitations.spin = \"singlet\" (the default) and no spectrum",
        "ground_state": "the factorised CCSD of the coupled_cluster block's factorised routes: the same reference, factors and mean field a CCSD energy job on the route gets",
        "states": "singlet excitation energies, eigenvectors, singles weights and reference weights r0",
        "not_computed": FACTORISED_NOT_COMPUTED,
        "refused_by_name": ["triplets", "task.excitations.spectrum"],
        "ways_through": ["task.excitations.spin = \"singlet\" and no spectrum: the singlet energies on this route", "drop engine.fock and engine.cholesky_threshold: the dense route, which computes triplets and transition properties"],
        "ceiling": {
            "max_workspace_bytes": cc_factorized::MAX_WORKSPACE_BYTES,
            "rule": "eom::factorized::workspace_bytes, which depends on the occupied-virtual split, the vector count and the roots; the dense ceiling of correlated orbitals does not apply",
            "refused": "before the SCF for what no vector count could fit; by the method at the vector count the factors have otherwise"
        },
        "error": {
            "per_state": "each state's budget carries a factorisation term, labelled heuristic: for Cholesky factors the CCSD correlation-energy scale applied to the excitation energy; for a fit a per-atom figure",
            "fit_error_per_atom_hartree": eom::factorized::FIT_ERROR_PER_ATOM,
            "bound": false
        },
        "result": {
            "integrals": "excitations.integrals is \"df\" or \"cholesky\"",
            "block": "excitations.factorization: the factors, the excitation-energy term, the workspace admitted and what is not computed",
            "ground_state_block": "coupled_cluster.factorization"
        }
    })
}

/// What EOM-CCSD says about its own error, from its own constants.
fn eom_method_error() -> String {
    format!(
        "a heuristic, uncalibrated and not a bound: {} eV for a state dominated by single \
         excitations, and a floor of {} eV for a state whose singles weight is under {}, which \
         EOM-CCSD lacks the triples to describe; exact for two correlated electrons. Each \
         state's budget carries its own term",
        eom::METHOD_ERROR_EV,
        eom::DOUBLE_EXCITATION_ERROR_EV,
        eom::SINGLES_WEIGHT_THRESHOLD
    )
}

/// The code of a condition a linear-response method reported in words.
///
/// The methods return their warnings as sentences. Each sentence this module
/// knows is given its code by the phrase that identifies it; any other is
/// passed on under [`METHOD_WARNING`], so that a condition a method learns to
/// report is surfaced before this table learns its name.
fn response_warning_code(message: &str) -> &'static str {
    if message.contains("Tamm-Dancoff root") && message.contains("not positive") {
        TDA_ROOT_WARNING
    } else if message.contains("not Aufbau") {
        NOT_AUFBAU_WARNING
    } else {
        METHOD_WARNING
    }
}

/// A wavelength a JSON document can carry: absent for a state at or below
/// the reference, whose wavelength is infinite or negative.
fn wavelength(energy_ev: f64) -> Option<f64> {
    let nanometres = tddft::EV_NANOMETRES / energy_ev;
    (energy_ev > 0.0 && nanometres.is_finite()).then_some(nanometres)
}

/// The irrep of every reference orbital, for labelling the states built on
/// them: in an abelian group the spatial part of a state transforms as the
/// product of the irreps of any orbital pair that carries it.
pub(crate) struct StateSymmetry {
    /// The abelian group's name.
    group: String,
    /// Its irreps, in the character table's order.
    irreps: &'static [qemicore_mol::symmetry::Irrep],
    /// The irrep of each orbital as an index into `irreps`; `None` for an
    /// orbital the labelling could not place (`"?"`).
    orbitals: Vec<Option<usize>>,
}

impl StateSymmetry {
    /// Label the columns of `coefficients` — the orbitals the response's
    /// amplitudes are indexed by, which are not the SCF's own columns inside
    /// a degenerate set.
    fn of(
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        coefficients: &Matrix<f64>,
        grid: GridSettings,
    ) -> Result<Self> {
        let symmetry = qemicore_mol::symmetry::detect_with_ctx(ctx, mol)?;
        let labels = crate::irreps::label(ctx, mol, basis, coefficients, &symmetry, grid)?;
        let irreps = symmetry.irreps();
        let orbitals = labels
            .labels
            .iter()
            .map(|label| irreps.iter().position(|irrep| irrep.label == label))
            .collect();
        Ok(Self {
            group: symmetry.abelian.label().to_owned(),
            irreps,
            orbitals,
        })
    }

    /// The irrep two orbitals' product transforms as: characters multiply.
    fn product(&self, left: usize, right: usize) -> Option<usize> {
        self.product_of(&[left, right])
    }

    /// The irrep a product of orbitals transforms as: characters multiply.
    /// `None` when one of them carries no label.
    fn product_of(&self, orbitals: &[usize]) -> Option<usize> {
        let mut found = vec![1_i8; self.irreps.first()?.characters.len()];
        for orbital in orbitals {
            let characters = self.irreps[self.orbitals.get(*orbital).copied()??].characters;
            for (held, character) in found.iter_mut().zip(characters) {
                *held *= character;
            }
        }
        self.irreps
            .iter()
            .position(|irrep| irrep.characters == found.as_slice())
    }

    /// The label of an EOM-CCSD state from the amplitudes that carry it:
    /// the common irrep of its singles `i → a` (the product of the two
    /// orbitals') and of its doubles `ij → ab` (of the four), over every
    /// listed amplitude above [`EOM_LABEL_AMPLITUDE`]. `"?"` when an orbital
    /// has no label, when the amplitudes disagree — the canonical orbitals
    /// of a degenerate set are not symmetry-adapted — or when none is large
    /// enough to read.
    fn label_eom(&self, state: &eom::ExcitedState) -> String {
        let singles = state
            .largest_singles
            .iter()
            .filter(|single| single.amplitude.abs() > EOM_LABEL_AMPLITUDE)
            .map(|single| self.product_of(&[single.occupied, single.virtual_orbital]));
        let doubles = state
            .largest_doubles
            .iter()
            .filter(|double| double.amplitude.abs() > EOM_LABEL_AMPLITUDE)
            .map(|double| {
                self.product_of(&[
                    double.occupied[0],
                    double.occupied[1],
                    double.virtual_orbitals[0],
                    double.virtual_orbitals[1],
                ])
            });
        let mut found = None;
        for irrep in singles.chain(doubles) {
            let Some(irrep) = irrep else {
                return "?".to_owned();
            };
            match found {
                None => found = Some(irrep),
                Some(first) if first == irrep => {}
                Some(_) => return "?".to_owned(),
            }
        }
        found.map_or_else(
            || "?".to_owned(),
            |irrep| self.irreps[irrep].label.to_owned(),
        )
    }

    /// The label of a state from the orbital pairs that carry it: their
    /// common product irrep, or `"?"` when a pair has an unlabelled orbital
    /// or the pairs disagree.
    fn label(&self, pairs: &[tddft::Contribution]) -> String {
        let mut found = None;
        for pair in pairs {
            let Some(irrep) = self.product(pair.occupied, pair.virtual_orbital) else {
                return "?".to_owned();
            };
            match found {
                None => found = Some(irrep),
                Some(first) if first == irrep => {}
                Some(_) => return "?".to_owned(),
            }
        }
        found.map_or_else(
            || "?".to_owned(),
            |irrep| self.irreps[irrep].label.to_owned(),
        )
    }
}

/// The amplitude, of a right eigenvector normalised to one, above which an
/// EOM-CCSD singles or doubles amplitude is read for the state's symmetry
/// ([`StateSymmetry::label_eom`]): well above what a converged eigenvector
/// leaves in the blocks symmetry forbids, well below any amplitude that
/// carries the state.
const EOM_LABEL_AMPLITUDE: f64 = 1e-3;

fn response_state(
    state: &tddft::State,
    spin: tddft::Spin,
    symmetry: Option<&StateSymmetry>,
) -> ExcitedStateInfo {
    let allowed = !state.spin_forbidden;
    ExcitedStateInfo {
        spin: spin.name().to_owned(),
        energy: state.energy,
        energy_ev: state.energy_ev(),
        wavelength_nm: wavelength(state.energy_ev()),
        spin_forbidden: state.spin_forbidden,
        symmetry: symmetry.map(|labels| labels.label(&state.contributions)),
        oscillator_strength: allowed.then_some(state.oscillator_strength),
        transition_dipole: allowed.then_some(state.transition_dipole),
        transition_moments: None,
        x_norm: Some(state.x_norm),
        y_norm: Some(state.y_norm),
        r0: None,
        singles_weight: None,
        residual: state.residual,
        contributions: state
            .contributions
            .iter()
            .map(|pair| ExcitationContribution {
                occupied: pair.occupied,
                virtual_orbital: pair.virtual_orbital,
                amplitude: pair.excitation,
                deexcitation: state.y.is_some().then_some(pair.deexcitation),
                weight: Some(pair.weight),
            })
            .collect(),
        doubles: Vec::new(),
        budget: None,
        solvent: None,
    }
}

fn spectrum_info(drawn: spectrum::Spectrum) -> SpectrumInfo {
    SpectrumInfo {
        shape: shape_name(drawn.broadening.shape).to_owned(),
        fwhm_ev: drawn.broadening.fwhm_ev,
        energies_ev: drawn.energies_ev,
        intensity_per_ev: drawn.intensity_per_ev,
    }
}

/// The name of the two-electron representation an SCF ran in.
fn integrals_name(settings: ScfSettings) -> &'static str {
    match settings.fock {
        qemicore_scf::driver::FockBuild::Dense => "dense",
        qemicore_scf::driver::FockBuild::Direct => "direct",
        qemicore_scf::driver::FockBuild::DensityFitted { .. } => "df",
    }
}

/// The states ascending in energy across spins. The sort is stable, so a
/// singlet precedes a triplet of the same energy.
fn ascending(states: &mut [ExcitedStateInfo]) {
    states.sort_by(|p, q| p.energy.total_cmp(&q.energy));
}

/// CIS, TDHF, TDA or TDDFT on a converged closed-shell reference.
///
/// `settings` and `xc` are the ones the SCF ran with; the method rebuilds
/// the Fock matrix of the determinant from them and refuses a reference the
/// orbitals are not stationary for. Each spin asked for is its own solve.
/// A condition a solve reports is pushed onto `warnings` under its code.
///
/// # Errors
/// Everything the methods return, unchanged: [`QError::ScfUnstable`] for a
/// full-response job on an unstable reference, [`QError::Numeric`] carrying
/// the residual history for roots that do not converge, and the refusals of
/// a malformed request, a workspace the budget cannot hold and cancellation.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the converged reference's pieces; one solve per spin and its block"
)]
pub(crate) fn response(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    scf: &RhfResult,
    xc: Option<&XcContribution>,
    resolved: &Controls,
    solvent: Option<Solvent<'_>>,
    irreps: Option<GridSettings>,
    warnings: &mut Vec<Warning>,
) -> Result<ExcitationsInfo> {
    let stage = ctx.stage(PROPERTY);
    let scoped = stage.ctx();
    if let Some(solvent) = solvent {
        return solvated_response(
            scoped, mol, basis, engine, settings, scf, xc, resolved, solvent, irreps, warnings,
        );
    }
    let molecular = tddft::Molecular::new(scoped, mol, basis, engine, settings, scf, xc)?;
    let interaction = molecular.interaction(scoped)?;
    let reference = molecular.reference(scoped, scf, &interaction)?;
    let symmetry = irreps
        .map(|grid| StateSymmetry::of(scoped, mol, basis, reference.coefficients(), grid))
        .transpose()?;

    let mut method = None;
    let mut solves = Vec::new();
    let mut states = Vec::new();
    let mut sum_rule = None;
    let mut budget = Budget::new();
    let mut method_error = tddft::METHOD_ERROR;
    let mut drawn = None;
    for spin in resolved.response_spins() {
        let request = resolved.response_settings(spin);
        let solved = match (resolved.approximation, reference.is_hartree_fock()) {
            (Approximation::Tda, true) => tda::cis(scoped, &reference, request),
            (Approximation::Tda, false) => tda::run(scoped, &reference, request),
            (Approximation::Full, true) => casida::tdhf(scoped, &reference, request),
            (Approximation::Full, false) => casida::run(scoped, &reference, request),
        }?;
        for message in &solved.warnings {
            warnings.push(Warning {
                code: response_warning_code(message).into(),
                severity: Severity::Warning,
                stage: PROPERTY.into(),
                message: format!(
                    "{} ({} states): {message}",
                    solved.method.name(),
                    spin.name()
                ),
            });
        }
        if spin == tddft::Spin::Singlet
            && let Some(broadening) = resolved.spectrum
        {
            drawn = Some(spectrum_info(spectrum::broaden(
                &solved.states,
                broadening,
            )?));
        }
        method = Some(solved.method);
        method_error = solved.method_error;
        solves.push(ExcitationSolve {
            spin: spin.name().to_owned(),
            algorithm: solved.algorithm.to_owned(),
            iterations: u32::try_from(solved.history.len()).unwrap_or(u32::MAX),
            products: solved.products,
            restarts: Some(solved.restarts),
            exhaustive: Some(solved.exhaustive),
        });
        if let Some(sum) = solved.sum_rule {
            sum_rule = Some(SumRuleInfo {
                total: sum.total,
                recovered: sum.recovered,
                electrons: sum.electrons,
            });
        }
        for term in solved.budget.terms {
            budget.push(term);
        }
        budget.omitted.extend(solved.budget.omitted);
        states.extend(
            solved
                .states
                .iter()
                .map(|state| response_state(state, spin, symmetry.as_ref())),
        );
    }
    ascending(&mut states);
    let method = method.ok_or_else(|| QError::Internal {
        location: "excitations::response".into(),
        message: "an excitation job was dispatched with no spin to solve for".into(),
    })?;
    Ok(ExcitationsInfo {
        method: method.name().to_owned(),
        ground_state: if reference.is_hartree_fock() {
            "the Hartree-Fock energy of the closed-shell reference".to_owned()
        } else {
            "the Kohn-Sham energy of the closed-shell reference".to_owned()
        },
        spin: resolved.spins.name().to_owned(),
        roots: resolved.roots,
        approximation: Some(resolved.approximation.name().to_owned()),
        integrals: integrals_name(settings).to_owned(),
        symmetry_group: symmetry.map(|labels| labels.group),
        occupied: reference.occupied(),
        virtuals: reference.virtuals(),
        frozen_core: None,
        gauge: "length".to_owned(),
        tolerance: resolved.tolerance,
        solves,
        states,
        sum_rule,
        eom: None,
        method_error: method_error.to_owned(),
        budget: Some(budget),
        spectrum: drawn,
        factorization: None,
        solvent: None,
    })
}

/// The continuum an excitation job's ground state was converged in: the
/// resolved C-PCM or COSMO model and the ground-state reaction field the SCF
/// ran with.
#[derive(Clone, Copy)]
pub(crate) struct Solvent<'a> {
    /// The resolved continuum, with its optical dielectric constant.
    pub(crate) continuum: &'a crate::environment::Continuum,
    /// The ground-state reaction field the SCF was converged with.
    pub(crate) ground: &'a dyn qemicore_scf::fock::FockContribution,
}

/// The states of a C-PCM or COSMO excitation job: the solvated reference
/// ([`tddft::Molecular::with_environment`] on the ground-state field), the
/// nonequilibrium continuum ([`qemicore_solv::nonequilibrium::run`] at the
/// static and optical dielectric constants), and
/// [`tddft::solvent::run`] once per spin asked for. Each state is the
/// zeroth-order one with its solvent terms and its own budget.
///
/// # Errors
/// As [`response`], [`qemicore_solv::nonequilibrium::run`] and
/// [`tddft::solvent::run`].
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "response's inputs plus the continuum; one solve per spin and its block"
)]
fn solvated_response(
    scoped: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    scf: &RhfResult,
    xc: Option<&XcContribution>,
    resolved: &Controls,
    solvent: Solvent<'_>,
    irreps: Option<GridSettings>,
    warnings: &mut Vec<Warning>,
) -> Result<ExcitationsInfo> {
    use qemicore_common::schema::result::{ExcitationSolventInfo, ExcitedStateSolvent};
    use qemicore_solv::nonequilibrium;
    let continuum = solvent.continuum;
    let (optical_epsilon, optical_source) = continuum.optical.ok_or_else(|| QError::Internal {
        location: "excitations::solvated_response".into(),
        message: "a solvated excitation job reached the response without its optical \
                  dielectric constant; the environment door resolves it"
            .into(),
    })?;
    let kernel = resolved.kernel.unwrap_or_default();
    let molecular = tddft::Molecular::new(scoped, mol, basis, engine, settings, scf, xc)?
        .with_environment(scoped, solvent.ground)?;
    let interaction = molecular.interaction(scoped)?;
    let reference = molecular.reference(scoped, scf, &interaction)?;
    let symmetry = irreps
        .map(|grid| StateSymmetry::of(scoped, mol, basis, reference.coefficients(), grid))
        .transpose()?;
    let neq = nonequilibrium::run(
        scoped,
        mol,
        basis,
        engine,
        nonequilibrium::Settings {
            static_epsilon: continuum.settings.epsilon,
            optical_epsilon,
            screening: continuum.settings.screening,
            cavity: continuum.settings.cavity,
        },
    )?;
    let (optical, statics) = (neq.optical(), neq.statics());
    let problem = match resolved.approximation {
        Approximation::Tda => tddft::solvent::Problem::TammDancoff,
        Approximation::Full => tddft::solvent::Problem::Full,
    };
    let mut method = None;
    let mut solves = Vec::new();
    let mut states = Vec::new();
    let mut budget = Budget::new();
    let mut drawn = None;
    let mut responses = Vec::new();
    let mut method_error = tddft::solvent::METHOD_ERROR;
    for spin in resolved.response_spins() {
        let request = resolved.response_settings(spin);
        let solved = tddft::solvent::run(
            scoped,
            &reference,
            tddft::solvent::Continuum {
                optical: &optical,
                statics: &statics,
            },
            tddft::solvent::Settings {
                excitations: request,
                problem,
                kernel,
            },
        )?;
        let zeroth = &solved.zeroth_order;
        for message in zeroth.warnings.iter().chain(&solved.warnings) {
            warnings.push(Warning {
                code: response_warning_code(message).into(),
                severity: Severity::Warning,
                stage: PROPERTY.into(),
                message: format!(
                    "{} in {} ({} states): {message}",
                    zeroth.method.name(),
                    display_screening(continuum.settings.screening),
                    spin.name()
                ),
            });
        }
        if spin == tddft::Spin::Singlet
            && let Some(broadening) = resolved.spectrum
        {
            drawn = Some(spectrum_info(spectrum::broaden(
                &zeroth.states,
                broadening,
            )?));
        }
        method = Some(zeroth.method);
        method_error = solved.method_error;
        responses = solved.responses.iter().map(|r| (*r).to_owned()).collect();
        for solve in std::iter::once(zeroth).chain(solved.linear_response.as_ref()) {
            solves.push(ExcitationSolve {
                spin: spin.name().to_owned(),
                algorithm: solve.algorithm.to_owned(),
                iterations: u32::try_from(solve.history.len()).unwrap_or(u32::MAX),
                products: solve.products,
                restarts: Some(solve.restarts),
                exhaustive: Some(solve.exhaustive),
            });
        }
        for term in &zeroth.budget.terms {
            budget.push(term.clone());
        }
        budget.omitted.extend(zeroth.budget.omitted.iter().cloned());
        for (state, terms) in zeroth.states.iter().zip(&solved.states) {
            let mut info = response_state(state, spin, symmetry.as_ref());
            info.budget = Some(terms.budget.clone());
            info.solvent = Some(ExcitedStateSolvent {
                optical: terms.optical,
                statics: terms.statics,
                absorption: terms.absorption,
                equilibrium: terms.equilibrium,
                emission: terms.emission,
                reorganisation: terms.reorganisation,
                moved_electrons: terms.moved_electrons,
                linear_response: terms.linear_response.map(|m| m.energy),
                linear_response_overlap: terms.linear_response.map(|m| m.overlap),
            });
            states.push(info);
        }
    }
    ascending(&mut states);
    let method = method.ok_or_else(|| QError::Internal {
        location: "excitations::solvated_response".into(),
        message: "an excitation job was dispatched with no spin to solve for".into(),
    })?;
    Ok(ExcitationsInfo {
        method: method.name().to_owned(),
        ground_state: format!(
            "the {} energy of the closed-shell reference in the {} continuum",
            if reference.is_hartree_fock() {
                "Hartree-Fock"
            } else {
                "Kohn-Sham"
            },
            display_screening(continuum.settings.screening)
        ),
        spin: resolved.spins.name().to_owned(),
        roots: resolved.roots,
        approximation: Some(resolved.approximation.name().to_owned()),
        integrals: integrals_name(settings).to_owned(),
        symmetry_group: symmetry.map(|labels| labels.group),
        occupied: reference.occupied(),
        virtuals: reference.virtuals(),
        frozen_core: None,
        gauge: "length".to_owned(),
        tolerance: resolved.tolerance,
        solves,
        states,
        sum_rule: None,
        eom: None,
        method_error: method_error.to_owned(),
        budget: Some(budget),
        spectrum: drawn,
        factorization: None,
        solvent: Some(ExcitationSolventInfo {
            model: continuum.settings.screening.name().to_owned(),
            static_dielectric: continuum.settings.epsilon,
            optical_dielectric: optical_epsilon,
            optical_source: optical_source.to_owned(),
            kernel: kernel.name().to_owned(),
            density: "unrelaxed".to_owned(),
            responses,
            method_error: method_error.to_owned(),
        }),
    })
}

/// The model's name as the literature writes it.
fn display_screening(screening: qemicore_solv::cpcm::Screening) -> &'static str {
    match screening {
        qemicore_solv::cpcm::Screening::Cpcm => "C-PCM",
        qemicore_solv::cpcm::Screening::Cosmo => "COSMO",
    }
}

/// The position integrals `⟨μ|x|ν⟩`, `⟨μ|y|ν⟩`, `⟨μ|z|ν⟩`.
pub(crate) fn position_integrals(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
) -> Result<[Matrix<f64>; 3]> {
    let mut matrices = Vec::with_capacity(3);
    for axis in Axis::ALL {
        matrices.push(engine.one_electron(
            ctx,
            mol,
            basis,
            OneElectronOperator::Dipole(axis),
            Derivative::Value,
        )?);
    }
    matrices.try_into().map_err(|_| QError::Internal {
        location: "excitations::position_integrals".into(),
        message: "three position matrices were expected".into(),
    })
}

fn eom_state(state: &eom::ExcitedState, symmetry: Option<&StateSymmetry>) -> ExcitedStateInfo {
    let forbidden = state.spin == eom::Spin::Triplet;
    ExcitedStateInfo {
        spin: state.spin.label().to_owned(),
        energy: state.excitation_energy,
        energy_ev: state.excitation_energy_ev,
        wavelength_nm: wavelength(state.excitation_energy_ev),
        spin_forbidden: forbidden,
        symmetry: symmetry.map(|labels| labels.label_eom(state)),
        oscillator_strength: state
            .transition
            .map(|transition| transition.oscillator_strength),
        transition_dipole: None,
        transition_moments: state.transition.map(|transition| TransitionMoments {
            ground_to_excited: transition.ground_to_excited,
            excited_to_ground: transition.excited_to_ground,
            left_energy_difference: transition.left_energy_difference,
            ground_overlap: transition.ground_overlap,
        }),
        x_norm: None,
        y_norm: None,
        r0: Some(state.r0),
        singles_weight: Some(state.singles_weight),
        residual: state.residual_norm,
        contributions: state
            .largest_singles
            .iter()
            .map(|single| ExcitationContribution {
                occupied: single.occupied,
                virtual_orbital: single.virtual_orbital,
                amplitude: single.amplitude,
                deexcitation: None,
                weight: None,
            })
            .collect(),
        doubles: state
            .largest_doubles
            .iter()
            .map(|double| ExcitationDouble {
                occupied: double.occupied,
                virtual_orbitals: double.virtual_orbitals,
                same_spin: double.same_spin,
                amplitude: double.amplitude,
            })
            .collect(),
        budget: Some(state.budget.clone()),
        solvent: None,
    }
}

/// The singlets of an EOM-CCSD result as the stick spectrum the broadening
/// reads: an energy and an oscillator strength each, and nothing else.
fn eom_sticks(solved: &eom::EomResult) -> Vec<tddft::State> {
    solved
        .states
        .iter()
        .filter_map(|state| {
            state.transition.map(|transition| tddft::State {
                energy: state.excitation_energy,
                residual: state.residual_norm,
                x: Vec::new(),
                y: None,
                x_norm: 0.0,
                y_norm: 0.0,
                transition_dipole: [0.0; 3],
                oscillator_strength: transition.oscillator_strength,
                spin_forbidden: false,
                contributions: Vec::new(),
            })
        })
        .collect()
}

/// EOM-CCSD on the CCSD ground state `ground` of `determinant`.
///
/// Called by [`crate::coupled_cluster::evaluate`], which assembled the
/// reference and converged the amplitudes. When singlets are asked for, the
/// position integrals are built and handed over, so every singlet carries an
/// oscillator strength; a triplets-only job computes none. A state of
/// double-excitation character is pushed onto `warnings` under
/// [`DOUBLE_EXCITATION_WARNING`].
///
/// # Errors
/// Everything [`eom::run`] returns, unchanged — roots that do not converge
/// are a numerical failure carrying the history, never states — and the
/// refusal of a spectrum the broadening cannot draw.
pub(crate) fn eom(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    mol: &Molecule,
    basis: &BasisSet,
    determinant: &cc::Reference<'_>,
    ground: &CcsdResult,
    resolved: &Controls,
    irreps: Option<GridSettings>,
    warnings: &mut Vec<Warning>,
) -> Result<ExcitationsInfo> {
    let stage = ctx.stage(PROPERTY);
    let scoped = stage.ctx();
    let settings = resolved.eom_settings();
    let position = resolved
        .spins
        .singlets()
        .then(|| position_integrals(scoped, engine, mol, basis))
        .transpose()?;
    // The amplitudes are indexed by the reference's own columns.
    let symmetry = irreps
        .map(|grid| StateSymmetry::of(scoped, mol, basis, determinant.coefficients, grid))
        .transpose()?;
    let solved = eom::run(scoped, determinant, ground, position.as_ref(), &settings)?;
    eom_block(&solved, &settings, resolved, "dense", symmetry, warnings)
}

/// The double-excitation warnings of an EOM-CCSD result, and the block it
/// becomes on either route; `integrals` names the representation.
fn eom_block(
    solved: &eom::EomResult,
    settings: &EomSettings,
    resolved: &Controls,
    integrals: &str,
    symmetry: Option<StateSymmetry>,
    warnings: &mut Vec<Warning>,
) -> Result<ExcitationsInfo> {
    for (index, state) in solved.states.iter().enumerate() {
        if let Some(weight) = state.double_excitation_character() {
            warnings.push(Warning {
                code: DOUBLE_EXCITATION_WARNING.into(),
                severity: Severity::Warning,
                stage: PROPERTY.into(),
                message: format!(
                    "EOM-CCSD state {} ({}, {:.4} eV) has a singles weight of {weight:.3}, \
                     under {}: it has double-excitation character. Beyond two correlated \
                     electrons the model lacks the triples such a state needs, and its energy \
                     is to be trusted no further than the term in the state's own budget, \
                     which is a floor and not an estimate",
                    index + 1,
                    state.spin.label(),
                    state.excitation_energy_ev,
                    eom::SINGLES_WEIGHT_THRESHOLD
                ),
            });
        }
    }
    let drawn = resolved
        .spectrum
        .map(|broadening| spectrum::broaden(&eom_sticks(solved), broadening))
        .transpose()?
        .map(spectrum_info);
    Ok(ExcitationsInfo {
        method: METHODS[4].to_owned(),
        ground_state: "the CCSD ground-state energy, whose breakdown is the coupled_cluster \
                       block"
            .to_owned(),
        spin: resolved.spins.name().to_owned(),
        roots: resolved.roots,
        approximation: None,
        integrals: integrals.to_owned(),
        states: solved
            .states
            .iter()
            .map(|state| eom_state(state, symmetry.as_ref()))
            .collect(),
        symmetry_group: symmetry.map(|labels| labels.group),
        occupied: solved.active_occupied,
        virtuals: solved.virtuals,
        frozen_core: Some(solved.frozen_core),
        gauge: "length".to_owned(),
        tolerance: resolved.tolerance,
        solves: solved
            .convergence
            .iter()
            .map(|block| ExcitationSolve {
                spin: block.spin.label().to_owned(),
                algorithm: EOM_ALGORITHM.to_owned(),
                iterations: block.iterations,
                products: block.products,
                restarts: None,
                exhaustive: None,
            })
            .collect(),
        sum_rule: None,
        eom: Some(EomGroundInfo {
            amplitude_residual: solved.amplitude_residual,
            energy_tolerance: settings.energy_tolerance,
            lambda_iterations: solved.lambda.as_ref().map(|lambda| lambda.iterations),
            lambda_residual: solved.lambda.as_ref().map(|lambda| lambda.residual_norm),
            singles_weight_threshold: eom::SINGLES_WEIGHT_THRESHOLD,
        }),
        method_error: eom_method_error(),
        budget: None,
        spectrum: drawn,
        factorization: None,
        solvent: None,
    })
}

/// What the factorised route of EOM-CCSD does not compute, as its block
/// states it.
pub const FACTORISED_NOT_COMPUTED: &str = "triplet states, and oscillator strengths and \
    transition moments, which need the left eigenvectors and the Lambda equations; no \
    left-hand product is evaluated on this route. The dense route computes all three up to its \
    orbital ceiling";

/// Singlet EOM-CCSD on the factorised CCSD ground state `ground` of
/// `determinant`: [`eom::factorized::run`].
///
/// Called by [`crate::coupled_cluster::evaluate`] on its factorised routes,
/// which assembled the reference — the SCF's own mean field, the fluctuation
/// potential from the factors — and converged the amplitudes on it. The
/// door ([`refuse_factorised`]) has refused triplets and a spectrum, so no
/// position integral is built and every state carries no transition
/// property. The block records the factors and the factorisation term each
/// state's budget carries.
///
/// # Errors
/// Everything [`eom::factorized::run`] returns, unchanged — roots that do not
/// converge are a numerical failure carrying the history, never states — and
/// [`QError::Internal`] for a request the door refuses.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eom_factorised(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    determinant: &cc_factorized::Reference<'_>,
    ground: &CcsdResult,
    resolved: &Controls,
    irreps: Option<GridSettings>,
    warnings: &mut Vec<Warning>,
) -> Result<ExcitationsInfo> {
    if resolved.spins.triplets() || resolved.spectrum.is_some() {
        return Err(QError::Internal {
            location: "excitations::eom_factorised".into(),
            message: "factorised EOM-CCSD was dispatched with triplets or a spectrum; \
                      `excitations::validate_request` refuses both"
                .into(),
        });
    }
    let stage = ctx.stage(PROPERTY);
    let scoped = stage.ctx();
    let settings = resolved.eom_settings();
    let symmetry = irreps
        .map(|grid| StateSymmetry::of(scoped, mol, basis, determinant.coefficients, grid))
        .transpose()?;
    let solved = eom::factorized::run(scoped, determinant, ground, &settings)?;
    let integrals = match determinant.factors.origin {
        Origin::Cholesky { .. } => "cholesky",
        Origin::DensityFitting { .. } => "df",
    };
    let mut block = eom_block(
        &solved.eom,
        &settings,
        resolved,
        integrals,
        symmetry,
        warnings,
    )?;
    let term = solved
        .eom
        .states
        .first()
        .and_then(|state| {
            state
                .budget
                .terms
                .iter()
                .rev()
                .find(|term| term.kind == TermKind::Factorization)
        })
        .cloned();
    block.factorization = Some(ExcitationFactorization {
        factors: crate::multireference::factor_set(&solved.factorization),
        excitation_error: solved.excitation_error,
        excitation_error_basis: term
            .as_ref()
            .map_or(ConfidenceBasis::Heuristic, |t| t.basis),
        excitation_error_label: term.and_then(|t| t.source).unwrap_or_default(),
        workspace_bytes: solved.workspace_bytes,
        not_computed: FACTORISED_NOT_COMPUTED.to_owned(),
    });
    Ok(block)
}

#[cfg(test)]
mod tests;
