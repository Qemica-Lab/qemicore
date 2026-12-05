//! Environment models through the job layer: implicit solvent
//! (`method.solvent`) and point-charge embedding (`embedding`).
//!
//! The models themselves live in [`qemicore_solv`], each with its own card.
//! This module is the job layer's side of them: which requests name an
//! environment, which of those this build runs, how the request becomes the
//! Fock contribution the self-consistent field is converged with, and how the
//! converged density becomes the block a result carries.
//!
//! # What runs
//!
//! A single-point energy (`task.prop = "energy"`) of an isolated molecule at
//! the self-consistent-field level — `HF`, `RHF` or `UHF`, with or without a
//! functional — in one of two environments; its analytic nuclear gradient
//! (`task.prop = "gradient"`), a geometry optimisation on it (`"optimize"`),
//! and — from a Hessian of central differences of that gradient, the
//! environment term rebuilt at every displaced geometry — frequencies,
//! saddle searches and reaction paths (`"frequencies"`, `"saddle"`, `"irc"`;
//! no IR or Raman intensities); and, in a C-PCM or COSMO continuum, vertical
//! excitations ([`crate::excitations`], nonequilibrium):
//!
//! - **SMD.** `method.solvent = "smd"`, the universal solvation model of
//!   Marenich, Cramer and Truhlar (`qemicore_solv::smd`), with the solvent
//!   named (`method.smd_solvent`, any solvent of the Minnesota Solvent
//!   Descriptor Database by name or alias; water at SMD's ε = 78.36 unless
//!   `method.dielectric` overrides it, which only water allows) or given by
//!   its descriptors (`method.smd`), and the bulk electrostatics by IEF-PCM
//!   (the default) or C-PCM (`method.smd_electrostatics`). The field is
//!   converged twice, as for C-PCM; `energy.total` is the solvated SCF
//!   energy, and the `solvation.smd` block adds `G_CDS` per atom and in all,
//!   and `ΔG_S = ΔG_EP + G_CDS` from `Smd::free_energy`, with the deviation of
//!   the electrostatics from the paper's protocol as a sentence. The cavity
//!   is SMD's own (intrinsic Coulomb radii, unscaled): `method.cavity.frequency`
//!   is read and `method.cavity.radius_scale` refused. `method.smd_radii =
//!   "smd18"` takes SMD18's bromine and iodine radii (energies, gradients
//!   and the certificate; the CDS gradient reads the table's own radii).
//!   Elements outside SMD's table are refused by name, at plan time, unless
//!   `method.continuum.elements = "fallback"` (energies and derivatives).
//!   `method.continuum.correction` adds the learned residual correction of
//!   the hydration free energy at its model's stamp only
//!   ([`crate::solvation_correction`]).
//! - **Implicit solvent.** `method.solvent = "cpcm"` or `"cosmo"` with
//!   `method.dielectric`, the solvent's static dielectric constant, or
//!   `method.solvent_name`, whose table value is written back beside it. The
//!   cavity is `method.cavity`, resolved against the model's compiled
//!   defaults and written back. The job converges the field twice, in the
//!   continuum and in the gas phase, at the same level and settings, and
//!   reports both totals and their difference.
//! - **SCCS.** `method.continuum.sccs` without `method.solvent`: the
//!   self-consistent continuum of the plane-wave engine as a molecular
//!   continuum (`qemicore_solv::sccs::molecular`), a dielectric switched by
//!   the molecule's own electron density on a uniform box with its quantum
//!   surface and volume terms, at the `fitg03+β` water set or its
//!   electrostatic part. Energies only, converged twice as for C-PCM; the
//!   `solvation` block carries `solvation.sccs`, the budget the solve's
//!   estimate as a numeric term with the box quadrature and the model form
//!   named as omitted. A charged solute is refused above a 0.15 Bohr
//!   spacing, and a box above the free-space transform's size at plan time.
//! - **External point charges.** A top-level `embedding` block: positions in
//!   a unit the block must state, and charges. The charges polarise the
//!   molecule and are not polarised by it. A charge with an `exponent` is a
//!   Gaussian charge (`qemicore_solv::embedding::run_gaussian`); either every
//!   charge of a block has one or none has.
//!
//! # Continuum controls
//!
//! `method.continuum`, every member opt-in and written back only when not
//! its default, so a job without the block — or with a block of defaults —
//! keeps its identity: the surface solver (`solver`, `krylov`; `automatic`
//! is the dense path to the bit below the dense ceilings and iterative above,
//! where the dense path refused), SMD's IEF-PCM diagonal (`ief_diagonal`),
//! SMD's element policy (`elements`), the outlying-charge correction
//! (`outlying`, reported beside the energy), the first-order solvation
//! certificate (`certificate`, [`qemicore_solv::sensitivity`], its σ in the
//! budget only when asked), the conductor-limit surface (`conductor`, a
//! further field in the conductor, its σ-profile, and a `.cosmo` export) and
//! the learned residual correction of an SMD hydration free energy
//! (`correction`, [`crate::solvation_correction`], at its model's stamp only).
//!
//! # Gradients
//!
//! The gradient of an energy in an environment is
//! `qemicore_solv::gradient::run` (Hartree–Fock) or `run_kohn_sham` (the
//! functional's exchange-correlation derivative on the job's grid, the field
//! converged with the sum of the functional's and the environment's terms):
//! the SCF expression on the density converged in the environment plus the
//! environment term's explicit derivative, `EnvironmentGradient::total`. The
//! cavity and the reaction field, or the embedding's one-electron term, are
//! rebuilt at every geometry — every cycle of an optimisation — from the
//! molecule at that geometry. For an embedding the gradient with respect to
//! each charge's position is the result's `gradient.charges`. An SMD
//! derivative job walks on `E_SCF + G_CDS` (the surface `Smd::gradient`
//! differentiates), with its CDS areas on [`SMD_GRADIENT_SLICES`] slices for
//! every energy and gradient of the job. A range-separated functional and a
//! numerical gradient (`task.step`) are refused by name: the first has two
//! exchange operators, the second would difference the gas-phase energy. A
//! density-fitted reference — named, or the default above the fitted
//! threshold — is differentiated as the fitted energy it minimised
//! (`qemicore_scf::grad::analytic::two_electron_term`), Hartree–Fock and
//! Kohn–Sham alike; until 2026-12-04 the Kohn–Sham assembly contracted the
//! fitted density with the exact four-centre derivatives, the gradient of
//! neither energy (1.4e-5 Eh/bohr from the differences of the job's own
//! energies on ferrocene PBE0/def2-SVP in C-PCM, 3e-7 now), and the door
//! refused the reference only when it was named.
//!
//! # Which number is the energy
//!
//! `energy.total` and `energy.scf` are the energy *in the environment*: the
//! solvated total, reaction-field energy included, or the total including the
//! molecule–charge interaction. The gas-phase total of a solvated job is in
//! its `solvation` block. `energy.nuclear` is always the molecule's own
//! nuclear repulsion. The level names the environment (`RHF+C-PCM/6-31G`,
//! `B3LYP+point-charges/STO-3G`), so a query by method does not mix a
//! solvated energy with a gas-phase one.
//!
//! # What is refused, and where
//!
//! Everything else, by name, in `validate_request`, which every entry point
//! of the crate calls before it routes the job — the point of a single door
//! being that `embedding` is a top-level block, which the periodic, X2C,
//! paired-ECP and retained-interaction routes would otherwise never look at.
//! The two environments together are refused because their sum would leave
//! out the polarisation of the continuum by the charges. A property other
//! than the energy, its derivatives and (in C-PCM or COSMO) excitations is
//! refused because no other derivative or response of either term is wired;
//! a correlated method or a restricted open-shell reference for anything but
//! the energy, because the reaction field is then held fixed (the PTE
//! scheme, which the result states) and no derivative of that energy is
//! assembled; a
//! basis-set ladder because its lower rungs run in the gas phase; orbital
//! irrep labels because the environment does not have the molecule's point
//! group.
//!
//! # Stability analysis and second-order convergence
//!
//! The drivers decline the stability analysis whenever a Fock contribution
//! is present, since its kernel is the Hartree–Fock one. A job that asks for
//! the analysis and names an environment is therefore refused, and the mode
//! an environment job resolves to — and records in its identity — is `off`.
//! The second-order solver stays available: its Hessian omits the reaction
//! field's response exactly as it omits a functional's kernel, which changes
//! how fast a Newton step converges and not what it converges to, because
//! the gradient it drives to zero is built from the full Fock matrix.
//!
//! # Density analyses
//!
//! Populations, multipoles, cubes and orbital exports are functions of the
//! converged density and orbitals and are computed from those converged in
//! the environment. They describe the solute as polarised; the surface
//! charges and the external charges themselves are in none of them — an
//! electrostatic-potential cube or fit is of the molecule alone.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::schema::job::{
    CavitySpec, ConductorSpec, ContinuumSpec, JobSpec, KrylovSpec, SccsContinuumSpec, SccsGridSpec,
    SmdSolventSpec, SolvationCertificateSpec,
};
use qemicore_common::schema::result::{
    CertificateAtom, CertificateParameter, ConductorSurfaceInfo, EmbeddingInfo, Exclusion,
    OutlyingChargeInfo, ReportedEnergy, SccsSolvationInfo, SmdAtom, SmdInfo,
    SolvationCertificateInfo, SolvationInfo, SurfaceSolverInfo,
};
use qemicore_common::units::Length;
use qemicore_common::{QError, Result};
use qemicore_ints::IntegralEngine;
use qemicore_mol::Molecule;
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_scf::guess::guided::ReferenceOrbitals;
use qemicore_solv::cavity::{self, CavitySettings};
use qemicore_solv::cpcm::{self, Cpcm, Screening};
use qemicore_solv::embedding::{self, Embedding, EmbeddingResponse, PointCharge};
use qemicore_solv::gradient::{self as solv_gradient, EnvironmentGradient};
use qemicore_solv::krylov::{self, KrylovSettings, Solver};
use qemicore_solv::outlying::{self, OutlyingCorrection};
use qemicore_solv::radii::{self, ElementPolicy};
use qemicore_solv::sccs::molecular as sccs;
use qemicore_solv::smd::{self, Smd};
use qemicore_solv::surface::Response;
use qemicore_solv::{PotentialStorage, conductor, ief, sensitivity, solvents, sphere};

/// The conductor-like solvation models a job may name, as the canonical
/// document spells them. SMD, the third model, is [`SMD_MODEL`].
pub const SOLVENT_MODELS: [&str; 2] = ["cpcm", "cosmo"];

/// The SMD model's name, as `method.solvent` takes it.
pub const SMD_MODEL: &str = "smd";

/// The bulk-electrostatic solvers an SMD job may name.
pub const SMD_ELECTROSTATICS: [&str; 2] = ["iefpcm", "cpcm"];

/// The properties an SMD job may ask for (and, through a Hessian of
/// gradients, frequencies, saddle searches and reaction paths).
pub const SMD_PROPERTIES: [&str; 3] = ["energy", "gradient", "optimize"];

/// The units an `embedding` block may state its positions in.
pub const EMBEDDING_UNITS: [&str; 2] = ["angstrom", "bohr"];

/// The most external charges one job accepts.
///
/// Below the model's own [`embedding::MAX_CHARGES`], and for a different
/// reason. A result is a document — a JSON file, a store row, a progress
/// record — and an embedded job's carries seven numbers per charge. At this
/// ceiling that is under thirty thousand; at the model's it would be seven
/// million. The same count bounds the cost, which is one potential-integral
/// matrix per charge. A caller with more charges than this wants the
/// library, where the reply is a value and not a document.
pub const MAX_EMBEDDING_CHARGES: usize = 4096;

/// What the error budget of a solvated energy leaves unestimated.
///
/// The budget's terms bracket the self-consistent field's own numerics. The
/// cavity surface is a quadrature, and its error at the chosen frequency is
/// of a different order — `1e-5` to `1e-4` Hartree for a small molecule at
/// the default — and is measured only by refining it. Recorded as an
/// omission, so the budget reports no total rather than one that certifies
/// the eighth decimal of a number good to the fourth.
pub const DISCRETISATION_OMISSION: &str = "cavity surface discretisation at the chosen \
    icosahedral frequency: not estimated; repeat at a higher method.cavity.frequency to \
    measure it";

/// The source string of the solvation certificate's term in a result's
/// budget.
pub const CERTIFICATE_TERM_SOURCE: &str = "solvation certificate: first-order cavity-radius \
    uncertainty of the solvation free energy (qemicore_solv::sensitivity), heuristic relative \
    radius uncertainties, combined in quadrature";

/// The number of `z` slices per sphere of SMD's solvent-accessible area on a
/// job that differentiates the SMD energy (a gradient, an optimisation, a
/// Hessian of gradients).
///
/// The CDS gradient is the exact derivative of the exact area, and the
/// energy's area is the slicing quadrature's: with the default
/// [`qemicore_solv::sasa::DEFAULT_SLICES`] the two disagree by more than an
/// optimiser's force threshold tolerates. Every energy and gradient of such a
/// job — every cycle and the final single point alike — uses this count, so
/// the energy is the function the gradient differentiates to the
/// quadrature's error at this resolution. The library recommends at least
/// this many. Energy-only jobs keep the default, bit for bit; derivative jobs
/// were refused before, so no existing job changes.
pub const SMD_GRADIENT_SLICES: usize = 20_000;

/// The surface-solver spellings `method.continuum.solver` takes.
pub const SOLVERS: [&str; 3] = ["dense", "automatic", "krylov"];

/// The spellings `method.continuum.potentials` takes.
pub const POTENTIALS: [&str; 2] = ["stored", "direct"];

/// The IEF-PCM diagonal spellings `method.continuum.ief_diagonal` takes.
pub const IEF_DIAGONALS: [&str; 2] = ["row_sum", "self_field"];

/// The kernels `task.excitations.solvent_kernel` takes.
pub const SOLVENT_KERNELS: [&str; 3] = ["nonequilibrium", "equilibrium", "none"];

/// The job field of the molecular SCCS continuum.
pub const SCCS_FIELD: &str = "method.continuum.sccs";

/// The parameter sets `method.continuum.sccs.preset` names, with `(ε₀,
/// ρ_min, ρ_max, γ in dyn/cm, β in GPa)`: the numbers of
/// `qemicore_solv::sccs::molecular::Parameters::water` and
/// `electrostatic(78.3)`, written in the job's units so that the parameters
/// built from them are the library's to the bit.
pub const SCCS_PRESETS: [(&str, [f64; 5]); 2] = [
    ("water", [78.3, 1e-4, 5e-3, 50.0, -0.35]),
    ("electrostatic", [78.3, 1e-4, 5e-3, 0.0, 0.0]),
];

/// The largest grid spacing, in Bohr, at which a charged solute is admitted
/// to the SCCS continuum: the library measured the switching layer of an ion
/// as unresolved above it (`qemicore_solv::sccs::molecular`).
pub const SCCS_ION_SPACING: f64 = 0.15;

/// The largest number of points of the SCCS box: its doubled box is the
/// free-space Coulomb transform, which `qemicore_tensor::fft` bounds at 2^24
/// points.
pub const SCCS_MAX_POINTS: usize = 1 << 21;

/// The source of the SCCS Poisson estimate's term in a solvated job's
/// budget.
pub const SCCS_POISSON_SOURCE: &str = "SCCS continuum: the free-space generalised Poisson     solve's error estimate at the converged density (qemicore_solv::sccs::molecular, cold     solve to the full tolerance); heuristic";

/// What an SCCS job's budget names and does not estimate: the box
/// quadrature.
pub const SCCS_GRID_OMISSION: &str = "SCCS box quadrature at the chosen spacing (the thin     switching layer near rho_min gives an egg-box error of a few tenths of a kcal/mol at     0.25 Bohr for water): not estimated; repeat at a finer     method.continuum.sccs.grid.spacing_bohr to measure it";

/// What an SCCS job's budget names and does not estimate: the model.
pub const SCCS_MODEL_FORM_OMISSION: &str = "SCCS continuum model-form error (density     switch, quantum surface and volume fitted with plane-wave pseudo-densities): not     estimated; no parameter posterior is vendored for the molecular engine";

/// The continuum controls a job resolved (`method.continuum`): the default
/// is the job without the block.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Controls {
    /// The surface solver.
    pub solver: SolverChoice,
    /// Whether the elements' potential integrals are kept as a table.
    pub potentials: PotentialStorage,
    /// The IEF-PCM double layer's diagonal (SMD with IEF-PCM only).
    pub diagonal: ief::Diagonal,
    /// SMD's policy for elements outside its table.
    pub elements: ElementPolicy,
    /// The outlying-charge correction, reported beside the energy.
    pub outlying: OutlyingCorrection,
    /// The certificate's uncertainty model, when one was asked for.
    pub certificate: Option<sensitivity::UncertaintyModel>,
    /// The conductor-limit surface, when one was asked for.
    pub conductor: Option<ConductorControls>,
    /// Whether the learned residual correction of SMD's solvation free
    /// energy was asked for ([`crate::solvation_correction`]).
    pub correction: bool,
}

/// The surface solver a job chose.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum SolverChoice {
    /// The dense factorisation: the original path.
    #[default]
    Dense,
    /// Dense up to the dense ceilings, iterative above.
    Automatic(KrylovSettings),
    /// Iterative at every size.
    Krylov(KrylovSettings),
}

impl SolverChoice {
    /// The library's solver.
    #[must_use]
    pub fn solver(self) -> Solver {
        match self {
            Self::Dense => Solver::Dense,
            Self::Automatic(settings) => Solver::Automatic(settings),
            Self::Krylov(settings) => Solver::Krylov(settings),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Automatic(_) => "automatic",
            Self::Krylov(_) => "krylov",
        }
    }

    fn settings(self) -> Option<KrylovSettings> {
        match self {
            Self::Dense => None,
            Self::Automatic(settings) | Self::Krylov(settings) => Some(settings),
        }
    }
}

/// The conductor-limit surface's controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConductorControls {
    /// Klamt's averaging radius, Å.
    pub averaging_radius: f64,
    /// Whether a `.cosmo` file is written beside the result.
    pub export: bool,
}

/// A C-PCM or COSMO continuum as a job resolved it.
#[derive(Debug, Clone, PartialEq)]
pub struct Continuum {
    /// The model's settings.
    pub settings: cpcm::Settings,
    /// The opt-in controls.
    pub controls: Controls,
    /// The named solvent the dielectric constant came from.
    pub named: Option<&'static str>,
    /// The optical dielectric constant of an excitation job, and where it
    /// came from (`given` or the solvent table).
    pub optical: Option<(f64, &'static str)>,
}

/// An SMD model as a job resolved it.
#[derive(Debug, Clone, PartialEq)]
pub struct SmdModel {
    /// The model's settings.
    pub settings: smd::Settings,
    /// The opt-in controls.
    pub controls: Controls,
    /// The Coulomb radius table.
    pub table: smd::RadiusTable,
    /// The named solvent, as the table names it, for a solvent given by name.
    pub named: Option<&'static str>,
}

/// A molecular SCCS continuum as a job resolved it.
#[derive(Debug, Clone, PartialEq)]
pub struct SccsModel {
    /// The library's settings.
    pub settings: sccs::Settings,
    /// The parameter set the model started from.
    pub preset: &'static str,
    /// The surface tension as the job gave it, dyn/cm.
    pub surface_tension_dyn_cm: f64,
    /// The pressure as the job gave it, GPa.
    pub pressure_gpa: f64,
}

/// The environment a job resolves to.
#[derive(Debug, Clone, PartialEq)]
pub enum Environment {
    /// A conductor-like continuum.
    Solvent(Continuum),
    /// The SMD model.
    Smd(SmdModel),
    /// The density-switched SCCS continuum.
    Sccs(SccsModel),
    /// External charges, positions in Bohr: point charges, or Gaussian
    /// charges of these exponents (inverse square Bohr), one per charge.
    Embedding {
        /// The charges.
        charges: Vec<PointCharge>,
        /// Their Gaussian exponents, or `None` for point charges.
        exponents: Option<Vec<f64>>,
    },
}

/// The properties a job in an environment may ask for: the energy, the
/// gradient and an optimisation at the Hartree–Fock and Kohn–Sham levels.
/// Frequencies, saddle searches and reaction paths are also run, from a
/// Hessian of central differences of the analytic gradient
/// (`crate::numerical_derivatives::HESSIAN_PROPERTIES`), and excitations
/// in a C-PCM or COSMO continuum ([`crate::excitations`]).
pub const PROPERTIES: [&str; 3] = ["energy", "gradient", "optimize"];

impl Environment {
    /// How a refusal or a report names this environment.
    fn name(&self) -> String {
        match self {
            Self::Solvent(continuum) => {
                format!(
                    "implicit solvent ({})",
                    display_model(continuum.settings.screening)
                )
            }
            Self::Smd(_) => "implicit solvent (SMD)".to_owned(),
            Self::Sccs(_) => "implicit solvent (SCCS)".to_owned(),
            Self::Embedding {
                exponents: None, ..
            } => "point-charge embedding".to_owned(),
            Self::Embedding {
                exponents: Some(_), ..
            } => "Gaussian-charge embedding".to_owned(),
        }
    }

    /// The suffix the level's method part carries.
    fn level_suffix(&self) -> &'static str {
        match self {
            Self::Solvent(continuum) => display_model(continuum.settings.screening),
            Self::Smd(model) => match (model.settings.electrostatics, model.table) {
                (smd::Electrostatics::Iefpcm, smd::RadiusTable::Smd2009) => "SMD",
                (smd::Electrostatics::Cpcm, smd::RadiusTable::Smd2009) => "SMD(C-PCM)",
                (smd::Electrostatics::Iefpcm, smd::RadiusTable::Smd18) => "SMD18",
                (smd::Electrostatics::Cpcm, smd::RadiusTable::Smd18) => "SMD18(C-PCM)",
            },
            Self::Sccs(_) => "SCCS",
            Self::Embedding {
                exponents: None, ..
            } => "point-charges",
            Self::Embedding {
                exponents: Some(_), ..
            } => "gaussian-charges",
        }
    }
}

/// Whether a job asks for a file beside its result: the `.cosmo` export of
/// a conductor surface. Such a job bypasses the result store, as every
/// export does.
pub(crate) fn exports_requested(spec: &JobSpec) -> bool {
    spec.method
        .continuum
        .as_ref()
        .and_then(|c| c.conductor.as_ref())
        .and_then(|c| c.export_cosmo)
        == Some(true)
}

/// The model's name as the literature writes it.
fn display_model(screening: Screening) -> &'static str {
    match screening {
        Screening::Cpcm => "C-PCM",
        Screening::Cosmo => "COSMO",
    }
}

/// Whether a job names any environment control at all, valid or not.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    !spec.method.solvent.is_empty()
        || spec.method.dielectric.is_some()
        || spec.method.cavity.is_some()
        || spec.method.smd_solvent.is_some()
        || spec.method.smd.is_some()
        || spec.method.smd_electrostatics.is_some()
        || spec.method.solvent_name.is_some()
        || spec.method.smd_radii.is_some()
        || spec.method.optical_dielectric.is_some()
        || spec.method.continuum.is_some()
        || spec.embedding.is_some()
}

/// Whether a job names the SMD model.
fn names_smd(spec: &JobSpec) -> bool {
    spec.method.solvent.trim().eq_ignore_ascii_case(SMD_MODEL)
}

/// The SMD controls on a job that does not name SMD: each is refused by name.
fn refuse_stray_smd(spec: &JobSpec) -> Result<()> {
    let method = &spec.method;
    for (field, present) in [
        ("method.smd_solvent", method.smd_solvent.is_some()),
        ("method.smd", method.smd.is_some()),
        (
            "method.smd_electrostatics",
            method.smd_electrostatics.is_some(),
        ),
        ("method.smd_radii", method.smd_radii.is_some()),
    ] {
        if present {
            return Err(invalid(
                field,
                "read by the SMD model only; set method.solvent = \"smd\", or drop it".into(),
            ));
        }
    }
    Ok(())
}

/// The SMD solvent a job's `method` block names or describes, validated,
/// with the table's name for a solvent given by name.
fn smd_solvent(spec: &JobSpec) -> Result<(smd::Solvent, Option<&'static str>)> {
    let method = &spec.method;
    if method.solvent_name.is_some() {
        return Err(invalid(
            "method.solvent_name",
            "an SMD job names its solvent in method.smd_solvent; method.solvent_name names the \
             solvent of a C-PCM or COSMO job"
                .into(),
        ));
    }
    let mut named = None;
    let solvent = match (method.smd_solvent.as_deref(), method.smd.as_ref()) {
        (Some(_), Some(_)) => {
            return Err(invalid(
                "method.smd",
                "name the SMD solvent (method.smd_solvent) or give its descriptors (method.smd), \
                 not both"
                    .into(),
            ));
        }
        (None, None) => {
            return Err(invalid(
                "method.smd_solvent",
                "an SMD job needs its solvent: method.smd_solvent = \"water\", or the \
                 descriptors of another solvent in method.smd {dielectric, refractive_index, \
                 acidity, basicity, surface_tension, aromatic_carbon_fraction, \
                 halogen_fraction}; there is no default solvent"
                    .into(),
            ));
        }
        (Some(name), None) => {
            let record = solvents::lookup(name).map_err(|error| match error {
                QError::Unsupported { what, hint } => QError::Unsupported {
                    what: format!("{what} (method.smd_solvent)"),
                    hint,
                },
                other => other,
            })?;
            named = Some(record.name);
            match (record.smd_solvent(), method.dielectric) {
                // Water's dielectric constant may be overridden, as it always
                // could: SMD's water column is defined at any ε.
                (smd::Solvent::Water { .. }, Some(epsilon)) => smd::Solvent::Water { epsilon },
                (_, Some(epsilon)) => {
                    return Err(invalid(
                        "method.dielectric",
                        format!(
                            "the SMD solvent {:?} carries its own dielectric constant ({}) with \
                             its other descriptors; drop method.dielectric ({epsilon}), or give \
                             every descriptor in method.smd to change one",
                            record.name,
                            record.dielectric()
                        ),
                    ));
                }
                (solvent, None) => solvent,
            }
        }
        (None, Some(block)) => {
            if let Some(value) = method.dielectric {
                return Err(invalid(
                    "method.dielectric",
                    format!(
                        "an SMD solvent given by its descriptors carries its own dielectric \
                         constant (method.smd.dielectric); drop method.dielectric ({value})"
                    ),
                ));
            }
            smd::Solvent::Descriptors(smd::SolventDescriptors {
                epsilon: block.dielectric,
                refractive_index: block.refractive_index,
                acidity: block.acidity,
                basicity: block.basicity,
                surface_tension: block.surface_tension,
                aromatic_carbon_fraction: block.aromatic_carbon_fraction,
                halogen_fraction: block.halogen_fraction,
            })
        }
    };
    solvent.validate().map_err(|error| match error {
        QError::InvalidInput { field, message } => {
            let member = field.trim_start_matches("solvent.");
            let field = match (&solvent, member) {
                (smd::Solvent::Water { .. }, _) => "method.dielectric".to_owned(),
                (smd::Solvent::Descriptors(_), "epsilon") => "method.smd.dielectric".to_owned(),
                (smd::Solvent::Descriptors(_), member) => format!("method.smd.{member}"),
            };
            invalid(&field, format!("SMD solvent: {message}"))
        }
        other => other,
    })?;
    Ok((solvent, named))
}

/// The SMD model a job's `method` block describes; its controls are
/// resolved by [`resolve`].
fn resolve_smd(spec: &JobSpec) -> Result<SmdModel> {
    let method = &spec.method;
    let (solvent, named) = smd_solvent(spec)?;
    let table = match method.smd_radii.as_deref().map(str::trim) {
        None => smd::RadiusTable::Smd2009,
        Some(name) if name.eq_ignore_ascii_case("smd") => smd::RadiusTable::Smd2009,
        Some(name) if name.eq_ignore_ascii_case("smd18") => smd::RadiusTable::Smd18,
        Some(other) => {
            return Err(invalid(
                "method.smd_radii",
                format!("unknown SMD radius table {other:?}; expected \"smd\" or \"smd18\""),
            ));
        }
    };
    let electrostatics = match method.smd_electrostatics.as_deref().map(str::trim) {
        None => smd::Electrostatics::Iefpcm,
        Some(name)
            if name.eq_ignore_ascii_case("iefpcm") || name.eq_ignore_ascii_case("ief-pcm") =>
        {
            smd::Electrostatics::Iefpcm
        }
        Some(name) if name.eq_ignore_ascii_case("cpcm") || name.eq_ignore_ascii_case("c-pcm") => {
            smd::Electrostatics::Cpcm
        }
        Some(other) => {
            return Err(invalid(
                "method.smd_electrostatics",
                format!(
                    "unknown SMD electrostatics {other:?}; expected {}",
                    SMD_ELECTROSTATICS.join(" or ")
                ),
            ));
        }
    };
    let mut settings = smd::Settings::new(solvent);
    settings.electrostatics = electrostatics;
    if let Some(given) = method.cavity.as_ref() {
        if let Some(scale) = given.radius_scale {
            return Err(refuse(
                format!("method.cavity.radius_scale = {scale} with SMD"),
                "SMD's electrostatic cavity is the union of spheres of its intrinsic Coulomb \
                 radii (Table 3 of Marenich et al. 2009), unscaled, and its surface tensions \
                 were fitted on that cavity; a scaled cavity would be another model. Drop \
                 method.cavity.radius_scale (method.cavity.frequency is read)",
            ));
        }
        if let Some(frequency) = given.frequency {
            if !(1..=sphere::MAX_FREQUENCY).contains(&frequency) {
                return Err(invalid(
                    "method.cavity.frequency",
                    format!(
                        "the SMD cavity's icosahedral frequency must be between 1 and {}, got \
                         {frequency}",
                        sphere::MAX_FREQUENCY
                    ),
                ));
            }
            settings.frequency = frequency;
        }
    }
    if differentiates(spec) {
        settings.areas.slices = SMD_GRADIENT_SLICES;
    }
    Ok(SmdModel {
        settings,
        controls: Controls::default(),
        table,
        named,
    })
}

/// Whether a job differentiates its energy: a gradient, an optimisation, or
/// a Hessian of gradients.
fn differentiates(spec: &JobSpec) -> bool {
    let prop = spec.task.prop.as_str();
    prop != "energy"
        && (PROPERTIES.contains(&prop)
            || crate::numerical_derivatives::HESSIAN_PROPERTIES.contains(&prop))
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.to_owned(),
        message,
    }
}

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

/// The continuum a job's `method` block describes, or `None` without one;
/// its controls and optical constant are resolved by [`resolve`].
#[allow(
    clippy::too_many_lines,
    reason = "the model, the solvent by name or number, and the cavity, each with its refusals"
)]
fn resolve_solvent(spec: &JobSpec) -> Result<Option<Continuum>> {
    let method = &spec.method;
    refuse_stray_smd(spec)?;
    if method.solvent.is_empty() {
        if let Some(value) = method.dielectric {
            return Err(invalid(
                "method.dielectric",
                format!(
                    "a dielectric constant ({value}) only applies to an implicit-solvent \
                     job; set method.solvent to \"cpcm\" or \"cosmo\", or drop it"
                ),
            ));
        }
        for (field, present) in [
            ("method.cavity", method.cavity.is_some()),
            ("method.solvent_name", method.solvent_name.is_some()),
            ("method.continuum", method.continuum.is_some()),
            (
                "method.optical_dielectric",
                method.optical_dielectric.is_some(),
            ),
        ] {
            if present {
                let what = field.trim_start_matches("method.").replace('_', " ");
                return Err(invalid(
                    field,
                    format!(
                        "a {what} only applies to an implicit-solvent job; set method.solvent \
                         to \"cpcm\", \"cosmo\" or \"smd\", or drop it"
                    ),
                ));
            }
        }
        return Ok(None);
    }
    let screening = cpcm::model_from_name(&method.solvent).map_err(|error| match error {
        QError::InvalidInput { .. } => invalid(
            "method.solvent",
            format!(
                "unknown solvation model {:?}; expected {} or {SMD_MODEL}. The field names the \
                 model, not \
                 the solvent: for C-PCM and COSMO the solvent enters through \
                 method.dielectric, as a number; for SMD through method.smd_solvent or \
                 method.smd",
                method.solvent,
                SOLVENT_MODELS.join(" or ")
            ),
        ),
        other => other,
    })?;
    let model = display_model(screening);
    let record = method
        .solvent_name
        .as_deref()
        .map(|name| {
            solvents::lookup(name).map_err(|error| match error {
                QError::Unsupported { what, hint } => QError::Unsupported {
                    what: format!("{what} (method.solvent_name)"),
                    hint,
                },
                other => other,
            })
        })
        .transpose()?;
    let epsilon = match (record, method.dielectric) {
        (None, Some(epsilon)) => epsilon,
        (Some(record), None) => record.dielectric(),
        // The canonical document carries both; any other number beside a
        // name would be two solvents.
        (Some(record), Some(epsilon)) if epsilon.to_bits() == record.dielectric().to_bits() => {
            epsilon
        }
        (Some(record), Some(epsilon)) => {
            return Err(invalid(
                "method.dielectric",
                format!(
                    "the solvent {:?} has the static dielectric constant {} in the Minnesota \
                     Solvent Descriptor Database; drop method.dielectric ({epsilon}) to use \
                     it, or drop method.solvent_name to give another number",
                    record.name,
                    record.dielectric()
                ),
            ));
        }
        (None, None) => {
            return Err(invalid(
                "method.dielectric",
                format!(
                    "the {model} solvent model needs the solvent: its static dielectric \
                     constant as a number (method.dielectric), or its name \
                     (method.solvent_name, from the Minnesota Solvent Descriptor Database)"
                ),
            ));
        }
    };
    screening.factor(epsilon).map_err(|_| {
        invalid(
            "method.dielectric",
            format!(
                "the {model} dielectric constant must be finite and at least 1 (1 is \
                 vacuum), got {epsilon}"
            ),
        )
    })?;
    let defaults = CavitySettings::default();
    let given = method.cavity.as_ref();
    let radius_scale = given
        .and_then(|c| c.radius_scale)
        .unwrap_or(defaults.radius_scale);
    if !(radius_scale.is_finite() && radius_scale > 0.0) {
        return Err(invalid(
            "method.cavity.radius_scale",
            format!(
                "the {model} cavity's radius scale must be positive and finite, got {radius_scale}"
            ),
        ));
    }
    let frequency = given
        .and_then(|c| c.frequency)
        .unwrap_or(defaults.frequency);
    if !(1..=sphere::MAX_FREQUENCY).contains(&frequency) {
        return Err(invalid(
            "method.cavity.frequency",
            format!(
                "the {model} cavity's icosahedral frequency must be between 1 and {}, got \
                 {frequency}",
                sphere::MAX_FREQUENCY
            ),
        ));
    }
    Ok(Some(Continuum {
        settings: cpcm::Settings {
            epsilon,
            screening,
            cavity: CavitySettings {
                radius_scale,
                frequency,
            },
        },
        controls: Controls::default(),
        named: record.map(|r| r.name),
        optical: None,
    }))
}

/// The unit an `embedding` block states, canonically spelt.
fn embedding_unit(unit: &str) -> Result<&'static str> {
    let given = unit.trim().to_ascii_lowercase();
    EMBEDDING_UNITS
        .iter()
        .copied()
        .find(|name| *name == given)
        .ok_or_else(|| {
            invalid(
                "embedding.unit",
                format!(
                    "point-charge embedding needs the unit of its positions: expected {}; \
                     got {unit:?}. mol.geom is in Angstrom and the embedding contract in \
                     Bohr, so neither is assumed",
                    EMBEDDING_UNITS.join(" or ")
                ),
            )
        })
}

/// The external charges a job's `embedding` block describes, in Bohr, with
/// their Gaussian exponents when they have them, or `None` without a block.
fn resolve_embedding(spec: &JobSpec) -> Result<Option<(Vec<PointCharge>, Option<Vec<f64>>)>> {
    let Some(block) = spec.embedding.as_ref() else {
        return Ok(None);
    };
    if let Some(schema) = block.schema.as_deref()
        && schema != embedding::CONTRACT_SCHEMA
    {
        return Err(invalid(
            "embedding.schema",
            format!(
                "point-charge embedding follows the contract {:?}; got {schema:?}",
                embedding::CONTRACT_SCHEMA
            ),
        ));
    }
    let unit = embedding_unit(&block.unit)?;
    if block.charges.is_empty() {
        return Err(invalid(
            "embedding.charges",
            "point-charge embedding needs at least one charge; drop the block for the \
             gas-phase job"
                .into(),
        ));
    }
    if block.charges.len() > MAX_EMBEDDING_CHARGES {
        return Err(refuse(
            format!("point-charge embedding in {} charges", block.charges.len()),
            &format!(
                "a job accepts at most {MAX_EMBEDDING_CHARGES} external charges: its result \
                 carries the potential, field and force at every one, and its cost is one \
                 potential-integral matrix per charge. The library entry point \
                 qemicore_solv::embedding::run takes more"
            ),
        ));
    }
    let mut charges = Vec::with_capacity(block.charges.len());
    for (index, given) in block.charges.iter().enumerate() {
        if !(given.charge.is_finite() && given.position.iter().all(|c| c.is_finite())) {
            return Err(invalid(
                "embedding.charges",
                format!("point charge {index} has a non-finite position or value"),
            ));
        }
        let position = if unit == "bohr" {
            given.position
        } else {
            // The conversion the geometry reader applies to mol.geom.
            given.position.map(|c| Length::angstrom(c).as_bohr())
        };
        charges.push(PointCharge {
            position,
            charge: given.charge,
        });
    }
    let smeared = block
        .charges
        .iter()
        .filter(|c| c.exponent.is_some())
        .count();
    let exponents = match smeared {
        0 => None,
        n if n == block.charges.len() => {
            let exponents: Vec<f64> = block.charges.iter().filter_map(|c| c.exponent).collect();
            if let Some(index) = exponents.iter().position(|z| !(z.is_finite() && *z > 0.0)) {
                return Err(invalid(
                    "embedding.charges",
                    format!(
                        "charge {index} has Gaussian exponent {}; an exponent is positive and \
                         finite, in inverse square Bohr (leave it out for a point charge)",
                        exponents[index]
                    ),
                ));
            }
            Some(exponents)
        }
        n => {
            return Err(invalid(
                "embedding.charges",
                format!(
                    "{n} of {} charges carry a Gaussian exponent: either every charge of the \
                     block is a Gaussian charge, with an exponent each, or none is",
                    block.charges.len()
                ),
            ));
        }
    };
    Ok(Some((charges, exponents)))
}

/// The environment a job names, validated, or `None` for a job that names
/// none.
///
/// # Errors
/// [`QError::InvalidInput`], naming the field, for a model that is not one,
/// a missing or inadmissible dielectric constant, cavity controls or a
/// dielectric constant without a model, an unstated or unknown unit, a
/// foreign contract identifier, or an empty or non-finite list of charges;
/// [`QError::Unsupported`] for SMD, for more charges than a job accepts, and
/// for the two environments together.
pub(crate) fn resolve(spec: &JobSpec) -> Result<Option<Environment>> {
    if names_smd(spec) {
        let mut model = resolve_smd(spec)?;
        if resolve_embedding(spec)?.is_some() {
            return Err(refuse(
                "implicit solvent (SMD) together with point-charge embedding".into(),
                "the two terms would be added without polarising one another: the continuum \
                 would not see the external charges, and the result would be neither model. \
                 Drop the SMD controls or the embedding block",
            ));
        }
        if let Some(value) = spec.method.optical_dielectric {
            return Err(invalid(
                "method.optical_dielectric",
                format!(
                    "an optical dielectric constant ({value}) is read by an excitation job in a \
                     C-PCM or COSMO continuum only; SMD runs no excited states. Drop it"
                ),
            ));
        }
        model.controls = resolve_controls(spec, Kind::Smd(&model))?;
        return Ok(Some(Environment::Smd(model)));
    }
    if spec.method.solvent.trim().is_empty()
        && spec
            .method
            .continuum
            .as_ref()
            .is_some_and(|c| c.sccs.is_some())
    {
        let model = resolve_sccs(spec)?;
        if resolve_embedding(spec)?.is_some() {
            return Err(refuse(
                "implicit solvent (SCCS) together with point-charge embedding".into(),
                "the two terms would be added without polarising one another: the continuum \
                 would not see the external charges, and the result would be neither model. \
                 Drop method.continuum.sccs or the embedding block",
            ));
        }
        return Ok(Some(Environment::Sccs(model)));
    }
    let solvent = resolve_solvent(spec)?;
    let charges = resolve_embedding(spec)?;
    match (solvent, charges) {
        (Some(continuum), Some(_)) => Err(refuse(
            format!(
                "implicit solvent ({}) together with point-charge embedding",
                display_model(continuum.settings.screening)
            ),
            "the two terms would be added without polarising one another: the continuum \
             would not see the external charges, and the result would be neither model. \
             Drop method.solvent (with method.dielectric and method.cavity) or the \
             embedding block",
        )),
        (Some(mut continuum), None) => {
            continuum.controls = resolve_controls(spec, Kind::Continuum)?;
            continuum.optical = resolve_optical(spec, &continuum)?;
            Ok(Some(Environment::Solvent(continuum)))
        }
        (None, Some((charges, exponents))) => {
            Ok(Some(Environment::Embedding { charges, exponents }))
        }
        (None, None) => Ok(None),
    }
}

/// The SCCS continuum a job's `method.continuum.sccs` describes.
///
/// # Errors
/// [`QError::InvalidInput`] naming the member for a value outside its
/// domain, an unknown preset, or a control of another continuum beside it;
/// [`QError::Unsupported`] for a charged solute on a grid coarser than
/// [`SCCS_ION_SPACING`].
#[allow(
    clippy::too_many_lines,
    reason = "the stray controls, the preset and parameters, the box and the ion rule, in order"
)]
fn resolve_sccs(spec: &JobSpec) -> Result<SccsModel> {
    let method = &spec.method;
    refuse_stray_smd(spec)?;
    for (field, present) in [
        ("method.dielectric", method.dielectric.is_some()),
        ("method.cavity", method.cavity.is_some()),
        ("method.solvent_name", method.solvent_name.is_some()),
        (
            "method.optical_dielectric",
            method.optical_dielectric.is_some(),
        ),
    ] {
        if present {
            return Err(invalid(
                field,
                format!(
                    "{field} is read by a C-PCM, COSMO or SMD job; the SCCS continuum takes its \
                     permittivity in {SCCS_FIELD}.permittivity and builds no cavity of spheres. \
                     Drop it"
                ),
            ));
        }
    }
    let block = method.continuum.clone().unwrap_or_default();
    let others = ContinuumSpec {
        sccs: None,
        ..block.clone()
    };
    if others != ContinuumSpec::default() {
        return Err(invalid(
            "method.continuum",
            format!(
                "the members of method.continuum other than sccs are controls of a C-PCM, \
                 COSMO or SMD surface (solver, krylov, potentials, ief_diagonal, elements, outlying, \
                 certificate, conductor, correction); none applies to the SCCS continuum. \
                 Drop them beside {SCCS_FIELD}"
            ),
        ));
    }
    let given = block.sccs.unwrap_or_default();
    let field = |member: &str| format!("{SCCS_FIELD}.{member}");
    let preset_name = given.preset.as_deref().unwrap_or(SCCS_PRESETS[0].0);
    let (preset, base) = SCCS_PRESETS
        .iter()
        .find(|(name, _)| *name == preset_name)
        .copied()
        .ok_or_else(|| {
            invalid(
                &field("preset"),
                format!("unknown preset {preset_name:?}; expected \"water\" or \"electrostatic\""),
            )
        })?;
    let permittivity = given.permittivity.unwrap_or(base[0]);
    let rho_min = given.rho_min.unwrap_or(base[1]);
    let rho_max = given.rho_max.unwrap_or(base[2]);
    let tension = given.surface_tension_dyn_cm.unwrap_or(base[3]);
    let pressure = given.pressure_gpa.unwrap_or(base[4]);
    let parameters = sccs::Parameters {
        permittivity,
        rho_min,
        rho_max,
        surface_tension: tension * sccs::HARTREE_PER_BOHR2_PER_DYN_CM,
        pressure: pressure * sccs::HARTREE_PER_BOHR3_PER_GPA,
        surface_delta: sccs::DEFAULT_SURFACE_DELTA,
    };
    parameters.check().map_err(|error| match error {
        QError::InvalidInput { message, .. } => invalid(
            &field("permittivity"),
            format!(
                "{message} (permittivity {permittivity}, rho_min {rho_min}, rho_max {rho_max}, \
                 surface tension {tension} dyn/cm, pressure {pressure} GPa)"
            ),
        ),
        other => other,
    })?;
    let mut settings = sccs::Settings::new(parameters);
    let grid = given.grid.unwrap_or_default();
    let positive = |value: f64| value.is_finite() && value > 0.0;
    if let Some(spacing) = grid.spacing_bohr {
        if !positive(spacing) {
            return Err(invalid(
                &field("grid.spacing_bohr"),
                format!("the grid spacing must be positive and finite, in Bohr, got {spacing}"),
            ));
        }
        settings.spacing = spacing;
    }
    if let Some(margin) = grid.margin_bohr {
        if !positive(margin) {
            return Err(invalid(
                &field("grid.margin_bohr"),
                format!("the box margin must be positive and finite, in Bohr, got {margin}"),
            ));
        }
        settings.margin = margin;
    }
    if let Some(tolerance) = given.tolerance {
        if !positive(tolerance) {
            return Err(invalid(
                &field("tolerance"),
                format!(
                    "the Poisson tolerance must be positive and finite, in Hartree, got {tolerance}"
                ),
            ));
        }
        settings.tolerance = tolerance;
    }
    if spec.mol.charge != 0 && settings.spacing > SCCS_ION_SPACING {
        return Err(refuse(
            format!(
                "{SCCS_FIELD} for a charged solute (mol.charge = {}) on a grid of spacing {} Bohr",
                spec.mol.charge, settings.spacing
            ),
            "an ion's switching layer is thinner than a neutral molecule's and is not resolved \
             above 0.15 Bohr (the library's measurement); set \
             method.continuum.sccs.grid.spacing_bohr to 0.15 or less",
        ));
    }
    Ok(SccsModel {
        settings,
        preset,
        surface_tension_dyn_cm: tension,
        pressure_gpa: pressure,
    })
}

/// The canonical `method.continuum` block of an SCCS job: every member
/// spelled out.
fn sccs_block(model: &SccsModel) -> ContinuumSpec {
    let settings = &model.settings;
    let parameters = &settings.parameters;
    ContinuumSpec {
        sccs: Some(SccsContinuumSpec {
            preset: Some(model.preset.to_owned()),
            permittivity: Some(parameters.permittivity),
            rho_min: Some(parameters.rho_min),
            rho_max: Some(parameters.rho_max),
            surface_tension_dyn_cm: Some(model.surface_tension_dyn_cm),
            pressure_gpa: Some(model.pressure_gpa),
            grid: Some(SccsGridSpec {
                spacing_bohr: Some(settings.spacing),
                margin_bohr: Some(settings.margin),
            }),
            tolerance: Some(settings.tolerance),
        }),
        ..ContinuumSpec::default()
    }
}

/// Points of the SCCS box around `mol` along each axis, as
/// `qemicore_solv::sccs::free_space::Grid::around` sizes it.
fn sccs_dims(mol: &Molecule, settings: &sccs::Settings) -> [usize; 3] {
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for atom in &mol.atoms {
        let p = [atom.position.x, atom.position.y, atom.position.z];
        for a in 0..3 {
            low[a] = low[a].min(p[a]);
            high[a] = high[a].max(p[a]);
        }
    }
    std::array::from_fn(|a| {
        let extent = high[a] - low[a] + 2.0 * settings.margin;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a positive, finite count of grid steps, as the library computes it"
        )]
        let steps = (extent / settings.spacing).ceil() as usize + 1;
        qemicore_solv::sccs::free_space::smooth_at_least(
            steps.max(qemicore_solv::sccs::free_space::MIN_POINTS),
        )
    })
}

/// Which model a job's continuum controls are resolved for.
#[derive(Clone, Copy)]
enum Kind<'a> {
    /// C-PCM or COSMO.
    Continuum,
    /// SMD.
    Smd(&'a SmdModel),
}

/// The optical dielectric constant of an excitation job in a C-PCM or COSMO
/// continuum: given, or the named solvent's `n²`; refused on every other job.
fn resolve_optical(spec: &JobSpec, continuum: &Continuum) -> Result<Option<(f64, &'static str)>> {
    let given = spec.method.optical_dielectric;
    if !crate::excitations::requested(spec) {
        if let Some(value) = given {
            return Err(invalid(
                "method.optical_dielectric",
                format!(
                    "an optical dielectric constant ({value}) is read by an excitation job \
                     (task.prop = \"excitations\") only; drop it"
                ),
            ));
        }
        return Ok(None);
    }
    let epsilon = continuum.settings.epsilon;
    let (value, source) = match (given, continuum.named) {
        (Some(value), _) => (value, "given"),
        (None, Some(name)) => {
            let (value, source) = solvents::lookup(name)?.optical_dielectric();
            (
                value,
                match source {
                    solvents::OpticalSource::RefractiveIndex298 => "solvent table: n(298 K)^2",
                    solvents::OpticalSource::RefractiveIndex293 => "solvent table: n(293 K)^2",
                },
            )
        }
        (None, None) => {
            return Err(invalid(
                "method.optical_dielectric",
                format!(
                    "an excitation job in a {} continuum needs the solvent's optical \
                     dielectric constant n^2, the fast polarisation a vertical excitation \
                     sees: give it as a number, or name the solvent (method.solvent_name), \
                     whose table gives it",
                    display_model(continuum.settings.screening)
                ),
            ));
        }
    };
    if !(value.is_finite() && value >= 1.0 && value <= epsilon) {
        return Err(invalid(
            "method.optical_dielectric",
            format!(
                "the optical dielectric constant must be finite, at least 1 and at most the \
                 static one ({epsilon}); got {value}"
            ),
        ));
    }
    Ok(Some((value, source)))
}

/// One spelling of a control, from its table.
fn spelled<T: Copy>(field: &str, given: &str, table: &[(&str, T)]) -> Result<T> {
    let wanted = given.trim().to_ascii_lowercase().replace('-', "_");
    table
        .iter()
        .find(|(name, _)| *name == wanted)
        .map(|(_, value)| *value)
        .ok_or_else(|| {
            invalid(
                field,
                format!(
                    "unknown value {given:?}; expected {}",
                    table
                        .iter()
                        .map(|(name, _)| format!("{name:?}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )
        })
}

/// The iterative solver's settings a block gives, validated.
fn krylov_settings(given: Option<&KrylovSpec>) -> Result<KrylovSettings> {
    let defaults = KrylovSettings::default();
    let settings = KrylovSettings {
        tolerance: given
            .and_then(|k| k.tolerance)
            .unwrap_or(defaults.tolerance),
        max_iterations: given
            .and_then(|k| k.max_iterations)
            .map_or(defaults.max_iterations, |n| n as usize),
        restart: given
            .and_then(|k| k.restart)
            .map_or(defaults.restart, |n| n as usize),
    };
    settings.validate().map_err(|error| match error {
        QError::InvalidInput { field, message } => invalid(
            &format!(
                "method.continuum.krylov.{}",
                field.rsplit('.').next().unwrap_or(&field)
            ),
            message,
        ),
        other => other,
    })?;
    Ok(settings)
}

/// The continuum controls a job's `method.continuum` block asks for,
/// validated against the model and the property.
///
/// # Errors
/// [`QError::InvalidInput`] naming the member for an unknown spelling or an
/// out-of-range number; [`QError::Unsupported`] naming the member for a
/// control the model or the property cannot take.
#[allow(
    clippy::too_many_lines,
    reason = "one arm per control, each with its own refusals, in the block's order"
)]
fn resolve_controls(spec: &JobSpec, kind: Kind<'_>) -> Result<Controls> {
    let Some(block) = spec.method.continuum.as_ref() else {
        return Ok(Controls::default());
    };
    let model_name = match kind {
        Kind::Continuum => "C-PCM or COSMO",
        Kind::Smd(_) => "SMD",
    };
    if block.sccs.is_some() {
        return Err(refuse(
            format!("{SCCS_FIELD} with {model_name} (method.solvent)"),
            "the SCCS continuum is a solvation model of its own, switched by the electron \
             density instead of a cavity of spheres; drop method.solvent (with its dielectric, \
             cavity and solvent controls) to run it, or drop method.continuum.sccs",
        ));
    }
    let mut controls = Controls::default();
    let solver = block
        .solver
        .as_deref()
        .map(|given| {
            spelled(
                "method.continuum.solver",
                given,
                &[("dense", 0_u8), ("automatic", 1), ("krylov", 2)],
            )
        })
        .transpose()?
        .unwrap_or(0);
    if solver == 0 {
        if block.krylov.is_some() {
            return Err(invalid(
                "method.continuum.krylov",
                "the iterative solver's settings are read with method.continuum.solver = \
                 \"automatic\" or \"krylov\"; the dense solver takes none"
                    .into(),
            ));
        }
    } else {
        let settings = krylov_settings(block.krylov.as_ref())?;
        controls.solver = if solver == 1 {
            SolverChoice::Automatic(settings)
        } else {
            SolverChoice::Krylov(settings)
        };
    }
    if let Some(given) = block.potentials.as_deref() {
        controls.potentials = spelled(
            "method.continuum.potentials",
            given,
            &[
                ("stored", PotentialStorage::Stored),
                ("direct", PotentialStorage::Direct),
            ],
        )?;
        if controls.potentials == PotentialStorage::Direct && spec.task.prop != "energy" {
            return Err(refuse(
                format!(
                    "method.continuum.potentials = \"direct\" with task.prop = {:?}",
                    spec.task.prop
                ),
                "the unstored potential integrals serve the two contractions of an SCF \
                 iteration; the derivative and response assemblies read the stored table. \
                 Drop it, or run the energy",
            ));
        }
    }
    if let Some(given) = block.ief_diagonal.as_deref() {
        controls.diagonal = spelled(
            "method.continuum.ief_diagonal",
            given,
            &[
                ("row_sum", ief::Diagonal::RowSum),
                ("self_field", ief::Diagonal::SelfField),
            ],
        )?;
        let ief = matches!(kind, Kind::Smd(m) if m.settings.electrostatics == smd::Electrostatics::Iefpcm);
        if controls.diagonal != ief::Diagonal::RowSum && !ief {
            return Err(refuse(
                format!(
                    "method.continuum.ief_diagonal = {given:?} with {model_name} electrostatics without IEF-PCM"
                ),
                "the diagonal is that of IEF-PCM's double layer, which only an SMD job with \
                 method.smd_electrostatics = \"iefpcm\" (the default) has; C-PCM and COSMO \
                 have none. Drop it",
            ));
        }
    }
    if let Some(given) = block.elements.as_deref() {
        controls.elements = spelled(
            "method.continuum.elements",
            given,
            &[
                ("refuse", ElementPolicy::Refuse),
                ("fallback", ElementPolicy::Fallback),
            ],
        )?;
        // Derivatives are admitted with the fallback: the gradient on
        // fallback radii is `Smd::gradient` on the radii the model was built
        // with, checked against central differences of `E_SCF + G_CDS` to
        // 1e-6 Hartree/Bohr (tests/tests/smd_fallback_gradient_jobs.rs).
        if controls.elements == ElementPolicy::Fallback && !matches!(kind, Kind::Smd(_)) {
            return Err(refuse(
                format!("method.continuum.elements = {given:?} with {model_name}"),
                "the element fallback is SMD's: C-PCM and COSMO have a van der Waals \
                 radius for every element through Kr and refuse the rest. Drop it",
            ));
        }
    }
    if let Some(given) = block.outlying.as_deref() {
        controls.outlying = spelled(
            "method.continuum.outlying",
            given,
            &[
                ("none", OutlyingCorrection::None),
                ("renormalise", OutlyingCorrection::Renormalise),
                ("renormalize", OutlyingCorrection::Renormalise),
            ],
        )?;
    }
    if let Some(given) = block.certificate.as_ref() {
        controls.certificate = Some(certificate_model(given)?);
        if controls.diagonal == ief::Diagonal::SelfField {
            return Err(refuse(
                "method.continuum.certificate with method.continuum.ief_diagonal = \"self_field\""
                    .into(),
                "the certificate differentiates the row-sum IEF-PCM response; with the \
                 self-field diagonal its derivatives would be of another model. Drop one",
            ));
        }
    }
    if let Some(given) = block.conductor.as_ref() {
        if !matches!(kind, Kind::Continuum) {
            return Err(refuse(
                format!("method.continuum.conductor with {model_name}"),
                "the conductor surface and its sigma-profile are built on the scaled van der \
                 Waals cavity of a C-PCM or COSMO job (the COSMO-RS input); set \
                 method.solvent = \"cosmo\" or \"cpcm\"",
            ));
        }
        controls.conductor = Some(conductor_controls(given)?);
        if let Some(cosmosac) = given.cosmosac.as_ref() {
            crate::cosmosac::resolve(spec, cosmosac)?;
        }
    }
    if let Some(given) = block.correction.as_ref() {
        crate::solvation_correction::resolve_model(given)?;
        if !matches!(kind, Kind::Smd(_)) {
            return Err(refuse(
                format!("method.continuum.correction with {model_name}"),
                "the residual correction is of an SMD hydration free energy; set \
                 method.solvent = \"smd\" and method.smd_solvent = \"water\"",
            ));
        }
        controls.correction = true;
    }
    if controls.potentials == PotentialStorage::Direct {
        let beside = [
            (controls.certificate.is_some(), "certificate"),
            (controls.conductor.is_some(), "conductor"),
            (controls.outlying != OutlyingCorrection::None, "outlying"),
            (controls.correction, "correction"),
            (
                controls.elements == ElementPolicy::Fallback,
                "elements = \"fallback\"",
            ),
        ];
        if let Some((_, member)) = beside.iter().find(|(set, _)| *set) {
            return Err(refuse(
                format!("method.continuum.potentials = \"direct\" with method.continuum.{member}"),
                "the analyses after the field and the explicit-radius SMD entry point build \
                 the stored table; drop one of the two",
            ));
        }
        if matches!(kind, Kind::Smd(model) if model.table == smd::RadiusTable::Smd18) {
            return Err(refuse(
                "method.continuum.potentials = \"direct\" with method.smd_radii = \"smd18\"".into(),
                "SMD18's radii are built by the explicit-radius SMD entry point, which \
                 stores the table; drop one of the two",
            ));
        }
    }
    if let Kind::Smd(model) = kind {
        let options =
            controls.solver != SolverChoice::Dense || controls.diagonal != ief::Diagonal::RowSum;
        if options && controls.elements == ElementPolicy::Fallback {
            return Err(refuse(
                "method.continuum.solver or ief_diagonal with method.continuum.elements = \"fallback\"".into(),
                "the fallback radii are built by the explicit-radius SMD entry point, which \
                 takes the dense row-sum response only; drop the solver or diagonal control",
            ));
        }
        if model.table == smd::RadiusTable::Smd18 {
            refuse_smd18(&controls)?;
        }
        if controls.correction {
            crate::solvation_correction::admit(
                spec,
                &SmdModel {
                    controls,
                    ..model.clone()
                },
            )?;
        }
    }
    Ok(controls)
}

/// What SMD18's radii cannot be combined with: the solver options (the
/// explicit-radius entry point takes the dense row-sum response only).
/// Derivatives and the certificate run on SMD18's own radii
/// (`Smd::gradient` reads the CDS radii the model was built with;
/// `sensitivity::Model::SmdTable` differentiates the table's).
fn refuse_smd18(controls: &Controls) -> Result<()> {
    if controls.solver != SolverChoice::Dense || controls.diagonal != ief::Diagonal::RowSum {
        return Err(refuse(
            "method.smd_radii = \"smd18\" with method.continuum.solver or ief_diagonal".into(),
            "SMD18's radii are built by the explicit-radius SMD entry point, which takes \
             the dense row-sum response only; drop the solver or diagonal control",
        ));
    }
    Ok(())
}

/// The certificate's uncertainty model a block gives.
fn certificate_model(given: &SolvationCertificateSpec) -> Result<sensitivity::UncertaintyModel> {
    let defaults = sensitivity::UncertaintyModel::default();
    let model = sensitivity::UncertaintyModel {
        relative_sigma: given.relative_sigma.unwrap_or(defaults.relative_sigma),
        fallback_relative_sigma: given
            .fallback_relative_sigma
            .unwrap_or(defaults.fallback_relative_sigma),
        grouping: given
            .grouping
            .as_deref()
            .map(|g| {
                spelled(
                    "method.continuum.certificate.grouping",
                    g,
                    &[
                        ("per_element", sensitivity::Grouping::PerElement),
                        ("per_atom", sensitivity::Grouping::PerAtom),
                    ],
                )
            })
            .transpose()?
            .unwrap_or(defaults.grouping),
        secant_check: given.secant_check.unwrap_or(defaults.secant_check),
    };
    for (field, value) in [
        ("relative_sigma", model.relative_sigma),
        ("fallback_relative_sigma", model.fallback_relative_sigma),
    ] {
        if !(value.is_finite() && (0.0..1.0).contains(&value)) {
            return Err(invalid(
                &format!("method.continuum.certificate.{field}"),
                format!("a relative uncertainty is finite and in [0, 1); got {value}"),
            ));
        }
    }
    Ok(model)
}

/// The conductor surface's controls a block gives.
fn conductor_controls(given: &ConductorSpec) -> Result<ConductorControls> {
    let averaging_radius = given
        .averaging_radius
        .unwrap_or(conductor::KLAMT_AVERAGING_RADIUS);
    if !(averaging_radius.is_finite() && averaging_radius > 0.0) {
        return Err(invalid(
            "method.continuum.conductor.averaging_radius",
            format!(
                "the averaging radius is positive and finite, in Angstrom; got {averaging_radius}"
            ),
        ));
    }
    Ok(ConductorControls {
        averaging_radius,
        export: given.export_cosmo.unwrap_or(false),
    })
}

/// The canonical `method.continuum` block of resolved controls: every
/// member at its default dropped, and `None` for a block of defaults.
fn continuum_block(controls: &Controls) -> Option<ContinuumSpec> {
    let block = ContinuumSpec {
        solver: (controls.solver != SolverChoice::Dense).then(|| controls.solver.name().into()),
        krylov: controls.solver.settings().map(|k| KrylovSpec {
            tolerance: Some(k.tolerance),
            max_iterations: Some(u32::try_from(k.max_iterations).unwrap_or(u32::MAX)),
            restart: Some(u32::try_from(k.restart).unwrap_or(u32::MAX)),
        }),
        potentials: (controls.potentials == PotentialStorage::Direct).then(|| "direct".into()),
        ief_diagonal: (controls.diagonal == ief::Diagonal::SelfField).then(|| "self_field".into()),
        elements: (controls.elements == ElementPolicy::Fallback).then(|| "fallback".into()),
        outlying: (controls.outlying == OutlyingCorrection::Renormalise)
            .then(|| "renormalise".into()),
        certificate: controls.certificate.map(|m| SolvationCertificateSpec {
            relative_sigma: Some(m.relative_sigma),
            fallback_relative_sigma: Some(m.fallback_relative_sigma),
            grouping: Some(grouping_name(m.grouping).into()),
            secant_check: Some(m.secant_check),
        }),
        conductor: controls.conductor.map(|c| ConductorSpec {
            averaging_radius: Some(c.averaging_radius),
            export_cosmo: Some(c.export),
            cosmosac: None,
        }),
        correction: controls
            .correction
            .then(crate::solvation_correction::canonical),
        sccs: None,
    };
    (block != ContinuumSpec::default()).then_some(block)
}

/// [`continuum_block`] for the job `spec` of a C-PCM or COSMO model, with
/// its COSMO-SAC block written back resolved (it is not a control of the
/// continuum, so the resolved controls do not carry it).
fn continuum_block_of(spec: &JobSpec, controls: &Controls) -> Option<ContinuumSpec> {
    let cosmosac = spec
        .method
        .continuum
        .as_ref()
        .and_then(|c| c.conductor.as_ref())
        .and_then(|c| c.cosmosac.as_ref())
        .and_then(|given| crate::cosmosac::resolve(spec, given).ok())
        .map(|resolved| crate::cosmosac::canonical(&resolved));
    let mut block = continuum_block(controls);
    if let Some(conductor) = block.as_mut().and_then(|b| b.conductor.as_mut()) {
        conductor.cosmosac = cosmosac;
    }
    block
}

/// The canonical form of a continuum block given beside a C-PCM or COSMO
/// model elsewhere than in `method` (an answer's `solvation_model`): what
/// the block resolves to on an energy job in that model, defaults dropped.
/// `None` for a block of defaults, and for one that does not resolve, which
/// the jobs it is copied into refuse in their own words.
pub(crate) fn canonical_continuum(
    model: &str,
    dielectric: f64,
    given: &ContinuumSpec,
) -> Option<ContinuumSpec> {
    let mut job = JobSpec::from_json(r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"}}"#).ok()?;
    model.clone_into(&mut job.method.solvent);
    job.method.dielectric = Some(dielectric);
    job.method.continuum = Some(given.clone());
    match resolve(&job) {
        Ok(Some(Environment::Solvent(continuum))) => continuum_block_of(&job, &continuum.controls),
        _ => Some(given.clone()),
    }
}

fn grouping_name(grouping: sensitivity::Grouping) -> &'static str {
    match grouping {
        sensitivity::Grouping::PerElement => "per_element",
        sensitivity::Grouping::PerAtom => "per_atom",
    }
}

/// The door every request that names an environment goes through before it
/// is routed.
///
/// A job that names none passes untouched. One that does has its own
/// controls validated and is then refused for everything this build does not
/// compute in an environment, so the refusal names the model whichever route
/// the rest of the request would otherwise have taken.
///
/// # Errors
/// As [`resolve`], and [`QError::Unsupported`] naming the model and the part
/// of the request that cannot be combined with it.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    admit(spec).map(|_| ())
}

/// [`validate_request`], returning the environment the job resolved to.
///
/// # Errors
/// As [`validate_request`].
pub(crate) fn admit(spec: &JobSpec) -> Result<Option<Environment>> {
    if !requested(spec) {
        return Ok(None);
    }
    let Some(environment) = resolve(spec)? else {
        return Ok(None);
    };
    let name = environment.name();
    refuse_other_hamiltonians(spec, &name)?;
    refuse_other_methods(spec, &name)?;
    refuse_other_properties(spec, &environment, &name)?;
    refuse_other_tasks(spec, &name)?;
    refuse_engine_options(spec, &name)?;
    Ok(Some(environment))
}

/// A cell, a retained interaction, an effective core potential or an X2C
/// Hamiltonian: each is a route of its own that carries no environment term.
fn refuse_other_hamiltonians(spec: &JobSpec, name: &str) -> Result<()> {
    const HINT: &str = "an environment model is wired into the all-electron, \
        non-relativistic molecular self-consistent field only; that route carries no \
        environment term. Drop the environment, or run the molecular HF or Kohn-Sham job";
    if crate::periodic::requested(spec) {
        return Err(refuse(
            format!("{name} with a periodic cell or a crystal format"),
            "an environment model is wired into the all-electron, non-relativistic molecular \
             self-consistent field only; neither the point-charge sums nor the plane-wave \
             engine (method.method = \"PW-DFT\") of the periodic route carries an environment \
             term. Drop the environment, or run the molecular HF or Kohn-Sham job",
        ));
    }
    if crate::interaction::requested(spec) {
        return Err(refuse(
            format!("{name} with a retained interaction (engine.interaction)"),
            HINT,
        ));
    }
    if spec.method.ecp.is_some() || crate::ecp::requested(spec) {
        return Err(refuse(
            format!("{name} with an effective core potential"),
            HINT,
        ));
    }
    if spec.method.nuclei.is_some() || crate::x2c::requested(spec) {
        return Err(refuse(
            format!("{name} with an X2C Hamiltonian or an explicit nuclear model"),
            HINT,
        ));
    }
    Ok(())
}

/// A correlated method, or ROHF. Any other method name is left to the
/// executor, which lists the ones this build has.
fn refuse_other_methods(spec: &JobSpec, name: &str) -> Result<()> {
    let method = spec.method.method.trim().to_ascii_uppercase();
    match method.as_str() {
        // MP2 reads the reference's orbitals and orbital energies and nothing
        // else, so on a reference converged in the environment it is the PTE
        // scheme: the correlation energy of the solvated (or embedded)
        // orbitals with the reference's field held fixed. An energy only: no
        // derivative of that energy is assembled.
        "MP2" if spec.task.prop == "energy" => Ok(()),
        "MP2" => Err(refuse(
            format!("{name} with MP2 and task.prop = {:?}", spec.task.prop),
            "MP2 in an environment is a single-point energy: the correlation energy of the \
             orbitals converged in the environment, with the reference's reaction field or \
             embedding held fixed (the PTE scheme). No gradient of that energy is assembled. \
             Ask for the energy, or run the derivative at the HF or Kohn-Sham level",
        )),
        // Coupled cluster takes the reference's field into its one-electron
        // Hamiltonian (`coupled_cluster::ReferenceField`), the same PTE
        // scheme; its own door says which jobs.
        _ if crate::coupled_cluster::requested(spec).is_some() => {
            crate::coupled_cluster::admit_environment(spec, name)
        }
        // The restricted open-shell driver takes the environment's term into
        // its two spin operators (`qemicore_scf::rohf::run_with_contribution`)
        // and converges the energy. Its gradient and response are assembled
        // for the gas-phase Hartree-Fock operator and are not offered here.
        "ROHF" if spec.task.prop == "energy" => Ok(()),
        "ROHF" => Err(refuse(
            format!("{name} with ROHF and task.prop = {:?}", spec.task.prop),
            "a restricted open-shell reference in an environment is a single-point energy: \
             its gradient and response are assembled for the gas-phase operator. Ask for the \
             energy, or run the open shell as UHF, which has the derivatives",
        )),
        _ => Ok(()),
    }
}

/// Anything but the energy, a gradient and an optimisation on it (and the
/// Hessian of gradients and, in a C-PCM or COSMO continuum, excitations);
/// and for the derivatives, a range-separated functional and a numerical
/// gradient.
fn refuse_other_properties(spec: &JobSpec, environment: &Environment, name: &str) -> Result<()> {
    let prop = spec.task.prop.as_str();
    if prop == "energy" {
        return Ok(());
    }
    if matches!(environment, Environment::Sccs(_)) {
        return Err(refuse(
            format!("{name} with task.prop = {prop:?}"),
            "the molecular SCCS continuum has no nuclear gradient, response or excited-state \
             kernel here: its density derivative is the Fock matrix, and the derivative of \
             the box quadrature and the dielectric switch with respect to the nuclei is not \
             implemented. Ask for task.prop = \"energy\", or use C-PCM, COSMO or SMD for \
             derivatives",
        ));
    }
    if crate::excitations::requested(spec) {
        return match environment {
            Environment::Solvent(_) => Ok(()),
            _ => Err(refuse(
                format!("{name} with task.prop = {prop:?}"),
                "excited states in an environment are computed in a C-PCM or COSMO \
                 continuum, with the nonequilibrium optical response \
                 (qemicore_solv::nonequilibrium); SMD's IEF-PCM response and external charges \
                 have no excited-state kernel here. Set method.solvent = \"cpcm\" or \
                 \"cosmo\"",
            )),
        };
    }
    let hessian = crate::numerical_derivatives::HESSIAN_PROPERTIES.contains(&prop);
    if !PROPERTIES.contains(&prop) && !hessian {
        return Err(refuse(
            format!("{name} with task.prop = {prop:?}"),
            "task.prop = \"energy\", \"gradient\", \"optimize\" and — through a Hessian \
             of central differences of the analytic environment gradient — \"frequencies\", \
             \"saddle\" and \"irc\", are implemented in an environment, and \
             \"excitations\" in a C-PCM or COSMO continuum. No other derivative, response or \
             resource path carries the environment term: an elastic band, an anharmonic \
             analysis or a polarizability job would differentiate the gas-phase energy under \
             the environment's label, and a resource or dynamics estimate is made for the \
             gas-phase Hamiltonian",
        ));
    }
    if hessian {
        let engine = &spec.engine;
        let asked = if engine.hessian_response.as_deref() == Some("analytic") {
            Some("an analytic Hessian (engine.hessian_response = \"analytic\")")
        } else if engine.ir_response.is_some() || engine.ir_step.is_some() {
            Some("IR intensities (engine.ir_response or engine.ir_step)")
        } else if engine.raman_step.is_some()
            || engine.raman_field.is_some()
            || engine.raman_intensity.is_some()
        {
            Some("Raman activities (engine.raman_*)")
        } else {
            None
        };
        if let Some(asked) = asked {
            return Err(refuse(
                format!("{name} with task.prop = {prop:?} and {asked}"),
                "the analytic Hessian and the dipole and polarizability derivatives are \
                 assembled without the environment term, so they would describe the \
                 gas-phase molecule under the environment's label. The frequencies, \
                 zero-point energy and thermochemistry run from central differences of the \
                 analytic environment gradient; drop the field",
            ));
        }
    }
    if crate::execute::select_functional(spec, &mut Vec::new())
        .ok()
        .flatten()
        .is_some_and(|(_, functional)| functional.range_separation().is_some())
    {
        return Err(refuse(
            format!(
                "{name} with task.prop = {prop:?} and a range-separated functional: a \
                 range-separated Kohn-Sham gradient in an environment"
            ),
            "the environment's Kohn-Sham gradient takes one fraction of exact exchange; a \
             range-separated hybrid has two exchange operators and is not assembled here. Use \
             a global hybrid, GGA or LDA, or ask for the energy",
        ));
    }
    if let Some(step) = spec.task.step {
        return Err(refuse(
            format!("{name} with a numerical gradient (task.step = {step:e})"),
            "the finite-difference driver differences the gas-phase energy, which would be \
             reported as the gradient in the environment; the analytic environment gradient \
             takes no step. Drop task.step",
        ));
    }
    Ok(())
}

/// The accuracy contract, fragment and active-space machinery, the one
/// density analysis that converges further fields of its own, and the one
/// orbital analysis that assumes the molecule's point group.
fn refuse_other_tasks(spec: &JobSpec, name: &str) -> Result<()> {
    let task = &spec.task;
    if task.target.is_some() || task.budget.is_some() {
        return Err(refuse(
            format!("{name} with the accuracy contract (task.target or task.budget)"),
            "the contract's ladder and its calibration are for gas-phase energies; \
             neither says anything about an energy in an environment. Pin \
             method.method and method.basis",
        ));
    }
    if spec.method.basis.contains('[') {
        return Err(refuse(
            format!("{name} with a basis-set ladder ({})", spec.method.basis),
            "the ladder's lower rungs run in the gas phase, so the extrapolation would \
             mix energies with and without the environment; name one basis set",
        ));
    }
    let asked = [
        ("task.counterpoise", task.counterpoise.is_some()),
        ("task.split_calibration", task.split_calibration.is_some()),
        ("task.active_space", task.active_space.is_some()),
        ("task.encoding", task.encoding.is_some()),
        ("task.spectral", task.spectral.is_some()),
        ("task.sparsity", task.sparsity.is_some()),
        ("task.dynamics", task.dynamics.is_some()),
        ("task.resp_ensemble", task.resp_ensemble.is_some()),
    ];
    if let Some((field, _)) = asked.iter().find(|(_, set)| *set) {
        return Err(refuse(
            format!("{name} with {field}"),
            "fragment, calibration, active-space and resource machinery, and the \
             conformer ensemble of a RESP fit, converge further self-consistent fields \
             of their own, and those run in the gas phase. Request it without the \
             environment",
        ));
    }
    if task.irreps {
        return Err(refuse(
            format!("{name} with task.irreps"),
            "orbitals are labelled by the molecule's point group, which the environment \
             does not have: the cavity's quadrature is fixed in the laboratory frame and \
             external charges sit where the caller put them, so the orbitals converged \
             in either need not transform as its irreducible representations. Request \
             the labels on the gas-phase job",
        ));
    }
    Ok(())
}

/// Engine options an environment job cannot honour: a stability analysis,
/// and a factorization of the gas-phase integrals.
fn refuse_engine_options(spec: &JobSpec, name: &str) -> Result<()> {
    if let Some(stability) = spec.engine.stability.as_ref() {
        // An unknown spelling is left to the resolver, which lists them.
        let declined = matches!(stability.mode.as_deref(), Some("check" | "follow") | None);
        if declined {
            return Err(refuse(
                format!(
                    "{name} with a stability analysis (engine.stability.mode = {})",
                    stability
                        .mode
                        .as_deref()
                        .map_or_else(|| "its default, \"check\"".to_owned(), |m| format!("{m:?}"))
                ),
                "the analysis is built from the Hartree-Fock kernel and the drivers \
                 decline it whenever another Fock term is present, so it would be \
                 accepted and not performed. Set engine.stability.mode = \"off\", which \
                 is what an environment job resolves to, or drop the block",
            ));
        }
    }
    // A coupled-cluster job reads the vectors as its two-electron integrals,
    // which no environment changes; the field is in its one-electron
    // Hamiltonian (`coupled_cluster::ReferenceField`).
    if let Some(threshold) = spec
        .engine
        .cholesky_threshold
        .filter(|_| crate::coupled_cluster::requested(spec).is_none())
    {
        return Err(refuse(
            format!(
                "{name} with a Cholesky factorization (engine.cholesky_threshold = \
                 {threshold:e})"
            ),
            "the factorization is of the gas-phase two-electron integrals, for a \
             quantum-side estimate that carries no environment term; request it without \
             the environment",
        ));
    }
    Ok(())
}

/// The stability settings an SCF in this environment runs with.
///
/// The drivers decline the analysis whenever a Fock contribution is present.
/// A job in an environment therefore resolves to `off`, and its identity says
/// so; one that asked for the analysis was refused at the door. A job with no
/// environment keeps what it resolved.
pub(crate) fn settle_stability(
    environment: Option<&Environment>,
    mut stability: qemicore_scf::stability::StabilitySettings,
) -> qemicore_scf::stability::StabilitySettings {
    if environment.is_some() {
        stability.mode = qemicore_scf::stability::StabilityMode::Off;
    }
    stability
}

/// Write the resolved environment into the canonical document.
///
/// The model's lower-case name, the dielectric constant as given, and both
/// cavity members; or the embedding's contract identifier and its unit in
/// lower case. Positions and charges are kept as written: the document is
/// what the caller said, and the unit says how to read it. Nothing is written
/// for a job with no environment, whose document is therefore untouched.
pub(crate) fn canonicalize(environment: Option<&Environment>, canonical: &mut JobSpec) {
    match environment {
        None => {}
        Some(Environment::Solvent(continuum)) => {
            let settings = &continuum.settings;
            settings
                .screening
                .name()
                .clone_into(&mut canonical.method.solvent);
            canonical.method.dielectric = Some(settings.epsilon);
            canonical.method.solvent_name = continuum.named.map(str::to_owned);
            canonical.method.optical_dielectric = continuum.optical.map(|(value, _)| value);
            canonical.method.cavity = Some(CavitySpec {
                radius_scale: Some(settings.cavity.radius_scale),
                frequency: Some(settings.cavity.frequency),
            });
            canonical.method.continuum = continuum_block_of(canonical, &continuum.controls);
        }
        Some(Environment::Smd(model)) => {
            let settings = &model.settings;
            "smd".clone_into(&mut canonical.method.solvent);
            match settings.solvent {
                smd::Solvent::Water { epsilon } => {
                    canonical.method.smd_solvent = Some("water".into());
                    canonical.method.dielectric = Some(epsilon);
                }
                smd::Solvent::Descriptors(_) => {
                    canonical.method.dielectric = None;
                    if let Some(name) = model.named {
                        canonical.method.smd_solvent = Some(name.to_owned());
                    }
                }
            }
            canonical.method.smd_electrostatics = Some(settings.electrostatics.name().to_owned());
            canonical.method.smd_radii =
                (model.table == smd::RadiusTable::Smd18).then(|| model.table.name().to_owned());
            canonical.method.cavity = Some(CavitySpec {
                radius_scale: None,
                frequency: Some(settings.frequency),
            });
            canonical.method.continuum = continuum_block(&model.controls);
        }
        Some(Environment::Sccs(model)) => {
            canonical.method.continuum = Some(sccs_block(model));
        }
        Some(Environment::Embedding { .. }) => {
            if let Some(block) = canonical.embedding.as_mut() {
                block.schema = Some(embedding::CONTRACT_SCHEMA.to_owned());
                block.unit = block.unit.trim().to_ascii_lowercase();
            }
        }
    }
}

/// The level label of a job in an environment: the method part names it.
pub(crate) fn level(environment: Option<&Environment>, level: String) -> String {
    let Some(environment) = environment else {
        return level;
    };
    let suffix = environment.level_suffix();
    match level.rsplit_once('/') {
        Some((method, basis)) => format!("{method}+{suffix}/{basis}"),
        None => format!("{level}+{suffix}"),
    }
}

/// An environment prepared for one molecule in one basis: the Fock
/// contribution the field is converged with.
pub(crate) enum Term {
    /// The reaction field, with the continuum it was built from.
    Solvent(Box<Cpcm>, Box<Continuum>),
    /// SMD's reaction field, with its CDS term, and the model it was built
    /// from.
    Smd(Box<Smd>, Box<SmdModel>),
    /// The SCCS continuum, and the model it was built from.
    Sccs(Box<sccs::Continuum>, Box<SccsModel>),
    /// The embedding.
    Embedding(Box<Embedding>),
}

/// What a continuum's opt-in controls add to its report for a converged
/// density.
#[derive(Debug, Clone, Default)]
pub(crate) struct Extras {
    /// The surface solver and its solve at the converged density.
    pub(crate) solver: Option<SurfaceSolverInfo>,
    /// The solvation certificate.
    pub(crate) certificate: Option<SolvationCertificateInfo>,
    /// The outlying-charge correction.
    pub(crate) outlying: Option<OutlyingChargeInfo>,
    /// Atoms on SMD's fallback radii.
    pub(crate) fallback_atoms: Vec<usize>,
}

/// What an environment reports for a converged density.
pub(crate) enum Report {
    /// The state of the reaction field, and the continuum.
    Solvent(cpcm::Solvation, Box<Continuum>, Box<Extras>),
    /// The state of SMD's reaction field, and its CDS term.
    Smd(Box<smd::SmdReport>, Box<Extras>),
    /// The SCCS decomposition, the model and its box.
    Sccs(Box<sccs::Report>, Box<SccsModel>, [usize; 3]),
    /// The reply at the external charges.
    Embedding(EmbeddingResponse, f64),
}

/// SMD's per-atom radii (Coulomb, CDS; Bohr) under the model's table and
/// element policy, or `None` where SMD's own entry point builds them.
fn smd_explicit_radii(mol: &Molecule, model: &SmdModel) -> Result<Option<Vec<radii::AtomRadii>>> {
    if model.table == smd::RadiusTable::Smd2009 && model.controls.elements == ElementPolicy::Refuse
    {
        return Ok(None);
    }
    radii::smd_radii_in(
        mol,
        &model.settings.solvent,
        model.controls.elements,
        model.table,
    )
    .map(Some)
}

/// Build the environment's contribution.
///
/// A continuum with the default controls is built by the model's own entry
/// point ([`cpcm::run`], [`smd::run`]), bit for bit what it always was; a
/// chosen solver or diagonal by [`cpcm::run_with_solver`] or
/// [`smd::run_with_options`]; SMD18's radii by [`smd::run_with_table`];
/// the element fallback by [`smd::run_with_radii`] on
/// [`radii::smd_radii_in`].
///
/// # Errors
/// Everything those entry points and [`embedding::run`] return, unchanged:
/// an element with no vendored radius, a surface above the element ceiling,
/// a table that does not fit the memory budget, a charge on top of a
/// nucleus, cancellation.
pub(crate) fn prepare(
    ctx: &Ctx,
    environment: &Environment,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
) -> Result<Term> {
    match environment {
        Environment::Solvent(continuum) => {
            let field = match (continuum.controls.solver, continuum.controls.potentials) {
                (SolverChoice::Dense, PotentialStorage::Stored) => {
                    cpcm::run(ctx, mol, basis, engine, continuum.settings)?
                }
                (choice, storage) => cpcm::run_with_storage(
                    ctx,
                    mol,
                    basis,
                    engine,
                    continuum.settings,
                    choice.solver(),
                    storage,
                )?,
            };
            Ok(Term::Solvent(Box::new(field), Box::new(continuum.clone())))
        }
        Environment::Smd(model) => {
            let built = if model.controls.elements == ElementPolicy::Fallback {
                let radii = smd_explicit_radii(mol, model)?.unwrap_or_default();
                let coulomb: Vec<f64> = radii.iter().map(|r| r.coulomb).collect();
                let cds: Vec<f64> = radii.iter().map(|r| r.cds).collect();
                smd::run_with_radii(ctx, mol, basis, engine, model.settings, &coulomb, &cds)?
            } else if model.table == smd::RadiusTable::Smd18 {
                smd::run_with_table(ctx, mol, basis, engine, model.settings, model.table)?
            } else {
                smd::run_with_storage(
                    ctx,
                    mol,
                    basis,
                    engine,
                    model.settings,
                    ief::Options {
                        solver: model.controls.solver.solver(),
                        diagonal: model.controls.diagonal,
                    },
                    model.controls.potentials,
                )?
            };
            Ok(Term::Smd(Box::new(built), Box::new(model.clone())))
        }
        Environment::Sccs(model) => {
            sccs_box(mol, model)?;
            Ok(Term::Sccs(
                Box::new(sccs::run(ctx, mol, basis, model.settings)?),
                Box::new(model.clone()),
            ))
        }
        Environment::Embedding {
            charges,
            exponents: None,
        } => Ok(Term::Embedding(Box::new(embedding::run(
            ctx, mol, basis, engine, charges,
        )?))),
        Environment::Embedding {
            charges,
            exponents: Some(exponents),
        } => Ok(Term::Embedding(Box::new(embedding::run_gaussian(
            ctx, mol, basis, charges, exponents,
        )?))),
    }
}

/// The field of one geometry, converged in its environment.
enum Field {
    Restricted(qemicore_scf::rhf::RhfResult),
    Unrestricted(qemicore_scf::uhf::UhfResult),
}

impl Field {
    /// Converge the field under `contribution`: from the configured guess,
    /// or from `start`, the occupied orbitals a nearby geometry converged to
    /// in the same environment (the guided driver: Löwdin-orthonormalized in
    /// this geometry's metric, held to the never-worse check, the configured
    /// guess when they fail it or the field from them does not converge).
    #[allow(
        clippy::too_many_arguments,
        reason = "the SCF drivers' arguments and the start"
    )]
    fn converge(
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        engine: &dyn IntegralEngine,
        settings: qemicore_scf::ScfSettings,
        unrestricted: bool,
        contribution: &dyn FockContribution,
        start: Option<&ReferenceOrbitals>,
    ) -> Result<Self> {
        use qemicore_scf::guess::guided;
        // A fitted closed-shell field keeps its fit for the gradient
        // assembled from it (`ScfSettings::keep_fit`); what is kept changes
        // no number of the field.
        let settings = qemicore_scf::ScfSettings {
            keep_fit: true,
            ..settings
        };
        Ok(match (unrestricted, start) {
            (false, None) => Self::Restricted(qemicore_scf::rhf::run_with(
                ctx,
                mol,
                basis,
                engine,
                settings,
                Some(contribution),
            )?),
            (false, Some(provider)) => {
                // The carried orbitals are near the solution: the warm-up
                // starts at its corrected stage, as the gas-phase seeded
                // gradient's does (`execute::restricted_reference`).
                let settings = qemicore_scf::ScfSettings {
                    carried_start: true,
                    ..settings
                };
                Self::Restricted(
                    guided::rhf(
                        ctx,
                        mol,
                        basis,
                        engine,
                        settings,
                        Some(contribution),
                        provider,
                    )?
                    .result,
                )
            }
            (true, None) => Self::Unrestricted(qemicore_scf::uhf::run_with(
                ctx,
                mol,
                basis,
                engine,
                settings,
                Some(contribution),
            )?),
            (true, Some(provider)) => Self::Unrestricted(
                guided::uhf(
                    ctx,
                    mol,
                    basis,
                    engine,
                    settings,
                    Some(contribution),
                    provider,
                )?
                .result,
            ),
        })
    }

    fn energy(&self) -> f64 {
        match self {
            Self::Restricted(found) => found.energy_total,
            Self::Unrestricted(found) => found.energy_total,
        }
    }

    fn reference(&self) -> solv_gradient::Reference<'_> {
        match self {
            Self::Restricted(found) => solv_gradient::Reference::Restricted(found),
            Self::Unrestricted(found) => solv_gradient::Reference::Unrestricted(found),
        }
    }

    /// The occupied orbitals, to start a nearby geometry's field from.
    fn orbitals(&self) -> Result<ReferenceOrbitals> {
        match self {
            Self::Restricted(found) => {
                ReferenceOrbitals::restricted(&found.coefficients, found.n_occupied)
            }
            Self::Unrestricted(found) => ReferenceOrbitals::unrestricted(
                (&found.alpha.coefficients, found.alpha.n_occupied),
                (&found.beta.coefficients, found.beta.n_occupied),
            ),
        }
    }
}

/// The sum a Kohn–Sham field in `term` converges under, `None` for
/// Hartree–Fock, whose field takes the term alone.
///
/// A reaction field of surface charges costs a contraction beside the
/// functional's quadrature, so the functional's warm-up is the sum's, as it
/// is for the single point (`execute::run_resolved`): without it every
/// iteration of every geometry's field runs the functional on its full grid.
/// Not point charges', left as they were.
fn summed<'a>(
    term: &'a Term,
    xc: Option<&'a qemicore_dft::contribution::XcContribution>,
) -> Result<Option<qemicore_solv::sum::Sum<'a>>> {
    let cheap = matches!(term, Term::Solvent(..) | Term::Smd(..));
    xc.map(|x| {
        qemicore_solv::sum::Sum::new(vec![x as &dyn FockContribution, term.contribution()])
            .map(|sum| if cheap { sum.forwarding_warmup() } else { sum })
    })
    .transpose()
}

/// The occupied orbitals of the field converged in `environment` at `mol`,
/// from the configured guess: what the displaced fields of a seeded Hessian
/// start from (`engine.hessian.seeded`, [`gradient_from`]).
///
/// # Errors
/// As [`prepare`] and the SCF drivers.
#[allow(
    clippy::too_many_arguments,
    reason = "the resolved job's pieces, as the gradient driver holds them"
)]
pub(crate) fn orbitals(
    ctx: &Ctx,
    environment: &Environment,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: qemicore_scf::ScfSettings,
    unrestricted: bool,
    xc: Option<&qemicore_dft::contribution::XcContribution>,
) -> Result<ReferenceOrbitals> {
    let term = prepare(ctx, environment, mol, basis, engine)?;
    let sum = summed(&term, xc)?;
    let contribution: &dyn FockContribution = match sum.as_ref() {
        Some(sum) => sum,
        None => term.contribution(),
    };
    Field::converge(
        ctx,
        mol,
        basis,
        engine,
        settings,
        unrestricted,
        contribution,
        None,
    )?
    .orbitals()
}

/// The analytic nuclear gradient of an SCF energy in `environment` at the
/// geometry `mol`: the environment term built for this geometry and basis
/// ([`prepare`]), the reference converged with it — summed with the
/// exchange-correlation term `xc` for a Kohn–Sham reference — and
/// [`qemicore_solv::gradient::run`] (Hartree–Fock) or
/// [`qemicore_solv::gradient::run_kohn_sham`] (with `xc`'s own gradient, on
/// the grid the field was converged on). Returns the energy in the
/// environment beside the gradient, and the field's occupied orbitals.
///
/// The field starts from the configured guess, or from `start` — the
/// occupied orbitals a nearby geometry converged to in the same environment
/// — when there are some (a seeded Hessian's displaced fields,
/// `engine.hessian.seeded`). The environment term is rebuilt at `mol` either
/// way; only the SCF's starting point differs, so the converged state is the
/// term's own to the convergence threshold and the path to it is shorter.
///
/// # Errors
/// As [`prepare`], the SCF drivers and the two gradient entry points.
#[allow(
    clippy::too_many_arguments,
    reason = "the resolved job's pieces, as the gradient driver holds them"
)]
pub(crate) fn gradient_from(
    ctx: &Ctx,
    environment: &Environment,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: qemicore_scf::ScfSettings,
    unrestricted: bool,
    xc: Option<&qemicore_dft::contribution::XcContribution>,
    start: Option<&ReferenceOrbitals>,
) -> Result<(f64, EnvironmentGradient, ReferenceOrbitals)> {
    let term = prepare(ctx, environment, mol, basis, engine)?;
    let model = match &term {
        Term::Solvent(field, _) => solv_gradient::Environment::Continuum(field),
        Term::Embedding(charges) => solv_gradient::Environment::Charges(charges),
        Term::Smd(model, _) => solv_gradient::Environment::Smd(model),
        Term::Sccs(..) => {
            return Err(QError::Internal {
                location: "environment::gradient".into(),
                message: "an SCCS derivative job reached the gradient; \
                          `refuse_other_properties` refuses it"
                    .into(),
            });
        }
    };
    let sum = summed(&term, xc)?;
    let contribution: &dyn FockContribution = match sum.as_ref() {
        Some(sum) => sum,
        None => term.contribution(),
    };
    let derivative = |c: &Ctx,
                      alpha: &qemicore_tensor::dense::Matrix<f64>,
                      beta: &qemicore_tensor::dense::Matrix<f64>|
     -> Result<Vec<[f64; 3]>> {
        match xc {
            Some(x) => x.gradient(c, basis, alpha, beta),
            None => Err(QError::Internal {
                location: "environment::gradient".into(),
                message: "an exchange-correlation gradient was asked of a Hartree-Fock job".into(),
            }),
        }
    };
    let kohn_sham = xc.map(|x| solv_gradient::KohnSham {
        exact_exchange: x.exact_exchange(),
        exchange_correlation: &derivative,
    });
    let differentiate = |reference: solv_gradient::Reference<'_>| match kohn_sham {
        Some(functional) => {
            solv_gradient::run_kohn_sham(ctx, mol, basis, model, reference, functional)
        }
        None => solv_gradient::run(ctx, mol, basis, model, reference),
    };
    // SMD's gradient is that of the solvated SCF energy plus `G_CDS`
    // (`Smd::gradient`): the surface an SMD derivative job walks on is that
    // sum, so the energy beside the gradient is too.
    let cds = match &term {
        Term::Smd(model, _) => model.cds().energy,
        _ => 0.0,
    };
    let field = Field::converge(
        ctx,
        mol,
        basis,
        engine,
        settings,
        unrestricted,
        contribution,
        start,
    )?;
    let found = differentiate(field.reference())?;
    Ok((field.energy() + cds, found, field.orbitals()?))
}

impl Term {
    /// The term the SCF driver is handed.
    pub(crate) fn contribution(&self) -> &dyn FockContribution {
        match self {
            Self::Solvent(field, _) => field.as_ref(),
            Self::Smd(model, _) => model.as_ref(),
            Self::Sccs(continuum, _) => continuum.as_ref(),
            Self::Embedding(embedding) => embedding.as_ref(),
        }
    }

    /// The environment's state for a converged density, with what the
    /// continuum's opt-in controls add to it.
    ///
    /// # Errors
    /// As [`Cpcm::report`], [`Embedding::sites`],
    /// [`qemicore_solv::sensitivity::run`] and [`outlying::run`].
    #[allow(
        clippy::too_many_lines,
        reason = "one arm per environment, each with the controls it reports"
    )]
    pub(crate) fn report(
        &self,
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        density: &Density<'_>,
    ) -> Result<Report> {
        match self {
            Self::Solvent(field, continuum) => {
                let mut extras = Extras::default();
                let controls = &continuum.controls;
                if let Some(settings) = controls.solver.settings() {
                    extras.solver = Some(solver_info(
                        controls.solver,
                        settings,
                        field.field().is_iterative(),
                        field.solver_stats(ctx, density)?,
                    ));
                }
                let settings = continuum.settings;
                extras.certificate = controls
                    .certificate
                    .map(|uncertainty| {
                        certificate(
                            ctx,
                            mol,
                            basis,
                            density,
                            sensitivity::Model::Continuum(settings),
                            uncertainty,
                        )
                    })
                    .transpose()?;
                if controls.outlying == OutlyingCorrection::Renormalise {
                    let surface = cavity::run(ctx, mol, settings.cavity)?;
                    extras.outlying = Some(outlying_info(&outlying::run(
                        ctx,
                        mol,
                        basis,
                        density,
                        surface,
                        Response::Conductor {
                            screening: settings.screening,
                            epsilon: settings.epsilon,
                        },
                    )?));
                }
                Ok(Report::Solvent(
                    field.report(ctx, density)?,
                    continuum.clone(),
                    Box::new(extras),
                ))
            }
            Self::Smd(built, model) => {
                let mut extras = Extras::default();
                let controls = &model.controls;
                if let Some(settings) = controls.solver.settings() {
                    // Only an iterative solve reports statistics.
                    let stats = built.solver_stats(ctx, density)?;
                    extras.solver = Some(solver_info(
                        controls.solver,
                        settings,
                        stats.is_some(),
                        stats,
                    ));
                }
                let radii = smd_explicit_radii(mol, model)?;
                if let Some(radii) = radii.as_ref() {
                    extras.fallback_atoms = radii
                        .iter()
                        .enumerate()
                        .filter(|(_, r)| r.source == radii::RadiusSource::Fallback)
                        .map(|(index, _)| index)
                        .collect();
                }
                extras.certificate = controls
                    .certificate
                    .map(|uncertainty| {
                        certificate(
                            ctx,
                            mol,
                            basis,
                            density,
                            sensitivity::Model::SmdTable {
                                settings: model.settings,
                                elements: controls.elements,
                                table: model.table,
                            },
                            uncertainty,
                        )
                    })
                    .transpose()?;
                if controls.outlying == OutlyingCorrection::Renormalise {
                    let spheres = match radii.as_ref() {
                        Some(radii) => mol
                            .atoms
                            .iter()
                            .zip(radii)
                            .map(|(atom, r)| cavity::Sphere {
                                centre: [atom.position.x, atom.position.y, atom.position.z],
                                radius: r.coulomb,
                            })
                            .collect(),
                        None => smd::coulomb_spheres(mol, &model.settings.solvent)?,
                    };
                    let surface = cavity::from_spheres(ctx, &spheres, model.settings.frequency)?;
                    let epsilon = model.settings.solvent.epsilon();
                    let response = match model.settings.electrostatics {
                        smd::Electrostatics::Iefpcm => Response::Ief { epsilon },
                        smd::Electrostatics::Cpcm => Response::Conductor {
                            screening: Screening::Cpcm,
                            epsilon,
                        },
                    };
                    extras.outlying = Some(outlying_info(&outlying::run(
                        ctx, mol, basis, density, surface, response,
                    )?));
                }
                Ok(Report::Smd(
                    Box::new(built.report(ctx, density)?),
                    Box::new(extras),
                ))
            }
            Self::Sccs(continuum, model) => Ok(Report::Sccs(
                Box::new(continuum.report(ctx, &density.total()?)?),
                model.clone(),
                continuum.grid().dims(),
            )),
            Self::Embedding(embedding) => Ok(Report::Embedding(
                embedding.sites(ctx, mol, basis, density)?,
                embedding.charges().iter().map(|c| c.charge).sum(),
            )),
        }
    }
}

/// The surface-solver block of a result.
fn solver_info(
    choice: SolverChoice,
    settings: KrylovSettings,
    iterative: bool,
    stats: Option<krylov::SolveStats>,
) -> SurfaceSolverInfo {
    SurfaceSolverInfo {
        solver: choice.name().to_owned(),
        iterative,
        tolerance: settings.tolerance,
        max_iterations: settings.max_iterations,
        restart: settings.restart,
        iterations: stats.map(|s| s.iterations),
        relative_residual: stats.map(|s| s.relative_residual),
        energy_error: stats.map(|s| s.energy_error),
    }
}

/// The species label a job's certificate carries in per-atom parameter ids.
pub const CERTIFICATE_SPECIES: &str = "solute";

/// The solvation certificate of the converged density: the direct
/// [`qemicore_solv::sensitivity::run`] call, as a result block.
///
/// # Errors
/// As [`qemicore_solv::sensitivity::run`].
fn certificate(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Density<'_>,
    model: sensitivity::Model,
    uncertainty: sensitivity::UncertaintyModel,
) -> Result<SolvationCertificateInfo> {
    let found = sensitivity::run(
        ctx,
        mol,
        basis,
        density,
        &sensitivity::Request {
            model,
            uncertainty,
            species: CERTIFICATE_SPECIES.to_owned(),
        },
    )?;
    Ok(SolvationCertificateInfo {
        model: found.model.clone(),
        sigma: found.sigma,
        secant_sigma: found.secant_sigma,
        dielectric_derivative: found.electrostatic.epsilon,
        scale_derivative: found.scale_derivative,
        relative_sigma: uncertainty.relative_sigma,
        fallback_relative_sigma: uncertainty.fallback_relative_sigma,
        grouping: grouping_name(uncertainty.grouping).to_owned(),
        parameters: found
            .parameters
            .iter()
            .map(|p| CertificateParameter {
                id: p.id.clone(),
                kind: match p.kind {
                    sensitivity::ParameterKind::ElectrostaticRadius => "electrostatic_radius",
                    sensitivity::ParameterKind::CdsRadius => "cds_radius",
                    sensitivity::ParameterKind::CdsTension => "cds_tension",
                }
                .to_owned(),
                description: p.description.clone(),
                atoms: p.atoms.clone(),
                value: p.value,
                sigma: p.sigma,
                sensitivity: p.sensitivity,
                effect: p.effect,
                secant: p.secant,
            })
            .collect(),
        atoms: found
            .atoms
            .iter()
            .map(|a| CertificateAtom {
                z: a.z,
                source: a.source.name().to_owned(),
                radius: a.radius,
                electrostatic: a.electrostatic,
                cds_radius: a.cds_radius,
                cds: a.cds,
                relative_sigma: a.relative_sigma,
            })
            .collect(),
    })
}

/// The certificate's term in a result's budget: symmetric, `σ` on both
/// sides, heuristic, of kind `method` — the schema has no solvation kind,
/// and a model parameter's error is a method error.
#[must_use]
pub(crate) fn certificate_term(info: &SolvationCertificateInfo) -> ErrorTerm {
    ErrorTerm {
        kind: TermKind::Method,
        minus: info.sigma,
        plus: info.sigma,
        basis: ConfidenceBasis::Heuristic,
        coverage: None,
        source: Some(CERTIFICATE_TERM_SOURCE.to_owned()),
        calibration: None,
    }
}

/// The outlying-charge block of a result.
fn outlying_info(found: &outlying::Correction) -> OutlyingChargeInfo {
    OutlyingChargeInfo {
        scheme: found.scheme.to_owned(),
        monopole_factor: found.monopole_factor,
        nuclear_sum: found.nuclear_sum,
        electronic_sum: found.electronic_sum,
        ideal_nuclear: found.ideal_nuclear,
        ideal_electronic: found.ideal_electronic,
        nuclear_scale: found.nuclear_scale,
        electronic_scale: found.electronic_scale,
        deficit: found.deficit,
        energy: found.energy,
        corrected_energy: found.corrected_energy,
        energy_correction: found.energy_correction(),
    }
}

/// The conductor-limit surface of a C-PCM or COSMO job: a further field
/// converged with [`conductor::settings`] on the job's cavity (summed with
/// the functional's term `gas_term`, as the solvated field was), then
/// [`conductor::run`] on its density and [`conductor::sigma_profile`]; with
/// the `.cosmo` text ([`qemicore_solv::cosmo_file::CosmoFile`]) when the
/// controls ask for the export, and the surface itself, which a COSMO-SAC
/// block reads ([`crate::cosmosac::run`]).
///
/// # Errors
/// As [`cpcm::run`], the SCF drivers, [`conductor::run`] and
/// [`conductor::sigma_profile`].
#[allow(
    clippy::too_many_arguments,
    reason = "the resolved job's pieces, as the solvated block's assembly holds them"
)]
pub(crate) fn conductor_surface(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: qemicore_scf::ScfSettings,
    gas_term: Option<&dyn FockContribution>,
    unrestricted: bool,
    continuum: &Continuum,
    controls: ConductorControls,
) -> Result<(
    ConductorSurfaceInfo,
    Option<String>,
    conductor::ConductorSurface,
)> {
    let ctx = ctx.child("conductor");
    let limit = conductor::settings(continuum.settings.cavity);
    let field = cpcm::run(&ctx, mol, basis, engine, limit)?;
    let sum = gas_term
        .map(|xc| qemicore_solv::sum::Sum::new(vec![xc, &field as &dyn FockContribution]))
        .transpose()?;
    let term: &dyn FockContribution = match sum.as_ref() {
        Some(sum) => sum,
        None => &field,
    };
    let scf = qemicore_scf::ScfSettings {
        keep_integrals: false,
        ..settings
    };
    let surface = if unrestricted {
        let r = qemicore_scf::uhf::run_with(&ctx, mol, basis, engine, scf, Some(term))?;
        conductor::run(
            &ctx,
            mol,
            basis,
            &Density::Unrestricted {
                alpha: &r.alpha.density,
                beta: &r.beta.density,
            },
            continuum.settings.cavity,
            r.energy_total,
            continuum.controls.outlying,
        )?
    } else {
        let r = qemicore_scf::rhf::run_with(&ctx, mol, basis, engine, scf, Some(term))?;
        conductor::run(
            &ctx,
            mol,
            basis,
            &Density::Restricted(&r.density),
            continuum.settings.cavity,
            r.energy_total,
            continuum.controls.outlying,
        )?
    };
    let profile = conductor::sigma_profile(
        &surface,
        conductor::ProfileSettings {
            averaging_radius: Some(controls.averaging_radius),
            ..conductor::ProfileSettings::default()
        },
    )?;
    let cosmo = controls.export.then(|| {
        qemicore_solv::cosmo_file::CosmoFile::from_surface(
            &surface,
            "qemicore conductor-limit surface (C-PCM, epsilon -> infinity)",
        )
        .to_text()
    });
    Ok((
        ConductorSurfaceInfo {
            epsilon: limit.epsilon,
            total_energy: surface.total_energy,
            dielectric_energy: surface.dielectric_energy,
            screening_charge: surface.screening_charge,
            area: surface.area,
            volume: surface.volume,
            segments: surface.segments.len(),
            averaging_radius: controls.averaging_radius,
            second_moment: profile.moment(2),
            sigma: profile.sigma,
            profile: profile.area,
            below: profile.below,
            above: profile.above,
            cosmo_exported: cosmo.is_some(),
            cosmosac: None,
        },
        cosmo,
        surface,
    ))
}

/// The electrostatic potential of an ordinary job's converged density at
/// `points` (Bohr), nuclei included, Hartree per unit positive probe: the
/// reference converged at the job's level in the job's environment (the
/// field the job's own single point converges, summed with the functional's
/// term), then the nuclear potential less
/// [`qemicore_ints::esp::electron_potential`] of its total density. The
/// cluster–continuum placement reads it ([`crate::answers`]).
///
/// # Errors
/// As the job's resolution, [`prepare`], the SCF drivers and the potential
/// integrals; [`QError::Unsupported`] for a restricted open-shell job, whose
/// potential this placement was not validated with.
pub(crate) fn scf_potential(ctx: &Ctx, spec: &JobSpec, points: &[[f64; 3]]) -> Result<Vec<f64>> {
    let ctx = ctx.child("scf-potential");
    let resolved = crate::settings::resolve(spec)?;
    let job = &resolved.spec;
    let mol = crate::settings::molecule_of(job)?;
    let flavour = crate::execute::flavour_for(
        &job.method.method.to_ascii_uppercase(),
        job.mol.mult,
        &mol.occupation()?,
    )?;
    let basis = BasisSet::build(&job.method.basis, &mol)?;
    let engine = qemicore_ints::MdEngine::new();
    let xc = crate::execute::select_functional(job, &mut Vec::new())?
        .map(|(_, f)| {
            qemicore_dft::contribution::XcContribution::new(
                &ctx,
                &mol,
                &basis,
                f,
                resolved.grid.unwrap_or_default(),
            )
        })
        .transpose()?;
    let environment = resolve(job)?;
    let term = environment
        .as_ref()
        .map(|e| prepare(&ctx, e, &mol, &basis, &engine))
        .transpose()?;
    let parts: Vec<&dyn FockContribution> = xc
        .as_ref()
        .map(|x| x as &dyn FockContribution)
        .into_iter()
        .chain(term.as_ref().map(Term::contribution))
        .collect();
    let sum = (parts.len() > 1)
        .then(|| qemicore_solv::sum::Sum::new(parts.clone()))
        .transpose()?;
    let contribution: Option<&dyn FockContribution> = match sum.as_ref() {
        Some(sum) => Some(sum),
        None => parts.first().copied(),
    };
    let settings = qemicore_scf::ScfSettings {
        keep_integrals: false,
        ..resolved.scf
    };
    let density = match flavour {
        crate::execute::Flavour::Rhf => {
            qemicore_scf::rhf::run_with(&ctx, &mol, &basis, &engine, settings, contribution)?
                .density
        }
        crate::execute::Flavour::Uhf => {
            let r =
                qemicore_scf::uhf::run_with(&ctx, &mol, &basis, &engine, settings, contribution)?;
            Density::Unrestricted {
                alpha: &r.alpha.density,
                beta: &r.beta.density,
            }
            .total()?
        }
        crate::execute::Flavour::Rohf => {
            return Err(QError::Unsupported {
                what: "the SCF potential of a restricted open-shell job".into(),
                hint: Some("run the open shell as UHF".into()),
            });
        }
    };
    let electronic = qemicore_ints::esp::electron_potential(&ctx, &basis, &density, points)?;
    Ok(points
        .iter()
        .zip(electronic)
        .map(|(p, electron)| {
            let nuclear: f64 = mol
                .atoms
                .iter()
                .map(|a| {
                    let d = [
                        p[0] - a.position.x,
                        p[1] - a.position.y,
                        p[2] - a.position.z,
                    ];
                    f64::from(a.z) / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
                })
                .sum();
            nuclear - electron
        })
        .collect())
}

/// The gas-phase field a solvated job converges beside the solvated one.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Gas {
    /// Total energy, in Hartree.
    pub(crate) energy: f64,
    /// Iterations taken.
    pub(crate) iterations: u32,
    /// Final residual.
    pub(crate) residual: f64,
}

/// The result block of a solvated job.
pub(crate) fn solvation_info(
    report: &cpcm::Solvation,
    continuum: &Continuum,
    extras: Extras,
    solvated: f64,
    gas: Gas,
) -> SolvationInfo {
    let settings = continuum.settings;
    // `−f(ε)` times a neutral solute's charge is a negative zero; adding a
    // positive one leaves every other value alone and writes this one as 0.
    let ideal_surface_charge = report.ideal_surface_charge + 0.0;
    SolvationInfo {
        model: report.model.to_owned(),
        dielectric: report.epsilon,
        screening_factor: report.scale,
        radius_scale: settings.cavity.radius_scale,
        frequency: settings.cavity.frequency,
        surface_elements: report.elements,
        cavity_area: report.cavity_area,
        cavity_volume: report.cavity_volume,
        energy_reported: ReportedEnergy::Solvated,
        energy_solvated: solvated,
        energy_gas: gas.energy,
        gas_iterations: gas.iterations,
        gas_residual: gas.residual,
        free_energy_electrostatic: solvated - gas.energy,
        reaction_field_energy: report.reaction_field_energy,
        surface_charge: report.surface_charge,
        ideal_surface_charge,
        gauss_defect: report.surface_charge - ideal_surface_charge,
        non_electrostatic: match report.non_electrostatic {
            cpcm::NonElectrostatic::Excluded => Exclusion::Excluded,
        },
        smd: None,
        solvent_name: continuum.named.map(str::to_owned),
        solver: extras.solver,
        ief_diagonal: None,
        certificate: extras.certificate,
        outlying: extras.outlying,
        conductor: None,
        corrected: None,
        sccs: None,
    }
}

/// The result block of an SCCS job: the solvated and gas-phase energies
/// this job converged and the continuum's decomposition at the solvated
/// density. The fields of the sphere-cavity models that have no SCCS
/// counterpart (radius scale, frequency, surface elements) are zero; the
/// cavity area and volume are the quantum surface and volume; the ideal
/// polarisation charge is `−(1 − 1/ε₀)` times the solute's charge, the
/// charge a dielectric that holds the whole density would carry.
pub(crate) fn sccs_info(
    report: &sccs::Report,
    model: &SccsModel,
    dims: [usize; 3],
    solvated: f64,
    gas: Gas,
) -> SolvationInfo {
    let settings = &model.settings;
    let parameters = &settings.parameters;
    let factor = (parameters.permittivity - 1.0) / parameters.permittivity;
    let ideal_surface_charge = -factor * report.solute_charge + 0.0;
    SolvationInfo {
        model: "sccs".into(),
        dielectric: parameters.permittivity,
        screening_factor: factor,
        radius_scale: 0.0,
        frequency: 0,
        surface_elements: 0,
        cavity_area: report.surface,
        cavity_volume: report.volume,
        energy_reported: ReportedEnergy::Solvated,
        energy_solvated: solvated,
        energy_gas: gas.energy,
        gas_iterations: gas.iterations,
        gas_residual: gas.residual,
        free_energy_electrostatic: solvated - gas.energy,
        reaction_field_energy: report.electrostatic,
        surface_charge: report.polarisation_charge,
        ideal_surface_charge,
        gauss_defect: report.polarisation_charge - ideal_surface_charge,
        // The cavitation and pressure-volume terms are in the solvated
        // energy itself, and their parts in the sccs block.
        non_electrostatic: Exclusion::Included,
        smd: None,
        solvent_name: None,
        solver: None,
        ief_diagonal: None,
        certificate: None,
        outlying: None,
        conductor: None,
        corrected: None,
        sccs: Some(SccsSolvationInfo {
            preset: model.preset.to_owned(),
            rho_min: parameters.rho_min,
            rho_max: parameters.rho_max,
            surface_tension_dyn_cm: model.surface_tension_dyn_cm,
            pressure_gpa: model.pressure_gpa,
            electrostatic: report.electrostatic,
            cavitation: report.cavitation,
            pressure_volume: report.pressure_volume,
            total: report.total,
            surface: report.surface,
            volume: report.volume,
            poisson_error: report.poisson_error,
            iterations: report.iterations,
            converged: report.converged,
            polarisation_charge: report.polarisation_charge,
            solute_charge: report.solute_charge,
            outlying_electrons: report.outlying_electrons,
            face_density: report.face_density,
            spacing: settings.spacing,
            margin: settings.margin,
            dims,
            sites: report.sites,
        }),
    }
}

/// The SCCS Poisson estimate's term in a solvated job's budget.
pub(crate) fn sccs_term(info: &SccsSolvationInfo) -> ErrorTerm {
    ErrorTerm {
        source: Some(SCCS_POISSON_SOURCE.into()),
        ..ErrorTerm::symmetric(
            TermKind::Numeric,
            info.poisson_error,
            ConfidenceBasis::Heuristic,
        )
    }
}

/// The result block of an SMD job: the solvated and gas-phase energies this
/// job converged, the reaction field's state, and the `smd` block with
/// `ΔG_S` from [`Smd::free_energy`] — the library's own arithmetic — and the
/// CDS term atom by atom. The cavity volume is that of SMD's own cavity,
/// rebuilt from the molecule.
///
/// # Errors
/// As [`Smd::free_energy`] and [`cavity::from_spheres`].
#[allow(
    clippy::too_many_arguments,
    reason = "the converged SMD state, its controls and the two energies, each named at the call site"
)]
pub(crate) fn smd_info(
    ctx: &Ctx,
    mol: &Molecule,
    model: &Smd,
    resolved: &SmdModel,
    report: &smd::SmdReport,
    extras: Extras,
    solvated: f64,
    gas: Gas,
) -> Result<SolvationInfo> {
    let settings = *model.settings();
    let free = model.free_energy(gas.energy, solvated)?;
    let spheres = match smd_explicit_radii(mol, resolved)? {
        Some(radii) => mol
            .atoms
            .iter()
            .zip(&radii)
            .map(|(atom, r)| cavity::Sphere {
                centre: [atom.position.x, atom.position.y, atom.position.z],
                radius: r.coulomb,
            })
            .collect(),
        None => smd::coulomb_spheres(mol, &settings.solvent)?,
    };
    let volume = cavity::from_spheres(ctx, &spheres, settings.frequency)?.volume();
    let ideal_surface_charge = report.ideal_surface_charge + 0.0;
    let cds = &report.cds;
    Ok(SolvationInfo {
        model: "smd".into(),
        dielectric: report.epsilon,
        screening_factor: (report.epsilon - 1.0) / report.epsilon,
        radius_scale: 1.0,
        frequency: settings.frequency,
        surface_elements: report.elements,
        cavity_area: report.cavity_area,
        cavity_volume: volume,
        energy_reported: ReportedEnergy::Solvated,
        energy_solvated: solvated,
        energy_gas: gas.energy,
        gas_iterations: gas.iterations,
        gas_residual: gas.residual,
        free_energy_electrostatic: free.electrostatic,
        reaction_field_energy: report.reaction_field_energy,
        surface_charge: report.surface_charge,
        ideal_surface_charge,
        gauss_defect: report.surface_charge - ideal_surface_charge,
        non_electrostatic: Exclusion::Separate,
        smd: Some(SmdInfo {
            solvent: match (settings.solvent, resolved.named) {
                (smd::Solvent::Water { .. }, _) => "water".to_owned(),
                (smd::Solvent::Descriptors(_), Some(name)) => name.to_owned(),
                (smd::Solvent::Descriptors(_), None) => "descriptors".to_owned(),
            },
            descriptors: match settings.solvent {
                smd::Solvent::Water { .. } => None,
                smd::Solvent::Descriptors(d) => Some(SmdSolventSpec {
                    dielectric: d.epsilon,
                    refractive_index: d.refractive_index,
                    acidity: d.acidity,
                    basicity: d.basicity,
                    surface_tension: d.surface_tension,
                    aromatic_carbon_fraction: d.aromatic_carbon_fraction,
                    halogen_fraction: d.halogen_fraction,
                }),
            },
            electrostatics: report.electrostatics.name().into(),
            deviation: report.deviation.into(),
            free_energy_electrostatic: free.electrostatic,
            cds: free.cds,
            free_energy_solvation: free.total,
            molecular_surface_tension: cds.molecular_surface_tension,
            total_area: cds.total_area,
            area_slices: settings.areas.slices,
            atoms: cds
                .atoms
                .iter()
                .map(|a| SmdAtom {
                    z: a.z,
                    radius: a.radius,
                    area: a.area,
                    surface_tension: a.surface_tension,
                    energy: a.energy,
                })
                .collect(),
            radius_table: (resolved.table == smd::RadiusTable::Smd18)
                .then(|| resolved.table.name().to_owned()),
            fallback_atoms: extras.fallback_atoms,
        }),
        solvent_name: resolved.named.map(str::to_owned),
        solver: extras.solver,
        ief_diagonal: (resolved.controls.diagonal == ief::Diagonal::SelfField)
            .then(|| "self_field".to_owned()),
        certificate: extras.certificate,
        outlying: extras.outlying,
        conductor: None,
        corrected: None,
        sccs: None,
    })
}

/// The result block of an embedded job.
pub(crate) fn embedding_info(reply: EmbeddingResponse, total_charge: f64) -> EmbeddingInfo {
    EmbeddingInfo {
        schema: reply.schema,
        charges: reply.potential.len(),
        total_charge,
        electronic: reply.energy.electronic,
        nuclear: reply.energy.nuclear,
        interaction: reply.energy.total,
        charge_self_energy: match reply.energy.charge_self_energy {
            embedding::SelfEnergy::Excluded => Exclusion::Excluded,
        },
        potential: reply.potential,
        field: reply.field,
        forces_on_charges: reply.forces_on_charges,
    }
}

fn overflow() -> QError {
    QError::InvalidInput {
        field: "plan.memory".into(),
        message: "environment workspace byte count overflow".into(),
    }
}

/// Bytes an environment holds beside the self-consistent field, for a basis
/// of `functions` functions.
///
/// For a continuum, the two tables [`cpcm::run`] reserves for a cavity of `K`
/// surface elements: the surface Coulomb matrix, `8 K²`, and the packed
/// potential integrals at every element, `8 K n(n+1)/2`; on an iterative
/// path the solver's `O(K)` workspace in place of the matrix. `K` is counted
/// by building the cavity, which is geometry alone, so the surface-element
/// ceiling and an element with no vendored radius are refused here, at plan
/// time, in the model's own words. A certificate or an outlying-charge
/// correction forms one more dense surface response after convergence; a
/// conductor surface one more continuum beside the job's. For an embedding,
/// the one-electron matrix it adds, `8 n²`; its integrals are accumulated
/// and not stored.
///
/// # Errors
/// As [`cavity::run`], and [`QError::InvalidInput`] if a count overflows.
pub(crate) fn workspace_bytes(
    ctx: &Ctx,
    environment: Option<&Environment>,
    mol: &Molecule,
    functions: usize,
) -> Result<u64> {
    let n = functions as u128;
    let table = |k: u128| 8 * k * (n * (n + 1) / 2);
    // What the field's own potential integrals hold: the table, or, unstored
    // (`method.continuum.potentials = "direct"`), the matrices and the
    // per-element outputs of one contraction.
    let held = |k: u128, storage: PotentialStorage| match storage {
        PotentialStorage::Stored => table(k),
        PotentialStorage::Direct => 24 * n * n + 24 * k,
    };
    let bytes = match environment {
        None => 0,
        Some(Environment::Solvent(continuum)) => {
            let controls = &continuum.controls;
            let (k, response) = match controls.solver.settings() {
                None => {
                    let k = cavity::run(ctx, mol, continuum.settings.cavity)?.len() as u128;
                    (k, 8 * k * k)
                }
                Some(settings) => {
                    let spheres = cavity::spheres_of(mol, continuum.settings.cavity.radius_scale)?;
                    let k = cavity::from_spheres_up_to(
                        ctx,
                        &spheres,
                        continuum.settings.cavity.frequency,
                        krylov::MAX_ELEMENTS,
                    )?
                    .len();
                    let dense = matches!(controls.solver, SolverChoice::Automatic(_))
                        && k <= cavity::MAX_SURFACE_ELEMENTS;
                    let k = k as u128;
                    if dense {
                        (k, 8 * k * k)
                    } else {
                        (
                            k,
                            u128::from(
                                settings
                                    .workspace_bytes(usize::try_from(k).unwrap_or(usize::MAX))?,
                            ),
                        )
                    }
                }
            };
            let post = if controls.certificate.is_some()
                || controls.outlying == OutlyingCorrection::Renormalise
            {
                8 * k * k
            } else {
                0
            };
            let conductor = if controls.conductor.is_some() {
                8 * k * k + table(k)
            } else {
                0
            };
            // An excitation job's nonequilibrium continuum: the optical and
            // static factorisations and their potential table.
            let excitations = if continuum.optical.is_some() {
                16 * k * k + table(k)
            } else {
                0
            };
            response + held(k, controls.potentials) + post + conductor + excitations
        }
        Some(Environment::Smd(model)) => {
            let k = smd_elements(ctx, mol, model)? as u128;
            let dense_response = match model.settings.electrostatics {
                smd::Electrostatics::Iefpcm => 32 * k * k,
                smd::Electrostatics::Cpcm => 8 * k * k,
            };
            let dense_limit = match model.settings.electrostatics {
                smd::Electrostatics::Iefpcm => ief::MAX_ELEMENTS,
                smd::Electrostatics::Cpcm => cavity::MAX_SURFACE_ELEMENTS,
            } as u128;
            let response = match model.controls.solver {
                SolverChoice::Dense => dense_response,
                SolverChoice::Automatic(_) if k <= dense_limit => dense_response,
                SolverChoice::Automatic(settings) | SolverChoice::Krylov(settings) => {
                    u128::from(settings.workspace_bytes(usize::try_from(k).unwrap_or(usize::MAX))?)
                        + 24 * k
                }
            };
            let post = if model.controls.certificate.is_some()
                || model.controls.outlying == OutlyingCorrection::Renormalise
            {
                dense_response
            } else {
                0
            };
            response + held(k, model.controls.potentials) + post
        }
        Some(Environment::Sccs(model)) => sccs_workspace(mol, model, n)?,
        Some(Environment::Embedding { .. }) => 8 * n * n,
    };
    u64::try_from(bytes).map_err(|_| overflow())
}

/// What an SCCS field holds: the free-space kernel and its three gradient
/// kernels on the doubled box (real), three complex arrays on the doubled
/// box while a convolution runs (the padded source or spectrum, its product
/// with a kernel and the inverse transform), forty-five real arrays on the
/// box itself (the sampled density and its gradient, the switch's ten
/// pointwise functions, the vacuum potential and field, the source, the
/// solve's vectors and solution, the Fock matrix's scalar and vector
/// potentials and their Laplacians), and the partial Fock matrices of one
/// wave of grid chunks. A box above [`SCCS_MAX_POINTS`] is refused here, at
/// plan time.
///
/// Twenty real arrays were quoted until 2026-12-03, beside a Kohn-Sham
/// reference quote 2 GB above what a single point held; with that gone the
/// field was under-quoted, 0.71 GB where caffeine's holds 1.06 (a job of
/// 1.55 GB resident, planned at 1.56).
///
/// # Errors
/// [`QError::InvalidInput`] naming `method.continuum.sccs.grid` for a box
/// the free-space transform cannot hold.
fn sccs_workspace(mol: &Molecule, model: &SccsModel, n: u128) -> Result<u128> {
    let points = sccs_box(mol, model)?.iter().product::<usize>() as u128;
    let doubled = 8 * points;
    let kernels = 4 * 8 * doubled;
    let transforms = 3 * 16 * doubled;
    let fields = 45 * 8 * points;
    let partials = 8 * n * n * (sccs::GRID_WAVE as u128 + 1);
    Ok(kernels + transforms + fields + partials)
}

/// The SCCS box around `mol`, refused above [`SCCS_MAX_POINTS`] in the same
/// words at plan time and before the run.
///
/// # Errors
/// [`QError::InvalidInput`] naming `method.continuum.sccs.grid`.
fn sccs_box(mol: &Molecule, model: &SccsModel) -> Result<[usize; 3]> {
    let dims = sccs_dims(mol, &model.settings);
    let points = dims.iter().product::<usize>();
    if points > SCCS_MAX_POINTS {
        return Err(invalid(
            &format!("{SCCS_FIELD}.grid"),
            format!(
                "the SCCS box around this molecule has {dims:?} points at {} Bohr with a {} \
                 Bohr margin, above the {SCCS_MAX_POINTS} its doubled free-space transform \
                 allows; coarsen grid.spacing_bohr or shrink grid.margin_bohr",
                model.settings.spacing, model.settings.margin
            ),
        ));
    }
    Ok(dims)
}

/// The surface elements of SMD's cavity for `mol`: the solvent and the
/// elements are refused here, at plan time, in the model's words, as is an
/// IEF-PCM surface above the dense solver's ceiling unless an iterative
/// solver was chosen.
///
/// # Errors
/// As [`smd::coulomb_spheres`], [`radii::smd_radii_in`] and
/// [`cavity::from_spheres`]; [`QError::Unsupported`] above
/// [`qemicore_solv::ief::MAX_ELEMENTS`] on the dense path.
fn smd_elements(ctx: &Ctx, mol: &Molecule, model: &SmdModel) -> Result<usize> {
    let settings = &model.settings;
    let spheres = match smd_explicit_radii(mol, model)? {
        Some(radii) => mol
            .atoms
            .iter()
            .zip(&radii)
            .map(|(atom, r)| cavity::Sphere {
                centre: [atom.position.x, atom.position.y, atom.position.z],
                radius: r.coulomb,
            })
            .collect(),
        None => smd::coulomb_spheres(mol, &settings.solvent)?,
    };
    if model.controls.solver != SolverChoice::Dense {
        return Ok(cavity::from_spheres_up_to(
            ctx,
            &spheres,
            settings.frequency,
            krylov::MAX_ELEMENTS,
        )?
        .len());
    }
    let k = cavity::from_spheres(ctx, &spheres, settings.frequency)?.len();
    if settings.electrostatics == smd::Electrostatics::Iefpcm
        && k > qemicore_solv::ief::MAX_ELEMENTS
    {
        return Err(refuse(
            format!(
                "an SMD IEF-PCM response for {k} surface elements (at most {})",
                qemicore_solv::ief::MAX_ELEMENTS
            ),
            "lower method.cavity.frequency, set method.smd_electrostatics = \"cpcm\", or \
             choose an iterative solver (method.continuum.solver = \"automatic\")",
        ));
    }
    Ok(k)
}

/// Why a plan carries no time for a job in an environment: what it runs
/// beyond the one self-consistent field the cost model prices, with this
/// job's counts in it, and the statement that no constant was measured.
///
/// # Errors
/// As [`cavity::run`].
pub(crate) fn cost_unknown(
    ctx: &Ctx,
    environment: &Environment,
    mol: &Molecule,
    functions: usize,
    prop: &str,
) -> Result<String> {
    let derivative = match prop {
        "gradient" => format!(
            " The gradient adds one more field converged in the environment, the \
             Hartree-Fock derivative integrals over {functions} basis functions (with a \
             functional, its exchange-correlation derivative on the field's grid) and the \
             environment term's explicit derivative ({}).",
            environment_derivative(environment)
        ),
        "optimize" => format!(
            " An optimisation repeats that at every cycle — the environment term rebuilt, \
             one field converged in it and its analytic gradient ({}) — for a cycle count \
             known only when the forces converge, and then runs the job's own single point \
             at the geometry reached.",
            environment_derivative(environment)
        ),
        "frequencies" | "saddle" | "irc" => format!(
            " The Hessian is central differences of the analytic environment gradient: \
             6N = {} displaced geometries, each with the environment term rebuilt, one field \
             converged in it and its gradient ({}){}.",
            6 * mol.len(),
            environment_derivative(environment),
            match prop {
                "frequencies" => ", plus one gradient at rest",
                "saddle" =>
                    ", before the first cycle, then one gradient per cycle for a cycle \
                             count known only when the search converges",
                _ => ", then one gradient per path step",
            }
        ),
        "excitations" => " The excitations solve the response problem twice on the solvated \
             orbitals — without a solvent kernel and with the chosen one — over two more \
             surface responses (optical and static) on the same cavity, and evaluate two \
             polarisation energies per state."
            .to_owned(),
        _ => String::new(),
    };
    Ok(match environment {
        Environment::Solvent(continuum) => {
            let elements = match continuum.controls.solver {
                SolverChoice::Dense => cavity::run(ctx, mol, continuum.settings.cavity)?.len(),
                _ => cavity::from_spheres_up_to(
                    ctx,
                    &cavity::spheres_of(mol, continuum.settings.cavity.radius_scale)?,
                    continuum.settings.cavity.frequency,
                    krylov::MAX_ELEMENTS,
                )?
                .len(),
            };
            let extra = if continuum.controls.conductor.is_some() {
                " The conductor surface converges a third field, in the conductor, on the \
                 same cavity."
            } else {
                ""
            };
            format!(
                "no timing model covers an implicit-solvent job: it converges two \
                 self-consistent fields, in the continuum and in the gas phase, and before \
                 the first evaluates one potential-integral matrix per surface element — \
                 {elements} elements over {functions} basis functions here — and factorises \
                 the {elements}×{elements} surface matrix; no seconds-per-matrix constant \
                 has been measured on the reference machine. The single-point model prices \
                 one gas-phase field and is not quoted.{extra}{derivative}",
            )
        }
        Environment::Smd(model) => {
            let settings = &model.settings;
            let elements = smd_elements(ctx, mol, model)?;
            format!(
                "no timing model covers an SMD job: it converges two self-consistent fields, \
                 in the continuum and in the gas phase, and before the first evaluates one \
                 potential-integral matrix per surface element — {elements} elements of the \
                 Coulomb-radius cavity over {functions} basis functions here — forms the \
                 {} response, and integrates the solvent-accessible areas of the CDS term; \
                 no seconds-per-matrix constant has been measured on the reference machine. \
                 The single-point model prices one gas-phase field and is not \
                 quoted.{correction}{derivative}",
                match settings.electrostatics {
                    smd::Electrostatics::Iefpcm => "IEF-PCM",
                    smd::Electrostatics::Cpcm => "C-PCM",
                },
                correction = if model.controls.correction {
                    crate::solvation_correction::COST_TEXT
                } else {
                    ""
                },
            )
        }
        Environment::Sccs(model) => sccs_cost(mol, model, functions, &derivative),
        Environment::Embedding { charges, .. } => format!(
            "no timing model covers a point-charge embedding: beside one self-consistent \
             field it evaluates one potential-integral matrix per external charge — {} \
             over {functions} basis functions here — and derivative-integral sweeps \
             over the charges for the field at them; no seconds-per-matrix constant has \
             been measured on the reference machine. The single-point model prices the \
             field alone and is not quoted.{derivative}",
            charges.len()
        ),
    })
}

/// The cost statement of an SCCS job.
fn sccs_cost(mol: &Molecule, model: &SccsModel, functions: usize, derivative: &str) -> String {
    let dims = sccs_dims(mol, &model.settings);
    format!(
        "no timing model covers an SCCS job: it converges two self-consistent fields, in the \
         continuum and in the gas phase, and at every cycle of the first samples the density of \
         {functions} basis functions on a {}x{}x{} box, solves a free-space generalised Poisson \
         equation on it and evaluates potential integrals at the sites where the dielectric \
         varies; no seconds-per-point constant has been measured on the reference machine. The \
         single-point model prices one gas-phase field and is not quoted.{derivative}",
        dims[0], dims[1], dims[2]
    )
}

/// What the explicit derivative of an environment term evaluates.
fn environment_derivative(environment: &Environment) -> &'static str {
    match environment {
        Environment::Solvent(_) => {
            "the potential-integral derivatives at every surface element and the switching \
             cavity's own derivative"
        }
        Environment::Smd(_) => {
            "the potential-integral derivatives at every surface element, the switching \
             cavity's own derivative and the CDS term's area derivative"
        }
        Environment::Sccs(_) => "none: the SCCS continuum has no gradient here",
        Environment::Embedding { .. } => {
            "the potential-integral derivatives at every charge, and the forces on the charges"
        }
    }
}

/// What the capabilities document says a caller can request of the
/// environment models, assembled from the constants this module and the
/// models themselves enforce.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "properties": PROPERTIES,
        "hessian_properties": crate::numerical_derivatives::HESSIAN_PROPERTIES,
        "methods": ["HF", "RHF", "UHF", "ROHF (task.prop = energy)", "with method.functional or method.xc: RKS, UKS, and ROKS on ROHF (task.prop = energy)", "MP2, and coupled cluster — CCSD and CCSD(T) on a closed shell, on the UHF determinant of an open shell and on the ROHF one (ROHF-CCSD, ROHF-CCSD(T)), over the dense integrals or from factors, and PNO-CCSD and PNO-CCSD(T) — as a single-point energy (task.prop = energy): the PTE scheme, the correlation energy of the orbitals converged in the environment with the reference's field held fixed, in the Hamiltonian for coupled cluster; solvation.energy_reported = solvated_correlated and the block's energies are the reference's"],
        "gradients": {
            "properties": ["gradient", "optimize"],
            "references": ["RHF", "UHF", "RKS", "UKS"],
            "method": "qemicore_solv::gradient::run (Hartree-Fock) or run_kohn_sham (the functional's exchange-correlation gradient on the job's grid, the field converged with the sum of the two terms): the SCF expression on the density converged in the environment plus the environment term's explicit derivative (EnvironmentGradient::total)",
            "models": "C-PCM, COSMO, SMD (IEF-PCM or C-PCM electrostatics plus the CDS area derivative), point and Gaussian charges",
            "smd_surface": "an SMD derivative job walks on E_SCF + G_CDS, its CDS areas on environment::SMD_GRADIENT_SLICES slices for every energy and gradient of the job",
            "geometry": "the cavity and reaction field, or the embedding term, rebuilt at every geometry an optimisation visits",
            "fitted": "a density-fitted reference (engine.fock = df, named or resolved) is differentiated as the fitted energy: three- and two-centre derivative integrals over the auxiliary set the field converged on (qemicore_ints::df_gradient)",
            "scf_start": "engine.opt.scf_start = previous starts each optimisation cycle's field from the orbitals of the geometry before; engine.hessian.seeded starts a frequency job's displaced fields from the reference's",
            "charges": "for an embedding, gradient.charges: dE/dR of each external charge's position",
            "refused": "a range-separated functional (two exchange operators), task.step (a numerical gradient would difference the gas-phase energy), the SMD element fallback (not validated); SMD18 radii run, the CDS gradient on the table's own radii (Smd::gradient, smd::cds_gradient_with_radii)"
        },
        "hessian": {
            "properties": crate::numerical_derivatives::HESSIAN_PROPERTIES,
            "references": ["RHF", "UHF", "RKS", "UKS"],
            "models": "C-PCM, COSMO, SMD, point and Gaussian charges",
            "method": "semi-numerical: central differences of the analytic environment gradient, one per signed Cartesian step of engine.hessian_step (default 5e-3 bohr), symmetrised after its asymmetry is measured; the environment term is rebuilt at every displaced geometry",
            "reported": "frequencies.step, asymmetry, translational_residual; warning SEMI_NUMERICAL_HESSIAN (Info) names the route",
            "thermochemistry": "the RRHO terms of the solute on the solvated surface, as engine.thermo resolves them; the continuum contributes no thermal terms of its own",
            "refused": "as for the gradient, and engine.hessian_response = analytic, IR intensities (engine.ir_response, engine.ir_step) and Raman (engine.raman_*): the dipole and polarizability derivatives and the analytic Hessian carry no environment term"
        },
        "excitations": {
            "models": "C-PCM and COSMO (method.solvent), RHF/RKS references: CIS, TDA, TDHF, TDDFT",
            "method": "qemicore_dft::tddft::solvent::run on the reference converged in the static continuum (Molecular::with_environment), with qemicore_solv::nonequilibrium's optical and static responses",
            "optical_dielectric": "method.optical_dielectric = n^2, or the named solvent's n^2 (method.solvent_name); required otherwise; written back resolved",
            "kernel": {"field": "task.excitations.solvent_kernel", "values": SOLVENT_KERNELS, "default": "nonequilibrium"},
            "reported": "each state's energy is the zeroth-order one (frozen ground-state field); excitations.states[].solvent carries Q_inf, Q_s, absorption (ptSS/cLR), equilibrium, emission, reorganisation and the matched linear-response energy; states[].budget the eigensolver residuals and the |ptSS - LR| heuristic; excitations.solvent the continuum",
            "density": "unrelaxed difference density (no Z-vector)",
            "refused": "SMD, external charges, EOM-CCSD in a continuum, n^2 outside [1, eps]"
        },
        "continuum_controls": {
            "field": "method.continuum (C-PCM, COSMO and SMD; its sccs member is a continuum of its own, see sccs); every member opt-in, written back only when not its default",
            "solver": {"values": SOLVERS, "default": "dense", "krylov": {"tolerance": krylov::DEFAULT_TOLERANCE, "max_iterations": krylov::DEFAULT_MAX_ITERATIONS, "restart": krylov::DEFAULT_RESTART, "max_elements": krylov::MAX_ELEMENTS}, "reported": "solvation.solver: iterations, relative residual, energy error"},
            "potentials": {"values": POTENTIALS, "default": "stored", "applies": "energies; not beside certificate, conductor, outlying, correction, elements = fallback or smd18", "stored": "one table of K n(n+1)/2 potential integrals for K elements and n functions", "direct": "no table: each SCF iteration evaluates the integrals in its two contractions (qemicore_ints::site_potential); the same integrals in another order, so energies agree with the stored route to rounding"},
            "ief_diagonal": {"values": IEF_DIAGONALS, "default": "row_sum", "applies": "SMD with IEF-PCM electrostatics"},
            "elements": {"values": ["refuse", "fallback"], "default": "refuse", "applies": "SMD energies (fallback: 1.2 x van der Waals Coulomb radius, vdW + 0.4 A CDS radius, zero surface tension; certificate widened)"},
            "outlying": {"values": ["none", "renormalise"], "default": "none", "reported": "solvation.outlying, beside the uncorrected energy and never in it"},
            "certificate": {"members": ["relative_sigma (0.05)", "fallback_relative_sigma (0.16)", "grouping (per_element | per_atom)", "secant_check (false)"], "method": "qemicore_solv::sensitivity::run on the converged density", "reported": "solvation.certificate; its sigma enters the budget as a heuristic method term (source environment::CERTIFICATE_TERM_SOURCE) only when asked", "answers": "in answer.solvation_model.continuum, each radius parameter becomes a signed source shared by id between species"},
            "conductor": {"members": ["averaging_radius (0.5 A)", "export_cosmo (false)", "cosmosac"], "applies": "C-PCM and COSMO", "method": "a further field converged with qemicore_solv::conductor::settings on the job's cavity, conductor::run and sigma_profile", "export": "Exports::cosmo, TURBOMOLE layout (qemicore run --cosmo <file>); the job bypasses the result store",
                "cosmosac": {"members": ["variant (sac2010 | sac2002)", "parameters (published | refit_rhf_631g)", "temperature (298.15 K)", "sigma_scale_relative (0.1)", "bond_tolerance (1.2)", "min_segment_area (0 A^2)", "log_p (false)", "mixture {components [{name, geom?, format?}], x}", "vapour_pressure (Pa, experimental)", "solvent_molar_volume (cm^3/mol; water's by default into water)"], "variants": crate::cosmosac::VARIANTS, "parameter_sets": crate::cosmosac::PARAMETER_SETS, "method": "qemicore_solv::cosmosac::run and octanol_water on the solute's conductor surface and on every other component's, converged at the job's level and cavity (vendored PubChem conformers of data/solvation/cosmosac/logp-set.xyz by name, or given), memoised per process", "reported": "solvation.conductor.cosmosac: ln gamma with their level-transfer spread, log P with its spread and the benchmark RMSE (and whether the job ran at the benchmark level), the Ben-Naim solvation free energy from an experimental vapour pressure; warning COSMOSAC_LEVEL_TRANSFER", "refused": "a charged solute, a range-separated functional, an empty request, refit constants with sac2002, a vapour pressure without a solvent at infinite dilution"}}
        },
        "kohn_sham": "method.functional or method.xc on RHF or UHF: the exchange-correlation \
                      term and the environment term are summed into one Fock contribution",
        "level": "the method part of plan.level names the environment: +C-PCM, +COSMO, \
                  +SMD, +SMD18, +SCCS, +point-charges",
        "energy": "energy.total and energy.scf are the energy in the environment; \
                   energy.nuclear is the molecule's own nuclear repulsion",
        "implicit_solvent": solvent_capabilities(),
        "smd": smd_capabilities(),
        "sccs": sccs_capabilities(),
        "embedding": embedding_capabilities(),
        "stability_analysis": "refused unless engine.stability.mode = off, which is what an \
                               environment job resolves to: the drivers decline the analysis \
                               when a Fock contribution is present",
        "second_order": "available; its Hessian omits the environment's response, which \
                         affects the rate of convergence and not the converged energy",
        "fock": ["dense", "direct", "df"],
        "density_analyses": "computed from the density converged in the environment; the \
                             surface and external charges are in none of them",
        "plan": {
            "memory": "8 K^2 + 8 K n(n+1)/2 bytes for K surface elements and n basis \
                       functions (the iterative solver's O(K) workspace in place of 8 K^2); \
                       one more dense response for a certificate or outlying correction, one \
                       more continuum for a conductor surface; 8 n^2 for an embedding",
            "surface_element_ceiling": "refused at plan time on the dense path",
            "cost": "explicit unknown: a second (gas-phase) field and one potential-integral \
                     matrix per surface element or external charge, and for a gradient or an \
                     optimisation one more field and its derivative per geometry, 6N of them \
                     for a Hessian; no measured constant"
        },
        "unsupported": [
            "implicit solvent together with point-charge embedding",
            "task.prop other than energy, gradient, optimize, frequencies, saddle, irc and (C-PCM, COSMO) excitations; the derivatives with a range-separated functional or task.step; IR and Raman intensities and analytic Hessians",
            "MP2, coupled cluster and ROHF for anything but the energy",
            "coupled cluster with method.fno_threshold or method.focal_point",
            "method.ecp and ECP methods", "method.nuclei and X2C methods", "cell",
            "engine.interaction", "task.counterpoise", "task.target and task.budget",
            "basis-set ladder", "task.split_calibration",
            "task.active_space, encoding, spectral, sparsity, dynamics",
            "task.resp_ensemble", "task.irreps",
            "engine.stability with a mode other than off",
            "engine.cholesky_threshold on a job that is not coupled cluster"
        ],
        "external_runtime_required": false,
        "certified_error_bound": false
    })
}

/// The named-solvent table both models read.
fn named_solvents() -> serde_json::Value {
    serde_json::json!({
        "table": solvents::SOURCE,
        "solvents": solvents::SOLVENT_COUNT,
        "aliases": solvents::ALIASES.len(),
        "water_dielectric": smd::WATER_DIELECTRIC
    })
}

/// The implicit-solvent part of [`capabilities`].
fn solvent_capabilities() -> serde_json::Value {
    let cavity = CavitySettings::default();
    serde_json::json!({
        "request": "method.solvent = cpcm or cosmo (c-pcm accepted; case-insensitive) with \
                    method.dielectric or method.solvent_name",
        "models": SOLVENT_MODELS,
        "screening": {
            "cpcm": "(eps - 1)/eps",
            "cosmo": "(eps - 1)/(eps + 1/2)"
        },
        "dielectric": {
            "field": "method.dielectric",
            "required": false,
            "minimum": 1.0,
            "vacuum": "1 reproduces the gas-phase energy to the bit",
            "named_solvents": true,
            "solvent_name": "method.solvent_name: the table's static dielectric constant, written back beside the name; another number beside a name is refused",
            "default": serde_json::Value::Null
        },
        "named_solvents": named_solvents(),
        "cavity": {
            "field": "method.cavity",
            "radii": "van der Waals: Bondi 1964, with Mantina et al. 2009 for Be, B, Al, Ca and Ge and Alvarez 2013 for Sc-Zn",
            "heaviest_element": "Kr; an element with no vendored radius is refused",
            "default_radius_scale": cavity.radius_scale,
            "default_frequency": cavity.frequency,
            "max_frequency": sphere::MAX_FREQUENCY,
            "points_per_sphere": "10 * frequency^2 + 2, before smooth switching",
            "max_surface_elements": cavity::MAX_SURFACE_ELEMENTS,
            "gaussian_width": cavity::GAUSSIAN_WIDTH,
            "switch_threshold": cavity::SWITCH_THRESHOLD,
            "resolved_into_identity": true
        },
        "result": {
            "block": "solvation",
            "free_energy_electrostatic": "energy_solvated - energy_gas, both converged in \
                                          the same job at the same level and settings",
            "energy_reported": "solvated",
            "non_electrostatic": "excluded",
            "outlying_charge_correction": "opt-in (method.continuum.outlying), reported beside the energy",
            "gauss_defect": "surface_charge - ideal_surface_charge"
        },
        "error_budget": {
            "omitted": DISCRETISATION_OMISSION,
            "certificate": "method.continuum.certificate adds the first-order radius term",
            "total": "not reported: the budget is partial"
        },
        "gradients": "HF and Kohn-Sham gradients and optimisations, the cavity rebuilt at every geometry",
        "unsupported_models": []
    })
}

/// The SMD part of [`capabilities`].
fn smd_capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "method.solvent = smd with method.smd_solvent = a named solvent (optional method.dielectric overrides water's 78.36 only) or method.smd = {dielectric, refractive_index, acidity, basicity, surface_tension (cal mol^-1 A^-2), aromatic_carbon_fraction, halogen_fraction}; optional method.smd_electrostatics and method.smd_radii",
        "library": "qemicore_solv::smd (Marenich, Cramer and Truhlar, J. Phys. Chem. B 113, 6378 (2009))",
        "named_solvents": named_solvents(),
        "water_dielectric": smd::WATER_DIELECTRIC,
        "electrostatics": SMD_ELECTROSTATICS,
        "default_electrostatics": "iefpcm",
        "radii": {"field": "method.smd_radii", "values": ["smd", "smd18"], "default": "smd", "smd18": "Engelage et al. 2018: Br 2.60 A, I 2.74 A Coulomb radii; energies, gradients (CDS gradient on the table's radii) and the certificate (Br and I parameters filed under the smd18 table); not with method.continuum.solver or ief_diagonal"},
        "properties": SMD_PROPERTIES,
        "hessian_properties": crate::numerical_derivatives::HESSIAN_PROPERTIES,
        "gradient_area_slices": SMD_GRADIENT_SLICES,
        "methods": ["HF", "RHF", "UHF", "ROHF (task.prop = energy)", "with method.functional or method.xc: RKS, UKS, and ROKS on ROHF (task.prop = energy)", "MP2, and coupled cluster — CCSD and CCSD(T) on a closed shell, on the UHF determinant of an open shell and on the ROHF one (ROHF-CCSD, ROHF-CCSD(T)), over the dense integrals or from factors, and PNO-CCSD and PNO-CCSD(T) — as a single-point energy (task.prop = energy): the PTE scheme, the correlation energy of the orbitals converged in the environment with the reference's field held fixed, in the Hamiltonian for coupled cluster; solvation.energy_reported = solvated_correlated and the block's energies are the reference's"],
        "elements": "H, C, N, O, F, Si, P, S, Cl, Br (Table 3; I with smd18); every other element is refused by name at plan time unless method.continuum.elements = fallback",
        "cavity": {
            "radii": "intrinsic Coulomb radii of Table 3 (oxygen by eq 16), unscaled",
            "frequency": "method.cavity.frequency, default the cavity module's",
            "radius_scale": "refused",
            "ief_max_elements": qemicore_solv::ief::MAX_ELEMENTS
        },
        "cds": {
            "solvent_radius_angstrom": smd::SOLVENT_RADIUS_ANGSTROM,
            "area_slices": qemicore_solv::sasa::DEFAULT_SLICES,
            "per_atom": "solvation.smd.atoms: radius, area, surface tension, energy"
        },
        "result": {
            "block": "solvation (model smd) with solvation.smd",
            "energy_total": "the solvated SCF energy, reaction field included and G_CDS not",
            "free_energy_electrostatic": "Delta G_EP = solvated - gas, both converged in the job",
            "cds": "G_CDS, in no total (non_electrostatic = separate)",
            "free_energy_solvation": "Delta G_S = Delta G_EP + G_CDS from Smd::free_energy; Delta G_conc = 0 (1 mol/L in both phases)",
            "deviation": "solvation.smd.deviation: how the electrostatics differ from the paper's protocol"
        },
        "refused": [
            "task.prop other than energy, gradient, optimize, frequencies, saddle and irc",
            "the element fallback with a derivative",
            "smd18 radii with method.continuum.solver or ief_diagonal",
            "method.cavity.radius_scale", "a solvent the table does not know",
            "method.smd_solvent with method.smd", "method.dielectric with method.smd or beside a non-water named solvent",
            "SMD controls on a job that does not name SMD",
            "answer.solvation_model with SMD: the computed-species path takes a model and a dielectric constant, not an SMD solvent"
        ]
    })
}

/// The point-charge embedding part of [`capabilities`].
fn sccs_capabilities() -> serde_json::Value {
    serde_json::json!({
        "field": SCCS_FIELD,
        "model": "qemicore_solv::sccs::molecular: the plane-wave engine's SCCS dielectric switched by the molecule's all-electron density on a uniform box, a free-space generalised Poisson solve, and the quantum surface and volume terms, as a Fock contribution (summed with the functional's for Kohn-Sham)",
        "instead_of": "method.solvent (refused beside it), and every other member of method.continuum",
        "presets": SCCS_PRESETS.iter().map(|(name, v)| serde_json::json!({"name": name, "permittivity": v[0], "rho_min": v[1], "rho_max": v[2], "surface_tension_dyn_cm": v[3], "pressure_gpa": v[4]})).collect::<Vec<_>>(),
        "members": ["preset (water | electrostatic)", "permittivity", "rho_min", "rho_max", "surface_tension_dyn_cm", "pressure_gpa", "grid {spacing_bohr (0.25), margin_bohr (7)}", "tolerance (1e-13 Hartree)"],
        "properties": ["energy"],
        "references": ["RHF", "UHF", "RKS", "UKS"],
        "ions": format!("refused unless grid.spacing_bohr <= {SCCS_ION_SPACING}"),
        "box": format!("at most {SCCS_MAX_POINTS} points (refused at plan time)"),
        "reported": "solvation (model = sccs) with solvation.sccs: electrostatic, cavitation, pressure-volume, total, surface, volume, poisson_error, iterations, polarisation and solute charge, outlying electrons, face density, box; energy_solvated - energy_gas",
        "budget": {"term": SCCS_POISSON_SOURCE, "omitted": [SCCS_GRID_OMISSION, SCCS_MODEL_FORM_OMISSION]},
        "parameter_posterior": "not reported: no posterior of the joint fit is vendored",
        "written_back": "fully resolved when present"
    })
}

fn embedding_capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "top-level embedding block: unit, charges[{position, charge}]",
        "contract": embedding::CONTRACT_SCHEMA,
        "units": EMBEDDING_UNITS,
        "unit_required": true,
        "max_charges": MAX_EMBEDDING_CHARGES,
        "library_max_charges": embedding::MAX_CHARGES,
        "min_nucleus_distance_bohr": embedding::MIN_NUCLEUS_DISTANCE,
        "smeared_charges": "Gaussian charges: an exponent (inverse square Bohr) on every charge of the block, through qemicore_solv::embedding::run_gaussian; on none of them, point charges",
        "result": {
            "block": "embedding",
            "units": "Bohr, Hartree, elementary charges, whatever the request's unit",
            "per_charge": ["potential", "field", "forces_on_charges"],
            "interaction": "electronic + nuclear, included in energy.total",
            "charge_self_energy": "excluded"
        },
        "gradients": "forces on the charges are reported; task.prop = gradient (HF or Kohn-Sham) also reports gradient.charges"
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const H2: &str = "H 0 0 0\nH 0 0 0.74";

    fn continuum(settings: cpcm::Settings) -> Environment {
        Environment::Solvent(Continuum {
            settings,
            controls: Controls::default(),
            named: None,
            optical: None,
        })
    }

    fn smd_water() -> SmdModel {
        SmdModel {
            settings: smd::Settings::new(smd::Solvent::named("water").unwrap()),
            controls: Controls::default(),
            table: smd::RadiusTable::Smd2009,
            named: None,
        }
    }

    fn job(body: &str) -> JobSpec {
        let json = format!(
            r#"{{"mol":{{"geom":{}}}{body}}}"#,
            serde_json::to_string(H2).expect("geometry")
        );
        JobSpec::from_json(&json).expect("job document")
    }

    /// The placement potential is the nuclear potential less
    /// `esp::electron_potential` of the job's own converged density: the gas
    /// phase's for a job without an environment, the solvated one's in C-PCM.
    #[test]
    fn the_scf_potential_is_nuclei_less_the_electron_potential() {
        let ctx = Ctx::new();
        let points = [[0.0, 2.5, 0.7], [1.9, -0.3, 3.1]];
        let gas = job(r#","method":{"method":"RHF","basis":"STO-3G"}"#);
        let found = scf_potential(&ctx, &gas, &points).expect("potential");
        let resolved = crate::settings::resolve(&gas).expect("resolved");
        let mol = crate::settings::molecule_of(&resolved.spec).expect("molecule");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let engine = qemicore_ints::MdEngine::new();
        let scf = qemicore_scf::ScfSettings {
            keep_integrals: false,
            ..resolved.scf
        };
        let reference =
            qemicore_scf::rhf::run_with(&ctx, &mol, &basis, &engine, scf, None).expect("scf");
        let electronic =
            qemicore_ints::esp::electron_potential(&ctx, &basis, &reference.density, &points)
                .expect("esp");
        for ((p, e), got) in points.iter().zip(&electronic).zip(&found) {
            let nuclear: f64 = mol
                .atoms
                .iter()
                .map(|a| {
                    let d = [
                        p[0] - a.position.x,
                        p[1] - a.position.y,
                        p[2] - a.position.z,
                    ];
                    f64::from(a.z) / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
                })
                .sum();
            assert_eq!(got.to_bits(), (nuclear - e).to_bits());
        }
        // H2 in a minimal basis has one orbital fixed by symmetry, so the
        // continuum cannot polarise it; water's can.
        let water = |method: &str| {
            JobSpec::from_json(&format!(
                r#"{{"mol":{{"geom":"O 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469"}},"method":{method}}}"#
            ))
            .expect("job document")
        };
        let found = scf_potential(
            &ctx,
            &water(r#"{"method":"RHF","basis":"STO-3G"}"#),
            &points,
        )
        .expect("potential");
        let polarised = scf_potential(
            &ctx,
            &water(
                r#"{"method":"RHF","basis":"STO-3G","solvent":"cpcm","dielectric":78.39,"cavity":{"frequency":2}}"#,
            ),
            &points,
        )
        .expect("potential");
        assert!(
            polarised
                .iter()
                .zip(&found)
                .all(|(a, b)| (a - b).abs() > 0.0)
        );
    }

    #[test]
    fn a_job_without_an_environment_passes_the_door_untouched() {
        let plain = job("");
        assert!(!requested(&plain));
        assert_eq!(resolve(&plain).expect("resolve"), None);
        validate_request(&plain).expect("door");
        let mut canonical = plain.clone();
        canonicalize(None, &mut canonical);
        assert_eq!(canonical, plain);
        assert_eq!(level(None, "RHF/STO-3G".into()), "RHF/STO-3G");
    }

    #[test]
    fn the_solvent_resolves_to_the_models_settings_and_is_written_back() {
        let spec = job(r#","method":{"solvent":" C-PCM ","dielectric":78.39}"#);
        let environment = resolve(&spec).expect("resolve").expect("an environment");
        let Environment::Solvent(continuum) = &environment else {
            panic!("not a solvent: {environment:?}");
        };
        let settings = &continuum.settings;
        assert_eq!(settings.screening, Screening::Cpcm);
        assert_eq!(settings.epsilon.to_bits(), 78.39_f64.to_bits());
        assert_eq!(settings.cavity, CavitySettings::default());
        let mut canonical = spec.clone();
        canonicalize(Some(&environment), &mut canonical);
        assert_eq!(canonical.method.solvent, "cpcm");
        assert_eq!(canonical.method.dielectric, Some(78.39));
        assert_eq!(
            canonical.method.cavity,
            Some(CavitySpec {
                radius_scale: Some(cavity::DEFAULT_RADIUS_SCALE),
                frequency: Some(cavity::DEFAULT_FREQUENCY),
            })
        );
        // The canonical document resolves to itself.
        assert_eq!(
            resolve(&canonical).expect("resolve"),
            Some(environment.clone())
        );
        assert_eq!(
            level(Some(&environment), "B3LYP/6-31G".into()),
            "B3LYP+C-PCM/6-31G"
        );

        let cosmo =
            job(r#","method":{"solvent":"COSMO","dielectric":2.0,"cavity":{"frequency":2}}"#);
        let Some(Environment::Solvent(Continuum { settings, .. })) =
            resolve(&cosmo).expect("resolve")
        else {
            panic!("not a solvent");
        };
        assert_eq!(settings.screening, Screening::Cosmo);
        assert_eq!(settings.cavity.frequency, 2);
        assert!((settings.cavity.radius_scale - cavity::DEFAULT_RADIUS_SCALE).abs() < 1e-15);
    }

    #[test]
    fn malformed_solvent_controls_are_refused_by_field() {
        for (body, field, phrase) in [
            (
                r#","method":{"solvent":"cpcm"}"#,
                "method.dielectric",
                "C-PCM",
            ),
            (
                r#","method":{"solvent":"cosmo"}"#,
                "method.dielectric",
                "COSMO",
            ),
            (
                r#","method":{"dielectric":78.39}"#,
                "method.dielectric",
                "implicit-solvent",
            ),
            (
                r#","method":{"cavity":{"frequency":3}}"#,
                "method.cavity",
                "implicit-solvent",
            ),
            (
                r#","method":{"solvent":"water","dielectric":78.39}"#,
                "method.solvent",
                "names the model, not the solvent",
            ),
            (
                r#","method":{"solvent":"cpcm","dielectric":0.5}"#,
                "method.dielectric",
                "at least 1",
            ),
            (
                r#","method":{"solvent":"cpcm","dielectric":80,"cavity":{"radius_scale":0.0}}"#,
                "method.cavity.radius_scale",
                "C-PCM",
            ),
            (
                r#","method":{"solvent":"cpcm","dielectric":80,"cavity":{"frequency":0}}"#,
                "method.cavity.frequency",
                "between 1 and",
            ),
            (
                r#","method":{"solvent":"cpcm","dielectric":80,"cavity":{"frequency":17}}"#,
                "method.cavity.frequency",
                "between 1 and",
            ),
        ] {
            let error = validate_request(&job(body)).expect_err(body);
            let QError::InvalidInput {
                field: got,
                message,
            } = &error
            else {
                panic!("{body}: {error:?}");
            };
            assert_eq!(got, field, "{body}");
            assert!(message.contains(phrase), "{body}: {message}");
        }
        // SMD names its solvent: a dielectric constant alone is not one.
        let smd = validate_request(&job(r#","method":{"solvent":"SMD","dielectric":78.39}"#))
            .expect_err("smd");
        let QError::InvalidInput { field, .. } = &smd else {
            panic!("{smd:?}");
        };
        assert_eq!(field, "method.smd_solvent");
    }

    #[test]
    fn smd_resolves_to_the_models_settings_and_is_written_back() {
        let water = job(r#","method":{"solvent":" SMD ","smd_solvent":"Water"}"#);
        let environment = resolve(&water).expect("resolve").expect("an environment");
        let Environment::Smd(model) = &environment else {
            panic!("not SMD: {environment:?}");
        };
        assert_eq!(
            model.settings,
            smd::Settings::new(smd::Solvent::named("water").unwrap())
        );
        let mut canonical = water.clone();
        canonicalize(Some(&environment), &mut canonical);
        assert_eq!(canonical.method.solvent, "smd");
        assert_eq!(canonical.method.smd_solvent.as_deref(), Some("water"));
        assert_eq!(canonical.method.dielectric, Some(smd::WATER_DIELECTRIC));
        assert_eq!(
            canonical.method.smd_electrostatics.as_deref(),
            Some("iefpcm")
        );
        assert_eq!(
            resolve(&canonical).expect("resolve"),
            Some(environment.clone())
        );
        assert_eq!(
            level(Some(&environment), "PBE/6-31G".into()),
            "PBE+SMD/6-31G"
        );

        let descriptors = job(
            r#","method":{"solvent":"smd","smd_electrostatics":"C-PCM","cavity":{"frequency":3},"smd":{"dielectric":2.0,"refractive_index":1.4,"acidity":0.0,"basicity":0.1,"surface_tension":38.0,"aromatic_carbon_fraction":0.5,"halogen_fraction":0.0}}"#,
        );
        let Some(Environment::Smd(model)) = resolve(&descriptors).expect("resolve") else {
            panic!("not SMD");
        };
        let settings = model.settings;
        assert_eq!(settings.electrostatics, smd::Electrostatics::Cpcm);
        assert_eq!(settings.frequency, 3);
        assert!(
            matches!(settings.solvent, smd::Solvent::Descriptors(d) if d.epsilon.to_bits() == 2.0_f64.to_bits())
        );
        let mut canonical = descriptors.clone();
        canonicalize(Some(&Environment::Smd(model.clone())), &mut canonical);
        assert_eq!(canonical.method.dielectric, None);
        assert_eq!(
            level(Some(&Environment::Smd(model)), "RHF/STO-3G".into()),
            "RHF+SMD(C-PCM)/STO-3G"
        );
    }

    #[test]
    fn smd_requests_the_model_cannot_serve_are_refused_by_name() {
        for (body, code, phrase) in [
            (
                r#","method":{"solvent":"smd","smd_solvent":"unobtainium"}"#,
                "UNSUPPORTED",
                "unobtainium",
            ),
            (
                r#","method":{"solvent":"smd","smd_solvent":"acetonitrile","dielectric":30}"#,
                "INVALID_INPUT",
                "carries its own dielectric constant",
            ),
            (
                r#","method":{"solvent":"smd","smd_solvent":"water","cavity":{"radius_scale":1.2}}"#,
                "UNSUPPORTED",
                "radius_scale",
            ),
            (
                r#","method":{"solvent":"cpcm","dielectric":80,"smd_solvent":"water"}"#,
                "INVALID_INPUT",
                "SMD model only",
            ),
            (
                r#","method":{"solvent":"smd","smd_solvent":"water","smd_electrostatics":"cosmo"}"#,
                "INVALID_INPUT",
                "cosmo",
            ),
            (
                r#","method":{"solvent":"smd","smd_solvent":"water","dielectric":0.5}"#,
                "INVALID_INPUT",
                "SMD solvent",
            ),
            (
                r#","method":{"solvent":"smd","smd_solvent":"water","smd_radii":"smd18","continuum":{"solver":"krylov"}},"task":{"prop":"gradient"}"#,
                "UNSUPPORTED",
                "smd18",
            ),
        ] {
            let error = validate_request(&job(body)).expect_err(body);
            assert_eq!(error.code(), code, "{body}: {error}");
            assert!(error.to_string().contains(phrase), "{body}: {error}");
        }
        let error = validate_request(&job(
            r#","method":{"solvent":"smd","dielectric":3.0,"smd":{"dielectric":2.0,"refractive_index":1.4,"acidity":0.0,"basicity":0.1,"surface_tension":38.0,"aromatic_carbon_fraction":0.5,"halogen_fraction":0.0}}"#,
        ))
        .expect_err("two dielectric constants");
        let QError::InvalidInput { field, .. } = &error else {
            panic!("{error:?}");
        };
        assert_eq!(field, "method.dielectric");
        let error = validate_request(&job(
            r#","method":{"solvent":"smd","smd":{"dielectric":2.0,"refractive_index":0.4,"acidity":0.0,"basicity":0.1,"surface_tension":38.0,"aromatic_carbon_fraction":0.5,"halogen_fraction":0.0}}"#,
        ))
        .expect_err("refractive index below one");
        let QError::InvalidInput { field, .. } = &error else {
            panic!("{error:?}");
        };
        assert_eq!(field, "method.smd.refractive_index");
    }

    #[test]
    fn smd_elements_outside_its_table_are_refused_at_plan_time() {
        let ctx = Ctx::new();
        let environment = Environment::Smd(smd_water());
        let lithium = JobSpec::from_json(r#"{"mol":{"geom":"Li 0 0 0\nH 0 0 1.6"}}"#).unwrap();
        let mol = crate::settings::molecule_of(&lithium).expect("molecule");
        let error = workspace_bytes(&ctx, Some(&environment), &mol, 6).expect_err("Li");
        assert_eq!(error.code(), "UNSUPPORTED");
        assert!(error.to_string().contains("Li"), "{error}");
        let water =
            JobSpec::from_json(r#"{"mol":{"geom":"O 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59"}}"#)
                .unwrap();
        let mol = crate::settings::molecule_of(&water).expect("molecule");
        let k = smd_elements(&ctx, &mol, &smd_water()).expect("elements") as u64;
        assert_eq!(
            workspace_bytes(&ctx, Some(&environment), &mol, 7).expect("bytes"),
            32 * k * k + 8 * k * 28
        );
    }

    #[test]
    fn the_embedding_resolves_to_bohr_in_either_unit_and_is_written_back() {
        let bohr =
            job(r#","embedding":{"unit":"Bohr","charges":[{"position":[0,0,10],"charge":-0.5}]}"#);
        let environment = resolve(&bohr).expect("resolve").expect("an environment");
        assert_eq!(
            environment,
            Environment::Embedding {
                charges: vec![PointCharge {
                    position: [0.0, 0.0, 10.0],
                    charge: -0.5
                }],
                exponents: None
            }
        );
        let mut canonical = bohr.clone();
        canonicalize(Some(&environment), &mut canonical);
        let block = canonical.embedding.as_ref().expect("block");
        assert_eq!(block.unit, "bohr");
        assert_eq!(block.schema.as_deref(), Some(embedding::CONTRACT_SCHEMA));
        assert_eq!(
            resolve(&canonical).expect("resolve"),
            Some(environment.clone())
        );
        assert_eq!(
            level(Some(&environment), "RHF/STO-3G".into()),
            "RHF+point-charges/STO-3G"
        );

        let angstrom =
            job(r#","embedding":{"unit":"angstrom","charges":[{"position":[0,0,1],"charge":1}]}"#);
        let Some(Environment::Embedding { charges, .. }) = resolve(&angstrom).expect("resolve")
        else {
            panic!("not an embedding");
        };
        assert_eq!(
            charges[0].position[2].to_bits(),
            Length::angstrom(1.0).as_bohr().to_bits()
        );
    }

    #[test]
    fn malformed_embeddings_are_refused_by_field() {
        for (body, field) in [
            (
                r#","embedding":{"unit":"nm","charges":[{"position":[0,0,1],"charge":1}]}"#,
                "embedding.unit",
            ),
            (
                r#","embedding":{"unit":"bohr","charges":[]}"#,
                "embedding.charges",
            ),
            (
                r#","embedding":{"schema":"someone.else/1","unit":"bohr","charges":[{"position":[0,0,1],"charge":1}]}"#,
                "embedding.schema",
            ),
        ] {
            let error = validate_request(&job(body)).expect_err(body);
            let QError::InvalidInput {
                field: got,
                message,
            } = &error
            else {
                panic!("{body}: {error:?}");
            };
            assert_eq!(got, field, "{body}");
            assert!(message.contains("point-charge embedding"), "{message}");
        }
        let mut many =
            job(r#","embedding":{"unit":"bohr","charges":[{"position":[0,0,9],"charge":0.1}]}"#);
        let block = many.embedding.as_mut().expect("block");
        let one = block.charges[0];
        block.charges = vec![one; MAX_EMBEDDING_CHARGES + 1];
        let error = validate_request(&many).expect_err("too many");
        assert_eq!(error.code(), "UNSUPPORTED");
        assert!(error.to_string().contains("4097 charges"));
        many.embedding.as_mut().expect("block").charges[7].charge = f64::NAN;
        many.embedding.as_mut().expect("block").charges.truncate(8);
        assert_eq!(
            validate_request(&many).expect_err("nan").code(),
            "INVALID_INPUT"
        );
    }

    #[test]
    fn the_level_suffix_survives_a_method_part_without_a_basis() {
        let environment = continuum(cpcm::Settings {
            screening: Screening::Cosmo,
            ..cpcm::Settings::new(4.0)
        });
        assert_eq!(level(Some(&environment), "RHF".into()), "RHF+COSMO");
    }

    #[test]
    fn the_plan_bytes_are_the_documented_tables() {
        let ctx = Ctx::new();
        let mol = crate::settings::molecule_of(&job("")).expect("molecule");
        assert_eq!(workspace_bytes(&ctx, None, &mol, 10).expect("bytes"), 0);
        let embedding = Environment::Embedding {
            charges: vec![PointCharge {
                position: [0.0, 0.0, 9.0],
                charge: 1.0,
            }],
            exponents: None,
        };
        assert_eq!(
            workspace_bytes(&ctx, Some(&embedding), &mol, 10).expect("bytes"),
            800
        );
        let settings = cpcm::Settings {
            cavity: CavitySettings {
                radius_scale: 1.2,
                frequency: 2,
            },
            ..cpcm::Settings::new(78.39)
        };
        let elements = cavity::run(&ctx, &mol, settings.cavity)
            .expect("cavity")
            .len() as u64;
        assert!(elements > 0 && elements <= 2 * 42);
        assert_eq!(
            workspace_bytes(&ctx, Some(&continuum(settings)), &mol, 10).expect("bytes"),
            8 * elements * elements + 8 * elements * 55
        );
        let text = cost_unknown(&ctx, &continuum(settings), &mol, 10, "energy").expect("text");
        assert!(text.contains(&format!("{elements} elements over 10 basis functions")));
        assert!(text.contains("is not quoted"));
    }
}
