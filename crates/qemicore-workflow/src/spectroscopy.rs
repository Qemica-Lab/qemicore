//! Magnetic-resonance and spin–orbit spectroscopy jobs: `task.prop =
//! "nmr"`, `"hyperfine"`, `"gshift"` and `"soc"`.
//!
//! The methods live in [`qemicore_props::nmr`], [`qemicore_props::hyperfine`],
//! [`qemicore_props::gtensor`] and [`qemicore_props::soc`], each with its own
//! card. This module is the job layer's side of them: which requests name
//! one, which of those this build runs, and how a converged reference
//! becomes the `spectroscopy` block a result carries.
//!
//! # What runs
//!
//! | `task.prop` | reference | what |
//! |---|---|---|
//! | `nmr` | RHF; RKS (LDA, GGA or global hybrid) | shielding tensors, GIAO or common origin, coupled or not |
//! | `hyperfine` | UHF, UKS, ROHF | Fermi-contact and spin-dipolar tensors in MHz |
//! | `gshift` | UHF, UKS, ROHF | `Δg_RMC` and the one-electron `Δg_GC` (partial) |
//! | `gshift` with `spin_orbit` | UHF, UKS (UKS with a common origin) | the full `g`-tensor: `Δg_RMC`, `Δg_GC(1e)` and `Δg_SO/OZ` |
//! | `soc` | RHF (CIS or CASCI), RKS (TDA) | SOC elements in cm⁻¹, mixed states, phosphorescence |
//! | `soc` | X2C-RHF, point nuclei (CIS or CASCI over the sf-X2C core) | the same, between spin-free X2C states |
//!
//! # How a job runs
//!
//! A spectroscopy job is its energy job plus one property. The energy job —
//! the same document with `task.prop = "energy"`, the property's block
//! dropped and, for SOC by CASCI, the active space with it — runs through
//! the ordinary route unchanged, so its energy, budget, populations and
//! exports are what that job's are. The reference is then reconverged with
//! the energy job's resolved settings (the same functional, grid and Fock
//! build, so the same orbitals to the bit) and handed to the property. The
//! run id is the content hash of the canonical spectroscopy document: the
//! energy job's canonical document with the property and its resolved block
//! written back.
//!
//! The property's own error budget travels with it, in its own unit, under
//! `spectroscopy.<property>.errors`; it is never summed with `unc`, the
//! energy's budget.
//!
//! # What is refused, and where
//!
//! By name, in `validate_request`, which every entry point calls before it
//! routes the job: open-shell shieldings, a closed-shell hyperfine or `g`-shift job, the full
//! `g`-tensor of an ROHF reference and with London orbitals on a Kohn–Sham
//! one, SOC between full-TDDFT states,
//! open-shell SOC, CASCI on a Kohn–Sham reference, meta-GGA, range-separated
//! and nonlocal functionals, correlated methods, a cell, every Hamiltonian
//! but the all-electron non-relativistic one in the gas phase (SOC alone
//! also takes the closed-shell point-nuclear sf-X2C-1e RHF), density
//! fitting and Cholesky factorization, the accuracy contract, a basis-set
//! ladder, and every block of these properties on a job that does not ask
//! for it.

mod soc;

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::{ActiveSpaceSpec, JobSpec};
use qemicore_common::schema::plan::PlanDocument;
use qemicore_common::schema::remediation::{PatchOp, Remediation};
use qemicore_common::schema::result::{CalcResult, Status};
use qemicore_common::schema::spectroscopy::{
    GShiftResult, GShiftSpec, GTensorInfo, HyperfineNucleusInfo, HyperfineResult, HyperfineSpec,
    NmrResult, NmrShieldingInfo, NmrSpec, NucleusSpec, PrincipalInfo, PropertyBudgetInfo, SocSpec,
    SpectroscopyResult,
};
use qemicore_common::units::BOHR_PER_ANGSTROM;
use qemicore_common::{QError, Result};
use qemicore_dft::contribution::XcContribution;
use qemicore_ints::magnetic::Gauge;
use qemicore_ints::{IntegralEngine, MdEngine};
use qemicore_mol::Molecule;
use qemicore_props::spectroscopy::{Principal, PropertyBudget, isotopes};
use qemicore_props::{gtensor, hyperfine, nmr};
use qemicore_scf::fock::FockContribution;
use qemicore_scf::{rhf, rohf, uhf};

use crate::execute::{Exports, Flavour, flavour_for, select_functional};

/// The properties of this module, in the order the capabilities list them.
pub const PROPERTIES: [&str; 4] = ["nmr", "hyperfine", "gshift", "soc"];

/// The written-back name of London orbitals.
pub const GIAO: &str = "giao";

/// Default singlet and triplet counts of a TDA job, and roots of a CASCI one.
const DEFAULT_SINGLETS: u32 = 3;
const DEFAULT_TRIPLETS: u32 = 3;
const DEFAULT_ROOTS: u32 = 4;
/// Largest state count of either kind a job may ask for.
const MAX_STATES: u32 = 20;

/// Which property a job asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Nmr,
    Hyperfine,
    GShift,
    Soc,
}

impl Kind {
    fn parse(prop: &str) -> Option<Self> {
        Some(match prop {
            "nmr" => Self::Nmr,
            "hyperfine" => Self::Hyperfine,
            "gshift" => Self::GShift,
            "soc" => Self::Soc,
            _ => return None,
        })
    }

    fn prop(self) -> &'static str {
        match self {
            Self::Nmr => PROPERTIES[0],
            Self::Hyperfine => PROPERTIES[1],
            Self::GShift => PROPERTIES[2],
            Self::Soc => PROPERTIES[3],
        }
    }

    fn subject(self) -> String {
        let what = match self {
            Self::Nmr => "NMR shieldings",
            Self::Hyperfine => "hyperfine coupling tensors",
            Self::GShift => "the spin-orbit-free g-shift",
            Self::Soc => "spin-orbit coupling",
        };
        format!("{what} (task.prop = {:?})", self.prop())
    }
}

/// The property a job asks for, if it asks for one of these.
pub(crate) fn requested(spec: &JobSpec) -> Option<Kind> {
    Kind::parse(spec.task.prop.as_str())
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

/// A gauge as the job wrote it, parsed: London orbitals, or a common origin
/// in Bohr; with the spelling written back (`origin` in the Ångström the job
/// wrote).
fn gauge(
    block: &str,
    name: Option<&str>,
    origin: Option<[f64; 3]>,
) -> Result<(Gauge, String, Option<[f64; 3]>)> {
    let field = format!("task.{block}.gauge");
    match name.map(str::to_ascii_lowercase).as_deref() {
        None | Some("giao" | "london") => {
            if origin.is_some() {
                return Err(invalid(
                    &format!("task.{block}.origin"),
                    "a common gauge origin is read by gauge = \"common\" and by no other; \
                     London orbitals have none. Remove it, or set gauge = \"common\""
                        .into(),
                ));
            }
            Ok((Gauge::London, GIAO.into(), None))
        }
        Some("common") => {
            let Some(origin) = origin else {
                return Err(invalid(
                    &format!("task.{block}.origin"),
                    "gauge = \"common\" needs the origin, three numbers in Ångström; none is \
                     assumed"
                        .into(),
                ));
            };
            if origin.iter().any(|v| !v.is_finite()) {
                return Err(invalid(
                    &format!("task.{block}.origin"),
                    "a common origin is three finite numbers".into(),
                ));
            }
            Ok((
                Gauge::Common(origin.map(|v| v * BOHR_PER_ANGSTROM)),
                "common".into(),
                Some(origin),
            ))
        }
        Some(other) => Err(invalid(
            &field,
            format!("expected \"giao\" (London orbitals) or \"common\" with origin; got {other:?}"),
        )),
    }
}

/// The SOC states a job names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum States {
    /// TDA (CIS on Hartree–Fock) singlets and triplets.
    Tda { singlets: u32, triplets: u32 },
    /// The lowest CASCI roots of the `M_S = 0` sector.
    Casci {
        roots: u32,
        electrons: u32,
        orbitals: u32,
    },
}

/// The SOC operator a job names: the library's, by its own spellings.
pub(crate) use qemicore_props::soc::ao_operator::Kind as Operator;

/// A SOC request, resolved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SocControls {
    pub(crate) states: States,
    pub(crate) operator: Operator,
    pub(crate) temperature: f64,
    /// The states are spin-free X2C ones, built over the X2C core of the
    /// closed-shell X2C RHF (`method.method = "X2C-RHF"`).
    pub(crate) x2c: bool,
}

/// A request, resolved against its defaults and the molecule.
#[derive(Debug, Clone)]
enum Controls {
    Nmr {
        gauge: Gauge,
        coupled: bool,
        atoms: Vec<usize>,
    },
    Hyperfine {
        nuclei: Vec<hyperfine::Nucleus>,
    },
    GShift {
        /// The gauge; `None` is a common origin at the electronic charge
        /// centre, found from the reference.
        gauge: Option<Gauge>,
        /// The spin–orbit operator; `Omitted` is the partial shift.
        spin_orbit: gtensor::SpinOrbit,
        /// Whether the full tensor's response is coupled.
        coupled: bool,
    },
    Soc(SocControls),
}

/// The spellings of the `g`-tensor's spin–orbit operators.
const SPIN_ORBIT: [(&str, gtensor::SpinOrbit); 5] = [
    ("omitted", gtensor::SpinOrbit::Omitted),
    ("mean_field", gtensor::SpinOrbit::MeanField),
    ("one_centre", gtensor::SpinOrbit::OneCentre),
    ("one_electron", gtensor::SpinOrbit::OneElectron),
    ("breit_pauli", gtensor::SpinOrbit::BreitPauli),
];

/// The `g`-shift block resolved: the gauge (`None` for the charge centre),
/// its written spelling and origin, the operator and the coupling.
fn gshift_controls(
    block: &GShiftSpec,
) -> Result<(
    Option<Gauge>,
    String,
    Option<[f64; 3]>,
    gtensor::SpinOrbit,
    bool,
)> {
    let spin_orbit = match block.spin_orbit.as_deref() {
        None => gtensor::SpinOrbit::Omitted,
        Some(name) => SPIN_ORBIT
            .iter()
            .find(|(spelling, _)| *spelling == name)
            .map(|(_, operator)| *operator)
            .ok_or_else(|| {
                invalid(
                    "task.gshift.spin_orbit",
                    format!(
                        "expected one of {}; got {name:?}",
                        SPIN_ORBIT
                            .iter()
                            .map(|(n, _)| format!("{n:?}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                )
            })?,
    };
    let full = spin_orbit != gtensor::SpinOrbit::Omitted;
    if !full && block.coupled.is_some() {
        return Err(invalid(
            "task.gshift.coupled",
            "read with a spin-orbit operator (task.gshift.spin_orbit) and by nothing else: the              partial shift solves no response. Remove it, or name the operator"
                .into(),
        ));
    }
    let common = block
        .gauge
        .as_deref()
        .is_some_and(|g| g.eq_ignore_ascii_case("common"));
    let (gauge, written, origin) = if common && block.origin.is_none() {
        (None, "common".to_owned(), None)
    } else {
        let (gauge, written, origin) = gauge("gshift", block.gauge.as_deref(), block.origin)?;
        (Some(gauge), written, origin)
    };
    Ok((
        gauge,
        written,
        origin,
        spin_orbit,
        block.coupled.unwrap_or(true),
    ))
}

/// The energy job a spectroscopy job is built on: the same document with
/// the energy asked for and the property's blocks dropped.
fn energy_spec(spec: &JobSpec) -> JobSpec {
    let mut energy = spec.clone();
    energy.task.prop = "energy".into();
    energy.task.nmr = None;
    energy.task.hyperfine = None;
    energy.task.gshift = None;
    energy.task.soc = None;
    if requested(spec) == Some(Kind::Soc) {
        energy.task.active_space = None;
    }
    energy
}

/// A block of these properties on a job that does not ask for it.
fn refuse_orphans(spec: &JobSpec) -> Result<()> {
    let task = &spec.task;
    for (field, present, prop) in [
        ("task.nmr", task.nmr.is_some(), "nmr"),
        ("task.hyperfine", task.hyperfine.is_some(), "hyperfine"),
        ("task.gshift", task.gshift.is_some(), "gshift"),
        ("task.soc", task.soc.is_some(), "soc"),
    ] {
        if present && task.prop != prop {
            return Err(invalid(
                field,
                format!(
                    "read by task.prop = {prop:?} and by no other; task.prop is {:?}, and a \
                     block accepted and discarded is not offered. Remove it, or ask for {prop:?}",
                    task.prop
                ),
            ));
        }
    }
    Ok(())
}

/// What the property is evaluated in: an isolated molecule, all-electron,
/// non-relativistic, in the gas phase, on exact integrals.
///
/// `x2c_states` is a SOC request on the closed-shell point-nuclear X2C RHF
/// that [`refuse_x2c_soc_reference`] has let through.
fn refuse_other_hamiltonians(spec: &JobSpec, subject: &str, x2c_states: bool) -> Result<()> {
    const HINT: &str = "the magnetic and spin-orbit properties are evaluated for an isolated \
        molecule in the all-electron, non-relativistic, point-nucleus Hamiltonian in the gas \
        phase, on the dense or integral-direct integrals; drop the member";
    let engine = &spec.engine;
    let other = if spec.cell.is_some() {
        Some("a periodic cell")
    } else if !x2c_states && (crate::x2c::requested(spec) || spec.method.nuclei.is_some()) {
        Some("an X2C Hamiltonian or a nuclear model")
    } else if crate::ecp::requested(spec) || spec.method.ecp.is_some() {
        Some("an effective core potential")
    } else if !spec.method.solvent.is_empty()
        || spec.method.dielectric.is_some()
        || spec.method.cavity.is_some()
    {
        Some("a solvent model")
    } else if spec.embedding.is_some() {
        Some("external point charges (embedding)")
    } else if spec.fragmentation.is_some() {
        Some("a fragmentation block")
    } else if engine.interaction.is_some() {
        Some("a retained interaction (engine.interaction)")
    } else if engine.exchange.is_some() || engine.screening.is_some() {
        Some("a supplied two-electron route (engine.exchange or engine.screening)")
    } else if engine.fock.as_deref() == Some("df") {
        Some(
            "density fitting (engine.fock = \"df\"): fitted London integrals are refused by the property and the fitted response has not been validated",
        )
    } else if engine.cholesky_threshold.is_some() {
        Some("a Cholesky-factorized Hamiltonian (engine.cholesky_threshold)")
    } else if spec.task.target.is_some()
        || spec.task.budget.is_some()
        || spec.task.learned.is_some()
    {
        Some(
            "the accuracy contract (task.target, budget or learned), which has no error model for these properties",
        )
    } else if spec.method.basis.contains('[') {
        Some("a basis-set ladder")
    } else if spec.task.excitations.is_some() {
        Some("task.excitations")
    } else if spec.task.counterpoise.is_some() {
        Some("task.counterpoise")
    } else {
        None
    };
    match other {
        Some(other) => Err(refuse(format!("{subject} with {other}"), HINT)),
        None => Ok(()),
    }
}

/// Whether a request is SOC between spin-free X2C states: `task.prop =
/// "soc"` on an X2C method (the door below refuses every X2C method but
/// `X2C-RHF` and every nuclear model but point nuclei).
fn x2c_states(spec: &JobSpec, kind: Kind) -> bool {
    kind == Kind::Soc && crate::x2c::requested(spec)
}

/// SOC on a spin-free X2C reference: the closed-shell X2C RHF with point
/// nuclei only. The TDA (CIS) and CASCI states are built over its X2C core
/// Hamiltonian (`tddft::Molecular::x2c`, the core handed to the active-space
/// builder); an X2C Kohn–Sham, open-shell or finite-nucleus reference has no
/// such states here.
fn refuse_x2c_soc_reference(spec: &JobSpec, kind: Kind, subject: &str) -> Result<()> {
    if !x2c_states(spec, kind) {
        return Ok(());
    }
    if !spec.method.method.eq_ignore_ascii_case(crate::x2c::METHOD) {
        return Err(refuse(
            format!(
                "{subject} on a spin-free X2C reference other than the closed-shell X2C-RHF \
                 (method.method = {:?})",
                spec.method.method
            ),
            "the spin-free X2C TDA (CIS) and CASCI states are built on the closed-shell X2C \
             Hartree-Fock reference; X2C Kohn-Sham and open-shell X2C references have none here: \
             method.method = \"X2C-RHF\" for a closed shell",
        ));
    }
    if matches!(
        spec.method.nuclei,
        Some(qemicore_common::schema::job::NucleiSpec::Gaussian { .. })
    ) {
        return Err(refuse(
            format!("{subject} between spin-free X2C states with a Gaussian nuclear model"),
            "the spin-orbit operators (qemicore_props::soc::ao_operator) are built with point \
             nuclei, and states over a finite-nucleus core would meet a point-nucleus operator; \
             drop method.nuclei",
        ));
    }
    Ok(())
}

/// The method: a Hartree–Fock or Kohn–Sham determinant (or the X2C RHF one
/// that [`refuse_x2c_soc_reference`] has let through).
fn refuse_other_methods(spec: &JobSpec, subject: &str, x2c_states: bool) -> Result<()> {
    let method = spec.method.method.to_ascii_uppercase();
    if x2c_states || matches!(method.as_str(), "HF" | "RHF" | "UHF" | "ROHF") {
        return Ok(());
    }
    Err(refuse(
        format!("{subject} with method.method = {:?}", spec.method.method),
        "the property is evaluated on a Hartree-Fock or Kohn-Sham determinant: method.method = \
         \"HF\", \"RHF\", \"UHF\" or \"ROHF\", with method.functional for Kohn-Sham. Correlated \
         response properties are not implemented",
    ))
}

/// The functional, when there is one: global hybrids and pure functionals
/// only. Returns its exact-exchange fraction.
fn functional_fraction(spec: &JobSpec, subject: &str) -> Result<Option<f64>> {
    if spec.method.functional.is_empty() && spec.method.xc.is_none() {
        return Ok(None);
    }
    if crate::mean_field::named(spec).is_some() {
        return Err(refuse(
            format!("{subject} with the functional {}", spec.method.functional),
            "SCAN has no response kernel and wB97M-V runs on a supplied interaction; name an \
             LDA, GGA or global hybrid (PBE, PBE0, B3LYP)",
        ));
    }
    let Some((label, functional)) = select_functional(spec, &mut Vec::new())? else {
        return Ok(None);
    };
    let what = if functional.needs_kinetic() {
        Some("a meta-GGA")
    } else if functional.range_separation().is_some() {
        Some("a range-separated hybrid")
    } else if functional.nonlocal_correlation().is_some() {
        Some("nonlocal correlation")
    } else {
        None
    };
    if let Some(what) = what {
        return Err(refuse(
            format!("{subject} with {label}, {what}"),
            "the magnetic response takes an LDA or GGA functional with a global exact-exchange \
             fraction; name PBE, PBE0 or B3LYP",
        ));
    }
    Ok(Some(functional.exact_exchange()))
}

/// The door: every request naming one of these properties, refused by name
/// for everything this build does not compute with it, and every block of
/// theirs on a job that does not ask for it.
///
/// # Errors
/// [`QError::Unsupported`] naming the property and what it cannot be
/// combined with; [`QError::InvalidInput`] naming the field for an orphaned
/// block, a member the property does not read, an unknown spelling and a
/// value out of range.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    refuse_orphans(spec)?;
    let Some(kind) = requested(spec) else {
        return Ok(());
    };
    let subject = kind.subject();
    refuse_x2c_soc_reference(spec, kind, &subject)?;
    let x2c_states = x2c_states(spec, kind);
    refuse_other_hamiltonians(spec, &subject, x2c_states)?;
    refuse_other_methods(spec, &subject, x2c_states)?;
    let fraction = functional_fraction(spec, &subject)?;
    let closed = spec.mol.mult == 1;
    let method = spec.method.method.to_ascii_uppercase();
    if kind != Kind::Soc && spec.task.active_space.is_some() {
        return Err(invalid(
            "task.active_space",
            format!("{subject} reads no active space; remove it"),
        ));
    }
    match kind {
        Kind::Nmr => {
            if !closed || matches!(method.as_str(), "UHF" | "ROHF") {
                return Err(refuse(
                    format!("{subject} of an open shell or an unrestricted reference"),
                    "shieldings are implemented for a closed-shell restricted reference (RHF or \
                     RKS); paramagnetic (open-shell) NMR is not",
                ));
            }
            let block = spec.task.nmr.clone().unwrap_or_default();
            gauge("nmr", block.gauge.as_deref(), block.origin)?;
        }
        Kind::Hyperfine | Kind::GShift => {
            if closed {
                return Err(refuse(
                    format!("{subject} of a closed-shell molecule (multiplicity 1)"),
                    "a closed shell has no spin density and so no first-order hyperfine \
                     coupling or g-shift; give the molecule's multiplicity (mol.mult) and an \
                     open-shell reference (UHF, ROHF or UKS)",
                ));
            }
            if method == "RHF" {
                return Err(refuse(
                    format!("{subject} with method.method = \"RHF\""),
                    "an open shell needs method.method = \"UHF\", \"ROHF\" or \"HF\"",
                ));
            }
            if kind == Kind::GShift {
                let block = spec.task.gshift.clone().unwrap_or_default();
                let (gauge, _, _, spin_orbit, _) = gshift_controls(&block)?;
                if spin_orbit != gtensor::SpinOrbit::Omitted {
                    if method == "ROHF" {
                        return Err(refuse(
                            format!(
                                "the full g-tensor (Delta g_SO/OZ, task.gshift.spin_orbit = \
                                 {:?}) of an ROHF reference",
                                spin_orbit.name()
                            ),
                            "the spin-orbit/orbital-Zeeman response is solved on an \
                             unrestricted determinant; set method.method = \"UHF\" (or UKS with \
                             a functional), or spin_orbit = \"omitted\" for the partial shift",
                        ));
                    }
                    if fraction.is_some() && gauge == Some(Gauge::London) {
                        return Err(refuse(
                            "the full g-tensor with London orbitals (GIAO) and a Kohn-Sham \
                             reference"
                                .into(),
                            "the London derivative of the exchange-correlation response is not \
                             implemented; set task.gshift.gauge = \"common\" (the electronic \
                             charge centre, or task.gshift.origin), or run UHF for GIAO",
                        ));
                    }
                }
            }
            if kind == Kind::Hyperfine
                && let Some(nuclei) = spec.task.hyperfine.as_ref().and_then(|h| h.nuclei.as_ref())
            {
                for (i, n) in nuclei.iter().enumerate() {
                    if nuclei[..i].iter().any(|m| m.atom == n.atom) {
                        return Err(invalid(
                            "task.hyperfine.nuclei",
                            format!("atom {} is named twice", n.atom),
                        ));
                    }
                }
            }
        }
        Kind::Soc => {
            soc_controls(spec, fraction.is_some())?;
        }
    }
    Ok(())
}

/// The SOC controls of a request, resolved against their defaults.
#[allow(
    clippy::too_many_lines,
    reason = "one arm per property or kind of state"
)]
fn soc_controls(spec: &JobSpec, kohn_sham: bool) -> Result<SocControls> {
    let subject = Kind::Soc.subject();
    if spec.mol.mult != 1
        || spec.method.method.eq_ignore_ascii_case("UHF")
        || spec.method.method.eq_ignore_ascii_case("ROHF")
    {
        return Err(qemicore_props::soc::OutOfScope::OpenShellReference.refusal());
    }
    let block = spec.task.soc.clone().unwrap_or_default();
    let states = block
        .states
        .as_deref()
        .unwrap_or("tda")
        .to_ascii_lowercase();
    let states = match states.as_str() {
        "tda" | "cis" => {
            if states == "cis" && kohn_sham {
                return Err(invalid(
                    "task.soc.states",
                    "CIS is the Tamm-Dancoff approximation on Hartree-Fock; with a functional \
                     the states are \"tda\""
                        .into(),
                ));
            }
            if block.roots.is_some() {
                return Err(invalid(
                    "task.soc.roots",
                    "the root count of CASCI states; TDA states are counted by singlets and \
                     triplets. Remove it"
                        .into(),
                ));
            }
            if spec.task.active_space.is_some() {
                return Err(invalid(
                    "task.active_space",
                    "read by task.soc.states = \"casci\"; TDA states have none. Remove it".into(),
                ));
            }
            let singlets = block.singlets.unwrap_or(DEFAULT_SINGLETS);
            let triplets = block.triplets.unwrap_or(DEFAULT_TRIPLETS);
            if singlets > MAX_STATES || triplets == 0 || triplets > MAX_STATES {
                return Err(invalid(
                    "task.soc",
                    format!(
                        "0 to {MAX_STATES} singlets and 1 to {MAX_STATES} triplets; got \
                         {singlets} and {triplets}"
                    ),
                ));
            }
            States::Tda { singlets, triplets }
        }
        "casci" => {
            if kohn_sham {
                return Err(refuse(
                    format!("{subject} between CASCI states on a Kohn-Sham reference"),
                    "CASCI is built on Hartree-Fock orbitals; drop method.functional, or use \
                     task.soc.states = \"tda\"",
                ));
            }
            for (field, set) in [
                ("task.soc.singlets", block.singlets.is_some()),
                ("task.soc.triplets", block.triplets.is_some()),
            ] {
                if set {
                    return Err(invalid(
                        field,
                        "a count of TDA states; CASCI states are counted by roots. Remove it"
                            .into(),
                    ));
                }
            }
            let Some(space) = spec.task.active_space.as_ref() else {
                return Err(invalid(
                    "task.active_space",
                    "SOC between CASCI states needs the active space: task.active_space = \
                     {electrons, orbitals}"
                        .into(),
                ));
            };
            let window = space.selection.as_deref().is_none_or(|s| s == "window");
            if !window
                || space.construction.is_some()
                || space.diagnostic.is_some()
                || space.atomic_orbitals.is_some()
                || space.threshold.is_some()
            {
                return Err(refuse(
                    format!("{subject} with an active space other than the canonical window"),
                    "the CASCI states are built in the window of canonical Hartree-Fock orbitals \
                     nearest the Fermi level: give electrons and orbitals only",
                ));
            }
            if space.electrons == 0 || space.orbitals == 0 || space.orbitals > 16 {
                return Err(invalid(
                    "task.active_space",
                    format!(
                        "electrons and orbitals, at most 16 orbitals; got ({}e, {}o)",
                        space.electrons, space.orbitals
                    ),
                ));
            }
            let roots = block.roots.unwrap_or(DEFAULT_ROOTS);
            if roots == 0 || roots > MAX_STATES {
                return Err(invalid(
                    "task.soc.roots",
                    format!("1 to {MAX_STATES} roots; got {roots}"),
                ));
            }
            States::Casci {
                roots,
                electrons: space.electrons,
                orbitals: space.orbitals,
            }
        }
        "tddft" | "full" | "rpa" | "casida" => {
            return Err(qemicore_props::soc::OutOfScope::QuadraticResponse.refusal());
        }
        other => {
            return Err(invalid(
                "task.soc.states",
                format!("expected \"tda\", \"cis\" or \"casci\"; got {other:?}"),
            ));
        }
    };
    let x2c = crate::x2c::requested(spec);
    let operator = match block.operator.as_deref() {
        // The picture-changed SOMF operator is the consistent partner of
        // spin-free X2C states; the Breit-Pauli one of nonrelativistic ones.
        None if x2c => Operator::X2cSomf,
        None => Operator::Somf,
        Some(name) => Operator::parse(name).ok_or_else(|| {
            invalid(
                "task.soc.operator",
                format!(
                    "expected one of {}; got {name:?}",
                    Operator::ALL
                        .iter()
                        .map(|k| k.name())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )
        })?,
    };
    let temperature = block
        .temperature
        .unwrap_or(qemicore_props::soc::DEFAULT_TEMPERATURE);
    if !(temperature.is_finite() && temperature >= 0.0) {
        return Err(invalid(
            "task.soc.temperature",
            format!("a finite temperature in kelvin, zero or above; got {temperature}"),
        ));
    }
    Ok(SocControls {
        states,
        operator,
        temperature,
        x2c,
    })
}

/// A spectroscopy request, resolved.
struct Resolved {
    kind: Kind,
    /// The energy job it is built on, as the request spells it.
    energy: JobSpec,
    /// The canonical spectroscopy document: what is hashed.
    canonical: JobSpec,
    controls: Controls,
}

#[allow(
    clippy::too_many_lines,
    reason = "one arm per property or kind of state"
)]
fn resolve(spec: &JobSpec) -> Result<Resolved> {
    validate_request(spec)?;
    let kind = requested(spec).ok_or_else(|| QError::Internal {
        location: "spectroscopy::resolve".into(),
        message: "a job without a spectroscopy property was routed here".into(),
    })?;
    let energy = energy_spec(spec);
    let mut canonical = crate::settings::canonical_spec(&energy)?;
    let mol = crate::settings::molecule_of(&canonical)?;
    let controls = match kind {
        Kind::Nmr => {
            let block = spec.task.nmr.clone().unwrap_or_default();
            let (gauge, written, origin) = gauge("nmr", block.gauge.as_deref(), block.origin)?;
            let atoms = match block.atoms {
                Some(atoms) => {
                    for (i, &atom) in atoms.iter().enumerate() {
                        if atom >= mol.atoms.len() || atoms[..i].contains(&atom) {
                            return Err(invalid(
                                "task.nmr.atoms",
                                format!(
                                    "atom {atom} is out of range (the molecule has {}) or named \
                                     twice",
                                    mol.atoms.len()
                                ),
                            ));
                        }
                    }
                    if atoms.is_empty() {
                        return Err(invalid(
                            "task.nmr.atoms",
                            "an empty list asks for nothing; drop it for every atom".into(),
                        ));
                    }
                    atoms
                }
                None => (0..mol.atoms.len()).collect(),
            };
            let coupled = block.coupled.unwrap_or(true);
            canonical.task.nmr = Some(Box::new(NmrSpec {
                gauge: Some(written),
                origin,
                coupled: Some(coupled),
                atoms: Some(atoms.clone()),
            }));
            Controls::Nmr {
                gauge,
                coupled,
                atoms,
            }
        }
        Kind::Hyperfine => {
            let nuclei = match spec.task.hyperfine.as_ref().and_then(|h| h.nuclei.clone()) {
                Some(given) => given
                    .iter()
                    .map(|n| hyperfine::Nucleus {
                        atom: n.atom,
                        mass_number: n.isotope,
                    })
                    .collect(),
                None => hyperfine::every_nucleus(&mol),
            };
            if nuclei.is_empty() {
                return Err(invalid(
                    "task.hyperfine.nuclei",
                    "no nucleus with a magnetic isotope is named or present".into(),
                ));
            }
            let mut written = Vec::with_capacity(nuclei.len());
            for n in &nuclei {
                let atom = mol.atoms.get(n.atom).ok_or_else(|| {
                    invalid(
                        "task.hyperfine.nuclei",
                        format!(
                            "atom {} is out of range (the molecule has {})",
                            n.atom,
                            mol.atoms.len()
                        ),
                    )
                })?;
                let isotope = isotopes::lookup(atom.z, n.mass_number)?;
                written.push(NucleusSpec {
                    atom: n.atom,
                    isotope: Some(isotope.mass_number),
                });
            }
            canonical.task.hyperfine = Some(Box::new(HyperfineSpec {
                nuclei: Some(written),
            }));
            Controls::Hyperfine { nuclei }
        }
        Kind::GShift => {
            let block = spec.task.gshift.clone().unwrap_or_default();
            let (gauge, written, origin, spin_orbit, coupled) = gshift_controls(&block)?;
            let full = spin_orbit != gtensor::SpinOrbit::Omitted;
            canonical.task.gshift = Some(Box::new(GShiftSpec {
                gauge: Some(written),
                origin,
                spin_orbit: Some(spin_orbit.name().into()),
                coupled: full.then_some(coupled),
            }));
            Controls::GShift {
                gauge,
                spin_orbit,
                coupled,
            }
        }
        Kind::Soc => {
            let controls = soc_controls(spec, functional_fraction(spec, "")?.is_some())?;
            let mut block = SocSpec {
                operator: Some(controls.operator.name().into()),
                temperature: Some(controls.temperature),
                ..SocSpec::default()
            };
            match controls.states {
                States::Tda { singlets, triplets } => {
                    block.states = Some("tda".into());
                    block.singlets = Some(singlets);
                    block.triplets = Some(triplets);
                }
                States::Casci {
                    roots,
                    electrons,
                    orbitals,
                } => {
                    block.states = Some("casci".into());
                    block.roots = Some(roots);
                    canonical.task.active_space = Some(ActiveSpaceSpec {
                        construction: None,
                        diagnostic: None,
                        electrons,
                        orbitals,
                        selection: Some("window".into()),
                        atomic_orbitals: None,
                        threshold: None,
                        picked_orbitals: None,
                    });
                }
            }
            canonical.task.soc = Some(Box::new(block));
            Controls::Soc(controls)
        }
    };
    canonical.task.prop = kind.prop().into();
    Ok(Resolved {
        kind,
        energy,
        canonical,
        controls,
    })
}

/// The identity-bearing document of a spectroscopy job.
///
/// # Errors
/// As [`validate_request`], and every refusal of the energy job it is built
/// on.
pub(crate) fn canonical(spec: &JobSpec) -> Result<JobSpec> {
    resolve(spec).map(|r| r.canonical)
}

/// What the property adds to the level's rationale, in the plan and the
/// result alike.
fn describe(resolved: &Resolved) -> String {
    match &resolved.controls {
        Controls::Nmr {
            gauge,
            coupled,
            atoms,
            ..
        } => format!(
            "; then NMR shieldings of {} atom(s) ({}, {}) on the converged reference",
            atoms.len(),
            if *gauge == Gauge::London {
                "GIAO"
            } else {
                "common origin"
            },
            if *coupled { "coupled" } else { "uncoupled" }
        ),
        Controls::Hyperfine { nuclei } => format!(
            "; then first-order hyperfine tensors of {} nucleus/nuclei from the spin density",
            nuclei.len()
        ),
        Controls::GShift {
            spin_orbit: gtensor::SpinOrbit::Omitted,
            ..
        } => "; then the spin-orbit-free g-shift terms (Delta g_RMC, one-electron Delta g_GC) \
              from the spin density; Delta g_SO/OZ is omitted"
            .into(),
        Controls::GShift {
            spin_orbit,
            coupled,
            ..
        } => format!(
            "; then the g-tensor (Delta g_RMC, one-electron Delta g_GC and Delta g_SO/OZ with the \
             {} operator, {} response) on the unrestricted orbitals; the two-electron Delta g_GC \
             is omitted",
            spin_orbit.name(),
            if *coupled { "coupled" } else { "uncoupled" }
        ),
        Controls::Soc(c) => format!(
            "; then spin-orbit coupling by state interaction ({}{}, {} operator)",
            match c.states {
                States::Tda { singlets, triplets } => {
                    format!("{singlets} TDA singlet(s) and {triplets} triplet(s)")
                }
                States::Casci {
                    roots,
                    electrons,
                    orbitals,
                } => format!("{roots} CASCI({electrons}e,{orbitals}o) root(s)"),
            },
            if c.x2c {
                " over the spin-free X2C core"
            } else {
                ""
            },
            c.operator.name()
        ),
    }
}

/// Plan a spectroscopy job: the energy job's plan under the spectroscopy
/// job's identity, with the property in the rationale.
///
/// # Errors
/// As [`canonical`], and the energy job's planning refusals.
pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    let resolved = resolve(spec)?;
    let mut document = crate::plan::plan_with_ctx(ctx, &resolved.energy)?;
    document.run_id = resolved.canonical.content_hash()?.short();
    document.plan.rationale.push_str(&describe(&resolved));
    document.spec = resolved.canonical;
    Ok(document)
}

/// Run a spectroscopy job: its energy job, then the property on the
/// reconverged reference.
///
/// A property that fails after the energy converged — a response solve that
/// stalls, an isotope the table does not have — is a failed result that
/// keeps the energy; a refusal before the run id exists and cancellation are
/// errors.
///
/// # Errors
/// As [`canonical`], and cancellation.
pub(crate) fn execute_with_exports(ctx: &Ctx, spec: &JobSpec) -> Result<(CalcResult, Exports)> {
    let started = Instant::now();
    let resolved = resolve(spec)?;
    let id = resolved.canonical.content_hash()?.short();
    let (mut result, exports) = crate::execute::execute_with_exports(ctx, &resolved.energy)?;
    result.run.id.clone_from(&id);
    result.plan.rationale.push_str(&describe(&resolved));
    if result.status != Status::Fail && result.error.is_none() {
        let stage = ctx.stage(resolved.kind.prop());
        match compute(stage.ctx(), &resolved) {
            Ok(block) => result.spectroscopy = Some(block),
            Err(error @ QError::Cancelled { .. }) => return Err(error),
            Err(error) => {
                result.status = Status::Fail;
                result.error = Some(error);
            }
        }
    }
    result.remediation = crate::remediation::suggest(&result, spec);
    result.run.wall_seconds = started.elapsed().as_secs_f64();
    result.run.intent.clone_from(&spec.task.intent);
    result.run.experiment.clone_from(&spec.task.experiment);
    Ok((result, exports))
}

fn principal(p: &Principal) -> PrincipalInfo {
    PrincipalInfo {
        isotropic: p.isotropic,
        values: p.values,
        anisotropy: p.anisotropy,
        antisymmetry: p.antisymmetry,
    }
}

fn errors(budget: PropertyBudget) -> PropertyBudgetInfo {
    PropertyBudgetInfo {
        unit: budget.unit,
        budget: budget.budget,
    }
}

fn origin(gauge: Gauge) -> Option<[f64; 3]> {
    match gauge {
        Gauge::Common(origin) => Some(origin),
        Gauge::London => None,
    }
}

/// The reference the property is evaluated on, reconverged with the energy
/// job's resolved settings.
struct Reference {
    mol: Molecule,
    basis: BasisSet,
    settings: qemicore_scf::ScfSettings,
    flavour: Flavour,
    xc: Option<XcContribution>,
    /// The functional's exact-exchange fraction.
    fraction: Option<f64>,
}

impl Reference {
    fn prepare(ctx: &Ctx, energy: &JobSpec) -> Result<Self> {
        let settled = crate::settings::resolve(energy)?;
        let spec = &settled.spec;
        let mol = crate::settings::molecule_of(spec)?;
        let basis = BasisSet::build(&spec.method.basis, &mol)?;
        let flavour = flavour_for(
            &spec.method.method.to_ascii_uppercase(),
            spec.mol.mult,
            &mol.occupation()?,
        )?;
        let functional = select_functional(spec, &mut Vec::new())?;
        let fraction = functional.as_ref().map(|(_, f)| f.exact_exchange());
        let xc = match functional {
            Some((_, f)) => Some(XcContribution::new(
                ctx,
                &mol,
                &basis,
                f,
                settled.grid.unwrap_or_default(),
            )?),
            None => None,
        };
        Ok(Self {
            mol,
            basis,
            settings: settled.scf,
            flavour,
            xc,
            fraction,
        })
    }

    fn term(&self) -> Option<&dyn FockContribution> {
        self.xc.as_ref().map(|c| c as &dyn FockContribution)
    }

    fn label(&self) -> &'static str {
        match (self.flavour, self.xc.is_some()) {
            (Flavour::Rhf, false) => "RHF",
            (Flavour::Rhf, true) => "RKS",
            (Flavour::Uhf, false) => "UHF",
            (Flavour::Uhf, true) => "UKS",
            (Flavour::Rohf, _) => "ROHF",
        }
    }

    fn closed_shell(&self, ctx: &Ctx, engine: &dyn IntegralEngine) -> Result<rhf::RhfResult> {
        rhf::run_with(
            ctx,
            &self.mol,
            &self.basis,
            engine,
            self.settings,
            self.term(),
        )
    }

    /// The per-spin AO densities of an open-shell reference.
    fn spin_densities(
        &self,
        ctx: &Ctx,
        engine: &dyn IntegralEngine,
    ) -> Result<(
        qemicore_tensor::dense::Matrix<f64>,
        qemicore_tensor::dense::Matrix<f64>,
    )> {
        match self.flavour {
            Flavour::Uhf => {
                let r = uhf::run_with(
                    ctx,
                    &self.mol,
                    &self.basis,
                    engine,
                    self.settings,
                    self.term(),
                )?;
                Ok((r.alpha.density, r.beta.density))
            }
            Flavour::Rohf => {
                let r = rohf::run(ctx, &self.mol, &self.basis, engine, self.settings)?;
                Ok((r.density_alpha, r.density_beta))
            }
            Flavour::Rhf => Err(QError::Internal {
                location: "spectroscopy::spin_densities".into(),
                message: "a closed shell reached an open-shell property past the door".into(),
            }),
        }
    }
}

/// A common gauge at the electronic charge centre of the reference.
fn charge_centre(
    ctx: &Ctx,
    engine: &dyn IntegralEngine,
    reference: &Reference,
    alpha: &qemicore_tensor::dense::Matrix<f64>,
    beta: &qemicore_tensor::dense::Matrix<f64>,
) -> Result<Gauge> {
    let total = alpha.axpy(1.0, beta)?;
    Ok(Gauge::Common(gtensor::electronic_charge_centre(
        ctx,
        engine,
        &reference.mol,
        &reference.basis,
        &total,
    )?))
}

/// The full `g`-tensor of a UHF or UKS reference: `gtensor::full` on the
/// reconverged orbitals and the dense integrals.
fn full_tensor(
    ctx: &Ctx,
    engine: MdEngine,
    reference: &Reference,
    gauge: Option<Gauge>,
    spin_orbit: gtensor::SpinOrbit,
    coupled: bool,
) -> Result<GShiftResult> {
    if reference.flavour != Flavour::Uhf {
        return Err(QError::Internal {
            location: "spectroscopy::full_tensor".into(),
            message: "a full g-tensor reached a reference that is not unrestricted past the door"
                .into(),
        });
    }
    let scf = uhf::run_with(
        ctx,
        &reference.mol,
        &reference.basis,
        &engine,
        reference.settings,
        reference.term(),
    )?;
    let gauge = match gauge {
        Some(gauge) => gauge,
        None => charge_centre(
            ctx,
            &engine,
            reference,
            &scf.alpha.density,
            &scf.beta.density,
        )?,
    };
    let eri = qemicore_ints::Repulsion::Dense(engine.eri_dense(
        ctx,
        &reference.basis,
        qemicore_ints::Screening::default(),
        qemicore_ints::Derivative::Value,
    )?);
    let hamiltonian = match reference.fraction {
        None => gtensor::Hamiltonian::HartreeFock,
        Some(exact_exchange) => gtensor::Hamiltonian::KohnSham { exact_exchange },
    };
    let open = gtensor::OpenShell {
        coefficients: [&scf.alpha.coefficients, &scf.beta.coefficients],
        orbital_energies: [&scf.alpha.orbital_energies, &scf.beta.orbital_energies],
        n_occupied: [scf.alpha.n_occupied, scf.beta.n_occupied],
        eri: &eri,
        hamiltonian,
    };
    let g = gtensor::full(
        ctx,
        &engine,
        &reference.mol,
        &reference.basis,
        &open,
        &gtensor::Settings {
            gauge,
            spin_orbit,
            coupled,
            ..gtensor::Settings::default()
        },
    )?;
    let mut partial = g.gauge_correction_ppt;
    for (k, row) in partial.iter_mut().enumerate() {
        row[k] += g.relativistic_mass_ppt;
    }
    Ok(GShiftResult {
        spin: g.spin,
        unit: g.errors.unit.clone(),
        relativistic_mass_ppt: g.relativistic_mass_ppt,
        gauge_correction_ppt: g.gauge_correction_ppt,
        partial_shift_ppt: partial,
        partial_isotropic_ppt: (partial[0][0] + partial[1][1] + partial[2][2]) / 3.0,
        london: gauge == Gauge::London,
        origin_bohr: origin(gauge),
        errors: errors(g.errors),
        tensor: Some(Box::new(GTensorInfo {
            spin_orbit: g.spin_orbit,
            coupled: g.coupled,
            spin_orbit_one_electron_ppt: g.spin_orbit_one_electron_ppt,
            spin_orbit_two_electron_ppt: g.spin_orbit_two_electron_ppt,
            spin_orbit_ppt: g.spin_orbit_ppt,
            shift_ppt: g.shift_ppt,
            isotropic_shift_ppt: g.isotropic_shift_ppt,
            g: g.g,
            principal_shift_ppt: g.principal_shift_ppt,
            iterations: g.iterations,
            residual: g.residual,
        })),
    })
}

fn element(mol: &Molecule, atom: usize) -> Result<String> {
    Ok(qemicore_mol::element::symbol(mol.atoms[atom].z)?.to_owned())
}

#[allow(
    clippy::too_many_lines,
    reason = "one arm per property or kind of state"
)]
fn compute(ctx: &Ctx, resolved: &Resolved) -> Result<SpectroscopyResult> {
    let engine = MdEngine::new();
    if let Controls::Soc(controls) = &resolved.controls
        && controls.x2c
    {
        // Spin-free X2C states: the X2C RHF the energy job solved, solved
        // again with its canonical controls, and the states over its core.
        let (mol, basis, rhf) = crate::x2c::rhf_reference(ctx, &resolved.energy)?;
        return Ok(SpectroscopyResult {
            reference: crate::x2c::METHOD.into(),
            nmr: None,
            hyperfine: None,
            gshift: None,
            soc: Some(soc::run(
                ctx,
                &mol,
                &basis,
                &engine,
                soc::Scf::X2c(&rhf),
                controls,
            )?),
        });
    }
    let reference = Reference::prepare(ctx, &resolved.energy)?;
    let mut block = SpectroscopyResult {
        reference: reference.label().into(),
        nmr: None,
        hyperfine: None,
        gshift: None,
        soc: None,
    };
    match &resolved.controls {
        Controls::Nmr {
            gauge,
            coupled,
            atoms,
        } => {
            let scf = reference.closed_shell(ctx, &engine)?;
            let eri = qemicore_scf::driver::prepare(
                ctx,
                &reference.mol,
                &reference.basis,
                &engine,
                reference.settings,
                scf.n_occupied,
            )?
            .eri;
            let hamiltonian = match reference.fraction {
                None => nmr::Hamiltonian::HartreeFock,
                Some(exact_exchange) => nmr::Hamiltonian::KohnSham { exact_exchange },
            };
            let closed = nmr::ClosedShell {
                coefficients: &scf.coefficients,
                orbital_energies: &scf.orbital_energies,
                n_occupied: scf.n_occupied,
                eri: &eri,
                hamiltonian,
            };
            let settings = nmr::Settings {
                gauge: *gauge,
                coupled: *coupled,
                ..nmr::Settings::default()
            };
            // A Kohn-Sham reference brings its functional on the grid the
            // reference converged on: the London XC derivative of a GIAO
            // shielding is taken there; with a common origin the result is
            // `nmr::run`'s.
            let shieldings = match reference.xc.as_ref() {
                Some(xc) => nmr::run_kohn_sham(
                    ctx,
                    &reference.mol,
                    &reference.basis,
                    &closed,
                    xc.integrator(),
                    atoms,
                    &settings,
                )?,
                None => nmr::run(
                    ctx,
                    &reference.mol,
                    &reference.basis,
                    &closed,
                    atoms,
                    &settings,
                )?,
            };
            let mut nuclei = Vec::with_capacity(shieldings.nuclei.len());
            for n in &shieldings.nuclei {
                nuclei.push(NmrShieldingInfo {
                    atom: n.atom,
                    element: element(&reference.mol, n.atom)?,
                    tensor_ppm: n.tensor_ppm,
                    diamagnetic_ppm: n.diamagnetic_ppm,
                    paramagnetic_ppm: n.paramagnetic_ppm,
                    principal_ppm: principal(&n.principal_ppm),
                });
            }
            block.nmr = Some(NmrResult {
                gauge: match shieldings.gauge {
                    nmr::GaugeRecord::London => GIAO.into(),
                    nmr::GaugeRecord::Common { .. } => "common".into(),
                },
                origin_bohr: match shieldings.gauge {
                    nmr::GaugeRecord::London => None,
                    nmr::GaugeRecord::Common { origin_bohr } => Some(origin_bohr),
                },
                coupled: shieldings.coupled,
                unit: shieldings.errors.unit.clone(),
                nuclei,
                iterations: shieldings.iterations,
                residual: shieldings.residual,
                errors: errors(shieldings.errors),
            });
        }
        Controls::Hyperfine { nuclei } => {
            let (alpha, beta) = reference.spin_densities(ctx, &engine)?;
            let computed =
                hyperfine::run(ctx, &reference.mol, &reference.basis, &alpha, &beta, nuclei)?;
            let mut out = Vec::with_capacity(computed.nuclei.len());
            for n in &computed.nuclei {
                out.push(HyperfineNucleusInfo {
                    atom: n.atom,
                    element: element(&reference.mol, n.atom)?,
                    isotope: n.isotope.mass_number,
                    two_spin: n.isotope.two_spin,
                    g_factor: n.isotope.g_factor,
                    spin_density_au: n.spin_density_au,
                    isotropic_mhz: n.isotropic_mhz,
                    dipolar_mhz: n.dipolar_mhz,
                    tensor_mhz: n.tensor_mhz,
                    principal_mhz: principal(&n.principal_mhz),
                });
            }
            block.hyperfine = Some(HyperfineResult {
                spin: computed.spin,
                unit: computed.errors.unit.clone(),
                nuclei: out,
                errors: errors(computed.errors),
            });
        }
        Controls::GShift {
            gauge,
            spin_orbit: gtensor::SpinOrbit::Omitted,
            ..
        } => {
            let (alpha, beta) = reference.spin_densities(ctx, &engine)?;
            let gauge = match gauge {
                Some(gauge) => *gauge,
                None => charge_centre(ctx, &engine, &reference, &alpha, &beta)?,
            };
            let shift = gtensor::run(
                ctx,
                &engine,
                &reference.mol,
                &reference.basis,
                &alpha,
                &beta,
                &gtensor::Settings {
                    gauge,
                    ..gtensor::Settings::default()
                },
            )?;
            let p = shift.partial_shift_ppt;
            block.gshift = Some(GShiftResult {
                spin: shift.spin,
                unit: shift.errors.unit.clone(),
                relativistic_mass_ppt: shift.relativistic_mass_ppt,
                gauge_correction_ppt: shift.gauge_correction_ppt,
                partial_shift_ppt: p,
                partial_isotropic_ppt: (p[0][0] + p[1][1] + p[2][2]) / 3.0,
                london: shift.london,
                origin_bohr: origin(gauge),
                errors: errors(shift.errors),
                tensor: None,
            });
        }
        Controls::GShift {
            gauge,
            spin_orbit,
            coupled,
        } => {
            block.gshift = Some(full_tensor(
                ctx,
                engine,
                &reference,
                *gauge,
                *spin_orbit,
                *coupled,
            )?);
        }
        Controls::Soc(controls) => {
            let scf = reference.closed_shell(ctx, &engine)?;
            block.soc = Some(soc::run(
                ctx,
                &reference.mol,
                &reference.basis,
                &engine,
                soc::Scf::Plain {
                    settings: reference.settings,
                    scf: &scf,
                    xc: reference.xc.as_ref(),
                },
                controls,
            )?);
        }
    }
    Ok(block)
}

/// The ways through this module's refusals.
pub(crate) fn remediation(error: &QError, spec: &JobSpec) -> Option<Vec<Remediation>> {
    let kind = requested(spec)?;
    let QError::Unsupported { what, .. } = error else {
        return None;
    };
    Some(match kind {
        Kind::GShift if what.contains("of an ROHF reference") => vec![
            Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::replace("/method/method", "UHF")],
                "the full g-tensor on the UHF reference of the same molecule",
            ),
            Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::replace("/task/gshift/spin_orbit", "omitted")],
                "the spin-orbit-free g-shift terms alone on the ROHF reference, with Delta g_SO/OZ named as omitted: a partial g-shift, not a g-tensor",
            ),
        ],
        Kind::GShift if what.contains("London orbitals (GIAO) and a Kohn-Sham") => {
            vec![Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::add("/task/gshift/gauge", "common")],
                "the full Kohn-Sham g-tensor with a common gauge at the electronic charge centre: origin-dependent in a finite basis",
            )]
        }
        Kind::Soc if what.contains("quadratic-response") => vec![Remediation::patch(
            "UNSUPPORTED",
            vec![PatchOp::replace("/task/soc/states", "tda")],
            "spin-orbit couplings between TDA states (CIS on Hartree-Fock)",
        )],
        Kind::Soc if what.contains("spin-free X2C reference other than") => {
            vec![Remediation::alternative(
                "UNSUPPORTED",
                "method.method = \"X2C-RHF\" for a closed shell",
                "spin-orbit couplings between spin-free X2C TDA or CASCI states",
            )]
        }
        Kind::Soc if what.contains("with a Gaussian nuclear model") => {
            vec![Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::remove("/method/nuclei")],
                "spin-orbit couplings between spin-free X2C states with point nuclei",
            )]
        }
        Kind::Hyperfine | Kind::GShift if what.contains("closed-shell molecule") => {
            vec![Remediation::alternative(
                "UNSUPPORTED",
                "an open-shell species: set mol.mult and method.method = \"UHF\" or \"ROHF\"",
                "a spin density to evaluate the property on",
            )]
        }
        _ => return None,
    })
}

/// The capabilities entry.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "properties": PROPERTIES,
        "result": "spectroscopy.{nmr, hyperfine, gshift, soc}, each with its own error budget and unit under errors; the energy, budget and populations are the energy job's",
        "identity": "the energy job's canonical document with task.prop and the property's resolved block written back",
        "nmr": {
            "request": "task.prop = \"nmr\" with optional task.nmr = {gauge = \"giao\" | \"common\", origin = [x, y, z] (Ångström, with common), coupled = true, atoms = [...]}",
            "references": ["RHF (GIAO or common origin)", "RKS with an LDA, GGA or global hybrid (GIAO or common origin)"],
            "unit": "ppm",
            "method": "qemicore_props::nmr: coupled-perturbed closed-shell shieldings, London orbitals via qemicore_ints::magnetic::london_fock; Kohn-Sham by nmr::run_kohn_sham with the London XC matrix on the reference's grid",
            "refused": "open shells, meta-GGA, range-separated and nonlocal functionals, density fitting",
            "not_here": "chemical shifts (a reference compound's shielding is the caller's), spin-spin couplings, relativistic and solvent corrections"
        },
        "hyperfine": {
            "request": "task.prop = \"hyperfine\" with optional task.hyperfine.nuclei = [{atom, isotope}]; every atom with a magnetic isotope when absent, the element's default isotope written back",
            "references": ["UHF", "UKS", "ROHF"],
            "unit": "MHz",
            "method": "qemicore_props::hyperfine: Fermi-contact and traceless spin-dipolar tensors from the spin density",
            "isotopes": isotopes::ISOTOPES.len(),
            "not_here": "the second-order spin-orbit (PSO) term, finite nuclei, Gauss units, quadrupole coupling"
        },
        "gshift": {
            "request": "task.prop = \"gshift\" with optional task.gshift = {gauge = \"giao\" | \"common\", origin (Ångström; absent with common: the electronic charge centre), spin_orbit = \"omitted\" | \"mean_field\" | \"one_centre\" | \"one_electron\" | \"breit_pauli\", coupled = true}",
            "references": ["UHF", "UKS", "ROHF (partial shift only)"],
            "unit": "ppt",
            "partial": "spin_orbit = \"omitted\" (the default): Delta g_RMC and the one-electron Delta g_GC; Delta g_SO/OZ, the dominant term, is named in the budget's omissions",
            "full": "a spin-orbit operator: the g-tensor Delta g = Delta g_RMC + Delta g_GC(1e) + Delta g_SO/OZ by qemicore_props::gtensor::full on the UHF/UKS orbitals (coupled or uncoupled orbital-Zeeman response), under spectroscopy.gshift.tensor; the two-electron Delta g_GC is omitted and named in the budget",
            "refused": "the full tensor on ROHF; London orbitals with a Kohn-Sham reference for the full tensor"
        },
        "soc": {
            "request": "task.prop = \"soc\" with optional task.soc = {states = \"tda\" | \"cis\" | \"casci\", singlets, triplets, roots, operator = \"somf\" | \"amfi\" | \"one_electron\" | \"x2c_somf\" | \"x2c_amfi\" | \"x2c_one_electron\", temperature}; CASCI over task.active_space (canonical window)",
            "defaults": {"states": "tda", "singlets": DEFAULT_SINGLETS, "triplets": DEFAULT_TRIPLETS, "roots": DEFAULT_ROOTS, "operator": "somf", "temperature_k": qemicore_props::soc::DEFAULT_TEMPERATURE},
            "max_states": MAX_STATES,
            "tda_tolerance_ha": soc::TDA_TOLERANCE,
            "references": ["RHF (CIS or CASCI)", "RKS (TDA)", "X2C-RHF with point nuclei (CIS or CASCI over the spin-free X2C core)"],
            "unit": "cm^-1",
            "result": "levels, every <S M|H_SO|S' M'> per pair with its root sum of squares, mixed states with oscillator strengths and emission rates, the lowest triplet's sublevels, thermal phosphorescence rate and radiative lifetime",
            "convention": qemicore_props::soc::CONVENTION,
            "x2c_operators": "x2c_somf, x2c_amfi, x2c_one_electron: the one-electron term picture-changed by the spin-free X2C-1e decoupling (qemicore_props::soc::ao_operator), the two-electron terms kept at Breit-Pauli level; on an RHF/RKS job evaluated between the same nonrelativistic states (an operator comparison at fixed states), the relative change recorded as spectroscopy.soc.picture_change",
            "x2c_states": "method.method = \"X2C-RHF\" (point nuclei): TDA (CIS) states by qemicore_dft::tddft::Molecular::x2c and CASCI roots over the X2C core Hamiltonian, the operator built from the X2C density; the operator defaults to x2c_somf there, and a Breit-Pauli operator is accepted and named in the budget as a mixed picture; the two-electron interaction and the position operator stay untransformed (named in the budget)",
            "refused": "full TDDFT states (quadratic response), open-shell references, CASCI on a Kohn-Sham reference, active spaces other than the canonical window, X2C references other than the closed-shell X2C-RHF (X2C-RKS, X2C-UHF, X2C-UKS, X2C-ROHF), a Gaussian nuclear model (method.nuclei)",
            "not_here": "the zero-field-splitting tensor, two-component SCF, the full X2C-1e spin-orbit operator, X2C Kohn-Sham states and the two-electron and dipole picture change"
        }
    })
}
