//! Resolution of a plane-wave job: every refusal the engine's door gives, and
//! the one spelling of a request it accepts.
//!
//! Everything here is a function of the document alone. What needs the
//! geometry — the elements, the electron count, the grid — is checked by
//! [`super::admission`], which the door also calls.

use qemicore_common::{
    QError, Result,
    schema::{
        cell::{
            CellSpec, DownfoldScreeningSpec, DownfoldSpec, KmeshCentering, PlaneWaveBandsSpec,
            PlaneWaveDavidsonSpec, PlaneWaveDosSpec, PlaneWaveExchangeSpec, PlaneWaveHubbardSpec,
            PlaneWaveLadderSpec, PlaneWaveMeshSpec, PlaneWaveMixingSpec, PlaneWaveOccupationsSpec,
            PlaneWavePreconditioner, PlaneWavePseudopotentialSet, PlaneWavePseudopotentialSpec,
            PlaneWaveSmearing, PlaneWaveSpec, PlaneWaveSpinSpec, PlaneWaveSymmetry,
            WannierDisentangleSpec, WannierLocaliseSpec, WannierSpec, WannierTrialSpec,
        },
        job::{JobSpec, MethodSpec, TaskSpec},
        version::JOB_SCHEMA,
    },
    units::Energy,
};
use qemicore_dft::functional::{
    Functional, b3lyp::B3lyp, lda::Svwn, pbe::Pbe, pbe::Pbe0, scan::Scan,
};
use qemicore_pbc::kpoints::{Centering, MeshSpec};
use qemicore_pw::kinetic::CoreKinetic;
use qemicore_pw::species::{Collection, Pseudopotentials};
use qemicore_pw::{
    davidson, dos, exchange, hubbard, mixing,
    occupations::Occupations,
    scf::{Settings, Spin, Symmetry},
};
use qemicore_wannier::{
    bloch, disentangle, interactions, mlwf, overlaps, polarisation::MAX_FREQUENCIES,
};

use super::{
    BASIS, COULOMB, DEFAULT_CUTOFF_FACTOR, DEFAULT_DOS_MARGIN, DEFAULT_DOS_POINTS,
    DEFAULT_MAX_RUNGS, DEFAULT_MESH_STEP, DEFAULT_SUBDIVISIONS, EXPORTS, INTERACTIONS,
    MAX_CUTOFF_FACTOR, MAX_PATH_POINTS, MAX_RUNGS, METHOD, PROPERTIES, STANDARD_PATHS, invalid,
    unsupported,
};

/// A plane-wave request, validated and spelled one way.
pub(crate) struct Resolved {
    /// The canonical document: what is hashed, planned and run.
    pub spec: JobSpec,
    /// The engine settings of the first (or only) ground state.
    pub settings: Settings,
    /// The functional.
    pub functional: Box<dyn Functional>,
    /// The target of the accuracy contract in meV per atom, when one was set.
    pub target: Option<f64>,
}

impl Resolved {
    /// The canonical cell block.
    pub(crate) fn cell(&self) -> &CellSpec {
        self.spec
            .cell
            .as_ref()
            .expect("a resolved plane-wave job has a cell")
    }

    /// The canonical plane-wave block.
    pub(crate) fn block(&self) -> &PlaneWaveSpec {
        self.cell()
            .plane_wave
            .as_ref()
            .expect("a resolved plane-wave job has its controls")
    }

    /// The canonical ladder block of a job with a target.
    pub(crate) fn ladder(&self) -> Option<&PlaneWaveLadderSpec> {
        self.cell().ladder.as_ref()
    }
}

fn finite_positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

/// The names of the members in which two serialisable values differ.
fn differing(given: &impl serde::Serialize, allowed: &impl serde::Serialize) -> Vec<String> {
    let (Ok(serde_json::Value::Object(given)), Ok(serde_json::Value::Object(allowed))) =
        (serde_json::to_value(given), serde_json::to_value(allowed))
    else {
        return vec!["?".into()];
    };
    given
        .iter()
        .filter(|(key, value)| allowed.get(*key) != Some(value))
        .map(|(key, _)| key.clone())
        .collect()
}

/// Why a property the molecular engine computes is not computed for a cell.
fn property_refusal(prop: &str) -> QError {
    let reason = match prop {
        "saddle" => {
            "saddle searches in a cell are not implemented; the cell and its atoms are relaxed to a minimum by task.prop = \"optimize\""
        }
        "polarizability" | "hyperpolarizability" => {
            "the response of a periodic cell to a uniform field (the Berry-phase polarisation) is not implemented"
        }
        "frequencies" => {
            "molecular harmonic frequencies do not apply to a cell; its phonons by finite displacement in a supercell are task.prop = \"phonons\" with cell.phonons"
        }
        "irc" | "neb" => "reaction paths in a cell are not implemented",
        "excitations" => "excited states of a periodic cell (TDDFT, GW/BSE) are not implemented",
        "resource" => {
            "the first-quantised plane-wave resource estimate is not connected to the job layer"
        }
        "dynamics" => "ab-initio molecular dynamics of a cell is not built",
        _ => "it is not a property of the plane-wave engine",
    };
    unsupported(
        &format!(
            "task.prop = {prop:?} on a plane-wave cell job (method.method = {METHOD:?}): {reason}"
        ),
        &format!(
            "the plane-wave engine computes task.prop in {}",
            PROPERTIES.join(", ")
        ),
    )
}

/// The functional of a cell job, by the name molecular jobs give it.
fn functional(spec: &JobSpec) -> Result<(&'static str, Box<dyn Functional>)> {
    if spec.method.xc.is_some() {
        return Err(unsupported(
            "method.xc on a plane-wave cell job: a composed functional has not been validated in the plane-wave engine",
            "name the functional: method.functional = \"PBE\" or \"LDA\"",
        ));
    }
    let name = spec.method.functional.to_ascii_uppercase();
    match name.as_str() {
        "PBE" => return Ok(("PBE", Box::new(Pbe))),
        "LDA" | "SVWN" | "LSDA" => return Ok(("LDA", Box::new(Svwn))),
        // The one functional of the kinetic-energy density the engine runs.
        // What it needs acknowledged is in `cell.plane_wave`, and is held to
        // it by `kinetic_controls`.
        SCAN => return Ok((SCAN, Box::new(Scan))),
        // The two global hybrids the engine runs through its exact-exchange
        // outer cycle. What they need acknowledged is `hybrid_controls`'.
        PBE0 => return Ok((PBE0, Box::new(Pbe0))),
        B3LYP => return Ok((B3LYP, Box::new(B3lyp))),
        "" => {
            return Err(invalid(
                "method.functional",
                "a plane-wave cell job (method.method = \"PW-DFT\") names its functional: \"PBE\" or \"LDA\"; none is assumed",
            ));
        }
        _ => {}
    }
    // The molecular table says what kind of functional the name is, so the
    // refusal can say why.
    let mut ignored = Vec::new();
    let known = crate::execute::select_functional(spec, &mut ignored)
        .ok()
        .flatten();
    let meta_name = [
        "RSCAN", "R2SCAN", "TPSS", "REVTPSS", "M06-L", "MN15-L", "TASK",
    ]
    .contains(&name.as_str());
    // The engine's own refusal of exact exchange, verbatim.
    if let Some((_, functional)) = &known {
        qemicore_pw::xc::check(functional.as_ref())?;
    }
    if meta_name {
        return Err(unsupported(
            &format!("meta-GGA functional {name} in the plane-wave engine"),
            "the one functional of the kinetic-energy density the plane-wave engine runs is SCAN, with cell.plane_wave.allow_functional_mismatch; use method.functional = \"SCAN\", \"PBE\" or \"LDA\"",
        ));
    }
    Err(unsupported(
        &format!("functional {name} in the plane-wave engine"),
        "the plane-wave engine is validated for method.functional = \"PBE\" and \"LDA\" (SVWN) with the bundled PBE norm-conserving pseudopotentials, and runs \"SCAN\" and the global hybrids \"PBE0\" and \"B3LYP\" on them with cell.plane_wave.allow_functional_mismatch",
    ))
}

/// The name of the one functional of the kinetic-energy density a cell job
/// may name.
pub(crate) const SCAN: &str = "SCAN";

/// The global hybrids a cell job may name, run through the engine's
/// exact-exchange outer cycle ([`qemicore_pw::exchange`]).
pub(crate) const PBE0: &str = "PBE0";
/// See [`PBE0`].
pub(crate) const B3LYP: &str = "B3LYP";
/// Both, in the order the capabilities list them.
pub(crate) const HYBRIDS: [&str; 2] = [PBE0, B3LYP];

/// Whether `functional` (a canonical name) is one of [`HYBRIDS`].
pub(crate) fn is_hybrid(functional: &str) -> bool {
    HYBRIDS.contains(&functional)
}

/// The properties a hybrid ground state is offered for: the energy, the
/// forces and stress (`gradient`; exact exchange adds no explicit ionic
/// force, and its strain derivative is `qemicore_pw::stress`'s
/// `exact_exchange` part), the relaxation they drive, and non-self-consistent
/// bands (a per-k exchange cycle in `qemicore_pw::bands`). Every other is
/// refused by name: phonons (supercells of hybrid ground states, not
/// measured here), the density of states (not wired), Wannier functions (a
/// mesh of their own), and every response — the dielectric tensor, DFPT,
/// G0W0 — which needs the exchange kernel.
const HYBRID_PROPERTIES: [&str; 4] = ["energy", "gradient", "optimize", "bands"];

/// The spellings of `cell.plane_wave.exchange.application`.
const APPLICATIONS: [(&str, exchange::Application); 2] = [
    ("ace", exchange::Application::Ace),
    ("full", exchange::Application::Full),
];

/// The written-back name of an exchange application.
pub(crate) fn application_name(application: exchange::Application) -> &'static str {
    APPLICATIONS
        .iter()
        .find(|(_, a)| *a == application)
        .map_or("ace", |(name, _)| name)
}

/// What a hybrid functional reads and refuses: the acknowledgement of the
/// semilocal pseudopotentials it runs on, the exchange controls (resolved
/// and written back), and every property but the energy. On any other
/// functional the exchange block is refused as a control nothing reads.
fn hybrid_controls(
    spec: &JobSpec,
    block: &PlaneWaveSpec,
    functional: &str,
    canonical: &mut PlaneWaveSpec,
    settings: &mut Settings,
) -> Result<()> {
    if !is_hybrid(functional) {
        if block.exchange.is_some() {
            return Err(invalid(
                "cell.plane_wave.exchange",
                "the exact-exchange controls are read by a hybrid functional (method.functional = \"PBE0\" or \"B3LYP\") and by no other; a control accepted and discarded is not offered. Remove it",
            ));
        }
        return Ok(());
    }
    if block.allow_functional_mismatch != Some(true) {
        return Err(unsupported(
            &format!(
                "hybrid functional {functional} on the bundled pseudopotentials, which were generated with PBE"
            ),
            "a hybrid on semilocal pseudopotentials is common practice and an uncontrolled approximation (no exact exchange between valence and core electrons) whose error is not estimated; set cell.plane_wave.allow_functional_mismatch = true to accept it with a warning and an omitted error term, or use method.functional = \"PBE\"",
        ));
    }
    let prop = spec.task.prop.as_str();
    if !HYBRID_PROPERTIES.contains(&prop) {
        let reason = match prop {
            "phonons" => {
                "phonons are differenced from the forces of every displaced supercell, and a hybrid ground state per displacement has not been measured or costed here"
            }
            "dos" => {
                "the density of states of a hybrid has not been wired; the self-consistent eigenvalues are in the result's k points"
            }
            "downfold" => {
                "Wannier functions are built from Bloch states on a mesh of their own, where the engine does not apply the exchange operator"
            }
            "dielectric" => {
                "the dielectric response of a hybrid needs the exchange kernel, which the engine does not implement"
            }
            "gw" => {
                "periodic G0W0 starts from a semilocal ground state; a hybrid start is not implemented"
            }
            _ => "it is not offered with a hybrid",
        };
        return Err(unsupported(
            &format!(
                "task.prop = {prop:?} with the hybrid functional {functional} on a plane-wave cell job: {reason}"
            ),
            "a hybrid plane-wave job computes the self-consistent energy, forces and stress, relaxations and band structures (task.prop = \"energy\", \"gradient\", \"optimize\" or \"bands\"); run the property with method.functional = \"PBE\"",
        ));
    }
    if spec.task.target.is_some() {
        return Err(unsupported(
            &format!(
                "task.target with the hybrid functional {functional} on a plane-wave cell job: the (cutoff, k-mesh) ladder has not been measured with exact exchange"
            ),
            "drop task.target and name the cutoff and the mesh; or climb the ladder with method.functional = \"PBE\"",
        ));
    }
    let given = block.exchange.clone().unwrap_or_default();
    let mut controls = exchange::Controls::default();
    if let Some(tolerance) = given.tolerance {
        if !finite_positive(tolerance) {
            return Err(invalid(
                "cell.plane_wave.exchange.tolerance",
                "a positive finite energy in Hartree",
            ));
        }
        controls.tolerance = tolerance;
    }
    if let Some(cycles) = given.max_cycles {
        if cycles == 0 {
            return Err(invalid(
                "cell.plane_wave.exchange.max_cycles",
                "at least one outer cycle",
            ));
        }
        controls.max_cycles = cycles;
    }
    if let Some(name) = given.application.as_deref() {
        controls.application = APPLICATIONS
            .iter()
            .find(|(spelling, _)| *spelling == name)
            .map(|(_, application)| *application)
            .ok_or_else(|| {
                invalid(
                    "cell.plane_wave.exchange.application",
                    "expected \"ace\" (adaptively compressed exchange) or \"full\" (the full operator in every application)",
                )
            })?;
    }
    settings.exchange = controls;
    settings.allow_functional_mismatch = true;
    canonical.allow_functional_mismatch = Some(true);
    canonical.exchange = Some(PlaneWaveExchangeSpec {
        tolerance: Some(controls.tolerance),
        application: Some(application_name(controls.application).to_owned()),
        max_cycles: Some(controls.max_cycles),
    });
    Ok(())
}

/// The spellings of `cell.plane_wave.core_kinetic`.
pub(crate) const CORE_KINETIC: [(&str, CoreKinetic); 2] = [
    ("weizsaecker", CoreKinetic::Weizsaecker),
    ("valence_only", CoreKinetic::ValenceOnly),
];

/// The three controls a functional of the kinetic-energy density reads, held
/// to the functional the job names and written back only when set.
///
/// `SCAN` without `allow_functional_mismatch = true` is refused here, by
/// name: every bundled pseudopotential was generated with PBE, so the engine
/// would refuse the run for every species, and the refusal is known from the
/// request alone. A core-corrected species without `core_kinetic` is the
/// engine's to refuse, once the species are loaded. On any other functional
/// the two acknowledgements are refused as controls nothing reads;
/// `density_grid_factor` applies to every functional.
/// `cell.plane_wave.pseudopotentials`: the bundled set of each named element.
/// Written back in atomic-number order without `"standard"` entries, and
/// only when one remains, so a job that chooses nothing keeps its identity.
/// Whether each element is in the cell is checked with the geometry.
fn pseudopotential_controls(
    block: &PlaneWaveSpec,
    canonical: &mut PlaneWaveSpec,
    settings: &mut Settings,
) -> Result<()> {
    let Some(entries) = block.pseudopotentials.as_ref() else {
        return Ok(());
    };
    let field = "cell.plane_wave.pseudopotentials";
    let mut table = Pseudopotentials::standard();
    let mut seen: Vec<u32> = Vec::with_capacity(entries.len());
    for entry in entries {
        let z = qemicore_mol::element::atomic_number(entry.element.trim())
            .map_err(|_| invalid(field, &format!("unknown element {:?}", entry.element)))?;
        if seen.contains(&z) {
            return Err(invalid(
                field,
                &format!(
                    "{} is named twice; give each element one set",
                    entry.element
                ),
            ));
        }
        seen.push(z);
        let collection = match entry.set {
            PlaneWavePseudopotentialSet::Standard => Collection::Standard,
            PlaneWavePseudopotentialSet::Semicore => Collection::Semicore,
            PlaneWavePseudopotentialSet::Refit => Collection::Refit,
        };
        table = table.with(z, collection)?;
    }
    settings.pseudopotentials = table;
    let written: Vec<PlaneWavePseudopotentialSpec> = table
        .chosen()
        .into_iter()
        .map(|(z, collection)| PlaneWavePseudopotentialSpec {
            element: qemicore_mol::element::symbol(z).unwrap_or("?").to_owned(),
            set: match collection {
                Collection::Standard => PlaneWavePseudopotentialSet::Standard,
                Collection::Semicore => PlaneWavePseudopotentialSet::Semicore,
                Collection::Refit => PlaneWavePseudopotentialSet::Refit,
            },
        })
        .collect();
    canonical.pseudopotentials = (!written.is_empty()).then_some(written);
    Ok(())
}

fn kinetic_controls(
    block: &PlaneWaveSpec,
    functional: &str,
    canonical: &mut PlaneWaveSpec,
    settings: &mut Settings,
) -> Result<()> {
    let meta = functional == SCAN;
    if let Some(factor) = block.density_grid_factor {
        if !(factor.is_finite() && factor >= 1.0) {
            return Err(invalid(
                "cell.plane_wave.density_grid_factor",
                "the density-grid factor is a finite multiple of the density cutoff, at least 1",
            ));
        }
        settings.density_grid_factor = factor;
        canonical.density_grid_factor = Some(factor);
    }
    if let Some(name) = block.core_kinetic.as_deref() {
        let Some((spelling, model)) = CORE_KINETIC.iter().find(|(spelling, _)| *spelling == name)
        else {
            return Err(invalid(
                "cell.plane_wave.core_kinetic",
                "expected \"weizsaecker\" or \"valence_only\": the two stand-ins for the core kinetic-energy density the pseudopotential data does not carry",
            ));
        };
        if !meta {
            return Err(invalid(
                "cell.plane_wave.core_kinetic",
                "a core kinetic-energy model is read by a functional of the kinetic-energy density (method.functional = \"SCAN\") and by no other; a control accepted and discarded is not offered. Remove it",
            ));
        }
        settings.core_kinetic = Some(*model);
        canonical.core_kinetic = Some((*spelling).to_owned());
    }
    match (meta, block.allow_functional_mismatch) {
        (true, Some(true)) => {
            settings.allow_functional_mismatch = true;
            canonical.allow_functional_mismatch = Some(true);
            Ok(())
        }
        (true, _) => Err(unsupported(
            "meta-GGA functional SCAN on the bundled pseudopotentials, which were generated with PBE",
            "a meta-GGA on pseudopotentials of another functional is common practice and an uncontrolled approximation whose error is not estimated; set cell.plane_wave.allow_functional_mismatch = true to accept it with a warning and an omitted error term, or use method.functional = \"PBE\"",
        )),
        // A hybrid's acknowledgement is `hybrid_controls`' to read.
        (false, Some(_)) if is_hybrid(functional) => Ok(()),
        (false, Some(_)) => Err(invalid(
            "cell.plane_wave.allow_functional_mismatch",
            "the acknowledgement is read by a functional of the kinetic-energy density (method.functional = \"SCAN\") and by the hybrids PBE0 and B3LYP, and by no other: PBE matches the bundled pseudopotentials and LDA runs on them with the engine's own warning. Remove it",
        )),
        (false, None) => Ok(()),
    }
}

fn method(spec: &JobSpec) -> Result<(&'static str, Box<dyn Functional>)> {
    let m = &spec.method;
    // `method.basis` cannot be told from its default when it is left out, so
    // the default and the engine's own name are the two accepted spellings.
    let default_basis = MethodSpec::default().basis;
    if !(m.basis.is_empty()
        || m.basis.eq_ignore_ascii_case(&default_basis)
        || m.basis.eq_ignore_ascii_case(BASIS))
    {
        return Err(invalid(
            "method.basis",
            &format!(
                "a plane-wave cell job has no Gaussian basis: {:?} would be accepted and discarded. Leave method.basis out or write {BASIS:?}; the basis is cell.plane_wave.cutoff_ha",
                m.basis
            ),
        ));
    }
    let (name, functional) = functional(spec)?;
    let mut allowed = MethodSpec::default();
    allowed.method.clone_from(&m.method);
    allowed.functional.clone_from(&m.functional);
    allowed.basis.clone_from(&m.basis);
    if *m != allowed {
        let member = differing(m, &allowed)
            .into_iter()
            .next()
            .unwrap_or_else(|| "?".into());
        let reason = match member.as_str() {
            "solvent" | "dielectric" | "cavity" | "smd_solvent" | "smd" | "smd_electrostatics" => {
                "implicit solvation of a periodic cell is not implemented"
            }
            "dispersion" => {
                "no periodic dispersion correction is implemented: the molecular D3 and D4 sums are not lattice sums"
            }
            "ecp" => {
                "the plane-wave engine uses its bundled norm-conserving pseudopotentials; a Gaussian effective core potential does not apply"
            }
            "nuclei" => "finite-nucleus models do not apply to pseudopotential ions",
            "frozen_core" | "fno_threshold" | "pno" | "multireference" => {
                "it is a control of a wavefunction method, and the plane-wave engine is Kohn–Sham DFT only"
            }
            _ => "the plane-wave engine does not read it",
        };
        return Err(unsupported(
            &format!("method.{member} on a plane-wave cell job: {reason}"),
            "a plane-wave cell job takes method.method = \"PW-DFT\" and method.functional only; every other control is in cell.plane_wave",
        ));
    }
    Ok((name, functional))
}

/// Parse a target written in meV per atom.
fn target(text: &str) -> Result<f64> {
    let refuse = || {
        invalid(
            "task.target",
            &format!(
                "the accuracy contract of a plane-wave cell job is written in meV per atom, e.g. \"1 meV/atom\"; got {text:?}"
            ),
        )
    };
    let mut parts = text.split_whitespace();
    let (Some(number), Some(unit), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err(refuse());
    };
    let value: f64 = number.parse().map_err(|_| refuse())?;
    if !unit.eq_ignore_ascii_case("meV/atom") || !finite_positive(value) {
        return Err(refuse());
    }
    Ok(value)
}

fn task(spec: &JobSpec) -> Result<Option<f64>> {
    let t = &spec.task;
    if !PROPERTIES.contains(&t.prop.as_str()) {
        return Err(property_refusal(&t.prop));
    }
    let mut allowed = TaskSpec::default();
    allowed.prop.clone_from(&t.prop);
    allowed.target.clone_from(&t.target);
    allowed.intent.clone_from(&t.intent);
    allowed.experiment.clone_from(&t.experiment);
    if *t != allowed {
        let member = differing(t, &allowed)
            .into_iter()
            .next()
            .unwrap_or_else(|| "?".into());
        let reason = match member.as_str() {
            "active_space" => {
                "an active space is a control of a multireference wavefunction method; the model of a solid's correlated subspace is task.prop = \"downfold\""
            }
            "counterpoise" => "fragment counterpoise corrections are defined for molecules",
            "budget" => {
                "no cost model of the plane-wave engine exists, so a budget cannot be honoured; the ladder's cost is bounded by cell.ladder's rung limits"
            }
            "cubes" | "molden" | "fcidump" => {
                "molecular orbital exports do not apply; a downfolded model is exported through cell.downfold.export"
            }
            _ => "it is a molecular control the plane-wave engine does not read",
        };
        return Err(unsupported(
            &format!("task.{member} on a plane-wave cell job: {reason}"),
            "a plane-wave cell job takes task.prop, task.target (meV/atom, energy only), task.intent and task.experiment",
        ));
    }
    let Some(text) = &t.target else {
        return Ok(None);
    };
    if t.prop != "energy" {
        return Err(unsupported(
            &format!(
                "task.target with task.prop = {:?} on a plane-wave cell job: the measured (cutoff, k-mesh) ladder is a contract on the energy",
                t.prop
            ),
            "converge the energy with task.prop = \"energy\" and a target, then pin the rung it reached",
        ));
    }
    target(text).map(Some)
}

fn top_level(spec: &JobSpec) -> Result<()> {
    if spec.schema != JOB_SCHEMA {
        return Err(invalid("schema", "unsupported job schema"));
    }
    if spec.embedding.is_some() {
        return Err(unsupported(
            "embedding on a plane-wave cell job: point-charge embedding of a periodic cell is not implemented",
            "remove the embedding block",
        ));
    }
    if spec.product.is_some() {
        return Err(unsupported(
            "product on a plane-wave cell job: reaction paths in a cell are not implemented",
            "remove the product block",
        ));
    }
    if !spec.engine.is_empty() {
        return Err(unsupported(
            "engine controls on a plane-wave cell job: the engine block holds the settings of the molecular SCF, and a setting accepted and discarded is the failure that block's rule exists to prevent",
            "the plane-wave controls are cell.plane_wave: tolerances, mixing, davidson, occupations",
        ));
    }
    if !spec.params.is_empty() {
        return Err(unsupported(
            "params on a plane-wave cell job: free-form options are read by nothing",
            "the plane-wave controls are cell.plane_wave",
        ));
    }
    if spec.mol.charge != 0 || spec.mol.mult != 1 {
        return Err(invalid(
            "mol",
            "mol.charge and mol.mult are not read by a plane-wave cell job: write the cell charge as cell.plane_wave.charge and the spin treatment as cell.plane_wave.spin",
        ));
    }
    Ok(())
}

fn cell_members(cell: &CellSpec) -> Result<()> {
    if cell.periodic.iter().filter(|&&p| p).count() < 2 {
        return Err(unsupported(
            "a plane-wave calculation on a wire or an isolated cell",
            "cells periodic in all three directions, and slabs with exactly one open direction, are supported; no wire or molecular electrostatics is implemented in the plane-wave engine",
        ));
    }
    for (member, present, reason) in [
        (
            "charges_e",
            !cell.charges_e.is_empty(),
            "point charges belong to EWALD and PERIODIC-BADER jobs; the ions of a plane-wave job are its pseudopotentials",
        ),
        (
            "ewald",
            cell.ewald.is_some(),
            "the ion–ion Ewald sum of a plane-wave job is the engine's own, bounded to its own tolerance",
        ),
        (
            "bader",
            cell.bader.is_some(),
            "supplied-density populations are the PERIODIC-BADER method",
        ),
        (
            "symmetry",
            cell.symmetry.is_some(),
            "geometry diagnostics are an EWALD job; the plane-wave reduction is cell.plane_wave.symmetry",
        ),
        (
            "automatic_symmetry",
            cell.automatic_symmetry.is_some(),
            "geometry diagnostics are an EWALD job; the plane-wave reduction is cell.plane_wave.symmetry",
        ),
        (
            "kmesh",
            cell.kmesh.is_some(),
            "that block is the geometry-only mesh diagnostic of an EWALD job; the plane-wave mesh is cell.plane_wave.kmesh",
        ),
    ] {
        if present {
            return Err(invalid(
                &format!("cell.{member}"),
                &format!("not read by a plane-wave cell job: {reason}"),
            ));
        }
    }
    Ok(())
}

/// The canonical plane-wave block and the engine settings it stands for.
#[allow(clippy::too_many_lines)] // One paragraph per control, in the order of the block.
fn controls(block: &PlaneWaveSpec, periodic: [bool; 3]) -> Result<(PlaneWaveSpec, Settings)> {
    let field = |member: &str| format!("cell.plane_wave.{member}");
    if !finite_positive(block.cutoff_ha) {
        return Err(invalid(
            &field("cutoff_ha"),
            "the plane-wave cutoff must be positive and finite, in Hartree",
        ));
    }
    let mesh = block.kmesh;
    if mesh.divisions.contains(&0)
        || mesh
            .divisions
            .iter()
            .zip(periodic)
            .any(|(n, open)| !open && *n != 1)
    {
        return Err(invalid(
            &field("kmesh.divisions"),
            "every division must be at least 1, and the open axis of a slab takes exactly 1",
        ));
    }
    let centering = mesh.centering.unwrap_or(KmeshCentering::Gamma);
    let half_shift = mesh.half_shift.unwrap_or([false; 3]);
    let mut settings = Settings::new(Energy::hartree(block.cutoff_ha), mesh.divisions);
    settings.kmesh = MeshSpec {
        divisions: mesh.divisions,
        centering: match centering {
            KmeshCentering::Gamma => Centering::Gamma,
            KmeshCentering::MonkhorstPack => Centering::MonkhorstPack,
        },
        half_shift,
    };

    let mut occupations = block.occupations.unwrap_or(PlaneWaveOccupationsSpec {
        kind: PlaneWaveSmearing::Fixed,
        width_ha: None,
        order: None,
    });
    // The plane-wave engine's Methfessel–Paxton scheme is first order: an
    // order of one says so and is dropped from the identity, so the two
    // spellings are one job; any other order, or an order on another
    // scheme, is refused.
    match (occupations.kind, occupations.order) {
        (_, None) | (PlaneWaveSmearing::MethfesselPaxton, Some(1)) => occupations.order = None,
        (PlaneWaveSmearing::MethfesselPaxton, Some(order)) => {
            return Err(unsupported(
                &format!(
                    "Methfessel-Paxton smearing of order {order} on the plane-wave engine ({})",
                    field("occupations.order")
                ),
                "the plane-wave engine's Methfessel-Paxton scheme is first order; the Gaussian periodic engine (GTO-HF, GTO-DFT) offers orders 1 to 4",
            ));
        }
        (_, Some(_)) => {
            return Err(invalid(
                &field("occupations.order"),
                "an order is read by methfessel_paxton smearing only; remove it",
            ));
        }
    }
    settings.occupations = match (occupations.kind, occupations.width_ha) {
        (PlaneWaveSmearing::Fixed, None) => Occupations::Fixed,
        (PlaneWaveSmearing::Fixed, Some(_)) => {
            return Err(invalid(
                &field("occupations.width_ha"),
                "fixed occupations have no width; remove it or name a smearing",
            ));
        }
        (_, None) => {
            return Err(invalid(
                &field("occupations.width_ha"),
                "a smearing needs its width in Hartree; none is assumed",
            ));
        }
        (_, Some(width)) if !finite_positive(width) => {
            return Err(invalid(
                &field("occupations.width_ha"),
                "the smearing width must be positive and finite, in Hartree",
            ));
        }
        (PlaneWaveSmearing::FermiDirac, Some(width)) => Occupations::FermiDirac { width },
        (PlaneWaveSmearing::Gaussian, Some(width)) => Occupations::Gaussian { width },
        (PlaneWaveSmearing::MethfesselPaxton, Some(width)) => {
            Occupations::MethfesselPaxton { width }
        }
        (PlaneWaveSmearing::Cold, Some(width)) => Occupations::Cold { width },
    };

    let spin = block.spin.unwrap_or(PlaneWaveSpinSpec {
        polarised: false,
        initial_moment: None,
        fixed_moment: None,
    });
    let spin = if spin.polarised {
        let Some(initial) = spin.initial_moment.or(spin.fixed_moment) else {
            return Err(invalid(
                &field("spin"),
                "a polarised run needs initial_moment or fixed_moment in Bohr magnetons; no starting moment is assumed",
            ));
        };
        if !initial.is_finite() || spin.fixed_moment.is_some_and(|m| !m.is_finite()) {
            return Err(invalid(&field("spin"), "moments must be finite"));
        }
        settings.spin = Spin::Collinear {
            initial_moment: initial,
            fixed_moment: spin.fixed_moment,
        };
        PlaneWaveSpinSpec {
            polarised: true,
            initial_moment: Some(initial),
            fixed_moment: spin.fixed_moment,
        }
    } else {
        if spin.initial_moment.is_some() || spin.fixed_moment.is_some() {
            return Err(invalid(
                &field("spin"),
                "a moment on an unpolarised run would be accepted and discarded; set polarised = true",
            ));
        }
        spin
    };

    if let Some(extra) = block.extra_bands {
        settings.extra_bands = extra as usize;
    }
    if let Some(charge) = block.charge {
        if !charge.is_finite() {
            return Err(invalid(&field("charge"), "the cell charge must be finite"));
        }
        settings.charge = charge;
    }
    if let Some(symmetry) = block.symmetry {
        settings.symmetry = match symmetry {
            PlaneWaveSymmetry::TimeReversal => Symmetry::TimeReversal,
            PlaneWaveSymmetry::SpaceGroup => Symmetry::SpaceGroup,
        };
    }
    if let Some(allow) = block.allow_low_cutoff {
        settings.allow_low_cutoff = allow;
    }
    if let Some(correct) = block.dipole_correction {
        settings.dipole_correction = correct;
    }
    if let Some(n) = block.max_iterations {
        settings.max_iterations = n;
    }
    if let Some(tolerance) = block.energy_tolerance_ha {
        settings.energy_tolerance = tolerance;
    }
    if let Some(tolerance) = block.density_tolerance {
        settings.density_tolerance = tolerance;
    }
    let supplied = block.mixing.unwrap_or(PlaneWaveMixingSpec {
        alpha: None,
        kerker: None,
        history: None,
        preconditioner: None,
    });
    settings.mixing = mixing::Controls {
        alpha: supplied.alpha.unwrap_or(settings.mixing.alpha),
        kerker: supplied.kerker.unwrap_or(settings.mixing.kerker),
        history: supplied
            .history
            .map_or(settings.mixing.history, |h| h as usize),
        preconditioner: match supplied.preconditioner {
            Some(PlaneWavePreconditioner::Ldos) => mixing::Preconditioner::Ldos,
            Some(PlaneWavePreconditioner::Kerker) => mixing::Preconditioner::Kerker,
            None => settings.mixing.preconditioner,
        },
    };
    if settings.mixing.preconditioner == mixing::Preconditioner::Ldos
        && !matches!(settings.spin, Spin::Unpolarised)
    {
        return Err(unsupported(
            "cell.plane_wave.mixing.preconditioner = \"ldos\" on a spin-polarised run",
            "the LDOS preconditioner acts on the total density alone and would break the empty-channel guarantee of the magnetisation step; use \"kerker\"",
        ));
    }
    let supplied = block.davidson.unwrap_or(PlaneWaveDavidsonSpec {
        max_iterations: None,
        tolerance_ha: None,
        subspace_factor: None,
    });
    settings.davidson = davidson::Controls {
        max_iterations: supplied
            .max_iterations
            .unwrap_or(settings.davidson.max_iterations),
        tolerance: supplied.tolerance_ha.unwrap_or(settings.davidson.tolerance),
        subspace_factor: supplied
            .subspace_factor
            .map_or(settings.davidson.subspace_factor, |f| f as usize),
    };
    // The engine checks these as well; here they carry the field's name.
    let sound = settings.max_iterations > 0
        && finite_positive(settings.energy_tolerance)
        && finite_positive(settings.density_tolerance)
        && settings.mixing.alpha > 0.0
        && settings.mixing.alpha <= 1.0
        && settings.mixing.kerker >= 0.0
        && settings.mixing.kerker.is_finite()
        && settings.mixing.history > 0
        && settings.davidson.max_iterations > 0
        && finite_positive(settings.davidson.tolerance)
        && settings.davidson.subspace_factor >= 2;
    if !sound {
        return Err(invalid(
            "cell.plane_wave",
            "need at least one self-consistency and one eigensolver cycle, positive finite tolerances, a mixing fraction in (0, 1], a nonnegative Kerker wavevector, a mixing history of at least 1 and a subspace factor of at least 2",
        ));
    }

    let shells = block.hubbard.clone().unwrap_or_default();
    if shells.len() > hubbard::MAX_SHELLS {
        return Err(unsupported(
            &format!("{} Hubbard shells in one plane-wave job", shells.len()),
            &format!(
                "the engine carries at most {} (element, shell) entries",
                hubbard::MAX_SHELLS
            ),
        ));
    }
    let mut canonical_shells = Vec::with_capacity(shells.len());
    for (slot, shell) in shells.iter().enumerate() {
        let (parsed, written) = hubbard_shell(shell)?;
        settings.hubbard[slot] = Some(parsed);
        canonical_shells.push(written);
    }

    #[allow(clippy::cast_possible_truncation)] // Engine defaults and u32 inputs, far below 2^32.
    let canonical = PlaneWaveSpec {
        cutoff_ha: block.cutoff_ha,
        kmesh: PlaneWaveMeshSpec {
            divisions: mesh.divisions,
            centering: Some(centering),
            half_shift: Some(half_shift),
        },
        occupations: Some(occupations),
        spin: Some(spin),
        extra_bands: Some(settings.extra_bands as u32),
        charge: Some(settings.charge),
        symmetry: Some(match settings.symmetry {
            Symmetry::TimeReversal => PlaneWaveSymmetry::TimeReversal,
            Symmetry::SpaceGroup => PlaneWaveSymmetry::SpaceGroup,
        }),
        allow_low_cutoff: Some(settings.allow_low_cutoff),
        hubbard: Some(canonical_shells),
        dipole_correction: Some(settings.dipole_correction),
        max_iterations: Some(settings.max_iterations),
        energy_tolerance_ha: Some(settings.energy_tolerance),
        density_tolerance: Some(settings.density_tolerance),
        mixing: Some(PlaneWaveMixingSpec {
            alpha: Some(settings.mixing.alpha),
            kerker: Some(settings.mixing.kerker),
            history: Some(settings.mixing.history as u32),
            // The preconditioner enters the identity only when it changes the step.
            preconditioner: (settings.mixing.preconditioner == mixing::Preconditioner::Ldos)
                .then_some(PlaneWavePreconditioner::Ldos),
        }),
        davidson: Some(PlaneWaveDavidsonSpec {
            max_iterations: Some(settings.davidson.max_iterations),
            tolerance_ha: Some(settings.davidson.tolerance),
            subspace_factor: Some(settings.davidson.subspace_factor as u32),
        }),
        eigenvalues: Some(block.eigenvalues.unwrap_or(true)),
        // Written by `kinetic_controls`, and only when set: a job that
        // names none of the three keeps the identity it had.
        allow_functional_mismatch: None,
        core_kinetic: None,
        density_grid_factor: None,
        // Written by `hybrid_controls`, for a hybrid only.
        exchange: None,
        // Written by `pseudopotential_controls`, and only when one is chosen.
        pseudopotentials: None,
        // Written by `solvation::resolve`, and only when asked for.
        solvation: None,
        fixed_potential: None,
    };
    Ok((canonical, settings))
}

fn hubbard_shell(shell: &PlaneWaveHubbardSpec) -> Result<(hubbard::Shell, PlaneWaveHubbardSpec)> {
    let refuse = |message: &str| invalid("cell.plane_wave.hubbard", message);
    let z = qemicore_mol::element::atomic_number(&shell.element)?;
    let text = shell.shell.trim();
    let digits: String = text.chars().take_while(char::is_ascii_digit).collect();
    let letter = text[digits.len()..].to_ascii_lowercase();
    let n: u32 = digits
        .parse()
        .map_err(|_| refuse("a shell is a principal quantum number and a letter, e.g. \"2p\""))?;
    let l = match letter.as_str() {
        "s" => 0,
        "p" => 1,
        "d" => 2,
        "f" => 3,
        _ => {
            return Err(refuse(
                "a shell is a principal quantum number and a letter, e.g. \"2p\"",
            ));
        }
    };
    if l > hubbard::MAX_L {
        return Err(unsupported(
            &format!(
                "a Hubbard correction on the {}{letter} shell of {} in the plane-wave engine",
                n, shell.element
            ),
            "DFT+U is implemented on s and p shells; the bundled pseudopotentials stop at argon and carry no d shell",
        ));
    }
    if !shell.u_ha.is_finite() {
        return Err(refuse("U must be finite, in Hartree"));
    }
    Ok((
        hubbard::Shell {
            z,
            n,
            l,
            u: shell.u_ha,
        },
        PlaneWaveHubbardSpec {
            element: qemicore_mol::element::symbol(z)?.to_string(),
            shell: format!("{n}{letter}"),
            u_ha: shell.u_ha,
        },
    ))
}

/// The canonical spelling of a k path. `bands` is the default band count,
/// when the block has one.
fn path(block: &PlaneWaveBandsSpec, field: &str, bands: Option<u32>) -> Result<PlaneWaveBandsSpec> {
    let count = block.bands.or(bands).ok_or_else(|| {
        invalid(
            &format!("{field}.bands"),
            "the number of bands has no default here; state it",
        )
    })?;
    if count == 0 || count as usize > davidson::MAX_BANDS {
        return Err(invalid(
            &format!("{field}.bands"),
            &format!(
                "between 1 and {} bands, the eigensolver's ceiling",
                davidson::MAX_BANDS
            ),
        ));
    }
    match (&block.standard_path, &block.kpoints) {
        (Some(name), None) => {
            let name = name.to_ascii_lowercase();
            if !STANDARD_PATHS.contains(&name.as_str()) {
                return Err(invalid(
                    &format!("{field}.standard_path"),
                    &format!(
                        "standard paths are tabulated for {}; every other lattice takes {field}.kpoints",
                        STANDARD_PATHS.join(", ")
                    ),
                ));
            }
            let subdivisions = block.subdivisions.unwrap_or(DEFAULT_SUBDIVISIONS);
            if subdivisions == 0 || subdivisions as usize > MAX_PATH_POINTS {
                return Err(invalid(
                    &format!("{field}.subdivisions"),
                    &format!("between 1 and {MAX_PATH_POINTS} steps per leg"),
                ));
            }
            Ok(PlaneWaveBandsSpec {
                standard_path: Some(name),
                subdivisions: Some(subdivisions),
                kpoints: None,
                bands: Some(count),
            })
        }
        (None, Some(points)) => {
            if block.subdivisions.is_some() {
                return Err(invalid(
                    &format!("{field}.subdivisions"),
                    "subdivisions belong to a standard path; supplied k points are used as written",
                ));
            }
            if points.is_empty()
                || points.len() > MAX_PATH_POINTS
                || points.iter().flatten().any(|x| !x.is_finite())
            {
                return Err(invalid(
                    &format!("{field}.kpoints"),
                    &format!("between 1 and {MAX_PATH_POINTS} finite k points"),
                ));
            }
            Ok(PlaneWaveBandsSpec {
                standard_path: None,
                subdivisions: None,
                kpoints: Some(points.clone()),
                bands: Some(count),
            })
        }
        _ => Err(invalid(
            field,
            "exactly one of standard_path and kpoints: a path is either the tabulated one of a named lattice or the points as written",
        )),
    }
}

fn dos_block(block: &PlaneWaveDosSpec) -> Result<PlaneWaveDosSpec> {
    if !finite_positive(block.width_ha) {
        return Err(invalid(
            "cell.dos.width_ha",
            "the broadening width must be positive and finite, in Hartree",
        ));
    }
    let points = block.points.unwrap_or(DEFAULT_DOS_POINTS);
    if points < 2 || points as usize > dos::MAX_POINTS {
        return Err(invalid(
            "cell.dos.points",
            &format!("between 2 and {} samples", dos::MAX_POINTS),
        ));
    }
    let (window_ha, margin_widths) = match (block.window_ha, block.margin_widths) {
        (Some(_), Some(_)) => {
            return Err(invalid(
                "cell.dos.margin_widths",
                "the margin sizes the automatic window; with window_ha it would be accepted and discarded",
            ));
        }
        (Some(window), None) => {
            if !(window[0].is_finite() && window[1].is_finite() && window[1] > window[0]) {
                return Err(invalid(
                    "cell.dos.window_ha",
                    "an increasing finite window, in Hartree",
                ));
            }
            (Some(window), None)
        }
        (None, margin) => {
            let margin = margin.unwrap_or(DEFAULT_DOS_MARGIN);
            if !finite_positive(margin) {
                return Err(invalid(
                    "cell.dos.margin_widths",
                    "the margin must be positive and finite, in widths",
                ));
            }
            (None, Some(margin))
        }
    };
    Ok(PlaneWaveDosSpec {
        width_ha: block.width_ha,
        window_ha,
        margin_widths,
        points: Some(points),
    })
}

fn ladder_block(block: Option<&PlaneWaveLadderSpec>) -> Result<PlaneWaveLadderSpec> {
    let factor = block
        .and_then(|b| b.cutoff_factor)
        .unwrap_or(DEFAULT_CUTOFF_FACTOR);
    let step = block.and_then(|b| b.mesh_step).unwrap_or(DEFAULT_MESH_STEP);
    let cutoff_rungs = block
        .and_then(|b| b.max_cutoff_rungs)
        .unwrap_or(DEFAULT_MAX_RUNGS);
    let mesh_rungs = block
        .and_then(|b| b.max_mesh_rungs)
        .unwrap_or(DEFAULT_MAX_RUNGS);
    if !(factor.is_finite() && factor > 1.0 && factor <= MAX_CUTOFF_FACTOR) {
        return Err(invalid(
            "cell.ladder.cutoff_factor",
            &format!("a factor above 1 and at most {MAX_CUTOFF_FACTOR}"),
        ));
    }
    if step == 0 || step > 16 {
        return Err(invalid(
            "cell.ladder.mesh_step",
            "between 1 and 16 divisions per rung",
        ));
    }
    for (member, rungs) in [
        ("max_cutoff_rungs", cutoff_rungs),
        ("max_mesh_rungs", mesh_rungs),
    ] {
        if !(2..=MAX_RUNGS).contains(&rungs) {
            return Err(invalid(
                &format!("cell.ladder.{member}"),
                &format!(
                    "between 2 and {MAX_RUNGS} rungs: a change is measured between two, and the limit bounds the cost"
                ),
            ));
        }
    }
    Ok(PlaneWaveLadderSpec {
        cutoff_factor: Some(factor),
        mesh_step: Some(step),
        max_cutoff_rungs: Some(cutoff_rungs),
        max_mesh_rungs: Some(mesh_rungs),
    })
}

pub(super) fn mesh_points(mesh: [u32; 3], field: &str) -> Result<usize> {
    let points = mesh
        .iter()
        .try_fold(1_usize, |total, n| total.checked_mul(*n as usize));
    match points {
        Some(points) if points > 0 && points <= bloch::MAX_KPOINTS => Ok(points),
        _ => Err(invalid(
            field,
            &format!(
                "a mesh of 1 to {} points, the ceiling of the Wannier engine",
                bloch::MAX_KPOINTS
            ),
        )),
    }
}

#[allow(clippy::too_many_lines)] // One paragraph per member of the block.
fn wannier_block(block: &WannierSpec) -> Result<WannierSpec> {
    mesh_points(block.mesh, "cell.wannier.mesh")?;
    if block.bands == 0 || block.bands as usize > davidson::MAX_BANDS {
        return Err(invalid(
            "cell.wannier.bands",
            &format!(
                "between 1 and {} bands, the eigensolver's ceiling",
                davidson::MAX_BANDS
            ),
        ));
    }
    let mut functions = 0_usize;
    for trial in &block.trials {
        functions += match trial {
            WannierTrialSpec::Gaussian {
                centre,
                l,
                m,
                width_bohr,
            } => {
                if centre.iter().any(|x| !x.is_finite())
                    || *l > 2
                    || *m > 2 * *l
                    || !finite_positive(*width_bohr)
                {
                    return Err(invalid(
                        "cell.wannier.trials",
                        "a Gaussian trial needs a finite centre, l of at most 2, m in 0..2l+1 and a positive width in Bohr",
                    ));
                }
                1
            }
            WannierTrialSpec::Atomic { .. } => 1,
            WannierTrialSpec::Sp3 {
                centre,
                width_bohr,
                orientation,
            } => {
                #[allow(clippy::float_cmp)] // The two orientations are exactly ±1.
                let oriented = *orientation == 1.0 || *orientation == -1.0;
                if centre.iter().any(|x| !x.is_finite())
                    || !finite_positive(*width_bohr)
                    || !oriented
                {
                    return Err(invalid(
                        "cell.wannier.trials",
                        "an sp3 trial needs a finite centre, a positive width in Bohr and an orientation of 1 or -1",
                    ));
                }
                4
            }
        };
    }
    if functions == 0 || functions > overlaps::MAX_WANNIER {
        return Err(invalid(
            "cell.wannier.trials",
            &format!(
                "between 1 and {} trial functions (an sp3 entry is four); they are the Wannier functions' starting point and none is chosen for you",
                overlaps::MAX_WANNIER
            ),
        ));
    }
    let defaults = mlwf::Controls::default();
    let supplied = block.localise.clone().unwrap_or(WannierLocaliseSpec {
        method: None,
        max_iterations: None,
        tolerance_bohr2: None,
        step: None,
        reality_check: None,
    });
    let method = supplied.method.map_or_else(
        || "conjugate_gradient".to_string(),
        |m| m.to_ascii_lowercase(),
    );
    if method != "conjugate_gradient" && method != "steepest_descent" {
        return Err(invalid(
            "cell.wannier.localise.method",
            "\"conjugate_gradient\" or \"steepest_descent\"",
        ));
    }
    let localise = WannierLocaliseSpec {
        method: Some(method),
        max_iterations: Some(supplied.max_iterations.unwrap_or(defaults.max_iterations)),
        tolerance_bohr2: Some(supplied.tolerance_bohr2.unwrap_or(defaults.tolerance)),
        step: Some(supplied.step.unwrap_or(defaults.step)),
        reality_check: Some(supplied.reality_check.unwrap_or(defaults.reality_check)),
    };
    let (group, outer, frozen, disentangling) = match (block.group, block.outer_window_ha) {
        (Some(group), None) => {
            if block.frozen_window_ha.is_some() || block.disentangle.is_some() {
                return Err(invalid(
                    "cell.wannier",
                    "frozen_window_ha and disentangle belong to entangled bands (outer_window_ha); with group they would be accepted and discarded",
                ));
            }
            if group[0] >= group[1] || group[1] > block.bands {
                return Err(invalid(
                    "cell.wannier.group",
                    "[first, end) with first < end <= cell.wannier.bands, counted from zero",
                ));
            }
            if (group[1] - group[0]) as usize != functions {
                return Err(invalid(
                    "cell.wannier.trials",
                    &format!(
                        "an isolated group of {} bands takes exactly that many trial functions, not {functions}; more states than functions is the entangled case (outer_window_ha)",
                        group[1] - group[0]
                    ),
                ));
            }
            (Some(group), None, None, None)
        }
        (None, Some(outer)) => {
            if !outer.min.is_finite()
                || outer
                    .max
                    .is_some_and(|max| !(max.is_finite() && max > outer.min))
                || block
                    .frozen_window_ha
                    .is_some_and(|f| !(f[0].is_finite() && f[1].is_finite() && f[1] > f[0]))
            {
                return Err(invalid(
                    "cell.wannier.outer_window_ha",
                    "increasing finite windows in Hartree; only the outer window's upper edge may be left open",
                ));
            }
            let defaults = disentangle::Controls::default();
            let supplied = block.disentangle.unwrap_or(WannierDisentangleSpec {
                max_iterations: None,
                tolerance_bohr2: None,
                mixing: None,
            });
            (
                None,
                Some(outer),
                block.frozen_window_ha,
                Some(WannierDisentangleSpec {
                    max_iterations: Some(
                        supplied.max_iterations.unwrap_or(defaults.max_iterations),
                    ),
                    tolerance_bohr2: Some(supplied.tolerance_bohr2.unwrap_or(defaults.tolerance)),
                    mixing: Some(supplied.mixing.unwrap_or(defaults.mixing)),
                }),
            )
        }
        _ => {
            return Err(invalid(
                "cell.wannier",
                "exactly one of group (an isolated band group) and outer_window_ha (entangled bands): the subspace is not chosen for you",
            ));
        }
    };
    Ok(WannierSpec {
        mesh: block.mesh,
        bands: block.bands,
        group,
        outer_window_ha: outer,
        frozen_window_ha: frozen,
        trials: block.trials.clone(),
        localise: Some(localise),
        disentangle: disentangling,
    })
}

#[allow(clippy::too_many_lines)] // One paragraph per member of the block.
fn downfold_block(block: Option<&DownfoldSpec>, wannier: &WannierSpec) -> Result<DownfoldSpec> {
    let empty = DownfoldSpec {
        interactions: None,
        shells: None,
        exchange: None,
        screening: None,
        reference_path: None,
        coarser_mesh: None,
        export: None,
        frequencies: None,
        frequency_bands: None,
        real_frequencies: None,
        broadening_ha: None,
        coulomb: None,
    };
    let block = block.unwrap_or(&empty);
    let kind = block
        .interactions
        .as_ref()
        .map_or_else(|| "bare".to_string(), |k| k.to_ascii_lowercase());
    if !INTERACTIONS.contains(&kind.as_str()) {
        return Err(invalid(
            "cell.downfold.interactions",
            &format!("one of {}", INTERACTIONS.join(", ")),
        ));
    }
    let defaults = interactions::Controls::default();
    #[allow(clippy::cast_possible_truncation)] // The engine default is a small count.
    let (shells, exchange) = if kind == "none" {
        if block.shells.is_some() || block.exchange.is_some() || block.coarser_mesh.is_some() {
            return Err(invalid(
                "cell.downfold",
                "shells, exchange and coarser_mesh describe interactions; with interactions = \"none\" they would be accepted and discarded",
            ));
        }
        (None, None)
    } else {
        (
            Some(block.shells.unwrap_or(defaults.shells as u32)),
            Some(block.exchange.unwrap_or(defaults.exchange)),
        )
    };
    let screened = kind == "crpa" || kind == "rpa";
    let screening = match (&block.screening, screened) {
        (Some(s), true) => {
            let elements = s
                .elements
                .as_ref()
                .map_or_else(|| "automatic".to_string(), |e| e.to_ascii_lowercase());
            if !["automatic", "transform", "coefficients"].contains(&elements.as_str()) {
                return Err(invalid(
                    "cell.downfold.screening.elements",
                    "\"automatic\", \"transform\" or \"coefficients\"",
                ));
            }
            if s.bands == 0
                || s.bands > wannier.bands
                || !finite_positive(s.cutoff_ha)
                || !finite_positive(s.cutoff_step_ha)
                || s.band_step == 0
            {
                return Err(invalid(
                    "cell.downfold.screening",
                    "bands between 1 and cell.wannier.bands, a positive dielectric cutoff, and positive steps for the two convergence sequences",
                ));
            }
            Some(DownfoldScreeningSpec {
                bands: s.bands,
                cutoff_ha: s.cutoff_ha,
                band_step: s.band_step,
                cutoff_step_ha: s.cutoff_step_ha,
                elements: Some(elements),
            })
        }
        (None, true) => {
            return Err(invalid(
                "cell.downfold.screening",
                "a screened interaction needs the bands and the dielectric cutoff of its polarisation, with the steps of their convergence sequences; none is assumed",
            ));
        }
        (Some(_), false) => {
            return Err(invalid(
                "cell.downfold.screening",
                "screening controls with unscreened interactions would be accepted and discarded; set interactions = \"crpa\" or \"rpa\"",
            ));
        }
        (None, false) => None,
    };
    let reference_path = block
        .reference_path
        .as_ref()
        .map(|p| path(p, "cell.downfold.reference_path", Some(wannier.bands)))
        .transpose()?;
    if let Some(coarser) = block.coarser_mesh {
        mesh_points(coarser, "cell.downfold.coarser_mesh")?;
        if coarser.iter().zip(wannier.mesh).any(|(c, m)| *c > m) || coarser == wannier.mesh {
            return Err(invalid(
                "cell.downfold.coarser_mesh",
                "a mesh with no more divisions than cell.wannier.mesh along any axis, and fewer along at least one",
            ));
        }
    }
    let mut export: Vec<String> = block
        .export
        .clone()
        .unwrap_or_default()
        .iter()
        .map(|e| e.to_ascii_lowercase())
        .collect();
    if let Some(unknown) = export.iter().find(|e| !EXPORTS.contains(&e.as_str())) {
        return Err(invalid(
            "cell.downfold.export",
            &format!(
                "{unknown:?} is not an export; one or more of {}",
                EXPORTS.join(", ")
            ),
        ));
    }
    export.sort_unstable();
    export.dedup();
    let (frequencies, frequency_bands) = frequency_block(block, screening.as_ref(), wannier)?;
    let (real_frequencies, broadening_ha) = real_axis_block(block, screening.as_ref())?;
    let coulomb = coulomb_block(block, &kind, wannier)?;
    Ok(DownfoldSpec {
        interactions: Some(kind),
        shells,
        exchange,
        screening,
        reference_path,
        coarser_mesh: block.coarser_mesh,
        export: Some(export),
        frequencies,
        frequency_bands,
        real_frequencies,
        broadening_ha,
        coulomb: Some(coulomb),
    })
}

/// `cell.downfold.coulomb`: `"periodic"` or `"slab"`. The slab interaction
/// is read by the static elements only, so it is refused without
/// interactions, with imaginary or real frequencies (which use the periodic
/// interaction), and on a mesh with more than one division along the normal.
fn coulomb_block(block: &DownfoldSpec, kind: &str, wannier: &WannierSpec) -> Result<String> {
    let coulomb = block
        .coulomb
        .as_ref()
        .map_or_else(|| "periodic".to_string(), |c| c.to_ascii_lowercase());
    if !COULOMB.contains(&coulomb.as_str()) {
        return Err(invalid(
            "cell.downfold.coulomb",
            &format!("one of {}", COULOMB.join(", ")),
        ));
    }
    if coulomb == "slab" {
        if kind == "none" {
            return Err(invalid(
                "cell.downfold.coulomb",
                "the slab interaction describes interactions; with interactions = \"none\" it would be accepted and discarded",
            ));
        }
        if block.frequencies.is_some() || block.real_frequencies.is_some() {
            return Err(invalid(
                "cell.downfold.coulomb",
                "the slab interaction screens the static elements only; frequencies and real_frequencies use the periodic interaction, and a model mixing the two would not be one interaction",
            ));
        }
        if wannier.mesh[2] != 1 {
            return Err(invalid(
                "cell.downfold.coulomb",
                "the slab interaction is of a sheet periodic in the plane of the first two lattice vectors: cell.wannier.mesh needs one division along the third",
            ));
        }
    }
    Ok(coulomb)
}

/// A frequency grid as the engine accepts it: between one and
/// [`MAX_FREQUENCIES`] values in Hartree, finite, non-negative, strictly
/// ascending.
fn grid_is_valid(frequencies: &[f64]) -> bool {
    !frequencies.is_empty()
        && frequencies.len() <= MAX_FREQUENCIES
        && frequencies.windows(2).all(|pair| pair[0] < pair[1])
        && frequencies.iter().all(|w| w.is_finite() && *w >= 0.0)
}

/// `cell.downfold.real_frequencies` and `broadening_ha`: read by a screened
/// interaction only, the broadening required by the grid and refused
/// without it.
fn real_axis_block(
    block: &DownfoldSpec,
    screening: Option<&DownfoldScreeningSpec>,
) -> Result<(Option<Vec<f64>>, Option<f64>)> {
    let Some(frequencies) = &block.real_frequencies else {
        if block.broadening_ha.is_some() {
            return Err(invalid(
                "cell.downfold.broadening_ha",
                "the broadening η is read only with cell.downfold.real_frequencies; without them it would be accepted and discarded",
            ));
        }
        return Ok((None, None));
    };
    if screening.is_none() {
        return Err(invalid(
            "cell.downfold.real_frequencies",
            "real frequencies screen the interaction dynamically and are read by interactions = \"crpa\" or \"rpa\" only; with an unscreened interaction they would be accepted and discarded",
        ));
    }
    if !grid_is_valid(frequencies) {
        return Err(invalid(
            "cell.downfold.real_frequencies",
            &format!(
                "between one and {MAX_FREQUENCIES} real frequencies in Hartree, finite, non-negative and strictly ascending (U(−ω) = U(ω)*, so negative ones add nothing)"
            ),
        ));
    }
    match block.broadening_ha {
        Some(eta) if eta.is_finite() && eta > 0.0 => Ok((Some(frequencies.clone()), Some(eta))),
        Some(eta) => Err(invalid(
            "cell.downfold.broadening_ha",
            &format!("the broadening η is {eta}; a positive, finite value in Hartree is required"),
        )),
        None => Err(invalid(
            "cell.downfold.broadening_ha",
            "real frequencies are computed at ω + iη, and η changes every number: give it in Hartree; none is assumed",
        )),
    }
}

/// `cell.downfold.frequencies` and `frequency_bands`: read by a screened
/// interaction only, the grid as the engine accepts it, and the band count
/// written back (the static count when absent) so that both spellings are
/// one job.
fn frequency_block(
    block: &DownfoldSpec,
    screening: Option<&DownfoldScreeningSpec>,
    wannier: &WannierSpec,
) -> Result<(Option<Vec<f64>>, Option<u32>)> {
    let Some(frequencies) = &block.frequencies else {
        if block.real_frequencies.is_some() {
            // The band count of the real axis, written back as for the
            // imaginary one; the screening's presence is checked with the
            // grid.
            let Some(screening) = screening else {
                return Ok((None, None));
            };
            let bands = block.frequency_bands.unwrap_or(screening.bands);
            if bands == 0 || bands > wannier.bands {
                return Err(invalid(
                    "cell.downfold.frequency_bands",
                    "a band count between 1 and cell.wannier.bands",
                ));
            }
            return Ok((None, Some(bands)));
        }
        if block.frequency_bands.is_some() {
            return Err(invalid(
                "cell.downfold.frequency_bands",
                "the band count of the polarisation at complex frequencies is read only with cell.downfold.frequencies or real_frequencies; without them it would be accepted and discarded",
            ));
        }
        return Ok((None, None));
    };
    let Some(screening) = screening else {
        return Err(invalid(
            "cell.downfold.frequencies",
            "imaginary frequencies screen the interaction dynamically and are read by interactions = \"crpa\" or \"rpa\" only; with an unscreened interaction they would be accepted and discarded",
        ));
    };
    if !grid_is_valid(frequencies) {
        return Err(invalid(
            "cell.downfold.frequencies",
            &format!(
                "between one and {MAX_FREQUENCIES} imaginary frequencies in Hartree, finite, non-negative and strictly ascending; include 0 for the static point"
            ),
        ));
    }
    let bands = block.frequency_bands.unwrap_or(screening.bands);
    if bands == 0 || bands > wannier.bands {
        return Err(invalid(
            "cell.downfold.frequency_bands",
            "a band count between 1 and cell.wannier.bands",
        ));
    }
    Ok((Some(frequencies.clone()), Some(bands)))
}

/// A block that belongs to one property and was given with another.
fn misplaced(member: &str, prop: &str) -> QError {
    invalid(
        &format!("cell.{member}"),
        &format!(
            "read only by task.prop = {prop:?} of a plane-wave cell job; on this job it would be accepted and discarded"
        ),
    )
}

/// Validate a plane-wave request and spell it one way.
///
/// # Errors
/// Every refusal of the plane-wave door that follows from the document alone.
#[allow(clippy::too_many_lines)] // The door in order: the document, then one block per property.
pub(crate) fn resolve(spec: &JobSpec) -> Result<Resolved> {
    top_level(spec)?;
    let cell = spec.cell.as_ref().ok_or_else(|| {
        unsupported(
            "method.method = \"PW-DFT\" without a [cell] block: the plane-wave engine computes periodic cells",
            "add the cell block with cell.periodic and cell.plane_wave, and give the structure as CIF or POSCAR",
        )
    })?;
    let format = super::super::input_format(spec, cell)?;
    let (functional_name, functional) = method(spec)?;
    let target = task(spec)?;
    cell_members(cell)?;
    let block = cell.plane_wave.as_ref().ok_or_else(|| {
        invalid(
            "cell.plane_wave",
            "a plane-wave job needs cell.plane_wave with cutoff_ha and kmesh: the basis of a plane-wave calculation is its cutoff, and neither it nor the mesh has a default",
        )
    })?;
    let (mut plane_wave, mut settings) = controls(block, cell.periodic)?;
    kinetic_controls(block, functional_name, &mut plane_wave, &mut settings)?;
    pseudopotential_controls(block, &mut plane_wave, &mut settings)?;
    super::solvation::resolve(block, &mut plane_wave, &mut settings)?;
    if cell.spin.as_deref() == Some("noncollinear")
        && settings.mixing.preconditioner == mixing::Preconditioner::Ldos
    {
        return Err(unsupported(
            "cell.plane_wave.mixing.preconditioner = \"ldos\" with cell.spin = \"noncollinear\"",
            "spinor runs mix the magnetisation vector with the Kerker step; the LDOS preconditioner is implemented in the collinear cycle",
        ));
    }
    if cell.spin_orbit == Some(true) && !settings.pseudopotentials.is_standard() {
        return Err(unsupported(
            "cell.plane_wave.pseudopotentials with cell.spin_orbit = true",
            "spin–orbit runs take the fully relativistic standard set; there is no fully relativistic semicore or refitted-model-core potential",
        ));
    }
    hybrid_controls(spec, block, functional_name, &mut plane_wave, &mut settings)?;
    let prop = spec.task.prop.as_str();
    super::solvation::refuse(cell, &plane_wave, &settings, prop, target.is_some())?;

    let bands = match (&cell.bands, prop) {
        (Some(block), "bands") => Some(path(block, "cell.bands", None)?),
        (None, "bands") => {
            return Err(invalid(
                "cell.bands",
                "task.prop = \"bands\" needs cell.bands: a standard_path or kpoints, and the number of bands",
            ));
        }
        (Some(_), _) => return Err(misplaced("bands", "bands")),
        (None, _) => None,
    };
    let dos = match (&cell.dos, prop) {
        (Some(block), "dos") => Some(dos_block(block)?),
        (None, "dos") => {
            return Err(invalid(
                "cell.dos",
                "task.prop = \"dos\" needs cell.dos with its broadening width_ha; none is assumed",
            ));
        }
        (Some(_), _) => return Err(misplaced("dos", "dos")),
        (None, _) => None,
    };
    let ladder = match (&cell.ladder, target) {
        (block, Some(_)) => Some(ladder_block(block.as_ref())?),
        (Some(_), None) => {
            return Err(invalid(
                "cell.ladder",
                "a ladder is climbed towards task.target (meV/atom); without one it would be accepted and discarded",
            ));
        }
        (None, None) => None,
    };
    // Written as given: only the members set enter the identity.
    if let Some(block) = &cell.budget {
        super::budget::validate(block, target)?;
    }
    let (wannier, downfold) = match (&cell.wannier, prop) {
        (Some(block), "downfold") => {
            let periodic = cell.periodic == [true; 3];
            let polarised = plane_wave.spin.is_some_and(|s| s.polarised);
            let hubbard = plane_wave.hubbard.as_ref().is_some_and(|h| !h.is_empty());
            if !periodic || polarised || hubbard {
                return Err(unsupported(
                    &format!(
                        "task.prop = \"downfold\" on {} with the plane-wave engine",
                        if !periodic {
                            "a slab"
                        } else if polarised {
                            "a spin-polarised ground state"
                        } else {
                            "a ground state with a Hubbard term"
                        }
                    ),
                    "qemicore-wannier builds Bloch states from an unpolarised bulk ground state without DFT+U",
                ));
            }
            let wannier = wannier_block(block)?;
            let downfold = downfold_block(cell.downfold.as_ref(), &wannier)?;
            (Some(wannier), Some(downfold))
        }
        (None, "downfold") => {
            return Err(invalid(
                "cell.wannier",
                "task.prop = \"downfold\" needs cell.wannier: the mesh, the bands, the band group or windows and the trial functions; none is chosen for you",
            ));
        }
        (Some(_), _) => return Err(misplaced("wannier", "downfold")),
        (None, _) => {
            if cell.downfold.is_some() {
                return Err(misplaced("downfold", "downfold"));
            }
            (None, None)
        }
    };

    if let Some(block) = cell.budget.as_ref().and_then(|b| b.downfolding.as_ref()) {
        super::downfolding::validate(block, prop, downfold.as_ref(), wannier.as_ref())?;
    }

    let relax = match (&cell.relax, prop) {
        (block, "optimize") => {
            let periodic = cell.periodic == [true; 3];
            let hubbard = plane_wave.hubbard.as_ref().is_some_and(|h| !h.is_empty());
            let reduced = plane_wave.symmetry == Some(PlaneWaveSymmetry::SpaceGroup);
            let held_symmetry = super::relax::holds_symmetry(block.as_ref())?;
            let cell_held = block.as_ref().and_then(|b| b.strain_mask) == Some([true; 6]);
            if (!periodic || hubbard) && !cell_held {
                return Err(unsupported(
                    &format!(
                        "task.prop = \"optimize\" on {} with the plane-wave engine and a cell free to move",
                        if periodic {
                            "a ground state with a Hubbard term"
                        } else {
                            "a slab"
                        }
                    ),
                    "the cell is relaxed from the stress, and the plane-wave engine has none for a slab or with a Hubbard U; the atoms alone relax from the forces in a held cell, cell.relax.strain_mask = [true, true, true, true, true, true]",
                ));
            }
            if reduced && !held_symmetry {
                return Err(unsupported(
                    "task.prop = \"optimize\" with cell.plane_wave.symmetry = \"space_group\" and no cell.relax.symmetry = \"detect\" in the plane-wave engine",
                    "the engine symmetrises forces and stress with the group of every structure, so the relaxation must hold the same operations as constraints: set cell.relax.symmetry = \"detect\", or reduce the mesh by time reversal alone",
                ));
            }
            let written = super::relax::canonical(block.as_ref());
            super::relax::settings(&written).validate()?;
            Some(written)
        }
        (Some(_), _) => return Err(misplaced("relax", "optimize")),
        (None, _) => None,
    };

    let mut canonical = spec.clone();
    canonical.method.method = METHOD.into();
    canonical.method.functional = functional_name.into();
    canonical.method.basis = BASIS.into();
    canonical.mol.format = Some(format);
    // Provenance does not fork the computation identity, as on every path.
    canonical.task.intent = None;
    canonical.task.experiment = None;
    // The target stays: it decides where the ladder stops, so it sets the answer.
    canonical.task.target = target.map(|value| format!("{value} meV/atom"));
    let resolved_cell = canonical
        .cell
        .as_mut()
        .expect("the cell was read from this document");
    if let Some(block) = resolved_cell.cif_block.as_mut() {
        block.make_ascii_lowercase();
    }
    resolved_cell.plane_wave = Some(plane_wave);
    resolved_cell.bands = bands;
    resolved_cell.dos = dos;
    resolved_cell.ladder = ladder;
    resolved_cell.wannier = wannier;
    resolved_cell.downfold = downfold;
    resolved_cell.relax = relax;
    Ok(Resolved {
        spec: canonical,
        settings,
        functional,
        target,
    })
}
