//! Empirical dispersion through the job layer: `method.dispersion` on a
//! Kohn–Sham or Hartree–Fock job.
//!
//! The models live in [`qemicore_dft::dispersion`] — DFT-D3 with
//! Becke–Johnson damping and DFT-D4 — each with its own card. A correction is
//! a function of the nuclear positions (and for D4 of the total charge)
//! alone: it has no Fock contribution and leaves the density alone, so it is
//! added after the self-consistent field, never inside it.
//!
//! # What runs
//!
//! `method.dispersion = "d3bj"` (two-body D3(BJ), the vendored row's
//! `s9 = 0`), `"d3bj-atm"` (the same row with the upstream three-body
//! Axilrod–Teller–Muto term) or `"d4"` (D4 with its fitted three-body term
//! and the molecule's total charge in its EEQ charges), on an RKS or UKS job
//! with `method.functional` = PBE, PBE0, B3LYP, BLYP or SCAN, or on an RHF or
//! UHF job with no functional (the Hartree–Fock rows Grimme fitted), for
//! `task.prop` in [`PROPERTIES`]:
//!
//! - the energy: `energy.total` is `Dispersion::add_to_energy` of the
//!   converged SCF energy, `energy.scf` the SCF energy alone;
//! - the gradient: `Dispersion::add_to_gradient` of the SCF gradient, at the
//!   geometry it is taken at — every cycle of an optimisation, saddle search,
//!   reaction path and band, so each driver follows the corrected surface. A
//!   numerical gradient (`task.step`) differences corrected energies instead,
//!   the correction evaluated at every displaced geometry;
//! - the Hessian: a frequency, saddle, IRC or anharmonic job on the
//!   finite-difference route differences corrected gradients, so its
//!   curvature is the corrected surface's to the stencil's own error. On the
//!   analytic route (`engine.hessian_response = "analytic"`) the dispersion
//!   Hessian — central differences of the analytic dispersion gradient,
//!   [`qemicore_dft::dispersion::hessian`], step
//!   [`qemicore_dft::dispersion::hessian::STEP`] — is added to the analytic
//!   electronic Hessian and the dispersion gradient to its gradient before the
//!   normal modes are found. Frequencies, zero-point energy, thermochemistry
//!   and IR intensities then describe the corrected surface;
//! - in an environment (C-PCM, COSMO, SMD, point or Gaussian charges): the
//!   correction is added to the energy converged in the environment, and its
//!   gradient to the environment gradient, exactly as in the gas phase. This
//!   is the convention of Gaussian, ORCA and Q-Chem: the D3/D4 energy depends
//!   on the nuclear positions alone and does not couple to the reaction field
//!   or the external charges (which are not atoms and have no dispersion
//!   partners). The solvation block's gas-phase and solvated energies stay SCF
//!   energies, so its free energy is unchanged: the correction, identical in
//!   both phases at one geometry, cancels from the difference.
//!
//! The `dispersion` result block names the model, the damping row and its
//! parameters, the energy and its two- and three-body parts, the coordination
//! numbers, D4's charges, and the vendored data files with the hashes
//! `data/dispersion/manifest.json` records.
//!
//! # Explicit damping parameters
//!
//! `method.dispersion_parameters = {s6, s8, a1, a2, s9}`, each optional, is
//! the library's `DampingOverride`. All of `s6`, `s8`, `a1` and `a2` stand
//! alone — no row is read, so a functional without a vendored row or a
//! composed `method.xc` can be corrected, and the result's
//! `dispersion.parameters_label` is `custom`; fewer are laid over the
//! functional's row, labelled `<row>+override`. `resolve` is the one
//! place a job's parameters are resolved, so the override reaches the
//! energy, the gradient and both Hessian routes. Absent, the vendored row is
//! read by the calls it always was.
//!
//! # What is refused, and where
//!
//! `validate_request`, which every entry point calls before routing, so a
//! refusal names the correction whichever route the rest of the request
//! would have taken: a model that is not one; every functional without a
//! vendored row — the local SVWN among them, for which no D3(BJ) or D4 row
//! was ever published, and ωB97M-V, which carries VV10 nonlocal correlation,
//! in the library's words — and a composed `method.xc`; a response,
//! polarizability, excited-state, dynamics or resource job (none adds the
//! term); a periodic cell; the accuracy contract, whose ladder and
//! calibration are for uncorrected energies; correlated and multireference
//! methods (MP2-D3 exists in the literature but its rows are not the
//! density-functional ones vendored here) and ROHF; fresh torsional scans and
//! isotopologue spectra, which converge references or report energies of
//! their own without the term; and every route of its own (ECP, X2C, a
//! retained interaction, fragment and resource machinery) that would carry
//! the field without adding the term.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::result::{DispersionDataFile, DispersionInfo, DispersionParameters};
use qemicore_common::{QError, Result};
use qemicore_dft::dispersion::d3::{self, DampingOverride, Derivatives, Dispersion, Parameters};
use qemicore_dft::dispersion::d4;
use qemicore_mol::Molecule;

/// The models a job may name, as the canonical document spells them.
pub const MODELS: [&str; 3] = ["d3bj", "d3bj-atm", "d4"];

/// The functionals a vendored damping row exists for, as `method.functional`
/// names them. Hartree–Fock — no `method.functional` — has a row too
/// ([`HARTREE_FOCK`]).
pub const FUNCTIONALS: [&str; 6] = ["PBE", "PBE0", "B3LYP", "B3LYP-G", "BLYP", "SCAN"];

/// The r²SCAN family, each member with its own vendored row in both
/// tables; listed apart from [`FUNCTIONALS`], which is the list every
/// capability document since the first has carried.
pub const R2SCAN_FUNCTIONALS: [&str; 4] = crate::mean_field::R2SCAN_FAMILY;

/// The functionals whose name carries DFT-D4: the D4 refits of the VV10
/// functionals (Najibi and Goerigk 2020). On these `method.dispersion`
/// resolves to `"d4"` without being asked and any other model is refused.
pub const D4_BY_NAME: [&str; 2] = [crate::mean_field::WB97X_D4, crate::mean_field::B97M_D4];

/// How the capability document and the refusals name the Hartree–Fock row.
pub const HARTREE_FOCK: &str = "Hartree-Fock (RHF or UHF with no method.functional)";

/// The properties a dispersion-corrected job may ask for.
pub const PROPERTIES: [&str; 8] = [
    "energy",
    "gradient",
    "optimize",
    "frequencies",
    "saddle",
    "irc",
    "neb",
    crate::anharmonic::PROPERTY,
];

/// The properties whose curvature the correction enters.
const SECOND_DERIVATIVES: [&str; 4] = ["frequencies", "saddle", "irc", crate::anharmonic::PROPERTY];

/// How the result says the correction enters the Hessian of the
/// finite-difference route.
pub const HESSIAN_DIFFERENCED: &str = "finite differences of the corrected gradient: the \
    dispersion gradient is added at every displaced geometry, so the Hessian is the corrected \
    surface's to the stencil's own error";

/// The environment convention, as the result states it.
pub const ENVIRONMENT_CONVENTION: &str = "added to the energy converged in the environment \
    (energy.scf) and its gradient to the environment gradient; the correction depends on the \
    nuclear positions alone and does not couple to the reaction field or the external \
    charges (the convention of Gaussian, ORCA and Q-Chem). The solvation block's energies are \
    SCF energies, and its free energy is unchanged: the correction is the same in both phases \
    at one geometry";

/// What the error budget of a corrected energy leaves unestimated.
pub const OMISSION: &str = "the dispersion correction's own error (its fit to reference \
    interaction energies): not estimated";

/// The vendored data's provenance record, read for the hashes it records.
const MANIFEST: &str = include_str!("../../../data/dispersion/manifest.json");

/// A dispersion model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Model {
    /// D3(BJ), two-body.
    D3Bj,
    /// D3(BJ) with the three-body term.
    D3BjAtm,
    /// D4 with its three-body term.
    D4,
}

impl Model {
    /// The canonical spelling.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::D3Bj => MODELS[0],
            Self::D3BjAtm => MODELS[1],
            Self::D4 => MODELS[2],
        }
    }

    /// The vendored files the model reads.
    const fn files(self) -> &'static [&'static str] {
        match self {
            Self::D3Bj | Self::D3BjAtm => &["d3-reference.txt", "d3bj-parameters.txt"],
            Self::D4 => &["d4-reference.txt", "eeq2019.txt", "d4bj-parameters.txt"],
        }
    }

    /// The level suffix: `+D3BJ`, `+D3BJ-ATM`, `+D4`.
    fn suffix(self) -> String {
        self.name().to_ascii_uppercase()
    }
}

/// A resolved request: the model and its damping row.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Request {
    /// The model.
    pub(crate) model: Model,
    /// The row, as the library gives it for the job's functional.
    pub(crate) parameters: Parameters,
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

/// The model and row a job names, or `None` without one.
///
/// # Errors
/// [`QError::InvalidInput`] for a model that is not one;
/// [`QError::Unsupported`] for Hartree–Fock, a composed functional and every
/// functional without a vendored row, in the library's words.
pub(crate) fn resolve(spec: &JobSpec) -> Result<Option<Request>> {
    let damping = damping(spec)?;
    // A functional whose name carries D4 — its definition is its semilocal
    // part with that correction — resolves to it without being asked.
    let carried = crate::mean_field::named(spec).filter(|named| named.implies_d4());
    let implied = carried.map(|_| Model::D4.name());
    let Some(given) = spec.method.dispersion.as_deref().or(implied) else {
        if spec.method.dispersion_parameters.is_some() {
            return Err(invalid(
                "method.dispersion_parameters",
                format!(
                    "damping parameters belong to a dispersion model and the job names none; \
                     set method.dispersion ({}), or drop them",
                    MODELS.join(", ")
                ),
            ));
        }
        return Ok(None);
    };
    let key = given.trim().to_ascii_lowercase();
    let model = match key.as_str() {
        "d3bj" | "d3(bj)" => Model::D3Bj,
        "d3bj-atm" | "d3(bj)-atm" => Model::D3BjAtm,
        "d4" => Model::D4,
        _ => {
            return Err(invalid(
                "method.dispersion",
                format!(
                    "unknown dispersion model {given:?}; expected {}",
                    MODELS.join(", ")
                ),
            ));
        }
    };
    let name = model.name();
    if let Some(carried) = carried
        && model != Model::D4
    {
        return Err(refuse(
            format!(
                "method.dispersion = {name:?} with the {} functional",
                carried.label()
            ),
            "the functional is defined with DFT-D4 on the damping row fitted for it, in place \
             of the nonlocal correlation of the functional it was made from; another model \
             beside its semilocal part is not a published method. Drop method.dispersion (d4 \
             is added by the name), or set it to \"d4\"",
        ));
    }
    if spec.method.xc.is_some() && !damping.is_complete() {
        return Err(refuse(
            format!("method.dispersion = {name:?} with a composed functional (method.xc)"),
            &format!(
                "a damping row is fitted to one named functional; name it in \
                 method.functional ({}), or give all of s6, s8, a1 and a2 in \
                 method.dispersion_parameters",
                FUNCTIONALS.join(", ")
            ),
        ));
    }
    // Hartree–Fock is a row of its own in both tables (`hf`), fitted with the
    // functionals; the library takes it by that name.
    // A functional of the mean-field module is looked up under its
    // canonical spelling, so every spelling the job layer accepts finds the
    // row (the library compares upper-cased ASCII names).
    let functional = match spec.method.functional.trim() {
        "" => "HF",
        named => crate::mean_field::Named::parse(named).map_or(named, |known| known.label()),
    };
    let parameters = if damping.is_empty() {
        // No override: the vendored row, through the calls every corrected
        // job has always made.
        match model {
            Model::D3Bj => Parameters::for_functional(functional)?,
            Model::D3BjAtm => Parameters::for_functional(functional)?.with_three_body()?,
            Model::D4 => d4::parameters_for_functional(functional)?,
        }
    } else {
        // A composed functional has no name a row could be read by; its
        // override is complete (checked above) and stands alone.
        let functional = spec.method.xc.is_none().then_some(functional);
        let resolved = match model {
            Model::D3Bj | Model::D3BjAtm => Parameters::resolve(functional, &damping)?,
            Model::D4 => d4::resolve_parameters(functional, &damping)?,
        };
        // The three-body term at the upstream scale unless the override
        // names its own.
        if model == Model::D3BjAtm && damping.s9.is_none() {
            resolved.with_three_body()?
        } else {
            resolved
        }
    };
    Ok(Some(Request { model, parameters }))
}

/// `method.dispersion_parameters` as the library's override; empty when the
/// job gives none.
///
/// # Errors
/// [`QError::InvalidInput`] naming a value that is not finite, and a
/// negative `s6`, `s8` or `s9` (a scale) or a negative `a1` or `a2`.
fn damping(spec: &JobSpec) -> Result<DampingOverride> {
    let Some(given) = spec.method.dispersion_parameters else {
        return Ok(DampingOverride::default());
    };
    for (name, value) in [
        ("s6", given.s6),
        ("s8", given.s8),
        ("a1", given.a1),
        ("a2", given.a2),
        ("s9", given.s9),
    ] {
        if let Some(value) = value
            && !(value.is_finite() && value >= 0.0)
        {
            return Err(invalid(
                &format!("method.dispersion_parameters.{name}"),
                format!("expected a finite value that is not negative; got {value}"),
            ));
        }
    }
    Ok(DampingOverride {
        s6: given.s6,
        s8: given.s8,
        a1: given.a1,
        a2: given.a2,
        s9: given.s9,
    })
}

/// The door every request that names a dispersion correction goes through
/// before it is routed.
///
/// # Errors
/// As [`resolve`], and [`QError::Unsupported`] naming the correction and the
/// part of the request it cannot be combined with.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    admit(spec).map(|_| ())
}

/// [`validate_request`], returning the request.
///
/// # Errors
/// As [`validate_request`].
pub(crate) fn admit(spec: &JobSpec) -> Result<Option<Request>> {
    let Some(request) = resolve(spec)? else {
        return Ok(None);
    };
    let name = format!("method.dispersion = {:?}", request.model.name());
    refuse_routes(spec, &name)?;
    refuse_properties(spec, &name)?;
    refuse_tasks(spec, &name)?;
    Ok(Some(request))
}

/// Every route of its own, which would carry the field without adding the
/// term.
fn refuse_routes(spec: &JobSpec, name: &str) -> Result<()> {
    const HINT: &str = "the dispersion correction is wired into the all-electron, \
        non-relativistic molecular Hartree-Fock and Kohn-Sham jobs only; that route does not \
        add it. Drop method.dispersion, or run the molecular job";
    if spec.cell.is_some() || crate::periodic::requested(spec) {
        return Err(refuse(
            format!("{name} on a periodic cell"),
            "the molecular corrections sum pairs and triples of one molecule; the lattice \
             sums a periodic correction needs are not implemented, and neither periodic \
             engine adds a dispersion term",
        ));
    }
    let method = spec.method.method.trim().to_ascii_uppercase();
    if !matches!(method.as_str(), "HF" | "RHF" | "UHF") {
        return Err(refuse(
            format!("{name} with method.method = {method:?}"),
            "the correction is added to a converged RHF, UHF, RKS or UKS energy (method.method \
             HF, RHF or UHF, with or without method.functional). The vendored rows are fitted \
             to Hartree-Fock and density functionals; a correlated or multireference energy \
             (MP2-D3 rows exist in the literature but are not these), ROHF and the special \
             routes do not carry it",
        ));
    }
    for (what, present) in [
        (
            "an effective core potential",
            spec.method.ecp.is_some() || crate::ecp::requested(spec),
        ),
        (
            "an X2C Hamiltonian or an explicit nuclear model",
            spec.method.nuclei.is_some() || crate::x2c::requested(spec),
        ),
        (
            "a retained interaction (engine.interaction)",
            crate::interaction::requested(spec),
        ),
        (
            "a second structure (product) outside a nudged elastic band",
            spec.product.is_some() && spec.task.prop != "neb",
        ),
        (
            "a quantum embedding (fragmentation)",
            spec.fragmentation.is_some(),
        ),
        ("an answer job (answer)", spec.answer.is_some()),
        (
            "a Cholesky factorization (engine.cholesky_threshold)",
            spec.engine.cholesky_threshold.is_some(),
        ),
    ] {
        if present {
            return Err(refuse(format!("{name} with {what}"), HINT));
        }
    }
    Ok(())
}

/// Anything but [`PROPERTIES`], and the frequency-job extras that report
/// energies or converge references of their own.
fn refuse_properties(spec: &JobSpec, name: &str) -> Result<()> {
    let prop = spec.task.prop.as_str();
    if !PROPERTIES.contains(&prop) {
        return Err(refuse(
            format!("{name} with task.prop = {prop:?}"),
            &format!(
                "task.prop = {} add the correction (its energy, gradient and Hessian). No \
                 response, polarizability, excited-state, dynamics or resource path adds the \
                 term",
                PROPERTIES
                    .iter()
                    .map(|p| format!("{p:?}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ));
    }
    for (field, present) in [
        (
            "engine.thermo.rotor_scans",
            crate::rotor_jobs::scans::request(spec).is_some(),
        ),
        (
            "engine.isotope_spectrum",
            crate::isotope_spectrum::requested(spec),
        ),
    ] {
        if present {
            return Err(refuse(
                format!("{name} with {field}"),
                "the fresh torsional scans and the isotopologue spectra converge references \
                 and report energies of their own, none of which carries the dispersion term; \
                 request the frequencies without them, or drop method.dispersion",
            ));
        }
    }
    Ok(())
}

/// The accuracy contract and the fragment, calibration, active-space,
/// excited-state and resource machinery, each of which converges or reports
/// energies of its own without the correction.
fn refuse_tasks(spec: &JobSpec, name: &str) -> Result<()> {
    let task = &spec.task;
    if task.target.is_some() || task.budget.is_some() || task.learned.is_some() {
        return Err(refuse(
            format!("{name} with the accuracy contract (task.target, task.budget or task.learned)"),
            "the contract's ladder and its calibration are for uncorrected energies, and its \
             rungs would run without the correction; pin method.functional and method.basis",
        ));
    }
    if spec.method.basis.contains('[') {
        return Err(refuse(
            format!("{name} with a basis-set ladder ({})", spec.method.basis),
            "the ladder extrapolates the SCF energies of its rungs; name one basis set",
        ));
    }
    let asked = [
        ("task.counterpoise", task.counterpoise.is_some()),
        ("task.split_calibration", task.split_calibration.is_some()),
        ("task.active_space", task.active_space.is_some()),
        ("task.excitations", task.excitations.is_some()),
        ("task.encoding", task.encoding.is_some()),
        ("task.precision", task.precision.is_some()),
        ("task.spectral", task.spectral.is_some()),
        ("task.sparsity", task.sparsity.is_some()),
        ("task.dynamics", task.dynamics.is_some()),
        ("task.force_cost", task.force_cost.is_some()),
        ("task.resp_ensemble", task.resp_ensemble.is_some()),
        ("task.fcidump", task.fcidump),
        ("task.operators", task.operators.is_some()),
    ];
    if let Some((field, _)) = asked.iter().find(|(_, set)| *set) {
        return Err(refuse(
            format!("{name} with {field}"),
            "that machinery converges or exports energies and Hamiltonians of its own, none \
             of which carries the dispersion term; request it without the correction",
        ));
    }
    Ok(())
}

/// Write the resolved model into the canonical document: its canonical
/// spelling. Nothing is written for a job with no correction.
pub(crate) fn canonicalize(request: Option<&Request>, canonical: &mut JobSpec) {
    if let Some(request) = request {
        canonical.method.dispersion = Some(request.model.name().to_owned());
        // An override that overrides nothing is the job without it.
        if canonical.method.dispersion_parameters
            == Some(qemicore_common::schema::job::DispersionParametersSpec::default())
        {
            canonical.method.dispersion_parameters = None;
        }
    }
}

/// The level label of a corrected job: the method part names the model.
pub(crate) fn level(request: Option<&Request>, level: String) -> String {
    let Some(request) = request else {
        return level;
    };
    let suffix = request.model.suffix();
    // A functional whose name carries the model already says it.
    let carried = |method: &str| D4_BY_NAME.contains(&method) && request.model == Model::D4;
    match level.rsplit_once('/') {
        Some((method, _)) if carried(method) => level,
        Some((method, basis)) => format!("{method}+{suffix}/{basis}"),
        None if carried(&level) => level,
        None => format!("{level}+{suffix}"),
    }
}

/// The correction for `mol`, through the library entry point the model
/// names: `d3::run` with the vendored cutoffs, or `d4::run` with the
/// molecule's total charge.
///
/// # Errors
/// Whatever the library refuses: an element outside its tables, more atoms
/// than its ceiling, coincident atoms, the memory budget, cancellation.
pub(crate) fn compute(
    ctx: &Ctx,
    request: &Request,
    mol: &Molecule,
    derivatives: Derivatives,
) -> Result<Dispersion> {
    match request.model {
        Model::D3Bj | Model::D3BjAtm => d3::run(
            ctx,
            &mol.atoms,
            &request.parameters,
            d3::Cutoffs::default(),
            derivatives,
        ),
        Model::D4 => d4::run(
            ctx,
            &mol.atoms,
            mol.charge,
            &request.parameters,
            d4::default_cutoffs(),
            derivatives,
        ),
    }
}

/// Bytes the correction reserves for `atoms` atoms, as the library counts
/// them; refused above its ceiling.
///
/// # Errors
/// As `d3::workspace_bytes` and `d4::workspace_bytes`.
pub(crate) fn workspace_bytes(request: &Request, atoms: usize, gradient: bool) -> Result<u64> {
    let derivatives = if gradient {
        Derivatives::Gradient
    } else {
        Derivatives::Energy
    };
    match request.model {
        Model::D3Bj | Model::D3BjAtm => d3::workspace_bytes(atoms, derivatives),
        Model::D4 => d4::workspace_bytes(atoms, derivatives),
    }
}

/// The correction's Hessian for `mol`: central differences of its analytic
/// gradient at [`qemicore_dft::dispersion::hessian::STEP`], with the cutoffs
/// and charge [`compute`] uses.
///
/// # Errors
/// As [`compute`].
pub(crate) fn hessian(
    ctx: &Ctx,
    request: &Request,
    mol: &Molecule,
) -> Result<qemicore_dft::dispersion::hessian::Hessian> {
    let step = qemicore_dft::dispersion::hessian::STEP;
    match request.model {
        Model::D3Bj | Model::D3BjAtm => d3::hessian(
            ctx,
            &mol.atoms,
            &request.parameters,
            d3::Cutoffs::default(),
            step,
        ),
        Model::D4 => d4::hessian(
            ctx,
            &mol.atoms,
            mol.charge,
            &request.parameters,
            d4::default_cutoffs(),
            step,
        ),
    }
}

/// How the analytic-Hessian route reports the dispersion Hessian it added.
pub(crate) fn hessian_added_note() -> String {
    format!(
        "added to the analytic electronic Hessian: central differences of the analytic \
         dispersion gradient, step {:e} Bohr (stencil error at most 4e-11 Hartree/Bohr^2 on the validation molecules); the \
         dispersion gradient is added to the reported gradient",
        qemicore_dft::dispersion::hessian::STEP
    )
}

/// Whether the job's curvature carries the correction.
pub(crate) fn second_derivatives(spec: &JobSpec) -> bool {
    SECOND_DERIVATIVES.contains(&spec.task.prop.as_str())
}

/// The hashes the manifest records for the files the model reads.
fn data_files(model: Model) -> Result<Vec<DispersionDataFile>> {
    let manifest: serde_json::Value =
        serde_json::from_str(MANIFEST).map_err(|error| QError::Internal {
            location: "dispersion::data_files".into(),
            message: format!("the embedded dispersion manifest does not parse: {error}"),
        })?;
    let files = manifest["files"].as_array().cloned().unwrap_or_default();
    model
        .files()
        .iter()
        .map(|&file| {
            files
                .iter()
                .find(|entry| entry["file"] == file)
                .and_then(|entry| entry["blake3"].as_str())
                .map(|hash| DispersionDataFile {
                    file: file.to_owned(),
                    blake3: hash.to_owned(),
                })
                .ok_or_else(|| QError::Internal {
                    location: "dispersion::data_files".into(),
                    message: format!("the dispersion manifest records no hash for {file}"),
                })
        })
        .collect()
}

/// The result block.
///
/// # Errors
/// [`QError::Internal`] if the embedded manifest is damaged.
pub(crate) fn info(
    spec: &JobSpec,
    request: &Request,
    found: &Dispersion,
    mol: &Molecule,
    gradient_added: bool,
) -> Result<DispersionInfo> {
    let p = &request.parameters;
    Ok(DispersionInfo {
        model: request.model.name().to_owned(),
        parameters_label: p.label.clone(),
        parameters: DispersionParameters {
            s6: p.s6,
            s8: p.s8,
            a1: p.a1,
            a2: p.a2,
            s9: p.s9,
            alp: p.alp,
        },
        energy: found.energy,
        two_body: found.two_body,
        three_body: found.three_body,
        coordination_numbers: found.coordination_numbers.clone(),
        charges: found.charges.clone(),
        total_charge: (request.model == Model::D4).then_some(mol.charge),
        data: data_files(request.model)?,
        gradient_added,
        hessian: second_derivatives(spec).then(|| {
            if crate::frequency_response::requested(spec) {
                hessian_added_note()
            } else {
                HESSIAN_DIFFERENCED.to_owned()
            }
        }),
        environment: crate::environment::requested(spec).then(|| ENVIRONMENT_CONVENTION.to_owned()),
    })
}

/// What the capabilities document says of the correction.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "method.dispersion = d3bj, d3bj-atm or d4 on an RHF, UHF, RKS or UKS job (method.method HF, RHF or UHF, with method.functional or without one for Hartree-Fock)",
        "library": "qemicore_dft::dispersion::{d3, d4, hessian}",
        "models": MODELS,
        "three_body": {
            "d3bj": "off (s9 = 0), as the Becke-Johnson rows were fitted",
            "d3bj-atm": "on, at the upstream default s9",
            "d4": "on (s9 = 1), as the D4 rows were fitted"
        },
        "functionals": FUNCTIONALS,
        "r2scan_functionals": R2SCAN_FUNCTIONALS,
        "d4_by_name": {
            "functionals": D4_BY_NAME,
            "rule": "the D4 refits of the VV10 functionals (Najibi and Goerigk 2020): the name carries the model, so method.dispersion resolves to d4 on the functional's own row (wb97x, b97m) and is written back; d3bj and d3bj-atm are refused; the level label is the functional's name with no +D4 suffix. wB97X-V and B97M-V carry VV10 and take no correction, in the library's words"
        },
        "hartree_fock": HARTREE_FOCK,
        "parameters_override": "method.dispersion_parameters = {s6, s8, a1, a2, s9}, each optional: all of s6, s8, a1 and a2 stand alone (dispersion.parameters_label = custom), so a functional without a vendored row or a composed method.xc can be corrected; fewer are laid over the functional's row (label <row>+override). Reaches the energy, the gradient and the Hessian; refused without method.dispersion",
        "rows": "simple-dftd3 v1.6.0 and dftd4 v4.3.0 assets/parameters.toml: pbe, pbe0, b3lyp (also B3LYP-G), blyp, scan, hf; no local (SVWN) row exists upstream",
        "properties": PROPERTIES,
        "charge": "D4's EEQ charges sum to mol.charge; D3 has no charge dependence",
        "energy": "energy.total = energy.scf + dispersion.energy (Dispersion::add_to_energy); energy.scf is the SCF energy alone",
        "gradient": "the analytic dispersion gradient added to the SCF gradient (Dispersion::add_to_gradient) at every geometry, every optimisation, saddle, IRC and band cycle included; a numerical gradient (task.step) differences corrected energies",
        "hessian": {
            "finite_difference": HESSIAN_DIFFERENCED,
            "analytic": hessian_added_note(),
            "step_bohr": qemicore_dft::dispersion::hessian::STEP,
            "properties": SECOND_DERIVATIVES
        },
        "environment": ENVIRONMENT_CONVENTION,
        "level": "the method part of plan.level names the model: +D3BJ, +D3BJ-ATM, +D4",
        "result": "dispersion: model, parameters_label, parameters, energy, two_body, three_body, coordination_numbers, charges and total_charge (D4), data (file and BLAKE3 hash from data/dispersion/manifest.json), gradient_added, hessian (second-derivative jobs), environment (jobs in an environment)",
        "max_atoms": {"d3": d3::MAX_ATOMS, "d4": d4::MAX_ATOMS},
        "plan": "the correction's workspace is admitted beside the SCF; its cost is a few O(N^2) and O(N^3) sums over atoms, not priced; the analytic route's dispersion Hessian adds 6N such gradients",
        "error_budget": OMISSION,
        "refused": [
            "wB97M-V (VV10 already carries nonlocal correlation) and every functional without a vendored row, the local SVWN among them (no D3(BJ) or D4 row was published for it)",
            "a composed method.xc",
            "task.prop other than energy, gradient, optimize, frequencies, saddle, irc, neb and anharmonic: no response, polarizability, excited-state, dynamics or resource path adds the term",
            "engine.thermo.rotor_scans and engine.isotope_spectrum (they converge references and report energies of their own)",
            "a periodic cell",
            "the accuracy contract (task.target, task.budget, task.learned) and basis-set ladders",
            "correlated and multireference methods (MP2-D3 rows are not the density-functional ones vendored), ROHF", "ECP, X2C, engine.interaction, fragmentation, answer, engine.cholesky_threshold",
            "task.counterpoise, split_calibration, active_space, excitations, encoding, precision, spectral, sparsity, dynamics, force_cost, resp_ensemble, fcidump, operators"
        ],
        "external_runtime_required": false
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(method: &str) -> JobSpec {
        let json = format!(r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},"method":{method}}}"#);
        JobSpec::from_json(&json).expect("job document")
    }

    #[test]
    fn a_job_without_a_correction_passes_untouched() {
        let plain = job(r#"{"functional":"PBE"}"#);
        assert_eq!(admit(&plain).expect("door"), None);
        let mut canonical = plain.clone();
        canonicalize(None, &mut canonical);
        assert_eq!(canonical, plain);
        assert_eq!(level(None, "PBE/STO-3G".into()), "PBE/STO-3G");
    }

    #[test]
    fn the_model_resolves_to_the_library_row_and_is_written_back() {
        let spec = job(r#"{"functional":"pbe0","dispersion":" D3BJ-ATM "}"#);
        let request = admit(&spec).expect("door").expect("a request");
        assert_eq!(request.model, Model::D3BjAtm);
        let row = Parameters::for_functional("PBE0")
            .and_then(Parameters::with_three_body)
            .expect("row");
        assert_eq!(request.parameters, row);
        let mut canonical = spec.clone();
        canonicalize(Some(&request), &mut canonical);
        assert_eq!(canonical.method.dispersion.as_deref(), Some("d3bj-atm"));
        assert_eq!(
            level(Some(&request), "PBE0/6-31G".into()),
            "PBE0+D3BJ-ATM/6-31G"
        );
        let d4 = admit(&job(r#"{"functional":"B3LYP","dispersion":"d4"}"#))
            .expect("door")
            .expect("request");
        assert_eq!(
            d4.parameters,
            d4::parameters_for_functional("B3LYP").expect("row")
        );
    }

    #[test]
    fn requests_the_correction_cannot_serve_are_refused_by_name() {
        for (method, code, phrase) in [
            (
                r#"{"functional":"PBE","dispersion":"d2"}"#,
                "INVALID_INPUT",
                "d2",
            ),
            (
                r#"{"functional":"SVWN","dispersion":"d3bj"}"#,
                "UNSUPPORTED",
                "SVWN",
            ),
            (
                r#"{"functional":"LDA","dispersion":"d4"}"#,
                "UNSUPPORTED",
                "LDA",
            ),
            (
                r#"{"functional":"wB97M-V","dispersion":"d3bj"}"#,
                "UNSUPPORTED",
                "wB97M-V",
            ),
            (
                r#"{"functional":"wB97M-V","dispersion":"d4"}"#,
                "UNSUPPORTED",
                "wB97M-V",
            ),
            (
                r#"{"method":"MP2","functional":"PBE","dispersion":"d3bj"}"#,
                "UNSUPPORTED",
                "MP2",
            ),
        ] {
            let error = validate_request(&job(method)).expect_err(method);
            assert_eq!(error.code(), code, "{method}: {error}");
            assert!(error.to_string().contains(phrase), "{method}: {error}");
        }
        let mut dynamics = job(r#"{"functional":"PBE","dispersion":"d3bj"}"#);
        dynamics.task.prop = "polarizability".into();
        let error = validate_request(&dynamics).expect_err("response");
        assert!(error.to_string().contains("polarizability"), "{error}");
        let mut contract = job(r#"{"functional":"PBE","dispersion":"d4"}"#);
        contract.task.target = Some("chemical".into());
        let error = validate_request(&contract).expect_err("contract");
        assert!(error.to_string().contains("accuracy contract"), "{error}");
    }

    #[test]
    fn hartree_fock_blyp_second_derivatives_and_environments_are_admitted() {
        // Hartree-Fock takes the `hf` row of each table.
        let hf = admit(&job(r#"{"method":"UHF","dispersion":"d3bj"}"#))
            .expect("door")
            .expect("request");
        assert_eq!(
            hf.parameters,
            Parameters::for_functional("HF").expect("row")
        );
        assert_eq!(hf.parameters.label, "hf");
        let hf = admit(&job(r#"{"dispersion":"d4"}"#))
            .expect("door")
            .expect("request");
        assert_eq!(hf.parameters.label, "hf-d4");
        let blyp = admit(&job(r#"{"functional":"BLYP","dispersion":"d3bj-atm"}"#))
            .expect("door")
            .expect("request");
        assert_eq!(blyp.parameters.label, "blyp");
        assert!(blyp.parameters.s9 > 0.0);
        for prop in PROPERTIES {
            let mut spec = job(r#"{"functional":"B3LYP","dispersion":"d3bj"}"#);
            spec.task.prop = prop.into();
            admit(&spec).expect(prop);
            assert_eq!(
                second_derivatives(&spec),
                SECOND_DERIVATIVES.contains(&prop)
            );
        }
        for method in [
            r#"{"functional":"PBE","dispersion":"d3bj","solvent":"cpcm","dielectric":80}"#,
            r#"{"dispersion":"d4","solvent":"cosmo","dielectric":35.7}"#,
        ] {
            admit(&job(method)).expect(method);
        }
        let mut rotor = job(r#"{"functional":"PBE","dispersion":"d3bj"}"#);
        rotor.task.prop = "frequencies".into();
        rotor.engine.isotope_spectrum = Some(
            serde_json::from_str(r#"{"max_isotopologues":4,"max_mode_work":1000}"#)
                .expect("isotope request"),
        );
        let error = validate_request(&rotor).expect_err("isotopes");
        assert!(
            error.to_string().contains("engine.isotope_spectrum"),
            "{error}"
        );
    }

    #[test]
    fn the_data_hashes_are_the_manifest_records() {
        let d3 = data_files(Model::D3Bj).expect("d3 files");
        assert_eq!(d3.len(), 2);
        assert_eq!(d3[0].file, "d3-reference.txt");
        assert_eq!(d3[0].blake3.len(), 64);
        let d4 = data_files(Model::D4).expect("d4 files");
        assert_eq!(
            d4.iter().map(|f| f.file.as_str()).collect::<Vec<_>>(),
            ["d4-reference.txt", "eeq2019.txt", "d4bj-parameters.txt"]
        );
        // The manifest's hash is the file's: hashed here from the bytes the
        // library embeds, independently of the record.
        let embedded = include_bytes!("../../../data/dispersion/d3bj-parameters.txt");
        assert_eq!(
            blake3::hash(embedded).to_hex().as_str(),
            d3[1].blake3.as_str()
        );
    }
}
