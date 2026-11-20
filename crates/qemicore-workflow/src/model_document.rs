//! Self-contained, explicitly unvalidated native model jobs.
//!
//! Separate schema/identity from physical `JobSpec` jobs. All basis and ECP
//! documents are embedded, hash verified and bound together before execution.
//! No embedded paths, URLs or foreign imports are supported. The separate
//! [`execute_json_cached`] entry point opts into a local model-only store.

use qemicore_basis::{
    BasisSet,
    ecp_format::{self, EcpFile},
    loader,
};
use qemicore_common::{QError, Result, ctx::Ctx, hash::content_hash};
use qemicore_ints::relativistic::semilocal;
use qemicore_mol::{Atom, Molecule, Point};
use serde::{Deserialize, Serialize, Serializer, ser::SerializeSeq};
use serde_json::{Value, json};

/// The accepted JSON request schema. Coordinates are always Bohr.
pub const REQUEST_SCHEMA: &str = "qemicore.model-job/0.1";
/// The JSON result schema, deliberately separate from physical job results.
pub const RESULT_SCHEMA: &str = "qemicore.model-result/0.1";
/// Maximum UTF-8 JSON request size, checked before deserialization.
pub const MAX_REQUEST_BYTES: usize = 256 << 10;
const DOCUMENT_WORKSPACE_BYTES: u64 = 64 << 20;

mod extended;
mod projector;
use projector::Projector;
mod spin;
use spin::Reference;

#[cfg(test)]
mod analytic_tests;

#[cfg(test)]
mod extended_tests;
#[cfg(test)]
mod spin_tests;
#[cfg(test)]
mod wide_tests;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: String,
    model_status: ModelStatus,
    atoms: Vec<InputAtom>,
    charge: i32,
    multiplicity: u32,
    basis_qbas: String,
    ecps: Vec<Assignment>,
    #[serde(default)]
    projector: Projector,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "extended::deserialize"
    )]
    envelope: Option<extended::Envelope>,
    #[serde(default)]
    reference: Reference,
    #[serde(default)]
    quadrature: Quadrature,
    task: Task,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
enum ModelStatus {
    #[serde(rename = "unvalidated-model")]
    Unvalidated,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct InputAtom {
    z: u32,
    position: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Assignment {
    atom: usize,
    qecp: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Quadrature {
    tolerance: f64,
    derivative_tolerance: f64,
    max_rounds: usize,
}

impl Default for Quadrature {
    fn default() -> Self {
        let s = semilocal::DirectionalSettings::default();
        Self {
            tolerance: s.value.tolerance,
            derivative_tolerance: s.derivative_tolerance,
            max_rounds: s.value.max_rounds,
        }
    }
}

impl Quadrature {
    fn native(self) -> semilocal::DirectionalSettings {
        semilocal::DirectionalSettings {
            value: semilocal::Settings {
                tolerance: self.tolerance,
                max_rounds: self.max_rounds,
            },
            derivative_tolerance: self.derivative_tolerance,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Held {
    Bond { atoms: [usize; 2], target: f64 },
    Angle { atoms: [usize; 3], target: f64 },
    Dihedral { atoms: [usize; 4], target: f64 },
}

impl Held {
    fn native(&self) -> qemicore_opt::Constraint {
        match *self {
            Self::Bond { atoms, target } => qemicore_opt::Constraint::Bond { atoms, target },
            Self::Angle { atoms, target } => qemicore_opt::Constraint::Angle { atoms, target },
            Self::Dihedral { atoms, target } => {
                qemicore_opt::Constraint::Dihedral { atoms, target }
            }
        }
    }
}

fn default_cycles() -> usize {
    qemicore_opt::Settings::default().max_cycles
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Task {
    Gradient {},
    Optimize {
        #[serde(default = "default_cycles")]
        max_cycles: usize,
        #[serde(default)]
        constraints: Vec<Held>,
    },
}

struct Prepared {
    molecule: Molecule,
    basis: BasisSet,
    models: Vec<(usize, EcpFile)>,
    request: Request,
    identity: Value,
    id: String,
}

fn invalid(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "model.document".into(),
        message: message.into(),
    }
}

fn bounded_basis(
    basis_file: &qemicore_basis::format::BasisFile,
    molecule: &Molecule,
) -> Result<BasisSet> {
    // Bound the instantiated layout BEFORE normalizing or allocating shells.
    let (mut shells, mut aos) = (0, 0);
    for atom in &molecule.atoms {
        let block = basis_file
            .element(atom.z)
            .ok_or_else(|| invalid("basis lacks a requested physical element"))?;
        for s in &block.shells {
            if s.l > 2 || s.exponents.is_empty() || s.exponents.len() > 12 {
                return Err(invalid(
                    "model jobs require s/p/d shells with at most 12 primitives",
                ));
            }
            shells += 1;
            aos += match basis_file.harmonic {
                qemicore_basis::format::Harmonic::Cartesian => (s.l + 1) * (s.l + 2) / 2,
                qemicore_basis::format::Harmonic::Spherical => 2 * s.l + 1,
            };
            if shells > 32 || aos > 32 {
                return Err(invalid("model jobs allow at most 32 shells/AOs"));
            }
        }
    }
    let basis = basis_file.instantiate(molecule)?;
    qemicore_ints::autodiff::validate(molecule, &basis)?;
    Ok(basis)
}

fn canonical_molecule(request: &mut Request) -> Result<Molecule> {
    for atom in &mut request.atoms {
        for coordinate in &mut atom.position {
            if *coordinate == 0.0 {
                *coordinate = 0.0;
            }
        }
    }
    let atoms = request
        .atoms
        .iter()
        .map(|a| {
            let symbol = qemicore_mol::element::symbol(a.z)?;
            Atom::new(
                symbol,
                Point::bohr(a.position[0], a.position[1], a.position[2]),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    Molecule::new(atoms, request.charge, request.multiplicity)
}

fn scf_identity() -> Value {
    let defaults = qemicore_scf::rhf::ModelSettings::default();
    // Fixed overrides must track grad::autodiff::model_reference. Bump the
    // algorithm identity when changing unexposed numerical implementation.
    json!({ "convergence": 1e-11, "max_iterations": 200,
        "linear_dependency_threshold": defaults.linear_dependency_threshold,
        "diis_space": defaults.diis_space, "guess": "core", "fock": "dense",
        "electric_field": [0.0, 0.0, 0.0], "stability": "none" })
}

fn resolve(text: &str) -> Result<Prepared> {
    if text.len() > MAX_REQUEST_BYTES {
        return Err(invalid("model JSON exceeds 256 KiB"));
    }
    let mut request: Request = serde_json::from_str(text).map_err(|e| invalid(e.to_string()))?;
    if request.schema != REQUEST_SCHEMA {
        return Err(invalid("unsupported model job schema"));
    }
    let algorithm = request.reference.algorithm(request.projector)?;
    if matches!(request.projector, Projector::AnalyticAngularExtended) {
        let envelope = request.envelope.unwrap_or_default();
        envelope.validate()?;
        request.envelope = Some(envelope);
    } else if request.envelope.is_some() {
        return Err(invalid(
            "envelope requires projector=analytic_angular_extended",
        ));
    }
    if request.atoms.is_empty() || request.atoms.len() > 32 || request.ecps.len() > 32 {
        return Err(invalid(
            "require 1..=32 atoms and at most 32 ECP assignments",
        ));
    }
    let q = request.quadrature;
    if !(1e-13..=1e-6).contains(&q.tolerance)
        || !(1e-13..=1e-6).contains(&q.derivative_tolerance)
        || !(1..=2).contains(&q.max_rounds)
    {
        return Err(invalid(
            "quadrature controls exceed the native bounded ranges",
        ));
    }
    // Execute the same canonical zero whose bits enter the identity.
    let molecule = canonical_molecule(&mut request)?;
    let basis_file = loader::load_str("embedded basis_qbas", &request.basis_qbas)?;
    let basis = bounded_basis(&basis_file, &molecule)?;
    request.ecps.sort_by_key(|s| s.atom);
    let mut models = Vec::new();
    for assignment in &request.ecps {
        if assignment.atom >= molecule.len()
            || models
                .last()
                .is_some_and(|(atom, _)| *atom == assignment.atom)
        {
            return Err(invalid("ECP assignments require unique valid atom indices"));
        }
        let file = ecp_format::load_str("embedded qecp", &assignment.qecp)?;
        file.verify_basis("embedded basis binding", &basis_file)?;
        if file.model().local().atomic_number() != molecule.atoms[assignment.atom].z {
            return Err(invalid(
                "ECP physical atomic number does not match its assigned atom",
            ));
        }
        models.push((assignment.atom, file));
    }
    let optimization = match &request.task {
        Task::Gradient {} => Value::Null,
        Task::Optimize {
            max_cycles,
            constraints,
        } => {
            if !(1..=256).contains(max_cycles) || constraints.len() > 3 * molecule.len() {
                return Err(invalid(
                    "optimization allows 1..=256 cycles and at most 3N constraints",
                ));
            }
            qemicore_opt::Constraints::new(
                constraints.iter().map(Held::native).collect(),
                &molecule,
            )?;
            let s = qemicore_opt::Settings {
                max_cycles: *max_cycles,
                ..qemicore_opt::Settings::default()
            };
            json!({ "max_cycles": s.max_cycles, "max_force": s.max_force, "rms_force": s.rms_force,
                "max_displacement": s.max_displacement, "rms_displacement": s.rms_displacement,
                "trust_radius": s.trust_radius, "max_trust": s.max_trust, "constraints": constraints })
        }
    };
    let stamps = models
        .iter()
        .map(|(atom, file)| Ok(json!({"atom": atom, "hash": file.stamp()?})))
        .collect::<Result<Vec<_>>>()?;
    let mut identity = json!({ "schema": REQUEST_SCHEMA, "model_status": request.model_status,
        "algorithm": algorithm, "engine": "native-md", "precision": "f64",
        "version": env!("CARGO_PKG_VERSION"), "molecule": molecule,
        "basis_hash": basis_file.stamp()?, "ecps": stamps, "quadrature": q,
        "task": request.task, "optimization": optimization, "scf": request.reference.scf_identity() });
    if let Some(envelope) = request.envelope {
        identity["envelope"] = json!(envelope);
    }
    let id = content_hash(&identity, REQUEST_SCHEMA)?.to_hex();
    Ok(Prepared {
        molecule,
        basis,
        models,
        request,
        identity,
        id,
    })
}

// Stream large refinement reports directly through serde. Building an
// intermediate JSON object for every one of 147456 possible terms would
// multiply memory usage and defeat the bounded native report layout.
struct Report(semilocal::Refinement);
impl Serialize for Report {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Fields<'a> {
            atom: usize,
            radial_order: usize,
            radial_comparison_order: usize,
            polar_order: usize,
            polar_comparison_order: usize,
            angular_change: f64,
            radial_change: f64,
            angular_change_sum: f64,
            radial_change_sum: f64,
            terms: Terms<'a>,
        }
        struct Terms<'a>(&'a [semilocal::TermRefinement]);
        impl Serialize for Terms<'_> {
            fn serialize<S: Serializer>(
                &self,
                serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                #[derive(Serialize)]
                struct Evidence {
                    l: u32,
                    term_index: usize,
                    angular_change: f64,
                    radial_change: f64,
                }
                let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
                for t in self.0 {
                    seq.serialize_element(&Evidence {
                        l: t.l,
                        term_index: t.term_index,
                        angular_change: t.angular_change,
                        radial_change: t.radial_change,
                    })?;
                }
                seq.end()
            }
        }
        let r = &self.0;
        Fields {
            atom: r.atom,
            radial_order: r.radial_order,
            radial_comparison_order: r.radial_comparison_order,
            polar_order: r.polar_order,
            polar_comparison_order: r.polar_comparison_order,
            angular_change: r.angular_change,
            radial_change: r.radial_change,
            angular_change_sum: r.angular_change_sum,
            radial_change_sum: r.radial_change_sum,
            terms: Terms(&r.terms),
        }
        .serialize(serializer)
    }
}

#[derive(Serialize)]
#[serde(untagged)]
enum SelectedReport {
    Reference(Report),
    Analytic(projector::RadialReport),
}

#[derive(Serialize)]
struct Output {
    #[serde(skip_serializing_if = "Option::is_none")]
    envelope: Option<extended::Envelope>,
    molecule: Molecule,
    energy_hartree: f64,
    gradient_hartree_per_bohr: Vec<[f64; 3]>,
    forces_hartree_per_bohr: Vec<[f64; 3]>,
    effective_charges: Vec<u32>,
    removed_core_electrons: u32,
    valence_occupation: [usize; 2],
    scf_budget: qemicore_common::schema::error_term::Budget,
    value_refinement: Vec<SelectedReport>,
    derivative_refinement: Vec<[Vec<SelectedReport>; 3]>,
    energy_consistency_change_hartree: Vec<[f64; 3]>,
    optimization: Option<Value>,
}

impl Output {
    fn new(
        molecule: Molecule,
        state: qemicore_scf::grad::autodiff::ModelGradient,
        optimization: Option<Value>,
    ) -> Self {
        let forces = state.forces();
        let h = state.reference.model.hamiltonian;
        Self {
            envelope: None,
            molecule,
            energy_hartree: state.reference.scf.energy_total,
            gradient_hartree_per_bohr: state.gradient,
            forces_hartree_per_bohr: forces,
            effective_charges: h.effective_charges,
            removed_core_electrons: h.removed_core_electrons,
            valence_occupation: [h.occupation.alpha, h.occupation.beta],
            scf_budget: state.reference.scf.budget,
            value_refinement: state
                .reference
                .model
                .refinement
                .into_iter()
                .map(|r| SelectedReport::Reference(Report(r)))
                .collect(),
            derivative_refinement: state
                .refinement
                .into_iter()
                .map(|a| {
                    a.map(|v| {
                        v.into_iter()
                            .map(|r| SelectedReport::Reference(Report(r)))
                            .collect()
                    })
                })
                .collect(),
            energy_consistency_change_hartree: state.energy_consistency_change,
            optimization,
        }
    }
}

/// Serialized model result and the stable process exit code it represents.
#[derive(Debug)]
pub struct Execution {
    /// JSON carrying identity, explicit model-only status, diagnostics and failure.
    pub document: String,
    /// Zero on a completed model task; otherwise the native error exit code.
    pub exit_code: i32,
}

/// Execute/reuse a model job in a separate local model store.
///
/// Only successful results are recorded; numerical failures and cycle-limited
/// optimizations are never reused. A hit verifies the payload digest, full
/// resolved identity and model-only status, then marks `run.cached=true` while
/// retaining the original run provenance. Optional `of_record` is an index hint,
/// not a path read by this function. The caller still writes the result document.
/// Payloads above 48 MiB run normally but are not cached. Cache operations use
/// a 100 MiB reservation, sequential with numerical work; 128 MiB admits both.
///
/// # Errors
/// Pre-identity errors propagate. After resolution, store corruption, I/O,
/// cancellation and admission failures produce hash-correlated failure documents.
/// This never registers physical ECP coverage or accesses a physical job store.
pub fn execute_json_cached(
    ctx: &Ctx,
    text: &str,
    store: &mut crate::model_store::ModelStore,
    of_record: Option<&std::path::Path>,
) -> Result<Execution> {
    ctx.check_cancelled()?;
    let p = {
        let _memory = qemicore_tensor::workspace::Reservation::new(ctx, DOCUMENT_WORKSPACE_BYTES)?;
        resolve(text)?
    };
    let started = std::time::Instant::now();
    let outcome: Result<Execution> = (|| {
        if let Some(mut document) = store.lookup(ctx, &p.id)? {
            mark_cached(ctx, &p, &mut document)?;
            return Ok(Execution {
                document,
                exit_code: 0,
            });
        }
        let execution = execute_json(ctx, text)?;
        if execution.exit_code == 0 {
            store.record(ctx, &p.id, &execution.document, of_record)?;
        }
        Ok(execution)
    })();
    match outcome {
        Ok(execution) => Ok(execution),
        Err(error) => Ok(Execution {
            exit_code: error.exit_code(),
            document: json!({ "schema": RESULT_SCHEMA, "model_status": "unvalidated-model",
                "content_hash": p.id, "identity": p.identity, "status": "fail",
                "run": crate::run_info(ctx, &p.id, started.elapsed().as_secs_f64()),
                "data": null, "error_code": error.code(), "error": error })
            .to_string(),
        }),
    }
}

fn mark_cached(ctx: &Ctx, p: &Prepared, document: &mut String) -> Result<()> {
    use serde_json::value::RawValue;
    #[derive(Deserialize)]
    struct Header<'a> {
        schema: &'a str,
        model_status: &'a str,
        content_hash: &'a str,
        status: &'a str,
        #[serde(borrow)]
        identity: &'a RawValue,
        #[serde(borrow)]
        run: &'a RawValue,
        #[serde(borrow)]
        data: Option<&'a RawValue>,
        error_code: Option<&'a str>,
        error: Option<serde::de::IgnoredAny>,
    }
    let _memory = qemicore_tensor::workspace::Reservation::new(
        ctx,
        crate::model_store::CACHE_WORKSPACE_BYTES,
    )?;
    ctx.check_cancelled()?;
    let header: Header<'_> = serde_json::from_str(document)
        .map_err(|e| invalid(format!("invalid cached model envelope: {e}")))?;
    if header.schema != RESULT_SCHEMA
        || header.model_status != "unvalidated-model"
        || header.content_hash != p.id
        || header.status != "ok"
        || header.data.is_none()
        || header.error_code.is_some()
        || header.error.is_some()
        || header.identity.get().len() > MAX_REQUEST_BYTES
        || header.run.get().len() > 4096
    {
        return Err(invalid(
            "cached result is not a successful matching model document",
        ));
    }
    let identity: Value =
        serde_json::from_str(header.identity.get()).map_err(|e| invalid(e.to_string()))?;
    if identity != p.identity || content_hash(&identity, REQUEST_SCHEMA)?.to_hex() != p.id {
        return Err(invalid("cached model identity mismatch"));
    }
    if let Some(envelope) = p.request.envelope {
        extended::validate_cached(
            header
                .data
                .ok_or_else(|| invalid("missing cached model data"))?
                .get(),
            envelope,
        )?;
    }
    let mut run: qemicore_common::schema::result::RunInfo =
        serde_json::from_str(header.run.get()).map_err(|e| invalid(e.to_string()))?;
    if run.id != p.id || run.version != env!("CARGO_PKG_VERSION") || run.engine != "native-md" {
        return Err(invalid("cached model run provenance mismatch"));
    }
    run.cached = true;
    let replacement = serde_json::to_string(&run).map_err(|e| invalid(e.to_string()))?;
    // RawValue borrows this exact input slice. Replace only run metadata, not
    // scientific numbers or large diagnostic arrays. No expanded JSON tree.
    let start = (header.run.get().as_ptr() as usize)
        .checked_sub(document.as_ptr() as usize)
        .ok_or_else(|| invalid("invalid cached run slice"))?;
    let end = start + header.run.get().len();
    let extra = replacement.len().saturating_sub(end - start);
    document
        .try_reserve_exact(extra)
        .map_err(|_| QError::MemoryExceeded {
            requested_bytes: u64::try_from(document.len() + extra).unwrap_or(u64::MAX),
            available_bytes: 0,
        })?;
    document.replace_range(start..end, &replacement);
    ctx.check_cancelled()
}

/// Execute an embedded native model JSON request without external resources.
///
/// Required fields: `schema`, `model_status="unvalidated-model"`, `atoms`
/// (`z`, `position` in Bohr), `charge`, `multiplicity`, `basis_qbas`, `ecps`
/// (`atom`, `qecp`) and `task` (`kind="gradient"` or `"optimize"`). Optional
/// `quadrature` inherits native defaults.
/// `projector="analytic_angular"` opts into radial-only native projection.
/// `projector="analytic_angular_wide"` explicitly selects the wider native radial
/// domain with its own algorithm/cache identity and the same report shape.
/// `projector="analytic_angular_extended"` selects explicit `envelope` coverage
/// (default exponent ratio 1048576, scaled displacement 512). Canonical integer
/// controls are recorded in identity and result data; older routes refuse them.
/// Absent or `"reference_quadrature"` preserves the legacy numerical identity.
/// Optional `reference` selects `"rhf"` (default), `"uhf"`, `"rohf_roothaan"`
/// or `"rohf_davidson"`. Non-RHF references require `"analytic_angular_wide"`
/// or `"analytic_angular_extended"`
/// and have distinct family/convention algorithm identities and native spin
/// SCF controls; omitting the selector preserves every legacy RHF identity.
/// Optimize accepts `max_cycles` and
/// bond/angle/dihedral `constraints`. Other optimizer controls are fixed native
/// defaults and recorded in the resolved identity. Unknown input fields fail.
///
/// Syntax, schema, integrity/binding and control failures before identity return
/// errors. After identity exists, scientific/resource/cancellation failures
/// produce a result document with the same full hash. A cycle-limited
/// optimization returns `OPT_NO_CONV` alongside its restartable final geometry.
/// Result readers should ignore unknown additive fields.
///
/// # Errors
/// Propagates pre-identity refusals or JSON serialization failure. Reserves
/// 64 MiB for bounded parsing/result serialization, additional to model work;
/// a 128 MiB context admits the tested model layouts. Wider radial workspaces
/// are additionally priced from actual nodes/AOs and can require more memory.
/// No cache/store access,
/// physical ECP validation or certified accuracy claim is made.
pub fn execute_json(ctx: &Ctx, text: &str) -> Result<Execution> {
    #[derive(Serialize)]
    struct Document<'a> {
        schema: &'static str,
        model_status: ModelStatus,
        content_hash: &'a str,
        status: &'static str,
        identity: &'a Value,
        run: qemicore_common::schema::result::RunInfo,
        warnings: [&'static str; 1],
        data: Option<Output>,
        error_code: Option<&'static str>,
        error: Option<QError>,
    }
    ctx.check_cancelled()?;
    let _memory = qemicore_tensor::workspace::Reservation::new(ctx, DOCUMENT_WORKSPACE_BYTES)?;
    let p = resolve(text)?;
    let started = std::time::Instant::now();
    let outcome = calculate(ctx, &p);
    let (data, error) = match outcome {
        Ok(value) => value,
        Err(e) => (None, Some(e)),
    };
    let exit_code = error.as_ref().map_or(0, QError::exit_code);
    let doc = Document {
        schema: RESULT_SCHEMA,
        model_status: ModelStatus::Unvalidated,
        content_hash: &p.id,
        status: if error.is_some() { "fail" } else { "ok" },
        identity: &p.identity,
        run: crate::run_info(ctx, &p.id, started.elapsed().as_secs_f64()),
        warnings: [
            "Unvalidated model: basis/ECP binding verifies identity, not physical suitability; mesh and residual diagnostics are not certified error bounds.",
        ],
        data,
        error_code: error.as_ref().map(QError::code),
        error,
    };
    let document = serde_json::to_string(&doc).map_err(|e| invalid(e.to_string()))?;
    Ok(Execution {
        document,
        exit_code,
    })
}

fn calculate(ctx: &Ctx, p: &Prepared) -> Result<(Option<Output>, Option<QError>)> {
    ctx.check_cancelled()?;
    let sites: Vec<_> = p
        .models
        .iter()
        .map(|(atom, file)| semilocal::Site {
            atom: *atom,
            potential: file.model(),
        })
        .collect();
    let surface = projector::Surface::new(ctx, &p.molecule, &p.basis, &sites, &p.request)?;
    match &p.request.task {
        Task::Gradient {} => Ok((
            Some(
                surface
                    .evaluate(ctx, &p.molecule)?
                    .output(p.molecule.clone(), None),
            ),
            None,
        )),
        Task::Optimize {
            max_cycles,
            constraints,
        } => {
            let settings = qemicore_opt::Settings {
                max_cycles: *max_cycles,
                ..qemicore_opt::Settings::default()
            };
            let got = surface.optimize(
                ctx,
                &p.molecule,
                settings,
                &constraints.iter().map(Held::native).collect::<Vec<_>>(),
            )?;
            let o = got.optimization;
            let error = (!o.converged).then(|| QError::OptNoConvergence {
                cycles: u32::try_from(o.cycles.len()).unwrap_or(u32::MAX),
                max_force: o.max_force,
                force_threshold: settings.max_force,
                max_displacement: o.cycles.last().map_or(0.0, |c| c.max_displacement),
                displacement_threshold: settings.max_displacement,
            });
            let cycles: Vec<_> = o.cycles.iter().map(|c| json!({ "energy_hartree": c.energy,
                "energy_change_hartree": c.energy_change, "max_force": c.max_force, "rms_force": c.rms_force,
                "max_displacement": c.max_displacement, "rms_displacement": c.rms_displacement,
                "trust_radius": c.trust_radius, "rejected": c.rejected, "hessian_updated": c.hessian_updated })).collect();
            let optimization = json!({ "converged": o.converged, "cycles": cycles,
                "max_force": o.max_force, "rms_force": o.rms_force,
                "residual_energy_hartree": (o.converged && o.residual_energy.is_finite()).then_some(o.residual_energy) });
            Ok((
                Some(got.final_state.output(o.molecule, Some(optimization))),
                error,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_basis::{
        ecp::{GaussianTerm, LocalEcp, ProjectorChannel, SemilocalEcp},
        format,
    };

    pub(super) fn fixture() -> Request {
        let mut basis = format::BasisFile {
            name: "synthetic model document basis".into(),
            harmonic: format::Harmonic::Cartesian,
            provenance: format::Provenance {
                upstream: "native synthetic fixture".into(),
                upstream_version: "1".into(),
                citation: "no physical validation".into(),
                recorded_hash: String::new(),
            },
            elements: [("H", 1), ("Na", 11)]
                .into_iter()
                .map(|(symbol, z)| format::ElementBlock {
                    symbol: symbol.into(),
                    z,
                    shells: vec![format::ShellSpec {
                        l: 0,
                        exponents: vec![0.8, 0.4],
                        coefficients: vec![0.7, 0.3],
                    }],
                })
                .collect(),
        };
        basis.provenance.recorded_hash = basis.stamp().unwrap();
        let ecps = [(0, 11, 10), (1, 1, 0)]
            .into_iter()
            .map(|(atom, z, core)| {
                let model = SemilocalEcp::new(
                    LocalEcp::new(z, core, vec![]).unwrap(),
                    vec![
                        ProjectorChannel::new(1, vec![GaussianTerm::new(0, 0.6, 0.01).unwrap()])
                            .unwrap(),
                    ],
                )
                .unwrap();
                let file = EcpFile::new(
                    format!("synthetic Z{z}"),
                    ecp_format::Provenance {
                        upstream: "native synthetic fixture".into(),
                        upstream_version: "1".into(),
                        citation: "algebraic test only".into(),
                        license: "synthetic test data".into(),
                    },
                    model,
                    &basis,
                )
                .unwrap();
                Assignment {
                    atom,
                    qecp: file.render().unwrap(),
                }
            })
            .collect();
        Request {
            schema: REQUEST_SCHEMA.into(),
            model_status: ModelStatus::Unvalidated,
            atoms: vec![
                InputAtom {
                    z: 11,
                    position: [0.0; 3],
                },
                InputAtom {
                    z: 1,
                    position: [0.0, 0.0, 2.2],
                },
            ],
            charge: 0,
            multiplicity: 1,
            basis_qbas: format::render(&basis),
            ecps,
            projector: Projector::default(),
            envelope: None,
            reference: Reference::default(),
            quadrature: Quadrature {
                max_rounds: 1,
                ..Quadrature::default()
            },
            task: Task::Gradient {},
        }
    }

    pub(super) fn text(request: &Request) -> String {
        serde_json::to_string(request).unwrap()
    }
    pub(super) fn output(ctx: &Ctx, request: &Request) -> (Execution, Value) {
        let execution = execute_json(ctx, &text(request)).unwrap();
        let doc = serde_json::from_str(&execution.document).unwrap();
        (execution, doc)
    }

    #[test]
    fn maximal_refinement_serialization_fits_document_reservation() {
        let reports: Vec<_> = (0..=(32 * 3))
            .flat_map(|_| {
                (0..32).map(|atom| {
                    Report(semilocal::Refinement {
                        atom,
                        radial_order: 192,
                        radial_comparison_order: 144,
                        polar_order: 48,
                        polar_comparison_order: 36,
                        angular_change: f64::MAX,
                        radial_change: f64::MIN_POSITIVE,
                        angular_change_sum: f64::MAX,
                        radial_change_sum: f64::MIN_POSITIVE,
                        terms: (0..48)
                            .map(|term| semilocal::TermRefinement {
                                l: u32::try_from(term / 16).unwrap(),
                                term_index: term % 16,
                                angular_change: f64::MAX,
                                radial_change: f64::MIN_POSITIVE,
                            })
                            .collect(),
                    })
                })
            })
            .collect();
        let document = serde_json::to_string(&reports).unwrap();
        let retained = reports.capacity() * std::mem::size_of::<SelectedReport>()
            + reports
                .iter()
                .map(|r| r.0.terms.capacity() * std::mem::size_of::<semilocal::TermRefinement>())
                .sum::<usize>();
        // Leave 8 MiB for bounded input, identity, trajectory and other output.
        assert!(
            document.capacity() + retained + (8 << 20)
                < usize::try_from(DOCUMENT_WORKSPACE_BYTES).unwrap()
        );
    }

    #[test]
    fn multiscale_embedded_gradient_uses_versioned_native_algorithm() {
        let mut request = fixture();
        request.atoms[1].position[2] = 0.3;
        request.quadrature.max_rounds = 2;
        let mut basis = loader::load_str("fixture", &request.basis_qbas).unwrap();
        for element in &mut basis.elements {
            element.shells[0].exponents = vec![16.0, 16.0 / 4096.0];
        }
        basis.provenance.recorded_hash = basis.stamp().unwrap();
        request.basis_qbas = format::render(&basis);
        for assignment in &mut request.ecps {
            let old = ecp_format::load_str("fixture", &assignment.qecp).unwrap();
            assignment.qecp = EcpFile::new(
                old.name().into(),
                old.provenance().clone(),
                old.model().clone(),
                &basis,
            )
            .unwrap()
            .render()
            .unwrap();
        }
        let ctx = Ctx::new().with_memory_limit(128 << 20);
        let (execution, doc) = output(&ctx, &request);
        assert_eq!(execution.exit_code, 0, "{}", execution.document);
        assert_eq!(doc["identity"]["algorithm"], "native-model-surface/4");
        assert_eq!(doc["model_status"], "unvalidated-model");
        assert_eq!(
            doc["data"]["gradient_hartree_per_bohr"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(doc["data"]["value_refinement"][0]["radial_order"], 256);
        assert_eq!(
            doc["data"]["value_refinement"][0]["radial_comparison_order"],
            240
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn distant_embedded_gradient_records_comparison_orders_and_native_identity() {
        let mut request = fixture();
        request.atoms[1].position[2] = 7.5 / 0.8_f64.sqrt();
        request.quadrature.max_rounds = 2;
        let ctx = Ctx::new().with_memory_limit(128 << 20);
        let (execution, doc) = output(&ctx, &request);
        assert_eq!(execution.exit_code, 0, "{}", execution.document);
        assert_eq!(doc["identity"]["algorithm"], "native-model-surface/4");
        assert_eq!(
            doc["data"]["value_refinement"][0]["polar_comparison_order"],
            42
        );
        assert_eq!(
            doc["data"]["value_refinement"][0]["radial_comparison_order"],
            144
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn combined_embedded_gradient_and_domain_failure_keep_versioned_identity() {
        let mut request = fixture();
        request.atoms[1].position[2] = 1.875; // scaled separation 7.5
        request.quadrature.max_rounds = 2;
        let mut basis = loader::load_str("fixture", &request.basis_qbas).unwrap();
        for element in &mut basis.elements {
            element.shells[0].exponents = vec![16.0, 16.0 / 4096.0];
        }
        basis.provenance.recorded_hash = basis.stamp().unwrap();
        request.basis_qbas = format::render(&basis);
        for assignment in &mut request.ecps {
            let old = ecp_format::load_str("fixture", &assignment.qecp).unwrap();
            assignment.qecp = EcpFile::new(
                old.name().into(),
                old.provenance().clone(),
                old.model().clone(),
                &basis,
            )
            .unwrap()
            .render()
            .unwrap();
        }
        let ctx = Ctx::new().with_memory_limit(128 << 20);
        let (execution, doc) = output(&ctx, &request);
        assert_eq!(execution.exit_code, 0, "{}", execution.document);
        assert_eq!(doc["identity"]["algorithm"], "native-model-surface/4");
        assert_eq!(doc["model_status"], "unvalidated-model");
        assert_eq!(
            doc["data"]["value_refinement"][0]["radial_comparison_order"],
            240
        );
        assert_eq!(
            doc["data"]["value_refinement"][0]["polar_comparison_order"],
            45
        );
        assert_eq!(
            doc["data"]["gradient_hartree_per_bohr"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(ctx.memory().used(), 0);
        let mut legacy = resolve(&text(&request)).unwrap().identity;
        legacy["algorithm"] = json!("native-model-surface/3");
        assert_ne!(
            doc["content_hash"],
            content_hash(&legacy, REQUEST_SCHEMA).unwrap().to_hex()
        );

        request.atoms[1].position[2] = f64::from_bits(2.0_f64.to_bits() + 1);
        let expected = resolve(&text(&request)).unwrap().id;
        let (execution, doc) = output(&ctx, &request);
        assert_ne!(execution.exit_code, 0);
        assert_eq!(doc["content_hash"], expected);
        assert_eq!(doc["identity"]["algorithm"], "native-model-surface/4");
        assert_eq!(doc["error_code"], "INVALID_INPUT");
        assert!(doc["data"].is_null());
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn embedded_gradient_round_trips_with_native_results_and_diagnostics() {
        let request = fixture();
        let ctx = Ctx::new().with_memory_limit(128 << 20);
        let p = resolve(&text(&request)).unwrap();
        let (execution, doc) = output(&ctx, &request);
        assert_eq!(execution.exit_code, 0);
        assert_eq!(doc["schema"], RESULT_SCHEMA);
        assert_eq!(doc["model_status"], "unvalidated-model");
        assert_eq!(doc["content_hash"], p.id);
        assert_eq!(doc["data"]["effective_charges"], json!([1, 1]));
        assert_eq!(doc["data"]["removed_core_electrons"], 10);
        assert_eq!(doc["data"]["valence_occupation"], json!([1, 1]));
        assert_eq!(doc["data"]["molecule"]["atoms"][0]["z"], 11);
        let (native, error) = calculate(&ctx, &p).unwrap();
        assert!(error.is_none());
        assert_eq!(doc["data"], serde_json::to_value(native.unwrap()).unwrap());
        for axis in 0..3 {
            let g = doc["data"]["gradient_hartree_per_bohr"][0][axis]
                .as_f64()
                .unwrap();
            let f = doc["data"]["forces_hartree_per_bohr"][0][axis]
                .as_f64()
                .unwrap();
            assert_eq!(f.to_bits(), (-g).to_bits());
        }
        assert_eq!(doc["data"]["value_refinement"][0]["radial_order"], 96);
        assert_eq!(
            doc["data"]["derivative_refinement"][0][0][0]["terms"][0]["l"],
            1
        );
        assert!(!doc["warnings"].as_array().unwrap().is_empty());
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn model_identity_canonicalizes_documents_defaults_sites_and_signed_zero() {
        let mut request = fixture();
        request.quadrature = Quadrature::default();
        let id = resolve(&text(&request)).unwrap().id;
        request.ecps.reverse();
        request.atoms[0].position[0] = -0.0;
        request.basis_qbas = format!("# cosmetic\r\n{}", request.basis_qbas.replace('\n', "\r\n"));
        for ecp in &mut request.ecps {
            ecp.qecp = format!("# cosmetic\n{}", ecp.qecp);
        }
        assert_eq!(resolve(&text(&request)).unwrap().id, id);
        let mut v = serde_json::to_value(&request).unwrap();
        v.as_object_mut().unwrap().remove("quadrature");
        assert_eq!(resolve(&v.to_string()).unwrap().id, id);
        request.task = Task::Optimize {
            max_cycles: default_cycles(),
            constraints: vec![],
        };
        let id = resolve(&text(&request)).unwrap().id;
        let mut v = serde_json::to_value(&request).unwrap();
        v["task"].as_object_mut().unwrap().remove("max_cycles");
        v["task"].as_object_mut().unwrap().remove("constraints");
        assert_eq!(resolve(&v.to_string()).unwrap().id, id);
    }

    #[test]
    fn model_identity_changes_with_semantic_controls_geometry_and_metadata() {
        let request = fixture();
        let id = resolve(&text(&request)).unwrap().id;
        for mutation in 0..6 {
            let mut r = request.clone();
            match mutation {
                0 => r.atoms[1].position[2] += 0.1,
                1 => r.quadrature.derivative_tolerance *= 10.0,
                2 => r.quadrature.max_rounds = 2,
                3 => {
                    r.task = Task::Optimize {
                        max_cycles: 1,
                        constraints: vec![],
                    }
                }
                4 => r.ecps.pop().map(|_| ()).unwrap(),
                _ => {
                    let basis = loader::load_str("fixture", &r.basis_qbas).unwrap();
                    let ecp = ecp_format::load_str("fixture", &r.ecps[0].qecp).unwrap();
                    let mut provenance = ecp.provenance().clone();
                    provenance.citation.push_str("; revised provenance");
                    r.ecps[0].qecp =
                        EcpFile::new(ecp.name().into(), provenance, ecp.model().clone(), &basis)
                            .unwrap()
                            .render()
                            .unwrap();
                }
            }
            assert_ne!(resolve(&text(&r)).unwrap().id, id);
        }
    }

    #[test]
    fn model_documents_reject_unknown_fields_versions_bindings_and_corruption() {
        let request = fixture();
        let base = serde_json::to_value(&request).unwrap();
        for mutation in 0..8 {
            let mut v = base.clone();
            match mutation {
                0 => v["model_status"] = json!("validated"),
                1 => v["schema"] = json!("qemicore.model-job/999"),
                2 => v["task"]["kind"] = json!("energy"),
                3 => v["basis_path"] = json!("/not/read"),
                4 => v["atoms"][0]["units"] = json!("angstrom"),
                5 => v["quadrature"]["tolerence"] = json!(1e-8),
                6 => v["ecps"][0]["url"] = json!("https://not-fetched.invalid"),
                _ => v["task"]["max_cycles"] = json!(10),
            }
            assert!(resolve(&v.to_string()).is_err(), "mutation={mutation}");
        }
        let mut r = request.clone();
        r.basis_qbas = r.basis_qbas.replace("0.8", "0.9");
        assert!(resolve(&text(&r)).is_err());
        let mut basis = format::parse_unverified("restamp", &r.basis_qbas).unwrap();
        basis.provenance.recorded_hash = basis.stamp().unwrap();
        r.basis_qbas = format::render(&basis);
        assert!(
            resolve(&text(&r)).is_err(),
            "valid but different basis must fail ECP binding"
        );
        let mut r = request;
        r.ecps[1].atom = 0;
        assert!(resolve(&text(&r)).is_err());
    }

    #[test]
    fn model_documents_bound_input_layout_and_declared_counts_before_allocation() {
        assert!(resolve(&" ".repeat(MAX_REQUEST_BYTES + 1)).is_err());
        let mut request = fixture();
        request.basis_qbas =
            request
                .basis_qbas
                .replacen("shell s 2", &format!("shell s {}", usize::MAX), 1);
        assert!(resolve(&text(&request)).is_err());
        let mut request = fixture();
        request.atoms.resize(33, request.atoms[0].clone());
        assert!(resolve(&text(&request)).is_err());
        let ctx = Ctx::new().with_memory_limit(1);
        assert_eq!(
            execute_json(&ctx, &text(&fixture())).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn scientific_and_memory_failures_keep_resolved_identity() {
        let request = fixture();
        let expected = resolve(&text(&request)).unwrap().id;
        let ctx = Ctx::new().with_memory_limit(DOCUMENT_WORKSPACE_BYTES);
        let (execution, doc) = output(&ctx, &request);
        assert_ne!(execution.exit_code, 0);
        assert_eq!(doc["content_hash"], expected);
        assert_eq!(doc["error_code"], "MEM_EXCEEDED");
        assert!(doc["data"].is_null());
        assert_eq!(ctx.memory().used(), 0);
        let mut request = request;
        request.atoms[1].position[2] = 10.0;
        let expected = resolve(&text(&request)).unwrap().id;
        let (_, doc) = output(&Ctx::new(), &request);
        assert_eq!(doc["content_hash"], expected);
        assert_eq!(doc["status"], "fail");
        assert_eq!(doc["error_code"], "INVALID_INPUT");
    }

    #[test]
    fn serialized_optimization_preserves_nonconvergence_and_restartable_geometry() {
        let mut request = fixture();
        request.task = Task::Optimize {
            max_cycles: 1,
            constraints: vec![],
        };
        let ctx = Ctx::new().with_memory_limit(128 << 20);
        let (execution, doc) = output(&ctx, &request);
        assert_eq!(execution.exit_code, 10);
        assert_eq!(doc["error_code"], "OPT_NO_CONV");
        assert_eq!(doc["data"]["optimization"]["converged"], false);
        assert!(doc["data"]["optimization"]["residual_energy_hartree"].is_null());
        let molecule: Molecule = serde_json::from_value(doc["data"]["molecule"].clone()).unwrap();
        request.atoms = molecule
            .atoms
            .iter()
            .map(|a| InputAtom {
                z: a.z,
                position: [a.position.x, a.position.y, a.position.z],
            })
            .collect();
        request.task = Task::Optimize {
            max_cycles: default_cycles(),
            constraints: vec![Held::Bond {
                atoms: [0, 1],
                target: 1.8,
            }],
        };
        let (execution, resumed) = output(&ctx, &request);
        assert_eq!(execution.exit_code, 0);
        assert_eq!(resumed["data"]["optimization"]["converged"], true);
        assert_ne!(resumed["content_hash"], doc["content_hash"]);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn cancellation_after_resolution_is_a_correlated_failure_document() {
        use qemicore_common::ctx::{Detail, Progress, ProgressSink};
        struct Cancel(Ctx);
        impl ProgressSink for Cancel {
            fn emit(&self, p: &Progress) {
                if matches!(p.detail, Detail::ScfIteration { .. }) {
                    self.0.cancel_token().cancel();
                }
            }
        }
        let request = fixture();
        let ctx = Ctx::new();
        let ctx = ctx.clone().with_progress(std::sync::Arc::new(Cancel(ctx)));
        let (execution, doc) = output(&ctx, &request);
        assert_eq!(execution.exit_code, 130);
        assert_eq!(doc["error_code"], "CANCELLED");
        assert_eq!(doc["content_hash"], resolve(&text(&request)).unwrap().id);
        assert_eq!(ctx.memory().used(), 0);
    }

    fn cache_fixture() -> Request {
        let mut r = fixture();
        r.ecps.clear();
        r.atoms[0].z = 1;
        r
    }

    #[test]
    fn model_cache_hit_skips_calculation_and_preserves_scientific_bytes() {
        #[derive(Deserialize)]
        struct RawData<'a> {
            #[serde(borrow)]
            data: &'a serde_json::value::RawValue,
        }
        struct NoCalculation;
        impl qemicore_common::ctx::ProgressSink for NoCalculation {
            fn emit(&self, _: &qemicore_common::ctx::Progress) {
                panic!("cache hit must not calculate");
            }
        }
        let ctx = Ctx::new().with_memory_limit(128 << 20);
        let mut store = crate::model_store::ModelStore::in_memory(&ctx).unwrap();
        let request = cache_fixture();
        let first = execute_json_cached(&ctx, &text(&request), &mut store, None).unwrap();
        assert_eq!(first.exit_code, 0, "{}", first.document);
        let mut cosmetic = request.clone();
        cosmetic.basis_qbas = format!("# equivalent document\n{}", cosmetic.basis_qbas);
        cosmetic.atoms[0].position[0] = -0.0;
        let hit_ctx = ctx
            .clone()
            .with_progress(std::sync::Arc::new(NoCalculation));
        let hit = execute_json_cached(&hit_ctx, &text(&cosmetic), &mut store, None).unwrap();
        assert_eq!(hit.exit_code, 0, "{}", hit.document);
        let original: Value = serde_json::from_str(&first.document).unwrap();
        let cached: Value = serde_json::from_str(&hit.document).unwrap();
        assert_eq!(cached["run"]["cached"], true);
        assert!(original["run"]["cached"].is_null());
        assert_eq!(original["data"], cached["data"]);
        assert_eq!(original["content_hash"], cached["content_hash"]);
        assert_eq!(
            serde_json::from_str::<RawData<'_>>(&first.document)
                .unwrap()
                .data
                .get(),
            serde_json::from_str::<RawData<'_>>(&hit.document)
                .unwrap()
                .data
                .get()
        );
        assert_eq!(store.len(&ctx).unwrap(), 1);
        let mut changed = request;
        changed.atoms[1].position[2] += 0.1;
        let miss = execute_json_cached(&ctx, &text(&changed), &mut store, None).unwrap();
        assert_eq!(miss.exit_code, 0, "{}", miss.document);
        let miss: Value = serde_json::from_str(&miss.document).unwrap();
        assert!(miss["run"]["cached"].is_null());
        assert_ne!(miss["content_hash"], cached["content_hash"]);
        assert_eq!(store.len(&ctx).unwrap(), 2);
        changed.task = Task::Optimize {
            max_cycles: default_cycles(),
            constraints: vec![Held::Bond {
                atoms: [0, 1],
                target: 1.8,
            }],
        };
        let optimized = execute_json_cached(&ctx, &text(&changed), &mut store, None).unwrap();
        assert_eq!(optimized.exit_code, 0, "{}", optimized.document);
        let reused = execute_json_cached(&hit_ctx, &text(&changed), &mut store, None).unwrap();
        assert_eq!(reused.exit_code, 0, "{}", reused.document);
        let reused: Value = serde_json::from_str(&reused.document).unwrap();
        assert_eq!(reused["run"]["cached"], true);
        assert_eq!(reused["data"]["optimization"]["converged"], true);
        assert_eq!(store.len(&ctx).unwrap(), 3);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn model_cache_rejects_wrong_identity_status_and_run_metadata() {
        let ctx = Ctx::new().with_memory_limit(128 << 20);
        let request = cache_fixture();
        let p = resolve(&text(&request)).unwrap();
        let result = execute_json(&ctx, &text(&request)).unwrap();
        assert_eq!(result.exit_code, 0);
        let baseline: Value = serde_json::from_str(&result.document).unwrap();
        let mut store = crate::model_store::ModelStore::in_memory(&ctx).unwrap();
        for mutation in 0..9 {
            let mut doc = baseline.clone();
            match mutation {
                0 => doc["model_status"] = json!("validated"),
                1 => doc["schema"] = json!("result/0.1"),
                2 => doc["content_hash"] = json!("wrong"),
                3 => doc["identity"]["algorithm"] = json!("native-model-surface/3"),
                4 => doc["status"] = json!("fail"),
                5 => doc["data"] = Value::Null,
                6 => doc["run"]["id"] = json!("wrong"),
                7 => doc["run"]["version"] = json!("old"),
                _ => doc["error_code"] = json!("NUMERIC"),
            }
            // Even a valid payload digest cannot substitute a different
            // identity, physical classification or failed result.
            store.record(&ctx, &p.id, &doc.to_string(), None).unwrap();
            let got = execute_json_cached(&ctx, &text(&request), &mut store, None).unwrap();
            let doc: Value = serde_json::from_str(&got.document).unwrap();
            assert_ne!(got.exit_code, 0, "mutation={mutation}");
            assert_eq!(doc["content_hash"], p.id);
            assert_eq!(doc["error_code"], "INVALID_INPUT");
            assert_eq!(ctx.memory().used(), 0);
        }
    }

    #[test]
    fn model_cache_does_not_record_failures_or_bypass_cancellation_and_memory() {
        struct Cancel(Ctx);
        impl qemicore_common::ctx::ProgressSink for Cancel {
            fn emit(&self, _: &qemicore_common::ctx::Progress) {
                self.0.cancel_token().cancel();
            }
        }
        let ctx = Ctx::new().with_memory_limit(128 << 20);
        let mut store = crate::model_store::ModelStore::in_memory(&ctx).unwrap();
        let mut r = cache_fixture();
        r.task = Task::Optimize {
            max_cycles: 1,
            constraints: vec![],
        };
        let failed = execute_json_cached(&ctx, &text(&r), &mut store, None).unwrap();
        assert_eq!(failed.exit_code, 10, "{}", failed.document);
        assert!(store.is_empty(&ctx).unwrap());
        let r = cache_fixture();
        let interrupted = Ctx::new().with_memory_limit(128 << 20);
        let interrupted = interrupted
            .clone()
            .with_progress(std::sync::Arc::new(Cancel(interrupted)));
        let stopped = execute_json_cached(&interrupted, &text(&r), &mut store, None).unwrap();
        assert_eq!(stopped.exit_code, 130, "{}", stopped.document);
        assert!(store.is_empty(&ctx).unwrap());
        assert_eq!(interrupted.memory().used(), 0);
        let success = execute_json_cached(&ctx, &text(&r), &mut store, None).unwrap();
        assert_eq!(success.exit_code, 0);
        let limited = Ctx::new().with_memory_limit(DOCUMENT_WORKSPACE_BYTES);
        let failure = execute_json_cached(&limited, &text(&r), &mut store, None).unwrap();
        let doc: Value = serde_json::from_str(&failure.document).unwrap();
        assert_eq!(doc["error_code"], "MEM_EXCEEDED");
        assert_eq!(doc["content_hash"], resolve(&text(&r)).unwrap().id);
        let cancelled = Ctx::new();
        cancelled.cancel_token().cancel();
        assert_eq!(
            execute_json_cached(&cancelled, &text(&r), &mut store, None)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(store.len(&ctx).unwrap(), 1);
        assert_eq!(limited.memory().used(), 0);
        assert_eq!(ctx.memory().used(), 0);
    }
}
