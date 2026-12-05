//! Python implementations of the engine's extension traits.
//!
//! Five traits can be implemented by a Python object and passed into the
//! Rust core: `InitialGuessProvider`, `ActiveSpaceSelector`,
//! `WorkflowPlanner`, `OverlapEstimator` and `ErrorEstimator`. Each adapter
//! here holds the Python object and is governed exactly as a learned
//! provider would be:
//!
//! - **Identity, read once.** The object's `id` and `version` strings and its
//!   `model_card` are read when the adapter is built and fixed for its
//!   lifetime, as every trait's `identity` requires. The kind is always
//!   [`ProviderKind::External`].
//! - **A model card, or no call.** `model_card` is a `dict` holding the six
//!   statements of `qemicore.model-card.general/1`. A card that is
//!   present but does not match the schema raises `ValueError` before
//!   anything runs — it is a malformed document, like a malformed job. An
//!   object with *no* card (`None` or no attribute) is passed through, and
//!   the boundary refuses it unrun: `provenance::record::decide` already
//!   does, and the record says so. The error estimator's boundary has no
//!   record of a refusal, so there the refusal is a `ValueError`, also before
//!   the object is called.
//! - **JSON in, JSON out.** A provider receives plain Python data — `dict`s,
//!   `list`s, numbers — and returns the same; a matrix is a list of rows, and
//!   anything with a `tolist()` method (a numpy array) is accepted where a
//!   matrix is returned. The planner's documents are the versioned schemas.
//! - **A Python exception is a provider failure.** It becomes
//!   `QError::Internal` with the exception's type and message, and the
//!   boundary falls back to the deterministic default and records
//!   `provider_error`. `KeyboardInterrupt` is the one exception that is not
//!   swallowed: it becomes a cancellation, which every boundary propagates,
//!   and reaches the caller as `KeyboardInterrupt` again.
//!
//! Every entry point returns the decision record beside the decision, as a
//! `dict` in the `qemicore.decision/1` shape.
//!
//! # The GIL, per call
//!
//! The calculation runs with the GIL released (`allow_threads`), and each
//! adapter reacquires it for its one call into Python. That costs the
//! acquisition plus the conversion of its arguments to Python objects and of
//! the answer back: for the initial guess, three `nbf × nbf` matrices out and
//! two in, about 2,900 floats for water in cc-pVDZ (24 functions). Measured
//! on that case, a Python guess provider's whole decision took no longer than
//! the default's alone within timing noise (about 1.2 s per decision in a
//! debug build, dominated by the integrals), so the crossing costs well under
//! the 10 ms that noise allows. Each site here is called **once per
//! decision**, so the cost is paid once per job, not per iteration.
//!
//! # What is not here
//!
//! - **`FockContribution` from Python**, refused by design. It is called on
//!   every SCF iteration — and again per trial density in Newton steps and
//!   response — so its GIL round trip and `nbf²` conversions are paid tens to
//!   hundreds of times per job, serialising the SCF on the interpreter. More
//!   to the point, no boundary governs it: a contribution *defines* the
//!   energy being minimised, so there is no deterministic default to fall
//!   back to and no never-worse check that could judge it, its `name` is a
//!   `&'static str` rather than an identity with a model card, and a result
//!   computed with one would carry no record of the outside code that shaped
//!   it. Outside judgement is welcome, but not unlogged.
//!   Supporting it needs an identity and a record on the contribution
//!   boundary first.
//! - **The overlap and error-estimator sites in a job.** [`run_with_providers`]
//!   injects the guess, selector and planner into the run
//!   (`qemicore_workflow::execute_with`); no job analyses an overlap, and
//!   the error estimator is not a job's decision, so those two are decided
//!   by their `decide_*` functions alone.

use pyo3::exceptions::{PyKeyboardInterrupt, PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::sync::Arc;

use qemicore::basis::BasisSet;
use qemicore::common::QError;
use qemicore::common::ctx::Ctx;
use qemicore::common::provenance::model_card::{MODEL_CARD_SCHEMA, ModelCard};
use qemicore::common::provenance::record::{DecisionRecord, ProviderIdentity, ProviderKind};
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::plan::PlanDocument;
use qemicore::corr::active::ActiveSpace;
use qemicore::corr::active::selector::{
    self, ActiveSpaceSelector, Integrals, Request as SelectionRequest, Rule, Selection,
    SelectionInputs,
};
use qemicore::ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator, Screening};
use qemicore::mol::{Molecule, io};
use qemicore::scf::guess::InitialGuess;
use qemicore::scf::guess::provider::{self as guess, Guess, GuessInputs, InitialGuessProvider};
use qemicore::stateprep::expansion::Expansion;
use qemicore::stateprep::overlap::estimator::{self as overlap_estimator, OverlapEstimator};
use qemicore::stateprep::overlap::{self, Kind, Options, Report, Trial};
use qemicore::stateprep::system::System;
use qemicore::tensor::dense::Matrix;
use qemicore::workflow::planner::{self, PlanningRequest, WorkflowPlanner};
use qemicore_uq::estimator::{self as uq, ErrorEstimator, Prediction};

use crate::document_text;

type QResult<T> = qemicore::common::Result<T>;

// ---------------------------------------------------------------------------
// Identity and the boundary's conversions.
// ---------------------------------------------------------------------------

/// A Python object and who it says it is, read once.
struct External {
    object: Py<PyAny>,
    identity: ProviderIdentity,
}

impl External {
    /// Read `id`, `version` and `model_card` from `object`.
    fn read(py: Python<'_>, object: &Bound<'_, PyAny>) -> PyResult<Self> {
        let text = |name: &str| -> PyResult<String> {
            object
                .getattr_opt(name)?
                .ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "a provider needs a `{name}` string attribute"
                    ))
                })?
                .extract::<String>()
                .map_err(|_| PyValueError::new_err(format!("a provider's `{name}` must be a str")))
        };
        let id = text("id")?;
        let version = text("version")?;
        let card = match object.getattr_opt("model_card")? {
            Some(card) if !card.is_none() => Some(model_card(py, &card)?),
            _ => None,
        };
        let model_card = card
            .as_ref()
            .map(ModelCard::reference)
            .transpose()
            .map_err(raise)?;
        Ok(Self {
            object: object.clone().unbind(),
            identity: ProviderIdentity {
                id,
                version,
                kind: ProviderKind::External,
                model_card,
            },
        })
    }
}

/// A `dict` as a [`ModelCard`], or `ValueError`.
fn model_card(py: Python<'_>, card: &Bound<'_, PyAny>) -> PyResult<ModelCard> {
    let card: ModelCard = from_py(py, card).map_err(|e| {
        PyValueError::new_err(format!(
            "the model card does not match {MODEL_CARD_SCHEMA}: {e}"
        ))
    })?;
    if card.schema != MODEL_CARD_SCHEMA {
        return Err(PyValueError::new_err(format!(
            "a model card's schema must be {MODEL_CARD_SCHEMA:?}, not {:?}",
            card.schema
        )));
    }
    Ok(card)
}

/// A Python failure inside a provider, as the boundary sees it.
fn provider_error(py: Python<'_>, site: &str, error: &PyErr) -> QError {
    if error.is_instance_of::<PyKeyboardInterrupt>(py) {
        return QError::Cancelled {
            stage: format!("python provider/{site}"),
        };
    }
    QError::Internal {
        location: format!("python provider/{site}"),
        message: error.to_string(),
    }
}

/// An engine error raised in Python: the code leads the message, so a
/// caller can branch on it without parsing prose.
pub(crate) fn raise(error: QError) -> PyErr {
    let text = format!("[{}] {error}", error.code());
    match error {
        QError::Cancelled { .. } => PyKeyboardInterrupt::new_err(text),
        QError::InvalidInput { .. } | QError::Unsupported { .. } => PyValueError::new_err(text),
        _ => PyRuntimeError::new_err(text),
    }
}

/// A serialisable value as Python data, through JSON text.
pub(crate) fn to_py<'py, T: Serialize>(py: Python<'py>, value: &T) -> PyResult<Bound<'py, PyAny>> {
    let text = serde_json::to_string(value)
        .map_err(|e| PyRuntimeError::new_err(format!("cannot render a document: {e}")))?;
    py.import("json")?.call_method1("loads", (text,))
}

/// Python data as a deserialisable value, through JSON text.
fn from_py<T: DeserializeOwned>(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<T> {
    let text = document_text(py, value)?;
    serde_json::from_str(&text).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// A matrix as a list of rows.
fn matrix_to_py<'py>(py: Python<'py>, m: &Matrix<f64>) -> PyResult<Bound<'py, PyList>> {
    let rows: Vec<Vec<f64>> = (0..m.rows())
        .map(|i| (0..m.cols()).map(|j| m.get(i, j)).collect())
        .collect();
    PyList::new(py, rows)
}

/// A list of rows, or anything with `tolist()`, as a matrix.
fn matrix_from_py(value: &Bound<'_, PyAny>) -> PyResult<Matrix<f64>> {
    let value = if value.hasattr("tolist")? {
        value.call_method0("tolist")?
    } else {
        value.clone()
    };
    let rows: Vec<Vec<f64>> = value.extract().map_err(|_| {
        PyValueError::new_err("a matrix must be a list of rows of floats, or a numpy array")
    })?;
    let n_rows = rows.len();
    let n_cols = rows.first().map_or(0, Vec::len);
    if rows.iter().any(|row| row.len() != n_cols) {
        return Err(PyValueError::new_err(
            "a matrix's rows must have one length",
        ));
    }
    let mut data = vec![0.0; n_rows * n_cols];
    for (i, row) in rows.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            data[j * n_rows + i] = value;
        }
    }
    Matrix::from_col_major(n_rows, n_cols, data).map_err(raise)
}

/// A required entry of a mapping crossing the boundary: a provider's answer
/// or a caller's argument.
fn item<'py>(mapping: &Bound<'py, PyAny>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    mapping
        .get_item(key)
        .map_err(|_| PyValueError::new_err(format!("{key:?} is missing")))
}

/// An optional entry of a mapping; `None` for absent or `None`.
fn optional<'py>(answer: &Bound<'py, PyAny>, key: &str) -> Option<Bound<'py, PyAny>> {
    answer.get_item(key).ok().filter(|v| !v.is_none())
}

/// A job document, parsed.
fn job(py: Python<'_>, spec: &Bound<'_, PyAny>) -> PyResult<JobSpec> {
    let text = document_text(py, spec)?;
    JobSpec::from_json(&text).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// The molecule, basis and SCF settings a job resolves to.
fn system(spec: &JobSpec) -> QResult<(Molecule, BasisSet, qemicore::scf::ScfSettings)> {
    let resolved = qemicore::workflow::resolve(spec)?;
    let mol_spec = &resolved.spec.mol;
    let format = match mol_spec.format.as_deref() {
        Some(name) => io::Format::from_name(name)?,
        None => io::Format::classify(&mol_spec.geom)?,
    };
    let mol = io::parse(&mol_spec.geom, format, mol_spec.charge, mol_spec.mult)?;
    let basis = BasisSet::build(&resolved.spec.method.basis, &mol)?;
    Ok((mol, basis, resolved.scf))
}

fn atoms<'py>(py: Python<'py>, mol: &Molecule) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for atom in &mol.atoms {
        let entry = PyDict::new(py);
        entry.set_item("z", atom.z)?;
        let p = atom.position;
        entry.set_item("position_bohr", [p.x, p.y, p.z])?;
        list.append(entry)?;
    }
    Ok(list)
}

fn record_pair<'py, T: Serialize>(
    py: Python<'py>,
    value: Bound<'py, PyAny>,
    record: &T,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    Ok((value, to_py(py, record)?))
}

// ---------------------------------------------------------------------------
// InitialGuessProvider.
// ---------------------------------------------------------------------------

/// A Python `InitialGuessProvider`: `propose(inputs) -> {"alpha", "beta"}`.
struct PyGuess(External);

impl InitialGuessProvider for PyGuess {
    fn identity(&self) -> &ProviderIdentity {
        &self.0.identity
    }

    fn propose(&self, ctx: &Ctx, inputs: &GuessInputs<'_>) -> QResult<Guess> {
        ctx.check_cancelled()?;
        Python::with_gil(|py| {
            let call = || -> PyResult<Guess> {
                let request = PyDict::new(py);
                request.set_item("basis", &inputs.basis.name)?;
                request.set_item("nbf", inputs.overlap.rows())?;
                request.set_item("atoms", atoms(py, inputs.mol)?)?;
                request.set_item("charge", inputs.mol.charge)?;
                request.set_item("multiplicity", inputs.mol.multiplicity)?;
                request.set_item("n_alpha", inputs.occ.alpha)?;
                request.set_item("n_beta", inputs.occ.beta)?;
                request.set_item("overlap", matrix_to_py(py, inputs.overlap)?)?;
                request.set_item("h_core", matrix_to_py(py, inputs.h_core)?)?;
                request.set_item("x", matrix_to_py(py, inputs.x)?)?;
                let answer = self.0.object.bind(py).call_method1("propose", (request,))?;
                Ok(Guess {
                    alpha: matrix_from_py(&item(&answer, "alpha")?)?,
                    beta: matrix_from_py(&item(&answer, "beta")?)?,
                })
            };
            call().map_err(|e| provider_error(py, "initial_guess", &e))
        })
    }
}

fn guess_name(name: &str) -> PyResult<InitialGuess> {
    match name.to_ascii_lowercase().as_str() {
        "core" => Ok(InitialGuess::Core),
        "gwh" => Ok(InitialGuess::Gwh),
        "sad" => Ok(InitialGuess::Sad),
        other => Err(PyValueError::new_err(format!(
            "unknown guess {other:?}; the deterministic guesses are core, gwh and sad"
        ))),
    }
}

/// The SCF's starting densities for a job, decided at the initial-guess
/// boundary.
///
/// `spec` is a job document; its molecule, basis and SCF settings are what
/// the guess is built from. `provider` is a Python object with `id`,
/// `version`, `model_card` and `propose(inputs)`; `inputs` holds `basis`,
/// `nbf`, `atoms` (`z`, `position_bohr`), `charge`, `multiplicity`,
/// `n_alpha`, `n_beta` and the `overlap`, `h_core` and orthogonalizer `x`
/// matrices, and the answer is `{"alpha": P_α, "beta": P_β}`. Without a
/// provider, the deterministic `fallback` itself is returned, recorded as
/// the default.
///
/// `fallback` is the deterministic guess the proposal answers to: the job's
/// own (`engine.guess`, SAD unless set) when not given.
///
/// Returns `(guess, record)`: `{"alpha", "beta"}` as lists of rows, and the
/// decision record.
#[pyfunction]
#[pyo3(signature = (spec, provider = None, fallback = None))]
pub(crate) fn decide_initial_guess<'py>(
    py: Python<'py>,
    spec: &Bound<'py, PyAny>,
    provider: Option<&Bound<'py, PyAny>>,
    fallback: Option<&str>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let spec = job(py, spec)?;
    let fallback = fallback.map(guess_name).transpose()?;
    let provider = provider.map(|p| External::read(py, p)).transpose()?;
    let decided = py.allow_threads(|| -> QResult<(Guess, DecisionRecord)> {
        let ctx = Ctx::new();
        let (mol, basis, settings) = system(&spec)?;
        let fallback = fallback.unwrap_or(settings.guess);
        let engine = MdEngine::new();
        let occ = mol.occupation()?;
        let prep = qemicore::scf::driver::prepare(
            &ctx,
            &mol,
            &basis,
            &engine,
            settings,
            occ.alpha.max(occ.beta),
        )?;
        let inputs = GuessInputs {
            mol: &mol,
            basis: &basis,
            engine: &engine,
            h_core: &prep.h_core,
            overlap: &prep.overlap,
            x: &prep.x,
            occ,
        };
        let recorded = match provider {
            Some(external) => guess::recorded(&ctx, &PyGuess(external), fallback, &inputs)?,
            None => guess::recorded(
                &ctx,
                &guess::Deterministic::new(fallback),
                fallback,
                &inputs,
            )?,
        };
        Ok(recorded.into_parts())
    });
    let (value, record) = decided.map_err(raise)?;
    let out = PyDict::new(py);
    out.set_item("alpha", matrix_to_py(py, &value.alpha)?)?;
    out.set_item("beta", matrix_to_py(py, &value.beta)?)?;
    record_pair(py, out.into_any(), &record)
}

// ---------------------------------------------------------------------------
// ActiveSpaceSelector.
// ---------------------------------------------------------------------------

/// A Python `ActiveSpaceSelector`: `select(inputs) -> {"coefficients",
/// "core", "active", ...}`.
struct PySelector(External);

impl ActiveSpaceSelector for PySelector {
    fn identity(&self) -> &ProviderIdentity {
        &self.0.identity
    }

    fn select(
        &self,
        ctx: &Ctx,
        inputs: &SelectionInputs<'_>,
        request: &SelectionRequest,
    ) -> QResult<Selection> {
        ctx.check_cancelled()?;
        let overlap = inputs.engine.one_electron(
            ctx,
            inputs.mol,
            inputs.basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )?;
        Python::with_gil(|py| {
            let call = || -> PyResult<Selection> {
                let reference = inputs.reference;
                let arguments = PyDict::new(py);
                arguments.set_item("basis", &inputs.basis.name)?;
                arguments.set_item("atoms", atoms(py, inputs.mol)?)?;
                arguments.set_item("nbf", reference.coefficients.rows())?;
                arguments.set_item("nmo", reference.coefficients.cols())?;
                arguments.set_item("n_occupied", reference.n_occupied)?;
                arguments.set_item("coefficients", matrix_to_py(py, &reference.coefficients)?)?;
                arguments.set_item("orbital_energies", reference.orbital_energies.clone())?;
                arguments.set_item("overlap", matrix_to_py(py, &overlap)?)?;
                arguments.set_item("request", request_to_py(py, request)?)?;
                let answer = self
                    .0
                    .object
                    .bind(py)
                    .call_method1("select", (arguments,))?;
                let floats = |key: &str| -> PyResult<Option<Vec<f64>>> {
                    optional(&answer, key).map(|v| v.extract()).transpose()
                };
                let electrons = match optional(&answer, "electrons") {
                    Some(v) => v.extract()?,
                    None => request.electrons,
                };
                Ok(Selection {
                    coefficients: matrix_from_py(&item(&answer, "coefficients")?)?,
                    space: ActiveSpace {
                        core: item(&answer, "core")?.extract()?,
                        active: item(&answer, "active")?.extract()?,
                        electrons,
                    },
                    occupations: floats("occupations")?,
                    projections: floats("projections")?,
                    entropies: floats("entropies")?,
                })
            };
            call().map_err(|e| provider_error(py, "active_space", &e))
        })
    }
}

fn request_to_py<'py>(py: Python<'py>, request: &SelectionRequest) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("electrons", request.electrons)?;
    out.set_item("orbitals", request.orbitals)?;
    out.set_item("rule", request.rule.name())?;
    match &request.rule {
        Rule::Avas {
            functions,
            threshold,
        } => {
            out.set_item("functions", functions.clone())?;
            out.set_item("threshold", threshold)?;
        }
        // Named as the job spec names them (`active.avas.reference`,
        // `active.picked`); `orbitals` is already the requested count.
        Rule::AvasMinimal {
            basis,
            functions,
            threshold,
        } => {
            out.set_item("reference", basis)?;
            out.set_item("functions", functions.clone())?;
            out.set_item("threshold", threshold)?;
        }
        Rule::Entropy { fraction } => out.set_item("fraction", fraction)?,
        Rule::Picked { orbitals } => out.set_item("picked", orbitals.clone())?,
        Rule::Window | Rule::Natural => {}
    }
    Ok(out)
}

fn request_from_py(request: &Bound<'_, PyAny>) -> PyResult<SelectionRequest> {
    let count =
        |key: &str| -> PyResult<usize> { optional(request, key).map_or(Ok(0), |v| v.extract()) };
    let rule: String =
        optional(request, "rule").map_or(Ok("window".to_owned()), |v| v.extract())?;
    let rule = match rule.as_str() {
        "window" => Rule::Window,
        "natural" => Rule::Natural,
        "avas" => match optional(request, "reference") {
            Some(basis) => Rule::AvasMinimal {
                basis: basis.extract()?,
                functions: item(request, "functions")?.extract()?,
                threshold: item(request, "threshold")?.extract()?,
            },
            None => Rule::Avas {
                functions: item(request, "functions")?.extract()?,
                threshold: item(request, "threshold")?.extract()?,
            },
        },
        "entropy" => Rule::Entropy {
            fraction: item(request, "fraction")?.extract()?,
        },
        "picked" => Rule::Picked {
            orbitals: item(request, "picked")?.extract()?,
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown active-space rule {other:?}; the rules are window, natural, avas, entropy and picked"
            )));
        }
    };
    Ok(SelectionRequest {
        electrons: count("electrons")?,
        orbitals: count("orbitals")?,
        rule,
    })
}

fn selection_to_py<'py>(py: Python<'py>, selection: &Selection) -> PyResult<Bound<'py, PyAny>> {
    let out = PyDict::new(py);
    out.set_item("coefficients", matrix_to_py(py, &selection.coefficients)?)?;
    out.set_item("core", selection.space.core.clone())?;
    out.set_item("active", selection.space.active.clone())?;
    out.set_item("electrons", selection.space.electrons)?;
    out.set_item("occupations", selection.occupations.clone())?;
    out.set_item("projections", selection.projections.clone())?;
    out.set_item("entropies", selection.entropies.clone())?;
    Ok(out.into_any())
}

/// An active space for a closed-shell job, decided at the active-space
/// boundary.
///
/// The job's RHF reference is converged first (the selector chooses from
/// its orbitals). `request` is `{"electrons", "orbitals", "rule"}` with
/// `rule` one of `window` (default), `natural`, `avas` (with `functions` and
/// `threshold`) or `entropy` (with `fraction`). `selector` is a Python object
/// with `id`, `version`, `model_card` and `select(inputs)`; `inputs` holds
/// `basis`, `atoms`, `nbf`, `nmo`, `n_occupied`, the reference
/// `coefficients` and `orbital_energies`, the AO `overlap` and the
/// `request`, and the answer is `{"coefficients", "core", "active"}` with
/// optional `electrons`, `occupations`, `projections` and `entropies`. The
/// two-electron integrals are not passed: they are `nbf⁴`.
///
/// Returns `(selection, record)`.
#[pyfunction]
#[pyo3(signature = (spec, request, selector = None))]
pub(crate) fn decide_active_space<'py>(
    py: Python<'py>,
    spec: &Bound<'py, PyAny>,
    request: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let spec = job(py, spec)?;
    let request = request_from_py(request)?;
    let selector = selector.map(|s| External::read(py, s)).transpose()?;
    let decided = py.allow_threads(|| -> QResult<(Selection, DecisionRecord)> {
        let ctx = Ctx::new();
        let (mol, basis, settings) = system(&spec)?;
        let engine = MdEngine::new();
        let eri = engine.eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)?;
        let reference = qemicore::scf::rhf::run(&ctx, &mol, &basis, &engine, settings)?;
        let inputs = SelectionInputs {
            mol: &mol,
            basis: &basis,
            engine: &engine,
            integrals: Integrals::Dense(&eri),
            reference: &reference,
        };
        let recorded = match selector {
            Some(external) => selector::recorded(&ctx, &PySelector(external), &inputs, &request)?,
            None => {
                selector::recorded(&ctx, &selector::Deterministic::default(), &inputs, &request)?
            }
        };
        Ok(recorded.into_parts())
    });
    let (value, record) = decided.map_err(raise)?;
    record_pair(py, selection_to_py(py, &value)?, &record)
}

// ---------------------------------------------------------------------------
// WorkflowPlanner.
// ---------------------------------------------------------------------------

/// A Python `WorkflowPlanner`: `plan({"spec": job}) -> plan document`.
struct PyPlanner(External);

impl WorkflowPlanner for PyPlanner {
    fn identity(&self) -> &ProviderIdentity {
        &self.0.identity
    }

    fn plan(&self, ctx: &Ctx, request: &PlanningRequest<'_>) -> QResult<PlanDocument> {
        ctx.check_cancelled()?;
        Python::with_gil(|py| {
            let call = || -> PyResult<PlanDocument> {
                let arguments = PyDict::new(py);
                arguments.set_item("spec", to_py(py, request.spec)?)?;
                let answer = self.0.object.bind(py).call_method1("plan", (arguments,))?;
                from_py(py, &answer)
            };
            call().map_err(|e| provider_error(py, "workflow_plan", &e))
        })
    }
}

/// The plan of a job, decided at the planner boundary; the deterministic
/// default when there is no planner.
///
/// `planner` is a Python object with `id`, `version`, `model_card` and
/// `plan(request)`; `request` is `{"spec": job}` and the answer a plan
/// document (`qemicore.plan(spec)` is the deterministic one, and
/// `qemicore.capabilities()` the methods it may choose among).
///
/// Returns `(plan, record)`. A job the deterministic planner refuses is
/// returned as `(failed result document, None)`, as `qemicore.plan` returns
/// it.
#[pyfunction]
#[pyo3(signature = (spec, planner = None))]
pub(crate) fn decide_plan<'py>(
    py: Python<'py>,
    spec: &Bound<'py, PyAny>,
    planner: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let spec = job(py, spec)?;
    let planner = planner.map(|p| External::read(py, p)).transpose()?;
    let ctx = Ctx::new();
    match py.allow_threads(|| recorded_plan(&ctx, &spec, planner)) {
        Ok((plan, record)) => record_pair(py, to_py(py, &plan)?, &record),
        Err(error @ QError::Cancelled { .. }) => Err(raise(error)),
        Err(error) => {
            let failed = qemicore::workflow::guardrails::failed_document(&ctx, error, &spec);
            Ok((to_py(py, &failed)?, py.None().into_bound(py)))
        }
    }
}

fn recorded_plan(
    ctx: &Ctx,
    spec: &JobSpec,
    planner: Option<External>,
) -> QResult<(PlanDocument, DecisionRecord)> {
    let recorded = match planner {
        Some(external) => planner::recorded(ctx, &PyPlanner(external), spec)?,
        None => planner::recorded(ctx, &planner::Deterministic::default(), spec)?,
    };
    Ok(recorded.into_parts())
}

/// Run a job with providers deciding its adaptive steps.
///
/// `providers` maps a site to a provider: `"initial_guess"`,
/// `"active_space"` and `"planner"` to a Python object (`id`, `version`,
/// `model_card` and the site's method, as the `decide_*` functions take
/// it), or to a name this build resolves (`"learned:v3"` at the guess,
/// `"learned:v1"` at the planner, `"default"`).
/// Each decision goes through the site's never-worse boundary inside the
/// run — the guess at the reference SCF, the selector at the active space,
/// the planner before anything is resolved — and the job's identity names
/// who decided (`task.providers`: an object's name is
/// `external:<id>@<version>`). `"overlap"` has no job site (the quantum
/// `prepare` document has one) and `"error_estimator"` is decided by
/// `decide_error_estimate`; both are refused here by name.
///
/// Returns `(result, records)`: the result document, as `qemicore.run`
/// returns it, and its `decisions` — the records of every decision taken.
#[pyfunction]
#[pyo3(signature = (spec, providers, progress = None))]
pub(crate) fn run_with_providers<'py>(
    py: Python<'py>,
    spec: &Bound<'py, PyAny>,
    providers: &Bound<'py, PyDict>,
    progress: Option<Py<PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    use qemicore::workflow::providers::{Named, Providers, external_name};
    let mut injected = Providers::none();
    let mut spec = spec.clone();
    let mut names = Vec::new();
    for (site, provider) in providers.iter() {
        let site: String = site.extract()?;
        if let Ok(name) = provider.extract::<String>() {
            match site.as_str() {
                "initial_guess" | "active_space" | "planner" => names.push((site, name)),
                other => return Err(unknown_site(other)),
            }
            continue;
        }
        let external = External::read(py, &provider)?;
        let name = external_name(&external.identity);
        let named = |e: QError| raise(e);
        match site.as_str() {
            "initial_guess" => {
                let provider: Arc<dyn InitialGuessProvider> = Arc::new(PyGuess(external));
                injected.initial_guess = Some(Named::new(name, provider).map_err(named)?);
            }
            "active_space" => {
                let provider: Arc<dyn ActiveSpaceSelector> = Arc::new(PySelector(external));
                injected.active_space = Some(Named::new(name, provider).map_err(named)?);
            }
            "planner" => {
                let provider: Arc<dyn WorkflowPlanner> = Arc::new(PyPlanner(external));
                injected.planner = Some(Named::new(name, provider).map_err(named)?);
            }
            other => return Err(unknown_site(other)),
        }
    }
    if !names.is_empty() {
        // Names go into the job, where the registry resolves them.
        let document = to_py(py, &{
            let mut job = job(py, &spec)?;
            let block = job.task.providers.get_or_insert_with(Default::default);
            for (site, name) in &names {
                *block.slot(site).expect("a checked site") = Some(name.clone());
            }
            job
        })?;
        spec = document;
    }
    let result = crate::run_providers(py, &spec, progress, None, Some(injected))?.into_bound(py);
    let records = match result.get_item("decisions") {
        Ok(records) => records,
        Err(_) => PyList::empty(py).into_any(),
    };
    Ok((result, records))
}

fn unknown_site(site: &str) -> PyErr {
    match site {
        "overlap" => PyNotImplementedError::new_err(
            "no job analyses a trial state's overlap; the quantum prepare document's \
             overlap.provider does, and qemicore.decide_overlap runs that boundary on its own",
        ),
        "error_estimator" => PyNotImplementedError::new_err(
            "the error estimator is not a job's decision site; qemicore.decide_error_estimate \
             runs that boundary",
        ),
        other => PyValueError::new_err(format!(
            "unknown provider site {other:?}; the sites are initial_guess, active_space and \
             planner (overlap and error_estimator have their own decide_* functions)"
        )),
    }
}

// ---------------------------------------------------------------------------
// OverlapEstimator.
// ---------------------------------------------------------------------------

/// A Python `OverlapEstimator`: `estimate(inputs) -> float | None`.
///
/// An overlap predictor's honest product is an estimate of `p₀` and nothing
/// else (`qemicore_stateprep::overlap::estimator`), and the never-worse
/// check holds every other field of its report to the deterministic
/// analysis bit for bit. So the Python side is asked for the estimate alone:
/// the adapter runs the deterministic analysis, hands it over as
/// `inputs["analysis"]`, and builds the report from it with the estimate in
/// place and the repetition counts the best figure then gives. The
/// deterministic analysis therefore runs twice per decision — once here and
/// once for the comparison — which on a sector small enough to analyse is
/// the price of the boundary not trusting the adapter either.
struct PyOverlap {
    external: External,
    system: Py<PyAny>,
    trial: Py<PyAny>,
    options: Py<PyAny>,
}

impl OverlapEstimator for PyOverlap {
    fn identity(&self) -> &ProviderIdentity {
        &self.external.identity
    }

    fn estimate(
        &self,
        ctx: &Ctx,
        system: &System,
        trial: &Trial<'_>,
        options: &Options,
    ) -> QResult<Report> {
        let analysis = overlap::run(ctx, system, trial, options)?;
        let estimate = Python::with_gil(|py| {
            let call = || -> PyResult<Option<f64>> {
                let arguments = PyDict::new(py);
                arguments.set_item("system", self.system.bind(py))?;
                arguments.set_item("trial", self.trial.bind(py))?;
                arguments.set_item("options", self.options.bind(py))?;
                arguments.set_item("analysis", report_to_py(py, &analysis)?)?;
                let answer = self
                    .external
                    .object
                    .bind(py)
                    .call_method1("estimate", (arguments,))?;
                if answer.is_none() {
                    Ok(None)
                } else {
                    answer.extract().map(Some)
                }
            };
            call().map_err(|e| provider_error(py, "overlap", &e))
        })?;
        let mut report = analysis;
        report.estimate = estimate;
        // A figure that is no probability gets no counts; the check refuses
        // the estimate by name rather than the adapter failing on it.
        report.qpe = best(&report)
            .filter(|(value, _)| *value > 0.0)
            .and_then(|(value, kind)| overlap::repetitions(value, kind, options.confidence).ok());
        Ok(report)
    }
}

/// `qemicore_stateprep::overlap`'s best figure: exact, else the larger
/// positive bound, else the estimate. Restated because it is private there;
/// were the two to drift, the check would refuse, never accept.
fn best(report: &Report) -> Option<(f64, Kind)> {
    if let Some(exact) = &report.exact {
        return Some((exact.overlap, Kind::Exact));
    }
    let bound = match (report.eckart_bound, report.variance_bound) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    if let Some(bound) = bound.filter(|b| *b > 0.0) {
        return Some((bound, Kind::LowerBound));
    }
    report.estimate.map(|e| (e, Kind::Estimate))
}

fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Exact => "exact",
        Kind::LowerBound => "lower_bound",
        Kind::Estimate => "estimate",
    }
}

fn report_to_py<'py>(py: Python<'py>, report: &Report) -> PyResult<Bound<'py, PyAny>> {
    let out = PyDict::new(py);
    out.set_item("determinants", report.determinants)?;
    out.set_item("norm_squared", report.norm_squared)?;
    out.set_item("energy", report.energy)?;
    out.set_item("variance", report.variance)?;
    match &report.exact {
        Some(exact) => {
            let block = PyDict::new(py);
            block.set_item("ground_energy", exact.ground_energy)?;
            block.set_item("excited_energy", exact.excited_energy)?;
            block.set_item("degenerate", exact.degenerate)?;
            block.set_item("overlap", exact.overlap)?;
            out.set_item("exact", block)?;
        }
        None => out.set_item("exact", py.None())?,
    }
    out.set_item("eckart_bound", report.eckart_bound)?;
    out.set_item("variance_bound", report.variance_bound)?;
    out.set_item("estimate", report.estimate)?;
    match &report.qpe {
        Some(qpe) => {
            let block = PyDict::new(py);
            block.set_item("success_probability", qpe.success_probability)?;
            block.set_item("kind", kind_name(qpe.kind))?;
            block.set_item("expected_repetitions", qpe.expected_repetitions)?;
            block.set_item("confidence", qpe.confidence)?;
            block.set_item("repetitions_for_confidence", qpe.repetitions_for_confidence)?;
            out.set_item("qpe", block)?;
        }
        None => out.set_item("qpe", py.None())?,
    }
    Ok(out.into_any())
}

fn system_from_py(system: &Bound<'_, PyAny>) -> PyResult<System> {
    let two_body = item(system, "two_body")?;
    let two_body = if two_body.hasattr("tolist")? {
        two_body.call_method0("tolist")?
    } else {
        two_body
    };
    Ok(System {
        one_body: matrix_from_py(&item(system, "one_body")?)?,
        two_body: two_body.extract().map_err(|_| {
            PyValueError::new_err("two_body must be a flat list of n⁴ floats, (pq|rs) order")
        })?,
        core_energy: optional(system, "core_energy").map_or(Ok(0.0), |v| v.extract())?,
        alpha: item(system, "alpha")?.extract()?,
        beta: item(system, "beta")?.extract()?,
    })
}

fn trial_from_py(trial: &Bound<'_, PyAny>) -> PyResult<Expansion> {
    let orbitals: usize = item(trial, "orbitals")?.extract()?;
    let malformed =
        || PyValueError::new_err("determinants must be a list of [bits, coefficient] pairs");
    let pairs: Vec<Bound<'_, PyAny>> = item(trial, "determinants")?
        .extract()
        .map_err(|_| malformed())?;
    let mut terms = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let pair: Vec<Bound<'_, PyAny>> = pair.extract().map_err(|_| malformed())?;
        let [bits, coefficient] = pair.as_slice() else {
            return Err(malformed());
        };
        terms.push((
            bits.extract::<u64>().map_err(|_| malformed())?,
            coefficient.extract::<f64>().map_err(|_| malformed())?,
        ));
    }
    Expansion::new(orbitals, terms).map_err(raise)
}

fn options_from_py(options: Option<&Bound<'_, PyAny>>) -> PyResult<Options> {
    let mut out = Options::default();
    let Some(options) = options else {
        return Ok(out);
    };
    let float = |key: &str| -> PyResult<Option<f64>> {
        optional(options, key).map(|v| v.extract()).transpose()
    };
    if let Some(confidence) = float("confidence")? {
        out.confidence = confidence;
    }
    if let Some(exact) = optional(options, "exact") {
        out.exact = exact.extract()?;
    }
    out.ground_lower_bound = float("ground_lower_bound")?;
    out.excited_lower_bound = float("excited_lower_bound")?;
    out.ground_estimate = float("ground_estimate")?;
    out.gap_estimate = float("gap_estimate")?;
    Ok(out)
}

/// A trial state's overlap with the ground state, analysed at the overlap
/// boundary.
///
/// `system` is `{"one_body": h (n × n), "two_body": (pq|rs) flat n⁴,
/// "core_energy", "alpha", "beta"}`; `trial` is `{"orbitals": n,
/// "determinants": [[bits, c], ...]}` with interleaved occupation bits (bit
/// `2p` α, `2p + 1` β); `options` may set `confidence`, `exact` and the four
/// spectral inputs. `estimator` is a Python object with `id`, `version`,
/// `model_card` and `estimate(inputs)`, which receives `system`, `trial`,
/// `options` and the deterministic `analysis` and returns an estimated
/// overlap or `None`.
///
/// Returns `(report, record)`.
#[pyfunction]
#[pyo3(signature = (system, trial, estimator = None, options = None))]
pub(crate) fn decide_overlap<'py>(
    py: Python<'py>,
    system: &Bound<'py, PyAny>,
    trial: &Bound<'py, PyAny>,
    estimator: Option<&Bound<'py, PyAny>>,
    options: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let parsed_system = system_from_py(system)?;
    let expansion = trial_from_py(trial)?;
    let parsed_options = options_from_py(options)?;
    let estimator = match estimator {
        Some(object) => Some(PyOverlap {
            external: External::read(py, object)?,
            system: system.clone().unbind(),
            trial: trial.clone().unbind(),
            options: options
                .map_or_else(|| PyDict::new(py).into_any(), Clone::clone)
                .unbind(),
        }),
        None => None,
    };
    let decided = py.allow_threads(|| -> QResult<(Report, DecisionRecord)> {
        let ctx = Ctx::new();
        let trial = Trial::Determinants(&expansion);
        let recorded = match &estimator {
            Some(adapter) => {
                overlap_estimator::recorded(&ctx, adapter, &parsed_system, &trial, &parsed_options)?
            }
            None => overlap_estimator::recorded(
                &ctx,
                &overlap_estimator::Deterministic::default(),
                &parsed_system,
                &trial,
                &parsed_options,
            )?,
        };
        Ok(recorded.into_parts())
    });
    let (value, record) = decided.map_err(raise)?;
    record_pair(py, report_to_py(py, &value)?, &record)
}

// ---------------------------------------------------------------------------
// ErrorEstimator.
// ---------------------------------------------------------------------------

/// A Python `ErrorEstimator`: `predict(request) -> prediction`.
///
/// The error estimator's boundary (`qemicore_uq::estimator::estimate`)
/// predates `decide`: it validates and records a prediction but has no
/// deterministic fallback, so a failing or refused estimator is an error
/// there rather than a recorded fallback. Its identity is a content hash of
/// the model, which for a Python estimator is the hash of its model card.
struct PyEstimator {
    external: External,
    identity: uq::Identity,
}

impl ErrorEstimator for PyEstimator {
    fn identity(&self) -> &uq::Identity {
        &self.identity
    }

    fn workspace_bytes(&self, request: &uq::Request) -> QResult<u64> {
        Python::with_gil(|py| {
            let object = self.external.object.bind(py);
            let call = || -> PyResult<u64> {
                if object.hasattr("workspace_bytes")? {
                    object
                        .call_method1("workspace_bytes", (to_py(py, request)?,))?
                        .extract()
                } else {
                    Ok(0)
                }
            };
            call().map_err(|e| provider_error(py, "error_estimator", &e))
        })
    }

    fn predict(&self, ctx: &Ctx, request: &uq::Request) -> QResult<Prediction> {
        ctx.check_cancelled()?;
        Python::with_gil(|py| {
            let call = || -> PyResult<Prediction> {
                let answer = self
                    .external
                    .object
                    .bind(py)
                    .call_method1("predict", (to_py(py, request)?,))?;
                let echoed = match optional(&answer, "request") {
                    Some(echoed) => from_py(py, &echoed)?,
                    None => request.clone(),
                };
                Ok(Prediction {
                    request: echoed,
                    dataset: item(&answer, "dataset")?.extract()?,
                    reference: item(&answer, "reference")?.extract()?,
                    sample_count: item(&answer, "sample_count")?.extract()?,
                    median: item(&answer, "median")?.extract()?,
                    half_width: item(&answer, "half_width")?.extract()?,
                    rationale: item(&answer, "rationale")?.extract()?,
                })
            };
            call().map_err(|e| provider_error(py, "error_estimator", &e))
        })
    }
}

/// A benchmark error interval from a Python `ErrorEstimator`, through the
/// recorded boundary of `qemicore_uq::estimator`.
///
/// `request` is `{"method", "basis", "quantity", "system_class", "units":
/// "hartree" | "dimensionless", "coverage"}`. `estimator` is a Python object
/// with `id`, `version`, a **required** `model_card`, `predict(request)` and
/// optionally `workspace_bytes(request)`; the prediction holds `dataset`,
/// `reference`, `sample_count`, `median`, `half_width` and `rationale`. The
/// estimator's model hash is its card's content hash.
///
/// Unlike the `decide_*` sites this boundary has no deterministic fallback:
/// an estimator without a card raises `ValueError` before it is called, and
/// one that raises, or whose prediction fails validation, raises with the
/// engine's code.
///
/// Returns `(prediction, record)`.
#[pyfunction]
pub(crate) fn decide_error_estimate<'py>(
    py: Python<'py>,
    request: &Bound<'py, PyAny>,
    estimator: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let request: uq::Request = from_py(py, request)?;
    let external = External::read(py, estimator)?;
    let Some(reference) = &external.identity.model_card else {
        return Err(PyValueError::new_err(
            "an external error estimator without a model card is not consulted",
        ));
    };
    let identity = uq::Identity {
        implementation: format!("{}/{}", external.identity.id, external.identity.version),
        model_hash: reference.card_hash.clone(),
    };
    let adapter = PyEstimator { external, identity };
    let estimated = py.allow_threads(|| uq::estimate(&Ctx::new(), &adapter, &request));
    let estimated = estimated.map_err(raise)?;
    record_pair(py, to_py(py, estimated.prediction())?, estimated.record())
}
