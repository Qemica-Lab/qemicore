//! The agent surface's library operations, as Python functions.
//!
//! The agent surface names the operations — `capabilities`, `plan`, `run`, `query`,
//! `explain` — and requires each to be a CLI subcommand, a served tool and a
//! library call. These are the library calls, made from Python: each is the
//! workflow's own function, and each answers with the document the CLI and
//! `qemicore serve` print for the same request, as plain Python data.
//!
//! A refusal is a document here as it is for `run`: `plan` of a job the
//! engine would refuse returns the failed result document with its
//! remediations, built by the same function the served `plan` tool uses. An
//! `explain` of a code or run id that does not exist raises `KeyError`,
//! because there is no document to return.
//!
//! # What is not here
//!
//! The served session's guardrails. `qemicore serve` meters each call against
//! per-session ceilings because its caller is untrusted; a library caller is
//! the operator, so these functions call the operations directly, without a
//! session, as the CLI does.

use std::path::PathBuf;

use pyo3::exceptions::{PyFileNotFoundError, PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use qemicore::common::ctx::Ctx;
use qemicore::common::schema::job::JobSpec;
use qemicore::common::schema::result::CalcResult;
use qemicore::common::units;
use qemicore::workflow::{explain as explaining, query as querying};

use crate::document_text;
use crate::providers::{raise, to_py};

/// The capability manifest of this build: methods with their
/// validity domains, the accuracy ladder, properties, formats, units, codes
/// and the schemas, generated from the method cards and the catalogues.
#[pyfunction]
pub(crate) fn capabilities(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    let document = qemicore::workflow::capabilities_document().map_err(raise)?;
    to_py(py, &document)
}

/// What `run` would decide for a job, without computing anything:
/// the level and its rationale, the memory it needs, the cost
/// estimate and the run id.
///
/// `spec` is a job document, as a `dict` or JSON text. A job the engine
/// refuses returns the failed result document `run` would return, with its
/// remediations, rather than raising.
#[pyfunction]
pub(crate) fn plan<'py>(py: Python<'py>, spec: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let text = document_text(py, spec)?;
    let spec = JobSpec::from_json(&text).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ctx = Ctx::new();
    match py.allow_threads(|| qemicore::workflow::plan_with_ctx(&ctx, &spec)) {
        Ok(plan) => to_py(py, &plan),
        Err(error @ qemicore::common::QError::Cancelled { .. }) => Err(raise(error)),
        Err(error) => to_py(
            py,
            &qemicore::workflow::guardrails::failed_document(&ctx, error, &spec),
        ),
    }
}

/// Finished calculations in a store or campaign file, as rows:
/// `query("runs.qdb", method="MP2", max_error="1 kcal/mol")`.
///
/// The filters are those of `qemicore query` and the served `query` tool;
/// an unknown filter raises `ValueError` rather than being ignored, and a
/// store that does not exist raises `FileNotFoundError` rather than being
/// created empty.
#[pyfunction]
#[pyo3(signature = (store, **filters))]
pub(crate) fn query<'py>(
    py: Python<'py>,
    store: PathBuf,
    filters: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let arguments: serde_json::Value = match filters {
        Some(filters) => {
            let text = document_text(py, filters.as_any())?;
            serde_json::from_str(&text).map_err(|e| PyValueError::new_err(e.to_string()))?
        }
        None => serde_json::json!({}),
    };
    existing(&store)?;
    let request = querying::request_from_arguments(&arguments)
        .map_err(|e| PyValueError::new_err(format!("query filters: {e}")))?;
    let rows = py
        .allow_threads(|| querying::query(&store, &request))
        .map_err(raise)?;
    to_py(py, &rows)
}

/// Explain a code, a stored run, or a result document.
///
/// - `explain("SCF_NO_CONV")`: what the code means and the ways through.
/// - `explain(run_id, store="runs.qdb")`: what was asked, what ran, why that
///   level, what was refused or warned, and the uncertainty with its
///   dominant term, from the store.
/// - `explain(result)`: the same for a result document in hand.
///
/// A code no catalogue holds, or a run id the store does not hold, raises
/// `KeyError`.
#[pyfunction]
#[pyo3(signature = (subject, store = None))]
pub(crate) fn explain<'py>(
    py: Python<'py>,
    subject: &Bound<'py, PyAny>,
    store: Option<PathBuf>,
) -> PyResult<Bound<'py, PyAny>> {
    let Ok(name) = subject.extract::<String>() else {
        let text = document_text(py, subject)?;
        let result =
            CalcResult::from_json(&text).map_err(|e| PyValueError::new_err(e.to_string()))?;
        return to_py(py, &explaining::explain_result(&result));
    };
    match store {
        Some(store) => match existing(&store).and_then(|()| {
            py.allow_threads(|| explaining::explain_run(&store, &name))
                .map_err(raise)
        })? {
            Some(explained) => to_py(py, &explained),
            None => Err(PyKeyError::new_err(format!(
                "no finished calculation with run id {name:?} in {}",
                store.display()
            ))),
        },
        None => match explaining::explain_code(&name) {
            Some(explained) => to_py(py, &explained),
            None => Err(PyKeyError::new_err(format!(
                "unknown code {name:?}; qemicore.error_codes() and capabilities() list them"
            ))),
        },
    }
}

/// A store that is there: the workflow's open creates a missing file, which
/// for a read is a typo turned into an empty database.
fn existing(store: &std::path::Path) -> PyResult<()> {
    if store.is_file() {
        Ok(())
    } else {
        Err(PyFileNotFoundError::new_err(format!(
            "no store at {}",
            store.display()
        )))
    }
}

/// The served surface's tool descriptions, as an MCP client receives them
/// from `tools/list` — for an agent framework that registers tools from a
/// description rather than from a server.
#[pyfunction]
pub(crate) fn tools(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    to_py(py, &qemicore::workflow::surface::tools())
}

/// The engine's unit constants (CODATA 2018), under their names in
/// `qemicore_common::units`, so a Python layer converting results — the ASE
/// calculator — divides by the same numbers the engine does rather than
/// carrying its own: Hartree to eV is `E / HARTREE_PER_EV`, Bohr to Angstrom
/// `r / BOHR_PER_ANGSTROM`, as `Energy` and `Length` convert.
#[pyfunction]
pub(crate) fn unit_constants(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("HARTREE_PER_EV", units::HARTREE_PER_EV)?;
    out.set_item("BOHR_PER_ANGSTROM", units::BOHR_PER_ANGSTROM)?;
    out.set_item("HARTREE_PER_KCAL_MOL", units::HARTREE_PER_KCAL_MOL)?;
    out.set_item("HARTREE_PER_KJ_MOL", units::HARTREE_PER_KJ_MOL)?;
    out.set_item("DEBYE_PER_AU_DIPOLE", units::DEBYE_PER_AU_DIPOLE)?;
    Ok(out)
}
