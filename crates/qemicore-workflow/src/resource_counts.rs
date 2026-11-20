//! Opt-in logical counts over the final selected encoding rows.
//!
//! Attached last in each builder, after allocation, enclosure and uniform
//! preparation have settled a row's Toffoli and qubit totals, so the counts
//! describe the row that is reported rather than a candidate it replaced.
use qemicore_common::{
    QError, Result,
    schema::{
        job::{EncodingSpec, JobSpec},
        result::EncodingInfo,
    },
};
use qemicore_resource::counts;

const FIELD: &str = "task.encoding.logical_counts";

/// Only an explicit `true` asks; `false` is the omission spelled out.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task.encoding.as_ref().is_some_and(wanted)
}

fn wanted(controls: &EncodingSpec) -> bool {
    controls.logical_counts == Some(true)
}

/// A route that does not attach the counts refuses the request instead of
/// accepting a control that would change the identity and nothing else.
/// Paired ECP and X2C call this; every other resource route attaches.
pub(crate) fn refuse(controls: &EncodingSpec, route: &str) -> Result<()> {
    if wanted(controls) {
        return Err(QError::InvalidInput {
            field: FIELD.into(),
            message: format!(
                "logical counts are not integrated on {route} resource rows; remove the control"
            ),
        });
    }
    Ok(())
}

pub(crate) fn attach(rows: &mut [EncodingInfo], system_qubits: u64, enabled: bool) -> Result<()> {
    if !enabled {
        return Ok(());
    }
    for row in rows {
        row.logical_counts =
            Some(counts::analyze(row.toffolis, row.logical_qubits, system_qubits).map_err(scoped)?);
    }
    Ok(())
}

/// [`attach`] for a builder that holds its rows by value.
pub(crate) fn attached(
    mut rows: Vec<EncodingInfo>,
    system_qubits: u64,
    settings: Option<&crate::settings::EncodingSettings>,
) -> Result<Vec<EncodingInfo>> {
    attach(
        &mut rows,
        system_qubits,
        settings.is_some_and(|s| s.logical_counts),
    )?;
    Ok(rows)
}

// The native field names its own argument; a job sees the row it came from.
fn scoped(error: QError) -> QError {
    match error {
        QError::InvalidInput { field, message } => QError::InvalidInput {
            field: format!(
                "resource.encodings[].logical_counts.{}",
                field.strip_prefix("counts.").unwrap_or(&field)
            ),
            message,
        },
        other => other,
    }
}

/// Recompute from the stored row rather than trust the stored block: the
/// arithmetic is a handful of integer operations, so the guard is the model.
/// This does not re-derive the row's own Toffoli and qubit counts; the
/// neighbouring guards and a cache audit cover those.
pub(crate) fn current(row: &EncodingInfo, system_qubits: u64, spec: &JobSpec) -> bool {
    if !requested(spec) {
        return row.logical_counts.is_none();
    }
    let Some(recorded) = &row.logical_counts else {
        return false;
    };
    counts::analyze(row.toffolis, row.logical_qubits, system_qubits)
        .is_ok_and(|expected| *recorded == expected)
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": FIELD, "default": false,
        "path": "resource.encodings[].logical_counts",
        "model": counts::METHOD,
        "applies_to": ["single-factorization", "double-factorization", "tensor-hypercontraction"],
        "routes": {"ordinary": true, "retained_interaction": true, "enclosed_active_space": true, "ecp": false, "x2c": false},
        "refused_at": FIELD,
        "unsupported_route_policy": "explicit refusal of `true` by name; `false` is the omission on every route; the control is never accepted and ignored",
        "overflow_policy": "NUMERIC refusal of the whole job, raised after the rows are costed",
        "ancilla_split": "logical_qubits - system_qubits, one system qubit per spin orbital",
        "t_count": {"t_per_toffoli": counts::T_PER_TOFFOLI, "gadget": "four-T Toffoli, the factory scenarios' convention"},
        "t_depth": {
            "compiled": false,
            "serial": "t_depth_serial: every Toffoli in sequence, one T layer each; an upper figure for that gadget",
            "t_layers_per_toffoli": counts::T_LAYERS_PER_TOFFOLI,
            "lower_bound": false,
            "width_layer_count": "register-disjoint Toffoli layers the width allows; a width count, not a T-depth bound"
        },
        "azure": {
            "path": "resource.encodings[].logical_counts.azure",
            "key_names": counts::AZURE_KEY_NAMES,
            "key_names_verified_against_release": false,
            "keys": ["numQubits", "tCount", "rotationCount", "rotationDepth", "cczCount", "ccixCount"],
            "omitted_keys": counts::AZURE_OMITTED,
            "derived": {
                "layout_qubits": "2Q + ceil(sqrt(8Q)) + 1, Beverland et al. arXiv:2211.07629v1 Eq. (D1)",
                "t_states": "4 x cczCount, Eq. (D4) without rotations or T gates",
                "logical_time_steps_lower": "3 x cczCount, a lower bound on Eq. (D3): measurements are not counted"
            },
            "steps_per_toffoli": counts::STEPS_PER_TOFFOLI,
            "estimator_run": false,
            "estimator_compared": false
        },
        "arithmetic": "checked u64; overflow is a NUMERIC refusal, never a saturated count",
        "identity_when_omitted": "unchanged",
        "cache_policy": "recomputed from the stored row and compared exactly before reuse",
        "energy_budget_term": false,
        "external_runtime": false
    })
}
