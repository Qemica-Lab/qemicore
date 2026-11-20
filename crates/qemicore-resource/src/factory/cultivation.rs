//! Magic-state cultivation as a factory model, from its published table.
//!
//! Gidney, Shutty and Jones, "Magic state cultivation: growing T states as
//! cheap as CNOT gates", arXiv:2409.17595 (2024), read in its arXiv v1 LaTeX
//! source. Cultivation grows one `T` state inside a surface-code patch:
//! injection, a cultivation stage that checks the state up to a target fault
//! distance `d1` while postselecting on every detector, and an escape stage
//! that grows it into a distance-`d2 = 15` matchable code. A shot that trips
//! a detector is discarded and the attempt restarted, so the cost of a kept
//! state is its attempts.
//!
//! # What the paper gives as numbers, and what only as plots
//!
//! The paper has no closed-form cost model. Its numbers are simulation
//! results, and only some are printed:
//!
//! - **Printed, and used.** The comparison table of its Figure 2
//!   (`fig:historical-comparison`): for each noise strength `p` and fault
//!   distance `d1`, the logical error rate and the discard rate, ungrown
//!   (escape omitted) and end to end (escaped into `d2 = 15`). [`TABLE`]
//!   holds its four rows of this paper, as printed: one or two significant
//!   figures. The end-to-end columns already include the paper's Assumption 1,
//!   that a `T` state's error is twice the simulated `S` state's.
//! - **Plotted only, and refused by name.** The expected qubit·rounds per
//!   kept state (its Figure 1 scatter and its survival-and-growth figure,
//!   `fig:cultivation-lifetime`), the curves of error against expected
//!   attempts at each `p` (`fig:end-to-end-error`), the circuit's qubit and
//!   round counts, and everything at a noise strength the table does not
//!   print. The arXiv source ships the data behind the plots; that is data a
//!   plot was drawn from, not a number the paper states, and it is not read.
//! - **Not simulated by the paper.** Consuming the state: the lattice surgery
//!   and Clifford correction of gate teleportation. The paper expects a full
//!   `T` gate to cost "around twice" the state and says it cannot be sure.
//!
//! So [`estimate`] reports what the table supports — the chosen `d1`, the
//! per-state error, the discard rate, the expected attempts and the modeled
//! failure `N_T · ε` — and states the refused quantities in its model line.
//! It never reports physical qubits or time for cultivation.

use qemicore_common::{QError, Result, ctx::Ctx};

use crate::Device;

/// Versioned name of this model.
pub const METHOD: &str = "cultivation-table/1";

/// The distance of the matchable code the escape stage ends in (§ Results).
pub const FINAL_DISTANCE: u32 = 15;

/// One row of the paper's comparison table, this paper's rows only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Row {
    /// Uniform depolarizing circuit-noise strength `p`.
    pub noise: f64,
    /// Target fault distance `d1` of the cultivation stage.
    pub fault_distance: u32,
    /// Logical error rate without the escape stage.
    pub ungrown_error: f64,
    /// Discard rate without the escape stage.
    pub ungrown_discard: f64,
    /// Logical error rate escaped into the `d2 = 15` code; `None` where the
    /// table prints N/A.
    pub end_to_end_error: Option<f64>,
    /// Discard rate escaped into the `d2 = 15` code; `None` where N/A.
    pub end_to_end_discard: Option<f64>,
}

/// The four "(This Paper)" rows of the comparison table, as printed.
pub const TABLE: [Row; 4] = [
    Row {
        noise: 1e-3,
        fault_distance: 3,
        ungrown_error: 6e-7,
        ungrown_discard: 0.35,
        end_to_end_error: Some(3e-6),
        end_to_end_discard: Some(0.80),
    },
    Row {
        noise: 1e-3,
        fault_distance: 5,
        ungrown_error: 6e-10,
        ungrown_discard: 0.85,
        end_to_end_error: Some(2e-9),
        end_to_end_discard: Some(0.99),
    },
    Row {
        noise: 5e-4,
        fault_distance: 5,
        ungrown_error: 2e-11,
        ungrown_discard: 0.65,
        end_to_end_error: Some(4e-11),
        end_to_end_discard: Some(0.90),
    },
    Row {
        noise: 1e-4,
        fault_distance: 5,
        ungrown_error: 6e-15,
        ungrown_discard: 0.20,
        end_to_end_error: None,
        end_to_end_discard: None,
    },
];

/// The quantities this model refuses, by name, with where the paper has them.
pub const REFUSED: [&str; 4] = [
    "expected qubit-rounds per kept state (plotted only: Figure 1 and fig:cultivation-lifetime)",
    "physical qubits and rounds per attempt (plotted only; the text says only 'hundreds of qubits')",
    "consuming the state by gate teleportation (not simulated by the paper)",
    "noise strengths and gap cutoffs between the printed rows (plotted only: fig:end-to-end-error)",
];

/// Controls of one cultivation estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Modeled failure target for all `T` states together, in `(0, 1)`.
    pub target_failure: f64,
    /// A fault distance to use instead of the smallest that meets the target.
    pub fault_distance: Option<u32>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            target_failure: 0.01,
            fault_distance: None,
        }
    }
}

/// What the table supports for one workload.
#[derive(Debug, Clone, PartialEq)]
pub struct Resources {
    /// The row used.
    pub row: Row,
    /// `T` states consumed.
    pub t_states: u64,
    /// End-to-end logical error per kept state, `ε`.
    pub t_state_error: f64,
    /// End-to-end discard rate per attempt.
    pub discard_rate: f64,
    /// Expected attempts per kept state, `1/(1 − discard)`.
    pub attempts_per_state: f64,
    /// Expected attempts for all states.
    pub expected_attempts: f64,
    /// Modeled failure, `N_T · ε`.
    pub magic_state_failure: f64,
    /// The requested target.
    pub target_failure: f64,
}

/// The outcome of one estimate.
#[derive(Debug, Clone, PartialEq)]
pub enum Estimate {
    /// A printed row meets the target.
    Estimated {
        /// The table's quantities for the workload.
        resources: Resources,
        /// The sources, assumptions and refusals.
        model: String,
    },
    /// No printed row at this noise meets the target.
    Unavailable {
        /// Why.
        reason: String,
        /// The sources, assumptions and refusals.
        model: String,
    },
}

/// Cultivate `t_states` states on `device` within `settings.target_failure`.
///
/// The device's error rate must be one the table prints with end-to-end
/// figures (`10⁻³` or `5·10⁻⁴`), compared exactly: the table is not
/// interpolated, because the curves between its rows are plots. Among that
/// noise's rows the smallest fault distance whose `N_T · ε` meets the target
/// is chosen, or the requested one. Its cycle time is not read: no time is
/// reported.
///
/// # Errors
/// [`QError::InvalidInput`] for a target outside `(0, 1)` or a noise that is
/// not a finite probability; [`QError::Unsupported`] for a noise strength the
/// table does not print end to end, naming the printed ones;
/// [`QError::Cancelled`] from `ctx`.
pub fn estimate(ctx: &Ctx, device: Device, t_states: u64, settings: Settings) -> Result<Estimate> {
    ctx.check_cancelled()?;
    let p = device.error_rate;
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(invalid("device", "requires a finite probability"));
    }
    let target = settings.target_failure;
    if !target.is_finite() || target <= 0.0 || target >= 1.0 {
        return Err(invalid("target_failure", "must be finite and in (0, 1)"));
    }
    let model = model(p, settings);
    #[expect(
        clippy::float_cmp,
        reason = "the table is keyed by its printed noise strengths, not interpolated"
    )]
    let rows: Vec<Row> = TABLE
        .into_iter()
        .filter(|row| row.noise == p && row.end_to_end_error.is_some())
        .filter(|row| {
            settings
                .fault_distance
                .is_none_or(|d| d == row.fault_distance)
        })
        .collect();
    if rows.is_empty() {
        return Err(QError::Unsupported {
            what: format!(
                "magic-state cultivation at noise {p:e}{}",
                settings
                    .fault_distance
                    .map_or_else(String::new, |d| format!(" and fault distance {d}"))
            ),
            hint: Some(
                "Gidney, Shutty and Jones (2024) print end-to-end error and discard rates only \
                 for p = 1e-3 (d1 = 3, 5) and p = 5e-4 (d1 = 5); every other point is a plot"
                    .into(),
            ),
        });
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "a state count enters a failure probability, not a count"
    )]
    let states = t_states as f64;
    for row in rows {
        let (Some(error), Some(discard)) = (row.end_to_end_error, row.end_to_end_discard) else {
            continue;
        };
        let failure = states * error;
        if failure > target {
            continue;
        }
        let attempts_per_state = 1.0 / (1.0 - discard);
        return Ok(Estimate::Estimated {
            resources: Resources {
                row,
                t_states,
                t_state_error: error,
                discard_rate: discard,
                attempts_per_state,
                expected_attempts: states * attempts_per_state,
                magic_state_failure: failure,
                target_failure: target,
            },
            model,
        });
    }
    Ok(Estimate::Unavailable {
        reason: format!(
            "no printed cultivation row at p = {p:e} keeps {t_states} T states within {target:e}"
        ),
        model,
    })
}

fn model(p: f64, settings: Settings) -> String {
    format!(
        "{METHOD}: magic-state cultivation, Gidney, Shutty and Jones (2024), arXiv:2409.17595, \
         comparison table (Figure 2), rows of this paper as printed (one or two figures). \
         Uniform depolarizing circuit noise p={p:e}; injection, cultivation to fault distance d1, \
         escape into a d2={FINAL_DISTANCE} matchable code; discarded attempts restarted. \
         Per-state error is the end-to-end rate, which already doubles the simulated S-state \
         rate (the paper's Assumption 1). Attempts per kept state = 1/(1 - discard). \
         Modeled failure = N_T * error; target={}; smallest printed d1 that meets it{}. \
         Not interpolated between printed rows. REFUSED (the paper gives these only as plots, \
         or not at all): {}. No physical qubits or time are reported for cultivation.",
        settings.target_failure,
        settings
            .fault_distance
            .map_or_else(String::new, |d| format!(" (d1={d} requested)")),
        REFUSED.join("; ")
    )
}

fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("factory.cultivation.{field}"),
        message: message.into(),
    }
}
