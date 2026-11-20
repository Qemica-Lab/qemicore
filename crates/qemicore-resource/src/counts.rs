//! Per-encoding logical counts: the ancilla split, a T-count, two labelled
//! T-depth figures, and the same counts under the Azure Quantum Resource
//! Estimator's key names.
//!
//! # What this is
//!
//! Exact integer arithmetic on three numbers an encoding row already has: its
//! Toffoli count, its logical qubits, and the system register. Nothing is
//! compiled and no circuit is inspected, so every figure here is a statement
//! about *counts*, and the two that are not what their name might suggest say
//! so in the name:
//!
//! - [`Info::t_depth_serial`] is the T-depth of one particular schedule — every
//!   Toffoli after the previous one, each by a gadget whose T gates sit in one
//!   layer. Any schedule of the same gadgets is at most that deep, so it is an
//!   upper figure. It is not the depth a compiler would reach.
//! - [`Info::width_layer_count`] is how few layers of register-disjoint
//!   Toffolis the register could hold. It is **not** a T-depth lower bound:
//!   CCZ gates commute, and gates that share a qubit can share a T layer once
//!   their controls are fanned out to ancillas. At the published FeMoCo single
//!   factorization it sits three orders of magnitude under the serial figure,
//!   which is the honest size of what counts alone can say.
//!
//! A compiled T-depth needs a compiler, and this crate has none.
//!
//! # What is transcribed, and from where
//!
//! The Azure-convention values follow Appendix D of Beverland *et al.*,
//! "Assessing requirements to scale to practical quantum advantage",
//! arXiv:2211.07629v1 (14 November 2022), read with the text open:
//!
//! - Eq. (D1): `Q = 2 Q_alg + ⌈√(8 Q_alg)⌉ + 1` tiles for `Q_alg` algorithm
//!   qubits. The paper's own worked examples — 100 → 230, 1318 → 2740,
//!   12581 → 25481 — are held by the tests.
//! - "each Toffoli requires three logical time steps" and Eq. (D3),
//!   `C_min = (M_meas + M_R + M_T) + ⌈A log₂(M_R/ε) + B⌉ D_R + 3 M_Tof`. The
//!   costings this crate transcribes count no measurements, so `3 M_Tof` is
//!   reported as a **lower bound** on `C_min`, never as `C_min`.
//! - "four T states are sufficient to implement Toffoli" and Eq. (D4),
//!   `M = ⌈A log₂(M_R/ε) + B⌉ M_R + 4 M_Tof + M_T`, which with no rotations
//!   and no T gates exported is `4 M_Tof` exactly.
//!
//! # What is declared rather than transcribed
//!
//! Two things, and the model string carried by every result repeats both.
//! That the four-T Toffoli gadget applies its T gates in a single layer
//! ([`T_LAYERS_PER_TOFFOLI`]) is stated from familiarity with Jones (2013),
//! not read from it during implementation. And the estimator's input key
//! names ([`AZURE_KEY_NAMES`]) are pinned to a named, dated release but were
//! not checked against it: no copy of that release is vendored and no
//! estimator was run. Both are constants here so that a reader with the
//! sources open can correct them in one place.

use qemicore_common::{
    QError, Result,
    schema::logical_counts::{Azure, AzureCounts, Info},
};

/// Convention identifier carried at the head of every model string.
pub const METHOD: &str = "logical-counts/1";

/// T gates per Toffoli under the declared gadget: the convention the factory
/// scenarios already use for `t_states`.
pub const T_PER_TOFFOLI: u64 = 4;

/// T layers per Toffoli under the declared gadget. A declared assumption.
pub const T_LAYERS_PER_TOFFOLI: u64 = 1;

/// Logical time steps per Toffoli in Beverland *et al.* Eq. (D3).
pub const STEPS_PER_TOFFOLI: u64 = 3;

/// The dated release the exported key names are pinned to.
pub const AZURE_KEY_NAMES: &str =
    "qsharp.estimator.LogicalCounts, qsharp Python package 1.0 (January 2024)";

/// Estimator input keys never written: no measurement count exists to export.
pub const AZURE_OMITTED: [&str; 1] = ["measurementCount"];

/// The logical counts of one encoding row.
///
/// `toffolis` and `logical_qubits` are the row's final totals; `system_qubits`
/// is one per spin orbital of the Hamiltonian the row encodes.
///
/// # Errors
/// [`QError::InvalidInput`] for an empty register, a register smaller than
/// the system register it must contain, or Toffolis on fewer than three
/// qubits. [`QError::Numeric`] when a product leaves the `u64` range: no
/// count is saturated.
pub fn analyze(toffolis: u64, logical_qubits: u64, system_qubits: u64) -> Result<Info> {
    if system_qubits == 0 {
        return Err(invalid(
            "system_qubits",
            "the system register holds at least one spin orbital",
        ));
    }
    let ancilla_qubits = logical_qubits.checked_sub(system_qubits).ok_or_else(|| {
        invalid(
            "logical_qubits",
            format!(
                "{logical_qubits} logical qubits cannot contain a {system_qubits}-qubit system register"
            ),
        )
    })?;
    if toffolis > 0 && logical_qubits < 3 {
        return Err(invalid(
            "logical_qubits",
            format!("a Toffoli acts on three distinct qubits; the register has {logical_qubits}"),
        ));
    }
    let t_count = toffolis
        .checked_mul(T_PER_TOFFOLI)
        .ok_or_else(|| overflow("the T count"))?;
    let t_depth_serial = toffolis
        .checked_mul(T_LAYERS_PER_TOFFOLI)
        .ok_or_else(|| overflow("the serial T-depth"))?;
    // Zero Toffolis need no layer, whatever the width.
    let width_layer_count = if toffolis == 0 {
        0
    } else {
        toffolis.div_ceil(logical_qubits / 3)
    };
    let logical_time_steps_lower = toffolis
        .checked_mul(STEPS_PER_TOFFOLI)
        .ok_or_else(|| overflow("the logical time-step bound"))?;
    Ok(Info {
        system_qubits,
        ancilla_qubits,
        logical_qubits,
        toffolis,
        t_count,
        t_depth_serial,
        width_layer_count,
        azure: Azure {
            counts: AzureCounts {
                num_qubits: logical_qubits,
                t_count: 0,
                rotation_count: 0,
                rotation_depth: 0,
                ccz_count: toffolis,
                ccix_count: 0,
            },
            omitted: AZURE_OMITTED.iter().map(|key| (*key).to_string()).collect(),
            key_names: AZURE_KEY_NAMES.to_string(),
            layout_qubits: layout_qubits(logical_qubits)?,
            logical_time_steps_lower,
            // Eq. (D4) with nothing but Toffolis is the native T count.
            t_states: t_count,
        },
        model: model(),
    })
}

/// Tiles of the layout Beverland *et al.* assume, Eq. (D1):
/// `2 Q_alg + ⌈√(8 Q_alg)⌉ + 1`, by exact integer square root.
///
/// # Errors
/// [`QError::InvalidInput`] for an empty register; [`QError::Numeric`] when
/// the tile count leaves the `u64` range.
pub fn layout_qubits(algorithm_qubits: u64) -> Result<u64> {
    if algorithm_qubits == 0 {
        return Err(invalid(
            "logical_qubits",
            "the layout formula needs at least one algorithm qubit",
        ));
    }
    // Below 2^67, so nothing here can overflow before the final narrowing.
    let q = u128::from(algorithm_qubits);
    let tiles = 2 * q + ceil_sqrt(8 * q) + 1;
    u64::try_from(tiles).map_err(|_| overflow("the layout qubit count"))
}

/// Smallest integer whose square is at least `n`, for `n` below `2^126`.
fn ceil_sqrt(n: u128) -> u128 {
    let floor = n.isqrt();
    if floor * floor == n { floor } else { floor + 1 }
}

fn model() -> String {
    format!(
        "{METHOD}: exact integer bookkeeping over this row's final Toffoli and logical-qubit counts; no circuit is compiled or inspected. \
        ancilla_qubits = logical_qubits - system_qubits, with one system qubit per spin orbital. \
        t_count = {T_PER_TOFFOLI} x toffolis: the four-T Toffoli gadget of Jones (2013), https://arxiv.org/abs/1212.5069, the convention the factory scenarios use; that gadget's own ancilla is outside logical_qubits. \
        t_depth_serial = {T_LAYERS_PER_TOFFOLI} x toffolis: every Toffoli after the previous one, each gadget applying its T gates in one layer (a declared assumption, not transcribed with the source open). An upper figure for schedules of that gadget; NOT a compiled or minimal T-depth. \
        width_layer_count = ceil(toffolis / floor(logical_qubits / 3)): the fewest layers of register-disjoint Toffolis the width allows. A width count, NOT a T-depth lower bound: commuting gates that share a qubit can share a T layer given fan-out ancillas. \
        azure.counts uses the key names of {AZURE_KEY_NAMES}; the names were not checked against that release or a running estimator, and a later release may differ. \
        numQubits = logical_qubits and cczCount = toffolis. tCount, rotationCount, rotationDepth and ccixCount are zero because the transcribed costings charge every rotation in Toffolis and report no separate T-gate, rotation or CCiX count. \
        measurementCount is omitted, not zero: those costings do not count measurements. \
        Beverland et al. (2022), https://arxiv.org/abs/2211.07629v1, Appendix D: azure.layout_qubits = 2Q + ceil(sqrt(8Q)) + 1 with Q = numQubits, Eq. (D1); azure.t_states = {T_PER_TOFFOLI} x cczCount, Eq. (D4) with no rotations or T gates; \
        azure.logical_time_steps_lower = {STEPS_PER_TOFFOLI} x cczCount, a LOWER bound on Eq. (D3)'s minimum logical time steps because its measurement term is not counted here. \
        No Azure Quantum Resource Estimator run was made or compared. Its physical qubits, factories, runtime and rQOPS are not produced, and nothing here enters an energy budget."
    )
}

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("counts.{field}"),
        message: message.into(),
    }
}

fn overflow(what: &str) -> QError {
    QError::Numeric {
        operation: "logical counts".into(),
        message: format!("{what} exceeds the u64 range; no saturated count is reported"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ceiling_root_is_exact_at_and_beside_every_small_square() {
        assert_eq!(ceil_sqrt(0), 0);
        for root in 1_u128..=4096 {
            let square = root * root;
            assert_eq!(ceil_sqrt(square), root);
            assert_eq!(ceil_sqrt(square - 1), if root == 1 { 0 } else { root });
            assert_eq!(ceil_sqrt(square + 1), root + 1);
        }
    }

    #[test]
    fn the_ceiling_root_is_exact_beyond_the_f64_integer_range() {
        // Squares of roots near 2^34, where an f64 square root of the 67-bit
        // argument could round across the integer.
        for root in [(1_u128 << 34) - 1, 1 << 34, (1 << 34) + 1, 12_884_901_887] {
            let square = root * root;
            assert_eq!(ceil_sqrt(square), root);
            assert_eq!(ceil_sqrt(square - 1), root);
            assert_eq!(ceil_sqrt(square + 1), root + 1);
        }
    }
}
