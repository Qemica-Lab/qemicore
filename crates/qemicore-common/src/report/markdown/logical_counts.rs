use crate::schema::logical_counts::Info;
use std::fmt::Write as _;

pub(super) fn render(out: &mut String, encoding: &str, counts: &Info) {
    let _ = writeln!(out, "\n### {encoding} logical counts\n");
    let _ = writeln!(
        out,
        "Counts only; no circuit was compiled. Logical qubits `{}` = system `{}` + ancilla `{}`. Toffolis `{}`; T count `{}`.\n",
        counts.logical_qubits,
        counts.system_qubits,
        counts.ancilla_qubits,
        counts.toffolis,
        counts.t_count
    );
    let _ = writeln!(
        out,
        "Serial T-depth `{}`: an upper figure for the declared gadget, not a compiled or minimal T-depth. Width layer count `{}`: a width count, not a T-depth lower bound.\n",
        counts.t_depth_serial, counts.width_layer_count
    );
    let a = &counts.azure;
    let _ = writeln!(
        out,
        "Azure Quantum Resource Estimator naming (`{}`; no estimator was run):\n\n| Key | Value |\n|---|---|\n| `numQubits` | `{}` |\n| `tCount` | `{}` |\n| `rotationCount` | `{}` |\n| `rotationDepth` | `{}` |\n| `cczCount` | `{}` |\n| `ccixCount` | `{}` |\n",
        a.key_names,
        a.counts.num_qubits,
        a.counts.t_count,
        a.counts.rotation_count,
        a.counts.rotation_depth,
        a.counts.ccz_count,
        a.counts.ccix_count
    );
    let _ = writeln!(
        out,
        "Not exported, rather than written as zero: `{}`. Layout qubits `{}`; T states `{}`; logical time steps at least `{}`, a lower bound because measurements are not counted.\n\n{}\n",
        a.omitted.join("`, `"),
        a.layout_qubits,
        a.t_states,
        a.logical_time_steps_lower,
        counts.model
    );
}
