use crate::schema::heterogeneous_optimization::{Info, Outcome};
use std::fmt::Write as _;

pub(super) fn render(out: &mut String, encoding: &str, factory: &Info) {
    let _ = writeln!(
        out,
        "\n### {encoding}: heterogeneous optimized factory scenario\n"
    );
    let _ = writeln!(
        out,
        "Method: `{}`. Objective: `{:?}`. `{}` complete candidates; `{}` Pareto representatives.\n",
        factory.method,
        factory.controls.objective,
        factory.candidates.len(),
        factory.frontier.len()
    );
    if let Some((index, row)) = factory
        .selected
        .and_then(|i| factory.candidates.get(i).map(|r| (i, r)))
        && let Outcome::Feasible { resources } = &row.outcome
    {
        let _ = writeln!(
            out,
            "Selected candidate `{index}`: data distance `{}`; `{}` physical qubits; upper expected runtime `{:.6e}` s, not a deadline.\n",
            row.data_distance, resources.total_qubits, resources.expected_seconds.upper
        );
        out.push_str("Requested lane assignments (zero workload activates no lanes):\n\n| Lane | Distance | Levels | States per barrier |\n|---|---|---|---|\n");
        for (i, lane) in row.lanes.iter().enumerate() {
            let _ = writeln!(
                out,
                "| `{i}` | `{}` | `{}` | `{}` |",
                lane.distance, lane.levels, lane.states
            );
        }
        out.push('\n');
    } else {
        out.push_str(
            "No feasible heterogeneous factory candidate in the complete family and caps.\n\n",
        );
    }
    let _ = writeln!(
        out,
        "{}\n\nFailed-target costs, complete lane profiles and all outcomes remain in the structured result. Transfer/code conversion, routing and pipelining are unmodeled, not free or validated.\n",
        factory.convention
    );
}
