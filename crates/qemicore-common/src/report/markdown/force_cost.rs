//! The quantum-force cost of a resource estimate: a view of
//! [`ForceCostInfo`] and of nothing else.
//!
//! The count leads and its exclusions follow in the same paragraph, because
//! a number of state preparations read without what it leaves out is read as
//! the cost of a force.

use std::fmt::Write as _;

use crate::schema::result::ForceCostInfo;

/// The section a resource report carries for `task.force_cost`.
pub(super) fn render(out: &mut String, block: &ForceCostInfo) {
    out.push_str("\n### Quantum-force cost model\n\n");
    let _ = writeln!(
        out,
        "A Hellmann–Feynman force over the `{}` active orbitals, every one of its `{}` \
         components within `ε_F = {:.1e}` Ha/bohr with probability `1 − {}`: **`{}` state \
         preparations** ({}, `{}`; {}).",
        block.orbitals,
        block.components.len(),
        block.tolerance,
        block.failure_probability,
        block.state_preparations,
        block.estimator,
        block.confidence,
        block.rule
    );
    let _ = writeln!(
        out,
        "\nLargest component: `{}` two-particle density-matrix elements read, `λ = {:.4}` \
         Ha/bohr; `{}` distinct Pauli strings over all components{}.",
        block.rdm_terms,
        block.one_norm,
        block.distinct_strings,
        block
            .settings
            .map_or_else(String::new, |n| format!(", `{n}` measurement settings"))
    );
    out.push_str("\n| | state preparations | walk-operator queries |\n|---|---|---|\n");
    let _ = writeln!(
        out,
        "| one force (one geometry step) | `{}` | `{:.3e}` |",
        block.preparations_per_geometry_step, block.queries_per_force
    );
    let _ = writeln!(
        out,
        "| an optimisation of `{}` steps | `{}` | `{:.3e}` |",
        block.optimization_steps,
        block.preparations_per_optimization,
        block.queries_per_optimization
    );
    let _ = writeln!(out, "\n{}", block.arithmetic);
    let _ = writeln!(out, "\nIncluded: {}", block.included);
    let _ = writeln!(out, "\nNot included: {}", block.excluded);
}
