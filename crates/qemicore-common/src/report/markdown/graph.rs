//! The report of a workflow graph: a view of [`GraphResult`] and of nothing
//! else.
//!
//! Steps first, because every number below them is derived from runs that
//! table names; then the network's answers and the barrier workflow's
//! report, each interval beside the value it belongs to and each withheld
//! answer beside the reason.

use std::fmt::Write as _;

use crate::schema::graph::{
    BarrierBudget, BarrierResult, GraphPlan, GraphResult, NetworkResult, QuantumBarrier,
    StepStatus, VibronicAnalysis, VibronicResult,
};
use crate::schema::result::{AnswerValue, Status};
use crate::units::Energy;

fn kcal(hartree: f64) -> f64 {
    Energy::hartree(hartree).as_kcal_per_mol()
}

fn status_word(status: StepStatus) -> &'static str {
    match status {
        StepStatus::Ok => "ok",
        StepStatus::Warn => "warn",
        StepStatus::Fail => "fail",
        StepStatus::Blocked => "blocked",
    }
}

/// An energy with its interval, in kcal/mol.
fn energy(value: &AnswerValue) -> String {
    if value.minus.is_finite() && value.plus.is_finite() {
        format!(
            "`{:.3}` (−`{:.3}` / +`{:.3}`)",
            kcal(value.value),
            kcal(value.minus),
            kcal(value.plus)
        )
    } else {
        format!("`{:.3}` (interval not estimated)", kcal(value.value))
    }
}

/// A constant with its interval, in its own units.
fn constant(value: &AnswerValue) -> String {
    if value.minus.is_finite() && value.plus.is_finite() {
        format!(
            "`{:.4e}` (−`{:.2e}` / +`{:.2e}`) {}",
            value.value, value.minus, value.plus, value.units
        )
    } else {
        format!(
            "`{:.4e}` (interval not estimated) {}",
            value.value, value.units
        )
    }
}

fn render_steps(out: &mut String, result: &GraphResult) {
    out.push_str("## Steps\n\n");
    out.push_str("| step | property | status | run id | from store | reads |\n");
    out.push_str("|---|---|---|---|---|---|\n");
    for step in &result.steps {
        let status = if step.status == StepStatus::Blocked {
            format!("blocked by {}", step.blocked_by.join(", "))
        } else {
            status_word(step.status).to_owned()
        };
        let _ = writeln!(
            out,
            "| `{}` | {} | {} | {} | {} | {} |",
            step.name,
            step.prop,
            status,
            step.run_id
                .as_deref()
                .map_or_else(|| "—".to_owned(), |id| format!("`{id}`")),
            if step.cached { "yes" } else { "no" },
            if step.depends_on.is_empty() {
                "—".to_owned()
            } else {
                step.depends_on.join(", ")
            }
        );
    }
    for step in &result.steps {
        if let Some(error) = &step.error {
            let _ = writeln!(
                out,
                "\n`{}` failed: `{}` — {error}",
                step.name,
                error.code()
            );
        }
    }
    out.push('\n');
}

fn render_network(out: &mut String, network: &NetworkResult) {
    out.push_str("## Reaction network\n\n");
    let _ = writeln!(out, "{}\n", network.sharing.rule);
    for source in &network.sharing.sources {
        let _ = writeln!(
            out,
            "- `{}` is one source for {}: {}",
            source.id,
            source.species.join(", "),
            source.justification
        );
    }
    out.push_str("\n| species | level | E / Ha | H / Ha | G / Ha |\n|---|---|---|---|---|\n");
    for species in &network.species {
        let _ = writeln!(
            out,
            "| {}{} | {} | `{:.8}` | `{:.8}` | `{:.8}` |",
            species.name,
            if species.saddle { " (saddle)" } else { "" },
            species.level,
            species.electronic_energy,
            species.enthalpy,
            species.gibbs
        );
    }
    out.push_str("\nEnergies in kcal/mol, each with its interval.\n\n");
    out.push_str("| reaction | ΔE | ΔH° | ΔG° | K | k(T) |\n|---|---|---|---|---|---|\n");
    for reaction in &network.reactions {
        match &reaction.thermodynamics {
            Some(found) => {
                let _ = writeln!(
                    out,
                    "| {}: {} | {} | {} | {} | {} | {} |",
                    reaction.name,
                    reaction.equation,
                    energy(&found.energy),
                    energy(&found.enthalpy),
                    energy(&found.free_energy),
                    constant(&found.constant),
                    reaction
                        .rate
                        .as_ref()
                        .map_or_else(|| "—".to_owned(), |rate| constant(&rate.constant))
                );
            }
            None => {
                let _ = writeln!(
                    out,
                    "| {}: {} | not computed: blocked by {} | | | | |",
                    reaction.name,
                    reaction.equation,
                    reaction.blocked_by.join(", ")
                );
            }
        }
    }
    render_network_checks(out, network);
    out.push('\n');
}

/// The cycles, the mechanisms and the verdict of a network.
fn render_network_checks(out: &mut String, network: &NetworkResult) {
    for cycle in &network.cycles {
        if cycle.blocked_by.is_empty() {
            let _ = writeln!(
                out,
                "\nCycle `{}` ({}): ΣΔG° = {} kcal/mol with shared sources entered once, {} \
                 with every leg independent; it {}.",
                cycle.name,
                cycle.reactions.join(", "),
                energy(&cycle.free_energy),
                energy(&cycle.independent),
                if cycle.closes {
                    "closes within its interval"
                } else {
                    "does NOT close within its interval"
                }
            );
        } else {
            let _ = writeln!(
                out,
                "\nCycle `{}` was not evaluated: blocked by {}.",
                cycle.name,
                cycle.blocked_by.join(", ")
            );
        }
    }
    for mechanism in &network.mechanisms {
        match &mechanism.rate_limiting {
            Some(found) => {
                let _ = writeln!(
                    out,
                    "\nMechanism `{}`: the rate-limiting step is `{}` (saddle {} above {}), a \
                     span of {} kcal/mol; {}. {}",
                    mechanism.name,
                    found.limiting.reaction,
                    found.limiting.saddle,
                    found.limiting.resting_state,
                    energy(&found.limiting.span),
                    if found.decided {
                        "the error budget separates it from the next"
                    } else {
                        "the error budget does NOT separate it from the next"
                    },
                    found.rule
                );
            }
            None => {
                let _ = writeln!(
                    out,
                    "\nMechanism `{}` was not evaluated: blocked by {}.",
                    mechanism.name,
                    mechanism.blocked_by.join(", ")
                );
            }
        }
    }
    let verdict = &network.verdict;
    if verdict.targets > 0 {
        let _ = writeln!(
            out,
            "\n**Verdict.** {} of {} target(s) met.",
            verdict.targets - verdict.unmet.len(),
            verdict.targets
        );
        for unmet in &verdict.unmet {
            let _ = writeln!(
                out,
                "- `{}` on {} of `{}`: {}",
                unmet.requested, unmet.quantity, unmet.reaction, unmet.action
            );
        }
    }
}

fn render_budget(out: &mut String, label: &str, budget: &BarrierBudget) {
    let _ = writeln!(
        out,
        "\n**{label}** — estimated sources reach −`{:.3e}` / +`{:.3e}` Ha (−`{:.3e}` / \
         +`{:.3e}` with every source independent). {}",
        budget.minus,
        budget.plus,
        budget.uncorrelated_minus,
        budget.uncorrelated_plus,
        budget.statement
    );
    out.push_str("\n| source | basis | entered as | lower / Ha | upper / Ha | evidence |\n");
    out.push_str("|---|---|---|---|---|---|\n");
    for term in &budget.terms {
        let _ = writeln!(
            out,
            "| `{}` | {} | {} | `{:.3e}` | `{:.3e}` | {} |",
            term.id,
            term.basis.tag(),
            term.sharing,
            term.at_lower,
            term.at_upper,
            term.evidence
        );
    }
    if !budget.omitted.is_empty() {
        let _ = writeln!(out, "\nNot estimated: {}.", budget.omitted.join("; "));
    }
}

fn render_quantum(out: &mut String, quantum: &QuantumBarrier) {
    out.push_str("### Quantum single points\n\n");
    let space = &quantum.active_space;
    let _ = writeln!(
        out,
        "One active space at all three structures: `{}` electrons in `{}` orbitals by \
         `{}`, in {}{}. {}",
        space.electrons,
        space.orbitals,
        space.selection,
        quantum.basis,
        quantum
            .cholesky_threshold
            .map_or_else(String::new, |t| format!(", factorized at `{t:.1e}`")),
        space.rule
    );
    for overlap in &space.overlaps {
        let _ = writeln!(
            out,
            "- {} against {}: smallest singular value `{:.4}` (threshold `{:.4}`) — {}",
            overlap.from,
            overlap.to,
            overlap.smallest,
            space.threshold,
            if overlap.corresponds {
                "the same space"
            } else {
                "the character of the space CHANGES"
            }
        );
    }
    out.push_str(
        "\n| structure | run id | qubits | λ / Ha | queries | physical qubits | runtime / s |\n",
    );
    out.push_str("|---|---|---|---|---|---|---|\n");
    for point in &quantum.points {
        let _ = writeln!(
            out,
            "| {} | `{}` | `{}` | `{:.4}` | `{:.3e}` | `{}` | `{:.3e}` |",
            point.role,
            point.run_id,
            point.system_qubits,
            point.lambda,
            point.queries,
            point.physical_qubits,
            point.seconds
        );
        for encoding in &point.encodings {
            let _ = writeln!(
                out,
                "| ↳ {} | | `{}` logical | | `{}` Toffolis | `{}` | `{:.3e}` |",
                encoding.encoding,
                encoding.logical_qubits,
                encoding.toffolis,
                encoding.physical_qubits,
                encoding.seconds
            );
        }
    }
    render_quantum_differences(out, quantum);
    out.push('\n');
}

/// The budgets, the resource totals and the force costs of a quantum barrier.
fn render_quantum_differences(out: &mut String, quantum: &QuantumBarrier) {
    for difference in &quantum.differences {
        render_budget(
            out,
            &format!(
                "{} ({} − {})",
                difference.label, difference.upper, difference.lower
            ),
            &difference.budget,
        );
        let resources = &difference.resources;
        let _ = writeln!(
            out,
            "\nIt requires `{}` phase estimations: `{}` system qubits, `{}` physical data \
             qubits, `{:.3e}` queries, `{:.3e}` s{}. {}",
            resources.estimations,
            resources.system_qubits,
            resources.physical_qubits,
            resources.queries,
            resources.seconds,
            resources
                .toffolis
                .iter()
                .fold(String::new(), |mut text, (name, count)| {
                    let _ = write!(text, ", `{count}` Toffolis ({name})");
                    text
                }),
            resources.rule
        );
    }
    for point in &quantum.points {
        if let Some(force) = &point.force_cost {
            let _ = writeln!(
                out,
                "\nA quantum force at the {}: `{}` state preparations for `ε_F = {:.1e}` \
                 Ha/bohr ({}, `{}`); `{}` for an optimisation of `{}` steps. Not included: {}",
                point.role,
                force.state_preparations,
                force.tolerance,
                force.estimator,
                force.confidence,
                force.preparations_per_optimization,
                force.optimization_steps,
                force.excluded
            );
        }
    }
}

fn render_barrier(out: &mut String, barrier: &BarrierResult) {
    out.push_str("## Barrier\n\n");
    if let Some(reason) = &barrier.withheld {
        let _ = writeln!(out, "**Not reported.** {reason}\n");
    }
    if let Some(connection) = &barrier.connection {
        let _ = writeln!(out, "{}\n", connection.statement);
        for end in &connection.ends {
            let _ = writeln!(
                out,
                "- {} end, relaxed (`{}`): `{:.4}` bohr from the reactant, `{:.4}` from the \
                 product — {}",
                end.direction,
                end.step,
                end.deviation_from_reactant,
                end.deviation_from_product,
                end.matches
                    .as_deref()
                    .map_or_else(|| "neither".to_owned(), |role| format!("the {role}"))
            );
        }
        out.push('\n');
    }
    if !barrier.classical.is_empty() {
        out.push_str("### Classical barrier\n\nElectronic energies, in kcal/mol.\n\n");
        out.push_str("| level | forward barrier | reverse barrier | reaction energy |\n");
        out.push_str("|---|---|---|---|\n");
        for profile in &barrier.classical {
            let _ = writeln!(
                out,
                "| {} ({}) | {} | {} | {} |",
                profile.name,
                profile.level,
                energy(&profile.forward_barrier),
                energy(&profile.reverse_barrier),
                energy(&profile.reaction_energy)
            );
        }
        out.push('\n');
    }
    if let Some(quantum) = &barrier.quantum {
        render_quantum(out, quantum);
    }
    if let Some(reason) = &barrier.quantum_withheld {
        let _ = writeln!(out, "**The quantum estimate is not reported.** {reason}\n");
    }
}

/// Most lines of a progression the report lists; the JSON holds them all.
const LISTED_LINES: usize = 24;

fn render_progression(out: &mut String, analysis: &VibronicAnalysis) {
    let origin = &analysis.origin;
    let _ = writeln!(
        out,
        "0–0 energy: electronic `{:.6}` eV (`{:.8}` Eh); with the harmonic zero-point change \
         (`{:.6}` Eh) `{:.6}` eV, `{:.1}` cm⁻¹.\n",
        origin.electronic_ev,
        origin.electronic,
        origin.zero_point_change,
        origin.zero_zero_ev,
        origin.zero_zero_cm1
    );
    let _ = writeln!(
        out,
        "Reorganisation energy `{:.1}` cm⁻¹ on the final surface, `{:.1}` cm⁻¹ on the initial; \
         `max |JJᵀ − 1|` = `{:.2e}` (ceiling `{:.2e}`); Eckart residual `{:.2e}`, unprojected \
         displacement `{:.2e}`.\n",
        analysis.reorganisation_final_cm1,
        analysis.reorganisation_initial_cm1,
        analysis.orthogonality_defect,
        analysis.max_orthogonality_defect,
        analysis.eckart_residual,
        analysis.unprojected_displacement
    );
    out.push_str("| final mode | d (dimensionless) | Huang–Rhys S |\n|---|---|---|\n");
    for (mode, (d, s)) in analysis
        .dimensionless_displacement
        .iter()
        .zip(&analysis.huang_rhys)
        .enumerate()
    {
        let _ = writeln!(out, "| {} | `{d:.5}` | `{s:.5}` |", mode + 1);
    }
    let _ = writeln!(
        out,
        "\nFranck–Condon factors from the vibrationless initial level: `{}` final levels with at \
         most `{}` quanta, holding `{:.6}` of the band; ⟨0′|0⟩ = `{:.6}`. The strongest lines:\n",
        analysis.progression.len(),
        analysis.max_quanta,
        analysis.captured,
        analysis.overlap_00
    );
    let mut strongest: Vec<_> = analysis.progression.iter().collect();
    strongest.sort_by(|a, b| b.factor.total_cmp(&a.factor));
    strongest.truncate(LISTED_LINES);
    strongest.sort_by(|a, b| a.offset_cm1.total_cmp(&b.offset_cm1));
    out.push_str("| quanta | offset / cm⁻¹ | position / eV | factor |\n|---|---|---|---|\n");
    for line in strongest {
        let quanta: Vec<String> = line.quanta.iter().map(ToString::to_string).collect();
        let _ = writeln!(
            out,
            "| ({}) | `{:.1}` | `{:.5}` | `{:.6}` |",
            quanta.join(", "),
            line.offset_cm1,
            line.position_ev,
            line.factor
        );
    }
    if let Some(envelope) = &analysis.envelope {
        let _ = writeln!(
            out,
            "\nA broadened envelope of `{}` points is in the JSON. {}",
            envelope.intensity.len(),
            envelope.label
        );
    }
    let _ = writeln!(
        out,
        "\nNot in the profile: {}.",
        analysis.omitted.join("; ")
    );
}

fn render_vibronic(out: &mut String, vibronic: &VibronicResult) {
    out.push_str("## Vibronic band\n\n");
    if let Some(reason) = &vibronic.withheld {
        let _ = writeln!(out, "**Not reported.** {reason}\n");
    }
    if !vibronic.states.is_empty() {
        out.push_str("| state | charge | mult | level | E / Eh | ZPE / Eh | imaginary | wavenumbers / cm⁻¹ |\n");
        out.push_str("|---|---|---|---|---|---|---|---|\n");
        for state in &vibronic.states {
            let wavenumbers: Vec<String> = state
                .wavenumbers
                .iter()
                .map(|w| format!("{w:.1}"))
                .collect();
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | `{:.8}` | `{:.6}` | {} | {} |",
                state.role,
                state.charge,
                state.mult,
                state.level,
                state.energy,
                state.zero_point_energy,
                state.imaginary_modes,
                wavenumbers.join(", ")
            );
        }
        out.push('\n');
    }
    if let Some(analysis) = &vibronic.analysis {
        render_progression(out, analysis);
    }
    if let Some(quantum) = &vibronic.quantum {
        super::quantum_solvers::vibronic(out, quantum);
    }
    for warning in &vibronic.warnings {
        let _ = writeln!(out, "\n**{}** — {}", warning.code, warning.message);
    }
    out.push('\n');
}

/// Render a graph result as Markdown.
#[must_use]
pub fn render(result: &GraphResult) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Workflow graph `{}`\n", result.graph_id);
    let _ = writeln!(
        out,
        "Status **{}**: `{}` step(s), `{}` served from the store, `{}` computed; engine `{}`.\n",
        match result.status {
            Status::Ok => "ok",
            Status::Warn => "warn",
            Status::Fail => "fail",
        },
        result.steps.len(),
        result.cache_hits,
        result.executed,
        result.engine_version
    );
    render_steps(&mut out, result);
    if let Some(barrier) = &result.barrier {
        render_barrier(&mut out, barrier);
    }
    if let Some(network) = &result.network {
        render_network(&mut out, network);
    }
    if let Some(vibronic) = &result.vibronic {
        render_vibronic(&mut out, vibronic);
    }
    out
}

/// Render a graph plan as Markdown.
#[must_use]
pub fn render_plan(plan: &GraphPlan) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Plan of workflow graph `{}`\n", plan.graph_id);
    out.push_str("| step | property | reads | level | memory / bytes | predicted / s |\n");
    out.push_str("|---|---|---|---|---|---|\n");
    for step in &plan.steps {
        let cost = match (&step.cost, &step.unpriced) {
            (Some(crate::schema::plan::CostEstimate::Predicted { seconds, .. }), _) => {
                format!(
                    "`{seconds:.3e}`{}",
                    if step.stand_in { " (stand-in)" } else { "" }
                )
            }
            (Some(crate::schema::plan::CostEstimate::NotYet { not_yet }), _) => {
                format!("not priced: {not_yet}")
            }
            (None, Some(why)) => format!("not priced: {why}"),
            (None, None) => "—".to_owned(),
        };
        let _ = writeln!(
            out,
            "| `{}` | {} | {} | {} | {} | {} |",
            step.name,
            step.prop,
            if step.depends_on.is_empty() {
                "—".to_owned()
            } else {
                step.depends_on.join(", ")
            },
            step.level.as_deref().unwrap_or("—"),
            step.memory_bytes
                .map_or_else(|| "—".to_owned(), |bytes| format!("`{bytes}`")),
            cost
        );
    }
    let _ = writeln!(
        out,
        "\nPredicted `{:.3e}` s in all, peak memory `{}` bytes. {}",
        plan.predicted_seconds, plan.peak_memory_bytes, plan.statement
    );
    if !plan.unpriced.is_empty() {
        let _ = writeln!(out, "\nNot in the sum: {}.", plan.unpriced.join(", "));
    }
    out
}
