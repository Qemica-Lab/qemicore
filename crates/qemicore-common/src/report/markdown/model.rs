//! The model block of a report: what a `crossover` or `dmft` job reports in
//! place of an energy table.
//!
//! A view of [`ModelResult`] and of nothing else. Every number is in the
//! model's unit, which the heading states, because a model job has no
//! Hartree energy to show beside it.

use std::fmt::Write as _;

use crate::schema::lattice_model::{ModelCrossover, ModelDmft, ModelResult};

fn crossover(out: &mut String, block: &ModelCrossover) {
    let _ = writeln!(
        out,
        "{} sites, {} bonds, U = {}, ({}, {}) electrons. Each row states the error its method has; `variational_upper_bound` is an energy above the sector's ground energy with no number for the distance.\n",
        block.sites, block.bonds, block.u, block.up, block.down
    );
    out.push_str("```text\n");
    out.push_str(&block.table);
    if !block.table.ends_with('\n') {
        out.push('\n');
    }
    out.push_str("```\n\n");
}

fn dmft(out: &mut String, block: &ModelDmft) {
    let _ = writeln!(
        out,
        "Single-site DMFT on the {} band, {} levels on a {}×{}×{} mesh; U = {}, μ = {}, β = {} ({}), {} bath sites.\n",
        block.lattice.replace('_', "-"),
        block.levels,
        block.mesh[0],
        block.mesh[1],
        block.mesh[2],
        block.u,
        block.mu,
        block.beta,
        if block.temperature.is_some() {
            "physical"
        } else {
            "fictitious"
        },
        block.bath_sites
    );
    out.push_str("| quantity | value |\n|---|---:|\n");
    let rows = [
        ("converged", block.converged.to_string()),
        (
            "iterations",
            block.changes.len().saturating_add(1).to_string(),
        ),
        (
            "last change of G_loc",
            block
                .changes
                .last()
                .map_or_else(|| "—".to_string(), |c| format!("{c:.3e}")),
        ),
        (
            "Z (Matsubara)",
            format!("{:.6}", block.quasiparticle_weight),
        ),
        ("double occupancy", format!("{:.6}", block.double_occupancy)),
        ("occupation", format!("{:.6}", block.occupation)),
        (
            "kinetic energy per site",
            format!("{:.8}", block.kinetic_energy),
        ),
        ("energy per site", format!("{:.8}", block.energy_per_site)),
        (
            "energy uncertainty (measured)",
            block
                .energy_uncertainty
                .map_or_else(|| "—".to_string(), |u| format!("{u:.3e}")),
        ),
        (
            "lattice kinetic energy per site",
            block
                .lattice_kinetic_energy
                .map_or_else(|| "—".to_string(), |e| format!("{e:.8}")),
        ),
        ("bath fit residual", format!("{:.3e}", block.fit_residual)),
        (
            "max |G_imp − G_loc|",
            format!("{:.3e}", block.bath_mismatch),
        ),
    ];
    for (name, value) in rows {
        let _ = writeln!(out, "| {name} | `{value}` |");
    }
    out.push('\n');
    super::quantum_solvers::dmft(out, block);
}

/// Render the block.
pub(super) fn render(out: &mut String, block: &ModelResult) {
    let _ = writeln!(
        out,
        "## Model: {} (energies in the unit of {})\n",
        block.property, block.unit
    );
    if let Some(comparison) = &block.crossover {
        crossover(out, comparison);
    }
    if let Some(solution) = &block.dmft {
        dmft(out, solution);
    }
}
