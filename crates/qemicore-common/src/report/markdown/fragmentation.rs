//! The quantum-embedding block of a report: what a job with a
//! `fragmentation` block adds to the result table and below it.
//!
//! A view of [`FragmentationInfo`] and of nothing else. DMET fragments and
//! enlargement steps are rendered as the tables they are, one line each,
//! because a reader compares them down a column.

use std::fmt::Write as _;

use crate::schema::result::{
    FragmentDmetInfo, FragmentRegionInfo, FragmentSieInfo, FragmentationInfo, ScDmetInfo,
};

fn atoms(list: &[usize]) -> String {
    list.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(" ")
}

/// The rows the block adds to the result table.
pub(super) fn rows(out: &mut String, block: &FragmentationInfo) {
    if let Some(dmet) = &block.dmet {
        let _ = writeln!(
            out,
            "| μ (DMET) | `{:.10}` | Eh | |",
            dmet.chemical_potential
        );
    }
    if let Some(projection) = &block.projection {
        let _ = writeln!(
            out,
            "| E(μ→∞, first order) | `{:.10}` | Eh | |",
            projection.energy_shift_corrected
        );
    }
    if let Some(region) = &block.region
        && let Some(last) = region.steps.last()
    {
        let _ = writeln!(
            out,
            "| E(region, {}) | `{:.10}` | Eh | |",
            block.solver, last.energy
        );
    }
}

/// The paragraph and tables below the result table.
pub(super) fn detail(out: &mut String, block: &FragmentationInfo) {
    let _ = writeln!(
        out,
        "\nQuantum embedding (`fragmentation`, scheme `{}`): the {} solver in a {} environment; \
         the low-level reference energy is `{:.10}` Eh.",
        block.scheme, block.solver, block.low_level, block.reference_energy
    );
    if let Some(dmet) = &block.dmet {
        dmet_detail(out, dmet);
    }
    if let Some(p) = &block.projection {
        let _ = writeln!(
            out,
            "\nProjection embedding of atoms {} ({} occupied orbitals in the subsystem, {} in \
             the environment) at level shift `{:e}` Eh: correlation `{:.10}` Eh, level-shift \
             correction `{:.3e}` Eh (not in E), whole-molecule low-level energy `{:.10}` Eh.",
            atoms(&p.atoms),
            p.subsystem_orbitals,
            p.environment_orbitals,
            p.level_shift,
            p.correlation_energy,
            p.level_shift_correction,
            p.low_level_energy
        );
        if let Some(kept) = &p.virtual_truncation {
            let _ = writeln!(
                out,
                "\nConcentric localisation of the virtual space: {} of {} virtual orbitals \
                 handed to the solver in {} of {} requested shell(s) of sizes {} (kernel \
                 threshold `{:e}`{}); {} level-shifted environment orbital(s) removed from the \
                 correlated space.{}",
                kept.retained,
                kept.total,
                kept.shell_sizes.len(),
                kept.shells_requested,
                kept.shell_sizes
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(" + "),
                kept.threshold,
                if kept.decoupled_remainder > 0 {
                    format!(
                        ", the last shell a decoupled remainder of {}",
                        kept.decoupled_remainder
                    )
                } else {
                    String::new()
                },
                kept.environment_orbitals_removed,
                if kept.complete {
                    " Every virtual orbital was retained."
                } else {
                    ""
                }
            );
        }
    }
    if let Some(sie) = &block.sie {
        sie_detail(out, sie);
    }
    if let Some(region) = &block.region {
        region_detail(out, region);
    }
    let _ = writeln!(out, "\nEmbedding error: {}.", block.embedding_error_basis);
}

fn values(list: &[f64]) -> String {
    if list.is_empty() {
        return "—".to_owned();
    }
    list.iter()
        .map(|v| format!("{v:.3e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn dmet_detail(out: &mut String, dmet: &FragmentDmetInfo) {
    let kind = if dmet.self_consistent.is_some() {
        "Self-consistent DMET (last solve)"
    } else {
        "One-shot DMET"
    };
    let _ = writeln!(
        out,
        "\n{kind}, {} partitioning: chemical potential `{:.3e}` Eh after {} evaluation(s), \
         electron-count error `{:.1e}`.",
        dmet.partitioning, dmet.chemical_potential, dmet.potential_evaluations, dmet.electron_error
    );
    if let Some(local) = &dmet.local_orbitals {
        let _ = writeln!(out, "Fragment orbitals: {local}.");
    }
    let truncated = dmet
        .fragments
        .iter()
        .any(|f| f.discarded_weight.is_some() || f.truncated_singular_values.is_some());
    if truncated {
        let _ = writeln!(
            out,
            "\n| Fragment atoms | Orbitals | Bath | Cluster e⁻ | N (solver) | E (Eh) | Truncated σ \
             | Discarded weight |"
        );
        let _ = writeln!(out, "|---|---|---|---|---|---|---|---|");
    } else {
        let _ = writeln!(
            out,
            "\n| Fragment atoms | Orbitals | Bath | Cluster e⁻ | N (solver) | E (Eh) |"
        );
        let _ = writeln!(out, "|---|---|---|---|---|---|");
    }
    for f in &dmet.fragments {
        let _ = write!(
            out,
            "| {} | {} | {} | {} | `{:.6}` | `{:.10}` |",
            atoms(&f.atoms),
            f.orbitals,
            f.bath_orbitals,
            f.cluster_electrons,
            f.electrons,
            f.energy
        );
        if truncated {
            let _ = write!(
                out,
                " {} | `{:.3e}` |",
                values(f.truncated_singular_values.as_deref().unwrap_or_default()),
                f.discarded_weight.unwrap_or_default()
            );
        }
        let _ = writeln!(out);
    }
    if let Some(sc) = &dmet.self_consistent {
        sc_detail(out, sc);
    }
}

fn sie_detail(out: &mut String, sie: &FragmentSieInfo) {
    let triples = sie
        .triples_energy
        .map_or_else(String::new, |t| format!(", of which (T) `{t:.10}` Eh"));
    let _ = writeln!(
        out,
        "\nSystematically improvable embedding (DMET bath and MP2 bath natural orbitals above \
         `{:e}`, {} orbitals): correlation `{:.10}` Eh{triples}.{}",
        sie.bath_natural_orbital_threshold,
        sie.local_orbitals,
        sie.correlation_energy,
        if sie.complete {
            " Every cluster is the whole molecule: the solver's own energy."
        } else {
            ""
        }
    );
    let _ = writeln!(
        out,
        "\n| Fragment atoms | Orbitals | DMET bath | BNO occ + virt | Cluster occ / virt | Frozen \
         occ | Discarded virt | Largest left outside | E_corr share (Eh) |"
    );
    let _ = writeln!(out, "|---|---|---|---|---|---|---|---|---|");
    for f in &sie.fragments {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} + {} | {} / {} | {} | {} | `{:.3e}` | `{:.10}` |",
            atoms(&f.atoms),
            f.orbitals,
            f.dmet_bath_orbitals,
            f.occupied_bath_natural_orbitals,
            f.virtual_bath_natural_orbitals,
            f.cluster_occupied,
            f.cluster_virtual,
            f.frozen_occupied,
            f.discarded_virtual,
            f.largest_discarded_depletion
                .max(f.largest_discarded_occupation),
            f.correlation_energy
        );
    }
    let _ = writeln!(out, "\nNot established: {}.", sie.statement);
}

fn sc_detail(out: &mut String, sc: &ScDmetInfo) {
    let _ = writeln!(
        out,
        "\nCorrelation potential: {} elements fitted to the {} density, converged to `{:e}` Eh \
         (largest last change `{:.3e}` Eh, fit residual `{:.3e}` e⁻) in {} of at most {} \
         solve(s); one-shot DMET energy `{:.10}` Eh.\n",
        sc.correlation_potential,
        sc.potential_fit,
        sc.potential_convergence,
        sc.potential_change,
        sc.fit_residual,
        sc.history.len(),
        sc.max_iterations,
        sc.one_shot_energy
    );
    let _ = writeln!(
        out,
        "| Solve | E (Eh) | μ (Eh) | Gap (Eh) | Fit residual (e⁻) | Fit steps | max Δu (Eh) |"
    );
    let _ = writeln!(out, "|---|---|---|---|---|---|---|");
    for (index, step) in sc.history.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {} | `{:.10}` | `{:.3e}` | `{:.3e}` | `{:.3e}` | {} | `{:.3e}` |",
            index + 1,
            step.energy_total,
            step.chemical_potential,
            step.gap,
            step.fit_residual,
            step.fit_steps,
            step.potential_change
        );
    }
}

fn region_detail(out: &mut String, region: &FragmentRegionInfo) {
    let _ = writeln!(
        out,
        "\nThe quantum region handed to the resource estimate: {} electrons in {} orbitals, {} \
         doubly occupied orbitals folded in, core energy `{:.10}` Eh, classical energy \
         `{:.10}` Eh.",
        region.electrons,
        region.orbitals,
        region.frozen_orbitals,
        region.core_energy,
        region.classical_energy
    );
    if let Some(w) = &region.window {
        let _ = writeln!(
            out,
            "A window froze {} occupied and discarded {} virtual region orbitals; MP2 outside \
             it `{:.3e}` Eh.",
            w.frozen_occupied, w.discarded_virtuals, w.mp2_outside
        );
    }
    let _ = writeln!(out, "\n| Step atoms | Orbitals | e⁻ | E (Eh) | ΔE (Eh) |");
    let _ = writeln!(out, "|---|---|---|---|---|");
    for step in &region.steps {
        let change = step
            .change
            .map_or_else(|| "—".to_owned(), |c| format!("`{c:.3e}`"));
        let _ = writeln!(
            out,
            "| {} | {} | {} | `{:.10}` | {} |",
            atoms(&step.atoms),
            step.orbitals,
            step.electrons,
            step.energy,
            change
        );
    }
}
