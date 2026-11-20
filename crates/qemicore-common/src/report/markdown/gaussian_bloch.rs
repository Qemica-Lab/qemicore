//! The Gaussian Bloch block of a report: what a `GTO-HF`, `GTO-DFT` or
//! `GTO-MP2` cell job adds to the result table and below it.
//!
//! A view of [`GaussianBlochResult`] and of nothing else. The band energies
//! at every k-point stay in the canonical payload; what is rendered is what a
//! reader decides from: that the energy is per cell, its decomposition, the
//! gap, what the fit kept, and the two Coulomb-accuracy figures with what
//! each one is.

use std::fmt::Write as _;

use crate::schema::cell::{GaussianBlochFigure, GaussianBlochResult};
use crate::units::HARTREE_PER_EV;

/// The rows the block adds to the result table.
pub(super) fn rows(out: &mut String, block: &GaussianBlochResult) {
    let e = &block.energies;
    let _ = writeln!(out, "| E(scf) per cell | `{:.10}` | Eh | |", e.total);
    let _ = writeln!(out, "| E(kinetic) | `{:.10}` | Eh | |", e.kinetic);
    let _ = writeln!(
        out,
        "| E(nuclear attraction) | `{:.10}` | Eh | |",
        e.nuclear_attraction
    );
    let _ = writeln!(out, "| E(Coulomb) | `{:.10}` | Eh | |", e.coulomb);
    let _ = writeln!(out, "| E(exact exchange) | `{:.10}` | Eh | |", e.exchange);
    if let Some(xc) = e.xc {
        let _ = writeln!(out, "| E(xc, semilocal) | `{xc:.10}` | Eh | |");
    }
    let _ = writeln!(
        out,
        "| E(nuclei, Ewald) | `{:.10}` | Eh | |",
        e.nuclear_repulsion
    );
    if let Some(mp2) = &block.mp2 {
        let _ = writeln!(
            out,
            "| E(MP2 corr) per cell | `{:.10}` | Eh | |",
            mp2.correlation_ha
        );
        if let (Some(same), Some(opposite)) = (mp2.same_spin_ha, mp2.opposite_spin_ha) {
            let _ = writeln!(out, "| E(MP2 same-spin) | `{same:.10}` | Eh | |");
            let _ = writeln!(out, "| E(MP2 opposite-spin) | `{opposite:.10}` | Eh | |");
        }
    }
    if let Some(extrapolated) = &block.finite_size {
        let _ = writeln!(
            out,
            "| E(N_k → ∞, two meshes) per cell | `{:.10}` | Eh | heuristic, ± `{:.2e}` |",
            extrapolated.total_ha, extrapolated.uncertainty_ha
        );
    }
}

/// The paragraph and table of a two-mesh extrapolation.
fn finite_size(out: &mut String, found: &crate::schema::cell::GaussianBlochFiniteSize) {
    let _ = writeln!(
        out,
        "Two-mesh extrapolation in 1/N_k (`cell.gaussian.finite_size`): `E∞ = E_fine + (E_fine − \
         E_coarse)·N_coarse/(N_fine − N_coarse)`, for the self-consistent and the correlation \
         energy separately. Extrapolated energy `{:.10}` Eh per cell; uncertainty `{:.3e}` Eh \
         (**{}**: the steps beyond the finer mesh added in magnitude, not a bound). {}\n",
        found.total_ha, found.uncertainty_ha, found.evidence, found.note
    );
    out.push_str("| Mesh | k-points | E(scf) (Eh) | E(corr) (Eh) | E (Eh) | Fock builds |\n");
    out.push_str("|---|---|---|---|---|---|\n");
    let correlation =
        |value: Option<f64>| value.map_or_else(|| "—".to_owned(), |c| format!("`{c:.10}`"));
    for (name, mesh) in [("coarse", &found.coarse), ("fine", &found.fine)] {
        let _ = writeln!(
            out,
            "| {name} `{}×{}×{}` | {} | `{:.10}` | {} | `{:.10}` | {} |",
            mesh.divisions[0],
            mesh.divisions[1],
            mesh.divisions[2],
            mesh.kpoints,
            mesh.scf_ha,
            correlation(mesh.correlation_ha),
            mesh.total_ha,
            mesh.iterations
        );
    }
    let _ = writeln!(
        out,
        "| extrapolated | ∞ | `{:.10}` | {} | `{:.10}` | |",
        found.scf_ha,
        correlation(found.correlation_ha),
        found.total_ha
    );
    let _ = writeln!(
        out,
        "| step beyond fine | | `{:+.3e}` | {} | | |\n",
        found.scf_step_ha,
        found
            .correlation_step_ha
            .map_or_else(|| "—".to_owned(), |c| format!("`{c:+.3e}`"))
    );
}

/// The fragment correction of a `GTO-MP2` job
/// (`cell.gaussian.fragment_correction`): the composite term by term, the
/// clusters, and what the bridge measured.
fn fragment_correction(
    out: &mut String,
    found: &crate::schema::cell::GaussianBlochFragmentCorrection,
) {
    let _ = writeln!(
        out,
        "Fragment correction (`{}` less MP2 in the same clusters, bath threshold `{:e}`, bath \
         natural orbital threshold `{:e}`), energies in Eh per primitive cell:\n",
        found.solver, found.bath_threshold, found.bno_threshold
    );
    out.push_str("| term | energy / Eh |\n|---|---|\n");
    for (name, value) in [
        ("Hartree–Fock", found.reference_ha),
        ("periodic MP2 correlation (k-mesh)", found.periodic_mp2_ha),
        ("fragments, high level", found.fragment_high_ha),
        ("fragments, MP2", found.fragment_mp2_ha),
        ("correction (high − MP2)", found.correction_ha),
        (
            "correlation (periodic MP2 + correction)",
            found.correlation_ha,
        ),
        ("**total**", found.total_ha),
    ] {
        let _ = writeln!(out, "| {name} | `{value:.10}` |");
    }
    out.push('\n');
    if let Some(triples) = found.fragment_triples_ha {
        let _ = writeln!(
            out,
            "Of the high-level energy, `(T)` is `{triples:.10}` Eh.\n"
        );
    }
    for (index, fragment) in found.fragments.iter().enumerate() {
        let atoms: Vec<String> = fragment.atoms.iter().map(ToString::to_string).collect();
        let _ = writeln!(
            out,
            "- fragment {} (atoms {}): `{}` fragment orbitals, cluster of `{}` occupied and \
             `{}` virtual orbitals (`{}` occupied frozen, `{}` virtual left out); high level \
             `{:.10}` Eh, MP2 `{:.10}` Eh, difference `{:+.3e}` Eh",
            index + 1,
            atoms.join(", "),
            fragment.orbitals,
            fragment.cluster_occupied,
            fragment.cluster_virtual,
            fragment.frozen_occupied,
            fragment.discarded_virtual,
            fragment.high_ha,
            fragment.mp2_ha,
            fragment.correction_ha
        );
    }
    let _ = writeln!(
        out,
        "\nSupercell: `{}` primitive cells, `{}` basis functions{}; gap `{:.6}` Eh, Madelung \
         constant `{:.8}` Eh, Fock defect `{:.2e}` Eh. {}\n",
        found.supercell_cells,
        found.supercell_functions,
        if found.full_bath {
            ", every cluster the whole supercell"
        } else {
            ""
        },
        found.gap_ha,
        found.madelung_ha,
        found.fock_defect_ha,
        found.statement
    );
}

fn figure(out: &mut String, name: &str, figure: &GaussianBlochFigure) {
    let kind = if figure.kind == "rigorous_bound" {
        "a rigorous bound"
    } else {
        "an estimate, not a bound"
    };
    let _ = writeln!(
        out,
        "- {name}: `{:.3e}` Eh per cell — **{kind}**. {}",
        figure.value_ha, figure.statement
    );
}

/// The paragraphs below the table.
#[allow(clippy::too_many_lines)] // One paragraph per member of the block, in its order.
pub(super) fn detail(out: &mut String, block: &GaussianBlochResult) {
    out.push_str("### Gaussian Bloch calculation\n\n");
    let functional = match (&block.functional, block.exchange_fraction) {
        (Some(name), Some(fraction)) => {
            format!(", functional `{name}` (exact-exchange fraction `{fraction}`)")
        }
        _ => String::new(),
    };
    let functional = match &block.exchange_contraction {
        Some(contraction) => {
            format!("{functional}, exchange matrix contracted with the `{contraction}`")
        }
        None => functional,
    };
    let functional = match &block.pair_storage {
        Some(kept) => format!(
            "{functional}, `{}` of `{}` fitted k-pair tensors kept (`{}` storage, `{}` bytes \
             against `{}`)",
            kept.stored_pairs,
            kept.pairs_held,
            kept.storage,
            kept.tensor_bytes,
            kept.every_pair_bytes
        ),
        None => functional,
    };
    let functional = match &block.fit {
        Some(fit) => format!(
            "{functional}, `{}` fit at ω = `{}` Bohr⁻¹ (real-space cutoff `{:.3}` Bohr, \
             plane-wave cutoff `{:.3}` Bohr⁻¹, `{}` compact and `{}` diffuse auxiliary \
             primitives)",
            fit.scheme,
            fit.omega,
            fit.real_space_cutoff_bohr,
            fit.plane_wave_cutoff,
            fit.compact_primitives,
            fit.diffuse_primitives
        ),
        None => functional,
    };
    let _ = writeln!(
        out,
        "`{}`{functional} in `{}` (`{}` functions per cell), fitted over `{}` (`{}` auxiliary \
         functions per cell), on a `{}×{}×{}` Γ-centred mesh of `{}` k-point{}; `{}` doubly \
         occupied band{}, `{:.6}` electrons per cell. {}\n",
        block.method,
        block.basis,
        block.basis_functions,
        block.auxiliary,
        block.auxiliary_functions,
        block.divisions[0],
        block.divisions[1],
        block.divisions[2],
        block.kpoints.len(),
        if block.kpoints.len() == 1 { "" } else { "s" },
        block.occupied_bands,
        if block.occupied_bands == 1 { "" } else { "s" },
        block.electrons,
        block.reported
    );
    let _ = writeln!(
        out,
        "The cycle {} in `{}` Fock build{} at an orbital gradient of `{:.2e}` Eh. Madelung \
         constant of the folded supercell `{:.8}` Eh (the probe-charge treatment of the \
         exchange divergence).\n",
        if block.converged {
            "converged"
        } else {
            "**did not converge**"
        },
        block.iterations,
        if block.iterations == 1 { "" } else { "s" },
        block.residual,
        block.madelung_ha
    );
    match block.gap_ha {
        Some(gap) => {
            let _ = writeln!(
                out,
                "Gap `{:.4}` eV (`{gap:.6}` Eh) between the highest occupied and the lowest \
                 empty band over the sampled k-points; an extremum between sampled points is \
                 not found.\n",
                gap / HARTREE_PER_EV
            );
        }
        None => out.push_str("No gap is reported: every band of the basis is occupied.\n\n"),
    }
    let dropped: usize = block.kpoints.iter().map(|k| k.overlap_dropped).sum();
    let kept = block.auxiliary_retained.iter().min().copied().unwrap_or(0);
    let _ = writeln!(
        out,
        "Linear dependence: `{dropped}` direction{} projected out of S(k) over all k-points. \
         The fit kept at least `{kept}` of `{}` auxiliary functions at every momentum \
         transfer.\n",
        if dropped == 1 { "" } else { "s" },
        block.auxiliary_functions
    );
    out.push_str("Coulomb accuracy:\n\n");
    if let Some(bound) = &block.nuclear_ewald_bound {
        figure(out, "Ewald truncation of the nuclear energy", bound);
    }
    figure(out, "lattice-sum truncations", &block.lattice_sum_estimate);
    if let Some(fit) = &block.fit {
        let _ = writeln!(
            out,
            "- cutoffs of the range-separated fit: `{:.3e}` Eh per fitted integral of unit \
             magnitudes (`{:.3e}` real space, `{:.3e}` reciprocal) — **a bound on the two \
             cutoffs, not on the energy**. {}",
            fit.bound_ha, fit.short_range_bound_ha, fit.long_range_bound_ha, fit.statement
        );
    }
    out.push('\n');
    if let Some(q) = &block.quadrature {
        let _ = writeln!(
            out,
            "Cell quadrature: `{}` radial shells at angular degree `{}`, `{}` points, \
             recovering `{:.8}` electrons per cell.",
            q.radial, q.angular_degree, q.points, q.electrons
        );
        match &q.reference {
            Some(second) => {
                let _ = writeln!(
                    out,
                    "On a second grid (`{}` radial shells at degree `{}`, `{}` points) the \
                     exchange–correlation energy of the converged density changes by \
                     `{:+.3e}` Eh per cell: a measured difference of two quadratures, not a \
                     bound on either.\n",
                    second.radial, second.angular_degree, second.points, second.energy_change_ha
                );
            }
            None => out.push_str(
                " The quadrature error was not measured: no reference grid was requested.\n\n",
            ),
        }
    }
    if let Some(mp2) = &block.mp2 {
        let _ = writeln!(
            out,
            "MP2: correlation energy `{:.10}` Eh per cell over `{}` occupied and at least `{}` \
             empty band{} per k-point; total `{:.10}` Eh per cell. {}\n",
            mp2.correlation_ha,
            mp2.occupied,
            mp2.virtuals,
            if mp2.virtuals == 1 { "" } else { "s" },
            mp2.total_ha,
            mp2.fitting
        );
        if let (Some(same), Some(opposite)) = (mp2.same_spin_ha, mp2.opposite_spin_ha) {
            let _ = writeln!(
                out,
                "Spin components per cell, before any coefficient: same-spin `{same:.10}` Eh, \
                 opposite-spin `{opposite:.10}` Eh.\n"
            );
        }
        if let Some(variant) = &mp2.variant {
            let strength = match (variant.kappa, variant.sigma) {
                (Some(kappa), _) => format!(", κ = `{kappa}` Eh⁻¹"),
                (None, Some(sigma)) => format!(", σ = `{sigma}` Eh⁻²"),
                (None, None) => String::new(),
            };
            let _ = writeln!(
                out,
                "Second-order variant (`cell.gaussian.mp2.variant`): {} — `{}` × opposite-spin + \
                 `{}` × same-spin{strength}. The coefficients and strengths are the molecular \
                 ones; no periodic benchmark was reproduced with them.",
                variant.name, variant.opposite_spin_coefficient, variant.same_spin_coefficient
            );
            if let Some(conventional) = &variant.conventional {
                let _ = writeln!(
                    out,
                    "Conventional MP2 components of the same pair sum: same-spin `{:.10}` Eh, \
                     opposite-spin `{:.10}` Eh.",
                    conventional.same_spin, conventional.opposite_spin
                );
            }
            let _ = writeln!(out, "Method error: {}.\n", variant.method_error);
        }
        if let Some(frozen) = mp2.frozen_bands {
            let _ = writeln!(
                out,
                "Frozen core: the lowest `{frozen}` band{} per cell left out of the correlation, \
                 by index at every k-point.\n",
                if frozen == 1 { "" } else { "s" }
            );
        }
        if let Some(auxiliary) = &mp2.correlation_auxiliary {
            let kept = mp2
                .correlation_auxiliary_retained
                .as_ref()
                .and_then(|retained| retained.iter().min().copied())
                .map_or_else(String::new, |least| {
                    format!(", at least `{least}` functions kept at every momentum transfer")
                });
            let _ = writeln!(
                out,
                "Correlation integrals fitted over `{auxiliary}` in a second fit of the \
                 cell{kept}; the mean field keeps its own.\n"
            );
        }
    }
    if let Some(found) = &block.finite_size {
        finite_size(out, found);
    }
    if let Some(found) = &block.fragment_correction {
        fragment_correction(out, found);
    }
    if let Some(spin) = block.spin.as_ref().filter(|s| !s.site_moments.is_empty()) {
        let moments: Vec<String> = spin
            .site_moments
            .iter()
            .map(|m| format!("`{m:+.4}`"))
            .collect();
        let _ = writeln!(
            out,
            "Site moments (Mulliken, μB): {}{}.\n",
            moments.join(", "),
            match (spin.spin_contamination, spin.s_squared) {
                (Some(delta), Some(s2)) => {
                    format!("; spin contamination per cell `{delta:.6}`, ⟨S²⟩ `{s2:.6}`")
                }
                _ => String::new(),
            }
        );
    }
    if let Some(forces) = &block.forces {
        let _ = writeln!(
            out,
            "Forces ({}, step `{}` Bohr{}, {} calculations): net force `{:+.2e}` `{:+.2e}` \
             `{:+.2e}` Eh/Bohr. {}\n",
            forces.method,
            forces.step_bohr,
            if forces.richardson {
                ", Richardson-extrapolated"
            } else {
                ""
            },
            forces.evaluations,
            forces.net_force[0],
            forces.net_force[1],
            forces.net_force[2],
            forces.statement
        );
    }
}
