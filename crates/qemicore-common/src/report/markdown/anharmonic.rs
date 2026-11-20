//! The anharmonic block of a report: the force field's diagnostics, the
//! fundamentals by perturbation theory beside the variational ones, and the
//! qubit cost of the same vibrational Hamiltonian.
//!
//! A view of [`AnharmonicInfo`] and of nothing else. The harmonic,
//! second-order and variational wavenumbers of a mode share one row because
//! the comparison is the result: where they disagree, the resonance column
//! and the convergence sequence say which to believe.

use std::fmt::Write as _;

use crate::schema::result::AnharmonicInfo;

/// Largest mode count for which the `x_ij` matrix is drawn.
const MATRIX_MODES: usize = 9;

/// The whole anharmonic section.
#[allow(
    clippy::too_many_lines,
    reason = "one section, written out table by table"
)]
pub(super) fn render(out: &mut String, block: &AnharmonicInfo) {
    let field = &block.force_field;
    out.push_str("## Anharmonic vibrations\n\n");
    let _ = writeln!(
        out,
        "Quartic force field by finite differences of the analytic gradient along `{}` normal \
         mode{}: step `{}` in dimensionless normal coordinates, `{}` gradients, about a \
         finite-difference Hessian at `{}` bohr. Largest Cartesian gradient at the reference \
         `{:.2e}` Eh/bohr; differenced harmonic constants within `{:.3}` cm⁻¹ of the harmonic \
         wavenumbers; spread between independent routes `{:.3}` cm⁻¹ (cubic) and `{:.3}` cm⁻¹ \
         (quartic); step sensitivity `{:.3}` cm⁻¹. The field holds `{}` cubic and `{}` quartic \
         constants ({}); `{}` quartic constant{} with four distinct indices {} not determined \
         by gradient differences and left out.\n",
        block.modes,
        if block.modes == 1 { "" } else { "s" },
        field.step,
        field.gradient_evaluations,
        block.hessian_step,
        field.max_cartesian_gradient,
        field.harmonic_residual,
        field.cubic_asymmetry,
        field.quartic_asymmetry,
        field.step_sensitivity,
        field.cubic_count,
        field.quartic_count,
        field.listed,
        field.omitted_four_mode_quartic,
        if field.omitted_four_mode_quartic == 1 {
            ""
        } else {
            "s"
        },
        if field.omitted_four_mode_quartic == 1 {
            "is"
        } else {
            "are"
        },
    );
    if !block.omitted.is_empty() {
        let _ = writeln!(
            out,
            "Not in the vibrational Hamiltonian: {}.\n",
            block.omitted.join("; ")
        );
    }
    out.push_str("| mode | ω / cm⁻¹ | ν(VPT2) / cm⁻¹ | ν(VCI) / cm⁻¹ | resonance |\n");
    out.push_str("|---:|---:|---:|---:|---|\n");
    for (mode, harmonic) in block.harmonic.iter().enumerate() {
        let assignment = format!("fundamental {mode}");
        let variational = match &block.vci {
            Some(vci) => vci
                .states
                .iter()
                .find(|state| state.assignment == assignment)
                .map_or_else(
                    || "not among the states".to_owned(),
                    |state| format!("`{:.2}`", state.excitation),
                ),
            None => "selected VCI below".to_owned(),
        };
        let _ = writeln!(
            out,
            "| {mode} | `{harmonic:.2}` | `{:.2}` | {variational} | {} |",
            block
                .vpt2
                .fundamentals
                .get(mode)
                .copied()
                .unwrap_or(f64::NAN),
            if block.vpt2.resonant.get(mode).copied().unwrap_or(false) {
                "**resonant**"
            } else {
                ""
            }
        );
    }
    let _ = writeln!(
        out,
        "\nZero-point energy: `{:.2}` cm⁻¹ harmonic, `{:.2}` cm⁻¹ by VPT2, `{:.2}` cm⁻¹ by \
         VSCF ({} sweep{}, residual `{:.1e}` cm⁻¹), `{}` cm⁻¹ by VCI.\n",
        0.5 * block.harmonic.iter().sum::<f64>(),
        block.vpt2.zero_point_energy,
        block.vscf.energy,
        block.vscf.iterations,
        if block.vscf.iterations == 1 { "" } else { "s" },
        block.vscf.residual,
        block
            .vci
            .as_ref()
            .and_then(|vci| vci.states.first())
            .map_or_else(
                || "not computed (selected VCI replaced it)".to_owned(),
                |state| format!("{:.2}", state.energy)
            ),
    );
    if block.modes <= MATRIX_MODES {
        out.push_str("Anharmonic constants x_ij / cm⁻¹:\n\n|  |");
        for mode in 0..block.modes {
            let _ = write!(out, " {mode} |");
        }
        out.push_str("\n|---:|");
        for _ in 0..block.modes {
            out.push_str("---:|");
        }
        out.push('\n');
        for (mode, constants) in block.vpt2.anharmonic_constants.iter().enumerate() {
            let _ = write!(out, "| {mode} |");
            for value in constants {
                let _ = write!(out, " `{value:.3}` |");
            }
            out.push('\n');
        }
        out.push('\n');
    }
    if block.vpt2.resonances.is_empty() {
        let _ = writeln!(
            out,
            "No Fermi resonance above the two-level error of `{}` cm⁻¹.\n",
            block.vpt2.resonance_threshold
        );
    } else {
        let _ = writeln!(
            out,
            "Fermi resonances (two-level error at or above `{}` cm⁻¹; the flagged VPT2 \
             fundamentals still contain the resonant term and the VCI values are the ones to \
             read):\n",
            block.vpt2.resonance_threshold
        );
        for resonance in &block.vpt2.resonances {
            let _ = writeln!(
                out,
                "- {} of modes {} and {} with mode {}: detuning `{:.2}` cm⁻¹, φ = `{:.2}` \
                 cm⁻¹, two-level error `{:.2}` cm⁻¹",
                resonance.kind,
                resonance.modes[0],
                resonance.modes[1],
                resonance.modes[2],
                resonance.detuning,
                resonance.force_constant,
                resonance.two_level_error
            );
        }
        out.push('\n');
    }
    if let Some(vci) = &block.vci {
        let _ = writeln!(
            out,
            "VCI in the `{}` basis over `{}` configuration{}:\n",
            vci.basis,
            vci.configurations,
            if vci.configurations == 1 { "" } else { "s" }
        );
        out.push_str(
            "| state | E / cm⁻¹ | above ground / cm⁻¹ | assignment | leading | weight |\n",
        );
        out.push_str("|---:|---:|---:|---|---|---:|\n");
        for (index, state) in vci.states.iter().enumerate() {
            let (leading, weight) = state.contributions.first().map_or_else(
                || (String::new(), f64::NAN),
                |leading| {
                    let quanta: Vec<String> =
                        leading.occupation.iter().map(ToString::to_string).collect();
                    (quanta.join(" "), leading.weight)
                },
            );
            let _ = writeln!(
                out,
                "| {index} | `{:.2}` | `{:.2}` | {} | `{leading}` | `{weight:.3}` |",
                state.energy, state.excitation, state.assignment
            );
        }
        out.push('\n');
        if vci.convergence.len() > 1 {
            out.push_str("Convergence with the total-quanta limit:");
            for level in &vci.convergence {
                let _ = write!(
                    out,
                    " `{}` quanta, `{}` configurations, ground `{}` cm⁻¹;",
                    level.max_total_quanta,
                    level.configurations,
                    level
                        .energies
                        .first()
                        .map_or_else(|| "none".to_owned(), |energy| format!("{energy:.2}"))
                );
            }
            if out.ends_with(';') {
                out.pop();
            }
            match vci.last_change {
                Some(change) => {
                    let _ = writeln!(
                        out,
                        ". Largest change of a reported energy over the last step: `{change:.3}` \
                         cm⁻¹ — measured, not a bound.\n"
                    );
                }
                None => out.push_str(".\n\n"),
            }
        }
    } else if let Some(selected) = &block.selected_vci {
        let _ = writeln!(
            out,
            "Selected VCI in place of the dense VCI: `{}` configurations, `{}` parity block{}, \
             ε₁ `{}` and ε₂ `{}` cm⁻¹, {}. Each state's Epstein–Nesbet second-order term is its \
             error estimate, not a bound:\n",
            selected.configurations,
            selected.blocks,
            if selected.blocks == 1 { "" } else { "s" },
            selected.selection_threshold,
            selected.pt2_threshold,
            if selected.converged {
                "converged"
            } else {
                "not converged"
            }
        );
        out.push_str("| state | E / cm⁻¹ | above ground / cm⁻¹ | PT2 / cm⁻¹ |\n");
        out.push_str("|---:|---:|---:|---:|\n");
        for (index, state) in selected.states.iter().enumerate() {
            let _ = writeln!(
                out,
                "| {index} | `{:.2}` | `{:.2}` | `{:.3}` |",
                state.energy, state.excitation, state.pt2
            );
        }
        out.push('\n');
    }
    let levels: Vec<String> = block
        .bosonic
        .levels
        .iter()
        .map(ToString::to_string)
        .collect();
    let _ = writeln!(
        out,
        "Qubit cost of this vibrational Hamiltonian (levels per mode `{}`, `{}` products of \
         one-mode operators) — a count for the bosonic problem, separate from any electronic \
         resource estimate:\n",
        levels.join(" "),
        block.bosonic.product_terms
    );
    out.push_str(
        "| encoding | qubits | Pauli terms | λ / cm⁻¹ | rotations per Trotter step | basis |\n",
    );
    out.push_str("|---|---:|---:|---:|---:|---|\n");
    for encoded in &block.bosonic.encodings {
        let _ = writeln!(
            out,
            "| {} | `{}` | `{}` | `{:.3}` | `{}` | {} |",
            encoded.encoding,
            encoded.qubits,
            encoded.pauli_terms,
            encoded.one_norm,
            encoded.rotations_per_trotter_step,
            encoded.basis
        );
    }
    out.push('\n');
}
