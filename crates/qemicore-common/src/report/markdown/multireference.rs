//! The multireference block of a report: what a `CASSCF`, `NEVPT2`, `CASPT2`
//! or `SCI` job adds to the result table and below it.
//!
//! A view of [`MultireferenceInfo`] and of nothing else. The baseline of a
//! perturbation-theory job is rendered as the table it is — one line per
//! method on the one CASSCF state — because the point of that block is the
//! comparison, and a paragraph would bury it.

use std::fmt::Write as _;

use crate::schema::result::{
    BaselineEntry, CasscfInfo, MultireferenceInfo, SelectedCasscfInfo, SelectedCiInfo,
};

fn plural(count: usize) -> &'static str {
    if count == 1 { "" } else { "s" }
}

/// The rows the block adds to the result table, under `E(corr)`.
pub(super) fn rows(out: &mut String, block: &MultireferenceInfo) {
    if let Some(casscf) = &block.casscf
        && block.method != "CASSCF"
    {
        let _ = writeln!(out, "| E(CASSCF) | `{:.10}` | Eh | |", casscf.energy_total);
    }
    if let Some(reported) = block
        .baseline
        .iter()
        .find(|entry| entry.method == block.reported)
        .filter(|entry| !entry.classes.is_empty())
    {
        let _ = writeln!(out, "| E(2) | `{:.10}` | Eh | |", reported.correction);
    }
    if let Some(sci) = &block.selected_ci {
        let _ = writeln!(out, "| E(var) | `{:.10}` | Eh | |", sci.energy_variational);
        let _ = writeln!(out, "| E(PT2) | `{:.10}` | Eh | |", sci.energy_pt2);
    }
}

/// One set of factors, as a clause: how it was made, its size and the
/// heuristic it contributes to the budget.
fn factor_set(set: &crate::schema::result::FactorSet) -> String {
    let made = match (set.threshold, set.residual, set.auxiliary.as_deref()) {
        (Some(threshold), Some(residual), _) => format!(
            "Cholesky vectors at threshold `{threshold:e}` Eh (`{}` vectors, largest remaining \
             diagonal `{residual:.1e}` Eh)",
            set.vectors
        ),
        (_, _, Some(auxiliary)) => format!(
            "density fitting over `{auxiliary}` (`{}` of `{}` auxiliary functions)",
            set.vectors,
            set.auxiliary_offered.unwrap_or(set.vectors)
        ),
        _ => format!("`{}` vectors", set.vectors),
    };
    format!(
        "{made}, budgeted at `{:.1e}` Eh — a heuristic, not a bound",
        set.error_estimate
    )
}

/// What a factorised job was computed from, and that every estimate of the
/// factors' error is a heuristic.
fn factorization_paragraph(
    out: &mut String,
    record: &crate::schema::result::MultireferenceFactorization,
    selected: bool,
) {
    if selected {
        let _ = writeln!(
            out,
            "Factorised integrals: no four-index array was formed. The core's mean field and \
             the active Hamiltonian of the selected CI from {}, in the reference's own \
             orbitals; the reference determinant was held to the SCF's energy in the \
             factorised Hamiltonian within `{:.1e}` Eh.\n",
            factor_set(&record.mean_field),
            record.reference_energy_tolerance
        );
        return;
    }
    let _ = write!(
        out,
        "Factorised integrals: no four-index array was formed. Mean field, active \
         Hamiltonian and orbital optimisation from {}",
        factor_set(&record.mean_field)
    );
    if let Some(second) = &record.correlation {
        let _ = write!(
            out,
            "; the labelled integrals of the perturbation theory from {}",
            factor_set(second)
        );
    }
    let _ = writeln!(
        out,
        ". The orbitals are stationary for the Hamiltonian the factors describe, and the \
         reference determinant was held to the SCF's energy in it within `{:.1e}` Eh.\n",
        record.reference_energy_tolerance
    );
}

/// What the symmetry check of the transformed integrals replaced.
fn integral_symmetry_paragraph(
    out: &mut String,
    record: &crate::schema::result::IntegralSymmetryInfo,
) {
    let mut arrays = vec![format!(
        "the active-space Hamiltonian the method starts in (two-electron defect `{:.1e}`{})",
        record.start.two_body.defect,
        if record.start.two_body.symmetrised {
            ", symmetrised"
        } else {
            ", untouched"
        }
    )];
    if let Some(casscf) = &record.casscf {
        arrays.push(format!(
            "the all-orbital integrals at the CASSCF orbitals (two-electron defect \
             `{:.1e}`{})",
            casscf.two_body.defect,
            if casscf.two_body.symmetrised {
                ", symmetrised"
            } else {
                ", untouched"
            }
        ));
    }
    let _ = writeln!(
        out,
        "Integral symmetry: the transformation's rounding left permutation images of an \
         integral unequal by more than the configuration solver's `{:e}` (relative to the \
         largest element), and every difference was within the derived rounding bound of \
         the transformation, so the array was replaced by the mean of its images: {}.{}\n",
        record.tolerance,
        arrays.join("; "),
        match record.solver_integrals_symmetrised {
            Some(true) => " The CASSCF configuration solver read symmetrised integrals.",
            Some(false) =>
                " The CASSCF configuration solver's own integrals needed none: its energy \
                 is the bits a run without the check produces.",
            None => "",
        }
    );
}

/// CASPT2: the level shift, the IPEA shift, the regulariser, the energy
/// before its correction, and the small denominators.
fn caspt2_paragraph(
    out: &mut String,
    perturbation: &crate::schema::result::PerturbationInfo,
    shift: &crate::schema::result::LevelShiftInfo,
) {
    let _ = write!(out, "CASPT2: level shift ");
    if shift.kind == "none" {
        out.push_str("none");
    } else {
        let _ = write!(out, "{} `{}` Eh", shift.kind, shift.value);
    }
    let regulariser = perturbation
        .regularizer
        .as_ref()
        .map_or_else(String::new, |r| {
            format!(
                "; regulariser of the diagonal denominators {} `{}` Eh",
                r.kind, r.value
            )
        });
    let uncorrected = perturbation.uncorrected.map_or_else(String::new, |energy| {
        format!(
            " The energy reported is corrected for the shift or regulariser; \
                 before the correction the second-order energy is `{:.10}` Eh (total \
                 `{:.10}` Eh).",
            energy.correction, energy.total
        )
    });
    let _ = write!(
        out,
        "; IPEA shift `{}` Eh{regulariser}.{uncorrected} Coupled denominators under \
         `{}` Eh, unshifted",
        perturbation.ipea_shift.unwrap_or(0.0),
        perturbation.small_denominator_threshold
    );
    if perturbation.small_denominators.is_empty() {
        out.push_str(": none.\n\n");
    } else {
        out.push(':');
        for small in &perturbation.small_denominators {
            let _ = write!(
                out,
                " `{:.4}` Eh in {} contributing `{:.3e}` Eh;",
                small.value, small.class, small.contribution
            );
        }
        out.pop();
        out.push_str(". **An intruder state, or close to one.**\n\n");
    }
}

/// The paragraphs and tables the block adds below the result table.
pub(super) fn detail(out: &mut String, block: &MultireferenceInfo) {
    let space = &block.space;
    let _ = writeln!(
        out,
        "Multireference ({}): `{}` active electron{} in `{}` orbital{} chosen by `{}`, over `{}` \
         core orbital{} (`{}` frozen), in the sector (Nα, Nβ) = (`{}`, `{}`). **E** is {}; \
         E(corr) is that total less E(scf), the energy of the job's own Hartree–Fock \
         reference. {}\n",
        block.method,
        space.electrons,
        plural(space.electrons),
        space.orbitals,
        plural(space.orbitals),
        space.selection,
        space.core_orbitals,
        plural(space.core_orbitals),
        space.frozen_core,
        space.alpha,
        space.beta,
        block.reported,
        reference_sentence(block)
    );
    if let Some(uno) = &block.uno {
        uno_paragraph(out, uno);
    }
    if let Some(casscf) = &block.casscf {
        casscf_paragraph(out, casscf, block.spin_squared_expected);
    }
    if let Some(record) = &block.integral_symmetry {
        integral_symmetry_paragraph(out, record);
    }
    if let Some(record) = &block.factorization {
        factorization_paragraph(out, record, block.selected_ci.is_some());
    }
    if !block.baseline.is_empty() {
        if block
            .perturbation
            .as_ref()
            .is_some_and(|perturbation| !perturbation.states.is_empty())
        {
            out.push_str(
                "Baseline of the state average: each line the weighted average of the states' \
                 lines below (the smallest denominator the smallest of any state's).\n\n",
            );
        }
        baseline_tables(out, &block.baseline);
    }
    if let Some(perturbation) = &block.perturbation {
        if let Some(contraction) = &perturbation.contraction {
            let _ = writeln!(
                out,
                "NEVPT2: the `{contraction}` contraction is the one reported; the strongly \
                 contracted energy is evaluated in every case. A smallest denominator under \
                 `{}` Eh is reported as suspect.\n",
                perturbation.small_denominator_threshold
            );
        }
        if let Some(shift) = &perturbation.shift {
            caspt2_paragraph(out, perturbation, shift);
        }
    }
    if let Some(perturbation) = &block.perturbation {
        evaluation_paragraph(out, perturbation);
        if let Some(intermediates) = &perturbation.intermediates {
            let _ = writeln!(
                out,
                "Intermediates: `{intermediates}` — the families of the classes V(−1) and V(+1) \
                 are held as their overlap and Hamiltonian matrices, contracted from the \
                 reference's own sector; the other six classes are evaluated as without it.\n"
            );
        }
        perturbed_states(out, &block.reported, perturbation);
        if let Some(multistate) = &perturbation.multistate {
            multistate_paragraph(out, multistate);
        }
    }
    if let Some(pdft) = &block.pdft {
        pair_density_paragraph(out, pdft);
    }
    if let Some(sci) = &block.selected_ci {
        selected_ci_paragraph(out, sci, block.spin_squared_expected);
    }
}

/// What the reference check compared: the SCF's determinant for every rule
/// but `uno`, whose orbitals do not contain it.
fn reference_sentence(block: &MultireferenceInfo) -> String {
    let deviation = block.reference_energy_deviation;
    if block.uno.is_some() {
        format!(
            "The starting determinant is not the SCF's: its energy contracted from the \
             atomic-orbital integrals differs from the same determinant's in the active-space \
             Hamiltonian by `{deviation:.1e}` Eh."
        )
    } else {
        format!(
            "The reference determinant's energy recomputed from the active-space Hamiltonian \
             differs from the SCF's by `{deviation:.1e}` Eh."
        )
    }
}

/// The UHF determinant a `uno` selection read, and what it took from it.
fn uno_paragraph(out: &mut String, uno: &crate::schema::result::UnoSelectionInfo) {
    let fractional: Vec<String> = uno
        .occupations
        .iter()
        .filter(|&&n| n >= uno.threshold && n <= 2.0 - uno.threshold)
        .map(|n| format!("`{n:.4}`"))
        .collect();
    let _ = writeln!(
        out,
        "UNO selection: a UHF determinant of energy `{:.10}` Eh with ⟨S²⟩ = `{:.4}`, reached in \
         `{}` iterations after following `{}` instabilit{} (lowest eigenvalue of the final \
         stability analysis `{:.2e}`). Natural occupations at least `{}` from both 0 and 2, the \
         active orbitals: {}. The orbitals left out hold `{:.2e}` electrons away from an \
         integer filling. The determinant the CASSCF starts from has energy `{:.10}` Eh{}.\n",
        uno.uhf_energy,
        uno.uhf_spin_squared,
        uno.uhf_iterations,
        uno.stability_follows,
        if uno.stability_follows == 1 {
            "y"
        } else {
            "ies"
        },
        uno.stability_lowest_eigenvalue,
        uno.threshold,
        fractional.join(", "),
        uno.excluded_electrons,
        uno.determinant_energy,
        uno.casci_energy.map_or_else(String::new, |energy| format!(
            ", and the CASCI in these orbitals `{energy:.10}` Eh"
        )),
    );
}

/// The pair-density functional energies of an MC-PDFT job, state by state.
fn pair_density_paragraph(out: &mut String, pdft: &crate::schema::result::PairDensityInfo) {
    let _ = writeln!(
        out,
        "MC-PDFT: on-top functional `{}` (asked for as `{}`), `λ = {}` of the CASSCF energy \
         mixed in, integrated on `{}` radial shells at angular degree `{}`{}{}.\n",
        pdft.functional,
        pdft.on_top,
        pdft.lambda,
        pdft.grid.radial,
        pdft.grid.angular_degree,
        if pdft.grid.prune { ", pruned" } else { "" },
        pdft.grid
            .points
            .map_or_else(String::new, |points| format!(" (`{points}` points)"))
    );
    out.push_str(
        "| state | weight | E / Eh | ΔE / Eh | E(PDFT) / Eh | E(CASSCF) / Eh | E(on-top) / Eh \
         | classical / Eh | ∫ρ |\n\
         |---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    );
    for (index, state) in pdft.states.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {} | `{:.4}` | `{:.10}` | `{:.6}` | `{:.10}` | `{:.10}` | `{:.10}` | `{:.10}` | \
             `{:.6}` |",
            index + 1,
            state.weight,
            state.energy,
            state.excitation_energy,
            state.energy_pdft,
            state.energy_casscf,
            state.on_top_energy,
            state.classical_energy,
            state.grid_electrons
        );
    }
    let _ = writeln!(out, "\nNot estimated: {}.\n", pdft.not_estimated);
}

/// How the second-order energy was evaluated and, for the iterative
/// evaluation, what its iterations did.
fn evaluation_paragraph(out: &mut String, perturbation: &crate::schema::result::PerturbationInfo) {
    let Some(evaluation) = &perturbation.evaluation else {
        return;
    };
    let _ = write!(out, "Evaluation: `{evaluation}`");
    if let Some(solve) = &perturbation.solver {
        let _ = write!(
            out,
            " — the first-order equations over `{}` unknown{} converged in `{}` \
             conjugate-gradient iteration{} to a relative residual of `{:.1e}` (tolerance \
             `{:e}`, in which the energy's error is of second order); the smallest coupled \
             denominator was found in `{}` Lanczos step{} (residual `{:.1e}` Eh). This \
             evaluation finds only the smallest coupled denominator, so at most one is listed \
             above",
            solve.unknowns,
            plural(solve.unknowns),
            solve.iterations,
            plural(solve.iterations),
            solve.residual,
            solve.tolerance,
            solve.denominator_iterations,
            plural(solve.denominator_iterations),
            solve.denominator_residual
        );
    }
    out.push_str(".\n\n");
}

/// Each state of a state average, corrected on its own.
fn perturbed_states(
    out: &mut String,
    reported: &str,
    perturbation: &crate::schema::result::PerturbationInfo,
) {
    if perturbation.states.is_empty() {
        return;
    }
    let _ = writeln!(
        out,
        "Each state of the average corrected on its own in the averaged orbitals \
         (zeroth-order Hamiltonian from the state's own density; no state coupled to \
         another), by {reported}:\n"
    );
    out.push_str(
        "| state | weight | E / Eh | ΔE / Eh |\n\
         |---:|---:|---:|---:|\n",
    );
    for (index, state) in perturbation.states.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {} | `{:.4}` | `{:.10}` | `{:.6}` |",
            index + 1,
            state.weight,
            state.total,
            state.excitation_energy
        );
    }
    out.push('\n');
    if perturbation.states.iter().any(|s| s.uncorrected.is_some()) {
        out.push_str("Before the correction for the shift or regulariser:");
        for (index, state) in perturbation.states.iter().enumerate() {
            if let Some(energy) = state.uncorrected {
                let _ = write!(out, " state {} `{:.10}` Eh;", index + 1, energy.total);
            }
        }
        out.pop();
        out.push_str(".\n\n");
    }
    for (index, state) in perturbation.states.iter().enumerate() {
        let _ = writeln!(out, "State {}:\n", index + 1);
        baseline_tables(out, &state.baseline);
    }
}

/// A square matrix as a table, one row per line.
fn matrix_table(out: &mut String, corner: &str, column: &str, rows: &[Vec<f64>]) {
    let _ = write!(out, "| {corner} |");
    for k in 0..rows.first().map_or(0, Vec::len) {
        let _ = write!(out, " {column} {} |", k + 1);
    }
    out.push_str("\n|---:|");
    for _ in 0..rows.first().map_or(0, Vec::len) {
        out.push_str("---:|");
    }
    out.push('\n');
    for (index, row) in rows.iter().enumerate() {
        let _ = write!(out, "| {} |", index + 1);
        for value in row {
            let _ = write!(out, " `{value:.10}` |");
        }
        out.push('\n');
    }
    out.push('\n');
}

/// The multi-state CASPT2 treatment of a state average: the states it
/// couples, the effective Hamiltonian and what its diagonalisation gave.
fn multistate_paragraph(out: &mut String, multistate: &crate::schema::result::MultiStateInfo) {
    let _ = writeln!(
        out,
        "Multi-state treatment: {} (`{}`{}), in the determinant frame. The effective \
         Hamiltonian over the references is not symmetric; its symmetric part ½(H + Hᵀ) is \
         what is diagonalised (this implementation's choice), and the largest `|H_ab − H_ba|` \
         before that was `{:.3e}` Eh.\n",
        multistate.method,
        multistate.variant,
        multistate
            .exponent
            .map_or_else(String::new, |zeta| format!(", exponent `{zeta}` Eh⁻²")),
        multistate.asymmetry
    );
    out.push_str(
        "| state | E(CAS) / Eh | reference's CASPT2 / Eh | multi-state E / Eh | ΔE / Eh |\n\
         |---:|---:|---:|---:|---:|\n",
    );
    let lowest = multistate.energies.first().copied().unwrap_or(0.0);
    for (index, energy) in multistate.energies.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {} | `{:.10}` | `{:.10}` | `{:.10}` | `{:.6}` |",
            index + 1,
            multistate
                .cas_energies
                .get(index)
                .copied()
                .unwrap_or(f64::NAN),
            multistate.diagonal.get(index).copied().unwrap_or(f64::NAN),
            energy,
            energy - lowest
        );
    }
    out.push_str("\nEffective Hamiltonian over the references, symmetrised, Eh:\n\n");
    matrix_table(
        out,
        "reference",
        "reference",
        &multistate.effective_hamiltonian,
    );
    if multistate.variant != "ms" {
        out.push_str(
            "References over the CAS states (the rotation that diagonalises the \
             state-averaged Fock operator in the model space):\n\n",
        );
        matrix_table(out, "CAS state", "reference", &multistate.rotation);
    }
    if let Some(weights) = &multistate.weights {
        out.push_str(
            "Dynamical weights (row: the reference whose Fock operator is built; column: \
             the reference whose density enters):\n\n",
        );
        matrix_table(out, "reference", "density", weights);
    }
    out.push_str("Multi-state functions over the CAS states (columns):\n\n");
    matrix_table(out, "CAS state", "state", &multistate.mixing);
}

fn determinants(out: &mut String, list: &[crate::schema::result::LeadingDeterminant]) {
    if list.is_empty() {
        return;
    }
    out.push_str(
        "Leading determinants (one character per active orbital: 2 doubly occupied, a alpha, \
         b beta, 0 empty):",
    );
    for determinant in list {
        let _ = write!(
            out,
            " `{}` `{:+.5}`;",
            determinant.occupation, determinant.coefficient
        );
    }
    out.pop();
    out.push_str(".\n\n");
}

fn occupations(out: &mut String, list: &[f64]) {
    out.push_str("Natural occupations:");
    for value in list {
        let _ = write!(out, " `{value:.4}`");
    }
    out.push_str(".\n\n");
}

fn casscf_paragraph(out: &mut String, casscf: &CasscfInfo, expected: f64) {
    let _ = write!(
        out,
        "CASSCF: converged in `{}` macro-iteration{} over `{}` orbital rotation{}, orbital \
         gradient norm `{:.2e}`",
        casscf.iterations,
        if casscf.iterations == 1 { "" } else { "s" },
        casscf.rotations,
        plural(casscf.rotations),
        casscf.gradient_norm
    );
    if let Some(lowest) = casscf.lowest_curvature {
        let _ = write!(out, ", lowest orbital curvature `{lowest:.4}` Eh");
    }
    let _ = writeln!(
        out,
        "; E(core) `{:.10}` Eh, E(active) `{:.10}` Eh, E(nuc) `{:.10}` Eh. ⟨S²⟩ = `{:.4}` \
         against `{:.4}` for the multiplicity requested.\n",
        casscf.energy_core,
        casscf.energy_active,
        casscf.energy_nuclear,
        casscf.spin_squared,
        expected
    );
    occupations(out, &casscf.natural_occupations);
    if !casscf.start_retained.is_empty() {
        let kept: Vec<String> = casscf
            .start_retained
            .iter()
            .map(|fraction| format!("{fraction:.3}"))
            .collect();
        let _ = writeln!(
            out,
            "Fraction of each starting active orbital still in the optimised active space: \
             `{}`.\n",
            kept.join(" ")
        );
    }
    determinants(out, &casscf.leading_determinants);
    states_table(out, casscf);
    if let Some(selected) = &casscf.selected {
        selected_paragraph(out, selected);
    }
}

/// The determinant selection of a CASSCF on a selected wavefunction: the
/// final space against the sector, the spaces the orbitals were optimised
/// on, and the second-order correction as a post-correction.
fn selected_paragraph(out: &mut String, selected: &SelectedCasscfInfo) {
    let _ = writeln!(
        out,
        "Selected wavefunction ({}, ε₁ = `{:e}` Eh{}): the orbitals are optimised for the \
         variational state of `{}` of the sector's `{}` determinant{}{}, after `{}` \
         reselection{}; `{}` active–active rotation{} optimised; residual norm `{:.2e}` Eh. \
         E(CASSCF) above is `E_var`, the quantity minimised.\n",
        selected.criterion,
        selected.epsilon1,
        if selected.spin_closure {
            ", closed under spin flips"
        } else {
            ""
        },
        selected.dimension,
        selected.sector_dimension,
        if selected.sector_dimension == 1 {
            ""
        } else {
            "s"
        },
        if selected.complete {
            " (the complete active space)"
        } else {
            ""
        },
        selected.reselections,
        plural(selected.reselections as usize),
        selected.active_rotations,
        plural(selected.active_rotations),
        selected.residual_norm
    );
    out.push_str(
        "| space | determinants | added | rotations | E at selection / Eh | E converged / Eh | \
         iterations |\n|---|---|---|---|---|---|---|\n",
    );
    for (index, cycle) in selected.cycles.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {} | `{}` | `{}` | `{}` | `{:.10}` | `{:.10}` | `{}` |",
            index + 1,
            cycle.dimension,
            cycle.added,
            cycle.rotations,
            cycle.energy_selected,
            cycle.energy_converged,
            cycle.iterations
        );
    }
    out.push('\n');
    if let Some(pt2) = &selected.pt2 {
        let _ = writeln!(
            out,
            "Second-order correction on the converged orbitals (ε₂ = `{:e}` Eh, `{}` external \
             determinant{}): E_PT2 = `{:.10}` Eh, E_var + E_PT2 = `{:.10}` Eh. A \
             post-correction: it is not in the energy reported, and the orbitals are not \
             stationary for it.\n",
            selected.epsilon2,
            pt2.external_determinants,
            plural(pt2.external_determinants),
            pt2.energy_pt2,
            pt2.energy_total
        );
    }
}

/// The states of a state average, one line each.
fn states_table(out: &mut String, casscf: &CasscfInfo) {
    if casscf.states.is_empty() {
        return;
    }
    let _ = writeln!(
        out,
        "State average over `{}` state{}: the orbitals minimise the weighted average \
         `{:.10}` Eh; the energies, natural occupations and E(active) above are the \
         averaged ones, ⟨S²⟩ and the determinants the lowest state's.\n",
        casscf.states.len(),
        plural(casscf.states.len()),
        casscf.energy_total
    );
    if let (Some(lowest), Some(escapes)) = (casscf.relaxed_curvature, casscf.saddle_escapes) {
        let _ = writeln!(
            out,
            "Relaxed check: the lowest curvature with the states re-solved is `{lowest:.4}` \
             Eh (central differences of the gradient), after `{escapes}` saddle point{} of the \
             relaxed energy left along its descending mode.\n",
            plural(escapes as usize)
        );
    }
    out.push_str(
        "| state | weight | E / Eh | ΔE / Eh | ⟨S²⟩ |\n\
         |---:|---:|---:|---:|---:|\n",
    );
    for (index, state) in casscf.states.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {} | `{:.4}` | `{:.10}` | `{:.6}` | `{:.4}` |",
            index + 1,
            state.weight,
            state.energy_total,
            state.excitation_energy,
            state.spin_squared
        );
    }
    out.push('\n');
}

fn baseline_tables(out: &mut String, baseline: &[BaselineEntry]) {
    out.push_str(
        "| method | E / Eh | E(2) / Eh | smallest denominator / Eh | reference weight |\n\
         |---|---:|---:|---:|---:|\n",
    );
    for entry in baseline {
        let _ = write!(out, "| {} | `{:.10}` |", entry.method, entry.total);
        if entry.classes.is_empty() {
            out.push_str(" | | |\n");
            continue;
        }
        let _ = write!(out, " `{:.10}` |", entry.correction);
        match entry.smallest_denominator {
            Some(value) => {
                let _ = write!(out, " `{value:.4}` |");
            }
            None => out.push_str(" |"),
        }
        match entry.reference_weight {
            Some(value) => {
                let _ = writeln!(out, " `{value:.4}` |");
            }
            None => out.push_str(" |\n"),
        }
    }
    out.push('\n');

    let with_classes: Vec<&BaselineEntry> = baseline
        .iter()
        .filter(|entry| !entry.classes.is_empty())
        .collect();
    let Some(first) = with_classes.first() else {
        return;
    };
    out.push_str("Second-order energy by class, in Eh:\n\n| class |");
    for entry in &with_classes {
        let _ = write!(out, " {} |", entry.method);
    }
    out.push_str("\n|---|");
    for _ in &with_classes {
        out.push_str("---:|");
    }
    out.push('\n');
    for (index, class) in first.classes.iter().enumerate() {
        let _ = write!(out, "| {} |", class.class);
        for entry in &with_classes {
            match entry.classes.get(index) {
                Some(value) => {
                    let _ = write!(out, " `{:.10}` |", value.energy);
                }
                None => out.push_str(" |"),
            }
        }
        out.push('\n');
    }
    out.push('\n');
}

fn selected_ci_paragraph(out: &mut String, sci: &SelectedCiInfo, expected: f64) {
    let selected = sci.dimensions.last().copied().unwrap_or(0);
    let _ = write!(
        out,
        "Selected CI ({}, ε₁ = `{:e}` Eh, ε₂ = `{:e}` Eh): `{}` of `{}` determinants selected \
         in `{}` iteration{} (",
        sci.criterion,
        sci.epsilon1,
        sci.epsilon2,
        selected,
        sci.sector_dimension,
        sci.dimensions.len(),
        plural(sci.dimensions.len())
    );
    for (index, dimension) in sci.dimensions.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "`{dimension}`");
    }
    let _ = write!(
        out,
        "){}. E(var) `{:.10}` Eh, E(PT2) `{:.10}` Eh, E(var) + E(PT2) `{:.10}` Eh — the last is \
         **E**, and is not variational unless E(PT2) is zero. The perturbative stage summed \
         `{}` external determinant{}",
        if sci.complete {
            ": the whole sector, so this is full CI in these orbitals"
        } else {
            ""
        },
        sci.energy_variational,
        sci.energy_pt2,
        sci.energy_total,
        sci.external_determinants,
        plural(sci.external_determinants)
    );
    if let Some(smallest) = sci.smallest_denominator {
        let _ = write!(out, ", smallest denominator `{smallest:.4}` Eh");
    }
    let _ = writeln!(
        out,
        "; final residual `{:.2e}` Eh. ⟨S²⟩ = `{:.4}` against `{:.4}` for the multiplicity \
         requested.\n",
        sci.residual_norm, sci.spin_squared, expected
    );
    if !sci.states_below.is_empty() {
        out.push_str(
            "**States met below the one returned**, which the starting determinant does not \
             overlap:",
        );
        for value in &sci.states_below {
            let _ = write!(out, " `{value:.10}` Eh;");
        }
        out.pop();
        out.push_str(".\n\n");
    }
    selected_ci_options(out, sci);
    occupations(out, &sci.natural_occupations);
    determinants(out, &sci.leading_determinants);
}

/// What the opt-in controls of a selected CI did: the batches and the
/// sampled tail of the perturbative stage, the spin closure, the pairwise
/// search and the extrapolation ladder. Nothing for a job that asked for
/// none of them.
fn selected_ci_options(out: &mut String, sci: &SelectedCiInfo) {
    if let Some(pt2) = &sci.pt2 {
        if let Some(batch) = pt2.batch {
            let _ = writeln!(
                out,
                "Perturbative stage in batches of at most `{batch}` external determinants: \
                 `{}` batch{} in `{}` expansion{} of the selected space; the energy is the \
                 unbatched one to the bit.\n",
                pt2.batches,
                if pt2.batches == 1 { "" } else { "es" },
                pt2.passes,
                plural(pt2.passes)
            );
        }
        if let Some(tail) = &pt2.tail {
            let _ = writeln!(
                out,
                "**Semistochastic E(PT2)**: deterministic part `{:.10}` Eh screened at ε_d = \
                 `{:e}` Eh, sampled tail `{:.3e}` ± `{:.1e}` Eh (one standard error) over `{}` \
                 samples of `{}` determinants, seed `{}`; the largest sample reached `{}` \
                 external determinants. E(PT2) and **E** above carry that statistical error; \
                 the same seed gives the same bits.\n",
                tail.deterministic,
                tail.epsilon_deterministic,
                tail.correction,
                tail.standard_error,
                tail.samples,
                tail.draws,
                tail.seed,
                tail.largest_sample
            );
        }
    }
    if let Some(closure) = &sci.spin_closure {
        let _ = writeln!(
            out,
            "Selected space closed under spin flips: `{}` determinant{} entered only as \
             partners of selected ones.\n",
            closure.closure_determinants,
            plural(closure.closure_determinants)
        );
    }
    if let Some(found) = &sci.extrapolation {
        let _ = writeln!(
            out,
            "**Extrapolation** of E(var) + E(PT2) to E(PT2) = 0 over `{}` rungs: `{:.10}` Eh \
             (slope `{:.4}`, residual rms `{:.2e}` Eh, largest `{:.2e}` Eh, `{:.2e}` Eh beyond \
             the rung of smallest correction) — a fit, not a bound, and not **E**. {}\n",
            found.rungs.len(),
            found.energy,
            found.slope,
            found.residual_rms,
            found.residual_max,
            found.distance,
            found.note
        );
        out.push_str(
            "| ε₁ / Eh | determinants | E(var) / Eh | E(PT2) / Eh | E(var) + E(PT2) / Eh |\n\
             |---:|---:|---:|---:|---:|\n",
        );
        for rung in &found.rungs {
            let _ = writeln!(
                out,
                "| `{:e}` | `{}` | `{:.10}` | `{:.10}` | `{:.10}` |",
                rung.epsilon1,
                rung.dimension,
                rung.energy_variational,
                rung.energy_pt2,
                rung.energy_total
            );
        }
        out.push('\n');
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::result::{
        ClassEnergy, LeadingDeterminant, LevelShiftInfo, MultireferenceSpace, PerturbationInfo,
        SmallDenominator,
    };

    fn casscf_block() -> MultireferenceInfo {
        MultireferenceInfo {
            pdft: None,
            uno: None,
            integral_symmetry: None,
            factorization: None,
            selected_space: None,
            method: "CASSCF".into(),
            reported: "CASSCF".into(),
            space: MultireferenceSpace {
                electrons: 2,
                orbitals: 2,
                core_orbitals: 4,
                frozen_core: 1,
                selection: "window".into(),
                alpha: 1,
                beta: 1,
            },
            spin_squared_expected: 0.0,
            reference_energy_deviation: 2e-12,
            casscf: Some(CasscfInfo {
                energy_total: -75.985_123_456_7,
                energy_core: -83.5,
                energy_active: -1.685_123_456_7,
                energy_nuclear: 9.2,
                iterations: 7,
                gradient_norm: 3.2e-7,
                lowest_curvature: Some(0.4321),
                rotations: 18,
                natural_occupations: vec![1.9732, 0.0268],
                spin_squared: 0.0,
                leading_determinants: vec![
                    LeadingDeterminant {
                        occupation: "20".into(),
                        coefficient: 0.993_25,
                    },
                    LeadingDeterminant {
                        occupation: "02".into(),
                        coefficient: -0.116_05,
                    },
                ],
                states: Vec::new(),
                relaxed_curvature: None,
                saddle_escapes: None,
                selected: None,
                start_retained: Vec::new(),
            }),
            baseline: Vec::new(),
            perturbation: None,
            selected_ci: None,
        }
    }

    fn classes(values: [f64; 2]) -> Vec<ClassEnergy> {
        vec![
            ClassEnergy {
                class: "V(0)_ij,ab".into(),
                energy: values[0],
            },
            ClassEnergy {
                class: "V(-1)_a".into(),
                energy: values[1],
            },
        ]
    }

    #[test]
    fn a_casscf_block_renders_its_space_its_convergence_and_its_state() {
        let block = casscf_block();
        let mut table = String::new();
        rows(&mut table, &block);
        assert!(table.is_empty(), "a CASSCF job's E is the CASSCF energy");

        let mut text = String::new();
        detail(&mut text, &block);
        assert!(text.contains(
            "Multireference (CASSCF): `2` active electrons in `2` orbitals chosen by `window`, \
             over `4` core orbitals (`1` frozen), in the sector (Nα, Nβ) = (`1`, `1`). **E** \
             is CASSCF; E(corr) is that total less E(scf)"
        ));
        assert!(text.contains("differs from the SCF's by `2.0e-12` Eh."));
        assert!(text.contains(
            "CASSCF: converged in `7` macro-iterations over `18` orbital rotations, orbital \
             gradient norm `3.20e-7`, lowest orbital curvature `0.4321` Eh; E(core) \
             `-83.5000000000` Eh"
        ));
        assert!(text.contains("⟨S²⟩ = `0.0000` against `0.0000`"));
        assert!(text.contains("Natural occupations: `1.9732` `0.0268`."));
        assert!(text.contains("`20` `+0.99325`; `02` `-0.11605`."));
        assert!(!text.contains("| method |"));
        assert!(!text.contains("Selected CI"));
        assert!(!text.contains("State average"));
    }

    #[test]
    fn a_state_average_renders_one_line_per_state() {
        use crate::schema::result::CasscfState;
        let mut block = casscf_block();
        let casscf = block.casscf.as_mut().expect("casscf");
        casscf.states = vec![
            CasscfState {
                weight: 0.5,
                energy_total: -76.0,
                excitation_energy: 0.0,
                spin_squared: 0.0,
                leading_determinants: Vec::new(),
            },
            CasscfState {
                weight: 0.5,
                energy_total: -75.75,
                excitation_energy: 0.25,
                spin_squared: 0.0,
                leading_determinants: Vec::new(),
            },
        ];
        let mut text = String::new();
        detail(&mut text, &block);
        assert!(text.contains("State average over `2` states"));
        assert!(text.contains("| 1 | `0.5000` | `-76.0000000000` | `0.000000` | `0.0000` |"));
        assert!(text.contains("| 2 | `0.5000` | `-75.7500000000` | `0.250000` | `0.0000` |"));
    }

    #[test]
    fn a_perturbed_state_average_renders_each_state_and_says_the_table_is_averaged() {
        use crate::schema::result::PerturbedState;
        let line = |method: &str, total: f64, correction: f64| BaselineEntry {
            method: method.into(),
            total,
            correction,
            classes: if correction == 0.0 {
                Vec::new()
            } else {
                classes([correction, 0.0])
            },
            smallest_denominator: (correction != 0.0).then_some(0.5),
            reference_weight: None,
        };
        let mut block = casscf_block();
        block.method = "NEVPT2".into();
        block.reported = "SC-NEVPT2".into();
        block.baseline = vec![
            line("CASSCF", -75.875, 0.0),
            line("SC-NEVPT2", -76.025, -0.15),
        ];
        let states = vec![
            PerturbedState {
                uncorrected: None,
                weight: 0.5,
                total: -76.1,
                excitation_energy: 0.0,
                baseline: vec![line("CASSCF", -76.0, 0.0), line("SC-NEVPT2", -76.1, -0.1)],
                small_denominators: Vec::new(),
                solver: None,
            },
            PerturbedState {
                uncorrected: None,
                weight: 0.5,
                total: -75.95,
                excitation_energy: 0.15,
                baseline: vec![line("CASSCF", -75.75, 0.0), line("SC-NEVPT2", -75.95, -0.2)],
                small_denominators: Vec::new(),
                solver: None,
            },
        ];
        block.perturbation = Some(PerturbationInfo {
            regularizer: None,
            uncorrected: None,
            evaluation: None,
            solver: None,
            states,
            contraction: Some("sc".into()),
            shift: None,
            ipea_shift: None,
            small_denominator_threshold: 0.1,
            small_denominators: Vec::new(),
            quasidegenerate: None,
            multistate: None,
            intermediates: None,
        });
        let mut text = String::new();
        detail(&mut text, &block);
        assert!(text.contains("Baseline of the state average: each line the weighted average"));
        assert!(text.contains("| SC-NEVPT2 | `-76.0250000000` | `-0.1500000000` |"));
        assert!(text.contains("corrected on its own in the averaged orbitals"));
        assert!(text.contains("| 2 | `0.5000` | `-75.9500000000` | `0.150000` |"));
        assert!(text.contains("State 2:\n\n| method |"));
        assert!(text.contains("| SC-NEVPT2 | `-75.9500000000` | `-0.2000000000` |"));
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one block written out member by member, and the lines it renders"
    )]
    fn a_perturbation_block_renders_the_baseline_as_a_table_with_its_classes() {
        let mut block = casscf_block();
        block.method = "NEVPT2".into();
        block.reported = "PC-NEVPT2".into();
        block.baseline = vec![
            BaselineEntry {
                method: "CASSCF".into(),
                total: -75.985_123_456_7,
                correction: 0.0,
                classes: Vec::new(),
                smallest_denominator: None,
                reference_weight: None,
            },
            BaselineEntry {
                method: "SC-NEVPT2".into(),
                total: -76.0,
                correction: -0.014_876_543_3,
                classes: classes([-0.01, -0.004_876_543_3]),
                smallest_denominator: Some(0.8123),
                reference_weight: Some(0.9876),
            },
            BaselineEntry {
                method: "PC-NEVPT2".into(),
                total: -76.001,
                correction: -0.015_876_543_3,
                classes: classes([-0.01, -0.005_876_543_3]),
                smallest_denominator: Some(0.7999),
                reference_weight: Some(0.9871),
            },
        ];
        block.perturbation = Some(PerturbationInfo {
            regularizer: None,
            uncorrected: None,
            evaluation: None,
            solver: None,
            states: Vec::new(),
            contraction: Some("pc".into()),
            shift: None,
            ipea_shift: None,
            small_denominator_threshold: 0.1,
            small_denominators: Vec::new(),
            quasidegenerate: None,
            multistate: None,
            intermediates: None,
        });
        let mut table = String::new();
        rows(&mut table, &block);
        assert_eq!(
            table,
            "| E(CASSCF) | `-75.9851234567` | Eh | |\n| E(2) | `-0.0158765433` | Eh | |\n"
        );

        let mut text = String::new();
        detail(&mut text, &block);
        assert!(text.contains(
            "| method | E / Eh | E(2) / Eh | smallest denominator / Eh | reference weight |\n\
             |---|---:|---:|---:|---:|\n\
             | CASSCF | `-75.9851234567` | | | |\n\
             | SC-NEVPT2 | `-76.0000000000` | `-0.0148765433` | `0.8123` | `0.9876` |\n\
             | PC-NEVPT2 | `-76.0010000000` | `-0.0158765433` | `0.7999` | `0.9871` |\n"
        ));
        assert!(text.contains(
            "| class | SC-NEVPT2 | PC-NEVPT2 |\n|---|---:|---:|\n\
             | V(0)_ij,ab | `-0.0100000000` | `-0.0100000000` |\n\
             | V(-1)_a | `-0.0048765433` | `-0.0058765433` |\n"
        ));
        assert!(text.contains("NEVPT2: the `pc` contraction is the one reported"));
        assert!(!text.contains("IPEA"));

        // CASPT2 states its shift, the IPEA shift it does not offer, and an
        // intruder when it has one.
        block.method = "CASPT2".into();
        block.reported = "CASPT2 (real shift 0.3)".into();
        block.baseline.truncate(2);
        block.baseline[1].method = "CASPT2 (real shift 0.3)".into();
        block.perturbation = Some(PerturbationInfo {
            regularizer: None,
            uncorrected: None,
            evaluation: None,
            solver: None,
            states: Vec::new(),
            contraction: None,
            shift: Some(LevelShiftInfo {
                kind: "real".into(),
                value: 0.3,
            }),
            ipea_shift: Some(0.0),
            small_denominator_threshold: 0.1,
            small_denominators: vec![SmallDenominator {
                value: 0.0432,
                contribution: -0.0012,
                class: "V(-1)_a".into(),
            }],
            quasidegenerate: None,
            multistate: None,
            intermediates: None,
        });
        let mut text = String::new();
        detail(&mut text, &block);
        assert!(text.contains("CASPT2: level shift real `0.3` Eh; IPEA shift `0`"));
        assert!(text.contains(
            "`0.0432` Eh in V(-1)_a contributing `-1.200e-3` Eh. **An intruder state, or close \
             to one.**"
        ));
        block.perturbation = Some(PerturbationInfo {
            regularizer: None,
            uncorrected: None,
            evaluation: None,
            solver: None,
            states: Vec::new(),
            contraction: None,
            shift: Some(LevelShiftInfo {
                kind: "none".into(),
                value: 0.0,
            }),
            ipea_shift: Some(0.0),
            small_denominator_threshold: 0.1,
            small_denominators: Vec::new(),
            quasidegenerate: None,
            multistate: None,
            intermediates: None,
        });
        let mut text = String::new();
        detail(&mut text, &block);
        assert!(text.contains("CASPT2: level shift none; IPEA shift `0`"));
        assert!(text.contains("unshifted: none."));
    }

    #[test]
    fn a_selected_ci_block_says_which_energy_is_reported_and_what_lies_below() {
        let mut block = casscf_block();
        block.method = "SCI".into();
        block.reported = "SCI E_var + E_PT2".into();
        block.space.selection = "full".into();
        block.casscf = None;
        block.selected_ci = Some(SelectedCiInfo {
            pt2: None,
            spin_closure: None,
            extrapolation: None,
            criterion: "heat-bath".into(),
            epsilon1: 1e-4,
            epsilon2: 1e-8,
            energy_variational: -75.98,
            energy_pt2: -0.0012,
            energy_total: -75.9812,
            dimensions: vec![1, 24, 61],
            sector_dimension: 441,
            complete: false,
            external_determinants: 380,
            smallest_denominator: Some(0.6543),
            spin_squared: 0.0021,
            natural_occupations: vec![1.98, 0.02],
            residual_norm: 4.2e-9,
            states_below: vec![-76.1],
            leading_determinants: vec![LeadingDeterminant {
                occupation: "ab".into(),
                coefficient: 0.7,
            }],
        });
        let mut table = String::new();
        rows(&mut table, &block);
        assert_eq!(
            table,
            "| E(var) | `-75.9800000000` | Eh | |\n| E(PT2) | `-0.0012000000` | Eh | |\n"
        );
        let mut text = String::new();
        detail(&mut text, &block);
        assert!(text.contains(
            "Selected CI (heat-bath, ε₁ = `1e-4` Eh, ε₂ = `1e-8` Eh): `61` of `441` \
             determinants selected in `3` iterations (`1`, `24`, `61`)."
        ));
        assert!(text.contains("E(var) + E(PT2) `-75.9812000000` Eh — the last is **E**"));
        assert!(text.contains("`380` external determinants, smallest denominator `0.6543` Eh"));
        assert!(text.contains("⟨S²⟩ = `0.0021` against `0.0000`"));
        assert!(text.contains("**States met below the one returned**"));
        assert!(text.contains("`-76.1000000000` Eh."));
        assert!(text.contains("`ab` `+0.70000`."));
        assert!(!text.contains("CASSCF:"));
    }
}
