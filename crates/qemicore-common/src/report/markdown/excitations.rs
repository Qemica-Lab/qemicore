//! The excited-state block of a report: what a `task.prop = "excitations"`
//! job adds to the result table and below it.
//!
//! A view of [`ExcitationsInfo`] and of nothing else. The states are rendered
//! as the table they are — one line per state, both units and the wavelength
//! side by side — because a reader compares them down a column. A broadened
//! spectrum is summarised and not printed: its arrays are in the canonical
//! payload, and a report is not a plot.

use std::fmt::Write as _;

use crate::schema::result::{ExcitationFactorization, ExcitationsInfo, ExcitedStateInfo};

/// How many orbital pairs a state's character lists.
const LISTED_PAIRS: usize = 3;

fn plural(count: usize) -> &'static str {
    if count == 1 { "" } else { "s" }
}

/// The row the block adds to the result table: the lowest excitation energy.
pub(super) fn rows(out: &mut String, block: &ExcitationsInfo) {
    if let Some(lowest) = block.states.first() {
        let _ = writeln!(
            out,
            "| ω₁ ({}, {}) | `{:.10}` | Eh | |",
            block.method, lowest.spin, lowest.energy
        );
    }
}

/// What a state is made of, in a cell: the heaviest orbital pairs and, for
/// EOM-CCSD, the singles weight.
fn character(state: &ExcitedStateInfo) -> String {
    let mut text = String::new();
    for pair in state.contributions.iter().take(LISTED_PAIRS) {
        if !text.is_empty() {
            text.push_str(", ");
        }
        let _ = write!(text, "{}→{}", pair.occupied, pair.virtual_orbital);
        match pair.weight {
            Some(weight) => {
                let _ = write!(text, " ({weight:.2})");
            }
            None => {
                let _ = write!(text, " ({:+.3})", pair.amplitude);
            }
        }
    }
    if let Some(weight) = state.singles_weight {
        if !text.is_empty() {
            text.push_str("; ");
        }
        let _ = write!(text, "singles weight {weight:.3}");
    }
    text
}

/// The paragraphs and the table the block adds below the result table.
pub(super) fn detail(out: &mut String, block: &ExcitationsInfo) {
    let approximation = match block.approximation.as_deref() {
        Some("tda") => ", Tamm–Dancoff approximation",
        Some("full") => ", full response",
        _ => "",
    };
    let frozen = block.frozen_core.map_or_else(String::new, |count| {
        format!(", `{count}` frozen core orbital{}", plural(count))
    });
    let _ = writeln!(
        out,
        "Excited states ({}{approximation}; {}): `{}` root{} per spin over `{}` occupied and \
         `{}` virtual orbital{}{frozen}, {} integrals, {} gauge, converged to a residual of \
         `{:.1e}` Eh. **E** is {}; every energy below is an excitation energy measured from \
         it.\n",
        block.method,
        block.spin,
        block.roots,
        plural(block.roots),
        block.occupied,
        block.virtuals,
        plural(block.virtuals),
        block.integrals,
        block.gauge,
        block.tolerance,
        block.ground_state
    );
    table(out, block);
    notes(out, block);
}

/// One line per state, ascending in energy.
fn table(out: &mut String, block: &ExcitationsInfo) {
    out.push_str(
        "| state | spin | ω / Eh | ω / eV | λ / nm | f | residual / Eh | character |\n\
         |---:|---|---:|---:|---:|---:|---:|---|\n",
    );
    for (index, state) in block.states.iter().enumerate() {
        let wavelength = state
            .wavelength_nm
            .map_or_else(|| "—".to_owned(), |nm| format!("`{nm:.2}`"));
        let strength = match (state.spin_forbidden, state.oscillator_strength) {
            (true, _) => "spin-forbidden".to_owned(),
            (false, Some(f)) => format!("`{f:.6}`"),
            (false, None) => "not computed".to_owned(),
        };
        let _ = writeln!(
            out,
            "| {} | {} | `{:.8}` | `{:.4}` | {} | {} | `{:.1e}` | {} |",
            index + 1,
            state.spin,
            state.energy,
            state.energy_ev,
            wavelength,
            strength,
            state.residual,
            character(state)
        );
    }
    out.push('\n');
    out.push_str(
        "Orbitals are zero-based, in energy order; a pair's figure is its weight X² − Y² for a \
         linear-response state and its amplitude for an EOM-CCSD one.\n\n",
    );
}

/// What a factorised EOM-CCSD job's states were computed from, the error the
/// factors put on each excitation energy, and what the route leaves out.
fn factorization(out: &mut String, record: &ExcitationFactorization) {
    let set = &record.factors;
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
    let _ = writeln!(
        out,
        "Factorised integrals (EOM-CCSD): {made}; every excitation energy carries a \
         factorisation term of `{:.1e}` Eh ({}), a heuristic, not a bound. Not computed on this \
         route: {}.\n",
        record.excitation_error, record.excitation_error_label, record.not_computed
    );
}

/// How the states were solved for, the sum rule, the ground state they are
/// built on, the method-error statement and the spectrum's summary.
fn notes(out: &mut String, block: &ExcitationsInfo) {
    for solve in &block.solves {
        let _ = writeln!(
            out,
            "Solve ({}): {}, `{}` iteration{}, `{}` operator application{}.\n",
            solve.spin,
            solve.algorithm,
            solve.iterations,
            if solve.iterations == 1 { "" } else { "s" },
            solve.products,
            plural(solve.products)
        );
    }
    if let Some(sum) = &block.sum_rule {
        let _ = writeln!(
            out,
            "Sum rule (length gauge): the states listed carry Σf = `{:.6}` of `{:.6}` for the \
             complete spectrum in this basis; the reference has `{}` electrons, which the \
             complete sum reaches only in a complete basis.\n",
            sum.recovered, sum.total, sum.electrons
        );
    }
    if let Some(ground) = &block.eom {
        let _ = writeln!(
            out,
            "EOM-CCSD ground state: the amplitude equations re-evaluated at the amplitudes the \
             states are built on leave a residual of `{:.1e}` Eh. A state with a singles weight \
             under `{}` has double-excitation character, which the model lacks the triples to \
             describe.\n",
            ground.amplitude_residual, ground.singles_weight_threshold
        );
    }
    if let Some(record) = &block.factorization {
        factorization(out, record);
    }
    let _ = writeln!(out, "Method error: {}.\n", block.method_error);
    if let Some(spectrum) = &block.spectrum {
        let (first, last) = (
            spectrum.energies_ev.first().copied().unwrap_or(f64::NAN),
            spectrum.energies_ev.last().copied().unwrap_or(f64::NAN),
        );
        let _ = writeln!(
            out,
            "Spectrum: `{}` lines of `{}` eV full width at half maximum, sampled at `{}` points \
             from `{first}` to `{last}` eV as an oscillator-strength density per eV. The width \
             is a display parameter, not a computed linewidth; the arrays are in the canonical \
             payload.\n",
            spectrum.shape,
            spectrum.fwhm_ev,
            spectrum.energies_ev.len()
        );
    }
}
