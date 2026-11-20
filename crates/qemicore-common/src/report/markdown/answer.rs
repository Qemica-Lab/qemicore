//! The answer block of a report: what a `rate`, `equilibrium`, `pka` or
//! `redox` job reports in place of an energy table.
//!
//! A view of [`AnswerInfo`] and of nothing else. The answer leads, in its own
//! units and with both sides of its interval, because the interval of a rate
//! or an equilibrium constant is not symmetric and a single `±` would
//! misstate it; the energy that governs it follows, since that is what a
//! better calculation improves.

use std::fmt::Write as _;

use crate::schema::result::{AnswerInfo, AnswerValue};
use crate::units::Energy;

/// A number in the notation its kind is read in: an exponent for a rate or
/// an equilibrium constant, which span decades, and fixed decimals for a pKa
/// or a potential.
fn number(kind: &str, value: f64) -> String {
    if matches!(kind, "rate" | "equilibrium") {
        format!("{value:.6e}")
    } else {
        format!("{value:.4}")
    }
}

fn row(out: &mut String, kind: &str, name: &str, value: &AnswerValue) {
    if value.minus.is_finite() && value.plus.is_finite() {
        let _ = writeln!(
            out,
            "| {name} | `{}` | `{}` | `{}` | {} |",
            number(kind, value.value),
            number(kind, value.minus),
            number(kind, value.plus),
            value.units
        );
    } else {
        let _ = writeln!(
            out,
            "| {name} | `{}` | not estimated | not estimated | {} |",
            number(kind, value.value),
            value.units
        );
    }
}

fn kcal(hartree: f64) -> f64 {
    Energy::hartree(hartree).as_kcal_per_mol()
}

/// The lines the front matter carries for an answer job.
pub(super) fn front_matter(out: &mut String, block: &AnswerInfo) {
    let _ = writeln!(out, "answer   = {:?}", block.answer.label);
    if block.answer.value.is_finite() {
        let _ = writeln!(out, "value    = {:e}", block.answer.value);
    } else {
        let _ = writeln!(out, "value    = \"{}\"", block.answer.value);
    }
    let _ = writeln!(out, "unit     = {:?}", block.answer.units);
}

/// The whole answer section.
pub(super) fn render(out: &mut String, block: &AnswerInfo) {
    let kind = block.kind.as_str();
    out.push_str("## Answer\n\n");
    out.push_str("| quantity | value | − | + | unit |\n|---|---:|---:|---:|---|\n");
    row(
        out,
        kind,
        &format!("**{}**", block.answer.label),
        &block.answer,
    );
    let energy = &block.free_energy;
    if energy.minus.is_finite() && energy.plus.is_finite() {
        let _ = writeln!(
            out,
            "| {} | `{:.4}` | `{:.4}` | `{:.4}` | kcal/mol |",
            energy.label,
            kcal(energy.value),
            kcal(energy.minus),
            kcal(energy.plus)
        );
    } else {
        let _ = writeln!(
            out,
            "| {} | `{:.4}` | not estimated | not estimated | kcal/mol |",
            energy.label,
            kcal(energy.value)
        );
    }
    if let Some(equilibrium) = &block.equilibrium {
        row(out, kind, "K_c", &equilibrium.concentration_constant);
        if let Some(pressure) = &equilibrium.pressure_constant {
            row(out, kind, "K_p", pressure);
        }
    }
    if let Some(redox) = &block.redox {
        row(out, kind, "E(absolute)", &redox.absolute);
    }
    out.push('\n');
    let basis = match (block.basis, block.omitted.is_empty()) {
        (_, false) => "no interval: contributions to the error were named and not estimated".into(),
        (Some(basis), true) => format!(
            "confidence basis `{}`, the weakest among the inputs",
            basis.tag()
        ),
        (None, true) => {
            "no error terms were supplied, so the interval is zero by assumption".into()
        }
    };
    let _ = writeln!(
        out,
        "Route: {}. T = `{}` K. Standard state: {}. No electronic structure was computed: the \
         answer is a function of the thermochemistry the job supplied. The interval is the \
         inputs' error terms carried through the relation (`{}`), distinct sources combined by \
         `{:?}`; {basis}.\n",
        block.route, block.temperature, block.standard_state, block.propagation, block.combination
    );
    if !block.omitted.is_empty() {
        let _ = writeln!(out, "Unestimated: {}.\n", block.omitted.join("; "));
    }
    parts(out, block);
    contributions(out, block);
    target(out, block);
    out.push_str("| species | role | G / Eh | standard state | run |\n|---|---|---:|---|---|\n");
    for species in &block.species {
        let _ = writeln!(
            out,
            "| {} | {} | `{:.10}` | {} | {} |",
            species.label,
            species.role,
            species.gibbs,
            species.standard_state,
            species
                .run_id
                .as_deref()
                .map_or_else(String::new, |id| format!("`{id}`"))
        );
    }
    out.push('\n');
}

/// The paragraph of whichever relation the answer came from.
fn parts(out: &mut String, block: &AnswerInfo) {
    if let Some(rate) = &block.rate {
        let _ = writeln!(
            out,
            "Rate: molecularity `{}`; ΔH‡ `{:.4}` kcal/mol, ΔS‡ `{:.4}` cal/(mol·K), \
             zero-point-corrected forward barrier `{:.4}` kcal/mol{}; k_BT/h `{:.6e}` s⁻¹, \
             standard concentration `{:.6e}` mol/L, path degeneracy `{}` ({}). Tunnelling \
             `{}`: κ = `{:.6}`{}. Arrhenius at this temperature: E_a `{:.4}` kcal/mol (of which \
             `{:.4}` from κ(T), {}), A `{:.6e}` in the rate constant's units.{}\n",
            rate.molecularity,
            kcal(rate.enthalpy_of_activation),
            kcal(rate.entropy_of_activation) * 1000.0,
            kcal(rate.forward_barrier),
            rate.reverse_barrier
                .map_or_else(String::new, |barrier| format!(
                    ", reverse `{:.4}` kcal/mol",
                    kcal(barrier)
                )),
            rate.frequency_factor,
            rate.standard_concentration,
            rate.path_degeneracy,
            rate.symmetry,
            rate.tunnelling,
            rate.transmission,
            rate.reduced_frequency
                .map_or_else(String::new, |u| format!(" at hν‡/k_BT = `{u:.4}`")),
            kcal(rate.activation_energy),
            kcal(rate.tunnelling_activation_term),
            rate.tunnelling_derivative,
            rate.prefactor,
            rate.cm3_per_molecule_second
                .map_or_else(String::new, |[lower, value, upper]| format!(
                    " In cm³ molecule⁻¹ s⁻¹: `{value:.6e}` (`{lower:.6e}` to `{upper:.6e}`)."
                )),
        );
    }
    if let Some(equilibrium) = &block.equilibrium {
        let _ = writeln!(
            out,
            "Equilibrium: ΔH° `{:.4}` kcal/mol, ΔS° `{:.4}` cal/(mol·K), Δν = `{}`; \
             d ln K/dT = `{:.6e}` K⁻¹.\n",
            kcal(equilibrium.enthalpy),
            kcal(equilibrium.entropy) * 1000.0,
            equilibrium.delta_nu,
            equilibrium.van_t_hoff_slope
        );
    }
    if let Some(acidity) = &block.acidity {
        let _ = writeln!(
            out,
            "Acidity: net standard-state correction `{:.4}` kcal/mol{}.\n",
            kcal(acidity.standard_state_correction),
            acidity.proton_free_energy.map_or_else(
                || "; the proton cancels on the relative cycle".to_owned(),
                |g| format!(
                    "; the proton's free energy in solution as used `{:.4}` kcal/mol",
                    kcal(g)
                )
            )
        );
    }
    if let Some(redox) = &block.redox {
        let _ = writeln!(
            out,
            "Redox: `{}` electron{} against {}; electron convention `{}` \
             (G(e⁻) = `{:.6e}` Eh).\n",
            redox.electrons,
            if redox.electrons == 1 { "" } else { "s" },
            redox.reference,
            redox.electron_convention,
            redox.electron_free_energy
        );
    }
}

/// The dominant-term table, in the answer's units.
fn contributions(out: &mut String, block: &AnswerInfo) {
    if !block.contributions.is_empty() {
        out.push_str("| source | kind | basis | at upper | at lower | share | |\n");
        out.push_str("|---|---|---|---:|---:|---:|---|\n");
        for contribution in &block.contributions {
            let marker = if block.dominant.as_deref() == Some(contribution.id.as_str()) {
                "**dominant**"
            } else {
                ""
            };
            let share = if contribution.fraction.is_finite() {
                format!("`{:.3}`", contribution.fraction)
            } else {
                "not estimated".to_owned()
            };
            let _ = writeln!(
                out,
                "| `{}` | {:?} | {} | `{:+.4e}` | `{:+.4e}` | {share} | {marker} |",
                contribution.id,
                contribution.kind,
                contribution.basis.tag(),
                contribution.at_upper,
                contribution.at_lower
            );
        }
        let _ = writeln!(
            out,
            "\nDeviations are in the answer's units ({}); sources that carry one id across \
             species were combined before anything else, so a shared error cancels or adds as \
             the relation dictates.\n",
            block.answer.units
        );
    }
}

/// The verdict on the job's target and the term to improve first.
fn target(out: &mut String, block: &AnswerInfo) {
    if let Some(target) = &block.target {
        let achieved = target.achieved.map_or_else(
            || "the budget is incomplete and has no half-width".to_owned(),
            |achieved| {
                format!(
                    "the budget's half-width is `{:.4}` kcal/mol",
                    kcal(achieved)
                )
            },
        );
        let _ = writeln!(
            out,
            "Target `{}`: a tolerance of `{:.4}` kcal/mol on {}; {achieved} — **{}**.",
            target.requested,
            kcal(target.tolerance),
            block.free_energy.label,
            if target.met { "met" } else { "not met" }
        );
        if let Some(first) = target.requirements.first() {
            let next = match first.required {
                Some(required) => format!(
                    "must come down from `{:.4}` to `{:.4}` kcal/mol with the others unchanged",
                    kcal(first.current),
                    kcal(required)
                ),
                None => format!(
                    "is `{:.4}` kcal/mol, and removing it entirely would still leave `{:.4}` \
                     kcal/mol",
                    kcal(first.current),
                    kcal(first.floor)
                ),
            };
            let _ = writeln!(
                out,
                "The term to improve first is `{}` ({:?}), which {next}.",
                first.id, first.kind
            );
        }
        out.push('\n');
    }
}
