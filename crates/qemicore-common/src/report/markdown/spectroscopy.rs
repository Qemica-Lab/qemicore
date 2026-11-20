//! The spectroscopy block of a report: NMR shieldings, hyperfine tensors,
//! the spin–orbit-free `g`-shift and spin–orbit couplings.
//!
//! A view of [`SpectroscopyResult`] and of nothing else. Full tensors and
//! every coupling element stay in the canonical payload; what is rendered
//! is what a spectroscopist quotes — isotropic values, principal values and
//! anisotropies, the root-sum-square couplings and the phosphorescence of
//! the lowest triplet — with each property's own budget, in its own unit.

use std::fmt::Write as _;

use crate::schema::spectroscopy::{PropertyBudgetInfo, SocResult, SpectroscopyResult};

fn budget(out: &mut String, errors: &PropertyBudgetInfo) {
    let (_, plus) = errors.budget.total();
    if plus.is_finite() {
        let _ = writeln!(out, "Property budget: `±{plus:.2e}` {}.\n", errors.unit);
    } else {
        let _ = writeln!(
            out,
            "Property budget ({}): not estimated; omitted: {}.\n",
            errors.unit,
            errors.budget.omitted.join("; ")
        );
    }
}

fn soc(out: &mut String, block: &SocResult) {
    out.push_str("## Spin-orbit coupling\n\n");
    let _ = writeln!(
        out,
        "State interaction between `{}` states with the `{}` operator{}{}.\n",
        block.states,
        block.operator,
        block
            .active_space
            .map_or_else(String::new, |[e, o]| format!(", CASCI(`{e}`e, `{o}`o)")),
        block.picture_change.map_or_else(String::new, |c| format!(
            "; X2C picture change of the one-electron operator `{c:.3e}` (relative)"
        ))
    );
    out.push_str("| state | 2S+1 | ΔE / eV |\n|---|---:|---:|\n");
    for level in &block.levels {
        let _ = writeln!(
            out,
            "| {} | `{}` | `{:.4}` |",
            level.label, level.multiplicity, level.energy_ev
        );
    }
    out.push_str("\n| pair | √Σ\\|⟨S M\\|H_SO\\|S′ M′⟩\\|² / cm⁻¹ |\n|---|---:|\n");
    for pair in &block.pairs {
        let _ = writeln!(
            out,
            "| {}–{} | `{:.4}` |",
            pair.bra, pair.ket, pair.root_sum_square_cm
        );
    }
    out.push('\n');
    if let Some(p) = &block.phosphorescence {
        let _ = writeln!(
            out,
            "Lowest triplet {}: sublevel splittings `{}` cm⁻¹, rates `{}` s⁻¹; thermal rate \
             `{:.4e}` s⁻¹ at `{}` K, radiative lifetime {}.\n",
            p.triplet,
            p.sublevels
                .iter()
                .map(|s| format!("{:.4}", s.splitting_cm))
                .collect::<Vec<_>>()
                .join(", "),
            p.sublevels
                .iter()
                .map(|s| format!("{:.4e}", s.rate_per_s))
                .collect::<Vec<_>>()
                .join(", "),
            p.thermal_rate_per_s,
            p.temperature_k,
            p.radiative_lifetime_s
                .map_or_else(|| "infinite".to_owned(), |t| format!("`{t:.4e}` s"))
        );
    }
    budget(out, &block.errors);
}

/// The section.
pub(super) fn render(out: &mut String, block: &SpectroscopyResult) {
    if let Some(nmr) = &block.nmr {
        out.push_str("## NMR shieldings\n\n");
        let _ = writeln!(
            out,
            "{} reference, {} gauge{}, {} response.\n",
            block.reference,
            nmr.gauge,
            nmr.origin_bohr.map_or_else(String::new, |o| format!(
                " at `({:.4}, {:.4}, {:.4})` a₀",
                o[0], o[1], o[2]
            )),
            if nmr.coupled { "coupled" } else { "uncoupled" }
        );
        out.push_str("| atom | σ_iso / ppm | principal / ppm | Δσ / ppm |\n|---|---:|---:|---:|\n");
        for n in &nmr.nuclei {
            let p = &n.principal_ppm;
            let _ = writeln!(
                out,
                "| {} `{}` | `{:.4}` | `{:.4}`, `{:.4}`, `{:.4}` | `{:.4}` |",
                n.element, n.atom, p.isotropic, p.values[0], p.values[1], p.values[2], p.anisotropy
            );
        }
        out.push('\n');
        budget(out, &nmr.errors);
    }
    if let Some(hfc) = &block.hyperfine {
        out.push_str("## Hyperfine coupling\n\n");
        let _ = writeln!(out, "{} reference, S = `{}`.\n", block.reference, hfc.spin);
        out.push_str("| nucleus | A_iso / MHz | principal / MHz |\n|---|---:|---:|\n");
        for n in &hfc.nuclei {
            let p = &n.principal_mhz;
            let _ = writeln!(
                out,
                "| {} `{}` (atom `{}`) | `{:.4}` | `{:.4}`, `{:.4}`, `{:.4}` |",
                n.element,
                n.isotope,
                n.atom,
                n.isotropic_mhz,
                p.values[0],
                p.values[1],
                p.values[2]
            );
        }
        out.push('\n');
        budget(out, &hfc.errors);
    }
    if let Some(g) = &block.gshift
        && let Some(t) = &g.tensor
    {
        out.push_str("## g-tensor\n\n");
        let _ = writeln!(
            out,
            "{} reference, S = `{}`, {} gauge, {} spin-orbit operator, {} response: isotropic \
             Δg `{:.4}` ppt (Δg_RMC `{:.4}` ppt), principal shifts `{:.4}`, `{:.4}`, `{:.4}` ppt. \
             The two-electron gauge correction is omitted.\n",
            block.reference,
            g.spin,
            if g.london { "GIAO" } else { "common-origin" },
            t.spin_orbit,
            if t.coupled { "coupled" } else { "uncoupled" },
            t.isotropic_shift_ppt,
            g.relativistic_mass_ppt,
            t.principal_shift_ppt[0],
            t.principal_shift_ppt[1],
            t.principal_shift_ppt[2]
        );
        budget(out, &g.errors);
    } else if let Some(g) = &block.gshift {
        out.push_str("## g-shift (partial)\n\n");
        let _ = writeln!(
            out,
            "{} reference, S = `{}`: Δg_RMC `{:.4}` ppt, isotropic Δg_RMC + Δg_GC(1e) `{:.4}` \
             ppt ({} gauge). Not a g-tensor: the spin-orbit/orbital-Zeeman term is omitted.\n",
            block.reference,
            g.spin,
            g.relativistic_mass_ppt,
            g.partial_isotropic_ppt,
            if g.london { "GIAO" } else { "common-origin" }
        );
        budget(out, &g.errors);
    }
    if let Some(block) = &block.soc {
        soc(out, block);
    }
}
