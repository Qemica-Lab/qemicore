//! Report sections of these blocks: MP2-F12, molecular and
//! periodic G₀W₀ with the BSE (research track), Born–Oppenheimer molecular
//! dynamics, DFPT at Γ and the non-collinear ground state.
//!
//! Views of their blocks and of nothing else: full arrays — frames,
//! per-state budgets, Born charges — stay in the canonical payload, and
//! what is rendered is what a reader quotes, with the research label where
//! the block carries one.

use std::fmt::Write as _;

use crate::schema::error_term::Budget;
use crate::schema::f12::F12Info;
use crate::schema::gw::{GwResult, PlaneWaveGw};
use crate::schema::materials::{DfptResult, NoncollinearResult};
use crate::schema::md::MdResult;

const EV_PER_HARTREE: f64 = 1.0 / crate::units::HARTREE_PER_EV;

fn budget_text(budget: &Budget) -> String {
    let (_, plus) = budget.total();
    if plus.is_finite() {
        format!("±{plus:.2e}")
    } else {
        "partial".into()
    }
}

/// The molecular blocks of a result that follow its correlated method:
/// MP2-F12 and G0W0 (research track), then the direct RPA and the
/// basis-set correction (`correlation_extras`).
pub(super) fn molecular(out: &mut String, result: &crate::schema::result::CalcResult) {
    if let Some(block) = result.correlation.as_ref().and_then(|c| c.f12.as_deref()) {
        f12(out, block);
    }
    if let Some(block) = &result.gw {
        gw(out, block);
    }
    super::correlation_extras::render(out, result);
}

/// MP2-F12 (`correlation.f12`).
fn f12(out: &mut String, block: &F12Info) {
    out.push_str("## MP2-F12 (research track)\n\n");
    let _ = writeln!(
        out,
        "{}. Geminal exponent `{}` a.u. (STG-6G fit within `{:.1e}`); RI space = orbital basis \
         (`{}` functions) + `{}`, `{}` CABS orbitals of `{}` (smallest retained eigenvalue \
         `{:.2e}`, threshold `{:.0e}`).\n",
        block.approximation,
        block.gamma,
        block.geminal_deviation,
        block.cabs.obs_functions,
        block.cabs.auxiliary,
        block.cabs.retained,
        block.cabs.ri_functions - block.cabs.obs_functions,
        block.cabs.smallest_retained,
        block.cabs.threshold
    );
    out.push_str("| term | Eh |\n|---|---:|\n");
    for (name, value) in [
        ("conventional MP2", block.mp2),
        ("F12 pair correction (3C)", block.f12),
        ("  of which EBC coupling", block.ebc_coupling),
        ("CABS singles", block.cabs_singles),
        ("correlation", block.correlation),
        ("total", block.total),
    ] {
        let _ = writeln!(out, "| {name} | `{value:.10}` |");
    }
    let _ = writeln!(
        out,
        "\n3*C(FIX) (the coupling dropped) is `{:.10}` Eh. Method budget `{}` Eh, heuristic.\n",
        block.f12 - block.ebc_coupling,
        budget_text(&block.budget)
    );
}

/// Molecular G₀W₀ (`gw`).
fn gw(out: &mut String, block: &GwResult) {
    out.push_str("## G0W0 quasiparticles (research track)\n\n");
    let _ = writeln!(
        out,
        "One-shot G0W0 on the `{}` reference: `{}` frequency treatment, `{}` quasiparticle \
         equation, interaction {} (`{}` vectors), `{}` frozen core orbital(s).\n",
        block.reference,
        block.frequency,
        block.solution,
        block.interaction,
        block.rank,
        block.frozen_core
    );
    out.push_str(
        "| MO | ε / eV | Σx / eV | v^mf / eV | Re Σc / eV | E / eV | Z | budget / Eh |\n|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    );
    for q in &block.quasiparticles {
        let _ = writeln!(
            out,
            "| {} | `{:.4}` | `{:.4}` | `{:.4}` | `{:.4}` | `{:.4}` | `{:.4}` | {} |",
            q.orbital,
            q.mean_field * EV_PER_HARTREE,
            q.exchange * EV_PER_HARTREE,
            q.potential * EV_PER_HARTREE,
            q.correlation * EV_PER_HARTREE,
            q.energy * EV_PER_HARTREE,
            q.renormalisation,
            budget_text(&q.budget)
        );
    }
    out.push('\n');
    if let Some(ip) = block.ionisation_potential {
        let _ = writeln!(out, "Ionisation potential `{:.4}` eV.", ip * EV_PER_HARTREE);
    }
    if let Some(ea) = block.electron_affinity {
        let _ = writeln!(out, "Electron affinity `{:.4}` eV.", ea * EV_PER_HARTREE);
    }
    if let Some(bse) = &block.bse {
        let _ = writeln!(
            out,
            "\n### Bethe–Salpeter excitations\n\n{} {} states{} over `{}` pairs; quasiparticle \
             gap `{:.4}` eV. Diagonal: {}.\n",
            bse.excitations.len(),
            bse.spin,
            if bse.tda { " (Tamm–Dancoff)" } else { "" },
            bse.dimension,
            bse.quasiparticle_gap * EV_PER_HARTREE,
            bse.diagonal
        );
        out.push_str("| Ω / eV | hole → particle | weight | budget / Eh |\n|---:|---|---:|---:|\n");
        for x in &bse.excitations {
            let _ = writeln!(
                out,
                "| `{:.4}` | {} → {} | `{:.3}` | {} |",
                x.energy * EV_PER_HARTREE,
                x.hole,
                x.particle,
                x.weight,
                budget_text(&x.budget)
            );
        }
    }
    let _ = writeln!(out, "\nNot estimated: {}.\n", block.omitted.join("; "));
}

/// Molecular dynamics (`md`).
pub(super) fn md(out: &mut String, block: &MdResult) {
    out.push_str("## Born–Oppenheimer molecular dynamics\n\n");
    let _ = writeln!(
        out,
        "`{}` steps of `{}` fs, `{}` at `{}` K (seed `{}`), `{}` degrees of freedom \
         (`{}` motions removed), `{}` gradient evaluations, frames every `{}` steps \
         (`{}` stored). Force error claimed per evaluation `{:.1e}` Eh/Bohr.\n",
        block.steps,
        block.dt_fs,
        block.thermostat,
        block.temperature_k,
        block.seed,
        block.degrees_of_freedom,
        block.invariance,
        block.evaluations,
        block.stride,
        block.frames.len(),
        block.gradient_error
    );
    let d = &block.diagnostics;
    let _ = writeln!(
        out,
        "Conserved quantity: drift `{:.2e}` Eh/ps, largest excursion `{:.2e}` Eh, RMS \
         fluctuation `{:.2e}` Eh. Temperature `{:.2}` ± `{:.2}` K. Bound on the work of \
         unconverged forces `{:.2e}` Eh.\n",
        d.drift_per_ps,
        d.max_deviation,
        d.rms_fluctuation,
        d.mean_temperature_k,
        d.temperature_std_k,
        d.force_work_bound
    );
    match &block.samples {
        Some(s) => {
            let _ = writeln!(
                out,
                "Decorrelated sample: `{}` frames `{}` apart (correlation time `{:.2}` fs); \
                 mean potential `{:.8}` ± `{:.2e}` Eh.\n",
                s.steps.len(),
                s.interval,
                s.correlation_time_fs,
                s.mean_potential,
                s.standard_error
            );
        }
        None => out.push_str("No decorrelated sample: the run is too short for blocking.\n\n"),
    }
}

/// Periodic G₀W₀ (`plane_wave.gw`).
pub(super) fn plane_wave_gw(out: &mut String, block: &PlaneWaveGw) {
    out.push_str("### Periodic G0W0 (research track)\n\n");
    let _ = writeln!(
        out,
        "{}×{}×{} mesh, `{}` bands, dielectric cutoff `{}` Eh (`{}` plane waves), `{}` \
         solution, `{}` exchange singularity. Kohn–Sham gap `{:.4}` eV{}.\n",
        block.mesh[0],
        block.mesh[1],
        block.mesh[2],
        block.bands,
        block.cutoff_ha,
        block.plane_waves,
        block.solution,
        block.singularity,
        block.kohn_sham_gap * EV_PER_HARTREE,
        block.gap.map_or_else(String::new, |g| format!(
            ", quasiparticle gap of the computed states `{:.4}` eV",
            g * EV_PER_HARTREE
        ))
    );
    out.push_str("| k | band | ε / eV | E / eV | Z |\n|---:|---:|---:|---:|---:|\n");
    for q in &block.quasiparticles {
        let _ = writeln!(
            out,
            "| {} | {} | `{:.4}` | `{:.4}` | `{:.4}` |",
            q.kpoint,
            q.band,
            q.mean_field * EV_PER_HARTREE,
            q.energy * EV_PER_HARTREE,
            q.renormalisation
        );
    }
    let _ = writeln!(out, "\nNot estimated: {}.\n", block.omitted.join("; "));
    if let Some(bse) = &block.bse {
        plane_wave_bse(out, bse);
    }
}

/// The periodic BSE on the G₀W₀ states (`plane_wave.gw.bse`).
fn plane_wave_bse(out: &mut String, block: &crate::schema::gw::PlaneWaveBse) {
    out.push_str("#### Bethe–Salpeter excitons (research track)\n\n");
    let _ = writeln!(
        out,
        "`{}` kernel, {}, `{}` transitions over bands `{}`–`{}` ({} levels). Gap of the \
         window `{:.4}` eV, binding of the lowest exciton `{:.4}` eV{}.\n",
        block.kernel,
        if block.tda { "Tamm–Dancoff" } else { "full" },
        block.dimension,
        block.window[0],
        block.window[1],
        block.levels,
        block.quasiparticle_gap * EV_PER_HARTREE,
        block.binding_energy * EV_PER_HARTREE,
        block
            .absorption
            .as_ref()
            .and_then(|a| a.onset.zip(a.independent_onset))
            .map_or_else(String::new, |(onset, independent)| format!(
                "; ε₂ onset `{:.4}` eV against `{:.4}` eV without the kernel",
                onset * EV_PER_HARTREE,
                independent * EV_PER_HARTREE
            ))
    );
    out.push_str("| Ω / eV | k | v | c | weight |\n|---:|---:|---:|---:|---:|\n");
    for e in &block.excitons {
        let _ = writeln!(
            out,
            "| `{:.4}` | {} | {} | {} | `{:.3}` |",
            e.energy * EV_PER_HARTREE,
            e.kpoint,
            e.valence,
            e.conduction,
            e.weight
        );
    }
    let _ = writeln!(out, "\nNot estimated: {}.\n", block.omitted.join("; "));
}

/// DFPT at Γ (`plane_wave.dfpt`).
pub(super) fn dfpt(out: &mut String, block: &DfptResult) {
    out.push_str("### Density-functional perturbation theory at Γ\n\n");
    let p = block.principal;
    let _ = writeln!(
        out,
        "{}. For `{}`: ε∞ principal values `{:.6}`, `{:.6}`, `{:.6}`; Born-charge sum rule \
         defect `{:.3e}` e (not imposed); ground-state residual `{:.1e}` Eh. The tensors are in \
         the canonical payload.\n",
        block.theory,
        block.requested_by,
        p[0],
        p[1],
        p[2],
        block.neutrality_defect,
        block.ground_residual
    );
    out.push_str("| atom | Z*_xx | Z*_yy | Z*_zz |\n|---:|---:|---:|---:|\n");
    for (atom, z) in block.born_charges.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {atom} | `{:.4}` | `{:.4}` | `{:.4}` |",
            z[0][0], z[1][1], z[2][2]
        );
    }
    out.push('\n');
}

/// The non-collinear ground state (`plane_wave.noncollinear`).
pub(super) fn noncollinear(out: &mut String, block: &NoncollinearResult) {
    out.push_str("### Non-collinear magnetism\n\n");
    let m = block.magnetisation;
    let _ = writeln!(
        out,
        "Spinor bands{}, pseudopotentials `{}`. Total moment `[{:.6}, {:.6}, {:.6}]` μB \
         (|m| `{:.6}`), ∫|m| `{:.6}` μB{}.\n",
        if block.spin_orbit {
            " with spin–orbit coupling"
        } else {
            ""
        },
        block.collection,
        m[0],
        m[1],
        m[2],
        block.magnitude,
        block.absolute_magnetisation,
        if block.time_reversal_invariant {
            "; held time-reversal invariant (no starting moment)"
        } else {
            ""
        }
    );
    let _ = writeln!(
        out,
        "| atom | m_x / μB | m_y | m_z |\n|---:|---:|---:|---:|"
    );
    for (atom, s) in block.site_moments.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {atom} | `{:.4}` | `{:.4}` | `{:.4}` |",
            s[0], s[1], s[2]
        );
    }
    let _ = writeln!(
        out,
        "\nSite moments integrated over spheres of `{:.3}` Bohr.\n",
        block.site_radius_bohr
    );
}
