use crate::schema::periodic_bader::Report;
use std::fmt::Write as _;

pub(super) fn render(out: &mut String, r: &Report) {
    out.push_str("## Periodic supplied-density populations\n\n");
    let _ = writeln!(
        out,
        "Convention `{:?}` · density `{}` · `{}` plane waves · grid `{:?}`.\n",
        r.convention,
        r.density_kind,
        r.modes.len(),
        r.counts
    );
    out.push_str("No energy or SCF calculation was performed. Site reference charges are explicitly supplied; no core reconstruction is applied.\n\n");
    if let Some(g) = &r.bravais {
        let _ = writeln!(
            out,
            "Bravais Voronoi geometry `{}`: {} oriented sample faces. Sample volume/metric residuals `{:.3e}` / `{:.3e}`; unresolved contact pairs `{}`. Actual step/cell vectors and faces are retained in the canonical payload. These diagnostics are not certified error bounds.\n",
            g.method,
            g.faces.len(),
            g.sample_diagnostics.volume_residual,
            g.sample_diagnostics.metric_residual,
            g.sample_diagnostics.unresolved_contacts
        );
    }
    let _ = writeln!(
        out,
        "Grid electrons `{:.12}`, matrix trace `{:.12}`, difference `{:.3e}`. Cell charge `{:.12}` e; unresolved electrons `{:.6e}`.\n",
        r.electrons,
        r.density_trace,
        r.electron_difference,
        r.cell_charge_e,
        r.unassigned_electrons
    );
    out.push_str(
        "| site | reference charge / e | assigned charge / e | spin |\n|---:|---:|---:|---:|\n",
    );
    for (i, &reference) in r.reference_charges_e.iter().enumerate() {
        let q = r
            .charges_e
            .get(i)
            .copied()
            .flatten()
            .map_or_else(|| "unassigned".into(), |v| format!("`{v:.10}`"));
        let spin = r
            .spins
            .as_ref()
            .and_then(|v| v.get(i))
            .copied()
            .flatten()
            .map_or_else(|| "unavailable".into(), |v| format!("`{v:.10}`"));
        let _ = writeln!(out, "| `{i}` | `{reference:.6}` | {q} | {spin} |");
    }
    let _ = writeln!(
        out,
        "\nAll `{}` raw basins and maximum-association evidence are retained in the canonical payload. Electron partition residual `{:.3e}`; volume residual `{:.3e}` Bohr³.\n\n{}\n",
        r.basins.len(),
        r.partition_difference,
        r.volume_difference_bohr3,
        r.model
    );
    if let Some(c) = &r.convergence {
        render_convergence(out, c);
    }
}

fn render_convergence(out: &mut String, c: &crate::schema::periodic_bader::convergence::Info) {
    use crate::schema::periodic_bader::convergence::Stop;
    let stop = match &c.stop {
        Stop::Converged => "converged (numerical grid stability only)",
        Stop::RoundLimit => "not converged: round limit",
        Stop::GridLimit(_) => "not converged: grid-domain limit",
    };
    let _ = writeln!(
        out,
        "### Periodic spacing/phase stability\n\nMethod `{}`; {stop}. Initial counts `{:?}`; populations above use the final unshifted fine grid. Each complete round compares all eight half-step phases at coarse and fine spacing in the same cell.\n\nPopulation tolerance `{:.6e}` e; count tolerance `{:.6e}` e; volume tolerance `{:.6e}` Bohr³; consecutive passes `{}` of at most `{}` rounds. Expected electrons `{:.12}` from the supplied orthonormal density trace. This is not SCF, cutoff convergence or physical charge certification. All sample evidence is retained in the canonical payload.\n\n| round | charge range / e | spin range / e | volume range / Bohr³ | passed |\n|---:|---:|---:|---:|---|",
        c.method,
        c.initial_counts,
        c.settings.population_tolerance,
        c.settings.count_tolerance,
        c.settings.volume_tolerance_bohr3,
        c.settings.consecutive_rounds,
        c.settings.max_rounds,
        c.expected_electrons
    );
    let display = |v: Option<f64>| v.map_or_else(|| "unavailable".into(), |x| format!("{x:.6e}"));
    for (i, h) in c.history.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} |",
            i + 1,
            display(h.charge_range),
            display(h.spin_range),
            display(h.volume_range_bohr3),
            h.passed
        );
    }
    if let Stop::GridLimit(error) = &c.stop {
        let _ = writeln!(out, "\nGrid-domain stop: `{}` — {}.\n", error.code(), error);
    }
}
