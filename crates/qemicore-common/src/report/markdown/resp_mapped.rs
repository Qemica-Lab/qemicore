//! View of separate conformer charges; never labels them as a shared vector.
use crate::schema::result::RespMappedBlock;
use std::fmt::Write as _;

pub(super) fn render(out: &mut String, data: &RespMappedBlock) {
    let _ = writeln!(
        out,
        "Method `{}`, density `{}`, `{}` total samples. Explicit per-conformer charge variables; stage-two charges are final.\n",
        data.method, data.density, data.points
    );
    let _ = writeln!(
        out,
        "Zero-based `(conformer, atom)` controls: stage-one equivalences `{:?}`; stage-two free sites `{:?}`; stage-two equivalences `{:?}`. First-stage ties are not inherited. Unselected sites retain their own first-stage values.\n",
        data.settings.stage_one_equivalences,
        data.settings.stage_two_free,
        data.settings.stage_two_equivalences
    );
    for (i, stage) in [&data.stage_one, &data.stage_two].into_iter().enumerate() {
        let condition = stage
            .conditioning
            .map_or_else(|| "not solved".into(), |v| format!("{v:.6e}"));
        let _ = writeln!(
            out,
            "Stage `{}`: `{}` variables, numerical constraint rank `{}`, `{}` iterations, strength `{}`, width `{}` e, weighted global RMS `{:.6e}` Eh, relative RMS `{:.6e}`, conditioning `{}`, scaled stationarity `{:.6e}`. Per-conformer charge residuals `{:?}` e.\n",
            i + 1,
            stage.variables,
            stage.constraint_rank,
            stage.iterations,
            stage.strength,
            stage.width,
            stage.rms,
            stage.relative_rms,
            condition,
            stage.stationarity,
            stage.charge_residuals
        );
    }
    let _ = writeln!(
        out,
        "| Conformer (zero-based) | Atom (zero-based) | Stage one (e) | Stage two (e) |\n|---|---|---:|---:|"
    );
    for (c, (one, two)) in data
        .stage_one
        .charges
        .iter()
        .zip(&data.stage_two.charges)
        .enumerate()
    {
        for (a, (one, two)) in one.iter().zip(two).enumerate() {
            let _ = writeln!(out, "| `{c}` | `{a}` | `{one:+.10}` | `{two:+.10}` |");
        }
    }
    if data.stage_two_skipped {
        let _ = writeln!(
            out,
            "\nStage two skipped: every conformer's charges remain fixed at stage one; no second solve or condition number is claimed.\n"
        );
    }
    super::render_resp_ensemble(out, &data.ensemble);
    let _ = writeln!(
        out,
        "SCF-reference density only, not a correlated-density fit. Numerical rank and fit residuals do not certify physical accuracy, chemical equivalence or AMBER/OpenFF protocol compatibility.\n"
    );
}
