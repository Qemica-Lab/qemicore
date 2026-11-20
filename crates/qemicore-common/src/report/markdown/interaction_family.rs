//! View of actual native family comparisons; no independent costing or selection.
use crate::schema::interaction_family::{Candidate, report};
use std::fmt::Write as _;

pub(super) fn render(out: &mut String, value: &report::Selection) {
    let outcome = match value.outcome {
        report::Outcome::Met => "met",
        report::Outcome::UnmetAllowance => "unsuccessful — provider allowance unmet",
        report::Outcome::NoCostableEncoding => "unsuccessful — no costable encoding",
    };
    let _ = writeln!(
        out,
        "Automatic interaction-family selection: `{}`; objective `logical_toffolis`; **{}**. Selected candidate index `{}` (zero-based), encoding index `{:?}`. Separate provider allowance `{:.6e}` Ha: `{}`.\n\nLocal fit diagnostics use the common full canonical frame `{}`, inverse `{}`, not the AO source. Candidate costs use each actual retained SCF/full-or-active resource frame. Complete rows and deterministic payload bindings are retained in JSON.\n\n{}\n",
        value.method,
        outcome,
        value.selected_candidate,
        value.selected_encoding,
        value.request.replacement_target_ha.as_hartree(),
        value.provider_met,
        value.frame.orthogonalizer_hash,
        value.frame.inverse_map_hash,
        value.limitations
    );
    if let Some(p) = value.allocation {
        let _ = writeln!(
            out,
            "Enclosed allocation eligibility: SF `{}`, DF `{}`, THC `{}`; per-candidate joint decision `{}`. Only feasible requested rows compete; exhausted searches, unavailable representations and unallocated references do not.\n",
            p.requested[0], p.requested[1], p.requested[2], p.joint
        );
    }
    out.push_str("| candidate | provider | native bound (Ha) | provider allowance met | best encoding | Toffolis |\n|---|---|---:|---|---|---:|\n");
    for (index, candidate) in value.candidates.iter().enumerate() {
        let provider = match candidate.candidate {
            Candidate::Spectral { spectral_threshold } => {
                format!("spectral `{spectral_threshold:.6e}`")
            }
            Candidate::Thc { rank } => format!("THC rank `{rank}`"),
        };
        let row = candidate.best_row.and_then(|i| candidate.rows.get(i));
        let name = row.map_or("none", |r| match r.encoding {
            report::Encoding::SingleFactorization => "SF",
            report::Encoding::DoubleFactorization => "DF",
            report::Encoding::TensorHypercontraction => "THC",
        });
        let cost = row.map_or_else(|| "—".into(), |r| format!("`{}`", r.toffolis));
        let _ = writeln!(
            out,
            "| `{index}` | {provider} | `{:.6e}` | `{}` | {name} | {cost} |",
            candidate.replacement_bound_ha.as_hartree(),
            candidate.provider_met
        );
    }
    out.push('\n');
}
