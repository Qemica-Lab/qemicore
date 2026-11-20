//! The pair-natural-orbital part of a coupled-cluster report: what a
//! `PNO-CCSD` or `PNO-CCSD(T)` job adds to the coupled-cluster rows and
//! paragraph.
//!
//! A view of [`PnoInfo`]. The truncation account is rendered as the table it
//! is, each line with its evidence label, because the difference between an
//! exact, a measured and a heuristic statement is the point of the block.

use std::fmt::Write as _;

use crate::schema::result::{CoupledClusterInfo, PnoDomainsInfo, PnoInfo};

/// The rows the block adds to the result table, under the coupled-cluster
/// energies.
pub(super) fn rows(out: &mut String, block: &PnoInfo) {
    let _ = writeln!(
        out,
        "| E(strong pairs) | `{:.10}` | Eh | |",
        block.strong_pair_correlation
    );
    let _ = writeln!(
        out,
        "| E(weak pairs, MP2) | `{:.10}` | Eh | |",
        block.weak_pair_correlation
    );
    let _ = writeln!(out, "| ΔE(PNO) | `{:.10}` | Eh | |", block.pno_correction);
}

fn range(counts: &[usize]) -> String {
    match (counts.iter().min(), counts.iter().max()) {
        (Some(low), Some(high)) if low == high => format!("`{low}`"),
        (Some(low), Some(high)) => format!("`{low}`–`{high}`"),
        _ => "none".to_owned(),
    }
}

/// The two-point extrapolation to the complete pair natural orbital space.
fn extrapolation_paragraph(
    out: &mut String,
    extrapolation: &crate::schema::result::PnoExtrapolationInfo,
) {
    let triples =
        |value: Option<f64>| value.map_or_else(String::new, |t| format!(", (T) `{t:.10}` Eh"));
    let _ = writeln!(
        out,
        "Two-point extrapolation to the complete pair natural orbital space, `E = E_loose \
         + F (E_tight − E_loose)` with `F = {}`: at T_CutPNO `{:e}` E(CCSD corr) \
         `{:.10}` Eh{}; at `{:e}` `{:.10}` Eh{}; extrapolated `{:.10}` Eh{}, in all \
         `{:.10}` Eh. The step beyond the tighter calculation is `{:.3e}` Eh ({}): {} The \
         thresholds, pair counts and truncation account below are the tighter \
         calculation's.\n",
        extrapolation.factor,
        extrapolation.cut_pno_loose,
        extrapolation.loose.ccsd_correlation,
        triples(extrapolation.loose.triples),
        extrapolation.cut_pno_tight,
        extrapolation.tight.ccsd_correlation,
        triples(extrapolation.tight.triples),
        extrapolation.ccsd_correlation,
        triples(extrapolation.triples),
        extrapolation.correlation,
        extrapolation.uncertainty,
        extrapolation.evidence,
        extrapolation.note
    );
}

/// The paragraphs and the table the block adds below the coupled-cluster
/// paragraph.
pub(super) fn detail(out: &mut String, cc: &CoupledClusterInfo, block: &PnoInfo) {
    let _ = writeln!(out, "Pair natural orbitals: {}\n", block.model);
    if let Some(extrapolation) = &block.extrapolation {
        extrapolation_paragraph(out, extrapolation);
    }
    let tno = block
        .cut_tno
        .map_or_else(String::new, |cut| format!(", T_CutTNO `{cut:e}`"));
    let _ = writeln!(
        out,
        "Thresholds as used: T_CutPNO `{:e}`, T_CutPairs `{:e}` Eh{tno}, singles at `{}` of \
         T_CutPNO. Localisation: {} in `{}` sweep{}. `{}` strong and `{}` weak pair{}; {} pair \
         natural orbitals per strong pair of `{}` virtual orbitals, {} per singles space. \
         E(CCSD corr) is the strong pairs' energy plus the weak pairs' MP2 energy plus \
         ΔE(PNO).\n",
        block.cut_pno,
        block.cut_pairs,
        block.singles_scale,
        block.localization,
        block.localization_sweeps,
        if block.localization_sweeps == 1 {
            ""
        } else {
            "s"
        },
        block.strong_pairs,
        block.weak_pairs,
        if block.weak_pairs == 1 { "" } else { "s" },
        range(&block.pair_natural_orbitals),
        cc.virtuals,
        range(&block.singles_spaces)
    );
    if let Some(triples) = &block.triples {
        let _ = write!(
            out,
            "Triples (`{}`): `{}` evaluated, `{}` skipped with a weak pair; largest \
             off-diagonal occupied Fock element `{:.2e}` Eh.",
            triples.mode, triples.evaluated, triples.skipped, triples.neglected_fock
        );
        if let (Some(semicanonical), Some(iterations)) = (triples.semicanonical, triples.iterations)
        {
            let _ = write!(
                out,
                " The occupied Fock coupling was solved in `{iterations}` update{}; `(T0)` in \
                 the same triple natural orbitals is `{semicanonical:.10}` Eh.",
                if iterations == 1 { "" } else { "s" }
            );
        }
        if let Some(statement) = &triples.approximation {
            let _ = write!(out, " **{statement}**");
        }
        out.push_str("\n\n");
    }
    out.push_str(
        "| truncation | applied / Eh | may remain / Eh | evidence | note |\n\
         |---|---:|---:|---|---|\n",
    );
    for term in &block.truncation {
        let _ = writeln!(
            out,
            "| {} | `{:+.3e}` | `{:.3e}` | {} | {} |",
            term.source, term.applied, term.uncertainty, term.evidence, term.note
        );
    }
    let _ = writeln!(
        out,
        "\nThe heuristic lines sum to `{:.3e}` Eh: how far, by the account's own unmeasured \
         statement, the correlation energy may be from the canonical value. Not a bound.\n",
        block.truncation_uncertainty
    );
    if let Some(domains) = &block.domains {
        domain_paragraphs(out, domains);
    }
}

/// What a domain-based block adds: its thresholds, its fit and contexts, the
/// distant pairs, and the work it counted.
fn domain_paragraphs(out: &mut String, domains: &PnoDomainsInfo) {
    let fit = match &domains.auxiliary {
        Some(auxiliary) => format!(
            "fitted locally over `{auxiliary}` in `{}` contexts of `{}` atoms (largest `{}`)",
            domains.work.contexts,
            domains.work.mean_fitting_atoms,
            domains.work.largest_fitting_atoms
        ),
        None => "on the route's global factors".to_owned(),
    };
    let criterion = match (&domains.criterion, domains.cut_mulliken) {
        (Some(criterion), _) if criterion.kind == "differential_overlap" => format!(
            "T_CutDO `{:e}` (differential overlap with the PAOs on `{}` grid points, largest \
             norm departure `{:.1e}`)",
            criterion.cut, criterion.grid_points, criterion.norm_deviation
        ),
        (_, Some(cut)) => format!("T_CutMKN `{cut:e}`"),
        (Some(criterion), None) => format!("{} `{:e}`", criterion.kind, criterion.cut),
        (None, None) => "no criterion reported".to_owned(),
    };
    let decisions = domains
        .criterion
        .as_ref()
        .and_then(|criterion| {
            criterion.smallest_included.map(|kept| {
                format!(
                    " Nearest decisions: smallest score kept `{kept:.3e}`, largest left out \
                     `{:.3e}`.",
                    criterion.largest_excluded
                )
            })
        })
        .unwrap_or_default();
    let _ = writeln!(
        out,
        "Domains: {criterion}, T_CutOrth `{:e}`, T_CutDistant `{:e}` Eh, {fit}. `{}` \
         distant pair{} at `{:.3e}` Eh by their dipole estimates; local MP2 in the domains \
         `{:.10}` Eh.{decisions}\n",
        domains.cut_orthogonal,
        domains.cut_distant,
        domains.distant_pairs,
        if domains.distant_pairs == 1 { "" } else { "s" },
        domains.distant_pair_correlation,
        domains.domain_mp2_correlation
    );
    let _ = writeln!(
        out,
        "Work counted, not timed: `{}` multiply-adds per CCSD evaluation (`{}` in all) \
         against `{}` for one canonical particle ladder; `{}` for the triples.\n",
        domains.work.per_iteration,
        domains.work.iterations_total,
        domains.work.canonical_ladder,
        domains.work.triples
    );
}
