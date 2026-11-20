//! View-only summary; complete ordered evidence remains in the embedded JSON.
use crate::schema::automatic_symmetry::report::{Decision, FitOutcome, FrameOutcome, Report};
use std::fmt::Write as _;

pub(super) fn render(out: &mut String, report: &Report) {
    out.push_str("## Automatic symmetry diagnostics\n\n");
    let mut groups = 0_usize;
    let mut unresolved = 0_usize;
    let mut rejected = 0_usize;
    for frame in &report.frames {
        if let FrameOutcome::Groups {
            groups: entries, ..
        } = &frame.outcome
        {
            groups += entries.len();
            for group in entries {
                unresolved += usize::from(matches!(group.fit, FitOutcome::Unresolved { .. }));
                rejected += usize::from(matches!(group.fit, FitOutcome::Rejected { .. }));
            }
        }
    }
    let _ = writeln!(
        out,
        "Original frames `{}`, groups `{}`, iteration-exhausted attempts `{}`, exact affine rejections `{}`. Faithful candidates `{}`, frontier `{}`, donor checks `{}`, ordered containment comparisons `{}`.\n",
        report.frames.len(),
        groups,
        unresolved,
        rejected,
        report.candidates.len(),
        report.frontier.len(),
        report.work.cross_validation.checks,
        report.work.selection.comparisons
    );
    match &report.decision {
        Decision::Selected { witness } => {
            let _ = writeln!(
                out,
                "Decision: selected target frame `{}`, group `{}`, using unchanged donor frame `{}`, group `{}`.\n",
                witness.target.frame,
                witness.target.group,
                witness.donor.frame,
                witness.donor.group
            );
            let _ = writeln!(
                out,
                "Operations act in the **selected supplied-primitive basis**, geometry `{}`, with `{}` sites and `{}` operations; they are not original-cell integer rotations. This supplied frame is not a claim of maximal primitive reduction.\n",
                witness.operation_geometry_hash,
                witness.supplied_primitive.sites.len(),
                witness.operations.len()
            );
            let _ = writeln!(
                out,
                "Original-source fitted geometry `{}` retains `{}` observations. Principal strain `{:.6e}`, maximum original-site displacement `{:.6e}` Bohr.\n",
                witness.fitted_source.crystal_hash,
                witness.fitted_source.sites.len(),
                witness.diagnostics.principal_strain,
                witness.diagnostics.max_site_displacement_bohr.as_bohr()
            );
        }
        decision => {
            let reason = match decision {
                Decision::NoCandidates => "no faithful candidates",
                Decision::Unresolved => "an undominated candidate remains unresolved",
                Decision::AmbiguousGroups => "inequivalent maximal groups remain",
                Decision::AmbiguousWitnesses => {
                    "no common unchanged donor validates the equivalent frontier"
                }
                Decision::Selected { .. } => unreachable!(),
            };
            let _ = writeln!(
                out,
                "Decision: {reason}. No fitted geometry is selected, and no lower-symmetry fallback is substituted.\n"
            );
        }
    }
    out.push_str("Original iteration exhaustion remains in the history even when another donor validates that target; neither exhaustion nor a failed donor check proves physical infeasibility. Exact relation origins use the relation source candidate's supplied frame, not necessarily the selected geometry. Full ordered evidence, transport and work counters are retained in JSON.\n\nElement-resolved geometry only: not point-charge, spin or electronic symmetry. The Ewald cell, ordered charges, energy, forces and stress are unchanged. No Hall assignment, nearest/unique-fit claim or outward accuracy certificate is implied.\n\n");
}
