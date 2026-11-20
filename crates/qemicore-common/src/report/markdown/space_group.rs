//! Human-readable summary of the separately validated Hall reference frame.
use crate::schema::space_group::SpaceGroupResult;
use std::fmt::Write;

pub(super) fn render(out: &mut String, result: &SpaceGroupResult) {
    let clean = |s: &str| s.replace(['`', '\n', '\r'], " ");
    let _ = writeln!(
        out,
        "Selected reference space group: international number `{}`, symbol `{}`; Hall setting `{}` (`{}`, choice `{}`).\n",
        result.international_number,
        clean(&result.selected.international_short),
        result.selected.hall_index,
        clean(&result.selected.hall_symbol),
        clean(&result.selected.choice),
    );
    let p = result.selected.origin;
    let _ = writeln!(
        out,
        "Reference axis matrix P (integer rows): `{:?}`. Basis attempts: `{}`.\n",
        result.reference_basis_transform,
        result
            .work
            .basis_trials
            .map_or_else(|| "not recorded".into(), |n| n.to_string()),
    );
    let _ = writeln!(
        out,
        "Reference coordinates apply the recorded proper signed-axis matrix P, then subtract the fractional origin `[{:.12e}, {:.12e}, {:.12e}]`: f_reference = P*f_conventional - origin. Reference lattice rows are P times the retained conventional rows; the original calculation geometry is unchanged. `{}` Wyckoff labels are checked against physical same-element orbits; source indices retain primitive-site and centering-coset lineage.\n",
        p[0],
        p[1],
        p[2],
        result.wyckoff.len(),
    );
    let _ = writeln!(
        out,
        "`{}` algebraic setting alternatives in the selected basis are retained; only the selected setting is physically validated and labeled. Largest measured Cartesian site residual: `{:.6e}` Bohr. The bounded basis search covers proper signed-axis permutations only, not universal basis settings, geometry fitting or unique origins.\n",
        result.matches.len(),
        result.work.max_site_residual_bohr.as_bohr(),
    );
    parameters(out, result);
}

fn parameters(out: &mut String, result: &SpaceGroupResult) {
    if result.wyckoff.iter().all(|s| s.parameterization.is_none()) {
        out.push_str("Minimal reference-point parameters were not recorded in this result.\n\n");
        return;
    }
    out.push_str("Minimal parameters describe each classified reference representative, not fitted calculation sites. Reconstruct with offset/24 + sum(direction * value); equality is modulo integer lattice images at the recorded residual. A fixed position has zero parameters; absent metadata means unavailable.\n\n");
    out.push_str("| Site | Letter | Independent parameters (axis=value) | Reconstruction residual |\n|---|---|---|---|\n");
    for (i, s) in result.wyckoff.iter().enumerate() {
        let letter = s.letter.to_string().replace(['|', '`', '\n', '\r'], " ");
        if let Some(p) = &s.parameterization {
            let values = if p.parameters.is_empty() {
                "fixed (0)".into()
            } else {
                p.parameters
                    .iter()
                    .map(|u| {
                        let axis = ["x", "y", "z"].get(u.axis).copied().unwrap_or("?");
                        format!("{axis}={:.12e}", u.value)
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let _ = writeln!(
                out,
                "| `{i}` | `{letter}` | `{values}` | `{:.6e}` |",
                p.max_residual
            );
        } else {
            let _ = writeln!(out, "| `{i}` | `{letter}` | unavailable | unavailable |");
        }
    }
    out.push('\n');
}
