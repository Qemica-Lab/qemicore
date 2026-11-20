//! Report sections of the direct RPA and σ-functionals (`rpa`) and of the
//! density-based basis-set correction (`basis_correction`).
//!
//! Views of their blocks and of nothing else: what a reader quotes, with
//! each block's own statement of what the numbers are.

use std::fmt::Write as _;

use crate::schema::basis_correction::BasisCorrectionInfo;
use crate::schema::rpa::RpaInfo;

/// Both sections of a result, where it carries them.
pub(super) fn render(out: &mut String, result: &crate::schema::result::CalcResult) {
    if let Some(block) = &result.rpa {
        rpa(out, block);
    }
    if let Some(block) = &result.basis_correction {
        basis_correction(out, block);
    }
}

/// The direct RPA or a σ-functional (`rpa`).
fn rpa(out: &mut String, block: &RpaInfo) {
    let _ = writeln!(out, "## {} correlation energy\n", block.functional);
    let _ = writeln!(
        out,
        "`{}` on the `{}` reference: interaction {} (`{}` vectors), `{}` frozen core \
         orbital(s), `{}` frequency points at scale `{}` Ha, checked on `{}` points (spread \
         `{:.2e}` Ha).\n",
        block.functional,
        block.reference,
        block.interaction,
        block.rank,
        block.frozen_core,
        block.quadrature,
        block.scale,
        block.check_quadrature,
        block.quadrature_spread
    );
    out.push_str("| term | Eh |\n|---|---:|\n");
    let _ = writeln!(
        out,
        "| Hartree–Fock functional on the reference orbitals (EXX) | `{:.10}` |",
        block.exchange_energy
    );
    let _ = writeln!(
        out,
        "| direct-RPA correlation | `{:.10}` |",
        block.rpa_correlation
    );
    if let Some(correction) = block.sigma_correction {
        let _ = writeln!(out, "| σ-functional correction | `{correction:.10}` |");
    }
    let _ = writeln!(out, "| correlation | `{:.10}` |", block.correlation);
    let _ = writeln!(out, "| total | `{:.10}` |", block.total);
    let _ = writeln!(
        out,
        "\nExchange energy: {}.\n\n{}\n",
        block.exchange_source, block.statement
    );
}

/// The density-based basis-set correction (`basis_correction`).
fn basis_correction(out: &mut String, block: &BasisCorrectionInfo) {
    out.push_str("## Density-based basis-set correction\n\n");
    let _ = writeln!(
        out,
        "`{}` correction of the `{}` energy with the `{}` functional, `{}` frozen core \
         orbital(s) per spin, on a (`{}`, `{}`) quadrature of `{}` points (`{:.6}` correlated \
         electrons on the grid); mean μ `{:.4}` bohr⁻¹; `{}` point(s) without a correction.\n",
        block.kind,
        block.method,
        block.on_top,
        block.frozen_core,
        block.grid.radial,
        block.grid.angular_degree,
        block.grid.points.unwrap_or(0),
        block.grid_electrons,
        block.mean_mu,
        block.uncorrected_points
    );
    out.push_str("| term | Eh |\n|---|---:|\n");
    let _ = writeln!(
        out,
        "| density correction of the correlation energy | `{:.10}` |",
        block.density_correction
    );
    match (block.cabs_singles, block.cabs.as_ref()) {
        (Some(singles), Some(cabs)) => {
            let _ = writeln!(
                out,
                "| CABS singles (orbital basis + `{}`, `{}` CABS orbitals) | `{singles:.10}` |",
                cabs.auxiliary, cabs.retained
            );
        }
        (Some(singles), None) => {
            let _ = writeln!(out, "| CABS singles | `{singles:.10}` |");
        }
        (None, _) => {}
    }
    let _ = writeln!(out, "| correction | `{:.10}` |", block.total);
    let _ = writeln!(
        out,
        "| `{}` total, uncorrected | `{:.10}` |",
        block.method, block.uncorrected_total
    );
    let _ = writeln!(
        out,
        "| `{}` total, corrected | `{:.10}` |",
        block.method, block.corrected_total
    );
    out.push('\n');
    if let Some(reason) = &block.cabs_singles_omitted {
        let _ = writeln!(out, "No CABS singles: {reason}.\n");
    }
    let _ = writeln!(out, "{}\n", block.statement);
}
