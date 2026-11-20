//! Render named-mass provenance without recomputing masses or uncertainties.
use crate::schema::isotope::IsotopeMassBlock;
use std::fmt::Write as _;

pub(super) fn render(out: &mut String, source: &IsotopeMassBlock) {
    let _ = writeln!(
        out,
        "Named-isotope masses from `{}` (`{}`). {}.\n",
        source.dataset, source.method, source.mass_convention
    );
    out.push_str("| input atom | isotope | mass / u | source uncertainty / u | printed table/page |\n|---:|---|---:|---:|---|\n");
    for (index, atom) in source.atoms.iter().enumerate() {
        let _ = writeln!(
            out,
            "| {} | `{}` | `{:.12}` | `{:.6e}` | {} / {} |",
            index + 1,
            atom.label,
            atom.mass_u,
            atom.uncertainty_u,
            atom.source_table,
            atom.source_page
        );
    }
    let _ = writeln!(
        out,
        "\nSource: [{}]({}). Data license: [{}]({}).\n\n{}\n\n{}\n\nBundled CSV SHA-256: `{}`. Full license and attribution are retained with the bundled data.\n",
        source.source_citation,
        source.source_url,
        source.license,
        source.license_url,
        source.adaptation,
        source.uncertainty_note,
        source.data_sha256
    );
}
