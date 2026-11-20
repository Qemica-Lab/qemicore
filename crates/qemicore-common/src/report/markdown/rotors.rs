use crate::schema::rotor::RotorBlock;
use std::fmt::Write as _;

pub(super) fn render_scans(out: &mut String, block: &crate::schema::rotor::scan::RotorScanBlock) {
    out.push_str("### Fresh scan-derived hindered-rotor replacements\n\n");
    let _ = writeln!(
        out,
        "Convention: `{}`. {}\n",
        block.method, block.model_note
    );
    out.push_str("U/H/G/S include the scan-derived rotors. ZPE and vibrational entropy describe only remaining harmonic modes; raw frequencies, modes, IR and Raman are unchanged. Each final spectrum is shifted explicitly to the primary molecular reference.\n\n");
    if block.records.iter().any(|r| r.relaxation.is_some()) {
        out.push_str("Relaxed sources: independently constrained geometries, fresh derivative/curvature audits and resolved path metrics are retained in JSON, with optimizer counts and optional recovery evidence. The table counts fresh derivative-audit references for relaxed models, not all optimizer trials. Primary-reference geometry and energy checks passed; this is not global-branch or physical rotor certification.\n\n");
    }
    if let Some(matching) = &block.matching {
        let _ = writeln!(
            out,
            "Native mode matching: {} accepted candidates; full mass-metric group and coupling evidence is retained in JSON. All explicit mode assertions were checked. This is not physical rotor certification.\n",
            matching.candidates.len()
        );
        if let Some(paths) = &matching.model_paths {
            let _ = writeln!(
                out,
                "Model-path tangent policy: {} declared sources; fresh primary-frame derivative reference {}. Source tangents, curvature analyses and primary-reference evidence are retained in JSON. Relaxed whole-group counting is not inferred.\n",
                paths.sources.len(),
                if paths.reference.is_some() {
                    "verified"
                } else {
                    "not required (all rigid)"
                }
            );
        }
    }
    if let Some(counting) = &block.counting {
        let orders = counting.group.orders;
        let _ = writeln!(
            out,
            "Joint configurational counting: external order `{}`, joint order `{}`, internal subgroup index `{}`. The index is applied once to combined torsional statistics, not distributed among rotors. All angular-action and potential/inertia checks are retained in JSON.\n",
            orders.external, orders.joint, orders.internal_index
        );
        let _ = writeln!(
            out,
            "Entropy adjustments (Eh/K): external `{:.12e}`, combined torsional `{:.12e}`. Individual rotor records retain full-circle statistics. This is conventional counting, not nuclear-spin statistics or physical calibration.\n",
            counting.external_entropy_adjustment_hartree_per_kelvin,
            counting.internal_entropy_adjustment_hartree_per_kelvin
        );
    }
    let _ = writeln!(
        out,
        "Combined ground-energy correction: `{:.12}` Eh (remaining harmonic ZPE plus torsional ground energies, not a total harmonic ZPE).\n",
        block.ground_energy_correction_hartree
    );
    out.push_str("| original mode | oriented axis | fresh SCFs | model grids | reference shift (Eh) | ground energy (Eh) |\n|---:|---|---:|---:|---:|---:|\n");
    for r in &block.records {
        let _ = writeln!(
            out,
            "| `{}` | `{} -> {}` | `{}` | `{}` | `{:.12}` | `{:.12}` |",
            r.assigned_mode
                .or(r.request.mode)
                .map_or_else(|| "unassigned".into(), |m| m.to_string()),
            r.request.axis[0],
            r.request.axis[1],
            r.evaluations.len(),
            r.history.len(),
            r.reference_shift_hartree,
            r.thermal.ground_energy_hartree
        );
    }
    out.push('\n');
}

pub(super) fn render(out: &mut String, block: &RotorBlock) {
    out.push_str("### Explicit hindered-rotor replacements\n\n");
    let _ = writeln!(
        out,
        "Convention: `{}`. {}\n",
        block.method, block.model_note
    );
    out.push_str("The U/H/G/S totals below include the rotors. ZPE and vibrational entropy describe only the remaining harmonic modes; harmonic frequency scales and quasi-RRHO do not rescale rotor spectra. Raw frequencies, raw harmonic ZPE, normal modes, IR and Raman remain unchanged.\n\n");
    let _ = writeln!(
        out,
        "Combined ground-energy correction: `{:.12}` Eh (remaining harmonic ZPE plus supplied-reference rotor ground energies, not a total harmonic ZPE).\n",
        block.ground_energy_correction_hartree
    );
    out.push_str("| original mode (zero-based) | raw cm^-1 | inertia (m_e a0^2) | symmetry | cutoff | refinement steps | ground energy (Eh) | mean energy (Eh) |\n|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for r in &block.records {
        let _ = writeln!(
            out,
            "| `{}` | `{:.6}` | `{:.8}` | `{}` | `{}` | `{}` | `{:.12}` | `{:.12}` |",
            r.model.mode,
            r.raw_wavenumber_cm1,
            r.model.inertia_au,
            r.model.symmetry,
            r.cutoff,
            r.history.len(),
            r.thermal.ground_energy_hartree,
            r.thermal.energy_hartree
        );
    }
    out.push('\n');
}
