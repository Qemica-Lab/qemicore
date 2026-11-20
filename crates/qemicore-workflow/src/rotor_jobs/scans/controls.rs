use super::{Energy, Result, RotorScanSpec, invalid, joint, scan, variable};

pub(super) fn native<'a>(
    model: &'a RotorScanSpec,
    temperatures: &'a [f64],
    callback: u64,
) -> Result<(scan::Settings, joint::Settings<'a>)> {
    let points = *model
        .grids
        .first()
        .ok_or_else(|| invalid("empty model grids"))?;
    let cutoff = *model
        .cutoffs
        .first()
        .ok_or_else(|| invalid("empty cutoff schedule"))?;
    Ok((
        scan::Settings {
            points,
            harmonics: model.potential_harmonics,
            symmetry: model.symmetry.unwrap_or(1),
            tolerance: Energy::hartree(model.fit_tolerance_hartree),
            callback_workspace_bytes: callback,
        },
        joint::Settings {
            grids: &model.grids,
            inertia: scan::model::Settings {
                harmonics: model.inertia_harmonics,
                relative_tolerance: model.inertia_fit_tolerance,
            },
            spectral: variable::refinement::Settings {
                quantization: variable::Settings {
                    cutoff,
                    symmetry: model.symmetry.unwrap_or(1),
                    points: model.quadrature_points,
                    energy_tolerance: Energy::hartree(model.quadrature_energy_tolerance_hartree),
                    overlap_tolerance: model.quadrature_overlap_tolerance,
                },
                cutoffs: &model.cutoffs,
                temperatures,
                tolerances: super::super::tolerances(model.tolerances),
            },
            potential_tolerance: Energy::hartree(model.potential_tolerance_hartree),
            inertia_tolerance: model.inertia_tolerance,
        },
    ))
}
