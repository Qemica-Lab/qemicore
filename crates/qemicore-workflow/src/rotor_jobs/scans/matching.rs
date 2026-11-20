//! Optional native mode adoption; explicit indices become checked assertions.
use super::{Ctx, JobSpec, Molecule, Result, RotorScanSpec, ThermoBlock, invalid};
use qemicore_common::{
    QError,
    schema::{
        result::NormalModesBlock,
        rotor::scan::matching::{
            RotorMatchCandidate, RotorMatchCoupling, RotorMatchingBlock, RotorMatchingSpec,
            RotorTangentSource,
        },
    },
    units::ELECTRON_MASSES_PER_U,
};
use qemicore_opt::{thermo::rotor::correspondence, vibrations::NormalMode};

mod sources;
#[cfg(test)]
mod tests;

pub(crate) const METHOD: &str = "native-matched-rigid-rotor-thermochemistry/1";
pub(crate) const NOTE: &str = "Native mass-metric correspondence assigns all explicit candidate axes before independent rigid scans. Full positive singleton, support, margin, collision and tangent-coupling gates must pass; explicit modes are assertions, not fallbacks. Fresh scans and joint refinement establish finite observed stability, not physical independent-rotor validity. No automatic bond, axis or symmetry inference; no relaxed path, global branch, nuclear-spin or calibrated-accuracy claim.";
pub(crate) const PATH_METHOD: &str = "native-model-path-matched-rotor-thermochemistry/1";
pub(crate) const PATH_NOTE: &str = "Explicit models supply primary-frame native rigid or differentiated relaxed path tangents. Relaxed sources rebuild the same native analytic-frequency reference and verify energy and complete harmonic-mode provenance before matching. All positive singleton, support, margin, collision and tangent-coupling gates must pass; explicit modes are assertions, never fallbacks. Full fresh scans and joint refinement remain required. Local correspondence is not whole-group relaxed counting, chemical discovery, a global branch proof, nuclear-spin statistics or calibrated physical accuracy.";

pub(super) fn model_paths(spec: &JobSpec) -> bool {
    requested(spec).is_some_and(|s| s.tangent_source == RotorTangentSource::ModelPath)
}

pub(super) fn peak(spec: &JobSpec) -> u64 {
    if model_paths(spec) {
        correspondence::paths::WORKSPACE_BYTES
    } else if requested(spec).is_some() {
        correspondence::WORKSPACE_BYTES
    } else {
        0
    }
}

pub(super) fn requested(spec: &JobSpec) -> Option<RotorMatchingSpec> {
    spec.engine.thermo.as_ref()?.rotor_matching
}

pub(super) fn validate_settings(spec: &JobSpec) -> Result<()> {
    let Some(s) = requested(spec) else {
        return Ok(());
    };
    let valid = super::request(spec).is_some()
        && s.degeneracy_tolerance_cm1.is_finite()
        && s.degeneracy_tolerance_cm1 >= 0.
        && s.minimum_support.is_finite()
        && 0. < s.minimum_support
        && s.minimum_support <= 1.
        && s.minimum_margin.is_finite()
        && 0. < s.minimum_margin
        && s.minimum_margin <= 1.
        && s.maximum_coupling.is_finite()
        && (0. ..1.).contains(&s.maximum_coupling);
    if !valid {
        return Err(invalid(
            "rotor_matching needs scan candidates and finite native matching gates",
        ));
    }
    Ok(())
}

pub(super) fn convention(spec: &JobSpec) -> (&'static str, &'static str) {
    if model_paths(spec) {
        (PATH_METHOD, PATH_NOTE)
    } else if requested(spec).is_some() {
        (METHOD, NOTE)
    } else {
        (super::METHOD, super::NOTE)
    }
}

pub(super) fn adopt(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    waves: &[f64],
    modes: Option<&NormalModesBlock>,
    models: &mut [RotorScanSpec],
    primary_energy: f64,
) -> Result<Option<RotorMatchingBlock>> {
    let Some(settings) = requested(spec) else {
        return Ok(None);
    };
    let modes = modes.ok_or_else(|| invalid("matching requires actual native normal modes"))?;
    let masses = super::masses_u(
        mol,
        spec.engine
            .thermo
            .as_ref()
            .and_then(|t| t.masses_u.as_deref()),
    )?;
    validate_provenance(mol, &masses, modes)?;
    let native_modes = modes
        .modes
        .iter()
        .map(|m| NormalMode {
            displacements: m.displacements.clone(),
            reduced_mass: m.reduced_mass_u * ELECTRON_MASSES_PER_U,
        })
        .collect::<Vec<_>>();
    let controls = correspondence::Settings {
        degeneracy_tolerance_cm1: settings.degeneracy_tolerance_cm1,
        minimum_support: settings.minimum_support,
        minimum_margin: settings.minimum_margin,
        maximum_coupling: settings.maximum_coupling,
    };
    let input = sources::Input {
        ctx,
        spec,
        mol,
        masses: &masses,
        waves,
        modes: &native_modes,
        stored_modes: modes,
        models,
        primary_energy,
        controls,
    };
    let (matched, model_paths) = input.assess()?;
    if !matched.all_assigned() {
        return Err(QError::TargetUnreachable {
            target:
                "unambiguous positive independent rotor-mode correspondence for every candidate"
                    .into(),
            achieved: matched
                .candidates
                .iter()
                .filter(|c| c.mode.is_none())
                .map(|c| format!("axis {:?}: {:?}", c.axis, c.reasons))
                .collect::<Vec<_>>()
                .join("; "),
        });
    }
    let mut candidates = Vec::with_capacity(models.len());
    for (model, c) in models.iter_mut().zip(matched.candidates) {
        let mode = c
            .mode
            .ok_or_else(|| invalid("missing accepted correspondence"))?;
        if model.mode.is_some_and(|expected| expected != mode) {
            return Err(QError::TargetUnreachable {
                target: "explicit rotor mode agrees with native correspondence".into(),
                achieved: format!(
                    "axis {:?}: requested {:?}, matched {mode}",
                    model.axis, model.mode
                ),
            });
        }
        model.mode = Some(mode);
        candidates.push(RotorMatchCandidate {
            axis: c.axis,
            inertia_au: c.inertia_au,
            mode_overlaps: c.mode_overlaps,
            group_overlaps: c.group_overlaps,
            captured_fraction: c.captured_fraction,
            winning_group: c.winning_group,
            margin: c.margin,
            mode,
        });
    }
    models.sort_unstable_by_key(|m| m.mode);
    ctx.check_cancelled()?;
    Ok(Some(RotorMatchingBlock {
        settings,
        model_paths,
        wavenumbers_cm1: waves.to_vec(),
        groups: matched.groups.iter().map(|g| [g.start, g.end]).collect(),
        candidates,
        couplings: matched
            .couplings
            .into_iter()
            .map(|c| RotorMatchCoupling {
                candidates: c.candidates,
                squared_overlap: c.squared_overlap,
            })
            .collect(),
    }))
}

fn validate_provenance(mol: &Molecule, masses: &[f64], modes: &NormalModesBlock) -> Result<()> {
    if modes.masses_u != masses
        || modes.geometry_bohr.len() != mol.len()
        || modes.symbols.len() != mol.len()
        || modes.modes.len() != 3 * mol.len() - 6
        || modes
            .modes
            .iter()
            .any(|m| m.displacements.len() != mol.len())
    {
        return Err(invalid(
            "normal-mode shape and isotope provenance do not match the job",
        ));
    }
    for (i, a) in mol.atoms.iter().enumerate() {
        if modes.symbols[i] != a.symbol()?
            || modes.geometry_bohr[i].map(f64::to_bits)
                != [a.position.x, a.position.y, a.position.z].map(f64::to_bits)
        {
            return Err(invalid(
                "normal-mode geometry or element provenance does not match the job",
            ));
        }
    }
    Ok(())
}

pub(super) fn attach(
    value: &mut ThermoBlock,
    originals: &[RotorScanSpec],
    matching: RotorMatchingBlock,
) -> Result<()> {
    let block = value
        .rotor_scans
        .as_mut()
        .ok_or_else(|| invalid("missing matched scan block"))?;
    for r in &mut block.records {
        r.assigned_mode = r.request.mode;
        r.request = originals
            .iter()
            .find(|m| m.axis == r.request.axis)
            .ok_or_else(|| invalid("missing original matched request"))?
            .clone();
    }
    let (method, note) = if matching.settings.tangent_source == RotorTangentSource::ModelPath {
        (PATH_METHOD, PATH_NOTE)
    } else {
        (METHOD, NOTE)
    };
    block.matching = Some(matching);
    block.method = method.into();
    block.model_note = note.into();
    Ok(())
}

pub(super) fn bounded(block: &RotorMatchingBlock) -> bool {
    sources::bounded(block)
        && block.wavenumbers_cm1.len() <= 378
        && block.groups.len() <= 378
        && block.candidates.len() <= super::MAX_MODELS
        && block.couplings.len() <= super::MAX_MODELS * (super::MAX_MODELS - 1) / 2
        && block
            .candidates
            .iter()
            .all(|c| c.mode_overlaps.len() <= 378 && c.group_overlaps.len() <= 378)
}
