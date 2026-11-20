//! Select and core-fold the retained provider; never rebuild the source integrals.
use super::{Ctx, Frame, Input, Matrix, Model, Result, content_hash, invalid};
use crate::settings::ActiveSpaceSettings;
use qemicore_common::schema::{interaction::InteractionActive, result::ActiveSpaceInfo};
use qemicore_corr::{active, ao2mo};

pub(super) const CONVENTION: &str = "retained-interaction-active-space/1";
pub(super) const MODEL: &str = "Selected retained-interaction space with doubly occupied core folding. Classical frozen-core/FNO controls do not select quantum orbitals. Native window/natural/entropy/AVAS selection uses the retained reference, not source Cholesky factors. The outside-correlation diagnostic is a same-sized canonical-window MP2 heuristic, not a rotated-space error bound. Source/model, selection and overlap-projection errors remain unestimated; no physical-accuracy certificate or precision-dominance claim.";
const CORRELATED_MODEL: &str = "Selected retained-interaction space with doubly occupied core folding. The active-space budget uses the absolute native fixed-orbital SC-NEVPT2 correction in the actual selected full retained-provider frame, including reference-inactive excitations. The legacy canonical-window outside-MP2 value is reported separately and is not added to this budget. No source reconstruction, provider refit or encoding replacement enters the diagnostic. Source/model, selection and overlap-projection errors remain unestimated; this heuristic is not a calibrated or rigorous truncation bound, physical-accuracy certificate or precision-dominance claim.";

pub(super) struct Target {
    pub(super) enclosed: Option<super::enclosed::SourceFrame>,
    pub(super) constructed_factors: Option<Vec<Matrix<f64>>>,
    pub coefficients: Matrix<f64>,
    pub one_body: Matrix<f64>,
    pub core_energy: f64,
    pub info: Option<ActiveSpaceInfo>,
    pub binding: Option<InteractionActive>,
}

impl Target {
    pub(super) fn model(&self) -> &'static str {
        if self.enclosed.is_some() {
            qemicore_common::schema::active_bound::RETAINED_MODEL
        } else if self.info.as_ref().is_some_and(|a| a.correction.is_some()) {
            CORRELATED_MODEL
        } else if self.info.is_some() {
            MODEL
        } else {
            super::MODEL
        }
    }
}

pub(super) fn prepare(
    ctx: &Ctx,
    input: &Input<'_>,
    provider: Model<'_, '_>,
    frame: &Frame,
) -> Result<Target> {
    let Some(settings) = &input.resolved.active_space else {
        return Ok(Target {
            enclosed: None,
            constructed_factors: None,
            coefficients: frame.coefficients.clone(),
            one_body: ao2mo::one_electron(&frame.core, &frame.coefficients)?,
            core_energy: 0.0,
            info: None,
            binding: None,
        });
    };
    if frame.kind != "restricted" {
        return Err(invalid(
            "active selection requires a restricted closed-shell reference",
        ));
    }
    let occupied = input.mol.occupation()?.alpha;
    let canonical = vectors(ctx, provider, &frame.coefficients)?;
    let choice = select(ctx, frame, &canonical, occupied, settings)?;
    validate_metric(ctx, &frame.overlap, &choice.coefficients)?;
    let space = &choice.space;
    if space.orbitals() < 2 {
        return Err(invalid(
            "resource circuits require at least two selected spatial orbitals",
        ));
    }
    let window = active::window(
        occupied,
        frame.coefficients.cols(),
        space.electrons,
        space.orbitals(),
    )?;
    let outside = active::factorized::correlation_outside(
        ctx,
        &canonical,
        &frame.orbital_energies,
        occupied,
        &window,
    )?;
    drop(canonical);
    let rotated = vectors(ctx, provider, &choice.coefficients)?;
    let one = ao2mo::one_electron(&frame.core, &choice.coefficients)?;
    let correction = settings
        .correlated
        .then(|| crate::resource_active_correction::factors(ctx, &one, &rotated, space))
        .transpose()?;
    let (projected, enclosed) = if settings.enclosed {
        let (projected, source) =
            super::enclosed::prepare(ctx, provider, frame, &choice.coefficients, space)?;
        (projected, Some(source))
    } else {
        (
            active::factorized::hamiltonian(ctx, &one, &rotated, space)?,
            None,
        )
    };
    if !projected.core_energy.is_finite() || !outside.is_finite() {
        return Err(invalid(
            "nonfinite retained active-space core or outside-correlation diagnostic",
        ));
    }
    let coefficients = columns(ctx, &choice.coefficients, &space.active)?;
    validate_metric(ctx, &frame.overlap, &coefficients)?;
    let binding = binding(ctx, frame, &choice, &coefficients, &projected)?;
    // The opt-in constructs spectral quantum factors from the symmetric AO
    // source, not by repairing independently rounded legacy AO-to-MO entries.
    // THC keeps its actual symmetric transported-leaf reconstruction instead.
    let constructed_factors =
        (enclosed.is_some() && matches!(provider, Model::Spectral(_))).then_some(projected.vectors);
    let info = ActiveSpaceInfo {
        bound: None,
        correction,
        electrons: space.electrons,
        orbitals: space.orbitals(),
        core_orbitals: space.core.len(),
        selection: settings.selection.into(),
        core_energy: projected.core_energy,
        occupations: choice.occupations,
        correlation_outside: Some(outside),
        correlation_outside_omitted: None,
        spin_electrons: None,
        atomic_orbitals: settings.avas.as_ref().map(|a| a.labels.clone()),
        threshold: settings
            .avas
            .as_ref()
            .map(|a| a.threshold)
            .or(settings.entropy),
        projections: choice.projections,
        entropies: choice.entropies,
    };
    ctx.check_cancelled()?;
    Ok(Target {
        enclosed,
        constructed_factors,
        coefficients,
        one_body: projected.one_body,
        core_energy: projected.core_energy,
        info: Some(info),
        binding: Some(binding),
    })
}

fn binding(
    ctx: &Ctx,
    frame: &Frame,
    choice: &Choice,
    coefficients: &Matrix<f64>,
    projected: &active::factorized::Hamiltonian,
) -> Result<InteractionActive> {
    let space = &choice.space;
    let core = columns(ctx, &choice.coefficients, &space.core)?;
    Ok(InteractionActive {
        convention: CONVENTION.into(),
        reference_orbitals: frame.coefficients.cols(),
        core: space.core.clone(),
        selected: space.active.clone(),
        coefficients_hash: content_hash(&(&space.active, coefficients.as_slice()), CONVENTION)?
            .to_string(),
        core_hash: content_hash(&(&space.core, core.as_slice()), CONVENTION)?.to_string(),
        one_body_hash: content_hash(
            &(
                projected.one_body.as_slice(),
                projected.core_energy,
                frame.nuclear,
            ),
            CONVENTION,
        )?
        .to_string(),
    })
}

struct Choice {
    coefficients: Matrix<f64>,
    space: active::ActiveSpace,
    occupations: Option<Vec<f64>>,
    projections: Option<Vec<f64>>,
    entropies: Option<Vec<f64>>,
}

fn select(
    ctx: &Ctx,
    frame: &Frame,
    vectors: &[Matrix<f64>],
    occupied: usize,
    settings: &ActiveSpaceSettings,
) -> Result<Choice> {
    let mut choice = Choice {
        coefficients: frame.coefficients.clone(),
        space: active::ActiveSpace {
            core: Vec::new(),
            active: Vec::new(),
            electrons: 0,
        },
        occupations: None,
        projections: None,
        entropies: None,
    };
    match settings.selection {
        "avas" => {
            let request = settings
                .avas
                .as_ref()
                .ok_or_else(|| invalid("missing AVAS controls"))?;
            let selected = active::avas(
                ctx,
                &frame.overlap,
                &frame.coefficients,
                occupied,
                &request.functions,
                request.threshold,
            )?;
            choice.coefficients = selected.coefficients;
            choice.space = selected.space;
            choice.projections = Some(selected.projections);
        }
        "natural" | "entropy" => {
            let natural = active::factorized::natural_orbitals(
                ctx,
                vectors,
                &frame.coefficients,
                &frame.orbital_energies,
                occupied,
            )?;
            choice.space = if settings.selection == "natural" {
                active::by_occupation(&natural, settings.electrons, settings.orbitals)?
            } else {
                let (space, entropies) = active::by_entropy(
                    &natural,
                    settings
                        .entropy
                        .ok_or_else(|| invalid("missing entropy threshold"))?,
                )?;
                choice.entropies = Some(entropies);
                space
            };
            choice.occupations = Some(
                choice
                    .space
                    .active
                    .iter()
                    .map(|&i| natural.occupations[i])
                    .collect(),
            );
            choice.coefficients = natural.coefficients;
        }
        "window" => {
            choice.space = active::window(
                occupied,
                frame.coefficients.cols(),
                settings.electrons,
                settings.orbitals,
            )?;
        }
        _ => return Err(invalid("unsupported retained active-space selector")),
    }
    Ok(choice)
}

fn vectors(
    ctx: &Ctx,
    provider: Model<'_, '_>,
    coefficients: &Matrix<f64>,
) -> Result<Vec<Matrix<f64>>> {
    (0..provider.factor_count())
        .map(|i| {
            ctx.check_cancelled()?;
            ao2mo::one_electron(&provider.reconstruct(ctx, i)?, coefficients)
        })
        .collect()
}

fn columns(ctx: &Ctx, coefficients: &Matrix<f64>, indices: &[usize]) -> Result<Matrix<f64>> {
    let mut selected = Matrix::zeros(coefficients.rows(), indices.len());
    for (target, &source) in indices.iter().enumerate() {
        ctx.check_cancelled()?;
        for row in 0..coefficients.rows() {
            selected.set(row, target, coefficients.get(row, source));
        }
    }
    Ok(selected)
}

fn validate_metric(ctx: &Ctx, overlap: &Matrix<f64>, coefficients: &Matrix<f64>) -> Result<()> {
    let metric = coefficients
        .transpose()
        .matmul(overlap)?
        .matmul(coefficients)?;
    for p in 0..metric.rows() {
        ctx.check_cancelled()?;
        for q in 0..metric.cols() {
            let value = metric.get(p, q);
            if !value.is_finite() || (value - f64::from(p == q)).abs() > 1e-8 {
                return Err(invalid(
                    "selected resource frame must be metric-orthonormal",
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn bounded(record: &InteractionActive) -> bool {
    record.convention.len() <= 128
        && record.core.len() <= 128
        && record.selected.len() <= 128
        && [
            &record.coefficients_hash,
            &record.core_hash,
            &record.one_body_hash,
        ]
        .iter()
        .all(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
}

pub(super) fn current(
    report: &qemicore_common::schema::result::ResourceInfo,
    frame: &qemicore_common::schema::interaction::InteractionResource,
    spec: &qemicore_common::schema::job::JobSpec,
) -> bool {
    let Some(request) = &spec.task.active_space else {
        return report.active_space.is_none() && frame.active.is_none();
    };
    let (Some(info), Some(record)) = (&report.active_space, &frame.active) else {
        return false;
    };
    if !bounded(record)
        || record.convention != CONVENTION
        || !(2..=frame.source_orbitals).contains(&record.reference_orbitals)
        || record.selected.len() != frame.orbitals
        || info.orbitals != frame.orbitals
        || info.core_orbitals != record.core.len()
        || !info.electrons.is_multiple_of(2)
        || info.electrons > 2 * info.orbitals
        || !info.core_energy.is_finite()
        || info.correlation_outside.is_none_or(|v| !v.is_finite())
        || info.correlation_outside_omitted.is_some()
        || info.spin_electrons.is_some()
        || !report.model.contains(if crate::resource_active_bound::requested(spec) {
            qemicore_common::schema::active_bound::RETAINED_MODEL
        } else if crate::resource_active_correction::requested(spec) { CORRELATED_MODEL } else { MODEL })
        || !crate::resource_active_correction::current(info, spec)
        || info.bound.as_ref().is_some_and(|b| !crate::resource_active_bound::retained::valid(b)
            || crate::resource_active_bound::term(b).is_err()
            || b.full_orbitals != record.reference_orbitals || b.core != record.core || b.active != record.selected
            || b.active_scalar_ha.to_bits() != info.core_energy.to_bits())
        || info.correction.as_ref().is_some_and(|c| c.full_orbitals != record.reference_orbitals
            || c.core != record.core || c.active != record.selected
            || !matches!(c.input, qemicore_common::schema::active_correction::ActiveCorrectionInput::OrbitalPairFactors { .. }))
        || record
            .core
            .iter()
            .any(|i| record.selected.binary_search(i).is_ok())
        || [&record.core, &record.selected].iter().any(|indices| {
            indices.iter().any(|&i| i >= record.reference_orbitals)
                || indices.windows(2).any(|pair| pair[0] >= pair[1])
        })
    {
        return false;
    }
    let selection = request.selection.as_deref().unwrap_or("window");
    if info.selection != selection
        || info.atomic_orbitals != request.atomic_orbitals
        || info.threshold.map(f64::to_bits) != request.threshold.map(f64::to_bits)
        || [
            info.occupations.as_ref(),
            info.projections.as_ref(),
            info.entropies.as_ref(),
        ]
        .iter()
        .flatten()
        .any(|v| v.len() != info.orbitals || v.iter().any(|x| !x.is_finite()))
    {
        return false;
    }
    let sized = || {
        info.electrons == request.electrons as usize && info.orbitals == request.orbitals as usize
    };
    match selection {
        "window" => {
            sized()
                && info.occupations.is_none()
                && info.projections.is_none()
                && info.entropies.is_none()
        }
        "natural" => {
            sized()
                && info.occupations.is_some()
                && info.projections.is_none()
                && info.entropies.is_none()
        }
        "entropy" => {
            info.occupations.is_some() && info.entropies.is_some() && info.projections.is_none()
        }
        "avas" => {
            info.projections.is_some() && info.occupations.is_none() && info.entropies.is_none()
        }
        _ => false,
    }
}
