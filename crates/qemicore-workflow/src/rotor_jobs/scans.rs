//! Fresh rigid/relaxed-model composition on the native analytic-frequency surface.
use qemicore_basis::BasisSet;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    error::Warning,
    schema::{
        job::JobSpec,
        result::ThermoBlock,
        rotor::scan::{RotorScanEvaluation, RotorScanSpec},
    },
    units::{Angle, Energy},
};
use qemicore_mol::{
    Molecule,
    molecule::masses_u,
    topology::{Bond, Topology},
};
use qemicore_opt::thermo::{
    self,
    rotor::{
        replacement,
        scan::{self, model::refinement as joint},
        variable,
    },
};
use qemicore_tensor::workspace::Reservation;
use std::cell::RefCell;

mod cache;
mod controls;
pub(crate) mod counting;
pub(crate) mod matching;
mod native;
pub(crate) mod relaxed;
#[cfg(test)]
mod tests;
mod wire;
pub(super) use cache::is_current;
pub(super) use relaxed::cache_payload_bytes;

pub(crate) const METHOD: &str = "native-fresh-rigid-rotor-thermochemistry/1";
pub(crate) const NOTE: &str = "Explicit independent rigid-fragment scans and intrinsic variable-inertia rotors replace selected positive harmonic modes. Fresh native electronic references and two joint grid/spectrum intervals establish finite observed stability, not global branches, electronic-state continuity, full molecular reduction or physical accuracy. No automatic bond, axis, mode or symmetry assignment; no relaxed path, nuclear-spin weights or fitted mean-inertia substitution.";
const OWNED_BYTES: u64 = 32 << 20;
const MAX_MODELS: usize = 8;
use native::Native;

pub(crate) fn request(spec: &JobSpec) -> Option<&[RotorScanSpec]> {
    spec.engine
        .thermo
        .as_ref()?
        .rotor_scans
        .as_deref()
        .filter(|s| !s.is_empty())
}

pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    matching::validate_settings(spec)?;
    counting::validate_settings(spec)?;
    let Some(models) = request(spec) else {
        return Ok(());
    };
    if models.len() > MAX_MODELS
        || spec.mol.geom.len() > (1 << 20)
        || models.iter().any(|m| {
            m.bonds.len() > 8128
                || m.formal_charges.len() > 128
                || m.grids.len() > joint::MAX_STEPS
                || m.cutoffs.len() > joint::MAX_STEPS
        })
    {
        return Err(invalid(
            "scan requests exceed the bounded models, graph, schedule or geometry domain",
        ));
    }
    if !crate::frequency_response::requested(spec)
        || crate::interaction::requested(spec)
        || crate::periodic::requested(spec)
        || crate::x2c::requested(spec)
        || super::request(spec).is_some()
    {
        return Err(QError::Unsupported {
            what: "fresh rotor scans require ordinary native analytic frequency jobs, without supplied rotor replacements".into(),
            hint: Some("use engine.hessian_response=analytic with explicit rigid rotor_scans; other scan job routes are not implemented".into()),
        });
    }
    crate::frequency_response::resolve(spec)?;
    let mol = crate::settings::molecule_of(spec)?;
    if !(4..=128).contains(&mol.len()) {
        return Err(invalid("fresh rotor jobs require 4..=128 atoms"));
    }
    let temperature = super::conditions(spec)?.temperature;
    for (i, model) in models.iter().enumerate() {
        relaxed::validate(spec, &mol, model)?;
        if model.symmetry.is_none() && counting::requested(spec).is_none() {
            return Err(invalid(
                "an explicit per-axis symmetry is required without rotor_counting",
            ));
        }
        if model.mode.is_some_and(|m| m >= 3 * mol.len() - 5)
            || (model.mode.is_none() && matching::requested(spec).is_none())
            || models[..i].iter().any(|p| {
                (model.mode.is_some() && p.mode == model.mode)
                    || p.axis == model.axis
                    || p.axis == [model.axis[1], model.axis[0]]
            })
        {
            return Err(invalid(
                "distinct original modes and undirected rotor axes are required",
            ));
        }
        let graph = topology(&mol, model)?;
        if (matching::requested(spec).is_some() || counting::requested(spec).is_some())
            && graph != topology(&mol, &models[0])?
        {
            return Err(invalid(
                "matched or jointly counted candidates must share the same explicit topology",
            ));
        }
        let temperatures = [temperature];
        let (scan, joint) = controls::native(model, &temperatures, 1)?;
        if let Some(s) = model.relaxation {
            joint::relaxed_workspace_bytes(relaxed::settings(s, scan), joint)?;
        } else {
            joint::workspace_bytes(scan, joint)?;
        }
    }
    Ok(())
}

pub(crate) fn resolve(spec: &JobSpec) -> Result<Option<Vec<RotorScanSpec>>> {
    validate_request(spec)?;
    let Some(models) = request(spec) else {
        return Ok(None);
    };
    let mut models = models.to_vec();
    models.sort_unstable_by_key(|m| m.mode);
    if matching::requested(spec).is_some() {
        models.sort_unstable_by_key(|m| m.axis);
    }
    for model in &mut models {
        for bond in &mut model.bonds {
            bond[..2].sort_unstable();
        }
        model.bonds.sort_unstable();
        if model.formal_charges.iter().all(|&q| q == 0) {
            model.formal_charges.clear();
        }
    }
    Ok(Some(models))
}

fn topology(mol: &Molecule, model: &RotorScanSpec) -> Result<Topology> {
    let bonds = model
        .bonds
        .iter()
        .map(|&[a, b, order]| {
            Ok(Bond {
                atoms: [a, b],
                order: u8::try_from(order).map_err(|_| invalid("invalid bond order"))?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Topology::new(mol, &bonds, &model.formal_charges, &[])
}

fn callback_workspace(spec: &JobSpec, mol: &Molecule) -> Result<u64> {
    let basis = BasisSet::build(&spec.method.basis, mol)?;
    crate::frequency_response::validate_domain(spec, mol, &basis)?;
    // The existing full response bound covers native reference construction and
    // moving KS tables. Add the HF construction peak explicitly: no assumption
    // that a Hessian's scratch is larger than its constructor's scratch.
    crate::frequency_response::workspace_bytes(spec, basis.n_functions(), mol.len())?
        .checked_add(
            qemicore_scf::cphf::directional::molecular::REFERENCE_BYTES
                + qemicore_scf::cphf::directional::molecular::REFERENCE_SCRATCH_BYTES
                + if relaxed::requested(spec) {
                    relaxed::CALLBACK_OUTPUT_BYTES
                } else {
                    0
                },
        )
        .ok_or_else(|| invalid("scan callback workspace overflow"))
}

fn workspace(ctx: &Ctx, spec: &JobSpec, mol: &Molecule) -> Result<(u64, u64)> {
    let models = request(spec).ok_or_else(|| invalid("missing rotor scans"))?;
    let masses = masses_u(
        mol,
        spec.engine
            .thermo
            .as_ref()
            .and_then(|t| t.masses_u.as_deref()),
    )?;
    let callback = callback_workspace(spec, mol)?;
    let temperatures = [super::conditions(spec)?.temperature];
    let mut peak =
        replacement::workspace_bytes_with_masses(ctx, mol, &masses, 3 * mol.len(), models.len())?;
    peak = peak.max(matching::peak(spec));
    peak = peak.max(counting::peak(spec, mol.len(), models.len())?);
    for model in models {
        let graph = topology(mol, model)?;
        // Reject rings, disconnected graphs, invalid axes and negligible inertia
        // before any SCF, using the same geometry semantics as the native scan.
        qemicore_opt::thermo::rotor::geometry::run(
            ctx,
            mol,
            &graph,
            model.axis,
            &masses,
            Angle::radians(0.),
        )?;
        let (source, joint) = controls::native(model, &temperatures, callback)?;
        peak = peak.max(if let Some(s) = model.relaxation {
            qemicore_opt::internal::Coordinates::new(
                ctx,
                mol,
                vec![qemicore_opt::internal::Primitive::Dihedral(s.torsion)],
            )?;
            joint::relaxed_workspace_bytes(relaxed::settings(s, source), joint)?
        } else {
            joint::workspace_bytes(source, joint)?
        });
    }
    Ok((peak, callback))
}

pub(super) fn add_workspace(ctx: &Ctx, spec: &JobSpec, mol: &Molecule, base: u64) -> Result<u64> {
    let (peak, _) = workspace(ctx, spec, mol)?;
    let cache_storage = super::cache_storage_bytes(spec)?;
    let retained = counting::retained_bytes(
        spec,
        mol.len(),
        request(spec)
            .ok_or_else(|| invalid("missing scan models"))?
            .len(),
    )?;
    base.checked_add(OWNED_BYTES)
        .and_then(|b| b.checked_add(relaxed::retained_bytes(spec)))
        .and_then(|b| b.checked_add(retained))
        .and_then(|b| {
            b.checked_add(
                if matching::requested(spec).is_some() || relaxed::requested(spec) {
                    OWNED_BYTES
                } else {
                    0
                },
            )
        })
        .and_then(|b| b.checked_add(cache_storage))
        .and_then(|b| b.checked_add(peak))
        .ok_or_else(|| invalid("scan job workspace overflow"))
}

fn reference(ctx: &Ctx, spec: &JobSpec, mol: &Molecule) -> Result<RotorScanEvaluation> {
    let basis = BasisSet::build(&spec.method.basis, mol)?;
    let r = crate::frequency_response::Reference::new(ctx, spec, mol, &basis)?;
    Ok(RotorScanEvaluation {
        energy_hartree: r.energy(),
        iterations: r.iterations(),
    })
}

struct Retained<'a> {
    value: ThermoBlock,
    _memory: Reservation<'a>,
}

pub(crate) fn evaluate(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    waves: &[f64],
    modes: Option<&qemicore_common::schema::result::NormalModesBlock>,
    conditions: thermo::Conditions,
    molecular_energy: f64,
    warnings: &mut Vec<Warning>,
) -> Result<ThermoBlock> {
    Ok(build(
        ctx,
        spec,
        mol,
        waves,
        modes,
        conditions,
        molecular_energy,
        warnings,
    )?
    .value)
}

fn build<'a>(
    ctx: &'a Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    waves: &[f64],
    modes: Option<&qemicore_common::schema::result::NormalModesBlock>,
    conditions: thermo::Conditions,
    molecular_energy: f64,
    warnings: &mut Vec<Warning>,
) -> Result<Retained<'a>> {
    ctx.check_cancelled()?;
    validate_request(spec)?;
    let (peak, callback) = workspace(ctx, spec, mol)?;
    let retained = counting::retained_bytes(
        spec,
        mol.len(),
        request(spec)
            .ok_or_else(|| invalid("missing scan models"))?
            .len(),
    )?;
    let memory = Reservation::new(
        ctx,
        OWNED_BYTES + retained + relaxed::retained_bytes(spec) + peak,
    )?;
    let child = ctx.child("fresh-rotor-jobs").with_memory_limit(peak);
    let mut models = resolve(spec)?.ok_or_else(|| invalid("missing scan models"))?;
    let original_models = models.clone();
    let matched = matching::adopt(
        &child,
        spec,
        mol,
        waves,
        modes,
        &mut models,
        molecular_energy,
    )?;
    validate_selected(mol, waves, &models, molecular_energy)?;
    let explicit_masses = spec
        .engine
        .thermo
        .as_ref()
        .and_then(|t| t.masses_u.as_deref());
    let masses = masses_u(mol, explicit_masses)?;
    let (native, evaluations): (Vec<_>, Vec<_>) = models
        .iter()
        .map(|model| {
            sample_model(
                &child,
                spec,
                mol,
                model,
                &masses,
                conditions.temperature,
                callback,
            )
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();
    let counted = counting::analyze(&child, spec, mol, &models, &native, &masses)?;
    let selected = models
        .iter()
        .zip(&native)
        .map(|(model, source)| source.replacement(model.mode))
        .collect::<Result<Vec<_>>>()?;
    let corrected = replacement::run_with_masses(
        &child,
        mol,
        waves,
        spec.mol.mult,
        conditions,
        &masses,
        &selected,
    )?;
    let mut value = wire::compose(
        wire::Composition {
            ctx: &child,
            mol,
            spec,
            callback,
            molecular_energy,
        },
        &models,
        &native,
        evaluations,
        corrected,
        masses,
        explicit_masses,
        warnings,
    )?;
    if let Some(evidence) = matched {
        matching::attach(&mut value, &original_models, evidence)?;
    }
    if let Some(evidence) = counted {
        counting::attach(&mut value, spec, evidence)?;
    }
    ctx.check_cancelled()?;
    Ok(Retained {
        value,
        _memory: memory,
    })
}

fn validate_selected(
    mol: &Molecule,
    waves: &[f64],
    models: &[RotorScanSpec],
    energy: f64,
) -> Result<()> {
    if !energy.is_finite()
        || waves.len() > 3 * mol.len()
        || waves.iter().any(|v| !v.is_finite())
        || models
            .iter()
            .any(|m| m.mode.and_then(|i| waves.get(i)).is_none_or(|w| *w <= 0.))
    {
        return Err(invalid(
            "finite reference and in-range positive original modes are required",
        ));
    }
    Ok(())
}

fn sample_model(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    model: &RotorScanSpec,
    masses: &[f64],
    temperature: f64,
    callback: u64,
) -> Result<(Native, Vec<RotorScanEvaluation>)> {
    if model.relaxation.is_some() {
        return relaxed::sample(ctx, spec, mol, model, masses, temperature, callback);
    }
    let calls = RefCell::new(Vec::with_capacity(
        model.grids.iter().map(|n| 2 * n + 1).sum(),
    ));
    let graph = topology(mol, model)?;
    let temperatures = [temperature];
    let (source, controls) = controls::native(model, &temperatures, callback)?;
    let refined = joint::run(
        ctx,
        mol,
        &graph,
        model.axis,
        masses,
        source,
        controls,
        |c, geometry| {
            let result = reference(c, spec, geometry)?;
            let energy = Energy::hartree(result.energy_hartree);
            calls.borrow_mut().push(result);
            Ok(energy)
        },
    )?
    .into_converged()?;
    Ok((Native::Rigid(Box::new(refined)), calls.into_inner()))
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.thermo.rotor_scans".into(),
        message: message.into(),
    }
}

fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(QError::Numeric {
            operation: "rotor scan thermochemistry".into(),
            message: "nonfinite reference shift or thermal total".into(),
        })
    }
}
