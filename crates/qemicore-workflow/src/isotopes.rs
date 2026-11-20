//! Named-isotope resolution and source provenance over the existing mass path.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        isotope::{IsotopeMassBlock, IsotopeMassRecord, IsotopeSpec},
        job::JobSpec,
        result::{CalcResult, NormalModesBlock, Status},
    },
};
use qemicore_mol::isotope;
use qemicore_tensor::workspace::Reservation;

#[cfg(test)]
mod tests;

pub(crate) const METHOD: &str = "native-named-isotope-assignment/1";
pub(crate) const DATA_SHA256: &str =
    "db624707ef1dc99a7b0f7b85e4c4fd3bcd710716e2ee71073213d8794324b65a";
pub(crate) const CITATION: &str = "Meng Wang, W. J. Huang, F. G. Kondev, G. Audi and S. Naimi, The AME2020 atomic mass evaluation (II). Tables, graphs and references, Chinese Physics C 45 (2021) 030003, doi:10.1088/1674-1137/abddaf";
pub(crate) const SOURCE_URL: &str = "https://doi.org/10.1088/1674-1137/abddaf";
pub(crate) const LICENSE_URL: &str = "https://creativecommons.org/licenses/by/3.0/";
pub(crate) const ADAPTATION: &str = "Qemicore adaptation, 2026-09-25: selected 40 H-Ar nuclides and mass/uncertainty columns; sorted by (Z,A); removed digit-group spaces; exact micro-u to u conversion; Table A precision takes precedence over Table I. No endorsement implied.";
const CONVENTION: &str =
    "neutral-atom masses in unified atomic mass units; not bare nuclear masses";
const UNCERTAINTY: &str = "Reported marginal mass uncertainties; correlations not imported, not independent errors, not propagated or certified bounds on molecular observables. No natural-abundance or nuclear-spin weights.";

pub(crate) struct Resolved {
    pub(crate) request: IsotopeSpec,
    pub(crate) masses: Vec<f64>,
}

fn request(spec: &JobSpec) -> Option<&IsotopeSpec> {
    spec.engine.thermo.as_ref()?.isotopes.as_ref()
}

pub(crate) fn requested(spec: &JobSpec) -> bool {
    request(spec).is_some()
}

pub(crate) fn resolve(spec: &JobSpec) -> Result<Option<Resolved>> {
    let Some(request) = request(spec) else {
        return Ok(None);
    };
    if spec.task.prop != "frequencies" {
        return Err(invalid(
            "named masses apply only to frequency/thermochemistry jobs",
        ));
    }
    if request
        .dataset
        .as_deref()
        .is_some_and(|name| name != isotope::DATASET)
    {
        return Err(invalid("unsupported isotope dataset version"));
    }
    let mol = crate::settings::molecule_of(spec)?;
    if request.labels.len() != mol.len() {
        return Err(invalid(
            "provide exactly one canonical Symbol-A label per input atom",
        ));
    }
    let mut masses = Vec::with_capacity(mol.len());
    for (index, (label, atom)) in request.labels.iter().zip(&mol.atoms).enumerate() {
        let entry = isotope::named(label).map_err(|error| match error {
            QError::InvalidInput { message, .. } => QError::InvalidInput {
                field: format!("engine.thermo.isotopes.labels[{index}]"),
                message,
            },
            other => other,
        })?;
        if entry.atomic_number != atom.z {
            return Err(invalid(&format!(
                "isotope {label} does not match input atom {}",
                index + 1
            )));
        }
        masses.push(entry.mass_u);
    }
    if let Some(explicit) = spec
        .engine
        .thermo
        .as_ref()
        .and_then(|t| t.masses_u.as_deref())
        && !same_masses(explicit, &masses)
    {
        return Err(QError::InvalidInput {
            field: "engine.thermo.masses_u".into(),
            message: "numerical masses supplied with isotope names must agree bit-for-bit with the selected dataset".into(),
        });
    }
    Ok(Some(Resolved {
        request: IsotopeSpec {
            labels: request.labels.clone(),
            dataset: Some(isotope::DATASET.into()),
        },
        masses,
    }))
}

fn workspace_bytes(atoms: usize) -> Result<u64> {
    // Two complete wire reports coexist during cache comparison; allow label,
    // table/page strings, resolved masses and fixed source notices as well.
    u64::try_from(atoms)
        .ok()
        .and_then(|n| n.checked_mul(2 * std::mem::size_of::<IsotopeMassRecord>() as u64 + 256))
        .and_then(|n| n.checked_add(2 * 1024 * 1024))
        .ok_or_else(|| invalid("isotope report workspace overflow"))
}

pub(crate) fn add_workspace(spec: &JobSpec, atoms: usize, base: u64) -> Result<u64> {
    if !requested(spec) {
        return Ok(base);
    }
    base.checked_add(workspace_bytes(atoms)?)
        .ok_or_else(|| invalid("combined isotope job workspace overflow"))
}

pub(crate) fn admit(ctx: &Ctx, spec: &JobSpec) -> Result<()> {
    if requested(spec) {
        ctx.check_cancelled()?;
        let plan = crate::plan_with_ctx(ctx, spec)?;
        ctx.memory().check(plan.memory.required_bytes)?;
    }
    Ok(())
}

struct Retained<'a> {
    value: IsotopeMassBlock,
    _memory: Reservation<'a>,
}

fn build<'a>(ctx: &'a Ctx, spec: &JobSpec) -> Result<Option<Retained<'a>>> {
    let Some(request) = request(spec) else {
        return Ok(None);
    };
    ctx.check_cancelled()?;
    let memory = Reservation::new(ctx, workspace_bytes(request.labels.len())?)?;
    let resolved = resolve(spec)?.ok_or_else(|| internal("missing named-mass request"))?;
    let mut atoms = Vec::with_capacity(resolved.masses.len());
    for label in resolved.request.labels {
        ctx.check_cancelled()?;
        let entry = isotope::named(&label)?;
        atoms.push(IsotopeMassRecord {
            label,
            atomic_number: entry.atomic_number,
            mass_number: entry.mass_number,
            mass_u: entry.mass_u,
            uncertainty_u: entry.uncertainty_u,
            source_table: match entry.source_table {
                isotope::SourceTable::A => "A",
                isotope::SourceTable::I => "I",
            }
            .into(),
            source_page: format!("030003-{}", entry.source_page),
        });
    }
    ctx.check_cancelled()?;
    Ok(Some(Retained {
        value: IsotopeMassBlock {
            method: METHOD.into(),
            dataset: isotope::DATASET.into(),
            data_sha256: DATA_SHA256.into(),
            source_citation: CITATION.into(),
            source_url: SOURCE_URL.into(),
            license: "CC-BY-3.0".into(),
            license_url: LICENSE_URL.into(),
            adaptation: ADAPTATION.into(),
            mass_convention: CONVENTION.into(),
            uncertainty_note: UNCERTAINTY.into(),
            atoms,
        },
        _memory: memory,
    }))
}

pub(crate) fn attach(ctx: &Ctx, spec: &JobSpec, result: &mut CalcResult) -> Result<()> {
    if !requested(spec) || result.status == Status::Fail {
        return Ok(());
    }
    let report = build(ctx, spec)?.ok_or_else(|| internal("missing source report"))?;
    if !actual_masses_match(&report.value, result) {
        return Err(internal(
            "frequency/thermochemistry masses disagree with named source",
        ));
    }
    ctx.check_cancelled()?;
    result
        .thermo
        .as_mut()
        .ok_or_else(|| internal("missing thermochemistry"))?
        .isotopes = Some(report.value);
    Ok(())
}

fn normal_modes(result: &CalcResult) -> Option<&NormalModesBlock> {
    match (&result.freq, &result.freq_analytic) {
        (Some(freq), None) => freq.normal_modes.as_ref(),
        (None, Some(freq)) => Some(&freq.normal_modes),
        _ => None,
    }
}

fn actual_masses_match(expected: &IsotopeMassBlock, result: &CalcResult) -> bool {
    let Some(normal) = normal_modes(result) else {
        return false;
    };
    let Some(masses) = result.thermo.as_ref().and_then(|t| t.masses_u.as_deref()) else {
        return false;
    };
    let count = expected.atoms.len();
    masses.len() == count
        && normal.masses_u.len() == count
        && normal.symbols.len() == count
        && expected.atoms.iter().enumerate().all(|(i, atom)| {
            masses[i].to_bits() == atom.mass_u.to_bits()
                && normal.masses_u[i].to_bits() == atom.mass_u.to_bits()
                && qemicore_mol::element::symbol(atom.atomic_number).ok()
                    == Some(normal.symbols[i].as_str())
        })
}

pub(crate) fn is_current(ctx: &Ctx, spec: &JobSpec, result: &CalcResult) -> Result<bool> {
    let stored = result.thermo.as_ref().and_then(|t| t.isotopes.as_ref());
    if !requested(spec) {
        return Ok(stored.is_none());
    }
    ctx.check_cancelled()?;
    let Some(stored) = stored else {
        return Ok(false);
    };
    if result.status == Status::Fail {
        return Ok(false);
    }
    let expected = build(ctx, spec)?.ok_or_else(|| internal("missing source report"))?;
    let matches =
        same_report(stored, &expected.value) && actual_masses_match(&expected.value, result);
    ctx.check_cancelled()?;
    Ok(matches)
}

fn same_report(a: &IsotopeMassBlock, b: &IsotopeMassBlock) -> bool {
    a.method == b.method
        && a.dataset == b.dataset
        && a.data_sha256 == b.data_sha256
        && a.source_citation == b.source_citation
        && a.source_url == b.source_url
        && a.license == b.license
        && a.license_url == b.license_url
        && a.adaptation == b.adaptation
        && a.mass_convention == b.mass_convention
        && a.uncertainty_note == b.uncertainty_note
        && a.atoms.len() == b.atoms.len()
        && a.atoms.iter().zip(&b.atoms).all(|(a, b)| {
            a.label == b.label
                && a.atomic_number == b.atomic_number
                && a.mass_number == b.mass_number
                && a.mass_u.to_bits() == b.mass_u.to_bits()
                && a.uncertainty_u.to_bits() == b.uncertainty_u.to_bits()
                && a.source_table == b.source_table
                && a.source_page == b.source_page
        })
}

fn same_masses(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.thermo.isotopes".into(),
        message: message.into(),
    }
}

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "isotopes".into(),
        message: message.into(),
    }
}
