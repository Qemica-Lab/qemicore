//! One-body diagnostics of the actual full retained SCF density.
use super::{Ctx, Input, Matrix, Result, invalid, resource::digest};
use qemicore_common::{
    QError,
    error::{Severity, Warning},
    hash::content_hash,
    schema::{
        interaction::{InteractionInfo, InteractionProperties, InteractionPropertyFailure},
        job::JobSpec,
        result::{
            CalcResult, DipoleBlock, HexadecapoleBlock, OctupoleBlock, Properties, QuadrupoleBlock,
        },
    },
};
use qemicore_ints::MdEngine;
use qemicore_props::population::owned;
use qemicore_tensor::workspace::Reservation;

mod cache;
pub(super) mod charges;
mod ionic;
mod localization;
mod partitions;
mod stockholder;
#[cfg(test)]
mod tests;
pub(super) use cache::current;
pub(super) use stockholder::workspace as hirshfeld_workspace;

const CONVENTION: &str = "retained-full-scf-reference-properties/2";
const MODEL: &str = "Properties of the full retained SCF reference density. MP2 energy, classical frozen-core/FNO and quantum active-space selection do not turn this into a correlated, core-only or active-space density. Unrestricted properties use alpha plus beta densities; spin populations use their difference. Population charges are partition conventions, not observables or energy-error terms. Electric moments use native nuclear-charge origins and Buckingham conventions. Requested ESP/RESP charges fit the native potential of this same full reference, using declared sampling and chemical constraints; they are not physical accuracy or force-field compatibility certificates. No physical accuracy, basis convergence or density-response certificate; no additional SCF or external runtime.";
const WARNING: &str = "RETAINED_PROPERTY_UNAVAILABLE";

#[derive(Clone, Copy)]
pub(super) enum Density<'a> {
    Restricted(&'a Matrix<f64>),
    Spins(&'a Matrix<f64>, &'a Matrix<f64>, &'static str),
}

pub(super) fn workspace(
    n: usize,
    task: &qemicore_common::schema::job::TaskSpec,
    mol: &qemicore_mol::Molecule,
    conformer_bytes: u64,
    hirshfeld_bytes: u64,
    moment_bytes: u64,
) -> Result<u64> {
    let fits = charges::workspace(task, mol)?;
    let partitions = partitions::workspace(n, task, mol)?;
    workspace_with_parts(
        n,
        task,
        mol,
        conformer_bytes,
        hirshfeld_bytes,
        moment_bytes,
        fits,
        partitions,
    )
}

pub(super) fn geometry_bound_workspace(
    n: usize,
    task: &qemicore_common::schema::job::TaskSpec,
    mol: &qemicore_mol::Molecule,
    hirshfeld_bytes: u64,
    moment_bytes: u64,
) -> Result<u64> {
    // Optimization refuses conformer ensembles. Native neutral/ionic atomic
    // reference and quadrature prices depend on elements, basis shape and grid
    // rules, not moving molecular coordinates; retain their existing quote.
    workspace_with_parts(
        n,
        task,
        mol,
        0,
        hirshfeld_bytes,
        moment_bytes,
        charges::geometry_bound_workspace(task, mol)?,
        partitions::geometry_bound_workspace(n, task, mol)?,
    )
}

fn workspace_with_parts(
    n: usize,
    task: &qemicore_common::schema::job::TaskSpec,
    mol: &qemicore_mol::Molecule,
    conformer_bytes: u64,
    hirshfeld_bytes: u64,
    moment_bytes: u64,
    fits: u64,
    partitions: u64,
) -> Result<u64> {
    let localization = localization::workspace(n, mol.len(), task.localize.as_deref())?;
    let n = u64::try_from(n).map_err(|_| invalid("property workspace overflow"))?;
    n.checked_mul(n)
        .and_then(|v| v.checked_mul(256))
        .and_then(|v| v.checked_add(32 << 20))
        .and_then(|v| v.checked_add(fits))
        .and_then(|v| v.checked_add(partitions))
        .and_then(|v| v.checked_add(localization))
        .and_then(|v| v.checked_add(conformer_bytes))
        .and_then(|v| v.checked_add(hirshfeld_bytes))
        .and_then(|v| v.checked_add(moment_bytes))
        .and_then(|v| v.checked_add((1 << 20) - 1))
        .map(|v| (v >> 20) << 20)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("property workspace overflow"))
}

fn execution_workspace(input: &Input<'_>, source: &InteractionInfo) -> Result<u64> {
    let extra = super::ensemble::with_mode(input, source, |mode| {
        super::ensemble::workspace(
            input.basis.n_functions(),
            mode,
            &input.spec,
            &input.mol,
            input.moment_bytes,
        )
    })?;
    workspace(
        input.basis.n_functions(),
        &input.spec.task,
        &input.mol,
        extra,
        input.hirshfeld_bytes,
        input.moment_bytes,
    )
}

pub(super) fn attach(
    ctx: &Ctx,
    input: &Input<'_>,
    source: &InteractionInfo,
    overlap: &Matrix<f64>,
    reference: Density<'_>,
    orbitals: Option<(&Matrix<f64>, usize)>,
    result: &mut CalcResult,
) -> Result<InteractionProperties> {
    ctx.check_cancelled()?;
    let bytes = execution_workspace(input, source)?;
    let _region = Reservation::new(ctx, bytes)?;
    // Density/report/hash storage is distinct from native matrix reservations.
    let work = ctx
        .child("reference-properties")
        .with_memory_limit(bytes - (8 << 20));
    let _stage = work.stage("properties/reference");
    work.check_cancelled()?;
    let (owned, spins, kind) = match reference {
        Density::Restricted(_) => (None, None, "restricted"),
        Density::Spins(a, b, kind) => (Some(a.axpy(1.0, b)?), Some((a, b)), kind),
    };
    let density = match reference {
        Density::Restricted(p) => p,
        Density::Spins(..) => owned.as_ref().expect("spin sum"),
    };
    let n = input.basis.n_functions();
    if density.rows() != n
        || density.cols() != n
        || !density.all_finite()
        || !density.is_symmetric(1e-9)
        || overlap.rows() != n
        || overlap.cols() != n
        || !overlap.all_finite()
    {
        return Err(invalid(
            "finite full SCF density and overlap required for properties",
        ));
    }
    let mut binding = InteractionProperties {
        convention: CONVENTION.into(),
        reference: kind.into(),
        atoms: input.mol.len(),
        request_hash: input.spec.content_hash()?.to_string(),
        density_hash: density_hash(overlap, density, spins, kind)?,
        occupied_orbitals_hash: if input.resolved.localize.is_some() {
            let (c, occupied) = orbitals.ok_or_else(|| invalid("missing occupied SCF frame"))?;
            Some(localization::frame_hash(&work, c, occupied)?)
        } else {
            None
        },
        response: None,
        report_hash: String::new(),
        failures: Vec::new(),
        model: stockholder::model(&input.spec.task),
    };
    let mut props = produce(&work, input, overlap, density, spins, &mut binding.failures)?;
    partitions::attach(
        &work,
        input,
        density,
        spins,
        &mut props,
        &mut binding.failures,
    )?;
    stockholder::attach(&work, input, density, &mut props, &mut binding.failures)?;
    ionic::attach(&work, input, density, &mut props, &mut binding.failures)?;
    if input.spec.task.resp_ensemble.is_some() {
        let fit = super::ensemble::fit(&work, input, source, &binding, density);
        props.resp = diagnostic(&work, &mut binding.failures, "resp", fit)?;
        binding.model = MODEL.replace(
            "no additional SCF or external runtime.",
            "the primary SCF reference is reused.",
        );
        binding.model.push_str(super::ensemble::LIMITS);
    } else {
        charges::attach(&work, input, density, &mut props, &mut binding.failures)?;
    }
    if input.resolved.localize.is_some() {
        let (c, occupied) = orbitals.ok_or_else(|| invalid("missing occupied SCF frame"))?;
        props.localized = diagnostic(
            &work,
            &mut binding.failures,
            "localized",
            localization::produce(&work, input, c, occupied),
        )?;
        binding.model.push_str(localization::LIMITS);
    }
    cache::sanitize(&mut props, &mut binding.failures);
    result.warnings.extend(partitions::warnings(&props));
    result.warnings.extend(ionic::warnings(&props));
    binding.report_hash = report_hash(&work, source, &binding, &props)?;
    for failure in &binding.failures {
        result.warnings.push(Warning {
            code: WARNING.into(),
            severity: Severity::Warning,
            stage: "properties/reference".into(),
            message: format!(
                "Retained SCF-reference {} is unavailable: {}",
                failure.property, failure.error
            ),
        });
    }
    work.check_cancelled()?;
    result.props = Some(props);
    Ok(binding)
}

pub(super) fn density_hash(
    overlap: &Matrix<f64>,
    total: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
    kind: &str,
) -> Result<String> {
    content_hash(
        &(
            overlap.rows(),
            overlap.as_slice(),
            total.as_slice(),
            spins.map(|(a, b)| (a.as_slice(), b.as_slice())),
            kind,
        ),
        CONVENTION,
    )
    .map(|v| v.to_string())
}

fn diagnostic<T>(
    ctx: &Ctx,
    failures: &mut Vec<InteractionPropertyFailure>,
    property: &str,
    value: Result<T>,
) -> Result<Option<T>> {
    ctx.check_cancelled()?;
    match value {
        Ok(value) => Ok(Some(value)),
        Err(error @ (QError::Cancelled { .. } | QError::MemoryExceeded { .. })) => Err(error),
        Err(error) => {
            failures.push(InteractionPropertyFailure {
                property: property.into(),
                error,
            });
            Ok(None)
        }
    }
}

fn produce(
    ctx: &Ctx,
    input: &Input<'_>,
    overlap: &Matrix<f64>,
    density: &Matrix<f64>,
    spins: Option<(&Matrix<f64>, &Matrix<f64>)>,
    failures: &mut Vec<InteractionPropertyFailure>,
) -> Result<Properties> {
    let mol = &input.mol;
    let basis = &input.basis;
    // Callers fund retained output separately: fixed outer population owner,
    // family winner/candidate envelopes, or nuclear/ensemble result envelopes.
    // Release each contraction's scratch before starting the next one. The
    // enclosing property workspace funds the native owned allowance meanwhile.
    let mulliken = diagnostic(
        ctx,
        failures,
        "mulliken",
        owned::mulliken(ctx, density, overlap, basis, mol),
    )?
    .map(|v| v.into_value().charges);
    let lowdin = diagnostic(
        ctx,
        failures,
        "lowdin",
        owned::lowdin(ctx, density, overlap, basis, mol),
    )?
    .map(|v| v.into_value().charges);
    let spin = match spins {
        Some((a, b)) => diagnostic(
            ctx,
            failures,
            "spin",
            owned::spin_populations(ctx, a, b, overlap, basis, mol),
        )?
        .map(owned::Owned::into_value),
        None => None,
    };
    let dipole = diagnostic(
        ctx,
        failures,
        "dipole",
        qemicore_props::native_moments::dipole(ctx, mol, basis, density),
    )?;
    let quadrupole = diagnostic(
        ctx,
        failures,
        "quadrupole",
        qemicore_props::native_moments::quadrupole(ctx, mol, basis, density),
    )?;
    let octupole = diagnostic(
        ctx,
        failures,
        "octupole",
        qemicore_props::native_moments::octupole(ctx, mol, basis, density),
    )?;
    let hexadecapole = diagnostic(
        ctx,
        failures,
        "hexadecapole",
        qemicore_props::native_moments::hexadecapole(ctx, mol, basis, density),
    )?;
    Ok(Properties {
        mulliken: mulliken.unwrap_or_default(),
        lowdin: lowdin.unwrap_or_default(),
        spin,
        dipole: dipole.map(|v| DipoleBlock {
            au: v.au,
            debye: v.debye(),
            magnitude_debye: v.magnitude_debye(),
            origin_bohr: v.origin,
        }),
        quadrupole: quadrupole.map(|v| QuadrupoleBlock {
            au: v.traceless_au,
            debye_angstrom: v.debye_angstrom(),
            origin_bohr: v.origin,
        }),
        octupole: octupole.map(|v| OctupoleBlock {
            au: v.traceless_au,
            debye_angstrom_squared: v.debye_angstrom_squared(),
            origin_bohr: v.origin,
        }),
        hexadecapole: hexadecapole.map(|v| HexadecapoleBlock {
            au: v.traceless_au,
            debye_angstrom_cubed: v.debye_angstrom_cubed(),
            origin_bohr: v.origin,
        }),
        bond_orders: None,
        multipoles: None,
        esp: None,
        resp: None,
        hirshfeld: None,
        becke: None,
        bader: None,
        hirshfeld_i: None,
        localized: None,
        irreps: None,
    })
}

pub(super) fn report_hash(
    ctx: &Ctx,
    source: &InteractionInfo,
    binding: &InteractionProperties,
    props: &Properties,
) -> Result<String> {
    let baseline = digest::hash(
        ctx,
        &(
            &source.basis_hash,
            &source.retained_hash,
            &source.request,
            &binding.convention,
            &binding.reference,
            binding.atoms,
            &binding.request_hash,
            &binding.density_hash,
            &binding.failures,
            &binding.model,
            props,
        ),
        CONVENTION,
    )?;
    // Unrequested jobs keep the exact existing /2 digest and wire form.
    let baseline = match &binding.occupied_orbitals_hash {
        Some(frame) => digest::hash(
            ctx,
            &(baseline, frame),
            "retained-localized-property-report/1",
        ),
        None => Ok(baseline),
    }?;
    match &binding.response {
        Some(response) => digest::hash(
            ctx,
            &(baseline, response),
            "retained-response-property-report/1",
        ),
        None => Ok(baseline),
    }
}
