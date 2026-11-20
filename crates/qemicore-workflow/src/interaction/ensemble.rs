//! Retained full-reference RESP ensembles; no molecular-provider fallback.
use super::{
    Ctx, Input, InteractionInfo, InteractionSpec, JobSpec, Matrix, Molecule, Result, automatic,
    config, family_config, invalid, properties,
};
use qemicore_common::schema::{
    interaction::InteractionProperties,
    job::TaskSpec,
    result::{RespResult, RespRetainedEnsemble, RespRetainedReference},
};
use qemicore_tensor::workspace::Reservation;

mod cache;
mod provider;
pub(super) use cache::{native_bytes, replay, total_bytes};

const CONVENTION: &str = "retained-full-scf-resp-ensemble/1";
pub(super) const LIMITS: &str = " Ensemble conformers rebuild the declared retained provider independently at each geometry; the primary full SCF density is reused. Additional references use no MP2 or active-space density. Automatic-family candidates keep their canonical-frame recipe across geometries; explicit rank searches run independently. Provider residuals, local-fit stationarity and replacement allowances do not certify physical accuracy or a global optimum. Explicit ordered-atom correspondence and weights are caller assertions; no conformer generation or external runtime.";

#[derive(Clone, Copy)]
pub(super) enum Mode<'a> {
    Explicit(&'a InteractionSpec),
    Family(&'a family_config::Resolved, usize),
}

impl Mode<'_> {
    fn request(self) -> Result<InteractionSpec> {
        match self {
            Self::Explicit(s) => Ok(s.clone()),
            Self::Family(c, i) => c.request(i),
        }
    }
}

pub(super) fn requested(spec: &JobSpec) -> bool {
    spec.engine.interaction.is_some() && spec.task.resp_ensemble.is_some()
}

pub(super) fn validate_request(task: &TaskSpec) -> Result<()> {
    crate::resp::mapped::validate_request(task)?;
    let Some(s) = &task.resp_ensemble else {
        return Ok(());
    };
    if s.conformers.len() >= 64
        || s.weights.len() != s.conformers.len() + 1
        || s.weights.iter().any(|v| !v.is_finite() || *v <= 0.)
        || s.conformers
            .iter()
            .any(|c| c.format.as_ref().is_some_and(|v| v.len() > 32))
        || s.conformers
            .iter()
            .try_fold(0usize, |n, c| n.checked_add(c.geom.len()))
            .is_none_or(|n| n > crate::resp::ensemble::MAX_INPUT_BYTES)
    {
        return Err(invalid(
            "RESP ensemble requires 1–64 conformers, matching positive finite weights, bounded formats and at most 1 MiB additional geometry text",
        ));
    }
    Ok(())
}

pub(super) fn with_mode<T>(
    input: &Input<'_>,
    source: &InteractionInfo,
    consume: impl FnOnce(Mode<'_>) -> Result<T>,
) -> Result<T> {
    if let Some(InteractionSpec::Automatic { family }) = &input.spec.engine.interaction {
        let controls = family_config::resolve(family)?;
        for i in 0..controls.spec().candidates.len() {
            if controls.request(i)? == source.request {
                return consume(Mode::Family(&controls, i));
            }
        }
        Err(invalid(
            "ensemble provider is not a declared family candidate",
        ))
    } else {
        consume(Mode::Explicit(&source.request))
    }
}

fn bare(spec: &JobSpec, mode: Mode<'_>) -> Result<JobSpec> {
    let mut out = spec.clone();
    out.task = TaskSpec::default();
    out.engine.interaction = Some(mode.request()?);
    out.engine.fock = None;
    out.engine.cholesky_threshold = None;
    Ok(out)
}

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("retained RESP ensemble workspace overflow"))
}

fn metadata_bytes(n: usize, count: usize, mode: Mode<'_>) -> Result<u64> {
    let request = mode.request()?;
    let selection = config::rank_controls(&request, n)?
        .map(|c| super::selection_report::workspace_bytes(n, c.max_rank))
        .transpose()?
        .unwrap_or(0);
    let record = add(2 << 20, selection)?;
    record
        .checked_mul(count as u64)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("retained RESP ensemble metadata overflow"))
}

/// Additional references are evaluated sequentially; earlier densities, bases
/// and provenance stay funded alongside the largest next-reference workspace.
pub(super) fn workspace(
    n: usize,
    mode: Mode<'_>,
    spec: &JobSpec,
    mol: &Molecule,
    moment_bytes: u64,
) -> Result<u64> {
    let Some(s) = &spec.task.resp_ensemble else {
        return Ok(0);
    };
    validate_request(&spec.task)?;
    let mut bytes = add(
        crate::resp::ensemble::retained_bytes(n, s.conformers.len()),
        metadata_bytes(n, s.weights.len(), mode)?,
    )?;
    if !s.conformers.is_empty() {
        let (plain, resolved) = config::resolve(&bare(spec, mode)?)?;
        let consumer = config::fixed_workspace(
            n,
            plain.engine.interaction.as_ref().expect("fixed"),
            &resolved,
            mol,
            0,
            0, // Bare additional references request no stockholder partition.
            moment_bytes,
        )?;
        let provider = match mode {
            Mode::Explicit(_) => 0,
            Mode::Family(c, i) => add(
                automatic::source_bytes(n)?,
                add(
                    super::selection::frame::workspace_bytes(n, n * n)?,
                    super::family_provider::workspace_bytes(n, n * n, c, i)?,
                )?,
            )?,
        };
        bytes = add(bytes, add(consumer, provider)?)?;
    }
    Ok(bytes)
}

fn record(
    source: &InteractionInfo,
    reference: String,
    density_hash: String,
) -> RespRetainedReference {
    let mut source = source.clone();
    source.family = None;
    source.properties = None;
    source.resource = None;
    RespRetainedReference {
        reference,
        density_hash,
        source: Box::new(source),
    }
}

pub(super) fn fit(
    ctx: &Ctx,
    input: &Input<'_>,
    source: &InteractionInfo,
    binding: &InteractionProperties,
    density: &Matrix<f64>,
) -> Result<RespResult> {
    with_mode(input, source, |mode| {
        let request = input.spec.task.resp_ensemble.as_ref().expect("ensemble");
        let _metadata = Reservation::new(
            ctx,
            metadata_bytes(input.basis.n_functions(), request.weights.len(), mode)?,
        )?;
        let mut references = vec![record(
            source,
            binding.reference.clone(),
            binding.density_hash.clone(),
        )];
        let mut index = 0;
        let result = crate::resp::ensemble::analyze(
            ctx,
            &input.mol,
            &input.basis,
            density,
            &input.spec.task,
            |_mol| {
                let conformer = &request.conformers[index];
                index += 1;
                let work = ctx.child(&format!("resp/conformer/{index}"));
                let _stage = work.stage("reference");
                work.check_cancelled()?;
                let mut spec = bare(&input.spec, mode)?;
                spec.mol.geom.clone_from(&conformer.geom);
                spec.mol.format.clone_from(&conformer.format);
                let additional = super::load(&work, &spec)?;
                let (density, scf, provenance) = provider::run(&work, &additional, mode)?;
                references.push(provenance);
                Ok(crate::resp::ensemble::Reference {
                    basis: additional.basis,
                    density,
                    scf,
                })
            },
        );
        match result {
            RespResult::Unavailable { error } => Err(error),
            RespResult::ComputedMapped { mut data } => {
                data.ensemble.retained = Some(RespRetainedEnsemble {
                    convention: CONVENTION.into(),
                    references,
                    model: LIMITS.trim().into(),
                });
                Ok(RespResult::ComputedMapped { data })
            }
            RespResult::Computed { mut data } => {
                data.ensemble.as_mut().expect("ensemble fit").retained =
                    Some(RespRetainedEnsemble {
                        convention: CONVENTION.into(),
                        references,
                        model: LIMITS.trim().into(),
                    });
                Ok(RespResult::Computed { data })
            }
        }
    })
}
