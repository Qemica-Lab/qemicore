//! Rebuild each conformer's actual AO or canonical-family operator.
use super::super::{
    PARSER_BYTES, Screening, cholesky, family_provider, reference, selection, with_provider,
};
use super::{Ctx, Input, Matrix, Mode, Result, automatic, properties, record};
use qemicore_common::schema::result::{RespConformerScf, RespRetainedReference};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};

type Output = (Matrix<f64>, RespConformerScf, RespRetainedReference);

pub(super) fn run(ctx: &Ctx, input: &Input<'_>, mode: Mode<'_>) -> Result<Output> {
    match mode {
        Mode::Explicit(_) => with_provider(ctx, input, |work, provider, bytes, source| {
            let r = reference::run(work, input, provider.provider(), bytes)?;
            extract(input, r, source.interaction.as_ref().expect("source"))
        }),
        Mode::Family(controls, index) => {
            let n = input.basis.n_functions();
            let source = ctx.reserve_memory(automatic::source_bytes(n)?)?;
            let cd = cholesky::decompose_direct(
                &source,
                &input.basis,
                controls.spec().cholesky_threshold,
                Screening { threshold: 0. },
            )?;
            let mut vectors = Vec::with_capacity(cd.rank.max(1));
            for values in cd.vectors.chunks_exact(n * n) {
                ctx.check_cancelled()?;
                vectors.push(Matrix::from_col_major(n, n, values.to_vec())?.transpose());
            }
            if vectors.is_empty() {
                vectors.push(Matrix::zeros(n, n));
            }
            let overlap = MdEngine.one_electron(
                &source,
                &input.mol,
                &input.basis,
                OneElectronOperator::Overlap,
                Derivative::Value,
            )?;
            let frame = selection::frame::build(
                ctx,
                &overlap,
                &vectors,
                input.resolved.scf.linear_dependency_threshold,
            )?;
            family_provider::with_provider(ctx, &frame, controls, index, |candidate| {
                let consumer = ctx.reserve_memory(input.bytes - PARSER_BYTES)?;
                let source = automatic::source_report(
                    &consumer,
                    input,
                    &cd,
                    controls.request(index)?,
                    &candidate,
                )?;
                let r = reference::run(
                    &consumer,
                    input,
                    candidate.provider.operator(),
                    candidate.provider.mean_field_workspace_bytes()?,
                )?;
                extract(input, r, source.interaction.as_ref().expect("source"))
            })
        }
    }
}

fn extract(
    input: &Input<'_>,
    r: reference::Reference,
    source: &super::InteractionInfo,
) -> Result<Output> {
    let (density, kind, hash, energy, iterations, residual, stability) = match r.state {
        reference::State::Restricted(v) => {
            let hash = properties::density_hash(&r.overlap, &v.density, None, "restricted")?;
            (
                v.density,
                "restricted",
                hash,
                v.energy_total,
                v.iterations,
                v.residual,
                v.stability,
            )
        }
        reference::State::Unrestricted(v) => {
            let p = v.alpha.density.axpy(1., &v.beta.density)?;
            let hash = properties::density_hash(
                &r.overlap,
                &p,
                Some((&v.alpha.density, &v.beta.density)),
                "unrestricted",
            )?;
            (
                p,
                "unrestricted",
                hash,
                v.energy_total,
                v.iterations,
                v.residual,
                v.stability,
            )
        }
        reference::State::Rohf(v) => {
            let p = v.density_alpha.axpy(1., &v.density_beta)?;
            let hash = properties::density_hash(
                &r.overlap,
                &p,
                Some((&v.density_alpha, &v.density_beta)),
                "rohf",
            )?;
            (
                p,
                "rohf",
                hash,
                v.energy_total,
                v.iterations,
                v.residual,
                v.stability,
            )
        }
    };
    let stability = stability
        .as_ref()
        .map_or("unchecked", |s| {
            if !s.converged {
                "unconverged"
            } else if s.is_unstable(input.resolved.scf.stability.threshold) {
                "unstable"
            } else {
                "stable"
            }
        })
        .into();
    Ok((
        density,
        RespConformerScf {
            energy_hartree: energy,
            iterations,
            residual,
            stability,
        },
        record(source, kind.into(), hash),
    ))
}
