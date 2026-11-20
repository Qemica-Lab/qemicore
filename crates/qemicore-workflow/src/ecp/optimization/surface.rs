//! Fixed family per search; no HF fallback for the native KS gradient route.
use super::{CalcResult, Ctx, Input, JobSpec, Molecule, Result};
use crate::ecp::{basis_hash, config, ks, sites, solve};
use crate::model::extended::{self, Family};

pub(super) enum Surface {
    Hf(extended::Surface),
    Ks { native_bytes: u64 },
}

impl Surface {
    pub(super) fn new(ctx: &Ctx, spec: &JobSpec, input: &Input) -> Result<Self> {
        if ks::requested(spec) {
            return Ok(Self::Ks {
                native_bytes: ks::memory_bytes(ctx, spec, &input.pair)?,
            });
        }
        let family = match spec.method.method.as_str() {
            "ECP-RHF" => Family::Rhf,
            "ECP-UHF" => Family::Uhf,
            _ => Family::Rohf(config::rohf(spec)),
        };
        Ok(Self::Hf(extended::Surface::new(
            ctx,
            input.pair.molecule(),
            input.pair.basis(),
            &sites(&input.pair),
            extended::Controls {
                envelope: crate::ecp::ENVELOPE,
                ..Default::default()
            },
            family,
        )?))
    }

    pub(super) fn evaluate(
        &self,
        ctx: &Ctx,
        spec: &JobSpec,
        input: &Input,
        mol: &Molecule,
        result: &mut CalcResult,
    ) -> Result<()> {
        match self {
            Self::Ks { native_bytes } => {
                ks::gradient_at(ctx, spec, input, mol, *native_bytes, result)
            }
            Self::Hf(surface) => {
                let state = surface.evaluate(ctx, mol)?;
                let mut plan = input.identity.clone();
                plan.basis_hash = basis_hash(input.pair.basis(), mol)?;
                solve::record_state(&plan, result, &state.result)?;
                result.diag.converged = true;
                ctx.check_cancelled()
            }
        }
    }
}
