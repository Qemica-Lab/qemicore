//! Explicit mapped-conformer controls and owned workflow result conversion.
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        job::{RespEnsembleSpec, RespSite, RespVariablesSpec, TaskSpec},
        result::{RespMappedStage, RespResult},
    },
};
use qemicore_mol::Molecule;
use qemicore_props::esp::resp::{self, ensemble::mapped as native};
use qemicore_tensor::workspace::Reservation;

mod cache;
pub(super) use cache::is_current;
#[cfg(test)]
mod tests;

/// Bounded request/geometry copies and simultaneous native/serialized results.
/// Retained SCF densities and the native fitting workspace are additional.
pub(crate) const OWNED_BYTES: u64 = 8 << 20;
pub(crate) const CACHE_PAYLOAD_BYTES: u64 = 4 << 20;
// Same conservative serialized/parsed overlap policy as retained cache reads.
pub(crate) const CACHE_STORAGE_BYTES: u64 = 65 * CACHE_PAYLOAD_BYTES + (1 << 20);

pub(crate) fn requested(task: &TaskSpec) -> bool {
    task.resp_ensemble
        .as_ref()
        .is_some_and(|s| s.variables.is_some())
}

/// Bound nested controls before resolver/cache/provider request cloning.
pub(crate) fn validate_request(task: &TaskSpec) -> Result<()> {
    let Some(input) = task
        .resp_ensemble
        .as_ref()
        .filter(|s| s.variables.is_some())
    else {
        return Ok(());
    };
    if task.resp.is_some()
        || task.resp_topology.is_some()
        || task.resp_import.is_some()
        || !task
            .charges
            .as_deref()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("resp-two-stage"))
    {
        return Err(super::ensemble::invalid(
            "variables requires resp-two-stage and excludes resp, resp_topology and resp_import",
        ));
    }
    validate_input(input)
}

pub(super) fn validate_input(input: &RespEnsembleSpec) -> Result<()> {
    let Some(s) = &input.variables else {
        return Ok(());
    };
    let count = input.conformers.len() + 1;
    if count > 64
        || input.weights.len() != count
        || input.weights.iter().any(|v| !v.is_finite() || *v <= 0.)
        || input.conformers.iter().any(|c| {
            c.format.as_ref().is_some_and(|v| v.len() > 32)
                || c.geom.lines().take(4097).count() > 4096
                || c.geom.lines().any(|l| l.len() > 4096)
        })
        || input
            .conformers
            .iter()
            .try_fold(0_usize, |n, c| n.checked_add(c.geom.len()))
            .is_none_or(|n| n > super::ensemble::MAX_INPUT_BYTES)
    {
        return Err(super::ensemble::invalid(
            "mapped ensemble exceeds bounded geometry/weight domain",
        ));
    }
    let sites = count * 256;
    let valid = |s: &RespSite| s.conformer < count && s.atom < 256;
    if s.stage_two_free.len() > sites
        || !s.stage_two_free.iter().all(valid)
        || [&s.stage_one_equivalences, &s.stage_two_equivalences]
            .into_iter()
            .any(|groups| {
                groups.len() > sites / 2
                    || groups
                        .iter()
                        .try_fold(0_usize, |n, g| n.checked_add(g.len()))
                        .is_none_or(|n| n > sites)
                    || groups.iter().any(|g| g.len() < 2 || !g.iter().all(valid))
            })
    {
        return Err(super::ensemble::invalid(
            "mapped variable lists exceed the bounded site domain",
        ));
    }
    Ok(())
}

fn settings(s: &RespVariablesSpec) -> native::Settings {
    let site = |s: &RespSite| native::Site {
        conformer: s.conformer,
        atom: s.atom,
    };
    native::Settings {
        stage_one_equivalences: s
            .stage_one_equivalences
            .iter()
            .map(|g| g.iter().map(site).collect())
            .collect(),
        stage_two_free: s.stage_two_free.iter().map(site).collect(),
        stage_two_equivalences: s
            .stage_two_equivalences
            .iter()
            .map(|g| g.iter().map(site).collect())
            .collect(),
    }
}

pub(super) fn spec(s: native::Settings) -> RespVariablesSpec {
    let site = |s: native::Site| RespSite {
        conformer: s.conformer,
        atom: s.atom,
    };
    RespVariablesSpec {
        stage_one_equivalences: s
            .stage_one_equivalences
            .into_iter()
            .map(|g| g.into_iter().map(site).collect())
            .collect(),
        stage_two_free: s.stage_two_free.into_iter().map(site).collect(),
        stage_two_equivalences: s
            .stage_two_equivalences
            .into_iter()
            .map(|g| g.into_iter().map(site).collect())
            .collect(),
    }
}

pub(super) fn plan(ctx: &Ctx, input: &RespEnsembleSpec, mol: &Molecule) -> Result<native::Plan> {
    ctx.check_cancelled()?;
    validate_input(input)?;
    let _owned = Reservation::new(ctx, OWNED_BYTES)?;
    let additional = input
        .conformers
        .iter()
        .map(|c| super::ensemble::geometry(c, mol).map(|p| p.0))
        .collect::<Result<Vec<_>>>()?;
    let molecules: Vec<_> = std::iter::once(mol).chain(&additional).collect();
    native::plan(
        ctx,
        &molecules,
        &settings(
            input
                .variables
                .as_ref()
                .ok_or_else(|| super::ensemble::invalid("missing variable map"))?,
        ),
    )
}

pub(crate) fn workspace(ctx: &Ctx, task: &TaskSpec, mol: &Molecule) -> Result<Option<u64>> {
    validate_request(task)?;
    if !requested(task) {
        return Ok(None);
    }
    plan(ctx, task.resp_ensemble.as_ref().expect("mapped"), mol)
        .map(|p| Some(OWNED_BYTES + p.density_workspace_bytes))
}

pub(crate) fn admit_cache(ctx: &Ctx, job: &qemicore_common::schema::job::JobSpec) -> Result<()> {
    validate_request(&job.task)?;
    if requested(&job.task) {
        ctx.check_cancelled()?;
        let mol = crate::settings::molecule_of(job)?;
        if let Some(bytes) = workspace(ctx, &job.task, &mol)? {
            ctx.memory().check(bytes)?;
        }
    }
    Ok(())
}

pub(super) fn stage(s: native::Stage, strength: f64) -> RespMappedStage {
    RespMappedStage {
        charges: s.charges,
        iterations: s.iterations,
        strength,
        width: resp::WIDTH,
        conditioning: s.conditioning,
        variables: s.variables,
        constraint_rank: s.constraint_rank,
        stationarity: s.stationarity,
        charge_residuals: s.charge_residuals,
        rms: s.rms,
        relative_rms: s.relative_rms,
    }
}
