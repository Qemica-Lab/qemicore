//! Explicit fixed-chart internal coordinates for ordinary molecular jobs.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{
            FragmentCompletionInfo, InternalConstraintInfo, InternalOptimizationInfo,
            LinearBendOptimizationInfo,
        },
    },
};
use qemicore_mol::Molecule;
use qemicore_opt::internal::{Coordinates, MAX_PRIMITIVES, optimizer};

mod cache;
mod frames;
mod reset;
pub(crate) use cache::is_current;

// v2 realizes nonzero sub-fit-tolerance moves before testing the fit residual.
// Do not reuse cached trajectories produced by the step-discarding v1 policy.
pub(crate) const ALGORITHM: &str = "native-fixed-chart-rfo-bfgs-v2";
pub(crate) const FRAMED_ALGORITHM: &str = "native-framed-linear-rfo-bfgs-v2";
pub(crate) const CONSTRAINED_ALGORITHM: &str = "native-constrained-fixed-chart-rfo-bfgs-v2";
pub(crate) const CONSTRAINT_POLICY: &str = "native-analytic-held-tangent-v1";
pub(crate) const RESET_ALGORITHM: &str = "native-periodic-rechart-energy-rfo-bfgs-v2";
pub(crate) const RESET_POLICY: &str = "native-fixed-links-reselect-frames-v1";

fn constraint_policy(spec: &JobSpec) -> &'static str {
    if reset_interval(spec).is_some() {
        "native-analytic-held-energy-lagrangian-v1"
    } else {
        CONSTRAINT_POLICY
    }
}

fn reset_interval(spec: &JobSpec) -> Option<u32> {
    spec.engine.opt.as_ref().and_then(|o| o.reset_interval)
}

fn algorithm(spec: &JobSpec) -> Result<&'static str> {
    if reset_interval(spec).is_some() {
        return Ok(RESET_ALGORITHM);
    }
    Ok(
        if spec
            .engine
            .opt
            .as_ref()
            .and_then(|o| o.constraints.as_ref())
            .is_some_and(|c| !c.is_empty())
        {
            CONSTRAINED_ALGORITHM
        } else if linear_mode(spec)? {
            FRAMED_ALGORITHM
        } else {
            ALGORITHM
        },
    )
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "engine.opt".into(),
        message: message.into(),
    }
}

pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.engine
        .opt
        .as_ref()
        .and_then(|o| o.coordinates.as_deref())
        .is_some_and(|s| s.eq_ignore_ascii_case("internal"))
}

/// Normalize only the opt-in fields; omission and explicit Cartesian retain
/// the old identity. Geometry-dependent rank checks use the caller's context.
pub(crate) fn canonical(spec: &JobSpec) -> Result<Option<Vec<[u32; 2]>>> {
    let Some(opt) = &spec.engine.opt else {
        return Ok(None);
    };
    let route = opt.coordinates.as_deref().unwrap_or("cartesian");
    let complete = fragment_mode(spec)?;
    let framed = linear_mode(spec)?;
    if reset_interval(spec).is_some_and(|n| n == 0 || n as usize > optimizer::MAX_CYCLES) {
        return Err(invalid("reset_interval must be within 1..=10000"));
    }
    if !route.eq_ignore_ascii_case("cartesian") && !route.eq_ignore_ascii_case("internal") {
        return Err(invalid("coordinates must be cartesian or internal"));
    }
    if !requested(spec) {
        if opt.bonds.is_some() || complete || framed || opt.reset_interval.is_some() {
            return Err(invalid(
                "bonds, fragment completion, framed linear bends and resets require coordinates = internal",
            ));
        }
        return Ok(None);
    }
    if spec.task.prop != "optimize" || opt.follow.is_some() || opt.recompute_hessian.is_some() {
        return Err(invalid(
            "internal coordinates support standalone minimization only",
        ));
    }
    if spec.task.target.is_some()
        || spec.task.budget.is_some()
        || qemicore_basis::auto::ladder::parse(&spec.method.basis)?.is_some()
        || crate::periodic::requested(spec)
        || crate::x2c::requested(spec)
    {
        return Err(invalid(
            "internal optimization requires a fixed molecular level, without accuracy targets, time budgets or basis ladders",
        ));
    }
    if opt
        .max_cycles
        .is_some_and(|n| n as usize > optimizer::MAX_CYCLES)
    {
        return Err(invalid(
            "internal optimization supports at most 10000 cycles",
        ));
    }
    let bonds = opt
        .bonds
        .as_ref()
        .ok_or_else(|| invalid("internal coordinates require an explicit 1-based bond graph"))?;
    if (bonds.is_empty() && !complete) || bonds.len() > MAX_PRIMITIVES {
        return Err(invalid(
            "expected 1..=512 explicit bonds; an empty graph requires distance fragment completion",
        ));
    }
    let mut bonds = bonds.clone();
    for edge in &mut bonds {
        if edge[0] == 0 || edge[1] == 0 || edge[0] == edge[1] {
            return Err(invalid(
                "bond endpoints must be distinct 1-based atom indices",
            ));
        }
        edge.sort_unstable();
    }
    bonds.sort_unstable();
    bonds.dedup();
    Ok(Some(bonds))
}

pub(crate) fn validate(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    held: &[qemicore_opt::Constraint],
) -> Result<()> {
    let prepared = prepare(ctx, spec, mol)?;
    if !held.is_empty() {
        let constraints = qemicore_opt::Constraints::new(held.to_vec(), mol)?;
        optimizer::feasible_start(ctx, mol, &prepared.coordinates, &constraints)?;
    }
    Ok(())
}

pub(super) struct Prepared {
    coordinates: Coordinates,
    fragment_completion: Option<FragmentCompletionInfo>,
    linear_bends: Option<LinearBendOptimizationInfo>,
}

pub(super) fn prepare(ctx: &Ctx, spec: &JobSpec, mol: &Molecule) -> Result<Prepared> {
    ctx.check_cancelled()?;
    let bonds = canonical(spec)?.ok_or_else(|| invalid("internal coordinate request missing"))?;
    let edges: Vec<_> = bonds
        .iter()
        .map(|b| [(b[0] - 1) as usize, (b[1] - 1) as usize])
        .collect();
    let framed = linear_mode(spec)?;
    let (coordinates, fragment_completion) = if fragment_mode(spec)? {
        use qemicore_opt::internal::fragments;
        let completed = if framed {
            fragments::complete_with_linear_bends(ctx, mol, &edges)?
        } else {
            fragments::complete(ctx, mol, &edges)?
        };
        let one_based = |a: usize| {
            u32::try_from(a + 1)
                .map_err(|_| invalid("fragment atom index exceeds the schema range"))
        };
        let info = FragmentCompletionInfo {
            algorithm: completed.algorithm.into(),
            fragments: completed
                .fragments
                .iter()
                .map(|f| f.iter().map(|&a| one_based(a)).collect::<Result<Vec<_>>>())
                .collect::<Result<Vec<_>>>()?,
            links: completed
                .links
                .iter()
                .map(|p| Ok([one_based(p[0])?, one_based(p[1])?]))
                .collect::<Result<Vec<_>>>()?,
        };
        (completed.coordinates, Some(info))
    } else {
        (
            if framed {
                Coordinates::from_bonds_with_linear_bends(ctx, mol, &edges)?
            } else {
                Coordinates::from_bonds(ctx, mol, &edges)?
            },
            None,
        )
    };
    let frame = coordinates.linearize(ctx, mol)?;
    if frame.rank() == 0 || frame.missing_degrees() != 0 {
        return Err(invalid(
            "bond graph does not span all non-rigid motion; disconnected graphs may require distance fragment completion and near-linear angles may require framed linear bends",
        ));
    }
    let linear_bends = framed
        .then(|| frames::info(&coordinates, &frame))
        .transpose()?;
    drop(frame);
    Ok(Prepared {
        coordinates,
        fragment_completion,
        linear_bends,
    })
}

fn linear_mode(spec: &JobSpec) -> Result<bool> {
    let mode = spec
        .engine
        .opt
        .as_ref()
        .and_then(|o| o.linear_bends.as_deref())
        .unwrap_or("none");
    if mode.eq_ignore_ascii_case("none") {
        Ok(false)
    } else if mode.eq_ignore_ascii_case("framed") {
        Ok(true)
    } else {
        Err(invalid("linear_bends must be none or framed"))
    }
}

fn fragment_mode(spec: &JobSpec) -> Result<bool> {
    let mode = spec
        .engine
        .opt
        .as_ref()
        .and_then(|o| o.fragment_completion.as_deref())
        .unwrap_or("none");
    if mode.eq_ignore_ascii_case("none") {
        Ok(false)
    } else if mode.eq_ignore_ascii_case("distance") {
        Ok(true)
    } else {
        Err(invalid("fragment_completion must be none or distance"))
    }
}

pub(crate) fn materialize(
    original: &JobSpec,
    spec: &mut JobSpec,
    bonds: Option<Vec<[u32; 2]>>,
) -> Result<()> {
    if let Some(bonds) = bonds {
        let opt = spec
            .engine
            .opt
            .as_mut()
            .ok_or_else(|| invalid("resolved optimizer missing"))?;
        opt.coordinates = Some("internal".into());
        opt.bonds = Some(bonds);
        opt.fragment_completion = fragment_mode(original)?.then(|| "distance".into());
        opt.linear_bends = linear_mode(original)?.then(|| "framed".into());
        opt.reset_interval = reset_interval(original);
    }
    Ok(())
}

/// Optimizer overhead in addition to the existing electronic/property plan.
/// Fixed charts use 8 MiB; reset jobs add the 26 MiB native peak and 20 MiB
/// checkpoint/report allowance. Callback electronic reservations are additional.
pub(crate) fn workspace_bytes(
    spec: &JobSpec,
    functions: usize,
    atoms: usize,
    grid: qemicore_dft::grid::GridSettings,
    gradients: Option<bool>,
) -> Result<u64> {
    if !requested(spec) {
        return Ok(0);
    }
    // SOSCF and stability can nest response/provider reservations in a gradient.
    let reference = crate::open_response::workspace_bytes(functions)?;
    let xc = gradients
        .map(|g| crate::ks_response::memory(functions, atoms, grid, g))
        .transpose()?
        .map_or(0, |m| m.persistent);
    let overhead = if reset_interval(spec).is_some() {
        optimizer::reset::WORKSPACE_BYTES + reset::TRACE_BYTES
    } else {
        optimizer::WORKSPACE_BYTES
    };
    overhead
        .checked_add(reference)
        .and_then(|n| n.checked_add(xc))
        .ok_or_else(|| invalid("internal optimization workspace size overflow"))
}

/// Applied to cold execution and warm-cache lookup alike. Planning validates
/// the graph; the memory check accounts for the caller's live reservations.
pub(crate) fn admit(ctx: &Ctx, spec: &JobSpec) -> Result<()> {
    canonical(spec)?;
    if requested(spec) {
        ctx.check_cancelled()?;
        let plan = crate::plan::plan_with_ctx(ctx, spec)?;
        ctx.memory().check(plan.memory.required_bytes)?;
        ctx.check_cancelled()?;
    }
    Ok(())
}

pub(crate) struct Run<'a> {
    pub optimized: optimizer::Optimized<'a>,
    pub info: InternalOptimizationInfo,
    _trace: Option<qemicore_tensor::workspace::Reservation<'a>>,
}

pub(crate) fn run<'a, F>(
    ctx: &'a Ctx,
    spec: &JobSpec,
    start: &Molecule,
    settings: qemicore_opt::Settings,
    constraints: &qemicore_opt::Constraints,
    evaluate: F,
) -> Result<Option<Run<'a>>>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    if !requested(spec) {
        return Ok(None);
    }
    let Prepared {
        coordinates,
        fragment_completion,
        mut linear_bends,
    } = prepare(ctx, spec, start)?;
    let (optimized, chart_resets, trace) = if let Some(interval) = reset_interval(spec) {
        let (optimized, info, trace) = reset::run(
            ctx,
            spec,
            start,
            &coordinates,
            fragment_completion.as_ref(),
            settings,
            constraints,
            interval,
            evaluate,
        )?;
        (optimized, Some(info), Some(trace))
    } else {
        (
            optimizer::run_constrained(ctx, start, &coordinates, settings, constraints, evaluate)?,
            None,
            None,
        )
    };
    if let (Some(info), Some(dimensions)) = (&mut linear_bends, &optimized.frame_dimensions) {
        info.final_non_rigid = dimensions.final_non_rigid;
        info.final_rotational_gauge = dimensions.final_rotational_gauge;
    }
    let info = InternalOptimizationInfo {
        algorithm: algorithm(spec)?.into(),
        bonds: canonical(spec)?.expect("validated internal request"),
        fragment_completion,
        linear_bends,
        constraints: (!constraints.is_empty()).then(|| InternalConstraintInfo {
            algorithm: constraint_policy(spec).into(),
            rank: optimized.constraint_rank,
            initial_corrections: optimized.initial_constraint_corrections,
        }),
        primitives: chart_resets
            .as_ref()
            .map_or(coordinates.primitives().len(), |r| {
                r.final_coordinates.len()
            }),
        chart_resets,
        rank: optimized.coordinate_rank,
        evaluations: optimized.evaluations,
        accepted_corrections: optimized.accepted_corrections,
    };
    Ok(Some(Run {
        optimized,
        info,
        _trace: trace,
    }))
}
