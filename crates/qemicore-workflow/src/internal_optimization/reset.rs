//! Periodic job selection and reconstructible chart checkpoints. Fixed links
//! never become newly perceived bonds; only the independent chart and optional
//! near-linear frame definitions are rebuilt at each evaluated checkpoint.
use super::{RESET_POLICY, canonical, frames, invalid, linear_mode, reset_interval};
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        job::JobSpec,
        result::{
            ChartResetInfo, ChartResetRecord, FragmentCompletionInfo, InternalOptimizationInfo,
            OptimizationBlock,
        },
    },
};
use qemicore_mol::{Molecule, Point};
use qemicore_opt::{
    Constraints,
    internal::{Coordinates, optimizer},
};
use qemicore_tensor::workspace::Reservation;
use std::cell::RefCell;

/// Two copies of up to 9999 32-atom checkpoints during report assembly, plus
/// bounded primitive metadata. Returned CalcResult storage is admission-only,
/// like other workflow results; native driver outputs retain their own guards.
pub(super) const TRACE_BYTES: u64 = 20 * 1024 * 1024;

type Output<'a> = (optimizer::Optimized<'a>, ChartResetInfo, Reservation<'a>);

#[allow(clippy::too_many_arguments)]
pub(super) fn run<'a, F>(
    ctx: &'a Ctx,
    spec: &JobSpec,
    start: &Molecule,
    coordinates: &Coordinates,
    completion: Option<&FragmentCompletionInfo>,
    settings: qemicore_opt::Settings,
    constraints: &Constraints,
    interval: u32,
    evaluate: F,
) -> Result<Output<'a>>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    ctx.check_cancelled()?;
    ctx.memory()
        .check(TRACE_BYTES + optimizer::reset::WORKSPACE_BYTES)?;
    let storage = Reservation::new(ctx, TRACE_BYTES)?;
    let edges = edges(spec, completion)?;
    let initial_rank = coordinates.linearize(ctx, start)?.rank();
    let snapshots = RefCell::new(Vec::with_capacity(settings.max_cycles / interval as usize));
    let output = optimizer::reset::run(
        ctx,
        start,
        coordinates,
        settings,
        constraints,
        interval as usize,
        |ctx, mol, _| {
            let selected = select(ctx, spec, mol, &edges)?;
            snapshots.borrow_mut().push(
                mol.atoms
                    .iter()
                    .map(|a| [a.position.x, a.position.y, a.position.z])
                    .collect::<Vec<_>>(),
            );
            Ok(selected)
        },
        evaluate,
    )?;
    let snapshots = snapshots.into_inner();
    if snapshots.len() != output.resets.len() {
        return Err(invalid(
            "reset checkpoint count disagrees with the native driver",
        ));
    }
    let info = ChartResetInfo {
        algorithm: RESET_POLICY.into(),
        interval,
        initial_rank,
        initial_primitives: coordinates.primitives().len(),
        records: output
            .resets
            .iter()
            .zip(snapshots)
            .map(|(r, geometry)| ChartResetRecord {
                after_cycle: r.after_cycle,
                from_rank: r.from_rank,
                to_rank: r.to_rank,
                from_primitives: r.from_primitives,
                to_primitives: r.to_primitives,
                geometry,
            })
            .collect(),
        final_coordinates: frames::primitives(&output.coordinates)?,
    };
    Ok((output.optimized, info, storage))
}

fn edges(spec: &JobSpec, completion: Option<&FragmentCompletionInfo>) -> Result<Vec<[usize; 2]>> {
    let mut bonds = canonical(spec)?.ok_or_else(|| invalid("missing internal reset graph"))?;
    if let Some(c) = completion {
        bonds.extend_from_slice(&c.links);
    }
    bonds.sort_unstable();
    bonds.dedup();
    Ok(bonds
        .iter()
        .map(|b| [(b[0] - 1) as usize, (b[1] - 1) as usize])
        .collect())
}

fn select(ctx: &Ctx, spec: &JobSpec, mol: &Molecule, edges: &[[usize; 2]]) -> Result<Coordinates> {
    if linear_mode(spec)? {
        Coordinates::from_bonds_with_linear_bends(ctx, mol, edges)
    } else {
        Coordinates::from_bonds(ctx, mol, edges)
    }
}

/// Reconstruct every selected chart from its checkpoint. This is structural
/// freshness, not proof that the stored path or energy was actually computed;
/// full native cache audit independently reruns and compares the result.
pub(super) fn restore(
    ctx: &Ctx,
    spec: &JobSpec,
    start: &Molecule,
    initial: &Coordinates,
    constraints: &Constraints,
    info: &InternalOptimizationInfo,
    opt: &OptimizationBlock,
) -> Option<(Coordinates, Molecule)> {
    let interval = reset_interval(spec)?;
    let reset = info.chart_resets.as_ref()?;
    if reset.algorithm != RESET_POLICY
        || reset.interval != interval
        || interval == 0
        || reset.initial_primitives != initial.primitives().len()
        || reset.records.len() != opt.cycles.saturating_sub(1) / (interval as usize)
        || reset.records.len() > optimizer::MAX_CYCLES
        || reset.final_coordinates.len() > qemicore_opt::internal::MAX_PRIMITIVES
    {
        return None;
    }
    let _storage = Reservation::new(ctx, TRACE_BYTES).ok()?;
    let graph = edges(spec, info.fragment_completion.as_ref()).ok()?;
    let mut coordinates = initial.clone();
    let mut origin = start.clone();
    let mut rank = initial.linearize(ctx, start).ok()?.rank();
    if rank != reset.initial_rank {
        return None;
    }
    for (index, record) in reset.records.iter().enumerate() {
        ctx.check_cancelled().ok()?;
        if record.after_cycle != (index + 1) * (interval as usize)
            || record.from_rank != rank
            || record.from_primitives != coordinates.primitives().len()
            || record.geometry.len() != start.len()
        {
            return None;
        }
        let mut mol = start.clone();
        for (atom, p) in mol.atoms.iter_mut().zip(&record.geometry) {
            if p.iter().any(|v| !v.is_finite()) {
                return None;
            }
            atom.position = Point::bohr(p[0], p[1], p[2]);
        }
        optimizer::constrained_modes(ctx, &origin, &coordinates, constraints, &mol).ok()?;
        let selected = select(ctx, spec, &mol, &graph).ok()?;
        let frame = selected.linearize(ctx, &mol).ok()?;
        if frame.missing_degrees() != 0
            || frame.rank() != record.to_rank
            || frame.rank() == 0
            || selected.primitives().len() != record.to_primitives
        {
            return None;
        }
        rank = frame.rank();
        drop(frame);
        coordinates = selected;
        origin = mol;
    }
    if frames::primitives(&coordinates).ok()? != reset.final_coordinates
        || coordinates.primitives().len() != info.primitives
        || rank != info.rank
    {
        return None;
    }
    Some((coordinates, origin))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::schema::result::InternalPrimitiveInfo;

    #[test]
    fn fixed_links_reselect_frames_at_the_checkpoint_geometry() {
        let spec = JobSpec::from_json(
            r#"{"mol":{"geom":"O 0 0 -1.2\nC 0 0 0\nO 0 0 1.2"},"task":{"prop":"optimize"},"engine":{"opt":{"coordinates":"internal","bonds":[],"fragment_completion":"distance","linear_bends":"framed","reset_interval":1}}}"#,
        )
        .unwrap();
        let ctx = Ctx::new();
        let start = crate::settings::molecule_of(&spec).unwrap();
        let initial = super::super::prepare(&ctx, &spec, &start).unwrap();
        let graph = edges(&spec, initial.fragment_completion.as_ref()).unwrap();
        assert_eq!(graph, [[0, 1], [1, 2]]);
        let mut rotated = start.clone();
        let angle = 50_f64.to_radians();
        for atom in &mut rotated.atoms {
            let z = atom.position.z;
            atom.position = Point::bohr(z * angle.sin(), 0., z * angle.cos());
        }
        let selected = select(&ctx, &spec, &rotated, &graph).unwrap();
        let before = frames::primitives(&initial.coordinates).unwrap();
        let after = frames::primitives(&selected).unwrap();
        assert_ne!(before, after);
        assert!(
            before
                .iter()
                .any(|p| matches!(p, InternalPrimitiveInfo::AxialBend { axis: 0, .. }))
        );
        assert!(
            after
                .iter()
                .any(|p| matches!(p, InternalPrimitiveInfo::AxialBend { axis: 1, .. }))
        );
        assert_eq!(
            after,
            frames::primitives(&select(&ctx, &spec, &rotated, &graph).unwrap()).unwrap()
        );
        assert_eq!(
            initial
                .coordinates
                .linearize(&ctx, &rotated)
                .unwrap()
                .missing_degrees(),
            0
        );
        assert_eq!(
            selected
                .linearize(&ctx, &rotated)
                .unwrap()
                .missing_degrees(),
            0
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn trace_allowance_covers_two_maximum_checkpoint_copies() {
        let records = optimizer::MAX_CYCLES
            * (std::mem::size_of::<ChartResetRecord>()
                + qemicore_opt::internal::MAX_ATOMS * std::mem::size_of::<[f64; 3]>());
        let metadata =
            qemicore_opt::internal::MAX_PRIMITIVES * std::mem::size_of::<InternalPrimitiveInfo>();
        assert!(u64::try_from(2 * (records + metadata)).unwrap() < TRACE_BYTES);
    }
}
