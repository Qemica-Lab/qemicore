use super::{
    BASIS_TOLERANCE, Candidate, Coupling, Ctx, Group, Reason, Result, Settings, dot, invalid,
};

pub(super) fn groups(waves: &[f64], tolerance: f64) -> Vec<Group> {
    let mut groups = Vec::new();
    let mut start = 0;
    for i in 1..waves.len() {
        if waves[i] - waves[i - 1] > tolerance {
            groups.push(Group { start, end: i });
            start = i;
        }
    }
    groups.push(Group {
        start,
        end: waves.len(),
    });
    groups
}

pub(super) fn candidate(
    axis: [usize; 2],
    inertia_au: f64,
    tangent: &[f64],
    basis: &[Vec<f64>],
    groups: &[Group],
    waves: &[f64],
    settings: Settings,
) -> Result<Candidate> {
    let mode_overlaps: Vec<_> = basis.iter().map(|q| dot(q, tangent).powi(2)).collect();
    let captured_fraction: f64 = mode_overlaps.iter().sum();
    if (captured_fraction - 1.).abs() > BASIS_TOLERANCE * basis.len() as f64 {
        return Err(invalid(
            "the full mode basis does not capture the internal tangent",
        ));
    }
    let group_overlaps: Vec<f64> = groups
        .iter()
        .map(|g| mode_overlaps[g.start..g.end].iter().sum())
        .collect();
    let mut winning_group = 0;
    for i in 1..groups.len() {
        if group_overlaps[i] > group_overlaps[winning_group] {
            winning_group = i;
        }
    }
    let support = group_overlaps[winning_group];
    let runner = group_overlaps
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != winning_group)
        .map(|(_, v)| *v)
        .fold(0., f64::max);
    let margin = support - runner;
    let group = groups[winning_group];
    let mut reasons = Vec::new();
    if waves[group.start] <= 0. {
        reasons.push(Reason::Nonpositive);
    }
    if group.end - group.start != 1 {
        reasons.push(Reason::Degenerate);
    }
    if support < settings.minimum_support {
        reasons.push(Reason::WeakSupport);
    }
    if margin < settings.minimum_margin {
        reasons.push(Reason::AmbiguousMargin);
    }
    let mode = reasons.is_empty().then_some(group.start);
    Ok(Candidate {
        axis,
        inertia_au,
        mode_overlaps,
        group_overlaps,
        captured_fraction,
        winning_group,
        margin,
        reasons,
        mode,
    })
}

pub(super) fn global(
    ctx: &Ctx,
    candidates: &mut [Candidate],
    tangents: &[Vec<f64>],
    settings: Settings,
) -> Result<Vec<Coupling>> {
    let proposals: Vec<_> = candidates.iter().map(|c| c.mode).collect();
    let mut collisions = vec![false; candidates.len()];
    let mut coupled = vec![false; candidates.len()];
    let mut couplings = Vec::with_capacity(candidates.len() * (candidates.len() - 1) / 2);
    for i in 0..candidates.len() {
        ctx.check_cancelled()?;
        for j in i + 1..candidates.len() {
            if proposals[i].is_some() && proposals[i] == proposals[j] {
                collisions[i] = true;
                collisions[j] = true;
            }
            let squared_overlap = dot(&tangents[i], &tangents[j]).powi(2);
            if squared_overlap > settings.maximum_coupling {
                coupled[i] = true;
                coupled[j] = true;
            }
            couplings.push(Coupling {
                candidates: [i, j],
                squared_overlap,
            });
        }
    }
    for (i, candidate) in candidates.iter_mut().enumerate() {
        if collisions[i] {
            candidate.reasons.push(Reason::ModeCollision);
        }
        if coupled[i] {
            candidate.reasons.push(Reason::CoupledCandidates);
        }
        if !candidate.reasons.is_empty() {
            candidate.mode = None;
        }
    }
    Ok(couplings)
}
