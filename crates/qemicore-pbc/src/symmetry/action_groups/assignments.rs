use super::{Action, Input, Limits, RotationDomain, Settings, Work, candidates, charge, refused};
use crate::symmetry::{Operation, lifted::SiteImage, site_candidates};
use qemicore_common::{Result, ctx::Ctx};

pub(super) fn anchor(ctx: &Ctx, input: Input<'_>) -> Result<usize> {
    // Crystal validation restricts atomic numbers to the native element table.
    let mut counts = [0_usize; 119];
    for i in 0..input.len() {
        ctx.check_cancelled()?;
        let z = usize::try_from(input.species(i)).map_err(|_| refused("species index overflow"))?;
        let count = counts
            .get_mut(z)
            .ok_or_else(|| refused("unsupported species index"))?;
        *count = count
            .checked_add(1)
            .ok_or_else(|| refused("species count overflow"))?;
    }
    let mut chosen = 0;
    for i in 0..input.len() {
        ctx.check_cancelled()?;
        let z = usize::try_from(input.species(i)).map_err(|_| refused("species index overflow"))?;
        let chosen_z = usize::try_from(input.species(chosen))
            .map_err(|_| refused("species index overflow"))?;
        if counts[z] < counts[chosen_z] {
            chosen = i;
        }
    }
    Ok(chosen)
}

pub(super) fn collect(
    ctx: &Ctx,
    input: Input<'_>,
    anchor: usize,
    settings: Settings,
    limits: Limits,
    work: &mut Work,
    domain: RotationDomain,
) -> Result<Vec<Action>> {
    let rotations = rotation_pool(ctx, input, settings, limits.rotations, work, domain)?;
    let identity = [Operation::IDENTITY.rotation];
    let selected = rotations
        .as_ref()
        .map_or(identity.as_slice(), candidates::Candidates::rotations);
    let n = input.len();
    let count = u64::try_from(n).map_err(|_| refused("site count overflow"))?;
    let pairs = count
        .checked_mul(count)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| refused("site-pair count overflow"))?;
    let mut actions = Vec::with_capacity(limits.actions);
    for &rotation in selected {
        ctx.check_cancelled()?;
        if rotation.iter().enumerate().any(|(i, row)| {
            row.iter()
                .enumerate()
                .any(|(j, &v)| v != 0 && input.periodic()[i] != input.periodic()[j])
        }) {
            continue;
        }
        for target in 0..n {
            ctx.check_cancelled()?;
            if input.species(target) != input.species(anchor) {
                continue;
            }
            charge(
                &mut work.site_pairs,
                pairs,
                limits.site_pairs,
                "aggregate site-pair ceiling exceeded",
            )?;
            let remaining = limits.image_trials - work.image_trials;
            if remaining == 0 {
                return Err(refused("aggregate image ceiling exhausted"));
            }
            let pool = site_candidates::run_input(
                ctx,
                input,
                site_candidates::Settings {
                    rotation,
                    anchor: [anchor, target],
                    max_principal_strain: settings.max_principal_strain,
                    max_site_displacement: settings.max_site_displacement,
                },
                site_candidates::Limits {
                    site_pairs: pairs,
                    image_trials: remaining,
                },
            )?;
            charge(
                &mut work.image_trials,
                pool.image_trials(),
                limits.image_trials,
                "aggregate image ceiling exceeded",
            )?;
            let rows: Vec<_> = (0..n)
                .map(|i| pool.site_images(i).expect("validated site index"))
                .collect();
            enumerate(ctx, rotation, &rows, limits, work, &mut actions)?;
        }
    }
    actions.sort_unstable_by(Action::compare);
    // Distinct rotations, target anchors and distinct per-row edges imply
    // distinct assignments. Do not merge branches by rotation/permutation.
    if actions.windows(2).any(|a| a[0].compare(&a[1]).is_eq()) {
        return Err(refused("duplicate complete assignment"));
    }
    ctx.check_cancelled()?;
    Ok(actions)
}

fn rotation_pool<'ctx>(
    ctx: &'ctx Ctx,
    input: Input<'_>,
    settings: Settings,
    limits: candidates::Limits,
    work: &mut Work,
    domain: RotationDomain,
) -> Result<Option<candidates::Candidates<'ctx>>> {
    let pool = match domain {
        RotationDomain::Complete => {
            Some(input.rotations(ctx, settings.max_principal_strain, limits)?)
        }
        RotationDomain::Translations => None,
    };
    work.vector_trials = pool
        .as_ref()
        .map_or(0, candidates::Candidates::vector_trials);
    work.rotation_trials = pool
        .as_ref()
        .map_or(0, candidates::Candidates::rotation_trials);
    Ok(pool)
}

pub(super) fn enumerate(
    ctx: &Ctx,
    rotation: [[i32; 3]; 3],
    rows: &[&[SiteImage]],
    limits: Limits,
    work: &mut Work,
    actions: &mut Vec<Action>,
) -> Result<()> {
    let n = rows.len();
    if n == 0 {
        return Err(refused("empty assignment domain"));
    }
    let mut cursors = vec![0; n];
    let mut used = vec![false; n];
    let mut chosen = vec![
        SiteImage {
            target: 0,
            shift: [0; 3]
        };
        n
    ];
    let mut depth = 0;
    loop {
        ctx.check_cancelled()?;
        if let Some(&edge) = rows[depth].get(cursors[depth]) {
            charge(
                &mut work.bijection_trials,
                1,
                limits.bijection_trials,
                "aggregate bijection-edge ceiling exceeded",
            )?;
            cursors[depth] += 1;
            if edge.target >= n {
                return Err(refused("assignment target outside site domain"));
            }
            if used[edge.target] {
                continue;
            }
            chosen[depth] = edge;
            if depth + 1 == n {
                if actions.len() == limits.actions {
                    return Err(refused("retained action ceiling exceeded"));
                }
                actions.push(Action {
                    rotation,
                    images: chosen.clone(),
                });
            } else {
                used[edge.target] = true;
                depth += 1;
                cursors[depth] = 0;
            }
        } else if depth == 0 {
            break;
        } else {
            cursors[depth] = 0;
            depth -= 1;
            used[chosen[depth].target] = false;
        }
    }
    Ok(())
}
