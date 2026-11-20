use super::{Action, Limits, Work, charge, refused};
use crate::symmetry::{
    Operation,
    lifted::{self, MAX_ORDER, MAX_ROTATION_COEFFICIENT, SiteImage},
};
use qemicore_common::{Result, ctx::Ctx};
use std::collections::BTreeSet;

pub(super) fn enumerate(
    ctx: &Ctx,
    actions: &[Action],
    anchor: usize,
    limits: Limits,
    work: &mut Work,
) -> Result<Vec<Vec<usize>>> {
    let identity = actions
        .iter()
        .position(|a| {
            a.rotation == Operation::IDENTITY.rotation
                && a.images
                    .iter()
                    .enumerate()
                    .all(|(i, image)| image.target == i && image.shift == [0; 3])
        })
        .ok_or_else(|| refused("identity action absent from complete candidate universe"))?;
    let n = actions[identity].images.len();
    let mut search = Search {
        ctx,
        actions,
        anchor,
        limits,
        work,
        product: Action {
            rotation: Operation::IDENTITY.rotation,
            images: vec![
                SiteImage {
                    target: 0,
                    shift: [0; 3]
                };
                n
            ],
        },
    };
    let mut groups = Vec::with_capacity(limits.groups);
    groups.push(vec![identity]);
    let mut known = BTreeSet::from([vec![identity]]);
    let mut next = 0;
    while next < groups.len() {
        for generator in 0..actions.len() {
            ctx.check_cancelled()?;
            charge(
                &mut search.work.extension_trials,
                1,
                limits.extension_trials,
                "aggregate subgroup-extension ceiling exceeded",
            )?;
            if groups[next].binary_search(&generator).is_ok() {
                continue;
            }
            let Some(group) = search.close(&groups[next], generator)? else {
                continue;
            };
            if !known.contains(&group) {
                if groups.len() == limits.groups {
                    return Err(refused("retained group ceiling exceeded"));
                }
                known.insert(group.clone());
                groups.push(group);
            }
        }
        next += 1;
    }
    groups.sort_unstable();
    ctx.check_cancelled()?;
    Ok(groups)
}

struct Search<'a> {
    ctx: &'a Ctx,
    actions: &'a [Action],
    anchor: usize,
    limits: Limits,
    work: &'a mut Work,
    product: Action,
}

impl Search<'_> {
    fn close(&mut self, seed: &[usize], generator: usize) -> Result<Option<Vec<usize>>> {
        let mut members = Vec::with_capacity(MAX_ORDER);
        members.extend_from_slice(seed);
        if !insert(self.actions, &mut members, generator)? {
            return Ok(None);
        }
        let mut i = 0;
        while i < members.len() {
            for j in 0..=i {
                for (g, h) in [(i, j), (j, i)]
                    .into_iter()
                    .take(if i == j { 1 } else { 2 })
                {
                    self.ctx.check_cancelled()?;
                    let weight = u64::try_from(self.product.images.len())
                        .ok()
                        .and_then(|n| n.checked_add(1))
                        .ok_or_else(|| refused("product weight overflow"))?;
                    charge(
                        &mut self.work.product_work,
                        weight,
                        self.limits.product_work,
                        "aggregate product-work ceiling exceeded",
                    )?;
                    if !compose(
                        self.ctx,
                        &self.actions[members[g]],
                        &self.actions[members[h]],
                        self.anchor,
                        &mut self.product,
                    )? {
                        return Ok(None);
                    }
                    let Ok(index) = self.actions.binary_search_by(|a| a.compare(&self.product))
                    else {
                        return Ok(None);
                    };
                    if !insert(self.actions, &mut members, index)? {
                        return Ok(None);
                    }
                }
            }
            i += 1;
        }
        members.sort_unstable();
        Ok(Some(members))
    }
}

fn insert(actions: &[Action], members: &mut Vec<usize>, index: usize) -> Result<bool> {
    if members.contains(&index) {
        return Ok(true);
    }
    if members
        .iter()
        .any(|&i| actions[i].same_rotation_permutation(&actions[index]))
    {
        return Ok(false);
    }
    if members.len() == MAX_ORDER {
        return Err(refused("generated closure exceeds the 384-member domain"));
    }
    members.push(index);
    Ok(true)
}

pub(super) fn compose(
    ctx: &Ctx,
    g: &Action,
    h: &Action,
    anchor: usize,
    product: &mut Action,
) -> Result<bool> {
    for (i, row) in product.rotation.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            let sum: i64 = (0..3)
                .map(|k| i64::from(g.rotation[i][k]) * i64::from(h.rotation[k][j]))
                .sum();
            if sum.unsigned_abs() > u64::from(MAX_ROTATION_COEFFICIENT) {
                return Ok(false);
            }
            *value = i32::try_from(sum).map_err(|_| refused("rotation conversion overflow"))?;
        }
    }
    let base = lifted::carry(
        g.rotation,
        g.images[h.images[anchor].target].shift.map(i64::from),
        h.images[anchor].shift.map(i64::from),
        [0; 3],
    )?;
    for (i, out) in product.images.iter_mut().enumerate() {
        ctx.check_cancelled()?;
        let right = h.images[i];
        let left = g.images[right.target];
        let shift = lifted::carry(
            g.rotation,
            left.shift.map(i64::from),
            right.shift.map(i64::from),
            base,
        )?;
        for (a, &v) in shift.iter().enumerate() {
            let Ok(v) = i32::try_from(v) else {
                return Ok(false);
            };
            out.shift[a] = v;
        }
        out.target = left.target;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_order_admission_refuses_the_next_distinct_member_without_truncation() {
        let n = MAX_ORDER + 1;
        let actions: Vec<_> = (0..n)
            .map(|g| Action {
                rotation: Operation::IDENTITY.rotation,
                images: (0..n)
                    .map(|i| SiteImage {
                        target: (i + g) % n,
                        shift: [0; 3],
                    })
                    .collect(),
            })
            .collect();
        let mut members: Vec<_> = (0..MAX_ORDER - 1).collect();
        assert!(insert(&actions, &mut members, MAX_ORDER - 1).unwrap());
        assert_eq!(members.len(), MAX_ORDER);
        assert!(insert(&actions, &mut members, MAX_ORDER).is_err());
        assert_eq!(members.len(), MAX_ORDER);
        assert!(insert(&actions, &mut members, 0).unwrap());
    }
}
