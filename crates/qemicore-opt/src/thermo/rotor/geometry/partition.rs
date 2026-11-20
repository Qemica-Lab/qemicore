use super::{Ctx, Result, Topology, invalid};

pub(super) fn moving(ctx: &Ctx, topology: &Topology, axis: [usize; 2]) -> Result<Vec<usize>> {
    let mut pair = axis;
    pair.sort_unstable();
    if !topology
        .bonds()
        .iter()
        .any(|b| b.atoms == pair && b.order == 1)
    {
        return Err(invalid("axis must be an explicit single bond"));
    }
    let left = component(ctx, topology, pair, axis[0])?;
    if left[axis[1]] {
        return Err(invalid(
            "axis bond lies in a cycle, not between rigid fragments",
        ));
    }
    let right = component(ctx, topology, pair, axis[1])?;
    if left.iter().zip(&right).any(|(a, b)| !a && !b) {
        return Err(invalid(
            "topology contains disconnected additional fragments",
        ));
    }
    Ok((0..right.len()).filter(|&i| right[i]).collect())
}

fn component(ctx: &Ctx, topology: &Topology, cut: [usize; 2], start: usize) -> Result<Vec<bool>> {
    let mut seen = vec![false; topology.elements().len()];
    let mut queue = Vec::with_capacity(seen.len());
    seen[start] = true;
    queue.push(start);
    let mut next = 0;
    while next < queue.len() {
        ctx.check_cancelled()?;
        let i = queue[next];
        next += 1;
        for bond in topology.bonds() {
            if bond.atoms == cut {
                continue;
            }
            let [a, b] = bond.atoms;
            let j = if a == i {
                b
            } else if b == i {
                a
            } else {
                continue;
            };
            if !seen[j] {
                seen[j] = true;
                queue.push(j);
            }
        }
    }
    Ok(seen)
}
