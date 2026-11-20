use super::{Action, Ctx, Molecule, Result, Settings, Topology, counting, invalid, unreachable};

pub(super) fn run(
    ctx: &Ctx,
    mol: &Molecule,
    graph: &Topology,
    count: &counting::Counting,
    settings: Settings,
) -> Result<(Vec<[usize; 4]>, Vec<Action>)> {
    let (normalized, _) = super::super::geometry::normalize(mol, xyz(mol.atoms[0].position))?;
    let points: Vec<_> = normalized.atoms.iter().map(|a| xyz(a.position)).collect();
    let owners = component_owners(graph, &count.axes);
    let mut charts = Vec::with_capacity(count.axes.len());
    for &[a, b] in &count.axes {
        ctx.check_cancelled()?;
        let u = unit(sub(points[b], points[a]))?;
        let left = arm(
            &points,
            &count.augmented_fragments[owners[a]],
            a,
            u,
            settings.minimum_chart_sine,
        )?;
        let right = arm(
            &points,
            &count.augmented_fragments[owners[b]],
            b,
            u,
            settings.minimum_chart_sine,
        )?;
        charts.push([left, a, b, right]);
    }
    let baseline: Vec<_> = charts
        .iter()
        .map(|&c| phase(&points, c, settings.minimum_chart_sine))
        .collect::<Result<_>>()?;
    let mut actions = Vec::with_capacity(count.permutations.len());
    for (operation, permutation) in count.permutations.iter().enumerate() {
        ctx.check_cancelled()?;
        let mut axis_map = Vec::with_capacity(charts.len());
        let mut phases_radians = Vec::with_capacity(charts.len());
        for (i, &chart) in charts.iter().enumerate() {
            let mapped = chart.map(|a| permutation[a]);
            let mut axis = [mapped[1], mapped[2]];
            axis.sort_unstable();
            axis_map.push(
                count
                    .axes
                    .binary_search(&axis)
                    .map_err(|_| invalid("action leaves the selected axis family"))?,
            );
            phases_radians.push(wrap(
                phase(&points, mapped, settings.minimum_chart_sine)? - baseline[i],
            ));
        }
        actions.push(Action {
            axis_map,
            phases_radians,
        });
        ctx.progress(Some(operation as u64), None, None);
    }
    ctx.check_cancelled()?;
    Ok((charts, actions))
}

fn component_owners(graph: &Topology, axes: &[[usize; 2]]) -> Vec<usize> {
    let n = graph.elements().len();
    let mut neighbors = vec![Vec::new(); n];
    for bond in graph.bonds() {
        if axes.binary_search(&bond.atoms).is_err() {
            let [a, b] = bond.atoms;
            neighbors[a].push(b);
            neighbors[b].push(a);
        }
    }
    let mut owners = vec![usize::MAX; n];
    let mut component = 0;
    for root in 0..n {
        if owners[root] != usize::MAX {
            continue;
        }
        owners[root] = component;
        let mut pending = vec![root];
        while let Some(a) = pending.pop() {
            for &b in &neighbors[a] {
                if owners[b] == usize::MAX {
                    owners[b] = component;
                    pending.push(b);
                }
            }
        }
        component += 1;
    }
    owners
}

fn arm(
    points: &[[f64; 3]],
    fragment: &[usize],
    pivot: usize,
    axis: [f64; 3],
    minimum: f64,
) -> Result<usize> {
    let mut best = None;
    let mut largest = 0.;
    for &a in fragment {
        if a == pivot {
            continue;
        }
        let v = sub(points[a], points[pivot]);
        if norm(v) == 0. {
            continue;
        }
        let sine = norm(cross(unit(v)?, axis));
        if sine > largest {
            largest = sine;
            best = Some(a);
        }
    }
    if largest < minimum || best.is_none() {
        return Err(unreachable(
            "resolved rigid-fragment torsion chart",
            format!("largest arm sine {largest}; requested {minimum}"),
        ));
    }
    best.ok_or_else(|| invalid("missing resolved chart arm"))
}

pub(super) fn phase(points: &[[f64; 3]], chart: [usize; 4], minimum: f64) -> Result<f64> {
    let [left, a, b, right] = chart;
    let u = unit(sub(points[b], points[a]))?;
    let radial = |arm: usize, pivot: usize| -> Result<[f64; 3]> {
        let v = unit(sub(points[arm], points[pivot]))?;
        let projection = dot(u, v);
        let r = std::array::from_fn(|k| v[k] - u[k] * projection);
        if norm(r) < minimum {
            return Err(invalid("permuted chart arm is unresolved"));
        }
        unit(r)
    };
    let l = radial(left, a)?;
    let r = radial(right, b)?;
    Ok(dot(u, cross(l, r)).atan2(dot(l, r)))
}

pub(super) fn closure(
    ctx: &Ctx,
    count: &counting::Counting,
    actions: &[Action],
    settings: Settings,
) -> Result<(f64, u64)> {
    let mut maximum: f64 = 0.;
    let mut products = 0;
    for generator in &count.generators {
        let g = count
            .permutations
            .binary_search(generator)
            .map_err(|_| invalid("missing action generator"))?;
        for (b, member) in count.permutations.iter().enumerate() {
            ctx.check_cancelled()?;
            if products == settings.max_action_products {
                return Err(unreachable(
                    "complete action-composition audit within ceiling",
                    format!("{products} products; no partial proof"),
                ));
            }
            products += 1;
            let product: Vec<_> = member.iter().map(|&a| generator[a]).collect();
            let p = count
                .permutations
                .binary_search(&product)
                .map_err(|_| invalid("nonclosing nuclear group in action audit"))?;
            // Position pullbacks reverse composition: T_(g b) = T_b T_g.
            for i in 0..count.axes.len() {
                let intermediate = actions[b].axis_map[i];
                if actions[p].axis_map[i] != actions[g].axis_map[intermediate] {
                    return Err(invalid("angular axis maps do not compose"));
                }
                let error = wrap(
                    actions[g].phases_radians[intermediate] + actions[b].phases_radians[i]
                        - actions[p].phases_radians[i],
                )
                .abs();
                maximum = maximum.max(error);
                if error > settings.angular_tolerance_radians {
                    return Err(unreachable(
                        "closing angular action of the entire nuclear group",
                        format!("phase residual {error} radians"),
                    ));
                }
            }
            ctx.progress(Some(products), Some(maximum), None);
        }
    }
    ctx.check_cancelled()?;
    Ok((maximum, products))
}

pub(super) fn wrap(value: f64) -> f64 {
    let pi = std::f64::consts::PI;
    (value + pi).rem_euclid(std::f64::consts::TAU) - pi
}
fn xyz(p: qemicore_mol::Point) -> [f64; 3] {
    [p.x, p.y, p.z]
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] - b[k])
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: [f64; 3]) -> f64 {
    a[0].hypot(a[1]).hypot(a[2])
}
fn unit(a: [f64; 3]) -> Result<[f64; 3]> {
    let n = norm(a);
    if !n.is_finite() || n <= 0. {
        return Err(invalid("unresolved chart vector"));
    }
    Ok(a.map(|v| v / n))
}
