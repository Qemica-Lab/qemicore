//! Complete automorphisms of the augmented rigid-fragment tree.

use super::{Ctx, FragmentFit, ModelOperation, Result, invalid, proper::Source, unreachable};
use crate::align::superpose_points;

pub(super) struct Evidence {
    pub(super) fragments: Vec<Vec<usize>>,
    pub(super) operations: Vec<ModelOperation>,
    pub(super) nodes: u64,
}

pub(super) fn run(ctx: &Ctx, source: &Source<'_>, axes: &[[usize; 2]]) -> Result<Evidence> {
    let n = source.molecule.len();
    let mut cuts = vec![false; n * n];
    for &[a, b] in axes {
        cuts[a * n + b] = true;
        cuts[b * n + a] = true;
    }
    let (components, fragments) = fragments(source, &cuts, axes.len())?;
    let mut frozen = vec![false; n * n];
    for fragment in &fragments {
        for &a in fragment {
            for &b in fragment {
                frozen[a * n + b] = true;
            }
        }
    }
    let signatures: Vec<_> = (0..n)
        .map(|a| {
            let mut edges: Vec<_> = (0..n)
                .filter(|&b| source.edges[a * n + b] != 0)
                .map(|b| (source.edges[a * n + b], cuts[a * n + b]))
                .collect();
            edges.sort_unstable();
            (
                components.iter().filter(|&&c| c == components[a]).count(),
                edges,
            )
        })
        .collect();
    let mut domains = vec![0_u128; n];
    for a in 0..n {
        for b in 0..n {
            if source.same_label(a, b) && signatures[a] == signatures[b] {
                domains[a] |= 1_u128 << b;
            }
        }
    }
    let slack =
        2. * (n as f64).sqrt() * (source.settings.fragment_rms_tolerance_bohr / source.scale);
    if !slack.is_finite() || slack <= 0. {
        return Err(invalid("unrepresentable normalized fragment-fit tolerance"));
    }
    let mut search = Search {
        ctx,
        source,
        cuts: &cuts,
        frozen: &frozen,
        fragments: &fragments,
        slack,
        nodes: 0,
        operations: Vec::new(),
    };
    search.complete(
        &mut vec![None; n],
        &domains,
        &mut vec![None; fragments.len()],
    )?;
    search
        .operations
        .sort_by(|a, b| a.permutation.cmp(&b.permutation));
    ctx.check_cancelled()?;
    let Search {
        operations, nodes, ..
    } = search;
    Ok(Evidence {
        fragments,
        operations,
        nodes,
    })
}

fn fragments(
    source: &Source<'_>,
    cuts: &[bool],
    axes: usize,
) -> Result<(Vec<usize>, Vec<Vec<usize>>)> {
    let n = source.molecule.len();
    let mut components = vec![usize::MAX; n];
    let mut count = 0;
    for root in 0..n {
        if components[root] != usize::MAX {
            continue;
        }
        components[root] = count;
        let mut pending = vec![root];
        while let Some(a) = pending.pop() {
            for (b, component) in components.iter_mut().enumerate() {
                if source.edges[a * n + b] != 0 && !cuts[a * n + b] && *component == usize::MAX {
                    *component = count;
                    pending.push(b);
                }
            }
        }
        count += 1;
    }
    if count != axes + 1 {
        return Err(invalid(
            "selected edges must form a tree of rigid components",
        ));
    }
    let mut fragments = vec![Vec::new(); count];
    for a in 0..n {
        fragments[components[a]].push(a);
        for b in 0..n {
            if cuts[a * n + b] {
                fragments[components[a]].push(b);
            }
        }
    }
    for f in &mut fragments {
        f.sort_unstable();
        f.dedup();
    }
    Ok((components, fragments))
}

struct Search<'a, 'b> {
    ctx: &'a Ctx,
    source: &'a Source<'b>,
    cuts: &'a [bool],
    frozen: &'a [bool],
    fragments: &'a [Vec<usize>],
    slack: f64,
    nodes: u64,
    operations: Vec<ModelOperation>,
}
impl Search<'_, '_> {
    fn compatible_pair(&self, i: usize, j: usize, k: usize, l: usize) -> bool {
        let n = self.source.molecule.len();
        self.source.edges[i * n + k] == self.source.edges[j * n + l]
            && self.cuts[i * n + k] == self.cuts[j * n + l]
            && (!self.frozen[i * n + k]
                || (self.source.distance[i * n + k] - self.source.distance[j * n + l]).abs()
                    <= self.slack)
    }

    // Propagate only the newly assigned pair; previous constraints already hold.
    // u128 domains cover the explicit atom bound and avoid rescanning the entire
    // partial map for every MRV candidate at every recursive node.
    fn restrict(
        &self,
        map: &[Option<usize>],
        domains: &[u128],
        i: usize,
        j: usize,
    ) -> Option<Vec<u128>> {
        let mut next = domains.to_vec();
        for (k, mask) in next.iter_mut().enumerate() {
            if map[k].is_some() {
                continue;
            }
            *mask &= !(1_u128 << j);
            let mut candidates = *mask;
            while candidates != 0 {
                let l = candidates.trailing_zeros() as usize;
                candidates &= candidates - 1;
                if !self.compatible_pair(i, j, k, l) {
                    *mask &= !(1_u128 << l);
                }
            }
            if *mask == 0 {
                return None;
            }
        }
        Some(next)
    }

    fn complete(
        &mut self,
        map: &mut [Option<usize>],
        domains: &[u128],
        fits: &mut [Option<FragmentFit>],
    ) -> Result<()> {
        self.ctx.check_cancelled()?;
        let n = map.len();
        let next = (0..n)
            .filter(|&i| map[i].is_none())
            .min_by_key(|&i| domains[i].count_ones());
        let Some(i) = next else {
            if self.operations.len() as u64 == u64::from(self.source.settings.max_group_order) {
                return Err(unreachable(
                    "complete model group within order ceiling",
                    format!(
                        "{} admitted operations; no partial count",
                        self.operations.len()
                    ),
                ));
            }
            self.operations.push(ModelOperation {
                permutation: map
                    .iter()
                    .copied()
                    .collect::<Option<_>>()
                    .ok_or_else(|| invalid("incomplete model permutation"))?,
                fragment_fits: fits
                    .iter()
                    .copied()
                    .collect::<Option<_>>()
                    .ok_or_else(|| invalid("incomplete model fits"))?,
            });
            self.ctx.progress(Some(self.nodes), None, None);
            return self.ctx.check_cancelled();
        };
        let mut candidates = domains[i];
        while candidates != 0 {
            let j = candidates.trailing_zeros() as usize;
            candidates &= candidates - 1;
            if self.nodes == self.source.settings.max_model_search_nodes {
                return Err(unreachable(
                    "complete model permutation search within assignment ceiling",
                    format!("{} assignments; no partial count", self.nodes),
                ));
            }
            self.nodes += 1;
            map[i] = Some(j);
            // Fit as soon as a block closes, before exploring unrelated blocks.
            let mut completed = Vec::new();
            let mut admitted = true;
            for (block, atoms) in self.fragments.iter().enumerate() {
                if fits[block].is_none() && atoms.iter().all(|&a| map[a].is_some()) {
                    let fit = self.fit(atoms, map)?;
                    admitted &=
                        fit.rms_error_bohr <= self.source.settings.fragment_rms_tolerance_bohr;
                    fits[block] = Some(fit);
                    completed.push(block);
                    if !admitted {
                        break;
                    }
                }
            }
            if admitted && let Some(next) = self.restrict(map, domains, i, j) {
                self.complete(map, &next, fits)?;
            }
            for block in completed {
                fits[block] = None;
            }
            map[i] = None;
        }
        Ok(())
    }

    fn fit(&self, atoms: &[usize], map: &[Option<usize>]) -> Result<FragmentFit> {
        self.ctx.check_cancelled()?;
        if atoms.iter().all(|&a| map[a] == Some(a)) {
            return Ok(FragmentFit {
                rms_error_bohr: 0.,
                maximum_error_bohr: 0.,
            });
        }
        let points = |a: usize| {
            let p = self.source.molecule.atoms[a].position;
            [p.x, p.y, p.z]
        };
        let mut moving: Vec<_> = atoms.iter().map(|&a| points(a)).collect();
        let mut target: Vec<_> = atoms
            .iter()
            .map(|&a| map[a].map(points))
            .collect::<Option<_>>()
            .ok_or_else(|| invalid("incomplete fragment mapping"))?;
        // A small fragment must not inherit a large molecule's covariance scale.
        let local_scale = normalize_pair(&mut moving, &mut target)?;
        let scale = self.source.scale * local_scale;
        let rotated = superpose_points(self.ctx, &target, &moving)?;
        let errors: Vec<_> = rotated
            .iter()
            .zip(&target)
            .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]).hypot(a[2] - b[2]))
            .collect();
        let rms_error_bohr = (errors
            .iter()
            .map(|e| e * e / atoms.len() as f64)
            .sum::<f64>())
        .sqrt()
            * scale;
        let maximum_error_bohr = errors.iter().copied().fold(0., f64::max) * scale;
        if !rms_error_bohr.is_finite() || !maximum_error_bohr.is_finite() {
            return Err(invalid("unrepresentable fragment-fit residual"));
        }
        Ok(FragmentFit {
            rms_error_bohr,
            maximum_error_bohr,
        })
    }
}

fn normalize_pair(a: &mut [[f64; 3]], b: &mut [[f64; 3]]) -> Result<f64> {
    for points in [&mut *a, &mut *b] {
        let origin = points[0];
        for p in points {
            for k in 0..3 {
                p[k] -= origin[k];
            }
        }
    }
    let scale = a
        .iter()
        .chain(b.iter())
        .flatten()
        .map(|x| x.abs())
        .fold(0., f64::max);
    if !scale.is_finite() || scale <= 0. {
        return Err(invalid("unresolved augmented fragment span"));
    }
    for value in a.iter_mut().chain(b.iter_mut()).flatten() {
        *value /= scale;
    }
    Ok(scale)
}
