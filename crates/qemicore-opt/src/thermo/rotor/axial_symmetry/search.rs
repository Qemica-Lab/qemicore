use super::{Ctx, CyclicGroup, QError, Result, Topology, cross, dot, invalid};

pub(super) struct Budget {
    used: u64,
    maximum: u64,
}
impl Budget {
    pub(super) fn new(maximum: u64) -> Self {
        Self { used: 0, maximum }
    }
    pub(super) fn used(&self) -> u64 {
        self.used
    }
    fn visit(&mut self, ctx: &Ctx) -> Result<()> {
        ctx.check_cancelled()?;
        if self.used == self.maximum {
            return Err(QError::TargetUnreachable {
                target: "complete axial cyclic-group search within the explicit node ceiling"
                    .into(),
                achieved: format!("{} assignments; no partial symmetry result", self.used),
            });
        }
        self.used += 1;
        Ok(())
    }
}

pub(super) struct Source<'a> {
    points: &'a [[f64; 3]],
    graph: &'a Topology,
    masses: &'a [f64],
    direction: [f64; 3],
    scale: f64,
    tolerance: f64,
    edges: Vec<u8>,
}
impl<'a> Source<'a> {
    pub(super) fn new(
        points: &'a [[f64; 3]],
        graph: &'a Topology,
        masses: &'a [f64],
        direction: [f64; 3],
        scale: f64,
        tolerance: f64,
    ) -> Self {
        let n = points.len();
        let mut edges = vec![0; n * n];
        for bond in graph.bonds() {
            let [a, b] = bond.atoms;
            edges[a * n + b] = bond.order;
            edges[b * n + a] = bond.order;
        }
        Self {
            points,
            graph,
            masses,
            direction,
            scale,
            tolerance,
            edges,
        }
    }
    pub(super) fn radial_extent(&self, atoms: &[usize]) -> Result<f64> {
        let radius = atoms
            .iter()
            .map(|&i| {
                let r = cross(self.direction, self.points[i]);
                dot(r, r).sqrt()
            })
            .fold(0., f64::max)
            * self.scale;
        if !radius.is_finite() {
            return Err(invalid("fragment radial extent is unrepresentable"));
        }
        Ok(radius)
    }
    fn same_label(&self, a: usize, b: usize) -> bool {
        self.graph.elements()[a] == self.graph.elements()[b]
            && self.graph.formal_charges()[a] == self.graph.formal_charges()[b]
            && self.graph.isotopes()[a] == self.graph.isotopes()[b]
            && self.masses[a].to_bits() == self.masses[b].to_bits()
    }
    fn rotate(&self, point: [f64; 3], angle: f64) -> [f64; 3] {
        let (s, c) = angle.sin_cos();
        let transverse = cross(self.direction, point);
        let along = dot(self.direction, point);
        std::array::from_fn(|k| {
            c * point[k] + s * transverse[k] + (1. - c) * along * self.direction[k]
        })
    }
    fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
        let d = std::array::from_fn(|k| a[k] - b[k]);
        dot(d, d).sqrt()
    }
    pub(super) fn group(
        &self,
        ctx: &Ctx,
        atoms: &[usize],
        pivot: usize,
        order: usize,
        budget: &mut Budget,
    ) -> Result<Option<CyclicGroup>> {
        let n = atoms.len();
        let angle = std::f64::consts::TAU / order as f64;
        let mut allowed = vec![false; n * n];
        for (i, &a) in atoms.iter().enumerate() {
            ctx.check_cancelled()?;
            let rotated = self.rotate(self.points[a], angle);
            for (j, &b) in atoms.iter().enumerate() {
                allowed[i * n + j] = (a != pivot || a == b)
                    && self.same_label(a, b)
                    && Self::distance(rotated, self.points[b]) <= self.tolerance;
            }
            if !(0..n).any(|j| allowed[i * n + j]) {
                return Ok(None);
            }
        }
        Search {
            source: self,
            ctx,
            atoms,
            order,
            allowed: &allowed,
            budget,
        }
        .complete(&mut vec![None; n], &mut vec![false; n])
    }
}

struct Search<'a, 'b> {
    source: &'a Source<'b>,
    ctx: &'a Ctx,
    atoms: &'a [usize],
    order: usize,
    allowed: &'a [bool],
    budget: &'a mut Budget,
}
impl Search<'_, '_> {
    fn compatible(&self, i: usize, j: usize, map: &[Option<usize>]) -> bool {
        let n = self.source.points.len();
        let a = self.atoms[i];
        let b = self.atoms[j];
        map.iter().enumerate().all(|(k, target)| {
            target.is_none_or(|l| {
                self.source.edges[a * n + self.atoms[k]] == self.source.edges[b * n + self.atoms[l]]
            })
        })
    }
    fn complete(
        &mut self,
        map: &mut [Option<usize>],
        used: &mut [bool],
    ) -> Result<Option<CyclicGroup>> {
        self.ctx.check_cancelled()?;
        let n = map.len();
        let next = (0..n).filter(|&i| map[i].is_none()).min_by_key(|&i| {
            (0..n)
                .filter(|&j| !used[j] && self.allowed[i * n + j] && self.compatible(i, j, map))
                .count()
        });
        let Some(i) = next else {
            return self.powers(map);
        };
        for j in 0..n {
            if used[j] || !self.allowed[i * n + j] || !self.compatible(i, j, map) {
                continue;
            }
            self.budget.visit(self.ctx)?;
            map[i] = Some(j);
            used[j] = true;
            if closes_compatibly(map, i, self.order)
                && let Some(group) = self.complete(map, used)?
            {
                return Ok(Some(group));
            }
            map[i] = None;
            used[j] = false;
        }
        Ok(None)
    }
    fn powers(&self, map: &[Option<usize>]) -> Result<Option<CyclicGroup>> {
        let permutation: Vec<_> = map
            .iter()
            .copied()
            .collect::<Option<_>>()
            .ok_or_else(|| invalid("incomplete internal generator"))?;
        let n = map.len();
        let mut power: Vec<_> = (0..n).collect();
        let mut errors = vec![0.];
        for k in 1..=self.order {
            self.ctx.check_cancelled()?;
            for p in &mut power {
                *p = permutation[*p];
            }
            let identity = power.iter().copied().eq(0..n);
            if k == self.order {
                if !identity {
                    return Ok(None);
                }
                break;
            }
            if identity {
                return Ok(None);
            }
            let angle = std::f64::consts::TAU * k as f64 / self.order as f64;
            let mut error = 0_f64;
            for (i, &a) in self.atoms.iter().enumerate() {
                let rotated = self.source.rotate(self.source.points[a], angle);
                let distance = Source::distance(rotated, self.source.points[self.atoms[power[i]]]);
                if distance > self.source.tolerance {
                    return Ok(None);
                }
                error = error.max(distance);
            }
            let error = error * self.source.scale;
            if !error.is_finite() {
                return Err(invalid("cyclic-action residual is unrepresentable"));
            }
            errors.push(error);
        }
        Ok(Some(CyclicGroup {
            order: u32::try_from(self.order).map_err(|_| invalid("cyclic order exceeds u32"))?,
            generator: permutation.iter().map(|&j| self.atoms[j]).collect(),
            power_errors_bohr: errors,
        }))
    }
}

fn closes_compatibly(map: &[Option<usize>], start: usize, order: usize) -> bool {
    let mut at = start;
    for length in 1..=map.len() {
        let Some(next) = map[at] else {
            return true;
        };
        at = next;
        if at == start {
            return order.is_multiple_of(length);
        }
    }
    false
}
