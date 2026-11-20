use super::{
    Ctx, Molecule, ProperOperation, Result, Settings, Topology, geometry, invalid, unreachable,
};
use crate::{align, project::RigidModes};
use qemicore_mol::Point;

pub(super) struct Source<'a> {
    pub(super) molecule: Molecule,
    graph: &'a Topology,
    masses: &'a [f64],
    pub(super) settings: Settings,
    pub(super) scale: f64,
    radius: Vec<f64>,
    pub(super) distance: Vec<f64>,
    pub(super) edges: Vec<u8>,
    per_atom: f64,
}

impl<'a> Source<'a> {
    pub(super) fn new(
        mol: &Molecule,
        graph: &'a Topology,
        masses: &'a [f64],
        settings: Settings,
    ) -> Result<Self> {
        if mol
            .atoms
            .iter()
            .any(|a| xyz(a.position).iter().any(|x| !x.is_finite()))
        {
            return Err(invalid("nonfinite molecular position"));
        }
        let (mut molecule, scale) = geometry::normalize(mol, xyz(mol.atoms[0].position))?;
        let n = mol.len();
        let centre: [f64; 3] = std::array::from_fn(|k| {
            molecule
                .atoms
                .iter()
                .map(|a| xyz(a.position)[k] / n as f64)
                .sum()
        });
        for atom in &mut molecule.atoms {
            let p = xyz(atom.position);
            atom.position = Point::bohr(p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]);
        }
        let max_mass = masses.iter().copied().fold(0., f64::max);
        let weights: Vec<_> = masses.iter().map(|m| m / max_mass).collect();
        if RigidModes::mass_weighted(&molecule, &weights).count() != 6 {
            return Err(invalid("six external rigid modes must be resolved"));
        }
        let tolerance = settings.external_rms_tolerance_bohr / scale;
        let per_atom = (n as f64).sqrt() * tolerance;
        if !per_atom.is_finite() || per_atom <= 0. {
            return Err(invalid("unrepresentable normalized proper-fit tolerance"));
        }
        let mut edges = vec![0; n * n];
        for bond in graph.bonds() {
            let [a, b] = bond.atoms;
            edges[a * n + b] = bond.order;
            edges[b * n + a] = bond.order;
        }
        let mut reached = vec![false; n];
        let mut pending = vec![0];
        reached[0] = true;
        while let Some(a) = pending.pop() {
            for b in 0..n {
                if edges[a * n + b] != 0 && !reached[b] {
                    reached[b] = true;
                    pending.push(b);
                }
            }
        }
        if reached.iter().any(|b| !b) {
            return Err(invalid("counting requires a connected explicit topology"));
        }
        let radius = molecule
            .atoms
            .iter()
            .map(|a| norm(xyz(a.position)))
            .collect();
        let mut distance = vec![0.; n * n];
        for i in 0..n {
            for j in 0..n {
                distance[i * n + j] =
                    separation(molecule.atoms[i].position, molecule.atoms[j].position);
            }
        }
        let source = Self {
            molecule,
            graph,
            masses,
            settings,
            scale,
            radius,
            distance,
            edges,
            per_atom,
        };
        for i in 0..n {
            for j in 0..i {
                if source.same_label(i, j) && source.distance[i * n + j] <= 2. * per_atom {
                    return Err(invalid(
                        "indistinguishable sites overlap at the RMS-implied atom resolution",
                    ));
                }
            }
        }
        Ok(source)
    }

    pub(super) fn same_label(&self, a: usize, b: usize) -> bool {
        self.graph.elements()[a] == self.graph.elements()[b]
            && self.graph.formal_charges()[a] == self.graph.formal_charges()[b]
            && self.graph.isotopes()[a] == self.graph.isotopes()[b]
            && self.masses[a].to_bits() == self.masses[b].to_bits()
    }

    pub(super) fn run(&self, ctx: &Ctx) -> Result<(Vec<ProperOperation>, u64)> {
        let n = self.molecule.len();
        let mut allowed = vec![false; n * n];
        for i in 0..n {
            for j in 0..n {
                allowed[i * n + j] = self.same_label(i, j)
                    && (self.radius[i] - self.radius[j]).abs() <= self.per_atom;
            }
        }
        let mut search = Search {
            source: self,
            ctx,
            allowed: &allowed,
            nodes: 0,
            operations: Vec::new(),
        };
        search.complete(&mut vec![None; n], &mut vec![false; n])?;
        search
            .operations
            .sort_by(|a, b| a.permutation.cmp(&b.permutation));
        ctx.check_cancelled()?;
        Ok((search.operations, search.nodes))
    }
}

struct Search<'a, 'b> {
    source: &'a Source<'b>,
    ctx: &'a Ctx,
    allowed: &'a [bool],
    nodes: u64,
    operations: Vec<ProperOperation>,
}
impl Search<'_, '_> {
    fn compatible(&self, i: usize, j: usize, map: &[Option<usize>]) -> bool {
        let n = map.len();
        map.iter().enumerate().all(|(k, target)| {
            target.is_none_or(|l| {
                self.source.edges[i * n + k] == self.source.edges[j * n + l]
                    && (self.source.distance[i * n + k] - self.source.distance[j * n + l]).abs()
                        <= 2. * self.source.per_atom
            })
        })
    }
    fn complete(&mut self, map: &mut [Option<usize>], used: &mut [bool]) -> Result<()> {
        self.ctx.check_cancelled()?;
        let n = map.len();
        let next = (0..n).filter(|&i| map[i].is_none()).min_by_key(|&i| {
            (0..n)
                .filter(|&j| !used[j] && self.allowed[i * n + j] && self.compatible(i, j, map))
                .count()
        });
        let Some(i) = next else {
            return self.fit(map);
        };
        for j in 0..n {
            if used[j] || !self.allowed[i * n + j] || !self.compatible(i, j, map) {
                continue;
            }
            if self.nodes == self.source.settings.max_external_search_nodes {
                return Err(unreachable(
                    "complete external permutation search within assignment ceiling",
                    format!("{} assignments; no partial count", self.nodes),
                ));
            }
            self.nodes += 1;
            map[i] = Some(j);
            used[j] = true;
            self.complete(map, used)?;
            map[i] = None;
            used[j] = false;
        }
        Ok(())
    }
    fn fit(&mut self, map: &[Option<usize>]) -> Result<()> {
        let permutation: Vec<_> = map
            .iter()
            .copied()
            .collect::<Option<_>>()
            .ok_or_else(|| invalid("incomplete proper permutation"))?;
        let n = map.len();
        let (rms_error_bohr, maximum_error_bohr) = if permutation.iter().copied().eq(0..n) {
            (0., 0.)
        } else {
            let mut target = self.source.molecule.clone();
            for (atom, &j) in target.atoms.iter_mut().zip(&permutation) {
                atom.position = self.source.molecule.atoms[j].position;
            }
            let rotated = align::superpose(self.ctx, &target, &self.source.molecule)?;
            let errors: Vec<_> = rotated
                .atoms
                .iter()
                .zip(&target.atoms)
                .map(|(a, b)| separation(a.position, b.position))
                .collect();
            let rms =
                (errors.iter().map(|x| x * x / n as f64).sum::<f64>()).sqrt() * self.source.scale;
            let maximum = errors.iter().copied().fold(0., f64::max) * self.source.scale;
            if !rms.is_finite() || !maximum.is_finite() {
                return Err(invalid("unrepresentable proper-fit residual"));
            }
            (rms, maximum)
        };
        if rms_error_bohr <= self.source.settings.external_rms_tolerance_bohr {
            if self.operations.len() as u64 == u64::from(self.source.settings.max_group_order) {
                return Err(unreachable(
                    "complete external group within order ceiling",
                    format!(
                        "{} admitted operations; no partial count",
                        self.operations.len()
                    ),
                ));
            }
            self.operations.push(ProperOperation {
                permutation,
                rms_error_bohr,
                maximum_error_bohr,
            });
        }
        self.ctx
            .progress(Some(self.nodes), Some(rms_error_bohr), None);
        self.ctx.check_cancelled()
    }
}
fn xyz(p: Point) -> [f64; 3] {
    [p.x, p.y, p.z]
}
fn norm(p: [f64; 3]) -> f64 {
    p[0].hypot(p[1]).hypot(p[2])
}
fn separation(a: Point, b: Point) -> f64 {
    norm([a.x - b.x, a.y - b.y, a.z - b.z])
}
