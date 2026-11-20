//! Complete bounded element-preserving proper-rotation permutation action.
//!
//! Unlike the molecular character-table API, this retains the full finite
//! permutation image, not an abelian subgroup. Atomic and linear structures
//! have continuous rotation kernels, which are not enumerated here. Geometry
//! alone does not certify Hamiltonian invariance or a thermochemical divisor.
//! No approximate nonclosed set is silently replaced with a smaller subgroup.

use crate::align;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::Molecule;

#[cfg(test)]
mod tests;

/// Complete proper-fit permutation search and full-set closure convention.
pub const METHOD: &str = "native-complete-proper-permutations/1";
/// Bounded source geometry, independent of electronic basis size.
pub const MAX_ATOMS: usize = 128;
/// Absolute retained permutation ceiling; callers must choose their own bound.
pub const MAX_GROUP_ORDER: usize = 65_536;

/// Explicit numerical and complete-work controls; no implicit defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Unweighted optimal proper-fit RMS acceptance tolerance, in Bohr.
    pub rms_tolerance_bohr: f64,
    /// Eligible unused same-element target attempts, including pruned attempts.
    pub max_search_nodes: u64,
    /// Maximum accepted permutations, from one through [`MAX_GROUP_ORDER`].
    pub max_group_order: usize,
    /// Maximum ordered pair products in the complete closure check.
    pub max_group_products: u64,
}

/// Immutable-result storage plus bounded serial fitting/search scratch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Quote {
    /// Parent quota held until the returned group drops, not process RSS.
    pub required_bytes: u64,
}

/// Accepted geometric operation. Certified output exposes only shared references.
#[derive(Debug, Clone, PartialEq)]
pub struct Operation {
    /// `permutation[i]` is the target site of original site `i`.
    pub permutation: Vec<usize>,
    /// Optimal unweighted RMS proper-fit residual in Bohr.
    pub rms_error_bohr: f64,
    /// Largest site residual of that same proper fit in Bohr.
    pub maximum_error_bohr: f64,
}

/// Complete accepted geometric action and its immutable source evidence.
#[derive(Debug)]
pub struct Group {
    molecule: Molecule,
    settings: Settings,
    operations: Vec<Operation>,
    search_nodes: u64,
    products: u64,
    quote: Quote,
    _memory: Ctx,
}

impl Group {
    /// Original unnormalized geometry, atom order, charge and multiplicity.
    pub fn molecule(&self) -> &Molecule {
        &self.molecule
    }
    /// Declared tolerance and work ceilings, without inferred defaults.
    pub fn settings(&self) -> Settings {
        self.settings
    }
    /// Entire closed accepted set in lexicographic permutation order.
    pub fn operations(&self) -> &[Operation] {
        &self.operations
    }
    /// Actual attempted assignments, including those rejected by distance pruning.
    pub fn search_nodes(&self) -> u64 {
        self.search_nodes
    }
    /// Actual ordered products checked; equals the squared group order.
    pub fn group_products(&self) -> u64 {
        self.products
    }
    /// Retained parent-funded envelope.
    pub fn quote(&self) -> Quote {
        self.quote
    }

    /// Reproduce the admitted normalization for internal local-model checks.
    /// The caller separately funds construction scratch; no source is mutated.
    pub(crate) fn normalized_geometry(&self) -> Result<(Vec<[f64; 3]>, f64)> {
        let source = Source::new(&self.molecule, self.settings.rms_tolerance_bohr)?;
        Ok((source.points, source.scale))
    }
}

/// Shape-only admission before allocating source or output arrays.
///
/// # Errors
/// Refuses invalid shape, tolerance, work ceilings or unaddressable storage.
pub fn quote(atoms: usize, settings: Settings) -> Result<Quote> {
    if !(1..=MAX_ATOMS).contains(&atoms)
        || !settings.rms_tolerance_bohr.is_finite()
        || settings.rms_tolerance_bohr <= 0.
        || settings.max_search_nodes == 0
        || !(1..=MAX_GROUP_ORDER).contains(&settings.max_group_order)
        || settings.max_group_products == 0
    {
        return Err(invalid(
            "require 1..=128 atoms, positive finite RMS tolerance, positive work ceilings and 1..=65536 group order",
        ));
    }
    let n = atoms as u64;
    // Includes Vec growth, original/normalized geometry, N^2 distances, fixed
    // recursion depth <=128, product/fit temporaries and native 4x4 eigensolver.
    let required_bytes =
        (1 << 20) + 64 * n * n + 2 * settings.max_group_order as u64 * (64 + 8 * n);
    isize::try_from(required_bytes).map_err(|_| invalid("unaddressable group storage"))?;
    Ok(Quote { required_bytes })
}

/// Enumerate every geometrically accepted proper permutation, then check closure.
///
/// Only element identity is preserved: isotope masses and labels are deliberately
/// absent. A future species consumer must establish correspondence with its
/// complete assignments and electronic model. All original atoms are retained;
/// no connectivity, fragment, point-group classification or spectral input is needed.
///
/// # Errors
/// Refuses malformed/unresolved geometry, insufficient memory, exceeded complete
/// work ceilings, numerical fitting failures, cancellation or a nonclosed set.
pub fn run(ctx: &Ctx, molecule: &Molecule, settings: Settings) -> Result<Group> {
    ctx.check_cancelled()?;
    let quote = quote(molecule.len(), settings)?;
    molecule.validate()?;
    for atom in &molecule.atoms {
        atom.symbol()?;
    }
    let memory = ctx
        .reserve_memory(quote.required_bytes)?
        .child("proper-symmetry");
    memory.progress(Some(0), None, None);
    memory.check_cancelled()?;
    let source = Source::new(molecule, settings.rms_tolerance_bohr)?;
    let mut search = Search {
        ctx: &memory,
        source: &source,
        molecule,
        settings,
        operations: Vec::new(),
        nodes: 0,
    };
    search.complete(
        &mut vec![0; molecule.len()],
        &mut vec![false; molecule.len()],
        0,
    )?;
    search
        .operations
        .sort_unstable_by(|a, b| a.permutation.cmp(&b.permutation));
    let products = closure(&memory, &search.operations, settings.max_group_products)?;
    let search_nodes = search.nodes;
    let operations = search.operations;
    memory.progress(Some(search_nodes), None, Some(1.0));
    memory.check_cancelled()?;
    Ok(Group {
        molecule: molecule.clone(),
        settings,
        operations,
        search_nodes,
        products,
        quote,
        _memory: memory,
    })
}

struct Source {
    points: Vec<[f64; 3]>,
    distance: Vec<f64>,
    scale: f64,
    pair_bound: f64,
}

impl Source {
    fn new(molecule: &Molecule, tolerance: f64) -> Result<Self> {
        let mut points: Vec<_> = molecule
            .atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect();
        let origin = points[0];
        if points.iter().flatten().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite source coordinates"));
        }
        let mut scale = 0.0_f64;
        for point in &mut points {
            for k in 0..3 {
                point[k] -= origin[k];
                scale = scale.max(point[k].abs());
            }
        }
        let n = points.len();
        // The isolated atom's continuous SO(3) kernel has a one-element image.
        if n == 1 {
            scale = 1.;
        }
        if !scale.is_finite() || scale <= 0. {
            return Err(invalid("molecular span is zero or unrepresentable"));
        }
        let normalized_tolerance = tolerance / scale;
        if !normalized_tolerance.is_finite()
            || (n > 1 && normalized_tolerance < 1024. * n as f64 * f64::EPSILON)
        {
            return Err(invalid(
                "normalized tolerance is below numerical resolution or unrepresentable",
            ));
        }
        for point in &mut points {
            *point = point.map(|x| x / scale);
        }
        let per_atom = (n as f64).sqrt() * normalized_tolerance;
        if !per_atom.is_finite() {
            return Err(invalid("unrepresentable RMS-implied site resolution"));
        }
        let mut distance = vec![0.; n * n];
        for i in 0..n {
            for j in 0..i {
                let d = separation(points[i], points[j]);
                if d <= 2. * per_atom {
                    return Err(invalid("sites overlap at the RMS-implied site resolution"));
                }
                distance[i * n + j] = d;
                distance[j * n + i] = d;
            }
        }
        Ok(Self {
            points,
            distance,
            scale,
            // Conservative triangle bound. Slack prevents pruning on tiny
            // distance-rounding differences; it never relaxes fit acceptance.
            pair_bound: 2. * per_atom + 32. * n as f64 * f64::EPSILON,
        })
    }
}

struct Search<'a> {
    ctx: &'a Ctx,
    source: &'a Source,
    molecule: &'a Molecule,
    settings: Settings,
    operations: Vec<Operation>,
    nodes: u64,
}

impl Search<'_> {
    fn complete(&mut self, map: &mut [usize], used: &mut [bool], i: usize) -> Result<()> {
        self.ctx.check_cancelled()?;
        let n = map.len();
        if i == n {
            return self.fit(map);
        }
        for j in 0..n {
            if used[j] || self.molecule.atoms[i].z != self.molecule.atoms[j].z {
                continue;
            }
            if self.nodes == self.settings.max_search_nodes {
                return Err(unreachable("complete search within assignment ceiling"));
            }
            self.nodes += 1;
            if (0..i).any(|k| {
                (self.source.distance[i * n + k] - self.source.distance[j * n + map[k]]).abs()
                    > self.source.pair_bound
            }) {
                continue;
            }
            map[i] = j;
            used[j] = true;
            self.complete(map, used, i + 1)?;
            used[j] = false;
        }
        Ok(())
    }

    fn fit(&mut self, map: &[usize]) -> Result<()> {
        let (rms, maximum) = fit(self.ctx, self.source, map)?;
        if rms <= self.settings.rms_tolerance_bohr {
            if self.operations.len() == self.settings.max_group_order {
                return Err(unreachable(
                    "complete accepted set within group-order ceiling",
                ));
            }
            self.operations.push(Operation {
                permutation: map.to_vec(),
                rms_error_bohr: rms,
                maximum_error_bohr: maximum,
            });
            self.ctx.progress(Some(self.nodes), Some(rms), None);
            self.ctx.check_cancelled()?;
        }
        Ok(())
    }
}

fn fit(ctx: &Ctx, source: &Source, map: &[usize]) -> Result<(f64, f64)> {
    if map.iter().enumerate().all(|(i, &j)| i == j) {
        return Ok((0., 0.));
    }
    let reference: Vec<_> = map.iter().map(|&j| source.points[j]).collect();
    let moved = align::superpose_points(ctx, &reference, &source.points)?;
    let mut sum = 0.;
    let mut maximum = 0.0_f64;
    for (a, b) in moved.iter().zip(&reference) {
        let d = separation(*a, *b);
        sum += d * d;
        maximum = maximum.max(d);
    }
    let rms = (sum / map.len() as f64).sqrt() * source.scale;
    maximum *= source.scale;
    if !rms.is_finite() || !maximum.is_finite() {
        return Err(QError::Numeric {
            operation: METHOD.into(),
            message: "unrepresentable proper-fit residual".into(),
        });
    }
    Ok((rms, maximum))
}

fn closure(ctx: &Ctx, operations: &[Operation], ceiling: u64) -> Result<u64> {
    let Some(identity) = operations.first() else {
        return Err(unreachable("nonempty proper permutation group"));
    };
    if identity
        .permutation
        .iter()
        .enumerate()
        .any(|(i, &j)| i != j)
    {
        return Err(unreachable("identity in accepted proper permutation set"));
    }
    let mut products = 0;
    let closure_ctx = ctx.child("closure");
    let mut product = vec![0; identity.permutation.len()];
    for a in operations {
        closure_ctx.progress(Some(products), None, None);
        closure_ctx.check_cancelled()?;
        for b in operations {
            closure_ctx.check_cancelled()?;
            if products == ceiling {
                return Err(unreachable("complete closure within group-product ceiling"));
            }
            products += 1;
            for (i, &j) in b.permutation.iter().enumerate() {
                product[i] = a.permutation[j];
            }
            if operations
                .binary_search_by(|op| op.permutation.cmp(&product))
                .is_err()
            {
                return Err(unreachable(
                    "entire tolerated proper permutation set must be closed; no subgroup fallback",
                ));
            }
        }
    }
    // A finite closed nonempty set of bijections containing identity is a group.
    Ok(products)
}

fn separation(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1]).hypot(a[2] - b[2])
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "proper_symmetry".into(),
        message: message.into(),
    }
}
fn unreachable(target: &str) -> QError {
    QError::TargetUnreachable {
        target: target.into(),
        achieved: "no certified action; complete source/settings required".into(),
    }
}
