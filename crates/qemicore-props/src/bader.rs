//! Native weighted attraction-basin integration on regular grids.
//!
//! For unequal neighboring samples this implements the flux weights of Yu and
//! Trinkle, J. Chem. Phys. 134, 064111 (2011), Eqs. (6–7),
//! <https://arxiv.org/abs/1010.4916>. Reverse propagation of integrals through
//! the ascending-density graph is the transpose of their weight recurrence;
//! it avoids storing a point-by-basin weight table.
//!
//! **Discrete convention:** face-connected exactly equal samples form one
//! well-mixed plateau. Its outgoing flux is summed over all uphill faces.
//! This plateau extension is a Qemicore convention, not a claim from the paper.
//! Sink plateaus are returned as basins, including nonnuclear or boundary
//! maxima. There is no nearest-atom reassignment, vacuum cutoff, normalization,
//! implicit periodic wrapping or certified continuum/chemical accuracy. A flat density
//! is one degenerate basin, not evidence of a physical atomic attractor.
//!
//! Samples represent full equal-volume cells centered on the sample positions.
//! The finite box extends half a step beyond its first/last samples; missing
//! neighbors have zero outward flux. Enlarge and refine the box independently
//! before interpreting populations. This core does not yet implement atomic
//! charges, molecular job controls, or automatic convergence assessment.
//! [`Grid::periodic`] explicitly joins opposite faces instead. It represents
//! one full orthogonal periodic cell, without repeated endpoint samples; this
//! core does not generate periodic electronic densities or infer atom labels.
//! [`Grid::bravais`] instead uses native Voronoi face areas/distances and actual
//! Bravais image geometry. Its geometry owner remains parent-funded across clones.

use qemicore_common::{QError, Result, ctx::Ctx, units::Length};
use qemicore_tensor::{basis::SampleScalar, dual::Real, reduce, workspace::Reservation};

pub mod association;
mod bravais;
pub mod periodic;
pub use bravais::{BRAVAIS_RETAINED_BYTES, BRAVAIS_WORKSPACE_BYTES};

/// Structural work bound, not a grid-accuracy recommendation.
pub const MAX_POINTS: usize = 2_097_152;
/// Versioned finite-box and plateau convention.
pub const METHOD: &str = "yu-trinkle-orthogonal-closed-box-plateaus/1";
/// Versioned wrapped-face and seam-connected plateau convention.
pub const PERIODIC_METHOD: &str = "yu-trinkle-orthogonal-periodic-plateaus/1";
/// Versioned native Bravais Voronoi-face and exact-plateau convention.
pub const BRAVAIS_METHOD: &str = "yu-trinkle-bravais-periodic-plateaus/1";

/// Validated regular grid; third ordered lattice axis is fastest.
#[derive(Debug, Clone)]
pub struct Grid {
    origin: [f64; 3],
    spacing: [f64; 3],
    counts: [usize; 3],
    len: usize,
    volume: f64,
    metric: [f64; 3],
    periodic: bool,
    bravais: Option<std::sync::Arc<bravais::Geometry>>,
    sample_scale: f64,
}

impl Grid {
    /// Construct from typed Bohr/Angstrom lengths. Each axis needs two samples.
    ///
    /// # Errors
    /// Refuses nonfinite/unrepresentable coordinates, nonpositive steps,
    /// unrepresentable cell volumes/metric ratios and excessive point counts.
    pub fn new(origin: [Length; 3], spacing: [Length; 3], counts: [usize; 3]) -> Result<Self> {
        let origin = origin.map(Length::as_bohr);
        let spacing = spacing.map(Length::as_bohr);
        let len = counts.iter().try_fold(1usize, |n, &c| {
            if c < 2 {
                return Err(invalid("each grid axis needs at least two samples"));
            }
            n.checked_mul(c)
                .filter(|&n| n <= MAX_POINTS)
                .ok_or_else(|| invalid("grid exceeds MAX_POINTS"))
        })?;
        for axis in 0..3 {
            let (o, h) = (origin[axis], spacing[axis]);
            let end = o + h * (counts[axis] - 1) as f64;
            if !o.is_finite()
                || !h.is_finite()
                || h <= 0.0
                || !end.is_finite()
                || o + h <= o
                || end - h >= end
                || !(o - h * 0.5).is_finite()
                || !(end + h * 0.5).is_finite()
                || o - h * 0.5 >= o
                || end + h * 0.5 <= end
            {
                return Err(invalid(
                    "grid coordinates or half-cell boundaries are not representable",
                ));
            }
        }
        let volume = spacing[0] * spacing[1] * spacing[2];
        let smallest = spacing.into_iter().fold(f64::INFINITY, f64::min);
        let metric = spacing.map(|h| (smallest / h).powi(2));
        if !volume.is_finite()
            || volume <= 0.0
            || metric.iter().any(|&m| m <= 0.0 || !m.is_finite())
        {
            return Err(invalid("cell volume or axis metric is not representable"));
        }
        Ok(Self {
            origin,
            spacing,
            counts,
            len,
            volume,
            metric,
            periodic: false,
            bravais: None,
            sample_scale: 1.,
        })
    }

    /// Construct one fully periodic orthogonal cell without duplicate endpoints.
    /// The cell lengths are `spacing[a] * counts[a]`; the origin is the first
    /// sample centre. Opposite faces join, including exactly equal plateaus.
    /// On a two-sample axis the minus and plus faces are distinct flux paths
    /// even though both reach the same sample. No skew metric is inferred.
    ///
    /// # Errors
    /// Uses the same coordinate, metric, volume and size checks as [`Self::new`].
    pub fn periodic(origin: [Length; 3], spacing: [Length; 3], counts: [usize; 3]) -> Result<Self> {
        let mut grid = Self::new(origin, spacing, counts)?;
        grid.periodic = true;
        Ok(grid)
    }

    /// Whether all three pairs of opposite cell faces are joined.
    #[must_use]
    pub fn is_periodic(&self) -> bool {
        self.periodic
    }

    /// Number of samples, always positive.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }
    /// A validated grid is never empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }
    /// Cell quadrature weight in Bohr cubed, without endpoint halving.
    #[must_use]
    pub fn cell_volume(&self) -> f64 {
        self.volume
    }
    /// Sample counts in ordered lattice-axis order; the third axis is fastest.
    #[must_use]
    pub fn counts(&self) -> [usize; 3] {
        self.counts
    }
    /// Step-vector lengths in ordered lattice-axis order (Cartesian for legacy grids).
    #[must_use]
    pub fn spacing(&self) -> [Length; 3] {
        self.spacing.map(Length::bohr)
    }
    /// Lower/upper Cartesian bounds including outer half steps. For Bravais
    /// grids these bound the representative sampling parallelepiped, not the
    /// individual Voronoi cells or physical zero-flux basin boundaries.
    #[must_use]
    pub fn cell_bounds(&self) -> [[Length; 3]; 2] {
        if self.bravais.is_some() {
            return self.bravais_bounds();
        }
        [
            std::array::from_fn(|a| Length::bohr(self.origin[a] - 0.5 * self.spacing[a])),
            std::array::from_fn(|a| {
                Length::bohr(
                    self.origin[a]
                        + self.spacing[a] * (self.counts[a] - 1) as f64
                        + 0.5 * self.spacing[a],
                )
            }),
        ]
    }
    /// Subdivide each cell into the specified number of cells per axis.
    ///
    /// The physical box is held fixed in real arithmetic: sample centers move
    /// by half the change in spacing and counts multiply by the divisors.
    /// Ordinary floating-point coordinate rounding is not enclosed. A divisor
    /// of one preserves that axis bitwise. This allocates no sample fields and
    /// does not infer convergence of the density or basin topology.
    ///
    /// # Errors
    /// Refuses zero divisors, excessive/overflowing counts and any grid that
    /// fails the same coordinate, volume or metric checks as [`Self::new`].
    /// Bravais grids require uniform divisors here; use [`Self::subdivide_with_ctx`]
    /// to explicitly fund anisotropic geometry reconstruction.
    pub fn subdivide(&self, divisions: [usize; 3]) -> Result<Self> {
        if self.bravais.is_some() {
            return self.subdivide_bravais(divisions);
        }
        let mut counts = self.counts;
        let mut spacing = self.spacing;
        let mut origin = self.origin;
        for a in 0..3 {
            counts[a] = counts[a]
                .checked_mul(divisions[a])
                .filter(|&n| divisions[a] > 0 && n <= MAX_POINTS)
                .ok_or_else(|| invalid("invalid subdivision or excessive grid size"))?;
            if divisions[a] != 1 {
                spacing[a] /= divisions[a] as f64;
                origin[a] += 0.5 * (spacing[a] - self.spacing[a]);
            }
        }
        let mut grid = Self::new(origin.map(Length::bohr), spacing.map(Length::bohr), counts)?;
        grid.periodic = self.periodic;
        Ok(grid)
    }
    /// Add whole cells to both ends of each axis, retaining the sample lattice.
    ///
    /// Cell widths are unchanged; each old index maps to index + cells along
    /// its axis in real arithmetic. Coordinates may round differently for
    /// nondyadic inputs. Zero padding preserves the grid bitwise. No samples,
    /// missing-tail estimates or convergence verdict are produced.
    ///
    /// # Errors
    /// Refuses excessive/overflowing counts and unrepresentable grids using
    /// the same validation as [`Self::new`]. Nonzero padding of a periodic cell
    /// is refused: changing its period is not a finite-box convergence step.
    pub fn expanded(&self, cells: [usize; 3]) -> Result<Self> {
        if self.periodic {
            return if cells == [0; 3] {
                Ok(self.clone())
            } else {
                Err(invalid("cannot expand a periodic cell as a finite box"))
            };
        }
        let mut counts = self.counts;
        let mut origin = self.origin;
        for a in 0..3 {
            counts[a] = cells[a]
                .checked_mul(2)
                .and_then(|n| self.counts[a].checked_add(n))
                .filter(|&n| n <= MAX_POINTS)
                .ok_or_else(|| invalid("box expansion exceeds the grid size limit"))?;
            if cells[a] != 0 {
                origin[a] -= cells[a] as f64 * self.spacing[a];
            }
        }
        Self::new(
            origin.map(Length::bohr),
            self.spacing.map(Length::bohr),
            counts,
        )
    }
    /// Cartesian sample position, or `None` for an out-of-range index.
    #[must_use]
    pub fn point(&self, index: usize) -> Option<[Length; 3]> {
        if index >= self.len {
            return None;
        }
        let c = self.coordinates(index);
        if self.bravais.is_some() {
            let steps = self.steps_bohr();
            return Some(std::array::from_fn(|a| {
                Length::bohr(
                    self.origin[a]
                        + (steps[0][a] * c[0] as f64 + steps[1][a] * c[1] as f64)
                        + steps[2][a] * c[2] as f64,
                )
            }));
        }
        Some(std::array::from_fn(|a| {
            Length::bohr(self.origin[a] + self.spacing[a] * c[a] as f64)
        }))
    }
    fn coordinates(&self, i: usize) -> [usize; 3] {
        [
            i / (self.counts[1] * self.counts[2]),
            i / self.counts[2] % self.counts[1],
            i % self.counts[2],
        ]
    }
    fn neighbors(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let c = self.coordinates(i);
        let strides = [self.counts[1] * self.counts[2], self.counts[2], 1];
        (0..self.bravais.as_ref().map_or(6, |g| g.sample.faces().len())).filter_map(move |face| {
            if let Some(g) = &self.bravais {
                let offset = g.sample.faces()[face].offset;
                let mut next = [0; 3];
                for a in 0..3 {
                    let period = i64::try_from(self.counts[a]).expect("bounded counts");
                    next[a] = (c[a]
                        + usize::try_from(offset[a].rem_euclid(period))
                            .expect("positive bounded offset"))
                        % self.counts[a];
                }
                return Some((
                    (next[0] * self.counts[1] + next[1]) * self.counts[2] + next[2],
                    g.weights[face],
                ));
            }
            let a = face / 2;
            if self.periodic {
                let next = if face % 2 == 0 {
                    (c[a] + self.counts[a] - 1) % self.counts[a]
                } else {
                    (c[a] + 1) % self.counts[a]
                };
                return Some((i - c[a] * strides[a] + next * strides[a], self.metric[a]));
            }
            if face % 2 == 0 {
                (c[a] > 0).then(|| (i - strides[a], self.metric[a]))
            } else {
                (c[a] + 1 < self.counts[a]).then(|| (i + strides[a], self.metric[a]))
            }
        })
    }
    fn boundary(&self, i: usize) -> bool {
        if self.periodic {
            return false;
        }
        self.coordinates(i)
            .into_iter()
            .enumerate()
            .any(|(a, c)| c == 0 || c + 1 == self.counts[a])
    }
}

/// A discrete sink, ordered by ascending representative flat index.
#[derive(Debug, Clone, PartialEq)]
pub struct Basin {
    /// Smallest flat index in this maximum plateau (not an atom index).
    pub representative: usize,
    /// Number of exactly equal face-connected samples at this maximum.
    pub maximum_points: usize,
    /// Density at the maximum, in electrons per Bohr cubed.
    pub maximum_density: f64,
    /// A maximum touches the finite box edge; the box may truncate its basin.
    /// Always false for periodic grids. False does not certify that the box,
    /// density tails or discretization are converged.
    pub boundary_maximum: bool,
}

/// Reusable partition of borrowed nonnegative density samples.
///
/// Construction storage stays charged to `ctx` until drop, conservatively
/// including sorting scratch. Caller-owned density and integration buffers are
/// additional. Topology/flux weights are value-only; generic field integration
/// differentiates the field at a *fixed* partition, not moving basin boundaries.
#[derive(Debug)]
pub struct Partition<'ctx, 'rho> {
    ctx: &'ctx Ctx,
    grid: Grid,
    density: &'rho [f64],
    component: Vec<usize>,
    order: Vec<usize>,
    scale: Vec<f64>,
    denominator: Vec<f64>,
    basins: Vec<Basin>,
    plateau_points: usize,
    _memory: Reservation<'ctx>,
}

/// Conservative retained construction peak in fixed MiB classes.
///
/// # Errors
/// Refuses zero/excessive point counts or allocation-size overflow.
pub fn partition_bytes(points: usize) -> Result<u64> {
    bytes(
        points,
        5 * size_of::<usize>() + 2 * size_of::<f64>() + size_of::<Basin>() + 1,
    )
}

/// Additional one-vector integration scratch; caller buffers are excluded.
///
/// # Errors
/// Refuses zero/excessive point counts or allocation-size overflow.
pub fn integration_bytes<S: SampleScalar>(points: usize) -> Result<u64> {
    bytes(points, size_of::<S>())
}

fn bytes(points: usize, width: usize) -> Result<u64> {
    if points == 0 || points > MAX_POINTS {
        return Err(invalid("point count outside 1..=MAX_POINTS"));
    }
    points
        .checked_mul(width)
        .filter(|&n| isize::try_from(n).is_ok())
        .and_then(|n| n.checked_add(4096 + (1 << 20) - 1))
        .and_then(|n| u64::try_from((n >> 20) << 20).ok())
        .ok_or_else(|| invalid("basin workspace size overflow"))
}

/// Build the native attraction-basin partition using the grid's boundary policy.
///
/// # Errors
/// See [`Partition::new`] for density, resource and numerical refusals.
pub fn partition_grid<'ctx, 'rho>(
    ctx: &'ctx Ctx,
    grid: &Grid,
    density: &'rho [f64],
) -> Result<Partition<'ctx, 'rho>> {
    Partition::new(ctx, grid, density)
}

impl<'ctx, 'rho> Partition<'ctx, 'rho> {
    /// Build a partition without assigning maxima to nuclei.
    ///
    /// # Errors
    /// Refuses wrong-sized, negative or nonfinite density, all-zero density,
    /// exhausted memory, unrepresentable positive flux and cancellation.
    pub fn new(ctx: &'ctx Ctx, grid: &Grid, density: &'rho [f64]) -> Result<Self> {
        ctx.check_cancelled()?;
        if density.len() != grid.len {
            return Err(invalid("density/grid size mismatch"));
        }
        let mut positive = false;
        for (i, &rho) in density.iter().enumerate() {
            check(ctx, i)?;
            if !rho.is_finite() || rho < 0.0 {
                return Err(invalid("density must be finite and nonnegative"));
            }
            positive |= rho > 0.0;
        }
        if !positive {
            return Err(invalid("an all-zero density has no attraction basins"));
        }
        let memory = Reservation::new(ctx, partition_bytes(grid.len)?)?;
        let mut component: Vec<usize> = (0..grid.len).collect();
        for i in 0..grid.len {
            check(ctx, i)?;
            for (j, _) in grid
                .neighbors(i)
                .filter(|&(j, _)| j < i && same_density(density[j], density[i]))
            {
                let a = root(&mut component, i);
                let b = root(&mut component, j);
                component[a.max(b)] = a.min(b);
            }
        }
        let mut sizes = vec![0usize; grid.len];
        let mut edge = vec![false; grid.len];
        for i in 0..grid.len {
            check(ctx, i)?;
            let r = root(&mut component, i);
            component[i] = r;
            sizes[r] += 1;
            edge[r] |= grid.boundary(i);
        }
        let mut scale = vec![0.0f64; grid.len];
        for i in 0..grid.len {
            check(ctx, i)?;
            for (j, _) in grid.neighbors(i) {
                scale[component[i]] = scale[component[i]].max(density[j] - density[i]);
            }
        }
        let mut denominator = vec![0.0; grid.len];
        for i in 0..grid.len {
            check(ctx, i)?;
            let r = component[i];
            denominator[r] = reduce::try_sum_in_order(
                denominator[r],
                grid.neighbors(i)
                    .filter(|&(j, _)| density[j] > density[i])
                    .map(|(j, metric)| flux(density[j] - density[i], scale[r], metric)),
            )?;
        }
        let mut basins = Vec::with_capacity(
            (0..grid.len)
                .filter(|&i| component[i] == i && scale[i] == 0.0)
                .count(),
        );
        let mut plateau_points = 0;
        for i in 0..grid.len {
            check(ctx, i)?;
            if sizes[i] > 1 {
                plateau_points += sizes[i];
            }
            if component[i] == i && scale[i] == 0.0 {
                basins.push(Basin {
                    representative: i,
                    maximum_points: sizes[i],
                    maximum_density: density[i],
                    boundary_maximum: edge[i],
                });
            }
        }
        let order = sorted(ctx, density)?;
        ctx.check_cancelled()?;
        Ok(Self {
            ctx,
            grid: grid.clone(),
            density,
            component,
            order,
            scale,
            denominator,
            basins,
            plateau_points,
            _memory: memory,
        })
    }

    /// Ordered sink diagnostics; no atomic interpretation is implicit.
    #[must_use]
    pub fn basins(&self) -> &[Basin] {
        &self.basins
    }
    /// Actual boundary/plateau convention; never infers periodicity from samples.
    #[must_use]
    pub fn method(&self) -> &'static str {
        self.grid.method()
    }
    /// Samples in non-singleton plateaus, including nonmaximal plateaus.
    #[must_use]
    pub fn plateau_points(&self) -> usize {
        self.plateau_points
    }

    /// Basin containing a maximum-plateau sample, or `None` for a nonmaximum
    /// or out-of-range sample. This exposes all maximum samples for geometric
    /// association without allocating point lists or assigning ordinary cells.
    #[must_use]
    pub fn maximum_basin(&self, point: usize) -> Option<usize> {
        let root = *self.component.get(point)?;
        self.basins
            .binary_search_by_key(&root, |b| b.representative)
            .ok()
    }

    /// Integrate an arbitrary real or dual field using this density's basins.
    /// For populations pass the original density; for spin pass alpha minus
    /// beta; for volumes pass ones. The field's units are multiplied by Bohr³.
    /// Negative fields are valid. No normalization or real-channel-only
    /// projection is performed. On error discard partially written output.
    ///
    /// # Errors
    /// Refuses buffer/memory-context mismatch, any nonfinite scalar channel,
    /// exhausted scratch, arithmetic overflow and cancellation. Scratch is
    /// released on all exits; partition storage remains charged until drop.
    pub fn integrate_into<S: Real + SampleScalar>(
        &self,
        ctx: &Ctx,
        field: &[S],
        output: &mut [S],
    ) -> Result<()> {
        ctx.check_cancelled()?;
        if !std::ptr::eq(ctx.memory(), self.ctx.memory()) {
            return Err(invalid(
                "integration must share the partition's memory budget",
            ));
        }
        if field.len() != self.grid.len || output.len() != self.basins.len() {
            return Err(invalid("field or basin output size mismatch"));
        }
        for (i, &value) in field.iter().enumerate() {
            check(ctx, i)?;
            if !value.is_finite() {
                return Err(invalid("integration field has a nonfinite scalar channel"));
            }
        }
        let _scratch = Reservation::new(ctx, integration_bytes::<S>(self.grid.len)?)?;
        let mut pending = vec![S::ZERO; self.grid.len];
        for (i, &value) in field.iter().enumerate() {
            check(ctx, i)?;
            let r = self.component[i];
            pending[r] = add(pending[r], finite(value * S::from_f64(self.grid.volume))?)?;
        }
        // Ascending density is a topological order. All members of a plateau
        // use its same final accumulated integral; only strictly uphill edges
        // receive contributions. Flat-index ties and face order are fixed.
        for (step, &i) in self.order.iter().enumerate() {
            check(ctx, step)?;
            let r = self.component[i];
            for (j, metric) in self
                .grid
                .neighbors(i)
                .filter(|&(j, _)| self.density[j] > self.density[i])
            {
                let weight = flux(self.density[j] - self.density[i], self.scale[r], metric)?
                    / self.denominator[r];
                if weight == 0.0 {
                    return Err(numeric("positive normalized flux underflow"));
                }
                let destination = self.component[j];
                pending[destination] = add(
                    pending[destination],
                    finite(pending[r] * S::from_f64(weight))?,
                )?;
            }
        }
        for (i, basin) in self.basins.iter().enumerate() {
            check(ctx, i)?;
            output[i] = pending[basin.representative];
        }
        ctx.check_cancelled()
    }
}

fn add<S: Real + SampleScalar>(a: S, b: S) -> Result<S> {
    finite(reduce::try_sum_in_order(a, std::iter::once(Ok(b)))?)
}
fn finite<S: SampleScalar>(value: S) -> Result<S> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(numeric("nonfinite basin integration arithmetic"))
    }
}
fn flux(delta: f64, scale: f64, metric: f64) -> Result<f64> {
    let value = (delta / scale) * metric;
    if value > 0.0 && value.is_finite() {
        Ok(value)
    } else {
        Err(numeric("positive uphill flux is not representable"))
    }
}
fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

// Cancellable bottom-up mergesort: no uninterruptible whole-grid sort or
// resource-dependent tiling. Exact ties (including signed zero) use flat index.
fn sorted(ctx: &Ctx, density: &[f64]) -> Result<Vec<usize>> {
    let mut order: Vec<usize> = (0..density.len()).collect();
    let mut scratch = vec![0; density.len()];
    let mut width = 1;
    while width < order.len() {
        for start in (0..order.len()).step_by(2 * width) {
            let mid = (start + width).min(order.len());
            let end = (start + 2 * width).min(order.len());
            let (mut left, mut right) = (start, mid);
            for (k, slot) in scratch.iter_mut().enumerate().take(end).skip(start) {
                check(ctx, k)?;
                let use_left = left < mid
                    && (right == end
                        || density[order[left]] < density[order[right]]
                        || (same_density(density[order[left]], density[order[right]])
                            && order[left] < order[right]));
                *slot = if use_left {
                    let i = order[left];
                    left += 1;
                    i
                } else {
                    let i = order[right];
                    right += 1;
                    i
                };
            }
        }
        std::mem::swap(&mut order, &mut scratch);
        width *= 2;
    }
    Ok(order)
}
fn check(ctx: &Ctx, index: usize) -> Result<()> {
    if index.is_multiple_of(256) {
        ctx.check_cancelled()?;
    }
    Ok(())
}
#[expect(
    clippy::float_cmp,
    reason = "plateau topology uses exact equality, with signed zeros equal; a tolerance changes the graph"
)]
fn same_density(a: f64, b: f64) -> bool {
    a == b
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "props.bader".into(),
        message: message.into(),
    }
}
fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "Bader basin integration".into(),
        message: message.into(),
    }
}
