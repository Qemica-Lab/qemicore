//! Native Bravais Wigner–Seitz faces for conservative grid fluxes.
//!
//! The search uses a covering radius: rounding fractional coordinates in any
//! primitive basis leaves a displacement of norm at most half the sum of its
//! vector lengths. A Voronoi-relevant vector therefore has length at most twice
//! that radius. Reciprocal-vector norms bound every integer search coordinate.
//! Niggli reduction reduces work only; face offsets refer to the original basis.
//! This is finite-precision geometry with explicit resolution/work guards, not
//! a certified polyhedral enclosure or a physical Bader-charge error bound.
//! Only complete three-dimensional Bravais lattices are represented; partial
//! periodicity, nonuniform point clouds and electronic densities are not inferred.
//!
//! ```
//! use qemicore_common::{ctx::Ctx, units::Length};
//! use qemicore_pbc::{Lattice, voronoi};
//! # fn main() -> qemicore_common::Result<()> {
//! let ctx = Ctx::new().with_memory_limit(voronoi::WORKSPACE_BYTES);
//! let lattice = Lattice::new([
//!     [0., 1., 1.], [1., 0., 1.], [1., 1., 0.],
//! ].map(|v| v.map(Length::bohr)))?;
//! let cell = voronoi::build(&ctx, &lattice)?;
//! assert_eq!(cell.faces().len(), 12);
//! assert_eq!(ctx.memory().used(), 0); // fixed-size result; temporary work refunded
//! let image = cell.minimum_image(&ctx, [2.1, 2.2, 0.3].map(Length::bohr))?;
//! assert!((image[0].as_bohr() - 0.1).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

use crate::{Lattice, lattice::invalid, niggli};
use qemicore_common::{Result, ctx::Ctx};

mod geometry;
mod images;
use geometry::{Plane, dot, norm};

/// Fixed temporary construction allowance; returned metadata is fixed-size.
pub const WORKSPACE_BYTES: u64 = 1 << 20;
/// Maximum number of integer candidates in the complete bounding box.
pub const MAX_CANDIDATES: usize = 1_048_576;
/// Maximum retained half-space planes, including opposite pairs.
pub const MAX_PLANES: usize = 512;
/// Structural output ceiling, including both orientations of every face.
pub const MAX_FACES: usize = 32;
/// Version of the bounded search, clipping and geometric-resolution convention.
pub const METHOD: &str = "native-bravais-voronoi-faces/1";
/// Dimensionless polygon area floor after normalization by the covering radius.
/// Degenerate contacts below this resolution do not define flux faces.
pub const AREA_RESOLUTION: f64 = 128. * f64::EPSILON;
/// Maximum measured volume/divergence identity residual, not a rigorous bound.
pub const IDENTITY_TOLERANCE: f64 = 1e-9;

/// One oriented neighboring-cell face. Opposite faces remain separate.
#[derive(Debug, Clone, Copy, Default)]
pub struct Face {
    /// Exact integer offset in the supplied ordered lattice basis.
    pub offset: [i64; 3],
    /// Cartesian distance between sample centres, Bohr.
    pub distance_bohr: f64,
    /// Area of their shared Wigner–Seitz face, Bohr squared.
    pub area_bohr2: f64,
}

/// Fixed-size immutable face geometry; no heap allocation or context escapes.
#[derive(Debug, Clone, Copy)]
pub struct Cell {
    lattice: Lattice,
    reduced: Lattice,
    faces: [Face; MAX_FACES],
    len: usize,
    candidates: usize,
    volume_residual: f64,
    metric_residual: f64,
    unresolved_contacts: usize,
}

impl Cell {
    /// Original input basis, without fitting, rotation or handedness changes.
    pub fn lattice(&self) -> &Lattice {
        &self.lattice
    }
    /// Faces in lexicographic input-offset order; no image multiplicity is lost.
    pub fn faces(&self) -> &[Face] {
        &self.faces[..self.len]
    }
    /// Actual complete bounding-box size (zero for the exact orthogonal path).
    pub fn candidates(&self) -> usize {
        self.candidates
    }
    /// Relative volume residual against the supplied determinant.
    pub fn volume_residual(&self) -> f64 {
        self.volume_residual
    }
    /// Largest normalized divergence/metric identity residual.
    pub fn metric_residual(&self) -> f64 {
        self.metric_residual
    }
    /// Candidate face pairs whose polygons are below the declared area floor.
    /// These include exact edge/vertex/empty contacts; this is not an error bound.
    pub fn unresolved_contacts(&self) -> usize {
        self.unresolved_contacts
    }
}

/// Construct complete finite-precision Voronoi faces with native half-space clipping.
/// Fixed-size output is caller-owned; all temporary heap work is parent-funded.
///
/// # Errors
/// Refuses exhausted Niggli/search/plane/face work, unresolved geometric identities,
/// nonfinite/underflowed positive geometry, memory exhaustion and cancellation.
/// No truncated stencil or guessed orthogonal fallback is returned.
pub fn build(ctx: &Ctx, lattice: &Lattice) -> Result<Cell> {
    ctx.check_cancelled()?;
    let _memory = ctx.reserve_memory(WORKSPACE_BYTES)?;
    let stage = ctx.child("voronoi");
    let reduced = niggli::run(
        ctx,
        lattice,
        niggli::Settings {
            relative_tolerance: 1e-14,
            max_steps: 10_000,
        },
    )?;
    let vectors = reduced.lattice.vectors_bohr();
    let mut cell = Cell {
        lattice: *lattice,
        reduced: reduced.lattice,
        faces: [Face::default(); MAX_FACES],
        len: 0,
        candidates: 0,
        volume_residual: 0.,
        metric_residual: 0.,
        unresolved_contacts: 0,
    };
    if dot(vectors[0], vectors[1]) == 0.
        && dot(vectors[0], vectors[2]) == 0.
        && dot(vectors[1], vectors[2]) == 0.
    {
        // An exact orthogonal metric has six known faces even at extreme aspect
        // ratios. No tolerance-based snapping of skew angles is used.
        for (i, vector) in vectors.iter().enumerate() {
            let distance = norm(*vector);
            cell.push(
                reduced.transform[i],
                distance,
                lattice.volume_bohr3() / distance,
            )?;
        }
    } else {
        let radius = vectors.map(norm).into_iter().sum::<f64>() / 2.;
        let planes = candidates(ctx, lattice, &reduced, radius, &mut cell.candidates)?;
        for (i, plane) in planes
            .iter()
            .enumerate()
            .filter(|(_, p)| positive(p.offset))
        {
            stage.progress(Some(i as u64), None, Some(i as f64 / planes.len() as f64));
            ctx.check_cancelled()?;
            let area = geometry::face(ctx, i, &planes)?;
            if area <= AREA_RESOLUTION {
                cell.unresolved_contacts += 1;
                continue;
            }
            cell.push(
                plane.offset,
                plane.distance * radius,
                area * radius * radius,
            )?;
        }
    }
    cell.faces[..cell.len].sort_by_key(|face| face.offset);
    validate(&mut cell)?;
    ctx.check_cancelled()?;
    Ok(cell)
}

impl Cell {
    fn push(&mut self, offset: [i64; 3], distance: f64, area: f64) -> Result<()> {
        if self.len + 2 > MAX_FACES
            || !distance.is_finite()
            || distance <= 0.
            || !area.is_finite()
            || area <= 0.
        {
            return Err(error("unrepresentable face or face work limit exceeded"));
        }
        self.faces[self.len] = Face {
            offset,
            distance_bohr: distance,
            area_bohr2: area,
        };
        self.faces[self.len + 1] = Face {
            offset: offset.map(|n| -n),
            distance_bohr: distance,
            area_bohr2: area,
        };
        self.len += 2;
        Ok(())
    }
}

fn candidates(
    ctx: &Ctx,
    original: &Lattice,
    reduced: &niggli::Reduction,
    radius: f64,
    count: &mut usize,
) -> Result<Vec<Plane>> {
    let dual = reduced.lattice.reciprocal_vectors();
    let mut bounds = [0_i64; 3];
    *count = 1;
    for a in 0..3 {
        // Pad outward by one integer and by a relative rounding margin. The
        // metric/volume gate below independently checks reconstructed geometry.
        let bound =
            (2. * radius * norm(dual[a]) / std::f64::consts::TAU * (1. + 1e-12)).ceil() + 1.;
        if !bound.is_finite() || bound > MAX_CANDIDATES as f64 {
            return Err(error("candidate coordinate bound exceeds work limit"));
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "finite positive integer bounded above"
        )]
        {
            bounds[a] = bound as i64;
        }
        *count = count
            .checked_mul(
                usize::try_from(2 * bounds[a] + 1)
                    .map_err(|_| error("candidate bound overflow"))?,
            )
            .filter(|n| *n <= MAX_CANDIDATES)
            .ok_or_else(|| error("complete candidate search exceeds work limit"))?;
    }
    let mut planes = Vec::with_capacity(MAX_PLANES);
    let mut work = 0usize;
    for i in -bounds[0]..=bounds[0] {
        for j in -bounds[1]..=bounds[1] {
            for k in -bounds[2]..=bounds[2] {
                work += 1;
                if work.is_multiple_of(256) {
                    ctx.check_cancelled()?;
                }
                if [i, j, k] == [0; 3] {
                    continue;
                }
                let offset = mapped([i, j, k], reduced.transform)?;
                let p = original.cartesian(offset.map(|n| n as f64))?;
                let vector = [p.x / radius, p.y / radius, p.z / radius];
                let distance = norm(vector);
                if distance > 2. * (1. + 1e-12) {
                    continue;
                }
                if !distance.is_finite() || distance <= 0. || planes.len() == MAX_PLANES {
                    return Err(error(
                        "candidate geometry or complete plane work limit exceeded",
                    ));
                }
                planes.push(Plane {
                    offset,
                    normal: vector.map(|x| x / distance),
                    distance,
                });
            }
        }
    }
    planes.sort_by_key(|plane| plane.offset);
    Ok(planes)
}

fn mapped(index: [i64; 3], matrix: [[i64; 3]; 3]) -> Result<[i64; 3]> {
    let mut offset = [0; 3];
    for (a, target) in offset.iter_mut().enumerate() {
        let n = (0..3)
            .map(|b| i128::from(index[b]) * i128::from(matrix[b][a]))
            .sum::<i128>();
        // All accepted offsets convert exactly to f64 and negate safely.
        if n.abs() >= 1_i128 << 52 {
            return Err(error("original-basis offset exceeds exact integer domain"));
        }
        *target = i64::try_from(n).map_err(|_| error("offset overflow"))?;
    }
    Ok(offset)
}

fn positive(offset: [i64; 3]) -> bool {
    offset.into_iter().find(|&n| n != 0).is_some_and(|n| n > 0)
}

fn validate(cell: &mut Cell) -> Result<()> {
    if cell.len < 6 {
        return Err(error("fewer than six resolved Voronoi faces"));
    }
    let volume = cell.lattice.volume_bohr3();
    let mut reconstructed = 0.;
    let mut metric = [[0.; 3]; 3];
    for face in cell.faces() {
        let p = cell.lattice.cartesian(face.offset.map(|n| n as f64))?;
        let normal = [p.x, p.y, p.z].map(|x| x / face.distance_bohr);
        let weight = face.area_bohr2 * face.distance_bohr / (2. * volume);
        reconstructed += weight / 3.;
        for i in 0..3 {
            for j in 0..3 {
                metric[i][j] += weight * normal[i] * normal[j];
            }
        }
    }
    cell.volume_residual = (reconstructed - 1.).abs();
    cell.metric_residual = 0.;
    for (i, row) in metric.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            cell.metric_residual = cell.metric_residual.max((value - f64::from(i == j)).abs());
        }
    }
    if !cell.volume_residual.is_finite()
        || !cell.metric_residual.is_finite()
        || cell.volume_residual > IDENTITY_TOLERANCE
        || cell.metric_residual > IDENTITY_TOLERANCE
    {
        return Err(error("Voronoi volume or metric identity is unresolved"));
    }
    Ok(())
}

fn error(message: &str) -> qemicore_common::QError {
    invalid("voronoi.geometry", message)
}
