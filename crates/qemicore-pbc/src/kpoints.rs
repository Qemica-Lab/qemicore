//! Deterministic regular reciprocal meshes and reduction by validated symmetry.
//!
//! Mesh conventions follow <https://vasp.at/wiki/KPOINTS>. Points are represented
//! in `[0,1)` reciprocal fractional coordinates, not a geometric first-BZ wedge.
//! Orbit matching uses integer arithmetic; floating-point tolerances enter only
//! validation of the supplied crystal symmetry, never mesh membership.

use crate::{
    Crystal,
    crystal::admit,
    lattice::invalid,
    symmetry::{Operation, validate_group},
};
use qemicore_common::{
    Result,
    ctx::Ctx,
    hash::{ContentHash, content_hash},
    units::Length,
};
use serde::{Deserialize, Serialize};

/// Regular mesh centering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Centering {
    /// Includes the reciprocal origin unless additionally half-shifted.
    Gamma,
    /// Half-step offset on even subdivision counts; odd counts match Gamma.
    MonkhorstPack,
}

/// Parameters of a regular mesh. Validated by [`build`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshSpec {
    /// Subdivisions along each reciprocal lattice direction, each 1..=1,000,000.
    pub divisions: [u32; 3],
    /// Gamma or Monkhorst–Pack centering.
    pub centering: Centering,
    /// Additional half-grid-step shifts, modulo a full grid step.
    pub half_shift: [bool; 3],
}

/// One orbit representative and its integration weight.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct WeightedPoint {
    /// Reciprocal fractional coordinates in `[0,1)`; Cartesian k uses the 2π basis.
    pub fractional: [f64; 3],
    /// Exact count of full-mesh points in this orbit.
    pub multiplicity: usize,
    /// Multiplicity divided by the full mesh size, not a spin occupation factor.
    pub weight: f64,
}

/// Validated mesh and full-to-reduced index map, with reproducibility metadata.
/// No electronic energy, k-convergence claim or magnetic symmetry is inferred.
#[derive(Debug, PartialEq)]
pub struct Mesh {
    schema: &'static str,
    crystal_hash: String,
    spec: MeshSpec,
    time_reversal: bool,
    tolerance_bohr: f64,
    operations: Vec<Operation>,
    points: Vec<WeightedPoint>,
    full_to_irreducible: Vec<usize>,
}

#[derive(Serialize)]
struct Document<'a> {
    schema: &'a str,
    crystal_hash: &'a str,
    spec: MeshSpec,
    time_reversal: bool,
    tolerance_bohr: f64,
    operations: &'a [Operation],
    points: &'a [WeightedPoint],
    full_to_irreducible: &'a [usize],
}

impl Mesh {
    fn document(&self) -> Document<'_> {
        Document {
            schema: self.schema,
            crystal_hash: &self.crystal_hash,
            spec: self.spec,
            time_reversal: self.time_reversal,
            tolerance_bohr: self.tolerance_bohr,
            operations: &self.operations,
            points: &self.points,
            full_to_irreducible: &self.full_to_irreducible,
        }
    }
    /// Representatives ordered by lowest full-grid index in each orbit.
    #[must_use]
    pub fn points(&self) -> &[WeightedPoint] {
        &self.points
    }
    /// Map for lexicographic grid indices, with the third direction varying fastest.
    #[must_use]
    pub fn full_to_irreducible(&self) -> &[usize] {
        &self.full_to_irreducible
    }
    /// The original explicit mesh specification.
    #[must_use]
    pub fn spec(&self) -> MeshSpec {
        self.spec
    }
    /// Canonical representation identity, including the input crystal and controls.
    /// # Errors
    /// Propagates cancellation, memory admission and canonical hashing failures.
    pub fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        ctx.check_cancelled()?;
        let _memory = admit(
            ctx,
            self.full_to_irreducible.len() + self.operations.len(),
            2048,
        )?;
        let hash = content_hash(&self.document(), "kmesh/0.1")?;
        ctx.check_cancelled()?;
        Ok(hash)
    }

    /// Serialize a versioned `kmesh/0.1` document, separate from molecular jobs.
    /// # Errors
    /// Propagates cancellation, memory admission and serialization errors.
    pub fn to_json(&self, ctx: &Ctx) -> Result<String> {
        ctx.check_cancelled()?;
        let _memory = admit(
            ctx,
            self.full_to_irreducible.len() + self.operations.len(),
            2048,
        )?;
        let json = serde_json::to_string(&self.document())
            .map_err(|e| invalid("kmesh", &e.to_string()))?;
        ctx.check_cancelled()?;
        Ok(json)
    }
}

/// Build a full mesh or its irreducible orbits under a supplied complete group.
///
/// Empty `operations` means identity only. Nonempty groups must contain identity,
/// be closed modulo periodic translations, preserve the cell metric and map sites
/// bijectively within `tolerance`. Reduction is relative to this group, not a claim
/// that all crystal symmetries were found. `time_reversal` explicitly asserts that
/// the eventual observable permits `k -> -k`; magnetic/electronic state is unknown.
/// Nonperiodic axes require one subdivision with no additional shift.
///
/// # Errors
/// Refuses invalid sizes, incompatible periodic flags, invalid/incomplete groups
/// and symmetries that do not preserve the requested mesh. Admits storage before
/// allocation, checks cancellation throughout and releases scratch on all exits.
///
/// ```
/// use qemicore_common::{ctx::Ctx, units::Length};
/// use qemicore_pbc::{poscar, kpoints::{self, Centering, MeshSpec}};
/// # fn main() -> qemicore_common::Result<()> {
/// let ctx = Ctx::new();
/// let crystal = poscar::parse(&ctx,
///     "Si\n1\n5 0 0\n0 5 0\n0 0 5\nSi\n1\nDirect\n0 0 0\n", [true; 3])?;
/// let mesh = kpoints::build(&ctx, &crystal, MeshSpec {
///     divisions: [2; 3], centering: Centering::MonkhorstPack,
///     half_shift: [false; 3],
/// }, &[], false, Length::bohr(1e-7))?;
/// assert_eq!(mesh.points().len(), 8);
/// let document = mesh.to_json(&ctx)?;
/// # Ok(())
/// # }
/// ```
pub fn build(
    ctx: &Ctx,
    crystal: &Crystal,
    spec: MeshSpec,
    operations: &[Operation],
    time_reversal: bool,
    tolerance: Length,
) -> Result<Mesh> {
    ctx.check_cancelled()?;
    let mut count = 1_usize;
    let mut offset = [0_u32; 3];
    for (i, &n) in spec.divisions.iter().enumerate() {
        if !(1..=1_000_000).contains(&n)
            || (!crystal.periodic()[i] && (n != 1 || spec.half_shift[i]))
        {
            return Err(invalid(
                "kmesh.divisions",
                "axes require 1..=1000000 subdivisions; nonperiodic axes require unshifted singleton sampling",
            ));
        }
        count = count
            .checked_mul(n as usize)
            .ok_or_else(|| invalid("kmesh", "point count overflow"))?;
        offset[i] = u32::from(
            (spec.centering == Centering::MonkhorstPack && n % 2 == 0) ^ spec.half_shift[i],
        );
    }
    let _memory = admit(ctx, count, 128)?;
    let group = validate_group(ctx, crystal, operations, tolerance)?;
    let common = spec
        .divisions
        .iter()
        .fold(1_u64, |d, &n| d / gcd(d, u64::from(n)) * u64::from(n));
    let mut parents: Vec<usize> = (0..count).collect();
    for matrix in group.reciprocal.iter().chain(time_reversal.then_some(&[
        [-1, 0, 0],
        [0, -1, 0],
        [0, 0, -1],
    ])) {
        for index in 0..count {
            ctx.check_cancelled()?;
            let target = mapped(index, spec.divisions, offset, common, *matrix)?;
            let a = root(&mut parents, index);
            let b = root(&mut parents, target);
            parents[a.max(b)] = a.min(b);
        }
    }
    let mut counts = vec![0_usize; count];
    for i in 0..count {
        ctx.check_cancelled()?;
        let r = root(&mut parents, i);
        parents[i] = r;
        counts[r] += 1;
    }
    let mut labels = vec![0_usize; count];
    let mut points = Vec::with_capacity(count);
    for (i, &multiplicity) in counts.iter().enumerate() {
        ctx.check_cancelled()?;
        if multiplicity != 0 {
            labels[i] = points.len();
            let address = address(i, spec.divisions);
            let fractional = std::array::from_fn(|j| {
                f64::from(2 * address[j] + offset[j]) / (2.0 * f64::from(spec.divisions[j]))
            });
            // Rounded weights; exact multiplicities are retained.
            let weight = multiplicity as f64 / count as f64;
            points.push(WeightedPoint {
                fractional,
                multiplicity,
                weight,
            });
        }
    }
    for i in 0..count {
        ctx.check_cancelled()?;
        parents[i] = labels[parents[i]];
    }
    let hash = crystal.content_hash(ctx)?.to_hex();
    Ok(Mesh {
        schema: "kmesh/0.1",
        crystal_hash: hash,
        spec,
        time_reversal,
        tolerance_bohr: tolerance.as_bohr(),
        operations: group.operations,
        points,
        full_to_irreducible: parents,
    })
}

/// Detect native cell-preserving structural symmetries and reduce a regular mesh.
/// The validated operations are retained in the mesh document. No electronic or
/// magnetic symmetry is inferred; time reversal remains an explicit assertion.
///
/// # Errors
/// Propagates detection limits, invalid geometry/group/mesh, memory and cancellation
/// failures. Does not return a mesh reduced by an incomplete detected group.
pub fn build_detected(
    ctx: &Ctx,
    crystal: &Crystal,
    spec: MeshSpec,
    time_reversal: bool,
    tolerance: Length,
    limits: crate::spacegroup::SearchLimits,
) -> Result<Mesh> {
    let detection = crate::spacegroup::detect(ctx, crystal, tolerance, limits)?;
    build(
        ctx,
        crystal,
        spec,
        detection.operations(),
        time_reversal,
        tolerance,
    )
}

fn address(index: usize, n: [u32; 3]) -> [u32; 3] {
    // Each remainder is bounded by its u32 subdivision count.
    [
        u32::try_from(index / (n[1] as usize * n[2] as usize)).expect("first index"),
        u32::try_from(index / n[2] as usize % n[1] as usize).expect("second index"),
        u32::try_from(index % n[2] as usize).expect("third index"),
    ]
}

fn mapped(
    index: usize,
    n: [u32; 3],
    offset: [u32; 3],
    common: u64,
    matrix: [[i64; 3]; 3],
) -> Result<usize> {
    let a = address(index, n);
    let doubled = std::array::from_fn::<_, 3, _>(|i| {
        i128::from(2 * a[i] + offset[i]) * i128::from(common / u64::from(n[i]))
    });
    let mut target = [0_usize; 3];
    for i in 0..3 {
        let numerator: i128 = (0..3).map(|j| i128::from(matrix[i][j]) * doubled[j]).sum();
        let value = numerator.rem_euclid(2 * i128::from(common)) * i128::from(n[i]);
        if value % i128::from(common) != 0 {
            return Err(incompatible());
        }
        let value = value / i128::from(common) - i128::from(offset[i]);
        if value < 0 || value % 2 != 0 {
            return Err(incompatible());
        }
        target[i] = usize::try_from(value / 2).map_err(|_| incompatible())?;
    }
    Ok((target[0] * n[1] as usize + target[1]) * n[2] as usize + target[2])
}
fn incompatible() -> qemicore_common::QError {
    invalid(
        "kmesh.symmetry",
        "a supplied symmetry does not preserve this grid/shift; choose a compatible mesh",
    )
}
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}
fn root(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}
