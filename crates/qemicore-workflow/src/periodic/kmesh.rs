//! Regular reciprocal-mesh diagnostic adapter. Geometry only: the mesh is
//! reduced by the structural group of the calculation cell, nothing is sampled
//! on it, and the Ewald cell, charges and energy are never touched.
use super::invalid;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        cell::{
            CellKmeshPoint, CellKmeshResult, CellKmeshSpec, CellSpec, CellSymmetryWork,
            KmeshCentering,
        },
        job::JobSpec,
    },
};
use qemicore_pbc::{
    Crystal,
    ewald::Boundary,
    kpoints::{self, Centering, MeshSpec},
    spacegroup,
};

/// Workflow convention: detected structural operations of the input cell.
pub const METHOD: &str = "native-periodic-kmesh-diagnostics/1";
/// Schema of the native mesh document identified by the result's `mesh_hash`.
pub const MESH_SCHEMA: &str = "kmesh/0.1";
/// Largest unreduced mesh a job may request (64 cubed).
pub const MAX_FULL_POINTS: u64 = 262_144;
/// Largest unreduced mesh whose full-to-irreducible map is stored in the
/// result (16 cubed). Larger maps are covered by the mesh hash only.
pub const FULL_MAP_LIMIT: u64 = 4096;
/// Largest admitted `|a_open . a_p| / (|a_open| |a_p|)` between the open vector
/// of a slab and each periodic vector, two orders below the native detector's
/// relative metric tolerance.
pub const OPEN_VECTOR_RELATIVE_TOLERANCE: f64 = 1e-12;
/// Refusal of `cell.kmesh` on a wire or isolated cell.
pub const NEEDS_PLANE: &str = "a k mesh requires three periodic axes, or exactly two with the open lattice vector perpendicular to both periodic vectors; wire and isolated cells are refused";
/// Refusal of a subdivided or shifted open axis.
pub const OPEN_AXIS_SAMPLING: &str = "an open axis takes exactly one subdivision and no half shift";
/// Refusal of a slab whose open lattice vector is tilted out of the plane normal.
pub const SLAB_NEEDS_NORMAL_OPEN_VECTOR: &str = "a slab k mesh requires the open lattice vector perpendicular to both periodic vectors (relative 1e-12): the native search admits only integer matrices in the supplied basis, so a tilted open vector hides in-plane operations and the reduction would follow a vector no slab quantity depends on";
/// Refusal of `cell.kmesh` on a supplied-density population job.
pub const REFUSED_FOR_BADER: &str =
    "PERIODIC-BADER refuses the k-mesh diagnostic; request it on an EWALD job";

// Workflow storage per full-mesh point: the caller-owned native mesh (one map
// entry and at most one representative) plus the typed result copy.
const RETAINED_PER_POINT: u64 = 256;
// The stored map prefix and fixed result fields.
const RETAINED_FIXED: u64 = 65_536;
// Native reservations per full-mesh point: 128 during orbit construction and
// 2048 while the mesh document is hashed; 64 for the unreserved owned mesh.
const SCRATCH_PER_POINT: u64 = 128 + 2048 + 64;

fn full_points(divisions: [u32; 3]) -> Option<u64> {
    divisions
        .iter()
        .try_fold(1_u64, |n, &d| n.checked_mul(u64::from(d)))
}

/// Structural checks that need no geometry. They run during job resolution, so
/// plan, run, cache lookup and the job identity refuse the same requests.
fn validate(settings: CellKmeshSpec, periodic: [bool; 3]) -> Result<()> {
    // Bulk and slab only. The point-charge sum also implements a wire, for
    // which no mesh is defined here.
    if !matches!(
        qemicore_pbc::ewald::boundary(periodic),
        Ok(Boundary::Bulk | Boundary::Slab)
    ) {
        return Err(invalid("cell.kmesh", NEEDS_PLANE));
    }
    if !settings.tolerance_bohr.as_bohr().is_finite()
        || settings.tolerance_bohr.as_bohr() <= 0.
        || settings.max_vector_trials == 0
        || settings.max_rotation_trials == 0
        || settings.max_site_tests == 0
    {
        return Err(invalid(
            "cell.kmesh",
            "positive finite tolerance and positive explicit search ceilings are required",
        ));
    }
    if settings.divisions.contains(&0)
        || full_points(settings.divisions).is_none_or(|n| n > MAX_FULL_POINTS)
    {
        return Err(invalid(
            "cell.kmesh.divisions",
            "each axis requires at least one subdivision and the full mesh is limited to 262144 points",
        ));
    }
    for (axis, open) in periodic.iter().map(|flag| !flag).enumerate() {
        if open && (settings.divisions[axis] != 1 || settings.half_shift[axis]) {
            return Err(invalid("cell.kmesh.divisions", OPEN_AXIS_SAMPLING));
        }
    }
    Ok(())
}

/// Resolution of the optional block: the supplied-density method refuses it,
/// and every other job validates it against the requested periodicity.
pub(super) fn validate_request(cell: &CellSpec, populations: bool) -> Result<()> {
    let Some(settings) = cell.kmesh else {
        return Ok(());
    };
    if populations {
        return Err(invalid("cell.kmesh", REFUSED_FOR_BADER));
    }
    validate(settings, cell.periodic)
}

/// One spelling per point set, applied when the job is resolved. The native
/// offset of an axis is a half grid step exactly when `(Monkhorst-Pack and an
/// even count) != half_shift`, so several centering/shift pairs name the same
/// mesh: an odd Monkhorst-Pack mesh is the Gamma-centred one, and an even
/// Monkhorst-Pack mesh with every half shift set is unshifted. The resolved
/// request is Gamma without shifts when no axis is offset, Monkhorst-Pack
/// without shifts when exactly the even axes are, and otherwise Gamma with the
/// offsets as explicit half shifts. Job identity, the cache key, the native
/// mesh document and the reported settings therefore never depend on which
/// equivalent spelling was written.
pub(super) fn canonical(mut settings: CellKmeshSpec) -> CellKmeshSpec {
    let even = settings.divisions.map(|n| n % 2 == 0);
    let monkhorst_pack = settings.centering == KmeshCentering::MonkhorstPack;
    let offset: [bool; 3] =
        std::array::from_fn(|axis| (monkhorst_pack && even[axis]) ^ settings.half_shift[axis]);
    (settings.centering, settings.half_shift) = if offset == [false; 3] {
        (KmeshCentering::Gamma, [false; 3])
    } else if offset == even {
        (KmeshCentering::MonkhorstPack, [false; 3])
    } else {
        (KmeshCentering::Gamma, offset)
    };
    settings
}

// A slab group is well defined by the native search only when the open vector
// carries no in-plane part: an operation must then map it to plus or minus
// itself, which is an integer matrix in the supplied basis for every in-plane
// isometry. With a tilted open vector the same sheet reports fewer operations.
fn check(crystal: &Crystal, settings: CellKmeshSpec) -> Result<()> {
    let periodic = crystal.periodic();
    validate(settings, periodic)?;
    let vectors = crystal.lattice().vectors_bohr();
    for open in (0..3).filter(|&axis| !periodic[axis]) {
        for in_plane in (0..3).filter(|&axis| periodic[axis]) {
            let overlap = dot(vectors[open], vectors[in_plane]).abs();
            let scale = norm(vectors[open]) * norm(vectors[in_plane]);
            if !overlap.is_finite() || overlap > OPEN_VECTOR_RELATIVE_TOLERANCE * scale {
                return Err(invalid("cell.kmesh", SLAB_NEEDS_NORMAL_OPEN_VECTOR));
            }
        }
    }
    Ok(())
}

/// Planning admission: the periodicity checks above, then the requested mesh
/// under the identity alone, which exercises the native subdivision, shift and
/// unique-image tolerance guards. The symmetry search is not run here, so a
/// mesh the detected group does not preserve is refused only by the run.
pub(super) fn validate_geometry(
    ctx: &Ctx,
    crystal: &Crystal,
    settings: Option<CellKmeshSpec>,
) -> Result<()> {
    if let Some(settings) = settings {
        check(crystal, settings)?;
        kpoints::build(
            ctx,
            crystal,
            native(settings),
            &[],
            false,
            settings.tolerance_bohr,
        )?;
    }
    Ok(())
}

fn native(settings: CellKmeshSpec) -> MeshSpec {
    MeshSpec {
        divisions: settings.divisions,
        centering: match settings.centering {
            KmeshCentering::Gamma => Centering::Gamma,
            KmeshCentering::MonkhorstPack => Centering::MonkhorstPack,
        },
        half_shift: settings.half_shift,
    }
}

// A request that resolution refuses reserves nothing, so the caller sees the
// named refusal instead of an admission failure sized by the refused mesh.
fn admitted(spec: &JobSpec) -> Option<(CellKmeshSpec, u64, u64)> {
    let cell = spec.cell.as_ref()?;
    let settings = cell.kmesh?;
    validate(settings, cell.periodic).ok()?;
    Some((
        settings,
        full_points(settings.divisions)?,
        cell.charges_e.len() as u64,
    ))
}

pub(super) fn retained_bytes(spec: &JobSpec) -> u64 {
    admitted(spec).map_or(0, |(_, points, _)| {
        points
            .saturating_mul(RETAINED_PER_POINT)
            .saturating_add(RETAINED_FIXED)
    })
}

pub(super) fn scratch_bytes(spec: &JobSpec) -> u64 {
    // The search reserves trials*64, n*128, fixed group storage and n*n+n*128
    // matching scratch; crystal hashing admits n*2048; each with a 4096-byte
    // allowance. Mesh construction and hashing follow per point as above, and
    // hashing also charges 2048 per operation of at most 384. The phases are
    // sequential, so their sum is a ceiling rather than a forecast. Charge/site
    // equality is checked before analysis. Saturation refuses impossible
    // requests through normal admission, never wraps a large ceiling.
    admitted(spec).map_or(0, |(settings, points, n)| {
        settings
            .max_vector_trials
            .saturating_mul(64)
            .saturating_add(n.saturating_mul(n))
            .saturating_add(n.saturating_mul(8192))
            .saturating_add(points.saturating_mul(SCRATCH_PER_POINT))
            .saturating_add(384 * 2048)
            .saturating_add(2_097_152)
    })
}

/// Detect the structural operations of the calculation cell and reduce the
/// requested mesh by them: the two native steps `kpoints::build_detected`
/// composes, kept apart here so that the operation and search counts reach the
/// result. No mesh reduced by an incomplete search is returned.
pub(super) fn analyze(
    ctx: &Ctx,
    crystal: &Crystal,
    settings: Option<CellKmeshSpec>,
) -> Result<Option<CellKmeshResult>> {
    let Some(settings) = settings else {
        return Ok(None);
    };
    check(crystal, settings)?;
    let detection = spacegroup::detect(
        ctx,
        crystal,
        settings.tolerance_bohr,
        spacegroup::SearchLimits {
            vector_trials: settings.max_vector_trials,
            rotation_trials: settings.max_rotation_trials,
            site_tests: settings.max_site_tests,
        },
    )?;
    let mesh = kpoints::build(
        ctx,
        crystal,
        native(settings),
        detection.operations(),
        settings.time_reversal,
        settings.tolerance_bohr,
    )?;
    let map = mesh.full_to_irreducible();
    let full = map.len() as u64;
    let result = CellKmeshResult {
        method: METHOD.into(),
        mesh_schema: MESH_SCHEMA.into(),
        settings: settings.into(),
        input_crystal_hash: crystal.content_hash(ctx)?.to_string(),
        mesh_hash: mesh.content_hash(ctx)?.to_string(),
        full_points: full,
        operations: detection.operations().len() as u64,
        points: mesh
            .points()
            .iter()
            .map(|point| CellKmeshPoint {
                fractional: point.fractional,
                multiplicity: point.multiplicity as u64,
                weight: point.weight,
            })
            .collect(),
        full_to_irreducible_limit: FULL_MAP_LIMIT,
        full_to_irreducible: (full <= FULL_MAP_LIMIT)
            .then(|| map.iter().map(|&index| index as u64).collect()),
        work: CellSymmetryWork {
            vector_trials: detection.vector_trials(),
            rotation_trials: detection.rotation_trials(),
            site_tests: detection.site_tests(),
        },
    };
    ctx.check_cancelled()?;
    Ok(Some(result))
}

/// What this build offers under `cell.kmesh`, for the capabilities document.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "cell.kmesh", "result": "cell.kmesh",
        "method": METHOD, "mesh_schema": MESH_SCHEMA,
        "methods": ["EWALD"],
        "requires": ["divisions", "centering", "time_reversal", "tolerance_bohr", "max_vector_trials", "max_rotation_trials", "max_site_tests"],
        "optional": ["half_shift"],
        "centerings": ["gamma", "monkhorst_pack"],
        "equivalent_spellings": "resolved to one identity: an axis is offset by half a grid step exactly when (monkhorst_pack and an even count) differs from its half_shift; the resolved request is gamma without shifts when no axis is offset, monkhorst_pack without shifts when exactly the even axes are, otherwise gamma with the offsets as half shifts; run id, cache key, mesh_hash and the reported settings use that spelling",
        "max_full_points": MAX_FULL_POINTS,
        "full_to_irreducible_limit": FULL_MAP_LIMIT,
        "full_to_irreducible": "stored up to the limit; above it the map is covered by mesh_hash only",
        "points": "every irreducible representative is stored without a cap; an unreduced mesh of max_full_points writes about 50 MB of result JSON and the report embeds the same payload",
        "reduction": "operations found by the native cell-preserving search in the calculation-cell basis, plus k -> -k only when time_reversal asserts it; a nonprimitive input lattice can hide rotations",
        "incompatible_meshes": "a mesh or shift the detected group does not preserve is refused by the run, never reduced by a smaller group; an even Monkhorst-Pack mesh on a face-centred cubic primitive cell is one",
        "boundaries": [
            {"boundary": Boundary::Bulk.as_str(), "periodic_axes": 3},
            {"boundary": Boundary::Slab.as_str(), "periodic_axes": 2,
                "divisions": "one unshifted subdivision on the open axis",
                "open_vector": "perpendicular to both periodic vectors",
                "open_vector_relative_tolerance": OPEN_VECTOR_RELATIVE_TOLERANCE}
        ],
        "refusals": {
            "wire_or_isolated": NEEDS_PLANE,
            "open_axis_sampling": OPEN_AXIS_SAMPLING,
            "tilted_slab": SLAB_NEEDS_NORMAL_OPEN_VECTOR,
            "supplied_density_job": REFUSED_FOR_BADER
        },
        "refused_at": "periodicity, subdivision and control refusals at job resolution; the tilted-slab refusal once the cell is read, by plan, run and cache lookup",
        "scope": "geometry only; no electronic calculation samples these points; Ewald cell, charges, energy, forces and stress unchanged",
        "planning": "builds the requested mesh under the identity and reserves the search ceiling, quadratic site workspace and per-point mesh storage; the symmetry search and the mesh-compatibility check are left to the run",
        "cache": "the mesh is recomputed and compared before reuse",
        "electronic_sampling": false, "k_paths": false, "generalized_shifts": false,
        "convergence_certified": false, "magnetic_symmetry": false,
        "external_resources_required": false
    })
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}
fn norm(v: [f64; 3]) -> f64 {
    v.iter().fold(0.0_f64, |n, x| n.hypot(*x))
}
