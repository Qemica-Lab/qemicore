//! Native crystallographic point-group classification of validated operations.
//!
//! Translations are factored out and each distinct integer rotation contributes
//! once. Determinant and trace are invariant under a change of lattice basis.
//! Their operation-type multiplicities distinguish the 32 geometric classes.
//! See Rigault, *Metric tensor and symmetry operations in crystallography*,
//! <https://www.iucr.org/what-we-do/education/pamphlets/metric-tensor-and-symmetry-operations-in-crystallography>.
//! Symbols follow the nonmagnetic column of De Graef's IUCr teaching pamphlet,
//! <https://www.iucr.org/what-we-do/education/pamphlets/teaching-crystallographic-and-magnetic-point-group-symmetry-using>.
//!
//! This classifies the supplied group, not its maximality or a space-group type.
//! An input-cell detection inherits the detector's nonprimitive-cell limitation.
//! No Hall symbol, standard setting, Wyckoff position, magnetic symmetry or
//! primitive-cell transformation is inferred. No external tables are loaded.

use crate::{Crystal, crystal::admit, lattice::invalid, spacegroup::Detection, symmetry};
use qemicore_common::{Result, ctx::Ctx, units::Length};
use serde::Serialize;

/// Version of the exact integer operation-multiplicity classifier.
pub const METHOD: &str = "native-crystallographic-point-group/1";

/// Crystal system of a geometric point-group class, not its Bravais lattice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CrystalSystem {
    /// Classes 1 and -1.
    Triclinic,
    /// Classes 2, m and 2/m.
    Monoclinic,
    /// Classes 222, mm2 and mmm.
    Orthorhombic,
    /// Classes with a principal fourfold axis.
    Tetragonal,
    /// Classes 3, -3, 32, 3m and -3m.
    Trigonal,
    /// Classes with a principal sixfold axis.
    Hexagonal,
    /// Tetrahedral and octahedral classes.
    Cubic,
}

/// Class of the rotational quotient of one validated affine group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PointGroup {
    /// Algorithm identity; this is not a space-group database version.
    pub method: &'static str,
    /// Conventional Hermann–Mauguin class symbol; ASCII '-' denotes a bar.
    /// Oriented variants such as -4m2 share the class label -42m.
    pub symbol: &'static str,
    /// Geometric crystal system, not the lattice system or centering.
    pub crystal_system: CrystalSystem,
    /// Number of distinct rotations, excluding translation multiplicity.
    pub order: u32,
    /// Whether inversion occurs in the rotational quotient.
    pub centrosymmetric: bool,
    /// Whether every quotient operation is proper (determinant +1).
    /// This is a group property, not a chirality claim about a molecule.
    pub preserves_handedness: bool,
    /// Exact counts in the order [1, 2, 3, 4, 6, -1, m, -3, -4, -6].
    pub operation_counts: [u32; 10],
}

/// Classify a complete supplied affine group after native metric/site validation.
///
/// The group may be a proper subgroup of the crystal's symmetry. An empty list
/// means the identity subgroup, as in mesh construction; it does not trigger
/// detection. Duplicate rotations and centering translations count only once.
/// Validation uses the existing cell metric and site-tolerance conventions.
///
/// # Errors
/// Refuses malformed, nonclosed, noncrystallographic or non-site-preserving
/// groups, excessive operation counts, invalid tolerance and memory exhaustion.
/// Cancellation is checked throughout validation and classification.
pub fn classify(
    ctx: &Ctx,
    crystal: &Crystal,
    operations: &[symmetry::Operation],
    tolerance: Length,
) -> Result<PointGroup> {
    ctx.check_cancelled()?;
    if operations.len() > 384 {
        return Err(invalid("point_group.operations", "at most 384 operations"));
    }
    // Covers both validator-owned operation arrays and their temporary copies.
    // The validator separately admits its atom-bijection workspace.
    let _storage = admit(ctx, operations.len().max(1), 512)?;
    let validated = symmetry::validate_group(ctx, crystal, operations, tolerance)?;
    classify_validated(ctx, &validated.operations)
}

/// Classify a completed native input-cell detection without repeating the search.
///
/// Uses constant extra storage and does not revalidate floating-point geometry.
/// The result describes the detected input-cell group, including its limitations.
///
/// # Errors
/// Propagates cancellation and refuses an unrecognized operation signature.
pub fn from_detection(ctx: &Ctx, detection: &Detection) -> Result<PointGroup> {
    classify_validated(ctx, detection.operations())
}

/// Classify an already validated native group without repeating site matching.
pub(crate) fn from_validated(ctx: &Ctx, group: &symmetry::ValidatedGroup) -> Result<PointGroup> {
    classify_validated(ctx, &group.operations)
}

fn classify_validated(ctx: &Ctx, operations: &[symmetry::Operation]) -> Result<PointGroup> {
    ctx.check_cancelled()?;
    let mut counts = [0; 10];
    for (i, operation) in operations.iter().enumerate() {
        ctx.check_cancelled()?;
        if operations[..i]
            .iter()
            .any(|previous| previous.rotation == operation.rotation)
        {
            continue;
        }
        counts[operation_type(operation.rotation)?] += 1;
    }
    let &(symbol, crystal_system, _) = CLASSES
        .iter()
        .find(|(_, _, signature)| *signature == counts)
        .ok_or_else(|| {
            invalid(
                "point_group.operations",
                &format!("unrecognized crystallographic operation counts: {counts:?}"),
            )
        })?;
    ctx.check_cancelled()?;
    Ok(PointGroup {
        method: METHOD,
        symbol,
        crystal_system,
        order: counts.iter().sum(),
        centrosymmetric: counts[5] == 1,
        preserves_handedness: counts[5..].iter().all(|&count| count == 0),
        operation_counts: counts,
    })
}

fn operation_type(rotation: [[i32; 3]; 3]) -> Result<usize> {
    // Input was validated with |entry| <= 1024: i64 determinants cannot overflow.
    let r = rotation.map(|row| row.map(i64::from));
    let determinant = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    let trace = r[0][0] + r[1][1] + r[2][2];
    // Proper trace = 1 + 2 cos(angle); rotoinversion negates this trace.
    match (determinant, trace) {
        (1, 3) => Ok(0),
        (1, -1) => Ok(1),
        (1, 0) => Ok(2),
        (1, 1) => Ok(3),
        (1, 2) => Ok(4),
        (-1, -3) => Ok(5),
        (-1, 1) => Ok(6),
        (-1, 0) => Ok(7),
        (-1, -1) => Ok(8),
        (-1, -2) => Ok(9),
        _ => Err(invalid(
            "point_group.rotation",
            "noncrystallographic determinant/trace",
        )),
    }
}

// Multiplicities derived from the finite cyclic, dihedral and cubic groups.
// Tests independently close integer generator sets for all 32 classes, check
// every count by powers/inversion, and conjugate into sheared lattice bases.
use CrystalSystem::{Cubic, Hexagonal, Monoclinic, Orthorhombic, Tetragonal, Triclinic, Trigonal};
const CLASSES: [(&str, CrystalSystem, [u32; 10]); 32] = [
    ("1", Triclinic, [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    ("-1", Triclinic, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0]),
    ("2", Monoclinic, [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
    ("m", Monoclinic, [1, 0, 0, 0, 0, 0, 1, 0, 0, 0]),
    ("2/m", Monoclinic, [1, 1, 0, 0, 0, 1, 1, 0, 0, 0]),
    ("222", Orthorhombic, [1, 3, 0, 0, 0, 0, 0, 0, 0, 0]),
    ("mm2", Orthorhombic, [1, 1, 0, 0, 0, 0, 2, 0, 0, 0]),
    ("mmm", Orthorhombic, [1, 3, 0, 0, 0, 1, 3, 0, 0, 0]),
    ("4", Tetragonal, [1, 1, 0, 2, 0, 0, 0, 0, 0, 0]),
    ("-4", Tetragonal, [1, 1, 0, 0, 0, 0, 0, 0, 2, 0]),
    ("4/m", Tetragonal, [1, 1, 0, 2, 0, 1, 1, 0, 2, 0]),
    ("422", Tetragonal, [1, 5, 0, 2, 0, 0, 0, 0, 0, 0]),
    ("4mm", Tetragonal, [1, 1, 0, 2, 0, 0, 4, 0, 0, 0]),
    ("-42m", Tetragonal, [1, 3, 0, 0, 0, 0, 2, 0, 2, 0]),
    ("4/mmm", Tetragonal, [1, 5, 0, 2, 0, 1, 5, 0, 2, 0]),
    ("3", Trigonal, [1, 0, 2, 0, 0, 0, 0, 0, 0, 0]),
    ("-3", Trigonal, [1, 0, 2, 0, 0, 1, 0, 2, 0, 0]),
    ("32", Trigonal, [1, 3, 2, 0, 0, 0, 0, 0, 0, 0]),
    ("3m", Trigonal, [1, 0, 2, 0, 0, 0, 3, 0, 0, 0]),
    ("-3m", Trigonal, [1, 3, 2, 0, 0, 1, 3, 2, 0, 0]),
    ("6", Hexagonal, [1, 1, 2, 0, 2, 0, 0, 0, 0, 0]),
    ("-6", Hexagonal, [1, 0, 2, 0, 0, 0, 1, 0, 0, 2]),
    ("6/m", Hexagonal, [1, 1, 2, 0, 2, 1, 1, 2, 0, 2]),
    ("622", Hexagonal, [1, 7, 2, 0, 2, 0, 0, 0, 0, 0]),
    ("6mm", Hexagonal, [1, 1, 2, 0, 2, 0, 6, 0, 0, 0]),
    ("-6m2", Hexagonal, [1, 3, 2, 0, 0, 0, 4, 0, 0, 2]),
    ("6/mmm", Hexagonal, [1, 7, 2, 0, 2, 1, 7, 2, 0, 2]),
    ("23", Cubic, [1, 3, 8, 0, 0, 0, 0, 0, 0, 0]),
    ("m-3", Cubic, [1, 3, 8, 0, 0, 1, 3, 8, 0, 0]),
    ("432", Cubic, [1, 9, 8, 6, 0, 0, 0, 0, 0, 0]),
    ("-43m", Cubic, [1, 3, 8, 0, 0, 0, 6, 0, 6, 0]),
    ("m-3m", Cubic, [1, 9, 8, 6, 0, 1, 9, 8, 6, 0]),
];
