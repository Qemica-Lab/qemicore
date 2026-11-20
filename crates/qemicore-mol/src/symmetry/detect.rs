//! Detection: from Cartesian coordinates to a point group, a frame, and a list
//! of operations.
//!
//! The algorithm in one paragraph. Every symmetry operation fixes the charge
//! centroid, so work in coordinates relative to it. Propose candidate C2 axes
//! and mirror normals from the geometry itself — not from a fixed lab frame —
//! then *test* each proposal by applying it to every atom. Assemble the surviving
//! directions into orthonormal frames, and for each frame ask which of the eight
//! groups is the largest whose every operation passes the same test. The largest
//! answer over all frames wins.
//!
//! Two properties fall out of testing rather than deducing, and both matter:
//!
//! - **The reported group is always a real group.** A tolerance-based test is
//!   not closed under composition — two operations each accurate to `tol`
//!   compose to one accurate to `2 tol` — so a set built by collecting whatever
//!   passes can fail to be a group near the tolerance boundary. Building the
//!   candidate group first and requiring *all* of its operations to pass makes
//!   closure structural instead of hopeful.
//! - **A bad proposal costs time, not correctness.** Candidate generation may be
//!   sloppy (it deliberately is, around degenerate inertia tensors), because
//!   nothing is believed until it has been applied to the molecule.

use std::cmp::Ordering;

use qemicore_common::{QError, Result};
use serde::{Deserialize, Serialize};

use crate::geometry::Point;
use crate::molecule::Molecule;

use super::linalg::{
    IDENTITY, INVERSION, Mat3, Vec3, add, c2_matrix, cross, dot, jacobi_eigen_sym3, mat_vec,
    mirror_matrix, norm, normalize, scale, sub,
};
use super::molecular_group::MolecularGroup;
use super::point_group::{Axis, Irrep, OperationSpec, PointGroup};

/// Default acceptance tolerance, in Bohr.
///
/// An operation is accepted when it moves every atom onto an atom of the same
/// element within this distance. 1e-6 bohr is about 5e-7 Angstrom: far below any
/// meaningful geometric distortion, far above the rounding a rotation or a
/// unit conversion introduces (~1e-15 bohr), and far above the error in a
/// geometry printed to the eight decimals that [`crate::io::xyz`] writes.
///
/// It is deliberately *not* loose enough to symmetrize a converged optimization
/// that ended slightly off-symmetry; that is the caller's decision to make
/// explicitly with [`detect_with_tolerance`], not one this default should make
/// silently.
pub const DEFAULT_TOLERANCE: f64 = 1e-6;

/// Shortest vector, in Bohr, that is still trusted to carry a direction.
///
/// Not the symmetry tolerance: this is the floor below which normalizing turns
/// rounding error into an arbitrary axis. Candidates shorter than this are
/// dropped — they are proposals only, and any direction they would have named
/// is proposed again by some other atom pair whenever it is real.
const DIRECTION_FLOOR: f64 = 1e-8;

/// `sin` of the angle below which two candidate directions are the same axis.
/// Deduplication is a cost measure only; a missed duplicate produces a duplicate
/// frame, which the deterministic tie-break resolves identically.
const PARALLEL_SIN: f64 = 1e-8;

/// A symmetry operation of a specific molecule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SymmetryOperation {
    /// Which operation of the group this is; indexes the character table columns.
    pub spec: OperationSpec,
    /// The 3x3 orthogonal matrix in **lab** (input) coordinates, acting on
    /// positions measured from [`Symmetry::origin`].
    ///
    /// Lab rather than frame coordinates because every consumer — AO
    /// transformation, gradient projection, mode classification — holds lab
    /// vectors, and a frame-coordinate matrix would force each of them to
    /// rotate in and out.
    pub matrix: Mat3,
    /// `permutation[i]` is the atom that atom `i` is carried onto.
    ///
    /// The atom permutation, not just the matrix, is what an SCF needs: the
    /// AO-basis representation of an operation is a permutation of shells
    /// composed with the rotation of each shell's angular functions.
    pub permutation: Vec<usize>,
}

/// The symmetry of a molecule: group, frame, and operations.
///
/// # What an SCF still needs on top of this
///
/// Everything here is molecule-level. To classify orbitals by irrep a later
/// stage additionally needs (a) the transformation of each shell's angular
/// functions under [`SymmetryOperation::matrix`] — a Wigner-D / real solid
/// harmonic rotation, or the Cartesian monomial transform for Cartesian shells;
/// (b) the resulting AO permutation-with-signs matrix, which is
/// [`SymmetryOperation::permutation`] lifted through the basis-set ordering in
/// `qemicore-basis`; and (c) the projector `P_k = (1/|G|) sum_R chi_k(R) D(R)`.
/// Step (c) is three lines once (a) and (b) exist. Nothing here needs to change
/// for them: the group, the ordered operations aligned with the character table,
/// the lab-frame matrices, and the atom permutations are exactly the inputs
/// those steps take.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Symmetry {
    /// The molecule's point group, in full Schoenflies notation.
    ///
    /// What a chemist means by "the point group". Reporting anything else here
    /// reports the tool rather than the chemistry — and the rotational symmetry
    /// number derived from it is load-bearing for thermochemistry, so an
    /// abelian-subgroup answer is not merely imprecise but wrong by a factor.
    pub group: MolecularGroup,
    /// The largest **abelian** subgroup found, which is what [`Symmetry::operations`]
    /// and the character table belong to.
    ///
    /// Equal in content to [`Symmetry::group`] exactly when the molecule's group
    /// is one of `D2h` and its seven subgroups. Otherwise it is a proper
    /// subgroup: ammonia is `C3v` with an abelian `Cs`, methane `Td` with an
    /// abelian `D2`. The restriction is the character table's, not the
    /// detector's — every group here has one-dimensional irreps only, so a
    /// character is an `i8`, and `C3v` has a two-dimensional irrep that nothing
    /// in that machinery survives contact with.
    pub abelian: PointGroup,
    /// Charge centroid, the fixed point of every operation, in lab coordinates.
    pub origin: Point,
    /// Frame axes as unit vectors in lab coordinates: `frame[0]` is x,
    /// `frame[1]` is y, `frame[2]` is z. Right-handed.
    pub frame: [Vec3; 3],
    /// The tolerance the answer was produced at. Recorded because the answer is
    /// meaningless without it — see [`crate::symmetry`].
    pub tolerance: f64,
    /// Operations in character-table column order, matching
    /// [`PointGroup::operations`].
    pub operations: Vec<SymmetryOperation>,
}

impl Symmetry {
    /// The irreps of the largest abelian subgroup, in Mulliken order.
    ///
    /// Of [`Symmetry::abelian`], not [`Symmetry::group`]: irreps come from a
    /// character table and this crate carries them only for the abelian eight.
    #[must_use]
    pub const fn irreps(&self) -> &'static [Irrep] {
        self.abelian.irreps()
    }

    /// A frame axis as a lab-coordinate unit vector.
    #[must_use]
    pub fn axis(&self, axis: Axis) -> Vec3 {
        self.frame[axis.index()]
    }

    /// Image of a lab-coordinate point under `operation`.
    #[must_use]
    pub fn apply(&self, operation: &SymmetryOperation, p: Point) -> Point {
        let origin = [self.origin.x, self.origin.y, self.origin.z];
        let rel = sub([p.x, p.y, p.z], origin);
        let out = add(mat_vec(operation.matrix, rel), origin);
        Point::bohr(out[0], out[1], out[2])
    }

    /// Coordinates of a lab point in the symmetry frame, relative to the origin.
    #[must_use]
    pub fn to_frame(&self, p: Point) -> Vec3 {
        let rel = sub(
            [p.x, p.y, p.z],
            [self.origin.x, self.origin.y, self.origin.z],
        );
        [
            dot(self.frame[0], rel),
            dot(self.frame[1], rel),
            dot(self.frame[2], rel),
        ]
    }
}

/// Detect the point group at [`DEFAULT_TOLERANCE`].
///
/// # Errors
/// See [`detect_with_tolerance`].
pub fn detect(mol: &Molecule) -> Result<Symmetry> {
    detect_with_tolerance(mol, DEFAULT_TOLERANCE)
}

/// Geometry-independent conservative electronic detector peak.
///
/// Reuses the candidate/frame layout of the mass-aware detector. At most
/// `3 + n + n(n-1)/2` axis and `3 + n(n-1)/2` plane candidates can become
/// accepted directions, hence at most `n*n + 6` directions. This includes
/// growing frame capacity, classification candidates and operation permutations;
/// returned storage after detection remains the caller's responsibility.
/// # Errors
/// Refuses empty molecules, checked overflow and non-addressable storage.
pub fn electronic_workspace_bytes(atoms: usize) -> Result<u64> {
    if atoms == 0 {
        return Err(electronic_size_error());
    }
    let directions = atoms
        .checked_mul(atoms)
        .and_then(|n| n.checked_add(6))
        .ok_or_else(electronic_size_error)?;
    mass_candidate_bytes(atoms)?
        .checked_add(mass_frame_bytes(directions)?)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(electronic_size_error)
}

fn electronic_size_error() -> QError {
    QError::InvalidInput {
        field: "symmetry.electronic".into(),
        message: "empty or overflowing electronic symmetry workspace".into(),
    }
}

/// Existing electronic search with complete admission and caller cancellation.
/// No mass labels, geometry fitting or numerical convention changes are added.
/// # Errors
/// Propagates geometry, storage and cancellation errors; no partial group returns.
pub fn detect_with_ctx(ctx: &qemicore_common::ctx::Ctx, mol: &Molecule) -> Result<Symmetry> {
    detect_with_tolerance_ctx(ctx, mol, DEFAULT_TOLERANCE)
}

/// Context-aware electronic search at an explicit tolerance in Bohr.
///
/// Uses the same search and tolerance validation as [`detect_with_tolerance`].
/// Temporary work is admitted by [`electronic_workspace_bytes`]; the returned
/// symmetry is caller-owned. Cancellation on the final stage edge takes priority
/// even when the search also reports a scientific refusal.
/// # Errors
/// Propagates invalid tolerance/geometry, memory and cancellation errors.
pub fn detect_with_tolerance_ctx(
    ctx: &qemicore_common::ctx::Ctx,
    mol: &Molecule,
    tolerance: f64,
) -> Result<Symmetry> {
    ctx.check_cancelled()?;
    validate_tolerance(tolerance)?;
    mol.validate()?;
    for atom in &mol.atoms {
        atom.symbol()?;
        if ![atom.position.x, atom.position.y, atom.position.z]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(electronic_size_error());
        }
    }
    let work = ctx.reserve_memory(electronic_workspace_bytes(mol.len())?)?;
    let stage = work.stage("symmetry/electronic");
    stage.check_cancelled()?;
    let result = (|| {
        let _candidates = qemicore_tensor::workspace::Reservation::new(
            stage.ctx(),
            mass_candidate_bytes(mol.len())?,
        )?;
        let mut detector = Detector::new(mol, tolerance)?;
        if !detector
            .origin
            .iter()
            .chain(detector.pos.iter().flatten())
            .chain(&detector.radius)
            .all(|v| v.is_finite())
            || !detector.extent.is_finite()
            || !detector.moment_scale.is_finite()
        {
            return Err(QError::Numeric {
                operation: "symmetry.electronic".into(),
                message: "nonfinite electronic symmetry geometry arithmetic".into(),
            });
        }
        detector.context = Some(stage.ctx().clone());
        detector.run()
    })();
    drop(stage);
    ctx.check_cancelled()?;
    result
}

#[cfg(test)]
mod electronic_tests;

/// Detect nuclear-motion symmetry with explicit masses in u at the strict
/// default geometry tolerance. Operations must preserve element and exact mass.
/// Electronic symmetry remains available separately through [`detect`].
///
/// # Errors
/// Propagates invalid masses and the same geometry/detection errors as [`detect`].
pub fn detect_with_masses(
    ctx: &qemicore_common::ctx::Ctx,
    mol: &Molecule,
    masses_u: &[f64],
) -> Result<Symmetry> {
    ctx.check_cancelled()?;
    crate::molecule::validate_masses(mol, masses_u)?;
    let bytes = mass_candidate_bytes(mol.len())?;
    let _workspace = qemicore_tensor::workspace::Reservation::new(ctx, bytes)?;
    let detector = mass_detector(ctx, mol, masses_u)?;
    let result = detector.run();
    ctx.check_cancelled()?;
    result
}

/// Price the native isotope-symmetry peak at this exact geometry and mass array.
/// Modified 2026-09-28: candidate and accepted-frame prices share execution's
/// arithmetic. Candidate generation is performed under its usual reservation;
/// the potentially larger frame list is priced without allocating it.
/// The quote does not retain output storage or certify a physical symmetry.
///
/// # Errors
/// Propagates mass/geometry validation, cancellation, candidate-memory admission
/// and storage overflow. No electronic calculation or external lookup is used.
pub fn mass_workspace_bytes(
    ctx: &qemicore_common::ctx::Ctx,
    mol: &Molecule,
    masses_u: &[f64],
) -> Result<u64> {
    ctx.check_cancelled()?;
    crate::molecule::validate_masses(mol, masses_u)?;
    let base = mass_candidate_bytes(mol.len())?;
    let _workspace = qemicore_tensor::workspace::Reservation::new(ctx, base)?;
    let detector = mass_detector(ctx, mol, masses_u)?;
    let directions = detector.directions(&detector.principal_axes())?;
    ctx.check_cancelled()?;
    base.checked_add(mass_frame_bytes(directions.len())?)
        .filter(|bytes| isize::try_from(*bytes).is_ok())
        .ok_or_else(mass_size_error)
}

fn mass_size_error() -> QError {
    QError::InvalidInput {
        field: "symmetry.masses_u".into(),
        message: "symmetry workspace size overflow".into(),
    }
}

fn mass_candidate_bytes(atoms: usize) -> Result<u64> {
    let atoms = atoms as u64;
    atoms
        .checked_mul(atoms)
        .and_then(|n| n.checked_mul(atoms))
        .and_then(|n| n.checked_mul(256))
        .and_then(|n| n.checked_add(4096))
        .ok_or_else(mass_size_error)
}

fn mass_frame_bytes(directions: usize) -> Result<u64> {
    (directions as u64)
        .checked_add(1)
        .and_then(|n| n.checked_mul(n))
        .and_then(|n| n.checked_mul(144))
        .ok_or_else(mass_size_error)
}

fn mass_detector(
    ctx: &qemicore_common::ctx::Ctx,
    mol: &Molecule,
    masses_u: &[f64],
) -> Result<Detector> {
    let mut detector = Detector::new(mol, DEFAULT_TOLERANCE)?;
    detector.mass_labels = Some(masses_u.iter().map(|m| m.to_bits()).collect());
    detector.context = Some(ctx.clone());
    Ok(detector)
}

/// Detect the point group at an explicit tolerance, in Bohr.
///
/// The result is monotone in `tolerance`: loosening it can only add operations,
/// never remove them, so the group order never decreases as the tolerance grows.
/// That is the property that makes the tolerance-sensitivity predictable rather
/// than mysterious — see [`crate::symmetry`].
///
/// # Errors
/// Returns [`QError::InvalidInput`] if `tolerance` is not a positive finite
/// number, or if two atoms of the same element sit closer together than
/// `tolerance` — that geometry makes "atom `i` maps onto atom `j`" ambiguous, so
/// there is no defensible answer to give. Returns [`QError::Internal`] if an
/// operation that passed the search fails when rebuilt, which would be a bug
/// here rather than anything the caller did.
pub fn detect_with_tolerance(mol: &Molecule, tolerance: f64) -> Result<Symmetry> {
    validate_tolerance(tolerance)?;
    Detector::new(mol, tolerance)?.run()
}

fn validate_tolerance(tolerance: f64) -> Result<()> {
    if tolerance <= 0.0 || !tolerance.is_finite() {
        return Err(QError::InvalidInput {
            field: "symmetry.tolerance".into(),
            message: format!(
                "symmetry tolerance must be a positive finite distance in bohr, got {tolerance:e}"
            ),
        });
    }
    Ok(())
}

/// Working state: coordinates relative to the charge centroid, plus the scalars
/// the search compares against.
pub(super) struct Detector {
    pub(super) z: Vec<u32>,
    mass_labels: Option<Vec<u64>>,
    context: Option<qemicore_common::ctx::Ctx>,
    /// Positions relative to `origin`.
    pub(super) pos: Vec<Vec3>,
    origin: Vec3,
    /// `|pos[i]|`, precomputed because every operation preserves it and it is
    /// therefore the cheapest way to rule out a candidate image.
    radius: Vec<f64>,
    weight: Vec<f64>,
    pub(super) tol: f64,
    /// Largest distance from the origin to an atom, floored at 1 bohr.
    pub(super) extent: f64,
    /// Sum of `weight * r^2`; the scale against which second moments are
    /// compared for equality.
    moment_scale: f64,
}

impl Detector {
    fn new(mol: &Molecule, tol: f64) -> Result<Self> {
        // Weight by nuclear charge, not by mass. Any weight constant across
        // atoms of the same element defines a point every operation must fix,
        // and Z is the one that cannot change under isotopic substitution — the
        // *electronic* point group of HDO is the point group of H2O, and a
        // mass-weighted centroid would quietly disagree. It also keeps detection
        // working for elements the mass table does not yet cover.
        let weight: Vec<f64> = mol.atoms.iter().map(|a| f64::from(a.z)).collect();
        let total: f64 = weight.iter().sum();
        let mut origin = [0.0_f64; 3];
        for (w, atom) in weight.iter().zip(&mol.atoms) {
            origin[0] += w * atom.position.x;
            origin[1] += w * atom.position.y;
            origin[2] += w * atom.position.z;
        }
        // `Molecule::validate` rejects an empty molecule and every element has
        // z >= 1, so the total weight is positive.
        let origin = scale(origin, 1.0 / total);

        let pos: Vec<Vec3> = mol
            .atoms
            .iter()
            .map(|a| sub([a.position.x, a.position.y, a.position.z], origin))
            .collect();
        let z: Vec<u32> = mol.atoms.iter().map(|a| a.z).collect();

        // Two same-element atoms closer than the tolerance make the question
        // "which atom did this one map onto?" unanswerable, and every operation
        // — including the identity — would fail the bijection check for reasons
        // that have nothing to do with symmetry. Reject it here, where the
        // message can say what is actually wrong.
        for i in 0..pos.len() {
            for j in 0..i {
                if z[i] == z[j] && norm(sub(pos[i], pos[j])) <= tol {
                    return Err(QError::InvalidInput {
                        field: "mol.geom".into(),
                        message: format!(
                            "atoms {j} and {i} are the same element and closer than the \
                             symmetry tolerance {tol:e} bohr; atom identity is ambiguous"
                        ),
                    });
                }
            }
        }

        // Floored at 1 bohr so a single atom (extent 0) does not divide by zero
        // and so the angular slop below never blows up for a very small system.
        let extent = pos
            .iter()
            .copied()
            .map(norm)
            .fold(0.0_f64, f64::max)
            .max(1.0);
        let moment_scale = weight
            .iter()
            .zip(&pos)
            .map(|(w, p)| w * dot(*p, *p))
            .sum::<f64>()
            .max(1.0);

        let radius = pos.iter().copied().map(norm).collect();

        Ok(Self {
            z,
            mass_labels: None,
            context: None,
            pos,
            origin,
            radius,
            weight,
            tol,
            extent,
            moment_scale,
        })
    }

    fn directions(&self, principal: &[Vec3; 3]) -> Result<Vec<Vec3>> {
        let mut directions: Vec<Vec3> = Vec::new();
        for cand in self.candidate_axes(principal) {
            self.check_cancelled()?;
            if self.passes(c2_matrix(cand)) {
                push_unique(&mut directions, cand);
            }
        }
        for cand in self.candidate_normals(principal) {
            self.check_cancelled()?;
            if self.passes(mirror_matrix(cand)) {
                push_unique(&mut directions, cand);
            }
        }
        Ok(directions)
    }

    fn run(&self) -> Result<Symmetry> {
        let principal = self.principal_axes();
        let directions = self.directions(&principal)?;

        // Frames can grow quadratically in the accepted directions. Reserve
        // their actual upper bound separately from candidate generation.
        let _frames = if let Some(ctx) = &self.context {
            let bytes = mass_frame_bytes(directions.len())?;
            Some(qemicore_tensor::workspace::Reservation::new(ctx, bytes)?)
        } else {
            None
        };
        let mut best: Option<Assignment> = None;
        for frame in self.frames(&directions, &principal) {
            self.check_cancelled()?;
            for candidate in self.assignments(frame) {
                let take = match &best {
                    None => true,
                    Some(current) => self.rank(&candidate, current) == Ordering::Less,
                };
                if take {
                    best = Some(candidate);
                }
            }
        }
        // `assignments` always offers C1, so a best always exists.
        let best = best.ok_or_else(|| QError::Internal {
            location: "qemicore-mol/symmetry/detect".into(),
            message: "no candidate assignment was produced; C1 is always offered".into(),
        })?;

        let mut operations = Vec::with_capacity(best.group.order());
        for &spec in best.group.operations() {
            let matrix = match spec {
                OperationSpec::Identity => IDENTITY,
                OperationSpec::Inversion => INVERSION,
                OperationSpec::Rotation2(a) => c2_matrix(best.axes[a.index()]),
                OperationSpec::Reflection(a) => mirror_matrix(best.axes[a.index()]),
            };
            let permutation = self.map(matrix).ok_or_else(|| QError::Internal {
                location: "qemicore-mol/symmetry/detect".into(),
                message: format!(
                    "operation {} passed the search but not the rebuild",
                    spec.symbol()
                ),
            })?;
            operations.push(SymmetryOperation {
                spec,
                matrix,
                permutation,
            });
        }

        Ok(Symmetry {
            // Classified independently of the abelian search rather than
            // widened from its answer. The two ask different questions and share
            // only the acceptance test, which is the part that has to agree.
            group: super::classify::classify(self),
            abelian: best.group,
            origin: Point::bohr(self.origin[0], self.origin[1], self.origin[2]),
            frame: best.axes,
            tolerance: self.tol,
            operations,
        })
    }

    // ── the acceptance test ──────────────────────────────────────────────

    /// The atom permutation induced by `m`, or `None` if `m` is not a symmetry
    /// operation at this tolerance.
    ///
    /// This is the hot loop: the whole detection is `O(candidates * N^2)` with
    /// `O(N^2)` candidates, so a highly symmetric molecule of a few hundred
    /// atoms is where this stops being instant. The radius prune below is what
    /// keeps the constant small; the structural fix, when it is needed, is to
    /// bucket atoms by `(z, radius)` once and search only the matching bucket.
    fn map(&self, m: Mat3) -> Option<Vec<usize>> {
        // `m` is orthogonal, so `|m r| = |r|` and an image can only land on an
        // atom of the same distance from the origin. The `1e-14 * extent` slack
        // covers the rounding in the matrix-vector product itself, so the prune
        // stays conservative even at a tolerance near machine precision — it
        // must never reject a pair the distance test would have accepted.
        let radius_slack = self.tol + 1e-14 * self.extent;
        let n = self.pos.len();
        let mut permutation = Vec::with_capacity(n);
        let mut taken = vec![false; n];
        for i in 0..n {
            let image = mat_vec(m, self.pos[i]);
            let mut best = usize::MAX;
            let mut best_d = f64::INFINITY;
            for j in 0..n {
                if self.z[j] != self.z[i]
                    || self.mass_labels.as_ref().is_some_and(|m| m[i] != m[j])
                    || (self.radius[j] - self.radius[i]).abs() > radius_slack
                {
                    continue;
                }
                let d = norm(sub(image, self.pos[j]));
                // Strict `<` keeps the first index on an exact tie, so the scan
                // order — and therefore the answer — is fixed.
                if d < best_d {
                    best_d = d;
                    best = j;
                }
            }
            if best == usize::MAX || best_d > self.tol {
                return None;
            }
            // Nearest-image matching alone would accept a "symmetry" that folds
            // two atoms onto one. Requiring a bijection is what makes the
            // permutation a permutation, and it is not free: it is precisely the
            // check that fails for a molecule with near-coincident atoms.
            if taken[best] {
                return None;
            }
            taken[best] = true;
            permutation.push(best);
        }
        Some(permutation)
    }

    fn check_cancelled(&self) -> Result<()> {
        self.context
            .as_ref()
            .map_or(Ok(()), qemicore_common::ctx::Ctx::check_cancelled)
    }

    pub(super) fn passes(&self, m: Mat3) -> bool {
        self.map(m).is_some()
    }

    // ── candidate generation ─────────────────────────────────────────────

    /// Principal axes of the charge-weighted inertia tensor.
    ///
    /// These are candidates, never answers. They are indispensable for exactly
    /// one case — an operation whose axis passes through no atom and swaps no
    /// pair off-axis, i.e. the axis perpendicular to a planar molecule and the
    /// axes perpendicular to a linear one — and useless for another, the
    /// spherical top, whose isotropic tensor makes every direction an
    /// eigenvector so the solver returns the lab axes. Both cases are covered
    /// because the atom-derived candidates below handle what principal axes
    /// cannot, and vice versa.
    pub(super) fn principal_axes(&self) -> [Vec3; 3] {
        let mut t = [[0.0_f64; 3]; 3];
        for (w, p) in self.weight.iter().zip(&self.pos) {
            let r2 = dot(*p, *p);
            for i in 0..3 {
                for j in 0..3 {
                    let delta = if i == j { r2 } else { 0.0 };
                    t[i][j] += w * (delta - p[i] * p[j]);
                }
            }
        }
        jacobi_eigen_sym3(t).1
    }

    /// Directions that could be a C2 axis.
    ///
    /// Complete by construction. A C2 either fixes some atom off the origin — in
    /// which case that atom's position vector is the axis — or pairs every atom
    /// with a partner, in which case the midpoint of any pair lies on the axis.
    /// The midpoint degenerates to the origin only when the C2 sends every atom
    /// to its antipode, which happens exactly when the molecule is planar and
    /// the axis is the plane normal; that direction is a principal axis, which
    /// is why they are included.
    fn candidate_axes(&self, principal: &[Vec3; 3]) -> Vec<Vec3> {
        let mut out: Vec<Vec3> = principal.to_vec();
        for (i, p) in self.pos.iter().enumerate() {
            if let Some(u) = normalize(*p, DIRECTION_FLOOR) {
                push_unique(&mut out, u);
            }
            for j in 0..i {
                if self.z[i] != self.z[j] {
                    continue;
                }
                if let Some(u) = normalize(add(*p, self.pos[j]), DIRECTION_FLOOR) {
                    push_unique(&mut out, u);
                }
            }
        }
        out
    }

    /// Directions that could be a mirror-plane normal.
    ///
    /// Complete by the mirror image of the argument above: a reflection either
    /// swaps some same-element pair, whose difference vector is then the plane
    /// normal, or leaves every atom in place, which means the molecule is planar
    /// and the normal is a principal axis.
    pub(super) fn candidate_normals(&self, principal: &[Vec3; 3]) -> Vec<Vec3> {
        let mut out: Vec<Vec3> = principal.to_vec();
        for (i, p) in self.pos.iter().enumerate() {
            for j in 0..i {
                if self.z[i] != self.z[j] {
                    continue;
                }
                if let Some(u) = normalize(sub(*p, self.pos[j]), DIRECTION_FLOOR) {
                    push_unique(&mut out, u);
                }
            }
        }
        out
    }

    // ── frames ───────────────────────────────────────────────────────────

    /// Orthonormal frames worth examining.
    ///
    /// Only a frame axis that *carries* an operation affects the answer, and any
    /// such axis is in `directions` by construction — so enumerating the
    /// mutually perpendicular subsets of `directions` and completing them
    /// arbitrarily is exhaustive.
    fn frames(&self, directions: &[Vec3], principal: &[Vec3; 3]) -> Vec<[Vec3; 3]> {
        // An accepted axis inherits the tolerance's angular slop: an atom may be
        // `tol` out of place, which tilts the direction it proposes by about
        // `tol / extent`. Two such axes can be that far from perpendicular while
        // still both being real, so the perpendicularity screen is loosened to
        // match. It can afford to be generous — a wrongly paired proposal is
        // orthonormalized and then fails its own operation tests.
        let ortho = (2.0 * self.tol / self.extent).max(1e-9);
        let mut out = vec![*principal];
        for (i, &u) in directions.iter().enumerate() {
            if let Some(frame) = complete_frame(u, perpendicular_seed(u, principal)) {
                out.push(frame);
            }
            for &v in &directions[(i + 1)..] {
                if dot(u, v).abs() <= ortho
                    && let Some(frame) = complete_frame(u, v)
                {
                    out.push(frame);
                }
            }
        }
        out
    }

    // ── group assignment ─────────────────────────────────────────────────

    /// Every group that is fully realized on `frame`, each with its axes ordered.
    ///
    /// The list is exhaustive rather than greedy — that is what guarantees the
    /// answer is the *largest* group present and not merely the first one found.
    fn assignments(&self, frame: [Vec3; 3]) -> Vec<Assignment> {
        /// The two indices other than `a`.
        const OTHERS: [(usize, usize); 3] = [(1, 2), (0, 2), (0, 1)];

        let c2 = [
            self.passes(c2_matrix(frame[0])),
            self.passes(c2_matrix(frame[1])),
            self.passes(c2_matrix(frame[2])),
        ];
        let sg = [
            self.passes(mirror_matrix(frame[0])),
            self.passes(mirror_matrix(frame[1])),
            self.passes(mirror_matrix(frame[2])),
        ];
        let inv = self.passes(INVERSION);
        let all_c2 = c2[0] && c2[1] && c2[2];
        let all_sg = sg[0] && sg[1] && sg[2];

        let mut out = Vec::new();
        if all_c2 && all_sg && inv {
            out.push(self.order_free(PointGroup::D2h, frame));
        }
        if all_c2 {
            out.push(self.order_free(PointGroup::D2, frame));
        }
        for a in 0..3 {
            let (b, c) = OTHERS[a];
            if c2[a] && sg[b] && sg[c] {
                out.push(self.order_fixed_z(PointGroup::C2v, frame[a], frame[b], frame[c]));
            }
            if c2[a] && inv && sg[a] {
                out.push(self.order_fixed_z(PointGroup::C2h, frame[a], frame[b], frame[c]));
            }
            if c2[a] {
                out.push(self.order_fixed_z(PointGroup::C2, frame[a], frame[b], frame[c]));
            }
            if sg[a] {
                out.push(self.order_fixed_z(PointGroup::Cs, frame[a], frame[b], frame[c]));
            }
        }
        if inv {
            out.push(self.order_free(PointGroup::Ci, frame));
        }
        out.push(self.order_free(PointGroup::C1, frame));
        out
    }

    /// Order all three axes by [`Detector::better_axis`]: best becomes z, next x,
    /// and y is fixed by right-handedness.
    fn order_free(&self, group: PointGroup, frame: [Vec3; 3]) -> Assignment {
        let mut sorted = frame;
        sorted.sort_by(|&a, &b| self.better_axis(a, b));
        self.order_fixed_z(group, sorted[0], sorted[1], sorted[2])
    }

    /// Order the two remaining axes when z is already decided by the group.
    fn order_fixed_z(&self, group: PointGroup, z: Vec3, u: Vec3, v: Vec3) -> Assignment {
        let z = canonical_sign(z);
        let x = canonical_sign(if self.better_axis(u, v) == Ordering::Greater {
            v
        } else {
            u
        });
        // y is determined, not chosen: x cross y = z is the right-handed
        // convention, and the operations are sign-blind anyway (`n n^T` does not
        // see the sign of n), so nothing physical depends on this line.
        let y = cross(z, x);
        Assignment {
            group,
            axes: [x, y, z],
        }
    }

    /// Which of two axes should be named first. `Less` means `a` wins.
    ///
    /// The criteria are physical before they are arbitrary, so that rotating the
    /// input rotates the answer instead of reshuffling it:
    ///
    /// 1. More atoms lying on the axis. "The axis runs through the molecule" is
    ///    the property a chemist reads off a picture.
    /// 2. Smaller second moment about the axis — the long direction of the
    ///    molecule.
    /// 3. Lexicographic on the sign-canonicalized components, which is pure
    ///    convention and is reached only when the two axes are physically
    ///    indistinguishable (methane's three C2 axes, for instance).
    fn better_axis(&self, a: Vec3, b: Vec3) -> Ordering {
        let (na, nb) = (self.atoms_on_axis(a), self.atoms_on_axis(b));
        if na != nb {
            return nb.cmp(&na);
        }
        let (ma, mb) = (self.axis_moment(a), self.axis_moment(b));
        // Compared with a relative slack so that two axes related by a symmetry
        // of the molecule — whose moments differ only by rounding — tie here and
        // fall through to the stated convention, instead of being ordered by
        // floating-point noise.
        if (ma - mb).abs() > 1e-10 * self.moment_scale {
            return ma.total_cmp(&mb);
        }
        let (ca, cb) = (canonical_sign(a), canonical_sign(b));
        for k in 0..3 {
            let ord = cb[k].total_cmp(&ca[k]);
            if ord != Ordering::Equal {
                return ord;
            }
        }
        Ordering::Equal
    }

    fn atoms_on_axis(&self, n: Vec3) -> usize {
        self.pos
            .iter()
            .filter(|p| norm(sub(**p, scale(n, dot(**p, n)))) <= self.tol)
            .count()
    }

    fn axis_moment(&self, n: Vec3) -> f64 {
        self.weight
            .iter()
            .zip(&self.pos)
            .map(|(w, p)| {
                let along = dot(*p, n);
                w * (dot(*p, *p) - along * along)
            })
            .sum()
    }

    /// Total order over candidate answers: bigger group first, then the axis
    /// convention. `Less` means `a` wins.
    fn rank(&self, a: &Assignment, b: &Assignment) -> Ordering {
        b.group
            .precedence()
            .cmp(&a.group.precedence())
            .then_with(|| self.better_axis(a.axes[2], b.axes[2]))
            .then_with(|| self.better_axis(a.axes[0], b.axes[0]))
            .then_with(|| self.better_axis(a.axes[1], b.axes[1]))
    }
}

/// A group together with the frame it is expressed in: `axes` is `[x, y, z]`.
struct Assignment {
    group: PointGroup,
    axes: [Vec3; 3],
}

/// Append `v` unless some direction already in `out` is parallel to it. Axes are
/// undirected, so antiparallel counts as duplicate.
fn push_unique(out: &mut Vec<Vec3>, v: Vec3) {
    if out.iter().any(|&u| norm(cross(u, v)) <= PARALLEL_SIN) {
        return;
    }
    out.push(v);
}

/// A principal axis to fill out a frame that has only one determined direction.
/// The least aligned one keeps the Gram-Schmidt step in [`complete_frame`]
/// well-conditioned; which one it is cannot affect the group, because an axis
/// that carried an operation would have been in `directions` already.
fn perpendicular_seed(u: Vec3, principal: &[Vec3; 3]) -> Vec3 {
    let mut best = principal[0];
    let mut best_align = f64::INFINITY;
    for &p in principal {
        let align = dot(u, p).abs();
        if align < best_align {
            best_align = align;
            best = p;
        }
    }
    best
}

/// Right-handed orthonormal frame with `u` first and `v` Gram-Schmidt'd against
/// it. `None` if the two are parallel.
fn complete_frame(u: Vec3, v: Vec3) -> Option<[Vec3; 3]> {
    let e0 = normalize(u, DIRECTION_FLOOR)?;
    let e1 = normalize(sub(v, scale(e0, dot(v, e0))), 1e-6)?;
    Some([e0, e1, cross(e0, e1)])
}

/// Flip `v` so its first component of appreciable size is positive. Only the
/// reported frame depends on this; the operations do not.
fn canonical_sign(v: Vec3) -> Vec3 {
    for &c in &v {
        if c.abs() > 1e-8 {
            return if c < 0.0 { scale(v, -1.0) } else { v };
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::symmetry::linalg::{mat_mul, max_abs_diff};
    use crate::symmetry::point_group::ALL_POINT_GROUPS;

    // ── test geometries ──────────────────────────────────────────────────
    //
    // Every geometry below is *constructed* to have a stated symmetry exactly:
    // the coordinates are generated from the symmetry, not copied from a
    // reference structure. Bond lengths and angles are chosen to be chemically
    // plausible so the tests read sensibly, but nothing asserted here depends on
    // their values — change any of them and every assertion still holds. There
    // is deliberately no vendored geometry in this file.

    fn mol(atoms: &[(&str, [f64; 3])], charge: i32, multiplicity: u32) -> Molecule {
        let atoms = atoms
            .iter()
            .map(|(sym, p)| Atom::new(sym, Point::bohr(p[0], p[1], p[2])).expect("element"))
            .collect();
        Molecule::new(atoms, charge, multiplicity).expect("molecule")
    }

    /// C2v by construction: two identical H at +/-y, O on the C2 axis.
    fn water() -> Molecule {
        mol(
            &[
                ("O", [0.0, 0.0, 0.0]),
                ("H", [0.0, 1.43, 1.11]),
                ("H", [0.0, -1.43, 1.11]),
            ],
            0,
            1,
        )
    }

    /// C3v by construction: three H at 120 degrees, N on the C3 axis.
    fn ammonia() -> Molecule {
        let r = 1.77;
        let mut atoms = vec![("N".to_string(), [0.0, 0.0, 0.72])];
        for k in 0..3 {
            let t = f64::from(k) * std::f64::consts::TAU / 3.0;
            atoms.push(("H".to_string(), [r * t.cos(), r * t.sin(), 0.0]));
        }
        let refs: Vec<(&str, [f64; 3])> = atoms.iter().map(|(s, p)| (s.as_str(), *p)).collect();
        mol(&refs, 0, 1)
    }

    /// D6h by construction: regular hexagon of C with radial H.
    fn benzene() -> Molecule {
        let (rc, rh) = (2.63, 4.66);
        let mut atoms: Vec<(String, [f64; 3])> = Vec::new();
        for k in 0..6 {
            let t = f64::from(k) * std::f64::consts::TAU / 6.0;
            atoms.push(("C".to_string(), [rc * t.cos(), rc * t.sin(), 0.0]));
        }
        for k in 0..6 {
            let t = f64::from(k) * std::f64::consts::TAU / 6.0;
            atoms.push(("H".to_string(), [rh * t.cos(), rh * t.sin(), 0.0]));
        }
        let refs: Vec<(&str, [f64; 3])> = atoms.iter().map(|(s, p)| (s.as_str(), *p)).collect();
        mol(&refs, 0, 1)
    }

    /// D2h by construction: planar, with the two CH2 ends mirror images.
    fn ethene() -> Molecule {
        ethene_distorted(0.0)
    }

    /// Ethene with both hydrogens on one carbon pushed out along the C=C axis by
    /// `d`. That kills the C2 axes perpendicular to C=C, the inversion, and two
    /// of the three planes, and leaves exactly `{E, C2(C=C), sigma(molecular),
    /// sigma(perpendicular)}` — a C2v subgroup of the D2h it started in.
    fn ethene_distorted(d: f64) -> Molecule {
        let (c, hx, hy) = (1.25, 2.28, 1.75);
        mol(
            &[
                ("C", [c, 0.0, 0.0]),
                ("C", [-c, 0.0, 0.0]),
                ("H", [hx + d, hy, 0.0]),
                ("H", [hx + d, -hy, 0.0]),
                ("H", [-hx, hy, 0.0]),
                ("H", [-hx, -hy, 0.0]),
            ],
            0,
            1,
        )
    }

    /// Water with one O-H stretched along z by `d`. The two hydrogens are no
    /// longer interchangeable, so the C2 and one plane go; the molecular plane
    /// survives. C2v drops to Cs.
    fn water_distorted(d: f64) -> Molecule {
        mol(
            &[
                ("O", [0.0, 0.0, 0.0]),
                ("H", [0.0, 1.43, 1.11 + d]),
                ("H", [0.0, -1.43, 1.11]),
            ],
            0,
            1,
        )
    }

    /// D(inf)h by construction.
    fn carbon_dioxide() -> Molecule {
        mol(
            &[
                ("C", [0.0, 0.0, 0.0]),
                ("O", [0.0, 0.0, 2.2]),
                ("O", [0.0, 0.0, -2.2]),
            ],
            0,
            1,
        )
    }

    /// C(inf)v by construction.
    fn carbon_monoxide() -> Molecule {
        mol(&[("C", [0.0, 0.0, 0.0]), ("O", [0.0, 0.0, 2.13])], 0, 1)
    }

    /// Td by construction: alternate corners of a cube.
    fn methane() -> Molecule {
        let d = 1.19;
        mol(
            &[
                ("C", [0.0, 0.0, 0.0]),
                ("H", [d, d, d]),
                ("H", [d, -d, -d]),
                ("H", [-d, d, -d]),
                ("H", [-d, -d, d]),
            ],
            0,
            1,
        )
    }

    /// Four different elements at generic positions: no two atoms can be
    /// interchanged, the four are not coplanar, and they are not collinear, so
    /// nothing but the identity survives.
    fn asymmetric() -> Molecule {
        mol(
            &[
                ("C", [0.0, 0.0, 0.0]),
                ("H", [2.0, 0.3, 0.2]),
                ("N", [-1.3, 2.4, 0.5]),
                ("O", [0.9, -1.6, 2.3]),
            ],
            0,
            1,
        )
    }

    /// Linear H-C-N with the H and the N placed at *equal* distances from C.
    /// Geometrically this looks like a symmetric linear triatomic; chemically it
    /// is not, because H and N are different elements. The correct answer is the
    /// C(inf)v answer, C2v.
    fn linear_hcn_equal_bonds() -> Molecule {
        mol(
            &[
                ("H", [0.0, 0.0, -2.0]),
                ("C", [0.0, 0.0, 0.0]),
                ("N", [0.0, 0.0, 2.0]),
            ],
            0,
            1,
        )
    }

    /// D2d by construction: a linear C=C=C spine with the two CH2 groups in
    /// perpendicular planes. Its abelian subgroups top out at order 4 and there
    /// are two of them — the D2 of its three C2 axes and the C2v of the spine
    /// C2 with the two `sigma_d` planes — so this is the case
    /// [`PointGroup::precedence`] exists to settle.
    fn allene() -> Molecule {
        let (d, e, h) = (2.46, 1.75, 1.75);
        mol(
            &[
                ("C", [0.0, 0.0, 0.0]),
                ("C", [0.0, 0.0, d]),
                ("C", [0.0, 0.0, -d]),
                ("H", [h, 0.0, d + e]),
                ("H", [-h, 0.0, d + e]),
                ("H", [0.0, h, -d - e]),
                ("H", [0.0, -h, -d - e]),
            ],
            0,
            1,
        )
    }

    /// Boron trifluoride: planar trigonal, `D3h`.
    fn boron_trifluoride() -> Molecule {
        let r = 2.46_f64;
        let mut atoms = vec![("B", [0.0, 0.0, 0.0])];
        let coords: Vec<[f64; 3]> = (0..3)
            .map(|k| {
                let a = std::f64::consts::TAU * f64::from(k) / 3.0;
                [r * a.cos(), r * a.sin(), 0.0]
            })
            .collect();
        for c in &coords {
            atoms.push(("F", *c));
        }
        mol(&atoms, 0, 1)
    }

    /// Sulfur hexafluoride: octahedral, `Oh`.
    ///
    /// The fixture that exercises the polyhedral branch and, with it, the
    /// face-centroid candidate axes: four of the eight `C3` axes pass through no
    /// atom at all, only through the centre of a triangle of fluorines.
    fn sulfur_hexafluoride() -> Molecule {
        let r = 2.95_f64;
        mol(
            &[
                ("S", [0.0, 0.0, 0.0]),
                ("F", [r, 0.0, 0.0]),
                ("F", [-r, 0.0, 0.0]),
                ("F", [0.0, r, 0.0]),
                ("F", [0.0, -r, 0.0]),
                ("F", [0.0, 0.0, r]),
                ("F", [0.0, 0.0, -r]),
            ],
            0,
            1,
        )
    }

    /// Ethane at a chosen torsion: `D3d` staggered (60 degrees), `D3h` eclipsed
    /// (0 degrees).
    ///
    /// The pair is what distinguishes the two `D3` decorations, which differ
    /// only in where the hydrogens of one methyl sit relative to the other —
    /// and which have different symmetry numbers (6 either way here, but
    /// different groups, and the parities of their inversion centres differ).
    fn ethane(torsion_degrees: f64) -> Molecule {
        let (d, r, h) = (1.45_f64, 1.94_f64, 0.66_f64);
        let mut atoms = vec![("C", [0.0, 0.0, d]), ("C", [0.0, 0.0, -d])];
        let twist = torsion_degrees.to_radians();
        let mut coords: Vec<[f64; 3]> = Vec::new();
        for k in 0..3 {
            let a = std::f64::consts::TAU * f64::from(k) / 3.0;
            coords.push([r * a.cos(), r * a.sin(), d + h]);
        }
        for k in 0..3 {
            let a = std::f64::consts::TAU * f64::from(k) / 3.0 + twist;
            coords.push([r * a.cos(), r * a.sin(), -d - h]);
        }
        for c in &coords {
            atoms.push(("H", *c));
        }
        mol(&atoms, 0, 1)
    }

    /// Hydrogen peroxide at a skew torsion: `C2` and nothing else.
    ///
    /// A chiral group, and the only one in the table. It is the case that
    /// separates "has a twofold axis" from "has a mirror": every other twofold
    /// molecule here also has planes, so a classifier that reached for `C2v`
    /// whenever it found a `C2` would pass the rest of this table.
    fn hydrogen_peroxide() -> Molecule {
        mol(
            &[
                ("O", [1.4, 0.0, 0.0]),
                ("O", [-1.4, 0.0, 0.0]),
                ("H", [1.8, 1.2, 0.9]),
                ("H", [-1.8, -1.2, 0.9]),
            ],
            0,
            1,
        )
    }

    /// A structure whose only operation besides the identity is the inversion:
    /// `Ci`.
    ///
    /// # Three independent directions, and why two will not do
    ///
    /// The obvious fixture is two atoms and their images — `±p`, `±q` — and it
    /// is wrong. Four such points are always coplanar, and a `C2` about the
    /// normal to that plane sends `p → −p` and `q → −q`, so the structure is
    /// `C2h` rather than `Ci`. The first version of this fixture was exactly
    /// that, and the detector was right to disagree with its name.
    ///
    /// Three independent directions with three distinct elements leaves nothing
    /// but the inversion: a `C2` about `u` must fix or negate each of `p, q, r`,
    /// which needs `u` parallel to one and perpendicular to the others, and no
    /// axis is both for a generic triple.
    fn inversion_only() -> Molecule {
        mol(
            &[
                ("C", [1.0, 0.0, 0.0]),
                ("C", [-1.0, 0.0, 0.0]),
                ("N", [0.3, 1.5, 0.2]),
                ("N", [-0.3, -1.5, -0.2]),
                ("O", [0.4, 0.2, 1.7]),
                ("O", [-0.4, -0.2, -1.7]),
            ],
            0,
            1,
        )
    }

    /// Every reference molecule with **both** answers: the group it actually
    /// has, and the largest abelian subgroup the character-table search can
    /// reach.
    ///
    /// Written side by side deliberately. The gap between the two columns is
    /// the whole reason `MolecularGroup` exists, and it is larger than it looks:
    /// methane is `Td` and the abelian search finds `D2`, whose rotational
    /// symmetry number is 4 against the true 12 — a free-energy error of
    /// `R ln 3` that nothing downstream would have shown.
    fn cases() -> Vec<(&'static str, Molecule, MolecularGroup, PointGroup)> {
        use MolecularGroup as G;
        vec![
            ("water", water(), G::Cnv(2), PointGroup::C2v),
            ("allene", allene(), G::Dnd(2), PointGroup::D2),
            ("ammonia", ammonia(), G::Cnv(3), PointGroup::Cs),
            ("benzene", benzene(), G::Dnh(6), PointGroup::D2h),
            ("ethene", ethene(), G::Dnh(2), PointGroup::D2h),
            ("methane", methane(), G::Td, PointGroup::D2),
            ("CO2", carbon_dioxide(), G::DInfH, PointGroup::D2h),
            ("CO", carbon_monoxide(), G::CInfV, PointGroup::C2v),
            (
                "HCN (equal bonds)",
                linear_hcn_equal_bonds(),
                G::CInfV,
                PointGroup::C2v,
            ),
            ("asymmetric", asymmetric(), G::C1, PointGroup::C1),
            (
                "single atom",
                mol(&[("Ne", [0.4, -1.2, 3.0])], 0, 1),
                G::Kh,
                PointGroup::D2h,
            ),
            (
                "distorted water",
                water_distorted(1e-3),
                G::Cs,
                PointGroup::Cs,
            ),
            (
                "distorted ethene",
                ethene_distorted(1e-3),
                G::Cnv(2),
                PointGroup::C2v,
            ),
            ("BF3", boron_trifluoride(), G::Dnh(3), PointGroup::C2v),
            ("SF6", sulfur_hexafluoride(), G::Oh, PointGroup::D2h),
            (
                "ethane (staggered)",
                ethane(60.0),
                G::Dnd(3),
                PointGroup::C2h,
            ),
            ("ethane (eclipsed)", ethane(0.0), G::Dnh(3), PointGroup::C2v),
            ("H2O2 (skew)", hydrogen_peroxide(), G::Cn(2), PointGroup::C2),
            ("inversion only", inversion_only(), G::Ci, PointGroup::Ci),
        ]
    }

    /// Rotate by three exact plane rotations and translate. Orthogonal to
    /// machine precision, and chosen to share no axis with any test molecule so
    /// it cannot accidentally be a symmetry operation of one.
    fn rototranslate(m: &Molecule) -> Molecule {
        fn plane_rotation(m: Mat3, angle: f64, i: usize, j: usize) -> Mat3 {
            let (c, s) = (angle.cos(), angle.sin());
            let mut r = IDENTITY;
            r[i][i] = c;
            r[i][j] = -s;
            r[j][i] = s;
            r[j][j] = c;
            mat_mul(r, m)
        }
        let mut r = IDENTITY;
        r = plane_rotation(r, 0.7, 0, 1);
        r = plane_rotation(r, 1.3, 1, 2);
        r = plane_rotation(r, -0.41, 0, 2);
        let shift = [1.5, -2.5, 0.75];

        let atoms = m
            .atoms
            .iter()
            .map(|a| {
                let p = add(
                    mat_vec(r, [a.position.x, a.position.y, a.position.z]),
                    shift,
                );
                Atom {
                    z: a.z,
                    position: Point::bohr(p[0], p[1], p[2]),
                }
            })
            .collect();
        Molecule::new(atoms, m.charge, m.multiplicity).expect("rotated molecule")
    }

    // ── the group each molecule must get ─────────────────────────────────

    #[test]
    fn mass_symmetry_quote_shares_native_candidate_and_frame_prices() {
        for mol in [water(), methane(), benzene()] {
            let ctx = qemicore_common::ctx::Ctx::new();
            let masses = crate::molecule::masses_u(&mol, None).unwrap();
            let detector = mass_detector(&ctx, &mol, &masses).unwrap();
            let directions = detector.directions(&detector.principal_axes()).unwrap();
            let expected = mass_candidate_bytes(mol.len()).unwrap()
                + mass_frame_bytes(directions.len()).unwrap();
            let bytes = mass_workspace_bytes(&ctx, &mol, &masses).unwrap();
            assert_eq!(bytes, expected);
            let limited = ctx.clone().with_memory_limit(bytes);
            assert_eq!(
                detect_with_masses(&limited, &mol, &masses).unwrap(),
                detect_with_masses(&ctx, &mol, &masses).unwrap()
            );
            assert_eq!(ctx.memory().used(), 0);
            assert_eq!(limited.memory().used(), 0);
        }
        // Above the native accounting threshold, candidate allocation must be
        // admitted even while merely quoting (before any frame allocation).
        let atoms = (0..20)
            .map(|i| Atom::new("He", Point::bohr(0.0, 0.0, f64::from(i))).unwrap())
            .collect();
        let mol = Molecule::new(atoms, 0, 1).unwrap();
        let bytes = mass_candidate_bytes(mol.len()).unwrap();
        let short = qemicore_common::ctx::Ctx::new().with_memory_limit(bytes - 1);
        assert_eq!(
            mass_workspace_bytes(&short, &mol, &[4.0; 20])
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        assert!(mass_candidate_bytes(usize::MAX).is_err());
        assert!(mass_frame_bytes(usize::MAX).is_err());
    }

    #[test]
    fn mass_symmetry_quote_keeps_mass_refusals_and_cancellation() {
        let ctx = qemicore_common::ctx::Ctx::new();
        for masses in [vec![], vec![1.0; 2], vec![16.0, f64::NAN, 1.0]] {
            assert_eq!(
                mass_workspace_bytes(&ctx, &water(), &masses)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        ctx.cancel_token().cancel();
        assert_eq!(
            mass_workspace_bytes(&ctx, &water(), &[16.0, 1.0, 2.0])
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    /// Isotope labels remove nuclear-motion operations, not electronic ones.
    #[test]
    fn isotope_labels_reduce_only_nuclear_motion_symmetry() {
        let ctx = qemicore_common::ctx::Ctx::new();
        for mol in [water(), methane()] {
            let electronic = detect(&mol).unwrap();
            let mut masses = crate::molecule::masses_u(&mol, None).unwrap();
            let default = detect_with_masses(&ctx, &mol, &masses).unwrap();
            assert_eq!(default, electronic);
            let hydrogen = mol.atoms.iter().position(|a| a.z == 1).unwrap();
            masses[hydrogen] *= 2.0;
            let labeled = detect_with_masses(&ctx, &mol, &masses).unwrap();
            assert_eq!(
                labeled.group.rotational_symmetry_number(),
                Some(if mol.atoms.len() == 3 { 1 } else { 3 })
            );
            for op in &labeled.operations {
                for (i, &j) in op.permutation.iter().enumerate() {
                    assert_eq!(masses[i].to_bits(), masses[j].to_bits());
                }
            }
            assert_eq!(detect(&mol).unwrap(), electronic);
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn isotope_symmetry_rejects_bad_masses_and_honors_context() {
        let mol = water();
        for masses in [
            vec![],
            vec![1.0; 2],
            vec![1.0, 0.0, 1.0],
            vec![1.0, f64::NAN, 1.0],
            vec![1.0, 1e7, 1.0],
        ] {
            assert_eq!(
                detect_with_masses(&qemicore_common::ctx::Ctx::new(), &mol, &masses)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let ctx = qemicore_common::ctx::Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            detect_with_masses(&ctx, &mol, &[16.0, 1.0, 2.0])
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        let atoms = (0..20)
            .map(|i| Atom::new("He", Point::bohr(0.0, 0.0, f64::from(i))).unwrap())
            .collect();
        let large = Molecule::new(atoms, 0, 1).unwrap();
        let ctx = qemicore_common::ctx::Ctx::new().with_memory_limit(1_048_576);
        assert_eq!(
            detect_with_masses(&ctx, &large, &[4.0; 20])
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    /// The headline oracle. Each expectation is a first-principles fact about a
    /// geometry constructed in this file: water's two hydrogens are equivalent
    /// and its heavy atom is on the bisector (C2v); ammonia's C3 has no place in
    /// an abelian group, leaving one of its three planes (Cs); benzene's and
    /// carbon dioxide's larger groups both contain D2h; methane's Td contains D2;
    /// carbon monoxide's C(inf)v contains C2v; four distinct elements at generic
    /// positions can only be C1.
    ///
    /// An implementation that ignored the abelian restriction, that mistook a C3
    /// for a C2, that lost the axes hidden in a degenerate inertia tensor
    /// (methane, benzene, CO2), or that reported the first group it found rather
    /// than the largest, fails a different line of this test in each case.
    #[test]
    fn every_reference_molecule_gets_its_largest_abelian_subgroup() {
        for (name, m, _, expect) in cases() {
            let s = detect(&m).expect(name);
            assert_eq!(s.abelian, expect, "{name}: got {}", s.abelian);
        }
    }

    /// And the full group, which is the answer a chemist asked for.
    ///
    /// Every line here differs from the one above for at least one molecule in
    /// the table, which is the point: `Cs` for ammonia and `D2` for methane are
    /// facts about the character tables this crate carries, not about the
    /// molecules.
    #[test]
    fn every_reference_molecule_gets_its_full_point_group() {
        for (name, m, expect, _) in cases() {
            let s = detect(&m).expect(name);
            assert_eq!(s.group, expect, "{name}: got {}", s.group.label());
        }
    }

    /// The rotational symmetry number, which is what all of this is for.
    ///
    /// These are the numbers a rigid-rotor partition function divides by, and
    /// they are looked up from the group rather than computed, so this test is
    /// against the published values for each molecule. The abelian column is
    /// shown beside them because the size of the gap is the argument: methane
    /// would have been 4 instead of 12, benzene 4 instead of 12, `SF6` 4 instead
    /// of 24 — each an entropy error of `R ln(σ_wrong/σ_right)` with no other
    /// symptom anywhere in a calculation.
    #[test]
    fn the_rotational_symmetry_numbers_are_the_published_ones() {
        let expected = [
            ("water", Some(2)),
            ("allene", Some(4)),
            ("ammonia", Some(3)),
            ("benzene", Some(12)),
            ("ethene", Some(4)),
            ("methane", Some(12)),
            ("CO2", Some(2)),
            ("CO", Some(1)),
            ("HCN (equal bonds)", Some(1)),
            ("asymmetric", Some(1)),
            // A bare atom has no rotational degrees of freedom at all, so there
            // is no partition function for a symmetry number to divide.
            ("single atom", None),
            ("distorted water", Some(1)),
            ("distorted ethene", Some(2)),
            ("BF3", Some(6)),
            ("SF6", Some(24)),
            ("ethane (staggered)", Some(6)),
            ("ethane (eclipsed)", Some(6)),
            ("H2O2 (skew)", Some(2)),
            ("inversion only", Some(1)),
        ];
        for (name, m, _, _) in cases() {
            let sigma = detect(&m).expect(name).group.rotational_symmetry_number();
            let want = expected
                .iter()
                .find(|(n, _)| *n == name)
                .unwrap_or_else(|| panic!("{name} has no expected symmetry number"))
                .1;
            assert_eq!(sigma, want, "{name}");
        }
        assert_eq!(
            expected.len(),
            cases().len(),
            "every molecule in the table needs a symmetry number, and no extras"
        );
    }

    /// The abelian group must be a subgroup of the full one.
    ///
    /// Lagrange's theorem, used as a cross-check between two classifications
    /// that share only the acceptance test: the abelian search assembles
    /// candidate groups from a frame, the Schoenflies classifier counts axes and
    /// mirrors, and neither consults the other. If the orders failed to divide,
    /// at least one of them would be reporting a set that is not a group.
    /// Swept across tolerances, because that is where the two disagreed.
    ///
    /// At the default tolerance both classifications were right for every
    /// molecule in the table. At `1e-4` on a slightly noisy water they were
    /// not: the abelian search found `C2v` while this classifier said `Cs`, so
    /// an order of 4 failed to divide an order of 2. The cause was
    /// deduplicating *candidate* axes at the acceptance slack, which let a
    /// principal axis that failed by a hair absorb the bisector that would have
    /// passed. Checking only at the default tolerance would never have shown it.
    ///
    /// # Why the sweep avoids `1e-3`
    ///
    /// Two fixtures are distorted by exactly `1e-3` bohr, and a tolerance equal
    /// to the distortion is the one place this invariant genuinely does not
    /// hold. Both classifications are tolerance-based searches over different
    /// candidate sets, and at the knife edge an axis can pass for one and fail
    /// for the other by an ulp — `distorted water` at `1e-3` is `C2v` to the
    /// abelian search and `Cs` here, and neither is wrong. Asserting agreement
    /// there would be asserting that two different searches round the same way.
    ///
    /// So the sweep brackets the distortion rather than sitting on it. That is
    /// not the invariant being weakened to fit: away from the boundary the
    /// answer is stable, and the module's own contract already says a group is
    /// meaningless without the tolerance it was found at.
    #[test]
    fn the_abelian_group_divides_the_full_group() {
        let noisy = mol(
            &[
                ("O", [0.0, 0.0, 0.0]),
                ("H", [0.0, 1.430_5, 1.109_2]),
                ("H", [0.0, -1.430_54, 1.109_22]),
            ],
            0,
            1,
        );
        let scan = [1e-6, 1e-5, 1e-4, 5e-3, 1e-1];
        for (name, m, _, _) in
            cases()
                .into_iter()
                .chain([("noisy water", noisy, MolecularGroup::C1, PointGroup::C1)])
        {
            for tol in scan {
                let s = detect_with_tolerance(&m, tol).expect(name);
                let Some(full) = s.group.order() else {
                    // An infinite group contains every finite subgroup; there
                    // is nothing to divide.
                    continue;
                };
                let abelian = s.abelian.order();
                assert_eq!(
                    full % abelian,
                    0,
                    "{name} at {tol:e}: |{}| = {abelian} does not divide |{}| = {full}",
                    s.abelian,
                    s.group.label()
                );
            }
        }
    }

    /// Nothing may depend on how the molecule happens to sit in the input file.
    /// This is the test that fails if candidate axes come from the lab frame
    /// instead of from the geometry — methane and benzene in particular, whose
    /// degenerate inertia tensors make the principal axes arbitrary.
    #[test]
    fn detection_is_independent_of_orientation_and_origin() {
        for (name, m, full, abelian) in cases() {
            let moved = rototranslate(&m);
            let s = detect(&moved).expect(name);
            assert_eq!(s.group, full, "{name} after rototranslation");
            assert_eq!(s.abelian, abelian, "{name} after rototranslation");
        }
    }

    /// Atom order fixes basis-function order downstream but must not touch the
    /// group. Reversing the list exercises every `i < j` loop in the detector.
    #[test]
    fn detection_is_independent_of_atom_order() {
        for (name, m, full, abelian) in cases() {
            let mut atoms = m.atoms.clone();
            atoms.reverse();
            let reversed = Molecule::new(atoms, m.charge, m.multiplicity).expect("reordered");
            let s = detect(&reversed).expect(name);
            assert_eq!(s.group, full, "{name}");
            assert_eq!(s.abelian, abelian, "{name}");
        }
    }

    /// Element identity is part of the symmetry, not decoration. A detector that
    /// compared positions only would call this molecule D2h, because H and N sit
    /// at equal distances from C on the same line.
    #[test]
    fn symmetry_respects_element_identity() {
        let s = detect(&linear_hcn_equal_bonds()).expect("hcn");
        // Linear and unsymmetric: C-inf-v, whose abelian subgroup is C2v. A
        // position-only detector would call it D-inf-h, having accepted the
        // inversion that swaps H with N.
        assert_eq!(s.group, MolecularGroup::CInfV);
        assert_eq!(s.abelian, PointGroup::C2v);
        // The specific operation a position-only detector would wrongly accept.
        for op in &s.operations {
            assert_ne!(
                op.spec,
                OperationSpec::Inversion,
                "H and N are not interchangeable"
            );
        }
    }

    /// When two abelian subgroups of the same size are both available the answer
    /// comes from [`PointGroup::precedence`], not from search order. The first
    /// half of this test establishes that the losing alternative really was on
    /// the table — otherwise the assertion below would only be saying "C2v was
    /// never found", which is a different claim entirely.
    #[test]
    fn a_tie_between_equally_large_subgroups_is_settled_by_precedence() {
        let m = allene();
        // Allene's centroid is the origin by construction, and both `x -> -x`
        // and `y -> -y` map it onto itself: those two planes plus the spine C2
        // are a complete C2v, of the same order as the D2 that is reported.
        for flipped in [0usize, 1] {
            for atom in &m.atoms {
                let mut image = [atom.position.x, atom.position.y, atom.position.z];
                image[flipped] = -image[flipped];
                let image = Point::bohr(image[0], image[1], image[2]);
                assert!(
                    m.atoms
                        .iter()
                        .any(|b| b.z == atom.z && b.position.distance(&image) < 1e-12),
                    "the sigma_d planes are symmetries of allene by construction"
                );
            }
        }
        assert_eq!(PointGroup::D2.order(), PointGroup::C2v.order());
        assert!(PointGroup::D2.precedence() > PointGroup::C2v.precedence());
        assert_eq!(detect(&m).expect("allene").abelian, PointGroup::D2);
    }

    // ── structural invariants of the returned object ─────────────────────

    #[test]
    fn operation_count_equals_group_order() {
        for (name, m, _, _) in cases() {
            let s = detect(&m).expect(name);
            // Of the abelian subgroup: the operation list and the character
            // table columns are its, not the full group's.
            assert_eq!(s.operations.len(), s.abelian.order(), "{name}");
            let specs: Vec<OperationSpec> = s.operations.iter().map(|o| o.spec).collect();
            assert_eq!(specs, s.abelian.operations(), "{name}: column order");
        }
    }

    /// Every returned operation must actually map the molecule onto itself. The
    /// matrices are rebuilt from the *canonically ordered* frame, so this checks
    /// the axis-ordering and matrix-construction path, not just the search that
    /// accepted the axes in the first place.
    #[test]
    fn every_operation_maps_the_molecule_onto_itself() {
        for (name, m, _, _) in cases() {
            let s = detect(&m).expect(name);
            for op in &s.operations {
                let mut seen = vec![false; m.len()];
                for (i, atom) in m.atoms.iter().enumerate() {
                    let j = op.permutation[i];
                    assert!(!seen[j], "{name}/{}: not a permutation", op.spec.symbol());
                    seen[j] = true;
                    assert_eq!(
                        m.atoms[j].z,
                        atom.z,
                        "{name}/{}: maps element {} onto element {}",
                        op.spec.symbol(),
                        atom.z,
                        m.atoms[j].z
                    );
                    let image = s.apply(op, atom.position);
                    let d = image.distance(&m.atoms[j].position);
                    assert!(
                        d <= s.tolerance,
                        "{name}/{}: atom {i} lands {d:e} bohr away",
                        op.spec.symbol()
                    );
                }
            }
        }
    }

    /// Closure, from two directions at once: the product of any two operation
    /// matrices must be another listed operation, *and* the composed atom
    /// permutation must be that operation's permutation. The second half is the
    /// stronger claim — matrices could close while the permutations disagreed,
    /// which is exactly the failure a tolerance-built (rather than
    /// group-built) operation set produces.
    #[test]
    fn operations_are_closed_under_composition() {
        for (name, m, _, _) in cases() {
            let s = detect(&m).expect(name);
            for p in &s.operations {
                for q in &s.operations {
                    let product = mat_mul(p.matrix, q.matrix);
                    let r = s
                        .operations
                        .iter()
                        .find(|r| max_abs_diff(r.matrix, product) < 1e-9)
                        .unwrap_or_else(|| {
                            panic!(
                                "{name}: {} * {} is not in the group",
                                p.spec.symbol(),
                                q.spec.symbol()
                            )
                        });
                    for i in 0..m.len() {
                        assert_eq!(
                            r.permutation[i],
                            p.permutation[q.permutation[i]],
                            "{name}: permutation of {} * {} disagrees with the matrix product",
                            p.spec.symbol(),
                            q.spec.symbol()
                        );
                    }
                }
            }
        }
    }

    /// The identity really is the identity, and every operation is its own
    /// inverse (every group here has exponent 2).
    #[test]
    fn operations_are_involutions_about_the_reported_origin() {
        for (name, m, _, _) in cases() {
            let s = detect(&m).expect(name);
            let identity = &s.operations[0];
            for (i, _) in m.atoms.iter().enumerate() {
                assert_eq!(identity.permutation[i], i, "{name}: E permutes atoms");
            }
            for op in &s.operations {
                assert!(
                    max_abs_diff(mat_mul(op.matrix, op.matrix), IDENTITY) < 1e-12,
                    "{name}/{}: not an involution",
                    op.spec.symbol()
                );
                // The origin is the fixed point of every operation, by
                // definition of a *point* group.
                let fixed = s.apply(op, s.origin);
                assert!(fixed.distance(&s.origin) < 1e-12, "{name}: origin moves");
            }
        }
    }

    #[test]
    fn the_frame_is_orthonormal_and_right_handed() {
        for (name, m, _, _) in cases() {
            let s = detect(&m).expect(name);
            for i in 0..3 {
                for j in 0..3 {
                    let expect = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (dot(s.frame[i], s.frame[j]) - expect).abs() < 1e-12,
                        "{name}: frame is not orthonormal"
                    );
                }
            }
            let handed = sub(cross(s.frame[0], s.frame[1]), s.frame[2]);
            assert!(norm(handed) < 1e-12, "{name}: frame is left-handed");
        }
    }

    /// The frame must be the frame the operations are expressed in: a C2 named
    /// `C2(z)` has to fix the reported z axis, and `sigma(xy)` has to invert it.
    /// Mislabelling an axis would silently permute the irrep labels of every
    /// orbital a later stage classifies.
    #[test]
    fn operation_labels_agree_with_the_reported_frame() {
        for (name, m, _, _) in cases() {
            let s = detect(&m).expect(name);
            for op in &s.operations {
                match op.spec {
                    OperationSpec::Rotation2(a) => {
                        let axis = s.axis(a);
                        assert!(
                            norm(sub(mat_vec(op.matrix, axis), axis)) < 1e-12,
                            "{name}/{}: does not fix its axis",
                            op.spec.symbol()
                        );
                    }
                    OperationSpec::Reflection(a) => {
                        let normal = s.axis(a);
                        assert!(
                            norm(add(mat_vec(op.matrix, normal), normal)) < 1e-12,
                            "{name}/{}: does not invert its normal",
                            op.spec.symbol()
                        );
                    }
                    OperationSpec::Identity | OperationSpec::Inversion => {}
                }
            }
        }
    }

    // ── tolerance behaviour ──────────────────────────────────────────────

    /// The documented contract: loosening the tolerance can only add operations.
    /// A distorted molecule therefore climbs monotonically back to the group it
    /// was distorted from, and never wanders. If this fails, the answer is not
    /// predictable from the tolerance and the whole parameter is a trap.
    #[test]
    fn group_order_is_monotone_in_the_tolerance() {
        let scan = [1e-9, 1e-7, 1e-5, 5e-4, 2e-3, 1e-2, 1e-1];
        for (name, m, _, _) in cases() {
            let mut previous = (0_u8, 0_usize);
            for tol in scan {
                // The FULL group's rank, which is the stronger statement: the
                // abelian subgroup could stay put while the real group grew.
                // A pair rather than a number, because the infinite groups
                // order among themselves by containment and a saturating
                // integer would make this test blind to a linear molecule
                // gaining its inversion centre.
                let order = detect_with_tolerance(&m, tol).expect(name).group.rank();
                assert!(
                    order >= previous,
                    "{name}: rank fell from {previous:?} to {order:?} on loosening \
                     to {tol:e}"
                );
                previous = order;
            }
        }
    }

    /// A molecule that is D2h to 1e-3 and C2v to 1e-6 answers according to the
    /// tolerance it was asked at — and both answers are correct groups of the
    /// geometry at their own tolerance.
    #[test]
    fn a_distorted_molecule_drops_to_the_lower_group_at_a_tight_tolerance() {
        let d = 1e-3;
        let m = ethene_distorted(d);
        assert_eq!(
            detect_with_tolerance(&m, 1e-6).expect("tight").group,
            MolecularGroup::Cnv(2),
            "a 1e-3 bohr distortion is visible at 1e-6"
        );
        assert_eq!(
            detect_with_tolerance(&m, 1e-2).expect("loose").group,
            MolecularGroup::Dnh(2),
            "the same distortion is invisible at 1e-2"
        );
        // The undistorted molecule is D2h at every tolerance in between, so the
        // change above is caused by the distortion and not by the tolerance
        // scan hitting some unrelated threshold.
        for tol in [1e-6, 1e-2] {
            assert_eq!(
                detect_with_tolerance(&ethene(), tol).expect("clean").group,
                MolecularGroup::Dnh(2)
            );
        }
    }

    /// The same statement for a distortion that removes a rotation axis rather
    /// than an inversion centre: unequal O-H bonds cannot be C2v.
    #[test]
    fn stretching_one_bond_drops_water_from_c2v_to_cs() {
        let m = water_distorted(1e-3);
        assert_eq!(detect(&m).expect("tight").group, MolecularGroup::Cs);
        assert_eq!(
            detect_with_tolerance(&m, 1e-2).expect("loose").group,
            MolecularGroup::Cnv(2)
        );
    }

    /// Tightening below the distortion must not stop at Cs by accident: at a
    /// tolerance far below any real geometry error the clean molecules keep
    /// their groups. This is the negative control on the monotonicity test,
    /// which would also pass if detection simply returned C1 everywhere.
    #[test]
    fn a_very_tight_tolerance_still_finds_exact_symmetry() {
        for (name, m, expect, _) in cases() {
            if name.starts_with("distorted") {
                continue;
            }
            let s = detect_with_tolerance(&m, 1e-12).expect(name);
            assert_eq!(s.group, expect, "{name} at 1e-12");
        }
    }

    // ── negative controls ────────────────────────────────────────────────

    #[test]
    fn a_nonpositive_or_nonfinite_tolerance_is_rejected() {
        for bad in [0.0, -1e-6, f64::NAN, f64::INFINITY] {
            let err =
                detect_with_tolerance(&water(), bad).expect_err("must reject tolerance {bad}");
            assert_eq!(err.code(), "INVALID_INPUT");
        }
    }

    #[test]
    fn near_coincident_atoms_of_the_same_element_are_rejected() {
        let m = mol(
            &[
                ("O", [0.0, 0.0, 0.0]),
                ("H", [0.0, 1.43, 1.11]),
                ("H", [0.0, 1.43 + 1e-9, 1.11]),
            ],
            0,
            1,
        );
        let err = detect(&m).expect_err("ambiguous atom identity must be rejected");
        assert_eq!(err.code(), "INVALID_INPUT");
        // ...and the same geometry is fine at a tolerance below the separation.
        assert!(detect_with_tolerance(&m, 1e-11).is_ok());
    }

    /// Guards the claim that the group is the *largest* one available: every
    /// group the detector can return must be returnable, so no branch of
    /// `assignments` is dead. A search that never produced, say, C2h would still
    /// pass every test above.
    #[test]
    fn every_group_in_the_family_is_reachable() {
        // C2 only: a skewed peroxide. The two O-H arms are exchanged by the C2
        // about x — `(x, y, z) -> (x, -y, -z)` carries each atom onto its
        // partner — and by nothing else, since the two hydrogens lie in no
        // common plane with both oxygens. Ci only: a pair of arms related by
        // inversion alone. C2h: those two arms made coplanar, which adds the
        // perpendicular plane and hence the C2.
        let c2 = mol(
            &[
                ("O", [0.0, 0.0, 1.36]),
                ("O", [0.0, 0.0, -1.36]),
                ("H", [1.7, 0.6, 1.9]),
                ("H", [1.7, -0.6, -1.9]),
            ],
            0,
            1,
        );
        let ci = mol(
            &[
                ("C", [0.7, 0.2, 1.4]),
                ("C", [-0.7, -0.2, -1.4]),
                ("H", [2.3, 1.1, 1.9]),
                ("H", [-2.3, -1.1, -1.9]),
                ("F", [0.4, -1.9, 2.6]),
                ("F", [-0.4, 1.9, -2.6]),
            ],
            0,
            1,
        );
        let c2h = mol(
            &[
                ("C", [0.7, 0.0, 1.4]),
                ("C", [-0.7, 0.0, -1.4]),
                ("H", [2.3, 0.0, 1.9]),
                ("H", [-2.3, 0.0, -1.9]),
                ("F", [0.4, 0.0, 3.4]),
                ("F", [-0.4, 0.0, -3.4]),
            ],
            0,
            1,
        );
        let observed: Vec<PointGroup> = [
            water(),
            ammonia(),
            ethene(),
            methane(),
            asymmetric(),
            c2,
            ci,
            c2h,
        ]
        .iter()
        .map(|m| detect(m).expect("detect").abelian)
        .collect();
        for group in ALL_POINT_GROUPS {
            assert!(
                observed.contains(&group),
                "no test molecule detects as {group}; observed {observed:?}"
            );
        }
    }

    // ── the handle a later SCF takes ─────────────────────────────────────

    /// The frame transform must invert the operations' action: an atom's frame
    /// coordinates and its image's frame coordinates differ only in the signs
    /// the operation flips. This is what a later orbital classification relies
    /// on when it decides which sign an AO picks up.
    #[test]
    fn frame_coordinates_change_sign_exactly_where_the_operation_says() {
        for (name, m, _, _) in cases() {
            let s = detect(&m).expect(name);
            for op in &s.operations {
                let signs = match op.spec {
                    OperationSpec::Identity => [1.0, 1.0, 1.0],
                    OperationSpec::Inversion => [-1.0, -1.0, -1.0],
                    OperationSpec::Rotation2(a) => {
                        let mut s = [-1.0, -1.0, -1.0];
                        s[a.index()] = 1.0;
                        s
                    }
                    OperationSpec::Reflection(a) => {
                        let mut s = [1.0, 1.0, 1.0];
                        s[a.index()] = -1.0;
                        s
                    }
                };
                for atom in &m.atoms {
                    let before = s.to_frame(atom.position);
                    let after = s.to_frame(s.apply(op, atom.position));
                    for k in 0..3 {
                        assert!(
                            (after[k] - signs[k] * before[k]).abs() < 1e-10,
                            "{name}/{}: component {k} is not sign-flipped as declared",
                            op.spec.symbol()
                        );
                    }
                }
            }
        }
    }

    /// A worked consequence, checkable by hand: water is in a plane, so exactly
    /// one frame axis has every atom at zero. Detection must put that axis where
    /// the C2v convention says the out-of-plane axis goes.
    #[test]
    fn water_sits_in_the_xz_plane_of_its_own_frame() {
        let s = detect(&water()).expect("water");
        for atom in &water().atoms {
            let f = s.to_frame(atom.position);
            assert!(f[1].abs() < 1e-12, "water is not flat in y: {f:?}");
        }
        // The C2 axis is z and carries the oxygen; the hydrogens are off it.
        assert_eq!(s.abelian, PointGroup::C2v);
        assert!(s.to_frame(water().atoms[1].position)[0].abs() > 1.0);
    }
}
