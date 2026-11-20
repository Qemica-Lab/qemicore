//! The Schoenflies flowchart: from tested operations to a group name.
//!
//! # What this adds over [`super::detect`]
//!
//! `detect` searches for the largest **abelian** group — `D2h` and its
//! subgroups — because those are the ones this crate carries character tables
//! for. That search is complete for what it does and reports the wrong answer
//! for what a chemist asked: ammonia comes back `Cs`, methane `D2`, benzene
//! `D2h`, carbon dioxide `D2h`.
//!
//! This module answers the other question. It reuses `detect`'s machinery
//! wholesale — the charge-weighted origin, the atom-permutation test, the
//! candidate generation — and adds three things the abelian search never needed:
//! rotations of order above two, improper rotations, and the classification
//! itself.
//!
//! # Nothing is deduced, everything is tested
//!
//! The same discipline `detect` records applies here and matters more, because
//! the flowchart has more branches to be wrong on. A candidate axis is a
//! *proposal*; it becomes an axis of order `n` only when all `n − 1` non-trivial
//! rotations about it map every atom onto an atom of the same element. Testing
//! the whole cyclic subgroup rather than its generator is deliberate: a
//! tolerance-based test is not closed under composition, so a generator that
//! passes by a hair can have a power that does not, and a group assembled from
//! generators alone need not be a group.
//!
//! # Candidate axes, and why same-element same-radius pairs are enough
//!
//! Every operation preserves distance from the origin and element, so an orbit
//! of a rotation lies in one same-element same-radius set. The axis of a
//! rotation therefore passes through the centroid of such a set — which is why
//! sums of same-element same-radius pairs and triples, together with the atom
//! directions themselves and the principal axes, cover the cases that arise:
//! an axis through atoms (the `C3` of ammonia, the `C4` of an octahedron),
//! through the midpoint of two (the `C2` of water), and through the centre of a
//! three-atom face (the `C3` of an octahedron, which passes through no atom at
//! all).
//!
//! Restricting to same-element same-radius sets is what keeps the triples
//! affordable. It is not a heuristic that trades correctness for speed: a
//! triple spanning two radii cannot be an orbit, so its centroid is not on an
//! axis for that reason.

use std::f64::consts::TAU;

use super::detect::Detector;
use super::linalg::{
    INVERSION, Vec3, add, cross, dot, improper_matrix, mirror_matrix, norm, normalize,
    rotation_matrix,
};
use super::molecular_group::MolecularGroup;

/// Shortest vector still trusted to carry a direction, in Bohr.
const DIRECTION_FLOOR: f64 = 1e-8;

/// Floor on the angular slack, in radians, for a detection at a very tight
/// tolerance.
const ANGLE_FLOOR: f64 = 1e-6;

/// `sin` of the angle below which two *candidate* directions are treated as one
/// proposal.
///
/// Deliberately far tighter than [`angular_slack`], and the two must not be
/// confused. A candidate is a proposal, and merging two proposals that differ by
/// the acceptance slack throws away the one that would have passed when the one
/// tested first does not. That is not hypothetical: with the slack used here,
/// noisy water at a `1e-4` tolerance lost its `C2` axis — the principal axis was
/// proposed first, failed by a hair, and absorbed the bisector candidate that
/// would have succeeded. The result was `Cs` from this classifier while the
/// abelian search beside it found `C2v`, a supergroup.
///
/// Deduplication among *accepted* axes is a different question and correctly
/// uses the slack: two axes that both carry an operation and lie within the
/// tolerance of each other are one axis found twice.
const CANDIDATE_DEDUP: f64 = 1e-8;

/// How far two directions may be from parallel — or from perpendicular — and
/// still count as either, for a detection at this tolerance.
///
/// **Not a constant, and that is the whole point.** An axis is only located as
/// well as the geometry is symmetric: a `C2` axis misaligned by `θ` moves an
/// atom at radius `r` by about `2rθ`, so an axis found at tolerance `tol` may
/// sit up to `tol / 2r` from the true direction, and two such axes' dot product
/// up to `tol / r` from zero.
///
/// A fixed `1e-6` here — which is what this was first written as — makes the
/// classifier disagree with the detector that fed it. Ethene distorted by
/// `1e-3` bohr passes every `D2h` operation at a tolerance of `1e-2`, so the
/// detector reports three `C2` axes; the classifier then found them not
/// perpendicular to `1e-6`, counted none, and called it `C2v`. The answer must
/// be as loose as the tolerance it was asked at, or the tolerance parameter
/// means two different things at the two ends of the same calculation.
fn angular_slack(d: &Detector) -> f64 {
    (d.tol / d.extent).max(ANGLE_FLOOR)
}

/// A proper rotation axis and the order of the largest rotation about it.
#[derive(Debug, Clone, Copy)]
struct ProperAxis {
    direction: Vec3,
    order: u32,
}

/// Classify the molecule's full point group.
pub(super) fn classify(d: &Detector) -> MolecularGroup {
    if d.pos.len() == 1 {
        return MolecularGroup::Kh;
    }
    if is_linear(d) {
        return if d.passes(INVERSION) {
            MolecularGroup::DInfH
        } else {
            MolecularGroup::CInfV
        };
    }

    let axes = proper_axes(d);
    let mirrors = mirror_normals(d);
    let inversion = d.passes(INVERSION);

    // Two or more axes of order three or above is the definition of a
    // polyhedral group, and the only place it can arise. A single high-order
    // axis with perpendicular twofold axes is a `D` group, which has exactly one
    // axis above order two.
    if axes.iter().filter(|a| a.order >= 3).count() >= 2 {
        return polyhedral(&axes, &mirrors, inversion);
    }

    let Some(principal) = principal_axis(&axes) else {
        return if mirrors.is_empty() {
            if inversion {
                MolecularGroup::Ci
            } else {
                MolecularGroup::C1
            }
        } else {
            MolecularGroup::Cs
        };
    };

    let n = principal.order;
    let slack = angular_slack(d);
    let perpendicular_twofold = axes
        .iter()
        .filter(|a| perpendicular(a.direction, principal.direction, slack))
        .count();
    let dihedral = u32::try_from(perpendicular_twofold).unwrap_or(u32::MAX) >= n;
    let planes = u32::try_from(mirrors.len()).unwrap_or(u32::MAX);

    // Classified by how MANY mirrors there are, not by where they sit relative
    // to the principal axis. The distinction is not stylistic — it is the fix
    // for a real failure.
    //
    // When several axes share the highest order there is no canonical principal
    // axis, and the per-axis question "is there a mirror perpendicular to it?"
    // gets different answers for different choices. Allene is the case: it has
    // three `C2` axes and two `σd` planes, and taking one of the two secondary
    // axes as principal finds a mirror perpendicular to it and reports `D2h` —
    // a group with an inversion centre that allene does not have.
    //
    // The counts are choice-independent, because they are properties of the
    // group rather than of a frame. `Dnh` has `σh` plus `n` vertical planes, so
    // `n + 1` in total; `Dnd` has `n` dihedral planes and no horizontal one;
    // `Dn` has none. On the `C` side `Cnh` has exactly the one horizontal plane
    // and `Cnv` has `n` vertical ones. Every one of those totals is a fact about
    // the group.
    //
    // A count strictly between the alternatives would mean a mirror was missed,
    // not that some intermediate group exists — there is none. The chain falls
    // through to the smaller group in that case, which under-reports rather than
    // inventing symmetry the molecule does not have.
    if dihedral {
        if planes > n {
            MolecularGroup::Dnh(n)
        } else if planes >= n {
            MolecularGroup::Dnd(n)
        } else {
            MolecularGroup::Dn(n)
        }
    } else if planes >= n && n > 1 {
        MolecularGroup::Cnv(n)
    } else if planes >= 1 {
        MolecularGroup::Cnh(n)
    } else if d.passes(improper_matrix(principal.direction, TAU / f64::from(2 * n))) {
        // An `S_{2n}` axis with no mirror and no perpendicular twofold axis is
        // the whole of the group. Checked last because `Cnh`, `Cnv` and the `D`
        // families all contain improper rotations too, and reaching for this
        // first would relabel most of them.
        MolecularGroup::S2n(n)
    } else {
        MolecularGroup::Cn(n)
    }
}

/// The cubic and icosahedral groups.
///
/// Distinguished first by the highest rotation order present — five means
/// icosahedral, four octahedral, three tetrahedral — and then by which improper
/// operations exist. Only five combinations are realizable: `T`, `Th`, `Td`,
/// `O`, `Oh`, `I`, `Ih`. There is no octahedral or icosahedral group with
/// mirrors but no inversion, which is why only the tetrahedral branch asks
/// about mirrors.
fn polyhedral(axes: &[ProperAxis], mirrors: &[Vec3], inversion: bool) -> MolecularGroup {
    let has = |order: u32| axes.iter().any(|a| a.order == order);
    if has(5) {
        if inversion {
            MolecularGroup::Ih
        } else {
            MolecularGroup::I
        }
    } else if has(4) {
        if inversion {
            MolecularGroup::Oh
        } else {
            MolecularGroup::O
        }
    } else if inversion {
        MolecularGroup::Th
    } else if mirrors.is_empty() {
        MolecularGroup::T
    } else {
        MolecularGroup::Td
    }
}

/// The unique axis of highest order.
///
/// Ties are broken by direction rather than left to iteration order, because two
/// axes of the same highest order occur for every `D2`-family molecule — three
/// mutually perpendicular `C2` axes, any of which is a valid principal axis and
/// all of which give the same group. Making the choice deterministic keeps the
/// answer reproducible even though it cannot change.
fn principal_axis(axes: &[ProperAxis]) -> Option<ProperAxis> {
    axes.iter().copied().reduce(|best, axis| {
        let better = axis.order > best.order
            || (axis.order == best.order && earlier(axis.direction, best.direction));
        if better { axis } else { best }
    })
}

/// A fixed total order on directions, up to sign.
fn earlier(a: Vec3, b: Vec3) -> bool {
    let key = |v: Vec3| {
        // Canonicalize the sign so an axis and its negative compare equal.
        let flip =
            if v[2] < -0.0 || (v[2].abs() <= 0.0 && (v[1] < 0.0 || (v[1] == 0.0 && v[0] < 0.0))) {
                -1.0
            } else {
                1.0
            };
        [v[0] * flip, v[1] * flip, v[2] * flip]
    };
    let (a, b) = (key(a), key(b));
    for axis in 0..3 {
        if a[axis] < b[axis] - 1e-12 {
            return true;
        }
        if a[axis] > b[axis] + 1e-12 {
            return false;
        }
    }
    false
}

/// Are all atoms on one line through the origin?
fn is_linear(d: &Detector) -> bool {
    let Some(reference) = d
        .pos
        .iter()
        .copied()
        .max_by(|a, b| norm(*a).total_cmp(&norm(*b)))
        .and_then(|p| normalize(p, DIRECTION_FLOOR))
    else {
        return false;
    };
    d.pos.iter().all(|p| norm(cross(reference, *p)) <= d.tol)
}

/// Every direction that carries a proper rotation of order two or more.
fn proper_axes(d: &Detector) -> Vec<ProperAxis> {
    let slack = angular_slack(d);
    let mut out: Vec<ProperAxis> = Vec::new();
    for direction in rotation_candidates(d) {
        // Deduplicated at the same slack the classification uses. Two axes
        // closer than that are one axis found twice, and counting them
        // separately would promote a `C` group to a `D` one.
        if out
            .iter()
            .any(|a| norm(cross(a.direction, direction)) <= slack)
        {
            continue;
        }
        let order = rotation_order(d, direction);
        if order >= 2 {
            out.push(ProperAxis { direction, order });
        }
    }
    out
}

/// The largest `n` for which the whole cyclic group `C_n` about `direction`
/// passes, or zero.
///
/// The upper bound is the atom count: a rotation of order `n` has an orbit of
/// `n` atoms somewhere off the axis, so a molecule cannot carry one larger than
/// it has atoms. Descending from that bound and returning the first success
/// gives the maximum directly.
fn rotation_order(d: &Detector, direction: Vec3) -> u32 {
    let limit = u32::try_from(d.pos.len()).unwrap_or(u32::MAX);
    for n in (2..=limit).rev() {
        let step = TAU / f64::from(n);
        // Every power, not just the generator. A tolerance test is not closed
        // under composition, so `C_n` passing does not establish that `C_n^2`
        // does — and a set that is not closed is not a group.
        if (1..n).all(|k| d.passes(rotation_matrix(direction, step * f64::from(k)))) {
            return n;
        }
    }
    0
}

/// Normals of every mirror plane the molecule has.
fn mirror_normals(d: &Detector) -> Vec<Vec3> {
    let principal = d.principal_axes();
    let mut out: Vec<Vec3> = Vec::new();
    let slack = angular_slack(d);
    for normal in d.candidate_normals(&principal) {
        if out.iter().any(|u| norm(cross(*u, normal)) <= slack) {
            continue;
        }
        if d.passes(mirror_matrix(normal)) {
            out.push(normal);
        }
    }
    out
}

/// Directions worth testing as a rotation axis.
///
/// Principal axes, atom directions, and the centroids and cross products of
/// same-element same-radius pairs and triples. See the module note for why that
/// set is the right one and why the radius restriction costs no coverage.
fn rotation_candidates(d: &Detector) -> Vec<Vec3> {
    let mut out: Vec<Vec3> = Vec::new();
    let push = |v: Vec3, out: &mut Vec<Vec3>| {
        if let Some(u) = normalize(v, DIRECTION_FLOOR)
            && !out.iter().any(|w| norm(cross(*w, u)) <= CANDIDATE_DEDUP)
        {
            out.push(u);
        }
    };
    for axis in d.principal_axes() {
        push(axis, &mut out);
    }

    let radius: Vec<f64> = d.pos.iter().copied().map(norm).collect();
    // The radius filter applies to **triples only**, and that asymmetry is
    // deliberate. Pairs are `O(N²)` and cost nothing to propose, so filtering
    // them buys no time and risks losing a candidate at the tolerance boundary,
    // where the two radii of a distorted pair differ by nearly the tolerance
    // itself. Triples are `O(N³)`, which is where the filter earns its place —
    // and there the molecules that need them (octahedra, icosahedra) are exact,
    // so no boundary case arises.
    //
    // It stays a *proposal* filter either way. Correctness comes from the test
    // that follows, never from the generator being clever.
    let comparable = |i: usize, j: usize| {
        d.z[i] == d.z[j] && (radius[i] - radius[j]).abs() <= 4.0 * d.tol + 1e-12 * (1.0 + radius[i])
    };

    let n = d.pos.len();
    for i in 0..n {
        push(d.pos[i], &mut out);
        for j in 0..i {
            if d.z[i] != d.z[j] {
                continue;
            }
            push(add(d.pos[i], d.pos[j]), &mut out);
            push(cross(d.pos[i], d.pos[j]), &mut out);
            if !comparable(i, j) {
                continue;
            }
            for k in 0..j {
                if !comparable(i, k) {
                    continue;
                }
                push(add(add(d.pos[i], d.pos[j]), d.pos[k]), &mut out);
            }
        }
    }
    out
}

fn perpendicular(a: Vec3, b: Vec3, slack: f64) -> bool {
    dot(a, b).abs() <= slack
}
