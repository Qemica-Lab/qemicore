//! Validation of crystal symmetry groups; automatic search lives in `spacegroup`.

pub mod action_groups;
pub mod affine_canonical;
pub mod automatic;
pub mod candidates;
mod enclosure;
pub mod joint_fit;
pub mod lifted;
pub mod primitive_fits;
pub mod primitive_search;
pub mod primitive_searches;
mod search_geometry;
pub mod site_candidates;
pub mod translation_frame;
pub mod translation_frames;
pub mod translation_search;

use crate::{Crystal, Lattice, crystal::admit, lattice::invalid};
use qemicore_common::{Result, ctx::Ctx, units::Length};
use serde::{Deserialize, Serialize};

/// Affine operation in direct fractional coordinates: `f' = rotation f + translation`.
/// Assignment does not establish symmetry; mesh construction validates the group.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Operation {
    /// Integer unimodular matrix acting on a column of fractional coordinates.
    pub rotation: [[i32; 3]; 3],
    /// Fractional translation, modulo periodic lattice directions only.
    pub translation: [f64; 3],
}

impl Operation {
    /// Identity operation.
    pub const IDENTITY: Self = Self {
        rotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        translation: [0.0; 3],
    };
}

pub(crate) struct ValidatedGroup {
    pub operations: Vec<Operation>,
    pub reciprocal: Vec<[[i64; 3]; 3]>,
}

pub(crate) fn validate_group(
    ctx: &Ctx,
    c: &Crystal,
    input: &[Operation],
    tolerance: Length,
) -> Result<ValidatedGroup> {
    ctx.check_cancelled()?;
    let tol = tolerance.as_bohr();
    if !tol.is_finite() || tol <= 0.0 {
        return Err(invalid(
            "symmetry.tolerance",
            "expected positive finite length",
        ));
    }
    if input.len() > 384 {
        return Err(invalid(
            "symmetry.operations",
            "at most 384 supplied operations are supported",
        ));
    }
    // A matching displacement shorter than tol has a unique nearby integer in
    // each periodic fractional component. This guard makes component rounding
    // a complete tolerance test even for skew cells, without claiming a general
    // minimum-image solver.
    // How far apart, in each fractional component, the translations of a
    // product and of the listed operation it equals may lie. Every listed
    // operation carries each site onto a site within `tol`, so a product of
    // two does within `2 tol`, and its translation differs from the listed
    // one's by at most `3 tol` in length: a fractional component of at most
    // `3 tol` times the dual-vector norm. Translations read off stored
    // positions carry the rounding of those positions (a third written to ten
    // digits is `3e-11` from the third the composition of two operations
    // lands on); the floor is the rounding of the composition itself.
    let mut slack = [1e-12_f64; 3];
    for (i, b) in c.lattice().reciprocal_vectors().iter().enumerate() {
        let dual_norm = b.iter().fold(0.0_f64, |n, x| n.hypot(*x)) / std::f64::consts::TAU;
        if c.periodic()[i] && tol * dual_norm >= 0.25 {
            return Err(invalid(
                "symmetry.tolerance",
                "tolerance must resolve unique periodic images (tol * dual-vector norm < 0.25)",
            ));
        }
        slack[i] = slack[i].max(CLOSURE_SLACK * tol * dual_norm);
    }
    if input.is_empty() {
        return Ok(ValidatedGroup {
            operations: vec![Operation::IDENTITY],
            reciprocal: Vec::new(),
        });
    }
    let mut ops = Vec::with_capacity(input.len());
    let mut reciprocal = Vec::with_capacity(input.len());
    for op in input {
        ctx.check_cancelled()?;
        let mut op = *op;
        op.translation = Lattice::wrap(op.translation, c.periodic())?;
        op.translation = op.translation.map(|v| if v == 0.0 { 0.0 } else { v });
        reciprocal.push(validate_rotation(c, op.rotation)?);
        validate_sites(ctx, c, op, tol)?;
        ops.push(op);
    }
    if !ops
        .iter()
        .any(|o| same(*o, Operation::IDENTITY, c.periodic()))
    {
        return Err(invalid(
            "symmetry.operations",
            "a supplied group must contain identity",
        ));
    }
    // Require the full group, not generators whose accumulated geometrical
    // errors could escape the stated tolerance. Every listed operation above
    // was checked against the sites independently.
    for a in &ops {
        for b in &ops {
            ctx.check_cancelled()?;
            let mut product = Operation::IDENTITY;
            for i in 0..3 {
                for j in 0..3 {
                    product.rotation[i][j] =
                        (0..3).map(|k| a.rotation[i][k] * b.rotation[k][j]).sum();
                }
                product.translation[i] =
                    a.translation[i] + dot(a.rotation[i].map(f64::from), b.translation);
            }
            if !ops.iter().any(|o| closes(*o, product, c.periodic(), slack)) {
                return Err(invalid(
                    "symmetry.operations",
                    "supplied operations are not closed under composition modulo periodic translations",
                ));
            }
        }
    }
    ops.sort_by(|a, b| {
        a.rotation.cmp(&b.rotation).then_with(|| {
            (0..3)
                .map(|i| a.translation[i].total_cmp(&b.translation[i]))
                .find(|order| !order.is_eq())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });
    ops.dedup();
    Ok(ValidatedGroup {
        operations: ops,
        reciprocal,
    })
}

pub(crate) fn same(a: Operation, b: Operation, periodic: [bool; 3]) -> bool {
    a.rotation == b.rotation
        && (0..3).all(|i| {
            let d = a.translation[i] - b.translation[i];
            let d = if periodic[i] { d - d.round() } else { d };
            d.abs() <= 1e-12
        })
}

/// Multiples of the site tolerance by which the translation of a product of
/// two validated operations may differ from that of the operation it equals.
const CLOSURE_SLACK: f64 = 3.0;

/// Whether `product`, composed from two listed operations, is the listed
/// operation `listed`: equal rotations, and translations within `slack` in
/// each fractional component modulo the periodic lattice translations.
fn closes(listed: Operation, product: Operation, periodic: [bool; 3], slack: [f64; 3]) -> bool {
    listed.rotation == product.rotation
        && (0..3).all(|i| {
            let d = listed.translation[i] - product.translation[i];
            let d = if periodic[i] { d - d.round() } else { d };
            d.abs() <= slack[i]
        })
}

pub(crate) fn validate_rotation(c: &Crystal, rotation: [[i32; 3]; 3]) -> Result<[[i64; 3]; 3]> {
    if rotation
        .iter()
        .flatten()
        .any(|v| v.unsigned_abs() > lifted::MAX_ROTATION_COEFFICIENT)
    {
        return Err(invalid(
            "symmetry.rotation",
            "integer matrix entries must have magnitude at most 1024",
        ));
    }
    let r = rotation.map(|v| v.map(i64::from));
    let cofactor: [[i64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            r[(i + 1) % 3][(j + 1) % 3] * r[(i + 2) % 3][(j + 2) % 3]
                - r[(i + 1) % 3][(j + 2) % 3] * r[(i + 2) % 3][(j + 1) % 3]
        })
    });
    let det = r[0][0] * cofactor[0][0] + r[0][1] * cofactor[0][1] + r[0][2] * cofactor[0][2];
    if det.abs() != 1 {
        return Err(invalid("symmetry.rotation", "rotation must be unimodular"));
    }
    let basis = c.lattice().vectors_bohr();
    let mut transformed = [[0.0; 3]; 3];
    for j in 0..3 {
        for axis in 0..3 {
            transformed[j][axis] = dot(
                rotation.map(|row| f64::from(row[j])),
                basis.map(|v| v[axis]),
            );
        }
        for (i, row) in rotation.iter().enumerate() {
            if c.periodic()[i] != c.periodic()[j] && row[j] != 0 {
                return Err(invalid(
                    "symmetry.rotation",
                    "rotation mixes periodic and nonperiodic lattice directions",
                ));
            }
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            let scale = norm(basis[i]) * norm(basis[j]);
            if (dot(transformed[i], transformed[j]) - dot(basis[i], basis[j])).abs() > 1e-10 * scale
            {
                return Err(invalid(
                    "symmetry.rotation",
                    "rotation does not preserve the cell metric within relative tolerance 1e-10",
                ));
            }
        }
    }
    // Reciprocal fractional vectors transform by W^{-T}, the cofactor matrix / det.
    Ok(cofactor.map(|row| row.map(|v| v / det)))
}

fn validate_sites(ctx: &Ctx, c: &Crystal, op: Operation, tol: f64) -> Result<()> {
    if matches_sites(ctx, c, op, tol)? {
        Ok(())
    } else {
        Err(invalid(
            "symmetry.sites",
            "operation does not map sites bijectively to the same elements within tolerance",
        ))
    }
}

pub(crate) fn matches_sites(ctx: &Ctx, c: &Crystal, op: Operation, tol: f64) -> Result<bool> {
    let n = c.sites().len();
    let count = n
        .checked_mul(n)
        .and_then(|v| n.checked_mul(128).and_then(|w| v.checked_add(w)))
        .ok_or_else(|| invalid("symmetry.sites", "matching workspace overflow"))?;
    let _memory = admit(ctx, count, 1)?;
    // Every row reads the same wrapped sites; wrapping them once also lets a
    // wrap refusal on any site surface before a row can reject the operation.
    let mut wrapped = Vec::with_capacity(n);
    for site in c.sites() {
        ctx.check_cancelled()?;
        wrapped.push(Lattice::wrap(site.fractional, c.periodic())?);
    }
    let mut adjacency = vec![false; n * n];
    for (i, source) in c.sites().iter().enumerate() {
        ctx.check_cancelled()?;
        let f = wrapped[i];
        let transformed =
            std::array::from_fn(|k| dot(op.rotation[k].map(f64::from), f) + op.translation[k]);
        let transformed = Lattice::wrap(transformed, c.periodic())?;
        let mut reachable = false;
        for (j, target) in c.sites().iter().enumerate() {
            ctx.check_cancelled()?;
            if source.z != target.z {
                continue;
            }
            let target = wrapped[j];
            let diff = std::array::from_fn(|k| {
                let d = transformed[k] - target[k];
                if c.periodic()[k] { d - d.round() } else { d }
            });
            let p = c.lattice().cartesian(diff)?;
            let close = norm([p.x, p.y, p.z]) <= tol;
            adjacency[i * n + j] = close;
            reachable |= close;
        }
        // A source with no target within tolerance has no augmenting path: the
        // search below would return false at this row whatever the others hold.
        if !reachable {
            return Ok(false);
        }
    }
    // Augmenting paths, not greedy nearest sites: nearby equivalent sites must
    // still admit a one-to-one permutation. Iterative search avoids stack growth.
    let mut source_match = vec![None; n];
    let mut target_match = vec![None; n];
    let mut predecessor = vec![None; n];
    let mut queue = Vec::with_capacity(n);
    for start in 0..n {
        ctx.check_cancelled()?;
        predecessor.fill(None);
        queue.clear();
        queue.push(start);
        let mut head = 0;
        let mut free = None;
        while head < queue.len() && free.is_none() {
            let source = queue[head];
            head += 1;
            for target in 0..n {
                ctx.check_cancelled()?;
                if !adjacency[source * n + target] || predecessor[target].is_some() {
                    continue;
                }
                predecessor[target] = Some(source);
                if let Some(other) = target_match[target] {
                    queue.push(other);
                } else {
                    free = Some(target);
                    break;
                }
            }
        }
        let Some(mut target) = free else {
            return Ok(false);
        };
        loop {
            let source = predecessor[target].expect("visited target");
            let previous = source_match[source];
            source_match[source] = Some(target);
            target_match[target] = Some(source);
            if let Some(previous) = previous {
                target = previous;
            } else {
                break;
            }
        }
    }
    Ok(true)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}
fn norm(a: [f64; 3]) -> f64 {
    a.iter().fold(0.0_f64, |n, x| n.hypot(*x))
}
