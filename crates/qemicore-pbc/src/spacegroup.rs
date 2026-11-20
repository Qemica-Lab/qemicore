//! Native search for affine symmetry operations preserving the input cell.
//!
//! This finds operations, not an international space-group number, Hall symbol,
//! standardized/primitive cell or Wyckoff assignment. A nonprimitive cell can
//! hide symmetries that do not preserve its translation lattice. No external
//! symmetry engine or tabulated space-group database is used.
//!
//! Lattice isometries are enumerated from bounded integer vectors using the dual
//! basis. Translations map a fixed rare-species anchor to each same-element site;
//! the full structure must then admit a bijection. See the general operation-search
//! approach in <https://arxiv.org/abs/1808.01590>. This implementation uses the
//! existing native metric/site/closure validator, not spglib's implementation.

use crate::{
    Crystal, Lattice,
    crystal::admit,
    lattice::invalid,
    symmetry::{Operation, matches_sites, same, validate_group, validate_rotation},
};
use qemicore_common::{QError, Result, ctx::Ctx, units::Length};

/// Explicit work ceilings. Exhaustion is an error, never a partial symmetry set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchLimits {
    /// Total integer vector trials over all three cell-vector images.
    pub vector_trials: u64,
    /// Cartesian product of length-compatible candidate columns.
    pub rotation_trials: u64,
    /// Candidate affine operations subjected to whole-structure site matching.
    pub site_tests: u64,
}

impl Default for SearchLimits {
    fn default() -> Self {
        Self {
            vector_trials: 1_000_000,
            rotation_trials: 1_000_000,
            site_tests: 100_000,
        }
    }
}

/// Completed search and its deterministic work counts. No mutable group access.
#[derive(Debug, PartialEq)]
pub struct Detection {
    operations: Vec<Operation>,
    vector_trials: u64,
    rotation_trials: u64,
    site_tests: u64,
}

impl Detection {
    /// Canonically ordered, independently validated affine operations.
    #[must_use]
    pub fn operations(&self) -> &[Operation] {
        &self.operations
    }
    /// Integer vectors visited over the three complete search boxes.
    #[must_use]
    pub fn vector_trials(&self) -> u64 {
        self.vector_trials
    }
    /// Length-compatible column triples tested, including rejected rotations.
    #[must_use]
    pub fn rotation_trials(&self) -> u64 {
        self.rotation_trials
    }
    /// Candidate atom-bijection tests, excluding the final group revalidation.
    #[must_use]
    pub fn site_tests(&self) -> u64 {
        self.site_tests
    }
}

/// Detect operations of the input cell without changing its basis or coordinates.
///
/// The dual-basis bound exhausts possible metric-preserving integer columns within
/// the validator's numerical domain. Candidate translations are anchored exactly
/// to stored positions; noisy/ambiguous sets that do not close are refused rather
/// than silently symmetrized. The output can be passed directly to `kpoints::build`.
///
/// # Errors
/// Refuses invalid tolerances/limits, unresolved coordinates, nonclosed accepted
/// operations, groups over 384 operations and search boxes extending beyond the
/// validator's coefficient domain (1024). Work exhaustion returns `UNSUPPORTED`.
/// Propagates memory admission and cancellation; no partial detection is returned.
///
/// ```
/// use qemicore_common::{ctx::Ctx, units::Length};
/// use qemicore_pbc::{poscar, spacegroup::{self, SearchLimits}};
/// # fn main() -> qemicore_common::Result<()> {
/// let ctx = Ctx::new();
/// let c = poscar::parse(&ctx,
///     "Si\n1\n5 0 0\n0 5 0\n0 0 5\nSi\n1\nDirect\n0 0 0\n", [true;3])?;
/// let symmetry = spacegroup::detect(&ctx, &c, Length::bohr(1e-7), SearchLimits::default())?;
/// assert_eq!(symmetry.operations().len(), 48);
/// # Ok(())
/// # }
/// ```
pub fn detect(
    ctx: &Ctx,
    c: &Crystal,
    tolerance: Length,
    limits: SearchLimits,
) -> Result<Detection> {
    ctx.check_cancelled()?;
    if limits.vector_trials == 0 || limits.rotation_trials == 0 || limits.site_tests == 0 {
        return Err(invalid(
            "symmetry.search",
            "all search limits must be positive",
        ));
    }
    // Reuse the shared tolerance and unique-image checks before candidate work.
    validate_group(ctx, c, &[], tolerance)?;
    let (bounds, trials) = search_bounds(c)?;
    if trials > limits.vector_trials {
        return Err(unsupported(
            "vector trial limit exceeded; raise vector_trials or reduce the input cell basis",
        ));
    }
    let reserved = usize::try_from(trials)
        .map_err(|_| unsupported("search workspace does not fit this platform"))?;
    let _vectors_memory = admit(ctx, reserved, 64)?;
    let _sites_memory = admit(ctx, c.sites().len(), 128)?;
    // Includes Vec growth plus canonical operations/reciprocal matrices created
    // by final validation. Site-matching workspaces are admitted independently.
    let _group_memory = admit(ctx, 384, 512)?;
    let mut wrapped = Vec::with_capacity(c.sites().len());
    for site in c.sites() {
        ctx.check_cancelled()?;
        wrapped.push(Lattice::wrap(site.fractional, c.periodic())?);
    }
    let anchor = anchor(ctx, c, &wrapped)?;
    let candidates = candidate_columns(ctx, c.lattice().vectors_bohr(), bounds)?;
    let rotations = candidates
        .iter()
        .try_fold(1_u64, |n, v| n.checked_mul(v.len() as u64))
        .ok_or_else(|| unsupported("rotation trial count overflow"))?;
    if rotations > limits.rotation_trials {
        return Err(unsupported(
            "rotation trial limit exceeded; raise rotation_trials or reduce the input cell basis",
        ));
    }
    let mut operations = Vec::new();
    let mut site_tests = 0_u64;
    for a in &candidates[0] {
        for b in &candidates[1] {
            for d in &candidates[2] {
                ctx.check_cancelled()?;
                let rotation = std::array::from_fn(|i| [a[i], b[i], d[i]]);
                match validate_rotation(c, rotation) {
                    Ok(_) => {}
                    Err(QError::InvalidInput { field, .. }) if field == "symmetry.rotation" => {
                        continue;
                    }
                    Err(e) => return Err(e),
                }
                let image = rotation.map(|row| dot(row.map(f64::from), wrapped[anchor]));
                for (target, site) in c.sites().iter().enumerate() {
                    ctx.check_cancelled()?;
                    if site.z != c.sites()[anchor].z {
                        continue;
                    }
                    let translation = std::array::from_fn(|i| wrapped[target][i] - image[i]);
                    let op = Operation {
                        rotation,
                        translation: Lattice::wrap(translation, c.periodic())?,
                    };
                    if operations.iter().any(|old| same(*old, op, c.periodic())) {
                        continue;
                    }
                    if site_tests == limits.site_tests {
                        return Err(unsupported("site-test limit exceeded; raise site_tests"));
                    }
                    site_tests += 1;
                    if matches_sites(ctx, c, op, tolerance.as_bohr())? {
                        if operations.len() == 384 {
                            return Err(unsupported(
                                "more than 384 cell-preserving operations; use a smaller unit cell",
                            ));
                        }
                        operations.push(op);
                    }
                }
            }
        }
    }
    // No approximate generator closure: validate each operation and the full set.
    let validated = validate_group(ctx, c, &operations, tolerance)?;
    if operations.is_empty() {
        return Err(invalid(
            "symmetry.search",
            "identity was not resolved in the candidate search",
        ));
    }
    Ok(Detection {
        operations: validated.operations,
        vector_trials: trials,
        rotation_trials: rotations,
        site_tests,
    })
}

fn candidate_columns(
    ctx: &Ctx,
    basis: [[f64; 3]; 3],
    bounds: [[i32; 3]; 3],
) -> Result<[Vec<[i32; 3]>; 3]> {
    let mut candidates: [Vec<[i32; 3]>; 3] = std::array::from_fn(|_| Vec::new());
    for column in 0..3 {
        let [bx, by, bz] = bounds[column];
        let expected = dot(basis[column], basis[column]);
        for x in -bx..=bx {
            for y in -by..=by {
                for z in -bz..=bz {
                    ctx.check_cancelled()?;
                    let v = [x, y, z];
                    let cart = physical(basis, v);
                    if (dot(cart, cart) - expected).abs() <= 1e-10 * expected {
                        candidates[column].push(v);
                    }
                }
            }
        }
    }
    Ok(candidates)
}

fn search_bounds(c: &Crystal) -> Result<([[i32; 3]; 3], u64)> {
    let basis = c.lattice().vectors_bohr();
    let lengths = basis.map(norm);
    let dual_lengths = c
        .lattice()
        .reciprocal_vectors()
        .map(|v| norm(v) / std::f64::consts::TAU);
    let mut bounds = [[0_i32; 3]; 3];
    let mut trials = 0_u64;
    for column in 0..3 {
        let mut size = 1_u64;
        for (axis, &dual) in dual_lengths.iter().enumerate() {
            if c.periodic()[axis] == c.periodic()[column] {
                // |v_i| <= ||dual_i|| ||A v||. The norm can exceed ||a_j||
                // slightly under the existing 1e-10 metric tolerance. Ceil plus
                // a relative numerical margin avoids cutting off boundary vectors.
                let bound = (dual * lengths[column] * (1.0 + 1e-10)).ceil();
                if !bound.is_finite() || bound > 1024.0 {
                    return Err(unsupported(
                        "integer search bounds exceed 1024; reduce the input cell basis before detection",
                    ));
                }
                #[allow(clippy::cast_possible_truncation)]
                // Finite nonnegative integer, bounded above.
                {
                    bounds[column][axis] = bound as i32;
                }
            }
            size *= u64::try_from(2 * bounds[column][axis] + 1)
                .map_err(|_| unsupported("invalid search extent"))?;
        }
        trials = trials
            .checked_add(size)
            .ok_or_else(|| unsupported("vector trial count overflow"))?;
    }
    Ok((bounds, trials))
}

fn anchor(ctx: &Ctx, c: &Crystal, wrapped: &[[f64; 3]]) -> Result<usize> {
    let mut counts = [0_usize; qemicore_mol::element::MAX_Z as usize + 1];
    for site in c.sites() {
        ctx.check_cancelled()?;
        counts[site.z as usize] += 1;
    }
    let mut best = 0;
    for a in 0..c.sites().len() {
        ctx.check_cancelled()?;
        let b = best;
        let order = {
            let za = c.sites()[a].z as usize;
            let zb = c.sites()[b].z as usize;
            counts[za].cmp(&counts[zb]).then(za.cmp(&zb)).then_with(|| {
                (0..3)
                    .map(|i| wrapped[a][i].total_cmp(&wrapped[b][i]))
                    .find(|o| !o.is_eq())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        };
        if order.is_lt() {
            best = a;
        }
    }
    Ok(best)
}

fn physical(basis: [[f64; 3]; 3], v: [i32; 3]) -> [f64; 3] {
    std::array::from_fn(|axis| dot(v.map(f64::from), basis.map(|a| a[axis])))
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}
fn norm(v: [f64; 3]) -> f64 {
    v.iter().fold(0.0_f64, |n, x| n.hypot(*x))
}
fn unsupported(message: &str) -> QError {
    QError::Unsupported {
        what: format!("native symmetry search: {message}"),
        hint: None,
    }
}
