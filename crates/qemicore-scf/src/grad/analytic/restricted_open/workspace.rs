//! Shape-only conservative admission, independent of worker count.
use super::{BasisSet, Ctx, Molecule, Result, invalid, validate_basis};

/// Additional storage beyond the caller's live ROHF state.
#[derive(Debug, Clone, Copy)]
pub struct WorkPlan {
    /// Retained gradient components, rounded up to at least one MiB.
    pub output_bytes: u64,
    /// Matrices, integral-direct and all concurrent derivative-pair scratch.
    pub workspace_bytes: u64,
    /// Output plus scratch; checked before any gradient allocation.
    pub required_bytes: u64,
}

/// Plan native gradient storage for validated atom-attached s-through-i shells.
///
/// This deliberately bounds *every* derivative bra pair concurrently; it does
/// not depend on Rayon worker count or promise a measured resident-set peak.
/// No four-index AO array is allocated. Cartesian shell-local blocks and pure
/// transforms are covered even when the basis stores fewer pure functions.
///
/// # Errors
/// Refuses malformed input, overflow and cancellation.
pub fn work_plan(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<WorkPlan> {
    validate_basis(ctx, mol, basis)?;
    let n = basis.n_functions() as u64;
    let ns = basis.shells.len() as u64;
    let atoms = mol.len() as u64;
    let l = u64::from(basis.shells.iter().map(|s| s.l).max().unwrap_or(0));
    let primitives = basis
        .shells
        .iter()
        .map(|s| s.exponents.len() as u64)
        .max()
        .unwrap_or(0);
    let cart = (l + 1) * (l + 2) / 2;
    let pairs = mul(&[ns, add(&[ns, 1])?])? / 2;
    // PairData retains three Hermite tables per primitive pair. Four copies
    // cover both distributions, vector capacities and their scalar metadata.
    let tables = mul(&[
        4,
        primitives,
        primitives,
        add(&[mul(&[3, l + 2, l + 3, 2 * l + 4, 8])?, 256])?,
    ])?;
    // Three centre blocks coexist; transformations temporarily retain their
    // Cartesian sources. R is rank four, G is ket-pair by Hermite triplet;
    // ket-factor lists allow doubled Vec capacities at 32 bytes per tuple.
    let blocks = mul(&[32, cart, cart, cart, cart, 8])?;
    let r = mul(&[4 * l + 2, 4 * l + 2, 4 * l + 2, 4 * l + 2, 8])?;
    let g = mul(&[cart, cart, 2 * l + 2, 2 * l + 2, 2 * l + 2, 8])?;
    let factors = mul(&[64, cart, cart, 2 * l + 1, 2 * l + 1, 2 * l + 1])?;
    let pair_scratch = add(&[1 << 20, tables, blocks, r, g, factors, mul(&[atoms, 24])?])?;
    let concurrent = mul(&[pairs, pair_scratch])?;
    // 64 direct-build slots, two spins, J/K, plus retained/temporary matrices.
    let matrices = mul(&[304, n, n, 8])?;
    let nuclear = mul(&[12, add(&[atoms, 1])?, cart, cart, 8])?;
    let workspace_bytes = add(&[concurrent, matrices, nuclear, mul(&[atoms, 256])?])?;
    let output_bytes = mul(&[atoms, 24])?.max(1 << 20);
    let required_bytes = add(&[output_bytes, workspace_bytes])?;
    if isize::try_from(required_bytes).is_err() {
        return Err(invalid("gradient workspace exceeds addressable storage"));
    }
    Ok(WorkPlan {
        output_bytes,
        workspace_bytes,
        required_bytes,
    })
}

fn mul(values: &[u64]) -> Result<u64> {
    values
        .iter()
        .try_fold(1_u64, |a, &b| a.checked_mul(b))
        .ok_or_else(|| invalid("gradient workspace overflow"))
}
fn add(values: &[u64]) -> Result<u64> {
    values
        .iter()
        .try_fold(0_u64, |a, &b| a.checked_add(b))
        .ok_or_else(|| invalid("gradient workspace overflow"))
}
