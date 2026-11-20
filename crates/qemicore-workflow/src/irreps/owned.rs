//! Native label output lifetime, independent of grid and matrix scratch.
use super::{BasisSet, Ctx, GridSettings, Labels, Matrix, Molecule, QError, Result, Symmetry};
use qemicore_basis::view::GaussianBasis;

/// Complete labels with non-cloneable, independent parent funding.
#[derive(Debug)]
pub struct Owned {
    value: Labels,
    memory: Ctx,
}

impl Owned {
    /// Borrow labels without releasing funding.
    pub fn value(&self) -> &Labels {
        &self.value
    }
    /// Transfer the value and funding to an enclosing owner.
    pub fn into_parts(self) -> (Labels, Ctx) {
        (self.value, self.memory)
    }
    /// Explicitly transfer subsequent storage responsibility to the caller.
    pub fn into_value(self) -> Labels {
        self.value
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "irreps.owned".into(),
        message: message.into(),
    }
}

fn number(value: usize) -> Result<u64> {
    u64::try_from(value).map_err(|_| invalid("storage size overflow"))
}

/// Label headers, short native strings and twofold vector capacity.
/// # Errors
/// Refuses checked overflow and non-addressable allocations.
pub fn output_bytes(orbitals: usize) -> Result<u64> {
    number(orbitals)?
        .checked_mul(64)
        .and_then(|n| n.checked_add(4096))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("output size overflow"))
}

/// Complete grid, transformed points, eight overlap matrices and both AO tables.
/// Caller-owned molecule/basis/coefficients/symmetry and retained labels are
/// additional. Counts bound all geometry motion; no process-RSS claim is made.
/// # Errors
/// Refuses malformed geometry/basis/grid dimensions and checked overflow.
pub fn workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    grid: GridSettings,
) -> Result<u64> {
    ctx.check_cancelled()?;
    mol.validate()?;
    for atom in &mol.atoms {
        ctx.check_cancelled()?;
        atom.symbol()?;
        if ![atom.position.x, atom.position.y, atom.position.z]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(invalid("finite nuclear coordinates required"));
        }
    }
    let view = GaussianBasis::new(ctx, basis)?;
    if view.shells().iter().any(|s| s.atom >= mol.len()) {
        return Err(invalid("Gaussian atom owner is outside the molecule"));
    }
    let n = number(view.dimension())?;
    let a = number(mol.len())?;
    let p = grid.max_points(mol.len())?;
    let degree = u64::from(grid.angular_degree.max(5));
    let angular = (degree / 2 + 1).checked_mul(degree + 1);
    let sampler =
        qemicore_dft::basis_eval::workspace_bytes(ctx, basis, p.min(super::CHUNK), false)?;
    // Grid vectors have twofold capacity (96 bytes/point); transformed points
    // use exact-size collection (24). Angular/radial/partition scratch follows
    // the existing fuzzy-cell source layout, without population-channel tiles.
    let parts = [
        number(p)?.checked_mul(120),
        angular.and_then(|v| v.checked_mul(160)),
        a.checked_mul(a).and_then(|v| v.checked_mul(16)),
        a.checked_mul(512),
        number(grid.radial)?.checked_mul(32),
        n.checked_mul(n).and_then(|v| v.checked_mul(64)),
        sampler.checked_mul(2),
        n.checked_mul(16),
        Some(8192),
    ];
    parts
        .into_iter()
        .try_fold(0_u64, |s, v| s.checked_add(v?))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("workspace size overflow"))
}

pub(super) fn validate(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    c: &Matrix<f64>,
    symmetry: &Symmetry,
    grid: GridSettings,
) -> Result<()> {
    workspace_bytes(ctx, mol, basis, grid)?;
    if c.rows() != basis.n_functions() || !c.all_finite() {
        return Err(invalid("finite conforming orbital coefficients required"));
    }
    if symmetry.operations.len() != symmetry.abelian.order()
        || ![symmetry.origin.x, symmetry.origin.y, symmetry.origin.z]
            .iter()
            .all(|v| v.is_finite())
        || symmetry
            .operations
            .iter()
            .zip(symmetry.abelian.operations())
            .any(|(op, spec)| {
                op.spec != *spec
                    || !op.matrix.iter().flatten().all(|v| v.is_finite())
                    || !orthogonal(&op.matrix)
                    || (*spec == qemicore_mol::symmetry::OperationSpec::Identity
                        && (0..3).any(|i| {
                            (0..3).any(|j| {
                                (op.matrix[i][j] - if i == j { 1. } else { 0. }).abs() > 1e-8
                            })
                        }))
                    || op.permutation.len() != mol.len()
                    || op
                        .permutation
                        .iter()
                        .enumerate()
                        .any(|(i, &a)| a >= mol.len() || op.permutation[..i].contains(&a))
            })
    {
        return Err(invalid(
            "finite ordered abelian operations and atom permutations required",
        ));
    }
    Ok(())
}

fn orthogonal(matrix: &[[f64; 3]; 3]) -> bool {
    (0..3).all(|i| {
        (0..3).all(|j| {
            let dot: f64 = (0..3).map(|k| matrix[i][k] * matrix[j][k]).sum();
            (dot - if i == j { 1. } else { 0. }).abs() <= 1e-8
        })
    })
}

/// Existing label arithmetic with complete temporary and independent output funding.
/// # Errors
/// Propagates malformed/scientific errors, memory exhaustion and cancellation,
/// including final owner-stage exit. No partial result is returned.
pub fn label(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    c: &Matrix<f64>,
    symmetry: &Symmetry,
    grid: GridSettings,
) -> Result<Owned> {
    validate(ctx, mol, basis, c, symmetry, grid)?;
    let peak = workspace_bytes(ctx, mol, basis, grid)?;
    let output = output_bytes(c.cols())?;
    ctx.memory().check(
        peak.checked_add(output)
            .ok_or_else(|| invalid("peak overflow"))?,
    )?;
    let memory = ctx.reserve_memory(output)?;
    let value = {
        let work = ctx.reserve_memory(peak)?;
        let stage = work.stage("properties/irreps-owned");
        stage.check_cancelled()?;
        let value = super::label(stage.ctx(), mol, basis, c, symmetry, grid);
        drop(stage);
        ctx.check_cancelled()?;
        value?
    };
    Ok(Owned { value, memory })
}

#[cfg(test)]
mod tests;
