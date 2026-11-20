//! Shared plumbing for the opt-in Hessian modules: displacing a geometry along
//! an arbitrary Cartesian direction, calling a gradient oracle with the same
//! validation [`super::build`] applies, and the mass-weighted, rigid-projected
//! frame every lowest-mode or per-mode quantity is defined in.
//!
//! Kept in one place because each consumer (carried symmetry, Richardson
//! columns, Hessian-vector products, O1NumHess, frequency uncertainty) needs
//! the same three facts to agree: which coordinates are moved, which gradient
//! length is accepted, and which six directions are not vibrations.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::ELECTRON_MASSES_PER_U;
use qemicore_common::{QError, Result};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;

use crate::project::RigidModes;

/// Flattened Cartesian coordinates in Bohr, atom-major.
pub(crate) fn flatten(mol: &Molecule) -> Vec<f64> {
    mol.atoms
        .iter()
        .flat_map(|a| [a.position.x, a.position.y, a.position.z])
        .collect()
}

/// `mol` moved by `scale · direction`, with charge and multiplicity kept.
///
/// # Errors
/// Refuses a direction of the wrong length, a nonfinite moved coordinate, and
/// any molecule construction failure.
pub(crate) fn displace(mol: &Molecule, direction: &[f64], scale: f64) -> Result<Molecule> {
    if direction.len() != 3 * mol.atoms.len() {
        return Err(QError::InvalidInput {
            field: "hessian.direction".into(),
            message: format!(
                "expected {} Cartesian components, got {}",
                3 * mol.atoms.len(),
                direction.len()
            ),
        });
    }
    let mut atoms = Vec::with_capacity(mol.atoms.len());
    for (index, source) in mol.atoms.iter().enumerate() {
        let p = [
            source.position.x + scale * direction[3 * index],
            source.position.y + scale * direction[3 * index + 1],
            source.position.z + scale * direction[3 * index + 2],
        ];
        if p.iter().any(|v| !v.is_finite()) {
            return Err(QError::InvalidInput {
                field: "hessian.direction".into(),
                message: "a displaced coordinate is not finite".into(),
            });
        }
        atoms.push(Atom {
            z: source.z,
            position: Point::bohr(p[0], p[1], p[2]),
        });
    }
    Molecule::new(atoms, mol.charge, mol.multiplicity)
}

/// The flattened gradient of `energy_gradient` at `mol`, validated exactly as
/// [`super::build`] validates each of its displaced gradients.
///
/// # Errors
/// Propagates the oracle's failure and cancellation; refuses a gradient of the
/// wrong length and nonfinite energies or components.
pub(crate) fn gradient<F>(ctx: &Ctx, mol: &Molecule, energy_gradient: &F) -> Result<Vec<f64>>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)> + ?Sized,
{
    let (energy, gradient) = energy_gradient(ctx, mol)?;
    ctx.check_cancelled()?;
    finite(energy, "gradient oracle energy")?;
    if gradient.len() != mol.atoms.len() {
        return Err(QError::InvalidInput {
            field: "gradient".into(),
            message: format!(
                "the energy-and-gradient closure returned {} triples for {} atoms",
                gradient.len(),
                mol.atoms.len()
            ),
        });
    }
    gradient
        .iter()
        .flatten()
        .map(|v| finite(*v, "gradient oracle component"))
        .collect()
}

/// Refuse a nonfinite value with a message naming the operation.
pub(crate) fn finite(value: f64, operation: &str) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(QError::Numeric {
            operation: operation.into(),
            message: "nonfinite value".into(),
        })
    }
}

/// Per-atom masses in electron masses, from explicit u masses or the element
/// table — the same lookup [`crate::vibrations`] uses.
///
/// # Errors
/// Propagates invalid explicit masses and elements outside the table.
pub(crate) fn masses_au(mol: &Molecule, masses_u: Option<&[f64]>) -> Result<Vec<f64>> {
    Ok(qemicore_mol::molecule::masses_u(mol, masses_u)?
        .into_iter()
        .map(|m| m * ELECTRON_MASSES_PER_U)
        .collect())
}

/// `M^{-1/2} H M^{-1/2}` for a Cartesian matrix and per-atom masses.
pub(crate) fn mass_weight(hessian: &Matrix<f64>, masses: &[f64]) -> Matrix<f64> {
    let n = hessian.rows();
    let roots: Vec<f64> = masses.iter().map(|m| m.sqrt()).collect();
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out.set(i, j, hessian.get(i, j) / (roots[i / 3] * roots[j / 3]));
        }
    }
    out
}

/// `P A P` with `P` the projector off `modes`, symmetrized to the last ulp.
///
/// # Errors
/// Propagates matrix-product shape failures.
pub(crate) fn project(a: &Matrix<f64>, modes: &RigidModes) -> Result<Matrix<f64>> {
    let p = modes.projector();
    let mut out = p.matmul(a)?.matmul(&p)?;
    symmetrize(&mut out);
    Ok(out)
}

/// `P A P` for an explicit projector, symmetrized.
///
/// # Errors
/// Propagates matrix-product shape failures.
pub(crate) fn project_with(a: &Matrix<f64>, p: &Matrix<f64>) -> Result<Matrix<f64>> {
    let mut out = p.matmul(a)?.matmul(p)?;
    symmetrize(&mut out);
    Ok(out)
}

/// Replace a nearly symmetric matrix by its symmetric part, in place.
pub(crate) fn symmetrize(a: &mut Matrix<f64>) {
    let n = a.rows();
    for i in 0..n {
        for j in (i + 1)..n {
            let mean = 0.5 * (a.get(i, j) + a.get(j, i));
            a.set(i, j, mean);
            a.set(j, i, mean);
        }
    }
}

/// `A v` for a dense square matrix.
pub(crate) fn mat_vec(a: &Matrix<f64>, v: &[f64]) -> Vec<f64> {
    (0..a.rows())
        .map(|i| (0..a.cols()).map(|j| a.get(i, j) * v[j]).sum())
        .collect()
}

/// Euclidean inner product.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Euclidean norm.
pub(crate) fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Remove from `v` its components along each (orthonormal) vector of `basis`,
/// twice: classical Gram–Schmidt repeated once is as stable as modified
/// Gram–Schmidt for the handful of vectors these subspaces hold.
pub(crate) fn orthogonalize(v: &mut [f64], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for b in basis {
            let overlap = dot(b, v);
            for (x, y) in v.iter_mut().zip(b) {
                *x -= overlap * y;
            }
        }
    }
}

/// The eigen-decomposition of a symmetric matrix solved at unit scale, as
/// [`crate::vibrations`] does: the Jacobi solver's stopping threshold is
/// absolute, and mass-weighted force constants are `1e-6`-sized.
///
/// # Errors
/// Propagates [`qemicore_tensor::linalg::eigh`] failures and nonfinite input.
pub(crate) fn eigh_scaled(ctx: &Ctx, a: &Matrix<f64>) -> Result<(Vec<f64>, Matrix<f64>)> {
    if !a.all_finite() {
        return Err(QError::Numeric {
            operation: "hessian eigen-decomposition".into(),
            message: "nonfinite matrix".into(),
        });
    }
    let mut scale = a.max_abs();
    if scale == 0.0 {
        scale = 1.0;
    }
    let n = a.rows();
    let mut scaled = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            scaled.set(i, j, a.get(i, j) / scale);
        }
    }
    symmetrize(&mut scaled);
    let (mut values, vectors) = qemicore_tensor::linalg::eigh(ctx, &scaled)?;
    for v in &mut values {
        *v *= scale;
    }
    Ok((values, vectors))
}
