//! Population analysis: partitioning electrons among atoms.
//!
//! # There is no right answer, and that is the first thing to say
//!
//! An atomic charge is **not an observable**. The electron density is; how much
//! of it "belongs" to each nucleus is a choice of partitioning, and different
//! defensible choices give different numbers for the same exact density. Every
//! scheme here is a convention, and the convention is reported alongside the
//! number because a charge without its scheme is not interpretable.
//!
//! This is why [`Populations`] carries no error term. An error term states a
//! deviation from a true value, and there is no true value to deviate from —
//! emitting one would imply a precision that the concept does not have. The
//! honest statement is the scheme's name and its known pathologies, which is
//! what this module reports.
//!
//! # Mulliken's specific pathology, stated because it is severe
//!
//! Mulliken splits the overlap population evenly between the two centres,
//! regardless of how different they are. That is arbitrary, and it degrades
//! badly as the basis grows: diffuse functions centred on one atom acquire
//! amplitude near another, and the charges can drift without limit as the basis
//! approaches completeness. Mulliken charges from different basis sets are not
//! comparable, and Mulliken charges in a large or diffuse basis can be
//! qualitatively wrong — not merely imprecise.
//!
//! Löwdin symmetrically orthogonalizes first, which removes the arbitrary even
//! split and is markedly better behaved with basis size. It is not a cure: the
//! partitioning is still a convention.
//!
//! # What is not here
//!
//! **Dipole moments and higher multipoles** live in [`mod@crate::dipole`],
//! [`mod@crate::quadrupole`] and [`mod@crate::multipole`], using the native
//! position-moment integral operators. They are distinct from atomic partitions.
//!
//! **Hirshfeld, CM5, CHELPG and RESP**, the schemes that are actually wanted
//! for force-field parameterization, all live elsewhere: the ESP fits in
//! [`mod@crate::esp`], the CM5 correction in [`crate::cm5`], and the Hirshfeld
//! partition itself in the workflow crate, because it needs the integration
//! grid and the spherical reference atoms the mean-field layer owns.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

pub mod owned;

#[cfg(test)]
mod tests;

/// Atomic populations and charges under one partitioning scheme.
#[derive(Debug, Clone, PartialEq)]
pub struct Populations {
    /// Which convention produced these numbers. Not decoration: a charge
    /// without its scheme cannot be compared with anything.
    pub scheme: &'static str,
    /// Gross atomic population per atom, in electrons.
    pub populations: Vec<f64>,
    /// Partial charge per atom: nuclear charge minus population.
    pub charges: Vec<f64>,
}

impl Populations {
    /// Sum of the charges, which must be the molecular charge.
    ///
    /// A conservation law rather than a diagnostic: every partitioning divides
    /// the *same* electron count, so however arbitrary the division, the total
    /// is fixed. A scheme that violates it has a bug, not a different opinion.
    #[must_use]
    pub fn total_charge(&self) -> f64 {
        self.charges.iter().sum()
    }
}

/// Only the AO layout is needed: no primitive-integral domain is imposed.
fn shell_size(shell: &qemicore_basis::Shell) -> Result<usize> {
    let l = usize::try_from(shell.l).map_err(|_| numeric("shell size overflow"))?;
    let size = if shell.pure {
        l.checked_mul(2).and_then(|v| v.checked_add(1))
    } else {
        l.checked_add(1)
            .and_then(|a| l.checked_add(2).and_then(|b| a.checked_mul(b)))
            .map(|v| v / 2)
    };
    size.ok_or_else(|| numeric("shell size overflow"))
}

fn function_count(basis: &BasisSet) -> Result<usize> {
    let mut n = 0_usize;
    for shell in &basis.shells {
        n = n
            .checked_add(shell_size(shell)?)
            .ok_or_else(|| numeric("basis size overflow"))?;
    }
    if n == 0 {
        return Err(numeric("population analysis needs a nonempty AO layout"));
    }
    Ok(n)
}

/// Common tail: turn per-function gross populations into per-atom charges.
fn assemble(
    ctx: Option<&Ctx>,
    scheme: &'static str,
    per_function: &[f64],
    basis: &BasisSet,
    mol: &Molecule,
) -> Result<Populations> {
    let n = function_count(basis)?;
    if n != per_function.len() {
        return Err(QError::Numeric {
            operation: "population".into(),
            message: format!(
                "{} basis functions in the shell list against {} populations",
                n,
                per_function.len()
            ),
        });
    }

    let mut populations = vec![0.0; mol.len()];
    // Accumulated in function order, so the result is a function of the inputs
    // alone rather than of how the work was scheduled.
    let mut function = 0;
    for shell in &basis.shells {
        if let Some(ctx) = ctx {
            ctx.check_cancelled()?;
        }
        let atom = shell.atom;
        if atom >= mol.len() {
            return Err(QError::Numeric {
                operation: "population".into(),
                message: format!(
                    "basis function {function} is centred on atom {atom}, but the \
                     molecule has {} atoms",
                    mol.len()
                ),
            });
        }
        // Functions are contiguous within a shell, not necessarily within an
        // atom. Preserve the established AO-order accumulation exactly.
        for _ in 0..shell_size(shell)? {
            populations[atom] = finite(populations[atom] + per_function[function])?;
            function += 1;
        }
    }

    let charges = populations
        .iter()
        .enumerate()
        .map(|(atom, population)| finite(f64::from(mol.atoms[atom].z) - population))
        .collect::<Result<Vec<_>>>()?;
    finite(populations.iter().sum())?;
    finite(charges.iter().sum())?;

    Ok(Populations {
        scheme,
        populations,
        charges,
    })
}

/// Mulliken population analysis.
///
/// `density` is the **total** density matrix — both spins — and `overlap` the AO
/// overlap. The gross population of function `μ` is `(PS)_μμ`, and the atomic
/// population is the sum over the functions centred on that atom.
///
/// See the module docs for why the number is a convention rather than a
/// measurement, and for the basis-set pathology that makes Mulliken charges
/// incomparable across basis sets.
///
/// # Errors
/// Returns [`QError::Numeric`] if the matrices are not square and conforming, or
/// if the basis and molecule disagree about atom ownership. Nonfinite input,
/// empty/overflowing AO layouts and nonfinite arithmetic are also refused.
pub fn mulliken(
    density: &Matrix<f64>,
    overlap: &Matrix<f64>,
    basis: &BasisSet,
    mol: &Molecule,
) -> Result<Populations> {
    mulliken_impl(None, density, overlap, basis, mol)
}

fn mulliken_impl(
    ctx: Option<&Ctx>,
    density: &Matrix<f64>,
    overlap: &Matrix<f64>,
    basis: &BasisSet,
    mol: &Molecule,
) -> Result<Populations> {
    let nbf = check_square(density, overlap, basis)?;

    // Only the diagonal of PS is needed, so the full product is never formed:
    // an nbf x nbf allocation to read nbf numbers off it.
    let mut gross = vec![0.0; nbf];
    for (mu, entry) in gross.iter_mut().enumerate() {
        if let Some(ctx) = ctx {
            ctx.check_cancelled()?;
        }
        let mut acc = 0.0;
        for nu in 0..nbf {
            acc += density.get(mu, nu) * overlap.get(nu, mu);
        }
        *entry = finite(acc)?;
    }
    assemble(ctx, "mulliken", &gross, basis, mol)
}

/// Löwdin population analysis.
///
/// Symmetrically orthogonalizes the basis first: the gross population of
/// function `μ` is `(S^½ P S^½)_μμ`. That removes Mulliken's arbitrary even
/// split of the overlap population and behaves far better as the basis grows,
/// which is why it is the one to prefer when only one is reported.
///
/// # Errors
/// Returns [`QError::Numeric`] on non-conforming matrices, and propagates
/// failure from the symmetric eigendecomposition of the overlap. Nonfinite
/// inputs/intermediates/output and malformed AO layouts are refused.
pub fn lowdin(
    ctx: &Ctx,
    density: &Matrix<f64>,
    overlap: &Matrix<f64>,
    basis: &BasisSet,
    mol: &Molecule,
) -> Result<Populations> {
    ctx.check_cancelled()?;
    let nbf = check_square(density, overlap, basis)?;
    let root = sqrt_sym(ctx, overlap)?;

    // (S^½ P S^½)_μμ, diagonal only. Formed as one intermediate rather than two
    // because the middle product is needed in full either way.
    let mut half = Matrix::zeros(nbf, nbf);
    for i in 0..nbf {
        ctx.check_cancelled()?;
        for j in 0..nbf {
            if j.is_multiple_of(32) {
                ctx.check_cancelled()?;
            }
            let mut acc = 0.0;
            for k in 0..nbf {
                acc += root.get(i, k) * density.get(k, j);
            }
            half.set(i, j, finite(acc)?);
        }
    }
    let mut gross = vec![0.0; nbf];
    for (i, entry) in gross.iter_mut().enumerate() {
        ctx.check_cancelled()?;
        let mut acc = 0.0;
        for k in 0..nbf {
            acc += half.get(i, k) * root.get(k, i);
        }
        *entry = finite(acc)?;
    }
    ctx.check_cancelled()?;
    assemble(Some(ctx), "lowdin", &gross, basis, mol)
}

/// Spin populations: the unpaired electron density, per atom.
///
/// `alpha` and `beta` are the two spin densities. The per-atom spin population
/// is the Mulliken population of their *difference*, which is what "where is the
/// radical" means quantitatively — and the number a broken-symmetry calculation
/// on a transition-metal cluster exists to produce.
///
/// # Errors
/// As [`mulliken`].
pub fn spin_populations(
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
    overlap: &Matrix<f64>,
    basis: &BasisSet,
    mol: &Molecule,
) -> Result<Vec<f64>> {
    spin_impl(None, alpha, beta, overlap, basis, mol)
}

fn spin_impl(
    ctx: Option<&Ctx>,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
    overlap: &Matrix<f64>,
    basis: &BasisSet,
    mol: &Molecule,
) -> Result<Vec<f64>> {
    let nbf = check_square(alpha, overlap, basis)?;
    if beta.rows() != nbf || beta.cols() != nbf {
        return Err(QError::Numeric {
            operation: "spin_population".into(),
            message: "the two spin densities have different dimensions".into(),
        });
    }
    if !beta.all_finite() {
        return Err(numeric("beta density contains a nonfinite value"));
    }
    // Same subtraction/product/addition order as the former materialized
    // difference followed by Mulliken, without an extra nbf-by-nbf allocation.
    let mut gross = vec![0.; nbf];
    for (i, entry) in gross.iter_mut().enumerate() {
        if let Some(ctx) = ctx {
            ctx.check_cancelled()?;
        }
        let mut acc = 0.;
        for j in 0..nbf {
            let difference = finite(alpha.get(i, j) - beta.get(i, j))?;
            acc += difference * overlap.get(j, i);
        }
        *entry = finite(acc)?;
    }
    // The "charge" of a spin density is `Z - population`, which is meaningless
    // here, so only the populations are returned.
    Ok(assemble(ctx, "mulliken", &gross, basis, mol)?.populations)
}

/// `S^½` for a symmetric positive-definite overlap.
///
/// `qemicore_tensor::linalg` has `sqrt_inv_sym` — the *inverse* root, for
/// canonical orthogonalization — and not this one. Written here rather than
/// added there because this is the property layer's shared root convention for
/// Löwdin populations and Löwdin-Wiberg bond indices.
///
/// # Errors
/// Returns [`QError::Numeric`] if the overlap has a negative eigenvalue, which
/// means it is not an overlap matrix.
pub(crate) fn sqrt_sym(ctx: &Ctx, s: &Matrix<f64>) -> Result<Matrix<f64>> {
    let (values, vectors) = qemicore_tensor::linalg::eigh(ctx, s)?;
    let n = s.rows();

    let mut scaled = Matrix::zeros(n, n);
    for (k, value) in values.iter().enumerate() {
        ctx.check_cancelled()?;
        finite(*value)?;
        // A genuinely negative eigenvalue means the input is not an overlap
        // matrix; a tiny negative one is rounding on a near-singular basis and
        // is clamped, because the alternative is a NaN propagating into charges
        // that still sum correctly.
        if *value < -1e-10 {
            return Err(QError::Numeric {
                operation: "sqrt_sym".into(),
                message: format!(
                    "overlap eigenvalue {value:e} is negative; this is not an \
                     overlap matrix"
                ),
            });
        }
        let root = value.max(0.0).sqrt();
        for i in 0..n {
            scaled.set(i, k, finite(vectors.get(i, k) * root)?);
        }
    }

    // S^½ = U diag(√λ) Uᵀ
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..n {
            let mut acc = 0.0;
            for k in 0..n {
                acc += scaled.get(i, k) * vectors.get(j, k);
            }
            out.set(i, j, finite(acc)?);
        }
    }
    Ok(out)
}

fn check_square(density: &Matrix<f64>, overlap: &Matrix<f64>, basis: &BasisSet) -> Result<usize> {
    let nbf = function_count(basis)?;
    for (name, matrix) in [("density", density), ("overlap", overlap)] {
        if matrix.rows() != nbf || matrix.cols() != nbf {
            return Err(QError::Numeric {
                operation: "population".into(),
                message: format!(
                    "the {name} matrix is {}x{}, not {nbf}x{nbf}",
                    matrix.rows(),
                    matrix.cols()
                ),
            });
        }
        if !matrix.all_finite() {
            return Err(numeric(&format!(
                "{name} matrix contains a nonfinite value"
            )));
        }
    }
    Ok(nbf)
}

fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(numeric("nonfinite population arithmetic"))
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "population".into(),
        message: message.into(),
    }
}
