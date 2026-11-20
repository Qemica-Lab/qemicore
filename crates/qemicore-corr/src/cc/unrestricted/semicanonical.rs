//! Semicanonical orbitals: what `(T)` needs of a determinant that is not a
//! canonical UHF solution.
//!
//! The non-iterative triples formula divides by sums of orbital energies,
//! which presumes that each spin's Fock matrix is diagonal within the
//! occupied orbitals and within the virtual ones. ROHF orbitals do not give
//! that: there is one orbital set, and the two Fock matrices
//! `F_σ = h + J[P_α + P_β] − K[P_σ]` are diagonal in neither spin. Watts,
//! Gauss and Bartlett's remedy is to rotate the orbitals of each spin
//! separately, within the occupied space and within the virtual space, until
//! those blocks of that spin's Fock matrix are diagonal:
//!
//! ```text
//! C^σ_occ ← C^σ_occ U^σ_o,    U^σ_oᵀ f^σ_oo U^σ_o = diag(ε^σ_i)
//! C^σ_vir ← C^σ_vir U^σ_v,    U^σ_vᵀ f^σ_vv U^σ_v = diag(ε^σ_a)
//! ```
//!
//! The determinant is unchanged — each spin's occupied space is rotated
//! within itself — so the reference energy, `⟨S²⟩` and the CCSD energy are
//! the ROHF ones. What changes is that α and β now have different orbitals,
//! as in UHF, and that the denominators of `(T)` are defined. What does not
//! change is the occupied–virtual block `f^σ_ia`, which no rotation of this
//! kind removes: the triples formula then carries one more term, in
//! `f_ia t_jk^bc` (`super::triples::run_semicanonical`).
//!
//! # Frozen core
//!
//! The frozen orbitals are left as they are, and only the correlated
//! occupied orbitals are rotated among themselves: the frozen core of the
//! semicanonical determinant is the frozen core of the ROHF one, the same
//! orbitals for both spins. The count given here must be the count the
//! coupled-cluster calculation is then run with; with another, the
//! correlated occupied block is not the one that was diagonalised, which
//! `(T)` measures and refuses.
//!
//! # What it accepts
//!
//! Any single determinant the unrestricted methods accept. For a canonical
//! UHF determinant the rotation is the identity up to the order and sign of
//! the orbitals and to rotations among degenerate ones, none of which
//! changes an energy.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use super::blocks::{ALPHA, BETA};
use super::system::{self, Shape};
use super::{Reference, SpinOrbitals};

/// Semicanonical orbitals of a single determinant.
#[derive(Debug, Clone)]
pub struct Semicanonical {
    /// The α orbitals, `nbf × nmo`, occupied columns first: the frozen
    /// columns as given, the correlated occupied and the virtual columns
    /// rotated among themselves.
    pub alpha: Matrix<f64>,
    /// The β orbitals, likewise.
    pub beta: Matrix<f64>,
    /// Occupied orbitals of each spin left unrotated.
    pub frozen_core: usize,
    /// Largest off-diagonal element of the correlated occupied and virtual
    /// blocks of either Fock matrix in the orbitals given, in Hartree: how
    /// far from semicanonical they were. Zero to rounding for canonical
    /// UHF orbitals.
    pub off_diagonal_before: f64,
}

impl Semicanonical {
    /// The determinant `original` describes, in these orbitals: the same
    /// Hamiltonian and occupations.
    #[must_use]
    pub fn reference<'a>(&'a self, original: &Reference<'a>) -> Reference<'a> {
        Reference {
            alpha: SpinOrbitals {
                coefficients: &self.alpha,
                occupied: original.alpha.occupied,
            },
            beta: SpinOrbitals {
                coefficients: &self.beta,
                occupied: original.beta.occupied,
            },
            ..*original
        }
    }
}

/// One spin's orbitals with the correlated occupied columns rotated to
/// diagonalise `f_oo` (`o × o`, row-major) and the virtual columns to
/// diagonalise `f_vv` (`v × v`); and the largest off-diagonal element of the
/// two blocks as given.
///
/// Each block is symmetrised before it is diagonalised, so that rounding in
/// how it was assembled is not mistaken for asymmetry.
///
/// # Errors
/// Propagates the eigensolver's failures and cancellation.
fn rotate(
    ctx: &Ctx,
    coefficients: &Matrix<f64>,
    shape: &Shape,
    spin: usize,
    f_oo: &[f64],
    f_vv: &[f64],
) -> Result<(Matrix<f64>, f64)> {
    let mut out = coefficients.clone();
    let mut off_diagonal = 0.0_f64;
    let blocks = [
        (shape.frozen, shape.spaces.o[spin], f_oo),
        (shape.occupied[spin], shape.spaces.v[spin], f_vv),
    ];
    for (first, count, block) in blocks {
        if count == 0 {
            continue;
        }
        let mut symmetric = Matrix::zeros(count, count);
        for p in 0..count {
            for q in 0..count {
                let value = 0.5 * (block[p * count + q] + block[q * count + p]);
                symmetric.set(p, q, value);
                if p != q {
                    off_diagonal = off_diagonal.max(value.abs());
                }
            }
        }
        let (_, vectors) = linalg::eigh(ctx, &symmetric)?;
        for row in 0..out.rows() {
            for new in 0..count {
                let mut acc = 0.0;
                for old in 0..count {
                    acc += coefficients.get(row, first + old) * vectors.get(old, new);
                }
                out.set(row, first + new, acc);
            }
        }
    }
    Ok((out, off_diagonal))
}

/// The semicanonical orbitals of the determinant `reference` describes, for
/// a coupled-cluster calculation with `frozen_core` frozen orbitals of each
/// spin.
///
/// Both Fock matrices are built from the determinant's own densities and the
/// dense integrals, as the unrestricted methods build them.
///
/// # Errors
/// Returns [`qemicore_common::QError::Unsupported`] and
/// [`qemicore_common::QError::InvalidInput`] for what
/// [`super::ccsd::run`] refuses about the reference and the frozen core,
/// [`qemicore_common::QError::Numeric`] for a Fock matrix that is not
/// finite, and propagates cancellation.
pub fn orbitals(
    ctx: &Ctx,
    reference: &Reference<'_>,
    frozen_core: Option<usize>,
) -> Result<Semicanonical> {
    let ctx = ctx.child("corr/semicanonical");
    ctx.check_cancelled()?;
    let shape = system::shape(reference, frozen_core)?;
    system::check_orthonormal(reference)?;
    let (fock, _) = system::mean_field(&ctx, reference, &shape)?;
    from_fock(&ctx, &shape, [reference.alpha, reference.beta], &fock)
}

/// The semicanonical orbitals for both spins' Fock matrices over the
/// correlated orbitals, row-major `n × n` each.
///
/// # Errors
/// As [`rotate`].
pub(super) fn from_fock(
    ctx: &Ctx,
    shape: &Shape,
    [alpha, beta]: [SpinOrbitals<'_>; 2],
    fock: &[Vec<f64>; 2],
) -> Result<Semicanonical> {
    let n = shape.correlated();
    let one = |spin: usize, orbitals: SpinOrbitals<'_>| -> Result<(Matrix<f64>, f64)> {
        let (o, v) = (shape.spaces.o[spin], shape.spaces.v[spin]);
        let f = &fock[spin];
        let mut f_oo = Vec::with_capacity(o * o);
        for i in 0..o {
            f_oo.extend_from_slice(&f[i * n..i * n + o]);
        }
        let mut f_vv = Vec::with_capacity(v * v);
        for a in 0..v {
            f_vv.extend_from_slice(&f[(o + a) * n + o..(o + a + 1) * n]);
        }
        rotate(ctx, orbitals.coefficients, shape, spin, &f_oo, &f_vv)
    };
    let (alpha, before_alpha) = one(ALPHA, alpha)?;
    let (beta, before_beta) = one(BETA, beta)?;
    Ok(Semicanonical {
        alpha,
        beta,
        frozen_core: shape.frozen,
        off_diagonal_before: before_alpha.max(before_beta),
    })
}
