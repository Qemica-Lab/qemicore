//! Selected configuration interaction from three-index factors: the active
//! Hamiltonian built without the `nbf⁴` array or any four-index array
//! beyond the active space's own.
//!
//! [`super::run`] diagonalises an [`ActiveHamiltonian`] — the one-body
//! operator over the active orbitals with the core folded in, the core
//! energy, and `(tu|vw)` over the active orbitals. The dense way to make one
//! ([`crate::active::hamiltonian`]) transforms the `nbf⁴` atomic-orbital
//! array to the core and active orbitals, `(c + m)⁴` numbers. Here the
//! integrals arrive as factors, `(μν|λσ) ≈ Σ_Q B^Q_μν B^Q_λσ` — a pivoted
//! Cholesky decomposition or density fitting, the types of
//! [`crate::cc::factorized`] — and the Hamiltonian is assembled from
//! `B^Q_pq` over the core and active orbitals:
//!
//! ```text
//! J^Q          = Σ_c B^Q_cc
//! E_core       = Σ_c 2 h_cc + Σ_Q [ 2 (J^Q)² − Σ_cd B^Q_cd B^Q_dc ]
//! h′_tu        = h_tu + Σ_Q [ 2 B^Q_tu J^Q − Σ_c B^Q_tc B^Q_cu ]
//! (tu|vw)      = Σ_Q B^Q_tu B^Q_vw
//! ```
//!
//! after which the selected-CI calculation is [`super::run`] itself,
//! unchanged. A large basis with a small window — core frozen, most
//! virtuals discarded — then costs `N (c + m)²` for the transformed factors
//! and `m⁴` for the active integrals, never `nbf⁴`, `(c + m)⁴` or `nmo⁴`.
//!
//! # Integral symmetry
//!
//! The transformed factors are made exactly symmetric in their two orbital
//! indices by copying one triangle over the other, and every sum over `Q`
//! is taken in one order, so all eight images of `(tu|vw)` are the same
//! floating-point number and `h′` is symmetric to the bit; the
//! configuration solver's symmetry check passes without the measurement and
//! repair [`crate::active::hamiltonian_symmetric`] needs for a transformed
//! dense array.
//!
//! # The error the factors carry
//!
//! With factors that reproduce the integrals to rounding this is the dense
//! calculation. With coarser factors it is selected CI of the Hamiltonian
//! the factors describe; the budget carries the factorisation term of
//! [`crate::casscf::factorized`] — the same heuristic, counted per core and
//! active orbital because the core energy is built from the factors too —
//! labelled heuristic. A fit should be over a set made for Coulomb and
//! exchange (a `JKFIT` set): the core's mean field is exactly what a
//! correlation-fitting set reproduces badly.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;

use super::{MAX_ORBITALS, SciResult, Settings};
use crate::active::{ActiveHamiltonian, ActiveSpace};
use crate::ao2mo;
use crate::casci::Sector;
use crate::casscf::factorized::factors;
use crate::cc::factorized::{Factorization, Factors};

/// Largest deviation of `CᵀSC` from the identity, over the core and active
/// orbitals, for which the orbitals are accepted as orthonormal.
pub const ORTHONORMALITY_TOLERANCE: f64 = 1e-8;

/// The factorised Hamiltonian and the orbitals the active space is chosen
/// in.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// One-electron Hamiltonian, `nbf × nbf`, symmetric.
    pub core_hamiltonian: &'a Matrix<f64>,
    /// Overlap matrix, `nbf × nbf`, symmetric: the core and active orbitals
    /// are checked to be orthonormal in it.
    pub overlap: &'a Matrix<f64>,
    /// The two-electron integrals, factorised.
    pub factors: Factors<'a>,
    /// Orbital coefficients, `nbf × nmo`, orbitals in columns; the space
    /// names its core and active orbitals by column.
    pub coefficients: &'a Matrix<f64>,
}

/// The sizes the Hamiltonian's assembly is counted from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dimensions {
    /// Atomic-orbital basis functions.
    pub basis_functions: usize,
    /// Core orbitals folded into the mean field.
    pub core: usize,
    /// Active orbitals.
    pub active: usize,
    /// Vectors in the factorisation.
    pub vectors: usize,
}

/// What a factorised selected-CI calculation produced.
#[derive(Debug, Clone)]
pub struct FactorizedSci {
    /// The result of [`super::run`] on the factorised Hamiltonian; its
    /// budget carries the factorisation term beside the method term.
    pub sci: SciResult,
    /// The active Hamiltonian the calculation diagonalised, from the
    /// factors, with the eight-fold symmetry exact.
    pub hamiltonian: ActiveHamiltonian,
    /// The factors' own error measure over the core and active orbitals.
    pub factorization: Factorization,
    /// The storage the Hamiltonian's assembly was admitted for,
    /// [`hamiltonian_workspace_bytes`]; the selected-CI stage admits its own,
    /// bounded by [`super::workspace_bytes`].
    pub hamiltonian_bytes: u64,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// Peak storage the assembly of the active Hamiltonian is admitted for, in
/// bytes.
///
/// In doubles, for `nbf` basis functions, `c` core and `m` active orbitals,
/// `k = c + m`, `N` vectors and `t` threads: the coefficients of the `k`
/// orbitals `nbf·k`; the transformed factors `N·k²` and their active block
/// `N·m²`; `t·nbf·k` of transformation scratch; the one-electron matrices
/// `2k² + m²`; and the active integrals `m⁴`. Rounded up to a mebibyte.
/// The caller's factors, `N·nbf²`, are additional. No term is quartic in
/// `nbf` or in `k`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] if the count overflows.
pub fn hamiltonian_workspace_bytes(dimensions: Dimensions, threads: usize) -> Result<u64> {
    let Dimensions {
        basis_functions,
        core,
        active,
        vectors,
    } = dimensions;
    let count = || -> Option<u128> {
        let (nbf, m, n, t) = (
            basis_functions as u128,
            active as u128,
            vectors as u128,
            threads as u128,
        );
        let k = (core as u128).checked_add(m)?;
        let (k2, m2) = (k.checked_mul(k)?, m.checked_mul(m)?);
        nbf.checked_mul(k)?
            .checked_add(n.checked_mul(k2.checked_add(m2)?)?)?
            .checked_add(t.checked_mul(nbf.checked_mul(k)?)?)?
            .checked_add(k2.checked_mul(2)?.checked_add(m2)?)?
            .checked_add(m2.checked_mul(m2)?)
    };
    count()
        .and_then(|elements| {
            let bytes = elements.checked_mul(8)?.checked_add((1 << 20) - 1)?;
            u64::try_from((bytes >> 20) << 20).ok()
        })
        .ok_or_else(|| invalid("corr.sci", "workspace byte count overflow".into()))
}

/// The matrices agree in shape and are finite and symmetric; returns the
/// basis and orbital counts.
fn check_matrices(reference: &Reference<'_>) -> Result<(usize, usize)> {
    let nbf = reference.coefficients.rows();
    let nmo = reference.coefficients.cols();
    let square = |m: &Matrix<f64>| m.rows() == nbf && m.cols() == nbf;
    if nbf == 0 || nmo == 0 || nmo > nbf {
        return Err(invalid(
            "corr.sci.coefficients",
            format!("{nmo} orbitals over {nbf} basis functions is not an orbital set"),
        ));
    }
    if !square(reference.core_hamiltonian) || !square(reference.overlap) {
        return Err(invalid(
            "corr.sci",
            format!("the one-electron matrices are not {nbf}x{nbf}"),
        ));
    }
    if !(reference.core_hamiltonian.all_finite()
        && reference.overlap.all_finite()
        && reference.coefficients.all_finite())
    {
        return Err(invalid("corr.sci", "a matrix is not finite".into()));
    }
    let symmetric = |m: &Matrix<f64>| m.is_symmetric(1e-10 * m.max_abs().max(1.0));
    if !symmetric(reference.core_hamiltonian) || !symmetric(reference.overlap) {
        return Err(invalid(
            "corr.sci",
            "the core Hamiltonian or the overlap is not symmetric".into(),
        ));
    }
    Ok((nbf, nmo))
}

/// The space names distinct orbitals that exist, at least one active and no
/// more than a determinant holds; returns the core then active columns.
fn check_space(space: &ActiveSpace, nmo: usize) -> Result<Vec<usize>> {
    let m = space.orbitals();
    if m == 0 {
        return Err(invalid(
            "corr.sci.active_space",
            "the space has no active orbital".into(),
        ));
    }
    if m > MAX_ORBITALS {
        return Err(QError::Unsupported {
            what: format!(
                "selected CI over {m} active orbitals; a determinant is one 64-bit word and \
                 holds at most {MAX_ORBITALS}"
            ),
            hint: None,
        });
    }
    let columns: Vec<usize> = space.core.iter().chain(&space.active).copied().collect();
    let mut seen = columns.clone();
    seen.sort_unstable();
    if columns.iter().any(|&k| k >= nmo) || seen.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(invalid(
            "corr.sci.active_space",
            format!(
                "the space names an orbital twice or one beyond the {nmo} available; core \
                 {:?}, active {:?}",
                space.core, space.active
            ),
        ));
    }
    Ok(columns)
}

/// `max |CᵀSC − 1|` over the listed columns.
fn orthonormality(overlap: &Matrix<f64>, sub: &Matrix<f64>) -> f64 {
    let (nbf, k) = (sub.rows(), sub.cols());
    let mut worst = 0.0_f64;
    for p in 0..k {
        let mut sc = vec![0.0; nbf];
        for (mu, acc) in sc.iter_mut().enumerate() {
            for (nu, c) in sub.column(p).iter().enumerate() {
                *acc += overlap.get(mu, nu) * c;
            }
        }
        for q in 0..k {
            let mut value = 0.0;
            for (c, s) in sub.column(q).iter().zip(&sc) {
                value += c * s;
            }
            let target = if p == q { 1.0 } else { 0.0 };
            worst = worst.max((value - target).abs());
        }
    }
    worst
}

/// Everything checked before the factors are transformed.
struct Checked {
    /// The core then the active orbitals, as a coefficient matrix.
    sub: Matrix<f64>,
    core: usize,
    active: usize,
}

fn check(ctx: &Ctx, reference: &Reference<'_>, space: &ActiveSpace) -> Result<Checked> {
    let (nbf, nmo) = check_matrices(reference)?;
    let columns = check_space(space, nmo)?;
    let mut data = Vec::with_capacity(nbf * columns.len());
    for &k in &columns {
        data.extend_from_slice(reference.coefficients.column(k));
    }
    let sub = Matrix::from_col_major(nbf, columns.len(), data)?;
    let deviation = orthonormality(reference.overlap, &sub);
    if deviation.is_nan() || deviation > ORTHONORMALITY_TOLERANCE {
        return Err(invalid(
            "corr.sci.coefficients",
            format!(
                "the core and active orbitals are not orthonormal in the supplied overlap: \
                 CᵀSC differs from the identity by {deviation:.3e}, above \
                 {ORTHONORMALITY_TOLERANCE:e}"
            ),
        ));
    }
    factors::check(ctx, &reference.factors, nbf)?;
    Ok(Checked {
        sub,
        core: space.core.len(),
        active: space.active.len(),
    })
}

/// Assemble the active Hamiltonian of a checked space from the factors.
fn assemble(ctx: &Ctx, reference: &Reference<'_>, checked: &Checked) -> Result<ActiveHamiltonian> {
    let (nc, m) = (checked.core, checked.active);
    let k = nc + m;
    let n = reference.factors.vectors;
    let sub = &checked.sub;
    let coefficients = factors::columns(sub, &(0..k).collect::<Vec<_>>());
    let mut block =
        factors::transform(ctx, &reference.factors, &coefficients, k, &coefficients, k)?;
    drop(coefficients);
    // Exactly symmetric in the two orbital indices.
    for vector in block.chunks_mut((k * k).max(1)).take(n) {
        for p in 0..k {
            for q in 0..p {
                vector[p * k + q] = vector[q * k + p];
            }
        }
    }
    let at = |q: usize, p: usize, r: usize| block[(q * k + p) * k + r];

    // One-electron integrals over the k orbitals, symmetric to the bit.
    let h = ao2mo::one_electron(reference.core_hamiltonian, sub)?;
    let h_at = |p: usize, q: usize| if p >= q { h.get(q, p) } else { h.get(p, q) };

    // The core's Coulomb weights J^Q = Σ_c B^Q_cc.
    let mut coulomb = vec![0.0; n];
    for (q, weight) in coulomb.iter_mut().enumerate() {
        for c in 0..nc {
            *weight += at(q, c, c);
        }
    }
    ctx.check_cancelled()?;
    let mut core_energy = 0.0;
    for c in 0..nc {
        core_energy += 2.0 * h_at(c, c);
    }
    for (q, weight) in coulomb.iter().enumerate() {
        let mut exchange = 0.0;
        for c in 0..nc {
            for d in 0..nc {
                exchange += at(q, c, d) * at(q, d, c);
            }
        }
        core_energy += 2.0 * weight * weight - exchange;
    }

    let mut one_body = Matrix::zeros(m, m);
    for t in 0..m {
        ctx.check_cancelled()?;
        for u in 0..=t {
            let (tt, uu) = (nc + t, nc + u);
            let mut value = h_at(tt, uu);
            for (q, weight) in coulomb.iter().enumerate() {
                let mut exchange = 0.0;
                for c in 0..nc {
                    exchange += at(q, tt, c) * at(q, c, uu);
                }
                value += 2.0 * at(q, tt, uu) * weight - exchange;
            }
            one_body.set(t, u, value);
            one_body.set(u, t, value);
        }
    }

    // The active block of the factors, [Q][t][u], and its Gram matrix.
    let mut pairs = Vec::with_capacity(n * m * m);
    for q in 0..n {
        for t in 0..m {
            for u in 0..m {
                pairs.push(at(q, nc + t, nc + u));
            }
        }
    }
    drop(block);
    let two_body = factors::gram(ctx, n, &pairs, m * m, &pairs, m * m)?;
    if !(core_energy.is_finite() && one_body.all_finite() && two_body.iter().all(|x| x.is_finite()))
    {
        return Err(QError::Numeric {
            operation: "sci/factorized".into(),
            message: "an integral assembled from the factors is not finite".into(),
        });
    }
    Ok(ActiveHamiltonian {
        one_body,
        two_body,
        core_energy,
    })
}

/// The active Hamiltonian of `space` in the orbitals of `reference`, from
/// its factors: the counterpart of [`crate::active::hamiltonian`] without the
/// `nbf⁴` array.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for matrices that disagree in shape or
/// are not finite or symmetric, a space that names an orbital twice or one
/// that does not exist or has no active orbital, core and active orbitals
/// that are not orthonormal, and factors that are not finite, not
/// symmetric, or do not match the basis or their stated origin;
/// [`QError::Unsupported`] above [`MAX_ORBITALS`] active orbitals and for
/// factors that are linearly dependent by count; [`QError::MemoryExceeded`]
/// when [`hamiltonian_workspace_bytes`] does not fit the budget; and
/// [`QError::Cancelled`] on cancellation.
pub fn hamiltonian(
    ctx: &Ctx,
    reference: &Reference<'_>,
    space: &ActiveSpace,
) -> Result<ActiveHamiltonian> {
    let ctx = ctx.child("corr/sci/factorized");
    ctx.check_cancelled()?;
    let (hamiltonian, _) = admitted_hamiltonian(&ctx, reference, space)?;
    Ok(hamiltonian)
}

/// The checks, the admission and the assembly; returns the bytes admitted.
fn admitted_hamiltonian(
    ctx: &Ctx,
    reference: &Reference<'_>,
    space: &ActiveSpace,
) -> Result<(ActiveHamiltonian, u64)> {
    let nbf = reference.coefficients.rows();
    let bytes = hamiltonian_workspace_bytes(
        Dimensions {
            basis_functions: nbf,
            core: space.core.len(),
            active: space.active.len(),
            vectors: reference.factors.vectors,
        },
        rayon::current_num_threads(),
    )?;
    let checked = check(ctx, reference, space)?;
    let _workspace = Reservation::new(ctx, bytes)?;
    Ok((assemble(ctx, reference, &checked)?, bytes))
}

/// Selected CI for the lowest state of `sector` in the active orbitals of
/// `space` that the starting determinants overlap, with the Hamiltonian
/// assembled from three-index factors.
///
/// `sector` must hold the space's active electrons. Everything else — the
/// starting determinants, the settings, the result — is [`super::run`]'s,
/// which this calls on the assembled Hamiltonian.
///
/// # Errors
/// The refusals of [`hamiltonian`]; [`QError::InvalidInput`] for a sector
/// whose electron count is not the space's; and every error of
/// [`super::run`].
pub fn run(
    ctx: &Ctx,
    reference: &Reference<'_>,
    space: &ActiveSpace,
    sector: Sector,
    start: &[u64],
    settings: &Settings,
) -> Result<FactorizedSci> {
    let ctx = ctx.child("corr/sci/factorized");
    ctx.check_cancelled()?;
    if sector.alpha + sector.beta != space.electrons {
        return Err(invalid(
            "corr.sci.sector",
            format!(
                "the sector holds {} electrons and the space {}",
                sector.alpha + sector.beta,
                space.electrons
            ),
        ));
    }
    // The selected-CI stage's own refusals of settings and sector come
    // before any factor is read.
    super::workspace_bytes(space.orbitals(), sector, settings)?;
    let (hamiltonian, hamiltonian_bytes) = admitted_hamiltonian(&ctx, reference, space)?;
    let mut sci = super::run(&ctx, &hamiltonian, sector, start, settings)?;
    let mut data = Vec::new();
    for &k in space.core.iter().chain(&space.active) {
        data.extend_from_slice(reference.coefficients.column(k));
    }
    let sub = Matrix::from_col_major(
        reference.coefficients.rows(),
        space.core.len() + space.orbitals(),
        data,
    )?;
    let factorization = factors::measure(&reference.factors, &sub, sub.cols());
    sci.budget.push(factorization.error_term());
    Ok(FactorizedSci {
        sci,
        hamiltonian,
        factorization,
        hamiltonian_bytes,
    })
}
