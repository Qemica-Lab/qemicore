//! Coupled cluster from three-index integral factors: no `nbf⁴` array, no
//! `v⁴` block.
//!
//! The dense methods in [`super::ccsd`] and [`super::triples`] take the
//! two-electron integrals as the `nbf⁴` atomic-orbital array and hold the
//! particle–particle block `(ac|bd)` whole. Both are what stops them at
//! [`super::MAX_ACTIVE_ORBITALS`]. Here the integrals arrive as factors,
//!
//! ```text
//! (μν|λσ) ≈ Σ_Q B^Q_μν B^Q_λσ
//! ```
//!
//! from a pivoted Cholesky decomposition or from density fitting, and neither
//! array is ever formed. [`ccsd`] solves the same amplitude equations as the
//! dense module — the same function evaluates the residual, with the seven
//! terms that read a block of three or four virtual indices handed to this
//! module — and [`triples`] evaluates the same `(T)` formula.
//!
//! # What a reference is, here
//!
//! As in the dense module, the Hamiltonian travels with the orbitals. The
//! two-electron part is the factors; what the Fock matrix is built from is a
//! separate statement, [`MeanField`], because the two honest choices differ:
//!
//! - [`MeanField::Factors`]: the Fock matrix and the reference energy are
//!   built from the same factors as everything else. The calculation is then
//!   coupled cluster of one Hamiltonian, the factorised one, and nothing is
//!   taken on trust — the Brillouin and canonical conditions are measured, as
//!   the dense module measures them. Orbitals converged in the *exact*
//!   Hamiltonian are not canonical for a coarsely factorised one, and `(T)`
//!   refuses them for it.
//! - [`MeanField::Canonical`]: the orbitals are asserted canonical with the
//!   supplied orbital energies, as RI-MP2 in [`crate::mp2`] asserts it, and
//!   only the fluctuation potential comes from the factors. This is the
//!   conventional density-fitted coupled cluster: a correlation-fitting set
//!   reproduces `(ia|jb)` well and the core-dominated Coulomb and exchange
//!   integrals of a Fock build badly, so the mean field is the SCF's own.
//!   The reference energy returned is `Σ_k (h_kk + ε_k)`, which a caller can
//!   hold against the SCF's electronic energy.
//!
//! # What is stored, and what is not
//!
//! For `o` correlated occupied and `v` virtual orbitals over `N` vectors:
//!
//! | quantity | size | where |
//! |---|---|---|
//! | `B^Q_pq` over the orbitals | `N·nmo²` | transient, both methods |
//! | `B^Q_ac`, `B^Q_kc` | `N·v² + N·o·v` | CCSD, every iteration |
//! | `(ij\|kl)`, `(ia\|jk)`, `(ia\|jb)`, `(ij\|ab)` | `o⁴ + o³v + 2o²v²` | CCSD |
//! | `(kc\|bd)` for one `b` | `o·v²` | CCSD, one slab per thread |
//! | `(ia\|bc)` | `o·v³` | **never**; `(T)` builds slabs per thread |
//! | `(ac\|bd)` | `v⁴` | **never** |
//! | `(μν\|λσ)` | `nbf⁴` | **never** |
//!
//! The six terms of the shared residual that read `(ia|bc)` are evaluated
//! through singles-dressed three-index intermediates, and the one that
//! contracts it with `τ` over two virtual indices through a slab per virtual
//! index (the private `virtuals` module); the particle ladder through a
//! slice per virtual pair (`ladder`). What CCSD keeps is then the amplitudes, arrays of their
//! size (`o²v²`) and the factors (`N·v²`): nothing larger than the unknowns
//! grows with the fourth power of the system.
//!
//! # The ceiling
//!
//! The dense ceiling is 128 orbitals because at 128 one `n⁴` array is
//! 2.1 GiB and two are alive. The factorised form has no such array, so its
//! ceiling is stated in the quantity that argument was about:
//! [`MAX_WORKSPACE_BYTES`], the same two `128⁴` arrays, against each method's
//! own `workspace_bytes`. How many orbitals that is depends on the split —
//! each method's module gives the figures — and a context with a smaller
//! memory budget refuses earlier, by admission, as everywhere else.
//!
//! # The error the factors carry
//!
//! A Cholesky decomposition stops when the largest remaining diagonal of the
//! integral supermatrix is at or below its threshold. Under the premise
//! [`qemicore_ints::cholesky`] spells out — a positive semidefinite residual
//! in exact arithmetic — that diagonal `d` bounds every element of the
//! residual by `|Δ(μν|λσ)| ≤ √(d_μν d_λσ)`, and so every transformed integral:
//!
//! ```text
//! |Δ(ia|jb)| ≤ w_ia w_jb        w_ia = Σ_μν |C_μi| |C_νa| √d_μν
//! ```
//!
//! That is a bound on integrals. The energy functional is linear in
//! `(ia|jb)` at fixed amplitudes, so the same weights bound its change at
//! fixed amplitudes, `Σ |2τ_ij^ab − τ_ij^ba| w_ia w_jb`. [`Factorization`]
//! carries both bounds, and both are tested as bounds.
//!
//! Neither is what the budget needs. They do not bound the converged energy,
//! whose amplitudes move with the integrals; and they are loose — absolute
//! values of every coefficient and every amplitude, summed — the more so the
//! larger the molecule: for water in cc-pVDZ the fixed-amplitude bound is a
//! few hundred times the error observed, for ethane in cc-pVTZ at a
//! threshold of `1e-5` it is half a Hartree. A term of that size on a
//! correlation energy good to a few micro-Hartree would be a number, not
//! information. The budget term is therefore a scale, not a bound: the
//! largest remaining diagonal times the number of correlated occupied
//! orbitals, [`CHOLESKY_ERROR_PER_OCCUPIED`], labelled a heuristic. The
//! errors measured against the dense methods lie below it; that is an
//! observation on the test molecules and nothing more.
//!
//! Density fitting has no bound to offer at all: its error depends on what
//! the auxiliary set was fitted for. The term is the per-atom figure RI-MP2
//! budgets, [`crate::mp2::RI_ERROR_PER_ATOM`], labelled the same way.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_ints::cholesky::Cholesky;
use qemicore_ints::df::Fitted;
use qemicore_tensor::dense::Matrix;

use super::system::{self, FockBlocks, Ladder, Shape, System};
use super::tensor::Tensor;
use crate::mp2::{Fitting, RI_ERROR_PER_ATOM};

pub(super) mod blocks;
pub(super) mod ladder;
pub(super) mod virtuals;

pub mod ccsd;
pub mod triples;

pub use ccsd::FactorizedCcsd;
pub use triples::FactorizedTriples;

/// Largest workspace, in bytes, either factorised method is admitted for.
///
/// Two `128⁴` arrays of doubles: the storage the dense ceiling of 128
/// orbitals was set by. A ceiling on the algorithm, not on the machine — the
/// context's memory budget refuses earlier when it is smaller — and stated
/// in bytes because without an `n⁴` array the orbital count alone no longer
/// decides the storage: the occupied–virtual split and the number of vectors
/// do.
pub const MAX_WORKSPACE_BYTES: u64 = 1 << 32;

/// Largest Cholesky threshold accepted, in Hartree.
///
/// Above a hundredth of a Hartree an integral's error is the size of a pair
/// correlation energy, and the factors describe some other molecule.
pub const MAX_CHOLESKY_THRESHOLD: f64 = 1e-2;

/// Largest `|B^Q_μν − B^Q_νμ|`, relative to the largest element of the
/// factors, that still counts as a symmetric vector.
pub const FACTOR_SYMMETRY_TOLERANCE: f64 = 1e-10;

/// Cholesky error budgeted on the correlation energy per correlated occupied
/// orbital, in units of the decomposition's largest remaining diagonal.
///
/// A heuristic, labelled as one on the term. The error grows with the
/// number of electron pairs whose integrals are truncated and falls with the
/// residual; measured against the dense methods on water in cc-pVDZ, for
/// thresholds from `1e-3` to `1e-8`, the CCSD error per correlated occupied
/// orbital is between 0.02 and 0.16 of the residual. One covers that with
/// margin and is not a bound.
pub const CHOLESKY_ERROR_PER_OCCUPIED: f64 = 1.0;

/// Where three-index factors came from, and what is known about their error.
#[derive(Debug, Clone, Copy)]
pub enum Origin<'a> {
    /// A pivoted Cholesky decomposition of the integral supermatrix.
    Cholesky {
        /// The threshold the decomposition was asked for, in Hartree.
        threshold: f64,
        /// The remaining diagonal when it stopped, `nbf²` entries indexed
        /// `μ·nbf + ν`: [`Cholesky::remaining_diagonal`].
        remaining_diagonal: &'a [f64],
    },
    /// Density fitting over a named auxiliary basis.
    DensityFitting {
        /// Display name of the auxiliary basis.
        auxiliary: &'a str,
        /// Auxiliary functions the basis offered, before the metric's
        /// near-null directions were dropped.
        offered: usize,
        /// Atoms in the molecule, which the error heuristic is per.
        n_atoms: usize,
    },
}

/// Three-index factors of the two-electron integrals,
/// `(μν|λσ) ≈ Σ_Q B^Q_μν B^Q_λσ`.
#[derive(Debug, Clone, Copy)]
pub struct Factors<'a> {
    /// Basis functions the factors are over.
    pub nbf: usize,
    /// Number of vectors `Q`.
    pub vectors: usize,
    /// The factors, `vectors × nbf²`, row-major: `B^Q_μν` at
    /// `Q·nbf² + μ·nbf + ν`. Each vector is symmetric in `μ, ν`.
    pub data: &'a [f64],
    /// How they were made.
    pub origin: Origin<'a>,
}

impl<'a> Factors<'a> {
    /// The vectors of a Cholesky decomposition made at `threshold`.
    ///
    /// The threshold is not recorded on [`Cholesky`], so the caller that
    /// chose it says it again; a decomposition whose remaining diagonal is
    /// above it is refused when the reference is checked.
    #[must_use]
    pub fn from_cholesky(cholesky: &'a Cholesky, threshold: f64) -> Self {
        Self {
            nbf: cholesky.nbf,
            vectors: cholesky.rank,
            data: &cholesky.vectors,
            origin: Origin::Cholesky {
                threshold,
                remaining_diagonal: &cholesky.remaining_diagonal,
            },
        }
    }

    /// A fitted tensor, with the name and the atom count RI-MP2 reports its
    /// fit by.
    ///
    /// `fitted` should be over a correlation-fitting set (`cc-pVXZ-RIFIT`);
    /// this module cannot tell, as [`crate::mp2::run_fitted`] cannot.
    #[must_use]
    pub fn from_fitted(fitted: &'a Fitted, fitting: Fitting<'a>) -> Self {
        Self {
            nbf: fitted.nbf,
            vectors: fitted.naux,
            data: &fitted.b,
            origin: Origin::DensityFitting {
                auxiliary: fitting.auxiliary,
                offered: fitted.naux_offered,
                n_atoms: fitting.n_atoms,
            },
        }
    }
}

/// What the Fock matrix and the reference energy are built from.
#[derive(Debug, Clone, Copy)]
pub enum MeanField<'a> {
    /// The same factors as the correlation integrals: coupled cluster of the
    /// factorised Hamiltonian, with the Brillouin and canonical conditions
    /// measured in it.
    Factors,
    /// The orbitals are canonical Hartree–Fock orbitals with these energies,
    /// one per coefficient column: the Fock matrix is their diagonal and has
    /// no occupied–virtual block, on the caller's word.
    Canonical {
        /// Orbital energies, `nmo` of them, in column order.
        orbital_energies: &'a [f64],
    },
}

/// A closed-shell reference determinant and the factorised Hamiltonian it
/// lives in.
///
/// The counterpart of [`super::Reference`] with the `nbf⁴` array replaced by
/// [`Factors`] and a statement of where the mean field comes from.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// One-electron Hamiltonian, `nbf × nbf`, symmetric.
    pub core_hamiltonian: &'a Matrix<f64>,
    /// Overlap matrix, `nbf × nbf`, symmetric.
    pub overlap: &'a Matrix<f64>,
    /// The two-electron integrals, factorised.
    pub factors: Factors<'a>,
    /// What the Fock matrix is built from.
    pub mean_field: MeanField<'a>,
    /// Orbital coefficients, `nbf × nmo`, orbitals in columns, occupied
    /// columns first.
    pub coefficients: &'a Matrix<f64>,
    /// Occupied α orbitals: columns `..alpha`.
    pub alpha: usize,
    /// Occupied β orbitals; equal to `alpha`, or the reference is refused.
    pub beta: usize,
}

/// How the factors a result was computed from were made.
#[derive(Debug, Clone, PartialEq)]
pub enum FactorizationKind {
    /// Pivoted Cholesky vectors.
    Cholesky {
        /// The threshold asked for, in Hartree.
        threshold: f64,
        /// The largest remaining diagonal, in Hartree: under the exact
        /// positive-semidefinite-residual premise, a bound on the error of
        /// every atomic-orbital integral.
        residual: f64,
    },
    /// Density fitting.
    DensityFitting {
        /// Auxiliary basis.
        auxiliary: String,
        /// Auxiliary functions the basis offered.
        offered: usize,
    },
}

/// What a factorised result reports about its factors.
#[derive(Debug, Clone, PartialEq)]
pub struct Factorization {
    /// How the factors were made.
    pub kind: FactorizationKind,
    /// Vectors contracted.
    pub vectors: usize,
    /// Largest `w_ia w_jb` over the correlated orbitals, in Hartree: a bound
    /// on the error of every `(ia|jb)` under the Cholesky premise. `None`
    /// for density fitting, which has no such bound.
    pub integral_bound: Option<f64>,
    /// `Σ |2τ_ij^ab − τ_ij^ba| w_ia w_jb`, in Hartree: a bound, under the
    /// same premise, on the change of the CCSD energy functional *at the
    /// returned amplitudes*. Not a bound on the converged energy, and far
    /// above the error in practice. `None` for density fitting.
    pub fixed_amplitude_bound: Option<f64>,
    /// The factorisation error budgeted on the correlation energy, in
    /// Hartree: a heuristic in both cases, and built from neither bound.
    pub error_estimate: f64,
}

impl Factorization {
    /// The error-budget term the factors contribute: a
    /// `Factorization` term labelled heuristic, because nothing the factors
    /// carry bounds a converged coupled-cluster energy.
    #[must_use]
    pub fn error_term(&self) -> ErrorTerm {
        let source = match &self.kind {
            FactorizationKind::Cholesky {
                threshold,
                residual,
            } => format!(
                "Cholesky factors at threshold {threshold:e} Eh ({} vectors, largest \
                 remaining diagonal {residual:.3e} Eh); {CHOLESKY_ERROR_PER_OCCUPIED} \
                 times that diagonal per correlated occupied orbital, a scale observed \
                 on test molecules and not a bound",
                self.vectors
            ),
            FactorizationKind::DensityFitting { auxiliary, offered } => format!(
                "density fitting over {auxiliary} ({} of {offered} auxiliary functions); \
                 {RI_ERROR_PER_ATOM:.0e} Ha per atom, the figure RI-MP2 budgets, after \
                 Weigend, Köhn and Hättig 2002",
                self.vectors
            ),
        };
        ErrorTerm {
            kind: TermKind::Factorization,
            minus: self.error_estimate,
            plus: self.error_estimate,
            basis: ConfidenceBasis::Heuristic,
            coverage: None,
            calibration: None,
            source: Some(source),
        }
    }
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// The reference with its factors left out, as the dense module's checks
/// read it. None of them looks at the integral array.
fn orbital_view<'a>(reference: &Reference<'a>) -> super::Reference<'a> {
    super::Reference {
        core_hamiltonian: reference.core_hamiltonian,
        overlap: reference.overlap,
        eri: &[],
        coefficients: reference.coefficients,
        alpha: reference.alpha,
        beta: reference.beta,
    }
}

/// What the origin of the factors must satisfy before they are read.
pub(super) fn check_origin(factors: &Factors<'_>) -> Result<()> {
    match factors.origin {
        Origin::Cholesky {
            threshold,
            remaining_diagonal,
        } => {
            if !(threshold.is_finite() && threshold > 0.0 && threshold <= MAX_CHOLESKY_THRESHOLD) {
                return Err(invalid(
                    "corr.factors.threshold",
                    format!(
                        "a Cholesky threshold is positive, finite and at most \
                         {MAX_CHOLESKY_THRESHOLD:e} Eh; got {threshold:e}"
                    ),
                ));
            }
            if Some(remaining_diagonal.len()) != factors.nbf.checked_mul(factors.nbf) {
                return Err(invalid(
                    "corr.factors",
                    format!(
                        "the remaining diagonal has {} entries, not nbf^2 for {} basis \
                         functions",
                        remaining_diagonal.len(),
                        factors.nbf
                    ),
                ));
            }
            let mut largest = 0.0_f64;
            for d in remaining_diagonal {
                if !(d.is_finite() && *d >= 0.0) {
                    return Err(invalid(
                        "corr.factors",
                        format!(
                            "the remaining diagonal holds {d:e}; it is a non-negative \
                                 self-repulsion"
                        ),
                    ));
                }
                largest = largest.max(*d);
            }
            if largest > threshold {
                return Err(invalid(
                    "corr.factors.threshold",
                    format!(
                        "the largest remaining diagonal is {largest:.3e} Eh, above the \
                         stated threshold {threshold:e}: the decomposition did not reach it"
                    ),
                ));
            }
        }
        Origin::DensityFitting {
            auxiliary,
            offered,
            n_atoms,
        } => {
            if auxiliary.is_empty() || n_atoms == 0 || offered < factors.vectors {
                return Err(invalid(
                    "corr.factors",
                    format!(
                        "a fit names its auxiliary basis, counts at least one atom and \
                         keeps no more functions than were offered; got {auxiliary:?}, \
                         {n_atoms} atoms and {} of {offered}",
                        factors.vectors
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Decide everything that the sizes decide.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an open-shell reference and for
/// factors that are linearly dependent by count — more vectors than there
/// are symmetric products of basis functions — and [`QError::InvalidInput`]
/// for everything the dense module refuses about the matrices and the
/// orbitals, for factors that do not match the basis or their own stated
/// origin, and for a threshold out of range.
pub(super) fn shape(reference: &Reference<'_>, frozen_core: Option<usize>) -> Result<Shape> {
    if reference.alpha != reference.beta {
        return Err(QError::Unsupported {
            what: format!(
                "open-shell coupled cluster from factorised integrals: the reference has \
                 {} alpha and {} beta occupied orbitals",
                reference.alpha, reference.beta
            ),
            hint: Some(
                "only the closed-shell spin-adapted equations are implemented, in the \
                 dense form and in this one"
                    .into(),
            ),
        });
    }
    let shape = system::sizes(&orbital_view(reference), frozen_core)?;
    let factors = &reference.factors;
    let nbf = shape.nbf;
    if factors.nbf != nbf {
        return Err(invalid(
            "corr.factors",
            format!(
                "the factors are over {} basis functions and the orbitals over {nbf}",
                factors.nbf
            ),
        ));
    }
    let pairs = nbf.checked_mul(nbf);
    if factors.vectors == 0
        || pairs.and_then(|n| n.checked_mul(factors.vectors)) != Some(factors.data.len())
    {
        return Err(invalid(
            "corr.factors",
            format!(
                "{} vectors over {nbf} basis functions need vectors x nbf^2 elements and \
                 at least one vector; the array holds {}",
                factors.vectors,
                factors.data.len()
            ),
        ));
    }
    let independent = nbf * (nbf + 1) / 2;
    if factors.vectors > independent {
        return Err(QError::Unsupported {
            what: format!(
                "linearly dependent factors: {} vectors over {nbf} basis functions, which \
                 have only {independent} symmetric products",
                factors.vectors
            ),
            hint: Some(
                "such a set stores more than the integrals it stands for; use the dense \
                 coupled-cluster entry points, or a smaller auxiliary basis"
                    .into(),
            ),
        });
    }
    check_origin(factors)?;
    if let MeanField::Canonical { orbital_energies } = reference.mean_field
        && (orbital_energies.len() != shape.nmo || orbital_energies.iter().any(|e| !e.is_finite()))
    {
        return Err(invalid(
            "corr.reference",
            format!(
                "{} orbital energies for {} molecular orbitals, or one of them is not \
                 finite",
                orbital_energies.len(),
                shape.nmo
            ),
        ));
    }
    Ok(shape)
}

/// Refuse a problem whose workspace is above [`MAX_WORKSPACE_BYTES`].
pub(super) fn check_ceiling(method: &str, shape: &Shape, vectors: usize, bytes: u64) -> Result<()> {
    if bytes <= MAX_WORKSPACE_BYTES {
        return Ok(());
    }
    Err(QError::Unsupported {
        what: format!(
            "factorised {method} over {} correlated orbitals ({} occupied, {} virtual) and \
             {vectors} vectors: a workspace of {bytes} bytes; the ceiling is \
             {MAX_WORKSPACE_BYTES}",
            shape.o + shape.v,
            shape.o,
            shape.v
        ),
        hint: Some(
            "no nbf^4 array and no v^4 block is formed, and CCSD holds nothing with three \
             virtual indices either; what remains is the amplitudes and the arrays of their \
             size, and a larger problem needs a local (pair-natural-orbital) treatment"
                .into(),
        ),
    })
}

/// What both methods need before any integral block: the factors checked,
/// transformed to the orbitals, and the mean field measured.
pub(super) struct Common {
    /// `B^Q_pq` over every orbital, `[Q][p][q]`.
    pub(super) three: Vec<f64>,
    /// The Fock matrix over the correlated orbitals, cut into blocks.
    pub(super) fock: FockBlocks,
    /// Electronic energy of the reference determinant.
    pub(super) reference_energy: f64,
}

/// Check the orbitals and the factors, transform, and build the mean field.
///
/// `occupied_rotation`, when given, is the `o × o` matrix `U`, `[k·o + i]`,
/// by which the correlated occupied columns of `reference` were obtained
/// from canonical ones, `C_i = Σ_k C^can_k U_ki`. It matters only for
/// [`MeanField::Canonical`], whose orbital energies belong to the canonical
/// orbitals: the occupied block of the Fock matrix is then `Uᵀ diag(ε) U`
/// rather than the diagonal. A mean field built from the factors is built in
/// the supplied orbitals and needs no rotation.
pub(super) fn common(
    ctx: &Ctx,
    reference: &Reference<'_>,
    shape: &Shape,
    occupied_rotation: Option<&[f64]>,
) -> Result<Common> {
    ctx.check_cancelled()?;
    let deviation = system::orthonormality_error(&orbital_view(reference))?;
    if deviation.is_nan() || deviation > super::ORTHONORMALITY_TOLERANCE {
        return Err(invalid(
            "corr.reference",
            format!(
                "the orbitals are not orthonormal in the supplied overlap: CᵀSC differs \
                 from the identity by {deviation:.3e}, above {:e}",
                super::ORTHONORMALITY_TOLERANCE
            ),
        ));
    }
    blocks::check_vectors(ctx, &reference.factors)?;
    let three = blocks::transform(ctx, &reference.factors, reference.coefficients)?;
    let (mut fock, reference_energy) = blocks::mean_field(ctx, reference, shape, &three)?;
    if let (MeanField::Canonical { .. }, Some(rotation)) = (reference.mean_field, occupied_rotation)
    {
        rotate_occupied(&mut fock, shape, rotation)?;
    }
    if !reference_energy.is_finite() || fock.iter().any(|f| !f.is_finite()) {
        return Err(QError::Numeric {
            operation: "cc/fock".into(),
            message: "the Fock matrix or the reference energy is not finite".into(),
        });
    }
    Ok(Common {
        three,
        fock: FockBlocks::split(&fock, shape)?,
        reference_energy,
    })
}

/// `F_oo ← Uᵀ F_oo U` on the correlated occupied block of the row-major
/// `n × n` Fock matrix; the occupied–virtual block of an asserted canonical
/// mean field is zero, and stays so.
fn rotate_occupied(fock: &mut [f64], shape: &Shape, rotation: &[f64]) -> Result<()> {
    let (o, n) = (shape.o, shape.o + shape.v);
    if rotation.len() != o * o {
        return Err(QError::Internal {
            location: "corr/cc/factorized".into(),
            message: format!(
                "an occupied rotation of {} elements for {o} orbitals",
                rotation.len()
            ),
        });
    }
    let mut half = vec![0.0; o * o];
    for k in 0..o {
        for j in 0..o {
            let mut acc = 0.0;
            for l in 0..o {
                acc += fock[k * n + l] * rotation[l * o + j];
            }
            half[k * o + j] = acc;
        }
    }
    for i in 0..o {
        for j in 0..o {
            let mut acc = 0.0;
            for k in 0..o {
                acc += rotation[k * o + i] * half[k * o + j];
            }
            fock[i * n + j] = acc;
        }
    }
    Ok(())
}

/// A prepared system from its measured mean field and its integral blocks.
fn system_from(
    shape: Shape,
    common: (FockBlocks, f64),
    [ovov, ovoo, ovvv]: [Tensor; 3],
    ladder: Option<Ladder>,
) -> System {
    let (fock, reference_energy) = common;
    System {
        shape,
        reference_energy,
        brillouin: fock.f_ov.max_abs(),
        f_oo: fock.f_oo,
        f_ov: fock.f_ov,
        f_vv: fock.f_vv,
        eo: fock.eo,
        ev: fock.ev,
        off_diagonal: fock.off_diagonal,
        ovov,
        ovoo,
        ovvv,
        ladder,
    }
}

/// The system CCSD iterates on, and the factors its virtual-heavy terms
/// contract.
///
/// Every block with at most two virtual indices that the shared residual
/// reads is assembled from the factors and stored; the `(ia|bc)` slot of the
/// system and the `v⁴` slot of the ladder blocks are left without elements,
/// and the residual is handed [`virtuals::FactoredVirtuals`] in their place.
pub(super) fn prepare_ccsd(
    ctx: &Ctx,
    reference: &Reference<'_>,
    shape: Shape,
) -> Result<(System, virtuals::FactoredVirtuals)> {
    let Common {
        three,
        fock,
        reference_energy,
    } = common(ctx, reference, &shape, None)?;
    let (o, v, nmo, n) = (shape.o, shape.v, shape.nmo, reference.factors.vectors);
    let occupied = shape.frozen..shape.occupied;
    let virtuals = shape.occupied..nmo;
    if o == 0 {
        // Every occupied orbital is frozen: nothing is correlated and no
        // integral over the correlated orbitals is needed.
        let blocks = [
            Tensor::zeros(&[0, v, 0, v]),
            Tensor::zeros(&[0, v, 0, 0]),
            Tensor::zeros(&[0, v, v, v]),
        ];
        let sys = system_from(shape, (fock, reference_energy), blocks, None);
        return Ok((sys, virtuals::FactoredVirtuals::empty()));
    }
    let oo = blocks::extract(&three, n, nmo, occupied.clone(), occupied.clone());
    let ov = blocks::extract(&three, n, nmo, occupied, virtuals.clone());
    let vv = blocks::extract(&three, n, nmo, virtuals.clone(), virtuals);
    drop(three);

    let gram = |left: &[f64], m: usize, right: &[f64], k: usize, dims: [usize; 4]| {
        Tensor::from_data(&dims, blocks::gram(ctx, n, left, m, right, k)?)
    };
    let (oo_len, ov_len, vv_len) = (o * o, o * v, v * v);
    let ovov = gram(&ov, ov_len, &ov, ov_len, [o, v, o, v])?;
    let ovoo = gram(&ov, ov_len, &oo, oo_len, [o, v, o, o])?;
    // No element: the terms that read (ia|bc) are evaluated from the factors.
    let ovvv = Tensor::zeros(&[0, 0, 0, 0]);
    let dense = Ladder {
        oooo: gram(&oo, oo_len, &oo, oo_len, [o, o, o, o])?,
        oovv: gram(&oo, oo_len, &vv, vv_len, [o, o, v, v])?,
        // No element: the particle ladder is evaluated from the factors.
        vvvv: Tensor::zeros(&[0, 0, 0, 0]),
    };
    drop(oo);
    let pair_ladder = ladder::PairLadder::new(o, v, n, &vv);
    drop(vv);
    let factored = virtuals::FactoredVirtuals::new(o, v, n, pair_ladder, ov)?;
    let sys = system_from(
        shape,
        (fock, reference_energy),
        [ovov, ovoo, ovvv],
        Some(dense),
    );
    Ok((sys, factored))
}

/// The system `(T)` reads — the mean field, `(ia|jb)` and `(ia|jk)` — and
/// the factors its `(ia|bc)` slabs are built from. The `(ia|bc)` slot of the
/// system is left without elements.
fn prepare_triples(
    ctx: &Ctx,
    reference: &Reference<'_>,
    shape: Shape,
) -> Result<(System, triples::SlabFactors)> {
    let Common {
        three,
        fock,
        reference_energy,
    } = common(ctx, reference, &shape, None)?;
    let (o, v, nmo, n) = (shape.o, shape.v, shape.nmo, reference.factors.vectors);
    let occupied = shape.frozen..shape.occupied;
    let virtuals = shape.occupied..nmo;
    let oo = blocks::extract(&three, n, nmo, occupied.clone(), occupied.clone());
    let ov = blocks::extract(&three, n, nmo, occupied, virtuals.clone());
    let slabs = triples::SlabFactors::new(o, v, n, &ov, &three, nmo, virtuals.start);
    drop(three);
    let ovov = Tensor::from_data(&[o, v, o, v], blocks::gram(ctx, n, &ov, o * v, &ov, o * v)?)?;
    let ovoo = Tensor::from_data(&[o, v, o, o], blocks::gram(ctx, n, &ov, o * v, &oo, o * o)?)?;
    let none = Tensor::zeros(&[0, 0, 0, 0]);
    let sys = system_from(shape, (fock, reference_energy), [ovov, ovoo, none], None);
    Ok((sys, slabs))
}

/// What the factors' own error measure says about a set of amplitudes.
///
/// For Cholesky factors the weights `w_ia` of the module documentation are
/// computed from the remaining diagonal and the coefficients, and the two
/// bounds from them; the estimate is the residual's scale. For a fit the
/// estimate is RI-MP2's.
pub(super) fn measure(
    reference: &Reference<'_>,
    shape: &Shape,
    t1: &[f64],
    t2: &[f64],
) -> Factorization {
    let factors = &reference.factors;
    match factors.origin {
        Origin::Cholesky {
            threshold,
            remaining_diagonal,
        } => {
            let (o, v) = (shape.o, shape.v);
            let w = blocks::residual_weights(reference.coefficients, shape, remaining_diagonal);
            let largest = w.iter().fold(0.0_f64, |m, x| m.max(*x));
            // Serial, in index order: Σ |2τ_ijab − τ_ijba| w_ia w_jb.
            let mut bound = 0.0;
            for i in 0..o {
                for j in 0..o {
                    for a in 0..v {
                        for b in 0..v {
                            let tau = |a: usize, b: usize| {
                                t2[((i * o + j) * v + a) * v + b] + t1[i * v + a] * t1[j * v + b]
                            };
                            bound +=
                                (2.0 * tau(a, b) - tau(b, a)).abs() * w[i * v + a] * w[j * v + b];
                        }
                    }
                }
            }
            let residual = remaining_diagonal.iter().fold(0.0_f64, |m, d| m.max(*d));
            Factorization {
                kind: FactorizationKind::Cholesky {
                    threshold,
                    residual,
                },
                vectors: factors.vectors,
                integral_bound: Some(largest * largest),
                fixed_amplitude_bound: Some(bound),
                error_estimate: CHOLESKY_ERROR_PER_OCCUPIED * residual * o as f64,
            }
        }
        Origin::DensityFitting {
            auxiliary,
            offered,
            n_atoms,
        } => Factorization {
            kind: FactorizationKind::DensityFitting {
                auxiliary: auxiliary.to_string(),
                offered,
            },
            vectors: factors.vectors,
            integral_bound: None,
            fixed_amplitude_bound: None,
            error_estimate: RI_ERROR_PER_ATOM * n_atoms as f64,
        },
    }
}

/// What the factors' own error measure says without amplitudes: how they
/// were made and the budgeted estimate, with neither bound evaluated.
///
/// For a local method that never holds the `o²v²` amplitude array the
/// fixed-amplitude bound of [`measure`] would need; the estimate is the same
/// heuristic either way.
pub(super) fn scale(reference: &Reference<'_>, shape: &Shape) -> Factorization {
    let factors = &reference.factors;
    match factors.origin {
        Origin::Cholesky {
            threshold,
            remaining_diagonal,
        } => {
            let residual = remaining_diagonal.iter().fold(0.0_f64, |m, d| m.max(*d));
            Factorization {
                kind: FactorizationKind::Cholesky {
                    threshold,
                    residual,
                },
                vectors: factors.vectors,
                integral_bound: None,
                fixed_amplitude_bound: None,
                error_estimate: CHOLESKY_ERROR_PER_OCCUPIED * residual * shape.o as f64,
            }
        }
        Origin::DensityFitting { .. } => measure(reference, shape, &[], &[]),
    }
}

/// The sizes a factorised workspace is counted from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dimensions {
    /// Atomic-orbital basis functions.
    pub basis_functions: usize,
    /// Molecular orbitals, frozen ones included.
    pub orbitals: usize,
    /// Correlated occupied orbitals, `o`.
    pub active_occupied: usize,
    /// Virtual orbitals, `v`.
    pub virtuals: usize,
    /// Vectors in the factorisation.
    pub vectors: usize,
}

impl Dimensions {
    pub(super) fn of(shape: &Shape, factors: &Factors<'_>) -> Self {
        Self {
            basis_functions: shape.nbf,
            orbitals: shape.nmo,
            active_occupied: shape.o,
            virtuals: shape.v,
            vectors: factors.vectors,
        }
    }
}
