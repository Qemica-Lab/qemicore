//! Unrestricted coupled cluster from three-index integral factors: no `nbf⁴`
//! array, no `n⁴` molecular-orbital array, no `v⁴` block, no `o·v³` block.
//!
//! The dense unrestricted methods of the parent module transform the `nbf⁴`
//! atomic-orbital array three times and hold `⟨ab‖ef⟩` in three spin blocks
//! and `⟨ma‖ef⟩` in six, which is what stops them at
//! [`super::MAX_ACTIVE_ORBITALS`]. Here the integrals arrive as the factors
//! of [`crate::cc::factorized`],
//!
//! ```text
//! (μν|λσ) ≈ Σ_Q B^Q_μν B^Q_λσ
//! ```
//!
//! from a pivoted Cholesky decomposition or from density fitting, and are
//! transformed once per spin. [`ccsd`] solves the amplitude equations of
//! [`super::ccsd`] — the same function evaluates the residual, with the six
//! terms that read a block of three or four virtual indices handed to this
//! module — and [`triples`] evaluates the `(T)` formula of
//! [`super::triples`] with the same per-triple kernel, its `⟨pe‖bc⟩`
//! integrals built an occupied spin orbital at a time.
//!
//! # What a reference is, here
//!
//! [`Reference`] is the parent's reference with the integral array replaced
//! by [`Factors`] and a statement of where the two Fock matrices come from,
//! [`MeanField`]:
//!
//! - [`MeanField::Factors`]: both Fock matrices and the reference energy are
//!   built from the factors. Coupled cluster of one Hamiltonian, the
//!   factorised one, with the Brillouin and canonical conditions measured in
//!   it; the choice for Cholesky factors.
//! - [`MeanField::Canonical`]: the orbitals are asserted canonical UHF
//!   orbitals with the supplied orbital energies, and only the fluctuation
//!   potential comes from the factors; the conventional density-fitted
//!   coupled cluster with a correlation-fitting set.
//! - [`MeanField::Fock`]: the two Fock matrices are supplied in the atomic
//!   orbitals, as the self-consistent field built them, and are transformed
//!   to whatever orbitals the reference names. This is what a determinant
//!   that is not canonical UHF needs when the factors are a correlation fit:
//!   ROHF orbitals, semicanonical or not.
//!
//! # What is stored, and what is not
//!
//! For `o_σ` correlated occupied and `v_σ` virtual orbitals of spin `σ` over
//! `N` vectors:
//!
//! | quantity | size | where |
//! |---|---|---|
//! | `B^Q_pq` over one spin's orbitals | `N·nmo²` | transient, one spin at a time |
//! | `B^Q_ac`, `B^Q_kc` per spin | `N·Σ(v² + o·v)` | both methods |
//! | `⟨oo‖oo⟩`, `⟨oo‖ov⟩`, `⟨oo‖vv⟩`, `⟨ov‖vo⟩`, six spin blocks each | `O(o²v²)` | CCSD |
//! | a ladder slice batch | `(o + 1)·v²` | CCSD, per thread |
//! | `⟨pe‖bc⟩` for one occupied spin orbital `p` | `3 v³` | `(T)`, three per thread |
//! | `⟨ma‖ef⟩` | `o·v³` | **never** |
//! | `⟨ab‖ef⟩` | `v⁴` | **never** |
//! | `(pq|rs)` over the orbitals | `n⁴` | **never** |
//! | `(μν|λσ)` | `nbf⁴` | **never** |
//!
//! # The ceiling
//!
//! [`crate::cc::factorized::MAX_WORKSPACE_BYTES`] against each method's own
//! `workspace_bytes`, as for the closed shell, and the context's memory
//! budget before it.
//!
//! # The error the factors carry
//!
//! As [`crate::cc::factorized`] states it: for Cholesky factors a bound on
//! every `(ia|jb)` and on the energy functional at fixed amplitudes, and a
//! budget term that is a labelled scale, not a bound — the largest remaining
//! diagonal times the mean number of correlated occupied orbitals per spin;
//! for a fit, RI-MP2's per-atom figure.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use qemicore_tensor::workspace::Reservation;

use super::blocks::{ALPHA, BETA, Blocked, contract, key_of};
use super::semicanonical::{Semicanonical, from_fock};
use super::system::{self, Amplitudes, Ladder, Shape, System};
use super::{Reference as DenseReference, SpinOrbitals};
use crate::cc::factorized::{
    self as closed, CHOLESKY_ERROR_PER_OCCUPIED, Factorization, FactorizationKind, Factors,
    MAX_WORKSPACE_BYTES, Origin, blocks as factor_blocks,
};
use crate::cc::tensor::Tensor;
use crate::mp2::RI_ERROR_PER_ATOM;

pub(super) mod slabs;
pub(super) mod virtuals;

pub mod ccsd;
pub mod triples;

pub use ccsd::FactorizedUccsd;
pub use triples::FactorizedUtriples;

/// What the two Fock matrices and the reference energy are built from.
#[derive(Debug, Clone, Copy)]
pub enum MeanField<'a> {
    /// The same factors as the correlation integrals: coupled cluster of the
    /// factorised Hamiltonian, with the Brillouin and canonical conditions
    /// measured in it.
    Factors,
    /// The orbitals are canonical UHF orbitals with these energies, one per
    /// coefficient column of each spin, `[α, β]`: each Fock matrix is the
    /// diagonal of its energies and has no occupied–virtual block, on the
    /// caller's word. The reference energy returned is
    /// `½ Σ_σ Σ_k (h_kk + ε_k)`.
    Canonical {
        /// Orbital energies per spin, `nmo` each, in column order.
        orbital_energies: [&'a [f64]; 2],
    },
    /// The Fock matrices of the two spins in the atomic orbitals, `nbf × nbf`
    /// and symmetric, as the self-consistent field built them from the
    /// determinant's own densities: `F_σ = h + J[P_α + P_β] − K[P_σ]`. They
    /// are transformed to the reference's orbitals, whatever those are, and
    /// the Brillouin and canonical conditions are measured on the result.
    /// The reference energy returned is `½ Σ_σ Tr P_σ (h + F_σ)`.
    Fock {
        /// The α Fock matrix.
        alpha: &'a Matrix<f64>,
        /// The β Fock matrix.
        beta: &'a Matrix<f64>,
    },
}

/// A single-determinant reference with separate α and β orbitals, and the
/// factorised Hamiltonian it lives in.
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
    /// What the Fock matrices are built from.
    pub mean_field: MeanField<'a>,
    /// The α orbitals and their occupation.
    pub alpha: SpinOrbitals<'a>,
    /// The β orbitals and their occupation.
    pub beta: SpinOrbitals<'a>,
}

impl<'a> Reference<'a> {
    /// A one-orbital-set factorised reference in the unrestricted formalism:
    /// both spins read the same coefficient matrix, and an asserted
    /// canonical mean field is asserted for both.
    #[must_use]
    pub fn from_restricted(reference: &closed::Reference<'a>) -> Self {
        Self {
            core_hamiltonian: reference.core_hamiltonian,
            overlap: reference.overlap,
            factors: reference.factors,
            mean_field: match reference.mean_field {
                closed::MeanField::Factors => MeanField::Factors,
                closed::MeanField::Canonical { orbital_energies } => MeanField::Canonical {
                    orbital_energies: [orbital_energies, orbital_energies],
                },
            },
            alpha: SpinOrbitals {
                coefficients: reference.coefficients,
                occupied: reference.alpha,
            },
            beta: SpinOrbitals {
                coefficients: reference.coefficients,
                occupied: reference.beta,
            },
        }
    }

    /// The same Hamiltonian and mean field with other orbitals.
    #[must_use]
    pub fn with_orbitals(&self, alpha: &'a Matrix<f64>, beta: &'a Matrix<f64>) -> Self {
        Self {
            alpha: SpinOrbitals {
                coefficients: alpha,
                occupied: self.alpha.occupied,
            },
            beta: SpinOrbitals {
                coefficients: beta,
                occupied: self.beta.occupied,
            },
            ..*self
        }
    }
}

/// The sizes an unrestricted factorised workspace is counted from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dimensions {
    /// Atomic-orbital basis functions.
    pub basis_functions: usize,
    /// Molecular orbitals of each spin, frozen ones included.
    pub orbitals: usize,
    /// Correlated occupied orbitals, `[α, β]`.
    pub active_occupied: [usize; 2],
    /// Virtual orbitals, `[α, β]`.
    pub virtuals: [usize; 2],
    /// Vectors in the factorisation.
    pub vectors: usize,
}

impl Dimensions {
    pub(super) fn of(shape: &Shape, factors: &Factors<'_>) -> Self {
        Self {
            basis_functions: shape.nbf,
            orbitals: shape.nmo,
            active_occupied: shape.spaces.o,
            virtuals: shape.spaces.v,
            vectors: factors.vectors,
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
fn orbital_view<'a>(reference: &Reference<'a>) -> DenseReference<'a> {
    DenseReference {
        core_hamiltonian: reference.core_hamiltonian,
        overlap: reference.overlap,
        eri: &[],
        alpha: reference.alpha,
        beta: reference.beta,
    }
}

/// Decide everything that the sizes decide.
///
/// # Errors
/// Returns [`QError::Unsupported`] for factors that are linearly dependent
/// by count, and [`QError::InvalidInput`] for everything the dense module
/// refuses about the matrices, the orbitals and the frozen core, for factors
/// that do not match the basis or their own stated origin, for a threshold
/// out of range, and for an asserted mean field of the wrong shape.
pub(super) fn shape(reference: &Reference<'_>, frozen_core: Option<usize>) -> Result<Shape> {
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
                "{} vectors over {nbf} basis functions need vectors x nbf^2 elements and at \
                 least one vector; the array holds {}",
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
                 unrestricted coupled-cluster entry points, or a smaller auxiliary basis"
                    .into(),
            ),
        });
    }
    closed::check_origin(factors)?;
    match reference.mean_field {
        MeanField::Factors => {}
        MeanField::Canonical { orbital_energies } => {
            for (name, energies) in system::SPIN_NAMES.iter().zip(orbital_energies) {
                if energies.len() != shape.nmo || energies.iter().any(|e| !e.is_finite()) {
                    return Err(invalid(
                        "corr.reference",
                        format!(
                            "{} {name} orbital energies for {} molecular orbitals, or one of \
                             them is not finite",
                            energies.len(),
                            shape.nmo
                        ),
                    ));
                }
            }
        }
        MeanField::Fock { alpha, beta } => {
            for (name, fock) in system::SPIN_NAMES.iter().zip([alpha, beta]) {
                if fock.rows() != nbf || fock.cols() != nbf {
                    return Err(invalid(
                        "corr.reference",
                        format!(
                            "the {name} Fock matrix is {}x{}, not {nbf}x{nbf}",
                            fock.rows(),
                            fock.cols()
                        ),
                    ));
                }
                if !fock.all_finite() || !fock.is_symmetric(1e-10 * fock.max_abs().max(1.0)) {
                    return Err(invalid(
                        "corr.reference",
                        format!("the {name} Fock matrix is not finite or not symmetric"),
                    ));
                }
            }
        }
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
            "factorised unrestricted {method} over {:?} correlated occupied and {:?} virtual \
             orbitals (alpha, beta) and {vectors} vectors: a workspace of {bytes} bytes; the \
             ceiling is {MAX_WORKSPACE_BYTES}",
            shape.spaces.o, shape.spaces.v
        ),
        hint: Some(
            "no nbf^4 array, no v^4 block and no o.v^3 block is formed; what remains is the \
             amplitudes in their spin blocks, the arrays of their size and the factors, and a \
             larger open-shell problem needs a local treatment, which does not exist here"
                .into(),
        ),
    })
}

/// A matrix in one spin's orbitals, row-major `nmo × nmo`: `Cᵀ M C`.
fn in_orbitals(matrix: &Matrix<f64>, coefficients: &Matrix<f64>) -> Vec<f64> {
    let (nbf, nmo) = (coefficients.rows(), coefficients.cols());
    let mut half = vec![0.0; nbf * nmo];
    for mu in 0..nbf {
        for q in 0..nmo {
            let mut acc = 0.0;
            for nu in 0..nbf {
                acc += matrix.get(mu, nu) * coefficients.get(nu, q);
            }
            half[mu * nmo + q] = acc;
        }
    }
    let mut out = vec![0.0; nmo * nmo];
    for p in 0..nmo {
        for q in 0..nmo {
            let mut acc = 0.0;
            for mu in 0..nbf {
                acc += coefficients.get(mu, p) * half[mu * nmo + q];
            }
            out[p * nmo + q] = acc;
        }
    }
    out
}

/// `Γ_Q = Σ_σ Σ_k B^Q_kk` over every occupied orbital of both spins, from
/// the factors in the atomic orbitals and the total density:
/// `Γ_Q = Σ_μν B^Q_μν (P_α + P_β)_μν`. One task per vector, each a serial
/// sum in index order.
fn coulomb_weights(ctx: &Ctx, reference: &Reference<'_>, shape: &Shape) -> Result<Vec<f64>> {
    let nbf = shape.nbf;
    let mut density = vec![0.0; nbf * nbf];
    for (spin, orbitals) in [reference.alpha, reference.beta].into_iter().enumerate() {
        let c = orbitals.coefficients;
        for mu in 0..nbf {
            for nu in 0..nbf {
                let mut acc = 0.0;
                for k in 0..shape.occupied[spin] {
                    acc += c.get(mu, k) * c.get(nu, k);
                }
                density[mu * nbf + nu] += acc;
            }
        }
    }
    reference
        .factors
        .data
        .par_chunks(nbf * nbf)
        .map(|vector| -> Result<f64> {
            ctx.check_cancelled()?;
            let mut acc = 0.0;
            for (b, p) in vector.iter().zip(&density) {
                acc += b * p;
            }
            Ok(acc)
        })
        .collect()
}

/// One spin's part of the prepared problem.
struct SpinPart {
    /// The Fock matrix over the correlated orbitals, row-major `n × n`.
    fock: Vec<f64>,
    /// `Σ_k h_kk` over every occupied orbital.
    one_electron: f64,
    /// What the mean field adds to the energy for this spin: the exchange
    /// sum `Σ_Q Σ_kl (B^Q_kl)²` for factors, `Σ_k ε_k` for asserted
    /// energies, `Σ_k f_kk` for a supplied Fock matrix.
    second: f64,
    /// `B^Q_ij`, layout `[Q][i][j]`, correlated occupied.
    oo: Vec<f64>,
    /// `B^Q_ia`, layout `[Q][i][a]`.
    ov: Vec<f64>,
    /// `B^Q_ac`, layout `[a][Q][c]`.
    vv: Vec<f64>,
}

/// One spin's Fock matrix over the correlated orbitals, row-major `n × n`,
/// for a mean field that is not built from the factors, and what it adds to
/// the energy: `Σ_k ε_k` for asserted orbital energies, `Σ_k f_kk` for a
/// supplied Fock matrix, over every occupied orbital. Zeros for
/// [`MeanField::Factors`], which [`spin_part`] builds.
fn asserted_fock(reference: &Reference<'_>, shape: &Shape, spin: usize) -> (Vec<f64>, f64) {
    let c = [reference.alpha, reference.beta][spin].coefficients;
    let (nmo, occupied, frozen) = (shape.nmo, shape.occupied[spin], shape.frozen);
    let n = shape.correlated();
    let mut fock = vec![0.0; n * n];
    let mut second = 0.0;
    match reference.mean_field {
        MeanField::Factors => {}
        MeanField::Canonical { orbital_energies } => {
            let energies = orbital_energies[spin];
            for p in 0..n {
                fock[p * n + p] = energies[frozen + p];
            }
            for e in &energies[..occupied] {
                second += e;
            }
        }
        MeanField::Fock { alpha, beta } => {
            let f = in_orbitals([alpha, beta][spin], c);
            for p in 0..n {
                for q in 0..n {
                    fock[p * n + q] = f[(frozen + p) * nmo + frozen + q];
                }
            }
            for k in 0..occupied {
                second += f[k * nmo + k];
            }
        }
    }
    (fock, second)
}

/// Transform the factors to one spin's orbitals, build that spin's Fock
/// matrix, and copy out the three blocks over the correlated orbitals.
fn spin_part(
    ctx: &Ctx,
    reference: &Reference<'_>,
    shape: &Shape,
    spin: usize,
    gamma: &[f64],
) -> Result<SpinPart> {
    let orbitals = [reference.alpha, reference.beta][spin];
    let c = orbitals.coefficients;
    let (nmo, occupied, frozen) = (shape.nmo, shape.occupied[spin], shape.frozen);
    let n = shape.correlated();
    let vectors = reference.factors.vectors;
    let three = factor_blocks::transform(ctx, &reference.factors, c)?;
    let stride = nmo * nmo;

    let h = in_orbitals(reference.core_hamiltonian, c);
    let mut one_electron = 0.0;
    for k in 0..occupied {
        one_electron += h[k * nmo + k];
    }

    let mut fock = vec![0.0; n * n];
    let second = match reference.mean_field {
        MeanField::Canonical { .. } | MeanField::Fock { .. } => {
            let (asserted, second) = asserted_fock(reference, shape, spin);
            fock = asserted;
            second
        }
        MeanField::Factors => {
            // The exchange energy, serially in vector order.
            let mut exchange = 0.0;
            for b in three.chunks(stride) {
                for k in 0..occupied {
                    for x in &b[k * nmo..k * nmo + occupied] {
                        exchange += x * x;
                    }
                }
            }
            // One task per row of the Fock matrix; the vector index ascends
            // inside.
            fock.par_chunks_mut(n)
                .enumerate()
                .try_for_each(|(p, row)| -> Result<()> {
                    ctx.check_cancelled()?;
                    let pp = frozen + p;
                    for (q, g) in gamma.iter().enumerate() {
                        let b = &three[q * stride..(q + 1) * stride];
                        let left = &b[pp * nmo..pp * nmo + occupied];
                        for (r, slot) in row.iter_mut().enumerate() {
                            let rr = frozen + r;
                            let mut exchange = 0.0;
                            for (x, y) in left.iter().zip(&b[rr * nmo..rr * nmo + occupied]) {
                                exchange += x * y;
                            }
                            *slot += g * b[pp * nmo + rr] - exchange;
                        }
                    }
                    for (r, slot) in row.iter_mut().enumerate() {
                        *slot += h[pp * nmo + frozen + r];
                    }
                    Ok(())
                })?;
            exchange
        }
    };

    let active = frozen..occupied;
    let virtuals = occupied..nmo;
    let v = virtuals.len();
    let oo = factor_blocks::extract(&three, vectors, nmo, active.clone(), active.clone());
    let ov = factor_blocks::extract(&three, vectors, nmo, active, virtuals);
    let mut vv = Vec::with_capacity(v * vectors * v);
    for a in 0..v {
        for q in 0..vectors {
            let row = q * stride + (occupied + a) * nmo + occupied;
            vv.extend_from_slice(&three[row..row + v]);
        }
    }
    Ok(SpinPart {
        fock,
        one_electron,
        second,
        oo,
        ov,
        vv,
    })
}

/// What both methods need before any integral block: the factors checked
/// and transformed per spin, and the mean field measured.
struct Common {
    /// The system with its Fock blocks and spin overlaps and no integral
    /// block.
    sys: System,
    /// `B^Q_ij` per spin, `[Q][i][j]`.
    oo: [Vec<f64>; 2],
    /// `B^Q_ia` per spin, `[Q][i][a]`.
    ov: [Vec<f64>; 2],
    /// `B^Q_ac` per spin, `[a][Q][c]`.
    vv: [Vec<f64>; 2],
}

/// Check the orbitals and the factors, transform one spin at a time, and
/// build the mean field.
fn common(ctx: &Ctx, reference: &Reference<'_>, shape: Shape) -> Result<Common> {
    ctx.check_cancelled()?;
    let view = orbital_view(reference);
    system::check_orthonormal(&view)?;
    factor_blocks::check_vectors(ctx, &reference.factors)?;
    let gamma = match reference.mean_field {
        MeanField::Factors => coulomb_weights(ctx, reference, &shape)?,
        MeanField::Canonical { .. } | MeanField::Fock { .. } => Vec::new(),
    };
    let alpha = spin_part(ctx, reference, &shape, ALPHA, &gamma)?;
    let beta = spin_part(ctx, reference, &shape, BETA, &gamma)?;
    let one_electron = alpha.one_electron + beta.one_electron;
    let reference_energy = match reference.mean_field {
        MeanField::Factors => {
            let mut coulomb = 0.0;
            for g in &gamma {
                coulomb += g * g;
            }
            one_electron + 0.5 * coulomb - 0.5 * (alpha.second + beta.second)
        }
        MeanField::Canonical { .. } | MeanField::Fock { .. } => {
            0.5 * (one_electron + alpha.second + beta.second)
        }
    };
    let sys = system::from_mean_field(&view, shape, &[alpha.fock, beta.fock], reference_energy)?;
    Ok(Common {
        sys,
        oo: [alpha.oo, beta.oo],
        ov: [alpha.ov, beta.ov],
        vv: [alpha.vv, beta.vv],
    })
}

/// The semicanonical orbitals of the determinant `reference` describes, in
/// the mean field it names, for a coupled-cluster calculation with
/// `frozen_core` frozen orbitals of each spin: the factorised counterpart of
/// [`super::semicanonical::orbitals`].
///
/// The Fock matrices are the ones the factorised methods would use: built
/// from the factors, or supplied. With [`MeanField::Canonical`] the Fock
/// matrices are diagonal by assertion and the orbitals come back as they
/// were given, up to the order within each block. Use the result with
/// [`Reference::with_orbitals`].
///
/// # Errors
/// As [`ccsd::run`] for the reference, the factors and the frozen core;
/// [`QError::MemoryExceeded`] when the transformed factors of one spin and
/// the blocks copied out of them do not fit the budget.
pub fn semicanonical(
    ctx: &Ctx,
    reference: &Reference<'_>,
    frozen_core: Option<usize>,
) -> Result<Semicanonical> {
    let ctx = ctx.child("corr/semicanonical/factorized");
    ctx.check_cancelled()?;
    let shape = shape(reference, frozen_core)?;
    system::check_orthonormal(&orbital_view(reference))?;
    let fock = match reference.mean_field {
        MeanField::Canonical { .. } | MeanField::Fock { .. } => {
            [ALPHA, BETA].map(|spin| asserted_fock(reference, &shape, spin).0)
        }
        MeanField::Factors => {
            let count = || -> Option<u128> {
                let (n, nbf, nmo) = (
                    reference.factors.vectors as u128,
                    shape.nbf as u128,
                    shape.nmo as u128,
                );
                n.checked_mul(nmo.checked_mul(nmo)?)?
                    .checked_mul(2)?
                    .checked_add((rayon::current_num_threads() as u128).checked_mul(nbf * nmo)?)
            };
            let bytes = count()
                .and_then(crate::cc::system::mebibytes)
                .ok_or_else(|| invalid("corr.uccsd", "workspace byte count overflow".into()))?;
            check_ceiling(
                "semicanonicalisation",
                &shape,
                reference.factors.vectors,
                bytes,
            )?;
            let _workspace = Reservation::new(&ctx, bytes)?;
            factor_blocks::check_vectors(&ctx, &reference.factors)?;
            let gamma = coulomb_weights(&ctx, reference, &shape)?;
            let alpha = spin_part(&ctx, reference, &shape, ALPHA, &gamma)?.fock;
            let beta = spin_part(&ctx, reference, &shape, BETA, &gamma)?.fock;
            [alpha, beta]
        }
    };
    from_fock(&ctx, &shape, [reference.alpha, reference.beta], &fock)
}

/// A three-index factor block per spin as a spin-blocked tensor: `dims`
/// gives each spin's shape and `spin_axes` which two axes carry the spin.
fn blocked(
    data: [Vec<f64>; 2],
    dims: impl Fn(usize) -> [usize; 3],
    spin_axes: [usize; 2],
) -> Result<Blocked> {
    let mut out = Blocked::new();
    for (spin, data) in data.into_iter().enumerate() {
        let mut spins = [ALPHA; 3];
        for axis in spin_axes {
            spins[axis] = spin;
        }
        out.insert(key_of(&spins), Tensor::from_data(&dims(spin), data)?);
    }
    Ok(out)
}

/// The system UCCSD iterates on, and the factors its virtual-heavy terms
/// contract; `None` for the factors when nothing is correlated.
///
/// Every antisymmetrised block with at most two virtual indices is assembled
/// from the factors and stored,
///
/// ```text
/// ⟨mn‖ef⟩ = (me|nf) − (mf|ne)      ⟨mn‖ie⟩ = (mi|ne) − (ni|me)
/// ⟨mn‖ij⟩ = (mi|nj) − (mj|ni)      ⟨mb‖ej⟩ = (me|bj) − (mj|be)
/// ```
///
/// each line one spin-blocked contraction over the vector index; the
/// `⟨ma‖ef⟩` slot of the system and the `⟨ab‖ef⟩` slot of its ladder blocks
/// are left without elements.
pub(super) fn prepare_ccsd(
    ctx: &Ctx,
    reference: &Reference<'_>,
    shape: Shape,
) -> Result<(System, Option<virtuals::FactoredVirtuals>)> {
    let Common {
        mut sys,
        oo,
        ov,
        vv,
    } = common(ctx, reference, shape)?;
    if !shape.correlates() {
        return Ok((sys, None));
    }
    let (spaces, n) = (shape.spaces, reference.factors.vectors);
    let oo = blocked(oo, |s| [n, spaces.o[s], spaces.o[s]], [1, 2])?;
    let factored = virtuals::FactoredVirtuals::new(spaces, n, ov, vv)?;
    let (ov, vv) = (factored.ov(), factored.vv());
    let c = |a: &Blocked, la: &str, b: &Blocked, lb: &str, out: &str| -> Result<Blocked> {
        contract(ctx, a, la, b, lb, out)
    };
    sys.oovv = c(ov, "Qme", ov, "Qnf", "mnef")?.antisymmetrised("mnef", 'e', 'f')?;
    sys.ooov = c(&oo, "Qmi", ov, "Qne", "mnie")?.antisymmetrised("mnie", 'm', 'n')?;
    let mut ovvo = c(ov, "Qme", ov, "Qjb", "mbej")?;
    ovvo.add(-1.0, &c(&oo, "Qmj", vv, "bQe", "mbej")?)?;
    sys.ladder = Some(Ladder {
        oooo: c(&oo, "Qmi", &oo, "Qnj", "mnij")?.antisymmetrised("mnij", 'i', 'j')?,
        ovvo,
        // No element: the particle ladder is evaluated from the factors.
        vvvv: Blocked::new(),
    });
    Ok((sys, Some(factored)))
}

/// The system `(T)` reads — the mean field, `⟨mn‖ef⟩` and `⟨mn‖ie⟩` — and
/// the factors its `⟨pe‖bc⟩` slabs are built from. The `⟨ma‖ef⟩` slot of the
/// system is left without elements.
pub(super) fn prepare_triples(
    ctx: &Ctx,
    reference: &Reference<'_>,
    shape: Shape,
) -> Result<(System, slabs::SlabFactors)> {
    let Common {
        mut sys,
        oo,
        ov,
        vv,
    } = common(ctx, reference, shape)?;
    let (spaces, n) = (shape.spaces, reference.factors.vectors);
    if shape.correlates() {
        let oo = blocked(oo, |s| [n, spaces.o[s], spaces.o[s]], [1, 2])?;
        let ov = blocked(ov.clone(), |s| [n, spaces.o[s], spaces.v[s]], [1, 2])?;
        sys.oovv =
            contract(ctx, &ov, "Qme", &ov, "Qnf", "mnef")?.antisymmetrised("mnef", 'e', 'f')?;
        sys.ooov =
            contract(ctx, &oo, "Qmi", &ov, "Qne", "mnie")?.antisymmetrised("mnie", 'm', 'n')?;
    }
    Ok((sys, slabs::SlabFactors::new(spaces, n, ov, vv)))
}

/// The weights `w_ia = Σ_μν |C_μi| |C_νa| √d_μν` of one spin over its
/// correlated occupied and virtual orbitals, `[i·v + a]`, from a Cholesky
/// decomposition's remaining diagonal `d`: `w_ia w_jb` bounds `|Δ(ia|jb)|`
/// under the positive-semidefinite-residual premise.
fn residual_weights(
    coefficients: &Matrix<f64>,
    shape: &Shape,
    spin: usize,
    remaining_diagonal: &[f64],
) -> Vec<f64> {
    let (nbf, o, v) = (shape.nbf, shape.spaces.o[spin], shape.spaces.v[spin]);
    let mut half = vec![0.0; nbf * v];
    for mu in 0..nbf {
        for a in 0..v {
            let column = coefficients.column(shape.occupied[spin] + a);
            let mut acc = 0.0;
            for (d, c) in remaining_diagonal[mu * nbf..(mu + 1) * nbf]
                .iter()
                .zip(column)
            {
                acc += d.max(0.0).sqrt() * c.abs();
            }
            half[mu * v + a] = acc;
        }
    }
    let mut w = vec![0.0; o * v];
    for i in 0..o {
        let column = coefficients.column(shape.frozen + i);
        for a in 0..v {
            let mut acc = 0.0;
            for (mu, c) in column.iter().enumerate() {
                acc += c.abs() * half[mu * v + a];
            }
            w[i * v + a] = acc;
        }
    }
    w
}

/// What the factors' own error measure says about a set of amplitudes.
///
/// For Cholesky factors the weights `w_ia` of each spin give a bound on
/// every `(ia|jb)` and on the change of the energy functional at the given
/// amplitudes,
///
/// ```text
/// ½ Σ_σ Σ |τ_ij^ab| w_ia w_jb  (σσ)  +  Σ |τ_ij^ab| w_ia w_jb  (αβ)
/// ```
///
/// which is what `¼ ⟨ij‖ab⟩ τ_ij^ab` over spin orbitals is in the integrals
/// `(ia|jb)`; the estimate is the residual's scale times the mean number of
/// correlated occupied orbitals per spin. For a fit the estimate is
/// RI-MP2's.
pub(super) fn measure(
    reference: &Reference<'_>,
    shape: &Shape,
    amplitudes: Amplitudes<'_>,
) -> Factorization {
    let factors = &reference.factors;
    match factors.origin {
        Origin::Cholesky {
            threshold,
            remaining_diagonal,
        } => {
            let spaces = shape.spaces;
            let w = [reference.alpha, reference.beta].map(|orbitals| orbitals.coefficients);
            let w = [ALPHA, BETA]
                .map(|spin| residual_weights(w[spin], shape, spin, remaining_diagonal));
            let largest = w.iter().flatten().fold(0.0_f64, |m, x| m.max(*x));
            // Serial, in index order.
            let mut bound = 0.0;
            for spin in [ALPHA, BETA] {
                let (o, v) = (spaces.o[spin], spaces.v[spin]);
                let (t1, t2, w) = (amplitudes.t1[spin], amplitudes.same[spin], &w[spin]);
                for i in 0..o {
                    for j in 0..o {
                        for a in 0..v {
                            for b in 0..v {
                                let tau = t2[((i * o + j) * v + a) * v + b]
                                    + t1[i * v + a] * t1[j * v + b]
                                    - t1[i * v + b] * t1[j * v + a];
                                bound += 0.5 * tau.abs() * w[i * v + a] * w[j * v + b];
                            }
                        }
                    }
                }
            }
            let (oa, ob, va, vb) = (
                spaces.o[ALPHA],
                spaces.o[BETA],
                spaces.v[ALPHA],
                spaces.v[BETA],
            );
            for i in 0..oa {
                for j in 0..ob {
                    for a in 0..va {
                        for b in 0..vb {
                            let tau = amplitudes.mixed[((i * ob + j) * va + a) * vb + b]
                                + amplitudes.t1[ALPHA][i * va + a]
                                    * amplitudes.t1[BETA][j * vb + b];
                            bound += tau.abs() * w[ALPHA][i * va + a] * w[BETA][j * vb + b];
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
                error_estimate: CHOLESKY_ERROR_PER_OCCUPIED * residual * 0.5 * (oa + ob) as f64,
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
