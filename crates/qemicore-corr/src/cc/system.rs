//! The reference, measured: shape checks, the Fock matrix, the integral blocks.
//!
//! Both coupled-cluster methods begin here, and nothing here is specific to
//! either. A [`Shape`] is what can be decided from the sizes alone, before any
//! arithmetic, and is where every refusal that does not need a number is made.
//! A [`System`] is the prepared problem: the Fock matrix in the molecular
//! orbitals, split into its three blocks, and the two-electron integrals over
//! the correlated orbitals sorted into the blocks the equations name.
//!
//! # Frozen core
//!
//! Frozen orbitals enter exactly once, through the density the Fock matrix is
//! built from. After that they are gone: the integral transformation runs over
//! the correlated orbitals only, so every index in every block already means
//! "active occupied" or "virtual" and no contraction has to remember to skip
//! anything.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use rayon::prelude::*;

use super::tensor::Tensor;
use super::{MAX_ACTIVE_ORBITALS, ORTHONORMALITY_TOLERANCE, Reference};
use crate::ao2mo;

/// The sizes of a coupled-cluster problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Shape {
    /// Atomic-orbital basis functions.
    pub(super) nbf: usize,
    /// Molecular orbitals; fewer than `nbf` when the SCF dropped linear
    /// dependencies.
    pub(super) nmo: usize,
    /// Doubly occupied orbitals, frozen ones included.
    pub(super) occupied: usize,
    /// Occupied orbitals excluded from the correlation treatment.
    pub(super) frozen: usize,
    /// Correlated occupied orbitals.
    pub(super) o: usize,
    /// Virtual orbitals.
    pub(super) v: usize,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// The one-electron matrices and the coefficients: conforming, finite,
/// symmetric where they must be.
fn check_matrices(reference: &Reference<'_>, nbf: usize) -> Result<()> {
    for (name, matrix) in [
        ("core Hamiltonian", reference.core_hamiltonian),
        ("overlap", reference.overlap),
    ] {
        if matrix.rows() != nbf || matrix.cols() != nbf {
            return Err(invalid(
                "corr.reference",
                format!(
                    "the {name} matrix is {}x{}, not {nbf}x{nbf}",
                    matrix.rows(),
                    matrix.cols()
                ),
            ));
        }
        if !matrix.all_finite() {
            return Err(invalid(
                "corr.reference",
                format!("the {name} matrix has a non-finite element"),
            ));
        }
        if !matrix.is_symmetric(1e-10 * matrix.max_abs().max(1.0)) {
            return Err(invalid(
                "corr.reference",
                format!("the {name} matrix is not symmetric"),
            ));
        }
    }
    if !reference.coefficients.all_finite() {
        return Err(invalid(
            "corr.reference",
            "the orbital coefficients have a non-finite element".into(),
        ));
    }
    Ok(())
}

/// Decide everything that the sizes decide.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an open-shell reference and for a
/// problem above [`MAX_ACTIVE_ORBITALS`], and [`QError::InvalidInput`] for
/// arrays that disagree with one another, non-finite or asymmetric matrices,
/// more frozen orbitals than occupied ones, or no virtual orbital.
pub(super) fn shape(reference: &Reference<'_>, frozen_core: Option<usize>) -> Result<Shape> {
    if reference.alpha != reference.beta {
        return Err(QError::Unsupported {
            what: format!(
                "open-shell coupled cluster: the reference has {} alpha and {} beta \
                 occupied orbitals",
                reference.alpha, reference.beta
            ),
            hint: Some(
                "this entry point solves the closed-shell spin-adapted equations only; a \
                 UHF or ROHF determinant goes to `cc::unrestricted`, which takes separate \
                 alpha and beta orbitals"
                    .into(),
            ),
        });
    }
    let shape = sizes(reference, frozen_core)?;
    let (nbf, o, v) = (shape.nbf, shape.o, shape.v);
    if o + v > MAX_ACTIVE_ORBITALS {
        return Err(QError::Unsupported {
            what: format!(
                "dense coupled cluster over {} correlated orbitals ({o} occupied, {v} \
                 virtual); the ceiling is {MAX_ACTIVE_ORBITALS}",
                o + v
            ),
            hint: Some(
                "the four-index integral blocks are stored whole; a larger problem needs \
                 density-fitted or Cholesky integrals: `cc::factorized` solves the same \
                 equations from three-index factors"
                    .into(),
            ),
        });
    }
    if nbf.checked_pow(4) != Some(reference.eri.len()) {
        return Err(invalid(
            "corr.reference",
            format!(
                "the integral array holds {} elements, not nbf^4 for {nbf} basis functions",
                reference.eri.len()
            ),
        ));
    }
    Ok(shape)
}

/// The part of [`shape`] that does not depend on how the two-electron
/// integrals are held: the orbital counts of a closed shell with
/// `reference.alpha` doubly occupied orbitals, and every refusal that reads
/// only the one-electron matrices and the coefficients. The integral array
/// and `reference.beta` are not looked at; the caller has refused an open
/// shell.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for arrays that disagree with one
/// another, non-finite or asymmetric matrices, more frozen orbitals than
/// occupied ones, or no virtual orbital.
pub(super) fn sizes(reference: &Reference<'_>, frozen_core: Option<usize>) -> Result<Shape> {
    let nbf = reference.coefficients.rows();
    let nmo = reference.coefficients.cols();
    if nbf == 0 || nmo == 0 || nmo > nbf {
        return Err(invalid(
            "corr.reference",
            format!("{nmo} molecular orbitals over {nbf} basis functions"),
        ));
    }
    check_matrices(reference, nbf)?;

    let occupied = reference.alpha;
    if occupied == 0 {
        return Err(invalid(
            "corr.reference",
            "no occupied orbital: there are no electrons to correlate".into(),
        ));
    }
    if occupied >= nmo {
        return Err(invalid(
            "corr.reference",
            format!(
                "{occupied} occupied orbitals out of {nmo}; coupled cluster needs at least \
                 one virtual"
            ),
        ));
    }
    let frozen = frozen_core.unwrap_or(0);
    if frozen > occupied {
        return Err(invalid(
            "corr.frozen_core",
            format!("{frozen} frozen orbitals but only {occupied} are occupied"),
        ));
    }
    let o = occupied - frozen;
    let v = nmo - occupied;

    Ok(Shape {
        nbf,
        nmo,
        occupied,
        frozen,
        o,
        v,
    })
}

/// The integral blocks only CCSD's doubles equation needs.
#[derive(Debug)]
pub(super) struct Ladder {
    /// `(ij|kl)`, layout `[i, j, k, l]`.
    pub(super) oooo: Tensor,
    /// `(ij|ab)`, layout `[i, j, a, b]`.
    pub(super) oovv: Tensor,
    /// `(ac|bd)`, layout `[a, b, c, d]`: the particle ladder in the order its
    /// one contraction reads it, so that contraction copies nothing.
    pub(super) vvvv: Tensor,
}

/// A prepared coupled-cluster problem.
#[derive(Debug)]
pub(super) struct System {
    /// The sizes.
    pub(super) shape: Shape,
    /// Electronic energy of the reference determinant, without nuclear
    /// repulsion.
    pub(super) reference_energy: f64,
    /// Fock matrix, occupied–occupied block, `[i, j]`.
    pub(super) f_oo: Tensor,
    /// Fock matrix, occupied–virtual block, `[i, a]`.
    pub(super) f_ov: Tensor,
    /// Fock matrix, virtual–virtual block, `[a, b]`.
    pub(super) f_vv: Tensor,
    /// Diagonal of `f_oo`.
    pub(super) eo: Vec<f64>,
    /// Diagonal of `f_vv`.
    pub(super) ev: Vec<f64>,
    /// Largest `|f_ia|`.
    pub(super) brillouin: f64,
    /// Largest `|f_ij|`, `|f_ab|` off the diagonal.
    pub(super) off_diagonal: f64,
    /// `(ia|jb)`, layout `[i, a, j, b]`.
    pub(super) ovov: Tensor,
    /// `(ia|jk)`, layout `[i, a, j, k]`.
    pub(super) ovoo: Tensor,
    /// `(ia|bc)`, layout `[i, a, b, c]`.
    pub(super) ovvv: Tensor,
    /// The remaining blocks, when the caller asked for them.
    pub(super) ladder: Option<Ladder>,
}

impl System {
    /// Whether the reference is canonical Hartree–Fock within `tolerance`:
    /// the Brillouin condition holds and the occupied and virtual blocks of
    /// the Fock matrix are diagonal.
    pub(super) fn is_canonical(&self, tolerance: f64) -> bool {
        self.brillouin <= tolerance && self.off_diagonal <= tolerance
    }

    /// The ladder blocks.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if the system was prepared without them.
    pub(super) fn ladder(&self) -> Result<&Ladder> {
        self.ladder.as_ref().ok_or_else(|| QError::Internal {
            location: "corr/cc/system".into(),
            message: "the doubles equation was reached without the ladder integral blocks".into(),
        })
    }
}

/// Largest deviation of `CᵀSC` from the identity.
pub(super) fn orthonormality_error(reference: &Reference<'_>) -> Result<f64> {
    let sc = reference.overlap.matmul(reference.coefficients)?;
    let csc = reference.coefficients.transpose().matmul(&sc)?;
    let mut worst = 0.0_f64;
    for p in 0..csc.rows() {
        for q in 0..csc.cols() {
            let target = if p == q { 1.0 } else { 0.0 };
            worst = worst.max((csc.get(p, q) - target).abs());
        }
    }
    Ok(worst)
}

/// The closed-shell Fock matrix over the correlated orbitals, row-major
/// `n × n`, and the reference determinant's electronic energy.
///
/// `F = h + Σ_λσ D_λσ [2(μν|λσ) − (μλ|νσ)]` with `D = C_occ C_occᵀ` over
/// *every* occupied orbital, frozen ones included: this is the one place the
/// frozen core acts.
fn mean_field(ctx: &Ctx, reference: &Reference<'_>, shape: &Shape) -> Result<(Vec<f64>, f64)> {
    let (nbf, eri, c) = (shape.nbf, reference.eri, reference.coefficients);
    let mut density = vec![0.0; nbf * nbf];
    for lambda in 0..nbf {
        for sigma in 0..nbf {
            let mut acc = 0.0;
            for k in 0..shape.occupied {
                acc += c.get(lambda, k) * c.get(sigma, k);
            }
            density[lambda * nbf + sigma] = acc;
        }
    }

    // One task per row of the two-electron part; each element is one ordered
    // sum over the density.
    let mut g = vec![0.0; nbf * nbf];
    g.par_chunks_mut(nbf)
        .enumerate()
        .try_for_each(|(mu, row)| -> Result<()> {
            ctx.check_cancelled()?;
            for (nu, slot) in row.iter_mut().enumerate() {
                let mut acc = 0.0;
                for lambda in 0..nbf {
                    for sigma in 0..nbf {
                        acc += density[lambda * nbf + sigma]
                            * (2.0 * eri[((mu * nbf + nu) * nbf + lambda) * nbf + sigma]
                                - eri[((mu * nbf + lambda) * nbf + nu) * nbf + sigma]);
                    }
                }
                *slot = acc;
            }
            Ok(())
        })?;

    let h = reference.core_hamiltonian;
    let mut reference_energy = 0.0;
    for mu in 0..nbf {
        for nu in 0..nbf {
            reference_energy += density[mu * nbf + nu] * (2.0 * h.get(mu, nu) + g[mu * nbf + nu]);
        }
    }

    // f_pq = Σ_μν C_μp F_μν C_νq over the correlated orbitals.
    let n = shape.o + shape.v;
    let mut half = vec![0.0; nbf * n];
    for mu in 0..nbf {
        for q in 0..n {
            let mut acc = 0.0;
            for nu in 0..nbf {
                acc += (h.get(mu, nu) + g[mu * nbf + nu]) * c.get(nu, shape.frozen + q);
            }
            half[mu * n + q] = acc;
        }
    }
    let mut fock = vec![0.0; n * n];
    for p in 0..n {
        for q in 0..n {
            let mut acc = 0.0;
            for mu in 0..nbf {
                acc += c.get(mu, shape.frozen + p) * half[mu * n + q];
            }
            fock[p * n + q] = acc;
        }
    }
    Ok((fock, reference_energy))
}

/// Copy one block out of the `n⁴` array, element by element.
fn gather(
    ctx: &Ctx,
    dims: [usize; 4],
    element: impl Fn(usize, usize, usize, usize) -> f64,
) -> Result<Tensor> {
    let mut data = Vec::with_capacity(dims.iter().product());
    for w in 0..dims[0] {
        ctx.check_cancelled()?;
        for x in 0..dims[1] {
            for y in 0..dims[2] {
                for z in 0..dims[3] {
                    data.push(element(w, x, y, z));
                }
            }
        }
    }
    Tensor::from_data(&dims, data)
}

/// Build the Fock blocks and the integral blocks for `shape`.
///
/// With `with_ladder` the `oooo`, `oovv` and `vvvv` blocks are sorted too;
/// the triples correction does not read them and does not pay for them.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for orbitals that are not orthonormal in
/// the supplied overlap, [`QError::Numeric`] for a reference whose virtual
/// orbitals do not all lie above its occupied ones or whose Fock matrix is
/// not finite, and propagates the transformation's memory and cancellation
/// failures.
pub(super) fn prepare(
    ctx: &Ctx,
    reference: &Reference<'_>,
    shape: Shape,
    with_ladder: bool,
) -> Result<System> {
    ctx.check_cancelled()?;
    let deviation = orthonormality_error(reference)?;
    if deviation.is_nan() || deviation > ORTHONORMALITY_TOLERANCE {
        return Err(invalid(
            "corr.reference",
            format!(
                "the orbitals are not orthonormal in the supplied overlap: CᵀSC differs \
                 from the identity by {deviation:.3e}, above {ORTHONORMALITY_TOLERANCE:e}"
            ),
        ));
    }

    let (fock, reference_energy) = mean_field(ctx, reference, &shape)?;
    if !reference_energy.is_finite() || fock.iter().any(|f| !f.is_finite()) {
        return Err(QError::Numeric {
            operation: "cc/fock".into(),
            message: "the Fock matrix or the reference energy is not finite".into(),
        });
    }
    let blocks = FockBlocks::split(&fock, &shape)?;
    let (ovov, ovoo, ovvv, ladder) = integral_blocks(ctx, reference, &shape, with_ladder)?;
    Ok(System {
        shape,
        reference_energy,
        brillouin: blocks.f_ov.max_abs(),
        f_oo: blocks.f_oo,
        f_ov: blocks.f_ov,
        f_vv: blocks.f_vv,
        eo: blocks.eo,
        ev: blocks.ev,
        off_diagonal: blocks.off_diagonal,
        ovov,
        ovoo,
        ovvv,
        ladder,
    })
}

/// The Fock matrix over the correlated orbitals, cut into its blocks.
pub(super) struct FockBlocks {
    /// Occupied–occupied block, `[i, j]`.
    pub(super) f_oo: Tensor,
    /// Occupied–virtual block, `[i, a]`.
    pub(super) f_ov: Tensor,
    /// Virtual–virtual block, `[a, b]`.
    pub(super) f_vv: Tensor,
    /// Diagonal of `f_oo`.
    pub(super) eo: Vec<f64>,
    /// Diagonal of `f_vv`.
    pub(super) ev: Vec<f64>,
    /// Largest `|f_ij|`, `|f_ab|` off the diagonal.
    pub(super) off_diagonal: f64,
}

impl FockBlocks {
    /// Cut the row-major `n × n` matrix, and refuse a reference whose
    /// amplitude denominators would not all be negative.
    pub(super) fn split(fock: &[f64], shape: &Shape) -> Result<Self> {
        let (o, v) = (shape.o, shape.v);
        let n = o + v;
        let f = |p: usize, q: usize| fock[p * n + q];
        let mut f_oo = Tensor::zeros(&[o, o]);
        let mut f_ov = Tensor::zeros(&[o, v]);
        let mut f_vv = Tensor::zeros(&[v, v]);
        let mut off_diagonal = 0.0_f64;
        for i in 0..o {
            for j in 0..o {
                f_oo.data_mut()[i * o + j] = f(i, j);
                if i != j {
                    off_diagonal = off_diagonal.max(f(i, j).abs());
                }
            }
            for a in 0..v {
                f_ov.data_mut()[i * v + a] = f(i, o + a);
            }
        }
        for a in 0..v {
            for b in 0..v {
                f_vv.data_mut()[a * v + b] = f(o + a, o + b);
                if a != b {
                    off_diagonal = off_diagonal.max(f(o + a, o + b).abs());
                }
            }
        }
        let eo: Vec<f64> = (0..o).map(|i| f(i, i)).collect();
        let ev: Vec<f64> = (0..v).map(|a| f(o + a, o + a)).collect();
        let highest_occupied = eo.iter().fold(f64::NEG_INFINITY, |m, e| m.max(*e));
        let lowest_virtual = ev.iter().fold(f64::INFINITY, |m, e| m.min(*e));
        if o > 0 && (lowest_virtual.is_nan() || lowest_virtual <= highest_occupied) {
            return Err(QError::Numeric {
                operation: "cc/fock".into(),
                message: format!(
                    "the lowest virtual Fock diagonal {lowest_virtual:.6e} does not lie                      above the highest correlated occupied one {highest_occupied:.6e}; the                      reference is not an aufbau ground state and its amplitude denominators                      change sign"
                ),
            });
        }
        Ok(Self {
            f_oo,
            f_ov,
            f_vv,
            eo,
            ev,
            off_diagonal,
        })
    }
}

/// Transform the integrals over the correlated orbitals and sort them into
/// `(ia|jb)`, `(ia|jk)`, `(ia|bc)` and, on request, the ladder blocks.
fn integral_blocks(
    ctx: &Ctx,
    reference: &Reference<'_>,
    shape: &Shape,
    with_ladder: bool,
) -> Result<(Tensor, Tensor, Tensor, Option<Ladder>)> {
    let (o, v) = (shape.o, shape.v);
    let n = o + v;
    if o == 0 {
        // Every occupied orbital is frozen: nothing is correlated and no
        // integral over the correlated orbitals is needed.
        return Ok((
            Tensor::zeros(&[0, v, 0, v]),
            Tensor::zeros(&[0, v, 0, 0]),
            Tensor::zeros(&[0, v, v, v]),
            None,
        ));
    }
    let mut active = vec![0.0; shape.nbf * n];
    for (mu, row) in active.chunks_mut(n).enumerate() {
        for (p, slot) in row.iter_mut().enumerate() {
            *slot = reference.coefficients.get(mu, shape.frozen + p);
        }
    }
    let full = transform(ctx, reference.eri, shape.nbf, n, &active, &active)?;
    let g = |p: usize, q: usize, r: usize, s: usize| full[((p * n + q) * n + r) * n + s];

    let ovov = gather(ctx, [o, v, o, v], |i, a, j, b| g(i, o + a, j, o + b))?;
    let ovoo = gather(ctx, [o, v, o, o], |i, a, j, k| g(i, o + a, j, k))?;
    let ovvv = gather(ctx, [o, v, v, v], |i, a, b, c| g(i, o + a, o + b, o + c))?;
    let ladder = if with_ladder {
        Some(Ladder {
            oooo: gather(ctx, [o, o, o, o], g)?,
            oovv: gather(ctx, [o, o, v, v], |i, j, a, b| g(i, j, o + a, o + b))?,
            vvvv: gather(ctx, [v, v, v, v], |a, b, c, d| {
                g(o + a, o + c, o + b, o + d)
            })?,
        })
    } else {
        None
    };
    Ok((ovov, ovoo, ovvv, ladder))
}

/// `(pq|rs)` with `p, q` over the `n` columns of `bra` and `r, s` over those
/// of `ket`, each row-major `nbf × n`: layout `[p, q, r, s]`.
///
/// The shared transformation, [`crate::ao2mo::full_blocked`] — the one
/// [`crate::ao2mo::full`] runs, here with the two orbital sets the
/// unrestricted method needs: four quarter products of the tensor crate's
/// blocked kernel in its serial order, bit for bit the scalar loops they
/// replaced and independent of the thread count. Its intermediates are
/// admitted there one by one against the memory budget: `n·nbf³`, then
/// `n²·nbf²` beside it, then the result `n⁴` beside that.
///
/// # Errors
/// Returns [`QError::Numeric`] if `eri` is not `nbf⁴` or the orbitals are
/// not `nbf × n`, [`QError::MemoryExceeded`] if an intermediate exceeds the
/// budget, and [`QError::Cancelled`] on cancellation.
pub(super) fn transform(
    ctx: &Ctx,
    eri: &[f64],
    nbf: usize,
    n: usize,
    bra: &[f64],
    ket: &[f64],
) -> Result<Vec<f64>> {
    if nbf.checked_pow(4) != Some(eri.len()) || bra.len() != nbf * n || ket.len() != nbf * n {
        return Err(QError::Numeric {
            operation: "cc/transform".into(),
            message: format!(
                "{} integrals and {} + {} coefficients for {nbf} basis functions and {n} \
                 orbitals",
                eri.len(),
                bra.len(),
                ket.len()
            ),
        });
    }
    if nbf == 0 || n == 0 {
        // Nothing to sum: every one of the `n⁴` integrals is an empty sum.
        return Ok(vec![0.0; n * n * n * n]);
    }
    ao2mo::full_blocked(ctx, eri, nbf, n, bra, ket)
}

/// `8 · elements` rounded up to a whole mebibyte, or `None` on overflow.
///
/// Rounded so that every admitted problem crosses the budget's accounting
/// threshold: a two-electron job is then refused by a budget too small for
/// it, exactly as a large one is.
pub(super) fn mebibytes(elements: u128) -> Option<u64> {
    let bytes = elements.checked_mul(8)?.checked_add((1 << 20) - 1)?;
    u64::try_from((bytes >> 20) << 20).ok()
}

/// The CCSD energy functional of a set of amplitudes:
/// `2 Σ f_ia t_ia + Σ [2(ia|jb) − (ib|ja)] (t_ijab + t_ia t_jb)`.
///
/// Summed serially in index order. Shared by the two methods: CCSD evaluates
/// it every iteration, and the triples correction uses it to check that the
/// amplitudes it was handed belong to the reference it was handed.
pub(super) fn correlation_energy(sys: &System, t1: &[f64], t2: &[f64]) -> f64 {
    let (o, v) = (sys.shape.o, sys.shape.v);
    let mut singles = 0.0;
    for (f, t) in sys.f_ov.data().iter().zip(t1) {
        singles += f * t;
    }
    let mut doubles = 0.0;
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let tau = t2[((i * o + j) * v + a) * v + b] + t1[i * v + a] * t1[j * v + b];
                    doubles += (2.0 * sys.ovov.at4(i, a, j, b) - sys.ovov.at4(i, b, j, a)) * tau;
                }
            }
        }
    }
    2.0 * singles + doubles
}

#[cfg(test)]
mod tests {
    use qemicore_tensor::dense::Matrix;

    use super::*;
    use crate::cc::tensor::reference::{draw, noise};

    /// The transformation is `ao2mo::full`'s, to the bit, for one orbital
    /// set given row-major: the two entry points hand the shared kernel the
    /// same orbitals. That the kernel is the scalar loops to the bit, on
    /// any number of threads, is asserted beside it in `ao2mo`.
    #[test]
    fn the_transformation_is_the_shared_one_to_the_bit() {
        let ctx = Ctx::new();
        let mut next = noise(23);
        for (nbf, n) in [(1, 1), (5, 4), (7, 6), (6, 3), (9, 9)] {
            let eri = draw(&mut next, nbf * nbf * nbf * nbf);
            let coefficients =
                Matrix::from_col_major(nbf, n, draw(&mut next, nbf * n)).expect("coefficients");
            let mut orbitals = vec![0.0; nbf * n];
            for (mu, row) in orbitals.chunks_mut(n).enumerate() {
                for (p, slot) in row.iter_mut().enumerate() {
                    *slot = coefficients.get(mu, p);
                }
            }
            let shared = ao2mo::full(&ctx, &eri, &coefficients).expect("shared");
            let here = transform(&ctx, &eri, nbf, n, &orbitals, &orbitals).expect("here");
            assert_eq!(here.len(), shared.len());
            assert!(
                here.iter()
                    .zip(&shared)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "nbf={nbf} n={n}"
            );
        }
    }

    #[test]
    fn a_transformation_of_the_wrong_shape_is_refused() {
        let ctx = Ctx::new();
        let coefficients = vec![0.5; 6];
        assert_eq!(
            transform(&ctx, &[0.0; 80], 3, 2, &coefficients, &coefficients)
                .expect_err("80 integrals for three functions")
                .code(),
            "NUMERIC"
        );
        assert_eq!(
            transform(&ctx, &[0.0; 81], 3, 2, &coefficients, &coefficients[..4])
                .expect_err("short coefficients")
                .code(),
            "NUMERIC"
        );
        assert!(
            transform(&ctx, &[], 0, 0, &[], &[])
                .expect("nothing")
                .is_empty()
        );
    }
}
