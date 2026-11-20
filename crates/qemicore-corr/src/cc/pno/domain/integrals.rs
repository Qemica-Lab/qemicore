//! The one-electron quantities the domain-local calculation reads, on
//! projected atomic orbitals, and the global factors of the factorised path.
//!
//! A projected atomic orbital (PAO) is a basis function with the occupied
//! space projected out, `|μ̃⟩ = (1 − Σ_k |k⟩⟨k|) |μ⟩` over every occupied
//! orbital, frozen ones included (Pulay). It lies in the virtual space; its
//! coordinates there and its coefficients over the basis functions are
//!
//! ```text
//! X_aμ = ⟨a|μ̃⟩ = (C_vᵀ S)_aμ ,        P̃_σμ = (C_v X)_σμ .
//! ```
//!
//! The `nbf` PAOs span the `v`-dimensional virtual space redundantly; a set of
//! them on a few atoms spans a *domain*. A vector of a domain space with PAO
//! coefficients `z` is `X z` in the virtual space and `P̃ z` over the basis
//! functions, and two such vectors overlap as `z₁ᵀ S̄ z₂`. [`Integrals`]
//! holds what every path needs, all of it `O(nbf²)` and built in `O(nbf³)`:
//!
//! | quantity | layout |
//! |---|---|
//! | metric `S̄ = XᵀX`, virtual Fock `F̄ = Xᵀ f_vv X` | `[μ][ν]` |
//! | `P̃`, the PAOs over the basis functions | `[σ][μ]` |
//! | `f_kμ̃ = (f_ov X)_kμ`, `f_kl` | `[k][μ]`, `[k][l]` |
//! | localised correlated occupied orbitals `C_λk` | `[k][λ]` |
//!
//! [`GlobalFactors`] holds the factorised path's three-index factors on the
//! PAOs — `B^Q_kl`, `B^Q_kμ̃`, `B^Q_μ̃ν̃` and `B^Q_ka` — whose construction is
//! the transformation that grows with the whole basis: `O(N·nbf²·nmo)` for
//! the orbitals and `O(N·(v²·nbf + v·nbf²))` for the PAOs. The local-fit path
//! does not build it ([`super::fit`]).

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use super::super::super::factorized::{self as factorised, Reference};
use super::super::super::system::{FockBlocks, Shape};
use super::linear::{Flops, product, product_tn};

/// Projected atomic orbitals and the one-electron quantities over them.
pub(super) struct Integrals {
    /// Correlated occupied orbitals.
    pub(super) o: usize,
    /// Virtual orbitals.
    pub(super) v: usize,
    /// Projected atomic orbitals: one per basis function.
    pub(super) paos: usize,
    /// `X`, `v × nbf`.
    pub(super) x: Vec<f64>,
    /// `P̃ = C_v X`, `nbf × nbf`, `[σ][μ]`.
    pub(super) ptilde: Vec<f64>,
    /// The localised correlated occupied orbitals, `o × nbf`, `[k][λ]`.
    pub(super) occupied: Vec<f64>,
    /// `S̄ = XᵀX`, `nbf × nbf`.
    pub(super) metric: Vec<f64>,
    /// `F̄ = Xᵀ f_vv X`, `nbf × nbf`.
    pub(super) fock: Vec<f64>,
    /// `f_kl`, `o × o`.
    pub(super) f_oo: Vec<f64>,
    /// Diagonal of `f_oo`.
    pub(super) eo: Vec<f64>,
    /// `f_ov X`, `o × nbf`.
    pub(super) f_ov: Vec<f64>,
    /// Electronic energy of the reference determinant.
    pub(super) reference_energy: f64,
    /// Largest `|f_ia|`.
    pub(super) brillouin: f64,
    /// Largest off-diagonal virtual Fock element.
    pub(super) virtual_off_diagonal: f64,
}

/// The factorised path's three-index factors on the localised orbitals and
/// the PAOs.
pub(super) struct GlobalFactors {
    /// Factor vectors `N`.
    pub(super) naux: usize,
    /// `B^Q_kl`, `[k][l][Q]`.
    pub(super) oo: Vec<f64>,
    /// `B^Q_kμ̃`, `[k][μ][Q]`.
    pub(super) ov: Vec<f64>,
    /// `B^Q_μ̃ν̃`, `[Q][μ][ν]`.
    pub(super) vv: Vec<f64>,
    /// `B^Q_ka` over the canonical virtual orbitals, `[k][a][Q]`, read only
    /// by the expansion of the amplitudes for canonical triples.
    pub(super) mo_ov: Vec<f64>,
}

/// Doubles the factorised path's preparation holds at its peak, for
/// admission: the factors over every orbital (`N·nmo²`, transient), their
/// virtual block (`N·v²`, transient), the factors kept, and the one-electron
/// quantities.
pub(super) fn elements(shape: &Shape, naux: usize) -> Option<u128> {
    let n = naux as u128;
    let (nmo, o, v) = (shape.nmo as u128, shape.o as u128, shape.v as u128);
    let nbf = shape.nbf as u128;
    let transient = n
        .checked_mul(nmo.checked_mul(nmo)?)?
        .checked_add(n.checked_mul(v.checked_mul(v)?)?)?;
    let kept = n.checked_mul(
        o.checked_mul(o)?
            .checked_add(o.checked_mul(nbf)?)?
            .checked_add(nbf.checked_mul(nbf)?)?
            .checked_add(o.checked_mul(v)?)?,
    )?;
    transient
        .checked_add(kept)?
        .checked_add(one_electron_elements(shape)?)
}

/// Doubles [`Integrals`] holds: `X`, `P̃`, `S̄`, `F̄`, the occupied
/// coefficients and the occupied Fock blocks.
pub(super) fn one_electron_elements(shape: &Shape) -> Option<u128> {
    let (nbf, o, v) = (shape.nbf as u128, shape.o as u128, shape.v as u128);
    v.checked_mul(nbf)?
        .checked_add(nbf.checked_mul(nbf)?.checked_mul(3)?)?
        .checked_add(o.checked_mul(nbf)?.checked_mul(2)?)?
        .checked_add(o.checked_mul(o)?)
}

/// The PAO quantities from the orbitals, the overlap and the Fock blocks.
fn one_electron(
    coefficients: &Matrix<f64>,
    overlap: &Matrix<f64>,
    shape: &Shape,
    fock: FockBlocks,
    reference_energy: f64,
    flops: &mut Flops,
) -> Integrals {
    let (nbf, o, v) = (shape.nbf, shape.o, shape.v);
    let mut virtual_off_diagonal = 0.0_f64;
    for (ab, f) in fock.f_vv.data().iter().enumerate() {
        if ab / v.max(1) != ab % v.max(1) {
            virtual_off_diagonal = virtual_off_diagonal.max(f.abs());
        }
    }
    let brillouin = fock.f_ov.max_abs();
    // X = C_vᵀ S, and C_v as v × nbf.
    let mut x = vec![0.0; v * nbf];
    let mut cv = vec![0.0; v * nbf];
    for a in 0..v {
        let column = coefficients.column(shape.occupied + a);
        cv[a * nbf..(a + 1) * nbf].copy_from_slice(column);
        for mu in 0..nbf {
            let mut acc = 0.0;
            for (nu, c) in column.iter().enumerate() {
                acc += c * overlap.get(nu, mu);
            }
            x[a * nbf + mu] = acc;
        }
    }
    flops.add(v * nbf * nbf);
    let ptilde = product_tn(&cv, &x, (nbf, v, nbf), flops);
    let metric = product_tn(&x, &x, (nbf, v, nbf), flops);
    let fx = product(fock.f_vv.data(), &x, (v, v, nbf), flops);
    let pao_fock = product_tn(&x, &fx, (nbf, v, nbf), flops);
    let f_ov = product(fock.f_ov.data(), &x, (o, v, nbf), flops);
    let mut occupied = Vec::with_capacity(o * nbf);
    for k in 0..o {
        occupied.extend_from_slice(coefficients.column(shape.frozen + k));
    }
    Integrals {
        o,
        v,
        paos: nbf,
        x,
        ptilde,
        occupied,
        metric,
        fock: pao_fock,
        f_oo: fock.f_oo.data().to_vec(),
        eo: fock.eo,
        f_ov,
        reference_energy,
        brillouin,
        virtual_off_diagonal,
    }
}

/// Transform the global factors to the localised orbitals and to the PAOs,
/// and build the mean field as factorised CCSD does. `rotation` is the
/// localising rotation of the correlated occupied orbitals, read by an
/// asserted canonical mean field.
///
/// # Errors
/// Everything factorised CCSD refuses about the orbitals and the factors, a
/// non-finite factor, and cancellation.
pub(super) fn prepare_factored(
    ctx: &Ctx,
    reference: &Reference<'_>,
    shape: &Shape,
    rotation: &[f64],
    flops: &mut Flops,
) -> Result<(Integrals, GlobalFactors)> {
    let (nbf, nmo, o, v) = (shape.nbf, shape.nmo, shape.o, shape.v);
    let naux = reference.factors.vectors;
    let common = factorised::common(ctx, reference, shape, Some(rotation))?;
    // The orbital transformation factorised CCSD performs.
    flops.add(naux * (nbf * nbf * nmo + nmo * nbf * nmo));
    let ints = one_electron(
        reference.coefficients,
        reference.overlap,
        shape,
        common.fock,
        common.reference_energy,
        flops,
    );
    let x = &ints.x;

    ctx.check_cancelled()?;
    let three = &common.three;
    let stride = nmo * nmo;
    let (first, virtuals) = (shape.frozen, shape.occupied);
    let mut oo = vec![0.0; o * o * naux];
    let mut mo_ov = vec![0.0; o * v * naux];
    for (q, b) in three.chunks(stride).take(naux).enumerate() {
        for k in 0..o {
            for l in 0..o {
                oo[(k * o + l) * naux + q] = b[(first + k) * nmo + first + l];
            }
            for a in 0..v {
                mo_ov[(k * v + a) * naux + q] = b[(first + k) * nmo + virtuals + a];
            }
        }
    }
    // B^Q_kμ̃ = Σ_a B^Q_ka X_aμ, one task per occupied orbital.
    let mut ov = vec![0.0; o * nbf * naux];
    ov.par_chunks_mut(nbf * naux.max(1))
        .enumerate()
        .for_each(|(k, out)| {
            let mut local = Flops::default();
            let block = &mo_ov[k * v * naux..(k + 1) * v * naux];
            out.copy_from_slice(&product_tn(x, block, (nbf, v, naux), &mut local));
        });
    flops.add(o * nbf * v * naux);
    // B^Q_μ̃ν̃ = Xᵀ B^Q_vv X, one task per vector.
    let mut vv = vec![0.0; naux * nbf * nbf];
    vv.par_chunks_mut(nbf * nbf)
        .enumerate()
        .try_for_each(|(q, out)| -> Result<()> {
            ctx.check_cancelled()?;
            let b = &three[q * stride..(q + 1) * stride];
            let mut block = vec![0.0; v * v];
            for a in 0..v {
                block[a * v..(a + 1) * v].copy_from_slice(
                    &b[(virtuals + a) * nmo + virtuals..(virtuals + a) * nmo + nmo],
                );
            }
            let mut local = Flops::default();
            let half = product(&block, x, (v, v, nbf), &mut local);
            out.copy_from_slice(&product_tn(x, &half, (nbf, v, nbf), &mut local));
            Ok(())
        })?;
    flops.add(naux * (v * v * nbf + nbf * v * nbf));
    if !(vv.iter().all(|x| x.is_finite()) && ov.iter().all(|x| x.is_finite())) {
        return Err(QError::Numeric {
            operation: "pno/domain".into(),
            message: "a factor on the projected atomic orbitals is not finite".into(),
        });
    }
    Ok((
        ints,
        GlobalFactors {
            naux,
            oo,
            ov,
            vv,
            mo_ov,
        },
    ))
}

/// The PAO quantities for a reference whose mean field is asserted canonical
/// with `orbital_energies`: the occupied Fock block is `Uᵀ diag(ε) U` for the
/// localising rotation `U`, the occupied–virtual block is zero, the virtual
/// block diagonal, and `E_ref = Σ_k (h_kk + ε_k)` over every occupied orbital.
/// No two-electron quantity is formed.
///
/// # Errors
/// Returns [`QError::Numeric`] for a non-aufbau reference.
pub(super) fn prepare_asserted(
    coefficients: &Matrix<f64>,
    canonical: &Matrix<f64>,
    overlap: &Matrix<f64>,
    core: &Matrix<f64>,
    orbital_energies: &[f64],
    shape: &Shape,
    rotation: &[f64],
    flops: &mut Flops,
) -> Result<Integrals> {
    let (nbf, o, v) = (shape.nbf, shape.o, shape.v);
    let n = o + v;
    let mut fock = vec![0.0; n * n];
    let eps = |p: usize| orbital_energies[shape.frozen + p];
    for i in 0..o {
        for j in 0..o {
            let mut acc = 0.0;
            for k in 0..o {
                acc += rotation[k * o + i] * eps(k) * rotation[k * o + j];
            }
            fock[i * n + j] = acc;
        }
    }
    for a in 0..v {
        fock[(o + a) * n + o + a] = eps(o + a);
    }
    flops.add(o * o * o);
    let mut energy = 0.0;
    for (k, eps_k) in orbital_energies.iter().enumerate().take(shape.occupied) {
        let column = canonical.column(k);
        let mut hk = 0.0;
        for mu in 0..nbf {
            let mut acc = 0.0;
            for (nu, c) in column.iter().enumerate() {
                acc += core.get(mu, nu) * c;
            }
            hk += column[mu] * acc;
        }
        energy += hk + eps_k;
    }
    flops.add(shape.occupied * nbf * nbf);
    let blocks = FockBlocks::split(&fock, shape)?;
    Ok(one_electron(
        coefficients,
        overlap,
        shape,
        blocks,
        energy,
        flops,
    ))
}
