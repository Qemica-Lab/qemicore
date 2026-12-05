//! The electron-repulsion integrals in whichever form a calculation holds them.
//!
//! An SCF needs six contractions of the two-electron integrals with a density
//! — `J`, `K`, both at once, both for two densities, and two exchange-like
//! products for the stability Hessians — and nothing else. It does not need
//! the integrals themselves. So the drivers hold a [`Repulsion`] and call its
//! builders, and *which* representation answers is decided once, when the
//! integrals are prepared:
//!
//! * [`Repulsion::Dense`] — the exact `n⁴` array, contracted by
//!   [`crate::two_electron`]. The reference every golden value was recorded
//!   through, and what an engine without packed storage returns.
//! * [`Repulsion::Packed`] — the same exact integrals stored once per
//!   8-fold symmetry class ([`crate::packed`]), contracted by
//!   [`crate::packed::contract`]. What the native engine's dense Fock build
//!   holds since 2026-10-31: an eighth of the memory and of the traffic per
//!   build, and still readable as the full array ([`Repulsion::as_dense`])
//!   by a consumer that needs one — bitwise the array `Dense` would hold.
//! * [`Repulsion::Fitted`] — the three-index tensor of [`crate::df`],
//!   contracted by [`crate::rij`]. `O(naux · n²)` storage and per-build cost
//!   instead of `n⁴`, at the price of the fitting error the auxiliary basis
//!   was designed to keep small.
//! * [`Repulsion::FittedPacked`] — the same fitted tensor with each slab's
//!   `μ ≥ ν` half stored once ([`crate::df::PackedFitted`]), contracted by
//!   the `*_packed` builders of [`crate::rij`]. Half the memory, and every
//!   builder returns the matrix `Fitted` returns for the same fit, bit for
//!   bit — storage, not a different calculation. What the native SCF's
//!   density-fitted Fock build holds since 2026-11-15.
//! * [`Repulsion::Direct`] — nothing stored; every build re-evaluates the
//!   screened shell quartets and digests them on the spot ([`crate::direct`]).
//!   The exact Hamiltonian at `O(n²)` memory, paying the kernel once per
//!   build instead of once per calculation. The path past the dense array's
//!   ceiling.
//!
//! Fitted is a different Hamiltonian from the other two, not a different
//! precision of one: a run with fitted integrals is a different calculation.
//! Dense, packed and direct evaluate the same integrals and differ only in
//! summation order and screening, at the 1e-10 level. The workflow hashes the choice
//! into the job's identity in every case, because a representation is part of
//! what ran.
//!
//! The builders here are thin. Each checks what the dense builder checks
//! (a symmetric density where the answer depends on it) and dispatches; the
//! arithmetic lives in the two modules named above, where it is tested against
//! its own oracle.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::dense::Matrix;

use crate::df::{Fitted, PackedFitted};
use crate::direct::Direct;
use crate::packed::{EriArray, PackedEri, contract};
use crate::{rij, two_electron};

// Preserve the public integral-layer spelling while sharing the contract below
// every representation. Existing real-valued callers retain the default scalar.
pub use qemicore_tensor::mean_field::Orbitals;

mod linearized;
mod mean_field;
mod response;
mod response_fitted;

pub use linearized::Linearized;

/// Two-electron integrals: exact (dense, packed or direct) or density-fitted.
#[derive(Debug, Clone)]
pub enum Repulsion {
    /// The exact array, `(μν|λσ)` at [`crate::eri_index`].
    Dense(Vec<f64>),
    /// The exact integrals, one value per 8-fold symmetry class.
    Packed(PackedEri),
    /// The fitted three-index tensor.
    Fitted(Fitted),
    /// The fitted three-index tensor in triangular pair storage.
    FittedPacked(PackedFitted),
    /// Integral-direct: no integrals stored.
    Direct(Direct),
}

/// The fitted tensor in the storage it is held in, for the builders both
/// storages answer with the same bits.
#[derive(Clone, Copy)]
enum Factors<'a> {
    Square(&'a Fitted),
    Packed(&'a PackedFitted),
}

impl Factors<'_> {
    fn coulomb(self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        match self {
            Self::Square(fitted) => rij::coulomb(ctx, density, fitted),
            Self::Packed(fitted) => rij::coulomb_packed(ctx, density, fitted),
        }
    }

    fn exchange_symmetric(self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        match self {
            Self::Square(fitted) => rij::exchange_symmetric(ctx, density, fitted),
            Self::Packed(fitted) => rij::exchange_symmetric_packed(ctx, density, fitted),
        }
    }

    fn exchange_from_orbitals(self, ctx: &Ctx, orbitals: Orbitals<'_>) -> Result<Matrix<f64>> {
        let Orbitals {
            coefficients,
            occupied,
            scale,
        } = orbitals;
        match self {
            Self::Square(fitted) => {
                rij::exchange_from_orbitals(ctx, coefficients, occupied, scale, fitted)
            }
            Self::Packed(fitted) => {
                rij::exchange_from_orbitals_packed(ctx, coefficients, occupied, scale, fitted)
            }
        }
    }

    fn exchange_general(self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        match self {
            Self::Square(fitted) => rij::exchange_general(ctx, density, fitted),
            Self::Packed(fitted) => rij::exchange_general_packed(ctx, density, fitted),
        }
    }
}

impl Repulsion {
    /// Whether the integrals are density-fitted, in either storage.
    #[must_use]
    pub fn is_fitted(&self) -> bool {
        matches!(self, Self::Fitted(_) | Self::FittedPacked(_))
    }

    /// The fitted tensor in whichever storage holds it.
    fn factors(&self) -> Option<Factors<'_>> {
        match self {
            Self::Fitted(fitted) => Some(Factors::Square(fitted)),
            Self::FittedPacked(fitted) => Some(Factors::Packed(fitted)),
            Self::Dense(_) | Self::Packed(_) | Self::Direct(_) => None,
        }
    }

    /// Bytes of stored integrals this handle holds: the array, the packed
    /// values, the fitted tensor in its storage, or nothing for direct
    /// integrals. A packed handle that has been read as the full array
    /// ([`Self::as_dense`]) holds that copy beside these.
    #[must_use]
    pub fn stored_bytes(&self) -> u64 {
        let values = match self {
            Self::Dense(eri) => eri.len(),
            Self::Packed(packed) => packed.values().len(),
            Self::Fitted(fitted) => fitted.b.len(),
            Self::FittedPacked(fitted) => fitted.b.len(),
            Self::Direct(_) => 0,
        };
        (values as u64).saturating_mul(size_of::<f64>() as u64)
    }

    /// Whether the integrals are evaluated on the fly.
    #[must_use]
    pub fn is_direct(&self) -> bool {
        matches!(self, Self::Direct(_))
    }

    /// The dense array, if the exact integrals are stored.
    ///
    /// For packed storage this is the full array unpacked on first use and
    /// kept beside the packed values — bitwise what [`Self::Dense`] would
    /// hold, at `8n⁴` bytes the packed form exists to avoid. A consumer that
    /// can contract the packed form ([`Self::as_packed`]) should.
    #[must_use]
    pub fn as_dense(&self) -> Option<&[f64]> {
        match self {
            Self::Dense(eri) => Some(eri),
            Self::Packed(packed) => Some(packed.full()),
            Self::Fitted(_) | Self::FittedPacked(_) | Self::Direct(_) => None,
        }
    }

    /// The packed integrals, if that is what is held.
    #[must_use]
    pub fn as_packed(&self) -> Option<&PackedEri> {
        match self {
            Self::Packed(packed) => Some(packed),
            Self::Dense(_) | Self::Fitted(_) | Self::FittedPacked(_) | Self::Direct(_) => None,
        }
    }

    /// The square fitted tensor, if that is what is held. `None` for the
    /// triangular storage ([`Self::as_fitted_packed`]), which a consumer
    /// that indexes the square tensor unpacks
    /// ([`PackedFitted::unpack`]) for as long as it needs it.
    #[must_use]
    pub fn as_fitted(&self) -> Option<&Fitted> {
        match self {
            Self::Dense(_) | Self::Packed(_) | Self::FittedPacked(_) | Self::Direct(_) => None,
            Self::Fitted(fitted) => Some(fitted),
        }
    }

    /// The fitted tensor in triangular pair storage, if that is what is held.
    #[must_use]
    pub fn as_fitted_packed(&self) -> Option<&PackedFitted> {
        match self {
            Self::Dense(_) | Self::Packed(_) | Self::Fitted(_) | Self::Direct(_) => None,
            Self::FittedPacked(fitted) => Some(fitted),
        }
    }

    /// Take the dense array out, if that is what is held.
    ///
    /// A fitted tensor yields `None`: a consumer that needs the exact array
    /// after a fitted SCF builds it itself rather than reconstructing `n⁴`
    /// approximate integrals and calling them exact.
    ///
    /// Packed storage is unpacked (see [`Self::as_dense`]).
    #[must_use]
    pub fn into_dense(self) -> Option<Vec<f64>> {
        match self {
            Self::Dense(eri) => Some(eri),
            Self::Packed(packed) => Some(packed.into_full()),
            Self::Fitted(_) | Self::FittedPacked(_) | Self::Direct(_) => None,
        }
    }

    /// A copy of the exact stored integrals in the storage they are held in,
    /// for a consumer that needs its own while this handle stays in use.
    /// Packed storage copies only the packed values. `None` for fitted and
    /// direct integrals, which copies nothing.
    #[must_use]
    pub fn to_exact(&self) -> Option<EriArray> {
        match self {
            Self::Dense(eri) => Some(EriArray::Full(eri.clone())),
            Self::Packed(packed) => Some(EriArray::Packed(packed.clone())),
            Self::Fitted(_) | Self::FittedPacked(_) | Self::Direct(_) => None,
        }
    }

    /// Take the exact stored integrals out in the storage they are held in,
    /// for a consumer that runs after the SCF: packed storage stays packed,
    /// so the consumers that read it (MP2) never allocate `n⁴`.
    ///
    /// `None` for fitted and direct integrals, as [`Self::into_dense`].
    #[must_use]
    pub fn into_exact(self) -> Option<EriArray> {
        match self {
            Self::Dense(eri) => Some(EriArray::Full(eri)),
            Self::Packed(packed) => Some(EriArray::Packed(packed)),
            Self::Fitted(_) | Self::FittedPacked(_) | Self::Direct(_) => None,
        }
    }

    /// `G = J − ½K` of a symmetric density.
    ///
    /// # Errors
    /// Returns [`qemicore_common::QError::Numeric`] for a non-symmetric density,
    /// and propagates cancellation.
    pub fn build_g(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        match self {
            Self::Dense(eri) => two_electron::build_g(ctx, density, eri),
            Self::Packed(packed) => contract::build_g(ctx, density, packed),
            Self::Fitted(fitted) => fitted_g(ctx, density, Factors::Square(fitted)),
            Self::FittedPacked(fitted) => fitted_g(ctx, density, Factors::Packed(fitted)),
            Self::Direct(direct) => {
                two_electron::require_symmetric(density, "build_g")?;
                let (j, k) = direct.coulomb_exchange(ctx, density)?;
                j.axpy(-0.5, &k)
            }
        }
    }

    /// `J` alone, of a symmetric density.
    ///
    /// # Errors
    /// As [`Self::build_g`].
    pub fn build_j(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        match self {
            Self::Dense(eri) => two_electron::build_j(ctx, density, eri),
            Self::Packed(packed) => contract::build_j(ctx, density, packed),
            Self::Fitted(fitted) => fitted_j(ctx, density, Factors::Square(fitted)),
            Self::FittedPacked(fitted) => fitted_j(ctx, density, Factors::Packed(fitted)),
            Self::Direct(direct) => {
                two_electron::require_symmetric(density, "build_j")?;
                direct.coulomb(ctx, density)
            }
        }
    }

    /// `J` and `K` of a symmetric density.
    ///
    /// # Errors
    /// As [`Self::build_g`].
    pub fn build_jk(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        match self {
            Self::Dense(eri) => two_electron::build_jk(ctx, density, eri),
            Self::Packed(packed) => contract::build_jk(ctx, density, packed),
            Self::Fitted(fitted) => fitted_jk(ctx, density, Factors::Square(fitted)),
            Self::FittedPacked(fitted) => fitted_jk(ctx, density, Factors::Packed(fitted)),
            Self::Direct(direct) => {
                two_electron::require_symmetric(density, "build_jk")?;
                direct.coulomb_exchange(ctx, density)
            }
        }
    }

    /// `J` and `K` of two symmetric densities, as `(J_a, K_a, J_b, K_b)`.
    ///
    /// # Errors
    /// As [`Self::build_g`].
    #[allow(clippy::type_complexity)]
    pub fn build_jk_pair(
        &self,
        ctx: &Ctx,
        density_a: &Matrix<f64>,
        density_b: &Matrix<f64>,
    ) -> Result<(Matrix<f64>, Matrix<f64>, Matrix<f64>, Matrix<f64>)> {
        match self {
            Self::Dense(eri) => two_electron::build_jk_pair(ctx, density_a, density_b, eri),
            Self::Packed(packed) => contract::build_jk_pair(ctx, density_a, density_b, packed),
            Self::Fitted(fitted) => {
                fitted_jk_pair(ctx, density_a, density_b, Factors::Square(fitted))
            }
            Self::FittedPacked(fitted) => {
                fitted_jk_pair(ctx, density_a, density_b, Factors::Packed(fitted))
            }
            Self::Direct(direct) => {
                two_electron::require_symmetric(density_a, "build_jk_pair")?;
                two_electron::require_symmetric(density_b, "build_jk_pair")?;
                direct.coulomb_exchange_pair(ctx, density_a, density_b)
            }
        }
    }

    /// `G = J − ½K` of a symmetric density, with the exchange from the
    /// orbitals it was built from when the integrals are fitted.
    ///
    /// # Errors
    /// As [`Self::build_g`].
    pub fn build_g_from_orbitals(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
        orbitals: Orbitals<'_>,
    ) -> Result<Matrix<f64>> {
        match self {
            Self::Dense(eri) => two_electron::build_g(ctx, density, eri),
            Self::Packed(packed) => contract::build_g(ctx, density, packed),
            Self::Fitted(fitted) => {
                let (j, k) =
                    fitted_jk_orbitals(ctx, density, orbitals, Factors::Square(fitted), "build_g")?;
                j.axpy(-0.5, &k)
            }
            Self::FittedPacked(fitted) => {
                let (j, k) =
                    fitted_jk_orbitals(ctx, density, orbitals, Factors::Packed(fitted), "build_g")?;
                j.axpy(-0.5, &k)
            }
            Self::Direct(_) => self.build_g(ctx, density),
        }
    }

    /// `J` and `K` of a symmetric density, with the exchange from the orbitals
    /// it was built from when the integrals are fitted.
    ///
    /// # Errors
    /// As [`Self::build_g`].
    pub fn build_jk_from_orbitals(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
        orbitals: Orbitals<'_>,
    ) -> Result<(Matrix<f64>, Matrix<f64>)> {
        match self {
            Self::Dense(eri) => two_electron::build_jk(ctx, density, eri),
            Self::Packed(packed) => contract::build_jk(ctx, density, packed),
            Self::Fitted(fitted) => {
                fitted_jk_orbitals(ctx, density, orbitals, Factors::Square(fitted), "build_jk")
            }
            Self::FittedPacked(fitted) => {
                fitted_jk_orbitals(ctx, density, orbitals, Factors::Packed(fitted), "build_jk")
            }
            Self::Direct(_) => self.build_jk(ctx, density),
        }
    }

    /// `J` and `K` of two symmetric densities with their orbitals, as
    /// `(J_a, K_a, J_b, K_b)`.
    ///
    /// # Errors
    /// As [`Self::build_g`].
    #[allow(clippy::type_complexity)]
    pub fn build_jk_pair_from_orbitals(
        &self,
        ctx: &Ctx,
        density_a: &Matrix<f64>,
        density_b: &Matrix<f64>,
        orbitals_a: Orbitals<'_>,
        orbitals_b: Orbitals<'_>,
    ) -> Result<(Matrix<f64>, Matrix<f64>, Matrix<f64>, Matrix<f64>)> {
        match self {
            Self::Dense(eri) => two_electron::build_jk_pair(ctx, density_a, density_b, eri),
            Self::Packed(packed) => contract::build_jk_pair(ctx, density_a, density_b, packed),
            Self::Fitted(_) | Self::FittedPacked(_) => {
                let (ja, ka) = self.build_jk_from_orbitals(ctx, density_a, orbitals_a)?;
                let (jb, kb) = self.build_jk_from_orbitals(ctx, density_b, orbitals_b)?;
                Ok((ja, ka, jb, kb))
            }
            Self::Direct(_) => self.build_jk_pair(ctx, density_a, density_b),
        }
    }

    /// The exchange-like product of an antisymmetric density.
    ///
    /// # Errors
    /// Returns [`qemicore_common::QError::Numeric`] for a density that is not
    /// antisymmetric, and propagates cancellation.
    pub fn build_exchange_antisymmetric(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
    ) -> Result<Matrix<f64>> {
        match self {
            Self::Dense(eri) => two_electron::build_exchange_antisymmetric(ctx, density, eri),
            Self::Packed(packed) => contract::build_exchange_antisymmetric(ctx, density, packed),
            Self::Fitted(fitted) => {
                two_electron::require_antisymmetric(density, "build_exchange_antisymmetric")?;
                rij::exchange_general(ctx, density, fitted)
            }
            Self::FittedPacked(fitted) => {
                two_electron::require_antisymmetric(density, "build_exchange_antisymmetric")?;
                rij::exchange_general_packed(ctx, density, fitted)
            }
            Self::Direct(direct) => {
                two_electron::require_antisymmetric(density, "build_exchange_antisymmetric")?;
                direct.exchange(ctx, density)
            }
        }
    }

    /// The exchange-like product of an arbitrary density.
    ///
    /// # Errors
    /// Propagates cancellation.
    pub fn build_exchange_general(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        match self {
            Self::Dense(eri) => two_electron::build_exchange_general(ctx, density, eri),
            Self::Packed(packed) => contract::build_exchange_general(ctx, density, packed),
            Self::Fitted(fitted) => rij::exchange_general(ctx, density, fitted),
            Self::FittedPacked(fitted) => rij::exchange_general_packed(ctx, density, fitted),
            Self::Direct(direct) => direct.exchange(ctx, density),
        }
    }
}

fn fitted_g(ctx: &Ctx, density: &Matrix<f64>, factors: Factors<'_>) -> Result<Matrix<f64>> {
    two_electron::require_symmetric(density, "build_g")?;
    let j = factors.coulomb(ctx, density)?;
    let k = factors.exchange_symmetric(ctx, density)?;
    j.axpy(-0.5, &k)
}

fn fitted_j(ctx: &Ctx, density: &Matrix<f64>, factors: Factors<'_>) -> Result<Matrix<f64>> {
    two_electron::require_symmetric(density, "build_j")?;
    factors.coulomb(ctx, density)
}

fn fitted_jk(
    ctx: &Ctx,
    density: &Matrix<f64>,
    factors: Factors<'_>,
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    two_electron::require_symmetric(density, "build_jk")?;
    let j = factors.coulomb(ctx, density)?;
    let k = factors.exchange_symmetric(ctx, density)?;
    Ok((j, k))
}

#[allow(clippy::type_complexity)]
fn fitted_jk_pair(
    ctx: &Ctx,
    density_a: &Matrix<f64>,
    density_b: &Matrix<f64>,
    factors: Factors<'_>,
) -> Result<(Matrix<f64>, Matrix<f64>, Matrix<f64>, Matrix<f64>)> {
    two_electron::require_symmetric(density_a, "build_jk_pair")?;
    two_electron::require_symmetric(density_b, "build_jk_pair")?;
    let ja = factors.coulomb(ctx, density_a)?;
    let ka = factors.exchange_symmetric(ctx, density_a)?;
    let jb = factors.coulomb(ctx, density_b)?;
    let kb = factors.exchange_symmetric(ctx, density_b)?;
    Ok((ja, ka, jb, kb))
}

/// `J` and the exchange from the orbitals; `operation` names the builder in
/// the symmetry refusal.
fn fitted_jk_orbitals(
    ctx: &Ctx,
    density: &Matrix<f64>,
    orbitals: Orbitals<'_>,
    factors: Factors<'_>,
    operation: &str,
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    two_electron::require_symmetric(density, operation)?;
    let j = factors.coulomb(ctx, density)?;
    let k = factors.exchange_from_orbitals(ctx, orbitals)?;
    Ok((j, k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Derivative, IntegralEngine, MdEngine, Screening};
    use qemicore_basis::BasisSet;
    use qemicore_mol::{Atom, Molecule, Point};

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water")
    }

    fn symmetric(n: usize) -> Matrix<f64> {
        let mut m = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                let v = 0.1 * (1.0 + (i * 7 + j * 3) as f64 * 0.01);
                m.set(i, j, v);
                m.set(j, i, v);
            }
        }
        m
    }

    /// The dense variant is the reference builders, bit for bit: wrapping the
    /// array changed nothing about what the SCF computes.
    #[test]
    fn the_dense_variant_is_the_reference_builder() {
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let eri = MdEngine::new()
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("eri");
        let n = basis.n_functions();
        let density = symmetric(n);
        let held = Repulsion::Dense(eri.clone());

        let direct = two_electron::build_g(&ctx, &density, &eri).expect("g");
        let via = held.build_g(&ctx, &density).expect("g");
        assert_eq!(direct.as_slice(), via.as_slice());
        assert!(!held.is_fitted());
        assert!(held.as_fitted().is_none());
        assert_eq!(held.as_dense().map(<[f64]>::len), Some(eri.len()));
        assert_eq!(held.into_dense().map(|v| v.len()), Some(eri.len()));
    }

    /// With the orbitals supplied, the dense variant is still the reference
    /// builder to the bit, and the fitted variant agrees with its own
    /// density-only path to rounding.
    #[test]
    fn the_orbital_builders_agree_with_the_density_builders() {
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let n = basis.n_functions();
        let mut c = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                c.set(i, j, 0.05 * (1.0 + ((i * 5 + j * 3) % 7) as f64));
            }
        }
        let occupied = 3;
        let mut density = Matrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                let mut acc = 0.0;
                for k in 0..occupied {
                    acc += c.get(mu, k) * c.get(nu, k);
                }
                density.set(mu, nu, 2.0 * acc);
            }
        }
        let orbitals = Orbitals {
            coefficients: &c,
            occupied,
            scale: 2.0,
        };

        let eri = MdEngine::new()
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("eri");
        let dense = Repulsion::Dense(eri);
        let plain = dense.build_g(&ctx, &density).expect("g");
        let with = dense
            .build_g_from_orbitals(&ctx, &density, orbitals)
            .expect("g");
        assert_eq!(plain.as_slice(), with.as_slice());

        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let fitted = Repulsion::Fitted(crate::df::fit(&ctx, &basis, &auxiliary).expect("fit"));
        let (j1, k1) = fitted.build_jk(&ctx, &density).expect("jk");
        let (j2, k2) = fitted
            .build_jk_from_orbitals(&ctx, &density, orbitals)
            .expect("jk");
        assert_eq!(
            j1.as_slice(),
            j2.as_slice(),
            "J does not depend on the route"
        );
        let d = k1.axpy(-1.0, &k2).expect("axpy").max_abs();
        assert!(d < 1e-11 && k1.max_abs() > 0.1, "K differs by {d:.3e}");
        let (ja, ka, jb, kb) = fitted
            .build_jk_pair_from_orbitals(&ctx, &density, &density, orbitals, orbitals)
            .expect("pair");
        assert_eq!(ja.as_slice(), jb.as_slice());
        assert_eq!(ka.as_slice(), kb.as_slice());
        assert_eq!(ka.as_slice(), k2.as_slice());
    }

    /// The direct variant agrees with the dense one to the screening
    /// threshold, ignores the orbitals it is offered, and holds no array.
    #[test]
    fn the_direct_variant_agrees_with_the_dense_one() {
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let n = basis.n_functions();
        let density = symmetric(n);
        let eri = MdEngine::new()
            .eri_dense(&ctx, &basis, Screening::default(), Derivative::Value)
            .expect("eri");
        let dense = Repulsion::Dense(eri);
        let direct = Repulsion::Direct(
            crate::direct::Direct::new(&ctx, &basis, Screening::default()).expect("direct"),
        );
        assert!(direct.is_direct() && direct.as_dense().is_none() && direct.as_fitted().is_none());
        let g_dense = dense.build_g(&ctx, &density).expect("g");
        let g_direct = direct.build_g(&ctx, &density).expect("g");
        let d = g_dense.axpy(-1.0, &g_direct).expect("axpy").max_abs();
        assert!(d < 1e-10 && g_dense.max_abs() > 0.1, "G differs by {d:.3e}");
        let orbitals = Orbitals {
            coefficients: &density,
            occupied: 2,
            scale: 2.0,
        };
        let with = direct
            .build_g_from_orbitals(&ctx, &density, orbitals)
            .expect("g");
        assert_eq!(with.as_slice(), g_direct.as_slice(), "orbitals are ignored");
        assert!(direct.into_dense().is_none());
    }

    /// The fitted variant refuses the densities the dense one refuses, so a
    /// caller cannot get a wrong matrix from one representation and an error
    /// from the other.
    #[test]
    fn the_fitted_variant_keeps_the_symmetry_preconditions() {
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let fitted = crate::df::fit(&ctx, &basis, &auxiliary).expect("fit");
        let n = basis.n_functions();
        let held = Repulsion::Fitted(fitted);
        assert!(held.is_fitted());
        assert!(held.as_dense().is_none());

        let mut lopsided = symmetric(n);
        lopsided.set(0, 1, lopsided.get(0, 1) + 1.0);
        assert!(held.build_g(&ctx, &lopsided).is_err());
        assert!(held.build_jk(&ctx, &lopsided).is_err());
        assert!(
            held.build_exchange_antisymmetric(&ctx, &symmetric(n))
                .is_err()
        );
        assert!(held.build_exchange_general(&ctx, &lopsided).is_ok());
        assert!(held.into_dense().is_none());
    }

    /// **Triangular storage is the square fitted variant, bit for bit, on
    /// every builder and through the linearized map**, at half the stored
    /// bytes, with the same refusals. Water in 6-31G (13 functions) over
    /// cc-pVDZ-RIFIT (84 auxiliary functions, more than one exchange slab).
    #[test]
    #[allow(clippy::too_many_lines)]
    fn the_packed_fitted_variant_is_the_square_one_bit_for_bit() {
        use qemicore_tensor::mean_field::TwoElectron;
        let ctx = Ctx::new();
        let mol = water();
        let basis = BasisSet::build("6-31G", &mol).expect("basis");
        let auxiliary = BasisSet::build("cc-pVDZ-RIFIT", &mol).expect("auxiliary");
        let n = basis.n_functions();
        let fitted = crate::df::fit(&ctx, &basis, &auxiliary).expect("fit");
        let packed = crate::df::fit_packed(&ctx, &basis, &auxiliary).expect("fit");
        assert_eq!(
            packed.compression().to_bits(),
            fitted.compression().to_bits()
        );
        assert!(packed.naux > rij::exchange_slab(n));
        let square = Repulsion::Fitted(fitted);
        let held = Repulsion::FittedPacked(packed);
        assert!(held.is_fitted() && !held.is_direct());
        assert!(held.as_fitted().is_none() && held.as_fitted_packed().is_some());
        assert!(held.as_dense().is_none() && held.to_exact().is_none());
        assert_eq!(
            held.stored_bytes() * 2 * n as u64,
            square.stored_bytes() * (n as u64 + 1)
        );

        let density = symmetric(n);
        let mut c = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                c.set(i, j, 0.05 * (1.0 + ((i * 5 + j * 3) % 7) as f64));
            }
        }
        let orbitals = Orbitals {
            coefficients: &c,
            occupied: 4,
            scale: 2.0,
        };
        let mut anti = Matrix::zeros(n, n);
        let mut general = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                general.set(i, j, 0.03 * ((i * 11 + j * 5) % 13) as f64 - 0.1);
                if i < j {
                    let v = 0.02 * (1.0 + ((i * 3 + j * 7) % 5) as f64);
                    anti.set(i, j, v);
                    anti.set(j, i, -v);
                }
            }
        }
        let same = |a: &Matrix<f64>, b: &Matrix<f64>, what: &str| {
            assert!(a.max_abs() > 1e-3, "{what}: trivial fixture");
            assert!(
                a.as_slice()
                    .iter()
                    .zip(b.as_slice())
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "{what}: the packed build is not the square build"
            );
        };

        same(
            &held.build_g(&ctx, &density).expect("g"),
            &square.build_g(&ctx, &density).expect("g"),
            "G",
        );
        same(
            &held.build_j(&ctx, &density).expect("j"),
            &square.build_j(&ctx, &density).expect("j"),
            "J",
        );
        let (j, k) = held.build_jk(&ctx, &density).expect("jk");
        let (j_ref, k_ref) = square.build_jk(&ctx, &density).expect("jk");
        same(&j, &j_ref, "J of J/K");
        same(&k, &k_ref, "K of J/K");
        let pair = held.build_jk_pair(&ctx, &density, &density).expect("pair");
        same(&pair.2, &j_ref, "J of the pair");
        same(&pair.3, &k_ref, "K of the pair");
        same(
            &held
                .build_g_from_orbitals(&ctx, &density, orbitals)
                .expect("g"),
            &square
                .build_g_from_orbitals(&ctx, &density, orbitals)
                .expect("g"),
            "G from orbitals",
        );
        let (_, k) = held
            .build_jk_from_orbitals(&ctx, &density, orbitals)
            .expect("jk");
        let (_, k_ref) = square
            .build_jk_from_orbitals(&ctx, &density, orbitals)
            .expect("jk");
        same(&k, &k_ref, "K from orbitals");
        let pair = held
            .build_jk_pair_from_orbitals(&ctx, &density, &density, orbitals, orbitals)
            .expect("pair");
        same(&pair.1, &k_ref, "K of the orbital pair");
        same(
            &held
                .build_exchange_antisymmetric(&ctx, &anti)
                .expect("anti"),
            &square
                .build_exchange_antisymmetric(&ctx, &anti)
                .expect("anti"),
            "antisymmetric exchange",
        );
        same(
            &held
                .build_exchange_general(&ctx, &general)
                .expect("general"),
            &square
                .build_exchange_general(&ctx, &general)
                .expect("general"),
            "general exchange",
        );

        // The linearized map: Coulomb and the full-factor exchange.
        let map = held.linearized(&ctx, &[&density]).expect("map");
        let map_ref = square.linearized(&ctx, &[&density]).expect("map");
        let (j, k) = map.build_jk(&ctx, &density).expect("jk");
        let (j_ref, k_ref) = map_ref.build_jk(&ctx, &density).expect("jk");
        same(&j, &j_ref, "linearized J");
        same(&k, &k_ref, "linearized K");
        let pair = map.build_jk_pair(&ctx, &density, &density).expect("pair");
        same(&pair.3, &k_ref, "linearized pair K");
        same(
            &map.build_exchange_general(&ctx, &general).expect("general"),
            &map_ref
                .build_exchange_general(&ctx, &general)
                .expect("general"),
            "linearized general exchange",
        );
        // The response blocks of the fitted interaction, the same bits from
        // either storage.
        let blocks = TwoElectron::response_blocks(&held, &ctx, &c, &c)
            .expect("blocks")
            .expect("admitted");
        let blocks_ref = TwoElectron::response_blocks(&square, &ctx, &c, &c)
            .expect("blocks")
            .expect("admitted");
        assert_eq!(blocks.coulomb, blocks_ref.coulomb);
        assert_eq!(blocks.exchange, blocks_ref.exchange);

        // The refusals of the square variant.
        let mut lopsided = symmetric(n);
        lopsided.set(0, 1, lopsided.get(0, 1) + 1.0);
        assert!(held.build_g(&ctx, &lopsided).is_err());
        assert!(held.build_jk(&ctx, &lopsided).is_err());
        assert!(held.build_exchange_antisymmetric(&ctx, &density).is_err());
        let Repulsion::FittedPacked(mut short) = held.clone() else {
            unreachable!()
        };
        short.b.pop();
        let short = Repulsion::FittedPacked(short);
        assert_eq!(
            TwoElectron::build_j(&short, &ctx, &density)
                .expect_err("short")
                .code(),
            "INVALID_INPUT"
        );
        assert!(held.into_dense().is_none());
    }
}
