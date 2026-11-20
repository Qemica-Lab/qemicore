//! Two-electron spin–orbit integrals and the spin–orbit mean-field (SOMF)
//! effective one-electron operator.
//!
//! # The integral
//!
//! ```text
//! (μν|λσ)_k = ∫∫ μ(1) λ(2) [(r₁₂ × ∇₁)_k / r₁₂³] ν(1) σ(2)
//! ```
//!
//! real, antisymmetric under `μ ↔ ν`, symmetric under `λ ↔ σ`, with no
//! bra–ket symmetry. It is PySCF's (libcint) `int2e_p1vxp1` element for
//! element (the fixture test holds the two to each other). The spin–same-orbit
//! and spin–other-orbit terms of the Breit–Pauli Hamiltonian are both this
//! integral with different spin couplings. The shell-quartet kernel is in the
//! native McMurchie–Davidson engine (`mcmurchie_davidson/spin_orbit.rs`).
//!
//! # The mean field
//!
//! For a closed shell, or a spin-averaged density `D` (total, `D = Dα + Dβ`),
//! the two-electron terms averaged over the other electrons leave the
//! effective one-electron operator `h_SO = −i (α²/2) Σ_k Z_k s_k` with
//!
//! ```text
//! Z_k = Σ_C Z_C P^C_k − J_k + (3/2) K_k
//! J_k[μν] = Σ_λσ (μν|λσ)_k D_σλ
//! K_k[μν] = Σ_λσ [(μλ|σν)_k D_λσ + (λν|μσ)_k D_σλ]
//! ```
//!
//! This is the SOMF of Neese (J. Chem. Phys. 122, 034107, 2005, Eq. 19),
//! as implemented in PySCF's `prop/gtensor/uhf.py` (`get_jk`, and the
//! `SOMF` branch `ej − 1.5 ek` over the total density), whose integral and
//! contraction conventions were read and are followed here; the relative sign
//! of the one- and two-electron terms is fixed by PySCF's
//! `int1e_pnucxp + vj − 1.5 vk` together with `Σ_C Z_C P^C = −int1e_pnucxp`
//! ([`crate::magnetic`]'s fixture). The Coulomb term screens the nuclear
//! charge: far from a compact density of `N` electrons around a nucleus,
//! `J ≈ N P^C`.
//!
//! Because the integral is antisymmetric in its bra and symmetric in its ket,
//! the second exchange term is minus the transpose of the first for a
//! symmetric `D`: `K = K₁ − K₁ᵀ`, `K₁[μν] = Σ (μλ|σν) D_λσ`. Only `K₁` and
//! `J` are accumulated, both row by row of the first index.
//!
//! # The one-centre (AMFI-style) approximation
//!
//! [`Approximation::OneCentre`] keeps only the quartets whose four functions
//! sit on one atom, contracted with that atom's diagonal block of the
//! molecular density — the spin–orbit interaction is short-ranged, and the
//! one-centre terms dominate the two-electron screening. This is the
//! atomic-mean-field idea of Hess, Marian, Wahlgren and Gropen (1996) in the
//! form PySCF's `get_jk_amfi` implements it (molecular density blocks); it is
//! **not** the original AMFI, which uses spherically averaged atomic
//! densities (refused by name, [`super::OutOfScope::AtomicDensities`]). The
//! one-electron term is kept whole.
//!
//! # Determinism and cost
//!
//! The work is split by the first shell of the quartet; each task owns the
//! rows of `J` and `K₁` of its shell and accumulates its quartets in a fixed
//! order, so the result is the same bits at any thread count. No screening:
//! `n_shell³ (n_shell + 1)/2` quartets for [`Approximation::Full`] (the
//! ket's `λ ↔ σ` symmetry is used, the bra's antisymmetry is not), and the
//! one-centre sums per atom for [`Approximation::OneCentre`]. Memory is the
//! four returned triples of matrices plus the row blocks, quoted before any
//! integral is evaluated. [`integrals`] stores all `3 N⁴` values and exists
//! for validation and small systems.

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use crate::backend::native::check_angular_momentum;
use crate::backend::native::mcmurchie_davidson::spin_orbit::spin_orbit_block;

/// Weight of the exchange-type terms in the mean field.
pub const EXCHANGE_WEIGHT: f64 = 1.5;

/// Largest asymmetry `|D − Dᵀ|`, relative to `max(1, max|D|)`, accepted in a
/// density.
pub const DENSITY_SYMMETRY_TOLERANCE: f64 = 1e-10;

/// Which two-electron terms enter the mean field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Approximation {
    /// Every quartet: the spin–orbit mean field (SOMF).
    Full,
    /// Only quartets with all four functions on one atom (AMFI-style).
    OneCentre,
}

impl Approximation {
    /// Name for provenance.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Full => "SOMF",
            Self::OneCentre => "one-centre mean field (AMFI-style)",
        }
    }
}

/// The mean-field operator and its parts, each three real antisymmetric
/// matrices in AO order.
#[derive(Debug, Clone)]
pub struct MeanField {
    /// `Z = one_electron − coulomb + 1.5 exchange`: the spatial operator of
    /// `h_SO = −i (α²/2) Σ_k Z_k s_k`.
    pub total: [Matrix<f64>; 3],
    /// `Σ_C Z_C P^C`, bare point-nuclear charges — or, from
    /// [`super::x2c::run`], its X2C picture change.
    pub one_electron: [Matrix<f64>; 3],
    /// `J_k`.
    pub coulomb: [Matrix<f64>; 3],
    /// `K_k` (both exchange terms).
    pub exchange: [Matrix<f64>; 3],
    /// Which two-electron terms were kept.
    pub approximation: Approximation,
    /// Shell quartets evaluated.
    pub quartets: usize,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("soc.mean_field.{field}"),
        message,
    }
}

fn overflow() -> QError {
    QError::Numeric {
        operation: "spin-orbit mean field".into(),
        message: "the workspace byte count overflows".into(),
    }
}

/// Bytes [`run`] holds at its peak: twelve returned `N × N` matrices, the
/// `J` and `K₁` row blocks (six more), and the density copy.
///
/// # Errors
/// Returns [`QError::Numeric`] if the count overflows.
pub fn workspace_bytes(basis: &BasisSet) -> Result<u64> {
    let n = basis.n_functions() as u64;
    n.checked_mul(n)
        .and_then(|v| v.checked_mul(19 * 8))
        .ok_or_else(overflow)
}

/// Bytes [`integrals`] returns: `3 N⁴` values.
///
/// # Errors
/// Returns [`QError::Numeric`] if the count overflows.
pub fn integrals_bytes(basis: &BasisSet) -> Result<u64> {
    let n = basis.n_functions() as u64;
    n.checked_mul(n)
        .and_then(|v| v.checked_mul(n))
        .and_then(|v| v.checked_mul(n))
        .and_then(|v| v.checked_mul(3 * 8))
        .ok_or_else(overflow)
}

/// All `3 N⁴` two-electron spin–orbit integrals, component `k` at
/// `[k][((μ N + ν) N + λ) N + σ]`.
///
/// # Errors
/// [`QError::Unsupported`] above the engine's angular momentum,
/// [`QError::MemoryExceeded`] over budget, [`QError::Cancelled`], and
/// [`QError::Numeric`] for a non-finite integral.
pub fn integrals(ctx: &Ctx, basis: &BasisSet) -> Result<[Vec<f64>; 3]> {
    ctx.check_cancelled()?;
    check_angular_momentum(basis)?;
    ctx.memory().check(integrals_bytes(basis)?)?;
    let n = basis.n_functions();
    let offsets = basis.shell_offsets();
    let shells = &basis.shells;
    let ns = shells.len();
    // One task per first shell; each returns its quartets in a fixed order.
    let blocks: Vec<Vec<(usize, usize, usize, [Vec<f64>; 3])>> = (0..ns)
        .into_par_iter()
        .map(|i| -> Result<_> {
            let mut out = Vec::new();
            for j in 0..ns {
                ctx.check_cancelled()?;
                for k in 0..ns {
                    for l in 0..=k {
                        let block =
                            spin_orbit_block(&shells[i], &shells[j], &shells[k], &shells[l]);
                        out.push((j, k, l, block));
                    }
                }
            }
            Ok(out)
        })
        .collect::<Result<_>>()?;
    let mut tensor = [
        vec![0.0; n.pow(4)],
        vec![0.0; n.pow(4)],
        vec![0.0; n.pow(4)],
    ];
    for (i, quartets) in blocks.iter().enumerate() {
        for (j, k, l, block) in quartets {
            let (j, k, l) = (*j, *k, *l);
            let dims = [
                shells[i].size(),
                shells[j].size(),
                shells[k].size(),
                shells[l].size(),
            ];
            for (target, values) in tensor.iter_mut().zip(block) {
                for a in 0..dims[0] {
                    for b in 0..dims[1] {
                        for c in 0..dims[2] {
                            for d in 0..dims[3] {
                                let v = values[((a * dims[1] + b) * dims[2] + c) * dims[3] + d];
                                let (mu, nu) = (offsets[i] + a, offsets[j] + b);
                                let (la, si) = (offsets[k] + c, offsets[l] + d);
                                target[((mu * n + nu) * n + la) * n + si] = v;
                                target[((mu * n + nu) * n + si) * n + la] = v;
                            }
                        }
                    }
                }
            }
        }
    }
    if tensor.iter().flatten().any(|v| !v.is_finite()) {
        return Err(QError::Numeric {
            operation: "spin-orbit integrals".into(),
            message: "nonfinite two-electron spin-orbit integral".into(),
        });
    }
    Ok(tensor)
}

/// Row blocks of `J` and `K₁` for first shell `i`: `[J_x, J_y, J_z, K₁_x,
/// K₁_y, K₁_z]`, each `size_i × N` row-major.
fn rows(
    ctx: &Ctx,
    basis: &BasisSet,
    offsets: &[usize],
    density: &Matrix<f64>,
    i: usize,
    approximation: Approximation,
) -> Result<(Vec<Vec<f64>>, usize)> {
    let shells = &basis.shells;
    let n = basis.n_functions();
    let si = &shells[i];
    let ni = si.size();
    let mut acc = vec![vec![0.0; ni * n]; 6];
    let mut quartets = 0usize;
    let keep = |s: &[&Shell]| match approximation {
        Approximation::Full => true,
        Approximation::OneCentre => s.iter().all(|x| x.atom == si.atom),
    };
    for (j, sj) in shells.iter().enumerate() {
        ctx.check_cancelled()?;
        for (k, sk) in shells.iter().enumerate() {
            for (l, sl) in shells.iter().enumerate().take(k + 1) {
                if !keep(&[sj, sk, sl]) {
                    continue;
                }
                quartets += 1;
                let block = spin_orbit_block(si, sj, sk, sl);
                let dims = [ni, sj.size(), sk.size(), sl.size()];
                // The block and, for k ≠ l, its λ ↔ σ image.
                let orders: &[bool] = if k == l { &[false] } else { &[false, true] };
                for &swap in orders {
                    let (sc, sd) = if swap { (l, k) } else { (k, l) };
                    let (nc, nd) = if swap {
                        (dims[3], dims[2])
                    } else {
                        (dims[2], dims[3])
                    };
                    for (axis, values) in block.iter().enumerate() {
                        let get = |a: usize, b: usize, c: usize, d: usize| {
                            let (c, d) = if swap { (d, c) } else { (c, d) };
                            values[((a * dims[1] + b) * dims[2] + c) * dims[3] + d]
                        };
                        for a in 0..ni {
                            for b in 0..dims[1] {
                                let nu = offsets[j] + b;
                                for c in 0..nc {
                                    let la = offsets[sc] + c;
                                    for d in 0..nd {
                                        let si_ = offsets[sd] + d;
                                        let v = get(a, b, c, d);
                                        // J[μν] += (μν|λσ) D_σλ
                                        acc[axis][a * n + nu] += v * density.get(si_, la);
                                        // K₁[μσ] += (μν|λσ) D_νλ
                                        acc[3 + axis][a * n + si_] += v * density.get(nu, la);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((acc, quartets))
}

/// The spin–orbit mean field of `density` (total, `Dα + Dβ`, AO order), with
/// `mol`'s point nuclei for the one-electron term.
///
/// # Errors
/// [`QError::InvalidInput`] for a density of the wrong shape, non-finite or
/// not symmetric to [`DENSITY_SYMMETRY_TOLERANCE`]; otherwise as
/// [`integrals`] (memory against [`workspace_bytes`]).
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    approximation: Approximation,
) -> Result<MeanField> {
    let ctx = &ctx.child("soc.mean_field");
    validate(ctx, basis, density)?;
    let one_electron = super::breit_pauli_one_electron(ctx, mol, basis)?;
    with_one_electron(ctx, basis, density, approximation, one_electron)
}

/// The shape, finiteness, symmetry and memory checks of [`run`].
pub(super) fn validate(ctx: &Ctx, basis: &BasisSet, density: &Matrix<f64>) -> Result<()> {
    ctx.check_cancelled()?;
    check_angular_momentum(basis)?;
    let n = basis.n_functions();
    if density.rows() != n || density.cols() != n {
        return Err(invalid(
            "density",
            format!(
                "a {}x{} density for {n} basis functions",
                density.rows(),
                density.cols()
            ),
        ));
    }
    if !density.all_finite() {
        return Err(invalid("density", "the density is not finite".into()));
    }
    let scale = density
        .as_slice()
        .iter()
        .fold(1.0_f64, |a, b| a.max(b.abs()));
    for p in 0..n {
        for q in 0..p {
            let gap = (density.get(p, q) - density.get(q, p)).abs();
            if gap > DENSITY_SYMMETRY_TOLERANCE * scale {
                return Err(invalid(
                    "density",
                    format!("the density is not symmetric: |D - D^T| = {gap:.3e} at ({p}, {q})"),
                ));
            }
        }
    }
    ctx.memory().check(workspace_bytes(basis)?)
}

/// The two-electron terms of a [`validate`]d density added to a supplied
/// one-electron operator (the Breit–Pauli one, or its X2C picture change).
pub(super) fn with_one_electron(
    ctx: &Ctx,
    basis: &BasisSet,
    density: &Matrix<f64>,
    approximation: Approximation,
    one_electron: [Matrix<f64>; 3],
) -> Result<MeanField> {
    let n = basis.n_functions();
    let offsets = basis.shell_offsets();
    let parts: Vec<(Vec<Vec<f64>>, usize)> = (0..basis.shells.len())
        .into_par_iter()
        .map(|i| rows(ctx, basis, &offsets, density, i, approximation))
        .collect::<Result<_>>()?;
    let mut coulomb: [Matrix<f64>; 3] = std::array::from_fn(|_| Matrix::zeros(n, n));
    let mut first: [Matrix<f64>; 3] = std::array::from_fn(|_| Matrix::zeros(n, n));
    let mut quartets = 0usize;
    for (i, (acc, count)) in parts.iter().enumerate() {
        quartets += count;
        for a in 0..basis.shells[i].size() {
            let mu = offsets[i] + a;
            for nu in 0..n {
                for axis in 0..3 {
                    coulomb[axis].set(mu, nu, acc[axis][a * n + nu]);
                    first[axis].set(mu, nu, acc[3 + axis][a * n + nu]);
                }
            }
        }
    }
    let exchange: [Matrix<f64>; 3] = std::array::from_fn(|axis| {
        let mut k = Matrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                k.set(mu, nu, first[axis].get(mu, nu) - first[axis].get(nu, mu));
            }
        }
        k
    });
    let total: [Matrix<f64>; 3] = std::array::from_fn(|axis| {
        let mut z = Matrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                z.set(
                    mu,
                    nu,
                    one_electron[axis].get(mu, nu) - coulomb[axis].get(mu, nu)
                        + EXCHANGE_WEIGHT * exchange[axis].get(mu, nu),
                );
            }
        }
        z
    });
    if total
        .iter()
        .chain(&coulomb)
        .chain(&exchange)
        .any(|m| !m.all_finite())
    {
        return Err(QError::Numeric {
            operation: "spin-orbit mean field".into(),
            message: "nonfinite mean-field matrix".into(),
        });
    }
    Ok(MeanField {
        total,
        one_electron,
        coulomb,
        exchange,
        approximation,
        quartets,
    })
}
