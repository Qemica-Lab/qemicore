//! One-electron operators for magnetic properties, hyperfine coupling and
//! spin–orbit coupling, from the native McMurchie–Davidson engine.
//!
//! NMR shieldings, spin–spin couplings, EPR hyperfine tensors and the
//! one-electron Breit–Pauli spin–orbit operator all need integrals over
//! operators that are imaginary, antisymmetric or singular at a nucleus. This
//! module returns them as **real** dense matrices in the engine's AO order and
//! normalisation (Cartesian or pure per shell, exactly as
//! [`crate::OneElectronOperator::Overlap`] is), every factor of `i` taken out
//! and stated below. Everything is in atomic units; no fine-structure,
//! `g`-factor or `μ0/4π` constant is applied — those belong to the consumer
//! that assembles a physical property.
//!
//! # Definitions
//!
//! `O` is a gauge origin, `C` a nucleus (any point), `r_C = r − C`, and `A`,
//! `B` the centres of the bra `μ` and ket `ν`. `ε` is the Levi-Civita symbol.
//!
//! | function | matrix element (real) | symmetry | components |
//! |---|---|---|---|
//! | [`nabla`] | `D_k = ⟨μ|∂_k|ν⟩` | antisymmetric | 3 |
//! | [`angular_momentum`] | `L_k = ⟨μ|((r − O) × ∇)_k|ν⟩` | antisymmetric | 3 |
//! | [`fermi_contact`] | `F = ⟨μ|δ(r − C)|ν⟩ = χ_μ(C) χ_ν(C)` | symmetric | 1 |
//! | [`spin_dipolar`] | `T_kl = ⟨μ|(3 r_{C,k} r_{C,l} − δ_kl r_C²)/r_C⁵|ν⟩` | symmetric | 6 |
//! | [`paramagnetic_spin_orbit`] | `P_k = ⟨μ|(r_C × ∇)_k / r_C³|ν⟩` | antisymmetric | 3 |
//! | [`paramagnetic_spin_orbit_sum`] | `Σ_C w_C P^C_k` | antisymmetric | 3 |
//! | [`london_overlap`] | `S^B_k`, below | antisymmetric | 3 |
//! | [`london_core_hamiltonian`] | `h^B_k`, below | antisymmetric | 3 |
//! | [`diamagnetic_shielding`] | `Δ_kl`, below | symmetric | 9 |
//!
//! The momentum is `p = −i∇` and the angular momentum `l_O = (r − O) × p`, so
//! `⟨μ|p_k|ν⟩ = −i D_k`, `⟨μ|l_k|ν⟩ = −i L_k` and the PSO operator
//! `(r_C × p)/r_C³` has matrix `−i P`. A real antisymmetric matrix times `−i`
//! is Hermitian, which is how these enter a response calculation.
//!
//! **Spin–orbit.** The one-electron Breit–Pauli operator is
//! `H_SO = (α²/2) Σ_C Z_C (r_C × p)/r_C³ · s`, whose spatial matrix is
//! `−i (α²/2) Σ_C Z_C P^C`; [`crate::relativistic::soc`] returns the real
//! sum `Σ_C Z_C P^C`, point nuclei only. (With the free-electron `g_e` in
//! place of 2 the prefactor is `g_e α²/4`; with screened effective charges
//! the weights of [`paramagnetic_spin_orbit_sum`] are those charges.)
//!
//! # The contact term of the spin-dipolar operator
//!
//! The kernel computes the site Hessian of the point-charge potential,
//! `G_kl = ⟨μ|∂_{C_k}∂_{C_l}(1/r_C)|ν⟩`, which is a smooth function of `C`
//! and therefore the *distributional* derivative:
//!
//! ```text
//! ∂_k ∂_l (1/r) = PV[(3 x_k x_l − δ_kl r²)/r⁵] − (4π/3) δ_kl δ(r)
//! ```
//!
//! [`spin_dipolar`] returns the principal-value operator, `T = G + (4π/3) δ F`,
//! which is traceless: `tr G = ∇_C² ⟨1/r_C⟩ = −4π F` by Poisson's equation,
//! so `tr T = 0` to rounding — a test checks it, and with it the Fermi-contact
//! matrix against an integral evaluated by an entirely different route. The
//! same traceless operator is the electronic part of the electric field
//! gradient at `C`. The six components are in [`crate::Axis::PAIRS`] order,
//! `xx yy zz xy xz yz`.
//!
//! # London orbitals (GIAO)
//!
//! In a uniform field `B` with vector potential `A_O = ½ B × (r − O)` and the
//! minimal-coupling Hamiltonian `h = ½(p + A)² + V` (electron charge −1), the
//! London orbitals are `ω_μ = exp(−i A_O(A_μ)·r) χ_μ`, `r` measured from the
//! coordinate origin. Then, at `B = 0`,
//!
//! ```text
//! ∂S_μν/∂B_k = i S^B_k,  S^B_k = ½ [(A − B) × ⟨μ|r|ν⟩]_k
//! ∂h_μν/∂B_k = i h^B_k,  h^B_k = ½ [(A − B) × ⟨μ|r h|ν⟩]_k − ½ ⟨μ|((r − B) × ∇)_k|ν⟩
//! ```
//!
//! with `h = −½∇² − Σ_C Z_C/r_C`: the first term is the London phase, the
//! second the paramagnetic angular momentum about the ket centre. Neither
//! matrix depends on the gauge origin `O`; both depend on the coordinate
//! origin through the phase, as London orbitals do. Both are antisymmetric
//! (the derivatives are Hermitian and imaginary); the second only as a whole,
//! a property a test asserts.
//!
//! # Two-electron London derivatives
//!
//! The same phase on both electrons gives
//!
//! ```text
//! ∂(μν|λσ)/∂B_k = i [Q_k(μν|λσ) + Q_k(λσ|μν)],  Q_k(μν|λσ) = ½ [(A − B) × (μ r ν|λσ)]_k
//! ```
//!
//! with `r` on the first electron, from the coordinate origin.
//! [`london_repulsion`] returns `Q` densely (a test oracle for small bases);
//! [`london_fock`] contracts it on the fly into what a GIAO Fock derivative
//! needs from a symmetric density `D`:
//!
//! ```text
//! J^B_k[μν] = Σ_λσ Q_k(μν|λσ) D_λσ
//! K^B_k = X_k − X_kᵀ,   X_k[μσ] = Σ_νλ Q_k(μν|λσ) D_νλ
//! ```
//!
//! The second electron's Coulomb phase vanishes because `Q` is antisymmetric
//! in its pair and `D` symmetric; its exchange phase is the transpose term.
//! For a Fock build `G = J − c K` the London derivative is `∂G/∂B_k =
//! i (J^B_k − c K^B_k)`, so for closed-shell Hartree–Fock `F^B = h^B + J^B −
//! ½ K^B` with `D` the total density. Neither depends on the gauge origin.
//! Same-centre bra pairs are exact zeros and are skipped; no permutational
//! symmetry or Schwarz screening is used, so the cost is every ordered shell
//! quartet once.
//!
//! # The diamagnetic shielding operator
//!
//! With a nuclear magnetic moment `m` at `C` the vector potential gains
//! `A_m = m × r_C / r_C³` (the factor `α²` that makes it physical in atomic
//! units is the consumer's). The field–moment cross term of `½(p + A)²` is
//! `A_B·A_m`, so with a common gauge origin
//!
//! ```text
//! ∂²h_μν/∂B_k∂m_l = ½ Δ_kl,  Δ_kl = ⟨μ|[δ_kl (r − O)·r_C − r_{C,k} (r − O)_l]/r_C³|ν⟩
//! ```
//!
//! — the **first index is the field's, the second the moment's**, which is
//! the transpose of `(r − O)·r_C 1 − (r − O) r_Cᵀ` read row by column. The
//! nine components are row-major, `3k + l`. With London orbitals
//! ([`Gauge::London`]) the origin becomes the ket centre `B` and the phase
//! adds `⟨μ|((A − B) × r)_k (r_C × ∇)_l / r_C³|ν⟩`; the result is the
//! London `∂²h/∂B_k∂m_l` times two and is symmetric in `μν` as a whole (the
//! two parts are not separately). The paramagnetic partner is `∂h/∂m_l =
//! −i P_l`, from [`paramagnetic_spin_orbit`], for either gauge.
//!
//! # What is not here
//!
//! - **London derivatives of fitted or range-separated two-electron
//!   integrals.** [`london_fock`] is the exact four-centre Coulomb operator.
//! - **Second field derivatives over London orbitals** (`∂²S/∂B²`,
//!   `∂²h/∂B²`), which a GIAO magnetisability needs. The common-origin
//!   diamagnetic magnetisability is the second moment about `O`, already
//!   [`crate::OneElectronOperator::SecondMoment`].
//! - **Finite nuclei.** Every site is a point; the Fermi-contact operator is
//!   the point delta, not a nuclear-volume average.
//! - **Spin–orbit beyond one electron** is not in this module: the
//!   two-electron spin–orbit integrals and the SOMF and one-centre mean-field
//!   operators are in [`crate::relativistic::soc`]. Picture-change corrections
//!   of any of these operators under X2C are not built anywhere.
//! - **Nuclear derivatives** of any of these integrals.
//!
//! # Determinism and cost
//!
//! Every ordered shell pair is evaluated on its own — antisymmetry is not
//! assumed, so it can be tested — in parallel, each pair owning its block, and
//! the blocks are scattered serially. Sums over nuclei run in nucleus order
//! inside each pair. The result is therefore the same bits at any thread
//! count. The cost is `n_shell²` pair evaluations, each a few dozen overlap
//! or Hermite contractions per primitive pair, and the memory is the output
//! plus a copy in blocks, quoted against the budget before any integral is
//! evaluated.

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use crate::backend::native::check_angular_momentum;
use crate::backend::native::mcmurchie_davidson::magnetic as kernel;

mod london;
pub use london::{
    DENSITY_SYMMETRY_TOLERANCE, LondonFock, MAX_DENSE_FUNCTIONS, london_fock,
    london_fock_workspace_bytes, london_repulsion,
};

/// The gauge of the diamagnetic shielding operator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Gauge {
    /// One gauge origin for every basis function, in Bohr.
    Common([f64; 3]),
    /// London orbitals: each basis function's own centre, with the phase term.
    London,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn finite_point(field: &str, point: [f64; 3]) -> Result<()> {
    if point.iter().all(|c| c.is_finite()) {
        Ok(())
    } else {
        Err(invalid(
            field,
            format!("{point:?} has a non-finite coordinate"),
        ))
    }
}

fn overflow() -> QError {
    QError::Numeric {
        operation: "magnetic".into(),
        message: "the workspace byte count overflows".into(),
    }
}

/// Conservative bytes for one call returning `components` matrices: the
/// matrices and the same number of values again held in shell-pair blocks
/// before the scatter.
///
/// # Errors
/// Returns [`QError::Numeric`] if the count overflows.
pub fn workspace_bytes(basis: &BasisSet, components: usize) -> Result<u64> {
    let n = basis.n_functions();
    n.checked_mul(n)
        .and_then(|v| v.checked_mul(components))
        .and_then(|v| v.checked_mul(16))
        .and_then(|v| u64::try_from(v).ok())
        .ok_or_else(overflow)
}

/// Evaluate `K` component matrices from a shell-pair kernel over every
/// ordered pair, in parallel, and scatter them serially.
fn assemble<const K: usize, F>(ctx: &Ctx, basis: &BasisSet, kernel: F) -> Result<[Matrix<f64>; K]>
where
    F: Fn(&Shell, &Shell) -> Vec<Vec<f64>> + Sync,
{
    ctx.check_cancelled()?;
    check_angular_momentum(basis)?;
    ctx.memory().check(workspace_bytes(basis, K)?)?;
    let n = basis.n_functions();
    let offsets = basis.shell_offsets();
    let shells = basis.shells.len();
    let pairs: Vec<(usize, usize)> = (0..shells)
        .flat_map(|i| (0..shells).map(move |j| (i, j)))
        .collect();
    let blocks: Vec<Vec<Vec<f64>>> = pairs
        .par_iter()
        .map(|&(i, j)| -> Result<Vec<Vec<f64>>> {
            ctx.check_cancelled()?;
            Ok(kernel(&basis.shells[i], &basis.shells[j]))
        })
        .collect::<Result<_>>()?;
    let mut out: [Matrix<f64>; K] = std::array::from_fn(|_| Matrix::zeros(n, n));
    for (&(i, j), components) in pairs.iter().zip(&blocks) {
        let (ni, nj) = (basis.shells[i].size(), basis.shells[j].size());
        for (matrix, block) in out.iter_mut().zip(components) {
            for m in 0..ni {
                for k in 0..nj {
                    matrix.set(offsets[i] + m, offsets[j] + k, block[m * nj + k]);
                }
            }
        }
    }
    if out.iter().any(|m| !m.all_finite()) {
        return Err(QError::Numeric {
            operation: "magnetic".into(),
            message: "nonfinite operator integral".into(),
        });
    }
    Ok(out)
}

/// `D_k = ⟨μ|∂_k|ν⟩` for `k = x, y, z`; `⟨μ|p_k|ν⟩ = −i D_k`.
///
/// # Errors
/// [`QError::Unsupported`] above the engine's angular momentum,
/// [`QError::MemoryExceeded`] over budget, [`QError::Cancelled`].
pub fn nabla(ctx: &Ctx, basis: &BasisSet) -> Result<[Matrix<f64>; 3]> {
    assemble(ctx, basis, kernel::nabla_blocks)
}

/// `L_k = ⟨μ|((r − O) × ∇)_k|ν⟩` about `origin` (Bohr); `⟨μ|l_k|ν⟩ = −i L_k`.
///
/// Moving the origin is exact without new integrals:
/// `L_{O′} = L_O + (O − O′) × D`.
///
/// # Errors
/// As [`nabla`], and [`QError::InvalidInput`] for a non-finite origin.
pub fn angular_momentum(ctx: &Ctx, basis: &BasisSet, origin: [f64; 3]) -> Result<[Matrix<f64>; 3]> {
    finite_point("magnetic.origin", origin)?;
    assemble(ctx, basis, |si, sj| {
        kernel::angular_momentum_blocks(si, sj, origin)
    })
}

/// The basis functions' values at `point` (Bohr), in AO order.
///
/// # Errors
/// As [`fermi_contact`].
pub fn values_at(ctx: &Ctx, basis: &BasisSet, point: [f64; 3]) -> Result<Vec<f64>> {
    ctx.check_cancelled()?;
    finite_point("magnetic.point", point)?;
    check_angular_momentum(basis)?;
    Ok(basis
        .shells
        .iter()
        .flat_map(|s| kernel::shell_values_at(s, point))
        .collect())
}

/// `F = ⟨μ|δ(r − C)|ν⟩ = χ_μ(C) χ_ν(C)` at `point` (Bohr).
///
/// # Errors
/// As [`angular_momentum`] for a non-finite point.
pub fn fermi_contact(ctx: &Ctx, basis: &BasisSet, point: [f64; 3]) -> Result<Matrix<f64>> {
    let values = values_at(ctx, basis, point)?;
    let n = values.len();
    let mut out = Matrix::zeros_budgeted(ctx, n, n)?;
    for (mu, &a) in values.iter().enumerate() {
        for (nu, &b) in values.iter().enumerate() {
            out.set(mu, nu, a * b);
        }
    }
    Ok(out)
}

/// `T_kl = ⟨μ|(3 r_{C,k} r_{C,l} − δ_kl r_C²)/r_C⁵|ν⟩`, principal value, in
/// [`crate::Axis::PAIRS`] order; traceless (see the module docs).
///
/// # Errors
/// As [`angular_momentum`].
pub fn spin_dipolar(ctx: &Ctx, basis: &BasisSet, nucleus: [f64; 3]) -> Result<[Matrix<f64>; 6]> {
    finite_point("magnetic.nucleus", nucleus)?;
    let contact = fermi_contact(ctx, basis, nucleus)?;
    let mut out = assemble(ctx, basis, |si, sj| {
        kernel::site_hessian_blocks(si, sj, nucleus)
    })?;
    let n = basis.n_functions();
    let weight = 4.0 * std::f64::consts::PI / 3.0;
    for matrix in out.iter_mut().take(3) {
        for mu in 0..n {
            for nu in 0..n {
                matrix.set(mu, nu, matrix.get(mu, nu) + weight * contact.get(mu, nu));
            }
        }
    }
    Ok(out)
}

/// `P_k = ⟨μ|(r_C × ∇)_k / r_C³|ν⟩` for a nucleus at `nucleus` (Bohr): the
/// paramagnetic spin–orbit operator, and `i ∂h/∂m_k` for a nuclear moment.
///
/// # Errors
/// As [`angular_momentum`].
pub fn paramagnetic_spin_orbit(
    ctx: &Ctx,
    basis: &BasisSet,
    nucleus: [f64; 3],
) -> Result<[Matrix<f64>; 3]> {
    finite_point("magnetic.nucleus", nucleus)?;
    assemble(ctx, basis, |si, sj| kernel::pso_blocks(si, sj, nucleus))
}

/// `Σ_C w_C P^C_k` over `(w_C, C)` in the order given, summed inside each
/// shell pair. With `w_C = Z_C` this is the spatial one-electron Breit–Pauli
/// spin–orbit operator ([`crate::relativistic::soc`]).
///
/// # Errors
/// As [`angular_momentum`], and [`QError::InvalidInput`] for a non-finite
/// weight.
pub fn paramagnetic_spin_orbit_sum(
    ctx: &Ctx,
    basis: &BasisSet,
    sites: &[(f64, [f64; 3])],
) -> Result<[Matrix<f64>; 3]> {
    for &(w, c) in sites {
        finite_point("magnetic.sites", c)?;
        if !w.is_finite() {
            return Err(invalid(
                "magnetic.sites",
                format!("weight {w} is not finite"),
            ));
        }
    }
    assemble(ctx, basis, |si, sj| {
        weighted(si, sj, sites, kernel::pso_blocks)
    })
}

/// `Σ_c w_c f(si, sj, c)` block by block, in site order.
fn weighted(
    si: &Shell,
    sj: &Shell,
    sites: &[(f64, [f64; 3])],
    f: fn(&Shell, &Shell, [f64; 3]) -> Vec<Vec<f64>>,
) -> Vec<Vec<f64>> {
    let mut acc = vec![vec![0.0; si.size() * sj.size()]; 3];
    for &(w, c) in sites {
        for (total, part) in acc.iter_mut().zip(f(si, sj, c)) {
            for (t, v) in total.iter_mut().zip(part) {
                *t += w * v;
            }
        }
    }
    acc
}

/// `S^B_k = ½ [(A − B) × ⟨μ|r|ν⟩]_k`: `∂S/∂B_k = i S^B_k` over London
/// orbitals.
///
/// # Errors
/// As [`nabla`].
pub fn london_overlap(ctx: &Ctx, basis: &BasisSet) -> Result<[Matrix<f64>; 3]> {
    assemble(ctx, basis, kernel::london_overlap_blocks)
}

/// `h^B_k = ½ [(A − B) × ⟨μ|r h|ν⟩]_k − ½ ⟨μ|((r − B) × ∇)_k|ν⟩`, with `h`
/// the kinetic energy plus the point-nuclear attraction of `mol`:
/// `∂h/∂B_k = i h^B_k` over London orbitals.
///
/// # Errors
/// As [`nabla`].
pub fn london_core_hamiltonian(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
) -> Result<[Matrix<f64>; 3]> {
    let nuclei: Vec<(f64, [f64; 3])> = mol
        .atoms
        .iter()
        .map(|a| (-f64::from(a.z), [a.position.x, a.position.y, a.position.z]))
        .collect();
    assemble(ctx, basis, |si, sj| {
        let mut acc = kernel::london_kinetic_blocks(si, sj);
        for (total, part) in
            acc.iter_mut()
                .zip(weighted(si, sj, &nuclei, kernel::london_potential_blocks))
        {
            for (t, v) in total.iter_mut().zip(part) {
                *t += v;
            }
        }
        acc
    })
}

/// `Δ_kl` for a nucleus at `nucleus` (Bohr), row-major `3k + l`, `k` the
/// field index and `l` the moment index: `∂²h/∂B_k∂m_l = ½ Δ_kl` in the
/// chosen gauge (module docs).
///
/// # Errors
/// As [`angular_momentum`], for the nucleus or a common origin.
pub fn diamagnetic_shielding(
    ctx: &Ctx,
    basis: &BasisSet,
    nucleus: [f64; 3],
    gauge: Gauge,
) -> Result<[Matrix<f64>; 9]> {
    finite_point("magnetic.nucleus", nucleus)?;
    let origin = match gauge {
        Gauge::Common(o) => {
            finite_point("magnetic.origin", o)?;
            Some(o)
        }
        Gauge::London => None,
    };
    assemble(ctx, basis, |si, sj| {
        kernel::diamagnetic_blocks(si, sj, nucleus, origin)
    })
}
