//! Restricted Hartree–Fock over a k-mesh, for insulators.
//!
//! # The equations
//!
//! With `P(k) = 2 C_occ(k) C_occ†(k)` and all quantities per unit cell,
//!
//! ```text
//! F(k) = T(k) + V(k) + J(k) − ½ K(k)
//! J_μν(k) = Σ_R conj(b_R) B_Rμν(k,k),        b_R = (1/N_k) Σ_k' Σ_λσ P_λσ(k') B_Rσλ(k',k')
//! K_μν(k) = (1/N_k) Σ_k' Σ_R [B_R(k,k') P(k') B_R†(k,k')]_μν + ξ [S(k) P(k) S(k)]_μν
//! E = (1/N_k) Σ_k Re tr{P(k) [T + V + ½J − ¼K](k)} + E_nn
//! ```
//!
//! `B` and `V` come from [`crate::fitting`], `S` and `T` from
//! [`crate::overlap`], and `E_nn` is the Ewald energy of the nuclei in a
//! uniform background from [`qemicore_pbc::ewald`]. Every Coulomb interaction
//! omits its `p = 0` component; for the neutral cell those omissions cancel
//! between the three terms.
//!
//! # The exchange divergence
//!
//! The exchange integrand over the momentum transfer `q = k' − k` behaves as
//! `4π/q²` times the squared overlap of occupied orbitals, an integrable
//! singularity whose `q = 0` sample the fitted tensors omit. Sampling the
//! Brillouin zone on `N_k` points is exact for the supercell of `N_k` cells
//! with periodic boundary conditions, and in that supercell the interaction
//! of a charge with its own images and background is the Ewald potential
//! `ψ(r)`, which behaves as `1/r − ξ` at short range, `ξ` being the Madelung
//! constant of the supercell lattice (`2.837297/L` for a cube). The
//! `p ≠ 0` sum is `ψ` with zero average. Exchange is a short-range hole
//! interacting with itself, so the kernel that converges with the mesh is the
//! one that is `1/r` at short range, `ψ + ξ`. The constant couples only the
//! total charges of the pair densities, `N_k δ_kk' S(k)`, which gives the last
//! term of `K` above and lowers the energy by `ξ N_el / 2` per cell. This is
//! the probe-charge Ewald treatment of Paier and co-workers and of Sundararaman
//! and Arias; `ξ` is computed by [`qemicore_pbc::ewald`] as minus twice the
//! energy of a unit charge in the supercell.
//!
//! # The cycle
//!
//! Each `F(k)` is diagonalised in the orthonormal basis `X(k)` of
//! [`crate::overlap`], the bands are filled as [`Settings::occupations`]
//! says, and one Pulay extrapolation acts on all k-blocks at once with the
//! residual `X†(FPS − SPF)X`. The exchange and the fit are parallel over k
//! with indexed outputs folded in k order, so results do not depend on the
//! thread count.
//!
//! With fixed occupations the lowest `N_el/2` bands are doubly occupied at
//! every k-point, an odd electron count is refused, and a converged state
//! whose gap is below [`Settings::minimum_gap`] is refused: fixed occupations
//! are wrong for a metal.
//!
//! # The exchange contraction
//!
//! The fitted part of `K` is built in one of two ways
//! ([`crate::settings::ExchangeContraction`]). The default multiplies each
//! slab `B_R(k,k')` with the full density on both sides, `2 N³` work per
//! auxiliary function and k-pair. With `P(k') = W(k') W†(k')`, `W` being the
//! occupied columns of `C(k')` scaled by `√(2 f_i)` ([`factor`]), the same
//! matrix is `(B_R W)(B_R W)†`, `N² N_occ` work, and only its lower triangle
//! is summed ([`exchange_from_orbitals`]). The two differ in the order of
//! the floating-point sums and therefore at rounding level, so the orbital
//! form is chosen explicitly and the default keeps every bit it has always
//! produced. The orbital form needs occupations of one sign; a build whose
//! density has no such factor (a negative Methfessel–Paxton occupation, the
//! site-moment start of [`crate::uhf`], the energy functional at given
//! densities) is contracted with the density. The Madelung term is built
//! from the density in both.
//!
//! # Smearing
//!
//! With Fermi–Dirac or Gaussian occupations ([`crate::occupations`]) the
//! density is `P(k) = 2 Σ_i f_i(k) C_i(k) C_i†(k)` with one Fermi level over
//! the mesh, and nothing else in the equations above changes: `J`, `K` and
//! the Madelung term are linear in `P` and hold for any occupations, and the
//! Madelung energy becomes `−ξ (1/N_k) Σ_k Σ_i f_i²` per cell, which is
//! `−ξ N_el/2` again when every `f` is zero or one. At self-consistency
//! `P` is a function of `S⁻¹F`, so the residual above still vanishes, and
//! the cycle minimises Mermin's free energy `F = E − σS`. The result keeps
//! `E` as its total energy, as the plane-wave engine does, and reports `F`,
//! the entropy term and the zero-width estimate beside it. The gap floor is
//! not applied: a smeared state may be a metal, and an odd electron count is
//! accepted.

use rayon::prelude::*;

use qemicore_common::ctx::Ctx;
use qemicore_common::units::{Charge, Energy, Length};
use qemicore_common::{QError, Result};
use qemicore_pbc::ewald::{self, ChargePolicy};
use qemicore_pbc::{Crystal, Lattice, Site};

use crate::cell::{Cell, KPoints};
use crate::fitting::{self, Fitted, Pairs};
use crate::linalg::{C, CMatrix, eigh, solve_real};
use crate::occupations::{self, Filling, Occupations, Smeared, weighted_density};
use crate::overlap::{self, OneElectron};
use crate::settings::{ExchangeContraction, Settings};

/// One Fock build of the cycle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Iteration {
    /// Total energy per cell, in Hartree.
    pub energy: f64,
    /// Largest element of the orbital gradient over all k-points, in Hartree.
    pub residual: f64,
}

/// A k-point restricted Hartree–Fock state.
#[derive(Debug, Clone)]
pub struct RhfResult {
    /// Whether the residual met [`Settings::convergence`].
    pub converged: bool,
    /// Total energy per cell, in Hartree.
    pub energy_total: f64,
    /// Kinetic energy per cell.
    pub energy_kinetic: f64,
    /// Electron–nucleus attraction per cell.
    pub energy_nuclear_attraction: f64,
    /// Hartree energy per cell.
    pub energy_coulomb: f64,
    /// Exchange energy per cell, including the Madelung term.
    pub energy_exchange: f64,
    /// Ewald energy of the nuclei in a uniform background, per cell.
    pub energy_nuclear_repulsion: f64,
    /// Rigorous bound on the Ewald truncation of the nuclear energy, if supplied.
    pub nuclear_repulsion_bound: Option<f64>,
    /// Madelung constant `ξ` of the supercell the mesh folds to, in Hartree.
    pub madelung: f64,
    /// Band energies at each k-point, ascending, in Hartree.
    pub orbital_energies: Vec<Vec<f64>>,
    /// Orbital coefficients at each k-point, in columns.
    pub coefficients: Vec<CMatrix>,
    /// `P(k)`.
    pub density: Vec<CMatrix>,
    /// `F(k)` built from [`RhfResult::density`], in Hartree.
    pub fock: Vec<CMatrix>,
    /// Doubly occupied bands per k-point with fixed occupations; with
    /// smearing, half the electron count rounded down, and the occupations
    /// are in [`RhfResult::smearing`].
    pub occupied: usize,
    /// `(1/N_k) Σ_k Re tr[P(k) S(k)]`: the electrons per cell the density holds.
    pub electrons: f64,
    /// Lowest empty band minus highest occupied band over the mesh, in
    /// Hartree; infinite when every band is occupied. With smearing, the
    /// lowest band above the Fermi level minus the highest band at or below it.
    pub gap: f64,
    /// The occupations, the Fermi level, the entropy and the free energy of
    /// a smeared state; `None` with fixed occupations.
    pub smearing: Option<Smeared>,
    /// Directions projected out of `S(k)` at each k-point.
    pub overlap_dropped: Vec<usize>,
    /// Auxiliary functions the fit kept for each momentum transfer.
    pub auxiliary_retained: Vec<usize>,
    /// Auxiliary functions per cell offered to the fit.
    pub auxiliary_functions: usize,
    /// Every Fock build, in order.
    pub history: Vec<Iteration>,
    /// Residual of the last build.
    pub residual: f64,
    /// Estimated effect of the lattice-sum truncations on the energy per
    /// cell, in Hartree: the cut of the orbital pairs, `N (kinetic tail +
    /// 2N overlap tail)` with `N` the electron count, and
    /// [`crate::fitting::ENERGY_BOUND_SAFETY`] times the first-order bound
    /// [`crate::fitting::Fitted::energy_bound`] of the fit's lattice sums at
    /// the reported density. An estimate, not a bound, and it excludes the
    /// auxiliary-basis error.
    pub energy_estimate: f64,
}

fn ewald_settings(volume: f64) -> ewald::Settings {
    // Screening on the scale of the cell; the two cutoffs put both the real
    // erfc factor and the reciprocal Gaussian near 1e-16.
    let s = volume.cbrt() / std::f64::consts::PI.sqrt();
    ewald::Settings {
        screening_length: Length::bohr(s),
        real_cutoff: Length::bohr(6.0 * s),
        reciprocal_cutoff: Energy::hartree(72.0 / (s * s)),
        charge_policy: ChargePolicy::UniformBackground,
        max_real_trials: 200_000_000,
        max_reciprocal_trials: 200_000_000,
    }
}

/// Ewald energy of the nuclei in a uniform background, with its bound.
pub(crate) fn nuclear_repulsion(ctx: &Ctx, cell: &Cell<'_>) -> Result<(f64, Option<f64>)> {
    let charges: Vec<Charge> = cell
        .atoms()
        .iter()
        .map(|a| Charge::elementary(f64::from(a.z)))
        .collect();
    let calculation = ewald::compute(ctx, cell.crystal(), &charges, ewald_settings(cell.volume()))?;
    let bound = calculation.truncation_bound().map(|b| b.total.as_hartree());
    Ok((calculation.components().total.as_hartree(), bound))
}

/// Madelung constant of the lattice `vectors`: minus twice the Ewald energy of
/// a unit charge in a uniform background.
///
/// # Errors
/// Propagates the lattice, crystal and Ewald refusals.
pub fn madelung(ctx: &Ctx, vectors: [[f64; 3]; 3]) -> Result<f64> {
    let lattice = Lattice::new(vectors.map(|v| v.map(Length::bohr)))?;
    let volume = lattice.volume_bohr3();
    let site = Site {
        z: 1,
        fractional: [0.0; 3],
    };
    let crystal = Crystal::new(ctx, lattice, [true; 3], vec![site])?;
    let calculation = ewald::compute(
        ctx,
        &crystal,
        &[Charge::elementary(1.0)],
        ewald_settings(volume),
    )?;
    Ok(-2.0 * calculation.components().total.as_hartree())
}

pub(crate) fn density(coefficients: &CMatrix, occupied: usize) -> CMatrix {
    let n = coefficients.rows();
    let mut out = CMatrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            let mut acc = C::ZERO;
            for i in 0..occupied {
                acc += coefficients.get(mu, i) * coefficients.get(nu, i).conj();
            }
            out.set(mu, nu, acc.scale(2.0));
        }
    }
    out
}

/// Diagonalise `F` in the orthonormal basis `X`: ascending energies and `C = X C'`.
pub(crate) fn diagonalize(ctx: &Ctx, fock: &CMatrix, x: &CMatrix) -> Result<(Vec<f64>, CMatrix)> {
    let transformed = x.adjoint().matmul(fock).matmul(x);
    let (values, vectors) = eigh(ctx, &transformed)?;
    Ok((values, x.matmul(&vectors)))
}

/// `J(k)` for every k-point. Reads the diagonal pairs `(k, k)` only.
pub(crate) fn coulomb(fitted: &Fitted, densities: &[CMatrix]) -> Result<Vec<CMatrix>> {
    let (n, nk, rank) = (fitted.functions(), densities.len(), fitted.rank[0]);
    let mut fit = vec![C::ZERO; rank];
    for (k, p) in densities.iter().enumerate() {
        let block = fitted.tensor(k, k)?;
        for (r, slot) in fit.iter_mut().enumerate() {
            let slab = &block[r * n * n..(r + 1) * n * n];
            let mut acc = C::ZERO;
            for sigma in 0..n {
                for lambda in 0..n {
                    acc += slab[sigma * n + lambda] * p.get(lambda, sigma);
                }
            }
            *slot += acc.scale(1.0 / nk as f64);
        }
    }
    (0..nk)
        .map(|k| {
            let block = fitted.tensor(k, k)?;
            let mut out = CMatrix::zeros(n, n);
            for (r, &weight) in fit.iter().enumerate() {
                let slab = &block[r * n * n..(r + 1) * n * n];
                let weight = weight.conj();
                for (slot, &value) in out.as_mut_slice().iter_mut().zip(slab) {
                    *slot += weight * value;
                }
            }
            out.hermitize();
            Ok(out)
        })
        .collect()
}

/// Refuse a fit that lacks the pairs a cycle keeping the fraction `exchange`
/// of the exact exchange reads, before anything is built from it.
pub(crate) fn check_pairs(fitted: &Fitted, exchange: f64) -> Result<()> {
    fitted.require(Pairs::for_exchange(exchange), "the exchange matrix")
}

/// `K(k)` for every k-point, with the Madelung term `ξ S P S`, contracted
/// with the full densities `P(k')`. Reads every k-pair.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a fit without the off-diagonal
/// k-pairs and propagates cancellation.
///
/// # Panics
/// If the overlaps or the densities are not one `N × N` matrix per k-point
/// of the fit.
pub fn exchange(
    ctx: &Ctx,
    fitted: &Fitted,
    kpoints: &KPoints,
    overlap: &[CMatrix],
    densities: &[CMatrix],
    madelung: f64,
) -> Result<Vec<CMatrix>> {
    let (n, nk) = (fitted.functions(), densities.len());
    let points: Vec<usize> = (0..nk).collect();
    points
        .par_iter()
        .map(|&k| {
            ctx.check_cancelled()?;
            let mut out = CMatrix::zeros(n, n);
            for (other, p) in densities.iter().enumerate() {
                let block = fitted.tensor(k, other)?;
                let rank = fitted.rank[kpoints.transfer(k, other)];
                let mut m = CMatrix::zeros(n, n);
                for r in 0..rank {
                    m.as_mut_slice()
                        .copy_from_slice(&block[r * n * n..(r + 1) * n * n]);
                    let term = m.matmul(p).matmul(&m.adjoint());
                    out = out.add_scaled(1.0 / nk as f64, &term);
                }
            }
            Ok(with_madelung(&out, &overlap[k], &densities[k], madelung))
        })
        .collect()
}

/// The fitted part of `K(k)` plus the Madelung term `ξ S P S`, made Hermitian.
fn with_madelung(fitted: &CMatrix, overlap: &CMatrix, density: &CMatrix, madelung: f64) -> CMatrix {
    let image = overlap.matmul(density).matmul(overlap);
    let mut out = fitted.add_scaled(madelung, &image);
    out.hermitize();
    out
}

/// `W` with `g Σ_i f_i C_i C_i† = W W†`: the columns of `coefficients` whose
/// occupation is not zero, each scaled by `√(g f_i)`, in band order. The
/// factor [`exchange_from_orbitals`] contracts with.
///
/// `None` when an occupation is negative or not finite, or `g` is not
/// positive: the density is then not a sum of outer products with positive
/// weights, and the exchange is contracted with the density itself.
///
/// # Panics
/// If there are more occupations than columns.
#[must_use]
pub fn factor(coefficients: &CMatrix, occupations: &[f64], degeneracy: f64) -> Option<CMatrix> {
    assert!(occupations.len() <= coefficients.cols());
    let valid = |f: f64| f.is_finite() && f >= 0.0;
    if !(valid(degeneracy) && degeneracy > 0.0 && occupations.iter().all(|&f| valid(f))) {
        return None;
    }
    let kept: Vec<(usize, f64)> = occupations
        .iter()
        .enumerate()
        .filter(|&(_, &f)| f != 0.0)
        .map(|(i, &f)| (i, (degeneracy * f).sqrt()))
        .collect();
    let n = coefficients.rows();
    let mut out = CMatrix::zeros(n, kept.len());
    for mu in 0..n {
        for (column, &(i, scale)) in kept.iter().enumerate() {
            out.set(mu, column, coefficients.get(mu, i).scale(scale));
        }
    }
    Some(out)
}

/// [`factor`] at every k-point, or `None` if any k-point has none.
pub(crate) fn factors(
    coefficients: &[CMatrix],
    occupations: &[Vec<f64>],
    degeneracy: f64,
) -> Option<Vec<CMatrix>> {
    coefficients
        .iter()
        .zip(occupations)
        .map(|(c, f)| factor(c, f, degeneracy))
        .collect()
}

/// [`factors`] of the lowest `occupied` bands, each filled once.
pub(crate) fn fixed_factors(
    coefficients: &[CMatrix],
    occupied: usize,
    degeneracy: f64,
) -> Option<Vec<CMatrix>> {
    let filled = vec![1.0; occupied];
    coefficients
        .iter()
        .map(|c| factor(c, &filled, degeneracy))
        .collect()
}

/// [`exchange`] contracted with factors `W(k')` of the densities,
/// `P(k') = W(k') W†(k')`, as [`factor`] makes them:
///
/// ```text
/// K(k) = (1/N_k) Σ_k' Σ_R [B_R(k,k') W(k')] [B_R(k,k') W(k')]† + ξ S(k) P(k) S(k)
/// ```
///
/// The same matrix as [`exchange`] up to rounding, for `N² M` work per
/// auxiliary function and k-pair with `M` the columns of `W`, in place of
/// `2 N³`. The Madelung term is built from `densities` exactly as
/// [`exchange`] builds it, and the caller answers for `densities[k]` being
/// `W(k) W†(k)`.
///
/// Per k-point the lower triangle is accumulated over `k'` and the
/// auxiliary index in ascending order and mirrored, so the result does not
/// depend on the thread count. The scratch is `16 N² + 32 N M` bytes per
/// thread, below the three `N × N` matrices [`exchange`] holds, and the
/// factors are `16 N_k N M` bytes, at most the densities; nothing is added
/// to what [`crate::fitting::formal_bytes_for`] and
/// [`crate::fitting::work_bytes_for`] count, which is the fit.
///
/// # Errors
/// As [`exchange`].
///
/// # Panics
/// As [`exchange`], and if the factors are not one matrix of `N` rows per
/// k-point.
pub fn exchange_from_orbitals(
    ctx: &Ctx,
    fitted: &Fitted,
    kpoints: &KPoints,
    overlap: &[CMatrix],
    densities: &[CMatrix],
    factors: &[CMatrix],
    madelung: f64,
) -> Result<Vec<CMatrix>> {
    let (n, nk) = (fitted.functions(), densities.len());
    assert_eq!(factors.len(), nk, "one factor per k-point");
    assert!(factors.iter().all(|w| w.rows() == n), "factors of N rows");
    let points: Vec<usize> = (0..nk).collect();
    points
        .par_iter()
        .map(|&k| {
            ctx.check_cancelled()?;
            // Row `μ` holds `Σ (B W)_μi conj((B W)_νi)` for `ν ≤ μ`.
            let mut sum = vec![C::ZERO; n * n];
            let (mut half, mut adjoint) = (Vec::new(), Vec::new());
            for (other, w) in factors.iter().enumerate() {
                let m = w.cols();
                if m == 0 {
                    continue;
                }
                let block = fitted.tensor(k, other)?;
                let rank = fitted.rank[kpoints.transfer(k, other)];
                let w = w.as_slice();
                half.clear();
                half.resize(n * m, C::ZERO);
                adjoint.clear();
                adjoint.resize(m * n, C::ZERO);
                for r in 0..rank {
                    let slab = &block[r * n * n..(r + 1) * n * n];
                    half.fill(C::ZERO);
                    for (target, row) in half.chunks_exact_mut(m).zip(slab.chunks_exact(n)) {
                        for (&b, orbitals) in row.iter().zip(w.chunks_exact(m)) {
                            for (slot, &c) in target.iter_mut().zip(orbitals) {
                                *slot += b * c;
                            }
                        }
                    }
                    for (mu, row) in half.chunks_exact(m).enumerate() {
                        for (i, &value) in row.iter().enumerate() {
                            adjoint[i * n + mu] = value.conj();
                        }
                    }
                    for (mu, row) in half.chunks_exact(m).enumerate() {
                        let target = &mut sum[mu * n..=mu * n + mu];
                        for (&a, column) in row.iter().zip(adjoint.chunks_exact(n)) {
                            for (slot, &b) in target.iter_mut().zip(column) {
                                *slot += a * b;
                            }
                        }
                    }
                }
            }
            let mut out = CMatrix::zeros(n, n);
            for mu in 0..n {
                for nu in 0..=mu {
                    let value = sum[mu * n + nu].scale(1.0 / nk as f64);
                    out.set(nu, mu, value.conj());
                    out.set(mu, nu, value);
                }
            }
            Ok(with_madelung(&out, &overlap[k], &densities[k], madelung))
        })
        .collect()
}

/// The densities of a filling, the filling when smeared, and the factors of
/// the densities when the exchange is contracted with orbitals.
type Filled = (Vec<CMatrix>, Option<Filling>, Option<Vec<CMatrix>>);

/// The pieces of one Fock build.
struct Build {
    fock: Vec<CMatrix>,
    kinetic: f64,
    attraction: f64,
    coulomb: f64,
    exchange: f64,
    /// Energy of the term a Kohn–Sham cycle adds; zero in Hartree–Fock.
    added: f64,
}

/// An energy per cell and its matrix at each k-point, at a density `P(k)`.
pub(crate) type Term<'a> = &'a dyn Fn(&Ctx, &[CMatrix]) -> Result<(f64, Vec<CMatrix>)>;

/// What a Kohn–Sham cycle changes in the Hartree–Fock one.
///
/// The exchange matrix is linear in the kernel it is built with, and the
/// Madelung term is part of that matrix, so a fraction `c` of exact exchange
/// is `c` times the whole of `K`: the fitted part and `ξ S P S` together. The
/// divergence correction of a global hybrid is therefore `c` times that of
/// Hartree–Fock, `−c ξ N_el / 2` per cell, with nothing else to derive.
pub(crate) struct Extra<'a> {
    /// Fraction of the exchange matrix the Fock matrix keeps. At zero the
    /// exchange is not built.
    pub(crate) exchange: f64,
    /// A further term of the energy functional, with its matrices.
    pub(crate) term: Option<Term<'a>>,
    /// Name of the stage in progress reports and in the convergence error.
    pub(crate) stage: &'static str,
}

/// Pulay extrapolation over every k-block at once.
pub(crate) struct Diis {
    space: usize,
    focks: Vec<Vec<CMatrix>>,
    errors: Vec<Vec<CMatrix>>,
}

impl Diis {
    /// An empty extrapolation keeping `space` Fock sets.
    pub(crate) fn new(space: usize) -> Self {
        Self {
            space,
            focks: Vec::new(),
            errors: Vec::new(),
        }
    }

    /// The extrapolated Fock set from this one and its residuals.
    pub(crate) fn extrapolate(&mut self, fock: &[CMatrix], error: Vec<CMatrix>) -> Vec<CMatrix> {
        if self.focks.len() == self.space {
            self.focks.remove(0);
            self.errors.remove(0);
        }
        self.focks.push(fock.to_vec());
        self.errors.push(error);
        let m = self.focks.len();
        let dim = m + 1;
        let mut a = vec![0.0; dim * dim];
        for i in 0..m {
            for j in 0..m {
                let mut acc = 0.0;
                for (ei, ej) in self.errors[i].iter().zip(&self.errors[j]) {
                    for (x, y) in ei.as_slice().iter().zip(ej.as_slice()) {
                        acc += x.re * y.re + x.im * y.im;
                    }
                }
                a[i * dim + j] = acc;
            }
            a[i * dim + m] = -1.0;
            a[m * dim + i] = -1.0;
        }
        let mut b = vec![0.0; dim];
        b[m] = -1.0;
        let Some(weights) = solve_real(a, b) else {
            return fock.to_vec();
        };
        let mut out: Vec<CMatrix> = fock
            .iter()
            .map(|f| CMatrix::zeros(f.rows(), f.cols()))
            .collect();
        for (stored, &weight) in self.focks.iter().zip(&weights) {
            for (target, source) in out.iter_mut().zip(stored) {
                *target = target.add_scaled(weight, source);
            }
        }
        out
    }
}

/// Stages one to four in order: lattice sums, fit, self-consistent cycle.
///
/// # Errors
/// As [`attempt`], and [`QError::ScfNoConvergence`] when the cycle ends above
/// [`Settings::convergence`]; [`attempt`] returns that state with its history.
pub fn run(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    settings: &Settings,
) -> Result<RhfResult> {
    let result = attempt(ctx, cell, kpoints, settings)?;
    if result.converged {
        Ok(result)
    } else {
        Err(QError::ScfNoConvergence {
            iterations: settings.max_iterations,
            residual: result.residual,
            threshold: settings.convergence,
            stage: "gbloch/rhf".into(),
        })
    }
}

/// [`run`] that returns an unconverged state, flagged, with its history.
///
/// # Errors
/// Propagates the refusals of [`overlap::run`], [`fitting::run`] and [`solve`].
pub fn attempt(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    settings: &Settings,
) -> Result<RhfResult> {
    let one_electron = overlap::run(ctx, cell, kpoints, settings)?;
    let fitted = fitting::run(ctx, cell, kpoints, &one_electron, settings)?;
    solve(ctx, cell, kpoints, &one_electron, &fitted, settings)
}

/// Refuse lattice sums or a fit that belong to another cell or mesh.
pub(crate) fn check_inputs(
    cell: &Cell<'_>,
    kpoints: &KPoints,
    one_electron: &OneElectron,
    fitted: &Fitted,
) -> Result<()> {
    let (nk, nbf) = (kpoints.len(), cell.basis().n_functions());
    let s = &one_electron.overlap;
    if s.len() != nk
        || s.iter().any(|m| m.rows() != nbf)
        || fitted.nuclear.len() != nk
        || fitted.functions() != nbf
    {
        return Err(QError::InvalidInput {
            field: "gbloch.rhf.inputs".into(),
            message: "the lattice sums or the fit are not those of this cell and mesh".into(),
        });
    }
    Ok(())
}

/// One Fock build: `F(k)` and the energy terms at the densities `P(k)`.
/// With `factors` of those densities ([`factor`]) the exchange is contracted
/// with them, otherwise with the densities.
#[allow(clippy::too_many_arguments)] // The pieces of one build, each read once.
fn fock_build(
    ctx: &Ctx,
    kpoints: &KPoints,
    one_electron: &OneElectron,
    fitted: &Fitted,
    core: &[CMatrix],
    xi: f64,
    extra: &Extra<'_>,
    densities: &[CMatrix],
    factors: Option<&[CMatrix]>,
) -> Result<Build> {
    let nk = kpoints.len();
    let weight = 1.0 / nk as f64;
    let s = &one_electron.overlap;
    let j = coulomb(fitted, densities)?;
    let k = if extra.exchange == 0.0 {
        None
    } else {
        Some(match factors {
            Some(factors) => {
                exchange_from_orbitals(ctx, fitted, kpoints, s, densities, factors, xi)?
            }
            None => exchange(ctx, fitted, kpoints, s, densities, xi)?,
        })
    };
    let added = match extra.term {
        Some(term) => Some(term(ctx, densities)?),
        None => None,
    };
    if added.as_ref().is_some_and(|a| a.1.len() != nk) {
        return Err(QError::Internal {
            location: "gbloch::rhf::fock_build".into(),
            message: "the added term returned another number of matrices than k-points".into(),
        });
    }
    let mut out = Build {
        fock: Vec::with_capacity(nk),
        kinetic: 0.0,
        attraction: 0.0,
        coulomb: 0.0,
        exchange: 0.0,
        added: added.as_ref().map_or(0.0, |a| a.0),
    };
    for n in 0..nk {
        let p = &densities[n];
        out.kinetic += weight * p.trace_product(&one_electron.kinetic[n]);
        out.attraction += weight * p.trace_product(&fitted.nuclear[n]);
        out.coulomb += 0.5 * weight * p.trace_product(&j[n]);
        let mut fock = core[n].add_scaled(1.0, &j[n]);
        if let Some(k) = &k {
            out.exchange -= 0.25 * extra.exchange * weight * p.trace_product(&k[n]);
            fock = fock.add_scaled(-0.5 * extra.exchange, &k[n]);
        }
        if let Some((_, matrices)) = &added {
            fock = fock.add_scaled(1.0, &matrices[n]);
        }
        out.fock.push(fock);
    }
    Ok(out)
}

/// The terms of the energy per cell at given densities, in Hartree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Energies {
    /// The sum of the terms below.
    pub total: f64,
    /// Kinetic energy.
    pub kinetic: f64,
    /// Electron–nucleus attraction.
    pub nuclear_attraction: f64,
    /// Hartree energy.
    pub coulomb: f64,
    /// Exact exchange with its Madelung term, times the fraction kept.
    pub exchange: f64,
    /// The term a Kohn–Sham functional adds; zero in Hartree–Fock.
    pub added: f64,
    /// Ewald energy of the nuclei in a uniform background.
    pub nuclear_repulsion: f64,
}

/// The energy functional of the cycle at densities that need not be its own:
/// one Fock build, no diagonalisation.
pub(crate) fn evaluate(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    one_electron: &OneElectron,
    fitted: &Fitted,
    extra: &Extra<'_>,
    densities: &[CMatrix],
) -> Result<Energies> {
    let ctx = ctx.child(extra.stage);
    check_inputs(cell, kpoints, one_electron, fitted)?;
    check_pairs(fitted, extra.exchange)?;
    let (nk, nbf) = (kpoints.len(), cell.basis().n_functions());
    if densities.len() != nk || densities.iter().any(|p| p.rows() != nbf || p.cols() != nbf) {
        return Err(QError::InvalidInput {
            field: "gbloch.rhf.density".into(),
            message: "needs one density matrix per k-point over the basis of the cell".into(),
        });
    }
    let (nuclear_repulsion, _) = nuclear_repulsion(&ctx, cell)?;
    let xi = madelung(&ctx, kpoints.supercell())?;
    let core: Vec<CMatrix> = (0..nk)
        .map(|k| one_electron.kinetic[k].add_scaled(1.0, &fitted.nuclear[k]))
        .collect();
    let b = fock_build(
        &ctx,
        kpoints,
        one_electron,
        fitted,
        &core,
        xi,
        extra,
        densities,
        None,
    )?;
    Ok(Energies {
        total: b.kinetic + b.attraction + b.coulomb + b.exchange + b.added + nuclear_repulsion,
        kinetic: b.kinetic,
        nuclear_attraction: b.attraction,
        coulomb: b.coulomb,
        exchange: b.exchange,
        added: b.added,
        nuclear_repulsion,
    })
}

/// The Hartree–Fock energy functional at densities `P(k)` that need not be
/// self-consistent: one Fock build, no diagonalisation.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for lattice sums, a fit or densities of
/// another cell or mesh or a fit without the off-diagonal k-pairs
/// ([`fitting::Pairs::Diagonal`]), and propagates Ewald, memory and
/// cancellation failures.
pub fn energies(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    one_electron: &OneElectron,
    fitted: &Fitted,
    densities: &[CMatrix],
) -> Result<Energies> {
    let extra = Extra {
        exchange: 1.0,
        term: None,
        stage: "gbloch/rhf",
    };
    evaluate(ctx, cell, kpoints, one_electron, fitted, &extra, densities)
}

/// The self-consistent cycle on lattice sums and fitted tensors already built.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for settings out of range, lattice sums or
/// a fit of another cell or mesh, a fit without the off-diagonal k-pairs
/// ([`fitting::Pairs::Diagonal`]), or fewer retained functions than occupied
/// bands at some k-point,
/// [`QError::Unsupported`] for a converged state whose gap is below
/// [`Settings::minimum_gap`] or an odd electron count, both with fixed
/// occupations, and propagates the refusals of
/// [`crate::occupations::fill`] and Ewald, eigensolver, memory and
/// cancellation failures.
pub fn solve(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    one_electron: &OneElectron,
    fitted: &Fitted,
    settings: &Settings,
) -> Result<RhfResult> {
    let extra = Extra {
        exchange: 1.0,
        term: None,
        stage: "gbloch/rhf",
    };
    cycle(ctx, cell, kpoints, one_electron, fitted, settings, &extra).map(|(state, _)| state)
}

/// The cycle of [`solve`] with a fraction of the exchange and a further term:
/// the state, whose total energy includes the term, and the term's energy.
///
/// With all of the exchange and no term every operation is the one [`solve`]
/// has always made, in the same order.
#[allow(clippy::too_many_lines)] // One cycle read top to bottom: guess, build, test, extrapolate.
pub(crate) fn cycle(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    one_electron: &OneElectron,
    fitted: &Fitted,
    settings: &Settings,
    extra: &Extra<'_>,
) -> Result<(RhfResult, f64)> {
    settings.validate()?;
    let ctx = ctx.child(extra.stage);
    let nk = kpoints.len();
    let scheme = settings.occupations;
    let count = cell.electrons() as f64;
    if scheme == Occupations::Fixed && !cell.electrons().is_multiple_of(2) {
        return Err(QError::Unsupported {
            what: format!(
                "{} electrons per cell with fixed restricted occupations",
                cell.electrons()
            ),
            hint: Some(
                "an odd count is an open shell or a metal: use the unrestricted cycle or \
                 smeared occupations"
                    .into(),
            ),
        });
    }
    let occupied = cell.electrons() / 2;
    let (s, x) = (&one_electron.overlap, &one_electron.orthogonalizer);
    check_inputs(cell, kpoints, one_electron, fitted)?;
    check_pairs(fitted, extra.exchange)?;
    if x.iter().any(|m| m.cols() < occupied) {
        return Err(QError::InvalidInput {
            field: "gbloch.rhf.basis".into(),
            message: format!(
                "fewer independent Bloch functions than the {occupied} occupied bands"
            ),
        });
    }
    let (nuclear_energy, nuclear_bound) = nuclear_repulsion(&ctx, cell)?;
    let xi = madelung(&ctx, kpoints.supercell())?;
    let core: Vec<CMatrix> = (0..nk)
        .map(|k| one_electron.kinetic[k].add_scaled(1.0, &fitted.nuclear[k]))
        .collect();
    let weight = 1.0 / nk as f64;
    let build = |densities: &[CMatrix], factors: Option<&[CMatrix]>| -> Result<Build> {
        fock_build(
            &ctx,
            kpoints,
            one_electron,
            fitted,
            &core,
            xi,
            extra,
            densities,
            factors,
        )
    };
    // The exchange is contracted with the orbitals only when asked and built.
    let orbital_exchange =
        settings.exchange_contraction == ExchangeContraction::Orbitals && extra.exchange != 0.0;
    // The densities of the bands at every k-point, filled as the scheme says.
    // With them, the factors of those densities for the orbital contraction
    // of the exchange, or none where the occupations do not allow one.
    let fill = |energies: &[Vec<f64>], coefficients: &[CMatrix]| -> Result<Filled> {
        if scheme == Occupations::Fixed {
            return Ok((
                coefficients.iter().map(|c| density(c, occupied)).collect(),
                None,
                orbital_exchange
                    .then(|| fixed_factors(coefficients, occupied, 2.0))
                    .flatten(),
            ));
        }
        let filling = occupations::fill(scheme, &[energies], 2, count)?;
        let densities = coefficients
            .iter()
            .zip(&filling.occupations[0])
            .map(|(c, f)| weighted_density(c, f, 2.0))
            .collect();
        let factors = orbital_exchange
            .then(|| factors(coefficients, &filling.occupations[0], 2.0))
            .flatten();
        Ok((densities, Some(filling), factors))
    };

    let mut energies = Vec::with_capacity(nk);
    let mut coefficients = Vec::with_capacity(nk);
    for n in 0..nk {
        let (e, c) = diagonalize(&ctx, &core[n], &x[n])?;
        energies.push(e);
        coefficients.push(c);
    }
    let (mut densities, mut filling, mut weights) = fill(&energies, &coefficients)?;
    let mut diis = Diis::new(settings.diis_space);
    let mut history = Vec::new();
    let mut converged = false;
    let mut last = build(&densities, weights.as_deref())?;
    for iteration in 1..=settings.max_iterations {
        ctx.check_cancelled()?;
        let total = last.kinetic
            + last.attraction
            + last.coulomb
            + last.exchange
            + last.added
            + nuclear_energy;
        let mut residual = 0.0_f64;
        let mut errors = Vec::with_capacity(nk);
        for n in 0..nk {
            let fps = last.fock[n].matmul(&densities[n]).matmul(&s[n]);
            let commutator = fps.add_scaled(-1.0, &fps.adjoint());
            let error = x[n].adjoint().matmul(&commutator).matmul(&x[n]);
            residual = residual.max(error.max_abs());
            errors.push(error);
        }
        history.push(Iteration {
            energy: total,
            residual,
        });
        ctx.progress(Some(u64::from(iteration)), Some(total), None);
        if residual < settings.convergence {
            converged = true;
        }
        if converged || iteration == settings.max_iterations {
            // Bands of the Fock matrix that belongs to the reported density.
            for n in 0..nk {
                let (e, c) = diagonalize(&ctx, &last.fock[n], &x[n])?;
                energies[n] = e;
                coefficients[n] = c;
            }
            break;
        }
        let extrapolated = diis.extrapolate(&last.fock, errors);
        for n in 0..nk {
            let (e, c) = diagonalize(&ctx, &extrapolated[n], &x[n])?;
            energies[n] = e;
            coefficients[n] = c;
        }
        (densities, filling, weights) = fill(&energies, &coefficients)?;
        last = build(&densities, weights.as_deref())?;
    }

    let gap = match &filling {
        None => band_gap(&energies, occupied),
        Some(filling) => fermi_gap(&energies, filling.fermi_level),
    };
    if converged && filling.is_none() && gap < settings.minimum_gap {
        return Err(QError::Unsupported {
            what: format!(
                "a metallic or nearly gapless state (gap {gap:.3e} Hartree) with fixed occupations"
            ),
            hint: Some("use smearing (Settings::occupations) for a metal or a small gap".into()),
        });
    }
    let electrons = (0..nk)
        .map(|n| weight * densities[n].trace_product(&s[n]))
        .sum();
    let residual = history.last().map_or(f64::INFINITY, |h| h.residual);
    let added = last.added;
    let energy_total =
        last.kinetic + last.attraction + last.coulomb + last.exchange + last.added + nuclear_energy;
    // The lattice sums of the fit, to first order at the reported density.
    let fit_bound = fitted.energy_bound(
        &ctx,
        kpoints,
        &densities,
        &[(0.25 * extra.exchange, densities.as_slice())],
    )?;
    let state = RhfResult {
        converged,
        energy_total,
        energy_kinetic: last.kinetic,
        energy_nuclear_attraction: last.attraction,
        energy_coulomb: last.coulomb,
        energy_exchange: last.exchange,
        energy_nuclear_repulsion: nuclear_energy,
        nuclear_repulsion_bound: nuclear_bound,
        madelung: xi,
        orbital_energies: energies,
        coefficients,
        density: densities,
        fock: last.fock,
        occupied,
        electrons,
        gap,
        smearing: filling
            .as_ref()
            .map(|f| Smeared::new(scheme, &[f], energy_total)),
        overlap_dropped: one_electron.dropped.clone(),
        auxiliary_retained: fitted.rank.clone(),
        auxiliary_functions: fitted.auxiliary_functions,
        history,
        residual,
        energy_estimate: count
            * (one_electron.kinetic_tail + 2.0 * count * one_electron.overlap_tail)
            + fitting::ENERGY_BOUND_SAFETY * fit_bound.total(),
    };
    Ok((state, added))
}

/// Lowest band of index `occupied` minus highest band of index
/// `occupied − 1` over the mesh; infinite when either does not exist.
pub(crate) fn band_gap(energies: &[Vec<f64>], occupied: usize) -> f64 {
    let homo = energies
        .iter()
        .filter_map(|e| occupied.checked_sub(1).and_then(|i| e.get(i)))
        .fold(f64::NEG_INFINITY, |m, &v| m.max(v));
    let lumo = energies
        .iter()
        .filter_map(|e| e.get(occupied))
        .fold(f64::INFINITY, |m, &v| m.min(v));
    lumo - homo
}

/// Lowest band above `mu` minus highest band at or below it, over the mesh.
pub(crate) fn fermi_gap(energies: &[Vec<f64>], mu: f64) -> f64 {
    let below = energies
        .iter()
        .flatten()
        .filter(|&&e| e <= mu)
        .fold(f64::NEG_INFINITY, |m, &v| m.max(v));
    let above = energies
        .iter()
        .flatten()
        .filter(|&&e| e > mu)
        .fold(f64::INFINITY, |m, &v| m.min(v));
    above - below
}
