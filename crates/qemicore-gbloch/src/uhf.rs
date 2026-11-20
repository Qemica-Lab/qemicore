//! Unrestricted Hartree–Fock over a k-mesh: collinear spin, one set of
//! Bloch bands per spin channel.
//!
//! # The equations
//!
//! With `P_σ(k) = Σ_i f_σi(k) C_σi(k) C_σi†(k)`, no factor of two, the total
//! `P = P_α + P_β`, and `K[D]` the exchange matrix of [`crate::rhf`] built
//! from a matrix `D` (the fitted part and the Madelung term `ξ S D S`), all
//! per unit cell:
//!
//! ```text
//! F_σ(k) = T(k) + V(k) + J[P](k) − K[P_σ](k)
//! E      = (1/N_k) Σ_k Re tr{P (T + V + ½J)} − ½ (1/N_k) Σ_k Σ_σ Re tr{P_σ K[P_σ]} + E_nn
//! ```
//!
//! `K` is linear, so `K[P_σ] = ½ K[2P_σ]` and at `P_α = P_β = P/2` both Fock
//! matrices are the restricted one and the energy is the restricted energy:
//! a closed-shell state run through this cycle is the state of
//! [`crate::rhf`], which the test suite checks. The Madelung term gives
//! `−½ ξ (1/N_k) Σ_k Σ_σ Re tr(P_σ S P_σ S)` per cell, `−ξ N_el/2` for integer
//! occupations, as in the restricted cycle: the probe charge is an electron
//! of either spin interacting with its own exchange hole, and only electrons
//! of one spin share a hole.
//!
//! # The occupations
//!
//! [`Spin::unpaired`] is `N_α − N_β` per cell. With fixed occupations the
//! lowest `N_α` and `N_β` bands of each channel are filled at every k-point,
//! and a converged channel whose own gap is below [`Settings::minimum_gap`]
//! is refused (the gap between a filled band of one channel and an empty band
//! of the other is not tested: the moment is held, not minimised). With
//! smearing, a fixed moment fills each channel to its own count with its own
//! Fermi level, and a free moment fills both channels to `N_el` with one
//! level, so the moment is whatever minimises the free energy.
//!
//! # The start
//!
//! Both channels start from the core Hamiltonian, filled to `N_α` and `N_β`
//! even when the moment is free: two identical channels stay identical
//! under the cycle, so a free moment from an unpolarised start would never
//! polarise. A start with `N_α = N_β` gives the restricted state.
//!
//! That start breaks the symmetry between the channels, not between atoms
//! of one cell, so an antiferromagnet, which needs both, is reached from a
//! start with site moments instead ([`run_from`]): one moment `m_A` per
//! atom of the reference cell, summing to the moment of the cell. With `P`
//! the total density of the core start and `Q_A(k)` its block on the
//! functions of atom `A` (zero elsewhere), scaled so that
//! `(1/N_k) Σ_k Re tr[Q_A(k) S(k)] = 1`,
//!
//! ```text
//! P_α = ½ P + ½ Σ_A m_A Q_A,    P_β = ½ P − ½ Σ_A m_A Q_A
//! ```
//!
//! so the start holds `½(N_el ± Σ_A m_A)` electrons in each channel and
//! moment `m_A` in the site block of atom `A` and its images. `Q_A` is the
//! diagonal block of a positive semidefinite matrix, so it is one too. The
//! start is only the density of the first Fock build: from the second on
//! the bands of each channel are filled as the occupations say, and the
//! state the cycle converges to is whatever stationary state that start
//! leads to, reported with its site moments so that the caller can see
//! whether the moments survived.
//!
//! One Pulay extrapolation acts on both channels and every k-block at once.
//!
//! # Spin contamination
//!
//! A determinant of Bloch orbitals on the `N_k`-point mesh is a determinant
//! of the Born–von Kármán crystal of `N_k` cells, whose `⟨S²⟩` is the closed
//! form of the molecular code, `S_z(S_z + 1) + N_β − Σ_ij |⟨i_α|j_β⟩|²`.
//! Orbitals at different k-points are orthogonal, so the overlap sum is a
//! sum over k-points of `tr[P_α(k) S(k) P_β(k) S(k)]`, and per cell
//!
//! ```text
//! δ = N_β − (1/N_k) Σ_k Re tr[P_α(k) S(k) P_β(k) S(k)]
//! ⟨S²⟩ = S_z(S_z + 1) + N_k δ,    S_z = N_k (N_α − N_β)/2
//! ```
//!
//! `δ`, the contamination per cell, is intensive; `⟨S²⟩` is that of the
//! whole crystal, superextensive at a nonzero moment, and divided by `N_k`
//! only at zero moment does it give an intensive figure, `δ`. Both are
//! reported for fixed occupations only: with fractional occupations the
//! state is not one determinant.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use crate::cell::{Cell, KPoints};
use crate::fitting::{self, Fitted};
use crate::linalg::{C, CMatrix};
use crate::occupations::{self, Filling, Occupations, Smeared, weighted_density};
use crate::overlap::{self, OneElectron};
use crate::rhf::{
    Diis, Iteration, band_gap, check_inputs, check_pairs, coulomb, diagonalize, exchange,
    exchange_from_orbitals, factors, fermi_gap, fixed_factors, madelung, nuclear_repulsion,
};
use crate::settings::{ExchangeContraction, Settings};

/// The spin state of the cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Spin {
    /// `N_α − N_β` per cell. Held at every iteration with fixed occupations
    /// and with smearing when [`Spin::fixed_moment`] is set; otherwise the
    /// moment of the start only.
    pub unpaired: u32,
    /// Whether the moment is held. Fixed occupations hold it by
    /// construction and refuse a free one.
    pub fixed_moment: bool,
}

impl Spin {
    /// A moment of `unpaired` held throughout.
    #[must_use]
    pub fn fixed(unpaired: u32) -> Self {
        Self {
            unpaired,
            fixed_moment: true,
        }
    }

    /// A moment free to change under smearing, starting at `unpaired`.
    #[must_use]
    pub fn free(unpaired: u32) -> Self {
        Self {
            unpaired,
            fixed_moment: false,
        }
    }

    /// `(N_α, N_β)` per cell for `electrons` electrons.
    pub(crate) fn counts(self, electrons: usize, scheme: Occupations) -> Result<(usize, usize)> {
        let unpaired = self.unpaired as usize;
        if unpaired > electrons || !(electrons - unpaired).is_multiple_of(2) {
            return Err(QError::InvalidInput {
                field: "gbloch.uhf.unpaired".into(),
                message: format!(
                    "{unpaired} unpaired electrons are not possible with {electrons} electrons per cell"
                ),
            });
        }
        if !self.fixed_moment && scheme == Occupations::Fixed {
            return Err(QError::InvalidInput {
                field: "gbloch.uhf.fixed_moment".into(),
                message: "fixed occupations hold the moment; a free moment needs smearing".into(),
            });
        }
        let beta = (electrons - unpaired) / 2;
        if self.fixed_moment && scheme != Occupations::Fixed && beta == 0 {
            return Err(QError::Unsupported {
                what: "a fixed moment that leaves the beta channel empty, with smearing".into(),
                hint: Some(
                    "an empty channel has no Fermi level: use fixed occupations, which hold it \
                     empty exactly"
                        .into(),
                ),
            });
        }
        Ok((beta + unpaired, beta))
    }
}

/// The bands and matrices of one spin channel.
#[derive(Debug, Clone)]
pub struct Channel {
    /// Band energies at each k-point, ascending, in Hartree.
    pub orbital_energies: Vec<Vec<f64>>,
    /// Orbital coefficients at each k-point, in columns.
    pub coefficients: Vec<CMatrix>,
    /// `P_σ(k)`, without a factor of two.
    pub density: Vec<CMatrix>,
    /// `F_σ(k)` built from the densities of both channels, in Hartree.
    pub fock: Vec<CMatrix>,
    /// Bands occupied at every k-point with fixed occupations; `None` with
    /// smearing, whose occupations are in [`UhfResult::smearing`].
    pub occupied: Option<usize>,
    /// `(1/N_k) Σ_k Re tr[P_σ(k) S(k)]`: the electrons of this spin per cell.
    pub electrons: f64,
    /// Lowest empty band minus highest occupied band of this channel over
    /// the mesh, in Hartree; with smearing, about the channel's Fermi level.
    /// Infinite when the channel has no occupied or no empty band.
    pub gap: f64,
}

/// A k-point unrestricted Hartree–Fock state.
#[derive(Debug, Clone)]
pub struct UhfResult {
    /// Whether the residual met [`Settings::convergence`].
    pub converged: bool,
    /// Total energy per cell, in Hartree: the internal energy with smearing.
    pub energy_total: f64,
    /// Kinetic energy per cell.
    pub energy_kinetic: f64,
    /// Electron–nucleus attraction per cell.
    pub energy_nuclear_attraction: f64,
    /// Hartree energy per cell.
    pub energy_coulomb: f64,
    /// Exchange energy per cell, including the Madelung term, times the
    /// fraction kept.
    pub energy_exchange: f64,
    /// Ewald energy of the nuclei in a uniform background, per cell.
    pub energy_nuclear_repulsion: f64,
    /// Rigorous bound on the Ewald truncation of the nuclear energy, if supplied.
    pub nuclear_repulsion_bound: Option<f64>,
    /// Madelung constant `ξ` of the supercell the mesh folds to, in Hartree.
    pub madelung: f64,
    /// The spin-up channel.
    pub alpha: Channel,
    /// The spin-down channel.
    pub beta: Channel,
    /// Electrons per cell the two densities hold.
    pub electrons: f64,
    /// `N_α − N_β` per cell the densities hold, in Bohr magnetons.
    pub moment: f64,
    /// Mulliken spin population of each atom of the reference cell,
    /// `(1/N_k) Σ_k Re Σ_{μ∈A} [(P_α − P_β)(k) S(k)]_μμ`, in Bohr magnetons:
    /// the site moments, which sum to [`UhfResult::moment`].
    pub site_moments: Vec<f64>,
    /// The spin contamination per cell `δ` (see the module documentation);
    /// `None` with smearing.
    pub spin_contamination: Option<f64>,
    /// `⟨S²⟩` of the Born–von Kármán crystal of `N_k` cells; `None` with
    /// smearing.
    pub s_squared: Option<f64>,
    /// The occupations (`[α, β]`), the Fermi levels, the entropy and the
    /// free energy of a smeared state; `None` with fixed occupations.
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
    /// cell, in Hartree: the estimate of [`crate::rhf::RhfResult`].
    pub energy_estimate: f64,
}

/// A spin-resolved energy per cell and its matrices `(V_α(k), V_β(k))` at
/// the densities `(P_α(k), P_β(k))`.
pub(crate) type SpinTerm<'a> =
    &'a dyn Fn(&Ctx, &[CMatrix], &[CMatrix]) -> Result<(f64, Vec<CMatrix>, Vec<CMatrix>)>;

/// What an unrestricted Kohn–Sham cycle changes in this one.
pub(crate) struct SpinExtra<'a> {
    /// Fraction of the exchange matrices the Fock matrices keep. At zero
    /// the exchange is not built.
    pub(crate) exchange: f64,
    /// A further term of the energy functional, with its matrices.
    pub(crate) term: Option<SpinTerm<'a>>,
    /// Name of the stage in progress reports and in the convergence error.
    pub(crate) stage: &'static str,
}

/// One Fock build of both channels.
struct Build {
    alpha: Vec<CMatrix>,
    beta: Vec<CMatrix>,
    kinetic: f64,
    attraction: f64,
    coulomb: f64,
    exchange: f64,
    added: f64,
}

impl Build {
    fn total(&self, nuclear: f64) -> f64 {
        self.kinetic + self.attraction + self.coulomb + self.exchange + self.added + nuclear
    }
}

/// `Σ_i C_i C_i†` over the first `occupied` columns.
fn spin_density(coefficients: &CMatrix, occupied: usize) -> CMatrix {
    let n = coefficients.rows();
    let mut out = CMatrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            let mut acc = C::ZERO;
            for i in 0..occupied {
                acc += coefficients.get(mu, i) * coefficients.get(nu, i).conj();
            }
            out.set(mu, nu, acc);
        }
    }
    out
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
    spin: Spin,
) -> Result<UhfResult> {
    run_from(ctx, cell, kpoints, settings, spin, &[])
}

/// [`run`] from a start with site moments: `initial_moments[A]` for each
/// atom `A` of the reference cell, summing to [`Spin::unpaired`], or empty
/// for the core start (see the module documentation).
///
/// # Errors
/// As [`run`], and [`QError::InvalidInput`] for moments of another count
/// than the atoms, a moment that is not finite or exceeds its atom's
/// nuclear charge, and moments that do not sum to [`Spin::unpaired`].
pub fn run_from(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    settings: &Settings,
    spin: Spin,
    initial_moments: &[f64],
) -> Result<UhfResult> {
    let result = attempt_from(ctx, cell, kpoints, settings, spin, initial_moments)?;
    if result.converged {
        Ok(result)
    } else {
        Err(QError::ScfNoConvergence {
            iterations: settings.max_iterations,
            residual: result.residual,
            threshold: settings.convergence,
            stage: "gbloch/uhf".into(),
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
    spin: Spin,
) -> Result<UhfResult> {
    attempt_from(ctx, cell, kpoints, settings, spin, &[])
}

/// [`attempt`] from a start with site moments, as [`run_from`].
///
/// # Errors
/// As [`attempt`] and [`run_from`].
pub fn attempt_from(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    settings: &Settings,
    spin: Spin,
    initial_moments: &[f64],
) -> Result<UhfResult> {
    settings.validate()?;
    spin.counts(cell.electrons(), settings.occupations)?;
    check_moments(cell, spin, initial_moments)?;
    let one_electron = overlap::run(ctx, cell, kpoints, settings)?;
    let fitted = fitting::run(ctx, cell, kpoints, &one_electron, settings)?;
    solve_from(
        ctx,
        cell,
        kpoints,
        &one_electron,
        &fitted,
        settings,
        spin,
        initial_moments,
    )
}

/// The self-consistent cycle on lattice sums and fitted tensors already built.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for settings out of range, a spin state
/// the electron count does not allow, a free moment with fixed occupations,
/// lattice sums or a fit of another cell or mesh, a fit without the
/// off-diagonal k-pairs ([`fitting::Pairs::Diagonal`]), or fewer retained
/// functions than occupied bands of a channel; [`QError::Unsupported`] for a
/// converged channel whose gap is below [`Settings::minimum_gap`] with fixed
/// occupations and for a fixed moment that empties a channel under
/// smearing; and propagates Ewald, eigensolver, occupation, memory and
/// cancellation failures.
pub fn solve(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    one_electron: &OneElectron,
    fitted: &Fitted,
    settings: &Settings,
    spin: Spin,
) -> Result<UhfResult> {
    solve_from(
        ctx,
        cell,
        kpoints,
        one_electron,
        fitted,
        settings,
        spin,
        &[],
    )
}

/// [`solve`] from a start with site moments, as [`run_from`].
///
/// # Errors
/// As [`solve`] and [`run_from`].
#[allow(clippy::too_many_arguments)] // The pieces of solve and the start.
pub fn solve_from(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    one_electron: &OneElectron,
    fitted: &Fitted,
    settings: &Settings,
    spin: Spin,
    initial_moments: &[f64],
) -> Result<UhfResult> {
    let extra = SpinExtra {
        exchange: 1.0,
        term: None,
        stage: "gbloch/uhf",
    };
    cycle(
        ctx,
        cell,
        kpoints,
        one_electron,
        fitted,
        settings,
        spin,
        initial_moments,
        &extra,
    )
    .map(|(state, _)| state)
}

/// Refuse site moments that do not describe the cell and spin state.
pub(crate) fn check_moments(cell: &Cell<'_>, spin: Spin, moments: &[f64]) -> Result<()> {
    if moments.is_empty() {
        return Ok(());
    }
    let invalid = |message: String| QError::InvalidInput {
        field: "gbloch.uhf.initial_moments".into(),
        message,
    };
    let atoms = cell.atoms();
    if moments.len() != atoms.len() {
        return Err(invalid(format!(
            "{} moments for {} atoms per cell: give one per atom, or none",
            moments.len(),
            atoms.len()
        )));
    }
    for (index, (&m, atom)) in moments.iter().zip(atoms).enumerate() {
        if !(m.is_finite() && m.abs() <= f64::from(atom.z)) {
            return Err(invalid(format!(
                "the moment {m} of atom {index} is not finite or exceeds its nuclear charge {}",
                atom.z
            )));
        }
    }
    let sum: f64 = moments.iter().sum();
    if (sum - f64::from(spin.unpaired)).abs() > 1e-9 {
        return Err(invalid(format!(
            "the moments sum to {sum}, not to the {} unpaired electrons of the spin state",
            spin.unpaired
        )));
    }
    Ok(())
}

/// The basis functions of each atom of the reference cell, as index ranges.
fn atom_functions(cell: &Cell<'_>) -> Vec<Vec<usize>> {
    let basis = cell.basis();
    let mut out = vec![Vec::new(); cell.atoms().len()];
    for (shell, offset) in basis.shells.iter().zip(basis.shell_offsets()) {
        out[shell.atom].extend(offset..offset + shell.size());
    }
    out
}

/// The start of the module documentation: `½P ± ½ Σ_A m_A Q_A`.
fn polarised(
    cell: &Cell<'_>,
    s: &[CMatrix],
    alpha: &[CMatrix],
    beta: &[CMatrix],
    moments: &[f64],
) -> Result<(Vec<CMatrix>, Vec<CMatrix>)> {
    let nk = alpha.len();
    let weight = 1.0 / nk as f64;
    let total: Vec<CMatrix> = alpha
        .iter()
        .zip(beta)
        .map(|(a, b)| a.add_scaled(1.0, b))
        .collect();
    let n = total.first().map_or(0, CMatrix::rows);
    let mut spin: Vec<CMatrix> = (0..nk).map(|_| CMatrix::zeros(n, n)).collect();
    for (functions, &m) in atom_functions(cell).iter().zip(moments) {
        if m == 0.0 {
            continue;
        }
        let block = |k: usize| {
            let mut q = CMatrix::zeros(n, n);
            for &mu in functions {
                for &nu in functions {
                    q.set(mu, nu, total[k].get(mu, nu));
                }
            }
            q
        };
        let blocks: Vec<CMatrix> = (0..nk).map(block).collect();
        let electrons: f64 = (0..nk)
            .map(|k| weight * blocks[k].trace_product(&s[k]))
            .sum();
        if electrons.is_nan() || electrons <= 1e-8 {
            return Err(QError::InvalidInput {
                field: "gbloch.uhf.initial_moments".into(),
                message: format!(
                    "the core start puts {electrons:e} electrons on an atom given the moment {m}: \
                     there is no site density to polarise"
                ),
            });
        }
        for (k, q) in blocks.iter().enumerate() {
            spin[k] = spin[k].add_scaled(m / electrons, q);
        }
    }
    let half = |sign: f64| -> Vec<CMatrix> {
        total
            .iter()
            .zip(&spin)
            .map(|(p, d)| {
                CMatrix::zeros(n, n)
                    .add_scaled(0.5, p)
                    .add_scaled(0.5 * sign, d)
            })
            .collect()
    };
    Ok((half(1.0), half(-1.0)))
}

/// Mulliken spin population of each atom.
fn site_moments(cell: &Cell<'_>, s: &[CMatrix], alpha: &[CMatrix], beta: &[CMatrix]) -> Vec<f64> {
    let nk = alpha.len();
    let weight = 1.0 / nk as f64;
    atom_functions(cell)
        .iter()
        .map(|functions| {
            let mut sum = 0.0;
            for k in 0..nk {
                let ps = alpha[k].add_scaled(-1.0, &beta[k]).matmul(&s[k]);
                for &mu in functions {
                    sum += weight * ps.get(mu, mu).re;
                }
            }
            sum
        })
        .collect()
}

/// `δ` per cell: `N_β − (1/N_k) Σ_k Re tr[P_α S P_β S]`.
fn contamination(s: &[CMatrix], alpha: &[CMatrix], beta: &[CMatrix]) -> f64 {
    let nk = alpha.len();
    let weight = 1.0 / nk as f64;
    (0..nk)
        .map(|k| {
            let pas = alpha[k].matmul(&s[k]);
            let pbs = beta[k].matmul(&s[k]);
            weight * (beta[k].trace_product(&s[k]) - pas.trace_product(&pbs))
        })
        .sum()
}

/// One Fock build of both channels at the densities `(P_α, P_β)`. With
/// `factors` of both ([`crate::rhf::factor`]) the exchange is contracted
/// with them, otherwise with the densities.
#[allow(clippy::too_many_arguments)] // The pieces of one build, each read once.
fn fock_build(
    ctx: &Ctx,
    kpoints: &KPoints,
    one_electron: &OneElectron,
    fitted: &Fitted,
    core: &[CMatrix],
    xi: f64,
    extra: &SpinExtra<'_>,
    alpha: &[CMatrix],
    beta: &[CMatrix],
    factors: Option<&(Vec<CMatrix>, Vec<CMatrix>)>,
) -> Result<Build> {
    let nk = kpoints.len();
    let weight = 1.0 / nk as f64;
    let s = &one_electron.overlap;
    let total: Vec<CMatrix> = alpha
        .iter()
        .zip(beta)
        .map(|(a, b)| a.add_scaled(1.0, b))
        .collect();
    let j = coulomb(fitted, &total)?;
    let k = if extra.exchange == 0.0 {
        None
    } else {
        Some(match factors {
            Some((wa, wb)) => (
                exchange_from_orbitals(ctx, fitted, kpoints, s, alpha, wa, xi)?,
                exchange_from_orbitals(ctx, fitted, kpoints, s, beta, wb, xi)?,
            ),
            None => (
                exchange(ctx, fitted, kpoints, s, alpha, xi)?,
                exchange(ctx, fitted, kpoints, s, beta, xi)?,
            ),
        })
    };
    let added = match extra.term {
        Some(term) => Some(term(ctx, alpha, beta)?),
        None => None,
    };
    if added
        .as_ref()
        .is_some_and(|a| a.1.len() != nk || a.2.len() != nk)
    {
        return Err(QError::Internal {
            location: "gbloch::uhf::fock_build".into(),
            message: "the added term returned another number of matrices than k-points".into(),
        });
    }
    let mut out = Build {
        alpha: Vec::with_capacity(nk),
        beta: Vec::with_capacity(nk),
        kinetic: 0.0,
        attraction: 0.0,
        coulomb: 0.0,
        exchange: 0.0,
        added: added.as_ref().map_or(0.0, |a| a.0),
    };
    for n in 0..nk {
        let p = &total[n];
        out.kinetic += weight * p.trace_product(&one_electron.kinetic[n]);
        out.attraction += weight * p.trace_product(&fitted.nuclear[n]);
        out.coulomb += 0.5 * weight * p.trace_product(&j[n]);
        let shared = core[n].add_scaled(1.0, &j[n]);
        let (mut fa, mut fb) = (shared.clone(), shared);
        if let Some((ka, kb)) = &k {
            out.exchange -= 0.5 * extra.exchange * weight * alpha[n].trace_product(&ka[n]);
            out.exchange -= 0.5 * extra.exchange * weight * beta[n].trace_product(&kb[n]);
            fa = fa.add_scaled(-extra.exchange, &ka[n]);
            fb = fb.add_scaled(-extra.exchange, &kb[n]);
        }
        if let Some((_, va, vb)) = &added {
            fa = fa.add_scaled(1.0, &va[n]);
            fb = fb.add_scaled(1.0, &vb[n]);
        }
        out.alpha.push(fa);
        out.beta.push(fb);
    }
    Ok(out)
}

/// Bands of one channel: energies and coefficients at every k-point.
type Bands = (Vec<Vec<f64>>, Vec<CMatrix>);

/// The densities of both channels and the fillings that made them.
struct Filled {
    alpha: Vec<CMatrix>,
    beta: Vec<CMatrix>,
    /// One filling shared by both channels, or one per channel.
    fillings: Vec<Filling>,
    /// Factors of both densities for the orbital contraction of the
    /// exchange; `None` when it is not asked for or the occupations do not
    /// allow one.
    factors: Option<(Vec<CMatrix>, Vec<CMatrix>)>,
}

/// Fill the bands of both channels: fixed, at a held moment (one level per
/// channel) or at a free one (one level for both). With `orbitals`, the
/// factors of the densities are kept beside them.
fn fill(
    scheme: Occupations,
    free: bool,
    counts: (usize, usize),
    alpha: &Bands,
    beta: &Bands,
    orbitals: bool,
) -> Result<Filled> {
    let weights = |a: &[Vec<f64>], b: &[Vec<f64>]| -> Option<(Vec<CMatrix>, Vec<CMatrix>)> {
        if !orbitals {
            return None;
        }
        factors(&alpha.1, a, 1.0).zip(factors(&beta.1, b, 1.0))
    };
    let densities = |bands: &Bands, occupations: &[Vec<f64>]| -> Vec<CMatrix> {
        bands
            .1
            .iter()
            .zip(occupations)
            .map(|(c, f)| weighted_density(c, f, 1.0))
            .collect()
    };
    if scheme == Occupations::Fixed {
        return Ok(Filled {
            alpha: alpha.1.iter().map(|c| spin_density(c, counts.0)).collect(),
            beta: beta.1.iter().map(|c| spin_density(c, counts.1)).collect(),
            fillings: Vec::new(),
            factors: orbitals
                .then(|| {
                    fixed_factors(&alpha.1, counts.0, 1.0)
                        .zip(fixed_factors(&beta.1, counts.1, 1.0))
                })
                .flatten(),
        });
    }
    if free {
        let both = occupations::fill(
            scheme,
            &[&alpha.0, &beta.0],
            1,
            (counts.0 + counts.1) as f64,
        )?;
        return Ok(Filled {
            alpha: densities(alpha, &both.occupations[0]),
            beta: densities(beta, &both.occupations[1]),
            factors: weights(&both.occupations[0], &both.occupations[1]),
            fillings: vec![both],
        });
    }
    let a = occupations::fill(scheme, &[&alpha.0], 1, counts.0 as f64)?;
    let b = occupations::fill(scheme, &[&beta.0], 1, counts.1 as f64)?;
    Ok(Filled {
        alpha: densities(alpha, &a.occupations[0]),
        beta: densities(beta, &b.occupations[0]),
        factors: weights(&a.occupations[0], &b.occupations[0]),
        fillings: vec![a, b],
    })
}

/// `X†(F P S − S P F)X` of every k-block of one channel, and its largest
/// element.
fn residuals(
    fock: &[CMatrix],
    densities: &[CMatrix],
    s: &[CMatrix],
    x: &[CMatrix],
) -> (Vec<CMatrix>, f64) {
    let mut worst = 0.0_f64;
    let errors = (0..fock.len())
        .map(|n| {
            let fps = fock[n].matmul(&densities[n]).matmul(&s[n]);
            let commutator = fps.add_scaled(-1.0, &fps.adjoint());
            let error = x[n].adjoint().matmul(&commutator).matmul(&x[n]);
            worst = worst.max(error.max_abs());
            error
        })
        .collect();
    (errors, worst)
}

fn diagonalize_all(ctx: &Ctx, fock: &[CMatrix], x: &[CMatrix]) -> Result<Bands> {
    let mut energies = Vec::with_capacity(fock.len());
    let mut coefficients = Vec::with_capacity(fock.len());
    for (f, x) in fock.iter().zip(x) {
        let (e, c) = diagonalize(ctx, f, x)?;
        energies.push(e);
        coefficients.push(c);
    }
    Ok((energies, coefficients))
}

/// The cycle of [`solve`] with a fraction of the exchange and a further
/// spin-resolved term: the state, whose total energy includes the term, and
/// the term's energy.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)] // One cycle read top to bottom.
pub(crate) fn cycle(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    one_electron: &OneElectron,
    fitted: &Fitted,
    settings: &Settings,
    spin: Spin,
    initial_moments: &[f64],
    extra: &SpinExtra<'_>,
) -> Result<(UhfResult, f64)> {
    settings.validate()?;
    let ctx = ctx.child(extra.stage);
    let nk = kpoints.len();
    let scheme = settings.occupations;
    let counts = spin.counts(cell.electrons(), scheme)?;
    check_moments(cell, spin, initial_moments)?;
    let free = !spin.fixed_moment;
    let (s, x) = (&one_electron.overlap, &one_electron.orthogonalizer);
    check_inputs(cell, kpoints, one_electron, fitted)?;
    check_pairs(fitted, extra.exchange)?;
    if x.iter().any(|m| m.cols() < counts.0) {
        return Err(QError::InvalidInput {
            field: "gbloch.uhf.basis".into(),
            message: format!(
                "fewer independent Bloch functions than the {} occupied alpha bands",
                counts.0
            ),
        });
    }
    let (nuclear_energy, nuclear_bound) = nuclear_repulsion(&ctx, cell)?;
    let xi = madelung(&ctx, kpoints.supercell())?;
    let core: Vec<CMatrix> = (0..nk)
        .map(|k| one_electron.kinetic[k].add_scaled(1.0, &fitted.nuclear[k]))
        .collect();
    let build = |filled: &Filled| -> Result<Build> {
        fock_build(
            &ctx,
            kpoints,
            one_electron,
            fitted,
            &core,
            xi,
            extra,
            &filled.alpha,
            &filled.beta,
            filled.factors.as_ref(),
        )
    };
    // The exchange is contracted with the orbitals only when asked and built.
    let orbitals =
        settings.exchange_contraction == ExchangeContraction::Orbitals && extra.exchange != 0.0;

    let start = diagonalize_all(&ctx, &core, x)?;
    // The start holds the stated moment even when it is free (see the
    // module documentation); a channel it leaves empty has no Fermi level,
    // so such a start is filled as fixed occupations.
    let start_scheme = if counts.1 > 0 {
        scheme
    } else {
        Occupations::Fixed
    };
    let mut filled = fill(start_scheme, false, counts, &start, &start, orbitals)?;
    if !initial_moments.is_empty() {
        (filled.alpha, filled.beta) =
            polarised(cell, s, &filled.alpha, &filled.beta, initial_moments)?;
        // These densities are not outer products of the start's orbitals.
        filled.factors = None;
    }
    let (mut bands_alpha, mut bands_beta) = (start.clone(), start);
    let mut diis = Diis::new(settings.diis_space);
    let mut history = Vec::new();
    let mut converged = false;
    let mut last = build(&filled)?;
    for iteration in 1..=settings.max_iterations {
        ctx.check_cancelled()?;
        let total = last.total(nuclear_energy);
        let (mut errors, worst_alpha) = residuals(&last.alpha, &filled.alpha, s, x);
        let (errors_beta, worst_beta) = residuals(&last.beta, &filled.beta, s, x);
        errors.extend(errors_beta);
        let residual = worst_alpha.max(worst_beta);
        history.push(Iteration {
            energy: total,
            residual,
        });
        ctx.progress(Some(u64::from(iteration)), Some(total), None);
        // A smeared run reports the filling of its own scheme, never that
        // of a fixed start.
        let filled_as_asked = scheme == Occupations::Fixed || !filled.fillings.is_empty();
        if residual < settings.convergence && filled_as_asked {
            converged = true;
        }
        if converged || iteration == settings.max_iterations {
            // Bands of the Fock matrices that belong to the reported densities.
            bands_alpha = diagonalize_all(&ctx, &last.alpha, x)?;
            bands_beta = diagonalize_all(&ctx, &last.beta, x)?;
            break;
        }
        let mut both = last.alpha.clone();
        both.extend(last.beta.iter().cloned());
        let extrapolated = diis.extrapolate(&both, errors);
        bands_alpha = diagonalize_all(&ctx, &extrapolated[..nk], x)?;
        bands_beta = diagonalize_all(&ctx, &extrapolated[nk..], x)?;
        filled = fill(scheme, free, counts, &bands_alpha, &bands_beta, orbitals)?;
        last = build(&filled)?;
    }

    let gaps = match filled.fillings.as_slice() {
        [] => (
            band_gap(&bands_alpha.0, counts.0),
            band_gap(&bands_beta.0, counts.1),
        ),
        [one] => (
            fermi_gap(&bands_alpha.0, one.fermi_level),
            fermi_gap(&bands_beta.0, one.fermi_level),
        ),
        [a, b, ..] => (
            fermi_gap(&bands_alpha.0, a.fermi_level),
            fermi_gap(&bands_beta.0, b.fermi_level),
        ),
    };
    if converged && scheme == Occupations::Fixed {
        for (name, gap) in [("alpha", gaps.0), ("beta", gaps.1)] {
            if gap < settings.minimum_gap {
                return Err(QError::Unsupported {
                    what: format!(
                        "a metallic or nearly gapless {name} channel (gap {gap:.3e} Hartree) with \
                         fixed occupations"
                    ),
                    hint: Some(
                        "use smearing (Settings::occupations) for a metal or a small gap".into(),
                    ),
                });
            }
        }
    }
    let weight = 1.0 / nk as f64;
    let count = |densities: &[CMatrix]| -> f64 {
        (0..nk)
            .map(|n| weight * densities[n].trace_product(&s[n]))
            .sum()
    };
    let (electrons_alpha, electrons_beta) = (count(&filled.alpha), count(&filled.beta));
    let residual = history.last().map_or(f64::INFINITY, |h| h.residual);
    let energy_total = last.total(nuclear_energy);
    let fixed = scheme == Occupations::Fixed;
    let electrons = cell.electrons() as f64;
    let fillings: Vec<&Filling> = filled.fillings.iter().collect();
    let smearing =
        (!fixed && !fillings.is_empty()).then(|| Smeared::new(scheme, &fillings, energy_total));
    let sites = site_moments(cell, s, &filled.alpha, &filled.beta);
    let (spin_contamination, s_squared) = if fixed {
        let delta = contamination(s, &filled.alpha, &filled.beta);
        let sz = 0.5 * nk as f64 * (counts.0 as f64 - counts.1 as f64);
        (Some(delta), Some(sz * (sz + 1.0) + nk as f64 * delta))
    } else {
        (None, None)
    };
    // The lattice sums of the fit, to first order at the reported densities.
    let both: Vec<CMatrix> = filled
        .alpha
        .iter()
        .zip(&filled.beta)
        .map(|(a, b)| a.add_scaled(1.0, b))
        .collect();
    let share = 0.5 * extra.exchange;
    let fit_bound = fitted.energy_bound(
        &ctx,
        kpoints,
        &both,
        &[
            (share, filled.alpha.as_slice()),
            (share, filled.beta.as_slice()),
        ],
    )?;
    let state = UhfResult {
        converged,
        energy_total,
        energy_kinetic: last.kinetic,
        energy_nuclear_attraction: last.attraction,
        energy_coulomb: last.coulomb,
        energy_exchange: last.exchange,
        energy_nuclear_repulsion: nuclear_energy,
        nuclear_repulsion_bound: nuclear_bound,
        madelung: xi,
        alpha: Channel {
            orbital_energies: bands_alpha.0,
            coefficients: bands_alpha.1,
            density: filled.alpha,
            fock: last.alpha,
            occupied: fixed.then_some(counts.0),
            electrons: electrons_alpha,
            gap: gaps.0,
        },
        beta: Channel {
            orbital_energies: bands_beta.0,
            coefficients: bands_beta.1,
            density: filled.beta,
            fock: last.beta,
            occupied: fixed.then_some(counts.1),
            electrons: electrons_beta,
            gap: gaps.1,
        },
        electrons: electrons_alpha + electrons_beta,
        moment: electrons_alpha - electrons_beta,
        site_moments: sites,
        spin_contamination,
        s_squared,
        smearing,
        overlap_dropped: one_electron.dropped.clone(),
        auxiliary_retained: fitted.rank.clone(),
        auxiliary_functions: fitted.auxiliary_functions,
        history,
        residual,
        energy_estimate: electrons
            * (one_electron.kinetic_tail + 2.0 * electrons * one_electron.overlap_tail)
            + crate::fitting::ENERGY_BOUND_SAFETY * fit_bound.total(),
    };
    Ok((state, last.added))
}
