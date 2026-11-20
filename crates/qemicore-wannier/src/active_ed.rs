//! Exact diagonalisation of an active space or of an Anderson impurity with
//! a discretised bath: the classical default behind both solver traits of
//! [`crate::solver`]: the impurity solver of
//! `qemicore_embed::dmft` (moved here from `qemicore_embed::impurity`, which
//! re-exports it, with its arithmetic unchanged) and of
//! `qemicore_wannier::dmft::run_with`, and the active-space solver of quantum
//! defect embedding.
//!
//! # The impurity model
//!
//! One interacting orbital `d` and `n_b` bath orbitals,
//!
//! ```text
//! H = ε_d n_d + U n_d↑ n_d↓ + Σ_l ε_l n_l + Σ_lσ V_l (d†_σ c_lσ + c†_lσ d_σ) ,
//! ```
//!
//! every level measured from the chemical potential, so `H` is the grand
//! Hamiltonian `H − μN` and its ground state is sought over all particle
//! numbers. The bath's effect on the impurity is the hybridisation
//! `Δ(z) = Σ_l V_l² / (z − ε_l)`. The same Hamiltonian is an
//! [`ActiveHamiltonian`] over `1 + n_b` orbitals — the impurity first, then
//! the bath in the order given — with the single two-electron integral
//! `(00|00) = U` ([`ImpurityModel::hamiltonian`]).
//!
//! # The impurity solver ([`run`])
//!
//! Zero temperature. For every sector `(N↑, N↓)` with `N↑ − N↓ ∈ {0, 1}` —
//! every spin multiplet has a member in one of them — the ground state is
//! found: by [`qemicore_corr::casci`] up to [`DENSE_SECTOR`] determinants,
//! and above that by a Lanczos iteration with full reorthogonalisation on the
//! sector's sparse Hamiltonian, built here from the same fermion strings.
//! The lowest sector is the ground state; sectors within
//! [`EdSettings::degeneracy_tolerance`] of it are averaged with equal weight.
//!
//! The impurity Green's function on the Matsubara axis is
//!
//! ```text
//! G_σ(iω) = ⟨0| d_σ [iω − (H − E₀)]⁻¹ d†_σ |0⟩ + ⟨0| d†_σ [iω + (H − E₀)]⁻¹ d_σ |0⟩ ,
//! ```
//!
//! each term a continued fraction whose coefficients are those of a Lanczos
//! iteration started from `d†_σ|0⟩` in the `(N+1)`-electron sector or from
//! `d_σ|0⟩` in the `(N−1)`-electron one (Haydock's recursion). The fraction
//! ends where the iteration breaks down — it is then the exact Lehmann sum —
//! or at [`EdSettings::continued_fraction_steps`], and the result says
//! which. What is returned is the spin average `½(G↑ + G↓)`, which is the
//! same for every member of a spin multiplet, so one member stands for the
//! multiplet; for a singlet (`⟨S²⟩` below [`SINGLET_TOLERANCE`]) the two
//! channels are equal and one is computed.
//!
//! The self-energy is Dyson's equation with the **discretised** bath,
//! `Σ(iω) = iω − ε_d − Δ(iω) − 1/G(iω)`: it vanishes identically without
//! interaction, whatever the bath.
//!
//! The Matsubara grid `ω_n = (2n + 1)π/β` is a grid and nothing else: `β` is
//! a fictitious inverse temperature that sets the spacing on which
//! zero-temperature functions are sampled.
//!
//! # The general solver ([`solve`])
//!
//! A [`Problem`] with any real one- and two-body integrals of the chemists'
//! symmetries, at zero temperature:
//!
//! - in a **fixed sector**, the sector's Slater–Condon matrix
//!   ([`qemicore_corr::sci::hamiltonian_matrix`]) is diagonalised densely up
//!   to [`qemicore_corr::casci::MAX_DETERMINANTS`] determinants, and the
//!   lowest [`Request::states`] are returned; above that the ground state
//!   alone, by the Lanczos iteration of the impurity solver. The ground
//!   manifold is every dense eigenvalue within the degeneracy tolerance;
//! - **grand-canonically**, the sector search of the impurity solver, the
//!   ground state only.
//!
//! On request it returns the spin-summed one-body density matrix and on-site
//! double occupancies averaged over the ground manifold, and the Green's
//! function `G_pp` of any orbital by the continued fractions above, on the
//! Matsubara axis or on the real axis at `z = ω + iη`. Its error terms are the
//! largest eigen-residual `‖Hψ − Eψ‖` of the states returned — by the
//! Weinstein bound a distance to an eigenvalue — and, with a Green's
//! function, whether every continued fraction was exhausted and its
//! zeroth-moment defect.
//!
//! # Finite temperature ([`thermal`])
//!
//! A problem at [`Temperature::Finite`] is solved by diagonalising every
//! sector of its ensemble densely — every `(N↑, N↓)` grand-canonically, the
//! one named otherwise — up to [`THERMAL_MAX_ORBITALS`] orbitals. With the
//! lowest level `E₀` and `p_n = e^{−β(E_n − E₀)}/Z`, the partition function,
//! the free (grand) energy `Ω = E₀ − ln Z/β`, the internal energy, the
//! entropy and `⟨N⟩` run over every state ([`Thermal`]); the one-body density
//! matrix, the double occupancies and the Green's function run over the
//! states whose probability reaches a cutoff ([`BOLTZMANN_CUTOFF`] through
//! the trait), without renormalising. The Green's function is the Lehmann sum
//!
//! ```text
//! G(z) = ½ Σ_σ Σ_n p_n Σ_m [ |⟨m|d†_σ|n⟩|² / (z − (E_m − E_n))
//!                          + |⟨m|d_σ|n⟩|² / (z + (E_m − E_n)) ] ,
//! ```
//!
//! over every eigenstate `m` of the neighbouring sectors: the grand-canonical
//! thermal Green's function, on either axis. Its terms are the eigen-residual
//! of the states kept, the probability the cutoff left out — an average of an
//! operator of norm `‖O‖` moves by at most that times `‖O‖`, the Green's
//! function by at most that over `|Im z|` — and the zeroth-moment defect. A
//! Green's function of a fixed sector is refused by name: its Lehmann sum
//! needs the weights of the neighbouring sectors, which a canonical ensemble
//! does not hold. The impurity route ([`run`]) stays at zero temperature; a
//! DMFT loop at a finite temperature reaches this through the general trait
//! (`qemicore_embed::dmft::run_thermal`).
//!
//! # Limits
//!
//! At most [`MAX_ORBITALS`] orbitals and [`MAX_SECTOR_DETERMINANTS`]
//! determinants in a sector, refused by name above; at a finite temperature
//! at most [`THERMAL_MAX_ORBITALS`]. A degeneracy *inside*
//! one `(N↑, N↓)` sector is not detected by a Lanczos search: the iteration
//! returns one state of the degenerate space, and its Green's function is
//! that state's. Degenerate sectors are averaged per sector, not per state of
//! their multiplets. Excited states only in a fixed sector, within the dense
//! ceiling.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::sci;
use qemicore_tensor::complex::Complex;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use crate::model::{Basis, ErrorTerm};
use crate::solver::{
    Green, Identity, ImpurityModel, ImpuritySolution, ImpuritySolver, Matsubara, Particles,
    Problem, Request, Solution, Solver, SolverKind, State, Temperature,
};

/// Most orbitals, impurity and bath together.
pub const MAX_ORBITALS: usize = 16;

/// Most determinants in one sector.
pub const MAX_SECTOR_DETERMINANTS: usize = 16_384;

/// Sectors up to this many determinants are solved by the dense solver of
/// `qemicore_corr::casci`; larger ones by the Lanczos iteration here.
pub const DENSE_SECTOR: usize = 64;

/// Sector dimension from which the sparse matrix–vector product runs in
/// parallel over rows.
pub const PARALLEL_DIMENSION: usize = 1024;

/// Lanczos vectors a ground-state search may build.
pub const GROUND_STEPS: usize = 300;

/// Largest `⟨S²⟩` at which a ground state with `N↑ = N↓` is taken for a
/// singlet, whose two spin channels are equal and computed once.
pub const SINGLET_TOLERANCE: f64 = 1e-8;

/// Largest `|⟨S²⟩ − S(S + 1)|` at which a ground state counts as a pure
/// multiplet of `2S + 1` members in [`ImpuritySolution::degeneracy`]; a
/// mixture counts as one state.
pub const MULTIPLET_TOLERANCE: f64 = 1e-6;

/// Seed of the fixed pseudo-random start vector of the ground-state search.
const START_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Settings of the exact-diagonalisation solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdSettings {
    /// The ground sector, when the caller knows it — by particle–hole
    /// symmetry, say. `None` searches every sector with `N↑ − N↓ ∈ {0, 1}`.
    /// Used by the impurity solver; a general [`Problem`] names its own.
    pub sector: Option<Sector>,
    /// Levels of each continued fraction, unless the iteration breaks down
    /// first.
    pub continued_fraction_steps: usize,
    /// Largest residual `‖Hψ − Eψ‖` of a Lanczos ground state, relative to
    /// `max(1, |E|)`.
    pub ground_tolerance: f64,
    /// Sectors within this of the lowest energy, relative to `max(1, |E|)`,
    /// are averaged with it.
    pub degeneracy_tolerance: f64,
}

impl Default for EdSettings {
    fn default() -> Self {
        Self {
            sector: None,
            continued_fraction_steps: 200,
            ground_tolerance: 1e-9,
            degeneracy_tolerance: 1e-8,
        }
    }
}

impl EdSettings {
    fn validate(&self) -> Result<()> {
        if self.continued_fraction_steps == 0
            || !(self.ground_tolerance.is_finite() && self.ground_tolerance > 0.0)
            || !(self.degeneracy_tolerance.is_finite() && self.degeneracy_tolerance >= 0.0)
        {
            return Err(invalid(
                "embed.impurity.settings",
                "a continued fraction needs at least one level, and the tolerances must be \
                 finite, the ground-state one positive"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// The exact-diagonalisation solver as an [`ImpuritySolver`] ([`run`]) and
/// a [`Solver`] ([`solve`]): the classical default of both seams.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ExactDiagonalisation(pub EdSettings);

/// The identity the exact-diagonalisation solver reports.
pub const IDENTITY: Identity = Identity {
    name: "exact diagonalisation",
    module: "qemicore_wannier::active_ed",
    kind: SolverKind::ClassicalExact,
};

impl ImpuritySolver for ExactDiagonalisation {
    fn name(&self) -> &'static str {
        IDENTITY.name
    }

    fn solve(&self, ctx: &Ctx, model: &ImpurityModel, grid: Matsubara) -> Result<ImpuritySolution> {
        run(ctx, model, grid, self.0)
    }
}

impl Solver for ExactDiagonalisation {
    fn identity(&self) -> Identity {
        IDENTITY
    }

    fn admits(&self, problem: &Problem) -> Result<()> {
        admit(problem, self.0).map(|_| ())
    }

    fn solve(&self, ctx: &Ctx, problem: &Problem) -> Result<Solution> {
        solve(ctx, problem, self.0)
    }

    fn as_impurity(&self) -> Option<&dyn ImpuritySolver> {
        Some(self)
    }
}

pub(crate) fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "embed/impurity".into(),
        message,
    }
}

/// `1/z`.
pub(crate) fn reciprocal(z: Complex) -> Complex {
    let norm = z.norm_sqr();
    Complex::new(z.re / norm, -z.im / norm)
}

/// A creation (`create`) or annihilation operator on spin orbital `orbital`,
/// with the sign of the electrons below it.
fn ladder(state: u64, orbital: usize, create: bool) -> Option<(u64, f64)> {
    let bit = 1_u64 << orbital;
    if (state & bit != 0) == create {
        return None;
    }
    let sign = if (state & (bit - 1)).count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    Some((state ^ bit, sign))
}

/// An element count as bytes rounded up to a mebibyte.
fn mebibytes(elements: Option<u128>) -> Result<u64> {
    elements
        .and_then(|count| count.checked_mul(8))
        .and_then(|bytes| bytes.checked_add((1 << 20) - 1))
        .and_then(|bytes| u64::try_from((bytes >> 20) << 20).ok())
        .ok_or_else(|| QError::InvalidInput {
            field: "embed".into(),
            message: "workspace byte count overflow".into(),
        })
}

/// `C(n, k)`.
fn binomial(n: usize, k: usize) -> u128 {
    let k = k.min(n - k);
    (1..=k).fold(1_u128, |count, i| count * (n - k + i) as u128 / i as u128)
}

/// Determinants in a sector, refused above [`MAX_SECTOR_DETERMINANTS`].
///
/// # Errors
/// [`QError::Unsupported`] above the ceiling.
pub fn dimension(orbitals: usize, sector: Sector) -> Result<usize> {
    let count = binomial(orbitals, sector.alpha) * binomial(orbitals, sector.beta);
    if count > MAX_SECTOR_DETERMINANTS as u128 {
        return Err(QError::Unsupported {
            what: format!(
                "exact diagonalisation of {} up and {} down electrons in {orbitals} orbitals: \
                 {count} determinants against a ceiling of {MAX_SECTOR_DETERMINANTS}",
                sector.alpha, sector.beta
            ),
            hint: Some("use a smaller bath".into()),
        });
    }
    usize::try_from(count).map_err(|_| numeric("sector dimension overflow".into()))
}

fn combinations(n: usize, left: usize, start: usize, spin: usize, mask: u64, out: &mut Vec<u64>) {
    if left == 0 {
        out.push(mask);
        return;
    }
    for p in start..=n - left {
        combinations(
            n,
            left - 1,
            p + 1,
            spin,
            mask | (1_u64 << (2 * p + spin)),
            out,
        );
    }
}

/// The determinants of a sector, ascending: spin orbital `2p` is `p↑` and
/// `2p + 1` is `p↓`, as in `qemicore_corr::casci`.
#[must_use]
pub fn sector_determinants(orbitals: usize, sector: Sector) -> Vec<u64> {
    let mut alpha = Vec::new();
    let mut beta = Vec::new();
    combinations(orbitals, sector.alpha, 0, 0, 0, &mut alpha);
    combinations(orbitals, sector.beta, 0, 1, 0, &mut beta);
    let mut states = Vec::with_capacity(alpha.len() * beta.len());
    for a in &alpha {
        for b in &beta {
            states.push(a | b);
        }
    }
    states.sort_unstable();
    states
}

/// A sector's Hamiltonian in compressed rows. Symmetric, so rows and columns
/// are interchangeable.
#[derive(Debug, Clone)]
pub(crate) struct SectorMatrix {
    pub(crate) states: Vec<u64>,
    offsets: Vec<usize>,
    columns: Vec<u32>,
    values: Vec<f64>,
}

impl SectorMatrix {
    pub(crate) fn dimension(&self) -> usize {
        self.states.len()
    }

    /// `y = H x`. Each row is one ordered sum, so the result does not depend
    /// on the thread count.
    pub(crate) fn apply(&self, x: &[f64], y: &mut [f64]) {
        let row = |index: usize| {
            let mut acc = 0.0;
            for slot in self.offsets[index]..self.offsets[index + 1] {
                acc += self.values[slot] * x[self.columns[slot] as usize];
            }
            acc
        };
        if self.dimension() >= PARALLEL_DIMENSION {
            y.par_iter_mut()
                .enumerate()
                .for_each(|(index, out)| *out = row(index));
        } else {
            for (index, out) in y.iter_mut().enumerate() {
                *out = row(index);
            }
        }
    }
}

/// The Hamiltonian `Σ h_pq a†_pσ a_qσ + ½ Σ (pq|rs) a†_pσ a†_rτ a_sτ a_qσ`
/// over the determinants `states` of one sector, by applying its strings to
/// every determinant.
///
/// # Errors
/// [`QError::Numeric`] if a string leaves the sector, and cancellation.
pub(crate) fn sector_matrix(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    states: Vec<u64>,
) -> Result<SectorMatrix> {
    let n = h.one_body.rows();
    let mut one = Vec::new();
    for p in 0..n {
        for q in 0..n {
            let value = h.one_body.get(p, q);
            if value != 0.0 {
                one.push((p, q, value));
            }
        }
    }
    let mut two = Vec::new();
    for (slot, &value) in h.two_body.iter().enumerate() {
        if value != 0.0 {
            two.push((
                slot / (n * n * n),
                (slot / (n * n)) % n,
                (slot / n) % n,
                slot % n,
                value,
            ));
        }
    }
    let find = |state: u64| {
        states
            .binary_search(&state)
            .map_err(|_| numeric("an operator string left the determinant sector".into()))
    };
    let mut offsets = Vec::with_capacity(states.len() + 1);
    let mut columns = Vec::new();
    let mut values = Vec::new();
    offsets.push(0);
    for (index, &state) in states.iter().enumerate() {
        if index % 256 == 0 {
            ctx.check_cancelled()?;
        }
        let mut row: BTreeMap<usize, f64> = BTreeMap::new();
        for &(p, q, value) in &one {
            for sigma in 0..2 {
                let Some((removed, sign_q)) = ladder(state, 2 * q + sigma, false) else {
                    continue;
                };
                let Some((bra, sign_p)) = ladder(removed, 2 * p + sigma, true) else {
                    continue;
                };
                *row.entry(find(bra)?).or_insert(0.0) += value * sign_q * sign_p;
            }
        }
        for &(p, q, r, s, value) in &two {
            for sigma in 0..2 {
                let Some((after_q, sign_q)) = ladder(state, 2 * q + sigma, false) else {
                    continue;
                };
                for tau in 0..2 {
                    let Some((after_s, sign_s)) = ladder(after_q, 2 * s + tau, false) else {
                        continue;
                    };
                    let Some((after_r, sign_r)) = ladder(after_s, 2 * r + tau, true) else {
                        continue;
                    };
                    let Some((bra, sign_p)) = ladder(after_r, 2 * p + sigma, true) else {
                        continue;
                    };
                    *row.entry(find(bra)?).or_insert(0.0) +=
                        0.5 * value * sign_q * sign_s * sign_r * sign_p;
                }
            }
        }
        for (column, value) in row {
            if value != 0.0 || column == index {
                columns.push(u32::try_from(column).map_err(|_| {
                    numeric("a sector index does not fit the sparse matrix".into())
                })?);
                values.push(value);
            }
        }
        offsets.push(columns.len());
    }
    Ok(SectorMatrix {
        states,
        offsets,
        columns,
        values,
    })
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0;
    for (x, y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

/// Eigenvalues, ascending, and eigenvectors of the symmetric tridiagonal
/// matrix with diagonal `diagonal` and off-diagonal `off` (`off[i]` couples
/// `i` and `i + 1`), by the implicit QL algorithm with Wilkinson's shift.
/// Component `i` of eigenvector `k` is at `i * n + k`. `None` if a level
/// needs more than sixty iterations.
pub(crate) fn tridiagonal(diagonal: &[f64], off: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let n = diagonal.len();
    let mut d = diagonal.to_vec();
    let mut e = vec![0.0; n];
    e[..n.saturating_sub(1)].copy_from_slice(&off[..n.saturating_sub(1)]);
    let mut z = vec![0.0; n * n];
    for i in 0..n {
        z[i * n + i] = 1.0;
    }
    for l in 0..n {
        let mut iterations = 0;
        loop {
            let mut m = l;
            while m + 1 < n {
                let scale = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * scale {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iterations += 1;
            if iterations > 60 {
                return None;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut deflated = false;
            let mut i = m;
            while i > l {
                i -= 1;
                let mut f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    deflated = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for k in 0..n {
                    f = z[k * n + i + 1];
                    z[k * n + i + 1] = s * z[k * n + i] + c * f;
                    z[k * n + i] = c * z[k * n + i] - s * f;
                }
            }
            if deflated {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[a].total_cmp(&d[b]).then_with(|| a.cmp(&b)));
    let values = order.iter().map(|&k| d[k]).collect();
    let mut vectors = vec![0.0; n * n];
    for (slot, &k) in order.iter().enumerate() {
        for i in 0..n {
            vectors[i * n + slot] = z[i * n + k];
        }
    }
    d.iter().all(|v| v.is_finite()).then_some((values, vectors))
}

/// A fixed stream of numbers in `(−½, ½)`: the start vector of the
/// ground-state search must overlap a ground state of unknown symmetry, and
/// must be the same on every run.
fn start_vector(dimension: usize) -> Vec<f64> {
    let mut state = START_SEED;
    let mut out = Vec::with_capacity(dimension);
    for _ in 0..dimension {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push(((state >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5);
    }
    out
}

/// What the iterations cost.
#[derive(Debug, Clone, Copy, Default)]
struct Work {
    matvecs: u64,
    runs: u64,
}

/// The lowest eigenpair of a sector by Lanczos with full
/// reorthogonalisation, and its residual `‖Hψ − Eψ‖`.
///
/// Every five steps the tridiagonal matrix is diagonalised; when the Lanczos
/// estimate of the residual falls below the tolerance the vector is
/// assembled and its true residual decides.
fn lowest(
    ctx: &Ctx,
    matrix: &SectorMatrix,
    tolerance: f64,
    work: &mut Work,
) -> Result<(f64, Vec<f64>, f64)> {
    work.runs += 1;
    let d = matrix.dimension();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut alpha: Vec<f64> = Vec::new();
    let mut beta: Vec<f64> = Vec::new();
    let mut v = start_vector(d);
    let norm = dot(&v, &v).sqrt();
    for x in &mut v {
        *x /= norm;
    }
    let mut w = vec![0.0; d];
    let mut scratch = vec![0.0; d];
    let limit = GROUND_STEPS.min(d);
    for step in 0..limit {
        ctx.check_cancelled()?;
        matrix.apply(&v, &mut w);
        work.matvecs += 1;
        alpha.push(dot(&v, &w));
        basis.push(v);
        // Two passes of Gram–Schmidt against everything so far.
        for _ in 0..2 {
            for earlier in &basis {
                let overlap = dot(earlier, &w);
                for (x, y) in w.iter_mut().zip(earlier) {
                    *x -= overlap * y;
                }
            }
        }
        let b = dot(&w, &w).sqrt();
        let last = step + 1 == limit;
        let scale = alpha.iter().fold(1.0_f64, |m, x| m.max(x.abs()));
        let broken = b <= 1e-12 * scale;
        if broken || last || (step + 1) % 5 == 0 {
            let (values, vectors) = tridiagonal(&alpha, &beta)
                .ok_or_else(|| numeric("the tridiagonal eigensolver did not converge".into()))?;
            let m = alpha.len();
            let energy = values[0];
            let bound = tolerance * energy.abs().max(1.0);
            let estimate = (b * vectors[(m - 1) * m]).abs();
            if broken || last || estimate <= 0.5 * bound {
                let mut state = vec![0.0; d];
                for (k, vector) in basis.iter().enumerate() {
                    let weight = vectors[k * m];
                    for (x, y) in state.iter_mut().zip(vector) {
                        *x += weight * y;
                    }
                }
                let size = dot(&state, &state).sqrt();
                for x in &mut state {
                    *x /= size;
                }
                matrix.apply(&state, &mut scratch);
                work.matvecs += 1;
                let mut residual = 0.0_f64;
                for (x, y) in scratch.iter().zip(&state) {
                    residual = residual.hypot(x - energy * y);
                }
                if residual <= bound {
                    return Ok((energy, state, residual));
                }
                if broken || last {
                    return Err(numeric(format!(
                        "the Lanczos ground state of a sector of {d} determinants has a \
                         residual of {residual:.3e} after {} steps, above {bound:e}",
                        step + 1
                    )));
                }
            }
        }
        beta.push(b);
        v = w.iter().map(|x| x / b).collect();
    }
    Err(numeric("the ground-state search took no step".into()))
}

/// The coefficients of one continued fraction.
struct Chain {
    /// `⟨φ|φ⟩` of the start vector.
    weight: f64,
    alpha: Vec<f64>,
    /// `beta[j]` couples levels `j` and `j + 1`.
    beta: Vec<f64>,
    exhausted: bool,
}

impl Chain {
    /// `weight / (z − s(α₀ − E₀) − β₁² / (z − s(α₁ − E₀) − …))` with
    /// `s = +1` for the particle and `−1` for the hole part.
    fn evaluate(&self, z: Complex, ground: f64, sign: f64) -> Complex {
        if self.alpha.is_empty() {
            return Complex::ZERO;
        }
        let mut tail = Complex::ZERO;
        for level in (0..self.alpha.len()).rev() {
            let denominator = z - Complex::real(sign * (self.alpha[level] - ground)) - tail;
            let inverse = reciprocal(denominator);
            if level == 0 {
                return inverse.scale(self.weight);
            }
            tail = inverse.scale(self.beta[level - 1] * self.beta[level - 1]);
        }
        Complex::ZERO
    }
}

/// Lanczos coefficients from `start`, by the three-term recurrence.
fn chain(
    ctx: &Ctx,
    matrix: &SectorMatrix,
    start: &[f64],
    steps: usize,
    work: &mut Work,
) -> Result<Chain> {
    let weight = dot(start, start);
    let mut out = Chain {
        weight,
        alpha: Vec::new(),
        beta: Vec::new(),
        exhausted: true,
    };
    if weight <= 1e-28 {
        out.weight = 0.0;
        return Ok(out);
    }
    work.runs += 1;
    let d = matrix.dimension();
    let norm = weight.sqrt();
    let mut v: Vec<f64> = start.iter().map(|x| x / norm).collect();
    let mut older = vec![0.0; d];
    let mut w = vec![0.0; d];
    let mut b = 0.0;
    let limit = steps.min(d);
    for step in 0..limit {
        if step % 16 == 0 {
            ctx.check_cancelled()?;
        }
        matrix.apply(&v, &mut w);
        work.matvecs += 1;
        let a = dot(&v, &w);
        for ((x, y), z) in w.iter_mut().zip(&v).zip(&older) {
            *x -= a * y + b * z;
        }
        out.alpha.push(a);
        b = dot(&w, &w).sqrt();
        let scale = out.alpha.iter().fold(1.0_f64, |m, x| m.max(x.abs()));
        if b <= 1e-10 * scale {
            return Ok(out);
        }
        if step + 1 == limit {
            out.exhausted = limit == d;
            return Ok(out);
        }
        out.beta.push(b);
        older = std::mem::replace(&mut v, w.iter().map(|x| x / b).collect());
    }
    Ok(out)
}

/// The sectors a ground-state search visits.
fn candidates(orbitals: usize, fixed: Option<Sector>) -> Result<Vec<Sector>> {
    if let Some(sector) = fixed {
        if sector.alpha > orbitals || sector.beta > orbitals {
            return Err(invalid(
                "embed.impurity.sector",
                format!(
                    "{} up and {} down electrons do not fit {orbitals} orbitals",
                    sector.alpha, sector.beta
                ),
            ));
        }
        return Ok(vec![sector]);
    }
    Ok((0..=2 * orbitals)
        .map(|electrons| Sector {
            alpha: electrons.div_ceil(2),
            beta: electrons / 2,
        })
        .collect())
}

/// The sector reached by adding (`create`) or removing an electron of spin
/// `sigma`; `None` outside the orbital range.
fn neighbour(orbitals: usize, sector: Sector, sigma: usize, create: bool) -> Option<Sector> {
    let (mut alpha, mut beta) = (sector.alpha, sector.beta);
    let count = if sigma == 0 { &mut alpha } else { &mut beta };
    if create {
        if *count == orbitals {
            return None;
        }
        *count += 1;
    } else {
        if *count == 0 {
            return None;
        }
        *count -= 1;
    }
    Some(Sector { alpha, beta })
}

/// The largest sector a search over `sectors` visits, with their neighbours
/// when a Green's function is wanted.
fn largest_visited(orbitals: usize, sectors: &[Sector], neighbours: bool) -> Result<usize> {
    let mut largest = 0_usize;
    for &sector in sectors {
        largest = largest.max(dimension(orbitals, sector)?);
        if neighbours {
            for sigma in 0..2 {
                for create in [true, false] {
                    if let Some(next) = neighbour(orbitals, sector, sigma, create) {
                        largest = largest.max(dimension(orbitals, next)?);
                    }
                }
            }
        }
    }
    Ok(largest)
}

/// Storage the impurity solver is admitted for, in bytes: three sparse
/// sector matrices of the largest sector the search can visit, each row
/// holding at most the diagonal and four entries per bath orbital, and the
/// Lanczos vectors of a ground-state search. Rounded up to a mebibyte.
///
/// # Errors
/// [`QError::Unsupported`] above a ceiling; [`QError::InvalidInput`] if the
/// count overflows.
pub fn workspace_bytes(orbitals: usize, fixed: Option<Sector>) -> Result<u64> {
    if orbitals == 0 || orbitals > MAX_ORBITALS {
        return Err(QError::Unsupported {
            what: format!(
                "an impurity model of {orbitals} orbitals; the exact-diagonalisation range is \
                 1 to {MAX_ORBITALS}"
            ),
            hint: None,
        });
    }
    let largest = largest_visited(orbitals, &candidates(orbitals, fixed)?, true)?;
    let count = || -> Option<u128> {
        let d = largest as u128;
        let row = 1 + 4 * (orbitals as u128);
        // Twelve bytes an entry is a word and a half.
        d.checked_mul(row)?
            .checked_mul(3)?
            .checked_mul(3)?
            .checked_div(2)?
            .checked_add(d.checked_mul(GROUND_STEPS as u128 + 8)?)
    };
    mebibytes(count())
}

/// A ground state found in one sector.
struct Ground {
    sector: Sector,
    energy: f64,
    states: Vec<u64>,
    amplitudes: Vec<f64>,
    residual: f64,
}

/// The sparse sector matrices of one Hamiltonian, built on first use.
struct Sectors<'h> {
    hamiltonian: &'h ActiveHamiltonian,
    orbitals: usize,
    matrices: BTreeMap<(usize, usize), SectorMatrix>,
    largest: usize,
    work: Work,
}

impl<'h> Sectors<'h> {
    fn new(hamiltonian: &'h ActiveHamiltonian) -> Self {
        Self {
            orbitals: hamiltonian.one_body.rows(),
            hamiltonian,
            matrices: BTreeMap::new(),
            largest: 0,
            work: Work::default(),
        }
    }

    fn matrix(&mut self, ctx: &Ctx, sector: Sector) -> Result<&SectorMatrix> {
        if let Entry::Vacant(slot) = self.matrices.entry((sector.alpha, sector.beta)) {
            dimension(self.orbitals, sector)?;
            let built = sector_matrix(
                ctx,
                self.hamiltonian,
                sector_determinants(self.orbitals, sector),
            )?;
            self.largest = self.largest.max(built.dimension());
            slot.insert(built);
        }
        Ok(&self.matrices[&(sector.alpha, sector.beta)])
    }

    /// The ground state of every sector in `sectors`, and those within the
    /// degeneracy window of the lowest: by the dense determinant solver up
    /// to [`DENSE_SECTOR`] determinants, by Lanczos above.
    fn grounds(
        &mut self,
        ctx: &Ctx,
        sectors: Vec<Sector>,
        settings: EdSettings,
    ) -> Result<(f64, Vec<Ground>)> {
        let n = self.orbitals;
        let mut grounds = Vec::new();
        for sector in sectors {
            ctx.check_cancelled()?;
            let d = dimension(n, sector)?;
            if d <= DENSE_SECTOR {
                let dense = casci::run(ctx, self.hamiltonian, sector)?;
                let states = sector_determinants(n, sector);
                if dense.determinants != states {
                    return Err(QError::Internal {
                        location: "embed/impurity".into(),
                        message: "the dense solver's determinant order is not this module's".into(),
                    });
                }
                grounds.push(Ground {
                    sector,
                    energy: dense.active_energy,
                    states,
                    amplitudes: dense.coefficients,
                    residual: dense.residual_norm,
                });
            } else {
                let tolerance = settings.ground_tolerance;
                let mut work = self.work;
                let matrix = self.matrix(ctx, sector)?;
                let (energy, amplitudes, residual) = lowest(ctx, matrix, tolerance, &mut work)?;
                let states = matrix.states.clone();
                self.work = work;
                grounds.push(Ground {
                    sector,
                    energy,
                    states,
                    amplitudes,
                    residual,
                });
            }
        }
        let ground_energy = grounds
            .iter()
            .fold(f64::INFINITY, |lowest, g| lowest.min(g.energy));
        let window = settings.degeneracy_tolerance * ground_energy.abs().max(1.0);
        grounds.retain(|g| g.energy - ground_energy <= window);
        Ok((ground_energy, grounds))
    }

    /// `G_pp(z)` of orbital `orbital` at `points`, averaged over spin and the
    /// ground manifold, by one continued fraction per spin and part.
    fn green(
        &mut self,
        ctx: &Ctx,
        grounds: &[Ground],
        orbital: usize,
        points: &[Complex],
        steps: usize,
    ) -> Result<GreenSum> {
        let n = self.orbitals;
        let mut out = GreenSum {
            values: vec![Complex::ZERO; points.len()],
            levels: 0,
            exhausted: true,
            norm_defect: 0.0,
        };
        let share = 1.0 / grounds.len() as f64;
        for ground in grounds {
            // A singlet has the same Green's function for both spins; any
            // other state is averaged over them.
            let singlet = ground.sector.alpha == ground.sector.beta
                && sci::spin_squared(ctx, n, &ground.states, &ground.amplitudes)?.abs()
                    <= SINGLET_TOLERANCE;
            let spins: &[usize] = if singlet { &[0] } else { &[0, 1] };
            let spin_share = share / spins.len() as f64;
            for &sigma in spins {
                let mut norm = 0.0;
                for (create, sign) in [(true, 1.0), (false, -1.0)] {
                    let Some(target) = neighbour(n, ground.sector, sigma, create) else {
                        continue;
                    };
                    let mut work = self.work;
                    let matrix = self.matrix(ctx, target)?;
                    let mut start = vec![0.0; matrix.dimension()];
                    for (&state, amplitude) in ground.states.iter().zip(&ground.amplitudes) {
                        if let Some((moved, phase)) = ladder(state, 2 * orbital + sigma, create) {
                            let slot = matrix.states.binary_search(&moved).map_err(|_| {
                                numeric("a ladder operator left the neighbouring sector".into())
                            })?;
                            start[slot] += phase * amplitude;
                        }
                    }
                    let fraction = chain(ctx, matrix, &start, steps, &mut work)?;
                    self.work = work;
                    norm += fraction.weight;
                    out.levels = out.levels.max(fraction.alpha.len());
                    out.exhausted &= fraction.exhausted;
                    for (value, z) in out.values.iter_mut().zip(points) {
                        *value += fraction.evaluate(*z, ground.energy, sign).scale(spin_share);
                    }
                }
                out.norm_defect = out.norm_defect.max((norm - 1.0).abs());
            }
        }
        Ok(out)
    }
}

/// A Green's function summed over the ground manifold.
struct GreenSum {
    values: Vec<Complex>,
    levels: usize,
    exhausted: bool,
    norm_defect: f64,
}

/// `2S + 1` of a state of `⟨S²⟩ = s2` when it is a pure multiplet, else 1.
fn multiplet(s2: f64) -> usize {
    let spin = 0.5 * ((1.0 + 4.0 * s2.max(0.0)).sqrt() - 1.0);
    let twice = (2.0 * spin).round();
    if (s2 - 0.25 * twice * (twice + 2.0)).abs() <= MULTIPLET_TOLERANCE {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a rounded non-negative spin no larger than the orbital count"
        )]
        let members = twice as usize + 1;
        members
    } else {
        1
    }
}

/// Solve an Anderson impurity model by exact diagonalisation.
///
/// # Errors
/// [`QError::InvalidInput`] for a malformed model, grid or settings and for
/// a fixed sector that does not fit; [`QError::Unsupported`] above
/// [`MAX_ORBITALS`] or [`MAX_SECTOR_DETERMINANTS`]; [`QError::Numeric`] for
/// a ground-state search that does not reach its tolerance or a Green's
/// function that is not finite; [`QError::MemoryExceeded`];
/// [`QError::Cancelled`].
pub fn run(
    ctx: &Ctx,
    model: &ImpurityModel,
    grid: Matsubara,
    settings: EdSettings,
) -> Result<ImpuritySolution> {
    let ctx = ctx.child("embed/impurity");
    ctx.check_cancelled()?;
    model.validate()?;
    grid.validate()?;
    settings.validate()?;
    let n = model.orbitals();
    let _workspace = Reservation::new(&ctx, workspace_bytes(n, settings.sector)?)?;
    let hamiltonian = model.hamiltonian();
    let mut sectors = Sectors::new(&hamiltonian);
    let (ground_energy, grounds) =
        sectors.grounds(&ctx, candidates(n, settings.sector)?, settings)?;

    let (mut occupation, mut double_occupancy, mut hybridisation_energy) = (0.0, 0.0, 0.0);
    let mut degeneracy = 0;
    let share = 1.0 / grounds.len() as f64;
    for ground in &grounds {
        // Diagonal observables of this state.
        let (mut filling, mut pairs, mut diagonal) = (0.0, 0.0, 0.0);
        for (&state, amplitude) in ground.states.iter().zip(&ground.amplitudes) {
            let weight = amplitude * amplitude;
            let up = state & 1;
            let down = (state >> 1) & 1;
            filling += weight * (up + down) as f64;
            pairs += weight * (up & down) as f64;
            let mut energy =
                model.level * (up + down) as f64 + model.interaction * (up & down) as f64;
            for (l, level) in model.bath_levels.iter().enumerate() {
                let count = ((state >> (2 * (l + 1))) & 1) + ((state >> (2 * (l + 1) + 1)) & 1);
                energy += level * count as f64;
            }
            diagonal += weight * energy;
        }
        occupation += share * filling;
        double_occupancy += share * pairs;
        hybridisation_energy += share * (ground.energy - diagonal);
        degeneracy += multiplet(sci::spin_squared(
            &ctx,
            n,
            &ground.states,
            &ground.amplitudes,
        )?);
    }
    let points: Vec<Complex> = (0..grid.count)
        .map(|slot| Complex::new(0.0, grid.frequency(slot)))
        .collect();
    let green = sectors.green(
        &ctx,
        &grounds,
        0,
        &points,
        settings.continued_fraction_steps,
    )?;

    let mut self_energy = Vec::with_capacity(grid.count);
    for (z, value) in points.iter().zip(&green.values) {
        if !(value.re.is_finite() && value.im.is_finite()) || value.norm_sqr() == 0.0 {
            return Err(numeric(
                "the impurity Green's function is zero or not finite".into(),
            ));
        }
        self_energy
            .push(*z - Complex::real(model.level) - model.hybridisation(*z) - reciprocal(*value));
    }
    ctx.check_cancelled()?;
    Ok(ImpuritySolution {
        green: green.values,
        self_energy,
        ground_energy,
        sectors: grounds.iter().map(|g| g.sector).collect(),
        degeneracy,
        occupation,
        double_occupancy,
        hybridisation_energy,
        largest_sector: sectors.largest.max(
            grounds
                .iter()
                .fold(0, |largest, g| largest.max(g.states.len())),
        ),
        chain_steps: green.levels,
        chains_exhausted: green.exhausted,
        norm_defect: green.norm_defect,
        matvecs: sectors.work.matvecs,
        lanczos_runs: sectors.work.runs,
        solver: IDENTITY.name,
    })
}

/// Refuse a Hamiltonian without the real chemists' symmetries
/// `h_pq = h_qp`, `(pq|rs) = (qp|rs) = (pq|sr) = (rs|pq)`, to `1e-12` of the
/// largest element, the tolerance of `qemicore_corr::casci`.
fn check_symmetry(h: &ActiveHamiltonian) -> Result<()> {
    let n = h.one_body.rows();
    let hscale = (0..n)
        .flat_map(|p| (0..n).map(move |q| (p, q)))
        .fold(0.0_f64, |m, (p, q)| m.max(h.one_body.get(p, q).abs()));
    let gscale = h.two_body.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let g = |a: usize, b: usize, c: usize, e: usize| h.two_body[((a * n + b) * n + c) * n + e];
    for p in 0..n {
        for q in 0..n {
            if (h.one_body.get(p, q) - h.one_body.get(q, p)).abs() > 1e-12 * hscale {
                return Err(invalid(
                    "wannier.solver.problem",
                    "the one-body matrix is not symmetric".into(),
                ));
            }
            for r in 0..n {
                for s in 0..n {
                    let value = g(p, q, r, s);
                    if [g(q, p, r, s), g(p, q, s, r), g(r, s, p, q)]
                        .iter()
                        .any(|v| (value - v).abs() > 1e-12 * gscale)
                    {
                        return Err(invalid(
                            "wannier.solver.problem",
                            "the two-body integrals lack the real chemists' symmetries".into(),
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// How a general problem is solved.
enum Route {
    /// Dense diagonalisation of one sector.
    Dense(Sector),
    /// The Lanczos ground state of one sector.
    Lanczos(Sector),
    /// The sector search.
    Search,
    /// Every sector of the ensemble at a finite temperature.
    Thermal,
}

/// Decide the route for `problem`, refusing by name what the solver does
/// not do, and the bytes it is admitted for.
fn admit(problem: &Problem, settings: EdSettings) -> Result<(Route, u64)> {
    problem.validate()?;
    settings.validate()?;
    let n = problem.orbitals();
    if let Temperature::Finite { .. } = problem.temperature {
        let (_, _, bytes) = thermal_admit(problem, BOLTZMANN_CUTOFF)?;
        return Ok((Route::Thermal, bytes));
    }
    if n > MAX_ORBITALS {
        return Err(QError::Unsupported {
            what: format!("exact diagonalisation of {n} orbitals; the ceiling is {MAX_ORBITALS}"),
            hint: Some("use a smaller active space".into()),
        });
    }
    let request = &problem.request;
    let green = request.green.is_some();
    let (route, sectors) = match problem.particles {
        Particles::GrandCanonical => {
            if request.states > 1 {
                return Err(QError::Unsupported {
                    what: format!(
                        "{} states of a grand-canonical problem: excited states are returned \
                         for a fixed sector only",
                        request.states
                    ),
                    hint: Some("name the sector".into()),
                });
            }
            (Route::Search, candidates(n, None)?)
        }
        Particles::Sector(sector) => {
            let d = dimension(n, sector)?;
            if d <= casci::MAX_DETERMINANTS {
                (Route::Dense(sector), vec![sector])
            } else if request.states == 1 {
                (Route::Lanczos(sector), vec![sector])
            } else {
                return Err(QError::Unsupported {
                    what: format!(
                        "{} states of a sector of {d} determinants: excited states are found \
                         by dense diagonalisation, up to {} determinants",
                        request.states,
                        casci::MAX_DETERMINANTS
                    ),
                    hint: Some("ask for the ground state alone".into()),
                });
            }
        }
    };
    let largest = largest_visited(n, &sectors, green)? as u128;
    let dense = match route {
        Route::Dense(sector) => {
            let d = dimension(n, sector)? as u128;
            d * d * 2
        }
        _ => 0,
    };
    // A determinant of a sector (a, b) is connected to at most
    // 1 + singles + doubles others by a spin-free two-body Hamiltonian.
    let connected = |sector: Sector| -> u128 {
        let (a, b, n) = (sector.alpha as u128, sector.beta as u128, n as u128);
        let pairs = |k: u128| k * k.saturating_sub(1) / 2;
        1 + a * (n - a)
            + b * (n - b)
            + pairs(a) * pairs(n - a)
            + pairs(b) * pairs(n - b)
            + a * (n - a) * b * (n - b)
    };
    let row = sectors
        .iter()
        .map(|&s| connected(s))
        .max()
        .unwrap_or(1)
        .min(largest.max(1));
    let sparse = match route {
        Route::Dense(_) if !green => 0,
        // Three matrices of twelve bytes an entry, and the Lanczos vectors.
        _ => largest * row * 3 * 3 / 2 + largest * (GROUND_STEPS as u128 + 8),
    };
    let bytes = (dense + sparse)
        .checked_mul(8)
        .and_then(|b| u64::try_from(b).ok())
        .ok_or_else(|| {
            invalid(
                "wannier.solver.problem",
                "workspace byte count overflow".into(),
            )
        })?;
    Ok((route, bytes))
}

/// The spin-summed `γ_pq += share Σ_σ ⟨ψ|a†_pσ a_qσ|ψ⟩`.
fn add_one_rdm(
    n: usize,
    states: &[u64],
    amplitudes: &[f64],
    share: f64,
    gamma: &mut [f64],
) -> Result<()> {
    for (&state, &c) in states.iter().zip(amplitudes) {
        if c == 0.0 {
            continue;
        }
        for q in 0..n {
            for sigma in 0..2 {
                let Some((removed, sign_q)) = ladder(state, 2 * q + sigma, false) else {
                    continue;
                };
                for p in 0..n {
                    let Some((bra, sign_p)) = ladder(removed, 2 * p + sigma, true) else {
                        continue;
                    };
                    let j = states.binary_search(&bra).map_err(|_| {
                        numeric("a one-body operator left the determinant sector".into())
                    })?;
                    gamma[p * n + q] += share * amplitudes[j] * c * sign_q * sign_p;
                }
            }
        }
    }
    Ok(())
}

/// Solve a general problem by exact diagonalisation (see the module docs).
///
/// # Errors
/// [`QError::InvalidInput`] for a malformed problem or settings, or
/// integrals without the chemists' symmetries; [`QError::Unsupported`] for a
/// finite temperature, above [`MAX_ORBITALS`] or [`MAX_SECTOR_DETERMINANTS`],
/// and for excited states of a grand-canonical problem or of a sector above
/// the dense ceiling; [`QError::Numeric`] for a ground-state search that
/// does not converge; [`QError::MemoryExceeded`]; [`QError::Cancelled`].
#[allow(
    clippy::too_many_lines,
    reason = "one recipe: the route, the states, the observables, the Green's function, the terms"
)]
pub fn solve(ctx: &Ctx, problem: &Problem, settings: EdSettings) -> Result<Solution> {
    let ctx = ctx.child("wannier/active_ed");
    ctx.check_cancelled()?;
    let (route, bytes) = admit(problem, settings)?;
    if let Route::Thermal = route {
        return thermal(&ctx, problem, settings, BOLTZMANN_CUTOFF).map(|t| t.solution);
    }
    let h = &problem.hamiltonian;
    check_symmetry(h)?;
    let n = problem.orbitals();
    let request: &Request = &problem.request;
    let _workspace = Reservation::new(&ctx, bytes)?;
    let mut sectors = Sectors::new(h);
    let mut states = Vec::new();
    let (energy, grounds) = match route {
        Route::Thermal => unreachable!("a thermal problem returned above"),
        Route::Search => sectors.grounds(&ctx, candidates(n, None)?, settings)?,
        Route::Lanczos(sector) => sectors.grounds(&ctx, vec![sector], settings)?,
        Route::Dense(sector) => {
            let determinants = sector_determinants(n, sector);
            let matrix = sci::hamiltonian_matrix(&ctx, h, sector, &determinants)?;
            let (values, vectors) = linalg::eigh(&ctx, &matrix)?;
            let d = determinants.len();
            let window = settings.degeneracy_tolerance * values[0].abs().max(1.0);
            let wanted = request.states.min(d);
            let mut grounds = Vec::new();
            for (k, &value) in values.iter().enumerate() {
                let ground = value - values[0] <= window;
                if k >= wanted && !ground {
                    break;
                }
                ctx.check_cancelled()?;
                let amplitudes: Vec<f64> = (0..d).map(|i| vectors.get(i, k)).collect();
                if k < wanted {
                    states.push(State {
                        energy: value,
                        sector,
                        spin_squared: sci::spin_squared(&ctx, n, &determinants, &amplitudes)?,
                    });
                }
                if ground {
                    let mut residual = 0.0_f64;
                    for row in 0..d {
                        let mut applied = 0.0;
                        for (col, c) in amplitudes.iter().enumerate() {
                            applied += matrix.get(row, col) * c;
                        }
                        residual = residual.hypot(applied - value * amplitudes[row]);
                    }
                    grounds.push(Ground {
                        sector,
                        energy: value,
                        states: determinants.clone(),
                        amplitudes,
                        residual,
                    });
                }
            }
            sectors.largest = d;
            (values[0], grounds)
        }
    };
    let share = 1.0 / grounds.len() as f64;
    let mut degeneracy = 0;
    let mut residual = 0.0_f64;
    for ground in &grounds {
        residual = residual.max(ground.residual);
        degeneracy += multiplet(sci::spin_squared(
            &ctx,
            n,
            &ground.states,
            &ground.amplitudes,
        )?);
    }
    if states.is_empty() {
        let ground = &grounds[0];
        states.push(State {
            energy: ground.energy,
            sector: ground.sector,
            spin_squared: sci::spin_squared(&ctx, n, &ground.states, &ground.amplitudes)?,
        });
    }
    let one_rdm = if request.one_rdm {
        let mut gamma = vec![0.0; n * n];
        for ground in &grounds {
            add_one_rdm(n, &ground.states, &ground.amplitudes, share, &mut gamma)?;
        }
        Some(Matrix::from_col_major(n, n, {
            // Column-major storage of the row-major accumulation.
            let mut columns = vec![0.0; n * n];
            for p in 0..n {
                for q in 0..n {
                    columns[q * n + p] = gamma[p * n + q];
                }
            }
            columns
        })?)
    } else {
        None
    };
    let mut double_occupancy = Vec::with_capacity(request.double_occupancy.len());
    for &p in &request.double_occupancy {
        let mut acc = 0.0;
        for ground in &grounds {
            let mut pairs = 0.0;
            for (&state, amplitude) in ground.states.iter().zip(&ground.amplitudes) {
                if (state >> (2 * p)) & 3 == 3 {
                    pairs += amplitude * amplitude;
                }
            }
            acc += share * pairs;
        }
        double_occupancy.push(acc);
    }
    let mut errors = vec![ErrorTerm {
        name: "solver.residual",
        value: Some(residual),
        unit: "energy",
        basis: Basis::Bound,
        detail: format!(
            "largest eigen-residual |H psi - E psi| over the {} ground state(s) of exact \
             diagonalisation: by the Weinstein bound the distance from each energy to an \
             eigenvalue of the Hamiltonian it was given",
            grounds.len()
        ),
    }];
    let green = match &request.green {
        Some(wanted) => {
            let points = wanted.axis.points()?;
            let sum = sectors.green(
                &ctx,
                &grounds,
                wanted.orbital,
                &points,
                settings.continued_fraction_steps,
            )?;
            if sum
                .values
                .iter()
                .any(|v| !(v.re.is_finite() && v.im.is_finite()))
            {
                return Err(numeric("the Green's function is not finite".into()));
            }
            errors.push(ErrorTerm {
                name: "green.continued_fraction",
                value: Some(sum.norm_defect),
                unit: "1",
                basis: Basis::Measured,
                detail: if sum.exhausted {
                    format!(
                        "every continued fraction ended by breakdown within {} levels: the \
                         exact Lehmann sum; the value is the zeroth-moment defect",
                        sum.levels
                    )
                } else {
                    format!(
                        "a continued fraction was cut at {} levels and its truncation was not \
                         measured; the value is the zeroth-moment defect",
                        sum.levels
                    )
                },
            });
            Some(Green {
                orbital: wanted.orbital,
                points,
                values: sum.values,
                exact: sum.exhausted,
                levels: sum.levels,
                norm_defect: sum.norm_defect,
            })
        }
        None => None,
    };
    ctx.check_cancelled()?;
    Ok(Solution {
        solver: IDENTITY,
        energy,
        states,
        sectors: grounds.iter().map(|g| g.sector).collect(),
        degeneracy,
        one_rdm,
        double_occupancy,
        green,
        largest_sector: sectors.largest.max(
            grounds
                .iter()
                .fold(0, |largest, g| largest.max(g.states.len())),
        ),
        errors,
    })
}

/// Most orbitals of a finite-temperature solve, impurity and bath together:
/// every sector of the Fock space — `4^n` states — is diagonalised densely.
pub const THERMAL_MAX_ORBITALS: usize = 6;

/// Boltzmann probability below which [`Solver::solve`] leaves a state out of
/// the thermal averages and the Lehmann sum at a finite temperature.
pub const BOLTZMANN_CUTOFF: f64 = 1e-14;

/// The thermodynamics of a finite-temperature solve, beside its
/// [`Solution`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Thermal {
    /// The inverse temperature `β`.
    pub beta: f64,
    /// `Z = Σ_n e^{−β(E_n − E₀)}` over every state of the ensemble, measured
    /// from its lowest level `E₀` so that it cannot overflow.
    pub partition_function: f64,
    /// `Ω = E₀ − ln Z / β`: the grand potential of a grand-canonical problem
    /// (its Hamiltonian is `H − μN`), the free energy of a fixed sector.
    pub free_energy: f64,
    /// `⟨H⟩`.
    pub internal_energy: f64,
    /// `S/k_B = β(⟨H⟩ − Ω)`.
    pub entropy: f64,
    /// `⟨N⟩`.
    pub particles: f64,
    /// States in the ensemble.
    pub states: usize,
    /// States whose Boltzmann probability reaches the cutoff: those the
    /// averages and the Lehmann sum run over.
    pub kept: usize,
    /// Total Boltzmann probability of the states left out.
    pub discarded_weight: f64,
}

/// A finite-temperature solve: what the trait returns and the
/// thermodynamics.
#[derive(Debug, Clone)]
pub struct ThermalSolution {
    /// Energies of the lowest states, and thermal averages: the one-body
    /// density matrix, double occupancies and the Green's function. The
    /// `energy` is the lowest level `E₀` and the `sectors` those holding a
    /// level degenerate with it.
    pub solution: Solution,
    /// `Z`, `Ω`, `⟨H⟩`, `S`, `⟨N⟩` and the cutoff's bookkeeping.
    pub thermal: Thermal,
}

/// Every eigenpair of one sector.
struct SectorSpectrum {
    sector: Sector,
    matrix: SectorMatrix,
    energies: Vec<f64>,
    /// Eigenvector `k` is column `k`, over `matrix.states`.
    vectors: Matrix<f64>,
}

/// The dense matrix of a sparse sector Hamiltonian.
fn densify(matrix: &SectorMatrix) -> Matrix<f64> {
    let d = matrix.dimension();
    let mut out = Matrix::zeros(d, d);
    for row in 0..d {
        for slot in matrix.offsets[row]..matrix.offsets[row + 1] {
            out.set(row, matrix.columns[slot] as usize, matrix.values[slot]);
        }
    }
    out
}

/// The sectors of the ensemble: every `(N↑, N↓)` grand-canonically, the one
/// named otherwise; the inverse temperature; and the bytes admitted.
fn thermal_admit(problem: &Problem, cutoff: f64) -> Result<(f64, Vec<Sector>, u64)> {
    problem.validate()?;
    let Temperature::Finite { beta } = problem.temperature else {
        return Err(invalid(
            "wannier.solver.temperature",
            "a thermal solve needs a finite temperature".into(),
        ));
    };
    if !(cutoff.is_finite() && (0.0..1.0).contains(&cutoff)) {
        return Err(invalid(
            "wannier.solver.cutoff",
            format!("the Boltzmann cutoff must lie in [0, 1), got {cutoff:e}"),
        ));
    }
    let n = problem.orbitals();
    if n > THERMAL_MAX_ORBITALS {
        return Err(QError::Unsupported {
            what: format!(
                "exact diagonalisation of {n} orbitals at a finite temperature: every sector is \
                 diagonalised densely, up to {THERMAL_MAX_ORBITALS} orbitals"
            ),
            hint: Some("use a smaller bath or active space".into()),
        });
    }
    let sectors = match problem.particles {
        Particles::GrandCanonical => (0..=n)
            .flat_map(|alpha| (0..=n).map(move |beta| Sector { alpha, beta }))
            .collect(),
        Particles::Sector(sector) => {
            if problem.request.green.is_some() {
                return Err(QError::Unsupported {
                    what: "a Green's function of a fixed sector at a finite temperature".into(),
                    hint: Some(
                        "the thermal Lehmann sum weighs the states of the neighbouring sectors \
                         too, which a canonical ensemble does not hold; solve the problem \
                         grand-canonically"
                            .into(),
                    ),
                });
            }
            vec![sector]
        }
    };
    let mut squares = 0_u128;
    let mut largest = 0_u128;
    for &sector in &sectors {
        let d = dimension(n, sector)? as u128;
        squares += d * d;
        largest = largest.max(d);
    }
    // The eigenvectors of every sector, the dense matrix being diagonalised
    // and its sparse form, at most a row of the largest sector per entry.
    let bytes = (2 * squares + largest * largest * 3 / 2)
        .checked_mul(8)
        .and_then(|b| u64::try_from(b).ok())
        .ok_or_else(|| {
            invalid(
                "wannier.solver.problem",
                "workspace byte count overflow".into(),
            )
        })?;
    Ok((beta, sectors, bytes))
}

/// Solve a problem at a finite temperature by exact diagonalisation of every
/// sector of its ensemble: thermal averages over the states whose Boltzmann
/// probability reaches `cutoff`, and the Green's function as their Lehmann
/// sum (see the module docs).
///
/// # Errors
/// [`QError::InvalidInput`] for a malformed problem or settings, a problem at
/// zero temperature, a cutoff outside `[0, 1)` or integrals without the
/// chemists' symmetries; [`QError::Unsupported`] above
/// [`THERMAL_MAX_ORBITALS`] and for a Green's function of a fixed sector;
/// [`QError::Numeric`] for a Green's function that is not finite;
/// [`QError::MemoryExceeded`]; [`QError::Cancelled`].
#[allow(
    clippy::too_many_lines,
    reason = "one recipe: the spectra, the ensemble, the averages, the Lehmann sum, the terms"
)]
pub fn thermal(
    ctx: &Ctx,
    problem: &Problem,
    settings: EdSettings,
    cutoff: f64,
) -> Result<ThermalSolution> {
    let ctx = ctx.child("wannier/active_ed");
    ctx.check_cancelled()?;
    settings.validate()?;
    let (beta, sectors, bytes) = thermal_admit(problem, cutoff)?;
    let h = &problem.hamiltonian;
    check_symmetry(h)?;
    let n = problem.orbitals();
    let request = &problem.request;
    let _workspace = Reservation::new(&ctx, bytes)?;

    let mut spectra = Vec::with_capacity(sectors.len());
    for sector in sectors {
        ctx.check_cancelled()?;
        let matrix = sector_matrix(&ctx, h, sector_determinants(n, sector))?;
        let (energies, vectors) = linalg::eigh(&ctx, &densify(&matrix))?;
        spectra.push(SectorSpectrum {
            sector,
            matrix,
            energies,
            vectors,
        });
    }
    let lowest = spectra
        .iter()
        .flat_map(|s| s.energies.iter())
        .fold(f64::INFINITY, |m, &e| m.min(e));
    // Every sum runs sector by sector and level by level in one fixed order.
    let factor = |energy: f64| (-(energy - lowest) * beta).exp();
    let mut partition_function = 0.0;
    for spectrum in &spectra {
        for &energy in &spectrum.energies {
            partition_function += factor(energy);
        }
    }
    let (mut internal_energy, mut particles, mut discarded_weight) = (0.0, 0.0, 0.0);
    let mut states_total = 0;
    let mut kept: Vec<(usize, usize, f64)> = Vec::new();
    for (index, spectrum) in spectra.iter().enumerate() {
        let count = (spectrum.sector.alpha + spectrum.sector.beta) as f64;
        for (k, &energy) in spectrum.energies.iter().enumerate() {
            states_total += 1;
            let probability = factor(energy) / partition_function;
            internal_energy += probability * energy;
            particles += probability * count;
            if probability >= cutoff {
                kept.push((index, k, probability));
            } else {
                discarded_weight += probability;
            }
        }
    }
    let free_energy = lowest - partition_function.ln() / beta;

    // The eigen-residual of every state an average runs over.
    let mut residual = 0.0_f64;
    for &(index, k, _) in &kept {
        let spectrum = &spectra[index];
        let vector = spectrum.vectors.column(k);
        let mut applied = vec![0.0; vector.len()];
        spectrum.matrix.apply(vector, &mut applied);
        let mut norm = 0.0_f64;
        for (x, y) in applied.iter().zip(vector) {
            norm = norm.hypot(x - spectrum.energies[k] * y);
        }
        residual = residual.max(norm);
    }

    // The lowest states asked for, and the levels degenerate with the lowest.
    let mut order: Vec<(usize, usize)> = spectra
        .iter()
        .enumerate()
        .flat_map(|(index, s)| (0..s.energies.len()).map(move |k| (index, k)))
        .collect();
    order.sort_by(|a, b| {
        spectra[a.0].energies[a.1]
            .total_cmp(&spectra[b.0].energies[b.1])
            .then_with(|| a.cmp(b))
    });
    let mut states = Vec::with_capacity(request.states);
    for &(index, k) in order.iter().take(request.states) {
        let spectrum = &spectra[index];
        states.push(State {
            energy: spectrum.energies[k],
            sector: spectrum.sector,
            spin_squared: sci::spin_squared(
                &ctx,
                n,
                &spectrum.matrix.states,
                spectrum.vectors.column(k),
            )?,
        });
    }
    let window = settings.degeneracy_tolerance * lowest.abs().max(1.0);
    let mut ground_sectors = Vec::new();
    let mut degeneracy = 0;
    for spectrum in &spectra {
        let within = spectrum
            .energies
            .iter()
            .filter(|&&e| e - lowest <= window)
            .count();
        if within > 0 {
            ground_sectors.push(spectrum.sector);
            degeneracy += within;
        }
    }

    let one_rdm = if request.one_rdm {
        let mut gamma = vec![0.0; n * n];
        for &(index, k, probability) in &kept {
            let spectrum = &spectra[index];
            add_one_rdm(
                n,
                &spectrum.matrix.states,
                spectrum.vectors.column(k),
                probability,
                &mut gamma,
            )?;
        }
        let mut columns = vec![0.0; n * n];
        for p in 0..n {
            for q in 0..n {
                columns[q * n + p] = gamma[p * n + q];
            }
        }
        Some(Matrix::from_col_major(n, n, columns)?)
    } else {
        None
    };
    let mut double_occupancy = Vec::with_capacity(request.double_occupancy.len());
    for &p in &request.double_occupancy {
        let mut acc = 0.0;
        for &(index, k, probability) in &kept {
            let spectrum = &spectra[index];
            let mut pairs = 0.0;
            for (&state, amplitude) in spectrum
                .matrix
                .states
                .iter()
                .zip(spectrum.vectors.column(k))
            {
                if (state >> (2 * p)) & 3 == 3 {
                    pairs += amplitude * amplitude;
                }
            }
            acc += probability * pairs;
        }
        double_occupancy.push(acc);
    }

    let mut errors = vec![
        ErrorTerm {
            name: "solver.residual",
            value: Some(residual),
            unit: "energy",
            basis: Basis::Bound,
            detail: format!(
                "largest eigen-residual |H psi - E psi| over the {} states the thermal averages \
                 run over, from dense diagonalisations of every sector of the ensemble: by the \
                 Weinstein bound the distance from each energy to an eigenvalue",
                kept.len()
            ),
        },
        ErrorTerm {
            name: "thermal.boltzmann_cutoff",
            value: Some(discarded_weight),
            unit: "1",
            basis: Basis::Bound,
            detail: format!(
                "{} of {states_total} states have a Boltzmann probability of at least {cutoff:e} \
                 at beta = {beta}; the value is the total probability of the others, left out \
                 of every average. An average of an operator of norm |O| moves by at most that \
                 times |O| (one-body density matrix elements by twice it, double occupancies by \
                 it), and the Green's function by at most it over |Im z|. Z, the free energy, \
                 the internal energy and the entropy run over every state",
                kept.len()
            ),
        },
    ];

    let green = match &request.green {
        Some(wanted) => {
            let points = wanted.axis.points()?;
            let index: BTreeMap<(usize, usize), usize> = spectra
                .iter()
                .enumerate()
                .map(|(i, s)| ((s.sector.alpha, s.sector.beta), i))
                .collect();
            let mut values = vec![Complex::ZERO; points.len()];
            let mut norm_defect = 0.0_f64;
            for &(source, k, probability) in &kept {
                ctx.check_cancelled()?;
                let from = &spectra[source];
                let energy = from.energies[k];
                for sigma in 0..2 {
                    let mut norm = 0.0;
                    for (create, sign) in [(true, 1.0), (false, -1.0)] {
                        let Some(target) = neighbour(n, from.sector, sigma, create) else {
                            continue;
                        };
                        let to = &spectra[index[&(target.alpha, target.beta)]];
                        let mut start = vec![0.0; to.matrix.dimension()];
                        for (&state, amplitude) in
                            from.matrix.states.iter().zip(from.vectors.column(k))
                        {
                            if let Some((moved, phase)) =
                                ladder(state, 2 * wanted.orbital + sigma, create)
                            {
                                let slot =
                                    to.matrix.states.binary_search(&moved).map_err(|_| {
                                        numeric(
                                            "a ladder operator left the neighbouring sector".into(),
                                        )
                                    })?;
                                start[slot] += phase * amplitude;
                            }
                        }
                        for (m, &level) in to.energies.iter().enumerate() {
                            let overlap = dot(to.vectors.column(m), &start);
                            let weight = overlap * overlap;
                            if weight == 0.0 {
                                continue;
                            }
                            norm += weight;
                            let pole = Complex::real(sign * (level - energy));
                            let residue = 0.5 * probability * weight;
                            for (value, z) in values.iter_mut().zip(&points) {
                                *value += reciprocal(*z - pole).scale(residue);
                            }
                        }
                    }
                    norm_defect = norm_defect.max((norm - 1.0).abs());
                }
            }
            if values
                .iter()
                .any(|v| !(v.re.is_finite() && v.im.is_finite()))
            {
                return Err(numeric("the Green's function is not finite".into()));
            }
            let nearest = points.iter().fold(f64::INFINITY, |m, z| m.min(z.im.abs()));
            errors.push(ErrorTerm {
                name: "green.lehmann",
                value: Some(norm_defect),
                unit: "1",
                basis: Basis::Measured,
                detail: format!(
                    "the Lehmann sum over every eigenstate of the neighbouring sectors from each \
                     of the {} states kept; the value is the largest zeroth-moment defect of one \
                     state and spin. The states left out move G by at most {:.3e} at the point \
                     closest to the real axis",
                    kept.len(),
                    discarded_weight / nearest
                ),
            });
            Some(Green {
                orbital: wanted.orbital,
                points,
                values,
                exact: discarded_weight == 0.0,
                levels: 0,
                norm_defect,
            })
        }
        None => None,
    };
    ctx.check_cancelled()?;
    let largest_sector = spectra.iter().fold(0, |m, s| m.max(s.matrix.dimension()));
    Ok(ThermalSolution {
        solution: Solution {
            solver: IDENTITY,
            energy: lowest,
            states,
            sectors: ground_sectors,
            degeneracy,
            one_rdm,
            double_occupancy,
            green,
            largest_sector,
            errors,
        },
        thermal: Thermal {
            beta,
            partition_function,
            free_energy,
            internal_energy,
            entropy: beta * (internal_energy - free_energy),
            particles,
            states: states_total,
            kept: kept.len(),
            discarded_weight,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sparse sector Hamiltonian is the dense Slater–Condon matrix of
    /// `qemicore_corr::sci`, element by element, for a Hamiltonian with every
    /// kind of integral.
    #[test]
    fn the_sparse_sector_matrix_is_the_slater_condon_matrix() {
        let ctx = Ctx::new();
        let n = 4;
        let mut one_body = Matrix::zeros(n, n);
        for p in 0..n {
            for q in 0..=p {
                let value = ((1 + p * 3 + q * 5) as f64 * 0.83).sin();
                one_body.set(p, q, value);
                one_body.set(q, p, value);
            }
        }
        let mut two_body = vec![0.0; n * n * n * n];
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let (a, b) = (p.min(q) + n * p.max(q), r.min(s) + n * r.max(s));
                        let key = a.min(b) + n * n * a.max(b);
                        two_body[((p * n + q) * n + r) * n + s] = 0.3 * (key as f64 * 0.57).cos();
                    }
                }
            }
        }
        let h = ActiveHamiltonian {
            one_body,
            two_body,
            core_energy: 0.0,
        };
        for sector in [Sector { alpha: 2, beta: 2 }, Sector { alpha: 3, beta: 1 }] {
            let states = sector_determinants(n, sector);
            let dense = sci::hamiltonian_matrix(&ctx, &h, sector, &states).expect("dense");
            let sparse = sector_matrix(&ctx, &h, states).expect("sparse");
            let d = sparse.dimension();
            let mut unit = vec![0.0; d];
            let mut column = vec![0.0; d];
            for j in 0..d {
                unit[j] = 1.0;
                sparse.apply(&unit, &mut column);
                unit[j] = 0.0;
                for (i, value) in column.iter().enumerate() {
                    assert!((value - dense.get(i, j)).abs() < 1e-12, "{i} {j}");
                }
            }
        }
    }

    /// The implicit QL eigensolver against the closed form of the uniform
    /// chain, `2 cos(kπ/(n+1))`, with orthonormal vectors that diagonalise.
    #[test]
    fn the_tridiagonal_eigensolver_matches_the_uniform_chain() {
        let n = 9;
        let (values, vectors) = tridiagonal(&vec![0.0; n], &vec![1.0; n - 1]).expect("ql");
        for (k, value) in values.iter().enumerate() {
            let exact = 2.0 * ((n - k) as f64 * std::f64::consts::PI / (n + 1) as f64).cos();
            assert!((value - exact).abs() < 1e-13, "{k}: {value} vs {exact}");
        }
        for a in 0..n {
            for b in 0..n {
                let mut overlap = 0.0;
                for i in 0..n {
                    overlap += vectors[i * n + a] * vectors[i * n + b];
                }
                let target = if a == b { 1.0 } else { 0.0 };
                assert!((overlap - target).abs() < 1e-13);
            }
        }
        let (single, _) = tridiagonal(&[2.5], &[]).expect("one");
        assert_eq!(single, vec![2.5]);
    }

    /// Multiplet counting from `⟨S²⟩`.
    #[test]
    fn multiplets_are_counted_from_the_spin() {
        assert_eq!(multiplet(0.0), 1);
        assert_eq!(multiplet(0.75), 2);
        assert_eq!(multiplet(2.0), 3);
        assert_eq!(multiplet(0.4), 1);
    }
}
