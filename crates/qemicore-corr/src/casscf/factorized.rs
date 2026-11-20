//! CASSCF from three-index integral factors: no `nbf⁴` array and no `nmo⁴`
//! array.
//!
//! The dense method in [`crate::casscf`] takes the two-electron integrals as
//! the `nbf⁴` atomic-orbital array and transforms all `nmo⁴` of them every
//! macro-iteration. Both arrays are what stops it at
//! [`super::MAX_ORBITALS`]. Here the integrals arrive as factors,
//!
//! ```text
//! (μν|λσ) ≈ Σ_Q B^Q_μν B^Q_λσ
//! ```
//!
//! from a pivoted Cholesky decomposition or from density fitting, and
//! neither array is formed. The algorithm is the dense module's and not a
//! copy of it: the same macro-iteration loop, the same generalised Fock
//! matrix, gradient, orbital Hessian at fixed densities and trust-region
//! step, evaluated by the same functions. What differs is where they read
//! their integrals.
//!
//! # Which integrals the method contains
//!
//! With `q, s` any orbital and `m, k` occupied (core or active), the
//! densities vanish outside the occupied orbitals and so everything the
//! iteration needs is in two classes,
//!
//! ```text
//! J[q,s,m,k] = (qs|mk)        K[q,s,m,k] = (qm|ks)
//! ```
//!
//! each `o²n²` numbers for `o` occupied among `n` orbitals:
//!
//! | quantity | integrals | read from |
//! |---|---|---|
//! | core energy, folded active Hamiltonian | `(xy|zw)`, all occupied | `Σ_Q B_xy B_zw` |
//! | generalised Fock `F_pq` | `(qr|st)`, three occupied | `J` |
//! | orbital Hessian `Y_pqrs` | `(qm|ks)` and `(qs|mk)` | `K` and `J` |
//!
//! No term has more than two unoccupied indices, so no approximation of the
//! Hessian is needed to avoid an `n⁴` array: it is the dense module's exact
//! second derivative at fixed densities, and the two iterate alike.
//!
//! # How they are assembled
//!
//! Per evaluation, for `N` vectors over `nbf` basis functions:
//!
//! 1. `B^Q_px`, any orbital by occupied orbital, by two quarter
//!    transformations per vector: `O(N·nbf²·o + N·nbf·n·o)` time, `N·n·o`
//!    numbers. Its occupied–occupied block is made exactly symmetric by
//!    copying one triangle over the other.
//! 2. `K[q,s,m,k] = Σ_Q B^Q_qm B^Q_sk`: `O(N·n²o²)`.
//! 3. `J`: for each occupied pair `m ≥ k` the matrix `Σ_Q B^Q_mk B^Q_μν` over
//!    the basis functions, transformed to the orbitals:
//!    `O(N·o²·nbf² + o²·nbf²·n)`. `B^Q_qs` over two general orbitals is not
//!    formed.
//!
//! The Hessian is applied, not stored, by default
//! ([`super::OrbitalHessian`]): each product costs `O(n²o³ + n·o⁴)` and a
//! step takes a few tens of them, against `O(o⁴n²)` for the stored form's
//! intermediate and the cube of the rotation count for its
//! diagonalisation.
//!
//! # What is stored, and what is not
//!
//! | quantity | size | where |
//! |---|---|---|
//! | `B^Q_px` and its pair-major copy | `2·N·n·o` | transient, per evaluation |
//! | `J`, `K` at the current and the trial orbitals | `4·o²n²` | throughout |
//! | Krylov basis and images, one product's scratch | `92·r + n² + 4·n·o + 2·o⁴ + 2·t·o³` | per macro-iteration |
//! | Hessian, eigenvectors, eigensolver | `4·r²` for `r` rotations | **never** by default; stored form only |
//! | Hessian intermediate | `o²n²` | **never** by default; stored form only |
//! | `(pq|rs)` over the orbitals | `nmo⁴` | **never** |
//! | `(μν|λσ)` | `nbf⁴` | **never** |
//!
//! `o²n²` is not a small array and grows as the fourth power of the system:
//! it is `(o/n)²` of the dense one. With the Hessian applied it is the
//! ceiling, through [`MAX_WORKSPACE_BYTES`]: for a CAS(6,6) with six rotated
//! core orbitals, four fitting vectors per basis function and eight
//! threads that is 831 orbitals, where the stored Hessian's
//! [`super::MAX_ROTATIONS`] stopped the same problem at 179 (a unit test
//! below computes both). The caller's factors, `N·nbf²`, are not in the
//! workspace and at that size are far larger than it.
//!
//! # Integral symmetry
//!
//! The dense module measures the permutational symmetry of the transformed
//! integrals and replaces them by the mean of their images when the
//! transformation's rounding broke it ([`crate::ao2mo::symmetry`]). Here
//! there is nothing to measure: the active integrals are
//! `Σ_Q B^Q_tu B^Q_vw` with `B^Q_tu = B^Q_ut` exactly, and the sum over `Q`
//! is taken in one order, so all eight images are the same floating-point
//! number. The result carries no symmetrisation record for that reason, and
//! a test compares the images bit for bit.
//!
//! # The error the factors carry
//!
//! With factors that reproduce the integrals to rounding this is the dense
//! result (tested to `1e-9` Eh). With coarser factors it is CASSCF of the
//! Hamiltonian they describe: the orbitals are stationary for *that*
//! Hamiltonian, and the difference from the exact one is the factorisation
//! term of the budget — the heuristic of [`crate::cc::factorized`], under
//! the same label, counted per occupied orbital (core and active) because
//! the whole electronic energy is built from the factors here, not only a
//! correlation energy.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::Budget;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use super::orbital::{self, Layout};
use super::rdm::Occupied;
use super::{
    AveragedState, DENSITY_ENERGY_TOLERANCE, Evaluated, Form, Iteration, LeadingDeterminant,
    ORTHONORMALITY_TOLERANCE, OrbitalGradient, OrbitalHessian, Problem, RelaxedCheck, Settings,
    StateAverage, invalid, numeric,
};
use crate::active::{ActiveHamiltonian, ActiveSpace};
use crate::ao2mo;
use crate::casci::{self, OneParticleDensity, Sector};
use crate::cc::factorized::{Factorization, Factors};

pub(crate) mod factors;

/// Largest workspace, in bytes, the factorised method is admitted for: the
/// ceiling of [`crate::cc::factorized`], for the reason given there.
pub const MAX_WORKSPACE_BYTES: u64 = crate::cc::factorized::MAX_WORKSPACE_BYTES;

/// The factorised Hamiltonian, the starting orbitals and the electron count.
///
/// The counterpart of [`super::Reference`] with the `nbf⁴` array replaced by
/// [`Factors`].
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// One-electron Hamiltonian, `nbf × nbf`, symmetric.
    pub core_hamiltonian: &'a Matrix<f64>,
    /// Overlap matrix, `nbf × nbf`, symmetric.
    pub overlap: &'a Matrix<f64>,
    /// The two-electron integrals, factorised. Every two-electron term —
    /// the core's mean field, the active Hamiltonian, the gradient and the
    /// Hessian — is built from these, so a fit should be over a set made
    /// for Coulomb and exchange matrices (a `JKFIT` set).
    pub factors: Factors<'a>,
    /// Starting orbitals, `nbf × nmo`, in columns, orthonormal in `overlap`.
    pub coefficients: &'a Matrix<f64>,
    /// Electrons in the molecule: twice the core orbitals plus the active
    /// electrons.
    pub electrons: usize,
    /// Nuclear repulsion, or whatever constant completes the total energy.
    pub nuclear_repulsion: f64,
}

/// The sizes a factorised workspace is counted from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dimensions {
    /// Atomic-orbital basis functions.
    pub basis_functions: usize,
    /// Molecular orbitals.
    pub orbitals: usize,
    /// Core orbitals, frozen ones included.
    pub core: usize,
    /// Active orbitals.
    pub active: usize,
    /// Core orbitals that are not rotated.
    pub frozen_core: usize,
    /// Vectors in the factorisation.
    pub vectors: usize,
}

/// What a factorised CASSCF calculation produced.
///
/// The fields of [`super::CasscfResult`] with the same meanings, without
/// the all-orbital `nmo⁴` integrals and their symmetry record — the
/// perturbation theories take the factors instead
/// ([`crate::mrpt::factorized`]) — and with what the factors say about
/// themselves.
#[derive(Debug, Clone)]
pub struct FactorizedCasscf {
    /// Total energy: electronic plus the caller's nuclear repulsion.
    pub energy_total: f64,
    /// Electronic energy, core and active together.
    pub energy_electronic: f64,
    /// Energy of the closed core alone.
    pub energy_core: f64,
    /// Eigenvalue of the active Hamiltonian, the core's mean field included
    /// in its one-body term.
    pub energy_active: f64,
    /// The nuclear repulsion as supplied.
    pub energy_nuclear: f64,
    /// Optimised orbitals, `nbf × nmo`, each column in the position it had
    /// in the input.
    pub coefficients: Matrix<f64>,
    /// The partition, as supplied.
    pub space: ActiveSpace,
    /// The active sector, as supplied.
    pub sector: Sector,
    /// Core orbitals that were not rotated.
    pub frozen_core: usize,
    /// The active Hamiltonian in the optimised orbitals, core folded in,
    /// from the factors. Its two-electron integrals have the eight-fold
    /// permutational symmetry exactly.
    pub active_hamiltonian: ActiveHamiltonian,
    /// The active wavefunction in the optimised active orbitals: for a state
    /// average, the lowest state's.
    pub wavefunction: casci::Reference,
    /// The determinants of largest weight, largest first.
    pub leading_determinants: Vec<LeadingDeterminant>,
    /// `⟨S²⟩` of the active wavefunction.
    pub spin_squared: f64,
    /// Active one-particle density by spin.
    pub density: OneParticleDensity,
    /// Spin-summed active two-particle density, flat `m⁴`, in the convention
    /// of [`super::two_particle_density`].
    pub two_particle_density: Vec<f64>,
    /// Natural orbitals of the active space, `nbf × m`, by descending
    /// occupation.
    pub natural_orbitals: Matrix<f64>,
    /// Their occupations, between 0 and 2, descending.
    pub natural_occupations: Vec<f64>,
    /// Norm of the orbital gradient at the returned orbitals, in the
    /// factorised Hamiltonian.
    pub gradient_norm: f64,
    /// Smallest eigenvalue of the orbital Hessian there, or `None` when no
    /// rotation exists.
    pub lowest_curvature: Option<f64>,
    /// Non-redundant orbital rotations optimised.
    pub rotations: usize,
    /// Largest deviation of `CᵀSC` from the identity over the whole run.
    pub orthonormality_error: f64,
    /// Macro-iterations performed.
    pub iterations: u32,
    /// Every macro-iteration, in order.
    pub history: Vec<Iteration>,
    /// The factors' own error measure. The integral bound, for Cholesky
    /// factors, is over every integral among the returned orbitals.
    pub factorization: Factorization,
    /// The storage the calculation was admitted for, [`workspace_bytes`].
    pub workspace_bytes: u64,
    /// Error budget contribution: the convergence term of the
    /// dense method and the factorisation term, both heuristics.
    pub budget: Budget,
    /// Every state of a state average ([`run_state_averaged`]), as
    /// [`super::CasscfResult::state_average`]; `None` for [`run`].
    pub state_average: Option<Vec<AveragedState>>,
    /// The relaxed-Hessian check of a state average, as
    /// [`super::CasscfResult::relaxed`]; `None` for [`run`].
    pub relaxed: Option<RelaxedCheck>,
}

/// The matrices of a reference agree in shape, are finite and symmetric.
/// Returns the orbital count. The conditions of the dense module, without
/// its integral array and its orbital ceiling.
fn check_reference(reference: &Reference<'_>) -> Result<usize> {
    let nbf = reference.coefficients.rows();
    let nmo = reference.coefficients.cols();
    let square = |m: &Matrix<f64>| m.rows() == nbf && m.cols() == nbf;
    if nbf == 0 || nmo == 0 || nmo > nbf {
        return Err(invalid(
            "corr.casscf.coefficients",
            format!("{nmo} orbitals over {nbf} basis functions is not an orbital set"),
        ));
    }
    if !square(reference.core_hamiltonian) || !square(reference.overlap) {
        return Err(invalid(
            "corr.casscf",
            format!("the one-electron matrices are not {nbf}x{nbf}"),
        ));
    }
    if !(reference.core_hamiltonian.all_finite()
        && reference.overlap.all_finite()
        && reference.coefficients.all_finite()
        && reference.nuclear_repulsion.is_finite())
    {
        return Err(invalid(
            "corr.casscf",
            "a matrix or the nuclear repulsion is not finite".into(),
        ));
    }
    let symmetric = |m: &Matrix<f64>| m.is_symmetric(1e-10 * m.max_abs().max(1.0));
    if !symmetric(reference.core_hamiltonian) || !symmetric(reference.overlap) {
        return Err(invalid(
            "corr.casscf",
            "the core Hamiltonian or the overlap is not symmetric".into(),
        ));
    }
    Ok(nmo)
}

/// The three parts of the admitted storage, in bytes: what is held across
/// macro-iterations, the largest transient of one evaluation, and the nested
/// configuration solver.
fn storage(
    dimensions: Dimensions,
    sector: Sector,
    threads: usize,
    stored: bool,
    states: usize,
    ci: casci::Solver,
) -> Result<[u64; 3]> {
    let overflow = || invalid("corr.casscf", "workspace byte count overflow".into());
    let Dimensions {
        basis_functions,
        orbitals,
        core,
        active,
        frozen_core,
        vectors,
    } = dimensions;
    if core + active > orbitals || frozen_core > core {
        return Err(invalid(
            "corr.casscf",
            "the partition does not fit the orbital count".into(),
        ));
    }
    let rotations = (core - frozen_core) * (orbitals - core) + active * (orbitals - core - active);
    let (n, o, m, r) = (
        orbitals as u128,
        (core + active) as u128,
        active as u128,
        rotations as u128,
    );
    let (nbf, nv, t) = (basis_functions as u128, vectors as u128, threads as u128);
    let form = if stored {
        Form::Stored
    } else {
        Form::Applied(threads)
    };
    let count = || -> Option<(u128, u128)> {
        let o2n2 = o.checked_mul(o)?.checked_mul(n.checked_mul(n)?)?;
        let o4 = o.checked_pow(4)?;
        let retained = o2n2
            .checked_mul(4)?
            .checked_add(o4.checked_mul(2)?)?
            .checked_add(super::hessian_doubles(form, n, o, r)?)?
            .checked_add(m.checked_pow(4)?.checked_mul(4)?)?
            .checked_add(nbf.checked_mul(n)?.checked_mul(4)?)?;
        let three = nv.checked_mul(n.checked_mul(o)?)?;
        let pairs = o.checked_mul(o + 1)? / 2;
        let transient = three
            .checked_mul(2)?
            .checked_add(nv.checked_mul(o.checked_mul(o)?)?)?
            .checked_add(o4)?
            .checked_add(pairs.checked_mul(n.checked_mul(n)?)?)?
            .checked_add(
                t.checked_mul(
                    nbf.checked_mul(nbf)?
                        .checked_add(nbf.checked_mul(n)?)?
                        .checked_add(nbf.checked_mul(o)?)?,
                )?,
            )?
            .checked_add(nbf.checked_mul(n.checked_add(o)?)?)?;
        Some((retained, transient))
    };
    let (retained, transient) = count().ok_or_else(overflow)?;
    let bytes = |doubles: u128| -> Option<u64> {
        let bytes = doubles.checked_mul(8)?.checked_add((1 << 20) - 1)?;
        u64::try_from((bytes >> 20) << 20).ok()
    };
    let solver = super::solver_bytes(active, sector, states, ci)?
        .checked_add(super::states_bytes(active, sector, states, ci)?)
        .ok_or_else(overflow)?;
    Ok([
        bytes(retained).ok_or_else(overflow)?,
        bytes(transient).ok_or_else(overflow)?,
        solver,
    ])
}

/// Peak storage a factorised CASSCF calculation with the applied Hessian —
/// the default here — is admitted for, in bytes.
///
/// In doubles, for `n` orbitals of which `o` are occupied (core plus active)
/// and `m` active, `r` rotations, `nbf` basis functions, `N` vectors and `t`
/// threads:
///
/// - held across macro-iterations: the classes `J` and `K` at the current
///   and the trial orbitals, `4·o²n²`; two `o⁴` densities; four `m⁴` and
///   four `nbf·n`; and the applied Hessian's Krylov basis, its images and
///   one product's scratch, `(2·40 + 12)·r + 5·40² + n² + 4·n·o + 2·o⁴ +
///   2·t·o³` (40 is the most basis vectors held);
/// - per evaluation: the factors over orbital-by-occupied pairs in both
///   layouts `2·N·n·o`, their occupied block `N·o²`, the occupied integrals
///   `o⁴`, the Coulomb class by occupied pair `½o(o+1)·n²`, and
///   `t·(nbf² + nbf·n + nbf·o)` of scratch;
/// - the larger of the configuration solver's and the density contraction's
///   own workspaces.
///
/// Each part is rounded up to a mebibyte. The caller's factors, `N·nbf²`,
/// are additional. There is no `n⁴` and no `nbf⁴` term, and no term in the
/// square of the rotation count.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an impossible partition or sector or
/// an overflowing count, and propagates the determinant ceiling of
/// [`casci::dimension`].
pub fn workspace_bytes(dimensions: Dimensions, sector: Sector, threads: usize) -> Result<u64> {
    workspace_bytes_for(dimensions, sector, threads, OrbitalHessian::Applied)
}

/// [`workspace_bytes`] for a chosen form of the Hessian.
/// [`OrbitalHessian::Stored`] replaces the applied form's terms by the
/// Hessian intermediate `o²n²` and four `r²` for the Hessian, its
/// eigenvectors and the eigensolver; [`OrbitalHessian::Automatic`] is the
/// applied form, this entry point's default.
///
/// # Errors
/// As [`workspace_bytes`].
pub fn workspace_bytes_for(
    dimensions: Dimensions,
    sector: Sector,
    threads: usize,
    hessian: OrbitalHessian,
) -> Result<u64> {
    state_averaged_workspace_bytes(dimensions, sector, threads, hessian, 1)
}

/// [`workspace_bytes_for`] for a [`run_state_averaged`] over `states`
/// states: beside the single-state figure, each state's vector, its
/// densities and their weighted sums, as for the dense module
/// ([`super::state_averaged_workspace_bytes`]).
///
/// # Errors
/// As [`workspace_bytes`].
pub fn state_averaged_workspace_bytes(
    dimensions: Dimensions,
    sector: Sector,
    threads: usize,
    hessian: OrbitalHessian,
    states: usize,
) -> Result<u64> {
    state_averaged_workspace_bytes_with(
        dimensions,
        sector,
        threads,
        hessian,
        states,
        casci::Solver::Dense,
    )
}

/// [`state_averaged_workspace_bytes`] for the configuration solver `ci`
/// names ([`Settings::ci`]): with the direct solver the determinant
/// matrix's term is [`casci::direct::workspace_bytes`] and no determinant
/// ceiling applies below the direct solver's addressing, as for the dense
/// module ([`super::workspace_bytes_with`]).
///
/// # Errors
/// As [`workspace_bytes`]; with [`casci::Solver::Dense`] the determinant
/// ceiling of [`casci::dimension`].
pub fn state_averaged_workspace_bytes_with(
    dimensions: Dimensions,
    sector: Sector,
    threads: usize,
    hessian: OrbitalHessian,
    states: usize,
    ci: casci::Solver,
) -> Result<u64> {
    let [retained, transient, solver] = storage(
        dimensions,
        sector,
        threads,
        hessian.stores(false),
        states,
        ci,
    )?;
    retained
        .checked_add(transient)
        .and_then(|x| x.checked_add(solver))
        .ok_or_else(|| invalid("corr.casscf", "workspace byte count overflow".into()))
}

/// Everything known at one set of orbitals.
struct Point {
    /// Orbitals in the internal column order.
    coefficients: Matrix<f64>,
    /// One-electron integrals over them.
    h: Matrix<f64>,
    /// `(qs|mk)` at `((q·n + s)·o + m)·o + k`.
    coulomb: Vec<f64>,
    /// `(qm|ks)` at the same position.
    exchange: Vec<f64>,
    active: ActiveHamiltonian,
    /// The state, or the lowest state of an average.
    state: casci::Reference,
    /// Every state of an average with its weight; `None` for one state.
    roots: Option<Vec<(f64, casci::SpinRoot)>>,
    /// The state's densities, or the weighted sums of an average's.
    spin_density: OneParticleDensity,
    gamma: Vec<f64>,
    density: Occupied,
    fock: Vec<f64>,
    gradient: Vec<f64>,
    gradient_norm: f64,
    /// Electronic energy: the state's, or the weighted sum.
    electronic: f64,
    /// Largest deviation of `CᵀSC` from the identity.
    orthonormality: f64,
}

impl Evaluated for Point {
    fn coefficients(&self) -> &Matrix<f64> {
        &self.coefficients
    }

    fn electronic(&self) -> f64 {
        self.electronic
    }

    fn gradient(&self) -> &[f64] {
        &self.gradient
    }

    fn gradient_norm(&self) -> f64 {
        self.gradient_norm
    }

    fn orthonormality(&self) -> f64 {
        self.orthonormality
    }

    fn hessian(&self, ctx: &Ctx, rotations: &[(usize, usize)]) -> Result<Matrix<f64>> {
        let (n, o) = (self.h.rows(), self.density.n);
        let at = |q: usize, s: usize, m: usize, k: usize| ((q * n + s) * o + m) * o + k;
        orbital::hessian_with(
            ctx,
            &self.h,
            &self.density,
            &self.fock,
            rotations,
            |q, m, k, s| self.exchange[at(q, s, m, k)],
            |q, s, m, k| self.coulomb[at(q, s, m, k)],
        )
    }

    fn hessian_product(
        &self,
        ctx: &Ctx,
        rotations: &[(usize, usize)],
        x: &[f64],
    ) -> Result<Vec<f64>> {
        let (n, o) = (self.h.rows(), self.density.n);
        let at = |q: usize, s: usize, m: usize, k: usize| ((q * n + s) * o + m) * o + k;
        orbital::hessian_product_with(
            ctx,
            &self.h,
            &self.density,
            &self.fock,
            rotations,
            x,
            |q, m, k, s| self.exchange[at(q, s, m, k)],
            |q, s, m, k| self.coulomb[at(q, s, m, k)],
        )
    }

    fn hessian_diagonal(&self, ctx: &Ctx, rotations: &[(usize, usize)]) -> Result<Vec<f64>> {
        let (n, o) = (self.h.rows(), self.density.n);
        let at = |q: usize, s: usize, m: usize, k: usize| ((q * n + s) * o + m) * o + k;
        orbital::hessian_diagonal_with(
            ctx,
            &self.h,
            &self.density,
            &self.fock,
            rotations,
            |q, m, k, s| self.exchange[at(q, s, m, k)],
            |q, s, m, k| self.coulomb[at(q, s, m, k)],
        )
    }

    fn active(&self) -> &ActiveHamiltonian {
        &self.active
    }

    fn states(&self) -> Vec<(f64, &casci::Reference)> {
        super::weighted_states(&self.state, self.roots.as_ref())
    }

    fn spin_selected(&self) -> bool {
        self.roots.is_some()
    }

    fn active_derivative(&self, layout: Layout, generator: &Matrix<f64>) -> ActiveHamiltonian {
        let (n, o) = (self.h.rows(), self.density.n);
        // (tq|rs) with one general index: the Coulomb class holds them all.
        let (one, two) =
            super::coupled::occupied_derivative(&self.h, layout, generator, |t, q, r, s| {
                self.coulomb[((t * n + q) * o + r) * o + s]
            });
        super::fold_core(
            &one,
            &two,
            Layout {
                orbitals: o,
                ..layout
            },
        )
    }

    fn response_gradient(
        &self,
        ctx: &Ctx,
        rotations: &[(usize, usize)],
        density: &Occupied,
    ) -> Result<Vec<f64>> {
        let (n, o) = (self.h.rows(), self.density.n);
        let fock = orbital::generalized_fock_with(ctx, &self.h, density, |q, r, s| {
            &self.coulomb[((q * n + r) * o + s) * o..][..o]
        })?;
        Ok(orbital::gradient(&fock, n, rotations))
    }
}

/// The integrals of one evaluation.
struct Classes {
    /// `(xy|zw)` over the occupied orbitals, flat `o⁴`, with the eight-fold
    /// symmetry exact.
    occupied: Vec<f64>,
    /// `(qs|mk)` at `((q·n + s)·o + m)·o + k`.
    coulomb: Vec<f64>,
    /// `(qm|ks)` at the same position.
    exchange: Vec<f64>,
}

/// `Σ_k a_k b_k`, serially in index order.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0;
    for (x, y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

/// Assemble the three integral classes at `coefficients` (internal column
/// order, the first `o` columns occupied) from the factors.
fn classes(
    ctx: &Ctx,
    factors: &Factors<'_>,
    coefficients: &Matrix<f64>,
    o: usize,
) -> Result<Classes> {
    let (nbf, n, vectors) = (coefficients.rows(), coefficients.cols(), factors.vectors);
    let all: Vec<usize> = (0..n).collect();
    let general = factors::columns(coefficients, &all);
    let occupied = factors::columns(coefficients, &all[..o]);
    let mut block = factors::transform(ctx, factors, &general, n, &occupied, o)?;
    // The occupied–occupied block is symmetric to the transformation's
    // rounding; one triangle is copied over the other so that it is
    // symmetric exactly, and with it every integral assembled from it.
    let mut pairs = Vec::with_capacity(vectors * o * o);
    for vector in block.chunks_mut((n * o).max(1)).take(vectors) {
        for x in 0..o {
            for y in 0..x {
                vector[x * o + y] = vector[y * o + x];
            }
        }
        pairs.extend_from_slice(&vector[..o * o]);
    }
    let occupied_integrals = factors::gram(ctx, vectors, &pairs, o * o, &pairs, o * o)?;

    let by_pair = factors::pair_major(&block, vectors, n * o);
    drop(block);
    let mut exchange = vec![0.0; n * n * o * o];
    if !exchange.is_empty() {
        exchange
            .par_chunks_mut(n * o * o)
            .enumerate()
            .try_for_each(|(q, slab)| -> Result<()> {
                ctx.check_cancelled()?;
                for s in 0..n {
                    for m in 0..o {
                        let left = &by_pair[(q * o + m) * vectors..][..vectors];
                        for k in 0..o {
                            let right = &by_pair[(s * o + k) * vectors..][..vectors];
                            slab[(s * o + m) * o + k] = dot(left, right);
                        }
                    }
                }
                Ok(())
            })?;
    }
    drop(by_pair);

    // One task per occupied pair m ≥ k: Σ_Q B^Q_mk B^Q_μν over the basis
    // functions, then to the orbitals.
    let list: Vec<(usize, usize)> = (0..o).flat_map(|m| (0..=m).map(move |k| (m, k))).collect();
    let mut by_occupied = vec![0.0; list.len() * n * n];
    if !by_occupied.is_empty() {
        by_occupied
            .par_chunks_mut(n * n)
            .zip(list.par_iter())
            .try_for_each_init(
                || (vec![0.0; nbf * nbf], vec![0.0; nbf * n]),
                |(ao, half), (out, &(m, k))| -> Result<()> {
                    ctx.check_cancelled()?;
                    ao.fill(0.0);
                    for (q, vector) in factors.data.chunks(nbf * nbf).enumerate() {
                        let weight = pairs[q * o * o + m * o + k];
                        for (acc, b) in ao.iter_mut().zip(vector) {
                            *acc += weight * b;
                        }
                    }
                    half.fill(0.0);
                    for mu in 0..nbf {
                        let row = &mut half[mu * n..(mu + 1) * n];
                        for (nu, &j) in ao[mu * nbf..(mu + 1) * nbf].iter().enumerate() {
                            for (acc, c) in row.iter_mut().zip(&general[nu * n..(nu + 1) * n]) {
                                *acc += j * c;
                            }
                        }
                    }
                    for q in 0..n {
                        let row = &mut out[q * n..(q + 1) * n];
                        for mu in 0..nbf {
                            let c = general[mu * n + q];
                            for (acc, h) in row.iter_mut().zip(&half[mu * n..(mu + 1) * n]) {
                                *acc += c * h;
                            }
                        }
                    }
                    Ok(())
                },
            )?;
    }
    let mut coulomb = vec![0.0; n * n * o * o];
    for (index, &(m, k)) in list.iter().enumerate() {
        let source = &by_occupied[index * n * n..(index + 1) * n * n];
        for (qs, value) in source.iter().enumerate() {
            coulomb[qs * o * o + m * o + k] = *value;
            coulomb[qs * o * o + k * o + m] = *value;
        }
    }
    if !(coulomb.iter().all(|x| x.is_finite()) && exchange.iter().all(|x| x.is_finite())) {
        return Err(numeric(
            "an integral assembled from the factors is not finite".into(),
        ));
    }
    Ok(Classes {
        occupied: occupied_integrals,
        coulomb,
        exchange,
    })
}

/// Everything at one set of orbitals: the dense module's evaluation, with
/// the integrals assembled from the factors.
fn evaluate(
    ctx: &Ctx,
    reference: &Reference<'_>,
    problem: &Problem,
    sector: Sector,
    average: Option<&StateAverage>,
    coefficients: Matrix<f64>,
) -> Result<Point> {
    ctx.check_cancelled()?;
    let layout = problem.layout;
    let (n, o) = (layout.orbitals, layout.occupied());
    let orthonormality = super::orthonormality(reference.overlap, &coefficients)?;
    if orthonormality.is_nan() || orthonormality > ORTHONORMALITY_TOLERANCE {
        return Err(numeric(format!(
            "the rotated orbitals are not orthonormal: max |CᵀSC − 1| = {orthonormality:e}"
        )));
    }
    let Classes {
        occupied,
        coulomb,
        exchange,
    } = classes(ctx, &reference.factors, &coefficients, o)?;
    let h = ao2mo::one_electron(reference.core_hamiltonian, &coefficients)?;
    // The folding reads integrals among occupied orbitals only: the dense
    // module's function, on the occupied block as if it were every orbital.
    let active = super::fold_core(
        &h,
        &occupied,
        Layout {
            orbitals: o,
            ..layout
        },
    );
    drop(occupied);
    // The dense module's solver: the lowest state, or the states of the
    // average with their weighted densities.
    let super::Solved {
        state,
        roots,
        spin_density,
        gamma,
        electronic,
    } = super::solve(ctx, &active, sector, average, problem.ci)?;
    let summed = spin_density.alpha.axpy(1.0, &spin_density.beta)?;
    let density = Occupied::assemble(layout.core, &summed, &gamma);
    let fock = orbital::generalized_fock_with(ctx, &h, &density, |q, r, s| {
        &coulomb[((q * n + r) * o + s) * o..][..o]
    })?;
    let from_densities = orbital::density_energy(&h, &fock, &density);
    let scale = electronic.abs().max(1.0);
    let gap = (from_densities - electronic).abs();
    if gap.is_nan() || gap > DENSITY_ENERGY_TOLERANCE * scale {
        return Err(numeric(format!(
            "the energy of the densities, {from_densities:.12}, is not the eigenvalue of the \
             configuration solver, {electronic:.12}"
        )));
    }
    let gradient = orbital::gradient(&fock, n, &problem.rotations);
    let mut squared = 0.0;
    for value in &gradient {
        squared += value * value;
    }
    let gradient_norm = squared.sqrt();
    if !gradient_norm.is_finite() {
        return Err(numeric("the orbital gradient is not finite".into()));
    }
    Ok(Point {
        coefficients,
        h,
        coulomb,
        exchange,
        active,
        state,
        roots,
        spin_density,
        gamma,
        density,
        fock,
        gradient,
        gradient_norm,
        electronic,
        orthonormality,
    })
}

/// The problem checked, its storage admitted and reserved.
struct Admitted<'c> {
    problem: Problem,
    bytes: u64,
    _workspace: Reservation<'c>,
}

/// Check the reference, the partition and the factors; refuse above the
/// ceiling; admit and reserve the workspace for the Hessian stored or not.
fn admit<'c>(
    ctx: &'c Ctx,
    reference: &Reference<'_>,
    space: &ActiveSpace,
    sector: Sector,
    frozen_core: usize,
    stored: bool,
    states: usize,
    ci: casci::Solver,
    optimizer: super::Optimizer,
) -> Result<Admitted<'c>> {
    let nmo = check_reference(reference)?;
    let problem = super::check_partition(nmo, reference.electrons, space, sector, frozen_core, ci)?;
    if stored {
        super::check_stored_rotations(problem.rotations.len())?;
    }
    let nbf = reference.coefficients.rows();
    let layout = problem.layout;
    let dimensions = Dimensions {
        basis_functions: nbf,
        orbitals: nmo,
        core: layout.core,
        active: layout.active,
        frozen_core: layout.frozen,
        vectors: reference.factors.vectors,
    };
    let [retained, transient, solver] = storage(
        dimensions,
        sector,
        rayon::current_num_threads(),
        stored,
        states,
        ci,
    )?;
    let overflow = || invalid("corr.casscf", "workspace byte count overflow".into());
    // Beside the default iteration's arrays, what the optimiser holds: both
    // zero for the default one, so its figure is what it always was.
    let [extra, nested] =
        super::optimizer_bytes(optimizer, layout, problem.rotations.len(), sector, ci)?;
    let own = retained
        .checked_add(transient)
        .and_then(|bytes| bytes.checked_add(extra))
        .ok_or_else(overflow)?;
    let bytes = own
        .checked_add(solver)
        .and_then(|bytes| bytes.checked_add(nested))
        .ok_or_else(overflow)?;
    if bytes > MAX_WORKSPACE_BYTES {
        return Err(QError::Unsupported {
            what: format!(
                "factorised CASSCF over {nmo} orbitals ({} occupied) and {} vectors: a \
                 workspace of {bytes} bytes; the ceiling is {MAX_WORKSPACE_BYTES}",
                layout.occupied(),
                reference.factors.vectors
            ),
            hint: Some(
                if stored {
                    "no n^4 array is formed, but two classes of o^2 n^2 integrals and the \
                     stored Hessian are; freeze core orbitals, use a smaller basis, or apply \
                     the Hessian (OrbitalHessian::Applied)"
                } else {
                    "no n^4 array is formed and the Hessian is applied, not stored, but two \
                     classes of o^2 n^2 integrals are held; freeze core orbitals or use a \
                     smaller basis"
                }
                .into(),
            ),
        });
    }
    ctx.memory().check(bytes)?;
    let workspace = Reservation::new(ctx, own)?;
    factors::check(ctx, &reference.factors, nbf)?;
    Ok(Admitted {
        problem,
        bytes,
        _workspace: workspace,
    })
}

/// The orbital gradient of the CASCI energy of the factorised Hamiltonian at
/// the supplied orbitals, without optimising anything: the counterpart of
/// [`super::orbital_gradient`].
///
/// # Errors
/// The refusals of [`run`] for the reference, the factors, the partition and
/// the sector; memory admission and cancellation.
pub fn orbital_gradient(
    ctx: &Ctx,
    reference: &Reference<'_>,
    space: &ActiveSpace,
    sector: Sector,
    frozen_core: usize,
) -> Result<OrbitalGradient> {
    let ctx = ctx.child("corr/casscf/factorized");
    ctx.check_cancelled()?;
    let admitted = admit(
        &ctx,
        reference,
        space,
        sector,
        frozen_core,
        false,
        1,
        casci::Solver::Dense,
        super::Optimizer::FixedDensity,
    )?;
    let problem = &admitted.problem;
    let start = super::starting_orbitals(reference.overlap, reference.coefficients, problem)?;
    let point = evaluate(&ctx, reference, problem, sector, None, start)?;
    Ok(OrbitalGradient {
        energy: point.electronic + reference.nuclear_repulsion,
        rotations: problem
            .rotations
            .iter()
            .map(|&(a, p)| (problem.order[a], problem.order[p]))
            .collect(),
        values: point.gradient,
    })
}

/// State-specific CASSCF for the lowest state of `sector` in the active
/// orbitals of `space`, from three-index factors.
///
/// As [`super::run`]: the same partition conventions, the same settings, the
/// same convergence conditions and the same refusal to return an energy from
/// unconverged orbitals. The orbitals returned are stationary for the
/// Hamiltonian the factors describe.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for matrices that disagree in shape or
/// are not finite or symmetric, starting orbitals that are not orthonormal,
/// a partition that repeats or misnames an orbital, a sector that does not
/// match the declared active electrons, an electron count the partition does
/// not reproduce, settings out of range, and factors that are not finite,
/// not symmetric, or do not match the basis or their stated origin;
/// [`QError::Unsupported`] above [`super::MAX_ROTATIONS`] with the stored
/// Hessian, the determinant ceiling of [`crate::casci`] or
/// [`MAX_WORKSPACE_BYTES`], and for factors that are linearly dependent by
/// count; [`QError::MemoryExceeded`] when [`workspace_bytes_for`] the form
/// chosen does not fit the budget; [`QError::Numeric`] when the
/// iteration does not converge within `max_iterations` or no step lowers the
/// energy — the message then carries the history — and when the densities
/// fail their consistency check; and [`QError::Cancelled`] on cancellation.
pub fn run(
    ctx: &Ctx,
    reference: &Reference<'_>,
    space: &ActiveSpace,
    sector: Sector,
    settings: Settings,
) -> Result<FactorizedCasscf> {
    run_with(ctx, reference, space, sector, settings, None)
}

/// State-averaged CASSCF from three-index factors: [`run`] minimising the
/// weighted average of the lowest states of `sector` of its own spin, as
/// [`super::run_state_averaged`] does — the same states, the same weighted
/// densities, the same relaxed-Hessian check and escape, and the same
/// refusals — with every integral read from the factors.
///
/// # Errors
/// As [`run`], and as [`super::run_state_averaged`] for the states.
pub fn run_state_averaged(
    ctx: &Ctx,
    reference: &Reference<'_>,
    space: &ActiveSpace,
    sector: Sector,
    average: &StateAverage,
    settings: Settings,
) -> Result<FactorizedCasscf> {
    run_with(ctx, reference, space, sector, settings, Some(average))
}

fn run_with(
    ctx: &Ctx,
    reference: &Reference<'_>,
    space: &ActiveSpace,
    sector: Sector,
    settings: Settings,
    average: Option<&StateAverage>,
) -> Result<FactorizedCasscf> {
    let ctx = ctx.child("corr/casscf/factorized");
    ctx.check_cancelled()?;
    super::check_settings(settings)?;
    let stored = super::stores(settings, false)?;
    let admitted = admit(
        &ctx,
        reference,
        space,
        sector,
        settings.frozen_core,
        stored,
        average.map_or(1, StateAverage::states),
        settings.ci,
        settings.optimizer,
    )?;
    let problem = &admitted.problem;
    let layout = problem.layout;
    let (n, o) = (layout.orbitals, layout.occupied());
    let start = super::starting_orbitals(reference.overlap, reference.coefficients, problem)?;
    let point = evaluate(&ctx, reference, problem, sector, average, start)?;
    let converged = super::iterate(
        &ctx,
        problem,
        settings,
        stored,
        average.is_some(),
        reference.nuclear_repulsion,
        point,
        &|coefficients| evaluate(&ctx, reference, problem, sector, average, coefficients),
    )?;
    let super::Converged {
        mut point,
        history,
        orthonormality_error,
        relaxed,
    } = converged;
    let last = history[history.len() - 1];
    let super::Description {
        natural_orbitals,
        natural_occupations,
        leading_determinants,
        spin_squared,
    } = super::describe(
        &ctx,
        layout.core,
        &point.coefficients,
        &point.spin_density,
        &point.state,
        sector,
        problem.ci,
    )?;

    // Back to the caller's column positions.
    let nbf = point.coefficients.rows();
    let mut coefficients = Matrix::zeros(nbf, n);
    for (p, &column) in problem.order.iter().enumerate() {
        for mu in 0..nbf {
            coefficients.set(mu, column, point.coefficients.get(mu, p));
        }
    }
    let factorization = factors::measure(&reference.factors, &coefficients, o);
    let mut budget = super::convergence_budget(&last, settings);
    budget.push(factorization.error_term());
    let mut energy_active = point.state.active_energy;
    let state_average = super::averaged_states(
        point.roots.take(),
        reference.nuclear_repulsion,
        &mut budget,
        &mut energy_active,
    );

    Ok(FactorizedCasscf {
        energy_total: point.electronic + reference.nuclear_repulsion,
        energy_electronic: point.electronic,
        energy_core: point.active.core_energy,
        energy_active,
        energy_nuclear: reference.nuclear_repulsion,
        coefficients,
        space: space.clone(),
        sector,
        frozen_core: settings.frozen_core,
        active_hamiltonian: point.active,
        wavefunction: point.state,
        leading_determinants,
        spin_squared,
        density: point.spin_density,
        two_particle_density: point.gamma,
        natural_orbitals,
        natural_occupations,
        gradient_norm: last.gradient_norm,
        lowest_curvature: last.lowest_curvature,
        rotations: problem.rotations.len(),
        orthonormality_error,
        iterations: last.iteration,
        history,
        factorization,
        workspace_bytes: admitted.bytes,
        budget,
        state_average,
        relaxed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cc::factorized::Origin;

    fn stream(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    /// Random symmetric vectors, the dense integrals they stand for, and a
    /// random symmetric one-electron matrix: a Hamiltonian that is exactly
    /// its own factorisation.
    fn model(n: usize, vectors: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Matrix<f64>) {
        let mut next = stream(seed);
        let mut data = vec![0.0; vectors * n * n];
        for vector in data.chunks_mut(n * n) {
            for p in 0..n {
                for q in 0..=p {
                    let value = next();
                    vector[p * n + q] = value;
                    vector[q * n + p] = value;
                }
            }
        }
        let mut g = vec![0.0; n.pow(4)];
        for (pq, row) in g.chunks_mut(n * n).enumerate() {
            for (rs, value) in row.iter_mut().enumerate() {
                for vector in data.chunks(n * n) {
                    *value += vector[pq] * vector[rs];
                }
            }
        }
        let mut h = Matrix::square(n);
        for p in 0..n {
            for q in 0..=p {
                let value = next();
                h.set(p, q, value);
                h.set(q, p, value);
            }
        }
        (data, g, h)
    }

    /// Random densities with the index symmetries the derivative formulas
    /// use, as in the dense module's own test.
    fn densities(o: usize, seed: u64) -> Occupied {
        let mut next = stream(seed);
        let mut one = vec![0.0; o * o];
        for p in 0..o {
            for q in 0..=p {
                let value = next();
                one[p * o + q] = value;
                one[q * o + p] = value;
            }
        }
        let mut two = vec![0.0; o.pow(4)];
        let at = |p: usize, q: usize, r: usize, s: usize| ((p * o + q) * o + r) * o + s;
        for p in 0..o {
            for q in 0..o {
                for r in 0..o {
                    for s in 0..o {
                        let value = next();
                        for (a, b, c, e) in [(p, q, r, s), (r, s, p, q), (q, p, s, r), (s, r, q, p)]
                        {
                            two[at(a, b, c, e)] = value;
                        }
                    }
                }
            }
        }
        Occupied { n: o, one, two }
    }

    /// The classes assembled from factors feed the generalised Fock matrix
    /// and the Hessian the same numbers the dense array does: both are
    /// compared element by element with the dense module's functions on the
    /// integrals the factors stand for, in orbitals that are a random
    /// orthogonal mixture so that the transformation is exercised.
    #[test]
    fn the_fock_matrix_and_the_hessian_from_classes_are_the_dense_ones_element_by_element() {
        let ctx = Ctx::new();
        let layout = Layout {
            frozen: 1,
            core: 2,
            active: 2,
            orbitals: 6,
        };
        let (n, o) = (layout.orbitals, layout.occupied());
        let vectors = 9;
        let (data, eri, h_ao) = model(n, vectors, 17);
        let remaining = vec![0.0; n * n];
        let factors = Factors {
            nbf: n,
            vectors,
            data: &data,
            origin: Origin::Cholesky {
                threshold: 1e-12,
                remaining_diagonal: &remaining,
            },
        };
        // Orthogonal orbitals: the exponential of a random antisymmetric
        // matrix.
        let mut next = stream(3);
        let mut generator = Matrix::square(n);
        for p in 0..n {
            for q in 0..p {
                let value = 0.4 * next();
                generator.set(p, q, value);
                generator.set(q, p, -value);
            }
        }
        let coefficients = qemicore_tensor::linalg::expm_skew(&generator).unwrap();

        let g = ao2mo::full(&ctx, &eri, &coefficients).unwrap();
        let h = ao2mo::one_electron(&h_ao, &coefficients).unwrap();
        let density = densities(o, 29);
        let rotations = layout.rotations();

        let built = classes(&ctx, &factors, &coefficients, o).unwrap();
        let at = |q: usize, s: usize, m: usize, k: usize| ((q * n + s) * o + m) * o + k;
        let fock = orbital::generalized_fock_with(&ctx, &h, &density, |q, r, s| {
            &built.coulomb[((q * n + r) * o + s) * o..][..o]
        })
        .unwrap();
        let hessian = orbital::hessian_with(
            &ctx,
            &h,
            &density,
            &fock,
            &rotations,
            |q, m, k, s| built.exchange[at(q, s, m, k)],
            |q, s, m, k| built.coulomb[at(q, s, m, k)],
        )
        .unwrap();

        let dense_fock = orbital::generalized_fock(&ctx, &h, &g, &density).unwrap();
        let dense_hessian =
            orbital::hessian(&ctx, &h, &g, &density, &dense_fock, &rotations).unwrap();
        let scale = dense_fock.iter().fold(1.0_f64, |m, x| m.max(x.abs()));
        let mut worst = 0.0_f64;
        for (a, b) in fock.iter().zip(&dense_fock) {
            worst = worst.max((a - b).abs());
        }
        assert!(worst < 1e-12 * scale, "Fock: {worst:e} of {scale}");
        let scale = dense_hessian.max_abs().max(1.0);
        let mut worst = 0.0_f64;
        for i in 0..rotations.len() {
            for j in 0..rotations.len() {
                worst = worst.max((hessian.get(i, j) - dense_hessian.get(i, j)).abs());
            }
        }
        assert!(worst < 1e-12 * scale, "Hessian: {worst:e} of {scale}");

        // The occupied integrals have the eight images bit for bit, and are
        // the dense ones to rounding.
        let oat = |p: usize, q: usize, r: usize, s: usize| ((p * o + q) * o + r) * o + s;
        for p in 0..o {
            for q in 0..o {
                for r in 0..o {
                    for s in 0..o {
                        let value = built.occupied[oat(p, q, r, s)];
                        for image in [
                            oat(q, p, r, s),
                            oat(p, q, s, r),
                            oat(r, s, p, q),
                            oat(s, r, q, p),
                        ] {
                            assert_eq!(value.to_bits(), built.occupied[image].to_bits());
                        }
                        let dense = g[((p * n + q) * n + r) * n + s];
                        assert!((value - dense).abs() < 1e-12 * dense.abs().max(1.0));
                    }
                }
            }
        }
    }

    /// The orbital ceiling of a CAS(6,6) with six rotated core orbitals,
    /// with as many basis functions as orbitals, four fitting vectors per
    /// basis function and eight threads. Stored, the rotation ceiling binds
    /// first: `6(n − 6) + 6(n − 12) ≤ 2048` holds to 179 orbitals. Applied,
    /// only the workspace ceiling does, and the classes `J`, `K` (`4·o²n²`),
    /// the Coulomb class by occupied pair and the factors over
    /// orbital-by-occupied pairs (each a multiple of `n²`) set it.
    #[test]
    fn the_cas66_ceiling_moves_from_the_rotation_count_to_the_workspace() {
        let sector = Sector { alpha: 3, beta: 3 };
        let dimensions = |n: usize| Dimensions {
            basis_functions: n,
            orbitals: n,
            core: 6,
            active: 6,
            frozen_core: 0,
            vectors: 4 * n,
        };
        let rotations = |n: usize| 6 * (n - 6) + 6 * (n - 12);
        let fits = |n: usize, hessian: OrbitalHessian| {
            workspace_bytes_for(dimensions(n), sector, 8, hessian)
                .is_ok_and(|bytes| bytes <= MAX_WORKSPACE_BYTES)
        };
        let ceiling = |admitted: &dyn Fn(usize) -> bool| {
            (13..4096)
                .take_while(|&n| admitted(n))
                .last()
                .expect("some size fits")
        };
        let stored = ceiling(&|n| {
            rotations(n) <= super::super::MAX_ROTATIONS && fits(n, OrbitalHessian::Stored)
        });
        let applied = ceiling(&|n| fits(n, OrbitalHessian::Applied));
        let stored_bytes =
            workspace_bytes_for(dimensions(179), sector, 8, OrbitalHessian::Stored).unwrap();
        let applied_bytes = workspace_bytes(dimensions(179), sector, 8).unwrap();
        println!(
            "CAS(6,6), six rotated core orbitals: stored ceiling {stored} orbitals \
             ({stored_bytes} bytes at 179), applied ceiling {applied} orbitals \
             ({applied_bytes} bytes at 179)"
        );
        assert_eq!(stored, 179);
        assert_eq!(applied, 831);
        assert!(applied_bytes < stored_bytes);
    }

    #[test]
    fn the_workspace_has_no_quartic_orbital_term() {
        let sector = Sector { alpha: 3, beta: 3 };
        let dimensions = |n: usize| Dimensions {
            basis_functions: n,
            orbitals: n,
            core: 5,
            active: 6,
            frozen_core: 5,
            vectors: 5 * n,
        };
        // With the occupied space and the rotations per virtual fixed, the
        // largest terms are quadratic in the orbital count (the classes and
        // the Hessian over active–virtual rotations) and cubic through the
        // vectors: doubling n multiplies an n⁴ term by sixteen.
        let one = workspace_bytes(dimensions(100), sector, 1).unwrap();
        let two = workspace_bytes(dimensions(200), sector, 1).unwrap();
        assert!(two < 9 * one, "{one} -> {two}");
        assert!(two < 8 * 200_u64.pow(4));
        assert_eq!(one % (1 << 20), 0);
        let huge = Dimensions {
            vectors: usize::MAX / 2,
            ..dimensions(usize::MAX / 8)
        };
        assert_eq!(
            workspace_bytes(huge, sector, 1).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
}
