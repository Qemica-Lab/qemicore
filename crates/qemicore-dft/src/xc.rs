//! Quadrature of the exchange-correlation energy and potential.
//!
//! This is where the three pieces meet: the [`crate::grid`] supplies points and
//! weights, [`crate::basis_eval`] supplies `φ_μ` at those points, and a
//! [`Functional`] supplies the energy density and its derivative. What comes out
//! is the number the SCF adds to its energy and the matrix it adds to its Fock
//! operator.
//!
//! [`sampled::Integrator`] supplies the same real energy/potential kernel from
//! a shared numerical basis and caller-provided weights, without constructing
//! a molecular grid. Molecular geometry response retains its own grid owner.
//!
//! ```text
//! ρ_σ(r_p) = Σ_μν P^σ_μν φ_μ(r_p) φ_ν(r_p)
//! E_xc     = Σ_p w_p e(ρ_α(r_p), ρ_β(r_p))
//! V^σ_μν   = Σ_p w_p (∂e/∂ρ_σ)(r_p) φ_μ(r_p) φ_ν(r_p)
//! ```
//!
//! The second and third lines have to agree in a specific way — `V^σ` is the
//! derivative of `E_xc` with respect to `P^σ` — and that identity is what the
//! tests check, because it is sensitive to the weights, the basis values and the
//! functional's own derivative all at once.
//!
//! # Two routes
//!
//! **The SCF route** — [`XcIntegrator::evaluate`], [`XcIntegrator::evaluate_closed`]
//! and [`XcIntegrator::electrons`], for every functional: of the density, of
//! its gradient, and of the kinetic-energy density `τ` — is the blocked,
//! screened quadrature of `blocked.rs`: fixed blocks of `blocked::BLOCK`
//! points, basis values computed per block on the fly, the density and the
//! potential each one GEMM per block (four each for a functional of `τ`). It
//! holds no basis-value table. Its module docs give the algebra, the
//! screening threshold ([`AO_CUTOFF`]) and the determinism argument.
//!
//! **The table route** — everything else that samples the basis on this grid:
//! the response kernel, the London moments, the nuclear-response quadratures
//! of `geometry.rs` — walks a table of every basis value and gradient at
//! every point, point by point, in the two passes described below. The table
//! is built on the first call that needs it and kept from then on, so an SCF
//! never builds it, and a response calculation pays for it once, as before.
//!
//! # The determinism contract
//!
//! Both routes are bitwise independent of the thread count, and each states
//! its own fixed arithmetic. They are *different* arithmetics: the SCF route
//! forms its sums through GEMM chains and per-block partials, so its energy
//! and potential differ from the table route's point loop in the last bits
//! (asserted within `1e-12` relative of the old serial loop), and it is
//! pinned bitwise instead to a plain-loop reference of its own arithmetic,
//! on one, two, three and eight threads. Within the SCF route the closed-shell
//! evaluation is bitwise the alpha half of the general one at equal spin
//! densities, and [`XcIntegrator::electrons`] is bitwise the `electrons` of
//! [`XcIntegrator::evaluate`].
//!
//! # The table route's two passes
//!
//! The obvious loop is one pass over points, accumulating into `E_xc` and both
//! potential matrices. Parallelizing *that* means several threads adding into
//! one matrix, and the sum order then depends on how the threads interleave —
//! which the determinism contract forbids. The table route splits
//! the work into two passes whose outputs are *disjoint per task*, so no task
//! ever adds into a slot another task also writes:
//!
//! 1. Per point, evaluate the density and the functional, and record the few
//!    scalars the Fock build needs. One task per point, one slot per point.
//! 2. Per block of columns of `V`, sweep every point and accumulate. One task
//!    per block, and blocks do not share matrix elements.
//!
//! Element `(μ,ν)` accumulates over points in increasing point order, and
//! `E_xc` is folded serially in point order afterwards: the arithmetic of a
//! single-threaded loop, whatever the thread count. The column-block count is
//! free to follow the machine precisely because disjoint outputs make it
//! unobservable in the answer.
//!
//! # Functionals of the kinetic-energy density
//!
//! A meta-GGA needs `τ_σ` at each point and adds `½ w_p (∂e/∂τ_σ)
//! ∇φ_μ·∇φ_ν` to the potential. Its SCF quantities take the blocked route
//! like any other functional's, with three more products per block for `τ`
//! and three more for its term of the potential; the pointwise convention
//! (cutoff, finiteness checks, coefficients) is `kinetic.rs`. Until the
//! blocked route carried `τ`, a meta-GGA walked the table instead; that
//! quadrature is kept, under test, as the reference the blocked one is held
//! to within rounding. The nuclear gradient of a meta-GGA
//! ([`XcIntegrator::gradient_terms`]) is still a point loop over tables it
//! samples itself. The response kernel ([`XcIntegrator::response`]) has no
//! `τ` terms and refuses such a functional by name.
//!
//! # What the SCF route bought
//!
//! Ethanol in cc-pVDZ (72 functions), B3LYP, the `medium` grid (89 040
//! points), one thread: one closed-shell evaluation went from 0.80 s to
//! 0.086 s, construction from 0.20 s (sampling the table) to 1 ms (screening
//! the blocks), and the integrator no longer holds the 205 MB table.
//!
//! The same molecule with SCAN on its floor grid (350 radial shells, 524 875
//! points): one closed-shell evaluation went from 6.45 s on the table route
//! to 1.34 s, and the 1.15 GB table is no longer built. A functional of `τ`
//! costs about three times a GGA per point here, because it forms eight
//! products per block where a GGA forms two.

use std::sync::{Arc, OnceLock};

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::scalar::Scalar;
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use crate::basis_eval::{self, BasisValues};
use crate::functional::{DENSITY_CUTOFF, Density, Functional};
use crate::grid::MolecularGrid;

mod blocked;
pub mod geometry;
mod kinetic;
mod london;
mod response;
pub mod sampled;

pub use blocked::AO_CUTOFF;
pub use kinetic::quadrature_workspace_bytes_with_kinetic;

/// Points per task in the first pass.
///
/// One rayon task per grid *point* is the obvious spelling and it is much
/// slower: the per-item scheduling cost is comparable to a point's arithmetic
/// for small bases, and the measured penalty on water/STO-3G
/// was 3.6× against the serial loop. Batching amortizes both that and the
/// cancellation check, and — since tasks still write disjoint slots — changes
/// nothing about the result. Mirrors `QUARTET_CHUNK` in the integral engine.
const POINT_CHUNK: usize = 256;

/// Points between cancellation checks inside the second pass.
///
/// Checking every point costs an atomic load against `nbf²` flops of real work.
/// Checking per stride bounds the latency of a cancel at a few milliseconds
/// instead. The first pass checks once per [`POINT_CHUNK`] for the same reason.
const CANCEL_STRIDE: usize = 512;

/// The exchange-correlation potential, per spin.
///
/// Mirrors `qemicore_scf::fock::Contribution`, and for the same reason: a closed
/// shell produces one matrix that serves both spins, and materializing a second
/// identical copy costs a full `nbf²` accumulation per grid point for nothing.
#[derive(Debug, Clone)]
pub enum XcPotential<S: Scalar = f64> {
    /// One matrix, serving both spins. Produced by the closed-shell path.
    Same(Matrix<S>),
    /// A matrix per spin.
    PerSpin {
        /// `V^α_μν`.
        alpha: Matrix<S>,
        /// `V^β_μν`.
        beta: Matrix<S>,
    },
}

impl<S: Scalar> XcPotential<S> {
    /// The alpha-spin matrix.
    #[must_use]
    pub fn alpha(&self) -> &Matrix<S> {
        match self {
            Self::Same(m) | Self::PerSpin { alpha: m, .. } => m,
        }
    }

    /// The beta-spin matrix.
    #[must_use]
    pub fn beta(&self) -> &Matrix<S> {
        match self {
            Self::Same(m) | Self::PerSpin { beta: m, .. } => m,
        }
    }
}

/// Everything one exchange-correlation evaluation produces.
#[derive(Debug, Clone)]
pub struct XcValue<S: Scalar = f64> {
    /// `E_xc`.
    pub energy: f64,
    /// `V^σ_μν`.
    pub potential: XcPotential<S>,
    /// Electrons recovered by the quadrature, `∫ρ`.
    ///
    /// Reported rather than discarded because it is the cheapest available
    /// measure of whether the grid is adequate for this density: it has a known
    /// exact value, and if it is wrong the energy is wrong too.
    pub electrons: f64,
}

/// Which spin densities the quadrature is being asked about.
///
/// Carried as an enum rather than two matrices because the closed-shell case is
/// not merely "two equal matrices" — knowing they are equal is what lets the
/// density, its gradient and one whole potential matrix be computed once instead
/// of twice. `qemicore_scf::fock::Density::Restricted` hands over a single
/// matrix, so the caller already knows; the enum stops that knowledge being
/// thrown away at the boundary.
#[derive(Debug, Clone, Copy)]
enum Densities<'a, S: Scalar = f64> {
    /// Both spins share this density. Half of a closed-shell total.
    Closed(&'a Matrix<S>),
    /// Separate densities per spin.
    Open {
        /// Alpha-spin density.
        alpha: &'a Matrix<S>,
        /// Beta-spin density.
        beta: &'a Matrix<S>,
    },
}

/// What the first pass records at one grid point for the second to consume.
///
/// Deliberately small and `Copy`: one of these exists per grid point at once,
/// and a fine grid on a real molecule has millions of them.
#[derive(Debug, Clone, Copy, Default)]
struct PointTerm {
    /// `w_p (∂e/∂ρ_α)`, the local part of the alpha potential.
    scale_alpha: f64,
    /// `w_p (∂e/∂ρ_β)`.
    scale_beta: f64,
    /// `2 (∂e/∂σ_αα) ∇ρ_α + (∂e/∂σ_αβ) ∇ρ_β`, *unweighted*.
    ///
    /// The weight is applied in the second pass rather than folded in here,
    /// because the serial code multiplied by it there and moving it changes the
    /// last bits.
    vector_alpha: [f64; 3],
    /// The beta counterpart.
    vector_beta: [f64; 3],
    /// `w_p e(ρ)`, this point's contribution to `E_xc`.
    energy: f64,
    /// `w_p (ρ_α + ρ_β)`, this point's contribution to `∫ρ`.
    electrons: f64,
    /// Whether the density here cleared [`DENSITY_CUTOFF`]. A point below it
    /// contributes to `∫ρ` but to nothing else.
    active: bool,
}

/// Per-task scratch for the density gradient.
///
/// `density_gradient` needs two `nbf`-length buffers. Allocating them per grid
/// point is wasteful serially and worse in parallel, where it puts every thread
/// on the allocator once per point. One of these is built per rayon task and
/// reused across all of that task's points.
///
/// Reuse is safe for determinism because both buffers are fully overwritten
/// before they are read — see [`XcIntegrator::density_gradient`].
#[derive(Debug)]
struct Scratch {
    /// `Σ_ν P_μν φ_ν`, indexed by `μ`.
    row: Vec<f64>,
    /// `Σ_μ P_μν φ_μ`, indexed by `ν`.
    column: Vec<f64>,
}

impl Scratch {
    /// Buffers for a basis of `nbf` functions.
    fn new(nbf: usize) -> Self {
        Self {
            row: vec![0.0; nbf],
            column: vec![0.0; nbf],
        }
    }
}

/// Map each basis function to the atom it is centred on.
///
/// Built from the shell list rather than assumed contiguous: nothing in the type
/// enforces that shells are ordered by atom, and a gradient that assumed it
/// would attribute every function after the first out-of-order shell to the
/// wrong nucleus — silently, with a total that still sums to zero.
fn function_atoms(basis: &BasisSet) -> Vec<usize> {
    let mut out = Vec::with_capacity(basis.n_functions());
    for shell in &basis.shells {
        for _ in 0..shell.size() {
            out.push(shell.atom);
        }
    }
    out
}

/// Points per task of the gradient quadrature.
///
/// Fixed, and not a tuning knob: each block sums its own points and the blocks
/// are folded in order, so the block size is part of the arithmetic. Tying it
/// to the thread count would put the thread count in the gradient.
const GRADIENT_BLOCK: usize = 256;

/// Blocks of the gradient quadrature in flight at once.
///
/// Bounds the derivative tables alive at [`GRADIENT_WAVE`] blocks' whatever
/// the thread count, so what the gradient asks the budget for
/// ([`gradient_wave_bytes`]) is a function of the problem alone. It does not
/// reach the result: the blocks are folded in block order whatever the wave
/// width. Sixty-four keeps a pool of that many threads busy.
const GRADIENT_WAVE: usize = 64;

/// `∂E_xc/∂R_A` in its two parts; see [`XcIntegrator::gradient_terms`].
#[derive(Debug, Clone, PartialEq)]
pub struct XcGradient {
    /// The basis functions moving with their nuclei.
    pub basis: Vec<[f64; 3]>,
    /// The quadrature moving: points with their owners, weights with every
    /// nucleus.
    pub grid: Vec<[f64; 3]>,
}

impl XcGradient {
    /// Both parts summed: the exact derivative of the quadrature energy.
    #[must_use]
    pub fn total(&self) -> Vec<[f64; 3]> {
        self.basis
            .iter()
            .zip(&self.grid)
            .map(|(b, g)| [b[0] + g[0], b[1] + g[1], b[2] + g[2]])
            .collect()
    }
}

/// A functional evaluated on a fixed grid.
///
/// The grid and its screened block layout are built once and reused across SCF
/// iterations — they depend on the geometry and the basis, not the density.
/// The basis values themselves are recomputed per block by every SCF
/// evaluation (see `blocked.rs` for why that is cheaper than holding them),
/// and tabulated only for the routes that walk a table, on first use.
pub struct XcIntegrator {
    functional: Box<dyn Functional>,
    grid: MolecularGrid,
    /// How the SCF quantities are integrated.
    route: Route,
    /// Basis functions.
    nbf: usize,
    /// The table route's basis values and gradients, built on first use (or
    /// supplied at construction by an owner that needs them anyway).
    ///
    /// Shared, so an owner that holds the same table for its own quadratures
    /// (the nuclear-response integrator) does not hold a second copy.
    table: OnceLock<Arc<BasisValues>>,
    /// The basis, kept to build [`Self::table`] when it is first needed.
    basis: BasisSet,
    /// Whether the functional reads `∇ρ` — or `τ`, which needs the same basis
    /// gradients.
    ///
    /// Cached rather than asked each time: it is constant for the lifetime of
    /// the integrator, and `Box<dyn Functional>` makes every ask a virtual
    /// call. In the point loop that is two dispatches per grid point, and it
    /// measured as most of a 1.7× regression against the loop it replaced.
    gradients: bool,
}

/// The same functional's SCF quadrature on a second, coarser grid: what an
/// SCF iterates on before its own grid ([`XcIntegrator::coarse_twin`], the
/// warm-up of `qemicore_scf::fock::Warmup`).
pub struct CoarseQuadrature {
    grid: MolecularGrid,
    layout: blocked::Layout,
    /// Whether the grid is below the functional's stated floor.
    below_floor: bool,
}

impl std::fmt::Debug for CoarseQuadrature {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CoarseQuadrature")
            .field("points", &self.grid.len())
            .finish_non_exhaustive()
    }
}

impl CoarseQuadrature {
    /// Grid points, for provenance.
    #[must_use]
    pub fn points(&self) -> usize {
        self.grid.len()
    }

    /// Whether this grid is coarser than the functional's stated floor
    /// ([`Functional::minimum_grid`]): a grid no energy may be reported on,
    /// and on which the functional may model itself poorly.
    #[must_use]
    pub fn below_floor(&self) -> bool {
        self.below_floor
    }
}

/// Which quadrature an integrator's SCF quantities take.
enum Route {
    /// The blocked, screened, on-the-fly route (`blocked.rs`): every
    /// integrator built from a basis.
    Blocked(blocked::Layout),
    /// The table route for everything: an integrator over a supplied table
    /// without shells, in tests.
    #[cfg(test)]
    Table,
}

impl std::fmt::Debug for XcIntegrator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("XcIntegrator")
            .field("functional", &self.functional.name())
            .field("points", &self.grid.len())
            .field("nbf", &self.nbf)
            .field("basis", &self.basis.name)
            .field("table", &self.table.get().is_some())
            .field(
                "layout_bytes",
                &match &self.route {
                    Route::Blocked(layout) => layout.retained_bytes(),
                    #[cfg(test)]
                    Route::Table => 0,
                },
            )
            .field("gradients", &self.gradients)
            .finish()
    }
}

/// Bytes one table-route quadrature reserves for its per-point terms.
///
/// The table route (the London moments) reserves exactly this for the length
/// of one energy and potential evaluation. A point-count upper bound yields a
/// workspace upper bound. The SCF route reserves [`scf_workspace_bytes`]
/// ([`scf_workspace_bytes_with_kinetic`] for a functional of `τ`) instead,
/// which does not grow with the grid; planners that priced an SCF iteration
/// here remain upper bounds whenever that figure is the smaller (it is on
/// every system the test suite runs, by an order of magnitude on
/// ethanol/cc-pVDZ).
///
/// # Errors
/// Refuses a size the address space cannot hold.
pub fn quadrature_workspace_bytes(points: usize) -> Result<u64> {
    points
        .checked_mul(std::mem::size_of::<PointTerm>())
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| qemicore_common::QError::InvalidInput {
            field: "xc.quadrature.workspace".into(),
            message: "quadrature workspace size overflow".into(),
        })
}

/// Bytes one SCF-route quadrature reserves: [`XcIntegrator::evaluate`]
/// (`open`) or [`XcIntegrator::evaluate_closed`] of a functional of `ρ`
/// (and `∇ρ` when `gradients`), on `basis`.
///
/// A function of the basis size and its highest angular momentum alone,
/// independent of the grid and of the thread count: a fixed number of block
/// scratches and partial potentials (see `blocked.rs`), each at the full
/// basis width, which bounds the widest screened block.
/// [`XcIntegrator::electrons`] reserves less.
///
/// # Errors
/// Refuses a size the address space cannot hold.
pub fn scf_workspace_bytes(basis: &BasisSet, open: bool, gradients: bool) -> Result<u64> {
    let lmax = basis.shells.iter().map(|s| s.l as usize).max().unwrap_or(0);
    blocked::workspace_bytes(
        basis.n_functions(),
        lmax,
        if open { 2 } else { 1 },
        gradients,
        false,
        true,
    )
}

/// Bytes one response of the exchange-correlation kernel reserves on the
/// SCF route: [`XcIntegrator::response`] (`open`) or
/// [`XcIntegrator::response_closed`], on `basis`. Like
/// [`scf_workspace_bytes`], a function of the basis alone: the response
/// samples the densities and assembles its potential a block at a time and
/// builds no table of basis values.
///
/// # Errors
/// Refuses a size the address space cannot hold.
pub fn response_workspace_bytes(basis: &BasisSet, open: bool, gradients: bool) -> Result<u64> {
    let lmax = basis.shells.iter().map(|s| s.l as usize).max().unwrap_or(0);
    blocked::response_bytes(
        basis.n_functions(),
        lmax,
        if open { 2 } else { 1 },
        gradients,
    )
}

/// [`scf_workspace_bytes`] for a functional of the kinetic-energy density:
/// the same blocked route with `τ` and its coefficient per point beside the
/// density and gradient scratch. Independent of the grid, like it.
///
/// # Errors
/// Refuses a size the address space cannot hold.
pub fn scf_workspace_bytes_with_kinetic(basis: &BasisSet, open: bool) -> Result<u64> {
    let lmax = basis.shells.iter().map(|s| s.l as usize).max().unwrap_or(0);
    blocked::workspace_bytes(
        basis.n_functions(),
        lmax,
        if open { 2 } else { 1 },
        true,
        true,
        true,
    )
}

/// What a Kohn-Sham reference on `points` grid points holds at most, in
/// bytes.
///
/// A reference's SCF holds only its quadrature's reservation
/// ([`scf_workspace_bytes`]) beside the small block layout. A response or
/// London calculation on it builds the table: the first such call samples
/// the basis, which [`basis_eval::workspace_bytes`] prices with its scratch,
/// and every later one runs against the retained table, so the table and
/// the per-point terms are alive together. The quote is the largest of these
/// stages, so it covers all of them; for an SCF alone it is an over-estimate
/// by the table. A functional of `τ` — which `gradients` cannot tell from a
/// GGA — reserves a few kilobytes more per SCF evaluation than the figure
/// used here ([`scf_workspace_bytes_with_kinetic`]); that stage is the
/// largest only on a grid of about a thousand points plus eight per basis
/// function or fewer, far below the floor every functional of `τ` states.
///
/// The table is admission-checked when it is built and not reserved for its
/// lifetime, so the budget itself sees only the larger of the table and the
/// per-point terms; this prices what is alive. The grid's own point, weight
/// and owner vectors and the block layout are accounted by neither stage and
/// are not included.
///
/// # Errors
/// As [`basis_eval::workspace_bytes`], and refuses checked size overflow.
pub fn reference_workspace_bytes(
    ctx: &Ctx,
    basis: &BasisSet,
    points: usize,
    gradients: bool,
) -> Result<u64> {
    let sampling = basis_eval::workspace_bytes(ctx, basis, points, gradients)?;
    let iteration = basis_eval::table_bytes(basis.n_functions(), points, gradients)?
        .checked_add(quadrature_workspace_bytes(points)?)
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| qemicore_common::QError::InvalidInput {
            field: "xc.reference.workspace".into(),
            message: "Kohn-Sham reference workspace size overflow".into(),
        })?;
    let scf = scf_workspace_bytes(basis, true, gradients)?;
    Ok(sampling.max(iteration).max(scf))
}

/// What [`XcIntegrator::gradient_terms`] asks the budget for on `points` grid
/// points, in bytes: the derivative tables of the blocks it has in flight.
///
/// The gradient samples the basis a block of [`GRADIENT_BLOCK`] points at a
/// time, [`GRADIENT_WAVE`] blocks at once at most, and a block holds its own
/// tables and nothing of another's. For a functional of the density alone a
/// block's table carries first derivatives and the peak is its sampling
/// ([`basis_eval::workspace_bytes`], scratch included). A functional reading
/// `∇ρ` then samples the second derivatives beside it, which is the larger
/// stage: the first-derivative table and the Hessian sampler's own peak. So
/// the figure is that, for a block, times the blocks in flight: a function of
/// the basis and of whether the grid has a wave's worth of blocks, and of no
/// thread count.
///
/// Until 2026-12-01 the two tables covered the whole grid and this was their
/// size, 7 GB for caffeine in def2-SVP where a wave is a third of one.
///
/// # Errors
/// As [`basis_eval::workspace_bytes`], and refuses checked size overflow.
pub fn gradient_wave_bytes(
    ctx: &Ctx,
    basis: &BasisSet,
    points: usize,
    gradients: bool,
) -> Result<u64> {
    let functions = basis.n_functions();
    let block = points.min(GRADIENT_BLOCK);
    let live = points.div_ceil(GRADIENT_BLOCK).min(GRADIENT_WAVE) as u64;
    let per_block = if gradients {
        basis_eval::table_bytes(functions, block, true)?
            .checked_add(basis_eval::hessian_workspace_bytes(ctx, basis, block)?)
    } else {
        Some(basis_eval::workspace_bytes(ctx, basis, block, true)?)
    };
    per_block
        .and_then(|bytes| bytes.checked_mul(live))
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| qemicore_common::QError::InvalidInput {
            field: "xc.gradient.workspace".into(),
            message: "exchange-correlation gradient workspace size overflow".into(),
        })
}

/// What one geometry of an analytic Kohn-Sham gradient is planned at, in
/// bytes: the reference table of the single point it may follow
/// ([`basis_eval::table_bytes`]) with the gradient's wave of derivative
/// tables beside it ([`gradient_wave_bytes`]).
///
/// The wave is admission-checked when the gradient starts and not reserved,
/// as each block's tables are when they are sampled, so the budget is asked
/// for the wave alone; this prices what may be alive at once. The integral
/// derivatives the nuclear gradient also contracts are the caller's and are
/// not included.
///
/// # Errors
/// As [`gradient_wave_bytes`].
pub fn gradient_workspace_bytes(
    ctx: &Ctx,
    basis: &BasisSet,
    points: usize,
    gradients: bool,
) -> Result<u64> {
    let reference = basis_eval::table_bytes(basis.n_functions(), points, gradients)?;
    gradient_wave_bytes(ctx, basis, points, gradients)?
        .checked_add(reference)
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| qemicore_common::QError::InvalidInput {
            field: "xc.gradient.workspace".into(),
            message: "exchange-correlation gradient workspace size overflow".into(),
        })
}

// A block must fit one sampling task, or a block's task would wait inside the
// sampler, pick up another block meanwhile and hold two blocks' tables.
const _: () = assert!(GRADIENT_BLOCK <= qemicore_tensor::basis::POINT_CHUNK);

impl XcIntegrator {
    /// Prepare `functional` on `grid`: the screened block layout of the basis.
    ///
    /// # Errors
    /// Refuses, as [`qemicore_common::QError::Unsupported`], a grid coarser
    /// than the functional's stated floor ([`Functional::minimum_grid`]), and
    /// a functional that is more than its semilocal part — a range-separated
    /// hybrid, or one with nonlocal correlation — which this integrator alone
    /// would run incompletely ([`Self::semilocal_part`] is for the caller
    /// that supplies the rest).
    /// Propagates cancellation and refuses malformed shells or non-finite
    /// grid points. No basis-value table is built here: the SCF route needs
    /// none, and the routes that do build it on first use, with its memory
    /// admission then.
    pub fn new(
        ctx: &Ctx,
        functional: Box<dyn Functional>,
        grid: MolecularGrid,
        basis: &BasisSet,
    ) -> Result<Self> {
        // A range-separated hybrid or a functional with nonlocal correlation
        // is only partly a quadrature of point values. Whoever builds its
        // integrator through here would run the semilocal part as if it were
        // the functional.
        crate::functional::composite::refuse(
            functional.as_ref(),
            "the semilocal exchange-correlation quadrature alone",
        )?;
        Self::build(ctx, functional, grid, basis)
    }

    /// The integrator of the **semilocal part** of a functional that is more
    /// than that part: a range-separated hybrid, or one with nonlocal
    /// correlation.
    ///
    /// The caller states, by calling this and not [`Self::new`], that it
    /// supplies the functional's other terms itself
    /// ([`Functional::range_separation`], [`Functional::nonlocal_correlation`]).
    /// The energy and potential this integrator returns are those of the
    /// semilocal part, and its nuclear gradient is refused.
    ///
    /// # Errors
    /// As [`Self::new`], without the refusal of composite functionals.
    pub fn semilocal_part(
        ctx: &Ctx,
        functional: Box<dyn Functional>,
        grid: MolecularGrid,
        basis: &BasisSet,
    ) -> Result<Self> {
        Self::build(ctx, functional, grid, basis)
    }

    fn build(
        ctx: &Ctx,
        functional: Box<dyn Functional>,
        grid: MolecularGrid,
        basis: &BasisSet,
    ) -> Result<Self> {
        let gradients = functional.needs_gradient();
        // A functional of the kinetic-energy density needs ∇φ whatever it
        // says about ∇ρ.
        let gradients = gradients || functional.needs_kinetic();
        // Before the table is built: a grid the functional cannot be
        // integrated on is refused, not sampled.
        if let Some(floor) = functional.minimum_grid() {
            floor.admit(
                functional.name(),
                grid.settings.radial,
                grid.settings.angular_degree,
            )?;
        }
        Self::assemble_parts(ctx, functional, grid, basis, gradients, None)
    }

    /// [`XcIntegrator::new`] on a grid of `scheme`, admitted by the
    /// functional's floor on that scheme
    /// ([`Functional::lebedev_grid`] for
    /// [`crate::grid::GridScheme::Lebedev`]). A grid does not record the
    /// scheme it was built by; the caller names it.
    ///
    /// # Errors
    /// As [`XcIntegrator::new`]; refuses a functional not validated on the
    /// scheme.
    pub fn new_under(
        ctx: &Ctx,
        functional: Box<dyn Functional>,
        grid: MolecularGrid,
        basis: &BasisSet,
        scheme: crate::grid::GridScheme,
    ) -> Result<Self> {
        if scheme == crate::grid::GridScheme::Product {
            return Self::new(ctx, functional, grid, basis);
        }
        let gradients = functional.needs_gradient() || functional.needs_kinetic();
        functional.lebedev_grid().admit(
            functional.name(),
            grid.settings.radial,
            grid.settings.angular_degree,
        )?;
        Self::assemble_parts(ctx, functional, grid, basis, gradients, None)
    }

    /// The integrator from its parts: the layout is built here, the table is
    /// whatever the caller hands over (empty, to be built on first use).
    pub(super) fn assemble_parts(
        ctx: &Ctx,
        functional: Box<dyn Functional>,
        grid: MolecularGrid,
        basis: &BasisSet,
        gradients: bool,
        table: Option<Arc<BasisValues>>,
    ) -> Result<Self> {
        let layout = blocked::Layout::new(ctx, basis, &grid.points, gradients, AO_CUTOFF)?;
        let nbf = layout.functions();
        let cell = OnceLock::new();
        if let Some(table) = table {
            let _ = cell.set(table);
        }
        Ok(Self {
            functional,
            grid,
            route: Route::Blocked(layout),
            nbf,
            table: cell,
            basis: basis.clone(),
            gradients,
        })
    }

    /// Number of basis functions.
    pub(super) fn functions(&self) -> usize {
        self.nbf
    }

    /// An integrator over a supplied table with no shells behind it, which
    /// integrates everything through the table route: manufactured bases in
    /// tests, and the old point loop as a tolerance oracle.
    #[cfg(test)]
    pub(super) fn from_table(
        functional: Box<dyn Functional>,
        grid: MolecularGrid,
        values: BasisValues,
        gradients: bool,
    ) -> Self {
        Self {
            functional,
            grid,
            route: Route::Table,
            nbf: values.nbf,
            table: OnceLock::from(Arc::new(values)),
            basis: BasisSet {
                name: "supplied table".into(),
                shells: Vec::new(),
            },
            gradients,
        }
    }

    /// The table route's basis values on this grid, built on the first call.
    ///
    /// Concurrent first calls may both build it; one copy is kept and the
    /// other dropped, and both are the same bits (the sampler writes disjoint
    /// slots), so which is kept is unobservable.
    ///
    /// # Errors
    /// The sampler's memory admission and cancellation.
    pub(super) fn table(&self, ctx: &Ctx) -> Result<&BasisValues> {
        if let Some(table) = self.table.get() {
            return Ok(table);
        }
        let built = basis_eval::evaluate(ctx, &self.basis, &self.grid.points, self.gradients)?;
        Ok(self.table.get_or_init(|| Arc::new(built)))
    }

    /// The functional's name, for provenance.
    #[must_use]
    pub fn name(&self) -> &'static str {
        self.functional.name()
    }

    /// Fraction of exact exchange this functional wants.
    #[must_use]
    pub fn exact_exchange(&self) -> f64 {
        self.functional.exact_exchange()
    }

    /// Number of grid points.
    #[must_use]
    pub fn points(&self) -> usize {
        self.grid.len()
    }

    /// Evaluate the energy and both spin potentials for separate spin densities.
    ///
    /// # Errors
    /// Returns [`qemicore_common::QError::Cancelled`] if the run is cancelled,
    /// or [`qemicore_common::QError::MemoryExceeded`] if the per-point workspace
    /// does not fit the budget.
    pub fn evaluate(
        &self,
        ctx: &Ctx,
        density_alpha: &Matrix<f64>,
        density_beta: &Matrix<f64>,
    ) -> Result<XcValue> {
        self.quadrature(
            ctx,
            Densities::Open {
                alpha: density_alpha,
                beta: density_beta,
            },
        )
    }

    /// Evaluate for a closed shell, where both spins share `half`.
    ///
    /// `half` is *one* spin's density — half the spin-summed total the SCF
    /// driver carries. The result's potential is [`XcPotential::Same`].
    ///
    /// Bitwise identical to calling [`XcIntegrator::evaluate`] with `half`
    /// twice and taking the alpha potential, and roughly twice as fast: the
    /// density, its gradient and one of the two potential matrices are each
    /// computed once instead of twice.
    ///
    /// # Errors
    /// As [`XcIntegrator::evaluate`].
    pub fn evaluate_closed(&self, ctx: &Ctx, half: &Matrix<f64>) -> Result<XcValue> {
        self.quadrature(ctx, Densities::Closed(half))
    }

    /// This functional on `grid` as well, for the first iterations of an SCF,
    /// or `None` where that would not be a cheaper evaluation of the same
    /// quadrature: `grid` has no fewer points than this integrator's own.
    ///
    /// The functional's stated floor ([`Functional::minimum_grid`]) does not
    /// refuse the twin. The floor is about the grid a result is reported on,
    /// which is this integrator's own and was admitted when it was built;
    /// the twin's values are only ever a starting density or the cheap half
    /// of a defect correction towards this integrator's quadrature. A twin
    /// below the floor says so ([`CoarseQuadrature::below_floor`]), for the
    /// caller that bounds how long it iterates on it.
    ///
    /// # Errors
    /// Propagates the layout's budget admission and cancellation.
    pub fn coarse_twin(&self, ctx: &Ctx, grid: MolecularGrid) -> Result<Option<CoarseQuadrature>> {
        if grid.len() >= self.grid.len() {
            return Ok(None);
        }
        if !matches!(self.route, Route::Blocked(_)) {
            return Ok(None);
        }
        let below_floor = self.functional.minimum_grid().is_some_and(|floor| {
            floor
                .admit(
                    self.functional.name(),
                    grid.settings.radial,
                    grid.settings.angular_degree,
                )
                .is_err()
        });
        let layout =
            blocked::Layout::new(ctx, &self.basis, &grid.points, self.gradients, AO_CUTOFF)?;
        Ok(Some(CoarseQuadrature {
            grid,
            layout,
            below_floor,
        }))
    }

    /// [`Self::evaluate_closed`] on a coarse twin's grid.
    ///
    /// # Errors
    /// As [`Self::evaluate_closed`].
    pub fn evaluate_closed_on(
        &self,
        ctx: &Ctx,
        coarse: &CoarseQuadrature,
        half: &Matrix<f64>,
    ) -> Result<XcValue> {
        coarse.layout.quadrature(
            ctx,
            self.functional.as_ref(),
            &coarse.grid.points,
            &coarse.grid.weights,
            Densities::Closed(half),
        )
    }

    /// [`Self::evaluate`] on a coarse twin's grid.
    ///
    /// # Errors
    /// As [`Self::evaluate`].
    pub fn evaluate_on(
        &self,
        ctx: &Ctx,
        coarse: &CoarseQuadrature,
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
    ) -> Result<XcValue> {
        coarse.layout.quadrature(
            ctx,
            self.functional.as_ref(),
            &coarse.grid.points,
            &coarse.grid.weights,
            Densities::Open { alpha, beta },
        )
    }

    /// The exchange-correlation contribution to a nuclear gradient — **basis
    /// term only**.
    ///
    /// Returns `∂E_xc/∂R_A` per atom, in Hartree per Bohr: the basis-function
    /// term and the **grid response** together. See [`Self::gradient_terms`]
    /// for the two apart, and for what the grid response is.
    ///
    /// # Errors
    /// [`qemicore_common::QError::Cancelled`] on cancellation, and the basis
    /// tables over the memory budget as [`qemicore_common::QError::MemoryExceeded`].
    pub fn gradient(
        &self,
        ctx: &Ctx,
        basis: &BasisSet,
        density_alpha: &Matrix<f64>,
        density_beta: &Matrix<f64>,
    ) -> Result<Vec<[f64; 3]>> {
        Ok(self
            .gradient_terms(ctx, basis, density_alpha, density_beta)?
            .total())
    }

    /// The two terms of `∂E_xc/∂R_A`, apart.
    ///
    /// The **basis term** counts the movement of the basis functions with
    /// their nuclei, `−2 Σ_p w_p Σ_μν v(p) P_μν φ_ν ∇φ_μ` grouped by the atom
    /// `μ` sits on. The **grid response** counts the movement of the
    /// quadrature itself: the grid points are atom-centred and translate with
    /// their owner, `Σ_{p∈A} w_p ∇e(p)` with `∇e = v_α∇ρ_α + v_β∇ρ_β` for a
    /// functional of the density alone; and the Becke weights depend on every
    /// nuclear position through the fuzzy-Voronoi partition, `Σ_p e(p) w_p^{rad}
    /// w_p^{ang} ∂P_{A(p)}/∂R_B`, whose derivative is the partition's closed
    /// form ([`crate::grid::becke::Partition::weight_derivatives_with`]),
    /// held in its tests to forward-mode dual numbers. Neglecting
    /// the grid response is common in production codes and is an approximation
    /// with consequences — a geometry optimization can converge where the
    /// reported gradient vanishes and the energy is not stationary — so it is
    /// computed here, and `tests/dft_gradient.rs` measures what it is worth.
    ///
    /// A functional of the kinetic-energy density adds `(∂e/∂τ_σ) ∂τ_σ/∂R` to
    /// both terms. `τ_σ = ½ Σ_μν P^σ_μν ∇φ_μ·∇φ_ν` moves with the basis
    /// functions through their second derivatives, the same table the `∇ρ`
    /// term already contracts, so nothing further is sampled.
    ///
    /// # Errors
    /// As [`Self::gradient`], and [`qemicore_common::QError::Numeric`] if a
    /// functional of `τ` returns a non-finite value.
    pub fn gradient_terms(
        &self,
        ctx: &Ctx,
        basis: &BasisSet,
        density_alpha: &Matrix<f64>,
        density_beta: &Matrix<f64>,
    ) -> Result<XcGradient> {
        // The gradient of the semilocal part alone is not the functional's.
        crate::functional::composite::refuse(
            self.functional.as_ref(),
            "the analytic nuclear gradient of the exchange-correlation energy",
        )?;
        let atoms = function_atoms(basis);
        let n_atoms = atoms.iter().copied().max().unwrap_or(0) + 1;
        let n_atoms = n_atoms.max(self.grid.owners.iter().max().map_or(0, |a| a + 1));

        // The budget is asked for the derivative tables of the blocks in
        // flight, once: a wave of them, which no thread count exceeds.
        ctx.memory().check(gradient_wave_bytes(
            ctx,
            basis,
            self.grid.len(),
            self.gradients,
        )?)?;

        // One task per block of consecutive points. A block sums its own
        // points in grid order into its own per-atom slots, and the blocks are
        // folded below in block order: the arithmetic is fixed by the block
        // size, a constant, and never by which thread ran which block, how
        // many threads there were, or where a wave ended. (A work-stolen
        // reduction over points would make the result depend on scheduling,
        // which the determinism contract bans; the serial loop this replaces
        // was the other way of keeping it, and left every core but one idle
        // for the longest stage of a geometry step.)
        let mut total = XcGradient {
            basis: vec![[0.0; 3]; n_atoms],
            grid: vec![[0.0; 3]; n_atoms],
        };
        let count = self.grid.len().div_ceil(GRADIENT_BLOCK);
        for wave in (0..count).step_by(GRADIENT_WAVE) {
            let blocks: Vec<Result<XcGradient>> = (wave..(wave + GRADIENT_WAVE).min(count))
                .into_par_iter()
                .map(|block| {
                    let start = block * GRADIENT_BLOCK;
                    let end = (start + GRADIENT_BLOCK).min(self.grid.len());
                    self.gradient_block(
                        ctx,
                        basis,
                        (density_alpha, density_beta),
                        (&atoms, n_atoms),
                        start..end,
                    )
                })
                .collect();
            for block in blocks {
                let block = block?;
                for atom in 0..n_atoms {
                    for axis in 0..3 {
                        total.basis[atom][axis] += block.basis[atom][axis];
                        total.grid[atom][axis] += block.grid[atom][axis];
                    }
                }
            }
        }
        Ok(total)
    }

    /// [`Self::gradient_terms`] over the points `range`, in grid order: this
    /// block's share of both terms, per atom.
    #[allow(
        clippy::too_many_lines,
        reason = "one point loop that follows the formula term by term; the τ terms sit beside \
                  the density and gradient terms they mirror"
    )]
    fn gradient_block(
        &self,
        ctx: &Ctx,
        basis: &BasisSet,
        (density_alpha, density_beta): (&Matrix<f64>, &Matrix<f64>),
        (atoms, n_atoms): (&[usize], usize),
        range: std::ops::Range<usize>,
    ) -> Result<XcGradient> {
        ctx.check_cancelled()?;
        let points = &self.grid.points[range.clone()];
        // Built here, per block, rather than held on the integrator. An LDA
        // functional does not read `∇ρ`, so `XcIntegrator::new` never asks for
        // basis gradients — and an energy-only run should not pay three times
        // the memory and the evaluation cost for an array it never touches. A
        // gradient is taken once per geometry against an SCF's worth of energy
        // evaluations, so recomputing here is the cheap side of that trade.
        // Per block, because the tables of a whole grid — values, gradients
        // and second derivatives of every function at every point — are ten
        // doubles per function per point: gigabytes for a molecule of two
        // dozen atoms, where a block's are a few megabytes and live only as
        // long as its task.
        let with_gradients = basis_eval::evaluate(ctx, basis, points, true)?;
        // A functional reading ∇ρ needs ∂(∇ρ)/∂R, which contracts the second
        // derivatives of the basis functions; one of the density alone does
        // not, and the table is not built for it.
        let hessians = if self.gradients {
            Some(basis_eval::hessians(ctx, basis, points)?)
        } else {
            None
        };
        let gradients =
            with_gradients
                .gradients
                .as_ref()
                .ok_or_else(|| qemicore_common::QError::Internal {
                    location: "xc::gradient".into(),
                    message: "basis gradients were requested and not returned".into(),
                })?;

        let nbf = self.functions();
        let mut basis_term = vec![[0.0; 3]; n_atoms];
        let mut grid_term = vec![[0.0; 3]; n_atoms];
        let mut scratch = Scratch::new(nbf);
        let centres = self.grid.partition.centers().len();
        let mut partition_scratch = crate::grid::becke::DerivativeScratch::new(centres);
        let mut partition_derivative = vec![[0.0; 3]; centres];
        // `r_μ = Σ_ν P_μν φ_ν` and `s_μ = Σ_ν P_μν ∇φ_ν` per spin: every term
        // below is a contraction of these with φ, ∇φ or ∇∇φ.
        let mut r_alpha = vec![0.0; nbf];
        let mut r_beta = vec![0.0; nbf];
        let mut s_alpha = vec![0.0; 3 * nbf];
        let mut s_beta = vec![0.0; 3 * nbf];
        let reads_tau = self.functional.needs_kinetic();
        // `local` indexes this block's tables, `point` the grid.
        for (local, point) in range.enumerate() {
            // The values of the first-derivative table are bitwise those of a
            // values-only one (the sampler forms the value before, and apart
            // from, its gradient), so no second table is needed for `φ`.
            let phi = with_gradients.row(local);
            let rho_alpha = quadratic_form(density_alpha, phi, &mut scratch.row);
            let rho_beta = quadratic_form(density_beta, phi, &mut scratch.row);
            let (grad_alpha, grad_beta) = contract_point(
                (density_alpha, density_beta),
                phi,
                &gradients[local * nbf * 3..(local + 1) * nbf * 3],
                (&mut r_alpha, &mut r_beta),
                (&mut s_alpha, &mut s_beta),
            );
            let density_at = Density {
                rho_alpha,
                rho_beta,
                sigma_aa: dot3(grad_alpha, grad_alpha),
                sigma_ab: dot3(grad_alpha, grad_beta),
                sigma_bb: dot3(grad_beta, grad_beta),
            };
            let weight = self.grid.weights[point];
            if weight == 0.0 || density_at.total() < DENSITY_CUTOFF {
                // The energy skips these points, so their derivative is zero.
                continue;
            }
            // For a functional of `τ`, also `τ_σ` and the coefficients
            // `∂e/∂τ_σ` of its derivative; zeros otherwise.
            let (value, v_tau) = kinetic::value_for_gradient(
                self.functional.as_ref(),
                reads_tau,
                &density_at,
                &gradients[local * nbf * 3..(local + 1) * nbf * 3],
                [&s_alpha, &s_beta],
            )?;
            // The coefficient of ∂(∇ρ_σ) in ∂e: `2 v_σσ ∇ρ_σ + v_σσ' ∇ρ_σ'`.
            let vector_alpha = axpy3(
                2.0 * value.v_sigma_aa,
                grad_alpha,
                value.v_sigma_ab,
                grad_beta,
            );
            let vector_beta = axpy3(
                2.0 * value.v_sigma_bb,
                grad_beta,
                value.v_sigma_ab,
                grad_alpha,
            );

            let owner = self.grid.owners[point];
            // The weights' response at this point: every nucleus moves the
            // Becke partition, and the point itself moves with its owner
            // inside that derivative, `e(p) w^{rad} w^{ang} ∂P/∂R_B` per atom.
            self.grid.partition.weight_derivatives_with(
                owner,
                self.grid.points[point],
                &mut partition_scratch,
                &mut partition_derivative,
            );
            let unpartitioned = self.grid.unpartitioned[point];
            for (atom, d) in partition_derivative.iter().enumerate() {
                for axis in 0..3 {
                    grid_term[atom][axis] += unpartitioned * d[axis] * value.e;
                }
            }

            // Per function μ the bracket
            //   t_μ,l = (v_α r^α_μ + v_β r^β_μ) ∂_l φ_μ
            //         + Σ_k V_α,k (H_μ[l,k] r^α_μ + ∂_l φ_μ s^α_μ,k) + (the same for β),
            // which is ∂e/∂(everything μ carries). The basis term on μ's atom
            // is `−2 w t_μ`: a function centred on A depends on `r − R_A`, so
            // differentiating by the nucleus flips the sign. The integrand's
            // own gradient, which the point's owner carries as the point
            // translates with it, is `+2 Σ_μ t_μ` over every μ.
            let mut integrand_gradient = [0.0; 3];
            for (mu, &atom) in atoms.iter().enumerate() {
                let base = (local * nbf + mu) * 3;
                let scalar = value.v_rho_alpha * r_alpha[mu] + value.v_rho_beta * r_beta[mu];
                let mut t = [0.0; 3];
                for (l, slot) in t.iter_mut().enumerate() {
                    *slot = scalar * gradients[base + l];
                }
                if let Some(h) = &hessians {
                    let hbase = (local * nbf + mu) * 6;
                    for (l, slot) in t.iter_mut().enumerate() {
                        for k in 0..3 {
                            let hlk = h[hbase + basis_eval::HESSIAN_INDEX[l][k]];
                            *slot += vector_alpha[k]
                                * (hlk * r_alpha[mu] + gradients[base + l] * s_alpha[mu * 3 + k])
                                + vector_beta[k]
                                    * (hlk * r_beta[mu] + gradients[base + l] * s_beta[mu * 3 + k]);
                        }
                    }
                    if reads_tau {
                        kinetic::add_gradient_term(
                            &mut t,
                            &h[hbase..hbase + 6],
                            v_tau,
                            [&s_alpha[mu * 3..mu * 3 + 3], &s_beta[mu * 3..mu * 3 + 3]],
                        );
                    }
                }
                for (l, &tl) in t.iter().enumerate() {
                    basis_term[atom][l] -= 2.0 * weight * tl;
                    integrand_gradient[l] += 2.0 * tl;
                }
            }
            for axis in 0..3 {
                grid_term[owner][axis] += weight * integrand_gradient[axis];
            }
        }
        Ok(XcGradient {
            basis: basis_term,
            grid: grid_term,
        })
    }

    /// The table route's kernel over `values` (this integrator's table).
    fn kernel<'a>(&'a self, values: &'a BasisValues) -> Kernel<'a> {
        Kernel {
            functional: self.functional.as_ref(),
            weights: &self.grid.weights,
            values,
            gradients: self.gradients,
            checked: false,
        }
    }

    /// Energy and potential, on the SCF route.
    fn quadrature(&self, ctx: &Ctx, densities: Densities<'_>) -> Result<XcValue> {
        match &self.route {
            Route::Blocked(layout) => layout.quadrature(
                ctx,
                self.functional.as_ref(),
                &self.grid.points,
                &self.grid.weights,
                densities,
            ),
            #[cfg(test)]
            Route::Table => {
                let kernel = self.kernel(self.table(ctx)?);
                if self.functional.needs_kinetic() {
                    kernel.quadrature_with_kinetic(ctx, densities)
                } else {
                    kernel.quadrature(ctx, densities)
                }
            }
        }
    }

    /// The table route's second pass, for the response kernel.
    #[cfg(test)]
    fn assemble(
        &self,
        ctx: &Ctx,
        values: &BasisValues,
        terms: &[PointTerm],
        spin: Spin,
    ) -> Result<Matrix<f64>> {
        self.kernel(values).assemble(ctx, terms, spin)
    }

    /// `∇ρ` at one point from the table, for the table-route consumers.
    fn density_gradient(
        &self,
        values: &BasisValues,
        density: &Matrix<f64>,
        point: usize,
        phi: &[f64],
        scratch: &mut Scratch,
    ) -> [f64; 3] {
        self.kernel(values)
            .density_gradient(density, point, phi, scratch)
    }

    /// Integrate the electron count without evaluating the functional or
    /// potential.
    ///
    /// The density half of the quadrature [`Self::evaluate`] runs — the same
    /// route, the same per-point arithmetic and the same fold — so the value
    /// is bitwise the `electrons` it reports.
    ///
    /// # Errors
    /// Propagates cancellation.
    pub fn electrons(&self, ctx: &Ctx, alpha: &Matrix<f64>, beta: &Matrix<f64>) -> Result<f64> {
        match &self.route {
            Route::Blocked(layout) => {
                layout.electrons(ctx, &self.grid.points, &self.grid.weights, alpha, beta)
            }
            #[cfg(test)]
            Route::Table => self.kernel(self.table(ctx)?).electrons(ctx, alpha, beta),
        }
    }
}

/// Borrowed real quadrature kernel, independent of molecular-grid ownership.
/// Geometry-specific code retains its own grid and lends only these tables.
struct Kernel<'a> {
    functional: &'a dyn Functional,
    weights: &'a [f64],
    values: &'a BasisValues,
    gradients: bool,
    checked: bool,
}

impl Kernel<'_> {
    /// `∫ρ` alone, for diagnostics: the density part of pass one, nothing else.
    ///
    /// `evaluate` pays for the functional at every point and the full
    /// potential assembly of pass two; a caller who wants the one scalar with
    /// a known exact answer — the electron count — was paying for both. The
    /// per-point arithmetic and the serial fold order are exactly pass one's,
    /// so the value is bitwise the `electrons` field `evaluate` returns
    /// (asserted by test).
    ///
    /// # Errors
    /// Returns [`qemicore_common::QError::Cancelled`] if the run is cancelled.
    #[cfg(test)]
    fn electrons(
        &self,
        ctx: &Ctx,
        density_alpha: &Matrix<f64>,
        density_beta: &Matrix<f64>,
    ) -> Result<f64> {
        ctx.check_cancelled()?;
        let nbf = self.values.nbf;
        let points = self.weights.len();
        let mut per_point = vec![0.0_f64; points];
        per_point
            .par_chunks_mut(POINT_CHUNK)
            .enumerate()
            .try_for_each(|(index, chunk)| -> Result<()> {
                ctx.check_cancelled()?;
                let mut scratch = Scratch::new(nbf);
                let start = index * POINT_CHUNK;
                for (offset, slot) in chunk.iter_mut().enumerate() {
                    let p = start + offset;
                    let phi = self.values.row(p);
                    let rho_alpha = quadratic_form(density_alpha, phi, &mut scratch.row);
                    let rho_beta = quadratic_form(density_beta, phi, &mut scratch.row);
                    *slot = self.weights[p] * (rho_alpha + rho_beta);
                }
                Ok(())
            })?;
        // Serial fold in point order — the same sequence `quadrature` uses.
        Ok(per_point.iter().sum())
    }

    /// The quadrature itself. See the module docs for the two-pass structure.
    ///
    /// One route, not two. A serial fused loop was tried alongside this and
    /// dropped: on water/STO-3G — the smallest case in the suite, where the
    /// two-pass buffer traffic is worst relative to the `nbf²` arithmetic it
    /// hides behind — the two are within 4% of each other on one thread, and
    /// the two-pass route is 2.4× faster on eight. There is no regime in the
    /// measured range where the extra path earns its keep.
    fn quadrature(&self, ctx: &Ctx, densities: Densities<'_>) -> Result<XcValue> {
        ctx.check_cancelled()?;
        let points = self.weights.len();
        let closed = matches!(densities, Densities::Closed(_));

        // Pass one. Tasks write disjoint slots, so the schedule cannot affect
        // the contents.
        let _reserved = Reservation::new(ctx, quadrature_workspace_bytes(points)?)?;
        let nbf = self.values.nbf;
        let mut terms = vec![PointTerm::default(); points];
        terms.par_chunks_mut(POINT_CHUNK).enumerate().try_for_each(
            |(index, chunk)| -> Result<()> {
                ctx.check_cancelled()?;
                let mut scratch = Scratch::new(nbf);
                let start = index * POINT_CHUNK;
                for (offset, slot) in chunk.iter_mut().enumerate() {
                    *slot = self.point_term(start + offset, densities, &mut scratch)?;
                }
                Ok(())
            },
        )?;

        // Folded serially in point order: the sums the single-threaded loop made.
        let mut energy = 0.0;
        let mut electrons = 0.0;
        for term in &terms {
            electrons += term.electrons;
            if term.active {
                energy += term.energy;
            }
        }

        // Pass two. One task per block of columns; blocks share no element, so
        // the block size is a cache decision and not a correctness one, and may
        // depend on the thread count without touching the result.
        let alpha = self.assemble(ctx, &terms, Spin::Alpha)?;
        let potential = if closed {
            XcPotential::Same(alpha)
        } else {
            XcPotential::PerSpin {
                alpha,
                beta: self.assemble(ctx, &terms, Spin::Beta)?,
            }
        };

        Ok(XcValue {
            energy,
            potential,
            electrons,
        })
    }

    /// Pass one at a single point: density, functional, and the scalars the
    /// Fock build will need.
    fn point_term(
        &self,
        p: usize,
        densities: Densities<'_>,
        scratch: &mut Scratch,
    ) -> Result<PointTerm> {
        let phi = self.values.row(p);
        let weight = self.weights[p];
        let gradients = self.gradients;

        // The closed-shell saving: one contraction, used for both spins. The
        // two are the same expression on the same matrix, so taking the value
        // twice is bitwise what evaluating it twice would give.
        let (rho_alpha, rho_beta) = match densities {
            Densities::Closed(p_half) => {
                let rho = quadratic_form(p_half, phi, &mut scratch.row);
                (rho, rho)
            }
            Densities::Open { alpha, beta } => (
                quadratic_form(alpha, phi, &mut scratch.row),
                quadratic_form(beta, phi, &mut scratch.row),
            ),
        };

        // `∇ρ_σ = 2 Σ_μν P_μν φ_μ ∇φ_ν`: the factor of two is the product
        // rule on a symmetric density matrix.
        let (grad_alpha, grad_beta) = match (gradients, densities) {
            (false, _) => ([0.0; 3], [0.0; 3]),
            (true, Densities::Closed(p_half)) => {
                let grad = self.density_gradient(p_half, p, phi, scratch);
                (grad, grad)
            }
            (true, Densities::Open { alpha, beta }) => (
                self.density_gradient(alpha, p, phi, scratch),
                self.density_gradient(beta, p, phi, scratch),
            ),
        };

        functional_term(
            self.functional,
            weight,
            gradients,
            self.checked,
            matches!(densities, Densities::Closed(_)),
            [rho_alpha, rho_beta],
            [grad_alpha, grad_beta],
        )
    }

    /// Pass two: `V^σ_μν = Σ_p …`, one spin, blocked over columns.
    ///
    /// [`Matrix`] is column-major, so a block of columns is a contiguous slice
    /// and the blocks partition the buffer exactly.
    fn assemble(&self, ctx: &Ctx, terms: &[PointTerm], spin: Spin) -> Result<Matrix<f64>> {
        let nbf = self.values.nbf;
        let mut data = vec![0.0; nbf * nbf];

        // One block per thread. Each block re-reads every point, so wider
        // blocks were expected to win on memory traffic; measured, they lose
        // badly — holding blocks to eight columns or more cost 1.6× on the CH2
        // chain and 4× at thirty-two. Parallelism dominates the re-read.
        //
        // None of this touches the result. Blocks own disjoint columns, so the
        // count is a performance parameter and nothing else, which is why it is
        // allowed to depend on the thread count at all.
        let blocks = rayon::current_num_threads().clamp(1, nbf.max(1));
        let block = nbf.div_ceil(blocks).max(1);

        data.par_chunks_mut(block * nbf).enumerate().try_for_each(
            |(index, columns)| -> Result<()> {
                ctx.check_cancelled()?;
                let first = index * block;
                for (p, term) in terms.iter().enumerate() {
                    if !term.active {
                        continue;
                    }
                    if p.is_multiple_of(CANCEL_STRIDE) {
                        ctx.check_cancelled()?;
                    }
                    self.accumulate(p, term, spin, first, columns);
                }
                Ok(())
            },
        )?;

        Matrix::from_col_major(nbf, nbf, data)
    }

    /// Add point `p`'s contribution to a block of columns of one spin's `V`.
    ///
    /// The single arithmetic kernel of this module: both the fused and the
    /// two-pass route call it, which is what makes their agreement structural
    /// rather than a coincidence two copies happen to preserve. `columns` holds
    /// `nbf` entries per column and begins at column `first`.
    fn accumulate(
        &self,
        p: usize,
        term: &PointTerm,
        spin: Spin,
        first: usize,
        columns: &mut [f64],
    ) {
        let phi = self.values.row(p);
        let weight = self.weights[p];
        let (scale, vector) = match spin {
            Spin::Alpha => (term.scale_alpha, term.vector_alpha),
            Spin::Beta => (term.scale_beta, term.vector_beta),
        };

        // One fetch per point, not `nbf²` `Option` dispatches: the per-call
        // match in `gradient()` was measured by the audit as a real cost in
        // this innermost loop. Same values, same arithmetic.
        let grads = self.values.gradients_at(p);
        for (offset, column) in columns.chunks_mut(self.values.nbf).enumerate() {
            let nu = first + offset;
            let phi_nu = phi[nu];
            match grads {
                None => {
                    for (mu, slot) in column.iter_mut().enumerate() {
                        // Zero kills the whole local term, and the local term
                        // is all there is on this branch.
                        if phi[mu] == 0.0 {
                            continue;
                        }
                        *slot += scale * (phi[mu] * phi_nu);
                    }
                }
                Some(grads) => {
                    // No skip here: the gradient term does not vanish where
                    // `φ_μ = 0` — `φ_μ ∇φ_ν + φ_ν ∇φ_μ` keeps its second half —
                    // so skipping would fill column `μ` and leave row `μ`
                    // empty, and hand the eigensolver an unsymmetric Fock
                    // matrix. It refused, which is how this was found.
                    let grad_nu = [grads[nu * 3], grads[nu * 3 + 1], grads[nu * 3 + 2]];
                    for (mu, slot) in column.iter_mut().enumerate() {
                        let grad_mu = &grads[mu * 3..mu * 3 + 3];
                        // φ_μ ∇φ_ν + φ_ν ∇φ_μ
                        let combined = [
                            phi[mu] * grad_nu[0] + phi_nu * grad_mu[0],
                            phi[mu] * grad_nu[1] + phi_nu * grad_mu[1],
                            phi[mu] * grad_nu[2] + phi_nu * grad_mu[2],
                        ];
                        *slot += scale * (phi[mu] * phi_nu) + weight * dot3(vector, combined);
                    }
                }
            }
        }
    }
}

/// Shared pointwise functional/spin/cutoff convention for real and complex bases.
#[allow(clippy::float_cmp)] // Exact closed-spin equality is a contract, not an approximate test.
fn functional_term(
    functional: &dyn Functional,
    weight: f64,
    gradients: bool,
    checked: bool,
    closed: bool,
    [rho_alpha, rho_beta]: [f64; 2],
    [grad_alpha, grad_beta]: [[f64; 3]; 2],
) -> Result<PointTerm> {
    let point = Density {
        rho_alpha,
        rho_beta,
        sigma_aa: dot3(grad_alpha, grad_alpha),
        sigma_ab: dot3(grad_alpha, grad_beta),
        sigma_bb: dot3(grad_beta, grad_beta),
    };
    let electrons = weight * (rho_alpha + rho_beta);
    if checked
        && [
            rho_alpha,
            rho_beta,
            point.sigma_aa,
            point.sigma_ab,
            point.sigma_bb,
            electrons,
        ]
        .iter()
        .any(|v| !v.is_finite())
    {
        return Err(sampled_numeric("nonfinite sampled density or gradient"));
    }
    if point.total() < DENSITY_CUTOFF {
        return Ok(PointTerm {
            electrons,
            active: false,
            ..PointTerm::default()
        });
    }

    let value = functional.evaluate(&point);
    if checked {
        if [
            value.e,
            value.v_rho_alpha,
            value.v_rho_beta,
            value.v_sigma_aa,
            value.v_sigma_ab,
            value.v_sigma_bb,
        ]
        .iter()
        .any(|v| !v.is_finite())
        {
            return Err(sampled_numeric("nonfinite functional energy or derivative"));
        }
        if closed
            && (value.v_rho_alpha != value.v_rho_beta
                || (gradients && value.v_sigma_aa != value.v_sigma_bb))
        {
            return Err(sampled_numeric(
                "closed quadrature requires equal spin potentials",
            ));
        }
    }

    // The gradient part of the potential contracts against
    // `∇(φ_μ φ_ν) = φ_μ ∇φ_ν + φ_ν ∇φ_μ`, so it is assembled as a vector
    // per spin and dotted with that.
    //
    // `σ_αα` enters `∇ρ_α` twice, hence the two; `σ_αβ` enters each spin
    // once, and pairs with the *other* spin's gradient.
    Ok(PointTerm {
        scale_alpha: weight * value.v_rho_alpha,
        scale_beta: weight * value.v_rho_beta,
        vector_alpha: axpy3(
            2.0 * value.v_sigma_aa,
            grad_alpha,
            value.v_sigma_ab,
            grad_beta,
        ),
        vector_beta: axpy3(
            2.0 * value.v_sigma_bb,
            grad_beta,
            value.v_sigma_ab,
            grad_alpha,
        ),
        energy: weight * value.e,
        electrons,
        active: true,
    })
}

/// Which spin channel is being accumulated.
#[derive(Debug, Clone, Copy)]
enum Spin {
    /// Alpha.
    Alpha,
    /// Beta.
    Beta,
}

fn sampled_numeric(message: &str) -> qemicore_common::QError {
    qemicore_common::QError::Numeric {
        operation: "xc/sampled".into(),
        message: message.into(),
    }
}

impl Kernel<'_> {
    /// `∇ρ = Σ_μν P_μν (φ_μ ∇φ_ν + φ_ν ∇φ_μ)` at point `p`.
    ///
    /// Written without assuming `P` is symmetric. It always is in a real
    /// calculation, and the shorter `2 Σ_μν P_μν φ_ν ∇φ_μ` is bitwise identical
    /// when it is — but that form is *wrong* for an unsymmetric `P`, and the
    /// finite-difference check that validates the gradient Fock term perturbs a
    /// single matrix element, which makes `P` unsymmetric by construction. The
    /// choice is between a routine that is right in general and a test that
    /// cannot be written.
    fn density_gradient(
        &self,
        density: &Matrix<f64>,
        p: usize,
        phi: &[f64],
        scratch: &mut Scratch,
    ) -> [f64; 3] {
        let n = phi.len();
        // `row[μ] = Σ_ν P_μν φ_ν` pairs with `∇φ_μ`; `column[ν] = Σ_μ P_μν φ_μ`
        // pairs with `∇φ_ν`. For symmetric `P` the two coincide.
        //
        // Cleared rather than reallocated: the buffers are reused across every
        // point of a rayon task, and a stale value here would be a wrong
        // gradient rather than a crash.
        let (row, column) = (&mut scratch.row, &mut scratch.column);
        row.fill(0.0);
        column.fill(0.0);
        // Interchanged to walk contiguous columns of the column-major matrix
        // instead of striding it with a bounds-checked `get` per element. The
        // interchange is invisible to the numbers: each `row[μ]` still receives
        // its contributions in ascending `ν` and each `column[ν]` in ascending
        // `μ`, and per-accumulator order is all floating-point addition sees.
        for (nu, &phi_nu) in phi.iter().enumerate() {
            let col = density.column(nu);
            for (mu, &element) in col.iter().enumerate() {
                row[mu] += element * phi_nu;
                column[nu] += element * phi[mu];
            }
        }

        let grads = self.values.gradients_at(p);
        let mut out = [0.0; 3];
        for mu in 0..n {
            let weight = row[mu] + column[mu];
            if weight == 0.0 {
                continue;
            }
            let grad_mu = grads.map_or([0.0; 3], |g| [g[mu * 3], g[mu * 3 + 1], g[mu * 3 + 2]]);
            for axis in 0..3 {
                out[axis] += weight * grad_mu[axis];
            }
        }
        out
    }
}

/// At one point, `r_μ = Σ_ν P_μν φ_ν` and `s_μ = Σ_ν P_μν ∇φ_ν` per spin into
/// the given buffers, and the density gradients `∇ρ_σ = 2 Σ_μ r^σ_μ ∇φ_μ`
/// they give. `gradients` is this point's `nbf × 3` slice.
fn contract_point(
    (density_alpha, density_beta): (&Matrix<f64>, &Matrix<f64>),
    phi: &[f64],
    gradients: &[f64],
    (r_alpha, r_beta): (&mut [f64], &mut [f64]),
    (s_alpha, s_beta): (&mut [f64], &mut [f64]),
) -> ([f64; 3], [f64; 3]) {
    let nbf = phi.len();
    let mut grad_alpha = [0.0; 3];
    let mut grad_beta = [0.0; 3];
    for mu in 0..nbf {
        let (mut ra, mut rb) = (0.0, 0.0);
        let (mut sa, mut sb) = ([0.0; 3], [0.0; 3]);
        for (nu, &phi_nu) in phi.iter().enumerate() {
            let pa = density_alpha.get(mu, nu);
            let pb = density_beta.get(mu, nu);
            ra += pa * phi_nu;
            rb += pb * phi_nu;
            for k in 0..3 {
                sa[k] += pa * gradients[nu * 3 + k];
                sb[k] += pb * gradients[nu * 3 + k];
            }
        }
        r_alpha[mu] = ra;
        r_beta[mu] = rb;
        s_alpha[mu * 3..mu * 3 + 3].copy_from_slice(&sa);
        s_beta[mu * 3..mu * 3 + 3].copy_from_slice(&sb);
        for k in 0..3 {
            grad_alpha[k] += 2.0 * ra * gradients[mu * 3 + k];
            grad_beta[k] += 2.0 * rb * gradients[mu * 3 + k];
        }
    }
    (grad_alpha, grad_beta)
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[2].mul_add(b[2], a[0].mul_add(b[0], a[1] * b[1]))
}

fn axpy3(sa: f64, a: [f64; 3], sb: f64, b: [f64; 3]) -> [f64; 3] {
    [
        sa.mul_add(a[0], sb * b[0]),
        sa.mul_add(a[1], sb * b[1]),
        sa.mul_add(a[2], sb * b[2]),
    ]
}

/// `Σ_μν P_μν φ_μ φ_ν`.
///
/// Walks columns of the column-major matrix instead of striding rows through a
/// bounds-checked `get`. The per-`μ` partial in `row_buf` receives its terms in
/// ascending `ν` — the order the old inner loop used — and the outer
/// accumulation keeps both its `μ` order and its `φ_μ = 0` skip, so the result
/// is bitwise the old one. (No skip on `φ_ν = 0`: the old loop *added* those
/// `±0.0` products, and omitting an addition is a bitwise change even when it
/// is an addition of zero.)
fn quadratic_form(density: &Matrix<f64>, phi: &[f64], row_buf: &mut [f64]) -> f64 {
    let n = phi.len();
    row_buf.fill(0.0);
    for (nu, &phi_nu) in phi.iter().enumerate() {
        let col = density.column(nu);
        for (mu, &element) in col.iter().enumerate() {
            row_buf[mu] += element * phi_nu;
        }
    }
    let mut acc = 0.0;
    for mu in 0..n {
        if phi[mu] == 0.0 {
            continue;
        }
        acc += phi[mu] * row_buf[mu];
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::lda::{Slater, Svwn};
    use crate::functional::pbe::PbeExchangeVwn;
    use crate::grid::{GridSettings, MolecularGrid};
    use qemicore_common::ctx::Ctx;
    use qemicore_ints::MdEngine;
    use qemicore_mol::{Atom, Molecule, Point};
    use qemicore_scf::rhf::{self, ScfSettings};
    use qemicore_scf::stability::StabilityMode;

    /// The quadrature as one serial loop over points, accumulating straight
    /// into the matrices.
    ///
    /// The arithmetic of the table route, kept as an oracle in two roles. The
    /// table route's two passes ([`Kernel::quadrature`]) claim to be
    /// *bitwise* this loop, a claim only a second implementation can check.
    /// And the SCF route (`blocked.rs`), a different arithmetic, is held to
    /// it within a tolerance of rounding size: an independent formulation of
    /// the same sums, from the old table rather than from per-block values.
    ///
    /// Deliberately naive: no blocking, no early exits beyond the two the real
    /// code has, and no parallelism.
    fn serial_reference(
        integrator: &XcIntegrator,
        density_alpha: &Matrix<f64>,
        density_beta: &Matrix<f64>,
    ) -> (f64, f64, Matrix<f64>, Matrix<f64>) {
        let values = integrator.table(&Ctx::new()).expect("table");
        let nbf = values.nbf;
        let gradients = integrator.functional.needs_gradient();
        let mut fock_alpha = Matrix::zeros(nbf, nbf);
        let mut fock_beta = Matrix::zeros(nbf, nbf);
        let mut energy = 0.0;
        let mut electrons = 0.0;
        let mut scratch = Scratch::new(nbf);

        for p in 0..integrator.grid.len() {
            let phi = values.row(p);
            let weight = integrator.grid.weights[p];

            let rho_alpha = quadratic_form(density_alpha, phi, &mut scratch.row);
            let rho_beta = quadratic_form(density_beta, phi, &mut scratch.row);
            electrons += weight * (rho_alpha + rho_beta);

            let (grad_alpha, grad_beta) = if gradients {
                (
                    integrator.density_gradient(values, density_alpha, p, phi, &mut scratch),
                    integrator.density_gradient(values, density_beta, p, phi, &mut scratch),
                )
            } else {
                ([0.0; 3], [0.0; 3])
            };

            let point = Density {
                rho_alpha,
                rho_beta,
                sigma_aa: dot3(grad_alpha, grad_alpha),
                sigma_ab: dot3(grad_alpha, grad_beta),
                sigma_bb: dot3(grad_beta, grad_beta),
            };
            if point.total() < DENSITY_CUTOFF {
                continue;
            }
            let value = integrator.functional.evaluate(&point);
            energy += weight * value.e;

            let vector_alpha = axpy3(
                2.0 * value.v_sigma_aa,
                grad_alpha,
                value.v_sigma_ab,
                grad_beta,
            );
            let vector_beta = axpy3(
                2.0 * value.v_sigma_bb,
                grad_beta,
                value.v_sigma_ab,
                grad_alpha,
            );

            let scale_alpha = weight * value.v_rho_alpha;
            let scale_beta = weight * value.v_rho_beta;
            for mu in 0..nbf {
                if phi[mu] == 0.0 && !gradients {
                    continue;
                }
                let grad_mu = values.gradient(p, mu);
                for nu in 0..nbf {
                    let product = phi[mu] * phi[nu];
                    let mut term_alpha = scale_alpha * product;
                    let mut term_beta = scale_beta * product;
                    if gradients {
                        let grad_nu = values.gradient(p, nu);
                        let combined = [
                            phi[mu] * grad_nu[0] + phi[nu] * grad_mu[0],
                            phi[mu] * grad_nu[1] + phi[nu] * grad_mu[1],
                            phi[mu] * grad_nu[2] + phi[nu] * grad_mu[2],
                        ];
                        term_alpha += weight * dot3(vector_alpha, combined);
                        term_beta += weight * dot3(vector_beta, combined);
                    }
                    fock_alpha.set(mu, nu, fock_alpha.get(mu, nu) + term_alpha);
                    fock_beta.set(mu, nu, fock_beta.get(mu, nu) + term_beta);
                }
            }
        }

        (energy, electrons, fock_alpha, fock_beta)
    }

    /// Assert two matrices agree in every bit, naming the first that does not.
    fn same_bits(label: &str, got: &Matrix<f64>, want: &Matrix<f64>) {
        assert_eq!(got.rows(), want.rows(), "{label}: shape");
        for mu in 0..got.rows() {
            for nu in 0..got.cols() {
                let (a, b) = (got.get(mu, nu), want.get(mu, nu));
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{label}[{mu},{nu}]: {a:.17e} vs {b:.17e} (differ by {:e})",
                    a - b
                );
            }
        }
    }

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::angstrom(0.0, 0.757, 0.587)).expect("H"),
                Atom::new("H", Point::angstrom(0.0, -0.757, 0.587)).expect("H"),
            ],
            0,
            1,
        )
        .expect("molecule")
    }

    /// A converged Hartree–Fock density to integrate: real, not invented.
    fn converged(mol: &Molecule) -> (BasisSet, Matrix<f64>) {
        let basis = BasisSet::build("STO-3G", mol).expect("basis");
        let mut settings = ScfSettings::default();
        settings.stability.mode = StabilityMode::Off;
        let result = rhf::run(&Ctx::new(), mol, &basis, &MdEngine::new(), settings).expect("scf");
        (basis, result.density)
    }

    fn integrator(mol: &Molecule, basis: &BasisSet, settings: GridSettings) -> XcIntegrator {
        let grid = MolecularGrid::build(&Ctx::new(), mol, settings).expect("grid");
        XcIntegrator::new(&Ctx::new(), Box::new(Svwn), grid, basis).expect("integrator")
    }

    /// The table route's two-pass parallel quadrature must reproduce the
    /// serial loop bitwise.
    ///
    /// The load-bearing test for the table route's claim; the consumers that
    /// walk the table (the response kernel, the London moments, the `τ`
    /// route's assembly) share its passes. A spin-polarized density is used
    /// deliberately: equal spin densities would let a beta channel
    /// accidentally wired to alpha pass.
    #[test]
    fn the_table_route_matches_the_serial_loop_bitwise() {
        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");
        let quarter = half.axpy(-0.5, &half).expect("quarter");
        let ctx = Ctx::new();

        for (name, functional) in [
            ("SVWN", Box::new(Svwn) as Box<dyn Functional>),
            ("PBE-x/VWN", Box::new(PbeExchangeVwn)),
        ] {
            let grid = MolecularGrid::build(&ctx, &mol, GridSettings::medium()).expect("grid");
            let integrator =
                XcIntegrator::new(&Ctx::new(), functional, grid, &basis).expect("integrator");

            let (energy, electrons, fock_alpha, fock_beta) =
                serial_reference(&integrator, &half, &quarter);

            let open = Densities::Open {
                alpha: &half,
                beta: &quarter,
            };
            {
                let values = integrator.table(&ctx).expect("table");
                let got = integrator
                    .kernel(values)
                    .quadrature(&ctx, open)
                    .expect("xc");
                assert_eq!(
                    got.energy.to_bits(),
                    energy.to_bits(),
                    "{name}: E_xc {:.17e} vs the serial loop's {energy:.17e}",
                    got.energy
                );
                assert_eq!(
                    got.electrons.to_bits(),
                    electrons.to_bits(),
                    "{name}: electron count differs from the serial loop"
                );
                same_bits(
                    &format!("{name} V_alpha"),
                    got.potential.alpha(),
                    &fock_alpha,
                );
                same_bits(&format!("{name} V_beta"), got.potential.beta(), &fock_beta);
            }
        }
    }

    /// The SCF route agrees with the serial point loop to rounding.
    ///
    /// Two formulations of the same sums: per-block GEMMs over values computed
    /// on the fly and screened at [`AO_CUTOFF`], against a point loop over
    /// the full table. They cannot agree bitwise (the summation order differs
    /// by design), and a tolerance of `1e-12` relative is far below anything
    /// physical yet far above rounding, so a wrong index, a dropped spin
    /// channel, a missing factor in `S = P + Pᵀ` or a screening radius that
    /// cuts real density all fail it. Spin-polarized for the same reason as
    /// the bitwise test above.
    #[test]
    fn the_scf_route_agrees_with_the_serial_loop() {
        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");
        let quarter = half.axpy(-0.5, &half).expect("quarter");
        let ctx = Ctx::new();

        for (name, functional) in [
            ("SVWN", Box::new(Svwn) as Box<dyn Functional>),
            ("PBE-x/VWN", Box::new(PbeExchangeVwn)),
        ] {
            let grid = MolecularGrid::build(&ctx, &mol, GridSettings::medium()).expect("grid");
            let integrator =
                XcIntegrator::new(&Ctx::new(), functional, grid, &basis).expect("integrator");
            let (energy, electrons, fock_alpha, fock_beta) =
                serial_reference(&integrator, &half, &quarter);
            let got = integrator.evaluate(&ctx, &half, &quarter).expect("xc");
            assert!(
                (got.energy - energy).abs() <= 1e-12 * energy.abs(),
                "{name}: E_xc {:.15e} vs the loop's {energy:.15e}",
                got.energy
            );
            assert!(
                (got.electrons - electrons).abs() <= 1e-12 * electrons.abs(),
                "{name}: ∫ρ {:.15e} vs the loop's {electrons:.15e}",
                got.electrons
            );
            for (label, a, b) in [
                ("alpha", got.potential.alpha(), &fock_alpha),
                ("beta", got.potential.beta(), &fock_beta),
            ] {
                let scale = b.max_abs();
                let error = a.axpy(-1.0, b).expect("difference").max_abs();
                assert!(
                    error <= 1e-12 * scale,
                    "{name} V_{label}: off by {error:e} against a largest element {scale:e}"
                );
            }
            // The table this oracle built is the table route's; the SCF route
            // did not need one.
            assert!(integrator.table.get().is_some());
        }
    }

    /// The SCF route builds no basis-value table.
    #[test]
    fn the_scf_route_holds_no_table() {
        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");
        let ctx = Ctx::new();
        let integrator = integrator(&mol, &basis, GridSettings::coarse());
        integrator.evaluate_closed(&ctx, &half).expect("closed");
        integrator.evaluate(&ctx, &half, &half).expect("open");
        integrator.electrons(&ctx, &half, &half).expect("electrons");
        assert!(integrator.table.get().is_none());
        // Nor does the response kernel, which runs on the same route.
        integrator
            .response_closed(&ctx, &half, &half)
            .expect("response");
        assert!(integrator.table.get().is_none());
        // A table-route consumer builds it once, and keeps it.
        integrator.table(&ctx).expect("table");
        assert!(integrator.table.get().is_some());
    }

    /// The closed-shell shortcut must give exactly what the general path gives.
    ///
    /// It computes the density, its gradient and one potential matrix once
    /// instead of twice, which is only sound if "twice" was redundant. Bitwise
    /// is the right bar: anything looser would hide a genuine asymmetry between
    /// the spin channels behind a tolerance.
    #[test]
    fn the_closed_shell_path_matches_the_general_one_bitwise() {
        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");
        let ctx = Ctx::new();

        for (name, functional) in [
            ("SVWN", Box::new(Svwn) as Box<dyn Functional>),
            ("PBE-x/VWN", Box::new(PbeExchangeVwn)),
        ] {
            let grid = MolecularGrid::build(&ctx, &mol, GridSettings::medium()).expect("grid");
            let integrator =
                XcIntegrator::new(&Ctx::new(), functional, grid, &basis).expect("integrator");

            let open = Densities::Open {
                alpha: &half,
                beta: &half,
            };
            let shut = Densities::Closed(&half);
            {
                let general = integrator.quadrature(&ctx, open).expect("xc");
                let closed = integrator.quadrature(&ctx, shut).expect("xc");

                assert_eq!(
                    closed.energy.to_bits(),
                    general.energy.to_bits(),
                    "{name}: {:.17e} vs {:.17e}",
                    closed.energy,
                    general.energy
                );
                assert_eq!(closed.electrons.to_bits(), general.electrons.to_bits());
                same_bits(
                    &format!("{name} closed V"),
                    closed.potential.alpha(),
                    general.potential.alpha(),
                );
                assert!(
                    matches!(closed.potential, XcPotential::Same(_)),
                    "{name}: the closed path built two matrices after all"
                );
            }
        }
    }

    /// The result must not depend on how many threads rayon happens to have.
    ///
    /// The contract that the two-pass structure exists to keep.
    /// One thread against many is the sharpest form: if any accumulation were
    /// shared between tasks, the two would diverge in the last bits.
    #[test]
    fn the_quadrature_is_independent_of_the_thread_count() {
        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");
        let quarter = half.axpy(-0.5, &half).expect("quarter");
        let ctx = Ctx::new();
        let grid = MolecularGrid::build(&ctx, &mol, GridSettings::medium()).expect("grid");
        let integrator = XcIntegrator::new(&Ctx::new(), Box::new(PbeExchangeVwn), grid, &basis)
            .expect("integrator");

        let in_pool = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool")
                .install(|| {
                    integrator
                        .quadrature(
                            &ctx,
                            Densities::Open {
                                alpha: &half,
                                beta: &quarter,
                            },
                        )
                        .expect("xc")
                })
        };

        let one = in_pool(1);
        for threads in [2, 3, 8] {
            let many = in_pool(threads);
            assert_eq!(
                many.energy.to_bits(),
                one.energy.to_bits(),
                "E_xc moved between 1 and {threads} threads: {:.17e} vs {:.17e}",
                many.energy,
                one.energy
            );
            same_bits(
                &format!("V_alpha on {threads} threads"),
                many.potential.alpha(),
                one.potential.alpha(),
            );
            same_bits(
                &format!("V_beta on {threads} threads"),
                many.potential.beta(),
                one.potential.beta(),
            );
        }
    }

    /// The density-only pass returns bitwise the `electrons` of the full one.
    ///
    /// It exists to be cheaper, not different: same per-point arithmetic, same
    /// serial fold order, no functional and no Fock assembly.
    #[test]
    fn the_density_only_pass_matches_the_full_quadrature_bitwise() {
        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");
        let quarter = half.axpy(-0.5, &half).expect("quarter");
        let ctx = Ctx::new();
        let grid = MolecularGrid::build(&ctx, &mol, GridSettings::medium()).expect("grid");
        let integrator =
            XcIntegrator::new(&ctx, Box::new(PbeExchangeVwn), grid, &basis).expect("integrator");

        let full = integrator.evaluate(&ctx, &half, &quarter).expect("full");
        let cheap = integrator.electrons(&ctx, &half, &quarter).expect("cheap");
        assert_eq!(
            cheap.to_bits(),
            full.electrons.to_bits(),
            "the diagnostic pass drifted from the quadrature: {cheap:.17e} vs {:.17e}",
            full.electrons
        );
    }

    /// The grid must recover the electron count of a real converged density.
    ///
    /// The check that turns the grid from "integrates Gaussians" into
    /// "integrates chemistry": `∫ρ` has an exactly known value, and every part
    /// of the pipeline has to be right for it to come out.
    #[test]
    fn the_quadrature_recovers_the_electron_count() {
        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");

        // Measured, not hoped for. The number that matters is `medium`: two
        // parts in ten million of an electron, which is well inside the error
        // of the functional itself.
        for (settings, tolerance) in [
            (GridSettings::coarse(), 2e-4),
            (GridSettings::medium(), 5e-6),
            (GridSettings::fine(), 1e-7),
        ] {
            let value = integrator(&mol, &basis, settings)
                .evaluate(&Ctx::new(), &half, &half)
                .expect("xc");
            let error = (value.electrons - 10.0).abs();
            assert!(
                error < tolerance,
                "{settings:?} recovers {:.10} electrons, off by {error:e}",
                value.electrons
            );
        }
    }

    /// And the electron count must keep improving, so the tolerances above
    /// cannot be satisfied by a grid that has stopped converging.
    #[test]
    fn the_electron_count_converges_with_the_grid() {
        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");

        let mut previous = f64::INFINITY;
        for settings in [
            GridSettings::coarse(),
            GridSettings::medium(),
            GridSettings::fine(),
        ] {
            let error = (integrator(&mol, &basis, settings)
                .evaluate(&Ctx::new(), &half, &half)
                .expect("xc")
                .electrons
                - 10.0)
                .abs();
            assert!(
                error < 0.1 * previous,
                "{settings:?}: {error:e} is not a clear improvement on {previous:e}"
            );
            previous = error;
        }
    }

    /// The identity that ties the energy and the potential together:
    /// `∂E_xc/∂P^σ_μν = V^σ_μν`.
    ///
    /// It is the matrix-level analogue of the pointwise derivative check, and it
    /// catches a different class of error — a wrong weight, a transposed basis
    /// index, or the two spin channels swapped. The pointwise check cannot see
    /// any of those, because they all live in the quadrature rather than in the
    /// functional.
    #[test]
    fn the_potential_is_the_derivative_of_the_energy() {
        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");
        let integrator = integrator(&mol, &basis, GridSettings::coarse());
        let ctx = Ctx::new();

        let reference = integrator.evaluate(&ctx, &half, &half).expect("xc");
        let nbf = basis.n_functions();
        // Large enough that the energy difference clears the noise floor. At
        // `1e-6` the smallest matrix elements move `E_xc` by `5e-13` against a
        // total near `-8`, which is where `f64` runs out and the "mismatch" is
        // the finite difference rather than the potential.
        let step = 1e-4;

        // A spread of elements: diagonal, near-diagonal and far off-diagonal.
        for (mu, nu) in [(0, 0), (1, 1), (0, 1), (2, 5), (3, 6), (6, 6)] {
            if mu >= nbf || nu >= nbf {
                continue;
            }
            let displaced = |sign: f64| {
                let mut p = half.clone();
                p.set(mu, nu, p.get(mu, nu) + sign * step);
                integrator.evaluate(&ctx, &p, &half).expect("xc").energy
            };
            let numeric = (displaced(1.0) - displaced(-1.0)) / (2.0 * step);
            let analytic = reference.potential.alpha().get(mu, nu);
            // Relative, with an absolute floor for the same reason.
            assert!(
                (analytic - numeric).abs() < 1e-6 * numeric.abs() + 1e-9,
                "V_alpha[{mu},{nu}] is {analytic:.12} but ∂E/∂P gives {numeric:.12}"
            );
        }
    }

    /// A closed-shell density must give identical potentials for the two spins.
    #[test]
    fn a_closed_shell_density_gives_equal_spin_potentials() {
        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");
        let value = integrator(&mol, &basis, GridSettings::coarse())
            .evaluate(&Ctx::new(), &half, &half)
            .expect("xc");

        let difference = value
            .potential
            .alpha()
            .axpy(-1.0, value.potential.beta())
            .expect("difference")
            .max_abs();
        assert!(
            difference < 1e-15,
            "the spin potentials differ by {difference:e}"
        );
    }

    /// `V_xc` must be symmetric: it is built from `φ_μ φ_ν`, which is.
    #[test]
    fn the_potential_matrix_is_symmetric() {
        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");
        let value = integrator(&mol, &basis, GridSettings::coarse())
            .evaluate(&Ctx::new(), &half, &half)
            .expect("xc");
        assert!(value.potential.alpha().is_symmetric(1e-14));
    }

    /// The exchange energy of a spin-polarized density must equal the value the
    /// exact spin-scaling relation predicts from two closed-shell calculations.
    ///
    /// The pointwise version of this is already tested; this is the same
    /// identity carried through the quadrature, which is where a spin channel
    /// could be dropped or double-counted.
    #[test]
    fn quadrature_preserves_the_exchange_spin_scaling_relation() {
        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");
        let quarter = half.axpy(-0.5, &half).expect("quarter");
        let zero = Matrix::zeros(basis.n_functions(), basis.n_functions());

        let grid = MolecularGrid::build(&Ctx::new(), &mol, GridSettings::coarse()).expect("grid");
        let integrator =
            XcIntegrator::new(&Ctx::new(), Box::new(Slater), grid, &basis).expect("integrator");
        let ctx = Ctx::new();

        // A deliberately unequal pair of spin densities.
        let mixed = integrator
            .evaluate(&ctx, &half, &quarter)
            .expect("xc")
            .energy;
        let from_alpha = integrator.evaluate(&ctx, &half, &half).expect("xc").energy;
        let from_beta = integrator
            .evaluate(&ctx, &quarter, &quarter)
            .expect("xc")
            .energy;
        let scaled = 0.5 * (from_alpha + from_beta);

        assert!(
            (mixed - scaled).abs() < 1e-12 * mixed.abs(),
            "spin scaling fails through the quadrature: {mixed:.12} vs {scaled:.12}"
        );
        // And the empty channel contributes nothing.
        let alpha_only = integrator.evaluate(&ctx, &half, &zero).expect("xc").energy;
        assert!(alpha_only < 0.0 && alpha_only > mixed);
    }

    /// The same `∂E_xc/∂P = V_xc` identity, now for a functional that reads the
    /// gradient.
    ///
    /// This is what validates the gradient term in the Fock build — the
    /// contraction against `φ_μ ∇φ_ν + φ_ν ∇φ_μ`, the factor of two on `σ_αα`,
    /// and the cross-spin pairing of `σ_αβ`. None of it is visible in the
    /// functional's own derivative check, and all of it is invisible in the
    /// energy alone, because the energy is right whatever the potential does.
    #[test]
    fn the_gradient_potential_is_the_derivative_of_the_energy() {
        use crate::functional::pbe::PbeExchangeVwn;

        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");
        let grid = MolecularGrid::build(&Ctx::new(), &mol, GridSettings::coarse()).expect("grid");
        let integrator = XcIntegrator::new(&Ctx::new(), Box::new(PbeExchangeVwn), grid, &basis)
            .expect("integrator");
        let ctx = Ctx::new();

        let reference = integrator.evaluate(&ctx, &half, &half).expect("xc");
        let nbf = basis.n_functions();
        let step = 1e-4;

        for (mu, nu) in [(0, 0), (1, 1), (0, 1), (2, 5), (3, 6), (6, 6)] {
            if mu >= nbf || nu >= nbf {
                continue;
            }
            let displaced = |sign: f64| {
                let mut p = half.clone();
                p.set(mu, nu, p.get(mu, nu) + sign * step);
                integrator.evaluate(&ctx, &p, &half).expect("xc").energy
            };
            let numeric = (displaced(1.0) - displaced(-1.0)) / (2.0 * step);
            let analytic = reference.potential.alpha().get(mu, nu);
            assert!(
                (analytic - numeric).abs() < 1e-5 * numeric.abs() + 1e-9,
                "V_alpha[{mu},{nu}] is {analytic:.12} but ∂E/∂P gives {numeric:.12}"
            );
        }
    }

    /// A local and a gradient-corrected functional must agree on the electron
    /// count, since neither the density nor the grid changed.
    #[test]
    fn the_gradient_path_does_not_disturb_the_electron_count() {
        use crate::functional::pbe::PbeExchangeVwn;

        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");
        let grid = MolecularGrid::build(&Ctx::new(), &mol, GridSettings::medium()).expect("grid");
        let integrator = XcIntegrator::new(&Ctx::new(), Box::new(PbeExchangeVwn), grid, &basis)
            .expect("integrator");
        let electrons = integrator
            .evaluate(&Ctx::new(), &half, &half)
            .expect("xc")
            .electrons;
        assert!(
            (electrons - 10.0).abs() < 5e-6,
            "the gradient path recovers {electrons:.10} electrons"
        );
    }

    /// A gradient correction must lower the exchange energy relative to the
    /// local functional on a real molecular density, and by a chemically
    /// meaningful amount rather than a rounding error.
    #[test]
    fn the_gradient_correction_changes_the_exchange_energy() {
        use crate::functional::pbe::PbeExchange;

        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");
        let ctx = Ctx::new();
        let energy_of = |functional: Box<dyn crate::functional::Functional>| {
            let grid = MolecularGrid::build(&ctx, &mol, GridSettings::medium()).expect("grid");
            XcIntegrator::new(&Ctx::new(), functional, grid, &basis)
                .expect("integrator")
                .evaluate(&ctx, &half, &half)
                .expect("xc")
                .energy
        };
        let local = energy_of(Box::new(Slater));
        let corrected = energy_of(Box::new(PbeExchange));
        assert!(
            corrected < local - 0.1,
            "PBE exchange gives {corrected:.8}, barely different from Slater's {local:.8}"
        );
    }

    /// Each route reserves what its quote names, and the reference quote
    /// covers every stage of a Kohn-Sham reference.
    ///
    /// The table route's per-point record is ten doubles and a flag: two local
    /// scales, two three-vectors, the energy and the electron term, padded to
    /// the next multiple of eight. That arithmetic is written out here rather
    /// than read back from the type, so a record that grows moves this test.
    /// The SCF route's figure is a function of the basis size alone
    /// ([`scf_workspace_bytes`]).
    #[test]
    fn each_route_reserves_what_its_quote_names() {
        use qemicore_common::QError;
        use qemicore_common::ctx::MemoryBudget;

        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");
        let integrator = integrator(&mol, &basis, GridSettings::medium());
        let points = integrator.points();
        let n = basis.n_functions();
        let bytes = (points * (8 * (2 + 3 + 3 + 2) + 8)) as u64;
        assert_eq!(quadrature_workspace_bytes(points).expect("quote"), bytes);
        assert!(quadrature_workspace_bytes(usize::MAX).is_err());

        // The SCF route's figure, on a basis large enough for it to be
        // accounted at all (a reservation under a mebibyte is never charged):
        // water in cc-pVDZ, a gradient-corrected functional, and a density
        // that is any symmetric matrix, since only the bytes are at issue.
        let larger = BasisSet::build("cc-pVDZ", &mol).expect("basis");
        let grid = MolecularGrid::build(&Ctx::new(), &mol, GridSettings::coarse()).expect("grid");
        let gga = XcIntegrator::new(&Ctx::new(), Box::new(PbeExchangeVwn), grid, &larger)
            .expect("integrator");
        let m = larger.n_functions();
        let mut p = Matrix::zeros(m, m);
        for mu in 0..m {
            p.set(mu, mu, 0.2);
        }
        let free = gga.evaluate_closed(&Ctx::new(), &p).expect("unlimited");
        for (open, run) in [
            (
                false,
                &(|ctx: &Ctx| gga.evaluate_closed(ctx, &p)) as &dyn Fn(&Ctx) -> Result<XcValue>,
            ),
            (true, &|ctx: &Ctx| gga.evaluate(ctx, &p, &p)),
        ] {
            let quote = scf_workspace_bytes(&larger, open, true).expect("quote");
            // Large enough to be accounted: a smaller one is never charged.
            assert!(quote >= MemoryBudget::THRESHOLD);
            let exact = Ctx::new().with_memory_limit(quote);
            let limited = run(&exact).expect("exact");
            assert_eq!(limited.energy.to_bits(), free.energy.to_bits());
            same_bits("V", limited.potential.alpha(), free.potential.alpha());
            assert_eq!(exact.memory().used(), 0);
            let short = Ctx::new().with_memory_limit(quote - 1);
            match run(&short).expect_err("one byte short") {
                QError::MemoryExceeded {
                    requested_bytes,
                    available_bytes,
                } => assert_eq!((requested_bytes, available_bytes), (quote, quote - 1)),
                other => panic!("{other:?}"),
            }
            assert_eq!(short.memory().used(), 0);
        }

        for gradients in [false, true] {
            let table = (points * n * if gradients { 32 } else { 8 }) as u64;
            assert_eq!(
                basis_eval::table_bytes(n, points, gradients).expect("table"),
                table
            );
            let sampling =
                basis_eval::workspace_bytes(&Ctx::new(), &basis, points, gradients).expect("ws");
            assert!(sampling > table);
            let quote =
                reference_workspace_bytes(&Ctx::new(), &basis, points, gradients).expect("quote");
            let scf = scf_workspace_bytes(&basis, true, gradients).expect("scf");
            assert_eq!(quote, sampling.max(table + bytes).max(scf));
            // Construction, an iteration and a table-route call all fit a
            // ceiling equal to it.
            let ctx = Ctx::new().with_memory_limit(quote);
            let grid = MolecularGrid::build(&ctx, &mol, GridSettings::medium()).expect("grid");
            let functional: Box<dyn Functional> = if gradients {
                Box::new(PbeExchangeVwn)
            } else {
                Box::new(Svwn)
            };
            let built = XcIntegrator::new(&ctx, functional, grid, &basis).expect("integrator");
            built.evaluate_closed(&ctx, &half).expect("iteration");
            built.evaluate(&ctx, &half, &half).expect("iteration");
            assert_eq!(ctx.memory().used(), 0);
            // The table's own admission is the table, asked for by the first
            // table-route call; one byte under refuses there, not at
            // construction.
            let grid = MolecularGrid::build(&ctx, &mol, GridSettings::medium()).expect("grid");
            let functional: Box<dyn Functional> = if gradients {
                Box::new(PbeExchangeVwn)
            } else {
                Box::new(Svwn)
            };
            let tight = Ctx::new().with_memory_limit(table - 1);
            let lazy = XcIntegrator::new(&tight, functional, grid, &basis).expect("no table yet");
            let error = lazy.table(&tight).map(drop).expect_err("table");
            assert!(
                matches!(error, QError::MemoryExceeded { requested_bytes, .. } if requested_bytes == table)
            );
        }
        assert!(reference_workspace_bytes(&Ctx::new(), &basis, usize::MAX, true).is_err());
    }

    /// The gradient's quote is the reference table and a wave of block tables.
    ///
    /// Written out from the dimensions: a value is 8 bytes a function and
    /// point, a value with its gradient 32, a packed Hessian 48. The reference
    /// table covers the grid. A block of 256 points holds a first-derivative
    /// table, and under a gradient-corrected functional the second
    /// derivatives beside it, each with its sampler's scratch at the peak;
    /// sixty-four blocks are in flight at most.
    #[test]
    fn the_gradient_quote_is_the_tables_the_gradient_holds_together() {
        use qemicore_common::QError;

        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");
        let n = basis.n_functions();
        for gradients in [false, true] {
            let functional = || -> Box<dyn Functional> {
                if gradients {
                    Box::new(PbeExchangeVwn)
                } else {
                    Box::new(Svwn)
                }
            };
            let grid =
                MolecularGrid::build(&Ctx::new(), &mol, GridSettings::medium()).expect("grid");
            let integrator =
                XcIntegrator::new(&Ctx::new(), functional(), grid, &basis).expect("integrator");
            let points = integrator.points();
            assert!(points > 64 * 256, "the grid has more than a wave of blocks");
            let cell = (256 * n) as u64;
            // The scratch on top of a block's tables is that of the sampler
            // running at the peak: the Hessian one, or the first-derivative one.
            let last = if gradients {
                basis_eval::hessian_workspace_bytes(&Ctx::new(), &basis, 256).expect("ws")
                    - 48 * cell
            } else {
                basis_eval::workspace_bytes(&Ctx::new(), &basis, 256, true).expect("ws") - 32 * cell
            };
            assert!(last > 0, "gradients={gradients}");
            let wave = 64 * (if gradients { 32 + 48 } else { 32 } * cell + last);
            assert_eq!(
                gradient_wave_bytes(&Ctx::new(), &basis, points, gradients).expect("wave"),
                wave,
                "gradients={gradients}"
            );
            let reference = if gradients { 32 } else { 8 } * (points * n) as u64;
            assert_eq!(
                gradient_workspace_bytes(&Ctx::new(), &basis, points, gradients).expect("quote"),
                reference + wave,
                "gradients={gradients}"
            );
            // A grid shorter than a wave is quoted its own blocks, and the
            // last one at its own length.
            assert_eq!(
                gradient_wave_bytes(&Ctx::new(), &basis, 3 * 256, gradients).expect("wave"),
                wave / 64 * 3
            );
            assert!(
                gradient_wave_bytes(&Ctx::new(), &basis, 100, gradients).expect("wave") < wave / 64
            );
            assert_eq!(
                gradient_wave_bytes(&Ctx::new(), &basis, 0, gradients).expect("wave"),
                0
            );

            // The budget is asked for the wave, once: the gradient runs under
            // a ceiling equal to it and names it one byte under.
            let largest = wave;
            let free = integrator
                .gradient(&Ctx::new(), &basis, &half, &half)
                .expect("unlimited");
            let exact = Ctx::new().with_memory_limit(largest);
            let limited = integrator
                .gradient(&exact, &basis, &half, &half)
                .expect("exact");
            assert_eq!(limited, free, "gradients={gradients}");
            assert_eq!(exact.memory().used(), 0);
            let short = Ctx::new().with_memory_limit(largest - 1);
            match integrator
                .gradient(&short, &basis, &half, &half)
                .expect_err("one byte short")
            {
                QError::MemoryExceeded {
                    requested_bytes,
                    available_bytes,
                } => assert_eq!((requested_bytes, available_bytes), (largest, largest - 1)),
                other => panic!("{other:?}"),
            }
            assert_eq!(short.memory().used(), 0);
        }
        assert!(gradient_workspace_bytes(&Ctx::new(), &basis, usize::MAX, false).is_err());
        assert!(gradient_workspace_bytes(&Ctx::new(), &basis, usize::MAX, true).is_err());
    }

    /// The gradient's blocks are summed in block order whatever thread ran
    /// them: both terms are the same bits on one thread, three and eight, for
    /// a functional of the density and for a gradient-corrected one.
    #[test]
    fn the_gradient_is_the_same_bits_at_any_thread_count() {
        let mol = water();
        let (basis, density) = converged(&mol);
        let half = density.axpy(-0.5, &density).expect("half");
        for gradients in [false, true] {
            let functional: Box<dyn Functional> = if gradients {
                Box::new(PbeExchangeVwn)
            } else {
                Box::new(Svwn)
            };
            let grid =
                MolecularGrid::build(&Ctx::new(), &mol, GridSettings::medium()).expect("grid");
            let integrator =
                XcIntegrator::new(&Ctx::new(), functional, grid, &basis).expect("integrator");
            assert!(integrator.points() > 3 * GRADIENT_BLOCK, "several blocks");
            let terms = |threads: usize| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .expect("pool")
                    .install(|| integrator.gradient_terms(&Ctx::new(), &basis, &half, &half))
                    .expect("gradient")
            };
            let bits = |g: &XcGradient| -> Vec<u64> {
                g.basis
                    .iter()
                    .chain(&g.grid)
                    .flat_map(|row| row.iter().map(|x| x.to_bits()))
                    .collect()
            };
            let reference = terms(1);
            assert!(reference.basis.iter().flatten().any(|x| x.abs() > 1e-3));
            assert!(reference.grid.iter().flatten().any(|x| *x != 0.0));
            for threads in [3, 8] {
                assert_eq!(
                    bits(&terms(threads)),
                    bits(&reference),
                    "gradients={gradients} at {threads} threads"
                );
            }
        }
    }
}
