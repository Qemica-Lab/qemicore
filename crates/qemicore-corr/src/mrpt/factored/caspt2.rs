//! CASPT2 with the determinant algebra confined to the active space.
//!
//! The frame evaluation (`mrpt/caspt2.rs`) holds every internally
//! contracted function as a vector over determinants of all orbitals and
//! the zeroth-order operator as a dense matrix among them. Here a function
//! is held as its active part alone, as in the factored NEVPT2, and the
//! first-order equations are solved iteratively. The theory is the same —
//! the same first-order space, the same projected generalised Fock
//! operator, the same shifts — and the two agree to the convergence of the
//! iteration (`tests/mrpt_caspt2_factored_agree.rs`).
//!
//! # The operator in two parts
//!
//! In the semicanonical orbitals of `factored/problem.rs`,
//! `F = F_D + F_N` with
//!
//! - `F_D = Σ_i ε_i E_ii + Σ_a ε_a E_aa + Σ_tu f_tu E_tu`, which keeps
//!   every core hole and external electron where it is. On the functions of
//!   one label set it is the active Fock operator plus the number
//!   `Σ_a ε_a − Σ_i ε_i`, so its matrix in a class's functions is the same
//!   for every label set up to that number, and is diagonalised once per
//!   class and coincidence pattern (`caspt2/basis.rs`). Its eigenvalues
//!   less `E_0` are the **diagonal denominators**;
//! - `F_N`, the core–active, active–external and core–external blocks,
//!   `Σ_ti f_ti (E_ti + E_it) + Σ_at f_at (E_at + E_ta) + Σ_ai f_ai (E_ai + E_ia)`,
//!   which moves one label. It does not vanish for a converged CASSCF
//!   reference — only `f_ai` does — and it is what stops the equations
//!   from separating by label set.
//!
//! # What `F_N` connects
//!
//! `E_ti` adds a core hole, `E_at` an external electron, `E_ai` both; their
//! adjoints remove them. With the classes written as (holes, external
//! electrons):
//!
//! | from                | `f_ti E_ti` to     | `f_at E_at` to     | `f_ai E_ai` to     |
//! |---------------------|--------------------|--------------------|--------------------|
//! | `V(+1)_i`    (1, 0) | `V(+2)_ij`  (2, 0) | `V(0)_i,a`  (1, 1) | `V(+1)_ij,a` (2, 1)|
//! | `V(−1)_a`    (0, 1) | `V(0)_i,a`  (1, 1) | `V(−2)_ab`  (0, 2) | `V(−1)_i,ab` (1, 2)|
//! | `V(0)_i,a`   (1, 1) | `V(+1)_ij,a`(2, 1) | `V(−1)_i,ab`(1, 2) | `V(0)_ij,ab` (2, 2)|
//! | `V(+2)_ij`   (2, 0) | —                  | `V(+1)_ij,a`(2, 1) | —                  |
//! | `V(−2)_ab`   (0, 2) | `V(−1)_i,ab`(1, 2) | —                  | —                  |
//! | `V(+1)_ij,a` (2, 1) | —                  | `V(0)_ij,ab`(2, 2) | —                  |
//! | `V(−1)_i,ab` (1, 2) | `V(0)_ij,ab`(2, 2) | —                  | —                  |
//! | `V(0)_ij,ab` (2, 2) | —                  | —                  | —                  |
//!
//! Thirteen pairs of classes; read downwards each is also the adjoint
//! connection. A dash is an image with three holes or three external
//! electrons, outside the first-order space; the images of `E_it`, `E_ta`
//! and `E_ia` on the one-label classes that land in the active space are
//! outside it too. Each pair splits further by whether the upper group's
//! two holes, or its two external electrons, are one orbital twice, and by
//! where the added label sorts among the group's own: 45 tables at most
//! (`caspt2/coupling.rs`), each a matrix between two classes' functions
//! that is contracted with `f_ti` or `f_at` once per value of the label, or
//! scaled by `f_ai`. A group of one label set is connected to `O(c + v)`
//! others through one label and to `O(c v)` through two.
//!
//! # The equations
//!
//! The unknowns are the amplitudes of every label set's functions in the
//! basis that diagonalises `F_D` (`caspt2/layout.rs`); the operator is the
//! diagonal denominators plus the tables (`caspt2/operator.rs`); the
//! right-hand side is `H|0⟩` of `factored/classes.rs` projected on the
//! functions. `caspt2/solve.rs` solves them by conjugate gradients
//! preconditioned with the diagonal denominators, in the frame's three
//! forms: no shift, a real shift with the first-order back-correction, and
//! an imaginary shift in the frame's definition — the real part of the
//! solution of the complex-shifted *coupled* equations, not the shift of
//! the diagonal denominators alone. The energy is the Hylleraas functional
//! of the unshifted operator at the amplitudes found, by class.
//!
//! The IPEA shift is added to `F_D` among each template's functions before
//! that is diagonalised (`caspt2/basis.rs`, `mrpt/ipea.rs`), so it is in
//! the diagonal denominators and in everything built on the
//! eigenfunctions. A regulariser of the diagonal denominators replaces the
//! diagonal of the operator solved — and nothing else, because the
//! unknowns are amplitudes in the basis that makes `F_D` diagonal — and
//! the functional is that of the operator without it. The regularised
//! operator need not be positive, so the equations fall back from
//! conjugate gradients on it to conjugate gradients on its square.
//!
//! # Denominators and intruders
//!
//! The frame reads the denominators off the spectrum of the coupled
//! operator, counting an eigenvalue when its eigenvector has a component
//! on `H|0⟩` above the coupling floor. Here the smallest of them is found
//! by the Lanczos iteration started from `H|0⟩`, whose tridiagonal matrix
//! gives every Ritz value with its coupling, so the same criterion is
//! applied and eigenvalues of other symmetries are passed over
//! (`caspt2/solve.rs`). It is what [`Caspt2Result::smallest_denominator`]
//! reports and what the refusal of a denominator that is not positive
//! after a real shift is decided on; a search direction of negative
//! curvature met by the linear solver is the same refusal. Only that one
//! denominator is found: the list of small denominators has at most one
//! entry, whose class is read off the Ritz vector by running the
//! recurrence a second time. The smallest *diagonal* denominator of each
//! class is reported beside it.
//!
//! # Cost
//!
//! With `c` correlated core, `m` active and `v` external orbitals: the
//! integrals and active-space vectors of the factored NEVPT2; per class the
//! orthonormalisation and diagonalisation of up to `m³` functions; per
//! table `O(m⁴)` operator strings applied to the reference; and per
//! iteration one product, `O(c² v²)` label sets each with a constant number
//! of neighbours through one label, plus `O(c v)` neighbours for the label
//! sets with at most one hole and one external electron. The linear solve
//! takes a few to a few tens of products, the Lanczos search for the
//! smallest denominator about a hundred. Memory beyond the NEVPT2's is
//! eight vectors of the number of unknowns, `O(c² v²)`.

use qemicore_common::schema::error_term::Budget;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

use super::algebra::{Active, Space};
use super::classes::Shape;
use super::factors;
use super::problem::{self, Problem};
use super::{bytes, shape};
use crate::casci;
use crate::mrpt::caspt2::{Caspt2Result, Denominator, Regulariser, Settings, Shift, Solve};
use crate::mrpt::frame::{Layout as Orbitals, dot, internal, numeric, unsupported};
use crate::mrpt::ipea;
use crate::mrpt::{COUPLING_FLOOR, Class, Reference, SMALL_DENOMINATOR, method_term};

mod basis;
mod coupling;
mod layout;
mod operator;
mod solve;

use basis::Contracted;
use layout::Layout;
use operator::Operator;

/// Residual norm `‖(H_0 − E_0)v − Δv‖` at which the search for the smallest
/// denominator stops, relative to the larger of one Hartree and `|Δ|`. The
/// error of `Δ` is of the order of its square over the gap to the next
/// coupled eigenvalue.
pub(in crate::mrpt) const DENOMINATOR_TOLERANCE: f64 = 1e-6;

/// Lanczos steps after which the search for the smallest denominator gives
/// up.
pub(in crate::mrpt) const DENOMINATOR_ITERATIONS: usize = 2000;

/// The generalised Fock matrix by the blocks the equations use, indices
/// counted within each space.
#[derive(Debug)]
pub(super) struct Fock {
    /// Correlated core orbitals.
    pub(super) core: usize,
    /// External orbitals.
    pub(super) external: usize,
    /// `f_tu`.
    pub(super) active: Matrix<f64>,
    /// `⟨0|Σ_tu f_tu E_tu|0⟩`.
    pub(super) expectation: f64,
    pub(super) core_energies: Vec<f64>,
    pub(super) external_energies: Vec<f64>,
    active_count: usize,
    /// `f_ti` at `i·m + t`.
    core_active: Vec<f64>,
    /// `f_at` at `a·m + t`.
    external_active: Vec<f64>,
    /// `f_ai` at `a·c + i`.
    external_core: Vec<f64>,
}

impl Fock {
    fn new(orbitals: &Orbitals, problem: &Problem, active: &Active) -> Result<Self> {
        let (frozen, first_active) = (orbitals.frozen, orbitals.core);
        let first_external = orbitals.core + orbitals.active;
        let (core, m, external) = (orbitals.core - frozen, orbitals.active, orbitals.external);
        let fock = &problem.fock;
        let mut block = Matrix::square(m);
        let mut core_active = vec![0.0; core * m];
        let mut external_active = vec![0.0; external * m];
        let mut external_core = vec![0.0; external * core];
        for t in 0..m {
            for u in 0..m {
                block.set(t, u, fock.get(first_active + t, first_active + u));
            }
            for i in 0..core {
                core_active[i * m + t] = fock.get(first_active + t, frozen + i);
            }
            for a in 0..external {
                external_active[a * m + t] = fock.get(first_external + a, first_active + t);
            }
        }
        for a in 0..external {
            for i in 0..core {
                external_core[a * core + i] = fock.get(first_external + a, frozen + i);
            }
        }
        let table = &active.sectors[active.reference];
        let mut image = vec![0.0; active.state.len()];
        basis::apply_fock(table, &block, &active.state, &mut image)?;
        let expectation = dot(&active.state, &image);
        Ok(Self {
            core,
            external,
            active: block,
            expectation,
            core_energies: problem.core_energies.clone(),
            external_energies: problem.external_energies.clone(),
            active_count: m,
            core_active,
            external_active,
            external_core,
        })
    }

    /// `f_ti`.
    pub(super) fn active_core(&self, t: usize, i: usize) -> f64 {
        self.core_active[i * self.active_count + t]
    }

    /// `f_at`.
    pub(super) fn external_active(&self, a: usize, t: usize) -> f64 {
        self.external_active[a * self.active_count + t]
    }

    /// `f_ai`.
    pub(super) fn external_core(&self, a: usize, i: usize) -> f64 {
        self.external_core[a * self.core + i]
    }
}

/// Functions a template keeps at most: what the admission counts before
/// linear dependence is known.
fn bound(shape: &Shape, template: usize) -> usize {
    let template = &shape.templates[template];
    template.functions.min(template.length)
}

/// What an evaluation keeps while it lives, and the largest transient on
/// top of it.
///
/// `integrals` is the size of the retained two-electron integrals, in
/// bytes, in whichever form the evaluation holds them.
fn admission(shape: &Shape, settings: &Settings, integrals: Option<u64>) -> Option<(u64, u64)> {
    let orbitals = &shape.layout;
    let (n, m) = (orbitals.orbitals, orbitals.active);
    let (core, external) = (orbitals.core - orbitals.frozen, orbitals.external);
    let d = shape.largest_sector();
    let threads = rayon::current_num_threads();
    let integrals = integrals?;
    let mut retained = integrals
        .checked_add(bytes(&[&[9, n, n], &[m, m, m, m], &[m, m]])?)?
        .checked_add(bytes(&[&[core + external, m], &[external, core]])?)?
        .checked_add(8192)?;
    let mut building = 0_u64;
    for &(_, dimension) in &shape.sectors {
        retained = retained.checked_add(bytes(&[&[dimension, dimension], &[4, dimension]])?)?;
    }
    for space in &shape.spaces {
        retained = retained.checked_add(bytes(&[&[space.rank, space.primitives]])?)?;
        if space.rank < space.dimension {
            retained = retained.checked_add(bytes(&[
                &[space.dimension, space.rank],
                &[space.rank, space.rank],
            ])?)?;
            building = building.max(bytes(&[
                &[space.dimension, space.primitives],
                &[threads, space.dimension],
            ])?);
        }
    }
    for (at, template) in shape.templates.iter().enumerate() {
        let kept = bound(shape, at);
        retained = retained.checked_add(bytes(&[
            &[kept, template.length],
            &[kept, template.functions],
            &[kept],
        ])?)?;
        // The functions as listed, orthonormalised once and twice, their
        // coefficients and four square matrices among them; the images
        // under the active Fock operator; two sector vectors per worker.
        let mut own = bytes(&[
            &[3, template.functions, template.length],
            &[6, template.functions, template.functions],
            &[kept, template.length],
            &[threads, 2, d],
        ])?;
        if settings.ipea != 0.0 {
            // Every function as built and as a generating function, the
            // generators' coefficients and four matrices among them.
            own = own.checked_add(bytes(&[
                &[2, template.functions, template.length],
                &[5, template.functions, template.functions],
            ])?)?;
        }
        building = building.max(own);
    }
    for planned in coupling::plan(shape) {
        let (rows, columns) = (bound(shape, planned.upper), bound(shape, planned.lower));
        let double = planned.hole.is_some() && planned.particle.is_some();
        let (labels, operators) = match (double, planned.hole.is_some()) {
            (true, _) => (1, 1),
            (false, true) => (core, m),
            (false, false) => (external, m),
        };
        retained = retained.checked_add(bytes(&[&[labels, rows, columns]])?)?;
        let upper = &shape.templates[planned.upper];
        let lower = &shape.templates[planned.lower];
        // Every operator's table and its images of the listed functions;
        // per worker the upper group over determinants and in its basis.
        building = building.max(bytes(&[
            &[operators, rows, columns],
            &[operators, rows, lower.functions],
            &[threads, upper.support + d + upper.length],
        ])?);
    }
    let unknowns = Layout::new(shape, &|template| bound(shape, template))
        .ok()?
        .size;
    // The right-hand side and the diagonal are kept; the linear solve
    // holds eight more vectors, the Lanczos search three.
    retained = retained.checked_add(bytes(&[&[2, unknowns]])?)?;
    // A regulariser adds the regularised diagonal, its change, the image
    // under the operator without it and the vector of a listed denominator.
    let vectors = if settings.regulariser == Regulariser::None {
        8
    } else {
        12
    };
    let solving = bytes(&[&[vectors, unknowns]])?;
    let nested = casci::workspace_bytes(m, orbitals.sector)
        .ok()?
        .max(casci::density_workspace_bytes(m, orbitals.sector).ok()?);
    let transient = nested
        .max(integrals)
        .max(bytes(&[&[d, d]])?)
        .max(building)
        .max(solving);
    // Per worker of the right-hand side: one group's coefficients and
    // vector.
    let workers = bytes(&[&[threads, shape.largest_family() + shape.longest()]])?;
    Some((retained, transient.checked_add(workers)?))
}

fn admitted(shape: &Shape, settings: &Settings, integrals: Option<u64>) -> Result<(u64, u64)> {
    admission(shape, settings, integrals)
        .filter(|&(retained, transient)| retained.checked_add(transient).is_some())
        .ok_or_else(|| {
            unsupported(format!(
                "a workspace for {} orbitals that overflows a 64-bit byte count",
                shape.layout.orbitals
            ))
        })
}

/// Peak memory admission of [`evaluate`], in bytes.
///
/// What the factored NEVPT2 keeps without its Dyall eigenfunctions — the
/// retained integrals `8(m+v)²(c+m)²`, every reached sector's dense active
/// Hamiltonian, each primitive family in its orthonormal basis — plus each
/// template's kept functions and their expansions, the coupling tables
/// (one matrix per label value for the single-label ones), and two vectors
/// of the number of unknowns; plus the largest transient: the nested
/// reference solve, the second integral array of the rotation, one
/// template or table under construction, or the eight further vectors of
/// the linear solve. The number of unknowns is counted before linear
/// dependence is removed. The figure depends on the size of the thread
/// pool it is called in. The caller's full integral array is not counted.
///
/// # Errors
/// The refusals of [`evaluate`] that depend on the shape alone.
pub(in crate::mrpt) fn workspace_bytes(
    orbitals: usize,
    space: &crate::active::ActiveSpace,
    sector: casci::Sector,
    settings: &Settings,
) -> Result<u64> {
    let shape = shape(orbitals, space, sector, settings.frozen_core)?;
    let (retained, transient) = admitted(&shape, settings, problem::integral_bytes(&shape.layout))?;
    Ok(retained + transient)
}

/// Peak memory admission of [`evaluate_factors`], in bytes: that of
/// [`workspace_bytes`] with the retained integrals replaced by their
/// three-index factors over particle–hole pairs, plus the transient blocks
/// the reference problem is built from.
///
/// # Errors
/// The refusals of [`evaluate_factors`] that depend on the shape alone.
pub(in crate::mrpt) fn workspace_bytes_factors(
    sizes: &factors::Sizes,
    space: &crate::active::ActiveSpace,
    sector: casci::Sector,
    settings: &Settings,
) -> Result<u64> {
    let shape = shape(sizes.orbitals, space, sector, settings.frozen_core)?;
    let (kept, building) = factors::bytes(&shape.layout, sizes).unzip();
    let (retained, transient) = admitted(&shape, settings, kept)?;
    retained
        .checked_add(transient)
        .and_then(|bytes| bytes.checked_add(building?))
        .ok_or_else(|| unsupported("a workspace that overflows a 64-bit byte count".into()))
}

/// CASPT2 of a reference held as three-index factors: the factored
/// evaluation with every integral that carries a core or an external label
/// read from the factors, and no four-index array formed.
///
/// # Errors
/// As [`evaluate`], with the memory admission of
/// [`workspace_bytes_factors`].
pub(in crate::mrpt) fn evaluate_factors(
    ctx: &Ctx,
    source: &factors::Source<'_>,
    settings: &Settings,
    coupled: bool,
) -> Result<(Caspt2Result, Solve)> {
    let sizes = source.sizes();
    let shape = shape(
        sizes.orbitals,
        source.space,
        source.sector,
        settings.frozen_core,
    )?;
    let (kept, building) = factors::bytes(&shape.layout, &sizes).unzip();
    let (retained, transient) = admitted(&shape, settings, kept)?;
    let total = retained
        .checked_add(transient)
        .and_then(|bytes| bytes.checked_add(building?))
        .ok_or_else(|| unsupported("a workspace that overflows a 64-bit byte count".into()))?;
    ctx.memory().check(total)?;
    let _memory = Reservation::new(ctx, retained)?;
    let problem = factors::build(ctx, source, settings.frozen_core)?;
    finish(ctx, &shape, &problem, settings, coupled)
}

/// CASPT2 of a reference by the factored evaluation. Without `coupled` the
/// label-changing part of the Fock operator is left out, which is not
/// CASPT2: the tests measure that part with it.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for a malformed Hamiltonian,
/// partition or sector and more frozen orbitals than core orbitals;
/// [`qemicore_common::QError::Unsupported`] above the determinant ceiling
/// of [`crate::casci`] for the reference or any sector with up to two
/// electrons added or removed; [`qemicore_common::QError::MemoryExceeded`]
/// when [`workspace_bytes`] does not fit the budget;
/// [`qemicore_common::QError::Numeric`] when the reference fails
/// [`crate::mrpt::REFERENCE_TOLERANCE`], when — without an imaginary shift
/// and without a regulariser — the smallest coupled denominator is not
/// positive after the real shift, when a regulariser meets a diagonal
/// denominator of zero or a singular operator, and when an iteration does
/// not converge; and
/// [`qemicore_common::QError::Cancelled`] on cancellation.
pub(in crate::mrpt) fn evaluate(
    ctx: &Ctx,
    reference: &Reference<'_>,
    settings: &Settings,
    coupled: bool,
    root: casci::Root,
) -> Result<(Caspt2Result, Solve)> {
    let orbitals = reference.hamiltonian.one_body.rows();
    let shape = shape(
        orbitals,
        reference.space,
        reference.sector,
        settings.frozen_core,
    )?;
    let (retained, transient) = admitted(&shape, settings, problem::integral_bytes(&shape.layout))?;
    ctx.memory().check(retained + transient)?;
    let _memory = Reservation::new(ctx, retained)?;
    let problem = problem::build(ctx, reference, settings.frozen_core, root)?;
    finish(ctx, &shape, &problem, settings, coupled)
}

/// Everything after the reference problem: the functions, the operator, the
/// two iterations and the result. It reads the integrals through the problem
/// alone, in whichever form that holds them.
#[allow(
    clippy::too_many_lines,
    reason = "the stages of one evaluation and the report of its result read in order"
)]
fn finish(
    ctx: &Ctx,
    shape: &Shape,
    problem: &Problem,
    settings: &Settings,
    coupled: bool,
) -> Result<(Caspt2Result, Solve)> {
    let stage = |done: u32| ctx.progress(Some(u64::from(done)), None, Some(f64::from(done) / 7.0));
    stage(1);
    let active = Active::build(
        ctx,
        &problem.active,
        &problem.state,
        shape.layout.sector,
        &shape.sectors,
        false,
    )?;
    let residual = problem::residual(problem, &active.sectors[active.reference].hamiltonian)?;
    let mut spaces = Vec::with_capacity(shape.spaces.len());
    for planned in &shape.spaces {
        ctx.check_cancelled()?;
        let space = Space::build(ctx, &active, planned.family, planned.sector)?;
        if space.rank != planned.rank || space.primitives != planned.primitives {
            return Err(internal("a primitive space disagrees with its count"));
        }
        spaces.push(space);
    }
    stage(2);
    let fock = Fock::new(&shape.layout, problem, &active)?;
    let canonical = if settings.ipea == 0.0 {
        None
    } else {
        let density = casci::one_particle_density(
            ctx,
            shape.layout.active,
            shape.layout.sector,
            &problem.state,
        )?;
        let density = density.alpha.axpy(1.0, &density.beta)?;
        Some(ipea::Canonical::new(
            ctx,
            &fock.active,
            &density,
            settings.ipea,
        )?)
    };
    let mut bases = Vec::with_capacity(shape.templates.len());
    for template in &shape.templates {
        ctx.check_cancelled()?;
        bases.push(Contracted::build(
            ctx,
            &active,
            &spaces,
            template,
            &fock.active,
            fock.expectation,
            settings.overlap_threshold,
            canonical.as_ref(),
        )?);
    }
    stage(3);
    let couplings = if coupled {
        coupling::build(ctx, shape, &active, &spaces, &bases, &fock)?
    } else {
        Vec::new()
    };
    stage(4);
    let layout = Layout::new(shape, &|template| bases[template].kept)?;
    let operator = Operator::new(shape, &layout, &bases, &fock, &couplings);
    let size = layout.size;
    let mut coupling = vec![0.0; size];
    let norms = operator.interaction(ctx, &active, &spaces, &problem.integrals, &mut coupling)?;
    let interaction = norms.iter().fold(0.0, |sum, norm| sum + norm);
    if !interaction.is_finite() {
        return Err(numeric(
            "corr/mrpt",
            "nonfinite Hamiltonian action on the reference".into(),
        ));
    }
    let mut diagonal = vec![0.0; size];
    operator.diagonal(ctx, &mut diagonal)?;
    let product = |x: &[f64], y: &mut [f64]| operator.apply(ctx, x, y);
    let floor = COUPLING_FLOOR * interaction;

    // The smallest diagonal denominator of each class among the functions
    // the perturbation couples to directly.
    let mut diagonal_denominators = [None::<f64>; 8];
    for piece in &layout.pieces {
        let slot = &mut diagonal_denominators[piece.class.index()];
        for k in piece.range.clone() {
            if coupling[k] * coupling[k] > floor {
                *slot = Some(slot.map_or(diagonal[k], |known| known.min(diagonal[k])));
            }
        }
    }

    // The smallest denominator of the coupled operator.
    let regularised = settings.regulariser != Regulariser::None;
    let mut listed = None::<Vec<f64>>;
    let mut smallest = None;
    let mut small_denominators = Vec::new();
    let mut denominator_iterations = 0;
    let mut denominator_residual = 0.0;
    let mut lowest = None;
    let found = if dot(&coupling, &coupling) > floor {
        solve::lowest(
            ctx,
            &product,
            &coupling,
            floor,
            DENOMINATOR_TOLERANCE,
            DENOMINATOR_ITERATIONS,
        )?
    } else {
        None
    };
    if let Some(found) = found {
        denominator_iterations = found.iterations;
        denominator_residual = found.residual;
        smallest = Some(found.value);
        // The class is read off the eigenvector, which costs the iteration
        // again and is needed only for a denominator that will be listed.
        let class = if found.value < SMALL_DENOMINATOR {
            let vector = solve::ritz_vector(ctx, &product, &coupling, &found)?;
            let mut weights = [0.0; 8];
            for piece in &layout.pieces {
                let part = &vector[piece.range.clone()];
                weights[piece.class.index()] += dot(part, part);
            }
            let heaviest = (0..8)
                .max_by(|&a, &b| weights[a].total_cmp(&weights[b]))
                .unwrap_or(0);
            if regularised {
                // Its contribution is read off the vector too.
                listed = Some(vector);
            }
            Some(Class::ALL[heaviest])
        } else {
            None
        };
        lowest = Some((found.value, found.coupling, class));
    }
    stage(5);
    if let (Some(value), Shift::None | Shift::Real(_), false) =
        (smallest, settings.shift, regularised)
    {
        let shifted = match settings.shift {
            Shift::Real(shift) => value + shift,
            _ => value,
        };
        if shifted <= 0.0 {
            return Err(solve::intruder(value));
        }
    }

    let solution = if regularised {
        // The equations with each diagonal denominator replaced by its
        // regularised image; the functional below is that of the operator
        // without the regulariser.
        let images = diagonal
            .iter()
            .map(|&value| ipea::regularised(settings.regulariser, value))
            .collect::<Result<Vec<f64>>>()?;
        let changes: Vec<f64> = images
            .iter()
            .zip(&diagonal)
            .map(|(image, value)| image - value)
            .collect();
        let regular = |x: &[f64], y: &mut [f64]| -> Result<()> {
            operator.apply(ctx, x, y)?;
            for ((value, &change), &component) in y.iter_mut().zip(&changes).zip(x) {
                *value += change * component;
            }
            Ok(())
        };
        let mut solution = solve::regularised(
            ctx,
            &regular,
            &images,
            &coupling,
            settings.tolerance,
            settings.max_iterations,
        )?;
        product(&solution.amplitudes, &mut solution.image)?;
        solution
    } else {
        solve::amplitudes(
            ctx,
            &product,
            &diagonal,
            &coupling,
            settings.shift,
            settings.tolerance,
            settings.max_iterations,
        )?
    };
    stage(6);
    drop(diagonal);
    let amplitudes = &solution.amplitudes;
    let mut classes = [0.0; 8];
    for piece in &layout.pieces {
        let range = piece.range.clone();
        classes[piece.class.index()] += 2.0
            * dot(&coupling[range.clone()], &amplitudes[range.clone()])
            + dot(&amplitudes[range.clone()], &solution.image[range]);
    }
    let correction = classes.iter().fold(0.0, |sum, class| sum + class);
    let first_order_norm = dot(amplitudes, amplitudes);
    if let Some((value, weight, Some(class))) = lowest {
        let contribution = if let Some(vector) = &listed {
            // The functional's term of this eigenvector, from its
            // components on the right-hand side and on the amplitudes.
            let (beta, amplitude) = (dot(vector, &coupling), dot(vector, amplitudes));
            2.0 * beta * amplitude + value * amplitude * amplitude
        } else {
            // What the frame attributes to this eigenvector: with
            // `c = −β g`, `2βc + Δc² = β²(Δg² − 2g)`.
            let response = match settings.shift {
                Shift::None => value.recip(),
                Shift::Real(shift) => (value + shift).recip(),
                Shift::Imaginary(shift) => value / (value * value + shift * shift),
            };
            weight * (value * response * response - 2.0 * response)
        };
        small_denominators.push(Denominator {
            value,
            contribution,
            class,
        });
    }
    let shifted_correction =
        (settings.shift != Shift::None || regularised).then(|| dot(&coupling, amplitudes));

    let count = |per_group: &dyn Fn(usize) -> usize| -> usize {
        let total: u128 = shape
            .templates
            .iter()
            .enumerate()
            .map(|(at, template)| template.groups * per_group(at) as u128)
            .sum();
        usize::try_from(total).unwrap_or(usize::MAX)
    };
    let functions = count(&|at| bases[at].generated);
    if count(&|at| bases[at].kept) != size {
        return Err(internal("the layout disagrees with the functions kept"));
    }
    let mut zeroth_order_energy = fock.expectation;
    for &energy in &fock.core_energies {
        zeroth_order_energy += 2.0 * energy;
    }
    let total = problem.state.energy + correction;
    if !total.is_finite() || !first_order_norm.is_finite() {
        return Err(numeric(
            "corr/mrpt/caspt2",
            "nonfinite second-order energy".into(),
        ));
    }
    let mut budget = Budget::new();
    budget.push(method_term("CASPT2", correction));
    ctx.check_cancelled()?;
    stage(7);
    Ok((
        Caspt2Result {
            reference_energy: problem.state.energy,
            zeroth_order_energy,
            correction,
            total,
            classes,
            shifted_correction,
            shift: settings.shift,
            regulariser: settings.regulariser,
            ipea_shift: settings.ipea,
            smallest_denominator: smallest,
            small_denominators,
            first_order_norm,
            reference_weight: 1.0 / (1.0 + first_order_norm),
            functions,
            retained: size,
            discarded: functions - size,
            overlap_threshold: settings.overlap_threshold,
            frozen_core: settings.frozen_core,
            support: count(&|at| shape.templates[at].support),
            reference_residual_norm: residual,
            budget,
        },
        Solve {
            unknowns: size,
            iterations: solution.iterations,
            residual: solution.residual,
            tolerance: settings.tolerance,
            history: solution.history,
            denominator_iterations,
            denominator_residual,
            diagonal_denominators,
        },
    ))
}
