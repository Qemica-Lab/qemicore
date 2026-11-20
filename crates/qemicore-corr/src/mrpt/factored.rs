//! NEVPT2 with the determinant algebra confined to the active space.
//!
//! The determinant frame (`mrpt/frame.rs`) writes every function of the
//! first-order space as a vector over determinants of *all* orbitals, which
//! bounds the orbital count by the width of a bit string. Nothing in the
//! theory needs that. The Dyall Hamiltonian is diagonal outside the active
//! space, so a function with given core holes and external electrons is
//! described completely by its active part; and the active part of every
//! term of `H|0⟩` is an active-space operator applied to the reference,
//! with integrals that carry the core and external labels as coefficients.
//! This module evaluates the same three energies as the frame — strongly
//! contracted, partially contracted, uncontracted, by the same definitions
//! — from those two factors:
//!
//! 1. **Integrals with the outer labels** (`factored/problem.rs`): the
//!    two-electron integrals `(pq|rs)` with `p, r` active or external and
//!    `q, s` correlated core or active, and the core Fock matrix between
//!    the spaces, in semicanonical orbitals. The two-external classes
//!    `(ai|bj)`, `(ai|bu)`, `(au|bv)` are the leading part.
//! 2. **Active-space vectors** (`factored/algebra.rs`): for each kind of
//!    block, the family of operator strings its active part can contain,
//!    applied to the reference determinant by determinant in the active
//!    space and orthonormalised without a threshold.
//!
//! `factored/classes.rs` holds the table that joins them — per class, the
//! active operator of `H|0⟩` in each spin arrangement of the labels — and
//! `factored/energy.rs` the sum over label sets.
//!
//! No reduced density matrix is contracted: every norm is a sum of squares
//! of an explicit vector and every zeroth-order energy an explicit
//! `xᵀ H_act x`. What the density-matrix formulations precompute as
//! three- and four-particle quantities appears here as the small matrices
//! `Qᵀ(H_act − E)Q` over a family's orthonormal basis, built from vectors.
//!
//! # Active-space vectors per class
//!
//! For `m` active orbitals, per spin arrangement of the labels:
//!
//! | class        | strings                         | number            |
//! |--------------|---------------------------------|-------------------|
//! | `V(0)_ij,ab` | the reference                   | 1                 |
//! | `V(−1)_i,ab` | `a_u`                           | `m` per spin      |
//! | `V(+1)_ij,a` | `a†_t`                          | `m` per spin      |
//! | `V(−2)_ab`   | `a_v a_u`                       | `m²` per spin pair|
//! | `V(+2)_ij`   | `a†_t a†_u`                     | `m²` per spin pair|
//! | `V(0)_i,a`   | `1`, `a†_t a_u`                 | `2m² + 1`, and `m²` per spin flip |
//! | `V(−1)_a`    | `a_u`, `a†_t a_v a_u`           | `2m³ + m` per spin|
//! | `V(+1)_i`    | `a†_t`, `a†_t a†_u a_v`         | `2m³ + m` per spin|
//!
//! They are built once; the work per label set is a few products of
//! matrices of these sizes with the integrals. The cost in the number of
//! core and external orbitals is that of reading the integrals:
//! `O(c²v²)` label sets for the largest class.
//!
//! # Ceilings
//!
//! The active space keeps the ceiling it had: every sector the first-order
//! space reaches must fit the dense determinant ceiling of
//! [`crate::casci`]. The total number of orbitals has none of its own: it
//! is bounded by the memory admitted for the retained integrals,
//! [`workspace_bytes`], and by the caller's full integral array.

use qemicore_common::schema::error_term::Budget;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;

use super::frame::{internal, unsupported};
use super::nevpt2::{Intermediates, Nevpt2Result, Settings};
use super::{Reference, method_term};
use crate::{
    active::ActiveSpace,
    casci::{self, Sector},
};

mod algebra;
pub(super) mod caspt2;
mod classes;
mod energy;
pub(super) mod factors;
pub(super) mod intermediates;
mod problem;

use algebra::{Active, Family, Space};
use classes::{Partial, Shape};
use problem::Problem;

/// Sum of products of sizes, in bytes of `f64`, or `None` on overflow.
fn bytes(terms: &[&[usize]]) -> Option<u64> {
    let mut total = 0_u64;
    for factors in terms {
        let mut product = 8_u64;
        for &factor in *factors {
            product = product.checked_mul(u64::try_from(factor).ok()?)?;
        }
        total = total.checked_add(product)?;
    }
    Some(total)
}

/// What an evaluation keeps while it lives, and the largest transient on
/// top of it.
///
/// `integrals` is the size of the retained two-electron integrals, in
/// bytes, in whichever form the evaluation holds them; `workers` the number
/// of worker threads the per-worker buffers are counted for.
fn admission(
    shape: &Shape,
    settings: &Settings,
    integrals: Option<u64>,
    workers: usize,
) -> Option<(u64, u64)> {
    let layout = &shape.layout;
    let (n, m) = (layout.orbitals, layout.active);
    let d = shape.largest_sector();
    let integrals = integrals?;
    let mut retained = integrals
        .checked_add(bytes(&[&[8, n, n], &[m, m, m, m], &[m, m]])?)?
        .checked_add(8192)?;
    let mut building = 0_u64;
    for &(_, dimension) in &shape.sectors {
        let copies = if settings.uncontracted { 2 } else { 1 };
        retained =
            retained.checked_add(bytes(&[&[copies, dimension, dimension], &[4, dimension]])?)?;
    }
    for space in &shape.spaces {
        retained = retained.checked_add(bytes(&[&[space.rank, space.primitives]])?)?;
        if settings.intermediates == Intermediates::Contracted
            && matches!(
                space.family,
                Family::AnnihilateDressed(_) | Family::CreateDressed(_)
            )
        {
            // The pair vectors with their images and one pair's
            // excitations; the two matrices among the family's ladder
            // images and among its primitives, and the eigenvectors.
            let reference = shape.sectors.first().map_or(1, |&(_, dimension)| dimension);
            building = building.max(bytes(&[
                &[2, 1 + 2 * m * m, reference],
                &[m, m, reference],
                &[2, space.primitives, space.primitives],
                &[4, space.primitives, space.primitives],
            ])?);
        }
        if space.rank < space.dimension {
            let resolved = usize::from(settings.uncontracted);
            retained = retained.checked_add(bytes(&[
                &[1 + resolved, space.dimension, space.rank],
                &[space.rank, space.rank],
            ])?)?;
            // The reflectors beside the basis, and one image per worker.
            building = building.max(bytes(&[
                &[space.dimension, space.primitives],
                &[workers, space.dimension],
            ])?);
        }
    }
    if settings.partially_contracted {
        for template in &shape.templates {
            let kept = template.functions.min(template.length);
            retained = retained.checked_add(bytes(&[&[kept, template.length], &[kept]])?)?;
            // The functions as listed, orthonormalised once and twice, and
            // four square matrices among them.
            building = building.max(bytes(&[
                &[3, template.functions, template.length],
                &[4, template.functions, template.functions],
                &[d],
            ])?);
        }
    }
    let nested = casci::workspace_bytes(m, layout.sector)
        .ok()?
        .max(casci::density_workspace_bytes(m, layout.sector).ok()?);
    let decomposition = if settings.uncontracted { 3 } else { 1 };
    let transient = nested
        .max(integrals)
        .max(bytes(&[&[decomposition, d, d]])?)
        .max(building);
    // Per worker: one group's coefficients, vector, image and projections.
    let workers = bytes(&[&[workers, shape.largest_family() + 3 * shape.longest() + d]])?;
    Some((retained, transient.checked_add(workers)?))
}

fn shape(orbitals: usize, space: &ActiveSpace, sector: Sector, frozen: usize) -> Result<Shape> {
    Shape::new(problem::layout(orbitals, space, sector, frozen)?)
}

fn admitted(shape: &Shape, settings: &Settings, integrals: Option<u64>) -> Result<(u64, u64)> {
    admitted_for(shape, settings, integrals, rayon::current_num_threads())
}

/// [`admitted`] with the per-worker buffers counted for `workers` threads
/// instead of the pool it is called in.
fn admitted_for(
    shape: &Shape,
    settings: &Settings,
    integrals: Option<u64>,
    workers: usize,
) -> Result<(u64, u64)> {
    admission(shape, settings, integrals, workers)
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
/// What is kept — the retained integrals `8(m+v)²(c+m)²`, every reached
/// sector's dense active Hamiltonian (twice with the uncontracted energy,
/// for its eigenvectors), each primitive family in its orthonormal basis,
/// and each template's contracted eigenfunctions — plus the largest
/// transient: the nested reference solve, the second integral array of the
/// rotation, a sector matrix under construction or decomposition, or one
/// template's functions being orthonormalised; plus one group's buffers per
/// worker thread, which makes the figure depend on the size of the thread
/// pool it is called in. The caller's full integral array is not counted.
///
/// # Errors
/// The refusals of [`evaluate`] that depend on the shape alone.
pub(super) fn workspace_bytes(
    orbitals: usize,
    space: &ActiveSpace,
    sector: Sector,
    settings: &Settings,
) -> Result<u64> {
    workspace_bytes_for(
        orbitals,
        space,
        sector,
        settings,
        rayon::current_num_threads(),
    )
}

/// [`workspace_bytes`] with the per-worker buffers counted for `workers`
/// threads: the figure a caller plans with when the plan must not depend on
/// the pool it is made in.
///
/// # Errors
/// As [`workspace_bytes`].
pub(super) fn workspace_bytes_for(
    orbitals: usize,
    space: &ActiveSpace,
    sector: Sector,
    settings: &Settings,
    workers: usize,
) -> Result<u64> {
    let shape = shape(orbitals, space, sector, settings.frozen_core)?;
    let (retained, transient) = admitted_for(
        &shape,
        settings,
        problem::integral_bytes(&shape.layout),
        workers,
    )?;
    Ok(retained + transient)
}

/// NEVPT2 energies of a reference by the factored evaluation.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for a malformed Hamiltonian,
/// partition or sector and more frozen orbitals than core orbitals;
/// [`qemicore_common::QError::Unsupported`] above the determinant ceiling
/// of [`crate::casci`] for the reference or any sector with up to two
/// electrons added or removed; [`qemicore_common::QError::MemoryExceeded`]
/// when [`workspace_bytes`] does not fit the budget;
/// [`qemicore_common::QError::Numeric`] when the reference fails
/// [`super::REFERENCE_TOLERANCE`] or a perturber the perturbation couples to
/// does not lie above the reference; and
/// [`qemicore_common::QError::Cancelled`] on cancellation.
pub(super) fn evaluate(
    ctx: &Ctx,
    reference: &Reference<'_>,
    settings: &Settings,
    root: casci::Root,
) -> Result<Nevpt2Result> {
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
    finish(ctx, &shape, &problem, settings)
}

/// Everything after the reference problem: the active-space vectors, the
/// three energies and the result. It reads the integrals through the
/// problem alone, in whichever form that holds them.
fn finish(
    ctx: &Ctx,
    shape: &Shape,
    problem: &Problem,
    settings: &Settings,
) -> Result<Nevpt2Result> {
    // Progress is reported at the five stage boundaries, so a caller can
    // follow, and cancel, a long evaluation between them.
    let stage = |done: u32| ctx.progress(Some(u64::from(done)), None, Some(f64::from(done) / 5.0));
    stage(1);
    let active = Active::build(
        ctx,
        &problem.active,
        &problem.state,
        shape.layout.sector,
        &shape.sectors,
        settings.uncontracted,
    )?;
    let residual = problem::residual(problem, &active.sectors[active.reference].hamiltonian)?;
    stage(2);
    let mut spaces = Vec::with_capacity(shape.spaces.len());
    for planned in &shape.spaces {
        ctx.check_cancelled()?;
        let dressed = matches!(
            planned.family,
            Family::AnnihilateDressed(_) | Family::CreateDressed(_)
        );
        let space = if dressed && settings.intermediates == Intermediates::Contracted {
            Space::build_contracted(
                ctx,
                &active,
                &problem.active,
                planned.family,
                planned.sector,
                planned.rank,
            )?
        } else {
            Space::build(ctx, &active, planned.family, planned.sector)?
        };
        if space.rank != planned.rank || space.primitives != planned.primitives {
            return Err(internal("a primitive space disagrees with its count"));
        }
        spaces.push(space);
    }
    stage(3);
    let mut partials = Vec::new();
    if settings.partially_contracted {
        for template in &shape.templates {
            ctx.check_cancelled()?;
            partials.push(Partial::build(
                ctx,
                &active,
                &spaces,
                template,
                settings.overlap_threshold,
            )?);
        }
    }
    stage(4);
    let energies = energy::run(
        ctx,
        &energy::Tables {
            shape,
            problem,
            active: &active,
            spaces: &spaces,
            partials: &partials,
            settings,
        },
    )?;

    let count = |per_group: &dyn Fn(usize) -> usize| -> usize {
        let total: u128 = shape
            .templates
            .iter()
            .enumerate()
            .map(|(at, template)| template.groups * per_group(at) as u128)
            .sum();
        usize::try_from(total).unwrap_or(usize::MAX)
    };
    let generated = if settings.partially_contracted {
        count(&|at| shape.templates[at].functions)
    } else {
        0
    };
    let kept = count(&|at| partials.get(at).map_or(0, |partial| partial.kept));
    let mut budget = Budget::new();
    budget.push(method_term("SC-NEVPT2", energies.strong.correction));
    ctx.check_cancelled()?;
    stage(5);
    Ok(Nevpt2Result {
        reference_energy: problem.state.energy,
        strongly_contracted: energies.strong,
        partially_contracted: energies.partial,
        uncontracted: energies.full,
        frozen_core: settings.frozen_core,
        perturbers: energies.perturbers,
        contracted_functions: generated,
        discarded_functions: generated - kept,
        support: count(&|at| shape.templates[at].support),
        reference_residual_norm: residual,
        rotation: problem.rotation.clone(),
        budget,
    })
}

/// Peak memory admission of [`evaluate_factors`], in bytes: that of
/// [`workspace_bytes`] with the retained integrals replaced by their
/// three-index factors over particle–hole pairs, plus the transient blocks
/// the reference problem is built from (`factored/factors.rs`).
///
/// # Errors
/// The refusals of [`evaluate_factors`] that depend on the shape alone.
pub(super) fn workspace_bytes_factors(
    sizes: &factors::Sizes,
    space: &ActiveSpace,
    sector: Sector,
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

/// NEVPT2 energies of a reference held as three-index factors: the factored
/// evaluation with every integral that carries a core or an external label
/// read from the factors, and no four-index array formed.
///
/// # Errors
/// As [`evaluate`], with the memory admission of
/// [`workspace_bytes_factors`].
pub(super) fn evaluate_factors(
    ctx: &Ctx,
    source: &factors::Source<'_>,
    settings: &Settings,
) -> Result<Nevpt2Result> {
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
    finish(ctx, &shape, &problem, settings)
}
