//! The determinant frame both perturbation theories are evaluated in.
//!
//! A frame is the reference problem after three changes of description, none
//! of which changes the wavefunction:
//!
//! 1. The orbitals are reordered to *frozen core, correlated core, active,
//!    external*. With the active orbitals contiguous, the sign of an operator
//!    acting only on active spin orbitals does not depend on which core holes
//!    and external electrons a determinant carries, so one matrix per active
//!    sector serves every block.
//! 2. The correlated core and the external orbitals are rotated among
//!    themselves to diagonalise their blocks of the generalised Fock matrix
//!    (semicanonical orbitals). Frozen and active orbitals are not rotated.
//! 3. `H|0⟩` is formed once, by applying every one- and two-electron term to
//!    every determinant of the reference, and stored by *block*: the set of
//!    determinants sharing one occupation of the non-active spin orbitals.
//!
//! A block is labelled by its **key**, the non-active bits of its
//! determinants; its active part runs over a complete `(N_α', N_β')` sector
//! of the active orbitals. Blocks with the same number of electrons in each
//! non-active *spatial* orbital form a **group** — one set of inactive and
//! external indices `l` of one excitation class. Only blocks a two-electron
//! operator can reach from the reference are kept: `h` core holes and `p`
//! external electrons leave `4 − h − p` operators for the active space, so
//! its two particle numbers may change by at most that in total.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg, workspace::Reservation};

use super::{Class, MAX_SUPPORT, REFERENCE_TOLERANCE, Reference};
use crate::{
    active::ActiveHamiltonian,
    ao2mo,
    casci::{self, Sector, ladder},
    dyall, sci,
};

/// The alpha bit of every orbital.
const ALPHA: u64 = 0x5555_5555_5555_5555;

/// Largest off-diagonal element left in a diagonalised Fock block, relative
/// to the block's largest element, before the rotation is distrusted.
const SEMICANONICAL_TOLERANCE: f64 = 1e-9;

pub(super) fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

pub(super) fn numeric(operation: &str, message: String) -> QError {
    QError::Numeric {
        operation: operation.into(),
        message,
    }
}

pub(super) fn unsupported(what: String) -> QError {
    QError::Unsupported { what, hint: None }
}

pub(super) fn internal(message: &str) -> QError {
    QError::Internal {
        location: "corr/mrpt".into(),
        message: message.into(),
    }
}

fn low_bits(count: usize) -> u64 {
    if count >= 64 {
        u64::MAX
    } else {
        (1_u64 << count) - 1
    }
}

fn choose(n: usize, k: usize) -> u128 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    (1..=k).fold(1_u128, |count, i| count * (n - k + i) as u128 / i as u128)
}

/// Orbital counts of a frame, in frame order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Layout {
    /// All orbitals.
    pub(super) orbitals: usize,
    /// Core orbitals no perturber empties; the first `frozen` of the core.
    pub(super) frozen: usize,
    /// All core orbitals, frozen ones included.
    pub(super) core: usize,
    /// Active orbitals.
    pub(super) active: usize,
    /// External orbitals.
    pub(super) external: usize,
    /// Active electrons of the reference by spin.
    pub(super) sector: Sector,
}

impl Layout {
    pub(super) fn core_mask(&self) -> u64 {
        low_bits(2 * self.core)
    }

    pub(super) fn active_mask(&self) -> u64 {
        low_bits(2 * (self.core + self.active)) & !self.core_mask()
    }

    /// The non-active bits of a determinant.
    pub(super) fn key(&self, state: u64) -> u64 {
        state & !self.active_mask()
    }

    /// The active bits of a determinant, moved down to the active slots.
    pub(super) fn compact(&self, state: u64) -> u64 {
        (state & self.active_mask()) >> (2 * self.core)
    }

    /// Electrons per non-active spatial orbital, two bits each.
    pub(super) fn spatial(key: u64) -> u64 {
        (key & ALPHA) + ((key >> 1) & ALPHA)
    }

    /// Frame indices of the active orbitals.
    pub(super) fn active_range(&self) -> Range<usize> {
        self.core..self.core + self.active
    }

    /// Frame indices of the external orbitals.
    pub(super) fn external_range(&self) -> Range<usize> {
        self.core + self.active..self.orbitals
    }
}

/// Sizes that follow from the orbital counts alone.
#[derive(Debug, Clone)]
pub(super) struct Shape {
    pub(super) layout: Layout,
    /// Blocks kept.
    pub(super) keys: usize,
    /// Determinant amplitudes over all blocks.
    pub(super) support: usize,
    /// Distinct active sectors the blocks run over, with their dimensions.
    pub(super) sectors: Vec<(Sector, usize)>,
    /// Internally contracted functions before linear dependence is removed.
    pub(super) functions: usize,
}

impl Shape {
    /// Dimension of the largest active sector.
    pub(super) fn largest_sector(&self) -> usize {
        self.sectors.iter().map(|&(_, d)| d).max().unwrap_or(1)
    }

    /// Bytes of every dense sector matrix together.
    pub(super) fn sector_bytes(&self) -> u64 {
        self.sectors.iter().map(|&(_, d)| 8 * (d * d) as u64).sum()
    }

    /// Bytes a frame keeps while it lives.
    pub(super) fn retained_bytes(&self) -> u64 {
        let n = self.layout.orbitals as u64;
        self.sector_bytes()
            + 8 * self.support as u64
            + 96 * self.keys as u64
            + 8 * (n.pow(4) + 4 * n * n)
            + 16 * self.sectors.iter().map(|&(_, d)| d as u64).sum::<u64>()
            + 8192
    }

    /// Peak admission of building a frame: what it keeps, plus the larger of
    /// the nested reference solve, one more integral array for the transform
    /// and one more sector matrix.
    pub(super) fn frame_bytes(
        &self,
        space: &crate::active::ActiveSpace,
        sector: Sector,
    ) -> Result<u64> {
        let n = self.layout.orbitals;
        let d = self.largest_sector() as u64;
        let nested = dyall::workspace_bytes(n, space, sector)?
            .max(2 * 8 * (n as u64).pow(4))
            .max(8 * d * d);
        Ok(self.retained_bytes() + nested)
    }
}

/// The active sector a block with these holes and particles runs over, when
/// a two-electron operator can reach it and it exists.
fn block_sector(layout: &Layout, holes: [usize; 2], particles: [usize; 2]) -> Option<Sector> {
    let moved = |spin: usize| holes[spin].abs_diff(particles[spin]);
    let outside = holes[0] + holes[1] + particles[0] + particles[1];
    if outside == 0 || outside > 4 || moved(0) + moved(1) > 4 - outside {
        return None;
    }
    let alpha = (layout.sector.alpha + holes[0]).checked_sub(particles[0])?;
    let beta = (layout.sector.beta + holes[1]).checked_sub(particles[1])?;
    (alpha <= layout.active && beta <= layout.active).then_some(Sector { alpha, beta })
}

/// Hole and particle counts by spin, each at most two in total.
fn patterns() -> impl Iterator<Item = ([usize; 2], [usize; 2])> {
    const PAIRS: [[usize; 2]; 6] = [[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]];
    PAIRS
        .into_iter()
        .flat_map(|holes| PAIRS.into_iter().map(move |particles| (holes, particles)))
}

/// Number of internally contracted functions the eight classes hold.
fn function_count(layout: &Layout) -> u128 {
    let c = (layout.core - layout.frozen) as u128;
    let m = layout.active as u128;
    let v = layout.external as u128;
    let pairs = |k: u128| k * k.saturating_sub(1) / 2;
    let mut count = 2 * pairs(c) * pairs(v) + pairs(c) * v + c * pairs(v) + c * v;
    count += c * m * v * v + v * m * c * c;
    count += pairs(v) * m * m + v * m * (m + 1) / 2;
    count += pairs(c) * m * m + c * m * (m + 1) / 2;
    count += 2 * c * v * m * m + (v + c) * m * m * m;
    if layout.sector.alpha + layout.sector.beta == 0 {
        count += c * v + c * m;
    }
    count
}

/// Validate the partition and count everything a frame will hold.
pub(super) fn shape(
    orbitals: usize,
    space: &crate::active::ActiveSpace,
    sector: Sector,
    frozen: usize,
) -> Result<Shape> {
    dyall::workspace_bytes(orbitals, space, sector)?;
    if frozen > space.core.len() {
        return Err(invalid(
            "corr.mrpt.frozen_core",
            format!(
                "{frozen} frozen orbitals exceed the {} core orbitals of the partition",
                space.core.len()
            ),
        ));
    }
    let layout = Layout {
        orbitals,
        frozen,
        core: space.core.len(),
        active: space.active.len(),
        external: orbitals - space.core.len() - space.active.len(),
        sector,
    };
    let correlated = layout.core - frozen;
    let mut sectors: Vec<(Sector, usize)> = Vec::new();
    let mut keys = 0_u128;
    let mut support = 0_u128;
    for (holes, particles) in patterns() {
        let Some(block) = block_sector(&layout, holes, particles) else {
            continue;
        };
        let count = choose(correlated, holes[0])
            * choose(correlated, holes[1])
            * choose(layout.external, particles[0])
            * choose(layout.external, particles[1]);
        if count == 0 {
            continue;
        }
        let dimension = casci::dimension(layout.active, block).map_err(|_| {
            unsupported(format!(
                "a perturber sector of ({}, {}) electrons in {} active orbitals; at most {} \
                 determinants per sector",
                block.alpha,
                block.beta,
                layout.active,
                casci::MAX_DETERMINANTS
            ))
        })?;
        keys += count;
        support += count * dimension as u128;
        if !sectors.iter().any(|&(known, _)| known == block) {
            sectors.push((block, dimension));
        }
    }
    if support > MAX_SUPPORT as u128 {
        return Err(unsupported(format!(
            "a first-order space of {support} determinant amplitudes; at most {MAX_SUPPORT}"
        )));
    }
    let functions = function_count(&layout);
    Ok(Shape {
        layout,
        keys: usize::try_from(keys).map_err(|_| internal("key count overflow"))?,
        support: usize::try_from(support).map_err(|_| internal("support overflow"))?,
        sectors,
        functions: usize::try_from(functions).unwrap_or(usize::MAX),
    })
}

/// One active sector: its determinants and the active Hamiltonian over them.
#[derive(Debug)]
pub(super) struct SectorTable {
    pub(super) sector: Sector,
    /// Ascending, alpha and beta bits interleaved over the active slots.
    pub(super) determinants: Vec<u64>,
    /// The core-folded active Hamiltonian, without any constant.
    pub(super) hamiltonian: Matrix<f64>,
}

impl SectorTable {
    pub(super) fn dimension(&self) -> usize {
        self.determinants.len()
    }

    pub(super) fn position(&self, compact: u64) -> Option<usize> {
        self.determinants.binary_search(&compact).ok()
    }

    /// `out += H x` over this sector.
    pub(super) fn apply(&self, x: &[f64], out: &mut [f64]) {
        for (j, &value) in x.iter().enumerate() {
            if value != 0.0 {
                for (target, &element) in out.iter_mut().zip(self.hamiltonian.column(j)) {
                    *target += element * value;
                }
            }
        }
    }
}

/// One block of determinants.
#[derive(Debug, Clone, Copy)]
pub(super) struct Block {
    pub(super) key: u64,
    /// Index into [`Frame::sectors`].
    pub(super) sector: usize,
    /// Where the block starts in a flat first-order vector.
    pub(super) offset: usize,
}

/// The blocks sharing one set of inactive and external indices.
#[derive(Debug, Clone)]
pub(super) struct Group {
    pub(super) class: Class,
    /// Indices into [`Frame::blocks`].
    pub(super) blocks: Range<usize>,
    /// The group's stretch of a flat first-order vector.
    pub(super) span: Range<usize>,
    /// Orbital-energy cost of the group's holes and external electrons:
    /// `Σ_a n_a ε_a − Σ_i (2 − n_i) ε_i`.
    pub(super) shift: f64,
    /// Core orbitals emptied, one entry per hole, ascending.
    pub(super) holes: Vec<usize>,
    /// External orbitals filled, one entry per electron, ascending.
    pub(super) particles: Vec<usize>,
}

/// The reference problem in semicanonical frame order, with `H|0⟩`.
#[derive(Debug)]
pub(super) struct Frame<'c> {
    pub(super) layout: Layout,
    /// Generalised Fock matrix in the frame; its correlated-core and
    /// external blocks are exactly diagonal.
    pub(super) fock: Matrix<f64>,
    /// The reference determinants in the frame, ascending, with amplitudes.
    pub(super) reference: Vec<(u64, f64)>,
    /// Eigenvalue of the active Hamiltonian for the reference.
    pub(super) active_energy: f64,
    /// Reference electronic energy, the supplied constant included once.
    pub(super) reference_energy: f64,
    /// Spin-summed active one-particle density, `m × m`.
    pub(super) density: Matrix<f64>,
    /// Frame orbitals as columns in the input orbitals.
    pub(super) rotation: Matrix<f64>,
    pub(super) sectors: Vec<SectorTable>,
    pub(super) blocks: Vec<Block>,
    pub(super) groups: Vec<Group>,
    index: HashMap<u64, usize>,
    /// `H|0⟩` outside the active space, flat over the blocks.
    pub(super) interaction: Vec<f64>,
    /// Squared norm of `H|0⟩` outside the active space.
    pub(super) interaction_norm: f64,
    /// Norm of `P_CAS H|0⟩ − E|0⟩`, the frame's own consistency measure.
    pub(super) residual: f64,
    /// Which group each block belongs to.
    pub(super) block_group: Vec<usize>,
    _memory: Reservation<'c>,
}

impl Frame<'_> {
    /// Block index and position in a flat first-order vector of a
    /// determinant, when its block is kept.
    pub(super) fn locate(&self, state: u64) -> Option<(usize, usize)> {
        let at = *self.index.get(&self.layout.key(state))?;
        let block = self.blocks[at];
        self.sectors[block.sector]
            .position(self.layout.compact(state))
            .map(|inside| (at, block.offset + inside))
    }

    /// Position of a determinant in a flat first-order vector, when its block
    /// is kept.
    pub(super) fn position(&self, state: u64) -> Option<usize> {
        self.locate(state).map(|(_, at)| at)
    }

    /// The determinant at each position of a block, as full frame states.
    pub(super) fn states(&self, block: &Block) -> impl Iterator<Item = u64> + '_ {
        let key = block.key;
        let shift = 2 * self.layout.core;
        self.sectors[block.sector]
            .determinants
            .iter()
            .map(move |&compact| key | (compact << shift))
    }

    /// Amplitudes over all blocks.
    pub(super) fn support(&self) -> usize {
        self.interaction.len()
    }
}

fn combinations(n: usize, left: usize, start: usize, spin: usize, mask: u64, out: &mut Vec<u64>) {
    if left == 0 {
        out.push(mask);
        return;
    }
    for p in start..=n - left {
        combinations(n, left - 1, p + 1, spin, mask | (1 << (2 * p + spin)), out);
    }
}

/// Every determinant of a sector over `n` orbitals, ascending.
pub(super) fn determinants(n: usize, sector: Sector) -> Vec<u64> {
    let mut alpha = Vec::new();
    let mut beta = Vec::new();
    combinations(n, sector.alpha, 0, 0, 0, &mut alpha);
    combinations(n, sector.beta, 0, 1, 0, &mut beta);
    let mut states: Vec<u64> = alpha
        .iter()
        .flat_map(|&a| beta.iter().map(move |&b| a | b))
        .collect();
    states.sort_unstable();
    states
}

/// Subsets of `count` spin orbitals of one spin among orbitals `range`.
fn subsets(range: Range<usize>, count: usize, spin: usize) -> Vec<u64> {
    let mut out = Vec::new();
    let width = range.len();
    if count <= width {
        combinations(width, count, 0, spin, 0, &mut out);
    }
    out.iter().map(|mask| mask << (2 * range.start)).collect()
}

/// Rotate one block of orbitals to diagonalise its block of `fock`.
pub(super) fn diagonalise(
    ctx: &Ctx,
    fock: &Matrix<f64>,
    orbitals: &[usize],
    slots: Range<usize>,
    rotation: &mut Matrix<f64>,
) -> Result<()> {
    let size = orbitals.len();
    let mut block = Matrix::square(size);
    for (p, &i) in orbitals.iter().enumerate() {
        for (q, &j) in orbitals.iter().enumerate() {
            block.set(p, q, 0.5 * (fock.get(i, j) + fock.get(j, i)));
        }
    }
    let vectors = if size > 1 && block.max_abs() > 0.0 {
        linalg::eigh(ctx, &block)?.1
    } else {
        Matrix::identity(size)
    };
    for (p, &i) in orbitals.iter().enumerate() {
        for (q, slot) in slots.clone().enumerate() {
            rotation.set(i, slot, vectors.get(p, q));
        }
    }
    Ok(())
}

/// Zero the off-diagonal of a diagonalised block, refusing one that is not.
pub(super) fn enforce_diagonal(fock: &mut Matrix<f64>, slots: Range<usize>) -> Result<()> {
    let scale = slots
        .clone()
        .flat_map(|p| slots.clone().map(move |q| (p, q)))
        .fold(0.0_f64, |max, (p, q)| max.max(fock.get(p, q).abs()));
    for p in slots.clone() {
        for q in slots.clone() {
            if p != q {
                if fock.get(p, q).abs() > SEMICANONICAL_TOLERANCE * scale {
                    return Err(numeric(
                        "corr/mrpt",
                        "a semicanonical Fock block did not come out diagonal".into(),
                    ));
                }
                fock.set(p, q, 0.0);
            }
        }
    }
    Ok(())
}

/// Build the frame of a reference.
///
/// The reference is solved here, by [`dyall::run_root`], from the supplied
/// integrals: the state `root` names in the supplied orbitals — the lowest
/// state of the sector for [`casci::Root::Lowest`].
#[allow(
    clippy::too_many_lines,
    reason = "the frame is assembled in one ordered pass: reference, rotation, blocks, action"
)]
pub(super) fn build<'c>(
    ctx: &'c Ctx,
    reference: &Reference<'_>,
    frozen: usize,
    root: casci::Root,
) -> Result<Frame<'c>> {
    build_with(ctx, reference, frozen, root, &[]).map(|(frame, _)| frame)
}

/// [`build`], and `P H|I⟩` outside the active space, flat over the frame's
/// blocks, for each state `I` that `others` names — the states of the same
/// active Hamiltonian, solved in the same sector, acted on with this frame's
/// semicanonical integrals. What a quasi-degenerate treatment couples
/// through: the core and external rotations that make the frame
/// semicanonical leave a CAS state unchanged, so `⟨I|H P_l H|J⟩` is the dot
/// product of a group's stretch of two of these vectors.
pub(super) fn build_with<'c>(
    ctx: &'c Ctx,
    reference: &Reference<'_>,
    frozen: usize,
    root: casci::Root,
    others: &[casci::Root],
) -> Result<(Frame<'c>, Vec<Vec<f64>>)> {
    ctx.check_cancelled()?;
    let h = reference.hamiltonian;
    let space = reference.space;
    let n = h.one_body.rows();
    let shape = shape(n, space, reference.sector, frozen)?;
    ctx.memory()
        .check(shape.frame_bytes(space, reference.sector)?)?;
    let memory = Reservation::new(ctx, shape.retained_bytes())?;

    let operator = dyall::run_root(ctx, h, space, reference.sector, root)?;
    let state = operator.reference();
    let gamma = operator
        .density()
        .alpha
        .axpy(1.0, &operator.density().beta)?;
    let active = operator.active_hamiltonian();
    let built = assemble(
        ctx,
        reference,
        &shape,
        memory,
        &Source {
            fock: operator.generalized_fock(),
            active,
            determinants: &state.determinants,
            coefficients: &state.coefficients,
            active_energy: state.active_energy,
            energy: state.energy,
            density: gamma,
            model: None,
        },
    )?;
    let mut actions = Vec::with_capacity(others.len());
    for &other in others {
        ctx.check_cancelled()?;
        let state = casci::solve(ctx, active, reference.sector, other)?;
        actions.push(built.action(ctx, &state.determinants, &state.coefficients)?);
    }
    ctx.check_cancelled()?;
    Ok((built.frame, actions))
}

/// What a frame is assembled on: a normalised vector of the active space
/// and the generalised Fock matrix its zeroth-order operator is made of.
pub(super) struct Source<'a> {
    /// Generalised Fock matrix over the supplied orbitals.
    pub(super) fock: &'a Matrix<f64>,
    /// The core-folded active Hamiltonian.
    pub(super) active: &'a ActiveHamiltonian,
    /// The sector's determinants, ascending, over the active slots.
    pub(super) determinants: &'a [u64],
    /// The reference's amplitudes over them.
    pub(super) coefficients: &'a [f64],
    /// `⟨0|H_act|0⟩`, without any constant.
    pub(super) active_energy: f64,
    /// `⟨0|H|0⟩`, electronic, the supplied constant included once.
    pub(super) energy: f64,
    /// Spin-summed active one-particle density of the reference.
    pub(super) density: Matrix<f64>,
    /// `None` for an eigenvector of the active Hamiltonian, which the
    /// frame then holds to [`REFERENCE_TOLERANCE`]. Otherwise an
    /// orthonormal set of its eigenvectors, over `determinants`, whose span
    /// holds the reference: what is held to the tolerance is then the part
    /// of `P_CAS H|0⟩` outside that span.
    pub(super) model: Option<&'a [Vec<f64>]>,
}

/// A frame with the rotated integrals it was assembled from, so that the
/// Hamiltonian can be applied to further vectors of the active space.
pub(super) struct Built<'c> {
    pub(super) frame: Frame<'c>,
    one_body: Matrix<f64>,
    two_body: Vec<f64>,
}

impl Built<'_> {
    /// `P H|I⟩` outside the active space, flat over the frame's blocks,
    /// for the vector `coefficients` over the sector's `determinants`.
    pub(super) fn action(
        &self,
        ctx: &Ctx,
        determinants: &[u64],
        coefficients: &[f64],
    ) -> Result<Vec<f64>> {
        let layout = self.frame.layout;
        let embedded: Vec<(u64, f64)> = determinants
            .iter()
            .zip(coefficients)
            .map(|(&compact, &c)| (layout.core_mask() | (compact << (2 * layout.core)), c))
            .collect();
        let mut outside = vec![0.0; self.frame.support()];
        // The active-space part is `⟨J|H|I⟩ = 0` between two eigenstates,
        // and is not wanted between two vectors of a model space.
        let stray = act(
            ctx,
            &self.frame,
            &self.one_body,
            &self.two_body,
            &embedded,
            &mut outside,
            |_, _| true,
        )?;
        if stray || outside.iter().any(|x| !x.is_finite()) {
            return Err(internal(
                "the Hamiltonian's action on a coupled state left the frame",
            ));
        }
        Ok(outside)
    }
}

/// Assemble the frame of `source` in the shape `shape`, which `memory`
/// already holds.
#[allow(clippy::too_many_lines)] // One pass: the rotation, the tables, the blocks and the action.
pub(super) fn assemble<'c>(
    ctx: &'c Ctx,
    reference: &Reference<'_>,
    shape: &Shape,
    memory: Reservation<'c>,
    source: &Source<'_>,
) -> Result<Built<'c>> {
    let h = reference.hamiltonian;
    let space = reference.space;
    let n = h.one_body.rows();
    let layout = shape.layout;
    let frozen = layout.frozen;
    let external: Vec<usize> = (0..n)
        .filter(|p| !space.core.contains(p) && !space.active.contains(p))
        .collect();
    let mut rotation = Matrix::square(n);
    for (slot, &p) in space.core[..frozen].iter().enumerate() {
        rotation.set(p, slot, 1.0);
    }
    for (slot, &p) in layout.active_range().zip(&space.active) {
        rotation.set(p, slot, 1.0);
    }
    let fock = source.fock;
    diagonalise(
        ctx,
        fock,
        &space.core[frozen..],
        frozen..layout.core,
        &mut rotation,
    )?;
    diagonalise(ctx, fock, &external, layout.external_range(), &mut rotation)?;
    let one_body = ao2mo::one_electron(&h.one_body, &rotation)?;
    let two_body = ao2mo::full(ctx, &h.two_body, &rotation)?;
    let mut fock = ao2mo::one_electron(fock, &rotation)?;
    if !fock.all_finite() || !one_body.all_finite() || two_body.iter().any(|x| !x.is_finite()) {
        return Err(numeric(
            "corr/mrpt",
            "nonfinite integrals after the semicanonical rotation".into(),
        ));
    }
    for p in 0..n {
        for q in 0..p {
            let mean = 0.5 * (fock.get(p, q) + fock.get(q, p));
            fock.set(p, q, mean);
            fock.set(q, p, mean);
        }
    }
    enforce_diagonal(&mut fock, frozen..layout.core)?;
    enforce_diagonal(&mut fock, layout.external_range())?;

    // Sector tables, in the order the shape found them.
    let active = source.active;
    let mut sectors = Vec::with_capacity(shape.sectors.len());
    for &(sector, dimension) in &shape.sectors {
        ctx.check_cancelled()?;
        let determinants = determinants(layout.active, sector);
        debug_assert_eq!(determinants.len(), dimension);
        let hamiltonian = if layout.active == 0 {
            Matrix::square(1)
        } else {
            sci::hamiltonian_matrix(ctx, active, sector, &determinants)?
        };
        sectors.push(SectorTable {
            sector,
            determinants,
            hamiltonian,
        });
    }

    // Blocks, gathered by group in ascending spatial occupation.
    let mut by_group: BTreeMap<u64, Vec<(u64, usize)>> = BTreeMap::new();
    for (holes, particles) in patterns() {
        let Some(block) = block_sector(&layout, holes, particles) else {
            continue;
        };
        let Some(sector) = sectors.iter().position(|table| table.sector == block) else {
            continue;
        };
        let core = frozen..layout.core;
        for &hole_a in &subsets(core.clone(), holes[0], 0) {
            for &hole_b in &subsets(core.clone(), holes[1], 1) {
                for &particle_a in &subsets(layout.external_range(), particles[0], 0) {
                    for &particle_b in &subsets(layout.external_range(), particles[1], 1) {
                        let key =
                            (layout.core_mask() ^ (hole_a | hole_b)) | particle_a | particle_b;
                        by_group
                            .entry(Layout::spatial(key))
                            .or_default()
                            .push((key, sector));
                    }
                }
            }
        }
    }
    let mut blocks = Vec::with_capacity(shape.keys);
    let mut block_group = Vec::with_capacity(shape.keys);
    let mut groups = Vec::with_capacity(by_group.len());
    let mut index = HashMap::with_capacity(shape.keys);
    let mut offset = 0;
    for (spatial, mut members) in by_group {
        ctx.check_cancelled()?;
        members.sort_unstable();
        let first = blocks.len();
        let start = offset;
        for (key, sector) in members {
            index.insert(key, blocks.len());
            block_group.push(groups.len());
            blocks.push(Block {
                key,
                sector,
                offset,
            });
            offset += sectors[sector].dimension();
        }
        let mut holes = Vec::new();
        let mut particles = Vec::new();
        let mut shift = 0.0;
        for p in (frozen..layout.core).chain(layout.external_range()) {
            let count = ((spatial >> (2 * p)) & 3) as usize;
            if p < layout.core {
                holes.extend(std::iter::repeat_n(p, 2 - count));
                shift -= (2 - count) as f64 * fock.get(p, p);
            } else {
                particles.extend(std::iter::repeat_n(p, count));
                shift += count as f64 * fock.get(p, p);
            }
        }
        let class = Class::from_counts(holes.len(), particles.len())
            .ok_or_else(|| internal("a block outside the eight excitation classes"))?;
        groups.push(Group {
            class,
            blocks: first..blocks.len(),
            span: start..offset,
            shift,
            holes,
            particles,
        });
    }
    if offset != shape.support || blocks.len() != shape.keys {
        return Err(internal("the block enumeration disagrees with its count"));
    }

    let embedded: Vec<(u64, f64)> = source
        .determinants
        .iter()
        .zip(source.coefficients)
        .map(|(&compact, &c)| (layout.core_mask() | (compact << (2 * layout.core)), c))
        .collect();
    let mut frame = Frame {
        layout,
        fock,
        reference: embedded,
        active_energy: source.active_energy,
        reference_energy: source.energy,
        density: source.density.clone(),
        rotation,
        sectors,
        blocks,
        groups,
        index,
        interaction: vec![0.0; shape.support],
        interaction_norm: 0.0,
        residual: 0.0,
        block_group,
        _memory: memory,
    };
    frame.residual = interact(ctx, &mut frame, &one_body, &two_body, h, source.model)?;
    frame.interaction_norm = dot(&frame.interaction, &frame.interaction);
    Ok(Built {
        frame,
        one_body,
        two_body,
    })
}

/// Set bits of a determinant, lowest first.
pub(super) fn occupied(mut state: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (state != 0).then(|| {
            let bit = state.trailing_zeros() as usize;
            state &= state - 1;
            bit
        })
    })
}

/// Apply `H` to `vector` (frame determinants with amplitudes): the part
/// outside the active space is added into `outside`, flat over the frame's
/// blocks, and each active-space term is handed to `on_cas`, which says
/// whether it knew the determinant. Returns whether any term reached a
/// determinant neither knows. `H = Σ h_pq a†_p a_q + ½ Σ (pq|rs) a†_p a†_r
/// a_s a_q`, every term applied to every determinant; nothing is screened.
fn act(
    ctx: &Ctx,
    frame: &Frame<'_>,
    one_body: &Matrix<f64>,
    two_body: &[f64],
    vector: &[(u64, f64)],
    outside: &mut [f64],
    mut on_cas: impl FnMut(u64, f64) -> bool,
) -> Result<bool> {
    let layout = frame.layout;
    let n = layout.orbitals;
    let frozen_mask = low_bits(2 * layout.frozen);
    let cas_key = layout.core_mask();
    let mut stray = false;
    let mut emit = |target: u64, value: f64| {
        if layout.key(target) == cas_key {
            if !on_cas(target, value) {
                stray = true;
            }
        } else if let Some(at) = frame.position(target) {
            outside[at] += value;
        } else if target & frozen_mask == frozen_mask {
            // Every block a two-electron operator reaches without emptying a
            // frozen orbital is kept, so this cannot happen.
            stray = true;
        }
    };
    for &(state, coefficient) in vector {
        ctx.check_cancelled()?;
        for q in occupied(state) {
            let (after_q, sign_q) = ladder(state, q, false).expect("occupied");
            for p in (q % 2..2 * n).step_by(2) {
                if let Some((out, sign_p)) = ladder(after_q, p, true) {
                    let value = sign_q * sign_p * one_body.get(p / 2, q / 2);
                    emit(out, value * coefficient);
                }
            }
            for s in occupied(after_q) {
                let (after_s, sign_s) = ladder(after_q, s, false).expect("occupied");
                for r in (s % 2..2 * n).step_by(2) {
                    let Some((after_r, sign_r)) = ladder(after_s, r, true) else {
                        continue;
                    };
                    let row = ((q / 2) * n + r / 2) * n + s / 2;
                    for p in (q % 2..2 * n).step_by(2) {
                        if let Some((out, sign_p)) = ladder(after_r, p, true) {
                            let element = two_body[(p / 2) * n.pow(3) + row];
                            let value = 0.5 * sign_q * sign_s * sign_r * sign_p * element;
                            emit(out, value * coefficient);
                        }
                    }
                }
            }
        }
    }
    Ok(stray)
}

/// Fill `frame.interaction` with `H|0⟩` and return the norm of what its
/// projection on the active space leaves after `E|0⟩` is removed.
///
/// `H = Σ h_pq a†_p a_q + ½ Σ (pq|rs) a†_p a†_r a_s a_q`, every term applied
/// to every reference determinant; nothing is screened.
fn interact(
    ctx: &Ctx,
    frame: &mut Frame<'_>,
    one_body: &Matrix<f64>,
    two_body: &[f64],
    h: &ActiveHamiltonian,
    model: Option<&[Vec<f64>]>,
) -> Result<f64> {
    let reference = std::mem::take(&mut frame.reference);
    let mut projected = vec![0.0; reference.len()];
    let mut outside = std::mem::take(&mut frame.interaction);
    let stray = act(
        ctx,
        frame,
        one_body,
        two_body,
        &reference,
        &mut outside,
        |target, value| {
            if let Ok(at) = reference.binary_search_by_key(&target, |&(state, _)| state) {
                projected[at] += value;
                true
            } else {
                false
            }
        },
    );
    frame.interaction = outside;
    let stray = stray?;
    if stray {
        return Err(internal("the Hamiltonian reached an unindexed determinant"));
    }
    let energy = frame.reference_energy - h.core_energy;
    let mut residual = 0.0_f64;
    let mut scale = energy.abs();
    match model {
        None => {
            for (&(_, coefficient), &value) in reference.iter().zip(&projected) {
                residual = residual.hypot(value - energy * coefficient);
                scale = scale.max(value.abs());
            }
        }
        Some(model) => {
            // What `P_CAS H|0⟩` leaves outside the span of the model
            // states, which are eigenvectors of the same projection.
            let mut left = projected.clone();
            for state in model {
                let overlap = dot(state, &projected);
                for (target, &component) in left.iter_mut().zip(state) {
                    *target -= overlap * component;
                }
            }
            for (&value, &rest) in projected.iter().zip(&left) {
                residual = residual.hypot(rest);
                scale = scale.max(value.abs());
            }
        }
    }
    frame.reference = reference;
    if !residual.is_finite() || frame.interaction.iter().any(|x| !x.is_finite()) {
        return Err(numeric(
            "corr/mrpt",
            "nonfinite Hamiltonian action on the reference".into(),
        ));
    }
    if residual > REFERENCE_TOLERANCE * scale.max(1.0) {
        return Err(numeric(
            "corr/mrpt",
            format!(
                "the reference is not an eigenvector of the active-space projection of the \
                 rotated Hamiltonian{}: residual {residual:.3e}",
                if model.is_some() {
                    ", nor in the span of the model states"
                } else {
                    ""
                }
            ),
        ));
    }
    Ok(residual)
}

/// `−Σ_k β_k² / (ε_k + shift)` over the eigenpairs of a zeroth-order operator.
///
/// `values` are its eigenvalues relative to an origin `shift` restores, and
/// `projections` the components `β_k` of the vector being resolved, a part
/// of `H|0⟩` whose whole squared norm is `norm_squared`. Returns the energy,
/// the smallest denominator among components above
/// [`super::COUPLING_FLOOR`] (infinite when there is none), and
/// `Σ_k β_k² / (ε_k + shift)²`.
///
/// # Errors
/// [`QError::Numeric`] when a component above the floor meets a denominator
/// that is not positive.
pub(super) fn spectral(
    values: &[f64],
    shift: f64,
    projections: &[f64],
    norm_squared: f64,
    what: &str,
) -> Result<[f64; 3]> {
    let floor = super::COUPLING_FLOOR * norm_squared;
    let mut energy = 0.0;
    let mut weight = 0.0;
    let mut smallest = f64::INFINITY;
    for (&value, &projection) in values.iter().zip(projections) {
        let denominator = value + shift;
        let coupling = projection * projection;
        if coupling > floor {
            smallest = smallest.min(denominator);
        }
        if denominator > 0.0 {
            energy -= coupling / denominator;
            weight += coupling / (denominator * denominator);
        } else if coupling > floor {
            return Err(numeric(
                "corr/mrpt",
                format!(
                    "{what}: a zeroth-order state the perturbation couples to lies {:.3e} Eh \
                     below the reference, so the second-order energy is not defined",
                    -denominator
                ),
            ));
        }
    }
    if !energy.is_finite() || !weight.is_finite() {
        return Err(numeric("corr/mrpt", format!("{what}: nonfinite energy")));
    }
    Ok([energy, smallest, weight])
}

/// Inner product of two equally long slices, summed in order.
pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |sum, (x, y)| sum + x * y)
}
