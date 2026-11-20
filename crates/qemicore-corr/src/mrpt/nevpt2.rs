//! Second-order n-electron valence state perturbation theory (NEVPT2).
//!
//! The zeroth-order Hamiltonian is Dyall's: the full two-electron
//! Hamiltonian inside the active space, with the core's mean field in its
//! one-body part, and the diagonal generalised Fock operator outside it,
//!
//! `H_D = Σ_i ε_i E_ii + Σ_a ε_a E_aa + H_act + C`.
//!
//! The reference is its eigenfunction, and in semicanonical orbitals `H_D`
//! does not connect determinants with different core holes or external
//! electrons: it is block diagonal over the *blocks* — the determinants
//! sharing one occupation of the non-active spin orbitals — where it is the
//! active Hamiltonian of that block's `(N_α', N_β')` sector plus the
//! orbital energies of the block's holes and external electrons.
//! Everything here follows from that.
//!
//! # Two evaluations of one definition
//!
//! [`Evaluation::Factored`], the default, holds a block as its active part
//! alone and takes the core and external labels from the integrals
//! (`mrpt/factored.rs`): the total number of orbitals is bounded by memory
//! ([`orbital_ceiling`]), the active space by the determinant ceiling of
//! [`crate::casci`]. [`Evaluation::Frame`] holds every block as a stretch
//! of one vector over determinants of all orbitals (`mrpt/frame.rs`): at
//! most [`super::FRAME_ORBITALS`] orbitals and [`super::MAX_SUPPORT`]
//! amplitudes. It is kept as the reference implementation; the two agree
//! to roundoff wherever both run (`tests/mrpt_factored_agree.rs`).
//!
//! Three contractions of the first-order space are evaluated, each exact for
//! its definition:
//!
//! - **Strongly contracted** (always). One perturber per set `l` of core and
//!   external indices: `Ψ_l = P_l H|0⟩`, the projection of `H|0⟩` on all
//!   determinants with those core holes and external electrons, in every
//!   spin arrangement. `E_l = −N_l / (⟨Ψ_l|H_D|Ψ_l⟩/N_l − E_0)` with
//!   `N_l = ⟨Ψ_l|Ψ_l⟩`. All eight classes are of this one form.
//! - **Partially contracted** (on request). For each `l` the first-order
//!   function is the best one in the span of the internally contracted
//!   functions with those indices (`mrpt/contracted.rs`):
//!   `E_l = −bᵀ (Xᵀ(H_D − E_0)X)⁻¹ b` with `X` an orthonormal basis of that
//!   span and `b = XᵀΨ_l`.
//! - **Uncontracted** (on request). The first-order function is unrestricted
//!   within each block: `E = −Σ_K w_Kᵀ (H_act + Δε_K − E_0)⁻¹ w_K` with `w_K`
//!   the part of `H|0⟩` in block `K`, evaluated in the eigenbasis of each
//!   sector's active Hamiltonian. This is second-order Rayleigh–Schrödinger
//!   theory for `H_D` with no approximation, and the lower bound of the
//!   other two: `E(uncontracted) ≤ E(PC) ≤ E(SC) ≤ 0`, because each
//!   first-order space contains the next and the energies are minima of one
//!   Hylleraas functional.
//!
//! # Invariance
//!
//! The uncontracted and partially contracted energies do not depend on how
//! the core, the active or the external orbitals are chosen within their
//! spaces. The strongly contracted energy does not depend on the active
//! orbitals; in the core and external spaces it is defined in the
//! semicanonical orbitals this module rotates to, so it does not depend on
//! the orbitals *supplied* either, as long as the Fock eigenvalues of each
//! space are distinct. Within a degenerate set the semicanonical orbitals
//! are not unique and the strongly contracted energy inherits that.
//!
//! All three are size-consistent: the energy of two non-interacting systems
//! is the sum of their energies.
//!
//! # Frozen core
//!
//! `frozen_core` core orbitals — the first of the partition's core list —
//! stay doubly occupied in every perturber. They are not rotated; the
//! remaining core orbitals are made semicanonical among themselves.
//!
//! # Cost
//!
//! Factored, with `c` correlated core, `m` active and `v` external
//! orbitals and `d` the largest sector dimension: `O((m+v)²(c+m)²(c+m+v))`
//! for the integrals; `O(d²)` Slater–Condon elements per sector; `O(m³ d)`
//! determinant operations and `O(m² d²)` for the active-space vectors of
//! the two-index classes; `O(c²v²)` label sets, each a few products of
//! matrices no larger than `m² × m²`, except the `c + v` label sets of the
//! one-electron classes, `O(m³ d + d²)` each. The uncontracted energy adds
//! a dense eigendecomposition of each sector, `O(d³)`; the partially
//! contracted one the orthonormalisation of up to `m³` functions, once
//! per class and not per label set.
//!
//! In the frame, with `S` the first-order support and
//! `D` the reference dimension: `H|0⟩` costs `O(D N² n²)` determinant
//! operations for `N` electrons in `n` orbitals; the strongly contracted
//! energy `O(S d)`; the uncontracted one a dense eigendecomposition of each
//! sector, `O(d³)`, and `O(S d)`; the partially contracted one, per group of
//! `f` functions over `L` determinants, `O(f² L + f L d)`.

use qemicore_common::schema::error_term::Budget;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg, workspace::Reservation};
use rayon::prelude::*;

use super::contracted::{self, Primitives};
use super::frame::{self, Frame, Group, dot, invalid, numeric, spectral, unsupported};
use super::{COUPLING_FLOOR, OVERLAP_THRESHOLD, Reference, SMALL_DENOMINATOR, method_term};
use crate::{
    active::ActiveSpace,
    casci::{self, Sector},
};

/// How the energies are evaluated. Both ways evaluate the same
/// definitions and agree to roundoff where both run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Evaluation {
    /// Determinant algebra in the active space only, with the core and
    /// external labels carried by the integrals (`mrpt/factored.rs`). The
    /// total number of orbitals is bounded by memory alone.
    #[default]
    Factored,
    /// Explicit vectors over determinants of all orbitals
    /// (`mrpt/frame.rs`): the reference implementation, bounded by
    /// [`super::FRAME_ORBITALS`] orbitals and [`super::MAX_SUPPORT`].
    Frame,
}

/// How the factored evaluation holds the two largest families of
/// active-space functions, those of the classes `V(−1)_a` and `V(+1)_i`
/// with `2m³ + m` functions per spin for `m` active orbitals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Intermediates {
    /// As explicit vectors over a sector with one electron fewer or more
    /// than the reference, like every other family.
    #[default]
    Explicit,
    /// As their overlap and Hamiltonian matrices alone, contracted from
    /// vectors of the reference's own sector with the integrals summed
    /// into intermediates first (`mrpt/factored/intermediates.rs`): the
    /// cost of a three-particle density matrix, no four-particle one and no
    /// vector of the family. The strongly contracted energy only, to
    /// [`INTERMEDIATE_RANK`].
    Contracted,
}

/// Eigenvalue of a family's overlap matrix, relative to its largest, at or
/// under which [`Intermediates::Contracted`] leaves a direction out.
pub const INTERMEDIATE_RANK: f64 = 1e-10;

const _: () = assert!(INTERMEDIATE_RANK == super::factored::intermediates::RANK);

/// Settings for a NEVPT2 calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Core orbitals kept doubly occupied in every perturber: the first this
    /// many of the partition's core list.
    pub frozen_core: usize,
    /// Also evaluate the partially contracted energy.
    pub partially_contracted: bool,
    /// Also evaluate the uncontracted energy.
    pub uncontracted: bool,
    /// Eigenvalue of the unit-diagonal overlap of a group's internally
    /// contracted functions below which a direction is discarded. Used by
    /// the partially contracted energy only.
    pub overlap_threshold: f64,
    /// How the energies are evaluated.
    pub evaluation: Evaluation,
    /// How the factored evaluation holds its two largest families.
    /// [`Intermediates::Contracted`] is for the strongly contracted energy
    /// alone and is refused with the other two and in the frame.
    pub intermediates: Intermediates,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            frozen_core: 0,
            partially_contracted: false,
            uncontracted: false,
            overlap_threshold: OVERLAP_THRESHOLD,
            evaluation: Evaluation::Factored,
            intermediates: Intermediates::Explicit,
        }
    }
}

/// One contraction's second-order energy.
#[derive(Debug, Clone, PartialEq)]
pub struct Variant {
    /// Second-order energy.
    pub correction: f64,
    /// Reference energy plus the correction; electronic.
    pub total: f64,
    /// The correction by class, in [`super::Class::ALL`] order.
    pub classes: [f64; 8],
    /// Smallest zeroth-order excitation energy the perturbation couples to,
    /// or `None` when it couples to nothing.
    pub smallest_denominator: Option<f64>,
    /// `⟨Ψ₁|Ψ₁⟩` of the first-order function.
    pub first_order_norm: f64,
    /// Weight of the reference in the normalised first-order wavefunction,
    /// `1 / (1 + ⟨Ψ₁|Ψ₁⟩)`.
    pub reference_weight: f64,
}

/// NEVPT2 on one reference.
#[derive(Debug, Clone)]
pub struct Nevpt2Result {
    /// Energy of the reference: electronic, the Hamiltonian's constant
    /// included once.
    pub reference_energy: f64,
    /// The strongly contracted energy.
    pub strongly_contracted: Variant,
    /// The partially contracted energy, when requested.
    pub partially_contracted: Option<Variant>,
    /// The uncontracted energy, when requested.
    pub uncontracted: Option<Variant>,
    /// Core orbitals kept doubly occupied.
    pub frozen_core: usize,
    /// Strongly contracted perturbers with a nonzero norm.
    pub perturbers: usize,
    /// Internally contracted functions listed for the partially contracted
    /// energy, and how many of them were discarded as linearly dependent or
    /// of negligible norm. Zero when it was not requested.
    pub contracted_functions: usize,
    /// See [`Self::contracted_functions`].
    pub discarded_functions: usize,
    /// Determinant amplitudes in the first-order space.
    pub support: usize,
    /// `‖P_CAS H|0⟩ − E|0⟩‖` after the semicanonical rotation.
    pub reference_residual_norm: f64,
    /// The semicanonical orbitals as columns in the supplied ones, in the
    /// order frozen core, correlated core, active, external.
    pub rotation: Matrix<f64>,
    /// Error budget of the strongly contracted energy.
    pub budget: Budget,
}

impl Nevpt2Result {
    /// The smallest strongly contracted denominator when it is under
    /// [`SMALL_DENOMINATOR`], and `None` otherwise.
    #[must_use]
    pub fn small_denominator(&self) -> Option<f64> {
        self.strongly_contracted
            .smallest_denominator
            .filter(|&gap| gap < SMALL_DENOMINATOR)
    }
}

pub(super) fn check_settings(settings: &Settings) -> Result<()> {
    if !(settings.overlap_threshold > 0.0 && settings.overlap_threshold < 1.0) {
        return Err(invalid(
            "corr.mrpt.nevpt2.overlap_threshold",
            format!(
                "the overlap threshold must lie strictly between 0 and 1, not {}",
                settings.overlap_threshold
            ),
        ));
    }
    if settings.intermediates == Intermediates::Contracted {
        if settings.evaluation == Evaluation::Frame {
            return Err(unsupported(
                "contracted intermediates in the determinant frame: they are a way of holding \
                 the factored evaluation's families"
                    .into(),
            ));
        }
        if settings.partially_contracted || settings.uncontracted {
            return Err(unsupported(
                "the partially contracted or uncontracted energy with contracted intermediates: \
                 both need the vectors of the families the contraction does not form"
                    .into(),
            ));
        }
    }
    Ok(())
}

fn extra_bytes(shape: &frame::Shape, settings: &Settings) -> u64 {
    extra_bytes_for(shape, settings, rayon::current_num_threads())
}

/// [`extra_bytes`] with the per-worker functions counted for `workers`
/// threads.
fn extra_bytes_for(shape: &frame::Shape, settings: &Settings, workers: usize) -> u64 {
    let d = shape.largest_sector() as u64;
    let m = shape.layout.active as u64;
    let mut bytes = 0;
    if settings.uncontracted {
        bytes += 3 * shape.sector_bytes();
    }
    if settings.partially_contracted {
        // Per worker: the functions of the largest group three times over
        // and four square matrices among them.
        let functions = (m * m * m).max(2 * m * m + 1).max(2);
        let length = 6 * d;
        bytes += workers as u64 * 8 * (3 * functions * length + 4 * functions * functions);
        // The single excitations of the reference.
        let n = shape.layout.orbitals as u64;
        bytes += 32 * n * n * d;
    }
    bytes
}

/// Peak memory admission of [`run`], in bytes.
///
/// For the factored evaluation: the retained integrals, `8(m+v)²(c+m)²`
/// bytes for `c` correlated core, `m` active and `v` external orbitals and
/// as much again while they are rotated; every reached sector's dense
/// active Hamiltonian (twice with the uncontracted energy); the
/// active-space vectors of each class; and one group's buffers per worker
/// thread. The caller's full integral array is not counted.
///
/// For the frame: what the frame keeps — every sector's dense active Hamiltonian, `H|0⟩`
/// over the first-order space, the rotated integrals — plus the larger
/// nested workspace, the sector eigenvectors of the uncontracted energy and
/// one group's functions per worker thread for the partially contracted
/// one. The last makes the figure depend on the size of the thread pool it
/// is called in.
///
/// # Errors
/// The refusals of [`run`] that depend on the shape alone.
pub fn workspace_bytes(
    orbitals: usize,
    space: &ActiveSpace,
    sector: Sector,
    settings: &Settings,
) -> Result<u64> {
    check_settings(settings)?;
    if settings.evaluation == Evaluation::Factored {
        return super::factored::workspace_bytes(orbitals, space, sector, settings);
    }
    let shape = frame::shape(orbitals, space, sector, settings.frozen_core)?;
    Ok(shape.frame_bytes(space, sector)? + extra_bytes(&shape, settings))
}

/// [`workspace_bytes`] with the per-worker buffers counted for `workers`
/// threads instead of the pool it is called in: the same figure for
/// `workers = rayon::current_num_threads()`, and one that does not depend on
/// the caller's pool otherwise. For a plan that must be the same document on
/// any worker count; it covers every run on at most `workers` threads.
///
/// # Errors
/// As [`workspace_bytes`].
pub fn workspace_bytes_for_workers(
    orbitals: usize,
    space: &ActiveSpace,
    sector: Sector,
    settings: &Settings,
    workers: usize,
) -> Result<u64> {
    check_settings(settings)?;
    if settings.evaluation == Evaluation::Factored {
        return super::factored::workspace_bytes_for(orbitals, space, sector, settings, workers);
    }
    let shape = frame::shape(orbitals, space, sector, settings.frozen_core)?;
    Ok(shape.frame_bytes(space, sector)? + extra_bytes_for(&shape, settings, workers))
}

/// The largest total number of orbitals [`run`] admits within
/// `memory_bytes` for this partition, sector and settings: the largest
/// `orbitals` for which [`workspace_bytes`] succeeds and fits.
///
/// For the factored evaluation this is where the ceiling on the total
/// number of orbitals comes from — the memory of the retained integrals,
/// `8(m+v)²(c+m)²` bytes twice during the rotation — and not from the width
/// of a determinant; for the frame it cannot exceed
/// [`super::FRAME_ORBITALS`]. The caller's own full integral array, `8n⁴`
/// bytes, is not part of the figure and is usually the tighter limit.
///
/// # Errors
/// The refusals of [`workspace_bytes`] for the smallest problem the
/// partition allows, with every orbital it names and no other;
/// [`qemicore_common::QError::MemoryExceeded`] when that problem already
/// exceeds `memory_bytes`.
pub fn orbital_ceiling(
    memory_bytes: u64,
    space: &ActiveSpace,
    sector: Sector,
    settings: &Settings,
) -> Result<usize> {
    let named = |list: &[usize]| list.iter().map(|&p| p + 1).max().unwrap_or(0);
    let smallest = named(&space.core)
        .max(named(&space.active))
        .max(space.core.len() + space.active.len());
    let need = workspace_bytes(smallest, space, sector, settings)?;
    if need > memory_bytes {
        return Err(qemicore_common::QError::MemoryExceeded {
            requested_bytes: need,
            available_bytes: memory_bytes,
        });
    }
    let fits = |orbitals: usize| {
        workspace_bytes(orbitals, space, sector, settings).is_ok_and(|bytes| bytes <= memory_bytes)
    };
    // The admission never falls as orbitals are added, so the ceiling is
    // bracketed by doubling and found by bisection.
    let (mut inside, mut outside) = (smallest, smallest.max(1));
    while fits(outside) {
        inside = outside;
        let Some(next) = outside.checked_mul(2) else {
            return Ok(inside);
        };
        outside = next;
    }
    while outside - inside > 1 {
        let middle = inside + (outside - inside) / 2;
        if fits(middle) {
            inside = middle;
        } else {
            outside = middle;
        }
    }
    Ok(inside)
}

/// Energy, smallest denominator and first-order norm of one contribution.
type Term = [f64; 3];

#[derive(Debug, Default)]
struct Piece {
    strong: Option<Term>,
    partial: Option<Term>,
    full: Option<Term>,
    generated: usize,
    kept: usize,
}

/// Eigenvalues and eigenvectors of one sector's active Hamiltonian.
type Spectrum = (Vec<f64>, Matrix<f64>);

fn strong(frame: &Frame<'_>, group: &Group, w: &[f64]) -> Result<Option<Term>> {
    let Some((norm_squared, gap)) = perturber(frame, group, w)? else {
        return Ok(None);
    };
    // A perturber carrying no more than roundoff of `H|0⟩` has an energy
    // but no say in the smallest denominator.
    let coupled = norm_squared > COUPLING_FLOOR * frame.interaction_norm;
    Ok(Some([
        -norm_squared / gap,
        if coupled { gap } else { f64::INFINITY },
        norm_squared / (gap * gap),
    ]))
}

/// The strongly contracted perturber of `group`, `Ψ_l = P_l H|0⟩` with
/// `w` its amplitudes: its squared norm `N_l` and its gap
/// `⟨Ψ_l|H_D|Ψ_l⟩/N_l − E_0` above the reference; `None` when `H|0⟩` has
/// no part there.
fn perturber(frame: &Frame<'_>, group: &Group, w: &[f64]) -> Result<Option<(f64, f64)>> {
    let scale = w.iter().fold(0.0_f64, |max, x| max.max(x.abs()));
    if scale == 0.0 {
        return Ok(None);
    }
    let mut norm = 0.0;
    let mut expectation = 0.0;
    for block in &frame.blocks[group.blocks.clone()] {
        let table = &frame.sectors[block.sector];
        let start = block.offset - group.span.start;
        let x: Vec<f64> = w[start..start + table.dimension()]
            .iter()
            .map(|value| value / scale)
            .collect();
        let mut y = vec![0.0; x.len()];
        table.apply(&x, &mut y);
        norm += dot(&x, &x);
        expectation += dot(&x, &y);
    }
    let gap = expectation / norm - frame.active_energy + group.shift;
    let norm_squared = scale * scale * norm;
    if !gap.is_finite() || !norm_squared.is_finite() {
        return Err(numeric(
            "corr/mrpt/nevpt2",
            "nonfinite perturber norm or energy".into(),
        ));
    }
    if gap <= 0.0 {
        return Err(numeric(
            "corr/mrpt/nevpt2",
            format!(
                "a strongly contracted {} perturber lies {:.3e} Eh below the reference in the \
                 Dyall Hamiltonian, so the second-order energy is not defined",
                group.class.label(),
                -gap
            ),
        ));
    }
    Ok(Some((norm_squared, gap)))
}

fn full(frame: &Frame<'_>, group: &Group, w: &[f64], spectra: &[Spectrum]) -> Result<Option<Term>> {
    let mut out: Option<Term> = None;
    let origin = group.shift - frame.active_energy;
    for block in &frame.blocks[group.blocks.clone()] {
        let (values, vectors) = &spectra[block.sector];
        let start = block.offset - group.span.start;
        let part = &w[start..start + values.len()];
        if part.iter().all(|&x| x == 0.0) {
            continue;
        }
        let projections: Vec<f64> = (0..values.len())
            .map(|k| dot(vectors.column(k), part))
            .collect();
        let term = spectral(
            values,
            origin,
            &projections,
            frame.interaction_norm,
            "uncontracted NEVPT2",
        )?;
        let sum = out.get_or_insert([0.0, f64::INFINITY, 0.0]);
        sum[0] += term[0];
        sum[1] = sum[1].min(term[1]);
        sum[2] += term[2];
    }
    Ok(out)
}

fn partial(
    ctx: &Ctx,
    frame: &Frame<'_>,
    group: &Group,
    w: &[f64],
    primitives: &Primitives,
    threshold: f64,
) -> Result<(Option<Term>, usize, usize)> {
    partial_coupled(ctx, frame, group, w, primitives, threshold, &[])
        .map(|(term, generated, kept, _)| (term, generated, kept))
}

/// [`partial`], and `⟨I|H|Ψ₁⟩` within the group for each vector of
/// `others` — the group's stretch of `P H|I⟩` — with `Ψ₁` the group's
/// partially contracted first-order function.
fn partial_coupled(
    ctx: &Ctx,
    frame: &Frame<'_>,
    group: &Group,
    w: &[f64],
    primitives: &Primitives,
    threshold: f64,
    others: &[&[f64]],
) -> Result<(Option<Term>, usize, usize, Vec<f64>)> {
    let basis = contracted::basis(ctx, frame, primitives, group, threshold, None)?;
    let kept = basis.kept;
    if kept == 0 || w.iter().all(|&x| x == 0.0) {
        return Ok((None, basis.generated, kept, vec![0.0; others.len()]));
    }
    let origin = group.shift - frame.active_energy;
    let mut matrix = Matrix::square(kept);
    let mut applied = vec![0.0; w.len()];
    for k in 0..kept {
        ctx.check_cancelled()?;
        let x = basis.vector(k);
        for (target, &value) in applied.iter_mut().zip(x) {
            *target = origin * value;
        }
        for block in &frame.blocks[group.blocks.clone()] {
            let table = &frame.sectors[block.sector];
            let start = block.offset - group.span.start;
            let range = start..start + table.dimension();
            table.apply(&x[range.clone()], &mut applied[range]);
        }
        for j in 0..kept {
            matrix.set(j, k, dot(basis.vector(j), &applied));
        }
    }
    for j in 0..kept {
        for k in 0..j {
            let mean = 0.5 * (matrix.get(j, k) + matrix.get(k, j));
            matrix.set(j, k, mean);
            matrix.set(k, j, mean);
        }
    }
    let (values, vectors) = linalg::eigh(ctx, &matrix)?;
    let coupling: Vec<f64> = (0..kept).map(|k| dot(basis.vector(k), w)).collect();
    let projections: Vec<f64> = (0..kept)
        .map(|k| dot(vectors.column(k), &coupling))
        .collect();
    let term = spectral(
        &values,
        0.0,
        &projections,
        frame.interaction_norm,
        "partially contracted NEVPT2",
    )?;
    // The amplitudes are `−β_k/Δ_k` on the eigenvectors with a positive
    // denominator, the ones the energy sums.
    let couplings = others
        .iter()
        .map(|other| {
            let overlap: Vec<f64> = (0..kept).map(|k| dot(basis.vector(k), other)).collect();
            (0..kept).filter(|&k| values[k] > 0.0).fold(0.0, |sum, k| {
                sum - projections[k] * dot(vectors.column(k), &overlap) / values[k]
            })
        })
        .collect();
    Ok((Some(term), basis.generated, kept, couplings))
}

fn variant(
    frame: &Frame<'_>,
    pieces: &[Piece],
    pick: impl Fn(&Piece) -> Option<Term>,
) -> Result<Variant> {
    let mut classes = [0.0; 8];
    let mut correction = 0.0;
    let mut first_order_norm = 0.0;
    let mut smallest = f64::INFINITY;
    for (group, piece) in frame.groups.iter().zip(pieces) {
        if let Some([energy, denominator, weight]) = pick(piece) {
            classes[group.class.index()] += energy;
            correction += energy;
            first_order_norm += weight;
            smallest = smallest.min(denominator);
        }
    }
    let total = frame.reference_energy + correction;
    if !total.is_finite() || !first_order_norm.is_finite() {
        return Err(numeric(
            "corr/mrpt/nevpt2",
            "nonfinite second-order energy".into(),
        ));
    }
    Ok(Variant {
        correction,
        total,
        classes,
        smallest_denominator: smallest.is_finite().then_some(smallest),
        first_order_norm,
        reference_weight: 1.0 / (1.0 + first_order_norm),
    })
}

/// Second-order NEVPT2 energies of a reference.
///
/// The reference is the lowest state of `reference.sector` in the supplied
/// orbitals, solved here from the supplied integrals; for the orbitals of a
/// converged CASSCF ([`Reference::from_casscf`]) it is the CASSCF state. The
/// strongly contracted energy is always evaluated, with all eight classes;
/// the partially contracted and uncontracted ones on request. Nothing is
/// screened and no denominator is shifted.
///
/// The total number of orbitals is not bounded here: the evaluation is
/// admitted against the memory budget by [`workspace_bytes`]. Only
/// [`Evaluation::Frame`] refuses above [`super::FRAME_ORBITALS`] orbitals
/// and [`super::MAX_SUPPORT`] amplitudes.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for a malformed Hamiltonian,
/// partition or sector, more frozen orbitals than core orbitals and an
/// overlap threshold outside `(0, 1)`, and in the frame more than
/// [`super::FRAME_ORBITALS`] orbitals;
/// [`qemicore_common::QError::Unsupported`] above the determinant ceiling of
/// [`crate::casci`] for the reference or any sector with up to two electrons
/// added or removed, and in the frame above [`super::MAX_SUPPORT`];
/// [`qemicore_common::QError::MemoryExceeded`] when [`workspace_bytes`] does
/// not fit the budget; [`qemicore_common::QError::Numeric`] when the rotated
/// reference fails [`super::REFERENCE_TOLERANCE`] or a perturber the
/// perturbation couples to does not lie above the reference; and
/// [`qemicore_common::QError::Cancelled`] on cancellation.
pub fn run(ctx: &Ctx, reference: &Reference<'_>, settings: &Settings) -> Result<Nevpt2Result> {
    run_root(ctx, reference, casci::Root::Lowest, settings)
}

/// Which first-order function of each state a quasi-degenerate NEVPT2
/// couples the states through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Contraction {
    /// The strongly contracted one: [`run_quasidegenerate`].
    #[default]
    Strong,
    /// The partially contracted one.
    Partial,
}

/// Quasi-degenerate NEVPT2 over the lowest states of one spin
/// ([`run_quasidegenerate`], strongly contracted;
/// [`run_quasidegenerate_contracted`], strongly or partially).
#[derive(Debug, Clone)]
pub struct QuasiDegenerate {
    /// Each state's own CAS energy plus its correction in the contraction
    /// asked for: state-specific SC- or PC-NEVPT2 ([`run_root`]), the
    /// diagonal of [`Self::effective`]. The supplied constant is included
    /// once, as in [`Nevpt2Result::reference_energy`].
    pub diagonal: Vec<f64>,
    /// The effective Hamiltonian over the CAS states, symmetric:
    /// `H_IJ = δ_IJ diagonal_I + ½(⟨I|H|Ψ₁ᴶ⟩ + ⟨J|H|Ψ₁ᴵ⟩)` off the diagonal
    /// (the Van Vleck form), `Ψ₁ᴶ` state `J`'s first-order function in its
    /// own semicanonical orbitals and Dyall Hamiltonian: strongly
    /// contracted, `Σ_l P_l H|J⟩ / (E_0ᴶ − E_lᴶ)`, or partially contracted,
    /// for each `l` the best function in the span of the internally
    /// contracted functions generated from `|J⟩`.
    pub effective: Matrix<f64>,
    /// Its eigenvalues, ascending: the QD-NEVPT2 energies.
    pub energies: Vec<f64>,
    /// Its eigenvectors in columns: each QD-NEVPT2 state over the CAS states.
    pub mixing: Matrix<f64>,
}

/// Quasi-degenerate strongly contracted NEVPT2 (QD-NEVPT2; Angeli, Borini,
/// Cestari and Cimiraglia, J. Chem. Phys. 121, 4043 (2004)) over the `count`
/// lowest states of the spin the sector is high-spin for — the states of a
/// state average.
///
/// Each state `J` is treated as [`run_root`] treats it, in the frame
/// evaluation: its own Dyall Hamiltonian and semicanonical orbitals built
/// from its density, its strongly contracted perturbers `P_l H|J⟩` and
/// their gaps. In that frame the Hamiltonian is also applied to every other
/// state `I` — the semicanonical rotations of the core and external orbitals
/// leave a CAS state unchanged — so `⟨I|H|Ψ₁ᴶ⟩ = −Σ_l ⟨I|H P_l H|J⟩ / gap_lᴶ`
/// is a sum of dot products over the perturber groups. The effective
/// Hamiltonian is the symmetric (Van Vleck) average of the two couplings
/// with the state-specific energies on its diagonal, and its eigenvalues
/// are the QD-NEVPT2 energies.
///
/// # Errors
/// As [`run_root`] in the frame evaluation (at most
/// [`super::FRAME_ORBITALS`] orbitals and [`super::MAX_SUPPORT`]
/// amplitudes, whatever `settings.evaluation` says), and
/// [`qemicore_common::QError::InvalidInput`] for fewer than two states.
pub fn run_quasidegenerate(
    ctx: &Ctx,
    reference: &Reference<'_>,
    count: usize,
    settings: &Settings,
) -> Result<QuasiDegenerate> {
    run_quasidegenerate_contracted(ctx, reference, count, Contraction::Strong, settings)
}

/// The partially contracted correction of the frame's state, state `j`,
/// and into column `j` of `coupling` the `⟨I|H|Ψ₁ᴶ⟩` of every other state
/// `I`, whose `P H|I⟩` in this frame `actions` holds.
fn couple_partial(
    ctx: &Ctx,
    frame: &Frame<'_>,
    actions: &[Vec<f64>],
    threshold: f64,
    j: usize,
    coupling: &mut Matrix<f64>,
) -> Result<f64> {
    let primitives = Primitives::new(ctx, frame)?;
    let mut correction = 0.0;
    for group in &frame.groups {
        ctx.check_cancelled()?;
        let w = &frame.interaction[group.span.clone()];
        let others: Vec<&[f64]> = actions
            .iter()
            .map(|action| &action[group.span.clone()])
            .collect();
        let (term, _, _, found) =
            partial_coupled(ctx, frame, group, w, &primitives, threshold, &others)?;
        let Some([energy, _, _]) = term else {
            continue;
        };
        correction += energy;
        for (i, value) in found.into_iter().enumerate() {
            if i != j {
                coupling.set(i, j, coupling.get(i, j) + value);
            }
        }
    }
    Ok(correction)
}

/// [`run_quasidegenerate`] with the first-order functions of the
/// contraction asked for. [`Contraction::Strong`] is that function, bit
/// for bit. [`Contraction::Partial`] couples the states through their
/// partially contracted first-order functions instead: for each set `l` of
/// core and external indices, `Ψ₁ᴶ_l = −X (Xᵀ(H_Dᴶ − E_0ᴶ)X)⁻¹ Xᵀ P_l H|J⟩`
/// with `X` an orthonormal basis of the internally contracted functions
/// generated from `|J⟩` with those indices (`mrpt/contracted.rs`), so that
/// `⟨I|H|Ψ₁ᴶ⟩` is a sum over `l` of products of two projections on `X`. The
/// diagonal is then each state's PC-NEVPT2 energy, as [`run_root`] gives it
/// in the frame, and the effective Hamiltonian is symmetrised the same way.
/// `settings.partially_contracted` is not read: `contraction` decides.
///
/// # Errors
/// As [`run_quasidegenerate`], with the refusals of the partially
/// contracted energy of [`run_root`] for [`Contraction::Partial`].
pub fn run_quasidegenerate_contracted(
    ctx: &Ctx,
    reference: &Reference<'_>,
    count: usize,
    contraction: Contraction,
    settings: &Settings,
) -> Result<QuasiDegenerate> {
    let ctx = ctx.child("corr/mrpt/qd-nevpt2");
    ctx.check_cancelled()?;
    check_settings(settings)?;
    if count < 2 {
        return Err(invalid(
            "nevpt2.states",
            format!("a quasi-degenerate treatment couples two or more states; got {count}"),
        ));
    }
    let orbitals = reference.hamiltonian.one_body.rows();
    let shape = frame::shape(
        orbitals,
        reference.space,
        reference.sector,
        settings.frozen_core,
    )?;
    let vectors = (count as u64)
        .checked_mul(shape.support as u64)
        .and_then(|n| n.checked_mul(8))
        .ok_or_else(|| invalid("nevpt2.states", "coupling vectors overflow".into()))?;
    // The partially contracted functions of a group and the single
    // excitations of the reference, as [`run_root`] admits them.
    let functions = match contraction {
        Contraction::Strong => 0,
        Contraction::Partial => extra_bytes(
            &shape,
            &Settings {
                partially_contracted: true,
                uncontracted: false,
                ..*settings
            },
        ),
    };
    ctx.memory()
        .check(shape.frame_bytes(reference.space, reference.sector)? + vectors + functions)?;
    let _vectors = Reservation::new(&ctx, vectors + functions)?;
    let roots: Vec<casci::Root> = (0..count)
        .map(|index| casci::Root::OfSpin { index, count })
        .collect();
    let mut diagonal = vec![0.0; count];
    // `coupling[(i, j)] = ⟨I|H|Ψ₁ᴶ⟩`, from state `J`'s frame.
    let mut coupling: Matrix<f64> = Matrix::square(count);
    for (j, &root) in roots.iter().enumerate() {
        ctx.check_cancelled()?;
        let (frame, actions) =
            frame::build_with(&ctx, reference, settings.frozen_core, root, &roots)?;
        let correction = match contraction {
            Contraction::Strong => {
                let mut correction = 0.0;
                for group in &frame.groups {
                    let w = &frame.interaction[group.span.clone()];
                    let Some((norm_squared, gap)) = perturber(&frame, group, w)? else {
                        continue;
                    };
                    correction -= norm_squared / gap;
                    for (i, action) in actions.iter().enumerate() {
                        if i != j {
                            let v = &action[group.span.clone()];
                            coupling.set(i, j, coupling.get(i, j) - dot(v, w) / gap);
                        }
                    }
                }
                correction
            }
            Contraction::Partial => couple_partial(
                &ctx,
                &frame,
                &actions,
                settings.overlap_threshold,
                j,
                &mut coupling,
            )?,
        };
        diagonal[j] = frame.reference_energy + correction;
    }
    let mut effective = Matrix::square(count);
    for (i, &value) in diagonal.iter().enumerate() {
        effective.set(i, i, value);
        for j in 0..i {
            let value = 0.5 * (coupling.get(i, j) + coupling.get(j, i));
            effective.set(i, j, value);
            effective.set(j, i, value);
        }
    }
    if !effective.all_finite() {
        return Err(numeric(
            "corr/mrpt/qd-nevpt2",
            "nonfinite effective Hamiltonian".into(),
        ));
    }
    let (energies, mixing) = linalg::eigh(&ctx, &effective)?;
    ctx.check_cancelled()?;
    Ok(QuasiDegenerate {
        diagonal,
        effective,
        energies,
        mixing,
    })
}

/// [`run`] on the state `root` names instead of the lowest state of the
/// sector: state-specific NEVPT2 on an excited state, Dyall's Hamiltonian
/// and the semicanonical orbitals built from that state's own density —
/// what each state of a state-averaged CASSCF is corrected by
/// ([`super::run_states`]).
///
/// # Errors
/// As [`run`], and the refusals of [`casci::solve`] for `root`.
pub fn run_root(
    ctx: &Ctx,
    reference: &Reference<'_>,
    root: casci::Root,
    settings: &Settings,
) -> Result<Nevpt2Result> {
    let ctx = ctx.child("corr/mrpt/nevpt2");
    ctx.check_cancelled()?;
    check_settings(settings)?;
    if settings.evaluation == Evaluation::Factored {
        return super::factored::evaluate(&ctx, reference, settings, root);
    }
    let orbitals = reference.hamiltonian.one_body.rows();
    let shape = frame::shape(
        orbitals,
        reference.space,
        reference.sector,
        settings.frozen_core,
    )?;
    let extra = extra_bytes(&shape, settings);
    ctx.memory()
        .check(shape.frame_bytes(reference.space, reference.sector)? + extra)?;
    let _extra = Reservation::new(&ctx, extra)?;
    let frame = frame::build(&ctx, reference, settings.frozen_core, root)?;

    let mut spectra: Vec<Spectrum> = Vec::new();
    if settings.uncontracted {
        for table in &frame.sectors {
            ctx.check_cancelled()?;
            spectra.push(linalg::eigh(&ctx, &table.hamiltonian)?);
        }
    }
    let primitives = if settings.partially_contracted {
        Some(Primitives::new(&ctx, &frame)?)
    } else {
        None
    };

    // Each group is independent and writes its own slot; the sums over
    // groups are taken afterwards in group order.
    let pieces: Vec<Piece> = frame
        .groups
        .par_iter()
        .map(|group| -> Result<Piece> {
            ctx.check_cancelled()?;
            let w = &frame.interaction[group.span.clone()];
            let mut piece = Piece {
                strong: strong(&frame, group, w)?,
                ..Piece::default()
            };
            if piece.strong.is_some() && settings.uncontracted {
                piece.full = full(&frame, group, w, &spectra)?;
            }
            if let Some(primitives) = &primitives {
                let (term, generated, kept) = partial(
                    &ctx,
                    &frame,
                    group,
                    w,
                    primitives,
                    settings.overlap_threshold,
                )?;
                piece.partial = term;
                piece.generated = generated;
                piece.kept = kept;
            }
            Ok(piece)
        })
        .collect::<Result<_>>()?;

    let strongly_contracted = variant(&frame, &pieces, |piece| piece.strong)?;
    let partially_contracted = settings
        .partially_contracted
        .then(|| variant(&frame, &pieces, |piece| piece.partial))
        .transpose()?;
    let uncontracted = settings
        .uncontracted
        .then(|| variant(&frame, &pieces, |piece| piece.full))
        .transpose()?;
    let generated: usize = pieces.iter().map(|piece| piece.generated).sum();
    let kept: usize = pieces.iter().map(|piece| piece.kept).sum();
    let mut budget = Budget::new();
    budget.push(method_term("SC-NEVPT2", strongly_contracted.correction));
    ctx.check_cancelled()?;
    Ok(Nevpt2Result {
        reference_energy: frame.reference_energy,
        strongly_contracted,
        partially_contracted,
        uncontracted,
        frozen_core: settings.frozen_core,
        perturbers: pieces.iter().filter(|piece| piece.strong.is_some()).count(),
        contracted_functions: generated,
        discarded_functions: generated - kept,
        support: frame.support(),
        reference_residual_norm: frame.residual,
        rotation: frame.rotation.clone(),
        budget,
    })
}
