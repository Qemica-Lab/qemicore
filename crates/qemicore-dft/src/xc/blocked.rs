//! The blocked, screened quadrature of a functional of the density, its
//! gradient and the kinetic-energy density: what every Kohn-Sham SCF
//! iteration runs.
//!
//! # Why the shape changed
//!
//! The point-by-point loop this replaced held a table of every basis value and
//! gradient at every grid point for the integrator's life (`p × nbf × 4`
//! doubles: 205 MB for ethanol in cc-pVDZ on the `medium` grid), and spent
//! about `4 nbf²` scalar operations per point in two passes: a `P·φ` matrix
//! product per point (twice for the gradient), and an outer-product update of
//! every element of `V` per point. Both passes are matrix products in
//! disguise. Gathering [`BLOCK`] consecutive points turns them into two GEMMs
//! per block on the workspace kernel ([`qemicore_tensor::gemm`]):
//!
//! ```text
//! X   = S_b · Φ_b                 S = P + Pᵀ, restricted to the block's AOs
//! ρ_p = ½ Σ_μ X_μp φ_μp           ∇ρ_p = Σ_μ X_μp ∇φ_μp
//! A_νp = ½ s_p φ_νp + w_p v_p · ∇φ_νp
//! V  += Φ_b · A_bᵀ                and V + Vᵀ once at the end
//! ```
//!
//! `s_p = w_p ∂e/∂ρ` and `v_p = 2 ∂e/∂σ_σσ ∇ρ_σ + ∂e/∂σ_αβ ∇ρ_σ'` are the
//! point scalars of [`super::PointTerm`]. This is exact algebra, not an
//! approximation, and it holds for an unsymmetric `P`: `S = P + Pᵀ` is what
//! both product-rule halves of `∇(φ_μ φ_ν)` contract against, which is what
//! the finite-difference tests that perturb one matrix element rely on.
//!
//! A functional of the kinetic-energy density `τ` adds, from the same block
//! gradients and the same `S`, three products for `τ` and three for its term
//! of the potential:
//!
//! ```text
//! Y_k = S_b · ∂_kΦ_b              τ_p = ¼ Σ_k Σ_μ Y_k,μp ∂_kφ_μp
//! B_k,νp = ¼ w_p (∂e/∂τ)_p ∂_kφ_νp
//! V  += Σ_k ∂_kΦ_b · B_kᵀ         before the same V + Vᵀ
//! ```
//!
//! `τ = ½ Σ P_μν ∇φ_μ·∇φ_ν` is a quadratic form, so it sees only the
//! symmetric part of `P`, which is `½ S`; and `Σ_k ∂_kΦ diag(¼ w v_τ) ∂_kΦᵀ`
//! is symmetric, so adding it to its transpose gives the `½ w v_τ ∇φ_μ·∇φ_ν`
//! of the generalised Kohn–Sham potential. A functional that does not read
//! `τ` runs none of this: the instructions and the storage of an LDA or a
//! GGA are what they were before `τ` came here, and so are their bits.
//!
//! The basis values are computed per block, on the fly, every evaluation; no
//! table survives a call. Recomputing costs about a fifth of an evaluation on
//! ethanol (exponentials included), against a table larger than everything
//! else a hybrid SCF holds. A compact cached layout (only each block's
//! significant functions) was the alternative, and it does not pay for a
//! small molecule: in cc-pVDZ a block keeps 68 of ethanol's 72 functions on
//! average (the diffuse `s` and `p` reach across the molecule), so the cache
//! would still be `4 × 68 × 8` bytes per point, 195 MB, to save the smaller
//! part of the time.
//!
//! # Where the time goes
//!
//! Ethanol/cc-pVDZ, B3LYP, `medium` grid (89 040 points), one thread, one
//! closed-shell evaluation: 0.80 s on the point loop, about 0.086 s here.
//! Half of that is the two GEMMs, `2 Σ_b m_b² n_b = 0.86e9` multiply-adds
//! (1.7 GFLOP at the kernel's ~41 GFLOP/s), which is a floor for this
//! formulation on this kernel; the basis values take about a fifth, the
//! functional itself about a seventh, and the pointwise contractions the
//! rest. The integrator retains a 0.7 MB layout instead of the 205 MB table.
//!
//! The same molecule with SCAN on its floor grid (350 radial shells, 524 875
//! points): 6.45 s on the point loop, 1.34 s here. The four products of the
//! potential take 0.54 s, the three of `τ` 0.38 s, the functional 0.15 s,
//! the density product 0.14 s and the basis values 0.13 s; the layout is
//! 4 MB where the table was 1.15 GB. r²SCAN on its floor (150 shells) goes
//! from 2.75 s to 0.58 s, and the semilocal part of ωB97M-V on its floor (75
//! shells) from 1.46 s to 0.34 s.
//!
//! # Screening, and its one tolerance
//!
//! Each primitive gets a radius beyond which neither its contribution to a
//! basis value nor to any gradient component can exceed [`AO_CUTOFF`] (an
//! upper bound from `|x^i y^j z^k| ≤ r^l`, the largest component norm and the
//! largest column of the solid-harmonic transform). A block keeps a primitive
//! if any of its points is inside that radius, and a shell if it keeps any
//! primitive. The rest are never evaluated: a dropped primitive moves each
//! value and gradient component by less than [`AO_CUTOFF`] at every point of
//! the block. The constant is part of the reproducibility identity, like the
//! grid. Built with a cutoff of zero the layout keeps every primitive
//! everywhere, and the values are then bitwise those of
//! [`crate::basis_eval::evaluate`] (asserted by test), which is how the
//! effect of the cutoff is measured.
//!
//! # Determinism
//!
//! A different arithmetic from the point loop, so a different last bit — but
//! still one fixed arithmetic, independent of the thread count:
//!
//! - Blocks are fixed: [`BLOCK`] consecutive grid points, the last one short.
//!   Their count depends on the grid alone.
//! - Every block's density, functional and `Φ·Aᵀ` product is computed by one
//!   task with fixed-order chains ([`Order::Fused`], `k` ascending; the
//!   pointwise contractions are `mul_add` chains over the block's functions in
//!   ascending order). `τ` is one chain per point over the three axes in
//!   order and the functions ascending within each; its potential products
//!   continue each element's chain from the `Φ·Aᵀ` value, axis by axis
//!   ([`Mode::Accumulate`]).
//! - Blocks are grouped [`GROUP`] at a time; a group's task adds its blocks'
//!   products into a private partial potential, in block order. Groups run
//!   [`WAVE`] at a time, and after each wave their partials are added into the
//!   result in group order. The energy and the electron count are per-block
//!   partials (in point order), folded in block order. The order of every
//!   addition is therefore a function of the grid alone; the wave width only
//!   bounds how many partials are alive, and does not reach the bits.
//!
//! Nothing here is a work-stealing reduction, an atomic or a scheduling-
//! dependent reassociation, so the result is bitwise identical on any number
//! of threads. The closed-shell path computes one spin's density and one
//! potential with exactly the arithmetic the open-shell path applies to each
//! spin, so `evaluate_closed(P)` is bitwise the alpha half of
//! `evaluate(P, P)`; and [`Layout::electrons`] runs the same density
//! arithmetic and fold as the full quadrature, so it is bitwise that
//! evaluation's `∫ρ`.

use qemicore_basis::{BasisSet, ordering, view::GaussianBasis};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::Point;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::gemm::{self, MatMut, MatRef, Mode, Op, Order};
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use super::response::linearized_term;
use super::{Densities, PointTerm, XcPotential, XcValue, functional_term, kinetic};
use crate::functional::{DENSITY_CUTOFF, Functional};

/// Grid points per block.
///
/// A constant, never a function of the thread count: the block boundaries
/// decide which chains the GEMMs form, so they are part of the arithmetic.
/// 128 keeps one block's values, gradients and density product (`5 × nbf ×
/// 128` doubles, 370 KB at 72 functions) inside a core's L2 cache and gives
/// the GEMM a `k` of 128 for the potential product, long enough for its
/// register tiles to pay off; 256 measured no faster on ethanol.
pub(super) const BLOCK: usize = 128;

/// Blocks per task, each task owning one partial potential.
///
/// Larger groups mean fewer partial matrices to fold (`nbf²` additions each);
/// smaller groups balance better across threads. Eight blocks is 1024 points
/// per task. Part of the arithmetic, like [`BLOCK`]: it decides where the
/// potential's sum is split.
pub(super) const GROUP: usize = 8;

/// Groups in flight at once.
///
/// Bounds the live partial potentials and block scratch at `WAVE` of each,
/// independent of the thread count, so the reservation is a function of the
/// problem alone. It does not reach the result: partials are folded in group
/// order whatever the wave width.
pub(super) const WAVE: usize = 8;

/// The screening threshold on a primitive's contribution to a basis value or
/// to any of its gradient components.
///
/// Measured on B3LYP at converged RHF densities (`medium` grid): from zero
/// (no screening) to this value, the energies of water/cc-pVDZ and
/// ethanol/cc-pVDZ do not move at all at twelve decimals and the potential
/// moves by at most `6e-17`, while 61% of the primitive evaluations are
/// skipped. Looser values buy almost nothing on molecules this size — at
/// `1e-10`, `|ΔE| ≈ 1e-12` Eh for 2% fewer functions per block — because
/// the diffuse functions, not the tight ones, set how many survive.
pub const AO_CUTOFF: f64 = 1e-15;

/// One shell, prepared for block evaluation: everything per-point evaluation
/// would otherwise recompute (transform, component norms) computed once.
#[derive(Debug)]
struct ShellData {
    center: [f64; 3],
    l: u32,
    exponents: Vec<f64>,
    coefficients: Vec<f64>,
    /// Per primitive, the squared radius beyond which it is below the cutoff
    /// everywhere (`∞` with no screening, `0` if it never clears it).
    reach: Vec<f64>,
    /// First AO index of the shell.
    first: usize,
    /// AO count.
    size: usize,
    /// Cartesian components `(i, j, k)` and their normalization.
    components: Vec<([u32; 3], f64)>,
    /// The transform onto solid harmonics as its nonzero entries per
    /// function, `(component, coefficient)`; `None` when the functions are
    /// the components (a Cartesian shell, and `s` and `p`, where the
    /// transform is the identity).
    transform: Option<Vec<Vec<(usize, f64)>>>,
}

/// One block: its point range and what is significant on it.
#[derive(Debug)]
struct Block {
    start: usize,
    len: usize,
    /// `(shell, first, count)`: the shell and its kept primitives as a range
    /// of [`Block::primitives`].
    shells: Vec<(usize, usize, usize)>,
    /// Kept primitive indices, per shell, in shell order.
    primitives: Vec<usize>,
    /// Significant AO indices, ascending.
    functions: Vec<usize>,
}

/// The screened block structure of a basis on a fixed grid.
///
/// Built once per integrator, from the geometry alone; small (a few index
/// lists per block, about 0.7 MB on ethanol/cc-pVDZ) and retained.
#[derive(Debug)]
pub(super) struct Layout {
    shells: Vec<ShellData>,
    blocks: Vec<Block>,
    points: usize,
    nbf: usize,
    /// Largest significant-function count of any block.
    widest: usize,
    /// Highest angular momentum of the basis, which sizes the shell scratch.
    lmax: usize,
    gradients: bool,
}

/// What a block computes for the fold: its energy and electron partials.
type Partial = (f64, f64);

impl Layout {
    /// Screen `basis` on `points` with threshold `cutoff` (zero keeps every
    /// primitive everywhere).
    ///
    /// # Errors
    /// Refuses malformed shells (through the shared Gaussian validation),
    /// non-finite points, and propagates cancellation.
    pub(super) fn new(
        ctx: &Ctx,
        basis: &BasisSet,
        points: &[Point],
        gradients: bool,
        cutoff: f64,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let view = GaussianBasis::new(ctx, basis)?;
        let mut shells = Vec::with_capacity(view.shells().len());
        let mut first = 0;
        for shell in view.shells() {
            let components: Vec<([u32; 3], f64)> = ordering::cartesian_components(shell.l)
                .into_iter()
                .map(|(i, j, k)| ([i, j, k], shell.component_norm(i, j, k)))
                .collect();
            let dense = shell.pure.then(|| shell.transform());
            let size = shell.size();
            let largest_norm = components.iter().map(|c| c.1).fold(0.0, f64::max);
            let largest_column = dense.as_ref().map_or(1.0, |t| {
                (0..size)
                    .map(|m| {
                        (0..components.len())
                            .map(|a| t[a * size + m].abs())
                            .sum::<f64>()
                    })
                    .fold(0.0, f64::max)
            });
            let scale = largest_norm * largest_column;
            let reach = shell
                .exponents
                .iter()
                .zip(&shell.coefficients)
                .map(|(&alpha, &c)| reach(shell.l, alpha, scale * c.abs(), gradients, cutoff))
                .collect();
            shells.push(ShellData {
                center: [shell.center.x, shell.center.y, shell.center.z],
                l: shell.l,
                exponents: shell.exponents.clone(),
                coefficients: shell.coefficients.clone(),
                reach,
                first,
                size,
                components,
                transform: dense.and_then(|t| sparse(&t, components_len(shell.l), size)),
            });
            first += size;
        }
        for chunk in points.chunks(BLOCK * GROUP) {
            ctx.check_cancelled()?;
            if chunk
                .iter()
                .any(|p| !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()))
            {
                return Err(QError::InvalidInput {
                    field: "xc.grid".into(),
                    message: "grid points must be finite".into(),
                });
            }
        }
        // Each block reads only its own points: independent tasks, collected
        // in order.
        let blocks: Vec<Block> = points
            .par_chunks(BLOCK)
            .enumerate()
            .map(|(index, chunk)| screen(&shells, index * BLOCK, chunk))
            .collect();
        ctx.check_cancelled()?;
        let widest = blocks.iter().map(|b| b.functions.len()).max().unwrap_or(0);
        let lmax = view
            .shells()
            .iter()
            .map(|s| s.l as usize)
            .max()
            .unwrap_or(0);
        Ok(Self {
            shells,
            blocks,
            points: points.len(),
            nbf: first,
            widest,
            lmax,
            gradients,
        })
    }

    /// Basis functions.
    pub(super) fn functions(&self) -> usize {
        self.nbf
    }

    /// Bytes the layout retains (index lists and prepared shells), roughly.
    pub(super) fn retained_bytes(&self) -> u64 {
        let blocks: usize = self
            .blocks
            .iter()
            .map(|b| {
                std::mem::size_of::<Block>()
                    + 12 * b.shells.len()
                    + 4 * (b.primitives.len() + b.functions.len())
            })
            .sum();
        let shells: usize = self
            .shells
            .iter()
            .map(|s| {
                std::mem::size_of::<ShellData>()
                    + 24 * s.exponents.len()
                    + 16 * s.components.len()
                    + 16 * s
                        .transform
                        .as_ref()
                        .map_or(0, |t| t.iter().map(Vec::len).sum::<usize>())
            })
            .sum();
        (blocks + shells) as u64
    }

    /// Mean significant functions per block, for diagnostics and tests.
    #[cfg(test)]
    pub(super) fn mean_significant(&self) -> f64 {
        let total: usize = self.blocks.iter().map(|b| b.functions.len()).sum();
        total as f64 / self.blocks.len().max(1) as f64
    }

    /// Energy, potential and `∫ρ` of `functional` on this layout's grid.
    ///
    /// # Errors
    /// Propagates the reservation, cancellation and GEMM shape refusals.
    pub(super) fn quadrature(
        &self,
        ctx: &Ctx,
        functional: &dyn Functional,
        points: &[Point],
        weights: &[f64],
        densities: Densities<'_>,
    ) -> Result<XcValue> {
        let (energy, electrons, potential) =
            self.run(ctx, Some(functional), points, weights, densities, None)?;
        let potential = potential.ok_or_else(|| QError::Internal {
            location: "xc::blocked".into(),
            message: "the quadrature assembled no potential".into(),
        })?;
        Ok(XcValue {
            energy,
            potential,
            electrons,
        })
    }

    /// `d V_xc[reference + t direction] / dt` at zero on this layout's grid:
    /// the response kernel, on the blocks, screening and fold of
    /// [`Self::quadrature`].
    ///
    /// A block samples the direction's `ρ` and `∇ρ` with the products that
    /// sample the reference's, forms each point's linearized term
    /// ([`linearized_term`], the pointwise action the table route applies),
    /// and adds `Φ·Aᵀ` exactly as the potential does. The table route spent
    /// `nbf²` operations a point on each of the two densities and again on
    /// the assembly, on a table of every basis value at every point; here a
    /// block touches only its significant functions and nothing outlives the
    /// call. Both densities are sampled every call: the reference's samples
    /// could be kept between the calls of one solve, at `8` doubles a point,
    /// and are a small part of a block next to its two products.
    ///
    /// # Errors
    /// Refuses a reference density that samples negative or non-finite, as
    /// the table route does; propagates the pointwise action's refusals, the
    /// reservation, cancellation and GEMM shape refusals.
    pub(super) fn response(
        &self,
        ctx: &Ctx,
        functional: &dyn Functional,
        points: &[Point],
        weights: &[f64],
        reference: Densities<'_>,
        direction: Densities<'_>,
    ) -> Result<XcPotential> {
        let (_, _, potential) = self.run(
            ctx,
            Some(functional),
            points,
            weights,
            reference,
            Some(direction),
        )?;
        potential.ok_or_else(|| QError::Internal {
            location: "xc::blocked".into(),
            message: "the response quadrature assembled no potential".into(),
        })
    }

    /// Bytes one [`Self::response`] reserves.
    ///
    /// # Errors
    /// Refuses a size the address space cannot hold.
    pub(super) fn response_workspace_bytes(&self, closed: bool) -> Result<u64> {
        response_bytes(
            self.nbf,
            self.lmax,
            if closed { 1 } else { 2 },
            self.gradients,
        )
    }

    /// `∫ρ` alone: the density half of [`Self::quadrature`], same arithmetic,
    /// same fold, so the same bits as its `electrons`.
    ///
    /// # Errors
    /// As [`Self::quadrature`].
    pub(super) fn electrons(
        &self,
        ctx: &Ctx,
        points: &[Point],
        weights: &[f64],
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
    ) -> Result<f64> {
        let (_, electrons, _) = self.run(
            ctx,
            None,
            points,
            weights,
            Densities::Open { alpha, beta },
            None,
        )?;
        Ok(electrons)
    }

    /// The wave loop. With no functional only the electron count is formed;
    /// with a `direction` the response kernel is, in place of the potential.
    #[allow(
        clippy::too_many_lines,
        reason = "the waves and their fold read as one schedule; the fold order is the contract"
    )]
    fn run(
        &self,
        ctx: &Ctx,
        functional: Option<&dyn Functional>,
        points: &[Point],
        weights: &[f64],
        densities: Densities<'_>,
        direction: Option<Densities<'_>>,
    ) -> Result<(f64, f64, Option<XcPotential>)> {
        ctx.check_cancelled()?;
        let nbf = self.nbf;
        if points.len() != self.points || weights.len() != self.points {
            return Err(QError::Internal {
                location: "xc::blocked".into(),
                message: "the grid changed after the layout was built".into(),
            });
        }
        let closed = matches!(densities, Densities::Closed(_));
        // Open-shell densities that are the same bits give the same `ρ` and
        // `∇ρ` bits; the beta ones are then copied, not recomputed. (The
        // restricted electron count asks with one matrix twice.)
        let symmetrized: Vec<Vec<f64>> = match densities {
            Densities::Closed(p) => vec![symmetrize(p, nbf)?],
            Densities::Open { alpha, beta } if same_bits(alpha, beta) => {
                vec![symmetrize(alpha, nbf)?]
            }
            Densities::Open { alpha, beta } => {
                vec![symmetrize(alpha, nbf)?, symmetrize(beta, nbf)?]
            }
        };
        let spins = if closed { 1 } else { 2 };
        // The electron count needs neither the gradient channels nor a
        // potential; everything it does compute is the full path's.
        let full = functional.is_some();
        let gradients = full && self.gradients;
        // A functional of `τ` adds the kinetic-energy density and its term of
        // the potential, from the same block gradients.
        let kinetic = functional.is_some_and(Functional::needs_kinetic);
        if kinetic && !gradients {
            return Err(QError::Internal {
                location: "xc::blocked".into(),
                message: "a functional of the kinetic-energy density was prepared without basis \
                          gradients"
                    .into(),
            });
        }
        let potentials = if full { spins } else { 0 };
        // The direction of a response, symmetrized like the reference: one
        // matrix for a closed shell, one per spin otherwise. They are not
        // deduplicated; a response with the same direction on both spins
        // runs the same products twice and gets the same bits twice.
        let varied: Option<Vec<Vec<f64>>> = match direction {
            None => None,
            Some(_) if kinetic || !full => {
                return Err(QError::Internal {
                    location: "xc::blocked".into(),
                    message: "the response kernel needs a functional of the density and its \
                              gradient alone"
                        .into(),
                });
            }
            Some(Densities::Closed(p)) if closed => Some(vec![symmetrize(p, nbf)?]),
            Some(Densities::Open { alpha, beta }) if !closed => {
                Some(vec![symmetrize(alpha, nbf)?, symmetrize(beta, nbf)?])
            }
            Some(_) => {
                return Err(QError::Internal {
                    location: "xc::blocked".into(),
                    message: "a response's reference and direction are one closed and one open"
                        .into(),
                });
            }
        };
        let _reserved = Reservation::new(
            ctx,
            if varied.is_some() {
                response_bytes(nbf, self.lmax, spins, gradients)?
            } else {
                workspace_bytes(nbf, self.lmax, spins, gradients, kinetic, full)?
            },
        )?;

        let groups = self.blocks.len().div_ceil(GROUP);
        let width = WAVE.min(groups);
        let square = nbf * nbf;
        let mut potential = vec![0.0; potentials * square];
        // One slot per group even when no potential is formed, so the
        // groups still have something to zip with.
        let partial_width = (potentials * square).max(1);
        let mut partials = vec![0.0; width * partial_width];
        let mut sums: Vec<Partial> = vec![(0.0, 0.0); width * GROUP];
        let mut energy = 0.0;
        let mut electrons = 0.0;
        let context = Context {
            functional,
            points,
            weights,
            densities: &symmetrized,
            direction: varied.as_deref(),
            spins,
            closed,
            gradients,
            kinetic,
        };

        for wave in (0..groups).step_by(WAVE) {
            let count = WAVE.min(groups - wave);
            partials
                .par_chunks_mut(partial_width)
                .zip(sums.par_chunks_mut(GROUP))
                .take(count)
                .enumerate()
                .try_for_each_init(
                    || Work::new(self.widest, self.lmax, gradients, kinetic, varied.is_some()),
                    |work, (offset, (partial, sums))| -> Result<()> {
                        ctx.check_cancelled()?;
                        partial.fill(0.0);
                        let group = wave + offset;
                        let blocks = group * GROUP..((group + 1) * GROUP).min(self.blocks.len());
                        for (slot, b) in sums.iter_mut().zip(blocks) {
                            *slot = self.block(&self.blocks[b], &context, work, partial)?;
                        }
                        Ok(())
                    },
                )?;
            // The fold: blocks, then partial potentials, in grid order.
            for offset in 0..count {
                let group = wave + offset;
                let blocks = ((group + 1) * GROUP).min(self.blocks.len()) - group * GROUP;
                for &(e, n) in &sums[offset * GROUP..offset * GROUP + blocks] {
                    energy += e;
                    electrons += n;
                }
                if potentials > 0 {
                    let partial = &partials[offset * potentials * square..][..potentials * square];
                    for (v, p) in potential.iter_mut().zip(partial) {
                        *v += p;
                    }
                }
            }
        }
        ctx.check_cancelled()?;
        if !full {
            return Ok((energy, electrons, None));
        }

        // `V + Vᵀ`: exactly symmetric, because addition commutes.
        let matrix = |spin: usize| -> Result<Matrix<f64>> {
            let v = &potential[spin * square..(spin + 1) * square];
            let mut data = vec![0.0; square];
            for i in 0..nbf {
                for j in 0..nbf {
                    data[j * nbf + i] = v[i * nbf + j] + v[j * nbf + i];
                }
            }
            Matrix::from_col_major(nbf, nbf, data)
        };
        let potential = if closed {
            XcPotential::Same(matrix(0)?)
        } else {
            XcPotential::PerSpin {
                alpha: matrix(0)?,
                beta: matrix(1)?,
            }
        };
        Ok((energy, electrons, Some(potential)))
    }

    /// One block: values, densities, functional, and (for the full path) its
    /// potential product added into `partial`.
    #[allow(
        clippy::too_many_lines,
        reason = "one block's steps in the order the module docs give them; split, each piece \
                  would need the whole scratch"
    )]
    fn block(
        &self,
        block: &Block,
        context: &Context<'_>,
        work: &mut Work,
        partial: &mut [f64],
    ) -> Result<Partial> {
        let n = block.len;
        let m = block.functions.len();
        let spins = context.spins;
        let weights = &context.weights[block.start..block.start + n];
        self.evaluate(block, context.points, work, context.gradients);
        if let Some(direction) = context.direction {
            // The direction's samples first, by the products that sample the
            // reference, then set aside: the reference's take their place.
            for (spin, s) in direction.iter().enumerate() {
                densities_at(block, s, self.nbf, work, spin, context.gradients, false)?;
            }
            std::mem::swap(&mut work.rho, &mut work.delta_rho);
            std::mem::swap(&mut work.grad, &mut work.delta_grad);
        }
        for (spin, s) in context.densities.iter().enumerate() {
            densities_at(
                block,
                s,
                self.nbf,
                work,
                spin,
                context.gradients,
                context.kinetic,
            )?;
        }
        if spins > context.densities.len() {
            let [alpha, beta] = &mut work.rho;
            beta[..n].copy_from_slice(&alpha[..n]);
            let [alpha, beta] = &mut work.grad;
            for (b, a) in beta.iter_mut().zip(alpha.iter()) {
                b[..n].copy_from_slice(&a[..n]);
            }
            if context.kinetic {
                let [alpha, beta] = &mut work.tau;
                beta[..n].copy_from_slice(&alpha[..n]);
            }
        }

        let Some(functional) = context.functional else {
            // Electrons only: `w (ρ_α + ρ_β)` per point, in point order, as
            // `functional_term` forms it.
            let mut electrons = 0.0;
            for (p, &w) in weights.iter().enumerate() {
                electrons += w * (work.rho[0][p] + work.rho[1][p]);
            }
            return Ok((0.0, electrons));
        };

        let mut energy = 0.0;
        let mut electrons = 0.0;
        let mut active = false;
        for (p, &w) in weights.iter().enumerate() {
            let other = usize::from(!context.closed);
            let rho = [work.rho[0][p], work.rho[other][p]];
            let grad = [
                [work.grad[0][0][p], work.grad[0][1][p], work.grad[0][2][p]],
                [
                    work.grad[other][0][p],
                    work.grad[other][1][p],
                    work.grad[other][2][p],
                ],
            ];
            let term = if context.direction.is_some() {
                // The table route's point, in its order: a point of no weight
                // is skipped before its density is looked at.
                if w == 0.0 {
                    PointTerm::default()
                } else {
                    if rho.iter().any(|x| !x.is_finite() || *x < 0.0) {
                        return Err(QError::InvalidInput {
                            field: "xc.response.reference".into(),
                            message: "sampled spin density must be finite and nonnegative".into(),
                        });
                    }
                    if rho[0] + rho[1] < DENSITY_CUTOFF {
                        PointTerm::default()
                    } else {
                        let delta_rho = [work.delta_rho[0][p], work.delta_rho[other][p]];
                        let delta_grad = [
                            [
                                work.delta_grad[0][0][p],
                                work.delta_grad[0][1][p],
                                work.delta_grad[0][2][p],
                            ],
                            [
                                work.delta_grad[other][0][p],
                                work.delta_grad[other][1][p],
                                work.delta_grad[other][2][p],
                            ],
                        ];
                        linearized_term(functional, w, (rho, grad), (delta_rho, delta_grad), None)?
                    }
                }
            } else if context.kinetic {
                let tau = [work.tau[0][p], work.tau[other][p]];
                let (term, half_tau) = kinetic::point_term(functional, w, rho, grad, tau)?;
                // `¼ w ∂e/∂τ_σ`: half of the term's coefficient, because the
                // product below is added with its transpose. Zero at a point
                // below the density cutoff.
                for (slot, half) in work.quarter_tau.iter_mut().zip(half_tau).take(spins) {
                    slot[p] = 0.5 * half;
                }
                term
            } else {
                functional_term(
                    functional,
                    w,
                    context.gradients,
                    false,
                    context.closed,
                    rho,
                    grad,
                )?
            };
            electrons += term.electrons;
            if term.active {
                energy += term.energy;
                active = true;
            }
            let channels = [
                (term.scale_alpha, term.vector_alpha),
                (term.scale_beta, term.vector_beta),
            ];
            for (spin, &(scale, vector)) in channels.iter().enumerate().take(spins) {
                let (half, weighted) = if term.active {
                    (0.5 * scale, vector.map(|v| w * v))
                } else {
                    (0.0, [0.0; 3])
                };
                work.half_scale[spin][p] = half;
                for (row, value) in work.weighted[spin].iter_mut().zip(weighted) {
                    row[p] = value;
                }
            }
        }
        // A block with no active point adds `+0.0` to every element, which
        // changes nothing: skipping it is exact.
        if !active || m == 0 {
            return Ok((energy, electrons));
        }

        for spin in 0..spins {
            // `A` overwrites the density product `X`, which is spent.
            let a = &mut work.product;
            for nu in 0..m {
                let row = nu * BLOCK;
                let phi = &work.phi[row..row + n];
                let out = &mut a[row..row + n];
                let half = &work.half_scale[spin][..n];
                if context.gradients {
                    // Every operand sliced to the block's length, so the loop
                    // has no bounds checks and vectorizes.
                    let [gx, gy, gz] = &work.gradient;
                    let (gx, gy, gz) = (&gx[row..row + n], &gy[row..row + n], &gz[row..row + n]);
                    let [wx, wy, wz] = &work.weighted[spin];
                    let (wx, wy, wz) = (&wx[..n], &wy[..n], &wz[..n]);
                    for p in 0..n {
                        let mut value = half[p] * phi[p];
                        value = wx[p].mul_add(gx[p], value);
                        value = wy[p].mul_add(gy[p], value);
                        out[p] = wz[p].mul_add(gz[p], value);
                    }
                } else {
                    for p in 0..n {
                        out[p] = half[p] * phi[p];
                    }
                }
            }
            gemm::gemm(
                Order::Fused,
                Mode::Overwrite,
                Op::N,
                MatRef::new(&work.phi, m, n, BLOCK)?,
                Op::T,
                MatRef::new(&work.product, m, n, BLOCK)?,
                MatMut::new(&mut work.square, m, m, m)?,
            )?;
            if context.kinetic {
                // `+ Σ_k ∂_kΦ · (¼ w v_τ ∂_kΦ)ᵀ`, each axis one more product
                // whose chains continue from the element already there.
                let quarter = &work.quarter_tau[spin][..n];
                for axis in &work.gradient {
                    let b = &mut work.product;
                    for nu in 0..m {
                        let row = nu * BLOCK;
                        let g = &axis[row..row + n];
                        let out = &mut b[row..row + n];
                        for p in 0..n {
                            out[p] = quarter[p] * g[p];
                        }
                    }
                    gemm::gemm(
                        Order::Fused,
                        Mode::Accumulate,
                        Op::N,
                        MatRef::new(axis, m, n, BLOCK)?,
                        Op::T,
                        MatRef::new(&work.product, m, n, BLOCK)?,
                        MatMut::new(&mut work.square, m, m, m)?,
                    )?;
                }
            }
            let square = self.nbf * self.nbf;
            let target = &mut partial[spin * square..(spin + 1) * square];
            if m == self.nbf {
                // Every function significant: the scatter is the identity,
                // and the same additions run as one contiguous loop.
                for (t, &v) in target.iter_mut().zip(&work.square[..square]) {
                    *t += v;
                }
            } else {
                for (i, &mu) in block.functions.iter().enumerate() {
                    let row = &mut target[mu * self.nbf..(mu + 1) * self.nbf];
                    let source = &work.square[i * m..(i + 1) * m];
                    for (&nu, &v) in block.functions.iter().zip(source) {
                        row[nu] += v;
                    }
                }
            }
        }
        Ok((energy, electrons))
    }

    /// The block's significant basis values (and gradients) into
    /// `work.phi` (and `work.gradient`), function-major with stride
    /// [`BLOCK`].
    fn evaluate(&self, block: &Block, points: &[Point], work: &mut Work, gradients: bool) {
        let points = &points[block.start..block.start + block.len];
        work.shell.start_block();
        let mut row = 0;
        for &(shell, first, count) in &block.shells {
            let shell = &self.shells[shell];
            let primitives = &block.primitives[first..first + count];
            evaluate_shell(shell, primitives, points, work, row, gradients);
            row += shell.size;
        }
    }

    /// The block values of the first block covering `point`, laid out as
    /// `(function index, value, gradient)` for comparison with a table.
    #[cfg(test)]
    pub(super) fn sample_block(
        &self,
        index: usize,
        points: &[Point],
    ) -> (usize, usize, Vec<usize>, Vec<f64>, Option<[Vec<f64>; 3]>) {
        let block = &self.blocks[index];
        let mut work = Work::new(self.widest, self.lmax, self.gradients, false, false);
        self.evaluate(block, points, &mut work, self.gradients);
        let m = block.functions.len();
        let take = |v: &[f64]| v[..m * BLOCK].to_vec();
        (
            block.start,
            block.len,
            block.functions.clone(),
            take(&work.phi),
            self.gradients
                .then(|| work.gradient.each_ref().map(|g| take(g))),
        )
    }

    /// Primitives evaluated over all blocks, and what no screening would
    /// evaluate.
    #[cfg(test)]
    pub(super) fn kept_primitives(&self) -> (usize, usize) {
        let all: usize = self.shells.iter().map(|s| s.exponents.len()).sum();
        let kept = self.blocks.iter().map(|b| b.primitives.len()).sum();
        (kept, all * self.blocks.len())
    }

    /// Blocks in the layout.
    #[cfg(test)]
    pub(super) fn block_count(&self) -> usize {
        self.blocks.len()
    }
}

/// Everything a block reads that is the same for every block of a call.
struct Context<'a> {
    functional: Option<&'a dyn Functional>,
    points: &'a [Point],
    weights: &'a [f64],
    /// `S = P + Pᵀ` per distinct spin density, row-major: one for a closed
    /// shell and for open-shell densities with the same bits, else two.
    densities: &'a [Vec<f64>],
    /// The direction of a response, symmetrized the same way, one per spin
    /// channel; `None` for a value quadrature.
    direction: Option<&'a [Vec<f64>]>,
    /// Spin channels: one closed, two open.
    spins: usize,
    closed: bool,
    gradients: bool,
    /// Whether the functional reads `τ`.
    kinetic: bool,
}

/// Per-task scratch. Every buffer region a block reads is written by that
/// block first, so reuse across blocks (and which task reuses which) cannot
/// reach a result.
struct Work {
    /// Basis values, function-major, stride [`BLOCK`].
    phi: Vec<f64>,
    /// Basis gradients per axis, same layout; empty without gradients.
    gradient: [Vec<f64>; 3],
    /// `X = S·Φ` for one spin at a time, then overwritten by `A` for the
    /// potential product (the spins are taken in turn).
    product: Vec<f64>,
    /// `S` restricted to the block's functions, per spin.
    gathered: Vec<f64>,
    /// The block's `m × m` potential product.
    square: Vec<f64>,
    /// `ρ` per spin and point.
    rho: [Vec<f64>; 2],
    /// `∇ρ` per spin, axis and point.
    grad: [[Vec<f64>; 3]; 2],
    /// A response direction's `ρ` per spin and point; empty for a value
    /// quadrature.
    delta_rho: [Vec<f64>; 2],
    /// A response direction's `∇ρ` per spin, axis and point; empty likewise.
    delta_grad: [[Vec<f64>; 3]; 2],
    /// `½ s_p` per spin.
    half_scale: [Vec<f64>; 2],
    /// `w_p v_p` per spin and axis.
    weighted: [[Vec<f64>; 3]; 2],
    /// `τ` per spin and point; empty unless the functional reads it.
    tau: [Vec<f64>; 2],
    /// `¼ w_p ∂e/∂τ_σ` per spin; empty unless the functional reads `τ`.
    quarter_tau: [Vec<f64>; 2],
    /// Shell evaluation scratch.
    shell: ShellScratch,
}

/// Doubles a [`Work`] holds for `functions` significant functions.
fn work_doubles(functions: usize, lmax: usize, gradients: bool, kinetic: bool) -> Option<usize> {
    let channels = if gradients { 4 } else { 1 };
    let panels = functions.checked_mul(BLOCK)?.checked_mul(channels + 1)?;
    let squares = functions.checked_mul(functions)?.checked_mul(2)?;
    // ρ, ∇ρ, ½s and w·v for two spins (τ and ¼w·v_τ too for a functional of
    // `τ`), and the shell scratch.
    let per_spin = if kinetic { 4 + 4 + 2 } else { 4 + 4 };
    let points = BLOCK * (2 * per_spin) + ShellScratch::doubles(lmax);
    panels.checked_add(squares)?.checked_add(points)
}

impl Work {
    fn new(functions: usize, lmax: usize, gradients: bool, kinetic: bool, response: bool) -> Self {
        let panel = functions * BLOCK;
        let gradient = if gradients {
            [vec![0.0; panel], vec![0.0; panel], vec![0.0; panel]]
        } else {
            [Vec::new(), Vec::new(), Vec::new()]
        };
        let points = || vec![0.0; BLOCK];
        let kinetic_points = || if kinetic { points() } else { Vec::new() };
        let response_points = || if response { points() } else { Vec::new() };
        Self {
            phi: vec![0.0; panel],
            gradient,
            product: vec![0.0; panel],
            gathered: vec![0.0; functions * functions],
            square: vec![0.0; functions * functions],
            rho: [points(), points()],
            grad: [
                [points(), points(), points()],
                [points(), points(), points()],
            ],
            delta_rho: [response_points(), response_points()],
            delta_grad: [
                [response_points(), response_points(), response_points()],
                [response_points(), response_points(), response_points()],
            ],
            half_scale: [points(), points()],
            weighted: [
                [points(), points(), points()],
                [points(), points(), points()],
            ],
            tau: [kinetic_points(), kinetic_points()],
            quarter_tau: [kinetic_points(), kinetic_points()],
            shell: ShellScratch::new(lmax),
        }
    }
}

/// Bytes one quadrature on this route reserves: [`WAVE`] task scratches at the
/// full basis width with their partial potentials and block partials, the
/// symmetrized densities and the accumulated potentials. A function of the
/// dimensions alone, and an upper bound (the scratch is sized by the widest
/// block's significant functions, never more than the basis).
///
/// # Errors
/// Refuses a size the address space cannot hold.
pub(super) fn workspace_bytes(
    functions: usize,
    lmax: usize,
    spins: usize,
    gradients: bool,
    kinetic: bool,
    full: bool,
) -> Result<u64> {
    let square = functions.checked_mul(functions).ok_or_else(overflow)?;
    let potentials = if full { spins } else { 0 };
    let per_task = work_doubles(functions, lmax, gradients, kinetic)
        .and_then(|w| w.checked_add(potentials.checked_mul(square)?.max(1)))
        .and_then(|w| w.checked_add(2 * GROUP))
        .ok_or_else(overflow)?;
    WAVE.checked_mul(per_task)
        .and_then(|x| x.checked_add(spins.checked_mul(square)?))
        .and_then(|x| x.checked_add(potentials.checked_mul(square)?))
        .and_then(|x| x.checked_mul(8))
        .and_then(|x| u64::try_from(x).ok())
        .filter(|&x| isize::try_from(x).is_ok())
        .ok_or_else(overflow)
}

/// Bytes one response on this route reserves: a value quadrature's
/// ([`workspace_bytes`], with a potential and without `τ`), the direction's
/// samples in each of the [`WAVE`] task scratches, and the symmetrized
/// direction beside the symmetrized reference; never under one MiB.
///
/// # Errors
/// Refuses a size the address space cannot hold.
pub(super) fn response_bytes(
    functions: usize,
    lmax: usize,
    spins: usize,
    gradients: bool,
) -> Result<u64> {
    let square = functions.checked_mul(functions).ok_or_else(overflow)?;
    // ρ and ∇ρ of the direction, two spins: eight point arrays a task.
    let samples = WAVE * 8 * BLOCK;
    let extra = spins
        .checked_mul(square)
        .and_then(|x| x.checked_add(samples))
        .and_then(|x| x.checked_mul(8))
        .and_then(|x| u64::try_from(x).ok())
        .ok_or_else(overflow)?;
    // The one-MiB floor the action has always been admitted with: below the
    // accounting threshold a reservation is not charged, and the action is.
    workspace_bytes(functions, lmax, spins, gradients, false, true)?
        .checked_add(extra)
        .filter(|&x| isize::try_from(x).is_ok())
        .map(|x| x.max(qemicore_common::ctx::MemoryBudget::THRESHOLD))
        .ok_or_else(overflow)
}

fn overflow() -> QError {
    QError::InvalidInput {
        field: "xc.quadrature.workspace".into(),
        message: "quadrature workspace size overflow".into(),
    }
}

/// Whether two matrices hold the same bits (so every product of theirs is
/// the same bits too).
fn same_bits(a: &Matrix<f64>, b: &Matrix<f64>) -> bool {
    std::ptr::eq(a, b)
        || (a.rows() == b.rows()
            && a.cols() == b.cols()
            && a.as_slice()
                .iter()
                .zip(b.as_slice())
                .all(|(x, y)| x.to_bits() == y.to_bits()))
}

/// `S = P + Pᵀ`, row-major (and, being symmetric, column-major too).
fn symmetrize(p: &Matrix<f64>, nbf: usize) -> Result<Vec<f64>> {
    if p.rows() != nbf || p.cols() != nbf {
        return Err(QError::InvalidInput {
            field: "xc.density".into(),
            message: format!(
                "a {nbf} x {nbf} density is required, got {} x {}",
                p.rows(),
                p.cols()
            ),
        });
    }
    let data = p.as_slice();
    let mut out = vec![0.0; nbf * nbf];
    for i in 0..nbf {
        for j in 0..nbf {
            out[i * nbf + j] = data[j * nbf + i] + data[i * nbf + j];
        }
    }
    Ok(out)
}

/// `ρ` and `∇ρ` of one spin at the block's points, into `work.rho[spin]` and
/// `work.grad[spin]`; with `kinetic`, `τ` into `work.tau[spin]` as well.
fn densities_at(
    block: &Block,
    s: &[f64],
    nbf: usize,
    work: &mut Work,
    spin: usize,
    gradients: bool,
    kinetic: bool,
) -> Result<()> {
    let n = block.len;
    let m = block.functions.len();
    let rho = &mut work.rho[spin][..n];
    rho.fill(0.0);
    for axis in &mut work.grad[spin] {
        axis[..n].fill(0.0);
    }
    if kinetic {
        work.tau[spin][..n].fill(0.0);
    }
    if m == 0 {
        return Ok(());
    }
    // With every function significant the gathered matrix is `S` itself,
    // element for element, so it is read in place.
    let gathered: &[f64] = if m == nbf {
        s
    } else {
        let gathered = &mut work.gathered[..m * m];
        for (i, &mu) in block.functions.iter().enumerate() {
            let row = &s[mu * nbf..(mu + 1) * nbf];
            for (slot, &nu) in gathered[i * m..(i + 1) * m]
                .iter_mut()
                .zip(&block.functions)
            {
                *slot = row[nu];
            }
        }
        gathered
    };
    let product = &mut work.product;
    gemm::gemm(
        Order::Fused,
        Mode::Overwrite,
        Op::N,
        MatRef::new(gathered, m, m, m)?,
        Op::N,
        MatRef::new(&work.phi, m, n, BLOCK)?,
        MatMut::new(product, m, n, BLOCK)?,
    )?;
    // `Σ_μ X_μp φ_μp` (and `∇φ_μp`), one `mul_add` chain per point over the
    // functions in ascending order.
    if gradients {
        let [gx, gy, gz] = &mut work.grad[spin];
        let (gx, gy, gz) = (&mut gx[..n], &mut gy[..n], &mut gz[..n]);
        for mu in 0..m {
            let row = mu * BLOCK;
            let x = &product[row..row + n];
            let phi = &work.phi[row..row + n];
            let (dx, dy, dz) = (
                &work.gradient[0][row..row + n],
                &work.gradient[1][row..row + n],
                &work.gradient[2][row..row + n],
            );
            for p in 0..n {
                rho[p] = x[p].mul_add(phi[p], rho[p]);
                gx[p] = x[p].mul_add(dx[p], gx[p]);
                gy[p] = x[p].mul_add(dy[p], gy[p]);
                gz[p] = x[p].mul_add(dz[p], gz[p]);
            }
        }
    } else {
        for mu in 0..m {
            let row = mu * BLOCK;
            let x = &product[row..row + n];
            let phi = &work.phi[row..row + n];
            for p in 0..n {
                rho[p] = x[p].mul_add(phi[p], rho[p]);
            }
        }
    }
    // `ρ = ½ φᵀ S φ`; halving is exact.
    for value in rho.iter_mut() {
        *value *= 0.5;
    }
    if kinetic {
        // `τ = ½ Σ_k ∂_kφᵀ P ∂_kφ = ¼ Σ_k ∂_kφᵀ S ∂_kφ`: per axis one more
        // product `Y = S_b · ∂_kΦ_b` over the spent `X`, contracted with the
        // same gradients. One `mul_add` chain per point: the axes in order,
        // the functions ascending within each.
        let tau = &mut work.tau[spin][..n];
        for axis in &work.gradient {
            gemm::gemm(
                Order::Fused,
                Mode::Overwrite,
                Op::N,
                MatRef::new(gathered, m, m, m)?,
                Op::N,
                MatRef::new(axis, m, n, BLOCK)?,
                MatMut::new(product, m, n, BLOCK)?,
            )?;
            for mu in 0..m {
                let row = mu * BLOCK;
                let y = &product[row..row + n];
                let d = &axis[row..row + n];
                for p in 0..n {
                    tau[p] = y[p].mul_add(d[p], tau[p]);
                }
            }
        }
        // Quartering is exact.
        for value in tau.iter_mut() {
            *value *= 0.25;
        }
    }
    Ok(())
}

/// What one block keeps of `shells`, given its points.
fn screen(shells: &[ShellData], start: usize, points: &[Point]) -> Block {
    let mut kept = Vec::new();
    let mut primitives = Vec::new();
    let mut functions = Vec::new();
    let mut last: Option<[f64; 3]> = None;
    let mut nearest = 0.0;
    for (index, shell) in shells.iter().enumerate() {
        if last != Some(shell.center) {
            let [cx, cy, cz] = shell.center;
            nearest = points
                .iter()
                .map(|p| {
                    let (dx, dy, dz) = (p.x - cx, p.y - cy, p.z - cz);
                    dx * dx + dy * dy + dz * dz
                })
                .fold(f64::INFINITY, f64::min);
            last = Some(shell.center);
        }
        let first = primitives.len();
        for (k, &reach) in shell.reach.iter().enumerate() {
            if nearest < reach {
                primitives.push(k);
            }
        }
        if primitives.len() > first {
            kept.push((index, first, primitives.len() - first));
            functions.extend(shell.first..shell.first + shell.size);
        }
    }
    Block {
        start,
        len: points.len(),
        shells: kept,
        primitives,
        functions,
    }
}

/// The squared radius beyond which a primitive with exponent `alpha` and
/// bound coefficient `c` (its coefficient times the shell's largest
/// component norm and transform column) contributes less than `cutoff` to
/// any value or gradient component of its shell.
///
/// `|x^i y^j z^k| ≤ r^l` bounds the value by `c r^l e^{-αr²}`, and the
/// gradient component by `c (l r^{l-1} + 2α r^{l+1}) e^{-αr²}`. Both are
/// decreasing beyond `r* = sqrt((l+1)/2α)`, so the radius is the root above
/// `r*`, found by bisection; a primitive whose global maximum is already
/// below the cutoff is never kept.
fn reach(l: u32, alpha: f64, c: f64, gradients: bool, cutoff: f64) -> f64 {
    if cutoff <= 0.0 || !cutoff.is_finite() {
        return f64::INFINITY;
    }
    if c == 0.0 {
        return 0.0;
    }
    let lf = f64::from(l);
    let power = |r: f64, n: i32| if n < 0 { 0.0 } else { r.powi(n) };
    let n = i32::try_from(l).unwrap_or(i32::MAX);
    let bound = |r: f64| {
        let e = (-alpha * r * r).exp();
        let value = power(r, n);
        let slope = if gradients {
            lf * power(r, n - 1) + 2.0 * alpha * power(r, n + 1)
        } else {
            0.0
        };
        c * e * value.max(slope)
    };
    // sup_r r^k e^{-αr²} = (k / 2αe)^{k/2}, and 1 for k = 0.
    let peak = |k: f64| {
        if k <= 0.0 {
            1.0
        } else {
            (k / (2.0 * alpha * std::f64::consts::E)).powf(0.5 * k)
        }
    };
    let ceiling = c
        * (peak(lf)
            + if gradients {
                lf * peak(lf - 1.0) + 2.0 * alpha * peak(lf + 1.0)
            } else {
                0.0
            });
    if ceiling < cutoff {
        return 0.0;
    }
    let lower = ((lf + 1.0) / (2.0 * alpha)).sqrt();
    let mut hi = lower.max(1e-3);
    let mut steps = 0;
    while bound(hi) >= cutoff && steps < 200 {
        hi *= 2.0;
        steps += 1;
    }
    let mut lo = lower;
    if bound(lo) < cutoff {
        return lo * lo;
    }
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if bound(mid) >= cutoff {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi * hi
}

/// Cartesian components of a shell of angular momentum `l`.
fn components_len(l: u32) -> usize {
    ordering::cartesian_size(l)
}

/// Cartesian components at angular momentum `l`, `(l+1)(l+2)/2`.
fn cartesian(l: usize) -> usize {
    (l + 1) * (l + 2) / 2
}

/// The nonzero entries of a dense `cart × size` transform, per function;
/// `None` if it is the identity.
fn sparse(dense: &[f64], cart: usize, size: usize) -> Option<Vec<Vec<(usize, f64)>>> {
    let columns: Vec<Vec<(usize, f64)>> = (0..size)
        .map(|m| {
            (0..cart)
                .filter_map(|a| {
                    let t = dense[a * size + m];
                    (t != 0.0).then_some((a, t))
                })
                .collect()
        })
        .collect();
    let identity = cart == size
        && columns
            .iter()
            .enumerate()
            .all(|(m, c)| c.len() == 1 && c[0].0 == m && c[0].1.to_bits() == 1.0_f64.to_bits());
    (!identity).then_some(columns)
}

/// Distinct exponents per centre whose `e^{-αr²}` a block keeps for reuse.
///
/// A general contraction stores one exponent list several times on the same
/// atom (cc-pVDZ carbon: three `s` shells over the same nine exponents), and
/// each exponential is the same bits whichever shell asks for it, so it is
/// computed once per block. Past this many distinct exponents on one centre
/// the rest are computed per shell, which changes nothing but the time.
const EXP_SLOTS: usize = 16;

/// Scratch for the shells of one block, cached per centre.
///
/// Everything that depends on the centre and the points alone — the
/// displacements, `r²`, the coordinate powers and the exponentials — is the
/// same bits for every shell on that centre, so it is computed once per
/// centre and block. The cache is keyed by the centre and cleared at each
/// block's start.
struct ShellScratch {
    /// `x`, `y`, `z` and `r²` relative to the cached centre.
    dx: Vec<f64>,
    dy: Vec<f64>,
    dz: Vec<f64>,
    r2: Vec<f64>,
    radial: Vec<f64>,
    slope: Vec<f64>,
    /// `x^k`, `y^k`, `z^k` for `k ≤ lmax`, axis-major then power, stride
    /// [`BLOCK`]; valid through power [`Self::powers_valid`].
    powers: Vec<f64>,
    powers_valid: usize,
    /// Powers per axis, `lmax + 1`.
    power_stride: usize,
    /// Cartesian values, component-major.
    cart: Vec<f64>,
    /// Cartesian gradients, axis-major then component.
    cart_gradient: Vec<f64>,
    /// Components per axis block of `cart_gradient`: those of `lmax`.
    cart_stride: usize,
    /// The centre everything above belongs to; `None` at a block's start.
    center: Option<[f64; 3]>,
    /// Exponent bits per cached slot.
    exp_keys: Vec<u64>,
    /// `e^{-α r²}` per slot, then one uncached scratch slot.
    exp_values: Vec<f64>,
}

impl ShellScratch {
    /// Doubles held for a basis whose highest angular momentum is `lmax`.
    fn doubles(lmax: usize) -> usize {
        BLOCK * (6 + 3 * (lmax + 1) + 4 * cartesian(lmax) + EXP_SLOTS + 1)
    }

    fn new(lmax: usize) -> Self {
        let cart = cartesian(lmax);
        Self {
            dx: vec![0.0; BLOCK],
            dy: vec![0.0; BLOCK],
            dz: vec![0.0; BLOCK],
            r2: vec![0.0; BLOCK],
            radial: vec![0.0; BLOCK],
            slope: vec![0.0; BLOCK],
            powers: vec![0.0; 3 * (lmax + 1) * BLOCK],
            powers_valid: 0,
            power_stride: lmax + 1,
            cart: vec![0.0; cart * BLOCK],
            cart_gradient: vec![0.0; 3 * cart * BLOCK],
            cart_stride: cart,
            center: None,
            exp_keys: Vec::with_capacity(EXP_SLOTS),
            exp_values: vec![0.0; (EXP_SLOTS + 1) * BLOCK],
        }
    }

    /// Forget the cache: the next block has other points.
    fn start_block(&mut self) {
        self.center = None;
        self.exp_keys.clear();
    }

    /// Make the cache describe `center` at `points`.
    fn locate(&mut self, center: [f64; 3], points: &[Point]) {
        if self.center == Some(center) {
            return;
        }
        let [cx, cy, cz] = center;
        for (p, point) in points.iter().enumerate() {
            let (dx, dy, dz) = (point.x - cx, point.y - cy, point.z - cz);
            self.dx[p] = dx;
            self.dy[p] = dy;
            self.dz[p] = dz;
            self.r2[p] = dz.mul_add(dz, dx.mul_add(dx, dy * dy));
        }
        let n = points.len();
        for axis in 0..3 {
            let base = axis * self.power_stride * BLOCK;
            self.powers[base..base + n].fill(1.0);
        }
        self.powers_valid = 0;
        self.center = Some(center);
        self.exp_keys.clear();
    }

    /// Extend the cached powers through `l`: `x^k = x^{k-1} · x`, the
    /// repeated multiplication the table's `power` performs.
    fn powers_through(&mut self, l: usize, n: usize) {
        while self.powers_valid < l {
            let k = self.powers_valid + 1;
            for axis in 0..3 {
                let d = match axis {
                    0 => &self.dx[..n],
                    1 => &self.dy[..n],
                    _ => &self.dz[..n],
                };
                let base = axis * self.power_stride * BLOCK;
                let (done, next) = self.powers.split_at_mut(base + k * BLOCK);
                let previous = &done[base + (k - 1) * BLOCK..base + (k - 1) * BLOCK + n];
                for ((next, &previous), &d) in next[..n].iter_mut().zip(previous).zip(d) {
                    *next = previous * d;
                }
            }
            self.powers_valid = k;
        }
    }

    /// The slot holding `e^{-α r²}` at the current points, computing it if
    /// it is not cached.
    fn exponential(&mut self, exponent: f64, n: usize) -> usize {
        let key = exponent.to_bits();
        if let Some(slot) = self.exp_keys.iter().position(|&k| k == key) {
            return slot;
        }
        let slot = if self.exp_keys.len() < EXP_SLOTS {
            self.exp_keys.push(key);
            self.exp_keys.len() - 1
        } else {
            EXP_SLOTS
        };
        let out = &mut self.exp_values[slot * BLOCK..slot * BLOCK + n];
        for (e, &r2) in out.iter_mut().zip(&self.r2[..n]) {
            *e = (-exponent * r2).exp();
        }
        slot
    }
}

/// `out = Π factors`, left to right, over `n` points; an empty product is
/// `radial` alone. Factors that are exactly one are left out by the caller,
/// which is exact: `x · 1 = x` for every `x`, signed zeros included.
fn product_into(out: &mut [f64], factors: &[&[f64]]) {
    match factors {
        [] => {}
        [a] => out.copy_from_slice(a),
        [a, b] => {
            for ((o, &a), &b) in out.iter_mut().zip(*a).zip(*b) {
                *o = a * b;
            }
        }
        [a, b, c] => {
            for (((o, &a), &b), &c) in out.iter_mut().zip(*a).zip(*b).zip(*c) {
                *o = a * b * c;
            }
        }
        [a, b, c, d] => {
            for ((((o, &a), &b), &c), &d) in out.iter_mut().zip(*a).zip(*b).zip(*c).zip(*d) {
                *o = a * b * c * d;
            }
        }
        [first, rest @ ..] => {
            out.copy_from_slice(first);
            for factor in rest {
                for (o, &f) in out.iter_mut().zip(*factor) {
                    *o *= f;
                }
            }
        }
    }
}

/// One shell's values (and gradients) at a block's points into rows
/// `row..row + size` of the block panels.
///
/// The per-point arithmetic is that of `basis_eval::evaluate_shell`, vectorized
/// across points: the radial sum in primitive order, the powers by repeated
/// multiplication, every product associated left to right as there. Two
/// exact shortcuts: factors that are exactly one (`x⁰`, a unit component
/// norm) are not multiplied in, which cannot change a bit; and the
/// solid-harmonic transform sums only its nonzero entries, which can change
/// only the sign of a value that is exactly zero. With every primitive kept,
/// the values therefore equal the table's (asserted by test); screening only
/// removes terms from the radial sum.
#[allow(
    clippy::too_many_lines,
    reason = "the radial sum, the components and the transform, in the table's order, written \
              out once"
)]
fn evaluate_shell(
    shell: &ShellData,
    primitives: &[usize],
    points: &[Point],
    work: &mut Work,
    row: usize,
    gradients: bool,
) {
    let n = points.len();
    let s = &mut work.shell;
    s.locate(shell.center, points);
    let l = shell.l as usize;
    s.powers_through(l, n);
    s.radial[..n].fill(0.0);
    s.slope[..n].fill(0.0);
    for &k in primitives {
        let exponent = shell.exponents[k];
        let coefficient = shell.coefficients[k];
        let slot = s.exponential(exponent, n);
        let e = &s.exp_values[slot * BLOCK..slot * BLOCK + n];
        let two = 2.0 * exponent;
        for ((radial, slope), &e) in s.radial[..n].iter_mut().zip(&mut s.slope[..n]).zip(e) {
            let term = coefficient * e;
            *radial += term;
            *slope -= two * term;
        }
    }

    let radial = &s.radial[..n];
    let slope = &s.slope[..n];
    let axes = [&s.dx[..n], &s.dy[..n], &s.dz[..n]];
    let stride = s.power_stride;
    let cart_stride = s.cart_stride;
    let power = |axis: usize, k: u32| {
        let at = (axis * stride + k as usize) * BLOCK;
        &s.powers[at..at + n]
    };
    let unit = |x: f64| x.to_bits() == 1.0_f64.to_bits();
    let (cart, cart_gradient) = (&mut s.cart, &mut s.cart_gradient);
    let mut norm_row = [0.0; BLOCK];
    for (index, &(exponents, norm)) in shell.components.iter().enumerate() {
        // `x^i y^j z^k R N`, the table's association, ones left out.
        let unit_norm = unit(norm);
        if !unit_norm {
            norm_row[..n].fill(norm);
        }
        let mut factors: [&[f64]; 5] = [&[]; 5];
        let mut count = 0;
        for (axis, &e) in exponents.iter().enumerate() {
            if e > 0 {
                factors[count] = power(axis, e);
                count += 1;
            }
        }
        factors[count] = radial;
        count += 1;
        if !unit_norm {
            factors[count] = &norm_row[..n];
            count += 1;
        }
        product_into(
            &mut cart[index * BLOCK..index * BLOCK + n],
            &factors[..count],
        );
        if !gradients {
            continue;
        }
        for (axis, &e) in exponents.iter().enumerate() {
            // `(e x^{e-1} R + x^e · x · R') · (the other two powers) · N`.
            let target = (axis * cart_stride + index) * BLOCK;
            let out = &mut cart_gradient[target..target + n];
            let own = power(axis, e);
            let d = axes[axis];
            if e == 0 {
                // `0 + 1·x·R'`: the zero is kept, it turns `-0` into `+0`.
                for (o, (&d, &slope)) in out.iter_mut().zip(d.iter().zip(slope)) {
                    *o = 0.0 + d * slope;
                }
            } else {
                let lower = power(axis, e - 1);
                let factor = f64::from(e);
                let unit_lower = e == 1;
                for p in 0..n {
                    let polynomial = if unit_lower {
                        factor * radial[p]
                    } else {
                        factor * lower[p] * radial[p]
                    };
                    out[p] = polynomial + own[p] * d[p] * slope[p];
                }
            }
            for (other, &f) in exponents.iter().enumerate() {
                if other == axis || f == 0 {
                    continue;
                }
                let f = power(other, f);
                for (o, &f) in out.iter_mut().zip(f) {
                    *o *= f;
                }
            }
            if !unit_norm {
                for o in out.iter_mut() {
                    *o *= norm;
                }
            }
        }
    }

    let (cart, cart_gradient) = (&*cart, &*cart_gradient);
    let size = shell.size;
    match &shell.transform {
        Some(columns) => {
            for (m, column) in columns.iter().enumerate() {
                let target = (row + m) * BLOCK;
                combine(&mut work.phi[target..target + n], column, |a| {
                    &cart[a * BLOCK..a * BLOCK + n]
                });
                if gradients {
                    for axis in 0..3 {
                        combine(&mut work.gradient[axis][target..target + n], column, |a| {
                            let source = (axis * cart_stride + a) * BLOCK;
                            &cart_gradient[source..source + n]
                        });
                    }
                }
            }
        }
        None => {
            for m in 0..size {
                let target = (row + m) * BLOCK;
                work.phi[target..target + n].copy_from_slice(&cart[m * BLOCK..m * BLOCK + n]);
                if gradients {
                    for axis in 0..3 {
                        let source = (axis * cart_stride + m) * BLOCK;
                        work.gradient[axis][target..target + n]
                            .copy_from_slice(&cart_gradient[source..source + n]);
                    }
                }
            }
        }
    }
}

/// `out = Σ t_a c_a` over a transform column's nonzero entries, in component
/// order: `t₁c₁ + t₂c₂ + …`.
fn combine<'a>(out: &mut [f64], column: &[(usize, f64)], source: impl Fn(usize) -> &'a [f64]) {
    match column {
        [] => out.fill(0.0),
        [(a, t), rest @ ..] => {
            for (o, &c) in out.iter_mut().zip(source(*a)) {
                *o = t * c;
            }
            for &(a, t) in rest {
                for (o, &c) in out.iter_mut().zip(source(a)) {
                    *o += t * c;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
