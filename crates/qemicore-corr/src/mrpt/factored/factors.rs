//! The reference problem of the factored evaluation from three-index
//! factors: the same reference state, semicanonical orbitals and labelled
//! integrals as `factored/problem.rs` builds from the all-orbital `n⁴`
//! array, with no four-index array over the orbitals formed.
//!
//! With `(μν|λσ) ≈ Σ_Q B^Q_μν B^Q_λσ` and the factors transformed to the
//! orbital pairs each quantity needs:
//!
//! ```text
//! F^c_pq = h_pq + Σ_Q [ 2 B^Q_pq Γ_Q − Σ_i B^Q_pi B^Q_qi ]          Γ_Q = Σ_i B^Q_ii
//! F_pq   = F^c_pq + Σ_Q [ B^Q_pq Δ_Q − ½ Σ_tu γ_tu B^Q_pt B^Q_qu ]  Δ_Q = Σ_tu γ_tu B^Q_tu
//! (tu|vw) = Σ_Q B^Q_tu B^Q_vw
//! (pq|rs) = Σ_Q B^Q_pq B^Q_rs        p, r active or external; q, s correlated core or active
//! ```
//!
//! The Coulomb parts are contracted over the basis functions and
//! transformed as one matrix, so `B^Q_pq` over two general orbitals is not
//! formed. The mean-field quantities — both Fock matrices, the core energy
//! and the active Hamiltonian that defines the reference — read one set of
//! factors, and the labelled integrals of `H|0⟩` another, which may be the
//! same: a fit made for Coulomb and exchange matrices describes the first
//! well and a correlation-fitting set the second.
//!
//! # What is kept
//!
//! `B^Q_pq` over particle–hole pairs in the semicanonical frame, pair-major,
//! `N·(m+v)·(c+m)` numbers for `c` correlated core, `m` active and `v`
//! external orbitals: an integral is one dot product over `Q` when it is
//! read. The `(m+v)²(c+m)²` array of the dense route does not exist. The
//! active–active block of the factors is made exactly symmetric, so the
//! active integrals have their eight images bit for bit and no
//! symmetrisation is needed.
//!
//! # Semicanonical orbitals
//!
//! The Fock matrix here differs from the dense route's in its last bits, so
//! inside a degenerate block of orbital energies the two may choose
//! different semicanonical orbitals. The partially contracted and
//! uncontracted NEVPT2 energies and CASPT2 do not depend on that choice; the
//! strongly contracted energy does, as the dense module's own documentation
//! says of it.

use std::ops::Range;

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use super::super::frame::{self, Layout, numeric};
use super::problem::{self, Integrals, Problem};
use crate::{
    active::{ActiveHamiltonian, ActiveSpace},
    ao2mo,
    casci::{self, Sector},
    casscf::factorized::factors::{columns, gram, pair_major, transform, weighted},
    cc::factorized::Factors,
};

/// A reference held as factors: the orbitals, the one-electron Hamiltonian
/// over the basis functions, and the two sets of factors.
#[derive(Debug, Clone, Copy)]
pub(in crate::mrpt) struct Source<'a> {
    /// One-electron Hamiltonian over the basis functions.
    pub(in crate::mrpt) core_hamiltonian: &'a Matrix<f64>,
    /// Orbitals in columns, in the order the partition names them.
    pub(in crate::mrpt) coefficients: &'a Matrix<f64>,
    /// Factors every mean-field quantity and the active Hamiltonian read.
    pub(in crate::mrpt) mean_field: Factors<'a>,
    /// Factors the labelled integrals of `H|0⟩` read.
    pub(in crate::mrpt) correlation: Factors<'a>,
    /// The core/active partition; the rest are external.
    pub(in crate::mrpt) space: &'a ActiveSpace,
    /// Active electrons by spin.
    pub(in crate::mrpt) sector: Sector,
    /// The constant carried into the energies.
    pub(in crate::mrpt) constant: f64,
    /// Which state of the sector the reference is.
    pub(in crate::mrpt) root: casci::Root,
}

/// The counts the admission of a factor-held problem depends on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::mrpt) struct Sizes {
    /// Orbitals.
    pub(in crate::mrpt) orbitals: usize,
    /// Basis functions.
    pub(in crate::mrpt) basis_functions: usize,
    /// Vectors of the mean-field factors.
    pub(in crate::mrpt) mean_field: usize,
    /// Vectors of the correlation factors.
    pub(in crate::mrpt) correlation: usize,
}

impl Source<'_> {
    pub(in crate::mrpt) fn sizes(&self) -> Sizes {
        Sizes {
            orbitals: self.coefficients.cols(),
            basis_functions: self.coefficients.rows(),
            mean_field: self.mean_field.vectors,
            correlation: self.correlation.vectors,
        }
    }
}

/// Bytes kept — the correlation factors over particle–hole pairs — and the
/// largest transient of [`build`] on top of them, or `None` on overflow.
///
/// The transient is the larger of the mean-field factors over
/// orbital-by-occupied pairs and the second copy of the kept factors while
/// they are reordered, plus the scratch of the transformation and a dozen
/// matrices over the basis functions.
pub(super) fn bytes(layout: &Layout, sizes: &Sizes) -> Option<(u64, u64)> {
    let wide = |x: usize| u64::try_from(x).ok();
    let (n, nbf) = (wide(sizes.orbitals)?, wide(sizes.basis_functions)?);
    let occupied = wide(layout.core + layout.active)?;
    let particles = wide(layout.active + layout.external)?;
    let holes = wide(layout.core - layout.frozen + layout.active)?;
    let threads = wide(rayon::current_num_threads())?;
    let kept = wide(sizes.correlation)?
        .checked_mul(particles)?
        .checked_mul(holes)?
        .checked_mul(8)?;
    let mean = wide(sizes.mean_field)?
        .checked_mul(n)?
        .checked_mul(occupied)?
        .checked_mul(8)?;
    let scratch = threads
        .checked_mul(nbf)?
        .checked_mul(occupied.max(holes))?
        .checked_add(nbf.checked_mul(nbf)?.checked_mul(12)?)?
        .checked_mul(8)?;
    Some((kept, mean.max(kept).checked_add(scratch)?))
}

/// `out[p][q] = Σ_Q Σ_xy W_xy B^Q_px B^Q_qy` over the listed occupied
/// columns of `block` (`[Q][p][x]`), row-major `n × n`; `W` is the identity
/// when no weights are given.
///
/// One task per row, the vector index ascending inside it.
fn exchange(
    ctx: &Ctx,
    block: &[f64],
    n: usize,
    o: usize,
    list: Range<usize>,
    weights: Option<&Matrix<f64>>,
) -> Result<Vec<f64>> {
    let mut out = vec![0.0; n * n];
    if out.is_empty() || list.is_empty() {
        return Ok(out);
    }
    let width = list.len();
    out.par_chunks_mut(n).enumerate().try_for_each_init(
        || vec![0.0; width],
        |left, (p, row)| -> Result<()> {
            ctx.check_cancelled()?;
            for vector in block.chunks(n * o) {
                let own = &vector[p * o + list.start..p * o + list.end];
                match weights {
                    None => left.copy_from_slice(own),
                    Some(weights) => {
                        for (y, slot) in left.iter_mut().enumerate() {
                            let mut acc = 0.0;
                            for (x, value) in own.iter().enumerate() {
                                acc += weights.get(x, y) * value;
                            }
                            *slot = acc;
                        }
                    }
                }
                for (q, slot) in row.iter_mut().enumerate() {
                    let other = &vector[q * o + list.start..q * o + list.end];
                    let mut acc = 0.0;
                    for (x, y) in left.iter().zip(other) {
                        acc += x * y;
                    }
                    *slot += acc;
                }
            }
            Ok(())
        },
    )?;
    Ok(out)
}

/// Solve the reference and rotate to semicanonical orbitals, from factors.
///
/// # Errors
/// The refusals of [`problem::layout`] and of [`crate::casci`] for the
/// reference; a numeric error when a Fock block does not come out diagonal
/// or an assembled quantity is not finite; cancellation.
#[allow(
    clippy::too_many_lines,
    reason = "the dense builder's stages in its order: mean field, reference, rotation, integrals"
)]
pub(super) fn build(ctx: &Ctx, source: &Source<'_>, frozen: usize) -> Result<Problem> {
    ctx.check_cancelled()?;
    let c = source.coefficients;
    let n = c.cols();
    let space = source.space;
    let layout = problem::layout(n, space, source.sector, frozen)?;
    let (nc, m) = (layout.core, layout.active);
    let o = nc + m;
    let mean = &source.mean_field;
    let vectors = mean.vectors;

    // B^Q_px over every orbital p, in the supplied order, and the occupied
    // orbitals x: core first, then active.
    let all: Vec<usize> = (0..n).collect();
    let occupied: Vec<usize> = space.core.iter().chain(&space.active).copied().collect();
    let general = columns(c, &all);
    let mut block = transform(ctx, mean, &general, n, &columns(c, &occupied), o)?;
    drop(general);
    // The active–active block symmetric exactly, one triangle over the other.
    for vector in block.chunks_mut((n * o).max(1)).take(vectors) {
        for (t, &row) in space.active.iter().enumerate() {
            for (u, &other) in space.active.iter().enumerate().take(t) {
                vector[row * o + nc + u] = vector[other * o + nc + t];
            }
        }
    }
    let h = ao2mo::one_electron(source.core_hamiltonian, c)?;

    // The core Fock matrix and the core energy.
    let mut trace = vec![0.0; vectors];
    for (slot, vector) in trace.iter_mut().zip(block.chunks((n * o).max(1))) {
        let mut acc = 0.0;
        for (i, &row) in space.core.iter().enumerate() {
            acc += vector[row * o + i];
        }
        *slot = acc;
    }
    let coulomb = ao2mo::one_electron(&weighted(ctx, mean, &trace)?, c)?;
    let core_exchange = exchange(ctx, &block, n, o, 0..nc, None)?;
    let mut core_fock = Matrix::square(n);
    for p in 0..n {
        for q in 0..n {
            core_fock.set(
                p,
                q,
                h.get(p, q) + 2.0 * coulomb.get(p, q) - core_exchange[p * n + q],
            );
        }
    }
    let mut core_energy = source.constant;
    for &i in &space.core {
        core_energy += h.get(i, i) + core_fock.get(i, i);
    }

    // The active Hamiltonian and the reference.
    let mut active_block = Vec::with_capacity(vectors * m * m);
    for vector in block.chunks((n * o).max(1)).take(vectors) {
        for &row in &space.active {
            active_block.extend_from_slice(&vector[row * o + nc..row * o + o]);
        }
    }
    let two_body = gram(ctx, vectors, &active_block, m * m, &active_block, m * m)?;
    let mut one_body = Matrix::square(m);
    for (t, &a) in space.active.iter().enumerate() {
        for (u, &b) in space.active.iter().enumerate() {
            one_body.set(t, u, 0.5 * core_fock.get(a, b) + 0.5 * core_fock.get(b, a));
        }
    }
    let active = ActiveHamiltonian {
        one_body,
        two_body,
        core_energy,
    };
    let state = casci::solve(ctx, &active, source.sector, source.root)?;
    let density = casci::one_particle_density(ctx, m, source.sector, &state)?;
    let gamma = density.alpha.axpy(1.0, &density.beta)?;

    // The generalised Fock matrix: the active electrons' mean field added.
    let mut weights = vec![0.0; vectors];
    for (slot, vector) in weights.iter_mut().zip(active_block.chunks((m * m).max(1))) {
        let mut acc = 0.0;
        for t in 0..m {
            for u in 0..m {
                acc += gamma.get(t, u) * vector[t * m + u];
            }
        }
        *slot = acc;
    }
    drop(active_block);
    let active_coulomb = ao2mo::one_electron(&weighted(ctx, mean, &weights)?, c)?;
    let active_exchange = exchange(ctx, &block, n, o, nc..o, Some(&gamma))?;
    drop(block);
    let mut fock = Matrix::square(n);
    for p in 0..n {
        for q in 0..n {
            fock.set(
                p,
                q,
                core_fock.get(p, q) + active_coulomb.get(p, q) - 0.5 * active_exchange[p * n + q],
            );
        }
    }

    // The semicanonical rotation, as the dense builder makes it.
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
    frame::diagonalise(
        ctx,
        &fock,
        &space.core[frozen..],
        frozen..layout.core,
        &mut rotation,
    )?;
    frame::diagonalise(
        ctx,
        &fock,
        &external,
        layout.external_range(),
        &mut rotation,
    )?;
    let mut fock = ao2mo::one_electron(&fock, &rotation)?;
    let core_fock = ao2mo::one_electron(&core_fock, &rotation)?;
    if !fock.all_finite() || !core_fock.all_finite() {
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
    frame::enforce_diagonal(&mut fock, frozen..layout.core)?;
    frame::enforce_diagonal(&mut fock, layout.external_range())?;
    let core_energies = (frozen..layout.core).map(|p| fock.get(p, p)).collect();
    let external_energies = layout.external_range().map(|p| fock.get(p, p)).collect();

    // The labelled integrals: the correlation factors over particle–hole
    // pairs of the frame, transformed directly to it.
    let frame_orbitals = c.matmul(&rotation)?;
    let particles: Vec<usize> = (layout.core..n).collect();
    let holes: Vec<usize> = (frozen..layout.core + m).collect();
    let (np, nq) = (particles.len(), holes.len());
    let correlation = &source.correlation;
    let mut pairs = transform(
        ctx,
        correlation,
        &columns(&frame_orbitals, &particles),
        np,
        &columns(&frame_orbitals, &holes),
        nq,
    )?;
    let correlated = layout.core - frozen;
    for vector in pairs.chunks_mut((np * nq).max(1)).take(correlation.vectors) {
        for t in 0..m {
            for u in 0..t {
                vector[t * nq + correlated + u] = vector[u * nq + correlated + t];
            }
        }
    }
    let data = pair_major(&pairs, correlation.vectors, np * nq);
    drop(pairs);
    if data.iter().any(|x| !x.is_finite()) {
        return Err(numeric(
            "corr/mrpt",
            "nonfinite factors after the semicanonical rotation".into(),
        ));
    }
    ctx.check_cancelled()?;
    Ok(Problem {
        rotation,
        core_energies,
        external_energies,
        active,
        state,
        constant: source.constant,
        integrals: Integrals::from_factors(&layout, correlation.vectors, data, core_fock),
        fock,
    })
}
