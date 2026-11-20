//! The reference problem of the factored evaluation: the reference state,
//! the semicanonical orbitals, and the integrals that carry core and
//! external labels.
//!
//! The same three changes of description as the determinant frame
//! (`mrpt/frame.rs`) — reorder to *frozen core, correlated core, active,
//! external*; rotate the correlated core and the external orbitals to
//! diagonalise their blocks of the generalised Fock matrix; solve the
//! reference in the active space — but no determinant ever carries a core or
//! an external orbital, so the number of orbitals is not bounded by a bit
//! string.
//!
//! The generalised Fock matrix is built by the arithmetic of
//! [`crate::dyall`], term for term in the same order, so that the
//! semicanonical rotation is the frame's to the bit. That matters only
//! where a Fock block has degenerate eigenvalues: there the semicanonical
//! orbitals are not unique, the strongly contracted energy inherits the
//! choice, and the two evaluations agree because they make the same one.
//!
//! # Integrals kept
//!
//! `H|0⟩` outside the active space needs the two-electron integrals
//! `(pq|rs)` with `p, r` active or external and `q, s` correlated core or
//! active — every class's integrals are a sub-block of that one array — and
//! the core Fock matrix `F^c_pq = h_pq + Σ_i [2(pq|ii) − (pi|iq)]` between
//! the three spaces. With `c` correlated core, `m` active and `v` external
//! orbitals that is `(m+v)²(c+m)²` numbers: the two-external classes
//! `(ai|bj)`, `(ai|bu)` and `(au|bv)` are its leading part, `v²(c+m)²`.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use super::super::frame::{self, Layout, internal, invalid, numeric};
use super::super::{REFERENCE_TOLERANCE, Reference};
use crate::{
    active::{ActiveHamiltonian, ActiveSpace},
    ao2mo,
    casci::{self, Sector},
};

/// Validate a partition and return its orbital counts.
///
/// # Errors
/// [`qemicore_common::QError::InvalidInput`] for index lists that are not
/// strictly ascending, disjoint and in range, a sector that does not hold
/// the declared electrons, a reference sector over the determinant ceiling
/// of [`crate::casci`], and more frozen orbitals than core orbitals.
pub(super) fn layout(
    orbitals: usize,
    space: &ActiveSpace,
    sector: Sector,
    frozen: usize,
) -> Result<Layout> {
    let ordered = |list: &[usize]| {
        list.iter().all(|&p| p < orbitals) && list.windows(2).all(|pair| pair[0] < pair[1])
    };
    if !ordered(&space.core)
        || !ordered(&space.active)
        || space.core.iter().any(|p| space.active.contains(p))
        || sector.alpha.checked_add(sector.beta) != Some(space.electrons)
    {
        return Err(invalid(
            "corr.mrpt.space",
            "the core and active lists must be strictly ascending, disjoint and in range, and \
             the sector must hold the declared active electrons"
                .into(),
        ));
    }
    casci::dimension(space.active.len(), sector)?;
    if frozen > space.core.len() {
        return Err(invalid(
            "corr.mrpt.frozen_core",
            format!(
                "{frozen} frozen orbitals exceed the {} core orbitals of the partition",
                space.core.len()
            ),
        ));
    }
    Ok(Layout {
        orbitals,
        frozen,
        core: space.core.len(),
        active: space.active.len(),
        external: orbitals - space.core.len() - space.active.len(),
        sector,
    })
}

/// The integrals `H|0⟩` needs, in semicanonical frame order.
///
/// Index names: `i, j` correlated core, `t, u, v` active, `a, b` external,
/// each counted from zero within its own space.
#[derive(Debug)]
pub(super) struct Integrals {
    core: usize,
    active: usize,
    /// Active then external orbitals.
    particles: usize,
    /// Correlated core then active orbitals.
    holes: usize,
    two_body: Store,
    /// The core Fock matrix over all orbitals in frame order.
    core_fock: Matrix<f64>,
    first_correlated: usize,
    first_active: usize,
    first_external: usize,
}

/// How the retained two-electron integrals are held.
#[derive(Debug)]
enum Store {
    /// `(pq|rs)` flat as `((p·holes + q)·particles + r)·holes + s`.
    Array(Vec<f64>),
    /// Three-index factors `B^Q_pq` with `(pq|rs) = Σ_Q B^Q_pq B^Q_rs`,
    /// pair-major: `B^Q_pq` at `(p·holes + q)·vectors + Q`. An integral is
    /// one dot product over the vectors, taken when it is read; the
    /// four-index array is never formed.
    Factors { vectors: usize, data: Vec<f64> },
}

impl Integrals {
    fn at(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        match &self.two_body {
            Store::Array(two_body) => {
                two_body[((p * self.holes + q) * self.particles + r) * self.holes + s]
            }
            Store::Factors { vectors, data } => {
                let left = &data[(p * self.holes + q) * vectors..][..*vectors];
                let right = &data[(r * self.holes + s) * vectors..][..*vectors];
                let mut acc = 0.0;
                for (x, y) in left.iter().zip(right) {
                    acc += x * y;
                }
                acc
            }
        }
    }

    /// The integrals of a frame held as factors over particle–hole pairs,
    /// with the core Fock matrix in frame order.
    pub(super) fn from_factors(
        layout: &Layout,
        vectors: usize,
        data: Vec<f64>,
        core_fock: Matrix<f64>,
    ) -> Self {
        Self {
            core: layout.core - layout.frozen,
            active: layout.active,
            particles: layout.active + layout.external,
            holes: layout.core - layout.frozen + layout.active,
            two_body: Store::Factors { vectors, data },
            core_fock,
            first_correlated: layout.frozen,
            first_active: layout.core,
            first_external: layout.core + layout.active,
        }
    }

    /// `(ai|bj)`.
    pub(super) fn vcvc(&self, a: usize, i: usize, b: usize, j: usize) -> f64 {
        self.at(self.active + a, i, self.active + b, j)
    }

    /// `(ai|bu)`.
    pub(super) fn vcvm(&self, a: usize, i: usize, b: usize, u: usize) -> f64 {
        self.at(self.active + a, i, self.active + b, self.core + u)
    }

    /// `(ai|tj)`.
    pub(super) fn vcmc(&self, a: usize, i: usize, t: usize, j: usize) -> f64 {
        self.at(self.active + a, i, t, j)
    }

    /// `(au|bv)`.
    pub(super) fn vmvm(&self, a: usize, u: usize, b: usize, v: usize) -> f64 {
        self.at(
            self.active + a,
            self.core + u,
            self.active + b,
            self.core + v,
        )
    }

    /// `(ti|uj)`.
    pub(super) fn mcmc(&self, t: usize, i: usize, u: usize, j: usize) -> f64 {
        self.at(t, i, u, j)
    }

    /// `(ai|tu)`.
    pub(super) fn vcmm(&self, a: usize, i: usize, t: usize, u: usize) -> f64 {
        self.at(self.active + a, i, t, self.core + u)
    }

    /// `(au|ti)`.
    pub(super) fn vmmc(&self, a: usize, u: usize, t: usize, i: usize) -> f64 {
        self.at(self.active + a, self.core + u, t, i)
    }

    /// `(au|tv)`.
    pub(super) fn vmmm(&self, a: usize, u: usize, t: usize, v: usize) -> f64 {
        self.at(self.active + a, self.core + u, t, self.core + v)
    }

    /// `(ti|uv)`.
    pub(super) fn mcmm(&self, t: usize, i: usize, u: usize, v: usize) -> f64 {
        self.at(t, i, u, self.core + v)
    }

    /// `F^c_ai`.
    pub(super) fn fock_vc(&self, a: usize, i: usize) -> f64 {
        self.core_fock
            .get(self.first_external + a, self.first_correlated + i)
    }

    /// `F^c_au`.
    pub(super) fn fock_vm(&self, a: usize, u: usize) -> f64 {
        self.core_fock
            .get(self.first_external + a, self.first_active + u)
    }

    /// `F^c_ti`.
    pub(super) fn fock_mc(&self, t: usize, i: usize) -> f64 {
        self.core_fock
            .get(self.first_active + t, self.first_correlated + i)
    }
}

/// Bytes of the retained two-electron array for these counts, or `None` on
/// overflow.
pub(super) fn integral_bytes(layout: &Layout) -> Option<u64> {
    let particles = (layout.active + layout.external) as u64;
    let holes = (layout.core - layout.frozen + layout.active) as u64;
    particles
        .checked_mul(particles)?
        .checked_mul(holes)?
        .checked_mul(holes)?
        .checked_mul(8)
}

/// The reference state and everything outside the active space the
/// perturbation needs.
#[derive(Debug)]
pub(super) struct Problem {
    /// Frame orbitals as columns in the supplied ones.
    pub(super) rotation: Matrix<f64>,
    /// Semicanonical energies of the correlated core orbitals.
    pub(super) core_energies: Vec<f64>,
    /// Semicanonical energies of the external orbitals.
    pub(super) external_energies: Vec<f64>,
    /// The core-folded Hamiltonian of the active orbitals.
    pub(super) active: ActiveHamiltonian,
    /// The reference in the active space.
    pub(super) state: casci::Reference,
    /// The constant of the supplied Hamiltonian.
    pub(super) constant: f64,
    pub(super) integrals: Integrals,
    /// The generalised Fock matrix over all orbitals in frame order,
    /// symmetric, with its correlated-core and external blocks diagonal.
    pub(super) fock: Matrix<f64>,
}

/// `F^c` and the core energy, by the arithmetic of the Dyall operator.
fn fold(ctx: &Ctx, h: &ActiveHamiltonian, core: &[usize]) -> Result<(Matrix<f64>, f64)> {
    let n = h.one_body.rows();
    let g = &h.two_body;
    let eri = |p: usize, q: usize, r: usize, s: usize| g[((p * n + q) * n + r) * n + s];
    let mut energy = h.core_energy;
    for &i in core {
        ctx.check_cancelled()?;
        energy += 2.0 * h.one_body.get(i, i);
        for &j in core {
            energy = energy + 2.0 * eri(i, i, j, j) - eri(i, j, j, i);
        }
    }
    let mut effective = Matrix::square(n);
    for p in 0..n {
        ctx.check_cancelled()?;
        for q in 0..n {
            let mut value = h.one_body.get(p, q);
            for &i in core {
                value += 2.0 * eri(p, q, i, i) - eri(p, i, i, q);
            }
            effective.set(p, q, value);
        }
    }
    Ok((effective, energy))
}

/// Add the active electrons' mean field to `F^c`: the generalised Fock
/// matrix, by the arithmetic of the Dyall operator.
fn contract(
    ctx: &Ctx,
    effective: &mut Matrix<f64>,
    g: &[f64],
    active: &[usize],
    gamma: &Matrix<f64>,
) -> Result<()> {
    let n = effective.rows();
    let eri = |p: usize, q: usize, r: usize, s: usize| g[((p * n + q) * n + r) * n + s];
    for p in 0..n {
        ctx.check_cancelled()?;
        for q in 0..n {
            let mut value = effective.get(p, q);
            for (t, &a) in active.iter().enumerate() {
                for (u, &b) in active.iter().enumerate() {
                    value += gamma.get(t, u) * (eri(p, q, a, b) - 0.5 * eri(p, a, b, q));
                }
            }
            effective.set(p, q, value);
        }
    }
    Ok(())
}

/// The active block of the folded Hamiltonian.
fn extract(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    active: &[usize],
    effective: &Matrix<f64>,
    core_energy: f64,
) -> Result<ActiveHamiltonian> {
    let n = h.one_body.rows();
    let m = active.len();
    let mut one_body = Matrix::square(m);
    let mut two_body = vec![0.0; m.pow(4)];
    for (p, &a) in active.iter().enumerate() {
        ctx.check_cancelled()?;
        for (q, &b) in active.iter().enumerate() {
            one_body.set(p, q, effective.get(a, b));
            for (r, &c) in active.iter().enumerate() {
                for (s, &e) in active.iter().enumerate() {
                    two_body[((p * m + q) * m + r) * m + s] =
                        h.two_body[((a * n + b) * n + c) * n + e];
                }
            }
        }
    }
    Ok(ActiveHamiltonian {
        one_body,
        two_body,
        core_energy,
    })
}

/// Rotate one index of a four-index array: `out[.., new, ..] = Σ_old
/// matrix[old, new] · input[.., old, ..]`. Every output element is one
/// serial sum, so the result does not depend on the thread count.
fn rotate(
    ctx: &Ctx,
    input: &[f64],
    output: &mut [f64],
    dims: [usize; 4],
    axis: usize,
    matrix: &Matrix<f64>,
) -> Result<()> {
    let size = dims[axis];
    let stride: usize = dims[axis + 1..].iter().product();
    let fiber = |target: &mut [f64], source: &[f64], new: usize| {
        target.fill(0.0);
        for old in 0..size {
            let factor = matrix.get(old, new);
            if factor != 0.0 {
                let from = &source[old * stride..(old + 1) * stride];
                for (value, &x) in target.iter_mut().zip(from) {
                    *value += factor * x;
                }
            }
        }
    };
    if axis == 0 {
        return output
            .par_chunks_mut(stride)
            .enumerate()
            .try_for_each(|(new, target)| {
                ctx.check_cancelled()?;
                fiber(target, input, new);
                Ok(())
            });
    }
    let slab = input.len() / dims[0];
    let block = size * stride;
    output
        .par_chunks_mut(slab)
        .zip(input.par_chunks(slab))
        .try_for_each(|(out, source)| {
            ctx.check_cancelled()?;
            for (target, from) in out.chunks_mut(block).zip(source.chunks(block)) {
                for new in 0..size {
                    fiber(&mut target[new * stride..(new + 1) * stride], from, new);
                }
            }
            Ok(())
        })
}

/// Gather and rotate the retained two-electron integrals.
fn transform(
    ctx: &Ctx,
    h: &ActiveHamiltonian,
    space: &ActiveSpace,
    external: &[usize],
    layout: &Layout,
    rotation: &Matrix<f64>,
) -> Result<Vec<f64>> {
    let n = layout.orbitals;
    // Supplied indices of the two index sets, and the block of the rotation
    // that acts on each. Both blocks are square because the rotation never
    // mixes the spaces.
    let particles: Vec<usize> = space.active.iter().chain(external).copied().collect();
    let holes: Vec<usize> = space.core[layout.frozen..]
        .iter()
        .chain(&space.active)
        .copied()
        .collect();
    let (np, nq) = (particles.len(), holes.len());
    if np == 0 || nq == 0 {
        return Ok(Vec::new());
    }
    let block = |rows: &[usize], first: usize| {
        let mut out = Matrix::square(rows.len());
        for (old, &p) in rows.iter().enumerate() {
            for new in 0..rows.len() {
                out.set(old, new, rotation.get(p, first + new));
            }
        }
        out
    };
    let rotate_particles = block(&particles, layout.core);
    let rotate_holes = block(&holes, layout.frozen);
    let dims = [np, nq, np, nq];
    let mut first = vec![0.0; np * nq * np * nq];
    first
        .par_chunks_mut(nq * np * nq)
        .zip(particles.par_iter())
        .try_for_each(|(slab, &p)| -> Result<()> {
            ctx.check_cancelled()?;
            let mut at = 0;
            for &q in &holes {
                for &r in &particles {
                    let row = ((p * n + q) * n + r) * n;
                    for &s in &holes {
                        slab[at] = h.two_body[row + s];
                        at += 1;
                    }
                }
            }
            Ok(())
        })?;
    let mut second = vec![0.0; first.len()];
    rotate(ctx, &first, &mut second, dims, 3, &rotate_holes)?;
    rotate(ctx, &second, &mut first, dims, 2, &rotate_particles)?;
    rotate(ctx, &first, &mut second, dims, 1, &rotate_holes)?;
    rotate(ctx, &second, &mut first, dims, 0, &rotate_particles)?;
    if first.iter().any(|x| !x.is_finite()) {
        return Err(numeric(
            "corr/mrpt",
            "nonfinite integrals after the semicanonical rotation".into(),
        ));
    }
    Ok(first)
}

/// Solve the reference `root` names and rotate to semicanonical orbitals.
///
/// # Errors
/// The refusals of [`layout`] and of [`crate::casci`] for the integrals and
/// the reference; a numeric error when a Fock block does not come out
/// diagonal; cancellation.
pub(super) fn build(
    ctx: &Ctx,
    reference: &Reference<'_>,
    frozen: usize,
    root: casci::Root,
) -> Result<Problem> {
    ctx.check_cancelled()?;
    let h = reference.hamiltonian;
    let space = reference.space;
    let n = h.one_body.rows();
    let layout = layout(n, space, reference.sector, frozen)?;
    casci::validate(ctx, h)?;

    let (core_fock, core_energy) = fold(ctx, h, &space.core)?;
    let active = extract(ctx, h, &space.active, &core_fock, core_energy)?;
    let state = casci::solve(ctx, &active, reference.sector, root)?;
    let density = casci::one_particle_density(ctx, layout.active, reference.sector, &state)?;
    let gamma = density.alpha.axpy(1.0, &density.beta)?;
    let mut fock = core_fock.clone();
    contract(ctx, &mut fock, &h.two_body, &space.active, &gamma)?;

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

    let two_body = transform(ctx, h, space, &external, &layout, &rotation)?;
    let particles = layout.active + layout.external;
    let holes = layout.core - frozen + layout.active;
    if two_body.len() != (particles * holes).pow(2) && !two_body.is_empty() {
        return Err(internal("the retained integrals disagree with their count"));
    }
    ctx.check_cancelled()?;
    Ok(Problem {
        rotation,
        core_energies,
        external_energies,
        active,
        state,
        constant: h.core_energy,
        integrals: Integrals {
            core: layout.core - frozen,
            active: layout.active,
            particles,
            holes,
            two_body: Store::Array(two_body),
            core_fock,
            first_correlated: frozen,
            first_active: layout.core,
            first_external: layout.core + layout.active,
        },
        fock,
    })
}

/// `‖H_act Ψ − E Ψ‖` of the reference over its sector matrix, refused above
/// [`REFERENCE_TOLERANCE`].
///
/// This is `‖P_CAS H|0⟩ − E|0⟩‖`: inside the active space the Hamiltonian
/// is the folded active one plus the core's constant.
pub(super) fn residual(problem: &Problem, hamiltonian: &Matrix<f64>) -> Result<f64> {
    let state = &problem.state;
    // The folded core energy without the supplied constant, and the
    // electronic energy the same way: the scale the frame measures against.
    let constant = problem.active.core_energy - problem.constant;
    let electronic = state.active_energy + constant;
    let mut residual = 0.0_f64;
    let mut scale = electronic.abs();
    let mut applied = vec![0.0; state.coefficients.len()];
    for (j, &c) in state.coefficients.iter().enumerate() {
        if c != 0.0 {
            for (target, &element) in applied.iter_mut().zip(hamiltonian.column(j)) {
                *target += element * c;
            }
        }
    }
    for (&value, &c) in applied.iter().zip(&state.coefficients) {
        residual = residual.hypot(value - state.active_energy * c);
        scale = scale.max((value + constant * c).abs());
    }
    if !residual.is_finite() {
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
                 rotated Hamiltonian: residual {residual:.3e}"
            ),
        ));
    }
    Ok(residual)
}
