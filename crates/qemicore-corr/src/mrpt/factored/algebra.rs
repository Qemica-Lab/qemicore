//! Determinant algebra in the active space alone.
//!
//! Every vector the factored evaluation handles is the *active part* of a
//! function of the first-order space: for one fixed set of core holes and
//! external electrons, the amplitudes over a complete `(N_α', N_β')` sector
//! of the active orbitals. Such a vector is always an active-space operator
//! applied to the reference, so it lies in the span of a small family of
//! **primitives** — strings of ladder operators applied to the reference
//! determinant by determinant, with no density matrix in between.
//!
//! A [`Space`] is one family's span in an orthonormal basis:
//!
//! - when the family is smaller than its sector, the basis is the `Q` of a
//!   Householder factorisation `Φ = QR` of the primitives. Householder
//!   reflections give orthonormal columns whether or not the primitives are
//!   linearly independent, so no threshold decides what is kept and nothing
//!   is discarded;
//! - otherwise the basis is the sector's determinants themselves.
//!
//! In either case a vector `Σ_μ c_μ Φ_μ` is held as the explicit column
//! `T c`, its norm is a sum of squares and the active Hamiltonian acts on it
//! as a dense matrix — the same quantities the determinant frame takes over
//! the full determinant space, at the cost of the family's size instead of
//! the sector's.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg};
use rayon::prelude::*;

use super::super::frame::{SectorTable, determinants, dot, internal};
use super::intermediates;
use crate::{
    active::ActiveHamiltonian,
    casci::{self, Sector, ladder},
    sci,
};

/// Spin of an active spin orbital: 0 alpha, 1 beta.
pub(super) type Spin = usize;

/// One ladder operator on an active spin orbital.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Ladder {
    /// `2·orbital + spin`.
    pub(super) bit: usize,
    pub(super) create: bool,
}

impl Ladder {
    pub(super) fn create(orbital: usize, spin: Spin) -> Self {
        Self {
            bit: 2 * orbital + spin,
            create: true,
        }
    }

    pub(super) fn annihilate(orbital: usize, spin: Spin) -> Self {
        Self {
            bit: 2 * orbital + spin,
            create: false,
        }
    }
}

/// The sector a string leads to from `from`, when it exists over `orbitals`.
pub(super) fn reached(from: Sector, orbitals: usize, string: &[Ladder]) -> Option<Sector> {
    let mut counts = [from.alpha, from.beta];
    // Applied right to left.
    for op in string.iter().rev() {
        let count = &mut counts[op.bit % 2];
        *count = if op.create {
            *count + 1
        } else {
            count.checked_sub(1)?
        };
        if *count > orbitals {
            return None;
        }
    }
    // Intermediate overshoots of a creator followed by an annihilator are
    // caught above; the end point is what the caller indexes.
    Some(Sector {
        alpha: counts[0],
        beta: counts[1],
    })
}

/// A family of active operator strings: the primitives of one kind of block.
///
/// Orbital indices run over the `m` active orbitals; the position of a
/// string in its family is given with each variant and is what the
/// coefficient formulas of `factored/classes.rs` index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Family {
    /// The identity: one string, the reference itself.
    Identity,
    /// `a_{uσ}` at `u`.
    Annihilate(Spin),
    /// `a†_{tσ}` at `t`.
    Create(Spin),
    /// `a_{vσ₂} a_{uσ₁}` at `u·m + v`.
    AnnihilatePair(Spin, Spin),
    /// `a†_{tσ₁} a†_{uσ₂}` at `t·m + u`.
    CreatePair(Spin, Spin),
    /// The identity at 0 and `a†_{tτ} a_{uτ}` at `1 + (τ·m + t)·m + u`.
    Single,
    /// `a†_{tσ₁} a_{uσ₂}` at `t·m + u`, with `σ₁ ≠ σ₂`.
    Flip(Spin, Spin),
    /// `a_{uσ}` at `u` and `a†_{tτ} a_{vτ} a_{uσ}` at
    /// `m + ((τ·m + t)·m + v)·m + u`.
    AnnihilateDressed(Spin),
    /// `a†_{tσ}` at `t` and `a†_{tσ} a†_{uτ} a_{vτ}` at
    /// `m + ((τ·m + t)·m + u)·m + v`.
    CreateDressed(Spin),
}

impl Family {
    /// Strings in the family over `m` active orbitals.
    pub(super) fn count(self, m: usize) -> usize {
        match self {
            Self::Identity => 1,
            Self::Annihilate(_) | Self::Create(_) => m,
            Self::AnnihilatePair(..) | Self::CreatePair(..) | Self::Flip(..) => m * m,
            Self::Single => 1 + 2 * m * m,
            Self::AnnihilateDressed(_) | Self::CreateDressed(_) => m + 2 * m * m * m,
        }
    }

    /// The sector the family's strings lead to, when it exists.
    pub(super) fn target(self, from: Sector, m: usize) -> Option<Sector> {
        let probe: Vec<Ladder> = match self {
            Self::Identity | Self::Single => Vec::new(),
            Self::Annihilate(spin) | Self::AnnihilateDressed(spin) => {
                vec![Ladder::annihilate(0, spin)]
            }
            Self::Create(spin) | Self::CreateDressed(spin) => vec![Ladder::create(0, spin)],
            Self::AnnihilatePair(first, second) => {
                vec![Ladder::annihilate(0, second), Ladder::annihilate(0, first)]
            }
            Self::CreatePair(first, second) => {
                vec![Ladder::create(0, first), Ladder::create(0, second)]
            }
            Self::Flip(up, down) => vec![Ladder::create(0, up), Ladder::annihilate(0, down)],
        };
        reached(from, m, &probe)
    }

    /// Every string of the family, in position order; each string is in
    /// operator order, leftmost first.
    pub(super) fn strings(self, m: usize) -> Vec<Vec<Ladder>> {
        let mut out = Vec::with_capacity(self.count(m));
        match self {
            Self::Identity => out.push(Vec::new()),
            Self::Annihilate(spin) => {
                out.extend((0..m).map(|u| vec![Ladder::annihilate(u, spin)]));
            }
            Self::Create(spin) => out.extend((0..m).map(|t| vec![Ladder::create(t, spin)])),
            Self::AnnihilatePair(first, second) => {
                for u in 0..m {
                    for v in 0..m {
                        out.push(vec![
                            Ladder::annihilate(v, second),
                            Ladder::annihilate(u, first),
                        ]);
                    }
                }
            }
            Self::CreatePair(first, second) => {
                for t in 0..m {
                    for u in 0..m {
                        out.push(vec![Ladder::create(t, first), Ladder::create(u, second)]);
                    }
                }
            }
            Self::Single => {
                out.push(Vec::new());
                for spin in 0..2 {
                    for t in 0..m {
                        for u in 0..m {
                            out.push(vec![Ladder::create(t, spin), Ladder::annihilate(u, spin)]);
                        }
                    }
                }
            }
            Self::Flip(up, down) => {
                for t in 0..m {
                    for u in 0..m {
                        out.push(vec![Ladder::create(t, up), Ladder::annihilate(u, down)]);
                    }
                }
            }
            Self::AnnihilateDressed(spin) => {
                out.extend((0..m).map(|u| vec![Ladder::annihilate(u, spin)]));
                for other in 0..2 {
                    for t in 0..m {
                        for v in 0..m {
                            for u in 0..m {
                                out.push(vec![
                                    Ladder::create(t, other),
                                    Ladder::annihilate(v, other),
                                    Ladder::annihilate(u, spin),
                                ]);
                            }
                        }
                    }
                }
            }
            Self::CreateDressed(spin) => {
                out.extend((0..m).map(|t| vec![Ladder::create(t, spin)]));
                for other in 0..2 {
                    for t in 0..m {
                        for u in 0..m {
                            for v in 0..m {
                                out.push(vec![
                                    Ladder::create(t, spin),
                                    Ladder::create(u, other),
                                    Ladder::annihilate(v, other),
                                ]);
                            }
                        }
                    }
                }
            }
        }
        out
    }
}

/// The active space with its reference and the sectors perturbers run over.
#[derive(Debug)]
pub(super) struct Active {
    pub(super) orbitals: usize,
    /// The reference sector.
    pub(super) sector: Sector,
    pub(super) sectors: Vec<SectorTable>,
    /// Position of the reference sector in `sectors`.
    pub(super) reference: usize,
    /// The reference over its sector's determinants.
    pub(super) state: Vec<f64>,
    /// Eigenvalue of the active Hamiltonian for the reference.
    pub(super) energy: f64,
    /// Eigenvalues and eigenvectors of each sector's Hamiltonian; empty
    /// unless the uncontracted energy was requested.
    pub(super) spectra: Vec<(Vec<f64>, Matrix<f64>)>,
}

impl Active {
    /// Build the sector tables and, on request, their eigendecompositions.
    ///
    /// # Errors
    /// The refusals of [`sci::hamiltonian_matrix`] and of the eigensolver;
    /// an internal error when the reference is not over its own sector.
    pub(super) fn build(
        ctx: &Ctx,
        hamiltonian: &ActiveHamiltonian,
        state: &casci::Reference,
        sector: Sector,
        sectors: &[(Sector, usize)],
        spectra: bool,
    ) -> Result<Self> {
        let orbitals = hamiltonian.one_body.rows();
        let mut tables = Vec::with_capacity(sectors.len());
        for &(sector, dimension) in sectors {
            ctx.check_cancelled()?;
            let determinants = determinants(orbitals, sector);
            if determinants.len() != dimension {
                return Err(internal("a sector disagrees with its dimension"));
            }
            let hamiltonian = if orbitals == 0 {
                Matrix::square(1)
            } else {
                sci::hamiltonian_matrix(ctx, hamiltonian, sector, &determinants)?
            };
            tables.push(SectorTable {
                sector,
                determinants,
                hamiltonian,
            });
        }
        let reference = tables
            .iter()
            .position(|table| table.sector == sector)
            .ok_or_else(|| internal("the reference sector is not tabulated"))?;
        if tables[reference].determinants != state.determinants {
            return Err(internal("the reference is not over its sector"));
        }
        let mut decomposed = Vec::new();
        if spectra {
            for table in &tables {
                ctx.check_cancelled()?;
                decomposed.push(linalg::eigh(ctx, &table.hamiltonian)?);
            }
        }
        Ok(Self {
            orbitals,
            sector,
            sectors: tables,
            reference,
            state: state.coefficients.clone(),
            energy: state.active_energy,
            spectra: decomposed,
        })
    }

    /// `out += string|reference⟩` over the determinants of sector `target`.
    ///
    /// # Errors
    /// An internal error when the string leaves the target sector.
    pub(super) fn apply(&self, string: &[Ladder], target: usize, out: &mut [f64]) -> Result<()> {
        let table = &self.sectors[target];
        let source = &self.sectors[self.reference].determinants;
        'determinant: for (&determinant, &amplitude) in source.iter().zip(&self.state) {
            if amplitude == 0.0 {
                continue;
            }
            let mut state = determinant;
            let mut value = amplitude;
            for op in string.iter().rev() {
                let Some((next, sign)) = ladder(state, op.bit, op.create) else {
                    continue 'determinant;
                };
                state = next;
                value *= sign;
            }
            let at = table
                .position(state)
                .ok_or_else(|| internal("an active operator left its sector"))?;
            out[at] += value;
        }
        Ok(())
    }
}

/// Householder factorisation of the `rows × count` column-major array
/// `columns` (`count < rows`): `Q` with orthonormal columns and the upper
/// triangular `R`, both column-major, with `columns = Q R`.
///
/// A column that is already zero below the diagonal gets no reflector, so
/// a linearly dependent family costs nothing and needs no threshold.
fn factorise(
    ctx: &Ctx,
    rows: usize,
    count: usize,
    mut columns: Vec<f64>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut triangle = vec![0.0; count * count];
    let mut reflected = vec![false; count];
    for j in 0..count {
        ctx.check_cancelled()?;
        let (head, tail) = columns.split_at_mut((j + 1) * rows);
        let pivot = &mut head[j * rows..];
        triangle[j * count..j * count + j].copy_from_slice(&pivot[..j]);
        let below = &mut pivot[j..];
        let norm = dot(below, below).sqrt();
        if norm == 0.0 {
            continue;
        }
        let diagonal = if below[0] > 0.0 { -norm } else { norm };
        below[0] -= diagonal;
        let scale = dot(below, below).sqrt().recip();
        for value in below.iter_mut() {
            *value *= scale;
        }
        triangle[j * count + j] = diagonal;
        reflected[j] = true;
        let reflector = &pivot[j..];
        for column in tail.chunks_mut(rows) {
            let factor = 2.0 * dot(reflector, &column[j..]);
            for (value, &w) in column[j..].iter_mut().zip(reflector) {
                *value -= factor * w;
            }
        }
    }
    let mut basis = vec![0.0; rows * count];
    for (c, column) in basis.chunks_mut(rows).enumerate() {
        ctx.check_cancelled()?;
        column[c] = 1.0;
        for j in (0..=c).rev() {
            if reflected[j] {
                let reflector = &columns[j * rows + j..(j + 1) * rows];
                let factor = 2.0 * dot(reflector, &column[j..]);
                for (value, &w) in column[j..].iter_mut().zip(reflector) {
                    *value -= factor * w;
                }
            }
        }
    }
    Ok((basis, triangle))
}

/// What a [`Space`] is expressed in.
#[derive(Debug)]
enum Basis {
    /// The sector's determinants.
    Determinants,
    /// Orthonormal combinations of the primitives.
    Compressed {
        /// `Q`, `dimension × rank`, column-major.
        vectors: Vec<f64>,
        /// `Qᵀ (H − E) Q`.
        excitation: Matrix<f64>,
        /// `Vᵀ Q` with `V` the sector's eigenvectors, `dimension × rank`;
        /// empty unless the sector was decomposed.
        resolved: Vec<f64>,
    },
    /// Orthonormal combinations of the primitives that are not held as
    /// vectors: only the operator among them (`factored/intermediates.rs`).
    Contracted {
        /// `Qᵀ (H − E) Q`.
        excitation: Matrix<f64>,
    },
}

/// The span of one family of primitives, in an orthonormal basis.
#[derive(Debug)]
pub(super) struct Space {
    /// Index of the sector in [`Active::sectors`].
    pub(super) sector: usize,
    /// Strings in the family.
    pub(super) primitives: usize,
    /// Dimension of the orthonormal basis.
    pub(super) rank: usize,
    /// Each primitive in the basis: `rank × primitives`, column-major.
    map: Vec<f64>,
    basis: Basis,
}

/// Whether a family of `primitives` strings over a sector of `dimension`
/// determinants is held in a compressed basis, and that basis's dimension.
pub(super) fn rank(primitives: usize, dimension: usize) -> usize {
    primitives.min(dimension)
}

impl Space {
    /// Apply every string of `family` to the reference and orthonormalise.
    ///
    /// # Errors
    /// Cancellation, and an internal error when a string leaves the sector.
    pub(super) fn build(ctx: &Ctx, active: &Active, family: Family, sector: usize) -> Result<Self> {
        let table = &active.sectors[sector];
        let dimension = table.dimension();
        let strings = family.strings(active.orbitals);
        let primitives = strings.len();
        let mut columns = vec![0.0; dimension * primitives];
        columns
            .par_chunks_mut(dimension.max(1))
            .zip(strings.par_iter())
            .try_for_each(|(column, string)| {
                ctx.check_cancelled()?;
                active.apply(string, sector, column)
            })?;
        if primitives >= dimension {
            return Ok(Self {
                sector,
                primitives,
                rank: dimension,
                map: columns,
                basis: Basis::Determinants,
            });
        }
        let (vectors, map) = factorise(ctx, dimension, primitives, columns)?;
        let rank = primitives;
        // `Qᵀ (H − E) Q`, one column per worker, each a serial sum.
        let mut elements = vec![0.0; rank * rank];
        elements
            .par_chunks_mut(rank)
            .zip(vectors.par_chunks(dimension))
            .try_for_each(|(column, vector)| -> Result<()> {
                ctx.check_cancelled()?;
                let mut image: Vec<f64> = vector.iter().map(|x| -active.energy * x).collect();
                table.apply(vector, &mut image);
                for (value, bra) in column.iter_mut().zip(vectors.chunks(dimension)) {
                    *value = dot(bra, &image);
                }
                Ok(())
            })?;
        let mut excitation = Matrix::from_col_major(rank, rank, elements)?;
        for j in 0..rank {
            for k in 0..j {
                let mean = 0.5 * (excitation.get(j, k) + excitation.get(k, j));
                excitation.set(j, k, mean);
                excitation.set(k, j, mean);
            }
        }
        let mut resolved = Vec::new();
        if let Some((_, eigenvectors)) = active.spectra.get(sector) {
            resolved = vec![0.0; dimension * rank];
            resolved
                .par_chunks_mut(dimension)
                .zip(vectors.par_chunks(dimension))
                .try_for_each(|(column, vector)| -> Result<()> {
                    ctx.check_cancelled()?;
                    for (k, value) in column.iter_mut().enumerate() {
                        *value = dot(eigenvectors.column(k), vector);
                    }
                    Ok(())
                })?;
        }
        Ok(Self {
            sector,
            primitives,
            rank,
            map,
            basis: Basis::Compressed {
                vectors,
                excitation,
                resolved,
            },
        })
    }

    /// A dressed family held as its overlap and Hamiltonian matrices
    /// alone, contracted from vectors of the reference's sector
    /// (`factored/intermediates.rs`), in a basis of `rank` directions. Such
    /// a space combines and excites; it has no vectors to project on,
    /// expand in or resolve.
    ///
    /// # Errors
    /// As [`intermediates::build`].
    pub(super) fn build_contracted(
        ctx: &Ctx,
        active: &Active,
        integrals: &ActiveHamiltonian,
        family: Family,
        sector: usize,
        rank: usize,
    ) -> Result<Self> {
        let found = intermediates::build(ctx, active, integrals, family, sector, rank)?;
        Ok(Self {
            sector,
            primitives: family.count(active.orbitals),
            rank,
            map: found.map,
            basis: Basis::Contracted {
                excitation: found.excitation,
            },
        })
    }

    /// `out = Σ_μ coefficients_μ Φ_μ` in the basis.
    pub(super) fn combine(&self, coefficients: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        if self.rank == 0 {
            return;
        }
        for (&coefficient, column) in coefficients.iter().zip(self.map.chunks(self.rank)) {
            if coefficient != 0.0 {
                for (value, &x) in out.iter_mut().zip(column) {
                    *value += coefficient * x;
                }
            }
        }
    }

    /// `out += factor · Qᵀ vector` for a vector over the sector's
    /// determinants, and the squared norm of what the basis does not hold.
    pub(super) fn project(&self, vector: &[f64], factor: f64, out: &mut [f64]) -> f64 {
        match &self.basis {
            Basis::Determinants => {
                for (value, &x) in out.iter_mut().zip(vector) {
                    *value += factor * x;
                }
                0.0
            }
            Basis::Compressed { vectors, .. } => {
                let mut held = 0.0;
                for (value, column) in out.iter_mut().zip(vectors.chunks(vector.len())) {
                    let component = dot(column, vector);
                    held += component * component;
                    *value += factor * component;
                }
                (dot(vector, vector) - held).max(0.0)
            }
            // No vectors: nothing of `vector` is held.
            Basis::Contracted { .. } => dot(vector, vector),
        }
    }

    /// `out = Q x`: the vector with coordinates `x` in the basis, over the
    /// sector's determinants.
    pub(super) fn expand(&self, x: &[f64], out: &mut [f64]) {
        match &self.basis {
            Basis::Determinants => out.copy_from_slice(x),
            Basis::Compressed { vectors, .. } => {
                out.fill(0.0);
                for (&component, column) in x.iter().zip(vectors.chunks(out.len())) {
                    if component != 0.0 {
                        for (value, &q) in out.iter_mut().zip(column) {
                            *value += component * q;
                        }
                    }
                }
            }
            Basis::Contracted { .. } => out.fill(0.0),
        }
    }

    /// `out += (H − E) x` in the basis.
    pub(super) fn excite(&self, active: &Active, x: &[f64], out: &mut [f64]) {
        match &self.basis {
            Basis::Determinants => {
                for (value, &component) in out.iter_mut().zip(x) {
                    *value -= active.energy * component;
                }
                active.sectors[self.sector].apply(x, out);
            }
            Basis::Compressed { excitation, .. } | Basis::Contracted { excitation } => {
                for (j, &component) in x.iter().enumerate() {
                    if component != 0.0 {
                        for (value, &element) in out.iter_mut().zip(excitation.column(j)) {
                            *value += element * component;
                        }
                    }
                }
            }
        }
    }

    /// Components of `x` on the eigenvectors of the sector's Hamiltonian.
    /// The sector must have been decomposed.
    pub(super) fn resolve(&self, active: &Active, x: &[f64], out: &mut [f64]) {
        match &self.basis {
            Basis::Determinants => {
                let eigenvectors = &active.spectra[self.sector].1;
                for (k, value) in out.iter_mut().enumerate() {
                    *value = dot(eigenvectors.column(k), x);
                }
            }
            Basis::Compressed { resolved, .. } => {
                out.fill(0.0);
                for (&component, column) in x.iter().zip(resolved.chunks(out.len())) {
                    if component != 0.0 {
                        for (value, &element) in out.iter_mut().zip(column) {
                            *value += element * component;
                        }
                    }
                }
            }
            Basis::Contracted { .. } => out.fill(0.0),
        }
    }
}
