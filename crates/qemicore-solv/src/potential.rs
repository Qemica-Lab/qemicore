//! Electrostatic-potential integrals at arbitrary points, through the engine.
//!
//! Both environment models need `A_k,μν = ⟨μ| 1/|r − r_k| |ν⟩` at points that
//! are not nuclei: surface elements for the continuum, external charges for
//! the embedding. `qemicore-ints` exposes that integral contracted with a
//! density (`qemicore_ints::esp::electron_potential`) but not as a matrix, and
//! a Fock contribution needs the matrix.
//!
//! # How the matrix is obtained without a private kernel
//!
//! The engine's documented nuclear-attraction operator is
//! `⟨μ| Σ_A −Z_A/|r − R_A| |ν⟩` over the atoms of the molecule it is handed.
//! Handing it a *probe* — a single hydrogen nucleus at `r_k`, with the real
//! basis — therefore returns `−A_k` exactly, by the engine's validated
//! general-angular-momentum path and with its normalisation and ordering.
//! Nothing here re-implements an integral, and whatever engine the SCF runs
//! on evaluates the energy's integrals. The price is one engine call per
//! point. The batched native integrals of `qemicore_ints::site_potential`
//! serve the derivatives and the Gaussian charges, which no engine call
//! reaches.
//!
//! # Storage and determinism
//!
//! [`PointPotentials`] keeps the packed lower triangle of every `A_k`:
//! `K · n(n+1)/2` numbers, reserved against the context's memory budget for
//! as long as the table lives. The points are evaluated in parallel, each
//! writing its own row, so the table is the same bits at any thread count.
//! The contractions that read it are shared over the pool by output — a
//! point's potential, a stretch of the matrix's triangle — and each output's
//! sum runs in index order on one thread, so they are too.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_ints::{Derivative, IntegralEngine, OneElectronOperator};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

/// A memory reservation that owns its context, so the structure holding it
/// carries no lifetime and can outlive the call that built it.
pub(crate) struct Held {
    ctx: Ctx,
    bytes: u64,
}

impl Held {
    /// Reserve `bytes` against `ctx`'s budget until the value is dropped.
    /// Reservations below [`MemoryBudget::THRESHOLD`] are not accounted, as
    /// everywhere else in the workspace.
    pub(crate) fn new(ctx: &Ctx, bytes: u64) -> Result<Self> {
        let charged = if bytes >= MemoryBudget::THRESHOLD {
            ctx.memory().reserve(bytes)?;
            bytes
        } else {
            0
        };
        Ok(Self {
            ctx: ctx.clone(),
            bytes: charged,
        })
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.ctx.memory().release(self.bytes);
        }
    }
}

impl std::fmt::Debug for Held {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The context has no `Debug` of its own; its scope names it.
        f.debug_struct("Held")
            .field("scope", &self.ctx.scope())
            .field("bytes", &self.bytes)
            .finish()
    }
}

/// Bytes of `count` values of eight bytes each, refusing overflow.
pub(crate) fn bytes_of(count: usize, per: usize) -> Result<u64> {
    count
        .checked_mul(per)
        .and_then(|n| n.checked_mul(8))
        .filter(|&n| isize::try_from(n).is_ok())
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| QError::Numeric {
            operation: "solv::potential".into(),
            message: "the table's byte count overflows the address space".into(),
        })
}

/// One hydrogen nucleus at `point`: the unit positive probe charge.
fn probe(point: [f64; 3]) -> Result<Molecule> {
    Molecule::new(
        vec![Atom::new("H", Point::bohr(point[0], point[1], point[2]))?],
        0,
        2,
    )
}

/// `A_μν = ⟨μ| 1/|r − point| |ν⟩`, positive, in Hartree per unit charge.
pub(crate) fn point_matrix(
    ctx: &Ctx,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    point: [f64; 3],
) -> Result<Matrix<f64>> {
    let attraction = engine.one_electron(
        ctx,
        &probe(point)?,
        basis,
        OneElectronOperator::NuclearAttraction,
        Derivative::Value,
    )?;
    let n = basis.n_functions();
    if attraction.rows() != n || attraction.cols() != n || !attraction.all_finite() {
        return Err(QError::Numeric {
            operation: "solv::potential".into(),
            message: format!(
                "the engine returned a malformed or non-finite potential matrix at \
                 ({}, {}, {})",
                point[0], point[1], point[2]
            ),
        });
    }
    Ok(attraction)
}

/// The packed lower triangles of `A_k` for a list of points.
#[derive(Debug)]
pub(crate) struct PointPotentials {
    nbf: usize,
    pairs: usize,
    points: usize,
    data: Vec<f64>,
    _held: Held,
}

impl PointPotentials {
    /// Bytes [`Self::build`] reserves for `points` points in a basis of
    /// `nbf` functions.
    pub(crate) fn table_bytes(nbf: usize, points: usize) -> Result<u64> {
        let pairs = nbf
            .checked_mul(nbf + 1)
            .map(|n| n / 2)
            .ok_or_else(|| QError::Numeric {
                operation: "solv::potential".into(),
                message: "the basis pair count overflows".into(),
            })?;
        bytes_of(points, pairs)
    }

    /// Evaluate and store `A_k` at every point.
    ///
    /// # Errors
    /// Returns [`QError::MemoryExceeded`] before any integral is evaluated if
    /// the table does not fit the budget, [`QError::Cancelled`] on
    /// cancellation, and whatever the engine refuses.
    pub(crate) fn build(
        ctx: &Ctx,
        basis: &BasisSet,
        engine: &dyn IntegralEngine,
        points: &[[f64; 3]],
    ) -> Result<Self> {
        let nbf = basis.n_functions();
        let pairs = nbf * (nbf + 1) / 2;
        let held = Held::new(ctx, Self::table_bytes(nbf, points.len())?)?;
        let mut data = vec![0.0; points.len() * pairs];
        if pairs > 0 {
            data.par_chunks_mut(pairs)
                .zip(points.par_iter())
                .try_for_each(|(row, point)| -> Result<()> {
                    ctx.check_cancelled()?;
                    let attraction = point_matrix(ctx, basis, engine, *point)?;
                    let mut slot = 0;
                    for i in 0..nbf {
                        for j in 0..=i {
                            // The probe carries +1, so the engine's attraction
                            // is −A.
                            row[slot] = -attraction.get(i, j);
                            slot += 1;
                        }
                    }
                    Ok(())
                })?;
        }
        Ok(Self {
            nbf,
            pairs,
            points: points.len(),
            data,
            _held: held,
        })
    }

    /// `Σ_μν P_μν A_k,μν` for every point: the magnitude of the electrons'
    /// potential there, positive for a positive density.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] if `density` is not `nbf × nbf`.
    pub(crate) fn contract_density(&self, density: &Matrix<f64>) -> Result<Vec<f64>> {
        let n = self.nbf;
        if density.rows() != n || density.cols() != n {
            return Err(QError::Numeric {
                operation: "solv::potential".into(),
                message: format!(
                    "the density is {}x{}, not {n}x{n}",
                    density.rows(),
                    density.cols()
                ),
            });
        }
        // Fold the two off-diagonal entries of the density into one packed
        // weight, so each point is a single dot product over the triangle.
        let mut packed = Vec::with_capacity(self.pairs);
        for i in 0..n {
            for j in 0..i {
                packed.push(density.get(i, j) + density.get(j, i));
            }
            packed.push(density.get(i, i));
        }
        let mut out = Vec::with_capacity(self.points);
        if self.pairs == 0 {
            out.resize(self.points, 0.0);
            return Ok(out);
        }
        // A point a task: each sum is its own, in the triangle's order.
        self.data
            .par_chunks_exact(self.pairs)
            .map(|row| {
                let mut sum = 0.0;
                for (a, p) in row.iter().zip(&packed) {
                    sum += a * p;
                }
                sum
            })
            .collect_into_vec(&mut out);
        Ok(out)
    }

    /// `Σ_k w_k A_k` as a full symmetric matrix.
    pub(crate) fn contract_weights(&self, weights: &[f64]) -> Matrix<f64> {
        debug_assert_eq!(weights.len(), self.points);
        let mut packed = vec![0.0; self.pairs];
        if self.pairs > 0 {
            // A stretch of the triangle a task, each entry taking the points
            // in order: the sums the one-thread sweep over the points forms.
            packed
                .par_chunks_mut(WEIGHTED_STRETCH)
                .enumerate()
                .for_each(|(index, stretch)| {
                    let start = index * WEIGHTED_STRETCH;
                    for (row, weight) in self.data.chunks_exact(self.pairs).zip(weights) {
                        let values = &row[start..start + stretch.len()];
                        for (sum, a) in stretch.iter_mut().zip(values) {
                            *sum += weight * a;
                        }
                    }
                });
        }
        let n = self.nbf;
        let mut out = Matrix::zeros(n, n);
        let mut slot = 0;
        for i in 0..n {
            for j in 0..=i {
                out.set(i, j, packed[slot]);
                out.set(j, i, packed[slot]);
                slot += 1;
            }
        }
        out
    }
}

/// Whether a continuum keeps the potential integrals of its surface
/// elements or evaluates them at each use.
///
/// The table is `K · n(n+1)/2` numbers for `K` elements and `n` functions,
/// and it is what a reaction field's memory grows by: 0.46 GB for caffeine in
/// def2-SVP (1877 elements, 246 functions), 27 GB for four of them. Without
/// it the two contractions an SCF iteration makes — the electrons' potential
/// at the elements and the surface charges' potential as a matrix — are each
/// one pass of [`qemicore_ints::site_potential`] over the elements, which
/// hold nothing between iterations.
///
/// The two are the same integrals summed in different orders, so their
/// results agree to rounding and not to the bit: the choice is a request's
/// to make and to record, never the budget's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PotentialStorage {
    /// One table, built before the first iteration.
    #[default]
    Stored,
    /// No table: the integrals are evaluated in each contraction.
    Direct,
}

/// The elements and the basis of an unstored set of potential integrals.
pub(crate) struct DirectPotentials {
    ctx: Ctx,
    basis: BasisSet,
    points: Vec<[f64; 3]>,
}

impl std::fmt::Debug for DirectPotentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectPotentials")
            .field("scope", &self.ctx.scope())
            .field("functions", &self.basis.n_functions())
            .field("points", &self.points.len())
            .finish()
    }
}

/// `A_k` at a continuum's elements, stored or not ([`PotentialStorage`]).
#[derive(Debug)]
pub(crate) enum Potentials {
    Stored(PointPotentials),
    Direct(DirectPotentials),
}

impl Potentials {
    /// Bytes [`Self::build`] holds, or checks the budget for at each use.
    pub(crate) fn bytes(storage: PotentialStorage, basis: &BasisSet, points: usize) -> Result<u64> {
        match storage {
            PotentialStorage::Stored => PointPotentials::table_bytes(basis.n_functions(), points),
            PotentialStorage::Direct => {
                qemicore_ints::site_potential::workspace_bytes(basis, points, 0)
            }
        }
    }

    /// The table of [`PointPotentials::build`], or the record of what to
    /// evaluate in its place.
    ///
    /// # Errors
    /// As [`PointPotentials::build`] when stored; none otherwise.
    pub(crate) fn build(
        ctx: &Ctx,
        basis: &BasisSet,
        engine: &dyn IntegralEngine,
        points: &[[f64; 3]],
        storage: PotentialStorage,
    ) -> Result<Self> {
        Ok(match storage {
            PotentialStorage::Stored => {
                Self::Stored(PointPotentials::build(ctx, basis, engine, points)?)
            }
            PotentialStorage::Direct => Self::Direct(DirectPotentials {
                ctx: ctx.clone(),
                basis: basis.clone(),
                points: points.to_vec(),
            }),
        })
    }

    /// `Σ_μν P_μν A_k,μν` for every point.
    ///
    /// # Errors
    /// As [`PointPotentials::contract_density`], or
    /// [`qemicore_ints::site_potential::potentials`] when unstored.
    pub(crate) fn contract_density(&self, density: &Matrix<f64>) -> Result<Vec<f64>> {
        match self {
            Self::Stored(table) => table.contract_density(density),
            Self::Direct(direct) => qemicore_ints::site_potential::potentials(
                &direct.ctx,
                &direct.basis,
                density,
                &direct.points,
                qemicore_ints::site_potential::Kernel::Point,
            ),
        }
    }

    /// `Σ_k w_k A_k` as a full symmetric matrix.
    ///
    /// # Errors
    /// None when stored; as
    /// [`qemicore_ints::site_potential::weighted_matrix`] otherwise.
    pub(crate) fn contract_weights(&self, weights: &[f64]) -> Result<Matrix<f64>> {
        match self {
            Self::Stored(table) => Ok(table.contract_weights(weights)),
            Self::Direct(direct) => qemicore_ints::site_potential::weighted_matrix(
                &direct.ctx,
                &direct.basis,
                &direct.points,
                qemicore_ints::site_potential::Kernel::Point,
                weights,
            ),
        }
    }
}

/// Entries of the packed triangle one task of
/// [`PointPotentials::contract_weights`] sums: a performance constant, since
/// every entry's sum is its own.
const WEIGHTED_STRETCH: usize = 1024;

/// Points evaluated per parallel batch by [`accumulate`].
///
/// Bounds the matrices alive at once to `BATCH · n²` numbers; the fold over a
/// batch is serial and in index order, so the batch size changes memory and
/// never the answer.
const BATCH: usize = 64;

/// `Σ_k w_k A_k` without storing the individual matrices.
///
/// # Errors
/// As [`PointPotentials::build`].
pub(crate) fn accumulate(
    ctx: &Ctx,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    points: &[[f64; 3]],
    weights: &[f64],
) -> Result<Matrix<f64>> {
    debug_assert_eq!(points.len(), weights.len());
    let n = basis.n_functions();
    let _held = Held::new(ctx, bytes_of(BATCH.min(points.len()) + 1, n * n)?)?;
    let mut out = Matrix::zeros(n, n);
    for (batch, batch_weights) in points.chunks(BATCH).zip(weights.chunks(BATCH)) {
        ctx.check_cancelled()?;
        let matrices: Vec<Matrix<f64>> = batch
            .par_iter()
            .map(|point| point_matrix(ctx, basis, engine, *point))
            .collect::<Result<_>>()?;
        for (matrix, weight) in matrices.iter().zip(batch_weights) {
            // The engine's attraction is −A for the unit probe.
            out = out.axpy(-*weight, matrix)?;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_ints::MdEngine;

    fn water() -> (Molecule, BasisSet) {
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.2217)).unwrap(),
                Atom::new("H", Point::bohr(0.0, 1.4309, -0.8867)).unwrap(),
                Atom::new("H", Point::bohr(0.0, -1.4309, -0.8867)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap();
        let basis = BasisSet::build("sto-3g", &mol).unwrap();
        (mol, basis)
    }

    fn density(n: usize) -> Matrix<f64> {
        let mut p = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let value = 0.2 + 0.07 * ((i * 5 + j * 3) % 11) as f64;
                p.set(i, j, value);
                p.set(j, i, value);
            }
        }
        p
    }

    /// The table's contraction against the engine's own density-contracted
    /// potential, which reaches the integral by a different loop (points
    /// inside shell pairs, Hermite tables shared across points) and never
    /// forms a matrix.
    #[test]
    fn the_table_agrees_with_the_engines_contracted_potential() {
        let (_, basis) = water();
        let ctx = Ctx::new();
        let points = [[3.1, 0.2, -0.4], [-2.0, 2.5, 1.0], [0.3, -0.1, 4.2]];
        let table = PointPotentials::build(&ctx, &basis, &MdEngine::new(), &points).unwrap();
        let p = density(basis.n_functions());
        let got = table.contract_density(&p).unwrap();
        let want = qemicore_ints::esp::electron_potential(&ctx, &basis, &p, &points).unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-12, "{g} against {w}");
        }
    }

    /// `Tr(P Σ_k w_k A_k) = Σ_k w_k V_k`: the two contractions are transposes
    /// of one another, and the unstored accumulation is the stored one.
    #[test]
    fn the_two_contractions_are_adjoint_and_the_unstored_sum_matches() {
        let (_, basis) = water();
        let ctx = Ctx::new();
        let engine = MdEngine::new();
        let points = [[3.1, 0.2, -0.4], [-2.0, 2.5, 1.0], [0.3, -0.1, 4.2]];
        let weights = [0.7, -1.3, 0.25];
        let table = PointPotentials::build(&ctx, &basis, &engine, &points).unwrap();
        let p = density(basis.n_functions());
        let folded = table.contract_weights(&weights);
        let lhs = qemicore_scf::driver::trace_product(&p, &folded);
        let rhs: f64 = table
            .contract_density(&p)
            .unwrap()
            .iter()
            .zip(&weights)
            .map(|(v, w)| v * w)
            .sum();
        assert!((lhs - rhs).abs() < 1e-12);
        let unstored = accumulate(&ctx, &basis, &engine, &points, &weights).unwrap();
        assert!(unstored.axpy(-1.0, &folded).unwrap().max_abs() < 1e-13);
    }

    #[test]
    fn the_table_is_admitted_against_the_budget_and_released() {
        let (_, basis) = water();
        let n = basis.n_functions();
        let points = vec![[4.0, 0.0, 0.0]; 6000];
        let bytes = PointPotentials::table_bytes(n, points.len()).unwrap();
        assert!(bytes >= MemoryBudget::THRESHOLD);
        let short = Ctx::new().with_memory_limit(bytes - 1);
        let error = PointPotentials::build(&short, &basis, &MdEngine::new(), &points).unwrap_err();
        assert_eq!(error.code(), "MEM_EXCEEDED");
        assert_eq!(short.memory().used(), 0);

        let held = Held::new(&short, MemoryBudget::THRESHOLD).unwrap();
        assert_eq!(short.memory().used(), MemoryBudget::THRESHOLD);
        drop(held);
        assert_eq!(short.memory().used(), 0);
    }

    #[test]
    fn a_misshapen_density_is_refused() {
        let (_, basis) = water();
        let table =
            PointPotentials::build(&Ctx::new(), &basis, &MdEngine::new(), &[[3.0, 0.0, 0.0]])
                .unwrap();
        let error = table.contract_density(&Matrix::zeros(2, 2)).unwrap_err();
        assert_eq!(error.code(), "NUMERIC");
    }
}
