//! The seminumerical exchange matrix on a caller's quadrature, with a choice
//! of kernel.
//!
//! This is the chain-of-spheres exchange of `qemicore_dft::cosx` below the
//! grid: the same estimator, the same overlap fit and the same assembly,
//! taking the points, the weights and the basis values on them as data
//! instead of building a molecular grid. It exists here so that a Fock route
//! (`qemicore_scf::provider::rijcosx`) can compose it with a fitted Coulomb
//! build without naming a grid generator, and so that the kernel can be
//! chosen:
//!
//! * [`Kernel::PerPoint`] forms `F`, contracts it through
//!   [`super::PointPotential::contract`] and sums `R` exactly as
//!   `qemicore_dft::cosx::Cosx` does — the same operations in the same
//!   order, slab by slab. On the same quadrature and basis values it gives
//!   that module's matrices.
//! * [`Kernel::Batched`] does the three steps a batch of points at a time
//!   ([`super::batched`]): the same integrals and the same screening rule,
//!   in a different order of the sums.
//!
//! # The estimator
//!
//! With `R(M)_μν = Σ_g w_g φ_μ(r_g) Σ_σ A_νσ(r_g) Σ_λ φ_λ(r_g) M_λσ`, the
//! exchange of a density `P` is the contraction with the average of the
//! seminumerical four-index object over its pair exchange,
//!
//! ```text
//! K(P) = ½ [ R(P) + R(Pᵀ)ᵀ ]                                   (Fitting::None)
//! K(P) = ¼ [ C R(P) + R(CᵀP) + (C R(Pᵀ))ᵀ + R(CᵀPᵀ)ᵀ ]          (Fitting::Overlap)
//! ```
//!
//! with `C = S S̃⁻¹` the overlap fit of Izsák and Neese applied to each of
//! the four indices in turn. Either form has the eight-fold symmetry of a
//! real two-electron integral, so `K` is symmetric for a symmetric density,
//! `K(P)ᵀ = K(Pᵀ)` for any density, and `−½ K(P)` is the exact derivative of
//! the exchange energy `−¼ tr P K(P)`. The derivation and the reasons are in
//! the documentation of `qemicore_dft::cosx`; nothing here departs from it.
//!
//! # The error is measured, not bounded
//!
//! The quadrature error of the exchange has no computable bound and is not
//! variational. [`Built::neglected`] bounds what the kernel's pair screening
//! left out, which is a different and much smaller thing.

use rayon::prelude::*;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;

use super::batched::{self, Batched, Quadrature};
use super::{PairScreening, PointPotential, Stats};

/// Grid points whose `F` and `G` rows exist at once under
/// [`Kernel::PerPoint`]. A memory constant; the numbers do not depend on it.
pub const SLAB: usize = 1024;

/// Smallest ratio of the numerical overlap's extreme eigenvalues for which
/// [`Fitting::Overlap`] is attempted.
pub const FIT_CONDITION: f64 = 1e-10;

/// Relative asymmetry above which a density promised symmetric is refused.
pub const SYMMETRY_TOLERANCE: f64 = 1e-10;

/// Whether the collocation is overlap-fitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Fitting {
    /// Plain quadrature on every index.
    None,
    /// The fitted collocation `Q = S S̃⁻¹ w φ`, averaged over the four indices.
    #[default]
    Overlap,
}

/// How the three contractions of a build are carried out.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Kernel {
    /// Row loops around [`super::PointPotential::contract`]: the arithmetic
    /// of `qemicore_dft::cosx::Cosx`.
    #[default]
    PerPoint,
    /// Batches of points with function lists and matrix products
    /// ([`super::batched`]).
    Batched(batched::Options),
}

/// What a seminumerical exchange is built with.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Settings {
    /// Overlap fitting.
    pub fitting: Fitting,
    /// Shell-pair screening of the analytic integrals.
    pub screening: PairScreening,
    /// The contraction kernel.
    pub kernel: Kernel,
}

/// What a density is promised to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Symmetry {
    /// Symmetric; checked, and refused if it is not.
    Symmetric,
    /// Anything.
    General,
}

/// The density an exchange energy is taken of.
#[derive(Debug, Clone, Copy)]
pub enum Spin<'a> {
    /// A spin-summed closed-shell density.
    Restricted(&'a Matrix<f64>),
    /// Alpha and beta densities.
    Unrestricted {
        /// The alpha density.
        alpha: &'a Matrix<f64>,
        /// The beta density.
        beta: &'a Matrix<f64>,
    },
}

/// The exchange matrices of one build.
#[derive(Debug, Clone)]
pub struct Built {
    /// `K(P)` for each density, in the order given: plain positive
    /// contractions, no sign, no exchange fraction.
    pub exchange: Vec<Matrix<f64>>,
    /// An upper bound on the magnitude of what the kernel's shell-pair
    /// screening left out of any element. Not the quadrature error.
    pub neglected: f64,
    /// Shell-pair × point evaluations performed and skipped.
    pub stats: Stats,
}

#[derive(Debug, Clone)]
enum Engine {
    PerPoint(PointPotential),
    Batched(Batched),
}

/// A basis on a quadrature, ready to build `K`.
#[derive(Debug, Clone)]
pub struct Exchange {
    engine: Engine,
    points: Vec<[f64; 3]>,
    weights: Vec<f64>,
    /// `φ_μ(r_g)`, point-major.
    values: Vec<f64>,
    /// `C = S S̃⁻¹`, when overlap-fitted.
    fit: Option<Matrix<f64>>,
    numerical_overlap: Matrix<f64>,
    settings: Settings,
    label: String,
    nbf: usize,
}

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("integrals.seminumerical_exchange.{field}"),
        message: message.into(),
    }
}

fn row_major(m: &Matrix<f64>) -> Vec<f64> {
    let (rows, cols) = (m.rows(), m.cols());
    let mut out = vec![0.0; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[i * cols + j] = m.get(i, j);
        }
    }
    out
}

fn bytes_of(factors: &[usize]) -> Result<u64> {
    factors
        .iter()
        .try_fold(size_of::<f64>(), |acc, &f| acc.checked_mul(f))
        .filter(|&b| isize::try_from(b).is_ok())
        .and_then(|b| u64::try_from(b).ok())
        .ok_or_else(|| invalid("workspace", "exchange workspace size overflow"))
}

impl Exchange {
    /// Prepare `basis` on `quadrature`: copy the points, weights and values,
    /// form the numerical overlap and, when fitting, the fit.
    ///
    /// `overlap` is the analytic overlap of `basis`. `label` names the
    /// quadrature in [`Self::identity`] (`"grid level 2"`); two quadratures
    /// that can give different energies need different labels or different
    /// point counts.
    ///
    /// # Errors
    /// Refuses an empty quadrature, weights or values whose lengths do not
    /// match the points, non-finite weights or values, an overlap of the
    /// wrong shape, an empty label, storage over the memory budget, a
    /// numerical overlap too ill-conditioned to fit with
    /// ([`FIT_CONDITION`]), the kernel's own refusals, and cancellation.
    pub fn new(
        ctx: &Ctx,
        basis: &BasisSet,
        quadrature: Quadrature<'_>,
        overlap: &Matrix<f64>,
        settings: Settings,
        label: &str,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let n = basis.n_functions();
        let Quadrature {
            points,
            weights,
            values,
        } = quadrature;
        if points.is_empty() {
            return Err(invalid("grid", "an empty grid integrates nothing"));
        }
        if weights.len() != points.len() {
            return Err(invalid(
                "grid",
                format!("{} weights for {} points", weights.len(), points.len()),
            ));
        }
        if values.len() != points.len() * n {
            return Err(invalid(
                "values",
                format!(
                    "{} basis values where {} points of {n} functions need {}",
                    values.len(),
                    points.len(),
                    points.len() * n
                ),
            ));
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(invalid("grid", "a quadrature weight is not finite"));
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(invalid("values", "a basis value is not finite"));
        }
        if overlap.rows() != n || overlap.cols() != n {
            return Err(invalid(
                "overlap",
                format!(
                    "the overlap is {}×{} but the basis has {n} functions",
                    overlap.rows(),
                    overlap.cols()
                ),
            ));
        }
        if label.trim().is_empty() {
            return Err(invalid(
                "label",
                "a quadrature needs a label to be recorded under",
            ));
        }
        let storage = bytes_of(&[points.len(), n + 4])?;
        ctx.memory().check(storage)?;
        let engine = match settings.kernel {
            Kernel::PerPoint => {
                Engine::PerPoint(PointPotential::new(ctx, basis, settings.screening)?)
            }
            Kernel::Batched(options) => {
                Engine::Batched(Batched::new(ctx, basis, settings.screening, options)?)
            }
        };

        // S̃ = Σ_g w_g φ φᵀ: one row per task, each summed in point order.
        let mut numerical = vec![0.0; n * n];
        numerical
            .par_chunks_mut(n)
            .enumerate()
            .try_for_each(|(mu, row)| {
                ctx.check_cancelled()?;
                for (q, &w) in weights.iter().enumerate() {
                    let phi = &values[q * n..(q + 1) * n];
                    let c = w * phi[mu];
                    if c != 0.0 {
                        for (o, v) in row.iter_mut().zip(phi) {
                            *o += c * v;
                        }
                    }
                }
                Ok::<(), QError>(())
            })?;
        let mut numerical_overlap = Matrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..=mu {
                // The two triangles are the same sum in a different order;
                // one is kept so the matrix is symmetric to the bit.
                numerical_overlap.set(mu, nu, numerical[mu * n + nu]);
                numerical_overlap.set(nu, mu, numerical[mu * n + nu]);
            }
        }

        let fit = match settings.fitting {
            Fitting::None => None,
            Fitting::Overlap => Some(fit_matrix(ctx, overlap, &numerical_overlap, points.len())?),
        };
        Ok(Self {
            engine,
            points: points.to_vec(),
            weights: weights.to_vec(),
            values: values.to_vec(),
            fit,
            numerical_overlap,
            settings,
            label: label.trim().to_owned(),
            nbf: n,
        })
    }

    /// Basis-function count.
    #[must_use]
    pub fn nbf(&self) -> usize {
        self.nbf
    }

    /// Quadrature points.
    #[must_use]
    pub fn points(&self) -> usize {
        self.points.len()
    }

    /// The settings this was built with.
    #[must_use]
    pub fn settings(&self) -> Settings {
        self.settings
    }

    /// The caller's name for the quadrature.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// What this exchange is, for a result to record: the quadrature, the
    /// fitting, the screening and the kernel.
    #[must_use]
    pub fn identity(&self) -> String {
        format!(
            "seminumerical exchange ({}, {} points, fitting {:?}, pair screening {:?}, kernel \
             {:?})",
            self.label,
            self.points.len(),
            self.settings.fitting,
            self.settings.screening,
            self.settings.kernel,
        )
    }

    /// The quadrature's own overlap, `S̃ = Σ_g w_g φ φᵀ`.
    #[must_use]
    pub fn numerical_overlap(&self) -> &Matrix<f64> {
        &self.numerical_overlap
    }

    /// Bytes held for the life of the handle: basis values, points, weights.
    ///
    /// # Errors
    /// Refuses a size the address space cannot hold.
    pub fn storage_bytes(&self) -> Result<u64> {
        bytes_of(&[self.points.len(), self.nbf + 4])
    }

    /// Bytes one build of `tables` contractions needs free.
    ///
    /// # Errors
    /// Refuses a size the address space cannot hold.
    pub fn workspace_bytes(&self, tables: usize) -> Result<u64> {
        match &self.engine {
            Engine::PerPoint(kernel) => {
                let slab = SLAB.min(self.points.len());
                let kernel = kernel.contract_workspace_bytes(slab, tables)?;
                self.held_bytes(tables)?
                    .checked_add(kernel)
                    .ok_or_else(|| invalid("workspace", "exchange workspace size overflow"))
            }
            Engine::Batched(kernel) => kernel.workspace_bytes(self.points.len(), tables),
        }
    }

    /// Bytes a per-point build reserves for its own buffers: one slab of `F`
    /// per table and the accumulated `R` matrices.
    fn held_bytes(&self, tables: usize) -> Result<u64> {
        let slab = SLAB.min(self.points.len());
        let f = bytes_of(&[tables, slab, self.nbf])?;
        let raw = bytes_of(&[tables + 2, self.nbf, self.nbf])?;
        f.checked_add(raw)
            .ok_or_else(|| invalid("workspace", "exchange workspace size overflow"))
    }

    /// Contractions one density costs: one, doubled by fitting and doubled
    /// again without symmetry.
    #[must_use]
    pub fn tables_per_density(&self, symmetry: Symmetry) -> usize {
        let fit = if self.fit.is_some() { 2 } else { 1 };
        match symmetry {
            Symmetry::Symmetric => fit,
            Symmetry::General => 2 * fit,
        }
    }

    /// The largest workspace any contraction the SCF drivers ask for needs:
    /// two symmetric densities or one general one.
    ///
    /// # Errors
    /// As [`Self::workspace_bytes`].
    pub fn provider_workspace_bytes(&self) -> Result<u64> {
        self.workspace_bytes(2 * self.tables_per_density(Symmetry::Symmetric))
    }

    /// `K(P)` for each density.
    ///
    /// # Errors
    /// Refuses no densities, a density of the wrong shape or with a
    /// non-finite entry, a density promised symmetric that is not, a
    /// workspace over the memory budget, and cancellation.
    pub fn build(
        &self,
        ctx: &Ctx,
        densities: &[&Matrix<f64>],
        symmetry: Symmetry,
    ) -> Result<Built> {
        ctx.check_cancelled()?;
        let n = self.nbf;
        if densities.is_empty() {
            return Err(invalid("density", "at least one density is required"));
        }
        for density in densities {
            if density.rows() != n || density.cols() != n {
                return Err(invalid(
                    "density",
                    format!(
                        "the density is {}×{} but the basis has {n} functions",
                        density.rows(),
                        density.cols()
                    ),
                ));
            }
            if !density.all_finite() {
                return Err(invalid("density", "the density has a non-finite entry"));
            }
            if symmetry == Symmetry::Symmetric
                && !density.is_symmetric(SYMMETRY_TOLERANCE * density.max_abs().max(1.0))
            {
                return Err(invalid(
                    "density",
                    "the density is not symmetric; ask for Symmetry::General",
                ));
            }
        }

        // The matrices each density is contracted with, in the order the
        // assembly below reads them back.
        let mut inner: Vec<Vec<f64>> = Vec::new();
        for density in densities {
            let transposed = density.transpose();
            let sides: &[&Matrix<f64>] = match symmetry {
                Symmetry::Symmetric => &[density],
                Symmetry::General => &[density, &transposed],
            };
            for side in sides {
                inner.push(row_major(side));
                if let Some(c) = &self.fit {
                    inner.push(row_major(&c.transpose().matmul(side)?));
                }
            }
        }
        let per_density = self.tables_per_density(symmetry);
        let (raw, left_out, stats) = match &self.engine {
            Engine::PerPoint(kernel) => self.raw(ctx, kernel, &inner)?,
            Engine::Batched(kernel) => {
                let tables: Vec<&[f64]> = inner.iter().map(Vec::as_slice).collect();
                let built = kernel.exchange(
                    ctx,
                    Quadrature {
                        points: &self.points,
                        weights: &self.weights,
                        values: &self.values,
                    },
                    &tables,
                )?;
                (built.matrices, built.neglected, built.stats)
            }
        };

        let mut exchange = Vec::with_capacity(densities.len());
        for d in 0..densities.len() {
            let tables = &raw[d * per_density..(d + 1) * per_density];
            // `T` from the density's own side, `U` from its transpose's.
            let (t, u, factor) = match (&self.fit, symmetry) {
                (None, Symmetry::Symmetric) => (tables[0].clone(), None, 0.5),
                (None, Symmetry::General) => (tables[0].clone(), Some(tables[1].clone()), 0.5),
                (Some(c), Symmetry::Symmetric) => (fitted(c, &tables[0], &tables[1])?, None, 0.25),
                (Some(c), Symmetry::General) => (
                    fitted(c, &tables[0], &tables[1])?,
                    Some(fitted(c, &tables[2], &tables[3])?),
                    0.25,
                ),
            };
            let u = u.as_ref().unwrap_or(&t);
            let mut k = Matrix::zeros(n, n);
            for mu in 0..n {
                for nu in 0..n {
                    k.set(mu, nu, factor * (t[mu * n + nu] + u[nu * n + mu]));
                }
            }
            exchange.push(k);
        }

        // Every element of K is an average of terms, each a raw element or a
        // row of C times raw elements.
        let amplification = self.fit.as_ref().map_or(1.0, |c| {
            (0..n)
                .map(|mu| (0..n).map(|k| c.get(mu, k).abs()).fold(0.0, |a, b| a + b))
                .fold(1.0_f64, f64::max)
        });
        Ok(Built {
            exchange,
            neglected: left_out * amplification,
            stats,
        })
    }

    /// `K` of one symmetric density.
    ///
    /// # Errors
    /// As [`Self::build`].
    pub fn exchange(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        one(self.build(ctx, &[density], Symmetry::Symmetric)?)
    }

    /// `K` of one density of any symmetry, with `K(P)ᵀ = K(Pᵀ)`.
    ///
    /// # Errors
    /// As [`Self::build`].
    pub fn exchange_general(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        one(self.build(ctx, &[density], Symmetry::General)?)
    }

    /// The exact-exchange energy of a density in this approximation, at full
    /// exchange: `−¼ tr P K(P)` for a spin-summed closed-shell density,
    /// `−½ Σ_s tr P_s K(P_s)` for spin densities. A hybrid scales it by its
    /// fraction.
    ///
    /// # Errors
    /// As [`Self::build`].
    pub fn exchange_energy(&self, ctx: &Ctx, density: Spin<'_>) -> Result<f64> {
        match density {
            Spin::Restricted(p) => {
                let k = self.exchange(ctx, p)?;
                Ok(-0.25 * trace_product(p, &k))
            }
            Spin::Unrestricted { alpha, beta } => {
                let built = self.build(ctx, &[alpha, beta], Symmetry::Symmetric)?;
                Ok(-0.5
                    * (trace_product(alpha, &built.exchange[0])
                        + trace_product(beta, &built.exchange[1])))
            }
        }
    }

    /// `R` for each row-major matrix, slab by slab through the per-point
    /// kernel, with the bound on what the kernel skipped.
    fn raw(
        &self,
        ctx: &Ctx,
        kernel: &PointPotential,
        inner: &[Vec<f64>],
    ) -> Result<(Vec<Vec<f64>>, f64, Stats)> {
        let n = self.nbf;
        let nt = inner.len();
        ctx.memory().check(self.workspace_bytes(nt)?)?;
        let _held = Reservation::new(ctx, self.held_bytes(nt)?)?;
        let slab = SLAB.min(self.points.len());
        let mut raw = vec![vec![0.0; n * n]; nt];
        let mut f = vec![vec![0.0; slab * n]; nt];
        let mut left_out = vec![0.0; n];
        let mut stats = Stats::default();

        for start in (0..self.points.len()).step_by(SLAB) {
            ctx.check_cancelled()?;
            let end = (start + SLAB).min(self.points.len());
            let m = end - start;
            let phi = &self.values[start * n..end * n];
            let weights = &self.weights[start..end];

            for (table, matrix) in f.iter_mut().zip(inner) {
                table[..m * n]
                    .par_chunks_mut(n)
                    .zip(phi.par_chunks(n))
                    .for_each(|(row, values)| {
                        row.fill(0.0);
                        for (lambda, &c) in values.iter().enumerate() {
                            if c != 0.0 {
                                let source = &matrix[lambda * n..(lambda + 1) * n];
                                for (o, v) in row.iter_mut().zip(source) {
                                    *o += c * v;
                                }
                            }
                        }
                    });
            }
            let tables: Vec<&[f64]> = f.iter().map(|table| &table[..m * n]).collect();
            let g = kernel.contract(ctx, &self.points[start..end], &tables)?;
            stats.evaluated += g.stats.evaluated;
            stats.skipped += g.stats.skipped;

            for (t, matrix) in raw.iter_mut().enumerate() {
                matrix.par_chunks_mut(n).enumerate().for_each(|(mu, row)| {
                    for q in 0..m {
                        let c = weights[q] * phi[q * n + mu];
                        if c != 0.0 {
                            for (o, v) in row.iter_mut().zip(g.row(q, t)) {
                                *o += c * v;
                            }
                        }
                    }
                });
            }
            for (mu, bound) in left_out.iter_mut().enumerate() {
                for q in 0..m {
                    *bound += (weights[q] * phi[q * n + mu]).abs() * g.neglected[q];
                }
            }
        }
        let left_out = left_out.iter().fold(0.0_f64, |a, &v| a.max(v));
        Ok((raw, left_out, stats))
    }
}

/// `C R_a + R_b`, row-major: the outer-index fit of one raw contraction plus
/// the raw contraction of the inner-index fit.
fn fitted(c: &Matrix<f64>, outer: &[f64], inner: &[f64]) -> Result<Vec<f64>> {
    let n = c.rows();
    let mut out = inner.to_vec();
    for mu in 0..n {
        for kappa in 0..n {
            let weight = c.get(mu, kappa);
            if weight != 0.0 {
                let source = &outer[kappa * n..(kappa + 1) * n];
                for (o, v) in out[mu * n..(mu + 1) * n].iter_mut().zip(source) {
                    *o += weight * v;
                }
            }
        }
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err(QError::Numeric {
            operation: "seminumerical_k::exchange::fitted".into(),
            message: "the fitted exchange is not finite".into(),
        });
    }
    Ok(out)
}

/// `C = S S̃⁻¹`, refused when `S̃` cannot be inverted with any confidence.
fn fit_matrix(
    ctx: &Ctx,
    overlap: &Matrix<f64>,
    numerical: &Matrix<f64>,
    points: usize,
) -> Result<Matrix<f64>> {
    let n = overlap.rows();
    let (values, vectors) = linalg::eigh(ctx, numerical)?;
    let largest = values.iter().fold(0.0_f64, |a, &v| a.max(v));
    let smallest = values.iter().fold(f64::INFINITY, |a, &v| a.min(v));
    if !(largest > 0.0 && smallest > FIT_CONDITION * largest) {
        return Err(QError::Unsupported {
            what: format!(
                "overlap fitting on this grid: the numerical overlap of {n} functions on \
                 {points} points has eigenvalues from {smallest:.3e} to {largest:.3e}"
            ),
            hint: Some(
                "the grid does not resolve the basis; use a finer exchange grid, or \
                 Fitting::None"
                    .into(),
            ),
        });
    }
    let mut inverse = Matrix::zeros(n, n);
    for a in 0..n {
        for b in 0..=a {
            let mut acc = 0.0;
            for (k, &value) in values.iter().enumerate() {
                acc += vectors.get(a, k) * vectors.get(b, k) / value;
            }
            inverse.set(a, b, acc);
            inverse.set(b, a, acc);
        }
    }
    overlap.matmul(&inverse)
}

fn one(mut built: Built) -> Result<Matrix<f64>> {
    built.exchange.pop().ok_or_else(|| QError::Internal {
        location: "seminumerical_k::exchange::build".into(),
        message: "a build returned no matrix".into(),
    })
}

/// `Σ_μν a_μν b_μν`, in index order.
#[must_use]
pub fn trace_product(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    let mut acc = 0.0;
    for mu in 0..a.rows() {
        for nu in 0..a.cols() {
            acc += a.get(mu, nu) * b.get(mu, nu);
        }
    }
    acc
}
