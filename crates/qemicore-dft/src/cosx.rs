//! Seminumerical exchange: the chain-of-spheres algorithm.
//!
//! Exact exchange is the one term of a hybrid functional that is not a
//! function of the density on a grid, and contracted from four-index
//! integrals it is the term that decides how large a hybrid calculation can
//! be. The chain-of-spheres idea (Neese, Wennmohs, Hansen and Becker 2009)
//! integrates one electron of each integral numerically and the other
//! analytically:
//!
//! ```text
//! (μλ|νσ) = ∫ φ_μ(r) φ_λ(r) A_νσ(r) dr ≈ Σ_g w_g φ_μ(r_g) φ_λ(r_g) A_νσ(r_g),
//! A_νσ(r) = ⟨ν| 1/|r − r′| |σ⟩
//! ```
//!
//! so that `K_μν = Σ_λσ (μλ|νσ) P_λσ` becomes three steps, none of which holds
//! more than `N_grid × n` numbers:
//!
//! ```text
//! F_gσ = Σ_λ φ_λ(r_g) P_λσ                 density on the grid, one index left open
//! G_gν = Σ_σ A_νσ(r_g) F_gσ                the analytic integral, contracted at once
//! R_μν = Σ_g w_g φ_μ(r_g) G_gν             back to the basis
//! ```
//!
//! With `X_μg = w_g^{1/2} φ_μ(r_g)` this is the paper's `F = X P`,
//! `G = A·F`, `K = X G`; the weights are kept apart here so that nothing
//! takes a square root of one. `A` comes from
//! [`qemicore_ints::seminumerical_k`], which contracts it with `F` as it is
//! evaluated and never returns the `n² · N_grid` array.
//!
//! # The estimator is symmetrised over the whole integral
//!
//! `R(P)` treats the pair `(μλ)` numerically and `(νσ)` analytically, so it
//! is not symmetric even for a symmetric `P`. The four-index object behind it,
//! `W(μλ;νσ) = Σ_g w_g φ_μ φ_λ A_νσ`, has the `μ↔λ` and `ν↔σ` symmetries of an
//! integral but not the pair exchange. This module contracts the density with
//! the average over the pair exchange,
//!
//! ```text
//! T(μλ|νσ) = ½ [ W(μλ;νσ) + W(νσ;μλ) ],      K(P)_μν = Σ_λσ T(μλ|νσ) P_λσ
//!          = ½ [ R(P) + R(Pᵀ)ᵀ ]_μν
//! ```
//!
//! which has all eight symmetries of a real two-electron integral. Three
//! things follow, and each is tested rather than assumed: `K` is symmetric
//! for a symmetric density and antisymmetric for an antisymmetric one;
//! `K(P)ᵀ = K(Pᵀ)` for any density, so the response and stability drivers'
//! general exchange is consistent with the SCF's; and the exchange energy
//! `−¼ tr P K(P)` has `−½ K(P)` as its exact derivative, because it is the
//! exchange energy of the tensor `T` — an approximate Hamiltonian, but a
//! Hamiltonian.
//!
//! # Overlap fitting, and exactly which one
//!
//! On a coarse grid the quadrature does not even reproduce the overlap:
//! `S̃ = Σ_g w_g φ φᵀ ≠ S`. Izsák and Neese (2011) repair this by replacing
//! the collocation on the outer index with a fitted one,
//!
//! ```text
//! Q_μg = Σ_κ C_μκ w_g φ_κ(r_g),     C = S S̃⁻¹,     so that  Σ_g Q_μg φ_λ(r_g) = S_μλ exactly.
//! ```
//!
//! What that buys is stated by the algebra: for any function `f` sampled on
//! the grid, `Σ_g Q_μg f(r_g)` is the *analytic* integral of `φ_μ` against the
//! weighted least-squares fit of `f` in the basis. The grid is used to fit the
//! density side, and the fitted function is then integrated exactly; two-centre
//! overlaps are exact, and a product `φ_λ A_νσ` that the basis can represent on
//! the grid is integrated without quadrature error.
//!
//! [`Fitting::Overlap`] applies that fitted collocation to **each of the four
//! indices in turn** and averages — `μ`, then `λ`, then (through the pair
//! exchange) `ν` and `σ`:
//!
//! ```text
//! K(P) = ¼ [ C R(P) + R(CᵀP) + (C R(Pᵀ))ᵀ + R(CᵀPᵀ)ᵀ ]
//! ```
//!
//! This is the variant implemented, and it is not literally the published
//! one, which fits the outer index only and symmetrises the matrix. The
//! difference is deliberate: fitting one index breaks the `μ↔λ` symmetry of
//! `W`, after which the symmetrised matrix is no longer the derivative of the
//! energy. Averaging over the fitted index restores the eight-fold symmetry,
//! so everything in the previous section still holds, at the price of a
//! second contraction per density against the same integrals (the kernel
//! evaluates `A` once and contracts every table). The energy is the published
//! variant's; the matrix is its consistent gradient.
//!
//! The fit needs `S̃` invertible. A grid too coarse to resolve the basis gives
//! a numerical overlap that is singular or nearly so, and the fit is then
//! refused ([`FIT_CONDITION`]) rather than regularised.
//!
//! # The error is measured, not bounded
//!
//! Nothing here is variational: a coarser grid can give a lower energy.
//! Two diagnostics say how wrong a result is, and an SCF run through
//! [`run`] carries the second in its budget: [`diagnostics::analytic_error`]
//! compares against an exact provider at a given density, for systems small
//! enough to have one, and [`diagnostics::grid_convergence`] reports the
//! change in the exchange energy between two grid levels — a measurement,
//! labelled as one. What the kernel's screening leaves out *is* bounded, and
//! [`Built::neglected`] carries that bound; it is a different and much
//! smaller thing than the quadrature error.
//!
//! # Grids
//!
//! Exchange tolerates a much coarser grid than the exchange-correlation
//! functional does, so this module has its own levels ([`LEVELS`]). They are
//! native — radial and angular counts of this crate's own product rules — and
//! are not ORCA's `GridX` presets or anyone else's.
//!
//! # Determinism and memory
//!
//! The grid is walked in slabs of [`SLAB`] points; `F` and `G` exist for one
//! slab at a time and are reserved against the budget for that long. Rows of
//! `F` and rows of `R` each have one writer and accumulate in point order, so
//! the result is bitwise independent of the thread count. The
//! basis values on the grid, `N_grid × n`, are held for the life of the
//! [`Cosx`] handle and admission-checked when it is built.

use rayon::prelude::*;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::Budget;
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use qemicore_ints::seminumerical_k::{PairScreening, PointPotential, Stats};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_mol::Molecule;
use qemicore_scf::finite_basis::{self, Hamiltonian, RhfResult, UhfResult, contributed};
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_scf::guess::InitialGuess;
use qemicore_scf::provider::{self as supplied, Record};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::mean_field::TwoElectron;
use qemicore_tensor::workspace::Reservation;

use crate::basis_eval;
use crate::grid::{GridSettings, MolecularGrid};

pub mod diagnostics;
pub mod provider;

pub use diagnostics::{AnalyticComparison, GridConvergence};
pub use provider::Composite;

/// Grid points whose `F` and `G` rows exist at once.
///
/// A memory constant: the slab buffers are `tables × SLAB × n` doubles each.
/// The numbers do not depend on it — every accumulation runs in point order
/// whatever the slab boundaries are.
pub const SLAB: usize = 1024;

/// Smallest ratio of the numerical overlap's extreme eigenvalues for which
/// [`Fitting::Overlap`] is attempted.
pub const FIT_CONDITION: f64 = 1e-10;

/// Relative asymmetry above which a density promised symmetric is refused.
pub const SYMMETRY_TOLERANCE: f64 = 1e-10;

/// The native exchange grids, coarsest first: radial shells per atom and the
/// spherical-harmonic degree the angular product rule integrates exactly on
/// the valence shells, pruned by [`crate::grid::prune_degree`].
///
/// Chosen by measurement against the analytic exchange of water and a water
/// dimer: at these sizes the radial and the angular rule limit the accuracy
/// in turn, so each level raises both, and pruning halves the point count
/// for no measurable loss. The points per first-row atom run from roughly
/// five hundred at level 1 to six thousand at level 5.
pub const LEVELS: [GridSettings; 5] = [
    GridSettings {
        radial: 20,
        angular_degree: 9,
        prune: true,
    },
    GridSettings {
        radial: 30,
        angular_degree: 13,
        prune: true,
    },
    GridSettings {
        radial: 40,
        angular_degree: 15,
        prune: true,
    },
    GridSettings {
        radial: 50,
        angular_degree: 19,
        prune: true,
    },
    GridSettings {
        radial: 60,
        angular_degree: 23,
        prune: true,
    },
];

/// The level [`GridLevel::default`] names.
pub const DEFAULT_LEVEL: u8 = 2;

/// One of the native exchange grids, numbered from `1` (coarsest).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct GridLevel(u8);

impl GridLevel {
    /// The level with this number.
    ///
    /// # Errors
    /// Refuses a number outside `1..=LEVELS.len()`.
    pub fn new(level: u8) -> Result<Self> {
        if level == 0 || usize::from(level) > LEVELS.len() {
            return Err(invalid(
                "grid_level",
                format!(
                    "no exchange grid level {level}; the native levels are 1..={}",
                    LEVELS.len()
                ),
            ));
        }
        Ok(Self(level))
    }

    /// The level's number.
    #[must_use]
    pub fn number(self) -> u8 {
        self.0
    }

    /// The grid this level builds.
    #[must_use]
    pub fn settings(self) -> GridSettings {
        LEVELS[usize::from(self.0) - 1]
    }

    /// The next finer level, if there is one.
    #[must_use]
    pub fn finer(self) -> Option<Self> {
        (usize::from(self.0) < LEVELS.len()).then(|| Self(self.0 + 1))
    }

    /// The next coarser level, if there is one.
    #[must_use]
    pub fn coarser(self) -> Option<Self> {
        (self.0 > 1).then(|| Self(self.0 - 1))
    }
}

impl Default for GridLevel {
    fn default() -> Self {
        Self(DEFAULT_LEVEL)
    }
}

/// Whether the collocation is overlap-fitted. See the module documentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Fitting {
    /// Plain quadrature on every index.
    None,
    /// The fitted collocation `Q = S S̃⁻¹ w φ`, averaged over the four indices.
    #[default]
    Overlap,
}

/// What a seminumerical exchange is built with.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Settings {
    /// The exchange grid.
    pub level: GridLevel,
    /// Overlap fitting.
    pub fitting: Fitting,
    /// Shell-pair screening of the analytic integrals.
    pub screening: PairScreening,
}

/// What a density is promised to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Symmetry {
    /// Symmetric; checked, and refused if it is not.
    Symmetric,
    /// Anything.
    General,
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

/// A basis on an exchange grid, ready to build `K`.
#[derive(Debug, Clone)]
pub struct Cosx {
    kernel: PointPotential,
    points: Vec<[f64; 3]>,
    weights: Vec<f64>,
    /// `φ_μ(r_g)`, point-major.
    values: Vec<f64>,
    /// `C = S S̃⁻¹`, when overlap-fitted.
    fit: Option<Matrix<f64>>,
    numerical_overlap: Matrix<f64>,
    level: Option<GridLevel>,
    nbf: usize,
}

pub(crate) fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("cosx.{field}"),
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

impl Cosx {
    /// Build the level's grid for `mol`, evaluate the basis on it and, when
    /// fitting, the fitted collocation.
    ///
    /// # Errors
    /// As [`Self::from_grid`], plus the grid builder's refusals (elements
    /// beyond Kr) and the overlap integrals' failures.
    pub fn new(ctx: &Ctx, mol: &Molecule, basis: &BasisSet, settings: Settings) -> Result<Self> {
        let grid = MolecularGrid::build(ctx, mol, settings.level.settings())?;
        let overlap = MdEngine::new().one_electron(
            ctx,
            mol,
            basis,
            OneElectronOperator::Overlap,
            Derivative::Value,
        )?;
        let mut built = Self::from_grid(
            ctx,
            basis,
            &grid,
            &overlap,
            settings.fitting,
            settings.screening,
        )?;
        built.level = Some(settings.level);
        Ok(built)
    }

    /// The same on a caller's grid: any points and weights that integrate
    /// products of this basis.
    ///
    /// # Errors
    /// Refuses an empty grid, a grid whose weights and points disagree in
    /// number or are not finite, an overlap of the wrong shape, a basis-value
    /// table over the memory budget, a numerical overlap too ill-conditioned
    /// to fit with ([`FIT_CONDITION`]), the kernel's own refusals, and
    /// cancellation.
    pub fn from_grid(
        ctx: &Ctx,
        basis: &BasisSet,
        grid: &MolecularGrid,
        overlap: &Matrix<f64>,
        fitting: Fitting,
        screening: PairScreening,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let n = basis.n_functions();
        if grid.points.is_empty() {
            return Err(invalid("grid", "an empty grid integrates nothing"));
        }
        if grid.weights.len() != grid.points.len() {
            return Err(invalid(
                "grid",
                format!(
                    "{} weights for {} points",
                    grid.weights.len(),
                    grid.points.len()
                ),
            ));
        }
        if grid.weights.iter().any(|w| !w.is_finite()) {
            return Err(invalid("grid", "a quadrature weight is not finite"));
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
        let kernel = PointPotential::new(ctx, basis, screening)?;
        let values = basis_eval::evaluate(ctx, basis, &grid.points, false)?.values;
        let points: Vec<[f64; 3]> = grid.points.iter().map(|p| [p.x, p.y, p.z]).collect();
        let weights = grid.weights.clone();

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

        let fit = match fitting {
            Fitting::None => None,
            Fitting::Overlap => Some(fit_matrix(ctx, overlap, &numerical_overlap, points.len())?),
        };
        Ok(Self {
            kernel,
            points,
            weights,
            values,
            fit,
            numerical_overlap,
            level: None,
            nbf: n,
        })
    }

    /// Basis-function count.
    #[must_use]
    pub fn nbf(&self) -> usize {
        self.nbf
    }

    /// Grid points.
    #[must_use]
    pub fn points(&self) -> usize {
        self.points.len()
    }

    /// The native level this was built at, or `None` for a caller's grid.
    #[must_use]
    pub fn level(&self) -> Option<GridLevel> {
        self.level
    }

    /// Whether the collocation is overlap-fitted.
    #[must_use]
    pub fn fitting(&self) -> Fitting {
        if self.fit.is_some() {
            Fitting::Overlap
        } else {
            Fitting::None
        }
    }

    /// The quadrature's own overlap, `S̃ = Σ_g w_g φ φᵀ`: how well the bare
    /// grid integrates a product of two basis functions.
    #[must_use]
    pub fn numerical_overlap(&self) -> &Matrix<f64> {
        &self.numerical_overlap
    }

    /// The overlap the collocation in use reproduces: `Σ_g Q_μg φ_λ(r_g)`,
    /// which is `C S̃` when fitted and `S̃` when not.
    ///
    /// # Errors
    /// Propagates a matrix-product failure.
    pub fn collocation_overlap(&self) -> Result<Matrix<f64>> {
        match &self.fit {
            Some(c) => c.matmul(&self.numerical_overlap),
            None => Ok(self.numerical_overlap.clone()),
        }
    }

    /// Bytes held for the life of the handle: basis values, points, weights.
    ///
    /// # Errors
    /// Refuses a size the address space cannot hold.
    pub fn storage_bytes(&self) -> Result<u64> {
        bytes_of(&[self.points.len(), self.nbf + 4])
    }

    /// Bytes one build of `tables` contractions needs free: what it reserves
    /// for itself (`Self::held_bytes`) plus what the kernel then admits for
    /// one slab.
    ///
    /// # Errors
    /// Refuses a size the address space cannot hold.
    pub fn workspace_bytes(&self, tables: usize) -> Result<u64> {
        let slab = SLAB.min(self.points.len());
        let kernel = self.kernel.contract_workspace_bytes(slab, tables)?;
        self.held_bytes(tables)?
            .checked_add(kernel)
            .ok_or_else(|| invalid("workspace", "exchange workspace size overflow"))
    }

    /// Bytes a build reserves for its own buffers: one slab of `F` per table
    /// and the accumulated `R` matrices.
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
        let (raw, left_out, stats) = self.raw(ctx, &inner)?;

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
    pub fn exchange_energy(&self, ctx: &Ctx, density: &Density<'_>) -> Result<f64> {
        match density {
            Density::Restricted(p) => {
                let k = self.exchange(ctx, p)?;
                Ok(-0.25 * trace_product(p, &k))
            }
            Density::Unrestricted { alpha, beta } => {
                let built = self.build(ctx, &[alpha, beta], Symmetry::Symmetric)?;
                Ok(-0.5
                    * (trace_product(alpha, &built.exchange[0])
                        + trace_product(beta, &built.exchange[1])))
            }
        }
    }

    /// `R_μν = Σ_g w_g φ_μ(r_g) Σ_σ A_νσ(r_g) Σ_λ φ_λ(r_g) M_λσ` for each
    /// row-major matrix `M`, with the bound on what the kernel skipped.
    fn raw(&self, ctx: &Ctx, inner: &[Vec<f64>]) -> Result<(Vec<Vec<f64>>, f64, Stats)> {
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
            let g = self
                .kernel
                .contract(ctx, &self.points[start..end], &tables)?;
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
            operation: "cosx::fitted".into(),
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
                "the grid does not resolve the basis; use a finer exchange grid level, or \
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
        location: "cosx::build".into(),
        message: "a build returned no matrix".into(),
    })
}

pub(crate) fn trace_product(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    let mut acc = 0.0;
    for mu in 0..a.rows() {
        for nu in 0..a.cols() {
            acc += a.get(mu, nu) * b.get(mu, nu);
        }
    }
    acc
}

/// Which determinant the SCF solves for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reference {
    /// Closed shell, one set of orbitals.
    Restricted,
    /// Separate alpha and beta orbitals.
    Unrestricted,
}

/// A seminumerical-exchange SCF: the molecule, where `J` comes from, and
/// what the exchange is built with.
#[derive(Clone, Copy)]
pub struct Job<'a> {
    /// The molecule; its charge and multiplicity fix the occupations.
    pub mol: &'a Molecule,
    /// The orbital basis.
    pub basis: &'a BasisSet,
    /// The Coulomb provider. A density-fitted
    /// [`qemicore_ints::Repulsion`] makes this the RIJCOSX combination; a
    /// direct or dense one gives exact `J` with seminumerical `K`. Only its
    /// `J` is ever asked for.
    pub coulomb: &'a dyn TwoElectron<Value = f64>,
    /// The exchange-correlation term of a hybrid functional, or `None` for
    /// Hartree–Fock. Its exact-exchange fraction scales `K`.
    pub xc: Option<&'a dyn FockContribution>,
    /// Extra transient storage the exchange-correlation term reserves per
    /// evaluation, beyond the supplied-contribution allowance.
    pub xc_workspace_bytes: u64,
    /// Restricted or unrestricted.
    pub reference: Reference,
    /// Grid level, fitting and screening of the exchange.
    pub exchange: Settings,
    /// The level the converged exchange energy is re-evaluated at for the
    /// reported grid term. `None` takes the next finer level, or the next
    /// coarser one at the finest.
    pub check: Option<GridLevel>,
    /// SCF controls. With `xc` set the shared driver has no response kernel
    /// for the contribution and refuses anything but Newton and stability
    /// modes off ([`contributed::Settings::default`] has them off).
    pub scf: finite_basis::Settings,
    /// Starting orbital frames, alpha then beta; a restricted solve reads the
    /// first. `None` starts from the core Hamiltonian.
    pub guess: Option<[&'a Matrix<f64>; 2]>,
}

/// The converged state.
#[derive(Debug, Clone)]
pub enum Converged {
    /// A restricted solution.
    Restricted(RhfResult),
    /// An unrestricted solution.
    Unrestricted(UhfResult),
}

impl Converged {
    /// Total energy, in Hartree.
    #[must_use]
    pub fn energy_total(&self) -> f64 {
        match self {
            Self::Restricted(r) => r.energy_total,
            Self::Unrestricted(r) => r.energy_total,
        }
    }

    /// The converged density as the exchange contractions take it.
    #[must_use]
    pub fn density(&self) -> Density<'_> {
        match self {
            Self::Restricted(r) => Density::Restricted(&r.density),
            Self::Unrestricted(r) => Density::Unrestricted {
                alpha: &r.alpha.density,
                beta: &r.beta.density,
            },
        }
    }

    fn budget(&self) -> &Budget {
        match self {
            Self::Restricted(r) => &r.budget,
            Self::Unrestricted(r) => &r.budget,
        }
    }
}

/// What a seminumerical-exchange SCF returns.
#[derive(Debug, Clone)]
pub struct Outcome {
    /// Total energy, in Hartree.
    pub energy_total: f64,
    /// The converged state from the shared SCF driver.
    pub state: Converged,
    /// Fraction of exact exchange the run used.
    pub exact_exchange: f64,
    /// The exchange energy at the working grid level and at the check level,
    /// both at the converged density, and their difference.
    pub grid: GridConvergence,
    /// The SCF's budget with the measured grid term added.
    pub budget: Budget,
    /// Exchange grid points at the working level.
    pub points: usize,
}

/// Converge an SCF whose exchange is seminumerical, and measure its grid
/// error at the converged density.
///
/// Hartree–Fock when `job.xc` is `None`, a hybrid Kohn–Sham calculation
/// otherwise. The iteration is the shared finite-basis driver's, unchanged:
/// this prepares the overlap and core Hamiltonian, composes the Coulomb
/// provider with a [`Cosx`] exchange, and hands them over. Afterwards the
/// exchange energy of the converged density is evaluated on a second grid
/// level, and the scaled difference enters the returned budget as a
/// heuristic numeric term whose source says it is a measurement.
///
/// # Errors
/// Refuses a functional without exact exchange (there is nothing for the
/// seminumerical build to do), an open-shell molecule under
/// [`Reference::Restricted`], and everything [`Cosx::new`], the SCF driver
/// and the Coulomb provider refuse; propagates memory exhaustion and
/// cancellation.
pub fn run(ctx: &Ctx, job: &Job<'_>) -> Result<Outcome> {
    ctx.check_cancelled()?;
    let exact_exchange = job.xc.map_or(1.0, FockContribution::exact_exchange);
    if !(exact_exchange.is_finite() && exact_exchange > 0.0 && exact_exchange <= 1.0) {
        return Err(QError::Unsupported {
            what: format!(
                "seminumerical exchange for a functional with exact-exchange fraction \
                 {exact_exchange}"
            ),
            hint: Some(
                "a pure functional builds no exchange matrix; run it with the Coulomb \
                 provider alone"
                    .into(),
            ),
        });
    }
    let occupation = job.mol.occupation()?;
    if job.reference == Reference::Restricted && occupation.alpha != occupation.beta {
        return Err(invalid(
            "reference",
            format!(
                "a restricted solve needs paired electrons; this molecule has {} alpha and \
                 {} beta",
                occupation.alpha, occupation.beta
            ),
        ));
    }
    let check = check_level(job)?;

    let engine = MdEngine::new();
    let one = |operator| engine.one_electron(ctx, job.mol, job.basis, operator, Derivative::Value);
    let overlap = one(OneElectronOperator::Overlap)?;
    let core = one(OneElectronOperator::Kinetic)?
        .axpy(1.0, &one(OneElectronOperator::NuclearAttraction)?)?;
    let working = Cosx::new(ctx, job.mol, job.basis, job.exchange)?;
    let composite = Composite::new(job.coulomb, &working);
    let hamiltonian = Hamiltonian {
        overlap: &overlap,
        core: &core,
        interaction: &composite,
        constant: Energy::hartree(job.mol.nuclear_repulsion()?),
    };
    let mut scf = job.scf;
    scf.provider_workspace_bytes = scf
        .provider_workspace_bytes
        .checked_add(working.provider_workspace_bytes()?)
        .ok_or_else(|| invalid("workspace", "provider workspace size overflow"))?;

    let state = converge(ctx, job, hamiltonian, occupation, scf)?;

    let reference = Cosx::new(
        ctx,
        job.mol,
        job.basis,
        Settings {
            level: check,
            ..job.exchange
        },
    )?;
    let grid = diagnostics::between(ctx, &working, &reference, &state.density(), exact_exchange)?;
    let mut budget = state.budget().clone();
    budget.push(grid.term.clone());
    budget.omitted.push(
        "seminumerical-exchange quadrature error beyond the measured grid-level change; it is \
         not variationally bounded"
            .to_owned(),
    );
    Ok(Outcome {
        energy_total: state.energy_total(),
        points: working.points(),
        state,
        exact_exchange,
        grid,
        budget,
    })
}

/// The level the grid term compares against: the job's, or the neighbour of
/// the working level.
fn check_level(job: &Job<'_>) -> Result<GridLevel> {
    match job.check {
        Some(level) if level == job.exchange.level => Err(invalid(
            "check",
            "the check level is the working level; the grid term would be zero by construction",
        )),
        Some(level) => Ok(level),
        None => job
            .exchange
            .level
            .finer()
            .or_else(|| job.exchange.level.coarser())
            .ok_or_else(|| invalid("check", "there is no second grid level to compare with")),
    }
}

/// Hand the composed Hamiltonian to the shared finite-basis driver.
fn converge(
    ctx: &Ctx,
    job: &Job<'_>,
    hamiltonian: Hamiltonian<'_>,
    occupation: qemicore_mol::Occupation,
    scf: finite_basis::Settings,
) -> Result<Converged> {
    let restricted_guess = job.guess.map(|g| g[0]);
    let Some(xc) = job.xc else {
        return Ok(match job.reference {
            Reference::Restricted => Converged::Restricted(finite_basis::run_rhf(
                ctx,
                hamiltonian,
                occupation.alpha,
                scf,
                restricted_guess,
            )?),
            Reference::Unrestricted => Converged::Unrestricted(finite_basis::run_uhf(
                ctx,
                hamiltonian,
                occupation,
                scf,
                job.guess,
            )?),
        });
    };
    let settings = contributed::Settings {
        scf,
        contribution_workspace_bytes: job.xc_workspace_bytes,
    };
    Ok(match job.reference {
        Reference::Restricted => Converged::Restricted(
            contributed::run_rhf(
                ctx,
                hamiltonian,
                occupation.alpha,
                settings,
                restricted_guess,
                xc,
            )?
            .scf,
        ),
        Reference::Unrestricted => Converged::Unrestricted(
            contributed::run_uhf(ctx, hamiltonian, occupation, settings, job.guess, xc)?.scf,
        ),
    })
}

/// What the molecular drivers need beyond a [`Job`].
#[derive(Debug, Clone, Copy)]
pub struct Molecular<'a> {
    /// The guess the iteration starts from. The job's own `guess` — orbital
    /// frames — belongs to the finite-basis driver and must be `None`.
    pub guess: InitialGuess,
    /// What the job's Coulomb provider is, for the result's record: its
    /// representation and whatever changes its numbers (`"dense"`,
    /// `"density-fitted, def2-universal-JKFIT"`).
    pub coulomb: &'a str,
}

/// What [`run_molecular`] returns: [`run`]'s outcome, and the record of the
/// interaction the molecular driver ran on.
#[derive(Debug, Clone)]
pub struct MolecularOutcome {
    /// Energy, state, grid term and budget, as [`run`] reports them.
    pub outcome: Outcome,
    /// The interaction as the driver recorded it: identity, who scaled the
    /// exchange and by how much, and the modes the iteration ran under.
    pub provider: Record,
}

/// [`run`] through the molecular SCF drivers instead of the finite-basis one.
///
/// The same composition — the job's Coulomb provider beside a [`Cosx`]
/// exchange — handed to [`qemicore_scf::provider`], so the run starts from
/// an atomic-density (or other named) guess and has the Newton rescue and,
/// for Hartree–Fock, the stability analysis, all taking their contractions
/// from the composition. `job.scf` supplies the controls; `job.guess` must
/// be `None`. The grid term is measured afterwards exactly as [`run`]
/// measures it.
///
/// With `job.xc` set the Newton step uses the Hessian of the Coulomb and
/// seminumerical-exchange part alone and no stability analysis is run, as
/// for any Kohn–Sham run of the molecular drivers.
///
/// # Errors
/// As [`run`], and refuses a job that carries orbital-frame guesses. The
/// state cannot be converted to a molecular reference for analytic
/// derivatives ([`Record::require`] refuses by name).
pub fn run_molecular(
    ctx: &Ctx,
    job: &Job<'_>,
    molecular: Molecular<'_>,
) -> Result<MolecularOutcome> {
    ctx.check_cancelled()?;
    if job.guess.is_some() {
        return Err(invalid(
            "guess",
            "the molecular drivers start from a named guess (`Molecular::guess`); orbital \
             frames are the finite-basis driver's, through `run`",
        ));
    }
    let exact_exchange = exchange_fraction(job)?;
    let occupation = job.mol.occupation()?;
    if job.reference == Reference::Restricted && occupation.alpha != occupation.beta {
        return Err(invalid(
            "reference",
            format!(
                "a restricted solve needs paired electrons; this molecule has {} alpha and \
                 {} beta",
                occupation.alpha, occupation.beta
            ),
        ));
    }
    let check = check_level(job)?;
    ctx.memory().check(job.xc_workspace_bytes)?;

    let engine = MdEngine::new();
    let working = Cosx::new(ctx, job.mol, job.basis, job.exchange)?;
    let composite = Composite::new(job.coulomb, &working);
    let identity = composite.identity(molecular.coulomb);
    let mut interaction = composite.interaction(&identity)?;
    interaction.workspace_bytes = interaction
        .workspace_bytes
        .checked_add(job.scf.provider_workspace_bytes)
        .ok_or_else(|| invalid("workspace", "provider workspace size overflow"))?;
    let settings = supplied::molecular_settings(job.scf, molecular.guess);

    let (state, record) = match job.reference {
        Reference::Restricted => {
            let run = supplied::run_rhf(
                ctx,
                job.mol,
                job.basis,
                &engine,
                settings,
                interaction,
                job.xc,
            )?;
            (Converged::Restricted(run.scf), run.provider)
        }
        Reference::Unrestricted => {
            let run = supplied::run_uhf(
                ctx,
                job.mol,
                job.basis,
                &engine,
                settings,
                interaction,
                job.xc,
            )?;
            (Converged::Unrestricted(run.scf), run.provider)
        }
    };

    let reference = Cosx::new(
        ctx,
        job.mol,
        job.basis,
        Settings {
            level: check,
            ..job.exchange
        },
    )?;
    let grid = diagnostics::between(ctx, &working, &reference, &state.density(), exact_exchange)?;
    let mut budget = state.budget().clone();
    budget.push(grid.term.clone());
    budget.omitted.push(
        "seminumerical-exchange quadrature error beyond the measured grid-level change; it is \
         not variationally bounded"
            .to_owned(),
    );
    Ok(MolecularOutcome {
        outcome: Outcome {
            energy_total: state.energy_total(),
            points: working.points(),
            state,
            exact_exchange,
            grid,
            budget,
        },
        provider: record,
    })
}

/// The exact-exchange fraction of a job, refused when there is no exchange
/// for the seminumerical build to supply.
fn exchange_fraction(job: &Job<'_>) -> Result<f64> {
    let exact_exchange = job.xc.map_or(1.0, FockContribution::exact_exchange);
    if exact_exchange.is_finite() && exact_exchange > 0.0 && exact_exchange <= 1.0 {
        return Ok(exact_exchange);
    }
    Err(QError::Unsupported {
        what: format!(
            "seminumerical exchange for a functional with exact-exchange fraction \
             {exact_exchange}"
        ),
        hint: Some(
            "a pure functional builds no exchange matrix; run it with the Coulomb \
             provider alone"
                .into(),
        ),
    })
}
