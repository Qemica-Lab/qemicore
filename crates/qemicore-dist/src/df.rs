//! A Hartree–Fock calculation whose density-fitted Fock builds run over
//! several worker processes.
//!
//! [`DistributedDf`] is a [`TwoElectron`] provider: the density-fitted
//! (RI-J/RI-K) contractions of `qemicore_ints::rij`, cut along the auxiliary
//! index into tiles of consecutive auxiliary functions and computed by the
//! workers of a [`Session`]. Every contraction there ends in a running sum
//! over the auxiliary index whose `P`-th term reads only the `P`-th slab of
//! the fitted tensor, so the auxiliary functions are the build's tasks
//! (`qemicore_ints::rij::tasks`), exactly as the shell pairs are the direct
//! build's.
//!
//! # What the result depends on
//!
//! The fitted tensor and the tile length, nothing else of the distribution.
//! At one auxiliary function per tile ([`Tiling::EXACT`], the default) the
//! fold is the in-process running sum, term for term, so `J`, `K` (symmetric,
//! from the density's eigendecomposition or from the occupied orbitals) and
//! the general exchange are bitwise `rij::coulomb`,
//! `rij::exchange_symmetric`, `rij::exchange_from_orbitals` and
//! `rij::exchange_general`; the SCF is bitwise the supplied-interaction
//! driver over the in-process fitted integrals (`Repulsion::Fitted`), which
//! the tests also find bitwise the native density-fitted RHF and UHF
//! (`FockBuild::DensityFitted`) on water and its cation. A longer tile
//! changes the association, and still not the bits between worker counts.
//!
//! The coordinator fits the tensor, and so does every worker, from the same
//! two bases sent as bit patterns; a worker whose tensor differs by one bit
//! (another build of the integral code) is refused by the fingerprint. The
//! density's factor for the symmetric exchange — an eigendecomposition, or
//! the occupied orbitals — is computed once, on the coordinator, and sent
//! with the density.
//!
//! # What crosses the network
//!
//! Per build, the densities (and their factors) to every worker, and one
//! `J` and one `K` per tile back. At one auxiliary function per tile that is
//! `2n²` values per auxiliary function — far more than the build's
//! arithmetic would suggest, the price of bitwise equality, which
//! [`Tiling`] stops paying.
//!
//! # What is not here
//!
//! - **A split fit.** Every worker holds the whole fitted tensor
//!   (`naux · n²` values): the tiles divide the arithmetic, not the storage.
//!   The fit inverts the whole metric and is not distributed.
//! - **The native DF driver's record**: the run goes through the
//!   supplied-interaction driver (`qemicore_scf::provider`), so the result
//!   carries the provider's record, not the native fit's `FittingInfo`.
//! - Restricted-open SCF entry points, DFT grids and correlated methods.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::IntegralEngine;
use qemicore_ints::df::{self, Fitted};
use qemicore_ints::direct::tasks::{Parts, Symmetry};
use qemicore_ints::rij::tasks::{Exchange, Factor, aux_partials, fingerprint, into_matrices};
use qemicore_mol::Molecule;
use qemicore_scf::driver::ScfSettings;
use qemicore_scf::finite_basis::{RhfResult, UhfResult};
use qemicore_scf::provider::{self, Capabilities, Interaction, Outcome};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::{Orbitals, SpinPair, TwoElectron};

use crate::coordinator::{Handle, Ledger, Pass, Session, execute};
use crate::fock::{PROBLEMS, Tiling, finite, invalid, same_basis};
use crate::wire::{FittedExchange, Message, encode_fitted};

/// The density-fitted `J`/`K` build, distributed.
pub struct DistributedDf {
    fitted: Fitted,
    basis: BasisSet,
    tiling: Tiling,
    problem: u64,
    builds: AtomicU64,
    session: Mutex<Session>,
    identity: String,
}

impl std::fmt::Debug for DistributedDf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DistributedDf")
            .field("identity", &self.identity)
            .field("nbf", &self.fitted.nbf)
            .field("naux", &self.fitted.naux)
            .finish_non_exhaustive()
    }
}

impl DistributedDf {
    /// Fit `basis` over `auxiliary` here and on every worker of `session`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a zero tile length or a worker that
    /// fitted a different tensor; the fit's own errors; cancellation.
    pub fn new(
        ctx: &Ctx,
        basis: &BasisSet,
        auxiliary: &BasisSet,
        tiling: Tiling,
        mut session: Session,
    ) -> Result<Self> {
        if tiling.tile_tasks == 0 {
            return Err(QError::InvalidInput {
                field: "dist.tiling.tile_tasks".into(),
                message: "a tile holds at least one auxiliary function".into(),
            });
        }
        let fitted = df::fit(ctx, basis, auxiliary)?;
        let problem = PROBLEMS.fetch_add(1, Ordering::Relaxed);
        let (message, payload) = encode_fitted(problem, basis, auxiliary);
        let handle = Handle {
            what: "fitted tensor",
            tasks: fitted.naux,
            fingerprint: fingerprint(&fitted),
        };
        session.prepare(ctx, problem, &message, &payload, &handle)?;
        let identity = format!(
            "distributed density-fitted J/K (auxiliary basis {}, {} retained of {}; {} \
             auxiliary function(s) per tile{})",
            auxiliary.name,
            fitted.naux,
            fitted.naux_offered,
            tiling.tile_tasks,
            if tiling == Tiling::EXACT {
                "; bitwise the in-process fitted build"
            } else {
                ""
            }
        );
        Ok(Self {
            fitted,
            basis: basis.clone(),
            tiling,
            problem,
            builds: AtomicU64::new(1),
            session: Mutex::new(session),
            identity,
        })
    }

    /// What ran: the approximation and every setting that changes its
    /// numbers. The workers are not in it, because they change none.
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// The tiling in force.
    #[must_use]
    pub fn tiling(&self) -> Tiling {
        self.tiling
    }

    /// The coordinator's fitted tensor, the one every worker matched.
    #[must_use]
    pub fn fitted(&self) -> &Fitted {
        &self.fitted
    }

    /// Workers still in the session.
    #[must_use]
    pub fn live_workers(&self) -> usize {
        self.session.lock().map_or(0, |s| s.live())
    }

    /// Who computed what so far.
    #[must_use]
    pub fn ledger(&self) -> Ledger {
        self.session
            .lock()
            .map(|s| s.ledger().clone())
            .unwrap_or_default()
    }

    /// The fold's accumulators, the densities' and factors' copies for a
    /// paired build, and one tile's terms: the coordinator's transient beyond
    /// the returned matrices.
    #[must_use]
    pub fn workspace_bytes(&self) -> u64 {
        let n = self.fitted.nbf as u64;
        10 * n * n * size_of::<f64>() as u64
    }

    /// `(J, K)` of every density in one split pass, the exchange formed as
    /// `exchange` says; a part not asked for is zero.
    ///
    /// # Errors
    /// A density of the wrong shape, symmetry or with a non-finite element;
    /// memory admission; cancellation.
    pub fn build(
        &self,
        ctx: &Ctx,
        densities: &[&Matrix<f64>],
        parts: Parts,
        exchange: Exchange<'_>,
    ) -> Result<Vec<(Matrix<f64>, Matrix<f64>)>> {
        let n = self.fitted.nbf;
        for density in densities {
            if density.rows() != n || density.cols() != n {
                return Err(invalid(
                    "density must match the interaction's square basis dimension",
                ));
            }
            finite(density)?;
        }
        let mut session = self.session.lock().map_err(|_| QError::Internal {
            location: "dist::df".into(),
            message: "the session lock was poisoned by an earlier panic".into(),
        })?;
        let build = self.builds.fetch_add(1, Ordering::Relaxed);
        let local = |ctx: &Ctx, tasks: std::ops::Range<usize>| {
            aux_partials(ctx, &self.fitted, densities, parts, exchange, tasks)
                .map(|terms| terms.into_iter().map(Some).collect())
        };
        let pass = Pass {
            build,
            nbf: n,
            densities: densities.len(),
            parts,
            tile_tasks: self.tiling.tile_tasks,
            tasks: self.fitted.naux,
            inputs: inputs(build, self.problem, densities, parts, exchange),
            local: &local,
        };
        let total = execute(&ctx.child("dist"), &mut session, &pass)?;
        let out = into_matrices(total, exchange);
        for (j, k) in &out {
            finite(j)?;
            finite(k)?;
        }
        Ok(out)
    }

    fn one(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
        parts: Parts,
        exchange: Exchange<'_>,
    ) -> Result<(Matrix<f64>, Matrix<f64>)> {
        self.build(ctx, &[density], parts, exchange)?
            .pop()
            .ok_or_else(|| QError::Internal {
                location: "dist::df".into(),
                message: "a pass returned no matrices".into(),
            })
    }

    /// The symmetric exchange's factor of a density, as the in-process build
    /// computes it.
    fn factor(&self, ctx: &Ctx, density: &Matrix<f64>, operation: &str) -> Result<Factor> {
        Symmetry::Symmetric.require(density, operation)?;
        Factor::of_density(ctx, density, &self.fitted)
    }

    /// The factor of an occupied-orbital hint, checked as the in-process
    /// trait boundary checks it.
    fn orbital_factor(&self, density: &Matrix<f64>, orbitals: Orbitals<'_>) -> Result<Factor> {
        Symmetry::Symmetric.require(density, "build_jk")?;
        if orbitals.coefficients.rows() != density.rows()
            || orbitals.occupied > orbitals.coefficients.cols()
            || !orbitals.scale.is_finite()
            || orbitals.scale < 0.
        {
            return Err(invalid("invalid occupied-orbital factorization hint"));
        }
        finite(orbitals.coefficients)?;
        Factor::of_orbitals(
            orbitals.coefficients,
            orbitals.occupied,
            orbitals.scale,
            &self.fitted,
        )
    }

    fn pair(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
        factors: &[Factor],
    ) -> Result<SpinPair<f64>> {
        let mut out = self.build(ctx, &[alpha, beta], Parts::BOTH, Exchange::Factors(factors))?;
        let missing = || QError::Internal {
            location: "dist::df".into(),
            message: "a paired pass returned fewer than two densities' matrices".into(),
        };
        let (jb, kb) = out.pop().ok_or_else(missing)?;
        let (ja, ka) = out.pop().ok_or_else(missing)?;
        Ok((ja, ka, jb, kb))
    }
}

/// The [`Message::FittedInputs`] of a build and its payload: the densities
/// row-major, then each factor's values and signs.
fn inputs(
    build: u64,
    problem: u64,
    densities: &[&Matrix<f64>],
    parts: Parts,
    exchange: Exchange<'_>,
) -> (Message, Vec<f64>) {
    let mut payload: Vec<f64> = densities
        .iter()
        .flat_map(|d| {
            let n = d.rows();
            (0..n).flat_map(move |i| (0..n).map(move |j| d.get(i, j)))
        })
        .collect();
    let exchange = match (parts.exchange, exchange) {
        (false, _) => FittedExchange::None,
        (true, Exchange::General) => FittedExchange::General,
        (true, Exchange::Factors(factors)) => {
            for factor in factors {
                payload.extend_from_slice(&factor.values);
                payload.extend_from_slice(&factor.signs);
            }
            FittedExchange::Factors {
                columns: factors.iter().map(|f| f.columns as u64).collect(),
            }
        }
    };
    (
        Message::FittedInputs {
            build,
            problem,
            densities: densities.len() as u64,
            coulomb: parts.coulomb,
            exchange,
        },
        payload,
    )
}

const COULOMB: Parts = Parts {
    coulomb: true,
    exchange: false,
};
const EXCHANGE: Parts = Parts {
    coulomb: false,
    exchange: true,
};

impl TwoElectron for DistributedDf {
    type Value = f64;

    fn build_g(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        let factors = [self.factor(ctx, density, "build_g")?];
        let (j, k) = self.one(ctx, density, Parts::BOTH, Exchange::Factors(&factors))?;
        j.axpy(-0.5, &k)
    }

    fn build_j(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        Symmetry::Symmetric.require(density, "build_j")?;
        Ok(self.one(ctx, density, COULOMB, Exchange::General)?.0)
    }

    fn build_jk(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        let factors = [self.factor(ctx, density, "build_jk")?];
        self.one(ctx, density, Parts::BOTH, Exchange::Factors(&factors))
    }

    fn build_jk_pair(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
    ) -> Result<SpinPair<f64>> {
        let factors = [
            self.factor(ctx, alpha, "build_jk_pair")?,
            self.factor(ctx, beta, "build_jk_pair")?,
        ];
        self.pair(ctx, alpha, beta, &factors)
    }

    fn build_g_from_orbitals(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
        orbitals: Orbitals<'_>,
    ) -> Result<Matrix<f64>> {
        let factors = [self.orbital_factor(density, orbitals)?];
        let (j, k) = self.one(ctx, density, Parts::BOTH, Exchange::Factors(&factors))?;
        j.axpy(-0.5, &k)
    }

    fn build_jk_from_orbitals(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
        orbitals: Orbitals<'_>,
    ) -> Result<(Matrix<f64>, Matrix<f64>)> {
        let factors = [self.orbital_factor(density, orbitals)?];
        self.one(ctx, density, Parts::BOTH, Exchange::Factors(&factors))
    }

    fn build_jk_pair_from_orbitals(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
        alpha_orbitals: Orbitals<'_>,
        beta_orbitals: Orbitals<'_>,
    ) -> Result<SpinPair<f64>> {
        let factors = [
            self.orbital_factor(alpha, alpha_orbitals)?,
            self.orbital_factor(beta, beta_orbitals)?,
        ];
        self.pair(ctx, alpha, beta, &factors)
    }

    fn build_exchange_general(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        Ok(self.one(ctx, density, EXCHANGE, Exchange::General)?.1)
    }

    fn build_exchange_antisymmetric(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
    ) -> Result<Matrix<f64>> {
        Symmetry::Antisymmetric.require(density, "build_exchange_antisymmetric")?;
        Ok(self.one(ctx, density, EXCHANGE, Exchange::General)?.1)
    }
}

impl DistributedDf {
    /// The provider as the supplied-interaction drivers take it: bare
    /// exchange, responsive (the general exchange is the build's), and not
    /// the native kernel — a fitted Hamiltonian is a different one.
    #[must_use]
    pub fn interaction(&self) -> Interaction<'_> {
        Interaction {
            provider: self,
            identity: self.identity(),
            capabilities: Capabilities {
                exchange: provider::Exchange::Bare,
                response: true,
                native_kernel: false,
            },
            workspace_bytes: self.workspace_bytes(),
        }
    }
}

/// Closed-shell Hartree–Fock on the fitted Hamiltonian with every
/// two-electron contraction distributed, through
/// `qemicore_scf::provider::run_rhf` with [`DistributedDf::interaction`].
///
/// # Errors
/// [`QError::InvalidInput`] when `basis` is not the basis `df` was fitted
/// on; then as `qemicore_scf::provider::run_rhf`.
pub fn run_rhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    df: &DistributedDf,
) -> Result<Outcome<RhfResult>> {
    same_basis(basis, &df.basis)?;
    provider::run_rhf(ctx, mol, basis, engine, settings, df.interaction(), None)
}

/// Unrestricted Hartree–Fock on the fitted Hamiltonian, the α and β builds
/// of each iteration one paired pass. See [`run_rhf`].
///
/// # Errors
/// As [`run_rhf`], and as `qemicore_scf::provider::run_uhf`.
pub fn run_uhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    df: &DistributedDf,
) -> Result<Outcome<UhfResult>> {
    same_basis(basis, &df.basis)?;
    provider::run_uhf(ctx, mol, basis, engine, settings, df.interaction(), None)
}
