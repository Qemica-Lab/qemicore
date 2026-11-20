//! A Hartree–Fock calculation whose two-electron Fock builds run over
//! several worker processes.
//!
//! [`DistributedJk`] is a [`TwoElectron`] provider: the integral-direct
//! `J`/`K` build of `qemicore_ints::direct`, with its shell-pair tasks cut
//! into tiles and the tiles computed by the workers of a [`Session`].
//! [`run_rhf`] and [`run_uhf`] hand it to the supplied-interaction drivers
//! (`qemicore_scf::provider::{run_rhf, run_uhf}`), so preparation, guess, DIIS, the
//! Newton rescue and the stability analysis are the native ones, and every
//! Coulomb and exchange contraction of the run — Fock builds and response
//! contractions alike — is distributed.
//!
//! # What the result depends on
//!
//! The tile length ([`Tiling::tile_tasks`]) and nothing else of the
//! distribution. Each tile's partial is a pure function of the problem, the
//! densities and the tile; tiles are folded in tile order. The number of
//! workers, which worker computed which tile, the order tiles arrived in,
//! workers lost mid-build and the coordinator computing the rest itself all
//! leave the bits alone.
//!
//! At one task per tile ([`Tiling::EXACT`], the default) the fold is the
//! in-process build's own — the same accumulators added in the same order —
//! so `J` and `K` are bitwise those of `Direct::coulomb_exchange`, and the
//! SCF is bitwise the native integral-direct RHF (`FockBuild::Direct`). A
//! longer tile sends fewer, larger messages and associates the same
//! additions differently: the matrices then differ from the in-process ones
//! in the last bits, and still not at all between worker counts. The tile
//! length is therefore part of [`DistributedJk::identity`]; the workers are
//! not.
//!
//! # What crosses the network
//!
//! Per build, the densities to every worker (`n²` values each) and one `J`
//! and one `K` per non-empty tile back (`2n²` values each). At one task per
//! tile that is `2n²` per surviving shell pair — the in-process build's own
//! accumulators, which it never had to move. It is the price of bitwise
//! equality with the in-process build, and [`Tiling`] is how to stop paying
//! it.
//!
//! # What is not here
//!
//! - **Restricted-open SCF.** The provider serves it (the paired build);
//!   only the RHF and UHF entry points are here.
//! - **Density-weighted screening with a recorded bound**, refused by the
//!   task API: its ledger would have to be merged across workers.
//! - **DFT grids and correlated methods**: of the electronic-structure work
//!   only the direct and the density-fitted `J`/`K` builds are distributed
//!   (the fitted one in `crate::df`; the statevector simulator is the
//!   crate's other distributed calculation, in `crate::statevector`).
//! - **MPI**, by decision (2026-10-18): workers are plain TCP over
//!   `std::net`, so nothing is added to the dependency set.
//! - **Encryption and authentication.** See [`crate::token`].

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ints::direct::tasks::{Parts, Symmetry};
use qemicore_ints::{Direct, IntegralEngine, Screening};
use qemicore_mol::Molecule;
use qemicore_scf::driver::ScfSettings;
use qemicore_scf::finite_basis::{RhfResult, UhfResult};
use qemicore_scf::provider::{self, Capabilities, Exchange, Interaction, Outcome};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::{SpinPair, TwoElectron};

use crate::coordinator::{Handle, Ledger, Pass, Session, execute};
use crate::wire::{Message, encode_basis};

/// How the task list is cut into tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tiling {
    /// Consecutive tasks per tile, at least one.
    pub tile_tasks: usize,
}

impl Tiling {
    /// One task per tile: bitwise the in-process build.
    pub const EXACT: Self = Self { tile_tasks: 1 };
}

impl Default for Tiling {
    fn default() -> Self {
        Self::EXACT
    }
}

/// The integral-direct `J`/`K` build, distributed.
pub struct DistributedJk {
    direct: Direct,
    basis: BasisSet,
    tiling: Tiling,
    problem: u64,
    builds: AtomicU64,
    session: Mutex<Session>,
    identity: String,
}

impl std::fmt::Debug for DistributedJk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DistributedJk")
            .field("identity", &self.identity)
            .field("nbf", &self.direct.nbf())
            .finish_non_exhaustive()
    }
}

pub(crate) static PROBLEMS: AtomicU64 = AtomicU64::new(1);

impl DistributedJk {
    /// Prepare `basis` here and on every worker of `session`.
    ///
    /// The coordinator builds its own handle — it is the reference every
    /// worker's is checked against, and what computes the tiles no worker
    /// returns.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a zero tile length or a worker that
    /// prepared a different handle; the handle's own errors; cancellation.
    pub fn new(
        ctx: &Ctx,
        basis: &BasisSet,
        screening: Screening,
        tiling: Tiling,
        mut session: Session,
    ) -> Result<Self> {
        if tiling.tile_tasks == 0 {
            return Err(QError::InvalidInput {
                field: "dist.tiling.tile_tasks".into(),
                message: "a tile holds at least one task".into(),
            });
        }
        let direct = Direct::new(ctx, basis, screening)?;
        let problem = PROBLEMS.fetch_add(1, Ordering::Relaxed);
        let (message, payload) = encode_basis(problem, basis, screening.threshold);
        let handle = Handle {
            what: "integral-direct handle",
            tasks: direct.task_count(),
            fingerprint: direct.fingerprint(),
        };
        session.prepare(ctx, problem, &message, &payload, &handle)?;
        let identity = format!(
            "distributed integral-direct J/K (Schwarz threshold {:e}, {} task(s) per tile{})",
            screening.threshold,
            tiling.tile_tasks,
            if tiling == Tiling::EXACT {
                "; bitwise the in-process direct build"
            } else {
                ""
            }
        );
        Ok(Self {
            direct,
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

    /// Workers still in the session.
    ///
    /// # Panics
    /// Never in practice: a poisoned session lock reports zero.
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

    /// The fold's accumulators and the densities' copy for a paired build:
    /// the coordinator's transient beyond the returned matrices.
    #[must_use]
    pub fn workspace_bytes(&self) -> u64 {
        let n = self.direct.nbf() as u64;
        6 * n * n * size_of::<f64>() as u64
    }

    /// `(J, K)` of every density in one split pass; a part not asked for is
    /// zero.
    ///
    /// # Errors
    /// A density of the wrong shape, symmetry or with a non-finite element;
    /// memory admission; cancellation.
    pub fn build(
        &self,
        ctx: &Ctx,
        densities: &[&Matrix<f64>],
        parts: Parts,
        symmetry: Symmetry,
        operation: &str,
    ) -> Result<Vec<(Matrix<f64>, Matrix<f64>)>> {
        let n = self.direct.nbf();
        for density in densities {
            if density.rows() != n || density.cols() != n {
                return Err(invalid(
                    "density must match the interaction's square basis dimension",
                ));
            }
            finite(density)?;
            symmetry.require(density, operation)?;
        }
        let mut session = self.session.lock().map_err(|_| QError::Internal {
            location: "dist::fock".into(),
            message: "the session lock was poisoned by an earlier panic".into(),
        })?;
        let build = self.builds.fetch_add(1, Ordering::Relaxed);
        let local = |ctx: &Ctx, tasks: std::ops::Range<usize>| {
            self.direct.task_partials(ctx, densities, parts, tasks)
        };
        let pass = Pass {
            build,
            nbf: n,
            densities: densities.len(),
            parts,
            tile_tasks: self.tiling.tile_tasks,
            tasks: self.direct.task_count(),
            inputs: density_inputs(build, self.problem, densities, parts),
            local: &local,
        };
        let total = execute(&ctx.child("dist"), &mut session, &pass)?;
        let out = total.into_matrices();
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
        symmetry: Symmetry,
        operation: &str,
    ) -> Result<(Matrix<f64>, Matrix<f64>)> {
        self.build(ctx, &[density], parts, symmetry, operation)?
            .pop()
            .ok_or_else(|| QError::Internal {
                location: "dist::fock".into(),
                message: "a pass returned no matrices".into(),
            })
    }
}

/// The [`Message::Density`] of a direct build and its row-major payload.
pub(crate) fn density_inputs(
    build: u64,
    problem: u64,
    densities: &[&Matrix<f64>],
    parts: Parts,
) -> (Message, Vec<f64>) {
    let payload = densities
        .iter()
        .flat_map(|d| {
            let n = d.rows();
            (0..n).flat_map(move |i| (0..n).map(move |j| d.get(i, j)))
        })
        .collect();
    (
        Message::Density {
            build,
            problem,
            densities: densities.len() as u64,
            coulomb: parts.coulomb,
            exchange: parts.exchange,
        },
        payload,
    )
}

pub(crate) fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "basis.two_electron".into(),
        message: message.into(),
    }
}

pub(crate) fn finite(matrix: &Matrix<f64>) -> Result<()> {
    if matrix.as_slice().iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(QError::Numeric {
            operation: "two-electron contraction".into(),
            message: "nonfinite contraction input or output".into(),
        })
    }
}

const COULOMB: Parts = Parts {
    coulomb: true,
    exchange: false,
};
const EXCHANGE: Parts = Parts {
    coulomb: false,
    exchange: true,
};

impl TwoElectron for DistributedJk {
    type Value = f64;

    /// As the native direct handle: a fixed linear map of the density.
    fn supports_density_differences(&self) -> bool {
        true
    }

    fn build_g(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        let (j, k) = self.one(ctx, density, Parts::BOTH, Symmetry::Symmetric, "build_g")?;
        j.axpy(-0.5, &k)
    }

    fn build_j(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        Ok(self
            .one(ctx, density, COULOMB, Symmetry::Symmetric, "build_j")?
            .0)
    }

    fn build_jk(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        self.one(ctx, density, Parts::BOTH, Symmetry::Symmetric, "build_jk")
    }

    fn build_jk_pair(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
    ) -> Result<SpinPair<f64>> {
        let mut out = self.build(
            ctx,
            &[alpha, beta],
            Parts::BOTH,
            Symmetry::Symmetric,
            "build_jk_pair",
        )?;
        let missing = || QError::Internal {
            location: "dist::fock".into(),
            message: "a paired pass returned fewer than two densities' matrices".into(),
        };
        let (jb, kb) = out.pop().ok_or_else(missing)?;
        let (ja, ka) = out.pop().ok_or_else(missing)?;
        Ok((ja, ka, jb, kb))
    }

    fn build_exchange_general(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        Ok(self
            .one(
                ctx,
                density,
                EXCHANGE,
                Symmetry::General,
                "build_exchange_general",
            )?
            .1)
    }

    fn build_exchange_antisymmetric(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
    ) -> Result<Matrix<f64>> {
        Ok(self
            .one(
                ctx,
                density,
                EXCHANGE,
                Symmetry::Antisymmetric,
                "build_exchange_antisymmetric",
            )?
            .1)
    }
}

/// Closed-shell Hartree–Fock with every two-electron contraction distributed.
///
/// The supplied-interaction driver of `qemicore_scf::provider` with `jk` as
/// its provider, declared bare exchange, responsive (Newton steps and
/// stability analysis use the same distributed map) and the native kernel
/// (the Coulomb operator over the run's basis with the native direct
/// handle's screening), so a molecular reference for analytic derivatives
/// can be taken from the outcome.
///
/// # Errors
/// [`QError::InvalidInput`] when `basis` is not the basis `jk` was prepared
/// on; then as `qemicore_scf::provider::run_rhf`, with every distributed
/// build's errors and cancellation propagated.
pub fn run_rhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    jk: &DistributedJk,
) -> Result<Outcome<RhfResult>> {
    same_basis(basis, &jk.basis)?;
    provider::run_rhf(ctx, mol, basis, engine, settings, jk.interaction(), None)
}

/// Unrestricted Hartree–Fock with every two-electron contraction distributed.
///
/// As [`run_rhf`], through `qemicore_scf::provider::run_uhf`: each iteration's
/// α and β builds are one paired pass over the workers
/// ([`TwoElectron::build_jk_pair`], both densities in one tile sweep), so the
/// traffic per build is that of one restricted build with two densities. At
/// [`Tiling::EXACT`] the pair is bitwise `Direct::coulomb_exchange_pair`, and
/// the SCF is bitwise the native integral-direct UHF.
///
/// # Errors
/// As [`run_rhf`], and as `qemicore_scf::provider::run_uhf`.
pub fn run_uhf(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    jk: &DistributedJk,
) -> Result<Outcome<UhfResult>> {
    same_basis(basis, &jk.basis)?;
    provider::run_uhf(ctx, mol, basis, engine, settings, jk.interaction(), None)
}

impl DistributedJk {
    /// The provider as the supplied-interaction drivers take it: bare
    /// exchange, responsive, the native kernel.
    fn interaction(&self) -> Interaction<'_> {
        Interaction {
            provider: self,
            identity: self.identity(),
            capabilities: Capabilities {
                exchange: Exchange::Bare,
                response: true,
                native_kernel: true,
            },
            workspace_bytes: self.workspace_bytes(),
        }
    }
}

/// Refuse a run over another basis than the one the build was prepared on.
pub(crate) fn same_basis(run: &BasisSet, prepared: &BasisSet) -> Result<()> {
    if run.shells == prepared.shells {
        return Ok(());
    }
    Err(QError::InvalidInput {
        field: "dist.basis".into(),
        message: format!(
            "the run's basis ({}, {} shells) is not the one the distributed build was prepared \
             on ({}, {} shells)",
            run.name,
            run.shells.len(),
            prepared.name,
            prepared.shells.len()
        ),
    })
}
