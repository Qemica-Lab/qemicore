//! One-shot density-matrix embedding theory for a closed-shell determinant.
//!
//! # The construction
//!
//! Work in the symmetrically orthogonalised basis of [`crate::fragment`],
//! where the determinant's per-spin density `D` is a projector. For a
//! fragment with orbital set `F` and environment `E` (everything else), the
//! fragment–environment block is decomposed,
//!
//! ```text
//! D_EF = U diag(σ) Vᵀ,
//! ```
//!
//! and the columns of `U` with `σ` above [`DmetSettings::bath_threshold`]
//! are the **bath orbitals**: at most as many as the fragment has orbitals.
//! This is the Schmidt decomposition of the determinant between `F` and `E`:
//! the fragment orbitals and the bath span a **cluster** in which the
//! determinant is again a closed-shell determinant, with an integer number
//! of electrons, and what is left of it — the **core**, with density
//! `D_core = D − W (WᵀDW) Wᵀ` for cluster orbitals `W` — is a determinant of
//! environment orbitals that the fragment is not entangled with. Both
//! statements are measured (idempotency of the cluster density, integrality
//! of its trace) and a construction that fails either is refused. A singular
//! value below the threshold marks a fragment orbital that is, to that
//! accuracy, empty or doubly occupied; it gets no bath partner, and every
//! dropped value is reported.
//!
//! # The embedding Hamiltonian
//!
//! Interacting-bath: the molecule's own Hamiltonian projected onto the
//! cluster, with the core determinant's Coulomb and exchange folded into the
//! one-body term,
//!
//! ```text
//! h̃_pq = h_pq + Σ_λσ D^core_λσ [2(pq|λσ) − (pλ|qσ)],   (pq|rs) unchanged,
//! ```
//!
//! over all cluster orbitals `p, q, r, s`. No correlation potential is added
//! (this is the one-shot form), so with the mean-field solver the cluster's
//! determinant is the reference's own, restricted — which is tested.
//!
//! # The energy
//!
//! Democratic partitioning (Wouters, Jiménez-Hoyos, Sun and Chan): the
//! fragment's share of the energy is everything whose first index lies on
//! the fragment, with the core–cluster interaction halved because the other
//! half belongs to whichever fragments hold the core,
//!
//! ```text
//! E_x = Σ_{p∈F} [ Σ_q ½(h_pq + h̃_pq) γ_pq + ½ Σ_qrs (pq|rs) Γ_pqrs ],
//! ```
//!
//! with `γ` and `Γ` the solver's spin-summed densities in the cluster. The
//! total is `Σ_x E_x` plus the nuclear repulsion, which is why the fragments
//! must partition the molecule.
//!
//! Each cluster's electrons on its own fragment, `N_x = Σ_{p∈F} γ_pp`, need
//! not add up to the molecule's. A single **global chemical potential** `μ`
//! is subtracted from the fragment orbitals' diagonal of every `h̃` and
//! adjusted until `|Σ_x N_x − N|` is within
//! [`DmetSettings::electron_tolerance`]; `Σ_x N_x` rises monotonically with
//! `μ`, so the root is bracketed by doubling steps and refined by regula
//! falsi (Illinois). `μ` enters the solve and not the energy expression.
//!
//! # Solvers
//!
//! * [`Solver::Casci`] — exact in the cluster; densities from its vector.
//! * [`Solver::MeanField`] — Hartree–Fock in the cluster. The embedding is
//!   exact at this level: the energy is the reference's and `μ = 0`.
//! * [`Solver::Ccsd`] — coupled cluster without the Λ equations has no
//!   density, so neither the partitioning above nor the chemical potential
//!   is available. What is implemented instead is the **amplitude-projected
//!   correlation energy** (Nusspickel and Booth): the cluster's mean-field
//!   fragment energy plus
//!   `Σ_{ii′jab} P_ii′ τ_i′j^ab [2(ia|jb) − (ib|ja)]`, with
//!   `τ = t₂ + t₁t₁` and `P` the projector of the cluster's occupied
//!   orbitals onto the fragment, at `μ = 0`. It is exact when the fragment
//!   is the whole molecule and is a different estimator from the democratic
//!   one otherwise; the result says which was used.
//! * [`Solver::CcsdT`] and [`Solver::Mp2`] are refused: the `(T)` energy is
//!   not available per occupied orbital from the triples module, and MP2 on
//!   a cluster is not a DMET solver this module validates.
//!
//! # Bath truncation
//!
//! [`DmetSettings::bath_truncation`] above the bath threshold discards bath
//! orbitals whose singular value lies between the two. The cluster is then
//! no longer exactly a determinant's: each discarded bath orbital `b` and its
//! fragment partner `f` share one electron per spin, with the smaller
//! occupation `n = ½ − (¼ − σ²)^½`, and the environment orbitals left
//! outside the cluster are rounded — the eigenvectors of the environment
//! density with the kept bath projected out, occupied above one half, form
//! the core. What the rounding moves is reported as the **discarded
//! weight**, `Σ min(λ, 1 − λ)` over those eigenvalues, in electrons per
//! spin; for exact Schmidt pairs it is `Σ n` over the discarded singular
//! values, which is tested. The cluster's reference determinant is the
//! projector onto the leading natural orbitals of the cluster density, its
//! electron count the molecule's less the rounded core. Nothing is exact
//! after truncation — not the mean-field solver's energy, not its electron
//! count — so the chemical potential is fitted for the mean-field solver
//! too, and no zero embedding term is claimed. At the default (zero) nothing
//! is discarded and the construction is the one above, bit for bit.
//!
//! # Local orbitals
//!
//! [`run_with`] takes the fragment orbitals [`crate::fragment::run_with`]
//! builds: Löwdin functions ([`run`]), intrinsic atomic orbitals or
//! meta-Löwdin orbitals.
//!
//! An open-shell (unrestricted) determinant is refused here and embedded by
//! [`crate::udmet`].
//!
//! Self-consistent DMET — a correlation potential fitted until the
//! mean-field and correlated densities agree — is [`crate::sc_dmet`], built
//! on this module's clusters and solvers.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::ao2mo;
use qemicore_corr::casci::{self, Sector};
use qemicore_corr::cc::{self, CcsdSettings, ccsd};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;

use crate::Reference;
use crate::fragment::{self, Fragmentation, LocalOrbitals};
use crate::linear::{self, congruence, mebibytes, trace_product};
use crate::rdm::{self, Densities};
use crate::scf::{self, MeanField, ScfSettings};
use crate::solve::{self, Solver};

/// Largest deviation of the cluster density from a projector, and of its
/// trace from an integer, that still counts as a determinant in the cluster.
pub const CLUSTER_TOLERANCE: f64 = 1e-8;

/// Doubling steps allowed while bracketing the chemical potential, from a
/// first step of [`FIRST_POTENTIAL_STEP`].
pub const MAX_BRACKET_STEPS: u32 = 12;

/// First trial chemical potential, in Hartree.
pub const FIRST_POTENTIAL_STEP: f64 = 0.02;

/// Settings for a one-shot DMET calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DmetSettings {
    /// The high-level solver for every cluster.
    pub solver: Solver,
    /// Singular values of the fragment–environment density block at or below
    /// this get no bath orbital.
    pub bath_threshold: f64,
    /// Largest `|Σ_x N_x − N|` accepted, in electrons.
    pub electron_tolerance: f64,
    /// Refinement steps allowed for the chemical potential after it is
    /// bracketed.
    pub max_potential_steps: u32,
    /// Bath orbitals whose singular value is above `bath_threshold` but at
    /// or below this are discarded and the environment rounded (module
    /// docs). `0`, the default, or anything at or below `bath_threshold`
    /// discards nothing; otherwise at most `0.1`.
    pub bath_truncation: f64,
    /// Convergence of the cluster Hartree–Fock the mean-field and
    /// coupled-cluster solvers start from.
    pub scf: ScfSettings,
    /// Coupled-cluster convergence; its frozen core must be `None`.
    pub ccsd: CcsdSettings,
}

impl Default for DmetSettings {
    fn default() -> Self {
        Self {
            solver: Solver::Casci,
            bath_threshold: 1e-6,
            electron_tolerance: 1e-8,
            max_potential_steps: 60,
            bath_truncation: 0.0,
            scf: ScfSettings::default(),
            ccsd: CcsdSettings::default(),
        }
    }
}

/// How a fragment energy was assembled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Partitioning {
    /// From the solver's one- and two-particle densities on the fragment.
    Democratic,
    /// The cluster mean-field's democratic energy plus the correlation
    /// energy of the amplitudes projected onto the fragment's share of the
    /// occupied orbitals.
    ProjectedAmplitudes,
}

/// One fragment's part of a DMET calculation.
#[derive(Debug, Clone)]
pub struct FragmentEnergy {
    /// The fragment's atoms, ascending.
    pub atoms: Vec<usize>,
    /// Fragment orbitals in the cluster.
    pub orbitals: usize,
    /// Bath orbitals in the cluster.
    pub bath_orbitals: usize,
    /// Electrons in the cluster: twice its occupied orbitals.
    pub cluster_electrons: usize,
    /// Doubly occupied core orbitals frozen outside the cluster.
    pub core_orbitals: usize,
    /// Singular values that gave bath orbitals, descending.
    pub singular_values: Vec<f64>,
    /// Singular values at or below the threshold, descending: fragment
    /// orbitals that got no bath partner.
    pub dropped_singular_values: Vec<f64>,
    /// Singular values whose bath orbitals were discarded by truncation,
    /// descending; empty without truncation.
    pub truncated_singular_values: Vec<f64>,
    /// Electrons per spin the rounding of the environment moved between the
    /// cluster and the core; zero without truncation.
    pub discarded_weight: f64,
    /// Electrons the reference determinant puts on the fragment.
    pub mean_field_electrons: f64,
    /// Electrons the solver puts on the fragment, at the final chemical
    /// potential. For the coupled-cluster solver, which has no density, this
    /// is the cluster mean-field's value.
    pub electrons: f64,
    /// The fragment's share of the electronic energy.
    pub energy: f64,
    /// The `T₁` diagnostic of the cluster, for the coupled-cluster solver.
    pub t1_diagnostic: Option<f64>,
}

/// What a one-shot DMET calculation produced.
#[derive(Debug, Clone)]
pub struct DmetResult {
    /// Total energy: the fragment energies plus the nuclear repulsion.
    pub energy_total: f64,
    /// Sum of the fragment energies.
    pub energy_electronic: f64,
    /// Electronic energy of the reference determinant, recomputed here from
    /// its orbitals and the supplied Hamiltonian.
    pub reference_energy: f64,
    /// The global chemical potential, in Hartree.
    pub chemical_potential: f64,
    /// `Σ_x N_x − N` at that potential, in electrons.
    pub electron_error: f64,
    /// Evaluations of every cluster the potential search took, the one at
    /// zero included.
    pub potential_evaluations: u32,
    /// How the fragment energies were assembled.
    pub partitioning: Partitioning,
    /// The solver used.
    pub solver: Solver,
    /// One entry per fragment, in the order given.
    pub fragments: Vec<FragmentEnergy>,
    /// The fragment orbitals: `"lowdin"`, `"intrinsic-atomic-orbitals"` or
    /// `"meta-lowdin"`.
    pub local_orbitals: &'static str,
    /// The embedding error where a theorem fixes it: zero, as a bound, when
    /// one fragment is the whole molecule or the solver is the mean field
    /// (and no bath orbital was truncated).
    /// `None` otherwise — one partition does not measure its own error;
    /// [`crate::pipeline`] measures it across fragment sizes.
    pub embedding_error: Option<ErrorTerm>,
}

/// One fragment's embedding problem.
#[derive(Debug, Clone)]
pub(crate) struct Cluster {
    /// Fragment orbitals: the first columns of `coefficients`.
    pub(crate) fragment_orbitals: usize,
    /// Atomic-orbital coefficients of the cluster orbitals, fragment first,
    /// then bath, `nbf × n`.
    pub(crate) coefficients: Matrix<f64>,
    /// The same orbitals in the orthonormal local basis the bath was built
    /// in, `nbf × n`.
    pub(crate) local: Matrix<f64>,
    /// Doubly occupied orbitals of the reference determinant in the cluster.
    pub(crate) pairs: usize,
    /// Doubly occupied core orbitals outside it.
    pub(crate) core_pairs: usize,
    /// The bare one-electron operator over the cluster.
    pub(crate) h_bare: Matrix<f64>,
    /// The one-electron operator with the core's mean field folded in.
    pub(crate) h_embed: Matrix<f64>,
    /// `(pq|rs)` over the cluster, flat `n⁴`.
    pub(crate) eri: Vec<f64>,
    /// The core determinant's electronic energy.
    pub(crate) core_energy: f64,
    /// The reference determinant's per-spin density in the cluster.
    pub(crate) density: Matrix<f64>,
    /// Singular values kept, descending.
    pub(crate) singular_values: Vec<f64>,
    /// Singular values dropped, descending.
    pub(crate) dropped: Vec<f64>,
    /// Singular values whose bath orbitals were truncated, descending.
    pub(crate) truncated: Vec<f64>,
    /// Electrons per spin moved by rounding the environment.
    pub(crate) discarded_weight: f64,
}

impl Cluster {
    /// Orbitals in the cluster.
    pub(crate) fn orbitals(&self) -> usize {
        self.coefficients.cols()
    }
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "embed/dmet".into(),
        message,
    }
}

/// Refuse a bath threshold that is not a small positive number.
///
/// # Errors
/// [`QError::InvalidInput`] outside `(0, 0.1]`.
pub(crate) fn check_bath_threshold(threshold: f64) -> Result<()> {
    if !(threshold.is_finite() && threshold > 0.0 && threshold <= 0.1) {
        return Err(invalid(
            "embed.dmet.bath_threshold",
            format!("the bath threshold must lie in (0, 0.1]; got {threshold:e}"),
        ));
    }
    Ok(())
}

/// The Schmidt decomposition of a closed-shell determinant between a set of
/// orthonormal orbitals and the rest.
#[derive(Debug, Clone)]
pub(crate) struct Schmidt {
    /// The cluster orbitals in the orthonormal basis the density is given in,
    /// `nbf × n`: the chosen orbitals as unit columns, then the bath.
    pub(crate) orbitals: Matrix<f64>,
    /// The determinant's per-spin density in the cluster.
    pub(crate) density: Matrix<f64>,
    /// Doubly occupied orbitals of the determinant in the cluster.
    pub(crate) pairs: usize,
    /// Singular values kept, descending.
    pub(crate) singular_values: Vec<f64>,
    /// Singular values dropped, descending.
    pub(crate) dropped: Vec<f64>,
    /// Singular values whose bath orbitals were truncated, descending.
    pub(crate) truncated: Vec<f64>,
    /// Electrons per spin moved by rounding the environment.
    pub(crate) discarded_weight: f64,
    /// The rounded core's per-spin density in the orthonormal basis, when
    /// bath orbitals were truncated; `None` when the core is the remainder
    /// of the determinant.
    pub(crate) core: Option<Matrix<f64>>,
}

/// Refuse a truncation threshold outside `{0} ∪ [0, 0.1]`.
///
/// # Errors
/// [`QError::InvalidInput`] for a negative, non-finite or too large value.
pub(crate) fn check_bath_truncation(truncation: f64) -> Result<()> {
    if !(truncation.is_finite() && (0.0..=0.1).contains(&truncation)) {
        return Err(invalid(
            "embed.dmet.bath_truncation",
            format!("the bath truncation threshold must lie in [0, 0.1]; got {truncation:e}"),
        ));
    }
    Ok(())
}

/// Bath orbitals of the orbital set `inside` from the per-spin density
/// `density` of a determinant of `occupied` doubly occupied orbitals, in the
/// orthonormal basis that density is written in.
///
/// This is the one bath construction of the crate: the molecular clusters of
/// [`cluster`] and the lattice clusters of [`crate::periodic_dmet`] both come
/// from it.
///
/// # Errors
/// [`QError::Numeric`] when the cluster density is not a projector with an
/// integer trace within [`CLUSTER_TOLERANCE`], and whatever the
/// decomposition raises.
pub(crate) fn schmidt(
    ctx: &Ctx,
    density: &Matrix<f64>,
    inside: &[usize],
    occupied: usize,
    index: usize,
    bath_threshold: f64,
) -> Result<Schmidt> {
    schmidt_truncated(ctx, density, inside, occupied, index, bath_threshold, 0.0)
}

/// [`schmidt`] with the bath orbitals whose singular values lie in
/// `(bath_threshold, truncation]` discarded and the environment rounded
/// (module docs). With nothing in that interval it is [`schmidt`].
///
/// # Errors
/// As [`schmidt`], and [`QError::Numeric`] for an environment orbital whose
/// occupation is too far from 0 or 1 to round, or a cluster left with more
/// electron pairs than orbitals.
pub(crate) fn schmidt_truncated(
    ctx: &Ctx,
    density: &Matrix<f64>,
    inside: &[usize],
    occupied: usize,
    index: usize,
    bath_threshold: f64,
    truncation: f64,
) -> Result<Schmidt> {
    let nbf = density.rows();
    let outside: Vec<usize> = (0..nbf).filter(|i| !inside.contains(i)).collect();
    let (nf, ne) = (inside.len(), outside.len());

    let mut block = Matrix::zeros(ne, nf);
    for (row, &e) in outside.iter().enumerate() {
        for (col, &f) in inside.iter().enumerate() {
            block.set(row, col, density.get(e, f));
        }
    }
    let schmidt = linear::svd(ctx, &block)?;
    let bath = schmidt
        .sigma
        .iter()
        .filter(|&&s| s > bath_threshold.max(truncation))
        .count();
    let n = nf + bath;

    let mut w = Matrix::zeros(nbf, n);
    for (col, &f) in inside.iter().enumerate() {
        w.set(f, col, 1.0);
    }
    for k in 0..bath {
        for (row, &e) in outside.iter().enumerate() {
            w.set(e, nf + k, schmidt.u.get(row, k));
        }
    }
    let cluster_density = congruence(density, &w)?;
    let truncated = schmidt.sigma[bath..]
        .iter()
        .take_while(|&&s| s > bath_threshold)
        .count();
    if truncated > 0 {
        return rounded(
            ctx,
            density,
            &outside,
            &schmidt,
            Bath {
                fragment: nf,
                kept: bath,
                truncated,
                occupied,
                index,
            },
            w,
            &cluster_density,
        );
    }

    let squared = cluster_density.matmul(&cluster_density)?;
    let idempotency = squared.axpy(-1.0, &cluster_density)?.max_abs();
    let mut trace = 0.0;
    for p in 0..n {
        trace += cluster_density.get(p, p);
    }
    let rounded = trace.round();
    if idempotency > CLUSTER_TOLERANCE || (trace - rounded).abs() > CLUSTER_TOLERANCE {
        return Err(numeric(format!(
            "fragment {index}: the reference determinant restricted to the fragment and its \
             {bath} bath orbitals is not a determinant (D² − D up to {idempotency:.3e}, \
             {trace:.10} electron pairs); the singular values dropped at the threshold \
             {bath_threshold:e} were {:?}",
            &schmidt.sigma[bath..]
        )));
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a trace within 1e-8 of a non-negative integer no larger than the cluster"
    )]
    let pairs = rounded.max(0.0) as usize;
    if pairs > occupied.min(n) {
        return Err(numeric(format!(
            "fragment {index}: {pairs} electron pairs in a cluster of {n} orbitals from a \
             determinant of {occupied}"
        )));
    }
    Ok(Schmidt {
        orbitals: w,
        density: cluster_density,
        pairs,
        singular_values: schmidt.sigma[..bath].to_vec(),
        dropped: schmidt.sigma[bath..].to_vec(),
        truncated: Vec::new(),
        discarded_weight: 0.0,
        core: None,
    })
}

/// The sizes of a truncated bath.
#[derive(Debug, Clone, Copy)]
struct Bath {
    fragment: usize,
    kept: usize,
    truncated: usize,
    occupied: usize,
    index: usize,
}

/// Largest `min(λ, 1 − λ)` of an environment occupation that is still
/// rounded: a quarter, far above what a truncation threshold of `0.1` can
/// produce (`0.0102`).
const ROUNDING_LIMIT: f64 = 0.25;

/// The cluster of a truncated bath: the environment outside it rounded to a
/// core determinant, the cluster's own determinant the projector onto its
/// leading natural orbitals.
fn rounded(
    ctx: &Ctx,
    density: &Matrix<f64>,
    outside: &[usize],
    schmidt: &linear::Svd,
    sizes: Bath,
    w: Matrix<f64>,
    cluster_density: &Matrix<f64>,
) -> Result<Schmidt> {
    let nbf = density.rows();
    let ne = outside.len();
    let n = sizes.fragment + sizes.kept;
    let index = sizes.index;
    // The environment density with the kept bath projected out.
    let mut projector = Matrix::identity(ne);
    for row in 0..ne {
        for col in 0..ne {
            let mut acc = 0.0;
            for k in 0..sizes.kept {
                acc += schmidt.u.get(row, k) * schmidt.u.get(col, k);
            }
            projector.set(row, col, projector.get(row, col) - acc);
        }
    }
    let mut environment = Matrix::zeros(ne, ne);
    for (row, &e) in outside.iter().enumerate() {
        for (col, &g) in outside.iter().enumerate() {
            environment.set(row, col, density.get(e, g));
        }
    }
    let remainder = congruence(&environment, &projector)?;
    let (values, vectors) = linalg::eigh(ctx, &remainder)?;
    let mut weight = 0.0;
    let mut worst = 0.0_f64;
    let mut core_pairs = 0;
    for &value in &values {
        let clamped = value.clamp(0.0, 1.0);
        let moved = clamped.min(1.0 - clamped);
        weight += moved;
        worst = worst.max(moved);
        if value > 0.5 {
            core_pairs += 1;
        }
    }
    if worst > ROUNDING_LIMIT {
        return Err(numeric(format!(
            "fragment {index}: an environment orbital outside the truncated cluster has \
             occupation {worst:.6} away from 0 or 1; it cannot be rounded into the core"
        )));
    }
    let pairs = sizes.occupied.checked_sub(core_pairs).ok_or_else(|| {
        numeric(format!(
            "fragment {index}: the rounded core holds {core_pairs} pairs of a determinant of {}",
            sizes.occupied
        ))
    })?;
    if pairs > n {
        return Err(numeric(format!(
            "fragment {index}: {pairs} electron pairs in a truncated cluster of {n} orbitals"
        )));
    }
    let mut trace = 0.0;
    for p in 0..n {
        trace += cluster_density.get(p, p);
    }
    if (trace - pairs as f64).abs() > weight + CLUSTER_TOLERANCE {
        return Err(QError::Internal {
            location: "embed/dmet".into(),
            message: format!(
                "fragment {index}: the truncated cluster holds {trace:.10} pairs, {pairs} after \
                 rounding, more than the discarded weight {weight:.3e} apart"
            ),
        });
    }
    let mut core = Matrix::zeros(nbf, nbf);
    for k in (ne - core_pairs)..ne {
        for (row, &e) in outside.iter().enumerate() {
            let x = vectors.get(row, k);
            if x == 0.0 {
                continue;
            }
            for (col, &g) in outside.iter().enumerate() {
                core.set(e, g, core.get(e, g) + x * vectors.get(col, k));
            }
        }
    }
    let (_, natural) = linalg::eigh(ctx, cluster_density)?;
    let mut leading = Matrix::zeros(n, n);
    for p in 0..n {
        for q in 0..n {
            let mut acc = 0.0;
            for k in (n - pairs)..n {
                acc += natural.get(p, k) * natural.get(q, k);
            }
            leading.set(p, q, acc);
        }
    }
    let kept_end = sizes.kept + sizes.truncated;
    Ok(Schmidt {
        orbitals: w,
        density: linear::symmetrized(&leading),
        pairs,
        singular_values: schmidt.sigma[..sizes.kept].to_vec(),
        dropped: schmidt.sigma[kept_end..].to_vec(),
        truncated: schmidt.sigma[sizes.kept..kept_end].to_vec(),
        discarded_weight: weight,
        core: Some(linear::symmetrized(&core)),
    })
}

/// Build the cluster of fragment `index`: Schmidt bath, core determinant and
/// the interacting-bath Hamiltonian.
///
/// `ao_density` is the reference's per-spin density in the atomic-orbital
/// basis.
///
/// # Errors
/// [`QError::Numeric`] when the cluster density is not a projector with an
/// integer trace within [`CLUSTER_TOLERANCE`], and whatever the
/// decomposition and the integral transformation raise.
pub(crate) fn cluster(
    ctx: &Ctx,
    reference: &Reference<'_>,
    ao_density: &Matrix<f64>,
    fragmentation: &Fragmentation,
    index: usize,
    bath_threshold: f64,
) -> Result<Cluster> {
    cluster_truncated(
        ctx,
        reference,
        ao_density,
        fragmentation,
        index,
        bath_threshold,
        0.0,
    )
}

/// [`cluster`] with bath truncation at `truncation` (module docs).
///
/// # Errors
/// As [`cluster`] and [`schmidt_truncated`].
pub(crate) fn cluster_truncated(
    ctx: &Ctx,
    reference: &Reference<'_>,
    ao_density: &Matrix<f64>,
    fragmentation: &Fragmentation,
    index: usize,
    bath_threshold: f64,
    truncation: f64,
) -> Result<Cluster> {
    ctx.check_cancelled()?;
    let occupied = fragmentation.electrons / 2;
    let Schmidt {
        orbitals: w,
        density,
        pairs,
        singular_values,
        dropped,
        truncated,
        discarded_weight,
        core: rounded_core,
    } = schmidt_truncated(
        ctx,
        &fragmentation.density,
        &fragmentation.fragments[index].orbitals,
        occupied,
        index,
        bath_threshold,
        truncation,
    )?;
    let nf = fragmentation.fragments[index].orbitals.len();
    // Cluster orbitals in the orthogonalised basis, then in atomic orbitals.
    let coefficients = fragmentation.orthogonalizer.matmul(&w)?;

    // The core determinant: what the cluster does not hold, or the rounded
    // environment when the bath was truncated.
    let core = match rounded_core {
        None => linear::symmetrized(
            &ao_density.axpy(
                -1.0,
                &coefficients
                    .matmul(&density)?
                    .matmul(&coefficients.transpose())?,
            )?,
        ),
        Some(local) => linear::symmetrized(
            &fragmentation
                .orthogonalizer
                .matmul(&local)?
                .matmul(&fragmentation.orthogonalizer.transpose())?,
        ),
    };
    let (coulomb, exchange) = linear::coulomb_exchange(ctx, reference.eri, &core)?;
    let mean_field = coulomb.axpy(1.0, &coulomb)?.axpy(-1.0, &exchange)?;
    let core_energy =
        2.0 * trace_product(&core, reference.core_hamiltonian) + trace_product(&core, &mean_field);
    let h_bare = congruence(reference.core_hamiltonian, &coefficients)?;
    let h_embed = congruence(
        &reference.core_hamiltonian.axpy(1.0, &mean_field)?,
        &coefficients,
    )?;
    let eri = ao2mo::full(ctx, reference.eri, &coefficients)?;
    if !core_energy.is_finite() || !h_embed.all_finite() {
        return Err(numeric(format!(
            "fragment {index}: the embedding Hamiltonian is not finite"
        )));
    }
    Ok(Cluster {
        fragment_orbitals: nf,
        coefficients,
        local: w,
        pairs,
        core_pairs: occupied - pairs,
        h_bare,
        h_embed,
        eri,
        core_energy,
        density,
        singular_values,
        dropped,
        truncated,
        discarded_weight,
    })
}

/// A cluster solved at one chemical potential.
pub(crate) struct Solved {
    /// Electrons on the fragment.
    pub(crate) electrons: f64,
    /// The fragment's share of the energy.
    pub(crate) energy: f64,
    /// `T₁` diagnostic, for coupled cluster.
    pub(crate) t1_diagnostic: Option<f64>,
    /// The solver's spin-summed one-particle density over the cluster.
    pub(crate) one_particle: Matrix<f64>,
    /// `⟨n_p↑ n_p↓⟩` for every fragment orbital `p`: half of `Γ_pppp`.
    pub(crate) double_occupancy: Vec<f64>,
}

/// `⟨n_p↑ n_p↓⟩` on the fragment orbitals from a two-particle density.
fn fragment_double_occupancy(cluster: &Cluster, densities: &Densities) -> Vec<f64> {
    let n = cluster.orbitals();
    (0..cluster.fragment_orbitals)
        .map(|p| 0.5 * densities.two[((p * n + p) * n + p) * n + p])
        .collect()
}

/// `h̃` with `mu` subtracted on the fragment orbitals' diagonal.
fn shifted(cluster: &Cluster, mu: f64) -> Matrix<f64> {
    let mut h = cluster.h_embed.clone();
    for p in 0..cluster.fragment_orbitals {
        h.set(p, p, h.get(p, p) - mu);
    }
    h
}

/// The democratic fragment energy and electron count from densities in the
/// cluster.
fn democratic(cluster: &Cluster, densities: &Densities) -> (f64, f64) {
    let n = cluster.orbitals();
    let (mut electrons, mut one, mut two) = (0.0, 0.0, 0.0);
    for p in 0..cluster.fragment_orbitals {
        electrons += densities.one.get(p, p);
        for q in 0..n {
            let averaged = 0.5 * (cluster.h_bare.get(p, q) + cluster.h_embed.get(p, q));
            one += averaged * densities.one.get(p, q);
        }
        let row = p * n * n * n;
        for (g, gamma) in cluster.eri[row..row + n * n * n]
            .iter()
            .zip(&densities.two[row..row + n * n * n])
        {
            two += g * gamma;
        }
    }
    (one + 0.5 * two, electrons)
}

/// Hartree–Fock in the cluster at chemical potential `mu`.
fn cluster_mean_field(
    ctx: &Ctx,
    cluster: &Cluster,
    h: &Matrix<f64>,
    settings: ScfSettings,
) -> Result<MeanField> {
    scf::solve(
        ctx,
        "embed/dmet/cluster-scf",
        h,
        cluster.pairs,
        Some(&cluster.density),
        settings,
        &mut |density| scf::hartree_fock_term(ctx, &cluster.eri, density),
    )
}

/// The correlation energy of converged CCSD amplitudes projected onto the
/// fragment's share of the cluster's occupied orbitals.
fn projected_correlation(
    ctx: &Ctx,
    cluster: &Cluster,
    mean_field: &MeanField,
    amplitudes: &ccsd::CcsdResult,
) -> Result<f64> {
    let (o, v) = (amplitudes.active_occupied, amplitudes.virtuals);
    let n = cluster.orbitals();
    if o != cluster.pairs || o + v != n {
        return Err(QError::Internal {
            location: "embed/dmet".into(),
            message: "the coupled-cluster amplitudes do not have the cluster's shape".into(),
        });
    }
    if amplitudes.brillouin_violation > cc::CANONICAL_TOLERANCE {
        return Err(numeric(format!(
            "the cluster determinant violates the Brillouin condition by {:.3e} Eh; the \
             projected energy omits the singles Fock term and needs a converged cluster \
             Hartree-Fock",
            amplitudes.brillouin_violation
        )));
    }
    let c = &mean_field.coefficients;
    let mut projector = vec![0.0; o * o];
    for i in 0..o {
        for k in 0..o {
            let mut acc = 0.0;
            for f in 0..cluster.fragment_orbitals {
                acc += c.get(f, i) * c.get(f, k);
            }
            projector[i * o + k] = acc;
        }
    }
    let mo = ao2mo::full(ctx, &cluster.eri, c)?;
    let g = |i: usize, a: usize, j: usize, b: usize| mo[((i * n + o + a) * n + j) * n + o + b];
    let tau = |i: usize, j: usize, a: usize, b: usize| {
        amplitudes.t2[((i * o + j) * v + a) * v + b]
            + amplitudes.t1[i * v + a] * amplitudes.t1[j * v + b]
    };
    let mut energy = 0.0;
    for i in 0..o {
        ctx.check_cancelled()?;
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let mut projected = 0.0;
                    for k in 0..o {
                        projected += projector[i * o + k] * tau(k, j, a, b);
                    }
                    energy += projected * (2.0 * g(i, a, j, b) - g(i, b, j, a));
                }
            }
        }
    }
    Ok(energy)
}

/// Solve one cluster at chemical potential `mu`.
pub(crate) fn solve_cluster(
    ctx: &Ctx,
    cluster: &Cluster,
    mu: f64,
    settings: &DmetSettings,
) -> Result<Solved> {
    ctx.check_cancelled()?;
    let n = cluster.orbitals();
    let h = shifted(cluster, mu);
    match settings.solver {
        Solver::Casci => {
            let sector = Sector {
                alpha: cluster.pairs,
                beta: cluster.pairs,
            };
            let problem = ActiveHamiltonian {
                one_body: h,
                two_body: cluster.eri.clone(),
                core_energy: 0.0,
            };
            let exact = casci::run(ctx, &problem, sector)?;
            let densities = rdm::from_ci(ctx, n, &exact)?;
            let recomputed = densities.energy(&problem.one_body, &problem.two_body);
            if (recomputed - exact.active_energy).abs() > 1e-8 * exact.active_energy.abs().max(1.0)
            {
                return Err(QError::Internal {
                    location: "embed/dmet".into(),
                    message: format!(
                        "the densities give {recomputed:.12} for an eigenvalue of {:.12}",
                        exact.active_energy
                    ),
                });
            }
            let (energy, electrons) = democratic(cluster, &densities);
            Ok(Solved {
                electrons,
                energy,
                t1_diagnostic: None,
                double_occupancy: fragment_double_occupancy(cluster, &densities),
                one_particle: densities.one,
            })
        }
        Solver::MeanField | Solver::Ccsd => {
            let mean_field = cluster_mean_field(ctx, cluster, &h, settings.scf)?;
            let densities = rdm::from_determinant(&mean_field.density);
            let (mut energy, electrons) = democratic(cluster, &densities);
            let mut t1_diagnostic = None;
            if settings.solver == Solver::Ccsd && cluster.pairs > 0 && cluster.pairs < n {
                let overlap = solve::unit_overlap(n);
                let embedded = cc::Reference {
                    core_hamiltonian: &h,
                    overlap: &overlap,
                    eri: &cluster.eri,
                    coefficients: &mean_field.coefficients,
                    alpha: cluster.pairs,
                    beta: cluster.pairs,
                };
                let amplitudes = ccsd::run(ctx, &embedded, settings.ccsd)?;
                energy += projected_correlation(ctx, cluster, &mean_field, &amplitudes)?;
                t1_diagnostic = Some(amplitudes.t1_diagnostic);
            }
            Ok(Solved {
                electrons,
                energy,
                t1_diagnostic,
                double_occupancy: fragment_double_occupancy(cluster, &densities),
                one_particle: densities.one,
            })
        }
        Solver::Mp2 | Solver::CcsdT => Err(QError::Internal {
            location: "embed/dmet".into(),
            message: "a solver refused at admission reached a cluster".into(),
        }),
    }
}

/// Refuse what the sizes and the settings decide, before any cluster is
/// built.
pub(crate) fn check_settings(settings: &DmetSettings) -> Result<()> {
    match settings.solver {
        Solver::Casci | Solver::MeanField | Solver::Ccsd => {}
        Solver::CcsdT => {
            return Err(QError::Unsupported {
                what: "CCSD(T) as a DMET cluster solver".into(),
                hint: Some(
                    "the (T) energy has no partition over fragments here: the triples module \
                     returns one number per cluster, not a contribution per occupied orbital. \
                     Use CCSD (amplitude-projected energy) or CASCI"
                        .into(),
                ),
            });
        }
        Solver::Mp2 => {
            return Err(QError::Unsupported {
                what: "MP2 as a DMET cluster solver".into(),
                hint: Some("use the mean-field, CCSD or CASCI solver".into()),
            });
        }
    }
    check_bath_threshold(settings.bath_threshold)?;
    check_bath_truncation(settings.bath_truncation)?;
    if !(settings.electron_tolerance.is_finite() && settings.electron_tolerance > 0.0) {
        return Err(invalid(
            "embed.dmet.electron_tolerance",
            format!(
                "the electron-count tolerance is a positive finite number; got {:e}",
                settings.electron_tolerance
            ),
        ));
    }
    if settings.max_potential_steps == 0 {
        return Err(invalid(
            "embed.dmet.max_potential_steps",
            "at least one refinement step is needed".into(),
        ));
    }
    if settings.ccsd.frozen_core.is_some_and(|frozen| frozen > 0) {
        return Err(invalid(
            "embed.dmet.ccsd.frozen_core",
            "a frozen core has no meaning among fragment and bath orbitals; the core \
             determinant is already frozen outside the cluster"
                .into(),
        ));
    }
    settings.scf.validate()
}

/// Peak storage a DMET calculation is admitted for, in bytes.
///
/// Twelve `nbf × nbf` matrices, and for each fragment of `f` orbitals a
/// cluster of at most `n = min(2f, nbf)`: its integrals, the two-particle
/// density and one transformation intermediate (`3n⁴`) and eight `n × n`
/// matrices. Every cluster is held for the whole chemical-potential search.
/// Rounded up to a mebibyte. The caller's atomic-orbital integrals are
/// additional, and each solver admits its own workspace on top.
///
/// # Errors
/// [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(nbf: usize, fragment_orbitals: &[usize]) -> Result<u64> {
    let count = || -> Option<u128> {
        let mut elements = linear::squares(12, nbf)?;
        for &f in fragment_orbitals {
            let n = (f as u128).checked_mul(2)?.min(nbf as u128);
            let square = n.checked_mul(n)?;
            elements = elements
                .checked_add(square.checked_mul(square)?.checked_mul(3)?)?
                .checked_add(square.checked_mul(8)?)?;
        }
        Some(elements)
    };
    mebibytes(count())
}

/// The fragments' orbital counts, after refusing a set that leaves atoms
/// out.
pub(crate) fn fragment_sizes(
    reference: &Reference<'_>,
    fragments: &[Vec<usize>],
) -> Result<Vec<usize>> {
    let (_, unassigned) = fragment::validate_atoms(fragments, reference.atoms)?;
    if !unassigned.is_empty() {
        return Err(invalid(
            "embed.fragments",
            format!(
                "the fragments do not partition the molecule: atoms {unassigned:?} are in \
                 none, and the DMET energy is a sum over a complete partition. For one \
                 fragment in its environment use the pipeline's embedded-cluster energy"
            ),
        ));
    }
    Ok(fragments
        .iter()
        .map(|atoms| {
            reference
                .function_atoms
                .iter()
                .filter(|a| atoms.contains(a))
                .count()
        })
        .collect())
}

/// Build every fragment's cluster, and refuse one above the exact solver's
/// ceiling before any is solved.
fn build_clusters(
    ctx: &Ctx,
    reference: &Reference<'_>,
    ao_density: &Matrix<f64>,
    fragmentation: &Fragmentation,
    settings: &DmetSettings,
) -> Result<Vec<Cluster>> {
    let mut clusters = Vec::with_capacity(fragmentation.fragments.len());
    for index in 0..fragmentation.fragments.len() {
        let built = cluster_truncated(
            ctx,
            reference,
            ao_density,
            fragmentation,
            index,
            settings.bath_threshold,
            settings.bath_truncation,
        )?;
        if settings.solver == Solver::Casci {
            solve::determinant_ceiling(
                built.orbitals(),
                Sector {
                    alpha: built.pairs,
                    beta: built.pairs,
                },
            )?;
        }
        clusters.push(built);
    }
    Ok(clusters)
}

/// Each fragment's entry in the result, and the sum of their energies.
fn report(
    clusters: &[Cluster],
    solved: &[Solved],
    fragmentation: &Fragmentation,
) -> (Vec<FragmentEnergy>, f64) {
    let mut energy_electronic = 0.0;
    let mut out = Vec::with_capacity(clusters.len());
    for ((cluster, one), fragment) in clusters.iter().zip(solved).zip(&fragmentation.fragments) {
        energy_electronic += one.energy;
        out.push(FragmentEnergy {
            atoms: fragment.atoms.clone(),
            orbitals: cluster.fragment_orbitals,
            bath_orbitals: cluster.orbitals() - cluster.fragment_orbitals,
            cluster_electrons: 2 * cluster.pairs,
            core_orbitals: cluster.core_pairs,
            singular_values: cluster.singular_values.clone(),
            dropped_singular_values: cluster.dropped.clone(),
            truncated_singular_values: cluster.truncated.clone(),
            discarded_weight: cluster.discarded_weight,
            mean_field_electrons: fragment.electrons,
            electrons: one.electrons,
            energy: one.energy,
            t1_diagnostic: one.t1_diagnostic,
        });
    }
    (out, energy_electronic)
}

/// One-shot DMET of `reference` over `fragments`, each a list of atom
/// indices, which together must contain every atom exactly once.
///
/// # Errors
/// [`QError::Unsupported`] for an open-shell reference, for the CCSD(T) and
/// MP2 solvers, and for a cluster above the chosen solver's ceiling;
/// [`QError::InvalidInput`] for an inconsistent reference, for fragments
/// that are empty, overlap or leave atoms out, and for settings out of
/// range; [`QError::Numeric`] for a basis too close to linear dependence, a
/// cluster that is not a determinant, a chemical potential that cannot be
/// bracketed or does not converge, and solver failures;
/// [`QError::ScfNoConvergence`] from a cluster Hartree–Fock;
/// [`QError::MemoryExceeded`] and [`QError::Cancelled`].
pub fn run(
    ctx: &Ctx,
    reference: &Reference<'_>,
    fragments: &[Vec<usize>],
    settings: DmetSettings,
) -> Result<DmetResult> {
    run_with(ctx, reference, fragments, LocalOrbitals::Lowdin, settings)
}

/// [`run`] with the fragment orbitals `orbitals`; [`LocalOrbitals::Lowdin`]
/// is [`run`], bit for bit.
///
/// # Errors
/// As [`run`], and what [`crate::fragment::run_with`] refuses for the
/// orbitals chosen.
pub fn run_with(
    ctx: &Ctx,
    reference: &Reference<'_>,
    fragments: &[Vec<usize>],
    orbitals: LocalOrbitals<'_>,
    settings: DmetSettings,
) -> Result<DmetResult> {
    let ctx = ctx.child("embed/dmet");
    ctx.check_cancelled()?;
    check_settings(&settings)?;
    let shape = reference.validate("DMET")?;
    let sizes = fragment_sizes(reference, fragments)?;
    let _workspace = Reservation::new(&ctx, workspace_bytes(shape.nbf, &sizes)?)?;
    let fragmentation = fragment::run_with(&ctx, reference, fragments, orbitals)?;
    let ao_density = reference.density(shape.occupied);
    let reference_energy = determinant_energy(&ctx, reference, &ao_density)?;
    let one = embed_and_solve(
        &ctx,
        reference,
        &ao_density,
        &fragmentation,
        &settings,
        shape.occupied,
    )?;
    assemble(
        &ctx,
        reference,
        &fragmentation,
        &settings,
        reference_energy,
        &one,
    )
}

/// The electronic energy of the closed-shell determinant with per-spin
/// atomic-orbital density `ao_density` in the reference's Hamiltonian.
pub(crate) fn determinant_energy(
    ctx: &Ctx,
    reference: &Reference<'_>,
    ao_density: &Matrix<f64>,
) -> Result<f64> {
    let (coulomb, exchange) = linear::coulomb_exchange(ctx, reference.eri, ao_density)?;
    Ok(2.0 * trace_product(ao_density, reference.core_hamiltonian)
        + 2.0 * trace_product(ao_density, &coulomb)
        - trace_product(ao_density, &exchange))
}

/// Every cluster of one determinant, solved at the fitted chemical
/// potential.
pub(crate) struct OneShot {
    /// The clusters, one per fragment.
    pub(crate) clusters: Vec<Cluster>,
    /// Their solutions at `chemical_potential`.
    pub(crate) solved: Vec<Solved>,
    /// The global chemical potential.
    pub(crate) chemical_potential: f64,
    /// `Σ_x N_x − N` there.
    pub(crate) electron_error: f64,
    /// Evaluations of every cluster the search took.
    pub(crate) evaluations: u32,
}

impl OneShot {
    /// Whether any cluster's bath was truncated.
    pub(crate) fn truncated(&self) -> bool {
        self.clusters.iter().any(|c| !c.truncated.is_empty())
    }
}

/// Build the clusters of the determinant whose per-spin density is
/// `fragmentation.density` (local orbitals) and `ao_density` (atomic
/// orbitals), solve them, and fit the chemical potential.
pub(crate) fn embed_and_solve(
    ctx: &Ctx,
    reference: &Reference<'_>,
    ao_density: &Matrix<f64>,
    fragmentation: &Fragmentation,
    settings: &DmetSettings,
    occupied: usize,
) -> Result<OneShot> {
    let clusters = build_clusters(ctx, reference, ao_density, fragmentation, settings)?;
    let truncated = clusters.iter().any(|c| !c.truncated.is_empty());

    let target = 2.0 * occupied as f64;
    let mut evaluations = 0_u32;
    let mut evaluate = |mu: f64| -> Result<(f64, Vec<Solved>)> {
        evaluations += 1;
        let mut solved = Vec::with_capacity(clusters.len());
        let mut electrons = 0.0;
        for cluster in &clusters {
            let one = solve_cluster(ctx, cluster, mu, settings)?;
            electrons += one.electrons;
            solved.push(one);
        }
        Ok((electrons - target, solved))
    };

    let (mut chemical_potential, (mut electron_error, mut solved)) = (0.0, evaluate(0.0)?);
    // Only a solver with a density of its own has an electron count to fit;
    // the mean field's is exact at zero unless a bath was truncated, and the
    // amplitude-projected energy is defined there.
    let fitted =
        settings.solver == Solver::Casci || (truncated && settings.solver == Solver::MeanField);
    if fitted && electron_error.abs() > settings.electron_tolerance {
        (chemical_potential, electron_error, solved) =
            fit_potential(electron_error, solved, settings, &mut evaluate)?;
    }
    Ok(OneShot {
        clusters,
        solved,
        chemical_potential,
        electron_error,
        evaluations,
    })
}

/// The result of one solved set of clusters.
pub(crate) fn assemble(
    ctx: &Ctx,
    reference: &Reference<'_>,
    fragmentation: &Fragmentation,
    settings: &DmetSettings,
    reference_energy: f64,
    one: &OneShot,
) -> Result<DmetResult> {
    let (out, energy_electronic) = report(&one.clusters, &one.solved, fragmentation);
    let energy_total = energy_electronic + reference.nuclear_repulsion;
    if !energy_total.is_finite() {
        return Err(numeric("the DMET energy is not finite".into()));
    }
    let exact = if settings.solver == Solver::MeanField && !one.truncated() {
        Some("the embedding is exact for the mean-field solver")
    } else if fragmentation.fragments.len() == 1 {
        Some("one fragment is the whole molecule: the embedding is the identity")
    } else {
        None
    };
    ctx.check_cancelled()?;
    Ok(DmetResult {
        energy_total,
        energy_electronic,
        reference_energy,
        chemical_potential: one.chemical_potential,
        electron_error: one.electron_error,
        potential_evaluations: one.evaluations,
        partitioning: if settings.solver == Solver::Ccsd {
            Partitioning::ProjectedAmplitudes
        } else {
            Partitioning::Democratic
        },
        solver: settings.solver,
        fragments: out,
        local_orbitals: fragmentation.local_orbitals,
        embedding_error: exact.map(|source| {
            let mut term = ErrorTerm::symmetric(TermKind::Embedding, 0.0, ConfidenceBasis::Bound);
            term.source = Some(source.into());
            term
        }),
    })
}

/// Find the chemical potential at which the fragments' electrons add up,
/// starting from the evaluation at zero.
pub(crate) fn fit_potential<T>(
    error_at_zero: f64,
    solved_at_zero: Vec<T>,
    settings: &DmetSettings,
    evaluate: &mut dyn FnMut(f64) -> Result<(f64, Vec<T>)>,
) -> Result<(f64, f64, Vec<T>)> {
    let tolerance = settings.electron_tolerance;
    // The count rises with the potential, so too few electrons asks for a
    // positive one.
    let mut step = if error_at_zero < 0.0 {
        FIRST_POTENTIAL_STEP
    } else {
        -FIRST_POTENTIAL_STEP
    };
    let (mut a, mut fa) = (0.0, error_at_zero);
    let mut bracket = None;
    drop(solved_at_zero);
    for _ in 0..MAX_BRACKET_STEPS {
        let b = a + step;
        let (fb, solved) = evaluate(b)?;
        if fb.abs() <= tolerance {
            return Ok((b, fb, solved));
        }
        if (fb < 0.0) != (error_at_zero < 0.0) {
            bracket = Some((b, fb));
            break;
        }
        (a, fa) = (b, fb);
        step *= 2.0;
    }
    let Some((mut b, mut fb)) = bracket else {
        return Err(numeric(format!(
            "no chemical potential between 0 and {a:.3} Eh brings the fragments' electron \
             count to the molecule's: it is still off by {fa:.3e} electrons there"
        )));
    };
    for _ in 0..settings.max_potential_steps {
        let c = b - fb * (b - a) / (fb - fa);
        let (fc, solved) = evaluate(c)?;
        if fc.abs() <= tolerance {
            return Ok((c, fc, solved));
        }
        if (fc < 0.0) == (fb < 0.0) {
            // Illinois: halve the retained end's weight so it cannot stall.
            fa *= 0.5;
        } else {
            (a, fa) = (b, fb);
        }
        (b, fb) = (c, fc);
    }
    Err(numeric(format!(
        "the chemical potential did not converge in {} steps: the electron count is off by \
         {fb:.3e} at {b:.8} Eh, against a tolerance of {tolerance:e}; a count that jumps with \
         the potential means a cluster's ground state is degenerate",
        settings.max_potential_steps
    )))
}
