//! Systematically improvable embedding of a closed-shell Hartree–Fock
//! determinant.
//!
//! The scheme of Nusspickel and Booth. [`crate::dmet`] gives each fragment
//! its Schmidt bath and nothing else, so the only way to a better answer is
//! a larger fragment. Here the bath itself grows: the environment orbitals
//! that matter most to the fragment's correlation, by a second-order
//! estimate, join the cluster, and one threshold decides how many. At
//! threshold zero every cluster is the whole molecule and the result is the
//! solver's own on the whole molecule; in between, the energy converges to
//! that with the threshold.
//!
//! # Clusters
//!
//! For each fragment the Schmidt bath of [`crate::dmet`] gives the **DMET
//! cluster**. The reference determinant restricted to it is a determinant,
//! so the cluster splits into occupied and virtual cluster orbitals, which
//! lie in the molecule's occupied and virtual spaces; what is left of those
//! spaces is the occupied and the virtual **environment**.
//!
//! **Bath natural orbitals** are picked from the environment by two MP2
//! calculations per fragment, each with one index pair restricted to the
//! DMET cluster (tilde) and the other running over the whole molecule:
//!
//! ```text
//! t_ĩj̃^ab = (ĩa|j̃b) / (ε_ĩ + ε_j̃ − ε_a − ε_b),
//! γ_ab    = 2 Σ_ĩj̃ Σ_c t_ĩj̃^ac [2 t_ĩj̃^bc − t_ĩj̃^cb],
//!
//! t_ij^ãb̃ = (iã|jb̃) / (ε_i + ε_j − ε_ã − ε_b̃),
//! γ_ij    = 2 δ_ij − 2 Σ_k Σ_ãb̃ t_ik^ãb̃ [2 t_jk^ãb̃ − t_jk^b̃ã].
//! ```
//!
//! The restricted orbitals are made canonical within their own space (the
//! Fock operator diagonalised there); the unrestricted ones are the
//! molecule's canonical orbitals. Each density is projected onto the
//! environment of its kind and diagonalised. A virtual natural orbital is
//! kept when its occupation exceeds [`SieSettings::bno_threshold`] `η`, an
//! occupied one when its occupation is below `2 − η`; occupations are
//! spin-summed. `η = 0` keeps every environment orbital without computing
//! any amplitude.
//!
//! The cluster is the DMET cluster and the kept natural orbitals. The
//! occupied environment left outside is frozen: its Coulomb and exchange
//! enter the cluster's one-electron operator. The virtual environment left
//! outside is simply absent. Because the cluster's occupied and virtual
//! orbitals are occupied and virtual orbitals of the molecule, the cluster's
//! Fock operator is the molecule's, the reference is its Hartree–Fock
//! solution, and no cluster self-consistent field, chemical potential or
//! correlation potential is needed; the cluster's orbitals are the Fock
//! operator's eigenvectors within its occupied and within its virtual space.
//!
//! # The energy
//!
//! The solver's amplitudes with the first occupied index projected onto the
//! fragment, in the correlation-energy expression:
//!
//! ```text
//! E_x = Σ_{ii′jab} P^x_{ii′} τ_{i′j}^{ab} [2(ia|jb) − (ib|ja)],
//! P^x_{ii′} = Σ_{f∈x} ⟨i|f⟩⟨f|i′⟩,          E = E_HF + Σ_x E_x,
//! ```
//!
//! with `τ = t₂ + t₁t₁` for CCSD and the first-order doubles for MP2. The
//! fragments partition an orthonormal basis, so `Σ_x P^x = 1` on any
//! cluster's occupied orbitals and at `η = 0` the sum is the solver's
//! correlation energy on the molecule.
//!
//! For CCSD(T) the `(T)` energy is partitioned the same way: one occupied
//! index of the `Z` factor of `Σ Z V / 3D` is projected (see
//! `solve::triples_by_occupied`). The published SIE+CCSD(T) work was not
//! read, so this is an **unverified convention**: it is exact at `η = 0`
//! and its trace is checked against the triples module on every cluster,
//! but whether it is the published partition is not known.
//!
//! # What is refused
//!
//! A reference that is not Hartree–Fock (the Brillouin condition is
//! measured) — the functional has no singles term; open shells; a frozen
//! core; the mean-field and exact-diagonalisation solvers, which belong to
//! [`crate::dmet`]; fragments that do not partition the molecule; local
//! orbitals that span more than the reference's orbitals.
//!
//! # Sources
//!
//! The bath construction and the functional are equations 1, 2, 5 and 9 of
//! Nusspickel and Booth as given in the arXiv text (2107.04916), read there.
//! Two departures: the paper keeps natural orbitals with occupation
//! strictly beyond the threshold, so a literal `η = 0` would drop exactly
//! unoccupied ones — here zero means the whole environment; and the paper
//! fits the integrals of the bath MP2, where these are the exact ones.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_corr::ao2mo::{self, OvOv};
use qemicore_corr::cc::{self, CcsdSettings};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;

use crate::Reference;
use crate::dmet;
use crate::fragment::{self, Fragmentation, LocalOrbitals};
use crate::linear::{self, congruence, mebibytes, symmetrized, trace_product};
use crate::solve::{self, Solver};

/// Largest occupied–virtual Fock element, in Hartree, of a reference that
/// still counts as Hartree–Fock.
pub const BRILLOUIN_TOLERANCE: f64 = 1e-6;

/// Settings for a systematically improvable embedding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SieSettings {
    /// The solver for every cluster: MP2, CCSD or CCSD(T).
    pub solver: Solver,
    /// Singular values of the fragment–environment density block at or below
    /// this get no DMET bath orbital, as in [`crate::dmet`].
    pub bath_threshold: f64,
    /// `η`: environment natural orbitals whose spin-summed MP2 occupation
    /// (virtual) or depletion from two (occupied) exceeds this join the
    /// cluster. Zero keeps the whole environment; at most one.
    pub bno_threshold: f64,
    /// Coupled-cluster convergence; its frozen core must be `None`.
    pub ccsd: CcsdSettings,
}

impl Default for SieSettings {
    fn default() -> Self {
        Self {
            solver: Solver::Ccsd,
            bath_threshold: 1e-6,
            bno_threshold: 1e-6,
            ccsd: CcsdSettings::default(),
        }
    }
}

/// One fragment's cluster and its share of the correlation energy.
#[derive(Debug, Clone)]
pub struct SieFragment {
    /// The fragment's atoms, ascending.
    pub atoms: Vec<usize>,
    /// Fragment orbitals.
    pub orbitals: usize,
    /// DMET bath orbitals.
    pub dmet_bath_orbitals: usize,
    /// Occupied bath natural orbitals added.
    pub occupied_bath_natural_orbitals: usize,
    /// Virtual bath natural orbitals added.
    pub virtual_bath_natural_orbitals: usize,
    /// Occupied orbitals in the cluster.
    pub cluster_occupied: usize,
    /// Virtual orbitals in the cluster.
    pub cluster_virtual: usize,
    /// Occupied environment orbitals frozen outside the cluster.
    pub frozen_occupied: usize,
    /// Virtual environment orbitals left out of the cluster.
    pub discarded_virtual: usize,
    /// Largest spin-summed depletion of an occupied natural orbital left
    /// outside; zero when none was, or at `η = 0`.
    pub largest_discarded_depletion: f64,
    /// Largest spin-summed occupation of a virtual natural orbital left
    /// outside; zero when none was, or at `η = 0`.
    pub largest_discarded_occupation: f64,
    /// The fragment's share of the correlation energy, `(T)` included.
    pub correlation_energy: f64,
    /// The `(T)` part of that share, for CCSD(T).
    pub triples_energy: Option<f64>,
    /// The solver's correlation energy of the whole cluster, without `(T)`
    /// and before projection.
    pub cluster_correlation_energy: f64,
    /// The `T₁` diagnostic of the cluster, for the coupled-cluster solvers.
    pub t1_diagnostic: Option<f64>,
}

/// What a systematically improvable embedding produced.
#[derive(Debug, Clone)]
pub struct SieResult {
    /// Total energy: the reference's plus the fragments' correlation
    /// energies, nuclear repulsion included.
    pub energy_total: f64,
    /// Electronic energy of the reference determinant, recomputed here.
    pub reference_energy: f64,
    /// Sum of the fragments' correlation energies, `(T)` included.
    pub correlation_energy: f64,
    /// The `(T)` part of that sum, for CCSD(T).
    pub triples_energy: Option<f64>,
    /// The solver used.
    pub solver: Solver,
    /// The bath natural orbital threshold used.
    pub bno_threshold: f64,
    /// One entry per fragment, in the order given.
    pub fragments: Vec<SieFragment>,
    /// The fragment orbitals: `"lowdin"`, `"intrinsic-atomic-orbitals"` or
    /// `"meta-lowdin"`.
    pub local_orbitals: &'static str,
    /// Largest occupied–virtual Fock element of the reference, in Hartree.
    pub brillouin_violation: f64,
    /// Zero, as a bound, when every cluster is the whole molecule: the
    /// result is then the solver's own. `None` otherwise — one threshold
    /// does not measure its own error; a sequence of thresholds does.
    pub embedding_error: Option<ErrorTerm>,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "embed/sie".into(),
        message,
    }
}

/// Refuse what the settings decide.
fn check_settings(settings: &SieSettings) -> Result<()> {
    match settings.solver {
        Solver::Mp2 | Solver::Ccsd | Solver::CcsdT => {}
        Solver::MeanField | Solver::Casci => {
            return Err(QError::Unsupported {
                what: format!(
                    "{} as a cluster solver of the systematically improvable embedding",
                    settings.solver.name()
                ),
                hint: Some(
                    "its energy is assembled from MP2 or coupled-cluster amplitudes; the \
                     mean-field and exact solvers are those of density-matrix embedding"
                        .into(),
                ),
            });
        }
    }
    dmet::check_bath_threshold(settings.bath_threshold)?;
    if !(settings.bno_threshold.is_finite() && (0.0..=1.0).contains(&settings.bno_threshold)) {
        return Err(invalid(
            "embed.sie.bno_threshold",
            format!(
                "the bath natural orbital threshold is a spin-summed occupation in [0, 1]; got \
                 {:e}",
                settings.bno_threshold
            ),
        ));
    }
    if settings.ccsd.frozen_core.is_some_and(|frozen| frozen > 0) {
        return Err(invalid(
            "embed.sie.ccsd.frozen_core",
            "a frozen core is not implemented for the systematically improvable embedding: \
             every occupied orbital is either in a cluster or frozen by the threshold"
                .into(),
        ));
    }
    Ok(())
}

/// Storage the embedding is admitted for, in bytes, for `nbf` basis
/// functions, `occupied` doubly occupied and `virtuals` virtual orbitals:
/// forty `nbf × nbf` matrices and four arrays of `occupied² · virtuals²`
/// (the bath amplitudes and a cluster's amplitudes and integrals at their
/// largest). Rounded up to a mebibyte. The caller's integrals are
/// additional and each solver admits its own workspace on top.
///
/// # Errors
/// [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(nbf: usize, occupied: usize, virtuals: usize) -> Result<u64> {
    let count = || -> Option<u128> {
        let pairs = (occupied as u128).checked_mul(virtuals as u128)?;
        linear::squares(40, nbf)?.checked_add(pairs.checked_mul(pairs)?.checked_mul(4)?)
    };
    mebibytes(count())
}

/// The reference's orbitals made canonical, in atomic and in local
/// orbitals.
struct Canonical {
    /// Occupied orbitals, `nbf × o`.
    occupied: Matrix<f64>,
    /// Virtual orbitals, `nbf × v`.
    virtuals: Matrix<f64>,
    /// Occupied orbital energies.
    occupied_energies: Vec<f64>,
    /// Virtual orbital energies.
    virtual_energies: Vec<f64>,
    /// The occupied orbitals over the local orbitals, `n × o`.
    occupied_local: Matrix<f64>,
    /// The virtual orbitals over the local orbitals, `n × v`.
    virtual_local: Matrix<f64>,
    /// Largest occupied–virtual Fock element.
    brillouin_violation: f64,
    /// The reference's electronic energy.
    energy: f64,
}

/// `m` with rows scaled by `energies`: `diag(ε) m`.
fn scaled_rows(m: &Matrix<f64>, energies: &[f64]) -> Matrix<f64> {
    let mut out = m.clone();
    for col in 0..m.cols() {
        for (row, energy) in energies.iter().enumerate() {
            out.set(row, col, energy * m.get(row, col));
        }
    }
    out
}

/// The columns of `a`, then those of `b`.
fn beside(a: &Matrix<f64>, b: &Matrix<f64>) -> Result<Matrix<f64>> {
    let mut data = Vec::with_capacity(a.as_slice().len() + b.as_slice().len());
    data.extend_from_slice(a.as_slice());
    data.extend_from_slice(b.as_slice());
    Matrix::from_col_major(a.rows(), a.cols() + b.cols(), data)
}

/// Eigenvalues ascending and eigenvectors of a symmetric matrix; nothing for
/// an empty one.
fn eigen(ctx: &Ctx, m: &Matrix<f64>) -> Result<(Vec<f64>, Matrix<f64>)> {
    if m.rows() == 0 {
        return Ok((Vec::new(), Matrix::zeros(0, 0)));
    }
    linalg::eigh(ctx, &symmetrized(m))
}

/// Canonical orbitals of the reference's Fock operator within its occupied
/// and within its virtual space, and the Brillouin violation.
fn canonical(
    ctx: &Ctx,
    reference: &Reference<'_>,
    occupied: usize,
    fragmentation: &Fragmentation,
) -> Result<Canonical> {
    let density = reference.density(occupied);
    let (coulomb, exchange) = linear::coulomb_exchange(ctx, reference.eri, &density)?;
    let mean_field = coulomb.axpy(1.0, &coulomb)?.axpy(-1.0, &exchange)?;
    let energy = 2.0 * trace_product(&density, reference.core_hamiltonian)
        + trace_product(&density, &mean_field);
    let fock = congruence(
        &reference.core_hamiltonian.axpy(1.0, &mean_field)?,
        reference.coefficients,
    )?;
    let nmo = fock.rows();
    let mut brillouin_violation = 0.0_f64;
    for i in 0..occupied {
        for a in occupied..nmo {
            brillouin_violation = brillouin_violation.max(fock.get(i, a).abs());
        }
    }
    if brillouin_violation.is_nan() || brillouin_violation > BRILLOUIN_TOLERANCE {
        return Err(QError::Unsupported {
            what: format!(
                "the systematically improvable embedding of a reference that is not \
                 Hartree-Fock: its Fock matrix couples occupied and virtual orbitals by \
                 {brillouin_violation:.3e} Eh"
            ),
            hint: Some(
                "the projected energy has no singles term; converge a Hartree-Fock determinant \
                 in the supplied Hamiltonian"
                    .into(),
            ),
        });
    }
    let block = |range: std::ops::Range<usize>| -> Result<(Vec<f64>, Matrix<f64>)> {
        let size = range.len();
        let mut sub = Matrix::zeros(size, size);
        for (p, row) in range.clone().enumerate() {
            for (q, col) in range.clone().enumerate() {
                sub.set(p, q, fock.get(row, col));
            }
        }
        let (energies, rotation) = eigen(ctx, &sub)?;
        let orbitals = linear::columns(reference.coefficients, range)?.matmul(&rotation)?;
        Ok((energies, orbitals))
    };
    let (occupied_energies, occupied_orbitals) = block(0..occupied)?;
    let (virtual_energies, virtuals) = block(occupied..nmo)?;
    // ⟨local|orbital⟩ = Lᵀ S C.
    let to_local = fragmentation
        .orthogonalizer
        .transpose()
        .matmul(reference.overlap)?;
    Ok(Canonical {
        occupied_local: to_local.matmul(&occupied_orbitals)?,
        virtual_local: to_local.matmul(&virtuals)?,
        occupied: occupied_orbitals,
        virtuals,
        occupied_energies,
        virtual_energies,
        brillouin_violation,
        energy,
    })
}

/// `a (aᵀa)^{-1/2}`: the columns of `a` symmetrically orthonormalised.
fn orthonormalized(ctx: &Ctx, a: &Matrix<f64>) -> Result<Matrix<f64>> {
    if a.cols() == 0 {
        return Ok(a.clone());
    }
    let gram = symmetrized(&a.transpose().matmul(a)?);
    a.matmul(&linear::lowdin(ctx, &gram)?.inverse_half)
}

/// An orthonormal basis of the complement of the orthonormal columns of
/// `a` in the space they are written in.
fn complement(ctx: &Ctx, a: &Matrix<f64>, index: usize) -> Result<Matrix<f64>> {
    let (n, k) = (a.rows(), a.cols());
    if k == 0 {
        return Ok(Matrix::identity(n));
    }
    let (values, vectors) = eigen(ctx, &a.matmul(&a.transpose())?)?;
    let rest = n - k;
    if values[..rest].iter().any(|x| x.abs() > 1e-6) || values[rest..].iter().any(|x| *x < 0.5) {
        return Err(numeric(format!(
            "fragment {index}: the cluster's orbitals do not split the reference's occupied and \
             virtual spaces"
        )));
    }
    linear::columns(&vectors, 0..rest)
}

/// `2 Σ_ij Σ_c t_ij^ac [2 t_ij^bc − t_ij^cb]` over the virtuals of `g`.
fn virtual_density(g: &OvOv, energies: &[f64]) -> Result<Matrix<f64>> {
    let (o, v) = (g.nocc, g.nvir);
    let t = solve::first_order_doubles(g, energies)?;
    let mut density = Matrix::zeros(v, v);
    for a in 0..v {
        for b in 0..v {
            let mut acc = 0.0;
            for pair in 0..o * o {
                let block = &t[pair * v * v..(pair + 1) * v * v];
                for c in 0..v {
                    acc += block[a * v + c] * (2.0 * block[b * v + c] - block[c * v + b]);
                }
            }
            density.set(a, b, 2.0 * acc);
        }
    }
    Ok(symmetrized(&density))
}

/// `2 Σ_k Σ_ab t_ik^ab [2 t_jk^ab − t_jk^ba]` over the occupied orbitals of
/// `g`: what the occupied density lacks of two.
fn occupied_depletion(g: &OvOv, energies: &[f64]) -> Result<Matrix<f64>> {
    let (o, v) = (g.nocc, g.nvir);
    let t = solve::first_order_doubles(g, energies)?;
    let mut depletion = Matrix::zeros(o, o);
    for i in 0..o {
        for j in 0..o {
            let mut acc = 0.0;
            for k in 0..o {
                let left = &t[(i * o + k) * v * v..(i * o + k + 1) * v * v];
                let right = &t[(j * o + k) * v * v..(j * o + k + 1) * v * v];
                for a in 0..v {
                    for b in 0..v {
                        acc += left[a * v + b] * (2.0 * right[a * v + b] - right[b * v + a]);
                    }
                }
            }
            depletion.set(i, j, 2.0 * acc);
        }
    }
    Ok(symmetrized(&depletion))
}

/// The natural orbitals of `density` within the columns of `environment`
/// whose eigenvalue exceeds `threshold`, as columns in the space
/// `environment` is written in, and the largest eigenvalue left out.
fn natural_orbitals(
    ctx: &Ctx,
    density: &Matrix<f64>,
    environment: &Matrix<f64>,
    threshold: f64,
) -> Result<(Matrix<f64>, f64)> {
    if environment.cols() == 0 {
        return Ok((environment.clone(), 0.0));
    }
    let (values, vectors) = eigen(ctx, &congruence(density, environment)?)?;
    // Ascending: the kept ones are the last.
    let first = values.partition_point(|x| *x <= threshold);
    let largest_discarded = if first == 0 {
        0.0
    } else {
        values[first - 1].max(0.0)
    };
    let kept = linear::columns(&vectors, first..values.len())?;
    Ok((environment.matmul(&kept)?, largest_discarded))
}

/// One fragment's cluster, ready for a solver.
struct Cluster {
    /// Cluster orbitals over atomic orbitals, occupied first, canonical
    /// within each space.
    coefficients: Matrix<f64>,
    /// Their energies.
    energies: Vec<f64>,
    /// Occupied cluster orbitals.
    occupied: usize,
    /// The one-electron operator with the frozen occupied environment's
    /// mean field.
    one_body: Matrix<f64>,
    /// `P_{ii′}` over the cluster's occupied orbitals, row-major.
    projector: Vec<f64>,
    /// Fragment orbitals.
    fragment_orbitals: usize,
    /// DMET bath orbitals.
    dmet_bath: usize,
    /// Occupied natural orbitals added.
    occupied_added: usize,
    /// Virtual natural orbitals added.
    virtual_added: usize,
    /// Largest depletion left out.
    largest_depletion: f64,
    /// Largest occupation left out.
    largest_occupation: f64,
}

/// The occupied bath natural orbitals of a DMET cluster with virtual
/// orbitals `cluster_virtual`, over the canonical occupied orbitals, and the
/// largest depletion left out: MP2 with every occupied orbital and the
/// cluster's virtuals.
fn occupied_bath(
    ctx: &Ctx,
    reference: &Reference<'_>,
    canon: &Canonical,
    cluster_virtual: &Matrix<f64>,
    environment: &Matrix<f64>,
    eta: f64,
) -> Result<(Matrix<f64>, f64)> {
    let o = canon.occupied.cols();
    if eta == 0.0 {
        return Ok((environment.clone(), 0.0));
    }
    if cluster_virtual.cols() == 0 || environment.cols() == 0 {
        return Ok((Matrix::zeros(o, 0), 0.0));
    }
    let (energies, rotated) = within(ctx, cluster_virtual, &canon.virtual_energies)?;
    let restricted = canon.virtuals.matmul(&rotated)?;
    let g = ao2mo::occupied_virtual(
        ctx,
        reference.eri,
        &beside(&canon.occupied, &restricted)?,
        o,
        0,
    )?;
    let mut all = canon.occupied_energies.clone();
    all.extend_from_slice(&energies);
    natural_orbitals(ctx, &occupied_depletion(&g, &all)?, environment, eta)
}

/// The virtual bath natural orbitals of a DMET cluster with occupied
/// orbitals `cluster_occupied`, over the canonical virtual orbitals, and the
/// largest occupation left out: MP2 with the cluster's occupied orbitals and
/// every virtual.
fn virtual_bath(
    ctx: &Ctx,
    reference: &Reference<'_>,
    canon: &Canonical,
    cluster_occupied: &Matrix<f64>,
    environment: &Matrix<f64>,
    eta: f64,
) -> Result<(Matrix<f64>, f64)> {
    let v = canon.virtuals.cols();
    if eta == 0.0 {
        return Ok((environment.clone(), 0.0));
    }
    let pairs = cluster_occupied.cols();
    if pairs == 0 || environment.cols() == 0 {
        return Ok((Matrix::zeros(v, 0), 0.0));
    }
    let (energies, rotated) = within(ctx, cluster_occupied, &canon.occupied_energies)?;
    let restricted = canon.occupied.matmul(&rotated)?;
    let g = ao2mo::occupied_virtual(
        ctx,
        reference.eri,
        &beside(&restricted, &canon.virtuals)?,
        pairs,
        0,
    )?;
    let mut all = energies;
    all.extend_from_slice(&canon.virtual_energies);
    natural_orbitals(ctx, &virtual_density(&g, &all)?, environment, eta)
}

/// The eigenvectors of `diag(energies)` within the orthonormal columns of
/// `span`, as columns in the space `span` is written in, and their
/// eigenvalues: the canonical orbitals of a subspace.
fn within(ctx: &Ctx, span: &Matrix<f64>, energies: &[f64]) -> Result<(Vec<f64>, Matrix<f64>)> {
    let (values, rotation) = eigen(ctx, &span.transpose().matmul(&scaled_rows(span, energies))?)?;
    Ok((values, span.matmul(&rotation)?))
}

/// The one-electron operator with the mean field of the occupied orbitals
/// the cluster's `active` ones leave out.
fn frozen_operator(
    ctx: &Ctx,
    reference: &Reference<'_>,
    active: &Matrix<f64>,
) -> Result<Matrix<f64>> {
    if active.cols() == reference.alpha {
        return Ok(reference.core_hamiltonian.clone());
    }
    let frozen = symmetrized(
        &reference
            .density(reference.alpha)
            .axpy(-1.0, &active.matmul(&active.transpose())?)?,
    );
    let (coulomb, exchange) = linear::coulomb_exchange(ctx, reference.eri, &frozen)?;
    Ok(symmetrized(
        &reference
            .core_hamiltonian
            .axpy(2.0, &coulomb)?
            .axpy(-1.0, &exchange)?,
    ))
}

/// Build the cluster of fragment `index`.
fn cluster(
    ctx: &Ctx,
    reference: &Reference<'_>,
    canon: &Canonical,
    fragmentation: &Fragmentation,
    index: usize,
    settings: &SieSettings,
) -> Result<Cluster> {
    ctx.check_cancelled()?;
    let o = canon.occupied.cols();
    let inside = &fragmentation.fragments[index].orbitals;
    let schmidt = dmet::schmidt(
        ctx,
        &fragmentation.density,
        inside,
        o,
        index,
        settings.bath_threshold,
    )?;
    let size = schmidt.orbitals.cols();
    let pairs = schmidt.pairs;
    // The DMET cluster's occupied and virtual orbitals, over the reference's
    // canonical occupied and virtual orbitals.
    let (_, natural) = eigen(ctx, &schmidt.density)?;
    let split = size - pairs;
    let cluster_occupied = orthonormalized(
        ctx,
        &canon
            .occupied_local
            .transpose()
            .matmul(&schmidt.orbitals)?
            .matmul(&linear::columns(&natural, split..size)?)?,
    )?;
    let cluster_virtual = orthonormalized(
        ctx,
        &canon
            .virtual_local
            .transpose()
            .matmul(&schmidt.orbitals)?
            .matmul(&linear::columns(&natural, 0..split)?)?,
    )?;
    let occupied_environment = complement(ctx, &cluster_occupied, index)?;
    let virtual_environment = complement(ctx, &cluster_virtual, index)?;

    let (occupied_bath, largest_depletion) = occupied_bath(
        ctx,
        reference,
        canon,
        &cluster_virtual,
        &occupied_environment,
        settings.bno_threshold,
    )?;
    let (virtual_bath, largest_occupation) = virtual_bath(
        ctx,
        reference,
        canon,
        &cluster_occupied,
        &virtual_environment,
        settings.bno_threshold,
    )?;

    // The cluster's spaces, made canonical.
    let occupied_span = beside(&cluster_occupied, &occupied_bath)?;
    let virtual_span = beside(&cluster_virtual, &virtual_bath)?;
    let (occupied_energies, occupied_final) =
        within(ctx, &occupied_span, &canon.occupied_energies)?;
    let (virtual_energies, virtual_final) = within(ctx, &virtual_span, &canon.virtual_energies)?;
    let active = canon.occupied.matmul(&occupied_final)?;
    let coefficients = beside(&active, &canon.virtuals.matmul(&virtual_final)?)?;
    let mut energies = occupied_energies;
    energies.extend_from_slice(&virtual_energies);
    let count = occupied_final.cols();
    let one_body = frozen_operator(ctx, reference, &active)?;

    // ⟨f|i⟩ over the fragment's local orbitals and the cluster's occupied.
    let local = canon.occupied_local.matmul(&occupied_final)?;
    let mut projector = vec![0.0; count * count];
    for i in 0..count {
        for k in 0..count {
            let mut acc = 0.0;
            for &f in inside {
                acc += local.get(f, i) * local.get(f, k);
            }
            projector[i * count + k] = acc;
        }
    }
    if !coefficients.all_finite() || !one_body.all_finite() {
        return Err(numeric(format!(
            "fragment {index}: the cluster's orbitals or its Hamiltonian are not finite"
        )));
    }
    Ok(Cluster {
        coefficients,
        energies,
        occupied: count,
        one_body,
        projector,
        fragment_orbitals: inside.len(),
        dmet_bath: size - inside.len(),
        occupied_added: occupied_bath.cols(),
        virtual_added: virtual_bath.cols(),
        largest_depletion,
        largest_occupation,
    })
}

/// A cluster's share of the correlation energy: the doubles part and the
/// `(T)` part.
fn projected(cluster: &Cluster, amplitudes: &solve::Amplitudes) -> (f64, Option<f64>) {
    let (o, v) = (amplitudes.occupied, amplitudes.virtuals);
    let g = &amplitudes.integrals;
    let tau = |i: usize, j: usize, a: usize, b: usize| {
        amplitudes.t2[((i * o + j) * v + a) * v + b]
            + amplitudes.t1[i * v + a] * amplitudes.t1[j * v + b]
    };
    let mut doubles = 0.0;
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    let mut share = 0.0;
                    for k in 0..o {
                        share += cluster.projector[i * o + k] * tau(k, j, a, b);
                    }
                    doubles += share * (2.0 * g.get(i, a, j, b) - g.get(i, b, j, a));
                }
            }
        }
    }
    let triples = amplitudes.triples.as_ref().map(|resolved| {
        let mut acc = 0.0;
        for i in 0..o {
            for k in 0..o {
                acc += cluster.projector[i * o + k] * resolved[k * o + i];
            }
        }
        acc
    });
    (doubles, triples)
}

/// Solve one cluster and project its amplitudes onto its fragment.
/// `sizes` are the molecule's occupied and virtual orbital counts.
fn solved(
    ctx: &Ctx,
    reference: &Reference<'_>,
    built: &Cluster,
    atoms: Vec<usize>,
    sizes: (usize, usize),
    settings: &SieSettings,
) -> Result<SieFragment> {
    let occupied = built.occupied;
    let unoccupied = built.coefficients.cols() - occupied;
    let (mut share, mut triples, mut whole, mut t1_diagnostic) = (0.0, None, 0.0, None);
    if occupied > 0 && unoccupied > 0 {
        let embedded = cc::Reference {
            core_hamiltonian: &built.one_body,
            overlap: reference.overlap,
            eri: reference.eri,
            coefficients: &built.coefficients,
            alpha: occupied,
            beta: occupied,
        };
        let amplitudes = solve::amplitudes(
            ctx,
            &embedded,
            &built.energies,
            settings.solver,
            settings.ccsd,
        )?;
        let (doubles, perturbative) = projected(built, &amplitudes);
        share = doubles + perturbative.unwrap_or(0.0);
        triples = perturbative;
        whole = amplitudes.correlation;
        t1_diagnostic = amplitudes.t1_diagnostic;
    } else if settings.solver == Solver::CcsdT {
        triples = Some(0.0);
    }
    Ok(SieFragment {
        atoms,
        orbitals: built.fragment_orbitals,
        dmet_bath_orbitals: built.dmet_bath,
        occupied_bath_natural_orbitals: built.occupied_added,
        virtual_bath_natural_orbitals: built.virtual_added,
        cluster_occupied: occupied,
        cluster_virtual: unoccupied,
        frozen_occupied: sizes.0 - occupied,
        discarded_virtual: sizes.1 - unoccupied,
        largest_discarded_depletion: built.largest_depletion,
        largest_discarded_occupation: built.largest_occupation,
        correlation_energy: share,
        triples_energy: triples,
        cluster_correlation_energy: whole,
        t1_diagnostic,
    })
}

/// Systematically improvable embedding of `reference` over `fragments`,
/// each a list of atom indices, which together must contain every atom
/// exactly once, in Löwdin orbitals.
///
/// # Errors
/// [`QError::Unsupported`] for an open-shell reference, a reference that is
/// not Hartree–Fock, the mean-field and exact solvers, local orbitals that
/// span more than the reference's orbitals, and whatever the solver refuses
/// (its ceiling); [`QError::InvalidInput`] for an inconsistent reference,
/// fragments that are empty, overlap or leave atoms out, a frozen core and
/// thresholds out of range; [`QError::Numeric`] for a cluster that is not a
/// determinant, a vanishing denominator and amplitudes that do not
/// converge; [`QError::MemoryExceeded`] and [`QError::Cancelled`].
pub fn run(
    ctx: &Ctx,
    reference: &Reference<'_>,
    fragments: &[Vec<usize>],
    settings: SieSettings,
) -> Result<SieResult> {
    run_with(ctx, reference, fragments, LocalOrbitals::Lowdin, settings)
}

/// [`run`] with the fragment orbitals `orbitals`.
///
/// # Errors
/// As [`run`], and what [`crate::fragment::run_with`] refuses for the
/// orbitals chosen.
pub fn run_with(
    ctx: &Ctx,
    reference: &Reference<'_>,
    fragments: &[Vec<usize>],
    orbitals: LocalOrbitals<'_>,
    settings: SieSettings,
) -> Result<SieResult> {
    shares(ctx, reference, fragments, orbitals, settings, true)
}

/// [`run_with`] when `partition` holds. Without it the fragments may leave
/// atoms out: each fragment's cluster and share are what they are in a
/// complete partition, `correlation_energy` is the sum over the fragments
/// given, which is not the molecule's, and no embedding term is returned.
/// For [`crate::periodic_sie`], where the fragments of one cell stand for
/// their translated copies.
pub(crate) fn shares(
    ctx: &Ctx,
    reference: &Reference<'_>,
    fragments: &[Vec<usize>],
    orbitals: LocalOrbitals<'_>,
    settings: SieSettings,
    partition: bool,
) -> Result<SieResult> {
    let ctx = ctx.child("embed/sie");
    ctx.check_cancelled()?;
    check_settings(&settings)?;
    let shape = reference.validate("the systematically improvable embedding")?;
    if partition {
        dmet::fragment_sizes(reference, fragments)?;
    }
    let virtuals = shape.nmo - shape.occupied;
    let _workspace = Reservation::new(&ctx, workspace_bytes(shape.nbf, shape.occupied, virtuals)?)?;
    let fragmentation = fragment::run_with(&ctx, reference, fragments, orbitals)?;
    if fragmentation.orthogonalizer.cols() != shape.nmo {
        return Err(QError::Unsupported {
            what: format!(
                "the systematically improvable embedding with {} local orbitals over {} \
                 molecular orbitals",
                fragmentation.orthogonalizer.cols(),
                shape.nmo
            ),
            hint: Some(
                "the environment is divided into the reference's occupied and virtual orbitals, \
                 so the local orbitals must span exactly the reference's"
                    .into(),
            ),
        });
    }
    let canon = canonical(&ctx, reference, shape.occupied, &fragmentation)?;

    let mut out = Vec::with_capacity(fragments.len());
    let mut correlation_energy = 0.0;
    let mut triples_energy = (settings.solver == Solver::CcsdT).then_some(0.0);
    let mut complete = partition;
    let sizes = (shape.occupied, virtuals);
    for (index, fragment) in fragmentation.fragments.iter().enumerate() {
        let built = cluster(&ctx, reference, &canon, &fragmentation, index, &settings)?;
        let entry = solved(
            &ctx,
            reference,
            &built,
            fragment.atoms.clone(),
            sizes,
            &settings,
        )?;
        complete &= entry.frozen_occupied == 0 && entry.discarded_virtual == 0;
        correlation_energy += entry.correlation_energy;
        if let (Some(total), Some(part)) = (triples_energy.as_mut(), entry.triples_energy) {
            *total += part;
        }
        out.push(entry);
    }
    let energy_total = reference.nuclear_repulsion + canon.energy + correlation_energy;
    if !energy_total.is_finite() {
        return Err(numeric("the embedding energy is not finite".into()));
    }
    ctx.check_cancelled()?;
    Ok(SieResult {
        energy_total,
        reference_energy: canon.energy,
        correlation_energy,
        triples_energy,
        solver: settings.solver,
        bno_threshold: settings.bno_threshold,
        fragments: out,
        local_orbitals: fragmentation.local_orbitals,
        brillouin_violation: canon.brillouin_violation,
        embedding_error: complete.then(|| {
            let mut term = ErrorTerm::symmetric(TermKind::Embedding, 0.0, ConfidenceBasis::Bound);
            term.source =
                Some("every cluster is the whole molecule: the energy is the solver's own".into());
            term
        }),
    })
}
