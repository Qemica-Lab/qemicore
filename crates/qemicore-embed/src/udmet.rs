//! One-shot density-matrix embedding theory for an unrestricted determinant:
//! open shells.
//!
//! [`crate::dmet`] embeds a closed-shell determinant and refuses anything
//! else. A radical, a high-spin state, or a bond stretched until the
//! restricted determinant breaks has an unrestricted one instead — separate
//! α and β orbitals and separate α and β electron counts — and this module
//! embeds that.
//!
//! # The bath, per spin
//!
//! An unrestricted determinant is a product of an α determinant and a β
//! determinant, so its Schmidt decomposition between a fragment and its
//! environment is the product of the two spins' decompositions. Each spin's
//! per-spin density `D_σ` in the local orbitals is a projector, and the
//! closed-shell construction applies to it unchanged ([`crate::dmet`]'s
//! Schmidt routine, called once per spin): the α bath is built from `D_α`,
//! the β bath from `D_β`, each with its own singular values, its own cluster
//! electron count and its own core determinant. The two baths are different
//! orbitals; this is the spin-unrestricted DMET of Zheng and Chan, and not
//! a common bath built from the spin-summed density, which is not a
//! projector and has no exact Schmidt decomposition. For a closed shell the
//! two baths coincide and everything below reduces to [`crate::dmet`], which
//! is tested to `1e-10` Eh.
//!
//! # The embedding Hamiltonian, over spin orbitals
//!
//! With cluster orbitals `C_α` (`n_α` of them) and `C_β` (`n_β`), the core
//! densities `D^core_σ` fold into a one-body term per spin,
//!
//! ```text
//! h̃^σ = C_σᵀ (h + J[D^core_α + D^core_β] − K[D^core_σ]) C_σ,
//! ```
//!
//! and the two-electron integrals have three blocks, `(αα|αα)`, `(ββ|ββ)`
//! and `(αα|ββ)`. They are held as one **spin-orbital** Hamiltonian over
//! `n_α + n_β` spin orbitals, α first: `h̃` block diagonal and `(PQ|RS)` zero
//! unless `P, Q` share a spin and `R, S` share a spin. Every solver reads
//! that one object.
//!
//! # The energy
//!
//! Democratic partitioning over spin orbitals: the fragment's spin orbitals
//! are its `f` local orbitals in each spin — the first `f` of each block —
//! and its energy is everything whose first spin-orbital index lies on them,
//!
//! ```text
//! E_x = Σ_{P∈F} [ Σ_Q ½(h_PQ + h̃_PQ) γ_PQ + ½ Σ_QRS (PQ|RS) Γ_PQRS ],
//! ```
//!
//! with `γ_PQ = ⟨a†_P a_Q⟩` and `Γ_PQRS = ⟨a†_P a†_R a_S a_Q⟩`. Summed over
//! the two spins of each spatial index this is [`crate::dmet`]'s formula.
//! The fragment's electrons are `Σ_{P∈F} γ_PP`, reported per spin; one
//! global chemical potential, the same for both spins, is fitted to the
//! total exactly as there.
//!
//! # Solvers
//!
//! * [`Solver::Casci`] — exact diagonalisation of the spin-orbital
//!   Hamiltonian in the cluster's `(N_α, N_β)` sector, by this crate's
//!   spin-orbital solver (`qemicore_corr::casci` takes one orbital set for
//!   both spins); the densities from its vector. A degenerate cluster ground
//!   state is refused.
//! * [`Solver::MeanField`] — unrestricted Hartree–Fock in the cluster, from
//!   the reference's own cluster densities. Exact: the reference energy at
//!   `μ = 0`, for every partition.
//! * [`Solver::Ccsd`] — UCCSD (`qemicore_corr::cc::unrestricted`) on the
//!   cluster UHF determinant, with the **amplitude-projected** correlation
//!   energy (Nusspickel and Booth) at `μ = 0`, in its spin-orbital form:
//!   the occupied index of each pair projected onto the fragment,
//!
//!   ```text
//!   E_c,x = ¼ Σ_σ Σ P^σ_ii′ τ^σσ_i′jab ⟨ij‖ab⟩ + ½ Σ (P^α_ii′ τ^αβ_i′jab + P^β_jj′ τ^αβ_ij′ab) (ia|jb),
//!   ```
//!
//!   which for a closed shell is the restricted expression. UCCSD takes an
//!   atomic-orbital-like basis shared by both spins, so the cluster is
//!   passed as the direct sum of its α and β spaces (identity overlap,
//!   block-diagonal one-body operator, the spin-orbital integrals as they
//!   are) with each spin's orbitals in its own block. That needs the same
//!   number of α and β cluster orbitals; clusters whose baths differ in size
//!   are refused for this solver. The spin diagnostics UCCSD reports are
//!   meaningless in that basis and are not passed on.
//! * MP2 and CCSD(T) are refused, as in [`crate::dmet`].
//!
//! # Local orbitals
//!
//! Löwdin or meta-Löwdin orbitals ([`LocalOrbitals`]), which depend on the
//! basis alone and so serve both spins; intrinsic atomic orbitals, built
//! from one set of occupied orbitals, are refused.
//!
//! # Not here
//!
//! Self-consistent (correlation-potential) unrestricted DMET, bath
//! truncation, and the open-shell forms of the projection embedding and the
//! pipeline.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_corr::ao2mo;
use qemicore_corr::cc::CANONICAL_TOLERANCE;
use qemicore_corr::cc::unrestricted::{self, SpinOrbitals, UccsdResult};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;

use crate::dmet::{self, DmetSettings, Partitioning};
use crate::fragment::{self, LocalBasis, LocalOrbitals};
use crate::linear::{self, congruence, mebibytes, symmetrized, trace_product};
use crate::reference::UnrestrictedReference;
use crate::scf::{self, SpinMeanField};
use crate::solve::Solver;
use crate::spin_ci::{self, SpinDensities, SpinHamiltonian};

/// One fragment's part of an unrestricted DMET calculation. Per-spin pairs
/// are `[α, β]`.
#[derive(Debug, Clone)]
pub struct UnrestrictedFragmentEnergy {
    /// The fragment's atoms, ascending.
    pub atoms: Vec<usize>,
    /// Fragment orbitals of each spin.
    pub orbitals: usize,
    /// Bath orbitals of each spin.
    pub bath_orbitals: [usize; 2],
    /// Electrons of each spin in the cluster.
    pub cluster_electrons: [usize; 2],
    /// Electrons of each spin in the core determinant outside it.
    pub core_electrons: [usize; 2],
    /// Singular values that gave bath orbitals, per spin, descending.
    pub singular_values: [Vec<f64>; 2],
    /// Singular values at or below the threshold, per spin, descending.
    pub dropped_singular_values: [Vec<f64>; 2],
    /// Electrons of each spin the reference puts on the fragment.
    pub mean_field_electrons: [f64; 2],
    /// Electrons of each spin the solver puts on the fragment, at the final
    /// chemical potential; the cluster mean field's for coupled cluster.
    pub electrons: [f64; 2],
    /// The fragment's share of the electronic energy.
    pub energy: f64,
    /// The `T₁` diagnostic of the cluster, for the coupled-cluster solver.
    pub t1_diagnostic: Option<f64>,
}

/// What an unrestricted one-shot DMET calculation produced.
#[derive(Debug, Clone)]
pub struct UnrestrictedDmetResult {
    /// Total energy: the fragment energies plus the nuclear repulsion.
    pub energy_total: f64,
    /// Sum of the fragment energies.
    pub energy_electronic: f64,
    /// Electronic energy of the reference determinant, recomputed here.
    pub reference_energy: f64,
    /// The global chemical potential, the same for both spins, in Hartree.
    pub chemical_potential: f64,
    /// `Σ_x (N_x^α + N_x^β) − N` at that potential, in electrons.
    pub electron_error: f64,
    /// Evaluations of every cluster the potential search took.
    pub potential_evaluations: u32,
    /// How the fragment energies were assembled.
    pub partitioning: Partitioning,
    /// The solver used.
    pub solver: Solver,
    /// One entry per fragment, in the order given.
    pub fragments: Vec<UnrestrictedFragmentEnergy>,
    /// The fragment orbitals: `"lowdin"` or `"meta-lowdin"`.
    pub local_orbitals: &'static str,
    /// Zero, as a bound, when one fragment is the whole molecule or the
    /// solver is the mean field; `None` otherwise.
    pub embedding_error: Option<ErrorTerm>,
}

/// One fragment's embedding problem over spin orbitals.
#[derive(Debug, Clone)]
struct SpinCluster {
    /// Fragment orbitals per spin: the first of each block.
    fragment_orbitals: usize,
    /// Cluster orbitals of each spin.
    blocks: [usize; 2],
    /// Electrons of each spin in the cluster.
    electrons: [usize; 2],
    /// Electrons of each spin in the core.
    core_electrons: [usize; 2],
    /// The bare one-electron operator, block diagonal.
    h_bare: Matrix<f64>,
    /// The one-electron operator with the core folded in, block diagonal.
    h_embed: Matrix<f64>,
    /// `(PQ|RS)` over the spin orbitals, zero across spins within a pair.
    eri: Vec<f64>,
    /// The reference's spin-orbital density in the cluster.
    density: Matrix<f64>,
    /// Singular values kept, per spin.
    singular_values: [Vec<f64>; 2],
    /// Singular values dropped, per spin.
    dropped: [Vec<f64>; 2],
}

impl SpinCluster {
    fn size(&self) -> usize {
        self.blocks[0] + self.blocks[1]
    }

    /// The fragment's spin orbitals: the first `f` of each block.
    fn fragment(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.fragment_orbitals).chain(self.blocks[0]..self.blocks[0] + self.fragment_orbitals)
    }
}

/// A cluster solved at one chemical potential.
struct SpinSolved {
    electrons: [f64; 2],
    energy: f64,
    t1_diagnostic: Option<f64>,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn internal(message: String) -> QError {
    QError::Internal {
        location: "embed/udmet".into(),
        message,
    }
}

/// Peak storage an unrestricted DMET calculation is admitted for, in bytes.
///
/// Sixteen `nbf × nbf` matrices, and for each fragment of `f` orbitals a
/// cluster of at most `n = min(2f, nbf)` orbitals per spin, so `2n` spin
/// orbitals: its integrals, the two-particle density and one transformation
/// intermediate (`3 (2n)⁴`) and twelve `2n × 2n` matrices, every cluster
/// held for the whole potential search. Rounded up to a mebibyte; the
/// caller's integrals are additional and each solver admits its own
/// workspace on top.
///
/// # Errors
/// [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(nbf: usize, fragment_orbitals: &[usize]) -> Result<u64> {
    let count = || -> Option<u128> {
        let mut elements = linear::squares(16, nbf)?;
        for &f in fragment_orbitals {
            let n = (f as u128)
                .checked_mul(2)?
                .min(nbf as u128)
                .checked_mul(2)?;
            let square = n.checked_mul(n)?;
            elements = elements
                .checked_add(square.checked_mul(square)?.checked_mul(3)?)?
                .checked_add(square.checked_mul(12)?)?;
        }
        Some(elements)
    };
    mebibytes(count())
}

/// Refuse what the settings decide before anything is built.
fn check_settings(settings: &DmetSettings) -> Result<()> {
    dmet::check_settings(settings)?;
    if settings.bath_truncation > settings.bath_threshold {
        return Err(QError::Unsupported {
            what: "bath truncation in unrestricted DMET".into(),
            hint: Some(
                "the rounded environment of a truncated bath is implemented for a closed-shell \
                 determinant only; leave bath_truncation at 0"
                    .into(),
            ),
        });
    }
    Ok(())
}

/// The electronic energy of the unrestricted determinant with atomic-orbital
/// densities `ao`.
fn determinant_energy(
    ctx: &Ctx,
    reference: &UnrestrictedReference<'_>,
    ao: &[Matrix<f64>; 2],
) -> Result<f64> {
    let (ja, ka) = linear::coulomb_exchange(ctx, reference.eri, &ao[0])?;
    let (jb, kb) = linear::coulomb_exchange(ctx, reference.eri, &ao[1])?;
    let coulomb = ja.axpy(1.0, &jb)?;
    let mut energy = 0.0;
    for (density, exchange) in ao.iter().zip([&ka, &kb]) {
        energy += trace_product(density, reference.core_hamiltonian)
            + 0.5 * trace_product(density, &coulomb.axpy(-1.0, exchange)?);
    }
    Ok(energy)
}

/// `[a 0; 0 b]`.
fn block_diagonal(a: &Matrix<f64>, b: &Matrix<f64>) -> Matrix<f64> {
    let (na, nb) = (a.rows(), b.rows());
    let mut out = Matrix::zeros(na + nb, na + nb);
    for p in 0..na {
        for q in 0..na {
            out.set(p, q, a.get(p, q));
        }
    }
    for p in 0..nb {
        for q in 0..nb {
            out.set(na + p, na + q, b.get(p, q));
        }
    }
    out
}

/// The inputs every cluster of one calculation shares.
struct Shared<'a> {
    reference: &'a UnrestrictedReference<'a>,
    basis: &'a LocalBasis,
    /// Per-spin densities in the local orbitals.
    local: [Matrix<f64>; 2],
    /// Per-spin densities in the atomic orbitals.
    ao: [Matrix<f64>; 2],
    occupied: [usize; 2],
}

/// Build fragment `index`'s cluster: a Schmidt bath per spin, the core
/// determinant of each spin, and the spin-orbital embedding Hamiltonian.
fn cluster(
    ctx: &Ctx,
    shared: &Shared<'_>,
    orbitals: &[usize],
    index: usize,
    bath_threshold: f64,
) -> Result<SpinCluster> {
    ctx.check_cancelled()?;
    let reference = shared.reference;
    let mut coefficients = Vec::with_capacity(2);
    let mut cores = Vec::with_capacity(2);
    let mut densities = Vec::with_capacity(2);
    let mut electrons = [0; 2];
    let mut singular_values = [Vec::new(), Vec::new()];
    let mut dropped = [Vec::new(), Vec::new()];
    for spin in 0..2 {
        let bath = dmet::schmidt(
            ctx,
            &shared.local[spin],
            orbitals,
            shared.occupied[spin],
            index,
            bath_threshold,
        )?;
        let c = shared.basis.orthogonalizer.matmul(&bath.orbitals)?;
        let core = symmetrized(
            &shared.ao[spin].axpy(-1.0, &c.matmul(&bath.density)?.matmul(&c.transpose())?)?,
        );
        coefficients.push(c);
        cores.push(core);
        densities.push(bath.density);
        electrons[spin] = bath.pairs;
        singular_values[spin] = bath.singular_values;
        dropped[spin] = bath.dropped;
    }
    let (ja, ka) = linear::coulomb_exchange(ctx, reference.eri, &cores[0])?;
    let (jb, kb) = linear::coulomb_exchange(ctx, reference.eri, &cores[1])?;
    let coulomb = ja.axpy(1.0, &jb)?;
    let h = reference.core_hamiltonian;
    let embedded = [
        h.axpy(1.0, &coulomb.axpy(-1.0, &ka)?)?,
        h.axpy(1.0, &coulomb.axpy(-1.0, &kb)?)?,
    ];
    let blocks = [coefficients[0].cols(), coefficients[1].cols()];
    let h_bare = block_diagonal(
        &congruence(h, &coefficients[0])?,
        &congruence(h, &coefficients[1])?,
    );
    let h_embed = block_diagonal(
        &congruence(&embedded[0], &coefficients[0])?,
        &congruence(&embedded[1], &coefficients[1])?,
    );
    let nbf = coefficients[0].rows();
    let mut data = Vec::with_capacity(nbf * (blocks[0] + blocks[1]));
    data.extend_from_slice(coefficients[0].as_slice());
    data.extend_from_slice(coefficients[1].as_slice());
    let combined = Matrix::from_col_major(nbf, blocks[0] + blocks[1], data)?;
    let mut eri = ao2mo::full(ctx, reference.eri, &combined)?;
    let n = blocks[0] + blocks[1];
    let spin = |p: usize| p >= blocks[0];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    if spin(p) != spin(q) || spin(r) != spin(s) {
                        eri[((p * n + q) * n + r) * n + s] = 0.0;
                    }
                }
            }
        }
    }
    if !h_embed.all_finite() || eri.iter().any(|v| !v.is_finite()) {
        return Err(QError::Numeric {
            operation: "embed/udmet".into(),
            message: format!("fragment {index}: the embedding Hamiltonian is not finite"),
        });
    }
    Ok(SpinCluster {
        fragment_orbitals: orbitals.len(),
        blocks,
        electrons,
        core_electrons: [
            shared.occupied[0] - electrons[0],
            shared.occupied[1] - electrons[1],
        ],
        h_bare,
        h_embed,
        eri,
        density: block_diagonal(&densities[0], &densities[1]),
        singular_values,
        dropped,
    })
}

/// `h̃` with `mu` subtracted on the fragment's spin orbitals.
fn shifted(cluster: &SpinCluster, mu: f64) -> Matrix<f64> {
    let mut h = cluster.h_embed.clone();
    for p in cluster.fragment() {
        h.set(p, p, h.get(p, p) - mu);
    }
    h
}

/// The democratic fragment energy and per-spin electron count.
fn democratic(cluster: &SpinCluster, densities: &SpinDensities) -> (f64, [f64; 2]) {
    let n = cluster.size();
    let (mut one, mut two) = (0.0, 0.0);
    let mut electrons = [0.0; 2];
    for p in cluster.fragment() {
        electrons[usize::from(p >= cluster.blocks[0])] += densities.one.get(p, p);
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

/// The cluster as UCCSD takes it: the direct sum of the α and β spaces as
/// its basis, each spin's orbitals in its own block.
fn direct_sum_orbitals(mean_field: &SpinMeanField, n: usize) -> [Matrix<f64>; 2] {
    let mut out = [Matrix::zeros(2 * n, n), Matrix::zeros(2 * n, n)];
    for (spin, c) in out.iter_mut().enumerate() {
        for p in 0..n {
            for i in 0..n {
                c.set(spin * n + p, i, mean_field.coefficients[spin].get(p, i));
            }
        }
    }
    out
}

/// The correlation energy of converged UCCSD amplitudes with the occupied
/// index of each pair projected onto the fragment (module docs).
fn projected_correlation(
    ctx: &Ctx,
    cluster: &SpinCluster,
    mean_field: &SpinMeanField,
    orbitals: &[Matrix<f64>; 2],
    amplitudes: &UccsdResult,
) -> Result<f64> {
    let n = cluster.blocks[0];
    let (o, v) = (amplitudes.active_occupied, amplitudes.virtuals);
    if o != cluster.electrons || o[0] + v[0] != n || o[1] + v[1] != n {
        return Err(internal(
            "the coupled-cluster amplitudes do not have the cluster's shape".into(),
        ));
    }
    if amplitudes.brillouin_violation > CANONICAL_TOLERANCE {
        return Err(QError::Numeric {
            operation: "embed/udmet".into(),
            message: format!(
                "the cluster determinant violates the Brillouin condition by {:.3e} Eh; the \
                 projected energy omits the singles Fock term and needs a converged cluster \
                 Hartree-Fock",
                amplitudes.brillouin_violation
            ),
        });
    }
    // Projectors of each spin's occupied orbitals onto the fragment.
    let projector = |spin: usize| {
        let c = &mean_field.coefficients[spin];
        let os = o[spin];
        let mut out = vec![0.0; os * os];
        for i in 0..os {
            for k in 0..os {
                let mut acc = 0.0;
                for f in 0..cluster.fragment_orbitals {
                    acc += c.get(f, i) * c.get(f, k);
                }
                out[i * os + k] = acc;
            }
        }
        out
    };
    let projectors = [projector(0), projector(1)];
    let mut data = Vec::with_capacity(4 * n * n);
    data.extend_from_slice(orbitals[0].as_slice());
    data.extend_from_slice(orbitals[1].as_slice());
    let all = Matrix::from_col_major(2 * n, 2 * n, data)?;
    let mo = ao2mo::full(ctx, &cluster.eri, &all)?;
    let m = 2 * n;
    let g = |p: usize, q: usize, r: usize, s: usize| mo[((p * m + q) * m + r) * m + s];

    let mut energy = 0.0;
    for spin in 0..2 {
        let (os, vs) = (o[spin], v[spin]);
        let (t1, t2) = (&amplitudes.t1[spin], &amplitudes.t2_same_spin[spin]);
        let tau = |i: usize, j: usize, a: usize, b: usize| {
            t2[((i * os + j) * vs + a) * vs + b] + t1[i * vs + a] * t1[j * vs + b]
                - t1[i * vs + b] * t1[j * vs + a]
        };
        let base = spin * n;
        let p = &projectors[spin];
        for i in 0..os {
            ctx.check_cancelled()?;
            for j in 0..os {
                for a in 0..vs {
                    for b in 0..vs {
                        let mut projected = 0.0;
                        for k in 0..os {
                            projected += p[i * os + k] * tau(k, j, a, b);
                        }
                        let (ii, jj, aa, bb) = (base + i, base + j, base + os + a, base + os + b);
                        energy += 0.25 * projected * (g(ii, aa, jj, bb) - g(ii, bb, jj, aa));
                    }
                }
            }
        }
    }
    let (oa, ob, va, vb) = (o[0], o[1], v[0], v[1]);
    let (t1a, t1b, t2) = (
        &amplitudes.t1[0],
        &amplitudes.t1[1],
        &amplitudes.t2_opposite_spin,
    );
    let tau = |i: usize, j: usize, a: usize, b: usize| {
        t2[((i * ob + j) * va + a) * vb + b] + t1a[i * va + a] * t1b[j * vb + b]
    };
    let (pa, pb) = (&projectors[0], &projectors[1]);
    for i in 0..oa {
        ctx.check_cancelled()?;
        for j in 0..ob {
            for a in 0..va {
                for b in 0..vb {
                    let mut projected = 0.0;
                    for k in 0..oa {
                        projected += pa[i * oa + k] * tau(k, j, a, b);
                    }
                    for k in 0..ob {
                        projected += pb[j * ob + k] * tau(i, k, a, b);
                    }
                    energy += 0.5 * projected * g(i, oa + a, n + j, n + ob + b);
                }
            }
        }
    }
    Ok(energy)
}

/// Solve one cluster at chemical potential `mu`.
fn solve_cluster(
    ctx: &Ctx,
    cluster: &SpinCluster,
    mu: f64,
    settings: &DmetSettings,
) -> Result<SpinSolved> {
    ctx.check_cancelled()?;
    let h = shifted(cluster, mu);
    let problem = SpinHamiltonian {
        one_body: &h,
        two_body: &cluster.eri,
        blocks: cluster.blocks,
    };
    match settings.solver {
        Solver::Casci => {
            let ground = spin_ci::ground_state(ctx, &problem, cluster.electrons)?;
            let densities = spin_ci::densities(ctx, cluster.blocks, &ground)?;
            let recomputed = densities.energy(&h, &cluster.eri);
            if (recomputed - ground.energy).abs() > 1e-8 * ground.energy.abs().max(1.0) {
                return Err(internal(format!(
                    "the densities give {recomputed:.12} for an eigenvalue of {:.12}",
                    ground.energy
                )));
            }
            let (energy, electrons) = democratic(cluster, &densities);
            Ok(SpinSolved {
                electrons,
                energy,
                t1_diagnostic: None,
            })
        }
        Solver::MeanField | Solver::Ccsd => {
            let mean_field = scf::solve_unrestricted(
                ctx,
                "embed/udmet/cluster-scf",
                &problem,
                cluster.electrons,
                &cluster.density,
                settings.scf,
            )?;
            let densities = SpinDensities::from_determinant(&mean_field.density);
            let (mut energy, electrons) = democratic(cluster, &densities);
            let correlates = (0..2).any(|spin| {
                cluster.electrons[spin] > 0 && cluster.electrons[spin] < cluster.blocks[spin]
            });
            let mut t1_diagnostic = None;
            if settings.solver == Solver::Ccsd && correlates {
                let n = cluster.blocks[0];
                let orbitals = direct_sum_orbitals(&mean_field, n);
                let overlap = Matrix::identity(2 * n);
                let embedded = unrestricted::Reference {
                    core_hamiltonian: &h,
                    overlap: &overlap,
                    eri: &cluster.eri,
                    alpha: SpinOrbitals {
                        coefficients: &orbitals[0],
                        occupied: cluster.electrons[0],
                    },
                    beta: SpinOrbitals {
                        coefficients: &orbitals[1],
                        occupied: cluster.electrons[1],
                    },
                };
                let amplitudes = unrestricted::ccsd::run(ctx, &embedded, settings.ccsd)?;
                if (amplitudes.reference_energy - mean_field.energy).abs()
                    > 1e-7 * mean_field.energy.abs().max(1.0)
                {
                    return Err(internal(format!(
                        "the coupled-cluster reference energy {:.12} is not the cluster \
                         mean-field energy {:.12}",
                        amplitudes.reference_energy, mean_field.energy
                    )));
                }
                energy += projected_correlation(ctx, cluster, &mean_field, &orbitals, &amplitudes)?;
                t1_diagnostic = Some(amplitudes.t1_diagnostic);
            }
            Ok(SpinSolved {
                electrons,
                energy,
                t1_diagnostic,
            })
        }
        Solver::Mp2 | Solver::CcsdT => Err(internal(
            "a solver refused at admission reached a cluster".into(),
        )),
    }
}

/// One-shot unrestricted DMET of `reference` over `fragments`, each a list of
/// atom indices, which together must contain every atom exactly once, in
/// Löwdin orbitals.
///
/// # Errors
/// [`QError::Unsupported`] for the CCSD(T) and MP2 solvers, bath
/// truncation, a cluster above the exact solver's ceiling, and for the CCSD
/// solver a cluster whose α and β baths differ in size;
/// [`QError::InvalidInput`] for an inconsistent reference, fragments that
/// are empty, overlap or leave atoms out, and settings out of range;
/// [`QError::Numeric`] for a basis too close to linear dependence, a cluster
/// that is not a determinant, a degenerate exact cluster ground state, a
/// chemical potential that cannot be bracketed or does not converge, and
/// solver failures; [`QError::ScfNoConvergence`] from a cluster UHF;
/// [`QError::MemoryExceeded`] and [`QError::Cancelled`].
pub fn run(
    ctx: &Ctx,
    reference: &UnrestrictedReference<'_>,
    fragments: &[Vec<usize>],
    settings: DmetSettings,
) -> Result<UnrestrictedDmetResult> {
    run_with(ctx, reference, fragments, LocalOrbitals::Lowdin, settings)
}

/// [`run`] with the fragment orbitals `orbitals`: Löwdin ([`run`]) or
/// meta-Löwdin.
///
/// # Errors
/// As [`run`]; [`QError::Unsupported`] for intrinsic atomic orbitals, and
/// what the meta-Löwdin construction refuses.
#[allow(
    clippy::too_many_lines,
    reason = "validation, clusters, the potential search and the result, read top to bottom"
)]
pub fn run_with(
    ctx: &Ctx,
    reference: &UnrestrictedReference<'_>,
    fragments: &[Vec<usize>],
    orbitals: LocalOrbitals<'_>,
    settings: DmetSettings,
) -> Result<UnrestrictedDmetResult> {
    let ctx = ctx.child("embed/udmet");
    ctx.check_cancelled()?;
    check_settings(&settings)?;
    let occupied = reference.validate()?;
    let nbf = reference.overlap.rows();
    if reference.alpha_coefficients.cols() != nbf {
        return Err(QError::Numeric {
            operation: "embed/udmet".into(),
            message: format!(
                "the reference has {} orbitals over {nbf} basis functions: its SCF dropped \
                 linear dependencies, and the fragment spaces would not lie in its orbital \
                 space",
                reference.alpha_coefficients.cols()
            ),
        });
    }
    let (atoms, unassigned) = fragment::validate_atoms(fragments, reference.atoms)?;
    if !unassigned.is_empty() {
        return Err(invalid(
            "embed.fragments",
            format!(
                "the fragments do not partition the molecule: atoms {unassigned:?} are in \
                 none, and the DMET energy is a sum over a complete partition"
            ),
        ));
    }
    let sizes: Vec<usize> = atoms
        .iter()
        .map(|list| {
            reference
                .function_atoms
                .iter()
                .filter(|a| list.contains(a))
                .count()
        })
        .collect();
    let _workspace = Reservation::new(&ctx, workspace_bytes(nbf, &sizes)?)?;
    let basis = fragment::local_basis(&ctx, reference.overlap, reference.function_atoms, orbitals)?;
    let ao = reference.densities();
    let local = [
        congruence(&ao[0], &basis.to_local)?,
        congruence(&ao[1], &basis.to_local)?,
    ];
    let reference_energy = determinant_energy(&ctx, reference, &ao)?;
    let shared = Shared {
        reference,
        basis: &basis,
        local,
        ao,
        occupied,
    };

    let mut members = Vec::with_capacity(atoms.len());
    let mut clusters = Vec::with_capacity(atoms.len());
    for (index, list) in atoms.iter().enumerate() {
        let orbitals: Vec<usize> = (0..nbf)
            .filter(|&mu| list.contains(&basis.orbital_atoms[mu]))
            .collect();
        if orbitals.is_empty() {
            return Err(invalid(
                "embed.fragments",
                format!("fragment {index} has no basis functions on its atoms"),
            ));
        }
        let built = cluster(&ctx, &shared, &orbitals, index, settings.bath_threshold)?;
        match settings.solver {
            Solver::Casci => {
                spin_ci::dimension(built.blocks, built.electrons)?;
            }
            Solver::Ccsd if built.blocks[0] != built.blocks[1] => {
                return Err(QError::Unsupported {
                    what: format!(
                        "UCCSD on fragment {index}, whose alpha and beta clusters have {} and \
                         {} orbitals",
                        built.blocks[0], built.blocks[1]
                    ),
                    hint: Some(
                        "the coupled-cluster module takes one basis for both spins, and the \
                         cluster is passed as the direct sum of equal alpha and beta spaces; \
                         use the exact or mean-field solver, or a bath threshold that keeps \
                         the same number of bath orbitals in both spins"
                            .into(),
                    ),
                });
            }
            _ => {}
        }
        members.push(orbitals);
        clusters.push(built);
    }

    let target = (occupied[0] + occupied[1]) as f64;
    let mut evaluations = 0_u32;
    let mut evaluate = |mu: f64| -> Result<(f64, Vec<SpinSolved>)> {
        evaluations += 1;
        let mut solved = Vec::with_capacity(clusters.len());
        let mut electrons = 0.0;
        for cluster in &clusters {
            let one = solve_cluster(&ctx, cluster, mu, &settings)?;
            electrons += one.electrons[0] + one.electrons[1];
            solved.push(one);
        }
        Ok((electrons - target, solved))
    };
    let (mut chemical_potential, (mut electron_error, mut solved)) = (0.0, evaluate(0.0)?);
    if settings.solver == Solver::Casci && electron_error.abs() > settings.electron_tolerance {
        (chemical_potential, electron_error, solved) =
            dmet::fit_potential(electron_error, solved, &settings, &mut evaluate)?;
    }

    let mut energy_electronic = 0.0;
    let mut out = Vec::with_capacity(clusters.len());
    for (((cluster, one), list), orbitals) in clusters.iter().zip(&solved).zip(&atoms).zip(&members)
    {
        energy_electronic += one.energy;
        let population = |spin: usize| orbitals.iter().map(|&i| shared.local[spin].get(i, i)).sum();
        out.push(UnrestrictedFragmentEnergy {
            atoms: list.clone(),
            orbitals: cluster.fragment_orbitals,
            bath_orbitals: cluster.blocks.map(|b| b - cluster.fragment_orbitals),
            cluster_electrons: cluster.electrons,
            core_electrons: cluster.core_electrons,
            singular_values: cluster.singular_values.clone(),
            dropped_singular_values: cluster.dropped.clone(),
            mean_field_electrons: [population(0), population(1)],
            electrons: one.electrons,
            energy: one.energy,
            t1_diagnostic: one.t1_diagnostic,
        });
    }
    let energy_total = energy_electronic + reference.nuclear_repulsion;
    if !energy_total.is_finite() {
        return Err(QError::Numeric {
            operation: "embed/udmet".into(),
            message: "the DMET energy is not finite".into(),
        });
    }
    let exact = if settings.solver == Solver::MeanField {
        Some("the embedding is exact for the mean-field solver")
    } else if clusters.len() == 1 {
        Some("one fragment is the whole molecule: the embedding is the identity")
    } else {
        None
    };
    ctx.check_cancelled()?;
    Ok(UnrestrictedDmetResult {
        energy_total,
        energy_electronic,
        reference_energy,
        chemical_potential,
        electron_error,
        potential_evaluations: evaluations,
        partitioning: if settings.solver == Solver::Ccsd {
            Partitioning::ProjectedAmplitudes
        } else {
            Partitioning::Democratic
        },
        solver: settings.solver,
        fragments: out,
        local_orbitals: orbitals.name(),
        embedding_error: exact.map(|source| {
            let mut term = ErrorTerm::symmetric(TermKind::Embedding, 0.0, ConfidenceBasis::Bound);
            term.source = Some(source.into());
            term
        }),
    })
}
