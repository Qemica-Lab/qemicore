//! Density-matrix embedding of a lattice model, with a self-consistent
//! correlation potential (Knizia and Chan).
//!
//! # The construction
//!
//! The fragment is one cell of the [`Lattice`] — merge cells first with
//! [`Lattice::supercell`] for a larger one. Every cell is equivalent, so one
//! embedding problem stands for all of them.
//!
//! 1. The lattice mean field is restricted Hartree–Fock ([`crate::lattice`]),
//!    converged once; its Fock matrix `F⁰` is then kept, and the determinant
//!    the bath is read from is the ground state of `F⁰ + u`, with the
//!    **correlation potential** `u` — a symmetric `n × n` matrix — repeated on
//!    every cell. `u = 0` at the start, so the first determinant is the
//!    Hartree–Fock one.
//! 2. The bath orbitals are the Schmidt decomposition of that determinant
//!    between the cell and the rest of the cluster, by the crate's one
//!    construction (the same routine [`crate::dmet`] uses).
//! 3. The embedding Hamiltonian has a **non-interacting bath**: the
//!    two-electron integrals with all four indices on the fragment are kept
//!    as they are, and every other integral acts through the mean field of
//!    the determinant,
//!
//!    ```text
//!    h̃ = Wᵀ (t + G[D] + u_env) W − G_frag[D_frag] ,   (pq|rs) on the fragment only,
//!    ```
//!
//!    with `W` the fragment and bath orbitals, `u_env` the correlation
//!    potential on every cell but the fragment's, and `G_frag` the mean field
//!    of the fragment's own integrals, removed because they act explicitly.
//!    This is the lattice formulation of the original paper and the one its
//!    Hubbard results were obtained in. It is chosen over the interacting
//!    bath of the molecular module for a reason of substance: with it the
//!    correlation potential is the *only* way the environment learns about
//!    correlation, which is what makes the self-consistency the method, and
//!    the fragment energy needs two-particle densities on the fragment
//!    alone.
//! 4. The cluster is solved by the crate's solvers through the molecular
//!    module's own routine, and a global chemical potential on the fragment
//!    orbitals is fitted — by the same bracketing and regula falsi — until
//!    the fragment holds the cell's electrons.
//! 5. The correlation potential is refitted: `u` minimises
//!
//!    ```text
//!    Σ_{pq ∈ S} [ (Wᵀ D(u) W)_pq − ½ γ_pq ]² ,
//!    ```
//!
//!    with `D(u)` the per-spin density of the lattice ground state of
//!    `F⁰ + u`, `γ` the solver's spin-summed density, `W` held fixed, and `S`
//!    all pairs of cluster orbitals ([`Fit::FragmentAndBath`], the original
//!    choice) or of fragment orbitals ([`Fit::Fragment`]). The minimiser is
//!    Levenberg–Marquardt with central-difference derivatives from the
//!    current `u` (`crate::fit`); a uniform shift of `u` changes nothing at
//!    fixed filling, so `u` is kept traceless.
//! 6. Steps 1–5 repeat until `u` changes by less than
//!    [`Settings::potential_convergence`]. A loop that stops at
//!    [`Settings::max_iterations`] returns its history with
//!    `converged = false`; nothing is extrapolated.
//!
//! # The energy
//!
//! The democratic fragment energy of the molecular module, which for this
//! Hamiltonian reads
//!
//! ```text
//! E_cell = Σ_{p∈F} [ Σ_q (t + ½ G_out)_pq γ_pq + ½ Σ_{qrs∈F} (pq|rs) Γ_pqrs ] ,
//! ```
//!
//! `G_out = G − G_frag` being the mean field of the integrals that leave the
//! fragment (inter-site terms; zero for a Hubbard model). The chemical
//! potential and the correlation potential enter the solve and not the
//! energy. A hopping between the fragment and its bath is counted once, the
//! other half being the neighbouring fragment's; eq. (6) of the paper writes
//! both orders for its single site, `v⟨a†b + b†a⟩`, which read literally is
//! twice the band energy without interaction, and its plotted energies
//! follow the single count.
//!
//! # What is exact
//!
//! * Without interaction the cluster's ground state is the lattice
//!   determinant, the fit finds nothing to change and the energy is the
//!   band energy, for any fragment.
//! * With the mean-field solver the cluster's Hartree–Fock determinant is the
//!   lattice one: the energy is the lattice Hartree–Fock energy and `u = 0`.
//! * A cluster of one cell is its own fragment; there is no bath and the
//!   energy is the exact ground-state energy in the closed-shell sector.
//!
//! Each is reported as a zero embedding term with `Bound`; anything else
//! carries no embedding term from one run, and [`size_term`] makes one from
//! two fragment sizes.
//!
//! # What is reproduced, and how far that is from exact
//!
//! The half-filled Hubbard chain of the paper that introduced the method
//! (G. Knizia and G. K.-L. Chan, Phys. Rev. Lett. 109, 186404 (2012),
//! arXiv:1204.5783v2, Figs. 1(a) and 2), on its lattice of 480 sites closed
//! antiperiodically: the one- and two-site energies per site at
//! `U = 1, 4, 8` agree with the curves read from the vector figure to the
//! `2e-5` it can be read to, and the double occupancies at `U = 1, 2, 4, 8`
//! to `2e-6`. One-site fragments have a closed form, which the paper's curve
//! and this module both follow.
//!
//! Reproducing the paper is not being close to the exact energy. Against the
//! Bethe ansatz the two-site energy is within 0.2 % up to `U = 2` and then
//! 3.9 % too high at `U = 4` and 11 % at `U = 8`, in the paper's figure as
//! here; its four-site fragments reach 2.3 % and 4.5 %. That distance
//! belongs to this formulation at this fragment size. What was tried and
//! what each choice does to the numbers — the energy expression, the
//! potential left on the fragment, the elements fitted, the starting
//! potential, the lattice and its boundary, an interacting bath — is in
//! `examples/hubbard_dmet_diagnosis.rs`, by a second implementation that
//! shares only the cluster solver with this one.
//!
//! # What is not here
//!
//! Inter-site interactions between cells are mean-field (they are exact
//! within a merged cell). Only the exact and the mean-field solver are
//! accepted: the coupled-cluster solver has no density and so no democratic
//! lattice energy. An interacting bath, spin- and symmetry-broken
//! references, finite temperature and bath truncation are not implemented.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{self, ConfidenceBasis, TermKind};
use qemicore_common::{QError, Result};
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::Sector;
use qemicore_corr::cc::CcsdSettings;
use qemicore_tensor::complex::Complex;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;

use crate::dmet::{self, Cluster, DmetSettings, Solved};
use crate::fit::{self, Controls};
use crate::lattice::{
    self, Basis, Determinant, ErrorTerm, Hopping, Lattice, invalid, mean_field_potential,
    open_shell, phase,
};
use crate::linear::{self, mebibytes};
use crate::pipeline::QuantumRegion;
use crate::scf::{self, ScfSettings};
use crate::solve::{self, Solver};

/// Central-difference step of the correlation-potential fit, in the model's
/// energy unit.
pub const FIT_DIFFERENCE: f64 = 1e-5;

/// Jacobians one correlation-potential fit may take.
pub const FIT_STEPS: u32 = 100;

/// Largest parameter change at which one correlation-potential fit stops.
pub const FIT_STEP_TOLERANCE: f64 = 1e-10;

/// Which density elements the correlation potential is fitted to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fit {
    /// Every pair of cluster orbitals: the original choice. The solver's
    /// density is not idempotent, so the residual does not vanish and is
    /// reported.
    FragmentAndBath,
    /// Pairs of fragment orbitals only.
    Fragment,
}

/// Settings of a lattice DMET calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The cluster solver: [`Solver::Casci`] or [`Solver::MeanField`].
    pub solver: Solver,
    /// `false` stops after the first cluster solve, at `u = 0`: one-shot
    /// DMET of the Hartree–Fock determinant.
    pub self_consistent: bool,
    /// Which density elements `u` is fitted to.
    pub fit: Fit,
    /// Largest change of an element of `u` between iterations at
    /// convergence.
    pub potential_convergence: f64,
    /// Cluster solves allowed.
    pub max_iterations: u32,
    /// Fraction of the fitted change of `u` taken at each iteration, in
    /// `(0, 1]`.
    pub damping: f64,
    /// Singular values at or below this give no bath orbital.
    pub bath_threshold: f64,
    /// Largest accepted error of the fragment's electron count.
    pub electron_tolerance: f64,
    /// Refinement steps of the chemical potential after it is bracketed.
    pub max_potential_steps: u32,
    /// Convergence of the cluster Hartree–Fock of the mean-field solver.
    pub scf: ScfSettings,
    /// Convergence of the lattice Hartree–Fock.
    pub mean_field: lattice::Settings,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            solver: Solver::Casci,
            self_consistent: true,
            fit: Fit::FragmentAndBath,
            potential_convergence: 1e-6,
            max_iterations: 60,
            damping: 1.0,
            bath_threshold: 1e-6,
            electron_tolerance: 1e-8,
            max_potential_steps: 60,
            scf: ScfSettings::default(),
            mean_field: lattice::Settings::default(),
        }
    }
}

/// One cluster solve of the self-consistency.
#[derive(Debug, Clone, PartialEq)]
pub struct Iteration {
    /// Energy per cell from this solve.
    pub energy_per_cell: f64,
    /// The fitted chemical potential.
    pub chemical_potential: f64,
    /// Fragment electrons minus the cell's.
    pub electron_error: f64,
    /// Gap of the lattice determinant the bath was read from.
    pub gap: f64,
    /// `(Σ r²)^½` of the fit that followed; `None` when no fit was made.
    pub fit_residual: Option<f64>,
    /// Largest change of an element of `u` that fit asked for.
    pub potential_change: Option<f64>,
}

/// The cluster Hamiltonian of the last iteration.
#[derive(Debug, Clone)]
pub struct ClusterHamiltonian {
    /// `h̃` with the chemical potential subtracted on the fragment orbitals.
    pub one_body: Matrix<f64>,
    /// `(pq|rs)` over the cluster, flat; zero unless all four indices are
    /// fragment orbitals.
    pub two_body: Vec<f64>,
    /// The cluster orbitals over the cluster's site orbitals (cell by cell,
    /// the last axis fastest, orbital by orbital): fragment first, then bath.
    pub orbitals: Matrix<f64>,
    /// Fragment orbitals: the first columns.
    pub fragment_orbitals: usize,
    /// Electron pairs in the cluster.
    pub pairs: usize,
    /// Electron pairs of the lattice determinant outside it.
    pub core_pairs: usize,
    /// The lattice determinant's per-spin density in the cluster.
    pub mean_field_density: Matrix<f64>,
}

/// What a lattice DMET calculation produced.
#[derive(Debug, Clone)]
pub struct DmetResult {
    /// Energy per cell.
    pub energy_per_cell: f64,
    /// Energy per orbital of the cell: per site for a one-band model.
    pub energy_per_orbital: f64,
    /// The lattice Hartree–Fock energy per cell.
    pub mean_field_energy_per_cell: f64,
    /// The correlation potential `u`, traceless.
    pub correlation_potential: Matrix<f64>,
    /// The global chemical potential fitted on the fragment orbitals.
    pub chemical_potential: f64,
    /// The middle of the gap of the lattice ground state of `F⁰ + u`.
    pub fermi_level: f64,
    /// Fragment electrons minus the cell's, at that potential.
    pub electron_error: f64,
    /// The solver's spin-summed density over the cluster.
    pub density: Matrix<f64>,
    /// `⟨n↑ n↓⟩` on every fragment orbital.
    pub double_occupancy: Vec<f64>,
    /// Singular values that gave bath orbitals, descending.
    pub singular_values: Vec<f64>,
    /// Singular values at or below the threshold.
    pub dropped_singular_values: Vec<f64>,
    /// Whether `u` stopped changing within the iteration limit. Always true
    /// for a one-shot calculation.
    pub converged: bool,
    /// Every cluster solve, in order.
    pub history: Vec<Iteration>,
    /// The cluster Hamiltonian of the last solve.
    pub cluster: ClusterHamiltonian,
    /// The solver used.
    pub solver: Solver,
    /// Typed terms: the fit residual, the dropped bath weight, and the
    /// fragment-size term with no number.
    pub errors: Vec<ErrorTerm>,
    /// The embedding error where a theorem fixes it at zero; `None`
    /// otherwise.
    pub embedding_error: Option<error_term::ErrorTerm>,
    /// Terms the model arrived with, unchanged.
    pub inherited: Vec<ErrorTerm>,
}

impl DmetResult {
    /// The result, or the refusal a loop that did not converge is owed where
    /// a number is about to be used.
    ///
    /// # Errors
    /// [`QError::ScfNoConvergence`] with the last change of `u`.
    pub fn require_converged(&self) -> Result<&Self> {
        if self.converged {
            return Ok(self);
        }
        Err(QError::ScfNoConvergence {
            iterations: u32::try_from(self.history.len()).unwrap_or(u32::MAX),
            residual: self
                .history
                .last()
                .and_then(|step| step.potential_change)
                .unwrap_or(f64::NAN),
            threshold: f64::NAN,
            stage: "embed/periodic_dmet".into(),
        })
    }

    /// The cluster as the object the quantum stack consumes.
    ///
    /// The region's ground-state energy is the cluster's, not the lattice's:
    /// the energy per cell is the democratic contraction in the module docs
    /// of the region's one- and two-particle densities, which a quantum
    /// solver has to return. `classical_energy` and `core_energy` are zero.
    ///
    /// # Errors
    /// [`QError::ScfNoConvergence`] or [`QError::Numeric`] when the cluster's
    /// own Hartree–Fock, whose energy the region carries, does not converge.
    pub fn region(&self, ctx: &Ctx, settings: ScfSettings) -> Result<QuantumRegion> {
        let cluster = &self.cluster;
        let mean_field = scf::solve(
            ctx,
            "embed/periodic_dmet/region-scf",
            &cluster.one_body,
            cluster.pairs,
            Some(&cluster.mean_field_density),
            settings,
            &mut |density| scf::hartree_fock_term(ctx, &cluster.two_body, density),
        )?;
        Ok(QuantumRegion {
            hamiltonian: ActiveHamiltonian {
                one_body: cluster.one_body.clone(),
                two_body: cluster.two_body.clone(),
                core_energy: 0.0,
            },
            orbitals: cluster.orbitals.clone(),
            alpha: cluster.pairs,
            beta: cluster.pairs,
            frozen_orbitals: cluster.core_pairs,
            classical_energy: 0.0,
            mean_field_energy: mean_field.energy,
            window: None,
        })
    }
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "embed/periodic_dmet".into(),
        message,
    }
}

/// Storage a lattice DMET calculation is admitted for, in bytes: six dense
/// matrices over the cluster's `size` orbitals, and for a cell of `n`
/// orbitals a cluster of `2n`: three `(2n)⁴` arrays and the Bloch transforms
/// of its orbitals. Rounded up to a mebibyte; the solver admits its own
/// workspace on top.
///
/// # Errors
/// [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(size: usize, cell_orbitals: usize) -> Result<u64> {
    let count = || -> Option<u128> {
        let cluster = (cell_orbitals as u128).checked_mul(2)?;
        let square = cluster.checked_mul(cluster)?;
        linear::squares(6, size)?
            .checked_add(square.checked_mul(square)?.checked_mul(3)?)?
            .checked_add((size as u128).checked_mul(cluster)?.checked_mul(4)?)
    };
    mebibytes(count())
}

fn check_settings(settings: &Settings) -> Result<()> {
    match settings.solver {
        Solver::Casci | Solver::MeanField => {}
        other => {
            return Err(QError::Unsupported {
                what: format!("{} as a lattice DMET cluster solver", other.name()),
                hint: Some(
                    "the lattice energy is a democratic contraction of the cluster's one- and \
                     two-particle densities, which only the exact and the mean-field solver \
                     provide here"
                        .into(),
                ),
            });
        }
    }
    dmet::check_bath_threshold(settings.bath_threshold)?;
    if !(settings.potential_convergence.is_finite() && settings.potential_convergence > 0.0)
        || settings.max_iterations == 0
        || !(settings.damping > 0.0 && settings.damping <= 1.0)
        || !(settings.electron_tolerance.is_finite() && settings.electron_tolerance > 0.0)
        || settings.max_potential_steps == 0
    {
        return Err(invalid(
            "embed.periodic_dmet.settings",
            "the potential convergence and the electron tolerance must be positive and finite, \
             the damping in (0, 1], and at least one iteration and one potential step allowed"
                .into(),
        ));
    }
    settings.scf.validate()
}

/// The dense per-spin density of a determinant over the cluster's site
/// orbitals.
fn real_space_density(lattice: &Lattice, determinant: &Determinant) -> Result<Matrix<f64>> {
    let n = lattice.orbitals;
    let cells = lattice.cell_count();
    let mut blocks = Vec::with_capacity(cells);
    for cell in 0..cells {
        let c = lattice.coordinates(cell);
        let r = c.map(|x| i32::try_from(x).unwrap_or(i32::MAX));
        blocks.push(determinant.block(r)?);
    }
    let mut density = Matrix::zeros(cells * n, cells * n);
    for from in 0..cells {
        let a = lattice.coordinates(from);
        for to in 0..cells {
            let b = lattice.coordinates(to);
            let mut index = 0;
            let mut sign = 1.0;
            for d in 0..3 {
                let difference = if b[d] >= a[d] {
                    b[d] - a[d]
                } else {
                    if lattice.boundary[d] == lattice::Boundary::Antiperiodic {
                        sign = -sign;
                    }
                    b[d] + lattice.cells[d] - a[d]
                };
                index = index * lattice.cells[d] + difference;
            }
            for i in 0..n {
                for j in 0..n {
                    density.set(from * n + i, to * n + j, sign * blocks[index][i * n + j]);
                }
            }
        }
    }
    Ok(linear::symmetrized(&density))
}

/// The cluster orbitals in the Bloch basis: for every k the `n × m` table
/// `w_ia(k) = Σ_c W_{(c,i),a} exp(−2πi k·R_c)`, row-major.
fn bloch_orbitals(lattice: &Lattice, orbitals: &Matrix<f64>) -> Vec<Vec<Complex>> {
    let n = lattice.orbitals;
    let m = orbitals.cols();
    let cells = lattice.cell_count();
    lattice
        .kpoints()
        .iter()
        .map(|k| {
            let mut table = vec![Complex::ZERO; n * m];
            for cell in 0..cells {
                let c = lattice.coordinates(cell);
                let r = c.map(|x| i32::try_from(x).unwrap_or(i32::MAX));
                let factor = phase(*k, r).conj();
                for i in 0..n {
                    for a in 0..m {
                        table[i * m + a] += factor.scale(orbitals.get(cell * n + i, a));
                    }
                }
            }
            table
        })
        .collect()
}

/// `Wᵀ X W` for a translation-invariant operator given at every k:
/// `(1/N) Σ_k w(k)† X(k) w(k)`.
fn projected(
    transforms: &[Vec<Complex>],
    operator: &[Matrix<Complex>],
    n: usize,
    m: usize,
) -> Result<Matrix<f64>> {
    let mut out = Matrix::zeros(m, m);
    let mut imaginary = 0.0_f64;
    let weight = 1.0 / transforms.len().max(1) as f64;
    let mut half = vec![Complex::ZERO; n * m];
    let mut total = vec![Complex::ZERO; m * m];
    for (w, x) in transforms.iter().zip(operator) {
        for i in 0..n {
            for b in 0..m {
                let mut acc = Complex::ZERO;
                for j in 0..n {
                    acc += x.get(i, j) * w[j * m + b];
                }
                half[i * m + b] = acc;
            }
        }
        for a in 0..m {
            for b in 0..m {
                let mut acc = Complex::ZERO;
                for i in 0..n {
                    acc += w[i * m + a].conj() * half[i * m + b];
                }
                total[a * m + b] += acc;
            }
        }
    }
    for a in 0..m {
        for b in 0..m {
            out.set(a, b, total[a * m + b].re * weight);
            imaginary = imaginary.max((total[a * m + b].im * weight).abs());
        }
    }
    if imaginary > 1e-9 {
        return Err(numeric(format!(
            "a projected operator has an imaginary part of {imaginary:.3e}"
        )));
    }
    Ok(linear::symmetrized(&out))
}

/// The symmetric matrix whose upper triangle is `parameters`, row by row.
fn unpacked(parameters: &[f64], n: usize) -> Matrix<f64> {
    let mut u = Matrix::zeros(n, n);
    let mut slot = 0;
    for a in 0..n {
        for b in a..n {
            u.set(a, b, parameters[slot]);
            u.set(b, a, parameters[slot]);
            slot += 1;
        }
    }
    u
}

fn packed(u: &Matrix<f64>) -> Vec<f64> {
    let n = u.rows();
    let mut out = Vec::with_capacity(n * (n + 1) / 2);
    for a in 0..n {
        for b in a..n {
            out.push(u.get(a, b));
        }
    }
    out
}

/// Everything one iteration builds before its cluster is solved.
struct Embedded {
    cluster: Cluster,
    transforms: Vec<Vec<Complex>>,
    gap: f64,
    fermi_level: f64,
}

/// Steps 1–3 of the module docs for one correlation potential.
fn embed(
    ctx: &Ctx,
    lattice: &Lattice,
    fock: &[Hopping],
    u: &Matrix<f64>,
    pairs: usize,
    settings: &Settings,
) -> Result<Embedded> {
    let n = lattice.orbitals;
    let determinant = lattice::determinant(ctx, lattice, fock, Some(u), pairs)?
        .ok_or_else(|| open_shell(lattice, "the mean field with the correlation potential"))?;
    let density = real_space_density(lattice, &determinant)?;
    let inside: Vec<usize> = (0..n).collect();
    let bath = dmet::schmidt(ctx, &density, &inside, pairs, 0, settings.bath_threshold)?;
    let m = bath.orbitals.cols();
    let transforms = bloch_orbitals(lattice, &bath.orbitals);
    let at_k = |blocks: &[Hopping], shift: Option<&Matrix<f64>>| -> Vec<Matrix<Complex>> {
        determinant
            .kpoints
            .iter()
            .map(|k| lattice.bloch(blocks, shift, *k))
            .collect()
    };
    let h_bare = projected(&transforms, &at_k(&lattice.hoppings, None), n, m)?;
    let potential = mean_field_potential(lattice, &determinant)?;
    let dressed = lattice::added(&lattice.hoppings, &potential);
    let mut h_embed = projected(&transforms, &at_k(&dressed, Some(u)), n, m)?;
    // On the fragment the correlation potential does not act, and the
    // fragment's own integrals act explicitly instead of through their mean
    // field.
    let local = determinant.block([0, 0, 0])?;
    let own = lattice::local_potential(lattice, &local);
    for p in 0..n {
        for q in 0..n {
            h_embed.set(p, q, h_embed.get(p, q) - u.get(p, q) - own[p * n + q]);
        }
    }
    let h_embed = linear::symmetrized(&h_embed);
    let integrals = lattice.local_integrals();
    let mut eri = vec![0.0; m * m * m * m];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    eri[((p * m + q) * m + r) * m + s] = integrals[((p * n + q) * n + r) * n + s];
                }
            }
        }
    }
    if settings.solver == Solver::Casci {
        solve::determinant_ceiling(
            m,
            Sector {
                alpha: bath.pairs,
                beta: bath.pairs,
            },
        )?;
    }
    let gap = determinant.lowest_empty - determinant.highest_occupied;
    let fermi_level = if gap.is_finite() {
        0.5 * (determinant.lowest_empty + determinant.highest_occupied)
    } else if determinant.highest_occupied.is_finite() {
        determinant.highest_occupied
    } else {
        determinant.lowest_empty
    };
    Ok(Embedded {
        cluster: Cluster {
            fragment_orbitals: n,
            local: bath.orbitals.clone(),
            coefficients: bath.orbitals,
            pairs: bath.pairs,
            core_pairs: pairs - bath.pairs,
            h_bare,
            h_embed,
            eri,
            core_energy: 0.0,
            density: bath.density,
            singular_values: bath.singular_values,
            dropped: bath.dropped,
            truncated: Vec::new(),
            discarded_weight: 0.0,
        },
        transforms,
        gap,
        fermi_level,
    })
}

/// Step 5: the correlation potential that best reproduces `target` (the
/// solver's per-spin density over the cluster), starting from `u`.
fn refit(
    ctx: &Ctx,
    lattice: &Lattice,
    fock: &[Hopping],
    embedded: &Embedded,
    target: &Matrix<f64>,
    u: &Matrix<f64>,
    pairs: usize,
    which: Fit,
) -> Result<(Matrix<f64>, f64, bool)> {
    let n = lattice.orbitals;
    let m = embedded.cluster.orbitals();
    let span = match which {
        Fit::FragmentAndBath => m,
        Fit::Fragment => n,
    };
    let mut residual = |parameters: &[f64]| -> Result<Option<Vec<f64>>> {
        let trial = unpacked(parameters, n);
        let Some(determinant) = lattice::determinant(ctx, lattice, fock, Some(&trial), pairs)?
        else {
            return Ok(None);
        };
        let density = projected(&embedded.transforms, &determinant.density, n, m)?;
        let mut r = Vec::with_capacity(span * (span + 1) / 2);
        for a in 0..span {
            for b in a..span {
                let weight = if a == b {
                    1.0
                } else {
                    std::f64::consts::SQRT_2
                };
                r.push(weight * (density.get(a, b) - target.get(a, b)));
            }
        }
        Ok(Some(r))
    };
    let fitted = fit::minimise(
        ctx,
        &packed(u),
        Controls {
            max_steps: FIT_STEPS,
            step_tolerance: FIT_STEP_TOLERANCE,
            difference: FIT_DIFFERENCE,
        },
        &mut residual,
    )?;
    let mut next = unpacked(&fitted.parameters, n);
    let mut trace = 0.0;
    for p in 0..n {
        trace += next.get(p, p);
    }
    for p in 0..n {
        next.set(p, p, next.get(p, p) - trace / n as f64);
    }
    Ok((next, fitted.cost.sqrt(), fitted.converged))
}

/// The cluster at chemical potential `mu`, and the fitted `mu`.
fn solve_cluster(
    ctx: &Ctx,
    cluster: &Cluster,
    target: f64,
    settings: &Settings,
) -> Result<(f64, f64, Solved)> {
    let inner = DmetSettings {
        solver: settings.solver,
        bath_threshold: settings.bath_threshold,
        electron_tolerance: settings.electron_tolerance,
        max_potential_steps: settings.max_potential_steps,
        bath_truncation: 0.0,
        scf: settings.scf,
        ccsd: CcsdSettings::default(),
    };
    let mut evaluate = |mu: f64| -> Result<(f64, Vec<Solved>)> {
        let solved = dmet::solve_cluster(ctx, cluster, mu, &inner)?;
        Ok((solved.electrons - target, vec![solved]))
    };
    let (mut error, mut solved) = evaluate(0.0)?;
    let mut mu = 0.0;
    if settings.solver == Solver::Casci && error.abs() > settings.electron_tolerance {
        (mu, error, solved) = dmet::fit_potential(error, solved, &inner, &mut evaluate)?;
    }
    let solved = solved.pop().ok_or_else(|| QError::Internal {
        location: "embed/periodic_dmet".into(),
        message: "a cluster evaluation returned no solution".into(),
    })?;
    Ok((mu, error, solved))
}

/// The typed terms of a result.
fn terms(
    fit_residual: Option<f64>,
    fit_converged: bool,
    which: Fit,
    dropped: &[f64],
    exact: Option<&str>,
) -> Vec<ErrorTerm> {
    let mut out = Vec::new();
    out.push(match fit_residual {
        Some(value) => ErrorTerm {
            name: "correlation_potential.fit_residual",
            value: Some(value),
            unit: "electrons",
            basis: Basis::Measured,
            detail: format!(
                "root sum of squares of the per-spin density mismatch over {} at the last fit{}; \
                 it does not vanish because the solver's density is not idempotent",
                match which {
                    Fit::FragmentAndBath => "all pairs of cluster orbitals",
                    Fit::Fragment => "pairs of fragment orbitals",
                },
                if fit_converged {
                    ""
                } else {
                    " (the fit itself stopped at its step limit)"
                }
            ),
        },
        None => ErrorTerm {
            name: "correlation_potential.fit_residual",
            value: None,
            unit: "electrons",
            basis: Basis::Heuristic,
            detail: "no correlation potential was fitted: one-shot calculation at u = 0".into(),
        },
    });
    out.push(ErrorTerm {
        name: "bath.dropped_singular_value",
        value: Some(dropped.iter().fold(0.0_f64, |m, s| m.max(*s))),
        unit: "1",
        basis: Basis::Measured,
        detail: format!(
            "largest singular value of the fragment-environment density block that got no bath \
             orbital ({} dropped)",
            dropped.len()
        ),
    });
    out.push(match exact {
        Some(reason) => ErrorTerm {
            name: "embedding.fragment_size",
            value: Some(0.0),
            unit: "energy per cell",
            basis: Basis::Bound,
            detail: reason.into(),
        },
        None => ErrorTerm {
            name: "embedding.fragment_size",
            value: None,
            unit: "energy per cell",
            basis: Basis::Heuristic,
            detail: "one fragment size measures nothing about its own boundary; run a larger \
                     fragment and take `size_term` of the two"
                .into(),
        },
    });
    out
}

/// The fragment-size term from two calculations of one model with different
/// fragments: the change of the energy per orbital between them. A measured
/// difference, not a bound — a sequence can plateau before it converges.
#[must_use]
pub fn size_term(smaller: &DmetResult, larger: &DmetResult) -> ErrorTerm {
    ErrorTerm {
        name: "embedding.fragment_size",
        value: Some((larger.energy_per_orbital - smaller.energy_per_orbital).abs()),
        unit: "energy per orbital",
        basis: Basis::Measured,
        detail: format!(
            "energy per orbital with fragments of {} and {} orbitals: {:.10} and {:.10}; a \
             measured change, not a bound",
            smaller.cluster.fragment_orbitals,
            larger.cluster.fragment_orbitals,
            smaller.energy_per_orbital,
            larger.energy_per_orbital
        ),
    }
}

/// Self-consistent DMET of `lattice` with its cell as the fragment.
///
/// # Errors
/// Everything [`Lattice::validate`] and [`crate::lattice::run`] refuse — an
/// electron count that is not an even whole number and an open shell among
/// them; [`QError::Unsupported`] for a solver other than the exact and the
/// mean-field one, for a cluster above the exact solver's ceiling, and for a
/// correlation potential that closes the lattice gap;
/// [`QError::InvalidInput`] for settings out of range; [`QError::Numeric`]
/// for a cluster that is not a determinant, a chemical potential that cannot
/// be bracketed or does not converge, and solver failures;
/// [`QError::ScfNoConvergence`] from the lattice or a cluster Hartree–Fock;
/// [`QError::MemoryExceeded`] and [`QError::Cancelled`]. A self-consistency
/// that reaches its iteration limit is **not** an error: the result is
/// returned with `converged = false` and its history.
#[allow(
    clippy::too_many_lines,
    reason = "the self-consistency and the assembly of its result, read top to bottom"
)]
pub fn run(ctx: &Ctx, lattice: &Lattice, settings: Settings) -> Result<DmetResult> {
    let ctx = ctx.child("embed/periodic_dmet");
    ctx.check_cancelled()?;
    lattice.validate()?;
    check_settings(&settings)?;
    let n = lattice.orbitals;
    let _workspace = Reservation::new(&ctx, workspace_bytes(lattice.size(), n)?)?;
    let pairs = lattice.pairs()?;
    let mean = lattice::run(&ctx, lattice, settings.mean_field)?;

    let mut u = Matrix::zeros(n, n);
    let mut history = Vec::new();
    let mut converged = !settings.self_consistent;
    let mut last = None;
    let mut last_fit = None;
    let mut pending: Option<Matrix<f64>> = None;
    for _ in 0..settings.max_iterations {
        ctx.check_cancelled()?;
        if let Some(next) = pending.take() {
            u = next;
        }
        let embedded = embed(&ctx, lattice, &mean.fock, &u, pairs, &settings)?;
        let (mu, electron_error, solved) = solve_cluster(
            &ctx,
            &embedded.cluster,
            lattice.electrons_per_cell,
            &settings,
        )?;
        if !solved.energy.is_finite() {
            return Err(numeric("the DMET energy is not finite".into()));
        }
        let mut step = Iteration {
            energy_per_cell: solved.energy,
            chemical_potential: mu,
            electron_error,
            gap: embedded.gap,
            fit_residual: None,
            potential_change: None,
        };
        let mut finished = !settings.self_consistent;
        let mut next = None;
        if settings.self_consistent {
            let mut target = solved.one_particle.clone();
            for a in 0..target.rows() {
                for b in 0..target.cols() {
                    target.set(a, b, 0.5 * target.get(a, b));
                }
            }
            let (fitted, residual, fit_converged) = refit(
                &ctx,
                lattice,
                &mean.fock,
                &embedded,
                &target,
                &u,
                pairs,
                settings.fit,
            )?;
            let change = fitted.axpy(-1.0, &u)?.max_abs();
            step.fit_residual = Some(residual);
            step.potential_change = Some(change);
            last_fit = Some((residual, fit_converged));
            if change < settings.potential_convergence {
                finished = true;
                converged = true;
            } else {
                next = Some(u.axpy(settings.damping, &fitted.axpy(-1.0, &u)?)?);
            }
        }
        history.push(step);
        last = Some((embedded, mu, electron_error, solved));
        if finished {
            break;
        }
        pending = next;
    }
    let (embedded, mu, electron_error, solved) = last.ok_or_else(|| QError::Internal {
        location: "embed/periodic_dmet".into(),
        message: "no cluster was solved".into(),
    })?;

    let interacting = lattice
        .interaction
        .density
        .iter()
        .chain(&lattice.interaction.exchange)
        .chain(lattice.interaction.intersite.iter().flat_map(|t| &t.values))
        .any(|v| *v != 0.0);
    let exact = if settings.solver == Solver::MeanField {
        Some("the embedding is exact for the mean-field solver")
    } else if lattice.cell_count() == 1 {
        Some("the fragment is the whole cluster: the embedding is the identity")
    } else if !interacting {
        Some("no interaction: the cluster's ground state is the lattice determinant")
    } else {
        None
    };
    let cluster = embedded.cluster;
    let mut one_body = cluster.h_embed.clone();
    for p in 0..n {
        one_body.set(p, p, one_body.get(p, p) - mu);
    }
    ctx.check_cancelled()?;
    Ok(DmetResult {
        energy_per_cell: solved.energy,
        energy_per_orbital: solved.energy / n as f64,
        mean_field_energy_per_cell: mean.energy_per_cell,
        correlation_potential: u,
        chemical_potential: mu,
        fermi_level: embedded.fermi_level,
        electron_error,
        density: solved.one_particle,
        double_occupancy: solved.double_occupancy,
        singular_values: cluster.singular_values.clone(),
        dropped_singular_values: cluster.dropped.clone(),
        converged,
        history,
        errors: terms(
            last_fit.map(|(residual, _)| residual),
            last_fit.is_none_or(|(_, fit_converged)| fit_converged),
            settings.fit,
            &cluster.dropped,
            exact,
        ),
        embedding_error: exact.map(|source| {
            let mut term =
                error_term::ErrorTerm::symmetric(TermKind::Embedding, 0.0, ConfidenceBasis::Bound);
            term.source = Some(source.into());
            term
        }),
        inherited: lattice.inherited.clone(),
        cluster: ClusterHamiltonian {
            one_body,
            two_body: cluster.eri,
            fragment_orbitals: n,
            pairs: cluster.pairs,
            core_pairs: cluster.core_pairs,
            mean_field_density: cluster.density,
            orbitals: cluster.coefficients,
        },
        solver: settings.solver,
    })
}
