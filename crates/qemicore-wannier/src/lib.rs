//! Downfolding for solids: from the band structure of a
//! plane-wave ground state to a tight-binding model in a Wannier basis, with
//! its bare Coulomb interactions and with what the reduction lost.
//!
//! # Pipeline
//!
//! ```text
//! scf::Ground (qemicore-pw)
//!    │  bloch::run          states on a full Γ-centred mesh at fixed potential
//!    ▼
//! Bloch ── overlaps::run ──▶ b vectors and weights, M^{(k,b)}, A^{(k)}
//!    │        │
//!    │        ├─ isolated bands ───────────────▶ mlwf::run
//!    │        └─ entangled: disentangle::run ──▶ mlwf::run
//!    ▼                                              │ gauge V(k), centres, spreads
//! interpolate::run   H(R) on the Wigner–Seitz supercell, bands at any k
//! interactions::run  bare U, U', J and inter-site V from Wannier densities
//! polarisation::run  static independent-particle polarisation P(q) in plane waves
//! velocity::run      velocity matrix elements, nonlocal commutator included
//! head::run          the limit q → 0 of the head and wings of P by k·p
//! crpa::run          the same U, U', J, V statically screened by constrained
//!                    RPA, the Q = 0 term by the limit q → 0, with their
//!                    convergence in bands and cutoff
//! *::run_with        interactions and crpa with the slab-truncated Coulomb
//!                    interaction of an isolated sheet (Coulomb::Slab)
//! frequency::run     the same at imaginary frequencies, U(iω), with its
//!                    static limit, reality and approach to the bare value
//! spectral::run      the same at complex frequencies with nothing assumed of
//!                    the states: U(ω) on the real axis with a broadening,
//!                    U(iω) without time-reversal symmetry, and the Q = 0
//!                    term of a metal from its Drude limit
//! model::run         the model with its typed error terms and its
//!                    Hubbard-class reduction
//! gw::run            one-shot G₀W₀ quasiparticle energies of an insulator on
//!                    the same mesh, polarisation and limit q → 0 (research
//!                    track)
//! bse::run           static-screening Bethe–Salpeter excitons at q = 0 and
//!                    the absorption ε₂(ω) on those quasiparticle energies
//!                    (research track)
//! ```
//!
//! [`bloch::Bloch::new`] takes states from anywhere else — a model, another
//! engine — so nothing after the first step depends on the plane-wave engine.
//!
//! # Classical solvers of the Hubbard-class model
//!
//! The reduced model is solved classically here, as the baseline a quantum
//! resource estimate for it is read against (no quantum claim is made):
//!
//! ```text
//! hubbard::Cluster   a finite Hubbard cluster: bonds, U, sublattices
//! ed::run            exact diagonalisation in a sector (Lanczos, deflation)
//! kanamori::run      the same for several orbitals per site with U, U′, J
//!                    (full Kanamori form or density–density)
//! afqmc::run         constrained-path AFQMC, Hirsch spin decomposition,
//!                    regularised guiding function, reblocked error bar
//! active_ed::run     ED of an Anderson impurity with ≤ 15 bath sites: the
//!                    solver of both DMFT loops and the registry default
//! active_ed::solve   ED of any active space: states, 1-RDM, G(z)
//! dmft::run          single-site DMFT on the Bethe lattice, a sampled band
//!                    (dmft::Lattice::from_tight_binding) or a cluster's DOS;
//!                    dmft::run_with with any impurity solver
//! crossover::run     ED, AFQMC and DMFT side by side on one cluster
//! ```
//!
//! # The solver seam
//!
//! Every solver step of the materials pipeline goes through
//! [`solver::Solver`] (an active-space or impurity Hamiltonian in, its states
//! with the solver's error terms and identity out) or the narrower
//! [`solver::ImpuritySolver`] both DMFT loops call, with exact
//! diagonalisation ([`active_ed::ExactDiagonalisation`]) as the classical
//! default (of [`dmft::run`] too) and a [`solver::Registry`] that picks a
//! solver per step from the crossover verdict.
//! Quantum solvers implement the trait from above this crate.
//!
//! DMRG is not among them: the native DMRG is in `qemicore_stateprep`, above
//! this crate in the layering.
//!
//! # Conventions
//!
//! Hartree atomic units: energies in Hartree, lengths in Bohr, spreads in
//! Bohr². k points are reciprocal fractional coordinates; a mesh of
//! `N₁ × N₂ × N₃` holds `k = (i/N₁, j/N₂, l/N₃)` at index `(i N₂ + j) N₃ + l`.
//! A Wannier function is `|w_n,R⟩ = (1/N) Σ_k exp(−i k·R) Σ_m V_mn(k) |ψ_mk⟩`,
//! the real-space Hamiltonian `H_ij(R) = ⟨w_i,0|H|w_j,R⟩`, and matrices are
//! indexed `(row, column)` ([`CMatrix`]).
//!
//! # What is not here
//!
//! - **Analytic continuation, and the static limit `q → 0` of a metal.**
//!   [`crpa`] screens the interactions of an isolated band group, or of an
//!   entangled subspace by the projected polarisation of Şaşıoğlu, Friedrich
//!   and Blügel, at `ω = 0`, [`frequency`] at imaginary frequencies `iω`, and
//!   [`spectral`] on the real axis `ω + iη` with a stated broadening (and on
//!   the imaginary axis for states without time-reversal symmetry); the
//!   `Q = 0` term is screened by the k·p limit `q → 0` for states that carry
//!   their Hamiltonian. No interaction is continued from one axis to the
//!   other (only the G₀W₀ self-energy of [`gw`] is, by a Padé approximant). A
//!   metal screens through its Fermi-surface term when its states carry
//!   their occupation function ([`bloch::Smearing`]); its limit `q → 0` is
//!   the Drude limit of [`spectral`] (`Ω²/(ω(ω + iη))`, the `Q = 0` term
//!   screened completely at `ω = 0`), while [`crpa`] and [`frequency`] still
//!   refuse it for states with a Hamiltonian and keep the unscreened `Q = 0`
//!   term for states without one. An anisotropic material at a real
//!   frequency `ω > 0` has no exact `Q = 0` term here and is refused.
//! - Spin-polarised and DFT+U ground states, and slabs, are refused by
//!   [`bloch::run`].
//! - Transition-metal d shells: the bundled pseudopotentials cover H to Ar,
//!   so there is no d band to downfold, and the correlated-oxide cases the
//!   method exists for cannot be run natively yet. Trial functions with
//!   `l = 2` are accepted but have only been exercised on model states.
//! - Symmetry-adapted Wannier functions, automatic trial functions (SCDM),
//!   the centre-aware Wigner–Seitz interpolation, spinor states, and Wannier
//!   functions from the Gaussian-Bloch engine.
//!
//! # Determinism
//!
//! Parallel work is over mesh points, functions and pairs, collected in index
//! order; every sum that enters a result is a serial fold. Results are
//! bitwise independent of the thread count, which a test checks at 1, 2 and 8
//! threads.

pub mod active_ed;
pub mod afqmc;
pub mod bloch;
pub mod bse;
pub mod crossover;
pub mod crpa;
pub mod disentangle;
pub mod dmft;
pub mod ed;
mod fock;
pub mod frequency;
pub mod gw;
pub mod head;
pub mod hubbard;
pub mod interactions;
pub mod interpolate;
pub mod kanamori;
mod linear;
pub mod mlwf;
pub mod model;
pub mod overlaps;
pub mod polarisation;
pub mod realspace;
pub mod reblock;
mod screen;
mod sheet;
pub mod solver;
pub mod spectral;
mod supergrid;
pub mod velocity;

/// The complex matrix every module of this crate exchanges: column-major,
/// indexed `(row, column)`.
pub type CMatrix = qemicore_tensor::dense::Matrix<qemicore_tensor::complex::Complex>;
