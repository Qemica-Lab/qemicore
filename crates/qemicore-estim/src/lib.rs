//! Measurement and estimation on prepared quantum states.
//!
//! # Reduced density matrices and their sample cost
//!
//! Phase estimation returns an energy. Forces, charges, spin densities and
//! every other property are contractions of the one- and two-particle reduced
//! density matrices, and on a quantum computer those are *measured*: each
//! element is an expectation value estimated from a finite number of state
//! preparations. The modules below build the exact reference ([`rdm`]), the
//! measurement settings ([`grouping`], [`clifford`]), three estimators
//! ([`pauli_estimation`], [`shadows`], [`fermionic_shadows`]) and the count of
//! state preparations a target precision costs ([`force_cost`], and the
//! `sample_complexity` function of each estimator).
//!
//! A property that is linear in the one-particle matrix — a charge, a dipole
//! component, a spin population — is not contracted from the estimated
//! matrix, which would leave it without an error bar. [`property`] reads the
//! property as an operator from the classical stack and estimates it as one
//! observable. Forces are costed ([`force_cost`]), not read out.
//!
//! Three further modules are opt-in and change nothing unless called. For
//! one energy, [`coefficient_splitting`] lets several groups measure the
//! same string and divides its coefficient among them to lower the
//! variance. (A readout by occupation-number fragments in rotated orbital
//! bases was measured to have a larger variance factor than the grouped
//! Pauli estimator and produced no gate-level circuit; removed 2026-11-18.)
//! [`purification`] projects a measured two-particle matrix onto necessary
//! N-representability conditions and holds that postselection; what it
//! returns is a biased estimate, and [`bootstrap`] — a seeded resampling of
//! the shots — is the error statement for it and for any other statistic
//! that is not linear in the counts.
//!
//! # Energies in the early fault-tolerant regime
//!
//! Textbook phase estimation needs one deep circuit and an initial state
//! that already overlaps the target well. The second family of modules
//! trades that depth for repetitions and tolerates a poor overlap. They
//! share one primitive, the single-ancilla [`hadamard_test`] of a power of a
//! base unitary — exact evolution as an oracle, a product formula or the
//! qubitization walk as simulated circuits — and one result shape,
//! [`solver::Solution`]: the energy, what its error statement rests on, the
//! deepest circuit *and* the repetitions, the overlap assumption, the
//! product-formula error as its own term, and exact diagonalisation beside
//! it when the system is small enough ([`exact`]).
//!
//! - [`statistical_phase_estimation`] — the ground energy from the filtered
//!   spectral distribution of the state, at Heisenberg-limited depth, with a
//!   finite-sample guarantee given a lower bound on the overlap.
//! - [`gaussian_filter`] — a second stage that reaches a fine precision with
//!   circuits whose depth follows the spectral gap, paid for in samples.
//! - [`robust_phase_estimation`] — single-ancilla phase estimation for an
//!   eigenstate or a state dominated by one.
//! - [`qcels`] — the energy of the dominant level from a least-squares fit
//!   of one complex exponential to the signal over a doubling sequence of
//!   time steps; a shorter deepest circuit than phase estimation for a
//!   nearly exact eigenstate, with no finite-sample constant stated.
//! - [`odmd`] — observable dynamic mode decomposition: the ground energy
//!   from a thresholded least-squares linear model of time-delayed signal
//!   samples; no dominant overlap needed, and no error statement.
//! - [`krylov`] — real-time and Chebyshev Krylov subspaces with measured
//!   matrices, and [`subspace_expansion`] — ground and excited states from
//!   an excitation manifold on one reference; both through the thresholded
//!   generalised eigenproblem of [`subspace`], whose regularisation is
//!   reported, not hidden.
//! - [`sample_diagonalisation`] — sample-based quantum diagonalisation: the
//!   Hamiltonian diagonalised classically in the determinants a state's
//!   computational-basis samples return, after postselection or
//!   configuration recovery; a variational upper bound with no error stated.
//! - [`krylov_solver`] — the same real-time Krylov spaces as a solver behind
//!   the materials pipeline's seam (`qemicore_wannier::solver::Solver`): an
//!   impurity's or an active space's ground and lowest states, density
//!   matrix and Green's function, in exact-statevector mode, against exact
//!   diagonalisation on the same problem.
//!
//! These modules run serially; every random draw comes from a seeded stream.
//!
//! # Simulation in one particle-number sector
//!
//! [`sector`] holds a state over the determinants of one `(N_α, N_β)`
//! sector instead of over the whole register, on the string tables of the
//! direct configuration-interaction solver: orbital rotations, diagonal
//! number–number evolution and evolution under a molecular Hamiltonian to a
//! stated truncation bound, with energies, density matrices and samples
//! read from the state. It is what the time-evolution sampler of
//! [`sample_diagonalisation`] runs on.
//!
//! # Conventions shared by every module
//!
//! Spin orbital `2p` is the α spin of spatial orbital `p` and `2p + 1` its β
//! spin; spin orbital `j` is qubit `j` under the Jordan–Wigner mapping of
//! `qemicore_ops`, and qubit `j` is bit `j` of a basis-state index. The
//! one-particle matrix is `D[i,j] = ⟨a†_j a_i⟩`, the convention of the
//! classical stack's active-space density, and the two-particle matrix is
//! `Γ[i,j,k,l] = ⟨a†_i a†_k a_l a_j⟩`, the one the chemists'-notation energy
//! `E = Σ h_pq ⟨a†_p a_q⟩ + ½ Σ (pq|rs) Γ_pqrs` contracts with.
//!
//! A count of shots labelled [`stats::Confidence::Bound`] is a theorem with its
//! constants derived in the module that states it; one labelled
//! [`stats::Confidence::Estimate`] rests on the central limit theorem and on
//! variances that were measured or supplied. The two are never merged.

pub mod bootstrap;
pub mod clifford;
pub mod coefficient_splitting;
pub mod exact;
pub mod fermionic_shadows;
pub mod force_cost;
pub mod gaussian_filter;
mod general;
pub mod grouping;
pub mod hadamard_test;
pub mod krylov;
pub mod krylov_solver;
pub mod measure;
pub mod observable;
pub mod odmd;
pub mod pauli_estimation;
pub mod property;
pub mod purification;
pub mod qcels;
pub mod rdm;
pub mod readout;
pub mod readout_mitigation;
pub mod robust_phase_estimation;
pub mod sample_diagonalisation;
pub mod sector;
mod series;
pub mod shadows;
pub mod snapshot;
pub mod solver;
pub mod statistical_phase_estimation;
pub mod stats;
pub mod subspace;
pub mod subspace_expansion;

pub use observable::{Estimate, Observable};
pub use stats::Confidence;
