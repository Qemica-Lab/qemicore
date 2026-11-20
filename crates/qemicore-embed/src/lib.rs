//! Embedding and fragmentation.
//!
//! A system that is too large for a correlated treatment, classical or
//! quantum, is made smaller here before it is solved: a chosen part is
//! treated at a high level and the rest is kept as the mean field it already
//! was. Every method is one module with its own card.
//!
//! # Molecules
//!
//! * [`fragment`] turns atoms into orbitals. The basis is orthogonalised
//!   symmetrically (Löwdin), each orthogonalised function inherits the atom
//!   of the function it came from, and a fragment is the set of those
//!   functions on its atoms; or intrinsic atomic orbitals against the
//!   vendored STO-3G are built and completed atom by atom; or meta-Löwdin
//!   orbitals orthogonalise core, valence and outer functions in turn.
//! * [`dmet`] is one-shot density-matrix embedding for a closed-shell
//!   determinant: bath orbitals from the Schmidt decomposition of the
//!   determinant (optionally truncated), an interacting-bath embedding
//!   Hamiltonian per fragment, a high-level solver on each, and the energy
//!   by democratic partitioning with a global chemical potential.
//! * [`sc_dmet`] is the same with a correlation potential fitted until the
//!   mean-field determinant reproduces the clusters' densities.
//! * [`udmet`] is one-shot DMET for an unrestricted determinant — open
//!   shells: a Schmidt bath per spin, a spin-orbital embedding Hamiltonian,
//!   and exact, unrestricted Hartree–Fock or UCCSD cluster solvers.
//! * [`sie`] is the systematically improvable embedding of Nusspickel and
//!   Booth: the same Schmidt bath enlarged by MP2 bath natural orbitals
//!   under one threshold, MP2, CCSD or CCSD(T) on each cluster, and the
//!   energy from amplitudes projected onto the fragments, with no chemical
//!   potential.
//! * [`projection`] is wavefunction-in-DFT by projection (Manby, Stoll,
//!   Goodpaster and Miller), with the virtual space optionally truncated by
//!   concentric localisation.
//! * [`pipeline`] makes either of those into what the quantum stack consumes:
//!   an active Hamiltonian over the embedded orbitals, the classical energy
//!   to add back, and an `ε_embedding` term whose basis is stated.
//!
//! These take a [`Reference`]: a closed-shell determinant and the
//! Hamiltonian it was converged in, as dense arrays in the atomic-orbital
//! basis; [`udmet`] takes an [`UnrestrictedReference`] instead. Nothing here
//! runs the molecule's SCF or builds its integrals.
//!
//! # Solids
//!
//! The reductions that turn a solid into a molecule-sized
//! problem, each reporting what it lost:
//!
//! * [`lattice`] is the common input: a lattice model — written down, or a
//!   downfolded `qemicore_wannier` model with its error terms — on a finite
//!   periodic cluster, with its bands, density of states and restricted
//!   Hartree–Fock solution.
//! * [`periodic_dmet`] is DMET of a lattice model with the self-consistent
//!   correlation potential the molecular module does without: the lattice
//!   becomes a fragment and its bath, built by the same Schmidt routine and
//!   solved through the same solver interface.
//! * [`periodic_sie`] is the bridge from a Gaussian-Bloch Hartree–Fock
//!   state: the state folded to the real basis of its Born–von Kármán
//!   supercell, the fragments of one cell solved by [`sie`] with MP2 and
//!   with CCSD(T) in the same clusters, and the composite of the periodic
//!   MP2 energy and their difference.
//! * [`impurity`] is the Anderson impurity model and its exact
//!   diagonalisation, behind the [`impurity::ImpuritySolver`] trait: the
//!   classical default of the solver step a quantum computer may take.
//! * [`dmft`] is the single-site DMFT loop around that trait: the lattice
//!   becomes an impurity with a fitted discrete bath.
//! * [`qdet`] is quantum defect embedding: a supercell or cluster becomes
//!   the active space of the defect's localised orbitals, with bare or
//!   statically screened interactions.
//! * [`qdet_dc`] is the exact double counting of that embedding at the
//!   G₀W₀ level, an opt-in choice of both defect-embedding modules.
//! * [`qdet_pw`] is the point-defect pipeline in plane waves: a supercell
//!   with a vacancy or substitution, its Kohn–Sham ground state at Γ, the
//!   defect orbitals by localisation factor, and the same embedding with the
//!   Kohn–Sham double counting, solved by exact diagonalisation, a given
//!   solver or the registry's choice under a verdict. It returns its
//!   Hamiltonian as an active-space Hamiltonian: its orbitals are plane-wave
//!   states, not the atomic-orbital coefficients of a region.
//!
//! Each of the four before it hands its Hamiltonian over as the same
//! [`pipeline::QuantumRegion`] the molecular pipeline produces.
//!
//! # What is not here
//!
//! Open-shell and spin-broken references are refused by name everywhere
//! except [`udmet`].
//! Not implemented: bath truncation in the lattice module, multi-orbital and
//! cluster DMFT, finite
//! temperature, a continuous-time impurity solver, open-shell defects and
//! k-point sampling in quantum defect embedding, and any wiring of it to a
//! job.

pub mod dmet;
pub mod dmft;
pub mod fragment;
pub mod impurity;
pub mod lattice;
pub mod periodic_dmet;
pub mod periodic_sie;
pub mod pipeline;
pub mod projection;
pub mod qdet;
pub mod qdet_dc;
pub mod qdet_pw;
pub mod sc_dmet;
pub mod sie;
pub mod udmet;

mod fit;
mod linear;
mod rdm;
mod reference;
mod scf;
mod solve;
mod spin_ci;

pub use reference::{Reference, UnrestrictedReference};
pub use scf::ScfSettings;
pub use solve::Solver;
