//! Plane-wave density-functional theory.
//!
//! Norm-conserving pseudopotentials, a kinetic-energy cutoff, FFT-applied
//! Hamiltonians and iterative diagonalisation. This crate is a sibling of the
//! SCF driver, not a backend of it: a plane-wave code never
//! builds a Fock matrix, so it has its own loop, and it shares only the
//! functional layer of `qemicore-dft` and the periodic foundations of
//! `qemicore-pbc`.
//!
//! # Units and conventions
//!
//! Hartree atomic units everywhere: energies in Hartree, lengths in Bohr,
//! forces in Hartree/Bohr, stress in Hartree/Bohr³ as `(1/Ω) dE/dε` (positive
//! under tension; the pressure is minus a third of its trace). k points are in
//! reciprocal fractional coordinates. See [`basis`] for the Fourier and
//! normalisation conventions and the single dense grid.
//!
//! # Modules
//!
//! - [`basis`], [`species`], [`system`]: geometry, pseudopotential form factors
//!   and the state-independent fields of a crystal or a slab;
//! - [`hamiltonian`]: `H(k)` applied by FFT, and its dense reference;
//! - [`davidson`]: the block eigensolver;
//! - [`dfpt`]: density-functional perturbation theory at Γ for insulators —
//!   the electronic dielectric tensor, Born effective charges and the
//!   zone-centre force constants — and the dynamical matrix at finite `q`;
//! - [`exchange`]: exact exchange for hybrid functionals, its truncated
//!   Coulomb kernel and the adaptively compressed operator the cycle uses;
//! - [`occupations`], [`xc`], [`mixing`]: band filling with entropy terms,
//!   exchange–correlation on the grid through the molecular functional layer,
//!   and Pulay–Kerker density mixing;
//! - [`kinetic`]: the kinetic-energy density a meta-GGA reads, what stands for
//!   the core's, and the measured sensitivity to the density grid;
//! - [`symmetry`]: space-group reduction of the k mesh and the symmetrisation
//!   of density, forces and stress that goes with it;
//! - [`scf`]: the self-consistent ground state and its energy decomposition,
//!   from the atomic densities or from an earlier ground state;
//! - [`noncollinear`]: the same cycle with two-component spinor bands, the
//!   magnetisation vector and exchange–correlation in the local spin frame,
//!   and spin–orbit coupling through the `j`-dependent projectors of the
//!   bundled fully relativistic pseudopotentials;
//! - [`hubbard`]: DFT+U on s and p shells;
//! - [`dipole`]: the dipole correction of a slab and its electrostatic profile;
//! - [`forces`], [`stress`]: analytic derivatives of that energy;
//! - [`bands`], [`dos`]: bands at fixed density, special points, gaps and
//!   densities of states;
//! - [`ladder`]: the measured `(cutoff, k-mesh)` convergence ladder;
//! - [`twoscale`]: a coarse self-consistent density with dense-mesh Fermi
//!   surface sampling by star-function interpolation, and the estimate of the
//!   coarse mesh's quadrature error it gives;
//! - [`corrections`]: the monopole finite-size correction of a charged cell;
//! - [`solvation`]: a self-consistent continuum solvent (the SCCS dielectric
//!   of the valence density, cavitation and pressure–volume terms, an
//!   optional linearised Poisson–Boltzmann electrolyte) with its forces and
//!   stress, built on a grid-agnostic dielectric and Poisson solver a
//!   molecular engine can reuse;
//! - [`fixed_potential`]: ground states at a fixed electron chemical
//!   potential measured from the bulk electrolyte.
//!
//! # What a cell relaxation needs
//!
//! Cell relaxation belongs to `qemicore-opt`. What it drives
//! is here: for each trial cell and set of positions, [`scf::run_from`] with
//! [`scf::Settings::reference_lattice`] held at the starting lattice, then
//! [`forces::run`] and [`stress::run`]. The fixed reference lattice keeps the
//! plane waves a fixed set of integer vectors, so the energy is a smooth
//! function of the cell, the stress is its exact strain derivative (and the
//! forces its position derivative), and the previous step's density and
//! wavefunctions carry over. The price is the one [`stress`] states: at an
//! unconverged cutoff the minimum of that fixed-basis energy is not the
//! minimum at fixed cutoff, so a relaxation should be restarted from its
//! result with a fresh reference lattice until the cell stops moving. Slabs
//! and states with a Hubbard `U` have forces but no stress. A hybrid ground
//! state has both, and its bands at any k point.
//!
//! # What is not here
//!
//! Long-range exact exchange of range-separated hybrids, the linear response
//! of a hybrid, spin–orbit coupling outside
//! [`noncollinear`] (fully relativistic species reach every other module
//! through their `j`-averaged operator), linear response and densities of
//! states of a non-collinear state, DFT+U on d or f shells and its stress, the stress of a slab,
//! linear response in a continuum solvent,
//! wires and isolated cells, the tetrahedron method, defect corrections beyond the monopole term, PAW and
//! ultrasoft data. Meta-GGA functionals run for cells periodic in all three
//! directions; with a slab or a Hubbard `U` they are refused, no
//! pseudopotential generated with one is bundled, and the core
//! kinetic-energy density a core-corrected species would need is not in the
//! data ([`kinetic`]).
//!
//! # Determinism
//!
//! Parallel work is over bands and k points, collected in index order and
//! folded serially, so results are bitwise independent of the
//! thread count.
//!
//! ```
//! use qemicore_common::{ctx::Ctx, units::Length};
//! use qemicore_pbc::Lattice;
//! use qemicore_pw::{basis::{Cell, DenseGrid}, davidson, hamiltonian::{self, KBlock}};
//!
//! # fn main() -> qemicore_common::Result<()> {
//! // Empty-lattice bands: with no potential the eigenvalues are |k+G|²/2.
//! let ctx = Ctx::new();
//! let cell = Cell::new(Lattice::new(
//!     [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]].map(|v| v.map(Length::bohr)),
//! )?);
//! let cutoff = 1.5;
//! let grid = DenseGrid::new(&ctx, &cell, &cell, cutoff)?;
//! let block = KBlock::new(&ctx, &cell, &cell, &grid, [0.25, 0.0, 0.0], cutoff, &[], &[])?;
//! let potential = vec![0.0; grid.len()];
//! let start = davidson::start_vectors(ctx.seed(), 0, block.sphere().kinetic(), 2)?;
//! let bands = davidson::run(
//!     &ctx,
//!     &|vectors| hamiltonian::run(&ctx, &grid, &block, &potential, vectors),
//!     block.sphere().kinetic(),
//!     start,
//!     davidson::Controls::default(),
//! )?;
//! let lowest = 0.5 * (0.25 * std::f64::consts::TAU / 6.0_f64).powi(2);
//! assert!(bands.converged && (bands.eigenvalues[0] - lowest).abs() < 1e-10);
//! # Ok(())
//! # }
//! ```

pub mod bands;
pub mod basis;
pub mod corrections;
pub mod davidson;
pub mod dfpt;
pub mod dipole;
pub mod dos;
pub mod exchange;
pub mod fixed_potential;
pub mod forces;
pub mod hamiltonian;
pub mod hubbard;
pub mod kinetic;
pub mod ladder;
pub mod mixing;
pub mod noncollinear;
pub mod occupations;
pub mod scf;
pub mod solvation;
pub mod species;
pub mod stress;
pub mod symmetry;
pub mod system;
pub mod twoscale;
pub mod xc;
