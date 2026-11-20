//! Gaussian Bloch orbitals: the second periodic engine.
//!
//! Crystalline orbitals are expanded in Bloch sums of the same atom-centred
//! contracted Gaussians the molecular code uses, all-electron, and every
//! lattice sum is controlled by a stated threshold:
//!
//! 1. [`overlap`]: `S(k)` and `T(k)`, cut on a rigorous Gaussian bound, with
//!    the linear-dependency control of the Bloch basis;
//! 2. [`fitting`]: range-separated Gaussian density fitting of the periodic
//!    Coulomb problem, which also yields the exact lattice-summed nuclear
//!    attraction;
//! 3. [`rhf`]: restricted Hartree–Fock over a k-mesh for insulators, with the
//!    Madelung treatment of the exchange divergence;
//! 4. [`mp2`]: the second-order correlation energy from the same tensors,
//!    with its spin components, a frozen core, the gap regularisers and a
//!    separate correlation fit as options;
//! 5. [`grid`]: a quadrature over one unit cell, atom-centred, with a
//!    partition of unity over every atom of the crystal that is exactly local;
//! 6. [`xc`]: Bloch functions and the density on that quadrature, and the
//!    energy and matrices of a semilocal functional of `qemicore-dft`;
//! 7. [`rks`]: restricted Kohn–Sham and global hybrids, the cycle of [`rhf`]
//!    with a fraction of the exchange and the matrices of [`xc`];
//! 8. [`uhf`] and [`uks`]: the unrestricted (collinear-spin) counterparts of
//!    [`rhf`] and [`rks`], one set of bands per spin channel, from the core
//!    start or from site moments (a broken-symmetry start, so
//!    antiferromagnets), with the spin contamination per cell;
//! 9. [`forces`]: nuclear forces by finite differences of the converged
//!    energy of any of these cycles, with Richardson extrapolation;
//! 10. [`finite_size`]: the two-mesh extrapolation of an energy per cell in
//!     the inverse number of k-points, with the step as its uncertainty.
//!
//! Every cycle fills its bands as [`occupations`] says: fixed, for
//! insulators, or with Fermi–Dirac, Gaussian, Methfessel–Paxton or cold
//! smearing, for metals, at one Fermi level over the mesh (one per channel when an
//! unrestricted moment is held).
//!
//! The structure, the k-mesh and the Ewald sums come from `qemicore-pbc`; the
//! Boys function, the functionals, the radial and angular quadrature rules,
//! and every reference the tests compare against, from the molecular stack.
//! The integral kernels with displaced centres live in [`hermite`], because
//! the molecular block kernels are private to `qemicore-ints` and the
//! molecular stack carries no lattice.
//!
//! Not here: meta-GGAs, range-separated hybrids and nonlocal correlation,
//! noncollinear spin, unrestricted MP2, charged cells, slabs and wires,
//! analytic forces and any stress. Job wiring lives in `qemicore-workflow`.

pub mod bounds;
pub mod cell;
pub mod finite_size;
pub mod fitting;
pub mod forces;
pub mod grid;
pub mod hermite;
pub mod linalg;
pub mod mp2;
pub mod occupations;
pub mod overlap;
pub mod rhf;
pub mod rks;
pub mod settings;
pub mod uhf;
pub mod uks;
pub mod xc;

pub use cell::{Cell, KPoints};
pub use linalg::{C, CMatrix};
pub use occupations::Occupations;
pub use settings::{ExchangeContraction, FitScheme, PairStorage, Settings};
