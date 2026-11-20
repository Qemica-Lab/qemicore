//! The self-consistent plane-wave Kohn–Sham ground state.
//!
//! # Cycle
//!
//! From a trial density the local potential `V_ion + V_H + V_xc` is built on
//! the grid, every k point (and spin) is diagonalised for its lowest bands by
//! [`crate::davidson`] with the FFT-applied Hamiltonian of
//! [`crate::hamiltonian`], the bands are filled ([`crate::occupations`]), an
//! output density is accumulated, and the next trial density comes from Pulay
//! mixing with Kerker damping ([`crate::mixing`]). The start is a superposition
//! of the pseudopotentials' atomic valence densities scaled to the electron
//! count, with a uniform fraction of it as starting magnetisation.
//!
//! # Energies
//!
//! Two expressions are evaluated every cycle and must agree at convergence:
//!
//! - **direct**, at the output density:
//!   `E = T + E_nl + ∫V_ion ρ + E_H[ρ] + E_xc[ρ + ρ_core] + E_Ewald`,
//!   with `T` and `E_nl` from the occupied bands. `∫V_ion ρ` includes the
//!   `G = 0` "alpha Z" term `N_el Σ_atoms α / Ω`; the divergent `G = 0` parts of
//!   the electron–ion, Hartree and ion–ion energies cancel and are omitted
//!   from each. This is the reported total energy: for fixed occupations it is
//!   the Kohn–Sham functional of orthonormal orbitals and so an upper bound to
//!   its self-consistent minimum;
//! - **Harris–Foulkes**, a functional of the input density:
//!   `E_HF = Σ f ε − ∫(V_H + V_xc)[ρ_in] ρ_in + E_H[ρ_in] + E_xc[ρ_in] + E_Ewald`.
//!
//! With smearing the free energy `F = E − σS` and the `σ → 0` estimate are
//! reported beside `E`.
//!
//! # Brillouin zone
//!
//! By default the regular mesh is reduced by time reversal only
//! (`qemicore_pbc::kpoints` with no spatial operations). `ρ_{−k} = ρ_k` for
//! this real, spin-diagonal Hamiltonian, so the density from the reduced mesh
//! is exactly the full-mesh density and no symmetrisation is applied. With
//! [`Symmetry::SpaceGroup`] the mesh is reduced by the space-group operations
//! the FFT grid shares, and the output density (each spin) and the Hubbard
//! occupation matrices are symmetrised every cycle ([`crate::symmetry`]).
//!
//! # Slabs
//!
//! A crystal with one nonperiodic direction is computed in its periodic cell
//! with the dipole correction of [`crate::dipole`]: the energy gains
//! `2πM²/Ω`, the local potential the sawtooth `−(4πM/Ω)ζ`, both rebuilt from
//! every trial density. The Harris–Foulkes expression treats the sawtooth as
//! it treats the Hartree potential.
//!
//! # DFT+U
//!
//! With [`Settings::hubbard`] the occupation matrices of [`crate::hubbard`]
//! are a second self-consistent variable: the Hamiltonian is built from the
//! input matrices, the output matrices come from the new bands, both energy
//! expressions gain their Hubbard terms, and the matrices are mixed with the
//! density.
//!
//! # Functionals of the kinetic-energy density
//!
//! A meta-GGA carries a second field through the cycle, the kinetic-energy
//! density `τ` of each spin ([`crate::kinetic`]). The trial pair
//! `(ρ_in, τ_in)` gives the multiplicative potential and `v_τ = ∂e/∂τ`; the
//! Hamiltonian applies both ([`crate::hamiltonian::apply`]); the new bands give
//! `(ρ_out, τ_out)`, symmetrised together on a reduced mesh; and `τ` is mixed
//! with the density as further components of the same Pulay–Kerker step. The
//! direct energy is the same expression with `E_xc[ρ, τ]` of the output pair.
//! The band energies now hold `∫v_τ[in] τ_out`, so the Harris–Foulkes
//! expression removes `∫v_τ[in] τ_in` with the rest of the double counting:
//!
//! `E_HF = Σ f ε − ∫(V_H + V_xc)[in] ρ_in − Σ_s ∫v_τ,s[in] τ_in,s + E_H[ρ_in] + E_xc[ρ_in, τ_in] + E_Ewald`,
//!
//! second-order in the error of both inputs. The density tolerance bounds
//! `∫|τ_out − τ_in|` (in Hartree) as it bounds the density residual. The first
//! trial `τ` is described in [`crate::kinetic`].
//!
//! No bundled pseudopotential was generated with a meta-GGA, so such a run is
//! refused until [`Settings::allow_functional_mismatch`] accepts the mismatch,
//! and — where a species has a core correction — until
//! [`Settings::core_kinetic`] chooses what stands for the core
//! kinetic-energy density the data does not carry. Both leave a warning and an
//! entry in [`Ground::omitted`]. Slabs and DFT+U are refused with these
//! functionals: neither has been validated with them.
//!
//! # Hybrid functionals
//!
//! A functional with exact exchange runs as Lin's outer and inner cycles
//! ([`crate::exchange`]). The first density cycle uses the semilocal part of
//! the functional alone and gives the starting bands `Φ`. Each outer cycle
//! then applies the full exchange operator of `Φ` to every band once —
//! which gives the exact-exchange energy of `Φ` — compresses it into the
//! adaptively compressed operator (or keeps it whole, with
//! [`crate::exchange::Application::Full`]) and runs a density cycle, warm
//! started, with `α V[Φ]` added to every Hamiltonian application. That
//! cycle's direct energy is the functional of the bands whose derivative
//! its Hamiltonian is,
//!
//! `E_inner = E_sl[ρ] + Σ w f ⟨ψ|α V[Φ]|ψ⟩ − E_x[Φ]`, `E_x[Φ] = ½ α Σ w f ⟨φ|V_x[Φ]|φ⟩`,
//!
//! equal to the hybrid energy when `Ψ = Φ`; its Harris–Foulkes expression
//! subtracts the same `E_x[Φ]`, the rest of the exchange term being in the
//! band energies. The reported energy is the hybrid functional of the final
//! bands and density, `E_sl[ρ] + E_x[Ψ]`, with [`Energies::exact_exchange`]
//! holding `E_x[Ψ]` and [`Energies::xc`] the semilocal part. The outer cycle
//! stops when `E_x` changes by less than the exchange tolerance between
//! outer cycles and `E_inner − E` is below it too. The first density cycle,
//! which only supplies the starting bands, stops at loose tolerances
//! ([`START_ENERGY_TOLERANCE`], [`START_DENSITY_TOLERANCE`]); every later
//! one at the caller's. The k mesh is reduced by time reversal
//! only, every bundled pseudopotential was generated with PBE (so
//! [`Settings::allow_functional_mismatch`] is required and the missing
//! valence–core exchange is an omitted error term), and slabs, a Hubbard
//! `U` and Methfessel–Paxton smearing are refused.
//!
//! # Starting point
//!
//! [`run_from`] starts from an earlier ground state instead of the atomic
//! superposition: its deformation density (what it has beyond the atomic
//! superposition it started from, carried over by Fourier coefficients when
//! the grid differs and as electrons per cell when the volume differs) added
//! to the atomic superposition of the new geometry and rescaled to the
//! electron count; its Hubbard occupations; and — when the k points and band
//! count agree and the old plane waves are all in the new basis — its
//! wavefunctions. A start chooses the first trial and nothing else: the
//! convergence criteria are the same, so the result agrees with a cold start
//! to those criteria and not bit for bit.
//!
//! # Spin
//!
//! Collinear only: two spin densities, each with its own potential from the
//! spin-polarised functional. With smearing the two channels share a Fermi
//! level unless a fixed moment is requested; fixed occupations need the moment.
//! [`Spin::NonCollinear`] is refused here: spinor bands have their own cycle,
//! [`crate::noncollinear::run`], which reuses this module's settings,
//! energy decomposition and Hartree solver.
//!
//! # Convergence
//!
//! The cycle stops when the direct energy changes by less than the energy
//! tolerance, the integrated absolute density residual `∫|ρ_out − ρ_in|` is
//! below the density tolerance, and that same cycle's eigenpairs were converged
//! to the final Davidson tolerance or tighter. The eigensolver tolerance of a
//! cycle is a thousandth of the previous density residual, never larger than in
//! the cycle before, and may fall below the final tolerance when the density
//! tolerance needs it. A run that reaches the iteration
//! limit returns `converged == false` with its history; forces, stress and
//! bands refuse such a state.

use std::collections::HashMap;

use qemicore_common::{Result, ctx::Ctx, units::Energy, units::Length};
use qemicore_dft::functional::Functional;
use qemicore_mol::element;
use qemicore_pbc::{
    Crystal, Lattice,
    kpoints::{self, Centering, MeshSpec},
};
use qemicore_tensor::{complex::Complex, fft::Direction, reduce, workspace::Reservation};
use rayon::prelude::*;

pub use crate::kinetic::CoreKinetic;
pub use crate::symmetry::Symmetry;
use crate::{
    basis::{Cell, DenseGrid, Sphere, invalid, unsupported},
    davidson, dipole,
    exchange::{self, Fock},
    hamiltonian::{self, KBlock},
    hubbard::{self, SiteShell},
    kinetic,
    mixing::{self, Mixer},
    occupations::{self, Occupations},
    species::{Pseudopotentials, Species},
    symmetry::{self, Reduction},
    system::{Site, System},
    xc,
};

/// Energy tolerance of the first density cycle of a hybrid, which only
/// supplies the starting bands, in Hartree (the caller's when tighter is
/// not needed: the larger of the two).
pub const START_ENERGY_TOLERANCE: f64 = 1e-5;

/// Density tolerance of the first density cycle of a hybrid, in electrons.
pub const START_DENSITY_TOLERANCE: f64 = 1e-4;

/// Largest occupation tolerated in the highest band under smearing.
pub const TOP_BAND_OCCUPATION: f64 = 1e-4;

/// Spin treatment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Spin {
    /// One doubly occupied set of bands.
    Unpolarised,
    /// Two collinear spin channels.
    Collinear {
        /// Starting moment `N_up − N_down` in Bohr magnetons.
        initial_moment: f64,
        /// When set, the moment is held at this value with a Fermi level per spin.
        fixed_moment: Option<f64>,
    },
    /// Spinor bands: run by [`crate::noncollinear::run`], which takes
    /// the starting moment vectors; [`run`] refuses it.
    NonCollinear,
}

/// Everything that defines a run besides the crystal and the functional.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Wavefunction kinetic-energy cutoff.
    pub cutoff: Energy,
    /// Regular k mesh (Γ-centred or Monkhorst–Pack).
    pub kmesh: MeshSpec,
    /// Band filling.
    pub occupations: Occupations,
    /// Spin treatment.
    pub spin: Spin,
    /// Bands beyond those needed to hold the electrons.
    pub extra_bands: usize,
    /// Net cell charge in elementary charges; the electron count is the ionic
    /// valence charge minus this. A charged cell is compensated by a uniform
    /// background and carries no finite-size correction.
    pub charge: f64,
    /// Largest number of self-consistency cycles.
    pub max_iterations: u32,
    /// Convergence threshold on the change of the total energy, in Hartree.
    pub energy_tolerance: f64,
    /// Convergence threshold on `∫|ρ_out − ρ_in|`, in electrons.
    pub density_tolerance: f64,
    /// Density mixing.
    pub mixing: mixing::Controls,
    /// Eigensolver controls; the tolerance is the one the final cycle must meet.
    pub davidson: davidson::Controls,
    /// Accept a cutoff below the pseudopotential source's low hint, with a warning.
    pub allow_low_cutoff: bool,
    /// Cell whose metric selects the plane waves and sizes the grid; `None`
    /// uses the crystal's own cell. See [`crate::basis`].
    pub reference_lattice: Option<Lattice>,
    /// What reduces the k mesh, and whether the density is symmetrised.
    pub symmetry: Symmetry,
    /// Apply the dipole correction of [`crate::dipole`] to a slab cell. It has
    /// no effect on a cell that is periodic in all three directions.
    pub dipole_correction: bool,
    /// Hubbard corrections, at most [`hubbard::MAX_SHELLS`] `(element, shell)`
    /// entries; every atom of the element carries the shell.
    pub hubbard: [Option<hubbard::Shell>; hubbard::MAX_SHELLS],
    /// Multiple of the density cutoff `4 × cutoff` the FFT grid is sized
    /// from; one is the grid that holds the density exactly. A larger factor
    /// integrates the exchange–correlation energy on a finer grid at the same
    /// plane waves. A functional of the kinetic-energy density is refused
    /// below [`kinetic::MINIMUM_GRID_FACTOR`].
    pub density_grid_factor: f64,
    /// Accept a functional of the kinetic-energy density on pseudopotentials
    /// generated with another functional, with a warning. Every bundled
    /// pseudopotential was generated with PBE, so no meta-GGA runs without
    /// this: the mismatch is common practice and an uncontrolled
    /// approximation, and the caller states that it is wanted.
    pub allow_functional_mismatch: bool,
    /// What stands for the core kinetic-energy density when a functional of
    /// the kinetic-energy density meets a species with a nonlinear core
    /// correction. `None` refuses such a run: the pseudopotentials carry no
    /// core kinetic-energy density, and both stand-ins are models
    /// ([`crate::kinetic`]).
    pub core_kinetic: Option<CoreKinetic>,
    /// The outer cycle of a hybrid functional: how its exact exchange is
    /// applied and when the orbitals that define it are converged. Ignored
    /// for a functional without exact exchange.
    pub exchange: exchange::Controls,
    /// The bundled pseudopotential set of each element: the standard
    /// PseudoDojo set unless another is chosen (semicore, refitted model
    /// core). Read by [`run`] and [`run_from`]; species supplied to
    /// [`run_with_species`] replace it, so that call refuses a non-standard
    /// table.
    pub pseudopotentials: Pseudopotentials,
    /// A continuum solvent around the cell ([`crate::solvation`]); `None`,
    /// the default, is vacuum and leaves every number of the run as it was.
    pub solvation: Option<crate::solvation::Model>,
}

impl Settings {
    /// Defaults for a cutoff and a Γ-centred mesh: fixed occupations,
    /// unpolarised, four extra bands, neutral cell, time-reversal reduction,
    /// the slab dipole correction on, no Hubbard shell, the grid of the
    /// density cutoff, and no acknowledgement of a functional mismatch or of a
    /// core kinetic-energy model.
    ///
    /// The mesh is Γ-centred because a shifted even mesh does not have the
    /// point symmetry of a face-centred or hexagonal lattice, and the default
    /// reduction symmetrises nothing: with such a mesh a crystal acquires
    /// small forces its symmetry forbids. [`Symmetry::SpaceGroup`] removes
    /// them.
    #[must_use]
    pub fn new(cutoff: Energy, divisions: [u32; 3]) -> Self {
        Self {
            cutoff,
            kmesh: MeshSpec {
                divisions,
                centering: Centering::Gamma,
                half_shift: [false; 3],
            },
            occupations: Occupations::Fixed,
            spin: Spin::Unpolarised,
            extra_bands: 4,
            charge: 0.0,
            max_iterations: 60,
            energy_tolerance: 1e-8,
            density_tolerance: 1e-6,
            mixing: mixing::Controls::default(),
            davidson: davidson::Controls::default(),
            allow_low_cutoff: false,
            reference_lattice: None,
            symmetry: Symmetry::TimeReversal,
            dipole_correction: true,
            hubbard: [None; hubbard::MAX_SHELLS],
            density_grid_factor: 1.0,
            allow_functional_mismatch: false,
            core_kinetic: None,
            exchange: exchange::Controls::default(),
            pseudopotentials: Pseudopotentials::standard(),
            solvation: None,
        }
    }
}

/// One self-consistency cycle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Iteration {
    /// Direct total energy at the output density, in Hartree.
    pub energy: f64,
    /// Harris–Foulkes energy of the input density, in Hartree.
    pub harris_foulkes: f64,
    /// `∫|ρ_out − ρ_in|` in electrons.
    pub density_residual: f64,
    /// Eigensolver tolerance used in this cycle.
    pub davidson_tolerance: f64,
    /// Whether every eigenpair met that tolerance.
    pub davidson_converged: bool,
    /// Single-band Hamiltonian applications in this cycle.
    pub applications: u64,
}

/// Total-energy decomposition in Hartree.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Energies {
    /// Kinetic energy of the occupied bands.
    pub kinetic: f64,
    /// `∫V_ion ρ`, including the `G = 0` term.
    pub local: f64,
    /// The `G = 0` ("alpha Z") part of `local`.
    pub alpha_z: f64,
    /// Nonlocal pseudopotential energy.
    pub nonlocal: f64,
    /// Hartree energy without its `G = 0` component.
    pub hartree: f64,
    /// Exchange–correlation energy, of valence plus model core density.
    pub xc: f64,
    /// Ion–ion Ewald energy.
    pub ewald: f64,
    /// `−σS`, the entropy contribution; zero for fixed occupations.
    pub entropy: f64,
    /// Hubbard energy `E_U`; zero without DFT+U.
    pub hubbard: f64,
    /// Dipole-correction energy `2πM²/Ω` of a slab; zero otherwise.
    pub dipole: f64,
    /// Exact-exchange energy of a hybrid,
    /// `½ α Σ_nk w_k f_nk ⟨ψ_nk|V_x|ψ_nk⟩`; zero otherwise. `xc` then holds
    /// the semilocal part of the functional only.
    pub exact_exchange: f64,
    /// Continuum solvation term `E_solv` ([`crate::solvation::Report::total`]);
    /// zero in vacuum.
    pub solvation: f64,
    /// Internal energy: kinetic, local, nonlocal, Hartree,
    /// exchange–correlation and Ewald terms plus `hubbard`, `dipole`,
    /// `exact_exchange` and `solvation`.
    pub total: f64,
    /// Free energy `total + entropy`.
    pub free: f64,
    /// The `σ → 0` estimate (equal to `total` for fixed occupations).
    pub zero_width: f64,
    /// Harris–Foulkes energy of the last input density.
    pub harris_foulkes: f64,
}

/// Bands at one k point of the reduced mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct KPoint {
    /// Reciprocal fractional coordinates as produced by the mesh.
    pub fractional: [f64; 3],
    /// Integration weight; the weights sum to one.
    pub weight: f64,
    /// Eigenvalues in Hartree, per spin channel, ascending.
    pub eigenvalues: Vec<Vec<f64>>,
    /// Occupations in `[0, 1]` per spin channel (per state, without the spin
    /// degeneracy of an unpolarised run).
    pub occupations: Vec<Vec<f64>>,
}

/// A ground state and what later stages need from it.
#[derive(Debug, Clone)]
pub struct Ground {
    /// Whether the convergence criteria were met.
    pub converged: bool,
    /// Every cycle, in order.
    pub history: Vec<Iteration>,
    /// Energy decomposition of the last cycle.
    pub energies: Energies,
    /// Fermi level in Hartree: one value, or one per spin with a fixed moment.
    /// For fixed occupations the highest occupied eigenvalue.
    pub fermi_levels: Vec<f64>,
    /// Number of electrons.
    pub electrons: f64,
    /// `∫(ρ_up − ρ_down)` and `∫|ρ_up − ρ_down|` for a polarised run.
    pub magnetisation: Option<(f64, f64)>,
    /// Bands of the reduced mesh.
    pub kpoints: Vec<KPoint>,
    /// Valence spin densities on the grid, in electrons/Bohr³: the total
    /// density when unpolarised, otherwise up then down.
    pub density: Vec<Vec<f64>>,
    /// Conditions the caller should know about (unconverged basis, functional
    /// mismatch with the pseudopotential, a modelled core kinetic-energy
    /// density, symmetry operations the grid lacks).
    pub warnings: Vec<String>,
    /// Approximations of this run whose error is not estimated: an error
    /// budget built on the result must list each as an omitted term and claim
    /// no total. Empty for LDA and GGA functionals (the pseudopotential error
    /// itself is the caller's to list); a functional of the kinetic-energy
    /// density adds [`kinetic::FUNCTIONAL_MISMATCH_OMISSION`] and, with a
    /// core correction, [`kinetic::CORE_KINETIC_OMISSION`].
    pub omitted: Vec<String>,
    /// Cell dipole moment along the normal of a slab, in e·Bohr (positive
    /// charge towards increasing height); `None` for a bulk cell.
    pub dipole: Option<f64>,
    /// Occupations of every Hubbard shell on every atom that carries one.
    pub hubbard: Vec<hubbard::Occupation>,
    /// Valence kinetic-energy densities `τ_s = ½ Σ w f |∇ψ|²` on the grid, in
    /// Hartree/Bohr³, in the layout of `density`; empty unless the functional
    /// reads them.
    pub kinetic_density: Vec<Vec<f64>>,
    /// The outer cycle of a hybrid functional; `None` for every other
    /// functional.
    pub exchange: Option<exchange::Report>,
    /// The continuum solvation terms of the final density; `None` in vacuum.
    pub solvation: Option<crate::solvation::Report>,
    pub(crate) kinetic_potential: Option<Vec<Vec<f64>>>,
    pub(crate) system: System,
    pub(crate) settings: Settings,
    pub(crate) blocks: Vec<KBlock>,
    pub(crate) vectors: Vec<Vec<Vec<Vec<Complex>>>>,
    pub(crate) weights: Vec<Vec<Vec<f64>>>,
    pub(crate) effective: Vec<Vec<f64>>,
    pub(crate) xc_potential: Vec<Vec<f64>>,
    pub(crate) reduction: Option<Reduction>,
    pub(crate) hubbard_potential: Option<Vec<Vec<Vec<f64>>>>,
}

impl Ground {
    /// Estimated energy error of stopping the self-consistency where it
    /// stopped, in Hartree: `|E_direct − E_HF|` of the last cycle. The direct
    /// energy at the output density and the Harris–Foulkes energy of the
    /// input density are both stationary at the fixed point, with errors
    /// second order in the density residual and, near convergence, of
    /// opposite sign for a stable fixed point, so their gap sets the scale
    /// of the distance from the self-consistent energy. A heuristic, not a
    /// bound: it carries no prefactor and assumes the linear regime.
    #[must_use]
    pub fn scf_error(&self) -> f64 {
        (self.energies.total - self.energies.harris_foulkes).abs()
    }

    /// The state-independent setup this ground state was computed with.
    #[must_use]
    pub fn system(&self) -> &System {
        &self.system
    }

    /// The settings of the run.
    #[must_use]
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Total local potential `V_ion + V_H + V_xc` of the output density, per
    /// spin; for a corrected slab it includes the sawtooth. For a functional
    /// of the kinetic-energy density this is the multiplicative part only:
    /// the Hamiltonian also holds [`Self::kinetic_potential`].
    #[must_use]
    pub fn effective_potential(&self) -> &[Vec<f64>] {
        &self.effective
    }

    /// `v_τ = ∂e/∂τ_s` of the output state on the grid, per spin, for a
    /// functional of the kinetic-energy density: the field of the
    /// non-multiplicative term `−½ ∇·(v_τ ∇ψ)`, which
    /// [`Self::effective_potential`] does not contain. `None` for every other
    /// functional. A Hamiltonian rebuilt from this ground state must apply
    /// both ([`hamiltonian::apply`]).
    #[must_use]
    pub fn kinetic_potential(&self) -> Option<&[Vec<f64>]> {
        self.kinetic_potential.as_deref()
    }

    /// The symmetry reduction the run used, with [`Symmetry::SpaceGroup`].
    #[must_use]
    pub fn reduction(&self) -> Option<&Reduction> {
        self.reduction.as_ref()
    }

    /// The exchange–correlation potential `v_xc` of the output density on
    /// the grid, per spin, in Hartree: the part of
    /// [`Self::effective_potential`] the functional contributes, evaluated
    /// with the model core density when the pseudopotentials carry one
    /// (nonlinear core correction). What a many-body correction built on
    /// these states subtracts, `⟨ψ|v_xc|ψ⟩` (a periodic G₀W₀,
    /// `qemicore_wannier::gw`). For a hybrid it is the semilocal part only.
    #[must_use]
    pub fn xc_potential(&self) -> &[Vec<f64>] {
        &self.xc_potential
    }

    /// The Hubbard potential matrices `U(½ − n)` of the output occupations,
    /// `[spin][shell]`, when any shell has a nonzero `U`.
    #[must_use]
    pub fn hubbard_potential(&self) -> Option<&[Vec<Vec<f64>>]> {
        self.hubbard_potential.as_deref()
    }

    /// Plane-wave coefficients of band `band`, spin `spin`, at reduced k point `k`.
    #[must_use]
    pub fn coefficients(&self, k: usize, spin: usize, band: usize) -> &[Complex] {
        &self.vectors[k][spin][band]
    }

    /// The basis and projectors at reduced k point `k`.
    #[must_use]
    pub fn block(&self, k: usize) -> &KBlock {
        &self.blocks[k]
    }
}

/// Potentials and energies that follow from a density.
pub(crate) struct Fields {
    pub(crate) effective: Vec<Vec<f64>>,
    pub(crate) xc: xc::Evaluated,
    pub(crate) hartree: f64,
    pub(crate) local: f64,
    pub(crate) hxc_integral: f64,
    /// `Σ_s ∫ v_τ,s τ_s` over the valence kinetic-energy densities; zero
    /// unless the functional reads them.
    pub(crate) kinetic_integral: f64,
    /// `2πM²/Ω` when the sawtooth is applied, otherwise zero.
    pub(crate) dipole_energy: f64,
    /// The slab dipole moment, whether or not it is corrected.
    pub(crate) dipole_moment: Option<f64>,
    /// The continuum terms of this density, when the run has a solvent.
    pub(crate) solvation: Option<crate::solvation::Report>,
}

pub(crate) fn total_density(rho: &[Vec<f64>]) -> Vec<f64> {
    if rho.len() == 2 {
        rho[0].iter().zip(&rho[1]).map(|(a, b)| a + b).collect()
    } else {
        rho[0].clone()
    }
}

/// Solve Poisson's equation for a density on the grid: the potential
/// `V_H(G) = 4π ρ(G)/G²` for `G ≠ 0` and zero at `G = 0` (the uniform
/// compensating background), and the energy `½ ∫V_H ρ`.
///
/// # Errors
/// Refuses a density of the wrong length; propagates transform memory errors
/// and cancellation.
pub fn hartree(
    ctx: &Ctx,
    cell: &Cell,
    grid: &DenseGrid,
    density: &[f64],
) -> Result<(Vec<f64>, f64)> {
    if density.len() != grid.len() {
        return Err(invalid(
            "pw.density",
            "the density must have one value per grid point",
        ));
    }
    let mut coefficients = grid.to_reciprocal(ctx, density)?;
    for (z, &g2) in coefficients.iter_mut().zip(grid.g2()) {
        let factor = if g2 > 0.0 {
            4.0 * std::f64::consts::PI / g2
        } else {
            0.0
        };
        z[0] *= factor;
        z[1] *= factor;
    }
    let potential = grid.to_real(ctx, &coefficients)?;
    let energy = 0.5 * cell.volume() / grid.len() as f64 * reduce::dot(&potential, density);
    Ok((potential, energy))
}

/// The core kinetic-energy density a functional of `τ` is given, by the
/// caller's choice of model.
pub(crate) fn core_kinetic(system: &System, model: Option<CoreKinetic>) -> Option<&[f64]> {
    match model {
        Some(CoreKinetic::Weizsaecker) => system.core_kinetic.as_deref(),
        Some(CoreKinetic::ValenceOnly) | None => None,
    }
}

pub(crate) fn fields(
    ctx: &Ctx,
    system: &System,
    functional: &dyn Functional,
    rho: &[Vec<f64>],
    tau: Option<(&[Vec<f64>], Option<CoreKinetic>)>,
    correct_dipole: bool,
) -> Result<Fields> {
    let grid = &system.grid;
    let total = total_density(rho);
    let dipole_moment = system
        .slab
        .as_ref()
        .map(|slab| dipole::moment(system, slab, &total));
    let (sawtooth, dipole_energy) = match (&system.slab, dipole_moment) {
        (Some(slab), Some(moment)) if correct_dipole => {
            let (potential, energy) = dipole::correction(system, slab, moment);
            (Some(potential), energy)
        }
        _ => (None, 0.0),
    };
    let (hartree_potential, hartree) = hartree(ctx, &system.cell, grid, &total)?;
    let solvent = crate::solvation::evaluate(ctx, system, &total)?;
    let element = system.cell.volume() / grid.len() as f64;
    let local = element * reduce::dot(&system.local, &total);
    // Reached only for a functional the cycle has admitted: a hybrid's exact
    // exchange is applied by the cycle, and the grid holds the rest.
    let xc = match tau {
        None => xc::evaluate_part(
            ctx,
            functional,
            &system.cell,
            grid,
            rho,
            system.core.as_deref(),
        )?,
        Some((tau, model)) => xc::evaluate_kinetic(
            ctx,
            functional,
            &system.cell,
            grid,
            rho,
            tau,
            system.core.as_deref(),
            core_kinetic(system, model),
        )?,
    };
    let mut kinetic_integral = 0.0;
    if let Some((tau, _)) = tau {
        for (v, t) in xc.kinetic_potential.iter().zip(tau) {
            kinetic_integral += element * reduce::dot(v, t);
        }
    }
    let mut hxc_integral = 0.0;
    let effective: Vec<Vec<f64>> = xc
        .potential
        .iter()
        .zip(rho)
        .map(|(v, r)| {
            let mut hxc: Vec<f64> = v
                .iter()
                .zip(&hartree_potential)
                .map(|(a, b)| a + b)
                .collect();
            if let Some(sawtooth) = &sawtooth {
                for (h, z) in hxc.iter_mut().zip(sawtooth) {
                    *h += z;
                }
            }
            if let Some(solvent) = &solvent {
                for (h, v) in hxc.iter_mut().zip(&solvent.potential) {
                    *h += v;
                }
            }
            hxc_integral += element * reduce::dot(&hxc, r);
            hxc.iter().zip(&system.local).map(|(a, b)| a + b).collect()
        })
        .collect();
    Ok(Fields {
        effective,
        xc,
        hartree,
        local,
        hxc_integral,
        kinetic_integral,
        dipole_energy,
        dipole_moment,
        solvation: solvent.map(|s| s.report),
    })
}

/// What the bands of one k point and spin add to the state.
pub(crate) struct BandSums {
    pub(crate) density: Vec<f64>,
    /// Kinetic-energy density; empty unless asked for.
    pub(crate) tau: Vec<f64>,
    pub(crate) kinetic: f64,
    pub(crate) nonlocal: f64,
}

/// Density, kinetic and nonlocal energy of the bands of one k point and spin,
/// each band weighted by `weights` (k weight × degeneracy × occupation), and
/// their kinetic-energy density when `with_tau` is set.
pub(crate) fn band_sums(
    ctx: &Ctx,
    system: &System,
    block: &KBlock,
    vectors: &[Vec<Complex>],
    weights: &[f64],
    with_tau: bool,
) -> Result<BandSums> {
    let grid = &system.grid;
    let sphere = block.sphere();
    let scale = grid.len() as f64;
    let inverse_volume = 1.0 / system.cell.volume();
    let mut density = vec![0.0; grid.len()];
    let mut tau = vec![0.0; if with_tau { grid.len() } else { 0 }];
    let (mut kinetic, mut nonlocal) = (0.0, 0.0);
    for (band, &weight) in vectors.iter().zip(weights) {
        if weight == 0.0 {
            continue;
        }
        ctx.check_cancelled()?;
        let mut field = vec![[0.0, 0.0]; grid.len()];
        for (c, &index) in band.iter().zip(sphere.grid_index()) {
            field[index] = c.to_pair();
        }
        let real = grid.transform(ctx, &field, Direction::Inverse)?;
        let factor = weight * inverse_volume * scale * scale;
        for (d, z) in density.iter_mut().zip(&real) {
            *d += factor * (z[0] * z[0] + z[1] * z[1]);
        }
        if with_tau {
            kinetic::accumulate(ctx, grid, sphere, band, factor, &mut tau)?;
        }
        let mut band_kinetic = 0.0;
        for (c, &t) in band.iter().zip(sphere.kinetic()) {
            band_kinetic += c.norm_sqr() * t;
        }
        kinetic += weight * band_kinetic;
        nonlocal += weight * block.nonlocal_energy(&block.project(band));
    }
    Ok(BandSums {
        density,
        tau,
        kinetic,
        nonlocal,
    })
}

struct Plan {
    electrons: f64,
    polarised: bool,
    bands: usize,
    /// Electron count of each occupation group and the spin channels in it.
    groups: Vec<(f64, Vec<usize>)>,
    moment: f64,
}

fn occupation_plan(system: &System, settings: &Settings) -> Result<Plan> {
    let electrons = system.valence_charge() - settings.charge;
    if !(settings.charge.is_finite() && electrons > 0.0) {
        return Err(invalid(
            "pw.charge",
            "the cell charge must leave a positive, finite electron count",
        ));
    }
    let (polarised, moment, fixed) = match settings.spin {
        Spin::Unpolarised => (false, 0.0, None),
        Spin::Collinear {
            initial_moment,
            fixed_moment,
        } => (true, fixed_moment.unwrap_or(initial_moment), fixed_moment),
        Spin::NonCollinear => {
            return Err(unsupported(
                "non-collinear spin in the collinear cycle scf::run",
                "spinor bands run through qemicore_pw::noncollinear::run, which takes the starting moment vector of every atom; spin–orbit coupling is not available",
            ));
        }
    };
    if !moment.is_finite() || moment.abs() > electrons {
        return Err(invalid(
            "pw.spin",
            "the moment must be finite and no larger than the electron count",
        ));
    }
    let groups = match (polarised, fixed) {
        (false, _) => vec![(electrons, vec![0])],
        (true, Some(m)) => vec![
            (0.5 * (electrons + m), vec![0]),
            (0.5 * (electrons - m), vec![1]),
        ],
        (true, None) => {
            if settings.occupations == Occupations::Fixed {
                return Err(invalid(
                    "pw.spin",
                    "fixed occupations in a polarised run need fixed_moment",
                ));
            }
            vec![(electrons, vec![0, 1])]
        }
    };
    let majority = if polarised {
        0.5 * (electrons + moment.abs())
    } else {
        0.5 * electrons
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    // Positive and bounded by the valence charge of the cell.
    let filled = (majority - 1e-9).ceil().max(1.0) as usize;
    Ok(Plan {
        electrons,
        polarised,
        bands: filled + settings.extra_bands,
        groups,
        moment,
    })
}

/// Warnings, and the approximations whose error is not estimated.
pub(crate) fn check_settings(
    system: &System,
    functional: &dyn Functional,
    settings: &Settings,
) -> Result<(Vec<String>, Vec<String>)> {
    let hybrid = exchange::check(functional)?;
    if settings.mixing.preconditioner == mixing::Preconditioner::Ldos
        && !matches!(settings.spin, Spin::Unpolarised)
    {
        return Err(unsupported(
            "the LDOS preconditioner on a spin-polarised run",
            "it acts on the total density alone and would break the empty-channel guarantee of the magnetisation step; use the Kerker preconditioner",
        ));
    }
    if settings.max_iterations == 0
        || !(settings.energy_tolerance > 0.0 && settings.energy_tolerance.is_finite())
        || !(settings.density_tolerance > 0.0 && settings.density_tolerance.is_finite())
        || !(settings.mixing.alpha > 0.0 && settings.mixing.alpha <= 1.0)
        || !(settings.mixing.kerker >= 0.0 && settings.mixing.kerker.is_finite())
    {
        return Err(invalid(
            "pw.scf",
            "need at least one iteration, positive finite tolerances, a mixing fraction in (0, 1] and a nonnegative Kerker wavevector",
        ));
    }
    let mut warnings = Vec::new();
    let mut omitted = Vec::new();
    if functional.needs_kinetic() {
        check_kinetic(system, functional, settings, &mut warnings, &mut omitted)?;
    }
    if hybrid.is_some() {
        check_hybrid(system, functional, settings, &mut warnings, &mut omitted)?;
    }
    if system.slab.is_some() {
        if settings.charge != 0.0 {
            return Err(unsupported(
                "a charged slab",
                "the uniform background that neutralises a charged cell has no isolated-slab limit, with or without the dipole correction",
            ));
        }
        if !settings.dipole_correction {
            warnings.push(
                "the slab is computed without the dipole correction: its electrostatics is periodic along the open direction".into(),
            );
        }
    }
    if let Some(model) = &settings.solvation {
        warnings.extend(crate::solvation::check(
            system,
            model,
            matches!(settings.spin, Spin::NonCollinear),
            settings.dipole_correction,
            settings.charge,
        )?);
    }
    let cutoff = settings.cutoff.as_hartree();
    for species in &system.species {
        if let Some([low, normal, high]) = species.cutoff_hints
            && cutoff < low
        {
            let message = format!(
                "cutoff {cutoff} Ha is below the pseudopotential source's low hint for {}: {low} Ha (normal {normal}, high {high})",
                species.symbol
            );
            if settings.allow_low_cutoff {
                warnings.push(message);
            } else {
                return Err(unsupported(
                    message,
                    "raise the cutoff, or set allow_low_cutoff to accept an unconverged basis with a warning",
                ));
            }
        }
        if !species.functional.eq_ignore_ascii_case(functional.name()) {
            warnings.push(format!(
                "the {} pseudopotential was generated with {}, the run uses {}",
                species.symbol,
                species.functional,
                functional.name()
            ));
        }
    }
    Ok((warnings, omitted))
}

/// What a hybrid needs acknowledged or refuses outright; the
/// acknowledgement becomes a warning and an omitted error term.
fn check_hybrid(
    system: &System,
    functional: &dyn Functional,
    settings: &Settings,
    warnings: &mut Vec<String>,
    omitted: &mut Vec<String>,
) -> Result<()> {
    let name = functional.name();
    let controls = settings.exchange;
    if controls.max_cycles == 0 || !(controls.tolerance > 0.0 && controls.tolerance.is_finite()) {
        return Err(invalid(
            "pw.exchange",
            "need at least one outer cycle and a positive finite exchange tolerance",
        ));
    }
    if system.slab.is_some() {
        return Err(unsupported(
            format!("hybrid functional {name} for a slab"),
            "the truncated Coulomb kernel of exact exchange assumes a supercell periodic in three directions; use a bulk cell",
        ));
    }
    if settings.hubbard.iter().any(Option::is_some) {
        return Err(unsupported(
            format!("hybrid functional {name} with a Hubbard U"),
            "DFT+U has not been validated with exact exchange",
        ));
    }
    if settings.symmetry == Symmetry::SpaceGroup {
        return Err(unsupported(
            format!("hybrid functional {name} with space-group reduction"),
            "exact exchange needs the occupied states on the full mesh, which this engine rebuilds by time reversal only; use Symmetry::TimeReversal",
        ));
    }
    if matches!(settings.occupations, Occupations::MethfesselPaxton { .. }) {
        return Err(unsupported(
            format!("hybrid functional {name} with Methfessel-Paxton smearing"),
            "negative occupations make the exchange operator indefinite and its compression undefined; use Fermi-Dirac, Gaussian or cold smearing",
        ));
    }
    let mismatched: Vec<&str> = system
        .species
        .iter()
        .filter(|s| !s.functional.eq_ignore_ascii_case(name))
        .map(|s| s.symbol.as_str())
        .collect();
    if !mismatched.is_empty() {
        if !settings.allow_functional_mismatch {
            return Err(unsupported(
                format!(
                    "hybrid functional {name} on the pseudopotentials of {}, which were generated with a semilocal functional",
                    mismatched.join(", ")
                ),
                "a hybrid on semilocal pseudopotentials is common practice and an uncontrolled approximation (no exact exchange with the core); set allow_functional_mismatch to accept it with a warning",
            ));
        }
        warnings.push(format!(
            "{name} is run on pseudopotentials generated with another functional: the exact exchange of valence with core electrons is absent and its error is not estimated here (accepted by allow_functional_mismatch)"
        ));
        omitted.push(exchange::PSEUDOPOTENTIAL_OMISSION.into());
    }
    Ok(())
}

/// What a functional of the kinetic-energy density needs acknowledged or
/// refuses outright; each acknowledgement becomes a warning and an omitted
/// error term.
fn check_kinetic(
    system: &System,
    functional: &dyn Functional,
    settings: &Settings,
    warnings: &mut Vec<String>,
    omitted: &mut Vec<String>,
) -> Result<()> {
    let name = functional.name();
    if system.grid_factor < kinetic::MINIMUM_GRID_FACTOR {
        return Err(unsupported(
            format!(
                "meta-GGA functional {name} on a grid of {} times the density cutoff",
                system.grid_factor
            ),
            "a functional of the kinetic-energy density is integrated on at least the grid of kinetic::MINIMUM_GRID_FACTOR times the density cutoff; see qemicore_pw::kinetic for the measured sensitivity",
        ));
    }
    if functional.minimum_grid().is_some() {
        // The functional itself declares a stiff integrand (it sets a floor on
        // molecular quadratures); what that costs on this grid is measured,
        // not bounded.
        warnings.push(format!(
            "{name} is sensitive to the density grid: its energy per cell was measured to move by 1e-5 to 1e-4 Hartree with density_grid_factor where PBE moves by 1e-8, and to converge several times more slowly with the cutoff; vary both to measure it"
        ));
    }
    if system.slab.is_some() {
        return Err(unsupported(
            format!("meta-GGA functional {name} for a slab"),
            "the dipole-corrected slab has not been validated with a functional of the kinetic-energy density; use a cell periodic in all three directions",
        ));
    }
    if settings.hubbard.iter().any(Option::is_some) {
        return Err(unsupported(
            format!("meta-GGA functional {name} with a Hubbard U"),
            "DFT+U has not been validated with a functional of the kinetic-energy density",
        ));
    }
    for species in &system.species {
        if species.functional.eq_ignore_ascii_case(name) {
            continue;
        }
        if !settings.allow_functional_mismatch {
            return Err(unsupported(
                format!(
                    "meta-GGA functional {name} on the {} pseudopotential, which was generated with {}",
                    species.symbol, species.functional
                ),
                "a meta-GGA on pseudopotentials of another functional is common practice and an uncontrolled approximation; set allow_functional_mismatch to accept it with a warning",
            ));
        }
    }
    if system
        .species
        .iter()
        .any(|s| !s.functional.eq_ignore_ascii_case(name))
    {
        warnings.push(format!(
            "{name} is run on pseudopotentials generated with another functional: an uncontrolled approximation whose error is not estimated here (accepted by allow_functional_mismatch)"
        ));
        omitted.push(kinetic::FUNCTIONAL_MISMATCH_OMISSION.into());
    }
    let cored: Vec<&str> = system
        .species
        .iter()
        .filter(|s| s.has_core())
        .map(|s| s.symbol.as_str())
        .collect();
    if !cored.is_empty() {
        match settings.core_kinetic {
            None => {
                return Err(unsupported(
                    format!(
                        "meta-GGA functional {name} with the nonlinear core correction of {}",
                        cored.join(", ")
                    ),
                    "the pseudopotential carries a model core density but no core kinetic-energy density, which the published treatments read from the data; set core_kinetic to CoreKinetic::Weizsaecker or CoreKinetic::ValenceOnly to choose a stand-in, with a warning",
                ));
            }
            Some(CoreKinetic::Weizsaecker) => warnings.push(format!(
                "the core kinetic-energy density of {} is modelled as the von Weizsaecker kinetic-energy density of its model core density: a stand-in, not a published scheme, whose error is not estimated here",
                cored.join(", ")
            )),
            Some(CoreKinetic::ValenceOnly) => warnings.push(format!(
                "{name} sees the model core density of {} with no core kinetic-energy density: its variable alpha is too low wherever the core density matters and may leave the functional's domain, and the error is not estimated here",
                cored.join(", ")
            )),
        }
        omitted.push(kinetic::CORE_KINETIC_OMISSION.into());
    }
    Ok(())
}

/// The k points and symmetry reduction of a regular mesh.
fn mesh(
    ctx: &Ctx,
    crystal: &Crystal,
    system: &System,
    settings: &Settings,
) -> Result<(Vec<([f64; 3], f64)>, Option<Reduction>)> {
    match settings.symmetry {
        Symmetry::TimeReversal => {
            let mesh = kpoints::build(ctx, crystal, settings.kmesh, &[], true, Length::bohr(1e-6))?;
            Ok((
                mesh.points()
                    .iter()
                    .map(|p| (p.fractional, p.weight))
                    .collect(),
                None,
            ))
        }
        Symmetry::SpaceGroup => {
            let reduction = symmetry::run(ctx, crystal, system.grid.dims(), settings.kmesh)?;
            Ok((reduction.points().to_vec(), Some(reduction)))
        }
    }
}

/// The Fermi-level local density of states `L(r) = Σ w_k g δ_σ(ε − ε_F) |ψ|²`
/// (states per Hartree per Bohr³, summed over spin) of the current bands, for
/// the LDOS preconditioner; zero under fixed occupations.
#[allow(clippy::too_many_arguments)] // The bands, their grouping and the smearing are all inputs.
fn fermi_ldos(
    ctx: &Ctx,
    system: &System,
    blocks: &[KBlock],
    tasks: &[(usize, usize)],
    points: &[([f64; 3], f64)],
    solved: &[davidson::Solution],
    groups: &[(f64, Vec<usize>)],
    fermi_levels: &[f64],
    occupations: Occupations,
    degeneracy: f64,
) -> Result<Vec<f64>> {
    let n = system.grid.len();
    let Some(width) = occupations.width() else {
        return Ok(vec![0.0; n]);
    };
    let level = |spin: usize| -> f64 {
        groups
            .iter()
            .zip(fermi_levels)
            .find(|((_, channels), _)| channels.contains(&spin))
            .map_or(0.0, |(_, &e)| e)
    };
    let parts: Vec<Vec<f64>> = tasks
        .par_iter()
        .enumerate()
        .map(|(t, &(k, s))| {
            let weights: Vec<f64> = solved[t]
                .eigenvalues
                .iter()
                .map(|&e| {
                    let w =
                        points[k].1 * degeneracy * occupations.broadening((e - level(s)) / width)
                            / width;
                    if w.abs() < 1e-14 { 0.0 } else { w }
                })
                .collect();
            Ok(band_sums(ctx, system, &blocks[k], &solved[t].vectors, &weights, false)?.density)
        })
        .collect::<Result<_>>()?;
    let mut ldos = vec![0.0; n];
    for part in parts {
        for (a, b) in ldos.iter_mut().zip(part) {
            *a += b;
        }
    }
    Ok(ldos)
}

fn begin(
    ctx: &Ctx,
    crystal: &Crystal,
    species: Option<&[Species]>,
    functional: &dyn Functional,
    settings: &Settings,
    previous: Option<&Ground>,
) -> Result<Ground> {
    ctx.check_cancelled()?;
    exchange::check(functional)?;
    if matches!(settings.spin, Spin::NonCollinear) {
        return Err(unsupported(
            "non-collinear spin in the collinear cycle scf::run",
            "spinor bands run through qemicore_pw::noncollinear::run, which takes the starting moment vector of every atom; spin–orbit coupling is not available",
        ));
    }
    if species.is_some() && !settings.pseudopotentials.is_standard() {
        return Err(invalid(
            "pseudopotentials",
            "supplied species replace the settings' pseudopotential table; leave the table standard",
        ));
    }
    let chosen: Vec<Species>;
    let species = if species.is_none() && !settings.pseudopotentials.is_standard() {
        let mut numbers: Vec<u32> = crystal.sites().iter().map(|s| s.z).collect();
        numbers.sort_unstable();
        numbers.dedup();
        chosen = numbers
            .iter()
            .map(|&z| Species::selected(ctx, z, settings.pseudopotentials.get(z)))
            .collect::<Result<_>>()?;
        Some(chosen.as_slice())
    } else {
        species
    };
    let system = match species {
        None => System::new_on_grid(
            ctx,
            crystal,
            settings.cutoff,
            settings.reference_lattice,
            settings.density_grid_factor,
        )?,
        Some(species) => {
            let numbers = species
                .iter()
                .map(|s| element::atomic_number(s.symbol.trim()))
                .collect::<Result<Vec<_>>>()?;
            for (i, z) in numbers.iter().enumerate() {
                if numbers[..i].contains(z) {
                    return Err(invalid(
                        "species",
                        "two supplied pseudopotentials are for the same element",
                    ));
                }
            }
            let sites = crystal
                .sites()
                .iter()
                .map(|s| {
                    let index = numbers.iter().position(|&z| z == s.z).ok_or_else(|| {
                        invalid(
                            "species",
                            "a site's element has no supplied pseudopotential",
                        )
                    })?;
                    Ok(Site {
                        species: index,
                        fractional: s.fractional,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            System::with_species_on_grid(
                ctx,
                crystal,
                species.to_vec(),
                sites,
                settings.cutoff,
                settings.reference_lattice,
                settings.density_grid_factor,
            )?
        }
    };
    let (points, reduction) = mesh(ctx, crystal, &system, settings)?;
    solve(
        ctx, system, &points, functional, settings, reduction, previous,
    )
}

/// Run the self-consistent cycle for `crystal` with the bundled
/// pseudopotentials, from the superposition of atomic densities.
///
/// # Errors
/// Refuses hybrids with long-range exact exchange, nonlocal correlation or
/// the kinetic-energy density, any hybrid on mismatched pseudopotentials
/// unless accepted, with space-group reduction, a slab, a Hubbard `U` or
/// Methfessel–Paxton smearing; non-collinear spin (which
/// [`crate::noncollinear::run`] serves), wires and isolated cells,
/// a charged slab, a slab whose density reaches the dipole plane, elements
/// outside the bundled set, a cutoff below the source's low hint unless
/// explicitly allowed, a functional of the kinetic-energy density unless its
/// mismatch with the pseudopotentials is accepted and — for a species with a
/// core correction — a core kinetic-energy model is chosen, such a functional
/// for a slab or with a Hubbard `U`, a density-grid factor outside `[1, 16]`,
/// Hubbard shells the pseudopotentials do not carry,
/// inconsistent electron counts or occupations, more bands than plane waves, a
/// smeared top band occupied beyond [`TOP_BAND_OCCUPATION`], memory exhaustion
/// and cancellation. Non-convergence is not an error: see [`Ground::converged`].
pub fn run(
    ctx: &Ctx,
    crystal: &Crystal,
    functional: &dyn Functional,
    settings: &Settings,
) -> Result<Ground> {
    begin(ctx, crystal, None, functional, settings, None)
}

/// As [`run`], starting from the density, Hubbard occupations and (where the
/// k points, band count and basis allow) wavefunctions of `previous`: the next
/// geometry of a relaxation, the next rung of a convergence ladder, the same
/// cell under a strain at a fixed reference lattice.
///
/// # Errors
/// As [`run`]; also refuses a previous state with a different number of spin
/// channels or a density that does not carry over to a positive charge.
pub fn run_from(
    ctx: &Ctx,
    crystal: &Crystal,
    functional: &dyn Functional,
    settings: &Settings,
    previous: &Ground,
) -> Result<Ground> {
    begin(ctx, crystal, None, functional, settings, Some(previous))
}

/// As [`run`] (or [`run_from`] when `previous` is given), with caller-supplied
/// pseudopotentials in place of the bundled set: every site takes the species
/// whose element symbol names its atomic number. This is how a potential
/// outside the bundled table enters the regular-mesh cycle — a semicore
/// variant, a regenerated or refitted one, read with [`Species::from_document`].
///
/// # Errors
/// As [`run`] and [`run_from`]; also refuses two species for one element, a
/// site whose element has none, and an unknown element symbol.
pub fn run_with_species(
    ctx: &Ctx,
    crystal: &Crystal,
    species: &[Species],
    functional: &dyn Functional,
    settings: &Settings,
    previous: Option<&Ground>,
) -> Result<Ground> {
    begin(ctx, crystal, Some(species), functional, settings, previous)
}

/// As [`run`], for a prepared [`System`] and explicit weighted k points
/// (reciprocal fractional coordinates; weights summing to one).
///
/// # Errors
/// As [`run`]; also refuses an empty k-point list, weights that do not sum to
/// one, a k point with a component along the open direction of a slab,
/// [`Symmetry::SpaceGroup`], which needs the regular mesh of [`run`], and a
/// system built on another density grid than the settings name.
pub fn run_with(
    ctx: &Ctx,
    system: System,
    points: &[([f64; 3], f64)],
    functional: &dyn Functional,
    settings: &Settings,
) -> Result<Ground> {
    if settings.symmetry == Symmetry::SpaceGroup {
        return Err(unsupported(
            "space-group symmetrisation with caller-supplied k points",
            "the reduction is defined for the regular mesh of scf::run; use Symmetry::TimeReversal here",
        ));
    }
    if settings.density_grid_factor.to_bits() != system.grid_factor.to_bits() {
        return Err(invalid(
            "pw.density_grid_factor",
            "the prepared system was built on a different density grid than the settings name",
        ));
    }
    solve(ctx, system, points, functional, settings, None, None)
}

/// A real field of the grid of `old` on the grid of `system`, by its Fourier
/// coefficients, each multiplied by `ratio`. Components beyond either grid's
/// Nyquist planes are dropped.
fn carried_field(
    ctx: &Ctx,
    old: &System,
    system: &System,
    field: &[f64],
    ratio: f64,
) -> Result<Vec<f64>> {
    let grid = &system.grid;
    let (old_dims, dims) = (old.grid.dims(), grid.dims());
    if old_dims == dims {
        return Ok(field.iter().map(|x| x * ratio).collect());
    }
    let coefficients = old.grid.to_reciprocal(ctx, field)?;
    let mut carried = vec![[0.0, 0.0]; grid.len()];
    for (z, n) in coefficients.iter().zip(old.grid.frequency()) {
        let shared = (0..3).all(|a| {
            let doubled = 2 * n[a].unsigned_abs() as usize;
            doubled < old_dims[a] && doubled < dims[a]
        });
        if shared {
            carried[grid.index_of(*n)] = [z[0] * ratio, z[1] * ratio];
        }
    }
    grid.to_real(ctx, &carried)
}

/// The starting density from `previous`: its deformation density — what it
/// has beyond the superposed atomic densities it started from — carried onto
/// the grid of `system`, plus the superposed atomic densities of `system`,
/// scaled to `electrons`. Atoms that moved take their atomic density with
/// them, and a finer grid gets the atomic density's short wavelengths.
fn carried_density(
    ctx: &Ctx,
    system: &System,
    previous: &Ground,
    spins: usize,
    electrons: f64,
) -> Result<Vec<Vec<f64>>> {
    if previous.density.len() != spins {
        return Err(invalid(
            "pw.start",
            "the starting ground state has a different number of spin channels",
        ));
    }
    let old = &previous.system;
    let grid = &system.grid;
    let element = system.cell.volume() / grid.len() as f64;
    let old_element = old.cell.volume() / old.grid.len() as f64;
    let positive = |charge: f64| -> Result<f64> {
        if charge > 0.0 && charge.is_finite() {
            Ok(charge)
        } else {
            Err(invalid(
                "pw.start",
                "the starting density does not integrate to a positive charge",
            ))
        }
    };
    let old_atomic = positive(old_element * reduce::sum(&old.atomic))?;
    let new_atomic = positive(element * reduce::sum(&system.atomic))?;
    // Electrons per cell are what carries over when the volume changes.
    let ratio = old.cell.volume() / system.cell.volume();
    let mut out = Vec::with_capacity(spins);
    for channel in &previous.density {
        // The share of the electrons this channel holds: an empty channel
        // stays exactly empty.
        let share = old_element * reduce::sum(channel) / previous.electrons;
        let deformation: Vec<f64> = channel
            .iter()
            .zip(&old.atomic)
            .map(|(rho, atom)| rho - share * previous.electrons / old_atomic * atom)
            .collect();
        let mut carried = carried_field(ctx, old, system, &deformation, ratio)?;
        for (x, atom) in carried.iter_mut().zip(&system.atomic) {
            *x += share * electrons / new_atomic * atom;
        }
        out.push(carried);
    }
    let charge = positive(out.iter().map(|c| element * reduce::sum(c)).sum())?;
    let scale = electrons / charge;
    for channel in &mut out {
        for x in channel.iter_mut() {
            *x *= scale;
        }
    }
    Ok(out)
}

/// The bands of `previous` as trial vectors, for every `(k, spin)` whose basis
/// contains the old one; `None` where they cannot be reused.
fn carried_vectors(
    points: &[([f64; 3], f64)],
    spins: usize,
    bands: usize,
    blocks: &[KBlock],
    previous: &Ground,
) -> Vec<Option<Vec<Vec<Complex>>>> {
    let tasks = points.len() * spins;
    let same_mesh = previous.kpoints.len() == points.len()
        && previous.density.len() == spins
        && previous
            .kpoints
            .iter()
            .zip(points)
            .all(|(old, new)| (0..3).all(|a| (old.fractional[a] - new.0[a]).abs() < 1e-12));
    if !same_mesh {
        return vec![None; tasks];
    }
    let mut out = Vec::with_capacity(tasks);
    for (k, block) in blocks.iter().enumerate() {
        let sphere = block.sphere();
        let old = previous.blocks[k].sphere();
        let index: HashMap<[i32; 3], usize> = sphere
            .modes()
            .iter()
            .enumerate()
            .map(|(i, n)| (*n, i))
            .collect();
        let places: Option<Vec<usize>> =
            old.modes().iter().map(|n| index.get(n).copied()).collect();
        for s in 0..spins {
            let reusable = places
                .as_ref()
                .filter(|_| previous.vectors[k][s].len() == bands);
            out.push(reusable.map(|places| {
                previous.vectors[k][s]
                    .iter()
                    .map(|band| {
                        let mut vector = vec![Complex::ZERO; sphere.len()];
                        for (c, &place) in band.iter().zip(places) {
                            vector[place] = *c;
                        }
                        vector
                    })
                    .collect()
            }));
        }
    }
    out
}

/// Hubbard quantities of one set of occupation matrices `[spin][shell]`.
struct HubbardTerms {
    /// `E_U`, both spins.
    energy: f64,
    /// `Σ U tr[(½ − n) n]`, the band-energy double counting, both spins.
    double_counting: f64,
    /// `U(½ − n)`, `[spin][shell]`.
    potential: Vec<Vec<Vec<f64>>>,
}

fn hubbard_terms(
    shells: &[SiteShell],
    occupations: &[Vec<Vec<f64>>],
    degeneracy: f64,
) -> HubbardTerms {
    let mut terms = HubbardTerms {
        energy: 0.0,
        double_counting: 0.0,
        potential: Vec::with_capacity(occupations.len()),
    };
    for channel in occupations {
        let mut potentials = Vec::with_capacity(shells.len());
        for (shell, matrix) in shells.iter().zip(channel) {
            let size = 2 * shell.l + 1;
            terms.energy += degeneracy * hubbard::energy(shell.u, matrix, size);
            terms.double_counting += degeneracy * hubbard::double_counting(shell.u, matrix, size);
            potentials.push(hubbard::potential(shell.u, matrix, size));
        }
        terms.potential.push(potentials);
    }
    terms
}

/// The entries of the active shells (nonzero `U`) of `[spin][shell]` matrices, in order.
fn flatten(shells: &[SiteShell], occupations: &[Vec<Vec<f64>>]) -> Vec<f64> {
    occupations
        .iter()
        .flat_map(|channel| {
            channel
                .iter()
                .zip(shells)
                .filter(|(_, shell)| shell.u != 0.0)
                .flat_map(|(matrix, _)| matrix.iter().copied())
        })
        .collect()
}

/// The ground state: one density cycle, or for a hybrid the outer cycle of
/// [`solve_hybrid`] around it.
fn solve(
    ctx: &Ctx,
    system: System,
    points: &[([f64; 3], f64)],
    functional: &dyn Functional,
    settings: &Settings,
    reduction: Option<Reduction>,
    previous: Option<&Ground>,
) -> Result<Ground> {
    if let Some(hybrid) = exchange::check(functional)? {
        return solve_hybrid(
            ctx, system, points, functional, settings, reduction, previous, hybrid,
        );
    }
    solve_inner(
        ctx, system, points, functional, settings, reduction, previous, None,
    )
}

/// The outer cycle of a hybrid (Lin's Algorithm 2): from the bands of the
/// semilocal part alone, repeatedly build the exchange operator of the
/// current bands `Φ`, compress it (or keep it whole), and converge the
/// density with that operator fixed. After each density cycle the full
/// operator of the new bands `Ψ` is applied once, which gives both the
/// exact-exchange energy of `Ψ` and the next operator.
///
/// The reported energy is the hybrid functional of the final bands and
/// density, `E_sl[ρ] + ½ α Σ w ⟨ψ|V_x[Ψ]|ψ⟩`; the inner energy it is
/// compared with is the one of [`solve_inner`] with the operator of the
/// previous bands. Their difference is second order in `Ψ − Φ`.
#[allow(clippy::too_many_arguments)] // As `solve`, with the hybrid's parameters.
#[allow(clippy::too_many_lines)] // One outer cycle read top to bottom.
fn solve_hybrid(
    ctx: &Ctx,
    system: System,
    points: &[([f64; 3], f64)],
    functional: &dyn Functional,
    settings: &Settings,
    reduction: Option<Reduction>,
    previous: Option<&Ground>,
    hybrid: exchange::Hybrid,
) -> Result<Ground> {
    let controls = settings.exchange;
    let fraction = hybrid.fraction;
    // Only the starting bands are taken from the first density cycle, so it
    // stops at loose tolerances. Loosening the later cycles with the outer
    // one was tried and cost cycles: a loosely converged density is a worse
    // start for the next operator.
    let mut start = *settings;
    start.energy_tolerance = settings.energy_tolerance.max(START_ENERGY_TOLERANCE);
    start.density_tolerance = settings.density_tolerance.max(START_DENSITY_TOLERANCE);
    let mut ground = solve_inner(
        ctx, system, points, functional, &start, reduction, previous, None,
    )?;
    let mut history = ground.history.clone();
    let mut cycles: Vec<exchange::Cycle> = Vec::new();
    let mut previous_exchange = f64::NAN;
    loop {
        ctx.check_cancelled()?;
        let occupations: Vec<Vec<Vec<f64>>> = ground
            .kpoints
            .iter()
            .map(|k| k.occupations.clone())
            .collect();
        let occupied = exchange::Occupied::new(
            ctx,
            &ground.system.grid,
            points,
            &ground.blocks,
            &ground.vectors,
            &occupations,
        )?;
        let kernel = match hybrid.omega {
            Some(omega) => exchange::Kernel::screened(omega)?,
            None => exchange::Kernel::spencer_alavi(&ground.system.cell, occupied.points())?,
        };
        let operator = exchange::Exchange::new(kernel, occupied);
        let spins = ground.density.len();
        // W = V_x[Ψ] Ψ for every band of every k point and spin.
        let images: Vec<Vec<Vec<Vec<Complex>>>> = (0..points.len())
            .map(|k| {
                (0..spins)
                    .map(|s| {
                        operator.apply(
                            ctx,
                            &ground.system.grid,
                            &ground.system.cell,
                            s,
                            &ground.blocks[k],
                            &ground.vectors[k][s],
                        )
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<_>>()?;
        let mut fock_energy = 0.0;
        for (k, per_spin) in images.iter().enumerate() {
            for (s, image) in per_spin.iter().enumerate() {
                fock_energy +=
                    weighted_expectation(&ground.vectors[k][s], image, &ground.weights[k][s]);
            }
        }
        let exchange_energy = 0.5 * fraction * fock_energy;
        let semilocal = ground.energies.total - ground.energies.exact_exchange;
        let energy = semilocal + exchange_energy;
        let error = if cycles.is_empty() {
            f64::INFINITY
        } else {
            ground.energies.total - energy
        };
        cycles.push(exchange::Cycle {
            exchange_energy,
            energy,
            error,
            inner_cycles: ground.history.len(),
        });
        let step = (exchange_energy - previous_exchange).abs();
        let converged =
            ground.converged && error.abs() < controls.tolerance && step < controls.tolerance;
        let exhausted = cycles.len() > controls.max_cycles as usize;
        if converged || exhausted || !ground.converged {
            if !converged && ground.converged {
                ground.warnings.push(format!(
                    "exact exchange not converged in {} outer cycles: the last exchange energy moved by {:.3e} Hartree and the inner energy differs from the hybrid one by {error:.3e}",
                    controls.max_cycles,
                    exchange_energy - previous_exchange
                ));
            }
            let energies = &mut ground.energies;
            energies.harris_foulkes += energy - energies.total;
            energies.exact_exchange = exchange_energy;
            energies.total = energy;
            energies.free = energy + energies.entropy;
            energies.zero_width = settings.occupations.zero_width(energy, energies.free);
            ground.converged = converged;
            ground.history = history;
            ground.settings = *settings;
            ground.exchange = Some(exchange::Report {
                fraction,
                kernel,
                application: controls.application,
                cycles,
            });
            return Ok(ground);
        }
        previous_exchange = exchange_energy;
        let fock = match controls.application {
            exchange::Application::Ace => Fock::Ace {
                fraction,
                operators: images
                    .iter()
                    .enumerate()
                    .map(|(k, per_spin)| {
                        per_spin
                            .iter()
                            .enumerate()
                            .map(|(s, image)| exchange::Ace::build(&ground.vectors[k][s], image))
                            .collect::<Result<Vec<_>>>()
                    })
                    .collect::<Result<_>>()?,
                reference: exchange_energy,
            },
            exchange::Application::Full => Fock::Full {
                fraction,
                kernels: ground
                    .blocks
                    .iter()
                    .map(|block| {
                        (0..spins)
                            .map(|s| {
                                operator.kernels(
                                    &ground.system.grid,
                                    &ground.system.cell,
                                    s,
                                    block.sphere().k(),
                                )
                            })
                            .collect::<Result<Vec<_>>>()
                    })
                    .collect::<Result<_>>()?,
                exchange: Box::new(operator),
                reference: exchange_energy,
            },
        };
        drop(images);
        let next = solve_inner(
            ctx,
            ground.system.clone(),
            points,
            functional,
            settings,
            None,
            Some(&ground),
            Some(&fock),
        )?;
        history.extend(next.history.iter().copied());
        ground = next;
    }
}

/// `Σ_n w_n Re⟨ψ_n|image_n⟩`.
fn weighted_expectation(bands: &[Vec<Complex>], images: &[Vec<Complex>], weights: &[f64]) -> f64 {
    let mut total = 0.0;
    for ((band, image), &w) in bands.iter().zip(images).zip(weights) {
        if w != 0.0 {
            total += w * hamiltonian::inner(band, image).re;
        }
    }
    total
}

/// The density cycle. With `fock` the exact-exchange term `α V[Φ]` of fixed
/// orbitals `Φ` is part of the Hamiltonian, and the direct energy is the
/// functional whose derivative that Hamiltonian is:
/// `E_sl[ρ] + Σ w ⟨ψ|α V|ψ⟩ − E_x[Φ]`, which is the hybrid energy when the
/// bands are `Φ`.
#[allow(clippy::too_many_lines)] // One cycle read top to bottom; splitting it would hide the order of the energy terms.
#[allow(clippy::too_many_arguments)] // The problem, its start and the fixed exchange term.
fn solve_inner(
    ctx: &Ctx,
    system: System,
    points: &[([f64; 3], f64)],
    functional: &dyn Functional,
    settings: &Settings,
    reduction: Option<Reduction>,
    previous: Option<&Ground>,
    fock: Option<&Fock>,
) -> Result<Ground> {
    ctx.check_cancelled()?;
    let (mut warnings, omitted) = check_settings(&system, functional, settings)?;
    let system = {
        let mut system = system;
        system.solvent = settings
            .solvation
            .as_ref()
            .map(|model| crate::solvation::prepare(ctx, &system, model, settings.energy_tolerance))
            .transpose()?;
        system
    };
    let plan = occupation_plan(&system, settings)?;
    let weight_sum: f64 = points.iter().map(|p| p.1).sum();
    if points.is_empty()
        || (weight_sum - 1.0).abs() > 1e-9
        || points.iter().any(|p| p.1 <= 0.0 || p.1.is_nan())
    {
        return Err(invalid(
            "pw.kpoints",
            "need at least one k point with positive weights summing to one",
        ));
    }
    if let Some(slab) = &system.slab
        && points
            .iter()
            .any(|(k, _)| (k[slab.axis] - k[slab.axis].round()).abs() > 1e-12)
    {
        return Err(invalid(
            "pw.kpoints",
            "the k points of a slab must have no component along its open direction",
        ));
    }
    if let Some(reduction) = &reduction
        && reduction.operations().len() < reduction.detected()
    {
        warnings.push(format!(
            "{} of the crystal's {} symmetry operations do not map the {:?} FFT grid onto itself and are not used",
            reduction.detected() - reduction.operations().len(),
            reduction.detected(),
            system.grid.dims()
        ));
    }
    let correct_dipole = settings.dipole_correction;
    // A functional of the kinetic-energy density carries τ beside the density
    // through the whole cycle; `None` leaves every step below as it was.
    let core_model = settings.core_kinetic;
    let meta = functional.needs_kinetic();
    let shells = hubbard::resolve(&system, &settings.hubbard)?;
    // Shells of one kind are images of each other under the space group.
    let shell_keys: Vec<(usize, usize, usize)> = shells
        .iter()
        .map(|s| (s.site, s.species * 1_000 + s.orbital, s.l))
        .collect();
    let hubbard_active = shells.iter().any(|s| s.u != 0.0);
    let grid = &system.grid;
    let n = grid.len();
    let spins = if plan.polarised { 2 } else { 1 };
    let degeneracy = if plan.polarised { 1.0 } else { 2.0 };
    let cutoff = settings.cutoff.as_hartree();
    // Basis sizes first: they are cheap, and they let the wavefunction storage
    // be admitted before any projector is expanded.
    let sizes: Vec<usize> = points
        .iter()
        .map(|(k, _)| {
            Sphere::new(ctx, &system.cell, &system.reference, grid, *k, cutoff).map(|s| s.len())
        })
        .collect::<Result<_>>()?;
    let smallest = sizes.iter().copied().min().unwrap_or(0);
    let largest = sizes.iter().copied().max().unwrap_or(0);
    if plan.bands > smallest {
        return Err(invalid(
            "pw.cutoff",
            format!(
                "{} bands requested but a k point has only {smallest} plane waves; raise the cutoff or lower extra_bands",
                plan.bands
            ),
        ));
    }
    let tasks: Vec<(usize, usize)> = (0..points.len())
        .flat_map(|k| (0..spins).map(move |s| (k, s)))
        .collect();
    // Bands and their Davidson workspace, the per-task densities and the grid fields.
    let wavefunction_bytes = (tasks.len() * plan.bands * largest) as u64
        * 16
        * (2 * settings.davidson.subspace_factor as u64 + 3);
    let field_bytes = n as u64 * 8 * (tasks.len() as u64 + 24);
    // With τ: one more field per task, the trial, output and mixed τ and v_τ
    // of each spin with the mixer's history of them, and the three complex
    // gradient components a band holds while it is applied or accumulated.
    let kinetic_bytes = if meta {
        n as u64 * 8 * (tasks.len() as u64 + 6 * spins as u64 + 16)
            + n as u64 * 16 * spins as u64 * (settings.mixing.history as u64 + 1)
    } else {
        0
    };
    let _memory = Reservation::new(ctx, wavefunction_bytes + field_bytes + kinetic_bytes)?;
    let shell_columns: Vec<(usize, usize)> = shells.iter().map(|s| (s.site, s.orbital)).collect();
    let blocks: Vec<KBlock> = points
        .par_iter()
        .map(|(k, _)| {
            let block = KBlock::new(
                ctx,
                &system.cell,
                &system.reference,
                grid,
                *k,
                cutoff,
                &system.species,
                &system.sites,
            )?;
            if shell_columns.is_empty() {
                Ok(block)
            } else {
                block.with_hubbard(
                    ctx,
                    &system.cell,
                    &system.species,
                    &system.sites,
                    &shell_columns,
                )
            }
        })
        .collect::<Result<_>>()?;

    let element = system.cell.volume() / n as f64;
    let mut rho_in: Vec<Vec<f64>> = if let Some(previous) = previous {
        carried_density(ctx, &system, previous, spins, plan.electrons)?
    } else {
        let atomic_charge = element * reduce::sum(&system.atomic);
        if atomic_charge <= 0.0 || atomic_charge.is_nan() {
            return Err(invalid(
                "pw.density",
                "the superposed atomic densities do not integrate to a positive charge",
            ));
        }
        // The starting guess is scaled to the electron count; it is a trial
        // density, not a result.
        let start_scale = plan.electrons / atomic_charge;
        if plan.polarised {
            let fraction = plan.moment / plan.electrons;
            vec![
                system
                    .atomic
                    .iter()
                    .map(|r| 0.5 * (1.0 + fraction) * start_scale * r)
                    .collect(),
                system
                    .atomic
                    .iter()
                    .map(|r| 0.5 * (1.0 - fraction) * start_scale * r)
                    .collect(),
            ]
        } else {
            vec![system.atomic.iter().map(|r| start_scale * r).collect()]
        }
    };
    // The trial kinetic-energy densities: those of the previous state when it
    // has them on this grid (scaled as a kinetic-energy density scales with
    // the volume), otherwise α = 1 of the starting density.
    let mut tau_in: Option<Vec<Vec<f64>>> = if meta {
        let carried = previous
            .filter(|p| p.kinetic_density.len() == spins && p.system.grid.dims() == grid.dims());
        Some(match carried {
            Some(previous) => {
                let ratio = (previous.system.cell.volume() / system.cell.volume()).powf(5.0 / 3.0);
                previous
                    .kinetic_density
                    .iter()
                    .map(|t| t.iter().map(|x| x * ratio).collect())
                    .collect()
            }
            None => kinetic::start(ctx, &system.cell, grid, &rho_in)?,
        })
    } else {
        None
    };
    if let Some(slab) = &system.slab
        && correct_dipole
    {
        // Refused before any diagonalisation when the vacuum is plainly too thin.
        dipole::check_plane(&system, slab, &total_density(&rho_in), true)?;
    }
    // Hubbard occupations `[spin][shell]`: carried over, or the pseudo-atom's
    // filling spread evenly over the shell and the two spins.
    let carried_occupations = previous.filter(|p| {
        p.density.len() == spins
            && p.hubbard.len() == shells.len()
            && p.hubbard
                .iter()
                .zip(&shells)
                .all(|(old, new)| (old.shell.site, old.shell.l) == (new.site, new.l))
    });
    let mut occupations_in: Vec<Vec<Vec<f64>>> = (0..spins)
        .map(|s| {
            shells
                .iter()
                .enumerate()
                .map(|(index, shell)| {
                    if let Some(previous) = carried_occupations {
                        return previous.hubbard[index].matrices[s].clone();
                    }
                    let size = 2 * shell.l + 1;
                    let filling = (shell.atomic_occupation / (2 * size) as f64).clamp(0.0, 1.0);
                    let mut matrix = vec![0.0; size * size];
                    for m in 0..size {
                        matrix[m * size + m] = filling;
                    }
                    matrix
                })
                .collect()
        })
        .collect();

    let mut mixer = Mixer::new(settings.mixing);
    mixer.set_density_components(spins);
    let mut vectors: Vec<Option<Vec<Vec<Complex>>>> = match previous {
        Some(previous) => carried_vectors(points, spins, plan.bands, &blocks, previous),
        None => vec![None; tasks.len()],
    };
    let mut history: Vec<Iteration> = Vec::new();
    let mut tolerance = settings.davidson.tolerance.max(1e-3);
    let mut previous_energy = f64::NAN;
    loop {
        ctx.check_cancelled()?;
        let fields_in = fields(
            ctx,
            &system,
            functional,
            &rho_in,
            tau_in.as_deref().map(|t| (t, core_model)),
            correct_dipole,
        )?;
        let hubbard_in =
            hubbard_active.then(|| hubbard_terms(&shells, &occupations_in, degeneracy));
        let controls = davidson::Controls {
            tolerance,
            ..settings.davidson
        };
        let solved: Vec<davidson::Solution> = tasks
            .par_iter()
            .zip(vectors.par_iter())
            .enumerate()
            .map(|(index, (&(k, s), previous))| {
                let block = &blocks[k];
                let start = match previous {
                    Some(v) => v.clone(),
                    None => davidson::start_vectors(
                        ctx.seed(),
                        index as u64,
                        block.sphere().kinetic(),
                        plan.bands,
                    )?,
                };
                let hubbard_potential = hubbard_in.as_ref().map(|h| h.potential[s].as_slice());
                let kinetic_potential = fields_in.xc.kinetic_potential.get(s).map(Vec::as_slice);
                davidson::run(
                    ctx,
                    &|block_vectors| {
                        let mut images = hamiltonian::apply(
                            ctx,
                            grid,
                            block,
                            &fields_in.effective[s],
                            kinetic_potential,
                            hubbard_potential,
                            block_vectors,
                        )?;
                        if let Some(fock) = fock {
                            let exchange =
                                fock.apply(ctx, grid, &system.cell, k, s, block, block_vectors)?;
                            for (image, x) in images.iter_mut().zip(exchange) {
                                for (a, b) in image.iter_mut().zip(x) {
                                    *a += b;
                                }
                            }
                        }
                        Ok(images)
                    },
                    block.sphere().kinetic(),
                    start,
                    controls,
                )
            })
            .collect::<Result<_>>()?;
        let davidson_converged = solved.iter().all(|s| s.converged);
        let applications: u64 = solved.iter().map(|s| s.applications).sum();

        // Occupations, one Fermi level per group.
        let mut filled: Vec<Vec<f64>> = vec![Vec::new(); tasks.len()];
        let mut fermi_levels = Vec::with_capacity(plan.groups.len());
        let mut entropy = 0.0;
        for (count, channels) in &plan.groups {
            let members: Vec<usize> = (0..tasks.len())
                .filter(|&t| channels.contains(&tasks[t].1))
                .collect();
            let levels: Vec<Vec<f64>> = members
                .iter()
                .map(|&t| solved[t].eigenvalues.clone())
                .collect();
            let weights: Vec<f64> = members
                .iter()
                .map(|&t| points[tasks[t].0].1 * degeneracy)
                .collect();
            let group = occupations::occupy(settings.occupations, &levels, &weights, *count)?;
            fermi_levels.push(group.fermi_level);
            entropy += group.entropy_energy;
            for (&t, f) in members.iter().zip(group.occupations) {
                filled[t] = f;
            }
        }
        if settings.occupations != Occupations::Fixed
            && filled
                .iter()
                .any(|f| f.last().is_some_and(|x| x.abs() > TOP_BAND_OCCUPATION))
        {
            return Err(invalid(
                "pw.extra_bands",
                "the highest band is occupied beyond 1e-4 under this smearing; raise extra_bands",
            ));
        }
        let weights: Vec<Vec<f64>> = tasks
            .iter()
            .zip(&filled)
            .map(|(&(k, _), f)| f.iter().map(|x| points[k].1 * degeneracy * x).collect())
            .collect();
        if settings.mixing.preconditioner == mixing::Preconditioner::Ldos {
            mixer.set_ldos(fermi_ldos(
                ctx,
                &system,
                &blocks,
                &tasks,
                points,
                &solved,
                &plan.groups,
                &fermi_levels,
                settings.occupations,
                degeneracy,
            )?);
        }

        // Output density and band energies: one indexed result per task, folded in order.
        let sums: Vec<BandSums> = tasks
            .par_iter()
            .enumerate()
            .map(|(t, &(k, _))| {
                band_sums(
                    ctx,
                    &system,
                    &blocks[k],
                    &solved[t].vectors,
                    &weights[t],
                    meta,
                )
            })
            .collect::<Result<_>>()?;
        let mut rho_out = vec![vec![0.0; n]; spins];
        let mut tau_out = meta.then(|| vec![vec![0.0; n]; spins]);
        let (mut kinetic, mut nonlocal, mut band_energy) = (0.0, 0.0, 0.0);
        for (t, part) in sums.iter().enumerate() {
            for (total, d) in rho_out[tasks[t].1].iter_mut().zip(&part.density) {
                *total += d;
            }
            if let Some(tau_out) = &mut tau_out {
                for (total, d) in tau_out[tasks[t].1].iter_mut().zip(&part.tau) {
                    *total += d;
                }
            }
            kinetic += part.kinetic;
            nonlocal += part.nonlocal;
            for (w, e) in weights[t].iter().zip(&solved[t].eigenvalues) {
                band_energy += w * e;
            }
        }
        drop(sums);
        // The fixed exchange term: Σ w ⟨ψ|α V|ψ⟩ of the new bands, less the
        // exchange energy of the orbitals that define it.
        let exchange_term = match fock {
            Some(fock) => {
                let parts: Vec<f64> = tasks
                    .par_iter()
                    .enumerate()
                    .map(|(t, &(k, s))| {
                        let images = fock.apply(
                            ctx,
                            grid,
                            &system.cell,
                            k,
                            s,
                            &blocks[k],
                            &solved[t].vectors,
                        )?;
                        Ok(weighted_expectation(
                            &solved[t].vectors,
                            &images,
                            &weights[t],
                        ))
                    })
                    .collect::<Result<_>>()?;
                parts.iter().sum::<f64>() - fock.reference()
            }
            None => 0.0,
        };
        if let Some(reduction) = &reduction {
            for channel in &mut rho_out {
                *channel = reduction.symmetrise(ctx, grid, channel)?;
            }
            // A scalar field like the density: the same operation.
            for channel in tau_out.iter_mut().flatten() {
                *channel = reduction.symmetrise(ctx, grid, channel)?;
            }
        }
        // Output Hubbard occupations: per state, without the spin degeneracy.
        let mut occupations_out: Vec<Vec<Vec<f64>>> = (0..spins)
            .map(|_| {
                shells
                    .iter()
                    .map(|s| vec![0.0; (2 * s.l + 1) * (2 * s.l + 1)])
                    .collect()
            })
            .collect();
        if !shells.is_empty() {
            let parts: Vec<Vec<Vec<f64>>> = tasks
                .par_iter()
                .enumerate()
                .map(|(t, &(k, _))| {
                    let state_weights: Vec<f64> =
                        filled[t].iter().map(|f| points[k].1 * f).collect();
                    hubbard::accumulate(&blocks[k], &solved[t].vectors, &state_weights)
                })
                .collect();
            for (&(_, s), part) in tasks.iter().zip(&parts) {
                for (total, matrix) in occupations_out[s].iter_mut().zip(part) {
                    for (x, m) in total.iter_mut().zip(matrix) {
                        *x += m;
                    }
                }
            }
            if let Some(reduction) = &reduction {
                for channel in &mut occupations_out {
                    *channel = reduction.symmetrise_shells(&shell_keys, channel)?;
                }
            }
        }
        let hubbard_out = hubbard_terms(&shells, &occupations_out, degeneracy);
        let fields_out = fields(
            ctx,
            &system,
            functional,
            &rho_out,
            tau_out.as_deref().map(|t| (t, core_model)),
            correct_dipole,
        )?;
        let ewald = system.ions.energy;
        let total = kinetic
            + fields_out.local
            + nonlocal
            + fields_out.hartree
            + fields_out.xc.energy
            + ewald;
        let total = total + hubbard_out.energy + fields_out.dipole_energy + exchange_term;
        let total = match &fields_out.solvation {
            Some(report) => total + report.total,
            None => total,
        };
        let harris_foulkes =
            band_energy - fields_in.hxc_integral + fields_in.hartree + fields_in.xc.energy + ewald;
        let harris_foulkes = match &fields_in.solvation {
            Some(report) => harris_foulkes + report.total,
            None => harris_foulkes,
        };
        // The band energies hold Σ w ⟨ψ|α V|ψ⟩, the first part of the
        // exchange term, exactly as the direct energy does.
        let harris_foulkes = harris_foulkes - fock.map_or(0.0, Fock::reference);
        let harris_foulkes = harris_foulkes
            + fields_in.dipole_energy
            + hubbard_in
                .as_ref()
                .map_or(0.0, |h| h.energy - h.double_counting);
        // The band energies hold ∫v_τ[in] τ_out; the functional of the inputs
        // has ∫v_τ[in] τ_in removed with the other double counting.
        let harris_foulkes = if meta {
            harris_foulkes - fields_in.kinetic_integral
        } else {
            harris_foulkes
        };
        let difference: Vec<f64> = total_density(&rho_out)
            .iter()
            .zip(&total_density(&rho_in))
            .map(|(a, b)| (a - b).abs())
            .collect();
        let mut density_residual = element * reduce::sum(&difference);
        if plan.polarised {
            let spin_difference: Vec<f64> = (0..n)
                .map(|j| ((rho_out[0][j] - rho_out[1][j]) - (rho_in[0][j] - rho_in[1][j])).abs())
                .collect();
            density_residual = density_residual.max(element * reduce::sum(&spin_difference));
        }
        let (carried_in, carried_out) = if hubbard_active {
            (
                flatten(&shells, &occupations_in),
                flatten(&shells, &occupations_out),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        if let (Some(tau_in), Some(tau_out)) = (&tau_in, &tau_out) {
            // The same bound, in Hartree, on the kinetic-energy densities.
            let difference: Vec<f64> = total_density(tau_out)
                .iter()
                .zip(&total_density(tau_in))
                .map(|(a, b)| (a - b).abs())
                .collect();
            density_residual = density_residual.max(element * reduce::sum(&difference));
            if plan.polarised {
                let spin_difference: Vec<f64> = (0..n)
                    .map(|j| {
                        ((tau_out[0][j] - tau_out[1][j]) - (tau_in[0][j] - tau_in[1][j])).abs()
                    })
                    .collect();
                density_residual = density_residual.max(element * reduce::sum(&spin_difference));
            }
        }
        if hubbard_active {
            let occupation_residual: f64 = carried_in
                .iter()
                .zip(&carried_out)
                .map(|(a, b)| (a - b).abs())
                .sum();
            density_residual = density_residual.max(occupation_residual);
        }
        history.push(Iteration {
            energy: total,
            harris_foulkes,
            density_residual,
            davidson_tolerance: tolerance,
            davidson_converged,
            applications,
        });
        ctx.progress(Some(history.len() as u64), Some(total), None);

        // A delayed continuum is switched on here, and a cycle that ran
        // without it is never the last.
        let settled = crate::solvation::settled(&system, density_residual);
        let met = (total - previous_energy).abs() < settings.energy_tolerance
            && density_residual < settings.density_tolerance
            && settled;
        let tight = tolerance <= settings.davidson.tolerance;
        let converged = met && tight && davidson_converged;
        let exhausted = history.len() >= settings.max_iterations as usize;
        if converged || exhausted {
            if let Some(slab) = &system.slab
                && correct_dipole
            {
                dipole::check_plane(&system, slab, &total_density(&rho_out), false)?;
            }
            let free = total + entropy;
            let energies = Energies {
                kinetic,
                local: fields_out.local,
                alpha_z: plan.electrons * system.alpha_potential(),
                nonlocal,
                hartree: fields_out.hartree,
                xc: fields_out.xc.energy,
                ewald,
                entropy,
                hubbard: hubbard_out.energy,
                dipole: fields_out.dipole_energy,
                exact_exchange: exchange_term,
                solvation: fields_out.solvation.map_or(0.0, |r| r.total),
                total,
                free,
                zero_width: settings.occupations.zero_width(total, free),
                harris_foulkes,
            };
            let magnetisation = plan.polarised.then(|| {
                let m: Vec<f64> = (0..n).map(|j| rho_out[0][j] - rho_out[1][j]).collect();
                let absolute: Vec<f64> = m.iter().map(|x| x.abs()).collect();
                (element * reduce::sum(&m), element * reduce::sum(&absolute))
            });
            let kpoints = (0..points.len())
                .map(|k| KPoint {
                    fractional: points[k].0,
                    weight: points[k].1,
                    eigenvalues: (0..spins)
                        .map(|s| solved[k * spins + s].eigenvalues.clone())
                        .collect(),
                    occupations: (0..spins).map(|s| filled[k * spins + s].clone()).collect(),
                })
                .collect();
            if !converged {
                warnings.push(format!(
                    "self-consistency not reached in {} cycles",
                    history.len()
                ));
            }
            let mut solved = solved.into_iter();
            let vectors = (0..points.len())
                .map(|_| {
                    (0..spins)
                        .filter_map(|_| solved.next().map(|s| s.vectors))
                        .collect()
                })
                .collect();
            let mut band_weights = weights.into_iter();
            let weights = (0..points.len())
                .map(|_| (0..spins).filter_map(|_| band_weights.next()).collect())
                .collect();
            return Ok(Ground {
                converged,
                history,
                energies,
                fermi_levels,
                electrons: plan.electrons,
                magnetisation,
                kpoints,
                density: rho_out,
                warnings,
                omitted,
                dipole: fields_out.dipole_moment,
                hubbard: hubbard::tabulate(&shells, &occupations_out),
                kinetic_density: tau_out.unwrap_or_default(),
                exchange: None,
                solvation: fields_out.solvation,
                kinetic_potential: meta.then_some(fields_out.xc.kinetic_potential),
                settings: *settings,
                blocks,
                vectors,
                weights,
                effective: fields_out.effective,
                xc_potential: fields_out.xc.potential,
                reduction,
                hubbard_potential: hubbard_active.then_some(hubbard_out.potential),
                system,
            });
        }
        previous_energy = total;
        // Tighten the eigensolver with the density residual and never loosen
        // it again. Eigenvector error feeds back into the output density,
        // amplified by the inverse of the smallest gap, so a tolerance that
        // tracks the residual too closely stalls on its own noise: the factor
        // is a thousandth, and it may go below the caller's final tolerance
        // when the density tolerance asks for more than that would deliver.
        // A warm start whose first cycle already finds the density converged
        // needs one confirming cycle at the final tolerance, not a tighter one.
        let confirmed = previous.is_some()
            && history.len() == 1
            && density_residual < settings.density_tolerance;
        tolerance = if met || confirmed {
            tolerance.min(settings.davidson.tolerance)
        } else {
            tolerance.min((1e-3 * density_residual).clamp(1e-12, 1e-3))
        };
        for (slot, solution) in vectors.iter_mut().zip(solved) {
            *slot = Some(solution.vectors);
        }
        // Mix (total, magnetisation) and return to spin densities.
        let pack = |rho: &[Vec<f64>]| -> Vec<Vec<f64>> {
            if rho.len() == 2 {
                vec![
                    total_density(rho),
                    rho[0].iter().zip(&rho[1]).map(|(a, b)| a - b).collect(),
                ]
            } else {
                rho.to_vec()
            }
        };
        // The occupation matrices ride along, weighted in the Pulay metric as
        // a density spread over one cubic Bohr.
        // The kinetic-energy densities are mixed as further components, in
        // the same (total, difference) form and with the same step.
        let mut packed_in = pack(&rho_in);
        let mut packed_out = pack(&rho_out);
        if let (Some(tau_in), Some(tau_out)) = (&tau_in, &tau_out) {
            packed_in.extend(pack(tau_in));
            packed_out.extend(pack(tau_out));
        }
        let (mut mixed, carried_next) = mixer.next_with(
            ctx,
            grid,
            &packed_in,
            &packed_out,
            (&carried_in, &carried_out),
            n as f64 / system.cell.volume(),
        )?;
        let unpack = |mixed: Vec<Vec<f64>>| -> Vec<Vec<f64>> {
            if mixed.len() == 2 {
                vec![
                    mixed[0]
                        .iter()
                        .zip(&mixed[1])
                        .map(|(t, m)| 0.5 * (t + m))
                        .collect(),
                    mixed[0]
                        .iter()
                        .zip(&mixed[1])
                        .map(|(t, m)| 0.5 * (t - m))
                        .collect(),
                ]
            } else {
                mixed
            }
        };
        if tau_in.is_some() {
            tau_in = Some(unpack(mixed.split_off(spins)));
        }
        rho_in = unpack(mixed);
        if hubbard_active {
            let mut next = carried_next.into_iter();
            for channel in &mut occupations_in {
                for (matrix, shell) in channel.iter_mut().zip(&shells) {
                    if shell.u != 0.0 {
                        for x in matrix.iter_mut() {
                            *x = next.next().unwrap_or(*x);
                        }
                    }
                }
            }
        }
    }
}
