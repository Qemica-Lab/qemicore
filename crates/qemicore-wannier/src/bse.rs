//! Excitons and the optical absorption of insulating crystals from the
//! Bethe–Salpeter equation with static screening, at vanishing exciton
//! momentum, in plane waves. **Research track**, not a deliverable.
//!
//! # What is computed
//!
//! The transitions `t = (v, c, k)` from the highest [`Controls::valence`]
//! occupied bands to the lowest [`Controls::conduction`] empty bands at every
//! point `k` of a full Γ-centred mesh (vertical, `q = 0`: the optical
//! excitons), with the Hamiltonian of the static-screening Bethe–Salpeter
//! equation of Rohlfing and Louie (2000) and Onida, Reining and Rubio (2002)
//! in the orbital-pair form of [`qemicore_corr::bse`]:
//!
//! ```text
//! A_{tt'} = (E_ck − E_vk) δ_{tt'} + 2 K^x_{tt'} − K^d_{tt'} ,
//! B_{tt'} =                          2 K̃^x_{tt'} − K̃^d_{tt'} ,
//! K^x_{tt'} = (1/(N_k Ω)) Σ_{G≠0} (4π/|G|²) ρ_t(G)* ρ_t'(G) ,
//! ρ_t(G) = ⟨ψ_vk| exp(−iG·r) |ψ_ck⟩ ,
//! K^d_{tt'} = (1/(N_k Ω)) Σ_{GG'} x^c_G* W_{GG'}(q, ω = 0) x^v_G' ,  q = k − k' ,
//! x^c_G = ⟨ψ_c'k'| exp(−i(q+G)·r) |ψ_ck⟩ ,  x^v_G = ⟨ψ_v'k'| exp(−i(q+G)·r) |ψ_vk⟩ ,
//! ```
//!
//! with `K̃` the same contractions of the pairs `(c, v')` and `(v, c')`. The
//! singlet carries the exchange term twice (spin), the triplet not at all.
//! `E` are quasiparticle energies ([`Levels`]); `W = v + W^c` is the static
//! RPA screened interaction of the Kohn–Sham states, built — as in G₀W₀ and
//! in the molecular BSE — from the mean-field levels: `W^c` is
//! `gw/screened.rs`'s at `ν = 0`, from [`crate::polarisation::run`] and the
//! k·p head and wings of [`crate::head::run`] with the nonlocal commutator,
//! inside the dielectric cutoff [`Controls::cutoff`]; the bare part runs over
//! the kernel sphere [`Controls::kernel_cutoff`].
//!
//! # The `q → 0` terms, as in G₀W₀
//!
//! - **Exchange**: the `G = 0` term is left out (`v̄`): it is the long-range
//!   macroscopic field, which belongs to the longitudinal response and not
//!   to the transverse optical one. Nothing is singular.
//! - **Direct**: the `q + G = 0` term of `W` enters as `ξ_ε x^c_0* x^v_0`,
//!   with `ξ_ε` the Madelung constant of the screened kernel
//!   `4π/(q·ε·q)` of the static macroscopic tensor with local fields — `ξ`
//!   from the bare part plus `ξ_ε − ξ` from the head of `W^c`, exactly the
//!   whole `q = 0` term of `W` that [`crate::gw`] uses with its default
//!   Madelung exchange. Since `x_0 = ⟨u_{n'k}|u_{nk}⟩ = δ_{nn'}`, it is the
//!   attraction `−ξ_ε` on every diagonal element of `A` and nothing in `B`.
//!   The `q = 0` body is averaged over the direction of approach and the
//!   wings are dropped, as in G₀W₀ (their share falls as `1/N_k`).
//!
//! # Solving
//!
//! The Tamm–Dancoff problem (`B = 0`, the default) diagonalises the
//! Hermitian `A`. The full problem, with complex Bloch states, is
//! `σ_z M Z = ω Z` with the Hermitian `M = [[A, B], [B*, A*]]`; for `M`
//! positive definite `M^{1/2} σ_z M^{1/2}` is Hermitian with the same
//! spectrum `±Ω` (`bse/solve.rs`) — the complex form of the molecular
//! module's `(A − B)^{1/2} (A + B) (A − B)^{1/2}`. A non-positive `A` or `M`
//! is refused as an instability. Both are dense: at most
//! [`MAX_TRANSITIONS`] transitions.
//!
//! # Optical absorption
//!
//! The transition dipole along `ê_a` is the length-gauge (position) matrix
//! element `d_t = v_vc(k)/(ε^KS_ck − ε^KS_vk)` from the velocity of
//! [`crate::velocity`], nonlocal commutator included, divided by the
//! Kohn–Sham transition energy: it is what `ρ_t(q)/|q|` tends to (the k·p
//! relation of [`crate::head`]) and it is invariant under a scissor shift
//! (Del Sole and Girlanda 1993) — the velocity of the quasiparticle
//! Hamiltonian is not computed. With the singlet spin factor,
//!
//! ```text
//! ε_M(ω) = 1 + (8π/(N_k Ω)) Σ_s S_s/(ω_s − ω − iη) ,
//! ```
//!
//! over the poles `ω_s = ±Ω_S` with strengths `S = ±|Σ_t A^S_t d_t|²`
//! (Tamm–Dancoff, resonant and antiresonant) or `ω_s |F_s† M^{-1/2} z|²` with
//! `z = (d*, −d)` (full). `ε₂ = Im ε_M` with the Lorentzian broadening `η`
//! is returned for the three Cartesian directions, beside the
//! independent-quasiparticle `ε₂` on the same grid, and the static `ε₁(0)`.
//! With the exchange term alone and the full problem, `ε₁(0)` is the RPA
//! macroscopic dielectric constant with local fields of
//! [`crate::crpa::macroscopic_dielectric`] (tested), since the time-dependent
//! Hartree problem in the transition space and the inversion of the
//! dielectric matrix are the same algebra.
//!
//! # Quasiparticle energies
//!
//! [`Levels::Quasiparticles`] takes a [`crate::gw::GwResult`] on the same
//! mesh. When it holds every state of the window, those energies are used;
//! when it holds only some (the band edges, typically), every valence level
//! of the window is shifted by the mean correction of the computed occupied
//! states and every conduction level by that of the computed empty ones — a
//! two-sided scissor, recorded as [`LevelSource::QuasiparticleShift`].
//! [`Levels::Scissor`] shifts the conduction bands rigidly;
//! [`Levels::KohnSham`] takes the mean-field levels (a validation limit).
//!
//! # Error budget
//!
//! Per exciton, heuristic and partial: **Method** — half the excitonic
//! shift from the dominant transition (static screening from mean-field
//! levels, no dynamical correction), as the molecular module; **KPoint** —
//! `ξ_ε`, the attraction of the `q = 0` cell on this mesh, which falls as
//! `N_k^{-1/3}` only and dominates the binding on a coarse mesh; **Basis** —
//! the change when the outermost multiplets of the transition space are
//! dropped ([`Controls::band_step`]). Omitted by name: the k-mesh, the
//! screening model, the bands of the polarisation and both cutoffs (no
//! ladder), the `q = 0` wings, the error of the quasiparticle levels (which
//! enters `Ω` almost one for one), the pseudopotentials and the broadening.
//!
//! # What is not here
//!
//! - **Metals**, **spin-polarised** ground states and **spin–orbit or
//!   non-collinear** states (the input is the collinear
//!   [`qemicore_pw::scf::Ground`]; spinor ground states have their own type)
//!   are refused by name, as are hybrid, meta-GGA and DFT+U starting points,
//!   slabs and a coarse density grid.
//! - **Finite exciton momentum** (`q ≠ 0`, [`Controls::momentum`]) and
//!   **dynamical screening** of the kernel ([`Screening::Dynamical`]):
//!   refused by name.
//! - An iterative (Haydock or Lanczos) solver, symmetry reduction of the
//!   mesh, a k-mesh ladder, and the longitudinal (electron-energy-loss)
//!   response.
//!
//! # Determinism
//!
//! Pair vectors, screened images and rows are computed in parallel into
//! indexed records and every sum is a serial fold: results are bitwise
//! independent of the thread count (tested).

mod kernel;
mod solve;

use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_corr::gw::METHOD_FRACTION;
use qemicore_pw::{davidson, occupations::Occupations, scf::Ground};
use qemicore_tensor::complex::Complex;

use crate::{
    CMatrix,
    bloch::{self, Bloch},
    frequency::MULTIPLET_TOLERANCE,
    gw::{GwResult, screened},
    head::{self, Macroscopic, Velocities},
    linear::{invalid, numeric, unsupported},
    polarisation::{self, Elements, GAP_FLOOR, OCCUPATION_TOLERANCE, Sphere},
    screen::supercell_madelung,
    velocity,
};

/// Largest number of transitions of the dense problem.
pub const MAX_TRANSITIONS: usize = 1024;

/// Largest relative departure of `A` from Hermiticity, or of `B` from
/// symmetry, before symmetrisation.
pub const HERMITICITY: f64 = 1e-8;

/// Omitted from every budget: the Brillouin-zone sampling.
pub const KPOINT_OMISSION: &str = "k-point sampling of the transition space and of the screening: one Γ-centred mesh, no ladder; exciton binding energies converge slowly with the mesh and on a coarse one are dominated by the q = 0 term";

/// Omitted from every budget: the screening model.
pub const SCREENING_OMISSION: &str = "the screening model: static RPA W(ω = 0) from the Kohn–Sham levels, no dynamical correction of the kernel, no vertex in W";

/// Omitted from every budget: the wings at `q = 0`.
pub const WINGS_OMISSION: &str = "the q = 0 cell beyond the head: the wings of W^c against two different bands (finite, direction-dependent, falling as 1/N_k)";

/// Omitted from every budget: the quasiparticle levels.
pub const LEVELS_OMISSION: &str = "the error of the quasiparticle levels, which enters every exciton energy almost one for one (each gw::Quasiparticle carries its own budget)";

/// Omitted from every budget: the cutoffs and the polarisation bands.
pub const CUTOFF_OMISSION: &str =
    "the dielectric and kernel cutoffs and the bands of the polarisation: not varied here";

/// Omitted from every budget: the pseudopotentials.
pub const PSEUDOPOTENTIAL_OMISSION: &str =
    "norm-conserving pseudopotentials generated for a semilocal functional (common practice)";

/// The kernel of the Hamiltonian.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// `2K^x − K^d`: the singlet excitons, optically active.
    Singlet,
    /// `−K^d`: the triplet excitons, dark (no spectrum).
    Triplet,
    /// `2K^x` alone (`W = 0`): time-dependent Hartree, the RPA with local
    /// fields. A validation limit.
    ExchangeOnly,
    /// No kernel: independent quasiparticle transitions. A validation limit.
    Independent,
}

impl Kernel {
    fn exchange(self) -> f64 {
        match self {
            Self::Singlet | Self::ExchangeOnly => 2.0,
            Self::Triplet | Self::Independent => 0.0,
        }
    }

    fn direct(self) -> bool {
        matches!(self, Self::Singlet | Self::Triplet)
    }

    fn bright(self) -> bool {
        !matches!(self, Self::Triplet)
    }
}

/// The screening of the direct kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Screening {
    /// `W(ω = 0)`: the static-screening BSE.
    Static,
    /// A frequency-dependent kernel: refused by name.
    Dynamical,
}

/// Where the quasiparticle energies of the transitions come from.
#[derive(Debug, Clone, Copy)]
pub enum Levels<'a> {
    /// The Kohn–Sham levels (a validation limit).
    KohnSham,
    /// The Kohn–Sham levels with the conduction bands raised by this many
    /// Hartree.
    Scissor(f64),
    /// A periodic G₀W₀ on the same mesh (see the module docs).
    Quasiparticles(&'a GwResult),
}

/// Where the quasiparticle energies came from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LevelSource {
    /// Kohn–Sham levels.
    KohnSham,
    /// A rigid shift of the conduction bands, Hartree.
    Scissor(f64),
    /// G₀W₀ energies of every state of the window.
    Quasiparticles,
    /// The mean G₀W₀ corrections of the computed occupied and empty states,
    /// applied to every valence and conduction level of the window, Hartree.
    QuasiparticleShift {
        /// Shift of the valence levels.
        valence: f64,
        /// Shift of the conduction levels.
        conduction: f64,
    },
}

/// The frequency grid and broadening of the absorption spectrum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectrumControls {
    /// Lowest frequency, Hartree, non-negative.
    pub start: f64,
    /// Highest frequency, Hartree.
    pub end: f64,
    /// Points, at least two, evenly spaced.
    pub points: usize,
    /// Lorentzian half-width `η`, Hartree, positive.
    pub broadening: f64,
}

impl Default for SpectrumControls {
    fn default() -> Self {
        Self {
            start: 0.0,
            end: 0.5,
            points: 501,
            broadening: 0.005, // 0.14 eV
        }
    }
}

/// What to compute.
#[derive(Debug, Clone, PartialEq)]
pub struct Controls {
    /// Mesh divisions of the full Γ-centred mesh.
    pub mesh: [usize; 3],
    /// Highest occupied bands in the transition space.
    pub valence: usize,
    /// Lowest empty bands in the transition space.
    pub conduction: usize,
    /// Bands of the polarisation that screens `W` (at least the window).
    pub bands: usize,
    /// Dielectric cutoff on `|q+G|²/2`, Hartree.
    pub cutoff: f64,
    /// Cutoff of the bare parts of both kernel terms, Hartree, between the
    /// dielectric and the wavefunction cutoff; `None` takes the
    /// wavefunction cutoff.
    pub kernel_cutoff: Option<f64>,
    /// The kernel.
    pub kernel: Kernel,
    /// Only static screening exists; dynamical is refused.
    pub screening: Screening,
    /// Drop the coupling block `B`.
    pub tamm_dancoff: bool,
    /// Lowest excitons returned.
    pub states: usize,
    /// Mesh point of the exciton momentum; only `0` (optical) exists.
    pub momentum: usize,
    /// The absorption spectrum; `None` skips it.
    pub spectrum: Option<SpectrumControls>,
    /// Also solve with the outermost multiplets of the window dropped and
    /// budget the change.
    pub band_step: bool,
    /// Eigensolver controls of [`run`]; `None` uses the ground state's.
    pub davidson: Option<davidson::Controls>,
    /// How the polarisation's matrix elements are obtained.
    pub elements: Elements,
}

impl Controls {
    /// The defaults for a mesh, a transition space, a polarisation band
    /// count and a dielectric cutoff: singlets, static screening,
    /// Tamm–Dancoff, five excitons, the default spectrum.
    #[must_use]
    pub fn new(
        mesh: [usize; 3],
        (valence, conduction): (usize, usize),
        bands: usize,
        cutoff: f64,
    ) -> Self {
        Self {
            mesh,
            valence,
            conduction,
            bands,
            cutoff,
            kernel_cutoff: None,
            kernel: Kernel::Singlet,
            screening: Screening::Static,
            tamm_dancoff: true, // TDA first
            states: 5,
            momentum: 0,
            spectrum: Some(SpectrumControls::default()),
            band_step: false,
            davidson: None,
            elements: Elements::Automatic,
        }
    }
}

/// One exciton.
#[derive(Debug, Clone)]
pub struct Exciton {
    /// Excitation energy `Ω`, Hartree.
    pub energy: f64,
    /// Mesh point of the dominant transition.
    pub kpoint: usize,
    /// Valence band of the dominant transition.
    pub valence: usize,
    /// Conduction band of the dominant transition.
    pub conduction: usize,
    /// `|X_t|²` of the dominant transition.
    pub weight: f64,
    /// Squared transition dipole along x, y and z, Bohr² (zero for
    /// triplets).
    pub dipole: [f64; 3],
    /// The error budget of `energy`; partial.
    pub budget: Budget,
}

/// The absorption spectrum.
#[derive(Debug, Clone, PartialEq)]
pub struct Spectrum {
    /// Frequencies, Hartree.
    pub frequencies: Vec<f64>,
    /// Lorentzian half-width, Hartree.
    pub broadening: f64,
    /// `ε₂` along x, y and z with the kernel.
    pub interacting: Vec<[f64; 3]>,
    /// `ε₂` of the independent quasiparticle transitions.
    pub independent: Vec<[f64; 3]>,
    /// `ε₁(0)` with the kernel along x, y and z.
    pub static_interacting: [f64; 3],
    /// `ε₁(0)` of the independent transitions.
    pub static_independent: [f64; 3],
}

impl Spectrum {
    /// The lowest frequency at which the direction average of `values`
    /// reaches `fraction` of its maximum on the grid.
    #[must_use]
    pub fn onset(&self, values: &[[f64; 3]], fraction: f64) -> Option<f64> {
        let mean: Vec<f64> = values.iter().map(|v| (v[0] + v[1] + v[2]) / 3.0).collect();
        let top = mean.iter().copied().fold(0.0, f64::max);
        mean.iter()
            .zip(&self.frequencies)
            .find(|(v, _)| **v >= fraction * top)
            .map(|(_, &w)| w)
    }
}

/// What a periodic BSE run produced.
#[derive(Debug, Clone)]
pub struct BseResult {
    /// The lowest excitons, ascending.
    pub excitons: Vec<Exciton>,
    /// The kernel.
    pub kernel: Kernel,
    /// Whether `B` was dropped.
    pub tamm_dancoff: bool,
    /// Transitions.
    pub dimension: usize,
    /// Mesh divisions.
    pub mesh: [usize; 3],
    /// Doubly occupied bands.
    pub occupied: usize,
    /// The bands of the window, `first..end`.
    pub window: (usize, usize),
    /// Where the quasiparticle levels came from.
    pub levels: LevelSource,
    /// The lowest transition energy `E_ck − E_vk` of the window.
    pub quasiparticle_gap: f64,
    /// The same of the Kohn–Sham levels.
    pub kohn_sham_gap: f64,
    /// `quasiparticle_gap − Ω_1`: the binding of the lowest exciton.
    pub binding_energy: f64,
    /// `ξ` of the Born–von Kármán supercell, Hartree.
    pub madelung: f64,
    /// `ξ_ε`, the `q = 0` term of the direct kernel, when it enters.
    pub screened_madelung: Option<f64>,
    /// The static macroscopic dielectric tensor of the screening, when it
    /// enters.
    pub macroscopic: Option<Macroscopic>,
    /// Plane waves of the largest kernel sphere.
    pub kernel_plane_waves: usize,
    /// Relative departure of `A` from Hermiticity (and of `B` from
    /// symmetry) before symmetrisation.
    pub hermiticity: f64,
    /// Lowest eigenvalue of `A` (Tamm–Dancoff) or of `[[A, B], [B*, A*]]`.
    pub stability: f64,
    /// The absorption spectrum, for a bright kernel when requested.
    pub spectrum: Option<Spectrum>,
    /// Largest eigenpair residual of the states, Hartree.
    pub largest_residual: f64,
    /// Conditions the caller should know about.
    pub warnings: Vec<String>,
    /// Approximations whose error is not estimated.
    pub omitted: Vec<String>,
}

/// Refuse what is out of scope by name.
fn check_scope(ground: &Ground, controls: &Controls) -> Result<()> {
    if controls.screening == Screening::Dynamical {
        return Err(unsupported(
            "a dynamically screened periodic BSE kernel",
            "only the static screening W(ω = 0) is implemented",
        ));
    }
    if controls.momentum != 0 {
        return Err(unsupported(
            format!(
                "finite-momentum excitons (q ≠ 0, mesh point {})",
                controls.momentum
            ),
            "only the optical limit q = 0 is implemented",
        ));
    }
    if ground.effective_potential().len() != 1 {
        return Err(unsupported(
            "periodic BSE of a spin-polarised ground state",
            "closed-shell insulators only; run the ground state unpolarised",
        ));
    }
    if ground.exchange.is_some() {
        return Err(unsupported(
            "periodic BSE from a hybrid ground state",
            "the non-self-consistent states would miss the exact-exchange operator; start from LDA or a GGA",
        ));
    }
    if ground.kinetic_potential().is_some() {
        return Err(unsupported(
            "periodic BSE from a meta-GGA ground state",
            "the kinetic-energy-density term is not carried into the non-self-consistent states; start from LDA or a GGA",
        ));
    }
    if ground.hubbard_potential().is_some() {
        return Err(unsupported(
            "periodic BSE from a DFT+U ground state",
            "the Hubbard term is not carried into the non-self-consistent states",
        ));
    }
    let system = ground.system();
    if system.periodic() != [true; 3] {
        return Err(unsupported(
            "periodic BSE of a slab",
            "use a cell periodic in all three directions",
        ));
    }
    if system.grid_factor() < 1.0 {
        return Err(unsupported(
            format!(
                "periodic BSE on a density grid {} of the default",
                system.grid_factor()
            ),
            "pair densities of two states need the grid that holds four times the cutoff",
        ));
    }
    if !matches!(ground.settings().occupations, Occupations::Fixed) {
        return Err(unsupported(
            "periodic BSE of a smeared ground state (a metal)",
            "insulators with fixed occupations only; the intraband screening and Drude term of a metal are not treated",
        ));
    }
    let wavefunction = system.cutoff();
    if !(controls.cutoff.is_finite() && controls.cutoff > 0.0 && controls.cutoff <= wavefunction) {
        return Err(invalid(
            "wannier.bse.cutoff",
            format!(
                "the dielectric cutoff {} Ha must be positive and at most the wavefunction cutoff {wavefunction} Ha",
                controls.cutoff
            ),
        ));
    }
    let kernel = controls.kernel_cutoff.unwrap_or(wavefunction);
    if !(kernel.is_finite() && kernel >= controls.cutoff && kernel <= wavefunction) {
        return Err(invalid(
            "wannier.bse.kernel_cutoff",
            format!(
                "the kernel cutoff {kernel} Ha must lie between the dielectric cutoff {} Ha and the wavefunction cutoff {wavefunction} Ha",
                controls.cutoff
            ),
        ));
    }
    if let Some(s) = controls.spectrum
        && !(s.start.is_finite()
            && s.start >= 0.0
            && s.end.is_finite()
            && s.end > s.start
            && s.points >= 2
            && s.broadening.is_finite()
            && s.broadening > 0.0)
    {
        return Err(invalid(
            "wannier.bse.spectrum",
            format!("{s:?}: needs 0 ≤ start < end, at least two points and a positive broadening"),
        ));
    }
    Ok(())
}

/// The doubly occupied band count of an insulating set; refuse a metal.
fn insulator(bloch: &Bloch) -> Result<usize> {
    let occupied = bloch
        .occupations(0)
        .iter()
        .filter(|&&f| f > 1.0 - OCCUPATION_TOLERANCE)
        .count();
    if occupied == 0 || occupied >= bloch.bands() {
        return Err(invalid(
            "wannier.bse.bands",
            format!(
                "{occupied} full bands of {}: the BSE needs an occupied and an empty band",
                bloch.bands()
            ),
        ));
    }
    let (mut top, mut bottom) = (f64::NEG_INFINITY, f64::INFINITY);
    for k in 0..bloch.kpoints() {
        let filled = bloch.occupations(k).iter().enumerate().all(|(band, &f)| {
            let want = if band < occupied { 1.0 } else { 0.0 };
            (f - want).abs() <= OCCUPATION_TOLERANCE
        });
        if !filled {
            return Err(unsupported(
                format!(
                    "periodic BSE of a metal: the occupations at mesh point {k} are not those of {occupied} full bands"
                ),
                "insulators only",
            ));
        }
        top = top.max(bloch.eigenvalues(k)[occupied - 1]);
        bottom = bottom.min(bloch.eigenvalues(k)[occupied]);
    }
    let gap = bottom - top;
    if gap.is_nan() || gap < GAP_FLOOR {
        return Err(unsupported(
            format!(
                "periodic BSE of a metal or semimetal: the lowest empty level lies {gap:e} Ha above the highest occupied one"
            ),
            "insulators with a gap of at least 1e-6 Ha only",
        ));
    }
    Ok(occupied)
}

/// Whether a boundary below band `band` splits a degenerate multiplet at
/// some mesh point.
fn splits(bloch: &Bloch, band: usize) -> bool {
    band > 0
        && band < bloch.bands()
        && (0..bloch.kpoints()).any(|k| {
            let e = bloch.eigenvalues(k);
            e[band] - e[band - 1] < MULTIPLET_TOLERANCE
        })
}

/// Refuse a boundary that splits a multiplet.
fn check_boundary(bloch: &Bloch, band: usize, what: &str) -> Result<()> {
    if splits(bloch, band) {
        return Err(unsupported(
            format!("a {what} that splits a degenerate multiplet below band {band}"),
            "the transition space and the screening would depend on the gauge inside the multiplet; take one band more or fewer",
        ));
    }
    Ok(())
}

/// The quasiparticle levels of the window, `[k][band − first]`.
fn levels(
    levels: &Levels<'_>,
    bloch: &Bloch,
    occupied: usize,
    (first, end): (usize, usize),
) -> Result<(Vec<Vec<f64>>, LevelSource)> {
    let kohn_sham: Vec<Vec<f64>> = (0..bloch.kpoints())
        .map(|k| bloch.eigenvalues(k)[first..end].to_vec())
        .collect();
    let shifted = |valence: f64, conduction: f64| -> Vec<Vec<f64>> {
        kohn_sham
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(i, &e)| {
                        e + if first + i < occupied {
                            valence
                        } else {
                            conduction
                        }
                    })
                    .collect()
            })
            .collect()
    };
    match *levels {
        Levels::KohnSham => Ok((kohn_sham.clone(), LevelSource::KohnSham)),
        Levels::Scissor(shift) => {
            if !shift.is_finite() {
                return Err(invalid(
                    "wannier.bse.levels",
                    "the scissor shift must be finite",
                ));
            }
            Ok((shifted(0.0, shift), LevelSource::Scissor(shift)))
        }
        Levels::Quasiparticles(gw) => {
            if gw.mesh != bloch.mesh() || gw.occupied != occupied {
                return Err(invalid(
                    "wannier.bse.levels",
                    format!(
                        "the G0W0 result is on the mesh {:?} with {} occupied bands, the states on {:?} with {occupied}",
                        gw.mesh,
                        gw.occupied,
                        bloch.mesh()
                    ),
                ));
            }
            let complete =
                (0..bloch.kpoints()).all(|k| (first..end).all(|band| gw.get(k, band).is_some()));
            if complete {
                let energies = (0..bloch.kpoints())
                    .map(|k| {
                        (first..end)
                            .map(|band| gw.get(k, band).map_or(f64::NAN, |q| q.energy))
                            .collect()
                    })
                    .collect();
                return Ok((energies, LevelSource::Quasiparticles));
            }
            let mean = |empty: bool| -> Option<f64> {
                let shifts: Vec<f64> = gw
                    .quasiparticles
                    .iter()
                    .filter(|q| (q.band >= occupied) == empty)
                    .map(|q| q.energy - q.mean_field)
                    .collect();
                (!shifts.is_empty()).then(|| shifts.iter().sum::<f64>() / shifts.len() as f64)
            };
            match (mean(false), mean(true)) {
                (Some(valence), Some(conduction)) => Ok((
                    shifted(valence, conduction),
                    LevelSource::QuasiparticleShift {
                        valence,
                        conduction,
                    },
                )),
                _ => Err(invalid(
                    "wannier.bse.levels",
                    "the G0W0 result needs at least one occupied and one empty state when it does not hold the whole window",
                )),
            }
        }
    }
}

/// Everything the solve of a window needs.
struct Problem {
    a: CMatrix,
    b: Option<CMatrix>,
    gaps: Vec<f64>,
    dipoles: Vec<[Complex; 3]>,
}

impl Problem {
    /// The problem restricted to the transitions `keep`.
    fn restricted(&self, keep: &[usize]) -> Self {
        let pick = |m: &CMatrix| {
            let mut out = CMatrix::zeros(keep.len(), keep.len());
            for (j, &u) in keep.iter().enumerate() {
                for (i, &t) in keep.iter().enumerate() {
                    out.set(i, j, m.get(t, u));
                }
            }
            out
        };
        Self {
            a: pick(&self.a),
            b: self.b.as_ref().map(pick),
            gaps: keep.iter().map(|&t| self.gaps[t]).collect(),
            dipoles: keep.iter().map(|&t| self.dipoles[t]).collect(),
        }
    }

    fn solve(&self, ctx: &Ctx, bright: bool) -> Result<solve::Solved> {
        let dipoles = bright.then_some(self.dipoles.as_slice());
        match &self.b {
            None => solve::tamm_dancoff(ctx, &self.a, dipoles),
            Some(b) => solve::full(ctx, &self.a, b, dipoles),
        }
    }
}

/// From rows to a matrix, with the relative departure from
/// `M = M†` (`adjoint`) or `M = Mᵀ` and the symmetrised matrix.
fn assemble(rows: &[Vec<Complex>], adjoint: bool) -> (CMatrix, f64) {
    let n = rows.len();
    let mut largest: f64 = 0.0;
    let mut defect: f64 = 0.0;
    let mut out = CMatrix::zeros(n, n);
    for (i, row) in rows.iter().enumerate() {
        for (j, z) in row.iter().enumerate() {
            let partner = if adjoint {
                rows[j][i].conj()
            } else {
                rows[j][i]
            };
            largest = largest.max(z.abs());
            defect = defect.max((*z - partner).abs());
            out.set(i, j, (*z + partner).scale(0.5));
        }
    }
    (out, if largest > 0.0 { defect / largest } else { 0.0 })
}

/// Static-screening BSE excitons and absorption of the insulating,
/// semilocal plane-wave ground state `ground` (see the module docs), with
/// the quasiparticle energies of `levels`.
///
/// # Errors
/// As [`run_with`], and every refusal of [`bloch::run`].
pub fn run(
    ctx: &Ctx,
    ground: &Ground,
    controls: &Controls,
    levels: Levels<'_>,
) -> Result<BseResult> {
    ctx.check_cancelled()?;
    check_scope(ground, controls)?;
    let bands = controls
        .bands
        .max(controls.conduction.saturating_add(controls.valence));
    let bloch = bloch::run(
        ctx,
        ground,
        &bloch::Controls {
            mesh: controls.mesh,
            bands: bands + 1,
            davidson: controls.davidson,
        },
    )?;
    run_with(ctx, ground, &bloch, controls, levels)
}

/// As [`run`], on states `bloch` that [`bloch::run`] computed from `ground`
/// on the mesh `controls.mesh` with at least one band more than
/// `controls.bands` and the window.
///
/// # Errors
/// `QError::Unsupported` for a metal (smeared occupations, a partially
/// filled band or overlapping bands), a spin-polarised, hybrid, meta-GGA,
/// DFT+U or slab ground state, a coarse density grid, a window or band count
/// that splits a degenerate multiplet, dynamical screening, finite exciton
/// momentum and more than [`MAX_TRANSITIONS`] transitions;
/// `QError::InvalidInput` for cutoffs out of order, an empty or oversized
/// window, too few computed bands, states from another mesh, cell or grid,
/// inconsistent quasiparticle levels or a transition that is not positive,
/// an invalid spectrum and a state count outside the problem;
/// `QError::ScfUnstable` when `A` (Tamm–Dancoff) or `[[A, B], [B*, A*]]`
/// (full) is not positive definite; `QError::Numeric` for a Hamiltonian
/// that is not Hermitian to [`HERMITICITY`]. Every refusal of
/// [`polarisation::run`], [`head::run`] and [`velocity::run`], memory and
/// cancellation errors propagate.
#[allow(clippy::too_many_lines)] // Refusals, levels, pairs, screening, blocks, solve, record.
pub fn run_with(
    ctx: &Ctx,
    ground: &Ground,
    bloch: &Bloch,
    controls: &Controls,
    levels_of: Levels<'_>,
) -> Result<BseResult> {
    let ctx = ctx.child("wannier/bse");
    let ctx = &ctx;
    ctx.check_cancelled()?;
    check_scope(ground, controls)?;
    let system = ground.system();
    if bloch.mesh() != controls.mesh
        || bloch.grid() != system.grid().dims()
        || bloch.lattice() != &system.cell().lattice()
        || bloch.atoms().is_none()
    {
        return Err(invalid(
            "wannier.bse.bloch",
            "the states must come from bloch::run on this ground state and on the mesh of the controls",
        ));
    }
    let occupied = insulator(bloch)?;
    let (nv, nc) = (controls.valence, controls.conduction);
    if nv == 0 || nc == 0 || nv > occupied {
        return Err(invalid(
            "wannier.bse.window",
            format!(
                "{nv} valence and {nc} conduction bands: at least one of each, and at most the {occupied} occupied bands"
            ),
        ));
    }
    let (first, end) = (occupied - nv, occupied + nc);
    let kernel = controls.kernel;
    let bands = if kernel.direct() { controls.bands } else { end };
    if bands < end || bloch.bands() <= bands {
        return Err(invalid(
            "wannier.bse.bands",
            format!(
                "{} bands computed, window {first}..{end}, polarisation bands {}: the polarisation must hold the window and one more band must be computed",
                bloch.bands(),
                controls.bands
            ),
        ));
    }
    check_boundary(bloch, first, "transition space")?;
    check_boundary(bloch, end, "transition space")?;
    if kernel.direct() {
        check_boundary(bloch, bands, "polarisation band count")?;
    }
    let count = bloch.kpoints();
    let dimension = count * nv * nc;
    if dimension > MAX_TRANSITIONS {
        return Err(unsupported(
            format!("a dense periodic BSE of {dimension} transitions (ceiling {MAX_TRANSITIONS})"),
            "use fewer bands in the transition space or a smaller mesh",
        ));
    }
    if controls.states == 0 || controls.states > dimension {
        return Err(invalid(
            "wannier.bse.states",
            format!("{} excitons from {dimension} transitions", controls.states),
        ));
    }
    let (energies, source) = levels(&levels_of, bloch, occupied, (first, end))?;
    let mut gaps = Vec::with_capacity(dimension);
    let mut kohn_sham_gaps = Vec::with_capacity(dimension);
    for (k, row) in energies.iter().enumerate() {
        for v in 0..nv {
            for c in nv..nv + nc {
                let gap = row[c] - row[v];
                if !(gap.is_finite() && gap > 0.0) {
                    return Err(invalid(
                        "wannier.bse.levels",
                        format!(
                            "transition {} -> {} at mesh point {k} has the quasiparticle energy {gap:e} Ha",
                            first + v,
                            first + c
                        ),
                    ));
                }
                gaps.push(gap);
                let ks = bloch.eigenvalues(k);
                kohn_sham_gaps.push(ks[first + c] - ks[first + v]);
            }
        }
    }

    let cell = bloch.cell();
    let supercell_volume = count as f64 * cell.volume();
    let madelung = supercell_madelung(ctx, bloch)?;
    let kernel_cutoff = controls.kernel_cutoff.unwrap_or(system.cutoff());
    let spheres: Vec<Sphere> = (0..count)
        .map(|q| polarisation::sphere(bloch, q, kernel_cutoff))
        .collect::<Result<_>>()?;
    let kernel_plane_waves = spheres.iter().map(|s| s.vectors.len()).max().unwrap_or(0);
    let pairs = kernel::pairs(ctx, system.grid(), bloch, (first, end), &spheres)?;

    let (correlation, macroscopic) = if kernel.direct() {
        let pcontrols = polarisation::Controls {
            bands,
            cutoff: controls.cutoff,
            target: Vec::new(),
            elements: controls.elements,
        };
        let polarisation = polarisation::run(ctx, bloch, &pcontrols)?;
        let limit = head::run(ctx, bloch, &pcontrols, Velocities::Pseudopotential)?;
        let macroscopic =
            crate::crpa::macroscopic_dielectric(ctx, &polarisation.points[0], &limit)?;
        let correlation = screened::correlation(ctx, bloch, &polarisation, &limit, madelung)?;
        (Some(correlation), Some(macroscopic))
    } else {
        (None, None)
    };
    let head = correlation.as_ref().map(|c| madelung + c.head);
    let setup = kernel::Setup {
        pairs: &pairs,
        spheres: &spheres,
        correlation: correlation.as_ref(),
        head: head.unwrap_or(madelung),
        supercell_volume,
        exchange: kernel.exchange(),
        direct: kernel.direct(),
        valence: nv,
        conduction: nc,
        gaps: &gaps,
        coupling: !controls.tamm_dancoff,
    };
    let (resonant, coupling) = kernel::blocks(ctx, &setup)?;
    drop(pairs);
    let (a, mut hermiticity) = assemble(&resonant, true);
    let b = if controls.tamm_dancoff {
        None
    } else {
        let (b, defect) = assemble(&coupling, false);
        hermiticity = hermiticity.max(defect);
        Some(b)
    };
    if hermiticity.is_nan() || hermiticity > HERMITICITY {
        return Err(numeric(
            "qemicore_wannier::bse",
            format!(
                "the Bethe-Salpeter Hamiltonian departs from Hermiticity by {hermiticity:e} of its largest element"
            ),
        ));
    }

    // Transition dipoles d_t = v_vc/(ε_c − ε_v), Kohn–Sham levels.
    let mut dipoles = Vec::with_capacity(dimension);
    for k in 0..count {
        let velocity = velocity::run(ctx, bloch, k, end)?;
        let ks = bloch.eigenvalues(k);
        for v in first..occupied {
            for c in occupied..end {
                let element = velocity.element(v, c);
                let gap = ks[c] - ks[v];
                dipoles.push(element.map(|z| z.scale(1.0 / gap)));
            }
        }
    }
    let problem = Problem {
        a,
        b,
        gaps,
        dipoles,
    };
    let solved = problem.solve(ctx, kernel.bright())?;

    // The outermost multiplets dropped.
    let mut warnings = Vec::new();
    let mut omitted = vec![
        KPOINT_OMISSION.to_string(),
        SCREENING_OMISSION.to_string(),
        WINGS_OMISSION.to_string(),
        LEVELS_OMISSION.to_string(),
        CUTOFF_OMISSION.to_string(),
        PSEUDOPOTENTIAL_OMISSION.to_string(),
    ];
    let mut step: Option<Vec<f64>> = None;
    if controls.band_step {
        let lower_end = (occupied + 1..end).rev().find(|&e| !splits(bloch, e));
        let upper_first = (first + 1..occupied).find(|&f| !splits(bloch, f));
        let (new_first, new_end) = (upper_first.unwrap_or(first), lower_end.unwrap_or(end));
        if (new_first, new_end) == (first, end) {
            omitted.push(
                "transition space: no smaller window keeps every multiplet whole, so the band step was not run"
                    .into(),
            );
        } else {
            let keep: Vec<usize> = (0..dimension)
                .filter(|&t| {
                    let v = first + (t / nc) % nv;
                    let c = occupied + t % nc;
                    v >= new_first && c < new_end
                })
                .collect();
            let reduced = problem.restricted(&keep).solve(ctx, kernel.bright())?;
            step = Some(reduced.energies);
        }
    } else {
        omitted.push(
            "transition space: the bands of the window were not varied (Controls::band_step)"
                .into(),
        );
    }
    if controls.spectrum.is_some() && !kernel.bright() {
        warnings.push("triplet excitons are dark: no spectrum is computed".into());
    }

    let quasiparticle_gap = problem.gaps.iter().copied().fold(f64::INFINITY, f64::min);
    let kohn_sham_gap = kohn_sham_gaps.iter().copied().fold(f64::INFINITY, f64::min);
    let mut excitons = Vec::with_capacity(controls.states);
    for s in 0..controls.states {
        let (t, weight) = (0..dimension)
            .map(|t| (t, solved.amplitudes.get(t, s).norm_sqr()))
            .fold((0, -1.0), |best, c| if c.1 > best.1 { c } else { best });
        let energy = solved.energies[s];
        let mut budget = Budget::new();
        budget.push(ErrorTerm {
            source: Some(format!(
                "static-screening BSE: {METHOD_FRACTION} x the excitonic shift from the dominant transition"
            )),
            ..ErrorTerm::symmetric(
                TermKind::Method,
                METHOD_FRACTION * (energy - problem.gaps[t]).abs(),
                ConfidenceBasis::Heuristic,
            )
        });
        if let Some(xi) = head {
            budget.push(ErrorTerm {
                source: Some(
                    "q → 0 cell: the screened Madelung attraction ξ_ε on every diagonal element, its size on this mesh"
                        .into(),
                ),
                ..ErrorTerm::symmetric(TermKind::KPoint, xi.abs(), ConfidenceBasis::Heuristic)
            });
        }
        if let Some(reduced) = &step
            && let Some(&other) = reduced.get(s)
        {
            budget.push(ErrorTerm {
                source: Some(
                    "transition space: the change when the outermost multiplets are dropped, not an extrapolation"
                        .into(),
                ),
                ..ErrorTerm::symmetric(
                    TermKind::Basis,
                    (other - energy).abs(),
                    ConfidenceBasis::Heuristic,
                )
            });
        }
        budget.omitted.clone_from(&omitted);
        excitons.push(Exciton {
            energy,
            kpoint: t / (nv * nc),
            valence: first + (t / nc) % nv,
            conduction: occupied + t % nc,
            weight,
            dipole: solved.dipoles[s],
            budget,
        });
    }
    let spectrum = match controls.spectrum {
        Some(s) if kernel.bright() => {
            let frequencies: Vec<f64> = (0..s.points)
                .map(|i| s.start + (s.end - s.start) * i as f64 / (s.points - 1) as f64)
                .collect();
            let independent = solve::independent(&problem.gaps, &problem.dipoles);
            Some(Spectrum {
                interacting: solve::imaginary_part(
                    &solved.poles,
                    &frequencies,
                    s.broadening,
                    supercell_volume,
                ),
                independent: solve::imaginary_part(
                    &independent,
                    &frequencies,
                    s.broadening,
                    supercell_volume,
                ),
                static_interacting: solve::static_part(&solved.poles, supercell_volume),
                static_independent: solve::static_part(&independent, supercell_volume),
                frequencies,
                broadening: s.broadening,
            })
        }
        _ => None,
    };
    Ok(BseResult {
        binding_energy: quasiparticle_gap - solved.energies[0],
        excitons,
        kernel,
        tamm_dancoff: controls.tamm_dancoff,
        dimension,
        mesh: controls.mesh,
        occupied,
        window: (first, end),
        levels: source,
        quasiparticle_gap,
        kohn_sham_gap,
        madelung,
        screened_madelung: head,
        macroscopic,
        kernel_plane_waves,
        hermiticity,
        stability: solved.stability,
        spectrum,
        largest_residual: bloch.largest_residual(),
        warnings,
        omitted,
    })
}
