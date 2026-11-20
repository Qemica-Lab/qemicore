//! The point-defect pipeline in plane waves: a supercell with one vacancy or
//! substitution, its Kohn–Sham ground state at Γ, the defect's localised
//! orbitals, and the quantum-defect-embedding Hamiltonian over them handed to
//! a solver step — exact diagonalisation by default, any
//! [`Solver`], or the one a [`Registry`] chooses under a crossover
//! [`Verdict`] (Ma, Sheng, Govoni and Galli; Sheng, Vorwerk, Govoni and
//! Galli).
//!
//! # The supercell
//!
//! [`supercell`] repeats a primitive cell, periodic in all three directions,
//! `n₁ × n₂ × n₃` times (image-major, primitive sites in order within each
//! image) and removes or substitutes the copy of one primitive site in the
//! image at the origin; that site's position is the defect's centre. A net
//! charge is accepted: the plane-wave cycle compensates it with a uniform
//! background ([`qemicore_pw::scf::Settings::charge`]), and the monopole
//! image energy it then carries is reported, not applied.
//!
//! # The Kohn–Sham reference
//!
//! [`run`] computes the ground state of that supercell with
//! [`qemicore_pw::scf::run`] at Γ only, unpolarised, with fixed occupations;
//! [`from_ground`] takes such a ground state from elsewhere. Every computed
//! band is put on the grid, `ψ_n(r_j) = Ω^{-½} Σ_G c_G exp(iG·r_j)`, and made
//! real: within each group of bands degenerate to
//! [`DEGENERACY_TOLERANCE`], the real and imaginary parts span a real
//! subspace of the group's dimension (Γ is invariant under time reversal),
//! and its orthonormal basis from the overlap matrix of those parts is used.
//! The overlap's discarded eigenvalues measure how far a group is from that
//! (an error term); a topmost group whose degenerate partners were not
//! computed fails it and is dropped. The Kohn–Sham Hamiltonian over the real
//! orbitals is `H^KS_jl = Σ_n ε_n ⟨f_j|ψ_n⟩⟨ψ_n|f_l⟩`: diagonal between
//! groups, the group's eigenvalues within it.
//!
//! # The active space
//!
//! Each orbital has the localisation factor of Sheng et al. (their Eq. 30),
//! `L_V(f) = ∫_V |f(r)|² dr` over the sphere `V` of
//! [`Settings::radius`] around the defect (periodic images included,
//! summed on the grid), beside its participation volume `1/∫|f|⁴` as a
//! fraction of the cell — the inverse participation ratio, reported and not
//! used for the choice. A group of degenerate orbitals is active when its mean
//! `L_V` reaches [`Settings::threshold`]: the mean does not depend on the
//! basis chosen inside the group, and a group is never split. Lowering the
//! threshold enlarges the active space systematically, which is the point of
//! the criterion.
//!
//! # The effective Hamiltonian
//!
//! Two-body: with `ρ̃_ab(G) = ∫ f_a f_b exp(−iG·r)`,
//!
//! ```text
//! (ab|cd) = (1/Ω) Σ_{G≠0} (4π/G²) ρ̃_ab(G)* ρ̃_cd(G) + ξ ρ̃_ab(0) ρ̃_cd(0) ,
//! ```
//!
//! over the density sphere, with `ξ` the Madelung constant of the supercell
//! lattice ([`qemicore_wannier::interactions::madelung`]): the convention of
//! `qemicore_wannier::interactions`, whose leading `1/L` image error it
//! removes. [`Screening::Bare`] uses `v` itself; [`Screening::Crpa`] and
//! [`Screening::Rpa`] the static screened interaction of [`crate::qdet`],
//! `W = v − Lᵀ M⁻¹ L` over the occupied-to-empty transitions of the computed
//! bands (those internal to the active space left out for cRPA), with
//! Kohn–Sham energies and these pair densities — Ma et al.'s Eq. 6 at
//! `ω = 0` in the space of the computed bands.
//!
//! The transitions have no charge, so that closed form screens every
//! `G ≠ 0` and leaves the `G = 0` term `ξ ρ̃_ab(0) ρ̃_cd(0)` bare: the
//! long-wavelength head of the screened interaction, `4π/(q·ε·q)` as
//! `q → 0`, is not in it. [`Options::head`] set to [`Head::Screened`] puts
//! it in, in the convention of `qemicore_wannier`'s static cRPA: `ξ` is
//! replaced by `ξ_ε = ξ(ε^{-½} Λ)/√det ε`, the Madelung constant of the
//! screened kernel on the supercell lattice `Λ` ([`screened_madelung`]),
//! with `ε` the static macroscopic dielectric tensor of the same
//! transitions that screen — the k·p head and wings of
//! [`qemicore_wannier::head`] with the nonlocal commutator, and local
//! fields from the body of [`qemicore_wannier::polarisation`] inside the
//! wavefunction cutoff, through
//! [`qemicore_wannier::crpa::macroscopic_dielectric`]. The wings that couple
//! the head to the `G ≠ 0` elements are dropped. Since `ρ̃_ab(0) = δ_ab`,
//! the change is `(ξ_ε − ξ) δ_ab δ_cd`: a constant in a sector of fixed
//! particle number, which reaches the excitation energies only through the
//! exchange term of the Hartree–Fock double counting (the occupied active
//! levels move by `ξ_ε − ξ`). With the exact double counting, whose
//! exchange involves only orbitals outside the active space, it changes no
//! excitation energy at all (tested).
//!
//! One-body: the Kohn–Sham Hamiltonian minus the double counting of Ma et
//! al.'s Eq. 11 (Sheng et al.'s Eq. 6), the Hartree and exchange terms of the
//! effective interaction on the active space's own Kohn–Sham density,
//!
//! ```text
//! t_pq = H^KS_pq − Σ_{k ∈ occ ∩ A} [2 W_pqkk − W_pkqk] ,
//! ```
//!
//! which for orbitals that are Kohn–Sham states is exact for the active
//! density matrix `ρ_kl = δ_kl` (per spin) of the occupied active orbitals.
//! It has one checked property ([`reference_fock`]): the Fock matrix of the
//! effective Hamiltonian at the Kohn–Sham determinant is `H^KS`; with no
//! interaction the effective Hamiltonian is `H^KS`, whose states are sums of
//! Kohn–Sham levels. The constant is zero: only energy differences between
//! its states mean anything.
//!
//! That form is approximate for a Kohn–Sham reference: it takes the
//! exchange–correlation potential of the active electrons for the exchange
//! of the effective interaction. [`Options::double_counting`] set to
//! [`DoubleCounting::ExactG0W0`] replaces it, for the constrained
//! interaction, by the exact double counting at the G₀W₀ level (Sheng et
//! al.'s Eq. 26, [`crate::qdet_dc`]):
//!
//! ```text
//! t_pq = H^KS_pq − ⟨p|v_xc|q⟩ − 2 Σ_{k ∈ occ ∩ A} W_pqkk + [ΔΣ_xc]_pq ,
//! ```
//!
//! with `v_xc` the ground state's own exchange–correlation potential on the
//! grid (nonlinear core correction included) and `ΔΣ_xc` the G₀W₀
//! self-energy with the intermediate states restricted to the bands outside
//! the active space: bare exchange with the occupied ones, and the
//! correlation part from the RPA excitations of **all** transitions of the
//! computed bands, in closed form and evaluated at the quasiparticle
//! energies of the active orbitals (their Eq. 29). With every computed band
//! active this leaves `H^KS − v_xc − V_H`, the kinetic and ionic
//! Hamiltonian in the band space — which the Hartree–Fock form does not —
//! and the test measures its occupied trace against the plane-wave engine's
//! own kinetic, local and nonlocal energies. The bare effective Hamiltonian
//! keeps the Hartree–Fock form.
//!
//! # The states
//!
//! As [`crate::qdet`]: the `S_z = 0` sector of the active electrons, the
//! lowest [`Settings::states`] with `⟨S²⟩`, a multiplicity and the vertical
//! excitation energy, for the bare interaction always and for the screened
//! one when asked. [`Step`] says who solves: exact diagonalisation
//! ([`qemicore_wannier::active_ed`]), a given solver — the quantum Krylov
//! solver of `qemicore_estim` is passed in from above this crate — or a
//! registry under a verdict, whose choice (and any fallback) is recorded.
//! [`Options::spin_flips`] adds the sectors `S_z = 1, …` of both
//! Hamiltonians, solved by the same step: the triplets (and higher) alone,
//! with the energies they have in the `S_z = 0` sector and the excitation
//! energies measured from its lowest state.
//!
//! # What is not here
//!
//! Open-shell defects: an odd electron count, a spin-polarised or smeared
//! reference, or a partly filled degenerate group is refused by name — a
//! neutral vacancy that leaves one electron needs an unrestricted reference
//! this pipeline does not have. k-point sampling of the supercell (Γ only),
//! slabs and wires. Screening, and the self-energy of the exact double
//! counting, by bands beyond those computed (both are truncated at the top
//! computed band, a named term), the wings that couple the
//! long-wavelength head of the screening to its body, and any screening of
//! the `G = 0` term inside the quasiparticle energies of the exact double
//! counting (bare there); frequency dependence of the effective interaction. Finite-size corrections of
//! a charged cell beyond reporting the monopole term. Wannierisation or any
//! other rotation of the defect orbitals: the active orbitals are Kohn–Sham
//! states. A [`crate::pipeline::QuantumRegion`], whose orbitals are
//! atomic-orbital coefficients: the effective Hamiltonian is returned as an
//! [`ActiveHamiltonian`] instead. Structural relaxation around the defect.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::Length;
use qemicore_common::{QError, Result};
use qemicore_corr::active::ActiveHamiltonian;
use qemicore_corr::casci::Sector;
use qemicore_dft::functional::Functional;
use qemicore_pbc::{Crystal, Lattice, Site};
use qemicore_pw::corrections;
use qemicore_pw::occupations::Occupations;
use qemicore_pw::scf::{self, Ground, Spin};
use qemicore_pw::species::Species;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::fft::Direction;
use qemicore_tensor::linalg;
use qemicore_tensor::reduce;
use qemicore_tensor::workspace::Reservation;
use qemicore_wannier::active_ed::ExactDiagonalisation;
use qemicore_wannier::head::Velocities;
use qemicore_wannier::interactions;
use qemicore_wannier::solver::{Choice, Problem, Registry, Solution, Solver, Verdict};
use qemicore_wannier::{bloch, crpa, head, polarisation};
use rayon::prelude::*;

use crate::lattice::{Basis, ErrorTerm};
use crate::linear::{self, mebibytes};
use crate::qdet::{self, DoubleCounting, ExactDoubleCounting, Screening, Solved, SpinSector};
use crate::qdet_dc::{self, Input};
use crate::solve;

/// Most atoms in a supercell.
pub const MAX_SUPERCELL_ATOMS: usize = 512;

/// Largest difference of two Kohn–Sham eigenvalues, in Hartree, that puts
/// them in one degenerate group.
pub const DEGENERACY_TOLERANCE: f64 = 1e-6;

/// Largest discarded overlap eigenvalue at which a group of Γ states is
/// accepted as spanning a real subspace of its own dimension.
pub const REALITY_TOLERANCE: f64 = 1e-6;

/// Largest departure of an occupation from zero or one that still counts as
/// a closed-shell filling.
pub const OCCUPATION_TOLERANCE: f64 = 1e-10;

/// What happens at the defect site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DefectKind {
    /// The atom is removed.
    Vacancy,
    /// The atom is replaced by another element.
    Substitution {
        /// Atomic number of the substituent.
        z: u32,
    },
}

/// A point defect in a supercell of a primitive cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Defect {
    /// Vacancy or substitution.
    pub kind: DefectKind,
    /// Index of the primitive cell's site whose copy in the image at the
    /// origin is the defect.
    pub site: usize,
    /// Repetitions of the primitive cell along its three lattice vectors.
    pub supercell: [u32; 3],
    /// Net charge of the supercell, in elementary charges.
    pub charge: i32,
}

/// A supercell holding one point defect.
#[derive(Debug)]
pub struct DefectCell {
    /// The supercell with the defect.
    pub crystal: Crystal,
    /// The defect: what, where and in which charge state.
    pub defect: Defect,
    /// Cartesian position of the defect site, in Bohr.
    pub centre: [f64; 3],
    /// Atomic number of the host atom at the site.
    pub host: u32,
    /// Valence electrons of the bundled pseudopotentials minus the charge.
    pub electrons: f64,
}

/// Who solves the effective Hamiltonians.
#[derive(Clone, Copy)]
pub enum Step<'a> {
    /// The classical default: exact diagonalisation
    /// ([`qemicore_wannier::active_ed`]).
    Exact,
    /// This solver.
    Solver(&'a dyn Solver),
    /// The solver `registry` selects under `verdict`, falling back to its
    /// classical default when a quantum solver refuses.
    Routed {
        /// The solvers.
        registry: &'a Registry<'a>,
        /// The crossover verdict.
        verdict: &'a Verdict,
    },
}

/// Settings of the pipeline after the supercell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The plane-wave ground state: Γ only (a `[1, 1, 1]` Γ-centred mesh),
    /// unpolarised, fixed occupations. Its charge is the defect's; a
    /// different nonzero charge here is refused.
    pub scf: scf::Settings,
    /// Radius of the sphere `V` around the defect, in Bohr.
    pub radius: f64,
    /// Smallest mean localisation factor of an active group, in `(0, 1]`.
    pub threshold: f64,
    /// The interaction of the screened effective Hamiltonian.
    pub screening: Screening,
    /// Lowest states returned.
    pub states: usize,
}

impl Settings {
    /// Γ-only plane-wave settings at `cutoff` Hartree with eight empty bands
    /// for the screening, a 3 Bohr sphere, a threshold of one half, the
    /// constrained-RPA interaction and four states.
    #[must_use]
    pub fn new(cutoff: f64) -> Self {
        let mut scf = scf::Settings::new(qemicore_common::units::Energy::hartree(cutoff), [1; 3]);
        scf.extra_bands = 8;
        Self {
            scf,
            radius: 3.0,
            threshold: 0.5,
            screening: Screening::Crpa,
            states: 4,
        }
    }
}

/// Largest difference, in Hartree, between a level of the ground state and
/// the same level of the states the dielectric tensor of [`Head::Screened`]
/// is computed from.
pub const HEAD_LEVEL_TOLERANCE: f64 = 1e-5;

/// The `G = 0` term of the screened interaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Head {
    /// The Madelung constant `ξ` of the supercell, as for the bare
    /// interaction: the long-wavelength limit is not screened.
    #[default]
    Bare,
    /// The Madelung constant `ξ_ε` of the screened kernel `4π/(q·ε·q)`, with
    /// `ε` the static macroscopic dielectric tensor of the transitions that
    /// screen (see the module docs).
    Screened,
}

/// Choices beyond [`Settings`], each of whose defaults reproduces [`run`]
/// and [`from_ground`] bit for bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// The double counting of the screened effective Hamiltonian; the bare
    /// one keeps the Hartree–Fock form.
    pub double_counting: DoubleCounting,
    /// The `G = 0` term of the screened interaction.
    pub head: Head,
    /// Sectors of nonzero spin projection solved beside `S_z = 0` for both
    /// effective Hamiltonians: with `k` here, `S_z = 1, …, k`
    /// ([`crate::qdet::Options::spin_flips`]).
    pub spin_flips: usize,
}

// Written out so the card can bind each default to a literal.
#[allow(clippy::derivable_impls)]
impl Default for Options {
    fn default() -> Self {
        Self {
            double_counting: DoubleCounting::HartreeFock,
            head: Head::Bare,
            spin_flips: 0, // the S_z = 0 sector alone
        }
    }
}

/// The long-wavelength limit of the screening, from [`Head::Screened`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScreenedHead {
    /// The static macroscopic dielectric tensor of the screening
    /// transitions, local fields included, Cartesian.
    pub tensor: [[f64; 3]; 3],
    /// The same without local fields.
    pub without_local_fields: [[f64; 3]; 3],
    /// Eigenvalues of `tensor`, ascending.
    pub principal: [f64; 3],
    /// The Madelung constant `ξ` of the supercell, in Hartree: the `G = 0`
    /// term of the bare interaction.
    pub bare: f64,
    /// `ξ_ε`, the Madelung constant of `4π/(q·ε·q)` on the supercell: the
    /// `G = 0` term of the screened interaction.
    pub screened: f64,
    /// The dielectric cutoff of the local fields, in Hartree.
    pub cutoff: f64,
    /// Transitions that entered the tensor.
    pub transitions: usize,
}

/// What the pipeline produced.
#[derive(Debug, Clone)]
pub struct DefectQdet {
    /// Atoms in the supercell.
    pub atoms: usize,
    /// Net charge of the supercell.
    pub charge: f64,
    /// Cartesian centre of the defect, in Bohr.
    pub centre: [f64; 3],
    /// The ground state's total energy, in Hartree.
    pub total_energy: f64,
    /// `H^KS_nn` of every real orbital kept: the Kohn–Sham levels at Γ.
    pub levels: Vec<f64>,
    /// Doubly occupied orbitals.
    pub occupied: usize,
    /// The localisation factor `L_V` of every orbital kept.
    pub localisation: Vec<f64>,
    /// `1/∫|f|⁴` of every orbital kept, as a fraction of the cell volume.
    pub participation: Vec<f64>,
    /// The degenerate groups, as ranges of orbital indices.
    pub groups: Vec<std::ops::Range<usize>>,
    /// The active orbitals, ascending.
    pub active: Vec<usize>,
    /// Electrons in the active space.
    pub electrons: usize,
    /// `H^KS` over the active orbitals.
    pub kohn_sham: Matrix<f64>,
    /// The bare effective Hamiltonian and its states.
    pub bare: Solved,
    /// The screened one, when screening was asked for.
    pub screened: Option<Solved>,
    /// Transitions that screened.
    pub screening_transitions: usize,
    /// The long-wavelength limit of the screening, when the head was
    /// screened.
    pub head: Option<ScreenedHead>,
    /// The solver selections, bare first, when a registry chose.
    pub choices: Vec<Choice>,
    /// The typed terms, as listed in the module docs.
    pub errors: Vec<ErrorTerm>,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn unsupported(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.into()),
    }
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "embed/qdet_pw".into(),
        message,
    }
}

/// The supercell of `primitive` holding `defect`.
///
/// # Errors
/// [`QError::Unsupported`] for a primitive cell that is not periodic in all
/// three directions, a supercell above [`MAX_SUPERCELL_ATOMS`] and an element
/// without a bundled pseudopotential; [`QError::InvalidInput`] for a zero
/// repetition, a site out of range, a substitution by the host element and a
/// vacancy that leaves no atom; whatever the crystal refuses;
/// [`QError::Cancelled`].
pub fn supercell(ctx: &Ctx, primitive: &Crystal, defect: &Defect) -> Result<DefectCell> {
    ctx.check_cancelled()?;
    if primitive.periodic() != [true; 3] {
        return Err(unsupported(
            "a point defect in a cell that is not periodic in all three directions".into(),
            "slabs and wires have no defect pipeline here",
        ));
    }
    let sites = primitive.sites();
    let host = sites
        .get(defect.site)
        .ok_or_else(|| {
            invalid(
                "embed.qdet_pw.defect.site",
                format!(
                    "site {} of a primitive cell with {} sites",
                    defect.site,
                    sites.len()
                ),
            )
        })?
        .z;
    if defect.supercell.contains(&0) {
        return Err(invalid(
            "embed.qdet_pw.defect.supercell",
            "every repetition must be at least one".into(),
        ));
    }
    let images: usize = defect.supercell.iter().map(|&n| n as usize).product();
    let atoms = images.saturating_mul(sites.len());
    if atoms > MAX_SUPERCELL_ATOMS {
        return Err(unsupported(
            format!("a supercell of {atoms} atoms; the ceiling is {MAX_SUPERCELL_ATOMS}"),
            "use fewer repetitions",
        ));
    }
    match defect.kind {
        DefectKind::Substitution { z } if z == host => {
            return Err(invalid(
                "embed.qdet_pw.defect.kind",
                format!("substituting element {z} by itself is not a defect"),
            ));
        }
        DefectKind::Vacancy if atoms == 1 => {
            return Err(invalid(
                "embed.qdet_pw.defect.kind",
                "a vacancy in a one-atom supercell leaves no atom".into(),
            ));
        }
        _ => {}
    }
    let n = defect.supercell.map(f64::from);
    let vectors = primitive.lattice().vectors_bohr();
    let lattice = Lattice::new(std::array::from_fn(|i| {
        vectors[i].map(|x| Length::bohr(x * n[i]))
    }))?;
    let mut out = Vec::with_capacity(atoms);
    let mut centre = [0.0; 3];
    for i in 0..defect.supercell[0] {
        for j in 0..defect.supercell[1] {
            for k in 0..defect.supercell[2] {
                ctx.check_cancelled()?;
                let shift = [f64::from(i), f64::from(j), f64::from(k)];
                for (index, site) in sites.iter().enumerate() {
                    let fractional: [f64; 3] =
                        std::array::from_fn(|a| (site.fractional[a] + shift[a]) / n[a]);
                    let at_defect = index == defect.site && (i, j, k) == (0, 0, 0);
                    if at_defect {
                        let point = lattice.cartesian(fractional)?;
                        centre = [point.x, point.y, point.z];
                        match defect.kind {
                            DefectKind::Vacancy => continue,
                            DefectKind::Substitution { z } => {
                                out.push(Site { z, fractional });
                                continue;
                            }
                        }
                    }
                    out.push(Site {
                        z: site.z,
                        fractional,
                    });
                }
            }
        }
    }
    let crystal = Crystal::new(ctx, lattice, [true; 3], out)?;
    let mut valence = 0.0;
    for site in crystal.sites() {
        valence += Species::bundled(ctx, site.z)?.z_valence;
    }
    Ok(DefectCell {
        crystal,
        defect: *defect,
        centre,
        host,
        electrons: valence - f64::from(defect.charge),
    })
}

/// The Fock matrix of `hamiltonian` at the closed-shell determinant of its
/// first `pairs` orbitals, `t_pq + Σ_{k<pairs} [2 W_pqkk − W_pkqk]`: for an
/// effective Hamiltonian of this module, the Kohn–Sham Hamiltonian it was
/// built from.
#[must_use]
pub fn reference_fock(hamiltonian: &ActiveHamiltonian, pairs: usize) -> Matrix<f64> {
    let m = hamiltonian.one_body.rows();
    let w = &hamiltonian.two_body;
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;
    let mut fock = Matrix::zeros(m, m);
    for p in 0..m {
        for q in 0..m {
            let mut mean_field = 0.0;
            for k in 0..pairs {
                mean_field += 2.0 * w[at(p, q, k, k)] - w[at(p, k, q, k)];
            }
            fock.set(p, q, hamiltonian.one_body.get(p, q) + mean_field);
        }
    }
    fock
}

/// The one-body term `t = H^KS − Σ_{k<pairs} [2 W_pqkk − W_pkqk]` over `m`
/// active orbitals, the first `pairs` of them doubly occupied: the
/// Kohn–Sham Hamiltonian less the double counting of Ma et al.'s Eq. 11.
///
/// # Errors
/// [`QError::InvalidInput`] when the shapes disagree.
pub fn effective_one_body(
    kohn_sham: &Matrix<f64>,
    interaction: &[f64],
    pairs: usize,
) -> Result<Matrix<f64>> {
    let m = kohn_sham.rows();
    if kohn_sham.cols() != m || interaction.len() != m * m * m * m || pairs > m {
        return Err(invalid(
            "embed.qdet_pw.one_body",
            format!(
                "a square Kohn-Sham block, m^4 interaction elements and at most m occupied \
                 orbitals are needed (m = {m}, {} elements, {pairs} occupied)",
                interaction.len()
            ),
        ));
    }
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;
    let mut one_body = Matrix::zeros(m, m);
    for p in 0..m {
        for q in 0..m {
            let mut mean_field = 0.0;
            for k in 0..pairs {
                mean_field += 2.0 * interaction[at(p, q, k, k)] - interaction[at(p, k, q, k)];
            }
            one_body.set(p, q, kohn_sham.get(p, q) - mean_field);
        }
    }
    Ok(linear::symmetrized(&one_body))
}

/// Supercell, Kohn–Sham ground state at Γ with `functional`, and quantum
/// defect embedding of `defect` in `primitive`, solved by `step`.
///
/// # Errors
/// As [`supercell`] and [`from_ground`]; [`QError::Unsupported`] for an odd
/// electron count and plane-wave settings that are not Γ-only, unpolarised
/// and fixed-occupation; [`QError::InvalidInput`] for a plane-wave charge
/// that is not the defect's; whatever the plane-wave cycle refuses.
pub fn run(
    ctx: &Ctx,
    primitive: &Crystal,
    defect: &Defect,
    functional: &dyn Functional,
    settings: &Settings,
    step: Step<'_>,
) -> Result<DefectQdet> {
    run_with(
        ctx,
        primitive,
        defect,
        functional,
        settings,
        &Options::default(),
        step,
    )
}

/// [`run`] with the choices of [`Options`].
///
/// # Errors
/// As [`run`] and [`from_ground_with`].
pub fn run_with(
    ctx: &Ctx,
    primitive: &Crystal,
    defect: &Defect,
    functional: &dyn Functional,
    settings: &Settings,
    options: &Options,
    step: Step<'_>,
) -> Result<DefectQdet> {
    let cell = supercell(ctx, primitive, defect)?;
    closed_shell(cell.electrons)?;
    reference_settings(&settings.scf)?;
    let charge = f64::from(defect.charge);
    if settings.scf.charge != 0.0 && settings.scf.charge.to_bits() != charge.to_bits() {
        return Err(invalid(
            "embed.qdet_pw.scf.charge",
            format!(
                "the plane-wave charge {} is not the defect's {}",
                settings.scf.charge, defect.charge
            ),
        ));
    }
    let mut scf_settings = settings.scf;
    scf_settings.charge = charge;
    let ground = scf::run(ctx, &cell.crystal, functional, &scf_settings)?;
    from_ground_with(ctx, &cell, &ground, settings, options, step)
}

fn closed_shell(electrons: f64) -> Result<()> {
    let pairs = 0.5 * electrons;
    if (pairs - pairs.round()).abs() > 1e-9 || electrons <= 0.0 {
        return Err(unsupported(
            format!(
                "quantum defect embedding of a supercell with {electrons} electrons: an \
                 open-shell defect"
            ),
            "needs a spin-polarised reference, which this pipeline does not have; choose \
             the charge state with an even electron count",
        ));
    }
    Ok(())
}

fn reference_settings(settings: &scf::Settings) -> Result<()> {
    let mesh = settings.kmesh;
    if mesh.divisions != [1; 3] || mesh.half_shift != [false; 3] {
        return Err(unsupported(
            format!(
                "quantum defect embedding with the k mesh {:?}",
                mesh.divisions
            ),
            "the supercell is sampled at Γ only; enlarge the supercell instead",
        ));
    }
    if settings.spin != Spin::Unpolarised {
        return Err(unsupported(
            "quantum defect embedding from a spin-polarised or non-collinear reference".into(),
            "open-shell defects are not implemented",
        ));
    }
    if settings.occupations != Occupations::Fixed {
        return Err(unsupported(
            "quantum defect embedding from a smeared reference".into(),
            "a closed-shell active space needs fixed occupations",
        ));
    }
    Ok(())
}

/// Real orbitals on the grid and what follows from them.
struct Orbitals {
    /// `f_n(r_j)`, one field per orbital.
    fields: Vec<Vec<f64>>,
    /// `H^KS` over them, `n × n`.
    kohn_sham: Matrix<f64>,
    groups: Vec<std::ops::Range<usize>>,
    occupied: usize,
    reality: f64,
    dropped: usize,
}

/// `ψ_n(r_j)` of every band at Γ, as `(re, im)` pairs.
fn complex_fields(ctx: &Ctx, ground: &Ground, bands: usize) -> Result<Vec<Vec<[f64; 2]>>> {
    let grid = ground.system().grid();
    let volume = ground.system().cell().volume();
    let block = ground.block(0);
    let index = block.sphere().grid_index();
    let points = grid.len();
    #[allow(
        clippy::cast_precision_loss,
        reason = "a grid of at most 2^24 points is exact in f64"
    )]
    let scale = points as f64 / volume.sqrt();
    (0..bands)
        .into_par_iter()
        .map(|band| {
            ctx.check_cancelled()?;
            let coefficients = ground.coefficients(0, 0, band);
            let mut values = vec![[0.0; 2]; points];
            for (c, &j) in coefficients.iter().zip(index) {
                values[j] = [c.re, c.im];
            }
            let mut out = grid.transform(ctx, &values, Direction::Inverse)?;
            for z in &mut out {
                z[0] *= scale;
                z[1] *= scale;
            }
            Ok(out)
        })
        .collect()
}

#[allow(
    clippy::too_many_lines,
    reason = "one recipe: group, make real, check, project the Hamiltonian"
)]
fn real_orbitals(ctx: &Ctx, ground: &Ground) -> Result<Orbitals> {
    let point = &ground.kpoints[0];
    let levels = &point.eigenvalues[0];
    let occupations = &point.occupations[0];
    let bands = levels.len();
    let grid = ground.system().grid();
    #[allow(
        clippy::cast_precision_loss,
        reason = "a grid of at most 2^24 points is exact in f64"
    )]
    let dv = ground.system().cell().volume() / grid.len() as f64;
    for (n, &f) in occupations.iter().enumerate() {
        if f.abs() > OCCUPATION_TOLERANCE && (f - 1.0).abs() > OCCUPATION_TOLERANCE {
            return Err(unsupported(
                format!("quantum defect embedding with band {n} occupied by {f}"),
                "a closed-shell active space needs integer occupations",
            ));
        }
    }
    let occupied = occupations.iter().filter(|&&f| f > 0.5).count();
    if occupations[..occupied].iter().any(|&f| f < 0.5) {
        return Err(unsupported(
            "quantum defect embedding with occupations out of aufbau order".into(),
            "a closed-shell active space needs the lowest bands filled",
        ));
    }
    let complex = complex_fields(ctx, ground, bands)?;
    let mut groups = Vec::new();
    let mut start = 0;
    for n in 1..=bands {
        if n == bands || levels[n] - levels[start] > DEGENERACY_TOLERANCE {
            groups.push(start..n);
            start = n;
        }
    }
    if let Some(group) = groups
        .iter()
        .find(|g| g.start < occupied && g.end > occupied)
    {
        return Err(unsupported(
            format!(
                "quantum defect embedding with the degenerate bands {}..{} partly filled",
                group.start, group.end
            ),
            "an open-shell defect: a spin-polarised reference is not implemented",
        ));
    }
    let mut fields: Vec<Vec<f64>> = Vec::with_capacity(bands);
    let mut reality = 0.0_f64;
    let mut kept = Vec::new();
    let mut dropped = 0;
    for (g, group) in groups.iter().enumerate() {
        ctx.check_cancelled()?;
        let d = group.len();
        let parts: Vec<Vec<f64>> = group
            .clone()
            .flat_map(|n| {
                let field = &complex[n];
                [
                    field.iter().map(|z| z[0]).collect::<Vec<f64>>(),
                    field.iter().map(|z| z[1]).collect::<Vec<f64>>(),
                ]
            })
            .collect();
        let mut overlap = Matrix::zeros(2 * d, 2 * d);
        for i in 0..2 * d {
            for j in 0..=i {
                let value = dv * reduce::dot(&parts[i], &parts[j]);
                overlap.set(i, j, value);
                overlap.set(j, i, value);
            }
        }
        let (values, vectors) = linalg::eigh(ctx, &overlap)?;
        let residual = values[d - 1].abs();
        if residual > REALITY_TOLERANCE || values[d] < 0.5 {
            if g + 1 == groups.len() && group.start >= occupied {
                dropped = d;
                break;
            }
            return Err(numeric(format!(
                "the Γ states {}..{} do not span a real subspace of their own dimension \
                 (discarded overlap eigenvalue {residual:.3e})",
                group.start, group.end
            )));
        }
        reality = reality.max(residual);
        for col in (d..2 * d).rev() {
            let norm = values[col].sqrt();
            let mut field = vec![0.0; grid.len()];
            for (i, part) in parts.iter().enumerate() {
                let c = vectors.get(i, col) / norm;
                for (x, y) in field.iter_mut().zip(part) {
                    *x += c * y;
                }
            }
            fields.push(field);
        }
        kept.push(group.clone());
    }
    let count = fields.len();
    // H^KS_jl = Σ_n ε_n Re(⟨f_j|ψ_n⟩⟨ψ_n|f_l⟩), within each group.
    let mut kohn_sham = Matrix::zeros(count, count);
    for group in &kept {
        // ⟨ψ_n|f_j⟩ = a + i b for the group's bands n and orbitals j.
        let mut projections = Vec::with_capacity(group.len() * group.len());
        for n in group.clone() {
            let re: Vec<f64> = complex[n].iter().map(|z| z[0]).collect();
            let im: Vec<f64> = complex[n].iter().map(|z| z[1]).collect();
            for field in &fields[group.clone()] {
                projections.push((dv * reduce::dot(&re, field), dv * reduce::dot(&im, field)));
            }
        }
        let d = group.len();
        for j in 0..d {
            for l in 0..d {
                let mut acc = 0.0;
                for (k, n) in group.clone().enumerate() {
                    let (aj, bj) = projections[k * d + j];
                    let (al, bl) = projections[k * d + l];
                    acc += levels[n] * (aj * al + bj * bl);
                }
                kohn_sham.set(group.start + j, group.start + l, acc);
            }
        }
    }
    let kohn_sham = linear::symmetrized(&kohn_sham);
    for (j, field) in fields.iter().enumerate() {
        let norm = dv * reduce::dot(field, field);
        if (norm - 1.0).abs() > 1e-8 {
            return Err(numeric(format!(
                "orbital {j} has norm {norm} on the grid: the band is not normalised"
            )));
        }
    }
    Ok(Orbitals {
        fields,
        kohn_sham,
        groups: kept,
        occupied,
        reality,
        dropped,
    })
}

/// Pair densities weighted by the Coulomb kernel: `(re, im)` of
/// `(4πΩ/G²)^½ ρ(G)` over the density sphere without `G = 0`, and `ρ̃(0)`.
struct Kernel {
    points: Vec<(usize, f64)>,
    xi: f64,
    dv: f64,
}

impl Kernel {
    fn new(ctx: &Ctx, ground: &Ground) -> Result<Self> {
        let system = ground.system();
        let grid = system.grid();
        let volume = system.cell().volume();
        let points = grid
            .g2()
            .iter()
            .zip(grid.in_sphere())
            .enumerate()
            .filter(|(_, (g2, inside))| **inside && **g2 > 0.0)
            .map(|(j, (g2, _))| (j, (4.0 * std::f64::consts::PI * volume / g2).sqrt()))
            .collect();
        let xi = interactions::madelung(ctx, &system.cell().lattice())?;
        #[allow(
            clippy::cast_precision_loss,
            reason = "a grid of at most 2^24 points is exact in f64"
        )]
        let dv = volume / grid.len() as f64;
        Ok(Self { points, xi, dv })
    }

    fn pair(&self, ctx: &Ctx, ground: &Ground, a: &[f64], b: &[f64]) -> Result<(Vec<f64>, f64)> {
        let product: Vec<f64> = a.iter().zip(b).map(|(x, y)| x * y).collect();
        let charge = self.dv * reduce::sum(&product);
        let coefficients = ground.system().grid().to_reciprocal(ctx, &product)?;
        let mut out = Vec::with_capacity(2 * self.points.len());
        for &(j, weight) in &self.points {
            out.push(weight * coefficients[j][0]);
            out.push(weight * coefficients[j][1]);
        }
        Ok((out, charge))
    }

    fn integral(&self, a: &(Vec<f64>, f64), b: &(Vec<f64>, f64)) -> f64 {
        reduce::dot(&a.0, &b.0) + self.xi * a.1 * b.1
    }
}

/// The Madelung constant of the screened kernel `4π/(q·ε·q)` on `lattice`,
/// `ξ(ε^{-½} Λ)/√det ε`: substituting `q = ε^{-½} q′` turns the kernel into
/// the bare one on the lattice whose vectors are `ε^{-½}` times the
/// original, with the Jacobian `1/√det ε`. For `ε = c·1` it is `ξ/c`.
///
/// # Errors
/// [`QError::Numeric`] for a tensor that is not positive definite; whatever
/// the Madelung sum refuses.
pub fn screened_madelung(ctx: &Ctx, lattice: &Lattice, tensor: &[[f64; 3]; 3]) -> Result<f64> {
    let mut matrix = Matrix::zeros(3, 3);
    for (a, row) in tensor.iter().enumerate() {
        for (b, value) in row.iter().enumerate() {
            matrix.set(a, b, 0.5 * (value + tensor[b][a]));
        }
    }
    let (values, vectors) = linalg::eigh(ctx, &matrix)?;
    if values.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
        return Err(numeric(format!(
            "the dielectric tensor has principal values {values:?}, not all positive"
        )));
    }
    // ε^{-½} = Σ_k u_k u_kᵀ / √λ_k.
    let root: [[f64; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            (0..3)
                .map(|k| vectors.get(a, k) * vectors.get(b, k) / values[k].sqrt())
                .sum()
        })
    });
    let rows = lattice.vectors_bohr();
    let mapped = Lattice::new(std::array::from_fn(|i| {
        std::array::from_fn(|a| Length::bohr((0..3).map(|b| root[a][b] * rows[i][b]).sum::<f64>()))
    }))?;
    let determinant: f64 = values.iter().product();
    Ok(interactions::madelung(ctx, &mapped)? / determinant.sqrt())
}

/// The long-wavelength limit of the screening by the transitions among the
/// lowest `count` bands of `ground` at Γ, those internal to `target` left
/// out: the macroscopic dielectric tensor from the k·p head and wings of
/// [`qemicore_wannier::head`] and the body of
/// [`qemicore_wannier::polarisation`] inside the wavefunction cutoff, and the
/// Madelung constant of the kernel it screens.
fn screened_head(
    ctx: &Ctx,
    ground: &Ground,
    levels: &[f64],
    target: &[usize],
    bare: f64,
) -> Result<ScreenedHead> {
    let count = levels.len();
    let states = bloch::run(
        ctx,
        ground,
        &bloch::Controls {
            mesh: [1; 3],
            bands: count,
            davidson: None,
        },
    )?;
    // The tensor must belong to the bands the interaction is screened by.
    let drift = states
        .eigenvalues(0)
        .iter()
        .zip(levels)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    if states.eigenvalues(0).len() != count || drift.is_nan() || drift > HEAD_LEVEL_TOLERANCE {
        return Err(numeric(format!(
            "the bands the dielectric tensor is computed from differ from the ground state's by \
             {drift:.3e} Ha"
        )));
    }
    let cutoff = ground.settings().cutoff.as_hartree();
    let controls = polarisation::Controls {
        bands: count,
        cutoff,
        target: target.to_vec(),
        elements: polarisation::Elements::default(),
    };
    let body = polarisation::run(ctx, &states, &controls)?;
    let limit = head::run(ctx, &states, &controls, Velocities::Pseudopotential)?;
    let Some(point) = body.points.first() else {
        return Err(numeric("the polarisation has no mesh point".into()));
    };
    let macroscopic = crpa::macroscopic_dielectric(ctx, point, &limit)?;
    let lattice = ground.system().cell().lattice();
    Ok(ScreenedHead {
        tensor: macroscopic.tensor,
        without_local_fields: macroscopic.without_local_fields,
        principal: macroscopic.principal,
        bare,
        screened: screened_madelung(ctx, &lattice, &macroscopic.tensor)?,
        cutoff,
        transitions: limit.kept,
    })
}

/// `⟨p|v_xc|q⟩` over the active orbitals, with the exchange–correlation
/// potential of the ground state on the grid.
fn exchange_correlation(
    ground: &Ground,
    dv: f64,
    fields: &[Vec<f64>],
    active: &[usize],
) -> Result<Matrix<f64>> {
    let potential = ground
        .xc_potential()
        .first()
        .filter(|v| fields.first().is_some_and(|field| field.len() == v.len()));
    let Some(potential) = potential else {
        return Err(numeric(
            "the ground state carries no exchange-correlation potential on the orbitals' grid"
                .into(),
        ));
    };
    let m = active.len();
    let mut xc = Matrix::zeros(m, m);
    for p in 0..m {
        for q in 0..=p {
            let weighted: Vec<f64> = fields[active[p]]
                .iter()
                .zip(&fields[active[q]])
                .zip(potential)
                .map(|((a, b), v)| a * b * v)
                .collect();
            let value = dv * reduce::sum(&weighted);
            xc.set(p, q, value);
            xc.set(q, p, value);
        }
    }
    Ok(xc)
}

/// The one-body term of the screened effective Hamiltonian with the exact
/// double counting at the G₀W₀ level, and what it was made of: the
/// Kohn–Sham Hamiltonian less the exchange–correlation potential of the
/// ground state and the Hartree term of `interaction` on the active density,
/// plus the G₀W₀ self-energy of the environment's Green's function
/// ([`crate::qdet_dc`]), over every transition of the computed bands.
fn exact_one_body(
    ctx: &Ctx,
    ground: &Ground,
    kernel: &Kernel,
    orbitals: &Orbitals,
    active: &[usize],
    kohn_sham: &Matrix<f64>,
    interaction: &[f64],
) -> Result<(Matrix<f64>, ExactDoubleCounting)> {
    let fields = &orbitals.fields;
    let (count, m, occupied) = (fields.len(), active.len(), orbitals.occupied);
    let transitions = qdet::screening_transitions(occupied, count, active, false);
    let t = transitions.len();
    if t > qdet::MAX_TRANSITIONS {
        return Err(QError::Unsupported {
            what: format!(
                "the exact double counting from {t} transitions; the ceiling is {}",
                qdet::MAX_TRANSITIONS
            ),
            hint: Some("use fewer empty bands, or the Hartree-Fock double counting".into()),
        });
    }
    let xc = exchange_correlation(ground, kernel.dv, fields, active)?;
    let _workspace = Reservation::new(
        ctx,
        mebibytes((|| -> Option<u128> {
            let vectors = (t as u128).checked_add((m as u128).checked_mul(count as u128)?)?;
            let width = (kernel.points.len() as u128)
                .checked_mul(2)?
                .checked_add(1)?;
            vectors
                .checked_mul(width)?
                .checked_add((t as u128).checked_mul(t as u128)?)?
                .checked_add((t as u128).checked_mul((m * count) as u128)?)
        })())?,
    )?;
    let transition_pairs: Vec<(Vec<f64>, f64)> = transitions
        .par_iter()
        .map(|&(i, a)| kernel.pair(ctx, ground, &fields[i], &fields[a]))
        .collect::<Result<_>>()?;
    let orbital_pairs: Vec<(Vec<f64>, f64)> = (0..m * count)
        .into_par_iter()
        .map(|pn| {
            kernel.pair(
                ctx,
                ground,
                &fields[active[pn / count]],
                &fields[pn % count],
            )
        })
        .collect::<Result<_>>()?;
    let kernel_rows: Vec<Vec<f64>> = (0..t)
        .into_par_iter()
        .map(|row| {
            (0..t)
                .map(|col| kernel.integral(&transition_pairs[row], &transition_pairs[col]))
                .collect()
        })
        .collect();
    let coupling_rows: Vec<Vec<f64>> = (0..t)
        .into_par_iter()
        .map(|row| {
            (0..m * count)
                .map(|pn| kernel.integral(&transition_pairs[row], &orbital_pairs[pn]))
                .collect()
        })
        .collect();
    let mut exchange = vec![0.0; occupied * m * m];
    for k in 0..occupied {
        ctx.check_cancelled()?;
        for p in 0..m {
            for q in 0..=p {
                let value =
                    kernel.integral(&orbital_pairs[p * count + k], &orbital_pairs[q * count + k]);
                exchange[(k * m + p) * m + q] = value;
                exchange[(k * m + q) * m + p] = value;
            }
        }
    }
    let levels: Vec<f64> = (0..count).map(|n| orbitals.kohn_sham.get(n, n)).collect();
    qdet_dc::one_body(
        ctx,
        &Input {
            count,
            occupied,
            energies: &levels,
            active,
            reference: kohn_sham,
            potential: &xc,
            interaction,
            transitions: &transitions,
            kernel: &kernel_rows.concat(),
            coupling: &coupling_rows.concat(),
            exchange: &exchange,
        },
    )
}

/// Quantum defect embedding from a ground state of `cell`, solved by `step`.
///
/// # Errors
/// [`QError::Unsupported`] for a ground state that is not converged, not at
/// Γ alone, spin-polarised, smeared, not periodic in three directions, or
/// with fractional or partly filled degenerate occupations; an active space
/// above the exact solver's ceiling; more than [`qdet::MAX_TRANSITIONS`]
/// screening transitions and screening without a gap.
/// [`QError::InvalidInput`] for a sphere or threshold out of range, no state
/// asked for and a selection that leaves no active orbital (with the largest
/// mean factor found); [`QError::Numeric`] for Γ states that are not real up
/// to their degeneracy, unnormalised bands and a screening matrix that is
/// not positive definite; whatever the solver step refuses;
/// [`QError::MemoryExceeded`] and [`QError::Cancelled`].
pub fn from_ground(
    ctx: &Ctx,
    cell: &DefectCell,
    ground: &Ground,
    settings: &Settings,
    step: Step<'_>,
) -> Result<DefectQdet> {
    from_ground_with(ctx, cell, ground, settings, &Options::default(), step)
}

/// [`from_ground`] with the choices of [`Options`]: the exact double
/// counting at the G₀W₀ level for the screened effective Hamiltonian
/// ([`DoubleCounting::ExactG0W0`]).
///
/// # Errors
/// As [`from_ground`]; [`QError::Unsupported`] for the exact double counting
/// with any interaction but [`Screening::Crpa`], and above
/// [`qdet::MAX_TRANSITIONS`] transitions of the computed bands;
/// [`QError::Numeric`] for a quasiparticle equation without a root;
/// [`QError::Unsupported`] for a screened head with the bare interaction;
/// [`QError::InvalidInput`] for more spin flips than the active space has
/// pairs to break or empty orbitals to fill.
#[allow(
    clippy::too_many_lines,
    reason = "one linear recipe: orbitals, select, integrals, screen, correct, solve, report"
)]
pub fn from_ground_with(
    ctx: &Ctx,
    cell: &DefectCell,
    ground: &Ground,
    settings: &Settings,
    options: &Options,
    step: Step<'_>,
) -> Result<DefectQdet> {
    let ctx = ctx.child("embed/qdet_pw");
    ctx.check_cancelled()?;
    if options.double_counting == DoubleCounting::ExactG0W0 && settings.screening != Screening::Crpa
    {
        return Err(unsupported(
            format!(
                "the exact double counting at the G0W0 level with the {:?} interaction",
                settings.screening
            ),
            "it is defined for the constrained-RPA interaction: choose Screening::Crpa",
        ));
    }
    if options.head == Head::Screened && settings.screening == Screening::Bare {
        return Err(unsupported(
            "a screened long-wavelength head with the bare interaction".into(),
            "the head is screened with the interaction: choose Screening::Crpa or Screening::Rpa",
        ));
    }
    let radius = settings.radius.is_finite() && settings.radius > 0.0;
    let threshold = settings.threshold > 0.0 && settings.threshold <= 1.0;
    if !radius || !threshold || settings.states == 0 {
        return Err(invalid(
            "embed.qdet_pw",
            format!(
                "a positive finite radius ({}), a threshold in (0, 1] ({}) and at least one \
                 state are needed",
                settings.radius, settings.threshold
            ),
        ));
    }
    if !ground.converged {
        return Err(unsupported(
            "quantum defect embedding from an unconverged ground state".into(),
            "raise the iteration limit or loosen the tolerances of the plane-wave cycle",
        ));
    }
    reference_settings(ground.settings())?;
    if ground.kpoints.len() != 1
        || ground.kpoints[0].fractional.iter().any(|x| x.abs() > 0.0)
        || ground.kpoints[0].eigenvalues.len() != 1
        || ground.system().periodic() != [true; 3]
    {
        return Err(unsupported(
            "quantum defect embedding from a ground state that is not one unpolarised Γ point \
             of a three-dimensional cell"
                .into(),
            "run the supercell at Γ only, unpolarised",
        ));
    }
    closed_shell(ground.electrons)?;
    let grid = ground.system().grid();
    let points = grid.len();
    let bands = ground.kpoints[0].eigenvalues[0].len();
    let occupied_bands = ground.kpoints[0].occupations[0]
        .iter()
        .filter(|&&f| f > 0.5)
        .count();
    let transitions_bound = occupied_bands * bands.saturating_sub(occupied_bands);
    let _workspace = Reservation::new(
        &ctx,
        mebibytes((|| -> Option<u128> {
            let p = points as u128;
            let b = bands as u128;
            let t = transitions_bound as u128 + b * b;
            p.checked_mul(b)?
                .checked_mul(4)?
                .checked_add(t.checked_mul(2)?.checked_mul(p)?)?
                .checked_add(t.checked_mul(t)?)
        })())?,
    )?;

    let orbitals = real_orbitals(&ctx, ground)?;
    let count = orbitals.fields.len();
    let occupied = orbitals.occupied;
    let levels: Vec<f64> = (0..count).map(|n| orbitals.kohn_sham.get(n, n)).collect();
    let volume = ground.system().cell().volume();
    #[allow(
        clippy::cast_precision_loss,
        reason = "a grid of at most 2^24 points is exact in f64"
    )]
    let dv = volume / points as f64;

    // The sphere around the defect, periodic images included.
    let dims = grid.dims();
    let lattice = ground.system().cell().lattice();
    let vectors = lattice.vectors_bohr();
    let centre = lattice.fractional(qemicore_mol::Point {
        x: cell.centre[0],
        y: cell.centre[1],
        z: cell.centre[2],
    })?;
    let radius2 = settings.radius * settings.radius;
    let mut inside = vec![false; points];
    for (j, flag) in inside.iter_mut().enumerate() {
        let index = [
            j / (dims[1] * dims[2]),
            (j / dims[2]) % dims[1],
            j % dims[2],
        ];
        #[allow(
            clippy::cast_precision_loss,
            reason = "grid indices are far below 2^52"
        )]
        let delta: [f64; 3] = std::array::from_fn(|a| {
            let d = index[a] as f64 / dims[a] as f64 - centre[a];
            d - d.round()
        });
        let mut nearest = f64::INFINITY;
        for s0 in -1..=1 {
            for s1 in -1..=1 {
                for s2 in -1..=1 {
                    let f = [
                        delta[0] + f64::from(s0),
                        delta[1] + f64::from(s1),
                        delta[2] + f64::from(s2),
                    ];
                    let mut r2 = 0.0;
                    for axis in 0..3 {
                        let c: f64 = f.iter().zip(&vectors).map(|(x, row)| x * row[axis]).sum();
                        r2 += c * c;
                    }
                    nearest = nearest.min(r2);
                }
            }
        }
        *flag = nearest <= radius2;
    }
    let localisation: Vec<f64> = orbitals
        .fields
        .iter()
        .map(|field| {
            let within: Vec<f64> = field
                .iter()
                .zip(&inside)
                .map(|(x, &i)| if i { x * x } else { 0.0 })
                .collect();
            dv * reduce::sum(&within)
        })
        .collect();
    let participation: Vec<f64> = orbitals
        .fields
        .iter()
        .map(|field| {
            let fourth: Vec<f64> = field.iter().map(|x| x * x * x * x).collect();
            1.0 / (dv * reduce::sum(&fourth)) / volume
        })
        .collect();
    let mean = |group: &std::ops::Range<usize>| {
        #[allow(
            clippy::cast_precision_loss,
            reason = "a group holds a handful of bands"
        )]
        let size = group.len() as f64;
        group.clone().map(|n| localisation[n]).sum::<f64>() / size
    };
    let mut active = Vec::new();
    let mut rejected = 0.0_f64;
    let mut kept_factor = 1.0_f64;
    for group in &orbitals.groups {
        let factor = mean(group);
        if factor >= settings.threshold {
            active.extend(group.clone());
            kept_factor = kept_factor.min(factor);
        } else {
            rejected = rejected.max(factor);
        }
    }
    if active.is_empty() {
        return Err(invalid(
            "embed.qdet_pw.threshold",
            format!(
                "no group of orbitals has a mean localisation factor of {} in the {} Bohr \
                 sphere; the largest is {rejected:.4}",
                settings.threshold, settings.radius
            ),
        ));
    }
    let m = active.len();
    let pairs = active.iter().filter(|&&a| a < occupied).count();
    let sector = Sector {
        alpha: pairs,
        beta: pairs,
    };
    solve::determinant_ceiling(m, sector)?;
    let flipped = qdet::flipped_sectors(m, pairs, options.spin_flips)?;
    let mut kohn_sham = Matrix::zeros(m, m);
    for (p, &a) in active.iter().enumerate() {
        for (q, &b) in active.iter().enumerate() {
            kohn_sham.set(p, q, orbitals.kohn_sham.get(a, b));
        }
    }

    // Pair densities and the bare interaction among active orbitals.
    let kernel = Kernel::new(&ctx, ground)?;
    let fields = &orbitals.fields;
    let active_pairs: Vec<(Vec<f64>, f64)> = (0..m * m)
        .into_par_iter()
        .map(|pq| {
            let (p, q) = (pq / m, pq % m);
            let (a, b) = if p <= q { (p, q) } else { (q, p) };
            kernel.pair(&ctx, ground, &fields[active[a]], &fields[active[b]])
        })
        .collect::<Result<_>>()?;
    let mut bare_two = vec![0.0; m * m * m * m];
    for pq in 0..m * m {
        for rs in 0..m * m {
            bare_two[pq * m * m + rs] = kernel.integral(&active_pairs[pq], &active_pairs[rs]);
        }
    }
    let solve_one = |two_body: Vec<f64>,
                     screening: Screening,
                     exact: Option<(Matrix<f64>, ExactDoubleCounting)>,
                     choices: &mut Vec<Choice>|
     -> Result<Solved> {
        let (one_body, exact) = match exact {
            Some((one_body, parts)) => (one_body, Some(parts)),
            None => (effective_one_body(&kohn_sham, &two_body, pairs)?, None),
        };
        let double_counting = if exact.is_some() {
            DoubleCounting::ExactG0W0
        } else {
            DoubleCounting::HartreeFock
        };
        let hamiltonian = ActiveHamiltonian {
            one_body,
            two_body,
            core_energy: 0.0,
        };
        let mut solve_problem = |problem: &Problem| -> Result<Solution> {
            Ok(match step {
                Step::Exact => ExactDiagonalisation::default().solve(&ctx, problem)?,
                Step::Solver(solver) => {
                    let mut solution = solver.solve(&ctx, problem)?;
                    solution.solver = solver.identity();
                    solution
                }
                Step::Routed { registry, verdict } => {
                    let (solution, choice) = registry.solve(&ctx, verdict, problem)?;
                    choices.push(choice);
                    solution
                }
            })
        };
        let solution = solve_problem(&qdet::sector_problem(&hamiltonian, pairs, settings.states))?;
        let states = qdet::labelled(&solution, settings.states)?;
        let mut spin_sectors = Vec::with_capacity(flipped.len());
        for &sector in &flipped {
            let found = solve_problem(&qdet::flipped_problem(
                &hamiltonian,
                sector,
                settings.states,
            )?)?;
            spin_sectors.push(SpinSector {
                alpha: sector.alpha,
                beta: sector.beta,
                states: qdet::labelled_from(&found, settings.states, states[0].energy)?,
                solver: found.solver,
                solver_errors: found.errors,
            });
        }
        Ok(Solved {
            screening,
            hamiltonian,
            states,
            solver: solution.solver,
            solver_errors: solution.errors,
            double_counting,
            exact,
            spin_sectors,
        })
    };
    let mut choices = Vec::new();
    let bare = solve_one(bare_two.clone(), Screening::Bare, None, &mut choices)?;

    let mut screening_transitions = 0;
    let mut effect = None;
    let mut screened_limit = None;
    let screened = if settings.screening == Screening::Bare {
        None
    } else {
        let transitions = qdet::screening_transitions(
            occupied,
            count,
            &active,
            settings.screening == Screening::Crpa,
        );
        if transitions.len() > qdet::MAX_TRANSITIONS {
            return Err(QError::Unsupported {
                what: format!(
                    "a screened interaction from {} transitions; the ceiling is {}",
                    transitions.len(),
                    qdet::MAX_TRANSITIONS
                ),
                hint: Some("use fewer empty bands, or the bare interaction".into()),
            });
        }
        let transition_pairs: Vec<(Vec<f64>, f64)> = transitions
            .par_iter()
            .map(|&(i, a)| kernel.pair(&ctx, ground, &fields[i], &fields[a]))
            .collect::<Result<_>>()?;
        let t = transitions.len();
        let kernel_rows: Vec<Vec<f64>> = (0..t)
            .into_par_iter()
            .map(|row| {
                (0..t)
                    .map(|col| kernel.integral(&transition_pairs[row], &transition_pairs[col]))
                    .collect()
            })
            .collect();
        let coupling_rows: Vec<Vec<f64>> = (0..t)
            .into_par_iter()
            .map(|row| {
                (0..m * m)
                    .map(|pq| kernel.integral(&transition_pairs[row], &active_pairs[pq]))
                    .collect()
            })
            .collect();
        let mut position = vec![usize::MAX; count];
        for (p, &a) in active.iter().enumerate() {
            position[a] = p;
        }
        let mut interaction = qdet::screen(
            &ctx,
            &transitions,
            &levels,
            &active,
            bare_two.clone(),
            |row, col| kernel_rows[row][col],
            |row, cp, cq| coupling_rows[row][position[cp] * m + position[cq]],
        )?;
        screening_transitions = t;
        if options.head == Head::Screened {
            // With nothing to screen the tensor is the identity and the
            // head stays the bare one, to the bit.
            let limit = if t == 0 {
                let identity: [[f64; 3]; 3] =
                    std::array::from_fn(|a| std::array::from_fn(|b| f64::from(u8::from(a == b))));
                ScreenedHead {
                    tensor: identity,
                    without_local_fields: identity,
                    principal: [1.0; 3],
                    bare: kernel.xi,
                    screened: kernel.xi,
                    cutoff: ground.settings().cutoff.as_hartree(),
                    transitions: 0,
                }
            } else {
                let target: &[usize] = if settings.screening == Screening::Crpa {
                    &active
                } else {
                    &[]
                };
                screened_head(&ctx, ground, &levels, target, kernel.xi)?
            };
            let shift = limit.screened - limit.bare;
            if t > 0 {
                for pq in 0..m * m {
                    for rs in 0..m * m {
                        interaction[pq * m * m + rs] +=
                            shift * active_pairs[pq].1 * active_pairs[rs].1;
                    }
                }
            }
            screened_limit = Some(limit);
        }
        let at = |p: usize| ((p * m + p) * m + p) * m + p;
        effect = Some((0..m).fold(0.0_f64, |largest, p| {
            largest.max((bare_two[at(p)] - interaction[at(p)]).abs())
        }));
        let exact = if options.double_counting == DoubleCounting::ExactG0W0 {
            Some(exact_one_body(
                &ctx,
                ground,
                &kernel,
                &orbitals,
                &active,
                &kohn_sham,
                &interaction,
            )?)
        } else {
            None
        };
        Some(solve_one(
            interaction,
            settings.screening,
            exact,
            &mut choices,
        )?)
    };

    let empty = count - occupied;
    let mut errors = vec![
        ErrorTerm {
            name: "active_space.localisation",
            value: Some(rejected),
            unit: "1",
            basis: Basis::Measured,
            detail: format!(
                "largest mean localisation factor in the {} Bohr sphere of a group of orbitals \
                 left out of the active space; the smallest kept is {kept_factor:.4} against a \
                 threshold of {}",
                settings.radius, settings.threshold
            ),
        },
        ErrorTerm {
            name: "orbitals.reality",
            value: Some(orbitals.reality),
            unit: "1",
            basis: Basis::Measured,
            detail: format!(
                "largest discarded overlap eigenvalue when the Γ states were made real{}",
                if orbitals.dropped > 0 {
                    format!(
                        "; the top {} computed bands were dropped as an incomplete degenerate \
                         group",
                        orbitals.dropped
                    )
                } else {
                    String::new()
                }
            ),
        },
    ];
    errors.push(match effect {
        Some(value) => ErrorTerm {
            name: "screening.effect",
            value: Some(value),
            unit: "Ha",
            basis: Basis::Measured,
            detail: format!(
                "largest bare minus screened diagonal element (pp|pp) among the active \
                 orbitals, from {screening_transitions} screening transitions"
            ),
        },
        None => ErrorTerm {
            name: "screening.effect",
            value: None,
            unit: "Ha",
            basis: Basis::Heuristic,
            detail: "the interaction is bare: the environment acts through the Kohn-Sham mean \
                     field only, and what its screening would change was not evaluated"
                .into(),
        },
    });
    errors.push(match &screened_limit {
        None => ErrorTerm {
            name: "screening.model",
            value: None,
            unit: "Ha",
            basis: Basis::Heuristic,
            detail: format!(
                "static screening in the random-phase approximation over Kohn-Sham energies, \
                 truncated at the {empty} empty bands computed; the long-wavelength head of the \
                 screened interaction is not screened (its G = 0 term is the bare Madelung \
                 term); frequency dependence is absent"
            ),
        },
        Some(limit) => ErrorTerm {
            name: "screening.model",
            value: None,
            unit: "Ha",
            basis: Basis::Heuristic,
            detail: format!(
                "static screening in the random-phase approximation over Kohn-Sham energies, \
                 truncated at the {empty} empty bands computed; the long-wavelength head is \
                 screened by the macroscopic dielectric tensor of the same transitions \
                 (principal values {:.4?}, local fields inside {} Ha): its G = 0 term is the \
                 Madelung constant {:.6} Ha of the screened kernel in place of {:.6} Ha, the \
                 wings between the head and the body are dropped; frequency dependence is absent",
                limit.principal, limit.cutoff, limit.screened, limit.bare
            ),
        },
    });
    match screened.as_ref().and_then(|found| found.exact.as_ref()) {
        Some(parts) => errors.extend(qdet::double_counting_terms(parts, "Kohn-Sham")),
        None => errors.push(ErrorTerm {
            name: "double_counting",
            value: None,
            unit: "Ha",
            basis: Basis::Heuristic,
            detail: "the Hartree-Fock double counting (Ma et al. Eq. 11): the Kohn-Sham \
                     exchange-correlation potential of the active electrons is replaced by the \
                     exchange of the effective interaction; the exact double counting at the \
                     G0W0 level (Sheng et al. Eq. 26) is not applied and its difference not \
                     evaluated"
                .into(),
        }),
    }
    errors.push(ErrorTerm {
        name: "supercell.size",
        value: None,
        unit: "Ha",
        basis: Basis::Heuristic,
        detail: format!(
            "one {:?} supercell of {} atoms measures nothing about its own size; run a larger \
             one and take `size_term` of the two",
            cell.defect.supercell,
            cell.crystal.sites().len()
        ),
    });
    let low = ground
        .warnings
        .iter()
        .any(|warning| warning.contains("low hint"));
    errors.push(ErrorTerm {
        name: "basis.cutoff",
        value: None,
        unit: "Ha",
        basis: Basis::Heuristic,
        detail: format!(
            "plane waves up to {} Ha{}; the convergence of the states with the cutoff is not \
             measured",
            ground.settings().cutoff.as_hartree(),
            if low {
                ", below the pseudopotentials' low hint"
            } else {
                ""
            }
        ),
    });
    if cell.defect.charge != 0 {
        let monopole =
            corrections::makov_payne_monopole(&ctx, lattice, f64::from(cell.defect.charge), 1.0)?;
        errors.push(ErrorTerm {
            name: "defect.charge",
            value: Some(monopole.abs()),
            unit: "Ha",
            basis: Basis::Heuristic,
            detail: format!(
                "the monopole image energy of charge {} in this cell with no dielectric \
                 screening, not applied: it shifts the total energy of the charge state, and \
                 the states of one charge state only through higher multipoles",
                cell.defect.charge
            ),
        });
    }
    if let Some(last) = ground.history.last() {
        errors.push(ErrorTerm {
            name: "scf.residual",
            value: Some(last.density_residual),
            unit: "e",
            basis: Basis::Measured,
            detail: "integrated density residual of the last self-consistency cycle".into(),
        });
    }
    ctx.check_cancelled()?;
    Ok(DefectQdet {
        atoms: cell.crystal.sites().len(),
        charge: f64::from(cell.defect.charge),
        centre: cell.centre,
        total_energy: ground.energies.total,
        levels,
        occupied,
        localisation,
        participation,
        groups: orbitals.groups,
        active,
        electrons: 2 * pairs,
        kohn_sham,
        bare,
        screened,
        screening_transitions,
        head: screened_limit,
        choices,
        errors,
    })
}

/// The supercell-size term from two calculations of one defect in cells of
/// different size: the change of the lowest vertical excitation energy of
/// the screened interaction (the bare one when none was screened). A
/// measured difference, not a bound; `None` when either has fewer than two
/// states.
#[must_use]
pub fn size_term(smaller: &DefectQdet, larger: &DefectQdet) -> Option<ErrorTerm> {
    let first = |result: &DefectQdet| {
        result
            .screened
            .as_ref()
            .unwrap_or(&result.bare)
            .states
            .get(1)
            .map(|state| state.excitation)
    };
    let (a, b) = (first(smaller)?, first(larger)?);
    Some(ErrorTerm {
        name: "supercell.size",
        value: Some((b - a).abs()),
        unit: "Ha",
        basis: Basis::Measured,
        detail: format!(
            "lowest vertical excitation energy in the two supercells: {a:.8} and {b:.8} Ha; a \
             measured change, not a bound"
        ),
    })
}
