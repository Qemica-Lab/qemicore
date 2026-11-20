//! One-shot G₀W₀ quasiparticle energies of insulating crystals in plane
//! waves, from a semilocal (LDA or GGA) plane-wave ground state. **Research
//! track**, not a deliverable.
//!
//! # What is computed
//!
//! The equation of the molecular module [`qemicore_corr::gw`], with the
//! Gaussian auxiliary index replaced by the reciprocal vectors `G` at every
//! momentum transfer `q` of a full Γ-centred mesh: for a state `(n, k)`,
//!
//! ```text
//! E_nk = ε_nk + Re Σ^c_nk(E_nk) + Σ^x_nk − ⟨nk|v_xc|nk⟩ ,
//! Σ^c_nk(z) = −(1/π) ∫₀^∞ dν Σ_{k'} Σ_m W^c_{nk,mk'}(iν) (z − ε_mk')/((z − ε_mk')² + ν²) ,
//! W^c_{nk,mk'}(iν) = (1/(N_k Ω)) Σ_{GG'} x_G* W^c_{GG'}(q, iν) x_G' ,  q = k − k' ,
//! x_G = ⟨ψ_mk'| exp(−i(q+G)·r) |ψ_nk⟩ ,
//! W^c(q, iν) = v^{1/2} [ε̃⁻¹(q, iν) − 1] v^{1/2} ,  ε̃ = 1 − v^{1/2} χ⁰ v^{1/2} ,
//! ```
//!
//! with `χ⁰_{GG'}(q, iν)` the Adler–Wiser independent-particle polarisation
//! of the occupied and empty bands on the mesh ([`crate::polarisation::imaginary`]),
//! inside the dielectric cutoff `|q+G|²/2 ≤ E_eps` ([`Controls::cutoff`]),
//! and `Σ^x` the Fock exchange of the occupied bands (`gw/pairs.rs`). The states
//! are those of [`crate::bloch::run`] — the fixed self-consistent potential
//! of the ground state diagonalised at every mesh point for
//! [`Controls::bands`] bands by the block Davidson solver — and `v_xc` is the
//! ground state's own exchange–correlation potential, nonlinear core
//! correction included ([`qemicore_pw::scf::Ground::xc_potential`]).
//!
//! # Frequencies: analytic continuation
//!
//! The imaginary-axis treatment of the molecular module, unchanged: Gauss–
//! Legendre nodes `ν = x₀(1 + t)/(1 − t)` ([`qemicore_corr::gw::ac::grid`]),
//! `Σ^c` evaluated at `ε_F + iω` for `ω = 0` and every node below the fit
//! cutoff, `ε_F` midway between the highest occupied and lowest empty level
//! of the mesh, and continued to the real axis by the Thiele Padé
//! approximant of [`qemicore_corr::gw::ac::Pade`] over the points PySCF's
//! rule selects. The quasiparticle equation is
//! [`qemicore_corr::gw::qp::solve`], linearised by default. The continuation
//! is chosen over a Godby–Needs plasmon-pole model because it is already
//! validated against PySCF on molecules and assumes no form of `ε⁻¹(ω)`;
//! its price is a polarisation at every node, where the plasmon-pole model
//! needs two frequencies. The refit with two fewer Padé points is the
//! frequency term of the budget.
//!
//! # The `q → 0` singularity
//!
//! One auxiliary function for the bare and the screened interaction, and
//! the plane-wave engine's truncation beside it as a measure:
//!
//! - **`Σ^c`**: `W^c = W − v` is integrable at `q → 0`. Its head enters as
//!   `ξ_ε − ξ`, the Madelung constant of the screened kernel `4π/(q·ε·q)`
//!   with the macroscopic tensor `ε(iν)` (local fields included, from the
//!   k·p head and wings of [`crate::head::imaginary`] with the nonlocal
//!   commutator) minus that of the bare one; the `q = 0` body is averaged
//!   over the direction of approach; the wings are dropped
//!   (`gw/screened.rs`).
//! - **`Σ^x`** by default with the bare kernel and its `K = 0` term replaced
//!   by the same `ξ` of the Born–von Kármán supercell
//!   ([`Singularity::Madelung`], the auxiliary-function convention of
//!   [`crate::interactions`]). The two are then **consistent**: the `q = 0`
//!   term of the whole screened interaction `W = v + W^c` at every `iν` is
//!   `ξ + (ξ_ε − ξ) = ξ_ε(iν)`, the Madelung constant of the screened
//!   kernel — the convention of the crate's static cRPA.
//! - **`Σ^x`** with the Spencer–Alavi truncated kernel of
//!   [`qemicore_pw::exchange::Kernel::spencer_alavi`]
//!   ([`Singularity::SpencerAlavi`]) is always computed as well: it is
//!   exactly the diagonal of the plane-wave hybrids' exchange operator for
//!   the same states (tested to rounding). Both kernels converge to the same
//!   limit, but on a coarse mesh they differ by much — on silicon's 2³ mesh
//!   by 9 mHa for the valence band maximum and 5 mHa for the conduction band
//!   minimum, of opposite sign, which moves the G₀W₀ gap by 0.3 eV — and
//!   with the truncated exchange the bare part of `W` at `q = 0` is no longer
//!   the `ξ` the correlation head subtracts. Their difference is the
//!   `q → 0` term of every budget.
//!
//! # Error budget
//!
//! Per quasiparticle, all heuristic: **Method** — half the quasiparticle
//! shift (starting point and missing vertex, as the molecular module);
//! **Numeric** — the Padé refit; **KPoint** — `|Σ^x_SA − Σ^x_Madelung|`, the
//! size of the `q → 0` treatment; **Basis** (empty bands) and
//! **PlaneWaveCutoff** (dielectric cutoff) — the last step of the ladders of
//! [`Controls::band_step`] and [`Controls::cutoff_step`] when they are run.
//! Every budget is partial (no total): the k-mesh sampling of the regular
//! part, the wavefunction cutoff, the pseudopotentials, the `q = 0` wings
//! and a ladder that was not run are named as omitted. A ladder's last step
//! is not an extrapolation: the sum over empty bands converges slowly (as an
//! inverse power of the band count), so it understates the truncation.
//!
//! # What is not here
//!
//! - **Metals** (a partially filled band, or bands that overlap across the
//!   mesh), **spin-polarised** ground states, and **spin–orbit or
//!   non-collinear** states (the input is a collinear
//!   [`qemicore_pw::scf::Ground`]; the non-collinear cycle has its own type,
//!   which is not accepted) are refused by name; so are hybrid, meta-GGA and
//!   DFT+U starting points, slabs, and a density grid coarser than the
//!   default (pair densities would alias).
//! - **Self-consistency** beyond G₀W₀ (evGW, qsGW): refused by name.
//! - Off-diagonal self-energy elements, contour deformation, plasmon-pole
//!   models, the spectral function, and symmetry reduction of the mesh: the
//!   mesh is full and every state is computed at its own `k`.
//! - The **Bethe–Salpeter equation for solids** (excitons) is
//!   [`crate::bse`], which takes a [`GwResult`] for its quasiparticle
//!   levels; the molecular BSE is [`qemicore_corr::bse`].
//!
//! # Determinism
//!
//! Mesh points and pairs are processed in parallel into indexed records and
//! every sum that enters a result is a serial fold in a fixed order: results
//! are bitwise independent of the thread count (tested).

use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_corr::gw::{Continuation, METHOD_FRACTION, SelfConsistency, Solution, ac, qp};
use qemicore_pw::{davidson, exchange::Kernel, occupations::Occupations, scf::Ground};
use qemicore_tensor::complex::Complex;
use rayon::prelude::*;

use crate::{
    bloch::{self, Bloch},
    frequency::MULTIPLET_TOLERANCE,
    head::Macroscopic,
    linear::{invalid, numeric, unsupported},
    polarisation::{self, Elements, GAP_FLOOR, OCCUPATION_TOLERANCE},
    screen::supercell_madelung,
};

pub(crate) mod pairs;
pub(crate) mod screened;

/// Largest number of quasiparticle states computed in one run.
pub const MAX_STATES: usize = 64;

/// Newton step at which an iterative quasiparticle solution stops, Hartree.
pub const QP_TOLERANCE: f64 = 1e-10;

/// Newton steps allowed to an iterative quasiparticle solution.
pub const QP_MAX_ITERATIONS: u32 = 100;

/// Omitted from every budget: the Brillouin-zone sampling.
pub const KPOINT_OMISSION: &str = "k-point sampling of the regular part of the self-energy: one Γ-centred mesh, no ladder; on a coarse mesh the error is large (silicon's macroscopic dielectric constant on a 2³ mesh is several times its converged value)";

/// Omitted from every budget: the wings at `q = 0`.
pub const WINGS_OMISSION: &str = "the q = 0 cell beyond the head against one band: the wings of W^c against two different bands and the head against their |x₀|² (finite, direction-dependent, falling as 1/N_k)";

/// Omitted from every budget: the pseudopotentials.
pub const PSEUDOPOTENTIAL_OMISSION: &str = "norm-conserving pseudopotentials generated for a semilocal functional: no core–valence exchange or correlation in Σ, an uncontrolled approximation (common practice)";

/// Omitted from every budget: the wavefunction cutoff.
pub const CUTOFF_OMISSION: &str = "the wavefunction cutoff of the ground state, which bounds Σ^x and the empty bands; not varied here";

/// How the `q → 0` singularity of the bare exchange is treated (see the
/// module docs); the other treatment is always computed as well.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Singularity {
    /// The bare kernel with the Madelung `K = 0` term, consistent with the
    /// head of the correlation.
    Madelung,
    /// The Spencer–Alavi truncated kernel: `Σ^x` is the diagonal of
    /// [`qemicore_pw::exchange`]'s operator.
    SpencerAlavi,
}

/// Which states get a quasiparticle energy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum States {
    /// The highest occupied and the lowest empty band at each listed mesh
    /// point.
    Edges(Vec<usize>),
    /// `(mesh point, band)` pairs.
    Listed(Vec<(usize, usize)>),
}

/// What to compute.
#[derive(Debug, Clone, PartialEq)]
pub struct Controls {
    /// Mesh divisions of the full Γ-centred mesh of states and transfers.
    pub mesh: [usize; 3],
    /// Bands in the polarisation and the self-energy sum (occupied and
    /// empty).
    pub bands: usize,
    /// The dielectric cutoff `E_eps` on `|q+G|²/2`, Hartree; at most the
    /// wavefunction cutoff.
    pub cutoff: f64,
    /// The states computed.
    pub states: States,
    /// The imaginary-axis quadrature and the continuation.
    pub continuation: Continuation,
    /// Linearised or iterative quasiparticle equation.
    pub solution: Solution,
    /// The exchange kernel.
    pub singularity: Singularity,
    /// Only one-shot G₀W₀ exists; anything else is refused.
    pub self_consistency: SelfConsistency,
    /// With `Some(s)`, also compute everything with `bands − s` and
    /// `bands − 2s` bands (one polarisation each) and budget the last step.
    pub band_step: Option<usize>,
    /// With `Some(s)`, also compute at `cutoff − s` and `cutoff − 2s`
    /// (leading blocks, no new polarisation) and budget the last step.
    pub cutoff_step: Option<f64>,
    /// Eigensolver controls; `None` uses those of the ground state.
    pub davidson: Option<davidson::Controls>,
    /// How the polarisation's matrix elements are obtained.
    pub elements: Elements,
}

impl Controls {
    /// The defaults for a mesh, a band count and a dielectric cutoff: band
    /// edges at Γ, a linearised solution, the Madelung exchange, no
    /// ladders.
    #[must_use]
    pub fn new(mesh: [usize; 3], bands: usize, cutoff: f64) -> Self {
        Self {
            mesh,
            bands,
            cutoff,
            states: States::Edges(vec![0]),
            continuation: Continuation::default(), // as qemicore_corr::gw
            solution: Solution::Linearised,
            singularity: Singularity::Madelung, // consistent with the head of W^c
            self_consistency: SelfConsistency::OneShot,
            band_step: None,
            cutoff_step: None,
            davidson: None,
            elements: Elements::Automatic,
        }
    }
}

/// One state's quasiparticle energy and its parts, Hartree.
#[derive(Debug, Clone)]
pub struct Quasiparticle {
    /// Mesh point.
    pub kpoint: usize,
    /// Its reciprocal fractional coordinates.
    pub fractional: [f64; 3],
    /// Band.
    pub band: usize,
    /// Kohn–Sham level `ε`.
    pub mean_field: f64,
    /// `Σ^x` with the chosen kernel.
    pub exchange: f64,
    /// `Σ^x` with the Spencer–Alavi kernel.
    pub exchange_truncated: f64,
    /// `Σ^x` with the Madelung term.
    pub exchange_madelung: f64,
    /// `⟨v_xc⟩`.
    pub potential: f64,
    /// `Re Σ^c` where the equation was solved (linearised: at `ε`).
    pub correlation: f64,
    /// `Z = 1/(1 − Re Σ^c')`.
    pub renormalisation: f64,
    /// The quasiparticle energy `E`.
    pub energy: f64,
    /// Newton steps (one when linearised).
    pub iterations: u32,
    /// The change of `E` when the Padé approximant is refitted with two
    /// fewer points.
    pub continuation_spread: f64,
    /// The error budget of `energy`; partial.
    pub budget: Budget,
}

/// The quasiparticle energies of every state at one setting of a ladder.
#[derive(Debug, Clone, PartialEq)]
pub struct Rung {
    /// Bands in the polarisation and the sum.
    pub bands: usize,
    /// Dielectric cutoff, Hartree.
    pub cutoff: f64,
    /// One per state, in the order of [`GwResult::quasiparticles`].
    pub energies: Vec<f64>,
}

/// What a periodic G₀W₀ run produced.
#[derive(Debug, Clone)]
pub struct GwResult {
    /// One per state, ordered by mesh point, then band.
    pub quasiparticles: Vec<Quasiparticle>,
    /// Mesh divisions.
    pub mesh: [usize; 3],
    /// Bands in the polarisation and the sum.
    pub bands: usize,
    /// Dielectric cutoff, Hartree.
    pub cutoff: f64,
    /// Doubly occupied bands.
    pub occupied: usize,
    /// The Fermi level of the continuation, midgap, Hartree.
    pub fermi_level: f64,
    /// Lowest empty minus highest occupied Kohn–Sham level over the mesh.
    pub kohn_sham_gap: f64,
    /// Lowest empty minus highest occupied quasiparticle energy among the
    /// computed states, when both sides were computed.
    pub gap: Option<f64>,
    /// The static (`ν = 0`) macroscopic dielectric tensor of the RPA on
    /// this mesh, with and without local fields.
    pub macroscopic: Macroscopic,
    /// `ξ` of the Born–von Kármán supercell, Hartree.
    pub madelung: f64,
    /// The Spencer–Alavi radius, Bohr.
    pub truncation_radius: f64,
    /// Plane waves of the largest dielectric matrix.
    pub plane_waves: usize,
    /// Imaginary-axis nodes of the frequency integral, Hartree.
    pub nodes: Vec<f64>,
    /// The band ladder, main setting first, when run.
    pub band_ladder: Vec<Rung>,
    /// The cutoff ladder, main setting first, when run.
    pub cutoff_ladder: Vec<Rung>,
    /// Largest measured relative odd part of the polarisation.
    pub odd: f64,
    /// Largest eigenpair residual of the states, Hartree.
    pub largest_residual: f64,
    /// Conditions the caller should know about.
    pub warnings: Vec<String>,
    /// Approximations whose error is not estimated (every budget lists them).
    pub omitted: Vec<String>,
}

impl GwResult {
    /// The quasiparticle of `band` at mesh point `kpoint`, if computed.
    #[must_use]
    pub fn get(&self, kpoint: usize, band: usize) -> Option<&Quasiparticle> {
        self.quasiparticles
            .iter()
            .find(|q| q.kpoint == kpoint && q.band == band)
    }
}

/// Refuse what is out of scope by name.
fn check_scope(ground: &Ground, controls: &Controls) -> Result<()> {
    let what = match controls.self_consistency {
        SelfConsistency::OneShot => None,
        SelfConsistency::Eigenvalue => Some("eigenvalue-self-consistent periodic GW (evGW)"),
        SelfConsistency::Quasiparticle => Some("quasiparticle-self-consistent periodic GW (qsGW)"),
    };
    if let Some(what) = what {
        return Err(unsupported(what, "only one-shot G0W0 is implemented"));
    }
    if ground.effective_potential().len() != 1 {
        return Err(unsupported(
            "periodic G0W0 of a spin-polarised ground state",
            "closed-shell insulators only; run the ground state unpolarised",
        ));
    }
    if ground.exchange.is_some() {
        return Err(unsupported(
            "periodic G0W0 from a hybrid ground state",
            "the non-self-consistent states would miss the exact-exchange operator and v_xc would be its semilocal part only; start from LDA or a GGA",
        ));
    }
    if ground.kinetic_potential().is_some() {
        return Err(unsupported(
            "periodic G0W0 from a meta-GGA ground state",
            "the kinetic-energy-density term is not carried into the non-self-consistent states; start from LDA or a GGA",
        ));
    }
    if ground.hubbard_potential().is_some() {
        return Err(unsupported(
            "periodic G0W0 from a DFT+U ground state",
            "the Hubbard term is not carried into the non-self-consistent states",
        ));
    }
    let system = ground.system();
    if system.periodic() != [true; 3] {
        return Err(unsupported(
            "periodic G0W0 of a slab",
            "the dipole sawtooth is not lattice-periodic; use a cell periodic in all three directions",
        ));
    }
    if system.grid_factor() < 1.0 {
        return Err(unsupported(
            format!(
                "periodic G0W0 on a density grid {} of the default",
                system.grid_factor()
            ),
            "pair densities of two states need the grid that holds four times the cutoff; leave the density grid factor at one or above",
        ));
    }
    if !matches!(ground.settings().occupations, Occupations::Fixed) {
        return Err(unsupported(
            "periodic G0W0 of a smeared ground state",
            "insulators with fixed occupations only; a metal's Fermi surface is not treated",
        ));
    }
    if !(controls.cutoff.is_finite() && controls.cutoff > 0.0 && controls.cutoff <= system.cutoff())
    {
        return Err(invalid(
            "wannier.gw.cutoff",
            format!(
                "the dielectric cutoff {} Ha must be positive and at most the wavefunction cutoff {} Ha",
                controls.cutoff,
                system.cutoff()
            ),
        ));
    }
    if controls
        .cutoff_step
        .is_some_and(|s| !(s.is_finite() && s > 0.0 && controls.cutoff - 2.0 * s > 0.0))
    {
        return Err(invalid(
            "wannier.gw.cutoff_step",
            "a cutoff step must be positive and leave two lower cutoffs above zero",
        ));
    }
    Ok(())
}

/// The doubly occupied band count, the highest occupied and the lowest
/// empty level of an insulating set; refuse a metal.
fn insulator(bloch: &Bloch) -> Result<(usize, f64, f64)> {
    let occupations = bloch.occupations(0);
    let occupied = occupations
        .iter()
        .filter(|&&f| f > 1.0 - OCCUPATION_TOLERANCE)
        .count();
    if occupied == 0 || occupied >= bloch.bands() {
        return Err(invalid(
            "wannier.gw.bands",
            format!(
                "{occupied} full bands of {}: G0W0 needs an occupied and an empty band",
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
                    "periodic G0W0 of a metal: the occupations at mesh point {k} are not those of {occupied} full bands"
                ),
                "insulators only",
            ));
        }
        let energies = bloch.eigenvalues(k);
        top = top.max(energies[occupied - 1]);
        bottom = bottom.min(energies[occupied]);
    }
    let gap = bottom - top;
    if gap.is_nan() || gap < GAP_FLOOR {
        return Err(unsupported(
            format!(
                "periodic G0W0 of a metal or semimetal: the lowest empty level lies {gap:e} Ha above the highest occupied one across the mesh"
            ),
            "insulators with a gap of at least 1e-6 Ha only",
        ));
    }
    Ok((occupied, top, bottom))
}

/// Refuse a band count that cuts a degenerate multiplet at some mesh point
/// (the states kept at `k` and `−k` would differ).
fn check_multiplets(bloch: &Bloch, bands: usize) -> Result<()> {
    for k in 0..bloch.kpoints() {
        let energies = bloch.eigenvalues(k);
        let split = energies[bands] - energies[bands - 1];
        if split < MULTIPLET_TOLERANCE {
            return Err(unsupported(
                format!(
                    "periodic G0W0 with a band count that splits a degenerate multiplet: bands {} and {bands} at mesh point {k} lie {split:e} Ha apart",
                    bands - 1
                ),
                "the self-energy sum and the polarisation would break time-reversal symmetry; take one band more or fewer",
            ));
        }
    }
    Ok(())
}

/// The states, sorted by mesh point and band and deduplicated.
fn resolve_states(
    states: &States,
    bloch: &Bloch,
    occupied: usize,
    bands: usize,
) -> Result<Vec<(usize, usize)>> {
    let mut list: Vec<(usize, usize)> = match states {
        States::Edges(points) => points
            .iter()
            .flat_map(|&k| [(k, occupied - 1), (k, occupied)])
            .collect(),
        States::Listed(list) => list.clone(),
    };
    list.sort_unstable();
    list.dedup();
    if list.is_empty() || list.len() > MAX_STATES {
        return Err(invalid(
            "wannier.gw.states",
            format!(
                "between one and {MAX_STATES} states are computed, not {}",
                list.len()
            ),
        ));
    }
    if let Some(&(k, band)) = list
        .iter()
        .find(|&&(k, band)| k >= bloch.kpoints() || band >= bands)
    {
        return Err(invalid(
            "wannier.gw.states",
            format!(
                "state (mesh point {k}, band {band}) is outside the {} mesh points and {bands} bands",
                bloch.kpoints()
            ),
        ));
    }
    Ok(list)
}

/// Everything the self-energy of every rung shares.
struct Shared<'a> {
    bloch: &'a Bloch,
    states: &'a [(usize, usize)],
    pairs: &'a [pairs::StatePairs],
    fixed: &'a [f64],
    madelung: f64,
    supercell_volume: f64,
    fermi: f64,
    nodes: &'a [f64],
    weights: &'a [f64],
    evaluation: &'a [f64],
    continuation: &'a Continuation,
    solution: Solution,
}

/// The solved equation of every state and its continuation spread, for the
/// lowest `bands` bands and the screen `screen` (its first entry `ν = 0`,
/// then the nodes).
fn solve_rung(
    ctx: &Ctx,
    shared: &Shared<'_>,
    screen: &screened::Screen,
    bands: usize,
) -> Result<Vec<(qp::Solved, f64)>> {
    let bloch = shared.bloch;
    let count = bloch.kpoints();
    let mut sigma = vec![vec![Complex::ZERO; shared.evaluation.len()]; shared.states.len()];
    for (j, (&nu, &weight)) in shared.nodes.iter().zip(shared.weights).enumerate() {
        ctx.check_cancelled()?;
        let entry = j + 1;
        let correlation = screened::correlation(
            ctx,
            bloch,
            &screen.polarisations[entry].polarisation,
            &screen.limits[entry].limit,
            shared.madelung,
        )?;
        // W^c_{nk,mk'}(iν) for every state and k', all m, in parallel; the
        // sums below are serial in (state, k', m) order.
        let elements: Vec<Vec<Vec<f64>>> = shared
            .pairs
            .par_iter()
            .map(|pair| {
                (0..count)
                    .map(|other| {
                        let q = pair.transfer[other];
                        pair.elements[other][..bands]
                            .iter()
                            .map(|x| {
                                screened::contract(&correlation, q, x, shared.supercell_volume)
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        for (state, per_state) in elements.iter().enumerate() {
            for (other, per_k) in per_state.iter().enumerate() {
                let energies = bloch.eigenvalues(other);
                for (m, &w) in per_k.iter().enumerate() {
                    for (slot, &omega) in sigma[state].iter_mut().zip(shared.evaluation) {
                        let shifted = Complex::new(shared.fermi - energies[m], omega);
                        let denominator = shifted * shifted + Complex::real(nu * nu);
                        // shifted / denominator = shifted · conj(denominator) / |denominator|².
                        let value = shifted * denominator.conj();
                        *slot += value
                            .scale(-weight * w / (std::f64::consts::PI * denominator.norm_sqr()));
                    }
                }
            }
        }
    }
    let c = shared.continuation;
    let primary = ac::selection(shared.evaluation.len(), c.pade_points, c.step_ratio)?;
    let secondary = ac::selection(shared.evaluation.len(), c.pade_points - 2, c.step_ratio)?;
    let points: Vec<Complex> = shared
        .evaluation
        .iter()
        .map(|&w| Complex::new(shared.fermi, w))
        .collect();
    let fit = |values: &[Complex], chosen: &[usize]| {
        let z: Vec<Complex> = chosen.iter().map(|&k| points[k]).collect();
        let f: Vec<Complex> = chosen.iter().map(|&k| values[k]).collect();
        ac::Pade::fit(&z, &f)
    };
    let mut out = Vec::with_capacity(shared.states.len());
    for (index, (&(k, band), values)) in shared.states.iter().zip(&sigma).enumerate() {
        let pade = fit(values, &primary)?;
        let level = bloch.eigenvalues(k)[band];
        let solved = qp::solve(
            band,
            level,
            shared.fixed[index],
            shared.solution,
            QP_TOLERANCE,
            QP_MAX_ITERATIONS,
            |w| {
                let (v, d) = pade.evaluate(Complex::real(w));
                (v.re, d.re)
            },
        )?;
        // The whole equation solved again on the refitted approximant: for a
        // linearised solution the self-energy is taken at the mean-field
        // level, so comparing the two approximants at the quasiparticle
        // energy would measure the slope times the shift instead.
        let alternative = fit(values, &secondary)?;
        let refitted = qp::solve(
            band,
            level,
            shared.fixed[index],
            shared.solution,
            QP_TOLERANCE,
            QP_MAX_ITERATIONS,
            |w| {
                let (v, d) = alternative.evaluate(Complex::real(w));
                (v.re, d.re)
            },
        )?;
        let spread = (refitted.energy - solved.energy).abs();
        if !spread.is_finite() {
            return Err(numeric(
                "qemicore_wannier::gw pade",
                format!(
                    "state (mesh point {k}, band {band}): the refitted continuation is not finite at the quasiparticle energy"
                ),
            ));
        }
        out.push((solved, spread));
    }
    Ok(out)
}

fn polarisation_controls(controls: &Controls, bands: usize, cutoff: f64) -> polarisation::Controls {
    polarisation::Controls {
        bands,
        cutoff,
        target: Vec::new(),
        elements: controls.elements,
    }
}

/// The error budget of one quasiparticle energy.
fn budget(
    shift: f64,
    spread: f64,
    singular: f64,
    bands: Option<f64>,
    cutoff: Option<f64>,
    omitted: &[String],
) -> Budget {
    let mut budget = Budget::new();
    budget.push(ErrorTerm {
        source: Some(format!(
            "one-shot G0W0: starting-point dependence and missing vertex, {METHOD_FRACTION} x the quasiparticle shift"
        )),
        ..ErrorTerm::symmetric(TermKind::Method, METHOD_FRACTION * shift, ConfidenceBasis::Heuristic)
    });
    budget.push(ErrorTerm {
        source: Some(
            "frequency treatment: Padé refit with two fewer points (analytic continuation from the imaginary axis)"
                .into(),
        ),
        ..ErrorTerm::symmetric(TermKind::Numeric, spread, ConfidenceBasis::Heuristic)
    });
    budget.push(ErrorTerm {
        source: Some(
            "q → 0 treatment: Spencer–Alavi against Madelung exchange, the size of the singular term on this mesh"
                .into(),
        ),
        ..ErrorTerm::symmetric(TermKind::KPoint, singular, ConfidenceBasis::Heuristic)
    });
    if let Some(step) = bands {
        budget.push(ErrorTerm {
            source: Some(
                "empty bands: the last step of the band ladder, not an extrapolation".into(),
            ),
            ..ErrorTerm::symmetric(TermKind::Basis, step, ConfidenceBasis::Heuristic)
        });
    }
    if let Some(step) = cutoff {
        budget.push(ErrorTerm {
            source: Some("dielectric cutoff: the last step of the cutoff ladder".into()),
            ..ErrorTerm::symmetric(TermKind::PlaneWaveCutoff, step, ConfidenceBasis::Heuristic)
        });
    }
    budget.omitted = omitted.to_vec();
    budget
}

/// G₀W₀ quasiparticle energies of the insulating, semilocal plane-wave
/// ground state `ground` (see the module docs).
///
/// # Errors
/// `QError::Unsupported` for a metal (smeared occupations, a partially
/// filled band, or overlapping bands), a spin-polarised, hybrid, meta-GGA,
/// DFT+U or slab ground state, a density grid below the default, a band
/// count that splits a degenerate multiplet, self-consistency beyond G₀W₀
/// and states without time-reversal symmetry; `QError::InvalidInput` for
/// an unconverged ground state, a dielectric cutoff that is not positive or
/// exceeds the wavefunction cutoff, band counts that leave no empty band,
/// invalid ladder steps, states outside the set and invalid continuation
/// settings; `QError::Numeric` for a quasiparticle equation that does not
/// converge or a continuation that cannot be fitted; and every refusal of
/// [`bloch::run`], [`polarisation::imaginary`] and
/// [`crate::head::imaginary`]. Memory and cancellation errors propagate.
#[allow(clippy::too_many_lines)] // Refusals, the states, the pairs, the rungs, then the record.
pub fn run(ctx: &Ctx, ground: &Ground, controls: &Controls) -> Result<GwResult> {
    ctx.check_cancelled()?;
    check_scope(ground, controls)?;
    if controls.bands == 0 {
        return Err(invalid("wannier.gw.bands", "at least one band is required"));
    }
    // One band more than used, so that the band count can be checked not to
    // cut a multiplet.
    let bloch = bloch::run(
        ctx,
        ground,
        &bloch::Controls {
            mesh: controls.mesh,
            bands: controls.bands + 1,
            davidson: controls.davidson,
        },
    )?;
    run_with(ctx, ground, &bloch, controls)
}

/// As [`run`], on states `bloch` that [`bloch::run`] computed from `ground`
/// on the mesh `controls.mesh` with at least `controls.bands + 1` bands
/// (the last one only checks that the band count does not cut a multiplet),
/// so that several settings can share one set; `controls.davidson` is not
/// used.
///
/// # Errors
/// As [`run`]; refuses a set on another mesh, cell or grid, without atoms,
/// or with too few bands.
#[allow(clippy::too_many_lines)] // Refusals, the states, the pairs, the rungs, then the record.
pub fn run_with(
    ctx: &Ctx,
    ground: &Ground,
    bloch: &Bloch,
    controls: &Controls,
) -> Result<GwResult> {
    let ctx = ctx.child("wannier/g0w0");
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
            "wannier.gw.bloch",
            "the states must come from bloch::run on this ground state and on the mesh of the controls",
        ));
    }
    if bloch.bands() <= controls.bands {
        return Err(invalid(
            "wannier.gw.bloch",
            format!(
                "{} bands computed for a band count of {}: one more is needed to check that the count does not cut a multiplet",
                bloch.bands(),
                controls.bands
            ),
        ));
    }
    let c = controls.continuation;
    if !(c.quadrature > 0
        && c.scale.is_finite()
        && c.scale > 0.0
        && c.fit_cutoff.is_finite()
        && c.fit_cutoff > 0.0
        && c.pade_points >= 4
        && c.pade_points.is_multiple_of(2)
        && c.step_ratio.is_finite()
        && c.step_ratio > 0.0)
    {
        return Err(invalid(
            "wannier.gw.continuation",
            format!(
                "{c:?}: needs quadrature points, a positive scale and cutoff, an even number of at least four Padé points and a positive step ratio"
            ),
        ));
    }
    let bands = controls.bands;
    if bands == 0 {
        return Err(invalid("wannier.gw.bands", "at least one band is required"));
    }
    let (occupied, top, bottom) = insulator(bloch)?;
    let mut band_counts = vec![bands];
    if let Some(step) = controls.band_step {
        band_counts.extend([bands.saturating_sub(step), bands.saturating_sub(2 * step)]);
    }
    if step_invalid(&band_counts, occupied) {
        return Err(invalid(
            "wannier.gw.bands",
            format!(
                "band counts {band_counts:?} must each exceed the {occupied} occupied bands and be distinct"
            ),
        ));
    }
    for &count in &band_counts {
        check_multiplets(bloch, count)?;
    }
    let states = resolve_states(&controls.states, bloch, occupied, bands)?;

    let grid = system.grid();
    let cell = bloch.cell();
    let count = bloch.kpoints();
    let parts = pairs::periodic_parts(ctx, grid, bloch, bands)?;
    let madelung = supercell_madelung(ctx, bloch)?;
    let truncated = Kernel::spencer_alavi(&cell, count)?;
    let truncation_radius = match truncated {
        Kernel::Truncated { radius } => radius,
        Kernel::Screened { .. } => 0.0,
    };
    let spheres: Vec<Vec<[i32; 3]>> = (0..count)
        .map(|q| polarisation::sphere(bloch, q, controls.cutoff).map(|s| s.vectors))
        .collect::<Result<_>>()?;
    let plane_waves = spheres.iter().map(Vec::len).max().unwrap_or(0);
    let setup = pairs::PairSetup {
        grid,
        cell: &cell,
        bloch,
        parts: &parts,
        bands,
        occupied,
        spheres: &spheres,
        truncated,
        madelung,
    };
    let potential = &ground.xc_potential()[0];
    let mut state_pairs = Vec::with_capacity(states.len());
    let mut potentials = Vec::with_capacity(states.len());
    for &(k, band) in &states {
        state_pairs.push(pairs::state_pairs(ctx, &setup, k, band)?);
        potentials.push(pairs::potential_diagonal(&parts[k][band], potential)?);
    }
    drop(parts);
    let fixed: Vec<f64> = state_pairs
        .iter()
        .zip(&potentials)
        .map(|(p, v)| {
            let exchange = match controls.singularity {
                Singularity::SpencerAlavi => p.exchange_truncated,
                Singularity::Madelung => p.exchange_madelung,
            };
            exchange - v
        })
        .collect();

    let (nodes, weights) = ac::grid(c.quadrature, c.scale);
    let frequencies: Vec<f64> = std::iter::once(0.0).chain(nodes.iter().copied()).collect();
    let evaluation: Vec<f64> = frequencies
        .iter()
        .copied()
        .filter(|&w| w < c.fit_cutoff)
        .collect();
    let fermi = 0.5 * (top + bottom);
    let shared = Shared {
        bloch,
        states: &states,
        pairs: &state_pairs,
        fixed: &fixed,
        madelung,
        supercell_volume: count as f64 * cell.volume(),
        fermi,
        nodes: &nodes,
        weights: &weights,
        evaluation: &evaluation,
        continuation: &c,
        solution: controls.solution,
    };

    let main_screen = screened::screen(
        ctx,
        bloch,
        &polarisation_controls(controls, bands, controls.cutoff),
        &frequencies,
    )?;
    let macroscopic = crate::crpa::macroscopic_dielectric(
        ctx,
        &main_screen.polarisations[0].polarisation.points[0],
        &main_screen.limits[0].limit,
    )?;
    let mut odd = main_screen.odd;
    let main = solve_rung(ctx, &shared, &main_screen, bands)?;
    let energies = |solved: &[(qp::Solved, f64)]| solved.iter().map(|s| s.0.energy).collect();
    let mut cutoff_ladder = Vec::new();
    if let Some(step) = controls.cutoff_step {
        cutoff_ladder.push(Rung {
            bands,
            cutoff: controls.cutoff,
            energies: energies(&main),
        });
        for lower in [controls.cutoff - step, controls.cutoff - 2.0 * step] {
            let screen = main_screen.truncated(lower)?;
            let solved = solve_rung(ctx, &shared, &screen, bands)?;
            cutoff_ladder.push(Rung {
                bands,
                cutoff: lower,
                energies: energies(&solved),
            });
        }
    }
    drop(main_screen);
    let mut band_ladder = Vec::new();
    if controls.band_step.is_some() {
        band_ladder.push(Rung {
            bands,
            cutoff: controls.cutoff,
            energies: energies(&main),
        });
        for &fewer in &band_counts[1..] {
            let screen = screened::screen(
                ctx,
                bloch,
                &polarisation_controls(controls, fewer, controls.cutoff),
                &frequencies,
            )?;
            odd = odd.max(screen.odd);
            let solved = solve_rung(ctx, &shared, &screen, fewer)?;
            band_ladder.push(Rung {
                bands: fewer,
                cutoff: controls.cutoff,
                energies: energies(&solved),
            });
        }
    }

    let mut omitted = vec![
        KPOINT_OMISSION.to_string(),
        WINGS_OMISSION.to_string(),
        PSEUDOPOTENTIAL_OMISSION.to_string(),
        CUTOFF_OMISSION.to_string(),
    ];
    if controls.band_step.is_none() {
        omitted.push("empty bands: no band ladder was run (Controls::band_step)".into());
    }
    if controls.cutoff_step.is_none() {
        omitted.push("dielectric cutoff: no cutoff ladder was run (Controls::cutoff_step)".into());
    }
    let last_step = |ladder: &[Rung], index: usize| -> Option<f64> {
        (ladder.len() > 1).then(|| (ladder[0].energies[index] - ladder[1].energies[index]).abs())
    };
    let mut warnings = Vec::new();
    let mut quasiparticles = Vec::with_capacity(states.len());
    for (index, (&(k, band), (solved, spread))) in states.iter().zip(&main).enumerate() {
        let pair = &state_pairs[index];
        let level = bloch.eigenvalues(k)[band];
        let exchange = match controls.singularity {
            Singularity::SpencerAlavi => pair.exchange_truncated,
            Singularity::Madelung => pair.exchange_madelung,
        };
        if !(solved.renormalisation > 0.0 && solved.renormalisation <= 1.0) {
            warnings.push(format!(
                "state (mesh point {k}, band {band}): renormalisation Z = {:.3} outside (0, 1], a satellite or a poor continuation",
                solved.renormalisation
            ));
        }
        let iterative = if matches!(controls.solution, Solution::Iterative) {
            QP_TOLERANCE
        } else {
            0.0
        };
        quasiparticles.push(Quasiparticle {
            kpoint: k,
            fractional: bloch.kpoint(k),
            band,
            mean_field: level,
            exchange,
            exchange_truncated: pair.exchange_truncated,
            exchange_madelung: pair.exchange_madelung,
            potential: potentials[index],
            correlation: solved.correlation,
            renormalisation: solved.renormalisation,
            energy: solved.energy,
            iterations: solved.iterations,
            continuation_spread: *spread,
            budget: budget(
                (solved.energy - level).abs(),
                spread + iterative,
                (pair.exchange_truncated - pair.exchange_madelung).abs(),
                last_step(&band_ladder, index),
                last_step(&cutoff_ladder, index),
                &omitted,
            ),
        });
    }
    let highest = quasiparticles
        .iter()
        .filter(|q| q.band < occupied)
        .map(|q| q.energy)
        .reduce(f64::max);
    let lowest = quasiparticles
        .iter()
        .filter(|q| q.band >= occupied)
        .map(|q| q.energy)
        .reduce(f64::min);
    let gap = highest.zip(lowest).map(|(h, l)| l - h);
    Ok(GwResult {
        quasiparticles,
        mesh: controls.mesh,
        bands,
        cutoff: controls.cutoff,
        occupied,
        fermi_level: fermi,
        kohn_sham_gap: bottom - top,
        gap,
        macroscopic,
        madelung,
        truncation_radius,
        plane_waves,
        nodes,
        band_ladder,
        cutoff_ladder,
        odd,
        largest_residual: bloch.largest_residual(),
        warnings,
        omitted,
    })
}

/// Whether the band counts of a ladder fail: one at or below the occupied
/// count, or a repeat.
fn step_invalid(counts: &[usize], occupied: usize) -> bool {
    counts.iter().any(|&c| c <= occupied) || counts.windows(2).any(|w| w[0] <= w[1])
}
