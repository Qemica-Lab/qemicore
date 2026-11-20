//! One-shot G₀W₀ quasiparticle energies of closed-shell molecules in a
//! Gaussian basis. **Research track**, not a deliverable.
//!
//! # What is computed
//!
//! Hedin's GW approximation to the self-energy, taken once from a mean-field
//! reference (Hartree–Fock or Kohn–Sham) without self-consistency: the
//! quasiparticle energy of orbital `n` solves
//!
//! ```text
//! E_n = ε_n + Re Σ^c_nn(E_n) + Σ^x_nn − v^mf_nn
//! ```
//!
//! where `Σ^x_nn = −Σ_i (ni|in)` is the exchange self-energy (Fock exchange
//! of the reference density), `v^mf` the exchange–correlation potential the
//! reference was built with (`−K` for Hartree–Fock, `v_xc` for a
//! semilocal functional, `v_xc + α(−K)` for a hybrid), and `Σ^c` the
//! correlation self-energy `i G₀ W₀^c` with `W₀` screened by the direct RPA
//! of the reference. A Hartree–Fock reference has `Σ^x = v^mf` and only the
//! correlation shifts its levels.
//!
//! Everything is built from a three-index factorisation of the Coulomb
//! interaction, `(pq|rs) ≈ Σ_P B^P_pq B^P_rs`: density fitting over an
//! auxiliary basis ([`qemicore_ints::df`], the RI formulation) or a pivoted
//! Cholesky decomposition of the exact integrals ([`qemicore_ints::cholesky`],
//! which at a tight threshold is the exact-integral answer). See
//! [`Interaction`]. The ionisation potential and electron affinity are
//! `−E_HOMO` and `−E_LUMO`.
//!
//! # Two frequency treatments
//!
//! - [`Frequency::Exact`] — the fully analytic self-energy of
//!   [`exact`]: the RPA eigenproblem resolves `W` into its poles and the
//!   frequency integral is done in closed form (van Setten, Weigend and Evers
//!   2013). Exact for the given interaction; `O(N⁶)`; tiny molecules only.
//! - [`Frequency::AnalyticContinuation`] — the self-energy on the imaginary
//!   axis by quadrature and a Padé continuation to the real axis
//!   ([`ac`]; Zhu and Chan 2021, PySCF's `gw_ac.py`). `O(N⁴)`; the scalable
//!   path, accurate for valence states and not for core states.
//!
//! Both are measured against PySCF 2.13 in `tests/gw.rs`.
//!
//! # Error budget
//!
//! Per quasiparticle, all heuristic:
//!
//! - **Method** — the starting-point dependence of a one-shot calculation and
//!   the missing vertex: half the quasiparticle shift `|E − ε|`. On water in
//!   cc-pVDZ the HOMO moves by 36 mHa between a Hartree–Fock and a PBE start
//!   (`tests/gw.rs`), which this covers at the PBE start and not at the
//!   Hartree–Fock one, whose shift is small; neither start is the answer.
//! - **Numeric** — for the continuation only: the change of `E` when the
//!   quasiparticle equation is solved again, linearised or iterated as the
//!   first, on the Padé approximant refitted with two fewer points, an
//!   internal estimate of the continuation error, plus the quasiparticle
//!   tolerance. (Comparing the two approximants' self-energies at `E` instead
//!   would, for a linearised solution whose `Σ^c` was taken at `ε`, add the
//!   self-energy's slope times the shift.)
//! - **Factorization** — auxiliary-basis incompleteness:
//!   [`RI_ERROR`] for a fitted interaction, [`CHOLESKY_ERROR_FACTOR`] times
//!   the threshold for a Cholesky one.
//!
//! The orbital-basis incompleteness is not budgeted. Quasiparticle energies
//! converge slowly with the basis (tenths of an eV between double and
//! quadruple zeta for a molecular IP), and a cc-pVDZ number is not a
//! basis-set limit.
//!
//! # What is not here
//!
//! - **Open shells**: refused by name ([`Reference::unpaired`]).
//! - **Self-consistency beyond G₀W₀** (eigenvalue-self-consistent evGW,
//!   quasiparticle-self-consistent qsGW): refused by name
//!   ([`SelfConsistency`]).
//! - Off-diagonal self-energy elements, the contour-deformation frequency
//!   treatment, the spectral function, total energies (Galitskii–Migdal),
//!   and vertex corrections.
//! - Frozen core is supported ([`GwSettings::frozen_core`]): the lowest
//!   orbitals are removed from the polarisability and from the self-energy
//!   sum (not from the exchange), as PySCF's `frozen` does; asking for a
//!   frozen orbital's quasiparticle is refused.
//!
//! # Toward the periodic (plane-wave) G₀W₀
//!
//! The equations are the same; the representation is not. In plane waves
//! the auxiliary index becomes the reciprocal vector `G` at each momentum
//! transfer `q`, `B^P_nm` becomes the pair density
//! `M^{nm}_G(k, q) = ⟨n k|e^{−i(q+G)·r}|m k−q⟩` scaled by `v(q+G)^{1/2}`,
//! and `(1 − Π)⁻¹` becomes the symmetrised inverse dielectric matrix
//! `ε⁻¹_{GG'}(q, iω)`. What exists, and where:
//!
//! - The imaginary-frequency polarisation `P_{GG'}(q, iω)` from Kohn–Sham
//!   states, its pair densities, and the screened interaction
//!   `[1 − vP]⁻¹v` on an imaginary grid: `qemicore_wannier::polarisation`
//!   and `qemicore_wannier::frequency` (built for constrained RPA, so with
//!   a target-band exclusion that a GW caller sets empty).
//! - The head and wings at `q → 0` by k·p perturbation theory with the
//!   nonlocal commutator: `qemicore_wannier::head`, and the macroscopic
//!   dielectric constant: `qemicore_wannier::crpa`.
//! - The plane-wave density-functional perturbation path's dielectric
//!   response: `qemicore_pw::dfpt`.
//!
//! What `qemicore-pw` would have to provide in addition: (1) many converged
//! empty bands — the correlation self-energy's sum over states converges
//! slowly, typically hundreds of bands for a small cell; (2) pair densities
//! between bands at `k` and `k − q` over the full (not irreducible) k mesh,
//! or the symmetry rotations of the states; (3) the exchange self-energy
//! with the integrable `q → 0` Coulomb singularity treated (an auxiliary-
//! function or spherical-average correction, as the plane-wave hybrid path
//! needs anyway); (4) the diagonal `⟨nk|v_xc|nk⟩` of the potential the
//! states were converged in, nonlinear core correction included; (5) the
//! head and wings of `ε⁻¹(q → 0, iω)` and their angular average over the
//! direction of `q`. The continuation ([`ac::Pade`]) and the quasiparticle
//! equation ([`qp::solve`]) here are representation-independent and carry
//! over unchanged. The layering decides where it lives: the polarisation is
//! in `qemicore-wannier`, above this crate, so a periodic G₀W₀ belongs there
//! or in a crate above it, reading this module's numerics — not here.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_ints::cholesky::Cholesky;
use qemicore_ints::df::Fitted;
use qemicore_tensor::complex::Complex;
use qemicore_tensor::dense::Matrix;

pub mod ac;
pub mod exact;
pub mod mo;
pub mod qp;
pub mod screening;

pub use mo::{MoTensor, diagonal};

/// Auxiliary-basis error budgeted on a quasiparticle energy from a fitted
/// interaction, Hartree. Heuristic: on water in cc-pVDZ with cc-pVDZ-RIFIT
/// the fitted HOMO and LUMO differ from the exact-integral ones by 1.4–3.7·10⁻⁵
/// Ha (`tests/gw.rs`); this is the largest with a factor of about three.
pub const RI_ERROR: f64 = 1e-4;

/// Multiple of the Cholesky threshold budgeted on a quasiparticle energy
/// from a Cholesky interaction. Heuristic: the threshold bounds a residual
/// integral under the decomposition's premise, and a quasiparticle energy is
/// a sum of many of them.
pub const CHOLESKY_ERROR_FACTOR: f64 = 10.0;

/// Fraction of the quasiparticle shift budgeted as the method error.
pub const METHOD_FRACTION: f64 = 0.5;

/// The three-index factorisation of the Coulomb interaction the calculation
/// runs over: `(μν|λσ) ≈ Σ_P B^P_μν B^P_λσ`, `rank × nbf²` row-major.
#[derive(Debug, Clone, Copy)]
pub struct Interaction<'a> {
    /// Basis functions.
    pub nbf: usize,
    /// Vectors `P`.
    pub rank: usize,
    /// `B^P_μν` at `P·nbf² + μ·nbf + ν`.
    pub vectors: &'a [f64],
    /// Where the vectors came from, for the budget and the result.
    pub source: Source<'a>,
}

/// The origin of an [`Interaction`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Source<'a> {
    /// Density fitting over a named auxiliary basis.
    Fitted {
        /// Display name of the auxiliary basis.
        auxiliary: &'a str,
        /// Auxiliary functions the basis offered before near-null metric
        /// directions were dropped.
        offered: usize,
    },
    /// Pivoted Cholesky decomposition of the exact integrals.
    Cholesky {
        /// The pivot threshold it stopped at, Hartree.
        threshold: f64,
    },
}

impl<'a> Interaction<'a> {
    /// A density-fitted interaction.
    #[must_use]
    pub fn fitted(fitted: &'a Fitted, auxiliary: &'a str) -> Self {
        Self {
            nbf: fitted.nbf,
            rank: fitted.naux,
            vectors: &fitted.b,
            source: Source::Fitted {
                auxiliary,
                offered: fitted.naux_offered,
            },
        }
    }

    /// A Cholesky-decomposed interaction, decomposed at `threshold`.
    #[must_use]
    pub fn cholesky(cholesky: &'a Cholesky, threshold: f64) -> Self {
        Self {
            nbf: cholesky.nbf,
            rank: cholesky.rank,
            vectors: &cholesky.vectors,
            source: Source::Cholesky { threshold },
        }
    }
}

/// The converged mean-field reference.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// MO coefficients, `nbf × nmo`, orbitals in columns.
    pub coefficients: &'a Matrix<f64>,
    /// Canonical orbital energies, occupied block first.
    pub orbital_energies: &'a [f64],
    /// Doubly occupied orbitals.
    pub occupied: usize,
    /// Unpaired electrons (multiplicity − 1); anything but zero is refused.
    pub unpaired: usize,
    /// `⟨p|v^mf|p⟩` for every orbital: the exchange–correlation potential
    /// of the reference (`−K` for Hartree–Fock), e.g. from [`diagonal`].
    pub potential: &'a [f64],
    /// `⟨p|Σ^x|p⟩` for every orbital from exact integrals, or `None` to
    /// compute it from the interaction ([`MoTensor::exchange`]). Supplying it
    /// keeps `Σ^x − v^mf` free of the fitting error, which for a
    /// Hartree–Fock reference makes it exactly zero.
    pub exchange: Option<&'a [f64]>,
}

/// How the frequency dependence of the self-energy is treated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Frequency {
    /// Fully analytic, from the RPA eigenproblem ([`exact`]).
    Exact,
    /// Imaginary axis and Padé continuation ([`ac`]).
    AnalyticContinuation(Continuation),
}

/// Settings of the analytic continuation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Continuation {
    /// Gauss–Legendre points on the imaginary axis.
    pub quadrature: usize,
    /// `x₀` of the map `ν = x₀(1 + t)/(1 − t)`, Hartree.
    pub scale: f64,
    /// Largest imaginary frequency among the points fitted, Hartree.
    pub fit_cutoff: f64,
    /// Points of the Padé approximant; even.
    pub pade_points: usize,
    /// Last step over first step of the point selection.
    pub step_ratio: f64,
}

#[allow(clippy::derivable_impls)]
impl Default for Continuation {
    fn default() -> Self {
        Self {
            quadrature: 100,       // PySCF 2.13 GWAC nw
            scale: 0.5,            // PySCF _get_scaled_legendre_roots x0
            fit_cutoff: 5.0,       // PySCF GWAC ac_iw_cutoff
            pade_points: 18,       // PySCF GWAC ac_pade_npts
            step_ratio: 2.0 / 3.0, // PySCF GWAC ac_pade_step_ratio
        }
    }
}

/// How the quasiparticle equation is solved ([`qp`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Solution {
    /// One Newton step from the mean-field level, with `Z`.
    Linearised,
    /// Newton's method to [`GwSettings::qp_tolerance`].
    Iterative,
}

/// Which orbitals get a quasiparticle energy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Orbitals {
    /// HOMO and LUMO.
    Frontier,
    /// Every orbital above the frozen core.
    All,
    /// The listed orbitals (zero-based MO indices).
    Selected(Vec<usize>),
}

/// The level of self-consistency. Only the one-shot calculation exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelfConsistency {
    /// G₀W₀.
    OneShot,
    /// evGW: quasiparticle energies fed back into `G` and `W`. Refused.
    Eigenvalue,
    /// qsGW: a static Hermitian self-energy iterated to self-consistency.
    /// Refused.
    Quasiparticle,
}

/// Settings of a G₀W₀ calculation.
#[derive(Debug, Clone, PartialEq)]
pub struct GwSettings {
    /// The frequency treatment.
    pub frequency: Frequency,
    /// The orbitals computed.
    pub orbitals: Orbitals,
    /// Linearised or iterative quasiparticle equation.
    pub solution: Solution,
    /// Lowest orbitals excluded from the correlation; `None` for all-electron.
    pub frozen_core: Option<usize>,
    /// Self-consistency; anything but one-shot is refused.
    pub self_consistency: SelfConsistency,
    /// Newton step at which the iterative solution stops, Hartree.
    pub qp_tolerance: f64,
    /// Newton steps allowed.
    pub qp_max_iterations: u32,
}

// Written out so the card can bind each default to a literal (see
// `Mp2Settings`'s note in mp2.rs).
#[allow(clippy::derivable_impls)]
impl Default for GwSettings {
    fn default() -> Self {
        Self {
            frequency: Frequency::AnalyticContinuation(Continuation::default()), // scalable path
            orbitals: Orbitals::Frontier,
            solution: Solution::Iterative,
            frozen_core: None, // all-electron, as PySCF
            self_consistency: SelfConsistency::OneShot,
            qp_tolerance: 1e-10,
            qp_max_iterations: 100,
        }
    }
}

/// One orbital's quasiparticle energy and its parts, Hartree.
#[derive(Debug, Clone)]
pub struct Quasiparticle {
    /// MO index.
    pub orbital: usize,
    /// Mean-field orbital energy `ε`.
    pub mean_field: f64,
    /// Exchange self-energy `⟨n|Σ^x|n⟩`.
    pub exchange: f64,
    /// Mean-field potential `⟨n|v^mf|n⟩`.
    pub potential: f64,
    /// `Re Σ^c` at the quasiparticle energy (linearised: at `ε`).
    pub correlation: f64,
    /// The quasiparticle energy `E`.
    pub energy: f64,
    /// `Z = 1/(1 − Re Σ^c')` where `correlation` was taken.
    pub renormalisation: f64,
    /// Newton steps (one when linearised).
    pub iterations: u32,
    /// The error budget of `energy`.
    pub budget: Budget,
}

/// What a G₀W₀ calculation produced.
#[derive(Debug, Clone)]
pub struct GwResult {
    /// One per requested orbital, in ascending MO order.
    pub quasiparticles: Vec<Quasiparticle>,
    /// `−E_HOMO`, when the HOMO was computed.
    pub ionisation_potential: Option<f64>,
    /// `−E_LUMO`, when the LUMO was computed.
    pub electron_affinity: Option<f64>,
    /// The frequency treatment used.
    pub frequency: Frequency,
    /// The lowest direct-RPA excitation energy of the reference (exact
    /// treatment only).
    pub lowest_excitation: Option<f64>,
    /// Orbitals excluded from the correlation.
    pub frozen_core: usize,
    /// Vectors of the interaction.
    pub rank: usize,
    /// The interaction's origin, owned.
    pub interaction: String,
}

impl GwResult {
    /// The quasiparticle of MO `orbital`, if it was computed.
    #[must_use]
    pub fn get(&self, orbital: usize) -> Option<&Quasiparticle> {
        self.quasiparticles.iter().find(|q| q.orbital == orbital)
    }

    /// The whole spectrum with the computed levels replaced: each computed
    /// orbital at its quasiparticle energy, every other occupied orbital
    /// shifted rigidly by the highest computed occupied level's shift and
    /// every other virtual by the lowest computed virtual's (a scissor; with
    /// no computed level on a side that side is left unshifted). What
    /// [`crate::bse`] takes when only frontier levels were computed.
    #[must_use]
    pub fn spectrum(&self, orbital_energies: &[f64], occupied: usize) -> Vec<f64> {
        let shift_occ = self
            .quasiparticles
            .iter()
            .rfind(|q| q.orbital < occupied)
            .map_or(0.0, |q| q.energy - q.mean_field);
        let shift_vir = self
            .quasiparticles
            .iter()
            .find(|q| q.orbital >= occupied)
            .map_or(0.0, |q| q.energy - q.mean_field);
        orbital_energies
            .iter()
            .enumerate()
            .map(|(p, e)| match self.get(p) {
                Some(q) => q.energy,
                None if p < occupied => e + shift_occ,
                None => e + shift_vir,
            })
            .collect()
    }
}

/// Refuse what is out of scope by name: open shells and self-consistency.
fn check_scope(reference: &Reference<'_>, settings: &GwSettings) -> Result<()> {
    if reference.unpaired != 0 {
        return Err(QError::Unsupported {
            what: "open-shell G0W0".into(),
            hint: Some("closed-shell references only".into()),
        });
    }
    let what = match settings.self_consistency {
        SelfConsistency::OneShot => return Ok(()),
        SelfConsistency::Eigenvalue => "eigenvalue-self-consistent GW (evGW)",
        SelfConsistency::Quasiparticle => "quasiparticle-self-consistent GW (qsGW)",
    };
    Err(QError::Unsupported {
        what: what.into(),
        hint: Some("only one-shot G0W0 is implemented".into()),
    })
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// The reference's arrays agree with each other and with the interaction.
fn check_reference(interaction: &Interaction<'_>, reference: &Reference<'_>) -> Result<()> {
    let nmo = reference.coefficients.cols();
    if reference.orbital_energies.len() != nmo || reference.potential.len() != nmo {
        return Err(invalid(
            "gw.reference",
            format!(
                "{nmo} orbitals, {} orbital energies and {} potential elements",
                reference.orbital_energies.len(),
                reference.potential.len()
            ),
        ));
    }
    if let Some(x) = reference.exchange
        && x.len() != nmo
    {
        return Err(invalid(
            "gw.reference.exchange",
            format!("{} exchange elements for {nmo} orbitals", x.len()),
        ));
    }
    let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
    if !finite(reference.orbital_energies)
        || !finite(reference.potential)
        || !reference.exchange.is_none_or(finite)
    {
        return Err(invalid(
            "gw.reference",
            "a non-finite orbital energy or matrix element".into(),
        ));
    }
    if reference.occupied == 0 || reference.occupied >= nmo {
        return Err(invalid(
            "gw.reference.occupied",
            format!(
                "{} occupied of {nmo} orbitals: G0W0 needs an occupied and a virtual orbital",
                reference.occupied
            ),
        ));
    }
    if interaction.nbf != reference.coefficients.rows() {
        return Err(invalid(
            "gw.interaction",
            format!(
                "the interaction is over {} basis functions and the orbitals over {}",
                interaction.nbf,
                reference.coefficients.rows()
            ),
        ));
    }
    Ok(())
}

/// Validate the settings against the reference; return the frozen count and
/// the orbitals to compute, ascending.
fn check_settings(reference: &Reference<'_>, settings: &GwSettings) -> Result<(usize, Vec<usize>)> {
    let nmo = reference.coefficients.cols();
    let frozen = settings.frozen_core.unwrap_or(0);
    if frozen >= reference.occupied {
        return Err(invalid(
            "gw.frozen_core",
            format!(
                "{frozen} frozen of {} occupied orbitals leaves nothing to screen",
                reference.occupied
            ),
        ));
    }
    if !(settings.qp_tolerance.is_finite() && settings.qp_tolerance > 0.0) {
        return Err(invalid(
            "gw.qp_tolerance",
            format!("{} must be positive and finite", settings.qp_tolerance),
        ));
    }
    if let Frequency::AnalyticContinuation(c) = settings.frequency
        && !(c.quadrature > 0
            && c.scale.is_finite()
            && c.scale > 0.0
            && c.fit_cutoff.is_finite()
            && c.fit_cutoff > 0.0
            && c.pade_points >= 4
            && c.pade_points % 2 == 0
            && c.step_ratio.is_finite()
            && c.step_ratio > 0.0)
    {
        return Err(invalid(
            "gw.frequency",
            format!(
                "{c:?}: needs quadrature points, a positive scale and cutoff, an even number \
                 of at least four Padé points and a positive step ratio"
            ),
        ));
    }
    let orbitals = match &settings.orbitals {
        Orbitals::Frontier => vec![reference.occupied - 1, reference.occupied],
        Orbitals::All => (frozen..nmo).collect(),
        Orbitals::Selected(list) => {
            let mut list = list.clone();
            list.sort_unstable();
            list.dedup();
            list
        }
    };
    if orbitals.is_empty() {
        return Err(invalid("gw.orbitals", "no orbital requested".into()));
    }
    if let Some(&bad) = orbitals.iter().find(|&&p| p < frozen || p >= nmo) {
        return Err(invalid(
            "gw.orbitals",
            format!("orbital {bad} is frozen or outside the {nmo} orbitals"),
        ));
    }
    Ok((frozen, orbitals))
}

/// The fitting term of an interaction: its size, the budget's source line
/// and the result's description.
pub(crate) fn factorization(interaction: &Interaction<'_>) -> (f64, String, String) {
    match interaction.source {
        Source::Fitted { auxiliary, offered } => (
            RI_ERROR,
            format!(
                "over the {auxiliary} fit ({} of {offered} auxiliary functions); \
                 {RI_ERROR:.0e} Ha per level, measured on water with margin",
                interaction.rank
            ),
            format!("density fitting over {auxiliary}"),
        ),
        Source::Cholesky { threshold } => (
            CHOLESKY_ERROR_FACTOR * threshold,
            format!(
                "over a Cholesky decomposition at {threshold:.0e} ({} vectors); \
                 {CHOLESKY_ERROR_FACTOR} x threshold",
                interaction.rank
            ),
            format!("Cholesky decomposition at {threshold:.0e}"),
        ),
    }
}

/// What the solver of one orbital needs: `(orbital, sigma) -> solution`.
type Solver<'s> = dyn Fn(usize, &dyn Fn(f64) -> (f64, f64)) -> Result<qp::Solved> + 's;

/// The quasiparticles by analytic continuation, each with its continuation
/// error estimate: the change of the quasiparticle energy when the equation
/// is solved again on the approximant refitted with two fewer points.
#[allow(clippy::too_many_arguments)]
fn continued(
    ctx: &Ctx,
    mo: &MoTensor,
    energies: &[f64],
    frozen: usize,
    occupied: usize,
    orbitals: &[usize],
    c: &Continuation,
    solve: &Solver<'_>,
) -> Result<Vec<(usize, qp::Solved, f64)>> {
    let fermi = 0.5 * (energies[occupied - 1] + energies[occupied]);
    let (nodes, _) = ac::grid(c.quadrature, c.scale);
    let evaluation: Vec<f64> = std::iter::once(0.0)
        .chain(nodes.iter().copied())
        .filter(|&w| w < c.fit_cutoff)
        .collect();
    let primary = ac::selection(evaluation.len(), c.pade_points, c.step_ratio)?;
    let secondary = ac::selection(evaluation.len(), c.pade_points - 2, c.step_ratio)?;
    let sigma = ac::imaginary_axis(
        ctx,
        mo,
        energies,
        frozen,
        occupied,
        orbitals,
        fermi,
        &evaluation,
        c,
    )?;
    let points: Vec<Complex> = evaluation.iter().map(|&w| Complex::new(fermi, w)).collect();
    let fit = |values: &[Complex], chosen: &[usize]| {
        let z: Vec<Complex> = chosen.iter().map(|&k| points[k]).collect();
        let f: Vec<Complex> = chosen.iter().map(|&k| values[k]).collect();
        ac::Pade::fit(&z, &f)
    };
    let mut out = Vec::with_capacity(orbitals.len());
    for (&n, values) in orbitals.iter().zip(&sigma) {
        ctx.check_cancelled()?;
        let pade = fit(values, &primary)?;
        let solved = solve(n, &|w| {
            let (v, d) = pade.evaluate(Complex::real(w));
            (v.re, d.re)
        })?;
        // The whole equation solved again on the refitted approximant. A
        // linearised solution takes the self-energy at the mean-field level,
        // so comparing the two approximants at the quasiparticle energy would
        // add the self-energy's slope times the shift to the spread.
        let alternative = fit(values, &secondary)?;
        let refitted = solve(n, &|w| {
            let (v, d) = alternative.evaluate(Complex::real(w));
            (v.re, d.re)
        })?;
        let spread = (refitted.energy - solved.energy).abs();
        if !spread.is_finite() {
            return Err(QError::Numeric {
                operation: "gw pade".into(),
                message: format!(
                    "orbital {n}: the quasiparticle energy on the refitted continuation is not \
                     finite"
                ),
            });
        }
        out.push((n, solved, spread));
    }
    Ok(out)
}

/// The error budget of one quasiparticle energy.
fn budget(shift: f64, numeric: f64, fit: &(f64, String, String)) -> Budget {
    let mut budget = Budget::new();
    budget.push(ErrorTerm {
        source: Some(format!(
            "one-shot G0W0: starting-point dependence and missing vertex, {METHOD_FRACTION} x \
             the quasiparticle shift"
        )),
        ..ErrorTerm::symmetric(
            TermKind::Method,
            METHOD_FRACTION * shift,
            ConfidenceBasis::Heuristic,
        )
    });
    if numeric > 0.0 {
        budget.push(ErrorTerm {
            source: Some(
                "frequency integration: the quasiparticle energy solved again on the Padé \
                 refit with two fewer points, plus the quasiparticle tolerance"
                    .into(),
            ),
            ..ErrorTerm::symmetric(TermKind::Numeric, numeric, ConfidenceBasis::Heuristic)
        });
    }
    budget.push(ErrorTerm {
        source: Some(format!("G0W0 {}", fit.1)),
        ..ErrorTerm::symmetric(TermKind::Factorization, fit.0, ConfidenceBasis::Heuristic)
    });
    budget
}

/// G₀W₀ quasiparticle energies over `interaction` from `reference`.
///
/// # Errors
/// [`QError::Unsupported`] for an open shell, for self-consistency beyond
/// G₀W₀, and for the exact treatment above [`exact::EXACT_CEILING`]
/// occupied–virtual pairs; [`QError::InvalidInput`] for an inconsistent
/// reference or settings, a frozen or out-of-range orbital, and a reference
/// with a virtual level at or below an occupied one; [`QError::Numeric`] for
/// a quasiparticle equation that does not converge or a continuation that
/// cannot be fitted; memory and cancellation errors propagate.
pub fn run(
    ctx: &Ctx,
    interaction: Interaction<'_>,
    reference: Reference<'_>,
    settings: &GwSettings,
) -> Result<GwResult> {
    let ctx = ctx.child("corr/g0w0");
    check_scope(&reference, settings)?;
    check_reference(&interaction, &reference)?;
    let (frozen, orbitals) = check_settings(&reference, settings)?;
    let energies = reference.orbital_energies;
    let occupied = reference.occupied;
    let mo = MoTensor::transform(&ctx, &interaction, reference.coefficients)?;
    let computed_exchange;
    let exchange = if let Some(x) = reference.exchange {
        x
    } else {
        computed_exchange = mo.exchange(occupied);
        &computed_exchange
    };
    let fit = factorization(&interaction);
    let tolerance = match settings.solution {
        Solution::Iterative => settings.qp_tolerance,
        Solution::Linearised => 0.0,
    };
    let solve = |n: usize, sigma: &dyn Fn(f64) -> (f64, f64)| {
        qp::solve(
            n,
            energies[n],
            exchange[n] - reference.potential[n],
            settings.solution,
            settings.qp_tolerance,
            settings.qp_max_iterations,
            sigma,
        )
    };
    let mut lowest_excitation = None;
    let solved = match settings.frequency {
        Frequency::Exact => {
            let rpa = exact::rpa(&ctx, &mo, energies, frozen, occupied)?;
            lowest_excitation = rpa.energies.first().copied();
            let mut out = Vec::with_capacity(orbitals.len());
            for &n in &orbitals {
                ctx.check_cancelled()?;
                let poles = exact::Poles::of(&mo, &rpa, energies, n, frozen, occupied);
                out.push((n, solve(n, &|w| poles.evaluate(w))?, 0.0));
            }
            out
        }
        Frequency::AnalyticContinuation(c) => {
            continued(&ctx, &mo, energies, frozen, occupied, &orbitals, &c, &solve)?
        }
    };
    let quasiparticles: Vec<Quasiparticle> = solved
        .into_iter()
        .map(|(n, solved, spread)| Quasiparticle {
            orbital: n,
            mean_field: energies[n],
            exchange: exchange[n],
            potential: reference.potential[n],
            correlation: solved.correlation,
            energy: solved.energy,
            renormalisation: solved.renormalisation,
            iterations: solved.iterations,
            budget: budget(solved.energy - energies[n], tolerance + spread, &fit),
        })
        .collect();
    let level = |p: usize| quasiparticles.iter().find(|q| q.orbital == p);
    Ok(GwResult {
        ionisation_potential: level(occupied - 1).map(|q| -q.energy),
        electron_affinity: level(occupied).map(|q| -q.energy),
        quasiparticles,
        frequency: settings.frequency,
        lowest_excitation,
        frozen_core: frozen,
        rank: interaction.rank,
        interaction: fit.2,
    })
}
