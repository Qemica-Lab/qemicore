//! Screened interactions between Wannier functions at complex frequencies,
//! with nothing assumed of the states: `U(ω)` on the real axis with a stated
//! broadening, and `U(iω)` on the imaginary axis for states without
//! time-reversal symmetry; the `Q = 0` term of a metal from its Drude limit.
//!
//! # What is computed
//!
//! At each frequency `z` — `z = ω + iη` with a broadening `η > 0` stated by
//! the caller ([`Axis::Real`]), or `z = iω` ([`Axis::Imaginary`]) — the
//! constrained polarisation `P_r(q, z)` of
//! [`crate::polarisation::response`] is summed over exactly the pairs of the
//! static sum, **with its odd part kept**: a general complex matrix, so no
//! time-reversal symmetry of the states is assumed and none is needed. Then
//!
//! ```text
//! W_r(q, z) = [1 − v(q) P_r(q, z)]⁻¹ v(q) ,
//! U_ab(z)   = (1/Ω_sc) Σ_q Σ_{GG'} ρ̃_a(q+G)* W_{r,GG'}(q, z) ρ̃_b(q+G') ,
//! ```
//!
//! with the dielectric matrix factorised by Gaussian elimination with
//! partial pivoting (it is not Hermitian), and `U`, `U′`, `J` and `V(R)`
//! assembled as the static elements are, **real and imaginary parts both
//! kept** ([`Point::interactions`] holds the real parts,
//! [`Point::imaginary`] the imaginary ones). Each exchange element is
//! computed from its own pair density, so `J_ij` and `J_ji` may differ.
//! There is **no analytic continuation**: the real axis is summed on the
//! real axis.
//!
//! # Sign conventions
//!
//! Time dependence `exp(−iωt)`; `W(ω + iη)` is the retarded interaction. On
//! the real axis with `ω > 0` the absorptive part of the polarisation is
//! negative semidefinite, so the absorptive part of `ε̃⁻¹ − 1` is too, and
//! `Im U_ii(ω) ≤ 0` for the `Q ≠ 0` part and the `q = 0` body of every
//! on-site element (and for a bare `Q = 0` term). The screened `Q = 0` term
//! `ξ/ε̄(z)` keeps that sign when the supercell's Madelung constant `ξ` is
//! positive and reverses it when `ξ < 0` (an elongated supercell); the
//! largest `Im U_ii` is returned ([`Analytic::absorption`]) and a positive
//! one is warned. `U(−ω) = U(ω)*` for every density–density element, so only
//! `ω ≥ 0` is accepted. On the imaginary axis `W(r, r', iω)` is real for any
//! states, so every density–density element is real (its largest imaginary
//! part is returned as [`Analytic::reality`]); without time-reversal symmetry
//! `W(r, r', iω) ≠ W(r', r, iω)`, so `U_ab ≠ U_ba` and `J_ij` gains an
//! imaginary part with `J_ji = J_ij*` ([`Analytic::asymmetry`]).
//!
//! # Limits that are guaranteed
//!
//! - On the imaginary axis the even part of the polarisation is that of
//!   [`crate::frequency`]; for time-reversal-symmetric states the odd part
//!   is the eigensolver's departure from the symmetry, and the elements agree
//!   with [`crate::frequency::run`] to that size.
//! - On the real axis at `ω = 0` the frequency is `iη`: for a set with a
//!   gap the result is the imaginary axis at `η`, and as `η → 0` it tends
//!   to the static [`crate::crpa::screen`] (or
//!   [`crate::crpa::screen_with_limit`]) at the rate `η²` (the weights differ
//!   by `Δ²/(Δ² + η²) − 1`). For a metal the Fermi-surface pairs carry their
//!   static weight there (the `ω → 0` value of the relaxation form below,
//!   see [`crate::polarisation`]) and the screen is the static limit, so as
//!   `η → 0` it tends to [`crate::crpa::screen_metal`], at the rate `η²/Δ²`
//!   of the smallest interband gap `Δ`.
//! - For flat bands with one transition energy `Δ`,
//!   `P(z) = P(0) Δ²/(Δ² − z²)` (tested on both axes).
//!
//! # The `Q = 0` term, and metals
//!
//! With [`Controls::velocities`] `None` the `Q = 0` term stays the bare
//! module's, as for any state without a Hamiltonian. With a velocity the
//! limit `q → 0` of [`crate::head::response`] screens it. The head of
//! `ε̃(q̂)` is `1 − 4π q̂·Π(z)·q̂`, its column and row wings
//! `C_G = −√4π v_G^{1/2} q̂·c_G` and `R_G = −√4π v_G^{1/2} q̂·r_G` (they are
//! not conjugate at a complex frequency), and by block inversion
//!
//! ```text
//! [ε̃(q̂)⁻¹]₀₀ = 1/(q̂·ε(z)·q̂) ,
//! ε_ab(z) = δ_ab − 4πΠ_ab(z) − ½ (R_a^T B⁻¹ C_b + R_b^T B⁻¹ C_a) ,
//! body⁻¹ = B⁻¹ + B⁻¹ C(q̂) R(q̂)^T B⁻¹ /(q̂·ε·q̂) ,
//! ```
//!
//! with `B` the body; the antisymmetric (Hall) part of `ε` drops out of
//! `q̂·ε·q̂`. The `Q = 0` term becomes `ξ_ε(z)` and the body is averaged with
//! the moments `⟨q̂_a q̂_b/(q̂·ε·q̂)⟩` ([`Dielectric`], [`Treatment`]): exactly
//! as [`crate::crpa`] does for a real positive definite tensor (the
//! imaginary axis, and `ω = 0` on the real axis), by continuation
//! `ξ_ε = ξ/ε̄`, `δ_ab/(3ε̄)` for an isotropic complex one, and refused by
//! name for an anisotropic complex one — no exact `ξ_ε` is computed for
//! it.
//!
//! **A metal** (a partially filled band outside the target, its occupation
//! function attached) adds its Drude limit from the states at the Fermi
//! surface: the squared plasma frequency tensor
//! `Ω²_ab = 4π (2/(N_kΩ)) Σ (−∂f/∂ε) Re(v_a v_b*)` with the smearing weights
//! (for free electrons `4πn/m`), and the intraband wings
//! `d_G = (2/(N_kΩ)) Σ (−∂f/∂ε) v_nn M^{nn}_G(k, 0)`. The head of the
//! dielectric matrix becomes
//!
//! ```text
//! ε_head(ω) = 1 − 4π q̂·Π_inter(ω + iη)·q̂ − q̂·Ω²·q̂ / (ω(ω + iη))   (real axis),
//! ε_head(iω) = 1 − 4π q̂·Π_inter(iω)·q̂ + q̂·Ω²·q̂ / ω²              (imaginary axis),
//! ```
//!
//! and the wings gain `q·d_G/(ω + iη)` (or `/(iω)`). The Drude form
//! `ω(ω + iη)` is the limit `q → 0` of the number-conserving relaxation
//! form of the Lindhard function (Mermin 1970) — the continuity equation
//! with a current relaxing at the rate `η` — and **not** the limit of the
//! broadened Lindhard function itself, `(ω + iη)²`, which stays finite at
//! `ω = 0` and does not screen a static charge. **At `ω = 0`** the Drude head
//! diverges in every direction in which the metal conducts, and the
//! relaxation form is the static response itself: for a positive definite
//! `Ω²` the `Q = 0` term is screened completely (`ξ_ε = 0`) and the screen is
//! the static (Thomas–Fermi) limit of [`crate::crpa`] — the response at
//! `ω = 0` carries its static Fermi-surface term on either axis, and the
//! `q = 0` body is the Schur complement `P_GG' − P_G0 P_0G'/P_00` of the
//! diverging head; a metal that conducts in fewer than three directions is
//! refused there by name. Stated limits of the treatment:
//!
//! - the Drude head is the limit `q → 0` taken **at fixed `ω`**, valid where
//!   `ω` well exceeds `v_F q` across the `Γ` cell of the mesh; the scale
//!   `v_F q_min` is returned ([`Spectrum::crossover`]) and frequencies below
//!   it are warned;
//! - the intraband term at `q = 0` in the body vanishes at every `z ≠ 0`
//!   (a pair across a gap of zero) and carries its static weight at `ω = 0`:
//!   at fixed `η` the approach `ω → 0⁺` is the dynamical limit, which
//!   differs from the static point `ω = 0` by that body term and the static
//!   wings (the order of the limits `q → 0` and `ω → 0`); the point `ω = 0`
//!   itself tends to the static metal as `η → 0`;
//! - a degenerate multiplet at the Fermi level whose velocity is not
//!   diagonal in the states given ([`MULTIPLET_VELOCITY`]) is refused: its
//!   intraband wings depend on the direction of approach.
//!
//! # What is not here
//!
//! - No analytic continuation in either direction, and no convergence
//!   sequence in bands or cutoff (that is [`crate::crpa::run`]'s at `ω = 0`).
//! - The macroscopic tensor of an anisotropic material at a real frequency
//!   `ω > 0` (refused, above), and a lower-dimensional metal at `ω = 0`.
//! - Spinor states: time-reversal-broken states enter as spin-degenerate
//!   orbital states (a magnetic flux on the orbitals), not as a
//!   spin-polarised ground state, which [`crate::bloch::run`] refuses.
//!
//! # Determinism
//!
//! As in the static modules: every parallel stage writes indexed records and
//! every sum that enters a result is a serial fold.

use qemicore_common::{Result, ctx::Ctx};

use crate::{
    bloch::Bloch,
    crpa::{
        METAL_WARNING, Screening, Target, check_gauge, fermi_surface, label, onsite, target_of,
    },
    frequency::MULTIPLET_TOLERANCE,
    head::{self, Drude, ResponseLimit, Velocities},
    interactions::{self, ImaginaryParts, Interactions, Projected},
    linear::{invalid, numeric, unsupported},
    mlwf::Wannier,
    polarisation::{self, Polarisation, Response, SUBSPACE_TOLERANCE},
    screen::{ComplexScreen, Zero, supercell_madelung},
};

pub use crate::polarisation::Axis;
pub use crate::screen::{CONDUCTING, Dielectric, ISOTROPY, REALITY, SINGULARITY, Treatment};

/// Largest `|v_nm|`, in Hartree Bohr, between two distinct degenerate
/// Fermi-surface states accepted before the intraband wings are refused as
/// depending on the direction of approach.
pub const MULTIPLET_VELOCITY: f64 = 1e-8;

/// Multiple of the crossover `v_F q_min` below which a positive frequency of
/// a metal with a Drude limit is warned.
pub const CROSSOVER_MULTIPLE: f64 = 3.0;

/// What to compute.
#[derive(Debug, Clone, PartialEq)]
pub struct Controls {
    /// Which transitions screen.
    pub screening: Screening,
    /// Number of lowest bands of the Bloch set in the polarisation.
    pub bands: usize,
    /// The dielectric cutoff `E_eps` on `|q+G|²/2`, in Hartree.
    pub cutoff: f64,
    /// The axis: real with its broadening `η`, or imaginary.
    pub axis: Axis,
    /// The frequencies `ω` in Hartree: finite, non-negative, strictly
    /// ascending, at most [`crate::polarisation::MAX_FREQUENCIES`].
    pub frequencies: Vec<f64>,
    /// The velocity of the limit `q → 0` that screens the `Q = 0` term:
    /// [`Velocities::Pseudopotential`] for states that carry their atoms,
    /// [`Velocities::Local`] when the caller asserts a multiplicative
    /// potential; `None` leaves the `Q = 0` term bare.
    pub velocities: Option<Velocities>,
    /// How the matrix elements of the polarisation are obtained.
    pub elements: polarisation::Elements,
    /// Shells and exchange, as for the bare interaction.
    pub interactions: interactions::Controls,
}

/// The interaction at one frequency.
#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    /// `ω` in Hartree.
    pub frequency: f64,
    /// The real parts of `U(z)`, `U′(z)`, `J(z)` and `V(R, z)`, with the
    /// record of their screening; its `imaginary` is zero (nothing is
    /// discarded) and its kind keeps the static label.
    pub interactions: Interactions,
    /// The imaginary parts of the same elements.
    pub imaginary: ImaginaryParts,
    /// How the `Q = 0` term was screened.
    pub dielectric: Dielectric,
    /// The larger relative odd part, of the polarisation or of the wings of
    /// its limit, at this frequency: measured and kept.
    pub odd: f64,
}

/// The analytic properties of the result, measured.
#[derive(Debug, Clone, PartialEq)]
pub struct Analytic {
    /// Largest odd part over the frequencies (see [`Point::odd`]).
    pub odd: f64,
    /// On the real axis, the largest `Im U_ii(ω)` over functions and
    /// frequencies `ω > 0`, in Hartree: not positive, except through a
    /// screened `Q = 0` term on a supercell with a negative Madelung
    /// constant. `None` on the imaginary axis or without `ω > 0`.
    pub absorption: Option<f64>,
    /// On the imaginary axis, the largest `|Im U_ij|` of a density–density
    /// element, in Hartree: zero up to rounding. `None` on the real axis.
    pub reality: Option<f64>,
    /// Largest `|U_ij(z) − U_ji(z)|`, complex, over the points, in Hartree:
    /// zero up to rounding for time-reversal-symmetric states.
    pub asymmetry: f64,
}

/// The screened interactions at every frequency.
#[derive(Debug, Clone, PartialEq)]
pub struct Spectrum {
    /// The axis and its broadening.
    pub axis: Axis,
    /// The bare elements: what [`interactions::run`] returns.
    pub bare: Interactions,
    /// One point per frequency, in the order given.
    pub points: Vec<Point>,
    /// The Drude limit of the states, when a limit `q → 0` was computed;
    /// zero for an insulator.
    pub drude: Option<Drude>,
    /// `v_F q_min` in Hartree for a metal with a Drude limit: the frequency
    /// below which the limit `q → 0` at fixed `ω` stops describing the `Γ`
    /// cell of the mesh, with `v_F² = trace(Ω²)/(4π N(ε_F))` and `q_min` the
    /// shortest nonzero `q + G` of the mesh.
    pub crossover: Option<f64>,
    /// Reality, symmetry and absorption, measured.
    pub analytic: Analytic,
    /// What a reader must know before using the numbers.
    pub warnings: Vec<String>,
}

/// The screening record of one point.
fn record(
    polarisation: &Polarisation,
    screen: &ComplexScreen,
    bare: &Interactions,
    projected: Option<Projected>,
) -> interactions::Screening {
    let reduced = projected
        .as_ref()
        .map_or(0, |projected| projected.reduced_transitions);
    interactions::Screening {
        bands: polarisation.bands,
        cutoff: polarisation.cutoff,
        mesh: polarisation.mesh,
        target: polarisation.target.clone(),
        kept_transitions: polarisation.kept,
        removed_transitions: polarisation.removed,
        equals_rpa: polarisation.removed == 0 && reduced == 0,
        projected,
        largest_matrix: screen.largest(),
        smallest_pivot: screen.smallest_pivot(),
        bare_onsite: onsite(bare),
        band_sequence: Vec::new(),
        cutoff_sequence: Vec::new(),
        head: None,
        long_wavelength: None,
        thomas_fermi: None,
        warnings: Vec::new(),
    }
}

/// The name of a frequency on its axis, for messages.
fn describe(axis: Axis, omega: f64) -> String {
    match axis {
        Axis::Real { broadening } => {
            format!("the real frequency ω = {omega} Ha (η = {broadening} Ha)")
        }
        Axis::Imaginary => format!("the imaginary frequency iω, ω = {omega} Ha"),
    }
}

/// Screen the interactions between the Wannier functions of `wannier` with a
/// supplied response — `P(q, z)` of [`polarisation::response`], or one built
/// some other way on the same mesh and basis — and, when given, its limit
/// `q → 0` with the Drude limit. Returns the bare interaction and the point.
/// The kind of the point keeps the static label of its polarisation's
/// target.
///
/// # Errors
/// Refuses a gauge that does not match the Bloch set, a response of another
/// mesh, malformed, nonfinite or over the ceiling, a dielectric matrix that
/// is singular ([`SINGULARITY`]), a limit of another basis, a `Q = 0` term
/// that cannot be screened exactly (an anisotropic complex tensor, a metal
/// at `ω = 0` that conducts in fewer than three directions), and everything
/// [`interactions::run`] refuses; propagates memory exhaustion and
/// cancellation.
pub fn screen(
    ctx: &Ctx,
    bloch: &Bloch,
    wannier: &Wannier,
    response: &Response,
    limit: Option<(&ResponseLimit, &Drude)>,
    controls: &interactions::Controls,
) -> Result<(Interactions, Point)> {
    ctx.check_cancelled()?;
    check_gauge(bloch, wannier)?;
    let zero = match limit {
        Some((limit, drude)) => Zero::Limit { limit, drude },
        None => Zero::Bare,
    };
    let madelung = supercell_madelung(ctx, bloch)?;
    let screen = ComplexScreen::new(ctx, bloch, &response.polarisation, &zero, madelung)?;
    let mut all = interactions::assemble_with(
        ctx,
        bloch,
        wannier,
        controls,
        &[&screen],
        true,
        interactions::Coulomb::Periodic,
    )?;
    let (Some((mut interactions, Some(imaginary))), Some((bare, _))) = (all.pop(), all.pop())
    else {
        return Err(numeric(
            "qemicore_wannier::spectral::screen",
            "the assembly returned no interaction",
        ));
    };
    let mut screening = record(&response.polarisation, &screen, &bare, None);
    screening.warnings.push(format!(
        "screened at {}; no convergence sequence in bands or cutoff was run",
        describe(response.axis, response.frequency)
    ));
    interactions.kind = label(&response.polarisation);
    interactions.screening = Some(screening);
    Ok((
        bare,
        Point {
            frequency: response.frequency,
            interactions,
            imaginary,
            dielectric: screen.dielectric,
            odd: response.odd,
        },
    ))
}

/// Compute `U`, `U′`, `J` and `V(R)` between the Wannier functions of
/// `wannier`, built from `bloch`, at every frequency of
/// `controls.frequencies` on `controls.axis`, constrained as
/// [`crate::crpa::run`] is for [`Screening::Constrained`] (isolated band
/// group or entangled subspace) or unconstrained for [`Screening::Full`],
/// with real and imaginary parts, assuming nothing of the states (see the
/// module docs).
///
/// # Errors
/// Refuses a gauge that does not match the Bloch set; a band count of zero or
/// beyond the Bloch set, and one that splits a degenerate multiplet (to
/// [`MULTIPLET_TOLERANCE`]) at any mesh point — the result would depend on
/// which partners were kept; frequencies that are not finite, non-negative
/// and strictly ascending, or too many; a broadening that is not positive
/// and finite; for [`Screening::Constrained`], target bands outside the band
/// count and a band count whose every transition lies inside the target; a
/// degenerate Fermi-surface multiplet with a velocity above
/// [`MULTIPLET_VELOCITY`] between its states; everything
/// [`polarisation::response`], [`head::response`] and [`screen`] refuse;
/// propagates memory exhaustion and cancellation.
#[allow(clippy::too_many_lines)] // Refusals, the sums, the screens, then the record of each point.
pub fn run(ctx: &Ctx, bloch: &Bloch, wannier: &Wannier, controls: &Controls) -> Result<Spectrum> {
    ctx.check_cancelled()?;
    check_gauge(bloch, wannier)?;
    let bands = controls.bands;
    if bands == 0 || bands > bloch.bands() {
        return Err(invalid(
            "wannier.spectral.bands",
            format!(
                "a band count of {bands} must be positive and within the {} bands of the Bloch set",
                bloch.bands()
            ),
        ));
    }
    polarisation::check_frequencies(&controls.frequencies)?;
    polarisation::check_axis(controls.axis)?;
    // A band count that cuts a degenerate multiplet keeps an arbitrary
    // choice of its partners.
    if bands < bloch.bands() {
        for k in 0..bloch.kpoints() {
            let energies = bloch.eigenvalues(k);
            let split = energies[bands] - energies[bands - 1];
            if split < MULTIPLET_TOLERANCE {
                return Err(unsupported(
                    format!(
                        "a screened interaction at complex frequency with a band count that splits a degenerate multiplet: bands {} and {bands} at mesh point {k} lie {split:e} Ha apart",
                        bands - 1
                    ),
                    "the polarisation would depend on which states of the multiplet were kept; take one band more or fewer",
                ));
            }
        }
    }
    let subspace = target_of(bloch, wannier);
    let (target, weights) = match controls.screening {
        Screening::Constrained => {
            let (named, target, weights) = match &subspace {
                Target::Group(group) => (group.clone(), group.clone(), None),
                Target::Entangled { bands, weights } => {
                    (bands.clone(), Vec::new(), Some(weights.clone()))
                }
            };
            if named.last().is_some_and(|&last| last >= bands) {
                return Err(invalid(
                    "wannier.spectral.bands",
                    format!("the target bands {named:?} must lie inside the band count {bands}"),
                ));
            }
            (target, weights)
        }
        Screening::Full => (Vec::new(), None),
    };
    let sum = polarisation::Controls {
        bands,
        cutoff: controls.cutoff,
        target,
        elements: controls.elements,
    };
    let frequencies = &controls.frequencies;
    let axis = controls.axis;
    // The limit first, so that what it refuses is refused before the
    // polarisation is summed.
    let limits: Option<(Vec<ResponseLimit>, Drude)> = match controls.velocities {
        Some(velocities) => Some(head::response(
            ctx,
            bloch,
            &sum,
            velocities,
            (axis, frequencies),
            weights.as_deref(),
        )?),
        None => None,
    };
    if let Some((_, drude)) = &limits
        && drude.states > 0
        && drude.multiplet_velocity > MULTIPLET_VELOCITY
    {
        return Err(unsupported(
            format!(
                "the intraband limit q → 0 of a degenerate multiplet at the Fermi level whose velocity is not diagonal in the states given (|v_nm| up to {:e} Ha Bohr)",
                drude.multiplet_velocity
            ),
            "the intraband wings of such a multiplet depend on the direction of approach, which they are not resolved in; leave the Q = 0 term bare (no velocities)",
        ));
    }
    let (responses, reduced) =
        polarisation::response(ctx, bloch, &sum, axis, frequencies, weights.as_deref())?;
    if responses
        .first()
        .is_some_and(|first| first.polarisation.kept == 0)
    {
        return Err(invalid(
            "wannier.spectral.bands",
            format!(
                "every transition among the first {bands} bands lies inside the target group: nothing would screen; compute bands outside the target (too few empty bands)"
            ),
        ));
    }
    // Every frequency's factors are held at once, beside its polarisation.
    let per_frequency: u64 = responses.first().map_or(0, |first| {
        first
            .polarisation
            .points
            .iter()
            .map(|point| {
                let size = point.vectors.len() as u64;
                size * size * 16 + size * 40
            })
            .sum()
    });
    ctx.memory()
        .check(per_frequency.saturating_mul(2 * responses.len() as u64))?;
    let madelung = supercell_madelung(ctx, bloch)?;
    let screens: Vec<ComplexScreen> = responses
        .iter()
        .enumerate()
        .map(|(index, response)| {
            let zero = match &limits {
                Some((limits, drude)) => Zero::Limit {
                    limit: &limits[index],
                    drude,
                },
                None => Zero::Bare,
            };
            ComplexScreen::new(ctx, bloch, &response.polarisation, &zero, madelung)
        })
        .collect::<Result<_>>()?;
    let corrections: Vec<&dyn interactions::Correction> = screens
        .iter()
        .map(|screen| screen as &dyn interactions::Correction)
        .collect();
    let mut all = interactions::assemble_with(
        ctx,
        bloch,
        wannier,
        &controls.interactions,
        &corrections,
        true,
        interactions::Coulomb::Periodic,
    )?;
    if all.len() != screens.len() + 1 {
        return Err(numeric(
            "qemicore_wannier::spectral::run",
            "the assembly did not return one interaction per frequency",
        ));
    }
    let screened = all.split_off(1);
    let (bare, _) = all.swap_remove(0);
    let metallic = fermi_surface(
        bloch,
        bands,
        match controls.screening {
            Screening::Full => None,
            Screening::Constrained => Some(&subspace),
        },
    );
    let drude = limits.as_ref().map(|(_, drude)| drude.clone());
    let crossover = drude.as_ref().and_then(|drude| {
        if drude.states == 0 || drude.density_of_states <= 0.0 {
            return None;
        }
        let trace = drude.plasma[0][0] + drude.plasma[1][1] + drude.plasma[2][2];
        let speed = (trace / (4.0 * std::f64::consts::PI * drude.density_of_states)).sqrt();
        let shortest = responses.first().and_then(|first| {
            first
                .polarisation
                .points
                .iter()
                .flat_map(|point| point.squares.iter().copied())
                .filter(|&square| square > 0.0)
                .reduce(f64::min)
        })?;
        Some(speed * shortest.sqrt())
    });
    let mut points = Vec::with_capacity(screened.len());
    for (index, ((mut interactions, imaginary), response)) in
        screened.into_iter().zip(&responses).enumerate()
    {
        let imaginary = imaginary.ok_or_else(|| {
            numeric(
                "qemicore_wannier::spectral::run",
                "the assembly returned no imaginary parts",
            )
        })?;
        let projected = weights.as_ref().map(|weights| Projected {
            bands: response.polarisation.target.clone(),
            mixed_states: weights
                .iter()
                .flat_map(|row| row[..bands].iter())
                .filter(|&&p| p > SUBSPACE_TOLERANCE && p < 1.0 - SUBSPACE_TOLERANCE)
                .count(),
            reduced_transitions: reduced,
        });
        let screen = &screens[index];
        let mut screening = record(&response.polarisation, screen, &bare, projected);
        screening.warnings.push(format!(
            "screened at {}; no convergence sequence in bands or cutoff was run (crpa::run measures it at ω = 0)",
            describe(axis, response.frequency)
        ));
        let dielectric = screen.dielectric;
        if dielectric.shift.re > 0.0 {
            screening.warnings.push(format!(
                "screening the Q = 0 term raised the real part of every density-density element by {:e} Ha: the Madelung constant of this supercell is negative (an elongated supercell)",
                dielectric.shift.re
            ));
        }
        if metallic && dielectric.treatment == Treatment::Bare {
            screening.warnings.push(METAL_WARNING.into());
        }
        if let Some(scale) = crossover
            && response.frequency > 0.0
            && response.frequency < CROSSOVER_MULTIPLE * scale
        {
            screening.warnings.push(format!(
                "ω = {} Ha is within {CROSSOVER_MULTIPLE} times the crossover v_F q_min = {scale:e} Ha: the Drude limit q → 0 at fixed ω does not describe the Γ cell of this mesh there",
                response.frequency
            ));
        }
        let odd = limits
            .as_ref()
            .map_or(0.0, |(limits, _)| limits[index].odd)
            .max(response.odd);
        interactions.kind = label(&response.polarisation);
        interactions.screening = Some(screening);
        points.push(Point {
            frequency: response.frequency,
            interactions,
            imaginary,
            dielectric,
            odd,
        });
    }
    let analytic = analyse(axis, &points);
    let mut warnings = Vec::new();
    let scale = onsite(&bare).iter().fold(0.0_f64, |a, b| a.max(b.abs()));
    if analytic
        .absorption
        .is_some_and(|absorption| absorption > 1e-12 * scale)
    {
        warnings.push(format!(
            "an on-site U has a positive imaginary part, up to {:e} Ha, at a real frequency ω > 0: the screened Q = 0 term of this supercell (negative Madelung constant) reverses the sign of its absorption",
            analytic.absorption.unwrap_or(0.0)
        ));
    }
    if metallic && limits.is_none() {
        warnings.push(METAL_WARNING.into());
    }
    if let Some(scale) = crossover
        && frequencies
            .iter()
            .any(|&omega| omega > 0.0 && omega < CROSSOVER_MULTIPLE * scale)
    {
        warnings.push(format!(
            "frequencies below {CROSSOVER_MULTIPLE} v_F q_min = {:e} Ha: the Drude limit is taken at fixed ω and does not describe the Γ cell of this mesh there",
            CROSSOVER_MULTIPLE * scale
        ));
    }
    Ok(Spectrum {
        axis,
        bare,
        points,
        drude,
        crossover,
        analytic,
        warnings,
    })
}

/// The measured analytic properties of the points.
fn analyse(axis: Axis, points: &[Point]) -> Analytic {
    let mut odd: f64 = 0.0;
    let mut absorption: Option<f64> = None;
    let mut reality: Option<f64> = None;
    let mut asymmetry: f64 = 0.0;
    for point in points {
        odd = odd.max(point.odd);
        let count = point.interactions.wannier;
        let (real, imaginary) = (&point.interactions.density, &point.imaginary.density);
        for i in 0..count {
            for j in 0..count {
                let (ij, ji) = (i * count + j, j * count + i);
                let difference = ((real[ij] - real[ji]).powi(2)
                    + (imaginary[ij] - imaginary[ji]).powi(2))
                .sqrt();
                asymmetry = asymmetry.max(difference);
            }
        }
        match axis {
            Axis::Real { .. } if point.frequency > 0.0 => {
                for i in 0..count {
                    let value = imaginary[i * count + i];
                    absorption = Some(absorption.map_or(value, |a: f64| a.max(value)));
                }
            }
            Axis::Real { .. } => {}
            Axis::Imaginary => {
                let largest = imaginary.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
                reality = Some(reality.map_or(largest, |r: f64| r.max(largest)));
            }
        }
    }
    Analytic {
        odd,
        absorption,
        reality,
        asymmetry,
    }
}
