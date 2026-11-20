//! Constrained RPA at imaginary frequencies: the interactions between Wannier
//! functions screened dynamically, `U(iω)`, on a grid of imaginary
//! frequencies chosen by the caller.
//!
//! # Why the imaginary axis
//!
//! On the real axis `W(ω)` has poles at every transition energy and the
//! plasmon, and needs a broadening that changes the answer; on the imaginary
//! axis it is smooth and real, which is where a dynamical-mean-field solver
//! or an analytic continuation takes it from. With the polarisation
//! `P(q, iω) = (2/(N_kΩ)) Σ (f_i − f_j)/(ε_i − ε_j + iω) M M*` of
//! [`crate::polarisation::imaginary`] — the constrained one, the same pairs
//! removed or weighted as in the static [`crate::crpa`] —
//!
//! ```text
//! W_r(q, iω) = [1 − v(q) P_r(q, iω)]⁻¹ v(q) ,
//! U_ab(iω)   = (1/Ω_sc) Σ_q Σ_{GG'} ρ̃_a(q+G)* W_{r,GG'}(q, iω) ρ̃_b(q+G') ,
//! ```
//!
//! assembled exactly as the static elements are: the same densities, the
//! same correction to the bare element, the same `Q = 0` treatment with the
//! head and wings of [`crate::head::imaginary`] at the same `iω`.
//!
//! # What is guaranteed, and what is measured
//!
//! - **The static limit.** At `ω = 0` every weight factor is exactly one, so
//!   the point at `ω = 0` is what [`crate::crpa::screen`] (or
//!   [`crate::crpa::screen_with_limit`], for states with a Hamiltonian, and
//!   [`crate::crpa::screen_metal`] for a metal with one) returns for
//!   [`crate::polarisation::run`] at the same bands and cutoff, bit for bit
//!   (tested).
//! - **Reality.** `χ⁰(r, r', iω)` is real for any states. In plane waves
//!   `P(q, iω) = H + iD` with `H` Hermitian and `D` the part odd in `ω`,
//!   which vanishes for states with time-reversal symmetry. The odd parts of
//!   the polarisation and of the wings are measured at every frequency,
//!   each relative to the two halves it is the difference of — the relative
//!   departure of the states from time-reversal symmetry, which does not
//!   grow with `ω` — and a set whose odd part exceeds
//!   [`ODD_TOLERANCE`] is refused as lacking time-reversal symmetry; below
//!   it, `D` is the eigensolver's departure from that symmetry and is not
//!   used. Measured on the plane-wave hydrogen chain of the tests: `4e-9`
//!   with complete multiplets (eigensolver residual `9e-8`), and `5e-6` to
//!   `1e-4` with a band count that cuts a degenerate multiplet — the states
//!   kept at `k` and `−k` then differ — which is why such a band count is
//!   refused before anything is summed when the next band is known. Dropping a relative `δ` changes an on-site element by `O(δ²)` and
//!   an off-diagonal one by at most `O(δ)` of the static screening effect
//!   (`D` falls as `1/ω`, the screening it would correct as `1/ω²`). The largest imaginary part discarded in
//!   the assembly is returned.
//! - **Monotone approach to the bare interaction.** Each term of `H` carries
//!   `s = Δ²/(Δ² + ω²)`, which falls from one to zero, so `−H(iω)` falls in
//!   the Loewner order and the `Q ≠ 0` part and `q = 0` body of every on-site
//!   `U_ii(iω)` rise monotonically from the static value to the bare one;
//!   for large `ω`, `U_bare − U_ii(iω) ≈ c_i/ω²`. The screened `Q = 0` term
//!   `ξ_ε(iω)` follows its tensor `ε(iω) → 1`, rising with it when the
//!   supercell's Madelung constant is positive. Returned in [`Analytic`]:
//!   the largest fall of any `U_ii` between neighbouring frequencies (none
//!   is expected), what remains of the screening at the last frequency,
//!   `ω² (U_bare − U)` there, and its change from the frequency before — a
//!   measure of whether the grid reaches the `ω⁻²` regime.
//! - **Metals.** A Fermi-surface pair has `s = 0` at every `ω > 0`: the
//!   intraband term screens only statically. For states with a Hamiltonian
//!   a metal (a partially filled band outside the target) is screened at
//!   `ω = 0` by the static Thomas–Fermi limit of [`crate::crpa`] — the
//!   `Q = 0` term completely, the `q = 0` body as the Schur complement of
//!   `P₀₀` — under the same rule (a metal that conducts in fewer than three
//!   directions is refused), so the point at `ω = 0` is what
//!   [`crate::crpa::screen_metal`] returns bit for bit. At `ω > 0` its
//!   `Q = 0` term needs the Drude head `1 + Ω²/ω²` and the intraband wings,
//!   which are not computed here: a grid with a positive frequency is
//!   refused by name ([`crate::spectral`] computes them). States without a
//!   Hamiltonian keep the bare `Q = 0` term at every frequency, with the
//!   same warning as in [`crate::crpa`].
//!
//! # What is not here
//!
//! - **The real axis, and states without time-reversal symmetry.** Those
//!   are [`crate::spectral`]'s, which keeps the odd part and factorises a
//!   general complex dielectric matrix; there is no analytic continuation
//!   in either module.
//! - **Convergence sequences.** The bands and cutoff are one setting; their
//!   convergence at `ω = 0` is [`crate::crpa::run`]'s, and at `ω > 0` the
//!   screening is weaker, so the static sequence bounds the change.
//! - The label: [`Interactions::kind`] keeps the static names
//!   ([`interactions::Kind::CrpaStatic`], [`interactions::Kind::RpaStatic`])
//!   to say which transitions screen; the frequency of each element is that
//!   of its [`Point`].
//!
//! # Determinism
//!
//! As in the static modules: every parallel stage writes indexed records and
//! every sum that enters a result is a serial fold.

use qemicore_common::{Result, ctx::Ctx};

use crate::{
    bloch::Bloch,
    crpa::{
        METAL_LIMIT, METAL_WARNING, Screen, Screening, Target, Zero, check_conducting, check_gauge,
        fermi_surface, head_warning, label, onsite, record, target_of,
    },
    head::{self, Drude, ImaginaryLimit, Velocities},
    interactions::{self, Correction, Interactions},
    linear::{invalid, numeric, unsupported},
    mlwf::Wannier,
    polarisation::{self, Imaginary, SUBSPACE_TOLERANCE},
};

/// Largest relative odd part of the polarisation or of its wings accepted
/// before a set is refused as lacking time-reversal symmetry.
pub const ODD_TOLERANCE: f64 = 1e-6;

/// Energy difference in Hartree below which the last band kept and the
/// first left out are one degenerate multiplet, which a band count must not
/// split (see [`run`]).
pub const MULTIPLET_TOLERANCE: f64 = 1e-6;

/// Relative change of `ω² (U_bare − U)` between the last two frequencies
/// above which the grid is reported as not reaching the `ω⁻²` regime.
pub const TAIL_FRACTION: f64 = 0.1;

/// What to compute.
#[derive(Debug, Clone, PartialEq)]
pub struct Controls {
    /// Which transitions screen.
    pub screening: Screening,
    /// Number of lowest bands of the Bloch set in the polarisation.
    pub bands: usize,
    /// The dielectric cutoff `E_eps` on `|q+G|²/2`, in Hartree.
    pub cutoff: f64,
    /// The imaginary frequencies `ω` in Hartree: finite, non-negative,
    /// strictly ascending, at most
    /// [`crate::polarisation::MAX_FREQUENCIES`]. Include `0` for the static
    /// value.
    pub frequencies: Vec<f64>,
    /// How the matrix elements of the polarisation are obtained.
    pub elements: polarisation::Elements,
    /// Shells and exchange, as for the bare interaction.
    pub interactions: interactions::Controls,
}

/// The interaction at one imaginary frequency.
#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    /// `ω` in Hartree.
    pub frequency: f64,
    /// `U(iω)`, `U′(iω)`, `J(iω)` and `V(R, iω)`, with the record of their
    /// screening at this frequency.
    pub interactions: Interactions,
    /// The larger relative odd part, of the polarisation or of the wings of
    /// its limit `q → 0`, at this frequency: zero at `ω = 0`.
    pub odd: f64,
}

/// The analytic properties of the result, measured.
#[derive(Debug, Clone, PartialEq)]
pub struct Analytic {
    /// Largest imaginary part discarded from any element at any frequency,
    /// in Hartree.
    pub imaginary: f64,
    /// Largest odd part over the frequencies (see [`Point::odd`]).
    pub odd: f64,
    /// Largest `U_ii(iω_n) − U_ii(iω_{n+1})` over functions and neighbouring
    /// frequencies, in Hartree: at most rounding when `U` rises
    /// monotonically, as it must for the bare `Q = 0` term.
    pub largest_fall: f64,
    /// `U_bare,ii − U_ii(iω)` at the last frequency, per function, in
    /// Hartree.
    pub remaining: Vec<f64>,
    /// `ω² (U_bare,ii − U_ii(iω))` at the last frequency, per function, in
    /// Hartree³: the coefficient of the `ω⁻²` tail once it is reached.
    pub tail: Vec<f64>,
    /// Largest relative change of that coefficient from the frequency before
    /// the last, over the functions; `None` when fewer than two frequencies
    /// are positive.
    pub tail_change: Option<f64>,
}

/// The dynamically screened interactions on the frequency grid.
#[derive(Debug, Clone, PartialEq)]
pub struct Dynamic {
    /// The bare elements: what [`interactions::run`] returns.
    pub bare: Interactions,
    /// One point per frequency, in the order given.
    pub points: Vec<Point>,
    /// Reality, monotonicity and the approach to the bare interaction.
    pub analytic: Analytic,
    /// What a reader must know before using the numbers.
    pub warnings: Vec<String>,
}

/// Compute `U(iω)`, `U′(iω)`, `J(iω)` and `V(R, iω)` between the Wannier
/// functions of `wannier`, built from `bloch`, at every frequency of
/// `controls.frequencies`, constrained as [`crate::crpa::run`] is for
/// [`Screening::Constrained`] (isolated band group or entangled subspace) or
/// unconstrained for [`Screening::Full`].
///
/// # Errors
/// Refuses a gauge that does not match the Bloch set; a band count of zero or
/// beyond the Bloch set, and one that splits a degenerate multiplet (to
/// [`MULTIPLET_TOLERANCE`]) at any mesh point; frequencies that are not
/// finite, non-negative and strictly ascending, or too many; for [`Screening::Constrained`], target
/// bands outside the band count and a band count whose every transition lies
/// inside the target; states whose odd part exceeds [`ODD_TOLERANCE`]
/// (no time-reversal symmetry); everything [`crate::polarisation::imaginary`]
/// and [`crate::head::imaginary`] refuse — metals without an occupation
/// function, occupations outside `[0, 1]`, matrices over the ceiling — and
/// everything [`interactions::run`] refuses; for a metal with a Hamiltonian,
/// by messages beginning with [`crate::crpa::METAL_LIMIT`], any frequency
/// above zero and a metal that conducts in fewer than three directions;
/// propagates memory exhaustion and cancellation.
#[allow(clippy::too_many_lines)] // Refusals, the sums, the screens, then the record of each point.
pub fn run(ctx: &Ctx, bloch: &Bloch, wannier: &Wannier, controls: &Controls) -> Result<Dynamic> {
    ctx.check_cancelled()?;
    check_gauge(bloch, wannier)?;
    let bands = controls.bands;
    if bands == 0 || bands > bloch.bands() {
        return Err(invalid(
            "wannier.frequency.bands",
            format!(
                "a band count of {bands} must be positive and within the {} bands of the Bloch set",
                bloch.bands()
            ),
        ));
    }
    polarisation::check_frequencies(&controls.frequencies)?;
    // A band count that cuts a degenerate multiplet keeps different partners
    // at k and −k: the set loses time-reversal symmetry by truncation.
    if bands < bloch.bands() {
        for k in 0..bloch.kpoints() {
            let energies = bloch.eigenvalues(k);
            let split = energies[bands] - energies[bands - 1];
            if split < MULTIPLET_TOLERANCE {
                return Err(unsupported(
                    format!(
                        "U(iω) with a band count that splits a degenerate multiplet: bands {} and {bands} at mesh point {k} lie {split:e} Ha apart",
                        bands - 1
                    ),
                    "the states kept at k and −k then differ within the multiplet, which breaks time-reversal symmetry of the set; take one band more or fewer",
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
                    "wannier.frequency.bands",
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
    let metallic = fermi_surface(
        bloch,
        bands,
        match controls.screening {
            Screening::Full => None,
            Screening::Constrained => Some(&subspace),
        },
    );
    // The limit first, so that what is refused is refused before the
    // polarisation is summed: the k·p limit at every iω of an insulating
    // screen, or the static limit of a metal, which needs its Drude limit to
    // conduct in three directions and is not computed here at ω > 0.
    let zero = match (bloch.atoms(), metallic) {
        (None, _) => Limits::Bare,
        (Some(_), true) => {
            if let Some(&omega) = frequencies.iter().find(|&&omega| omega > 0.0) {
                return Err(unsupported(
                    format!(
                        "{METAL_LIMIT} at the imaginary frequency ω = {omega} Ha: a partially filled band outside the target screens and the states carry their Hamiltonian"
                    ),
                    "this module screens a metal at ω = 0 only (the static Thomas–Fermi limit of crpa); at ω > 0 its Q = 0 term needs the Drude head 1 + Ω²/ω² and the intraband wings, which qemicore_wannier::spectral::run computes on the imaginary axis",
                ));
            }
            let drude = head::drude(
                ctx,
                bloch,
                &sum,
                Velocities::Pseudopotential,
                weights.as_deref(),
            )?;
            check_conducting(&drude)?;
            Limits::Metal(drude)
        }
        (Some(_), false) => Limits::Insulator(head::imaginary(
            ctx,
            bloch,
            &sum,
            Velocities::Pseudopotential,
            frequencies,
            weights.as_deref(),
        )?),
    };
    let limits = match &zero {
        Limits::Insulator(limits) => Some(limits),
        Limits::Bare | Limits::Metal(_) => None,
    };
    let (sums, reduced): (Vec<Imaginary>, usize) = match &weights {
        Some(weights) => polarisation::imaginary_projected(ctx, bloch, &sum, frequencies, weights)?,
        None => (polarisation::imaginary(ctx, bloch, &sum, frequencies)?, 0),
    };
    if sums
        .first()
        .is_some_and(|first| first.polarisation.kept == 0)
    {
        return Err(invalid(
            "wannier.frequency.bands",
            format!(
                "every transition among the first {bands} bands lies inside the target group: nothing would screen; compute bands outside the target (too few empty bands)"
            ),
        ));
    }
    let odd: Vec<f64> = sums
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let wings = limits.as_ref().map_or(0.0, |limits| limits[index].odd);
            entry.odd.max(wings)
        })
        .collect();
    if let Some((index, worst)) = odd
        .iter()
        .enumerate()
        .find(|(_, value)| **value > ODD_TOLERANCE)
    {
        return Err(unsupported(
            format!(
                "U(iω) of states without time-reversal symmetry: at ω = {} Ha the part of the polarisation odd in ω is {worst:e} of the two halves it is the difference of",
                frequencies[index]
            ),
            "the odd part vanishes for time-reversal-symmetric states, and only the even part is screened here; for states that break the symmetry (complex hoppings, a magnetic field) qemicore_wannier::spectral::run keeps the odd part; a band count that cuts a degenerate multiplet among the computed bands is not supported by either",
        ));
    }
    // Every frequency's factors are held at once, beside its polarisation.
    let per_frequency: u64 = sums.first().map_or(0, |first| {
        first
            .polarisation
            .points
            .iter()
            .map(|point| {
                let size = point.vectors.len() as u64;
                size * size * 16 + size * 32
            })
            .sum()
    });
    ctx.memory()
        .check(per_frequency.saturating_mul(2 * sums.len() as u64))?;
    let screens: Vec<Screen> = sums
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let limit = match &zero {
                Limits::Bare => Zero::Bare,
                Limits::Insulator(limits) => Zero::Limit(&limits[index].limit),
                Limits::Metal(drude) => Zero::Metal(drude),
            };
            Screen::new(ctx, bloch, &entry.polarisation, limit)
        })
        .collect::<Result<_>>()?;
    let corrections: Vec<&dyn Correction> = screens
        .iter()
        .map(|screen| screen as &dyn Correction)
        .collect();
    let mut all = interactions::assemble(
        ctx,
        bloch,
        wannier,
        &controls.interactions,
        &corrections,
        interactions::Coulomb::Periodic,
    )?;
    if all.len() != screens.len() + 1 {
        return Err(numeric(
            "qemicore_wannier::frequency::run",
            "the assembly did not return one interaction per frequency",
        ));
    }
    let screened: Vec<Interactions> = all.split_off(1);
    let bare = all.swap_remove(0);
    // Only a bare Q = 0 term leaves a metal unscreened there.
    let unscreened = metallic && matches!(zero, Limits::Bare);
    let mut points = Vec::with_capacity(screened.len());
    for (index, (mut interactions, entry)) in screened.into_iter().zip(&sums).enumerate() {
        let projected = weights.as_ref().map(|weights| interactions::Projected {
            bands: entry.polarisation.target.clone(),
            mixed_states: weights
                .iter()
                .flat_map(|row| row[..bands].iter())
                .filter(|&&p| p > SUBSPACE_TOLERANCE && p < 1.0 - SUBSPACE_TOLERANCE)
                .count(),
            reduced_transitions: reduced,
        });
        let mut screening = record(&entry.polarisation, &screens[index], &bare, projected);
        screening.warnings.push(format!(
            "screened at the imaginary frequency ω = {} Ha, not statically; no convergence sequence in bands or cutoff was run (crpa::run measures it at ω = 0)",
            entry.frequency
        ));
        head_warning(&mut screening, &onsite(&interactions));
        if unscreened {
            screening.warnings.push(METAL_WARNING.into());
        }
        interactions.kind = label(&entry.polarisation);
        interactions.screening = Some(screening);
        points.push(Point {
            frequency: entry.frequency,
            interactions,
            odd: odd[index],
        });
    }
    let analytic = analyse(&bare, &points);
    let mut warnings = Vec::new();
    let largest = onsite(&bare).iter().fold(0.0_f64, |a, b| a.max(b.abs()));
    if analytic.largest_fall > 1e-12 * largest {
        warnings.push(format!(
            "an on-site U falls by {:e} Ha between neighbouring frequencies: the screened Q = 0 term of this supercell falls as its tensor approaches one (a negative Madelung constant), which the rest of the element does not do",
            analytic.largest_fall
        ));
    }
    if analytic
        .tail_change
        .is_some_and(|change| change > TAIL_FRACTION)
    {
        warnings.push(format!(
            "the largest frequency does not reach the ω⁻² regime: ω² (U_bare − U) changes by {:.3} of itself from the frequency before",
            analytic.tail_change.unwrap_or(0.0)
        ));
    }
    if unscreened {
        warnings.push(METAL_WARNING.into());
    }
    Ok(Dynamic {
        bare,
        points,
        analytic,
        warnings,
    })
}

/// What screens the `Q = 0` term at every frequency of [`run`].
enum Limits {
    /// Nothing: states without a Hamiltonian.
    Bare,
    /// The k·p limit of an insulating screen at every frequency.
    Insulator(Vec<ImaginaryLimit>),
    /// The static limit of a metal (at `ω = 0` only).
    Metal(Drude),
}

/// The measured analytic properties of the points against the bare
/// interaction.
fn analyse(bare: &Interactions, points: &[Point]) -> Analytic {
    let unscreened = onsite(bare);
    let mut imaginary: f64 = 0.0;
    let mut odd: f64 = 0.0;
    let mut largest_fall = f64::NEG_INFINITY;
    for point in points {
        imaginary = imaginary.max(point.interactions.imaginary);
        odd = odd.max(point.odd);
    }
    for pair in points.windows(2) {
        let (before, after) = (onsite(&pair[0].interactions), onsite(&pair[1].interactions));
        for (u, v) in before.iter().zip(&after) {
            largest_fall = largest_fall.max(u - v);
        }
    }
    let coefficient = |point: &Point| -> Vec<f64> {
        let omega = point.frequency;
        onsite(&point.interactions)
            .iter()
            .zip(&unscreened)
            .map(|(u, bare)| omega * omega * (bare - u))
            .collect()
    };
    let last = points.last();
    let remaining = last.map_or_else(Vec::new, |point| {
        onsite(&point.interactions)
            .iter()
            .zip(&unscreened)
            .map(|(u, bare)| bare - u)
            .collect()
    });
    let tail = last.map_or_else(Vec::new, coefficient);
    let tail_change = match points {
        [.., before, after] if before.frequency > 0.0 => {
            let earlier = coefficient(before);
            Some(
                earlier
                    .iter()
                    .zip(&tail)
                    .map(|(a, b)| if *b == 0.0 { 0.0 } else { ((b - a) / b).abs() })
                    .fold(0.0, f64::max),
            )
        }
        _ => None,
    };
    Analytic {
        imaginary,
        odd,
        largest_fall: if largest_fall.is_finite() {
            largest_fall
        } else {
            0.0
        },
        remaining,
        tail,
        tail_change,
    }
}
