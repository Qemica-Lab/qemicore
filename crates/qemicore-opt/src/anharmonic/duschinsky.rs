//! Duschinsky rotation between two electronic states' normal modes, and the
//! Franck–Condon factors it implies.
//!
//! # The relation
//!
//! Two electronic states of one molecule have different equilibrium
//! geometries `R`, `R′` and different normal modes `L`, `L′` (columns,
//! orthonormal in mass-weighted Cartesian coordinates). A nuclear
//! configuration has coordinates `Q` in the initial state's modes and `Q′` in
//! the final state's, and to the extent both sets span the same vibrational
//! space,
//!
//! ```text
//! Q′ = J Q + K,    J = L′ᵀ L,    K = L′ᵀ M^{1/2} (R − R′)
//! ```
//!
//! `J` is the Duschinsky rotation and `K` the displacement, in
//! `√mₑ·bohr`. Everything a harmonic vibronic band shape needs follows from
//! `J`, `K` and the two sets of frequencies.
//!
//! # The frame: Eckart, by mass-weighted superposition
//!
//! `R − R′` is only meaningful in a common frame. Both structures are moved
//! to their centres of mass and the final state is rotated by the proper
//! rotation `T` that minimizes `Σ_a m_a |R_a − T R′_a|²`. The stationarity
//! condition of that minimum is `Σ_a m_a (T R′_a) × R_a = 0` — the Eckart
//! condition for the displacement measured from the final geometry, also
//! known as the zeroth-order axis-switching condition. It is what makes the
//! geometry change orthogonal to the final state's infinitesimal rotations,
//! so `K` captures all of it: [`Duschinsky::unprojected_displacement`]
//! measures what is left, and should vanish. [`crate::align`] solves the
//! unweighted problem with the same quaternion construction; the weights are
//! the only difference, and they are not optional here.
//!
//! Axis switching beyond zeroth order is not treated. Its signature is a `J`
//! that is not orthogonal: the two vibrational spaces are each orthogonal to
//! rigid motion *at their own geometry*, and those are different subspaces
//! when the geometries differ. [`Duschinsky::orthogonality_defect`] reports
//! `max |JJᵀ − 1|`; above [`Settings::max_orthogonality_defect`] the run is
//! refused, and below it `J` is used as if orthogonal (`J⁻¹ = Jᵀ`), an
//! approximation of exactly that size.
//!
//! # Franck–Condon factors from the vibrationless initial state
//!
//! The initial vibrational ground state is a Gaussian in `Q`, hence a
//! displaced, squeezed, rotated Gaussian in the final state's dimensionless
//! coordinates `x = Γ′^{1/2} Q′`: `ψ ∝ exp(−½ (x−d)ᵀ W (x−d))` with
//! `W = Γ′^{-1/2} J Γ Jᵀ Γ′^{-1/2}` and `d = Γ′^{1/2} K` (`Γ`, `Γ′` the
//! diagonal frequency matrices). Its overlaps with the final oscillator
//! states `|v′⟩` have the generating function
//!
//! ```text
//! Σ_v′ ⟨v′|0⟩ Π t_i^{v′_i}/√(v′_i!) = ⟨0′|0⟩ exp(½ tᵀ A t + bᵀ t)
//! A = (1 − W)(1 + W)⁻¹,   b = √2 (1 + W)⁻¹ W d
//! ⟨0′|0⟩ = [Π_k 2√w_k/(1 + w_k)]^{1/2} exp(−½ dᵀ W (1 + W)⁻¹ d)
//! ```
//!
//! (`w_k` the eigenvalues of `W`), which follows from integrating the
//! Gaussian against the oscillator generating function
//! `π^{-1/4} exp(−x²/2 + √2 t x − t²/2)`. Differentiating in `t_i` gives the
//! recursion
//!
//! ```text
//! √(v_i + 1) ⟨v + 1_i|0⟩ = b_i ⟨v|0⟩ + Σ_j A_ij √v_j ⟨v − 1_j|0⟩
//! ```
//!
//! which is the Sharp–Rosenstock / Doktorov recursion specialized to a
//! vibrationless initial state. The Franck–Condon factor is the square.
//!
//! Because `ψ` is a normalized state, `Σ_v′ |⟨v′|0⟩|² = 1` exactly. The
//! factors are computed for every final state with at most
//! [`Settings::max_quanta`] quanta in total, and
//! [`Profile::captured`] is the sum over that set: the fraction of the band's
//! intensity the truncation holds, measured rather than assumed.
//!
//! **Not here:** transitions from vibrationally excited initial states (hot
//! bands), Herzberg–Teller terms, anharmonicity in either state, and the
//! sampling of the distribution on a photonic device — that is the quantum
//! solver this module is the classical input of.

use std::collections::BTreeMap;

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::{ELECTRON_MASSES_PER_U, WAVENUMBERS_PER_HARTREE};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;
use qemicore_tensor::workspace::Reservation;

use super::{MAX_MODES, ho, invalid, numeric, unsupported};
use crate::vibrations::Vibrations;

/// Hard ceiling on the number of final vibrational states enumerated.
pub const MAX_STATES: usize = 100_000;

/// Default total quanta of the final states.
pub const DEFAULT_MAX_QUANTA: usize = 3;

/// Default ceiling on `max |JJᵀ − 1|`.
///
/// `J` is treated as orthogonal, so its defect is the relative size of the
/// approximation. Five per cent is a judgement, not a derived bound: it
/// admits the modest geometry changes for which a harmonic profile means
/// anything, and refuses pairs of structures whose vibrational spaces a
/// rigid rotation cannot reconcile.
pub const DEFAULT_MAX_ORTHOGONALITY_DEFECT: f64 = 0.05;

/// Largest relative error tolerated in the normalization of a supplied mode
/// against the supplied masses.
const MODE_NORM_TOLERANCE: f64 = 1e-6;

/// Controls for [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Largest total number of quanta in a final state.
    pub max_quanta: usize,
    /// Largest `max |JJᵀ − 1|` accepted.
    pub max_orthogonality_defect: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            max_quanta: DEFAULT_MAX_QUANTA,
            max_orthogonality_defect: DEFAULT_MAX_ORTHOGONALITY_DEFECT,
        }
    }
}

/// One electronic state: its equilibrium geometry and harmonic analysis.
#[derive(Debug, Clone, Copy)]
pub struct State<'a> {
    /// Equilibrium geometry.
    pub molecule: &'a Molecule,
    /// Normal modes and frequencies at that geometry.
    pub vibrations: &'a Vibrations,
}

/// One vibronic transition from the vibrationless initial state.
#[derive(Debug, Clone, PartialEq)]
pub struct Transition {
    /// Quanta in each final-state mode.
    pub quanta: Vec<usize>,
    /// The overlap `⟨v′|0⟩`. Its sign depends on the modes' phases.
    pub amplitude: f64,
    /// The Franck–Condon factor `|⟨v′|0⟩|²`.
    pub factor: f64,
    /// Energy above the 0–0 transition, `Σ v′_i ω′_i`, in cm⁻¹.
    pub energy: f64,
}

/// Franck–Condon factors from the vibrationless initial state.
#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    /// `⟨0′|0⟩`, positive.
    pub overlap_00: f64,
    /// Every final state with at most the requested total quanta, by
    /// ascending total and then lexicographically.
    pub transitions: Vec<Transition>,
    /// `Σ` of the factors listed: the fraction of the sum rule captured.
    pub captured: f64,
}

/// Duschinsky relation between two states, and its Franck–Condon profile.
#[derive(Debug, Clone, PartialEq)]
pub struct Duschinsky {
    /// `J`: rows are final-state modes, columns initial-state modes.
    pub rotation: Matrix<f64>,
    /// `K` in `√mₑ·bohr`, one entry per final-state mode.
    pub displacement: Vec<f64>,
    /// `d = Γ′^{1/2} K`: the displacement in the final state's dimensionless
    /// normal coordinates.
    pub dimensionless_displacement: Vec<f64>,
    /// Huang–Rhys factor `S_i = d_i²/2` of each final-state mode.
    pub huang_rhys: Vec<f64>,
    /// `Σ ω′_i S_i` in cm⁻¹: the energy of the final state's harmonic surface
    /// at the initial geometry, above its minimum.
    pub reorganisation_final: f64,
    /// The energy of the initial state's harmonic surface at the final
    /// geometry, above its minimum, in cm⁻¹.
    pub reorganisation_initial: f64,
    /// `max |JJᵀ − 1|` and `max |JᵀJ − 1|`, whichever is larger.
    pub orthogonality_defect: f64,
    /// `|Σ_a m_a R′_a × R_a|` after alignment, in `mₑ·bohr²`: the Eckart
    /// condition's residual.
    pub eckart_residual: f64,
    /// The part of `M^{1/2}(R − R′)` outside the final state's vibrational
    /// space, in `√mₑ·bohr`. Zero when the frames satisfy the Eckart
    /// condition.
    pub unprojected_displacement: f64,
    /// The proper rotation applied to the final state's frame.
    pub frame_rotation: [[f64; 3]; 3],
    /// Final-state wavenumbers, in cm⁻¹, as supplied.
    pub final_wavenumbers: Vec<f64>,
    /// Franck–Condon factors from the vibrationless initial state.
    pub franck_condon: Profile,
}

/// Number of final states with at most `max_quanta` quanta in `modes` modes,
/// `C(modes + max_quanta, max_quanta)`; `None` once it passes [`MAX_STATES`].
#[must_use]
pub fn state_count(modes: usize, max_quanta: usize) -> Option<usize> {
    let n = modes.checked_add(max_quanta)?;
    let mut count = 1_usize;
    for step in 1..=max_quanta.min(modes) {
        // C(n, k) built as C(n, k−1)·(n−k+1)/k, exact at every step.
        count = count.checked_mul(n - step + 1)? / step;
        if count > MAX_STATES {
            return None;
        }
    }
    Some(count)
}

/// Bytes [`franck_condon`] admits for `states` final states of `modes` modes.
#[must_use]
pub fn workspace_bytes(modes: usize, states: usize) -> u64 {
    let (m, n) = (
        u64::try_from(modes).unwrap_or(u64::MAX),
        u64::try_from(states).unwrap_or(u64::MAX),
    );
    // Each state: its quanta twice (list and index), amplitudes and bookkeeping.
    n.saturating_mul(m.saturating_mul(16).saturating_add(96))
}

/// Franck–Condon factors from the vibrationless initial state, from the
/// Duschinsky relation in dimensionless form.
///
/// `rotation` is `J` (final × initial), `displacement` is `d = Γ′^{1/2} K` in
/// the final state's dimensionless normal coordinates, and the wavenumbers
/// are in cm⁻¹. `J` is used as if orthogonal.
///
/// # Errors
/// - [`qemicore_common::QError::InvalidInput`] for mismatched shapes, no
///   modes or more than [`MAX_MODES`], non-positive or non-finite
///   frequencies, a non-finite `J` or `d`, or a final-state count above
///   [`MAX_STATES`].
/// - [`qemicore_common::QError::Numeric`] if `J Γ Jᵀ` is not positive
///   definite (a singular `J`).
/// - [`qemicore_common::QError::MemoryExceeded`] and
///   [`qemicore_common::QError::Cancelled`] from the context.
pub fn franck_condon(
    ctx: &Ctx,
    initial_wavenumbers: &[f64],
    final_wavenumbers: &[f64],
    rotation: &Matrix<f64>,
    displacement: &[f64],
    max_quanta: usize,
) -> Result<Profile> {
    ctx.check_cancelled()?;
    let m = final_wavenumbers.len();
    if m == 0
        || m > MAX_MODES
        || initial_wavenumbers.len() != m
        || rotation.rows() != m
        || rotation.cols() != m
        || displacement.len() != m
    {
        return Err(invalid(
            "franck_condon",
            format!(
                "expected 1..={MAX_MODES} modes with matching frequencies, a square rotation \
                 and one displacement per mode"
            ),
        ));
    }
    if initial_wavenumbers
        .iter()
        .chain(final_wavenumbers)
        .any(|w| !w.is_finite() || *w <= 0.0)
        || !rotation.all_finite()
        || displacement.iter().any(|d| !d.is_finite())
    {
        return Err(invalid(
            "franck_condon",
            "frequencies must be positive and finite; the rotation and displacement finite",
        ));
    }
    let Some(states) = state_count(m, max_quanta) else {
        return Err(invalid(
            "franck_condon.max_quanta",
            format!("{max_quanta} quanta in {m} modes is more than {MAX_STATES} final states"),
        ));
    };
    let _memory = Reservation::new(ctx, workspace_bytes(m, states))?;

    let Gaussian {
        overlap_00,
        a: a_matrix,
        b,
    } = Gaussian::new(
        ctx,
        initial_wavenumbers,
        final_wavenumbers,
        rotation,
        displacement,
    )?;

    let mut index: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
    let mut transitions: Vec<Transition> = Vec::with_capacity(states);
    for total in 0..=max_quanta {
        ctx.check_cancelled()?;
        let mut level = Vec::new();
        compositions(m, total, &mut vec![0; m], 0, &mut level);
        for quanta in level {
            let amplitude = if total == 0 {
                overlap_00
            } else {
                recurse(&quanta, &a_matrix, &b, &index, &transitions)?
            };
            let mut energy = 0.0;
            for (v, wavenumber) in quanta.iter().zip(final_wavenumbers) {
                energy += *v as f64 * wavenumber;
            }
            index.insert(quanta.clone(), transitions.len());
            transitions.push(Transition {
                quanta,
                amplitude,
                factor: amplitude * amplitude,
                energy,
            });
        }
    }
    let mut captured = 0.0;
    for transition in &transitions {
        captured += transition.factor;
    }
    if !captured.is_finite() {
        return Err(numeric("franck_condon", "non-finite Franck–Condon factor"));
    }
    Ok(Profile {
        overlap_00,
        transitions,
        captured,
    })
}

/// The initial vibrationless state in the final oscillators' Bargmann
/// representation: `⟨0′|0⟩ exp(½ tᵀ A t + bᵀ t)`.
struct Gaussian {
    overlap_00: f64,
    a: Matrix<f64>,
    b: Vec<f64>,
}

impl Gaussian {
    fn new(
        ctx: &Ctx,
        initial_wavenumbers: &[f64],
        final_wavenumbers: &[f64],
        rotation: &Matrix<f64>,
        displacement: &[f64],
    ) -> Result<Self> {
        let m = final_wavenumbers.len();
        // W = Γ′^{-1/2} J Γ Jᵀ Γ′^{-1/2}; only frequency ratios enter.
        let mut w = Matrix::zeros(m, m);
        for a in 0..m {
            for b in 0..m {
                let mut sum = 0.0;
                for (i, wi) in initial_wavenumbers.iter().enumerate() {
                    sum += rotation.get(a, i) * wi * rotation.get(b, i);
                }
                w.set(
                    a,
                    b,
                    sum / (final_wavenumbers[a] * final_wavenumbers[b]).sqrt(),
                );
            }
        }
        ho::symmetrize(&mut w);
        let (values, vectors) = eigh(ctx, &w)?;
        if values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(numeric(
                "franck_condon",
                "J Γ Jᵀ is not positive definite: the Duschinsky rotation is singular",
            ));
        }

        // t = Uᵀ d, then everything is diagonal in the eigenbasis of W.
        let projected: Vec<f64> = (0..m)
            .map(|k| {
                let mut sum = 0.0;
                for (a, d) in displacement.iter().enumerate() {
                    sum += vectors.get(a, k) * d;
                }
                sum
            })
            .collect();
        let mut log_prefactor = 0.0;
        let mut exponent = 0.0;
        for (value, t) in values.iter().zip(&projected) {
            log_prefactor += 0.5 * (2.0 * value.sqrt() / (1.0 + value)).ln();
            exponent -= 0.5 * t * t * value / (1.0 + value);
        }
        let overlap_00 = (log_prefactor + exponent).exp();

        let mut a_matrix = Matrix::zeros(m, m);
        let mut b = vec![0.0; m];
        for (i, entry) in b.iter_mut().enumerate() {
            for j in 0..m {
                let mut sum = 0.0;
                for (k, value) in values.iter().enumerate() {
                    sum += vectors.get(i, k) * (1.0 - value) / (1.0 + value) * vectors.get(j, k);
                }
                a_matrix.set(i, j, sum);
            }
            let mut sum = 0.0;
            for (k, value) in values.iter().enumerate() {
                sum += vectors.get(i, k) * value / (1.0 + value) * projected[k];
            }
            *entry = std::f64::consts::SQRT_2 * sum;
        }
        ho::symmetrize(&mut a_matrix);
        Ok(Self {
            overlap_00,
            a: a_matrix,
            b,
        })
    }
}

/// `⟨v|0⟩` from the states with one and two quanta fewer.
fn recurse(
    quanta: &[usize],
    a: &Matrix<f64>,
    b: &[f64],
    index: &BTreeMap<Vec<usize>, usize>,
    known: &[Transition],
) -> Result<f64> {
    let missing = || qemicore_common::QError::Internal {
        location: "anharmonic::duschinsky::recurse".into(),
        message: "a lower Franck–Condon state was not enumerated before its parent".into(),
    };
    let raised = quanta.iter().position(|v| *v > 0).ok_or_else(missing)?;
    let mut lower = quanta.to_vec();
    lower[raised] -= 1;
    let parent = known[*index.get(&lower).ok_or_else(missing)?].amplitude;
    let mut sum = b[raised] * parent;
    for j in 0..quanta.len() {
        if lower[j] == 0 {
            continue;
        }
        let weight = (lower[j] as f64).sqrt();
        lower[j] -= 1;
        let grandparent = known[*index.get(&lower).ok_or_else(missing)?].amplitude;
        lower[j] += 1;
        sum += a.get(raised, j) * weight * grandparent;
    }
    Ok(sum / (quanta[raised] as f64).sqrt())
}

/// Every way of placing exactly `total` quanta in `modes` modes,
/// lexicographically.
fn compositions(
    modes: usize,
    total: usize,
    current: &mut Vec<usize>,
    mode: usize,
    out: &mut Vec<Vec<usize>>,
) {
    if mode + 1 == modes {
        current[mode] = total;
        out.push(current.clone());
        current[mode] = 0;
        return;
    }
    for quanta in 0..=total {
        current[mode] = quanta;
        compositions(modes, total - quanta, current, mode + 1, out);
    }
    current[mode] = 0;
}

/// The Duschinsky relation from `initial` to `final_state`, and the
/// Franck–Condon factors from the vibrationless initial state.
///
/// Both states must list the same atoms in the same order. `masses_u` gives
/// explicit masses in u for both; without it the tabulated masses are used.
/// They must be the masses both harmonic analyses used, which is checked
/// through the modes' normalization.
///
/// # Errors
/// - [`qemicore_common::QError::InvalidInput`] for different atoms, masses
///   inconsistent with the modes, imaginary modes, more than [`MAX_MODES`]
///   modes, invalid settings, a final-state count above [`MAX_STATES`], or an
///   orthogonality defect above [`Settings::max_orthogonality_defect`].
/// - [`qemicore_common::QError::Unsupported`] when the two states have
///   different numbers of vibrational modes (a linear–bent transition).
/// - [`qemicore_common::QError::Numeric`], [`qemicore_common::QError::MemoryExceeded`]
///   and [`qemicore_common::QError::Cancelled`] as [`franck_condon`].
pub fn run(
    ctx: &Ctx,
    initial: &State<'_>,
    final_state: &State<'_>,
    masses_u: Option<&[f64]>,
    settings: &Settings,
) -> Result<Duschinsky> {
    ctx.check_cancelled()?;
    let modes = validate(initial, final_state, settings)?;
    let stage = ctx.stage("duschinsky");
    let ctx = &*stage;
    let Relation {
        rotation,
        displacement,
        eckart_residual,
        unprojected_displacement,
        frame_rotation,
    } = Relation::new(ctx, initial, final_state, masses_u, modes)?;

    let orthogonality_defect = defect(&rotation);
    if orthogonality_defect > settings.max_orthogonality_defect {
        return Err(invalid(
            "duschinsky.rotation",
            format!(
                "J departs from orthogonality by {orthogonality_defect:.3e}, above the \
                 {:.3e} allowed: the two states' vibrational spaces differ (axis switching \
                 beyond zeroth order, or modes projected differently)",
                settings.max_orthogonality_defect
            ),
        ));
    }

    let initial_wavenumbers = positive(&initial.vibrations.wavenumbers, "initial")?;
    let final_wavenumbers = positive(&final_state.vibrations.wavenumbers, "final")?;
    let dimensionless_displacement: Vec<f64> = displacement
        .iter()
        .zip(final_wavenumbers)
        .map(|(k, w)| (w / WAVENUMBERS_PER_HARTREE).sqrt() * k)
        .collect();
    let huang_rhys: Vec<f64> = dimensionless_displacement
        .iter()
        .map(|d| 0.5 * d * d)
        .collect();
    let mut reorganisation_final = 0.0;
    for (s, w) in huang_rhys.iter().zip(final_wavenumbers) {
        reorganisation_final += s * w;
    }
    // The final minimum sits at Q = −JᵀK in the initial state's coordinates.
    let mut reorganisation_initial = 0.0;
    for (i, w) in initial_wavenumbers.iter().enumerate() {
        let mut q = 0.0;
        for (f, k) in displacement.iter().enumerate() {
            q -= rotation.get(f, i) * k;
        }
        let d = (w / WAVENUMBERS_PER_HARTREE).sqrt() * q;
        reorganisation_initial += 0.5 * w * d * d;
    }

    let franck_condon = franck_condon(
        ctx,
        initial_wavenumbers,
        final_wavenumbers,
        &rotation,
        &dimensionless_displacement,
        settings.max_quanta,
    )?;
    Ok(Duschinsky {
        rotation,
        displacement,
        dimensionless_displacement,
        huang_rhys,
        reorganisation_final,
        reorganisation_initial,
        orthogonality_defect,
        eckart_residual,
        unprojected_displacement,
        frame_rotation,
        final_wavenumbers: final_wavenumbers.to_vec(),
        franck_condon,
    })
}

/// Shape and setting checks of [`run`]; returns the mode count.
fn validate(initial: &State<'_>, final_state: &State<'_>, settings: &Settings) -> Result<usize> {
    if !settings.max_orthogonality_defect.is_finite() || settings.max_orthogonality_defect < 0.0 {
        return Err(invalid(
            "duschinsky.max_orthogonality_defect",
            "expected a non-negative finite tolerance",
        ));
    }
    let (first, second) = (initial.molecule, final_state.molecule);
    first.validate()?;
    second.validate()?;
    let atoms = first.len();
    if second.len() != atoms
        || first
            .atoms
            .iter()
            .zip(&second.atoms)
            .any(|(a, b)| a.z != b.z)
    {
        return Err(invalid(
            "duschinsky.molecule",
            "the two states must list the same atoms in the same order",
        ));
    }
    let modes = initial.vibrations.normal_modes.len();
    if final_state.vibrations.normal_modes.len() != modes {
        return Err(unsupported(
            format!(
                "Duschinsky rotation between states with {modes} and {} vibrational modes",
                final_state.vibrations.normal_modes.len()
            ),
            "a linear–bent transition changes the number of vibrations; the rotation is \
             defined between spaces of equal dimension",
        ));
    }
    if modes == 0 || modes > MAX_MODES {
        return Err(invalid(
            "duschinsky.vibrations",
            format!("expected 1..={MAX_MODES} modes, got {modes}"),
        ));
    }
    Ok(modes)
}

/// `J`, `K` and the frame they were computed in.
struct Relation {
    rotation: Matrix<f64>,
    displacement: Vec<f64>,
    eckart_residual: f64,
    unprojected_displacement: f64,
    frame_rotation: [[f64; 3]; 3],
}

impl Relation {
    fn new(
        ctx: &Ctx,
        initial: &State<'_>,
        final_state: &State<'_>,
        masses_u: Option<&[f64]>,
        modes: usize,
    ) -> Result<Self> {
        let (first, second) = (initial.molecule, final_state.molecule);
        let atoms = first.len();
        let masses: Vec<f64> = qemicore_mol::molecule::masses_u(first, masses_u)?
            .into_iter()
            .map(|mass| mass * ELECTRON_MASSES_PER_U)
            .collect();
        let reference = centred(first, &masses);
        let moving = centred(second, &masses);
        let frame_rotation = eckart_rotation(ctx, &reference, &moving, &masses)?;
        let aligned: Vec<[f64; 3]> = moving.iter().map(|p| rotate(&frame_rotation, p)).collect();

        let l_initial = mass_weighted_modes(initial.vibrations, &masses, None)?;
        let l_final = mass_weighted_modes(final_state.vibrations, &masses, Some(&frame_rotation))?;

        let mut eckart = [0.0_f64; 3];
        let mut shift = vec![0.0; 3 * atoms];
        let mut shift_norm2 = 0.0;
        for a in 0..atoms {
            let (r, p) = (reference[a], aligned[a]);
            eckart[0] += masses[a] * (p[1] * r[2] - p[2] * r[1]);
            eckart[1] += masses[a] * (p[2] * r[0] - p[0] * r[2]);
            eckart[2] += masses[a] * (p[0] * r[1] - p[1] * r[0]);
            for axis in 0..3 {
                let value = masses[a].sqrt() * (r[axis] - p[axis]);
                shift[3 * a + axis] = value;
                shift_norm2 += value * value;
            }
        }
        let eckart_residual = eckart.iter().map(|v| v * v).sum::<f64>().sqrt();

        let mut rotation = Matrix::zeros(modes, modes);
        let mut displacement = vec![0.0; modes];
        for (f, entry) in displacement.iter_mut().enumerate() {
            for i in 0..modes {
                let mut sum = 0.0;
                for r in 0..3 * atoms {
                    sum += l_final.get(r, f) * l_initial.get(r, i);
                }
                rotation.set(f, i, sum);
            }
            let mut sum = 0.0;
            for (r, value) in shift.iter().enumerate() {
                sum += l_final.get(r, f) * value;
            }
            *entry = sum;
        }
        let captured_shift: f64 = displacement.iter().map(|k| k * k).sum();
        let unprojected_displacement = (shift_norm2 - captured_shift).max(0.0).sqrt();
        Ok(Self {
            rotation,
            displacement,
            eckart_residual,
            unprojected_displacement,
            frame_rotation,
        })
    }
}

fn positive<'a>(wavenumbers: &'a [f64], which: &str) -> Result<&'a [f64]> {
    if wavenumbers.iter().any(|w| !w.is_finite() || *w <= 0.0) {
        return Err(invalid(
            "duschinsky.vibrations",
            format!(
                "the {which} state has an imaginary or zero-frequency mode: it is not a \
                 minimum, and has no vibrational ground state to project"
            ),
        ));
    }
    Ok(wavenumbers)
}

/// Positions relative to the centre of mass.
fn centred(mol: &Molecule, masses: &[f64]) -> Vec<[f64; 3]> {
    let total: f64 = masses.iter().sum();
    let mut centre = [0.0; 3];
    for (atom, mass) in mol.atoms.iter().zip(masses) {
        centre[0] += mass * atom.position.x / total;
        centre[1] += mass * atom.position.y / total;
        centre[2] += mass * atom.position.z / total;
    }
    mol.atoms
        .iter()
        .map(|atom| {
            [
                atom.position.x - centre[0],
                atom.position.y - centre[1],
                atom.position.z - centre[2],
            ]
        })
        .collect()
}

fn rotate(rotation: &[[f64; 3]; 3], point: &[f64; 3]) -> [f64; 3] {
    std::array::from_fn(|a| {
        rotation[a][0] * point[0] + rotation[a][1] * point[1] + rotation[a][2] * point[2]
    })
}

/// The proper rotation minimizing `Σ m |reference − T·moving|²`: Horn's
/// quaternion construction, as in [`crate::align`], with mass weights.
fn eckart_rotation(
    ctx: &Ctx,
    reference: &[[f64; 3]],
    moving: &[[f64; 3]],
    masses: &[f64],
) -> Result<[[f64; 3]; 3]> {
    // Covariance `S_ab = Σ m p_a q_b`, moving ⊗ reference.
    let mut s = [[0.0_f64; 3]; 3];
    for ((p, q), mass) in moving.iter().zip(reference).zip(masses) {
        for (a, row) in s.iter_mut().enumerate() {
            for (b, entry) in row.iter_mut().enumerate() {
                *entry += mass * p[a] * q[b];
            }
        }
    }
    let scale = s
        .iter()
        .flatten()
        .fold(0.0_f64, |largest, v| largest.max(v.abs()));
    if scale == 0.0 || !scale.is_finite() {
        // A single centre, or nothing to orient: every rotation is optimal.
        return Ok([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    }
    for entry in s.iter_mut().flatten() {
        *entry /= scale;
    }
    let mut k = Matrix::zeros(4, 4);
    k.set(0, 0, s[0][0] + s[1][1] + s[2][2]);
    k.set(1, 1, s[0][0] - s[1][1] - s[2][2]);
    k.set(2, 2, -s[0][0] + s[1][1] - s[2][2]);
    k.set(3, 3, -s[0][0] - s[1][1] + s[2][2]);
    for (i, j, value) in [
        (0, 1, s[1][2] - s[2][1]),
        (0, 2, s[2][0] - s[0][2]),
        (0, 3, s[0][1] - s[1][0]),
        (1, 2, s[0][1] + s[1][0]),
        (1, 3, s[2][0] + s[0][2]),
        (2, 3, s[1][2] + s[2][1]),
    ] {
        k.set(i, j, value);
        k.set(j, i, value);
    }
    // The largest eigenvalue's eigenvector is the quaternion (w, x, y, z).
    let (_, vectors) = eigh(ctx, &k)?;
    let q = vectors.column(3);
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    Ok([
        [
            w * w + x * x - y * y - z * z,
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            w * w - x * x + y * y - z * z,
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            w * w - x * x - y * y + z * z,
        ],
    ])
}

/// `L`: mass-weighted, unit-norm modes as columns, optionally rotated into
/// another frame.
fn mass_weighted_modes(
    vibrations: &Vibrations,
    masses: &[f64],
    rotation: Option<&[[f64; 3]; 3]>,
) -> Result<Matrix<f64>> {
    let atoms = masses.len();
    let mut out = Matrix::zeros(3 * atoms, vibrations.normal_modes.len());
    for (column, mode) in vibrations.normal_modes.iter().enumerate() {
        if mode.displacements.len() != atoms
            || !mode.reduced_mass.is_finite()
            || mode.reduced_mass <= 0.0
        {
            return Err(invalid(
                "duschinsky.vibrations",
                "every mode needs one displacement per atom and a positive reduced mass",
            ));
        }
        let mut norm2 = 0.0;
        for (a, displacement) in mode.displacements.iter().enumerate() {
            let direction = rotation.map_or(*displacement, |t| rotate(t, displacement));
            for (axis, component) in direction.iter().enumerate() {
                let value = masses[a].sqrt() * component / mode.reduced_mass.sqrt();
                norm2 += value * value;
                out.set(3 * a + axis, column, value);
            }
        }
        if !norm2.is_finite() || (norm2 - 1.0).abs() > MODE_NORM_TOLERANCE {
            return Err(invalid(
                "duschinsky.masses",
                format!(
                    "mode {column} has mass-weighted norm² {norm2:.8} instead of 1: the masses \
                     are not the ones its harmonic analysis used"
                ),
            ));
        }
    }
    Ok(out)
}

/// `max |JJᵀ − 1|` and `max |JᵀJ − 1|`, whichever is larger.
fn defect(j: &Matrix<f64>) -> f64 {
    let transposed = j.transpose();
    let mut largest = 0.0_f64;
    for product in [ho::multiply(j, &transposed), ho::multiply(&transposed, j)] {
        for a in 0..product.rows() {
            for b in 0..product.cols() {
                let expected = if a == b { 1.0 } else { 0.0 };
                largest = largest.max((product.get(a, b) - expected).abs());
            }
        }
    }
    largest
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_state_counts_are_binomials_and_capped() {
        assert_eq!(state_count(1, 5), Some(6));
        assert_eq!(state_count(3, 0), Some(1));
        assert_eq!(state_count(3, 2), Some(10));
        assert_eq!(state_count(6, 4), Some(210));
        assert_eq!(state_count(2, 400), Some(80_601));
        assert_eq!(state_count(30, 30), None);
        assert_eq!(state_count(usize::MAX / 2, 3), None);
        let mut level = Vec::new();
        compositions(3, 2, &mut vec![0; 3], 0, &mut level);
        assert_eq!(
            level,
            vec![
                vec![0, 0, 2],
                vec![0, 1, 1],
                vec![0, 2, 0],
                vec![1, 0, 1],
                vec![1, 1, 0],
                vec![2, 0, 0]
            ]
        );
    }

    /// The weighted superposition must undo a known rotation and satisfy the
    /// Eckart condition it is defined by.
    #[test]
    fn the_weighted_fit_recovers_a_known_rotation() {
        let masses = [16.0, 1.0, 1.0, 12.0];
        let reference = [
            [0.1, -0.2, 0.05],
            [1.4, 0.9, -0.3],
            [-1.1, 1.2, 0.4],
            [0.3, -1.5, 0.8],
        ];
        // Centre on the centre of mass, as `run` does.
        let total: f64 = masses.iter().sum();
        let centre: [f64; 3] = std::array::from_fn(|axis| {
            reference
                .iter()
                .zip(&masses)
                .map(|(r, m)| m * r[axis])
                .sum::<f64>()
                / total
        });
        let reference: Vec<[f64; 3]> = reference
            .iter()
            .map(|r| std::array::from_fn(|axis| r[axis] - centre[axis]))
            .collect();
        let (c, s) = (0.7_f64.cos(), 0.7_f64.sin());
        let turn = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
        let tilt = [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]];
        let moving: Vec<[f64; 3]> = reference
            .iter()
            .map(|r| rotate(&tilt, &rotate(&turn, r)))
            .collect();
        let fit = eckart_rotation(&Ctx::new(), &reference, &moving, &masses).unwrap();
        for (r, p) in reference.iter().zip(&moving) {
            let back = rotate(&fit, p);
            for axis in 0..3 {
                assert!((back[axis] - r[axis]).abs() < 1e-12);
            }
        }
        let determinant = fit[0][0] * (fit[1][1] * fit[2][2] - fit[1][2] * fit[2][1])
            - fit[0][1] * (fit[1][0] * fit[2][2] - fit[1][2] * fit[2][0])
            + fit[0][2] * (fit[1][0] * fit[2][1] - fit[1][1] * fit[2][0]);
        assert!((determinant - 1.0).abs() < 1e-12);
    }
}
